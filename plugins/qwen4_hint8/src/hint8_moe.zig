//! Mixture-of-Experts layer for Qwen4-35B-A3B:
//!   - Router: softmax + topk + renormalize (`kit.blocks.moe.router_kernel.moeRouterTopK` + chain fallback)
//!   - Shared expert: unclamped SiLU gated + sigmoid scalar gate (`shared_expert_gate`)
//!   - Routed experts:
//!       * BF16: `mlx_gather_mm(..., sorted_indices = false)`
//!       * HINT8 (`I8-H256-B256F`, `WS [E, N, K/256]`):
//!           - Decode / small batch (`M <= 16`): `qwen4_h8_moe_gemv` / `moeGemvStage2WeightedSum`
//!           - Prefill (`M > 16`): `scanTiles` + fused Stage-1 SwiGLU+quant + Stage-2 scatter
//!       * HINT4L (`L4G16-H256-B256F` / `L4G32-H256-B256F`, `U8 + U64/U32 mscales + F32 scales`):
//!           - Decode / small batch (`M <= 16`): `moeGemvHint4lB256` + `swigluRotHint8` + `moeGemvHint4lStage2WeightedSum`
//!           - Prefill (`M > 16`): `coopGemmHint4lB256` + `swigluQuantHint8` + `coopGemmHint4lStage2ScatterB256`

const std = @import("std");
const builtin = @import("builtin");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const log = kit.log;
const router_kernel = kit.blocks.moe.router_kernel;
const gather_qmm_nax = kit.blocks.moe.gather_qmm_nax;
const fused_act = kit.blocks.mlp.fused_activations;
const gates = kit.blocks.attention.gates;
const tnx = @import("turbonax");
const cmm = @import("common.zig");
const h8l = @import("hint8_linear.zig");
const hessian = @import("hessian.zig");
const cfg_mod = @import("../config.zig");

const Array = cmm.Array;
const Stream = cmm.Stream;
const LinearWeight = h8l.LinearWeight;

pub const Hint4lI8Cache = struct {
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    ready: std.atomic.Value(bool) = .init(false),
    gu_i8: Array = .{ .ctx = null },
    dn_i8: Array = .{ .ctx = null },

    pub fn deinit(self: *Hint4lI8Cache) void {
        cmm.freeArr(&self.gu_i8);
        cmm.freeArr(&self.dn_i8);
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }
};

pub const RoutedExperts = union(enum) {
    bf16: struct {
        gate_up_nk: Array, // [E, 2*I, K]
        down_nk: Array, // [E, K, I]
    },
    hint8: struct {
        gate_up_q: Array, // [E, 2*I, K] int8
        gate_up_s: Array, // [E, 2*I, K/256] f32
        down_q: Array, // [E, K, I] int8
        down_s: Array, // [E, K, I/256] f32
    },
    hint4l: struct {
        gate_up_q: Array, // [E, 2*I, K/2] uint8
        gate_up_m: Array, // [E, 2*I, K/256] uint64 (G16) or uint32 (G32)
        gate_up_s: Array, // [E, 2*I, K/256] f32
        down_q: Array, // [E, K, I/2] uint8
        down_m: Array, // [E, K, I/256] uint64 (G16) or uint32 (G32)
        down_s: Array, // [E, K, I/256] f32
        group_size: u32, // 16 or 32
        cache: ?*Hint4lI8Cache = null,
    },
    q4: struct {
        gate_up_w: Array,
        gate_up_s: Array,
        gate_up_b: Array,
        down_w: Array,
        down_s: Array,
        down_b: Array,
        bits: u32,
        group_size: u32,
    },

    pub fn deinit(self: *RoutedExperts) void {
        switch (self.*) {
            .bf16 => |*b| {
                cmm.freeArr(&b.gate_up_nk);
                cmm.freeArr(&b.down_nk);
            },
            .hint8 => |*h| {
                cmm.freeArr(&h.gate_up_q);
                cmm.freeArr(&h.gate_up_s);
                cmm.freeArr(&h.down_q);
                cmm.freeArr(&h.down_s);
            },
            .hint4l => |*h| {
                cmm.freeArr(&h.gate_up_q);
                cmm.freeArr(&h.gate_up_m);
                cmm.freeArr(&h.gate_up_s);
                cmm.freeArr(&h.down_q);
                cmm.freeArr(&h.down_m);
                cmm.freeArr(&h.down_s);
                if (h.cache) |c_ptr| {
                    c_ptr.deinit();
                    std.heap.c_allocator.destroy(c_ptr);
                    h.cache = null;
                }
            },
            .q4 => |*q| {
                cmm.freeArr(&q.gate_up_w);
                cmm.freeArr(&q.gate_up_s);
                cmm.freeArr(&q.gate_up_b);
                cmm.freeArr(&q.down_w);
                cmm.freeArr(&q.down_s);
                cmm.freeArr(&q.down_b);
            },
        }
    }

    pub fn residentBytes(self: *const RoutedExperts) u64 {
        return switch (self.*) {
            .bf16 => |b| cmm.arrayNbytes(b.gate_up_nk) + cmm.arrayNbytes(b.down_nk),
            .hint8 => |h| cmm.arrayNbytes(h.gate_up_q) +
                cmm.arrayNbytes(h.gate_up_s) +
                cmm.arrayNbytes(h.down_q) +
                cmm.arrayNbytes(h.down_s),
            .hint4l => |h| cmm.arrayNbytes(h.gate_up_q) +
                cmm.arrayNbytes(h.gate_up_m) +
                cmm.arrayNbytes(h.gate_up_s) +
                cmm.arrayNbytes(h.down_q) +
                cmm.arrayNbytes(h.down_m) +
                cmm.arrayNbytes(h.down_s) +
                (if (h.cache) |cp| (if (cp.ready.load(.acquire)) cmm.arrayNbytes(cp.gu_i8) + cmm.arrayNbytes(cp.dn_i8) else 0) else 0),
            .q4 => |q| cmm.arrayNbytes(q.gate_up_w) +
                cmm.arrayNbytes(q.gate_up_s) +
                cmm.arrayNbytes(q.gate_up_b) +
                cmm.arrayNbytes(q.down_w) +
                cmm.arrayNbytes(q.down_s) +
                cmm.arrayNbytes(q.down_b),
        };
    }
};

/// Validates 3D HINT4L expert shapes/dtypes and returns `group_size` (16 or 32).
pub fn validateHint4lExperts(
    gu: Array,
    gu_m: Array,
    gu_s: Array,
    dn: Array,
    dn_m: Array,
    dn_s: Array,
    num_experts: u32,
    hidden_size: u32,
    inter_size: u32,
) !u32 {
    if (mlx.mlx_array_dtype(gu) != .uint8 or mlx.mlx_array_dtype(dn) != .uint8) return error.InvalidMoeShape;
    if (mlx.mlx_array_dtype(gu_s) != .float32 or mlx.mlx_array_dtype(dn_s) != .float32) return error.InvalidMoeShape;
    const m_dt = mlx.mlx_array_dtype(gu_m);
    if (mlx.mlx_array_dtype(dn_m) != m_dt) return error.InvalidMoeShape;
    const group_size: u32 = switch (m_dt) {
        .uint64, .uint8 => 16,
        .uint32 => 32,
        else => return error.InvalidMoeShape,
    };

    if (@rem(hidden_size, 256) != 0 or @rem(inter_size, 256) != 0) return error.InvalidMoeShape;
    const e_c: c_int = @intCast(num_experts);
    const k_c: c_int = @intCast(hidden_size);
    const i_c: c_int = @intCast(inter_size);
    const gsh = mlx.getShape(gu);
    const gmsh = mlx.getShape(gu_m);
    const gssh = mlx.getShape(gu_s);
    const dsh = mlx.getShape(dn);
    const dmsh = mlx.getShape(dn_m);
    const dssh = mlx.getShape(dn_s);
    if (gsh.len != 3 or gmsh.len != 3 or gssh.len != 3 or dsh.len != 3 or dmsh.len != 3 or dssh.len != 3) {
        return error.InvalidMoeShape;
    }
    if (gsh[0] != e_c or gsh[1] != i_c * 2 or gsh[2] != @divExact(k_c, 2)) return error.InvalidMoeShape;
    if (dsh[0] != e_c or dsh[1] != k_c or dsh[2] != @divExact(i_c, 2)) return error.InvalidMoeShape;
    const nb_k = @divExact(k_c, 256);
    const nb_i = @divExact(i_c, 256);
    const m_k = if (m_dt == .uint8) @divExact(k_c, 16) else nb_k;
    const m_i = if (m_dt == .uint8) @divExact(i_c, 16) else nb_i;
    if (gmsh[0] != e_c or gmsh[1] != i_c * 2 or gmsh[2] != m_k) return error.InvalidMoeShape;
    if (gssh[0] != e_c or gssh[1] != i_c * 2 or gssh[2] != nb_k) return error.InvalidMoeShape;
    if (dmsh[0] != e_c or dmsh[1] != k_c or dmsh[2] != m_i) return error.InvalidMoeShape;
    if (dssh[0] != e_c or dssh[1] != k_c or dssh[2] != nb_i) return error.InvalidMoeShape;
    return group_size;
}

pub const MoeWeights = struct {
    router: LinearWeight, // [256, 2048]
    routed: RoutedExperts,
    shared_gate: LinearWeight, // [512, 2048] (or null-ctx when joined)
    shared_up: LinearWeight, // [512, 2048] (or null-ctx when joined)
    shared_gate_up: ?LinearWeight = null, // [1024, 2048] joined gate|up
    shared_down: LinearWeight, // [2048, 512]
    shared_expert_gate: LinearWeight, // [1, 2048]
    router_q: Array = .{ .ctx = null },
    router_s: Array = .{ .ctx = null },
    sg_rot_f32: Array = .{ .ctx = null },

    pub fn deinit(self: *MoeWeights) void {
        self.router.deinit();
        self.routed.deinit();
        self.shared_gate.deinit();
        self.shared_up.deinit();
        if (self.shared_gate_up) |*sgu| sgu.deinit();
        self.shared_down.deinit();
        self.shared_expert_gate.deinit();
        cmm.freeArr(&self.router_q);
        cmm.freeArr(&self.router_s);
        cmm.freeArr(&self.sg_rot_f32);
    }

    pub fn residentBytes(self: *const MoeWeights) u64 {
        const sgu_bytes = if (self.shared_gate_up) |*sgu|
            sgu.residentBytes()
        else
            self.shared_gate.residentBytes() + self.shared_up.residentBytes();
        return self.router.residentBytes() +
            self.routed.residentBytes() +
            sgu_bytes +
            self.shared_down.residentBytes() +
            self.shared_expert_gate.residentBytes() +
            cmm.arrayNbytes(self.router_q) +
            cmm.arrayNbytes(self.router_s) +
            cmm.arrayNbytes(self.sg_rot_f32);
    }
};

var g_moe_gemm_calls: std.atomic.Value(u64) = .init(0);
var g_moe_gemv_calls: std.atomic.Value(u64) = .init(0);
var g_moe_w8a8_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on

pub fn w8a8MoeDecodeEnabled() bool {
    const cached = g_moe_w8a8_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_W8A8_MOE")) |v| v[0] == '1' else false;
    g_moe_w8a8_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}
var g_moe_gemm_logged: std.atomic.Value(bool) = .init(false);
var g_moe_gemv_logged: std.atomic.Value(bool) = .init(false);
var g_moe_hint4l_gemm_logged: std.atomic.Value(bool) = .init(false);
var g_moe_hint4l_gemv_logged: std.atomic.Value(bool) = .init(false);
var g_moe_grouped_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=v1, 3=v2_full, 4=v2_s1only
var g_moe_grouped_logged: std.atomic.Value(bool) = .init(false);
var g_moe_ustats_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on
var g_moe_ustats_calls: std.atomic.Value(u32) = .init(0);
var g_moe_ustats_sum_u: std.atomic.Value(u32) = .init(0);
var g_moe_ustats_min_u: std.atomic.Value(u32) = .init(999);
var g_moe_ustats_max_u: std.atomic.Value(u32) = .init(0);
var g_moe_ustats_n: std.atomic.Value(u32) = .init(0);
var g_moe_ustats_m: std.atomic.Value(c_int) = .init(0);
var g_moe_grouped_min_m: std.atomic.Value(i32) = .init(-1); // -1=unset
var g_h4l_unpack_min_m: std.atomic.Value(i32) = .init(-1); // -1=unset, 0=disabled, >0=min M
var g_h4l_unpack_logged: std.atomic.Value(bool) = .init(false);
var g_h4l_direct_nax_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on(default), 2=off(0)
var g_h4l_direct_logged: std.atomic.Value(bool) = .init(false);
var g_moe_prefill_chunk: std.atomic.Value(i32) = .init(-1); // -1=unset, 0=unchunked(default), >0=max tokens/chunk
var g_h4l_i8_cache_mode: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=lazy, 3=eager
var g_h4l_i8_cache_min_m: std.atomic.Value(i32) = .init(-1); // -1=unset
var g_h4l_i8_cache_decode_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on(default when cache mode != .off)
var g_h4l_keep_packed_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on
var g_h4l_i8_cache_logged: std.atomic.Value(bool) = .init(false);

pub const H4lI8CacheMode = enum(u8) {
    off = 0,
    lazy = 1,
    eager = 2,
};

fn hostRamBytes() u64 {
    if (comptime !builtin.os.tag.isDarwin()) return 0;
    var mem: u64 = 0;
    var len: usize = @sizeOf(u64);
    if (std.c.sysctlbyname("hw.memsize", @ptrCast(&mem), &len, null, 0) != 0) return 0;
    return mem;
}

fn resolveH4lI8CacheMode(raw_opt: ?[]const u8, ram_bytes: u64) H4lI8CacheMode {
    if (raw_opt) |raw| {
        const sp = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, sp, "0")) return .off;
        if (std.mem.eql(u8, sp, "1")) return .lazy;
        if (std.mem.eql(u8, sp, "2")) return .eager;
    }
    const gib: u64 = 1024 * 1024 * 1024;
    if (ram_bytes >= 192 * gib) return .eager;
    if (ram_bytes >= 128 * gib) return .lazy;
    return .off;
}

pub fn h4lI8CacheMode() H4lI8CacheMode {
    const cached = g_h4l_i8_cache_mode.load(.monotonic);
    if (cached != 0) return @fromBackingInt(@intCast(cached - 1));
    const raw_opt: ?[]const u8 = if (std.c.getenv("MLX_SERVE_QWEN4_H4L_I8_CACHE")) |raw| std.mem.span(raw) else null;
    const mode = resolveH4lI8CacheMode(raw_opt, hostRamBytes());
    g_h4l_i8_cache_mode.store(@backingInt(mode) + 1, .monotonic);
    return mode;
}

pub fn h4lI8CacheMinM() c_int {
    const cached = g_h4l_i8_cache_min_m.load(.monotonic);
    if (cached >= 0) return cached;
    const val: c_int = if (std.c.getenv("MLX_SERVE_QWEN4_H4L_I8_CACHE_MIN_M")) |raw| blk_mm: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk_mm std.fmt.parseInt(c_int, sp, 10) catch 17;
    } else 17;
    const norm: c_int = @max(@as(c_int, 1), val);
    g_h4l_i8_cache_min_m.store(norm, .monotonic);
    return norm;
}

fn resolveH4lI8CacheDecode(mode: H4lI8CacheMode, raw_opt: ?[]const u8) bool {
    if (mode == .off) return false;
    if (raw_opt) |raw| {
        const sp = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, sp, "0")) return false;
        if (std.mem.eql(u8, sp, "1")) return true;
    }
    return true;
}

pub fn h4lI8CacheDecodeEnabled() bool {
    const cached = g_h4l_i8_cache_decode_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const raw_opt: ?[]const u8 = if (std.c.getenv("MLX_SERVE_QWEN4_H4L_I8_CACHE_DECODE")) |v| std.mem.span(v) else null;
    const on = resolveH4lI8CacheDecode(h4lI8CacheMode(), raw_opt);
    g_h4l_i8_cache_decode_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn resolveH4lKeepPacked(raw_opt: ?[]const u8) bool {
    if (raw_opt) |raw| {
        return std.mem.eql(u8, std.mem.trim(u8, raw, " \t\r\n"), "1");
    }
    return false;
}

pub fn h4lKeepPackedEnabled() bool {
    const cached = g_h4l_keep_packed_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const raw_opt: ?[]const u8 = if (std.c.getenv("MLX_SERVE_QWEN4_H4L_KEEP_PACKED")) |v| std.mem.span(v) else null;
    const on = resolveH4lKeepPacked(raw_opt);
    g_h4l_keep_packed_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn shouldReclaimHint4lPacked() bool {
    return h4lI8CacheMode() == .eager and h4lI8CacheDecodeEnabled() and !h4lKeepPackedEnabled();
}

fn ensureHint4lI8Cache(
    w: *const @FieldType(RoutedExperts, "hint4l"),
    e: c_int,
    inter: c_int,
    k: c_int,
    s: Stream,
) !*Hint4lI8Cache {
    const cp = w.cache orelse return error.Hint4lCacheDisabled;
    if (cp.ready.load(.acquire)) return cp;

    _ = std.c.pthread_mutex_lock(&cp.mu);
    defer _ = std.c.pthread_mutex_unlock(&cp.mu);
    if (cp.ready.load(.acquire)) return cp;

    const gu = try tnx.hint4l.moe.unpackHint4lMoeToI8(w.gate_up_q, w.gate_up_m, e, inter * 2, k, w.group_size, s);
    errdefer _ = mlx.mlx_array_free(gu);
    const dn = try tnx.hint4l.moe.unpackHint4lMoeToI8(w.down_q, w.down_m, e, k, inter, w.group_size, s);
    errdefer _ = mlx.mlx_array_free(dn);

    try mlx.check(mlx.mlx_array_eval(gu));
    try mlx.check(mlx.mlx_array_eval(dn));

    cp.gu_i8 = gu;
    cp.dn_i8 = dn;
    cp.ready.store(true, .release);
    return cp;
}

fn flushHint4lI8WarmBatch(
    batch: anytype,
    convert_to_hint8: bool,
    warmed_layers: *u32,
    converted_layers: *u32,
    total_bytes: *u64,
    reclaimed_bytes: *u64,
    s: Stream,
) !void {
    const ev = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev);
    for (batch) |item| {
        _ = mlx.mlx_vector_array_append_value(ev, item.gu);
        _ = mlx.mlx_vector_array_append_value(ev, item.dn);
    }
    try mlx.check(mlx.mlx_eval(ev));
    try mlx.check(mlx.mlx_synchronize(s));

    for (batch) |item| {
        var ready_already = false;
        {
            _ = std.c.pthread_mutex_lock(&item.cp.mu);
            defer _ = std.c.pthread_mutex_unlock(&item.cp.mu);
            if (item.cp.ready.load(.acquire)) {
                ready_already = true;
            } else {
                item.cp.gu_i8 = item.gu;
                item.cp.dn_i8 = item.dn;
                item.cp.ready.store(true, .release);
                total_bytes.* += cmm.arrayNbytes(item.gu) + cmm.arrayNbytes(item.dn);
                warmed_layers.* += 1;
            }
        }
        if (ready_already) {
            _ = mlx.mlx_array_free(item.gu);
            _ = mlx.mlx_array_free(item.dn);
            continue;
        }
        if (convert_to_hint8 and item.routed.* == .hint4l) {
            var h4 = &item.routed.hint4l;
            const gu_s = h4.gate_up_s;
            const dn_s = h4.down_s;
            const gu_q = item.cp.gu_i8;
            const dn_q = item.cp.dn_i8;
            reclaimed_bytes.* += cmm.arrayNbytes(h4.gate_up_q) +
                cmm.arrayNbytes(h4.gate_up_m) +
                cmm.arrayNbytes(h4.down_q) +
                cmm.arrayNbytes(h4.down_m);
            cmm.freeArr(&h4.gate_up_q);
            cmm.freeArr(&h4.gate_up_m);
            cmm.freeArr(&h4.down_q);
            cmm.freeArr(&h4.down_m);
            h4.gate_up_s = .{ .ctx = null };
            h4.down_s = .{ .ctx = null };
            item.cp.gu_i8 = .{ .ctx = null };
            item.cp.dn_i8 = .{ .ctx = null };
            item.cp.deinit();
            std.heap.c_allocator.destroy(item.cp);
            h4.cache = null;
            item.routed.* = .{ .hint8 = .{
                .gate_up_q = gu_q,
                .gate_up_s = gu_s,
                .down_q = dn_q,
                .down_s = dn_s,
            } };
            converted_layers.* += 1;
        }
    }
}

/// The one constructor of a served HINT4L MoE (`RoutedExperts.hint4l`): the trunk's and the MTP head's loaders both call
/// it, so every HINT4L MoE gets the int8 expert cache that `h4lI8CacheMode` asks for, and `warmHint4lI8Cache` then warms
/// (and in eager mode converts to `.hint8`) each one. A HINT4L MoE without the cache would serve the HINT4L kernels and
/// their float-atomic Stage-2 scatter. Takes ownership of the six arrays.
pub fn hint4lRouted(gu: Array, gu_m: Array, gu_s: Array, dn: Array, dn_m: Array, dn_s: Array, group_size: u32) !RoutedExperts {
    const cache_ptr: ?*Hint4lI8Cache = if (h4lI8CacheMode() != .off) blk_c: {
        const cp = try std.heap.c_allocator.create(Hint4lI8Cache);
        cp.* = .{};
        break :blk_c cp;
    } else null;
    return .{ .hint4l = .{
        .gate_up_q = gu,
        .gate_up_m = gu_m,
        .gate_up_s = gu_s,
        .down_q = dn,
        .down_m = dn_m,
        .down_s = dn_s,
        .group_size = group_size,
        .cache = cache_ptr,
    } };
}

/// Warms the int8 expert cache of every HINT4L MoE in `routed` (the trunk's layers and the MTP head), converting each to
/// `.hint8` when `shouldReclaimHint4lPacked`.
pub fn warmHint4lI8Cache(routed: []const *RoutedExperts, c: *const cfg_mod.Config, s: Stream) !void {
    const e: c_int = @intCast(c.num_experts);
    const inter: c_int = @intCast(c.moe_intermediate_size);
    const k: c_int = @intCast(c.hidden_size);
    if (e < 1 or inter < 256 or k < 256 or @rem(inter, 256) != 0 or @rem(k, 256) != 0) return;

    var ts0: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts0);
    const t0_ms = @as(i64, @intCast(ts0.sec)) * 1000 + @divTrunc(@as(i64, @intCast(ts0.nsec)), 1_000_000);

    const convert_to_hint8 = shouldReclaimHint4lPacked();
    const batch_max = 4;
    const Pending = struct {
        routed: *RoutedExperts,
        cp: *Hint4lI8Cache,
        gu: Array,
        dn: Array,
    };
    var batch: [batch_max]Pending = undefined;
    var batch_len: usize = 0;
    errdefer for (batch[0..batch_len]) |item| {
        _ = mlx.mlx_array_free(item.gu);
        _ = mlx.mlx_array_free(item.dn);
    };

    var warmed_layers: u32 = 0;
    var converted_layers: u32 = 0;
    var total_bytes: u64 = 0;
    var reclaimed_bytes: u64 = 0;

    for (routed) |re| {
        if (re.* != .hint4l) continue;
        const w = &re.hint4l;
        const cp = w.cache orelse continue;
        if (cp.ready.load(.acquire)) continue;

        const gu = try tnx.hint4l.moe.unpackHint4lMoeToI8(w.gate_up_q, w.gate_up_m, e, inter * 2, k, w.group_size, s);
        errdefer _ = mlx.mlx_array_free(gu);
        const dn = try tnx.hint4l.moe.unpackHint4lMoeToI8(w.down_q, w.down_m, e, k, inter, w.group_size, s);

        batch[batch_len] = .{ .routed = re, .cp = cp, .gu = gu, .dn = dn };
        batch_len += 1;

        if (batch_len == batch_max) {
            try flushHint4lI8WarmBatch(batch[0..batch_len], convert_to_hint8, &warmed_layers, &converted_layers, &total_bytes, &reclaimed_bytes, s);
            batch_len = 0;
        }
    }
    if (batch_len > 0) {
        try flushHint4lI8WarmBatch(batch[0..batch_len], convert_to_hint8, &warmed_layers, &converted_layers, &total_bytes, &reclaimed_bytes, s);
        batch_len = 0;
    }

    if (warmed_layers > 0) {
        var ts1: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &ts1);
        const t1_ms = @as(i64, @intCast(ts1.sec)) * 1000 + @divTrunc(@as(i64, @intCast(ts1.nsec)), 1_000_000);
        const elapsed_ms: i64 = @max(@as(i64, 0), t1_ms - t0_ms);
        const gib = @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0 * 1024.0);
        if (converted_layers > 0) {
            const reclaimed_gib = @as(f64, @floatFromInt(reclaimed_bytes)) / (1024.0 * 1024.0 * 1024.0);
            log.info("[qwen4_hint8] warmed HINT4L->INT8 expert cache: {d} layers, {d:.2} GiB in {d} ms (converted {d} layers to HINT8, reclaimed {d:.2} GiB packed 4-bit)\n", .{
                warmed_layers,
                gib,
                elapsed_ms,
                converted_layers,
                reclaimed_gib,
            });
        } else {
            log.info("[qwen4_hint8] warmed HINT4L->INT8 expert cache: {d} layers, {d:.2} GiB in {d} ms\n", .{
                warmed_layers,
                gib,
                elapsed_ms,
            });
        }
    }
}

fn h4lDirectNaxEnabled() bool {
    const cached = g_h4l_direct_nax_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_H4L_DIRECT_NAX")) |v| v[0] != '0' else true;
    g_h4l_direct_nax_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

fn moePrefillChunk() c_int {
    const cached = g_moe_prefill_chunk.load(.monotonic);
    if (cached >= 0) return cached;
    const val: c_int = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_PREFILL_CHUNK")) |raw| blk_c: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk_c std.fmt.parseInt(c_int, sp, 10) catch 0;
    } else 0;
    const norm: c_int = @max(@as(c_int, 0), val);
    g_moe_prefill_chunk.store(norm, .monotonic);
    return norm;
}

fn unpackPrefillMinM() c_int {
    const cached = g_h4l_unpack_min_m.load(.monotonic);
    if (cached >= 0) return cached;
    const val: c_int = if (std.c.getenv("MLX_SERVE_QWEN4_H4L_UNPACK_MIN_M")) |raw| blk_p: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk_p std.fmt.parseInt(c_int, sp, 10) catch 4096;
    } else 4096;
    const norm: c_int = @max(@as(c_int, 0), val);
    g_h4l_unpack_min_m.store(norm, .monotonic);
    return norm;
}

/// Expert-grouped small-M MoE decode mode (`0=off` default, `1=v1(MODE12+sumTopK)`, `2=v2_full(MODE42+MODE43)`, `3=v2_s1only(MODE42+MODE5)`).
pub fn groupedMoeMode() u8 {
    const cached = g_moe_grouped_flag.load(.monotonic);
    if (cached != 0) return cached - 1;
    const mode: u8 = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_GROUPED")) |v| switch (v[0]) {
        '1' => 1,
        '2' => 2,
        '3' => 3,
        else => 0,
    } else 0;
    g_moe_grouped_flag.store(mode + 1, .monotonic);
    return mode;
}

/// Whether expert-grouped small-M MoE decode (`M=4..16`) is enabled (default false; `MLX_SERVE_QWEN4_MOE_GROUPED=1/2/3` enables).
pub fn groupedMoeEnabled() bool {
    return groupedMoeMode() != 0;
}

fn moeUstatsEnabled() bool {
    const cached = g_moe_ustats_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("QWEN4_MOE_USTATS")) |v| v[0] == '1' else false;
    g_moe_ustats_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

var g_moe_dec_max_m: std.atomic.Value(c_int) = .init(0); // 0=unset, cached 16..32

/// Maximum M (`16..32`, default `32`) routed through MoE decode / grouped GEMV kernels.
pub fn moeDecodeMaxM() c_int {
    const cached = g_moe_dec_max_m.load(.monotonic);
    if (cached > 0) return cached;
    const raw_v: c_int = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_DEC_MAX_M")) |raw| blk_m: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk_m std.fmt.parseInt(c_int, sp, 10) catch 32;
    } else 32;
    const val: c_int = @max(@as(c_int, 16), @min(@as(c_int, 32), raw_v));
    g_moe_dec_max_m.store(val, .monotonic);
    return val;
}

/// Minimum M threshold for expert-grouped / separate-shared small-M MoE decode (`MLX_SERVE_QWEN4_MOE_GROUP_MIN_M`, default 4; legacy `MLX_SERVE_QWEN4_MOE_GROUPED_M3=1` -> 3).
pub fn groupedMinM() c_int {
    const cached = g_moe_grouped_min_m.load(.monotonic);
    if (cached >= 0) return cached;
    const val: c_int = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_GROUP_MIN_M")) |raw| blk_m: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk_m std.fmt.parseInt(c_int, sp, 10) catch 4;
    } else if (std.c.getenv("MLX_SERVE_QWEN4_MOE_GROUPED_M3")) |v|
        (if (v[0] == '1') 3 else 4)
    else
        4;
    const norm: c_int = @max(@as(c_int, 1), val);
    g_moe_grouped_min_m.store(norm, .monotonic);
    return norm;
}

var g_moe_m2fus_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on(1), 2=off(default)
fn moeM2FusEnabled() bool {
    const cached = g_moe_m2fus_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_M2FUS")) |v| v[0] == '1' else false;
    g_moe_m2fus_flag.store(if (on) 1 else 2, .monotonic);
    return on;
}

var g_shared_swfus_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on(1), 2=off(default)
fn sharedSwfusEnabled() bool {
    const cached = g_shared_swfus_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_SHARED_SWFUS")) |v| v[0] == '1' else false;
    g_shared_swfus_flag.store(if (on) 1 else 2, .monotonic);
    return on;
}

var g_moe_megafuse_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on(default), 2=off(0)
var g_moe_megafuse_logged: std.atomic.Value(bool) = .init(false);
pub fn moeMegafuseEnabled() bool {
    const cached = g_moe_megafuse_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_MEGAFUSE")) |v| v[0] != '0' else true;
    g_moe_megafuse_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

var g_h8_megafuse_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on(1), 2=off(default)
var g_h8_megafuse_logged: std.atomic.Value(bool) = .init(false);
fn h8MegafuseEnabled() bool {
    const cached = g_h8_megafuse_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_H8_MEGAFUSE")) |v| v[0] == '1' else false;
    g_h8_megafuse_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

var g_h8_megafuse5_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on, 2=off
var g_h8_megafuse5_logged: std.atomic.Value(bool) = .init(false);
pub fn h8Megafuse5Enabled() bool {
    const cached = g_h8_megafuse5_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_H8_MEGAFUSE5")) |v| v[0] == '1' else false;
    g_h8_megafuse5_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

var g_h8_megafuse5_v2_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on, 2=off
var g_h8_megafuse5_v2_logged: std.atomic.Value(bool) = .init(false);
pub fn h8Megafuse5V2Enabled() bool {
    const cached = g_h8_megafuse5_v2_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_H8_MEGAFUSE5_V2")) |v| v[0] == '1' else false;
    g_h8_megafuse5_v2_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

var g_shared_s1_fused_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on(1), 2=off(default)
fn sharedS1FusedEnabled() bool {
    const cached = g_shared_s1_fused_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_SHARED_S1_FUSED")) |v| v[0] == '1' else false;
    g_shared_s1_fused_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Test-only override for `g_shared_s1_fused_flag` (`0`=unset, `1`=on, `2`=off); returns previous raw state.
pub fn setSharedS1FusedOverrideForTest(val: u8) u8 {
    return g_shared_s1_fused_flag.swap(val, .monotonic);
}

var g_moe_shared_stream_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_shared_stream_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_shared_stream: Stream = .{ .ctx = null };

/// Opt-in 2nd Metal GPU stream for parallel MoE shared expert execution (`MLX_SERVE_QWEN4_MOE_SHARED_STREAM=1`).
pub fn moeSharedStreamEnabled() bool {
    const cached = g_moe_shared_stream_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_SHARED_STREAM")) |v| v[0] == '1' else false;
    g_moe_shared_stream_flag.store(if (enabled) 2 else 1, .monotonic);
    return enabled;
}

/// Test-only override for `g_moe_shared_stream_flag` (`0`=unset, `1`=off, `2`=on); returns previous raw state.
pub fn setSharedStreamOverrideForTest(val: u8) u8 {
    return g_moe_shared_stream_flag.swap(val, .monotonic);
}

fn sharedGpuStream() Stream {
    _ = std.c.pthread_mutex_lock(&g_shared_stream_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_shared_stream_mu);
    if (g_shared_stream.ctx == null) {
        const dev = mlx.mlx_device_new_type(.gpu, 0);
        defer _ = mlx.mlx_device_free(dev);
        g_shared_stream = mlx.mlx_stream_new_device(dev);
    }
    return g_shared_stream;
}

var g_moe_fused_router_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_moe_fused_router_logged: std.atomic.Value(bool) = .init(false);
pub fn moeFusedRouterEnabled() bool {
    const cached = g_moe_fused_router_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_FUSED_ROUTER")) |v| v[0] == '1' else false;
    g_moe_fused_router_flag.store(if (enabled) 2 else 1, .monotonic);
    return enabled;
}

/// Test-only override for `g_moe_fused_router_flag` (`0`=unset, `1`=off, `2`=on); returns previous raw state.
pub fn setFusedRouterOverrideForTest(val: u8) u8 {
    return g_moe_fused_router_flag.swap(val, .monotonic);
}

var g_moe_router_prefill_fused_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_moe_router_prefill_fused_logged: std.atomic.Value(bool) = .init(false);
pub fn moeRouterPrefillFusedEnabled() bool {
    const cached = g_moe_router_prefill_fused_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_ROUTER_PREFILL_FUSED")) |v| v[0] == '1' else false;
    g_moe_router_prefill_fused_flag.store(if (enabled) 2 else 1, .monotonic);
    return enabled;
}

var g_moe_router_i8_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_moe_router_i8_logged: std.atomic.Value(bool) = .init(false);
pub fn moeRouterI8Enabled() bool {
    const cached = g_moe_router_i8_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_ROUTER_I8")) |v| v[0] == '1' else false;
    g_moe_router_i8_flag.store(if (enabled) 2 else 1, .monotonic);
    return enabled;
}

var g_moe_s1_reuse_rot_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
fn moeS1ReuseRotEnabled() bool {
    const cached = g_moe_s1_reuse_rot_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_S1_REUSE_ROT")) |v| v[0] == '1' else false;
    g_moe_s1_reuse_rot_flag.store(if (enabled) 2 else 1, .monotonic);
    return enabled;
}

/// Test-only override for `g_moe_s1_reuse_rot_flag` (`0`=unset, `1`=off, `2`=on); returns previous raw state.
pub fn setS1ReuseRotOverrideForTest(val: u8) u8 {
    return g_moe_s1_reuse_rot_flag.swap(val, .monotonic);
}

var g_moe_s2_fuse_shared_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
fn moeS2FuseSharedEnabled() bool {
    const cached = g_moe_s2_fuse_shared_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_S2_FUSE_SHARED")) |v| v[0] == '1' else false;
    g_moe_s2_fuse_shared_flag.store(if (enabled) 2 else 1, .monotonic);
    return enabled;
}

var g_moe_dedup_s1_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
pub fn moeDedupS1Enabled() bool {
    const cached = g_moe_dedup_s1_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_DEDUP_S1")) |v| v[0] == '1' else false;
    g_moe_dedup_s1_flag.store(if (enabled) 2 else 1, .monotonic);
    return enabled;
}

var g_moe_dedup_s2_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
pub fn moeDedupS2Enabled() bool {
    const cached = g_moe_dedup_s2_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_DEDUP_S2")) |v| v[0] == '1' else false;
    g_moe_dedup_s2_flag.store(if (enabled) 2 else 1, .monotonic);
    return enabled;
}

var g_moe_prefill_prewarmed: std.atomic.Value(bool) = .init(false);

fn prefillPrewarmEnabled() bool {
    return if (std.c.getenv("MLX_SERVE_QWEN4_PREWARM_PREFILL")) |v| v[0] == '1' else false;
}

/// Prewarm MoE prefill PSOs (route sort `MODE 8/9/10`, Stage-1 `MODE 20` + `MODE 25/26` if split,
/// Stage-2 `MODE 2` for both `BM=64` and `BM=32`, and shared `gemmI8Block`) when `MLX_SERVE_QWEN4_PREWARM_PREFILL=1`.
pub fn prewarmIfEnabled(s: Stream) void {
    if (!prefillPrewarmEnabled() or !mlx.streamIsGpu(s) or !kit.mlx_device.naxAvailable()) return;
    if (g_moe_prefill_prewarmed.swap(true, .acq_rel)) return;
    tnx.hint8_moe_fused.prewarmPrefillPsos(s) catch |e| {
        log.warn("[qwen4_hint8] MoE prefill prewarm failed: {s}\n", .{@errorName(e)});
    };
}

pub fn stats() struct { gemm: u64, gemv: u64 } {
    return .{
        .gemm = g_moe_gemm_calls.load(.monotonic),
        .gemv = g_moe_gemv_calls.load(.monotonic),
    };
}

pub fn swigluUnclamped(gate: Array, up: Array, s: Stream) !Array {
    if (try fused_act.fusedSwiGLU(s, gate, up)) |fast| return fast;
    const act = try cmm.silu(gate, s);
    defer _ = mlx.mlx_array_free(act);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_multiply(&out, act, up, s));
    return out;
}

fn splitAndSwiglu2D(gate_up: Array, m: c_int, inter: c_int, s: Stream) !Array {
    if (try fused_act.swigluJoined(s, gate_up)) |fast| return fast;
    const st = [_]c_int{ 1, 1 };
    var gate = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate);
    try mlx.check(mlx.mlx_slice(&gate, gate_up, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ m, inter }, 2, &st, 2, s));
    var up = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(up);
    try mlx.check(mlx.mlx_slice(&up, gate_up, &[_]c_int{ 0, inter }, 2, &[_]c_int{ m, inter * 2 }, 2, &st, 2, s));
    return swigluUnclamped(gate, up, s);
}

pub fn routeTopK(logits: Array, k: c_int, dt: mlx.mlx_dtype, gate: ?router_kernel.RouterGate, s: Stream) !struct { inds: Array, scores: Array, gate_logit: Array } {
    if (try router_kernel.moeRouterTopK(s, logits, .{ .ctx = null }, k, .softmax, true, 1.0, dt, 0, 0, gate)) |rt| {
        return .{ .inds = rt.inds, .scores = rt.norm_scores, .gate_logit = rt.gate_logit };
    }

    // Chain fallback: softmax(f32) -> argpartition top-k -> take_along_axis -> normalize
    var l32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(l32);
    try mlx.check(mlx.mlx_astype(&l32, logits, .float32, s));
    var probs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(probs);
    try mlx.check(mlx.mlx_softmax_axis(&probs, l32, -1, false, s));

    var neg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(neg);
    try mlx.check(mlx.mlx_negative(&neg, probs, s));
    var part = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(part);
    try mlx.check(mlx.mlx_argpartition_axis(&part, neg, k - 1, -1, s));

    const psh = mlx.getShape(probs);
    var stop: [8]c_int = undefined;
    var start: [8]c_int = @splat(0);
    var st: [8]c_int = @splat(1);
    @memcpy(stop[0..psh.len], psh);
    stop[psh.len - 1] = k;

    var inds = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(inds);
    try mlx.check(mlx.mlx_slice(&inds, part, &start, psh.len, &stop, psh.len, &st, psh.len, s));

    var top_vals = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(top_vals);
    try mlx.check(mlx.mlx_take_along_axis(&top_vals, probs, inds, -1, s));

    var denom = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(denom);
    try mlx.check(mlx.mlx_sum_axis(&denom, top_vals, -1, true, s));
    var norm32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(norm32);
    try mlx.check(mlx.mlx_divide(&norm32, top_vals, denom, s));

    var scores = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(scores);
    try mlx.check(mlx.mlx_astype(&scores, norm32, dt, s));
    return .{ .inds = inds, .scores = scores, .gate_logit = .{ .ctx = null } };
}

fn flattenIndsU32(inds: Array, total_pairs: c_int, s: Stream) !Array {
    if (mlx.mlx_array_dtype(inds) == .uint32) {
        if (mlx.mlx_array_ndim(inds) == 1 and mlx.getShape(inds)[0] == total_pairs) {
            return try cmm.cloneArr(inds);
        }
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_reshape(&out, inds, &[_]c_int{total_pairs}, 1, s));
        return out;
    }
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, inds, &[_]c_int{total_pairs}, 1, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, flat, .uint32, s));
    return out;
}

const PrefillRouting = struct {
    order: Array,
    rmap: Array,
    tiles: gather_qmm_nax.Tiles,

    fn deinit(self: *PrefillRouting) void {
        _ = mlx.mlx_array_free(self.order);
        _ = mlx.mlx_array_free(self.rmap);
        self.tiles.deinit();
    }
};

fn hint8PrefillBm() c_int {
    if (std.c.getenv("TNX_MOE_BM")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "128")) return 128;
        if (std.mem.eql(u8, sp, "64")) return 64;
        if (std.mem.eql(u8, sp, "32")) return 32;
    }
    return 64;
}

fn preparePrefillRoutingHint8(inds_u32: Array, total_pairs: c_int, e: c_int, topk: c_int, bm_tile: c_int, s: Stream) !PrefillRouting {
    if (mlx.streamIsGpu(s) and e >= 1 and e <= 256 and topk >= 1 and total_pairs >= 1) {
        const rt = try tnx.hint8_moe_fused.moeRouteTilesB256Bm(inds_u32, total_pairs, e, topk, bm_tile, s);
        return .{
            .order = rt.order,
            .rmap = rt.rmap,
            .tiles = .{ .tiles = rt.tiles, .count = rt.count, .max_tiles = rt.max_tiles },
        };
    }
    var order = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(order);
    try mlx.check(mlx.mlx_argsort_axis(&order, inds_u32, 0, s));

    var sorted_inds = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sorted_inds);
    try mlx.check(mlx.mlx_take_axis(&sorted_inds, inds_u32, order, 0, s));

    var rmap = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(rmap);
    {
        const ktop_s = mlx.mlx_array_new_int(topk);
        defer _ = mlx.mlx_array_free(ktop_s);
        var quo = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(quo);
        try mlx.check(mlx.mlx_floor_divide(&quo, order, ktop_s, s));
        try mlx.check(mlx.mlx_astype(&rmap, quo, .uint32, s));
    }

    const tiles = try gather_qmm_nax.scanTiles(sorted_inds, total_pairs, e, bm_tile, s);
    return .{ .order = order, .rmap = rmap, .tiles = tiles };
}

fn preparePrefillRouting(inds_u32: Array, total_pairs: c_int, e: c_int, topk: c_int, s: Stream) !PrefillRouting {
    return preparePrefillRoutingHint8(inds_u32, total_pairs, e, topk, 64, s);
}

pub const SharedFuse = struct {
    s_down: Array,
    gate: Array,
};

pub fn forwardRoutedHint8(
    x_2d: Array,
    inds: Array, // [M, topk]
    scores: Array, // [M, topk]
    w: *const @FieldType(RoutedExperts, "hint8"),
    ac: *h8l.ActCache,
    e: c_int,
    topk: c_int,
    k: c_int,
    inter: c_int,
    out_dt: mlx.mlx_dtype,
    s: Stream,
) !Array {
    var fused_unused = false;
    return forwardRoutedHint8WithSharedDeferred(x_2d, inds, scores, w, ac, e, topk, k, inter, out_dt, null, &fused_unused, null, s);
}

fn forwardRoutedHint8WithShared(
    x_2d: Array,
    inds: Array, // [M, topk]
    scores: Array, // [M, topk]
    w: *const @FieldType(RoutedExperts, "hint8"),
    ac: *h8l.ActCache,
    e: c_int,
    topk: c_int,
    k: c_int,
    inter: c_int,
    out_dt: mlx.mlx_dtype,
    shared_fuse: ?SharedFuse,
    shared_fused_out: *bool,
    s: Stream,
) !Array {
    return forwardRoutedHint8WithSharedDeferred(x_2d, inds, scores, w, ac, e, topk, k, inter, out_dt, shared_fuse, shared_fused_out, null, s);
}

fn forwardRoutedHint8WithSharedDeferred(
    x_2d: Array,
    inds: Array, // [M, topk]
    scores: Array, // [M, topk]
    w: *const @FieldType(RoutedExperts, "hint8"),
    ac: *h8l.ActCache,
    e: c_int,
    topk: c_int,
    k: c_int,
    inter: c_int,
    out_dt: mlx.mlx_dtype,
    shared_fuse: ?SharedFuse,
    shared_fused_out: *bool,
    det5_defer_opt: ?*tnx.hint8_moe_fused.Det5Deferred,
    s: Stream,
) !Array {
    const m = if (x_2d.ctx != null) mlx.getShape(x_2d)[0] else ac.m;
    const total_pairs = m * topk;

    const inds_u32 = try flattenIndsU32(inds, total_pairs, s);
    defer _ = mlx.mlx_array_free(inds_u32);

    if (moeUstatsEnabled() and m >= 4 and e <= 256) {
        const call_i = g_moe_ustats_calls.fetchAdd(1, .monotonic);
        if (call_i >= 2000 and call_i < 2040) {
            if (call_i == 2000) g_moe_ustats_m.store(m, .monotonic);
            try mlx.check(mlx.mlx_array_eval(inds_u32));
            if (mlx.mlx_array_data_uint32(inds_u32)) |ptr| {
                var seen: [256]bool = @splat(false);
                var u_cnt: u32 = 0;
                for (ptr[0..@intCast(total_pairs)]) |ex| {
                    if (ex < 256 and !seen[ex]) {
                        seen[ex] = true;
                        u_cnt += 1;
                    }
                }
                const prev_sum = g_moe_ustats_sum_u.fetchAdd(u_cnt, .monotonic);
                var cur_min = g_moe_ustats_min_u.load(.monotonic);
                while (u_cnt < cur_min) {
                    cur_min = g_moe_ustats_min_u.cmpxchgWeak(cur_min, u_cnt, .monotonic, .monotonic) orelse break;
                }
                var cur_max = g_moe_ustats_max_u.load(.monotonic);
                while (u_cnt > cur_max) {
                    cur_max = g_moe_ustats_max_u.cmpxchgWeak(cur_max, u_cnt, .monotonic, .monotonic) orelse break;
                }
                const done_n = g_moe_ustats_n.fetchAdd(1, .monotonic) + 1;
                if (done_n == 40) {
                    const m_rep = g_moe_ustats_m.load(.monotonic);
                    const pairs_rep: f64 = @floatFromInt(@as(u32, @intCast(m_rep * topk)));
                    const mean_u = @as(f64, @floatFromInt(prev_sum + u_cnt)) / 40.0;
                    const dedup_pct = 100.0 * (1.0 - mean_u / @max(1.0, pairs_rep));
                    log.info("[moe_ustats] M={d} pairs={d} layers=40 mean_u={d:.2} min_u={d} max_u={d} dedup_pct={d:.1}%\n", .{
                        m_rep,
                        m_rep * topk,
                        mean_u,
                        g_moe_ustats_min_u.load(.monotonic),
                        g_moe_ustats_max_u.load(.monotonic),
                        dedup_pct,
                    });
                }
            }
        }
    }

    const gmode = groupedMoeMode();
    const min_grouped_m: c_int = groupedMinM();
    if (x_2d.ctx != null and gmode != 0 and m >= min_grouped_m and m <= moeDecodeMaxM() and e <= 256 and total_pairs <= 256 and @rem(k, 256) == 0 and @rem(inter, 256) == 0) {
        _ = g_moe_gemv_calls.fetchAdd(1, .monotonic);
        const x_rot = if (h8l.xrotF32Enabled()) try ac.getRotF32(x_2d.ctx, x_2d, s) else try ac.getRotBf16(x_2d.ctx, x_2d, s);
        const xrot_dt: mlx.mlx_dtype = if (h8l.xrotF32Enabled()) .float32 else .bfloat16;
        var grp = try tnx.hint8_moe_fused.moeGroupSmallM(inds_u32, total_pairs, e, s);
        defer grp.deinit();
        if (gmode == 1) {
            if (!g_moe_grouped_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged expert-grouped HINT8 MoE decode GEMV (M={d}, E={d}, topk={d}, I={d})\n", .{ m, e, topk, inter });
            }
            const y1 = try tnx.hint8_moe_fused.moeGroupedGemvB256(x_rot, w.gate_up_q, w.gate_up_s, &grp, null, total_pairs, inter * 2, k, topk, true, out_dt, s);
            defer _ = mlx.mlx_array_free(y1);
            const act_rot = try tnx.hint8_moe_fused.swigluRotHint8(y1, xrot_dt, s);
            defer _ = mlx.mlx_array_free(act_rot);
            const y2_p = try tnx.hint8_moe_fused.moeGroupedGemvB256(act_rot, w.down_q, w.down_s, &grp, scores, total_pairs, k, inter, topk, false, out_dt, s);
            defer _ = mlx.mlx_array_free(y2_p);
            if (shared_fuse) |sf| {
                if (@rem(k, 4) == 0) {
                    shared_fused_out.* = true;
                    return try tnx.hint8_moe_fused.moeSumTopKWithShared(y2_p, sf.s_down, sf.gate, m, k, topk, out_dt, s);
                }
            }
            return try tnx.hint8_moe_fused.moeSumTopK(y2_p, m, k, topk, out_dt, s);
        }
        const y1 = try tnx.hint8_moe_fused.moeGroupedGemvV2B256(x_rot, w.gate_up_q, w.gate_up_s, &grp, null, total_pairs, inter * 2, k, topk, true, out_dt, s);
        defer _ = mlx.mlx_array_free(y1);
        const act_rot = try tnx.hint8_moe_fused.swigluRotHint8(y1, xrot_dt, s);
        defer _ = mlx.mlx_array_free(act_rot);
        if (gmode == 2) {
            const fuse_sh = (shared_fuse != null and @rem(k, 4) == 0);
            if (!g_moe_grouped_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged expert-grouped V2-Full HINT8 MoE decode GEMV (M={d}, E={d}, topk={d}, I={d}, shared_fuse={any})\n", .{ m, e, topk, inter, fuse_sh });
            }
            const y2_p = try tnx.hint8_moe_fused.moeGroupedGemvV2B256(act_rot, w.down_q, w.down_s, &grp, scores, total_pairs, k, inter, topk, false, out_dt, s);
            defer _ = mlx.mlx_array_free(y2_p);
            if (shared_fuse) |sf| {
                if (@rem(k, 4) == 0) {
                    shared_fused_out.* = true;
                    return try tnx.hint8_moe_fused.moeSumTopKWithShared(y2_p, sf.s_down, sf.gate, m, k, topk, out_dt, s);
                }
            }
            return try tnx.hint8_moe_fused.moeSumTopK(y2_p, m, k, topk, out_dt, s);
        } else {
            const fuse_sh = (shared_fuse != null and moeS2FuseSharedEnabled() and @rem(k, 4) == 0);
            if (!g_moe_grouped_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged expert-grouped V2-S1Only HINT8 MoE decode GEMV (M={d}, E={d}, topk={d}, I={d}, shared_fuse={any})\n", .{ m, e, topk, inter, fuse_sh });
            }
            if (shared_fuse) |sf| {
                if (moeS2FuseSharedEnabled() and @rem(k, 4) == 0) {
                    shared_fused_out.* = true;
                    return try tnx.hint8_moe_fused.moeGemvStage2WeightedSumShared(act_rot, w.down_q, w.down_s, inds_u32, scores, sf.s_down, sf.gate, m, k, inter, topk, out_dt, s);
                }
            }
            return try tnx.hint8_moe_fused.moeGemvStage2WeightedSum(act_rot, w.down_q, w.down_s, inds_u32, scores, m, k, inter, topk, out_dt, s);
        }
    }

    if (x_2d.ctx != null and m <= moeDecodeMaxM() and @rem(k, 512) == 0 and @rem(inter, 256) == 0) {
        _ = g_moe_gemv_calls.fetchAdd(1, .monotonic);
        if (m <= tnx.hint8_gemv.max_m and w8a8MoeDecodeEnabled() and tnx.refusalQuantActSmallM(x_2d) == null) {
            if (!g_moe_gemv_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged W8A8 HINT8 MoE decode GEMV (M={d}, E={d}, topk={d}, I={d})\n", .{ m, e, topk, inter });
            }
            const qx = try ac.getQuantSmallB256(x_2d.ctx, x_2d, s);
            const y1 = try tnx.hint8_moe_fused.moeGemvB256I8(qx.q, qx.s, w.gate_up_q, w.gate_up_s, inds_u32, total_pairs, inter * 2, k, topk, true, out_dt, s);
            defer _ = mlx.mlx_array_free(y1);
            const fmt_i = tnx.hint8Format(@intCast(inter)) orelse return error.InvalidHint8Shape;
            var q_act = try tnx.hint8_moe_fused.swigluQuantHint8(y1, fmt_i, s);
            defer q_act.deinit();
            if (shared_fuse) |sf| {
                shared_fused_out.* = true;
                return try tnx.hint8_moe_fused.moeGemvStage2WeightedSumSharedI8(q_act.q, q_act.s, w.down_q, w.down_s, inds_u32, scores, sf.s_down, sf.gate, m, k, inter, topk, out_dt, s);
            }
            return try tnx.hint8_moe_fused.moeGemvStage2WeightedSumI8(q_act.q, q_act.s, w.down_q, w.down_s, inds_u32, scores, m, k, inter, topk, out_dt, s);
        }
        if (!g_moe_gemv_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged high-occ HINT8 MoE decode GEMV (M={d}, E={d}, topk={d}, I={d})\n", .{ m, e, topk, inter });
        }
        const xrot_dt: mlx.mlx_dtype = if (h8l.xrotF32Enabled()) .float32 else .bfloat16;
        const use_s1_b16 = moeS1ReuseRotEnabled() and mlx.streamIsGpu(s) and !h8l.xrotF32Enabled();
        const x_rot = if (use_s1_b16) try ac.getRotBf16(x_2d.ctx, x_2d, s) else try ac.getRotF32(x_2d.ctx, x_2d, s);
        const dedup_ok = mlx.streamIsGpu(s) and m >= 2 and m <= 8 and total_pairs <= 64;
        const y1 = if (dedup_ok and moeDedupS1Enabled())
            try tnx.hint8_moe_fused.moeGemvStage1DedupB256(x_rot, w.gate_up_q, w.gate_up_s, inds_u32, m, k, inter * 2, topk, out_dt, s)
        else if (mlx.streamIsGpu(s))
            try tnx.hint8_moe_fused.moeGemvStage1B256(x_rot, w.gate_up_q, w.gate_up_s, inds_u32, m, k, inter * 2, topk, out_dt, s)
        else
            try tnx.hint8_moe.moeGemvB256(x_rot, w.gate_up_q, w.gate_up_s, inds_u32, total_pairs, inter * 2, k, topk, true, out_dt, s);
        defer _ = mlx.mlx_array_free(y1);
        const act_rot = try tnx.hint8_moe_fused.swigluRotHint8(y1, if (use_s1_b16) xrot_dt else .float32, s);
        defer _ = mlx.mlx_array_free(act_rot);
        if (shared_fuse) |sf| {
            shared_fused_out.* = true;
            if (dedup_ok and moeDedupS2Enabled()) {
                return try tnx.hint8_moe_fused.moeGemvStage2DedupWeightedSumShared(act_rot, w.down_q, w.down_s, inds_u32, scores, sf.s_down, sf.gate, m, k, inter, topk, out_dt, s);
            }
            return try tnx.hint8_moe_fused.moeGemvStage2WeightedSumShared(act_rot, w.down_q, w.down_s, inds_u32, scores, sf.s_down, sf.gate, m, k, inter, topk, out_dt, s);
        }
        if (dedup_ok and moeDedupS2Enabled()) {
            return try tnx.hint8_moe_fused.moeGemvStage2DedupWeightedSum(act_rot, w.down_q, w.down_s, inds_u32, scores, m, k, inter, topk, out_dt, s);
        }
        return try tnx.hint8_moe_fused.moeGemvStage2WeightedSum(act_rot, w.down_q, w.down_s, inds_u32, scores, m, k, inter, topk, out_dt, s);
    }

    var y_pairs: Array = undefined;
    if (x_2d.ctx != null and m <= tnx.hint8_gemv.max_m) {
        _ = g_moe_gemv_calls.fetchAdd(1, .monotonic);
        if (!g_moe_gemv_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged HINT8 MoE decode gather-GEMV (M={d}, E={d}, topk={d}, I={d})\n", .{ m, e, topk, inter });
        }
        const x_rot = try ac.getRotF32(x_2d.ctx, x_2d, s);
        const y1 = try tnx.hint8_moe.moeGemvB256(x_rot, w.gate_up_q, w.gate_up_s, inds_u32, total_pairs, inter * 2, k, topk, true, out_dt, s);
        defer _ = mlx.mlx_array_free(y1);
        const act = try splitAndSwiglu2D(y1, total_pairs, inter, s);
        defer _ = mlx.mlx_array_free(act);
        const act_rot = try tnx.rotateHint8(act, 256, .float32, s);
        defer _ = mlx.mlx_array_free(act_rot);
        y_pairs = try tnx.hint8_moe.moeGemvB256(act_rot, w.down_q, w.down_s, inds_u32, total_pairs, k, inter, topk, false, out_dt, s);
    } else {
        _ = g_moe_gemm_calls.fetchAdd(1, .monotonic);
        if (!g_moe_gemm_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged fused HINT8 MoE prefill NAX GEMM (M={d}, E={d}, topk={d}, I={d})\n", .{ m, e, topk, inter });
        }
        const fmt_k = tnx.hint8Format(@intCast(k)) orelse return error.InvalidHint8Shape;
        const fmt_i = tnx.hint8Format(@intCast(inter)) orelse return error.InvalidHint8Shape;
        const x_key: ?*anyopaque = if (x_2d.ctx != null) x_2d.ctx else ac.x_ctx;
        const qx = try ac.getQuant(x_key, x_2d, fmt_k, s);

        if (@rem(inter, 256) == 0 and @rem(k, 256) == 0) {
            const bm_tile = hint8PrefillBm();
            var pr = try preparePrefillRoutingHint8(inds_u32, total_pairs, e, topk, bm_tile, s);
            defer pr.deinit();
            var q_act = try tnx.hint8_moe_fused.coopGemmStage1SwigluQuantB256Bm(qx.q, w.gate_up_q, qx.s, w.gate_up_s, pr.tiles.tiles, pr.tiles.count, pr.rmap, total_pairs, pr.tiles.max_tiles, inter, k, true, bm_tile, s);
            defer q_act.deinit();
            if (det5_defer_opt) |d5| {
                d5.* = try tnx.hint8_moe_fused.coopGemmStage2Det5DeferredB256Bm(q_act.q, w.down_q, q_act.s, w.down_s, pr.tiles.tiles, pr.tiles.count, pr.order, scores, total_pairs, pr.tiles.max_tiles, k, inter, m, topk, bm_tile, s);
                return .{ .ctx = null };
            }
            if (shared_fuse) |sf| {
                if (moeS2FuseSharedEnabled() and @rem(k, 4) == 0) {
                    shared_fused_out.* = true;
                    return try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(q_act.q, w.down_q, q_act.s, w.down_s, pr.tiles.tiles, pr.tiles.count, pr.order, scores, sf.s_down, sf.gate, total_pairs, pr.tiles.max_tiles, k, inter, m, topk, out_dt, bm_tile, s);
                }
            }
            return try tnx.hint8_moe_fused.coopGemmStage2ScatterB256Bm(q_act.q, w.down_q, q_act.s, w.down_s, pr.tiles.tiles, pr.tiles.count, pr.order, scores, total_pairs, pr.tiles.max_tiles, k, inter, m, topk, out_dt, bm_tile, s);
        }

        var pr = try preparePrefillRouting(inds_u32, total_pairs, e, topk, s);
        defer pr.deinit();

        const y1_sorted = try tnx.hint8_moe.coopGemmB256(qx.q, w.gate_up_q, qx.s, w.gate_up_s, pr.tiles.tiles, pr.tiles.count, pr.rmap, total_pairs, pr.tiles.max_tiles, inter * 2, k, true, out_dt, s);
        defer _ = mlx.mlx_array_free(y1_sorted);

        const act_sorted = try splitAndSwiglu2D(y1_sorted, total_pairs, inter, s);
        defer _ = mlx.mlx_array_free(act_sorted);

        var q_act = try tnx.quantizeI8(act_sorted, fmt_i, .x, s);
        defer q_act.deinit();

        const y2_sorted = try tnx.hint8_moe.coopGemmB256(q_act.q, w.down_q, q_act.s, w.down_s, pr.tiles.tiles, pr.tiles.count, pr.rmap, total_pairs, pr.tiles.max_tiles, k, inter, false, out_dt, s);
        defer _ = mlx.mlx_array_free(y2_sorted);

        var inv_order = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(inv_order);
        try mlx.check(mlx.mlx_argsort_axis(&inv_order, pr.order, 0, s));
        y_pairs = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y_pairs);
        try mlx.check(mlx.mlx_take_axis(&y_pairs, y2_sorted, inv_order, 0, s));
    }
    defer _ = mlx.mlx_array_free(y_pairs);

    var y3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y3);
    try mlx.check(mlx.mlx_reshape(&y3, y_pairs, &[_]c_int{ m, topk, k }, 3, s));

    var w3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w3);
    try mlx.check(mlx.mlx_reshape(&w3, scores, &[_]c_int{ m, topk, 1 }, 3, s));

    var weighted = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(weighted);
    try mlx.check(mlx.mlx_multiply(&weighted, y3, w3, s));

    var sum = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_sum_axis(&sum, weighted, 1, false, s));
    return sum;
}

pub fn forwardRoutedHint4l(
    x_2d: Array,
    inds: Array, // [M, topk]
    scores: Array, // [M, topk]
    w: *const @FieldType(RoutedExperts, "hint4l"),
    ac: *h8l.ActCache,
    e: c_int,
    topk: c_int,
    k: c_int,
    inter: c_int,
    out_dt: mlx.mlx_dtype,
    s: Stream,
) !Array {
    var fused_unused = false;
    return forwardRoutedHint4lWithShared(x_2d, inds, scores, w, ac, e, topk, k, inter, out_dt, null, &fused_unused, s);
}

fn forwardRoutedHint4lWithShared(
    x_2d: Array,
    inds: Array, // [M, topk]
    scores: Array, // [M, topk]
    w: *const @FieldType(RoutedExperts, "hint4l"),
    ac: *h8l.ActCache,
    e: c_int,
    topk: c_int,
    k: c_int,
    inter: c_int,
    out_dt: mlx.mlx_dtype,
    shared_fuse: ?SharedFuse,
    shared_fused_out: *bool,
    s: Stream,
) !Array {
    return forwardRoutedHint4lWithSharedDeferred(x_2d, inds, scores, w, ac, e, topk, k, inter, out_dt, shared_fuse, shared_fused_out, null, s);
}

fn forwardRoutedHint4lWithSharedDeferred(
    x_2d: Array,
    inds: Array, // [M, topk]
    scores: Array, // [M, topk]
    w: *const @FieldType(RoutedExperts, "hint4l"),
    ac: *h8l.ActCache,
    e: c_int,
    topk: c_int,
    k: c_int,
    inter: c_int,
    out_dt: mlx.mlx_dtype,
    shared_fuse: ?SharedFuse,
    shared_fused_out: *bool,
    det5_defer_opt: ?*tnx.hint8_moe_fused.Det5Deferred,
    s: Stream,
) !Array {
    const m = if (x_2d.ctx != null) mlx.getShape(x_2d)[0] else ac.m;
    const total_pairs = m * topk;
    shared_fused_out.* = false;

    if (x_2d.ctx != null and m <= moeDecodeMaxM() and w.cache != null and h4lI8CacheDecodeEnabled() and @rem(inter, 256) == 0 and @rem(k, 256) == 0) {
        const cp = try ensureHint4lI8Cache(w, e, inter, k, s);
        if (!g_h4l_i8_cache_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged HINT4L->INT8 resident expert cache (mode={s}, M={d}, E={d}, I={d})\n", .{
                @tagName(h4lI8CacheMode()),
                m,
                e,
                inter,
            });
        }
        const h8: @FieldType(RoutedExperts, "hint8") = .{
            .gate_up_q = cp.gu_i8,
            .gate_up_s = w.gate_up_s,
            .down_q = cp.dn_i8,
            .down_s = w.down_s,
        };
        return forwardRoutedHint8WithShared(x_2d, inds, scores, &h8, ac, e, topk, k, inter, out_dt, shared_fuse, shared_fused_out, s);
    }

    const inds_u32 = try flattenIndsU32(inds, total_pairs, s);
    defer _ = mlx.mlx_array_free(inds_u32);

    const min_grouped_m: c_int = groupedMinM();
    const xrot_dt: mlx.mlx_dtype = if (h8l.xrotF32Enabled()) .float32 else .bfloat16;
    if (x_2d.ctx != null and groupedMoeEnabled() and m >= min_grouped_m and m <= moeDecodeMaxM() and e <= 256 and total_pairs <= 256 and @rem(k, 256) == 0 and @rem(inter, 256) == 0) {
        _ = g_moe_gemv_calls.fetchAdd(1, .monotonic);
        if (!g_moe_hint4l_gemv_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged expert-grouped HINT4L-G{d} MoE decode GEMV (M={d}, E={d}, topk={d}, I={d})\n", .{ w.group_size, m, e, topk, inter });
        }
        const x_rot = if (h8l.xrotF32Enabled()) try ac.getRotF32(x_2d.ctx, x_2d, s) else try ac.getRotBf16(x_2d.ctx, x_2d, s);
        var grp = try tnx.hint8_moe_fused.moeGroupSmallM(inds_u32, total_pairs, e, s);
        defer grp.deinit();
        const y1 = try tnx.hint4l.moe.moeGroupedGemvHint4lB256(x_rot, w.gate_up_q, w.gate_up_m, w.gate_up_s, &grp, null, total_pairs, inter * 2, k, topk, true, w.group_size, out_dt, s);
        defer _ = mlx.mlx_array_free(y1);
        const act_rot = try tnx.hint8_moe_fused.swigluRotHint8(y1, xrot_dt, s);
        defer _ = mlx.mlx_array_free(act_rot);
        const y2_p = try tnx.hint4l.moe.moeGroupedGemvHint4lB256(act_rot, w.down_q, w.down_m, w.down_s, &grp, scores, total_pairs, k, inter, topk, false, w.group_size, out_dt, s);
        defer _ = mlx.mlx_array_free(y2_p);
        return try tnx.hint8_moe_fused.moeSumTopK(y2_p, m, k, topk, out_dt, s);
    }

    if (x_2d.ctx != null and m <= tnx.hint8_gemv.max_m) {
        _ = g_moe_gemv_calls.fetchAdd(1, .monotonic);
        if (w8a8MoeDecodeEnabled() and @rem(k, 256) == 0 and @rem(inter, 256) == 0 and tnx.refusalQuantActSmallM(x_2d) == null) {
            if (!g_moe_hint4l_gemv_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged W8A8 HINT4L-G{d} MoE decode GEMV (M={d}, E={d}, topk={d}, I={d})\n", .{ w.group_size, m, e, topk, inter });
            }
            const qx = try ac.getQuantSmallB256(x_2d.ctx, x_2d, s);
            const y1 = try tnx.hint4l.moe.moeGemvHint4lB256I8(qx.q, qx.s, w.gate_up_q, w.gate_up_m, w.gate_up_s, inds_u32, total_pairs, inter * 2, k, topk, true, w.group_size, out_dt, s);
            defer _ = mlx.mlx_array_free(y1);
            const fmt_i = tnx.hint8Format(@intCast(inter)) orelse return error.InvalidHint8Shape;
            var q_act = try tnx.hint8_moe_fused.swigluQuantHint8(y1, fmt_i, s);
            defer q_act.deinit();
            if (shared_fuse) |sf| {
                shared_fused_out.* = true;
                return try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSumSharedI8(q_act.q, q_act.s, w.down_q, w.down_m, w.down_s, inds_u32, scores, sf.s_down, sf.gate, m, k, inter, topk, w.group_size, out_dt, s);
            }
            return try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSumI8(q_act.q, q_act.s, w.down_q, w.down_m, w.down_s, inds_u32, scores, m, k, inter, topk, w.group_size, out_dt, s);
        }
        const x_rot = if (h8l.xrotF32Enabled()) try ac.getRotF32(x_2d.ctx, x_2d, s) else try ac.getRotBf16(x_2d.ctx, x_2d, s);
        if (moeM2FusEnabled() and w.group_size == 16 and mlx.mlx_array_dtype(w.gate_up_m) == .uint8 and mlx.mlx_array_dtype(w.down_m) == .uint8 and inter == 512 and topk <= 8 and @rem(k, 256) == 0) {
            if (!g_moe_hint4l_gemv_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged fused 2-launch m2fus HINT4L-M8 MoE decode GEMV (M={d}, E={d}, topk={d}, I={d})\n", .{ m, e, topk, inter });
            }
            const y1_gu = try tnx.hint4l.moe.moeGemvHint4lB256(x_rot, w.gate_up_q, w.gate_up_m, w.gate_up_s, inds_u32, total_pairs, inter * 2, k, topk, true, w.group_size, out_dt, s);
            defer _ = mlx.mlx_array_free(y1_gu);
            if (shared_fuse) |sf| {
                shared_fused_out.* = true;
                return try tnx.hint4l.moe.moeGemvHint4lStage2SwigluRotWsumShared(y1_gu, w.down_q, w.down_m, w.down_s, inds_u32, scores, sf.s_down, sf.gate, m, k, inter, topk, w.group_size, out_dt, s);
            }
            return try tnx.hint4l.moe.moeGemvHint4lStage2SwigluRotWsum(y1_gu, w.down_q, w.down_m, w.down_s, inds_u32, scores, m, k, inter, topk, w.group_size, out_dt, s);
        }
        if (!g_moe_hint4l_gemv_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged HINT4L-G{d} MoE decode GEMV (M={d}, E={d}, topk={d}, I={d})\n", .{ w.group_size, m, e, topk, inter });
        }
        const y1 = try tnx.hint4l.moe.moeGemvHint4lB256(x_rot, w.gate_up_q, w.gate_up_m, w.gate_up_s, inds_u32, total_pairs, inter * 2, k, topk, true, w.group_size, out_dt, s);
        defer _ = mlx.mlx_array_free(y1);
        const act_rot = try tnx.hint8_moe_fused.swigluRotHint8(y1, xrot_dt, s);
        defer _ = mlx.mlx_array_free(act_rot);
        if (shared_fuse) |sf| {
            shared_fused_out.* = true;
            return try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSumShared(act_rot, w.down_q, w.down_m, w.down_s, inds_u32, scores, sf.s_down, sf.gate, m, k, inter, topk, w.group_size, out_dt, s);
        }
        return try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSum(act_rot, w.down_q, w.down_m, w.down_s, inds_u32, scores, m, k, inter, topk, w.group_size, out_dt, s);
    }

    _ = g_moe_gemm_calls.fetchAdd(1, .monotonic);
    const fmt_k = tnx.hint8Format(@intCast(k)) orelse return error.InvalidHint8Shape;
    const fmt_i = tnx.hint8Format(@intCast(inter)) orelse return error.InvalidHint8Shape;
    const x_key: ?*anyopaque = if (x_2d.ctx != null) x_2d.ctx else ac.x_ctx;
    const qx = try ac.getQuant(x_key, x_2d, fmt_k, s);

    if (w.cache != null and @rem(inter, 256) == 0 and @rem(k, 256) == 0 and m >= h4lI8CacheMinM()) {
        const cp = try ensureHint4lI8Cache(w, e, inter, k, s);
        if (!g_h4l_i8_cache_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged HINT4L->INT8 resident expert cache (mode={s}, M={d}, E={d}, I={d})\n", .{
                @tagName(h4lI8CacheMode()),
                m,
                e,
                inter,
            });
        }
        var pr_cache = try preparePrefillRouting(inds_u32, total_pairs, e, topk, s);
        defer pr_cache.deinit();
        var q_act_cache = try tnx.hint8_moe_fused.coopGemmStage1SwigluQuantB256(qx.q, cp.gu_i8, qx.s, w.gate_up_s, pr_cache.tiles.tiles, pr_cache.tiles.count, pr_cache.rmap, total_pairs, pr_cache.tiles.max_tiles, inter, k, true, s);
        defer q_act_cache.deinit();
        if (det5_defer_opt) |d5| {
            d5.* = try tnx.hint8_moe_fused.coopGemmStage2Det5DeferredB256Bm(q_act_cache.q, cp.dn_i8, q_act_cache.s, w.down_s, pr_cache.tiles.tiles, pr_cache.tiles.count, pr_cache.order, scores, total_pairs, pr_cache.tiles.max_tiles, k, inter, m, topk, 64, s);
            return .{ .ctx = null };
        }
        return try tnx.hint8_moe_fused.coopGemmStage2ScatterB256(q_act_cache.q, cp.dn_i8, q_act_cache.s, w.down_s, pr_cache.tiles.tiles, pr_cache.tiles.count, pr_cache.order, scores, total_pairs, pr_cache.tiles.max_tiles, k, inter, m, topk, out_dt, s);
    }

    if (!g_moe_hint4l_gemm_logged.swap(true, .monotonic)) {
        log.info("[qwen4_hint8] engaged HINT4L-G{d} MoE prefill NAX GEMM (M={d}, E={d}, topk={d}, I={d})\n", .{ w.group_size, m, e, topk, inter });
    }

    const direct_nax = h4lDirectNaxEnabled();
    const min_unpack_m = unpackPrefillMinM();
    if (direct_nax and m >= 17 and (min_unpack_m == 0 or m < min_unpack_m) and @rem(inter, 256) == 0 and @rem(k, 256) == 0) {
        const prefill_chunk = moePrefillChunk();
        if (!g_h4l_direct_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged direct HINT4L-G{d} NAX Stage1+Stage2 prefill (M={d}, E={d}, topk={d}, I={d}, chunk={d})\n", .{ w.group_size, m, e, topk, inter, prefill_chunk });
        }
        if (prefill_chunk > 0 and m > prefill_chunk) {
            const n_chunks: usize = @intCast(@divTrunc(m + prefill_chunk - 1, prefill_chunk));
            const out_chunks = try std.heap.c_allocator.alloc(Array, n_chunks);
            defer std.heap.c_allocator.free(out_chunks);
            var n_built: usize = 0;
            errdefer for (out_chunks[0..n_built]) |arr| {
                _ = mlx.mlx_array_free(arr);
            };
            const nb_k = @divExact(k, 256);
            const st2 = [_]c_int{ 1, 1 };
            var tok_off: c_int = 0;
            while (tok_off < m) {
                const c_len = @min(prefill_chunk, m - tok_off);
                const c_pairs = c_len * topk;

                var q_sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(q_sl);
                try mlx.check(mlx.mlx_slice(&q_sl, qx.q, &[_]c_int{ tok_off, 0 }, 2, &[_]c_int{ tok_off + c_len, k }, 2, &st2, 2, s));
                var q_c = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(q_c);
                try mlx.check(mlx.mlx_contiguous(&q_c, q_sl, false, s));

                var xs_sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(xs_sl);
                try mlx.check(mlx.mlx_slice(&xs_sl, qx.s, &[_]c_int{ 0, tok_off }, 2, &[_]c_int{ nb_k, tok_off + c_len }, 2, &st2, 2, s));
                var xs_c = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(xs_c);
                try mlx.check(mlx.mlx_contiguous(&xs_c, xs_sl, false, s));

                var ind_sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ind_sl);
                try mlx.check(mlx.mlx_slice(&ind_sl, inds_u32, &[_]c_int{tok_off * topk}, 1, &[_]c_int{(tok_off + c_len) * topk}, 1, &[_]c_int{1}, 1, s));
                var inds_c = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(inds_c);
                try mlx.check(mlx.mlx_contiguous(&inds_c, ind_sl, false, s));

                var sc_sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sc_sl);
                try mlx.check(mlx.mlx_slice(&sc_sl, scores, &[_]c_int{ tok_off, 0 }, 2, &[_]c_int{ tok_off + c_len, topk }, 2, &st2, 2, s));
                var sc_c = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sc_c);
                try mlx.check(mlx.mlx_contiguous(&sc_c, sc_sl, false, s));

                var pr_c = try preparePrefillRouting(inds_c, c_pairs, e, topk, s);
                defer pr_c.deinit();

                var q_act_c = try tnx.hint4l.moe.coopGemmHint4lStage1SwigluQuantB256(q_c, w.gate_up_q, w.gate_up_m, xs_c, w.gate_up_s, pr_c.tiles.tiles, pr_c.tiles.count, pr_c.rmap, c_pairs, pr_c.tiles.max_tiles, inter, k, true, w.group_size, s);
                defer q_act_c.deinit();
                out_chunks[n_built] = try tnx.hint4l.moe.coopGemmHint4lStage2ScatterB256(q_act_c.q, w.down_q, w.down_m, q_act_c.s, w.down_s, pr_c.tiles.tiles, pr_c.tiles.count, pr_c.order, sc_c, c_pairs, pr_c.tiles.max_tiles, k, inter, c_len, topk, w.group_size, out_dt, s);
                n_built += 1;
                tok_off += c_len;
            }
            const out_vec = mlx.mlx_vector_array_new_data(out_chunks.ptr, n_built);
            defer _ = mlx.mlx_vector_array_free(out_vec);
            for (out_chunks[0..n_built]) |arr| _ = mlx.mlx_array_free(arr);
            n_built = 0;
            var y_cat = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(y_cat);
            try mlx.check(mlx.mlx_concatenate_axis(&y_cat, out_vec, 0, s));
            return y_cat;
        }

        var pr_d = try preparePrefillRouting(inds_u32, total_pairs, e, topk, s);
        defer pr_d.deinit();
        var q_act_d = try tnx.hint4l.moe.coopGemmHint4lStage1SwigluQuantB256(qx.q, w.gate_up_q, w.gate_up_m, qx.s, w.gate_up_s, pr_d.tiles.tiles, pr_d.tiles.count, pr_d.rmap, total_pairs, pr_d.tiles.max_tiles, inter, k, true, w.group_size, s);
        defer q_act_d.deinit();
        return try tnx.hint4l.moe.coopGemmHint4lStage2ScatterB256(q_act_d.q, w.down_q, w.down_m, q_act_d.s, w.down_s, pr_d.tiles.tiles, pr_d.tiles.count, pr_d.order, scores, total_pairs, pr_d.tiles.max_tiles, k, inter, m, topk, w.group_size, out_dt, s);
    }

    var pr = try preparePrefillRouting(inds_u32, total_pairs, e, topk, s);
    defer pr.deinit();

    if (min_unpack_m > 0 and (!direct_nax or m >= min_unpack_m) and @rem(inter, 256) == 0 and @rem(k, 256) == 0) {
        if (!g_h4l_unpack_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged HINT4L-G{d} unpack+HINT8 fused NAX prefill (M={d}, E={d}, topk={d}, I={d})\n", .{ w.group_size, m, e, topk, inter });
        }
        const gu_i8 = try tnx.hint4l.moe.unpackHint4lMoeToI8(w.gate_up_q, w.gate_up_m, e, inter * 2, k, w.group_size, s);
        var gu_freed = false;
        defer if (!gu_freed) {
            _ = mlx.mlx_array_free(gu_i8);
        };
        var q_act = try tnx.hint8_moe_fused.coopGemmStage1SwigluQuantB256(qx.q, gu_i8, qx.s, w.gate_up_s, pr.tiles.tiles, pr.tiles.count, pr.rmap, total_pairs, pr.tiles.max_tiles, inter, k, true, s);
        defer q_act.deinit();
        _ = mlx.mlx_array_free(gu_i8);
        gu_freed = true;

        const dn_i8 = try tnx.hint4l.moe.unpackHint4lMoeToI8(w.down_q, w.down_m, e, k, inter, w.group_size, s);
        defer _ = mlx.mlx_array_free(dn_i8);
        return try tnx.hint8_moe_fused.coopGemmStage2ScatterB256(q_act.q, dn_i8, q_act.s, w.down_s, pr.tiles.tiles, pr.tiles.count, pr.order, scores, total_pairs, pr.tiles.max_tiles, k, inter, m, topk, out_dt, s);
    }

    const y1_sorted = try tnx.hint4l.moe.coopGemmHint4lB256(qx.q, w.gate_up_q, w.gate_up_m, qx.s, w.gate_up_s, pr.tiles.tiles, pr.tiles.count, pr.rmap, total_pairs, pr.tiles.max_tiles, inter * 2, k, true, w.group_size, .float32, s);
    defer _ = mlx.mlx_array_free(y1_sorted);
    var q_act = try tnx.hint8_moe_fused.swigluQuantHint8(y1_sorted, fmt_i, s);
    defer q_act.deinit();
    return try tnx.hint4l.moe.coopGemmHint4lStage2ScatterB256(q_act.q, w.down_q, w.down_m, q_act.s, w.down_s, pr.tiles.tiles, pr.tiles.count, pr.order, scores, total_pairs, pr.tiles.max_tiles, k, inter, m, topk, w.group_size, out_dt, s);
}

pub fn forwardRoutedBf16(
    x_2d: Array,
    inds: Array, // [M, topk]
    scores: Array, // [M, topk]
    w: *const @FieldType(RoutedExperts, "bf16"),
    k: c_int,
    inter: c_int,
    e: c_int,
    layer_idx_opt: ?u32,
    num_layers: u32,
    s: Stream,
) !Array {
    var fused_unused = false;
    return forwardRoutedBf16WithShared(x_2d, inds, scores, w, k, inter, e, layer_idx_opt, num_layers, null, &fused_unused, s);
}

fn forwardRoutedBf16WithShared(
    x_2d: Array,
    inds: Array, // [M, topk]
    scores: Array, // [M, topk]
    w: *const @FieldType(RoutedExperts, "bf16"),
    k: c_int,
    inter: c_int,
    e: c_int,
    layer_idx_opt: ?u32,
    num_layers: u32,
    shared_fuse: ?SharedFuse,
    shared_fused_out: *bool,
    s: Stream,
) !Array {
    const m = mlx.getShape(x_2d)[0];
    const topk = mlx.getShape(inds)[1];
    if (m >= 1 and m <= 4 and !hessian.isActive() and mlx.streamIsGpu(s) and
        mlx.mlx_array_dtype(x_2d) == .bfloat16 and
        mlx.mlx_array_dtype(w.gate_up_nk) == .bfloat16 and
        mlx.mlx_array_dtype(w.down_nk) == .bfloat16 and
        @rem(k, 256) == 0 and @rem(inter, 256) == 0)
    {
        const total_pairs = m * topk;
        const inds_u32 = try flattenIndsU32(inds, total_pairs, s);
        defer _ = mlx.mlx_array_free(inds_u32);
        const act = try tnx.bf16_moe.moeGemvBf16Stage1Swiglu(x_2d, w.gate_up_nk, inds_u32, total_pairs, inter, k, topk, s);
        defer _ = mlx.mlx_array_free(act);
        if (shared_fuse) |sf| {
            if (mlx.mlx_array_dtype(sf.s_down) == .bfloat16) {
                shared_fused_out.* = true;
                return try tnx.bf16_moe.moeGemvBf16Stage2WsumShared(act, w.down_nk, inds_u32, scores, sf.s_down, sf.gate, m, k, inter, topk, s);
            }
        }
        return try tnx.bf16_moe.moeGemvBf16Stage2Wsum(act, w.down_nk, inds_u32, scores, m, k, inter, topk, s);
    }

    var gu_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gu_t);
    try mlx.check(mlx.mlx_transpose_axes(&gu_t, w.gate_up_nk, &[_]c_int{ 0, 2, 1 }, 3, s));
    var dn_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dn_t);
    try mlx.check(mlx.mlx_transpose_axes(&dn_t, w.down_nk, &[_]c_int{ 0, 2, 1 }, 3, s));

    var x_4d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_4d);
    try mlx.check(mlx.mlx_reshape(&x_4d, x_2d, &[_]c_int{ m, 1, 1, k }, 4, s));

    const empty = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(empty);
    var gu = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gu);
    // CRITICAL: Always pass sorted_indices = false!
    try mlx.check(mlx.mlx_gather_mm(&gu, x_4d, gu_t, empty, inds, false, s));

    var gu3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gu3);
    try mlx.check(mlx.mlx_reshape(&gu3, gu, &[_]c_int{ m, topk, inter * 2 }, 3, s));

    const st3 = [_]c_int{ 1, 1, 1 };
    var gate = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate);
    try mlx.check(mlx.mlx_slice(&gate, gu3, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ m, topk, inter }, 3, &st3, 3, s));
    var up = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(up);
    try mlx.check(mlx.mlx_slice(&up, gu3, &[_]c_int{ 0, 0, inter }, 3, &[_]c_int{ m, topk, inter * 2 }, 3, &st3, 3, s));

    const act = try swigluUnclamped(gate, up, s);
    defer _ = mlx.mlx_array_free(act);
    if (layer_idx_opt) |li| {
        if (hessian.isActive()) {
            try hessian.recordMoE(li, num_layers, x_2d, act, inds, m, k, inter, topk, e, s);
        }
    }

    var act4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act4);
    try mlx.check(mlx.mlx_reshape(&act4, act, &[_]c_int{ m, topk, 1, inter }, 4, s));

    var down = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(down);
    try mlx.check(mlx.mlx_gather_mm(&down, act4, dn_t, empty, inds, false, s));

    var down3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(down3);
    try mlx.check(mlx.mlx_reshape(&down3, down, &[_]c_int{ m, topk, k }, 3, s));

    var w3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w3);
    try mlx.check(mlx.mlx_reshape(&w3, scores, &[_]c_int{ m, topk, 1 }, 3, s));

    var weighted = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(weighted);
    try mlx.check(mlx.mlx_multiply(&weighted, down3, w3, s));

    var sum = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_sum_axis(&sum, weighted, 1, false, s));
    return sum;
}

pub fn forwardRoutedQ4(
    x_2d: Array, // [M, K]
    inds: Array, // [M, topk]
    scores: Array, // [M, topk]
    w: *const @FieldType(RoutedExperts, "q4"),
    k: c_int,
    inter: c_int,
    s: Stream,
) !Array {
    const m = mlx.getShape(x_2d)[0];
    const topk = mlx.getShape(inds)[1];

    var x_4d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_4d);
    try mlx.check(mlx.mlx_reshape(&x_4d, x_2d, &[_]c_int{ m, 1, 1, k }, 4, s));

    const empty = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(empty);
    var gu = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gu);
    // CRITICAL: Always pass sorted_indices = false and transpose_w = true!
    try mlx.check(mlx.mlx_gather_qmm(
        &gu,
        x_4d,
        w.gate_up_w,
        w.gate_up_s,
        w.gate_up_b,
        empty,
        inds,
        true,
        mlx.mlx_optional_int.some(@intCast(w.group_size)),
        mlx.mlx_optional_int.some(@intCast(w.bits)),
        "affine",
        .{ .ctx = null },
        false,
        s,
    ));

    var gu2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gu2);
    try mlx.check(mlx.mlx_reshape(&gu2, gu, &[_]c_int{ m * topk, inter * 2 }, 2, s));

    const act = try splitAndSwiglu2D(gu2, m * topk, inter, s);
    defer _ = mlx.mlx_array_free(act);

    var act4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act4);
    try mlx.check(mlx.mlx_reshape(&act4, act, &[_]c_int{ m, topk, 1, inter }, 4, s));

    var down = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(down);
    try mlx.check(mlx.mlx_gather_qmm(
        &down,
        act4,
        w.down_w,
        w.down_s,
        w.down_b,
        empty,
        inds,
        true,
        mlx.mlx_optional_int.some(@intCast(w.group_size)),
        mlx.mlx_optional_int.some(@intCast(w.bits)),
        "affine",
        .{ .ctx = null },
        false,
        s,
    ));

    var down3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(down3);
    try mlx.check(mlx.mlx_reshape(&down3, down, &[_]c_int{ m, topk, k }, 3, s));

    var w3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w3);
    try mlx.check(mlx.mlx_reshape(&w3, scores, &[_]c_int{ m, topk, 1 }, 3, s));

    var weighted = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(weighted);
    try mlx.check(mlx.mlx_multiply(&weighted, down3, w3, s));

    var sum = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_sum_axis(&sum, weighted, 1, false, s));
    return sum;
}

pub const MoeDeferMode = enum {
    none,
    moe_f32,
    det5,
};

pub const MoeForwardOut = union(enum) {
    merged: Array,
    deferred: struct {
        routed_f32: Array,
        s_down: Array,
        sg_logit: Array,
    },
    deferred_det5: struct {
        det5: tnx.hint8_moe_fused.Det5Deferred,
        s_down: Array,
        sg_logit: Array,
    },

    pub fn deinit(self: *MoeForwardOut) void {
        switch (self.*) {
            .merged => |*arr| cmm.freeArr(arr),
            .deferred => |*d| {
                cmm.freeArr(&d.routed_f32);
                cmm.freeArr(&d.s_down);
                cmm.freeArr(&d.sg_logit);
            },
            .deferred_det5 => |*d| {
                d.det5.deinit();
                cmm.freeArr(&d.s_down);
                cmm.freeArr(&d.sg_logit);
            },
        }
    }
};

pub fn forward(c: *const cfg_mod.Config, mw: *const MoeWeights, x: Array, s: Stream) !Array {
    return (try forwardAtLayer(c, mw, x, null, null, null, null, .none, s)).merged;
}

pub fn forwardWithRot(c: *const cfg_mod.Config, mw: *const MoeWeights, x: Array, x_rot_opt: ?Array, s: Stream) !Array {
    return (try forwardAtLayer(c, mw, x, x_rot_opt, null, null, null, .none, s)).merged;
}

pub fn forwardLayer(c: *const cfg_mod.Config, mw: *const MoeWeights, x: Array, layer_idx: u32, s: Stream) !Array {
    return (try forwardAtLayer(c, mw, x, null, null, null, layer_idx, .none, s)).merged;
}

pub fn forwardLayerWithRot(c: *const cfg_mod.Config, mw: *const MoeWeights, x: Array, x_rot_opt: ?Array, layer_idx: u32, s: Stream) !Array {
    return (try forwardAtLayer(c, mw, x, x_rot_opt, null, null, layer_idx, .none, s)).merged;
}

pub fn forwardLayerWithPreQuant(
    c: *const cfg_mod.Config,
    mw: *const MoeWeights,
    x: Array,
    x_rot_opt: ?Array,
    x_q_opt: ?Array,
    x_s_opt: ?Array,
    layer_idx: u32,
    s: Stream,
) !Array {
    return (try forwardAtLayer(c, mw, x, x_rot_opt, x_q_opt, x_s_opt, layer_idx, .none, s)).merged;
}

pub fn forwardLayerWithPreQuantDeferred(
    c: *const cfg_mod.Config,
    mw: *const MoeWeights,
    x: Array,
    x_rot_opt: ?Array,
    x_q_opt: ?Array,
    x_s_opt: ?Array,
    layer_idx: u32,
    defer_mode: MoeDeferMode,
    s: Stream,
) !MoeForwardOut {
    return forwardAtLayer(c, mw, x, x_rot_opt, x_q_opt, x_s_opt, layer_idx, defer_mode, s);
}

pub fn canSkipBf16Mixed(c: *const cfg_mod.Config, mw: *const MoeWeights, batch: c_int, seq_len: c_int, s: Stream) bool {
    if (batch != 1 or seq_len < 256 or !mlx.streamIsGpu(s) or !kit.mlx_device.naxAvailable() or hessian.isActive() or h8l.trunkQ4AllEnabled()) return false;
    if (c.hidden_size < 256 or @rem(c.hidden_size, 256) != 0) return false;
    if (!sharedS1FusedEnabled() or c.shared_expert_intermediate_size == 0 or @rem(c.shared_expert_intermediate_size, 256) != 0) return false;
    const sgu = mw.shared_gate_up orelse return false;
    if (sgu != .hint8 or mw.shared_down != .hint8) return false;
    const sgu_hw = sgu.hint8;
    const sdn_hw = mw.shared_down.hint8;
    if (sgu_hw.fmt.scale != .block or sgu_hw.fmt.h != 256 or sgu_hw.fmt.b != 256 or sgu_hw.fmt.wrow) return false;
    if (sdn_hw.fmt.scale != .block or sdn_hw.fmt.h != 256 or sdn_hw.fmt.b != 256) return false;
    if (sgu_hw.cols != c.hidden_size or sgu_hw.rows != 2 * c.shared_expert_intermediate_size or sdn_hw.cols != c.shared_expert_intermediate_size) return false;
    if (tnx.blockConfigFor(sdn_hw.fmt, seq_len, @intCast(sdn_hw.rows), @intCast(sdn_hw.cols)) == null) return false;
    if (!moeRouterI8Enabled() or mw.router_q.ctx == null or mw.router_s.ctx == null or mw.sg_rot_f32.ctx == null) return false;
    if (c.num_experts > 256 or c.num_experts_per_tok < 1 or c.num_experts_per_tok > 16 or c.num_experts < c.num_experts_per_tok) return false;
    return switch (mw.routed) {
        .hint8 => true,
        .hint4l => |*h4| h4.cache != null and seq_len >= h4lI8CacheMinM() and c.moe_intermediate_size > 0 and @rem(c.moe_intermediate_size, 256) == 0,
        else => false,
    };
}

fn forwardAtLayer(
    c: *const cfg_mod.Config,
    mw: *const MoeWeights,
    x: Array,
    x_rot_opt: ?Array,
    x_q_opt: ?Array,
    x_s_opt: ?Array,
    layer_idx_opt: ?u32,
    defer_mode: MoeDeferMode,
    s: Stream,
) !MoeForwardOut {
    const k: c_int = @intCast(c.hidden_size);
    const inter: c_int = @intCast(c.moe_intermediate_size);
    const e: c_int = @intCast(c.num_experts);
    const topk: c_int = @intCast(c.num_experts_per_tok);
    const b: c_int = if (x.ctx != null) mlx.getShape(x)[0] else 1;
    const seq: c_int = if (x.ctx != null) mlx.getShape(x)[1] else blk_seq: {
        const xq = x_q_opt orelse return error.MissingPreQuantizedInput;
        break :blk_seq mlx.getShape(xq)[0];
    };
    const m = b * seq;
    const x_dt: mlx.mlx_dtype = if (x.ctx != null) mlx.mlx_array_dtype(x) else .bfloat16;
    const out_dt: mlx.mlx_dtype = if (x_dt == .float32) .bfloat16 else x_dt;

    var x_2d = mlx.mlx_array_new();
    defer cmm.freeArr(&x_2d);
    if (x.ctx != null) {
        try mlx.check(mlx.mlx_reshape(&x_2d, x, &[_]c_int{ m, k }, 2, s));
    }

    // 5-dispatch decode MoE mega-fusion (M=1..16 unless groupedMoeEnabled and M >= groupedMinM, HINT4L routed + HINT8 shared + BF16 router/gate):
    //   1. moeRotRouterGate (rotates X + router GEMV + shared_expert_gate dot)
    //   2. moeRouterTopK    (softmax + topk + renormalize)
    //   3. moeGemvHint4lB256WithShared (routed Stage-1 + shared gate_up -> [M*topk + M, 2*inter])
    //   4. swigluRotHint8   (routed + shared SwiGLU + FWHT256 -> [M*topk + M, inter])
    //   5. moeGemvHint4lStage2WeightedSumInlineShared (routed Stage-2 wsum + shared down * sigmoid(gate))
    if (moeMegafuseEnabled() and mlx.streamIsGpu(s) and !hessian.isActive() and
        x.ctx != null and
        m <= tnx.hint8_gemv.max_m and (!groupedMoeEnabled() or m < groupedMinM()) and
        !w8a8MoeDecodeEnabled() and !moeM2FusEnabled() and
        x_rot_opt == null and x_dt == .bfloat16 and
        mw.routed == .hint4l and !(h4lI8CacheDecodeEnabled() and mw.routed.hint4l.cache != null) and mw.router == .bf16 and mw.shared_expert_gate == .bf16 and
        mw.shared_gate_up != null and mw.shared_gate_up.? == .hint8 and mw.shared_down == .hint8 and
        mw.shared_gate_up.?.hint8.fmt.scale == .block and mw.shared_down.hint8.fmt.scale == .block and
        c.shared_expert_intermediate_size == c.moe_intermediate_size and
        @rem(k, 256) == 0 and k <= 4096 and @rem(inter, 256) == 0 and @rem(e, 16) == 0)
    {
        const h4 = &mw.routed.hint4l;
        const sgu = &mw.shared_gate_up.?.hint8;
        const sdn = &mw.shared_down.hint8;
        const xrot_dt: mlx.mlx_dtype = if (h8l.xrotF32Enabled()) .float32 else .bfloat16;

        _ = g_moe_gemv_calls.fetchAdd(1, .monotonic);
        if (!g_moe_megafuse_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged 5-dispatch MoE mega-fusion (M={d}, E={d}, topk={d}, I={d})\n", .{ m, e, topk, inter });
        }

        var rrg = try tnx.hint8_moe_fused.moeRotRouterGate(x_2d, mw.router.bf16, mw.shared_expert_gate.bf16, xrot_dt, s);
        defer rrg.deinit();

        const routed = try routeTopK(rrg.r_logits, topk, out_dt, null, s);
        defer _ = mlx.mlx_array_free(routed.inds);
        defer _ = mlx.mlx_array_free(routed.scores);
        defer if (routed.gate_logit.ctx != null) {
            _ = mlx.mlx_array_free(routed.gate_logit);
        };

        const inds_u32 = try flattenIndsU32(routed.inds, m * topk, s);
        defer _ = mlx.mlx_array_free(inds_u32);

        const y1_all = try tnx.hint4l.moe.moeGemvHint4lB256WithShared(rrg.x_rot, h4.gate_up_q, h4.gate_up_m, h4.gate_up_s, inds_u32, sgu.q, sgu.s, m, inter * 2, k, topk, h4.group_size, out_dt, s);
        defer _ = mlx.mlx_array_free(y1_all);

        const act_rot_all = try tnx.hint8_moe_fused.swigluRotHint8(y1_all, xrot_dt, s);
        defer _ = mlx.mlx_array_free(act_rot_all);

        const tot_2d = try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSumInlineShared(act_rot_all, h4.down_q, h4.down_m, h4.down_s, inds_u32, routed.scores, sdn.q, sdn.s, rrg.sg_logit, m, k, inter, topk, h4.group_size, out_dt, s);
        defer _ = mlx.mlx_array_free(tot_2d);

        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_reshape(&out, tot_2d, &[_]c_int{ b, seq, k }, 3, s));
        return .{ .merged = out };
    }

    // 4/5-dispatch HINT8 decode MoE mega-fusion (M=1..16 unless groupedMoeEnabled and M >= groupedMinM, HINT8 routed + HINT8 shared + BF16 router/gate):
    //   5-dispatch (h8Megafuse5Enabled, high-occ):
    //     1. moeRotRouterGate (or h8l.matmul(router) when x_rot_opt != null)
    //     2. routeTopK (with RouterGate when x_rot_opt != null)
    //     3. moeGemvStage1WithShared (FUSED_MOE_MODE == 24) -> Y1 [M*(topk+1), 2*I]
    //     4. swigluRotHint8 -> ACT_ROT [M*(topk+1), I]
    //     5. moeGemvStage2WeightedSumInlineShared (MODE 5 WITH_SHARED=2) -> OUT [M, K]
    //   4-dispatch (h8MegafuseEnabled, legacy MODE 4):
    //     3+4 fused into moeGemvStage1SwigluRotWithShared -> ACT_ROT [M*(topk+1), I]
    const h8_mega4 = h8MegafuseEnabled();
    const h8_mega5_v2 = !h8_mega4 and h8Megafuse5V2Enabled();
    const h8_mega5 = !h8_mega4 and !h8_mega5_v2 and h8Megafuse5Enabled();
    if ((h8_mega4 or h8_mega5 or h8_mega5_v2) and mlx.streamIsGpu(s) and !hessian.isActive() and
        x.ctx != null and
        m >= 1 and m <= tnx.hint8_gemv.max_m and (!groupedMoeEnabled() or m < groupedMinM()) and
        !w8a8MoeDecodeEnabled() and
        x_dt == .bfloat16 and
        mw.routed == .hint8 and mw.router == .bf16 and mw.shared_expert_gate == .bf16 and
        mw.shared_gate_up != null and mw.shared_gate_up.? == .hint8 and mw.shared_down == .hint8 and
        mw.shared_gate_up.?.hint8.fmt.scale == .block and mw.shared_down.hint8.fmt.scale == .block and
        mw.shared_gate_up.?.hint8.fmt.b == 256 and mw.shared_down.hint8.fmt.b == 256 and
        c.shared_expert_intermediate_size == c.moe_intermediate_size and
        @rem(k, 256) == 0 and k <= 4096 and @rem(inter, 256) == 0 and
        (!h8_mega5_v2 or (x_rot_opt == null and m <= 7)) and
        (x_rot_opt != null or (e >= 16 and @rem(e, 16) == 0)))
    {
        const hw = &mw.routed.hint8;
        const sgu = &mw.shared_gate_up.?.hint8;
        const sdn = &mw.shared_down.hint8;
        const xrot_dt: mlx.mlx_dtype = if (x_rot_opt) |xr|
            mlx.mlx_array_dtype(xr)
        else if (h8l.xrotF32Enabled())
            .float32
        else
            .bfloat16;

        _ = g_moe_gemv_calls.fetchAdd(1, .monotonic);
        if (h8_mega5_v2) {
            if (!g_h8_megafuse5_v2_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged 5-dispatch weight-shared MoE mega-fusion V2 (M={d}, E={d}, topk={d}, I={d})\n", .{
                    m, e, topk, inter,
                });
            }
        } else if (h8_mega5) {
            if (!g_h8_megafuse5_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged 5-dispatch high-occ HINT8 MoE mega-fusion (M={d}, E={d}, topk={d}, I={d}, pre_rot={any})\n", .{
                    m, e, topk, inter, x_rot_opt != null,
                });
            }
        } else if (!g_h8_megafuse_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged 4-dispatch HINT8 MoE mega-fusion (M={d}, E={d}, topk={d}, I={d}, pre_rot={any})\n", .{
                m, e, topk, inter, x_rot_opt != null,
            });
        }

        var x_rot_owned: Array = .{ .ctx = null };
        defer cmm.freeArr(&x_rot_owned);
        var x_rot: Array = undefined;
        var inds_u32: Array = .{ .ctx = null };
        defer cmm.freeArr(&inds_u32);
        var scores: Array = .{ .ctx = null };
        defer cmm.freeArr(&scores);
        var sg_logit: Array = .{ .ctx = null };
        defer cmm.freeArr(&sg_logit);

        if (x_rot_opt) |xr_in| {
            x_rot = xr_in;
            if (moeFusedRouterEnabled() and topk >= 1 and topk <= 32 and e >= topk and e <= 2048) {
                if (!g_moe_fused_router_logged.swap(true, .monotonic)) {
                    log.info("[qwen4_hint8] engaged fused moeRouterTopKGate (M={d}, E={d}, topk={d}, K={d})\n", .{ m, e, topk, k });
                }
                const rt_fus = try tnx.hint8_moe_fused.moeRouterTopKGate(x_2d, mw.router.bf16, mw.shared_expert_gate.bf16, topk, out_dt, s);
                inds_u32 = rt_fus.inds_u32;
                scores = rt_fus.scores;
                sg_logit = rt_fus.sg_logit;
            } else {
                const r_logits = try h8l.matmul(x_2d, &mw.router, null, s);
                defer _ = mlx.mlx_array_free(r_logits);
                const routed = try routeTopK(r_logits, topk, out_dt, .{ .x = x_2d, .w = mw.shared_expert_gate.bf16 }, s);
                errdefer _ = mlx.mlx_array_free(routed.inds);
                scores = routed.scores;
                if (routed.gate_logit.ctx != null) {
                    sg_logit = routed.gate_logit;
                } else {
                    sg_logit = try h8l.matmul(x_2d, &mw.shared_expert_gate, null, s);
                }
                inds_u32 = try flattenIndsU32(routed.inds, m * topk, s);
                _ = mlx.mlx_array_free(routed.inds);
            }
        } else {
            var rrg = if (h8_mega5_v2)
                try tnx.hint8_moe_fused.moeRotRouterGateSharedM(x_2d, mw.router.bf16, mw.shared_expert_gate.bf16, xrot_dt, s)
            else
                try tnx.hint8_moe_fused.moeRotRouterGate(x_2d, mw.router.bf16, mw.shared_expert_gate.bf16, xrot_dt, s);
            var rrg_freed = false;
            errdefer if (!rrg_freed) rrg.deinit();
            var routed = try routeTopK(rrg.r_logits, topk, out_dt, null, s);
            defer cmm.freeArr(&routed.inds);
            defer cmm.freeArr(&routed.scores);
            defer cmm.freeArr(&routed.gate_logit);
            x_rot_owned = rrg.x_rot;
            rrg.x_rot = .{ .ctx = null };
            sg_logit = rrg.sg_logit;
            rrg.sg_logit = .{ .ctx = null };
            rrg.deinit();
            rrg_freed = true;
            x_rot = x_rot_owned;
            inds_u32 = try flattenIndsU32(routed.inds, m * topk, s);
            scores = routed.scores;
            routed.scores = .{ .ctx = null };
        }

        const act_rot_all = if (h8_mega5_v2) blk_s1_5v2: {
            const y1_all = try tnx.hint8_moe_fused.moeGemvStage1WithSharedM(
                x_rot,
                hw.gate_up_q,
                hw.gate_up_s,
                inds_u32,
                sgu.q,
                sgu.s,
                m,
                k,
                inter,
                topk,
                out_dt,
                s,
            );
            defer _ = mlx.mlx_array_free(y1_all);
            break :blk_s1_5v2 try tnx.hint8_moe_fused.swigluRotHint8(y1_all, xrot_dt, s);
        } else if (h8_mega5) blk_s1_5: {
            const y1_all = try tnx.hint8_moe_fused.moeGemvStage1WithShared(
                x_rot,
                hw.gate_up_q,
                hw.gate_up_s,
                inds_u32,
                sgu.q,
                sgu.s,
                m,
                k,
                inter,
                topk,
                out_dt,
                s,
            );
            defer _ = mlx.mlx_array_free(y1_all);
            break :blk_s1_5 try tnx.hint8_moe_fused.swigluRotHint8(y1_all, xrot_dt, s);
        } else try tnx.hint8_moe_fused.moeGemvStage1SwigluRotWithShared(
            x_rot,
            hw.gate_up_q,
            hw.gate_up_s,
            inds_u32,
            sgu.q,
            sgu.s,
            m,
            k,
            inter,
            topk,
            xrot_dt,
            s,
        );
        defer _ = mlx.mlx_array_free(act_rot_all);

        const tot_2d = try tnx.hint8_moe_fused.moeGemvStage2WeightedSumInlineShared(
            act_rot_all,
            hw.down_q,
            hw.down_s,
            inds_u32,
            scores,
            sdn.q,
            sdn.s,
            sg_logit,
            m,
            k,
            inter,
            topk,
            out_dt,
            s,
        );
        defer _ = mlx.mlx_array_free(tot_2d);

        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_reshape(&out, tot_2d, &[_]c_int{ b, seq, k }, 3, s));
        return .{ .merged = out };
    }

    const x_key: ?*anyopaque = if (x_2d.ctx != null) x_2d.ctx else if (x_q_opt) |xq| xq.ctx else null;
    var x_cache: h8l.ActCache = .{};
    defer x_cache.deinit();
    if (x_rot_opt) |xr| try x_cache.seedRot(x_key, m, k, xr);
    if (x_q_opt) |xq| {
        if (x_s_opt) |xs| try x_cache.seedQuantB256(x_key, k, xq, xs);
    }

    // Shared expert (on prefill fuse Stage-1+SwiGLU+H256+quant -> gemmI8Block when HINT8, else swigluQuantHint8 -> gemmI8Block; on decode fuse swigluRotHint8 -> gemvHint8PreRotated).
    var s_down = if (!h8l.trunkQ4AllEnabled() and m > tnx.hint8_gemv.max_m and mw.shared_gate_up != null and mw.shared_down == .hint8 and
        mw.shared_down.hint8.fmt.scale == .block and @rem(mw.shared_down.hint8.cols, 256) == 0 and
        @rem(c.shared_expert_intermediate_size, 256) == 0)
    blk_sf: {
        const dn_hw = &mw.shared_down.hint8;
        const s_inter: u32 = c.shared_expert_intermediate_size;
        const sh_s: Stream = if (moeSharedStreamEnabled() and m > tnx.hint8_gemv.max_m and mlx.streamIsGpu(s)) sharedGpuStream() else s;
        var q_sact = if (sharedS1FusedEnabled() and mlx.streamIsGpu(s) and kit.mlx_device.naxAvailable() and !hessian.isActive() and
            mw.shared_gate_up.? == .hint8 and
            mw.shared_gate_up.?.hint8.fmt.scale == .block and mw.shared_gate_up.?.hint8.fmt.h == 256 and mw.shared_gate_up.?.hint8.fmt.b == 256 and
            dn_hw.fmt.h == 256 and dn_hw.fmt.b == 256 and
            mw.shared_gate_up.?.hint8.cols == @as(u32, @intCast(k)) and
            mw.shared_gate_up.?.hint8.rows == 2 * s_inter and dn_hw.cols == s_inter)
        blk_fused_s1: {
            const sgu_hw = &mw.shared_gate_up.?.hint8;
            const qx = try x_cache.getQuant(x_key, x_2d, sgu_hw.fmt, s);
            break :blk_fused_s1 try tnx.hint8_moe_fused.gemmI8BlockSwigluQuant(qx.q, sgu_hw.q, qx.s, sgu_hw.s, sh_s);
        } else blk_unfused_s1: {
            if (x_2d.ctx == null) return error.MissingPreQuantizedInput;
            const s_gu = try h8l.matmul(x_2d, &mw.shared_gate_up.?, &x_cache, s);
            defer _ = mlx.mlx_array_free(s_gu);
            break :blk_unfused_s1 try tnx.hint8_moe_fused.swigluQuantHint8(s_gu, dn_hw.fmt, sh_s);
        };
        defer q_sact.deinit();
        const blk_cfg = tnx.blockConfigFor(dn_hw.fmt, m, @intCast(dn_hw.rows), @intCast(dn_hw.cols)) orelse return error.Hint8BlockConfigMissing;
        break :blk_sf try tnx.gemmI8Block(q_sact.q, dn_hw.q, q_sact.s, dn_hw.s, blk_cfg, out_dt, sh_s);
    } else if (x_2d.ctx != null and m <= tnx.hint8_gemv.max_m and mw.shared_gate_up != null and mw.shared_down == .hint8 and
        mw.shared_down.hint8.fmt.scale == .block and @rem(mw.shared_down.hint8.cols, 256) == 0 and
        @rem(c.shared_expert_intermediate_size, 256) == 0)
    blk_sd: {
        const s_gu = try h8l.matmul(x_2d, &mw.shared_gate_up.?, &x_cache, s);
        defer _ = mlx.mlx_array_free(s_gu);
        const dn_hw = &mw.shared_down.hint8;
        if (sharedSwfusEnabled() and m >= 1 and m <= 4 and dn_hw.cols == 512 and c.shared_expert_intermediate_size == 512) {
            break :blk_sd try tnx.hint8_decode.gemvHint8SwigluRotInput(s_gu, dn_hw.q, dn_hw.s, out_dt, s);
        }
        const use_dn_q4 = (dn_hw.decode_q4 != null and h8l.decodeQ4Eligible(m, @intCast(dn_hw.rows), @intCast(dn_hw.cols)));
        const xrot_dt: mlx.mlx_dtype = if (use_dn_q4) .bfloat16 else if (h8l.xrotF32Enabled()) .float32 else .bfloat16;
        const s_act_rot = try tnx.hint8_moe_fused.swigluRotHint8(s_gu, xrot_dt, s);
        defer _ = mlx.mlx_array_free(s_act_rot);
        if (use_dn_q4) {
            break :blk_sd try h8l.matmulWithPreRotated2d(s_act_rot, &mw.shared_down, 1, m, out_dt, s);
        }
        const nsg: c_int = if (dn_hw.rows <= 512) 2 else 4;
        break :blk_sd try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(s_act_rot, dn_hw.q, dn_hw.s, out_dt, nsg, s);
    } else blk_su: {
        if (x_2d.ctx == null) return error.MissingPreQuantizedInput;
        const s_act = if (mw.shared_gate_up) |*sgu| blk_sgu: {
            const s_gu = try h8l.matmul(x_2d, sgu, &x_cache, s);
            defer _ = mlx.mlx_array_free(s_gu);
            const s_inter: c_int = @intCast(c.shared_expert_intermediate_size);
            break :blk_sgu try splitAndSwiglu2D(s_gu, m, s_inter, s);
        } else blk_sep: {
            const s_gate = try h8l.matmul(x_2d, &mw.shared_gate, &x_cache, s);
            defer _ = mlx.mlx_array_free(s_gate);
            const s_up = try h8l.matmul(x_2d, &mw.shared_up, &x_cache, s);
            defer _ = mlx.mlx_array_free(s_up);
            break :blk_sep try swigluUnclamped(s_gate, s_up, s);
        };
        defer _ = mlx.mlx_array_free(s_act);
        break :blk_su try h8l.matmul(s_act, &mw.shared_down, null, s);
    };
    defer cmm.freeArr(&s_down);

    // Router (1-dispatch moeRouterTopKGate when BF16 router+gate & small M, else matmul + routeTopK)
    var inds_use: Array = .{ .ctx = null };
    defer cmm.freeArr(&inds_use);
    var scores_use: Array = .{ .ctx = null };
    defer cmm.freeArr(&scores_use);
    var sg_raw: Array = .{ .ctx = null };
    defer cmm.freeArr(&sg_raw);

    const can_fused_router = moeFusedRouterEnabled() and mlx.streamIsGpu(s) and
        x_2d.ctx != null and
        m >= 1 and m <= tnx.hint8_gemv.max_m and x_dt == .bfloat16 and
        mw.router == .bf16 and mw.shared_expert_gate == .bf16 and
        topk >= 1 and topk <= 32 and e >= topk and e <= 2048 and
        (mw.routed == .hint8 or mw.routed == .hint4l);

    const can_i8_router = moeRouterI8Enabled() and mlx.streamIsGpu(s) and
        kit.mlx_device.naxAvailable() and m > tnx.hint8_gemv.max_m and
        mw.router_q.ctx != null and mw.router_s.ctx != null and mw.sg_rot_f32.ctx != null and
        k >= 256 and @rem(k, 256) == 0 and e >= topk and e <= 256 and topk >= 1 and topk <= 16;

    const can_prefill_fused_router = moeRouterPrefillFusedEnabled() and mlx.streamIsGpu(s) and
        kit.mlx_device.naxAvailable() and x_2d.ctx != null and m > tnx.hint8_gemv.max_m and x_dt == .bfloat16 and
        mw.router == .bf16 and mw.shared_expert_gate == .bf16 and
        topk >= 1 and topk <= 16 and e >= topk and e <= 256 and @rem(k, 64) == 0 and
        (mw.routed == .hint8 or mw.routed == .hint4l);

    if (can_fused_router) {
        if (!g_moe_fused_router_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged fused moeRouterTopKGate (M={d}, E={d}, topk={d}, K={d})\n", .{ m, e, topk, k });
        }
        const rt_fus = try tnx.hint8_moe_fused.moeRouterTopKGate(x_2d, mw.router.bf16, mw.shared_expert_gate.bf16, topk, out_dt, s);
        inds_use = rt_fus.inds_u32;
        scores_use = rt_fus.scores;
        sg_raw = rt_fus.sg_logit;
    } else if (can_i8_router) {
        const fmt_r: h8l.Format = if (mw.shared_gate_up != null and mw.shared_gate_up.? == .hint8 and
            mw.shared_gate_up.?.hint8.fmt.scale == .block and
            mw.shared_gate_up.?.hint8.fmt.h == 256 and
            mw.shared_gate_up.?.hint8.fmt.b == 256)
            mw.shared_gate_up.?.hint8.fmt
        else
            .{ .h = 256, .scale = .block, .b = 256 };
        const qx = try x_cache.getQuant(x_key, x_2d, fmt_r, s);
        if (!g_moe_router_i8_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged HINT8 NAX fused moeRouterTopKGatePrefillI8 (M={d}, E={d}, topk={d}, K={d})\n", .{ m, e, topk, k });
        }
        const rt_i8 = try tnx.hint8_moe_fused.moeRouterTopKGatePrefillI8(qx.q, qx.s, mw.router_q, mw.router_s, mw.sg_rot_f32, topk, out_dt, s);
        inds_use = rt_i8.inds_u32;
        scores_use = rt_i8.scores;
        sg_raw = rt_i8.sg_logit;
    } else if (can_prefill_fused_router) {
        if (!g_moe_router_prefill_fused_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged fused moeRouterTopKGatePrefill (M={d}, E={d}, topk={d}, K={d})\n", .{ m, e, topk, k });
        }
        const rt_pf = try tnx.hint8_moe_fused.moeRouterTopKGatePrefill(x_2d, mw.router.bf16, mw.shared_expert_gate.bf16, topk, out_dt, s);
        inds_use = rt_pf.inds_u32;
        scores_use = rt_pf.scores;
        sg_raw = rt_pf.sg_logit;
    } else {
        if (x_2d.ctx == null) return error.MissingPreQuantizedInput;
        const r_logits = try h8l.matmul(x_2d, &mw.router, &x_cache, s);
        defer _ = mlx.mlx_array_free(r_logits);
        const rgate: ?router_kernel.RouterGate = switch (mw.shared_expert_gate) {
            .bf16 => |w_seg| .{ .x = x_2d, .w = w_seg },
            .hint8, .q4 => null,
        };
        const routed = try routeTopK(r_logits, topk, out_dt, rgate, s);
        inds_use = routed.inds;
        scores_use = routed.scores;
        if (routed.gate_logit.ctx != null) {
            sg_raw = routed.gate_logit;
        } else {
            sg_raw = try h8l.matmul(x_2d, &mw.shared_expert_gate, &x_cache, s);
        }
    }

    const use_fused_bf16_shared = (mw.routed == .bf16 and m <= 4 and !hessian.isActive() and mlx.streamIsGpu(s) and
        x_dt == .bfloat16 and out_dt == .bfloat16 and mlx.mlx_array_dtype(s_down) == .bfloat16 and
        mlx.mlx_array_dtype(mw.routed.bf16.gate_up_nk) == .bfloat16 and mlx.mlx_array_dtype(mw.routed.bf16.down_nk) == .bfloat16 and
        @rem(k, 256) == 0 and @rem(inter, 256) == 0);
    const use_fused_add_shared = mlx.streamIsGpu(s) and @rem(k, 4) == 0 and (mw.routed == .hint8 or mw.routed == .hint4l or mw.routed == .q4 or use_fused_bf16_shared);
    const can_det5_routed = switch (mw.routed) {
        .hint8 => true,
        .hint4l => |*h4| h4.cache != null and m >= h4lI8CacheMinM(),
        else => false,
    };
    const want_det5_defer = defer_mode == .det5 and can_det5_routed and tnx.hint8_moe_fused.isDet5Active() and
        use_fused_add_shared and out_dt == .bfloat16 and mlx.mlx_array_dtype(s_down) == .bfloat16 and
        m > moeDecodeMaxM() and @rem(inter, 256) == 0 and @rem(k, 256) == 0;
    const s2_fuse_shared = !want_det5_defer and moeS2FuseSharedEnabled() and mw.routed == .hint8;
    const routed_dt: mlx.mlx_dtype = if (!s2_fuse_shared and use_fused_add_shared and mw.routed != .bf16 and mw.routed != .q4 and m > moeDecodeMaxM() and @rem(inter, 256) == 0 and @rem(k, 256) == 0)
        .float32
    else
        out_dt;

    var sg_logit_2d = mlx.mlx_array_new();
    defer cmm.freeArr(&sg_logit_2d);
    const sg_for_fuse: Array = if (use_fused_add_shared and mlx.mlx_array_ndim(sg_raw) == 1)
        sg_raw
    else blk_sg2: {
        if (mlx.mlx_array_ndim(sg_raw) == 2) {
            try mlx.check(mlx.mlx_array_set(&sg_logit_2d, sg_raw));
        } else {
            try mlx.check(mlx.mlx_reshape(&sg_logit_2d, sg_raw, &[_]c_int{ m, 1 }, 2, s));
        }
        break :blk_sg2 sg_logit_2d;
    };

    const shared_fuse: ?SharedFuse = if (use_fused_add_shared and routed_dt == out_dt) .{ .s_down = s_down, .gate = sg_for_fuse } else null;
    var shared_fused = false;
    var det5_defer: tnx.hint8_moe_fused.Det5Deferred = .{};
    errdefer det5_defer.deinit();
    const det5_defer_ptr: ?*tnx.hint8_moe_fused.Det5Deferred = if (want_det5_defer) &det5_defer else null;

    var routed_out = switch (mw.routed) {
        .bf16 => |*bw| blk_bf16: {
            if (x_2d.ctx == null) return error.MissingPreQuantizedInput;
            break :blk_bf16 try forwardRoutedBf16WithShared(x_2d, inds_use, scores_use, bw, k, inter, e, layer_idx_opt, @intCast(c.num_hidden_layers), shared_fuse, &shared_fused, s);
        },
        .hint8 => |*hw| try forwardRoutedHint8WithSharedDeferred(x_2d, inds_use, scores_use, hw, &x_cache, e, topk, k, inter, routed_dt, shared_fuse, &shared_fused, det5_defer_ptr, s),
        .hint4l => |*h4| try forwardRoutedHint4lWithSharedDeferred(x_2d, inds_use, scores_use, h4, &x_cache, e, topk, k, inter, routed_dt, shared_fuse, &shared_fused, det5_defer_ptr, s),
        .q4 => |*qw| blk_q4: {
            if (x_2d.ctx == null) return error.MissingPreQuantizedInput;
            if (!g_moe_gemv_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged Q4-G{d} MoE gather_qmm (M={d}, E={d}, topk={d}, I={d})\n", .{ qw.group_size, m, e, topk, inter });
            }
            break :blk_q4 try forwardRoutedQ4(x_2d, inds_use, scores_use, qw, k, inter, s);
        },
    };
    defer cmm.freeArr(&routed_out);

    if (det5_defer.y_acc.ctx != null) {
        const d5_out = det5_defer;
        det5_defer = .{};
        const s_out = s_down;
        s_down = .{ .ctx = null };
        const g_out = if (mlx.mlx_array_ndim(sg_raw) == 1) blk_sg_1d_d5: {
            const g = sg_raw;
            sg_raw = .{ .ctx = null };
            break :blk_sg_1d_d5 g;
        } else blk_sg_2d_d5: {
            const g = sg_logit_2d;
            sg_logit_2d = .{ .ctx = null };
            break :blk_sg_2d_d5 g;
        };
        return .{ .deferred_det5 = .{
            .det5 = d5_out,
            .s_down = s_out,
            .sg_logit = g_out,
        } };
    }

    if (defer_mode == .moe_f32 and !shared_fused and use_fused_add_shared and routed_dt == .float32 and out_dt == .bfloat16 and mlx.mlx_array_dtype(s_down) == .bfloat16) {
        const r_out = routed_out;
        routed_out = .{ .ctx = null };
        const s_out = s_down;
        s_down = .{ .ctx = null };
        const g_out = if (mlx.mlx_array_ndim(sg_raw) == 1) blk_sg_1d: {
            const g = sg_raw;
            sg_raw = .{ .ctx = null };
            break :blk_sg_1d g;
        } else blk_sg_2d: {
            const g = sg_logit_2d;
            sg_logit_2d = .{ .ctx = null };
            break :blk_sg_2d g;
        };
        return .{ .deferred = .{
            .routed_f32 = r_out,
            .s_down = s_out,
            .sg_logit = g_out,
        } };
    }

    const tot_2d = if (shared_fused) blk_done: {
        var pass = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(pass);
        try mlx.check(mlx.mlx_array_set(&pass, routed_out));
        break :blk_done pass;
    } else if (use_fused_add_shared)
        try tnx.hint8_moe_fused.moeAddSharedGate(routed_out, s_down, sg_for_fuse, m, k, out_dt, s)
    else blk_fb: {
        var shared_out: Array = .{ .ctx = null };
        defer cmm.freeArr(&shared_out);
        if (try gates.fusedSigmoidGateMul(s, s_down, sg_for_fuse, 1)) |fast_sh| {
            shared_out = fast_sh;
        } else {
            var sg_sig = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sg_sig);
            try mlx.check(mlx.mlx_sigmoid(&sg_sig, sg_for_fuse, s));
            shared_out = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_multiply(&shared_out, s_down, sg_sig, s));
        }
        var sum_2d = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(sum_2d);
        try mlx.check(mlx.mlx_add(&sum_2d, routed_out, shared_out, s));
        break :blk_fb sum_2d;
    };
    defer _ = mlx.mlx_array_free(tot_2d);

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, tot_2d, &[_]c_int{ b, seq, k }, 3, s));
    return .{ .merged = out };
}

test "qwen4_hint8: resolveH4lI8CacheMode respects env overrides and RAM budget thresholds" {
    const gib: u64 = 1024 * 1024 * 1024;
    try std.testing.expectEqual(H4lI8CacheMode.off, resolveH4lI8CacheMode("0", 512 * gib));
    try std.testing.expectEqual(H4lI8CacheMode.lazy, resolveH4lI8CacheMode("1", 64 * gib));
    try std.testing.expectEqual(H4lI8CacheMode.eager, resolveH4lI8CacheMode(" 2 ", 64 * gib));
    try std.testing.expectEqual(H4lI8CacheMode.off, resolveH4lI8CacheMode(null, 96 * gib));
    try std.testing.expectEqual(H4lI8CacheMode.lazy, resolveH4lI8CacheMode(null, 128 * gib));
    try std.testing.expectEqual(H4lI8CacheMode.lazy, resolveH4lI8CacheMode(null, 191 * gib));
    try std.testing.expectEqual(H4lI8CacheMode.eager, resolveH4lI8CacheMode(null, 192 * gib));
    try std.testing.expectEqual(H4lI8CacheMode.eager, resolveH4lI8CacheMode(null, 512 * gib));
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "qwen4_hint8: h4lI8CacheDecodeEnabled defaults true when cache enabled and respects =0/=1 overrides" {
    try std.testing.expect(!resolveH4lI8CacheDecode(.off, null));
    try std.testing.expect(!resolveH4lI8CacheDecode(.off, "1"));
    try std.testing.expect(!resolveH4lI8CacheDecode(.off, "0"));

    try std.testing.expect(resolveH4lI8CacheDecode(.lazy, null));
    try std.testing.expect(resolveH4lI8CacheDecode(.lazy, "1"));
    try std.testing.expect(!resolveH4lI8CacheDecode(.lazy, "0"));
    try std.testing.expect(!resolveH4lI8CacheDecode(.lazy, " 0 "));

    try std.testing.expect(resolveH4lI8CacheDecode(.eager, null));
    try std.testing.expect(resolveH4lI8CacheDecode(.eager, "1"));
    try std.testing.expect(!resolveH4lI8CacheDecode(.eager, "0"));

    try std.testing.expect(!resolveH4lKeepPacked(null));
    try std.testing.expect(!resolveH4lKeepPacked("0"));
    try std.testing.expect(resolveH4lKeepPacked("1"));
    try std.testing.expect(resolveH4lKeepPacked(" 1 "));

    // Exercise h4lI8CacheDecodeEnabled() + atomic caching with env overrides, then restore state.
    const prev_mode = g_h4l_i8_cache_mode.load(.monotonic);
    const prev_dec = g_h4l_i8_cache_decode_flag.load(.monotonic);
    const prev_keep = g_h4l_keep_packed_flag.load(.monotonic);
    const prev_env_opt: ?[:0]const u8 = if (std.c.getenv("MLX_SERVE_QWEN4_H4L_I8_CACHE_DECODE")) |v|
        try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0)
    else
        null;
    defer {
        if (prev_env_opt) |prev_v| {
            _ = setenv("MLX_SERVE_QWEN4_H4L_I8_CACHE_DECODE", prev_v.ptr, 1);
            std.testing.allocator.free(prev_v);
        } else {
            _ = unsetenv("MLX_SERVE_QWEN4_H4L_I8_CACHE_DECODE");
        }
        g_h4l_i8_cache_mode.store(prev_mode, .monotonic);
        g_h4l_i8_cache_decode_flag.store(prev_dec, .monotonic);
        g_h4l_keep_packed_flag.store(prev_keep, .monotonic);
    }

    g_h4l_i8_cache_mode.store(@backingInt(H4lI8CacheMode.eager) + 1, .monotonic);

    _ = unsetenv("MLX_SERVE_QWEN4_H4L_I8_CACHE_DECODE");
    g_h4l_i8_cache_decode_flag.store(0, .monotonic);
    g_h4l_keep_packed_flag.store(1, .monotonic);
    try std.testing.expect(h4lI8CacheDecodeEnabled());
    try std.testing.expect(shouldReclaimHint4lPacked());

    _ = setenv("MLX_SERVE_QWEN4_H4L_I8_CACHE_DECODE", "0", 1);
    g_h4l_i8_cache_decode_flag.store(0, .monotonic);
    try std.testing.expect(!h4lI8CacheDecodeEnabled());
    try std.testing.expect(!shouldReclaimHint4lPacked());

    _ = setenv("MLX_SERVE_QWEN4_H4L_I8_CACHE_DECODE", "1", 1);
    g_h4l_i8_cache_decode_flag.store(0, .monotonic);
    try std.testing.expect(h4lI8CacheDecodeEnabled());
    try std.testing.expect(shouldReclaimHint4lPacked());
}

test "qwen4_hint8: h8MegafuseEnabled defaults false and respects =0/=1 overrides" {
    const prev_flag = g_h8_megafuse_flag.load(.monotonic);
    const prev_env_opt: ?[:0]const u8 = if (std.c.getenv("MLX_SERVE_QWEN4_H8_MEGAFUSE")) |v|
        try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0)
    else
        null;
    defer {
        if (prev_env_opt) |prev_v| {
            _ = setenv("MLX_SERVE_QWEN4_H8_MEGAFUSE", prev_v.ptr, 1);
            std.testing.allocator.free(prev_v);
        } else {
            _ = unsetenv("MLX_SERVE_QWEN4_H8_MEGAFUSE");
        }
        g_h8_megafuse_flag.store(prev_flag, .monotonic);
    }

    _ = unsetenv("MLX_SERVE_QWEN4_H8_MEGAFUSE");
    g_h8_megafuse_flag.store(0, .monotonic);
    try std.testing.expect(!h8MegafuseEnabled());

    _ = setenv("MLX_SERVE_QWEN4_H8_MEGAFUSE", "0", 1);
    g_h8_megafuse_flag.store(0, .monotonic);
    try std.testing.expect(!h8MegafuseEnabled());

    _ = setenv("MLX_SERVE_QWEN4_H8_MEGAFUSE", "1", 1);
    g_h8_megafuse_flag.store(0, .monotonic);
    try std.testing.expect(h8MegafuseEnabled());
}

test "qwen4_hint8: moeFusedRouterEnabled defaults false and moeS1ReuseRotEnabled defaults false" {
    const testEnvBool = struct {
        fn check(env_name: [*:0]const u8, flag: *std.atomic.Value(u8), pred: *const fn () bool, default_val: bool) !void {
            const prev_flag = flag.load(.monotonic);
            const prev_env_opt: ?[:0]const u8 = if (std.c.getenv(env_name)) |v|
                try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0)
            else
                null;
            defer {
                if (prev_env_opt) |prev_v| {
                    _ = setenv(env_name, prev_v.ptr, 1);
                    std.testing.allocator.free(prev_v);
                } else {
                    _ = unsetenv(env_name);
                }
                flag.store(prev_flag, .monotonic);
            }

            _ = unsetenv(env_name);
            flag.store(0, .monotonic);
            try std.testing.expectEqual(default_val, pred());

            _ = setenv(env_name, "0", 1);
            flag.store(0, .monotonic);
            try std.testing.expect(!pred());

            _ = setenv(env_name, "1", 1);
            flag.store(0, .monotonic);
            try std.testing.expect(pred());
        }
    }.check;

    try testEnvBool("MLX_SERVE_QWEN4_MOE_FUSED_ROUTER", &g_moe_fused_router_flag, &moeFusedRouterEnabled, false);
    try testEnvBool("MLX_SERVE_QWEN4_MOE_ROUTER_PREFILL_FUSED", &g_moe_router_prefill_fused_flag, &moeRouterPrefillFusedEnabled, false);
    try testEnvBool("MLX_SERVE_QWEN4_MOE_S1_REUSE_ROT", &g_moe_s1_reuse_rot_flag, &moeS1ReuseRotEnabled, false);
    try testEnvBool("MLX_SERVE_QWEN4_MOE_S2_FUSE_SHARED", &g_moe_s2_fuse_shared_flag, &moeS2FuseSharedEnabled, false);
    try testEnvBool("MLX_SERVE_QWEN4_SHARED_S1_FUSED", &g_shared_s1_fused_flag, &sharedS1FusedEnabled, false);
    try testEnvBool("MLX_SERVE_QWEN4_MOE_DEDUP_S1", &g_moe_dedup_s1_flag, &moeDedupS1Enabled, false);
    try testEnvBool("MLX_SERVE_QWEN4_MOE_DEDUP_S2", &g_moe_dedup_s2_flag, &moeDedupS2Enabled, false);
    try testEnvBool("MLX_SERVE_QWEN4_H8_MEGAFUSE5_V2", &g_h8_megafuse5_v2_flag, &h8Megafuse5V2Enabled, false);
    try testEnvBool("MLX_SERVE_QWEN4_MOE_SHARED_STREAM", &g_moe_shared_stream_flag, &moeSharedStreamEnabled, false);
}

test "qwen4_hint8: hint8PrefillBm parses 32, 64, 128 and defaults to 64" {
    const prev_env_opt: ?[:0]const u8 = if (std.c.getenv("TNX_MOE_BM")) |v|
        try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0)
    else
        null;
    defer {
        if (prev_env_opt) |prev_v| {
            _ = setenv("TNX_MOE_BM", prev_v.ptr, 1);
            std.testing.allocator.free(prev_v);
        } else {
            _ = unsetenv("TNX_MOE_BM");
        }
    }

    _ = unsetenv("TNX_MOE_BM");
    try std.testing.expectEqual(@as(c_int, 64), hint8PrefillBm());
    _ = setenv("TNX_MOE_BM", "32", 1);
    try std.testing.expectEqual(@as(c_int, 32), hint8PrefillBm());
    _ = setenv("TNX_MOE_BM", "128", 1);
    try std.testing.expectEqual(@as(c_int, 128), hint8PrefillBm());
    _ = setenv("TNX_MOE_BM", " 64 ", 1);
    try std.testing.expectEqual(@as(c_int, 64), hint8PrefillBm());
}

test "qwen4_hint8: h8Megafuse5Enabled respects =0/=1 overrides" {
    const prev_flag = g_h8_megafuse5_flag.load(.monotonic);
    const prev_env_opt: ?[:0]const u8 = if (std.c.getenv("MLX_SERVE_QWEN4_H8_MEGAFUSE5")) |v|
        try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0)
    else
        null;
    defer {
        if (prev_env_opt) |prev_v| {
            _ = setenv("MLX_SERVE_QWEN4_H8_MEGAFUSE5", prev_v.ptr, 1);
            std.testing.allocator.free(prev_v);
        } else {
            _ = unsetenv("MLX_SERVE_QWEN4_H8_MEGAFUSE5");
        }
        g_h8_megafuse5_flag.store(prev_flag, .monotonic);
    }

    _ = unsetenv("MLX_SERVE_QWEN4_H8_MEGAFUSE5");
    g_h8_megafuse5_flag.store(0, .monotonic);
    try std.testing.expect(!h8Megafuse5Enabled());

    _ = setenv("MLX_SERVE_QWEN4_H8_MEGAFUSE5", "0", 1);
    g_h8_megafuse5_flag.store(0, .monotonic);
    try std.testing.expect(!h8Megafuse5Enabled());

    _ = setenv("MLX_SERVE_QWEN4_H8_MEGAFUSE5", "1", 1);
    g_h8_megafuse5_flag.store(0, .monotonic);
    try std.testing.expect(h8Megafuse5Enabled());
}

test "gpu-q4h8: moeRouterTopKGate parity and 40L A/B microbench" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();

    const mkBf = struct {
        fn run(seed: u64, sh: []const c_int, sc: f32, st: Stream) !Array {
            var rk = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rk);
            try mlx.check(mlx.mlx_random_key(&rk, seed));
            const lo = mlx.mlx_array_new_float(-sc);
            defer _ = mlx.mlx_array_free(lo);
            const hi = mlx.mlx_array_new_float(sc);
            defer _ = mlx.mlx_array_free(hi);
            var f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(f);
            try mlx.check(mlx.mlx_random_uniform(&f, lo, hi, sh.ptr, sh.len, .float32, rk, st));
            var bf = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(bf);
            try mlx.check(mlx.mlx_astype(&bf, f, .bfloat16, st));
            try mlx.check(mlx.mlx_array_eval(bf));
            return bf;
        }
    }.run;

    for ([_]c_int{ 16, 256 }) |e_cnt| {
        const wr_w = try mkBf(0x6301 + @as(u64, @intCast(e_cnt)), &[_]c_int{ 2048, e_cnt }, 0.2, s);
        defer _ = mlx.mlx_array_free(wr_w);
        const wsg_w = try mkBf(0x6302 + @as(u64, @intCast(e_cnt)), &[_]c_int{ 2048, 1 }, 0.2, s);
        defer _ = mlx.mlx_array_free(wsg_w);
        for ([_]c_int{ 1, 3, 5 }) |m_rows| {
            const x_in = try mkBf(0x6310 + @as(u64, @intCast(m_rows * 100 + e_cnt)), &[_]c_int{ m_rows, 2048 }, 0.5, s);
            defer _ = mlx.mlx_array_free(x_in);

            const fus = try tnx.hint8_moe_fused.moeRouterTopKGate(x_in, wr_w, wsg_w, 8, .bfloat16, s);
            defer @constCast(&fus).deinit();

            var rl_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rl_ref);
            try mlx.check(mlx.mlx_matmul(&rl_ref, x_in, wr_w, s));
            const rt_ref = try routeTopK(rl_ref, 8, .bfloat16, .{ .x = x_in, .w = wsg_w }, s);
            defer _ = mlx.mlx_array_free(rt_ref.inds);
            defer _ = mlx.mlx_array_free(rt_ref.scores);
            defer if (rt_ref.gate_logit.ctx != null) {
                _ = mlx.mlx_array_free(rt_ref.gate_logit);
            };
            var sg_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sg_ref);
            if (rt_ref.gate_logit.ctx != null) {
                try mlx.check(mlx.mlx_array_set(&sg_ref, rt_ref.gate_logit));
            } else {
                try mlx.check(mlx.mlx_matmul(&sg_ref, x_in, wsg_w, s));
            }

            const inds_ref = try flattenIndsU32(rt_ref.inds, m_rows * 8, s);
            defer _ = mlx.mlx_array_free(inds_ref);
            var ig_i32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ig_i32);
            try mlx.check(mlx.mlx_astype(&ig_i32, fus.inds_u32, .int32, s));
            var ir_i32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ir_i32);
            try mlx.check(mlx.mlx_astype(&ir_i32, inds_ref, .int32, s));
            try mlx.check(mlx.mlx_array_eval(ig_i32));
            try mlx.check(mlx.mlx_array_eval(ir_i32));
            const ig_p = mlx.mlx_array_data_int32(ig_i32).?;
            const ir_p = mlx.mlx_array_data_int32(ir_i32).?;
            try std.testing.expectEqualSlices(i32, ir_p[0..@intCast(m_rows * 8)], ig_p[0..@intCast(m_rows * 8)]);

            var f_sc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(f_sc);
            try mlx.check(mlx.mlx_astype(&f_sc, fus.scores, .float32, s));
            var r_sc_flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(r_sc_flat);
            try mlx.check(mlx.mlx_reshape(&r_sc_flat, rt_ref.scores, &[_]c_int{m_rows * 8}, 1, s));
            var r_sc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(r_sc);
            try mlx.check(mlx.mlx_astype(&r_sc, r_sc_flat, .float32, s));
            try mlx.check(mlx.mlx_array_eval(f_sc));
            try mlx.check(mlx.mlx_array_eval(r_sc));
            const fp = mlx.mlx_array_data_float32(f_sc).?;
            const rp = mlx.mlx_array_data_float32(r_sc).?;
            var dot: f64 = 0.0;
            var na: f64 = 0.0;
            var nb: f64 = 0.0;
            for (0..@intCast(m_rows * 8)) |idx| {
                const gv: f64 = fp[idx];
                const rv: f64 = rp[idx];
                dot += gv * rv;
                na += gv * gv;
                nb += rv * rv;
            }
            const cos_sc = dot / (@sqrt(na * nb) + 1e-30);
            try std.testing.expect(cos_sc >= 0.99999);

            // 40-layer A/B timing (20 rounds x 40 layers)
            const nowNs = struct {
                fn run() u64 {
                    var ts: std.c.timespec = undefined;
                    _ = std.c.clock_gettime(.MONOTONIC, &ts);
                    return @intCast(@as(u128, @intCast(ts.sec)) * 1_000_000_000 + @as(u128, @intCast(ts.nsec)));
                }
            }.run;

            // Warmup
            {
                const w0 = try tnx.hint8_moe_fused.moeRouterTopKGate(x_in, wr_w, wsg_w, 8, .bfloat16, s);
                defer @constCast(&w0).deinit();
                try mlx.check(mlx.mlx_array_eval(w0.scores));
                var rl0 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(rl0);
                try mlx.check(mlx.mlx_matmul(&rl0, x_in, wr_w, s));
                const rt0 = try routeTopK(rl0, 8, .bfloat16, .{ .x = x_in, .w = wsg_w }, s);
                defer _ = mlx.mlx_array_free(rt0.inds);
                defer _ = mlx.mlx_array_free(rt0.scores);
                defer if (rt0.gate_logit.ctx != null) {
                    _ = mlx.mlx_array_free(rt0.gate_logit);
                };
                try mlx.check(mlx.mlx_array_eval(rt0.scores));
            }

            var t_fus_b_ns: u64 = 0;
            var t_fus_e_ns: u64 = 0;
            var t_ref_b_ns: u64 = 0;
            var t_ref_e_ns: u64 = 0;
            const reps: usize = 6;
            for (0..reps) |_| {
                var fus_arrs: [40]tnx.hint8_moe_fused.RouterTopKGateOut = undefined;
                const tf0 = nowNs();
                for (0..40) |li| {
                    fus_arrs[li] = try tnx.hint8_moe_fused.moeRouterTopKGate(x_in, wr_w, wsg_w, 8, .bfloat16, s);
                }
                const tf1 = nowNs();
                {
                    var ev_list: [120]Array = undefined;
                    for (0..40) |li| {
                        ev_list[li * 3 + 0] = fus_arrs[li].inds_u32;
                        ev_list[li * 3 + 1] = fus_arrs[li].scores;
                        ev_list[li * 3 + 2] = fus_arrs[li].sg_logit;
                    }
                    const ev_v = mlx.mlx_vector_array_new_data(&ev_list, ev_list.len);
                    defer _ = mlx.mlx_vector_array_free(ev_v);
                    try mlx.check(mlx.mlx_eval(ev_v));
                }
                const tf2 = nowNs();
                for (0..40) |li| fus_arrs[li].deinit();
                t_fus_b_ns += tf1 - tf0;
                t_fus_e_ns += tf2 - tf1;

                var ref_inds: [40]Array = undefined;
                var ref_sc: [40]Array = undefined;
                var ref_sg: [40]Array = undefined;
                const tr0 = nowNs();
                for (0..40) |li| {
                    var rl_r = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(rl_r);
                    try mlx.check(mlx.mlx_matmul(&rl_r, x_in, wr_w, s));
                    const rt_r = try routeTopK(rl_r, 8, .bfloat16, .{ .x = x_in, .w = wsg_w }, s);
                    ref_sc[li] = rt_r.scores;
                    ref_inds[li] = try flattenIndsU32(rt_r.inds, m_rows * 8, s);
                    _ = mlx.mlx_array_free(rt_r.inds);
                    if (rt_r.gate_logit.ctx != null) {
                        ref_sg[li] = rt_r.gate_logit;
                    } else {
                        ref_sg[li] = try h8l.matmul(x_in, &LinearWeight{ .bf16 = wsg_w }, null, s);
                    }
                }
                const tr1 = nowNs();
                {
                    var ev_list: [120]Array = undefined;
                    for (0..40) |li| {
                        ev_list[li * 3 + 0] = ref_inds[li];
                        ev_list[li * 3 + 1] = ref_sc[li];
                        ev_list[li * 3 + 2] = ref_sg[li];
                    }
                    const ev_v = mlx.mlx_vector_array_new_data(&ev_list, ev_list.len);
                    defer _ = mlx.mlx_vector_array_free(ev_v);
                    try mlx.check(mlx.mlx_eval(ev_v));
                }
                const tr2 = nowNs();
                for (0..40) |li| {
                    _ = mlx.mlx_array_free(ref_inds[li]);
                    _ = mlx.mlx_array_free(ref_sc[li]);
                    _ = mlx.mlx_array_free(ref_sg[li]);
                }
                t_ref_b_ns += tr1 - tr0;
                t_ref_e_ns += tr2 - tr1;
            }
            const rf: f64 = @floatFromInt(reps);
            std.debug.print(
                "  moeRouterTopKGate 40L batched (E={d}, M={d}): fused=(b={d:.2}+e={d:.2}={d:.2}ms) | unfused=(b={d:.2}+e={d:.2}={d:.2}ms)\n",
                .{
                    e_cnt,
                    m_rows,
                    @as(f64, @floatFromInt(t_fus_b_ns)) / (rf * 1e6),
                    @as(f64, @floatFromInt(t_fus_e_ns)) / (rf * 1e6),
                    @as(f64, @floatFromInt(t_fus_b_ns + t_fus_e_ns)) / (rf * 1e6),
                    @as(f64, @floatFromInt(t_ref_b_ns)) / (rf * 1e6),
                    @as(f64, @floatFromInt(t_ref_e_ns)) / (rf * 1e6),
                    @as(f64, @floatFromInt(t_ref_b_ns + t_ref_e_ns)) / (rf * 1e6),
                },
            );
        }
    }
}

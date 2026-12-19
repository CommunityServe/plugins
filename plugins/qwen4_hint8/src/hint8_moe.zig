//! Mixture-of-Experts layer for Qwen4-35B-A3B:
//!   - Router: softmax + topk + renormalize (`kit.blocks.moe.router_kernel.moeRouterTopK` + chain fallback)
//!   - Shared expert: unclamped SiLU gated + sigmoid scalar gate (`shared_expert_gate`)
//!   - Routed experts:
//!       * BF16: `mlx_gather_mm(..., sorted_indices = false)`
//!       * HINT8 (`I8-H256-B256F`, `WS [E, N, K/256]`):
//!           - Decode / small batch (`M <= 16`): `qwen4_h8_moe_gemv` / `moeGemvStage2WeightedSum`
//!           - Prefill (`M > 16`): `scanTiles` + fused Stage-1 SwiGLU+quant + Stage-2 scatter
//!       * HINT4 (`L4G16-H256-B256F` / `L4G32-H256-B256F`, `U8 + U64/U32 mscales + F32 scales`):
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
    gu_v: Array = .{ .ctx = null },
    dn_v: Array = .{ .ctx = null },

    pub fn deinit(self: *Hint4lI8Cache) void {
        cmm.freeArr(&self.gu_v);
        cmm.freeArr(&self.dn_v);
        cmm.freeArr(&self.gu_i8);
        cmm.freeArr(&self.dn_i8);
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }
};

pub const Hint8OneExpView = struct {
    gu_v: Array = .{ .ctx = null },
    gus_v: Array = .{ .ctx = null },
    dn_v: Array = .{ .ctx = null },
    dns_v: Array = .{ .ctx = null },

    pub fn deinit(self: *Hint8OneExpView) void {
        cmm.freeArr(&self.gu_v);
        cmm.freeArr(&self.gus_v);
        cmm.freeArr(&self.dn_v);
        cmm.freeArr(&self.dns_v);
    }
};

pub const Hint4lOneExpView = struct {
    gu_v: Array = .{ .ctx = null },
    gum_v: Array = .{ .ctx = null },
    gus_v: Array = .{ .ctx = null },
    dn_v: Array = .{ .ctx = null },
    dnm_v: Array = .{ .ctx = null },
    dns_v: Array = .{ .ctx = null },

    pub fn deinit(self: *Hint4lOneExpView) void {
        cmm.freeArr(&self.gu_v);
        cmm.freeArr(&self.gum_v);
        cmm.freeArr(&self.gus_v);
        cmm.freeArr(&self.dn_v);
        cmm.freeArr(&self.dnm_v);
        cmm.freeArr(&self.dns_v);
    }
};

pub const Hint8Experts = struct {
    gate_up_q: Array, // [E, 2*I, K] int8
    gate_up_s: Array, // [E, 2*I, K/256] f32
    down_q: Array, // [E, K, I] int8
    down_s: Array, // [E, K, I/256] f32
    one_exp: ?Hint8OneExpView = null,

    pub inline fn decodeGuQ(self: *const Hint8Experts) Array {
        if (moe1ExpViewEnabled()) {
            if (self.one_exp) |*ov| if (ov.gu_v.ctx != null) return ov.gu_v;
        }
        return self.gate_up_q;
    }

    pub inline fn decodeGuS(self: *const Hint8Experts) Array {
        if (moe1ExpViewEnabled()) {
            if (self.one_exp) |*ov| if (ov.gus_v.ctx != null) return ov.gus_v;
        }
        return self.gate_up_s;
    }

    pub inline fn decodeDnQ(self: *const Hint8Experts) Array {
        if (moe1ExpViewEnabled()) {
            if (self.one_exp) |*ov| if (ov.dn_v.ctx != null) return ov.dn_v;
        }
        return self.down_q;
    }

    pub inline fn decodeDnS(self: *const Hint8Experts) Array {
        if (moe1ExpViewEnabled()) {
            if (self.one_exp) |*ov| if (ov.dns_v.ctx != null) return ov.dns_v;
        }
        return self.down_s;
    }
};

pub const Hint4lExperts = struct {
    gate_up_q: Array, // [E, 2*I, K/2] uint8
    gate_up_m: Array, // [E, 2*I, K/256] uint64 (G16) or uint32 (G32)
    gate_up_s: Array, // [E, 2*I, K/256] f32
    down_q: Array, // [E, K, I/2] uint8
    down_m: Array, // [E, K, I/256] uint64 (G16) or uint32 (G32)
    down_s: Array, // [E, K, I/256] f32
    group_size: u32, // 16 or 32
    cache: ?*Hint4lI8Cache = null,
    one_exp: ?Hint4lOneExpView = null,

    pub inline fn decodeGuQ(self: *const Hint4lExperts) Array {
        if (moe1ExpViewEnabled()) {
            if (self.one_exp) |*ov| if (ov.gu_v.ctx != null) return ov.gu_v;
        }
        return self.gate_up_q;
    }

    pub inline fn decodeGuM(self: *const Hint4lExperts) Array {
        if (moe1ExpViewEnabled()) {
            if (self.one_exp) |*ov| if (ov.gum_v.ctx != null) return ov.gum_v;
        }
        return self.gate_up_m;
    }

    pub inline fn decodeGuS(self: *const Hint4lExperts) Array {
        if (moe1ExpViewEnabled()) {
            if (self.one_exp) |*ov| if (ov.gus_v.ctx != null) return ov.gus_v;
        }
        return self.gate_up_s;
    }

    pub inline fn decodeDnQ(self: *const Hint4lExperts) Array {
        if (moe1ExpViewEnabled()) {
            if (self.one_exp) |*ov| if (ov.dn_v.ctx != null) return ov.dn_v;
        }
        return self.down_q;
    }

    pub inline fn decodeDnM(self: *const Hint4lExperts) Array {
        if (moe1ExpViewEnabled()) {
            if (self.one_exp) |*ov| if (ov.dnm_v.ctx != null) return ov.dnm_v;
        }
        return self.down_m;
    }

    pub inline fn decodeDnS(self: *const Hint4lExperts) Array {
        if (moe1ExpViewEnabled()) {
            if (self.one_exp) |*ov| if (ov.dns_v.ctx != null) return ov.dns_v;
        }
        return self.down_s;
    }
};

pub const RoutedExperts = union(enum) {
    bf16: struct {
        gate_up_nk: Array, // [E, 2*I, K]
        down_nk: Array, // [E, K, I]
    },
    hint8: Hint8Experts,
    hint4l: Hint4lExperts,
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
                if (h.one_exp) |*ov| {
                    ov.deinit();
                    h.one_exp = null;
                }
                cmm.freeArr(&h.gate_up_q);
                cmm.freeArr(&h.gate_up_s);
                cmm.freeArr(&h.down_q);
                cmm.freeArr(&h.down_s);
            },
            .hint4l => |*h| {
                if (h.one_exp) |*ov| {
                    ov.deinit();
                    h.one_exp = null;
                }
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

/// Validates 3D HINT4 expert shapes/dtypes and returns `group_size` (16 or 32).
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
var g_moe_group_s2_fuse_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(0), 2=mode1(swiglu+rot+wsum), 3=mode2(wsum)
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
var g_h4l_pairm_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on
var g_h4l_pairm_logged: std.atomic.Value(bool) = .init(false);
var g_moe_prefill_chunk: std.atomic.Value(i32) = .init(-1); // -1=unset, 0=unchunked(default), >0=max tokens/chunk
var g_h4l_i8_cache_mode: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=lazy, 3=eager
var g_h4l_i8_cache_min_m: std.atomic.Value(i32) = .init(-1); // -1=unset
var g_h4l_i8_cache_decode_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on(default when cache mode != .off)
var g_h4l_keep_packed_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on
var g_h4l_i8_cache_logged: std.atomic.Value(bool) = .init(false);
var g_moe_1exp_view_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on(default), 2=off('0')

/// Whether decode GEMV paths bind zero-copy `[1, ...]` axis-0 views over `[E, ...]` expert banks (`MLX_SERVE_QWEN4_MOE_1EXP_VIEW`, default `true`).
pub fn moe1ExpViewEnabled() bool {
    if (kit.quicksilver_bridge.inSession()) return false;
    const cached = g_moe_1exp_view_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_1EXP_VIEW")) |v| v[0] != '0' else true;
    g_moe_1exp_view_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Test-only override for `g_moe_1exp_view_flag` (`0`=unset, `1`=on, `2`=off); returns previous raw state.
pub fn setMoe1ExpViewOverrideForTest(val: u8) u8 {
    return g_moe_1exp_view_flag.swap(val, .monotonic);
}

fn sliceOneExpert(arr: Array, s: Stream) !Array {
    if (arr.ctx == null) return .{ .ctx = null };
    const sh = mlx.getShape(arr);
    if (sh.len != 3 or sh[0] < 1) return error.InvalidMoeShape;
    var view = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(view);
    try mlx.check(mlx.mlx_slice(
        &view,
        arr,
        &[_]c_int{ 0, 0, 0 },
        3,
        &[_]c_int{ 1, sh[1], sh[2] },
        3,
        &[_]c_int{ 1, 1, 1 },
        3,
        s,
    ));
    return view;
}

pub fn initHint8OneExpView(w: *Hint8Experts, s: Stream) !void {
    if (w.one_exp != null) return;
    var ov: Hint8OneExpView = .{};
    errdefer ov.deinit();
    ov.gu_v = try sliceOneExpert(w.gate_up_q, s);
    ov.gus_v = try sliceOneExpert(w.gate_up_s, s);
    ov.dn_v = try sliceOneExpert(w.down_q, s);
    ov.dns_v = try sliceOneExpert(w.down_s, s);
    w.one_exp = ov;
}

pub fn initHint4lOneExpView(w: *Hint4lExperts, s: Stream) !void {
    if (w.one_exp != null) return;
    var ov: Hint4lOneExpView = .{};
    errdefer ov.deinit();
    ov.gu_v = try sliceOneExpert(w.gate_up_q, s);
    ov.gum_v = try sliceOneExpert(w.gate_up_m, s);
    ov.gus_v = try sliceOneExpert(w.gate_up_s, s);
    ov.dn_v = try sliceOneExpert(w.down_q, s);
    ov.dnm_v = try sliceOneExpert(w.down_m, s);
    ov.dns_v = try sliceOneExpert(w.down_s, s);
    w.one_exp = ov;
}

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
    return false;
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

pub const H4lCacheFlagsSnapshot = struct {
    mode: u8,
    decode_flag: u8,
    keep_packed_flag: u8,
};

pub fn swapH4lCacheFlagsForTest(mode: u8, decode_flag: u8, keep_packed_flag: u8) H4lCacheFlagsSnapshot {
    return .{
        .mode = g_h4l_i8_cache_mode.swap(mode, .monotonic),
        .decode_flag = g_h4l_i8_cache_decode_flag.swap(decode_flag, .monotonic),
        .keep_packed_flag = g_h4l_keep_packed_flag.swap(keep_packed_flag, .monotonic),
    };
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

    if (moe1ExpViewEnabled()) {
        const gu_v = try sliceOneExpert(gu, s);
        errdefer _ = mlx.mlx_array_free(gu_v);
        const dn_v = try sliceOneExpert(dn, s);
        errdefer _ = mlx.mlx_array_free(dn_v);
        const ev_v = mlx.mlx_vector_array_new_data(&[_]Array{ gu_v, dn_v }, 2);
        defer _ = mlx.mlx_vector_array_free(ev_v);
        try mlx.check(mlx.mlx_eval(ev_v));
        cp.gu_v = gu_v;
        cp.dn_v = dn_v;
    }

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

    const make_1exp = moe1ExpViewEnabled();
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
            if (h4.one_exp) |*ov| {
                ov.deinit();
                h4.one_exp = null;
            }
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
            item.routed.* = try hint8Routed(gu_q, gu_s, dn_q, dn_s, s);
            if (item.routed.hint8.one_exp) |*ov| {
                const ev_v = mlx.mlx_vector_array_new_data(&[_]Array{ ov.gu_v, ov.gus_v, ov.dn_v, ov.dns_v }, 4);
                defer _ = mlx.mlx_vector_array_free(ev_v);
                try mlx.check(mlx.mlx_eval(ev_v));
            }
            converted_layers.* += 1;
        } else if (make_1exp and item.cp.gu_v.ctx == null) {
            const gu_v = try sliceOneExpert(item.cp.gu_i8, s);
            errdefer _ = mlx.mlx_array_free(gu_v);
            const dn_v = try sliceOneExpert(item.cp.dn_i8, s);
            errdefer _ = mlx.mlx_array_free(dn_v);
            const ev_v = mlx.mlx_vector_array_new_data(&[_]Array{ gu_v, dn_v }, 2);
            defer _ = mlx.mlx_vector_array_free(ev_v);
            try mlx.check(mlx.mlx_eval(ev_v));
            item.cp.gu_v = gu_v;
            item.cp.dn_v = dn_v;
        }
    }
}

/// Construct a `RoutedExperts.hint8` and initialize its zero-copy 1-expert decode views when `moe1ExpViewEnabled()`.
pub fn hint8Routed(gu: Array, gu_s: Array, dn: Array, dn_s: Array, s: Stream) !RoutedExperts {
    var h8: Hint8Experts = .{
        .gate_up_q = gu,
        .gate_up_s = gu_s,
        .down_q = dn,
        .down_s = dn_s,
    };
    if (moe1ExpViewEnabled()) {
        errdefer if (h8.one_exp) |*ov| ov.deinit();
        try initHint8OneExpView(&h8, s);
    }
    return .{ .hint8 = h8 };
}

/// The one constructor of a served HINT4 MoE (`RoutedExperts.hint4l`): the trunk's and the MTP head's loaders both call
/// it, so every HINT4 MoE gets the int8 expert cache that `h4lI8CacheMode` asks for, and `warmHint4lI8Cache` then warms
/// (and in eager mode converts to `.hint8`) each one. A HINT4 MoE without the cache would serve the HINT4 kernels and
/// their float-atomic Stage-2 scatter. Takes ownership of the six arrays.
pub fn hint4lRouted(gu: Array, gu_m: Array, gu_s: Array, dn: Array, dn_m: Array, dn_s: Array, group_size: u32, s: Stream) !RoutedExperts {
    const cache_ptr: ?*Hint4lI8Cache = if (h4lI8CacheMode() != .off) blk_c: {
        const cp = try std.heap.c_allocator.create(Hint4lI8Cache);
        cp.* = .{};
        break :blk_c cp;
    } else null;
    errdefer if (cache_ptr) |cp| {
        cp.deinit();
        std.heap.c_allocator.destroy(cp);
    };
    var h4: Hint4lExperts = .{
        .gate_up_q = gu,
        .gate_up_m = gu_m,
        .gate_up_s = gu_s,
        .down_q = dn,
        .down_m = dn_m,
        .down_s = dn_s,
        .group_size = group_size,
        .cache = cache_ptr,
    };
    if (moe1ExpViewEnabled()) {
        errdefer if (h4.one_exp) |*ov| ov.deinit();
        try initHint4lOneExpView(&h4, s);
    }
    return .{ .hint4l = h4 };
}

/// Warms the int8 expert cache of every HINT4 MoE in `routed` (the trunk's layers and the MTP head), converting each to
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
            log.info("[qwen4_hint8] warmed HINT4->INT8 expert cache: {d} layers, {d:.2} GiB in {d} ms (converted {d} layers to HINT8, reclaimed {d:.2} GiB packed 4-bit)\n", .{
                warmed_layers,
                gib,
                elapsed_ms,
                converted_layers,
                reclaimed_gib,
            });
        } else {
            log.info("[qwen4_hint8] warmed HINT4->INT8 expert cache: {d} layers, {d:.2} GiB in {d} ms\n", .{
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

/// Whether direct unpack-free HINT4 PairM (`BM=128`) prefill MoE is enabled (`MLX_SERVE_QWEN4_H4L_PAIRM=1|true`, default `false`).
pub fn h4lPairMEnabled() bool {
    const cached = g_h4l_pairm_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_H4L_PAIRM")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true");
    } else false;
    g_h4l_pairm_flag.store(if (enabled) 2 else 1, .monotonic);
    return enabled;
}

fn hint4lNLut(w: *const @FieldType(RoutedExperts, "hint4l")) u32 {
    const gu_dt = mlx.mlx_array_dtype(w.gate_up_m);
    const dn_dt = mlx.mlx_array_dtype(w.down_m);
    if (w.group_size == 16 and gu_dt == .uint8 and dn_dt == .uint8) return 256;
    if (w.group_size == 16 and gu_dt == .uint64 and dn_dt == .uint64) return 16;
    if (w.group_size == 32 and gu_dt == .uint32 and dn_dt == .uint32) return 16;
    return 0;
}

fn canUseHint4lPairM(w: *const @FieldType(RoutedExperts, "hint4l"), m: c_int, k: c_int, inter: c_int) bool {
    if (!h4lPairMEnabled() or m < 64 or w.group_size != 16) return false;
    const n_lut = hint4lNLut(w);
    if (n_lut != 16 and n_lut != 256) return false;
    return @rem(inter, 256) == 0 and @rem(k, 256) == 0;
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

/// Test-only override for `g_moe_grouped_flag` (`0`=unset, `1`=off, `2`=v1, `3`=v2_full, `4`=v2_s1only); returns previous raw state.
pub fn setMoeGroupedOverrideForTest(val: u8) u8 {
    return g_moe_grouped_flag.swap(val, .monotonic);
}

/// Hybrid grouped-Stage-1 + fused-Stage-2 mode (`MLX_SERVE_QWEN4_MOE_GROUP_S2_FUSE`):
///   `0` = off (default), `1` = grouped S1 -> `moeGemvHint4lStage2SwigluRotWsum*`,
///   `2` = grouped S1 -> `swigluRotHint8` -> `moeGemvHint4lStage2WeightedSum*`.
pub fn moeGroupS2FuseMode() u8 {
    const cached = g_moe_group_s2_fuse_flag.load(.monotonic);
    if (cached != 0) return cached - 1;
    const mode: u8 = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_GROUP_S2_FUSE")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "1")) break :blk 1;
        if (std.mem.eql(u8, sp, "2")) break :blk 2;
        break :blk 0;
    } else 0;
    g_moe_group_s2_fuse_flag.store(mode + 1, .monotonic);
    return mode;
}

/// Test-only override for `g_moe_group_s2_fuse_flag` (`0`=unset, `1`=off, `2`=mode1, `3`=mode2); returns previous raw state.
pub fn setMoeGroupS2FuseOverrideForTest(val: u8) u8 {
    return g_moe_group_s2_fuse_flag.swap(val, .monotonic);
}

var g_h4l_grp_v2_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_h4l_grp_v2_logged: std.atomic.Value(bool) = .init(false);
var g_h4l_m17_reglut_logged: std.atomic.Value(bool) = .init(false);
var g_moe_s2_coalesce_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_moe_s2_coalesce_solo_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_moe_s2_coalesce_logged: std.atomic.Value(bool) = .init(false);
var g_moe_s12_sorted_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_moe_s12_sorted_logged: std.atomic.Value(bool) = .init(false);
var g_moe_hybrid_hot_val: std.atomic.Value(i8) = .init(-1); // -1=unset, 0=off(default), 8/9/12/16=T_HOT
var g_moe_hybrid_hot_logged: std.atomic.Value(bool) = .init(false);
var g_moe_nax_v2_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_moe_nax_v2_logged: std.atomic.Value(bool) = .init(false);
var g_moe_s1_swiglu_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_moe_s1_swiglu_logged: std.atomic.Value(bool) = .init(false);
var g_moe_quant_with_rot_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_moe_quant_with_rot_logged: std.atomic.Value(bool) = .init(false);
var g_moe_ws_i8_mode: std.atomic.Value(u8) = .init(255); // 255=unset, 0=off(default), 1=s2_bn=64, 2=s2_bn=128
var g_moe_ws_i8_tp: std.atomic.Value(u8) = .init(0); // 0=unset, cached 1 or 2 (default 2)
var g_moe_ws_i8_logged: std.atomic.Value(bool) = .init(false);
var g_moe_h4l_2pass_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1'|'true')
var g_moe_h4l_2pass_logged: std.atomic.Value(bool) = .init(false);
var g_moe_h4l_regdirect_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1'|'true')
var g_moe_h4l_regdirect_logged: std.atomic.Value(bool) = .init(false);
var g_moe_selfgrp_m8_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1'|'true')
var g_moe_selfgrp_m8_logged: std.atomic.Value(bool) = .init(false);
var g_moe_grp_fused_rt_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1'|'true')
var g_moe_grp_fused_rt_logged: std.atomic.Value(bool) = .init(false);
var g_moe_grp_fused_sh_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1'|'true')
var g_moe_grp_fused_sh_logged: std.atomic.Value(bool) = .init(false);

/// Opt-in Big Swing #1A 2-Pass Direct HINT4L->INT8 NAX MoE (`MODE 31/32/33`, `MLX_SERVE_QWEN4_MOE_H4L_2PASS=1`, default OFF, B>=2 only).
pub fn moeH4l2PassEnabled() bool {
    const cached = g_moe_h4l_2pass_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_H4L_2PASS")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true");
    } else false;
    g_moe_h4l_2pass_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Opt-in Wave 16 Zero-SMEM, Zero-Barrier, Zero-Atomic Register-Direct `bT` INT8-NAX MoE (`MODE 31/36/37`, `MLX_SERVE_QWEN4_MOE_H4L_REGDIRECT=1`, default OFF, B>=2 only).
pub fn moeH4lRegDirectEnabled() bool {
    const cached = g_moe_h4l_regdirect_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_H4L_REGDIRECT")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true");
    } else false;
    g_moe_h4l_regdirect_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Opt-in Big Swing #1B 4-dispatch Self-Grouped+Shared HINT4L MoE for M=4..8 (`MODE 34/35`, `MLX_SERVE_QWEN4_MOE_SELFGRP_M8=1`, default OFF).
pub fn moeSelfGrpM8Enabled() bool {
    const cached = g_moe_selfgrp_m8_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_SELFGRP_M8")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true");
    } else false;
    g_moe_selfgrp_m8_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Opt-in Wave 22B Step 2A: fuse `rotateHint8 + router + topk + shared_gate` via 1-launch `moeRotRouterTopKGate`
/// on `B=1` `MOE_GROUPED=1` small-M (`M<=16`) (`MLX_SERVE_QWEN4_MOE_GRP_FUSED_RT=1`, default OFF, strictly orthogonal to `GRP_FUSED_SH`).
pub fn moeGrpFusedRtEnabled() bool {
    const cached = g_moe_grp_fused_rt_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_GRP_FUSED_RT")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true");
    } else false;
    g_moe_grp_fused_rt_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Test-only override for `g_moe_grp_fused_rt_flag` (`0`=unset, `1`=off, `2`=on); returns previous raw state.
pub fn setMoeGrpFusedRtOverrideForTest(val: u8) u8 {
    return g_moe_grp_fused_rt_flag.swap(val, .monotonic);
}

/// Opt-in Wave 22B Step 2B: Parallel Grouped+Shared HINT4L S1 & S2 (`moeGroupedGemvHint4lS1WithShared` + `swigluRotHint8`
/// + `moeGroupedGemvHint4lS2WithShared` + `moeSumTopKWithShared`) on `B=1` `MOE_GROUPED=1` small-M (`M=2..16`, `P<=128`)
/// (`MLX_SERVE_QWEN4_MOE_GRP_FUSED_SH=1`, default OFF, strictly orthogonal to `GRP_FUSED_RT`).
pub fn moeGrpFusedShEnabled() bool {
    const cached = g_moe_grp_fused_sh_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_GRP_FUSED_SH")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true");
    } else false;
    g_moe_grp_fused_sh_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Test-only override for `g_moe_grp_fused_sh_flag` (`0`=unset, `1`=off, `2`=on); returns previous raw state.
pub fn setMoeGrpFusedShOverrideForTest(val: u8) u8 {
    return g_moe_grp_fused_sh_flag.swap(val, .monotonic);
}

/// Opt-in Wave 14A Direct Weight-Stationary Inline INT8 NAX MoE (`MLX_SERVE_QWEN4_MOE_WS_I8`, default `0` OFF, B>=2 only):
///   - `0` (default): OFF
///   - `1` (or `"true"`): `MODE 29` + `MODE 30` with `s2_bn = 64`
///   - `2`: `MODE 29` + `MODE 30` with `s2_bn = 128`
pub fn moeWsI8Mode() u8 {
    const cached = g_moe_ws_i8_mode.load(.monotonic);
    if (cached != 255) return cached;
    const mode: u8 = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_WS_I8")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true")) break :blk 1;
        if (std.mem.eql(u8, sp, "2")) break :blk 2;
        break :blk 0;
    } else 0;
    g_moe_ws_i8_mode.store(mode, .monotonic);
    return mode;
}

/// Optional tile-pair factor (`1` or `2`, default `2`) for Wave 14A WS-INT8 NAX MoE (`MLX_SERVE_QWEN4_MOE_WS_I8_TP`).
pub fn moeWsI8TilePair() c_int {
    const cached = g_moe_ws_i8_tp.load(.monotonic);
    if (cached != 0) return cached;
    const tp: u8 = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_WS_I8_TP")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "1")) break :blk 1;
        break :blk 2;
    } else 2;
    g_moe_ws_i8_tp.store(tp, .monotonic);
    return tp;
}

/// Opt-in fused `quantizeI8WithRot` for MoE small-M grouped path (`MLX_SERVE_QWEN4_MOE_QUANT_WITH_ROT=1`, default OFF).
pub fn moeQuantWithRotEnabled() bool {
    const cached = g_moe_quant_with_rot_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_QUANT_WITH_ROT")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true");
    } else false;
    g_moe_quant_with_rot_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Opt-in grouped Reg-LUT V2 HINT4L MoE (fused S1 SwiGLU+H256+sorted + S2 SMEM Reg-LUT det_i32 scatter, `MLX_SERVE_QWEN4_H4L_GRP_V2=1`, default OFF).
pub fn h4lGrpV2Enabled() bool {
    const cached = g_h4l_grp_v2_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_H4L_GRP_V2")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true");
    } else false;
    g_h4l_grp_v2_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Opt-in Wave 8A Constant-LUT MODE 17 S2 coalesced sorted output + `moeSumTopKWithSharedInv` (`MLX_SERVE_QWEN4_MOE_S2_COALESCE=1`, default OFF, B>=2 only).
pub fn moeS2CoalesceEnabled() bool {
    const cached = g_moe_s2_coalesce_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_S2_COALESCE")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true");
    } else false;
    g_moe_s2_coalesce_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Opt-in Wave 23B solo `B=1` Constant-LUT MODE 17 S2 coalesced sorted output + `moeSumTopKWithSharedInv`
/// (`MLX_SERVE_QWEN4_MOE_S2_COALESCE_SOLO=1`, default OFF; unlocks `use_h4l_m17_s2_coalesce` for `!in_ms_grp`, `M >= min_grouped_m`).
pub fn moeS2CoalesceSoloEnabled() bool {
    const cached = g_moe_s2_coalesce_solo_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_S2_COALESCE_SOLO")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true");
    } else false;
    g_moe_s2_coalesce_solo_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Test-only override for `g_moe_s2_coalesce_solo_flag` (`0`=unset, `1`=off, `2`=on); returns previous raw state.
pub fn setMoeS2CoalesceSoloOverrideForTest(val: u8) u8 {
    return g_moe_s2_coalesce_solo_flag.swap(val, .monotonic);
}

/// Opt-in Wave 10C Constant-LUT MODE 17 coalesced S1_OUT_SORTED -> swigluRotHint8 -> S2_SORTED_IN_OUT + `moeSumTopK[WithShared]Inv` (`MLX_SERVE_QWEN4_MOE_S12_SORTED=1`, default OFF, B>=2 only).
pub fn moeS12SortedEnabled() bool {
    const cached = g_moe_s12_sorted_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_S12_SORTED")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true");
    } else false;
    g_moe_s12_sorted_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Opt-in Wave 11 Zero-Copy Weight-Stationary BF16 NAX Hybrid Hot/Cold Zipf MoE threshold `T_HOT`
/// (`MLX_SERVE_QWEN4_MOE_HYBRID_HOT`: `0`=off [default], `1`=pure-hot 100% BF16 NAX, `2..=32`=hybrid Hot/Cold, B>=2 only).
pub fn moeHybridHotThreshold() c_int {
    const cached = g_moe_hybrid_hot_val.load(.monotonic);
    if (cached >= 0) return cached;
    const val: i8 = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_HYBRID_HOT")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseInt(i32, sp, 10) catch 0;
        if (parsed >= 1 and parsed <= 32) break :blk @intCast(parsed);
        break :blk 0;
    } else 0;
    g_moe_hybrid_hot_val.store(val, .monotonic);
    return val;
}

/// Opt-in Wave 12A NAX V2 MoE (`MODE 26` bitmask route + `MODE 27` fused Gate+Up+SwiGLU + `rotHint8Only` + `MODE 28` Down,
/// `MLX_SERVE_QWEN4_MOE_NAX_V2=1`, default OFF, B>=2 only).
pub fn moeNaxV2Enabled() bool {
    const cached = g_moe_nax_v2_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_NAX_V2")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true");
    } else false;
    g_moe_nax_v2_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Opt-in Wave 8A Constant-LUT MODE 17 Gate+Up paired S1 SwiGLU + sorted-I/O coalesced S2 (`MLX_SERVE_QWEN4_MOE_S1_SWIGLU=1`, default OFF, B>=2 only).
pub fn moeS1SwigluEnabled() bool {
    const cached = g_moe_s1_swiglu_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_S1_SWIGLU")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true");
    } else false;
    g_moe_s1_swiglu_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn moeUstatsEnabled() bool {
    const cached = g_moe_ustats_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("QWEN4_MOE_USTATS")) |v| v[0] == '1' else false;
    g_moe_ustats_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

var g_moe_dec_max_m: std.atomic.Value(c_int) = .init(0); // 0=unset, cached 16..1024

/// Maximum M (`16..1024`, default `32`) routed through MoE decode / grouped GEMV / Wave 11 hybrid / Wave 14A WS-INT8 kernels.
pub fn moeDecodeMaxM() c_int {
    const cached = g_moe_dec_max_m.load(.monotonic);
    if (cached > 0) return cached;
    const raw_v: c_int = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_DEC_MAX_M")) |raw| blk_m: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk_m std.fmt.parseInt(c_int, sp, 10) catch 32;
    } else 32;
    const val: c_int = @max(@as(c_int, 16), @min(@as(c_int, 1024), raw_v));
    g_moe_dec_max_m.store(val, .monotonic);
    return val;
}

/// Effective MoE decode max-M cutoff for HINT4L experts: clamped to `< unpackPrefillMinM()`
/// whenever `unpackPrefillMinM() > 0` so `m >= unpackPrefillMinM()` cleanly unpacks rather than
/// being trapped in small-M decode paths when `MOE_DEC_MAX_M == H4L_UNPACK_MIN_M` (e.g. both `512`).
pub fn effH4lDecodeMaxM() c_int {
    const dec_max = moeDecodeMaxM();
    const min_unpack = unpackPrefillMinM();
    return if (min_unpack > 0 and dec_max >= min_unpack) min_unpack - 1 else dec_max;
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

var g_moe_megafuse_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=5-disp(default), 2=off(0), 3=4-disp(2)
var g_moe_megafuse_logged: std.atomic.Value(bool) = .init(false);
var g_moe_megafuse2_logged: std.atomic.Value(bool) = .init(false);

/// Returns MoE megafuse mode from `MLX_SERVE_QWEN4_MOE_MEGAFUSE`:
///   0 = off ("0"), 1 = 5-dispatch (default / "1"), 2 = 4-dispatch ("2").
pub fn moeMegafuseMode() u8 {
    const cached = g_moe_megafuse_flag.load(.monotonic);
    if (cached != 0) return switch (cached) {
        2 => 0,
        3 => 2,
        else => 1,
    };
    const mode: u8 = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_MEGAFUSE")) |v| blk: {
        const sp = std.mem.trim(u8, std.mem.span(v), " \t\r\n");
        if (sp.len > 0 and sp[0] == '0') break :blk 0;
        if (std.mem.eql(u8, sp, "2")) break :blk 2;
        break :blk 1;
    } else 1;
    const enc: u8 = switch (mode) {
        0 => 2,
        2 => 3,
        else => 1,
    };
    g_moe_megafuse_flag.store(enc, .monotonic);
    return mode;
}

pub fn moeMegafuseEnabled() bool {
    return moeMegafuseMode() != 0;
}

var g_moe_megafuse3_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on(1), 2=off(default)
var g_moe_megafuse3_logged: std.atomic.Value(bool) = .init(false);
pub fn moeMegafuse3Enabled() bool {
    const cached = g_moe_megafuse3_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_MEGAFUSE3")) |v| v[0] == '1' else false;
    g_moe_megafuse3_flag.store(if (enabled) 1 else 2, .monotonic);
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

var g_shared_s1_min_m: std.atomic.Value(c_int) = .init(-1); // -1=unset, default 17 (opt-in e.g. 512 avoids 4-TG collapse at M<=80)
fn sharedS1MinM() c_int {
    const cached = g_shared_s1_min_m.load(.monotonic);
    if (cached >= 0) return cached;
    const val: c_int = if (std.c.getenv("MLX_SERVE_QWEN4_SHARED_S1_MIN_M")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk std.fmt.parseInt(c_int, sp, 10) catch 17;
    } else 17;
    const norm: c_int = @max(@as(c_int, 1), val);
    g_shared_s1_min_m.store(norm, .monotonic);
    return norm;
}

var g_shared_s1_uniform_min_m_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on('1'), 2=off(default)
/// Opt-in uniform `MLX_SERVE_QWEN4_SHARED_S1_MIN_M` on non-group solo/packed prefill (`MLX_SERVE_QWEN4_SHARED_S1_UNIFORM_MIN_M=1`, default OFF).
pub fn sharedS1UniformMinMEnabled() bool {
    const cached = g_shared_s1_uniform_min_m_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_SHARED_S1_UNIFORM_MIN_M")) |v| v[0] == '1' else false;
    g_shared_s1_uniform_min_m_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

fn effSharedS1MinM(in_ms_grp: bool) c_int {
    return if (in_ms_grp or sharedS1UniformMinMEnabled()) sharedS1MinM() else 17;
}

var g_router_splitn_prefill_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on('1'), 2=off(default)
/// Opt-in router split-N on non-group prefill `M=17..1024` (`MLX_SERVE_QWEN4_ROUTER_SPLITN_PREFILL=1`, default OFF;
/// also enabled when `MLX_SERVE_QWEN4_PACKED_PREFILL_TILE_MODE > 0`).
pub fn routerSplitNPrefillEnabled() bool {
    const cached = g_router_splitn_prefill_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_ROUTER_SPLITN_PREFILL")) |v| v[0] == '1' else false;
    g_router_splitn_prefill_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Test-only override for `g_shared_s1_fused_flag` (`0`=unset, `1`=on, `2`=off); returns previous raw state.
pub fn setSharedS1FusedOverrideForTest(val: u8) u8 {
    return g_shared_s1_fused_flag.swap(val, .monotonic);
}

var g_shared_splitk_swiglu_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on('1'), 2=off(default)
var g_shared_splitk_swiglu_logged: std.atomic.Value(bool) = .init(false);

/// Opt-in D3 exact-BF16 split-K shared gate/up epilogue fusion (`MLX_SERVE_QWEN4_SHARED_SPLITK_SWIGLU=1`, default OFF).
pub fn sharedSplitKSwigluEnabled() bool {
    const cached = g_shared_splitk_swiglu_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_SHARED_SPLITK_SWIGLU")) |v| v[0] == '1' else false;
    g_shared_splitk_swiglu_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Test-only override for `g_shared_splitk_swiglu_flag` (`0`=unset, `1`=on, `2`=off); returns previous raw state.
pub fn setSharedSplitKSwigluOverrideForTest(val: u8) u8 {
    return g_shared_splitk_swiglu_flag.swap(val, .monotonic);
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

var g_h4l_async_unpack_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off('0'), 2=mode1('1'), 3=mode2('2'), 4=mode3('3'), 5=mode4('4'), 6=mode5('5')
var g_h4l_async_unpack_logged: std.atomic.Value(bool) = .init(false);
var g_h4l_async_sync_depth: std.atomic.Value(u8) = .init(0); // 0=unset, cached 1..8
var g_h4l_unpack_split2_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_h4l_unpack_split2_logged: std.atomic.Value(bool) = .init(false);
var g_h4l_unpack_strip_val: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(0), else strip+1
var g_h4l_unpack_strip_logged: std.atomic.Value(bool) = .init(false);
var g_h4l_inline_s1_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off('0'), 2=tile_pair1('1'), 3=tile_pair2('2')
var g_h4l_inline_s2_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off('0'), 2=mode1('1'), 3=mode2(quad=2), 4=mode3(quad=4)
var g_h4l_inline_logged: std.atomic.Value(bool) = .init(false);

/// Inline HINT4L Stage-1 SwiGLU+quant mode (`MLX_SERVE_QWEN4_H4L_INLINE_S1`: `0`=off [default], `1`=tile_pair=1, `2`=tile_pair=2).
pub fn h4lInlineS1Mode() u8 {
    const cached = g_h4l_inline_s1_flag.load(.monotonic);
    if (cached != 0) return cached - 1;
    const mode: u8 = if (std.c.getenv("MLX_SERVE_QWEN4_H4L_INLINE_S1")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "2")) break :blk 2;
        if (std.mem.eql(u8, sp, "1")) break :blk 1;
        break :blk 0;
    } else 0;
    g_h4l_inline_s1_flag.store(mode + 1, .monotonic);
    return mode;
}

/// Inline HINT4L Stage-2 `DET_I32=5` mode (`MLX_SERVE_QWEN4_H4L_INLINE_S2`: `0`=off [default], `1`=M18 pair, `2`=quad=2, `3`=quad=4).
pub fn h4lInlineS2Mode() u8 {
    const cached = g_h4l_inline_s2_flag.load(.monotonic);
    if (cached != 0) return cached - 1;
    const mode: u8 = if (std.c.getenv("MLX_SERVE_QWEN4_H4L_INLINE_S2")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (sp.len == 0) break :blk 0;
        const v = std.fmt.parseInt(i32, sp, 10) catch break :blk 0;
        if (v == 0) break :blk 0;
        if (v == 2) break :blk 2;
        if (v == 3) break :blk 3;
        break :blk 1;
    } else 0;
    g_h4l_inline_s2_flag.store(mode + 1, .monotonic);
    return mode;
}

/// Whether inline HINT4L Stage-2 `DET_I32=5` is enabled (`h4lInlineS2Mode() != 0`).
pub fn h4lInlineS2Enabled() bool {
    return h4lInlineS2Mode() != 0;
}

/// Expert-strip size (`8`, `16`, `32`, or `0` = disabled) for SLC-resident HINT4 prefill unpack+S1/S2
/// (`MLX_SERVE_QWEN4_H4L_UNPACK_STRIP=<0|8|16|32>`, default `0`).
pub fn h4lUnpackStripSize() c_int {
    const cached = g_h4l_unpack_strip_val.load(.monotonic);
    if (cached != 0) return @as(c_int, cached) - 1;
    const val: u8 = if (std.c.getenv("MLX_SERVE_QWEN4_H4L_UNPACK_STRIP")) |raw| blk_us: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "8")) break :blk_us 8;
        if (std.mem.eql(u8, sp, "16")) break :blk_us 16;
        if (std.mem.eql(u8, sp, "32")) break :blk_us 32;
        break :blk_us 0;
    } else 0;
    g_h4l_unpack_strip_val.store(val + 1, .monotonic);
    return @intCast(val);
}

/// Whether HINT4 Stage-1 prefill unpacks `gate_up` as two 128-expert `i8` halves (`w_lo`, `w_hi`)
/// and dispatches `coopGemmStage1SwigluQuantB256SplitW` (`MLX_SERVE_QWEN4_H4L_UNPACK_SPLIT2=1`).
pub fn h4lUnpackSplit2Enabled() bool {
    const cached = g_h4l_unpack_split2_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_H4L_UNPACK_SPLIT2")) |v| v[0] == '1' else false;
    g_h4l_unpack_split2_flag.store(if (enabled) 2 else 1, .monotonic);
    return enabled;
}

/// The served prefill unpack mode when `MLX_SERVE_QWEN4_H4L_ASYNC_UNPACK` is unset: mode 10, the split expert unpack
/// submitted before full attention and before GDN (CommunityServe #102, #104), accepted by the standard cell on M5 Ultra.
pub const default_h4l_async_unpack_mode: u8 = 10;

/// Async 2nd-stream (`sharedGpuStream()`) HINT4 unpack mode for prefill (`MLX_SERVE_QWEN4_H4L_ASYNC_UNPACK=0|1|2|3|4|5|6|7|8|9|10`;
/// unset: `default_h4l_async_unpack_mode`).
/// Modes 8 and 9 are confined to full-attention layers with split gate/up weights.
/// Mode 8 leaves the dependency chain lazy. Mode 9 submits it before attention.
/// Mode 10 also submits before GDN on eligible split weights.
pub fn h4lAsyncUnpackMode() u8 {
    const cached = g_h4l_async_unpack_flag.load(.monotonic);
    if (cached != 0) return cached - 1;
    const mode: u8 = if (std.c.getenv("MLX_SERVE_QWEN4_H4L_ASYNC_UNPACK")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "10")) break :blk 10;
        if (std.mem.eql(u8, sp, "9")) break :blk 9;
        if (std.mem.eql(u8, sp, "8")) break :blk 8;
        if (std.mem.eql(u8, sp, "7")) break :blk 7;
        if (std.mem.eql(u8, sp, "6")) break :blk 6;
        if (std.mem.eql(u8, sp, "5")) break :blk 5;
        if (std.mem.eql(u8, sp, "4")) break :blk 4;
        if (std.mem.eql(u8, sp, "3")) break :blk 3;
        if (std.mem.eql(u8, sp, "2")) break :blk 2;
        if (std.mem.eql(u8, sp, "1")) break :blk 1;
        break :blk 0;
    } else default_h4l_async_unpack_mode;
    g_h4l_async_unpack_flag.store(mode + 1, .monotonic);
    return mode;
}

pub fn unpackLayerEnabled(mode: u8, full_attention: bool) bool {
    return mode != 0 and (mode < 8 or mode == 10 or full_attention);
}

pub fn h4lAsyncUnpackEnabled() bool {
    return h4lAsyncUnpackMode() != 0;
}

/// Ring depth (layers) for deferred MoE output synchronization under `MLX_SERVE_QWEN4_H4L_ASYNC_UNPACK=2` (`1..8`, default `2`).
pub fn h4lAsyncSyncDepth() usize {
    const cached = g_h4l_async_sync_depth.load(.monotonic);
    if (cached > 0) return @intCast(cached);
    const raw_v: usize = if (std.c.getenv("MLX_SERVE_QWEN4_H4L_ASYNC_DEPTH")) |raw| blk_d: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk_d std.fmt.parseInt(usize, sp, 10) catch 2;
    } else 2;
    const val: u8 = @intCast(@max(@as(usize, 1), @min(@as(usize, 8), raw_v)));
    g_h4l_async_sync_depth.store(val, .monotonic);
    return @intCast(val);
}

pub fn asyncEvalArrs(arrs: []const Array) !void {
    const ev = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev);
    for (arrs) |a| {
        if (a.ctx != null) _ = mlx.mlx_vector_array_append_value(ev, a);
    }
    if (mlx.mlx_vector_array_size(ev) > 0) {
        try mlx.check(mlx.mlx_async_eval(ev));
    }
}

var g_fast_topk_env: std.atomic.Value(i32) = .init(-1); // -1=uninit, 0=off (exact), >0=parsed topk

/// Pure parser for `MLX_SERVE_QWEN4_FAST_TOPK`. Returns `0` when unset, empty,
/// non-positive, non-numeric, or overflowing `i32` (meaning exact model top-K).
pub fn parseFastTopKEnv(raw_opt: ?[]const u8) i32 {
    const raw = raw_opt orelse return 0;
    const s = std.mem.trim(u8, raw, " \t\r\n");
    const parsed = std.fmt.parseInt(i32, s, 10) catch return 0;
    return if (parsed > 0) parsed else 0;
}

/// Clamps parsed `MLX_SERVE_QWEN4_FAST_TOPK` (`<= 0` = disabled) against `model_k`.
pub fn clampFastTopK(env_v: i32, model_k: c_int) c_int {
    if (env_v <= 0) return model_k;
    return @min(model_k, @as(c_int, @intCast(env_v)));
}

/// Opt-in deterministic MoE Top-K pruning (`MLX_SERVE_QWEN4_FAST_TOPK`, default `0` = exact
/// `c.num_experts_per_tok`). When `1 <= v < c.num_experts_per_tok`, routes strictly to the top-`v`
/// experts with exact router weight renormalization (shared expert untouched, 100% repeat-exact).
pub fn effectiveTopK(c: *const cfg_mod.Config) c_int {
    const model_k: c_int = @intCast(c.num_experts_per_tok);
    var v = g_fast_topk_env.load(.acquire);
    if (v < 0) {
        v = parseFastTopKEnv(if (std.c.getenv("MLX_SERVE_QWEN4_FAST_TOPK")) |raw| std.mem.span(raw) else null);
        g_fast_topk_env.store(v, .release);
    }
    return clampFastTopK(v, model_k);
}

pub fn canAsyncUnpackHint4l(c: *const cfg_mod.Config, mw: *const MoeWeights, batch: c_int, seq_len: c_int, s: Stream) bool {
    const async_m = h4lAsyncUnpackMode();
    if (!h4lAsyncUnpackEnabled() or (h4lUnpackSplit2Enabled() and async_m < 6) or h4lUnpackStripSize() > 0 or !mlx.streamIsGpu(s)) return false;
    if (mw.routed != .hint4l) return false;
    if (async_m >= 8 and (!h4lUnpackSplit2Enabled() or mw.routed.hint4l.group_size != 16 or
        mlx.mlx_array_dtype(mw.routed.hint4l.gate_up_m) != .uint64 or mlx.mlx_array_dtype(mw.routed.hint4l.down_m) != .uint64)) return false;
    if (mw.routed.hint4l.cache != null) return false;
    if (h4lInlineS1Mode() > 0 and comptime @hasDecl(tnx.hint8_moe_fused, "coopGemmStage1Hint4lInlineSwigluQuantB256")) {
        const h4 = &mw.routed.hint4l;
        if (h4.group_size == 16 and mlx.mlx_array_dtype(h4.gate_up_m) == .uint64 and mlx.mlx_array_dtype(h4.down_m) == .uint64) return false;
    }
    const m = batch * seq_len;
    if (cmm.inMultiStreamGroup() and ((moeH4lRegDirectEnabled() and m >= 16) or (moeH4l2PassEnabled() and m >= 64)) and m <= 512 and
        m * effectiveTopK(c) <= 8192 and
        mw.routed.hint4l.group_size == 16 and hint4lNLut(&mw.routed.hint4l) == 16)
    {
        return false;
    }
    if (canUseHint4lPairM(&mw.routed.hint4l, m, @intCast(c.hidden_size), @intCast(c.moe_intermediate_size))) return false;
    const min_unpack_m = unpackPrefillMinM();
    const dec_max_m = effH4lDecodeMaxM();
    if (m <= dec_max_m or min_unpack_m <= 0 or (h4lDirectNaxEnabled() and m < min_unpack_m)) return false;
    return c.moe_intermediate_size > 0 and @rem(c.moe_intermediate_size, 256) == 0 and
        c.hidden_size > 0 and @rem(c.hidden_size, 256) == 0;
}

pub fn kickHint4lUnpackGateUpAsync(c: *const cfg_mod.Config, h4: *const Hint4lExperts) !Array {
    const s2 = sharedGpuStream();
    const e: c_int = @intCast(c.num_experts);
    const inter: c_int = @intCast(c.moe_intermediate_size);
    const k: c_int = @intCast(c.hidden_size);
    const gu_i8 = try tnx.hint4l.moe.unpackHint4lMoeToI8(h4.gate_up_q, h4.gate_up_m, e, inter * 2, k, h4.group_size, s2);
    errdefer _ = mlx.mlx_array_free(gu_i8);
    try asyncEvalArrs(&.{gu_i8});
    return gu_i8;
}

pub fn kickHint4lUnpackGateUpWithDep(c: *const cfg_mod.Config, h4: *const Hint4lExperts, dep: Array) !Array {
    const s2 = sharedGpuStream();
    const e: c_int = @intCast(c.num_experts);
    const inter: c_int = @intCast(c.moe_intermediate_size);
    const k: c_int = @intCast(c.hidden_size);
    return try tnx.hint4l.moe.unpackHint4lMoeToI8WithDep(h4.gate_up_q, h4.gate_up_m, dep, e, inter * 2, k, h4.group_size, s2);
}

pub const PreUnpackSplit2 = struct {
    w_lo: Array = .{ .ctx = null },
    w_hi: Array = .{ .ctx = null },
    dn_i8: Array = .{ .ctx = null },

    pub fn deinit(self: *PreUnpackSplit2) void {
        cmm.freeArr(&self.w_lo);
        cmm.freeArr(&self.w_hi);
        cmm.freeArr(&self.dn_i8);
    }
};

pub fn kickAttentionSplit2(c: *const cfg_mod.Config, h4: *const Hint4lExperts, dep: Array, mode: u8) !PreUnpackSplit2 {
    var out = try kickHint4lUnpackSplit2WithDep(c, h4, dep, true);
    errdefer out.deinit();
    if ((mode == 9 or mode == 10) and out.dn_i8.ctx != null) try asyncEvalArrs(&.{ out.w_lo, out.w_hi, out.dn_i8 });
    return out;
}

pub fn kickHint4lUnpackSplit2WithDep(c: *const cfg_mod.Config, h4: *const Hint4lExperts, dep: Array, also_dn: bool) !PreUnpackSplit2 {
    if (comptime !(@hasDecl(tnx.hint4l.moe, "unpackHint4lMoeSliceToI8V4") and @hasDecl(tnx.hint4l.moe, "unpackHint4lMoeToI8WithDepV4"))) return .{};
    const e: c_int = @intCast(c.num_experts);
    if (e < 2 or @rem(e, 2) != 0) return .{};
    const s2 = sharedGpuStream();
    const e_half = @divExact(e, 2);
    const inter: c_int = @intCast(c.moe_intermediate_size);
    const k: c_int = @intCast(c.hidden_size);
    const env_v4: u8 = if (comptime @hasDecl(tnx.hint4l.moe, "h4lUnpackV4")) tnx.hint4l.moe.h4lUnpackV4() else 0;
    const unpack_v4: u8 = if (env_v4 >= 6) env_v4 else 6;
    var out: PreUnpackSplit2 = .{};
    errdefer out.deinit();
    out.w_lo = try tnx.hint4l.moe.unpackHint4lMoeSliceToI8V4(h4.gate_up_q, h4.gate_up_m, dep, 0, e_half, inter * 2, k, h4.group_size, unpack_v4, s2);
    out.w_hi = try tnx.hint4l.moe.unpackHint4lMoeSliceToI8V4(h4.gate_up_q, h4.gate_up_m, out.w_lo, e_half, e - e_half, inter * 2, k, h4.group_size, unpack_v4, s2);
    if (also_dn) {
        out.dn_i8 = try tnx.hint4l.moe.unpackHint4lMoeToI8WithDepV4(h4.down_q, h4.down_m, out.w_hi, e, k, inter, h4.group_size, unpack_v4, s2);
    }
    return out;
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

// Choose the same tile and swizzle as long prefill. M affects the launch
// grid but isn't a template parameter. A single row tile suffices here.
pub fn prewarmFinalDn(s: Stream) !void {
    var start_time: std.c.timespec = .{ .sec = 0, .nsec = 0 };
    _ = std.c.clock_gettime(.MONOTONIC, &start_time);
    const fmt = tnx.hint8Format(512) orelse return error.Hint8BlockConfigMissing;
    const cfg = tnx.blockConfigFor(fmt, 17724, 2048, 512) orelse return error.Hint8BlockConfigMissing;
    if (cfg.mode != 2 or cfg.split != 1 or cfg.wrow or cfg.fb != 256) return;
    const m = cfg.bm;
    const shapes = [_][]const c_int{
        &.{ m, 512 }, &.{ 2048, 512 }, &.{ 2, m }, &.{ 2, 2048 },
        &.{ m, 2048 }, &.{524288}, &.{524288}, &.{4096}, &.{1}, &.{m},
    };
    const types = [_]mlx.mlx_dtype{ .int8, .int8, .float32, .float32, .int32, .uint32, .int32, .uint32, .uint32, .bfloat16 };
    var inputs: [shapes.len]Array = @splat(.{ .ctx = null });
    defer for (&inputs) |*a| cmm.freeArr(a);
    for (&inputs, shapes, types) |*a, shape, dt| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(a, shape.ptr, @intCast(shape.len), dt, s));
    }
    const result = try tnx.gemmI8BlockImpl(inputs[0], inputs[1], inputs[2], inputs[3], cfg, .bfloat16, s, .{
        .det = .{ .y_acc = inputs[4], .ht_key = inputs[5], .ht_val = inputs[6], .ovf_bloom = inputs[7], .ht_stat = inputs[8] },
        .gate = inputs[9],
    });
    defer _ = mlx.mlx_array_free(result);
    try mlx.check(mlx.mlx_array_eval(result));
    if (@import("builtin").is_test) {
        const ptr = mlx.mlx_array_data_bfloat16(result) orelse return error.Unreadable;
        for (ptr[0..@intCast(m * 2048)]) |v| try std.testing.expectEqual(@as(u16, 0), v);
        std.debug.print("FINAL_DN prewarm exact M={d}\n", .{m});
    } else {
        var end_time = start_time;
        _ = std.c.clock_gettime(.MONOTONIC, &end_time);
        const us = (end_time.sec - start_time.sec) * 1_000_000 + @divTrunc(end_time.nsec - start_time.nsec, 1000);
        log.info("[FINAL_DN_WARM] M={d} swz={d} us={d}\n", .{ m, cfg.swz, us });
    }
}

fn prewarmHint4lUnpack(s: Stream) !void {
    const e: c_int = 256;
    const cases = [_]struct { n: c_int, k: c_int }{
        .{ .n = 1024, .k = 2048 }, // gate_up (K=2048)
        .{ .n = 2048, .k = 512 },  // down (K=512)
    };
    const ms_variants = [_]struct { gs: u32, dt: mlx.mlx_dtype, div: c_int }{
        .{ .gs = 16, .dt = .uint64, .div = 256 }, // hint4l-g16
        .{ .gs = 16, .dt = .uint8, .div = 16 },   // hint4l-g16-m8
        .{ .gs = 32, .dt = .uint32, .div = 256 }, // hint4l-g32
    };
    for (cases) |cs| {
        var w_zero = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_zero);
        try mlx.check(mlx.mlx_zeros(&w_zero, &[_]c_int{ e, cs.n, @divExact(cs.k, 2) }, 3, .uint8, s));
        if (comptime @hasDecl(tnx.hint4l.moe, "unpackHint4lMoeSliceToI8")) {
            if (h4lUnpackSplit2Enabled() and cs.n == 1024 and cs.k == 2048) {
                var ms_zero = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ms_zero);
                try mlx.check(mlx.mlx_zeros(&ms_zero, &[_]c_int{ e, cs.n, @divExact(cs.k, 256) }, 3, .uint64, s));
                const e_half = @divExact(e, 2);
                const q_lo = try tnx.hint4l.moe.unpackHint4lMoeSliceToI8(w_zero, ms_zero, null, 0, e_half, cs.n, cs.k, 16, s);
                defer _ = mlx.mlx_array_free(q_lo);
                const q_hi = try tnx.hint4l.moe.unpackHint4lMoeSliceToI8(w_zero, ms_zero, null, e_half, e_half, cs.n, cs.k, 16, s);
                defer _ = mlx.mlx_array_free(q_hi);
                const ev = mlx.mlx_vector_array_new_data(&[_]Array{ q_lo, q_hi }, 2);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));
                continue;
            }
        }
        for (ms_variants) |mv| {
            var ms_zero = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ms_zero);
            try mlx.check(mlx.mlx_zeros(&ms_zero, &[_]c_int{ e, cs.n, @divExact(cs.k, mv.div) }, 3, mv.dt, s));
            const q_out = try tnx.hint4l.moe.unpackHint4lMoeToI8(w_zero, ms_zero, e, cs.n, cs.k, mv.gs, s);
            defer _ = mlx.mlx_array_free(q_out);
            try mlx.check(mlx.mlx_array_eval(q_out));
        }
    }
}

var g_moe_topk_prefill_prewarmed: std.atomic.Value(bool) = .init(false);

fn prewarmCustomTopKPrefill(c: *const cfg_mod.Config, s: Stream, topk: c_int) !void {
    if (c.num_experts == 0 or c.num_experts > 256) return;
    if (c.hidden_size == 0 or @rem(c.hidden_size, 256) != 0) return;
    if (c.moe_intermediate_size == 0 or @rem(c.moe_intermediate_size, 256) != 0) return;
    if (topk < 1 or topk > 16 or @as(usize, @intCast(topk)) > c.num_experts) return;

    const bm_tile = hint8PrefillBm();
    const e_full: c_int = @intCast(c.num_experts);
    const e_dummy: c_int = @min(e_full, 2);
    const k_dim: c_int = @intCast(c.hidden_size);
    const inter: c_int = @intCast(c.moe_intermediate_size);
    const kg: c_int = @divExact(k_dim, 256);
    const ig: c_int = @divExact(inter, 256);

    const m_small: c_int = 8;
    const pairs_small: c_int = m_small * topk;
    const pairs_large: c_int = 8200; // > 8192 so MODE 8/9/10 parallel route sort PSO is compiled for `topk`

    var inds_large = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_large);
    try mlx.check(mlx.mlx_zeros(&inds_large, &[_]c_int{pairs_large}, 1, .uint32, s));
    var rt_large = try tnx.hint8_moe_fused.moeRouteTilesB256Bm(inds_large, pairs_large, e_full, topk, bm_tile, s);
    defer rt_large.deinit();

    var inds_small = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_small);
    try mlx.check(mlx.mlx_zeros(&inds_small, &[_]c_int{pairs_small}, 1, .uint32, s));
    var rt_small = try tnx.hint8_moe_fused.moeRouteTilesB256Bm(inds_small, pairs_small, e_full, topk, bm_tile, s);
    defer rt_small.deinit();

    var xq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xq);
    try mlx.check(mlx.mlx_zeros(&xq, &[_]c_int{ m_small, k_dim }, 2, .int8, s));
    var xs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xs);
    try mlx.check(mlx.mlx_zeros(&xs, &[_]c_int{ kg, m_small }, 2, .float32, s));
    var w_gu = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_gu);
    try mlx.check(mlx.mlx_zeros(&w_gu, &[_]c_int{ e_dummy, 2 * inter, k_dim }, 3, .int8, s));
    var ws_gu = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ws_gu);
    try mlx.check(mlx.mlx_zeros(&ws_gu, &[_]c_int{ e_dummy, 2 * inter, kg }, 3, .float32, s));
    var w_dn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_dn);
    try mlx.check(mlx.mlx_zeros(&w_dn, &[_]c_int{ e_dummy, k_dim, inter }, 3, .int8, s));
    var ws_dn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ws_dn);
    try mlx.check(mlx.mlx_zeros(&ws_dn, &[_]c_int{ e_dummy, k_dim, ig }, 3, .float32, s));
    var scores = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores);
    try mlx.check(mlx.mlx_zeros(&scores, &[_]c_int{ m_small, topk }, 2, .bfloat16, s));
    var sh_down = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sh_down);
    try mlx.check(mlx.mlx_zeros(&sh_down, &[_]c_int{ m_small, k_dim }, 2, .bfloat16, s));
    var gate_1d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_1d);
    try mlx.check(mlx.mlx_zeros(&gate_1d, &[_]c_int{m_small}, 1, .bfloat16, s));

    var q_act = try tnx.hint8_moe_fused.coopGemmStage1SwigluQuantB256Bm(
        xq,
        w_gu,
        xs,
        ws_gu,
        rt_small.tiles,
        rt_small.count,
        rt_small.rmap,
        pairs_small,
        rt_small.max_tiles,
        inter,
        k_dim,
        true,
        bm_tile,
        s,
    );
    defer q_act.deinit();

    // Small-M (BM_S2=32) Stage-2 scatter PSOs for custom `topk`.
    const y_s2_sm = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256Bm(
        q_act.q,
        w_dn,
        q_act.s,
        ws_dn,
        rt_small.tiles,
        rt_small.count,
        rt_small.order,
        scores,
        pairs_small,
        rt_small.max_tiles,
        k_dim,
        inter,
        m_small,
        topk,
        .float32,
        bm_tile,
        s,
    );
    defer _ = mlx.mlx_array_free(y_s2_sm);

    const y_s2_sm_sh = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(
        q_act.q,
        w_dn,
        q_act.s,
        ws_dn,
        rt_small.tiles,
        rt_small.count,
        rt_small.order,
        scores,
        sh_down,
        gate_1d,
        pairs_small,
        rt_small.max_tiles,
        k_dim,
        inter,
        m_small,
        topk,
        .bfloat16,
        bm_tile,
        s,
    );
    defer _ = mlx.mlx_array_free(y_s2_sm_sh);

    var det5_sm: tnx.hint8_moe_fused.Det5Deferred = .{};
    defer det5_sm.deinit();
    if (tnx.hint8_moe_fused.isDet5Active()) {
        det5_sm = try tnx.hint8_moe_fused.coopGemmStage2Det5DeferredB256Bm(
            q_act.q,
            w_dn,
            q_act.s,
            ws_dn,
            rt_small.tiles,
            rt_small.count,
            rt_small.order,
            scores,
            pairs_small,
            rt_small.max_tiles,
            k_dim,
            inter,
            m_small,
            topk,
            bm_tile,
            s,
        );
    }

    // Large-M (BM_S2=64) Stage-2 scatter PSOs for custom `topk` (triggered when pairs >= TNX_MOE_S2_BM_MIN_PAIRS).
    const min_pairs_bm64: c_int = blk_mp: {
        if (std.c.getenv("TNX_MOE_S2_BM_MIN_PAIRS")) |raw| {
            const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (std.fmt.parseInt(c_int, sp, 10)) |v| {
                if (v > 0) break :blk_mp v;
            } else |_| {}
        }
        break :blk_mp 32768;
    };
    var y_s2_lg: Array = .{ .ctx = null };
    defer cmm.freeArr(&y_s2_lg);
    var y_s2_lg_sh: Array = .{ .ctx = null };
    defer cmm.freeArr(&y_s2_lg_sh);
    var det5_lg: tnx.hint8_moe_fused.Det5Deferred = .{};
    defer det5_lg.deinit();
    if (min_pairs_bm64 > pairs_small and min_pairs_bm64 <= 65536) {
        const m_lg: c_int = @divTrunc(min_pairs_bm64 + topk - 1, topk);
        const pairs_lg: c_int = m_lg * topk;
        var inds_bm64 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(inds_bm64);
        try mlx.check(mlx.mlx_zeros(&inds_bm64, &[_]c_int{pairs_lg}, 1, .uint32, s));
        var rt_bm64 = try tnx.hint8_moe_fused.moeRouteTilesB256Bm(inds_bm64, pairs_lg, e_full, topk, bm_tile, s);
        defer rt_bm64.deinit();
        var qa_q_lg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qa_q_lg);
        try mlx.check(mlx.mlx_zeros(&qa_q_lg, &[_]c_int{ pairs_lg, inter }, 2, .int8, s));
        var qa_s_lg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qa_s_lg);
        try mlx.check(mlx.mlx_zeros(&qa_s_lg, &[_]c_int{ ig, pairs_lg }, 2, .float32, s));
        var sc_lg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc_lg);
        try mlx.check(mlx.mlx_zeros(&sc_lg, &[_]c_int{ m_lg, topk }, 2, .bfloat16, s));
        var sh_lg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sh_lg);
        try mlx.check(mlx.mlx_zeros(&sh_lg, &[_]c_int{ m_lg, k_dim }, 2, .bfloat16, s));
        var g_lg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(g_lg);
        try mlx.check(mlx.mlx_zeros(&g_lg, &[_]c_int{m_lg}, 1, .bfloat16, s));

        y_s2_lg = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256Bm(
            qa_q_lg,
            w_dn,
            qa_s_lg,
            ws_dn,
            rt_bm64.tiles,
            rt_bm64.count,
            rt_bm64.order,
            sc_lg,
            pairs_lg,
            rt_bm64.max_tiles,
            k_dim,
            inter,
            m_lg,
            topk,
            .float32,
            bm_tile,
            s,
        );
        y_s2_lg_sh = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(
            qa_q_lg,
            w_dn,
            qa_s_lg,
            ws_dn,
            rt_bm64.tiles,
            rt_bm64.count,
            rt_bm64.order,
            sc_lg,
            sh_lg,
            g_lg,
            pairs_lg,
            rt_bm64.max_tiles,
            k_dim,
            inter,
            m_lg,
            topk,
            .bfloat16,
            bm_tile,
            s,
        );
        if (tnx.hint8_moe_fused.isDet5Active()) {
            det5_lg = try tnx.hint8_moe_fused.coopGemmStage2Det5DeferredB256Bm(
                qa_q_lg,
                w_dn,
                qa_s_lg,
                ws_dn,
                rt_bm64.tiles,
                rt_bm64.count,
                rt_bm64.order,
                sc_lg,
                pairs_lg,
                rt_bm64.max_tiles,
                k_dim,
                inter,
                m_lg,
                topk,
                bm_tile,
                s,
            );
        }
    }

    // Fused INT8 prefill router PSOs for custom `topk` (both regular and split-N variants).
    var r_nosplit: ?tnx.hint8_moe_fused.RouterTopKGateOut = null;
    defer if (r_nosplit) |*ro| ro.deinit();
    var r_split: ?tnx.hint8_moe_fused.RouterTopKGateOut = null;
    defer if (r_split) |*ro| ro.deinit();
    if (moeRouterI8Enabled()) {
        const m_r: c_int = 32;
        var xq_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xq_r);
        try mlx.check(mlx.mlx_zeros(&xq_r, &[_]c_int{ m_r, k_dim }, 2, .int8, s));
        var xs_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xs_r);
        try mlx.check(mlx.mlx_zeros(&xs_r, &[_]c_int{ kg, m_r }, 2, .float32, s));
        var wr_q = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wr_q);
        try mlx.check(mlx.mlx_zeros(&wr_q, &[_]c_int{ e_full, k_dim }, 2, .int8, s));
        var wr_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wr_s);
        try mlx.check(mlx.mlx_zeros(&wr_s, &[_]c_int{ kg, e_full }, 2, .float32, s));
        var wsg_rot = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wsg_rot);
        try mlx.check(mlx.mlx_zeros(&wsg_rot, &[_]c_int{k_dim}, 1, .float32, s));

        r_nosplit = try tnx.hint8_moe_fused.moeRouterTopKGatePrefillI8Scoped(xq_r, xs_r, wr_q, wr_s, wsg_rot, topk, .bfloat16, false, s);
        r_split = try tnx.hint8_moe_fused.moeRouterTopKGatePrefillI8Scoped(xq_r, xs_r, wr_q, wr_s, wsg_rot, topk, .bfloat16, true, s);
    }

    var evals: [12]Array = undefined;
    var n_eval: usize = 0;
    evals[n_eval] = rt_large.order;
    n_eval += 1;
    evals[n_eval] = y_s2_sm;
    n_eval += 1;
    evals[n_eval] = y_s2_sm_sh;
    n_eval += 1;
    if (det5_sm.y_acc.ctx != null) {
        evals[n_eval] = det5_sm.y_acc;
        n_eval += 1;
    }
    if (y_s2_lg.ctx != null) {
        evals[n_eval] = y_s2_lg;
        n_eval += 1;
    }
    if (y_s2_lg_sh.ctx != null) {
        evals[n_eval] = y_s2_lg_sh;
        n_eval += 1;
    }
    if (det5_lg.y_acc.ctx != null) {
        evals[n_eval] = det5_lg.y_acc;
        n_eval += 1;
    }
    if (r_nosplit) |ro| {
        evals[n_eval] = ro.scores;
        n_eval += 1;
    }
    if (r_split) |ro| {
        evals[n_eval] = ro.scores;
        n_eval += 1;
    }
    const ev = mlx.mlx_vector_array_new_data(&evals, n_eval);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));
    log.info("[qwen4_hint8] prewarmed custom-topK MoE prefill PSOs (topk={d}, bm={d}, det5={})\n", .{ topk, bm_tile, tnx.hint8_moe_fused.isDet5Active() });
}

/// Config-aware prefill MoE prewarm: runs standard `prewarmIfEnabled(s)` plus custom-`topk`
/// prefill PSO prewarm whenever `effectiveTopK(c) != 8` (e.g. `MLX_SERVE_QWEN4_FAST_TOPK=7`),
/// avoiding cold Request #1 Metal shader compiles for opt-in fast-math Top-K pruning.
pub fn prewarmIfEnabledForConfig(c: *const cfg_mod.Config, s: Stream) void {
    prewarmIfEnabled(s);
    if (!prefillPrewarmEnabled() or !mlx.streamIsGpu(s) or !kit.mlx_device.naxAvailable()) return;
    const topk = effectiveTopK(c);
    if (topk == 8) return;
    if (g_moe_topk_prefill_prewarmed.swap(true, .acq_rel)) return;
    prewarmCustomTopKPrefill(c, s, topk) catch |e| {
        log.warn("[qwen4_hint8] custom-topK MoE prefill prewarm failed (topk={d}): {s}\n", .{ topk, @errorName(e) });
    };
}

/// Prewarm MoE prefill PSOs (route sort `MODE 8/9/10`, Stage-1 `MODE 20` + `MODE 25/26` if split,
/// Stage-2 `MODE 2` for both `BM=64` and `BM=32`, shared `gemmI8Block`, and HINT4 `unpackHint4lMoeToI8`
/// for `K=2048` and `K=512` when `h4lI8CacheMode() != .eager`) when `MLX_SERVE_QWEN4_PREWARM_PREFILL=1`.
pub fn prewarmIfEnabled(s: Stream) void {
    if (!prefillPrewarmEnabled() or !mlx.streamIsGpu(s) or !kit.mlx_device.naxAvailable()) return;
    if (g_moe_prefill_prewarmed.swap(true, .acq_rel)) return;
    if (std.c.getenv("MLX_SERVE_QWEN4_FINAL_DN")) |v| {
        if (v[0] == '1') prewarmFinalDn(s) catch |e| {
            log.warn("[qwen4_hint8] final down prewarm failed: {s}\n", .{@errorName(e)});
        };
    }
    tnx.hint8_moe_fused.prewarmPrefillPsos(s) catch |e| {
        log.warn("[qwen4_hint8] MoE prefill prewarm failed: {s}\n", .{@errorName(e)});
    };
    if (h4lI8CacheMode() != .eager) {
        prewarmHint4lUnpack(s) catch |e| {
            log.warn("[qwen4_hint8] HINT4 unpack prewarm failed: {s}\n", .{@errorName(e)});
        };
    }
}

pub fn stats() struct { gemm: u64, gemv: u64 } {
    return .{
        .gemm = g_moe_gemm_calls.load(.monotonic),
        .gemv = g_moe_gemv_calls.load(.monotonic),
    };
}

pub fn swigluUnclamped(gate: Array, up: Array, s: Stream) !Array {
    if (!kit.quicksilver_bridge.inSession()) {
        if (try fused_act.fusedSwiGLU(s, gate, up)) |fast| return fast;
    }
    const act = try cmm.silu(gate, s);
    defer _ = mlx.mlx_array_free(act);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_multiply(&out, act, up, s));
    return out;
}

fn splitAndSwiglu2D(gate_up: Array, m: c_int, inter: c_int, s: Stream) !Array {
    if (kit.quicksilver_bridge.inSession()) {
        if (kit.quicksilver_bridge.hookFusedSwigluJoined(gate_up)) |fast| return fast;
    } else {
        if (try fused_act.swigluJoined(s, gate_up)) |fast| return fast;
    }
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
    if (kit.quicksilver_bridge.inSession()) {
        if (kit.quicksilver_bridge.hookMoeRouteTopK(logits, k, dt)) |rt| {
            return .{ .inds = rt.inds, .scores = rt.scores, .gate_logit = .{ .ctx = null } };
        }
    } else {
        if (try router_kernel.moeRouterTopK(s, logits, .{ .ctx = null }, k, .softmax, true, 1.0, dt, 0, 0, gate)) |rt| {
            return .{ .inds = rt.inds, .scores = rt.norm_scores, .gate_logit = rt.gate_logit };
        }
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
    expert_off: Array = .{ .ctx = null },

    fn deinit(self: *PrefillRouting) void {
        _ = mlx.mlx_array_free(self.order);
        _ = mlx.mlx_array_free(self.rmap);
        self.tiles.deinit();
        cmm.freeArr(&self.expert_off);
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

    if (kit.quicksilver_bridge.inSession()) return error.UnsupportedInSession;
    const tiles = try gather_qmm_nax.scanTiles(sorted_inds, total_pairs, e, bm_tile, s);
    return .{ .order = order, .rmap = rmap, .tiles = tiles };
}

fn preparePrefillRouting(inds_u32: Array, total_pairs: c_int, e: c_int, topk: c_int, s: Stream) !PrefillRouting {
    return preparePrefillRoutingHint8(inds_u32, total_pairs, e, topk, 64, s);
}

fn preparePrefillRoutingHint8ExpertOff(inds_u32: Array, total_pairs: c_int, e: c_int, topk: c_int, bm_tile: c_int, s: Stream) !PrefillRouting {
    const rt = try tnx.hint8_moe_fused.moeRouteTilesB256BmWithExpertOff(inds_u32, total_pairs, e, topk, bm_tile, s);
    return .{
        .order = rt.order,
        .rmap = rt.rmap,
        .tiles = .{ .tiles = rt.tiles, .count = rt.count, .max_tiles = rt.max_tiles },
        .expert_off = rt.expert_off,
    };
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
        const gu_q_dec = w.decodeGuQ();
        const gu_s_dec = w.decodeGuS();
        const dn_q_dec = w.decodeDnQ();
        const dn_s_dec = w.decodeDnS();
        _ = g_moe_gemv_calls.fetchAdd(1, .monotonic);
        const x_rot = if (h8l.xrotF32Enabled()) try ac.getRotF32(x_2d.ctx, x_2d, s) else try ac.getRotBf16(x_2d.ctx, x_2d, s);
        const xrot_dt: mlx.mlx_dtype = if (h8l.xrotF32Enabled()) .float32 else .bfloat16;
        var grp = try tnx.hint8_moe_fused.moeGroupSmallM(inds_u32, total_pairs, e, s);
        defer grp.deinit();
        if (gmode == 1) {
            if (!g_moe_grouped_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged expert-grouped HINT8 MoE decode GEMV (M={d}, E={d}, topk={d}, I={d})\n", .{ m, e, topk, inter });
            }
            const y1 = try tnx.hint8_moe_fused.moeGroupedGemvB256(x_rot, gu_q_dec, gu_s_dec, &grp, null, total_pairs, inter * 2, k, topk, true, out_dt, s);
            defer _ = mlx.mlx_array_free(y1);
            const act_rot = try tnx.hint8_moe_fused.swigluRotHint8(y1, xrot_dt, s);
            defer _ = mlx.mlx_array_free(act_rot);
            const y2_p = try tnx.hint8_moe_fused.moeGroupedGemvB256(act_rot, dn_q_dec, dn_s_dec, &grp, scores, total_pairs, k, inter, topk, false, out_dt, s);
            defer _ = mlx.mlx_array_free(y2_p);
            if (shared_fuse) |sf| {
                if (@rem(k, 4) == 0) {
                    shared_fused_out.* = true;
                    return try tnx.hint8_moe_fused.moeSumTopKWithShared(y2_p, sf.s_down, sf.gate, m, k, topk, out_dt, s);
                }
            }
            return try tnx.hint8_moe_fused.moeSumTopK(y2_p, m, k, topk, out_dt, s);
        }
        const y1 = try tnx.hint8_moe_fused.moeGroupedGemvV2B256(x_rot, gu_q_dec, gu_s_dec, &grp, null, total_pairs, inter * 2, k, topk, true, out_dt, s);
        defer _ = mlx.mlx_array_free(y1);
        const act_rot = try tnx.hint8_moe_fused.swigluRotHint8(y1, xrot_dt, s);
        defer _ = mlx.mlx_array_free(act_rot);
        if (gmode == 2) {
            const fuse_sh = (shared_fuse != null and @rem(k, 4) == 0);
            if (!g_moe_grouped_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged expert-grouped V2-Full HINT8 MoE decode GEMV (M={d}, E={d}, topk={d}, I={d}, shared_fuse={any})\n", .{ m, e, topk, inter, fuse_sh });
            }
            const y2_p = try tnx.hint8_moe_fused.moeGroupedGemvV2B256(act_rot, dn_q_dec, dn_s_dec, &grp, scores, total_pairs, k, inter, topk, false, out_dt, s);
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
                    return try tnx.hint8_moe_fused.moeGemvStage2WeightedSumShared(act_rot, dn_q_dec, dn_s_dec, inds_u32, scores, sf.s_down, sf.gate, m, k, inter, topk, out_dt, s);
                }
            }
            return try tnx.hint8_moe_fused.moeGemvStage2WeightedSum(act_rot, dn_q_dec, dn_s_dec, inds_u32, scores, m, k, inter, topk, out_dt, s);
        }
    }

    if (x_2d.ctx != null and m <= moeDecodeMaxM() and @rem(k, 512) == 0 and @rem(inter, 256) == 0) {
        const gu_q_dec = w.decodeGuQ();
        const gu_s_dec = w.decodeGuS();
        const dn_q_dec = w.decodeDnQ();
        const dn_s_dec = w.decodeDnS();
        _ = g_moe_gemv_calls.fetchAdd(1, .monotonic);
        if (m <= tnx.hint8_gemv.max_m and w8a8MoeDecodeEnabled() and tnx.refusalQuantActSmallM(x_2d) == null) {
            if (!g_moe_gemv_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged W8A8 HINT8 MoE decode GEMV (M={d}, E={d}, topk={d}, I={d})\n", .{ m, e, topk, inter });
            }
            const qx = try ac.getQuantSmallB256(x_2d.ctx, x_2d, s);
            const y1 = try tnx.hint8_moe_fused.moeGemvB256I8(qx.q, qx.s, gu_q_dec, gu_s_dec, inds_u32, total_pairs, inter * 2, k, topk, true, out_dt, s);
            defer _ = mlx.mlx_array_free(y1);
            const fmt_i = tnx.hint8Format(@intCast(inter)) orelse return error.InvalidHint8Shape;
            var q_act = try tnx.hint8_moe_fused.swigluQuantHint8(y1, fmt_i, s);
            defer q_act.deinit();
            if (shared_fuse) |sf| {
                shared_fused_out.* = true;
                return try tnx.hint8_moe_fused.moeGemvStage2WeightedSumSharedI8(q_act.q, q_act.s, dn_q_dec, dn_s_dec, inds_u32, scores, sf.s_down, sf.gate, m, k, inter, topk, out_dt, s);
            }
            return try tnx.hint8_moe_fused.moeGemvStage2WeightedSumI8(q_act.q, q_act.s, dn_q_dec, dn_s_dec, inds_u32, scores, m, k, inter, topk, out_dt, s);
        }
        if (!g_moe_gemv_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged high-occ HINT8 MoE decode GEMV (M={d}, E={d}, topk={d}, I={d})\n", .{ m, e, topk, inter });
        }
        const xrot_dt: mlx.mlx_dtype = if (h8l.xrotF32Enabled()) .float32 else .bfloat16;
        const use_s1_b16 = moeS1ReuseRotEnabled() and mlx.streamIsGpu(s) and !h8l.xrotF32Enabled();
        const x_rot = if (use_s1_b16) try ac.getRotBf16(x_2d.ctx, x_2d, s) else try ac.getRotF32(x_2d.ctx, x_2d, s);
        const dedup_ok = mlx.streamIsGpu(s) and m >= 2 and m <= 8 and total_pairs <= 64;
        const y1 = if (dedup_ok and moeDedupS1Enabled())
            try tnx.hint8_moe_fused.moeGemvStage1DedupB256(x_rot, gu_q_dec, gu_s_dec, inds_u32, m, k, inter * 2, topk, out_dt, s)
        else if (mlx.streamIsGpu(s))
            try tnx.hint8_moe_fused.moeGemvStage1B256(x_rot, gu_q_dec, gu_s_dec, inds_u32, m, k, inter * 2, topk, out_dt, s)
        else
            try tnx.hint8_moe.moeGemvB256(x_rot, gu_q_dec, gu_s_dec, inds_u32, total_pairs, inter * 2, k, topk, true, out_dt, s);
        defer _ = mlx.mlx_array_free(y1);
        const act_rot = try tnx.hint8_moe_fused.swigluRotHint8(y1, if (use_s1_b16) xrot_dt else .float32, s);
        defer _ = mlx.mlx_array_free(act_rot);
        if (shared_fuse) |sf| {
            shared_fused_out.* = true;
            if (dedup_ok and moeDedupS2Enabled()) {
                return try tnx.hint8_moe_fused.moeGemvStage2DedupWeightedSumShared(act_rot, dn_q_dec, dn_s_dec, inds_u32, scores, sf.s_down, sf.gate, m, k, inter, topk, out_dt, s);
            }
            return try tnx.hint8_moe_fused.moeGemvStage2WeightedSumShared(act_rot, dn_q_dec, dn_s_dec, inds_u32, scores, sf.s_down, sf.gate, m, k, inter, topk, out_dt, s);
        }
        if (dedup_ok and moeDedupS2Enabled()) {
            return try tnx.hint8_moe_fused.moeGemvStage2DedupWeightedSum(act_rot, dn_q_dec, dn_s_dec, inds_u32, scores, m, k, inter, topk, out_dt, s);
        }
        return try tnx.hint8_moe_fused.moeGemvStage2WeightedSum(act_rot, dn_q_dec, dn_s_dec, inds_u32, scores, m, k, inter, topk, out_dt, s);
    }

    var y_pairs: Array = undefined;
    if (x_2d.ctx != null and m <= tnx.hint8_gemv.max_m) {
        const gu_q_dec = w.decodeGuQ();
        const gu_s_dec = w.decodeGuS();
        const dn_q_dec = w.decodeDnQ();
        const dn_s_dec = w.decodeDnS();
        _ = g_moe_gemv_calls.fetchAdd(1, .monotonic);
        if (!g_moe_gemv_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged HINT8 MoE decode gather-GEMV (M={d}, E={d}, topk={d}, I={d})\n", .{ m, e, topk, inter });
        }
        const x_rot = try ac.getRotF32(x_2d.ctx, x_2d, s);
        const y1 = try tnx.hint8_moe.moeGemvB256(x_rot, gu_q_dec, gu_s_dec, inds_u32, total_pairs, inter * 2, k, topk, true, out_dt, s);
        defer _ = mlx.mlx_array_free(y1);
        const act = try splitAndSwiglu2D(y1, total_pairs, inter, s);
        defer _ = mlx.mlx_array_free(act);
        const act_rot = try tnx.rotateHint8(act, 256, .float32, s);
        defer _ = mlx.mlx_array_free(act_rot);
        y_pairs = try tnx.hint8_moe.moeGemvB256(act_rot, dn_q_dec, dn_s_dec, inds_u32, total_pairs, k, inter, topk, false, out_dt, s);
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

pub fn forwardRoutedHint4lWithShared(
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
    return forwardRoutedHint4lWithSharedDeferred(x_2d, inds, scores, w, ac, e, topk, k, inter, out_dt, shared_fuse, shared_fused_out, null, null, null, &.{}, s);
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
    pre_gu_i8_opt: ?*Array,
    pre_split2_opt: ?*PreUnpackSplit2,
    phase_a_extra: []const Array,
    s: Stream,
) !Array {
    const m = if (x_2d.ctx != null) mlx.getShape(x_2d)[0] else ac.m;
    const total_pairs = m * topk;
    const dec_max_m = effH4lDecodeMaxM();
    shared_fused_out.* = false;

    if (x_2d.ctx != null and m <= dec_max_m and w.cache != null and h4lI8CacheDecodeEnabled() and @rem(inter, 256) == 0 and @rem(k, 256) == 0) {
        const cp = try ensureHint4lI8Cache(w, e, inter, k, s);
        if (!g_h4l_i8_cache_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged HINT4->INT8 resident expert cache (mode={s}, M={d}, E={d}, I={d})\n", .{
                @tagName(h4lI8CacheMode()),
                m,
                e,
                inter,
            });
        }
        const h8: Hint8Experts = .{
            .gate_up_q = cp.gu_i8,
            .gate_up_s = w.gate_up_s,
            .down_q = cp.dn_i8,
            .down_s = w.down_s,
            .one_exp = if (moe1ExpViewEnabled() and cp.gu_v.ctx != null and cp.dn_v.ctx != null) .{
                .gu_v = cp.gu_v,
                .gus_v = if (w.one_exp) |*ov| ov.gus_v else .{ .ctx = null },
                .dn_v = cp.dn_v,
                .dns_v = if (w.one_exp) |*ov| ov.dns_v else .{ .ctx = null },
            } else null,
        };
        return forwardRoutedHint8WithShared(x_2d, inds, scores, &h8, ac, e, topk, k, inter, out_dt, shared_fuse, shared_fused_out, s);
    }

    const inds_u32 = try flattenIndsU32(inds, total_pairs, s);
    defer _ = mlx.mlx_array_free(inds_u32);

    const min_grouped_m: c_int = groupedMinM();
    const xrot_dt: mlx.mlx_dtype = if (h8l.xrotF32Enabled()) .float32 else .bfloat16;
    const in_ms_grp = cmm.inMultiStreamGroup();
    const ws_i8_mode = moeWsI8Mode();
    if (in_ms_grp and ws_i8_mode > 0 and m >= 17 and m <= dec_max_m and e <= 256 and total_pairs <= 8192 and
        mlx.streamIsGpu(s) and kit.mlx_device.naxAvailable() and
        @rem(k, 256) == 0 and @rem(inter, 256) == 0 and w.group_size == 16 and hint4lNLut(w) == 16)
    {
        const fmt_k_ws = tnx.hint8Format(@intCast(k)) orelse return error.InvalidHint8Shape;
        const x_key_ws: ?*anyopaque = if (x_2d.ctx != null) x_2d.ctx else ac.x_ctx;
        const qx_ws = try ac.getQuant(x_key_ws, x_2d, fmt_k_ws, s);
        const tile_pair: c_int = moeWsI8TilePair();
        const s2_bn: c_int = if (ws_i8_mode == 2) 128 else 64;
        if (!g_moe_ws_i8_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged Wave 14A direct WS-INT8 NAX MoE (mode={d}, s2_bn={d}, tile_pair={d}, M={d}, E={d}, topk={d}, I={d}, K={d})\n", .{
                ws_i8_mode, s2_bn, tile_pair, m, e, topk, inter, k,
            });
        }
        _ = g_moe_gemm_calls.fetchAdd(1, .monotonic);
        const sh_dn_opt: ?Array = if (shared_fuse) |sf| sf.s_down else null;
        const sh_gt_opt: ?Array = if (shared_fuse) |sf| sf.gate else null;
        if (shared_fuse != null) shared_fused_out.* = true;
        return try tnx.hint4l.moe.moeInlineI8NaxForward(
            qx_ws.q,
            qx_ws.s,
            inds_u32,
            scores,
            w.gate_up_q,
            w.gate_up_m,
            w.gate_up_s,
            w.down_q,
            w.down_m,
            w.down_s,
            sh_dn_opt,
            sh_gt_opt,
            m,
            k,
            inter,
            e,
            topk,
            tile_pair,
            s2_bn,
            out_dt,
            s,
        );
    }
    const use_h4l_grp_v2 = in_ms_grp and h4lGrpV2Enabled() and m >= 17 and inter == 512 and k == 2048 and topk == 8 and w.group_size == 16 and hint4lNLut(w) == 16;
    const use_h4l_m17_reglut = in_ms_grp and !use_h4l_grp_v2 and tnx.hint4l.moe.h4lM17RegLutEnabled() and moeGroupS2FuseMode() == 0 and m >= 17 and mlx.streamIsGpu(s) and inter == 512 and k >= 1024 and w.group_size == 16 and hint4lNLut(w) == 16;
    const use_h4l_nax_v2 = in_ms_grp and !use_h4l_grp_v2 and !use_h4l_m17_reglut and moeNaxV2Enabled() and moeGroupS2FuseMode() == 0 and m >= 17 and total_pairs <= 2048 and mlx.streamIsGpu(s) and kit.mlx_device.naxAvailable() and xrot_dt == .bfloat16 and inter == 512 and k >= 256 and @rem(k, 256) == 0 and @rem(inter, 256) == 0 and w.group_size == 16 and hint4lNLut(w) == 16;
    const hybrid_hot_t: c_int = moeHybridHotThreshold();
    const use_h4l_hybrid_hot = (in_ms_grp or m <= 511) and !use_h4l_grp_v2 and !use_h4l_m17_reglut and !use_h4l_nax_v2 and hybrid_hot_t > 0 and moeGroupS2FuseMode() == 0 and m >= 17 and mlx.streamIsGpu(s) and kit.mlx_device.naxAvailable() and xrot_dt == .bfloat16 and inter == 512 and k >= 1024 and @rem(k, 256) == 0 and @rem(inter * 2, 64) == 0 and w.group_size == 16 and hint4lNLut(w) == 16;
    const use_h4l_m17_s12_sorted = in_ms_grp and !use_h4l_grp_v2 and !use_h4l_m17_reglut and !use_h4l_nax_v2 and !use_h4l_hybrid_hot and moeS12SortedEnabled() and moeGroupS2FuseMode() == 0 and m >= 17 and mlx.streamIsGpu(s) and inter == 512 and k >= 1024 and w.group_size == 16 and hint4lNLut(w) == 16;
    const use_h4l_m17_s1_swiglu = in_ms_grp and !use_h4l_grp_v2 and !use_h4l_m17_reglut and !use_h4l_nax_v2 and !use_h4l_hybrid_hot and !use_h4l_m17_s12_sorted and moeS1SwigluEnabled() and moeGroupS2FuseMode() == 0 and m >= 17 and mlx.streamIsGpu(s) and inter == 512 and k >= 1024 and w.group_size == 16 and hint4lNLut(w) == 16;
    const use_h4l_m17_s2_coalesce_grp = in_ms_grp and moeS2CoalesceEnabled() and m >= 17;
    const use_h4l_m17_s2_coalesce_solo = !in_ms_grp and moeS2CoalesceSoloEnabled() and groupedMoeEnabled() and m >= min_grouped_m;
    const use_h4l_m17_s2_coalesce = (use_h4l_m17_s2_coalesce_grp or use_h4l_m17_s2_coalesce_solo) and !use_h4l_grp_v2 and !use_h4l_m17_reglut and !use_h4l_nax_v2 and !use_h4l_hybrid_hot and !use_h4l_m17_s12_sorted and !use_h4l_m17_s1_swiglu and moeGroupS2FuseMode() == 0 and mlx.streamIsGpu(s) and inter == 512 and k >= 1024 and w.group_size == 16 and hint4lNLut(w) == 16;
    const max_decode_pairs: c_int = if (in_ms_grp) 8192 else 4096;
    if (x_2d.ctx != null and ((groupedMoeEnabled() and m >= min_grouped_m) or use_h4l_grp_v2 or use_h4l_m17_reglut or use_h4l_nax_v2 or use_h4l_hybrid_hot or use_h4l_m17_s12_sorted or use_h4l_m17_s1_swiglu or use_h4l_m17_s2_coalesce) and m <= dec_max_m and e <= 256 and total_pairs <= max_decode_pairs and @rem(k, 256) == 0 and @rem(inter, 256) == 0) {
        const gu_q_dec = w.decodeGuQ();
        const gu_m_dec = w.decodeGuM();
        const gu_s_dec = w.decodeGuS();
        const dn_q_dec = w.decodeDnQ();
        const dn_m_dec = w.decodeDnM();
        const dn_s_dec = w.decodeDnS();
        _ = g_moe_gemv_calls.fetchAdd(1, .monotonic);
        if (use_h4l_grp_v2) {
            if (!g_h4l_grp_v2_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged grouped Reg-LUT V2 HINT4 L4G16 MoE (M={d}, E={d}, topk={d}, I={d}, K={d})\n", .{ m, e, topk, inter, k });
            }
        } else if (use_h4l_m17_reglut) {
            if (!g_h4l_m17_reglut_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged M17 Reg-LUT sorted HINT4 L4G16 MoE (M={d}, E={d}, topk={d}, I={d}, K={d})\n", .{ m, e, topk, inter, k });
            }
        } else if (use_h4l_nax_v2) {
            if (!g_moe_nax_v2_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged Wave 12A NAX V2 HINT4 L4G16 MoE (MODE 26 bitmask route + MODE 27 fused SwiGLU + rotHint8Only + MODE 28 Down, M={d}, E={d}, topk={d}, I={d}, K={d})\n", .{ m, e, topk, inter, k });
            }
        } else if (use_h4l_hybrid_hot) {
            if (!g_moe_hybrid_hot_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged Wave 11 Hybrid Hot/Cold BF16 NAX HINT4 L4G16 MoE (M={d}, E={d}, topk={d}, I={d}, K={d}, T_HOT={d}, pure_hot={any})\n", .{ m, e, topk, inter, k, hybrid_hot_t, hybrid_hot_t == 1 });
            }
        } else if (use_h4l_m17_s12_sorted) {
            if (!g_moe_s12_sorted_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged Wave 10C Constant-LUT M17 S1->S2 sorted coalesced HINT4 L4G16 MoE (M={d}, E={d}, topk={d}, I={d}, K={d}, fix57={any})\n", .{ m, e, topk, inter, k, tnx.hint4l.moe.h4lS1Fix57Enabled() });
            }
        } else if (use_h4l_m17_s1_swiglu) {
            if (!g_moe_s1_swiglu_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged Wave 8A Constant-LUT M17 S1-SwiGLU + coalesced S2 HINT4 L4G16 MoE (M={d}, E={d}, topk={d}, I={d}, K={d})\n", .{ m, e, topk, inter, k });
            }
        } else if (use_h4l_m17_s2_coalesce) {
            if (!g_moe_s2_coalesce_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged Constant-LUT M17 coalesced S2 HINT4 L4G16 MoE (M={d}, E={d}, topk={d}, I={d}, K={d}, solo={any})\n", .{ m, e, topk, inter, k, use_h4l_m17_s2_coalesce_solo });
            }
        } else if (!g_moe_hint4l_gemv_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged expert-grouped HINT4 L4G{d} MoE decode GEMV (M={d}, E={d}, topk={d}, I={d})\n", .{ w.group_size, m, e, topk, inter });
        }
        const x_rot = if (h8l.xrotF32Enabled()) try ac.getRotF32(x_2d.ctx, x_2d, s) else try ac.getRotBf16(x_2d.ctx, x_2d, s);
        if (use_h4l_nax_v2) {
            var rt = try tnx.hint4l.moe.moeRouteNaxV2(inds_u32, total_pairs, e, s);
            defer rt.deinit();
            const act_sw = try tnx.hint4l.moe.moeNaxV2Stage1Swiglu(x_rot, gu_q_dec, gu_m_dec, gu_s_dec, &rt, total_pairs, inter, k, topk, out_dt, s);
            defer _ = mlx.mlx_array_free(act_sw);
            const act_rot_sorted = try tnx.hint8_moe_fused.rotHint8Only(act_sw, .bfloat16, s);
            defer _ = mlx.mlx_array_free(act_rot_sorted);
            const y2_sorted = try tnx.hint4l.moe.moeNaxV2Stage2(act_rot_sorted, dn_q_dec, dn_m_dec, dn_s_dec, &rt, scores, total_pairs, k, inter, out_dt, s);
            defer _ = mlx.mlx_array_free(y2_sorted);
            if (shared_fuse) |sf| {
                shared_fused_out.* = true;
                return try tnx.hint8_moe_fused.moeSumTopKWithSharedInv(y2_sorted, rt.inv_pair, sf.s_down, sf.gate, m, k, topk, out_dt, s);
            }
            return try tnx.hint8_moe_fused.moeSumTopKInv(y2_sorted, rt.inv_pair, m, k, topk, out_dt, s);
        }
        if (use_h4l_hybrid_hot) {
            var hgrp = try tnx.hint4l.moe.moeGroupSmallMHybrid(inds_u32, total_pairs, e, hybrid_hot_t, s);
            defer hgrp.deinit();
            const s1 = try tnx.hint4l.moe.moeHybridHotColdStage1(x_rot, gu_q_dec, gu_m_dec, gu_s_dec, &hgrp, total_pairs, inter * 2, k, topk, out_dt, s);
            defer _ = mlx.mlx_array_free(s1.y);
            defer if (s1.dep) |d| {
                _ = mlx.mlx_array_free(d);
            };
            const act_rot_sorted = try tnx.hint8_moe_fused.swigluRotHint8WithDep(s1.y, s1.dep, .bfloat16, s);
            defer _ = mlx.mlx_array_free(act_rot_sorted);
            const s2 = try tnx.hint4l.moe.moeHybridHotColdStage2(act_rot_sorted, dn_q_dec, dn_m_dec, dn_s_dec, &hgrp, scores, total_pairs, k, inter, topk, out_dt, s);
            defer _ = mlx.mlx_array_free(s2.y);
            defer if (s2.dep) |d| {
                _ = mlx.mlx_array_free(d);
            };
            if (shared_fuse) |sf| {
                shared_fused_out.* = true;
                return try tnx.hint8_moe_fused.moeSumTopKWithSharedInvWithDep(s2.y, hgrp.grp.inv_pair, s2.dep, sf.s_down, sf.gate, m, k, topk, out_dt, s);
            }
            return try tnx.hint8_moe_fused.moeSumTopKInvWithDep(s2.y, hgrp.grp.inv_pair, s2.dep, m, k, topk, out_dt, s);
        }
        const need_inv_pair = use_h4l_m17_s12_sorted or use_h4l_m17_s1_swiglu or use_h4l_m17_s2_coalesce;
        var grp = if (total_pairs > 1024)
            (if (need_inv_pair)
                try tnx.hint4l.moe.moeGroupSmallM2048WithInv(inds_u32, total_pairs, e, s)
            else
                try tnx.hint4l.moe.moeGroupSmallM2048(inds_u32, total_pairs, e, s))
        else if (need_inv_pair)
            try tnx.hint8_moe_fused.moeGroupSmallMWithInv(inds_u32, total_pairs, e, s)
        else
            try tnx.hint8_moe_fused.moeGroupSmallM(inds_u32, total_pairs, e, s);
        defer grp.deinit();
        if (use_h4l_grp_v2) {
            const act_rot_sorted = try tnx.hint4l.moe.groupedS1SwigluRotRegLut(x_rot, gu_q_dec, gu_m_dec, gu_s_dec, &grp, total_pairs, inter, k, topk, xrot_dt, s);
            defer _ = mlx.mlx_array_free(act_rot_sorted);
            if (shared_fuse) |sf| {
                shared_fused_out.* = true;
                return try tnx.hint4l.moe.groupedS2RegLutDet5WithShared(act_rot_sorted, dn_q_dec, dn_m_dec, dn_s_dec, &grp, scores, sf.s_down, sf.gate, m, k, inter, topk, out_dt, s);
            }
            return try tnx.hint4l.moe.groupedS2RegLutDet5(act_rot_sorted, dn_q_dec, dn_m_dec, dn_s_dec, &grp, scores, m, k, inter, topk, out_dt, s);
        }
        if (use_h4l_m17_reglut) {
            const y1_sorted = try tnx.hint4l.moe.moeGroupedGemvM17RegLutS1Sorted(x_rot, gu_q_dec, gu_m_dec, gu_s_dec, &grp, total_pairs, inter * 2, k, topk, out_dt, s);
            defer _ = mlx.mlx_array_free(y1_sorted);
            const act_rot_sorted = try tnx.hint8_moe_fused.swigluRotHint8(y1_sorted, xrot_dt, s);
            defer _ = mlx.mlx_array_free(act_rot_sorted);
            const y2_p = try tnx.hint4l.moe.moeGroupedGemvM17RegLutS2SortedX(act_rot_sorted, dn_q_dec, dn_m_dec, dn_s_dec, &grp, scores, total_pairs, k, inter, topk, out_dt, s);
            defer _ = mlx.mlx_array_free(y2_p);
            if (shared_fuse) |sf| {
                shared_fused_out.* = true;
                return try tnx.hint8_moe_fused.moeSumTopKWithShared(y2_p, sf.s_down, sf.gate, m, k, topk, out_dt, s);
            }
            return try tnx.hint8_moe_fused.moeSumTopK(y2_p, m, k, topk, out_dt, s);
        }
        if (use_h4l_m17_s12_sorted) {
            const y1_sorted = try tnx.hint4l.moe.moeGroupedGemvM17S1SortedOut(x_rot, gu_q_dec, gu_m_dec, gu_s_dec, &grp, total_pairs, inter * 2, k, topk, out_dt, s);
            defer _ = mlx.mlx_array_free(y1_sorted);
            const act_rot_sorted = try tnx.hint8_moe_fused.swigluRotHint8(y1_sorted, xrot_dt, s);
            defer _ = mlx.mlx_array_free(act_rot_sorted);
            const y2_sorted = try tnx.hint4l.moe.moeGroupedGemvM17S2SortedInOut(act_rot_sorted, dn_q_dec, dn_m_dec, dn_s_dec, &grp, scores, total_pairs, k, inter, topk, out_dt, s);
            defer _ = mlx.mlx_array_free(y2_sorted);
            if (shared_fuse) |sf| {
                shared_fused_out.* = true;
                return try tnx.hint8_moe_fused.moeSumTopKWithSharedInv(y2_sorted, grp.inv_pair, sf.s_down, sf.gate, m, k, topk, out_dt, s);
            }
            return try tnx.hint8_moe_fused.moeSumTopKInv(y2_sorted, grp.inv_pair, m, k, topk, out_dt, s);
        }
        if (use_h4l_m17_s1_swiglu) {
            const act_sw_sorted = try tnx.hint4l.moe.moeGroupedGemvM17S1SwigluSorted(x_rot, gu_q_dec, gu_m_dec, gu_s_dec, &grp, total_pairs, inter, k, topk, out_dt, s);
            defer _ = mlx.mlx_array_free(act_sw_sorted);
            const act_rot_sorted = try tnx.hint8_gemv.rotateHint8(act_sw_sorted, 256, xrot_dt, s);
            defer _ = mlx.mlx_array_free(act_rot_sorted);
            const y2_sorted = try tnx.hint4l.moe.moeGroupedGemvM17S2SortedInOut(act_rot_sorted, dn_q_dec, dn_m_dec, dn_s_dec, &grp, scores, total_pairs, k, inter, topk, out_dt, s);
            defer _ = mlx.mlx_array_free(y2_sorted);
            if (shared_fuse) |sf| {
                shared_fused_out.* = true;
                return try tnx.hint8_moe_fused.moeSumTopKWithSharedInv(y2_sorted, grp.inv_pair, sf.s_down, sf.gate, m, k, topk, out_dt, s);
            }
            return try tnx.hint8_moe_fused.moeSumTopKInv(y2_sorted, grp.inv_pair, m, k, topk, out_dt, s);
        }
        if (use_h4l_m17_s2_coalesce) {
            const y1_c = try tnx.hint4l.moe.moeGroupedGemvHint4lB256(x_rot, gu_q_dec, gu_m_dec, gu_s_dec, &grp, null, total_pairs, inter * 2, k, topk, true, w.group_size, out_dt, s);
            defer _ = mlx.mlx_array_free(y1_c);
            const act_rot_c = try tnx.hint8_moe_fused.swigluRotHint8(y1_c, xrot_dt, s);
            defer _ = mlx.mlx_array_free(act_rot_c);
            const y2_sorted = try tnx.hint4l.moe.moeGroupedGemvM17S2Coalesced(act_rot_c, dn_q_dec, dn_m_dec, dn_s_dec, &grp, scores, total_pairs, k, inter, topk, out_dt, s);
            defer _ = mlx.mlx_array_free(y2_sorted);
            if (shared_fuse) |sf| {
                shared_fused_out.* = true;
                return try tnx.hint8_moe_fused.moeSumTopKWithSharedInv(y2_sorted, grp.inv_pair, sf.s_down, sf.gate, m, k, topk, out_dt, s);
            }
            return try tnx.hint8_moe_fused.moeSumTopKInv(y2_sorted, grp.inv_pair, m, k, topk, out_dt, s);
        }
        const y1 = try tnx.hint4l.moe.moeGroupedGemvHint4lB256(x_rot, gu_q_dec, gu_m_dec, gu_s_dec, &grp, null, total_pairs, inter * 2, k, topk, true, w.group_size, out_dt, s);
        defer _ = mlx.mlx_array_free(y1);
        const grp_s2_fuse = moeGroupS2FuseMode();
        const dn_m_dt = mlx.mlx_array_dtype(dn_m_dec);
        if (grp_s2_fuse == 1 and w.group_size == 16 and (dn_m_dt == .uint64 or dn_m_dt == .uint8) and inter == 512 and topk <= 8) {
            if (shared_fuse) |sf| {
                shared_fused_out.* = true;
                return try tnx.hint4l.moe.moeGemvHint4lStage2SwigluRotWsumShared(y1, dn_q_dec, dn_m_dec, dn_s_dec, inds_u32, scores, sf.s_down, sf.gate, m, k, inter, topk, w.group_size, out_dt, s);
            }
            return try tnx.hint4l.moe.moeGemvHint4lStage2SwigluRotWsum(y1, dn_q_dec, dn_m_dec, dn_s_dec, inds_u32, scores, m, k, inter, topk, w.group_size, out_dt, s);
        }
        const act_rot = try tnx.hint8_moe_fused.swigluRotHint8(y1, xrot_dt, s);
        defer _ = mlx.mlx_array_free(act_rot);
        if (grp_s2_fuse == 2) {
            if (shared_fuse) |sf| {
                shared_fused_out.* = true;
                return try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSumShared(act_rot, dn_q_dec, dn_m_dec, dn_s_dec, inds_u32, scores, sf.s_down, sf.gate, m, k, inter, topk, w.group_size, out_dt, s);
            }
            return try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSum(act_rot, dn_q_dec, dn_m_dec, dn_s_dec, inds_u32, scores, m, k, inter, topk, w.group_size, out_dt, s);
        }
        const y2_p = try tnx.hint4l.moe.moeGroupedGemvHint4lB256(act_rot, dn_q_dec, dn_m_dec, dn_s_dec, &grp, scores, total_pairs, k, inter, topk, false, w.group_size, out_dt, s);
        defer _ = mlx.mlx_array_free(y2_p);
        if (shared_fuse) |sf| {
            shared_fused_out.* = true;
            return try tnx.hint8_moe_fused.moeSumTopKWithShared(y2_p, sf.s_down, sf.gate, m, k, topk, out_dt, s);
        }
        return try tnx.hint8_moe_fused.moeSumTopK(y2_p, m, k, topk, out_dt, s);
    }

    if (x_2d.ctx != null and m <= dec_max_m) {
        const gu_q_dec = w.decodeGuQ();
        const gu_m_dec = w.decodeGuM();
        const gu_s_dec = w.decodeGuS();
        const dn_q_dec = w.decodeDnQ();
        const dn_m_dec = w.decodeDnM();
        const dn_s_dec = w.decodeDnS();
        _ = g_moe_gemv_calls.fetchAdd(1, .monotonic);
        if (w8a8MoeDecodeEnabled() and @rem(k, 256) == 0 and @rem(inter, 256) == 0 and tnx.refusalQuantActSmallM(x_2d) == null) {
            if (!g_moe_hint4l_gemv_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged W8A8 HINT4 L4G{d} MoE decode GEMV (M={d}, E={d}, topk={d}, I={d})\n", .{ w.group_size, m, e, topk, inter });
            }
            const qx = try ac.getQuantSmallB256(x_2d.ctx, x_2d, s);
            const y1 = try tnx.hint4l.moe.moeGemvHint4lB256I8(qx.q, qx.s, gu_q_dec, gu_m_dec, gu_s_dec, inds_u32, total_pairs, inter * 2, k, topk, true, w.group_size, out_dt, s);
            defer _ = mlx.mlx_array_free(y1);
            const fmt_i = tnx.hint8Format(@intCast(inter)) orelse return error.InvalidHint8Shape;
            var q_act = try tnx.hint8_moe_fused.swigluQuantHint8(y1, fmt_i, s);
            defer q_act.deinit();
            if (shared_fuse) |sf| {
                shared_fused_out.* = true;
                return try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSumSharedI8(q_act.q, q_act.s, dn_q_dec, dn_m_dec, dn_s_dec, inds_u32, scores, sf.s_down, sf.gate, m, k, inter, topk, w.group_size, out_dt, s);
            }
            return try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSumI8(q_act.q, q_act.s, dn_q_dec, dn_m_dec, dn_s_dec, inds_u32, scores, m, k, inter, topk, w.group_size, out_dt, s);
        }
        const x_rot = if (h8l.xrotF32Enabled()) try ac.getRotF32(x_2d.ctx, x_2d, s) else try ac.getRotBf16(x_2d.ctx, x_2d, s);
        const gu_m_dt = mlx.mlx_array_dtype(w.gate_up_m);
        const dn_m_dt = mlx.mlx_array_dtype(w.down_m);
        if (moeM2FusEnabled() and w.group_size == 16 and
            (gu_m_dt == .uint64 or gu_m_dt == .uint8) and
            (dn_m_dt == .uint64 or dn_m_dt == .uint8) and
            inter == 512 and topk <= 8 and @rem(k, 256) == 0)
        {
            if (!g_moe_hint4l_gemv_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged fused 2-launch m2fus HINT4XL MoE decode GEMV (M={d}, E={d}, topk={d}, I={d})\n", .{ m, e, topk, inter });
            }
            const y1_gu = try tnx.hint4l.moe.moeGemvHint4lB256(x_rot, gu_q_dec, gu_m_dec, gu_s_dec, inds_u32, total_pairs, inter * 2, k, topk, true, w.group_size, out_dt, s);
            defer _ = mlx.mlx_array_free(y1_gu);
            if (shared_fuse) |sf| {
                shared_fused_out.* = true;
                return try tnx.hint4l.moe.moeGemvHint4lStage2SwigluRotWsumShared(y1_gu, dn_q_dec, dn_m_dec, dn_s_dec, inds_u32, scores, sf.s_down, sf.gate, m, k, inter, topk, w.group_size, out_dt, s);
            }
            return try tnx.hint4l.moe.moeGemvHint4lStage2SwigluRotWsum(y1_gu, dn_q_dec, dn_m_dec, dn_s_dec, inds_u32, scores, m, k, inter, topk, w.group_size, out_dt, s);
        }
        if (!g_moe_hint4l_gemv_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged HINT4 L4G{d} MoE decode GEMV (M={d}, E={d}, topk={d}, I={d})\n", .{ w.group_size, m, e, topk, inter });
        }
        const y1 = try tnx.hint4l.moe.moeGemvHint4lB256(x_rot, gu_q_dec, gu_m_dec, gu_s_dec, inds_u32, total_pairs, inter * 2, k, topk, true, w.group_size, out_dt, s);
        defer _ = mlx.mlx_array_free(y1);
        const act_rot = try tnx.hint8_moe_fused.swigluRotHint8(y1, xrot_dt, s);
        defer _ = mlx.mlx_array_free(act_rot);
        if (shared_fuse) |sf| {
            shared_fused_out.* = true;
            return try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSumShared(act_rot, dn_q_dec, dn_m_dec, dn_s_dec, inds_u32, scores, sf.s_down, sf.gate, m, k, inter, topk, w.group_size, out_dt, s);
        }
        return try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSum(act_rot, dn_q_dec, dn_m_dec, dn_s_dec, inds_u32, scores, m, k, inter, topk, w.group_size, out_dt, s);
    }

    _ = g_moe_gemm_calls.fetchAdd(1, .monotonic);
    const fmt_k = tnx.hint8Format(@intCast(k)) orelse return error.InvalidHint8Shape;
    const fmt_i = tnx.hint8Format(@intCast(inter)) orelse return error.InvalidHint8Shape;
    const x_key: ?*anyopaque = if (x_2d.ctx != null) x_2d.ctx else ac.x_ctx;
    const qx = try ac.getQuant(x_key, x_2d, fmt_k, s);

    if (w.cache != null and @rem(inter, 256) == 0 and @rem(k, 256) == 0 and m >= h4lI8CacheMinM()) {
        const cp = try ensureHint4lI8Cache(w, e, inter, k, s);
        if (!g_h4l_i8_cache_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged HINT4->INT8 resident expert cache (mode={s}, M={d}, E={d}, I={d})\n", .{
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
        if (shared_fuse) |sf| {
            if (moeS2FuseSharedEnabled() and @rem(k, 4) == 0) {
                shared_fused_out.* = true;
                return try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(q_act_cache.q, cp.dn_i8, q_act_cache.s, w.down_s, pr_cache.tiles.tiles, pr_cache.tiles.count, pr_cache.order, scores, sf.s_down, sf.gate, total_pairs, pr_cache.tiles.max_tiles, k, inter, m, topk, out_dt, 64, s);
            }
        }
        return try tnx.hint8_moe_fused.coopGemmStage2ScatterB256(q_act_cache.q, cp.dn_i8, q_act_cache.s, w.down_s, pr_cache.tiles.tiles, pr_cache.tiles.count, pr_cache.order, scores, total_pairs, pr_cache.tiles.max_tiles, k, inter, m, topk, out_dt, s);
    }

    if (!g_moe_hint4l_gemm_logged.swap(true, .monotonic)) {
        log.info("[qwen4_hint8] engaged HINT4 L4G{d} MoE prefill NAX GEMM (M={d}, E={d}, topk={d}, I={d})\n", .{ w.group_size, m, e, topk, inter });
    }

    if (canUseHint4lPairM(w, m, k, inter)) {
        if (!g_h4l_pairm_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged direct HINT4 PairM (BM=128) unpack-free MoE\n", .{});
        }
        var pr_pm = try preparePrefillRouting(inds_u32, total_pairs, e, topk, s);
        defer pr_pm.deinit();
        var pt = try tnx.hint4l.moe.routePairTilesHint4l(pr_pm.tiles.tiles, pr_pm.tiles.count, pr_pm.tiles.max_tiles, s);
        defer pt.deinit();
        var q_act_pm = try tnx.hint4l.moe.coopGemmHint4lStage1SwigluQuantPairM(
            qx.q,
            w.gate_up_q,
            w.gate_up_m,
            qx.s,
            w.gate_up_s,
            pt.ptiles,
            pt.pcount,
            pr_pm.rmap,
            total_pairs,
            pt.max_ptiles,
            inter,
            k,
            true,
            w.group_size,
            s,
        );
        defer q_act_pm.deinit();
        if (comptime @hasDecl(tnx.hint4l.moe, "coopGemmHint4lStage2ScatterPairMWithShared")) {
            if (shared_fuse) |sf| {
                if (moeS2FuseSharedEnabled() and @rem(k, 4) == 0) {
                    shared_fused_out.* = true;
                    return try tnx.hint4l.moe.coopGemmHint4lStage2ScatterPairMWithShared(
                        q_act_pm.q,
                        w.down_q,
                        w.down_m,
                        q_act_pm.s,
                        w.down_s,
                        pt.ptiles,
                        pt.pcount,
                        pr_pm.order,
                        scores,
                        sf.s_down,
                        sf.gate,
                        total_pairs,
                        pt.max_ptiles,
                        k,
                        inter,
                        m,
                        topk,
                        w.group_size,
                        out_dt,
                        s,
                    );
                }
            }
        }
        return try tnx.hint4l.moe.coopGemmHint4lStage2ScatterPairM(
            q_act_pm.q,
            w.down_q,
            w.down_m,
            q_act_pm.s,
            w.down_s,
            pt.ptiles,
            pt.pcount,
            pr_pm.order,
            scores,
            total_pairs,
            pt.max_ptiles,
            k,
            inter,
            m,
            topk,
            w.group_size,
            out_dt,
            s,
        );
    }

    const direct_nax = h4lDirectNaxEnabled();
    const min_unpack_m = unpackPrefillMinM();
    if (direct_nax and m >= 17 and (min_unpack_m == 0 or m < min_unpack_m) and @rem(inter, 256) == 0 and @rem(k, 256) == 0) {
        const prefill_chunk = moePrefillChunk();
        if (!g_h4l_direct_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged direct HINT4 L4G{d} NAX Stage1+Stage2 prefill (M={d}, E={d}, topk={d}, I={d}, chunk={d})\n", .{ w.group_size, m, e, topk, inter, prefill_chunk });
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

    const strip_sz = h4lUnpackStripSize();
    const will_unpack = !(in_ms_grp and m <= dec_max_m) and min_unpack_m > 0 and (!direct_nax or m >= min_unpack_m) and @rem(inter, 256) == 0 and @rem(k, 256) == 0;
    const use_unpack_strip = will_unpack and strip_sz > 0 and mlx.streamIsGpu(s) and
        e >= 1 and e <= 256 and topk >= 1 and topk <= 15 and m * topk == total_pairs and
        m > dec_max_m and @as(i64, m) * @as(i64, k) <= 0x7FFFFFFE and
        comptime (@hasDecl(tnx.hint4l.moe, "unpackHint4lMoeSliceToI8") and @hasDecl(tnx.hint8_moe_fused, "stripedStage1Init"));

    var pr = if (use_unpack_strip)
        try preparePrefillRoutingHint8ExpertOff(inds_u32, total_pairs, e, topk, 64, s)
    else
        try preparePrefillRouting(inds_u32, total_pairs, e, topk, s);
    defer pr.deinit();

    if (will_unpack) {
        if (use_unpack_strip) {
            if (!g_h4l_unpack_strip_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged HINT4 L4G{d} expert-striped SLC unpack (strip={d}, M={d}, E={d}, topk={d}, I={d})\n", .{ w.group_size, strip_sz, m, e, topk, inter });
            }
            _ = phase_a_extra;
            const n_strips: c_int = @divTrunc(e + strip_sz - 1, strip_sz);
            var s1_st = try tnx.hint8_moe_fused.stripedStage1Init(pr.tiles.count, total_pairs, inter, s);
            defer s1_st.deinit();
            var e_lo: c_int = 0;
            while (e_lo < e) : (e_lo += strip_sz) {
                const e_cnt = @min(strip_sz, e - e_lo);
                const dep_s1: Array = if (e_lo == 0) qx.s else s1_st.sync;
                const gu_s = try tnx.hint4l.moe.unpackHint4lMoeSliceToI8(w.gate_up_q, w.gate_up_m, dep_s1, e_lo, e_cnt, inter * 2, k, w.group_size, s);
                defer _ = mlx.mlx_array_free(gu_s);
                try tnx.hint8_moe_fused.stripedStage1Step(&s1_st, qx.q, gu_s, qx.s, w.gate_up_s, pr.tiles.tiles, pr.tiles.count, pr.rmap, pr.expert_off, e_lo, e_lo + e_cnt, n_strips, total_pairs, pr.tiles.max_tiles, inter, k, s);
            }
            var q_act_st = try tnx.hint8_moe_fused.stripedStage1Finish(&s1_st, total_pairs, inter, s);
            defer q_act_st.deinit();

            var s2_st = try tnx.hint8_moe_fused.stripedStage2Init(pr.tiles.count, m, k, s);
            defer s2_st.deinit();
            var e2_lo: c_int = 0;
            while (e2_lo < e) : (e2_lo += strip_sz) {
                const e2_cnt = @min(strip_sz, e - e2_lo);
                const dep_s2: Array = if (e2_lo == 0) q_act_st.s else s2_st.sync;
                const dn_s = try tnx.hint4l.moe.unpackHint4lMoeSliceToI8(w.down_q, w.down_m, dep_s2, e2_lo, e2_cnt, k, inter, w.group_size, s);
                defer _ = mlx.mlx_array_free(dn_s);
                try tnx.hint8_moe_fused.stripedStage2Step(&s2_st, q_act_st.q, dn_s, q_act_st.s, w.down_s, pr.tiles.tiles, pr.tiles.count, pr.order, scores, pr.expert_off, e2_lo, e2_lo + e2_cnt, n_strips, total_pairs, pr.tiles.max_tiles, k, inter, m, topk, 64, s);
            }
            if (det5_defer_opt) |d5| {
                d5.* = try tnx.hint8_moe_fused.stripedStage2FinishDet5(&s2_st, s);
                return .{ .ctx = null };
            }
            if (shared_fuse) |sf| {
                if (moeS2FuseSharedEnabled() and @rem(k, 4) == 0) {
                    shared_fused_out.* = true;
                    return try tnx.hint8_moe_fused.stripedStage2Finish(&s2_st, sf.s_down, sf.gate, m, k, out_dt, s);
                }
            }
            return try tnx.hint8_moe_fused.stripedStage2Finish(&s2_st, null, null, m, k, out_dt, s);
        }
        const can_inline_h4l = w.group_size == 16 and
            mlx.mlx_array_dtype(w.gate_up_m) == .uint64 and
            mlx.mlx_array_dtype(w.down_m) == .uint64 and
            m > dec_max_m and
            @rem(inter, 256) == 0 and
            @rem(k, 256) == 0;
        const has_inline_s1 = comptime @hasDecl(tnx.hint8_moe_fused, "coopGemmStage1Hint4lInlineSwigluQuantB256");
        const has_inline_s2 = comptime (@hasDecl(tnx.hint4l.moe, "coopGemmHint4lStage2Det5InlineB256") and @hasDecl(tnx.hint4l.moe, "coopGemmHint4lStage2Det5InlineDeferredB256"));
        const has_inline_s2_quad = comptime (@hasDecl(tnx.hint4l.moe, "coopGemmHint4lStage2Det5InlineQuadB256") and @hasDecl(tnx.hint4l.moe, "coopGemmHint4lStage2Det5InlineQuadDeferredB256"));
        const inline_s1: u8 = if (can_inline_h4l and has_inline_s1)
            h4lInlineS1Mode()
        else
            0;
        const req_inline_s2: u8 = if (can_inline_h4l) h4lInlineS2Mode() else 0;
        const inline_s2_mode: u8 = if (req_inline_s2 >= 2 and has_inline_s2_quad)
            req_inline_s2
        else if (req_inline_s2 >= 1 and has_inline_s2)
            1
        else
            0;
        const inline_s2: bool = inline_s2_mode > 0;
        if (inline_s1 > 0 or inline_s2) {
            if (!g_h4l_inline_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged inline HINT4L MoE prefill (inline_s1={d}, inline_s2={d}, M={d}, E={d}, topk={d}, I={d})\n", .{ inline_s1, inline_s2_mode, m, e, topk, inter });
            }
        }
        if ((inline_s1 == 0 or !inline_s2) and !g_h4l_unpack_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged HINT4 L4G{d} unpack+HINT8 fused NAX prefill (M={d}, E={d}, topk={d}, I={d})\n", .{ w.group_size, m, e, topk, inter });
        }
        _ = phase_a_extra;
        const selected_mode = h4lAsyncUnpackMode();
        const async_unpack = !(inline_s1 > 0 and inline_s2) and mlx.streamIsGpu(s) and m > dec_max_m and (selected_mode != 0 and (selected_mode < 8 or pre_split2_opt != null));
        const async_mode: u8 = if (async_unpack) selected_mode else 0;
        const dep_mode = async_mode == 3 or async_mode == 4 or async_mode >= 6;
        const async_dn_mode = async_mode == 5;
        if (async_unpack) {
            if (!g_h4l_async_unpack_logged.swap(true, .monotonic)) {
                if (async_dn_mode) {
                    log.info("[qwen4_hint8] engaged 2-stream DEP-paced Async-DN HINT4 unpack (mode={d}, M={d}, E={d}, topk={d}, I={d})\n", .{ async_mode, m, e, topk, inter });
                } else if (dep_mode) {
                    log.info("[qwen4_hint8] engaged 2-stream DEP-paced HINT4 unpack (mode={d}, M={d}, E={d}, topk={d}, I={d})\n", .{ async_mode, m, e, topk, inter });
                } else {
                    log.info("[qwen4_hint8] engaged 2-stream async ping-pong HINT4 unpack (mode={d}, M={d}, E={d}, topk={d}, I={d})\n", .{ async_mode, m, e, topk, inter });
                }
            }
        }
        const use_split2 = inline_s1 == 0 and h4lUnpackSplit2Enabled() and @rem(e, 2) == 0 and e >= 2 and
            comptime @hasDecl(tnx.hint8_moe_fused, "coopGemmStage1SwigluQuantB256SplitW");

        var gu_i8: Array = .{ .ctx = null };
        defer cmm.freeArr(&gu_i8);
        var w_lo: Array = .{ .ctx = null };
        defer cmm.freeArr(&w_lo);
        var w_hi: Array = .{ .ctx = null };
        defer cmm.freeArr(&w_hi);

        if (inline_s1 == 0) {
            if (use_split2) {
                if (!g_h4l_unpack_split2_logged.swap(true, .monotonic)) {
                    log.info("[qwen4_hint8] engaged HINT4 L4G{d} split-2 gate_up unpack (e_half={d}) + coopGemmStage1SwigluQuantB256SplitW\n", .{ w.group_size, @divExact(e, 2) });
                }
                if (pre_split2_opt) |p| {
                    if (p.w_lo.ctx != null and p.w_hi.ctx != null) {
                        w_lo = p.w_lo;
                        p.w_lo = .{ .ctx = null };
                        w_hi = p.w_hi;
                        p.w_hi = .{ .ctx = null };
                    }
                }
                if (w_lo.ctx == null) {
                    const e_half = @divExact(e, 2);
                    const unpack_s = if (async_unpack and !async_dn_mode) sharedGpuStream() else s;
                    const dep_arr: ?Array = if (dep_mode) qx.s else null;
                    if (comptime @hasDecl(tnx.hint4l.moe, "unpackHint4lMoeSliceToI8")) {
                        w_lo = try tnx.hint4l.moe.unpackHint4lMoeSliceToI8(w.gate_up_q, w.gate_up_m, dep_arr, 0, e_half, inter * 2, k, w.group_size, unpack_s);
                        w_hi = try tnx.hint4l.moe.unpackHint4lMoeSliceToI8(w.gate_up_q, w.gate_up_m, dep_arr, e_half, e - e_half, inter * 2, k, w.group_size, unpack_s);
                    } else {
                        const st3 = [_]c_int{ 1, 1, 1 };
                        const qsh = mlx.getShape(w.gate_up_q);
                        const msh = mlx.getShape(w.gate_up_m);

                        var gu_q_lo = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(gu_q_lo);
                        try mlx.check(mlx.mlx_slice(&gu_q_lo, w.gate_up_q, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ e_half, qsh[1], qsh[2] }, 3, &st3, 3, s));
                        var gu_q_hi = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(gu_q_hi);
                        try mlx.check(mlx.mlx_slice(&gu_q_hi, w.gate_up_q, &[_]c_int{ e_half, 0, 0 }, 3, &[_]c_int{ e, qsh[1], qsh[2] }, 3, &st3, 3, s));

                        var gu_m_lo = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(gu_m_lo);
                        try mlx.check(mlx.mlx_slice(&gu_m_lo, w.gate_up_m, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ e_half, msh[1], msh[2] }, 3, &st3, 3, s));
                        var gu_m_hi = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(gu_m_hi);
                        try mlx.check(mlx.mlx_slice(&gu_m_hi, w.gate_up_m, &[_]c_int{ e_half, 0, 0 }, 3, &[_]c_int{ e, msh[1], msh[2] }, 3, &st3, 3, s));

                        if (dep_mode) {
                            w_lo = try tnx.hint4l.moe.unpackHint4lMoeToI8WithDep(gu_q_lo, gu_m_lo, qx.s, e_half, inter * 2, k, w.group_size, unpack_s);
                            w_hi = try tnx.hint4l.moe.unpackHint4lMoeToI8WithDep(gu_q_hi, gu_m_hi, qx.s, e - e_half, inter * 2, k, w.group_size, unpack_s);
                        } else {
                            w_lo = try tnx.hint4l.moe.unpackHint4lMoeToI8(gu_q_lo, gu_m_lo, e_half, inter * 2, k, w.group_size, unpack_s);
                            w_hi = try tnx.hint4l.moe.unpackHint4lMoeToI8(gu_q_hi, gu_m_hi, e - e_half, inter * 2, k, w.group_size, unpack_s);
                        }
                    }
                    if (async_unpack and !dep_mode and !async_dn_mode) try asyncEvalArrs(&.{ w_lo, w_hi });
                }
            } else {
                gu_i8 = if (async_unpack and !async_dn_mode and pre_gu_i8_opt != null and pre_gu_i8_opt.?.*.ctx != null) blk_pre: {
                    const arr = pre_gu_i8_opt.?.*;
                    pre_gu_i8_opt.?.* = .{ .ctx = null };
                    break :blk_pre arr;
                } else blk_sync_gu: {
                    if (async_mode == 4) {
                        break :blk_sync_gu try tnx.hint4l.moe.unpackHint4lMoeToI8WithDep(w.gate_up_q, w.gate_up_m, qx.s, e, inter * 2, k, w.group_size, sharedGpuStream());
                    }
                    const unpack_s = if (async_mode == 1 or async_mode == 2) sharedGpuStream() else s;
                    const arr = try tnx.hint4l.moe.unpackHint4lMoeToI8(w.gate_up_q, w.gate_up_m, e, inter * 2, k, w.group_size, unpack_s);
                    if (async_mode == 1 or async_mode == 2) {
                        errdefer _ = mlx.mlx_array_free(arr);
                        try asyncEvalArrs(&.{arr});
                    }
                    break :blk_sync_gu arr;
                };
            }
        }

        var dn_i8: Array = .{ .ctx = null };
        defer cmm.freeArr(&dn_i8);
        if (!inline_s2) {
            if (pre_split2_opt) |p| {
                if (p.dn_i8.ctx != null) {
                    dn_i8 = p.dn_i8;
                    p.dn_i8 = .{ .ctx = null };
                }
            }
            if (dn_i8.ctx == null) {
                if (dep_mode or async_dn_mode) {
                    dn_i8 = try tnx.hint4l.moe.unpackHint4lMoeToI8WithDep(w.down_q, w.down_m, qx.s, e, k, inter, w.group_size, sharedGpuStream());
                } else if (async_unpack) {
                    dn_i8 = try tnx.hint4l.moe.unpackHint4lMoeToI8(w.down_q, w.down_m, e, k, inter, w.group_size, sharedGpuStream());
                    try asyncEvalArrs(&.{dn_i8});
                }
            }
        }

        var q_act = blk_s1: {
            if (comptime @hasDecl(tnx.hint8_moe_fused, "coopGemmStage1Hint4lInlineSwigluQuantB256")) {
                if (inline_s1 > 0) {
                    break :blk_s1 try tnx.hint8_moe_fused.coopGemmStage1Hint4lInlineSwigluQuantB256(qx.q, w.gate_up_q, w.gate_up_m, qx.s, w.gate_up_s, pr.tiles.tiles, pr.tiles.count, pr.rmap, total_pairs, pr.tiles.max_tiles, inter, k, true, inline_s1, s);
                }
            }
            if (use_split2) {
                break :blk_s1 try tnx.hint8_moe_fused.coopGemmStage1SwigluQuantB256SplitW(qx.q, w_lo, w_hi, qx.s, w.gate_up_s, @divExact(e, 2), pr.tiles.tiles, pr.tiles.count, pr.rmap, total_pairs, pr.tiles.max_tiles, inter, k, true, s);
            }
            break :blk_s1 try tnx.hint8_moe_fused.coopGemmStage1SwigluQuantB256(qx.q, gu_i8, qx.s, w.gate_up_s, pr.tiles.tiles, pr.tiles.count, pr.rmap, total_pairs, pr.tiles.max_tiles, inter, k, true, s);
        };
        defer q_act.deinit();
        if (async_mode == 1) {
            try asyncEvalArrs(&.{ q_act.q, q_act.s });
        }
        cmm.freeArr(&gu_i8);
        cmm.freeArr(&w_lo);
        cmm.freeArr(&w_hi);

        if (inline_s2) {
            if (det5_defer_opt) |d5| {
                d5.* = blk_d5: {
                    if (comptime @hasDecl(tnx.hint4l.moe, "coopGemmHint4lStage2Det5InlineQuadDeferredB256")) {
                        if (inline_s2_mode >= 2) {
                            const tile_quad: c_int = if (inline_s2_mode == 3) 4 else 2;
                            break :blk_d5 try tnx.hint4l.moe.coopGemmHint4lStage2Det5InlineQuadDeferredB256(q_act.q, w.down_q, w.down_m, q_act.s, w.down_s, pr.tiles.tiles, pr.tiles.count, pr.order, scores, total_pairs, pr.tiles.max_tiles, k, inter, m, topk, tile_quad, s);
                        }
                    }
                    if (comptime @hasDecl(tnx.hint4l.moe, "coopGemmHint4lStage2Det5InlineDeferredB256")) {
                        break :blk_d5 try tnx.hint4l.moe.coopGemmHint4lStage2Det5InlineDeferredB256(q_act.q, w.down_q, w.down_m, q_act.s, w.down_s, pr.tiles.tiles, pr.tiles.count, pr.order, scores, total_pairs, pr.tiles.max_tiles, k, inter, m, topk, s);
                    }
                    unreachable;
                };
                if (async_mode == 1) {
                    try asyncEvalArrs(&.{ d5.y_acc, d5.ht_key, d5.ht_val, d5.ovf_bloom, d5.ht_stat });
                }
                return .{ .ctx = null };
            }
            const use_sh_s2 = shared_fuse != null and moeS2FuseSharedEnabled() and @rem(k, 4) == 0;
            const sh_down: ?Array = if (use_sh_s2) shared_fuse.?.s_down else null;
            const sh_gate: ?Array = if (use_sh_s2) shared_fuse.?.gate else null;
            const s2_out: Array = blk_s2_in: {
                if (comptime @hasDecl(tnx.hint4l.moe, "coopGemmHint4lStage2Det5InlineQuadB256")) {
                    if (inline_s2_mode >= 2) {
                        const tile_quad: c_int = if (inline_s2_mode == 3) 4 else 2;
                        break :blk_s2_in try tnx.hint4l.moe.coopGemmHint4lStage2Det5InlineQuadB256(q_act.q, w.down_q, w.down_m, q_act.s, w.down_s, pr.tiles.tiles, pr.tiles.count, pr.order, scores, sh_down, sh_gate, total_pairs, pr.tiles.max_tiles, k, inter, m, topk, out_dt, tile_quad, s);
                    }
                }
                if (comptime @hasDecl(tnx.hint4l.moe, "coopGemmHint4lStage2Det5InlineB256")) {
                    break :blk_s2_in try tnx.hint4l.moe.coopGemmHint4lStage2Det5InlineB256(q_act.q, w.down_q, w.down_m, q_act.s, w.down_s, pr.tiles.tiles, pr.tiles.count, pr.order, scores, sh_down, sh_gate, total_pairs, pr.tiles.max_tiles, k, inter, m, topk, out_dt, s);
                }
                unreachable;
            };
            if (use_sh_s2) shared_fused_out.* = true;
            if (async_mode == 1) {
                errdefer _ = mlx.mlx_array_free(s2_out);
                try asyncEvalArrs(&.{s2_out});
            }
            return s2_out;
        }

        if (!async_unpack) {
            dn_i8 = try tnx.hint4l.moe.unpackHint4lMoeToI8(w.down_q, w.down_m, e, k, inter, w.group_size, s);
        }
        if (det5_defer_opt) |d5| {
            d5.* = try tnx.hint8_moe_fused.coopGemmStage2Det5DeferredB256Bm(q_act.q, dn_i8, q_act.s, w.down_s, pr.tiles.tiles, pr.tiles.count, pr.order, scores, total_pairs, pr.tiles.max_tiles, k, inter, m, topk, 64, s);
            if (async_mode == 1) {
                try asyncEvalArrs(&.{ d5.y_acc, d5.ht_key, d5.ht_val, d5.ovf_bloom, d5.ht_stat });
            }
            return .{ .ctx = null };
        }
        if (shared_fuse) |sf| {
            if (moeS2FuseSharedEnabled() and @rem(k, 4) == 0) {
                shared_fused_out.* = true;
                const s2_out = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(q_act.q, dn_i8, q_act.s, w.down_s, pr.tiles.tiles, pr.tiles.count, pr.order, scores, sf.s_down, sf.gate, total_pairs, pr.tiles.max_tiles, k, inter, m, topk, out_dt, 64, s);
                if (async_mode == 1) {
                    errdefer _ = mlx.mlx_array_free(s2_out);
                    try asyncEvalArrs(&.{s2_out});
                }
                return s2_out;
            }
        }
        const s2_out = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256(q_act.q, dn_i8, q_act.s, w.down_s, pr.tiles.tiles, pr.tiles.count, pr.order, scores, total_pairs, pr.tiles.max_tiles, k, inter, m, topk, out_dt, s);
        if (async_mode == 1) {
            errdefer _ = mlx.mlx_array_free(s2_out);
            try asyncEvalArrs(&.{s2_out});
        }
        return s2_out;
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
    return (try forwardAtLayer(c, mw, x, null, null, null, null, .none, null, null, s)).merged;
}

pub fn forwardWithRot(c: *const cfg_mod.Config, mw: *const MoeWeights, x: Array, x_rot_opt: ?Array, s: Stream) !Array {
    return (try forwardAtLayer(c, mw, x, x_rot_opt, null, null, null, .none, null, null, s)).merged;
}

pub fn forwardLayer(c: *const cfg_mod.Config, mw: *const MoeWeights, x: Array, layer_idx: u32, s: Stream) !Array {
    return (try forwardAtLayer(c, mw, x, null, null, null, layer_idx, .none, null, null, s)).merged;
}

pub fn forwardLayerWithRot(c: *const cfg_mod.Config, mw: *const MoeWeights, x: Array, x_rot_opt: ?Array, layer_idx: u32, s: Stream) !Array {
    return (try forwardAtLayer(c, mw, x, x_rot_opt, null, null, layer_idx, .none, null, null, s)).merged;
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
    return (try forwardAtLayer(c, mw, x, x_rot_opt, x_q_opt, x_s_opt, layer_idx, .none, null, null, s)).merged;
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
    return forwardAtLayer(c, mw, x, x_rot_opt, x_q_opt, x_s_opt, layer_idx, defer_mode, null, null, s);
}

pub fn forwardLayerWithPreQuantDeferredAsync(
    c: *const cfg_mod.Config,
    mw: *const MoeWeights,
    x: Array,
    x_rot_opt: ?Array,
    x_q_opt: ?Array,
    x_s_opt: ?Array,
    layer_idx: u32,
    defer_mode: MoeDeferMode,
    pre_gu_i8_opt: ?*Array,
    s: Stream,
) !MoeForwardOut {
    return forwardAtLayer(c, mw, x, x_rot_opt, x_q_opt, x_s_opt, layer_idx, defer_mode, pre_gu_i8_opt, null, s);
}

pub fn forwardLayerWithPreQuantDeferredAsyncSplit2(
    c: *const cfg_mod.Config,
    mw: *const MoeWeights,
    x: Array,
    x_rot_opt: ?Array,
    x_q_opt: ?Array,
    x_s_opt: ?Array,
    layer_idx: u32,
    defer_mode: MoeDeferMode,
    pre_gu_i8_opt: ?*Array,
    pre_split2_opt: ?*PreUnpackSplit2,
    s: Stream,
) !MoeForwardOut {
    return forwardAtLayer(c, mw, x, x_rot_opt, x_q_opt, x_s_opt, layer_idx, defer_mode, pre_gu_i8_opt, pre_split2_opt, s);
}

pub fn canSkipBf16Mixed(c: *const cfg_mod.Config, mw: *const MoeWeights, batch: c_int, seq_len: c_int, s: Stream) bool {
    if (batch != 1 or seq_len < 256 or !mlx.streamIsGpu(s) or !kit.mlx_device.naxAvailable() or hessian.isActive() or h8l.trunkQ4AllEnabled()) return false;
    if (c.hidden_size < 256 or @rem(c.hidden_size, 256) != 0) return false;
    if (!sharedS1FusedEnabled() or seq_len < effSharedS1MinM(false) or c.shared_expert_intermediate_size == 0 or @rem(c.shared_expert_intermediate_size, 256) != 0) return false;
    const sgu = mw.shared_gate_up orelse return false;
    if (sgu != .hint8 or mw.shared_down != .hint8) return false;
    const sgu_hw = sgu.hint8;
    const sdn_hw = mw.shared_down.hint8;
    if (sgu_hw.fmt.scale != .block or sgu_hw.fmt.h != 256 or sgu_hw.fmt.b != 256 or sgu_hw.fmt.wrow) return false;
    if (sdn_hw.fmt.scale != .block or sdn_hw.fmt.h != 256 or sdn_hw.fmt.b != 256) return false;
    if (sgu_hw.cols != c.hidden_size or sgu_hw.rows != 2 * c.shared_expert_intermediate_size or sdn_hw.cols != c.shared_expert_intermediate_size) return false;
    if (tnx.blockConfigFor(sdn_hw.fmt, seq_len, @intCast(sdn_hw.rows), @intCast(sdn_hw.cols)) == null) return false;
    if (!moeRouterI8Enabled() or mw.router_q.ctx == null or mw.router_s.ctx == null or mw.sg_rot_f32.ctx == null) return false;
    const topk: c_int = effectiveTopK(c);
    if (c.num_experts > 256 or topk < 1 or topk > 16 or c.num_experts < @as(usize, @intCast(topk))) return false;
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
    pre_gu_i8_opt: ?*Array,
    pre_split2_opt: ?*PreUnpackSplit2,
    s: Stream,
) !MoeForwardOut {
    const k: c_int = @intCast(c.hidden_size);
    const inter: c_int = @intCast(c.moe_intermediate_size);
    const e: c_int = @intCast(c.num_experts);
    const topk: c_int = effectiveTopK(c);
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

    const total_pairs = m * topk;

    // Big Swing #1B: 4-dispatch Self-Grouped+Shared HINT4L MoE for M=4..8 (MODE 34 + swigluRotHint8 + MODE 35).
    // Opt-in via MLX_SERVE_QWEN4_MOE_SELFGRP_M8=1 (default OFF).
    const h4l_selfgrp_m8_ok = moeSelfGrpM8Enabled() and
        mlx.streamIsGpu(s) and !hessian.isActive() and
        x.ctx != null and x_dt == .bfloat16 and out_dt == .bfloat16 and
        defer_mode == .none and
        m >= 4 and m <= 8 and total_pairs >= 1 and total_pairs <= 64 and
        mw.routed == .hint4l and
        mw.routed.hint4l.group_size == 16 and hint4lNLut(&mw.routed.hint4l) == 16 and
        !(h4lI8CacheDecodeEnabled() and mw.routed.hint4l.cache != null) and
        mw.router == .bf16 and mw.shared_expert_gate == .bf16 and
        mw.shared_gate_up != null and mw.shared_gate_up.? == .hint8 and mw.shared_down == .hint8 and
        mw.shared_gate_up.?.hint8.fmt.scale == .block and mw.shared_gate_up.?.hint8.fmt.h == 256 and mw.shared_gate_up.?.hint8.fmt.b == 256 and !mw.shared_gate_up.?.hint8.fmt.wrow and
        mw.shared_down.hint8.fmt.scale == .block and mw.shared_down.hint8.fmt.h == 256 and mw.shared_down.hint8.fmt.b == 256 and !mw.shared_down.hint8.fmt.wrow and
        c.shared_expert_intermediate_size == c.moe_intermediate_size and
        k >= 256 and k <= 4096 and @rem(k, 256) == 0 and
        inter >= 256 and @rem(inter, 256) == 0 and
        e >= 16 and e <= 256 and @rem(e, 16) == 0 and topk >= 1 and topk <= 32 and topk <= e;

    if (h4l_selfgrp_m8_ok) blk_sg_m8: {
        const h4 = &mw.routed.hint4l;
        const sgu = &mw.shared_gate_up.?.hint8;
        const sdn = &mw.shared_down.hint8;
        if (sgu.q.ctx == null or sgu.s.ctx == null or sdn.q.ctx == null or sdn.s.ctx == null) break :blk_sg_m8;
        if (mlx.mlx_array_dtype(sgu.q) != .int8 or mlx.mlx_array_dtype(sgu.s) != .float32 or
            mlx.mlx_array_dtype(sdn.q) != .int8 or mlx.mlx_array_dtype(sdn.s) != .float32) break :blk_sg_m8;
        const nb_k_sg = @divExact(k, 256);
        const nb_i_sg = @divExact(inter, 256);
        const sgu_q_sh = mlx.getShape(sgu.q);
        const sgu_s_sh = mlx.getShape(sgu.s);
        const sdn_q_sh = mlx.getShape(sdn.q);
        const sdn_s_sh = mlx.getShape(sdn.s);
        const shared_shapes_ok =
            sgu_q_sh.len == 2 and sgu_q_sh[0] == inter * 2 and sgu_q_sh[1] == k and
            sgu_s_sh.len == 2 and sgu_s_sh[0] == nb_k_sg and sgu_s_sh[1] == inter * 2 and
            sdn_q_sh.len == 2 and sdn_q_sh[0] == k and sdn_q_sh[1] == inter and
            sdn_s_sh.len == 2 and sdn_s_sh[0] == nb_i_sg and sdn_s_sh[1] == k;
        if (!shared_shapes_ok) break :blk_sg_m8;

        const xrot_dt: mlx.mlx_dtype = if (h8l.xrotF32Enabled()) .float32 else .bfloat16;
        _ = g_moe_gemv_calls.fetchAdd(1, .monotonic);
        if (!g_moe_selfgrp_m8_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged Big Swing #1B 4-dispatch self-grouped+shared HINT4L MoE (M={d})\n", .{m});
        }

        var rrg = try tnx.hint8_moe_fused.moeRotRouterTopKGate(x_2d, mw.router.bf16, mw.shared_expert_gate.bf16, topk, xrot_dt, out_dt, s);
        defer rrg.deinit();

        const y1_all = try tnx.hint4l.moe.moeSelfGrpS1WithShared(
            rrg.x_rot,
            h4.decodeGuQ(),
            h4.decodeGuM(),
            h4.decodeGuS(),
            rrg.inds,
            sgu.q,
            sgu.s,
            m,
            inter * 2,
            k,
            topk,
            out_dt,
            s,
        );
        defer _ = mlx.mlx_array_free(y1_all);

        const act_rot_all = try tnx.hint8_moe_fused.swigluRotHint8(y1_all, xrot_dt, s);
        defer _ = mlx.mlx_array_free(act_rot_all);

        const tot_2d = try tnx.hint4l.moe.moeSelfGrpS2WsumInlineShared(
            act_rot_all,
            h4.decodeDnQ(),
            h4.decodeDnM(),
            h4.decodeDnS(),
            rrg.inds,
            rrg.scores,
            sdn.q,
            sdn.s,
            rrg.s_gate,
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

    const h4l_megafuse_ok = mlx.streamIsGpu(s) and !hessian.isActive() and
        x.ctx != null and
        m >= 1 and m <= tnx.hint8_gemv.max_m and (!groupedMoeEnabled() or m < groupedMinM()) and
        !w8a8MoeDecodeEnabled() and !moeM2FusEnabled() and
        x_rot_opt == null and x_dt == .bfloat16 and
        mw.routed == .hint4l and !(cmm.inMultiStreamGroup() and moeH4lRegDirectEnabled() and m >= 16 and mw.routed.hint4l.group_size == 16 and hint4lNLut(&mw.routed.hint4l) == 16) and !(h4lI8CacheDecodeEnabled() and mw.routed.hint4l.cache != null) and mw.router == .bf16 and mw.shared_expert_gate == .bf16 and
        mw.shared_gate_up != null and mw.shared_gate_up.? == .hint8 and mw.shared_down == .hint8 and
        mw.shared_gate_up.?.hint8.fmt.scale == .block and mw.shared_down.hint8.fmt.scale == .block and
        c.shared_expert_intermediate_size == c.moe_intermediate_size and
        @rem(k, 256) == 0 and k <= 4096 and @rem(inter, 256) == 0 and @rem(e, 16) == 0;

    // 3-dispatch decode MoE mega-fusion (MLX_SERVE_QWEN4_MOE_MEGAFUSE3=1, HINT4 routed + HINT8 shared + BF16 router/gate):
    //   1. moeRotRouterTopKGate                      (rotates X + router GEMV + shared_expert_gate dot + softmax + topk)
    //   2. moeGemvHint4lB256WithShared               (routed Stage-1 + shared gate_up -> [M*topk + M, 2*inter])
    //   3. moeGemvHint4lStage2SwigluRotInlineShared  (SwiGLU + FWHT256 + routed Stage-2 wsum + shared down * sigmoid(gate))
    if (moeMegafuse3Enabled() and h4l_megafuse_ok and inter == 512 and topk == 8 and e <= 256) {
        const h4 = &mw.routed.hint4l;
        const sgu = &mw.shared_gate_up.?.hint8;
        const sdn = &mw.shared_down.hint8;
        const xrot_dt: mlx.mlx_dtype = if (h8l.xrotF32Enabled()) .float32 else .bfloat16;
        const gu_q_dec = h4.decodeGuQ();
        const gu_m_dec = h4.decodeGuM();
        const gu_s_dec = h4.decodeGuS();
        const dn_q_dec = h4.decodeDnQ();
        const dn_m_dec = h4.decodeDnM();
        const dn_s_dec = h4.decodeDnS();

        _ = g_moe_gemv_calls.fetchAdd(1, .monotonic);
        if (!g_moe_megafuse3_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged 3-dispatch MoE mega-fusion (M={d}, E={d}, topk={d}, I={d})\n", .{ m, e, topk, inter });
        }

        var rrg = try tnx.hint8_moe_fused.moeRotRouterTopKGate(x_2d, mw.router.bf16, mw.shared_expert_gate.bf16, topk, xrot_dt, out_dt, s);
        defer rrg.deinit();

        const y1_gu = try tnx.hint4l.moe.moeGemvHint4lB256WithShared(rrg.x_rot, gu_q_dec, gu_m_dec, gu_s_dec, rrg.inds, sgu.q, sgu.s, m, inter * 2, k, topk, h4.group_size, out_dt, s);
        defer _ = mlx.mlx_array_free(y1_gu);

        const tot_2d = try tnx.hint4l.moe.moeGemvHint4lStage2SwigluRotInlineShared(y1_gu, dn_q_dec, dn_m_dec, dn_s_dec, rrg.inds, rrg.scores, sdn.q, sdn.s, rrg.s_gate, m, k, inter, topk, h4.group_size, out_dt, s);
        defer _ = mlx.mlx_array_free(tot_2d);

        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_reshape(&out, tot_2d, &[_]c_int{ b, seq, k }, 3, s));
        return .{ .merged = out };
    }

    // 4/5-dispatch decode MoE mega-fusion (M=1..16 unless groupedMoeEnabled and M >= groupedMinM, HINT4 routed + HINT8 shared + BF16 router/gate):
    //   mode=2 (4-dispatch):
    //     1. moeRotRouterTopKGate (rotates X + router GEMV + shared_expert_gate dot + softmax + topk + renorm)
    //     2. moeGemvHint4lB256WithShared (routed Stage-1 + shared gate_up -> [M*topk + M, 2*inter])
    //     3. swigluRotHint8 (routed + shared SwiGLU + FWHT256 -> [M*topk + M, inter])
    //     4. moeGemvHint4lStage2WeightedSumInlineShared (routed Stage-2 wsum + shared down * sigmoid(gate))
    //   mode=1 (5-dispatch, default):
    //     1. moeRotRouterGate -> 2. routeTopK -> 3. moeGemvHint4lB256WithShared -> 4. swigluRotHint8 -> 5. moeGemvHint4lStage2WeightedSumInlineShared
    const mf_mode = moeMegafuseMode();
    if (mf_mode != 0 and h4l_megafuse_ok)
    {
        const h4 = &mw.routed.hint4l;
        const sgu = &mw.shared_gate_up.?.hint8;
        const sdn = &mw.shared_down.hint8;
        const xrot_dt: mlx.mlx_dtype = if (h8l.xrotF32Enabled()) .float32 else .bfloat16;

        _ = g_moe_gemv_calls.fetchAdd(1, .monotonic);
        if (mf_mode == 2 and topk == 8 and e <= 256) {
            if (!g_moe_megafuse2_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged 4-dispatch MoE mega-fusion (M={d}, E={d}, topk={d}, I={d})\n", .{ m, e, topk, inter });
            }

            var rrg = try tnx.hint8_moe_fused.moeRotRouterTopKGate(x_2d, mw.router.bf16, mw.shared_expert_gate.bf16, topk, xrot_dt, out_dt, s);
            defer rrg.deinit();

            const y1_all = try tnx.hint4l.moe.moeGemvHint4lB256WithShared(rrg.x_rot, h4.decodeGuQ(), h4.decodeGuM(), h4.decodeGuS(), rrg.inds, sgu.q, sgu.s, m, inter * 2, k, topk, h4.group_size, out_dt, s);
            defer _ = mlx.mlx_array_free(y1_all);

            const act_rot_all = try tnx.hint8_moe_fused.swigluRotHint8(y1_all, xrot_dt, s);
            defer _ = mlx.mlx_array_free(act_rot_all);

            const tot_2d = try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSumInlineShared(act_rot_all, h4.decodeDnQ(), h4.decodeDnM(), h4.decodeDnS(), rrg.inds, rrg.scores, sdn.q, sdn.s, rrg.s_gate, m, k, inter, topk, h4.group_size, out_dt, s);
            defer _ = mlx.mlx_array_free(tot_2d);

            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_reshape(&out, tot_2d, &[_]c_int{ b, seq, k }, 3, s));
            return .{ .merged = out };
        }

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

        const y1_all = try tnx.hint4l.moe.moeGemvHint4lB256WithShared(rrg.x_rot, h4.decodeGuQ(), h4.decodeGuM(), h4.decodeGuS(), inds_u32, sgu.q, sgu.s, m, inter * 2, k, topk, h4.group_size, out_dt, s);
        defer _ = mlx.mlx_array_free(y1_all);

        const act_rot_all = try tnx.hint8_moe_fused.swigluRotHint8(y1_all, xrot_dt, s);
        defer _ = mlx.mlx_array_free(act_rot_all);

        const tot_2d = try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSumInlineShared(act_rot_all, h4.decodeDnQ(), h4.decodeDnM(), h4.decodeDnS(), inds_u32, routed.scores, sdn.q, sdn.s, rrg.sg_logit, m, k, inter, topk, h4.group_size, out_dt, s);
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

        const gu_q_dec = hw.decodeGuQ();
        const gu_s_dec = hw.decodeGuS();
        const dn_q_dec = hw.decodeDnQ();
        const dn_s_dec = hw.decodeDnS();
        const act_rot_all = if (h8_mega5_v2) blk_s1_5v2: {
            const y1_all = try tnx.hint8_moe_fused.moeGemvStage1WithSharedM(
                x_rot,
                gu_q_dec,
                gu_s_dec,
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
                gu_q_dec,
                gu_s_dec,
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
            gu_q_dec,
            gu_s_dec,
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
            dn_q_dec,
            dn_s_dec,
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
    const xrot_dt_moe: mlx.mlx_dtype = if (h8l.xrotF32Enabled()) .float32 else .bfloat16;
    const routed_uses_rot = switch (mw.routed) {
        .hint4l => true,
        .hint8 => moeS1ReuseRotEnabled() or h8l.xrotF32Enabled() or (groupedMoeMode() != 0 and m * topk <= 256),
        else => false,
    };
    const in_ms_grp = cmm.inMultiStreamGroup();
    const dec_max_m: c_int = if (mw.routed == .hint4l) effH4lDecodeMaxM() else moeDecodeMaxM();
    var inds_use: Array = .{ .ctx = null };
    defer cmm.freeArr(&inds_use);
    var scores_use: Array = .{ .ctx = null };
    defer cmm.freeArr(&scores_use);
    var sg_raw: Array = .{ .ctx = null };
    defer cmm.freeArr(&sg_raw);

    // Wave 22B Step 2A (MLX_SERVE_QWEN4_MOE_GRP_FUSED_RT=1, default OFF):
    // On B=1 MOE_GROUPED=1 small-M (M <= 16), fuse rotateHint8 + router + topk + shared_gate into 1 launch
    // and seed x_cache so both shared_gate_up and routed Stage-1 reuse rrg.x_rot.
    const use_grp_fused_rt = moeGrpFusedRtEnabled() and
        !in_ms_grp and b == 1 and
        mlx.streamIsGpu(s) and !hessian.isActive() and
        x_2d.ctx != null and
        m >= 1 and m <= tnx.hint8_gemv.max_m and
        groupedMoeEnabled() and m >= groupedMinM() and
        x_dt == .bfloat16 and
        mw.router == .bf16 and mw.shared_expert_gate == .bf16 and
        k >= 256 and k <= 4096 and @rem(k, 256) == 0 and
        e >= 16 and e <= 256 and @rem(e, 16) == 0 and
        topk >= 1 and topk <= 32 and topk <= e and
        (mw.routed == .hint4l or mw.routed == .hint8);
    if (use_grp_fused_rt) {
        if (!g_moe_grp_fused_rt_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged Wave 22B Step 2A fused moeRotRouterTopKGate on B=1 grouped MoE (M={d}, E={d}, topk={d}, pre_rot={any})\n", .{ m, e, topk, x_rot_opt != null });
        }
        if (x_rot_opt == null) {
            var rrg_grp = try tnx.hint8_moe_fused.moeRotRouterTopKGate(x_2d, mw.router.bf16, mw.shared_expert_gate.bf16, topk, xrot_dt_moe, out_dt, s);
            defer rrg_grp.deinit();
            try x_cache.seedRot(x_key, m, k, rrg_grp.x_rot);
            inds_use = rrg_grp.inds;
            rrg_grp.inds = .{ .ctx = null };
            scores_use = rrg_grp.scores;
            rrg_grp.scores = .{ .ctx = null };
            sg_raw = rrg_grp.s_gate;
            rrg_grp.s_gate = .{ .ctx = null };
        } else {
            const rt_grp = try tnx.hint8_moe_fused.moeRouterTopKGate(x_2d, mw.router.bf16, mw.shared_expert_gate.bf16, topk, out_dt, s);
            inds_use = rt_grp.inds_u32;
            scores_use = rt_grp.scores;
            sg_raw = rt_grp.sg_logit;
        }
    }

    // Wave 22B Step 2B (MLX_SERVE_QWEN4_MOE_GRP_FUSED_SH=1, default OFF):
    // Parallel Grouped+Shared HINT4L S1 & S2 (grid.z = max_u + ceil(M/8)), strictly orthogonal to GRP_FUSED_RT.
    const grp_fused_sh_ok = blk_sh_ok: {
        if (!moeGrpFusedShEnabled() or in_ms_grp or b != 1 or
            !mlx.streamIsGpu(s) or hessian.isActive() or
            x.ctx == null or x_2d.ctx == null or
            x_dt != .bfloat16 or out_dt != .bfloat16 or
            defer_mode != .none or
            m < 2 or m > tnx.hint8_gemv.max_m or
            total_pairs < 1 or total_pairs > 128 or
            !groupedMoeEnabled() or m < groupedMinM() or
            moeGroupS2FuseMode() != 0 or
            mw.routed != .hint4l or
            mw.routed.hint4l.group_size != 16 or hint4lNLut(&mw.routed.hint4l) != 16 or
            (h4lI8CacheDecodeEnabled() and mw.routed.hint4l.cache != null) or
            mw.shared_gate_up == null or mw.shared_gate_up.? != .hint8 or mw.shared_down != .hint8 or
            c.shared_expert_intermediate_size != c.moe_intermediate_size or
            k < 256 or k > 4096 or @rem(k, 256) != 0 or
            inter < 256 or @rem(inter, 256) != 0 or
            e < 1 or e > 256 or topk < 1 or topk > 32 or topk > e)
        {
            break :blk_sh_ok false;
        }
        const sgu_chk = &mw.shared_gate_up.?.hint8;
        const sdn_chk = &mw.shared_down.hint8;
        if (sgu_chk.fmt.scale != .block or sgu_chk.fmt.h != 256 or sgu_chk.fmt.b != 256 or sgu_chk.fmt.wrow or
            sdn_chk.fmt.scale != .block or sdn_chk.fmt.h != 256 or sdn_chk.fmt.b != 256 or sdn_chk.fmt.wrow or
            (sgu_chk.decode_q4 != null and h8l.decodeQ4Eligible(m, @intCast(sgu_chk.rows), @intCast(sgu_chk.cols))) or
            (sdn_chk.decode_q4 != null and h8l.decodeQ4Eligible(m, @intCast(sdn_chk.rows), @intCast(sdn_chk.cols))))
        {
            break :blk_sh_ok false;
        }
        if (sgu_chk.q.ctx == null or sgu_chk.s.ctx == null or sdn_chk.q.ctx == null or sdn_chk.s.ctx == null) {
            break :blk_sh_ok false;
        }
        if (mlx.mlx_array_dtype(sgu_chk.q) != .int8 or mlx.mlx_array_dtype(sgu_chk.s) != .float32 or
            mlx.mlx_array_dtype(sdn_chk.q) != .int8 or mlx.mlx_array_dtype(sdn_chk.s) != .float32)
        {
            break :blk_sh_ok false;
        }
        const nb_k_sh = @divExact(k, 256);
        const nb_i_sh = @divExact(inter, 256);
        const sgu_q_sh = mlx.getShape(sgu_chk.q);
        const sgu_s_sh = mlx.getShape(sgu_chk.s);
        const sdn_q_sh = mlx.getShape(sdn_chk.q);
        const sdn_s_sh = mlx.getShape(sdn_chk.s);
        break :blk_sh_ok sgu_q_sh.len == 2 and sgu_q_sh[0] == inter * 2 and sgu_q_sh[1] == k and
            sgu_s_sh.len == 2 and sgu_s_sh[0] == nb_k_sh and sgu_s_sh[1] == inter * 2 and
            sdn_q_sh.len == 2 and sdn_q_sh[0] == k and sdn_q_sh[1] == inter and
            sdn_s_sh.len == 2 and sdn_s_sh[0] == nb_i_sh and sdn_s_sh[1] == k;
    };

    const use_h4l_regdirect = in_ms_grp and moeH4lRegDirectEnabled() and
        mlx.streamIsGpu(s) and kit.mlx_device.naxAvailable() and !hessian.isActive() and
        m >= 16 and m <= 512 and total_pairs >= 1 and total_pairs <= 8192 and
        e >= 1 and e <= 256 and topk >= 1 and
        @rem(k, 256) == 0 and inter >= 256 and @rem(inter, 256) == 0 and
        defer_mode == .none and out_dt == .bfloat16 and
        mw.routed == .hint4l and mw.routed.hint4l.group_size == 16 and hint4lNLut(&mw.routed.hint4l) == 16 and
        !(mw.routed.hint4l.cache != null and h4lI8CacheDecodeEnabled());
    const use_h4l_2pass = !use_h4l_regdirect and in_ms_grp and moeH4l2PassEnabled() and
        mlx.streamIsGpu(s) and kit.mlx_device.naxAvailable() and !hessian.isActive() and
        m >= 64 and m <= 512 and total_pairs >= 1 and total_pairs <= 8192 and
        e >= 1 and e <= 256 and topk >= 1 and
        @rem(k, 256) == 0 and @rem(inter, 256) == 0 and
        defer_mode == .none and out_dt == .bfloat16 and
        mw.routed == .hint4l and mw.routed.hint4l.group_size == 16 and hint4lNLut(&mw.routed.hint4l) == 16 and
        !(mw.routed.hint4l.cache != null and h4lI8CacheDecodeEnabled());
    const want_quant_with_rot = in_ms_grp and moeQuantWithRotEnabled() and
        !use_h4l_regdirect and !use_h4l_2pass and
        x_2d.ctx != null and
        m > tnx.hint8_gemv.max_m and
        m <= dec_max_m and
        @rem(k, 256) == 0 and
        routed_uses_rot;
    var final_q: Array = .{ .ctx = null };
    defer cmm.freeArr(&final_q);
    var final_s: Array = .{ .ctx = null };
    defer cmm.freeArr(&final_s);
    var final_cfg: ?tnx.Config = null;
    var s_down = if (grp_fused_sh_ok)
        Array{ .ctx = null }
    else if (!h8l.trunkQ4AllEnabled() and m > tnx.hint8_gemv.max_m and mw.shared_gate_up != null and mw.shared_down == .hint8 and
        mw.shared_down.hint8.fmt.scale == .block and @rem(mw.shared_down.hint8.cols, 256) == 0 and
        @rem(c.shared_expert_intermediate_size, 256) == 0)
    blk_sf: {
        const dn_hw = &mw.shared_down.hint8;
        const s_inter: u32 = c.shared_expert_intermediate_size;
        const sh_s: Stream = if (moeSharedStreamEnabled() and m > tnx.hint8_gemv.max_m and mlx.streamIsGpu(s)) sharedGpuStream() else s;
        const eff_shared_s1_min_m: c_int = effSharedS1MinM(in_ms_grp);
        var q_sact = if (sharedS1FusedEnabled() and m >= eff_shared_s1_min_m and mlx.streamIsGpu(s) and kit.mlx_device.naxAvailable() and !hessian.isActive() and
            mw.shared_gate_up.? == .hint8 and
            mw.shared_gate_up.?.hint8.fmt.scale == .block and mw.shared_gate_up.?.hint8.fmt.h == 256 and mw.shared_gate_up.?.hint8.fmt.b == 256 and
            dn_hw.fmt.h == 256 and dn_hw.fmt.b == 256 and
            mw.shared_gate_up.?.hint8.cols == @as(u32, @intCast(k)) and
            mw.shared_gate_up.?.hint8.rows == 2 * s_inter and dn_hw.cols == s_inter)
        blk_fused_s1: {
            const sgu_hw = &mw.shared_gate_up.?.hint8;
            const qx = if (want_quant_with_rot) blk_qwr: {
                if (!g_moe_quant_with_rot_logged.swap(true, .monotonic)) {
                    log.info("[qwen4_hint8] engaged fused quantizeI8WithRot for MoE small-M (M={d}, K={d})\n", .{ m, k });
                }
                break :blk_qwr try x_cache.getQuantWithRot(x_key, x_2d, sgu_hw.fmt, xrot_dt_moe, s);
            } else try x_cache.getQuant(x_key, x_2d, sgu_hw.fmt, s);
            break :blk_fused_s1 try tnx.hint8_moe_fused.gemmI8BlockSwigluQuant(qx.q, sgu_hw.q, qx.s, sgu_hw.s, sh_s);
        } else blk_unfused_s1: {
            if (x_2d.ctx == null) return error.MissingPreQuantizedInput;
            if (want_quant_with_rot and mw.shared_gate_up.? == .hint8 and
                mw.shared_gate_up.?.hint8.fmt.scale == .block and
                mw.shared_gate_up.?.hint8.fmt.h == 256 and
                mw.shared_gate_up.?.hint8.fmt.b == 256)
            {
                if (!g_moe_quant_with_rot_logged.swap(true, .monotonic)) {
                    log.info("[qwen4_hint8] engaged fused quantizeI8WithRot for MoE small-M (M={d}, K={d})\n", .{ m, k });
                }
                _ = try x_cache.getQuantWithRot(x_key, x_2d, mw.shared_gate_up.?.hint8.fmt, xrot_dt_moe, s);
            }
            if (sharedSplitKSwigluEnabled() and
                mlx.streamIsGpu(s) and kit.mlx_device.naxAvailable() and !hessian.isActive() and
                m > 32 and out_dt == .bfloat16 and
                mw.shared_gate_up.? == .hint8 and
                mw.shared_gate_up.?.hint8.fmt.scale == .block and
                mw.shared_gate_up.?.hint8.cols == @as(u32, @intCast(k)) and
                mw.shared_gate_up.?.hint8.rows == 2 * s_inter and
                dn_hw.fmt.h == 256 and dn_hw.fmt.b == 256 and !dn_hw.fmt.wrow and
                dn_hw.cols == s_inter)
            {
                const sgu_hw = &mw.shared_gate_up.?.hint8;
                const sgu_cfg_opt = h8l.blockConfigForHint8(sgu_hw.fmt, m, @intCast(sgu_hw.rows), @intCast(sgu_hw.cols));
                if (sgu_cfg_opt) |sgu_cfg| {
                    if (sgu_cfg.split > 1 and sgu_cfg.split <= 16) {
                        const qx = try x_cache.getQuant(x_key, x_2d, sgu_hw.fmt, s);
                        if (tnx.refusalBlock(sgu_cfg, qx.q, sgu_hw.q, qx.s, sgu_hw.s, out_dt) == null) {
                            if (!g_shared_splitk_swiglu_logged.swap(true, .monotonic)) {
                                log.info("[qwen4_hint8] engaged D3 exact-BF16 split-K shared SwiGLU+Quant (M={d}, N={d}, K={d}, split={d})\n", .{
                                    m, @as(c_int, @intCast(sgu_hw.rows)), k, sgu_cfg.split,
                                });
                            }
                            var sp = try tnx.gemmI8BlockSplitPartials(qx.q, sgu_hw.q, qx.s, sgu_hw.s, sgu_cfg, out_dt, sh_s);
                            defer sp.deinit();
                            const ws_opt: ?Array = if (sgu_cfg.wrow) sgu_hw.s else null;
                            break :blk_unfused_s1 try tnx.hint8_moe_fused.swigluQuantHint8FromSplitKExactBf16(sp.partials, ws_opt, sp.split, dn_hw.fmt, sh_s);
                        }
                    }
                }
            }
            const s_gu = try h8l.matmul(x_2d, &mw.shared_gate_up.?, &x_cache, s);
            defer _ = mlx.mlx_array_free(s_gu);
            break :blk_unfused_s1 try tnx.hint8_moe_fused.swigluQuantHint8(s_gu, dn_hw.fmt, sh_s);
        };
        defer q_sact.deinit();
        const blk_cfg = h8l.blockConfigForHint8(dn_hw.fmt, m, @intCast(dn_hw.rows), @intCast(dn_hw.cols)) orelse return error.Hint8BlockConfigMissing;
        // Retain the inputs to the lazy down projection. Its standalone output
        // stays available for fallback but is never evaluated on the fused path.
        if (m >= 16384 and m <= 32768 and mw.routed == .hint4l and defer_mode == .none and
            k == 2048 and inter == 512 and dn_hw.cols == 512 and dn_hw.rows == 2048 and
            blk_cfg.mode == 2 and !blk_cfg.wrow and blk_cfg.split == 1 and blk_cfg.fb == 256 and
            !moeSharedStreamEnabled() and moeS2FuseSharedEnabled() and !hessian.isActive() and
            (if (std.c.getenv("MLX_SERVE_QWEN4_FINAL_DN")) |v| v[0] == '1' else false))
        {
            final_q = mlx.mlx_array_new();
            final_s = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&final_q, q_sact.q));
            try mlx.check(mlx.mlx_array_set(&final_s, q_sact.s));
            final_cfg = blk_cfg;
        }
        break :blk_sf try tnx.gemmI8Block(q_sact.q, dn_hw.q, q_sact.s, dn_hw.s, blk_cfg, out_dt, sh_s);
    } else if (x_2d.ctx != null and m <= tnx.hint8_gemv.max_m and mw.shared_gate_up != null and mw.shared_down == .hint8 and
        mw.shared_down.hint8.fmt.scale == .block and @rem(mw.shared_down.hint8.cols, 256) == 0 and
        @rem(c.shared_expert_intermediate_size, 256) == 0)
    blk_sd: {
        // Breadth-first Branch A (shared expert) / Branch B (router + topk) interleaving at M >= 4
        // so both ActiveStream and NativeGraph overlap independent waves cleanly with 0-ULP identical math:
        //   Wave 1: shared gate_up || router GEMM (or fused moeRouterTopKGate)
        //   Wave 2: shared swiglu_rot (or swfus down) || router splitk pass 2 / routeTopK
        //   Wave 3: shared down || routeTopK / routed MoE launch
        const interleave_ab = (m >= 4 and inds_use.ctx == null);
        const can_fused_rt_sd = interleave_ab and moeFusedRouterEnabled() and mlx.streamIsGpu(s) and
            x_dt == .bfloat16 and mw.router == .bf16 and mw.shared_expert_gate == .bf16 and
            topk >= 1 and topk <= 32 and e >= topk and e <= 2048 and
            (mw.routed == .hint8 or mw.routed == .hint4l);

        const s_gu = try h8l.matmul(x_2d, &mw.shared_gate_up.?, &x_cache, s);
        defer _ = mlx.mlx_array_free(s_gu);

        var r_logits_sd: Array = .{ .ctx = null };
        defer cmm.freeArr(&r_logits_sd);
        if (interleave_ab) {
            if (can_fused_rt_sd) {
                if (!g_moe_fused_router_logged.swap(true, .monotonic)) {
                    log.info("[qwen4_hint8] engaged fused moeRouterTopKGate (M={d}, E={d}, topk={d}, K={d})\n", .{ m, e, topk, k });
                }
                const rt_fus = try tnx.hint8_moe_fused.moeRouterTopKGate(x_2d, mw.router.bf16, mw.shared_expert_gate.bf16, topk, out_dt, s);
                inds_use = rt_fus.inds_u32;
                scores_use = rt_fus.scores;
                sg_raw = rt_fus.sg_logit;
            } else {
                r_logits_sd = try h8l.matmul(x_2d, &mw.router, &x_cache, s);
            }
        }

        const dn_hw = &mw.shared_down.hint8;
        if (sharedSwfusEnabled() and m >= 1 and m <= 4 and dn_hw.cols == 512 and c.shared_expert_intermediate_size == 512) {
            const sd_swfus = try tnx.hint8_decode.gemvHint8SwigluRotInput(s_gu, dn_hw.q, dn_hw.s, out_dt, s);
            errdefer _ = mlx.mlx_array_free(sd_swfus);
            if (r_logits_sd.ctx != null) {
                const rgate_sd: ?router_kernel.RouterGate = switch (mw.shared_expert_gate) {
                    .bf16 => |w_seg| .{ .x = x_2d, .w = w_seg },
                    .hint8, .q4 => null,
                };
                const routed_sd = try routeTopK(r_logits_sd, topk, out_dt, rgate_sd, s);
                inds_use = routed_sd.inds;
                scores_use = routed_sd.scores;
                if (routed_sd.gate_logit.ctx != null) {
                    sg_raw = routed_sd.gate_logit;
                } else {
                    sg_raw = try h8l.matmul(x_2d, &mw.shared_expert_gate, &x_cache, s);
                }
            }
            break :blk_sd sd_swfus;
        }

        const use_dn_q4 = (dn_hw.decode_q4 != null and h8l.decodeQ4Eligible(m, @intCast(dn_hw.rows), @intCast(dn_hw.cols)));
        const xrot_dt: mlx.mlx_dtype = if (use_dn_q4) .bfloat16 else if (h8l.xrotF32Enabled()) .float32 else .bfloat16;
        const s_act_rot = try tnx.hint8_moe_fused.swigluRotHint8(s_gu, xrot_dt, s);
        defer _ = mlx.mlx_array_free(s_act_rot);

        if (r_logits_sd.ctx != null) {
            const rgate_sd: ?router_kernel.RouterGate = switch (mw.shared_expert_gate) {
                .bf16 => |w_seg| .{ .x = x_2d, .w = w_seg },
                .hint8, .q4 => null,
            };
            const routed_sd = try routeTopK(r_logits_sd, topk, out_dt, rgate_sd, s);
            inds_use = routed_sd.inds;
            scores_use = routed_sd.scores;
            if (routed_sd.gate_logit.ctx != null) {
                sg_raw = routed_sd.gate_logit;
            } else {
                sg_raw = try h8l.matmul(x_2d, &mw.shared_expert_gate, &x_cache, s);
            }
        }

        if (use_dn_q4) {
            break :blk_sd try h8l.matmulWithPreRotated2d(s_act_rot, &mw.shared_down, 1, m, out_dt, s);
        }
        const nsg: c_int = if (dn_hw.rows <= 512) 2 else 4;
        break :blk_sd try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(s_act_rot, dn_hw.q, dn_hw.s, out_dt, nsg, s);
    } else blk_su: {
        if (x_2d.ctx == null) return error.MissingPreQuantizedInput;
        const interleave_su = (m >= 4 and m <= tnx.hint8_gemv.max_m and inds_use.ctx == null);
        const can_fused_rt_su = interleave_su and moeFusedRouterEnabled() and mlx.streamIsGpu(s) and
            x_dt == .bfloat16 and mw.router == .bf16 and mw.shared_expert_gate == .bf16 and
            topk >= 1 and topk <= 32 and e >= topk and e <= 2048 and
            (mw.routed == .hint8 or mw.routed == .hint4l);

        var r_logits_su: Array = .{ .ctx = null };
        defer cmm.freeArr(&r_logits_su);
        const s_act = if (mw.shared_gate_up) |*sgu| blk_sgu: {
            const s_gu = try h8l.matmul(x_2d, sgu, &x_cache, s);
            defer _ = mlx.mlx_array_free(s_gu);
            if (interleave_su) {
                if (can_fused_rt_su) {
                    if (!g_moe_fused_router_logged.swap(true, .monotonic)) {
                        log.info("[qwen4_hint8] engaged fused moeRouterTopKGate (M={d}, E={d}, topk={d}, K={d})\n", .{ m, e, topk, k });
                    }
                    const rt_fus_su = try tnx.hint8_moe_fused.moeRouterTopKGate(x_2d, mw.router.bf16, mw.shared_expert_gate.bf16, topk, out_dt, s);
                    inds_use = rt_fus_su.inds_u32;
                    scores_use = rt_fus_su.scores;
                    sg_raw = rt_fus_su.sg_logit;
                } else {
                    r_logits_su = try h8l.matmul(x_2d, &mw.router, &x_cache, s);
                }
            }
            const s_inter: c_int = @intCast(c.shared_expert_intermediate_size);
            break :blk_sgu try splitAndSwiglu2D(s_gu, m, s_inter, s);
        } else blk_sep: {
            const s_gate = try h8l.matmul(x_2d, &mw.shared_gate, &x_cache, s);
            defer _ = mlx.mlx_array_free(s_gate);
            const s_up = try h8l.matmul(x_2d, &mw.shared_up, &x_cache, s);
            defer _ = mlx.mlx_array_free(s_up);
            if (interleave_su) {
                if (can_fused_rt_su) {
                    if (!g_moe_fused_router_logged.swap(true, .monotonic)) {
                        log.info("[qwen4_hint8] engaged fused moeRouterTopKGate (M={d}, E={d}, topk={d}, K={d})\n", .{ m, e, topk, k });
                    }
                    const rt_fus_su = try tnx.hint8_moe_fused.moeRouterTopKGate(x_2d, mw.router.bf16, mw.shared_expert_gate.bf16, topk, out_dt, s);
                    inds_use = rt_fus_su.inds_u32;
                    scores_use = rt_fus_su.scores;
                    sg_raw = rt_fus_su.sg_logit;
                } else {
                    r_logits_su = try h8l.matmul(x_2d, &mw.router, &x_cache, s);
                }
            }
            break :blk_sep try swigluUnclamped(s_gate, s_up, s);
        };
        defer _ = mlx.mlx_array_free(s_act);

        if (r_logits_su.ctx != null) {
            const rgate_su: ?router_kernel.RouterGate = switch (mw.shared_expert_gate) {
                .bf16 => |w_seg| .{ .x = x_2d, .w = w_seg },
                .hint8, .q4 => null,
            };
            const routed_su = try routeTopK(r_logits_su, topk, out_dt, rgate_su, s);
            inds_use = routed_su.inds;
            scores_use = routed_su.scores;
            if (routed_su.gate_logit.ctx != null) {
                sg_raw = routed_su.gate_logit;
            } else {
                sg_raw = try h8l.matmul(x_2d, &mw.shared_expert_gate, &x_cache, s);
            }
        }

        break :blk_su try h8l.matmul(s_act, &mw.shared_down, null, s);
    };
    defer cmm.freeArr(&s_down);

    // Router (1-dispatch moeRouterTopKGate when BF16 router+gate & small M, else matmul + routeTopK)
    // Skipped if Wave 22B Step 2A (use_grp_fused_rt) already populated inds_use/scores_use/sg_raw.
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

    if (inds_use.ctx == null) {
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
            const qx = if (want_quant_with_rot) blk_qwr_r: {
                if (!g_moe_quant_with_rot_logged.swap(true, .monotonic)) {
                    log.info("[qwen4_hint8] engaged fused quantizeI8WithRot for MoE small-M (M={d}, K={d})\n", .{ m, k });
                }
                break :blk_qwr_r try x_cache.getQuantWithRot(x_key, x_2d, fmt_r, xrot_dt_moe, s);
            } else try x_cache.getQuant(x_key, x_2d, fmt_r, s);
            if (!g_moe_router_i8_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged HINT8 NAX fused moeRouterTopKGatePrefillI8 (M={d}, E={d}, topk={d}, K={d})\n", .{ m, e, topk, k });
            }
            const allow_router_splitn = in_ms_grp or ((h8l.packedPrefillTileMode() > 0 or routerSplitNPrefillEnabled()) and m >= 17 and m <= 1024);
            const rt_i8 = try tnx.hint8_moe_fused.moeRouterTopKGatePrefillI8Scoped(qx.q, qx.s, mw.router_q, mw.router_s, mw.sg_rot_f32, topk, out_dt, allow_router_splitn, s);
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
    }

    if (grp_fused_sh_ok) {
        const h4_sh = &mw.routed.hint4l;
        const sgu_sh = &mw.shared_gate_up.?.hint8;
        const sdn_sh = &mw.shared_down.hint8;
        _ = g_moe_gemv_calls.fetchAdd(1, .monotonic);
        if (!g_moe_grp_fused_sh_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged Wave 22B Step 2B parallel grouped+shared HINT4L MoE (M={d}, P={d}, fused_rt={any})\n", .{ m, total_pairs, use_grp_fused_rt });
        }
        const x_rot_sh = if (h8l.xrotF32Enabled()) try x_cache.getRotF32(x_2d.ctx, x_2d, s) else try x_cache.getRotBf16(x_2d.ctx, x_2d, s);
        const inds_u32_sh = try flattenIndsU32(inds_use, total_pairs, s);
        defer _ = mlx.mlx_array_free(inds_u32_sh);
        var grp_sh = try tnx.hint8_moe_fused.moeGroupSmallM(inds_u32_sh, total_pairs, e, s);
        defer grp_sh.deinit();
        const y1_sh_all = try tnx.hint4l.moe.moeGroupedGemvHint4lS1WithShared(
            x_rot_sh,
            h4_sh.decodeGuQ(),
            h4_sh.decodeGuM(),
            h4_sh.decodeGuS(),
            &grp_sh,
            sgu_sh.q,
            sgu_sh.s,
            m,
            inter * 2,
            k,
            topk,
            out_dt,
            s,
        );
        defer _ = mlx.mlx_array_free(y1_sh_all);
        const act_rot_sh_all = try tnx.hint8_moe_fused.swigluRotHint8(y1_sh_all, xrot_dt_moe, s);
        defer _ = mlx.mlx_array_free(act_rot_sh_all);
        var s2_sh = try tnx.hint4l.moe.moeGroupedGemvHint4lS2WithShared(
            act_rot_sh_all,
            h4_sh.decodeDnQ(),
            h4_sh.decodeDnM(),
            h4_sh.decodeDnS(),
            &grp_sh,
            scores_use,
            sdn_sh.q,
            sdn_sh.s,
            m,
            k,
            inter,
            topk,
            out_dt,
            s,
        );
        defer s2_sh.deinit();
        const tot_2d_sh = try tnx.hint8_moe_fused.moeSumTopKWithShared(
            s2_sh.y_routed,
            s2_sh.y_shared,
            sg_raw,
            m,
            k,
            topk,
            out_dt,
            s,
        );
        defer _ = mlx.mlx_array_free(tot_2d_sh);
        var out_sh = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_sh);
        try mlx.check(mlx.mlx_reshape(&out_sh, tot_2d_sh, &[_]c_int{ b, seq, k }, 3, s));
        return .{ .merged = out_sh };
    }

    // Wave 16: Zero-SMEM, Zero-Barrier, Zero-Atomic Register-Direct bT INT8-NAX MoE (MODE 31/36/37 + rotQuant256 + moeSumTopKWithSharedInv).
    // Opt-in via MLX_SERVE_QWEN4_MOE_H4L_REGDIRECT=1 (default OFF, B>=2 only, M in [16, 512], total_pairs <= 8192).
    if (use_h4l_regdirect) blk_h4l_regdirect: {
        const sd_sh = mlx.getShape(s_down);
        const sd_dt = mlx.mlx_array_dtype(s_down);
        const sg_dt = mlx.mlx_array_dtype(sg_raw);
        const sd_ok = sd_sh.len == 2 and sd_sh[0] == m and sd_sh[1] == k and
            (sd_dt == .bfloat16 or sd_dt == .float16 or sd_dt == .float32);
        const sg_ok = mlx.mlx_array_size(sg_raw) == @as(usize, @intCast(m)) and
            (sg_dt == .bfloat16 or sg_dt == .float16 or sg_dt == .float32);
        if (!sd_ok or !sg_ok) break :blk_h4l_regdirect;

        const h4 = &mw.routed.hint4l;
        const fmt_k_rd: h8l.Format = .{ .h = 256, .scale = .block, .b = 256 };
        const qx_rd = try x_cache.getQuant(x_key, x_2d, fmt_k_rd, s);
        const inds_u32_rd = try flattenIndsU32(inds_use, total_pairs, s);
        defer _ = mlx.mlx_array_free(inds_u32_rd);
        if (!g_moe_h4l_regdirect_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged Wave 16 RegDirect bT INT8-NAX MoE (M={d})\n", .{m});
        }
        _ = g_moe_gemm_calls.fetchAdd(1, .monotonic);
        const tot_2d_rd = try tnx.hint4l.moe.moeRegDirectH4lForward(
            qx_rd.q,
            qx_rd.s,
            inds_u32_rd,
            scores_use,
            h4.gate_up_q,
            h4.gate_up_m,
            h4.gate_up_s,
            h4.down_q,
            h4.down_m,
            h4.down_s,
            s_down,
            sg_raw,
            m,
            k,
            inter,
            e,
            topk,
            out_dt,
            s,
        );
        defer _ = mlx.mlx_array_free(tot_2d_rd);
        var out_rd = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_rd);
        try mlx.check(mlx.mlx_reshape(&out_rd, tot_2d_rd, &[_]c_int{ b, seq, k }, 3, s));
        return .{ .merged = out_rd };
    }

    // Big Swing #1A: 2-Pass Direct HINT4L->INT8 NAX MoE (MODE 31/32/33 + finalizeDetI32 with fused shared residual).
    // Opt-in via MLX_SERVE_QWEN4_MOE_H4L_2PASS=1 (default OFF, B>=2 only, M in [64, 512], total_pairs <= 8192).
    if (use_h4l_2pass) blk_h4l_2pass: {
        const sd_sh = mlx.getShape(s_down);
        const sd_dt = mlx.mlx_array_dtype(s_down);
        const sg_dt = mlx.mlx_array_dtype(sg_raw);
        const sd_ok = sd_sh.len == 2 and sd_sh[0] == m and sd_sh[1] == k and
            (sd_dt == .bfloat16 or sd_dt == .float16 or sd_dt == .float32);
        const sg_ok = mlx.mlx_array_size(sg_raw) == @as(usize, @intCast(m)) and
            (sg_dt == .bfloat16 or sg_dt == .float16 or sg_dt == .float32);
        if (!sd_ok or !sg_ok) break :blk_h4l_2pass;

        const h4 = &mw.routed.hint4l;
        const fmt_k_2p: h8l.Format = .{ .h = 256, .scale = .block, .b = 256 };
        const qx_2p = try x_cache.getQuant(x_key, x_2d, fmt_k_2p, s);
        const inds_u32_2p = try flattenIndsU32(inds_use, total_pairs, s);
        defer _ = mlx.mlx_array_free(inds_u32_2p);
        const tile_bm_2p = tnx.hint4l.moe.h4l2PassTileBm();
        if (!g_moe_h4l_2pass_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged Big Swing #1A 2-pass direct HINT4L->INT8 NAX MoE (M={d}, tile_bm={d})\n", .{ m, tile_bm_2p });
        }
        _ = g_moe_gemm_calls.fetchAdd(1, .monotonic);
        const tot_2d_2p = try tnx.hint4l.moe.moe2PassH4lForward(
            qx_2p.q,
            qx_2p.s,
            inds_u32_2p,
            scores_use,
            h4.gate_up_q,
            h4.gate_up_m,
            h4.gate_up_s,
            h4.down_q,
            h4.down_m,
            h4.down_s,
            s_down,
            sg_raw,
            m,
            k,
            inter,
            e,
            topk,
            out_dt,
            s,
        );
        defer _ = mlx.mlx_array_free(tot_2d_2p);
        var out_2p = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out_2p);
        try mlx.check(mlx.mlx_reshape(&out_2p, tot_2d_2p, &[_]c_int{ b, seq, k }, 3, s));
        return .{ .merged = out_2p };
    }

    const use_fused_bf16_shared = (mw.routed == .bf16 and m <= 4 and !hessian.isActive() and mlx.streamIsGpu(s) and
        x_dt == .bfloat16 and out_dt == .bfloat16 and mlx.mlx_array_dtype(s_down) == .bfloat16 and
        mlx.mlx_array_dtype(mw.routed.bf16.gate_up_nk) == .bfloat16 and mlx.mlx_array_dtype(mw.routed.bf16.down_nk) == .bfloat16 and
        @rem(k, 256) == 0 and @rem(inter, 256) == 0);
    const use_fused_add_shared = mlx.streamIsGpu(s) and @rem(k, 4) == 0 and (mw.routed == .hint8 or mw.routed == .hint4l or mw.routed == .q4 or use_fused_bf16_shared);
    const min_unpack_m = unpackPrefillMinM();
    const h4_pairm = switch (mw.routed) {
        .hint4l => |*h4| !(h4.cache != null and m >= h4lI8CacheMinM() and @rem(inter, 256) == 0 and @rem(k, 256) == 0) and canUseHint4lPairM(h4, m, k, inter),
        else => false,
    };
    const can_det5_routed = switch (mw.routed) {
        .hint8 => true,
        .hint4l => |*h4| !h4_pairm and ((h4.cache != null and m >= h4lI8CacheMinM()) or (!(cmm.inMultiStreamGroup() and m <= dec_max_m) and min_unpack_m > 0 and (!h4lDirectNaxEnabled() or m >= min_unpack_m))),
        else => false,
    };
    const final_dn = final_cfg != null and mlx.mlx_array_ndim(sg_raw) == 1 and mlx.mlx_array_dtype(sg_raw) == .bfloat16;
    const want_det5_defer = (defer_mode == .det5 or final_dn) and can_det5_routed and tnx.hint8_moe_fused.isDet5Active() and
        use_fused_add_shared and out_dt == .bfloat16 and mlx.mlx_array_dtype(s_down) == .bfloat16 and
        m > dec_max_m and @rem(inter, 256) == 0 and @rem(k, 256) == 0;
    const s2_fuse_shared = !want_det5_defer and moeS2FuseSharedEnabled() and (can_det5_routed or h4_pairm);
    const routed_dt: mlx.mlx_dtype = if (!s2_fuse_shared and use_fused_add_shared and mw.routed != .bf16 and mw.routed != .q4 and m > dec_max_m and @rem(inter, 256) == 0 and @rem(k, 256) == 0)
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
        .hint4l => |*h4| try forwardRoutedHint4lWithSharedDeferred(x_2d, inds_use, scores_use, h4, &x_cache, e, topk, k, inter, routed_dt, shared_fuse, &shared_fused, det5_defer_ptr, pre_gu_i8_opt, pre_split2_opt, &.{ s_down, sg_for_fuse }, s),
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
        if (final_dn) {
            const dn_hw = &mw.shared_down.hint8;
            const fused_dn = try tnx.gemmI8BlockImpl(final_q, dn_hw.q, final_s, dn_hw.s, final_cfg.?, out_dt, s, .{ .det = det5_defer, .gate = sg_for_fuse });
            defer _ = mlx.mlx_array_free(fused_dn);
            var final_view = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(final_view);
            try mlx.check(mlx.mlx_reshape(&final_view, fused_dn, &[_]c_int{ b, seq, k }, 3, s));
            log.info("[FINAL_DN] M={d} K=512 N=2048\n", .{m});
            det5_defer.deinit();
            return .{ .merged = final_view };
        }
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
        if (!kit.quicksilver_bridge.inSession()) {
            if (try gates.fusedSigmoidGateMul(s, s_down, sg_for_fuse, 1)) |fast_sh| {
                shared_out = fast_sh;
            }
        }
        if (shared_out.ctx == null) {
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
    if (canAsyncUnpackHint4l(c, mw, b, seq, s) and h4lAsyncUnpackMode() == 1) {
        try asyncEvalArrs(&.{out});
    }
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

test "qwen4_hint8: h4lI8CacheDecodeEnabled defaults false when cache enabled and respects =0/=1 overrides" {
    try std.testing.expect(!resolveH4lI8CacheDecode(.off, null));
    try std.testing.expect(!resolveH4lI8CacheDecode(.off, "1"));
    try std.testing.expect(!resolveH4lI8CacheDecode(.off, "0"));

    try std.testing.expect(!resolveH4lI8CacheDecode(.lazy, null));
    try std.testing.expect(resolveH4lI8CacheDecode(.lazy, "1"));
    try std.testing.expect(!resolveH4lI8CacheDecode(.lazy, "0"));
    try std.testing.expect(!resolveH4lI8CacheDecode(.lazy, " 0 "));

    try std.testing.expect(!resolveH4lI8CacheDecode(.eager, null));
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
    try std.testing.expect(!h4lI8CacheDecodeEnabled());
    try std.testing.expect(!shouldReclaimHint4lPacked());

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
    try testEnvBool("MLX_SERVE_QWEN4_SHARED_SPLITK_SWIGLU", &g_shared_splitk_swiglu_flag, &sharedSplitKSwigluEnabled, false);
    try testEnvBool("MLX_SERVE_QWEN4_MOE_DEDUP_S1", &g_moe_dedup_s1_flag, &moeDedupS1Enabled, false);
    try testEnvBool("MLX_SERVE_QWEN4_MOE_DEDUP_S2", &g_moe_dedup_s2_flag, &moeDedupS2Enabled, false);
    try testEnvBool("MLX_SERVE_QWEN4_H8_MEGAFUSE5_V2", &g_h8_megafuse5_v2_flag, &h8Megafuse5V2Enabled, false);
    try testEnvBool("MLX_SERVE_QWEN4_MOE_SHARED_STREAM", &g_moe_shared_stream_flag, &moeSharedStreamEnabled, false);
    try testEnvBool("MLX_SERVE_QWEN4_H4L_ASYNC_UNPACK", &g_h4l_async_unpack_flag, &h4lAsyncUnpackEnabled, true);
    try testEnvBool("MLX_SERVE_QWEN4_H4L_INLINE_S2", &g_h4l_inline_s2_flag, &h4lInlineS2Enabled, false);
}

test "qwen4_hint8: h4lInlineS1Mode and h4lInlineS2Enabled parse env overrides" {
    const prev_s1_flag = g_h4l_inline_s1_flag.load(.monotonic);
    const prev_s2_flag = g_h4l_inline_s2_flag.load(.monotonic);
    const prev_s1_env: ?[:0]const u8 = if (std.c.getenv("MLX_SERVE_QWEN4_H4L_INLINE_S1")) |v|
        try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0)
    else
        null;
    const prev_s2_env: ?[:0]const u8 = if (std.c.getenv("MLX_SERVE_QWEN4_H4L_INLINE_S2")) |v|
        try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0)
    else
        null;
    defer {
        if (prev_s1_env) |prev_v| {
            _ = setenv("MLX_SERVE_QWEN4_H4L_INLINE_S1", prev_v.ptr, 1);
            std.testing.allocator.free(prev_v);
        } else {
            _ = unsetenv("MLX_SERVE_QWEN4_H4L_INLINE_S1");
        }
        if (prev_s2_env) |prev_v| {
            _ = setenv("MLX_SERVE_QWEN4_H4L_INLINE_S2", prev_v.ptr, 1);
            std.testing.allocator.free(prev_v);
        } else {
            _ = unsetenv("MLX_SERVE_QWEN4_H4L_INLINE_S2");
        }
        g_h4l_inline_s1_flag.store(prev_s1_flag, .monotonic);
        g_h4l_inline_s2_flag.store(prev_s2_flag, .monotonic);
    }

    _ = unsetenv("MLX_SERVE_QWEN4_H4L_INLINE_S1");
    g_h4l_inline_s1_flag.store(0, .monotonic);
    try std.testing.expectEqual(@as(u8, 0), h4lInlineS1Mode());

    _ = setenv("MLX_SERVE_QWEN4_H4L_INLINE_S1", "0", 1);
    g_h4l_inline_s1_flag.store(0, .monotonic);
    try std.testing.expectEqual(@as(u8, 0), h4lInlineS1Mode());

    _ = setenv("MLX_SERVE_QWEN4_H4L_INLINE_S1", "1", 1);
    g_h4l_inline_s1_flag.store(0, .monotonic);
    try std.testing.expectEqual(@as(u8, 1), h4lInlineS1Mode());

    _ = setenv("MLX_SERVE_QWEN4_H4L_INLINE_S1", " 2 ", 1);
    g_h4l_inline_s1_flag.store(0, .monotonic);
    try std.testing.expectEqual(@as(u8, 2), h4lInlineS1Mode());

    _ = unsetenv("MLX_SERVE_QWEN4_H4L_INLINE_S2");
    g_h4l_inline_s2_flag.store(0, .monotonic);
    try std.testing.expectEqual(@as(u8, 0), h4lInlineS2Mode());
    try std.testing.expect(!h4lInlineS2Enabled());

    _ = setenv("MLX_SERVE_QWEN4_H4L_INLINE_S2", "0", 1);
    g_h4l_inline_s2_flag.store(0, .monotonic);
    try std.testing.expectEqual(@as(u8, 0), h4lInlineS2Mode());
    try std.testing.expect(!h4lInlineS2Enabled());

    _ = setenv("MLX_SERVE_QWEN4_H4L_INLINE_S2", "1", 1);
    g_h4l_inline_s2_flag.store(0, .monotonic);
    try std.testing.expectEqual(@as(u8, 1), h4lInlineS2Mode());
    try std.testing.expect(h4lInlineS2Enabled());

    _ = setenv("MLX_SERVE_QWEN4_H4L_INLINE_S2", "2", 1);
    g_h4l_inline_s2_flag.store(0, .monotonic);
    try std.testing.expectEqual(@as(u8, 2), h4lInlineS2Mode());
    try std.testing.expect(h4lInlineS2Enabled());

    _ = setenv("MLX_SERVE_QWEN4_H4L_INLINE_S2", " 3 ", 1);
    g_h4l_inline_s2_flag.store(0, .monotonic);
    try std.testing.expectEqual(@as(u8, 3), h4lInlineS2Mode());
    try std.testing.expect(h4lInlineS2Enabled());

    _ = setenv("MLX_SERVE_QWEN4_H4L_INLINE_S2", "5", 1);
    g_h4l_inline_s2_flag.store(0, .monotonic);
    try std.testing.expectEqual(@as(u8, 1), h4lInlineS2Mode());
    try std.testing.expect(h4lInlineS2Enabled());
}

test "qwen4_hint8: h4lAsyncUnpackMode and h4lAsyncSyncDepth parse and clamp env overrides" {
    const prev_mode_flag = g_h4l_async_unpack_flag.load(.monotonic);
    const prev_depth_flag = g_h4l_async_sync_depth.load(.monotonic);
    const prev_mode_env: ?[:0]const u8 = if (std.c.getenv("MLX_SERVE_QWEN4_H4L_ASYNC_UNPACK")) |v|
        try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0)
    else
        null;
    const prev_depth_env: ?[:0]const u8 = if (std.c.getenv("MLX_SERVE_QWEN4_H4L_ASYNC_DEPTH")) |v|
        try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0)
    else
        null;
    defer {
        if (prev_mode_env) |prev_v| {
            _ = setenv("MLX_SERVE_QWEN4_H4L_ASYNC_UNPACK", prev_v.ptr, 1);
            std.testing.allocator.free(prev_v);
        } else {
            _ = unsetenv("MLX_SERVE_QWEN4_H4L_ASYNC_UNPACK");
        }
        if (prev_depth_env) |prev_v| {
            _ = setenv("MLX_SERVE_QWEN4_H4L_ASYNC_DEPTH", prev_v.ptr, 1);
            std.testing.allocator.free(prev_v);
        } else {
            _ = unsetenv("MLX_SERVE_QWEN4_H4L_ASYNC_DEPTH");
        }
        g_h4l_async_unpack_flag.store(prev_mode_flag, .monotonic);
        g_h4l_async_sync_depth.store(prev_depth_flag, .monotonic);
    }

    _ = unsetenv("MLX_SERVE_QWEN4_H4L_ASYNC_UNPACK");
    g_h4l_async_unpack_flag.store(0, .monotonic);
    try std.testing.expectEqual(@as(u8, 10), h4lAsyncUnpackMode());
    try std.testing.expect(h4lAsyncUnpackEnabled());
    try std.testing.expect(unpackLayerEnabled(h4lAsyncUnpackMode(), false));
    try std.testing.expect(unpackLayerEnabled(h4lAsyncUnpackMode(), true));

    _ = setenv("MLX_SERVE_QWEN4_H4L_ASYNC_UNPACK", "0", 1);
    g_h4l_async_unpack_flag.store(0, .monotonic);
    try std.testing.expectEqual(@as(u8, 0), h4lAsyncUnpackMode());
    try std.testing.expect(!h4lAsyncUnpackEnabled());

    _ = setenv("MLX_SERVE_QWEN4_H4L_ASYNC_UNPACK", "1", 1);
    g_h4l_async_unpack_flag.store(0, .monotonic);
    try std.testing.expectEqual(@as(u8, 1), h4lAsyncUnpackMode());
    try std.testing.expect(h4lAsyncUnpackEnabled());

    _ = setenv("MLX_SERVE_QWEN4_H4L_ASYNC_UNPACK", " 2 ", 1);
    g_h4l_async_unpack_flag.store(0, .monotonic);
    try std.testing.expectEqual(@as(u8, 2), h4lAsyncUnpackMode());
    try std.testing.expect(h4lAsyncUnpackEnabled());

    _ = setenv("MLX_SERVE_QWEN4_H4L_ASYNC_UNPACK", "3", 1);
    g_h4l_async_unpack_flag.store(0, .monotonic);
    try std.testing.expectEqual(@as(u8, 3), h4lAsyncUnpackMode());
    try std.testing.expect(h4lAsyncUnpackEnabled());

    _ = setenv("MLX_SERVE_QWEN4_H4L_ASYNC_UNPACK", " 4 ", 1);
    g_h4l_async_unpack_flag.store(0, .monotonic);
    try std.testing.expectEqual(@as(u8, 4), h4lAsyncUnpackMode());
    try std.testing.expect(h4lAsyncUnpackEnabled());

    _ = setenv("MLX_SERVE_QWEN4_H4L_ASYNC_UNPACK", "5", 1);
    g_h4l_async_unpack_flag.store(0, .monotonic);
    try std.testing.expectEqual(@as(u8, 5), h4lAsyncUnpackMode());
    try std.testing.expect(h4lAsyncUnpackEnabled());

    for ([_][:0]const u8{ "8", "9", "10" }, 8..) |value, expected| {
        _ = setenv("MLX_SERVE_QWEN4_H4L_ASYNC_UNPACK", value.ptr, 1);
        g_h4l_async_unpack_flag.store(0, .monotonic);
        try std.testing.expectEqual(@as(u8, @intCast(expected)), h4lAsyncUnpackMode());
    }

    _ = unsetenv("MLX_SERVE_QWEN4_H4L_ASYNC_DEPTH");
    g_h4l_async_sync_depth.store(0, .monotonic);
    try std.testing.expectEqual(@as(usize, 2), h4lAsyncSyncDepth());

    _ = setenv("MLX_SERVE_QWEN4_H4L_ASYNC_DEPTH", "0", 1);
    g_h4l_async_sync_depth.store(0, .monotonic);
    try std.testing.expectEqual(@as(usize, 1), h4lAsyncSyncDepth());

    _ = setenv("MLX_SERVE_QWEN4_H4L_ASYNC_DEPTH", "4", 1);
    g_h4l_async_sync_depth.store(0, .monotonic);
    try std.testing.expectEqual(@as(usize, 4), h4lAsyncSyncDepth());

    _ = setenv("MLX_SERVE_QWEN4_H4L_ASYNC_DEPTH", "16", 1);
    g_h4l_async_sync_depth.store(0, .monotonic);
    try std.testing.expectEqual(@as(usize, 8), h4lAsyncSyncDepth());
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

test "qwen4_hint8: moeHybridHotThreshold defaults 0 and parses 1..=32" {
    const prev_val = g_moe_hybrid_hot_val.load(.monotonic);
    const prev_env_opt: ?[:0]const u8 = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_HYBRID_HOT")) |v|
        try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0)
    else
        null;
    defer {
        if (prev_env_opt) |prev_v| {
            _ = setenv("MLX_SERVE_QWEN4_MOE_HYBRID_HOT", prev_v.ptr, 1);
            std.testing.allocator.free(prev_v);
        } else {
            _ = unsetenv("MLX_SERVE_QWEN4_MOE_HYBRID_HOT");
        }
        g_moe_hybrid_hot_val.store(prev_val, .monotonic);
    }

    _ = unsetenv("MLX_SERVE_QWEN4_MOE_HYBRID_HOT");
    g_moe_hybrid_hot_val.store(-1, .monotonic);
    try std.testing.expectEqual(@as(c_int, 0), moeHybridHotThreshold());

    for ([_][:0]const u8{ "0", "1", "4", "8", "9", "12", "16", "32", "33", "-1", "abc", " 12 " }, [_]c_int{ 0, 1, 4, 8, 9, 12, 16, 32, 0, 0, 0, 12 }) |raw, expected| {
        _ = setenv("MLX_SERVE_QWEN4_MOE_HYBRID_HOT", raw.ptr, 1);
        g_moe_hybrid_hot_val.store(-1, .monotonic);
        try std.testing.expectEqual(expected, moeHybridHotThreshold());
    }
}

test "qwen4_hint8: moeDecodeMaxM defaults 32 and clamps 16..1024" {
    const prev_val = g_moe_dec_max_m.load(.monotonic);
    const prev_env_opt: ?[:0]const u8 = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_DEC_MAX_M")) |v|
        try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0)
    else
        null;
    defer {
        if (prev_env_opt) |prev_v| {
            _ = setenv("MLX_SERVE_QWEN4_MOE_DEC_MAX_M", prev_v.ptr, 1);
            std.testing.allocator.free(prev_v);
        } else {
            _ = unsetenv("MLX_SERVE_QWEN4_MOE_DEC_MAX_M");
        }
        g_moe_dec_max_m.store(prev_val, .monotonic);
    }

    _ = unsetenv("MLX_SERVE_QWEN4_MOE_DEC_MAX_M");
    g_moe_dec_max_m.store(0, .monotonic);
    try std.testing.expectEqual(@as(c_int, 32), moeDecodeMaxM());

    for ([_][:0]const u8{ "8", "16", "32", "256", "512", "1024", "2048", " 1024 ", "abc" }, [_]c_int{ 16, 16, 32, 256, 512, 1024, 1024, 1024, 32 }) |raw, expected| {
        _ = setenv("MLX_SERVE_QWEN4_MOE_DEC_MAX_M", raw.ptr, 1);
        g_moe_dec_max_m.store(0, .monotonic);
        try std.testing.expectEqual(expected, moeDecodeMaxM());
    }
}

test "qwen4_hint8: moeWsI8Mode defaults 0 and parses 1/2/true and tile_pair 1/2" {
    const prev_mode = g_moe_ws_i8_mode.load(.monotonic);
    const prev_tp = g_moe_ws_i8_tp.load(.monotonic);
    const prev_m_env: ?[:0]const u8 = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_WS_I8")) |v|
        try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0)
    else
        null;
    const prev_tp_env: ?[:0]const u8 = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_WS_I8_TP")) |v|
        try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0)
    else
        null;
    defer {
        if (prev_m_env) |pv| {
            _ = setenv("MLX_SERVE_QWEN4_MOE_WS_I8", pv.ptr, 1);
            std.testing.allocator.free(pv);
        } else {
            _ = unsetenv("MLX_SERVE_QWEN4_MOE_WS_I8");
        }
        if (prev_tp_env) |pv| {
            _ = setenv("MLX_SERVE_QWEN4_MOE_WS_I8_TP", pv.ptr, 1);
            std.testing.allocator.free(pv);
        } else {
            _ = unsetenv("MLX_SERVE_QWEN4_MOE_WS_I8_TP");
        }
        g_moe_ws_i8_mode.store(prev_mode, .monotonic);
        g_moe_ws_i8_tp.store(prev_tp, .monotonic);
    }

    _ = unsetenv("MLX_SERVE_QWEN4_MOE_WS_I8");
    g_moe_ws_i8_mode.store(255, .monotonic);
    try std.testing.expectEqual(@as(u8, 0), moeWsI8Mode());
    for ([_][:0]const u8{ "0", "1", "true", "2", "3", "abc" }, [_]u8{ 0, 1, 1, 2, 0, 0 }) |raw, exp| {
        _ = setenv("MLX_SERVE_QWEN4_MOE_WS_I8", raw.ptr, 1);
        g_moe_ws_i8_mode.store(255, .monotonic);
        try std.testing.expectEqual(exp, moeWsI8Mode());
    }

    _ = unsetenv("MLX_SERVE_QWEN4_MOE_WS_I8_TP");
    g_moe_ws_i8_tp.store(0, .monotonic);
    try std.testing.expectEqual(@as(c_int, 2), moeWsI8TilePair());
    for ([_][:0]const u8{ "1", "2", "9" }, [_]c_int{ 1, 2, 2 }) |raw, exp| {
        _ = setenv("MLX_SERVE_QWEN4_MOE_WS_I8_TP", raw.ptr, 1);
        g_moe_ws_i8_tp.store(0, .monotonic);
        try std.testing.expectEqual(exp, moeWsI8TilePair());
    }
}

test "qwen4_hint8: moeNaxV2Enabled defaults false and parses 1/true" {
    const prev_val = g_moe_nax_v2_flag.load(.monotonic);
    const prev_env_opt: ?[:0]const u8 = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_NAX_V2")) |v|
        try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0)
    else
        null;
    defer {
        if (prev_env_opt) |prev_v| {
            _ = setenv("MLX_SERVE_QWEN4_MOE_NAX_V2", prev_v.ptr, 1);
            std.testing.allocator.free(prev_v);
        } else {
            _ = unsetenv("MLX_SERVE_QWEN4_MOE_NAX_V2");
        }
        g_moe_nax_v2_flag.store(prev_val, .monotonic);
    }

    _ = unsetenv("MLX_SERVE_QWEN4_MOE_NAX_V2");
    g_moe_nax_v2_flag.store(0, .monotonic);
    try std.testing.expect(!moeNaxV2Enabled());

    for ([_][:0]const u8{ "0", "false", "", "2", "1", "true", " TRUE " }, [_]bool{ false, false, false, false, true, true, true }) |raw, expected| {
        _ = setenv("MLX_SERVE_QWEN4_MOE_NAX_V2", raw.ptr, 1);
        g_moe_nax_v2_flag.store(0, .monotonic);
        try std.testing.expectEqual(expected, moeNaxV2Enabled());
    }
}

test "qwen4_hint8: Big Swing #1 moeH4l2PassEnabled and moeSelfGrpM8Enabled default false and parse 1/true" {
    const checkBool = struct {
        fn run(env_name: [*:0]const u8, flag: *std.atomic.Value(u8), pred: *const fn () bool) !void {
            const prev_val = flag.load(.monotonic);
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
                flag.store(prev_val, .monotonic);
            }

            _ = unsetenv(env_name);
            flag.store(0, .monotonic);
            try std.testing.expect(!pred());

            for ([_][:0]const u8{ "0", "false", "", "2", "1", "true", " TRUE " }, [_]bool{ false, false, false, false, true, true, true }) |raw, expected| {
                _ = setenv(env_name, raw.ptr, 1);
                flag.store(0, .monotonic);
                try std.testing.expectEqual(expected, pred());
            }
        }
    }.run;

    try checkBool("MLX_SERVE_QWEN4_MOE_H4L_2PASS", &g_moe_h4l_2pass_flag, &moeH4l2PassEnabled);
    try checkBool("MLX_SERVE_QWEN4_MOE_H4L_REGDIRECT", &g_moe_h4l_regdirect_flag, &moeH4lRegDirectEnabled);
    try checkBool("MLX_SERVE_QWEN4_MOE_SELFGRP_M8", &g_moe_selfgrp_m8_flag, &moeSelfGrpM8Enabled);
    try checkBool("MLX_SERVE_QWEN4_MOE_GRP_FUSED_RT", &g_moe_grp_fused_rt_flag, &moeGrpFusedRtEnabled);
    try checkBool("MLX_SERVE_QWEN4_MOE_GRP_FUSED_SH", &g_moe_grp_fused_sh_flag, &moeGrpFusedShEnabled);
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

test "qwen4_hint8: parseFastTopKEnv and clampFastTopK handle defaults and edge cases" {
    try std.testing.expectEqual(@as(i32, 0), parseFastTopKEnv(null));
    try std.testing.expectEqual(@as(i32, 0), parseFastTopKEnv(""));
    try std.testing.expectEqual(@as(i32, 0), parseFastTopKEnv("   "));
    try std.testing.expectEqual(@as(i32, 0), parseFastTopKEnv("0"));
    try std.testing.expectEqual(@as(i32, 0), parseFastTopKEnv("-1"));
    try std.testing.expectEqual(@as(i32, 0), parseFastTopKEnv("abc"));
    try std.testing.expectEqual(@as(i32, 0), parseFastTopKEnv("9999999999999"));
    try std.testing.expectEqual(@as(i32, 6), parseFastTopKEnv("6"));
    try std.testing.expectEqual(@as(i32, 7), parseFastTopKEnv(" 7\n"));
    try std.testing.expectEqual(@as(i32, 99), parseFastTopKEnv("99"));

    try std.testing.expectEqual(@as(c_int, 8), clampFastTopK(0, 8));
    try std.testing.expectEqual(@as(c_int, 8), clampFastTopK(-1, 8));
    try std.testing.expectEqual(@as(c_int, 6), clampFastTopK(6, 8));
    try std.testing.expectEqual(@as(c_int, 7), clampFastTopK(7, 8));
    try std.testing.expectEqual(@as(c_int, 8), clampFastTopK(99, 8));
    try std.testing.expectEqual(@as(c_int, 1), clampFastTopK(1, 8));
}

//! `INKLING2_HINT8_PF_INT8` level 2 (inexact): a prompt chunk's expert GEMMs on the M5's int8 matrix units,
//! about twice their bf16 rate. Each layer's banks get a row-scaled Hadamard int8 copy at load beside the packed ones
//! (which one row, verifies and batched slots keep reading): `I8-H256-RF` for gate_up and `I8-H64-RF` for down
//! (`rf_gu_h`, `rf_dn_h`). The MLP input leaves its row kernel (`kernels.midRows`, `kernels.normRows`) with an
//! `I8-H256-RF` copy from the kernel's int8 tail (w8a8's quantize, TurboNAX's `rq.metal`); the gate_up GEMM
//! (`h8_rf_gqmm.metal`, `RF_EPI_SWIGLU 1`) reads it through the row map and its epilogue writes the soft-capped SwiGLU
//! as `I8-H64-B64F` int8, which `moe_b64_to_rf*.metal` converts to `I8-H64-RF` for the down GEMM
//! (`h8_rf_gqmm.metal`). The GEMMs take w8a8's grouped-GEMM inputs (`src/compat/w8a8_grouped.zig`).

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const ops = @import("mlx_serve").mlx_ops;
/// The levers' handles (`registry.take`) and the fixed rows (`settings.zig`).
const registry = @import("../../config.zig").registry;
/// The serving load's plan: the scratch policy and each build after the load's item (`load_plan.admit`).
const load_plan = @import("load_plan.zig");
const log = @import("mlx_serve").log;
const MoeBank = @import("mlx_serve").bases.blocks.moe.Bank;
const Owned = @import("../compat/llama_load.zig").Owned;
const config = @import("../../config.zig");
const layers = @import("layers.zig");
const kernels = @import("kernels.zig");
const verifyQmmNaxAvailable = @import("mlx_serve").blocks.linear.verify_qmm_nax.verifyQmmNaxAvailable;
const grouped = @import("../compat/w8a8_grouped.zig");
const w8a8 = @import("mlx_serve").blocks.dit.w8a8;
const turbonax = @import("turbonax");

const Graph = ops.Graph;
const Array = ops.Array;
const Dtype = ops.Dtype;
const Config = config.Config;
const Layer = layers.Layer;
const Kernel = kernels.Kernel;
const gpa = std.heap.c_allocator;

pub const Error = error{
    InvalidHint8MoeTile,
    InvalidHint8MoeScratch,
    Hint8RfUnsupportedBank,
    MetalKernelCompileFailed,
    /// A scratch build past the bytes the serving plan priced for its item.
    Hint8ScratchPastPlan,
};

pub const ScratchScope = load_plan.ScratchScope;
pub const PreconvMode = load_plan.Preconv;

/// `gu_group`: the K group `takesShapes` gives the kit's grouped-GEMM shape check for the gate_up. Its input is
/// row-scaled (`I8-H256-RF`), so the group sets only the K alignment the check asks for. `dn_group`: the scale group
/// of the gate_up's `I8-H64-B64F` output, which `b64ToRf` converts to the down's row-scaled input.
pub const gu_group: c_int = 128;
pub const dn_group: c_int = 64;
pub const rf_gu_h: c_int = 256;
pub const rf_dn_h: c_int = 64;
const gemm_ins = &grouped.INPUTS;
const h8_rf_gqmm_src = @embedFile("../../kernels/h8_rf_gqmm.metal");
const moe_gather_xq_src = @embedFile("../../kernels/moe_gather_xq.metal");
const moe_gather_xq_v2_src = @embedFile("../../kernels/moe_gather_xq_v2.metal");
const moe_b64_to_rf_src = @embedFile("../../kernels/moe_b64_to_rf.metal");
const moe_b64_to_rf_v3_src = @embedFile("../../kernels/moe_b64_to_rf_v3.metal");

/// The GPU test that binds the gate_up epilogue's int8 rows to `turbonax.quantizeI8` (`gate_up_rf_dump_kernel` writes
/// the SwiGLU rows it quantizes).
pub const gate_up_binding = "gpu-h8: int8 binding: the gate_up epilogue's I8-H64-B64F rows are turbonax.quantizeI8 of its SwiGLU rows";

/// RF (`I8-H256-RF` gate_up / `I8-H64-RF` down) grouped GEMMs and activation converters (`64x128` and `128x128`).
pub const gate_up_rf_kernel: Kernel = .{ .int8_rows = .{ .bit_test = gate_up_binding }, .slot = kernels.kernelSlot("experts_i8.gate_up_rf_kernel"), .origin = .plugin, .rows = &.{ .MOE, .MOE_CONC_I8 },
    .name = "msv_inkling2_h8_rf_gate_up",
    .ins = gemm_ins,
    .outs = &.{ "YQ", "YS" },
    .source = "#define RF_EPI_SWIGLU 1\n" ++ h8_rf_gqmm_src,
    .header = turbonax.w8a8.HEADER,
};
pub const down_rf_1pass_kernel: Kernel = .{ .slot = kernels.kernelSlot("experts_i8.down_rf_1pass_kernel"), .origin = .plugin, .rows = &.{ .MOE, .MOE_CONC_I8, .MOE_DOWN_MODE },
    .name = "msv_inkling2_h8_rf_down_1pass",
    .ins = gemm_ins,
    .outs = &.{"Y"},
    .source = "#define RF_EPI_SWIGLU 0\n" ++ h8_rf_gqmm_src,
    .header = turbonax.w8a8.HEADER,
};
pub const b64_to_rf_kernel: Kernel = .{ .int8_rows = .exception, .slot = kernels.kernelSlot("experts_i8.b64_to_rf_kernel"), .origin = .plugin, .rows = &.{.MOE},
    .name = "msv_inkling2_moe_b64_to_rf",
    .ins = &.{ "YQ", "YS" },
    .outs = &.{ "YQ_RF", "YS_RF" },
    .source = moe_b64_to_rf_src,
};
pub const b64_to_rf_v3_kernel: Kernel = .{ .int8_rows = .exception, .slot = kernels.kernelSlot("experts_i8.b64_to_rf_v3_kernel"), .origin = .plugin, .rows = &.{.MOE_B64_V2},
    .name = "msv_inkling2_moe_b64_to_rf_v3",
    .ins = &.{ "YQ", "YS" },
    .outs = &.{ "YQ_RF", "YS_RF" },
    .source = moe_b64_to_rf_v3_src,
};
pub const b64_to_rf_v3_half4_kernel: Kernel = .{ .int8_rows = .exception, .slot = kernels.kernelSlot("experts_i8.b64_to_rf_v3_half4_kernel"), .origin = .plugin, .rows = &.{.MOE_B64_V2},
    .name = "msv_inkling2_moe_b64_to_rf_v3_half4",
    .ins = &.{ "YQ", "YS" },
    .outs = &.{ "YQ_RF", "YS_RF" },
    .source = "#define HALF4_RESCALE 1\n" ++ moe_b64_to_rf_v3_src,
};
pub const gather_xq_kernel: Kernel = .{ .int8_rows = .copy, .slot = kernels.kernelSlot("experts_i8.gather_xq_kernel"), .origin = .plugin, .rows = &.{.MOE},
    .name = "msv_inkling2_moe_gather_xq",
    .ins = &.{ "XQ", "XS", "RMAP" },
    .outs = &.{ "XQ_OUT", "XS_OUT" },
    .source = moe_gather_xq_src,
};
pub const gather_xq_v2_kernel: Kernel = .{ .int8_rows = .copy, .slot = kernels.kernelSlot("experts_i8.gather_xq_v2_kernel"), .origin = .plugin, .rows = &.{.MOE_GATHER_V2},
    .name = "msv_inkling2_moe_gather_xq_v2",
    .ins = &.{ "XQ", "XS", "RMAP" },
    .outs = &.{ "XQ_OUT", "XS_OUT" },
    .source = moe_gather_xq_v2_src,
};
/// True when `layer_idx` belongs to a multi-pass looped core (`[core_start, core_end)`).
pub fn isLoopedCoreLayer(cfg: *const Config, layer_idx: u32) bool {
    return cfg.core() > 0 and cfg.passes > 1 and layer_idx >= cfg.core_start and layer_idx < cfg.core_end;
}

/// True when `bank` is an unbiased group-16 4-bit NVFP4 expert bank.
pub fn isNvfp4Bank(bank: *const MoeBank) bool {
    return bank.s.ctx != null and bank.qp.mode == .nvfp4 and bank.qp.bits == 4 and bank.qp.group_size == 16 and bank.b.ctx == null;
}

/// Whether a prompt chunk's `rows` on layer `layer_idx` read the int8 scratch instead of its packed NVFP4 banks: the
/// serving plan's scratch policy (`load_plan.Scratch`: the experts served as MOE=pf2 with a scope, and its row
/// floors), on a layer with no int8 copy whose banks are NVFP4. No load serving: none.
pub fn takesRfScratch(ld: kernels.Load, rows: c_int, cfg: *const Config, L: *const Layer, layer_idx: u32, dt: Dtype) bool {
    if (ld != .prompt or (dt != .bfloat16 and dt != .float16)) return false;
    if (L.i8Experts() != null) return false;
    const pk = L.packedExperts() orelse return false;
    if (!isNvfp4Bank(pk.gate_up) or !isNvfp4Bank(pk.down)) return false;
    const sc = if (load_plan.serving) |*p| &p.scratch else return false;
    if (!sc.takes) return false;
    if (!takesShapes(cfg.hidden_size, cfg.moe_intermediate_size) or !verifyQmmNaxAvailable()) return false;
    if (isLoopedCoreLayer(cfg, layer_idx) or hasCoreScratch(layer_idx)) return rows >= sc.min_rows_core;
    return sc.scope == .all and rows >= sc.min_rows_noncore;
}

pub const GuMode = enum {
    map1_64,
    map1_64_sg4,
    map1_64_bn256_sg8,
    map1_64_bn256_sg4,
    map0_64,
    map0_64_sg4,
    map0_64_bn256_sg8,
    map0_64_bn256_sg4,
    map0_128_sg8,
    map0_128_sg16,
    map0_128_bn256_sg8,
    map0_128_bn256_sg16,
    /// A concurrent step's tiles (MOE_CONC_I8: 16 and 32 rows, 4 SIMD groups), after the values MOE_GU_MODE names.
    map1_16_sg4,
    map1_32_sg4,
};

/// The gate_up kernel: `gu` (`INKLING2_HINT8_MOE_GU_MODE`, -1 = auto) names it; else `tile` 64
/// (`INKLING2_HINT8_MOE_TILE`, -1 = auto) takes map1_64; else 8192 pairs and more take the bn256 tiles.
pub fn selectGuMode(pairs: c_int, tile: i32, gu: i32) GuMode {
    // Each code maps by MOE_GU_MODE's own spellings, never cast (a narrow-int enum cast miscompiled at ReleaseFast).
    if (gu >= 0) return switch (gu) {
        0 => .map1_64,
        1 => .map1_64_sg4,
        2 => .map1_64_bn256_sg8,
        3 => .map1_64_bn256_sg4,
        4 => .map0_64,
        5 => .map0_64_sg4,
        6 => .map0_64_bn256_sg8,
        7 => .map0_64_bn256_sg4,
        8 => .map0_128_sg8,
        9 => .map0_128_sg16,
        10 => .map0_128_bn256_sg8,
        11 => .map0_128_bn256_sg16,
        12 => .map1_16_sg4,
        13 => .map1_32_sg4,
        else => std.debug.panic("experts_i8: MOE_GU_MODE resolved to {d}, not a value of its row", .{gu}),
    };
    if (tile == 64) return .map1_64;
    return if (pairs >= 8192) .map0_64_bn256_sg8 else .map1_64;
}

/// The served gate_up kernel at `pairs`: MOE_GU_MODE's or MOE_TILE's handle when taken (each records that its path
/// ran), else the automatic choice.
fn guModeNow(pairs: c_int) GuMode {
    const gu = registry.take(.MOE_GU_MODE);
    const tile = registry.take(.MOE_TILE);
    const m = selectGuMode(pairs, if (tile) |t| t.v else -1, if (gu) |x| x.v else -1);
    if (gu) |x| x.served();
    if (tile) |t| if (gu == null) t.served() else t.refused("MOE_GU_MODE names the gate_up kernel itself");
    return m;
}

/// The down kernel's tile (one RF kernel, `h8_rf_gqmm.metal` with `DOWN_RF`: an exact int32 sum over K, scaled once).
/// `rf_16_sg4` and `rf_32_sg4` are a concurrent step's (MOE_CONC_I8).
pub const DownMode = enum { rf_64_sg8, rf_64_sg4, rf_64_bn256_sg8, rf_64_bn256_sg4, rf_128_sg4, rf_128_sg8, rf_128_bn256_sg16, rf_16_sg4, rf_32_sg4 };

/// Whether the RF int8 tiles take the model's expert shapes (Inkling 2 Mini: hidden 2304, intermediate 1152).
pub fn takesShapes(hidden: u32, inter: u32) bool {
    if (!grouped.takes(hidden, 2 * inter, @intCast(gu_group)) or !grouped.takes(inter, hidden, @intCast(dn_group))) return false;
    return hidden % @as(u32, @intCast(rf_gu_h)) == 0 and inter % @as(u32, @intCast(rf_dn_h)) == 0;
}

pub const refusal = grouped.refusal;

/// Persistent RF copy bytes required by level-2 (`PF_INT8=2`).
pub fn copyBytes(c: *const Config) u64 {
    if (!takesShapes(c.hidden_size, c.moe_intermediate_size)) return 0;
    const h: u64 = c.hidden_size;
    const i: u64 = c.moe_intermediate_size;
    const exp: u64 = c.num_experts;
    const per_rf = exp * ((2 * i) * (h + 4) + h * (i + 4));
    return @as(u64, c.num_hidden_layers) * per_rf;
}

/// The bank sources the load-time conversion takes (`turbonax.hint8_convert.convertBank`).
const ConvKind = turbonax.hint8_convert.BankSource;

fn retainArr(src: Array) !Array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_set(&out, src));
    return out;
}

/// Frees both arrays inside an `I8Bank` and clears their handles.
pub fn deinitBank(bank: *layers.I8Bank) void {
    if (bank.q.ctx != null) {
        _ = mlx.mlx_array_free(bank.q);
        bank.q = .{};
    }
    if (bank.s.ctx != null) {
        _ = mlx.mlx_array_free(bank.s);
        bank.s = .{};
    }
}

fn retainBank(bank: layers.I8Bank) !layers.I8Bank {
    const rq = try retainArr(bank.q);
    errdefer _ = mlx.mlx_array_free(rq);
    const rs = try retainArr(bank.s);
    return .{ .q = rq, .s = rs };
}

fn convKindFor(bank: *const MoeBank, k: c_int, h_rot: c_int) ?ConvKind {
    if (isNvfp4Bank(bank)) return .nvfp4;
    if (bank.s.ctx != null and bank.qp.mode == .mxfp8 and bank.qp.bits == 8 and bank.qp.group_size == 32) return .mxfp8;
    if (bank.s.ctx != null and bank.qp.mode == .affine and bank.qp.bits == 8 and bank.qp.group_size >= 16) {
        const rr: usize = @intCast(@divExact(h_rot, 32));
        if (@rem(@as(usize, @intCast(k)), bank.qp.group_size) == 0 and @rem(bank.qp.group_size, rr) == 0) {
            return .affine8;
        }
    }
    return null;
}

/// A packed bank to `I8-H<h_rot>-RF` by TurboNAX's retrofit converter (`turbonax.hint8_convert.convertBank`), lazy on
/// `st`: the one kernel of both the load and the pack writer, whose bits TurboNAX's test binds to the retrofit
/// reference. `nsg_override`: the SIMD groups a threadgroup (null: the converter's own rule).
fn launchRfConvertWithNsg(st: mlx.mlx_stream, bank: *const MoeBank, k: c_int, h_rot: c_int, kind: ConvKind, nsg_override: ?c_int) !layers.I8Bank {
    const bi: ?Array = if (kind == .affine8 and bank.b.ctx != null) bank.b else null;
    const out = try turbonax.hint8_convert.convertBank(kind, bank.w, bank.s, bi, k, h_rot, nsg_override, st);
    return .{ .q = out.q, .s = out.s };
}

fn launchRfConvert(st: mlx.mlx_stream, bank: *const MoeBank, k: c_int, h_rot: c_int, kind: ConvKind) !layers.I8Bank {
    return launchRfConvertWithNsg(st, bank, k, h_rot, kind, null);
}

pub fn convertRfLazyWithNsg(st: mlx.mlx_stream, bank: *const MoeBank, k: c_int, h_rot: c_int, nsg: c_int) !layers.I8Bank {
    const kind = convKindFor(bank, k, h_rot) orelse return Error.Hint8RfUnsupportedBank;
    return launchRfConvertWithNsg(st, bank, k, h_rot, kind, nsg);
}

/// Precompiles the NVFP4 retrofit converter's (`turbonax.hint8_convert.convertBank`) Metal pipelines for `(hidden, rf_gu_h)` and `(inter, rf_dn_h)` at model load
/// using tiny dummy buffers (`~68 KB` temporary, `0 B` retained) so Chunk 1 avoids first-use JIT latency.
pub fn precompileRfConvert(st: mlx.mlx_stream, cfg: *const Config, all: []const Layer, sc: load_plan.Scratch) void {
    if (!mlx.streamIsGpu(st) or !verifyQmmNaxAvailable()) return;
    if (!sc.takes or !takesShapes(cfg.hidden_size, cfg.moe_intermediate_size)) return;
    var need = false;
    for (all, 0..) |*L, idx| {
        if (!isLoopedCoreLayer(cfg, @intCast(idx))) continue;
        if (L.i8Experts() != null) continue;
        const pk = L.packedExperts() orelse continue;
        if (isNvfp4Bank(pk.gate_up) and isNvfp4Bank(pk.down)) {
            need = true;
            break;
        }
    }
    if (!need) return;

    const t0 = nowUs();
    const dims = [_]struct { k: c_int, h: c_int }{
        .{ .k = @intCast(cfg.hidden_size), .h = rf_gu_h },
        .{ .k = @intCast(cfg.moe_intermediate_size), .h = rf_dn_h },
    };
    const dummy_rows: c_int = 64;
    for (dims) |d| {
        var w = mlx.mlx_array_new();
        var s = mlx.mlx_array_new();
        defer if (w.ctx != null) {
            _ = mlx.mlx_array_free(w);
        };
        defer if (s.ctx != null) {
            _ = mlx.mlx_array_free(s);
        };
        mlx.check(mlx.mlx_zeros(&w, &[_]c_int{ 1, dummy_rows, @divExact(d.k, 8) }, 3, .uint32, st)) catch return;
        mlx.check(mlx.mlx_zeros(&s, &[_]c_int{ 1, dummy_rows, @divExact(d.k, 16) }, 3, .uint8, st)) catch return;
        ops.evalMany(&.{ w, s }) catch return;
        const fake: MoeBank = .{
            .w = w,
            .s = s,
            .b = .{},
            .qp = .{ .bits = 4, .group_size = 16, .mode = .nvfp4 },
        };
        var out = launchRfConvert(st, &fake, d.k, d.h, .nvfp4) catch return;
        defer deinitBank(&out);
        ops.evalMany(&.{ out.q, out.s }) catch return;
    }
    _ = mlx.mlx_clear_cache();
    log.info("[inkling2] the NVFP4 bank converter precompiled in {d:.1} ms\n", .{@as(f64, @floatFromInt(nowUs() - t0)) / 1000.0});
}

fn convertRfPacked(o: *Owned, st: mlx.mlx_stream, bank: *const MoeBank, k: c_int, h_rot: c_int, kind: ConvKind) !layers.I8Bank {
    const out = try launchRfConvert(st, bank, k, h_rot, kind);
    var q_owned = false;
    errdefer {
        if (!q_owned) _ = mlx.mlx_array_free(out.q);
    }
    var s_owned = false;
    errdefer {
        if (!s_owned) _ = mlx.mlx_array_free(out.s);
    }
    try ops.evalMany(&.{ out.q, out.s });
    try o.own(out.q);
    q_owned = true;
    try o.own(out.s);
    s_owned = true;
    return out;
}

/// Lazily converts packed NVFP4/MXFP8/affine-8 expert weights to `I8-H*-RF` without blocking sync (`ops.evalMany`).
/// Caller owns both arrays in the returned `I8Bank` and must release them with `deinitBank`.
pub fn convertRfLazy(st: mlx.mlx_stream, bank: *const MoeBank, k: c_int, h_rot: c_int) !layers.I8Bank {
    const kind = convKindFor(bank, k, h_rot) orelse return Error.Hint8RfUnsupportedBank;
    return launchRfConvert(st, bank, k, h_rot, kind);
}

const CoreScratchSlot = struct {
    valid: bool = false,
    /// The plan item the slot's bytes count against (`load_plan.admit`), and its bytes.
    item: load_plan.Item = .core_scratch,
    bytes: u64 = 0,
    gu_w_ctx: usize = 0,
    dn_w_ctx: usize = 0,
    gu_w_ref: Array = .{},
    dn_w_ref: Array = .{},
    gu_i8: layers.I8Bank = .{ .q = .{}, .s = .{} },
    dn_i8: layers.I8Bank = .{ .q = .{}, .s = .{} },

    fn deinit(self: *CoreScratchSlot) void {
        if (!self.valid) return;
        deinitBank(&self.gu_i8);
        deinitBank(&self.dn_i8);
        if (self.gu_w_ref.ctx != null) _ = mlx.mlx_array_free(self.gu_w_ref);
        if (self.dn_w_ref.ctx != null) _ = mlx.mlx_array_free(self.dn_w_ref);
        load_plan.released(self.item, self.bytes);
        self.* = .{};
    }
};

var g_core_scratch_mu: std.c.pthread_mutex_t = .{};
var g_core_scratch: [config.max_layers]CoreScratchSlot = @splat(.{});
var g_conv_stream_mu: std.c.pthread_mutex_t = .{};
var g_conv_stream: mlx.mlx_stream = .{};

/// Returns a persistent secondary GPU stream on the same device as `main_st` (or `main_st` if non-GPU).
pub fn getConvStream(main_st: mlx.mlx_stream) mlx.mlx_stream {
    if (!mlx.streamIsGpu(main_st)) return main_st;
    _ = std.c.pthread_mutex_lock(&g_conv_stream_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_conv_stream_mu);
    if (g_conv_stream.ctx != null) return g_conv_stream;
    var dev: mlx.mlx_device = .{ .ctx = null };
    if (mlx.mlx_stream_get_device(&dev, main_st) != 0) return main_st;
    defer _ = mlx.mlx_device_free(dev);
    const conv_st = mlx.mlx_stream_new_device(dev);
    if (conv_st.ctx == null) return main_st;
    g_conv_stream = conv_st;
    return g_conv_stream;
}

/// Synchronizes the secondary conversion stream if it was initialized.
pub fn syncConvStream() void {
    _ = std.c.pthread_mutex_lock(&g_conv_stream_mu);
    const conv_st = g_conv_stream;
    _ = std.c.pthread_mutex_unlock(&g_conv_stream_mu);
    if (conv_st.ctx != null) _ = mlx.mlx_synchronize(conv_st);
}

/// Returns retained `I8-H256-RF` / `I8-H64-RF` scratch banks for looped core layer `layer_idx`, building them lazily
/// on pass 0 without blocking sync and reusing them on passes 1..N. Caller must call `deinitBank` on both returned banks.
pub fn getOrBuildCoreScratch(
    layer_idx: u32,
    st: mlx.mlx_stream,
    pk_gu: *const MoeBank,
    pk_dn: *const MoeBank,
    hidden: c_int,
    inter: c_int,
) ![2]layers.I8Bank {
    if (layer_idx >= config.max_layers) return Error.InvalidHint8MoeScratch;
    const gu_ctx: usize = @intFromPtr(pk_gu.w.ctx);
    const dn_ctx: usize = @intFromPtr(pk_dn.w.ctx);
    {
        _ = std.c.pthread_mutex_lock(&g_core_scratch_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_core_scratch_mu);
        const slot = &g_core_scratch[layer_idx];
        if (slot.valid and slot.gu_w_ctx == gu_ctx and slot.dn_w_ctx == dn_ctx) {
            var r_gu = try retainBank(slot.gu_i8);
            errdefer deinitBank(&r_gu);
            const r_dn = try retainBank(slot.dn_i8);
            return .{ r_gu, r_dn };
        }
    }

    var new_gu = try convertRfLazy(st, pk_gu, hidden, rf_gu_h);
    errdefer deinitBank(&new_gu);
    var new_dn = try convertRfLazy(st, pk_dn, inter, rf_dn_h);
    errdefer deinitBank(&new_dn);
    var gu_keep = try retainArr(pk_gu.w);
    errdefer if (gu_keep.ctx != null) {
        _ = mlx.mlx_array_free(gu_keep);
    };
    var dn_keep = try retainArr(pk_dn.w);
    errdefer if (dn_keep.ctx != null) {
        _ = mlx.mlx_array_free(dn_keep);
    };

    _ = std.c.pthread_mutex_lock(&g_core_scratch_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_core_scratch_mu);
    const slot = &g_core_scratch[layer_idx];
    if (slot.valid and slot.gu_w_ctx == gu_ctx and slot.dn_w_ctx == dn_ctx) {
        deinitBank(&new_gu);
        deinitBank(&new_dn);
        _ = mlx.mlx_array_free(gu_keep);
        gu_keep = .{};
        _ = mlx.mlx_array_free(dn_keep);
        dn_keep = .{};
        var r_gu = try retainBank(slot.gu_i8);
        errdefer deinitBank(&r_gu);
        const r_dn = try retainBank(slot.dn_i8);
        return .{ r_gu, r_dn };
    }
    // The slot's bytes count against the serving plan's scratch item: the loop core's, or another layer's.
    const item: load_plan.Item = if (scratchLooped(layer_idx)) .core_scratch else .noncore_scratch;
    const bytes = bankBytes(new_gu) + bankBytes(new_dn);
    slot.deinit();
    if (load_plan.admit(item, bytes)) |why| {
        log.err("[inkling2_hint8] layer {d}'s expert scratch refused: {s}\n", .{ layer_idx, why });
        return Error.Hint8ScratchPastPlan;
    }
    var admitted = true;
    errdefer if (admitted) load_plan.released(item, bytes);
    var ret_gu = try retainBank(new_gu);
    errdefer deinitBank(&ret_gu);
    const ret_dn = try retainBank(new_dn);
    admitted = false;
    slot.* = .{
        .valid = true,
        .item = item,
        .bytes = bytes,
        .gu_w_ctx = gu_ctx,
        .dn_w_ctx = dn_ctx,
        .gu_w_ref = gu_keep,
        .dn_w_ref = dn_keep,
        .gu_i8 = new_gu,
        .dn_i8 = new_dn,
    };
    return .{ ret_gu, ret_dn };
}

/// An int8 bank's bytes: its codes and its f32 row scales.
fn bankBytes(b: layers.I8Bank) u64 {
    return mlx.mlx_array_size(b.q) + 4 * mlx.mlx_array_size(b.s);
}

/// Whether the serving plan holds layer `layer_idx` as a looped core layer (its scratch the core item).
fn scratchLooped(layer_idx: u32) bool {
    const p = if (load_plan.serving) |*sp| sp else return true;
    return layer_idx < p.n_layers and p.layers[layer_idx].looped;
}

/// A prompt chunk's int8 copies of a non-core layer's packed banks for one call (scope `all` with no resident scratch):
/// counted against the serving plan's non-core scratch item until `dropNoncoreScratch`.
pub fn buildNoncoreScratch(st: mlx.mlx_stream, pk_gu: *const MoeBank, pk_dn: *const MoeBank, hidden: c_int, inter: c_int) ![2]layers.I8Bank {
    var gu = try convertRfLazy(st, pk_gu, hidden, rf_gu_h);
    errdefer deinitBank(&gu);
    var dn = try convertRfLazy(st, pk_dn, inter, rf_dn_h);
    errdefer deinitBank(&dn);
    if (load_plan.admit(.noncore_scratch, bankBytes(gu) + bankBytes(dn))) |why| {
        log.err("[inkling2_hint8] a non-core expert scratch refused: {s}\n", .{why});
        return Error.Hint8ScratchPastPlan;
    }
    return .{ gu, dn };
}

/// The call's non-core scratch is done: its bytes released, its banks freed.
pub fn dropNoncoreScratch(banks: *[2]layers.I8Bank) void {
    load_plan.released(.noncore_scratch, bankBytes(banks[0]) + bankBytes(banks[1]));
    deinitBank(&banks[0]);
    deinitBank(&banks[1]);
}

/// Returns true if looped core layer `layer_idx` already has valid retained scratch banks built.
pub fn hasCoreScratch(layer_idx: u32) bool {
    if (layer_idx >= config.max_layers) return false;
    _ = std.c.pthread_mutex_lock(&g_core_scratch_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_core_scratch_mu);
    return g_core_scratch[layer_idx].valid;
}

/// Releases any cached loop-core scratch bank for `layer_idx`.
pub fn releaseCoreScratchLayer(layer_idx: u32) void {
    if (layer_idx >= config.max_layers) return;
    _ = std.c.pthread_mutex_lock(&g_core_scratch_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_core_scratch_mu);
    g_core_scratch[layer_idx].deinit();
}

/// Frees all cached loop-core scratch banks. Returns `true` if at least one slot was active.
pub fn freeCoreScratch() bool {
    syncConvStream();
    _ = std.c.pthread_mutex_lock(&g_core_scratch_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_core_scratch_mu);
    var freed = false;
    for (&g_core_scratch) |*slot| {
        if (slot.valid) freed = true;
        slot.deinit();
    }
    return freed;
}

/// Enqueues lazy NVFP4 -> `I8-H*-RF` core scratch conversion for `layer_idx` onto the secondary GPU stream
/// without blocking the caller, populating `g_core_scratch[layer_idx]` so Pass 0 reuses it without XNU stall.
pub fn prebuildCoreScratchLayer(
    main_st: mlx.mlx_stream,
    cfg: *const Config,
    L: *const Layer,
    layer_idx: u32,
    rows: c_int,
    dt: Dtype,
) void {
    if (!mlx.streamIsGpu(main_st)) return;
    if (!takesRfScratch(.prompt, rows, cfg, L, layer_idx, dt)) return;
    if (hasCoreScratch(layer_idx)) return;
    const pk = L.packedExperts() orelse return;
    const conv_st = getConvStream(main_st);
    var banks = getOrBuildCoreScratch(
        layer_idx,
        conv_st,
        pk.gate_up,
        pk.down,
        @intCast(cfg.hidden_size),
        @intCast(cfg.moe_intermediate_size),
    ) catch return;
    defer {
        deinitBank(&banks[0]);
        deinitBank(&banks[1]);
    }
    ops.asyncMany(&.{ banks[0].q, banks[0].s, banks[1].q, banks[1].s }) catch {};
}

/// Enqueues core scratch conversion for `[from_layer, to_layer)` on the secondary GPU stream.
pub fn prebuildCoreScratchRange(
    main_st: mlx.mlx_stream,
    cfg: *const Config,
    all: []const Layer,
    from_layer: u32,
    to_layer: u32,
    rows: c_int,
    dt: Dtype,
) void {
    if (!mlx.streamIsGpu(main_st) or from_layer >= to_layer) return;
    const end = @min(to_layer, @as(u32, @intCast(all.len)));
    var l = from_layer;
    while (l < end) : (l += 1) {
        prebuildCoreScratchLayer(main_st, cfg, &all[l], l, rows, dt);
    }
}

/// Materializes core/eligible scratch layers `[from_layer, to_layer)` one layer at a time,
/// syncing `conv_st` and clearing the MLX allocator cache after each layer to bound peak memory.
pub fn prebuildCoreScratchRangeSync(
    main_st: mlx.mlx_stream,
    cfg: *const Config,
    all: []const Layer,
    from_layer: u32,
    to_layer: u32,
    rows: c_int,
    dt: Dtype,
) void {
    if (!mlx.streamIsGpu(main_st) or from_layer >= to_layer) return;
    const end = @min(to_layer, @as(u32, @intCast(all.len)));
    var l = from_layer;
    while (l < end) : (l += 1) {
        prebuildCoreScratchLayer(main_st, cfg, &all[l], l, rows, dt);
        syncConvStream();
        _ = mlx.mlx_clear_cache();
    }
}

fn convertRfDenseFallback(o: *Owned, st: mlx.mlx_stream, bank: *const MoeBank, k: c_int, h_rot: c_int) !layers.I8Bank {
    if ((h_rot != 64 and h_rot != 128 and h_rot != 256) or k < h_rot or @rem(k, h_rot) != 0) {
        return Error.Hint8RfUnsupportedBank;
    }
    const sh = ops.shape(bank.w);
    const n_exp = sh[0];
    const n_out = sh[1];
    const fmt: turbonax.w8a8_block_f64.Format = .{ .h = @intCast(h_rot), .scale = .row };
    var gr = Graph.init(gpa, st);
    defer gr.deinit();
    var w_f32 = if (bank.s.ctx == null)
        try gr.astype(bank.w, .float32)
    else blk_deq: {
        const sc = if (bank.qp.mode == .affine and ops.dtype(bank.s) != .float32) try gr.astype(bank.s, .float32) else bank.s;
        const bi = if (bank.qp.mode == .affine and bank.b.ctx != null and ops.dtype(bank.b) != .float32) try gr.astype(bank.b, .float32) else bank.b;
        break :blk_deq try gr.call(mlx.mlx_dequantize, .{
            bank.w,
            sc,
            bi,
            mlx.mlx_optional_int.some(@intCast(bank.qp.group_size)),
            mlx.mlx_optional_int.some(@intCast(bank.qp.bits)),
            bank.qp.mode.cstr(),
            Array{},
            mlx.mlx_optional_dtype{ .value = .float32, .has_value = true },
        });
    };
    w_f32 = try gr.contiguous(try gr.reshape(w_f32, &.{ n_exp * n_out, k }));
    const qr = try turbonax.quantizeI8(w_f32, fmt, .w, st);
    const q3 = try gr.reshape(try gr.adopt(qr.q), &.{ n_exp, n_out, k });
    const s2 = try gr.reshape(try gr.adopt(qr.s), &.{ n_exp, n_out });
    try ops.evalMany(&.{ q3, s2 });
    const eq = gr.escape(q3);
    var q_owned = false;
    errdefer {
        if (!q_owned) _ = mlx.mlx_array_free(eq);
    }
    const es = gr.escape(s2);
    var s_owned = false;
    errdefer {
        if (!s_owned) _ = mlx.mlx_array_free(es);
    }
    try o.own(eq);
    q_owned = true;
    try o.own(es);
    s_owned = true;
    return .{ .q = eq, .s = es };
}

pub fn convertRf(o: *Owned, st: mlx.mlx_stream, bank: *const MoeBank, k: c_int, h_rot: c_int) !layers.I8Bank {
    if (bank.s.ctx != null and bank.qp.mode == .nvfp4 and bank.qp.bits == 4 and bank.qp.group_size == 16 and bank.b.ctx == null) {
        return convertRfPacked(o, st, bank, k, h_rot, .nvfp4);
    }
    if (bank.s.ctx != null and bank.qp.mode == .mxfp8 and bank.qp.bits == 8 and bank.qp.group_size == 32) {
        return convertRfPacked(o, st, bank, k, h_rot, .mxfp8);
    }
    if (bank.s.ctx != null and bank.qp.mode == .affine and bank.qp.bits == 8 and bank.qp.group_size >= 16) {
        const rr: usize = @intCast(@divExact(h_rot, 32));
        if (@rem(@as(usize, @intCast(k)), bank.qp.group_size) == 0 and @rem(bank.qp.group_size, rr) == 0) {
            return convertRfPacked(o, st, bank, k, h_rot, .affine8);
        }
    }
    return convertRfDenseFallback(o, st, bank, k, h_rot);
}

/// Every layer's int8 RF copies (`PF_INT8` level 2, which `pf_int8.Plan` decided): banks `refusal` passes at the
/// shapes the tiles take; anything else keeps the packed path and is named in the log. Fails where it built more
/// than the bill holds (`copyBytes`).
pub fn loadCopies(o: *Owned, st: mlx.mlx_stream, cfg: *const Config, all: []Layer, level: u32) !void {
    if (!takesShapes(cfg.hidden_size, cfg.moe_intermediate_size)) {
        log.info("[inkling2] PF_INT8 level {d}: the expert shapes are off the int8 tiles; the packed experts serve\n", .{level});
        return;
    }
    const t0 = nowUs();
    const hidden: c_int = @intCast(cfg.hidden_size);
    const inter: c_int = @intCast(cfg.moe_intermediate_size);
    var bytes: u64 = 0;
    var done: u32 = 0;
    for (all) |*L| {
        const pk = L.packedExperts() orelse continue;
        if (refusal(pk.gate_up) orelse refusal(pk.down)) |why| {
            log.info("[inkling2] PF_INT8 level {d}: a layer keeps its packed experts: {s}\n", .{ level, why });
            continue;
        }
        const gu_i8 = try convertRf(o, st, pk.gate_up, hidden, rf_gu_h);
        const dn_i8 = try convertRf(o, st, pk.down, inter, rf_dn_h);
        L.experts = .{ .pf_int8_dual = .{
            .gate_up = pk.gate_up.*,
            .down = pk.down.*,
            .gate_up_i8 = gu_i8,
            .down_i8 = dn_i8,
            .rf = true,
            .gu_h = rf_gu_h,
            .dn_h = rf_dn_h,
        } };
        for ([_]Array{ gu_i8.q, dn_i8.q }) |x| bytes += mlx.mlx_array_size(x);
        for ([_]Array{ gu_i8.s, dn_i8.s }) |x| bytes += 4 * mlx.mlx_array_size(x);
        done += 1;
    }
    if (bytes > copyBytes(cfg)) {
        log.err("[inkling2] PF_INT8 level {d}: built {d} bytes of int8 expert copies, past the {d} the bill holds\n", .{ level, bytes, copyBytes(cfg) });
        return error.Inkling2Int8OverBill;
    }
    log.info("[inkling2] PF_INT8 level {d} built at load: routed experts (RF), {d} int8 banks ({d} of {d} layers), {d:.2} GB, {d:.0} ms\n", .{ level, 2 * done, done, all.len, @as(f64, @floatFromInt(bytes)) / 1e9, @as(f64, @floatFromInt(nowUs() - t0)) / 1000 });
}

const nowUs = @import("../compat/io_util.zig").nowUs;

/// Whether a forward's MLP input takes the int8 path: a prompt chunk past the packed kernels' rows, a float16 or
/// bfloat16 stream, a layer holding int8 copies (none exist with the switch off).
pub fn takes(ld: kernels.Load, rows: c_int, L: *const Layer, dt: Dtype) bool {
    return ld == .prompt and rows > kernels.packed_rows and L.i8Experts() != null and (dt == .bfloat16 or dt == .float16);
}

/// The norm rows of a prompt's one stream `y` with no router (`kernels.normRows`) and their int8 tail: { X, XQ `[S, D]`
/// int8, XS `[S]` f32 }, XQ and XS empty where no tail ran (the experts then quantize X; a tail the pipeline refuses is
/// recorded on MOE, at every such launch). The phase and rows come from the forward's record (STREAM_ROW's gate: a
/// prompt chunk past 32 rows on NAX); `ld` is kept for the callers' signature.
pub fn normRows(g: *Graph, ld: kernels.Load, cfg: *const Config, eps: Array, y: Array, nw: Array, dt: Dtype) ![3]Array {
    _ = ld;
    const rows = ops.shape(y)[1];
    const d: c_int = @intCast(cfg.hidden_size);
    var out: [2]Array = .{ .{}, .{} };
    const x = (try kernels.normRows(g, cfg, eps, y, .{ nw, nw, nw }, 1, dt, null, null, .{ .out = &out, .copy = .experts }, null))[0];
    if (out[0].ctx == null) return .{ x, .{}, .{} };
    return .{ x, try g.reshape(out[0], &.{ rows, d }), try g.reshape(out[1], &.{rows}) };
}

pub fn preferredGuBm(pairs: c_int) c_int {
    const gm = guModeNow(pairs);
    return switch (gm) {
        .map0_128_sg8, .map0_128_sg16, .map0_128_bn256_sg8, .map0_128_bn256_sg16 => 128,
        .map1_16_sg4 => 16,
        .map1_32_sg4 => 32,
        else => 64,
    };
}

/// A prompt chunk's experts on int8: the gate_up over the MLP input's copy `xq` `[S, hidden]`, `xs` read through
/// `token` (each sorted pair's row), with its soft-capped SwiGLU under `caps` in its epilogue, then the down:
/// `[N, 1, hidden]` in `dt`, in the order of the sorted pairs `sel` (what MLX's gather leaves for `pickSum`).
pub fn run(g: *Graph, L: *const Layer, cfg: *const Config, xq: Array, xs: Array, token: Array, sel: Array, caps: Array, dt: Dtype) !Array {
    return runWithTiles(g, L, cfg, xq, xs, token, sel, caps, dt, null);
}

pub fn runWithTiles(g: *Graph, L: *const Layer, cfg: *const Config, xq: Array, xs: Array, token: Array, sel: Array, caps: Array, dt: Dtype, precomputed_tiles: ?kernels.ExpertTiles) !Array {
    const i8_exp = L.i8Experts() orelse return error.Inkling2UnsupportedLayout;
    return (try runRfWithBanksWithTiles(g, L, cfg, i8_exp.gate_up.*, i8_exp.down.*, xq, xs, token, sel, caps, dt, precomputed_tiles))[2];
}

/// Pre-gathers `xq` `[S, K]` and `xs` `[S]` along `map` `[N]` u32 with explicit v2 `mode` (`0` = legacy, `1` = 8 rows/TG, `2` = 4 rows/TG, `3` = TG=256 8 rows/TG).
pub fn gatherXqWith(g: *Graph, xq: Array, xs: Array, map: Array, k: c_int, mode: u32) ![2]Array {
    const n = ops.shape(map)[0];
    if (mode != 0 and k == 2304) {
        const tg: c_int = if (mode == 3) 256 else 288;
        const r_tg: c_int = if (mode == 2) 4 else 8;
        const n_tg = @divTrunc(n + r_tg - 1, r_tg);
        const k_mode: c_int = switch (mode) {
            2 => 2,
            3 => 3,
            else => 1,
        };
        return kernels.launchGrid(g, &gather_xq_v2_kernel, &.{ xq, xs, map }, 2, .{
            .{ .shape = &.{ n, k }, .dtype = .int8 },
            .{ .shape = &.{n}, .dtype = .float32 },
        }, .{ n_tg * tg, 1, 1 }, .{ tg, 1, 1 }, &.{
            .{ "K", .{ .int = k } },
            .{ "MODE", .{ .int = k_mode } },
        });
    }
    const n_tg = @divTrunc(n + 7, 8);
    return kernels.launchGrid(g, &gather_xq_kernel, &.{ xq, xs, map }, 2, .{
        .{ .shape = &.{ n, k }, .dtype = .int8 },
        .{ .shape = &.{n}, .dtype = .float32 },
    }, .{ n_tg * 256, 1, 1 }, .{ 256, 1, 1 }, &.{
        .{ "K", .{ .int = k } },
    });
}

/// Pre-gathers `xq` `[S, K]` and `xs` `[S]` along `map` `[N]` u32 so `gate_up_rf_kernel` runs with `MAP = 0`: by
/// MOE_GATHER_V2's kernel when its handle is taken (a prompt chunk, gate_up K 2304), else the legacy gather.
pub fn gatherXq(g: *Graph, xq: Array, xs: Array, map: Array, k: c_int) ![2]Array {
    if (registry.take(.MOE_GATHER_V2)) |lv| {
        if (k == 2304) return gatherXqWith(g, xq, xs, map, k, lv.u());
        lv.refused("the gate_up K is not 2304");
    }
    return gatherXqWith(g, xq, xs, map, k, 0);
}

/// Rescales `I8-H64-B64F` intermediate `{ yq [N, K] i8, ys [N, K/64] f32 }` to row-scaled `I8-H64-RF`
/// with explicit `mode` (`0` = legacy, `3` = v3 128-thread, `4` = v3 256-thread, `5` = v3 256-thread half4).
pub fn b64ToRfWith(g: *Graph, yq: Array, ys: Array, k: c_int, mode: u32) ![2]Array {
    const n = ops.shape(yq)[0];
    if (k == 1152 and mode >= 3 and mode <= 5) {
        const kern: *const Kernel = if (mode == 5) &b64_to_rf_v3_half4_kernel else &b64_to_rf_v3_kernel;
        const nsg: c_int = if (mode >= 4) 8 else 4;
        const rows_tg: c_int = nsg * 4;
        const nt: c_int = nsg * 32;
        const n_tg = @divTrunc(n + rows_tg - 1, rows_tg);
        return kernels.launchGrid(g, kern, &.{ yq, ys }, 2, .{
            .{ .shape = &.{ n, k }, .dtype = .int8 },
            .{ .shape = &.{n}, .dtype = .float32 },
        }, .{ n_tg * nt, 1, 1 }, .{ nt, 1, 1 }, &.{
            .{ "K", .{ .int = k } },
            .{ "NSG", .{ .int = nsg } },
        });
    }
    const n_tg = @divTrunc(n + 31, 32);
    return kernels.launchGrid(g, &b64_to_rf_kernel, &.{ yq, ys }, 2, .{
        .{ .shape = &.{ n, k }, .dtype = .int8 },
        .{ .shape = &.{n}, .dtype = .float32 },
    }, .{ n_tg * 256, 1, 1 }, .{ 256, 1, 1 }, &.{
        .{ "K", .{ .int = k } },
    });
}

/// Rescales `I8-H64-B64F` intermediate `{ yq [N, K] i8, ys [N, K/64] f32 }` to row-scaled `I8-H64-RF`
/// `{ yq_rf [N, K] i8, ys_rf [N] f32 }` so `down_rf_1pass_kernel` runs in one `dynamic_extent` NAX pass.
pub fn b64ToRf(g: *Graph, yq: Array, ys: Array, k: c_int) ![2]Array {
    if (registry.take(.MOE_B64_V2)) |lv| {
        if (k == 1152) return b64ToRfWith(g, yq, ys, k, lv.u());
        lv.refused("the down K is not 1152");
    }
    return b64ToRfWith(g, yq, ys, k, 0);
}

/// Computes `(grid, tg)` for `h8_rf_gqmm.metal` with optional N-strip swizzle width `swz`.
pub fn rfGrid(n_tiles: c_int, max_tiles: c_int, nsg: c_int, swz: c_int) [3]c_int {
    if (swz <= 0) return .{ 32 * n_tiles, nsg * max_tiles, 1 };
    var eff_swz = swz;
    while (eff_swz > 1 and @rem(n_tiles, eff_swz) != 0) eff_swz -= 1;
    return .{ 32 * max_tiles * eff_swz, nsg * @divExact(n_tiles, eff_swz), 1 };
}

/// The grid swizzle: `setting` (a fixed row, MOE_GU_SWZ or MOE_DN_SWZ; -1 = auto: `default_swz` where it divides the
/// tiles), 0 = none, else the value where it divides `n_tiles`; a value that does not divide them serves none (a
/// schedule: the output is the same).
fn selectMoeSwz(setting: i32, n_tiles: c_int, default_swz: c_int) c_int {
    if (setting >= 0) {
        if (setting == 0) return 0;
        if (@rem(n_tiles, setting) == 0) return setting;
        return 0;
    }
    return if (default_swz > 0 and @rem(n_tiles, default_swz) == 0) default_swz else 0;
}

/// The gate_up's output and the down's tiles, from `runRfGateUpStage`.
const RfGateUpPrep = struct {
    act_b64: [2]Array,
    tiles_dn: kernels.ExpertTiles,
    map: Array,
    bm_dn: c_int,
    bn_dn: c_int,
    nsg_dn: c_int,
};

fn runRfGateUpStage(
    g: *Graph,
    L: *const Layer,
    cfg: *const Config,
    gu_i8: layers.I8Bank,
    xq: Array,
    xs: Array,
    token: Array,
    sel: Array,
    caps: Array,
    gu_mode: GuMode,
    down_mode: DownMode,
    precomputed_tiles: ?kernels.ExpertTiles,
) !RfGateUpPrep {
    const hidden: c_int = @intCast(cfg.hidden_size);
    const inter: c_int = @intCast(cfg.moe_intermediate_size);
    const n = ops.shape(sel)[0];
    const bm_gu: c_int = switch (gu_mode) {
        .map1_16_sg4 => 16,
        .map1_32_sg4 => 32,
        .map1_64, .map1_64_sg4, .map1_64_bn256_sg8, .map1_64_bn256_sg4, .map0_64, .map0_64_sg4, .map0_64_bn256_sg8, .map0_64_bn256_sg4 => 64,
        .map0_128_sg8, .map0_128_sg16, .map0_128_bn256_sg8, .map0_128_bn256_sg16 => 128,
    };
    const bn_gu_want: c_int = switch (gu_mode) {
        .map1_64_bn256_sg8, .map1_64_bn256_sg4, .map0_64_bn256_sg8, .map0_64_bn256_sg4, .map0_128_bn256_sg8, .map0_128_bn256_sg16 => 256,
        else => 128,
    };
    const bn_gu: c_int = if (bn_gu_want == 256 and @rem(2 * inter, 256) == 0) 256 else 128;
    const nsg_gu: c_int = switch (gu_mode) {
        .map1_16_sg4, .map1_32_sg4, .map1_64_sg4, .map1_64_bn256_sg4, .map0_64_sg4, .map0_64_bn256_sg4 => 4,
        .map1_64, .map1_64_bn256_sg8, .map0_64, .map0_64_bn256_sg8, .map0_128_sg8, .map0_128_bn256_sg8 => 8,
        .map0_128_sg16, .map0_128_bn256_sg16 => 16,
    };
    const map_gu: c_int = if (gu_mode == .map1_16_sg4 or gu_mode == .map1_32_sg4 or gu_mode == .map1_64 or gu_mode == .map1_64_sg4 or gu_mode == .map1_64_bn256_sg8 or gu_mode == .map1_64_bn256_sg4) 1 else 0;
    const bm_dn: c_int = switch (down_mode) {
        .rf_16_sg4 => 16,
        .rf_32_sg4 => 32,
        .rf_128_sg4, .rf_128_sg8, .rf_128_bn256_sg16 => 128,
        else => 64,
    };
    const bn_dn_want: c_int = if (down_mode == .rf_64_bn256_sg8 or down_mode == .rf_64_bn256_sg4 or down_mode == .rf_128_bn256_sg16) 256 else 128;
    const bn_dn: c_int = if (bn_dn_want == 256 and @rem(hidden, 256) == 0) 256 else 128;
    const nsg_dn: c_int = switch (down_mode) {
        .rf_16_sg4, .rf_32_sg4, .rf_64_sg4, .rf_64_bn256_sg4, .rf_128_sg4 => 4,
        .rf_128_bn256_sg16 => 16,
        else => 8,
    };
    const prof_opt = kernels.active_prof;
    const t_tile0 = if (prof_opt != null) kernels.ForwardProfile.nowNs() else 0;
    const banks = ops.shape(gu_i8.q)[0];
    const tiles_gu = if (precomputed_tiles) |pt| (if (pt.bm == bm_gu) pt else try kernels.tileScan(g, sel, cfg.num_experts, bm_gu)) else try kernels.tileScan(g, sel, cfg.num_experts, bm_gu);
    const tiles_dn = if (bm_dn == bm_gu) tiles_gu else if (precomputed_tiles) |pt| (if (pt.bm == bm_dn) pt else try kernels.tileScan(g, sel, cfg.num_experts, bm_dn)) else try kernels.tileScan(g, sel, cfg.num_experts, bm_dn);
    const map = if (ops.dtype(token) == .uint32) try g.contiguous(token) else try g.contiguous(try g.astype(token, .uint32));
    const aux = if (L.gate_up_aux.ctx != null) L.gate_up_aux else blk_aux: {
        const per = if (L.gate_up_scale.ctx != null) try g.reshape(try g.astype(L.gate_up_scale, .float32), &.{banks}) else try g.ones(&.{banks}, .float32);
        break :blk_aux try g.contiguous(try g.concat(&.{ try g.astype(caps, .float32), per }, 0));
    };
    if (prof_opt) |prof| {
        kernels.ForwardProfile.syncEval(&.{ tiles_gu.tiles, tiles_gu.count, tiles_dn.tiles, tiles_dn.count, map, aux });
        prof.moe_rf_tile_ns += kernels.ForwardProfile.nowNs() - t_tile0;
    }

    var gu_xq = xq;
    var gu_xs = xs;
    var gu_rmap = map;
    if (map_gu == 0) {
        const t_g0 = if (prof_opt != null) kernels.ForwardProfile.nowNs() else 0;
        const gathered = try gatherXq(g, xq, xs, map, hidden);
        gu_xq = gathered[0];
        gu_xs = gathered[1];
        gu_rmap = tiles_gu.count;
        if (prof_opt) |prof| {
            kernels.ForwardProfile.syncEval(&.{ gu_xq, gu_xs });
            prof.moe_rf_gather_ns += kernels.ForwardProfile.nowNs() - t_g0;
        }
    }

    const t_gu0 = if (prof_opt != null) kernels.ForwardProfile.nowNs() else 0;
    const n_tiles_gu = @divExact(2 * inter, bn_gu);
    const def_swz_gu: c_int = if (bn_gu == 256 and map_gu == 0) n_tiles_gu else if (bn_gu == 128 and nsg_gu == 4 and map_gu == 0) 6 else 0;
    const swz_gu = selectMoeSwz(registry.fixed(.MOE_GU_SWZ), n_tiles_gu, def_swz_gu);
    const act_b64 = try kernels.launchGrid(g, &gate_up_rf_kernel, &.{ gu_xq, gu_xs, gu_i8.q, gu_i8.s, tiles_gu.tiles, tiles_gu.count, gu_rmap, aux }, 2, .{
        .{ .shape = &.{ n, inter }, .dtype = .int8 },
        .{ .shape = &.{ n, @divExact(inter, dn_group) }, .dtype = .float32 },
    }, rfGrid(n_tiles_gu, tiles_gu.max_tiles, nsg_gu, swz_gu), .{ 32, nsg_gu, 1 }, &.{
        .{ "K", .{ .int = hidden } }, .{ "N", .{ .int = 2 * inter } }, .{ "BM", .{ .int = bm_gu } }, .{ "BN", .{ .int = bn_gu } }, .{ "MAP", .{ .int = map_gu } }, .{ "NSG", .{ .int = nsg_gu } }, .{ "SWZ", .{ .int = swz_gu } },
    });
    if (prof_opt) |prof| {
        kernels.ForwardProfile.syncEval(&.{ act_b64[0], act_b64[1] });
        prof.moe_rf_gu_ns += kernels.ForwardProfile.nowNs() - t_gu0;
    }
    return .{ .act_b64 = act_b64, .tiles_dn = tiles_dn, .map = map, .bm_dn = bm_dn, .bn_dn = bn_dn, .nsg_dn = nsg_dn };
}

pub fn runRfWithBanksFull(
    g: *Graph,
    L: *const Layer,
    cfg: *const Config,
    gu_i8: layers.I8Bank,
    dn_i8: layers.I8Bank,
    xq: Array,
    xs: Array,
    token: Array,
    sel: Array,
    caps: Array,
    dt: Dtype,
    gu_mode: GuMode,
    down_mode: DownMode,
) ![3]Array {
    return runRfWithBanksFullWithTiles(g, L, cfg, gu_i8, dn_i8, xq, xs, token, sel, caps, dt, gu_mode, down_mode, null);
}

pub fn runRfWithBanksFullWithTiles(
    g: *Graph,
    L: *const Layer,
    cfg: *const Config,
    gu_i8: layers.I8Bank,
    dn_i8: layers.I8Bank,
    xq: Array,
    xs: Array,
    token: Array,
    sel: Array,
    caps: Array,
    dt: Dtype,
    gu_mode: GuMode,
    down_mode: DownMode,
    precomputed_tiles: ?kernels.ExpertTiles,
) ![3]Array {
    const hidden: c_int = @intCast(cfg.hidden_size);
    const inter: c_int = @intCast(cfg.moe_intermediate_size);
    const n = ops.shape(sel)[0];
    const prof_opt = kernels.active_prof;
    const prep = try runRfGateUpStage(g, L, cfg, gu_i8, xq, xs, token, sel, caps, gu_mode, down_mode, precomputed_tiles);

    const n_tiles_dn = @divExact(hidden, prep.bn_dn);
    const def_swz_dn: c_int = if (prep.bn_dn == 128 and prep.nsg_dn == 4) 6 else 0;
    const swz_dn = selectMoeSwz(registry.fixed(.MOE_DN_SWZ), n_tiles_dn, def_swz_dn);
    const t_b640 = if (prof_opt != null) kernels.ForwardProfile.nowNs() else 0;
    const act_rf = try b64ToRf(g, prep.act_b64[0], prep.act_b64[1], inter);
    if (prof_opt) |prof| {
        kernels.ForwardProfile.syncEval(&.{ act_rf[0], act_rf[1] });
        prof.moe_rf_b64_ns += kernels.ForwardProfile.nowNs() - t_b640;
    }
    const t_dn0 = if (prof_opt != null) kernels.ForwardProfile.nowNs() else 0;
    const out_dn = try kernels.launchGrid(g, &down_rf_1pass_kernel, &.{ act_rf[0], act_rf[1], dn_i8.q, dn_i8.s, prep.tiles_dn.tiles, prep.tiles_dn.count, prep.tiles_dn.count, caps }, 1, .{
        .{ .shape = &.{ n, 1, hidden }, .dtype = dt },
    }, rfGrid(n_tiles_dn, prep.tiles_dn.max_tiles, prep.nsg_dn, swz_dn), .{ 32, prep.nsg_dn, 1 }, &.{
        .{ "T", .{ .dtype = dt } }, .{ "K", .{ .int = inter } }, .{ "N", .{ .int = hidden } }, .{ "BM", .{ .int = prep.bm_dn } }, .{ "BN", .{ .int = prep.bn_dn } }, .{ "MAP", .{ .int = 0 } }, .{ "NSG", .{ .int = prep.nsg_dn } }, .{ "SWZ", .{ .int = swz_dn } },
    });
    if (prof_opt) |prof| {
        kernels.ForwardProfile.syncEval(&.{out_dn[0]});
        prof.moe_rf_dn_ns += kernels.ForwardProfile.nowNs() - t_dn0;
    }
    return .{ prep.act_b64[0], prep.act_b64[1], out_dn[0] };
}

/// The served experts over explicit banks `{ gu_i8, dn_i8 }`: the gate_up's mode from the pair count and the
/// settings (`guModeNow`), and the down at MOE_DOWN_MODE's tile (`downModeNow`: `rf_64_sg4` at auto).
pub fn runRfWithBanksWithTiles(
    g: *Graph,
    L: *const Layer,
    cfg: *const Config,
    gu_i8: layers.I8Bank,
    dn_i8: layers.I8Bank,
    xq: Array,
    xs: Array,
    token: Array,
    sel: Array,
    caps: Array,
    dt: Dtype,
    precomputed_tiles: ?kernels.ExpertTiles,
) ![3]Array {
    return runRfWithBanksFullWithTiles(g, L, cfg, gu_i8, dn_i8, xq, xs, token, sel, caps, dt, guModeNow(ops.shape(sel)[0]), downModeNow(), precomputed_tiles);
}

/// The served down tile: MOE_DOWN_MODE's value when taken (its launch records it: the down kernel's owners), else
/// `rf_64_sg4`. Each value is mapped by its row's own codes.
fn downModeNow() DownMode {
    const lv = registry.take(.MOE_DOWN_MODE) orelse return .rf_64_sg4;
    return switch (lv.v) {
        0 => .rf_64_sg4,
        1 => .rf_64_sg8,
        2 => .rf_64_bn256_sg8,
        3 => .rf_128_sg8,
        else => std.debug.panic("experts_i8: MOE_DOWN_MODE resolved to {d}, not a value of its row", .{lv.v}),
    };
}

/// A concurrent step's experts over explicit banks (MOE_CONC_I8): the gate_up and the down at the step's tile height
/// `bm` (16 or 32: `map1_16_sg4`/`rf_16_sg4`, `map1_32_sg4`/`rf_32_sg4`), else as `runRfWithBanksWithTiles`.
pub fn runConcRfWithBanksTiles(
    g: *Graph,
    L: *const Layer,
    cfg: *const Config,
    gu_i8: layers.I8Bank,
    dn_i8: layers.I8Bank,
    xq: Array,
    xs: Array,
    token: Array,
    sel: Array,
    caps: Array,
    dt: Dtype,
    bm: c_int,
    precomputed_tiles: ?kernels.ExpertTiles,
) ![3]Array {
    if (bm == 16) return runRfWithBanksFullWithTiles(g, L, cfg, gu_i8, dn_i8, xq, xs, token, sel, caps, dt, .map1_16_sg4, .rf_16_sg4, precomputed_tiles);
    if (bm == 32) return runRfWithBanksFullWithTiles(g, L, cfg, gu_i8, dn_i8, xq, xs, token, sel, caps, dt, .map1_32_sg4, .rf_32_sg4, precomputed_tiles);
    return runRfWithBanksWithTiles(g, L, cfg, gu_i8, dn_i8, xq, xs, token, sel, caps, dt, precomputed_tiles);
}

/// The served experts over the layer's own banks, with the gate_up output and the down output (the test hook).
pub fn runRf(g: *Graph, L: *const Layer, cfg: *const Config, xq: Array, xs: Array, token: Array, sel: Array, caps: Array, dt: Dtype) ![3]Array {
    const i8_exp = L.i8Experts() orelse return error.Inkling2UnsupportedLayout;
    return runRfWithBanksWithTiles(g, L, cfg, i8_exp.gate_up.*, i8_exp.down.*, xq, xs, token, sel, caps, dt, null);
}

// ---- tests ----

const testing = std.testing;

/// Inkling 2 Mini's expert shapes; 16 experts keep the host references small, their rows a chunk's (about 512).
const t_hidden: c_int = 2304;
const t_inter: c_int = 1152;
const t_experts: c_int = 16;
const t_tokens: c_int = 1024;
const t_top: c_int = 8;
const caps_host = [4]f32{ 1.0 / 4.0, 4.0, 1.0 / 25.0, 25.0 };

fn skipUnlessNax() !void {
    mlx.installErrorHandler();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !verifyQmmNaxAvailable()) return error.SkipZigTest;
}

fn hostArray(data: anytype, shape: []const c_int, dt: mlx.mlx_dtype) mlx.mlx_array {
    return mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), dt);
}

/// `x` evaluated as f32 on the host; the values live as long as `g`.
fn hostF32(g: *Graph, x: Array) ![]const f32 {
    const f = try g.astype(x, .float32);
    try ops.eval(f);
    return (mlx.mlx_array_data_float32(f) orelse return error.NoData)[0..mlx.mlx_array_size(f)];
}

fn softSwiglu(gate: f64, up: f64) f64 {
    const capped = (std.math.tanh(gate * caps_host[0]) * caps_host[1]) * (std.math.tanh(up * caps_host[2]) * caps_host[3]);
    return capped / (1.0 + @exp(-gate));
}

/// The routed pairs both GEMM tests serve: sorted expert ids, each pair's token, and the GPU arrays for them.
const Route = struct {
    ids: []u32,
    map: []u32,
    sel: Array,
    token: Array,

    fn make(a: std.mem.Allocator, g: *Graph) !Route {
        const n: usize = @intCast(t_tokens * t_top);
        const ids = try a.alloc(u32, n);
        grouped.reference.routing(ids, @intCast(t_experts));
        const map = try a.alloc(u32, n);
        for (map, 0..) |*v, i| v.* = @intCast((i * 73 + 11) % @as(usize, @intCast(t_tokens)));
        return .{
            .ids = ids,
            .map = map,
            .sel = try g.adopt(hostArray(ids, &.{t_tokens * t_top}, .uint32)),
            .token = try g.adopt(hostArray(map, &.{t_tokens * t_top}, .uint32)),
        };
    }
};

fn testConfig() Config {
    var c: Config = undefined;
    c.hidden_size = @intCast(t_hidden);
    c.moe_intermediate_size = @intCast(t_inter);
    c.num_experts = @intCast(t_experts);
    c.gate_softcap = 4.0;
    c.up_softcap = 25.0;
    c.route_scale = 1.0;
    return c;
}

/// A random NVFP4 bank `[E, n, k]` (MLX's quantize of normal values at `sd`): { words, scales }.
fn nvfp4Bank(g: *Graph, shape: [3]c_int, sd: f32, seed: u64) ![2]Array {
    const key = try g.call(mlx.mlx_random_key, .{seed});
    const wf = try g.call(mlx.mlx_random_normal, .{ &shape, 3, .bfloat16, 0, sd, key });
    var q = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q);
    try mlx.check(mlx.mlx_quantize(&q, wf, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{}, g.s));
    var w = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&w, q, 0));
    var sc = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&sc, q, 1));
    return .{ try g.adopt(w), try g.adopt(sc) };
}

/// l2 distance of `got` from `want` over `want`'s l2, and the largest |difference| over `want`'s largest |value|.
fn relative(got: []const f64, want: []const f64) [2]f64 {
    var d2: f64 = 0;
    var w2: f64 = 0;
    var dm: f64 = 0;
    var wm: f64 = 0;
    for (got, want) |x, y| {
        d2 += (x - y) * (x - y);
        w2 += y * y;
        dm = @max(dm, @abs(x - y));
        wm = @max(wm, @abs(y));
    }
    return .{ @sqrt(d2 / w2), dm / wm };
}

// Bar: level 2's RF expert bill is every layer's gate_up and down RF copies at Inkling 2 Mini's shapes (24.52 GB), and 0 at
// shapes the tiles do not take.
test "mlx-free: experts_i8: the copies' bill is every layer's two banks at the release's shapes" {
    var c = testConfig();
    c.num_experts = 128;
    c.num_hidden_layers = 24;
    try testing.expectEqual(@as(u64, 24_517_804_032), copyBytes(&c));
    c.moe_intermediate_size = 1000;
    try testing.expectEqual(@as(u64, 0), copyBytes(&c));
}

test "mlx-free: experts_i8 gate_up mode, scratch scope, and V2 modes read the resolved settings" {
    defer registry.testReset();
    const scope = registry.testScope();
    defer scope.end();
    try testing.expectEqual(GuMode.map1_64, selectGuMode(2048, -1, -1));
    try testing.expectEqual(GuMode.map0_64_bn256_sg8, selectGuMode(8192, -1, -1));
    try testing.expectEqual(GuMode.map0_64_bn256_sg8, selectGuMode(65536, -1, -1));
    try testing.expectEqual(GuMode.map1_64, selectGuMode(8192, 64, -1));
    try testing.expectEqual(GuMode.map0_128_sg16, selectGuMode(2048, -1, @intFromEnum(GuMode.map0_128_sg16)));
    try testing.expectEqual(GuMode.map0_64_sg4, selectGuMode(8192, -1, @intFromEnum(GuMode.map0_64_sg4)));
    // Every code maps to the enum value of the same position (the explicit switch, not a cast).
    for (std.enums.values(GuMode), 0..) |want, code| try testing.expectEqual(want, selectGuMode(2048, -1, @intCast(code)));
    // The registry's MOE_GU_MODE spellings are GuMode's names, in its order.
    for (std.enums.values(GuMode)) |m| {
        try testing.expectEqual(@as(?i32, @intFromEnum(m)), registry.parseValue(registry.Id.MOE_GU_MODE, @tagName(m), null));
    }
    // MOE_GATHER_V2 is taken on a prompt chunk only, MOE_B64_V2 on any forward (map rows MOE_GATHER_V2, MOE_B64_V2).
    registry.testInt(.MOE_GATHER_V2, 3);
    registry.testInt(.MOE_B64_V2, 5);
    var prompt: registry.Fwd = .{ .phase = .prompt, .rows = 4096 };
    const prev = registry.enter(&prompt);
    defer registry.leave(prev);
    try testing.expectEqual(@as(?i32, 3), if (registry.take(.MOE_GATHER_V2)) |lv| lv.v else null);
    try testing.expectEqual(@as(?i32, 5), if (registry.take(.MOE_B64_V2)) |lv| lv.v else null);
    var step: registry.Fwd = .{ .phase = .step, .rows = 8 };
    _ = registry.enter(&step);
    try testing.expect(registry.take(.MOE_GATHER_V2) == null);
    try testing.expect(registry.take(.MOE_B64_V2) != null);
    _ = registry.enter(&prompt);
    // No load serving: no scratch is taken.
    try testing.expect(load_plan.serving == null);

    var c_loop = testConfig();
    c_loop.core_start = 8;
    c_loop.core_end = 20;
    c_loop.passes = 3;
    try testing.expect(!isLoopedCoreLayer(&c_loop, 7));
    try testing.expect(isLoopedCoreLayer(&c_loop, 8));
    try testing.expect(isLoopedCoreLayer(&c_loop, 19));
    try testing.expect(!isLoopedCoreLayer(&c_loop, 20));
    c_loop.passes = 1;
    try testing.expect(!isLoopedCoreLayer(&c_loop, 8));

    try testing.expect(!freeCoreScratch());
    releaseCoreScratchLayer(0);
    releaseCoreScratchLayer(config.max_layers + 1);
}

// Bar: the experts on int8 (the norm rows' int8 tail, the NVFP4 banks converted to RF) stay within 0.03 relative l2 of
// the f64 product, under the default modes and under the int8 preset's (MOE_GU_MODE=map0_64_sg4, MOE_GATHER_V2=3,
// MOE_B64_V2=5). The tail's codes are w8a8's quantize of the rows bit for bit (`kernels` "expectTwin").
test "gpu-h8: experts_i8 RF chain (norm rows' int8 tail, NVFP4 banks) under the default and the int8 preset's modes" {
    try kernels.gpuTestStart();
    try skipUnlessNax();
    const scope = registry.testScope();
    defer scope.end();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const st = mlx.gpuStream();
    var g = Graph.init(gpa, st);
    defer g.deinit();

    const hid: usize = @intCast(t_hidden);
    const inter: usize = @intCast(t_inter);
    const route = try Route.make(a, &g);
    const gu = try nvfp4Bank(&g, .{ t_experts, 2 * t_inter, t_hidden }, 0.02, 0x91);
    const dw = try nvfp4Bank(&g, .{ t_experts, t_hidden, t_inter }, 0.03, 0x92);
    var own = Owned{};
    defer own.release();
    const gu_bank: MoeBank = .{ .w = gu[0], .s = gu[1], .qp = .{ .bits = 4, .group_size = 16, .mode = .nvfp4 } };
    const dn_bank: MoeBank = .{ .w = dw[0], .s = dw[1], .qp = .{ .bits = 4, .group_size = 16, .mode = .nvfp4 } };
    var L: Layer = undefined;
    L.gate_up_aux = .{};
    L.gate_up_scale = .{};
    L.experts = .{ .hint8_rf = .{
        .gate_up = try convertRf(&own, st, &gu_bank, t_hidden, rf_gu_h),
        .down = try convertRf(&own, st, &dn_bank, t_inter, rf_dn_h),
        .gu_h = rf_gu_h,
        .dn_h = rf_dn_h,
    } };
    const cfg = testConfig();
    const caps = try g.adopt(hostArray(@as([]const f32, &caps_host), &.{4}, .float32));

    const key = try g.call(mlx.mlx_random_key, .{0x93});
    const y_raw = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 1, t_tokens, t_hidden }, 3, .float32, 0, 1, key });
    const nw = try g.astype(try g.addScalar(try g.call(mlx.mlx_random_normal, .{ &[_]c_int{t_hidden}, 1, .float32, 0, 0.1, key }), 1.0), .bfloat16);
    const eps = try g.fromSlice(f32, &.{1e-6}, &.{1});
    // The norm's and the expert levers' gates read a prompt chunk's facts (STREAM_ROW's row kernel past 32 rows, which
    // carries the int8 tail; MOE_GATHER_V2 is a prompt's): the norm and the expert calls run in a prompt forward of
    // these rows (a lever with a per-call gate is taken only in a forward).
    var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(t_tokens) };
    const prev_fwd = registry.enter(&fwd);
    errdefer registry.leave(prev_fwd);
    const norm_o = try normRows(&g, .prompt, &cfg, eps, y_raw, nw, .bfloat16);
    if (norm_o[1].ctx == null) return error.TestUnexpectedResult;
    const xb = try hostF32(&g, norm_o[0]);
    const y_default = try hostF32(&g, (try runRf(&g, &L, &cfg, norm_o[1], norm_o[2], route.token, route.sel, caps, .bfloat16))[2]);
    registry.testSet(.MOE_GU_MODE, "map0_64_sg4");
    registry.testInt(.MOE_GATHER_V2, 3);
    registry.testInt(.MOE_B64_V2, 5);
    const y_preset = try hostF32(&g, (try runRf(&g, &L, &cfg, norm_o[1], norm_o[2], route.token, route.sel, caps, .bfloat16))[2]);
    registry.leave(prev_fwd);

    const deq = struct {
        fn of(gg: *Graph, w: Array, sc: Array) ![]const f32 {
            return hostF32(gg, try gg.call(mlx.mlx_dequantize, .{ w, sc, Array{}, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", Array{}, mlx.mlx_optional_dtype{ .value = .float32, .has_value = true } }));
        }
    };
    const wg = try deq.of(&g, gu[0], gu[1]);
    const wd = try deq.of(&g, dw[0], dw[1]);
    const picked = try grouped.reference.samples(a, route.ids);
    const ref = try a.alloc(f64, picked.len * hid);
    const got_default = try a.alloc(f64, picked.len * hid);
    const got_preset = try a.alloc(f64, picked.len * hid);
    const act = try a.alloc(f64, inter);
    for (picked, 0..) |r, pi| {
        const e_idx: usize = route.ids[r];
        const x = xb[@as(usize, route.map[r]) * hid ..][0..hid];
        for (0..inter) |idx| {
            var gv_sum: f64 = 0;
            var uv_sum: f64 = 0;
            const rg = wg[(e_idx * 2 * inter + 2 * idx) * hid ..][0..hid];
            const ru = wg[(e_idx * 2 * inter + 2 * idx + 1) * hid ..][0..hid];
            for (x, rg, ru) |xv1, gv, uv| {
                gv_sum += @as(f64, xv1) * gv;
                uv_sum += @as(f64, xv1) * uv;
            }
            act[idx] = softSwiglu(gv_sum, uv_sum);
        }
        for (0..hid) |col| {
            var yv: f64 = 0;
            for (act, wd[(e_idx * hid + col) * inter ..][0..inter]) |av, wv| yv += av * wv;
            ref[pi * hid + col] = yv;
            got_default[pi * hid + col] = y_default[r * hid + col];
            got_preset[pi * hid + col] = y_preset[r * hid + col];
        }
    }
    const d_default = relative(got_default, ref);
    const d_preset = relative(got_preset, ref);
    std.debug.print("[inkling2 experts_i8] RF chain NVFP4 {d} pairs: default l2 {d:.4} max {d:.4}, int8 preset modes l2 {d:.4} max {d:.4}\n", .{ picked.len, d_default[0], d_default[1], d_preset[0], d_preset[1] });
    try testing.expect(d_default[0] <= 0.03);
    try testing.expect(d_preset[0] <= 0.03);
}

fn refSoftSwigluRow(a: std.mem.Allocator, x_row: []const f32, gu_exp: []const f32, inter: usize, hid: usize) ![]f64 {
    const act = try a.alloc(f64, inter);
    for (0..inter) |idx| {
        var gv: f64 = 0;
        var uv: f64 = 0;
        const rg = gu_exp[(2 * idx) * hid ..][0..hid];
        const ru = gu_exp[(2 * idx + 1) * hid ..][0..hid];
        for (x_row, rg, ru) |xv, gval, uval| {
            gv += @as(f64, xv) * gval;
            uv += @as(f64, xv) * uval;
        }
        act[idx] = softSwiglu(gv, uv);
    }
    return act;
}

test "gpu-h8: FMT=4 decode/verify (ups/downs and ups_grp/downs_grp I%256==128) parity" {
    try kernels.gpuTestStart();
    try skipUnlessNax();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const st = mlx.gpuStream();
    var g = Graph.init(gpa, st);
    defer g.deinit();

    const hid: c_int = 256;
    const inter: c_int = 192;
    const ne: c_int = 4;
    const top_k: c_int = 2;
    const key = try g.call(mlx.mlx_random_key, .{0x4f04});
    const gu_bf = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ ne, 2 * inter, hid }, 3, .bfloat16, 0, 0.05, key });
    const dn_bf = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ ne, hid, inter }, 3, .bfloat16, 0, 0.05, key });
    var own = Owned{};
    defer own.release();
    const gu_bank: MoeBank = .{ .w = gu_bf, .qp = .{ .bits = 16, .group_size = 0 } };
    const dn_bank: MoeBank = .{ .w = dn_bf, .qp = .{ .bits = 16, .group_size = 0 } };
    const gu_rf = try convertRf(&own, st, &gu_bank, hid, 256);
    const dn_rf = try convertRf(&own, st, &dn_bank, inter, 64);

    var L: Layer = undefined;
    L.experts = .{ .hint8_rf = .{ .gate_up = gu_rf, .down = dn_rf, .gu_h = 256, .dn_h = 64 } };
    L.gate_up_scale = .{};
    L.gate_up_aux = .{};
    L.down_scale = .{};
    L.router_bias = try g.zeros(&.{ne}, .float32);
    L.mlp_conv = try g.zeros(&.{ hid, 4, 1 }, .bfloat16);
    var cfg = testConfig();
    cfg.hidden_size = hid;
    cfg.moe_intermediate_size = inter;
    cfg.num_experts = ne;
    cfg.top_k = top_k;

    const gu_host = try hostF32(&g, gu_bf);
    const dn_host = try hostF32(&g, dn_bf);
    const caps = try g.adopt(hostArray(@as([]const f32, &caps_host), &.{4}, .float32));

    // (a) s = 1 ups + downs_kernel (FMT=4, fused in-register rotation)
    {
        const x = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 1, 1, hid }, 3, .bfloat16, 0, 1.0, key });
        const sc = try g.fromSlice(f32, &.{ 0.2, 0.9, 0.4, 0.8 }, &.{ 1, ne });
        const up = try kernels.ups(&g, &L, &cfg, x, .{ .scores = sc });
        const zero_st = try g.zeros(&.{ 1, 3, hid }, .float32);
        const zero_res = try g.zeros(&.{ 1, 1, hid }, .float32);
        const csc = try g.fromSlice(f32, &.{0.0}, &.{1});
        const sel = try g.reshape(up[1], &.{top_k});
        const dn = try kernels.launchGrid(&g, &kernels.downs_kernel, &.{ up[0], dn_rf.q, dn_rf.s, dn_rf.q, sel, up[2], up[2], zero_res, zero_st, L.mlp_conv, csc, zero_res, zero_res, zero_res }, 3, .{
            .{ .shape = &.{ 1, 1, hid }, .dtype = .bfloat16 },
            .{ .shape = &.{ 1, 1, hid }, .dtype = .bfloat16 },
            .{ .shape = &.{ 1, 3, hid }, .dtype = .float32 },
        }, .{ 32, top_k, hid }, .{ 32, top_k, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "WT", .{ .dtype = .bfloat16 } }, .{ "I", .{ .int = inter } },
            .{ "D", .{ .int = hid } },         .{ "GS", .{ .int = 64 } },           .{ "FMT", .{ .int = 4 } },
            .{ "ROWS", .{ .int = 1 } },         .{ "KSEL", .{ .int = top_k } },      .{ "KT", .{ .int = 4 } },
            .{ "BITS", .{ .int = 8 } },         .{ "S", .{ .dtype = .float32 } },    .{ "SCALED", .{ .int = 0 } },
            .{ "TAIL", .{ .int = 0 } },         .{ "ROT_H", .{ .int = 64 } },
        });
        const got = try hostF32(&g, dn[1]);
        const xh = try hostF32(&g, x);
        const picked = [_]usize{ 1, 3 };
        const den = 1.0 / (1.0 + @exp(-0.9)) + 1.0 / (1.0 + @exp(-0.8));
        const wts = [_]f64{ (1.0 / (1.0 + @exp(-0.9))) / den, (1.0 / (1.0 + @exp(-0.8))) / den };
        var ref_v = try a.alloc(f64, hid);
        @memset(ref_v, 0);
        const h_u: usize = @intCast(hid);
        const i_u: usize = @intCast(inter);
        for (picked, wts) |e_idx, wt| {
            const act = try refSoftSwigluRow(a, xh[0..h_u], gu_host[e_idx * 2 * i_u * h_u ..][0 .. 2 * i_u * h_u], i_u, h_u);
            for (0..h_u) |col| {
                var sum: f64 = 0;
                for (act, dn_host[(e_idx * h_u + col) * i_u ..][0..i_u]) |av, wv| sum += av * wv;
                ref_v[col] += sum * wt;
            }
        }
        var got64 = try a.alloc(f64, h_u);
        for (got, 0..) |v, idx| got64[idx] = v;
        const rel = relative(got64, ref_v);
        std.debug.print("[gpu-h8] FMT=4 ups+downs s=1 rel_l2={d:.4}\n", .{rel[0]});
        try testing.expect(rel[0] <= 0.025);
    }

    // (b) s = 8 ups_grp + downs_grp (FMT=4 fused rotation, I=192 exercises rem<=128 tail and cnt>=1 duplicate picks)
    {
        const s_rows: c_int = 8;
        const n_picks: c_int = s_rows * top_k;
        const x = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 1, s_rows, hid }, 3, .bfloat16, 0, 1.0, key });
        const picks_host = [_]u32{ 0, 1, 0, 2, 0, 3, 1, 2, 0, 1, 2, 3, 0, 2, 1, 3 };
        const sel = try g.fromSlice(u32, &picks_host, &.{n_picks});
        const grp = try kernels.groupPicks(&g, sel, ne);
        const max_tiles = ops.shape(grp[0])[0];
        const half_i = @divExact(inter, 2);
        const qtr_h = @divExact(hid, 4);
        const act = try kernels.launchGrid(&g, &kernels.ups_grp_kernel, &.{ x, gu_rf.q, gu_rf.s, gu_rf.q, grp[0], grp[1], grp[2], caps, caps }, 1, .{.{ .shape = &.{ n_picks, 1, inter }, .dtype = .bfloat16 }}, .{ 32 * max_tiles, half_i, 1 }, .{ 32, 4, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "K", .{ .int = hid } }, .{ "I", .{ .int = inter } },
            .{ "GS", .{ .int = 64 } },           .{ "FMT", .{ .int = 4 } },  .{ "BITS", .{ .int = 8 } },
            .{ "S", .{ .dtype = .float32 } },    .{ "SCALED", .{ .int = 0 } }, .{ "KSEL", .{ .int = top_k } },
            .{ "BM", .{ .int = 4 } },            .{ "ROT_H", .{ .int = 256 } }, .{ "SWAP_GRID", .{ .int = 0 } },
            .{ "FP4_FAST", .{ .int = 0 } },      .{ "SGS", .{ .int = 4 } },
        });
        const dn = try kernels.launchGrid(&g, &kernels.downs_grp_kernel, &.{ act[0], dn_rf.q, dn_rf.s, dn_rf.q, grp[0], grp[1], grp[2] }, 1, .{.{ .shape = &.{ n_picks, 1, hid }, .dtype = .bfloat16 }}, .{ 32 * max_tiles, qtr_h, 1 }, .{ 32, 4, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "I", .{ .int = inter } }, .{ "D", .{ .int = hid } },
            .{ "GS", .{ .int = 64 } },           .{ "FMT", .{ .int = 4 } },  .{ "BITS", .{ .int = 8 } },
            .{ "S", .{ .dtype = .float32 } },    .{ "BM", .{ .int = 4 } },    .{ "ROT_H", .{ .int = 64 } },
            .{ "SWAP_GRID", .{ .int = 0 } },     .{ "FP4_FAST", .{ .int = 0 } }, .{ "SGS", .{ .int = 4 } },
        });
        const got = try hostF32(&g, dn[0]);
        const xh = try hostF32(&g, x);
        const h_u: usize = @intCast(hid);
        const i_u: usize = @intCast(inter);
        const ref_v = try a.alloc(f64, @as(usize, @intCast(n_picks)) * h_u);
        const got64 = try a.alloc(f64, @as(usize, @intCast(n_picks)) * h_u);
        for (picks_host, 0..) |e_idx, pk| {
            const row_idx = pk / @as(usize, @intCast(top_k));
            const act_r = try refSoftSwigluRow(a, xh[row_idx * h_u ..][0..h_u], gu_host[e_idx * 2 * i_u * h_u ..][0 .. 2 * i_u * h_u], i_u, h_u);
            for (0..h_u) |col| {
                var sum: f64 = 0;
                for (act_r, dn_host[(e_idx * h_u + col) * i_u ..][0..i_u]) |av, wv| sum += av * wv;
                ref_v[pk * h_u + col] = sum;
                got64[pk * h_u + col] = got[pk * h_u + col];
            }
        }
        const rel = relative(got64, ref_v);
        std.debug.print("[gpu-h8] FMT=4 ups_grp+downs_grp s=8 I=192 rel_l2={d:.4}\n", .{rel[0]});
        try testing.expect(rel[0] <= 0.025);
    }

    // (c) I = 1152 (ROT_H = 128, Inkling-2 MoE width) exercising rem=128 tail across s=1 and s=8
    {
        const inter128: c_int = 1152;
        const gu128_bf = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ ne, 2 * inter128, hid }, 3, .bfloat16, 0, 0.05, key });
        const dn128_bf = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ ne, hid, inter128 }, 3, .bfloat16, 0, 0.05, key });
        const gu128_rf = try convertRf(&own, st, &.{ .w = gu128_bf, .qp = .{ .bits = 16, .group_size = 0 } }, hid, 256);
        const dn128_rf = try convertRf(&own, st, &.{ .w = dn128_bf, .qp = .{ .bits = 16, .group_size = 0 } }, inter128, 128);

        var L128 = L;
        L128.experts = .{ .hint8_rf = .{ .gate_up = gu128_rf, .down = dn128_rf, .gu_h = 256, .dn_h = 128 } };
        var cfg128 = cfg;
        cfg128.moe_intermediate_size = inter128;

        const gu128_host = try hostF32(&g, gu128_bf);
        const dn128_host = try hostF32(&g, dn128_bf);
        const h_u: usize = @intCast(hid);
        const i_u: usize = @intCast(inter128);

        // s = 1
        {
            const x = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 1, 1, hid }, 3, .bfloat16, 0, 1.0, key });
            const sc = try g.fromSlice(f32, &.{ 0.2, 0.9, 0.4, 0.8 }, &.{ 1, ne });
            const up = try kernels.ups(&g, &L128, &cfg128, x, .{ .scores = sc });
            const zero_st = try g.zeros(&.{ 1, 3, hid }, .float32);
            const zero_res = try g.zeros(&.{ 1, 1, hid }, .float32);
            const csc = try g.fromSlice(f32, &.{0.0}, &.{1});
            const sel = try g.reshape(up[1], &.{top_k});
            const dn = try kernels.launchGrid(&g, &kernels.downs_kernel, &.{ up[0], dn128_rf.q, dn128_rf.s, dn128_rf.q, sel, up[2], up[2], zero_res, zero_st, L128.mlp_conv, csc, zero_res, zero_res, zero_res }, 3, .{
                .{ .shape = &.{ 1, 1, hid }, .dtype = .bfloat16 },
                .{ .shape = &.{ 1, 1, hid }, .dtype = .bfloat16 },
                .{ .shape = &.{ 1, 3, hid }, .dtype = .float32 },
            }, .{ 32, top_k, hid }, .{ 32, top_k, 1 }, &.{
                .{ "T", .{ .dtype = .bfloat16 } }, .{ "WT", .{ .dtype = .bfloat16 } }, .{ "I", .{ .int = inter128 } },
                .{ "D", .{ .int = hid } },         .{ "GS", .{ .int = 64 } },           .{ "FMT", .{ .int = 4 } },
                .{ "ROWS", .{ .int = 1 } },         .{ "KSEL", .{ .int = top_k } },      .{ "KT", .{ .int = 4 } },
                .{ "BITS", .{ .int = 8 } },         .{ "S", .{ .dtype = .float32 } },    .{ "SCALED", .{ .int = 0 } },
                .{ "TAIL", .{ .int = 0 } },         .{ "ROT_H", .{ .int = 128 } },
            });
            const got = try hostF32(&g, dn[1]);
            const xh = try hostF32(&g, x);
            const picked = [_]usize{ 1, 3 };
            const den = 1.0 / (1.0 + @exp(-0.9)) + 1.0 / (1.0 + @exp(-0.8));
            const wts = [_]f64{ (1.0 / (1.0 + @exp(-0.9))) / den, (1.0 / (1.0 + @exp(-0.8))) / den };
            const ref_v = try a.alloc(f64, h_u);
            @memset(ref_v, 0);
            for (picked, wts) |e_idx, wt| {
                const act = try refSoftSwigluRow(a, xh[0..h_u], gu128_host[e_idx * 2 * i_u * h_u ..][0 .. 2 * i_u * h_u], i_u, h_u);
                for (0..h_u) |col| {
                    var sum: f64 = 0;
                    for (act, dn128_host[(e_idx * h_u + col) * i_u ..][0..i_u]) |av, wv| sum += av * wv;
                    ref_v[col] += sum * wt;
                }
            }
            const got64 = try a.alloc(f64, h_u);
            for (got, 0..) |v, idx| got64[idx] = v;
            const rel = relative(got64, ref_v);
            std.debug.print("[gpu-h8] FMT=4 ups+downs s=1 I=1152 (ROT_H=128) rel_l2={d:.4}\n", .{rel[0]});
            try testing.expect(rel[0] <= 0.025);
        }

        // s = 8
        {
            const s_rows: c_int = 8;
            const n_picks: c_int = s_rows * top_k;
            const x = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 1, s_rows, hid }, 3, .bfloat16, 0, 1.0, key });
            const picks_host = [_]u32{ 0, 1, 0, 2, 0, 3, 1, 2, 0, 1, 2, 3, 0, 2, 1, 3 };
            const sel = try g.fromSlice(u32, &picks_host, &.{n_picks});
            const grp = try kernels.groupPicks(&g, sel, ne);
            const max_tiles = ops.shape(grp[0])[0];
            const half_i = @divExact(inter128, 2);
            const qtr_h = @divExact(hid, 4);
            const act = try kernels.launchGrid(&g, &kernels.ups_grp_kernel, &.{ x, gu128_rf.q, gu128_rf.s, gu128_rf.q, grp[0], grp[1], grp[2], caps, caps }, 1, .{.{ .shape = &.{ n_picks, 1, inter128 }, .dtype = .bfloat16 }}, .{ 32 * max_tiles, half_i, 1 }, .{ 32, 4, 1 }, &.{
                .{ "T", .{ .dtype = .bfloat16 } }, .{ "K", .{ .int = hid } }, .{ "I", .{ .int = inter128 } },
                .{ "GS", .{ .int = 64 } },           .{ "FMT", .{ .int = 4 } },  .{ "BITS", .{ .int = 8 } },
                .{ "S", .{ .dtype = .float32 } },    .{ "SCALED", .{ .int = 0 } }, .{ "KSEL", .{ .int = top_k } },
                .{ "BM", .{ .int = 4 } },            .{ "ROT_H", .{ .int = 256 } }, .{ "SWAP_GRID", .{ .int = 0 } },
                .{ "FP4_FAST", .{ .int = 0 } },      .{ "SGS", .{ .int = 4 } },
            });
            const dn = try kernels.launchGrid(&g, &kernels.downs_grp_kernel, &.{ act[0], dn128_rf.q, dn128_rf.s, dn128_rf.q, grp[0], grp[1], grp[2] }, 1, .{.{ .shape = &.{ n_picks, 1, hid }, .dtype = .bfloat16 }}, .{ 32 * max_tiles, qtr_h, 1 }, .{ 32, 4, 1 }, &.{
                .{ "T", .{ .dtype = .bfloat16 } }, .{ "I", .{ .int = inter128 } }, .{ "D", .{ .int = hid } },
                .{ "GS", .{ .int = 64 } },           .{ "FMT", .{ .int = 4 } },     .{ "BITS", .{ .int = 8 } },
                .{ "S", .{ .dtype = .float32 } },    .{ "BM", .{ .int = 4 } },       .{ "ROT_H", .{ .int = 128 } },
                .{ "SWAP_GRID", .{ .int = 0 } },     .{ "FP4_FAST", .{ .int = 0 } }, .{ "SGS", .{ .int = 4 } },
            });
            const got = try hostF32(&g, dn[0]);
            const xh = try hostF32(&g, x);
            const ref_v = try a.alloc(f64, @as(usize, @intCast(n_picks)) * h_u);
            const got64 = try a.alloc(f64, @as(usize, @intCast(n_picks)) * h_u);
            for (picks_host, 0..) |e_idx, pk| {
                const row_idx = pk / @as(usize, @intCast(top_k));
                const act_r = try refSoftSwigluRow(a, xh[row_idx * h_u ..][0..h_u], gu128_host[e_idx * 2 * i_u * h_u ..][0 .. 2 * i_u * h_u], i_u, h_u);
                for (0..h_u) |col| {
                    var sum: f64 = 0;
                    for (act_r, dn128_host[(e_idx * h_u + col) * i_u ..][0..i_u]) |av, wv| sum += av * wv;
                    ref_v[pk * h_u + col] = sum;
                    got64[pk * h_u + col] = got[pk * h_u + col];
                }
            }
            const rel = relative(got64, ref_v);
            std.debug.print("[gpu-h8] FMT=4 ups_grp+downs_grp s=8 I=1152 (ROT_H=128) rel_l2={d:.4}\n", .{rel[0]});
            try testing.expect(rel[0] <= 0.025);
        }
    }
}

test "gpu-h8: gate_up_rf -> down_rf direct chain (BM=64, I=192) parity" {
    try kernels.gpuTestStart();
    try skipUnlessNax();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const st = mlx.gpuStream();
    var g = Graph.init(gpa, st);
    defer g.deinit();

    const hid: c_int = 256;
    const inter: c_int = 192;
    const ne: c_int = 4;
    const tokens: c_int = 128;
    const top_k: c_int = 2;
    const key = try g.call(mlx.mlx_random_key, .{0x64b1});
    const gu_bf = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ ne, 2 * inter, hid }, 3, .bfloat16, 0, 0.05, key });
    const dn_bf = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ ne, hid, inter }, 3, .bfloat16, 0, 0.05, key });
    var own = Owned{};
    defer own.release();
    const gu_rf = try convertRf(&own, st, &.{ .w = gu_bf, .qp = .{ .bits = 16, .group_size = 0 } }, hid, 256);
    const dn_rf = try convertRf(&own, st, &.{ .w = dn_bf, .qp = .{ .bits = 16, .group_size = 0 } }, inter, 64);

    var L: Layer = undefined;
    L.experts = .{ .hint8_rf = .{ .gate_up = gu_rf, .down = dn_rf, .gu_h = 256, .dn_h = 64 } };
    L.gate_up_scale = .{};
    L.gate_up_aux = .{};
    var cfg = testConfig();
    cfg.hidden_size = hid;
    cfg.moe_intermediate_size = inter;
    cfg.num_experts = ne;
    cfg.top_k = top_k;

    const x_bf = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ tokens, hid }, 2, .bfloat16, 0, 1.0, key });
    var act = try w8a8.quantize(x_bf, st);
    defer act.deinit();
    const n_pairs: usize = @intCast(tokens * top_k);
    const sel_host = try a.alloc(u32, n_pairs);
    const map_host = try a.alloc(u32, n_pairs);
    for (0..n_pairs) |idx| {
        sel_host[idx] = @intCast(idx / (n_pairs / @as(usize, @intCast(ne))));
        map_host[idx] = @intCast((idx * 7) % @as(usize, @intCast(tokens)));
    }
    const sel = try g.fromSlice(u32, sel_host, &.{@intCast(n_pairs)});
    const token = try g.fromSlice(u32, map_host, &.{@intCast(n_pairs)});
    const caps = try g.adopt(hostArray(@as([]const f32, &caps_host), &.{4}, .float32));

    const out = try runRf(&g, &L, &cfg, act.xq, act.xs, token, sel, caps, .bfloat16);
    const got = try hostF32(&g, out[2]);
    const xh = try hostF32(&g, x_bf);
    const gu_host = try hostF32(&g, gu_bf);
    const dn_host = try hostF32(&g, dn_bf);
    const h_u: usize = @intCast(hid);
    const i_u: usize = @intCast(inter);
    const ref_v = try a.alloc(f64, n_pairs * h_u);
    const got64 = try a.alloc(f64, n_pairs * h_u);
    for (0..n_pairs) |p| {
        const e_idx = sel_host[p];
        const t_idx = map_host[p];
        const act_r = try refSoftSwigluRow(a, xh[t_idx * h_u ..][0..h_u], gu_host[e_idx * 2 * i_u * h_u ..][0 .. 2 * i_u * h_u], i_u, h_u);
        for (0..h_u) |col| {
            var sum: f64 = 0;
            for (act_r, dn_host[(e_idx * h_u + col) * i_u ..][0..i_u]) |av, wv| sum += av * wv;
            ref_v[p * h_u + col] = sum;
            got64[p * h_u + col] = got[p * h_u + col];
        }
    }
    const rel = relative(got64, ref_v);
    std.debug.print("[gpu-h8] gate_up_rf -> down_rf (BM=64, I=192) rel_l2={d:.4}\n", .{rel[0]});
    try testing.expect(rel[0] <= 0.03);

    // Verify MAP=0 BM=128 (NSG=8 and NSG=16) and MAP=0 BM=64 match MAP=1 BM=64 within f32 tol,
    // and verify 1-pass dynamic_extent down_rf_1pass modes (rf_64_sg8, rf_64_sg4, rf_128_sg8) match exact ref.
    const gu_i8 = L.i8Experts().?.gate_up.*;
    const dn_i8 = L.i8Experts().?.down.*;
    const def_dm: DownMode = .rf_64_sg4;
    for ([_]GuMode{ .map1_64_sg4, .map0_64, .map0_64_sg4, .map0_128_sg8, .map0_128_sg16 }) |gm| {
        const m_out = try runRfWithBanksFull(&g, &L, &cfg, gu_i8, dn_i8, act.xq, act.xs, token, sel, caps, .bfloat16, gm, def_dm);
        const m_got = try hostF32(&g, m_out[2]);
        const m_got64 = try a.alloc(f64, n_pairs * h_u);
        for (m_got, 0..) |v, idx| {
            try testing.expect(std.math.isFinite(v));
            m_got64[idx] = v;
        }
        const m_rel = relative(m_got64, got64);
        std.debug.print("[gpu-h8] gate_up_rf {s} -> {s} vs map1_64 rel_l2={d:.6}\n", .{ @tagName(gm), @tagName(def_dm), m_rel[0] });
        try testing.expect(m_rel[0] <= 1e-4);
    }
    for ([_]DownMode{ .rf_64_sg8, .rf_64_sg4, .rf_128_sg8 }) |dm| {
        const d_out = try runRfWithBanksFull(&g, &L, &cfg, gu_i8, dn_i8, act.xq, act.xs, token, sel, caps, .bfloat16, .map1_64, dm);
        const d_got = try hostF32(&g, d_out[2]);
        const d_got64 = try a.alloc(f64, n_pairs * h_u);
        for (d_got, 0..) |v, idx| {
            try testing.expect(std.math.isFinite(v));
            d_got64[idx] = v;
        }
        const d_rel = relative(d_got64, ref_v);
        std.debug.print("[gpu-h8] gate_up_rf map1_64 -> {s} rel_l2={d:.4}\n", .{ @tagName(dm), d_rel[0] });
        try testing.expect(d_rel[0] <= 0.03);
    }
    // A concurrent step's tiles (MOE_CONC_I8: 16 and 32 rows) against the prompt's 64-row tiles at the same SIMD
    // groups: the same int32 sums and epilogue, so within 1e-4 of them, and within the f64 bar.
    const base = try runRfWithBanksFull(&g, &L, &cfg, gu_i8, dn_i8, act.xq, act.xs, token, sel, caps, .bfloat16, .map1_64_sg4, .rf_64_sg4);
    const base_got = try hostF32(&g, base[2]);
    const base64 = try a.alloc(f64, n_pairs * h_u);
    for (base_got, 0..) |v, idx| base64[idx] = v;
    for ([_]struct { gm: GuMode, dm: DownMode }{ .{ .gm = .map1_16_sg4, .dm = .rf_16_sg4 }, .{ .gm = .map1_32_sg4, .dm = .rf_32_sg4 } }) |cm| {
        const c_out = try runRfWithBanksFull(&g, &L, &cfg, gu_i8, dn_i8, act.xq, act.xs, token, sel, caps, .bfloat16, cm.gm, cm.dm);
        const c_got = try hostF32(&g, c_out[2]);
        const c_got64 = try a.alloc(f64, n_pairs * h_u);
        for (c_got, 0..) |v, idx| {
            try testing.expect(std.math.isFinite(v));
            c_got64[idx] = v;
        }
        try testing.expect(relative(c_got64, base64)[0] <= 1e-4);
        try testing.expect(relative(c_got64, ref_v)[0] <= 0.03);
    }
}

test "gpu-h8: gate_up_rf -> down_rf BN=256 (H=256, I=256) parity" {
    try kernels.gpuTestStart();
    try skipUnlessNax();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const st = mlx.gpuStream();
    var g = Graph.init(gpa, st);
    defer g.deinit();

    const hid: c_int = 256;
    const inter: c_int = 256;
    const ne: c_int = 4;
    const tokens: c_int = 128;
    const top_k: c_int = 2;
    const key = try g.call(mlx.mlx_random_key, .{0x64b2});
    const gu_bf = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ ne, 2 * inter, hid }, 3, .bfloat16, 0, 0.05, key });
    const dn_bf = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ ne, hid, inter }, 3, .bfloat16, 0, 0.05, key });
    var own = Owned{};
    defer own.release();
    const gu_rf = try convertRf(&own, st, &.{ .w = gu_bf, .qp = .{ .bits = 16, .group_size = 0 } }, hid, 256);
    const dn_rf = try convertRf(&own, st, &.{ .w = dn_bf, .qp = .{ .bits = 16, .group_size = 0 } }, inter, 64);

    var L: Layer = undefined;
    L.experts = .{ .hint8_rf = .{ .gate_up = gu_rf, .down = dn_rf, .gu_h = 256, .dn_h = 64 } };
    L.gate_up_scale = .{};
    L.gate_up_aux = .{};
    var cfg = testConfig();
    cfg.hidden_size = hid;
    cfg.moe_intermediate_size = inter;
    cfg.num_experts = ne;
    cfg.top_k = top_k;

    const x_bf = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ tokens, hid }, 2, .bfloat16, 0, 1.0, key });
    var act = try w8a8.quantize(x_bf, st);
    defer act.deinit();
    const n_pairs: usize = @intCast(tokens * top_k);
    const sel_host = try a.alloc(u32, n_pairs);
    const map_host = try a.alloc(u32, n_pairs);
    for (0..n_pairs) |idx| {
        sel_host[idx] = @intCast(idx / (n_pairs / @as(usize, @intCast(ne))));
        map_host[idx] = @intCast((idx * 7) % @as(usize, @intCast(tokens)));
    }
    const sel = try g.fromSlice(u32, sel_host, &.{@intCast(n_pairs)});
    const token = try g.fromSlice(u32, map_host, &.{@intCast(n_pairs)});
    const caps = try g.adopt(hostArray(@as([]const f32, &caps_host), &.{4}, .float32));

    const xh = try hostF32(&g, x_bf);
    const gu_host = try hostF32(&g, gu_bf);
    const dn_host = try hostF32(&g, dn_bf);
    const h_u: usize = @intCast(hid);
    const i_u: usize = @intCast(inter);
    const ref_v = try a.alloc(f64, n_pairs * h_u);
    for (0..n_pairs) |p| {
        const e_idx = sel_host[p];
        const t_idx = map_host[p];
        const act_r = try refSoftSwigluRow(a, xh[t_idx * h_u ..][0..h_u], gu_host[e_idx * 2 * i_u * h_u ..][0 .. 2 * i_u * h_u], i_u, h_u);
        for (0..h_u) |col| {
            var sum: f64 = 0;
            for (act_r, dn_host[(e_idx * h_u + col) * i_u ..][0..i_u]) |av, wv| sum += av * wv;
            ref_v[p * h_u + col] = sum;
        }
    }

    const cases = [_]struct { gm: GuMode, dm: DownMode }{
        .{ .gm = .map1_64_bn256_sg8, .dm = .rf_64_bn256_sg8 },
        .{ .gm = .map1_64_bn256_sg4, .dm = .rf_64_bn256_sg4 },
        .{ .gm = .map0_64_bn256_sg8, .dm = .rf_64_bn256_sg8 },
        .{ .gm = .map0_64_bn256_sg4, .dm = .rf_64_sg4 },
        .{ .gm = .map0_128_bn256_sg16, .dm = .rf_128_bn256_sg16 },
        .{ .gm = .map0_128_bn256_sg16, .dm = .rf_64_sg4 },
    };
    for (cases) |cs| {
        const out = try runRfWithBanksFull(&g, &L, &cfg, gu_rf, dn_rf, act.xq, act.xs, token, sel, caps, .bfloat16, cs.gm, cs.dm);
        const got = try hostF32(&g, out[2]);
        const got64 = try a.alloc(f64, n_pairs * h_u);
        for (got, 0..) |v, idx| {
            try testing.expect(std.math.isFinite(v));
            got64[idx] = v;
        }
        const rel = relative(got64, ref_v);
        std.debug.print("[gpu-h8] BN=256 {s} -> {s} rel_l2={d:.4}\n", .{ @tagName(cs.gm), @tagName(cs.dm), rel[0] });
        try testing.expect(rel[0] <= 0.03);
    }
}

test "gpu-h8: pickSumTiled bit-exact parity vs legacy sum_kernel (non-multiple S=131)" {
    try kernels.gpuTestStart();
    try skipUnlessNax();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const st = mlx.gpuStream();
    var g = Graph.init(gpa, st);
    defer g.deinit();

    const s: c_int = 131;
    const d: c_int = 2304;
    const tk: c_int = 8;
    const kt: c_int = 4;
    const e_cnt: c_int = 128;
    const n_pairs: usize = @intCast(s * tk);
    const sw = 2 * 1024 + d;

    const key = try g.call(mlx.mlx_random_key, .{0x7102});
    const dn = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ s * tk, 1, d }, 3, .bfloat16, 0, 0.25, key });
    const scale = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{e_cnt}, 1, .float32, 0, 0.5, key });
    const wts = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 1, s, tk }, 3, .float32, 0, 0.125, key });
    const res = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 1, s, d }, 3, .float32, 0, 0.3, key });
    const conv_st = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 1, kt - 1, sw }, 3, .float32, 0, 0.2, key });
    const mw = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ d, kt, 1 }, 3, .bfloat16, 0, 0.4, key });
    const pr = try g.fromSlice(f32, &.{0.5}, &.{1});
    const par = try g.zeros(&.{1}, .int32);

    const idx_host = try a.alloc(u32, n_pairs);
    const inv_host = try a.alloc(u32, n_pairs);
    for (0..n_pairs) |p| {
        idx_host[p] = @intCast((p * 17) % @as(usize, @intCast(e_cnt)));
        inv_host[p] = @intCast((p * 37) % n_pairs);
    }
    const idx = try g.fromSlice(u32, idx_host, &.{@intCast(n_pairs)});
    const inv = try g.fromSlice(u32, inv_host, &.{@intCast(n_pairs)});
    const out_shape: kernels.Out = .{ .shape = &.{ 1, s, d }, .dtype = .bfloat16 };

    for ([_]c_int{ 13, 29 }) |s_tile| {
        for ([_]bool{ true, false }) |scaled| {
            const legacy = try kernels.launch(&g, &kernels.sum_kernel, &.{ dn, idx, inv, scale, wts, res, conv_st, mw, pr, par }, 2, .{ out_shape, out_shape }, s * @divExact(d, 4), 64, &.{
                .{ "T", .{ .dtype = .bfloat16 } }, .{ "WT", .{ .dtype = .bfloat16 } }, .{ "K", .{ .int = tk } }, .{ "KT", .{ .int = kt } }, .{ "SCALED", .{ .int = @intFromBool(scaled) } }, .{ "TREE", .{ .int = 0 } }, .{ "VEC4", .{ .int = 1 } },
            });
            const tiled = try kernels.pickSumTiledWith(&g, dn, idx, inv, scale, wts, res, conv_st, mw, pr, tk, scaled, s_tile);

            const ref_h = try hostF32(&g, legacy[0]);
            const got_h = try hostF32(&g, tiled[0]);
            const ref_x = try hostF32(&g, legacy[1]);
            const got_x = try hostF32(&g, tiled[1]);
            var max_h: f32 = 0;
            var max_x: f32 = 0;
            for (ref_h, got_h) |r, v| max_h = @max(max_h, @abs(r - v));
            for (ref_x, got_x) |r, v| max_x = @max(max_x, @abs(r - v));
            std.debug.print("[gpu-h8] pickSumTiled (s_tile={d}, scaled={}) bit-exact vs sum_kernel: max_hout={e:.2} max_xm={e:.2}\n", .{ s_tile, scaled, max_h, max_x });
            try testing.expectEqual(@as(f32, 0.0), max_h);
            try testing.expectEqual(@as(f32, 0.0), max_x);
        }
    }
}

/// f32 rounded to bf16, nearest even (finite values).
fn bf16Rne(x: f32) f32 {
    const b: u32 = @bitCast(x);
    return @bitCast((b +% (0x7FFF + ((b >> 16) & 1))) & 0xFFFF0000);
}

/// An NVFP4 source's per-expert multiplier in the standard's order (Expert multiplier): (amax × (u / den)) × (1 / u).
fn testMultiplier(e: usize) f32 {
    const u: f32 = 6.0 * 448.0;
    const amax: f32 = 2.0 + 0.37 * @as(f32, @floatFromInt(e));
    const den: f32 = 5.0 + 1.3 * @as(f32, @floatFromInt(e));
    return (amax * (u / den)) * (1.0 / u);
}

// The standard's W8A8 down row: y = T(fold) in the down, then f32(y) × g_e before the pick-weight sum. With pick
// weights of 1 the combine's order is fixed (each pick's product rounds once, then the add), so the host emulates the
// XM output exactly.
test "gpu-h8: expert multiplier: the prompt combine multiplies the down's T-rounded rows by g before the pick sum, bit for bit" {
    try kernels.gpuTestStart();
    try skipUnlessNax();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const st = mlx.gpuStream();
    var g = Graph.init(gpa, st);
    defer g.deinit();

    const s: c_int = 8;
    const d: c_int = 256;
    const tk: c_int = 4;
    const kt: c_int = 4;
    const e_cnt: c_int = 16;
    const n_pairs: usize = @intCast(s * tk);
    const key = try g.call(mlx.mlx_random_key, .{0x6e01});
    const dn = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ s * tk, 1, d }, 3, .bfloat16, 0, 0.25, key });
    const g_host = try a.alloc(f32, @intCast(e_cnt));
    for (g_host, 0..) |*v, i| v.* = testMultiplier(i);
    const scale = try g.fromSlice(f32, g_host, &.{e_cnt});
    const ones_w = try a.alloc(f32, n_pairs);
    @memset(ones_w, 1.0);
    const wts = try g.fromSlice(f32, ones_w, &.{ 1, s, tk });
    const res = try g.zeros(&.{ 1, s, d }, .float32);
    const conv_st = try g.zeros(&.{ 1, kt - 1, d }, .float32);
    const mw = try g.zeros(&.{ d, kt, 1 }, .bfloat16);
    const pr = try g.fromSlice(f32, &.{0.5}, &.{1});
    const par = try g.zeros(&.{1}, .int32);
    const idx_host = try a.alloc(u32, n_pairs);
    const inv_host = try a.alloc(u32, n_pairs);
    for (0..n_pairs) |p| {
        idx_host[p] = @intCast((p * 5) % @as(usize, @intCast(e_cnt)));
        inv_host[p] = @intCast((p * 37) % n_pairs);
    }
    const idx = try g.fromSlice(u32, idx_host, &.{@intCast(n_pairs)});
    const inv = try g.fromSlice(u32, inv_host, &.{@intCast(n_pairs)});
    const out_shape: kernels.Out = .{ .shape = &.{ 1, s, d }, .dtype = .bfloat16 };
    const got = try kernels.launch(&g, &kernels.sum_kernel, &.{ dn, idx, inv, scale, wts, res, conv_st, mw, pr, par }, 2, .{ out_shape, out_shape }, s * @divExact(d, 4), 64, &.{
        .{ "T", .{ .dtype = .bfloat16 } }, .{ "WT", .{ .dtype = .bfloat16 } }, .{ "K", .{ .int = tk } }, .{ "KT", .{ .int = kt } }, .{ "SCALED", .{ .int = 1 } }, .{ "TREE", .{ .int = 0 } }, .{ "VEC4", .{ .int = 1 } },
    });
    const xm = try hostF32(&g, got[1]);
    const dnh = try hostF32(&g, dn);
    const d_u: usize = @intCast(d);
    const tk_u: usize = @intCast(tk);
    var bad: usize = 0;
    for (0..@intCast(s)) |r| for (0..d_u) |c| {
        var x: f32 = 0;
        for (0..tk_u) |k| {
            const at = inv_host[r * tk_u + k];
            x += dnh[at * d_u + c] * g_host[idx_host[at]];
        }
        if (@as(u32, @bitCast(bf16Rne(x))) != @as(u32, @bitCast(xm[r * d_u + c]))) bad += 1;
    };
    std.debug.print("[gpu-h8] expert multiplier, the down's g in the combine: {d} of {d} XM values differ from T(sum f32(y) x g)\n", .{ bad, @as(usize, @intCast(s)) * d_u });
    try testing.expectEqual(@as(usize, 0), bad);
}

// The standard's W8A8 gate_up row: ws_eff = f32(ws × g_e), then the RF fold. (1) The kernel's multiplier (AUX) equals
// stored scales folded with g, bit for bit, through the whole chain. (2) Converted NVFP4 banks with that g reproduce the
// release's f64 output, (dequantize × g_e) for the gate_up, to the quantizer's error, with no other factor (the down's
// g is the combine's, after this chain).
test "gpu-h8: expert multiplier: the W8A8 gate_up takes g on the weight side bit for bit, and NVFP4 pack banks with g reproduce the release" {
    try kernels.gpuTestStart();
    try skipUnlessNax();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const st = mlx.gpuStream();
    var g = Graph.init(gpa, st);
    defer g.deinit();

    const hid: c_int = 256;
    const inter: c_int = 192;
    const ne: c_int = 4;
    const tokens: c_int = 64;
    const top_k: c_int = 2;
    const gu = try nvfp4Bank(&g, .{ ne, 2 * inter, hid }, 0.05, 0x6e11);
    const dw = try nvfp4Bank(&g, .{ ne, hid, inter }, 0.05, 0x6e12);
    const gu_bank: MoeBank = .{ .w = gu[0], .s = gu[1], .qp = .{ .bits = 4, .group_size = 16, .mode = .nvfp4 } };
    const dn_bank: MoeBank = .{ .w = dw[0], .s = dw[1], .qp = .{ .bits = 4, .group_size = 16, .mode = .nvfp4 } };
    var own = Owned{};
    defer own.release();
    const gu_rf = try convertRf(&own, st, &gu_bank, hid, 256);
    const dn_rf = try convertRf(&own, st, &dn_bank, inter, 64);
    var g_host: [4]f32 = undefined;
    for (&g_host, 0..) |*v, i| v.* = testMultiplier(i);
    const gsc = try g.fromSlice(f32, &g_host, &.{ne});

    var cfg = testConfig();
    cfg.hidden_size = hid;
    cfg.moe_intermediate_size = inter;
    cfg.num_experts = ne;
    cfg.top_k = top_k;
    const key = try g.call(mlx.mlx_random_key, .{0x6e13});
    const x_bf = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ tokens, hid }, 2, .bfloat16, 0, 1.0, key });
    var act = try w8a8.quantize(x_bf, st);
    defer act.deinit();
    const n_pairs: usize = @intCast(tokens * top_k);
    const sel_host = try a.alloc(u32, n_pairs);
    const map_host = try a.alloc(u32, n_pairs);
    for (0..n_pairs) |idx| {
        sel_host[idx] = @intCast(idx / (n_pairs / @as(usize, @intCast(ne))));
        map_host[idx] = @intCast((idx * 7) % @as(usize, @intCast(tokens)));
    }
    const sel = try g.fromSlice(u32, sel_host, &.{@intCast(n_pairs)});
    const token = try g.fromSlice(u32, map_host, &.{@intCast(n_pairs)});
    const caps = try g.adopt(hostArray(@as([]const f32, &caps_host), &.{4}, .float32));

    // (1) g through the kernel's multiplier, then g folded into the stored gate_up scales.
    var L: Layer = undefined;
    L.experts = .{ .hint8_rf = .{ .gate_up = gu_rf, .down = dn_rf, .gu_h = 256, .dn_h = 64 } };
    L.gate_up_scale = gsc;
    L.gate_up_aux = .{};
    const out_a = try runRf(&g, &L, &cfg, act.xq, act.xs, token, sel, caps, .bfloat16);
    const ws_eff = try g.mul(gu_rf.s, try g.reshape(gsc, &.{ ne, 1 }));
    var L2 = L;
    L2.experts = .{ .hint8_rf = .{ .gate_up = .{ .q = gu_rf.q, .s = ws_eff }, .down = dn_rf, .gu_h = 256, .dn_h = 64 } };
    L2.gate_up_scale = .{};
    const out_b = try runRf(&g, &L2, &cfg, act.xq, act.xs, token, sel, caps, .bfloat16);
    var bad: usize = 0;
    for (0..3) |i| {
        const ha = try hostF32(&g, out_a[i]);
        const hb = try hostF32(&g, out_b[i]);
        for (ha, hb) |x, y| {
            if (@as(u32, @bitCast(x)) != @as(u32, @bitCast(y))) bad += 1;
        }
    }
    std.debug.print("[gpu-h8] expert multiplier, gate_up on the weight side: {d} values differ between AUX g and stored f32(ws x g)\n", .{bad});
    try testing.expectEqual(@as(usize, 0), bad);

    // (2) Against the release: the gate_up's f32 dequantize times g_e, the down's dequantize, in f64.
    const none: Array = .{ .ctx = null };
    const f32_dt = mlx.mlx_optional_dtype{ .value = .float32, .has_value = true };
    const gu_f = try g.call(mlx.mlx_dequantize, .{ gu[0], gu[1], none, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", none, f32_dt });
    const dn_f = try g.call(mlx.mlx_dequantize, .{ dw[0], dw[1], none, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", none, f32_dt });
    const gu_h = try hostF32(&g, gu_f);
    const dn_h = try hostF32(&g, dn_f);
    const xh = try hostF32(&g, x_bf);
    const got = try hostF32(&g, out_a[2]);
    const h_u: usize = @intCast(hid);
    const i_u: usize = @intCast(inter);
    const gu_g = try a.alloc(f32, gu_h.len);
    const per_e = 2 * i_u * h_u;
    for (gu_h, 0..) |v, i| gu_g[i] = v * g_host[i / per_e];
    const ref_v = try a.alloc(f64, n_pairs * h_u);
    const got64 = try a.alloc(f64, n_pairs * h_u);
    for (0..n_pairs) |p| {
        const e_idx = sel_host[p];
        const t_idx = map_host[p];
        const act_r = try refSoftSwigluRow(a, xh[t_idx * h_u ..][0..h_u], gu_g[e_idx * per_e ..][0..per_e], i_u, h_u);
        for (0..h_u) |col| {
            var sum: f64 = 0;
            for (act_r, dn_h[(e_idx * h_u + col) * i_u ..][0..i_u]) |av, wv| sum += av * wv;
            ref_v[p * h_u + col] = sum;
            got64[p * h_u + col] = got[p * h_u + col];
        }
    }
    const rel = relative(got64, ref_v);
    std.debug.print("[gpu-h8] expert multiplier: NVFP4 pack banks with g vs the release's (dequantize x g) in f64: rel_l2={d:.4}\n", .{rel[0]});
    try testing.expect(rel[0] <= 0.03);
}

test "gpu-h8: the NVFP4 bank converter (turbonax.hint8_convert) at ROW_NSG=3 and ROW_NSG=8 (K=2304, H=256) match turbonax.quantizeI8" {
    try kernels.gpuTestStart();
    try skipUnlessNax();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const st = mlx.gpuStream();
    var g = Graph.init(gpa, st);
    defer g.deinit();

    const ne: c_int = 2;
    const n_out: c_int = 256;
    const hid: c_int = 2304;
    const nv = try nvfp4Bank(&g, .{ ne, n_out, hid }, 0.04, 0x2304);
    const bank: MoeBank = .{ .w = nv[0], .s = nv[1], .qp = .{ .bits = 4, .group_size = 16, .mode = .nvfp4 } };
    var own = Owned{};
    defer own.release();
    const rf = try convertRf(&own, st, &bank, hid, 256);
    var rf_nsg8 = try convertRfLazyWithNsg(st, &bank, hid, 256, 8);
    defer deinitBank(&rf_nsg8);

    const w_deq = try g.call(mlx.mlx_dequantize, .{ nv[0], nv[1], Array{}, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", Array{}, mlx.mlx_optional_dtype{ .value = .float32, .has_value = true } });
    const w_rot = try turbonax.quantizeI8(try g.reshape(w_deq, &.{ ne * n_out, hid }), .{ .h = 256, .scale = .row }, .w, st);
    defer _ = mlx.mlx_array_free(w_rot.q);
    defer _ = mlx.mlx_array_free(w_rot.s);

    const got_q = try hostF32(&g, try g.reshape(rf.q, &.{ne * n_out * hid}));
    const got8_q = try hostF32(&g, try g.reshape(rf_nsg8.q, &.{ne * n_out * hid}));
    const ref_q = try hostF32(&g, try g.reshape(w_rot.q, &.{ne * n_out * hid}));
    const got_s = try hostF32(&g, try g.reshape(rf.s, &.{ne * n_out}));
    const got8_s = try hostF32(&g, try g.reshape(rf_nsg8.s, &.{ne * n_out}));
    const ref_s = try hostF32(&g, try g.reshape(w_rot.s, &.{ne * n_out}));
    var max_q_diff: f32 = 0;
    var max_s_rel: f32 = 0;
    var max_q8_diff: f32 = 0;
    var max_s8_rel: f32 = 0;
    for (got_q, got8_q, ref_q) |gq, g8q, rq| {
        max_q_diff = @max(max_q_diff, @abs(gq - rq));
        max_q8_diff = @max(max_q8_diff, @abs(gq - g8q));
    }
    for (got_s, got8_s, ref_s) |gs, g8s, rs| {
        max_s_rel = @max(max_s_rel, @abs(gs - rs) / @max(@abs(rs), 1e-12));
        max_s8_rel = @max(max_s8_rel, @abs(gs - g8s) / @max(@abs(g8s), 1e-12));
    }
    std.debug.print("[gpu-h8] NVFP4 bank converter K=2304 ROW_NSG=3 vs ref: max_q_diff={d:.0} max_s_rel={e:.3} | vs ROW_NSG=8: max_q={d:.0} max_s_rel={e:.3}\n", .{ max_q_diff, max_s_rel, max_q8_diff, max_s8_rel });
    try testing.expect(max_q_diff <= 1.0);
    try testing.expect(max_s_rel <= 1e-4);
    try testing.expectEqual(@as(f32, 0.0), max_q8_diff);
    try testing.expectEqual(@as(f32, 0.0), max_s8_rel);
}

test "gpu-h8: gemvHint8PreRotated bf16 x_rot and nsg parity (M=1,7,8 K=2304 N=256)" {
    try kernels.gpuTestStart();
    try skipUnlessNax();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const st = mlx.gpuStream();
    var g = Graph.init(gpa, st);
    defer g.deinit();

    const k: c_int = 2304;
    const n: c_int = 256;
    const key = try g.call(mlx.mlx_random_key, .{0x2304d});
    const w_bf = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ n, k }, 2, .bfloat16, 0, 0.25, key });
    const w_rf = try turbonax.quantizeI8(w_bf, .{ .h = 256, .scale = .row }, .w, st);
    defer _ = mlx.mlx_array_free(w_rf.q);
    defer _ = mlx.mlx_array_free(w_rf.s);

    for ([_]c_int{ 1, 7, 8 }) |m| {
        const x_bf = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ m, k }, 2, .bfloat16, 0, 1.0, key });
        const x_rot_f32 = try g.adopt(try turbonax.rotateHint8XWithDtype(x_bf, .float32, st));
        const x_rot_bf16 = try g.adopt(try turbonax.rotateHint8XWithDtype(x_bf, .bfloat16, st));
        const y_f32_arr = try g.adopt(try turbonax.gemvHint8PreRotatedWithOptsNsg(x_rot_f32, w_rf.q, w_rf.s, .bfloat16, 4, st));
        const y_bf16_arr = try g.adopt(try turbonax.gemvHint8PreRotatedWithOptsNsg(x_rot_bf16, w_rf.q, w_rf.s, .bfloat16, 4, st));
        const y_def_arr = try g.adopt(try turbonax.gemvHint8PreRotated(x_rot_bf16, w_rf.q, w_rf.s, .bfloat16, st));

        const ref_f = try hostF32(&g, y_f32_arr);
        const bf_f = try hostF32(&g, y_bf16_arr);
        const def_f = try hostF32(&g, y_def_arr);
        const len: usize = @intCast(m * n);
        const r64 = try a.alloc(f64, len);
        const b64 = try a.alloc(f64, len);
        const d64 = try a.alloc(f64, len);
        for (0..len) |idx| {
            r64[idx] = ref_f[idx];
            b64[idx] = bf_f[idx];
            d64[idx] = def_f[idx];
        }
        const rel_bf = relative(b64, r64);
        const rel_def = relative(d64, b64);
        std.debug.print("[gpu-h8] gemv M={d} bf16_vs_f32={e:.3} def_vs_nsg4={e:.3}\n", .{ m, rel_bf[0], rel_def[0] });
        try testing.expect(rel_bf[0] <= 5e-3);
        try testing.expect(rel_def[0] <= 5e-3);
    }
}

test "gpu-h8: moe_gather_xq_v2 MODE=3 (TG=256) bit-exact vs MODE=2" {
    try kernels.gpuTestStart();
    try skipUnlessNax();
    const st = mlx.gpuStream();
    var g = Graph.init(gpa, st);
    defer g.deinit();

    const s_gath: c_int = 512;
    const n_gath: c_int = 1031;
    const k_gath: c_int = 2304;
    var map_buf: [1031]u32 = undefined;
    for (&map_buf, 0..) |*m, idx| m.* = @intCast((idx * 37 + 5) % @as(usize, @intCast(s_gath)));
    const rmap = try g.fromSlice(u32, &map_buf, &.{n_gath});
    const xq = try g.astype(try g.mulScalar(try g.sin(try g.mulScalar(try g.reshape(try g.arange(0, @floatFromInt(s_gath * k_gath), 1, .float32), &.{ s_gath, k_gath }), 0.013)), 120.0), .int8);
    const xs = try g.addScalar(try g.mulScalar(try g.abs(try g.cos(try g.mulScalar(try g.arange(0, @floatFromInt(s_gath), 1, .float32), 0.029))), 0.05), 0.01);
    try ops.evalMany(&.{ xq, xs, rmap });

    const g_m2 = try gatherXqWith(&g, xq, xs, rmap, k_gath, 2);
    const g_m3 = try gatherXqWith(&g, xq, xs, rmap, k_gath, 3);
    const m2_q = try hostF32(&g, try g.reshape(g_m2[0], &.{n_gath * k_gath}));
    const m3_q = try hostF32(&g, try g.reshape(g_m3[0], &.{n_gath * k_gath}));
    const m2_s = try hostF32(&g, g_m2[1]);
    const m3_s = try hostF32(&g, g_m3[1]);

    var max_q: f32 = 0;
    var max_s: f32 = 0;
    for (m2_q, m3_q) |a_q, b_q| max_q = @max(max_q, @abs(a_q - b_q));
    for (m2_s, m3_s) |a_s, b_s| max_s = @max(max_s, @abs(a_s - b_s));
    std.debug.print("[gpu-h8] moe_gather_xq_v2 MODE=3 vs MODE=2: max_q={e:.2} max_s={e:.2}\n", .{ max_q, max_s });
    try testing.expectEqual(@as(f32, 0.0), max_q);
    try testing.expectEqual(@as(f32, 0.0), max_s);
}

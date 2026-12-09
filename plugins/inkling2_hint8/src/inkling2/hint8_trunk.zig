//! The HINT8 trunk of Inkling 2 (`TRUNK=cached`) and the HINT8 projections of the head, the drafter and the vision
//! tower.
//!
//! - `TRUNK=cached`: at load, each layer's q/k/v/o weights are quantized to `I8-H256-RF` (`CachedLayer`, `RfWeight`,
//!   about 0.65 GB for the trunk). A projection of M rows takes the path its component's route gives
//!   (`load_plan.Route`, one rule for every component): TurboNAX `gemvHint8` on rotated bf16 activations at 1..16 rows
//!   below the narrow threshold, `quantizeActSmallM` + `gemmI8Narrow` from it to 32 rows, and the kit's W8A8
//!   quantizer + `gemmI8` above. Prompt chunks take their activations already rotated and quantized from the fused
//!   producers (`pre_rq`, `norm_rq`, `gated_rq`).
//! - `projectLinear` serves the head, the drafter and the vision tower in one of three modes: `otf` (`I8-H256-B256F`,
//!   converted at each call), `otf_rf` (`I8-H256-RF`, converted at each call) or `cached` (`I8-H256-RF`, converted
//!   once and kept, keyed by the weight; the build asks its plan item first, `load_plan.admit`).
//! - A launch that falls back from its int8 path (a TurboNAX refusal, a missing int8 copy) records it on its
//!   component's route (`Route.refused`); the unload line lists the fallbacks.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const device = kit.mlx_device;
const log = kit.log;
const w8a8 = kit.blocks.dit.w8a8;
const turbonax = @import("turbonax");
const hint8 = @import("../hint8.zig");
const Owned = @import("../compat/llama_load.zig").Owned;
const config = @import("../../config.zig");
const layers = @import("layers.zig");
const kernels = @import("kernels.zig");
const pf_int8 = @import("pf_int8.zig");
const registry = @import("../../config.zig").registry;
const load_plan = @import("load_plan.zig");
const pad64 = @import("../hint8_types.zig").pad64;

const Graph = ops.Graph;
const Array = ops.Array;
const Config = config.Config;
const Hint8Mode = config.Hint8Mode;
const Layer = layers.Layer;
const Linear = layers.Linear;
const Route = load_plan.Route;
const gpa = std.heap.c_allocator;

var g_lin_cache: std.AutoHashMapUnmanaged(usize, RfWeight) = .{};
var g_lin_cache_mu: std.c.pthread_mutex_t = .{};

comptime {
    if (load_plan.narrow_max_m > turbonax.narrow_max_m) @compileError("hint8_trunk: the plan's narrow_max_m exceeds TurboNAX's");
    // The pack reader and the load-time converters are TurboNAX's: a TurboNAX without them (a kit's own older copy,
    // which the build prefers) cannot serve a HINT8 pack or convert at load. The build stops here, by name.
    if (!@hasDecl(turbonax, "pack") or !@hasDecl(turbonax, "hint8_convert"))
        @compileError("inkling2_hint8: this kit's TurboNAX lacks the hint8-rf pack reader; build with -Dturbonax=<4eb5998 or later>");
}

/// The SIMD groups of an int8 RF GEMV over a weight of `w_n` rows (GEMV_NSG2, a fixed row): 2 where its width rule
/// holds, else 4. Every int8 GEMV reads this one rule, the fused q/k/v GEMV (Multi3) included; TurboNAX's test holds
/// NSG 2 bit-identical to NSG 4 for both.
pub fn gemvNsg(w_n: c_int) c_int {
    const mode = registry.fixed(.GEMV_NSG2);
    return if ((mode == 1 and w_n <= 4096) or (mode == 2 and w_n <= 10240) or mode >= 3) 2 else 4;
}

/// After an RF GEMV of `m` rows: TurboNAX picks its block by M (8-lane chunks from 4 rows, GEMV_M_BLOCK), recorded on
/// the GEMV's own rows (a head over a prompt's last row runs fewer rows than its forward).
fn gemvMBlock(m: c_int) void {
    const m_rows: u32 = if (m < 0) 0 else @intCast(m);
    var f = registry.narrow(.{ .rows = m_rows });
    const prev = registry.enter(&f);
    defer registry.leave(prev);
    if (registry.take(.GEMV_M_BLOCK)) |lv| lv.served();
}

/// Owned lazy `I8-H256-RF` weight arrays (`w8a8.Weight` and `turbonax.gemmI8` compatible).
pub const RfWeight = struct {
    wq: Array = .{},
    ws: Array = .{},
    n: c_int = 0,
    w_n: c_int = 0,
    k: c_int = 0,

    pub fn isReady(self: *const RfWeight) bool {
        return self.wq.ctx != null and self.ws.ctx != null;
    }

    pub fn asW8a8(self: *const RfWeight) w8a8.Weight {
        return .{ .wq = self.wq, .ws = self.ws, .n = self.w_n, .k = self.k };
    }

    pub fn persistentBytes(self: *const RfWeight) u64 {
        return @as(u64, @intCast(self.w_n)) * @as(u64, @intCast(self.k)) +
            @as(u64, @intCast(self.w_n)) * @sizeOf(f32);
    }

    pub fn deinit(self: *RfWeight) void {
        if (self.wq.ctx != null) {
            _ = mlx.mlx_array_free(self.wq);
            self.wq = .{};
        }
        if (self.ws.ctx != null) {
            _ = mlx.mlx_array_free(self.ws);
            self.ws = .{};
        }
    }
};

/// Opt-in persistent HINT8 trunk weights for one layer (`INKLING2_HINT8_TRUNK=cached`).
/// All projections (Q/K/V/O and fused K+k_dyn/V+v_dyn) use 1-pass `I8-H256-RF`
/// (`turbonax.gemmI8` + `gemvHint8` + `pre_rq`/`norm_rq`/`gated_rq`).
pub const CachedLayer = struct {
    rf_qkv: ?RfWeight = null,
    rf_q4: ?RfWeight = null,
    rf_kv: ?RfWeight = null,
    rf_k: ?RfWeight = null,
    rf_v: ?RfWeight = null,
    rf_k_dyn: ?RfWeight = null,
    rf_v_dyn: ?RfWeight = null,
    qkv_widths: [6]c_int = @splat(0),
    q4_widths: [4]c_int = @splat(0),
    kv_widths: [2]c_int = @splat(0),
    k_n: c_int = 0,
    v_n: c_int = 0,
    rf_o: ?RfWeight = null,

    pub fn deinit(self: *CachedLayer) void {
        inline for (.{ "rf_qkv", "rf_q4", "rf_kv", "rf_k", "rf_v", "rf_k_dyn", "rf_v_dyn", "rf_o" }) |fld| {
            if (@field(self, fld)) |*rw| {
                rw.deinit();
                @field(self, fld) = null;
            }
        }
        self.qkv_widths = @splat(0);
        self.q4_widths = @splat(0);
        self.kv_widths = @splat(0);
        self.k_n = 0;
        self.v_n = 0;
    }
};

fn padRfWeightTo64(rw: RfWeight, s: mlx.mlx_stream, eval_now: bool) !RfWeight {
    if (@rem(rw.w_n, 64) == 0) return rw;
    var orig = rw;
    errdefer orig.deinit();

    const padded_n = pad64(orig.w_n);
    const extra = padded_n - orig.w_n;

    var zq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(zq);
    try mlx.check(mlx.mlx_zeros(&zq, &[_]c_int{ extra, orig.k }, 2, .int8, s));

    var zs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(zs);
    try mlx.check(mlx.mlx_zeros(&zs, &[_]c_int{extra}, 1, .float32, s));

    const q_arrs = [_]Array{ orig.wq, zq };
    const q_vec = mlx.mlx_vector_array_new_data(&q_arrs, q_arrs.len);
    defer _ = mlx.mlx_vector_array_free(q_vec);
    var wq_pad = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(wq_pad);
    try mlx.check(mlx.mlx_concatenate_axis(&wq_pad, q_vec, 0, s));

    const s_arrs = [_]Array{ orig.ws, zs };
    const s_vec = mlx.mlx_vector_array_new_data(&s_arrs, s_arrs.len);
    defer _ = mlx.mlx_vector_array_free(s_vec);
    var ws_pad = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ws_pad);
    try mlx.check(mlx.mlx_concatenate_axis(&ws_pad, s_vec, 0, s));

    if (eval_now) {
        try ops.evalMany(&.{ wq_pad, ws_pad });
    }
    const real_n = orig.n;
    const k_dim = orig.k;
    orig.deinit();
    return .{ .wq = wq_pad, .ws = ws_pad, .n = real_n, .w_n = padded_n, .k = k_dim };
}

const LinearDims = struct {
    n: c_int,
    k: c_int,
    packed_w: bool,
    dense_transposed: bool,
};

const RawLinearMeta = struct {
    has_w: bool,
    w_shape: []const c_int,
    w_dtype: ops.Dtype,
    has_s: bool,
    s_shape: []const c_int,
    group_size: u32,
    has_bias: bool,
    bias_ndim: usize,
    bias_len: c_int,
    has_ext: bool,
    has_rht: bool,
    ternary: bool,
    is_gguf: bool,
};

fn computeLinearDims(meta: RawLinearMeta, dense_transposed: bool) ?LinearDims {
    if (!meta.has_w or meta.has_ext or meta.has_rht or meta.ternary or meta.is_gguf) return null;
    if (meta.w_shape.len != 2) return null;
    const n = if (!meta.has_s and dense_transposed) meta.w_shape[1] else meta.w_shape[0];
    if (meta.has_bias) {
        if (meta.bias_ndim != 1 or meta.bias_len != n) return null;
    }
    if (!meta.has_s) {
        if (meta.w_dtype != .bfloat16 and meta.w_dtype != .float16 and meta.w_dtype != .float32) return null;
        const k = if (dense_transposed) meta.w_shape[0] else meta.w_shape[1];
        return .{ .n = n, .k = k, .packed_w = false, .dense_transposed = dense_transposed };
    }
    if (meta.group_size == 0) return null;
    if (meta.s_shape.len != 2 or meta.s_shape[0] != n) return null;
    return .{ .n = n, .k = meta.s_shape[1] * @as(c_int, @intCast(meta.group_size)), .packed_w = true, .dense_transposed = false };
}

fn linearDimsWith(l: *const Linear, dense_transposed: bool) ?LinearDims {
    if (l.w.ctx == null) return null;
    const has_bias = l.bias.ctx != null;
    const bias_ndim: usize = if (has_bias) ops.shape(l.bias).len else 0;
    const bias_len: c_int = if (has_bias and bias_ndim == 1) ops.shape(l.bias)[0] else 0;
    const has_s = l.s.ctx != null;
    return computeLinearDims(.{
        .has_w = true,
        .w_shape = ops.shape(l.w),
        .w_dtype = ops.dtype(l.w),
        .has_s = has_s,
        .s_shape = if (has_s) ops.shape(l.s) else &.{},
        .group_size = l.group_size,
        .has_bias = has_bias,
        .bias_ndim = bias_ndim,
        .bias_len = bias_len,
        .has_ext = l.ext != null,
        .has_rht = l.rht != null,
        .ternary = l.ternary,
        .is_gguf = l.mode == .gguf,
    }, dense_transposed);
}

fn linearDims(l: *const Linear) ?LinearDims {
    return linearDimsWith(l, false);
}

fn quantizeLinearH8With(l: *const Linear, s: mlx.mlx_stream, eval_now: bool, dense_transposed: bool) !?hint8.Weight {
    const dims = linearDimsWith(l, dense_transposed) orelse return null;
    if (dims.n < 1 or dims.k < 64 or turbonax.hint8Format(@intCast(dims.k)) == null) return null;
    if (!dims.packed_w) {
        if (dims.dense_transposed) {
            var wt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wt);
            try mlx.check(mlx.mlx_transpose(&wt, l.w, s));
            var wc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wc);
            try mlx.check(mlx.mlx_contiguous(&wc, wt, false, s));
            return try hint8.quantizeWeight(wc, s, eval_now);
        }
        return try hint8.quantizeWeight(l.w, s, eval_now);
    }
    if (l.mode == .affine and l.bits == 8 and l.group_size >= 16) {
        return try hint8.quantizeAffine8Weight(l.w, l.s, l.b, l.group_size, s, eval_now);
    }
    if (l.mode == .mxfp8 and l.bits == 8 and l.group_size == 32) {
        return try hint8.quantizeMxfp8Weight(l.w, l.s, s, eval_now);
    }
    return null;
}

/// Lazy (`eval_now = false`) or eager (`eval_now = true`) `I8-H256-B256F` conversion over `Linear`.
/// Returns `null` when shape or quant mode falls outside fast 1-pass / NAX requirements.
pub fn quantizeLinearH8(l: *const Linear, s: mlx.mlx_stream, eval_now: bool) !?hint8.Weight {
    return quantizeLinearH8With(l, s, eval_now, false);
}

fn quantizeLinearRfWith(l: *const Linear, s: mlx.mlx_stream, eval_now: bool, dense_transposed: bool) !?RfWeight {
    if (l.pack_rf) return try packRfWeight(l);
    const dims = linearDimsWith(l, dense_transposed) orelse return null;
    if (dims.k < w8a8.BLOCK or @rem(dims.k, w8a8.BLOCK) != 0) return null;
    if (dims.n < 1) return null;

    if (dims.packed_w and l.mode == .affine and l.bits == 8 and l.group_size >= 16) {
        const hw = try hint8.quantizeAffine8RfWeight(l.w, l.s, l.b, l.group_size, s, eval_now);
        return .{ .wq = hw.q, .ws = hw.s, .n = dims.n, .w_n = dims.n, .k = dims.k };
    }
    if (dims.packed_w and l.mode == .mxfp8 and l.bits == 8 and l.group_size == 32) {
        const hw = try hint8.quantizeMxfp8RfWeight(l.w, l.s, s, eval_now);
        return .{ .wq = hw.q, .ws = hw.s, .n = dims.n, .w_n = dims.n, .k = dims.k };
    }

    var w_trans = mlx.mlx_array_new();
    defer if (w_trans.ctx != null) {
        _ = mlx.mlx_array_free(w_trans);
    };
    const w_in = if (!dims.packed_w and dims.dense_transposed) blk: {
        try mlx.check(mlx.mlx_transpose(&w_trans, l.w, s));
        break :blk w_trans;
    } else l.w;

    if (!dims.packed_w) {
        if (turbonax.w8a8_block_f64.Format.hint8Row(@intCast(dims.k))) |fmt| {
            const w_dt = ops.dtype(w_in);
            var w_cast = mlx.mlx_array_new();
            defer if (w_cast.ctx != null) {
                _ = mlx.mlx_array_free(w_cast);
            };
            const w_prepped = if (w_dt == .bfloat16 or w_dt == .float32) w_in else blk: {
                try mlx.check(mlx.mlx_astype(&w_cast, w_in, .bfloat16, s));
                break :blk w_cast;
            };
            var w_contig = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w_contig);
            try mlx.check(mlx.mlx_contiguous(&w_contig, w_prepped, false, s));

            const q = try turbonax.quantizeI8(w_contig, fmt, .w, s);
            if (eval_now) {
                errdefer _ = mlx.mlx_array_free(q.q);
                errdefer _ = mlx.mlx_array_free(q.s);
                try mlx.check(mlx.mlx_array_eval(q.q));
                try mlx.check(mlx.mlx_array_eval(q.s));
            }
            return .{ .wq = q.q, .ws = q.s, .n = dims.n, .w_n = dims.n, .k = dims.k };
        }
    }

    if (dims.n < 64) return null;
    var g = Graph.init(gpa, s);
    defer g.deinit();

    var w_bf = if (!dims.packed_w) blk: {
        const dt = ops.dtype(w_in);
        break :blk if (dt == .bfloat16 or dt == .float16) w_in else try g.astype(w_in, .bfloat16);
    } else try g.call(mlx.mlx_dequantize, .{
        l.w,
        l.s,
        l.b,
        mlx.mlx_optional_int.some(@intCast(l.group_size)),
        mlx.mlx_optional_int.some(@intCast(l.bits)),
        l.mode.cstr(),
        Array{},
        mlx.mlx_optional_dtype{ .value = .bfloat16, .has_value = true },
    });

    const w_n = pad64(dims.n);
    if (w_n != dims.n) {
        const extra = w_n - dims.n;
        w_bf = try g.contiguous(try g.concat(&.{ w_bf, try g.zeros(&.{ extra, dims.k }, ops.dtype(w_bf)) }, 0));
    } else {
        w_bf = try g.contiguous(w_bf);
    }

    const q = try w8a8.quantize(w_bf, s);
    if (eval_now) {
        errdefer _ = mlx.mlx_array_free(q.xq);
        errdefer _ = mlx.mlx_array_free(q.xs);
        try mlx.check(mlx.mlx_array_eval(q.xq));
        try mlx.check(mlx.mlx_array_eval(q.xs));
    }
    return .{ .wq = q.xq, .ws = q.xs, .n = dims.n, .w_n = w_n, .k = dims.k };
}

/// A `hint8-rf` pack's projection (`Linear.pack_rf`: I8 codes [N, K], F32 row scales [N], h 256, checked by the
/// reader) as the RF weight a conversion would make: the same arrays, shared, never converted. Its rows are the source's
/// N; the caller pads where it pads a converted weight (`padRfWeightTo64`), so a pack and a load-time copy give the
/// same buffers.
fn packRfWeight(l: *const Linear) !RfWeight {
    const sh = mlx.getShape(l.w);
    if (sh.len != 2 or @rem(sh[1], w8a8.BLOCK) != 0) return error.Hint8RfTensorRefused;
    var wq = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(wq);
    try mlx.check(mlx.mlx_array_set(&wq, l.w));
    var ws = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ws);
    try mlx.check(mlx.mlx_array_set(&ws, l.s));
    return .{ .wq = wq, .ws = ws, .n = sh[0], .w_n = sh[0], .k = sh[1] };
}

/// Lazy (`eval_now = false`) or eager (`eval_now = true`) 1-pass `I8-H256-RF` weight conversion
/// (affine-8/MXFP8 single-pass Metal kernel or dense `turbonax.quantizeI8` with 0 BF16 round-trip).
pub fn quantizeLinearRf(l: *const Linear, s: mlx.mlx_stream, eval_now: bool) !?RfWeight {
    return quantizeLinearRfWith(l, s, eval_now, false);
}

/// Eager 1-pass `I8-H256-RF` conversion padded along N to a multiple of 64 for single-copy `lm_head` and `dflash2`.
pub fn quantizeLinearRfPadded(l: *const Linear, s: mlx.mlx_stream) !?RfWeight {
    const rw = (try quantizeLinearRf(l, s, true)) orelse return null;
    return try padRfWeightTo64(rw, s, true);
}

fn eligiblePromptRows(g: *const Graph, load: kernels.Load, dt: ops.Dtype) bool {
    return load == .prompt and mlx.streamIsGpu(g.s) and device.naxAvailable() and (dt == .bfloat16 or dt == .float16);
}

/// Whether `.cached` trunk asks `preAt` for `pre_rq` / `norm_rq` fused rows.
pub fn takesQkv(g: *const Graph, load: kernels.Load, cfg: *const Config, L: *const Layer, m: c_int, inputs: c_int, dt: ops.Dtype) bool {
    _ = cfg;
    _ = inputs;
    if (load_plan.trunkRoute() == null or L.cachedTrunk() == null) return false;
    return eligiblePromptRows(g, load, dt) and m >= kernels.packed_rows + 1;
}

/// Whether `.cached` trunk asks `visit` / `midAt` for fused `gated_rq` output projection.
pub fn takesO(g: *const Graph, load: kernels.Load, cfg: *const Config, L: *const Layer, m: c_int, dt: ops.Dtype) bool {
    _ = cfg;
    if (load_plan.trunkRoute() == null) return false;
    if (!eligiblePromptRows(g, load, dt) or m < kernels.packed_rows + 1) return false;
    const ch = L.cachedTrunk() orelse return false;
    return ch.rf_o != null;
}

fn reshape2d(g: *Graph, x: Array) !struct { x2: Array, m: c_int, k: c_int, lead: []const c_int } {
    const sh = ops.shape(x);
    const k = sh[sh.len - 1];
    const m: c_int = @intCast(mlx.mlx_array_size(x) / @as(usize, @intCast(k)));
    return .{ .x2 = try g.reshape(x, &.{ m, k }), .m = m, .k = k, .lead = sh[0 .. sh.len - 1] };
}

fn applyH8Weight(g: *Graph, qa: hint8.QuantAct, w: hint8.Weight, dt: ops.Dtype, lead: []const c_int) !Array {
    var y = try g.adopt(try hint8.gemm(qa, w, dt, g.s));
    if (ops.dtype(y) != dt) y = try g.astype(y, dt);
    var osh: [8]c_int = undefined;
    @memcpy(osh[0..lead.len], lead);
    osh[lead.len] = @intCast(w.rows);
    return g.reshape(y, osh[0 .. lead.len + 1]);
}

fn applyRfArrays(
    g: *Graph,
    r: Route,
    act: w8a8.Act,
    wq: Array,
    ws: Array,
    w_n: c_int,
    k: c_int,
    n_real: c_int,
    dt: ops.Dtype,
    lead: []const c_int,
) !Array {
    const m_dim = ops.shape(act.xq)[0];
    const y_raw = if (turbonax.nax() and turbonax.refusal(.int8, turbonax.configFor(.int8, m_dim, w_n, k), act.xq, wq, act.xs, ws, dt) == null)
        try turbonax.gemmI8(act.xq, act.xs, wq, ws, dt, g.s)
    else blk: {
        r.refused("TurboNAX refuses the int8 GEMM: w8a8's GEMM serves");
        const ww = w8a8.Weight{ .wq = wq, .ws = ws, .n = w_n, .k = k };
        break :blk try w8a8.gemm(act, &ww, dt, false, g.s);
    };
    const y = try g.adopt(y_raw);
    var osh: [8]c_int = undefined;
    @memcpy(osh[0..lead.len], lead);
    osh[lead.len] = w_n;
    const yr = try g.reshape(y, osh[0 .. lead.len + 1]);
    return if (n_real == w_n) yr else g.sliceAxis(yr, lead.len, 0, n_real);
}

pub fn applyRfWeight(g: *Graph, r: Route, act: w8a8.Act, rw: *const RfWeight, dt: ops.Dtype, lead: []const c_int) !Array {
    return applyRfArrays(g, r, act, rw.wq, rw.ws, rw.w_n, rw.k, rw.n, dt, lead);
}

pub fn reshapeOutLead(g: *Graph, y: Array, w_n: c_int, n_real: c_int, lead: []const c_int) !Array {
    var osh: [8]c_int = undefined;
    @memcpy(osh[0..lead.len], lead);
    osh[lead.len] = w_n;
    const yr = try g.reshape(y, osh[0 .. lead.len + 1]);
    return if (n_real == w_n) yr else try g.sliceAxis(yr, lead.len, 0, n_real);
}

/// The narrow GEMM over rows the small-M quantizer made; null (recorded) where TurboNAX refuses it, the caller's next
/// path then serves.
pub fn narrowRfWithAct(
    g: *Graph,
    r: Route,
    sqa: turbonax.QuantI8,
    wq: Array,
    ws: Array,
    w_n: c_int,
    n_real: c_int,
    dt: ops.Dtype,
    lead: []const c_int,
) !?Array {
    if (!turbonax.nax() or turbonax.refusalGemmI8NarrowWithOpts(sqa.q, sqa.s, wq, ws, dt, 64, 4) != null) {
        r.refused("TurboNAX refuses the narrow GEMM: the next int8 path serves");
        return null;
    }
    const y = try g.adopt(try turbonax.gemmI8Narrow(sqa.q, sqa.s, wq, ws, dt, g.s));
    return try reshapeOutLead(g, y, w_n, n_real, lead);
}

/// The narrow path of rows the route sends to it: null where the route does not (the caller's GEMV or GEMM serves),
/// or where the shapes or TurboNAX refuse it at 8 rows or fewer (recorded); past 8 rows a refused narrow GEMM falls to
/// the int8 GEMM on the same codes.
fn narrowRfArrays(
    g: *Graph,
    r: Route,
    x: Array,
    m: c_int,
    wq: Array,
    ws: Array,
    w_n: c_int,
    k: c_int,
    n_real: c_int,
    dt: ops.Dtype,
    lead: []const c_int,
) !?Array {
    if (!r.narrow(m)) return null;
    if (!turbonax.nax()) {
        r.refused("the narrow GEMM needs NAX: the next int8 path serves");
        return null;
    }
    if (k < 256 or @rem(k, 256) != 0 or @rem(w_n, 64) != 0) {
        r.refused("the narrow GEMM needs K % 256 and N % 64: the next int8 path serves");
        return null;
    }
    var x2 = try g.reshape(x, &.{ m, k });
    x2 = try g.contiguous(x2);
    if (ops.dtype(x2) == .float16) x2 = try g.contiguous(try g.astype(x2, .bfloat16));
    if (turbonax.refusalQuantActSmallM(x2) != null) {
        r.refused("TurboNAX refuses the small-M quantizer: the next int8 path serves");
        return null;
    }
    var sqa = try turbonax.quantizeActSmallM(x2, false, g.s);
    defer sqa.deinit();
    if (try narrowRfWithAct(g, r, sqa, wq, ws, w_n, n_real, dt, lead)) |y| return y;
    if (m > 8) return try applyRfArrays(g, r, .{ .xq = sqa.q, .xs = sqa.s }, wq, ws, w_n, k, n_real, dt, lead);
    return null;
}

fn gemvRfArrays(
    g: *Graph,
    r: Route,
    x: Array,
    m: c_int,
    wq: Array,
    ws: Array,
    w_n: c_int,
    n_real: c_int,
    dt: ops.Dtype,
    lead: []const c_int,
) !?Array {
    if (m < 1 or m > 16) return null;
    const sh = ops.shape(x);
    const k = sh[sh.len - 1];
    var x2 = try g.reshape(x, &.{ m, k });
    if (ops.dtype(x2) == .float16) x2 = try g.astype(x2, .bfloat16);
    x2 = try g.contiguous(x2);
    if (turbonax.refusalGemvHint8(x2, wq, ws, dt) != null) {
        r.refused("TurboNAX refuses the GEMV: the next int8 path serves");
        return null;
    }
    const y = if (gemvNsg(w_n) == 2) blk_nsg2: {
        const x_rot = try turbonax.rotateHint8X(x2, g.s);
        defer _ = mlx.mlx_array_free(x_rot);
        break :blk_nsg2 try g.adopt(try turbonax.gemvHint8PreRotatedWithOptsNsg(x_rot, wq, ws, dt, 2, g.s));
    } else try g.adopt(try turbonax.gemvHint8(x2, wq, ws, dt, g.s));
    gemvMBlock(m);
    return try reshapeOutLead(g, y, w_n, n_real, lead);
}

pub fn gemvRfPreRotatedArrays(
    g: *Graph,
    r: Route,
    x_rot: Array,
    wq: Array,
    ws: Array,
    w_n: c_int,
    n_real: c_int,
    dt: ops.Dtype,
    lead: []const c_int,
) !?Array {
    if (turbonax.hint8_gemv.refusalPreRotated(x_rot, wq, ws, dt) != null) {
        r.refused("TurboNAX refuses the pre-rotated GEMV: the next int8 path serves");
        return null;
    }
    const y = if (gemvNsg(w_n) == 2)
        try g.adopt(try turbonax.gemvHint8PreRotatedWithOptsNsg(x_rot, wq, ws, dt, 2, g.s))
    else
        try g.adopt(try turbonax.gemvHint8PreRotated(x_rot, wq, ws, dt, g.s));
    gemvMBlock(ops.shape(x_rot)[0]);
    return try reshapeOutLead(g, y, w_n, n_real, lead);
}

fn sliceRfView(g: *Graph, src: *const RfWeight, start: c_int, count: c_int) !struct { wq: Array, ws: Array } {
    return .{
        .wq = try g.sliceAxis(src.wq, 0, start, start + count),
        .ws = try g.sliceAxis(src.ws, 0, start, start + count),
    };
}

fn slicePart(g: *Graph, y: Array, widths: []const c_int, idx: usize) !Array {
    var start: c_int = 0;
    for (widths[0..idx]) |w| start += w;
    return g.sliceAxis(y, 2, start, start + widths[idx]);
}

/// Projects arbitrary `x` (`[..., K]`) against a single `RfWeight` by `r`'s routing: the narrow GEMM where the route
/// sends M to it, the GEMV at 1..16 rows (also where the narrow path refused), else the int8 GEMM.
pub fn projectRfWeight(g: *Graph, r: Route, rw: *const RfWeight, x: Array) !Array {
    const rx = try reshape2d(g, x);
    const dt = ops.dtype(x);
    defer r.served();
    if (try narrowRfArrays(g, r, x, rx.m, rw.wq, rw.ws, rw.w_n, rw.k, rw.n, dt, rx.lead)) |y| return y;
    if (rx.m >= 1 and rx.m <= 16) {
        if (try gemvRfArrays(g, r, x, rx.m, rw.wq, rw.ws, rw.w_n, rw.n, dt, rx.lead)) |y| return y;
    }
    const x2_dt = ops.dtype(rx.x2);
    const x2_in = if (x2_dt == .bfloat16 or x2_dt == .float16) rx.x2 else try g.astype(rx.x2, .bfloat16);
    var act = try w8a8.quantize(x2_in, g.s);
    defer act.deinit();
    return applyRfWeight(g, r, act, rw, dt, rx.lead);
}

fn cachedProjectRfOpt(
    g: *Graph,
    r: Route,
    x: Array,
    m: c_int,
    act_opt: ?w8a8.Act,
    small_act_opt: ?turbonax.QuantI8,
    pre_rot_opt: ?Array,
    wq_opt: ?Array,
    ws_opt: ?Array,
    w_n: c_int,
    k: c_int,
    n_real: c_int,
    dt: ops.Dtype,
    lead: []const c_int,
) !?Array {
    const wq = wq_opt orelse return null;
    const ws = ws_opt orelse return null;
    if (r.narrow(m)) {
        if (small_act_opt) |sqa| {
            if (try narrowRfWithAct(g, r, sqa, wq, ws, w_n, n_real, dt, lead)) |y| return y;
            return try applyRfArrays(g, r, .{ .xq = sqa.q, .xs = sqa.s }, wq, ws, w_n, k, n_real, dt, lead);
        }
    }
    if (act_opt == null and m >= 1 and m <= 16) {
        if (pre_rot_opt) |xr| {
            if (try gemvRfPreRotatedArrays(g, r, xr, wq, ws, w_n, n_real, dt, lead)) |y| return y;
        }
        if (try gemvRfArrays(g, r, x, m, wq, ws, w_n, n_real, dt, lead)) |y| return y;
    }
    if (act_opt) |act| return try applyRfArrays(g, r, act, wq, ws, w_n, k, n_real, dt, lead);
    const rx = try reshape2d(g, x);
    var act = try w8a8.quantize(rx.x2, g.s);
    defer act.deinit();
    return try applyRfArrays(g, r, act, wq, ws, w_n, k, n_real, dt, lead);
}

fn cachedProjectRf(
    g: *Graph,
    r: Route,
    x: Array,
    m: c_int,
    act_opt: ?w8a8.Act,
    small_act_opt: ?turbonax.QuantI8,
    pre_rot_opt: ?Array,
    wq_opt: ?Array,
    ws_opt: ?Array,
    w_n: c_int,
    k: c_int,
    n_real: c_int,
    l: ?*const Linear,
    dt: ops.Dtype,
    lead: []const c_int,
) !Array {
    if (try cachedProjectRfOpt(g, r, x, m, act_opt, small_act_opt, pre_rot_opt, wq_opt, ws_opt, w_n, k, n_real, dt, lead)) |y| return y;
    r.refused("the layer holds no int8 copy of this projection: its dense weights serve");
    if (l) |lin| return layers.projectRows(g, lin, x);
    return error.Inkling2UnsupportedLayout;
}

fn producedRf(g: *Graph, p: [2]Array, j: usize) !w8a8.Act {
    const sh = ops.shape(p[0]);
    const at: c_int = @intCast(j);
    return .{
        .xq = try g.reshape(try g.sliceAxis(p[0], 0, at, at + 1), &.{ sh[1], sh[2] }),
        .xs = try g.reshape(try g.sliceAxis(p[1], 0, at, at + 1), &.{sh[1]}),
    };
}

pub fn canUsePreRqOnly(cfg: *const Config, L: *const Layer) bool {
    if (load_plan.trunkRoute() == null) return false;
    if (cfg.hidden_size < w8a8.BLOCK or cfg.hidden_size % w8a8.BLOCK != 0) return false;
    const ch = L.cachedTrunk() orelse return false;
    if (ch.rf_qkv == null and (ch.rf_q4 == null or ch.rf_k == null or ch.rf_v == null)) return false;
    if (L.k_conv == .dynamic and ch.rf_k_dyn == null) return false;
    if (L.v_conv == .dynamic and ch.rf_v_dyn == null) return false;
    return true;
}

/// Cached trunk projections (`layers.projections` drop-in).
/// Returns `null` when HINT8 trunk is disabled or ineligible for this forward/stream/dtype/M.
pub fn projections(
    g: *Graph,
    load: kernels.Load,
    cfg: *const Config,
    L: *const Layer,
    qkv: [3]Array,
    pre_rf: ?[2]Array,
) !?layers.Projections {
    return projectionsWithPreRot(g, load, cfg, L, qkv, pre_rf, null);
}

/// Whether `L`'s QKV projections use `gemvHint8PreRotated` on `bfloat16` `[1..16, D]` inputs.
pub fn qkvUsesPreRotated(g: *const Graph, cfg: *const Config, L: *const Layer, s: c_int, inputs: c_int, dt: ops.Dtype) bool {
    const r = load_plan.trunkRoute() orelse return false;
    if (dt != .bfloat16) return false;
    if (!mlx.streamIsGpu(g.s) or !device.naxAvailable()) return false;
    if (s < 1 or s > 16) return false;
    const k: c_int = @intCast(cfg.hidden_size);
    if (k < 256 or @rem(k, 256) != 0 or @divExact(k, 8) > 1024 or k > turbonax.max_k) return false;
    if (turbonax.hint8Format(@intCast(k)) == null) return false;
    const ch = L.cachedTrunk() orelse return false;
    if (inputs == 1) {
        if (ch.rf_qkv != null or ch.rf_q4 != null or ch.rf_kv != null) return r.gemv(s);
    } else {
        const q4_n: c_int = if (ch.rf_q4) |q4w| q4w.w_n else if (ch.rf_qkv) |qw| qw.w_n - ch.qkv_widths[0] - ch.qkv_widths[1] else 0;
        if (q4_n > 0 and r.gemv(s)) return true;
    }
    const k_n: c_int = if (ch.rf_k_dyn) |kdw| kdw.w_n else if (ch.rf_k) |kw| kw.w_n else ch.qkv_widths[0];
    const v_n: c_int = if (ch.rf_v_dyn) |vdw| vdw.w_n else if (ch.rf_v) |vw| vw.w_n else ch.qkv_widths[1];
    return (k_n > 0 or v_n > 0) and r.gemv(s);
}

/// q, k and v of a joined `rw` in one GEMV over their rotated rows (QKV_MULTI3's handle `lv`), `[lead..., n]`; null
/// (the refusal recorded on `lv`) where a row is not rotated or TurboNAX refuses the shapes: three GEMVs then serve.
fn qkvMulti3(g: *Graph, lv: anytype, rw: *const RfWeight, q_rot: ?Array, k_rot: ?Array, v_rot: ?Array, k_n: c_int, kv_rows: c_int, dt: ops.Dtype, lead: []const c_int, m: c_int) !?Array {
    const xq = q_rot orelse {
        lv.refused("q's rows are not rotated (K outside the HINT8 formats): three GEMVs serve");
        return null;
    };
    const xk = k_rot orelse {
        lv.refused("k's rows are not rotated (K outside the HINT8 formats): three GEMVs serve");
        return null;
    };
    const xv = v_rot orelse {
        lv.refused("v's rows are not rotated (K outside the HINT8 formats): three GEMVs serve");
        return null;
    };
    if (turbonax.refusalGemvHint8PreRotatedMulti3(xk, xv, xq, rw.wq, rw.ws, k_n, kv_rows, dt) != null) {
        lv.refused("TurboNAX refuses the fused q, k and v GEMV's shapes: three GEMVs serve");
        return null;
    }
    const y_raw = try g.adopt(try turbonax.gemvHint8Multi3PreRotatedWithOptsNsg(xk, xv, xq, rw.wq, rw.ws, k_n, kv_rows, dt, gemvNsg(rw.w_n), g.s));
    gemvMBlock(m);
    lv.served();
    return try reshapeOutLead(g, y_raw, rw.w_n, rw.n, lead);
}

/// Variant of `projections` that consumes pre-rotated `[m, K]` `bfloat16` inputs from the NORM_ROT rotation tails
/// (`kernels.streamsOpts`, `kernels.normRows`).
pub fn projectionsWithPreRot(
    g: *Graph,
    load: kernels.Load,
    cfg: *const Config,
    L: *const Layer,
    qkv: [3]Array,
    pre_rf: ?[2]Array,
    pre_rot_in: ?[3]Array,
) !?layers.Projections {
    _ = cfg;
    const r = load_plan.trunkRoute() orelse return null;
    const dt = ops.dtype(qkv[0]);
    for (qkv) |x| if (ops.dtype(x) != dt) {
        r.refused("q, k and v inputs of different dtypes: the dense projections serve");
        return null;
    };
    if (!mlx.streamIsGpu(g.s) or !device.naxAvailable()) {
        r.refused("a forward off a NAX GPU stream: the dense projections serve");
        return null;
    }
    if (dt != .bfloat16 and dt != .float16) {
        r.refused("q, k and v inputs neither bf16 nor f16: the dense projections serve");
        return null;
    }

    const r0 = try reshape2d(g, qkv[0]);
    const m = r0.m;
    const one = if (pre_rf) |p| ops.shape(p[0])[0] == 1 else if (pre_rot_in) |pri| (pri[1].ctx == pri[0].ctx and pri[2].ctx == pri[0].ctx) else (qkv[1].ctx == qkv[0].ctx and qkv[2].ctx == qkv[0].ctx);

    const ch = L.cachedTrunk() orelse {
        r.refused("the layer holds no cached int8 trunk: the dense projections serve");
        return null;
    };
    const raw = L.rawTrunk();
    const use_narrow = r.narrow(m) and r0.k >= 256 and @rem(r0.k, 256) == 0;
    const use_gemv = r.gemv(m);
    const use_gemm = r0.k >= w8a8.BLOCK and @rem(r0.k, w8a8.BLOCK) == 0 and (pre_rf != null or m > 16 or (!use_narrow and !use_gemv));
    if (!use_narrow and !use_gemv and !use_gemm) {
        r.refused("K is not a multiple of the W8A8 block: the dense projections serve");
        return null;
    }

    var small_acts: [3]?turbonax.QuantI8 = .{ null, null, null };
    defer for (&small_acts) |*sa| if (sa.*) |*sx| sx.deinit();
    var acts: [3]?w8a8.Act = .{ null, null, null };
    defer if (pre_rf == null) for (&acts) |*a| if (a.*) |*ax| ax.deinit();
    var pre_rots: [3]?Array = if (pre_rot_in) |pri| .{ pri[0], pri[1], pri[2] } else .{ null, null, null };
    var pre_rots_owned: [3]bool = .{ false, false, false };
    defer for (&pre_rots, 0..) |*pr, idx| if (pr.*) |px| {
        if (pre_rots_owned[idx]) _ = mlx.mlx_array_free(px);
    };
    const can_pre_rot = pre_rf == null and m >= 1 and m <= 16 and !use_gemm and r0.k >= 64 and turbonax.hint8Format(@intCast(r0.k)) != null and r0.k <= turbonax.max_k;
    var leads: [3][]const c_int = undefined;
    var at: [3]usize = .{ 0, 1, 2 };
    var x2_arr: [3]Array = undefined;
    for (0..3) |i| {
        if (pre_rf != null or pre_rot_in != null) {
            at[i] = if (one) 0 else i;
        } else {
            for (0..i) |j| if (qkv[j].ctx == qkv[i].ctx) {
                at[i] = at[j];
                break;
            };
        }
        const rx = try reshape2d(g, qkv[i]);
        leads[i] = rx.lead;
        x2_arr[i] = rx.x2;
    }
    for (0..3) |i| {
        if (at[i] == i) {
            if (use_narrow and pre_rf == null) {
                const x2_b = if (ops.dtype(x2_arr[i]) == .float16) try g.astype(x2_arr[i], .bfloat16) else x2_arr[i];
                const x2_c = try g.contiguous(x2_b);
                if (turbonax.refusalQuantActSmallM(x2_c) == null) {
                    small_acts[i] = try turbonax.quantizeActSmallM(x2_c, false, g.s);
                    continue;
                }
                r.refused("TurboNAX refuses the small-M quantizer: the GEMV or the int8 GEMM serves");
            }
            if (can_pre_rot) {
                if (pre_rots[i] == null) {
                    const x2_b = if (ops.dtype(x2_arr[i]) == .float16) try g.astype(x2_arr[i], .bfloat16) else x2_arr[i];
                    const x2_c = try g.contiguous(x2_b);
                    pre_rots[i] = try turbonax.rotateHint8X(x2_c, g.s);
                    pre_rots_owned[i] = true;
                }
                continue;
            }
            if (use_gemm) {
                acts[i] = if (pre_rf) |p| try producedRf(g, p, i) else try w8a8.quantize(x2_arr[i], g.s);
            }
        }
    }
    var proj: [6]Array = undefined;
    var dyn_arr: [2]Array = undefined;
    var has_dyn = false;
    if (one and ch.rf_qkv != null) {
        const rw = &ch.rf_qkv.?;
        const y = try cachedProjectRf(g, r, qkv[0], m, acts[0], small_acts[0], pre_rots[0], rw.wq, rw.ws, rw.w_n, rw.k, rw.n, if (raw) |rt| &rt.join_qkv.lin else null, dt, leads[0]);
        proj[4] = try slicePart(g, y, &ch.qkv_widths, 0);
        proj[5] = try slicePart(g, y, &ch.qkv_widths, 1);
        for (proj[0..4], 0..) |*x, i| x.* = try slicePart(g, y, &ch.qkv_widths, 2 + i);
    } else if (ch.rf_qkv != null) {
        const rw = &ch.rf_qkv.?;
        const k_n = ch.qkv_widths[0];
        const v_n = ch.qkv_widths[1];
        const kv_rows = k_n + v_n;
        // q, k and v in one narrow int8 GEMM over their three row sets, on the narrow GEMM's rows (NARROW_MULTI3): k's
        // columns read k's rows, v's v's and q's q's, each an exact int32 sum folded as the separate GEMMs fold it.
        if (use_narrow and small_acts[0] != null and small_acts[at[1]] != null and small_acts[at[2]] != null) if (registry.take(.NARROW_MULTI3)) |lv| {
            const aq = small_acts[0].?;
            const ak = small_acts[at[1]].?;
            const av = small_acts[at[2]].?;
            if (@rem(k_n, 64) == 0 and @rem(kv_rows, 64) == 0 and turbonax.refusalGemmI8NarrowMulti3(ak.q, ak.s, av.q, av.s, aq.q, aq.s, rw.wq, rw.ws, k_n, kv_rows, dt) == null) {
                const y_raw = try g.adopt(try turbonax.gemmI8NarrowMulti3(ak.q, ak.s, av.q, av.s, aq.q, aq.s, rw.wq, rw.ws, k_n, kv_rows, dt, g.s));
                const y = try reshapeOutLead(g, y_raw, rw.w_n, rw.n, leads[0]);
                proj[4] = try slicePart(g, y, &ch.qkv_widths, 0);
                proj[5] = try slicePart(g, y, &ch.qkv_widths, 1);
                for (proj[0..4], 0..) |*x, i| x.* = try slicePart(g, y, &ch.qkv_widths, 2 + i);
                lv.served();
                r.served();
                return .{ .proj = proj, .dyn = if (has_dyn) dyn_arr else null };
            }
            lv.refused("k's or v's width is not a multiple of 64, or TurboNAX's narrow GEMM refuses the shapes");
        };
        // q, k and v in one GEMV, on the GEMV's rows (the GEMV path makes no int8 rows: small_acts are null there).
        if (use_gemv and acts[0] == null) if (registry.take(.QKV_MULTI3)) |lv| {
            if (try qkvMulti3(g, lv, rw, pre_rots[0], pre_rots[at[1]], pre_rots[at[2]], k_n, kv_rows, dt, leads[0], m)) |y| {
                proj[4] = try slicePart(g, y, &ch.qkv_widths, 0);
                proj[5] = try slicePart(g, y, &ch.qkv_widths, 1);
                for (proj[0..4], 0..) |*x, i| x.* = try slicePart(g, y, &ch.qkv_widths, 2 + i);
                r.served();
                return .{ .proj = proj, .dyn = if (has_dyn) dyn_arr else null };
            }
        };
        const q4_view = try sliceRfView(g, rw, kv_rows, rw.w_n - kv_rows);
        const yq = try cachedProjectRf(g, r, qkv[0], m, acts[0], small_acts[0], pre_rots[0], q4_view.wq, q4_view.ws, rw.w_n - kv_rows, rw.k, rw.n - kv_rows, if (raw) |rt| &rt.join_q.lin else null, dt, leads[0]);
        for (proj[0..4], 0..) |*x, i| x.* = try slicePart(g, yq, ch.qkv_widths[2..6], i);
        const k_view = try sliceRfView(g, rw, 0, k_n);
        const v_view = try sliceRfView(g, rw, k_n, v_n);
        proj[4] = try cachedProjectRf(g, r, qkv[1], m, acts[at[1]], small_acts[at[1]], pre_rots[at[1]], k_view.wq, k_view.ws, k_n, rw.k, k_n, if (raw) |rt| &rt.k else null, dt, leads[1]);
        proj[5] = try cachedProjectRf(g, r, qkv[2], m, acts[at[2]], small_acts[at[2]], pre_rots[at[2]], v_view.wq, v_view.ws, v_n, rw.k, v_n, if (raw) |rt| &rt.v else null, dt, leads[2]);
    } else {
        if (ch.rf_q4) |*q4w| {
            const yq = try cachedProjectRf(g, r, qkv[0], m, acts[0], small_acts[0], pre_rots[0], q4w.wq, q4w.ws, q4w.w_n, q4w.k, q4w.n, if (raw) |rt| &rt.join_q.lin else null, dt, leads[0]);
            for (proj[0..4], 0..) |*x, i| x.* = try slicePart(g, yq, &ch.q4_widths, i);
        } else {
            const rt = raw orelse return error.Inkling2UnsupportedLayout;
            r.refused("the layer holds no int8 copy of q: its dense weights serve");
            for (proj[0..4], [_]*const Linear{ &rt.q, &rt.gate, &rt.r, &rt.sink }) |*x, lin| {
                x.* = try layers.projectRows(g, lin, qkv[0]);
            }
        }
        if (one and ch.rf_kv != null) {
            const kvw = &ch.rf_kv.?;
            const ykv = try cachedProjectRf(g, r, qkv[0], m, acts[0], small_acts[0], pre_rots[0], kvw.wq, kvw.ws, kvw.w_n, kvw.k, kvw.n, if (raw) |rt| &rt.join_kv.lin else null, dt, leads[0]);
            for (proj[4..6], 0..) |*x, i| x.* = try slicePart(g, ykv, &ch.kv_widths, i);
        } else {
            if (L.k_conv == .dynamic and ch.rf_k_dyn != null) {
                const kdw = &ch.rf_k_dyn.?;
                if (try cachedProjectRfOpt(g, r, qkv[1], m, acts[at[1]], small_acts[at[1]], pre_rots[at[1]], kdw.wq, kdw.ws, kdw.w_n, kdw.k, kdw.n, dt, leads[1])) |ykd| {
                    const slice_ax = leads[1].len;
                    proj[4] = try g.sliceAxis(ykd, slice_ax, 0, ch.k_n);
                    dyn_arr[0] = try g.sliceAxis(ykd, slice_ax, ch.k_n, kdw.n);
                } else return error.Inkling2UnsupportedLayout;
                has_dyn = true;
            } else {
                const kw: ?*const RfWeight = if (ch.rf_k) |*w| w else null;
                proj[4] = try cachedProjectRf(
                    g,
                    r,
                    qkv[1],
                    m,
                    acts[at[1]],
                    small_acts[at[1]],
                    pre_rots[at[1]],
                    if (kw) |w| w.wq else null,
                    if (kw) |w| w.ws else null,
                    if (kw) |w| w.w_n else 0,
                    if (kw) |w| w.k else 0,
                    if (kw) |w| w.n else 0,
                    if (raw) |rt| &rt.k else null,
                    dt,
                    leads[1],
                );
                if (L.k_conv == .dynamic) {
                    const kp = L.k_conv.dynamic.proj orelse return error.Inkling2UnsupportedLayout;
                    r.refused("the layer holds no int8 copy of k's conv projection: its dense weights serve");
                    dyn_arr[0] = try layers.projectRows(g, &kp, qkv[1]);
                    has_dyn = true;
                }
            }
            if (L.v_conv == .dynamic and ch.rf_v_dyn != null) {
                const vdw = &ch.rf_v_dyn.?;
                if (try cachedProjectRfOpt(g, r, qkv[2], m, acts[at[2]], small_acts[at[2]], pre_rots[at[2]], vdw.wq, vdw.ws, vdw.w_n, vdw.k, vdw.n, dt, leads[2])) |yvd| {
                    const slice_ax = leads[2].len;
                    proj[5] = try g.sliceAxis(yvd, slice_ax, 0, ch.v_n);
                    dyn_arr[1] = try g.sliceAxis(yvd, slice_ax, ch.v_n, vdw.n);
                } else return error.Inkling2UnsupportedLayout;
                has_dyn = true;
            } else {
                const vw: ?*const RfWeight = if (ch.rf_v) |*w| w else null;
                proj[5] = try cachedProjectRf(
                    g,
                    r,
                    qkv[2],
                    m,
                    acts[at[2]],
                    small_acts[at[2]],
                    pre_rots[at[2]],
                    if (vw) |w| w.wq else null,
                    if (vw) |w| w.ws else null,
                    if (vw) |w| w.w_n else 0,
                    if (vw) |w| w.k else 0,
                    if (vw) |w| w.n else 0,
                    if (raw) |rt| &rt.v else null,
                    dt,
                    leads[2],
                );
                if (L.v_conv == .dynamic) {
                    const vp = L.v_conv.dynamic.proj orelse return error.Inkling2UnsupportedLayout;
                    r.refused("the layer holds no int8 copy of v's conv projection: its dense weights serve");
                    dyn_arr[1] = try layers.projectRows(g, &vp, qkv[2]);
                    has_dyn = true;
                }
            }
        }
    }
    const dyn: ?[2]Array = if (has_dyn and L.k_conv == .dynamic and L.v_conv == .dynamic) dyn_arr else if (L.k_conv == .dynamic and L.v_conv == .dynamic) blk_dyn: {
        r.refused("the layer holds no int8 copy of the convs' projections: their dense weights serve");
        break :blk_dyn .{
            try layers.projectRows(g, &(L.k_conv.dynamic.proj orelse return error.Inkling2UnsupportedLayout), qkv[1]),
            try layers.projectRows(g, &(L.v_conv.dynamic.proj orelse return error.Inkling2UnsupportedLayout), qkv[2]),
        };
    } else null;
    if (load == .prompt and L.k_conv == .dynamic and L.v_conv == .dynamic and dyn == null) return error.Inkling2UnsupportedLayout;
    r.served();
    return .{ .proj = proj, .dyn = dyn };
}

fn gateDtypeOk(gate: Array) bool {
    const dt = ops.dtype(gate);
    return dt == .float32 or dt == .float16 or dt == .bfloat16;
}

/// True when `gatedRowsOpts` handles gating via `pf_int8.gatedAct` / `gatedActGp` (`.cached`).
pub fn canGatedAct(cfg: *const Config, L: *const Layer) bool {
    _ = cfg;
    if (load_plan.trunkRoute() == null) return false;
    const ch = L.cachedTrunk() orelse return false;
    const ow = if (ch.rf_o) |*rw| rw else return false;
    return ow.k >= w8a8.BLOCK and @rem(ow.k, w8a8.BLOCK) == 0;
}

/// Fused gated-rq output projection for `.cached` (`gated_rq.metal` + `turbonax.gemmI8`).
pub fn gatedRows(
    g: *Graph,
    load: kernels.Load,
    cfg: *const Config,
    L: *const Layer,
    att: Array,
    gate: Array,
) !?Array {
    return gatedRowsOpts(g, load, cfg, L, att, gate, null);
}

/// GATE_INLINE's refusal, where its handle came in and the fused gated projection declines the rows.
fn declineInline(gate_inline: pf_int8.GateInline, comptime why: []const u8) void {
    if (gate_inline) |lv| lv.refused(why);
}

/// `gatedRows`; `gate_inline` is GATE_INLINE's handle when `gate` is the raw gate projection (strided `[S, D]`) whose
/// sigmoid the quantize computes inline (`pf_int8.gatedActGp`), null when `gate` holds the sigmoid.
pub fn gatedRowsOpts(
    g: *Graph,
    load: kernels.Load,
    cfg: *const Config,
    L: *const Layer,
    att: Array,
    gate: Array,
    gate_inline: pf_int8.GateInline,
) !?Array {
    const r = load_plan.trunkRoute() orelse {
        declineInline(gate_inline, "the int8 trunk does not serve: the gate is materialized");
        return null;
    };
    const ch = L.cachedTrunk() orelse {
        declineInline(gate_inline, "the layer holds no cached int8 trunk: the gate is materialized");
        return null;
    };
    const ow = if (ch.rf_o) |*rw| rw else {
        declineInline(gate_inline, "the layer holds no int8 copy of o: the gate is materialized");
        return null;
    };
    if (ow.k < w8a8.BLOCK or @rem(ow.k, w8a8.BLOCK) != 0) {
        declineInline(gate_inline, "o's K is not a multiple of the W8A8 block: the gate is materialized");
        return null;
    }
    const k_us: usize = @intCast(ow.k);
    const n_el = mlx.mlx_array_size(att);
    if (n_el % k_us != 0 or mlx.mlx_array_size(gate) != n_el or !gateDtypeOk(gate)) {
        declineInline(gate_inline, "the attention rows and the gate differ in size or the gate's dtype: the gate is materialized");
        return null;
    }
    const m: c_int = @intCast(n_el / k_us);
    const dt = ops.dtype(att);
    if (!takesO(g, load, cfg, L, m, dt)) {
        declineInline(gate_inline, "the fused gated projection does not take these rows: the gate is materialized");
        return null;
    }
    const act = (if (gate_inline) |lv| try pf_int8.gatedActGp(g, lv, att, gate, ow.k) else try pf_int8.gatedAct(g, att, gate, ow.k)) orelse return null;
    defer r.served();
    return try applyRfWeight(g, r, act, ow, dt, &.{ 1, m });
}

/// Output projection `L.o` over `attn` for `.cached` trunk, routed by o's threshold (`load_plan.trunkOut`).
pub fn oRows(
    g: *Graph,
    load: kernels.Load,
    cfg: *const Config,
    L: *const Layer,
    attn: Array,
) !?Array {
    _ = load;
    _ = cfg;
    const r = load_plan.trunkOutRoute() orelse return null;
    const dt = ops.dtype(attn);
    if (!mlx.streamIsGpu(g.s) or !device.naxAvailable()) {
        r.refused("o off a NAX GPU stream: its dense weights serve");
        return null;
    }
    if (dt != .bfloat16 and dt != .float16) {
        r.refused("o's input is neither bf16 nor f16: its dense weights serve");
        return null;
    }
    const ch = L.cachedTrunk() orelse {
        r.refused("the layer holds no cached int8 trunk: o's dense weights serve");
        return null;
    };
    const ow = if (ch.rf_o) |*rw| rw else {
        r.refused("the layer holds no int8 copy of o: its dense weights serve");
        return null;
    };
    return try projectRfWeight(g, r, ow, attn);
}

fn addOptionalBias(g: *Graph, y: Array, bias: Array) !Array {
    if (bias.ctx == null) return y;
    const b_cast = if (ops.dtype(bias) == ops.dtype(y)) bias else try g.astype(bias, ops.dtype(y));
    return g.add(y, b_cast);
}

/// The plan item a cached int8 copy of component `c` is built under, after the load; null: a component whose cached
/// copies the plan holds no item for (the drafter's dense projections, which the load converts when their shapes
/// allow).
fn cacheItem(c: load_plan.Comp) ?load_plan.Item {
    return switch (c) {
        .lm_head => .lazy_head,
        .vision => .vision,
        .trunk, .dflash => null,
    };
}

/// A dense `l` over `x` on `r`'s int8 path (the head, the drafter and the vision tower) in `r.mode`: `otf` and
/// `otf_rf` convert the weight at each call from `r.min_m` rows; `cached` converts it once (under its plan item) and
/// routes M by `r`. Null: the caller's dense projection serves (below `r.min_m` rows, or a refusal `r` records).
pub fn projectLinearWith(g: *Graph, r: Route, l: *const Linear, x: Array, dense_transposed: bool) !?Array {
    const mode = r.mode;
    if (mode == .off or mode == .pf1) return null;
    if (!mlx.streamIsGpu(g.s) or !device.naxAvailable()) {
        r.refused("a projection off a NAX GPU stream: the dense projection serves");
        return null;
    }
    const dt = ops.dtype(x);
    if (dt != .bfloat16 and dt != .float16) {
        r.refused("a projection input neither bf16 nor f16: the dense projection serves");
        return null;
    }
    const rx = try reshape2d(g, x);
    const dims = linearDimsWith(l, dense_transposed) orelse {
        r.refused("a weight layout the int8 copy does not take: the dense projection serves");
        return null;
    };
    if (dims.k != rx.k) {
        r.refused("the weight's K differs from the input's: the dense projection serves");
        return null;
    }

    if (mode == .otf_rf) {
        if (rx.k < w8a8.BLOCK or @rem(rx.k, w8a8.BLOCK) != 0) {
            r.refused("K is not a multiple of the W8A8 block: the dense projection serves");
            return null;
        }
        if (rx.m < @as(c_int, @intCast(r.min_m))) return null;
        var rw = (try quantizeLinearRfWith(l, g.s, false, dense_transposed)) orelse {
            r.refused("the int8 RF quantize refuses the weight: the dense projection serves");
            return null;
        };
        defer rw.deinit();
        var act = try w8a8.quantize(rx.x2, g.s);
        defer act.deinit();
        defer r.served();
        return try addOptionalBias(g, try applyRfWeight(g, r, act, &rw, dt, rx.lead), l.bias);
    }

    if (mode == .cached) {
        if (rx.k < w8a8.BLOCK or @rem(rx.k, w8a8.BLOCK) != 0) {
            r.refused("K is not a multiple of the W8A8 block: the dense projection serves");
            return null;
        }
        const ptr_key: usize = if (l.w.ctx) |p| @intFromPtr(p) else return null;
        const rw: RfWeight = blk_cache: {
            _ = std.c.pthread_mutex_lock(&g_lin_cache_mu);
            defer _ = std.c.pthread_mutex_unlock(&g_lin_cache_mu);
            if (g_lin_cache.get(ptr_key)) |cached_rw| break :blk_cache cached_rw;
            var admitted_item: ?load_plan.Item = null;
            var admitted_bytes: u64 = 0;
            errdefer if (admitted_item) |it| load_plan.released(it, admitted_bytes);
            if (cacheItem(r.comp)) |item| {
                const n_pad: u64 = @intCast(pad64(dims.n));
                const k_u: u64 = @intCast(dims.k);
                const bytes = n_pad * (k_u + @sizeOf(f32));
                if (load_plan.admit(item, bytes)) |why| {
                    log.debug("[inkling2_hint8] {s}'s int8 copy is not built: {s}\n", .{ @tagName(r.comp), why });
                    r.refused("its plan item refuses the int8 copy's bytes (load_plan.admit): the dense projection serves");
                    return null;
                }
                admitted_item = item;
                admitted_bytes = bytes;
            }
            const built_raw = (try quantizeLinearRfWith(l, g.s, true, dense_transposed)) orelse {
                if (admitted_item) |it| load_plan.released(it, admitted_bytes);
                admitted_item = null;
                r.refused("the int8 RF quantize refuses the weight: the dense projection serves");
                return null;
            };
            const built = try padRfWeightTo64(built_raw, g.s, true);
            errdefer {
                var tmp = built;
                tmp.deinit();
            }
            try g_lin_cache.put(gpa, ptr_key, built);
            admitted_item = null;
            break :blk_cache built;
        };
        if (rw.k != rx.k or rw.n != dims.n) {
            r.refused("the cached int8 copy's shape differs from the weight's: the dense projection serves");
            return null;
        }
        var y_opt: ?Array = null;
        if (try narrowRfArrays(g, r, x, rx.m, rw.wq, rw.ws, rw.w_n, rw.k, rw.n, dt, rx.lead)) |y_n| {
            y_opt = y_n;
        } else if (r.gemv(rx.m)) {
            y_opt = try gemvRfArrays(g, r, x, rx.m, rw.wq, rw.ws, rw.w_n, rw.n, dt, rx.lead);
        } else if (rx.m > 16) {
            var act = try w8a8.quantize(rx.x2, g.s);
            defer act.deinit();
            y_opt = try applyRfWeight(g, r, act, &rw, dt, rx.lead);
        }
        const y0 = y_opt orelse {
            r.refused("no int8 path takes these rows (a refused narrow GEMM at 16 rows or fewer, or a refused GEMV): the dense projection serves");
            return null;
        };
        defer r.served();
        return try addOptionalBias(g, y0, l.bias);
    }

    if (rx.k < 64 or turbonax.hint8Format(@intCast(rx.k)) == null) {
        r.refused("K outside the HINT8 block formats: the dense projection serves");
        return null;
    }
    if (rx.m < @as(c_int, @intCast(r.min_m))) return null;
    var w = (try quantizeLinearH8With(l, g.s, false, dense_transposed)) orelse {
        r.refused("the int8 B256F quantize refuses the weight: the dense projection serves");
        return null;
    };
    defer w.deinit();
    var qa = try hint8.quantizeAct(rx.x2, g.s);
    defer qa.deinit();
    defer r.served();
    return try addOptionalBias(g, try applyH8Weight(g, qa, w, dt, rx.lead), l.bias);
}

/// A HINT8 linear projection for the head, the DFlash2 drafter and the vision tower in `r.mode`: `.otf`
/// (`I8-H256-B256F`), `.otf_rf` (`I8-H256-RF`), and `.cached` (pointer-keyed persistent `RfWeight`).
pub fn projectLinear(g: *Graph, r: Route, l: *const Linear, x: Array) !?Array {
    return projectLinearWith(g, r, l, x, false);
}

fn concatRfWeightsSlice(parts: []const *const RfWeight, st: mlx.mlx_stream, eval_now: bool) !?RfWeight {
    if (parts.len == 0) return null;
    const k_dim = parts[0].k;
    var q_buf: [8]Array = undefined;
    var s_buf: [8]Array = undefined;
    if (parts.len > q_buf.len) return null;
    var total_n: c_int = 0;
    for (parts, 0..) |p, idx| {
        if (!p.isReady() or p.k != k_dim or p.w_n != p.n) return null;
        q_buf[idx] = p.wq;
        s_buf[idx] = p.ws;
        total_n += p.n;
    }
    const q_vec = mlx.mlx_vector_array_new_data(&q_buf, parts.len);
    defer _ = mlx.mlx_vector_array_free(q_vec);
    var wq = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(wq);
    try mlx.check(mlx.mlx_concatenate_axis(&wq, q_vec, 0, st));

    const s_vec = mlx.mlx_vector_array_new_data(&s_buf, parts.len);
    defer _ = mlx.mlx_vector_array_free(s_vec);
    var ws = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ws);
    try mlx.check(mlx.mlx_concatenate_axis(&ws, s_vec, 0, st));

    if (eval_now) try ops.evalMany(&.{ wq, ws });
    return .{ .wq = wq, .ws = ws, .n = total_n, .w_n = total_n, .k = k_dim };
}

fn concatRfWeights(a: *const RfWeight, b: *const RfWeight, st: mlx.mlx_stream, eval_now: bool) !?RfWeight {
    const parts = [_]*const RfWeight{ a, b };
    return concatRfWeightsSlice(&parts, st, eval_now);
}

fn quantizeJoinedRf(lins: []const *const Linear, widths_out: []c_int, st: mlx.mlx_stream) !?RfWeight {
    var built: [6]RfWeight = undefined;
    var built_ptrs: [6]*const RfWeight = undefined;
    var made: usize = 0;
    defer for (built[0..made]) |*w| w.deinit();
    for (lins, 0..) |lin, i| {
        const w = (try quantizeLinearRf(lin, st, false)) orelse return null;
        built[i] = w;
        built_ptrs[i] = &built[i];
        widths_out[i] = w.n;
        made += 1;
    }
    const fused = (try concatRfWeightsSlice(built_ptrs[0..lins.len], st, false)) orelse return null;
    return try padRfWeightTo64(fused, st, true);
}

/// Quantizes `parts` (`1..6` `Linear`s), concatenates along N, and pads to a multiple of 64 for single-copy `dflash2`.
pub fn joinRfPadded(parts: []const *const Linear, st: mlx.mlx_stream) !?RfWeight {
    var widths: [6]c_int = @splat(0);
    return quantizeJoinedRf(parts, &widths, st);
}

fn buildCachedDynRf(base: *const Linear, dyn: *const Linear, st: mlx.mlx_stream) !struct { fused: ?RfWeight = null, single: ?RfWeight = null, base_n: c_int = 0 } {
    var bw = (try quantizeLinearRf(base, st, true)) orelse return .{};
    errdefer bw.deinit();
    var dw = (try quantizeLinearRf(dyn, st, true)) orelse return .{ .single = bw };
    defer dw.deinit();
    if (try concatRfWeights(&bw, &dw, st, true)) |fused| {
        const base_n = bw.n;
        bw.deinit();
        return .{ .fused = fused, .base_n = base_n };
    }
    return .{ .single = bw };
}

/// Converts a single layer directly from raw BF16 or affine-8 trunk projections into single-copy `CachedLayer`.
/// `lins` order matches `engine.loadLayer`: `{ q, gate, r, sink, k, v }`.
pub fn buildLayerCached(
    st: mlx.mlx_stream,
    global: bool,
    lins: *const [6]Linear,
    o_lin: *const Linear,
    k_dyn: ?*const Linear,
    v_dyn: ?*const Linear,
) !*CachedLayer {
    const ch = try gpa.create(CachedLayer);
    ch.* = .{};
    errdefer {
        ch.deinit();
        gpa.destroy(ch);
    }
    if (!global) {
        ch.rf_qkv = try quantizeJoinedRf(&.{ &lins[4], &lins[5], &lins[0], &lins[1], &lins[2], &lins[3] }, &ch.qkv_widths, st);
    } else {
        ch.rf_q4 = try quantizeJoinedRf(&.{ &lins[0], &lins[1], &lins[2], &lins[3] }, &ch.q4_widths, st);
        if (k_dyn) |kd| {
            const bk = try buildCachedDynRf(&lins[4], kd, st);
            if (bk.fused) |rw_raw| {
                ch.rf_k_dyn = try padRfWeightTo64(rw_raw, st, true);
                ch.k_n = bk.base_n;
            } else if (bk.single) |rw_raw| {
                ch.rf_k = try padRfWeightTo64(rw_raw, st, true);
            }
        } else if (try quantizeLinearRf(&lins[4], st, true)) |rw_raw| {
            ch.rf_k = try padRfWeightTo64(rw_raw, st, true);
        }
        if (v_dyn) |vd| {
            const bv = try buildCachedDynRf(&lins[5], vd, st);
            if (bv.fused) |rw_raw| {
                ch.rf_v_dyn = try padRfWeightTo64(rw_raw, st, true);
                ch.v_n = bv.base_n;
            } else if (bv.single) |rw_raw| {
                ch.rf_v = try padRfWeightTo64(rw_raw, st, true);
            }
        } else if (try quantizeLinearRf(&lins[5], st, true)) |rw_raw| {
            ch.rf_v = try padRfWeightTo64(rw_raw, st, true);
        }
    }
    if (try quantizeLinearRf(o_lin, st, true)) |rw_raw| {
        ch.rf_o = try padRfWeightTo64(rw_raw, st, true);
    }
    return ch;
}

/// Load-time quantization of trunk layers for opt-in `INKLING2_HINT8_TRUNK=cached`.
pub fn loadCachedTrunk(st: mlx.mlx_stream, all: []Layer) !u64 {
    if (!mlx.streamIsGpu(st) or !device.naxAvailable()) return 0;
    var total_bytes: u64 = 0;
    var count: u32 = 0;
    errdefer freeCachedTrunk(all);
    for (all) |*L| {
        const raw = L.rawTrunk() orelse return error.Inkling2UnsupportedLayout;
        const ch = try gpa.create(CachedLayer);
        ch.* = .{};
        errdefer {
            ch.deinit();
            gpa.destroy(ch);
        }
        if (raw.join_qkv.built()) {
            if (try quantizeLinearRf(&raw.join_qkv.lin, st, true)) |rw_raw| {
                const rw = try padRfWeightTo64(rw_raw, st, true);
                ch.rf_qkv = rw;
                ch.qkv_widths = raw.join_qkv.widths;
                total_bytes += rw.persistentBytes();
                count += 1;
            }
        } else {
            if (raw.join_q.built()) {
                if (try quantizeLinearRf(&raw.join_q.lin, st, true)) |rw_raw| {
                    const rw = try padRfWeightTo64(rw_raw, st, true);
                    ch.rf_q4 = rw;
                    ch.q4_widths = raw.join_q.widths;
                    total_bytes += rw.persistentBytes();
                    count += 1;
                }
            }
            if (!L.global and raw.join_kv.built()) {
                if (try quantizeLinearRf(&raw.join_kv.lin, st, true)) |rw_raw| {
                    const rw = try padRfWeightTo64(rw_raw, st, true);
                    ch.rf_kv = rw;
                    ch.kv_widths = raw.join_kv.widths[0..2].*;
                    total_bytes += rw.persistentBytes();
                    count += 1;
                }
            }
            if (L.global or L.gates != null or !raw.join_kv.built()) {
                if (L.k_conv == .dynamic and L.k_conv.dynamic.proj != null) {
                    const built_k = try buildCachedDynRf(&raw.k, &L.k_conv.dynamic.proj.?, st);
                    if (built_k.fused) |rw_raw| {
                        const rw = try padRfWeightTo64(rw_raw, st, true);
                        ch.rf_k_dyn = rw;
                        ch.k_n = built_k.base_n;
                        total_bytes += rw.persistentBytes();
                        count += 1;
                    } else if (built_k.single) |rw_raw| {
                        const rw = try padRfWeightTo64(rw_raw, st, true);
                        ch.rf_k = rw;
                        total_bytes += rw.persistentBytes();
                        count += 1;
                    }
                } else if (try quantizeLinearRf(&raw.k, st, true)) |rw_raw| {
                    const rw = try padRfWeightTo64(rw_raw, st, true);
                    ch.rf_k = rw;
                    total_bytes += rw.persistentBytes();
                    count += 1;
                }
                if (L.v_conv == .dynamic and L.v_conv.dynamic.proj != null) {
                    const built_v = try buildCachedDynRf(&raw.v, &L.v_conv.dynamic.proj.?, st);
                    if (built_v.fused) |rw_raw| {
                        const rw = try padRfWeightTo64(rw_raw, st, true);
                        ch.rf_v_dyn = rw;
                        ch.v_n = built_v.base_n;
                        total_bytes += rw.persistentBytes();
                        count += 1;
                    } else if (built_v.single) |rw_raw| {
                        const rw = try padRfWeightTo64(rw_raw, st, true);
                        ch.rf_v = rw;
                        total_bytes += rw.persistentBytes();
                        count += 1;
                    }
                } else if (try quantizeLinearRf(&raw.v, st, true)) |rw_raw| {
                    const rw = try padRfWeightTo64(rw_raw, st, true);
                    ch.rf_v = rw;
                    total_bytes += rw.persistentBytes();
                    count += 1;
                }
            }
        }
        if (try quantizeLinearRf(&raw.o, st, true)) |rw_raw| {
            const rw = try padRfWeightTo64(rw_raw, st, true);
            ch.rf_o = rw;
            total_bytes += rw.persistentBytes();
            count += 1;
        }
        L.trunk = .{ .hint8_rf = ch };
    }
    log.info("[inkling2_hint8] cached trunk built: {d} matrices across {d} layers ({d:.2} GB)\n", .{ count, all.len, @as(f64, @floatFromInt(total_bytes)) / 1e9 });
    _ = Owned;
    return total_bytes;
}

pub fn freeLinearCache() void {
    _ = std.c.pthread_mutex_lock(&g_lin_cache_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_lin_cache_mu);
    var it = g_lin_cache.valueIterator();
    while (it.next()) |rw| rw.deinit();
    g_lin_cache.deinit(gpa);
    g_lin_cache = .{};
}

pub fn freeCachedTrunk(all: []Layer) void {
    for (all) |*L| {
        switch (L.trunk) {
            .hint8_rf => |ch| {
                ch.deinit();
                gpa.destroy(ch);
                L.trunk = .{ .raw = .{} };
            },
            else => {},
        }
    }
    freeLinearCache();
}

test "mlx-free: hint8_trunk CachedLayer deinit and linearDims transposed" {
    const testing = std.testing;
    var ch: CachedLayer = .{ .k_n = 1024, .v_n = 1024 };
    ch.deinit();
    try testing.expect(ch.rf_k_dyn == null);
    try testing.expect(ch.rf_v_dyn == null);
    try testing.expect(ch.rf_o == null);
    try testing.expectEqual(@as(c_int, 0), ch.k_n);
    try testing.expectEqual(@as(c_int, 0), ch.v_n);

    const w_sh = [_]c_int{ 1024, 3072 };
    const dense_nt = computeLinearDims(.{
        .has_w = true,
        .w_shape = &w_sh,
        .w_dtype = .bfloat16,
        .has_s = false,
        .s_shape = &.{},
        .group_size = 0,
        .has_bias = false,
        .bias_ndim = 0,
        .bias_len = 0,
        .has_ext = false,
        .has_rht = false,
        .ternary = false,
        .is_gguf = false,
    }, false).?;
    try testing.expectEqual(@as(c_int, 1024), dense_nt.n);
    try testing.expectEqual(@as(c_int, 3072), dense_nt.k);
    try testing.expect(!dense_nt.dense_transposed);

    const dense_t = computeLinearDims(.{
        .has_w = true,
        .w_shape = &w_sh,
        .w_dtype = .bfloat16,
        .has_s = false,
        .s_shape = &.{},
        .group_size = 0,
        .has_bias = true,
        .bias_ndim = 1,
        .bias_len = 3072,
        .has_ext = false,
        .has_rht = false,
        .ternary = false,
        .is_gguf = false,
    }, true).?;
    try testing.expectEqual(@as(c_int, 3072), dense_t.n);
    try testing.expectEqual(@as(c_int, 1024), dense_t.k);
    try testing.expect(dense_t.dense_transposed);

    try testing.expect(computeLinearDims(.{
        .has_w = true,
        .w_shape = &w_sh,
        .w_dtype = .bfloat16,
        .has_s = false,
        .s_shape = &.{},
        .group_size = 0,
        .has_bias = true,
        .bias_ndim = 1,
        .bias_len = 1024,
        .has_ext = false,
        .has_rht = false,
        .ternary = false,
        .is_gguf = false,
    }, true) == null);

    const s_sh = [_]c_int{ 1024, 32 };
    const packed_t = computeLinearDims(.{
        .has_w = true,
        .w_shape = &[_]c_int{ 1024, 512 },
        .w_dtype = .uint32,
        .has_s = true,
        .s_shape = &s_sh,
        .group_size = 64,
        .has_bias = true,
        .bias_ndim = 1,
        .bias_len = 1024,
        .has_ext = false,
        .has_rht = false,
        .ternary = false,
        .is_gguf = false,
    }, true).?;
    try testing.expectEqual(@as(c_int, 1024), packed_t.n);
    try testing.expectEqual(@as(c_int, 2048), packed_t.k);
    try testing.expect(packed_t.packed_w);
    try testing.expect(!packed_t.dense_transposed);

    // The GEMV serves rows below the narrow GEMM's threshold, up to 16 rows; 0 = no narrow GEMM (`load_plan.mPath`).
    try testing.expect(load_plan.mPath(1, 5) == .gemv);
    try testing.expect(load_plan.mPath(4, 5) == .gemv);
    try testing.expect(load_plan.mPath(5, 5) != .gemv);
    try testing.expect(load_plan.mPath(8, 5) != .gemv);
    try testing.expect(load_plan.mPath(8, 9) == .gemv);
    try testing.expect(load_plan.mPath(9, 9) != .gemv);
    try testing.expect(load_plan.mPath(0, 0) != .gemv);
    try testing.expect(load_plan.mPath(1, 0) == .gemv);
    try testing.expect(load_plan.mPath(16, 0) == .gemv);
    try testing.expect(load_plan.mPath(17, 0) != .gemv);

    try testing.expectEqual(@as(c_int, 8640), pad64(@as(c_int, 8600)));
    try testing.expectEqual(@as(c_int, 6592), pad64(@as(c_int, 6552)));
    try testing.expectEqual(@as(c_int, 1088), pad64(@as(c_int, 1056)));
    try testing.expectEqual(@as(c_int, 0), @rem(@as(c_int, 8640 - 2048), 64));
}

test "mlx-free: hint8_trunk: every int8 GEMV, the fused q/k/v one included, takes GEMV_NSG2's one width rule" {
    const scope = registry.testScope();
    defer scope.end();
    try std.testing.expectEqual(@as(c_int, 4), gemvNsg(64));
    // 1: N <= 4096 (the int8 preset's value, which the fused q/k/v GEMV read as NSG 4 before).
    registry.testInt(.GEMV_NSG2, 1);
    try std.testing.expectEqual(@as(c_int, 2), gemvNsg(4096));
    try std.testing.expectEqual(@as(c_int, 4), gemvNsg(4097));
    registry.testInt(.GEMV_NSG2, 2);
    try std.testing.expectEqual(@as(c_int, 2), gemvNsg(10240));
    try std.testing.expectEqual(@as(c_int, 4), gemvNsg(10241));
    registry.testInt(.GEMV_NSG2, 3);
    try std.testing.expectEqual(@as(c_int, 2), gemvNsg(1 << 20));
}

test "mlx-free: hint8_trunk: an RF GEMV records TurboNAX's M-variant block (GEMV_M_BLOCK) on its own rows" {
    defer registry.testReset();
    const scope = registry.testScope();
    defer scope.end();
    var rec: registry.Record = .{};
    const s: registry.Settings = .{};
    try std.testing.expect(registry.install(&s, .{}, &rec) == null);
    defer registry.uninstall();
    // A prompt chunk of 4096 rows whose head runs one row: the head's GEMV takes the 16-lane block, not recorded.
    var f: registry.Fwd = .{ .phase = .prompt, .rows = 4096 };
    const prev = registry.enter(&f);
    defer registry.leave(prev);
    const i = @intFromEnum(registry.Id.GEMV_M_BLOCK);
    gemvMBlock(1);
    gemvMBlock(3);
    try std.testing.expectEqual(@as(u64, 0), rec.eligible[i][0] + rec.served[i][0]);
    gemvMBlock(4);
    gemvMBlock(16);
    try std.testing.expectEqual(@as(u64, 2), rec.served[i][0]);
    try std.testing.expectEqual(@as(u64, 2), rec.eligible[i][0]);
}

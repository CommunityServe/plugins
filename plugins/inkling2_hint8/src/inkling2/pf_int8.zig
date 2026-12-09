//! `INKLING2_HINT8_PF_INT8` (inexact, NAX only): Inkling 2's int8 accelerator for prompt chunks past
//! `kernels.packed_rows`, built at load beside the packed weights, which one row, verifies and batched slots keep.
//!   Level 1: the trunk's projections (`layers.TrunkSlot`) on w8a8's int8 GEMM: the input and the weight rotated by
//!            its block-256 Hadamard transform, one f32 scale a row each (`sdk/blocks/dit/w8a8.zig`).
//!   Level 2: level 1, and the routed experts on w8a8's grouped GEMM from an int8 copy of each bank
//!            (`experts_i8.zig`).
//! A prompt chunk's activations leave their producers rotated and quantized as the GEMM reads them: the inputs of q, k
//! and v from the int8 tail of `pre`'s and the later passes' `norm`'s row kernels (`kernels.streams`,
//! `kernels.normRows`), o's from its output gate (`gated_kernel`). A tail adds no arithmetic to the rows it follows:
//! the rows are main's, bit for bit, and the codes and scales are w8a8's `quantize` of them, bit for bit.
//! One owner decides what a load builds: `load_plan.Load.decide`, a pure function of the settings and the facts. The bill
//! (`engine.residentBytes`) and the builders (`trunkLoad`, `experts_i8.loadCopies`) both read
//! it, so the bill can over-bill but never under-bill. The embedding (a gather), the head, the router and the
//! message gates stay exact.

const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("mlx_serve").mlx;
const ops = @import("mlx_serve").mlx_ops;
const nax_gate = @import("mlx_serve").blocks.linear.verify_qmm_nax;
const log = @import("mlx_serve").log;
const w8a8 = @import("mlx_serve").blocks.dit.w8a8;
const turbonax = @import("turbonax");
const Owned = @import("../compat/llama_load.zig").Owned;
const config = @import("../../config.zig");
const registry = config.registry;
const layers = @import("layers.zig");
const kernels = @import("kernels.zig");
const experts_i8 = @import("experts_i8.zig");
const kernelSource = @import("../compat/kernel_source.zig").source;
const pad64 = @import("../hint8_types.zig").pad64;
const nowUs = @import("../compat/io_util.zig").nowUs;
const unitLast = kernels.unitLast;

const Graph = ops.Graph;
const Array = ops.Array;
const Config = config.Config;
const Layer = layers.Layer;
const Linear = layers.Linear;
const Slot = layers.TrunkSlot;
const Trunk8 = layers.Trunk8;
const gpa = std.heap.c_allocator;

const load_plan = @import("load_plan.zig");
/// The plan's facts, owner and decision live in `load_plan.zig` (the one decider the bill and the load call).
pub const Facts = load_plan.Facts;
pub const TrunkOwner = load_plan.TrunkOwner;
pub const Plan = load_plan.Plan;

/// The plan's int8 bytes at `c`'s shapes: the single active trunk owner plus experts.
pub fn planBytes(p: Plan, c: *const Config) u64 {
    const trunk_b: u64 = switch (p.trunk) {
        .none => 0,
        .pf_int8 => trunkBytes(c),
        .hint8_cached => config.hint8TrunkCachedBytes(c),
    };
    return trunk_b + (if (p.experts) experts_i8.copyBytes(c) else 0);
}

/// Whether a layer holds slot `s`: every layer its joined q | gate | r | sink and its output projection; a sliding
/// layer its joined k | v; a global layer, and a looped one (whose later passes give k and v their own inputs), its
/// k and v; a global layer its dynamic convs' kernel projections.
pub fn holds(global: bool, looped: bool, s: Slot) bool {
    return switch (s) {
        .q4, .o => true,
        .kv => !global,
        .k, .v => global or looped,
        .k_dyn, .v_dyn => global,
    };
}

/// (N, K) of slot `s` at `c`'s shapes.
pub fn shape(c: *const Config, s: Slot) [2]u64 {
    const h: u64 = c.hidden_size;
    const heads: u64 = c.num_attention_heads;
    const qw = heads * c.head_dim;
    const kvw = @as(u64, c.num_key_value_heads) * c.head_dim;
    return switch (s) {
        .q4 => .{ 2 * qw + heads * c.d_rel + heads, h },
        .kv => .{ 2 * kvw, h },
        .k, .v => .{ kvw, h },
        .k_dyn, .v_dyn => .{ @as(u64, c.num_key_value_heads) * c.sconv_kernel, h },
        .o => .{ h, qw },
    };
}

/// Bytes of slot `s`'s int8 copy at `c`'s shapes: a byte a weight and an f32 scale a row, the rows padded to 64; 0
/// for a K the rotation's block does not divide.
fn slotBytes(c: *const Config, s: Slot) u64 {
    const nk = shape(c, s);
    if (nk[1] % @as(u64, @intCast(w8a8.BLOCK)) != 0) return 0;
    return pad64(nk[0]) * (nk[1] + 4);
}

fn loopedLayer(c: *const Config, i: usize) bool {
    return c.core() > 0 and i >= c.core_start and i < c.core_end;
}

/// The level-1 bill: every layer's slots.
pub fn trunkBytes(c: *const Config) u64 {
    var b: u64 = 0;
    for (0..c.num_hidden_layers) |i| inline for (comptime std.enums.values(Slot)) |s| {
        if (holds(c.global[i], loopedLayer(c, i), s)) b += slotBytes(c, s);
    };
    return b;
}

/// The linear of slot `s` in layer `L`, where the layer has it.
fn linOf(L: *const Layer, s: Slot) ?*const Linear {
    const raw = L.rawTrunk() orelse return null;
    return switch (s) {
        .q4 => if (raw.join_q.built()) &raw.join_q.lin else null,
        .kv => if (raw.join_kv.built()) &raw.join_kv.lin else null,
        .k => &raw.k,
        .v => &raw.v,
        .k_dyn => if (L.k_conv == .dynamic) (if (L.k_conv.dynamic.proj) |*p| p else null) else null,
        .v_dyn => if (L.v_conv == .dynamic) (if (L.v_conv.dynamic.proj) |*p| p else null) else null,
        .o => &raw.o,
    };
}

/// The int8 copy of `l` for slot shape `want`: w8a8's, from an affine pack's weight (`fromAffine`), a dense one
/// (`fromDense`) or another quantized layout's dequantized values, its rows padded with zeros to the GEMM's 64-wide
/// tile. Null, named in the log, for a projection the GEMM or the bill does not take.
fn weightOf(st: mlx.mlx_stream, l: *const Linear, want: [2]u64) !?Trunk8 {
    if (l.ext != null or l.rht != null or l.ternary or l.bias.ctx != null or l.mode == .gguf) {
        log.info("[inkling2] PF_INT8: a trunk projection that is an outside, rotated, ternary, biased or GGUF weight keeps its dense weights\n", .{});
        return null;
    }
    const sh = ops.shape(l.w);
    if (sh.len != 2) return null;
    const n = sh[0];
    const k: c_int = if (l.s.ctx == null) sh[1] else ops.shape(l.s)[1] * @as(c_int, @intCast(l.group_size));
    if (@as(u64, @intCast(pad64(n))) != pad64(want[0]) or @as(u64, @intCast(k)) != want[1] or @rem(k, w8a8.BLOCK) != 0) {
        log.info("[inkling2] PF_INT8: a trunk projection off the bill's shape keeps its dense weights\n", .{});
        return null;
    }
    var w = if (l.s.ctx == null)
        try w8a8.Weight.fromDense(l.w, st)
    else if (l.mode == .affine and l.b.ctx != null)
        try w8a8.Weight.fromAffine(l.w, l.s, l.b, l.bits, l.group_size, st)
    else blk: {
        var g = Graph.init(gpa, st);
        defer g.deinit();
        const dq = try g.call(mlx.mlx_dequantize, .{ l.w, l.s, l.b, mlx.mlx_optional_int.some(@intCast(l.group_size)), mlx.mlx_optional_int.some(@intCast(l.bits)), l.mode.cstr(), Array{}, mlx.mlx_optional_dtype{ .value = .float32, .has_value = true } });
        break :blk try w8a8.Weight.fromDense(dq, st);
    };
    errdefer w.deinit();
    if (@rem(n, 64) != 0) try padRows(&w, st);
    return .{ .w = w, .n = n };
}

/// `w`'s rows padded with zero rows (and zero scales) to a multiple of 64.
fn padRows(w: *w8a8.Weight, st: mlx.mlx_stream) !void {
    var g = Graph.init(gpa, st);
    defer g.deinit();
    const extra = pad64(w.n) - w.n;
    const q = try g.contiguous(try g.concat(&.{ w.wq, try g.zeros(&.{ extra, w.k }, .int8) }, 0));
    const s = try g.concat(&.{ w.ws, try g.zeros(&.{extra}, .float32) }, 0);
    try ops.evalMany(&.{ q, s });
    const out: w8a8.Weight = .{ .wq = g.escape(q), .ws = g.escape(s), .n = w.n + extra, .k = w.k };
    w.deinit();
    w.* = out;
}

/// At load: the plan's int8 trunk projections into each layer's `trunk_accel` (`.pf_int8`), which `o` owns.
/// Fails where it built more than the bill holds (`trunkBytes`).
pub fn trunkLoad(o: *Owned, st: mlx.mlx_stream, c: *const Config, all: []Layer, plan: Plan) !void {
    if (plan.trunk != .pf_int8) return;
    const t0 = nowUs();
    var count: u32 = 0;
    var bytes: u64 = 0;
    for (all) |*L| {
        const raw = switch (L.trunk) {
            .raw => |r| r,
            else => return error.Inkling2UnsupportedLayout,
        };
        var slots: layers.Trunk8Slots = @splat(null);
        var any_slot = false;
        inline for (comptime std.enums.values(Slot)) |s| {
            if (holds(L.global, L.gates != null, s)) if (linOf(L, s)) |l| {
                if (try weightOf(st, l, shape(c, s))) |t| {
                    o.own(t.w.wq) catch |err| {
                        var w = t.w;
                        w.deinit();
                        return err;
                    };
                    o.own(t.w.ws) catch |err| {
                        _ = mlx.mlx_array_free(t.w.ws);
                        return err;
                    };
                    slots[@backingInt(s)] = t;
                    any_slot = true;
                    count += 1;
                    bytes += @as(u64, @intCast(t.w.n)) * (@as(u64, @intCast(t.w.k)) + 4);
                }
            };
        }
        if (any_slot) L.trunk = .{ .pf_int8_dual = .{ .raw = raw, .slots = slots } };
    }
    if (bytes > trunkBytes(c)) {
        log.err("[inkling2] PF_INT8 level {d}: built {d} bytes of int8 trunk projections, past the {d} the bill holds\n", .{ plan.level, bytes, trunkBytes(c) });
        return error.Inkling2Int8OverBill;
    }
    log.info("[inkling2] PF_INT8 level {d} built at load: trunk, {d} int8 projections ({d} layers), {d:.2} GB, {d:.0} ms\n", .{ plan.level, count, all.len, @as(f64, @floatFromInt(bytes)) / 1e9, @as(f64, @floatFromInt(nowUs() - t0)) / 1000 });
}

/// The GEMM test's planted bug: the input's rows a row late (read only in a test build).
pub var trunk_plant = false;

const rq_header = kernels.rq_header;
/// `gated` and the quantize of its rows in one launch.
pub const gated_kernel: kernels.Kernel = .{ .int8_rows = .{ .bit_test = "gpu-h8: int8 binding: the gated o-input quantize, plain and inline gate, is turbonax.quantizeI8 at I8-H256-RF" }, .slot = kernels.kernelSlot("pf_int8.gated_kernel"), .origin = .plugin, .rows = &.{.PF_INT8, .TRUNK}, .name = "msv_inkling2_gated_rq", .ins = &.{ "ATT", "GATE", "SIGNS" }, .outs = &.{ "XQ", "XS" }, .source = kernelSource("plugins/inkling2/kernels/gated_rq.metal"), .header = rq_header };
/// `gated` with inline sigmoid on raw `GP` (`[S, D]`, strided) and the quantize of its rows in one launch.
pub const gated_gp_kernel: kernels.Kernel = .{ .int8_rows = .{ .bit_test = "gpu-h8: int8 binding: the gated o-input quantize, plain and inline gate, is turbonax.quantizeI8 at I8-H256-RF" }, .slot = kernels.kernelSlot("pf_int8.gated_gp_kernel"), .origin = .plugin, .rows = &.{.GATE_INLINE},
    .name = "msv_inkling2_gated_gp_rq",
    .ins = &.{ "ATT", "GATE", "SIGNS" },
    .outs = &.{ "XQ", "XS" },
    .source = "#define INLINE_SIGMOID 1\n" ++ kernelSource("plugins/inkling2/kernels/gated_rq.metal"),
    .header = rq_header,
    .contiguous = false,
};

/// GATE_INLINE's handle, as `gatedActGp` takes it from the dispatch site that took the row (null: the gate holds the
/// sigmoid).
pub const GateInline = @TypeOf(registry.take(.GATE_INLINE));

/// w8a8's ±1 vector over `k` in `dt`, which the rotation of both sides of a GEMM reads.
pub fn signs(g: *const Graph, k: c_int, dt: ops.Dtype) !Array {
    return w8a8.signsFor(k, dt, g.s);
}

/// The int8 copies q, k and v read, from one input (`one`) or their own: null where the layer lacks one.
const Qkv = struct { q4: *const Trunk8, kv: ?*const Trunk8, k: ?*const Trunk8, v: ?*const Trunk8, kd: ?*const Trunk8, vd: ?*const Trunk8 };

fn qkvSlots(L: *const Layer, one: bool) ?Qkv {
    const q = Qkv{ .q4 = slot(L, .q4) orelse return null, .kv = if (one) slot(L, .kv) else null, .k = slot(L, .k), .v = slot(L, .v), .kd = slot(L, .k_dyn), .vd = slot(L, .v_dyn) };
    if (q.kv == null and (q.k == null or q.v == null)) return null;
    if (L.k_conv == .dynamic and (q.kd == null or q.vd == null)) return null;
    return q;
}

/// Whether a prompt chunk's `rows` rows are the int8 path's: past `kernels.packed_rows`, bf16 or f16, on a GPU stream.
fn takesRows(g: *const Graph, ld: kernels.Load, m: c_int, dt: ops.Dtype) bool {
    return ld == .prompt and mlx.streamIsGpu(g.s) and m > kernels.packed_rows and (dt == .bfloat16 or dt == .float16);
}

/// Whether a visit's q, k and v, off `inputs` (1 or 3) producer rows, take the int8 path: their producer then writes
/// the quantized rows (`kernels.preAt`).
pub fn takesQkv(g: *const Graph, ld: kernels.Load, L: *const Layer, m: c_int, inputs: c_int, dt: ops.Dtype) bool {
    return takesRows(g, ld, m, dt) and qkvSlots(L, inputs == 1) != null;
}

/// Whether a visit's output projection takes the int8 path: its read then comes ungated, for `gatedRows`.
pub fn takesO(g: *const Graph, ld: kernels.Load, L: *const Layer, m: c_int, dt: ops.Dtype) bool {
    return slot(L, .o) != null and takesRows(g, ld, m, dt);
}

/// The norm rows of a later pass's three streams `y` `[3, S, D]` f32 (`kernels.normRows`) with their int8 tail:
/// { X, XQ `[3, S, D]` int8, XS `[3, S]` f32 }. Null where no tail ran (the reader then quantizes X; a tail the
/// pipeline refuses is recorded on the trunk, at every such launch). Tests' entry; `kernels.preAt` takes
/// `normRowsOpts`.
pub fn normRows(g: *Graph, ld: kernels.Load, cfg: *const Config, consts: *const layers.Consts, y: Array, nw: [3]Array, dt: ops.Dtype) !?[3]Array {
    const o = try normRowsOpts(g, ld, cfg, consts, y, nw, dt, false);
    return if (o[1].ctx != null) o else null;
}

/// `normRows`, always X (written unless `skip_x` and the tail ran), with XQ and XS left empty where no tail ran. The
/// forward's record decides the norm's path (STREAM_ROW's gate: a prompt chunk past 32 rows on NAX); `ld` is kept
/// for the callers' signature.
pub fn normRowsOpts(g: *Graph, ld: kernels.Load, cfg: *const Config, consts: *const layers.Consts, y: Array, nw: [3]Array, dt: ops.Dtype, skip_x: bool) ![3]Array {
    _ = ld;
    const eps = if (consts.eps.ctx != null) consts.eps else try g.fromSlice(f32, &.{cfg.rms_norm_eps}, &.{1});
    var out: [2]Array = .{ .{}, .{} };
    const x = (try kernels.normRows(g, cfg, eps, y, nw, ops.shape(y)[0], dt, null, null, .{ .out = &out, .copy = .trunk, .skip_x = skip_x }, null))[0];
    return .{ x, out[0], out[1] };
}

/// The output projection of a prompt chunk's ungated attention rows `att` (`S * H * hd` values) under their output
/// gate `gate` (f32, as many): `gated` and the quantize in one launch, then the GEMM, `[1, S, hidden]`. Null where
/// the int8 path does not take them.
pub fn gatedRows(g: *Graph, ld: kernels.Load, L: *const Layer, att: Array, gate: Array) !?Array {
    return gatedRowsOpts(g, ld, L, att, gate, null);
}

/// `gatedRows`; `gate_inline` is GATE_INLINE's handle when `gate` is the raw gate projection whose sigmoid the quantize
/// computes inline (`gatedActGp`). A layer with no int8 copy of o leaves the rows to the cached trunk's path
/// (`hint8_trunk.gatedRowsOpts`), which records a declined inline gate.
pub fn gatedRowsOpts(g: *Graph, ld: kernels.Load, L: *const Layer, att: Array, gate: Array, gate_inline: GateInline) !?Array {
    const t = slot(L, .o) orelse return null;
    const n = mlx.mlx_array_size(att);
    const k: usize = @intCast(t.w.k);
    const g_dt = ops.dtype(gate);
    if (n % k != 0 or mlx.mlx_array_size(gate) != n or (g_dt != .float32 and g_dt != .float16 and g_dt != .bfloat16)) return null;
    const m: c_int = @intCast(n / k);
    const dt = ops.dtype(att);
    if (!takesO(g, ld, L, m, dt)) return null;
    const act = (if (gate_inline) |lv| try gatedActGp(g, lv, att, gate, t.w.k) else try gatedAct(g, att, gate, t.w.k)) orelse return null;
    return try applyAs(g, act, t, dt, &.{ 1, m });
}

/// `quantized(gated(att, gate))` in one launch (`gated_rq.metal`), rows of `k`; `g` owns it. Null (recorded on the
/// trunk, at every such launch) where the pipeline refuses the threadgroup.
pub fn gatedAct(g: *Graph, att: Array, gate: Array, k: c_int) !?w8a8.Act {
    const m: c_int = @intCast(mlx.mlx_array_size(att) / @as(usize, @intCast(k)));
    const dt = ops.dtype(att);
    const tg_x: c_int = if (@rem(@divExact(k, 256), 6) == 0) 192 else 256;
    const o = kernels.launchGrid(g, &gated_kernel, &.{ att, gate, try signs(g, k, dt) }, 2, .{
        .{ .shape = &.{ m, k }, .dtype = .int8 },
        .{ .shape = &.{m}, .dtype = .float32 },
    }, .{ tg_x, m, 1 }, .{ tg_x, 1, 1 }, &.{ .{ "T", .{ .dtype = dt } }, .{ "D", .{ .int = k } } }) catch |e| if (e == error.ThreadLimit) {
        load_plan.refusedBy(.trunk, "the pipeline refuses the gated quantize's threadgroup: o's unfused path serves");
        return null;
    } else return e;
    return .{ .xq = o[0], .xs = o[1] };
}

/// `quantized(gated(att, sigmoid(gp)))` in one launch (`gated_rq.metal` with `INLINE_SIGMOID=1`), rows of `k`,
/// reading strided 2D `gp` `[m, k]` directly without materializing `GATE`; `g` owns it. `lv` is GATE_INLINE's handle
/// (the dispatch site took the row and skipped the gate's materialization). Null, the refusal recorded on `lv`, where
/// `gp` is incompatible or the threadgroup is refused.
pub fn gatedActGp(g: *Graph, lv: anytype, att: Array, gp: Array, k: c_int) !?w8a8.Act {
    if (k <= 0 or @rem(k, 256) != 0) {
        lv.refused("the inline gate needs K % 256");
        return null;
    }
    const n = mlx.mlx_array_size(att);
    const k_usize: usize = @intCast(k);
    if (n == 0 or n % k_usize != 0) {
        lv.refused("the attention rows are not whole rows of K");
        return null;
    }
    const m: c_int = @intCast(n / k_usize);
    const gp_ndim = mlx.mlx_array_ndim(gp);
    const gp_sh = ops.shape(gp);
    const gp_ok = (gp_ndim == 2 and gp_sh[0] == m and gp_sh[1] == k) or
        (gp_ndim == 3 and gp_sh[0] == 1 and gp_sh[1] == m and gp_sh[2] == k);
    if (!gp_ok or !unitLast(gp)) {
        lv.refused("the raw gate is not a unit-stride [S, K] view");
        return null;
    }
    const dt = ops.dtype(att);
    const g_dt = ops.dtype(gp);
    if ((dt != .bfloat16 and dt != .float16) or (g_dt != .float32 and g_dt != .float16 and g_dt != .bfloat16)) {
        lv.refused("the inline gate takes bf16 or f16 rows and an f32, f16 or bf16 gate");
        return null;
    }
    const att_c = try g.contiguous(att);
    const sig_c = try g.contiguous(try signs(g, k, dt));
    const tg_x: c_int = if (@rem(@divExact(k, 256), 6) == 0) 192 else 256;
    // The gate rounded as main's prep would store it (the prep skipped GATE for this call: its vec4 kernel, a prompt
    // chunk); GATE_FP16's handle carries the f16 choice.
    const grt = kernels.prepGateDt(true);
    const o = kernels.launchGrid(g, &gated_gp_kernel, &.{ att_c, gp, sig_c }, 2, .{
        .{ .shape = &.{ m, k }, .dtype = .int8 },
        .{ .shape = &.{m}, .dtype = .float32 },
    }, .{ tg_x, m, 1 }, .{ tg_x, 1, 1 }, &.{ .{ "T", .{ .dtype = dt } }, .{ "D", .{ .int = k } }, .{ "GRT", grt } }) catch |e| if (e == error.ThreadLimit) {
        lv.refused("the pipeline refuses the inline gate's threadgroup");
        return null;
    } else return e;
    return .{ .xq = o[0], .xs = o[1] };
}

/// Whether `x` (`[..., K]`) is a prompt chunk's rows the int8 path takes: past `kernels.packed_rows`, bf16 or f16, on
/// a GPU stream.
fn takes(g: *const Graph, ld: kernels.Load, x: Array) bool {
    const sh = ops.shape(x);
    if (ld != .prompt or !mlx.streamIsGpu(g.s) or sh.len == 0) return false;
    const dt = ops.dtype(x);
    if (dt != .bfloat16 and dt != .float16) return false;
    return mlx.mlx_array_size(x) / @as(usize, @intCast(sh[sh.len - 1])) > kernels.packed_rows;
}

/// `x` `[..., K]` rotated and quantized as w8a8's GEMM reads it (one row a row of x). The caller frees it.
fn quantized(g: *Graph, x: Array) !w8a8.Act {
    const sh = ops.shape(x);
    const k = sh[sh.len - 1];
    const m: c_int = @intCast(mlx.mlx_array_size(x) / @as(usize, @intCast(k)));
    var x2 = try g.reshape(x, &.{ m, k });
    if (comptime builtin.is_test) {
        if (trunk_plant) x2 = try g.concat(&.{ try g.sliceAxis(x2, 0, 1, m), try g.sliceAxis(x2, 0, 0, 1) }, 0);
    }
    return w8a8.quantize(x2, g.s);
}

/// `act` (of `x`) times `t`: `[..., n]` in x's dtype.
fn apply(g: *Graph, act: w8a8.Act, t: *const Trunk8, x: Array) !Array {
    const sh = ops.shape(x);
    return applyAs(g, act, t, ops.dtype(x), sh[0 .. sh.len - 1]);
}

/// `act` times `t`: `[lead..., n]` in `dt`.
fn applyAs(g: *Graph, act: w8a8.Act, t: *const Trunk8, dt: ops.Dtype, lead: []const c_int) !Array {
    const m_dim = ops.shape(act.xq)[0];
    const y_raw = if (turbonax.nax() and turbonax.refusal(.int8, turbonax.configFor(.int8, m_dim, t.w.n, t.w.k), act.xq, t.w.wq, act.xs, t.w.ws, dt) == null)
        try turbonax.gemmI8(act.xq, act.xs, t.w.wq, t.w.ws, dt, g.s)
    else blk: {
        load_plan.refusedBy(.trunk, "TurboNAX refuses the int8 GEMM: w8a8's GEMM serves");
        break :blk try w8a8.gemm(act, &t.w, dt, false, g.s);
    };
    const y = try g.adopt(y_raw);
    var osh: [8]c_int = undefined;
    @memcpy(osh[0..lead.len], lead);
    osh[lead.len] = t.w.n;
    const yr = try g.reshape(y, osh[0 .. lead.len + 1]);
    return if (t.n == t.w.n) yr else g.sliceAxis(yr, lead.len, 0, t.n);
}

fn slot(L: *const Layer, s: Slot) ?*const Trunk8 {
    return L.pfSlot(s);
}

/// Slot `s` of `L` over a prompt chunk's rows `x`; null (the caller's exact path) where the layer holds no int8 copy
/// of it or the rows are not the int8 path's.
pub fn rows(g: *Graph, ld: kernels.Load, L: *const Layer, s: Slot, x: Array) !?Array {
    const t = slot(L, s) orelse return null;
    if (!takes(g, ld, x) or t.w.k != ops.shape(x)[ops.shape(x).len - 1]) return null;
    var act = try quantized(g, x);
    defer act.deinit();
    return try apply(g, act, t, x);
}

/// `layers.projections` of a prompt chunk on the int8 copies, each distinct input quantized once: q | gate | r |
/// sink, then k | v off one input or k and v off their own, then a global layer's conv taps. `pre`: the inputs' rows
/// as their producer quantized them (`[J, S, K]` int8, `[J, S]` f32, row j of input j). Null (the exact path) where a
/// slot the call needs has no copy or the rows are not the int8 path's.
pub fn projections(g: *Graph, ld: kernels.Load, L: *const Layer, qkv: [3]Array, pre: ?[2]Array) !?layers.Projections {
    for (qkv) |x| if (!takes(g, ld, x) or ops.dtype(x) != ops.dtype(qkv[0])) return null;
    const one = qkv[1].ctx == qkv[0].ctx and qkv[2].ctx == qkv[0].ctx;
    const sl = qkvSlots(L, one) orelse return null;
    // The quantized input each of q, k and v reads: one per distinct array.
    var acts: [3]?w8a8.Act = .{ null, null, null };
    defer if (pre == null) for (&acts) |*a| if (a.*) |*x| x.deinit();
    var at: [3]usize = .{ 0, 1, 2 };
    for (0..3) |i| {
        for (0..i) |j| if (qkv[j].ctx == qkv[i].ctx) {
            at[i] = at[j];
            break;
        };
        if (at[i] == i) acts[i] = if (pre) |p| try produced(g, p, i) else try quantized(g, qkv[i]);
    }
    const raw = L.rawTrunk() orelse return null;
    var proj: [6]Array = undefined;
    const yq = try apply(g, acts[0].?, sl.q4, qkv[0]);
    for (proj[0..4], 0..) |*x, i| x.* = try raw.join_q.part(g, yq, i);
    if (sl.kv) |t| {
        const y = try apply(g, acts[0].?, t, qkv[0]);
        for (proj[4..6], 0..) |*x, i| x.* = try raw.join_kv.part(g, y, i);
    } else {
        proj[4] = try apply(g, acts[at[1]].?, sl.k.?, qkv[1]);
        proj[5] = try apply(g, acts[at[2]].?, sl.v.?, qkv[2]);
    }
    const dyn: ?[2]Array = if (L.k_conv == .dynamic) .{ try apply(g, acts[at[1]].?, sl.kd.?, qkv[1]), try apply(g, acts[at[2]].?, sl.vd.?, qkv[2]) } else null;
    return .{ .proj = proj, .dyn = dyn };
}

/// Input `j`'s rows of a producer's quantized rows `p`, as w8a8's GEMM reads them; `g` owns them.
fn produced(g: *Graph, p: [2]Array, j: usize) !w8a8.Act {
    const sh = ops.shape(p[0]);
    const at: c_int = @intCast(j);
    return .{ .xq = try g.reshape(try g.sliceAxis(p[0], 0, at, at + 1), &.{ sh[1], sh[2] }), .xs = try g.reshape(try g.sliceAxis(p[1], 0, at, at + 1), &.{sh[1]}) };
}

// ---- tests ----

const testing = std.testing;

/// Inkling 2 Mini's shapes: 24 layers, the middle 12 looped, every fourth global (a stand-in pattern: the bill counts
/// what each kind holds).
fn miniConfig() Config {
    var c: Config = undefined;
    c.hidden_size = 2304;
    c.num_hidden_layers = 24;
    c.num_attention_heads = 24;
    c.num_key_value_heads = 8;
    c.head_dim = 128;
    c.d_rel = 16;
    c.sconv_kernel = 4;
    c.num_experts = 128;
    c.moe_intermediate_size = 1152;
    c.core_start = 6;
    c.core_end = 18;
    c.passes = 3;
    c.quant = .{};
    c.global = @splat(false);
    for (0..24) |i| c.global[i] = i % 4 == 3;
    return c;
}

/// The settings `env` resolves to (a test's own: a refusal fails it).
fn settingsOf(env: []const []const u8) registry.Settings {
    return switch (registry.resolve(env)) {
        .ok => |s| s,
        .refused => |why| std.debug.panic("test settings refused: {s}", .{why}),
    };
}

/// The plan of a legacy PF_INT8 level alone (TRUNK=pf1 with it, as `registry.rules` asks; MOE off).
fn levelPlan(lv: u32, f: Facts) Plan {
    const s = switch (lv) {
        0 => settingsOf(&.{}),
        1 => settingsOf(&.{ registry.prefix ++ "TRUNK=pf1", registry.prefix ++ "PF_INT8=1" }),
        else => settingsOf(&.{ registry.prefix ++ "TRUNK=pf1", registry.prefix ++ "PF_INT8=2" }),
    };
    return Plan.forSettings(&s, f);
}

// Bar: level 0 builds and bills nothing; level 1 bills the trunk, level 2 the trunk and the experts' copies; a
// declined, non-NAX or CPU load is inert and bills nothing.
test "mlx-free: pf_int8 plan bills nothing at level 0, the trunk at level 1, the trunk and experts at level 2" {
    const c = miniConfig();
    {
        const p = levelPlan(0, .{});
        try testing.expect(p.trunk == .none and !p.experts and p.inert == null);
        try testing.expectEqual(@as(u64, 0), planBytes(p, &c));
    }
    // Per layer: q | gate | r | sink 6,592 x 2,308 and o 2,304 x 3,076; a sliding layer k | v 2,048 x 2,308; a global
    // or looped one k and v 1,024 x 2,308 each; a global one two conv projections 64 x 2,308.
    const q4o: u64 = 6592 * 2308 + 2304 * 3076;
    const kv: u64 = 2048 * 2308;
    const kandv: u64 = 2 * 1024 * 2308;
    const taps: u64 = 2 * 64 * 2308;
    var want: u64 = 0;
    for (0..24) |i| {
        const global = i % 4 == 3;
        const loop = i >= 6 and i < 18;
        want += q4o + (if (global) 0 else kv) + (if (global or loop) kandv else 0) + (if (global) taps else 0);
    }
    try testing.expectEqual(want, trunkBytes(&c));
    try testing.expectEqual(want, planBytes(levelPlan(1, .{}), &c));
    try testing.expectEqual(want + 24_517_804_032, planBytes(levelPlan(2, .{}), &c));
    for ([_]Facts{ .{ .accel = false }, .{ .nax = false }, .{ .gpu = false } }) |f| {
        const p = levelPlan(2, f);
        try testing.expect(p.inert != null and p.trunk == .none and !p.experts);
        try testing.expectEqual(@as(u64, 0), planBytes(p, &c));
    }
}

test "mlx-free: pf_int8 plan gives one exclusive trunk owner" {
    const c = miniConfig();
    const cached = settingsOf(&.{ registry.prefix ++ "TRUNK=cached", registry.prefix ++ "MOE=pf2" });
    const p_cached = Plan.forSettings(&cached, .{});
    try testing.expectEqual(TrunkOwner.hint8_cached, p_cached.trunk);
    try testing.expect(p_cached.experts);
    try testing.expectEqual(config.hint8TrunkCachedBytes(&c) + experts_i8.copyBytes(&c), planBytes(p_cached, &c));

    const legacy = settingsOf(&.{ registry.prefix ++ "TRUNK=pf1", registry.prefix ++ "PF_INT8=2" });
    const p_legacy = Plan.forSettings(&legacy, .{});
    try testing.expectEqual(TrunkOwner.pf_int8, p_legacy.trunk);
    try testing.expect(p_legacy.experts);
    try testing.expectEqual(trunkBytes(&c) + experts_i8.copyBytes(&c), planBytes(p_legacy, &c));
}

/// The f64 product of `x` `[m, k]` and `w` `[n, k]` at every `stride`th output column, over `want`'s rms: the int8
/// path's relative error there.
fn relError(got: []const f32, x: []const f32, w: []const f32, m: usize, k: usize, n: usize, stride: usize) f64 {
    var d2: f64 = 0;
    var w2: f64 = 0;
    for (0..m) |r| {
        var col: usize = 0;
        while (col < n) : (col += stride) {
            var y: f64 = 0;
            for (x[r * k ..][0..k], w[col * k ..][0..k]) |a, b| y += @as(f64, a) * b;
            const e = @as(f64, got[r * n + col]) - y;
            d2 += e * e;
            w2 += y * y;
        }
    }
    return @sqrt(d2 / w2);
}

fn hostF32(g: *Graph, x: Array) ![]const f32 {
    const f = try g.astype(x, .float32);
    try ops.eval(f);
    return (mlx.mlx_array_data_float32(f) orelse return error.NoData)[0..mlx.mlx_array_size(f)];
}

// Bar: a joined q | gate | r | sink projection (6,552 rows, padded to 6,592) on the int8 path, from a dense bf16
// weight and from its 8-bit affine pack, is within w8a8's own bound (relative rms 0.02) of the f64 product of a bf16
// input with outlier channels, at 300 rows; the planted control (the input's rows a row late) is past it.
test "gpu-h8: pf_int8: a trunk projection on the int8 path stays within w8a8's bound of the f64 product" {
    try kernels.gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !w8a8.nax()) return error.SkipZigTest;
    const st = mlx.gpuStream();
    var g = Graph.init(gpa, st);
    defer g.deinit();
    const m: c_int = 300;
    const k: c_int = 2304;
    const n: c_int = 6552;
    const kx = try g.call(mlx.mlx_random_key, .{0x7a});
    const xr = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 1, m, k }, 3, .float32, 0, 1, kx });
    var gain: [2304]f32 = undefined;
    for (&gain, 0..) |*v, i| v.* = if (i % 197 == 3) 20.0 else 1.0;
    const x = try g.astype(try g.mul(xr, try g.fromSlice(f32, &gain, &.{k})), .bfloat16);
    const kw = try g.call(mlx.mlx_random_key, .{0x7b});
    const w = try g.astype(try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ n, k }, 2, .float32, 0, 0.02, kw }), .bfloat16);
    var qv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qv);
    try mlx.check(mlx.mlx_quantize(&qv, w, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{}, st));
    var parts: [3]Array = undefined;
    for (&parts, 0..) |*p, i| {
        var a = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&a, qv, i));
        p.* = try g.adopt(a);
    }
    const affine: Linear = .{ .w = parts[0], .s = parts[1], .b = parts[2], .bits = 8, .group_size = 64, .mode = .affine };
    const dense: Linear = .{ .w = w };
    const want = [2]u64{ @intCast(n), @intCast(k) };
    const xh = try hostF32(&g, x);
    const wd = try hostF32(&g, w);
    const wa = try hostF32(&g, try g.call(mlx.mlx_dequantize, .{ parts[0], parts[1], parts[2], mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", Array{}, mlx.mlx_optional_dtype{ .value = .float32, .has_value = true } }));
    var L: Layer = undefined;
    var slots: layers.Trunk8Slots = @splat(null);
    L.trunk = .{ .pf_int8_dual = .{ .raw = .{}, .slots = slots } };
    var errs: [3]f64 = undefined;
    for ([_]*const Linear{ &dense, &affine, &dense }, [_][]const f32{ wd, wa, wd }, [_]bool{ false, false, true }, &errs) |l, wh, plant, *e| {
        var t = (try weightOf(st, l, want)) orelse return error.TestUnexpectedResult;
        defer t.w.deinit();
        try testing.expectEqual(@as(c_int, 6592), t.w.n);
        L.trunk.pf_int8_dual.slots[@backingInt(Slot.q4)] = t;
        _ = &slots;
        trunk_plant = plant;
        defer trunk_plant = false;
        const y = (try rows(&g, .prompt, &L, .q4, x)) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(n, ops.shape(y)[2]);
        e.* = relError(try hostF32(&g, try g.contiguous(y)), xh, wh, @intCast(m), @intCast(k), @intCast(n), 7);
    }
    std.debug.print("[inkling2 pf_int8] trunk projection vs f64: dense {d:.4}, 8-bit affine {d:.4}, planted {d:.4} (bound 0.02)\n", .{ errs[0], errs[1], errs[2] });
    try testing.expect(errs[0] < 0.02 and errs[1] < 0.02);
    try testing.expect(errs[2] > 0.02);
    // A step's rows and a call at or under `packed_rows` keep the exact path.
    try testing.expect((try rows(&g, .step, &L, .q4, x)) == null);
    try testing.expect((try rows(&g, .prompt, &L, .q4, try g.sliceAxis(x, 1, 0, kernels.packed_rows))) == null);
}

/// `x` as f32 on the host, any dtype (int8 codes exactly).
fn hostAny(g: *Graph, x: Array) ![]const f32 {
    return hostF32(g, try g.contiguous(x));
}

/// Whether `got` is w8a8's `quantize` of `x` `[..., K]` to the bit: its codes and its scales.
fn sameCodes(g: *Graph, got: w8a8.Act, x: Array) !bool {
    var want = try quantized(g, x);
    defer want.deinit();
    const wq = try hostAny(g, want.xq);
    const ws = try hostAny(g, want.xs);
    const gq = try hostAny(g, got.xq);
    const gs = try hostAny(g, got.xs);
    if (wq.len != gq.len or ws.len != gs.len) return false;
    return std.mem.eql(u8, std.mem.sliceAsBytes(wq), std.mem.sliceAsBytes(gq)) and std.mem.eql(u8, std.mem.sliceAsBytes(ws), std.mem.sliceAsBytes(gs));
}

fn rnd(g: *Graph, seed: u64, sh: []const c_int, dt: ops.Dtype, sd: f32) !Array {
    const k = try g.call(mlx.mlx_random_key, .{0x7100 + seed});
    return g.call(mlx.mlx_random_normal, .{ sh.ptr, sh.len, dt, 0, sd, k });
}

// Bar: on an M5, each producer's twin (`pre` on a first pass with 1 and 3 inputs, a later pass's `norm`, the output
// gate) writes main's bf16 rows bit for bit and, to the bit, w8a8's `quantize` of them: the int8 codes and the
// scales the unfused level-1 call (`quantized`) makes, with an outlier channel; the planted control (the unfused call
// on rows a row late) is caught; the output projection off the fused rows is the unfused one's bytes.
test "gpu-h8: pf_int8: the producers' twins write w8a8's codes and scales of main's rows" {
    try kernels.gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !w8a8.nax()) return error.SkipZigTest;
    const st = mlx.gpuStream();
    var g = Graph.init(gpa, st);
    defer g.deinit();
    var c = miniConfig();
    c.rms_norm_eps = 1e-6;
    const d: c_int = @intCast(c.hidden_size);
    const m: c_int = 300;
    // A lever's gate reads the running forward's facts, and a lever with a per-call gate is taken only in a forward:
    // the producers run in a prompt forward of these rows.
    var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(m) };
    const prev_fwd = registry.enter(&fwd);
    defer registry.leave(prev_fwd);
    var gain: [2304]f32 = undefined;
    for (&gain, 0..) |*v, i| v.* = if (i % 197 == 3) 20.0 else 1.0;
    const outlier = try g.fromSlice(f32, &gain, &.{d});
    const h = try g.astype(try g.mul(try rnd(&g, 0, &.{ 1, m, d }, .float32, 1), outlier), .bfloat16);
    const blk = try rnd(&g, 1, &.{ 1, m, 2, d }, .float32, 1);
    var nw: [3]Array = undefined;
    for (&nw, 0..) |*w, i| w.* = try g.astype(try g.addScalar(try rnd(&g, 2 + i, &.{d}, .float32, 0.1), 1.0), .bfloat16);
    var checked: u32 = 0;
    for ([_]c_int{ 1, 3 }) |inputs| {
        const qy = try rnd(&g, 10 + @as(u64, @intCast(inputs)), &.{ d, inputs }, .float32, 0.02);
        var rq: [2]Array = .{ .{}, .{} };
        const twin = try kernels.streams(&g, &c, null, h, blk, qy, nw, inputs, null, &rq);
        const base = try kernels.streams(&g, &c, null, h, blk, qy, nw, inputs, null, null);
        try testing.expect(rq[0].ctx != null);
        try testing.expectEqualSlices(f32, try hostAny(&g, base[0]), try hostAny(&g, twin[0]));
        for (0..@intCast(inputs)) |j| {
            const x = try g.sliceAxis(base[0], 0, @intCast(j), @intCast(j + 1));
            try testing.expect(try sameCodes(&g, try produced(&g, rq, j), x));
            trunk_plant = true;
            defer trunk_plant = false;
            try testing.expect(!try sameCodes(&g, try produced(&g, rq, j), x));
            checked += 1;
        }
    }
    const y = try rnd(&g, 20, &.{ 3, m, d }, .float32, 2);
    var consts: layers.Consts = .{};
    const twin = (try normRows(&g, .prompt, &c, &consts, y, nw, .bfloat16)) orelse return error.TestUnexpectedResult;
    const base = (try kernels.normAt(&g, .prompt, &c, y, nw, 3, .bfloat16, null))[0];
    try testing.expectEqualSlices(f32, try hostAny(&g, base), try hostAny(&g, twin[0]));
    for (0..3) |j| {
        const x = try g.sliceAxis(base, 0, @intCast(j), @intCast(j + 1));
        try testing.expect(try sameCodes(&g, try produced(&g, .{ twin[1], twin[2] }, j), x));
        checked += 1;
    }
    // The output gate over a read [1, S, H, hd]: its codes, then the output projection off them.
    const heads: c_int = @intCast(c.num_attention_heads);
    const hd: c_int = @intCast(c.head_dim);
    const qw = heads * hd;
    const att = try g.astype(try rnd(&g, 30, &.{ 1, m, heads, hd }, .float32, 1), .bfloat16);
    const gate = try g.call(mlx.mlx_sigmoid, .{try rnd(&g, 31, &.{m * qw}, .float32, 2)});
    const ga = try kernels.gated(&g, att, gate, m);
    const act = (try gatedAct(&g, att, gate, qw)) orelse return error.TestUnexpectedResult;
    try testing.expect(try sameCodes(&g, act, ga));
    trunk_plant = true;
    try testing.expect(!try sameCodes(&g, act, ga));
    trunk_plant = false;
    checked += 1;
    const w = try g.astype(try rnd(&g, 32, &.{ d, qw }, .float32, 0.02), .bfloat16);
    var t = (try weightOf(st, &.{ .w = w }, .{ @intCast(d), @intCast(qw) })) orelse return error.TestUnexpectedResult;
    defer t.w.deinit();
    var L: Layer = undefined;
    var slots: layers.Trunk8Slots = @splat(null);
    slots[@backingInt(Slot.o)] = t;
    L.trunk = .{ .pf_int8_dual = .{ .raw = .{}, .slots = slots } };
    const fused = (try gatedRows(&g, .prompt, &L, att, gate)) orelse return error.TestUnexpectedResult;
    const unfused = (try rows(&g, .prompt, &L, .o, ga)) orelse return error.TestUnexpectedResult;
    try testing.expectEqualSlices(c_int, ops.shape(unfused), ops.shape(fused));
    try testing.expectEqualSlices(f32, try hostAny(&g, unfused), try hostAny(&g, fused));
    // A step's rows and rows at or under `packed_rows` keep the unfused path.
    try testing.expect((try gatedRows(&g, .step, &L, att, gate)) == null);
    try testing.expect(!takesO(&g, .prompt, &L, kernels.packed_rows, .bfloat16));
    std.debug.print("[inkling2 pf_int8] fused producers: {d} inputs' codes and scales equal w8a8's quantize of main's rows; the output projection's bytes equal\n", .{checked});
}

/// A row kernel family (`kernels.rowFamily`): the vec4 kernels at TG 288 (STREAM_VEC4=1) or TG 192 (=2), or the scalar
/// ones (=0). The norm has the scalar family only.
const Family = enum { vec4_288, vec4_192, scalar };

/// A launch of a row site with its inputs: `pre` (a first pass), the later passes' `norm`, the `mid` (MSG 0).
const Twin = union(enum) {
    pre: struct { h: Array, blk: ?Array, qy: Array, nw: [3]Array, inputs: c_int },
    norm: struct { y: Array, nw: [3]Array, n: c_int },
    mid: kernels.MidIn,
};

/// Whether `a` and `b` hold the same values bit for bit (as f32 on the host: exact for bf16, f16 and f32).
fn sameBits(g: *Graph, a: Array, b: Array) !bool {
    const ah = try hostAny(g, a);
    const bh = try hostAny(g, b);
    return ah.len == bh.len and std.mem.eql(u8, std.mem.sliceAsBytes(ah), std.mem.sliceAsBytes(bh));
}

/// The threadgroup of the family `kernels.rowFamily` picks for `site` on the running forward (null: the scalar one).
fn familyTg(site: kernels.RowSite, d: c_int) ?c_int {
    return if (kernels.rowFamily(site, d)) |f| f.tg else null;
}

/// The twin invariant at one site and family, under the settings the test serves, in the caller's forward (its rows
/// are the launch's): the launch with its int8 tail (RQ 1) writes every row output of the launch without it (RQ 0)
/// bit for bit, and its codes and scales are w8a8's quantize of those rows bit for bit. The family is checked first,
/// so a test cannot pass on the other one. A tail that did not run (a refused pipeline included) leaves `rq` empty.
fn expectTwin(g: *Graph, c: *const Config, site: Twin, family: Family) !void {
    const stream_vec4: i64 = switch (family) {
        .vec4_288 => 1,
        .vec4_192 => 2,
        .scalar => 0,
    };
    registry.testInt(.STREAM_VEC4, stream_vec4);
    const want_tg: ?c_int = switch (family) {
        .vec4_288 => 288,
        .vec4_192 => 192,
        .scalar => null,
    };
    const d: c_int = @intCast(c.hidden_size);
    const eps = try g.fromSlice(f32, &.{c.rms_norm_eps}, &.{1});
    var rq: [2]Array = .{ .{}, .{} };
    var with: [3]Array = undefined;
    var without: [3]Array = undefined;
    var x: Array = undefined;
    var n: usize = undefined;
    switch (site) {
        .pre => |p| {
            try testing.expectEqual(want_tg, familyTg(.pre, d));
            const a = try kernels.streams(g, c, null, p.h, p.blk, p.qy, p.nw, p.inputs, null, &rq);
            const b = try kernels.streams(g, c, null, p.h, p.blk, p.qy, p.nw, p.inputs, null, null);
            with = .{ a[0], a[1], a[0] };
            without = .{ b[0], b[1], b[0] };
            x = b[0];
            n = @intCast(p.inputs);
        },
        .norm => |p| {
            try testing.expectEqual(@as(?c_int, null), familyTg(.norm, d));
            const a = try kernels.normRows(g, c, eps, p.y, p.nw, p.n, .bfloat16, null, null, .{ .out = &rq, .copy = .trunk }, null);
            const b = try kernels.normRows(g, c, eps, p.y, p.nw, p.n, .bfloat16, null, null, null, null);
            with = .{ a[0], a[0], a[0] };
            without = .{ b[0], b[0], b[0] };
            x = b[0];
            n = @intCast(p.n);
        },
        .mid => |m| {
            const s = ops.shape(m.ins[0])[1];
            try testing.expectEqual(want_tg, familyTg(.mid, d));
            const a = try kernels.midRows(g, c, s, m, .{ .out = &rq, .copy = .experts });
            const b = try kernels.midRows(g, c, s, m, null);
            with = .{ a[0], a[1], a[2] };
            without = .{ b[0], b[1], b[2] };
            x = b[1];
            n = 1;
            rq = .{ try g.reshape(rq[0], &.{ 1, s, d }), try g.reshape(rq[1], &.{ 1, s }) };
        },
    }
    try testing.expect(rq[0].ctx != null);
    for (with, without) |a, b| try testing.expect(try sameBits(g, a, b));
    for (0..n) |j| {
        const xj = try g.sliceAxis(x, 0, @intCast(j), @intCast(j + 1));
        try testing.expect(try sameCodes(g, try produced(g, rq, j), xj));
    }
}

// Bar (the twin invariant): at every row site (`pre` with 1 and 3 inputs, f32 and bf16 blocks; the later passes'
// `norm` with 1 and 3 streams of f32 and bf16; the `mid` with and without a block boundary, f32 and bf16 blocks and
// norms) and in every family (vec4 at TG 288 and 192, scalar; the norm's scalar only), under the defaults and under the
// int8 preset, a launch's int8 tail leaves its rows bit for bit those of the launch without it, and its codes and
// scales are w8a8's quantize of them bit for bit.
test "gpu-h8: pf_int8: expectTwin: an int8 tail leaves its kernel's rows unchanged and writes w8a8's codes of them" {
    try kernels.gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !w8a8.nax()) return error.SkipZigTest;
    const scope = registry.testScope();
    defer scope.end();
    const st = mlx.gpuStream();
    var g = Graph.init(gpa, st);
    defer g.deinit();
    var c = miniConfig();
    c.rms_norm_eps = 1e-6;
    const d: c_int = @intCast(c.hidden_size);
    const m: c_int = 300;
    // A lever's gate reads the running forward's facts, and a lever with a per-call gate is taken only in a forward:
    // every launch runs in a prompt chunk's forward of these rows (STREAM_VEC4's rows >= STREAM_VEC4_MIN_S, STREAM_ROW's
    // prompt chunk past 32 rows, WIDE_ONE_TG's 64 rows and more), the gates each family's path reads.
    var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(m) };
    const prev_fwd = registry.enter(&fwd);
    defer registry.leave(prev_fwd);
    const kt: c_int = @intCast(c.sconv_kernel);
    var gain: [2304]f32 = undefined;
    for (&gain, 0..) |*v, i| v.* = if (i % 197 == 3) 20.0 else 1.0;
    const outlier = try g.fromSlice(f32, &gain, &.{d});
    const h = try g.astype(try g.mul(try rnd(&g, 50, &.{ 1, m, d }, .float32, 1), outlier), .bfloat16);
    const blk = try rnd(&g, 51, &.{ 1, m, 2, d }, .float32, 1);
    const blk_bf = try g.astype(blk, .bfloat16);
    var nw: [3]Array = undefined;
    for (&nw, 0..) |*w, i| w.* = try g.astype(try g.addScalar(try rnd(&g, 52 + i, &.{d}, .float32, 0.1), 1.0), .bfloat16);
    const qy1 = try rnd(&g, 55, &.{ d, 1 }, .float32, 0.02);
    const qy3 = try rnd(&g, 56, &.{ d, 3 }, .float32, 0.02);
    const y3 = try rnd(&g, 57, &.{ 3, m, d }, .float32, 2);
    const y1 = try rnd(&g, 58, &.{ 1, m, d }, .float32, 2);
    const off: c_int = @intCast(2 * c.kvDim());
    const op = try g.astype(try rnd(&g, 59, &.{ 1, m, d }, .float32, 1), .bfloat16);
    const conv_st = try rnd(&g, 60, &.{ 1, kt - 1, off + 2 * d }, .float32, 0.3);
    const aw = try g.astype(try rnd(&g, 61, &.{ d, kt, 1 }, .float32, 0.25), .bfloat16);
    const normed = try rnd(&g, 62, &.{ 1, m, d }, .float32, 1);
    const normed_bf = try g.astype(normed, .bfloat16);
    const mlp_q = try rnd(&g, 63, &.{ d, 1 }, .float32, 0.1);
    const mid_pr = try g.fromSlice(f32, &.{ 1.0 / @sqrt(@as(f32, @floatFromInt(kt + 1))), c.rms_norm_eps }, &.{2});
    const par = try g.zeros(&.{1}, .int32);
    var checked: u32 = 0;
    for ([_]?[]const u8{ null, "int8" }) |preset| {
        registry.testSet(.PRESET, preset);
        for ([_]Family{ .vec4_288, .vec4_192, .scalar }) |family| {
            for ([_]Twin{
                .{ .pre = .{ .h = h, .blk = null, .qy = .{}, .nw = nw, .inputs = 1 } },
                .{ .pre = .{ .h = h, .blk = blk, .qy = qy1, .nw = nw, .inputs = 1 } },
                .{ .pre = .{ .h = h, .blk = blk, .qy = qy3, .nw = nw, .inputs = 3 } },
                .{ .pre = .{ .h = h, .blk = blk_bf, .qy = qy3, .nw = nw, .inputs = 3 } },
                .{ .norm = .{ .y = y3, .nw = nw, .n = 3 } },
                .{ .norm = .{ .y = try g.astype(y3, .bfloat16), .nw = nw, .n = 3 } },
                .{ .norm = .{ .y = y1, .nw = .{ nw[0], nw[0], nw[0] }, .n = 1 } },
                .{ .mid = .{ .ins = .{ op, conv_st, aw, h, normed, blk, mlp_q, nw[0], h, mid_pr, par }, .nb = 2, .bound = false, .tree = false, .xt = .bfloat16 } },
                .{ .mid = .{ .ins = .{ op, conv_st, aw, h, normed, blk_bf, mlp_q, nw[0], h, mid_pr, par }, .nb = 2, .bound = true, .tree = false, .xt = .bfloat16 } },
                .{ .mid = .{ .ins = .{ op, conv_st, aw, h, normed_bf, blk_bf, mlp_q, nw[0], h, mid_pr, par }, .nb = 2, .bound = true, .tree = false, .xt = .bfloat16 } },
            }) |site| {
                if (site == .norm and family != .scalar) continue;
                expectTwin(&g, &c, site, family) catch |e| {
                    std.debug.print("[inkling2 pf_int8] expectTwin failed: preset {s}, family {s}, site {s}\n", .{ preset orelse "exact", @tagName(family), @tagName(site) });
                    return e;
                };
                checked += 1;
            }
        }
    }
    std.debug.print("[inkling2 pf_int8] expectTwin: {d} launches' rows unchanged by their int8 tail, codes and scales w8a8's\n", .{checked});
}

test "gpu-h8: pf_int8 gatedActGp parity" {
    try kernels.gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !w8a8.nax()) return error.SkipZigTest;
    const scope = registry.testScope();
    defer scope.end();
    try testing.expect(registry.take(.GATE_INLINE) == null);
    registry.testBool(.GATE_INLINE, true);
    // GATE_INLINE's gate reads a prompt chunk past 64 rows: the test's rows are such a chunk, and its calls run in
    // that chunk's forward (a lever with a per-call gate is taken only in a forward).
    const m: c_int = 96;
    var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(m) };
    const prev_fwd = registry.enter(&fwd);
    defer registry.leave(prev_fwd);
    const gi = registry.take(.GATE_INLINE).?;
    const st = mlx.gpuStream();
    var g = Graph.init(gpa, st);
    defer g.deinit();
    const heads: c_int = 24;
    const hd: c_int = 128;
    const qw: c_int = heads * hd; // 3072
    const join_n: c_int = 6552;
    const att = try g.astype(try rnd(&g, 40, &.{ 1, m, heads, hd }, .float32, 1), .bfloat16);
    // Strided 2D slice matching join_q's GP slice [0..m, qw..2*qw]
    const join_out = try g.astype(try rnd(&g, 41, &.{ m, join_n }, .float32, 2), .bfloat16);
    var gp_strided = mlx.mlx_array_new();
    const s_start = [_]c_int{ 0, qw };
    const s_stop = [_]c_int{ m, 2 * qw };
    const s_step = [_]c_int{ 1, 1 };
    try mlx.check(mlx.mlx_slice(&gp_strided, join_out, &s_start, 2, &s_stop, 2, &s_step, 2, st));
    const gp = try g.adopt(gp_strided);
    const sig = try g.call(mlx.mlx_sigmoid, .{try g.astype(gp, .float32)});
    const ref_ga = try kernels.gated(&g, att, sig, m);
    var ref_act = try quantized(&g, ref_ga);
    defer ref_act.deinit();
    const gp_act = (try gatedActGp(&g, gi, att, gp, qw)) orelse return error.TestUnexpectedResult;
    const rq_h = try hostAny(&g, ref_act.xq);
    const rs_h = try hostAny(&g, ref_act.xs);
    const gq_h = try hostAny(&g, gp_act.xq);
    const gs_h = try hostAny(&g, gp_act.xs);
    try testing.expectEqual(rq_h.len, gq_h.len);
    try testing.expectEqual(rs_h.len, gs_h.len);
    var max_code_diff: f32 = 0.0;
    for (rq_h, gq_h) |r, v| {
        const d = @abs(r - v);
        if (d > max_code_diff) max_code_diff = d;
    }
    var max_scale_diff: f32 = 0.0;
    for (rs_h, gs_h) |r, v| {
        const d = @abs(r - v);
        if (d > max_scale_diff) max_scale_diff = d;
    }
    // bf16 rounding + fast::exp sigmoid may shift at most 1 int8 code near ties
    try testing.expect(max_code_diff <= 1.0);
    try testing.expect(max_scale_diff < 1e-4);

    // Unaligned-stride 2D slice [0..m, 1..1+qw] of [m, qw + 2]
    const unaligned_parent = try g.astype(try rnd(&g, 42, &.{ m, qw + 2 }, .float32, 2), .bfloat16);
    var gp_unaligned_raw = mlx.mlx_array_new();
    const u_start = [_]c_int{ 0, 1 };
    const u_stop = [_]c_int{ m, 1 + qw };
    try mlx.check(mlx.mlx_slice(&gp_unaligned_raw, unaligned_parent, &u_start, 2, &u_stop, 2, &s_step, 2, st));
    const gp_unaligned = try g.adopt(gp_unaligned_raw);
    const sig_u = try g.call(mlx.mlx_sigmoid, .{try g.astype(gp_unaligned, .float32)});
    const ref_ga_u = try kernels.gated(&g, att, sig_u, m);
    var ref_act_u = try quantized(&g, ref_ga_u);
    defer ref_act_u.deinit();
    const gp_act_u = (try gatedActGp(&g, gi, att, gp_unaligned, qw)) orelse return error.TestUnexpectedResult;
    const rq_u = try hostAny(&g, ref_act_u.xq);
    const gq_u = try hostAny(&g, gp_act_u.xq);
    var max_u_diff: f32 = 0.0;
    for (rq_u, gq_u) |r, v| {
        const d = @abs(r - v);
        if (d > max_u_diff) max_u_diff = d;
    }
    try testing.expect(max_u_diff <= 1.0);

    // Strided 3D [1, m, qw] view (matching f.proj[1] in visitWithLayer) also succeeds
    const join_3d = try g.reshape(join_out, &.{ 1, m, join_n });
    var gp_3d_raw = mlx.mlx_array_new();
    const s3_start = [_]c_int{ 0, 0, qw };
    const s3_stop = [_]c_int{ 1, m, 2 * qw };
    const s3_step = [_]c_int{ 1, 1, 1 };
    try mlx.check(mlx.mlx_slice(&gp_3d_raw, join_3d, &s3_start, 3, &s3_stop, 3, &s3_step, 3, st));
    const gp_3d_strided = try g.adopt(gp_3d_raw);
    const gp_act_3d = (try gatedActGp(&g, gi, att, gp_3d_strided, qw)) orelse return error.TestUnexpectedResult;
    const gq_3d = try hostAny(&g, gp_act_3d.xq);
    var max_3d_diff: f32 = 0.0;
    for (rq_h, gq_3d) |r, v| {
        const d = @abs(r - v);
        if (d > max_3d_diff) max_3d_diff = d;
    }
    try testing.expect(max_3d_diff <= 1.0);

    // Invalid batch>1 3D shape returns null cleanly
    const gp_bad = try g.reshape(gp, &.{ 2, @divExact(m, 2), qw });
    try testing.expect((try gatedActGp(&g, gi, att, gp_bad, qw)) == null);
    std.debug.print("[inkling2 pf_int8] gatedActGp parity ok: max_code_diff={d:.0}, max_scale_diff={e:.2}, unaligned_diff={d:.0}, 3d_diff={d:.0}\n", .{ max_code_diff, max_scale_diff, max_u_diff, max_3d_diff });
}

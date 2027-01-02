//! DeepSeek-V4.1, served from MLX ops: compressed KV and index keys shared across layers, prefiltered candidate blocks,
//! staggered hyper-connections (each sublayer collapses with the mix the previous one computed) and Engram. References:
//! DeepSeek's inference/model.py (rev dba1be0a) and mlx-lm's deepseek_v41.py.
//!
//! Each request has a state of its own (`State`), which every forward is handed; `batch.zig` runs several in one step.
//! A chunk runs one layer at a time over all of its spans, so each layer's experts are read once per chunk.
//! copied_from: mlx-serve src/plugins/deepseek_v41/deepseek_v41.zig at 60ae12c3 (trimmed).
const std = @import("std");
const trial = @import("trial.zig");
const pass_trace = @import("pass_trace.zig");
const builtin = @import("builtin");
const kernelSource = @import("../kernel_text.zig").source;
const mlx = @import("mlx_serve").mlx;
const resident = @import("mlx_serve").weights.resident;
const weights_load = @import("mlx_serve").weights.load;
const embedding = @import("mlx_serve").blocks.embedding;
const verify_qmm_nax = @import("mlx_serve").blocks.linear.verify_qmm_nax;
const gather_qmv = @import("mlx_serve").blocks.moe.gather_qmv;
const params = @import("mlx_serve").quant.params;
const gather_nax = @import("../gather_qmm_nax.zig");
const log = @import("mlx_serve").log;
const crt = @import("mlx_serve").util.crt;
const clampedSwiGLU = @import("mlx_serve").blocks.mlp.activations.clampedSwiGLU;
const ablation = @import("ablation.zig");
const engram = @import("engram.zig");
const engram_table = @import("../engram_table.zig");
const system = @import("mlx_serve").system;
const glm5 = @import("../glm5_next/expand.zig");
const mxfp8_qmv = @import("mlx_serve").blocks.qmm.mxfp8_qmv;
const dkern = @import("decode/decode.zig");
const early_work = @import("start.zig");
const late_rows = @import("late_rows.zig");
const host_watch = @import("host_watch.zig");
const engram_parts = @import("engram_parts.zig");
const narrow = @import("narrow.zig");
const inside = @import("inside.zig");
const batch = @import("batch.zig");
const dspark = @import("dspark.zig");
const round_gaps = @import("round_gaps.zig");
const images = @import("images.zig");
const rounds = @import("mlx_serve").spec.rounds;
const device = @import("mlx_serve").mlx_device;
const seq_split = @import("prompt/seq_split.zig");
const chunk_plan = @import("prompt/chunk_plan.zig");
const wide_tail = @import("../wide_tail.zig");
const csort = @import("prompt/moe_csort.zig");
const few_rows = @import("prompt/few_rows.zig");
const forms = @import("prompt/forms.zig");
const last_rows = @import("prompt/last_rows.zig");
const ride_rounds = @import("prompt/ride_rounds.zig");
const whole_tail = @import("prompt/whole_tail.zig");
const tkeep = @import("prompt/transient_keep.zig");
const qtail = @import("prompt/q_tail.zig");
const hcf = @import("prompt/hc_fuse.zig");
const hc_mix_g = @import("prompt/hc_mix_g.zig");
const round_forms = @import("round_forms.zig");
const csplit = @import("prompt/comp_split.zig");
const dense_tiles = @import("prompt/dense_tiles.zig");
const wbands = @import("prompt/woa_bands.zig");
const ggemm = @import("prompt/gate_gemm.zig");
const wpiece = @import("prompt/woa_piece.zig");
const igroup = @import("prompt/idx_group.zig");
const idx8 = @import("prompt/idx_int8.zig");
const edec = @import("decode/engram_decode.zig");
const gtwin = @import("decode/gemv_twin.zig");
const acore = @import("prompt/attn_core.zig");
const Shard = @import("mlx_serve").weights.shard.Shard;
const array_util = @import("mlx_serve").mlx_array;

const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const Config = @import("config.zig").Config;
pub const Weights = resident.Weights;
pub const QuantParams = params.QuantParams;
const none: A = .{ .ctx = null };

/// Rows one attention span handles: the compressed rows each query gathers
/// are its largest transient ([span, index_topk, head_dim] f32).
pub const SPAN: usize = 256;

/// Threads in a hyper-connection threadgroup before `probeHcThreads` finds what the GPU grants.
const HC_TG: usize = 1024;

/// Rows one MoE call handles: a layer's expert banks stream once per call.
const MOE_ROWS = seq_split.moe_rows;
/// Window rows kept past the window, so a short step writes its rows before any row another of them reads drops out.
pub const RING_SLACK: usize = 16;
/// A prompt chunk replays through the decoder (`cedTail`) only when at least this many of its rows skip it.
const CED_MIN_SKIP: usize = 256;

// ── op scope: every intermediate a forward makes, freed together ──────────

pub const Scope = struct {
    a: std.mem.Allocator,
    s: S,
    items: std.ArrayList(A) = .empty,
    /// In the step of a row alone (`Spans.lone`, `blockFused`), which has launches of its own. A wider step that launches single rows
    /// keeps the kernels of the step.
    lone: bool = false,
    /// This layer's sums may stand behind a table that a host still reads (`Spans.behindRead`): its launches wait for them MLX's way,
    /// which has no limit.
    patient: bool = false,

    pub fn init(a: std.mem.Allocator, s: S) Scope {
        return .{ .a = a, .s = s };
    }
    pub fn deinit(self: *Scope) void {
        for (self.items.items) |x| _ = mlx.mlx_array_free(x);
        self.items.deinit(self.a);
    }
    pub fn keep(self: *Scope, x: A) !A {
        self.items.append(self.a, x) catch |e| {
            _ = mlx.mlx_array_free(x);
            return e;
        };
        return x;
    }
    pub fn res(self: *Scope, rc: c_int, o: *const A) !A {
        mlx.check(rc) catch |e| {
            _ = mlx.mlx_array_free(o.*);
            return e;
        };
        return self.keep(o.*);
    }
    /// A handle on `x` that outlives the scope (caller frees).
    pub fn out(_: *Scope, x: A) A {
        var o = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&o, x);
        return o;
    }
    /// Whether a launch of a lone row waits for its sum itself.
    fn waitsInside(sc: *const Scope) bool {
        return sc.lone and !sc.patient and inside.waits();
    }
    /// `xs`, their readers encoded behind the launches that make all of them and `first`.
    pub fn depends(sc: *Scope, comptime n: usize, xs: *const [n]A, first: []const A) ![n]A {
        const iv = mlx.mlx_vector_array_new_data(xs, n);
        defer _ = mlx.mlx_vector_array_free(iv);
        const dv = mlx.mlx_vector_array_new_data(first.ptr, first.len);
        defer _ = mlx.mlx_vector_array_free(dv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_depends(&ov, iv, dv));
        var out_: [n]A = undefined;
        for (&out_, 0..) |*o, k| {
            var y = mlx.mlx_array_new();
            o.* = try sc.res(mlx.mlx_vector_array_get(&y, ov, k), &y);
        }
        return out_;
    }
    /// `x`, its readers encoded behind the launch that makes `first`.
    pub fn after(sc: *Scope, x: A, first: A) !A {
        return (try sc.depends(1, &.{x}, &.{first}))[0];
    }
    /// `a` and `b` through one node on `a`'s stream: a reader of the second comes behind what makes `a`, on that stream.
    pub fn beside(sc: *Scope, a: A, b: A) ![2]A {
        return sc.depends(2, &.{ a, b }, &.{});
    }
    pub fn op1(sc: *Scope, comptime func: anytype, x: A) !A {
        var o = mlx.mlx_array_new();
        return sc.res(func(&o, x, sc.s), &o);
    }
    pub fn op2(sc: *Scope, comptime func: anytype, x: A, y: A) !A {
        var o = mlx.mlx_array_new();
        return sc.res(func(&o, x, y, sc.s), &o);
    }
    pub fn add(sc: *Scope, x: A, y: A) !A {
        return sc.op2(mlx.mlx_add, x, y);
    }
    pub fn sub(sc: *Scope, x: A, y: A) !A {
        return sc.op2(mlx.mlx_subtract, x, y);
    }
    pub fn mul(sc: *Scope, x: A, y: A) !A {
        return sc.op2(mlx.mlx_multiply, x, y);
    }
    pub fn div(sc: *Scope, x: A, y: A) !A {
        return sc.op2(mlx.mlx_divide, x, y);
    }
    pub fn matmul(sc: *Scope, x: A, y: A) !A {
        return sc.op2(mlx.mlx_matmul, x, y);
    }
    pub fn f(sc: *Scope, v: f32) !A {
        return sc.keep(mlx.mlx_array_new_float(v));
    }
    pub fn u(sc: *Scope, v: u32) !A {
        return sc.keep(mlx.mlx_array_new_data(&v, &[_]c_int{}, 0, .uint32));
    }
    pub fn i(sc: *Scope, v: i32) !A {
        return sc.keep(mlx.mlx_array_new_int(v));
    }
    pub fn ints(sc: *Scope, data: []const i32, shape: []const c_int) !A {
        return sc.keep(mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), .int32));
    }
    pub fn astype(sc: *Scope, x: A, dt: mlx.mlx_dtype) !A {
        if (mlx.mlx_array_dtype(x) == dt) return x;
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_astype(&o, x, dt, sc.s), &o);
    }
    pub fn view(sc: *Scope, x: A, dt: mlx.mlx_dtype) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_view(&o, x, dt, sc.s), &o);
    }
    pub fn reshape(sc: *Scope, x: A, shape: []const c_int) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_reshape(&o, x, shape.ptr, shape.len, sc.s), &o);
    }
    pub fn transpose(sc: *Scope, x: A, axes: []const c_int) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_transpose_axes(&o, x, axes.ptr, axes.len, sc.s), &o);
    }
    pub fn t2(sc: *Scope, x: A) !A {
        return sc.transpose(x, &.{ 1, 0 });
    }
    pub fn broadcast(sc: *Scope, x: A, shape: []const c_int) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_broadcast_to(&o, x, shape.ptr, shape.len, sc.s), &o);
    }
    pub fn expand(sc: *Scope, x: A, axis: c_int) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_expand_dims(&o, x, axis, sc.s), &o);
    }
    /// x[..., lo:hi, ...] on one axis (negative axis counts from the end).
    pub fn slice(sc: *Scope, x: A, axis_in: isize, lo: usize, hi: usize) !A {
        const sh = mlx.getShape(x);
        const axis: usize = if (axis_in < 0) @intCast(@as(isize, @intCast(sh.len)) + axis_in) else @intCast(axis_in);
        var start: [8]c_int = @splat(0);
        var stop: [8]c_int = undefined;
        const st: [8]c_int = @splat(1);
        @memcpy(stop[0..sh.len], sh);
        start[axis] = @intCast(lo);
        stop[axis] = @intCast(hi);
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_slice(&o, x, &start, sh.len, &stop, sh.len, &st, sh.len, sc.s), &o);
    }
    pub fn concat(sc: *Scope, xs: []const A, axis: c_int) !A {
        if (xs.len == 1) return xs[0];
        const vec = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_concatenate_axis(&o, vec, axis, sc.s), &o);
    }
    pub fn take(sc: *Scope, x: A, idx: A, axis: c_int) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_take_axis(&o, x, idx, axis, sc.s), &o);
    }
    pub fn takeAlong(sc: *Scope, x: A, idx: A, axis: c_int) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_take_along_axis(&o, x, idx, axis, sc.s), &o);
    }
    pub fn reduce(sc: *Scope, comptime f_: anytype, x: A, axis: c_int, keep_: bool) !A {
        var o = mlx.mlx_array_new();
        return sc.res(f_(&o, x, axis, keep_, sc.s), &o);
    }
    pub fn sum(sc: *Scope, x: A, axis: c_int, keep_: bool) !A {
        return sc.reduce(mlx.mlx_sum_axis, x, axis, keep_);
    }
    pub fn max(sc: *Scope, x: A, axis: c_int, keep_: bool) !A {
        return sc.reduce(mlx.mlx_max_axis, x, axis, keep_);
    }
    pub fn softmax(sc: *Scope, x: A, axis: c_int) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_softmax_axis(&o, x, axis, true, sc.s), &o);
    }
    /// The first `k` positions of `x` along the last axis, largest first (unordered).
    pub fn topk(sc: *Scope, x: A, k: usize) !A {
        const neg = try sc.op1(mlx.mlx_negative, x);
        var o = mlx.mlx_array_new();
        const part = try sc.res(mlx.mlx_argpartition_axis(&o, neg, @intCast(k - 1), -1, sc.s), &o);
        return sc.slice(part, -1, 0, k);
    }
    pub fn where(sc: *Scope, c: A, x: A, y: A) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_where(&o, c, x, y, sc.s), &o);
    }
    pub fn rms(sc: *Scope, x: A, w: A, eps: f32) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_fast_rms_norm(&o, x, w, eps, sc.s), &o);
    }
    pub fn arange(sc: *Scope, lo: usize, hi: usize) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_arange(&o, @floatFromInt(lo), @floatFromInt(hi), 1, .int32, sc.s), &o);
    }
    pub fn zeros(sc: *Scope, shape: []const c_int, dt: mlx.mlx_dtype) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_zeros(&o, shape.ptr, shape.len, dt, sc.s), &o);
    }
    pub fn ones(sc: *Scope, shape: []const c_int, dt: mlx.mlx_dtype) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_ones(&o, shape.ptr, shape.len, dt, sc.s), &o);
    }
    pub fn sigmoid(sc: *Scope, x: A) !A {
        return sc.op1(mlx.mlx_sigmoid, x);
    }
};

fn dim(x: A, axis: isize) usize {
    const sh = mlx.getShape(x);
    const ax: usize = if (axis < 0) @intCast(@as(isize, @intCast(sh.len)) + axis) else @intCast(axis);
    return @intCast(sh[ax]);
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

// ── weights ──────────────────────────────────────────────────────────────

/// From this many rows a quantized linear dequantizes its weight once and runs the dense matmul: MLX's dense GEMM on
/// the matrix units outruns its quantized one by more than the dequantization costs.
pub const DENSE_ROWS = 1024;

/// One linear: a plain weight `[out, in]`, or a quantized one whose mode,
/// bits and group size are read off its own geometry.
pub const Lin = struct {
    w: A,
    s: A = none,
    b: A = none,
    qp: QuantParams = .{ .bits = 0, .group_size = 0 },

    /// The weight dequantized at load and held by the model (`keepDense`): `dense` hands it back in its dtype, so a
    /// prompt chunk does not dequantize it again. None: `dense` dequantizes at each call.
    kept: A = none,
    /// A second layout for the wide query product (`wide_proj.blocksOf`), and of `wo_a` codes (`wo_a.codeBlocks`).
    blocks: A = none,

    pub fn apply(self: *const Lin, sc: *Scope, x: A) !A {
        return self.applyAs(sc, x, mlx.mlx_array_size(x) / dim(x, -1));
    }

    /// `x` by the product that `apply` picks for `n` rows: a piece of them keeps the kernel of the whole.
    fn applyAs(self: *const Lin, sc: *Scope, x: A, n: usize) !A {
        const w = try self.denseFor(sc, x, n) orelse return self.quantized(sc, x);
        return sc.matmul(x, try sc.t2(w));
    }

    /// The dense weight `applyAs` multiplies `x` by; null: the quantized product.
    fn denseFor(self: *const Lin, sc: *Scope, x: A, n: usize) !?A {
        if (self.s.ctx == null) return self.w;
        const dt = mlx.mlx_array_dtype(x);
        return if (self.denseAt(n, dt)) try self.dense(sc, dt) else null;
    }

    fn quantized(self: *const Lin, sc: *Scope, x: A) !A {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_quantized_matmul(&o, x, self.w, self.s, self.b, true, mlx.mlx_optional_int.some(@intCast(self.qp.group_size)), mlx.mlx_optional_int.some(@intCast(self.qp.bits)), self.qp.mode.cstr(), sc.s), &o);
    }

    /// Whether `apply` runs `n` rows of `dt` through the dequantized weight (`DENSE_ROWS`). Not f32: MLX runs f32 GEMMs
    /// on the matrix units as TF32.
    pub fn denseAt(self: *const Lin, n: usize, dt: mlx.mlx_dtype) bool {
        return self.s.ctx != null and dt != .float32 and n >= DENSE_ROWS;
    }

    /// The weight dequantized to `dt` (lossless for the packs' fp8 and affine codes in bf16).
    pub fn dense(self: *const Lin, sc: *Scope, dt: mlx.mlx_dtype) !A {
        if (self.kept.ctx != null and mlx.mlx_array_dtype(self.kept) == dt) return self.kept;
        var d = mlx.mlx_array_new();
        return sc.res(mlx.mlx_dequantize(&d, self.w, self.s, self.b, mlx.mlx_optional_int.some(@intCast(self.qp.group_size)), mlx.mlx_optional_int.some(@intCast(self.qp.bits)), self.qp.mode.cstr(), .{ .ctx = null }, .{ .value = dt, .has_value = true }, sc.s), &d);
    }

    /// Rows `ids` of the table, dequantized to `dt`.
    pub fn rows(self: *const Lin, sc: *Scope, ids: A, dt: mlx.mlx_dtype) !A {
        if (self.s.ctx == null) return sc.astype(try sc.take(self.w, ids, 0), dt);
        return sc.keep(try embedding.gatherQuantizedRows(sc.s, self.w, self.s, self.b, ids, self.qp.group_size, self.qp.bits, self.qp.mode, none, .{ .value = dt, .has_value = true }));
    }
};

/// One tensor rank's rows `[lo, hi)` of the LM head (`vocabRange`). Its logits cross to the other ranks `rows` wide,
/// the last rank's zero-padded, so every rank's part has one shape.
pub const HeadPart = struct {
    /// What the trunk reads without `own`, and then the drafter's narrow rounds. With `own` and `int8`, or without a drafter, only the scales and biases
    /// stay, for `upper`.
    lin: Lin,
    /// The pack's dense weights, which every score of the trunk comes from (head16.zig). Null: the pack stores the head quantized, or the load asked for the
    /// rounded one.
    own: ?dkern.head16.Own = null,
    lo: usize,
    hi: usize,
    rows: usize,
    size: usize,
    /// The same columns for a wide round (int8_head.zig); null where the matrix units do not serve them.
    int8: ?dkern.int8_head.Weights = null,
    /// The upper halves of its codes, for a lone row's token (`dspark.shortHead`). Null: every token comes from the whole head.
    upper: ?dkern.head4.Upper = null,
    /// Why there is no `upper`.
    without: enum { unserved, no_room } = .unserved,
    /// Such a token's ranks tell each other what their best columns reach (`head4.Share`). One gather more on the link: set only once both ranks have said
    /// that they can.
    shares: bool = false,
};

/// Rank `rank` of `size`'s rows of a `vocab`-row head: `ceil(vocab / size)` each, the last rank what remains.
pub fn vocabRange(vocab: usize, rank: usize, size: usize) struct { lo: usize, hi: usize, rows: usize } {
    const rows = (vocab + size - 1) / size;
    return .{ .lo = @min(vocab, rank * rows), .hi = @min(vocab, (rank + 1) * rows), .rows = rows };
}

/// This rank's logits `[L, part.rows]` over the normed rows `xn`, in the head's output dtype, zero past `hi`.
pub fn vocabPart(sc: *Scope, part: *const HeadPart, xn: A) !A {
    return vocabPad(sc, part, if (part.own) |*o| try o.scores(sc, xn) else try part.lin.apply(sc, xn));
}

/// This rank's head outputs `y` `[L, hi - lo]` as `vocabPart` hands them out, `[L, part.rows]`.
pub fn vocabPad(sc: *Scope, part: *const HeadPart, y: A) !A {
    const n = part.hi - part.lo;
    if (n == part.rows) return y;
    return sc.concat(&.{ y, try sc.zeros(&.{ ci(dim(y, 0)), ci(part.rows - n) }, mlx.mlx_array_dtype(y)) }, -1);
}

/// The ranks' parts as an all-gather stacks them, `[size * L, rows]` in rank order, as the logits `[L, vocab]`.
pub fn vocabJoin(sc: *Scope, g: A, size: usize, vocab: usize) !A {
    const rows = dim(g, -1);
    const L = dim(g, 0) / size;
    const t = try sc.transpose(try sc.reshape(g, &.{ ci(size), ci(L), ci(rows) }), &.{ 1, 0, 2 });
    return sc.slice(try sc.reshape(t, &.{ ci(L), ci(size * rows) }), -1, 0, vocab);
}

pub const Hc = struct {
    fn_w: A, // f32 [mix, hc * dim]
    scale: A, // f32 [mix]: scale[0] for pre, [1] post, [2] comb
    base: A, // f32 [mix]
};

/// `wkv` above ratio 1: the kv rows then the gate rows as one linear whose
/// f32 input meets f32 math (scales widened to f32), since pooling runs in f32.
pub const Comp = struct { wkv: Lin, norm: A };
pub const Idx = struct { wq_b: Lin, weights_proj: Lin, wk: ?Lin, k_norm: A };

/// Stacked routed experts `[E, out, in]`; `gather_qmm` reads them by index.
pub const Bank = struct {
    w: A,
    s: A = none,
    b: A = none,
    qp: QuantParams = .{ .bits = 0, .group_size = 0 },
};

/// `gu`: gate and up concatenated along their output rows at load (same
/// format), so one gather reads both; `gate` and `up` are then unset.
/// `views`: one-expert views of `gu` and `down` that the decode kernels bind
/// in their place (they address experts from the buffer pointer): MLX bills
/// a command buffer for each bound array's size, and a whole bank forced a
/// commit at every kernel.
/// `nib`: `dkern.moe_nax.packScales` of `gu` and `down`, where the load made them.
pub const Experts = struct { gate: Bank, up: Bank, down: Bank, gu: ?Bank = null, views: ?[2]Bank = null, nib: ?[2]A = null };
pub const Layer = struct {
    attn_norm: A,
    ffn_norm: A,
    q_norm: A,
    kv_norm: A,
    hc_attn: Hc,
    hc_ffn: Hc,
    wq_a: Lin,
    wq_b: Lin,
    wkv: Lin,
    /// Grouped output LoRA as `[o_groups, o_lora_rank, in]` views.
    wo_a: Lin,
    wo_b: Lin,
    sink: A, // f32 [1, heads, 1]
    ratio: u8,
    comp: ?Comp,
    idx: ?Idx,
    gate_w: A, // [E, dim], read in f32 by `GATE_SOURCE`
    gate_bias: A, // f32 [1, E]
    gate_bias_vl: A = none, // f32 [1, E]: the bias a picture's rows pick experts by; none where images are off
    top_k: usize,
    shared: [3]Lin, // w1 (gate), w3 (up), w2 (down)
    shared_gu: ?Lin = null, // w1 and w3 as one linear; then shared[0..2] are unset
    q_kv: ?Lin = null, // wq_a rows then wkv rows. DSpark keeps separate views for solo drafts and commits.
    experts: Experts,

    /// DSpark stages use plain RoPE regardless of the trunk layer at the same index.
    pub fn rope(ly: *const Layer, m: *const Dsv41Model) *const Rope {
        return if (ly.ratio > 0) &m.rope_yarn else &m.rope_plain;
    }
};

pub const EngramLayer = struct {
    layer: usize,
    wkv: Lin,
    /// This rank's half of `wkv`'s outputs, a view of it, for steps of few rows; null: both ranks compute the whole (engram_parts.zig).
    half: ?Lin = null,
    qk: A, // f32 [hc, dim]: q_weight * k_weight
    table: engram.Table,
};

/// `Dsv41Model.stride` of a load.
const hand_over = 4;

/// Rope as MLX `fast_rope` periods (`1 / inv_freq`), and their negation
/// for the inverse rotation.
pub const Rope = struct { fwd: A, inv: A };

pub const Dsv41Model = struct {
    gpa: std.mem.Allocator,
    s: S,
    cfg: Config,
    act: mlx.mlx_dtype,
    /// The ablations of the pass being built.
    ablation: ablation.Pass = .{},
    embed: Lin,
    norm: A,
    layers: []Layer,
    n_layers: usize,
    vocab: usize,
    /// Rows per attention span (tests narrow it to drive several spans).
    span: usize = SPAN,
    /// Rows per MoE call: spans whose rows fit are routed and run together.
    moe_rows: usize = MOE_ROWS,
    /// CED: the decoder's first layer (`cedSplit`) and the fewest rows a replaying chunk skips.
    ced_split: ?usize = null,
    ced_min_skip: usize = CED_MIN_SKIP,
    /// Layers a step of few rows hands to the GPU at once (`handsOver`; a test compares with 1).
    stride: usize = hand_over,
    /// Layers of the next plain step begun behind a step, as far as the model allows (`aheadLayers`; a test compares with 1).
    /// It joins link calls: both ranks must have the same.
    ahead: usize = early_work.most_ahead,
    /// Threads per threadgroup of the hc kernels, all four alike so the wide and decode-width stages sum in one order.
    hc_tg: usize = HC_TG,
    /// Threads per top-k threadgroup (`probeTopkThreads`); the picks are the same at any width.
    topk_tg: usize = 1024,
    hash: ?engram.Hash = null,
    token_map: []u32 = &.{},
    engrams: []EngramLayer = &.{},
    rope_plain: Rope,
    rope_yarn: Rope,
    attn_dec_kernel: mlx.mlx_fast_metal_kernel,
    attn_split_kernel: mlx.mlx_fast_metal_kernel,
    attn_merge_kernel: mlx.mlx_fast_metal_kernel,
    attn_softmax_kernel: mlx.mlx_fast_metal_kernel,
    /// The wide attention core on the matrix units (`attnGather`).
    attn_gather: GatherAttn,
    idx_score_kernel: mlx.mlx_fast_metal_kernel,
    idx_tile_kernel: mlx.mlx_fast_metal_kernel,
    /// `IDX_NAX_SOURCE`.
    idx_nax_kernel: mlx.mlx_fast_metal_kernel,
    /// `IDX_NAX_WIDE_SOURCE`.
    idx_nax_wide_kernel: mlx.mlx_fast_metal_kernel,
    /// `IDX_NAX_WIDE_GATHER_SOURCE`.
    idx_nax_wide_gather_kernel: mlx.mlx_fast_metal_kernel,
    /// `IDX_NAX_WIDE_I8_SOURCE` for any key count, and for a multiple of 32 keys, which it reads where they lie.
    idx_nax_wide_i8_kernel: mlx.mlx_fast_metal_kernel,
    idx_direct_kernel: mlx.mlx_fast_metal_kernel,
    /// `IDX_I8_CODE_SOURCE` and `IDX_I8_CODE_Q_SOURCE`.
    idx_i8_code_kernel: mlx.mlx_fast_metal_kernel,
    idx_i8_code_q_kernel: mlx.mlx_fast_metal_kernel,
    gate_kernel: mlx.mlx_fast_metal_kernel,
    topk_kernel: mlx.mlx_fast_metal_kernel,
    dense_f32x_kernel: mlx.mlx_fast_metal_kernel,
    route_kernel: mlx.mlx_fast_metal_kernel,
    hc_mix_kernel: mlx.mlx_fast_metal_kernel,
    hc_norm_kernel: mlx.mlx_fast_metal_kernel,
    hc_stage_kernel: mlx.mlx_fast_metal_kernel,
    hc_stage_x_kernel: mlx.mlx_fast_metal_kernel,
    hc_split_kernel: mlx.mlx_fast_metal_kernel,
    rope_kernel: mlx.mlx_fast_metal_kernel,
    /// The query tail: `rope_kernel`'s roped channels alone.
    rope_tail_only_kernel: mlx.mlx_fast_metal_kernel,
    kv_row_kernel: mlx.mlx_fast_metal_kernel,
    engram_kernel: mlx.mlx_fast_metal_kernel,
    engram_abl_kernel: mlx.mlx_fast_metal_kernel,
    moe_gu_kernel: mlx.mlx_fast_metal_kernel,
    moe_dn_kernel: mlx.mlx_fast_metal_kernel,
    moe_act_kernel: mlx.mlx_fast_metal_kernel,
    moe_combine_kernel: mlx.mlx_fast_metal_kernel,
    /// The fused decode kernels (`decode/`).
    dec: Dec,
    /// What a step over several states adds to them (`batch.zig`).
    batch: batch.Kernels = .{},
    /// A prompt's last chunk that waits for a round to take it, and the round that rides while it runs (prompt/ride_rounds.zig).
    chunk: ?*ride_rounds.Chunk = null,
    rider: ?*ride_rounds.Rider = null,
    /// The drafter's stages and heads (`dspark.zig`); null where the load does not draft.
    dspark: ?dspark.Weights = null,
    /// One-token decode's routed-gather input indices (what `gather_qmm` builds
    /// from an arange per call otherwise): gate/up `[1, k]` zeros, down `[1, k]` 0..k-1.
    lhs_gu: A = none,
    lhs_dn: A = none,
    /// Per trunk layer: its decode-width stretches compiled (`Region`).
    regions: []LayerRegions = &.{},
    /// Arrays made at load (casts, reshapes, stacks); freed in `deinit`.
    owned: std.ArrayList(A) = .empty,
    /// This process's slice of every expert (`cfg.moe_intermediate_size` is already its width).
    tp: Shard,
    engram_ragged_used: bool = false,
    /// A split layer's ratio-2 compressor projections of this rank's spans in one launch (comp_split.zig);
    /// `comp_ultra`: MLX's split partitions for a GPU whose architecture ends in `d`.
    comp_mem16: bool = false,
    comp_ultra: bool = false,
    /// Tensor parallel: this rank's rows of the LM head (`vocabRange`). Every rank projects
    /// its part of each step's logits and the parts are gathered (`headJoin`); rank 0 still holds the whole head.
    head_part: HeadPart,
    /// `moeFused`'s unit expand at rows 1..`moe_nax.draft_rows` (`.pre` the zero stream): views of one, made once at load.
    tp_units: [dkern.moe_nax.draft_rows]Split = undefined,

    /// Every rank has the prompt's ids at its first forward: the first chunk's Engram rows are read in the layout the
    /// chunk leads with before its forward is built. Only a fresh prompt starts at zero.
    fn readFirstEngram(m: *Dsv41Model, st: *State, width: usize) void {
        if (width <= region_rows or m.engrams.len == 0) return;
        const a = if (st.armed) |*x| x else return;
        const lead = coldLead(m, st, a.prompt[0..width]);
        const first: FirstRead = if (lead == 0) .{ .rows = width, .next = nextRows(m, st, width) } else .{ .rows = lead, .next = width - lead };
        if (tryFirstGrid(m, a, first)) a.first_outer = width;
    }

    pub fn deinit(self: *Dsv41Model) void {
        self.freeAll();
        self.gpa.destroy(self);
    }

    /// Everything the model holds, whole or as far as a failed load got.
    fn freeAll(self: *Dsv41Model) void {
        const gpa = self.gpa;
        freeRegions(self);
        for (self.engrams) |*e| e.table.close();
        gpa.free(self.engrams);
        gpa.free(self.token_map);
        for (self.owned.items) |x| _ = mlx.mlx_array_free(x);
        self.owned.deinit(gpa);
        gpa.free(self.layers);
        if (self.dspark) |d| gpa.free(d.stages);
        self.attn_gather.deinit();
        self.dec.deinit();
        self.batch.deinit();
        gtwin.deinit();
        const info = @typeInfo(Dsv41Model).@"struct";
        inline for (info.field_names, info.field_types) |name, T| if (T == mlx.mlx_fast_metal_kernel) {
            _ = mlx.mlx_fast_metal_kernel_free(@field(self, name));
        };
    }

    pub fn own(self: *Dsv41Model, x: A) !A {
        self.owned.append(self.gpa, x) catch |e| {
            _ = mlx.mlx_array_free(x);
            return e;
        };
        return x;
    }

    /// How many of `ids` are positions of a picture's span; 0 where the load serves none.
    pub fn imageRows(self: *const Dsv41Model, ids: []const u32) usize {
        return if (self.cfg.dsv41_vision) std.mem.count(u32, ids, &.{self.cfg.image_token_id}) else 0;
    }

    /// A token's Engram id. A picture's positions take no part in an n-gram. In a step without `pictures` the image
    /// token is text.
    pub fn compressedId(self: *const Dsv41Model, t: u32, pictures: bool) u32 {
        if (pictures and self.cfg.dsv41_vision and t == self.cfg.image_token_id) return engram.Hash.DEAD;
        return if (t < self.token_map.len) self.token_map[t] else 0;
    }

    pub fn isKvSource(self: *const Dsv41Model, l: usize) bool {
        return l < self.n_layers and (self.cfg.dsv41_kv_sources >> @intCast(l)) & 1 != 0;
    }
    fn isIndexSource(self: *const Dsv41Model, l: usize) bool {
        return l < self.n_layers and (self.cfg.dsv41_index_sources >> @intCast(l)) & 1 != 0;
    }
    pub fn ratio(self: *const Dsv41Model, l: usize) usize {
        return if (l < self.n_layers) self.cfg.dsv4_compress_ratios[l] else 0;
    }
    /// The latest layer at or above `l` that matches `pred` (config parse
    /// proved one exists wherever a compressed layer asks).
    pub fn latest(self: *const Dsv41Model, l: usize, comptime pred: fn (*const Dsv41Model, usize) bool) usize {
        var j = l + 1;
        while (j > 0) : (j -= 1) {
            if (pred(self, j - 1)) return j - 1;
        }
        unreachable;
    }
    pub fn isOwner(self: *const Dsv41Model, l: usize) bool {
        return self.isKvSource(l) and self.isIndexSource(l);
    }
};

/// The fused decode kernels a layer's rows (up to `dkern.max_rows`, the mxfp4 MoE up to `tp_moe_cap`) take. Each declines
/// a shape or a format it does not serve, and the op chain runs that stretch.
pub const Dec = struct {
    in_proj: dkern.in_proj.Kernels,
    idx_score: dkern.idx_score.Kernels,
    topk: dkern.topk.Kernels,
    wq_b: mlx.mlx_fast_metal_kernel,
    attn: mlx.mlx_fast_metal_kernel,
    /// `dkern.attn.FRESH_SOURCE`.
    attn_fresh: mlx.mlx_fast_metal_kernel,
    /// For a row alone whose list is not full (`dkern.attn.LIVE_SOURCE`).
    attn_live: mlx.mlx_fast_metal_kernel,
    wo_a: dkern.wo_a.Kernel,
    /// For a row alone (`dkern.wo_a.TILES_SOURCE`), where the load could not make `wo_a_first`.
    wo_a_tiles: dkern.wo_a.Kernel,
    /// For a row alone (`dkern.wo_a.FIRST_SOURCE`).
    wo_a_first: dkern.wo_a.Kernel,
    /// The output projection for a few rows.
    wo_a_few: ?dkern.wo_a.Few = null,
    made: Made = .{},
    moe_fp4: dkern.moe_fp4.Kernels,
    /// `FFN_PRE_SOURCE`.
    ffn_pre: mlx.mlx_fast_metal_kernel,
    ends: dkern.ends.Kernels,
    ring: mlx.mlx_fast_metal_kernel,
    /// `FFN_PRE_LONE_SOURCE`.
    ffn_pre_lone: mlx.mlx_fast_metal_kernel,
    /// `FFN_PRE_WAIT_SOURCE`.
    ffn_pre_wait: mlx.mlx_fast_metal_kernel,
    /// `dkern.wo_b_ring.SOURCE`.
    wo_b_ring: mlx.mlx_fast_metal_kernel,
    /// `FFN_PRE_ROWS_SOURCE`.
    ffn_pre_rows: mlx.mlx_fast_metal_kernel,
    /// `dkern.wo_b_rows.SOURCE`.
    wo_b_rows: mlx.mlx_fast_metal_kernel,
    head4: dkern.head4.Kernels,
    /// For a head with `HeadPart.own`.
    head4_own: dkern.head4.Kernels,
    head16: dkern.head16.Kernels,
    /// `ROUTE_ONE_BARRIER_SOURCE`.
    route_one_barrier: mlx.mlx_fast_metal_kernel,

    fn init(cfg: *const Config) !Dec {
        return .{
            .in_proj = try .build(),
            .idx_score = try dkern.idx_score.build(),
            .topk = try .build(),
            .wq_b = try dkern.wq_b.build(),
            .attn = try dkern.attn.build(),
            .attn_fresh = try dkern.attn.buildFresh(),
            .attn_live = try dkern.attn.buildLive(),
            .wo_a = try dkern.wo_a.build(),
            .wo_a_tiles = try dkern.wo_a.buildTiles(),
            .wo_a_first = try dkern.wo_a.buildFirst(),
            .wo_a_few = if (round_forms.on(.output_blocks) and dkern.int8_head.available()) try dkern.wo_a.Few.build() else null,
            .moe_fp4 = try dkern.moe_fp4.build(cfg.dsv4_swiglu_limit),
            .ffn_pre = try buildKernel("dsv41tp_dec_ffn_pre", &FFN_PRE_INS, &FFN_PRE_OUTS, FFN_PRE_SOURCE, ""),
            .ends = try .build(),
            .ring = try dkern.ring.build(),
            .ffn_pre_lone = try buildKernel("dsv41tp_dec_ffn_pre_lone", &FFN_PRE_INS, &FFN_PRE_OUTS, FFN_PRE_LONE_SOURCE, ""),
            .ffn_pre_wait = try inside.build("dsv41tp_dec_ffn_pre_wait", &FFN_PRE_INS, &FFN_PRE_OUTS, FFN_PRE_WAIT_SOURCE, "", .{ .waits = &.{"y"} }),
            .wo_b_ring = if (comptime inside.known) try dkern.wo_b_ring.build() else .{ .ctx = null },
            .ffn_pre_rows = try buildKernel("dsv41tp_dec_ffn_pre_rows", &FFN_PRE_INS, &FFN_PRE_OUTS, FFN_PRE_ROWS_SOURCE, ""),
            .wo_b_rows = try dkern.wo_b_rows.build(),
            .head4 = try .init(false),
            .head4_own = try .init(true),
            .head16 = try .init(),
            .route_one_barrier = try buildKernel("dsv41tp_route_one_barrier", &.{ "logits", "bias", "scal" }, &.{ "idx", "wts" }, ROUTE_ONE_BARRIER_SOURCE, ""),
        };
    }

    fn deinit(d: *Dec) void {
        d.in_proj.deinit();
        d.idx_score.deinit();
        d.topk.deinit();
        d.moe_fp4.deinit();
        d.wo_a.deinit();
        d.wo_a_tiles.deinit();
        d.wo_a_first.deinit();
        if (d.wo_a_few) |f| f.deinit();
        d.ends.deinit();
        d.head4.deinit();
        d.head4_own.deinit();
        d.head16.deinit();
        for ([_]mlx.mlx_fast_metal_kernel{ d.wq_b, d.ring, d.attn, d.attn_fresh, d.attn_live, d.ffn_pre, d.ffn_pre_lone, d.ffn_pre_wait, d.wo_b_ring, d.ffn_pre_rows, d.wo_b_rows, d.route_one_barrier }) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
    }
};

/// CED (the tech report's causal encoder-decoder): the decoder's first layer, when the layout has one. Every layer from
/// the last KV source on reads ratio-1 rows, so a prefill chunk runs them over its last `sliding_window` rows only.
/// Engram layers must sit in the encoder, where the rows they read exist.
pub fn cedSplit(c: *const Config) ?usize {
    if (!c.has_sliding_window or c.sliding_window == 0 or c.dsv41_kv_sources == 0) return null;
    const n: usize = c.num_hidden_layers;
    const split: usize = 63 - @clz(c.dsv41_kv_sources);
    if (split == 0 or split >= n or n > c.dsv4_compress_ratios.len) return null;
    for (split..n) |l| if (c.dsv4_compress_ratios[l] != 1) return null;
    for (c.dsv41_engram_layers[0..c.dsv41_n_engram_layers]) |l| if (l >= split) return null;
    for (c.dsv4_dspark_target_layers[0..c.dsv4_n_dspark_target_layers]) |l| if (l < split) return null;
    return split;
}

/// Each rank owns its vocabulary shard. A dense head stays as it is for the trunk's scores. Rounded copies stand beside it: 8 bit and int8 for the drafter's
/// (`drafts`), and the upper halves of the 8-bit codes for a first look. With `head16.rounded` the copies give the trunk's scores, too.
fn headPart(m: *Dsv41Model, w: *Weights, l: Lin, t: Shard, drafts: bool) !HeadPart {
    const r = vocabRange(m.vocab, t.rank, t.size);
    if (r.lo >= r.hi) return error.Dsv41VocabSplit;
    var p = l;
    inline for (.{ "w", "s", "b" }) |f| if (@field(l, f).ctx != null) {
        @field(p, f) = try ownRows(m, @field(l, f), r.lo, r.hi);
        release(m, w, @field(l, f));
    };
    var int8: ?dkern.int8_head.Weights = null;
    var own: ?dkern.head16.Own = null;
    const dense = p.s.ctx == null;
    if (dense) {
        if (!dkern.head16.rounded()) {
            var kept = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&kept, p.w));
            const gpu = mlx.metalKernelsAvailable() and !mlx.virtualGpu() and mlx.streamIsGpu(m.s);
            own = .{ .w = try m.own(kept), .kern = if (gpu) &m.dec.head16 else null };
        }
        // Before the dense weights go: the int8 head keeps them.
        if (own == null or drafts) int8 = try dkern.int8_head.load(m, p.w);
        p = try quantizeLin(m, w, p, 8, 64);
    }
    var part: HeadPart = .{ .lin = p, .own = own, .lo = r.lo, .hi = r.hi, .rows = r.rows, .size = t.size, .int8 = int8 };
    try addUpper(m, &part);
    // The int8 head serves the drafter at every width, and without a drafter nothing reads the codes. `upper` goes on with their scales and biases.
    if (own != null and (!drafts or int8 != null)) {
        release(m, w, part.lin.w);
        part.lin.w = none;
        if (part.int8) |*x| x.from = 1;
    }
    if (own != null)
        log.info("[dsv41_tp] vocabulary head: every token from the pack's own weights\n", .{})
    else if (dense)
        log.info("[dsv41_tp] " ++ dkern.head16.env ++ "=1 LOSSY: every token from a vocabulary head rounded to 8 bits\n", .{});
    return part;
}

/// The kernels that pick a lone row's token from `part` with its second copy.
pub fn shortKernels(m: *const Dsv41Model, part: *const HeadPart) *const dkern.head4.Kernels {
    return if (part.own != null) &m.dec.head4_own else &m.dec.head4;
}

/// Lets go of the head's second copy: every token comes from the whole head.
pub fn dropUpper(m: *Dsv41Model) void {
    const u = m.head_part.upper orelse return;
    m.head_part.upper = null;
    for ([_]A{ u.w, u.far }) |x| _ = disown(m, x);
    // A load is under way: its memory goes back to the system.
    _ = mlx.mlx_clear_cache();
}

/// The bytes of the second copy that a lone row's token reads beside a head of `rows` rows; 0 where this machine or the head has no kernels for it.
fn upperBytes(rows: u64, width: u64) u64 {
    return if (mlx.metalKernelsAvailable() and !mlx.virtualGpu() and device.naxAvailable()) dkern.head4.Upper.bytes(rows, width) else 0;
}

/// Gives the rank's head `part` its second copy, or the reason why not, and a line of the log about either. None where one of the ranks has no kernels
/// for its part.
fn addUpper(m: *Dsv41Model, part: *HeadPart) !void {
    const p = &part.lin;
    for (0..part.size) |i| {
        const r = vocabRange(m.vocab, i, part.size);
        if (upperBytes(r.hi - r.lo, m.cfg.hidden_size) == 0) return;
    }
    const bytes = upperBytes(@intCast(dim(p.w, 0)), m.cfg.hidden_size);
    const why = if (!ramFits(bytes)) blk: {
        part.without = .no_room;
        break :blk "no room";
    } else blk: {
        // The file's reading does not count.
        try evalAll(&.{ p.w, p.s, p.b });
        const start = crt.monotonicMs();
        part.upper = try dkern.head4.Upper.of(m, p, if (part.own) |o| o.w else null) orelse break :blk "a head that it does not serve";
        log.info("[dsv41] the head a second time in 4 bits: {d} MB, made in {d} ms\n", .{ bytes / 1_000_000, crt.monotonicMs() - start });
        return;
    };
    log.info("[dsv41] the head a second time in 4 bits: {s}, every token comes from the whole head\n", .{why});
}

/// Rows `[lo, hi)` of the 2-D `x`, in a buffer of their own, evaluated and owned by `m`.
pub fn ownRows(m: *Dsv41Model, x: A, lo: usize, hi: usize) !A {
    const sh = mlx.getShape(x);
    const start = [_]c_int{ ci(lo), 0 };
    const stop = [_]c_int{ ci(hi), sh[1] };
    const strides = [_]c_int{ 1, 1 };
    var v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v);
    try mlx.check(mlx.mlx_slice(&v, x, &start, 2, &stop, 2, &strides, 2, m.s));
    const o = try m.own(try array_util.materializedOwnedCopy(m.s, v));
    try mlx.check(mlx.mlx_array_eval(o));
    return o;
}

/// Every rank's head rows `part` (`headOf`) gathered into the logits `[L, vocab]` f32.
pub fn headJoin(sc: *Scope, m: *const Dsv41Model, part: A) !A {
    const gather = clusterHooks().tp_gather orelse return error.DsvTpNotJoined;
    return sc.astype(try vocabJoin(sc, try sc.keep(try gather(part)), m.head_part.size, m.vocab), .float32);
}

/// The final norm and this rank's head rows (`vocabPart`), or the whole head, over the collapsed rows `h`.
pub fn headOf(sc: *Scope, m: *const Dsv41Model, h: A) !A {
    const xn = try sc.rms(h, m.norm, m.cfg.rms_norm_eps);
    return vocabPart(sc, &m.head_part, xn);
}

/// The rows of a chunk the decoder runs over (its last `sliding_window`) when the chunk replays: last-row logits only,
/// `ced_min_skip` rows to skip. A chunk that does not replay runs the full forward, its window continuing from the rows the last replay wrote.
fn cedTail(m: *const Dsv41Model, st: *const State, L: usize, want: Want) ?usize {
    if (m.ced_split == null or want != .last) return null;
    const w: usize = m.cfg.sliding_window;
    const min_rows = if (st.decoder_stale) w else w + m.ced_min_skip;
    // The rows behind a cut come on top, so that each sees the window it sees in a pass of its own.
    const behind = if (st.cut) |c| (st.n + L) -| c.at else 0;
    if (L - behind < min_rows) return null;
    return if (@import("builtin").is_test and last_rows.short_replay) w else w + behind;
}

const NameBuf = [192]u8;

pub fn getW(w: *const Weights, comptime fmt: []const u8, args: anytype) !A {
    var buf: NameBuf = undefined;
    const name = std.fmt.bufPrint(&buf, fmt, args) catch return error.NameTooLong;
    return w.get(name) orelse {
        log.err("deepseek_v41: missing weight {s}\n", .{name});
        return error.MissingWeight;
    };
}

pub fn getOpt(w: *const Weights, comptime fmt: []const u8, args: anytype) ?A {
    var buf: NameBuf = undefined;
    const name = std.fmt.bufPrint(&buf, fmt, args) catch return null;
    return w.get(name);
}

pub fn getLin(w: *const Weights, in_dim: usize, comptime base: []const u8, args: anytype) !Lin {
    const wt = try getW(w, base ++ ".weight", args);
    const sc = getOpt(w, base ++ ".scales", args) orelse return .{ .w = wt };
    const bi = getOpt(w, base ++ ".biases", args) orelse none;
    const qp = params.quantParamsFromGeometry(wt, sc, bi.ctx != null, @intCast(in_dim)) orelse {
        var buf: NameBuf = undefined;
        log.err("deepseek_v41: {s} has a quantized layout this build does not read\n", .{std.fmt.bufPrint(&buf, base, args) catch base});
        return error.Dsv41QuantGeometry;
    };
    return .{ .w = wt, .s = sc, .b = bi, .qp = qp };
}

/// A dense weight that an mxfp8 code plus e8m0 scale per 32 columns holds
/// exactly (fp8 blocks a converter widened to bf16) as that pair, half the
/// bytes; null when any value would move.
fn exactMxfp8(s: S, w: A) !?[2]A {
    if (mlx.mlx_array_ndim(w) != 2 or @mod(dim(w, -1), 32) != 0) return null;
    var qv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qv);
    try mlx.check(mlx.mlx_quantize(&qv, w, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", none, s));
    var q = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(q);
    try mlx.check(mlx.mlx_vector_array_get(&q, qv, 0));
    var sc = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sc);
    try mlx.check(mlx.mlx_vector_array_get(&sc, qv, 1));
    var d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(d);
    try mlx.check(mlx.mlx_dequantize(&d, q, sc, none, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", none, .{ .value = mlx.mlx_array_dtype(w), .has_value = true }, s));
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, d, w, false, s));
    try mlx.check(mlx.mlx_array_eval(eq));
    var same: bool = false;
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    if (!same) {
        _ = mlx.mlx_array_free(q);
        _ = mlx.mlx_array_free(sc);
        return null;
    }
    const pair = [_]A{ q, sc };
    try evalAll(&pair);
    return pair;
}

/// `l` (dense) as affine `bits` over groups of `gs`, the dense weight released.
fn quantizeLin(m: *Dsv41Model, w: *Weights, l: Lin, bits: u32, gs: u32) !Lin {
    var qv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qv);
    try mlx.check(mlx.mlx_quantize(&qv, l.w, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", none, m.s));
    var t: [3]A = undefined;
    for (&t, 0..) |*a, i| {
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&o, qv, i));
        a.* = try m.own(o);
    }
    try evalAll(&t);
    release(m, w, l.w);
    return .{ .w = t[0], .s = t[1], .b = t[2], .qp = .{ .bits = bits, .group_size = gs } };
}

fn bankOf(l: Lin) Bank {
    return .{ .w = l.w, .s = l.s, .b = l.b, .qp = l.qp };
}

/// A constant array of `shape` filled with `v`, owned by `m` and evaluated.
fn ownConst(m: *Dsv41Model, shape: []const c_int, dt: mlx.mlx_dtype, v: f32) !A {
    const one = mlx.mlx_array_new_float(v);
    defer _ = mlx.mlx_array_free(one);
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_full(&o, shape.ptr, shape.len, one, dt, m.s));
    _ = try m.own(o);
    try mlx.check(mlx.mlx_array_eval(o));
    return o;
}

/// The first `rows` rows of `x` (any rank; evaluated, owned by the model): a view, no copy.
fn ownLead(m: *Dsv41Model, x: A, rows: usize) !A {
    const sh = mlx.getShape(x);
    var start: [4]c_int = @splat(0);
    var stop: [4]c_int = undefined;
    @memcpy(stop[0..sh.len], sh);
    stop[0] = ci(rows);
    const step: [4]c_int = @splat(1);
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&o, x, &start, sh.len, &stop, sh.len, &step, sh.len, m.s));
    _ = try m.own(o);
    try mlx.check(mlx.mlx_array_eval(o));
    return o;
}

/// `x` cast to `dt` and evaluated, owned by the model.
pub fn ownCast(m: *Dsv41Model, x: A, dt: mlx.mlx_dtype) !A {
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&o, x, dt, m.s));
    _ = try m.own(o);
    try mlx.check(mlx.mlx_array_eval(o));
    return o;
}

fn ownReshape(m: *Dsv41Model, x: A, shape: []const c_int) !A {
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_reshape(&o, x, shape.ptr, shape.len, m.s));
    _ = try m.own(o);
    try mlx.check(mlx.mlx_array_eval(o));
    return o;
}

fn loadHc(m: *Dsv41Model, w: *const Weights, comptime pfx: []const u8, li: usize, comptime which: []const u8) !Hc {
    const hc = m.cfg.dsv4_hc_mult;
    const scale = try ownCast(m, try getW(w, pfx ++ ".{d}.hc_" ++ which ++ "_scale", .{li}), .float32);
    var ids: [64]i32 = undefined;
    const mix = (2 + hc) * hc;
    for (0..mix) |k| ids[k] = if (k < hc) 0 else if (k < 2 * hc) 1 else 2;
    const idx = mlx.mlx_array_new_data(&ids, &[_]c_int{ci(mix)}, 1, .int32);
    defer _ = mlx.mlx_array_free(idx);
    var sv = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_take_axis(&sv, scale, idx, 0, m.s));
    _ = try m.own(sv);
    try mlx.check(mlx.mlx_array_eval(sv));
    return .{
        .fn_w = try ownCast(m, try getW(w, pfx ++ ".{d}.hc_" ++ which ++ "_fn", .{li}), .float32),
        .scale = sv,
        .base = try ownCast(m, try getW(w, pfx ++ ".{d}.hc_" ++ which ++ "_base", .{li}), .float32),
    };
}

/// `a` and `b` (same quantized format) as one array of their rows stacked
/// along `axis`; the originals released (owned, or the weights map's).
fn fuseRows(m: *Dsv41Model, w: *Weights, a: Lin, b: Lin, axis: c_int) !?Lin {
    if (a.s.ctx == null or b.s.ctx == null or a.qp.bits != b.qp.bits or a.qp.group_size != b.qp.group_size or a.qp.mode != b.qp.mode or (a.b.ctx == null) != (b.b.ctx == null)) return null;
    var out: Lin = .{ .w = none, .qp = a.qp };
    inline for (.{ "w", "s", "b" }) |f| {
        const x = @field(a, f);
        if (x.ctx != null) {
            const vec = mlx.mlx_vector_array_new_data(&[_]A{ x, @field(b, f) }, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            var o = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_concatenate_axis(&o, vec, axis, m.s));
            @field(out, f) = try m.own(o);
            try mlx.check(mlx.mlx_array_eval(o));
        }
    }
    inline for (.{ "w", "s", "b" }) |f| {
        release(m, w, @field(a, f));
        release(m, w, @field(b, f));
    }
    return out;
}

/// A KV source's compressor: above ratio 1 its kv and gate rows as one linear (`poolLin`).
fn compOf(m: *Dsv41Model, w: *Weights, comptime pfx: []const u8, li: usize, ratio: u8) !Comp {
    const d = m.cfg.hidden_size;
    const kv = try getLin(w, d, pfx ++ ".{d}.attn.compressor.wkv", .{li});
    const norm = try ownCast(m, try getW(w, pfx ++ ".{d}.attn.compressor.norm.weight", .{li}), m.act);
    if (ratio <= 1) return .{ .wkv = kv, .norm = norm };
    const gate = try getLin(w, d, pfx ++ ".{d}.attn.compressor.wgate", .{li});
    return .{ .wkv = try poolLin(m, w, kv, gate), .norm = norm };
}
/// `kv` and `gate` as `Comp.wkv` holds them above ratio 1: rows fused when the
/// formats agree (affine scales and biases widened to f32; dense rows as
/// stored, `denseF32x` reads them), else both dequantized to f32 rows.
fn poolLin(m: *Dsv41Model, w: *Weights, kv: Lin, gate: Lin) !Lin {
    if (try fuseRows(m, w, kv, gate, 0)) |f| {
        var out = f;
        if (f.qp.mode == .affine) inline for (.{ "s", "b" }) |n| if (@field(f, n).ctx != null) {
            @field(out, n) = try m.own(try evalOne(try astypeArr(@field(f, n), .float32, m.s)));
            release(m, w, @field(f, n));
        };
        return out;
    }
    const dense = kv.s.ctx == null and gate.s.ctx == null and mlx.mlx_array_dtype(kv.w) == mlx.mlx_array_dtype(gate.w);
    var rows: [2]A = undefined;
    for ([_]Lin{ kv, gate }, &rows) |l, *r| {
        var d = mlx.mlx_array_new();
        if (dense) try mlx.check(mlx.mlx_copy(&d, l.w, m.s)) else if (l.s.ctx == null) try mlx.check(mlx.mlx_astype(&d, l.w, .float32, m.s)) else try mlx.check(mlx.mlx_dequantize(&d, l.w, l.s, l.b, mlx.mlx_optional_int.some(@intCast(l.qp.group_size)), mlx.mlx_optional_int.some(@intCast(l.qp.bits)), l.qp.mode.cstr(), none, .{ .value = .float32, .has_value = true }, m.s));
        r.* = d;
    }
    defer for (rows) |r| {
        _ = mlx.mlx_array_free(r);
    };
    const vec = mlx.mlx_vector_array_new_data(&rows, 2);
    defer _ = mlx.mlx_vector_array_free(vec);
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 0, m.s));
    const out: Lin = .{ .w = try m.own(try evalOne(o)) };
    inline for (.{ "w", "s", "b" }) |n| {
        release(m, w, @field(kv, n));
        release(m, w, @field(gate, n));
    }
    return out;
}

fn astypeArr(x: A, dt: mlx.mlx_dtype, s: S) !A {
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&o, x, dt, s));
    return o;
}

fn evalOne(x: A) !A {
    mlx.check(mlx.mlx_array_eval(x)) catch |e| {
        _ = mlx.mlx_array_free(x);
        return e;
    };
    return x;
}

/// Frees `x` where the model owns it. False: it does not.
fn disown(m: *Dsv41Model, x: A) bool {
    for (m.owned.items, 0..) |o, i| if (o.ctx == x.ctx) {
        _ = mlx.mlx_array_free(m.owned.swapRemove(i));
        return true;
    };
    return false;
}

/// Free `x` wherever it is held: the model's owned list or the weights map.
pub fn release(m: *Dsv41Model, w: *Weights, x: A) void {
    if (x.ctx == null or disown(m, x)) return;
    var it = w.map.iterator();
    while (it.next()) |kv| if (kv.value_ptr.ctx == x.ctx) {
        w.remove(kv.key_ptr.*);
        return;
    };
}

fn fuseExperts(m: *Dsv41Model, w: *Weights, e: Experts) !Experts {
    const g: Lin = .{ .w = e.gate.w, .s = e.gate.s, .b = e.gate.b, .qp = e.gate.qp };
    const u: Lin = .{ .w = e.up.w, .s = e.up.s, .b = e.up.b, .qp = e.up.qp };
    const f = (try fuseRows(m, w, g, u, 1)) orelse return e;
    const gu = bankOf(f);
    return .{ .gate = .{ .w = none }, .up = .{ .w = none }, .down = e.down, .gu = gu, .views = .{ try oneExpert(m, gu), try oneExpert(m, e.down) } };
}

fn oneExpert(m: *Dsv41Model, b: Bank) !Bank {
    var out = b;
    inline for (.{ "w", "s", "b" }) |f| if (@field(b, f).ctx != null) {
        const a = @field(b, f);
        var v = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&v, a, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, ci(dim(a, 1)), ci(dim(a, 2)) }, 3, &[_]c_int{ 1, 1, 1 }, 3, m.s));
        @field(out, f) = try m.own(v);
    };
    return out;
}

/// Routed experts: stacked banks under the pack's names, or per-expert tensors stacked here.
fn loadExperts(m: *Dsv41Model, w: *Weights, comptime pfx: []const u8, li: usize, n_experts: usize, inter: usize) !Experts {
    const d = m.cfg.hidden_size;
    if (getOpt(w, pfx ++ ".{d}.ffn.experts.gate_proj.weight", .{li}) != null) return .{
        .gate = bankOf(try getLin(w, d, pfx ++ ".{d}.ffn.experts.gate_proj", .{li})),
        .up = bankOf(try getLin(w, d, pfx ++ ".{d}.ffn.experts.up_proj", .{li})),
        .down = bankOf(try getLin(w, inter, pfx ++ ".{d}.ffn.experts.down_proj", .{li})),
    };
    if (getOpt(w, pfx ++ ".{d}.ffn.experts.w1.weight", .{li}) != null) return .{
        .gate = bankOf(try getLin(w, d, pfx ++ ".{d}.ffn.experts.w1", .{li})),
        .up = bankOf(try getLin(w, d, pfx ++ ".{d}.ffn.experts.w3", .{li})),
        .down = bankOf(try getLin(w, inter, pfx ++ ".{d}.ffn.experts.w2", .{li})),
    };
    if (getOpt(w, pfx ++ ".{d}.ffn.experts.0.w1.weight", .{li}) != null) {
        var banks: [3]Bank = undefined;
        inline for (.{ "w1", "w3", "w2" }, 0..) |proj, k| {
            const in_dim = if (k == 2) inter else d;
            var parts: [3]std.ArrayList(A) = .{ .empty, .empty, .empty };
            defer for (&parts) |*p| p.deinit(m.gpa);
            var first: Lin = undefined;
            for (0..n_experts) |e| {
                const l = try getLin(w, in_dim, pfx ++ ".{d}.ffn.experts.{d}." ++ proj, .{ li, e });
                if (e == 0) first = l;
                if (l.qp.bits != first.qp.bits or l.qp.group_size != first.qp.group_size or l.qp.mode != first.qp.mode or (l.b.ctx == null) != (first.b.ctx == null)) return error.Dsv41QuantGeometry;
                try parts[0].append(m.gpa, l.w);
                if (l.s.ctx != null) try parts[1].append(m.gpa, l.s);
                if (l.b.ctx != null) try parts[2].append(m.gpa, l.b);
            }
            var bank: Bank = .{ .w = undefined, .qp = first.qp };
            inline for (.{ .{ "w", "weight" }, .{ "s", "scales" }, .{ "b", "biases" } }, 0..) |f, p| {
                if (parts[p].items.len > 0) {
                    @field(bank, f[0]) = try m.own(try mlx.stackEvaluated(parts[p].items, m.s));
                    // The stack holds the experts now: the map's copies go, or the bank is resident twice.
                    for (0..n_experts) |e| {
                        var buf: NameBuf = undefined;
                        w.remove(std.fmt.bufPrint(&buf, pfx ++ ".{d}.ffn.experts.{d}." ++ proj ++ "." ++ f[1], .{ li, e }) catch return error.NameTooLong);
                    }
                }
            }
            banks[k] = bank;
        }
        return .{ .gate = banks[0], .up = banks[1], .down = banks[2] };
    }
    log.err("deepseek_v41: {s}.{d} has no routed experts\n", .{ pfx, li });
    return error.MissingWeight;
}

/// Read the resident matrix after any load-time fold. Only an exact conversion
/// may replace it with codes for the output blocks.
pub fn loadWoA(m: *Dsv41Model, w: *Weights, comptime pfx: []const u8, li: usize) !Lin {
    const c = &m.cfg;
    const heads = c.num_attention_heads;
    const hd = c.head_dim;
    const og = c.dsv4_o_groups;
    const ol = c.dsv4_o_lora_rank;
    var wo_a = try getLin(w, heads * hd / og, pfx ++ ".{d}.attn.wo_a", .{li});
    if (wo_a.s.ctx == null) if (try exactMxfp8(m.s, wo_a.w)) |pair| {
        // A decode step reads every wo_a: half the bytes, the same values.
        wo_a = .{ .w = try m.own(pair[0]), .s = try m.own(pair[1]), .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 } };
        var buf: NameBuf = undefined;
        w.remove(try std.fmt.bufPrint(&buf, pfx ++ ".{d}.attn.wo_a.weight", .{li}));
    };
    inline for (.{ "w", "s", "b" }) |field| {
        const x = @field(wo_a, field);
        if (x.ctx != null) @field(wo_a, field) = try ownReshape(m, x, &.{ ci(og), ci(ol), @intCast(dim(x, -1)) });
    }
    return wo_a;
}

pub fn loadLayer(m: *Dsv41Model, w: *Weights, comptime pfx: []const u8, li: usize) !Layer {
    const c = &m.cfg;
    const d = c.hidden_size;
    const heads = c.num_attention_heads;
    const hd = c.head_dim;
    const og = c.dsv4_o_groups;
    const inter = c.moe_intermediate_size;
    const ol = c.dsv4_o_lora_rank;
    // A DSpark stage has a window alone and experts of its own count.
    const stage = comptime std.mem.eql(u8, pfx, "mtp");
    const ratio: u8 = if (stage) 0 else c.dsv4_compress_ratios[li];
    const is_kv = !stage and m.isKvSource(li);
    const is_ix = !stage and m.isIndexSource(li);
    const wo_a = try loadWoA(m, w, pfx, li);
    const sink = blk: {
        const raw = try getW(w, pfx ++ ".{d}.attn.attn_sink", .{li});
        var r = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&r, raw, &[_]c_int{ 1, ci(heads), 1 }, 3, m.s));
        defer _ = mlx.mlx_array_free(r);
        break :blk try ownCast(m, r, .float32);
    };
    const n_experts: usize = if (stage) c.dsv41_dspark_experts else c.num_experts;
    var ly: Layer = .{
        .attn_norm = try ownCast(m, try getW(w, pfx ++ ".{d}.attn_norm.weight", .{li}), m.act),
        .ffn_norm = try ownCast(m, try getW(w, pfx ++ ".{d}.ffn_norm.weight", .{li}), m.act),
        .q_norm = try ownCast(m, try getW(w, pfx ++ ".{d}.attn.q_norm.weight", .{li}), m.act),
        .kv_norm = try ownCast(m, try getW(w, pfx ++ ".{d}.attn.kv_norm.weight", .{li}), m.act),
        .hc_attn = try loadHc(m, w, pfx, li, "attn"),
        .hc_ffn = try loadHc(m, w, pfx, li, "ffn"),
        .wq_a = try getLin(w, d, pfx ++ ".{d}.attn.wq_a", .{li}),
        .wq_b = try getLin(w, c.dsv4_q_lora_rank, pfx ++ ".{d}.attn.wq_b", .{li}),
        .wkv = try getLin(w, d, pfx ++ ".{d}.attn.wkv", .{li}),
        .wo_a = wo_a,
        .wo_b = try getLin(w, og * ol, pfx ++ ".{d}.attn.wo_b", .{li}),
        .sink = sink,
        .ratio = ratio,
        .comp = if (is_kv) try compOf(m, w, pfx, li, ratio) else null,
        .idx = if (is_ix) .{
            .wq_b = try getLin(w, c.dsv4_q_lora_rank, pfx ++ ".{d}.attn.indexer.wq_b", .{li}),
            .weights_proj = try getLin(w, d, pfx ++ ".{d}.attn.indexer.weights_proj", .{li}),
            .wk = if (is_kv) try getLin(w, hd, pfx ++ ".{d}.attn.indexer.wk", .{li}) else null,
            .k_norm = if (is_kv) try ownCast(m, try getW(w, pfx ++ ".{d}.attn.indexer.k_norm.weight", .{li}), m.act) else none,
        } else null,
        .gate_w = try getW(w, pfx ++ ".{d}.ffn.gate.weight", .{li}),
        .gate_bias = try ownReshape(m, try ownCast(m, try getW(w, pfx ++ ".{d}.ffn.gate.bias", .{li}), .float32), &.{ 1, ci(n_experts) }),
        .top_k = if (stage) c.dsv41_dspark_top_k else c.num_experts_per_tok,
        .shared = .{
            try getLin(w, d, pfx ++ ".{d}.ffn.shared_experts.w1", .{li}),
            try getLin(w, d, pfx ++ ".{d}.ffn.shared_experts.w3", .{li}),
            try getLin(w, inter, pfx ++ ".{d}.ffn.shared_experts.w2", .{li}),
        },
        .experts = try fuseExperts(m, w, try loadExperts(m, w, pfx, li, n_experts, inter)),
    };
    if (!stage and c.dsv41_vision) if (getOpt(w, pfx ++ ".{d}.ffn.gate.bias_vl", .{li})) |b| {
        ly.gate_bias_vl = try ownReshape(m, try ownCast(m, b, .float32), &.{ 1, ci(n_experts) });
    };
    if (try fuseRows(m, w, ly.shared[0], ly.shared[1], 0)) |f| {
        ly.shared_gu = f;
        ly.shared[0] = .{ .w = none };
        ly.shared[1] = .{ .w = none };
    }
    if (!stage or ly.wq_a.qp.mode == .mxfp8) if (try fuseRows(m, w, ly.wq_a, ly.wkv, 0)) |f| {
        ly.q_kv = f;
        ly.wq_a = .{ .w = none, .qp = f.qp };
        ly.wkv = .{ .w = none, .qp = f.qp };
        if (stage) {
            // Reuse the packed storage. Commit projects wkv alone and a solo draft still uses two products.
            var sc = Scope.init(m.gpa, m.s);
            defer sc.deinit();
            const cut = c.dsv4_q_lora_rank;
            inline for (.{ "w", "s", "b" }) |field| {
                const rows = @field(f, field);
                if (rows.ctx != null) {
                    @field(ly.wq_a, field) = try m.own(sc.out(try sc.slice(rows, 0, 0, cut)));
                    @field(ly.wkv, field) = try m.own(sc.out(try sc.slice(rows, 0, cut, cut + hd)));
                }
            }
        }
    };
    return ly;
}

/// `inference/model.py` `precompute_freqs_cis` as fast_rope periods: YaRN
/// fades the dims past the training context by `factor` when `orig > 0`.
fn buildRope(m: *Dsv41Model, base: f64, orig: u32, factor: f64, beta_fast: f64, beta_slow: f64) !Rope {
    const rd = m.cfg.dsv4_rope_head_dim;
    var fwd: [256]f32 = undefined;
    var inv: [256]f32 = undefined;
    const dimf: f64 = @floatFromInt(rd);
    var low: f64 = 0;
    var high: f64 = 0;
    if (orig > 0) {
        const corr = struct {
            fn f(rot: f64, dd: f64, b: f64, o: f64) f64 {
                return dd * @log(o / (rot * 2.0 * std.math.pi)) / (2.0 * @log(b));
            }
        }.f;
        const o: f64 = @floatFromInt(orig);
        low = @max(@floor(corr(beta_fast, dimf, base, o)), 0);
        high = @min(@ceil(corr(beta_slow, dimf, base, o)), dimf - 1);
    }
    for (0..rd / 2) |k| {
        const e: f32 = @as(f32, @floatFromInt(2 * k)) / @as(f32, @floatFromInt(rd));
        var fr: f32 = 1.0 / std.math.pow(f32, @floatCast(base), e);
        if (orig > 0) {
            const ramp: f32 = @floatCast(std.math.clamp((@as(f64, @floatFromInt(k)) - low) / @max(high - low, 1e-3), 0, 1));
            const smooth = 1 - ramp;
            fr = fr / @as(f32, @floatCast(factor)) * (1 - smooth) + fr * smooth;
        }
        fwd[k] = 1.0 / fr;
        inv[k] = -fwd[k];
    }
    const shape = [_]c_int{ci(rd / 2)};
    return .{
        .fwd = try m.own(mlx.mlx_array_new_data(&fwd, &shape, 1, .float32)),
        .inv = try m.own(mlx.mlx_array_new_data(&inv, &shape, 1, .float32)),
    };
}

/// Decode attention for one (row, head) per threadgroup: the window rows the
/// query sees (read from the ring after this step's write) then its selected
/// compressed rows, f32 online softmax split over NSG simdgroups, the sink in
/// the denominator only. meta = {p0, L, K, window, cap, n_comp}.
const ATTN_DEC_BODY = kernelSource("plugins/deepseek_v41/kernels/attn_dec_body.metal");
pub const ATTN_DEC_SOURCE = ATTN_DEC_BODY ++ kernelSource("plugins/deepseek_v41/kernels/attn_dec_epilogue.metal");

/// `ropeTail` with `attnOut`'s inverse periods on a head channel the attention
/// just wrote (`v`, at position `pos`): pairs are adjacent lanes, so every lane
/// of the simdgroup must call it. `P`: MLX passes `periods` as a constant
/// pointer under 8 elements, else a device one.
pub const UNROPE_HEADER = kernelSource("plugins/deepseek_v41/kernels/unrope_header.metal");

/// `ATTN_DEC_SOURCE` over one of S splits of its rows: the split's max, sum and
/// unnormalized output (`ATTN_MERGE_SOURCE` finishes it).
pub const ATTN_SPLIT_SOURCE = ATTN_DEC_BODY ++ kernelSource("plugins/deepseek_v41/kernels/attn_split_epilogue.metal");

/// The S partials of one (row, head) `ATTN_SPLIT_SOURCE` wrote, merged with
/// the sink in the denominator, then `attnOut`'s inverse rope (as
/// `ATTN_DEC_SOURCE` ends); one thread a channel.
pub const ATTN_MERGE_SOURCE = kernelSource("plugins/deepseek_v41/kernels/attn_merge.metal");

/// The simdgroups of a threadgroup of `ATTN_SPLIT_SOURCE`.
pub const ATTN_DEC_NSG = 8;

/// A wide span's softmax, one simdgroup per (row, head): the raw window scores
/// `lw` [L*H, Wk] under the band (query l sees columns (wp + l - window, wp + l]),
/// the raw selected scores `lc` [L, H, K] where the pick is >= 0, scaled by
/// `scal` here in f32, max and sum in f32 with the sink in the denominator
/// only, the normalized probabilities written in `OT`. NJ columns a lane.
/// meta = {wp, window, Wk, K}.
pub const ATTN_SOFTMAX_SOURCE = kernelSource("plugins/deepseek_v41/kernels/attn_softmax.metal");

/// The most window + selected columns `attnWide` scores (NJ <= 32 floats a lane); wider spans keep the f32 chain.
const ATTN_SOFTMAX_MAX_COLS = 1024;

/// `attnGather`'s three kernels: scores of each row against its own window and selected rows read in place
/// (`ATTN_QK_SOURCE`), the masked softmax with the sink (`ATTN_SM_SOURCE`), the weighted rows (`ATTN_PV_SOURCE`).
pub const ATTN_QK_SOURCE = kernelSource("plugins/deepseek_v41/kernels/attn_qk.metal");
pub const ATTN_SM_SOURCE = kernelSource("plugins/deepseek_v41/kernels/attn_sm.metal");
pub const ATTN_PV_SOURCE = kernelSource("plugins/deepseek_v41/kernels/attn_pv.metal");
pub const MPP_HEADER = kernelSource("kernels/common/mpp_tensor.metal");

/// A full piece's spans' attention evaluated stage by stage. A piece's sum is
/// committed at its last span, and MLX encodes what it needs span by span: scores, softmax, heads, then the next
/// span's, each softmax and heads launch behind a barrier (it reads what the launch before wrote). Here the piece
/// first commits its spans' scores, then their probabilities: the launches of a stage read nothing a launch of the
/// same stage wrote, so they share an epoch and their tails overlap. The arrays, the launches and their inputs are
/// the same; only the order MLX encodes them in changes, so the words are the same.
pub const AttnStages = struct {
    /// Span k's scores and probabilities (retained; none where its attention kept none, or once its piece took them).
    s: []A,
    p: []A,
    /// The span whose attention is being built.
    k: usize = 0,

    fn init(gpa: std.mem.Allocator, spans: usize) !AttnStages {
        const s = try gpa.alloc(A, 2 * spans);
        @memset(s, none);
        return .{ .s = s[0..spans], .p = s[spans..] };
    }
    fn deinit(st: *AttnStages, gpa: std.mem.Allocator) void {
        for (st.s) |*x| holdOwned(x, none);
        for (st.p) |*x| holdOwned(x, none);
        gpa.free(st.s.ptr[0 .. 2 * st.s.len]);
    }
    /// The gather's lazy scores and probabilities of span `k`.
    fn keep(st: *AttnStages, s: A, p: A) void {
        if (st.k >= st.s.len) return;
        hold(&st.s[st.k], s);
        hold(&st.p[st.k], p);
    }
    /// Spans [first, end): their scores committed, then their probabilities; the handles dropped.
    fn commit(st: *AttnStages, gpa: std.mem.Allocator, ranges: []const [2]usize) !void {
        var ev: std.ArrayList(A) = .empty;
        defer ev.deinit(gpa);
        for ([_][]A{ st.s, st.p }) |stage| {
            ev.clearRetainingCapacity();
            for (ranges) |r| for (stage[r[0]..@min(r[1], stage.len)]) |x| {
                if (x.ctx != null) try ev.append(gpa, x);
            };
            if (ev.items.len > 0) try asyncEvalAll(ev.items);
        }
        for (ranges) |r| for (r[0]..@min(r[1], st.s.len)) |k| {
            holdOwned(&st.s[k], none);
            holdOwned(&st.p[k], none);
        };
    }
};

/// The position from which a full piece's spans' attention is evaluated stage by stage (`AttnStages`);
/// before it, span by span. Only the commit order moves, never a word.
const attn_order_from: usize = 196608;

pub const GatherAttn = struct {
    qk: mlx.mlx_fast_metal_kernel,
    sm: mlx.mlx_fast_metal_kernel,
    pv: mlx.mlx_fast_metal_kernel,

    /// The query tail: `qk` over the unroped heads and their roped tail.
    qk_t: mlx.mlx_fast_metal_kernel,
    /// A 32-head rank's scores and heads on the fragment kernels.
    frag: Frag,
    /// The layer's spans' scores and probabilities kept for its pieces to commit stage by stage (null outside such a
    /// layer).
    stages: ?*AttnStages = null,
    pub const Frag = struct {
        qk: mlx.mlx_fast_metal_kernel,
        pv: mlx.mlx_fast_metal_kernel,

        fn init() !Frag {
            const qk = try buildKernel("dsv41tp_attn_qk_frag4", &.{ "q", "kw", "comp", "picks", "meta", "qt" }, &.{"s"}, acore.qk_frag4_source, MPP_HEADER);
            errdefer _ = mlx.mlx_fast_metal_kernel_free(qk);
            return .{ .qk = qk, .pv = try buildKernel("dsv41tp_attn_pv_frag4", &.{ "p", "kw", "comp", "picks", "meta", "periods" }, &.{"o"}, acore.pv_frag4_source, MPP_HEADER) };
        }
        fn deinit(k: Frag) void {
            _ = mlx.mlx_fast_metal_kernel_free(k.qk);
            _ = mlx.mlx_fast_metal_kernel_free(k.pv);
        }
    };

    fn init() !GatherAttn {
        const pa = std.heap.page_allocator;
        const qk = try buildKernel("dsv41tp_attn_qk", &.{ "q", "kw", "comp", "picks", "meta" }, &.{"s"}, ATTN_QK_SOURCE, MPP_HEADER);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(qk);
        const sm = try buildKernel("dsv41tp_attn_sm", &.{ "s", "picks", "sink", "meta", "scal" }, &.{"p"}, ATTN_SM_SOURCE, "");
        errdefer _ = mlx.mlx_fast_metal_kernel_free(sm);
        const qk_t = try buildKernel("dsv41tp_attn_qk_t", &.{ "q", "kw", "comp", "picks", "meta", "qt" }, &.{"s"}, qtail.attn_qk_t_source, MPP_HEADER);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(qk_t);
        // attn_core.zig: pv's text at 64 output columns a threadgroup, derived from the stock one here (a missed
        // statement refuses the load by name).
        const pv_src = try acore.derivePv64(pa, ATTN_PV_SOURCE);
        defer pa.free(pv_src);
        const pv_ins = [_][*:0]const u8{ "p", "kw", "comp", "picks", "meta", "periods" };
        const pv = try buildKernel("dsv41tp_attn_pv64", &pv_ins, &.{"o"}, pv_src.ptr, MPP_HEADER);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(pv);
        return .{ .qk = qk, .sm = sm, .qk_t = qk_t, .pv = pv, .frag = try .init() };
    }

    fn deinit(self: *GatherAttn) void {
        self.frag.deinit();
        _ = mlx.mlx_fast_metal_kernel_free(self.qk);
        _ = mlx.mlx_fast_metal_kernel_free(self.sm);
        _ = mlx.mlx_fast_metal_kernel_free(self.pv);
        _ = mlx.mlx_fast_metal_kernel_free(self.qk_t);
    }
};

/// The indexer's scores `[L, nb]`: sum over heads of weight * relu(q_h . k_n),
/// a weight being its projection in f32 times `wsc`, keys read in their cached
/// dtype, -inf past the groups row l's query sees ((p0 + l + 1) / ratio).
/// meta = {p0, ratio}.
pub const IDX_SCORE_SOURCE = kernelSource("plugins/deepseek_v41/kernels/idx_score.metal");

/// `IDX_SCORE_SOURCE` for a wide block: one threadgroup a (query, KT-key tile), its four simdgroups
/// each KT/4 keys x every head on 8x8 matrix ops over the keys staged in threadgroup memory; a head
/// tile is relu'd, weighted and summed as it completes, so no [L, IH, nb] scratch. A tile the query
/// cannot see is -inf without the work. `q` arrives in the keys' dtype: the rope kernel rounded it
/// to that dtype before widening, so the cast is exact.
pub const IDX_TILE_SOURCE = kernelSource("plugins/deepseek_v41/kernels/idx_tile.metal");

/// Multi-row `IDX_TILE_SOURCE` on NAX `matmul2d`: one threadgroup scores BM query rows against BN keys
/// staged once in threadgroup memory across all index heads, accumulating `w * relu(q_h . k)` in f32.
pub const IDX_NAX_SOURCE = kernelSource("plugins/deepseek_v41/kernels/idx_nax.metal");

/// Wide NAX indexer (`IH=32, IHD=128`, bf16 keys): 8 simdgroups (`RB=24` query rows/TG), double-buffered
/// 32-key TG tile, single `matmul2d(32, 32, 128)` per query row x key tile.
pub const IDX_NAX_WIDE_SOURCE = kernelSource("plugins/deepseek_v41/kernels/idx_nax_wide.metal");

/// Wide NAX candidate-block gather indexer (`IH=32, IHD=128`, bf16 keys): 8 independent simdgroups,
/// zero threadgroup memory, scoring only each query's `blocks` (`KB * BS` keys) via `matmul2d(16, 32, 32)`.
pub const IDX_NAX_WIDE_GATHER_SOURCE = kernelSource("plugins/deepseek_v41/kernels/idx_nax_wide_gather.metal");

/// `IDX_NAX_WIDE_SOURCE` taking a query row and a 32-key tile on the int8 matrix unit when every head of the row and
/// every key of the tile is coded (prompt/idx_int8.zig), on the bf16 unit otherwise: the same score words. Its rows
/// are taken in an order it makes itself, refused rows first within every 144. Its head sum runs by halves over the
/// lanes, the wide scorer's additions in fewer instructions, and a lane stores one score.
pub const IDX_NAX_WIDE_I8_SOURCE = kernelSource("plugins/deepseek_v41/kernels/idx_nax_wide_i8.metal");

/// A simdgroup a 128-channel vector: its int8 codes and unit exponent as `idx8.encode` makes them, -128 where refused.
pub const IDX_I8_CODE_SOURCE = kernelSource("plugins/deepseek_v41/kernels/idx_i8_code.metal");
/// `IDX_I8_CODE_SOURCE` that also writes the vectors as bf16: a launch's query rows, coded where the wide scorer
/// casts them.
pub const IDX_I8_CODE_Q_SOURCE = IDX_I8_CODE_SOURCE ++ kernelSource("plugins/deepseek_v41/kernels/idx_i8_code_xb.metal");

/// Router logits `[L, E]` in f32 from bf16 rows: one simdgroup an expert,
/// 8 inputs a lane per step.
pub const GATE_SOURCE = kernelSource("plugins/deepseek_v41/kernels/gate.metal");

/// One row a threadgroup, one expert a thread: sqrt-softplus scores, the
/// bias-picked top K (lowest index on ties), their scores normalized
/// (NORM) and scaled.
pub const ROUTE_SOURCE = kernelSource("plugins/deepseek_v41/kernels/route.metal");
/// `ROUTE_SOURCE`'s picks, sums and weights with one barrier a pick.
pub const ROUTE_ONE_BARRIER_SOURCE = kernelSource("plugins/deepseek_v41/kernels/route_one_barrier.metal");

/// `x` [L, K] f32 times dense rows `w` [N, K] (any float dtype) in f32,
/// RPS rows a simdgroup: the product the reference computes after widening w.
pub const DENSE_F32X_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dense_f32x.metal");
const dense_f32x_rps = 4;

/// The K largest of each row of `x` [L, n] f32 (K <= n), as their indices in
/// ascending order, ties to the lower index: a radix select of the order-
/// preserving uint keys, 8 bits a pass, then one pass writing every key above
/// the threshold and the first ties. One threadgroup a row.
pub const TOPK_SOURCE = kernelSource("plugins/deepseek_v41/kernels/topk.metal");

pub const TOPK_HEADER = kernelSource("plugins/deepseek_v41/kernels/topk_header.metal");

/// The hyper-connection mixes: per row, the 24 mixing logits of the flattened
/// stream, rms-scaled, times scale plus base. One threadgroup an R-row x M-mix
/// tile, so each fn and stream load serves the tile; every (row, mix) dot keeps
/// `HC_STAGE_SOURCE`'s order (thread tid the terms k = tid + c * TG in c order,
/// one simd sum, the simdgroups in order), which is what makes the two bit-equal.
pub const HC_MIX_SOURCE = kernelSource("plugins/deepseek_v41/kernels/hc_mix.metal");

/// The stream rows of a `HC_MIX_SOURCE` threadgroup.
const hc_mix_rows = 4;

/// The mixes of a `HC_MIX_SOURCE` threadgroup: the widest tile that divides their count.
fn hcMixCols(mixes: usize) usize {
    return for ([_]usize{ 6, 4, 3, 2 }) |c| {
        if (mixes % c == 0) break c;
    } else 1;
}

/// One hyper-connection stage as two kernels. The staggered collapse reads the PREVIOUS mix (`cpre`), so in
/// `HC_STAGE_SOURCE` threadgroup 0 collapses and rms-norms the stream without waiting for this stage's
/// mixes, while threadgroups 1..MIX each take one mix's dot; the FFN side rebuilds the stream from the
/// block output in every threadgroup and threadgroup 0 stores it. The split (`HC_SPLIT_SOURCE`) is read
/// only later, so the next matmul runs beside it.
pub const HC_STAGE_HEAD = kernelSource("plugins/deepseek_v41/kernels/hc_stage_head.metal");

/// The stream is `x` itself.
const HC_STAGE_LOAD_PLAIN = kernelSource("plugins/deepseek_v41/kernels/hc_stage_load_plain.metal");

/// The stream is `hcExpand(x, y, previous split)`, rounded to T where the expand rounds it.
pub const HC_STAGE_LOAD_EXPAND = kernelSource("plugins/deepseek_v41/kernels/hc_stage_load_expand.metal");

const HC_STAGE_TAIL = kernelSource("plugins/deepseek_v41/kernels/hc_stage_tail.metal");

/// The hc split of the mixes `z` (pre = sigmoid + eps, post = 2 sigmoid, Sinkhorn comb); one simdgroup a row.
pub const HC_SPLIT_SOURCE = kernelSource("plugins/deepseek_v41/kernels/hc_split.metal");

pub const HC_STAGE_SOURCE = HC_STAGE_HEAD ++ HC_STAGE_LOAD_PLAIN ++ HC_STAGE_TAIL;
pub const HC_STAGE_X_SOURCE = HC_STAGE_HEAD ++ HC_STAGE_LOAD_EXPAND ++ HC_STAGE_TAIL;
pub const HC_STAGE_INS = [_][*:0]const u8{ "x", "cpre", "w", "fn", "scale", "base", "eps" };
pub const HC_STAGE_X_INS = [_][*:0]const u8{ "x", "y", "spost", "scomb", "cpre", "w", "fn", "scale", "base", "eps" };
pub const HC_STAGE_OUTS = [_][*:0]const u8{ "h_out", "z" };
/// The FFN's hc stage (`HC_STAGE_X_SOURCE`'s head and expand), the router's logits (`GATE_SOURCE`'s
/// lane sums) and the top-k (`ROUTE_SOURCE`'s statements) as one launch: `ffnPreOne`.
pub const FFN_PRE_SOURCE = HC_STAGE_HEAD ++ HC_STAGE_LOAD_EXPAND ++ kernelSource("plugins/deepseek_v41/kernels/dec_ffn_pre_tail.metal");
/// `FFN_PRE_SOURCE` for one row of a one-row bias whose strips fill the width: a lane reads eight neighbours of its row and of the gate at
/// once, four strips together, the bounds are fixed and the row's guards are gone. The same products and partials, added in the same order. The
/// picks come from two rankings in place of a round each: the same ones in the same order, with the same weights.
pub const FFN_PRE_LONE_SOURCE = blk: {
    const gate = replaced(FFN_PRE_SOURCE, "  const int E = gw_shape[0];", "  metal::atomic_thread_fence(", kernelSource("plugins/deepseek_v41/kernels/dec_gate_wide.metal") ++ "\n");
    var t = replaced(gate, "  // route.metal's picks, sums and weights from here", "  return;\n}\nconst int m = int(role) - 1;", kernelSource("plugins/deepseek_v41/kernels/dec_pick_ranks.metal"));
    for ([_][2][]const u8{
        .{ "threadgroup float t_s[TG], t_v[TOPK * (TG / 32)];\nthreadgroup int t_i[TOPK * (TG / 32)];", "constexpr int KEPT = NGT < TOPK ? NGT : TOPK, RANKED = 8 * KEPT > NGT ? 8 * KEPT : (NGT + 7) / 8 * 8;\nthreadgroup float t_s[TG];\nthreadgroup float4 keys[GE * NGT / 4], cand[RANKED / 4], who[RANKED / 4];\nthreadgroup int pk[TOPK];" },
        .{ "threadgroup T t_h[DD];", "threadgroup uint4 row_storage[DD / 8];\nthreadgroup T* t_h = (threadgroup T*)row_storage;" },
        .{ "const int l = threadgroup_position_in_grid.y;", "constexpr int l = 0;" },
        .{ "const int D = x_shape[2], N = fn_shape[1];", "constexpr int D = DD, N = HC * DD;" },
        .{ "  for (int i = 0; i < HC; ++i) v[i][c] = 0.0f;", "" },
        .{ "  if (d < D) {\n    const auto pr", "  {\n    const auto pr" },
        .{ "  for (int g = 0; g < TG / 32; ++g) tot += t_a[g];", "  #pragma clang loop unroll_count(8)\n  for (int g = 0; g < TG / 32; ++g) tot += t_a[g];" },
        .{ "    if (d < D) {\n      const T hn", "    {\n      const T hn" },
        .{ "  for (int g = 0; g < TG / 32; ++g) { a +=", "  #pragma clang loop unroll_count(8)\n  for (int g = 0; g < TG / 32; ++g) { a +=" },
    }) |p| t = patched(t, p[0], p[1]);
    break :blk t;
};
/// `FFN_PRE_LONE_SOURCE` that waits itself for `y`, the ranks' sum (inside.zig), once each router lane has asked for its first weights.
pub const FFN_PRE_WAIT_SOURCE = blk: {
    var t: [:0]const u8 = FFN_PRE_LONE_SOURCE;
    for ([_][2][]const u8{
        .{ "float v[HC][ND];", kernelSource("plugins/deepseek_v41/kernels/dec_ffn_pre_wait.metal") ++ "\nfloat v[HC][ND];" },
        .{ "float(y[size_t(l) * D + d])", "float(mlxserve_wait_get(y, uint(d)))" },
    }) |p| t = patched(t, p[0], p[1]);
    break :blk t;
};
/// `FFN_PRE_LONE_SOURCE` for several rows, a line of the grid each (narrow.zig).
pub const FFN_PRE_ROWS_SOURCE = blk: {
    var t: [:0]const u8 = FFN_PRE_LONE_SOURCE;
    for ([_][2][]const u8{
        .{ "constexpr int l = 0;", "const int l = threadgroup_position_in_grid.y;" },
        .{ "logits + e0, v0", "logits + size_t(l) * E + e0, v0" },
        .{ "logits + e, metal::memory_order_relaxed)", "logits + size_t(l) * E + e, metal::memory_order_relaxed)" },
        .{ "    idx[e] = pick;\n    wts[e] = ", "    idx[l * TOPK + e] = pick;\n    wts[l * TOPK + e] = " },
    }) |p| t = patched(t, p[0], p[1]);
    break :blk t;
};
pub const FFN_PRE_INS = HC_STAGE_X_INS ++ [_][*:0]const u8{ "gw", "bias", "scal", "counter" };
pub const FFN_PRE_OUTS = [_][*:0]const u8{ "h_out", "z", "x1", "logits", "idx", "wts" };
/// Words of a launch's arrival counter: one a row, zeroed for every launch (so a launch never counts on another's
/// words), and at least 8, under which MLX would hand the array to the kernel as a constant.
pub const ffn_pre_counter_words = 8;
pub const HC_STAGE_X_OUTS = [_][*:0]const u8{ "h_out", "z", "x1" };

/// The hc split (pre = sigmoid + eps, post = 2 sigmoid, Sinkhorn comb; one simdgroup), then the stream collapsed with
/// `cpre` (f32, rounded to T like `hcCollapse`) and rms-normed like MLX's
/// `rms_norm`. One threadgroup a row.
pub const HC_NORM_SOURCE = kernelSource("plugins/deepseek_v41/kernels/hc_norm.metal");

/// R affine rows of one bank against `x` (K wide), across one simdgroup:
/// a lane's x chunk is prescaled by 2^-(BITS i) so a packed value is masked,
/// never shifted, and each group adds scale * sum(x q) + bias * sum(x).
/// MX: mxfp8 rows (BITS 8, GS 32: e4m3 bytes, an e8m0 exponent a group, `bi` unread).
pub const MOE_HEADER = gather_qmv.GQMV_AFFINE_HEADER ++ mxfp8_qmv.HEADER ++ kernelSource("plugins/deepseek_v41/kernels/moe_header.metal");

/// One token's routed gate+up (the fused bank: expert e's up rows sit N rows
/// after its gate rows) and, as slot TOPK, the shared expert's; RPS rows a
/// simdgroup. Each accumulator rounds to T where `gather_qmm` writes it, then
/// `clampedSwiglu` times the slot's routing weight (1 for the shared) in f32.
pub const MOE_GU_SOURCE = kernelSource("plugins/deepseek_v41/kernels/moe_gu.metal");

/// One token's routed down projections summed in f32 in slot order, plus the
/// shared expert's, then the hc expand (`hcExpand`) into the
/// new stream; RPS rows a simdgroup. Every rounding where the composed path
/// takes it.
pub const MOE_DN_SOURCE = kernelSource("plugins/deepseek_v41/kernels/moe_dn.metal");

/// A prefill MoE call's SwiGLU, one element a thread: row `r` of the fused
/// gate+up gather `y` (`[n, 2N]`, gate then up) times its routing weight, the
/// f32 math of `clampedSwiglu` in its order, rounded once to T.
pub const MOE_ACT_SOURCE = kernelSource("plugins/deepseek_v41/kernels/moe_act.metal");

/// A prefill MoE call's combine, one element a thread: the row's K sorted down
/// rows (`inv` names them) summed in f32 plus the shared expert, rounded once to T.
pub const MOE_COMBINE_SOURCE = kernelSource("plugins/deepseek_v41/kernels/moe_combine.metal");

pub const MOE_ACT_INS = [_][*:0]const u8{ "y", "wts", "lim" };
pub const MOE_COMBINE_INS = [_][*:0]const u8{ "dn", "inv", "sh" };

/// One output element a thread: rows of ROW elements, the last RD of each
/// D-wide vector roped (MLX `fast::rope`'s traditional pairs and math), then
/// QK's activation round trip over blocks inside one simdgroup (0 none, else
/// `Qat`), rounded to T, written as OT.
pub const ROPE_TAIL_SOURCE = kernelSource("plugins/deepseek_v41/kernels/rope_tail.metal");

/// e4m3 encode/decode exactly as MLX's `fp8_e4m3` (which takes it from
/// PyTorch's `Float8_e4m3fn`): saturating, round to nearest even.
pub const FP8_HEADER = kernelSource("plugins/deepseek_v41/kernels/fp8_header.metal");

/// `kvRow` after its projection, one threadgroup (D threads) a row: MLX's
/// rms_norm, the tail rope, then the fp8 / 32 / ue8m0 round trip.
pub const KV_ROW_SOURCE = kernelSource("plugins/deepseek_v41/kernels/kv_row.metal");

/// `text` with its one `old` replaced by `new`. A compile error where `old` is not there exactly once, so an edit to
/// the kernel a variant is cut from cannot pass unseen.
pub fn patched(comptime text: [:0]const u8, comptime old: []const u8, comptime new: []const u8) [:0]const u8 {
    comptime {
        @setEvalBranchQuota(40 * text.len + 10_000);
        if (std.mem.count(u8, text, old) != 1) @compileError("kernel text to replace is not there exactly once: " ++ old);
        const at = std.mem.indexOf(u8, text, old).?;
        const n = text.len - old.len + new.len;
        var buf: [n:0]u8 = undefined;
        @memcpy(buf[0..at], text[0..at]);
        @memcpy(buf[at..][0..new.len], new);
        @memcpy(buf[at + new.len .. n], text[at + old.len ..]);
        buf[n] = 0;
        const final = buf;
        return &final;
    }
}

/// `patched` of the stretch of `text` from its only `from` up to the next `to`.
pub fn replaced(comptime text: [:0]const u8, comptime from: []const u8, comptime to: []const u8, comptime new: []const u8) [:0]const u8 {
    comptime {
        @setEvalBranchQuota(40 * text.len + 10_000);
        if (std.mem.count(u8, text, from) != 1) @compileError("kernel text is not there exactly once: " ++ from);
        const at = std.mem.indexOf(u8, text, from).?;
        const end = std.mem.indexOfPos(u8, text, at, to) orelse @compileError("kernel text is not there: " ++ to);
        return patched(text, text[at..end], new);
    }
}

pub fn buildKernel(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, src: [*:0]const u8, header: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, src, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

pub const IDX_INS = [_][*:0]const u8{ "q", "keys", "w", "meta", "wsc" };
pub const IDX_GATHER_INS = IDX_INS ++ [_][*:0]const u8{"blocks"};
/// `after` is not read: the scores of the launch before, which make this launch wait for that one (`Shared.idx_chain`).
pub const IDX_I8_INS = IDX_INS ++ [_][*:0]const u8{ "q8", "qe", "k8", "ke", "after" };

const IDX_UNIT_HEADER = dkern.attn.HEADER ++ std.fmt.comptimePrint("\n#define IDX_UNIT_WEIGHT_EXP {d}\n", .{idx8.unit_weight_exp});
const IDX_PAIR_HEADER = IDX_UNIT_HEADER ++ "#define IDX_KEYS_DIRECT 1\n";

pub const ATTN_INS = [_][*:0]const u8{ "q", "ring", "comp", "topk", "sink", "meta", "scal" };
pub const ATTN_SOFTMAX_INS = [_][*:0]const u8{ "lw", "lc", "topk", "sink", "meta", "scal" };
pub const ATTN_DEC_INS = ATTN_INS ++ [_][*:0]const u8{"periods"};
pub const ATTN_MERGE_INS = [_][*:0]const u8{ "pacc", "pm", "pl", "sink", "meta", "periods" };

/// The collectives the host lends a tensor load (`LoadCtx.distOps`), set by the plugin at load on every rank.
const ClusterHooksState = struct {
    /// Every rank's partial `x` summed, lazily (caller frees).
    tp_sum: ?*const fn (x: A) anyerror!A = null,
    /// Every rank's `x` stacked on axis 0 in rank order, lazily (caller frees); the shapes match.
    tp_gather: ?*const fn (x: A) anyerror!A = null,

    pub fn allSum(self: *const ClusterHooksState, part: A) !A {
        const sum = self.tp_sum orelse return error.DsvTpNotJoined;
        return sum(part);
    }
};

const cluster_hooks = @import("../cell.zig").Cell(ClusterHooksState, .{});
pub inline fn clusterHooks() *ClusterHooksState {
    return cluster_hooks.get();
}

/// The pack's tensors as the engine's loader reads a V4.1 pack: the text prefix stripped, a tensor two shards carry
/// from the shard the index names, the Engram projections kept beside its tables. The vision tower is
/// read for each picture (media.zig), not here, and the DSpark stages only with `drafts`; tensors a rank's pack holds
/// cut keep their part (`tensor_parts`).
pub fn loadPack(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, drafts: bool) !Weights {
    var w = try weights_load.loadWeightsOpt(io, gpa, dir, .{ .dsv41 = true, .shard_experts = true, .skip = if (drafts) null else &unserved });
    errdefer w.deinit();
    const path = try std.fmt.allocPrintSentinel(gpa, "{s}/engram/engram-residents.safetensors", .{dir}, 0);
    defer gpa.free(path);
    std.Io.Dir.accessAbsolute(io, path, .{}) catch return w;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    try weights_load.loadSafetensorsFile(gpa, &w, path, s, .{});
    return w;
}

fn unserved(key: []const u8) bool {
    const k = if (std.mem.startsWith(u8, key, weights_load.dsv41_text_prefix)) key[weights_load.dsv41_text_prefix.len..] else key;
    return std.mem.startsWith(u8, k, "mtp.");
}

/// Only the exact-state tests load a plugin with f32 activations.
pub var load_act: mlx.mlx_dtype = .bfloat16;

pub const InitOpts = struct {
    /// The activation dtype; tests run f32 against the f32 reference.
    act: mlx.mlx_dtype = .bfloat16,
    /// The weights hold this rank's slice of every expert and attention head (`Shard.axis`). Every rank runs the whole
    /// forward, sums its attention and MoE outputs with the other's (`ClusterHooksState.tp_sum`), projects its rows of
    /// the logits and gathers them (`head_part`).
    tp: Shard,
    /// The pack's directory, where the Engram tables are read.
    pack_dir: []const u8,
    /// Load the DSpark stages where the pack has them; both ranks alike.
    drafts: bool = false,
};

/// `whole` at the widths one of `ranks` holds: its share of every expert, attention head and output group. What the bill
/// prices and what a load runs both come from here.
pub fn rankConfig(whole: *const Config, ranks: u32) Config {
    var c = whole.*;
    c.moe_intermediate_size /= ranks;
    c.num_attention_heads /= ranks;
    c.dsv4_o_groups /= ranks;
    return c;
}

pub fn init(gpa: std.mem.Allocator, whole: *const Config, w: *Weights, s: S, opts: InitOpts) !*Dsv41Model {
    const cfg = &rankConfig(whole, opts.tp.size);
    // The load finds the threadgroups the GPU grants by letting MLX refuse bigger ones. MLX's default handler exits on a
    // refusal, and only the server has replaced it already.
    mlx.installErrorHandler();
    const m = try gpa.create(Dsv41Model);
    errdefer gpa.destroy(m);
    const n_layers = cfg.num_hidden_layers;
    m.* = .{
        .gpa = gpa,
        .s = s,
        .cfg = cfg.*,
        .act = opts.act,
        .tp = opts.tp,
        .embed = undefined,
        .head_part = undefined,
        .norm = undefined,
        .layers = try gpa.alloc(Layer, n_layers),
        .n_layers = n_layers,
        .vocab = cfg.vocab_size,
        .rope_plain = undefined,
        .rope_yarn = undefined,
        .attn_dec_kernel = try buildKernel("dsv41tp_attn_decode", &ATTN_DEC_INS, &.{"out"}, ATTN_DEC_SOURCE, UNROPE_HEADER),
        .attn_split_kernel = try buildKernel("dsv41tp_attn_split", &ATTN_INS, &.{ "pacc", "pm", "pl" }, ATTN_SPLIT_SOURCE, ""),
        .attn_merge_kernel = try buildKernel("dsv41tp_attn_merge", &ATTN_MERGE_INS, &.{"out"}, ATTN_MERGE_SOURCE, UNROPE_HEADER),
        .attn_softmax_kernel = try buildKernel("dsv41tp_attn_softmax", &ATTN_SOFTMAX_INS, &.{ "pw", "pc" }, ATTN_SOFTMAX_SOURCE, ""),
        .attn_gather = try GatherAttn.init(),
        .idx_score_kernel = try buildKernel("dsv41tp_index_scores", &IDX_INS, &.{"scores"}, IDX_SCORE_SOURCE, ""),
        .idx_tile_kernel = try buildKernel("dsv41tp_index_tile", &IDX_INS, &.{"scores"}, IDX_TILE_SOURCE, ""),
        .idx_nax_kernel = try buildKernel("dsv41tp_index_nax", &IDX_INS, &.{"scores"}, IDX_NAX_SOURCE, dkern.attn.HEADER),
        .idx_nax_wide_kernel = try buildKernel("dsv41tp_index_nax_wide", &IDX_INS, &.{"scores"}, IDX_NAX_WIDE_SOURCE, dkern.attn.HEADER),
        .idx_nax_wide_gather_kernel = try buildKernel("dsv41tp_index_nax_wide_gather", &IDX_GATHER_INS, &.{"scores"}, IDX_NAX_WIDE_GATHER_SOURCE, dkern.attn.HEADER),
        .idx_nax_wide_i8_kernel = try buildKernel("dsv41tp_index_nax_wide_i8_unit", &IDX_I8_INS, &.{"scores"}, IDX_NAX_WIDE_I8_SOURCE, IDX_UNIT_HEADER),
        .idx_direct_kernel = try buildKernel("dsv41tp_index_nax_wide_i8_pairs", &IDX_I8_INS, &.{"scores"}, IDX_NAX_WIDE_I8_SOURCE, IDX_PAIR_HEADER),
        .idx_i8_code_kernel = try buildKernel("dsv41tp_index_i8_code", &.{"x"}, &.{ "codes", "exps" }, IDX_I8_CODE_SOURCE, ""),
        .idx_i8_code_q_kernel = try buildKernel("dsv41tp_index_i8_code_q", &.{"x"}, &.{ "codes", "exps", "xb" }, IDX_I8_CODE_Q_SOURCE, ""),
        .gate_kernel = try buildKernel("dsv41tp_gate", &.{ "x", "w" }, &.{"logits"}, GATE_SOURCE, ""),
        .topk_kernel = try buildKernel("dsv41tp_topk", &.{"x"}, &.{"out"}, TOPK_SOURCE, TOPK_HEADER),
        .dense_f32x_kernel = try buildKernel("dsv41tp_dense_f32x", &.{ "x", "w" }, &.{"out"}, DENSE_F32X_SOURCE, ""),
        .route_kernel = try buildKernel("dsv41tp_route", &.{ "logits", "bias", "scal" }, &.{ "idx", "wts" }, ROUTE_SOURCE, ""),
        .hc_mix_kernel = try buildKernel("dsv41tp_hc_mix", &.{ "x", "fn", "scale", "base", "eps" }, &.{"z"}, HC_MIX_SOURCE, ""),
        .hc_norm_kernel = try buildKernel("dsv41tp_hc_norm", &.{ "z", "x", "cpre", "w", "eps" }, &.{ "pre", "post", "comb", "h_out" }, HC_NORM_SOURCE, ""),
        .hc_stage_kernel = try buildKernel("dsv41tp_hc_stage", &HC_STAGE_INS, &HC_STAGE_OUTS, HC_STAGE_SOURCE, ""),
        .hc_stage_x_kernel = try buildKernel("dsv41tp_hc_stage_x", &HC_STAGE_X_INS, &HC_STAGE_X_OUTS, HC_STAGE_X_SOURCE, ""),
        .hc_split_kernel = try buildKernel("dsv41tp_hc_split", &.{ "z", "eps" }, &.{ "pre", "post", "comb" }, HC_SPLIT_SOURCE, ""),
        .rope_kernel = try buildKernel("dsv41tp_rope_tail", &.{ "x", "periods", "off", "scal" }, &.{"out"}, ROPE_TAIL_SOURCE, FP8_HEADER),
        .rope_tail_only_kernel = try buildKernel("dsv41tp_rope_tail_only", &.{ "x", "periods", "off", "scal" }, &.{"out"}, qtail.rope_tail_only_source, ""),
        .kv_row_kernel = try buildKernel("dsv41tp_kv_row", &.{ "x", "w", "periods", "off", "eps" }, &.{"out"}, KV_ROW_SOURCE, FP8_HEADER),
        .engram_kernel = try buildKernel("dsv41tp_engram", &ENGRAM_INS, &.{"out"}, ENGRAM_SOURCE, ENGRAM_HEADER),
        .engram_abl_kernel = try buildKernel("dsv41tp_engram_abl", &ENGRAM_ABL_INS, &.{"out"}, ENGRAM_ABL_SOURCE, ENGRAM_HEADER),
        .moe_gu_kernel = try buildKernel("dsv41tp_moe_gu", &MOE_GU_INS, &.{"out"}, MOE_GU_SOURCE, MOE_HEADER),
        .moe_dn_kernel = try buildKernel("dsv41tp_moe_dn", &MOE_DN_INS, &.{"out"}, MOE_DN_SOURCE, MOE_HEADER),
        .moe_act_kernel = try buildKernel("dsv41tp_moe_act", &MOE_ACT_INS, &.{"out"}, MOE_ACT_SOURCE, ""),
        .moe_combine_kernel = try buildKernel("dsv41tp_moe_combine", &MOE_COMBINE_INS, &.{"out"}, MOE_COMBINE_SOURCE, ""),
        .dec = try Dec.init(cfg),
    };
    // Metal compiles a kernel at its first launch, so every launch that can refuse the load comes after this.
    errdefer m.freeAll();
    try dkern.topk.probe(gpa, &m.dec.topk, mlx.gpuStream());

    m.embed = try getLin(w, cfg.hidden_size, "embed", .{});
    m.head_part = try headPart(m, w, try getLin(w, cfg.hidden_size, "head", .{}), opts.tp, opts.drafts);
    m.norm = try ownCast(m, try getW(w, "norm.weight", .{}), m.act);
    m.rope_plain = try buildRope(m, cfg.rope_theta, 0, 1, 0, 0);
    m.rope_yarn = try buildRope(m, cfg.dsv4_compress_rope_theta, if (cfg.rope_yarn) cfg.yarn_orig_max_pos else 0, cfg.yarn_factor, cfg.yarn_beta_fast, cfg.yarn_beta_slow);
    for (0..n_layers) |li| m.layers[li] = try loadLayer(m, w, "layers", li);
    if (cfg.dsv41_vision) {
        var own: usize = 0;
        for (m.layers) |*ly| own += @intFromBool(ly.gate_bias_vl.ctx != null);
        log.info("[dsv41] pictures on: {d} of {d} layers route their rows by an image bias\n", .{ own, n_layers });
    }
    m.ced_split = cedSplit(cfg);
    if (opts.drafts) m.dspark = try dspark.load(m, w);
    try probeHcThreads(gpa, m);
    try hcFuseInit(gpa, m);
    // MLX takes the f32 projections to the matrix unit only with TF32 on; its other split is not this one.
    m.comp_mem16 = device.tf32Matmul();
    m.comp_ultra = gpuUltra();
    try probeTopkThreads(gpa, m);
    {
        const n = ci(m.tp_units.len);
        const all: Split = .{ .pre = try ownConst(m, &.{ n, 1, ci(cfg.hidden_size) }, .bfloat16, 0), .post = try ownConst(m, &.{ n, 1 }, .float32, 1), .comb = try ownConst(m, &.{ n, 1, 1 }, .float32, 0) };
        for (&m.tp_units, 1..) |*u, R| u.* = .{ .pre = try ownLead(m, all.pre, R), .post = try ownLead(m, all.post, R), .comb = try ownLead(m, all.comb, R) };
    }
    try compileRegions(m);
    try initEngram(m, w, opts.pack_dir, opts.tp);
    {
        const k: usize = cfg.num_experts_per_tok;
        var ks: [64]u32 = undefined;
        for (ks[0..k], 0..) |*v, i| v.* = @intCast(i);
        m.lhs_dn = try m.own(mlx.mlx_array_new_data(&ks, &[_]c_int{ 1, ci(k) }, 2, .uint32));
        @memset(ks[0..k], 0);
        m.lhs_gu = try m.own(mlx.mlx_array_new_data(&ks, &[_]c_int{ 1, ci(k) }, 2, .uint32));
    }
    try evalWeights(m);
    try halveEngrams(m);
    try keepDense(m);
    keepEngramScales(m);
    // The gemv twin's launches for the indexer's linears and each Engram layer's plain wkv compiled now, not in a
    // request's first step.
    try warmTwin(m);
    try warmHead(m);
    try warmLone(m);
    try warmRows(m);
    keepRoundCopies(m);
    m.batch = try batch.Kernels.init(gpa, m);
    try batch.warmSmall(m);
    holdFirstTable(m);
    log.info("deepseek_v41: {d} layers, engram {d} layers, tensor rank {d} of {d}\n", .{ n_layers, m.engrams.len, opts.tp.rank, opts.tp.size });
    return m;
}

/// The gemv twin's launches for every index layer's plain linears, each launch shape compiled once.
fn warmTwin(m: *Dsv41Model) !void {
    for (m.layers[0..m.n_layers]) |*ly| if (ly.idx) |*iw| {
        if (iw.weights_proj.s.ctx == null) try gtwin.warm(m.s, iw.weights_proj.w);
        if (iw.wk) |*wk| if (wk.s.ctx == null) try gtwin.warm(m.s, wk.w);
    };
    for (m.engrams) |*e| if (e.wkv.s.ctx == null) try gtwin.warm(m.s, e.wkv.w);
}

/// Compiles the head's launches over zeros, one count of rows a text. Where one cannot be made MLX's product serves them all.
fn warmHead(m: *Dsv41Model) !void {
    const own = if (m.head_part.own) |*o| o else return;
    if (own.kern == null) return;
    const start = crt.monotonicMs();
    for (dkern.head16.widths) |rows| {
        var sc = Scope.init(m.gpa, m.s);
        defer sc.deinit();
        const y = try own.scores(&sc, try sc.zeros(&.{ ci(rows), @intCast(dim(own.w, 1)) }, .bfloat16));
        evalAll(&.{y}) catch {
            own.kern = null;
            log.warn("[dsv41_tp] vocabulary head: its launch for {d} rows cannot be made here, MLX's product serves every token\n", .{rows});
            return;
        };
    }
    log.info("[dsv41_tp] vocabulary head: its launches made in {d} ms\n", .{crt.monotonicMs() - start});
}

/// Which of a lone row's own texts the load made, for every count of splits a step can have (`warmLone`). A step runs no other of them, so none is
/// compiled in a reply.
pub const Made = struct {
    /// `Dec.wo_a_first`.
    first: bool = false,
    /// `Dec.attn_live`.
    live: bool = false,
    /// What picks a greedy row's token (`warmPick`), true until a load finds that it cannot be made: `head4`'s launches of ranks that share their
    /// floors, `ends.best` and `ends.token`.
    pair: bool = true,
    best: bool = true,
    token: bool = true,
};

/// Compiles a lone row's texts for each count of splits, each by itself over zeros. One that cannot be made leaves the text that it replaces in its
/// place, and one line of the log says so. Nothing where the pack's shapes have no such launch.
pub fn warmLone(m: *Dsv41Model) !void {
    m.dec.made = .{};
    if (!mlx.streamIsGpu(m.s)) return;
    try warmPick(m, dkern.head4.canShare());
    const start = crt.monotonicMs();
    const li = for (m.layers[0..m.n_layers], 0..) |*ly, i| {
        if (ly.ratio > 0) break i;
    } else 0;
    const first = try warmWoA(m, li, m.dec.wo_a_first) orelse return;
    m.dec.made.first = first;
    if (!first) {
        log.warn("[dsv41] one row's wo_a: the text that asks for the splits first cannot be made here, the one before it stays\n", .{});
        _ = try warmWoA(m, li, m.dec.wo_a_tiles);
    }
    // Behind the last split with a key every count is one, the full list's and the window's alone are the text that wider steps take.
    const live = try warmAttn(m, li, m.dec.attn_live, true, 1, dkern.attn.MAX_SPLITS);
    m.dec.made.live = live orelse false;
    if (live == false) log.warn("[dsv41] one row's attention: the text that leaves out the splits without a key cannot be made here, all of them run\n", .{});
    for ([_]bool{ true, false }) |list| _ = try warmAttn(m, li, m.dec.attn_fresh, list, 0, 1);
    log.info("[dsv41] one row's attention: its texts made in {d} ms, splits asked for first: {s}, those without a key left out: {s}\n", .{ crt.monotonicMs() - start, onOff(m.dec.made.first), onOff(m.dec.made.live) });
}

/// Compiles the launches of narrow.zig and the experts' over zeros, for each count of rows that narrow.zig serves. One that cannot be made fails the
/// load.
pub fn warmRows(m: *Dsv41Model) !void {
    if (!mlx.streamIsGpu(m.s)) return;
    const start = crt.monotonicMs();
    var texts: usize = 0;
    for (narrow.least..narrow.most + 1) |rows| {
        errdefer log.warn("[rows] the launches of {d} rows cannot be made here\n", .{rows});
        // A layer without an indexer and one of each ratio: their query launches are texts of their own.
        var seen: [3]bool = @splat(false);
        for (m.layers[0..m.n_layers]) |*ly| {
            const kind: usize = if (ly.idx == null) 0 else if (ly.ratio == 1) 1 else 2;
            if (seen[kind]) continue;
            texts += try makeRows(m, ly, rows, std.mem.indexOfScalar(bool, &seen, true) == null);
            seen[kind] = true;
        }
    }
    log.info("[rows] {d} launches of 2 to {d} rows made in {d} ms\n", .{ texts, narrow.most, crt.monotonicMs() - start });
}

/// `rows` rows' launches on `ly`, its projections alone unless `all`: how many.
fn makeRows(m: *Dsv41Model, ly: *const Layer, rows: usize, all: bool) !usize {
    var sc = Scope.init(m.gpa, m.s);
    defer sc.deinit();
    const D = ci(m.cfg.hidden_size);
    const R = ci(rows);
    var n: usize = 0;
    const users = narrow.users(rows, rows);
    if (users) if (try dkern.in_proj.run(&sc, &m.dec.in_proj, m, ly, try sc.zeros(&.{ R, 4, D }, m.act), try sc.zeros(&.{ R, 4 }, .float32), true)) |a| {
        try evalAll(&.{ a.qa, a.kv, a.z });
        n += 1;
    };
    if (narrow.query(rows) or users) if (try dkern.wq_b.run(&sc, m, m.dec.wq_b, ly, try sc.zeros(&.{ R, 1280 }, m.act), try sc.zeros(&.{ R, 512 }, m.act), try sc.zeros(&.{ R, 24 }, .float32), try dkern.wq_b.rowsAt(&sc, 0, rows))) |w| {
        try evalAll(&.{ w.q, w.kv_row, w.sa.comb });
        n += 1;
    };
    if (!all) return n;
    if (m.cfg.dsv4_hc_mult == 4 and (narrow.router(rows, 1) or users)) {
        const one = Split{ .pre = try sc.zeros(&.{ R, 4 }, .float32), .post = try sc.zeros(&.{ R, 4 }, .float32), .comb = try sc.zeros(&.{ R, 4, 4 }, .float32) };
        var out: [7]A = undefined;
        if (try ffnPreOne(&sc, m, ly, try sc.zeros(&.{ R, 4, D }, m.act), try sc.zeros(&.{ R, D }, m.act), &one, &out)) {
            try evalAll(&out);
            n += 1;
        }
    }
    if (narrow.output(rows, 1) or users) if (try dkern.wo_b_rows.apply(&sc, m.dec.wo_b_rows, &ly.wo_b, try sc.zeros(&.{ R, 4 * mlx.getShape(ly.wo_b.w)[1] }, .bfloat16))) |y| {
        try evalAll(&.{y});
        n += 1;
    };
    const picks = try sc.zeros(&.{ R, ci(ly.top_k) }, .uint32);
    if (try moeFused(&sc, m, ly, try sc.zeros(&.{ R, D }, m.act), picks, try sc.zeros(&.{ R, ci(ly.top_k) }, .float32))) |y| {
        try evalAll(&.{y});
        n += 1;
    }
    return n;
}

/// Compiles what picks a lone greedy row's token, over zeros and without the link: the short head's launches in the form of ranks that share their
/// floors or in the other, or `ends.best` where there is no second copy, and `ends.token`. One that cannot be made leaves the next slower way, in the same
/// words, and a line in the log. The load calls this before the ranks tell each other what they can, and again where the other one can do less.
pub fn warmPick(m: *Dsv41Model, shares: bool) !void {
    const start = crt.monotonicMs();
    const made = &m.dec.made;
    const part = &m.head_part;
    if (part.upper != null) {
        const pair = shares and part.size == 2 and made.pair;
        if (pair and !try shortMade(m, true)) {
            made.pair = false;
            log.warn("[dsv41] one row's token: the texts by which the ranks share their floors cannot be made here, neither rank shares\n", .{});
        }
        if (!(pair and made.pair) and !try shortMade(m, false)) {
            dropUpper(m);
            log.warn("[dsv41] one row's token: the short head's texts cannot be made here, every token comes from the whole head\n", .{});
        }
    }
    if (part.upper == null and made.best and !try bestMade(m)) {
        made.best = false;
        log.warn("[dsv41] one row's token: the text of a rank's best cannot be made here, MLX's launches find it\n", .{});
    }
    if (part.size > 1 and made.token and !try tokenMade(m)) {
        made.token = false;
        log.warn("[dsv41] one row's token: the text that takes the better rank's cannot be made here, MLX's launches do\n", .{});
    }
    log.info("[dsv41] one row's token: its texts made in {d} ms, from the {s} head\n", .{ crt.monotonicMs() - start, if (part.upper == null) "whole" else "short" });
}

/// The mask of a pick's text: the server's has a word for every column, and one without blocked tokens hands none. Each is a text of its own.
fn blankMask(sc: *Scope, m: *const Dsv41Model, masked: bool) !A {
    return if (masked) sc.zeros(&.{ci(m.head_part.rows * m.head_part.size)}, .bool_) else none;
}

fn shortMade(m: *Dsv41Model, shares: bool) !bool {
    const twice = struct {
        /// A pair whose ranks say the same.
        fn twice(bar: A) !A {
            const v = mlx.mlx_vector_array_new_data(&[2]A{ bar, bar }, 2);
            defer _ = mlx.mlx_vector_array_free(v);
            var both = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(both);
            try mlx.check(mlx.mlx_concatenate_axis(&both, v, 0, mlx.gpuStream()));
            return both;
        }
    }.twice;
    const part = &m.head_part;
    const upper = part.upper.?;
    for ([_]bool{ true, false }) |masked| {
        var sc = Scope.init(m.gpa, m.s);
        defer sc.deinit();
        sc.lone = true;
        const x = try sc.zeros(&.{ 1, mlx.getShape(upper.w)[1] * 8 }, .bfloat16);
        const got = try dkern.head4.pick(&sc, shortKernels(m, part), part, upper, x, try blankMask(&sc, m, masked), if (shares) &twice else null) orelse return true;
        evalAll(&.{ got.best, got.full }) catch return false;
    }
    return true;
}

fn bestMade(m: *Dsv41Model) !bool {
    for ([_]bool{ true, false }) |masked| {
        var sc = Scope.init(m.gpa, m.s);
        defer sc.deinit();
        const logits = try sc.zeros(&.{ 1, ci(m.head_part.rows) }, if (m.head_part.own != null) .float32 else .bfloat16);
        const y = try dkern.ends.best(&sc, m.dec.ends.best, &m.head_part, logits, try blankMask(&sc, m, masked)) orelse return true;
        evalAll(&.{y}) catch return false;
    }
    return true;
}

fn tokenMade(m: *Dsv41Model) !bool {
    var sc = Scope.init(m.gpa, m.s);
    defer sc.deinit();
    const y = try dkern.ends.token(&sc, m.dec.ends.token, &m.head_part, try sc.zeros(&.{ ci(m.head_part.size), 2 }, .float32)) orelse return true;
    evalAll(&.{y}) catch return false;
    return true;
}

fn onOff(x: bool) []const u8 {
    return if (x) "on" else "off";
}

/// Whether the attention's `kern` can be made for the counts of splits from `lo` to under `hi` (0: as it cuts itself); null where it does not serve such
/// a list, or every list has a key in all its splits.
fn warmAttn(m: *Dsv41Model, li: usize, kern: mlx.mlx_fast_metal_kernel, list: bool, lo: usize, hi: usize) !?bool {
    if (list and (m.layers[li].ratio == 0 or dkern.attn.liveSplits(m.cfg.sliding_window, m.cfg.dsv4_index_topk, 0, 0) == dkern.attn.MAX_SPLITS)) return null;
    for (lo..hi) |splits| {
        var sc = Scope.init(m.gpa, m.s);
        defer sc.deinit();
        const p = try dkern.attn.blank(&sc, kern, m, mlx.mlx_array_size(m.layers[li].sink), list, if (splits == 0) null else splits) orelse return null;
        evalAll(&.{ p.acc, p.m, p.l }) catch return false;
    }
    return true;
}

/// Whether `kern` can be made for every count of splits; null where it does not serve the layer.
fn warmWoA(m: *Dsv41Model, li: usize, kern: dkern.wo_a.Kernel) !?bool {
    for (1..dkern.attn.MAX_SPLITS + 1) |splits| {
        var sc = Scope.init(m.gpa, m.s);
        defer sc.deinit();
        sc.lone = true;
        const y = try dkern.wo_a.blank(&sc, m, &m.layers[li], kern, ropeFor(m, li).inv, splits) orelse return null;
        evalAll(&.{y}) catch return false;
    }
    return true;
}

/// Every array the model reads, evaluated one layer at a time. A compiled region captures its layer's weights,
/// and a lazy load in its trace would read the weight from disk into a fresh buffer on every call.
fn evalWeights(m: *Dsv41Model) !void {
    var xs: std.ArrayList(A) = .empty;
    defer xs.deinit(m.gpa);
    for ([_][]Layer{ m.layers, if (m.dspark) |d| d.stages else &.{} }) |layers| for (layers) |*ly| {
        xs.clearRetainingCapacity();
        try collectArrays(m.gpa, &xs, ly.*);
        try evalAll(xs.items);
        try wireLoaded(m);
    };
    xs.clearRetainingCapacity();
    try collectArrays(m.gpa, &xs, .{ m.embed, m.head_part, m.norm });
    for (m.engrams) |e| try collectArrays(m.gpa, &xs, .{ e.wkv, e.qk });
    if (m.dspark) |d| try collectArrays(m.gpa, &xs, d.heads);
    try evalAll(xs.items);
}

/// Each Engram layer's `half`, where its projection can be cut (`engram_parts.mine`). A view of `wkv`: no memory of its own.
fn halveEngrams(m: *Dsv41Model) !void {
    for (m.engrams) |*e| {
        var sc = Scope.init(m.gpa, m.s);
        defer sc.deinit();
        var h = try engram_parts.mine(&sc, &e.wkv, m.tp.rank, m.tp.size) orelse continue;
        try evalAll(&.{ h.w, h.s });
        h.w = try m.own(sc.out(h.w));
        h.s = try m.own(sc.out(h.s));
        e.half = h;
    }
}

/// A tensor pair's encoder layers' linears a wide prompt layer runs dense (`Lin.dense`) held dequantized from the load
/// on, so a chunk does not dequantize them again; of the layers behind them only the query projections, for the wide rounds
/// (`roundRows`), where this Mac runs their kernel. `denseKeepBytes` bills them all.
fn keepDense(m: *Dsv41Model) !void {
    const enc = @min(m.ced_split orelse return, m.n_layers);
    // `Lin.denseAt` never takes f32 activations.
    if (m.act == .float32) return;
    var bytes: u64 = 0;
    const last = if (dkern.int8_head.available()) m.n_layers else enc;
    for (m.layers[0..last], 0..) |*ly, li| {
        const lins = [_]?*Lin{ if (ly.q_kv) |*l| l else null, &ly.wq_b, &ly.wo_a, &ly.wo_b, if (ly.shared_gu) |*l| l else null, &ly.shared[2] };
        for (lins[0..if (li < enc) lins.len else 2]) |slot| {
            const l = slot orelse continue;
            // A layer another Mac holds has no weights; a dense weight has nothing to dequantize.
            if (l.s.ctx == null) continue;
            var d = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_dequantize(&d, l.w, l.s, l.b, mlx.mlx_optional_int.some(@intCast(l.qp.group_size)), mlx.mlx_optional_int.some(@intCast(l.qp.bits)), l.qp.mode.cstr(), none, .{ .value = m.act, .has_value = true }, m.s));
            l.kept = try m.own(d);
            try mlx.check(mlx.mlx_array_eval(d));
            bytes += arrayBytes(d);
        }
        try wireLoaded(m);
    }
    log.info("deepseek_v41: {d} encoder layers' dense weights kept, and the query projections of {d} more, {d} MiB\n", .{ enc, last - enc, bytes >> 20 });
}

/// Make optional copies last so none can crowd out a required weight or the plain step's head.
fn keepRoundCopies(m: *Dsv41Model) void {
    @import("bill.zig").fitLocal(&m.cfg, m.dspark != null);
    inline for (.{ round_forms.Form.nib, round_forms.Form.heads_blocks, round_forms.Form.query_blocks, round_forms.Form.output_blocks }) |form| {
        if (round_forms.on(form)) keepCopy(m, form) catch |err| {
            round_forms.use(round_forms.current() & ~round_forms.bit(form));
            log.warn("[dsv41_tp] {t} left out on this Mac because its copy failed ({t})\n", .{ form, err });
        };
    }
}

/// Frees what the model owns from `start` on.
fn dropFrom(m: *Dsv41Model, start: usize) void {
    for (m.owned.items[start..]) |x| _ = mlx.mlx_array_free(x);
    m.owned.shrinkRetainingCapacity(start);
}

fn keepCopy(m: *Dsv41Model, comptime form: round_forms.Form) !void {
    const banks = [_][]Layer{ m.layers, if (form == .nib and m.dspark != null) m.dspark.?.stages else &.{} };
    const start = m.owned.items.len;
    // A concurrent allocation can take the room since the bill. Release just this copy, including partial layers.
    errdefer {
        for (banks) |layers| for (layers) |*ly| {
            if (form == .nib) ly.experts.nib = null else if (blocksIn(ly, form)) |l| l.blocks = none;
        };
        dropFrom(m, start);
    }
    if (form == .nib) {
        if (!device.naxAvailable()) return;
        for (banks) |layers| for (layers) |*ly| {
            const e = &ly.experts;
            const gu = e.gu orelse continue;
            if (gu.qp.mode != .mxfp4 or e.down.qp.mode != .mxfp4 or gu.qp.group_size != 32 or e.down.qp.group_size != 32) continue;
            e.nib = try dkern.moe_nax.packScales(m, gu.s, e.down.s);
            if (e.nib != null) try wireLoaded(m);
        };
        return;
    }
    if (!dkern.int8_head.available()) return;
    var bytes: u64 = 0;
    for (m.layers) |*ly| {
        const l = blocksIn(ly, form) orelse continue;
        if (form == .output_blocks) {
            if (!dkern.wo_a.inBlocks(l)) continue;
        } else if (l.kept.ctx == null or dim(l.kept, 0) % 32 != 0 or dim(l.kept, 1) % 32 != 0) continue;
        var sc = Scope.init(m.gpa, m.s);
        defer sc.deinit();
        const b = if (form == .output_blocks) try dkern.wo_a.codeBlocks(&sc, l.w) else try dkern.wide_proj.blocksOf(&sc, l.kept);
        try mlx.check(mlx.mlx_array_eval(b));
        l.blocks = try m.own(sc.out(b));
        bytes += arrayBytes(l.blocks);
        try wireLoaded(m);
    }
    if (form == .output_blocks) log.info("[dsv41_tp] output codes also in blocks, {d} MiB\n", .{bytes >> 20});
    if (form == .query_blocks) log.info("[dsv41_tp] eight_parts: the query and window projections also in blocks, {d} MiB\n", .{bytes >> 20});
}

/// The weight of a layer that `form` reads in blocks.
fn blocksIn(ly: *Layer, form: round_forms.Form) ?*Lin {
    if (form == .output_blocks) return &ly.wo_a;
    if (form == .heads_blocks) return &ly.wq_b;
    return if (ly.q_kv) |*l| l else null;
}

/// What `keepDense` holds of a pack at `c`'s widths, every weight of it quantized: 16 bits a weight of the encoder
/// layers' `q_kv`, `wq_b`, `wo_a`, `wo_b` and shared expert, and of the other layers' `q_kv` and `wq_b`. A tensor rank
/// holds its slice of all but `q_kv`.
pub fn denseKeepBytes(c: *const Config) struct { base: u64 = 0, heads_blocks: u64 = 0, query_blocks: u64 = 0 } {
    const enc: u64 = cedSplit(c) orelse return .{};
    const d: u64 = c.hidden_size;
    const heads: u64 = @as(u64, c.num_attention_heads) * c.head_dim;
    const q_kv = (@as(u64, c.dsv4_q_lora_rank) + c.head_dim) * d;
    const wq_b = heads * c.dsv4_q_lora_rank;
    const wo = heads * c.dsv4_o_lora_rank + d * c.dsv4_o_groups * c.dsv4_o_lora_rank;
    const shared_expert = 3 * @as(u64, c.moe_intermediate_size) * d;
    return .{
        .base = (c.num_hidden_layers * (q_kv + wq_b) + enc * (wo + shared_expert)) * 2,
        .heads_blocks = c.num_hidden_layers * wq_b * 2,
        .query_blocks = c.num_hidden_layers * q_kv * 2,
    };
}

/// Wires what has loaded so far: the residency policy takes the new buffers into the set (the scheduler applies
/// it only after init), and a GPU command buffer makes the set resident. Until then the weights are ordinary
/// pages, and a pack near the RAM size had them compressed until the kernel killed the process.
fn wireLoaded(m: *const Dsv41Model) !void {
    _ = mlx.applyWiredPolicy();
    const one = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(one);
    var o = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_add(&o, one, one, m.s));
    try mlx.check(mlx.mlx_array_eval(o));
}

/// The arrays inside `v` (structs, optionals, arrays and slices of them).
pub fn collectArrays(gpa: std.mem.Allocator, xs: *std.ArrayList(A), v: anytype) !void {
    const T = @TypeOf(v);
    if (T == A) {
        if (v.ctx != null) try xs.append(gpa, v);
        return;
    }
    switch (@typeInfo(T)) {
        .@"struct" => |s| inline for (s.field_names) |name| try collectArrays(gpa, xs, @field(v, name)),
        .optional => if (v) |x| try collectArrays(gpa, xs, x),
        .array => for (v) |x| try collectArrays(gpa, xs, x),
        .pointer => |p| if (p.size == .slice) for (v) |x| try collectArrays(gpa, xs, x),
        else => {},
    }
}

/// The prompt pass's working set over `floor`: a chunk runs one layer at a time over spans; the whole
/// chunk's stream (in and out), and the picks layers hand down
/// stay live across layers, and one span at a time adds its gathered
/// compressed rows, attention scores and an indexer score block, one MoE call its transients.
/// State is the compressed caches per token plus the windows per layer.
pub fn prefillBytes(config: anytype, kv_per_token: u64, seq: u64, chunk: u64, floor: u64) u64 {
    const c: u64 = @min(widestChunk(chunk), @max(seq, 1));
    const span: u64 = @min(SPAN, c);
    const d: u64 = config.hidden_size;
    const hd: u64 = config.head_dim;
    const topk: u64 = config.dsv4_index_topk;
    const window: u64 = config.sliding_window;
    const cand_block: u64 = @max(config.dsv41_candidate_block_size, 1);
    const state = seq * kv_per_token + config.num_hidden_layers * (window + 16) * hd * 2;
    const held = c * (2 * config.dsv4_hc_mult * d * 2 + topk * 4 + seq / cand_block + config.dsv4_n_dspark_target_layers * d * 2);
    // The chunk's query heads and attention heads (grouped for `attnOut`) live for the layer; a span adds its scores
    // (f32) and probabilities (f16). Where the matrix-unit gather does not serve (`gatherBilled`) a span also gathers
    // its selected rows and the heads are roped and grouped in copies.
    const gathers = gatherBilled(config);
    const proj = c * config.num_attention_heads * hd * 2 * @as(u64, if (gathers) 2 else 4);
    const attn = proj + span * config.num_attention_heads * (window + topk) * 6 +
        if (gathers) 0 else span * topk * hd * 4 * 2 + span * config.num_attention_heads * ((window + topk) * 2 + hd * 4 * 2);
    const idx_bytes = span * seq * 4 * 3;
    // A pair's gate/up rows, its activation and its down row, in the activation dtype (bf16), for the widest call.
    const moe_bytes = moeCallRows(c) * config.num_experts_per_tok * (3 * config.moe_intermediate_size + d) * 2;
    // The grouped partials and their joined scatter input coexist.
    const moe_join = if (c > MOE_ROWS) c * d * 2 * 2 else 0;
    return (state + held + attn + idx_bytes + moe_bytes + moe_join + floor) * 5 / 4;
}
/// The widest chunk of a prompt run `chunk` rows a chunk: past 16384 rows, which only wide halves run, its last chunk
/// may hold a wide tail too (`wide_tail.Mode.first`).
fn widestChunk(chunk: u64) u64 {
    if (chunk <= 2 * MOE_ROWS) return chunk;
    // Past 16384 rows only a tensor pair's wide halves run, whose default is the pair's.
    return chunk + wide_tail.Mode.first.bound(0, chunk, 2 * seq_split.wide_half_rows);
}
/// The rows of a `c`-row prompt chunk's widest MoE call: 8192 and a ridden tail (`tailRides`), or for a chunk past
/// 16384 rows, which only wide halves run, its longer half at most.
fn moeCallRows(c: u64) u64 {
    return if (c > 2 * MOE_ROWS) @min(c, seq_split.wide_half_rows) else @min(c, MOE_ROWS + seq_split.ride_rows - 1);
}
/// Whether `config`'s wide prompt spans take the matrix-unit gather (`attnGather`) once their picks reach the top-k:
/// the matrix units and the gather's head geometry (a tensor rank's heads included).
pub fn gatherBilled(config: anytype) bool {
    return gatherServes(config.sliding_window, config.num_attention_heads, config.head_dim, config.dsv4_index_topk);
}

/// What a load holds of the pack: its safetensors bytes less the Engram tables it preads and the tensors it
/// drops (the vision tower, the DSpark stages without `drafts`, a tensor's copy in a shard the index does not name for it), plus the dense
/// weights and Engram scales it keeps.
pub fn residentDiskBytes(gpa: std.mem.Allocator, dir: []const u8, cfg: *const Config, shards: u64, drafts: bool) !u64 {
    var total = shards -| try droppedBytes(gpa, dir, drafts);
    var scales: u64 = 0;
    for (cfg.dsv41_engram_layers[0..cfg.dsv41_n_engram_layers], 0..) |l, k| {
        const bytes = try engram.Table.bill(gpa, dir, l, cfg.dsv41_engram_rows[k], cfg.dsv41_engram_head_dim);
        total -|= bytes.shard;
        scales +|= bytes.scales;
    }
    // Its rows' LRU fills on every load.
    if (cfg.dsv41_n_engram_layers > 0) total +|= edec.lru_bytes;
    // Check room for the local copy. The bill is for the whole group, before the host takes a rank's share.
    if (ramFits((scales + 1) / 2)) total +|= scales;
    const upper = upperBytes(cfg.vocab_size, cfg.hidden_size);
    if (ramFits((upper + 1) / 2)) total +|= upper;
    total +|= headCopies(cfg.vocab_size, cfg.hidden_size, drafts, dkern.int8_head.available(), dkern.head16.read() == 1);
    // The whole model's copies: the host bills a tensor rank its share of the whole.
    total +|= denseKeepBytes(cfg).base;
    return total;
}

/// What a load holds of the head beside the pack's dense weights and `upperBytes`: a scale and a bias for 64 weights, and the 8-bit codes or the int8 ones
/// with a column's scale, or both (`headPart`). A pack that stores the head quantized has none of them.
fn headCopies(rows: u64, width: u64, drafts: bool, int8: bool, rounded: bool) u64 {
    const codes = rounded or (drafts and !int8);
    return rows *| (width / 16 + (if (codes) width else 0) + if (int8 and (rounded or drafts)) width + 4 else 0);
}

test "dsv41_tp head: the rounded copies beside the pack's weights, GB a pair" {
    const t = std.testing;
    // With a drafter: before, by its setting, and now.
    try t.expectEqual(129280 * (320 + 5120 + 5124), headCopies(129280, 5120, true, true, true));
    try t.expectEqual(129280 * (320 + 5124), headCopies(129280, 5120, true, true, false));
    try t.expectEqual(129280 * (320 + 5120), headCopies(129280, 5120, true, false, false));
    try t.expectEqual(129280 * 320, headCopies(129280, 5120, false, true, false));
}

test "dsv41_tp lone row, head: a load is billed for the head's second copy where it makes one" {
    var c: Config = .{ .hidden_size = 5120, .vocab_size = 64 };
    const gpa = std.testing.allocator;
    const copies = struct {
        fn of(cfg: *const Config) u64 {
            return headCopies(cfg.vocab_size, cfg.hidden_size, true, dkern.int8_head.available(), dkern.head16.read() == 1);
        }
    }.of;
    const without = try residentDiskBytes(gpa, ".", &c, 1 << 40, true) - copies(&c);
    c.vocab_size = 129280;
    const copy = upperBytes(c.vocab_size, c.hidden_size);
    try std.testing.expectEqual(if (mlx.metalKernelsAvailable() and !mlx.virtualGpu() and device.naxAvailable()) @as(u64, 2 * 64640 * 2564) else 0, copy);
    try std.testing.expectEqual(without + copies(&c) + if (ramFits((copy + 1) / 2)) copy else 0, try residentDiskBytes(gpa, ".", &c, 1 << 40, true));
}

/// Whether a load makes a copy of `bytes` beside its weights, the Engram tables' scales or the head's upper halves: where that leaves an eighth of
/// RAM available (`engram.scaleCopyFits`). The bill asks here too.
fn ramFits(bytes: u64) bool {
    if (bytes == 0) return false;
    const total = std.process.totalSystemMemory() catch return false;
    const used = system.getNonFileMemBytes();
    return used != 0 and engram.scaleCopyFits(bytes, total -| used, total);
}

fn keepEngramScales(m: *Dsv41Model) void {
    var bytes: u64 = 0;
    for (m.engrams) |*e| bytes +|= e.table.scaleBytes();
    if (!ramFits(bytes)) return;
    const start = crt.monotonicMs();
    var held: usize = 0;
    for (m.engrams) |*e| {
        e.table.keepScales() catch |err| {
            log.warn("[dsv41-engram] layer {d} reads scales from disk ({s})\n", .{ e.layer, @errorName(err) });
            continue;
        };
        held += e.table.scales.len;
    }
    log.info("[dsv41-engram] rank={d} resident_scale_bytes={d} load_ms={d}\n", .{ m.tp.rank, held, crt.monotonicMs() - start });
}

/// A prompt waits for the first Engram table's rows right behind layer 0, for a later table's only layers after that. The
/// first table's codes are read into the page cache where an eighth of RAM stays available beside them: that takes no
/// memory from a request, since the system drops cached pages when one needs the room.
fn holdFirstTable(m: *Dsv41Model) void {
    if (m.engrams.len < 2) return;
    const t = &m.engrams[0].table;
    const lo, const hi = t.range();
    if (engram.scaleCopyFits((hi - lo) * t.w_stride, system.getAvailableMemBytes(), system.getTotalMemBytes())) t.holdCodes();
}

fn droppedBytes(gpa: std.mem.Allocator, dir_path: []const u8, drafts: bool) !u64 {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    const raw = dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(64 << 20)) catch return 0;
    const idx = std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{}) catch return 0;
    const wm = (if (idx == .object) idx.object.get("weight_map") else null) orelse return 0;
    if (wm != .object) return 0;
    var files: std.StringArrayHashMapUnmanaged(void) = .empty;
    for (wm.object.values()) |v| if (v == .string) try files.put(a, v.string, {});
    var total: u64 = 0;
    for (files.keys()) |name| {
        const f = dir.openFile(io, name, .{}) catch continue;
        defer f.close(io);
        var rb: [8192]u8 = undefined;
        var rs = f.reader(io, &rb);
        const len = rs.interface.takeInt(u64, .little) catch continue;
        if (len > 64 << 20) continue;
        const hdr = try a.alloc(u8, @intCast(len));
        rs.interface.readSliceAll(hdr) catch continue;
        const h = std.json.parseFromSliceLeaky(std.json.Value, a, hdr, .{}) catch continue;
        if (h != .object) continue;
        const cut = try engram_table.cutOf(a, h.object.get("__metadata__") orelse .{ .object = .empty });
        var it = h.object.iterator();
        while (it.next()) |e| {
            const key = e.key_ptr.*;
            const bare = if (std.mem.startsWith(u8, key, weights_load.dsv41_text_prefix)) key[weights_load.dsv41_text_prefix.len..] else key;
            const owner = wm.object.get(key);
            const foreign = owner != null and owner.? == .string and !std.mem.eql(u8, owner.?.string, name);
            if (!foreign and !weights_load.dsv41VisionKey(bare) and (drafts or !std.mem.startsWith(u8, bare, "mtp."))) continue;
            const off = (if (e.value_ptr.* == .object) e.value_ptr.object.get("data_offsets") else null) orelse continue;
            if (off != .array or off.array.items.len != 2 or off.array.items[0] != .integer or off.array.items[1] != .integer) continue;
            // The bill is the whole model's: a tensor cut on disk counts at its whole size.
            const ranks: u64 = if (cut.names.contains(key)) cut.part.?.size else 1;
            total += ranks * @as(u64, @intCast(@max(off.array.items[1].integer - off.array.items[0].integer, 0)));
        }
    }
    return total;
}

/// Engram for the pack in `dir`: the token map, the hash, and each layer's
/// table and projections. Without Engram layers in the config this is a no-op.
fn initEngram(m: *Dsv41Model, w: *Weights, dir: []const u8, split: ?Shard) !void {
    const c = &m.cfg;
    if (c.dsv41_n_engram_layers == 0) return;
    m.token_map = try engram.loadTokenMap(m.gpa, dir, c.vocab_size, c.dsv41_engram_compressed_vocab);
    if (c.dsv41_engram_pad_id >= m.token_map.len) return error.EngramTokenMap;
    m.hash = try engram.Hash.init(c, m.token_map[c.dsv41_engram_pad_id]);
    const n = c.dsv41_n_engram_layers;
    m.engrams = try m.gpa.alloc(EngramLayer, n);
    var opened: usize = 0;
    errdefer {
        for (m.engrams[0..opened]) |*e| e.table.close();
        m.gpa.free(m.engrams);
        m.engrams = &.{};
    }
    const cols = m.hash.?.cols();
    for (0..n) |k| {
        const l: usize = c.dsv41_engram_layers[k];
        // The re-split GGUF ships the product folded (`qk`, f32); the others the two vectors.
        var prod = mlx.mlx_array_new();
        if (getOpt(w, "layers.{d}.engram.qk", .{l})) |qk| try mlx.check(mlx.mlx_astype(&prod, qk, .float32, m.s)) else {
            const qw = try getW(w, "layers.{d}.engram.q_weight", .{l});
            const kw = try getW(w, "layers.{d}.engram.k_weight", .{l});
            var q32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q32);
            var k32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k32);
            try mlx.check(mlx.mlx_astype(&q32, qw, .float32, m.s));
            try mlx.check(mlx.mlx_astype(&k32, kw, .float32, m.s));
            try mlx.check(mlx.mlx_multiply(&prod, q32, k32, m.s));
        }
        _ = try m.own(prod);
        try mlx.check(mlx.mlx_array_eval(prod));
        m.engrams[k] = .{
            .layer = l,
            .wkv = try getLin(w, cols * c.dsv41_engram_head_dim, "layers.{d}.engram.wkv", .{l}),
            .qk = prod,
            .table = try engram.Table.openFor(m.gpa, dir, l, c.dsv41_engram_rows[k], c.dsv41_engram_head_dim, split),
        };
        m.engrams[k].table.openCodes();
        if (k == 0) m.engrams[k].table.mapFirstCodes();
        opened += 1;
    }
    var buf: [256]u8 = undefined;
    var line: std.Io.Writer = .fixed(&buf);
    for (m.engrams) |*e| {
        const lo, const hi = e.table.range();
        line.print(" layer{d}=[{d},{d}) file={s}", .{ e.layer, lo, hi, if (e.table.file_rows == null) "whole" else "cut" }) catch unreachable;
    }
    if (split) |tp| {
        log.info("[dsv41-engram] split=on rank={d}/{d}{s}\n", .{ tp.rank, tp.size, line.buffered() });
    } else log.info("[dsv41-engram] split=off{s}\n", .{line.buffered()});
}

// ── per-request state ────────────────────────────────────────────────────

/// Append-only rows on the GPU, growing by a quarter; a rollback is offset-only. The states of one chat hold them together
/// (`prefix.zig`).
pub const Rows = if (shares_rows) @import("mlx_serve").shared_rows.Rows else @import("own_rows.zig").Rows;
pub const shares_rows = @hasDecl(@import("mlx_serve"), "shared_rows");

/// The window's rows by absolute position in a ring of window + slack rows.
pub const Ring = struct {
    buf: A,
    cap: usize,
    width: usize,

    fn init(cap: usize, width: usize, dt: mlx.mlx_dtype, s: S) !Ring {
        var z = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(z);
        try mlx.check(mlx.mlx_zeros(&z, &[_]c_int{ ci(cap), ci(width) }, 2, dt, s));
        return .{ .buf = z, .cap = cap, .width = width };
    }

    fn deinit(self: *Ring) void {
        _ = mlx.mlx_array_free(self.buf);
    }

    /// Rows for positions [p0, p0 + n); only the last `cap` can survive.
    pub fn write(self: *Ring, x: A, p0: usize, s: S) !void {
        const n = dim(x, 0);
        const keep_n = @min(n, self.cap);
        const first = p0 + n - keep_n;
        var done: usize = 0;
        while (done < keep_n) {
            const slot = (first + done) % self.cap;
            const run = @min(keep_n - done, self.cap - slot);
            var part = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(part);
            try mlx.check(mlx.mlx_slice(&part, x, &[_]c_int{ ci(n - keep_n + done), 0 }, 2, &[_]c_int{ ci(n - keep_n + done + run), ci(self.width) }, 2, &[_]c_int{ 1, 1 }, 2, s));
            var cast = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cast);
            try mlx.check(mlx.mlx_astype(&cast, part, mlx.mlx_array_dtype(self.buf), s));
            var up = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice_update(&up, self.buf, cast, &[_]c_int{ ci(slot), 0 }, 2, &[_]c_int{ ci(slot + run), ci(self.width) }, 2, &[_]c_int{ 1, 1 }, 2, s));
            _ = mlx.mlx_array_free(self.buf);
            self.buf = up;
            done += run;
        }
    }

    /// Rows for positions [lo, hi) in order; `hi - lo <= cap`.
    pub fn read(self: *const Ring, sc: *Scope, lo: usize, hi: usize) !A {
        std.debug.assert(hi - lo <= self.cap);
        var idx: [512]i32 = undefined;
        for (lo..hi, 0..) |p, k| idx[k] = @intCast(p % self.cap);
        return sc.take(self.buf, try sc.ints(idx[0 .. hi - lo], &.{ci(hi - lo)}), 0);
    }

    /// The `n` rows before the position `end`, an int32 scalar the host need not know; at least `n` of them are written.
    pub fn readBefore(self: *const Ring, sc: *Scope, end: A, n: usize) !A {
        std.debug.assert(n <= self.cap);
        var back: [512]i32 = undefined;
        for (back[0..n], 0..) |*b, k| b.* = @as(i32, @intCast(k)) - @as(i32, @intCast(n));
        const at = try sc.add(try sc.ints(back[0..n], &.{ci(n)}), end);
        return sc.take(self.buf, try sc.op2(mlx.mlx_remainder, at, try sc.i(ci(self.cap))), 0);
    }
};

pub const LState = struct {
    win: Ring,
    comp: ?Rows = null,
    idx_k: ?Rows = null,
    /// Ratio > 1 compressors: the open group's kv and gate rows, f32.
    pend_kv: A = none,
    pend_gate: A = none,
    /// An index layer's int8 scoring from one prompt chunk to the next (`idxPlan`).
    idx8: IdxShare = .{},

    fn deinit(self: *LState) void {
        self.win.deinit();
        self.dropRows();
        if (self.pend_kv.ctx != null) _ = mlx.mlx_array_free(self.pend_kv);
        if (self.pend_gate.ctx != null) _ = mlx.mlx_array_free(self.pend_gate);
        self.idx8.deinit();
    }

    pub fn dropRows(self: *LState) void {
        for ([_]*?Rows{ &self.comp, &self.idx_k }) |x| if (x.*) |*r| r.deinit();
    }
};

/// What the int8 index scorer met in a layer's prompt chunks. A chunk keeps the exponents of its keys and of one
/// launch in eight's query rows; the next chunk counts the coded rows and tiles in them on the host and picks its
/// scorer (`idx8.worth`). The launches that read them evaluate them, so the tally adds no step to a launch, and the
/// choice moves no word: both scorers give the same scores.
pub const IdxShare = struct {
    /// The kept launches' query exponents `[L, 32]` int8.
    qe: [32]A = @splat(none),
    n_qe: usize = 0,
    /// The layer's key exponents and the keys they cover.
    ke: A = none,
    keys: usize = 0,
    /// Where the chunk that kept them ended: only the chunk that starts there reads them.
    end: usize = 0,
    /// The chunk being scored (its first position) and whether its launches take the int8 scorer.
    chunk: ?usize = null,
    use8: bool = false,

    fn deinit(self: *IdxShare) void {
        for (&self.qe) |*e| holdOwned(e, none);
        holdOwned(&self.ke, none);
        self.n_qe = 0;
    }

    /// `[rows, rows coded, tiles, tiles coded]` of what was kept.
    fn counts(self: *const IdxShare) ![4]u64 {
        var c: [4]u64 = .{ 0, 0, self.keys / 32, try codedGroups(self.ke, self.keys / 32) };
        for (self.qe[0..self.n_qe]) |e| {
            const rows = mlx.mlx_array_size(e) / 32;
            c[0] += rows;
            c[1] += try codedGroups(e, rows);
        }
        return c;
    }
};

/// A verify whose verdict is out (`batch.verify`, until `settle`): what a rewind to fewer rows needs.
pub const Verify = struct {
    /// The state's end before the verify, and its rows.
    n0: usize,
    rows: usize,
    /// Each layer's open pooling group before each row: kv and gate at `[(layer * rows + row) * 2]`.
    pend: []A,
    /// The rows' main rows (`dspark.commitMain`), `[rows, targets * dim]`.
    main: A = none,

    fn deinit(v: *Verify, gpa: std.mem.Allocator) void {
        for (v.pend) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        gpa.free(v.pend);
        hold(&v.main, none);
    }

    /// Row `k` is about to enter layer `li`'s state `ls`.
    pub fn mark(v: *Verify, li: usize, k: usize, ls: *const LState) void {
        const at = (li * v.rows + k) * 2;
        hold(&v.pend[at], ls.pend_kv);
        hold(&v.pend[at + 1], ls.pend_gate);
    }

    /// A ratio-two pool leaves the last projection untouched at every odd prefix.
    /// The initial prefix is marked before the launch. Closed groups have no pending rows.
    pub fn markPooled(v: *Verify, sc: *Scope, li: usize, proj: A) !void {
        std.debug.assert(dim(proj, 0) == v.rows);
        const width = @divExact(dim(proj, 1), 2);
        for (1..v.rows) |k| {
            if ((v.n0 + k) % 2 == 0) continue;
            const at = (li * v.rows + k) * 2;
            const prev = try sc.slice(proj, 0, k - 1, k);
            hold(&v.pend[at], try sc.slice(prev, 1, 0, width));
            hold(&v.pend[at + 1], try sc.slice(prev, 1, width, width * 2));
        }
    }
};

/// A plain step's main rows `[requests, targets * dim]` and the request's row in them.
const Late = struct { main: A, row: usize };

pub const State = struct {
    /// Borrowed for the prompt forward only, on the inference thread.
    pass_marks: ?*pass_trace.Head = null,
    gpa: std.mem.Allocator,
    n: usize = 0,
    layers: []LState,
    /// The request's compressed token ids (Engram look-back).
    hist: std.ArrayList(u32) = .empty,
    /// True after a `Want.encode` chunk: encoder layers `[0..ced_split)` and compressed caches are up to date at `n`,
    /// while decoder layers `[ced_split..n_layers)` window rings are stale until a `cedTail` pass runs.
    decoder_stale: bool = false,
    /// The request's prompt and its next chunk's Engram rows read ahead (`armPrompt`).
    armed: ?Armed = null,
    /// DSpark: each stage's window rows of the committed positions but the `late` ones; empty where the load does not draft.
    ds: []Ring = &.{},
    /// The main rows of the last plain steps, at most a window of them and the one of `n - 1` last: `dspark.catchUp` writes
    /// them into `ds` before anything else reads or writes there.
    late: std.ArrayList(Late) = .empty,
    /// How often this request kept drafts of each confidence.
    calib: rounds.Calibration = .{ .head = true },
    copies: rounds.CopyStats = .{},
    /// Greedy confidence predicts different keep rates for sampled proposals.
    draw_calib: rounds.Calibration = .{ .head = true },
    /// A snapshot can serve other requests. Never clone the live request's seed.
    draw_seed: ?u64 = null,
    /// What `start` did for this request.
    tally: @import("start.zig").Tally = .{},
    /// What the head's short way did for this request (`dspark.shortHead`).
    scored: dkern.head4.Scored = .{},
    verify: ?Verify = null,
    prefix: @import("prefix.zig").Capture = .{},
    cut: ?last_rows.Cut = null,
    /// The ablation every row of this state was computed under; null: none.
    ablation: ?ablation.Arm = null,
    /// The pictures among the `n` rows.
    pictures: images.Chain = .{},

    pub fn deinit(self: *State) void {
        if (self.ablation) |a| a.deinit();
        self.prefix.deinit();
        self.scored.deinit(self.gpa);
        self.dropCut();
        self.disarm();
        if (self.verify) |*v| v.deinit(self.gpa);
        self.dropLate();
        self.late.deinit(self.gpa);
        for (self.ds) |*r| r.deinit();
        self.gpa.free(self.ds);
        for (self.layers) |*l| l.deinit();
        self.gpa.free(self.layers);
        self.hist.deinit(self.gpa);
    }

    /// Whether what the state's rows were when it was taken is still in them.
    pub fn whole(self: *const State) bool {
        for (self.layers) |*l| for ([_]?Rows{ l.comp, l.idx_k }) |x| if (x) |r| if (!r.whole()) return false;
        return true;
    }

    /// A step broke off in these rows: no state that holds them may be restored.
    pub fn spoil(self: *const State) void {
        for (self.layers) |*l| for ([_]?Rows{ l.comp, l.idx_k }) |x| if (x) |r| r.spoil();
    }

    /// The next chunk's rows behind `at` ride: the state at `at` can be cut out behind it.
    pub fn cutAt(self: *State, m: *const Dsv41Model, at: usize) !void {
        self.dropCut();
        self.cut = try .init(self.gpa, m.cfg.dsv4_compress_ratios[0..m.n_layers], at);
    }

    pub fn dropCut(self: *State) void {
        if (self.cut) |*c| c.deinit(self.gpa);
        self.cut = null;
    }

    fn disarm(self: *State) void {
        if (self.armed) |*a| a.deinit(self.gpa);
        self.armed = null;
    }

    /// Row `row` of a plain step's `main` for the drafter's windows. Rows a full `window` back no draft reads.
    pub fn keepLate(self: *State, main: A, row: usize, window: usize) !void {
        try self.late.ensureTotalCapacity(self.gpa, window);
        if (self.late.items.len == window) _ = mlx.mlx_array_free(self.late.orderedRemove(0).main);
        const l = self.late.addOneAssumeCapacity();
        l.* = .{ .main = none, .row = row };
        hold(&l.main, main);
    }

    pub fn dropLate(self: *State) void {
        for (self.late.items) |l| _ = mlx.mlx_array_free(l.main);
        self.late.clearRetainingCapacity();
    }

    /// The window slots past the new end lie in the ring's slack. Restore the rest of the trunk
    /// and return the verify so the caller can commit just its kept rows to the stage windows.
    fn rewind(self: *State, m: *Dsv41Model, keep: usize) Verify {
        const v = self.verify.?;
        self.verify = null;
        std.debug.assert(keep <= v.rows);
        const end = v.n0 + keep;
        if (keep < v.rows) for (self.layers, 0..) |*ls, li| {
            if (ls.comp) |*r| r.used = end / m.ratio(li);
            if (ls.idx_k) |*r| r.used = end / m.ratio(li);
            const at = (li * v.rows + keep) * 2;
            hold(&ls.pend_kv, v.pend[at]);
            hold(&ls.pend_gate, v.pend[at + 1]);
        };
        self.n = end;
        self.hist.shrinkRetainingCapacity(@min(self.hist.items.len, end));
        return v;
    }

    pub fn discard(self: *State, m: *Dsv41Model) void {
        var v = self.rewind(m, 0);
        v.deinit(self.gpa);
    }

    pub fn settle(self: *State, m: *Dsv41Model, keep: usize) !void {
        var v = self.rewind(m, keep);
        defer v.deinit(self.gpa);
        if (keep == 0 or v.main.ctx == null) return;
        var sc = Scope.init(self.gpa, m.s);
        defer sc.deinit();
        // The verify buffer is already sliced by slot, so every retained
        // prefix is consecutive even when the trunk served a whole group.
        const prefix = if (keep == v.rows) v.main else try sc.slice(v.main, 0, 0, keep);
        if (keep == 1) {
            try dspark.commitMain(&sc, m, self, prefix, v.n0);
        } else {
            try dspark.commitPrefix(&sc, m, self, prefix, v.n0);
        }
        try self.evalDrafter();
    }

    /// Hands the drafter's windows to the GPU.
    pub fn evalDrafter(self: *const State) !void {
        var xs: [dspark.max_stages]A = undefined;
        for (self.ds, xs[0..self.ds.len]) |r, *x| x.* = r.buf;
        if (self.ds.len > 0) try asyncEvalAll(xs[0..self.ds.len]);
    }
};

/// Whether rows that several states hold count in each of them, or in one alone (`Rows.billed`).
pub const Bill = enum { whole, once };

pub fn arrayBytes(a: A) u64 {
    if (a.ctx == null) return 0;
    return @as(u64, mlx.mlx_array_size(a)) * @as(u64, mlx.mlx_array_itemsize(a));
}

/// The decode state's resident bytes: every layer's window ring, compressed and indexer rows (their
/// capacity, as allocated) and open pooling group, and the drafter's windows. It lives outside the KVCache.
pub fn stateBytes(st: *const State, bill: Bill) u64 {
    var bytes: u64 = st.hist.capacity * @sizeOf(u32) + st.layers.len * @sizeOf(LState) + st.ds.len * @sizeOf(Ring);
    bytes += st.prefix.bytes(bill);
    if (st.armed) |a| bytes += a.prompt.len * @sizeOf(u32);
    for (st.layers) |*l| {
        bytes += arrayBytes(l.idx8.ke);
        for (l.idx8.qe[0..l.idx8.n_qe]) |q| bytes += arrayBytes(q);
        bytes += arrayBytes(l.win.buf) + arrayBytes(l.pend_kv) + arrayBytes(l.pend_gate);
        for ([_]?Rows{ l.comp, l.idx_k }) |x| if (x) |r| {
            bytes += if (bill == .once) r.billed() else r.bytes();
        };
    }
    for (st.ds) |r| bytes += arrayBytes(r.buf);
    bytes += st.late.capacity * @sizeOf(Late);
    // Its own rows: the step's other requests count theirs.
    for (st.late.items) |l| bytes += arrayBytes(l.main) / dim(l.main, 0);
    return bytes;
}

pub fn initState(m: *const Dsv41Model, gpa: std.mem.Allocator) !State {
    const layers = try gpa.alloc(LState, m.n_layers);
    var made: usize = 0;
    errdefer {
        for (layers[0..made]) |*l| l.deinit();
        gpa.free(layers);
    }
    const hd = m.cfg.head_dim;
    const cap = m.cfg.sliding_window + RING_SLACK;
    for (layers, 0..) |*l, li| {
        l.* = .{ .win = try Ring.init(cap, hd, m.act, m.s) };
        made += 1;
        if (m.isKvSource(li)) l.comp = .{ .width = hd, .dtype = m.act };
        if (m.isOwner(li)) l.idx_k = .{ .width = m.cfg.dsv4_index_head_dim, .dtype = m.act };
    }
    const ds = try gpa.alloc(Ring, if (m.dspark) |d| d.stages.len else 0);
    errdefer gpa.free(ds);
    for (ds, 0..) |*r, k| r.* = Ring.init(cap, hd, m.act, m.s) catch |e| {
        for (ds[0..k]) |*q| q.deinit();
        return e;
    };
    return .{ .gpa = gpa, .layers = layers, .ds = ds };
}

// ── numerics ──────────────────────────────────────────────────────────────

/// The activation quant round trips `ROPE_TAIL_SOURCE` makes (`fp4_act_quant` in the reference): fp4 / 32 / ue8m0 and
/// fp4 / 16 / e4m3. The window rows' fp8 one is `KV_ROW_SOURCE`'s.
pub const Qat = enum(c_int) { fp4_ue8m0 = 1, fp4_e4m3 = 2 };

/// Rope on the last `rd` channels of `x` `[L, D]` or `[L, H, D]`, row k at
/// position `scale * (offset + k)`, adjacent pairs, in f32, then `qk`'s round
/// trip (`ROPE_TAIL_SOURCE`); the result in `out_dt` (null: x's dtype).
/// `offset`: an int32 scalar (an input of a compiled stretch).
pub fn ropeTail(sc: *Scope, m: *const Dsv41Model, x: A, periods: A, offset: A, scale: f32) !A {
    return ropeQat(sc, m, x, periods, offset, scale, null, null);
}

pub fn ropeQat(sc: *Scope, m: *const Dsv41Model, x: A, periods: A, offset: A, scale: f32, qk: ?Qat, out_dt: ?mlx.mlx_dtype) !A {
    return ropeQatOn(sc, m, m.rope_kernel, x, periods, offset, scale, qk, out_dt);
}

/// `ropeQat` on `kern`: `m.rope_kernel` with `offset` the first row's position, or `batch.Kernels.rope` with one a row.
pub fn ropeQatOn(sc: *Scope, m: *const Dsv41Model, kern: mlx.mlx_fast_metal_kernel, x: A, periods: A, offset: A, scale: f32, qk: ?Qat, out_dt: ?mlx.mlx_dtype) !A {
    const n: usize = mlx.mlx_array_size(x);
    const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{scale}, &[_]c_int{1}, 1, .float32));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const sh = mlx.getShape(x);
    const dt = mlx.mlx_array_dtype(x);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, sh.len, out_dt orelse dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(n), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @intCast(@min(n, 256)), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RD", @intCast(m.cfg.dsv4_rope_head_dim)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ROW", ci(n / dim(x, 0))));
    const kind: c_int = if (qk) |q| @backingInt(q) else 0;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "QK", kind));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OT", out_dt orelse dt));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ x, periods, offset, scal }, 4);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

/// The query tail: `ropeTail`'s roped channels of `x` [L, H, D] alone, [L, H, rope dims]: the same words as
/// `ropeTail(x, periods, offset, 1.0)` there.
pub fn ropeTailOnly(sc: *Scope, m: *const Dsv41Model, x: A, periods: A, offset: A) !A {
    const L = dim(x, 0);
    const H = dim(x, 1);
    const rd: usize = @intCast(m.cfg.dsv4_rope_head_dim);
    const n = L * H * rd;
    const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{1.0}, &[_]c_int{1}, 1, .float32));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const dt = mlx.mlx_array_dtype(x);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(H), ci(rd) }, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(n), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @intCast(@min(n, 256)), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RD", ci(rd)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HH", ci(H)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OT", dt));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ x, periods, offset, scal }, 4);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, m.rope_tail_only_kernel, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}
var rope_pairs_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// `ropeTailOnly`'s output by rope pair (kernels/rope_tail_pairs.metal): the same words, an angle a row and pair.
pub fn ropeTailPairs(sc: *Scope, m: *const Dsv41Model, x: A, periods: A, offset: A) !A {
    const L = dim(x, 0);
    const H = dim(x, 1);
    const rd: usize = @intCast(m.cfg.dsv4_rope_head_dim);
    if (rope_pairs_kernel == null) rope_pairs_kernel = try buildKernel("dsv41tp_rope_tail_pairs", &.{ "x", "periods", "off", "scal" }, &.{"out"}, qtail.rope_tail_pairs_source, "");
    const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{1.0}, &[_]c_int{1}, 1, .float32));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const dt = mlx.mlx_array_dtype(x);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(H), ci(rd) }, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(rd / 2), ci(L), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(rd / 2), 8, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RD", ci(rd)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HH", ci(H)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OT", dt));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ x, periods, offset, scal }, 4);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, rope_pairs_kernel.?, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

/// A wide layer's query tails (q_tail.zig): by pair from 256 rows on, the same words.
fn ropeQTail(sc: *Scope, m: *const Dsv41Model, x: A, periods: A, offset: A) !A {
    return if (dim(x, 0) >= 256) ropeTailPairs(sc, m, x, periods, offset) else ropeTailOnly(sc, m, x, periods, offset);
}

pub fn ropeFor(m: *const Dsv41Model, li: usize) *const Rope {
    return if (m.ratio(li) > 0) &m.rope_yarn else &m.rope_plain;
}

pub const Split = struct { pre: A, post: A, comb: A };
pub const Normed = struct { sp: Split, h: A };

/// The mixes of `x` plus the rms-normed collapse of `x` with `cpre` (the
/// previous mix: the staggered hyper-connections). A decode-width block is one
/// stage (`hcStage`), a wide one the mix and norm kernels.
pub fn hcPreNorm(sc: *Scope, m: *const Dsv41Model, x: A, cpre: A, hc: *const Hc, norm_w: A) !Normed {
    if (dim(x, 0) > region_rows) return hcPreNormWide(sc, m, x, cpre, hc, norm_w);
    const r = try hcStage(sc, m, x, null, cpre, hc, norm_w);
    return .{ .sp = r.sp, .h = r.h };
}

/// `hcPreNorm` for blocks of many rows, where throughput rules: the mix and norm kernels.
pub fn hcPreNormWide(sc: *Scope, m: *const Dsv41Model, x: A, cpre: A, hc: *const Hc, norm_w: A) !Normed {
    const eps = try hcEps(sc, m);
    const z = try hcMixWide(sc, m, x, hc, eps);
    return hcNorm(sc, m, z, x, cpre, norm_w, eps);
}

/// Whether a wide launch's mixes run by the stock launch's simdgroups (hc_mix_g.zig).
fn hcMixByG(m: *const Dsv41Model, x: A, hc: *const Hc) bool {
    return hc_mix_g.serves(m.hc_tg, dim(x, 0), dim(x, 1), dim(x, 2), dim(hc.fn_w, 0), mlx.mlx_array_dtype(x));
}

/// `hcPreNormWide`'s mix kernel: `x`'s mix logits `[L, mix]` f32, which `hcNorm` turns into the split.
pub fn hcMixWide(sc: *Scope, m: *const Dsv41Model, x: A, hc: *const Hc, eps: A) !A {
    if (hcMixByG(m, x, hc)) return (try hcMixGWith(sc, m, x, hc, eps, null, false)).z;
    return hcMixTiles(sc, m, x, hc, eps, hc_mix_rows, hcMixCols(dim(hc.fn_w, 0)));
}

/// One grid over the stream rows and the mix outputs. Changing the grid
/// leaves each thread's inputs and both levels of the sum in the same order.
pub fn hcMixTiles(sc: *Scope, m: *const Dsv41Model, x: A, hc: *const Hc, eps: A, rows: usize, cols: usize) !A {
    const L = dim(x, 0);
    const mix = dim(hc.fn_w, 0);
    const tg = m.hc_tg;
    std.debug.assert(mix % cols == 0 and rows * cols <= 32);
    var zv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(zv);
    {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(mix) }, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(mix / cols * tg), ci((L + rows - 1) / rows), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TG", ci(tg)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "R", ci(rows)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "M", ci(cols)));
        const iv = mlx.mlx_vector_array_new_data(&[_]A{ x, hc.fn_w, hc.scale, hc.base, eps }, 5);
        defer _ = mlx.mlx_vector_array_free(iv);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&zv, m.hc_mix_kernel, iv, cfg, sc.s));
    }
    var z = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&z, zv, 0), &z);
}

/// The attention side's norm `hcMixGWith` runs beside the mixes: the stream collapsed with `cpre`, normed by `w`.
const HcGNorm = struct { cpre: A, w: A };
const HcGOut = struct { z: A, h: A, sp: ?Split };

/// `hcMixGWith`'s first launch: the simdgroup sums [L, mix, TG / 32], the square sums [L, TG / 32] and with `norm` the
/// normed rows.
fn hcMixGParts(sc: *Scope, m: *const Dsv41Model, x: A, fn_w: A, eps: A, norm: ?HcGNorm) ![3]A {
    const L = dim(x, 0);
    const mix = dim(fn_w, 0);
    const tg = m.hc_tg;
    const g = tg / 32;
    const threads = hc_mix_g.threads;
    const rt = hc_mix_g.group_rows;
    const D = dim(x, 2);
    const dt = mlx.mlx_array_dtype(x);
    var pv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(pv);
    {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(mix), ci(g) }, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(g) }, 2, .float32));
        if (norm != null) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(D) }, 2, dt));
        // With the norm a run's rows also take a threadgroup each, after the run's g threadgroups.
        const across = if (norm != null) g + rt else g;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(across * threads), ci((L + rt - 1) / rt), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(threads), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TG", ci(tg)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NI", ci(hc_mix_g.ni)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "MS", hc_mix_g.group_mixes));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RT", ci(rt)));
        if (norm) |nm| {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "WG", ci(threads)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", ci(D)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", ci(dim(x, 1))));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
            const iv = mlx.mlx_vector_array_new_data(&[_]A{ x, fn_w, eps, nm.cpre, nm.w }, 5);
            defer _ = mlx.mlx_vector_array_free(iv);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&pv, try hc_mix_g.partKernel(true), iv, cfg, sc.s));
        } else {
            const iv = mlx.mlx_vector_array_new_data(&[_]A{ x, fn_w }, 2);
            defer _ = mlx.mlx_vector_array_free(iv);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&pv, try hc_mix_g.partKernel(false), iv, cfg, sc.s));
        }
    }
    var outs: [3]A = @splat(none);
    for (outs[0..if (norm != null) 3 else 2], 0..) |*o, i| {
        o.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(o, pv, i));
        _ = try sc.keep(o.*);
    }
    return outs;
}

/// `hcMixGWith`'s second launch: the mixes `[L, mix]` from the simdgroup sums; with `split`
/// also hc_split's pre, post and comb of them (`hcSplitWide`'s words), else `.sp` unset.
fn hcMixGSum(sc: *Scope, m: *const Dsv41Model, part: A, pss: A, hc: *const Hc, eps: A, split: bool) !struct { z: A, sp: ?Split } {
    const L = dim(part, 0);
    const mix = dim(part, 1);
    const n = dim(hc.fn_w, 1);
    const nh = m.cfg.dsv4_hc_mult;
    const tg = m.hc_tg;
    var zv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(zv);
    {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(mix) }, 2, .float32));
        if (split) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nh) }, 2, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nh) }, 2, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nh), ci(nh) }, 3, .float32));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, ci(L), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 8, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TG", ci(tg)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", ci(n)));
        if (split) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", ci(nh)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ITERS", @intCast(m.cfg.dsv4_hc_sinkhorn_iters)));
        }
        const iv = mlx.mlx_vector_array_new_data(&[_]A{ part, pss, hc.scale, hc.base, eps }, 5);
        defer _ = mlx.mlx_vector_array_free(iv);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&zv, try hc_mix_g.sumKernel(split), iv, cfg, sc.s));
    }
    var outs: [4]A = .{ none, none, none, none };
    for (outs[0..if (split) 4 else 1], 0..) |*o, i| {
        o.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(o, zv, i));
        _ = try sc.keep(o.*);
    }
    return .{ .z = outs[0], .sp = if (split) .{ .pre = outs[1], .post = outs[2], .comb = outs[3] } else null };
}

/// `split`: the sums' launch also makes hc_split's outputs (`.sp`).
fn hcMixGWith(sc: *Scope, m: *const Dsv41Model, x: A, hc: *const Hc, eps: A, norm: ?HcGNorm, split: bool) !HcGOut {
    const outs = try hcMixGParts(sc, m, x, hc.fn_w, eps, norm);
    const r = try hcMixGSum(sc, m, outs[0], outs[1], hc, eps, split);
    return .{ .z = r.z, .h = outs[2], .sp = r.sp };
}

/// The split of a wide layer's mixes: made in the simdgroup sums' launch where that serves, else after `hcMixWide`.
pub fn hcMixSplitWide(sc: *Scope, m: *const Dsv41Model, x: A, hc: *const Hc, eps: A) !Split {
    // A mix with the attention norm and a prompt's own crossover stay as they are.
    const mid = @import("trunk.zig").mixesBySimdgroup(@intCast(dim(x, 0))) and m.hc_tg == 1024 and dim(x, 1) == 4 and
        dim(x, 2) == 5120 and dim(hc.fn_w, 0) == 24 and mlx.mlx_array_dtype(x) == .bfloat16;
    if (mid or hcMixByG(m, x, hc)) return (try hcMixGWith(sc, m, x, hc, eps, null, true)).sp.?;
    return hcSplitWide(sc, m, try hcMixWide(sc, m, x, hc, eps), eps);
}

/// Metal caps a register-heavy kernel's threadgroup below 1024 on some GPUs (M1/M2): launches every hc kernel once at
/// `m.hc_tg` threads and halves it until they run.
fn probeHcThreads(gpa: std.mem.Allocator, m: *Dsv41Model) !void {
    while (true) {
        probeHcOnce(gpa, m) catch |e| {
            if (e != error.MlxError or m.hc_tg <= 32 or !mlx.takeErrorIf("Thread group size")) return e;
            m.hc_tg /= 2;
            log.info("[dsv41] hc kernels: {d} threads per threadgroup on this GPU\n", .{m.hc_tg});
            continue;
        };
        return;
    }
}

/// `m.topk_tg` threads, halved until the GPU runs them (M1/M2 grant the kernel fewer than 1024).
fn probeTopkThreads(gpa: std.mem.Allocator, m: *Dsv41Model) !void {
    while (true) {
        probeTopkOnce(gpa, m) catch |e| {
            if (e != error.MlxError or m.topk_tg <= 32 or !mlx.takeErrorIf("Thread group size")) return e;
            m.topk_tg /= 2;
            log.info("[dsv41] top-k kernel: {d} threads per threadgroup on this GPU\n", .{m.topk_tg});
            continue;
        };
        return;
    }
}

fn probeTopkOnce(gpa: std.mem.Allocator, m: *const Dsv41Model) !void {
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    try evalAll(&.{try topkRows(&sc, m, try sc.zeros(&.{ 1, 64 }, .float32), 8)});
}

fn probeHcOnce(gpa: std.mem.Allocator, m: *const Dsv41Model) !void {
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const D = ci(m.cfg.hidden_size);
    const nh = ci(m.cfg.dsv4_hc_mult);
    const mix = (2 + nh) * nh;
    const x = try sc.zeros(&.{ 1, nh, D }, m.act);
    const y = try sc.zeros(&.{ 1, D }, m.act);
    const w = try sc.zeros(&.{D}, m.act);
    const cpre = try sc.zeros(&.{ 1, nh }, .float32);
    const hc: Hc = .{ .fn_w = try sc.zeros(&.{ mix, nh * D }, .float32), .scale = try sc.zeros(&.{mix}, .float32), .base = try sc.zeros(&.{mix}, .float32) };
    const sp: Split = .{ .pre = none, .post = try sc.zeros(&.{ 1, nh }, .float32), .comb = try sc.zeros(&.{ 1, nh, nh }, .float32) };
    const wide = try hcPreNormWide(&sc, m, x, cpre, &hc, w);
    const plain = try hcStage(&sc, m, x, null, cpre, &hc, w);
    const expand = try hcStage(&sc, m, x, .{ .y = y, .sp = &sp }, cpre, &hc, w);
    try evalAll(&.{ wide.h, wide.sp.comb, plain.h, plain.sp.comb, expand.h, expand.x1, expand.sp.comb });
}

pub fn hcEps(sc: *Scope, m: *const Dsv41Model) !A {
    return sc.keep(mlx.mlx_array_new_data(&[_]f32{ m.cfg.rms_norm_eps, m.cfg.dsv4_hc_eps }, &[_]c_int{2}, 1, .float32));
}

pub const Staged = struct { x1: A, sp: Split, h: A, z: A = none };
pub const Expand = struct { y: A, sp: *const Split };

/// `hcPreNorm` (with `ex`: `hcExpandPreNorm`, the stream being `hcExpand(x, y, ex.sp)`) as
/// `HC_STAGE_SOURCE` and `HC_SPLIT_SOURCE`.
pub fn hcStage(sc: *Scope, m: *const Dsv41Model, x: A, ex: ?Expand, cpre: A, hc: *const Hc, norm_w: A) !Staged {
    const eps = try hcEps(sc, m);
    const outs = try hcStageLaunch(sc, m, x, ex, cpre, hc, norm_w, eps, false);
    return .{ .x1 = outs.x1, .sp = try hcSplitWide(sc, m, outs.z, eps), .h = outs.h, .z = outs.z };
}

/// Role zero computes the normalized collapse using the wide norm's rounding and reduction tree.
fn hcStageLaunch(sc: *Scope, m: *const Dsv41Model, x: A, ex: ?Expand, cpre: A, hc: *const Hc, norm_w: A, eps: A, norm_only: bool) !struct { h: A, z: A, x1: A } {
    const tg = m.hc_tg;
    const L = dim(x, 0);
    const D = dim(x, 2);
    const nh = m.cfg.dsv4_hc_mult;
    const mix = dim(hc.fn_w, 0);
    const dt = mlx.mlx_array_dtype(x);
    if (mix != (2 + nh) * nh) return error.Dsv41HcStage;
    var outs: [3]A = undefined; // h_out, z, x1
    {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(D) }, 2, dt));
        const z_shape: [2]c_int = if (norm_only) .{ 1, 1 } else .{ ci(L), ci(mix) };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &z_shape, 2, .float32));
        if (ex != null) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, mlx.getShape(x).ptr, 3, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(if (norm_only) tg else (mix + 1) * tg), ci(L), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TG", ci(tg)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", ci(nh)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ND", ci((D + tg - 1) / tg)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
        const iv = if (ex) |e|
            mlx.mlx_vector_array_new_data(&[_]A{ x, try sc.astype(e.y, dt), e.sp.post, e.sp.comb, cpre, norm_w, hc.fn_w, hc.scale, hc.base, eps }, 10)
        else
            mlx.mlx_vector_array_new_data(&[_]A{ x, cpre, norm_w, hc.fn_w, hc.scale, hc.base, eps }, 7);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, if (ex != null) m.hc_stage_x_kernel else m.hc_stage_kernel, iv, cfg, sc.s));
        for (outs[0..if (ex != null) 3 else 2], 0..) |*o, k| {
            o.* = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(o, ov, k));
            _ = try sc.keep(o.*);
        }
    }
    return .{ .h = outs[0], .z = outs[1], .x1 = if (ex != null) outs[2] else x };
}

/// `hcPreNorm` for the stream `hcExpand(x, y, sp)` makes, which it returns beside the rest. At decode
/// width the expand is rebuilt wherever the stage reads it, saving its dispatch from the chain; a wide
/// block pays for that rebuild in every mix, so it expands once.
pub fn hcExpandPreNorm(sc: *Scope, m: *const Dsv41Model, x: A, y: A, sp: *const Split, cpre: A, hc: *const Hc, norm_w: A) !Staged {
    if (dim(x, 0) <= region_rows) return hcStage(sc, m, x, .{ .y = y, .sp = sp }, cpre, hc, norm_w);
    const x1 = try hcExpand(sc, x, y, sp);
    const r = try hcPreNormWide(sc, m, x1, cpre, hc, norm_w);
    return .{ .x1 = x1, .sp = r.sp, .h = r.h };
}

/// Experts a router threadgroup of `ffnPreOne` takes.
const ffn_pre_ge: usize = 8;

/// The `.ffn_pre` region's outputs (the new stream, the FFN's pre, post, comb, its normed
/// input, routes and weights) from one launch of `FFN_PRE_SOURCE` and the split beside it. False (nothing launched)
/// where the shapes are not the kernel's: the region runs. One state's rows take it one at a time (more rows'
/// threadgroups pass the GPU's cores), a batch of states up to `ffn_pre_counter_words`: a threadgroup is one row's.
pub fn ffnPreOne(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A, y: A, sa: *const Split, out: *[7]A) !bool {
    const ge = ffn_pre_ge;
    const L = dim(x, 0);
    const D = dim(x, 2);
    const nh = m.cfg.dsv4_hc_mult;
    const hc = &ly.hc_ffn;
    const mix = dim(hc.fn_w, 0);
    const E = dim(ly.gate_w, 0);
    const K = ly.top_k;
    const tg = m.hc_tg;
    const dt = mlx.mlx_array_dtype(x);
    if (L < 1 or L > ffn_pre_counter_words or mix != (2 + nh) * nh or E > tg or ge * 32 > tg or D % 256 != 0 or D > 8192 or dim(ly.gate_w, 1) != D or K < 1 or K > E) return false;
    const ng = (E + ge - 1) / ge;
    // The lone row's text and, from two rows, its form for several want the release's shape.
    const wide = (sc.lone or L > 1) and D % 1024 == 0 and D % tg == 0 and ge == 8 and E % ge == 0 and dim(ly.gate_bias, 0) == 1 and dt == .bfloat16 and mlx.mlx_array_dtype(ly.gate_w) == .bfloat16;
    const eps = try hcEps(sc, m);
    const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{m.cfg.router_scaling_factor}, &[_]c_int{1}, 1, .float32));
    const counter = try sc.keep(mlx.mlx_array_new_data(&std.mem.zeroes([ffn_pre_counter_words]u32), &[_]c_int{ffn_pre_counter_words}, 1, .uint32));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(D) }, 2, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(mix) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, mlx.getShape(x).ptr, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(E) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(K) }, 2, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(K) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci((mix + 1 + ng) * tg), ci(L), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
    inline for (.{ .{ "TG", tg }, .{ "HC", nh }, .{ "ND", (D + tg - 1) / tg }, .{ "DD", D }, .{ "GE", ge }, .{ "NGT", ng }, .{ "TOPK", K } }) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "NORM", m.cfg.moe_route_norm and K > 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ x, try sc.astype(y, dt), sa.post, sa.comb, sa.pre, ly.ffn_norm, hc.fn_w, hc.scale, hc.base, eps, ly.gate_w, ly.gate_bias, scal, counter }, 14);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, if (!wide) m.dec.ffn_pre else if (L > 1) m.dec.ffn_pre_rows else if (sc.waitsInside()) m.dec.ffn_pre_wait else m.dec.ffn_pre_lone, iv, cfg, sc.s));
    var o: [6]A = undefined; // h_out, z, x1, logits, idx, wts
    for (&o, 0..) |*a, i| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(a, ov, i));
        _ = try sc.keep(a.*);
    }
    const sp = try hcSplitWide(sc, m, o[1], eps);
    out.* = .{ o[2], sp.pre, sp.post, sp.comb, o[0], o[4], o[5] };
    if (!ffn_pre_one_logged) {
        log.info("[ffn-pre-one] engaged rows={d} experts={d} router threadgroups={d}\n", .{ L, E, ng });
        ffn_pre_one_logged = true;
    }
    return true;
}

var ffn_pre_one_logged = false;

/// The `.ffn_pre` region's body, built eagerly, with its top-k on `ROUTE_ONE_BARRIER_SOURCE`. False (nothing launched)
/// past `dkern.max_rows` rows.
fn ffnPreEager(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A, y: A, sa: *const Split, out: *[7]A) !bool {
    const L = dim(x, 0);
    if (L < 1 or L > dkern.max_rows) return false;
    const pf = try hcExpandPreNorm(sc, m, x, y, sa, sa.pre, &ly.hc_ffn, ly.ffn_norm);
    const r = try routeFromOn(sc, m, m.dec.route_one_barrier, ly, try gateRows(sc, m, ly, pf.h));
    out.* = .{ pf.x1, pf.sp.pre, pf.sp.post, pf.sp.comb, pf.h, r.idx, r.wts };
    if (!route_one_barrier_logged) {
        log.info("[route-one-barrier] engaged rows={d}\n", .{L});
        route_one_barrier_logged = true;
    }
    return true;
}

var route_one_barrier_logged = false;

/// The hc split of the mixes `z` and the collapse of `x` with `cpre`, rms-normed.
pub fn hcNorm(sc: *Scope, m: *const Dsv41Model, z: A, x: A, cpre: A, norm_w: A, eps: A) !Normed {
    const L = dim(x, 0);
    const D = dim(x, 2);
    const nh = m.cfg.dsv4_hc_mult;
    const tg = m.hc_tg;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nh) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nh) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nh), ci(nh) }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(D) }, 2, mlx.mlx_array_dtype(x)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(tg), ci(L), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TG", ci(tg)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", ci(nh)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ITERS", @intCast(m.cfg.dsv4_hc_sinkhorn_iters)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", mlx.mlx_array_dtype(x)));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ z, x, cpre, norm_w, eps }, 5);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, m.hc_norm_kernel, iv, cfg, sc.s));
    var outs: [4]A = undefined;
    for (&outs, 0..) |*o, k| {
        o.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(o, ov, k));
        _ = try sc.keep(o.*);
    }
    return .{ .sp = .{ .pre = outs[0], .post = outs[1], .comb = outs[2] }, .h = outs[3] };
}

/// The fused hc launches, built and probed at load; null: refused on this GPU (or not the GPU stream).
const HcFuse = struct { mix_norm: mlx.mlx_fast_metal_kernel, exp_norm: mlx.mlx_fast_metal_kernel };
var hcf_k: ?HcFuse = null;

/// Whether the fused hc launches serve on this GPU.
pub fn hcFused() bool {
    return hcf_k != null;
}

/// hc_fuse.zig: the fused launches built, and run once at `m.hc_tg` threads: a GPU that grants one fewer
/// threads (the stock kernels' reduction order then out of reach) refuses them by name, the stock kernels serving.
pub fn hcFuseInit(gpa: std.mem.Allocator, m: *Dsv41Model) !void {
    if (hcf_k != null) return;
    const mix_norm = try buildKernel("dsv41tp_hc_mix_norm", &.{ "x", "fn", "scale", "base", "eps", "cpre", "w" }, &.{ "z", "h_out" }, hcf.mix_norm_source, "");
    errdefer _ = mlx.mlx_fast_metal_kernel_free(mix_norm);
    const exp_norm = try buildKernel("dsv41tp_hc_expand_norm", &.{ "y", "res", "post", "comb", "cpre", "w", "eps" }, &.{ "h_out", "x1" }, hcf.expand_norm_source, "");
    errdefer _ = mlx.mlx_fast_metal_kernel_free(exp_norm);
    hcf_k = .{ .mix_norm = mix_norm, .exp_norm = exp_norm };
    errdefer hcf_k = null;
    probeHcFuse(gpa, m) catch |e| {
        if (e != error.MlxError or !mlx.takeErrorIf("Thread group size")) return e;
        log.err("[dsv41] the fused hc kernels refused: a fused hc kernel does not run at {d} threads a threadgroup (the stock hc kernels' count) on this GPU; the stock hc kernels serve\n", .{m.hc_tg});
        _ = mlx.mlx_fast_metal_kernel_free(mix_norm);
        _ = mlx.mlx_fast_metal_kernel_free(exp_norm);
        hcf_k = null;
        return;
    };
    log.info("[dsv41] the fused hc kernels run at {d} threads a threadgroup\n", .{m.hc_tg});
}
fn probeHcFuse(gpa: std.mem.Allocator, m: *const Dsv41Model) !void {
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const D = ci(m.cfg.hidden_size);
    const nh = ci(m.cfg.dsv4_hc_mult);
    const mix = (2 + nh) * nh;
    const x = try sc.zeros(&.{ 1, nh, D }, m.act);
    const y = try sc.zeros(&.{ 1, D }, m.act);
    const w = try sc.zeros(&.{D}, m.act);
    const cpre = try sc.zeros(&.{ 1, nh }, .float32);
    const hc: Hc = .{ .fn_w = try sc.zeros(&.{ mix, nh * D }, .float32), .scale = try sc.zeros(&.{mix}, .float32), .base = try sc.zeros(&.{mix}, .float32) };
    const sp: Split = .{ .pre = none, .post = try sc.zeros(&.{ 1, nh }, .float32), .comb = try sc.zeros(&.{ 1, nh, nh }, .float32) };
    const eps = try hcEps(&sc, m);
    const a = try hcMixNormFused(&sc, m, x, cpre, &hc, w, eps);
    const f = try hcExpandNormLaunch(&sc, m, x, y, &sp, cpre, w, eps);
    try evalAll(&.{ a.h, a.sp.comb, f.h, f.x1 });
}
/// The hc split of the mixes `z` (`HC_SPLIT_SOURCE`, hc_norm's split statements): pre, post and comb of every row.
pub fn hcSplitWide(sc: *Scope, m: *const Dsv41Model, z: A, eps: A) !Split {
    const L = dim(z, 0);
    const nh = m.cfg.dsv4_hc_mult;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nh) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nh) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nh), ci(nh) }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, ci(L), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", ci(nh)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ITERS", @intCast(m.cfg.dsv4_hc_sinkhorn_iters)));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ z, eps }, 2);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, m.hc_split_kernel, iv, cfg, sc.s));
    var g: [3]A = undefined;
    for (&g, 0..) |*o, k| {
        o.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(o, ov, k));
        _ = try sc.keep(o.*);
    }
    return .{ .pre = g[0], .post = g[1], .comb = g[2] };
}

/// `hcMixWide` of `x` and `hcNorm` of its mixes as one launch, then the split from the mixes: the same words.
fn hcMixNormFused(sc: *Scope, m: *const Dsv41Model, x: A, cpre: A, hc: *const Hc, norm_w: A, eps: A) !Normed {
    const k = (hcf_k orelse return error.Dsv41HcFuseOff).mix_norm;
    if (hcMixByG(m, x, hc)) {
        const r = try hcMixGWith(sc, m, x, hc, eps, .{ .cpre = cpre, .w = norm_w }, true);
        return .{ .sp = r.sp.?, .h = r.h };
    }
    const L = dim(x, 0);
    const D = dim(x, 2);
    const nh = m.cfg.dsv4_hc_mult;
    const mix = dim(hc.fn_w, 0);
    const tg = m.hc_tg;
    const cols = hcMixCols(mix);
    const dt = mlx.mlx_array_dtype(x);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(mix) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(D) }, 2, dt));
    // A row group's last threadgroup is its norm's.
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci((mix / cols + 1) * tg), ci((L + hc_mix_rows - 1) / hc_mix_rows), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TG", ci(tg)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "R", hc_mix_rows));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "M", ci(cols)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", ci(nh)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ x, hc.fn_w, hc.scale, hc.base, eps, cpre, norm_w }, 7);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, sc.s));
    var outs: [2]A = undefined; // z, h_out
    for (&outs, 0..) |*o, i| {
        o.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(o, ov, i));
        _ = try sc.keep(o.*);
    }
    return .{ .sp = try hcSplitWide(sc, m, outs[0], eps), .h = outs[1] };
}

const ExpandNorm = struct { x1: A, h: A };
/// hc_fuse.zig: the hc expand of `x` by `y` and `sp` and its collapse with `cpre` rms-normed by `norm_w` as
/// one launch (`kernels/hc_expand_norm.metal`): the new stream `.x1`, the normed rows `.h`. The same words as the
/// expand and `hcNorm`.
pub fn hcExpandNormLaunch(sc: *Scope, m: *const Dsv41Model, x: A, y: A, sp: *const Split, cpre: A, norm_w: A, eps: A) !ExpandNorm {
    const ks = hcf_k orelse return error.Dsv41HcFuseOff;
    const L = dim(x, 0);
    const nh = dim(x, 1);
    const D = dim(x, 2);
    const dt = mlx.mlx_array_dtype(x);
    const tg = m.hc_tg;
    // The expand reads `y` in the stream's dtype.
    const yt = try sc.astype(y, dt);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(D) }, 2, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nh), ci(D) }, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(tg), ci(L), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TG", ci(tg)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", ci(nh)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ yt, x, sp.post, sp.comb, cpre, norm_w, eps }, 7);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, ks.exp_norm, iv, cfg, sc.s));
    var outs: [2]A = undefined;
    for (&outs, 0..) |*o, i| {
        o.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(o, ov, i));
        _ = try sc.keep(o.*);
    }
    return .{ .x1 = outs[1], .h = outs[0] };
}

/// The attention side's hc of a wide layer: one launch, unless the fused kernels were refused at load.
fn attnHcWide(sc: *Scope, m: *const Dsv41Model, x: A, pres: A, ly: *const Layer) !Normed {
    const eps = try hcEps(sc, m);
    if (hcFused()) return hcMixNormFused(sc, m, x, pres, &ly.hc_attn, ly.attn_norm, eps);
    const z = try hcMixWide(sc, m, x, &ly.hc_attn, eps);
    return hcNorm(sc, m, z, x, pres, ly.attn_norm, eps);
}

/// The FFN side's: the expand and the norm as one launch, then the mixes.
fn ffnHcWide(sc: *Scope, m: *const Dsv41Model, x: A, y: A, sa: *const Split, ly: *const Layer) !Staged {
    if (hcFused()) return hcExpandNormFused(sc, m, x, y, sa, sa.pre, &ly.hc_ffn, ly.ffn_norm);
    return hcExpandPreNorm(sc, m, x, y, sa, sa.pre, &ly.hc_ffn, ly.ffn_norm);
}

/// `hcExpandPreNorm` on the fused launches (`hcFused`).
pub fn hcExpandNormFused(sc: *Scope, m: *const Dsv41Model, x: A, y: A, sp: *const Split, cpre: A, hc: *const Hc, norm_w: A) !Staged {
    const eps = try hcEps(sc, m);
    const f = try hcExpandNormLaunch(sc, m, x, y, sp, cpre, norm_w, eps);
    return .{ .x1 = f.x1, .sp = try hcMixSplitWide(sc, m, f.x1, hc, eps), .h = f.h };
}

/// Collapse the hc copies `[L, hc, D]` with `pre` `[L, hc]`, in f32.
pub fn hcCollapse(sc: *Scope, x: A, pre: A) !A {
    const w = try sc.expand(pre, 1); // [L, 1, hc]
    const y = try sc.matmul(w, try sc.astype(x, .float32)); // [L, 1, D]
    return sc.astype(try sc.reshape(y, &.{ ci(dim(x, 0)), ci(dim(x, 2)) }), mlx.mlx_array_dtype(x));
}

/// `out[k] = post[k] * y + sum_j comb[j, k] * x[j]` — the new stream.
pub fn hcExpand(sc: *Scope, x: A, y: A, sp: *const Split) !A {
    const L = dim(x, 0);
    const x4 = try sc.reshape(x, &.{ 1, ci(L), ci(dim(x, 1)), ci(dim(x, 2)) });
    const c: glm5.Collapsed = .{ .post = sp.post, .comb = sp.comb };
    if (sc.waitsInside()) if (try glm5.expandWaiting(sc.s, y, x4, &c)) |o| return sc.reshape(try sc.keep(o), mlx.getShape(x));
    const o = try sc.keep(try glm5.expand(sc.s, try sc.expand(y, 0), x4, &c));
    return sc.reshape(o, mlx.getShape(x));
}

/// The SDK's clamped SwiGLU in f32; a limit of 0 or below clamps nothing.
pub fn clampedSwiglu(sc: *Scope, gate: A, up: A, limit: f32) !A {
    const g = try sc.astype(gate, .float32);
    const u_ = try sc.astype(up, .float32);
    if (limit > 0) return sc.keep(try clampedSwiGLU(sc.s, g, u_, limit));
    return sc.mul(try sc.mul(g, try sc.sigmoid(g)), u_);
}

// ── attention ──────────────────────────────────────────────────────────────

/// What attention layers hand down within one span of one chunk.
pub const Shared = struct {
    topk: A = none, // [L, k] compressed indices, -1 = none
    cand: A = none, // [L, n_blocks] candidate blocks
    /// A replay tail's first position: the window band stops there, the decode-width graphs are skipped and no
    /// compressor runs (the split layer's read the whole chunk).
    floor: ?usize = null,
    /// Whether each row is a picture's (`Spans.img`): the decode-width graphs are skipped.
    img: A = none,
    /// Set by `attention` when it handed back the heads grouped and inverse-roped (`attnGather`'s `grouped`).
    grouped: bool = false,
    /// set by `wideLayer` when it ran the layer's compressor for every span before the span
    /// loop; `attention` then runs none and reads its own causal prefix of the caches.
    compressed: bool = false,
    /// Set by `wideLayer` when `topk` already holds this span's picks from both ranks (`idxSplitGroup`): `attention`
    /// then runs no indexer.
    topk_ready: bool = false,
    /// `wideLayer`'s f16 cast of the layer's compressed rows, every span's prefix included (`attnWide` gathers from it).
    comp16: A = none,
    /// Sequence-parallel head weights for this span, projected before gathering.
    idx_weights: A = none,
    /// `wideLayer`'s int8 scoring of the layer's spans in this chunk (`idxPlan`); null: none.
    idx8: ?*IdxPlan = null,
    /// An index group's chain (`idxSplitGroup`): the scores of the group's launch before this one (none at its first),
    /// and this launch's once made. A chained scorer waits for the one before, so a group's launches run one after
    /// another. Null: the launch stands alone.
    idx_chain: ?*A = null,
};

/// `x` normed attention input `[L, dim]` at positions [p0, p0 + L). With `pre` (the rows' projections,
/// made over the whole chunk by `wideLayer`) the heads `[L, H, hd]` come back before `attnOut`.
pub fn attention(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, x: A, p0: usize, sh: *Shared, pre: ?Proj) !A {
    const y = try attentionPart(sc, m, st, li, x, p0, sh, pre);
    return if (pre != null) y else ablation.attn(sc, m, li, try tpSum(sc, m, y));
}

/// `attention` before the ranks' sum: this rank's groups of the output.
pub fn attentionPart(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, x: A, p0: usize, sh: *Shared, pre: ?Proj) !A {
    const c = &m.cfg;
    const ly = &m.layers[li];
    const L = if (pre) |p| dim(p.kv, 0) else dim(x, 0);
    const hd = c.head_dim;
    const ls = &st.layers[li];
    const pos = try sc.i(ci(p0));
    const compiled = pre == null and sh.floor == null and compiledAt(m, L);

    var pj: Proj = undefined;
    if (pre) |p| pj = p else if (compiled) {
        var a: [3]A = undefined;
        try runRegion(sc, m, li, .q_kv, &.{ x, pos }, &a);
        pj = .{ .q = a[0], .kv = a[1], .qr = a[2] };
    } else pj = try qkvProj(sc, m, ly, ropeFor(m, li).fwd, x, pos);
    var q = pj.q;
    const qr = pj.qr;
    const kv = pj.kv;

    const window = c.sliding_window;
    var keys_w = none;
    var wp: usize = 0;
    if (compiled) try ls.win.write(kv, p0, sc.s) else {
        const prev_lo = @max(sh.floor orelse 0, if (p0 + 1 > window) p0 + 1 - window else 0);
        const prev = if (p0 > prev_lo) try ls.win.read(sc, prev_lo, p0) else none;
        wp = p0 - prev_lo;
        keys_w = if (prev.ctx != null) try sc.concat(&.{ prev, kv }, 0) else kv;
        try ls.win.write(kv, p0, sc.s);
    }

    const comp_rows, const topk = try compressed(sc, m, st, li, x, qr, p0, sh);

    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    if (compiled) {
        const o = try attnDecode(sc, m, ly, q, ls.win, comp_rows, topk, p0, scale, ropeFor(m, li).inv);
        var y: [1]A = undefined;
        try runRegion(sc, m, li, .attn_out, &.{o}, &y);
        return y[0];
    }
    const K = if (comp_rows.ctx != null) dim(topk, 1) else 0;
    const f16_core = (m.act == .bfloat16 or m.act == .float16) and dim(keys_w, 0) + K <= ATTN_SOFTMAX_MAX_COLS;
    const want_grouped: ?Grouped = if (pre != null) .{ .periods = ropeFor(m, li).inv, .p0 = p0 } else null;
    const gathered = try attnGather(sc, m, ly.sink, q, pj.qt, keys_w, wp, comp_rows, topk, scale, want_grouped);
    // The heads unroped (`qt` set): a core other than the gather reads the whole roped heads.
    if (gathered == null and pj.qt.ctx != null) q = try ropeTail(sc, m, q, ropeFor(m, li).fwd, pos, 1.0);
    const o = if (gathered) |g| blk: {
        sh.grouped = want_grouped != null;
        break :blk g;
    } else if (f16_core)
        try attnWide(sc, m, ly.sink, q, keys_w, wp, if (comp_rows.ctx != null and sh.comp16.ctx != null) sh.comp16 else comp_rows, topk, scale, m.act)
    else
        try attnWideF32(sc, ly.sink, q, keys_w, try windowBand(sc, wp, L, window), comp_rows, topk, scale, m.act);

    if (pre != null) return o;
    return attnOut(sc, m, ly, ropeFor(m, li).inv, o, pos);
}

/// The compressed rows the rows at [p0, p0 + L) attend and the indexer's picks among them (none at ratio 0): the
/// compressor and the indexer run first.
fn compressed(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, x: A, qr: A, p0: usize, sh: *Shared) ![2]A {
    const ly = &m.layers[li];
    if (ly.ratio == 0) return .{ none, none };
    const clen = (p0 + dim(if (x.ctx != null) x else qr, 0)) / ly.ratio;
    if (ly.comp) |*cw| if (sh.floor == null and !sh.compressed) {
        try compressFrom(sc, m, st, li, cw, try compressorProjection(sc, m, li, cw, x), p0);
    };
    if (ly.idx) |*iw| if (!sh.topk_ready) {
        sh.topk = if (clen == 0) none else blk: {
            const q = try indexHeads(sc, m, iw, qr, p0);
            const w = if (sh.idx_weights.ctx != null) sh.idx_weights else try rowLinear(sc, &iw.weights_proj, x);
            break :blk try indexerQ(sc, m, st, li, w, q, p0, sh);
        };
    };
    if (clen == 0 or sh.topk.ctx == null) return .{ none, sh.topk };
    return .{ try compRows(sc, m, st, li, clen), sh.topk };
}

/// The compressed rows [0, `clen`) layer `li` attends: its latest KV source's.
fn compRows(sc: *Scope, m: *const Dsv41Model, st: *const State, li: usize, clen: usize) !A {
    return sc.keep(try st.layers[m.latest(li, Dsv41Model.isKvSource)].comp.?.view(clen, sc.s));
}

/// The shapes `attnGather`'s kernels take: `H` heads of `D` (the model's 64, or a tensor pair rank's 32), a window of
/// `W` and `K` compressed picks.
fn gatherServes(W: usize, H: usize, D: usize, K: usize) bool {
    return (H == 64 or H == 32) and D % 128 == 0 and W % 64 == 0 and K % 64 == 0 and W + K <= 32 * 32;
}

/// `attnGather`'s heads as `attnOut`'s grouped projection reads them: inverse-roped with `periods` at `p0` on, laid out
/// [o_groups, L, H / o_groups * D].
pub const Grouped = struct { periods: A, p0: usize };

/// The wide core on the matrix units, null where it does not serve (not bf16, another head geometry): each row's
/// scores against its own window and selected rows, read in place, never gathered.
/// The heads `[L, H, D]`, or with `grouped` already inverse-roped and grouped.
/// `qt` (q_tail.zig): the heads' roped last 64 channels, `q` the unroped heads.
fn attnGather(sc: *Scope, m: *Dsv41Model, sink: A, q: A, qt: A, keys_w: A, wp: usize, comp_rows: A, topk: A, scale: f32, grouped: ?Grouped) !?A {
    const g = &m.attn_gather;
    const L = dim(q, 0);
    const H = dim(q, 1);
    const D = dim(q, 2);
    const W = m.cfg.sliding_window;
    const K = if (comp_rows.ctx != null) dim(topk, 1) else 0;
    const NK = W + K;
    if (!gatherServes(W, H, D, K)) return null;
    if (mlx.mlx_array_dtype(q) != .bfloat16 or mlx.mlx_array_dtype(keys_w) != .bfloat16 or (K > 0 and mlx.mlx_array_dtype(comp_rows) != .bfloat16)) return null;
    const og = m.cfg.dsv4_o_groups;
    if (grouped != null and (og == 0 or H % og != 0)) return null;
    const p0: usize = if (grouped) |gr| gr.p0 else 0;
    const meta = try sc.ints(&.{ @intCast(wp), @intCast(W), @intCast(dim(keys_w, 0)), @intCast(K), @intCast(H), @intCast(D), @intCast(p0), @intCast(L), @intCast(og) }, &.{9});
    const picks = if (K > 0) try sc.astype(topk, .int32) else meta;
    const comp = if (K > 0) comp_rows else keys_w;
    // A threadgroup's four simdgroups each take 16 heads of the tensor op; at 32 heads two share a head group, each on
    // half of the tile's keys (qk) or columns (pv).
    const stock = [_]Tmpl{ .{ .name = "HS", .v = 16 }, .{ .name = "NP", .v = @intCast(64 / H) } };
    const frag: ?GatherAttn.Frag = if (acore.fragServes(H, D, NK, og, m.cfg.dsv4_rope_head_dim)) g.frag else null;
    const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{scale}, &[_]c_int{1}, 1, .float32));
    const bf16 = [_]KType{.{ "T", .bfloat16 }};
    const stock_ln = acore.launchTgs(NK / 64, L);
    const s_out = [_]KOut{.{ .shape = &.{ ci(L), ci(H), ci(NK) }, .dt = .float32 }};
    var s: [1]A = undefined;
    if (qt.ctx == null)
        try runKernelAt(sc, g.qk, &.{ q, keys_w, comp, picks, meta }, &s_out, stock_ln, &stock, &bf16, &s)
    else if (frag) |k|
        try runKernelAt(sc, k.qk, &.{ q, keys_w, comp, picks, meta, qt }, &s_out, acore.launchTgs(NK / acore.frag_tile, L), &.{}, &bf16, &s)
    else
        try runKernelAt(sc, g.qk_t, &.{ q, keys_w, comp, picks, meta, qt }, &s_out, stock_ln, &stock, &bf16, &s);
    var p: [1]A = undefined;
    try runKernelAt(sc, g.sm, &.{ s[0], picks, sink, meta, scal }, &.{.{ .shape = &.{ ci(L), ci(H), ci(NK) }, .dt = .float16 }}, .{ .grid = .{ ci(H * 32), ci(L), 1 }, .tg = .{ 128, 1, 1 } }, &.{.{ .name = "NJ", .v = ci((NK + 31) / 32) }}, &.{.{ "PT", .float16 }}, &p);
    if (g.stages) |stages| stages.keep(s[0], p[0]);
    const periods = if (grouped) |gr| gr.periods else scal;
    const shape: []const c_int = if (grouped != null) &.{ ci(og), ci(L), ci(H / og * D) } else &.{ ci(L), ci(H), ci(D) };
    const store = [_]Tmpl{ .{ .name = "GROUPED", .v = @intFromBool(grouped != null) }, .{ .name = "RD", .v = @intCast(m.cfg.dsv4_rope_head_dim) } };
    const pv_types = [_]KType{ .{ "T", .bfloat16 }, .{ "PT", .float16 }, .{ "OT", m.act } };
    const pv_ins = [_]A{ p[0], keys_w, comp, picks, meta, periods };
    const o_out = [_]KOut{.{ .shape = shape, .dt = m.act }};
    var o: [1]A = undefined;
    if (frag) |k|
        try runKernelAt(sc, k.pv, &pv_ins, &o_out, acore.launchTgs(D / acore.frag_tile, L), &store, &pv_types, &o)
    else
        try runKernelAt(sc, g.pv, &pv_ins, &o_out, acore.launchTgs(D / 64, L), &(stock ++ store), &pv_types, &o);
    return o[0];
}

pub const KOut = struct { shape: []const c_int, dt: mlx.mlx_dtype };
const KType = struct { [*:0]const u8, mlx.mlx_dtype };

/// One launch of `k` over the grid `ln` with outputs `outs`, each kept in the scope and written to `got`.
pub fn runKernelAt(sc: *Scope, k: mlx.mlx_fast_metal_kernel, ins: []const A, outs: []const KOut, ln: acore.Launch, ints: []const Tmpl, types: []const KType, got: []A) !void {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for (outs) |o| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, o.shape.ptr, o.shape.len, o.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ln.grid[0], ln.grid[1], ln.grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ln.tg[0], ln.tg[1], ln.tg[2]));
    for (ints) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t.name, t.v));
    for (types) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, t[0], t[1]));
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, sc.s));
    for (got, 0..) |*x, i| {
        var o = mlx.mlx_array_new();
        x.* = try sc.res(mlx.mlx_vector_array_get(&o, ov, i), &o);
    }
}

/// `[L, wp + L]`: query i sees the window rows (wp + i - window, wp + i].
pub fn windowBand(sc: *Scope, wp: usize, L: usize, window: usize) !A {
    const qpos = try sc.reshape(try sc.arange(wp, wp + L), &.{ ci(L), 1 });
    const kpos = try sc.reshape(try sc.arange(0, wp + L), &.{ 1, ci(wp + L) });
    return sc.op2(mlx.mlx_logical_and, try sc.op2(mlx.mlx_less_equal, kpos, qpos), try sc.op2(mlx.mlx_greater, kpos, try sc.sub(qpos, try sc.i(@intCast(window)))));
}

/// A span's scores, softmax and weighted rows as the f32 op chain: the window
/// band `band` [L, Wk], then the selected compressed rows (`topk` < 0 = none);
/// the per-head sink joins the softmax denominator only.
fn attnWideF32(sc: *Scope, sink: A, q: A, keys_w: A, band: A, comp_rows: A, topk: A, scale: f32, out_dt: mlx.mlx_dtype) !A {
    const qf = try sc.astype(q, .float32);
    const kw = try sc.astype(keys_w, .float32);
    var logits = try sc.matmul(qf, try sc.t2(kw)); // [L, H, Wk]
    var mask = try sc.expand(band, 1);
    var g = none;
    if (comp_rows.ctx != null) {
        const safe = try sc.op2(mlx.mlx_maximum, topk, try sc.i(0));
        g = try sc.astype(try sc.take(comp_rows, safe, 0), .float32); // [L, k, hd]
        const lc = try sc.matmul(qf, try sc.transpose(g, &.{ 0, 2, 1 })); // [L, H, k]
        logits = try sc.concat(&.{ logits, lc }, -1);
        mask = try sc.concat(&.{ mask, try sc.expand(try sc.op2(mlx.mlx_greater_equal, topk, try sc.i(0)), 1) }, -1);
    }
    logits = try sc.where(mask, try sc.mul(logits, try sc.f(scale)), try sc.f(-std.math.inf(f32)));
    const mx = try sc.op2(mlx.mlx_maximum, try sc.max(logits, -1, true), sink);
    const p = try sc.op1(mlx.mlx_exp, try sc.sub(logits, mx));
    const denom = try sc.add(try sc.sum(p, -1, true), try sc.op1(mlx.mlx_exp, try sc.sub(sink, mx)));
    const wk = dim(keys_w, 0);
    var o = try sc.matmul(try sc.slice(p, -1, 0, wk), kw);
    if (g.ctx != null) o = try sc.add(o, try sc.matmul(try sc.slice(p, -1, wk, dim(p, -1)), g));
    return sc.astype(try sc.div(o, denom), out_dt); // [L, H, hd]
}

/// `attnWideF32` with f16 GEMMs and one softmax kernel (`ATTN_SOFTMAX_SOURCE`) that finishes the scale in f32 and writes
/// normalized f16 probabilities, so no sum leaves f16's range. Operands convert to f16 exactly (fp8/fp4 codes times
/// power-of-two scales) and the keys are rms-normed. `comp_rows` may be an f16 cast of more rows (`Shared.comp16`).
pub fn attnWide(sc: *Scope, m: *const Dsv41Model, sink: A, q: A, keys_w: A, wp: usize, comp_rows: A, topk: A, scale: f32, out_dt: mlx.mlx_dtype) !A {
    const L = dim(q, 0);
    const H = dim(q, 1);
    const D = dim(q, 2);
    const Wk = dim(keys_w, 0);
    const K = if (comp_rows.ctx != null) dim(topk, 1) else 0;
    const h16 = mlx.mlx_dtype.float16;
    // q carries the power of two under `scale` (exact), so the raw f16 scores sit within 2x of the
    // logits and overflow only where the logits would; the kernel applies the rest in f32.
    const pow2 = @exp2(@floor(@log2(scale)));
    const qh = try sc.astype(try sc.mul(q, try sc.astype(try sc.f(pow2), mlx.mlx_array_dtype(q))), h16);
    const kw = try sc.astype(keys_w, h16);
    const lw = try sc.matmul(try sc.reshape(qh, &.{ ci(L * H), ci(D) }), try sc.t2(kw)); // [L*H, Wk]
    var g = none;
    var lc = lw;
    var picks = none;
    if (K > 0) {
        picks = try sc.astype(topk, .int32);
        const safe = try sc.op2(mlx.mlx_maximum, picks, try sc.i(0));
        // f16 rows gather as they are; a pair's others cast whole or as the picks, whichever is fewer rows (the same
        // words).
        g = if (mlx.mlx_array_dtype(comp_rows) == h16)
            try sc.take(comp_rows, safe, 0)
        else if (dim(comp_rows, 0) <= L * K)
            try sc.take(try sc.astype(comp_rows, h16), safe, 0)
        else
            try sc.astype(try sc.take(comp_rows, safe, 0), h16); // [L, K, D]
        lc = try sc.matmul(qh, try sc.transpose(g, &.{ 0, 2, 1 })); // [L, H, K]
    }
    const meta_v = [_]i32{ @intCast(wp), @intCast(m.cfg.sliding_window), @intCast(Wk), @intCast(K) };
    const meta = try sc.ints(&meta_v, &.{meta_v.len});
    const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{scale / pow2}, &[_]c_int{1}, 1, .float32));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L * H), ci(Wk) }, 2, h16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(if (K > 0) L else 1), ci(if (K > 0) H else 1), ci(@max(K, 1)) }, 3, h16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(H * 32), ci(L), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(@min(H * 32, 128)), 1, 1));
    // NJ rounded to a multiple of 4: a handful of kernel variants per process, not one per span width.
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NJ", ci((Wk + K + 127) / 128 * 4)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OT", h16));
    const inputs = [_]A{ lw, lc, if (K > 0) picks else meta, sink, meta, scal };
    const iv = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, m.attn_softmax_kernel, iv, cfg, sc.s));
    var pw = mlx.mlx_array_new();
    _ = try sc.res(mlx.mlx_vector_array_get(&pw, ov, 0), &pw);
    var pc = mlx.mlx_array_new();
    _ = try sc.res(mlx.mlx_vector_array_get(&pc, ov, 1), &pc);
    var o = try sc.reshape(try sc.matmul(pw, kw), &.{ ci(L), ci(H), ci(D) });
    if (K > 0) o = try sc.add(o, try sc.matmul(pc, g));
    return sc.astype(o, out_dt);
}

/// Whether `indexScoresCoded` takes `indexScoresWide` (release `IH=32, IHD=128`, bf16 keys).
pub fn useIndexNaxWide(q: A, keys: A) bool {
    return mlx.getShape(q).len == 3 and mlx.getShape(keys).len == 2 and
        dim(q, 0) > region_rows and dim(keys, 0) > 0 and dim(keys, 1) == 128 and
        mlx.mlx_array_dtype(keys) == .bfloat16 and dim(q, 1) == 32 and dim(q, 2) == 128;
}

/// Whether a wide call can use `indexScoresWideGatherNax` over candidate `blocks` (`IH=32, IHD=128`, bf16 keys).
pub fn useIndexNaxWideGather(q: A, keys: A, bs: usize, kb: usize) bool {
    return mlx.getShape(q).len == 3 and mlx.getShape(keys).len == 2 and
        dim(q, 0) > region_rows and dim(keys, 0) > 0 and dim(keys, 1) == 128 and
        bs > 0 and kb > 0 and mlx.mlx_array_dtype(keys) == .bfloat16 and dim(q, 1) == 32 and dim(q, 2) == 128;
}

/// Whether `indexScoresCoded` takes `indexScoresNax`.
pub fn useIndexNax(q: A, keys: A) bool {
    const dt = mlx.mlx_array_dtype(keys);
    return dim(q, 0) > region_rows and dim(keys, 0) > 0 and (dt == .bfloat16 or dt == .float16) and dim(q, 1) > 0 and dim(q, 1) <= 128 and dim(q, 2) % 16 == 0 and dim(q, 2) <= 128;
}

/// The index scores of `q` against `keys`, with the keys' int8 codes (`kc`; null: none), the queries' where the caller
/// made them (`qc`), and the scores `after` which the launch is to run (null: no order).
/// The wide NAX scorer then runs its coded rows and key tiles on the int8 matrix unit: the same words.
pub fn indexScoresCoded(sc: *Scope, m: *const Dsv41Model, q: A, keys: A, kc: ?IdxCodes, qc: ?IdxCodes, after: ?A, weights: A, wscale: f32, p0: usize, ratio: usize) !A {
    if (useIndexNaxWide(q, keys))
        return indexScoresWide(sc, m, q, keys, kc, qc, after, weights, wscale, p0, ratio);
    if (useIndexNax(q, keys))
        return indexScoresNax(sc, m, q, keys, weights, wscale, p0, ratio);
    const L = dim(q, 0);
    const nb = dim(keys, 0);
    const ih = dim(q, 1);
    const ihd = dim(q, 2);
    if (L > region_rows and nb > 0 and ih % 8 == 0 and ih <= 128 and ihd % 8 == 0)
        return indexScoresTiled(sc, m, q, keys, weights, wscale, p0, ratio);
    return indexScoresScalar(sc, m, q, keys, weights, wscale, p0, ratio);
}

/// Dispatch geometry for `IDX_NAX_WIDE_SOURCE` (`RB = 24` query rows/TG, `KN = 32` keys/tile).
pub fn idxNaxWideGeom(L: usize, nb: usize) struct { it: usize, gx: usize, gy: usize } {
    const row_blocks = (L + 23) / 24;
    var step: usize = 8;
    while (step > 1) {
        const nt = (nb + step * 32 - 1) / (step * 32);
        if (nt * row_blocks >= 160) break;
        step /= 2;
    }
    const tiles = (nb + step * 32 - 1) / (step * 32);
    return .{ .it = step, .gx = tiles * 256, .gy = row_blocks };
}

/// The wide NAX scorer; with the keys' codes `kc`, `IDX_NAX_WIDE_I8_SOURCE` over them and the queries' codes (`qc`, made
/// here when null). The int8 scorer binds `after`, another launch's scores, without
/// reading it: MLX then runs it after that launch, where two int8 launches side by side slow each other.
pub fn indexScoresWide(sc: *Scope, m: *const Dsv41Model, q: A, keys: A, kc: ?IdxCodes, qc: ?IdxCodes, after: ?A, weights: A, wscale: f32, p0: usize, ratio: usize) !A {
    const L = dim(q, 0);
    const nb = dim(keys, 0);
    var geom = idxNaxWideGeom(L, nb);
    // Whole tiles only: the direct reads take a tile's 32 rows from the keys and codes as they lie.
    const direct = kc != null and nb % 32 == 0;
    if (direct) {
        const grid = idx8.pairGrid(L, geom.gx);
        geom.gx = grid.gx;
        geom.gy = grid.gy;
    }
    const meta = try sc.ints(&.{ @intCast(p0), @intCast(ratio), @intCast(geom.it) }, &.{3});
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nb) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(geom.gx), ci(geom.gy), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    var q_in = q;
    var inputs = [_]A{ none, keys, weights, meta, try sc.keep(mlx.mlx_array_new_data(&[_]f32{wscale}, &[_]c_int{1}, 1, .float32)), none, none, none, none, none };
    var n_in: usize = IDX_INS.len;
    var kernel = m.idx_nax_wide_kernel;
    if (kc) |k| {
        // The codes are of the bf16 rows the kernel's other arm reads: the query coder makes both, in the cast's place.
        const qk = qc orelse try codeVectors(sc, m, q, true, k.balance);
        std.debug.assert(qk.balance == k.balance);
        if (qk.x.ctx != null) q_in = qk.x;
        // A group's first launch waits for nothing: eight f32 stand in, so the kernel is the same one.
        const head: [8]f32 = @splat(0);
        inputs[n_in..][0..5].* = .{ qk.c, qk.e, k.c, k.e, after orelse try sc.keep(mlx.mlx_array_new_data(&head, &[_]c_int{8}, 1, .float32)) };
        n_in = IDX_I8_INS.len;
        kernel = if (direct) m.idx_direct_kernel else m.idx_nax_wide_i8_kernel;
    }
    inputs[0] = if (mlx.mlx_array_dtype(q_in) == .bfloat16) q_in else try sc.astype(q_in, .bfloat16);
    const iv = mlx.mlx_vector_array_new_data(&inputs, n_in);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kernel, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

/// Int8 codes of 128-channel vectors (`c`, shaped like the vectors) and each vector's unit exponent (`e`), -128 where
/// the integer route leaves the vector to the bf16 scorer (prompt/idx_int8.zig `encode`). `n`: the leading vectors
/// the codes stand for. `x`: the vectors as bf16, where the query coder made them.
pub const IdxCodes = struct { c: A, e: A, n: usize, x: A = none, balance: idx8.Balance = .off };

pub fn codeVectors(sc: *Scope, m: *const Dsv41Model, x: A, cast: bool, balance: idx8.Balance) !IdxCodes {
    const kernel = if (cast) m.idx_i8_code_q_kernel else m.idx_i8_code_kernel;
    const sh = mlx.getShape(x);
    const n = mlx.mlx_array_size(x) / idx8.channels;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, sh.len, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, sh.len - 1, .int8));
    if (cast) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, sh.len, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(n * 32), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(@min(n * 32, 256)), 1, 1));
    inline for (.{ .{ "NZ", idx8.min_nonzero }, .{ "SPAN", idx8.span_max }, .{ "EMAX", idx8.exp_max } }) |kv| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BALANCE", @backingInt(balance)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "QUERY", cast));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{x}, 1);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kernel, iv, cfg, sc.s));
    var c = mlx.mlx_array_new();
    const codes = try sc.res(mlx.mlx_vector_array_get(&c, ov, 0), &c);
    var e = mlx.mlx_array_new();
    var codes_of: IdxCodes = .{ .c = codes, .e = try sc.res(mlx.mlx_vector_array_get(&e, ov, 1), &e), .n = n, .balance = balance };
    if (cast) {
        var xb = mlx.mlx_array_new();
        codes_of.x = try sc.res(mlx.mlx_vector_array_get(&xb, ov, 2), &xb);
    }
    return codes_of;
}

/// The codes of the index keys layer `li` reads, made once for a chunk's spans; null where they cannot be coded. The
/// whole key buffer is coded, rows past the used ones too, so a prompt's chunks ask the pool for one size.
fn keyCodes(sc: *Scope, m: *const Dsv41Model, st: *const State, li: usize) !?IdxCodes {
    const rows = &st.layers[m.latest(li, Dsv41Model.isOwner)].idx_k.?;
    if (rows.used == 0 or rows.width != idx8.channels or rows.dtype != .bfloat16) return null;
    if (!rows.whole()) return error.RowsGone;
    var codes = try codeVectors(sc, m, rows.array(), false, .layer(li));
    codes.n = rows.used;
    return codes;
}

/// How many of the leading `groups` groups of 32 vectors (a query row's heads, a key tile) have every exponent coded,
/// read on the host from exponents their own launch evaluated.
fn codedGroups(exps: A, groups: usize) !u64 {
    try mlx.check(mlx.mlx_array_eval(exps));
    if (groups * 32 > mlx.mlx_array_size(exps)) return error.NoData;
    const e = (mlx.mlx_array_data_uint8(exps) orelse return error.NoData)[0 .. groups * 32];
    const refused: u8 = @bitCast(idx8.refused);
    var coded: u64 = 0;
    var g: usize = 0;
    while (g < e.len) : (g += 32) coded += @intFromBool(std.mem.indexOfScalar(u8, e[g..][0..32], refused) == null);
    return coded;
}

/// Every `idx_tally_every`-th launch of a wide layer's spans keeps its query exponents for the next chunk's choice.
const idx_tally_every = 8;

/// A wide encoder index layer's int8 scoring for one call over a chunk's spans: the keys' codes, the layer's share
/// (the chunk's choice and tally), and the launches made so far.
const IdxPlan = struct {
    keys: IdxCodes,
    share: *IdxShare,
    launches: usize = 0,

    /// A launch's query exponents are kept for the next chunk's count, while there is room.
    fn tally(plan: *IdxPlan, qc: IdxCodes) void {
        const share = plan.share;
        if (share.n_qe == share.qe.len) return;
        hold(&share.qe[share.n_qe], qc.e);
        share.n_qe += 1;
    }

    /// The chunk's key exponents are kept beside its launches': the chunk that starts at `end` reads them.
    fn finish(plan: *IdxPlan, end: usize) void {
        hold(&plan.share.ke, plan.keys.e);
        plan.share.keys = plan.keys.n;
        plan.share.end = end;
    }
};

/// The plan for layer `li` over `sp`, or null where the layer does not score every key (a replay, the candidate source
/// and the layers after it). A chunk decides once, at its first call: its halves share the choice, and it reads only
/// counts an earlier chunk's evaluation made.
fn idxPlan(sc: *Scope, m: *const Dsv41Model, st: *State, li: usize, sp: *const Spans) !?IdxPlan {
    const src = m.cfg.dsv41_candidate_source;
    if (sp.floor != null or m.layers[li].idx == null or m.ratio(li) == 0) return null;
    if (src >= 0 and li >= @as(usize, @intCast(src))) return null;
    const keys = (try keyCodes(sc, m, st, li)) orelse return null;
    const share = &st.layers[li].idx8;
    if (share.chunk == null or share.chunk.? != st.n) {
        var use8 = false;
        // The last chunk's rows counted and coded, tiles and coded; zeros where no chunk ended here.
        var c: [4]u64 = @splat(0);
        if (share.ke.ctx != null and share.end == st.n) {
            c = try share.counts();
            use8 = idx8.worth(c[0], c[1], c[2], c[3]);
        }
        share.deinit();
        share.* = .{ .chunk = st.n, .use8 = use8 };
    }
    return .{ .keys = keys, .share = share };
}

/// Dispatch geometry for `IDX_NAX_WIDE_GATHER_SOURCE` (`8` rows/TG, `KN = 32` candidate keys/tile).
pub fn idxNaxWideGatherGeom(L: usize, nc: usize) struct { it: usize, gx: usize, gy: usize } {
    const row_blocks = (L + 7) / 8;
    var step: usize = 16;
    while (step > 1) {
        const nt = (nc + step * 32 - 1) / (step * 32);
        if (nt * row_blocks >= 320) break;
        step /= 2;
    }
    const tiles = (nc + step * 32 - 1) / (step * 32);
    return .{ .it = step, .gx = tiles * 256, .gy = row_blocks };
}

pub fn indexScoresWideGatherNax(sc: *Scope, m: *const Dsv41Model, q: A, keys: A, weights: A, wscale: f32, p0: usize, ratio: usize, blocks: A, bs: usize) !A {
    const L = dim(q, 0);
    if (mlx.getShape(q).len != 3 or mlx.getShape(keys).len != 2 or dim(keys, 1) != 128 or mlx.getShape(blocks).len != 2 or dim(blocks, 0) != L) return error.Dsv41CandidateIds;
    const nc = dim(blocks, 1) * bs;
    const geom = idxNaxWideGatherGeom(L, nc);
    const meta = try sc.ints(&.{ @intCast(p0), @intCast(ratio), @intCast(geom.it) }, &.{3});
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nc) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(geom.gx), ci(geom.gy), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BS", ci(bs)));
    const q_in = if (mlx.mlx_array_dtype(q) == .bfloat16) q else try sc.astype(q, .bfloat16);
    const blk_in = if (mlx.mlx_array_dtype(blocks) == .int32) blocks else try sc.astype(blocks, .int32);
    const inputs = [_]A{ q_in, keys, weights, meta, try sc.keep(mlx.mlx_array_new_data(&[_]f32{wscale}, &[_]c_int{1}, 1, .float32)), blk_in };
    const iv = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, m.idx_nax_wide_gather_kernel, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

/// Tile and dispatch geometry for `IDX_NAX_SOURCE`.
pub fn idxNaxGeom(L: usize, nb: usize, ihd: usize) struct { bm: usize, bn: usize, tgn: usize, dk: usize, gx: usize, gy: usize } {
    const bm: usize = if (L <= 16) 16 else 32;
    const bn: usize = 32;
    const tgn: usize = (bm / 16) * (bn / 32) * 32;
    const dk: usize = if (ihd % 64 == 0) 64 else if (ihd % 32 == 0) 32 else 16;
    return .{ .bm = bm, .bn = bn, .tgn = tgn, .dk = dk, .gx = (L + bm - 1) / bm * tgn, .gy = (nb + bn - 1) / bn };
}

pub fn indexScoresNax(sc: *Scope, m: *const Dsv41Model, q: A, keys: A, weights: A, wscale: f32, p0: usize, ratio: usize) !A {
    const L = dim(q, 0);
    const nb = dim(keys, 0);
    const ihd = dim(q, 2);
    const dt = mlx.mlx_array_dtype(keys);
    const geom = idxNaxGeom(L, nb, ihd);
    const meta = try sc.ints(&.{ @intCast(p0), @intCast(ratio) }, &.{2});
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nb) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(geom.gx), ci(geom.gy), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(geom.tgn), 1, 1));
    inline for (.{ .{ "IH", dim(q, 1) }, .{ "IHD", ihd }, .{ "BM", geom.bm }, .{ "BN", geom.bn }, .{ "DK", geom.dk } }) |kv| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], ci(kv[1])));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    const q_in = if (mlx.mlx_array_dtype(q) == dt) q else try sc.astype(q, dt);
    const inputs = [_]A{ q_in, keys, weights, meta, try sc.keep(mlx.mlx_array_new_data(&[_]f32{wscale}, &[_]c_int{1}, 1, .float32)) };
    const iv = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, m.idx_nax_kernel, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

pub fn indexScoresTiled(sc: *Scope, m: *const Dsv41Model, q: A, keys: A, weights: A, wscale: f32, p0: usize, ratio: usize) !A {
    const L = dim(q, 0);
    const nb = dim(keys, 0);
    const dt = mlx.mlx_array_dtype(keys);
    const kt: usize = if (dt == .float32) 32 else 64; // the staged tile stays at 16 KB
    const meta = try sc.ints(&.{ @intCast(p0), @intCast(ratio) }, &.{2});
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nb) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci((nb + kt - 1) / kt * 128), ci(L), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "IH", ci(dim(q, 1))));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "IHD", ci(dim(q, 2))));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "KT", ci(kt)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    const inputs = [_]A{ try sc.astype(q, dt), keys, weights, meta, try sc.keep(mlx.mlx_array_new_data(&[_]f32{wscale}, &[_]c_int{1}, 1, .float32)) };
    const iv = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, m.idx_tile_kernel, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

pub fn indexScoresScalar(sc: *Scope, m: *const Dsv41Model, q: A, keys: A, weights: A, wscale: f32, p0: usize, ratio: usize) !A {
    const L = dim(q, 0);
    const nb = dim(keys, 0);
    const meta = try sc.ints(&.{ @intCast(p0), @intCast(ratio) }, &.{2});
    const tg: usize = 256;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(nb) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci((nb + tg - 1) / tg * tg), ci(L), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "IH", ci(dim(q, 1))));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "IHD", ci(dim(q, 2))));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "KT", mlx.mlx_array_dtype(keys)));
    const inputs = [_]A{ q, keys, weights, meta, try sc.keep(mlx.mlx_array_new_data(&[_]f32{wscale}, &[_]c_int{1}, 1, .float32)) };
    const iv = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, m.idx_score_kernel, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

/// `attention`'s scores, softmax and weighted rows for a decode block as one
/// kernel (`ATTN_DEC_SOURCE`); the ring already holds this step's rows. With
/// `inv`, the heads leave inverse-roped (`attnOut`'s first step).
pub fn attnDecode(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, q: A, win: Ring, comp_rows: A, topk: A, p0: usize, scale: f32, inv: ?A) !A {
    if (try dkern.attn.partials(sc, m.dec.attn, m, q, win, comp_rows, topk, p0, scale)) |p|
        return attnMerge(sc, m, ly, .{ p.acc, p.m, p.l }, p.splits, try attnMeta(sc, m, q, win, comp_rows, topk, p0), inv);
    const K = if (comp_rows.ctx != null) dim(topk, 1) else 0;
    return attnDecodeSplit(sc, m, ly, q, win, comp_rows, topk, p0, scale, attnSplits(m.cfg.sliding_window + K), inv);
}

pub fn attnDecodeSplit(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, q: A, win: Ring, comp_rows: A, topk: A, p0: usize, scale: f32, splits: c_int, inv: ?A) !A {
    const rd: c_int = if (inv != null) @intCast(m.cfg.dsv4_rope_head_dim) else 0;
    const periods = inv orelse try sc.zeros(&.{1}, .float32);
    const L = dim(q, 0);
    const H = dim(q, 1);
    const D = dim(q, 2);
    const K = if (comp_rows.ctx != null) dim(topk, 1) else 0;
    const meta = try attnMeta(sc, m, q, win, comp_rows, topk, p0);
    const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{scale}, &[_]c_int{1}, 1, .float32));
    const comp = if (K > 0) try sc.astype(comp_rows, mlx.mlx_array_dtype(win.buf)) else win.buf;
    const ids = if (K > 0) try sc.astype(topk, .int32) else meta;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    if (splits == 1) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(H), ci(D) }, 3, m.act));
    } else {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(H), splits, ci(D) }, 4, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(H), splits }, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(H), splits }, 3, .float32));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(H * ATTN_DEC_NSG * 32), ci(L), splits));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ATTN_DEC_NSG * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", ci(D)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NSG", ATTN_DEC_NSG));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "S", splits));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "KT", mlx.mlx_array_dtype(win.buf)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OT", m.act));
    if (splits == 1) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RD", rd));
    const inputs = [_]A{ q, win.buf, comp, ids, ly.sink, meta, scal, periods };
    const iv = mlx.mlx_vector_array_new_data(&inputs, if (splits == 1) inputs.len else inputs.len - 1);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, if (splits == 1) m.attn_dec_kernel else m.attn_split_kernel, iv, cfg, sc.s));
    if (splits == 1) {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
    }
    var parts: [3]A = undefined;
    for (&parts, 0..) |*x, k| {
        x.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(x, ov, k));
        _ = try sc.keep(x.*);
    }
    return attnMerge(sc, m, ly, parts, splits, meta, inv);
}

/// The decode attention kernels' meta: {p0, L, K, window, cap, n_comp}.
fn attnMeta(sc: *Scope, m: *const Dsv41Model, q: A, win: Ring, comp_rows: A, topk: A, p0: usize) !A {
    const K = if (comp_rows.ctx != null) dim(topk, 1) else 0;
    const meta_v = [_]i32{ @intCast(p0), @intCast(dim(q, 0)), @intCast(K), @intCast(m.cfg.sliding_window), @intCast(win.cap), if (K > 0) @intCast(dim(comp_rows, 0)) else 0 };
    return sc.ints(&meta_v, &.{meta_v.len});
}

/// The `splits` partials (weighted rows, maxes, sums) of each (row, head) merged with the sink (`ATTN_MERGE_SOURCE`):
/// the heads `[L, H, D]`, inverse-roped with `inv`.
fn attnMerge(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, parts: [3]A, splits: c_int, meta: A, inv: ?A) !A {
    return attnMergeOn(sc, m, m.attn_merge_kernel, ly, parts, splits, meta, inv);
}

/// `attnMerge` on `kern`: `m.attn_merge_kernel`, whose `meta` starts with the first row's position, or
/// `batch.Kernels.merge`, whose `meta` holds one position per row.
pub fn attnMergeOn(sc: *Scope, m: *const Dsv41Model, kern: mlx.mlx_fast_metal_kernel, ly: *const Layer, parts: [3]A, splits: c_int, meta: A, inv: ?A) !A {
    return attnMergeBlocks(sc, m, kern, ly, parts, null, splits, meta, inv);
}

/// The two-block variant uses the same output layout, split order and inverse rotation.
/// Only the kernel's input list changes. Both blocks have the same head and split counts.
pub fn attnMergeBlocks(sc: *Scope, m: *const Dsv41Model, kern: mlx.mlx_fast_metal_kernel, ly: *const Layer, parts: [3]A, second: ?[3]A, splits: c_int, meta: A, inv: ?A) !A {
    const rd: c_int = if (inv != null) @intCast(m.cfg.dsv4_rope_head_dim) else 0;
    const periods = inv orelse try sc.zeros(&.{1}, .float32);
    const L = dim(parts[0], 0) + if (second) |b| dim(b[0], 0) else 0;
    const H = dim(parts[0], 1);
    const D = dim(parts[0], 3);
    const mc = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(mc);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(mc, &[_]c_int{ ci(L), ci(H), ci(D) }, 3, m.act));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(mc, ci(D), ci(H), ci(L)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(mc, ci(D), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(mc, "D", ci(D)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(mc, "S", splits));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(mc, "OT", m.act));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(mc, "RD", rd));
    const common = [_]A{ ly.sink, meta, periods };
    const mv = if (second) |b|
        mlx.mlx_vector_array_new_data(&(parts ++ b ++ common), 9)
    else
        mlx.mlx_vector_array_new_data(&(parts ++ common), 6);
    defer _ = mlx.mlx_vector_array_free(mv);
    var mo = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(mo);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&mo, kern, mv, mc, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, mo, 0), &o);
}

/// Threadgroups a (row, head) splits its `rows` (window + selected) into: one
/// per 160 rows, eight at most.
pub fn attnSplits(rows: usize) c_int {
    return @intCast(@max(1, @min(8, rows / 160)));
}

/// `qt` (q_tail.zig): the heads' roped last channels [L, H, rope dims]; `q` is then the unroped heads.
pub const Proj = struct { q: A, kv: A, qr: A, qt: A = none };
/// Rows at `pos` -> the roped query heads, the window row (roped, fp8
/// round-trip) and the query latent the indexer reads.
pub fn qkvProj(sc: *Scope, m: *Dsv41Model, ly: *const Layer, periods: A, x: A, pos: A) !Proj {
    return qkvProjWith(sc, m, ly, periods, x, pos, false);
}
/// `qkvProj`; `tail` (q_tail.zig, a wide layer's): the heads left as `wq_b` wrote them and only their last
/// `dsv4_rope_head_dim` channels roped, apart (`Proj.qt`).
pub fn qkvProjWith(sc: *Scope, m: *Dsv41Model, ly: *const Layer, periods: A, x: A, pos: A, tail: bool) !Proj {
    const rows = try qkvRows(sc, m, ly, x);
    if (tail) {
        const qt = try ropeQTail(sc, m, rows.q, periods, pos);
        const row = try kvRow(sc, m, ly, periods, rows.kv, pos);
        return .{ .q = rows.q, .kv = row, .qr = rows.qr, .qt = qt };
    }
    return ropeProj(sc, m, ly, periods, rows, pos);
}

/// `qkvProj` before the rope: the query heads `[L, H, hd]`, the window row unnormed, the query latent.
pub fn qkvRows(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A) !Proj {
    const latent = try qkvLatent(sc, m, ly, x);
    return .{ .q = try queryHeads(sc, m, ly, latent.qr, dim(latent.qr, 0)), .kv = latent.kv, .qr = latent.qr };
}

/// `qkvRows` of a grouped round: a wide one's products run on the bf16 weights the load keeps (`keepDense`), which round
/// otherwise. Prompts and lone requests never come here.
fn roundRows(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A) !Proj {
    const k = m.batch.wide_proj orelse return qkvRows(sc, m, ly, x);
    const f = if (ly.q_kv) |*l| l else return qkvRows(sc, m, ly, x);
    const latent = try latentOf(sc, m, ly, try k.kept(sc, f, x) orelse return qkvRows(sc, m, ly, x));
    const q = if (try k.kept(sc, &ly.wq_b, latent.qr)) |y| try sc.reshape(y, &.{ ci(dim(y, 0)), -1, ci(m.cfg.head_dim) }) else try queryHeads(sc, m, ly, latent.qr, dim(latent.qr, 0));
    return .{ .q = q, .kv = latent.kv, .qr = latent.qr };
}

/// `roundRows` with the heads roped at `pos` inside their product; null where those launches do not serve the round.
pub fn roundRowsRoped(sc: *Scope, m: *const Dsv41Model, li: usize, x: A, pos: A) !?Proj {
    const latent = try latentOf(sc, m, &m.layers[li], try roundProduct(sc, m, li, x) orelse return null);
    return .{ .q = try headsRoped(sc, m, li, latent.qr, pos) orelse return null, .kv = latent.kv, .qr = latent.qr };
}

/// The query and window product of `roundRowsRoped`.
pub fn roundProduct(sc: *Scope, m: *const Dsv41Model, li: usize, x: A) !?A {
    const k = m.batch.wide_proj orelse return null;
    return k.kept(sc, if (m.layers[li].q_kv) |*l| l else return null, x);
}

/// The heads of `roundRowsRoped` over the query latent `qr`.
pub fn headsRoped(sc: *Scope, m: *const Dsv41Model, li: usize, qr: A, pos: A) !?A {
    const k = m.batch.wide_proj orelse return null;
    const y = try k.roped(sc, &m.layers[li].wq_b, qr, .{ .pos = pos, .periods = ropeFor(m, li).fwd, .head = m.cfg.head_dim, .last = @intCast(m.cfg.dsv4_rope_head_dim) }) orelse return null;
    return try sc.reshape(y, &.{ ci(dim(y, 0)), -1, ci(m.cfg.head_dim) });
}

/// `n`: the rows whose product they take (`Lin.applyAs`).
fn queryHeads(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, qr: A, n: usize) !A {
    const l = &ly.wq_b;
    const y = if (try l.denseFor(sc, qr, n)) |w| try queryGemm(sc, qr, w) else try l.quantized(sc, qr);
    return sc.reshape(y, &.{ ci(dim(qr, 0)), -1, ci(m.cfg.head_dim) });
}

/// `x` by the dense `wq_b` weight `w`: MLX's NAX GEMM, at a wide layer's shape on a threadgroup schedule of its own.
fn queryGemm(sc: *Scope, x: A, w: A) !A {
    const m, const n, const k = .{ dim(x, 0), dim(w, 0), dim(w, 1) };
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .bfloat16 or !dense_tiles.servesWqB(m, n, k)) return sc.matmul(x, try sc.t2(w));
    ggemm.note("wqb2", m, n, k);
    return sc.keep(try ggemm.launch(sc.s, x, w, dense_tiles.wq_b, .{ @intCast(m), @intCast(n), @intCast(k) }));
}

const QkvLatent = struct { kv: A, qr: A };

fn qkvLatent(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A) !QkvLatent {
    return qkvLatentAs(sc, m, ly, x, dim(x, 0));
}

/// `qkvLatent` by the products of `n` rows (`Lin.applyAs`).
fn qkvLatentAs(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A, n: usize) !QkvLatent {
    if (ly.q_kv) |*f| return latentOf(sc, m, ly, try f.applyAs(sc, x, n));
    const qa = try ly.wq_a.applyAs(sc, x, n);
    const kv = try ly.wkv.applyAs(sc, x, n);
    return .{ .kv = kv, .qr = try sc.rms(qa, ly.q_norm, m.cfg.rms_norm_eps) };
}

/// The window row and query latent off the fused q_kv's output `y` (wq_a's columns, then wkv's).
pub fn latentOf(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, y: A) !QkvLatent {
    const c = &m.cfg;
    const n = dim(y, -1);
    const qa = try sc.slice(y, -1, 0, n - c.head_dim);
    const kv = try sc.slice(y, -1, n - c.head_dim, n);
    return .{ .kv = kv, .qr = try sc.rms(qa, ly.q_norm, c.rms_norm_eps) };
}

/// `own`: the rows take the kernels their number gives (`forms.Form.share`); else they keep the words of the whole pass.
fn ownedQkvLatent(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A, total: usize, r: seq_split.Rows, own: bool) !QkvLatent {
    if (own) return qkvLatent(sc, m, ly, x);
    // The regular dense NAX GEMM accumulates K in order at both widths. A shorter QMM can split K.
    if (ly.q_kv) |*f| if (f.denseAt(r.width, m.act) and
        dim(f.w, 0) > 64 and ggemm.mlxRegular(@intCast(r.width), @intCast(dim(f.w, 0)), m.cfg.hidden_size))
        return qkvLatent(sc, m, ly, x);

    // A short owner can be below denseAt even though the unsplit pass
    // was dense. Keep the very same weight and regular reduction.
    if (ly.q_kv) |*f| if (r.width < DENSE_ROWS and f.denseAt(total, m.act) and
        dim(f.w, 0) > 64 and ggemm.mlxRegular(@intCast(r.width), @intCast(dim(f.w, 0)), m.cfg.hidden_size))
        return latentOf(sc, m, ly, try sc.matmul(x, try sc.t2(try f.dense(sc, m.act))));

    // Keep the baseline dispatch and tile position. Only this rank's rows leave the projection.
    const mine = try sc.slice(x, 0, 0, r.len());
    const other = try sc.zeros(&.{ ci(total - r.len()), ci(dim(x, 1)) }, mlx.mlx_array_dtype(x));
    const full = if (r.start == 0) try sc.concat(&.{ mine, other }, 0) else try sc.concat(&.{ other, mine }, 0);
    const all = try qkvLatent(sc, m, ly, full);
    return .{ .qr = try sc.slice(all.qr, 0, r.start, r.end), .kv = try sc.slice(all.kv, 0, r.start, r.end) };
}

/// This rank's query heads of every row, from the gathered latent `qr` and window rows `kv`.
fn seqHeads(sc: *Scope, m: *Dsv41Model, ly: *const Layer, periods: A, qr: A, kv: A, p0: usize, tail: bool) !Proj {
    return seqHeadsAs(sc, m, ly, periods, qr, kv, p0, tail, dim(qr, 0));
}

fn seqHeadsAs(sc: *Scope, m: *Dsv41Model, ly: *const Layer, periods: A, qr: A, kv: A, p0: usize, tail: bool, n: usize) !Proj {
    const heads = try queryHeads(sc, m, ly, qr, n);
    const pos = try sc.i(ci(p0));
    return if (tail)
        .{ .q = heads, .qt = try ropeQTail(sc, m, heads, periods, pos), .kv = kv, .qr = qr }
    else
        .{ .q = try ropeTail(sc, m, heads, periods, pos, 1.0), .kv = kv, .qr = qr };
}

/// What a split layer's attention reads of every row: the projections, and where the layer has them the compressor's
/// input rows and the indexer's head weights.
/// `by_rank`: the query heads as two arrays, rank 0's rows and rank 1's, in place of `pj.q` and `pj.qt`; rank 0 has `cut` rows.
/// `late`: each rank's rows from its row `at` on, where `by_rank` ends there (`RowCut`).
const SeqAttnIn = struct {
    pj: Proj,
    comp: A = none,
    idx_w: A = none,
    by_rank: ?[2]Proj = null,
    cut: usize = 0,
    late: ?[2]Proj = null,
    at: usize = 0,

    /// A span's rows `[lo, hi)` of the heads and of their roped tail (none: roped in place).
    fn heads(in: *const SeqAttnIn, sc: *Scope, lo: usize, hi: usize) ![2]A {
        const r: usize = if (in.by_rank != null and lo >= in.cut) 1 else 0;
        var pj = if (in.by_rank) |*b| &b[r] else &in.pj;
        var at = r * in.cut;
        if (in.late) |*b| if (lo - at >= in.at) {
            pj = &b[r];
            at += in.at;
        };
        return .{ try sc.slice(pj.q, 0, lo - at, hi - at), if (pj.qt.ctx != null) try sc.slice(pj.qt, 0, lo - at, hi - at) else none };
    }
};

fn seqSources(sc: *Scope, m: *Dsv41Model, li: usize, sp: *const Spans, h: A, r: seq_split.Rows, comp: bool, parts: *[2]A) !usize {
    var n: usize = 0;
    if (comp) {
        parts[n] = try seqSpanLocal(sc, m, li, sp, r, h, .compress);
        n += 1;
    }
    if (m.layers[li].idx != null) {
        parts[n] = try seqSpanLocal(sc, m, li, sp, r, h, .index_weights);
        n += 1;
    }
    return n;
}

/// Both ranks' attention inputs: the query latent and window rows as one gather (`seqGatherPacked`), and the
/// compressor's and indexer's rows as a second (`comp`: the layer compresses). Each gather starts with what it sends
/// (`seqGatherStart`) and crosses while the next projection runs.
fn seqQkvPacked(sc: *Scope, m: *Dsv41Model, li: usize, sp: *const Spans, periods: A, h: A, r: seq_split.Rows, tail: bool, comp: bool) !SeqAttnIn {
    const ly = &m.layers[li];
    const local = try ownedQkvLatent(sc, m, ly, h, sp.L, r, sp.ownRows());
    // The latent goes first: its rows come back side by side and are read in place.
    const proj = try seqPack(sc, r, &.{ local.qr, try kvRow(sc, m, ly, periods, local.kv, try sc.i(ci(sp.p0 + r.start))) });
    var qkv: [2]A = undefined;
    if (sp.underGather()) return seqQkvUnder(sc, m, li, sp, periods, h, r, tail, comp, local.qr, &proj);
    if (!comp and ly.idx == null) {
        try seqGatherPacked(sc, r, sp.L, &proj, &qkv);
        return .{ .pj = try seqHeads(sc, m, ly, periods, qkv[0], qkv[1], sp.p0, tail) };
    }
    const latent = try seqGatherStart(sc, &proj);
    var parts: [2]A = undefined;
    const n = try seqSources(sc, m, li, sp, h, r, comp, &parts);
    const sources = try seqPack(sc, r, parts[0..n]);
    const source_rows = try seqGatherStart(sc, &sources);
    try seqGatherRead(sc, r, sp.L, &proj, latent, &qkv);
    const pj = try seqHeads(sc, m, ly, periods, qkv[0], qkv[1], sp.p0, tail);
    try asyncEvalAll(if (pj.qt.ctx != null) &.{ pj.q, pj.qt } else &.{pj.q});
    var outs: [2]A = undefined;
    try seqGatherRead(sc, r, sp.L, &sources, source_rows, outs[0..n]);
    return .{ .pj = pj, .comp = if (comp) outs[0] else none, .idx_w = if (ly.idx != null) outs[n - 1] else none };
}

/// The rest of `seqQkvPacked` with this rank's own query heads made while the other's rows cross: they need nothing of them. The heads stay two
/// arrays, since a span reads one rank's rows.
fn seqQkvUnder(sc: *Scope, m: *Dsv41Model, li: usize, sp: *const Spans, periods: A, h: A, r: seq_split.Rows, tail: bool, comp: bool, qr: A, proj: *const SeqPack) !SeqAttnIn {
    const ly = &m.layers[li];
    const latent = try seqGatherStart(sc, proj);
    var parts: [2]A = undefined;
    const n = try seqSources(sc, m, li, sp, h, r, comp, &parts);
    const sources = if (n > 0) try seqPack(sc, r, parts[0..n]) else undefined;
    const source_rows = if (n > 0) try seqGatherStart(sc, &sources) else none;
    const rank = m.tp.rank;
    const other = seq_split.Rows.init(sp.L, sp.span, 1 - rank);
    var by_rank: [2]Proj = undefined;
    by_rank[rank] = try seqHeads(sc, m, ly, periods, try sc.slice(qr, 0, 0, r.len()), none, sp.p0 + r.start, tail);
    try commitHeads(&by_rank[rank]);
    var qkv: [2]A = undefined;
    try seqGatherRead(sc, r, sp.L, proj, latent, &qkv);
    by_rank[1 - rank] = try seqHeads(sc, m, ly, periods, try sc.slice(qkv[0], 0, other.start, other.end), none, sp.p0 + other.start, tail);
    try commitHeads(&by_rank[1 - rank]);
    if (forms.swapped == .heads) std.mem.swap(Proj, &by_rank[0], &by_rank[1]);
    var outs: [2]A = undefined;
    if (n > 0) try seqGatherRead(sc, r, sp.L, &sources, source_rows, outs[0..n]);
    return .{
        .pj = .{ .q = none, .kv = qkv[1], .qr = qkv[0] },
        .comp = if (comp) outs[0] else none,
        .idx_w = if (ly.idx != null) outs[n - 1] else none,
        .by_rank = by_rank,
        .cut = r.width,
    };
}

fn commitHeads(pj: *const Proj) !void {
    try asyncEvalAll(if (pj.qt.ctx != null) &.{ pj.q, pj.qt } else &.{pj.q});
}

pub fn halfQkv(sc: *Scope, m: *Dsv41Model, li: usize, sp: *const Spans, h: A, r: seq_split.Rows, tail: bool) !SeqAttnIn {
    const ly = &m.layers[li];
    const periods = ropeFor(m, li).fwd;
    const local = try ownedQkvLatent(sc, m, ly, h, sp.L, r, sp.ownRows());
    const kv = try kvRow(sc, m, ly, periods, local.kv, try sc.i(ci(sp.p0 + r.start)));
    var qkv: [2]A = undefined;
    try halfGather(sc, sp, r, &.{ local.qr, kv }, &qkv);
    var parts: [2]A = undefined;
    var outs: [2]A = undefined;
    const n = try seqSources(sc, m, li, sp, h, r, ly.comp != null, &parts);
    if (n != 0) try halfGather(sc, sp, r, parts[0..n], outs[0..n]);
    return .{
        .pj = try seqHeads(sc, m, ly, periods, qkv[0], qkv[1], sp.p0, tail),
        .comp = if (ly.comp != null) outs[0] else none,
        .idx_w = if (ly.idx != null) outs[n - 1] else none,
    };
}

/// `qkvRows`' rows at `pos` roped (the window row normed and fp8 round-tripped too).
pub fn ropeProj(sc: *Scope, m: *Dsv41Model, ly: *const Layer, periods: A, rows: Proj, pos: A) !Proj {
    return .{ .q = try ropeTail(sc, m, rows.q, periods, pos, 1.0), .kv = try kvRow(sc, m, ly, periods, rows.kv, pos), .qr = rows.qr };
}

/// The projected window row `kv` normed, roped and fp8 round-tripped.
pub fn kvRow(sc: *Scope, m: *Dsv41Model, ly: *const Layer, periods: A, kv: A, pos: A) !A {
    return kvRowOn(sc, m, m.kv_row_kernel, ly, periods, kv, pos);
}

/// `kvRow` on `kern`: `m.kv_row_kernel` with `pos` the first row's position, or `batch.Kernels.kv_row` with one a row.
pub fn kvRowOn(sc: *Scope, m: *const Dsv41Model, kern: mlx.mlx_fast_metal_kernel, ly: *const Layer, periods: A, kv: A, pos: A) !A {
    const L = dim(kv, 0);
    const D = dim(kv, 1);
    if (@import("builtin").is_test) if (dkern.stand_in) |make| return sc.keep(try make(&.{ kv, ly.kv_norm, periods, pos }, "window rows", &.{ ci(L), ci(D) }, mlx.mlx_array_dtype(kv), sc.s));
    const eps = try sc.keep(mlx.mlx_array_new_data(&[_]f32{m.cfg.rms_norm_eps}, &[_]c_int{1}, 1, .float32));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(D) }, 2, mlx.mlx_array_dtype(kv)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(D), ci(L), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(D), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RD", @intCast(m.cfg.dsv4_rope_head_dim)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", mlx.mlx_array_dtype(kv)));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ kv, ly.kv_norm, periods, pos, eps }, 5);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

/// Attention heads `o` [L, H, hd] at `pos` back to the stream: the inverse
/// rope, the grouped `wo_a`, then `wo_b`.
pub fn attnOut(sc: *Scope, m: *Dsv41Model, ly: *const Layer, inv: A, o: A, pos: A) !A {
    return attnOutRoped(sc, m, ly, try ropeTail(sc, m, o, inv, pos, 1.0));
}

/// `attnOut` of heads already inverse-roped.
pub fn attnOutRoped(sc: *Scope, m: *Dsv41Model, ly: *const Layer, r: A) !A {
    const L = dim(r, 0);
    // Under the tensor split a rank holds whole groups.
    const og = dim(ly.wo_a.w, 0);
    const heads = try sc.transpose(try sc.reshape(r, &.{ ci(L), ci(og), -1 }), &.{ 1, 0, 2 }); // [og, L, in]
    if (m.batch.wide_proj) |k| if (try k.apply(sc, &ly.wo_a, heads)) |y| {
        const oa = try sc.astype(try regroupRows(sc, &.{y}, false), m.act);
        return try k.apply(sc, &ly.wo_b, oa) orelse ly.wo_b.apply(sc, oa);
    };
    return ly.wo_b.apply(sc, try attnOutA(sc, m, ly, heads, null, false));
}

/// The grouped `wo_a` of heads already grouped and inverse-roped `[og, L, in]`: `[L, og * o_lora]` in `m.act`.
pub fn attnOutA(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, ob: A, dense_wo_a: ?A, words: bool) !A {
    return sc.astype(try regroupRows(sc, &.{try attnOutGrouped(sc, ly, ob, dense_wo_a)}, words), m.act);
}

/// Group-major projections for `regroupRows`. With column bands the leading axis enumerates group then band.
fn attnOutGrouped(sc: *Scope, ly: *const Layer, ob: A, dense_wo_a: ?A) !A {
    const wd = dense_wo_a orelse if (ly.wo_a.s.ctx == null) ly.wo_a.w else if (dim(ob, 1) >= DENSE_ROWS) try ly.wo_a.dense(sc, mlx.mlx_array_dtype(ob)) else none;
    if (dense_wo_a != null and mlx.mlx_array_dtype(ob) == .bfloat16 and mlx.mlx_array_dtype(wd) == .bfloat16) {
        const g = dim(ob, 0);
        const rows = dim(ob, 1);
        const k = dim(ob, 2);
        const n = dim(wd, 1);
        const bands = wbands.count(g, rows, n, k);
        if (bands > 1) {
            // Each band has its own outputs and the entire K. The existing regroup copy flattens group and band in order.
            const w = try sc.reshape(wd, &.{ ci(g), ci(bands), ci(n / bands), ci(k) });
            const y = try sc.matmul(try sc.expand(ob, 1), try sc.transpose(w, &.{ 0, 1, 3, 2 }));
            ggemm.note("woa4", rows, n, k);
            return sc.reshape(y, &.{ ci(g * bands), ci(rows), ci(n / bands) });
        }
    }
    if (wd.ctx != null) return sc.matmul(ob, try sc.transpose(wd, &.{ 0, 2, 1 }));
    var ro = mlx.mlx_array_new();
    return sc.res(mlx.mlx_quantized_matmul(&ro, ob, ly.wo_a.w, ly.wo_a.s, ly.wo_a.b, true, mlx.mlx_optional_int.some(@intCast(ly.wo_a.qp.group_size)), mlx.mlx_optional_int.some(@intCast(ly.wo_a.qp.bits)), ly.wo_a.qp.mode.cstr(), sc.s), &ro);
}

/// woa_piece.zig: the weight a split layer's full pieces run their grouped `wo_a` launch on, the one each span's matmul
/// reads (`attnOutGrouped`: the chunk's dense `wo_a`, or a dense one as loaded); null where a span keeps its matmul (a
/// quantized one under `DENSE_ROWS`, a type or shape the launch does not take).
fn woaPieceWeight(m: *const Dsv41Model, ly: *const Layer, dense_woa: ?A, span: usize) ?A {
    if (m.act != .bfloat16) return null;
    const w = dense_woa orelse if (ly.wo_a.s.ctx == null) ly.wo_a.w else return null;
    return if (wpiece.serves(w, span, wpiece.tile) and dim(w, 0) == m.cfg.dsv4_o_groups) w else null;
}

/// The most spans one piece of a split layer's attention sum holds, four of each rank's half.
const max_piece_spans = 8;

/// Grouped `wo_a` outputs `parts` (`attnOutGrouped`: `[og, rows_k, n]` each, at most `max_piece_spans`) as the rows
/// `wo_b` reads, `[rows, og * n]`, the parts' rows in order: one copy. MLX's copy moves one element a GPU thread, so
/// with `words` 16-bit parts go as 64-bit words: the same bytes, a quarter of the threads.
pub fn regroupRows(sc: *Scope, parts: []const A, words: bool) !A {
    const dt = mlx.mlx_array_dtype(parts[0]);
    const as_words = words and (dt == .bfloat16 or dt == .float16) and dim(parts[0], -1) % 4 == 0;
    if (parts.len == 1 and !as_words) return sc.reshape(try sc.transpose(parts[0], &.{ 1, 0, 2 }), &.{ ci(dim(parts[0], 1)), -1 });
    var rows: usize = 0;
    var ts: [max_piece_spans]A = undefined;
    for (parts, ts[0..parts.len]) |p, *t| {
        rows += dim(p, 1);
        t.* = try sc.transpose(if (as_words) try sc.view(p, .uint64) else p, &.{ 1, 0, 2 });
    }
    const joined = try sc.reshape(try sc.concat(ts[0..parts.len], 0), &.{ ci(rows), -1 });
    return if (as_words) sc.view(joined, dt) else joined;
}

/// `x` [L, K] f32 through the dense linear `l` in f32: decode rows read `l`
/// as stored (`DENSE_F32X_SOURCE`); wider inputs widen it (MLX promotes).
pub fn denseF32x(sc: *Scope, m: *const Dsv41Model, l: *const Lin, x: A) !A {
    if (dim(x, 0) > region_rows or !denseF32xServes(l, x)) return l.apply(sc, x);
    return denseF32xRows(sc, m, l, x);
}

/// Whether `denseF32x`'s kernel takes `l` over x's rows, at any row count.
pub fn denseF32xServes(l: *const Lin, x: A) bool {
    return l.s.ctx == null and mlx.mlx_array_dtype(l.w) != .float32 and dim(x, 1) % 128 == 0 and dim(l.w, 0) % dense_f32x_rps == 0;
}

/// `denseF32x`'s kernel over every row of x (`denseF32xServes`): a simdgroup a (row, `dense_f32x_rps` outputs), so a
/// row's words do not depend on the rows beside it.
pub fn denseF32xRows(sc: *Scope, m: *const Dsv41Model, l: *const Lin, x: A) !A {
    const L = dim(x, 0);
    const N = dim(l.w, 0);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(N) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, ci(N / dense_f32x_rps), ci(L)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RPS", dense_f32x_rps));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ x, l.w }, 2);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, m.dense_f32x_kernel, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

/// A KV source's compressor: pools each completed group of `ratio` tokens
/// into one latent (softmax gate in f32 above ratio 1), publishes index keys
/// from the latent before rope when this layer owns them, then ropes the
/// latent at its group's first position and stores it fp4-simulated.
pub fn compress(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, cw: *const Comp, x: A, p0: usize) !void {
    return compressFrom(sc, m, st, li, cw, try compressorProjection(sc, m, li, cw, x), p0);
}

fn compressorProjection(sc: *Scope, m: *Dsv41Model, li: usize, cw: *const Comp, x: A) !A {
    // Pooling runs in f32, weights included (the reference promotes them).
    return if (m.layers[li].ratio == 1) try cw.wkv.apply(sc, x) else try denseF32x(sc, m, &cw.wkv, try sc.astype(x, .float32));
}

/// `compressFrom` on the fused pool step (`decode/idx_score.zig`); false (nothing moved) where it declines.
fn compressFused(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, proj: A, p0: usize) !bool {
    const ls = &st.layers[li];
    const p = (try dkern.idx_score.pool(sc, m, &m.dec.idx_score, li, proj, ls.pend_kv, ls.pend_gate, p0)) orelse return false;
    if (st.cut) |*x| try x.mark(sc, li, m.layers[li].ratio, proj, p0);
    if (m.layers[li].ratio > 1) {
        if (ls.pend_kv.ctx != null) _ = mlx.mlx_array_free(ls.pend_kv);
        if (ls.pend_gate.ctx != null) _ = mlx.mlx_array_free(ls.pend_gate);
        ls.pend_kv = if (p.pend_kv.ctx != null) sc.out(p.pend_kv) else none;
        ls.pend_gate = if (p.pend_gate.ctx != null) sc.out(p.pend_gate) else none;
    }
    if (p.idx_k.ctx != null) try ls.idx_k.?.append(p.idx_k, sc.s);
    if (p.comp.ctx != null) try ls.comp.?.append(p.comp, sc.s);
    return true;
}

/// The partition MLX's split takes for every span of `x` (`lens`: each span's rows, in order) through layer `li`'s
/// ratio-2 compressor, whose kv and gate rows the loader joined in `wkv` (`poolLin`, plain bf16); null: the chain. A
/// span of `region_rows` or fewer takes `denseF32x`'s own kernel.
fn compPart(m: *const Dsv41Model, li: usize, x: A, lens: []const usize) ?u32 {
    const ly = &m.layers[li];
    if (ly.ratio <= 1 or ly.comp == null) return null;
    const cw = &ly.comp.?;
    if (cw.wkv.s.ctx != null or !csplit.shapeServes(x, cw.wkv.w)) return null;
    const n: u32 = @intCast(dim(cw.wkv.w, 0));
    const k: u32 = @intCast(dim(x, 1));
    var part: ?u32 = null;
    for (lens) |rows| {
        if (rows <= region_rows) return null;
        const p = csplit.partSize(m.comp_ultra, @intCast(rows), n, k) orelse return null;
        if (part != null and part.? != p) return null;
        part = p;
    }
    return part;
}

/// A GPU whose architecture ends in `d` (MLX's own test: `get_architecture().back()`).
pub fn gpuUltra() bool {
    var buf: [64]u8 = undefined;
    const arch = device.gpuArchitecture(&buf) orelse return false;
    return arch[arch.len - 1] == 'd';
}

/// Pooling pairs fixes the f32 addition order. Keep the span call for an open group or a short tail.
fn compressorRunRows(rows: usize, span: usize, ratio: usize, pos: usize) usize {
    if (span == 0 or (ratio != 1 and ratio != 2) or span % ratio != 0 or pos % ratio != 0 or rows / span < 2) return 0;
    return rows - rows % span;
}

/// The gathered projection has every row in order before any span reads its cache prefix.
fn compressSpans(m: *Dsv41Model, st: *State, li: usize, proj: A, p0: usize, span: usize) !void {
    const ly = &m.layers[li];
    const rows = dim(proj, 0);
    const run = if (st.layers[li].pend_kv.ctx == null)
        compressorRunRows(rows, span, ly.ratio, p0)
    else
        0;
    var lo: usize = 0;
    while (lo < rows) {
        const hi = if (lo < run) run else @min(rows, lo + span);
        var sc = Scope.init(st.gpa, m.s);
        defer sc.deinit();
        try compressProjected(&sc, m, st, li, &ly.comp.?, try sc.slice(proj, 0, lo, hi), p0 + lo, span);
        lo = hi;
    }
}

/// `compress` from the rows' projection `proj`: `[L, head_dim]` at ratio 1, the kv then gate rows `[L, 2 head_dim]` f32
/// above it.
fn compressFrom(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, cw: *const Comp, proj: A, p0: usize) !void {
    return compressProjected(sc, m, st, li, cw, proj, p0, dim(proj, 0));
}

/// Pool and append the run together. The key projection keeps the GEMM width of each original span.
fn compressProjected(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, cw: *const Comp, proj: A, p0: usize, span: usize) !void {
    const c = &m.cfg;
    const ly = &m.layers[li];
    const ls = &st.layers[li];
    const r: usize = ly.ratio;
    if (st.cut) |*x| try x.mark(sc, li, r, proj, p0);
    var latent = none;
    if (r == 1) {
        latent = try sc.rms(proj, cw.norm, c.rms_norm_eps);
    } else {
        const hd = c.head_dim;
        const kvg = proj;
        var kv = try sc.slice(kvg, -1, 0, hd);
        var gate = try sc.slice(kvg, -1, hd, 2 * hd);
        if (ls.pend_kv.ctx != null) {
            kv = try sc.concat(&.{ ls.pend_kv, kv }, 0);
            gate = try sc.concat(&.{ ls.pend_gate, gate }, 0);
        }
        const total = dim(kv, 0);
        const g = total / r;
        const full = g * r;
        const new_kv = if (full < total) sc.out(try sc.slice(kv, 0, full, total)) else none;
        const new_gate = if (full < total) sc.out(try sc.slice(gate, 0, full, total)) else none;
        if (ls.pend_kv.ctx != null) _ = mlx.mlx_array_free(ls.pend_kv);
        if (ls.pend_gate.ctx != null) _ = mlx.mlx_array_free(ls.pend_gate);
        ls.pend_kv = new_kv;
        ls.pend_gate = new_gate;
        if (g == 0) return;
        const kg = try sc.reshape(try sc.slice(kv, 0, 0, full), &.{ ci(g), ci(r), ci(hd) });
        const gg = try sc.reshape(try sc.slice(gate, 0, 0, full), &.{ ci(g), ci(r), ci(hd) });
        const pooled = try sc.sum(try sc.mul(kg, try sc.softmax(gg, 1)), 1, false);
        latent = try sc.rms(try sc.astype(pooled, m.act), cw.norm, c.rms_norm_eps);
    }
    const g0 = p0 / r;
    if (ly.idx) |*iw| if (iw.wk) |*wk| {
        const keys = if (dim(proj, 0) <= span) try rowLinear(sc, wk, latent) else blk: {
            const groups = span / r;
            const parts = try sc.a.alloc(A, dim(proj, 0) / span);
            defer sc.a.free(parts);
            for (parts, 0..) |*part, i| part.* = try rowLinear(sc, wk, try sc.slice(latent, 0, i * groups, (i + 1) * groups));
            break :blk try sc.concat(parts, 0);
        };
        var k = try sc.rms(keys, iw.k_norm, c.rms_norm_eps);
        k = try ropeQat(sc, m, k, m.rope_yarn.fwd, try sc.i(ci(g0)), @floatFromInt(r), .fp4_ue8m0, null);
        try ls.idx_k.?.append(k, sc.s);
    };
    const rot = try ropeQat(sc, m, latent, m.rope_yarn.fwd, try sc.i(ci(g0)), @floatFromInt(r), .fp4_e4m3, null);
    try ls.comp.?.append(rot, sc.s);
}

/// The `k` largest scores of each row as int32 indices (ascending, ties to
/// the lower index); `Scope.topk` off the GPU.
pub fn topkRows(sc: *Scope, m: *const Dsv41Model, x: A, k: usize) !A {
    if (mlx.mlx_array_ndim(x) != 2) return sc.astype(try sc.topk(x, k), .int32);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(dim(x, 0)), ci(k) }, 2, .int32));
    const tg = ci(m.topk_tg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tg, ci(dim(x, 0)), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TG", tg));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", ci(k)));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{try sc.astype(x, .float32)}, 1);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, m.topk_kernel, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

fn indexHeads(sc: *Scope, m: *Dsv41Model, iw: *const Idx, qr: A, p0: usize) !A {
    const c = &m.cfg;
    const L = dim(qr, 0);
    return ropeQat(sc, m, try sc.reshape(try iw.wq_b.apply(sc, qr), &.{ ci(L), ci(c.dsv4_index_n_heads), ci(c.dsv4_index_head_dim) }), m.rope_yarn.fwd, try sc.i(ci(p0)), 1.0, .fp4_ue8m0, .float32);
}
/// The widest call the indexer's linears give the gemv twin: the widths its `served` table has a launch for.
const dec_twin_rows: usize = 6;
/// `l`, a plain half-type linear (the indexer's head weights `weights_proj` over the step's rows, the KV
/// sources' index keys `wk` over the groups the step completes), over 2..`dec_twin_rows` rows on the batched
/// gemv twin, each row MLX's one-row words (MLX itself: gemv for one row, gemv_wide for 2..15, its GEMM past them). One row, wider calls, and where the twin declines: `l.apply` (one
/// row: MLX's gemv).
fn rowLinear(sc: *Scope, l: *const Lin, x: A) !A {
    const rows = dim(x, 0);
    if (l.s.ctx == null and rows >= 2 and rows <= dec_twin_rows) if (try gtwin.linear(sc.s, x, l.w)) |y| return try sc.keep(y);
    return l.apply(sc, x);
}

/// The top-`index_topk` compressed entries each query keeps (-1: none), scored against the latest index-key owner's
/// keys, from the rows' roped, round-tripped index queries `q` [L, heads, dim] f32 and head weights `w` [L, heads]. The
/// candidate source also publishes its pinned top blocks: later index sources score only inside them.
fn indexerQ(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, w: A, q: A, p0: usize, sh: *Shared) !A {
    const nb = (p0 + dim(q, 0)) / m.ratio(li);
    return indexerRows(sc, m, st, li, w, q, p0, nb, nb, sh);
}

/// `indexerQ` over a run of a span's rows at [p0, p0 + L): `nb` is the groups the span's last row sees, so the rows
/// score the span's keys and keep the span's picks a row. Every step is row by row, so a part of a span gets the picks
/// its rows get in the whole span's call (`idxSplitGroup`); `sh.cand` is then those rows'. `width` keys are scored
/// (`idxWidth`): no row sees one past `nb`, so those score -inf and no pick moves.
fn indexerRows(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, w: A, q: A, p0: usize, nb: usize, width: usize, sh: *Shared) !A {
    const c = &m.cfg;
    const L = dim(q, 0);
    const r: usize = m.ratio(li);
    const ih = c.dsv4_index_n_heads;
    const ihd = c.dsv4_index_head_dim;
    const owner = m.latest(li, Dsv41Model.isOwner);
    const keys = try sc.keep(try st.layers[owner].idx_k.?.view(width, sc.s));
    if (try indexerFused(sc, m, li, w, q, keys, p0, r, sh)) |picks| return picks;
    const wscale = 1.0 / @sqrt(@as(f32, @floatFromInt(ihd))) / @sqrt(@as(f32, @floatFromInt(ih)));
    const lens_h = try sc.a.alloc(i32, L);
    defer sc.a.free(lens_h);
    for (lens_h, 0..) |*v, l| v.* = @intCast((p0 + l + 1) / r);
    const lens_i = try sc.ints(lens_h, &.{ ci(L), 1 });
    const ninf = try sc.f(-std.math.inf(f32));

    const cand_src = c.dsv41_candidate_source;
    const bs: usize = c.dsv41_candidate_block_size;
    const n_blocks = (nb + bs - 1) / bs;
    const kb: usize = c.dsv41_candidate_topk_blocks;
    const k = @min(@as(usize, c.dsv4_index_topk), nb);

    // Later index layers with compact int32 candidate block IDs score only the candidate blocks directly.
    if (cand_src >= 0 and li > @as(usize, @intCast(cand_src)) and sh.cand.ctx != null and mlx.mlx_array_dtype(sh.cand) == .int32) {
        if (mlx.getShape(sh.cand).len != 2 or dim(sh.cand, 0) != L) return error.Dsv41CandidateIds;
        const ckb = dim(sh.cand, 1);
        if (!useIndexNaxWideGather(q, keys, bs, ckb)) return error.Dsv41CandidateIds;
        const g_scores = try indexScoresWideGatherNax(sc, m, q, keys, w, wscale, p0, r, sh.cand, bs);
        const local_idx = try topkRows(sc, m, g_scores, @min(k, dim(g_scores, 1)));
        const bs_i = try sc.i(ci(bs));
        const blk_slot = try sc.op2(mlx.mlx_floor_divide, local_idx, bs_i);
        const off = try sc.sub(local_idx, try sc.mul(blk_slot, bs_i));
        const blk = try sc.takeAlong(sh.cand, blk_slot, -1);
        const raw = try sc.add(try sc.mul(blk, bs_i), off);
        const valid = try sc.op2(mlx.mlx_logical_and, try sc.op2(mlx.mlx_greater_equal, blk, try sc.i(0)), try sc.op2(mlx.mlx_less, raw, lens_i));
        return sc.where(valid, raw, try sc.i(-1));
    }

    // A query sees the groups that end at or before it.
    var kc: ?IdxCodes = null;
    var qc: ?IdxCodes = null;
    var q_in = q;
    // Codes made before a later append do not cover its keys.
    if (sh.idx8) |plan| if (plan.keys.n >= width and useIndexNaxWide(q, keys)) {
        const counted = plan.launches % idx_tally_every == 0;
        plan.launches += 1;
        if (plan.share.use8 or counted) {
            qc = try codeVectors(sc, m, q, true, plan.keys.balance);
            q_in = qc.?.x;
        }
        if (counted) plan.tally(qc.?);
        if (plan.share.use8) kc = .{ .c = try sc.slice(plan.keys.c, 0, 0, width), .e = try sc.slice(plan.keys.e, 0, 0, width), .n = width, .balance = plan.keys.balance };
    };
    const after: ?A = if (sh.idx_chain) |last| (if (last.ctx != null) last.* else null) else null;
    var scores = try indexScoresCoded(sc, m, q_in, keys, kc, qc, after, w, wscale, p0, r); // [L, width]
    if (sh.idx_chain) |last| last.* = scores;
    if (cand_src >= 0 and li == @as(usize, @intCast(cand_src)) and n_blocks <= kb) {
        // Every block is kept; the ones it would mask are all -inf in the later sources too (same ratio).
        sh.cand = none;
    } else if (cand_src >= 0 and li == @as(usize, @intCast(cand_src))) {
        var padded = scores;
        if (n_blocks * bs > nb) padded = try sc.concat(&.{ scores, try sc.broadcast(ninf, &.{ ci(L), ci(n_blocks * bs - nb) }) }, -1);
        var blocks = try sc.max(try sc.reshape(padded, &.{ ci(L), ci(n_blocks), ci(bs) }), -1, false);
        // The block holding the query's newest group is only partly full: pin it.
        const last = try sc.op1(mlx.mlx_floor, try sc.div(try sc.astype(try sc.sub(lens_i, try sc.i(1)), .float32), try sc.f(@floatFromInt(bs))));
        const bidx = try sc.reshape(try sc.arange(0, n_blocks), &.{ 1, ci(n_blocks) });
        blocks = try sc.where(try sc.op2(mlx.mlx_equal, try sc.astype(bidx, .float32), last), try sc.f(std.math.inf(f32)), blocks);
        const chosen = try topkRows(sc, m, blocks, kb);
        const reach = try sc.op2(mlx.mlx_greater, try sc.takeAlong(blocks, chosen, -1), ninf);
        if (useIndexNaxWideGather(q, keys, bs, kb) and igroup.gatherWideOn(nb, bs, kb, c.dsv4_index_topk)) {
            sh.cand = try sc.where(reach, chosen, try sc.i(-1));
        } else {
            var o = mlx.mlx_array_new();
            sh.cand = try sc.res(mlx.mlx_put_along_axis(&o, try sc.zeros(&.{ ci(L), ci(n_blocks) }, .bool_), chosen, reach, -1, sc.s), &o);
        }
    } else if (cand_src >= 0 and li > @as(usize, @intCast(cand_src)) and sh.cand.ctx != null) {
        if (mlx.mlx_array_dtype(sh.cand) != .bool_) return error.Dsv41CandidateIds;
        var o = mlx.mlx_array_new();
        const rep = try sc.res(mlx.mlx_repeat_axis(&o, sh.cand, ci(bs), -1, sc.s), &o);
        scores = try sc.where(try sc.slice(rep, -1, 0, nb), scores, ninf);
    }
    if (try blockPicks(sc, m, li, scores, p0, r, k)) |picks| return picks;
    const idx = try topkRows(sc, m, scores, k);
    // Every pick is a group the query sees once all of the chunk's rows see all nb groups.
    return if (lens_h[0] == nb) idx else sc.where(try sc.op2(mlx.mlx_less, idx, lens_i), idx, try sc.i(-1));
}

/// Whether a wide call of `rows` rows at layer `li`, keeping `k` picks a row, takes them from `blockPicks`: on a
/// tensor pair, a layer before the candidate source (its scores are neither cut to blocks nor masked) whose rows keep
/// every pick.
fn blockPicksOn(m: *const Dsv41Model, li: usize, rows: usize, k: usize) bool {
    const src = m.cfg.dsv41_candidate_source;
    return rows > region_rows and k == m.cfg.dsv4_index_topk and (src < 0 or li < @as(usize, @intCast(src)));
}

/// A wide call's picks from its scores `[L, width]` on the decode top-k's block pipeline (`dkern.topk.selectWide`),
/// one read of a score where `topkRows` makes six. The ids are `topkRows` and its mask's: the pipeline drops a block
/// whose scores are all -inf, and every key a row sees scores above -inf. Null: `topkRows`.
fn blockPicks(sc: *Scope, m: *const Dsv41Model, li: usize, scores: A, p0: usize, r: usize, k: usize) !?A {
    if (!blockPicksOn(m, li, dim(scores, 0), k)) return null;
    return dkern.topk.selectWide(sc, m, &m.dec.topk, scores, p0, r);
}

var idx_short_logged = false;

/// `indexerQ` on the fused score and top-k kernels; null (nothing moved) where they decline. The candidate source's
/// blocks then travel as ids `[L, kb]` i32, which only this path reads (the chain's are a bool mask).
fn indexerFused(sc: *Scope, m: *Dsv41Model, li: usize, w: A, q: A, keys: A, p0: usize, r: usize, sh: *Shared) !?A {
    const src = m.cfg.dsv41_candidate_source;
    const made = src >= 0 and li == @as(usize, @intCast(src));
    const cand = if (src >= 0 and li > @as(usize, @intCast(src))) sh.cand else none;
    if (cand.ctx != null and mlx.mlx_array_dtype(cand) != .int32) return null;
    // Where every key the rows reach is a pick, the picks are their reach whatever the scores; the queries
    // and weights are then never evaluated.
    if (cand.ctx == null and dkern.idx_score.serves(q, w, keys, r)) {
        if (try dkern.topk.reachPicks(sc, dkern.topk.Geom.of(m), &m.dec.topk, dim(q, 0), dim(keys, 0), p0, r)) |picks| {
            if (made) sh.cand = none;
            if (!idx_short_logged) {
                idx_short_logged = true;
                log.info("[idx-short] engaged layer={d} rows={d} keys={d}\n", .{ li, dim(q, 0), dim(keys, 0) });
            }
            return picks;
        }
    }
    const scores = (try dkern.idx_score.scores(sc, &m.dec.idx_score, q, w, keys, p0, r, if (cand.ctx != null) cand else null)) orelse return null;
    const out = (try dkern.topk.select(sc, m, &m.dec.topk, .{ .scores = scores, .cand = cand, .p0 = p0, .ratio = r, .made = made })) orelse
        return if (cand.ctx != null) error.Dsv41CandidateIds else null;
    if (made) sh.cand = out.cand;
    return out.picks;
}

/// The keys a split span's scores are made over: on a tensor pair its padded count (`igroup.padKeys`) within the keys
/// layer `li`'s key cache holds, so a chunk's spans reuse the pool's score buffers; else `nb`. A layer that makes or
/// reads candidate blocks cuts its scores by `nb`, so it keeps `nb`.
fn idxWidth(m: *const Dsv41Model, st: *const State, li: usize, nb: usize) usize {
    const src = m.cfg.dsv41_candidate_source;
    if ((src >= 0 and li >= @as(usize, @intCast(src)))) return nb;
    return igroup.padKeys(nb, st.layers[m.latest(li, Dsv41Model.isOwner)].idx_k.?.used);
}

/// Project the span at its original width, then score this rank's rows so the query GEMM keeps its K reduction.
/// One gather restores every span's picks in row order. Candidate blocks stay local for the same rows at later layers.
/// Returns this rank's picks before the gather (caller frees; none where no span is scored in parts).
fn idxSplitGroup(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, sp: *const Spans, li: usize, k0: usize, k1: usize, h: A, qr: A, weights: A, plan: ?*IdxPlan, done: []bool) !A {
    const t = m.tp;
    const iw = &m.layers[li].idx.?;
    const r = m.ratio(li);
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const mine = try gpa.alloc(A, k1 - k0);
    defer gpa.free(mine);
    const parts = try gpa.alloc(usize, k1 - k0);
    defer gpa.free(parts);
    var n: usize = 0;
    var total: usize = 0;
    // The scores of the group's last launch, kept in `sc` (`Shared.idx_chain`).
    var chain: A = none;
    for (k0..k1, parts) |j, *part| {
        const lo, const hi = sp.bounds(j);
        const nb = (sp.p0 + hi) / r;
        part.* = igroup.partRows(hi - lo, nb, m.cfg.dsv4_index_topk, t.size);
        if (part.* == 0) continue;
        const p0 = sp.p0 + lo;
        const a = t.rank * part.*;
        const b = a + part.*;
        const q = try indexHeads(&sc, m, iw, try sc.slice(qr, 0, lo, hi), p0);
        const w = if (weights.ctx != null) try sc.slice(weights, 0, lo, hi) else try rowLinear(&sc, &iw.weights_proj, try sc.slice(h, 0, lo, hi));
        var sh: Shared = .{ .cand = sp.cands[j], .idx8 = plan, .idx_chain = &chain };
        mine[n] = try indexerRows(&sc, m, st, li, try sc.slice(w, 0, a, b), try sc.slice(q, 0, a, b), p0 + a, nb, idxWidth(m, st, li, nb), &sh);
        hold(&sp.cands[j], sh.cand);
        n += 1;
        total += part.*;
    }
    if (n == 0) return none;
    // The gather stacks the ranks' rows in rank order, and rank i's rows of a span are its rows [i * part, (i + 1) * part).
    const local = try sc.concat(mine[0..n], 0);
    const picks = try tpGather(&sc, local);
    const by_rank = try sc.reshape(if (sp.half != null) try halfHop(&sc, picks) else picks, &.{ ci(t.size), ci(total), -1 });
    var off: usize = 0;
    for (k0..k1, parts) |j, part| {
        if (part == 0) continue;
        hold(&sp.topks[j], try sc.reshape(try sc.slice(by_rank, 1, off, off + part), &.{ ci(t.size * part), -1 }));
        done[j] = true;
        off += part;
    }
    return sc.out(local);
}

// ── MoE ──────────────────────────────────────────────────────────────────

pub fn gatherMm(sc: *Scope, x: A, b: *const Bank, lhs: A, idx: A, sorted: bool) !A {
    var o = mlx.mlx_array_new();
    if (b.s.ctx == null) return sc.res(mlx.mlx_gather_mm(&o, x, try sc.transpose(b.w, &.{ 0, 2, 1 }), lhs, idx, sorted, sc.s), &o);
    return sc.res(mlx.mlx_gather_qmm(&o, x, b.w, b.s, b.b, lhs, idx, true, mlx.mlx_optional_int.some(@intCast(b.qp.group_size)), mlx.mlx_optional_int.some(@intCast(b.qp.bits)), b.qp.mode.cstr(), .{ .ctx = null }, sorted, sc.s), &o);
}

pub fn gateUp(sc: *Scope, e: *const Experts, x: A, lhs: A, idx: A, sorted: bool) ![2]A {
    const gu = e.gu orelse return .{ try gatherMm(sc, x, &e.gate, lhs, idx, sorted), try gatherMm(sc, x, &e.up, lhs, idx, sorted) };
    const y = try gatherMm(sc, x, &gu, lhs, idx, sorted);
    const n = dim(y, -1) / 2;
    return .{ try sc.slice(y, -1, 0, n), try sc.slice(y, -1, n, 2 * n) };
}

pub const MOE_GU_INS = [_][*:0]const u8{ "x", "w", "scales", "biases", "sw", "sscales", "sbiases", "inds", "wts", "lim" };
pub const MOE_DN_INS = [_][*:0]const u8{ "x", "w", "scales", "biases", "sw", "sscales", "sbiases", "inds", "res", "post", "comb" };

pub fn routed(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A, idx: A, wts: A) !A {
    const L = dim(x, 0);
    const k = dim(idx, 1);
    const d = dim(x, 1);
    const limit = m.cfg.dsv4_swiglu_limit;
    const e = &ly.experts;
    const uidx = try sc.astype(idx, .uint32);
    const xe = try sc.reshape(x, &.{ ci(L), 1, 1, ci(d) });
    const one = L == 1 and m.lhs_gu.ctx != null and k == dim(m.lhs_gu, 1);
    const gt, const up = try gateUp(sc, e, xe, if (one) m.lhs_gu else none, uidx, false); // [L, k, 1, inter] each
    const act = try sc.astype(try sc.mul(try clampedSwiglu(sc, gt, up, limit), try sc.reshape(wts, &.{ ci(L), ci(k), 1, 1 })), m.act);
    const dn = try gatherMm(sc, act, &e.down, if (one) m.lhs_dn else none, uidx, false); // [L, k, 1, d]
    return sc.sum(try sc.astype(try sc.reshape(dn, &.{ ci(L), ci(k), ci(d) }), .float32), 1, false);
}

/// A prompt's `L k` routed pairs sorted by expert, so each bank streams once: `x3` the rows `[L, 1, d]`, `rows` each
/// pair's row, `sidx` its expert, `w_sorted` its weight, `inv` the router's order of the sorted pairs.
const Sorted = csort.Sorted;

pub fn sortRoutes(sc: *Scope, x: A, idx: A, wts: A) !Sorted {
    const L = dim(x, 0);
    const k = dim(idx, 1);
    const n = L * k;
    const flat = try sc.reshape(try sc.astype(idx, .uint32), &.{ci(n)});
    var oo = mlx.mlx_array_new();
    const order = try sc.res(mlx.mlx_argsort_axis(&oo, flat, 0, sc.s), &oo);
    var oi = mlx.mlx_array_new();
    const inv = try sc.res(mlx.mlx_argsort_axis(&oi, order, 0, sc.s), &oi);
    return .{
        .x3 = try sc.reshape(x, &.{ ci(L), 1, ci(dim(x, 1)) }),
        .rows = try sc.op2(mlx.mlx_floor_divide, order, try sc.u(@intCast(k))),
        .sidx = try sc.take(flat, order, 0),
        .w_sorted = try sc.take(try sc.reshape(wts, &.{ci(n)}), order, 0),
        .inv = inv,
        .k = k,
    };
}

/// The fused gate/up bank's weighted products with clamped SwiGLU in one NAX kernel (`[n, 1, inter]`), or null
/// where it does not serve (no fused bank, a limit that is not a whole number, a bank the kernel declines). A tensor
/// pair's FP4 bank takes the f32 epilogue, MLX's f32 ops on the two rounded products; an affine bank the chain's.
fn gateUpPaired(sc: *Scope, m: *const Dsv41Model, e: *const Experts, r: Sorted) !?A {
    const gu = e.gu orelse return null;
    const lim = m.cfg.dsv4_swiglu_limit;
    if (gu.s.ctx == null or lim < 0 or lim != @floor(lim) or !verify_qmm_nax.verifyQmmNaxAvailable()) return null;
    const sigtab = try @import("mlx_serve").blocks.hc.hc_prefill.sigmoidTable(sc.s);
    const fp4 = gu.qp.mode.isFp4();
    if (gu.qp.mode != .affine and !fp4) return null;
    if (try gather_nax.sortedGateUpFused(r.x3, r.rows, gu.w, gu.s, gu.b, r.sidx, r.gate_tiles, sigtab, r.w_sorted, @intFromFloat(lim), if (fp4) .f32 else .chain, gu.qp.bits, gu.qp.group_size, fp4, sc.s)) |y| return try sc.keep(y);
    return null;
}

/// Gate and up as sorted gathers (`sortedBank`), then the clipped SwiGLU x weight kernel: `[n, 1, inter]`.
fn gateUpSplit(sc: *Scope, m: *const Dsv41Model, e: *const Experts, r: Sorted) !A {
    const y = if (e.gu) |*gu| try sortedBank(sc, r.x3, r.rows, gu, r.sidx, r.gate_tiles) else try sc.concat(&.{
        try sortedBank(sc, r.x3, r.rows, &e.gate, r.sidx, r.gate_tiles),
        try sortedBank(sc, r.x3, r.rows, &e.up, r.sidx, r.gate_tiles),
    }, -1);
    const n = dim(r.sidx, 0);
    const inter = dim(y, -1) / 2;
    const lim = try sc.keep(mlx.mlx_array_new_data(&[_]f32{m.cfg.dsv4_swiglu_limit}, &[_]c_int{1}, 1, .float32));
    return flatKernel(sc, m.moe_act_kernel, &.{ try sc.reshape(y, &.{ ci(n), ci(2 * inter) }), r.w_sorted, lim }, &.{ ci(n), 1, ci(inter) }, mlx.mlx_array_dtype(r.x3), n * inter, &.{.{ .name = "N", .v = ci(inter) }});
}

/// The down gathers of the sorted activation `act`, then the unsort + k-sum + shared `sh` add: `[L, d]`.
fn moeDown(sc: *Scope, m: *const Dsv41Model, e: *const Experts, r: Sorted, act: A, sh: A) !A {
    const L = dim(r.x3, 0);
    const d = dim(r.x3, 2);
    const dt = mlx.mlx_array_dtype(r.x3);
    const dn = try sortedBank(sc, act, null, &e.down, r.sidx, r.down_tiles); // [n, 1, d]
    return flatKernel(sc, m.moe_combine_kernel, &.{ try sc.reshape(dn, &.{ ci(L * r.k), ci(d) }), r.inv, try sc.astype(sh, dt) }, &.{ ci(L), ci(d) }, dt, L * d, &.{ .{ .name = "D", .v = ci(d) }, .{ .name = "K", .v = ci(r.k) } });
}

/// Bank `b` over the pairs `idx` sorted by expert, on the NAX gather where it serves. `row_map`: each pair's row of `x`
/// (null: a row a pair).
fn sortedBank(sc: *Scope, x: A, row_map: ?A, b: *const Bank, idx: A, tiles: ?gather_nax.Tiles) !A {
    if (verify_qmm_nax.verifyQmmNaxAvailable() and b.s.ctx != null and (b.qp.mode == .affine or b.qp.mode.isFp4())) {
        const nax = if (row_map) |map|
            try gather_nax.sortedGatherMapped(x, map, b.w, b.s, b.b, idx, tiles, b.qp.bits, b.qp.group_size, b.qp.mode.isFp4(), sc.s)
        else
            try gather_nax.sortedGather(x, b.w, b.s, b.b, idx, tiles, b.qp.bits, b.qp.group_size, b.qp.mode.isFp4(), sc.s);
        if (nax) |y| return sc.keep(y);
    }
    const xs = if (row_map) |map| try sc.take(x, map, 0) else x;
    return gatherMm(sc, xs, b, none, idx, true);
}

pub const Tmpl = struct { name: [*:0]const u8, v: c_int };

/// One thread an output element, 256 a threadgroup.
pub fn flatKernel(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, ins: []const A, shape: []const c_int, dt: mlx.mlx_dtype, total: usize, tmpl: []const Tmpl) !A {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, shape.ptr, shape.len, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci((total + 255) / 256 * 256), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    for (tmpl) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t.name, t.v));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

var csort_logged = false;

fn promptRoutes(sc: *Scope, m: *const Dsv41Model, e: *const Experts, x: A, idx: A, wts: A) !Sorted {
    if (mlx.mlx_array_dtype(wts) != .float32) return sortRoutes(sc, x, idx, wts);
    const experts = mlx.getShape(e.down.w)[0];
    if (experts < 1 or experts > csort.max_experts) return sortRoutes(sc, x, idx, wts);
    const n: c_int = @intCast(mlx.mlx_array_size(idx));
    const inter = if (e.gu) |gu| @divExact(mlx.getShape(gu.w)[1], 2) else mlx.getShape(e.gate.w)[1];
    const bm = csort.Widths.forBanks(n, experts, mlx.getShape(x)[1], inter, .{
        .paired = e.gu != null,
        .gate_mx = if (e.gu) |gu| gu.qp.mode == .mxfp4 else false,
        .down_mx = e.down.qp.mode == .mxfp4,
    });
    const r = try csort.sort(sc, x, idx, wts, experts, bm);
    if (!csort_logged) {
        log.info("[dsv41-moe-csort] engaged on rank {d}: {d} pairs, {d} experts, gate/up BM {d}, down BM {d}\n", .{ m.tp.rank, n, experts, bm.gate, bm.down });
        csort_logged = true;
    }
    return r;
}

/// A prompt's MoE call. With `heads`, its gate-up activation is added there, so a caller can commit the gate and up gathers
/// before the down gathers (`halfExperts`).
fn moePrefillHeads(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A, idx: A, wts: A, sh: A, heads: ?*std.ArrayList(A)) !A {
    const e = &ly.experts;
    const r, const act = try moeGateUp(sc, m, e, x, idx, wts, heads);
    return moeDown(sc, m, e, r, act, sh);
}

/// A prompt MoE call's sorted routes and gate-up activation, the activation added to `heads` (`moePrefillHeads`).
fn moeGateUp(sc: *Scope, m: *const Dsv41Model, e: *const Experts, x: A, idx: A, wts: A, heads: ?*std.ArrayList(A)) !struct { Sorted, A } {
    const r = try promptRoutes(sc, m, e, x, idx, wts);
    const act = (try gateUpPaired(sc, m, e, r)) orelse try gateUpSplit(sc, m, e, r);
    if (heads) |h| try h.append(sc.a, act);
    return .{ r, act };
}

/// `moePrefillHeads` with the shared expert's activation `sh_act` built first, as
/// `shared` builds it, and its down projection `sh_w` after the routed down projections, as one GEMM whose store adds
/// them (`ggemm.launchCombine`): moe_combine.metal's statement, the stored bf16 shared row being its `sh`.
fn moePrefillEpi(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A, idx: A, wts: A, sh_act: A, sh_w: A, heads: ?*std.ArrayList(A)) !A {
    const e = &ly.experts;
    const r, const act = try moeGateUp(sc, m, e, x, idx, wts, heads);
    const dn = try sortedBank(sc, act, null, &e.down, r.sidx, r.down_tiles); // [n, 1, d]
    const L = dim(sh_act, 0);
    const n = dim(sh_w, 0);
    const k = dim(sh_act, 1);
    const y = try sc.keep(try ggemm.launchCombine(sc.s, sh_act, sh_w, try sc.reshape(dn, &.{ ci(L * r.k), ci(n) }), r.inv, ggemm.combineTile(L, n), .{ @intCast(L), @intCast(n), @intCast(k) }, @intCast(r.k)));
    if (!combine_epi_logged) log.info("[dsv41] combine epi engaged: the shared down projection over {d} rows adds the {d} routed rows in its store\n", .{ L, r.k });
    combine_epi_logged = true;
    return y;
}

var combine_epi_logged = false;

/// An expert call's part of some of its rows at a time: the combine is a product of the shared expert's rows that adds each row's routed ones, so
/// it runs over any of them with the same words. Where it does not serve, the rows are cut from the whole part.
const PartRows = struct {
    whole: A = none,
    act: A = none,
    w: A = none,
    dn: A = none,
    inv: A = none,
    k: usize = 0,

    fn of(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, in: SeqMoeIn) !PartRows {
        if (in.act.ctx == null) return .{ .whole = try moePartial(sc, m, ly, in.h, in.idx, in.wts) };
        const w = try combineEpiWeight(sc, m, ly, in.h) orelse
            return .{ .whole = try moePrefillHeads(sc, m, ly, in.h, in.idx, in.wts, try ly.shared[2].apply(sc, in.act), null) };
        const e = &ly.experts;
        const r, const act = try moeGateUp(sc, m, e, in.h, in.idx, in.wts, null);
        const dn = try sortedBank(sc, act, null, &e.down, r.sidx, r.down_tiles);
        return .{ .act = in.act, .w = w, .dn = try sc.reshape(dn, &.{ ci(dim(in.act, 0) * r.k), ci(dim(w, 0)) }), .inv = try sc.reshape(r.inv, &.{-1}), .k = r.k };
    }

    fn rows(p: *const PartRows, sc: *Scope, lo: usize, hi: usize) !A {
        if (p.whole.ctx != null) return sc.slice(p.whole, 0, lo, hi);
        const n = dim(p.w, 0);
        return sc.keep(try ggemm.launchCombine(sc.s, try sc.slice(p.act, 0, lo, hi), p.w, p.dn, try sc.slice(p.inv, 0, lo * p.k, hi * p.k), ggemm.combineTile(hi - lo, n), .{ @intCast(hi - lo), @intCast(n), @intCast(dim(p.w, 1)) }, @intCast(p.k)));
    }
};

/// The shared expert's dense bf16 down weight where a prompt MoE call over `x` takes the
/// combine in its GEMM (`moePrefillEpi`): only where `shared` runs MLX's regular NAX kernel (a dense weight, more than
/// 64 rows, no split K), so the stored row keeps its words. Null: the stock order.
fn combineEpiWeight(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A) !?A {
    if (ly.shared_gu == null or m.act != .bfloat16 or dim(x, 0) <= @max(region_rows, 64)) return null;
    const l = &ly.shared[2];
    if ((l.s.ctx != null and !l.denseAt(dim(x, 0), m.act))) return null;
    const w = if (l.s.ctx == null) l.w else try l.dense(sc, m.act);
    if (mlx.mlx_array_dtype(w) != .bfloat16 or dim(w, 0) != dim(x, 1) or !ggemm.mlxRegular(@intCast(dim(x, 0)), @intCast(dim(w, 0)), @intCast(dim(w, 1)))) return null;
    return w;
}

pub const Routes = struct { idx: A, wts: A };

/// f32 router logits `x @ gate_w^T`: the GEMV kernel at decode width, one f32 matmul once the rows are many.
pub fn gateLogits(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A) !A {
    if (dim(x, 0) > region_rows) {
        // The chain as one launch where MLX runs its regular NAX kernel (the same words).
        if (try ggemm.router(sc.s, x, ly.gate_w)) |y| return sc.keep(y);
        const w = try sc.astype(ly.gate_w, .float32);
        return try sc.matmul(try sc.astype(x, .float32), try sc.transpose(w, &.{ 1, 0 }));
    }
    return gateRows(sc, m, ly, x);
}

/// The router of a few rows: from `twin_from` rows on a simdgroup shares its gate words across four rows and sums two
/// experts. Each row keeps the one-row reduction order, including a partial final group. A wide round's rows go to the
/// matrix units (`wide_proj.Kernel.router`), which sum in another order.
pub fn gateRows(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A) !A {
    if (m.batch.wide_proj) |k| if (try k.router(sc, ly.gate_w, x)) |y| return y;
    const L = dim(x, 0);
    const E = dim(ly.gate_w, 0);
    const sgs: usize = 8;
    var lo = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(lo);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(E) }, 2, .float32));
    const dealt = L >= dkern.moe_fp4.twin_from;
    const ec: usize = if (dealt) 2 else 1;
    const bf = dealt and mlx.mlx_array_dtype(x) == .bfloat16 and mlx.mlx_array_dtype(ly.gate_w) == .bfloat16 and dim(x, 1) % 8 == 0;
    const rc: usize = if (bf) 4 else 1;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci((E + sgs * ec - 1) / (sgs * ec) * 32), ci(sgs * ((L + rc - 1) / rc)), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, ci(sgs), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SGS", ci(sgs)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "EC", ci(ec)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BF", @intFromBool(bf)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RC", ci(rc)));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ x, ly.gate_w }, 2);
    defer _ = mlx.mlx_vector_array_free(iv);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&lo, m.gate_kernel, iv, cfg, sc.s));
    var logits = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&logits, lo, 0), &logits);
}

pub fn route(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A) !Routes {
    return routeFrom(sc, m, ly, try gateLogits(sc, m, ly, x));
}
/// `route` from the gate's logits `[L, E]` f32.
pub fn routeFrom(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, logits: A) !Routes {
    return routeFromOn(sc, m, m.route_kernel, ly, logits);
}

/// `routeFrom` of a prompt's rows: those `img` marks (`[L]` bool, or none) pick by the layer's image bias.
fn routePrompt(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, logits: A, img: A) !Routes {
    var g: Gate = .of(m, ly);
    g.bias = try promptBias(sc, ly, img);
    return routeOn(sc, m.route_kernel, g, logits, null);
}

/// The layer's text bias `[1, E]`, or one `[L, E]` for each row `img` marks or not.
fn promptBias(sc: *Scope, ly: *const Layer, img: A) !A {
    if (img.ctx == null or ly.gate_bias_vl.ctx == null) return ly.gate_bias;
    return sc.where(try sc.expand(img, -1), ly.gate_bias_vl, ly.gate_bias);
}

/// `routeFrom` on `kern`: `m.route_kernel` or `Dec.route_one_barrier` (the same routes and weights).
pub fn routeFromOn(sc: *Scope, m: *const Dsv41Model, kern: mlx.mlx_fast_metal_kernel, ly: *const Layer, logits: A) !Routes {
    return routeOn(sc, kern, .of(m, ly), logits, null);
}

/// What a layer routes by besides the logits. `bias`: one row for all, or one each.
pub const Gate = struct {
    bias: A,
    scale: f32,
    k: usize,
    norm: bool,

    pub fn of(m: *const Dsv41Model, ly: *const Layer) Gate {
        return .{ .bias = ly.gate_bias, .scale = m.cfg.router_scaling_factor, .k = ly.top_k, .norm = m.cfg.moe_route_norm };
    }
};

/// A second route over the first one's `picks` by `rule`.
pub const Vote = struct { picks: A, rule: @import("expert_vote.zig").Rule };

/// One route launch over `logits` `[L, E]`. `vote` only with expert_vote.zig's kernel.
pub fn routeOn(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, g: Gate, logits: A, vote: ?Vote) !Routes {
    const L = dim(logits, 0);
    const E = dim(logits, 1);
    const K = g.k;
    const scal = try sc.keep(mlx.mlx_array_new_data(&[_]f32{g.scale}, &[_]c_int{1}, 1, .float32));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(K) }, 2, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(K) }, 2, .float32));
    const tg = (E + 31) / 32 * 32;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(tg), ci(L), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", ci(K)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "NORM", g.norm and K > 1));
    if (vote) |v| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BEST", ci(v.rule.best)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ALONE", ci(v.rule.alone)));
    }
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ logits, g.bias, scal, if (vote) |v| v.picks else scal }, if (vote != null) 4 else 3);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var idx = mlx.mlx_array_new();
    var wts = mlx.mlx_array_new();
    return .{ .idx = try sc.res(mlx.mlx_vector_array_get(&idx, ov, 0), &idx), .wts = try sc.res(mlx.mlx_vector_array_get(&wts, ov, 1), &wts) };
}

/// A prompt's shared expert activation, `shared`'s down projection's input: the routed experts' activation kernel
/// (weight 1), one pass, not the f32 op chain's five. Null where its rows do not take it.
fn sharedWideAct(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A) !?A {
    return sharedWideActAs(sc, m, ly, x, dim(x, 0));
}

/// `sharedWideAct` by the product of `rows` rows (`Lin.applyAs`).
fn sharedWideActAs(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A, rows: usize) !?A {
    const gu = if (ly.shared_gu) |*g| g else return null;
    if (dim(x, 0) <= region_rows) return null;
    const y = try gu.applyAs(sc, x, rows);
    const L = dim(y, 0);
    const n = dim(y, -1) / 2;
    const lim = try sc.keep(mlx.mlx_array_new_data(&[_]f32{m.cfg.dsv4_swiglu_limit}, &[_]c_int{1}, 1, .float32));
    return try flatKernel(sc, m.moe_act_kernel, &.{ y, try sc.ones(&.{ci(L)}, .float32), lim }, &.{ ci(L), ci(n) }, m.act, L * n, &.{.{ .name = "N", .v = ci(n) }});
}

pub fn shared(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A) !A {
    return ly.shared[2].apply(sc, try sharedAct(sc, m, ly, x));
}

fn sharedAct(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A) !A {
    if (try sharedWideAct(sc, m, ly, x)) |act| return act;
    const g, const u = if (ly.shared_gu) |*gu| blk: {
        const y = try gu.apply(sc, x);
        const n = dim(y, -1) / 2;
        break :blk .{ try sc.slice(y, -1, 0, n), try sc.slice(y, -1, n, 2 * n) };
    } else .{ try ly.shared[0].apply(sc, x), try ly.shared[1].apply(sc, x) };
    const sh = try clampedSwiglu(sc, g, u, m.cfg.dsv4_swiglu_limit);
    return sc.astype(sh, m.act);
}

pub fn moe(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A, img: A) !A {
    const r = try routePrompt(sc, m, ly, try gateLogits(sc, m, ly, x), img);
    const j = try Joined.of(sc, m, ly, .{ .h = x, .idx = r.idx, .wts = r.wts });
    return tpSum(sc, m, try j.part(sc, try j.few(sc, m, ly) orelse try promptExperts(sc, m, ly, j.in.h, j.in.idx, j.in.wts), true));
}

/// What an expert launch of a prompt's last chunk reads: its rows, and behind them those of the round that rides (ride_rounds.zig).
const Joined = struct {
    in: SeqMoeIn,
    own: usize = 0,
    rider: ?*ride_rounds.Rider = null,

    /// The round joins the first launch that asks at the layer it waits at.
    fn of(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, in: SeqMoeIn) !Joined {
        const r = m.rider orelse return .{ .in = in };
        if (r.next == m.n_layers or &m.layers[r.next] != ly) return .{ .in = in };
        const own = dim(in.h, 0);
        const more = try r.front(r.ctx, r.next);
        std.debug.assert(dim(more[0], 0) == r.rows);
        var all: [3]A = undefined;
        for (&all, [_]A{ in.h, in.idx, in.wts }, more) |*o, a, b| o.* = try sc.concat(&.{ a, try sc.astype(b, mlx.mlx_array_dtype(a)) }, 0);
        // A shared pass already made the prompt's activation under the gathers.
        const act = if (in.act.ctx == null) none else try joinRows(sc, &.{ in.act, try sharedAct(sc, m, ly, try sc.slice(all[0], 0, own, own + r.rows)) });
        return .{ .in = .{ .h = all[0], .idx = all[1], .wts = all[2], .act = act }, .own = own, .rider = r };
    }

    /// Both together on a step's launches, where a prompt's end would take them alone (few_rows.zig).
    fn few(j: *const Joined, sc: *Scope, m: *const Dsv41Model, ly: *const Layer) !?A {
        if (j.rider == null or (j.own > 0 and !few_rows.serves(j.own)) or dim(j.in.h, 0) > dkern.moe_nax.max_rows) return null;
        return moeFused(sc, m, ly, j.in.h, j.in.idx, j.in.wts);
    }

    /// The prompt's rows of the part `y`; the others end the round's layer, whose launches a skewed layer (`now` false) leaves for later.
    fn part(j: *const Joined, sc: *Scope, y: A, now: bool) !A {
        const r = j.rider orelse return y;
        try r.back(r.ctx, r.next, try sc.slice(y, 0, j.own, j.own + r.rows), now);
        r.next += 1;
        return sc.slice(y, 0, 0, j.own);
    }
};

test "dsv41_tp ride rounds: an absent rider needs no array shape" {
    var m: Dsv41Model = undefined;
    m.rider = null;
    var sc: Scope = undefined;
    var ly: Layer = undefined;
    const j = try Joined.of(&sc, &m, &ly, .{ .h = none, .idx = none, .wts = none });
    try std.testing.expect(j.rider == null and j.own == 0);
}

test "dsv41_tp ride rounds: an expert launch of both gives the prompt and the round each its own rows, once a layer" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    var rng: std.Random.DefaultPrng = .init(5);
    const drawn = struct {
        fn of(scope: *Scope, r: *std.Random.DefaultPrng, comptime shape: []const c_int) !A {
            var v: [
                blk: {
                    var n: usize = 1;
                    for (shape) |d| n *= @intCast(d);
                    break :blk n;
                }
            ]f32 = undefined;
            for (&v) |*x| x.* = r.random().floatNorm(f32);
            return scope.keep(mlx.mlx_array_new_data(&v, shape.ptr, shape.len, .float32));
        }
    }.of;
    var layers: [3]Layer = undefined;
    for (&layers) |*ly| {
        ly.shared_gu = null;
        for (&ly.shared, [_]A{ try drawn(&sc, &rng, &.{ 6, 8 }), try drawn(&sc, &rng, &.{ 6, 8 }), try drawn(&sc, &rng, &.{ 8, 6 }) }) |*l, w| l.* = .{ .w = w };
        ly.experts = .{ .gate = .{ .w = try drawn(&sc, &rng, &.{ 4, 6, 8 }) }, .up = .{ .w = try drawn(&sc, &rng, &.{ 4, 6, 8 }) }, .down = .{ .w = try drawn(&sc, &rng, &.{ 4, 8, 6 }) } };
    }
    var m: Dsv41Model = undefined;
    m.s = s;
    m.act = .float32;
    m.cfg = .{ .num_experts = 4, .hidden_size = 8, .moe_intermediate_size = 6, .dsv4_swiglu_limit = 0 };
    m.lhs_gu = none;
    m.lhs_dn = none;
    m.layers = &layers;
    m.n_layers = layers.len;
    m.moe_rows = 4;
    m.batch = .{};
    m.dec.moe_fp4 = std.mem.zeroes(dkern.moe_fp4.Kernels);
    const Round = struct {
        in: SeqMoeIn,
        got: A = none,
        backs: usize = 0,

        fn front(ctx: *anyopaque, _: usize) anyerror![3]A {
            const r: *@This() = @ptrCast(@alignCast(ctx));
            return .{ r.in.h, r.in.idx, r.in.wts };
        }
        fn back(ctx: *anyopaque, _: usize, y: A, _: bool) anyerror!void {
            const r: *@This() = @ptrCast(@alignCast(ctx));
            hold(&r.got, y);
            r.backs += 1;
        }
    };
    // Several groups, and a launch past `region_rows`, need Metal.
    const Form = enum { group, short_joins, tail, cut };
    for (std.enums.values(Form)) |form| {
        const L: usize = switch (form) {
            .group => 3,
            .short_joins => 7,
            .tail, .cut => 5,
        };
        var routes: [13 * 2]i32 = undefined;
        for (&routes, 0..) |*e, i| e.* = @intCast((i / 2 + (i % 2) * (1 + i % 3)) % 4);
        const all: SeqMoeIn = .{ .h = try drawn(&sc, &rng, &.{ 13, 8 }), .idx = try sc.ints(&routes, &.{ 13, 2 }), .wts = try drawn(&sc, &rng, &.{ 13, 2 }) };
        const mine = try all.slice(&sc, 0, L);
        var round: Round = .{ .in = try all.slice(&sc, 10, 13) };
        defer hold(&round.got, none);
        var rider: ride_rounds.Rider = .{ .ctx = &round, .rows = 3, .front = &Round.front, .back = &Round.back };
        m.rider = &rider;
        defer m.rider = null;
        var sp: Spans = undefined;
        sp.L = L;
        sp.span = 2;
        sp.expert_tail = if (form == .cut) 0 else L;
        sp.parent_rows = if (form == .cut) 2 * L else null;
        const half = form == .tail or form == .cut;
        if (form == .group) {
            var ready = mine;
            ready.act = try sharedAct(&sc, &m, &layers[0], mine.h);
            const joined = try Joined.of(&sc, &m, &layers[0], ready);
            try t.expect(try nearlySame(&sc, joined.in.act, try sharedAct(&sc, &m, &layers[0], joined.in.h)));
        }
        for (0..layers.len + 1) |step| {
            // Another layer's launch, a drafter's stage or a second chunk's, takes nobody along.
            const ly = &layers[step % layers.len];
            const y = if (half) try halfExpertPart(&sc, &m, &sp, ly, mine, null, true) else try seqExpertGroups(&sc, &m, &sp, ly, mine);
            const alone = try moePartial(&sc, &m, ly, mine.h, mine.idx, mine.wts);
            try t.expect(try nearlySame(&sc, y, alone));
            try t.expectEqual(@min(step + 1, layers.len), rider.next);
            try t.expectEqual(rider.next, round.backs);
            if (step < layers.len) try t.expect(try nearlySame(&sc, round.got, try moePartial(&sc, &m, ly, round.in.h, round.in.idx, round.in.wts)));
        }
        // A half that lets nobody ride leaves the round where it waits.
        if (half) {
            rider.next = 0;
            _ = try halfExpertPart(&sc, &m, &sp, &layers[0], mine, null, false);
            try t.expectEqual(0, rider.next);
        }
    }
}

/// For a test: the same shape and no word further apart than f32 rounding.
fn nearlySame(sc: *Scope, a: A, b: A) !bool {
    if (!std.mem.eql(c_int, mlx.getShape(a), mlx.getShape(b))) return false;
    for ([_]A{ a, b }) |x| try mlx.check(mlx.mlx_array_eval(x));
    var own: [2]A = undefined;
    for (&own, [_]A{ a, b }) |*o, x| {
        var c = mlx.mlx_array_new();
        o.* = try sc.res(mlx.mlx_contiguous(&c, try sc.astype(x, .float32), false, sc.s), &c);
        try mlx.check(mlx.mlx_array_eval(o.*));
    }
    const n = mlx.mlx_array_size(a);
    const x = (mlx.mlx_array_data_float32(own[0]) orelse return error.NoData)[0..n];
    const y = (mlx.mlx_array_data_float32(own[1]) orelse return error.NoData)[0..n];
    for (x, y) |u, v| if (!(@abs(u - v) <= 1e-4 * (1 + @abs(v)))) return false;
    return true;
}

/// `moePartial` of a prompt's piece, on a step's launches where it has few rows (few_rows.zig) and they serve the layer.
pub fn promptExperts(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A, idx: A, wts: A) !A {
    const rows = dim(x, 0);
    const extended = few_rows.extended(rows, m.rider != null);
    if (few_rows.serves(rows) or extended) if (try moeFusedBehind(sc, m, ly, x, idx, wts, none, false)) |y| {
        few_rows.note(rows);
        return y;
    };
    return moePartial(sc, m, ly, x, idx, wts);
}

/// The most rows a rank's fused mxfp4 MoE takes (`moeFused`).
pub const tp_moe_cap: usize = dkern.moe_fp4.twin_rows;

/// How many of each rank's spans one piece of a split layer's attention sum holds. Both ranks read it off the chunk's
/// rows: a wide half's whole groups cross four at a time, a ragged piece keeps two.
fn promptSumRun(rows: usize, span: usize, halves: bool) usize {
    return if (halves and span == SPAN and rows >= 8192 and rows % (8 * SPAN) == 0) 4 else 2;
}

/// `x` summed over the two ranks, in `m.act`: bf16 parts as they are, one rounding of their f32 sum as the cast back
/// makes (JACCL rounds on the CPU, so a tie can land apart); a wider part wider at decode width, so the sum rounds once.
pub fn tpSum(sc: *Scope, m: *const Dsv41Model, x: A) !A {
    return if (dim(x, 0) > region_rows) sumAs(sc, m, x, m.act) else tpDecodeSum(sc, m, x);
}

/// `tpSum` of decode rows, however many requests they are: a part wider than `m.act` crosses in f32.
pub fn tpDecodeSum(sc: *Scope, m: *const Dsv41Model, x: A) !A {
    return sumAs(sc, m, x, if (mlx.mlx_array_dtype(x) == m.act) m.act else .float32);
}

fn sumAs(sc: *Scope, m: *const Dsv41Model, x: A, dt: mlx.mlx_dtype) !A {
    const part = try sc.astype(x, dt);
    return sc.astype(try sc.keep(try clusterHooks().allSum(part)), m.act);
}

fn padRows(sc: *Scope, x: A, rows: usize) !A {
    const n = dim(x, 0);
    if (n == rows) return x;
    std.debug.assert(n < rows);
    const shape = mlx.getShape(x);
    var tail: [8]c_int = undefined;
    @memcpy(tail[0..shape.len], shape);
    tail[0] = ci(rows - n);
    return sc.concat(&.{ x, try sc.zeros(tail[0..shape.len], mlx.mlx_array_dtype(x)) }, 0);
}

fn seqScatter(sc: *Scope, m: *const Dsv41Model, r: seq_split.Rows, x: A, scatter: bool) !A {
    const sent = try padRows(sc, try sc.astype(x, m.act), 2 * r.width);
    return if (scatter) exchangeStrip(sc, m, sent) else sumStrip(sc, m, sent);
}

/// `x` summed over the ranks, this rank's half of its rows: the host lends a whole sum and no scatter, so the strip is a
/// view of the sum's buffer, made on its CPU stream.
fn sumStrip(sc: *Scope, m: *const Dsv41Model, x: A) !A {
    const all = try sc.keep(try clusterHooks().allSum(x));
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    const sh = mlx.getShape(all);
    const rows = @divExact(sh[0], ci(m.tp.size));
    var start: [4]c_int = @splat(0);
    var stop: [4]c_int = undefined;
    const strides: [4]c_int = @splat(1);
    @memcpy(stop[0..sh.len], sh);
    start[0] = rows * ci(m.tp.rank);
    stop[0] = start[0] + rows;
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_slice(&o, all, &start, sh.len, &stop, sh.len, &strides, sh.len, cpu), &o);
}

/// A real two-rank scatter using the host's gather. Each rank sends
/// the other owner's partial rows. For its own rows it adds its local
/// partial to the peer's in rank order, with just the final BF16 round.
/// The CPU collective is submitted alone. Leave the GPU read lazy.
fn exchangeStrip(sc: *Scope, m: *const Dsv41Model, x: A) !A {
    const n = @divExact(dim(x, 0), 2);
    const rank = m.tp.rank;
    const halves = [2]A{ try sc.slice(x, 0, 0, n), try sc.slice(x, 0, n, 2 * n) };
    const peer = 1 - rank;
    const both = try halfHop(sc, try tpGather(sc, halves[peer]));
    const other = try sc.slice(both, 0, peer * n, (peer + 1) * n);
    const mine = halves[rank];
    return if (rank == 0) sc.add(mine, other) else sc.add(other, mine);
}

/// A GPU-stream alias of `x`, a collective's result on the CPU stream: the same buffer, read as bits and back. Evaluated
/// with the collective, it makes every reader wait in MLX's fence, behind the GPU work committed before the collective.
fn gpuSide(sc: *Scope, x: A) !A {
    return aliasThrough(sc, sc, x);
}

/// The CPU stream `halfHop` relays through, made on first use; per unit and thread, which is harmless.
threadlocal var half_fence_stream: ?S = null;

/// The collective starts now. Its first reader evaluates the two views together, fencing the GPU at that read.
/// A separate CPU queue lets this view finish while a later collective is still on the link.
fn halfHop(sc: *Scope, x: A) !A {
    try asyncEval(x);
    const relay = &half_fence_stream;
    if (relay.* == null) {
        const dev = mlx.mlx_device_new_type(.cpu, 0);
        defer _ = mlx.mlx_device_free(dev);
        const stream = mlx.mlx_stream_new_device(dev);
        if (stream.ctx == null) return error.Dsv41FenceStream;
        relay.* = stream;
    }
    var cpu = Scope.init(sc.a, relay.*.?);
    defer cpu.deinit();
    return aliasThrough(&cpu, sc, x);
}

fn aliasThrough(first: *Scope, sc: *Scope, x: A) !A {
    const dt = mlx.mlx_array_dtype(x);
    const bits: mlx.mlx_dtype = switch (mlx.mlx_array_itemsize(x)) {
        1 => .uint8,
        2 => .uint16,
        4 => .uint32,
        else => .uint64,
    };
    // A view to an array's own dtype is the array itself: an unsigned array goes through its signed twin.
    const other: mlx.mlx_dtype = if (dt != bits) bits else switch (bits) {
        .uint8 => .int8,
        .uint16 => .int16,
        .uint32 => .int32,
        else => .int64,
    };
    return sc.view(try first.view(x, other), dt);
}

/// `parts` joined on their rows. MLX's concatenate copies one element a GPU thread, so 16-bit rows go as 64-bit words:
/// the same bytes, a quarter of the threads.
fn joinRows(sc: *Scope, parts: []const A) !A {
    if (parts.len == 1 or mlx.mlx_array_itemsize(parts[0]) != 2 or dim(parts[0], -1) % 4 != 0) return sc.concat(parts, 0);
    const words = try sc.a.alloc(A, parts.len);
    defer sc.a.free(words);
    for (parts, words) |p, *w| w.* = try sc.view(p, .uint64);
    return sc.view(try sc.concat(words, 0), mlx.mlx_array_dtype(parts[0]));
}

/// The most arrays one packed gather takes.
const seq_max_parts = 4;

/// What one rank sends of a packed gather: `send`, its parts as one buffer of whole words, bit for bit, and where the
/// parts sit in it (`seq_split.packedAt`).
const SeqPack = struct {
    send: A,
    n: usize,
    parts: [seq_max_parts]A = undefined,
    words: [seq_max_parts]usize = undefined,
};

/// `parts` packed for one all-gather, each this rank's rows of an array every rank needs whole. Rank 0 sends part 0
/// last and rank 1 first, so the ranks' rows of part 0 come back side by side: a large part goes first. Nothing is
/// evaluated: a caller with GPU work to run under the gather commits `send` first, then that work (`seqGatherPacked`).
fn seqPack(sc: *Scope, r: seq_split.Rows, parts: []const A) !SeqPack {
    const n = parts.len;
    std.debug.assert(n > 0 and n <= seq_max_parts);
    var pk: SeqPack = .{ .send = none, .n = n };
    var flat: [seq_max_parts]A = undefined;
    var bytes: [seq_max_parts]usize = undefined;
    for (parts, flat[0..n], bytes[0..n], pk.parts[0..n]) |p, *f, *b, *kept| {
        kept.* = p;
        f.* = try sc.reshape(try padRows(sc, p, r.width), &.{-1});
        b.* = mlx.mlx_array_size(f.*) * mlx.mlx_array_itemsize(f.*);
    }
    const word_bytes = seq_split.wordBytes(bytes[0..n]);
    const word: mlx.mlx_dtype = switch (word_bytes) {
        8 => .uint64,
        4 => .uint32,
        2 => .uint16,
        else => .uint8,
    };
    for (flat[0..n], bytes[0..n], pk.words[0..n]) |*f, b, *w| {
        f.* = try sc.view(f.*, word);
        w.* = b / word_bytes;
    }
    var send: [seq_max_parts]A = undefined;
    if (r.start == 0) {
        @memcpy(send[0 .. n - 1], flat[1..n]);
        send[n - 1] = flat[0];
    } else @memcpy(send[0..n], flat[0..n]);
    pk.send = try sc.concat(send[0..n], 0);
    return pk;
}

/// Part 0 of `pk` off the packed rows themselves, padded as they are sent. Work that reads it waits for the pack, so the pack leaves first. Read
/// from the array the pack copies, the work may start ahead of the copy, and both ranks then wait for the rows it holds up.
fn sentFirst(sc: *Scope, r: seq_split.Rows, pk: *const SeqPack) !A {
    const at = if (r.start == 0) dim(pk.send, 0) - pk.words[0] else 0;
    const flat = try sc.view(try sc.slice(pk.send, 0, at, at + pk.words[0]), mlx.mlx_array_dtype(pk.parts[0]));
    return sc.reshape(flat, &.{ ci(r.width), -1 });
}

/// The all-gather of `pk`: `outs[j]` is part `j` over the chunk's `total` rows, in row order, part 0 read in place.
/// Committed here behind one alias (`gpuSide`) as the evaluation's last collective, so ranks run them in build order.
fn seqGatherPacked(sc: *Scope, r: seq_split.Rows, total: usize, pk: *const SeqPack, outs: []A) !void {
    const all = try gpuSide(sc, try tpGather(sc, pk.send));
    try seqUnpack(sc, r, total, pk, all, outs);
    try asyncEvalAll(outs);
}

/// The all-gather of `pk` started now, what it sends evaluated with it (`halfHop`), for `seqGatherRead` to read after
/// other GPU work is committed. The CPU stream then waits for the GPU in MLX's fence. Rows committed first would make it
/// wait on their evaluation's shared event, and MLX orders a GPU spin behind earlier passes, not behind that signal.
fn seqGatherStart(sc: *Scope, pk: *const SeqPack) !A {
    return halfHop(sc, try tpGather(sc, pk.send));
}

/// `seqGatherPacked`'s `outs` of a gather `seqGatherStart` started (`all`), committed: the GPU is fenced at this read.
fn seqGatherRead(sc: *Scope, r: seq_split.Rows, total: usize, pk: *const SeqPack, all: A, outs: []A) !void {
    try seqUnpack(sc, r, total, pk, all, outs);
    try asyncEvalAll(outs);
}

fn seqUnpack(sc: *Scope, r: seq_split.Rows, total: usize, pk: *const SeqPack, all: A, outs: []A) !void {
    const n = pk.n;
    std.debug.assert(outs.len == n);
    const words = pk.words[0..n];
    for (pk.parts[0..n], outs, 0..) |p, *o, j| {
        const a0 = seq_split.packedAt(words, j, 0);
        const a1 = seq_split.packedAt(words, j, 1);
        const both = if (j == 0)
            try sc.slice(all, 0, a0, a1 + words[0])
        else
            try sc.concat(&.{ try sc.slice(all, 0, a0, a0 + words[j]), try sc.slice(all, 0, a1, a1 + words[j]) }, 0);
        const sh = mlx.getShape(p);
        var shape: [8]c_int = undefined;
        @memcpy(shape[0..sh.len], sh);
        shape[0] = ci(2 * r.width);
        const whole = try sc.reshape(try sc.view(both, mlx.mlx_array_dtype(p)), shape[0..sh.len]);
        o.* = if (total == 2 * r.width) whole else try sc.slice(whole, 0, 0, total);
    }
}

fn halfGather(sc: *Scope, sp: *const Spans, r: seq_split.Rows, parts: []const A, outs: []A) !void {
    return halfGatherTo(sc, r, sp.L, parts, outs);
}

/// `halfGather` of parts that make `total` rows over the ranks.
fn halfGatherTo(sc: *Scope, r: seq_split.Rows, total: usize, parts: []const A, outs: []A) !void {
    const pk = try seqPack(sc, r, parts);
    const all = try halfHop(sc, try tpGather(sc, pk.send));
    return seqUnpack(sc, r, total, &pk, all, outs);
}

/// One all-gather of `parts` with no GPU work to run under it: packed, gathered and committed together.
fn seqGatherParts(sc: *Scope, r: seq_split.Rows, total: usize, parts: []const A, outs: []A) !void {
    const pk = try seqPack(sc, r, parts);
    try seqGatherPacked(sc, r, total, &pk, outs);
}

/// `seqGatherParts` of one array.
fn seqGatherOne(sc: *Scope, r: seq_split.Rows, total: usize, x: A) !A {
    var out: [1]A = undefined;
    try seqGatherParts(sc, r, total, &.{x}, &out);
    return out[0];
}

/// Every tensor rank's `x` stacked on axis 0 in rank order (`ClusterHooksState.tp_gather`); the ranks' shapes match.
pub fn tpGather(sc: *Scope, x: A) !A {
    const gather = clusterHooks().tp_gather orelse return error.DsvTpNotJoined;
    return sc.keep(try gather(x));
}

/// The routed and shared experts this process holds over routed rows: the whole MoE, or one rank's slice of it. f32
/// at decode width, so the ranks' sum rounds once; the activation dtype past it.
pub fn moePartial(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A, idx: A, wts: A) !A {
    return moePartialHeads(sc, m, ly, x, idx, wts, null);
}

/// `moePartial`, its prompt-width gate-up activation added to `heads` (`moePrefillHeads`).
fn moePartialHeads(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, x: A, idx: A, wts: A, heads: ?*std.ArrayList(A)) !A {
    if (try combineEpiWeight(sc, m, ly, x)) |w| if (try sharedWideAct(sc, m, ly, x)) |act| return moePrefillEpi(sc, m, ly, x, idx, wts, act, w, heads);
    if (dim(x, 0) > region_rows) return moePrefillHeads(sc, m, ly, x, idx, wts, try shared(sc, m, ly, x), heads);
    return sc.add(try routed(sc, m, ly, x, idx, wts), try sc.astype(try shared(sc, m, ly, x), .float32));
}

// ── Engram ──────────────────────────────────────────────────────────────

/// The gated write of the n-gram rows into the stream `[L, hc, dim]`: `wkv`
/// turns the rows into one key per copy plus a shared value, and the gate is
/// sigmoid of the signed sqrt of a per-copy normalized stream-key dot.
pub fn engramApply(sc: *Scope, m: *const Dsv41Model, e: *const EngramLayer, x: A, rows: A) !A {
    const kv = try engramWkv(sc, e, try sc.astype(rows, m.act), x);
    return engramGate(sc, m, e.qk, x, kv);
}

/// The widest Engram wkv call the gemv twin takes: the decode-width regions' rows.
const engram_twin_rows: usize = 16;
/// An Engram layer's `wkv`, a plain half-type linear, over 2 to `engram_twin_rows` rows on the batched gemv twin
/// (gemv_twin.zig), each row MLX's one-row words.
/// One row (MLX's gemv: the same words), a wider call and a call the twin declines keep `wkv.apply`. The step of a row alone
/// takes an mxfp8 weight in halves, one a rank (engram_parts.zig); `stream` is the hidden state the rows are for.
pub fn engramWkv(sc: *Scope, e: *const EngramLayer, x: A, stream: A) !A {
    const l = &e.wkv;
    if (sc.lone) if (e.half) |*h| if (try engram_parts.halved(sc, h, x, stream)) |y| return y;
    const rows = dim(x, 0);
    if (l.s.ctx == null and rows >= 2 and rows <= engram_twin_rows) {
        if (try gtwin.linear(sc.s, x, l.w)) |y| return try sc.keep(y);
    }
    return l.apply(sc, x);
}

fn engramCst(sc: *Scope, m: *const Dsv41Model) !A {
    const c = &m.cfg;
    const d = c.hidden_size;
    const cst_v = [_]f32{ @floatCast(1.0 / @as(f64, @floatFromInt(d))), c.rms_norm_eps, 1.0 / @sqrt(@as(f32, @floatFromInt(d))) };
    return sc.keep(mlx.mlx_array_new_data(&cst_v, &[_]c_int{cst_v.len}, 1, .float32));
}

fn engramGateLaunchTg(sc: *Scope, m: *const Dsv41Model, kernel: mlx.mlx_fast_metal_kernel, inputs: []const A, x: A, tg: usize) !A {
    const c = &m.cfg;
    const d = c.hidden_size;
    // Reduction assumes `tg` is 1 or a simdgroup multiple <= 1024.
    std.debug.assert(tg == 1 or (tg % 32 == 0 and tg <= 1024));
    std.debug.assert(d == dim(x, -1));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const sh = mlx.getShape(x);
    const dt = mlx.mlx_array_dtype(x);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, sh.len, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(tg), ci(c.dsv4_hc_mult), ci(dim(x, 0))));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OT", dt));
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kernel, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

fn engramGateLaunch(sc: *Scope, m: *const Dsv41Model, kernel: mlx.mlx_fast_metal_kernel, inputs: []const A, x: A) !A {
    return engramGateLaunchTg(sc, m, kernel, inputs, x, mlxRowReduceThreads(m.cfg.hidden_size));
}

/// Engram's gated add as one kernel (`ENGRAM_SOURCE`), a threadgroup a (row, copy).
pub fn engramGate(sc: *Scope, m: *const Dsv41Model, qk: A, x: A, kv: A) !A {
    const cst = try engramCst(sc, m);
    return engramGateLaunch(sc, m, m.engram_kernel, &.{ x, kv, qk, cst }, x);
}

/// The threads MLX's sum gives a contiguous row of `n` floats (`threadgroup_size_from_row_size`);
/// at 64 or fewer one thread adds the row in order (`row_reduce_small`).
fn mlxRowReduceThreads(n: usize) usize {
    if (n <= 64) return 1;
    if (n <= 512) return 32;
    if (n <= 1024) return 128;
    return @min(1024, ((n + 3) / 4 + 31) / 32 * 32);
}

/// Engram's gated add for one (row l, copy j) of the stream `x` [L, hc, D], `kv` the `wkv` rows
/// [L, (hc + 1) * D]: the three row sums in MLX's order (`mlxRowReduceThreads`: each thread its
/// 4-wide blocks then its tail, simd sums, then the simdgroup partials), then every op of the
/// chain in its order, uncontracted, so the bits are the chain's. cst = {1 / D, eps, 1 / sqrt(D)}.
pub const ENGRAM_SOURCE = kernelSource("plugins/deepseek_v41/kernels/engram.metal") ++ "\n#undef kernel\n";
pub const ENGRAM_ABL_SOURCE = kernelSource("plugins/deepseek_v41/kernels/engram_abl.metal") ++ "\n#undef kernel\n";
/// Both engram kernels run at `mlxRowReduceThreads` (1024 at D = 5120), the width their row sums copy MLX's order at.
/// Their register-cached row raises register use, and M1/M2 then compile a plain pipeline below 1024 threads, so the
/// launch fails there: the attribute makes the compiler fit 1024 on every family. Each source's last line undefines
/// the macro, so MLX's explicit instantiation keeps its plain `[[kernel]]` (as `prompt/gate_gemm.zig`).
pub const ENGRAM_HEADER = "#define kernel kernel, max_total_threads_per_threadgroup(1024)\n";

pub const ENGRAM_INS = [_][*:0]const u8{ "x", "kv", "qk", "cst" };
pub const ENGRAM_ABL_INS = [_][*:0]const u8{ "x", "kv", "qk", "cst", "dir", "strength" };

// ── the forward ──────────────────────────────────────────────────────────

/// `encode`: no logits. A prompt chunk the same call continues with one that replays (`extendCold`): the encoder's
/// layers and the decoder's global rows, without the decoder's replay, whose windows the next chunk never reads.
pub const Want = enum { last, all, encode };

/// One block over one span: the staggered hyper-connections around
/// attention and the MoE. Returns the new stream; `pre` becomes the FFN's
/// mix, which the next layer's attention collapses with.
pub fn block(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, x: A, pre: *A, p0: usize, sh: *Shared) !A {
    // The decode kernels route every row by the text bias.
    const text = sh.floor == null and sh.img.ctx == null;
    if (text and li < m.regions.len and dim(x, 0) <= dkern.max_rows and compiledAt(m, dim(x, 0)))
        if (try blockFused(sc, m, st, li, x, pre, p0, sh)) |y| return y;
    if (text and li < m.regions.len and compiledAt(m, dim(x, 0))) {
        var a: [4]A = undefined; // the attention's pre, post, comb; its input
        try runRegion(sc, m, li, .attn_in, &.{ x, pre.* }, &a);
        const ao = try attention(sc, m, st, li, a[3], p0, sh, null);
        return tpFfn(sc, m, li, x, ao, &.{ .pre = a[0], .post = a[1], .comb = a[2] }, pre);
    }
    const mid = try blockAttn(sc, m, st, li, x, pre.*, p0, sh);
    // the replaying chunk's last decoder layer routes its last row only.
    const y = try moe(sc, m, &m.layers[li], mid.h, sh.img);
    pre.* = mid.sf.pre;
    const out = try hcExpand(sc, mid.x1, y, &mid.sf);
    return out;
}

/// `block` for at most `dkern.max_rows` rows on the fused decode kernels (`decode/`), the compiled stretches where one is
/// missing; null (before any state moves) where a kernel declines the layer.
fn blockFused(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, x: A, pre: *A, p0: usize, sh: *Shared) !?A {
    const ly = &m.layers[li];
    const L = dim(x, 0);
    sc.lone = L == 1;
    defer sc.lone = false;
    const a = try dkern.in_proj.run(sc, &m.dec.in_proj, m, ly, x, pre.*, !sc.lone) orelse return null;
    // The query launch splits mixes. A lone row's come later and are split on their own.
    const z = if (sc.lone) try sc.keep(mlx.mlx_array_new_data(&std.mem.zeroes([24]f32), &[_]c_int{ 1, 24 }, 2, .float32)) else a.z;
    var w = try dkern.wq_b.run(sc, m, m.dec.wq_b, ly, a.qa, a.kv, z, try dkern.wq_b.rowsAt(sc, p0, L)) orelse return null;
    const rows: FusedRows = .{ .q = w.q, .kv = w.kv_row, .comp = a.comp, .iw = a.iw, .iq = w.q_idx };
    const reads = try fusedReads(sc, m, st, li, &rows, p0, sh);
    var beside: Beside = .{ .x = x, .pre = pre.* };
    const ao = try fusedAttnOut(sc, m, st, li, &rows, p0, reads, if (sc.lone) &beside else null);
    if (sc.lone) {
        if (beside.z.ctx == null) beside.z = try dkern.in_proj.mixes(sc, &m.dec.in_proj, m, ly, x, pre.*);
        w.sa = beside.sa orelse try hcSplitWide(sc, m, beside.z, try hcEps(sc, m));
    }
    return try tpFfn(sc, m, li, x, try ablation.attn(sc, m, li, try tpSum(sc, m, ao)), &w.sa, pre);
}

/// For tests: where a lone row's two hc splits run. Each goes beside the launch before the last one of its half, so that between the end
/// of a half and the wait for its sum stands MLX's hand-over alone. Order only: the words stay.
pub const hc_splits = struct {
    /// As in wider steps: beside the last launch, in the way of the wait.
    pub var last = false;
    /// The splits moved: the attention's, the experts'.
    pub var moved: [2]usize = @splat(0);
};

/// For tests: the short start of a lone row's step. Same words.
pub const lone_start = struct {
    /// The window rows by MLX's two launches, layer 0's stream and mix by its small ones, as in wider steps.
    pub var off = false;
    /// The window rows that one launch wrote, and the streams that came out of the embedding in their copies.
    pub var ran: [2]usize = @splat(0);
};

/// For tests: what a lone row's attention ran.
pub const lone_lists = struct {
    /// wo_a's launches that asked for the splits first.
    pub var firsts: usize = 0;
    /// The splits without a key of its lists, and those of them that were left out.
    pub var empty: usize = 0;
    pub var left: usize = 0;
};

/// The stream mixes of a lone row's layer, put beside the attention launch, which keeps 8 or 16 threadgroups busy and reads under 1 MB.
pub const Beside = struct {
    x: A,
    pre: A,
    /// The mixes, once launched.
    z: A = none,
    /// Their split, once launched beside wo_a.
    sa: ?Split = null,

    /// `acc`, the attention's output, for its reader: behind the mixes, which are encoded right behind the attention.
    fn put(b: *Beside, sc: *Scope, m: *const Dsv41Model, li: usize, acc: A) !A {
        b.z = try dkern.in_proj.mixes(sc, &m.dec.in_proj, m, &m.layers[li], try sc.after(b.x, acc), b.pre);
        return (try sc.beside(b.z, acc))[1];
    }

    /// `oa`, wo_a's output, for its reader: behind the split, which reads the mixes as wo_a reads the attention.
    fn putSplit(b: *Beside, sc: *Scope, m: *const Dsv41Model, oa: A) !A {
        if (hc_splits.last) return oa;
        b.sa = try hcSplitWide(sc, m, b.z, try hcEps(sc, m));
        hc_splits.moved[0] += 1;
        return (try sc.beside(b.sa.?.comb, oa))[1];
    }
};

/// A state's projected rows for `fusedReads`: the query heads, the window rows, and where the layer has
/// them the compressor's rows, the index head weights and queries.
/// `qr`: the latent of a wide round's heads `q` roped in their product, from which `headsRoped` makes them again.
pub const FusedRows = struct { q: A, kv: A, comp: ?A, iw: ?A, iq: ?A, qr: ?A = null };

/// What a state's rows attend past their window, and the window before their own rows went in.
pub const FusedReads = struct {
    comp: A = none,
    topk: A = none,
    fresh: ?dkern.attn.Fresh,
    /// At a request's first row: the picks of all its rows in this step, `[rows, k]`, where one array holds them.
    list: A = none,
    /// The window ring with a lone row in it, where one launch of our own wrote it.
    ring: A = none,
};

/// A state's window write, pool step and index picks for its rows at p0: all of the layer that moves the state.
pub fn fusedReads(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, rows: *const FusedRows, p0: usize, sh: *Shared) !FusedReads {
    const ls = &st.layers[li];
    const fresh = try attnFresh(sc, ls, rows.kv);
    const ring = if (sc.lone and !lone_start.off) try dkern.ring.put(sc, m.dec.ring, &ls.win, rows.kv, p0) else null;
    if (ring) |buf| {
        hold(&ls.win.buf, buf);
        lone_start.ran[0] += 1;
    } else try ls.win.write(rows.kv, p0, sc.s);
    var out = try fusedPicks(sc, m, st, li, rows, p0, dim(rows.kv, 0), sh, false);
    out.fresh = fresh;
    out.ring = ring orelse none;
    return out;
}

/// Write a contiguous run once. Earlier queries can still read their full window from
/// the updated ring because verify blocks are no wider than its slack.
pub fn writeWindow(sc: *Scope, ls: *LState, kv: A, p0: usize) !dkern.attn.Fresh {
    const fresh = try attnFresh(sc, ls, kv);
    try ls.win.write(kv, p0, sc.s);
    return fresh;
}

/// Complete all pairs in a verify in one launch. The pool kernel assigns each group its own
/// threadgroup and copies any pending row unchanged. `proj`: the compressor's projection of the verify's rows. False
/// leaves the row-wise path in charge.
pub fn poolVerify(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, proj: A) !bool {
    const v = &st.verify.?;
    v.mark(li, 0, &st.layers[li]);
    if (!try compressFused(sc, m, st, li, proj, v.n0)) return false;
    if (m.layers[li].ratio == 2) try v.markPooled(sc, li, proj);
    return true;
}

/// The visible keys are cut to the same prefix even if the whole block has already pooled.
pub fn fusedPicks(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, rows: *const FusedRows, p0: usize, count: usize, sh: *Shared, pooled: bool) !FusedReads {
    const ly = &m.layers[li];
    var out: FusedReads = .{ .fresh = null };
    if (ly.ratio > 0) {
        const clen = (p0 + count) / ly.ratio;
        if (!pooled) if (ly.comp) |*cw| if (!try compressFused(sc, m, st, li, rows.comp.?, p0)) try compressFrom(sc, m, st, li, cw, rows.comp.?, p0);
        if (ly.idx) |_| sh.topk = if (clen == 0) none else try indexerQ(sc, m, st, li, rows.iw.?, rows.iq.?, p0, sh);
        out.topk = sh.topk;
        if (clen > 0 and out.topk.ctx != null) out.comp = try sc.keep(try st.layers[m.latest(li, Dsv41Model.isKvSource)].comp.?.view(clen, sc.s));
    }
    return out;
}

/// How many of `count` rows from position `p0` one launch of index picks takes: at most `dkern.max_rows`, all before
/// the first key or all behind it, and all on one side of the length from which the candidate source keeps blocks.
pub fn picksRun(g: dkern.topk.Geom, ratio: usize, p0: usize, count: usize) usize {
    const kind = struct {
        fn of(geom: dkern.topk.Geom, keys: usize) u2 {
            return if (keys == 0) 0 else if (keys <= geom.kb * geom.bs) 1 else 2;
        }
    }.of;
    var n: usize = 1;
    while (n < @min(count, dkern.max_rows) and kind(g, (p0 + n + 1) / ratio) == kind(g, (p0 + 1) / ratio)) n += 1;
    return n;
}

/// `fusedPicks` for a run of one state's rows (`picksRun`), their keys already pooled: one launch scores them all and one
/// picks, each row over the keys it sees. `sh` holds the run's picks and blocks, `out` each row's own. False, with nothing
/// moved: the kernels decline.
pub fn picksTogether(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, w: A, q: A, p0: usize, sh: *Shared, out: []FusedReads) !bool {
    const r: usize = m.ratio(li);
    const nb = (p0 + out.len) / r;
    if (nb == 0) return false;
    const keys = try sc.keep(try st.layers[m.latest(li, Dsv41Model.isOwner)].idx_k.?.view(nb, sc.s));
    sh.topk = try indexerFused(sc, m, li, w, q, keys, p0, r, sh) orelse return false;
    const comp = &st.layers[m.latest(li, Dsv41Model.isKvSource)].comp.?;
    for (out, 0..) |*o, k| o.* = .{
        .comp = try sc.keep(try comp.view((p0 + k + 1) / r, sc.s)),
        .topk = try sc.slice(sh.topk, 0, k, k + 1),
        .fresh = null,
    };
    return true;
}

/// The window as it is now (a handle of its own, taken before the ring's write of `kv_row`)
/// and those rows, what `dkern.attn.partialsFresh` reads.
fn attnFresh(sc: *Scope, ls: *const LState, kv_row: A) !dkern.attn.Fresh {
    var old = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&old, ls.win.buf));
    return .{ .ring = .{ .buf = try sc.keep(old), .cap = ls.win.cap, .width = ls.win.width }, .kv = kv_row };
}

/// The attention partials of `fusedAttnOut`: on the fresh-rows kernel where `fresh` holds them and it serves, else over
/// the written window.
pub fn tailPartials(sc: *Scope, m: *const Dsv41Model, q: A, win: Ring, fresh: ?dkern.attn.Fresh, comp_rows: A, topk: A, p0: usize, scale: f32) !?dkern.attn.Partials {
    if (fresh) |f| if (try dkern.attn.partialsFresh(sc, m.dec.attn_fresh, m, q, f, comp_rows, topk, p0, scale)) |p| {
        if (!attn_fresh_logged) {
            log.info("[attn-fresh] engaged rows={d}\n", .{dim(q, 0)});
            attn_fresh_logged = true;
        }
        return p;
    };
    return dkern.attn.partials(sc, m.dec.attn, m, q, win, comp_rows, topk, p0, scale);
}

var attn_fresh_logged = false;

/// `tailPartials` of a lone row without the splits that hold no key. Null: all of them run.
///
/// Only for a list of the full `index_topk` places over no more keys: whoever made it, its picks stand in the first places, as many as there are keys
/// or fewer, and the rest is -1. `dkern.topk.reachPicks` never looks at a score. `select` keeps as many places as there are keys whatever the scores
/// are, no number among them too, and where it drops a block of them the others move up. The chain's lists have a place a key (`indexerRows`).
fn livePartials(sc: *Scope, m: *const Dsv41Model, q: A, reads: FusedReads, p0: usize, scale: f32) !?dkern.attn.Partials {
    if (!sc.lone or reads.comp.ctx == null or reads.topk.ctx == null) return null;
    const f = reads.fresh orelse return null;
    const places = m.cfg.dsv4_index_topk;
    if (dim(reads.topk, 1) != places or dim(reads.comp, 0) > places) return null;
    const all = dkern.attn.MAX_SPLITS;
    const n = dkern.attn.liveSplits(m.cfg.sliding_window, places, p0, dim(reads.comp, 0));
    if (n >= all) return null;
    lone_lists.empty += all - n;
    if (!m.dec.made.live) return null;
    const p = try dkern.attn.partialsLive(sc, m.dec.attn_live, m, q, f, reads.comp, reads.topk, p0, scale, n) orelse return null;
    lone_lists.left += all - n;
    return p;
}

/// The scale of attention's scores.
pub fn attnScale(m: *const Dsv41Model) f32 {
    return 1.0 / @sqrt(@as(f32, @floatFromInt(m.cfg.head_dim)));
}

/// `l.apply(x)` for an mxfp8 linear on the kit's one-row kernel: one launch of our own text, which adds in another order than
/// MLX's, so the last bits differ. It rings for the link itself where it can (decode/wo_b_ring.zig). Null where the kit's kernel does not serve it.
pub fn ownProduct(sc: *Scope, m: *const Dsv41Model, l: *const Lin, x: A) !?A {
    if (l.s.ctx == null or l.b.ctx != null or l.qp.mode != .mxfp8 or l.qp.bits != 8 or l.qp.group_size != 32) return null;
    if (comptime inside.known) if (inside.rings()) if (try dkern.wo_b_ring.apply(sc, m.dec.wo_b_ring, l, x)) |y| return y;
    const y = try mxfp8_qmv.linear(x, l.w, l.s, sc.s) orelse return null;
    return try sc.keep(y);
}

/// A state's attention over its window and picked compressed rows, through `attn_out`: this rank's groups of the output,
/// before the ranks' sum.
pub fn fusedAttnOut(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, rows: *const FusedRows, p0: usize, reads: FusedReads, beside: ?*Beside) !A {
    const ly = &m.layers[li];
    const ls = &st.layers[li];
    const scale = attnScale(m);
    const inv = ropeFor(m, li).inv;
    if (try livePartials(sc, m, rows.q, reads, p0, scale) orelse try tailPartials(sc, m, rows.q, ls.win, reads.fresh, reads.comp, reads.topk, p0, scale)) |made| {
        var p = made;
        if (beside) |b| p.acc = try b.put(sc, m, li, p.acc);
        // The ring's launch runs beside the attention too. MLX's two would put a level between the attention and wo_a.
        if (reads.ring.ctx != null) p.acc = (try sc.beside(reads.ring, p.acc))[1];
        if (try dkern.wo_a.apply(sc, m, ly, m.dec.wo_a, inv, try attnMeta(sc, m, rows.q, ls.win, reads.comp, reads.topk, p0), p.acc, p.m, p.l)) |made_oa| {
            const oa = if (beside) |b| try b.putSplit(sc, m, made_oa) else made_oa;
            if (sc.lone) if (try ownProduct(sc, m, &ly.wo_b, oa)) |y| return y;
            return ly.wo_b.apply(sc, oa);
        }
    }
    var ao: [1]A = undefined;
    try runRegion(sc, m, li, .attn_out, &.{try attnDecode(sc, m, ly, rows.q, ls.win, reads.comp, reads.topk, p0, scale, inv)}, &ao);
    return ao[0];
}

/// One state's rows up to the experts: the new stream, the FFN's pre, post, comb, normed input, routes and weights.
pub fn ffnPre(sc: *Scope, m: *const Dsv41Model, li: usize, x: A, ao: A, sa: *const Split, p: *[7]A) !void {
    const ly = &m.layers[li];
    if (dim(x, 0) == 1 and try ffnPreOne(sc, m, ly, x, ao, sa, p)) return;
    if (!try ffnPreEager(sc, m, ly, x, ao, sa, p)) try runRegion(sc, m, li, .ffn_pre, &.{ x, ao, sa.pre, sa.post, sa.comb }, p);
}

/// The FFN of a stretch of rows from the summed attention output `ao`: this rank's experts over the routes,
/// summed with the other ranks', then the hc expand. `pre` becomes the FFN's mix.
fn tpFfn(sc: *Scope, m: *Dsv41Model, li: usize, x: A, ao: A, sa: *const Split, pre: *A) !A {
    const ly = &m.layers[li];
    var p: [7]A = undefined;
    try ffnPre(sc, m, li, x, ao, sa, &p);
    pre.* = p[1];
    // A lone row's split runs beside `up`: `down` is encoded behind both.
    const first = if (sc.lone and !hc_splits.last) p[3] else none;
    const part = try moeFusedBehind(sc, m, ly, p[4], p[5], p[6], first, false) orelse try moePartial(sc, m, ly, p[4], p[5], p[6]);
    const sum = try tpSum(sc, m, part);
    const sp: Split = .{ .pre = p[1], .post = p[2], .comb = p[3] };
    return hcExpand(sc, p[0], sum, &sp);
}

/// The routed and shared rows this rank holds on the fused mxfp4 launches or, from the deal's `from` rows, their twin (the
/// same words a row), as `[R, dim]`; null where they decline or R passes `tp_moe_cap`.
pub fn moeFused(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, h: A, idx: A, wts: A) !?A {
    return moeFusedBehind(sc, m, ly, h, idx, wts, none, true);
}

/// `moeFused`; its down launch is encoded behind what makes `first`, if set.
fn moeFusedBehind(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, h: A, idx: A, wts: A, first: A, comptime grouped: bool) !?A {
    const kf = m.dec.moe_fp4;
    const R = dim(h, 0);
    if (m.batch.moe_nax) |nax| if (dkern.moe_nax.serves(R)) {
        if (try dkern.moe_nax.fused(sc, m, kf, nax, ly, h, idx, wts, &m.tp_units[R - 1], grouped)) |y| return y;
    };
    if (R == 0 or R > tp_moe_cap) return null;
    return dkern.moe_fp4.fused(sc, m, kf, ly, h, idx, wts, &m.tp_units[R - 1], first);
}

/// A block up to its FFN: the stream after attention, the FFN's mix and the
/// normed FFN input.
pub const Mid = struct { x1: A, sf: Split, h: A };

pub fn blockAttn(sc: *Scope, m: *Dsv41Model, st: *State, li: usize, x: A, pre: A, p0: usize, sh: *Shared) !Mid {
    const ly = &m.layers[li];
    const pa = try hcPreNorm(sc, m, x, pre, &ly.hc_attn, ly.attn_norm);
    const sa = pa.sp;
    var h = pa.h;
    h = try attention(sc, m, st, li, h, p0, sh, null);
    const pf = try hcExpandPreNorm(sc, m, x, h, &sa, sa.pre, &ly.hc_ffn, ly.ffn_norm);
    return .{ .x1 = pf.x1, .sf = pf.sp, .h = pf.h };
}

pub fn onehotPre(sc: *Scope, m: *const Dsv41Model, L: usize) !A {
    const hc = m.cfg.dsv4_hc_mult;
    const first = try sc.op2(mlx.mlx_equal, try sc.arange(0, hc), try sc.i(0));
    return sc.broadcast(try sc.astype(first, .float32), &.{ ci(L), ci(hc) });
}

fn asyncEval(x: A) !void {
    const vec = mlx.mlx_vector_array_new_data(&[_]A{x}, 1);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_async_eval(vec));
}

pub fn evalAll(xs: []const A) !void {
    const vec = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    host_watch.enter(.evaluating);
    defer host_watch.leave();
    try mlx.check(mlx.mlx_eval(vec));
}

/// `evalAll` committed, not waited for.
pub fn asyncEvalAll(xs: []const A) !void {
    const vec = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    host_watch.enter(.submitting);
    defer host_watch.leave();
    try mlx.check(mlx.mlx_async_eval(vec));
}

/// The Engram row ids of `ids` (host hash) for the chunk, appended to the history; caller frees. `pictures`: its image
/// positions are a picture's.
pub fn engramIds(m: *const Dsv41Model, gpa: std.mem.Allocator, st: *State, ids: []const u32, pictures: bool) ![]u32 {
    const hs = &(m.hash orelse return &.{});
    const comp_ids = try gpa.alloc(u32, ids.len);
    defer gpa.free(comp_ids);
    for (ids, comp_ids) |t, *o| o.* = m.compressedId(t, pictures);
    const out = try gpa.alloc(u32, ids.len * hs.n_layers * hs.cols());
    errdefer gpa.free(out);
    hs.rows(st.hist.items, comp_ids, out);
    try st.hist.appendSlice(st.gpa, comp_ids);
    return out;
}

/// The rows of a prompt's first read and of the one behind it, each rank's from the same ids.
pub const FirstRead = struct { rows: usize = 0, next: usize = 0 };

/// A state's armed prompt (`armPrompt`), whose later chunks' Engram rows are read while an earlier one runs, and the
/// read of its next chunk.
pub const Armed = struct {
    prompt: []u32,
    /// Absolute end of the chunked rows, including a riding suffix.
    rows: usize,
    ahead: ?*engram.Prefetch = null,
    // The lead decision was made before the first read could warm the page cache.
    first_outer: usize = 0,
    first: FirstRead = .{},
    /// The chunk both ranks run whole (`firstWhole`).
    whole_at: ?usize = null,
    /// The logical next chunk when its prefetch grid holds only this rank's rows.
    split_next: ?struct { at: usize, len: usize } = null,

    fn covers(a: *const Armed, at: usize, len: usize) bool {
        if (a.first.rows != 0) return false;
        const pf = a.ahead orelse return false;
        if (a.split_next) |chunk| if (chunk.at == at) return chunk.len >= len;
        return pf.covers(at, len);
    }

    fn dropAhead(a: *Armed) void {
        if (a.ahead) |p| p.finish();
        a.ahead = null;
    }

    fn deinit(a: *Armed, gpa: std.mem.Allocator) void {
        a.dropAhead();
        gpa.free(a.prompt);
    }
};

/// The paired or separate gate/up and the down projections over the sorted token/expert pairs.
fn expertPlans(cfg: *const Config, rows: usize) [4]gather_nax.Plan {
    const pairs = ci(rows * cfg.num_experts_per_tok);
    const experts: c_int = @intCast(cfg.num_experts);
    const d: c_int = @intCast(cfg.hidden_size);
    const inter: c_int = @intCast(cfg.moe_intermediate_size);
    return .{
        gather_nax.plan(pairs, experts, d, inter, true),
        gather_nax.plan(pairs, experts, d, 2 * inter, false),
        gather_nax.plan(pairs, experts, d, inter, false),
        gather_nax.plan(pairs, experts, inter, d, false),
    };
}

fn regularSharedExperts(cfg: *const Config, rows: usize) bool {
    return rows >= DENSE_ROWS and ggemm.mlxRegular(@intCast(rows), 0, @max(cfg.hidden_size, cfg.moe_intermediate_size));
}

/// Keep the shared linears on regular dense GEMMs and the routed projections on the 4K or 8K tiles.
fn wideExpertShape(cfg: *const Config, rows: usize) bool {
    if (!regularSharedExperts(cfg, rows)) return false;
    const plans = expertPlans(cfg, rows);
    return std.meta.eql(plans, expertPlans(cfg, MOE_ROWS / 2)) or std.meta.eql(plans, expertPlans(cfg, MOE_ROWS));
}

fn halfExpertWidth(m: *const Dsv41Model, rows: usize, span: usize) usize {
    if (rows == 0) return 0;
    if (rows % span == 0 and wideExpertShape(&m.cfg, rows)) return rows;
    if (rows <= MOE_ROWS) return if (rows <= MOE_ROWS / 2) MOE_ROWS / 2 else MOE_ROWS;
    // A ragged half past 8192 rows is a wide chunk's (`halfMax`): it pads to whole spans.
    const spans = (rows + span - 1) / span * span;
    return if (wideExpertShape(&m.cfg, spans)) spans else seq_split.wide_half_rows;
}

/// The largest half of a chunk of `rows` rows: 8192, or 32768 past 16384 rows where a 32768-row
/// expert call runs the 8192-row call's tiles.
fn halfMax(m: *const Dsv41Model, rows: usize) usize {
    const max = seq_split.halfMax(rows);
    return if (max > MOE_ROWS and !wideExpertShape(&m.cfg, max)) MOE_ROWS else max;
}

comptime {
    // A tail is a chunk of its own exactly where the engine merges none into a prompt's last chunk.
    std.debug.assert(seq_split.ride_rows == @import("mlx_serve").bases.run.TAIL_MERGE_MAX);
}

/// Whether the rows of a step of `rows` rows past `end` are a last expert group that joins
/// the one ending at `end`. The group's routes are made with the rows before it, so only its expert call is short.
fn tailRides(rows: usize, end: usize) bool {
    return end != 0 and end < rows and rows - end < seq_split.ride_rows;
}

/// The span past the unsplit layer's expert group that starts at span `k0`: `group` spans on, or half of
/// the spans left where the last group would be too short for the router's regular GEMM.
fn expertGroupEnd(m: *const Dsv41Model, rows: usize, span: usize, n_spans: usize, k0: usize, group: usize) usize {
    const past = (k0 + group) * span;
    const short = past < rows and !ggemm.mlxRegular(@intCast(rows - past), m.cfg.num_experts, m.cfg.hidden_size);
    return if (short) k0 + (n_spans - k0 + 1) / 2 else @min(n_spans, k0 + group);
}

/// Keep a plain split's last expert call intact if its row count changes the arithmetic.
fn retainedExpertTail(m: *const Dsv41Model, rows: usize) usize {
    if (rows <= MOE_ROWS) return 0;
    // The plain split runs 8192-row calls and then the rest.
    const tail = (rows - 1) % MOE_ROWS + 1;
    // Under it the plain split's short last group joins the call before it, so no tail is kept.
    if (tailRides(rows, rows - tail)) return 0;
    if (!regularSharedExperts(&m.cfg, tail)) return tail;
    const plans = expertPlans(&m.cfg, tail);
    for ([_]usize{ MOE_ROWS / 2, MOE_ROWS }) |width| {
        for (plans, expertPlans(&m.cfg, width)) |p, wide| {
            if (std.meta.eql(p, wide)) continue;
            // The double-buffered tiles change the number of row simdgroups and grid order.
            // Each dot still visits K in the same 64-column blocks with the same epilogue.
            if (p.sched != .db or wide.sched != .db or p.bk != wide.bk or @min(p.bm, wide.bm) < 64) break;
        } else return 0;
    }
    return tail;
}

/// What chunk_plan.zig asks of a chunk's halves.
const HalfShape = struct {
    m: *const Dsv41Model,
    rows: usize,
    span: usize,

    pub fn expertRows(h: HalfShape, n: usize) usize {
        return halfExpertWidth(h.m, n, h.span);
    }

    /// Whether the narrower half's rows a rank still run the router's regular GEMM.
    pub fn fits(h: HalfShape, cut: usize) bool {
        const width = seq_split.Rows.init(@min(cut, h.rows - cut), h.span, 0).width;
        return width >= DENSE_ROWS and ggemm.mlxRegular(@intCast(width), h.m.cfg.num_experts, h.m.cfg.hidden_size);
    }
};

/// The least rows of a half that the table cuts (`forms.Form.cut`).
const least_half = 1024;

/// Whether a pass past `WIDE_HALVES` rows ends in a span of 1 to 16 rows, on a pair with BF16 activations: it runs in halves as its neighbor lengths
/// do. Whole on both Macs it took longer, ms to the first token behind 33,200 kept: 959 -> 892 at 8,193 rows, 1,936 -> 1,691 at 16,385, 3,525 -> 3,132 at 30,721.
fn longSpan(m: *const Dsv41Model, rows: usize, span: usize) bool {
    return span == SPAN and rows > WIDE_HALVES and rows <= prompt_chunk and
        rows % span != 0 and rows % span <= region_rows and m.ced_split != null and m.tp.size == 2 and m.act == .bfloat16;
}

/// Normally a span at decode width keeps the pass whole, to preserve a possible f32 partial.
/// For these BF16 prompts wideOut still applies wo_b to a BF16 input. The final piece is
/// incomplete, so seqSumInput sends the actual span's rows with ordinary zero padding.
/// Leave other forms, other spans and the stock wide halves alone.
fn keepWholeForSpan(m: *const Dsv41Model, rows: usize, span: usize) bool {
    if (rows % span == 0 or rows % span > region_rows) return false;
    if (longSpan(m, rows, span)) return stockHalfCut(m, rows, span) == null;
    if (span != SPAN or rows <= 9 * SPAN or rows > 6416) return true;
    const plan = forms.of(rows);
    return !(plan.scatter and (plan.share or plan.cut) and m.ced_split != null and m.act == .bfloat16);
}

/// Only change a pass that would stay whole. Keep complete spans in A
/// and use the original regular router for both halves (seqLogits).
fn shortCut(m: *const Dsv41Model, rows: usize, span: usize) ?usize {
    if (!forms.of(rows).cut or span != SPAN or rows < 2 * least_half or rows >= WIDE_HALVES) return null;
    if (m.ced_split == null or keepWholeForSpan(m, rows, span)) return null;
    if (!ggemm.mlxRegular(@intCast(rows), m.cfg.num_experts, m.cfg.hidden_size)) return null;
    if (rows >= 6144 and stockHalfCut(m, rows, span) != null) return null;
    const a = (rows + span) / (2 * span) * span;
    return if (@min(a, rows - a) >= least_half) a else null;
}

pub fn promptHalfCut(m: *const Dsv41Model, rows: usize, span: usize) ?usize {
    return shortCut(m, rows, span) orelse stockHalfCut(m, rows, span);
}

fn stockHalfCut(m: *const Dsv41Model, rows: usize, span: usize) ?usize {
    if (m.ced_split == null) return null;
    const shape: HalfShape = .{ .m = m, .rows = rows, .span = span };
    const half_max = halfMax(m, rows);
    if (rows > 2 * half_max) return null;
    if (rows % span != 0 and rows % span <= region_rows and !longSpan(m, rows, span)) return null;
    return chunk_plan.cut(rows, span, retainedExpertTail(m, rows), shape, half_max);
}

fn engramRuns(m: *const Dsv41Model, rows: usize, span: usize, r: seq_split.Rows) engram.Positions {
    const cut = promptHalfCut(m, rows, span) orelse return .{ .{ r.start, r.end }, .{ 0, 0 } };
    const a = seq_split.Rows.init(cut, span, m.tp.rank);
    const b = seq_split.Rows.init(rows - cut, span, m.tp.rank);
    return .{ .{ a.start, a.end }, .{ cut + b.start, cut + b.end } };
}

pub fn engramSpec(m: *const Dsv41Model, at: usize, len: usize, ids: []u32, span: usize, rank: ?u32, owned: ?seq_split.Rows) engram.Prefetch.Spec {
    // Keep every hash for the owner reads. Only the positions in runs are handed to this rank's spans.
    const r = owned orelse return .{ .at = at, .len = len, .ids = ids, .prompt_rank = rank };
    const runs = engramRuns(m, len, span, r);
    const count = runs[0][1] - runs[0][0] + runs[1][1] - runs[1][0];
    return .{ .at = at, .len = count, .ids = ids, .runs = runs, .prompt_rank = rank };
}

fn engramCacheTight() bool {
    return engram.cacheTight(system.getAvailableMemBytes(), system.getTotalMemBytes());
}

fn tryFirstGrid(m: *Dsv41Model, a: *Armed, first: FirstRead) bool {
    startFirstGrid(m, a, first, engramCacheTight()) catch |err| {
        log.warn("[dsv41] early Engram read could not start ({s}), reading at the step\n", .{@errorName(err)});
        return false;
    };
    return true;
}

/// Build the ordinary grids on an empty history. Only the forward appends to the live history. A read ahead takes an
/// image position for a picture's on both ranks, whether or not the prompt brings one: a chunk whose own hash differs
/// reads its rows itself.
fn startFirstGrid(m: *Dsv41Model, a: *Armed, first: FirstRead, tight: bool) !void {
    var empty: State = .{ .gpa = m.gpa, .layers = &.{} };
    defer empty.hist.deinit(m.gpa);
    const ids = a.prompt[0..first.rows];
    const rows = try engramIds(m, m.gpa, &empty, ids, true);
    defer m.gpa.free(rows);
    var tables: [engram.MAX_LAYERS]*const engram.Table = undefined;
    for (m.engrams, tables[0..m.engrams.len]) |*e, *t| {
        e.table.pastCache(tight);
        t.* = &e.table;
    }
    const owned = sequenceRows(m, ids.len, m.span);
    const rank = m.tp.rank;
    var cur = engramSpec(m, 0, ids.len, rows, m.span, rank, owned);
    cur.first = true;
    const rest = a.prompt[first.rows..];
    a.ahead = try queueEngramGrids(m, m.gpa, &empty, tables[0..m.engrams.len], cur, first.rows, rest[0..@min(rest.len, first.next)], a, null);
    a.first = first;
}

/// Adopt only the grid of this chunk's own hash and span layout.
fn engramPrefetch(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, tables: []const *const engram.Table, ids: []const u32, rows: []u32, next: usize, owned: ?seq_split.Rows) !*engram.Prefetch {
    const span = m.span;
    const p0 = st.n;
    const p1 = p0 + ids.len;
    const own: ?*Armed = if (st.armed) |*a| a else null;
    const prompt: []const u32 = if (own) |a| a.prompt else &.{};
    const mine = p1 <= prompt.len and std.mem.eql(u32, ids, prompt[p0..p1]);
    const following = if (mine) prompt[p1..][0..@min(prompt.len - p1, next)] else &.{};
    const rank = m.tp.rank;
    const cur = engramSpec(m, p0, ids.len, rows, span, if (ids.len > region_rows) rank else null, owned);
    var adopted: ?*engram.Prefetch = null;
    if (own) |a| {
        const first = a.first;
        a.first = .{};
        a.first_outer = 0;
        if (a.ahead) |pf| {
            if (pf.matchesSpec(cur, span)) {
                // Both grids were queued at admission. The following chunk checks its own hashes when it takes them.
                if (mine and first.rows == ids.len and @min(prompt.len - p1, first.next) == following.len) {
                    if (following.len <= region_rows) a.ahead = null;
                    return pf;
                }
                adopted = pf;
            } else pf.finish();
            a.ahead = null;
        }
    }
    errdefer if (adopted) |pf| pf.finish();
    return queueEngramGrids(m, gpa, st, tables, cur, p1, following, own, adopted);
}

/// Queue the following grid after this one, or behind the forward when the current grid was already read.
fn queueEngramGrids(m: *Dsv41Model, gpa: std.mem.Allocator, st: *const State, tables: []const *const engram.Table, cur: engram.Prefetch.Spec, p1: usize, following: []const u32, own: ?*Armed, adopted: ?*engram.Prefetch) !*engram.Prefetch {
    const hs = &m.hash.?;
    const span = m.span;
    const w = following.len;
    const stride = tables.len * hs.cols();
    const next = try gpa.alloc(u32, if (w > region_rows) w * stride else 0);
    defer gpa.free(next);
    if (next.len > 0) {
        const comp = try gpa.alloc(u32, w);
        defer gpa.free(comp);
        for (following, comp) |t, *o| o.* = m.compressedId(t, true);
        hs.rows(st.hist.items, comp, next);
    }
    const next_owned = sequenceRows(m, w, span);
    const ahead_spec = engramSpec(m, p1, w, next, span, m.tp.rank, next_owned);
    if (own) |a| a.split_next = if (next_owned != null) .{ .at = p1, .len = w } else null;
    if (adopted) |pf| {
        if (next.len > 0) own.?.ahead = try engram.Prefetch.start(gpa, tables, &.{ahead_spec}, hs.cols(), span);
        return pf;
    }
    const pf = try engram.Prefetch.start(gpa, tables, if (next.len > 0) &.{ cur, ahead_spec } else &.{cur}, hs.cols(), span);
    if (next.len > 0) own.?.ahead = pf;
    return pf;
}

/// What a begun layer took of its row beside the window: the rows its caches hold with it and its open pooling group.
pub const Moved = struct {
    comp: usize = 0,
    idx_k: usize = 0,
    pend_kv: A = none,
    pend_gate: A = none,

    fn read(v: *Moved, ls: *const LState) void {
        v.comp = if (ls.comp) |r| r.used else 0;
        v.idx_k = if (ls.idx_k) |r| r.used else 0;
        hold(&v.pend_kv, ls.pend_kv);
        hold(&v.pend_gate, ls.pend_gate);
    }

    pub fn write(v: *const Moved, ls: *LState) void {
        if (ls.comp) |*r| r.used = v.comp;
        if (ls.idx_k) |*r| r.used = v.idx_k;
        hold(&ls.pend_kv, v.pend_kv);
        hold(&ls.pend_gate, v.pend_gate);
    }

    pub fn clear(v: *Moved) void {
        hold(&v.pend_kv, none);
        hold(&v.pend_gate, none);
    }
};

/// A state's layers behind layer 0 as they stand before a step ahead runs them.
pub const Untouched = struct {
    was: [early_work.most_ahead]Moved = @splat(.{}),
    layers: usize,

    pub fn of(st: *const State, layers: usize) Untouched {
        var u: Untouched = .{ .layers = layers };
        for (1..layers) |li| u.was[li].read(&st.layers[li]);
        return u;
    }

    /// Puts what the layers moved into `moved` and `st` back to what it was.
    pub fn back(u: *Untouched, st: *State, moved: *[early_work.most_ahead]Moved) void {
        for (1..u.layers) |li| {
            moved[li].read(&st.layers[li]);
            u.was[li].write(&st.layers[li]);
            u.was[li].clear();
        }
    }
};

/// A state before a plain step, for running that step again. The step's window rows lie past the end and its other rows past those
/// in use, where the second run writes the same places.
pub const Before = struct {
    layers: []Moved,
    n: usize,
    hist: usize,

    pub fn of(gpa: std.mem.Allocator, st: *const State) !Before {
        const layers = try gpa.alloc(Moved, st.layers.len);
        for (layers, st.layers) |*v, *ls| {
            v.* = .{};
            v.read(ls);
        }
        return .{ .layers = layers, .n = st.n, .hist = st.hist.items.len };
    }

    /// Once, behind one plain step. A full `State.late` stays short of the row the step dropped, whose place the second run needs.
    pub fn back(b: *const Before, st: *State) void {
        std.debug.assert(st.n == b.n + 1);
        for (b.layers, st.layers) |*v, *ls| v.write(ls);
        st.n = b.n;
        st.hist.shrinkRetainingCapacity(b.hist);
        if (st.ds.len > 0) _ = mlx.mlx_array_free(st.late.pop().?.main);
    }

    pub fn deinit(b: *Before, gpa: std.mem.Allocator) void {
        for (b.layers) |*v| v.clear();
        gpa.free(b.layers);
    }
};

/// The first layers of a request's next plain step, submitted before the host knew its token: what the last of them hands down.
/// Their window rows lie past the state's end, in the ring's slack, and their compressed rows and keys past the rows in use,
/// where the next write of those positions replaces them. What else a layer moves stands here until a step takes the layers
/// (`adopt`). So a begun part that is not used is only let go.
pub const Begun = struct {
    x: A = none,
    pre: A = none,
    topk: A = none,
    cand: A = none,
    layers: usize = 1,
    /// Of layer `li` at `[li]`; layer 0 moves nothing but its window.
    moved: [early_work.most_ahead]Moved = @splat(.{}),
    /// The tables' rows, where a begun layer reads the first's.
    late: ?*late_rows.Late = null,

    pub fn clear(b: *Begun) void {
        for ([_]*A{ &b.x, &b.pre, &b.topk, &b.cand }) |x| hold(x, none);
        for (&b.moved) |*v| v.clear();
        if (b.late) |l| l.close();
        b.late = null;
        b.layers = 1;
    }

    /// The state goes on behind the begun layers.
    pub fn adopt(b: *const Begun, st: *State) void {
        for (1..b.layers) |li| b.moved[li].write(&st.layers[li]);
    }
};

/// How many of its `ahead` layers a plain step can begin where `canBegin` lets it begin layer 0. The first table's row can come
/// late. A second table's cannot, and a layer the drafter reads is left to the step.
pub fn aheadLayers(m: *const Dsv41Model) usize {
    var n: usize = @min(m.ahead, m.n_layers -| 1, early_work.most_ahead);
    var shapes: [engram.MAX_LAYERS]late_rows.Shape = undefined;
    const late = lateShapes(m, 1, &shapes).len > 0;
    for (m.engrams, 0..) |*e, ek| if (e.layer < n and (ek != 0 or !late)) {
        n = e.layer;
    };
    if (m.dspark) |*d| for (0..n) |li| if (d.target(li) != null) {
        n = li;
        break;
    };
    return @max(n, 1);
}

/// Whether layer 0 of `st`'s next row can run ahead: it moves nothing but its window, and reads no table. A state
/// stays `armed` past its prompt, which says nothing here: what a prompt reads ahead are table rows.
pub fn canBegin(m: *const Dsv41Model, st: *const State) bool {
    if (m.n_layers < 2 or m.ratio(0) != 0) return false;
    if (st.ablation != null or st.verify != null or st.decoder_stale) return false;
    for (m.engrams) |e| if (e.layer == 0) return false;
    return if (m.dspark) |*d| d.target(0) == null else true;
}

/// The stream and mix entering layer 0 for the tokens `ids` (int32 `[L]`, evaluated or not), into `sp`'s only span.
pub fn enterTokens(sc: *Scope, m: *Dsv41Model, sp: *const Spans, ids: A) !void {
    const L = ci(dim(ids, 0));
    const hc = m.cfg.dsv4_hc_mult;
    if (L == 1 and m.embed.s.ctx == null and !lone_start.off) {
        // One gather of the row's copies, and the mix from the host: MLX's copy and the mix's four small launches are gone.
        const rows = try m.embed.rows(sc, try sc.broadcast(ids, &.{ci(hc)}), m.act);
        hold(&sp.xs[0], try sc.reshape(rows, &.{ 1, ci(hc), ci(m.cfg.hidden_size) }));
        const first = try sc.a.alloc(f32, hc);
        defer sc.a.free(first);
        for (first, 0..) |*v, i| v.* = if (i == 0) 1 else 0;
        hold(&sp.pres[0], try sc.keep(mlx.mlx_array_new_data(first.ptr, &[_]c_int{ 1, ci(hc) }, 2, .float32)));
        lone_start.ran[1] += 1;
        return;
    }
    const emb = try m.embed.rows(sc, ids, m.act);
    hold(&sp.xs[0], try sc.broadcast(try sc.expand(emb, 1), &.{ L, ci(hc), ci(m.cfg.hidden_size) }));
    hold(&sp.pres[0], try onehotPre(sc, m, dim(ids, 0)));
}

/// Submits the first `layers` layers (`aheadLayers`) of the plain step after `st`'s last one, on the token `id` (int32 `[1]`)
/// that step picked. The state stays as it is. `out.late`: the tables' rows, where one of the layers reads the first's.
pub fn beginStep(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, id: A, layers: usize, out: *Begun) !void {
    std.debug.assert(canBegin(m, st) and layers <= early_work.most_ahead);
    m.ablation = try .one(gpa, st);
    defer m.ablation.close(gpa);
    var held: [4]A = @splat(none);
    defer for (&held) |*x| hold(x, none);
    var sp = spansOf(&held, 1, 1, 1, st.n);
    {
        var sc = Scope.init(gpa, m.s);
        defer sc.deinit();
        try enterTokens(&sc, m, &sp, id);
        var sh: Shared = .{};
        var pre = sp.pres[0];
        const x = try block(&sc, m, st, 0, sp.xs[0], &pre, st.n, &sh);
        try asyncEvalAll(&.{ x, pre, st.layers[0].win.buf });
        hold(&sp.xs[0], x);
        hold(&sp.pres[0], pre);
    }
    if (layers > 1) {
        sp.lone = compiledAt(m, 1);
        sp.late = out.late;
        // Behind layer 0's sums.
        if (out.late) |l| try l.send(0, clusterHooks().tp_gather orelse return error.DsvTpNotJoined);
        var was: Untouched = .of(st, layers);
        defer was.back(st, &out.moved);
        out.layers = layers;
        try runLayers(m, gpa, st, &sp, &held, 1, layers);
        var ev: std.ArrayList(A) = .empty;
        defer ev.deinit(gpa);
        for (held) |x| if (x.ctx != null) try ev.append(gpa, x);
        for (1..layers) |li| try appendLayerState(gpa, &ev, &st.layers[li]);
        try asyncEvalAll(ev.items);
    }
    for ([_]*A{ &out.x, &out.pre, &out.topk, &out.cand }, held) |to, x| hold(to, x);
}

/// The tables' shapes in `out`, for the rows of `users` tokens that come late; none unless every table's can.
pub fn lateShapes(m: *const Dsv41Model, users: usize, out: *[engram.MAX_LAYERS]late_rows.Shape) []const late_rows.Shape {
    const nc = users * if (m.hash) |*hs| hs.cols() else return out[0..0];
    for (m.engrams, 0..) |*e, ek| out[ek] = late_rows.Shape.of(&e.table, nc) orelse return out[0..0];
    return out[0..m.engrams.len];
}

/// The table rows of the token after `st`'s last one, for the layers that wait for them. The history stays as it is.
pub fn lateSource(m: *Dsv41Model, st: *const State) late_rows.Source {
    var s: late_rows.Source = .{ .ctx = m, .start = &startRow, .at = st.n, .rank = m.tp.rank };
    s.keep(st.hist.items);
    return s;
}

/// The table rows of the token after each state's last one, for a step of all of them: one grid, as `batch.run` reads it.
pub fn lateSourceOf(m: *Dsv41Model, states: []const *const State) late_rows.Source {
    var s: late_rows.Source = .{ .ctx = m, .start = &startRows, .at = 0, .rank = m.tp.rank };
    for (states) |st| s.keep(st.hist.items);
    return s;
}

const most_rows = engram.MAX_LAYERS * engram.MAX_COLS;

/// Request `k`'s table rows for the token `id`. Reads nothing of a state: MLX's thread may run it while the host builds.
fn rowsOf(m: *const Dsv41Model, s: *const late_rows.Source, k: usize, id: u32, own: []u32) void {
    const hs = &m.hash.?;
    const hist = s.hist(k);
    hs.rows(hist, &.{m.compressedId(id, false)}, own);
    if (late_rows.planted == .old) {
        var old: [most_rows]u32 = undefined;
        hs.rows(hist[0 .. hist.len - 1], &.{hist[hist.len - 1]}, old[0..own.len]);
        @memcpy(own[hs.cols()..], old[hs.cols()..own.len]);
    }
}

fn tablesOf(m: *const Dsv41Model, out: *[engram.MAX_LAYERS]*const engram.Table) []const *const engram.Table {
    for (m.engrams, out[0..m.engrams.len]) |*e, *x| x.* = &e.table;
    return out[0..m.engrams.len];
}

fn startRow(s: *const late_rows.Source, ids: []const u32) !*engram.Prefetch {
    const m: *Dsv41Model = @ptrCast(@alignCast(s.ctx));
    const cols = m.hash.?.cols();
    var rows: [most_rows]u32 = undefined;
    const own = rows[0 .. m.engrams.len * cols];
    rowsOf(m, s, 0, ids[0], own);
    var tables: [engram.MAX_LAYERS]*const engram.Table = undefined;
    return .start(std.heap.c_allocator, tablesOf(m, &tables), &.{engramSpec(m, s.at, 1, own, m.span, null, null)}, cols, m.span);
}

fn startRows(s: *const late_rows.Source, ids: []const u32) !*engram.Prefetch {
    const m: *Dsv41Model = @ptrCast(@alignCast(s.ctx));
    const cols = m.hash.?.cols();
    const each = m.engrams.len * cols;
    var rows: [late_rows.most_users * most_rows]u32 = undefined;
    for (ids, 0..) |id, k| rowsOf(m, s, k, id, rows[k * each ..][0..each]);
    var tables: [engram.MAX_LAYERS]*const engram.Table = undefined;
    return .start(std.heap.c_allocator, tablesOf(m, &tables), &.{.{ .at = 0, .len = ids.len, .ids = rows[0 .. ids.len * each] }}, cols, ids.len);
}

/// What a lone request's plain step does past `extendLast`: it goes on behind the layers submitted early, and picks its
/// token on the ranks' own columns under `mask`, or by the host's `sampler`, which knows the mask itself. `twin`: gets the pick once more, submitted with it, for another thread to look at.
pub const Solo = struct { begun: ?*const Begun, mask: A, twin: ?*A = null, sampler: ?*const early_work.Sampler = null };

/// A plain step of one token that ends in the picked id (int32 `[1]`), submitted and not waited for. The caller frees it.
pub fn stepPick(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, id: u32, solo: *const Solo) !A {
    return extendChunk(m, gpa, st, &.{id}, .last, 0, .{}, solo);
}

/// One pass over `ids` at the state's end: a prompt chunk whose next one is `next` rows (0: none), or a decode-width
/// step. `pics`: the rows of its image positions. `solo`: a plain step that ends in its pick.
fn extendChunk(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, ids: []const u32, want: Want, next: usize, pics: images.Rows, solo: ?*const Solo) !A {
    if (want == .encode and m.ced_split == null) return error.Dsv41EncodeUnsupported;
    const c = &m.cfg;
    const L = ids.len;
    const tail = cedTail(m, st, L, want);
    // An encode-only pass omits decoder layers.
    const rider = m.rider;
    if (want == .encode) m.rider = null;
    defer m.rider = rider;
    if (st.decoder_stale and want != .encode and tail == null) return error.Dsv41DecodeOnStaleState;
    m.ablation = try .one(gpa, st);
    defer m.ablation.close(gpa);
    const p0 = st.n;
    const hc = c.dsv4_hc_mult;
    const d = c.hidden_size;
    const span = m.span;
    const eng_on = m.engrams.len > 0;
    const eng_owned = if (eng_on) sequenceRows(m, L, span) else null;
    const eng_tables = try gpa.alloc(*const engram.Table, m.engrams.len);
    defer gpa.free(eng_tables);
    for (eng_tables, m.engrams) |*t, *e| t.* = &e.table;
    // The chunk's Engram row ids are hashed and their read started first, before the phase change, the embedding and the
    // spans' setup. The thread copies the ids and the tables it is handed, so nothing it reads depends on what follows.
    if (L > region_rows) {
        // A prompt chunk's codes go past the page cache while the cache has no room for them.
        const tight = eng_on and engramCacheTight();
        for (m.engrams) |*e| e.table.pastCache(tight);
    }
    const begun = if (solo) |o| o.begun else null;
    const late = if (begun) |b| b.late else null;
    if (late) |l| {
        l.taken = true;
        try st.hist.append(st.gpa, m.compressedId(ids[0], false));
    }
    const eng_ids = if (late != null) try gpa.alloc(u32, 0) else try engramIds(m, gpa, st, ids, pics.keys.len > 0);
    if (eng_ids.len > 0) if (st.pass_marks) |times| pass_trace.mark(&times.data, .hashes);
    defer gpa.free(eng_ids);
    const prefetch: ?*engram.Prefetch = if (eng_on and late == null) try engramPrefetch(m, gpa, st, eng_tables, ids, eng_ids, next, eng_owned) else null;
    defer if (prefetch) |pf| {
        const kept = if (st.armed) |*a| a.ahead == pf else false;
        if (!kept) pf.finish();
    };

    // What crosses layers: each span's stream and mix, the picks attention layers hand down; then the same for the
    // replay tail's spans when the chunk has one (+ 4: `Spans.whole`'s two slots for the chunk's spans and two for the
    // tail's).
    const n_spans = (L + span - 1) / span;
    const n_tail = if (tail) |t| (t + span - 1) / span else 0;
    const held = try gpa.alloc(A, (n_spans + n_tail) * 4 + 4);
    defer {
        for (held) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        gpa.free(held);
    }
    @memset(held, none);
    var sp = spansOf(held, n_spans, span, L, p0);
    sp.whole = held[held.len - 4 ..][0..2];
    sp.ncols = if (m.hash) |*hs| hs.cols() else 0;
    var img: A = none;
    defer hold(&img, none);
    if (begun) |b| {
        for ([_]*A{ &sp.xs[0], &sp.pres[0], &sp.topks[0], &sp.cands[0] }, [_]A{ b.x, b.pre, b.topk, b.cand }) |to, x| hold(to, x);
        b.adopt(st);
    } else {
        var sc = Scope.init(gpa, m.s);
        defer sc.deinit();
        var emb = try m.embed.rows(&sc, try sc.ints(@ptrCast(ids), &.{ci(L)}), m.act);
        if (pics.keys.len > 0) {
            const spliced = try images.splice(&sc, emb, ids, c.image_token_id, pics);
            emb = spliced.emb;
            hold(&img, spliced.mask);
            sp.img = img;
            st.pictures.add(pics.keys);
        }
        for (0..n_spans) |k| {
            const lo, const hi = sp.bounds(k);
            hold(&sp.xs[k], try sc.broadcast(try sc.expand(try sc.slice(emb, 0, lo, hi), 1), &.{ ci(hi - lo), ci(hc), ci(d) }));
            hold(&sp.pres[k], try onehotPre(&sc, m, hi - lo));
        }
    }

    var flight: EngramFlight = .{ .layers = m.engrams, .pass_marks = st.pass_marks };
    defer flight.deinit();
    sp.flight = &flight;
    sp.prefetch = prefetch;
    sp.late = late;
    sp.lone = L == 1 and tail == null and pics.keys.len == 0 and compiledAt(m, 1);
    if (eng_owned) |r| sp.grid = .{ .at = p0, .first = r.start / span };

    const enc_hi = if (tail != null or want == .encode) m.ced_split.? else m.n_layers;
    var ced_rows: A = none;
    defer hold(&ced_rows, none);
    var replay_in: ReplayIn = .{ .rows = tail orelse 0 };
    defer replay_in.deinit();
    if (tail != null or want == .encode) sp.ced = &ced_rows;
    if (tail != null) sp.replay = &replay_in;
    // A plain step's row waits beside those of the steps before it (`State.late`), as a group's do.
    const later = L == 1 and tail == null and want == .last and st.ds.len > 0;
    if (!later) try dspark.catchUp(m, gpa, &.{st});
    // The drafter's main rows of the spans that run the decoder, where every target layer is (`cedSplit`).
    const targets: usize = if (st.ds.len > 0) m.dspark.?.targets.len else 0;
    const main = try gpa.alloc(A, targets * if (tail != null) n_tail else if (want == .encode) 0 else n_spans);
    defer {
        for (main) |*x| hold(x, none);
        gpa.free(main);
    }
    @memset(main, none);
    if (tail == null) sp.main = main;
    sp.streams = sp.lone and dkern.ends.servesMain(m, targets);
    const first: usize = if (begun) |b| b.layers else 0;
    // The begun layers had the first table's row.
    if (late != null) flight.sent[0] = true;
    // Behind the begun layers the next one's table rows are the first thing the link carries.
    if (first > 0) try sp.sendEngram(first - 1);
    try runLayers(m, gpa, st, &sp, held, first, enc_hi);
    if (want == .encode) {
        try cedCompressFrom(m, gpa, st, &sp, enc_hi, ced_rows);
        st.decoder_stale = true;
        st.n = p0 + L;
        var ev: std.ArrayList(A) = .empty;
        defer ev.deinit(gpa);
        for (st.layers) |*ls| try appendLayerState(gpa, &ev, ls);
        try asyncEvalAll(ev.items);
        return none;
    }
    if (tail) |tl| {
        var tsp = spansOf(held[n_spans * 4 ..], n_tail, span, tl, p0 + L - tl);
        var tsc = Scope.init(gpa, m.s);
        defer tsc.deinit();
        tsp.img = try sp.imgOf(&tsc, L - tl, L);
        tsp.whole = held[held.len - 2 ..][0..2];
        tsp.floor = tsp.p0;
        tsp.main = main;
        try cedReplayIn(m, gpa, st, &sp, &tsp, enc_hi, ced_rows, &replay_in);
        try runLayers(m, gpa, st, &tsp, held, enc_hi, m.n_layers);
        sp = tsp;
        st.decoder_stale = false;
    }
    st.n = p0 + L;

    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    if (main.len > 0) {
        const rows = try gpa.alloc(A, sp.xs.len);
        defer gpa.free(rows);
        for (rows, 0..) |*x, k| {
            const of = main[k * targets ..][0..targets];
            x.* = if (sp.streams) try dkern.ends.mainRows(&sc, m, m.dec.ends.main, of) else try sc.concat(of, -1);
        }
        const all = try sc.concat(rows, 0);
        if (later) try st.keepLate(all, 0, c.sliding_window) else try dspark.commitMain(&sc, m, st, all, sp.p0);
    }
    // The final collapse uses the last layer's FFN mix.
    var h: A = undefined;
    var normed: ?A = null;
    sc.lone = sp.lone;
    if (want == .last) {
        const k = sp.xs.len - 1;
        const rows = dim(sp.xs[k], 0);
        if (sc.lone) normed = try dkern.ends.last(&sc, m, m.dec.ends.last, sp.xs[k], sp.pres[k]);
        if (normed == null) h = try hcCollapse(&sc, try sc.slice(sp.xs[k], 0, rows - 1, rows), try sc.slice(sp.pres[k], 0, rows - 1, rows));
    } else {
        var parts: std.ArrayList(A) = .empty;
        defer parts.deinit(gpa);
        for (sp.xs, sp.pres) |x, pre| try parts.append(gpa, try hcCollapse(&sc, x, pre));
        h = try sc.concat(parts.items, 0);
    }
    // A sampler needs every logit, so the short head serves greedy steps only.
    const greedy = if (solo) |o| o.sampler == null else false;
    // The launch above serves the release's width only, the short head others too.
    if (sc.lone and normed == null and greedy and m.head_part.upper != null) normed = try sc.rms(h, m.norm, c.rms_norm_eps);
    const short = if (normed != null and greedy) try dspark.shortHead(&sc, m, st, normed.?, solo.?.mask) else null;
    const logits = short orelse blk: {
        const part = if (normed) |xn| try vocabPart(&sc, &m.head_part, xn) else try headOf(&sc, m, h);
        const o = solo orelse break :blk try headJoin(&sc, m, part);
        break :blk if (o.sampler) |x| try dspark.drawnHead(&sc, m, part, x) else try dspark.greedyHead(&sc, m, part, o.mask);
    };
    var ev: std.ArrayList(A) = .empty;
    defer ev.deinit(gpa);
    try ev.append(gpa, logits);
    for (st.layers) |*ls| try appendLayerState(gpa, &ev, ls);
    // Unevaluated, the row would hold every copy of the stream it averages.
    if (later) try ev.append(gpa, st.late.getLast().main) else for (st.ds) |ring| try ev.append(gpa, ring.buf);
    if (solo) |o| if (o.twin) |to| {
        hold(to, try sc.reshape(logits, &.{ 1, 1 }));
        try ev.append(gpa, to.*);
    };
    try asyncEvalAll(ev.items);
    if (st.pass_marks) |times| pass_trace.mark(&times.data, .handed);
    return sc.out(logits);
}

/// Layers [lo, hi) over every span of `sp`, one layer at a time; `held` is every array crossing
/// layers, evaluated per layer when there are several spans.
pub fn runLayers(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, sp: *const Spans, held: []A, lo: usize, hi: usize) !void {
    const n_spans = sp.xs.len;
    // Wide spans run a layer's row-wise stages over the whole chunk, attention's core per span.
    const wide = n_spans > 1 and sp.span > region_rows;
    const seq = if (wide and sp.floor == null) sequenceRows(m, sp.L, sp.span) else null;
    // A pass that stays whole, or whose ablation keeps it in one piece, has another form than the table's.
    if (seq != null and m.ablation.parts.len == 0) forms.note(sp.L);
    // The kept projection outputs: a kept set no wide layer of this pass took is let go at its end.
    defer tkeep.drop();
    var first_layer = lo;
    if (seq != null and lo < hi and lo < (m.ced_split orelse 0)) if (promptHalfCut(m, sp.L, sp.span)) |cut| {
        first_layer = @min(hi, m.ced_split.?);
        try runHalfLayers(m, gpa, st, sp, held, lo, first_layer, cut);
    };
    var ahead: ?Ahead = null;
    defer if (ahead) |*a| a.sc.deinit();
    for (first_layer..hi) |li| {
        if (!wide) try sp.sendEngram(li);
        if (wide) {
            ahead = try wideLayer(m, gpa, st, sp, li, li + 1 < hi, seq, &ahead);
        } else for (0..n_spans) |k| {
            // A span's intermediates are dropped as soon as it is built, so the
            // layer's evaluation frees each one when its consumers are done.
            var sc = Scope.init(gpa, m.s);
            defer sc.deinit();
            sc.lone = sp.lone;
            sc.patient = sp.behindRead(li);
            var x = try spanIn(&sc, m, sp, li, k);
            sc.lone = false;
            const lo_k, const hi_k = sp.bounds(k);
            var sh: Shared = .{ .topk = sp.topks[k], .cand = sp.cands[k], .floor = sp.floor, .img = try sp.imgOf(&sc, lo_k, hi_k) };
            var pre = sp.pres[k];
            x = try block(&sc, m, st, li, x, &pre, sp.p0 + k * sp.span, &sh);
            hold(&sp.xs[k], x);
            hold(&sp.pres[k], pre);
            hold(&sp.topks[k], sh.topk);
            hold(&sp.cands[k], sh.cand);
        }
        const decode = n_spans == 1 and sp.L <= region_rows;
        if (n_spans > 1 or (decode and li + 1 < hi and handsOver(m, sp.lone, li - lo))) {
            var ev: std.ArrayList(A) = .empty;
            defer ev.deinit(gpa);
            for (held) |x| if (x.ctx != null) try ev.append(gpa, x);
            try appendLayerState(gpa, &ev, &st.layers[li]);
            // a wide layer with a wide one after it is committed, not waited for: the next layer's start
            // (its graph, its read-ahead's first buffers) runs under this one's tail.
            if (wide and li + 1 < hi) {
                const vec = mlx.mlx_vector_array_new_data(ev.items.ptr, ev.items.len);
                defer _ = mlx.mlx_vector_array_free(vec);
                try mlx.check(mlx.mlx_async_eval(vec));
                if (st.pass_marks) |h| h.layer(li);
                continue;
            }
            // A decode step's graph takes the host about as long as the GPU
            // takes to run it: hand the layers over as they are built (`handsOver`).
            if (decode) try asyncEvalAll(ev.items) else try evalAll(ev.items);
            if (st.pass_marks) |h| h.layer(li);
        }
    }
}

/// Whether a decode step hands its layers built so far to the GPU behind this one, `before` layers of the pass before it: each
/// layer, or in a step of `few` rows the first and every `m.stride`-th behind it. The step's end takes what is left. It
/// joins link calls, so both ranks must ask with the same facts.
pub fn handsOver(m: *const Dsv41Model, few: bool, before: usize) bool {
    return !few or before % m.stride == 0;
}

test "dsv41_tp lone row: its step hands over the first layer and every fourth behind it, other steps each layer" {
    var m: Dsv41Model = undefined;
    m.stride = hand_over;
    for (0..40) |i| {
        try std.testing.expectEqual(i % 4 == 0, handsOver(&m, true, i));
        try std.testing.expect(handsOver(&m, false, i));
    }
    m.stride = 1;
    for (0..40) |i| try std.testing.expect(handsOver(&m, true, i));
}

/// The rows from which on the ranks share a chunk's rows between them. Fewer run whole on both, which was quicker at 286 to 509 rows, unless the
/// table shares them (`forms.Form.share`).
/// The kernel classes `sequenceRows` keeps have most lengths from 1024 rows to here run whole anyway.
const split_rows = 7 * SPAN + 1;

fn sequenceRows(m: *const Dsv41Model, rows: usize, span: usize) ?seq_split.Rows {
    if (rows <= span or span <= region_rows) return null;
    if (keepWholeForSpan(m, rows, span)) return null;
    const r = seq_split.Rows.init(rows, span, m.tp.rank);
    // A cut must also select the matching Engram grid before runLayers.
    if (shortCut(m, rows, span) != null) return r;
    if (span == SPAN and forms.of(rows).share) return r;
    if (rows < split_rows) return null;
    // Keep the baseline dense projection and router kernel classes at their row-count crossovers.
    if (rows >= DENSE_ROWS and r.width < DENSE_ROWS) return null;
    const n = m.cfg.num_experts;
    const k = m.cfg.hidden_size;
    if (ggemm.mlxRegular(@intCast(rows), n, k) != ggemm.mlxRegular(@intCast(r.width), n, k)) return null;
    return r;
}

test "dsv41_tp: a chunk of up to seven spans runs whole on both ranks, one of two wide halves is shared" {
    defer forms.force(null);
    forms.force(.{});
    var m: Dsv41Model = undefined;
    m.tp = .{ .rank = 0, .size = 2 };
    m.cfg = .{ .num_experts = 384, .hidden_size = 5120 };
    for ([_]struct { usize, bool }{ .{ 273, false }, .{ 400, false }, .{ 512, false }, .{ 544, false }, .{ 1000, false }, .{ 1632, false }, .{ 1792, false }, .{ 3584, true } }) |c|
        try std.testing.expectEqual(c[1], sequenceRows(&m, c[0], SPAN) != null);
}

const Half = struct {
    sp: Spans,
    rows: seq_split.Rows,

    fn attention(h: *const Half, sc: *Scope, m: *Dsv41Model, st: *State, li: usize, in: WideInput, under: ?*HalfUnder) !A {
        var tmp = Scope.init(sc.a, sc.s);
        defer tmp.deinit();
        const sum = try wideAttention(&tmp, m, st, &h.sp, li, in, h.rows, under, null);
        return sc.keep(tmp.out(sum));
    }

    /// The experts' part (`halfExperts`); `expertSum` starts its sum.
    fn expertPart(h: *const Half, sc: *Scope, m: *Dsv41Model, li: usize, in: SeqMoeIn, rides: bool) !A {
        var tmp = Scope.init(sc.a, sc.s);
        defer tmp.deinit();
        return sc.keep(tmp.out(try halfExperts(&tmp, m, &h.sp, li, in, rides)));
    }

    fn expertSum(h: *const Half, sc: *Scope, m: *Dsv41Model, part: A) !A {
        var tmp = Scope.init(sc.a, sc.s);
        defer tmp.deinit();
        return sc.keep(tmp.out(try halfMoeSum(&tmp, m, h.rows, part, h.sp.scatter())));
    }
};

/// Both views write directly into the chunk's span slots. Each has its own cached whole stream.
fn halfViews(sp: *const Spans, cut: usize, rank: u32, whole: *[4]A) [2]Half {
    var halves: [2]Half = undefined;
    var grid_slot: usize = 0;
    for (&halves, [2]usize{ 0, cut }, [2]usize{ cut, sp.L }, 0..) |*half, start, end, i| {
        const first = start / sp.span;
        const past = (end + sp.span - 1) / sp.span;
        const r = seq_split.Rows.init(end - start, sp.span, rank);
        half.* = .{ .rows = r, .sp = .{
            .chunk_rows = sp.L,
            .half = if (i == 0) .a else .b,
            .xs = sp.xs[first..past],
            .pres = sp.pres[first..past],
            .topks = sp.topks[first..past],
            .cands = sp.cands[first..past],
            .span = sp.span,
            .L = end - start,
            .p0 = sp.p0 + start,
            .whole = whole[2 * i ..][0..2],
            .ncols = sp.ncols,
            .prefetch = sp.prefetch,
            .flight = sp.flight,
            .grid = .{ .at = sp.p0, .first = if (sp.grid != null) r.start / sp.span else 0, .slot = grid_slot },
        } };
        grid_slot += if (sp.grid != null) (r.len() + sp.span - 1) / sp.span else past - first;
    }
    return halves;
}

/// `halfViews`, each with its rows of the picture mask, which are `sc`'s.
fn pictureHalves(sc: *Scope, sp: *const Spans, cut: usize, rank: u32, whole: *[4]A) ![2]Half {
    var halves = halfViews(sp, cut, rank, whole);
    halves[0].sp.img = try sp.imgOf(sc, 0, cut);
    halves[1].sp.img = try sp.imgOf(sc, cut, sp.L);
    return halves;
}

fn runHalfLayers(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, sp: *const Spans, held: []A, lo: usize, hi: usize, cut: usize) !void {
    var views = Scope.init(gpa, m.s);
    defer views.deinit();
    var whole: [4]A = @splat(none);
    defer for (&whole) |*w| hold(w, none);
    for (sp.whole) |*w| hold(w, none);
    var a, var b = try pictureHalves(&views, sp, cut, m.tp.rank, &whole);
    b.sp.expert_tail = retainedExpertTail(m, sp.L);
    if (shortCut(m, sp.L, sp.span) != null) {
        a.sp.parent_rows = sp.L;
        b.sp.parent_rows = sp.L;
    }

    // An encode pass ends in CED's compressor at layer `hi`. Its rows cross in place of the stream, and in a replaying
    // chunk the rows its decoder replays with them.
    const ced = if (hi == m.ced_split and m.layers[hi].comp != null and replayFits(sp, &b)) sp.ced else null;

    var lead = Scope.init(gpa, m.s);
    defer lead.deinit();
    var pre_a: WideInput = undefined;
    for (lo..hi) |li| {
        var sc = Scope.init(gpa, m.s);
        defer sc.deinit();
        if (li == lo) pre_a = try wideInput(&lead, m, &a.sp, li, a.rows);
        try sp.sendEngram(li);
        // On an index layer B's input is built under A's first picks gather and A's routes
        // under B's; elsewhere A's routes keep their place ahead of B's attention.
        const picks_layer = m.layers[li].idx != null and m.ratio(li) > 0;
        var under_b: HalfUnder = .{ .sc = &sc, .m = m, .li = li, .half = &b };
        const attn_a = try a.attention(&sc, m, st, li, pre_a, if (picks_layer) &under_b else null);
        const pre_b = under_b.input orelse try wideInput(&sc, m, &b.sp, li, b.rows);
        var under_a: HalfUnder = .{ .sc = &sc, .m = m, .li = li, .half = &a, .a = .{ .in = &pre_a, .attn = attn_a } };
        if (!picks_layer) try under_a.run();
        // B reads the window, compressed rows and index keys that A appended at this layer.
        const attn_b = try b.attention(&sc, m, st, li, pre_b, if (picks_layer) &under_a else null);
        if (under_a.routes == null) try under_a.run();
        const route_a = under_a.routes.?;
        const last = li + 1 == hi;
        // A's experts run in two parts with B's FFN side between them. B's attention sum crosses under A's gate
        // and up gathers, and B's MoE input and routes cross under A's down gathers. A's MoE sum then crosses
        // under B's gate and up gathers. The words are the same: only the order of work and collectives changes.
        const part_a = try a.expertPart(&sc, m, li, route_a.in, false);
        const route_b = try seqRoutes(&sc, m, &b.sp, li, b.rows, pre_b.x, attn_b, &pre_b.pa.sp);
        const moe_a = try a.expertSum(&sc, m, part_a);
        const part_b = try b.expertPart(&sc, m, li, route_b.in, true);

        try seqFinish(&sc, &a.sp, a.rows, route_a.pf, moe_a, last and ced == null);

        // A's next projections cross under B's down gathers. B's MoE sum crosses under A's next attention.
        lead.deinit();
        lead = Scope.init(gpa, m.s);
        if (!last) pre_a = try wideInput(&lead, m, &a.sp, li + 1, a.rows);
        const moe_b = try b.expertSum(&sc, m, part_b);
        try seqFinish(&sc, &b.sp, b.rows, route_b.pf, moe_b, last and ced == null);
        if (last) if (ced) |slot| {
            // A's rows are projected after B's MoE sum is issued, so they run while it crosses.
            const rows_a = try cedHalf(&sc, m, sp, &a, hi);
            hold(slot, try sc.concat(&.{ rows_a, try cedHalf(&sc, m, sp, &b, hi) }, 0));
            // The replayed rows cross under CED's pooling.
            if (sp.replay) |r| try replayRows(&sc, m, &b, r);
        };
        var ev: std.ArrayList(A) = .empty;
        defer ev.deinit(gpa);
        try appendLayerState(gpa, &ev, &st.layers[li]);
        if (last) for (held) |x| if (x.ctx != null) try ev.append(gpa, x);
        // The pass's last layer is committed, not waited for, as every other: the host builds what follows (the replay,
        // CED's pooling, the next pass up to its first commit) while the GPU runs it, and MLX orders every reader of
        // its arrays behind it.
        try asyncEvalAll(ev.items);
        if (st.pass_marks) |h| h.layer(li);
    }
}

/// `two`: this rank's stream and mixes in two pieces of rows (`RowCut`), in place of `x` and `pa`.
const WideInput = struct { x: A, pa: Normed, src: SeqAttnIn, two: ?TwoIn = null };

const no_normed: Normed = .{ .h = none, .sp = no_split };
const no_split: Split = .{ .pre = none, .post = none, .comb = none };

/// A rank's padded rows `[0, width)` in two pieces of whole spans, `[0, at)` and `[at, width)`. A piece's arrays have one shape on both ranks, so each can
/// cross. A piece takes the kernel of all its rank's rows (`Lin.applyAs`), and every piece must have more than `SPAN` rows: from there on MLX adds an FP8
/// product of 1,792 outputs or more in one run over K, of fewer rows in up to four, which rounds otherwise.
const RowCut = struct {
    at: usize,
    width: usize,

    /// Of a pass of `total` rows.
    fn of(total: usize) RowCut {
        const width = seq_split.Rows.init(total, SPAN, 0).width;
        return .{ .at = width / (2 * SPAN) * SPAN, .width = width };
    }

    /// Piece `i`'s rows from the rank's first, padded and, of a rank that holds `len`, real.
    fn rows(c: RowCut, i: usize, len: usize) struct { lo: usize, hi: usize, end: usize } {
        const lo, const hi = if (i == 0) .{ 0, c.at } else .{ c.at, c.width };
        return .{ .lo = lo, .hi = hi, .end = @min(hi, len) };
    }

    /// The rows of a gather of piece `i` alone, rank `rank`'s.
    fn owner(c: RowCut, i: usize, rank: usize) seq_split.Rows {
        const n = if (i == 0) c.at else c.width - c.at;
        return .{ .start = rank * n, .end = (rank + 1) * n, .width = n };
    }

    /// Two gathered pieces `xs` (rank 0's rows of the piece, then rank 1's) as the pass's first `total` rows.
    fn join(c: RowCut, sc: *Scope, xs: [2]A, total: usize) !A {
        const b = c.width - c.at;
        const all = try joinRows(sc, &.{ try sc.slice(xs[0], 0, 0, c.at), try sc.slice(xs[1], 0, 0, b), try sc.slice(xs[0], 0, c.at, 2 * c.at), try sc.slice(xs[1], 0, b, 2 * b) });
        return if (total == 2 * c.width) all else sc.slice(all, 0, 0, total);
    }

    fn split(c: RowCut, sc: *Scope, x: A) ![2]A {
        return .{ try sc.slice(x, 0, 0, c.at), try sc.slice(x, 0, c.at, c.width) };
    }

    fn splits(c: RowCut, sc: *Scope, s: Split) ![2]Split {
        const pre = try c.split(sc, s.pre);
        const post = try c.split(sc, s.post);
        const comb = try c.split(sc, s.comb);
        return .{ .{ .pre = pre[0], .post = post[0], .comb = comb[0] }, .{ .pre = pre[1], .post = post[1], .comb = comb[1] } };
    }
};

/// The two pieces of a layer's input: the stream, and the attention side's mixes.
const TwoIn = struct { cut: RowCut, x: [2]A, sp: [2]Split };

/// What a wide layer hands the next one besides the spans' slots, held by a scope of its own until that layer has its input.
const Ahead = struct {
    sc: Scope,
    /// The stream in two pieces, where no array holds it whole.
    two: ?struct { cut: RowCut, x: [2]A, pre: [2]A } = null,
    sums: ?CrossingSums = null,

    fn take(a: *Ahead, x: A) !A {
        return a.sc.keep(a.sc.out(x));
    }
};

/// Whether layer `li + 1` reads the stream as layer `li` leaves it, by rows: a table's layer or a target of the drafter needs `wideStream`.
fn plainNext(m: *const Dsv41Model, sp: *const Spans, li: usize, next: bool) bool {
    return next and !targetOf(m, sp, li + 1) and for (m.engrams) |e| {
        if (e.layer == li + 1) break false;
    } else true;
}

/// GPU work of a skewed layer that does not read a half's index picks, built by that half once
/// its first picks are on the link (`wideAttention`), so it runs under the gather: half B's input under A's picks, half
/// A's routes under B's.
const HalfUnder = struct {
    sc: *Scope,
    m: *Dsv41Model,
    li: usize,
    half: *const Half,
    /// Half A's input and attention sum, whose routes are built; null: the half's input is.
    a: ?struct { in: *const WideInput, attn: A } = null,
    input: ?WideInput = null,
    routes: ?ExpertInput = null,

    fn run(u: *HalfUnder) !void {
        if (u.a) |a| {
            if (u.routes == null) u.routes = try seqRoutes(u.sc, u.m, &u.half.sp, u.li, u.half.rows, a.in.x, a.attn, &a.in.pa.sp);
        } else if (u.input == null) u.input = try wideInput(u.sc, u.m, &u.half.sp, u.li, u.half.rows);
    }
};

/// Whether `sp`'s pass takes the drafter's main rows off the streams entering layer `li`.
fn targetOf(m: *const Dsv41Model, sp: *const Spans, li: usize) bool {
    return sp.main.len > 0 and m.dspark.?.target(li) != null;
}

fn wideStream(sc: *Scope, m: *Dsv41Model, sp: *const Spans, li: usize, seq: ?seq_split.Rows) !struct { x: A, pres: A } {
    const gpa = sc.a;
    const n_spans = sp.xs.len;
    const parts = try gpa.alloc(A, n_spans);
    defer gpa.free(parts);
    const first = if (seq) |r| r.start / sp.span else 0;
    const end = if (seq) |r| (r.end + sp.span - 1) / sp.span else n_spans;
    // A target layer's main rows come off every span, which the layer before gathered (`seqFinish`).
    const target = targetOf(m, sp, li);
    const inputs = if (target) parts else parts[first..end];
    const input_first: usize = if (target) 0 else first;
    if (seq != null and !target) {
        var es = Scope.init(gpa, m.s);
        defer es.deinit();
        if (try ownedEngram(&es, m, sp, li, seq.?, inputs)) |x| {
            const r = seq.?;
            const pres = if (r.len() == r.width) sp.whole[1] else try padRows(sc, try sc.slice(sp.whole[1], 0, 0, r.len()), r.width);
            return .{ .x = try sc.keep(es.out(x)), .pres = pres };
        }
    }
    for (inputs, input_first..) |*p, k| p.* = try spanIn(sc, m, sp, li, k);
    const mine = parts[first..end];
    const whole = sp.whole.len == 2 and sp.whole[0].ctx != null and (for (mine, sp.xs[first..end]) |p, sx| {
        if (p.ctx != sx.ctx) break false;
    } else true);
    const cached = whole and (seq == null or dim(sp.whole[0], 0) == seq.?.width);
    const x0 = if (cached) sp.whole[0] else try sc.concat(mine, 0);
    const pre0 = if (cached) sp.whole[1] else try sc.concat(sp.pres[first..end], 0);
    const x = if (seq) |r| try padRows(sc, x0, r.width) else x0;
    const pres = if (seq) |r| try padRows(sc, pre0, r.width) else pre0;
    return .{ .x = x, .pres = pres };
}

/// At M=256, more than 128 aligned 64x64 tiles exclude both of MLX's quantized split-K paths.
fn engramRunShape(span: usize, rows: usize, n: usize, k: usize) bool {
    return span == SPAN and rows > span and rows % span == 0 and n % 64 == 0 and k > 0 and k % 64 == 0 and (n / 64) * (span / 64) > 128;
}

/// The previous layer has already published the rank's stream. Its prefetched spans share a projection and a gate.
fn ownedEngram(sc: *Scope, m: *Dsv41Model, sp: *const Spans, li: usize, r: seq_split.Rows, parts: []A) !?A {
    if (m.act != .bfloat16 or sp.prefetch == null or sp.whole.len != 2 or sp.whole[0].ctx == null or
        dim(sp.whole[0], 0) != r.width) return null;
    const ragged = r.len() < r.width;
    const full = r.len() / sp.span * sp.span;
    var layer: ?usize = null;
    for (m.engrams, 0..) |e, ek| if (e.layer == li) {
        if (layer != null) return null;
        layer = ek;
    };
    const ek = layer orelse return null;
    const e = &m.engrams[ek];
    const w = &e.wkv;
    if (w.s.ctx == null or w.qp.mode != .mxfp8 or
        !engramRunShape(sp.span, full, dim(w.w, 0), sp.ncols * e.table.head_dim)) return null;
    const prefix = parts[0 .. full / sp.span];
    for (prefix, r.start / sp.span..) |*part, k| {
        part.* = try sc.reshape(try sc.astype(try prefetchedEngram(sc, sp, e, ek, k), m.act), &.{ ci(sp.span), -1 });
    }
    // Lin.apply switches to a dense GEMM at 1024 rows. Keep the span's quantized kernel and K order.
    const kv = try w.quantized(sc, try joinRows(sc, prefix));
    const x = if (ragged) try sc.slice(sp.whole[0], 0, 0, full) else sp.whole[0];
    const joined = try keepPictures(sc, try sp.imgOf(sc, r.start, r.start + full), x, try engramGate(sc, m, e.qk, x, kv));
    if (!ragged) return joined;
    // A short span can select a different quantized kernel. Keep its original projection width.
    const real = if (full < r.len()) try sc.concat(&.{ joined, try spanIn(sc, m, sp, li, (r.start + full) / sp.span) }, 0) else joined;
    if (!m.engram_ragged_used) {
        log.info("[dsv41] ragged Engram joined {d} of {d} real rows at layer {d}\n", .{ full, r.len(), li });
        m.engram_ragged_used = true;
    }
    return try padRows(sc, real, r.width);
}

fn wideInput(sc: *Scope, m: *Dsv41Model, sp: *const Spans, li: usize, seq: ?seq_split.Rows) !WideInput {
    return wideInputAfter(sc, m, sp, li, seq, null);
}

/// Whether a layer's heads stay unroped and their roped tail goes apart, where the gather reads them.
fn tailApart(m: *const Dsv41Model) bool {
    return m.cfg.dsv4_rope_head_dim == 64 and m.cfg.head_dim % 64 == 0;
}

fn wideInputAfter(sc: *Scope, m: *Dsv41Model, sp: *const Spans, li: usize, seq: ?seq_split.Rows, ahead: ?*const Ahead) !WideInput {
    const ly = &m.layers[li];
    if (ahead) |a| {
        if (a.sums) |*s| return s.next(sc, m, sp, li, seq.?);
        if (a.two) |t| {
            var h: [2]A = undefined;
            var two: TwoIn = .{ .cut = t.cut, .x = undefined, .sp = undefined };
            for (t.x, t.pre, &h, &two.x, &two.sp) |x, pre, *hp, *kept, *s| {
                kept.* = try sc.keep(sc.out(x));
                const pa = try attnHcWide(sc, m, x, pre, ly);
                hp.* = pa.h;
                s.* = pa.sp;
            }
            const all = try joinRows(sc, &h);
            const src = try seqQkvPacked(sc, m, li, sp, ropeFor(m, li).fwd, all, seq.?, tailApart(m), ly.comp != null and sp.floor == null);
            return .{ .x = none, .pa = no_normed, .src = src, .two = two };
        }
    }
    const input = try wideStream(sc, m, sp, li, seq);
    const x = input.x;
    const pres = input.pres;
    const pa = try attnHcWide(sc, m, x, pres, ly);
    const pos = try sc.i(ci(sp.p0));
    const q_tail = tailApart(m);
    // A split layer's packed gathers hand back the compressor's and the indexer's rows with the projections.
    const src: SeqAttnIn = if (seq) |r| blk: {
        if (sp.half != null) break :blk try halfQkv(sc, m, li, sp, pa.h, r, q_tail);
        break :blk try seqQkvPacked(sc, m, li, sp, ropeFor(m, li).fwd, pa.h, r, q_tail, ly.comp != null and sp.floor == null);
    } else .{ .pj = try qkvProjWith(sc, m, ly, ropeFor(m, li).fwd, pa.h, pos, q_tail) };
    return .{ .x = x, .pa = pa, .src = src };
}

/// A tensor rank gets its owned, summed rows. An ordinary layer gets its projected attention output.
fn wideAttention(sc: *Scope, m: *Dsv41Model, st: *State, sp: *const Spans, li: usize, in: WideInput, seq: ?seq_split.Rows, under: ?*HalfUnder, front: ?*SpanFront) !A {
    const gpa = sc.a;
    const ly = &m.layers[li];
    const n_spans = sp.xs.len;
    const seq_in = in.src;
    const pj = seq_in.pj;
    const pa = in.pa;
    const attn_h = if (seq == null) pa.h else none;
    const heads = try gpa.alloc(A, n_spans);
    defer gpa.free(heads);
    var n_heads: usize = 0;
    const og: c_int = @intCast(m.cfg.dsv4_o_groups);
    // The chunk's spans share one dequantized `wo_a` (`DENSE_ROWS`).
    const dense_woa: ?A = if (ly.wo_a.s.ctx != null and sp.L >= DENSE_ROWS) try ly.wo_a.dense(sc, m.act) else null;
    // seq_split.zig: a split layer's attention sum in pieces (`seqSumInput`), where every span hands back its own rows.
    const sum_run = if (seq != null and sp.underGather()) 1 else promptSumRun(sp.L, sp.span, sp.half != null);
    const pieces: ?seq_split.Pieces = if (seq) |r| seq_split.Pieces.init(sp.L, sp.span, r.width, sum_run) else null;
    // A full piece takes one `wo_b` over its spans' rows (`seqSumInputJoined`). Only an mxfp8 `wo_b`, the packs' own:
    // its quantized matmul sums a row as the dense one does at every row count, while MLX runs an affine weight of 4,
    // 6 or 8 bits on int8 activations at some row counts.
    const piece_join = pieces != null and ly.wo_b.s.ctx != null and ly.wo_b.qp.mode == .mxfp8;
    // The layer's full pieces share one dequantized `wo_b` where a piece has the rows `Lin.apply` goes dense at (lazy: a
    // chunk with no such piece never evaluates it). Built here, it runs with the first piece's `wo_b`: that stage's.
    const wob_dense: ?A = if (piece_join and ly.wo_b.denseAt(2 * sum_run * sp.span, m.act)) try ly.wo_b.dense(sc, m.act) else null;
    // woa_piece.zig: a full piece's spans hand back their grouped heads, and the piece runs their `wo_a` as one launch
    // on the weight their matmuls would read (`attnOutGrouped`).
    const piece_woa: ?A = if (piece_join and 2 * sum_run <= wpiece.max_parts) woaPieceWeight(m, ly, dense_woa, sp.span) else null;
    // Their heads are owned here until the piece's launch takes them; on an error, those it had not taken.
    defer if (piece_woa != null) for (heads[0..n_heads], 0..) |*h, j| if (pieces.?.full(pieces.?.pieceOf(j), sp.L)) holdOwned(h, none);
    const sums = try gpa.alloc(A, if (pieces) |pc| pc.count() else 0);
    defer gpa.free(sums);
    var n_sums: usize = 0;
    // an index layer's span picks evaluated a group at a time once the layer's indexer
    // scratch would pass the bound (a short prompt's layer: one group, its evaluation as before).
    const ig_r = m.ratio(li);
    const ig_g: usize = if (ly.idx != null and ig_r > 0) igroup.groupSpans(n_spans, sp.span, (sp.p0 + sp.L) / ig_r) else n_spans;
    var ig_start: usize = 0;
    // idx_group.zig's split: a tensor group makes an index group's picks in parts at the group's first span
    // (`idxSplitGroup`), one gather a group; `ig_split[k]` is set where span k's picks came that way.
    const ig_split = try gpa.alloc(bool, n_spans);
    defer gpa.free(ig_split);
    @memset(ig_split, false);
    const ig_parts = ly.idx != null and ig_r > 0;
    // a KV-source layer's compressor for
    // every span first, in span order, each span's rows appended to the layer's caches (comp, idx_k) before any span's
    // attention takes a view of them. The appends then update one buffer in place, not a copy of the whole cache per
    // span kept alive by the spans' pending views, and each span's attention and indexer read their own causal prefix
    // (clen) of that one buffer: the same rows from the same compressor calls.
    const comp_first = ly.comp != null and sp.floor == null;
    const comp_proj = seq_in.comp;
    if (comp_first) {
        if (comp_proj.ctx != null) {
            try compressSpans(m, st, li, comp_proj, sp.p0, sp.span);
        } else for (0..n_spans) |k| {
            const lo, const hi = sp.bounds(k);
            var csc = Scope.init(gpa, m.s);
            defer csc.deinit();
            try compress(&csc, m, st, li, &ly.comp.?, try csc.slice(attn_h, 0, lo, hi), sp.p0 + lo);
        }
    }
    const idx_weights = seq_in.idx_w;
    // The layer's int8 scoring, where its spans are scored in split groups, whose launches wait for one another: its
    // keys coded once for all its spans, and the scorer its last chunk's counts chose.
    var idx_plan = if (ig_parts) try idxPlan(sc, m, st, li, sp) else null;
    const plan: ?*IdxPlan = if (idx_plan) |*p| p else null;
    // The f16 core's picks come from one cast of the layer's compressed rows: every span reads a prefix of the buffer
    // finished above (lazy, so unread where every span takes the gather). Sound only while no span compresses in the
    // loop below (`compressed` skips it: `sh.compressed`, a replay's `floor`, no `ly.comp`).
    const clen = if (ly.ratio == 0) 0 else (sp.p0 + sp.L) / ly.ratio;
    const comp16 = if (clen > 0 and st.layers[m.latest(li, Dsv41Model.isKvSource)].comp != null) try sc.astype(try compRows(sc, m, st, li, clen), .float16) else none;
    // A half sends a group's picks before it builds the group ahead of them, and its first
    // group's before the other half's work (`under`), so each gather crosses under GPU work instead of before it.
    const hide = sp.half != null and ig_parts;
    var ig_local: A = none;
    defer holdOwned(&ig_local, none);
    // `AttnStages`: where full pieces commit their own spans (`piece_woa`: one `wo_a` launch after a piece's heads).
    var stages: ?AttnStages = if (piece_woa != null and sp.p0 >= attn_order_from) try AttnStages.init(gpa, n_spans) else null;
    defer if (stages) |*sg| {
        m.attn_gather.stages = null;
        sg.deinit(gpa);
    };
    if (stages) |*sg| m.attn_gather.stages = sg;
    for (0..n_spans) |k| {
        if (stages) |*sg| sg.k = k;
        const lo, const hi = sp.bounds(k);
        // A span's core intermediates are dropped once built, as in the per-span path.
        var ssc = Scope.init(gpa, m.s);
        defer ssc.deinit();
        if (ig_parts and k == ig_start) {
            // The group's picks and their gather are the indexer's stage, as a span's own indexer is (`compressed`).
            // Hidden, a later group's picks went out while the group before it was built.
            if (!hide or k == 0) holdOwned(&ig_local, try idxSplitGroup(m, gpa, st, sp, li, k, @min(n_spans, k + ig_g), attn_h, pj.qr, idx_weights, plan, ig_split));
            if (hide) {
                if (k == 0) if (under) |u| try u.run();
                const next = k + ig_g;
                if (next < n_spans) {
                    // This group's scores are spent before the next group's are made: one group's scratch at a time.
                    var spent: std.ArrayList(A) = .empty;
                    defer spent.deinit(gpa);
                    if (ig_local.ctx != null) try spent.append(gpa, ig_local);
                    for (sp.cands[k..next]) |c| if (c.ctx != null) try spent.append(gpa, c);
                    try evalAll(spent.items);
                    holdOwned(&ig_local, try idxSplitGroup(m, gpa, st, sp, li, next, @min(n_spans, next + ig_g), attn_h, pj.qr, idx_weights, plan, ig_split));
                }
            }
        }
        var sh: Shared = .{ .topk = sp.topks[k], .cand = sp.cands[k], .floor = sp.floor, .compressed = comp_first, .comp16 = comp16, .topk_ready = ig_split[k] };
        if (idx_weights.ctx != null) sh.idx_weights = try ssc.slice(idx_weights, 0, lo, hi);
        const span_q, const span_qt = try seq_in.heads(&ssc, lo, hi);
        const span_pj: Proj = .{ .q = span_q, .kv = try ssc.slice(pj.kv, 0, lo, hi), .qr = try ssc.slice(pj.qr, 0, lo, hi), .qt = span_qt };
        var o_k = try attention(&ssc, m, st, li, if (attn_h.ctx != null) try ssc.slice(attn_h, 0, lo, hi) else none, sp.p0 + lo, &sh, span_pj);
        // Each span takes its own `wo_a`: the rows the chunk's `wo_b` reads, not the heads, are
        // joined. Heads the core handed back plain are roped and grouped here.
        if (!sh.grouped) o_k = try ssc.transpose(try ssc.reshape(try ropeTail(&ssc, m, o_k, ropeFor(m, li).inv, try ssc.i(ci(sp.p0 + lo)), 1.0), &.{ ci(hi - lo), og, -1 }), &.{ 1, 0, 2 });
        if (piece_join and pieces.?.full(pieces.?.pieceOf(k), sp.L)) {
            // A full piece's span hands back its grouped `wo_a` rows, or with `piece_woa` its grouped heads: the piece
            // joins and projects them.
            heads[n_heads] = if (piece_woa == null) try sc.keep(ssc.out(try attnOutGrouped(&ssc, ly, o_k, dense_woa))) else ssc.out(o_k);
        } else {
            // Without sequence ownership these sums stay lazy until the FFN.
            heads[n_heads] = try sc.keep(try wideOut(&ssc, m, ly, o_k, dense_woa, seq == null));
        }
        n_heads += 1;
        // Each piece's scatter starts at its last span. A joined piece's `wo_b` was its own stage.
        if (pieces) |pc| while (n_sums < pc.readyAfter(k)) : (n_sums += 1) {
            const joined = piece_join and pc.full(n_sums, sp.L);
            if (stages) |*sg| try sg.commit(gpa, &.{ pc.spansOf(n_sums, 0), pc.spansOf(n_sums, 1) });
            sums[n_sums] = try seqSumCross(sc, m, sp.scatter(), try sc.keep(if (joined)
                try seqSumInputJoined(m, gpa, ly, pc, n_sums, heads[0..n_heads], wob_dense, piece_woa)
            else
                try seqSumInput(m, gpa, pc, n_sums, heads[0..n_heads])));
            // The piece's launch holds its heads now.
            if (joined and piece_woa != null) for (0..2) |rank| {
                const first, const end = pc.spansOf(n_sums, rank);
                for (heads[first..end]) |*h| holdOwned(h, none);
            };
        };
        // One span runs while the last sum that the first piece reads crosses.
        if (front) |f| if (!f.begun and n_sums > f.spans()) try f.start(0, sums[0..f.spans()]);
        hold(&sp.topks[k], sh.topk);
        hold(&sp.cands[k], sh.cand);
        if (igroup.endsGroup(k, ig_g, n_spans)) {
            // Hidden, the next group's start already spent this group's scores.
            if (!hide) {
                var ig_ev: std.ArrayList(A) = .empty;
                defer ig_ev.deinit(gpa);
                for (ig_start..k + 1) |j| {
                    if (sp.topks[j].ctx != null) try ig_ev.append(gpa, sp.topks[j]);
                    if (sp.cands[j].ctx != null) try ig_ev.append(gpa, sp.cands[j]);
                }
                try evalAll(ig_ev.items);
            }
            ig_start = k + 1;
        }
    }
    if (plan) |p| p.finish(sp.p0 + sp.L);
    if (front) |f| {
        try f.finish(sums[f.spans()..n_sums]);
        return none;
    }
    // The split's pieces hold these rows summed already: nothing joins them here.
    const y = try if (pieces != null) joinRows(sc, sums[0..n_sums]) else sc.concat(heads[0..n_heads], 0);
    return ablation.attn(sc, m, li, y);
}

/// Layer `li` over a wide chunk: the row-wise stages (hc mixes, projections, `attnOut`, the FFN half) run
/// once over all of the chunk's rows, attention's state-bound core per span, the MoE over `moe_rows` at a
/// time. A span-wide linear fills a few threadgroups per GPU core; the chunk's rows fill the GPU. New streams and mixes land in `sp.xs` / `sp.pres`.
/// `next_wide`: layer `li + 1` runs wide over the same spans next.
fn wideLayer(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, sp: *const Spans, li: usize, next_wide: bool, seq: ?seq_split.Rows, ahead: *?Ahead) !?Ahead {
    // The kept projection outputs: the last wide layer's kept projection outputs to MLX's cache, for this layer's.
    tkeep.release();
    const n_spans = sp.xs.len;
    const ly = &m.layers[li];
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const in = try wideInputAfter(&sc, m, sp, li, seq, if (ahead.*) |*a| a else null);
    if (ahead.*) |*a| a.sc.deinit();
    ahead.* = null;
    try sp.sendEngram(li);
    const x = in.x;
    const pa = in.pa;
    const pj = in.src.pj;
    // The experts' rows in one call, as the pair runs them up to 8,192. An ablation changes attention's sum whole.
    const cut = if (seq != null and sp.L <= m.moe_rows and m.ablation.parts.len == 0) sp.rowCut() else null;
    var front: SpanFront = undefined;
    if (cut) |c| front = try .init(&sc, m, sp, li, seq.?, c, &in);
    const y = try wideAttention(&sc, m, st, sp, li, in, seq, null, if (cut != null) &front else null);
    if (seq) |r| {
        const routed_in = if (cut != null) front.out.? else try seqRoutes(&sc, m, sp, li, r, x, y, &pa.sp);
        defer if (in.src.by_rank) |*b| {
            tkeep.layerEnd(&.{ b[0].q, b[1].q, pa.h, b[0].qt, b[1].qt }, next_wide);
        } else tkeep.layerEnd(&.{ pj.q, pa.h, pj.qt }, next_wide);
        const plain = plainNext(m, sp, li, next_wide);
        // A round that rides runs the pass inside itself, on both Macs the same one (`ride_rounds.Chunk`). Its own sums would wait behind the pieces'.
        if (cut) |c| if (plain and m.rider == null) return try sumRows(&sc, m, sp, li, r, c, &routed_in);
        const mo = try seqScatter(&sc, m, r, try seqExpertGroups(&sc, m, sp, ly, routed_in.in), sp.scatter());
        if (cut) |c| {
            const two = &routed_in.two.?;
            var xs: [2]A = undefined;
            for (&xs, two, try c.split(&sc, mo)) |*to, *pf, s| to.* = try hcExpand(&sc, pf.x1, s, &pf.sp);
            const pres = [2]A{ two[0].sp.pre, two[1].sp.pre };
            if (plain) {
                try asyncEvalAll(&xs);
                var next: Ahead = .{ .sc = .init(gpa, m.s) };
                errdefer next.sc.deinit();
                next.two = .{ .cut = c, .x = .{ try next.take(xs[0]), try next.take(xs[1]) }, .pre = .{ try next.take(pres[0]), try next.take(pres[1]) } };
                sp.emptied();
                return next;
            }
            const pf: Staged = .{ .x1 = none, .h = none, .sp = .{ .pre = try sc.concat(&pres, 0), .post = none, .comb = none } };
            try finishWhole(&sc, m, sp, li, next_wide, r, pf, try joinRows(&sc, &xs));
            return null;
        }
        try finishWhole(&sc, m, sp, li, next_wide, r, routed_in.pf, try hcExpand(&sc, routed_in.pf.x1, mo, &routed_in.pf.sp));
        return null;
    }
    const pf = try ffnHcWide(&sc, m, x, y, &pa.sp, ly);
    const group = @max(1, m.moe_rows / sp.span);
    var k0: usize = 0;
    var k1: usize = 0;
    while (k0 < n_spans) : (k0 = k1) {
        k1 = expertGroupEnd(m, sp.L, sp.span, n_spans, k0, group);
        const lo = k0 * sp.span;
        const hi = sp.bounds(k1 - 1)[1];
        var gsc = Scope.init(gpa, m.s);
        defer gsc.deinit();
        const hg = try gsc.slice(pf.h, 0, lo, hi);
        const sf: Split = .{ .pre = try gsc.slice(pf.sp.pre, 0, lo, hi), .post = try gsc.slice(pf.sp.post, 0, lo, hi), .comb = try gsc.slice(pf.sp.comb, 0, lo, hi) };
        const x1g = try gsc.slice(pf.x1, 0, lo, hi);
        const xg = try hcExpand(&gsc, x1g, try moe(&gsc, m, ly, hg, try sp.imgOf(&gsc, lo, hi)), &sf);
        for (k0..k1) |k| {
            const a, const b = sp.bounds(k);
            hold(&sp.xs[k], try gsc.slice(xg, 0, a - lo, b - lo));
            hold(&sp.pres[k], try gsc.slice(pf.sp.pre, 0, a, b));
        }
        // One group's output is the whole stream the spans now hold slices of.
        if (sp.whole.len == 2) {
            const one = k0 == 0 and k1 == n_spans;
            hold(&sp.whole[0], if (one) xg else none);
            hold(&sp.whole[1], if (one) pf.sp.pre else none);
        }
        // The new streams are committed at the last group's end, before the scopes are torn down: the GPU runs them
        // during the teardown. The holds above have just freed the previous streams, so the new ones take their place.
        if (k1 == n_spans) try asyncEvalAll(&.{xg});
    }
    // The kept projection outputs: the attention projections' large outputs (evaluated by the routed call) kept past
    // the teardown for the next wide layer of the pass: `wq_b`'s heads first, the attention norm's rows, the roped
    // tail.
    tkeep.layerEnd(&.{ pj.q, pa.h, pj.qt }, next_wide);
    return null;
}

const SeqSpanProjection = enum { compress, index_weights };

/// What this rank sends of piece `i` of a split layer's attention sum (`seq_split.Pieces`): the rows `ys[k]` span k
/// handed back, rank 0's spans then rank 1's.
fn seqSumInput(m: *Dsv41Model, gpa: std.mem.Allocator, pc: seq_split.Pieces, i: usize, ys: []const A) !A {
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const a, const b = pc.rows(i);
    // The rows' width is this piece's own: rank 0 holds its spans whole, and another piece's spans can be grouped
    // `wo_a` rows of another shape (`seqSumInputJoined`).
    const width = dim(ys[pc.spansOf(i, 0)[0]], 1);
    var halves: [2]A = undefined;
    for (&halves, 0..) |*h, rank| {
        const lo, const hi = pc.spansOf(i, rank);
        // Rank 1 can hold fewer rows of the piece than rank 0, or none: zeros stand for the rows the chunk lacks.
        h.* = if (hi > lo)
            try padRows(&sc, try sc.astype(try joinRows(&sc, ys[lo..hi]), m.act), b - a)
        else
            try sc.zeros(&.{ ci(b - a), ci(width) }, m.act);
    }
    return sc.out(try joinRows(&sc, &halves));
}

/// `seqSumInput` of a full piece (`seq_split.Pieces.full`) from its spans' grouped `wo_a` rows `oas[k]`: joined in one
/// copy (`regroupRows`), then one `wo_b` over the piece's rows, dense from `DENSE_ROWS` rows (`wob_dense`). Each row
/// meets its span's own `wo_b` operands in the same order, so it gets the same words. With `woa_w` (`woaPieceWeight`)
/// `oas[k]` are the spans' grouped heads, and one launch writes their `wo_a` rows (woa_piece.zig).
pub fn seqSumInputJoined(m: *Dsv41Model, gpa: std.mem.Allocator, ly: *const Layer, pc: seq_split.Pieces, i: usize, oas: []const A, wob_dense: ?A, woa_w: ?A) !A {
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    var parts: [max_piece_spans]A = undefined;
    var n: usize = 0;
    for (0..2) |rank| {
        const lo, const hi = pc.spansOf(i, rank);
        @memcpy(parts[n..][0 .. hi - lo], oas[lo..hi]);
        n += hi - lo;
    }
    const rows = if (woa_w) |w| try sc.keep(try wpiece.launch(sc.s, parts[0..n], w, wpiece.tile)) else try sc.astype(try regroupRows(&sc, parts[0..n], true), m.act);
    const dense = wob_dense != null and ly.wo_b.denseAt(dim(rows, 0), m.act);
    const sent = try sc.astype(if (dense) try sc.matmul(rows, try sc.t2(wob_dense.?)) else try ly.wo_b.apply(&sc, rows), m.act);
    return sc.out(sent);
}

/// The sum over the ranks of one piece `sent` (`seqSumInput`), each rank its own half (`sumStrip`). It
/// starts now with `sent` in its evaluation (`halfHop`), so the ranks run their collectives in build order and the
/// CPU stream waits for `sent` in MLX's fence (`seqGatherStart`).
fn seqSumCross(sc: *Scope, m: *const Dsv41Model, scatter: bool, sent: A) !A {
    if (scatter) return exchangeStrip(sc, m, sent);
    return halfHop(sc, try sumStrip(sc, m, sent));
}

/// This rank's rows of a compressor's or an indexer's projection, each linear at its original span width.
fn seqSpanLocal(sc: *Scope, m: *Dsv41Model, li: usize, sp: *const Spans, r: seq_split.Rows, h: A, which: SeqSpanProjection) !A {
    const first = r.start / sp.span;
    const end = (r.end + sp.span - 1) / sp.span;
    if (which == .compress and m.comp_mem16) {
        const lens = try sc.a.alloc(usize, end - first);
        defer sc.a.free(lens);
        for (lens, first..) |*n, k| {
            const s_lo, const s_hi = sp.bounds(k);
            n.* = s_hi - s_lo;
        }
        const run_lo, _ = sp.bounds(first);
        _, const run_hi = sp.bounds(end - 1);
        const x = try sc.slice(h, 0, run_lo - r.start, run_hi - r.start);
        if (compPart(m, li, x, lens)) |part| return try sc.keep(try csplit.launch(sc.s, x, m.layers[li].comp.?.wkv.w, part));
    }
    const parts = try sc.a.alloc(A, end - first);
    defer sc.a.free(parts);
    const ly = &m.layers[li];
    for (parts, first..) |*part, k| {
        const lo, const hi = sp.bounds(k);
        const x = try sc.slice(h, 0, lo - r.start, hi - r.start);
        part.* = switch (which) {
            .compress => try compressorProjection(sc, m, li, &ly.comp.?, x),
            .index_weights => try rowLinear(sc, &ly.idx.?.weights_proj, x),
        };
    }
    return sc.concat(parts, 0);
}

/// What a split layer's MoE reads of every row: its input and the routes.
const SeqMoeIn = struct {
    h: A,
    idx: A,
    wts: A,
    /// The shared expert's activation of every row, already made (`Spans.underGather`); none: the experts' call makes it.
    act: A = none,

    fn slice(in: SeqMoeIn, sc: *Scope, lo: usize, hi: usize) !SeqMoeIn {
        return .{ .h = try sc.slice(in.h, 0, lo, hi), .idx = try sc.slice(in.idx, 0, lo, hi), .wts = try sc.slice(in.wts, 0, lo, hi) };
    }
};

/// The router's logits of this rank's rows of `local`: its own GEMM over them where MLX runs its regular kernel, else
/// the baseline GEMM over every row `all`, cut to this rank's. Null: the fallback needs `all`.
fn seqLogits(sc: *Scope, m: *Dsv41Model, ly: *const Layer, base_rows: usize, r: seq_split.Rows, local: A, all: ?A, own: bool) !?A {
    if (own) return try sc.slice(try gateLogits(sc, m, ly, local), 0, 0, r.len());
    // The fallback GEMM chooses its K partitions by row count. The experts already need every input row.
    if (try ggemm.routerForRows(sc.s, local, ly.gate_w, @intCast(base_rows))) |y| return try sc.slice(try sc.keep(y), 0, 0, r.len());
    const h = all orelse return null;
    return try sc.slice(try gateLogits(sc, m, ly, h), 0, r.start, r.end);
}

/// `SeqMoeIn` with two gathers (`seqGatherPacked`): the MoE input, then the router's ids and weights as one. Both
/// start before the FFN side's mixes and split (`seqGatherStart`), so the router and the mixes run while they cross.
fn seqMoeInPacked(sc: *Scope, m: *Dsv41Model, sp: *const Spans, ly: *const Layer, r: seq_split.Rows, pf: *const Staged) !SeqMoeIn {
    const sent = try seqPack(sc, r, &.{pf.h});
    var h: [1]A = undefined;
    var logits = try seqLogits(sc, m, ly, sp.parent_rows orelse sp.L, r, pf.h, null, sp.ownRows());
    // The router's fallback reads every row: the MoE input crosses before it.
    const early = logits == null;
    var input: A = none;
    if (early) {
        try seqGatherPacked(sc, r, sp.L, &sent, &h);
        logits = try seqLogits(sc, m, ly, sp.parent_rows orelse sp.L, r, pf.h, h[0], sp.ownRows());
    } else input = try seqGatherStart(sc, &sent);
    const routes = try routePrompt(sc, m, ly, logits.?, try sp.imgOf(sc, r.start, r.end));
    const pair = try seqPack(sc, r, &.{ routes.idx, routes.wts });
    const routes_rows = try seqGatherStart(sc, &pair);
    try asyncEvalAll(&.{pf.sp.comb});
    // The shared expert's activation of this rank's rows needs nothing of the other's, so it runs while they cross.
    const mine: ?A = if (!early and sp.underGather() and sp.L <= @max(1, m.moe_rows / sp.span) * sp.span)
        try sharedWideAct(sc, m, ly, try sc.slice(pf.h, 0, 0, r.len()))
    else
        null;
    if (mine) |a| try asyncEval(a);
    if (!early) try seqGatherRead(sc, r, sp.L, &sent, input, &h);
    var both: [2]A = undefined;
    try seqGatherRead(sc, r, sp.L, &pair, routes_rows, &both);
    var act = none;
    if (mine) |a| {
        const other = seq_split.Rows.init(sp.L, sp.span, 1 - m.tp.rank);
        const theirs = try sharedWideAct(sc, m, ly, try sc.slice(h[0], 0, other.start, other.end)) orelse return error.Dsv41SharedRows;
        const first = (m.tp.rank == 0) != (forms.swapped == .act);
        act = try joinRows(sc, if (first) &.{ a, theirs } else &.{ theirs, a });
    }
    return .{ .h = h[0], .idx = both[0], .wts = both[1], .act = act };
}

fn halfMoeIn(sc: *Scope, m: *Dsv41Model, sp: *const Spans, ly: *const Layer, r: seq_split.Rows, pf: *const Staged) !SeqMoeIn {
    var h: [1]A = undefined;
    try halfGather(sc, sp, r, &.{pf.h}, &h);
    const logits = (try seqLogits(sc, m, ly, sp.parent_rows orelse sp.L, r, pf.h, h[0], sp.ownRows())).?;
    const routes = try routePrompt(sc, m, ly, logits, try sp.imgOf(sc, r.start, r.end));
    var both: [2]A = undefined;
    try halfGather(sc, sp, r, &.{ routes.idx, routes.wts }, &both);
    try asyncEval(pf.sp.comb);
    return .{ .h = h[0], .idx = both[0], .wts = both[1] };
}

/// `two`: the FFN side in two pieces of rows (`RowCut`), in place of `pf`.
const ExpertInput = struct { pf: Staged, in: SeqMoeIn, two: ?[2]Staged = null };

fn seqRoutes(sc: *Scope, m: *Dsv41Model, sp: *const Spans, li: usize, r: seq_split.Rows, x: A, y: A, sa: *const Split) !ExpertInput {
    const ly = &m.layers[li];
    const pf = try ffnHcWide(sc, m, x, y, sa, ly);
    const in = if (sp.half != null) try halfMoeIn(sc, m, sp, ly, r, &pf) else try seqMoeInPacked(sc, m, sp, ly, r, &pf);
    return .{ .pf = pf, .in = in };
}

/// The experts' sum of this rank's rows on its way in two pieces, and what the stream's expansion adds it to.
const CrossingSums = struct {
    cut: RowCut,
    x1: [2]A,
    side: [2]Split,
    /// This rank's part of its own rows, padded.
    own: A,
    /// Each piece of the other's part of them, as the gather brings it: both ranks' sent rows.
    crossed: [2]A,

    /// The next layer up to its attention: what is made of the rows alone runs on the first piece while the second crosses.
    fn next(s: *const CrossingSums, sc: *Scope, m: *Dsv41Model, sp: *const Spans, li: usize, r: seq_split.Rows) !WideInput {
        const rank = m.tp.rank;
        var front: TwoFront = .init(sc, m, li, sp, r, s.cut);
        for (s.crossed, try s.cut.split(sc, s.own), s.x1, &s.side, 0..) |all, mine, x1, *side, i| {
            const n = dim(mine, 0);
            const theirs = try sc.slice(all, 0, (1 - rank) * n, (2 - rank) * n);
            const mo = if (rank == 0) try sc.add(mine, theirs) else try sc.add(theirs, mine);
            try front.start(i, try hcExpand(sc, x1, mo, side), side.pre);
        }
        return front.finish();
    }
};

/// The experts' part and its exchange in two pieces of rows: the other Mac's rows are made and sent first, piece by piece, and this one's under the
/// link. The next layer starts on the first piece (`CrossingSums.next`), so it must be a plain one (`plainNext`). Two exchanges more a layer. No round
/// rides in the launch.
fn sumRows(sc: *Scope, m: *Dsv41Model, sp: *const Spans, li: usize, r: seq_split.Rows, c: RowCut, input: *const ExpertInput) !Ahead {
    const ly = &m.layers[li];
    const rank = m.tp.rank;
    const other = seq_split.Rows.init(sp.L, sp.span, 1 - rank);
    const part: PartRows = try .of(sc, m, ly, input.in);
    var crossed: [2]A = undefined;
    for (&crossed, 0..) |*to, i| {
        const p = c.rows(i, other.len());
        const sent = try sc.astype(try part.rows(sc, other.start + p.lo, other.start + p.end), m.act);
        to.* = try halfHop(sc, try tpGather(sc, try padRows(sc, sent, p.hi - p.lo)));
    }
    const own = try padRows(sc, try sc.astype(try part.rows(sc, r.start, r.end), m.act), r.width);
    try asyncEval(own);

    var next: Ahead = .{ .sc = .init(sc.a, sc.s) };
    errdefer next.sc.deinit();
    var s: CrossingSums = .{ .cut = c, .x1 = undefined, .side = undefined, .own = try next.take(own), .crossed = undefined };
    for (0..2) |i| {
        const pf = &input.two.?[i];
        s.x1[i] = try next.take(pf.x1);
        s.side[i] = .{ .pre = try next.take(pf.sp.pre), .post = try next.take(pf.sp.post), .comb = try next.take(pf.sp.comb) };
        s.crossed[i] = try next.take(crossed[i]);
    }
    next.sums = s;
    sp.emptied();
    forms.count(.sums);
    return next;
}

/// `seqQkvUnder` of a layer whose stream comes in two pieces of rows: each piece's mix, latent, window rows and own heads are built as it arrives.
/// The products are the ones the rank's rows take whole (`Lin.applyAs`).
const TwoFront = struct {
    sc: *Scope,
    m: *Dsv41Model,
    li: usize,
    sp: *const Spans,
    r: seq_split.Rows,
    other: seq_split.Rows,
    in: TwoIn,
    h: [2]A = undefined,
    packs: [2]SeqPack = undefined,
    all: [2]A = undefined,
    /// By piece, then by rank.
    heads: [2][2]Proj = undefined,

    fn init(sc: *Scope, m: *Dsv41Model, li: usize, sp: *const Spans, r: seq_split.Rows, c: RowCut) TwoFront {
        return .{ .sc = sc, .m = m, .li = li, .sp = sp, .r = r, .other = .init(sp.L, sp.span, 1 - m.tp.rank), .in = .{ .cut = c, .x = undefined, .sp = undefined } };
    }

    fn ownHeads(f: *TwoFront, i: usize, rank: usize, qr: A) !void {
        const of = if (rank == f.m.tp.rank) f.r else f.other;
        const p = f.in.cut.rows(i, of.len());
        const ly = &f.m.layers[f.li];
        const latent = try f.sc.slice(qr, 0, 0, p.end - p.lo);
        f.heads[i][rank] = try seqHeadsAs(f.sc, f.m, ly, ropeFor(f.m, f.li).fwd, latent, none, f.sp.p0 + of.start + p.lo, tailApart(f.m), of.len());
        try commitHeads(&f.heads[i][rank]);
    }

    fn start(f: *TwoFront, i: usize, x: A, pre: A) !void {
        const sc = f.sc;
        const ly = &f.m.layers[f.li];
        const rank = f.m.tp.rank;
        const pa = try attnHcWide(sc, f.m, x, pre, ly);
        f.in.x[i] = x;
        f.in.sp[i] = pa.sp;
        f.h[i] = pa.h;
        const local = try qkvLatentAs(sc, f.m, ly, pa.h, f.r.width);
        const at = f.sp.p0 + f.r.start + f.in.cut.rows(i, f.r.len()).lo;
        const owner = f.in.cut.owner(i, rank);
        f.packs[i] = try seqPack(sc, owner, &.{ local.qr, try kvRow(sc, f.m, ly, ropeFor(f.m, f.li).fwd, local.kv, try sc.i(ci(at))) });
        f.all[i] = try seqGatherStart(sc, &f.packs[i]);
        try f.ownHeads(i, rank, try sentFirst(sc, owner, &f.packs[i]));
    }

    fn finish(f: *TwoFront) !WideInput {
        const sc = f.sc;
        const ly = &f.m.layers[f.li];
        const rank = f.m.tp.rank;
        const comp = ly.comp != null and f.sp.floor == null;
        var parts: [2]A = undefined;
        // The compressor's and the index's rows go by spans, off every own row.
        const n = if (comp or ly.idx != null) try seqSources(sc, f.m, f.li, f.sp, try joinRows(sc, &f.h), f.r, comp, &parts) else 0;
        const sources = if (n > 0) try seqPack(sc, f.r, parts[0..n]) else undefined;
        const source_rows = if (n > 0) try seqGatherStart(sc, &sources) else none;
        var qr: [2]A = undefined;
        var kv: [2]A = undefined;
        for (0..2) |i| {
            const owner = f.in.cut.owner(i, rank);
            var got: [2]A = undefined;
            try seqUnpack(sc, owner, 2 * owner.width, &f.packs[i], f.all[i], &got);
            qr[i], kv[i] = got;
            try f.ownHeads(i, 1 - rank, try sc.slice(qr[i], 0, (1 - rank) * owner.width, (2 - rank) * owner.width));
        }
        // The first piece has as many rows of both.
        if (forms.swapped == .heads) std.mem.swap(Proj, &f.heads[0][0], &f.heads[0][1]);
        const pj: Proj = .{ .q = none, .qr = try f.in.cut.join(sc, qr, f.sp.L), .kv = try f.in.cut.join(sc, kv, f.sp.L) };
        try asyncEvalAll(&.{ pj.qr, pj.kv });
        var outs: [2]A = undefined;
        if (n > 0) try seqGatherRead(sc, f.r, f.sp.L, &sources, source_rows, outs[0..n]);
        return .{ .x = none, .pa = no_normed, .two = f.in, .src = .{
            .pj = pj,
            .comp = if (comp) outs[0] else none,
            .idx_w = if (ly.idx != null) outs[n - 1] else none,
            .by_rank = f.heads[0],
            .cut = f.r.width,
            .late = f.heads[1],
            .at = f.in.cut.at,
        } };
    }
};

/// The experts' input in two pieces of rows. The sums of the first spans of each Mac arrive while the attention's last spans run: their rows take the
/// FFN side's mix there, and their exchange runs under those spans. One more exchange a layer. The router reads every own row at once, since the
/// matrix units add its products in an order that the row count picks.
const SpanFront = struct {
    sc: *Scope,
    m: *Dsv41Model,
    sp: *const Spans,
    ly: *const Layer,
    r: seq_split.Rows,
    other: seq_split.Rows,
    in: TwoIn,
    begun: bool = false,
    pf: [2]Staged = undefined,
    packs: [2]SeqPack = undefined,
    all: [2]A = undefined,
    out: ?ExpertInput = null,

    fn init(sc: *Scope, m: *Dsv41Model, sp: *const Spans, li: usize, r: seq_split.Rows, c: RowCut, in: *const WideInput) !SpanFront {
        const two: TwoIn = in.two orelse .{ .cut = c, .x = try c.split(sc, in.x), .sp = try c.splits(sc, in.pa.sp) };
        return .{ .sc = sc, .m = m, .sp = sp, .ly = &m.layers[li], .r = r, .other = .init(sp.L, sp.span, 1 - m.tp.rank), .in = two };
    }

    /// The sums the first piece reads.
    fn spans(f: *const SpanFront) usize {
        return f.in.cut.at / f.sp.span;
    }

    fn start(f: *SpanFront, i: usize, sums: []const A) !void {
        f.begun = true;
        f.pf[i] = try ffnHcWide(f.sc, f.m, f.in.x[i], try joinRows(f.sc, sums), &f.in.sp[i], f.ly);
        f.packs[i] = try seqPack(f.sc, f.in.cut.owner(i, f.m.tp.rank), &.{f.pf[i].h});
        f.all[i] = try seqGatherStart(f.sc, &f.packs[i]);
    }

    /// The shared expert's activation of `of`'s rows of piece `i`, in `h` padded.
    fn act(f: *SpanFront, i: usize, of: seq_split.Rows, h: A) !?A {
        const p = f.in.cut.rows(i, of.len());
        return sharedWideActAs(f.sc, f.m, f.ly, try f.sc.slice(h, 0, 0, p.end - p.lo), of.len());
    }

    fn finish(f: *SpanFront, sums: []const A) !void {
        const sc = f.sc;
        const c = f.in.cut;
        const rank = f.m.tp.rank;
        // By rank, then by piece. Without the activation's kernel the experts' call makes it.
        var acts: [2][2]A = undefined;
        const serves = try f.act(0, f.r, f.pf[0].h);
        if (serves) |a| acts[rank][0] = a;
        try asyncEvalAll(if (serves) |a| &.{ a, f.pf[0].sp.comb } else &.{f.pf[0].sp.comb});
        try f.start(1, sums);
        const local = try joinRows(sc, &.{ f.pf[0].h, f.pf[1].h });
        const logits = (try seqLogits(sc, f.m, f.ly, f.sp.L, f.r, local, null, true)).?;
        const routes = try routePrompt(sc, f.m, f.ly, logits, try f.sp.imgOf(sc, f.r.start, f.r.end));
        const pair = try seqPack(sc, f.r, &.{ routes.idx, routes.wts });
        const routes_rows = try seqGatherStart(sc, &pair);
        if (serves != null) acts[rank][1] = try f.act(1, f.r, f.pf[1].h) orelse return error.Dsv41SharedRows;
        try asyncEvalAll(if (serves != null) &.{ acts[rank][1], f.pf[1].sp.comb } else &.{f.pf[1].sp.comb});
        var h: [2]A = undefined;
        for (&h, 0..) |*x, i| {
            const owner = c.owner(i, rank);
            try seqUnpack(sc, owner, 2 * owner.width, &f.packs[i], f.all[i], x[0..1]);
            if (serves == null) continue;
            const a = try f.act(i, f.other, try sc.slice(x.*, 0, (1 - rank) * owner.width, (2 - rank) * owner.width)) orelse return error.Dsv41SharedRows;
            acts[1 - rank][i] = a;
            try asyncEval(a);
        }
        if (serves != null and forms.swapped == .act) std.mem.swap(A, &acts[0][0], &acts[1][0]);
        const all = try c.join(sc, h, f.sp.L);
        try asyncEval(all);
        var both: [2]A = undefined;
        try seqGatherRead(sc, f.r, f.sp.L, &pair, routes_rows, &both);
        const act_rows = if (serves != null) try joinRows(sc, &.{ acts[0][0], acts[0][1], acts[1][0], acts[1][1] }) else none;
        f.out = .{ .pf = undefined, .two = f.pf, .in = .{ .h = all, .idx = both[0], .wts = both[1], .act = act_rows } };
        forms.count(.inputs);
    }
};

/// Join one partial per MoE group, in prompt order, for a single scatter.
fn seqExpertGroups(sc: *Scope, m: *const Dsv41Model, sp: *const Spans, ly: *const Layer, in: SeqMoeIn) !A {
    const group = @max(1, m.moe_rows / sp.span) * sp.span;
    // A short last group joins the one before it.
    const joins = tailRides(sp.L, sp.L / group * group);
    if (in.act.ctx != null) {
        const j = try Joined.of(sc, m, ly, in);
        const x = j.in;
        const part = if (try combineEpiWeight(sc, m, ly, x.h)) |w|
            try moePrefillEpi(sc, m, ly, x.h, x.idx, x.wts, x.act, w, null)
        else
            try moePrefillHeads(sc, m, ly, x.h, x.idx, x.wts, try ly.shared[2].apply(sc, x.act), null);
        return j.part(sc, part, true);
    }
    if (sp.L <= group or (joins and sp.L < 2 * group)) {
        const j = try Joined.of(sc, m, ly, in);
        return j.part(sc, try moePartial(sc, m, ly, j.in.h, j.in.idx, j.in.wts), true);
    }
    const parts = try sc.a.alloc(A, (sp.L + group - 1) / group - @intFromBool(joins));
    defer sc.a.free(parts);
    for (parts, 0..) |*part, g| {
        const lo = g * group;
        const hi = if (g + 1 == parts.len) sp.L else lo + group;
        std.debug.assert(hi - lo > region_rows);
        var gsc = Scope.init(sc.a, sc.s);
        defer gsc.deinit();
        const group_in = try in.slice(&gsc, lo, hi);
        const j: Joined = if (g + 1 == parts.len) try .of(&gsc, m, ly, group_in) else .{ .in = group_in };
        part.* = try sc.keep(gsc.out(try j.part(&gsc, try moePartial(&gsc, m, ly, j.in.h, j.in.idx, j.in.wts), true)));
    }
    return joinRows(sc, parts);
}

/// `heads`: see `moePrefillHeads`. `rides`: a round's rows may join, in the rows the launch is padded by or in the tail's.
fn halfExpertPart(sc: *Scope, m: *const Dsv41Model, sp: *const Spans, ly: *const Layer, in: SeqMoeIn, heads: ?*std.ArrayList(A), rides: bool) !A {
    const rows = sp.L - sp.expert_tail;
    // A short cut keeps its own tile height, so padding cannot take the round.
    const width = if (sp.parent_rows != null) rows else halfExpertWidth(m, rows, sp.span);
    if (rides) if (m.rider) |r| if (sp.expert_tail == 0) {
        const fits = width >= rows + r.rows;
        const none_of_it: SeqMoeIn = try in.slice(sc, 0, 0);
        const j = try Joined.of(sc, m, ly, if (fits) in else none_of_it);
        if (j.rider != null and fits) {
            const all = try moePartialHeads(sc, m, ly, try padRows(sc, j.in.h, width), try padRows(sc, j.in.idx, width), try padRows(sc, j.in.wts, width), heads);
            return j.part(sc, all, false);
        }
        // No room: the round's rows run on a step's launches, as they do alone.
        if (j.rider != null) _ = try j.part(sc, try j.few(sc, m, ly) orelse try moePartial(sc, m, ly, j.in.h, j.in.idx, j.in.wts), false);
    };
    if (rows == 0) return tailPart(sc, m, ly, in, heads, rides);
    const wide = if (sp.expert_tail == 0) in else try in.slice(sc, 0, rows);
    const h = try padRows(sc, wide.h, width);
    const idx = try padRows(sc, wide.idx, width);
    const wts = try padRows(sc, wide.wts, width);
    const all = try moePartialHeads(sc, m, ly, h, idx, wts, heads);
    const part = if (rows == width) all else try sc.slice(all, 0, 0, rows);
    if (sp.expert_tail == 0) return part;
    return sc.concat(&.{ part, try tailPart(sc, m, ly, try in.slice(sc, rows, sp.L), heads, rides) }, 0);
}

/// The expert launch of a half's last rows, which are a call of their own.
fn tailPart(sc: *Scope, m: *const Dsv41Model, ly: *const Layer, tail: SeqMoeIn, heads: ?*std.ArrayList(A), rides: bool) !A {
    const j: Joined = if (rides) try .of(sc, m, ly, tail) else .{ .in = tail };
    return j.part(sc, try moePartialHeads(sc, m, ly, j.in.h, j.in.idx, j.in.wts, heads), false);
}

/// A half's expert part, built but not summed. Its gate and up gathers are committed now, so GPU work committed before
/// its sum runs ahead of its down gathers and its shared expert.
fn halfExperts(sc: *Scope, m: *Dsv41Model, sp: *const Spans, li: usize, in: SeqMoeIn, rides: bool) !A {
    var heads: std.ArrayList(A) = .empty;
    defer heads.deinit(sc.a);
    const part = try halfExpertPart(sc, m, sp, &m.layers[li], in, &heads, rides);
    try asyncEvalAll(heads.items);
    return part;
}

/// A half's MoE sum: its scatter starts now, after every GPU array committed so far (`halfHop`).
fn halfMoeSum(sc: *Scope, m: *Dsv41Model, r: seq_split.Rows, part: A, scatter: bool) !A {
    const x = try seqScatter(sc, m, r, part, scatter);
    return if (scatter) x else halfHop(sc, x);
}

fn seqFinish(sc: *Scope, sp: *const Spans, r: seq_split.Rows, pf: Staged, mo: A, gather_stream: bool) !void {
    try publishRows(sc, sp, r, pf, try hcExpand(sc, pf.x1, mo, &pf.sp), gather_stream);
}

/// Reuse the halves' CED handoff on a whole row-split pass. A full
/// stream still crosses if any replay row could be outside rank 1.
fn finishWhole(sc: *Scope, m: *Dsv41Model, sp: *const Spans, li: usize, next: bool, r: seq_split.Rows, pf: Staged, local: A) !void {
    if (forms.of(sp.L).ced and !next and sp.L <= MOE_ROWS and sp.whole.len == 2 and
        li + 1 == m.ced_split and m.layers[li + 1].comp != null) if (sp.ced) |slot|
    {
        const h = Half{ .sp = sp.*, .rows = r };
        if (replayFits(sp, &h)) {
            try publishRows(sc, sp, r, pf, local, false);
            hold(slot, try cedHalf(sc, m, sp, &h, li + 1));
            if (sp.replay) |out| try replayRows(sc, m, &h, out);
            return;
        }
    };
    try publishRows(sc, sp, r, pf, local, !next or targetOf(m, sp, li + 1));
}

fn publishRows(sc: *Scope, sp: *const Spans, r: seq_split.Rows, pf: Staged, local: A, gather_stream: bool) !void {
    // The pass's last layer hands every rank the whole stream and mix. Packed with the mix the stream would be copied
    // whole, so each crosses alone.
    var stream = [2]A{ local, pf.sp.pre };
    if (gather_stream) {
        for (0..stream.len) |i| {
            if (sp.half != null) {
                try halfGather(sc, sp, r, &.{stream[i]}, stream[i..][0..1]);
            } else stream[i] = try seqGatherOne(sc, r, sp.L, stream[i]);
        }
    }
    const xs, const pre = stream;
    const start = if (gather_stream) 0 else r.start;
    const end = if (gather_stream) sp.L else r.end;
    for (0..sp.xs.len) |k| {
        const a, const b = sp.bounds(k);
        const owned = a >= start and b <= end;
        hold(&sp.xs[k], if (owned) try sc.slice(xs, 0, a - start, b - start) else none);
        hold(&sp.pres[k], if (owned) try sc.slice(pre, 0, a - start, b - start) else none);
    }
    if (sp.whole.len == 2) {
        hold(&sp.whole[0], xs);
        hold(&sp.whole[1], pre);
    }
}

/// A wide layer's output projections of grouped heads `ob` (`[og, rows, in]`): `wo_a`, and under a tensor split `wo_b`
/// and the sum over the ranks (on the CPU stream). A handle in `m.act` the caller frees.
fn wideOut(sc: *Scope, m: *Dsv41Model, ly: *const Layer, ob: A, dense_wo_a: ?A, sum: bool) !A {
    const oa = try attnOutA(sc, m, ly, ob, dense_wo_a, true);
    const y = try ly.wo_b.apply(sc, oa);
    if (!sum) return sc.out(y);
    return sc.out(try tpSum(sc, m, y));
}

/// Only the inference thread touches MLX. Submit in layer order, irrespective of either reader's readiness.
pub const EngramFlight = struct {
    pass_marks: ?*pass_trace.Head = null,
    layers: []const EngramLayer,
    all: [engram.MAX_LAYERS]A = @splat(none),
    sent: [engram.MAX_LAYERS]bool = @splat(false),
    /// The first table's exchange carries the time of the round before for it.
    price: ?*@import("row_steps.zig").Price = null,

    pub fn deinit(f: *EngramFlight) void {
        for (&f.all) |*x| hold(x, none);
    }

    fn send(f: *EngramFlight, pf: *engram.Prefetch, at: usize, ek: usize) !void {
        const gather = clusterHooks().tp_gather orelse return error.DsvTpNotJoined;
        if (ek == 0) if (f.pass_marks) |h| h.point(&h.before);
        const bytes = try pf.packet(at, ek);
        if (ek == 0) if (f.pass_marks) |h| h.point(&h.after);
        round_gaps.mark(.packet);
        if (ek == 0) if (f.price) |p| p.tell(bytes);
        const mine = mlx.mlx_array_new_data(bytes.ptr, &.{ci(bytes.len)}, 1, .uint8);
        defer _ = mlx.mlx_array_free(mine);
        f.all[ek] = try gather(mine);
        f.sent[ek] = true;
        try asyncEval(f.all[ek]);
    }

    pub fn receive(f: *EngramFlight, pf: *engram.Prefetch, at: usize, ek: usize) !void {
        // A first-layer table has no preceding layer to launch it.
        if (f.all[ek].ctx == null) try f.send(pf, at, ek);
        const all = f.all[ek];
        defer hold(&f.all[ek], none);
        try mlx.check(mlx.mlx_array_eval(all));
        round_gaps.mark(.table);
        const bytes = (mlx.mlx_array_data_uint8(all) orelse return error.EngramRead)[0..mlx.mlx_array_size(all)];
        if (ek == 0) if (f.price) |p| p.told(bytes);
        try pf.receive(at, ek, bytes);
    }
};

/// What crosses layers in `extend`: each span's stream and mix, the picks
/// attention layers hand down.
pub const Spans = struct {
    xs: []A,
    pres: []A,
    topks: []A,
    cands: []A,
    span: usize,
    L: usize,
    p0: usize,
    ncols: usize,
    prefetch: ?*engram.Prefetch = null,
    flight: ?*EngramFlight = null,
    /// The original grid and the slot of this view's first prefetched span.
    grid: ?struct { at: usize, first: usize, slot: usize = 0 } = null,
    half: ?enum { a, b } = null,
    /// The rows of the pass this half belongs to: they pick its form.
    chunk_rows: ?usize = null,
    /// In a half that the table cut, the whole pass's router dispatch width.
    parent_rows: ?usize = null,
    /// Final rows of half B whose experts keep the plain split's last call width.
    expert_tail: usize = 0,
    /// A replay tail's first position (`Shared.floor`).
    floor: ?usize = null,
    /// two held slots, the last wide layer's whole stream `[L, hc, D]` and FFN mix,
    /// whose row slices `xs` / `pres` hold (none: not one array's slices); empty: no slots.
    whole: []A = &.{},
    /// An encode pass: where row owners put CED's compressor rows of every span
    /// (`cedHalf`), gathered in place of the stream. Otherwise left none.
    ced: ?*A = null,
    /// A replaying chunk, with `ced`: where owners put the rows the decoder replays
    /// (`replayRows`), gathered with CED's rows in place of the whole stream.
    replay: ?*ReplayIn = null,
    /// The drafter's main row of each span at each target layer, `[span * targets + target]`; empty: none is taken.
    main: []A = &.{},
    /// `main` holds the streams themselves, for one launch at the step's end (`dkern.ends.mainRows`).
    streams: bool = false,
    /// Whether each row is a picture's, `[L]` bool; none: the rows hold none.
    img: A = none,
    /// One text row of one state, whose layers `blockFused` takes.
    lone: bool = false,
    /// A step begun ahead, and the one that takes it: the tables' rows, which come late.
    late: ?*late_rows.Late = null,

    /// Whether a Mac's own rows run with the kernels their number gives.
    fn ownRows(sp: *const Spans) bool {
        return forms.of(sp.chunk_rows orelse sp.L).share;
    }

    /// Whether own rows' work runs under the gathers of a pass that is shared as one piece.
    fn underGather(sp: *const Spans) bool {
        return forms.of(sp.L).share and sp.half == null and sp.floor == null and sp.span == SPAN and sp.L <= MOE_ROWS;
    }

    /// The next layer has the stream from the layer before it (`Ahead`), not from the slots.
    fn emptied(sp: *const Spans) void {
        for ([_][]A{ sp.xs, sp.pres, sp.whole }) |slots| for (slots) |*x| hold(x, none);
    }

    /// Where each Mac's own rows fall in two pieces (`forms.Form.pieces`); null: they stay whole.
    fn rowCut(sp: *const Spans) ?RowCut {
        return if (forms.of(sp.L).pieces and sp.underGather()) .of(sp.L) else null;
    }

    fn scatter(sp: *const Spans) bool {
        const rows = sp.chunk_rows orelse sp.L;
        return forms.of(rows).scatter and rows <= MOE_ROWS and sp.floor == null;
    }

    /// Rows `[lo, hi)` of `img`.
    fn imgOf(sp: *const Spans, sc: *Scope, lo: usize, hi: usize) !A {
        return if (sp.img.ctx == null) none else sc.slice(sp.img, 0, lo, hi);
    }

    pub fn sendEngram(sp: *const Spans, li: usize) !void {
        const f = sp.flight orelse return;
        for (f.layers, 0..) |*e, ek| if (e.layer == li + 1 and !f.sent[ek]) {
            if (sp.late) |l| {
                try l.send(ek, clusterHooks().tp_gather orelse return error.DsvTpNotJoined);
                f.sent[ek] = true;
            } else if (sp.prefetch) |pf| try f.send(pf, sp.p0, ek);
        };
    }

    /// Whether a host stops for a table's rows behind layer `li`. The rank whose drive is slow hands no layer over meanwhile, for as
    /// long as the drive takes, and the other rank's launches of the layers up to that table wait for them.
    fn behindRead(sp: *const Spans, li: usize) bool {
        if (sp.prefetch == null) return false;
        const f = sp.flight orelse return false;
        for (f.layers) |*e| if (e.layer > li) return true;
        return false;
    }

    fn takeEngram(sp: *const Spans, pf: *engram.Prefetch, layer: usize, k: usize) !engram.Table.Raw {
        const at, const slot = if (sp.grid) |g| .{ g.at, g.slot + (k - g.first) } else .{ sp.p0, k };
        if (!try pf.received(at, layer)) try sp.flight.?.receive(pf, at, layer);
        const rows = try pf.take(at, layer, slot);
        if (layer == 0) if (sp.flight) |flight| if (flight.pass_marks) |times| pass_trace.mark(&times.data, .table);
        return rows;
    }

    fn bounds(sp: *const Spans, k: usize) [2]usize {
        const lo = k * sp.span;
        return .{ lo, @min(sp.L, lo + sp.span) };
    }
};

/// `n` spans over rows [p0, p0 + L) in `held`'s slots: streams, mixes, picks and candidates.
pub fn spansOf(held: []A, n: usize, span: usize, L: usize, p0: usize) Spans {
    return .{ .xs = held[0..n], .pres = held[n .. 2 * n], .topks = held[2 * n .. 3 * n], .cands = held[3 * n .. 4 * n], .span = span, .L = L, .p0 = p0, .ncols = 0 };
}

/// CED: layer `li`'s compressor over every row of `sp`: the decoder's global KV and index keys exist at every position.
fn cedCompress(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, sp: *const Spans, li: usize) !void {
    const ly = &m.layers[li];
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    if (cedJoined(m, sp.xs.len)) {
        const parts = try gpa.alloc(A, sp.xs.len);
        defer gpa.free(parts);
        const eps = try hcEps(&sc, m);
        for (sp.xs, sp.pres, parts) |x, pre, *part| {
            var sub = Scope.init(gpa, m.s);
            defer sub.deinit();
            part.* = try sc.keep(sub.out(try cedProjection(&sub, m, li, x, pre, eps)));
        }
        return compressSpans(m, st, li, try sc.concat(parts, 0), sp.p0, sp.span);
    }
    for (sp.xs, sp.pres, 0..) |x, pre, k| try compressFrom(&sc, m, st, li, &ly.comp.?, try cedProjection(&sc, m, li, x, pre, null), sp.p0 + k * sp.span);
}

/// Whether `cedCompress` pools every span's rows in one pass (`compressSpans`) or span by span.
fn cedJoined(m: *const Dsv41Model, n_spans: usize) bool {
    return n_spans >= 2 and m.cfg.hidden_size % m.hc_tg == 0;
}

/// The rows `cedCompress` pools for one span's stream `x` and mix `pre` entering layer `li`. `eps` (`hcEps`) takes
/// the joined pass's mix kernel, null the span-by-span one.
fn cedProjection(sc: *Scope, m: *Dsv41Model, li: usize, x: A, pre: A, eps: ?A) !A {
    const ly = &m.layers[li];
    // CED reads only h. Role zero uses the previous mix, so no mix logits or Sinkhorn are needed.
    const h = if (eps) |e| (try hcStageLaunch(sc, m, x, null, pre, &ly.hc_attn, ly.attn_norm, e, true)).h else (try hcPreNormWide(sc, m, x, pre, &ly.hc_attn, ly.attn_norm)).h;
    return compressorProjection(sc, m, li, &ly.comp.?, h);
}

/// `cedCompress`, or with `rows` (the halves' `Spans.ced`) the same pooling of rows already projected.
fn cedCompressFrom(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, sp: *const Spans, li: usize, rows: A) !void {
    if (rows.ctx == null) return cedCompress(m, gpa, st, sp, li);
    if (cedJoined(m, sp.xs.len)) return compressSpans(m, st, li, rows, sp.p0, sp.span);
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    for (0..sp.xs.len) |k| {
        const lo, const hi = sp.bounds(k);
        try compressFrom(&sc, m, st, li, &m.layers[li].comp.?, try sc.slice(rows, 0, lo, hi), sp.p0 + k * sp.span);
    }
}

/// CED's rows of one half (`cedProjection` over this rank's spans of it, gathered): `[half.sp.L, ...]`. `whole`: the
/// chunk's spans, whose count picks the projection's kernel as `cedCompress` does.
fn cedHalf(sc: *Scope, m: *Dsv41Model, whole: *const Spans, half: *const Half, li: usize) !A {
    const sp = &half.sp;
    const r = half.rows;
    const first = r.start / sp.span;
    const past = (r.end + sp.span - 1) / sp.span;
    const parts = try sc.a.alloc(A, past - first);
    defer sc.a.free(parts);
    const eps = if (cedJoined(m, whole.xs.len)) try hcEps(sc, m) else null;
    for (parts, first..) |*part, k| part.* = try cedProjection(sc, m, li, sp.xs[k], sp.pres[k], eps);
    var all: [1]A = undefined;
    try halfGather(sc, sp, r, &.{try joinRows(sc, parts)}, &all);
    return all[0];
}

/// A replaying chunk's last `rows` rows, the decoder's input: their stream and mix entering CED's split layer, on every
/// rank.
const ReplayIn = struct {
    rows: usize,
    x: A = none,
    pre: A = none,

    fn deinit(r: *ReplayIn) void {
        hold(&r.x, none);
        hold(&r.pre, none);
    }
};

/// Whether `sp`'s replayed rows are all rank 1's rows of half `b` (no replay: true). Both ranks decide alike.
fn replayFits(sp: *const Spans, b: *const Half) bool {
    const r = sp.replay orelse return true;
    return seq_split.Rows.init(b.sp.L, b.sp.span, 1).len() >= r.rows;
}

/// Half `b`'s last `out.rows` rows after the halves' last layer (`seqFinish` left this rank's in `b.sp.whole`), rank
/// 1's (`replayFits`). Each rank sends its own last rows of `b`, stream and mix in one gather; rank 0's go unread.
fn replayRows(sc: *Scope, m: *Dsv41Model, b: *const Half, out: *ReplayIn) !void {
    const sp = &b.sp;
    const n = out.rows;
    const end = b.rows.len();
    const parts = [2]A{ try sc.slice(sp.whole[0], 0, end - n, end), try sc.slice(sp.whole[1], 0, end - n, end) };
    const rank = m.tp.rank;
    var both: [2]A = undefined;
    try halfGatherTo(sc, .{ .start = rank * n, .end = (rank + 1) * n, .width = n }, 2 * n, &parts, &both);
    hold(&out.x, try sc.slice(both[0], 0, n, 2 * n));
    hold(&out.pre, try sc.slice(both[1], 0, n, 2 * n));
}

/// CED: `cedCompress`, then `sp`'s last rows become `tsp`'s spans, the decoder's input; `sp`'s streams are released.
/// The rows before the tail get no decoder window KV, which no tail query reaches: the tail's band stops at its first
/// row. With the halves' CED `rows` and replayed rows `in` only the pooling runs here.
fn cedReplayIn(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, sp: *const Spans, tsp: *const Spans, li: usize, rows: A, in: *const ReplayIn) !void {
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    if (in.x.ctx != null) {
        try cedCompressFrom(m, gpa, st, sp, li, rows);
        // Committed now, the pooling runs while the host builds the decoder layers.
        var ev: std.ArrayList(A) = .empty;
        defer ev.deinit(gpa);
        try appendLayerState(gpa, &ev, &st.layers[li]);
        try asyncEvalAll(ev.items);
        for (0..tsp.xs.len) |k| {
            const lo, const hi = tsp.bounds(k);
            hold(&tsp.xs[k], try sc.slice(in.x, 0, lo, hi));
            hold(&tsp.pres[k], try sc.slice(in.pre, 0, lo, hi));
        }
    } else {
        try cedCompress(m, gpa, st, sp, li);
        // The tail's rows come from the spans it overlaps.
        const skip = sp.L - tsp.L;
        const k0 = skip / sp.span;
        const x = try sc.concat(sp.xs[k0..], 0);
        const pre = try sc.concat(sp.pres[k0..], 0);
        const off = skip - k0 * sp.span;
        for (0..tsp.xs.len) |k| {
            const lo, const hi = tsp.bounds(k);
            hold(&tsp.xs[k], try sc.slice(x, 0, off + lo, off + hi));
            hold(&tsp.pres[k], try sc.slice(pre, 0, off + lo, off + hi));
        }
    }
    for ([_][]A{ sp.xs, sp.pres, sp.topks, sp.cands }) |slots| for (slots) |*s| hold(s, none);
}

pub fn prefetchedEngram(sc: *Scope, sp: *const Spans, e: *const EngramLayer, ek: usize, k: usize) !A {
    if (sp.late) |l| {
        const r = &l.rows[ek];
        if (r.told.ctx == null) return error.EngramRead;
        return sc.keep(try e.table.dequantArrays(r.w, r.s, r.b, sc.s));
    }
    const lo, const hi = sp.bounds(k);
    const pf = sp.prefetch orelse return error.EngramRead;
    const raw = try sp.takeEngram(pf, ek, k);
    defer raw.deinit(pf.gpa);
    return sc.keep(try e.table.dequant(raw, (hi - lo) * sp.ncols, sc.s));
}

/// The stream after an Engram layer: a picture's rows (`img`) pass it unwritten.
fn keepPictures(sc: *Scope, img: A, before: A, after: A) !A {
    return if (img.ctx == null) after else sc.where(try sc.reshape(img, &.{ -1, 1, 1 }), before, after);
}

/// Span `k`'s stream entering layer `li`, its Engram write in it; the drafter's main row taken off it at a target.
pub fn spanIn(sc: *Scope, m: *Dsv41Model, sp: *const Spans, li: usize, k: usize) !A {
    const lo, const hi = sp.bounds(k);
    var x = sp.xs[k];
    for (m.engrams, 0..) |*e, ek| {
        if (e.layer != li) continue;
        const er = try sc.reshape(try prefetchedEngram(sc, sp, e, ek, k), &.{ ci(hi - lo), -1 });
        x = try keepPictures(sc, try sp.imgOf(sc, lo, hi), x, try engramApply(sc, m, e, x, er));
    }
    if (sp.main.len > 0) if (m.dspark.?.target(li)) |t| hold(&sp.main[k * m.dspark.?.targets.len + t], if (sp.streams) x else try dspark.mainRow(sc, m, x));
    return x;
}

// ── compiled decode stretches ────────────────────────────────────────────

/// Blocks of at most this many rows take the decode-width kernels, whose grids carry the
/// rows, and run the stretches around attention's state as compiled graphs, one per layer: what precedes attention, its
/// projections, and the FFN half of the block.
pub const region_rows = 16;

pub const Region = enum { attn_in, q_kv, q_rows, attn_out, ffn_pre };
const LayerRegions = struct {
    m: *Dsv41Model,
    li: usize,
    fns: [std.enums.values(Region).len]mlx.mlx_closure = @splat(.{}),
};

pub fn compiledAt(m: *const Dsv41Model, rows: usize) bool {
    return rows <= region_rows and m.regions.len > 0;
}

fn compileRegions(m: *Dsv41Model) !void {
    m.regions = try m.gpa.alloc(LayerRegions, m.n_layers);
    for (m.regions, 0..) |*r, li| r.* = .{ .m = m, .li = li };
    for (m.regions) |*r| inline for (comptime std.enums.values(Region)) |kind| {
        const raw = mlx.mlx_closure_new_func_payload(&RegionBody(kind).call, @ptrCast(r), null);
        defer _ = mlx.mlx_closure_free(raw);
        try mlx.check(mlx.mlx_compile(&r.fns[@backingInt(kind)], raw, false));
    };
}

fn freeRegions(m: *Dsv41Model) void {
    for (m.regions) |r| for (r.fns) |f| if (f.ctx != null) {
        _ = mlx.mlx_closure_free(f);
    };
    m.gpa.free(m.regions);
    m.regions = &.{};
}

pub fn runRegion(sc: *Scope, m: *const Dsv41Model, li: usize, comptime kind: Region, args: []const A, out: []A) !void {
    const in = mlx.mlx_vector_array_new_data(args.ptr, args.len);
    defer _ = mlx.mlx_vector_array_free(in);
    var res = mlx.mlx_vector_array_new();
    defer if (res.ctx != null) {
        _ = mlx.mlx_vector_array_free(res);
    };
    const r = &m.regions[li];
    const f = r.fns[@backingInt(kind)];
    // A stretch left uncompiled (`compileRegions`), or one past the rows its compiled graph serves: its body, eager,
    // sets `res` to its outputs.
    const limit = if (kind == .attn_in) m.batch.round_rows else region_rows;
    if (f.ctx == null or dim(args[0], 0) > limit) {
        _ = mlx.mlx_vector_array_free(res);
        res = .{ .ctx = null };
        try RegionBody(kind).run(r.m, li, &res, in);
    } else {
        try mlx.check(mlx.mlx_closure_apply(&res, f, in));
    }
    for (out, 0..) |*o, i| {
        var x = mlx.mlx_array_new();
        o.* = try sc.res(mlx.mlx_vector_array_get(&x, res, i), &x);
    }
}

fn RegionBody(comptime kind: Region) type {
    return struct {
        fn call(res: *mlx.mlx_vector_array, in: mlx.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const r: *const LayerRegions = @ptrCast(@alignCast(payload.?));
            run(r.m, r.li, res, in) catch return -1;
            return 0;
        }

        fn run(m: *Dsv41Model, li: usize, res: *mlx.mlx_vector_array, in: mlx.mlx_vector_array) !void {
            const ly = &m.layers[li];
            var a: [8]A = undefined;
            const n = mlx.mlx_vector_array_size(in);
            for (a[0..n], 0..) |*x, i| {
                x.* = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_vector_array_get(x, in, i));
            }
            defer for (a[0..n]) |x| {
                _ = mlx.mlx_array_free(x);
            };
            var sc = Scope.init(std.heap.page_allocator, m.s);
            defer sc.deinit();
            switch (kind) {
                // x, the previous FFN mix -> the attention's mix and its normed input
                .attn_in => {
                    const pa = try hcPreNorm(&sc, m, a[0], a[1], &ly.hc_attn, ly.attn_norm);
                    res.* = mlx.mlx_vector_array_new_data(&.{ pa.sp.pre, pa.sp.post, pa.sp.comb, pa.h }, 4);
                },
                // the attention's input and position -> its query, window row and query latent
                .q_kv => {
                    const pj = try qkvProj(&sc, m, ly, ropeFor(m, li).fwd, a[0], a[1]);
                    res.* = mlx.mlx_vector_array_new_data(&.{ pj.q, pj.kv, pj.qr }, 3);
                },
                // Independent requests need their own positions after the shared projections.
                .q_rows => {
                    const pj = try roundRows(&sc, m, ly, a[0]);
                    res.* = mlx.mlx_vector_array_new_data(&.{ pj.q, pj.kv, pj.qr }, 3);
                },
                // the inverse-roped attention heads -> the attention's output
                .attn_out => res.* = mlx.mlx_vector_array_new_data(&.{try attnOutRoped(&sc, m, ly, a[0])}, 1),
                // x, the attention's output and mix -> the new stream, the FFN's mix, its normed input and its routes
                .ffn_pre => {
                    const sa: Split = .{ .pre = a[2], .post = a[3], .comb = a[4] };
                    const pf = try hcExpandPreNorm(&sc, m, a[0], a[1], &sa, sa.pre, &ly.hc_ffn, ly.ffn_norm);
                    const r = try routeFrom(&sc, m, ly, try gateRows(&sc, m, ly, pf.h));
                    res.* = mlx.mlx_vector_array_new_data(&.{ pf.x1, pf.sp.pre, pf.sp.post, pf.sp.comb, pf.h, r.idx, r.wts }, 7);
                },
            }
        }
    };
}

/// `slot` takes `x`, which the caller owned; the array it held is freed.
fn holdOwned(slot: *A, x: A) void {
    if (slot.ctx != null) _ = mlx.mlx_array_free(slot.*);
    slot.* = x;
}

/// Point `slot` at `x` (a new handle), releasing what it held.
pub fn hold(slot: *A, x: A) void {
    if (slot.ctx == x.ctx) return;
    var o = mlx.mlx_array_new();
    if (x.ctx != null) _ = mlx.mlx_array_set(&o, x) else {
        _ = mlx.mlx_array_free(o);
        o = none;
    }
    if (slot.ctx != null) _ = mlx.mlx_array_free(slot.*);
    slot.* = o;
}

pub fn appendLayerState(gpa: std.mem.Allocator, ev: *std.ArrayList(A), ls: *const LState) !void {
    try ev.append(gpa, ls.win.buf);
    for ([_]?Rows{ ls.comp, ls.idx_k }) |x| if (x) |r| if (r.array().ctx != null) try ev.append(gpa, r.array());
    // A chunk on the wide scorer has no launch that reads its key exponents, so they are made here.
    if (ls.idx8.ke.ctx != null) try ev.append(gpa, ls.idx8.ke);
    if (ls.pend_kv.ctx != null) try ev.append(gpa, ls.pend_kv);
    if (ls.pend_gate.ctx != null) try ev.append(gpa, ls.pend_gate);
}

/// Each chunk reads the next one's Engram rows ahead. Only a fresh prompt reads from zero.
/// A restored prompt starts with the restored history at `st.n` and uses absolute positions.
/// `rows`: how many of its ids run in chunks. `whole`: both ranks run its first chunk whole (`firstWhole`).
pub fn armPrompt(m: *Dsv41Model, st: *State, prompt: []const u32, rows: usize, whole: bool) !void {
    st.disarm();
    if (prompt.len <= region_rows) return;
    st.armed = .{ .prompt = try st.gpa.dupe(u32, prompt), .rows = rows, .whole_at = if (whole) st.n else null };
    if (st.n == 0) m.readFirstEngram(st, chunkEnd(m, 0, rows));
}

/// Every row's logits.
pub fn extendAll(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, ids: []const u32, pics: images.Rows) !A {
    return extendChunk(m, gpa, st, ids, .all, 0, pics, null);
}

/// Whether a prompt chunk with more of its prompt behind it runs the encoder alone (`Want.encode`): the last chunk's
/// replay needs `min_chunk` rows of its own.
fn canEncodeChunk(m: *const Dsv41Model, rows: usize, rem: usize) bool {
    if (m.ced_split == null) return false;
    const min_chunk = m.cfg.sliding_window + m.ced_min_skip;
    return rows >= min_chunk and rem > min_chunk;
}

/// A prompt chunk with `rem` rows of the prompt behind it, its logits unread: the decoder's layers and the head are
/// skipped where the last chunk's replay makes up for them.
pub fn extendPrompt(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, ids: []const u32, rem: usize, pics: images.Rows) !void {
    const out = try extendCold(m, gpa, st, ids, if (canEncodeChunk(m, ids.len, rem)) .encode else .last, pics);
    if (out.ctx != null) _ = mlx.mlx_array_free(out);
}

/// The last row's logits.
pub fn extendLast(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, ids: []const u32, pics: images.Rows) !A {
    return extendCold(m, gpa, st, ids, .last, pics);
}

/// A prompt chunk of at least `LEAD_MIN` rows whose Engram rows nothing read ahead sends its first half ahead of the
/// rest (0: the chunk runs whole): the drive reads the rest behind it, where the whole chunk holds the GPU at the first
/// Engram layer until its last row is read. A narrower lead feeds the matrix units too few rows an expert.
pub fn leadRows(L: usize, read_ahead: bool) usize {
    return if (read_ahead or L < LEAD_MIN) 0 else L / 2 / SPAN * SPAN;
}
pub const LEAD_MIN: usize = 4096;
/// The fewest rows both halves of which run on the wide tiles.
const WIDE_HALVES: usize = 6656;

/// Whether this rank would run the first chunk of a prompt's rows `ids` at `pos`, which follow `hist`, whole: the page cache holds so
/// many of its rows of the first Engram table that a lead costs more than it hides. The ranks hold different rows, so both must say so (`armPrompt`).
pub fn firstWhole(m: *const Dsv41Model, hist: []const u32, pos: usize, ids: []const u32) bool {
    if (ids.len < LEAD_MIN) return false;
    const rows = chunkEnd(m, pos, pos + ids.len) - pos;
    const lead = leadRows(rows, false);
    if (lead == 0 or !wholeServes(m, rows, lead)) return false;
    const held, const asked = sampleRows(m, hist, ids[0..rows]) orelse return false;
    return chunk_plan.warm(held, asked, rows);
}

/// Whether a chunk of `rows` rows runs whole on the tiles its lead and its rest run on, so the cut moves no word. A chunk
/// under `WIDE_HALVES` rows runs whole too: its halves are too short for the wide tiles.
fn wholeServes(m: *const Dsv41Model, rows: usize, lead: usize) bool {
    if (rows < WIDE_HALVES) return true;
    if (sequenceRows(m, rows, m.span) == null) return false;
    for ([_]usize{ rows, lead, rows - lead }) |n| if (!wideCalls(m, n)) return false;
    return true;
}

fn wideCalls(m: *const Dsv41Model, rows: usize) bool {
    if (stockHalfCut(m, rows, m.span) != null and retainedExpertTail(m, rows) == 0) return true;
    const group = @max(1, m.moe_rows / m.span) * m.span;
    if (rows > group and !wideExpertShape(&m.cfg, group)) return false;
    return wideExpertShape(&m.cfg, (rows - 1) % group + 1);
}

/// How many of the first Engram table's rows this rank reads for a sample of `ids`, which follow `hist`, the page cache holds, and
/// how many it asked for. The later tables have no say: their rows are read behind the layers before theirs. Nothing is read. Null
/// where the kernel cannot be asked or the codes go past a tight cache.
fn sampleRows(m: *const Dsv41Model, hist: []const u32, ids: []const u32) ?[2]usize {
    const hs = &(m.hash orelse return null);
    if (m.engrams.len == 0 or m.engrams.len != hs.n_layers or engramCacheTight()) return null;
    const nc = hs.cols();
    const orders = hs.max_ngram - 1;
    const probes = @min(chunk_plan.probe_tokens, ids.len);
    const first = &m.engrams[0].table;
    var rows: [chunk_plan.probe_tokens * (engram.MAX_NGRAM - 1)]u32 = undefined;
    var n: usize = 0;
    for (0..probes) |i| {
        const p = chunk_plan.position(ids.len, probes, i);
        var back: [engram.MAX_NGRAM]u32 = undefined;
        const have = @min(orders, hist.len + p);
        for (back[0..have], 0..) |*o, k| {
            const behind = have - k;
            o.* = if (behind <= p) m.compressedId(ids[p - behind], true) else hist[hist.len - (behind - p)];
        }
        var out: [engram.MAX_LAYERS * engram.MAX_COLS]u32 = undefined;
        hs.rows(back[0..have], &.{m.compressedId(ids[p], true)}, out[0 .. hs.n_layers * nc]);
        // One head of each n-gram size: the heads of one n-gram were read together.
        for (0..orders) |o| {
            const id = out[o * hs.heads];
            if (!first.owns(id)) continue;
            rows[n] = id;
            n += 1;
        }
    }
    return .{ first.cached(rows[0..n]) orelse return null, n };
}

/// The rows of a prompt's chunk: past 16384 rows it runs as two wide halves.
pub const prompt_chunk: usize = 32768;
/// Short passes for the two-rank test pack.
pub var test_chunk: usize = 0;

/// Where the prompt chunk at `pos` ends, for a prompt whose first `prefix` ids run in chunks (its last id is a step of
/// its own). A tail under `ride_rows` joins the last chunk, the first chunk takes a tail of up to half its width, and a
/// tail too short for the router's regular GEMM runs alone where its chunk would be longer than `prompt_chunk`, or with
/// `whole_tail` off anywhere. Both ranks cut by this rule alone, and the read-ahead asks it for the next chunk.
pub fn chunkEnd(m: *const Dsv41Model, pos: usize, prefix: usize) usize {
    if (builtin.is_test and test_chunk != 0) return @min(pos + test_chunk, prefix);
    const full = @min(pos + prompt_chunk, prefix);
    const merged = if (prefix - full < seq_split.ride_rows) prefix else full;
    const wide = wide_tail.end(pos, prefix, prompt_chunk, merged, wide_tail.Mode.first.bound(pos, prompt_chunk, 2 * seq_split.wide_half_rows));
    return whole_tail.end(pos, wide, wide_tail.alone(.of(MOE_ROWS, seq_split.ride_rows, m.cfg.hidden_size), pos, prefix, wide), prompt_chunk);
}

/// Whether a prompt's `rows` rows at `pos` can run in the chunks of its first `prefix` alone, the last one longer by the rows behind them: those lie
/// in the rings' slack. Keep a decode-width pass small and never give up an existing split or introduce a cold lead.
pub fn lastRide(m: *const Dsv41Model, pos: usize, prefix: usize, rows: usize) bool {
    if (prefix == 0 or rows <= prefix or rows - prefix > RING_SLACK) return false;
    if (prefix <= region_rows and rows > region_rows) return false;
    for (0..m.n_layers) |li| if (m.ratio(li) > 2) return false;
    var at = pos;
    while (true) {
        const end = chunkEnd(m, at, pos + prefix);
        const long = chunkEnd(m, at, pos + rows);
        // Preserve the veto on adding a new short span to an already split pass.
        // At 32000 + 4 that would pad both owners by a span just for the riders.
        if (end == pos + prefix) return long == pos + rows and
            (!longSpan(m, long - at, m.span) or longSpan(m, end - at, m.span)) and
            (end - at >= LEAD_MIN or long - at < LEAD_MIN) and
            (sequenceRows(m, end - at, m.span) == null or sequenceRows(m, long - at, m.span) != null) and
            (promptHalfCut(m, end - at, m.span) == null or promptHalfCut(m, long - at, m.span) != null);
        if (long != end) return false;
        at = end;
    }
}

/// The rows of `st`'s armed prompt's chunk at `p1`; 0 where the chunks end there.
fn nextRows(m: *const Dsv41Model, st: *const State, p1: usize) usize {
    const a = st.armed orelse return 0;
    return if (p1 >= a.rows) 0 else chunkEnd(m, p1, a.rows) - p1;
}

fn coldLead(m: *const Dsv41Model, st: *const State, ids: []const u32) usize {
    const a = st.armed;
    if (a) |x| if (st.n == 0 and x.first_outer != 0 and x.first_outer == ids.len and std.mem.eql(u32, x.prompt[0..ids.len], ids))
        return if (x.first.rows == ids.len) 0 else x.first.rows;
    if (m.engrams.len == 0 or m.ced_split == null) return 0;
    if (a) |x| if (x.whole_at == st.n) return 0;
    // Both ranks cut the chunk the same way from its rows alone: what one rank's page cache holds is not the other's.
    return leadRows(ids.len, if (a) |x| x.covers(st.n, ids.len) else false);
}

/// `extendChunk` of a prompt chunk for `want` (`.last` or `.encode`), its lead (`leadRows`) run first without the
/// decoder's replay, which the rest of the chunk makes at its own end when `want == .last`.
fn extendCold(m: *Dsv41Model, gpa: std.mem.Allocator, st: *State, ids: []const u32, want: Want, pics: images.Rows) !A {
    const lead = coldLead(m, st, ids);
    if (trial.listens()) trial.observed.lead += lead;
    const p1 = st.n + ids.len;
    if (lead == 0) return extendChunk(m, gpa, st, ids, want, nextRows(m, st, p1), pics, null);
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const first, const rest = try pics.split(&sc, if (pics.keys.len > 0) m.imageRows(ids[0..lead]) else 0);
    _ = try extendChunk(m, gpa, st, ids[0..lead], .encode, ids.len - lead, first, null);
    return extendChunk(m, gpa, st, ids[lead..], want, nextRows(m, st, p1), rest, null);
}

// ── tests ──

test "dsv41_tp prompt cut: a prompt's chunks are the ones the server's pair cuts at 32768 rows" {
    const t = std.testing;
    var m: Dsv41Model = undefined;
    m.cfg = .{};
    m.cfg.hidden_size = 5120;
    const cases = [_]struct { prefix: usize, ends: []const usize }{
        .{ .prefix = 300, .ends = &.{300} },
        // A first chunk takes a tail of up to half its width, a later one only a tail under 512 rows.
        .{ .prefix = 44125, .ends = &.{44125} },
        .{ .prefix = 65536 + 300, .ends = &.{ 32768, 65836 } },
        .{ .prefix = 109027, .ends = &.{ 32768, 65536, 98304, 109027 } },
        // A tail the router's regular GEMM does not take runs alone.
        .{ .prefix = 33768, .ends = &.{ 32768, 33768 } },
    };
    for (cases) |c| {
        var at: usize = 0;
        for (c.ends) |end| {
            try t.expectEqual(end, chunkEnd(&m, at, c.prefix));
            at = end;
        }
        try t.expectEqual(c.prefix, at);
    }
}

test "dsv41_tp prompt tail: a pass that holds its tail keeps it, one longer than a chunk gives it away" {
    const t = std.testing;
    var m: Dsv41Model = undefined;
    m.cfg = .{};
    m.cfg.hidden_size = 5120;
    const grid = MOE_ROWS;
    // Where the pass starts, where the prompt ends, the pass's end when cut at the grid and when kept.
    for ([_][4]usize{
        // 4,200 new tokens behind 29,996.
        .{ 29996, 34192, 4 * grid, 34192 },
        .{ 29996, 41992, 5 * grid, 41992 },
        .{ 700, grid + 512, grid, grid + 512 },
        .{ 700, grid + 1706, grid, grid + 1706 },
        // A new prompt of just one chunk, and the longest later pass.
        .{ 0, 3 * grid + 1000, 3 * grid, 3 * grid + 1000 },
        .{ 1000, prompt_chunk + 1000, prompt_chunk, prompt_chunk + 1000 },
        .{ prompt_chunk, 7 * grid + 1000, 7 * grid, 7 * grid + 1000 },
        // Longer than a chunk: the tail runs by itself either way.
        .{ 0, prompt_chunk + 1000, prompt_chunk, prompt_chunk },
        .{ 0, 5 * grid + 1000, 5 * grid, 5 * grid },
        // Nothing to cut: tails under and over, one the pass starts behind, and a full chunk before the last.
        .{ 700, grid + 511, grid + 511, grid + 511 },
        .{ 700, grid + 1707, grid + 1707, grid + 1707 },
        .{ grid, grid + 1000, grid + 1000, grid + 1000 },
        .{ prompt_chunk, 2 * prompt_chunk + 1000, 2 * prompt_chunk, 2 * prompt_chunk },
    }) |c| {
        try t.expectEqual(c[2], wide_tail.alone(.of(MOE_ROWS, seq_split.ride_rows, m.cfg.hidden_size), c[0], c[1], c[3]));
        try t.expectEqual(c[3], chunkEnd(&m, c[0], c[1]));
    }
    // At any start and end a pass is one of the pass's two ends, and no longer than a chunk where they differ.
    var kept: usize = 0;
    var pos: usize = 0;
    while (pos < 2 * prompt_chunk) : (pos += 331) {
        var prefix = pos + 1;
        while (prefix < pos + 2 * prompt_chunk) : (prefix += 97) {
            const now = chunkEnd(&m, pos, prefix);
            const before = wide_tail.alone(.of(MOE_ROWS, seq_split.ride_rows, m.cfg.hidden_size), pos, prefix, now);
            if (now == before) continue;
            kept += 1;
            try t.expect(now == prefix and now - pos <= prompt_chunk and before % grid == 0);
        }
    }
    try t.expect(kept > 1000);
}

test "dsv41_tp prompt cut: a chunk runs whole only at the position both ranks agreed on, and on one set of tiles" {
    const t = std.testing;
    var m: Dsv41Model = undefined;
    m.cfg = .{};
    m.cfg.hidden_size = 5120;
    m.cfg.moe_intermediate_size = 768;
    m.cfg.num_experts = 256;
    m.cfg.num_experts_per_tok = 8;
    m.span = SPAN;
    m.moe_rows = MOE_ROWS;
    m.ced_split = 1;
    m.tp = .{ .rank = 0, .size = 2 };
    var tables: [1]EngramLayer = undefined;
    m.engrams = &tables;
    // A rest of 961 rows past an 8192-row expert call has tiles of its own.
    for ([_]usize{ 4739, 5298, 6182, 6902, 8192, 9153, 11464, 23295, 32768 }) |rows| try t.expectEqual(rows != 9153, wholeServes(&m, rows, leadRows(rows, false)));
    var ids: [8192]u32 = @splat(3);
    var st: State = .{ .gpa = t.allocator, .layers = &.{} };
    st.n = 700;
    try t.expectEqual(4096, coldLead(&m, &st, &ids));
    st.armed = .{ .prompt = &ids, .rows = ids.len, .whole_at = 700 };
    try t.expectEqual(0, coldLead(&m, &st, &ids));
    st.n = 0;
    try t.expectEqual(4096, coldLead(&m, &st, &ids));
}

test "dsv41_tp prompt cut: a chunk whose first table is mostly in the page cache runs whole, whatever the second table's share, on both ranks" {
    const t = std.testing;
    if (engramCacheTight()) return error.SkipZigTest;
    const nc = 24;
    var hash: engram.Hash = .{ .n_layers = 2, .max_ngram = 4, .heads = 8, .pad = 0 };
    for (0..2) |l| {
        for (hash.mult[l][0..4], 0..) |*x, k| x.* = 1_000_003 * (2 * k + 1) + 20_014 * l;
        for (0..nc) |c| {
            // Every column all over the table, so that a sample meets as many pages as there are.
            hash.primes[l][c] = engram.shared_rows;
            hash.offsets[l][c] = 0;
        }
    }
    var map: [5000]u32 = undefined;
    for (&map, 0..) |*v, i| v.* = @intCast(i);
    var ids: [32769]u32 = undefined;
    var rng = std.Random.DefaultPrng.init(5);
    for (&ids) |*id| id.* = rng.random().uintLessThan(u32, map.len);
    for (0..2) |rank| {
        var tables: [2]EngramLayer = undefined;
        for (&tables, 0..) |*e, i| {
            errdefer for (tables[0..i]) |*x| x.table.close();
            e.table = try engram.openShared(.{ .rank = @intCast(rank), .size = 2 });
        }
        defer for (&tables) |*e| e.table.close();
        var m: Dsv41Model = undefined;
        m.cfg = .{ .hidden_size = 5120, .moe_intermediate_size = 768, .num_experts = 256, .num_experts_per_tok = 8 };
        m.span = SPAN;
        m.moe_rows = MOE_ROWS;
        m.ced_split = 1;
        m.tp = .{ .rank = @intCast(rank), .size = 2 };
        m.token_map = &map;
        m.hash = hash;
        m.engrams = &tables;
        // Held of the first and of the second table in 100, the longest chunk that runs whole, the shortest that sends a lead.
        for ([_][4]usize{ .{ 100, 0, 32768, 0 }, .{ 100, 100, 32768, 0 }, .{ 80, 30, 8192, 32768 }, .{ 80, 0, 8192, 32768 }, .{ 50, 0, 5298, 8192 }, .{ 10, 30, 0, 4739 }, .{ 10, 100, 0, 4739 }, .{ 0, 100, 0, 4739 } }) |case| {
            for (&tables, case[0..2]) |*e, share| if (!try engram.shareOf(&e.table, share)) return error.SkipZigTest;
            for ([_]usize{ 4739, 5298, 6182, 8192, 32768 }) |rows| {
                const whole = firstWhole(&m, ids[0..9], 9, ids[0..rows]);
                if (rows > case[2] and (case[3] == 0 or rows < case[3])) continue;
                errdefer std.debug.print("rank {d}, held {d} and {d} of 100, {d} rows: whole {}\n", .{ rank, case[0], case[1], rows, whole });
                try t.expectEqual(rows <= case[2], whole);
            }
        }
    }
}

test "dsv41_tp images: a picture's positions join no n-gram, and without a picture the image token is text" {
    const t = std.testing;
    var map: [10]u32 = undefined;
    for (&map, 0..) |*v, i| v.* = @intCast(i);
    var m: Dsv41Model = undefined;
    m.cfg = .{ .dsv41_vision = true, .image_token_id = 7 };
    m.token_map = &map;
    var hash: engram.Hash = .{ .n_layers = 1, .max_ngram = 3, .heads = 1, .pad = 9 };
    hash.mult[0][0..3].* = .{ 10007, 20011, 30029 };
    hash.primes[0][0..2].* = .{ 101, 103 };
    m.hash = hash;
    const Case = struct {
        fn run(model: *const Dsv41Model, ids: []const u32, pictures: bool, want: []const u32) ![6 * 2]u32 {
            var st: State = .{ .gpa = t.allocator, .layers = &.{} };
            defer st.hist.deinit(t.allocator);
            const rows = try engramIds(model, t.allocator, &st, ids, pictures);
            defer t.allocator.free(rows);
            try t.expectEqualSlices(u32, want, st.hist.items);
            return rows[0..12].*;
        }
    };
    const D = engram.Hash.DEAD;
    const ids = [_]u32{ 1, 7, 7, 2, 3, 4 };
    const seen = try Case.run(&m, &ids, true, &.{ 1, D, D, 2, 3, 4 });
    const text = try Case.run(&m, &ids, false, &ids);
    // The pair and triple ending at 2 and the triple ending at 3 reach into the picture. The later ones do not.
    for ([_]usize{ 6, 7, 9 }) |i| try t.expect(seen[i] != text[i]);
    try t.expectEqual(text[8], seen[8]);
    try t.expectEqualSlices(u32, text[10..12], seen[10..12]);
    try t.expectEqual(2, m.imageRows(&ids));
    m.cfg.dsv41_vision = false;
    try t.expectEqual(0, m.imageRows(&ids));
    _ = try Case.run(&m, &ids, true, &ids);
}

test "dsv41_tp images: a picture's rows route by their own bias and pass an Engram layer unwritten, on any cut of a chunk" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    var ly: Layer = undefined;
    ly.gate_bias = try sc.keep(mlx.mlx_array_new_data(&[_]f32{ 1, 2 }, &[_]c_int{ 1, 2 }, 2, .float32));
    ly.gate_bias_vl = try sc.keep(mlx.mlx_array_new_data(&[_]f32{ 3, 4 }, &[_]c_int{ 1, 2 }, 2, .float32));
    var sp = spansOf(&.{}, 0, 2, 5, 0);
    // Text rows take the arrays they are given.
    try t.expectEqual(ly.gate_bias.ctx, (try promptBias(&sc, &ly, try sp.imgOf(&sc, 0, 5))).ctx);
    const before = try sc.zeros(&.{ 3, 2, 2 }, .float32);
    const after = try sc.ones(&.{ 3, 2, 2 }, .float32);
    try t.expectEqual(after.ctx, (try keepPictures(&sc, try sp.imgOf(&sc, 0, 3), before, after)).ctx);

    sp.img = try sc.astype(try sc.ints(&.{ 0, 0, 1, 1, 0 }, &.{5}), .bool_);
    const cut = try sp.imgOf(&sc, 1, 4);
    const bias = try promptBias(&sc, &ly, cut);
    const x = try keepPictures(&sc, cut, before, after);
    try evalAll(&.{ bias, x });
    try t.expectEqualSlices(f32, &.{ 1, 2, 3, 4, 3, 4 }, mlx.mlx_array_data_float32(bias).?[0..6]);
    try t.expectEqualSlices(f32, &.{ 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0 }, mlx.mlx_array_data_float32(x).?[0..12]);

    // The halves of a chunk, as this rank's rows of each are read.
    var whole: [4]A = @splat(none);
    sp.xs = &.{};
    const mask = [_]i32{ 0, 1, 1, 0, 1, 0, 0, 1 };
    var held: [16]A = @splat(none);
    var wide = spansOf(&held, 4, 2, 8, 0);
    wide.img = try sc.astype(try sc.ints(&mask, &.{8}), .bool_);
    for (0..2) |rank| for (try pictureHalves(&sc, &wide, 4, @intCast(rank), &whole), [_]usize{ 0, 4 }) |h, start| {
        const got = try sc.astype(try h.sp.imgOf(&sc, h.rows.start, h.rows.end), .int32);
        try evalAll(&.{got});
        try t.expectEqualSlices(i32, mask[start + h.rows.start .. start + h.rows.end], mlx.mlx_array_data_int32(got).?[0..h.rows.len()]);
    };
    // A layer without an image bias routes a picture as text.
    ly.gate_bias_vl = none;
    try t.expectEqual(ly.gate_bias.ctx, (try promptBias(&sc, &ly, cut)).ctx);
}

test "dsv41_tp solo verify: a pooled projection restores every pending prefix at both parities" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    const proj = try sc.astype(try sc.reshape(try sc.arange(0, 6 * 8), &.{ 6, 8 }), .float32);
    for ([_]usize{ 42, 43 }) |n0| for (2..7) |n| {
        var ls: LState = .{ .win = try Ring.init(10, 4, .float32, s) };
        defer ls.deinit();
        if (n0 % 2 == 1) {
            hold(&ls.pend_kv, try sc.astype(try sc.ints(&.{ 101, 101, 101, 101 }, &.{ 1, 4 }), .float32));
            hold(&ls.pend_gate, try sc.astype(try sc.ints(&.{ 102, 102, 102, 102 }, &.{ 1, 4 }), .float32));
        }
        var v: Verify = .{ .n0 = n0, .rows = n, .pend = try t.allocator.alloc(A, 4 * n) };
        @memset(v.pend, none);
        defer v.deinit(t.allocator);
        v.mark(1, 0, &ls);
        try v.markPooled(&sc, 1, try sc.slice(proj, 0, 0, n));
        for (0..n) |k| {
            const p = v.pend[(n + k) * 2 ..][0..2];
            if ((n0 + k) % 2 == 0) {
                try t.expect(p[0].ctx == null and p[1].ctx == null);
                continue;
            }
            try evalAll(p);
            for (p, 0..) |x, side| {
                try t.expectEqualSlices(c_int, &.{ 1, 4 }, mlx.getShape(x));
                for (mlx.mlx_array_data_float32(x).?[0..4], 0..) |val, j| {
                    const want: f32 = @floatFromInt(if (k == 0) 101 + side else (k - 1) * 8 + side * 4 + j);
                    try t.expectEqual(want, val);
                }
            }
        }
    };
}

test "dsv41_tp prefix: index keys that another request's failed step may have spoiled are not coded" {
    if (!shares_rows) return error.SkipZigTest;
    const t = std.testing;
    mlx.installErrorHandler();
    defer mlx.dropLatchedErrorUnless(false);
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var m: Dsv41Model = undefined;
    m.n_layers = 1;
    m.cfg = .{ .dsv41_kv_sources = 1, .dsv41_index_sources = 1 };
    m.idx_i8_code_kernel = .{ .ctx = null };
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    var keys = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(keys);
    try mlx.check(mlx.mlx_ones(&keys, &.{ 4, idx8.channels }, 2, .bfloat16, s));
    var writer: Rows = .{ .width = idx8.channels, .dtype = .bfloat16 };
    defer writer.deinit();
    try writer.append(keys, s);
    var layers = [_]LState{.{ .win = try Ring.init(4, 1, .bfloat16, s), .idx_k = try writer.hold(.live) }};
    defer layers[0].deinit();
    const st: State = .{ .gpa = t.allocator, .layers = &layers };
    try writer.append(keys, s);
    mlx.latchErrorForTest("[METAL] Command buffer execution failed: Insufficient Memory");
    try t.expectError(error.RowsGone, keyCodes(&sc, &m, &st, 0));
}

test "dsv41_tp solo verify: a full round pools in one launch with each row's words, and its caches stay in place" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const t = std.testing;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    const noise = struct {
        fn of(c: *Scope, shape: []const c_int, dt: mlx.mlx_dtype, seed: u64) !A {
            var key = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(key);
            try mlx.check(mlx.mlx_random_key(&key, seed));
            var o = mlx.mlx_array_new();
            return c.res(mlx.mlx_random_normal(&o, shape.ptr, shape.len, dt, 0, 1, key, c.s), &o);
        }
        /// Where a cache's rows live: an append that copied them leaves another address.
        fn place(r: *const Rows) usize {
            return @intFromPtr(mlx.mlx_array_data_uint8(r.array()).?);
        }
    };
    var m: Dsv41Model = undefined;
    m.s = s;
    m.act = .bfloat16;
    m.cfg = .{ .head_dim = 512, .dsv4_index_head_dim = 128, .rms_norm_eps = 1e-6 };
    m.dec.idx_score = try dkern.idx_score.build();
    defer m.dec.idx_score.deinit();
    const n = RING_SLACK;
    const periods = try sc.add(try sc.arange(0, 32), try sc.f(1));
    m.rope_yarn = .{ .fwd = try sc.astype(periods, .float32), .inv = none };
    for ([_]usize{ 1, 2 }) |ratio| for ([_]usize{ 6000, 6001 }) |p0| {
        var ly: Layer = undefined;
        ly.ratio = @intCast(ratio);
        ly.comp = .{ .wkv = .{ .w = none }, .norm = try noise.of(&sc, &.{512}, .bfloat16, 1) };
        ly.idx = .{ .wq_b = .{ .w = none }, .weights_proj = .{ .w = none }, .wk = .{ .w = try noise.of(&sc, &.{ 128, 512 }, .bfloat16, 2) }, .k_norm = try noise.of(&sc, &.{128}, .bfloat16, 3) };
        m.layers = @as(*[1]Layer, &ly);
        const proj = if (ratio == 2) try noise.of(&sc, &.{ n, 1024 }, .float32, 4) else try noise.of(&sc, &.{ n, 512 }, .bfloat16, 4);
        var got: [2][2]A = undefined;
        for (&got, [_]bool{ true, false }) |*g, whole| {
            // MLX writes in place only where the buffer is at most 16 KB larger than its array; a pooled one may be more.
            try mlx.check(mlx.mlx_clear_cache());
            var layers = [_]LState{.{ .win = try Ring.init(4, 1, .bfloat16, s) }};
            const ls = &layers[0];
            defer ls.deinit();
            var st: State = .{ .gpa = t.allocator, .layers = &layers };
            ls.comp = .{ .width = 512, .dtype = .bfloat16 };
            ls.idx_k = .{ .width = 128, .dtype = .bfloat16 };
            // The second append grows the caches by a quarter: room for the round.
            for ([_]usize{ p0 / ratio - 1, 1 }, 5..) |rows, seed| {
                try ls.comp.?.append(try noise.of(&sc, &.{ ci(rows), 512 }, .bfloat16, seed), s);
                try ls.idx_k.?.append(try noise.of(&sc, &.{ ci(rows), 128 }, .bfloat16, seed), s);
            }
            if (p0 % ratio == 1) {
                hold(&ls.pend_kv, try noise.of(&sc, &.{ 1, 512 }, .float32, 7));
                hold(&ls.pend_gate, try noise.of(&sc, &.{ 1, 512 }, .float32, 8));
            }
            try evalAll(&.{ ls.comp.?.array(), ls.idx_k.?.array() });
            try mlx.check(mlx.mlx_synchronize(s)); // a running command buffer holds what it wrote
            const before = [_]usize{ noise.place(&ls.comp.?), noise.place(&ls.idx_k.?) };
            var round = Scope.init(t.allocator, s);
            defer round.deinit();
            if (whole) {
                st.verify = .{ .n0 = p0, .rows = n, .pend = try t.allocator.alloc(A, 2 * n) };
                @memset(st.verify.?.pend, none);
                defer st.verify.?.deinit(t.allocator);
                try t.expect(try poolVerify(&round, &m, &st, 0, proj));
                try evalAll(&.{ ls.comp.?.array(), ls.idx_k.?.array() });
                try t.expectEqual(before, [_]usize{ noise.place(&ls.comp.?), noise.place(&ls.idx_k.?) });
            } else for (0..n) |k| try t.expect(try compressFused(&round, &m, &st, 0, try round.slice(proj, 0, k, k + 1), p0 + k));
            const end = (p0 + n) / ratio;
            try t.expectEqual([_]usize{ end, end }, [_]usize{ ls.comp.?.used, ls.idx_k.?.used });
            for (g, [_]*Rows{ &ls.comp.?, &ls.idx_k.? }) |*o, r| o.* = try sc.keep(try r.view(end, s));
            try evalAll(g);
        }
        for (got[0], got[1]) |a, b| {
            var eq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(eq);
            try mlx.check(mlx.mlx_array_equal(&eq, a, b, false, s));
            var same = false;
            try mlx.check(mlx.mlx_array_item_bool(&same, eq));
            try t.expect(same);
        }
    };
}

test "dsv41_tp solo verify: one window write preserves each query's causal prefix across wrap" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    const window = 4;
    const n = dkern.max_rows;
    var ls: LState = .{ .win = try Ring.init(window + n, 1, .int32, s) };
    defer ls.deinit();
    const old = try sc.reshape(try sc.arange(0, window), &.{ window, 1 });
    const new = try sc.reshape(try sc.arange(window, window + n), &.{ n, 1 });
    for (0..n) |offset| {
        const p0 = window + n - offset;
        try ls.win.write(old, p0 - window, s);
        _ = try writeWindow(&sc, &ls, new, p0);
        for (0..n + 1) |keep| {
            const prefix = try ls.win.read(&sc, p0 + keep - window, p0 + keep);
            try evalAll(&.{prefix});
            for (mlx.mlx_array_data_int32(prefix).?[0..window], 0..) |got, i| try t.expectEqual(ci(keep + i), got);
        }
    }
}

test "prompt exchange: release fixture short spans choose the expected exchanges on both ranks" {
    const t = std.testing;
    const kit = @import("mlx_serve");
    const config = @import("config.zig");
    const json = @import("../deepseek_v4/fixture.zig").v41_release_config;
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    var parsed: kit.abi.plugin.Parsed = .{};
    try t.expect(config.parse(&mem.packDir(), .of(json), .{}, false, &parsed).isOk());
    defer config.freeParsed(&parsed);
    var m: Dsv41Model = undefined;
    m.cfg = rankConfig(config.of(&parsed), 2);
    m.ced_split = cedSplit(&m.cfg);
    m.span = SPAN;
    m.act = load_act;
    const layers = m.ced_split.?;
    try t.expectEqual(3, layers);
    try t.expectEqual(.bfloat16, m.act);

    const Calls = @import("../pair_test.zig").SharedCalls;
    const sharing: forms.Form = .{ .share = true, .scatter = true, .ced = true };
    const cut: forms.Form = .{ .cut = true, .scatter = true };
    defer forms.force(null);
    for ([_]u32{ 0, 1 }) |rank| {
        m.tp = .{ .rank = rank, .size = 2 };
        for ([_]usize{ 2305, 2832, 3841, 4112 }, [_]usize{ 1280, 1536, 2048, 2048 }) |n, at| {
            const spans = (n + SPAN - 1) / SPAN;
            const plain: Calls = .{ .sums = layers * (spans + 1), .gathers = 1 };
            for ([_]?forms.Form{ null, .{}, sharing, cut }) |force| {
                if (force) |v| if (v.share and n >= 3840) continue;
                forms.force(force);
                // What a pass in pieces adds to these exchanges is counted where it runs (`pair_test.rowPieces`).
                const in_pieces: forms.Form = .{ .share = true, .scatter = true, .ced = true, .pieces = true };
                const plan = force orelse if (n < 3840) in_pieces else cut;
                try t.expectEqual(plan, forms.of(n));
                const rows = sequenceRows(&m, n, m.span);
                const split = promptHalfCut(&m, n, m.span);
                const active = plan.share or plan.cut;
                try t.expectEqual(active, rows != null);
                try t.expectEqual(if (active and plan.cut) @as(?usize, at) else null, split);
                if (!active) continue;

                // Count the release fixture's encoder exchanges without building its matrices.
                // Each piece replaces the per-span sums. Each pass also gathers QKV,
                // MoE input, routes and expert output in every layer, sources and picks
                // in layer 1, and the compressor rows at the end. Replay crosses once.
                var held: [4 * 17]A = @splat(none);
                var whole: [4]A = @splat(none);
                const sp = spansOf(&held, spans, m.span, n, 0);
                var gathers: usize = 1;
                const parts = if (split) |a| halfViews(&sp, a, rank, &whole) else [2]Half{ .{ .sp = sp, .rows = rows.? }, undefined };
                for (parts[0..if (split == null) @as(usize, 1) else 2]) |h| {
                    const run = if (h.sp.underGather()) 1 else promptSumRun(h.sp.L, m.span, h.sp.half != null);
                    const pieces = seq_split.Pieces.init(h.sp.L, m.span, h.rows.width, run);
                    try t.expect(h.sp.scatter());
                    gathers += layers * (4 + pieces.count()) + 3;
                }
                const actual: Calls = .{ .sums = 0, .gathers = gathers };
                try actual.expectActive(plain, n, plan.cut);
            }
        }
    }
}

test "prompt exchange: short span keeps the table's row owners at the last 1 to 16 rows" {
    const t = std.testing;
    var m: Dsv41Model = undefined;
    m.cfg = rankConfig(&.{ .hidden_size = 5120, .num_experts = 384, .num_experts_per_tok = 6, .moe_intermediate_size = 2304, .num_attention_heads = 64, .dsv4_o_groups = 8 }, 2);
    m.ced_split = 20;
    m.span = SPAN;
    m.act = .bfloat16;
    m.moe_rows = MOE_ROWS;
    m.n_layers = 0;
    for ([_]u32{ 0, 1 }) |rank| {
        m.tp = .{ .rank = rank, .size = 2 };
        for ([_]bool{ false, true }) |table| {
            forms.force(if (table) null else .{});
            defer forms.force(null);
            for (4..26) |spans| for (1..17) |tail| {
                const n = spans * SPAN + tail;
                const share = table and n >= 2305;
                const cut = share and n > 3840;
                try t.expectEqual(share, sequenceRows(&m, n, SPAN) != null);
                try t.expectEqual(cut, promptHalfCut(&m, n, SPAN) != null);
                if (!share) continue;
                const owners = sequenceRows(&m, n, SPAN).?;
                const runs = engramRuns(&m, n, SPAN, owners);
                if (cut) {
                    var held: [128]A = @splat(none);
                    var whole: [4]A = @splat(none);
                    const sp = spansOf(&held, spans + 1, SPAN, n, 0);
                    for (halfViews(&sp, promptHalfCut(&m, n, SPAN).?, rank, &whole), runs) |v, run| {
                        try t.expectEqual(run[0], v.sp.p0 + v.rows.start);
                        try t.expectEqual(run[1], v.sp.p0 + v.rows.end);
                        try t.expect(v.rows.len() >= 128 + RING_SLACK);
                    }
                } else {
                    try t.expectEqual(owners.start, runs[0][0]);
                    try t.expectEqual(owners.end, runs[0][1]);
                }
            };
        }
        try t.expect(lastRide(&m, 33000, 2815, 2819));
        // Behind the table the wide halves serve such a pass.
        try t.expect(sequenceRows(&m, 6657, SPAN) != null);
    }
}

test "prompt exchange: a pass of 1,793 to 3,839 shared rows falls in two pieces of whole spans on both ranks, no other pass does" {
    const t = std.testing;
    defer forms.force(null);
    for (1..6000) |n| {
        var held: [4 * 24]A = @splat(none);
        const sp = spansOf(&held, (n + SPAN - 1) / SPAN, SPAN, n, 0);
        try t.expectEqual(n >= 1793 and n < 3840, sp.rowCut() != null);
        const cut = sp.rowCut() orelse continue;
        try t.expect(cut.at % SPAN == 0 and 2 * cut.at <= cut.width);
        for (0..2) |rank| {
            const r = seq_split.Rows.init(n, SPAN, rank);
            try t.expectEqual(r.width, cut.width);
            const a, const b = .{ cut.rows(0, r.len()), cut.rows(1, r.len()) };
            try t.expectEqual([2]usize{ 0, cut.at }, [2]usize{ a.lo, a.end });
            try t.expectEqual([2]usize{ cut.at, r.len() }, [2]usize{ b.lo, b.end });
            for (0..2) |i| try t.expectEqual(cut.rows(i, r.len()).hi - cut.rows(i, r.len()).lo, cut.owner(i, rank).width);
        }
    }
    var held: [4 * 16]A = @splat(none);
    var sp = spansOf(&held, 12, SPAN, 3000, 0);
    try t.expectEqual(RowCut{ .at = 768, .width = 1536 }, sp.rowCut().?);
    sp.half = .a;
    try t.expectEqual(null, sp.rowCut());
    sp.half = null;
    sp.floor = 0;
    try t.expectEqual(null, sp.rowCut());
    sp.floor = null;
    forms.force(.{});
    try t.expectEqual(null, sp.rowCut());
}

test "prompt exchange: from 1,793 rows on every piece of a rank's rows adds its products in the order of all of them" {
    const Product = struct {
        n: usize,
        k: usize,

        /// The parts of K that MLX 0.33 adds on their own for `rows` rows of an FP8 weight on the M5 Ultra (`use_qmm_nax_splitk` and
        /// `qmm_nax_k_partitions` in its quantized.cpp, at most 256 threadgroups).
        fn parts(p: @This(), rows: usize) usize {
            const tiles = p.n / 64 * ((rows + 63) / 64);
            var of: usize = 1;
            while (of < 4 and tiles * of * 2 <= 256 and p.k % (of * 2 * 64) == 0 and p.k / (of * 2) >= 256) of *= 2;
            return of;
        }

        /// `rows` of a rank's `all` rows. From `DENSE_ROWS` of them on the weight is dense, and MLX's regular kernel takes K in order.
        fn alike(p: @This(), rows: usize, all: usize) bool {
            if (all < DENSE_ROWS) return p.parts(rows) == p.parts(all);
            return ggemm.mlxRegular(@intCast(rows), @intCast(p.n), @intCast(p.k)) and ggemm.mlxRegular(@intCast(all), @intCast(p.n), @intCast(p.k));
        }
    };
    // Q and KV over the padded rows, a Mac's query heads and its gate and up of the shared expert over the real ones.
    const Pack = struct { latent: Product, heads: Product, gate_up: Product, from: usize };
    const shipped: Pack = .{ .latent = .{ .n = 1280 + 512, .k = 5120 }, .heads = .{ .n = 32 * 512, .k = 1280 }, .gate_up = .{ .n = 2304, .k = 5120 }, .from = 1729 };
    // The pack of the chip's test, whose narrower expert asks for more rows.
    const tested: Pack = .{ .latent = .{ .n = 1280 + 512, .k = 1024 }, .heads = .{ .n = 16 * 512, .k = 1280 }, .gate_up = .{ .n = 2048, .k = 1024 }, .from = 1793 };
    const t = std.testing;
    for ([_]Pack{ shipped, tested }) |pack| {
        var last: usize = 0;
        for (1116..3840) |n| {
            const cut: RowCut = .of(n);
            const held = [2]usize{ cut.width, n - cut.width };
            var same = true;
            for (0..2) |i| {
                const p = cut.rows(i, cut.width);
                same = same and pack.latent.alike(p.hi - p.lo, cut.width);
                for (held) |own| {
                    const rows = @min(p.hi, own) -| p.lo;
                    same = same and rows > 0 and pack.heads.alike(rows, own) and pack.gate_up.alike(rows, own);
                }
            }
            if (!same) last = n;
            if (forms.of(n).pieces) try t.expect(same);
        }
        try t.expectEqual(pack.from, last + 1);
    }
}

test "prompt exchange: short span keeps every attention row and pads only the missing rows" {
    const t = std.testing;
    const stream = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(stream);
    var m: Dsv41Model = undefined;
    m.s = stream;
    m.act = .bfloat16;
    // Uncut passes and the second halves at 3841 and 4112, with both parities of the span count.
    for ([_]usize{ 2305, 2832, 3331, 1793, 2064 }) |n| {
        var sc = Scope.init(t.allocator, stream);
        defer sc.deinit();
        const width = seq_split.Rows.init(n, SPAN, 0).width;
        const pieces = seq_split.Pieces.init(n, SPAN, width, 2);
        const ys = try t.allocator.alloc(A, pieces.spans);
        defer t.allocator.free(ys);
        var data: [14 * SPAN]f32 = undefined;
        for (data[0..n], 0..) |*x, j| x.* = @floatFromInt(1 + j % 199);
        const all = try sc.astype(try sc.keep(mlx.mlx_array_new_data(&data, &.{ ci(n), 1 }, 2, .float32)), m.act);
        for (ys, 0..) |*y, j| y.* = try sc.slice(all, 0, j * SPAN, @min(n, (j + 1) * SPAN));
        try t.expect(!pieces.full(pieces.pieceOf(pieces.spans - 1), n));
        for (0..pieces.count()) |piece| {
            const start, const end = pieces.rows(piece);
            const input = try sc.keep(try seqSumInput(&m, t.allocator, pieces, piece, ys));
            const got = try sc.astype(input, .float32);
            try evalAll(&.{got});
            try t.expectEqual(2 * (end - start), dim(got, 0));
            for (0..2) |rank| for (start..end) |j| {
                const pos = rank * width + j;
                const actual = mlx.mlx_array_data_float32(got).?[rank * (end - start) + j - start];
                try t.expectEqual(if (pos < n) data[pos] else @as(f32, 0), actual);
            };
        }
    }
}

test "prompt exchange: router crossover, cuts, ragged spans and both Engram grids" {
    const t = std.testing;
    defer forms.force(null);
    var m: Dsv41Model = undefined;
    m.cfg = rankConfig(&.{ .hidden_size = 5120, .num_experts = 384, .num_experts_per_tok = 6, .moe_intermediate_size = 2304, .num_attention_heads = 64, .dsv4_o_groups = 8 }, 2);
    m.ced_split = 20;
    for ([_]u32{ 0, 1 }) |rank| {
        m.tp = .{ .rank = rank, .size = 2 };
        forms.force(.{});
        for ([_]usize{ 1024, 2048, 3072, 4096, 5120, 6144, 6400, 6656, 8192 }) |n| {
            try t.expectEqual(n >= 4096, sequenceRows(&m, n, SPAN) != null);
            try t.expectEqual(n >= 6656, promptHalfCut(&m, n, SPAN) != null);
        }
        try t.expectEqual(null, promptHalfCut(&m, 6416, SPAN));
        try t.expectEqual(3328, promptHalfCut(&m, 6417, SPAN).?);
        forms.force(.{ .share = true });
        for ([_]usize{ 273, 512, 1000, 1024, 1280, 1706, 1707, 1816, 2048, 2065, 3071, 3072 }) |n| try t.expect(sequenceRows(&m, n, SPAN) != null);
        for ([_]usize{ 256, 272, 1025, 1808, 2049, 3088 }) |n| try t.expect(sequenceRows(&m, n, SPAN) == null);
        forms.force(.{ .cut = true });
        try t.expectEqual(null, shortCut(&m, 6417, SPAN));
        for ([_]usize{ 1024, 2047, 2049, 2064, 3073, 6416 - 15 }) |n| try t.expectEqual(null, shortCut(&m, n, SPAN));
        for ([_]usize{ 2048, 4096, 6144 }) |n| {
            try t.expectEqual(n / 2, promptHalfCut(&m, n, SPAN).?);
            for ([_]usize{ n, n + 93, n + 256, 8192 }) |rows| {
                const r = sequenceRows(&m, rows, SPAN).?;
                const runs = engramRuns(&m, rows, SPAN, r);
                const cut = promptHalfCut(&m, rows, SPAN).?;
                var held: [128]A = @splat(none);
                var whole: [4]A = @splat(none);
                const sp = spansOf(&held, (rows + SPAN - 1) / SPAN, SPAN, rows, 0);
                for (halfViews(&sp, cut, rank, &whole), runs) |v, run| {
                    try t.expectEqual(rows, v.sp.chunk_rows.?);
                    try t.expectEqual(run[0], v.sp.p0 + v.rows.start);
                    try t.expectEqual(run[1], v.sp.p0 + v.rows.end);
                }
            }
        }
    }
}

test "prompt exchange: a cut pass's halves take the pass's form, not the one a pass of their rows has" {
    const t = std.testing;
    for ([_]usize{ 4096, 6144 }) |rows| {
        var held: [128]A = @splat(none);
        var whole: [4]A = @splat(none);
        const sp = spansOf(&held, rows / SPAN, SPAN, rows, 0);
        for (halfViews(&sp, rows / 2, 0, &whole)) |v| {
            try t.expect(forms.of(v.sp.L).share);
            try t.expect(!v.sp.ownRows() and v.sp.scatter());
        }
    }
}

test "prompt exchange: a cut pass's halves write into the pass's own slots, each span once" {
    const t = std.testing;
    for ([_]usize{ 2048, 2497, 4189, 6144 }) |rows| for ([_]u32{ 0, 1 }) |rank| {
        var held: [128]A = @splat(none);
        var whole: [4]A = @splat(none);
        const sp = spansOf(&held, (rows + SPAN - 1) / SPAN, SPAN, rows, 0);
        const cut = rows / (2 * SPAN) * SPAN;
        const a, const b = halfViews(&sp, cut, rank, &whole);
        inline for (.{ "xs", "pres", "topks", "cands" }) |name| {
            const all = @field(sp, name);
            try t.expectEqual(all.ptr, @field(a.sp, name).ptr);
            try t.expectEqual(all.ptr + cut / SPAN, @field(b.sp, name).ptr);
            try t.expectEqual(all.len, @field(a.sp, name).len + @field(b.sp, name).len);
        }
    };
}

test "dsv41_tp long prompt: short final spans keep both Engram grids and replay on the owning rows" {
    const t = std.testing;
    var m: Dsv41Model = undefined;
    m.cfg = rankConfig(&.{ .hidden_size = 5120, .num_experts = 384, .num_experts_per_tok = 6, .moe_intermediate_size = 2304, .num_attention_heads = 64, .dsv4_o_groups = 8 }, 2);
    m.ced_split = 20;
    m.span = SPAN;
    m.act = .bfloat16;
    m.moe_rows = MOE_ROWS;
    m.n_layers = 0;
    var held: [4 * (prompt_chunk / SPAN)]A = @splat(none);
    var whole: [4]A = @splat(none);
    for ([_]u32{ 0, 1 }) |rank| {
        m.tp = .{ .rank = rank, .size = 2 };
        try t.expect(!lastRide(&m, 33000, 32000, 32004));
        try t.expect(lastRide(&m, 33000, 16000, 16004));
        try t.expect(lastRide(&m, 33000, 6657, 6661));
        for (WIDE_HALVES / SPAN..prompt_chunk / SPAN) |spans| for (1..region_rows + 1) |tail| {
            const n = spans * SPAN + tail;
            const owners = sequenceRows(&m, n, SPAN);
            const cut = promptHalfCut(&m, n, SPAN);
            try t.expect(owners != null and cut != null);
            try t.expectEqual(0, cut.? % SPAN);
            try t.expect(retainedExpertTail(&m, n) <= n - cut.?);
            const spec = engramSpec(&m, 33000, n, &.{}, SPAN, rank, owners);
            var sp = spansOf(&held, spans + 1, SPAN, n, spec.at);
            sp.grid = .{ .at = spec.at, .first = 0 };
            const halves = halfViews(&sp, cut.?, rank, &whole);
            var count: usize = 0;
            for (halves, spec.runs.?) |h, run| {
                try t.expectEqual(run[0] + spec.at, h.sp.p0 + h.rows.start);
                try t.expectEqual(run[1] + spec.at, h.sp.p0 + h.rows.end);
                try t.expectEqual(h.rows.start / SPAN, h.sp.grid.?.first);
                try t.expectEqual((count + SPAN - 1) / SPAN, h.sp.grid.?.slot);
                count += h.rows.len();
            }
            try t.expectEqual(spec.len, count);
            const b = halves[1];
            if (rank == 1) try t.expect(b.rows.len() >= 128 + RING_SLACK);
            const pieces = seq_split.Pieces.init(b.sp.L, SPAN, b.rows.width, promptSumRun(b.sp.L, SPAN, true));
            try t.expect(!pieces.full(pieces.pieceOf(pieces.spans - 1), b.sp.L));
        };
    }
    for ([_]usize{ 6416, 6656, 6673, 16000, 32768, 32769 }) |n| try t.expect(!longSpan(&m, n, SPAN));
    try t.expect(!longSpan(&m, 6657, 128));
    m.tp = .{ .rank = 0, .size = 1 };
    try t.expectEqual(null, sequenceRows(&m, 6657, SPAN));
    m.tp.size = 2;
    m.act = .float16;
    try t.expectEqual(null, sequenceRows(&m, 6657, SPAN));
    m.act = .bfloat16;
    m.ced_split = null;
    try t.expectEqual(null, sequenceRows(&m, 6657, SPAN));
}

test "prompt exchange: CPU pair compares every word and catches five bad exchanges" {
    const pair = @import("../pair_test.zig");
    const t = std.testing;
    defer forms.force(null);
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const Case = struct {
        s: S,
        n: usize,
        form: forms.Form,

        pub fn run(c: @This(), rank: u32, check: bool) !void {
            forms.force(c.form);
            var m: Dsv41Model = undefined;
            m.s = c.s;
            m.act = .bfloat16;
            m.cfg = .{ .hidden_size = 5120, .num_experts = 384 };
            m.tp = .{ .rank = rank, .size = 2 };
            m.ced_split = 20;
            var sc = Scope.init(t.allocator, c.s);
            defer sc.deinit();
            const n = c.n;
            const data = try t.allocator.alloc(f32, n * 8);
            defer t.allocator.free(data);
            for (data, 0..) |*x, i| x.* = @floatFromInt((i * (11 + @as(usize, rank) * 12) + 37 * rank) % 97);
            const part = try sc.astype(try sc.keep(mlx.mlx_array_new_data(data.ptr, &.{ ci(n), 8 }, 2, .float32)), .bfloat16);
            const ref = try tpSum(&sc, &m, part);
            const seq = sequenceRows(&m, n, SPAN);
            var actual: A = undefined;
            var broken: A = undefined;
            var want = ref;
            if (c.form.cut) {
                const cut = promptHalfCut(&m, n, SPAN).?;
                var held: [128]A = @splat(none);
                var whole: [4]A = @splat(none);
                const sp = spansOf(&held, (n + SPAN - 1) / SPAN, SPAN, n, 0);
                var all: [2]A = undefined;
                for (halfViews(&sp, cut, rank, &whole), &all) |v, *out| {
                    const x = try sc.slice(part, 0, v.sp.p0, v.sp.p0 + v.sp.L);
                    const y = try v.expertSum(&sc, &m, x);
                    out.* = try seqGatherOne(&sc, v.rows, v.sp.L, y);
                }
                actual = try joinRows(&sc, &all);
                broken = try joinRows(&sc, &.{ all[1], all[0] });
            } else if (c.form.ced) {
                const r = seq.?;
                const local = try sumStrip(&sc, &m, try padRows(&sc, part, 2 * r.width));
                var whole = [2]A{ local, try sc.astype(local, .float32) };
                var replay: ReplayIn = .{ .rows = 128 };
                defer replay.deinit();
                var h: Half = .{ .rows = r, .sp = spansOf(&.{}, 0, SPAN, n, 0) };
                h.sp.whole = &whole;
                h.sp.replay = &replay;
                try t.expect(replayFits(&h.sp, &h));
                var projection: [1]A = undefined;
                try halfGather(&sc, &h.sp, r, &.{try sc.slice(local, 0, 0, r.len())}, &projection);
                try replayRows(&sc, &m, &h, &replay);
                want = try sc.slice(ref, 0, n - replay.rows, n);
                if (check) {
                    try t.expect(try pair.same(ref, projection[0]));
                    try t.expect(try pair.same(want, replay.x));
                    try t.expect(try pair.same(try sc.astype(want, .float32), replay.pre));
                }
                // A plausible off-by-one in the packed replay.
                h.rows.end -= 1;
                try replayRows(&sc, &m, &h, &replay);
                if (check) try t.expect(!try pair.same(want, replay.x));
                return;
            } else if (c.form.scatter) {
                const r = seq.?;
                const full = try padRows(&sc, part, 2 * r.width);
                want = try sumStrip(&sc, &m, full);
                actual = try seqSumCross(&sc, &m, true, full);
                // Send the local rows in place of the other owner's.
                const mine = try sc.slice(full, 0, r.start, r.start + r.width);
                broken = try seqSumCross(&sc, &m, true, try joinRows(&sc, &.{ mine, mine }));
            } else {
                const r = seq.?;
                const local = try seqScatter(&sc, &m, r, part, false);
                actual = try seqGatherOne(&sc, r, n, local);
                const other = seq_split.Rows.init(n, SPAN, 1 - rank);
                const wrong = try sc.slice(ref, 0, other.start, other.end);
                broken = try seqGatherOne(&sc, r, n, wrong);
            }
            if (check) {
                try t.expect(try pair.same(want, actual));
                try t.expect(!try pair.same(want, broken));
            }
        }
    };
    for ([_]Case{
        .{ .s = s, .n = 2305, .form = .{ .share = true, .scatter = true, .ced = true } },
        .{ .s = s, .n = 2832, .form = .{ .share = true, .scatter = true } },
        .{ .s = s, .n = 3331, .form = .{ .share = true, .scatter = true } },
        .{ .s = s, .n = 3841, .form = .{ .cut = true, .scatter = true } },
        .{ .s = s, .n = 4112, .form = .{ .cut = true, .scatter = true } },
        .{ .s = s, .n = 6416, .form = .{ .cut = true, .scatter = true } },
        .{ .s = s, .n = 2048, .form = .{ .cut = true } },
        .{ .s = s, .n = 4189, .form = .{ .cut = true } },
        .{ .s = s, .n = 6144, .form = .{ .cut = true } },
        .{ .s = s, .n = 4189, .form = .{ .cut = true, .scatter = true } },
        .{ .s = s, .n = 296, .form = .{ .share = true, .scatter = true } },
        .{ .s = s, .n = 1306, .form = .{ .share = true, .scatter = true } },
        .{ .s = s, .n = 2996, .form = .{ .share = true } },
        .{ .s = s, .n = 1596, .form = .{ .share = true, .ced = true } },
        .{ .s = s, .n = 4096, .form = .{ .scatter = true } },
        .{ .s = s, .n = 4189, .form = .{ .ced = true } },
    }) |c| try pair.cpuExchange(s, c);
}

test "prompt exchange: an owner's rows take their own router without the other's, and a span finds its heads in either Mac's rows" {
    const pair = @import("../pair_test.zig");
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    var m: Dsv41Model = undefined;
    m.s = s;
    var ly: Layer = undefined;
    ly.gate_w = try sc.reshape(try sc.astype(try sc.arange(0, 5120 * 8), .bfloat16), &.{ 8, 5120 });
    const rows = 1100;
    const all = try sc.reshape(try sc.arange(0, rows * 8), &.{ rows, 8 });
    var by_rank: [2]Proj = undefined;
    for (&by_rank, 0..) |*pj, rank| {
        const r = seq_split.Rows.init(rows, SPAN, rank);
        const mine = try sc.slice(all, 0, r.start, r.end);
        pj.* = .{ .q = mine, .qt = try sc.add(mine, mine), .kv = none, .qr = none };
        // The second Mac's rows are padded to the first's.
        const local = try sc.astype(try sc.broadcast(try sc.reshape(try sc.arange(0, r.width), &.{ ci(r.width), 1 }), &.{ ci(r.width), 5120 }), .bfloat16);
        try t.expect(try seqLogits(&sc, &m, &ly, rows, r, local, null, false) == null);
        const got = (try seqLogits(&sc, &m, &ly, rows, r, local, null, true)).?;
        try t.expect(try pair.same(try sc.slice(try gateLogits(&sc, &m, &ly, local), 0, 0, r.len()), got));
    }
    const cut = seq_split.Rows.init(rows, SPAN, 0).width;
    const split: SeqAttnIn = .{ .pj = .{ .q = none, .kv = none, .qr = none }, .by_rank = by_rank, .cut = cut };
    const whole: SeqAttnIn = .{ .pj = .{ .q = all, .qt = try sc.add(all, all), .kv = none, .qr = none } };
    for (0..5) |k| {
        const lo = k * SPAN;
        const hi = @min(rows, lo + SPAN);
        const want = try whole.heads(&sc, lo, hi);
        const got = try split.heads(&sc, lo, hi);
        for (want, got) |a, b| try t.expect(try pair.same(a, b));
        const next = try split.heads(&sc, if (k == 0) SPAN else lo - SPAN, if (k == 0) 2 * SPAN else lo);
        try t.expect(!try pair.same(want[0], next[0]));
    }
}

test "prompt exchange: NAX router words at 512, 1024 and 1536 owner rows" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const t = std.testing;
    var sc = Scope.init(t.allocator, mlx.gpuStream());
    defer sc.deinit();
    const data = try t.allocator.alloc(f32, 3072 * 5120);
    defer t.allocator.free(data);
    var prng: std.Random.DefaultPrng = .init(41);
    for (data) |*x| x.* = prng.random().float(f32) - 0.5;
    const xs = try sc.astype(try sc.keep(mlx.mlx_array_new_data(data.ptr, &.{ 3072, 5120 }, 2, .float32)), .bfloat16);
    const w = try sc.astype(try sc.keep(mlx.mlx_array_new_data(data[257..].ptr, &.{ 384, 5120 }, 2, .float32)), .float16);
    try t.expectEqual(null, try ggemm.routerForRows(sc.s, try sc.slice(xs, 0, 0, 512), w, 1024));
    for ([_]usize{ 2048, 3072 }) |n| {
        const full = try sc.keep((try ggemm.router(sc.s, try sc.slice(xs, 0, 0, n), w)).?);
        for ([_]usize{ n / 4, n / 2 }) |width| {
            const start = n - width;
            const ref = try sc.slice(full, 0, start, n);
            const owner = try sc.slice(xs, 0, start, n);
            const out = try sc.keep((try ggemm.routerForRows(sc.s, owner, w, @intCast(n))).?);
            try t.expect(try @import("../pair_test.zig").same(ref, out));
        }
    }
}

test "dsv41_tp last rows: they ride only where the chunks stay the same and none changes its class, and are read ahead with the last one" {
    const t = std.testing;
    var m: Dsv41Model = undefined;
    m.cfg = .{ .num_experts = 384, .hidden_size = 5120, .moe_intermediate_size = 768, .num_experts_per_tok = 8, .sliding_window = 128 };
    m.n_layers = 3;
    m.cfg.dsv4_compress_ratios[0..3].* = .{ 0, 1, 2 };
    m.span = SPAN;
    m.moe_rows = MOE_ROWS;
    m.ced_split = 1;
    m.ced_min_skip = CED_MIN_SKIP;
    m.tp = .{ .rank = 0, .size = 2 };
    for ([_]struct { usize, usize, usize, bool }{
        .{ 0, 2000, 4, true },              .{ 58000, 2000, 1, true },
        .{ 58000, 3907, RING_SLACK, true }, .{ 58000, 3907, RING_SLACK + 1, false },
        // A step's few rows keep their launches.
        .{ 58000, 12, 4, true },            .{ 58000, 13, 4, false },
        .{ 58000, 17, 4, true },            .{ 58000, 0, 4, false },
        // A cold Engram lead must not split a pass for the extra rows.
        .{ 58000, 4092, 4, false },         .{ 58000, 4113, 4, true },
        // Four rows more end a chunk that both ranks share on a span of one row.
        .{ 58000, 4349, 4, false },         .{ 58000, 4353, 4, true },
        .{ 0, 40000, 4, true },             .{ 700, 32768 + 508, 4, false },
        .{ 700, 32768 + 507, 4, true },
    }) |c| {
        errdefer std.debug.print("last rows: {any}\n", .{c});
        try t.expectEqual(c[3], lastRide(&m, c[0], c[1], c[1] + c[2]));
    }
    m.cfg.dsv4_compress_ratios[2] = 4;
    try t.expect(!lastRide(&m, 0, 2000, 2004));
    // Behind each chunk the read-ahead asks for the next one's rows, the riding ones with the last chunk's.
    var ids: [70005]u32 = @splat(3);
    var st: State = .{ .gpa = t.allocator, .layers = &.{} };
    st.armed = .{ .prompt = &ids, .rows = ids.len };
    try t.expectEqual(32768, nextRows(&m, &st, 32768));
    try t.expectEqual(ids.len - 65536, nextRows(&m, &st, 65536));
    try t.expectEqual(0, nextRows(&m, &st, ids.len));
}

test "dsv41_tp last rows: the decoder replays its window and the rows behind the cut" {
    const t = std.testing;
    var m: Dsv41Model = undefined;
    m.cfg = .{ .sliding_window = 128 };
    m.ced_split = 20;
    m.ced_min_skip = CED_MIN_SKIP;
    var st: State = .{ .gpa = t.allocator, .layers = &.{}, .n = 1000 };
    // What the body alone replays decides, not the longer chunk.
    for ([_]usize{ 383, 384, 2000 }) |body| for ([_]usize{ 1, 4, 16 }) |behind| for ([_]bool{ false, true }) |stale| {
        st.decoder_stale = stale;
        st.cut = null;
        const alone = cedTail(&m, &st, body, .last);
        st.cut = .{ .at = 1000 + body, .pools = &.{} };
        try t.expectEqual(if (alone) |w| w + behind else null, cedTail(&m, &st, body + behind, .last));
        // A lead in front of the cut replays nothing of its own.
        try t.expectEqual(null, cedTail(&m, &st, body, .encode));
    };
}

test "dsv41_tp pairs: four last rows use the last of wide B's padding before the writers" {
    const t = std.testing;
    var m: Dsv41Model = undefined;
    m.cfg = .{ .num_experts = 384, .num_experts_per_tok = 6, .hidden_size = 5120, .moe_intermediate_size = 1152, .sliding_window = 128 };
    m.n_layers = 3;
    m.cfg.dsv4_compress_ratios[0..3].* = .{ 0, 1, 2 };
    m.ced_split = 1;
    m.ced_min_skip = CED_MIN_SKIP;
    m.span = SPAN;
    m.moe_rows = MOE_ROWS;
    m.act = .bfloat16;
    const pos = 33196;
    const body = 8080;
    for ([_]u32{ 0, 1 }) |rank| {
        m.tp = .{ .rank = rank, .size = 2 };
        try t.expect(lastRide(&m, pos, body, body + 4));
        // Compare the shared suffix with the same four rows in a separate pass.
        for ([_]bool{ false, true }) |rides| {
            const n = if (rides) body + 4 else @as(usize, body);
            var st: State = .{ .gpa = t.allocator, .layers = &.{}, .n = pos };
            if (rides) st.cut = .{ .at = pos + body, .pools = &.{} };
            var replay: ReplayIn = .{ .rows = cedTail(&m, &st, n, .last).? };
            try t.expectEqual(pos + body - 128, pos + n - replay.rows);
            var held: [4 * 32]A = @splat(none);
            var whole: [4]A = @splat(none);
            var sp = spansOf(&held, 32, SPAN, n, pos);
            sp.replay = &replay;
            const b = halfViews(&sp, promptHalfCut(&m, n, SPAN).?, rank, &whole)[1];
            try t.expect(replayFits(&sp, &b));
            const width = halfExpertWidth(&m, b.sp.L, SPAN);
            try t.expectEqual(if (rides) @as(usize, 108) else 112, width - b.sp.L);
            try t.expectEqual(4096, width);
            try t.expectEqual(!rides, width >= b.sp.L + 112);
        }
    }
}

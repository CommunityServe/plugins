//! MARKOV_Q8 (lossy, drafts only: the trunk's picks stand): the `markov` site. The bundled drafter's Markov fold held
//! as int8 a vocab row with a scale each, and the RNN's block-row and newest-mix share made once a block (`kappa`),
//! then one RNN step, one int8 fold and one pick a step. The copies are made at the first block of a fold and kept
//! (billed: geometry slots 9 and 10). Ported from mlx-serve's inkling2 `draft.zig` (`quantizeFoldRows`, the MARKOV_Q8
//! block of `Drafter.markov`) and `kernels.zig` (`markovStepQ8`, `markovStepRnn`, `markovFoldQ8Row`, `markovPick`, the
//! kernel declarations) at d163e053f; the kernels are TurboNAX's.

const std = @import("std");
const kit = @import("mlx_serve");
const nax = @import("turbonax").inkling2;
const launch = @import("launch.zig");

const mlx = kit.mlx;
const ops = kit.mlx_ops;
const abi = @import("../vendor/accel_abi.zig");
const Graph = ops.Graph;
const Array = ops.Array;
const Dtype = ops.Dtype;
const gpa = std.heap.c_allocator;

pub var step_rnn_kernel: launch.Kernel = .{ .name = "msv_inkling2_markov_step_rnn", .ins = &.{ "W", "KAPPA", "ST", "PREV", "TOK", "AT" }, .outs = &.{"P"}, .source = nax.markov_step_rnn };
pub var fold_q8_row_kernel: launch.Kernel = .{ .name = "msv_inkling2_markov_fold_q8_row", .ins = &.{ "P", "FQ", "FSC", "BASE", "AT", "CAP" }, .outs = &.{ "PM", "PI", "PS" }, .source = nax.markov_fold_q8_row, .header = nax.markov_header };
pub var pick_kernel: launch.Kernel = .{ .name = "msv_inkling2_markov_pick", .ins = &.{ "PM", "PI", "PS", "P", "ST", "CAP" }, .outs = &.{ "TOKN", "CONF", "NST" }, .source = nax.markov_pick, .header = nax.markov_header };

/// The copies of one fold (`of`: the fold's handle they were made from).
pub const Cache = struct {
    of: ?*anyopaque = null,
    rnn_step: Array = .{ .ctx = null },
    rnn_ctx: Array = .{ .ctx = null },
    fold_q8: Array = .{ .ctx = null },
    fold_sc: Array = .{ .ctx = null },

    pub fn deinit(c: *Cache) void {
        for ([_]Array{ c.rnn_step, c.rnn_ctx, c.fold_q8, c.fold_sc }) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        c.* = .{};
    }
};

/// `fold_src` `[R, V]` as int8 `[V, R]`, a vocab row at a time, and its scales `[V]` f32.
pub fn quantizeFoldRows(g: *Graph, fold_src: Array) ![2]Array {
    const ft = try g.astype(try g.transpose(fold_src, &.{ 1, 0 }), .float32);
    const mx = try g.max(try g.abs(ft), 1, true);
    const zero = try g.scalar(0.0, .float32);
    const pos = try g.greater(mx, zero);
    const sc = try g.where(pos, try g.mulScalar(mx, 1.0 / 127.0), try g.scalar(1.0, .float32));
    const inv = try g.where(pos, try g.div(try g.scalar(127.0, .float32), mx), zero);
    const clamped = try g.minimum(try g.maximum(try g.mul(ft, inv), try g.scalar(-127.0, .float32)), try g.scalar(127.0, .float32));
    const fq = try g.contiguous(try g.astype(try g.call(mlx.mlx_round, .{ clamped, @as(c_int, 0) }), .int8));
    const fsc = try g.contiguous(try g.reshape(sc, &.{ops.shape(ft)[0]}));
    return .{ fq, fsc };
}

/// Whether the int8 steps serve a drafter of `rank` whose RNN is `rnn` `[3R, 2R + 2H]`: half dtypes, R a multiple of 4.
pub fn runs(rnn: Array, rank: c_int) bool {
    const dt = ops.dtype(rnn);
    if (dt != .bfloat16 and dt != .float16) return false;
    return @rem(rank, 4) == 0 and @rem(3 * rank, 8) == 0;
}

/// `c` holding `a`'s copies (made now when it holds another fold's or none).
fn ensure(c: *Cache, a: *const abi.Markov, s: mlx.mlx_stream) !void {
    if (c.of != null and c.of == a.fold.ctx) return;
    c.deinit();
    var g = Graph.init(gpa, s);
    defer g.deinit();
    const rnn = launch.arr(a.rnn);
    const h2 = ops.shape(rnn)[1] - 2 * a.rank;
    const step = try g.contiguous(try g.sliceAxis(rnn, 1, 0, 2 * a.rank));
    const ctx = try g.contiguous(try g.sliceAxis(rnn, 1, 2 * a.rank, 2 * a.rank + h2));
    const qf = try quantizeFoldRows(&g, launch.arr(a.fold));
    try ops.evalMany(&.{ step, ctx, qf[0], qf[1] });
    c.* = .{ .of = a.fold.ctx, .rnn_step = g.escape(step), .rnn_ctx = g.escape(ctx), .fold_q8 = g.escape(qf[0]), .fold_sc = g.escape(qf[1]) };
}

fn stepRnn(g: *Graph, rnn_step: Array, kappa: Array, state: Array, prev_rows: Array, token: Array, step: Array) !Array {
    const rank = @divExact(ops.shape(rnn_step)[0], 3);
    const o = try launch.launch(g, &step_rnn_kernel, &.{ rnn_step, kappa, state, prev_rows, token, step }, 1, .{.{ .shape = &.{3 * rank}, .dtype = .float32 }}, 32 * 3 * rank, 256, &.{
        .{ "T", .{ .dtype = ops.dtype(rnn_step) } }, .{ "R", .{ .int = rank } },
    });
    return o[0];
}

fn foldQ8Row(g: *Graph, p: Array, fold_q: Array, fold_sc: Array, base_b: Array, step: Array, vocab: c_int, cap: Array, dt: Dtype) ![3]Array {
    const groups = @divTrunc(vocab + 63, 64);
    return launch.launch(g, &fold_q8_row_kernel, &.{ p, fold_q, fold_sc, base_b, step, cap }, 3, .{
        .{ .shape = &.{groups}, .dtype = .float32 }, .{ .shape = &.{groups}, .dtype = .uint32 }, .{ .shape = &.{groups}, .dtype = .float32 },
    }, groups * 256, 256, &.{
        .{ "T", .{ .dtype = dt } }, .{ "R", .{ .int = ops.shape(fold_q)[1] } }, .{ "VOCAB", .{ .int = vocab } },
    });
}

fn pick(g: *Graph, part: [3]Array, p: Array, state: Array, cap: Array) ![3]Array {
    const rank = @divExact(ops.shape(p)[0], 3);
    return launch.launch(g, &pick_kernel, &.{ part[0], part[1], part[2], p, state, cap }, 3, .{
        .{ .shape = &.{1}, .dtype = .int32 }, .{ .shape = &.{1}, .dtype = .float32 }, .{ .shape = &.{ 1, 1, rank }, .dtype = ops.dtype(state) },
    }, 256, 256, &.{ .{ "T", .{ .dtype = ops.dtype(state) } }, .{ "R", .{ .int = rank } } });
}

/// The site: `a`'s block of `a.steps` drafts into `a.tokens` and `a.confidence` (owned by `g`), or false (declined).
pub fn block(g: *Graph, c: *Cache, a: *abi.Markov) !bool {
    const steps: usize = @intCast(a.steps);
    if (a.steps <= 0 or steps > kit.abi.plugin.max_round_tokens or !runs(launch.arr(a.rnn), a.rank)) return false;
    try ensure(c, a, g.s);
    const rows = try g.contiguous(launch.arr(a.rows));
    const hidden = ops.shape(rows)[2];
    const ctx_in = try g.concat(&.{ rows, try g.broadcast(launch.arr(a.newest), &.{ 1, a.steps, hidden }) }, 2);
    const k3 = try g.add(try g.matmul(ctx_in, try g.transpose(c.rnn_ctx, &.{ 1, 0 })), launch.arr(a.rnn_bias));
    const kappa = try g.contiguous(try g.reshape(try g.astype(k3, .float32), &.{ a.steps, 3 * a.rank }));
    const base_b = try g.contiguous(try g.add(launch.arr(a.base), try g.astype(launch.arr(a.fold_bias), .float32)));
    const cap = try g.fromSlice(f32, &.{a.softcap}, &.{1});
    var state = launch.arr(a.state);
    var prev = launch.arr(a.prev);
    var drafted: [kit.abi.plugin.max_round_tokens]Array = undefined;
    var sure: [kit.abi.plugin.max_round_tokens]Array = undefined;
    for (0..steps) |i| {
        const at = try g.fromSlice(i32, &.{@as(i32, @intCast(i))}, &.{1});
        const p = try stepRnn(g, c.rnn_step, kappa, state, launch.arr(a.prev_rows), prev, at);
        const o = try pick(g, try foldQ8Row(g, p, c.fold_q8, c.fold_sc, base_b, at, a.vocab, cap, ops.dtype(c.rnn_step)), p, state, cap);
        state = o[2];
        prev = o[0];
        drafted[i] = o[0];
        sure[i] = o[1];
    }
    a.tokens = launch.abiArr(try g.concat(drafted[0..steps], 0));
    a.confidence = launch.abiArr(try g.concat(sure[0..steps], 0));
    return true;
}

//! DFly2.1, the release's own drafter: a few dense layers that keep no rows of a prompt, but read those that some of the target's indexed
//! layers have cached. A block is the target's next token and mask tokens behind it, read in one pass; draft k comes from block row k. Its
//! logits are corrected by the token drafted before it, so the drafts are picked one after the other, all on the GPU.
//!
//! Each rank of a pair holds the layers whole and reads the same block: the sums between halves would take as long as halves save. The head
//! and the correction's last matrix are cut by rows, and the ranks compare their best tokens once a draft.
//! After vLLM's vllm/models/hy_v4/nvidia/dfly.py at 77e128b7d (Apache-2.0), rewritten.

const std = @import("std");
const kit = @import("mlx_serve");
const fast = @import("fast/fast.zig");
const declined = @import("declined.zig");
const weights = @import("weights.zig");
const attn = @import("attention.zig");
const facts = @import("rows.zig");
const ff = @import("experts.zig");
const trunk = @import("trunk.zig");
const config = @import("../config.zig");
const Config = config.Config;

const mlx = kit.mlx;
const A = mlx.mlx_array;
const Graph = kit.mlx_ops.Graph;
const Matrix = weights.Matrix;
const Reader = weights.Reader;
const shape = kit.mlx_ops.shape;
const dtype = kit.mlx_ops.dtype;
const pool = config.pool;

/// `targets`: the target's layer whose rows each draft layer reads. `block`: the first row and as many drafts as one less.
pub const Facts = struct { targets: []const u32, mask_id: u32, block: u32 };

/// What the drafter reads of the target's weights: the embedding, this rank's rows of the head, and `rows.turns`.
pub const Target = struct { cfg: *const Config, embed: A, head: Matrix, turns: A, tp: weights.Tp };

const Layer = struct {
    attn_norm: A,
    attention: attn.Attention,
    attn_out: A,
    mlp_norm: A,
    mlp: ff.SwiGlu,
};

pub const Drafter = struct {
    facts: *const Facts,
    layers: []const Layer,
    norm: A,
    /// Joins the next token and the target's last row; what of it each of the first block rows takes.
    first_norm: A,
    last_norm: A,
    join: Matrix,
    gates: [3]A,
    correction: Correction,
    /// The confidence's weights for a block row and for the correction's low vector, `[hidden, 1]` and `[rank, 1]`.
    sure: [2]A,
    sure_bias: A,

    pub fn read(a: std.mem.Allocator, r: *const Reader, f: *const Facts) !Drafter {
        const layers = try a.alloc(Layer, f.targets.len);
        for (layers, 0..) |*l, i| {
            const at = "model.dfly_layers.{d}.";
            const own = at ++ "self_attn.";
            l.* = .{
                .attn_norm = try r.get(at ++ "input_layernorm.weight", .{i}),
                .attention = .{
                    .q_a = try r.matrix(own ++ "q_a_proj", .{i}),
                    .q_norm = try r.get(own ++ "q_a_layernorm.weight", .{i}),
                    .q_b = try r.matrix(own ++ "q_b_proj", .{i}),
                    .kv_a = try r.matrix(own ++ "kv_a_proj_with_mqa", .{i}),
                    .kv_norm = try r.get(own ++ "kv_a_layernorm.weight", .{i}),
                    .kv_b = try r.matrix(own ++ "kv_b_proj", .{i}),
                    .gate = try r.matrix(own ++ "linear_gate", .{i}),
                    .sinks = try r.get(own ++ "learnable_sink_param", .{i}),
                    .out = try r.matrix(own ++ "o_proj", .{i}),
                    .index = null,
                },
                .attn_out = try r.get(own ++ "post_proj_norm.weight", .{i}),
                .mlp_norm = try r.get(at ++ "post_attention_layernorm.weight", .{i}),
                .mlp = .{ .gate_up = try r.joined(at ++ "mlp.gate_proj", at ++ "mlp.up_proj", .{i}, 0), .down = try r.matrix(at ++ "mlp.down_proj", .{i}) },
            };
        }
        const at = "model.dfly_layers.";
        const hidden: c_int = @intCast(r.cfg.hidden_size);
        const sure = try r.get(at ++ "confidence_head.proj.weight", .{});
        const across = try r.g.transpose(sure, &.{ 1, 0 });
        return .{
            .facts = f,
            .layers = layers,
            .norm = try r.get(at ++ "final_norm.weight", .{}),
            .first_norm = try r.get(at ++ "mtp_fusion.enorm.weight", .{}),
            .last_norm = try r.get(at ++ "mtp_fusion.hnorm.weight", .{}),
            .join = try r.matrix(at ++ "mtp_fusion.eh_proj", .{}),
            .gates = .{ try r.get(at ++ "mtp_fusion.gate", .{}), try r.get(at ++ "mtp_fusion.gate1", .{}), try r.get(at ++ "mtp_fusion.gate2", .{}) },
            .correction = try .read(r),
            .sure = .{ try r.g.sliceAxis(across, 0, 0, hidden), try r.g.sliceAxis(across, 0, hidden, shape(across)[0]) },
            .sure_bias = try r.get(at ++ "confidence_head.proj.bias", .{}),
        };
    }
};

/// `logits + out(scale[k] down(silu(gate c) up(c)))`, `c` a block row and the embedding of the token before its draft, each normed.
const Correction = struct {
    row_norm: A,
    token_norm: A,
    /// Gate and up, the columns that read the block row: one product for the whole block. Then those that read the token.
    row: Matrix,
    token: Matrix,
    down: Matrix,
    /// This rank's half of the vocabulary.
    out: Matrix,
    scale: A,

    fn read(r: *const Reader) !Correction {
        const at = "model.dfly_layers.logit_correction.";
        const both = try halves(r, try r.joined(at ++ "gate_proj", at ++ "up_proj", .{}, 0));
        return .{
            .row_norm = try r.get(at ++ "hidden_norm.weight", .{}),
            .token_norm = try r.get(at ++ "embed_norm.weight", .{}),
            .row = both[0],
            .token = both[1],
            .down = try r.matrix(at ++ "down_proj", .{}),
            .out = try r.matrix(at ++ "out_proj", .{}),
            .scale = try r.get(at ++ "slot_scale", .{}),
        };
    }

    /// The two halves of `m`'s columns, in buffers of their own; `m` is let go.
    fn halves(r: *const Reader, m: Matrix) ![2]Matrix {
        var out: [2]Matrix = @splat(m);
        inline for (.{ "w", "s", "b" }) |part| if (@field(m, part).ctx != null) {
            const x = @field(m, part);
            const n = @divExact(shape(x)[1], 2);
            for (&out, 0..) |*o, k| {
                var g = r.g.scope();
                defer g.deinit();
                @field(o, part) = try r.own(try g.sliceAxis(x, 1, @as(c_int, @intCast(k)) * n, @as(c_int, @intCast(k + 1)) * n));
            }
            r.g.drop(x);
        };
        return out;
    }
};

/// What a forward of the target and the drafter tell each other beside the table's call.
pub const Side = struct {
    /// How many of the forward's rows each user has, where they are unlike; the others count for nothing.
    counts: []const u32 = &.{},
    /// The target layers the drafter reads. What follows is what a forward leaves of its rows, one user's behind the other's.
    layers: []const u32,
    /// `[rows, hidden]`, behind the final norm.
    hidden: A = .{},
    /// Of each of `layers`: `indexer.picks`, `[rows, best]`.
    picks: []?A,

    pub fn clear(l: *Side) void {
        if (l.hidden.ctx != null) _ = mlx.mlx_array_free(l.hidden);
        l.hidden = .{};
        for (l.picks) |*p| if (p.*) |x| {
            _ = mlx.mlx_array_free(x);
            p.* = null;
        };
    }
};

/// What a block is drafted from: the target's state at the last of `past` committed tokens.
pub const Source = struct {
    past: u32,
    /// The target's row there behind its final norm, `[1, hidden]`.
    hidden: A,
    /// For each draft layer the `history` of its target layer.
    history: []const A,
};

/// The rows that a block behind `past` tokens reads of a target layer: the groups `picks` that the layer picked at the last of them, as
/// `indexer.picks` has them, `[1, best]`, or null where that read every token; then that token's own group. `cached` is `[tokens, width]`.
pub fn history(g: *Graph, cached: A, picks: ?A, past: u32) !A {
    const p = picks orelse return g.sliceAxis(cached, 0, 0, @intCast(past));
    const own = (past - 1) / pool;
    const n = @min(shape(p)[1], @as(c_int, @intCast(own)));
    const firsts = try g.mul(try g.reshape(try g.sliceAxis(p, 1, 0, n), &.{ n, 1 }), try g.fromSlice(i32, &.{pool}, &.{1}));
    const picked = try g.reshape(try g.add(firsts, try g.arange(0, pool, 1, .int32)), &.{-1});
    return g.take(cached, try g.concat(&.{ picked, try g.arange(@floatFromInt(own * pool), @floatFromInt(past), 1, .int32) }, 0), 0);
}

/// A row a block, a column a draft: the tokens i32, and how sure the drafter is of each, F32 from 0 to 1.
pub const Drafts = struct { ids: A, sure: A };

/// `depth` drafts behind each of the target's next tokens `first`, i32 `[blocks]`.
pub fn draft(d: *const Drafter, t: *const Target, g: *Graph, from: []const Source, first: A, depth: usize) !Drafts {
    std.debug.assert(from.len > 0 and depth > 0 and depth < d.facts.block);
    return pick(d, t, g, try block(d, t, g, from, first, depth), first, from.len);
}

/// The blocks' rows `[blocks * each, hidden]` behind the drafter's last norm. A row reads its block up to itself, so rows past the last draft
/// would change nothing.
pub fn block(d: *const Drafter, t: *const Target, g: *Graph, from: []const Source, first: A, each: usize) !A {
    const eps = t.cfg.rms_norm_eps;
    const users: c_int = @intCast(from.len);
    const rows: c_int = @intCast(each);
    const hidden: c_int = @intCast(t.cfg.hidden_size);
    const n = users * rows;

    const token = try g.take(t.embed, first, 0);
    const dt = dtype(token);
    const lasts = try g.a.alloc(A, from.len);
    defer g.a.free(lasts);
    for (lasts, from) |*l, f| l.* = f.hidden;
    const last = try g.astype(try g.concat(lasts, 0), dt);
    const joined = try g.expandDims(try d.join.times(g, try g.concat(&.{ try normed(g, token, d.first_norm, eps), try normed(g, last, d.last_norm, eps) }, 1)), 1);
    const mask = try g.take(t.embed, try g.fromSlice(i32, &.{@intCast(d.facts.mask_id)}, &.{1}), 0);
    const columns = try g.a.alloc(A, each);
    defer g.a.free(columns);
    for (columns, 0..) |*c, k| {
        const row = if (k == 0) try g.expandDims(token, 1) else try g.broadcast(mask, &.{ users, 1, hidden });
        c.* = if (k < d.gates.len) try g.add(row, try g.astype(try g.mul(joined, d.gates[k]), dt)) else row;
    }
    var x = try g.reshape(try g.concat(columns, 1), &.{ n, hidden });

    const places = try g.a.alloc(f32, @intCast(n));
    defer g.a.free(places);
    for (places, 0..) |*p, i| p.* = @floatFromInt(from[i / each].past + i % each);
    const turn = try g.mul(try g.fromSlice(f32, places, &.{ n, 1 }), try g.reshape(try g.sliceAxis(t.turns, 0, 0, 1), &.{ 1, -1 }));
    const angles = try g.concat(&.{ try g.cos(turn), try g.sin(turn) }, 1);
    for (d.layers, 0..) |*l, i| {
        var lg = g.scope();
        defer lg.deinit();
        const read = try attention(t.cfg, &l.attention, &lg, from, i, try normed(&lg, x, l.attn_norm, eps), angles);
        const y = try lg.add(x, try normed(&lg, read, l.attn_out, eps));
        const after = try lg.add(y, try ff.dense(&lg, &l.mlp, try normed(&lg, y, l.mlp_norm, eps)));
        g.drop(x);
        x = try g.keep(after);
        // The GPU begins while the host builds the rest. Behind the last layer but one it has enough to do until all is there.
        if (trunk.submits and i + 1 < d.layers.len) try kit.mlx_ops.asyncMany(&.{x});
    }
    return normed(g, x, d.norm, eps);
}

/// The target's attention, over the rows it cached and the block's own up to each.
fn attention(cfg: *const Config, m: *const attn.Attention, g: *Graph, from: []const Source, layer: usize, x: A, angles: A) !A {
    const each = @divExact(@as(usize, @intCast(shape(x)[0])), from.len);
    const own = try attn.rowsOf(g, try m.kv_a.times(g, x), m.kv_norm, angles, cfg.rms_norm_eps);
    const q = try m.q_b.times(g, try normed(g, try m.q_a.times(g, x), m.q_norm, cfg.rms_norm_eps));
    const gate = try m.gate.times(g, x);
    const most = fast.attn.max_users;
    const out = try g.a.alloc(A, (from.len + most - 1) / most);
    defer g.a.free(out);
    for (out, 0..) |*o, i| {
        const last = @min((i + 1) * most, from.len);
        const p: facts.Part = .{ .first = i * most, .last = last, .from = i * most * each, .to = last * each };
        o.* = try attend(cfg, m, g, from[p.first..last], layer, .{
            .q = try p.of(g, q),
            .angles = try p.of(g, angles),
            .kv_b = m.kv_b.codes(),
            .kv = &.{},
            .rows = &.{},
            .own = try p.of(g, own),
            .sinks = m.sinks,
            .gate = try p.of(g, gate),
        });
    }
    return m.out.times(g, try g.concat(out, 0));
}

/// The part of it for as many blocks as a kernel takes in one call, which lacks what they read.
fn attend(cfg: *const Config, m: *const attn.Attention, g: *Graph, from: []const Source, layer: usize, part: fast.attn.Call) !A {
    const each = @divExact(@as(usize, @intCast(shape(part.q)[0])), from.len);
    const keys = try g.a.alloc(A, from.len);
    defer g.a.free(keys);
    const reads = try g.a.alloc(fast.attn.Row, from.len * each);
    defer g.a.free(reads);
    for (from, keys, 0..) |*f, *k, u| {
        k.* = f.history[layer];
        const n: u32 = @intCast(shape(k.*)[0]);
        @memset(reads[u * each ..][0..each], .{ .user = @intCast(u), .first = 0, .count = n, .cap = n });
    }
    var call = part;
    call.kv = keys;
    call.rows = reads;
    if (try fast.attn.attend(g, &call)) |y| return y;
    declined.note(.attention, fast.attn.refusal(g.s, &call));
    call.own = null;
    for (keys, 0..) |*k, u| {
        const at: c_int = @intCast(u * each);
        const all = try g.concat(&.{ k.*, try g.sliceAxis(part.own.?, 0, at, at + @as(c_int, @intCast(each))) }, 0);
        k.* = try g.reshape(all, &.{ 1, 1, shape(all)[0], shape(all)[1] });
        for (reads[u * each ..][0..each], 1..) |*r, more| {
            r.count += @intCast(more);
            r.cap = @intCast(shape(all)[0]);
        }
    }
    return attn.attend(cfg, g, &call, m.kv_b.bits);
}

/// The likeliest token of each block row `h`, corrected by the one picked before it.
fn pick(d: *const Drafter, t: *const Target, g: *Graph, h: A, first: A, blocks: usize) !Drafts {
    const c = &d.correction;
    const eps = t.cfg.rms_norm_eps;
    const users: c_int = @intCast(blocks);
    const each = @divExact(shape(h)[0], users);
    const logits = try byRow(g, try t.head.logits(g, h), users);
    const from_row = try byRow(g, try c.row.times(g, try normed(g, h, c.row_norm, eps)), users);
    const sure = try byRow(g, try g.add(try g.matmul(h, d.sure[0]), d.sure_bias), users);
    const ids = try g.a.alloc(A, @intCast(each));
    defer g.a.free(ids);
    const odds = try g.a.alloc(A, @intCast(each));
    defer g.a.free(odds);
    var before = first;
    for (ids, odds, 0..) |*id, *o, i| {
        const k: c_int = @intCast(i);
        const token = try normed(g, try g.take(t.embed, before, 0), c.token_norm, eps);
        const both = try g.add(try slot(g, from_row, k), try c.token.times(g, token));
        const low = try g.mul(try c.down.times(g, try ff.gated(g, both)), try g.astype(try g.sliceAxis(c.scale, 0, k, k + 1), dtype(h)));
        const says = try g.sigmoid(try g.astype(try g.add(try slot(g, sure, k), try g.matmul(low, d.sure[1])), .float32));
        const picked = try best(g, t.tp, try g.add(try slot(g, logits, k), try c.out.times(g, low)), says);
        before = picked.ids;
        id.* = try g.reshape(before, &.{ users, 1 });
        o.* = picked.beside.?;
    }
    return .{ .ids = try g.concat(ids, 1), .sure = try g.concat(odds, 1) };
}

/// `[blocks * each, n]` as `[blocks, each, n]`.
fn byRow(g: *Graph, x: A, blocks: c_int) !A {
    return g.reshape(x, &.{ blocks, -1, shape(x)[1] });
}

/// Block row `k` of every block, `[blocks, n]`.
fn slot(g: *Graph, x: A, k: c_int) !A {
    return g.reshape(try g.sliceAxis(x, 1, k, k + 1), &.{ shape(x)[0], shape(x)[2] });
}

/// The likeliest token i32 `[rows]` of the whole vocabulary, from this rank's part of the logits. `beside`, F32 `[rows, 1]`, comes back as
/// rank 0 has it: two GPUs need not agree on its last bit, and the ranks must decide alike.
pub fn best(g: *Graph, tp: weights.Tp, logits: A, beside: ?A) !struct { ids: A, beside: ?A } {
    const own = try g.astype(try g.argmax(logits, 1, true), .int32);
    if (!tp.active()) return .{ .ids = try g.reshape(own, &.{-1}), .beside = beside };
    const rows = shape(logits)[0];
    const from: f32 = @floatFromInt(@as(c_int, @intCast(tp.rank)) * shape(logits)[1]);
    // An F32 holds a token's id exactly.
    const mine = [_]A{ try g.astype(try g.takeAlong(logits, own, 1), .float32), try g.addScalar(try g.astype(own, .float32), from), beside orelse .{} };
    const n: c_int = if (beside == null) 2 else 3;
    const both = try weights.gathered(g, tp, try g.concat(mine[0..@intCast(n)], 1), 1);
    const second = try g.less(try g.sliceAxis(both, 1, 0, 1), try g.sliceAxis(both, 1, n, n + 1));
    const ids = try g.where(second, try g.sliceAxis(both, 1, n + 1, n + 2), try g.sliceAxis(both, 1, 1, 2));
    return .{ .ids = try g.astype(try g.reshape(ids, &.{rows}), .int32), .beside = if (beside == null) null else try g.sliceAxis(both, 1, 2, 3) };
}

fn normed(g: *Graph, x: A, w: A, eps: f32) !A {
    return g.astype(try g.rmsNorm(x, w, eps), dtype(x));
}

//! Attention in the space of the KV rows, for up to 16 users' rows or a prompt's in one pass. A head's query goes into that space once
//! (`absorb`), scores and sums run over the rows as the cache holds them (`attn_read`), and the head's one summed row becomes its values,
//! gated, at the end (`attn_out`): no key is built for a cached token. `refusal` names what is not served; the caller keeps its plain path.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const after = @import("../rows.zig").after;

const Array = l.Array;
const Graph = l.Graph;
const nax_header = kit.blocks.qmm.lane_qmm.HEADER;

/// A head's numbers: 192 + 64 of query and key, 256 of value; a KV row's: 512 latent and the 64 rotated ones all heads share.
pub const key = 192;
pub const value = 256;
pub const latent = 512;
pub const rotary = 64;
pub const row_width = latent + rotary;

/// A prompt's widest pass, and the rest of less than that many rows which the server lets its last pass take too.
pub const max_rows = 8192 + kit.bases.run.TAIL_MERGE_MAX;
/// More rows than this are a prompt's: they fill the GPU by themselves.
pub const decode_rows = 128;
pub const max_users = 16;
/// Rows of a drafter's block.
pub const max_block = 8;
/// Tokens an indexed layer reads a row, its own group's among them.
pub const budget = 2048;
/// Tokens a group.
pub const group = 4;
const max_splits = budget / 64;

/// Where a query row reads: `count` rows of user `user`'s KV from `first` on, modulo `cap` (a full cache: its length), before its picks.
/// `token` is the first one's place in the text, for `shared`'s tiles.
pub const Row = extern struct { user: u32, first: u32, count: u32, cap: u32, token: u32 = 0, unused: [3]u32 = @splat(0) };

pub const Call = struct {
    /// q_b's product BF16 `[R, H * 256]`.
    q: Array,
    /// The rows' rotary angles F32 `[R, 64]`: 32 cosines, then 32 sines.
    angles: Array,
    kv_b: l.Packed,
    /// The users' KV rows, BF16 `[.., rows, 576]`.
    kv: []const Array,
    rows: []const Row,
    /// The groups each row reads beside its run, i32 `[R, n]`, below zero none, only behind the others.
    picks: ?Array = null,
    /// The rows' own KV rows, BF16 `[R, 576]`, where no cache holds them: a drafter's blocks, each the neighbouring rows of one user. All
    /// rows of a block read the same `rows` from 0 on, and then the block's own up to themselves.
    own: ?Array = null,
    /// With `own`: what the GPU adds to each user's `count`, i32 `[users]`, zero or less. The keys left out weigh nothing.
    less: ?Array = null,
    /// F32 `[H]`.
    sinks: Array,
    /// linear_gate's product BF16 `[R, H * 256]`.
    gate: Array,
    /// Whether the step reads this one row and no other: `absorb` and `attn_out` then run on the vector units, where `vectorParts` serves the
    /// call, and the gate's product beside the reads (`gateBehind`). The matrix unit works out 16 rows however many there are. The two round
    /// otherwise, so a row beside others keeps the matrix unit's words.
    alone: bool = false,
    /// `absorbed` of `q`, where something else waits for it too.
    absorbed: ?Array = null,
};

pub const Refusal = enum { no_gpu, no_matrix_unit, rows, users, heads, formats, reads };

pub fn refusal(s: kit.mlx_ops.Stream, c: *const Call) ?Refusal {
    const ops = kit.mlx_ops;
    const n = c.rows.len;
    if (n < 1 or n > max_rows) return .rows;
    if (c.kv.len < 1 or c.kv.len > max_users) return .users;
    const r: c_int = @intCast(n);
    const h: c_int = if (ops.shape(c.sinks).len == 1) ops.shape(c.sinks)[0] else return .heads;
    if (h < 16 or @rem(h, 16) != 0) return .heads;
    if (!l.is(c.q, .bfloat16, &.{ r, h * value }) or !l.is(c.gate, .bfloat16, &.{ r, h * value }) or !l.is(c.angles, .float32, &.{ r, rotary }) or
        ops.dtype(c.sinks) != .float32 or !c.kv_b.has(&.{h * (key + value)}, latent, 8)) return .formats;
    for (c.kv) |x| {
        const sh = ops.shape(x);
        if (ops.dtype(x) != .bfloat16 or sh.len < 2 or sh[sh.len - 1] != row_width) return .formats;
    }
    var picked: usize = 0;
    if (c.picks) |p| {
        const sh = ops.shape(p);
        // MLX hands an array under 8 numbers to a kernel by value, which the kernel's pointer cannot take.
        if (ops.dtype(p) != .int32 or sh.len != 2 or sh[0] != r or sh[1] < 1 or r * sh[1] < 8) return .formats;
        picked = @intCast(sh[1]);
    }
    for (c.rows) |x| if (x.user >= c.kv.len or x.count < 1 or x.count > x.cap or x.first >= x.cap or x.count + picked * group > budget) return .reads;
    for (c.rows) |x| {
        const sh = ops.shape(c.kv[x.user]);
        if (x.cap > sh[sh.len - 2]) return .reads;
    }
    if (c.less) |x| if (c.own == null or !l.is(x, .int32, &.{@intCast(c.kv.len)})) return .formats;
    if (c.own) |own| {
        if (!l.is(own, .bfloat16, &.{ r, row_width })) return .formats;
        if (c.picks != null or n > decode_rows) return .reads;
        var at: usize = 0;
        while (at < n) {
            const end = userEnd(c.rows, at);
            if (end - at > max_block) return .reads;
            for (c.rows[at..end]) |x| if (x.first != 0 or x.count != c.rows[at].count) return .reads;
            at = end;
        }
    }
    return if (l.ready(s)) null else .no_matrix_unit;
}

/// Where the rows of the user of row `at` end.
pub fn userEnd(rows: []const Row, at: usize) usize {
    var end = at + 1;
    while (end < rows.len and rows[end].user == rows[at].user) end += 1;
    return end;
}

var absorb_kernel: l.Kernel = .{
    .name = "hy41tp_absorb",
    .inputs = &.{ "q", "w", "s", "b", "rot" },
    .outputs = &.{"out"},
    .body = @embedFile("kernels/absorb.metal"),
    .header = nax_header,
};

pub var absorb_vec_kernel: l.Kernel = .{
    .name = "hy41tp_absorb_vec",
    .inputs = &.{ "q", "w", "s", "b", "rot" },
    .outputs = &.{"out"},
    .body = @embedFile("kernels/absorb_vec.metal"),
};

const out_inputs = [_][*:0]const u8{ "pacc", "pm", "pl", "sink", "w", "s", "b", "gate" };
pub var out_vec_kernel: l.Kernel = .{
    .name = "hy41tp_out_vec",
    .inputs = &out_inputs,
    .outputs = &.{"out"},
    .body = @embedFile("kernels/out_vec.metal"),
};

/// Whether a read of 1 to 7 splits takes a text for just as many: not once a load could not make them. Then it takes the one for 8.
pub var short_rows_ready = true;

/// attn_out of one row. A lane for each split: a text for each number of them up to 8, and one of 32 lanes, shorter where all are there.
fn outRow(g: *Graph, args: *const [out_inputs.len]Array, h: c_int, splits: c_int) !Array {
    const most: c_int = if (splits > 8) max_splits else if (short_rows_ready) splits else 8;
    return (try l.launch(g, &out_vec_kernel, args, .{ .grid = .{ 8 * 256, h, 1 }, .group = 256 }, &.{ .{ "MAX_SPLITS", most }, .{ "FULL", @intFromBool(splits == most) } }, 1, .{.{ &.{ 1, h * value }, .bfloat16 }}))[0];
}

/// Has Metal compile the texts of `outRow`, on a layer's own `kv_b` and `sinks`: one first launched in a reply would stop it. MLX makes a text of its
/// arguments' types, so they are those of `attendBy`. How many it made; none for a layer that the kernel does not serve.
pub fn makeRow(g: *Graph, kv_b: l.Packed, sinks: Array) !usize {
    const h = kit.mlx_ops.shape(sinks)[0];
    if (h != 16 and h != 32) return 0;
    const gate = try g.zeros(&.{ 1, h * value }, .bfloat16);
    const splits = [_]c_int{ 1, 2, 3, 4, 5, 6, 7, 8, 9, max_splits };
    for (splits) |n| {
        const scores = try g.zeros(&.{ 1, h, n }, .float32);
        const sums = try g.zeros(&.{ 1, h, n, latent }, .float32);
        try kit.mlx_ops.eval(try outRow(g, &.{ sums, scores, scores, sinks, kv_b.w, kv_b.scales, kv_b.biases, gate }, h, n));
    }
    return splits.len;
}

/// The threadgroups a head's columns are cut into by the kernels on the vector units: 128 in all. Null where they do not serve the call.
fn vectorParts(c: *const Call, r: c_int, h: c_int) ?c_int {
    return if (c.alone and r == 1 and c.own == null and (h == 16 or h == 32)) @divExact(128, h) else null;
}

/// `absorb` of one row on the vector units, for `Call.absorbed`; the arguments are the call's. Null where it does not serve them.
pub fn absorbed(g: *Graph, q: Array, angles: Array, kv_b: l.Packed, sinks: Array) !?Array {
    const sh = kit.mlx_ops.shape(sinks);
    if (sh.len != 1) return null;
    const h = sh[0];
    const c: Call = .{ .q = q, .angles = angles, .kv_b = kv_b, .kv = &.{}, .rows = &.{}, .sinks = sinks, .gate = q, .alone = true };
    if (vectorParts(&c, 1, h) == null or !l.is(q, .bfloat16, &.{ 1, h * value }) or !l.is(angles, .float32, &.{ 1, rotary }) or !kv_b.has(&.{h * (key + value)}, latent, 8) or !l.ready(g.s)) return null;
    return try absorb(g, &c, 1, h);
}

/// The queries in the KV rows' space, BF16 `[R, H, 576]`.
fn absorb(g: *Graph, c: *const Call, r: c_int, h: c_int) !Array {
    const args = [_]Array{ c.q, c.kv_b.w, c.kv_b.scales, c.kv_b.biases, c.angles };
    const shape = [_]c_int{ r, h, row_width };
    if (vectorParts(c, r, h)) |parts| {
        const y = try l.launch(g, &absorb_vec_kernel, &args, .{ .grid = .{ parts * 256, h, 1 }, .group = 256 }, &.{ .{ "PC", parts }, .{ "ROWS", 1 } }, 1, .{.{ &shape, .bfloat16 }});
        return y[0];
    }
    const at: l.Grid = .{ .grid = .{ latent / 64 * 64, h, @divTrunc(r + 15, 16) }, .group = 64 };
    const out = try l.launch(g, &absorb_kernel, &args, at, &.{}, 1, .{.{ &shape, .bfloat16 }});
    return out[0];
}

/// "q", the users' KV rows, `more`, "meta".
fn names(comptime more: [*:0]const u8) [max_users + 3][*:0]const u8 {
    var out: [max_users + 3][*:0]const u8 = undefined;
    out[0] = "q";
    for (0..max_users) |u| out[1 + u] = std.fmt.comptimePrint("kv{d}", .{u});
    out[max_users + 1] = more;
    out[max_users + 2] = "meta";
    return out;
}
const attn_inputs = names("picks");
const shared_inputs = names("own");

fn inputs(c: *const Call, q: Array, more: Array, meta: Array) [max_users + 3]Array {
    var out: [max_users + 3]Array = undefined;
    out[0] = q;
    for (out[1..][0..max_users], 0..) |*a, u| a.* = c.kv[if (u < c.kv.len) u else 0];
    out[max_users + 1] = more;
    out[max_users + 2] = meta;
    return out;
}

var attn_kernel: l.Kernel = .{
    .name = "hy41tp_attn_read",
    .inputs = &attn_inputs,
    .outputs = &.{ "pacc", "pm", "pl" },
    .body = @embedFile("kernels/attn_read.metal"),
    .header = nax_header,
};

/// How a launch cuts the longest list of keys: the keys of a tile, the threadgroups that share a row's tiles, and their simdgroups. Up to a
/// draft's 8 rows take short tiles, which fill the GPU; the cut depends on nothing else, so a row's words are the same at every such count.
pub fn cut(rows: usize, most: usize) struct { chunk: c_int, splits: c_int, simdgroups: c_int } {
    const chunk: usize = if (rows <= 8) 64 else 128;
    if (rows > decode_rows) return .{ .chunk = @intCast(chunk), .splits = 1, .simdgroups = 4 };
    return .{ .chunk = @intCast(chunk), .splits = @intCast((most + chunk - 1) / chunk), .simdgroups = 16 };
}

/// The rows' facts as the kernels read them, 8 ints a row.
pub fn facts(g: *Graph, rows: []const Row) !Array {
    return g.fromSlice(i32, @as([*]const i32, @ptrCast(rows.ptr))[0 .. 8 * rows.len], &.{ @intCast(rows.len), 8 });
}

/// From the queries `[R, H, 576]` in the KV rows' space: each split's unnormalised sum `[R, H, S, 512]`, largest score and weight sum `[R, H, S]`.
pub const Read = fn (g: *Graph, c: *const Call, q: Array, r: c_int, h: c_int) anyerror![3]Array;

pub fn partials(g: *Graph, c: *const Call, q: Array, r: c_int, h: c_int) anyerror![3]Array {
    var most: usize = 0;
    for (c.rows) |x| most = @max(most, x.count);
    const groups: c_int = if (c.picks) |p| kit.mlx_ops.shape(p)[1] else 0;
    const s = cut(c.rows.len, most + @as(usize, @intCast(groups)) * group);
    const meta = try facts(g, c.rows);
    const args = inputs(c, q, c.picks orelse meta, meta);
    const wide = @divExact(h, 16);
    const at: l.Grid = .{ .grid = .{ wide * 32 * s.simdgroups, l.filled(r, wide * s.splits, l.gpuCores()), s.splits }, .group = 32 * s.simdgroups };
    const parts = [_]c_int{ r, h, s.splits, latent };
    return l.launch(g, &attn_kernel, &args, at, &.{ .{ "CHUNK", s.chunk }, .{ "GROUPS", groups }, .{ "GROUP", group }, .{ "PSG", s.simdgroups } }, 3, .{
        .{ &parts, if (r > decode_rows) .bfloat16 else .float32 }, .{ parts[0..3], .float32 }, .{ parts[0..3], .float32 },
    });
}

var shared_kernel: l.Kernel = .{
    .name = "hy41tp_attn_shared",
    .inputs = &shared_inputs,
    .outputs = &.{ "pacc", "pm", "pl" },
    .body = @embedFile("kernels/attn_shared.metal"),
    .header = nax_header,
};

/// Up to four rows of one user, from row `row` of the call on, that share each load of their joined run of `keys` keys. Key 0 is the user's KV row
/// `first`, modulo `cap`; from key `fresh` on they are `Call.own`'s, from its row `own` on. Row p reads the keys `from[p]` to `to[p]`, none before
/// `from[0]`.
pub const Four = extern struct { user: i32, row: i32, held: i32, first: i32, cap: i32, fresh: i32, own: i32, keys: i32, from: [4]i32 = @splat(0), to: [4]i32 = @splat(0) };

/// `partials` for rows in fours: a threadgroup is `tile` (64 or 128) keys for one of them and 16 heads.
pub fn shared(g: *Graph, c: *const Call, q: Array, r: c_int, h: c_int, fours: []const Four, tile: c_int) ![3]Array {
    var most: c_int = 0;
    for (fours) |x| most = @max(most, x.keys);
    const n: c_int = @intCast(fours.len);
    var meta = try g.fromSlice(i32, @as([*]const i32, @ptrCast(fours.ptr))[0 .. 16 * fours.len], &.{ n, 16 });
    if (c.less) |less| meta = try g.add(meta, try shorter(g, fours, less));
    const args = inputs(c, q, c.own orelse q, meta);
    const splits = @divTrunc(most + tile - 1, tile);
    const wide = @divExact(h, 16);
    const parts = [_]c_int{ r, h, splits, latent };
    return l.launch(g, &shared_kernel, &args, .{ .grid = .{ wide * 512, l.filled(n, wide * splits, l.gpuCores()), splits }, .group = 512 }, &.{.{ "TILE", tile }}, 3, .{
        .{ &parts, .bfloat16 }, .{ parts[0..3], .float32 }, .{ parts[0..3], .float32 },
    });
}

/// What `Call.less` adds to the facts of `fours`: the block's own keys follow the last one read, so all that is counted from there moves.
fn shorter(g: *Graph, fours: []const Four, less: Array) !Array {
    const n: c_int = @intCast(fours.len);
    var users: [decode_rows]i32 = undefined;
    var moves: [decode_rows]Four = undefined;
    for (fours, users[0..fours.len], moves[0..fours.len]) |*f, *u, *m| {
        u.* = f.user;
        m.* = .{ .user = 0, .row = 0, .held = 0, .first = 0, .cap = 0, .fresh = 1, .own = 0, .keys = 1 };
        for (m.to[0..@intCast(f.held)]) |*to| to.* = 1;
    }
    const by = try g.reshape(try g.take(less, try g.fromSlice(i32, users[0..fours.len], &.{n}), 0), &.{ n, 1 });
    return g.mul(by, try g.fromSlice(i32, @as([*]const i32, @ptrCast(&moves))[0 .. 16 * fours.len], &.{ n, 16 }));
}

/// The rows of blocks (`Call.own`) in fours: each reads all `count` rows of its user, then the block's own up to itself.
pub fn blockFours(rows: []const Row, out: *[decode_rows]Four) []Four {
    var n: usize = 0;
    var at: usize = 0;
    while (at < rows.len) {
        const end = userEnd(rows, at);
        const before: i32 = @intCast(rows[at].count);
        var row = at;
        while (row < end) : (row += 4) {
            const held = @min(4, end - row);
            const x = &out[n];
            x.* = .{ .user = @intCast(rows[at].user), .row = @intCast(row), .held = @intCast(held), .first = 0, .cap = before, .fresh = before, .own = @intCast(at), .keys = before + @as(i32, @intCast(row - at + held)) };
            for (x.to[0..held], row - at + 1..) |*to, own| to.* = before + @as(i32, @intCast(own));
            n += 1;
        }
        at = end;
    }
    return out[0..n];
}

fn blocks(g: *Graph, c: *const Call, q: Array, r: c_int, h: c_int) anyerror![3]Array {
    var fours: [decode_rows]Four = undefined;
    return shared(g, c, q, r, h, blockFours(c.rows, &fours), 128);
}

var out_kernel: l.Kernel = .{
    .name = "hy41tp_attn_out",
    .inputs = &out_inputs,
    .outputs = &.{"out"},
    .body = @embedFile("kernels/attn_out.metal"),
    .header = nax_header,
};

/// o_proj's input, BF16 `[R, H * 256]`: every head's values times its gate. Null where `refusal` names a reason.
pub fn attend(g: *Graph, c: *const Call) !?Array {
    return attendBy(g, c, if (c.own != null) &blocks else &partials);
}

/// The gate's product, encoded behind `read`, which does not wait for it: MLX walks the graph from its end, so of the two that this ties, the
/// first is encoded last.
pub fn gateBehind(g: *Graph, gate: Array, read: Array) !Array {
    return after(g, gate, &.{read});
}

/// `attend` with the reads made by `read`, which must serve the call.
pub fn attendBy(g: *Graph, c: *const Call, read: *const Read) !?Array {
    if (refusal(g.s, c) != null) return null;
    const r: c_int = @intCast(c.rows.len);
    const h = kit.mlx_ops.shape(c.sinks)[0];
    const p = try read(g, c, c.absorbed orelse try absorb(g, c, r, h), r, h);
    const args = [_]Array{ p[0], p[1], p[2], c.sinks, c.kv_b.w, c.kv_b.scales, c.kv_b.biases, if (c.alone) try gateBehind(g, c.gate, p[0]) else c.gate };
    if (vectorParts(c, r, h) != null) {
        return try outRow(g, &args, h, kit.mlx_ops.shape(p[1])[2]);
    }
    // Every threadgroup of a head joins all of its splits for itself, so one takes the head's 256 outputs and shares that work among 8 simdgroups.
    const nsg = 8;
    const at: l.Grid = .{ .grid = .{ value, h, @divTrunc(r + 15, 16) }, .group = 32 * nsg };
    const out = try l.launch(g, &out_kernel, &args, at, &.{ .{ "NSG", nsg }, .{ "MAX_SPLITS", max_splits } }, 1, .{.{ &.{ r, h * value }, .bfloat16 }});
    return out[0];
}

pub var norm_kernel: l.Kernel = .{
    .name = "hy41tp_q_norm_b",
    .inputs = &.{ "x", "norm", "w", "s", "b", "eps" },
    .outputs = &.{"out"},
    .body = @embedFile("kernels/q_norm_b.metal"),
};

/// The inputs of a `q_b` that `normedProduct`'s text takes with `norm`.
pub fn normedWidth(norm: Array, q_b: l.Packed) ?c_int {
    const sh = kit.mlx_ops.shape(norm);
    if (sh.len != 1 or kit.mlx_ops.shape(q_b.w).len != 2) return null;
    const k = sh[0];
    const n = kit.mlx_ops.shape(q_b.w)[0];
    // MLX norms a longer row with other threadgroups, and multiplies other shapes by another kernel.
    if (k > 4096 or @rem(k, 512) != 0 or @rem(n, 8) != 0) return null;
    return if (l.is(norm, .bfloat16, sh) and q_b.has(&.{n}, k, 8)) k else null;
}

/// q_b's product of one row's normed latent query, both in one launch: `x` BF16 `[1, K]` as `q_a` gives it, `norm` BF16 `[K]`, `q_b` `[N, K]` at
/// 8 bits. The words of MLX's norm and product. Null where it does not serve the call.
pub fn normedProduct(g: *Graph, x: Array, norm: Array, q_b: l.Packed, eps: f32) !?Array {
    const k = normedWidth(norm, q_b) orelse return null;
    const n = kit.mlx_ops.shape(q_b.w)[0];
    if (!l.is(x, .bfloat16, &.{ 1, k }) or !l.ready(g.s)) return null;
    const args = [_]Array{ x, norm, q_b.w, q_b.scales, q_b.biases, try g.fromSlice(f32, &.{eps}, &.{1}) };
    const out = try l.launch(g, &norm_kernel, &args, .{ .grid = .{ n * 8, 1, 1 }, .group = 64 }, &.{.{ "K", k }}, 1, .{.{ &.{ 1, n }, .bfloat16 }});
    return out[0];
}

const row_inputs = [_][*:0]const u8{ "x", "w", "rot", "eps" };
var row_kernel: l.Kernel = .{
    .name = "hy41tp_kv_row",
    .inputs = &row_inputs,
    .outputs = &.{"out"},
    .body = @embedFile("kernels/kv_row.metal"),
};

pub var row_one_kernel: l.Kernel = .{
    .name = "hy41tp_kv_row_one",
    .inputs = &row_inputs,
    .outputs = &.{"out"},
    .body = @embedFile("kernels/kv_row_one.metal"),
};

pub fn kvRowsRefusal(s: kit.mlx_ops.Stream, x: Array, norm: Array, angles: Array) ?Refusal {
    const sh = kit.mlx_ops.shape(x);
    if (sh.len != 2 or !l.is(x, .bfloat16, &.{ sh[0], row_width }) or !l.is(norm, .float32, &.{latent}) or !l.is(angles, .float32, &.{ sh[0], rotary })) return .formats;
    return if (kit.mlx.streamIsGpu(s)) null else .no_gpu;
}

/// The rows the KV keeps, BF16 `[R, 576]`, from kv_a's product `x` of that shape: the latent part normed by `norm` (F32 `[512]`), the rotary
/// part turned by `angles` (`Call.angles`). Null where `kvRowsRefusal` names a reason.
pub fn kvRows(g: *Graph, x: Array, norm: Array, angles: Array, eps: f32) !?Array {
    if (kvRowsRefusal(g.s, x, norm, angles) != null) return null;
    const sh = kit.mlx_ops.shape(x);
    const alone = sh[0] == 1;
    const at: l.Grid = if (alone) .{ .grid = .{ 256, 1, 1 }, .group = 256 } else .{ .grid = .{ sh[0] * 32, 1, 1 }, .group = 32 };
    const out = try l.launch(g, if (alone) &row_one_kernel else &row_kernel, &.{ x, norm, angles, try g.fromSlice(f32, &.{eps}, &.{1}) }, at, &.{}, 1, .{.{ sh, .bfloat16 }});
    return out[0];
}

//! Attention in the space of the KV rows, for up to 16 users' rows or a prompt's in one pass. A head's query goes into that space once
//! (`absorb`), scores and sums run over the rows as the cache holds them (`attn_read`), and the head's one summed row becomes its values,
//! gated, at the end (`attn_out`): no key is built for a cached token. `refusal` names what is not served; the caller keeps its plain path.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");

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
    /// F32 `[H]`.
    sinks: Array,
    /// linear_gate's product BF16 `[R, H * 256]`.
    gate: Array,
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

/// The queries in the KV rows' space, BF16 `[R, H, 576]`.
fn absorb(g: *Graph, c: *const Call, r: c_int, h: c_int) !Array {
    const at: l.Grid = .{ .grid = .{ latent / 64 * 64, h, @divTrunc(r + 15, 16) }, .group = 64 };
    const out = try l.launch(g, &absorb_kernel, &.{ c.q, c.kv_b.w, c.kv_b.scales, c.kv_b.biases, c.angles }, at, &.{}, 1, .{.{ &.{ r, h, row_width }, .bfloat16 }});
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
    const meta = try g.fromSlice(i32, @as([*]const i32, @ptrCast(fours.ptr))[0 .. 16 * fours.len], &.{ n, 16 });
    const args = inputs(c, q, c.own orelse q, meta);
    const splits = @divTrunc(most + tile - 1, tile);
    const wide = @divExact(h, 16);
    const parts = [_]c_int{ r, h, splits, latent };
    return l.launch(g, &shared_kernel, &args, .{ .grid = .{ wide * 512, l.filled(n, wide * splits, l.gpuCores()), splits }, .group = 512 }, &.{.{ "TILE", tile }}, 3, .{
        .{ &parts, .bfloat16 }, .{ parts[0..3], .float32 }, .{ parts[0..3], .float32 },
    });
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
    .inputs = &.{ "pacc", "pm", "pl", "sink", "w", "s", "b", "gate" },
    .outputs = &.{"out"},
    .body = @embedFile("kernels/attn_out.metal"),
    .header = nax_header,
};

/// o_proj's input, BF16 `[R, H * 256]`: every head's values times its gate. Null where `refusal` names a reason.
pub fn attend(g: *Graph, c: *const Call) !?Array {
    return attendBy(g, c, if (c.own != null) &blocks else &partials);
}

/// `attend` with the reads made by `read`, which must serve the call.
pub fn attendBy(g: *Graph, c: *const Call, read: *const Read) !?Array {
    if (refusal(g.s, c) != null) return null;
    const r: c_int = @intCast(c.rows.len);
    const h = kit.mlx_ops.shape(c.sinks)[0];
    const p = try read(g, c, try absorb(g, c, r, h), r, h);
    // Every threadgroup of a head joins all of its splits for itself, so one takes the head's 256 outputs and shares that work among 8 simdgroups.
    const nsg = 8;
    const at: l.Grid = .{ .grid = .{ value, h, @divTrunc(r + 15, 16) }, .group = 32 * nsg };
    const args = [_]Array{ p[0], p[1], p[2], c.sinks, c.kv_b.w, c.kv_b.scales, c.kv_b.biases, c.gate };
    const out = try l.launch(g, &out_kernel, &args, at, &.{ .{ "NSG", nsg }, .{ "MAX_SPLITS", max_splits } }, 1, .{.{ &.{ r, h * value }, .bfloat16 }});
    return out[0];
}

var row_kernel: l.Kernel = .{
    .name = "hy41tp_kv_row",
    .inputs = &.{ "x", "w", "rot", "eps" },
    .outputs = &.{"out"},
    .body = @embedFile("kernels/kv_row.metal"),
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
    const out = try l.launch(g, &row_kernel, &.{ x, norm, angles, try g.fromSlice(f32, &.{eps}, &.{1}) }, .{ .grid = .{ sh[0] * 32, 1, 1 }, .group = 32 }, &.{}, 1, .{.{ sh, .bfloat16 }});
    return out[0];
}

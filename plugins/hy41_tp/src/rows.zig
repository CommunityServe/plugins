//! What all layers of a forward know of its rows: whose they are, where they stand, and how their rotary keys turn. The rows of all users go
//! through the layers as one matrix, each user's behind those of the one before it.

const std = @import("std");
const kit = @import("mlx_serve");
const fast = @import("fast/fast.zig");
const forms = @import("forms.zig");
const config = @import("../config.zig");
const Config = config.Config;

const mlx = kit.mlx;
const A = mlx.mlx_array;
const Graph = kit.mlx_ops.Graph;
const Ctx = kit.bases.block.Ctx;
const shape = kit.mlx_ops.shape;

pub const Token = fast.indexer.Token;

/// Only a single user's prompt. Both halves remember the full pass length.
pub const Prompt = struct {
    rows: usize,
    rank: u32,

    pub fn of(mode: kit.abi.plugin.Mode, users: usize, counts: []const u32, rows: usize, rank: u32) ?Prompt {
        if (mode != .prefill or users != 1 or counts.len != 0) return null;
        return .{ .rows = rows, .rank = rank };
    }

    pub fn wholeRank(p: Prompt, rows: usize) ?u32 {
        return if (p.rows == rows) p.rank else null;
    }
};

test "hy41_tp reading: only an unsplit single prompt can sort, never rounds or riding rows" {
    const t = std.testing;
    const pass = Prompt.of(.prefill, 1, &.{}, 384, 1).?;
    try t.expectEqual(1, pass.wholeRank(384).?);
    try t.expectEqual(null, pass.wholeRank(192));
    try t.expectEqual(null, pass.wholeRank(1));
    try t.expectEqual(null, Prompt.of(.prefill, 1, &.{192}, 192, 0));
    try t.expectEqual(null, Prompt.of(.prefill, 2, &.{}, 192, 0));
    for ([_]kit.abi.plugin.Mode{ .batched_rows, .verify, .decode }) |mode|
        try t.expectEqual(null, Prompt.of(mode, 1, &.{}, 192, 0));
}

pub const Rows = struct {
    tokens: []const Token,
    users: usize,
    /// A prompt and a small round can both be as wide as a large group.
    large: bool = false,
    prompt: ?Prompt = null,
    /// Where each user's rows start, and the end of the last one's.
    starts: []const u32,
    /// F32 `[rows, rotary]`, the cosines, then the sines: at each row's token on an indexed layer, at its group's first token there, and at
    /// its token on a window layer.
    indexed: A,
    group: A,
    window: A,

    /// `by` is what `turns` gives, `counts` the rows of each user where they are unlike. The arrays are `g`'s, the rest its allocator's.
    pub fn init(g: *Graph, by: A, c: *const Ctx, counts: []const u32) !Rows {
        const users: usize = @intCast(c.slots);
        const starts = try g.a.alloc(u32, users + 1);
        errdefer g.a.free(starts);
        starts[0] = 0;
        for (starts[0..users], starts[1..], 0..) |from, *to, u| to.* = from + if (counts.len > 0) counts[u] else @as(u32, @intCast(c.rows));
        const n = starts[users];
        const tokens = try g.a.alloc(Token, n);
        errdefer g.a.free(tokens);
        for (c.positions[0..users], starts[0..users], starts[1..], 0..) |at, from, to, u| for (tokens[from..to], 0..) |*t, i| {
            t.* = .{ .user = @intCast(u), .at = at + @as(u32, @intCast(i)) };
        };
        const places = try g.a.alloc(f32, 3 * n);
        defer g.a.free(places);
        for (tokens, 0..) |t, i| {
            places[i] = @floatFromInt(t.at);
            places[n + i] = @floatFromInt(t.at / config.pool * config.pool);
            places[2 * n + i] = places[i];
        }
        const angles = try g.mul(try g.fromSlice(f32, places, &.{ 3, @intCast(n), 1 }), by);
        const both = try g.concat(&.{ try g.cos(angles), try g.sin(angles) }, 2);
        var sets: [3]A = undefined;
        for (&sets, 0..) |*s, i| s.* = try g.reshape(try g.sliceAxis(both, 0, @intCast(i), @intCast(i + 1)), &.{ @intCast(n), -1 });
        return .{ .tokens = tokens, .users = users, .large = c.mode == .batched_rows and forms.large(users), .starts = starts, .indexed = sets[0], .group = sets[1], .window = sets[2] };
    }

    pub fn deinit(r: *const Rows, g: *Graph) void {
        g.a.free(r.tokens);
        g.a.free(r.starts);
    }

    /// Where these rows stand among `[users, each]` that hold as many for all, i32 `[rows]`.
    pub fn within(r: *const Rows, g: *Graph, each: c_int) !A {
        const at = try g.a.alloc(i32, r.tokens.len);
        defer g.a.free(at);
        for (at, r.tokens, 0..) |*o, t, i| o.* = @as(i32, @intCast(t.user)) * each + @as(i32, @intCast(i - r.starts[t.user]));
        return g.fromSlice(i32, at, &.{@intCast(at.len)});
    }

    /// How many `part`s they make.
    pub fn parts(r: *const Rows) usize {
        return (r.users + most - 1) / most;
    }

    /// The `i`th so many users, as a kernel that reads their caches takes them in one call.
    pub fn part(r: *const Rows, i: usize) Part {
        const first = i * most;
        const end = @min(first + most, r.users);
        return .{ .first = first, .last = end, .from = r.starts[first], .to = r.starts[end] };
    }

    /// `tokens`, but each user counted from the first of its `part`. The caller frees them.
    pub fn seated(r: *const Rows, g: *Graph) ![]Token {
        const out = try g.a.dupe(Token, r.tokens);
        for (out) |*t| t.user %= most;
        return out;
    }

    /// How many of them are user `u`'s.
    pub fn count(r: *const Rows, u: usize) u32 {
        return r.starts[u + 1] - r.starts[u];
    }

    /// The last row alone, of one user's. It lives no longer than `r`.
    pub fn last(r: *const Rows, g: *Graph) !Rows {
        return .{
            .tokens = r.tokens[r.tokens.len - 1 ..],
            .users = 1,
            .starts = &.{ 0, 1 },
            .indexed = try lastOf(g, r.indexed),
            .group = try lastOf(g, r.group),
            .window = try lastOf(g, r.window),
        };
    }

    /// The first `counts[u]` rows of each user. The slices are `g`'s allocator's.
    pub fn leading(r: *const Rows, g: *Graph, counts: []const u32) !Rows {
        const starts = try g.a.alloc(u32, r.users + 1);
        errdefer g.a.free(starts);
        starts[0] = 0;
        for (starts[0..r.users], starts[1..], counts) |from, *to, n| to.* = from + n;
        const tokens = try g.a.alloc(Token, starts[r.users]);
        errdefer g.a.free(tokens);
        for (counts, r.starts[0..r.users], starts[0..r.users]) |n, from, to| @memcpy(tokens[to..][0..n], r.tokens[from..][0..n]);
        return .{
            .tokens = tokens,
            .users = r.users,
            .large = r.large,
            .starts = starts,
            .indexed = try r.leadingOf(g, r.indexed, 0, counts),
            .group = try r.leadingOf(g, r.group, 0, counts),
            .window = try r.leadingOf(g, r.window, 0, counts),
        };
    }

    /// Those rows of `x`, which has these along `axis`.
    pub fn leadingOf(r: *const Rows, g: *Graph, x: A, axis: usize, counts: []const u32) !A {
        const each = try g.a.alloc(A, r.users);
        defer g.a.free(each);
        for (each, counts, r.starts[0..r.users]) |*o, n, from| o.* = try g.sliceAxis(x, axis, @intCast(from), @intCast(from + n));
        return if (each.len == 1) each[0] else g.concat(each, @intCast(axis));
    }

    /// The rows of user `u` in `x` `[rows, ..]`.
    pub fn of(r: *const Rows, g: *Graph, x: A, u: usize) !A {
        return g.sliceAxis(x, 0, @intCast(r.starts[u]), @intCast(r.starts[u + 1]));
    }
};

const most = fast.attn.max_users;

/// The users `first` to `last` of a forward, and their rows `from` to `to`.
pub const Part = struct {
    first: usize,
    last: usize,
    from: usize,
    to: usize,

    /// Its rows of `x` `[rows, ..]`.
    pub fn of(p: Part, g: *Graph, x: A) !A {
        return g.sliceAxis(x, 0, @intCast(p.from), @intCast(p.to));
    }
};

/// `x`'s last row.
pub fn lastOf(g: *Graph, x: A) !A {
    return g.sliceAxis(x, 0, shape(x)[0] - 1, shape(x)[0]);
}

/// What a token's place is multiplied by for its angles, `[3, 1, rotary / 2]`: on an indexed layer twice, on a window layer.
pub fn turns(g: *Graph, c: *const Config) !A {
    const n = c.qk_rope_head_dim / 2;
    const out = try g.a.alloc(f32, 3 * n);
    defer g.a.free(out);
    const p = &c.rope_parameters;
    for ([_]f32{ p.deepseek_sparse_attention.rope_theta, p.deepseek_sparse_attention.rope_theta, p.sliding_attention.rope_theta }, 0..) |theta, k| for (out[k * n ..][0..n], 0..) |*x, i| {
        // Rounded where the reference rounds: far into a context a last bit here is a visible angle.
        const power: f32 = @floatCast(std.math.pow(f64, theta, @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n))));
        x.* = 1 / power;
    };
    return g.fromSlice(f32, out, &.{ 3, 1, @intCast(n) });
}

/// `x` `[.., rows, width]` with its last columns, as many as `angles` `[rows, rotary]` has, turned in pairs of neighbours.
pub fn turned(g: *Graph, x: A, angles: A) !A {
    const last = shape(x).len - 1;
    const width = shape(x)[last];
    const n = shape(angles)[1];
    const half = @divExact(n, 2);
    const cos = try g.sliceAxis(angles, 1, 0, half);
    const sin = try g.sliceAxis(angles, 1, half, n);
    const wide = try g.astype(try g.sliceAxis(x, last, width - n, width), .float32);
    var pairs: [6]c_int = undefined;
    @memcpy(pairs[0..last], shape(x)[0..last]);
    pairs[last] = half;
    pairs[last + 1] = 2;
    const both = try g.reshape(wide, pairs[0 .. last + 2]);
    const a = try g.reshape(try g.sliceAxis(both, last + 1, 0, 1), pairs[0 .. last + 1]);
    const b = try g.reshape(try g.sliceAxis(both, last + 1, 1, 2), pairs[0 .. last + 1]);
    const p = try g.sub(try g.mul(a, cos), try g.mul(b, sin));
    const q = try g.add(try g.mul(a, sin), try g.mul(b, cos));
    const axis: c_int = @intCast(last + 1);
    const done = try g.concat(&.{ try g.expandDims(p, axis), try g.expandDims(q, axis) }, axis);
    const tail = try g.astype(try g.reshape(done, shape(wide)), kit.mlx_ops.dtype(x));
    return if (width == n) tail else g.concat(&.{ try g.sliceAxis(x, last, 0, width - n), tail }, @intCast(last));
}

/// Gives the GPU those of `xs` that are there, then `last`, in one call.
pub fn handOver(g: *Graph, xs: []const A, last: A) !void {
    const there = try g.a.alloc(A, xs.len + 1);
    defer g.a.free(there);
    var n: usize = 0;
    for (xs) |x| if (x.ctx != null) {
        there[n] = x;
        n += 1;
    };
    if (last.ctx != null) {
        there[n] = last;
        n += 1;
    }
    if (n > 0) try kit.mlx_ops.asyncMany(there[0..n]);
}

/// `x`, computed once `first` are.
pub fn after(g: *Graph, x: A, first: []const A) !A {
    return tied(g, &.{x}, first);
}

/// `x`, whose readers also wait for `other`. MLX encodes `other` right behind what makes `x`, so the two run side by side.
pub fn beside(g: *Graph, x: A, other: A) !A {
    return tied(g, &.{ other, x }, &.{});
}

/// `x`, which came over the link, as an array of the stream that makes `own`, computed once `first` is. The GPU waits for the CPU by a fast
/// fence where both are submitted together, by a shared event where the GPU's part comes in a later call: this is the GPU's part.
pub fn landed(g: *Graph, x: A, own: A, first: A) !A {
    return landedBehind(g, x, own, &.{first});
}

/// `landed`, once all of `first` are: the GPU makes them before it waits.
pub fn landedBehind(g: *Graph, x: A, own: A, first: []const A) !A {
    return tied(g, &.{ own, x }, first);
}

/// `x`, the ranks' sum, on its way from now on. The GPU waits for it only where the first launch that reads the result begins, so what is handed
/// over before that runs in the meantime: a CPU queue of its own takes it from the link's, on which later sums may already wait. From
/// `dsv41_tp`'s `halfHop`.
pub fn hop(g: *Graph, x: A) !A {
    try kit.mlx_ops.asyncMany(&.{x});
    if (relay == null) {
        const cpu = mlx.mlx_device_new_type(.cpu, 0);
        defer _ = mlx.mlx_device_free(cpu);
        const s = mlx.mlx_stream_new_device(cpu);
        if (s.ctx == null) return error.NoStream;
        relay = s;
    }
    const dt = kit.mlx_ops.dtype(x);
    std.debug.assert(dt == .bfloat16 or dt == .float32);
    var bits = Graph.init(g.a, relay.?);
    defer bits.deinit();
    return g.call(mlx.mlx_view, .{ try bits.call(mlx.mlx_view, .{ x, @as(kit.mlx_ops.Dtype, if (dt == .bfloat16) .uint16 else .uint32) }), dt });
}

/// Made at the first use of a thread, for as long as it runs.
threadlocal var relay: ?mlx.mlx_stream = null;

/// Each of `xs`, computed once all of them and `first` are.
pub fn together(g: *Graph, xs: []A, first: []const A) !void {
    const out = try ties(xs, first);
    defer _ = mlx.mlx_vector_array_free(out);
    for (xs, 0..) |*x, i| x.* = try g.call(mlx.mlx_vector_array_get, .{ out, i });
}

/// The last of `xs`, computed once `first` are.
fn tied(g: *Graph, xs: []const A, first: []const A) !A {
    const out = try ties(xs, first);
    defer _ = mlx.mlx_vector_array_free(out);
    return g.call(mlx.mlx_vector_array_get, .{ out, xs.len - 1 });
}

/// MLX runs this on the stream of the first of `xs`. The caller frees it.
fn ties(xs: []const A, first: []const A) !mlx.mlx_vector_array {
    const all = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
    defer _ = mlx.mlx_vector_array_free(all);
    const deps = mlx.mlx_vector_array_new_data(first.ptr, first.len);
    defer _ = mlx.mlx_vector_array_free(deps);
    var out = mlx.mlx_vector_array_new();
    errdefer _ = mlx.mlx_vector_array_free(out);
    try mlx.check(mlx.mlx_depends(&out, all, deps));
    return out;
}

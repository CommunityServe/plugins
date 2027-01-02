//! `attend` and `kvRows` at the release's widths against a float64 result from the same numbers.

const std = @import("std");
const attn = @import("attn.zig");
const key_rows = @import("keys.zig");
const l = @import("launch.zig");
const small_wide = @import("small_wide.zig");
const tk = @import("testkit.zig");
const trials = @import("trials.zig");
const forms = @import("../forms.zig");

const t = std.testing;
const per_head = attn.key + attn.value;

/// Random inputs of one call. A user's KV holds `tokens` rows.
const Inputs = struct {
    host: tk.Host,
    heads: usize,
    tokens: usize,
    q: []f32,
    angles: []f32,
    gate: []f32,
    sinks: []f32,
    kv_b: tk.Matrix,
    kv: [][]f32,
    rows: []attn.Row,
    picks: []i32 = &.{},

    fn init(heads: usize, users: usize, per_user: usize, tokens: usize) !Inputs {
        var x: Inputs = undefined;
        x = .{ .host = .init(heads * 1000 + users * per_user), .heads = heads, .tokens = tokens, .q = undefined, .angles = undefined, .gate = undefined, .sinks = undefined, .kv_b = undefined, .kv = undefined, .rows = undefined };
        const n = users * per_user;
        x.q = try x.host.normal(n * heads * attn.value, 1);
        x.angles = try x.host.angles(n);
        x.gate = try x.host.normal(n * heads * attn.value, 2);
        x.sinks = try x.host.normal(heads, 1);
        for (x.sinks) |*s| s.* += 5;
        x.kv_b = try x.host.matrix(heads * per_head, attn.latent, 8, 0.05);
        x.kv = try x.host.alloc([]f32, users);
        for (x.kv) |*k| k.* = try x.host.normal(tokens * attn.row_width, 1);
        x.rows = try x.host.alloc(attn.Row, n);
        return x;
    }

    /// Window rows: each user's newest `count` tokens in a ring, a row further on for each of its rows. The first user's third row begins in the next
    /// of `attn.shared`'s tiles.
    fn window(heads: usize, users: usize, per_user: usize, count: usize) !Inputs {
        const x = try init(heads, users, per_user, 520);
        for (x.rows, 0..) |*r, i| r.* = .{ .user = @intCast(i / per_user), .first = @intCast((17 * (i / per_user) + 100 + i % per_user) % 520), .count = @intCast(count), .cap = 520, .token = @intCast(17 * (i / per_user) + 126 + i % per_user) };
        return x;
    }

    /// Indexed rows: the own group's tokens up to the row, and 511 groups spread over the tokens before it. Every third row has 40 fewer.
    fn indexed(heads: usize, users: usize, per_user: usize, tokens: usize) !Inputs {
        var x = try init(heads, users, per_user, tokens);
        x.picks = try x.host.alloc(i32, x.rows.len * 511);
        for (x.rows, 0..) |*r, i| {
            const at = tokens - 8 + i % per_user % 8;
            r.* = .{ .user = @intCast(i / per_user), .first = @intCast(at / 4 * 4), .count = @intCast(at % 4 + 1), .cap = @intCast(tokens) };
            for (x.picks[i * 511 ..][0..511], 0..) |*p, j| p.* = if (i % 3 == 2 and j >= 471) -1 else @intCast(j * (at / 4) / 511);
        }
        return x;
    }

    /// An indexed layer's row before it picks groups: it reads all `count` tokens.
    fn whole(heads: usize, count: usize) !Inputs {
        const x = try init(heads, 1, 1, attn.budget);
        x.rows[0] = .{ .user = 0, .first = 0, .count = @intCast(count), .cap = attn.budget };
        return x;
    }

    /// The rows of drafters' blocks: a user's KV is what each reads, up to its own row, with the block's rows as the last ones.
    fn block(heads: usize, users: usize, per_user: usize, before: usize) !Inputs {
        const x = try init(heads, users, per_user, before + per_user);
        for (x.rows, 0..) |*r, i| r.* = .{ .user = @intCast(i / per_user), .first = 0, .count = @intCast(before + i % per_user + 1), .cap = @intCast(x.tokens) };
        return x;
    }

    /// The call of `block`'s rows with the blocks' KV rows apart from what was before them. `rows` is as long as `x.rows`.
    fn blockCall(x: *const Inputs, g: *l.Graph, arrays: []l.Array, rows: []attn.Row) !attn.Call {
        var c = try x.call(g, arrays);
        const per = x.rows.len / x.kv.len;
        const before: c_int = @intCast(x.tokens - per);
        var own: [attn.max_users]l.Array = undefined;
        for (arrays, own[0..arrays.len]) |*a, *o| {
            const all = try g.reshape(a.*, &.{ -1, attn.row_width });
            o.* = try g.sliceAxis(all, 0, before, @intCast(x.tokens));
            a.* = try g.sliceAxis(all, 0, 0, before);
        }
        for (rows, x.rows) |*r, own_row| r.* = .{ .user = own_row.user, .first = 0, .count = @intCast(before), .cap = @intCast(before) };
        c.rows = rows;
        c.own = try g.concat(own[0..arrays.len], 0);
        return c;
    }

    fn deinit(x: *Inputs) void {
        x.host.deinit();
    }

    fn call(x: *const Inputs, g: *l.Graph, arrays: []l.Array) !attn.Call {
        const n: c_int = @intCast(x.rows.len);
        const h: c_int = @intCast(x.heads);
        for (arrays, x.kv) |*a, k| a.* = try tk.bf16Array(g, k, &.{ 1, 1, @intCast(x.tokens), attn.row_width });
        return .{
            .q = try tk.bf16Array(g, x.q, &.{ n, h * attn.value }),
            .angles = try g.fromSlice(f32, x.angles, &.{ n, attn.rotary }),
            .kv_b = try x.kv_b.arrays(g, &.{h * per_head}),
            .kv = arrays,
            .large = forms.large(arrays.len),
            .rows = x.rows,
            .picks = if (x.picks.len > 0) try g.fromSlice(i32, x.picks, &.{ n, @divExact(@as(c_int, @intCast(x.picks.len)), n) }) else null,
            .sinks = try g.fromSlice(f32, x.sinks, &.{h}),
            .gate = try tk.bf16Array(g, x.gate, &.{ n, h * attn.value }),
        };
    }

    /// The tokens row `r` reads.
    fn tokensOf(x: *Inputs, r: usize) ![]usize {
        var ids: std.ArrayList(usize) = .empty;
        const a = x.host.arena.allocator();
        const w = x.rows[r];
        for (0..w.count) |i| try ids.append(a, (w.first + i) % w.cap);
        const per = x.picks.len / x.rows.len;
        for (x.picks[r * per ..][0..per]) |p| if (p >= 0) for (0..attn.group) |i| try ids.append(a, @as(usize, @intCast(p)) * attn.group + i);
        return ids.items;
    }

    fn query(x: *const Inputs, r: usize, h: usize, i: usize) f64 {
        return x.q[(r * x.heads + h) * attn.value + i];
    }

    /// The head's query in the latent space, then its rotated part.
    fn absorbed(x: *const Inputs, r: usize, h: usize) [attn.row_width]f64 {
        var out: [attn.row_width]f64 = @splat(0);
        for (0..attn.key) |i| for (out[0..attn.latent], 0..) |*o, j| {
            o.* += x.query(r, h, i) * x.kv_b.at(h * per_head + i, j);
        };
        for (0..attn.rotary / 2) |p| {
            const a = x.query(r, h, attn.key + 2 * p);
            const b = x.query(r, h, attn.key + 2 * p + 1);
            const c: f64 = x.angles[r * attn.rotary + p];
            const s: f64 = x.angles[r * attn.rotary + attn.rotary / 2 + p];
            out[attn.latent + 2 * p] = a * c - b * s;
            out[attn.latent + 2 * p + 1] = b * c + a * s;
        }
        return out;
    }

    /// Softmax weights of `scores` with the sink among them, whose own weight goes to no value.
    fn soften(scores: []f64, sink: f64) void {
        var top = sink;
        for (scores) |s| top = @max(top, s);
        var sum = @exp(sink - top);
        for (scores) |*s| {
            s.* = @exp(s.* - top);
            sum += s.*;
        }
        for (scores) |*s| s.* /= sum;
    }

    /// Head `h` of row `r`: scores and one weighted row in the latent space, the values made from that row.
    fn want(x: *Inputs, r: usize, h: usize) ![attn.value]f64 {
        const kv = x.kv[x.rows[r].user];
        const q = x.absorbed(r, h);
        const ids = try x.tokensOf(r);
        const p = try x.host.alloc(f64, ids.len);
        for (p, ids) |*s, id| {
            s.* = 0;
            for (q, kv[id * attn.row_width ..][0..attn.row_width]) |a, b| s.* += a * b;
            s.* /= 16;
        }
        soften(p, x.sinks[h]);
        var z: [attn.latent]f64 = @splat(0);
        for (p, ids) |w, id| for (&z, kv[id * attn.row_width ..][0..attn.latent]) |*o, v| {
            o.* += w * v;
        };
        var out: [attn.value]f64 = @splat(0);
        for (&out, 0..) |*o, v| {
            for (z, 0..) |a, j| o.* += a * x.kv_b.at(h * per_head + attn.key + v, j);
            o.* /= 1 + @exp(-@as(f64, x.gate[(r * x.heads + h) * attn.value + v]));
        }
        return out;
    }

    /// The same as the model states it: a key and 256 values made from every token's row.
    fn stated(x: *Inputs, r: usize, h: usize) ![attn.value]f64 {
        const kv = x.kv[x.rows[r].user];
        const q = x.absorbed(r, h);
        const ids = try x.tokensOf(r);
        const p = try x.host.alloc(f64, ids.len);
        for (p, ids) |*s, id| {
            const row = kv[id * attn.row_width ..][0..attn.row_width];
            s.* = 0;
            for (0..attn.key) |i| {
                var k: f64 = 0;
                for (row[0..attn.latent], 0..) |v, j| k += v * x.kv_b.at(h * per_head + i, j);
                s.* += x.query(r, h, i) * k;
            }
            for (q[attn.latent..], row[attn.latent..]) |a, b| s.* += a * b;
            s.* /= 16;
        }
        soften(p, x.sinks[h]);
        var out: [attn.value]f64 = @splat(0);
        for (&out, 0..) |*o, v| {
            for (p, ids) |w, id| {
                var y: f64 = 0;
                for (kv[id * attn.row_width ..][0..attn.latent], 0..) |a, j| y += a * x.kv_b.at(h * per_head + attn.key + v, j);
                o.* += w * y;
            }
            o.* /= 1 + @exp(-@as(f64, x.gate[(r * x.heads + h) * attn.value + v]));
        }
        return out;
    }
};

test "hy41_tp attention: one summed latent row gives the values the model makes from every token's own" {
    var x = try Inputs.window(16, 1, 2, 9);
    defer x.deinit();
    for (0..2) |r| {
        const a = try x.want(r, 5 * r);
        const b = try x.stated(r, 5 * r);
        for (a, b) |u, v| try t.expectApproxEqAbs(v, u, 1e-9);
    }
}

test "hy41_tp attention: the splits hold every key at every row count, and a draft's rows are cut as one row is" {
    for ([_]usize{ 1, 8, 9, 128 }) |rows| for ([_]usize{ 1, 63, 64, 65, 512, 2045, 2048 }) |keys| {
        const c = attn.cut(rows, keys);
        try t.expect(c.chunk * c.splits >= keys and c.chunk * (c.splits - 1) < keys and c.splits <= 32);
        try t.expectEqual(1, attn.cut(rows + attn.decode_rows, keys).splits);
        if (rows <= 8) try t.expectEqual(attn.cut(1, keys), c);
    };
}

test "hy41_tp attention: fewer splits are the best of those timed, hold every key, and few rows keep today's" {
    // Rows of a round, threadgroups a row and split, keys, splits.
    for ([_][4]usize{ .{ 98, 2, 512, 1 }, .{ 56, 2, 512, 2 }, .{ 28, 2, 512, 4 }, .{ 98, 1, 2048, 2 }, .{ 28, 1, 2048, 4 }, .{ 256, 1, 2048, 2 }, .{ 98, 2, 200, 1 }, .{ 28, 2, 200, 2 } }) |x| {
        const c = attn.fewer(x[0], x[1], attn.cut(9, x[2]));
        try t.expectEqual(attn.Cut{ .chunk = 128, .splits = @intCast(x[3]), .simdgroups = 4 }, c);
    }
    for (1..28) |rows| try t.expectEqual(attn.cut(rows, 512), attn.fewer(rows, 2, attn.cut(rows, 512)));
}

test "hy41_tp gpu attention: fewer splits stay as near to float64, and have today's words where only the simdgroups are fewer" {
    try tk.needNax();
    // Heads, users, rows of each, keys (0: picks), rows beside the call, splits, whether the words are today's.
    const Shape = struct { h: usize, users: usize, per: usize, count: usize, beside: usize, splits: c_int, same: bool };
    for ([_]Shape{
        .{ .h = 32, .users = 14, .per = 2, .count = 512, .beside = 0, .splits = 4, .same = true },
        .{ .h = 32, .users = 14, .per = 4, .count = 512, .beside = 0, .splits = 2, .same = false },
        .{ .h = 32, .users = 16, .per = 4, .count = 512, .beside = 48, .splits = 1, .same = false },
        .{ .h = 32, .users = 16, .per = 8, .count = 129, .beside = 100, .splits = 1, .same = false },
        .{ .h = 16, .users = 14, .per = 2, .count = 0, .beside = 0, .splits = 4, .same = false },
        .{ .h = 16, .users = 16, .per = 4, .count = 0, .beside = 48, .splits = 2, .same = false },
        // Four splits at 27 rows, one user, a call past 128 rows.
        .{ .h = 32, .users = 9, .per = 3, .count = 512, .beside = 0, .splits = 4, .same = true },
        .{ .h = 32, .users = 1, .per = 40, .count = 512, .beside = 0, .splits = 4, .same = true },
        .{ .h = 32, .users = 13, .per = 10, .count = 512, .beside = 0, .splits = 1, .same = true },
    }) |s| {
        errdefer std.debug.print("{any}\n", .{s});
        var x = if (s.count == 0) try Inputs.indexed(s.h, s.users, s.per, 4096) else try Inputs.window(s.h, s.users, s.per, s.count);
        defer x.deinit();
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        var kv: [attn.max_users]l.Array = undefined;
        var c = try x.call(&g, kv[0..s.users]);
        c.round = if (s.beside > 0) x.rows.len + s.beside else 0;
        var plain = c;
        plain.large = false;
        const today = try wordsOf(&g, &plain);
        const Seen = struct {
            var splits: c_int = 0;
            fn read(gg: *l.Graph, cc: *const attn.Call, q: l.Array, r: c_int, h: c_int) anyerror![3]l.Array {
                const out = try attn.partials(gg, cc, q, r, h);
                splits = @import("mlx_serve").mlx_ops.shape(out[1])[2];
                return out;
            }
        };
        const got = try readBy(&g, &c, &Seen.read);
        try t.expectEqual(s.splits, Seen.splits);
        try t.expectEqual(s.same, std.mem.eql(u16, today, got));
        try expectNear(&x, &g, &.{ 0, x.rows.len - 1 }, (try attn.attend(&g, &c)) orelse return error.Declined);
    }
}

test "hy41_tp gpu attention: attn_out on lanes has the words of attn_out, from codes and from BF16 rows, and serves several users' calls of 1, 2, 4 and 16 splits" {
    try tk.needNax();
    const saved = forms.probe;
    defer forms.probe = saved;
    // Heads, users, rows of each, keys (0: picks), whether the lanes serve it.
    const Shape = struct { h: usize, users: usize, per: usize, count: usize, serves: bool = true };
    for ([_]Shape{
        .{ .h = 32, .users = 16, .per = 1, .count = 512 },
        .{ .h = 32, .users = 3, .per = 3, .count = 100, .serves = false },
        .{ .h = 32, .users = 9, .per = 1, .count = 100 },
        .{ .h = 32, .users = 14, .per = 4, .count = 200 },
        .{ .h = 32, .users = 16, .per = 8, .count = 512 },
        .{ .h = 16, .users = 16, .per = 4, .count = 0 },
        .{ .h = 32, .users = 14, .per = 2, .count = 300, .serves = false },
        .{ .h = 32, .users = 2, .per = 4, .count = 512 },
        .{ .h = 32, .users = 1, .per = 16, .count = 512, .serves = false },
        .{ .h = 32, .users = 13, .per = 10, .count = 512, .serves = false },
    }) |s| {
        errdefer std.debug.print("{any}\n", .{s});
        var x = if (s.count == 0) try Inputs.indexed(s.h, s.users, s.per, 4096) else try Inputs.window(s.h, s.users, s.per, s.count);
        defer x.deinit();
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        var kv: [attn.max_users]l.Array = undefined;
        const coded = try x.call(&g, kv[0..s.users]);
        // Feed identical partials to the long and short output kernels.
        const Plain = struct {
            fn read(gg: *l.Graph, cc: *const attn.Call, q: l.Array, r: c_int, h: c_int) anyerror![3]l.Array {
                var base = cc.*;
                base.large = false;
                return attn.partials(gg, &base, q, r, h);
            }
        };
        for ([_]bool{ false, true }) |bf16| {
            errdefer std.debug.print("BF16 rows: {}\n", .{bf16});
            var c = coded;
            if (bf16) c.kv_b = .{ .w = try g.contiguous(try small_wide.numbers(&g, coded.kv_b)), .scales = .{}, .biases = .{} };
            const k = if (bf16) &attn.out_lanes_bf.kernel else &attn.out_lanes_kernel;
            var plain = c;
            plain.large = false;
            forms.probe = .{ .old = .lanes };
            const today = try wordsOf(&g, &plain);
            try t.expectEqual(0, forms.probe.lanes);
            forms.probe = .{};
            try t.expectEqualSlices(u16, today, try readBy(&g, &c, &Plain.read));
            try t.expectEqual(@as(usize, @intFromBool(s.serves)), forms.probe.lanes);
            // The faults: the sink has no share; two values of each four change places in the sums of 64, or only the last 64 count.
            const own = k.*;
            defer k.* = own;
            k.* = try x.host.faulty(&own, "float total = metal::precise::exp(sink[h] - M);", "float total = 0.0f;");
            try t.expectEqual(!s.serves, std.mem.eql(u16, today, try readBy(&g, &c, &Plain.read)));
            k.* = if (bf16) try x.host.faulty(&own, "C[e] += P[e];", "C[e] = P[e];") else try x.host.faulty(&own, "acc += float(v[3]);", "acc += float(v[2]);");
            try t.expectEqual(!s.serves, std.mem.eql(u16, today, try readBy(&g, &c, &Plain.read)));
        }
    }
}

test "hy41_tp gpu attention: the KV's rows by 256 threads each have the words of 32, at 2 to 8 rows and larger groups of 17 to 384" {
    try tk.needNax();
    const saved = forms.probe;
    defer forms.probe = saved;
    var host = tk.Host.init(78);
    defer host.deinit();
    const k = &attn.row_wide_kernel;
    for ([_]c_int{ 2, 8, 9, 16, 17, 28, 98, 384, 385 }) |rows| {
        errdefer std.debug.print("{d} rows\n", .{rows});
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const n: usize = @intCast(rows);
        const x = try tk.bf16Array(&g, try host.normal(n * attn.row_width, 3), &.{ rows, attn.row_width });
        const norm = try g.fromSlice(f32, try host.normal(attn.latent, 1), &.{attn.latent});
        const angles = try g.fromSlice(f32, try host.angles(n), &.{ rows, attn.rotary });
        const Kept = struct {
            fn words(gg: *l.Graph, a: [3]l.Array, users: usize) ![]const u16 {
                return tk.words(gg, (try attn.kvRows(gg, a[0], a[1], a[2], 1e-5, forms.large(users))) orelse return error.Declined);
            }
        };
        const args = .{ x, norm, angles };
        forms.probe = .{ .old = .kv };
        const today = try Kept.words(&g, args, 1);
        try t.expectEqual(0, forms.probe.kv);
        forms.probe = .{};
        const serves = rows <= 8 or (rows > 16 and rows <= 384);
        try t.expectEqualSlices(u16, today, try Kept.words(&g, args, 16));
        try t.expectEqual(@as(usize, @intFromBool(serves)), forms.probe.kv);
        for ([_][2][]const u8{ .{ "scale[1] * (v[1] * norm)", "scale[1] * v[1]" }, .{ "sn = rr[ROT / 2 + lane]", "sn = rr[lane]" } }) |f| {
            const own = k.*;
            defer k.* = own;
            k.* = try host.faulty(&own, f[0], f[1]);
            try t.expectEqual(!serves, std.mem.eql(u16, today, try Kept.words(&g, args, 16)));
            for ([_]usize{ 1, 4 }) |users| try t.expectEqual(rows > 8, std.mem.eql(u16, today, try Kept.words(&g, args, users)));
        }
    }
}

test "hy41_tp attention: a call it does not serve is declined by name" {
    var x = try Inputs.window(16, 2, 1, 4);
    defer x.deinit();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    var kv: [2]l.Array = undefined;
    const good = try x.call(&g, &kv);
    const reason = attn.refusal(g.s, &good);
    try t.expect(reason == null or reason == .no_matrix_unit);
    var c = good;
    c.sinks = try g.fromSlice(f32, x.sinks[0..8], &.{8});
    try t.expectEqual(.heads, attn.refusal(g.s, &c));
    c = good;
    c.kv = &.{};
    try t.expectEqual(.users, attn.refusal(g.s, &c));
    c = good;
    c.q = try g.astype(good.q, .float32);
    try t.expectEqual(.formats, attn.refusal(g.s, &c));
    c = good;
    c.kv_b.w = try g.reshape(good.kv_b.w, &.{ 2 * 16 * per_head, 64 });
    try t.expectEqual(.formats, attn.refusal(g.s, &c));
    c = good;
    var rows = [_]attn.Row{ x.rows[0], x.rows[1] };
    c.rows = &rows;
    rows[1].cap = 521;
    try t.expectEqual(.reads, attn.refusal(g.s, &c));
    rows[1] = x.rows[1];
    rows[1].user = 2;
    try t.expectEqual(.reads, attn.refusal(g.s, &c));
    const many: [attn.max_rows + 1]attn.Row = @splat(x.rows[0]);
    c.rows = &many;
    try t.expectEqual(.rows, attn.refusal(g.s, &c));
}

test "hy41_tp attention: blocks that are too long, or whose rows read different tokens, are declined by name" {
    var x = try Inputs.block(16, 2, 8, 4);
    defer x.deinit();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    var kv: [2]l.Array = undefined;
    var rows: [16]attn.Row = undefined;
    var c = try x.blockCall(&g, &kv, &rows);
    const reason = attn.refusal(g.s, &c);
    try t.expect(reason == null or reason == .no_matrix_unit);
    rows[9].count = 3;
    try t.expectEqual(.reads, attn.refusal(g.s, &c));
    rows[9] = rows[8];
    rows[8].user = 0;
    try t.expectEqual(.reads, attn.refusal(g.s, &c));
    rows[8] = rows[9];
    c.own = kv[0];
    try t.expectEqual(.formats, attn.refusal(g.s, &c));
}

/// Rows of up to this distance pass: a query and a summed row are rounded to BF16 on the way, the result once more.
const near = 0.008;

fn check(x: *Inputs, rows: []const usize) !void {
    return checkBy(x, rows, &attn.partials);
}

fn checkBy(x: *Inputs, rows: []const usize, read: *const attn.Read) !void {
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    var kv: [attn.max_users]l.Array = undefined;
    const c = try x.call(&g, kv[0..x.kv.len]);
    return expectNear(x, &g, rows, (try attn.attendBy(&g, &c, read)) orelse return error.Declined);
}

fn expectNear(x: *Inputs, g: *l.Graph, rows: []const usize, out: l.Array) !void {
    const got = try tk.words(g, out);
    var worst: f64 = 0;
    for (rows) |r| for (0..x.heads) |h| {
        const w = try x.want(r, h);
        worst = @max(worst, tk.distance(got[(r * x.heads + h) * attn.value ..][0..attn.value], &w));
    };
    if (worst > near) std.debug.print("{d} rows of {d} heads: distance {d:.5}\n", .{ x.rows.len, x.heads, worst });
    try t.expect(worst <= near);
}

test "hy41_tp gpu attention: window layers at 1, 8, 16, 17, 128 and a prompt's 200 rows, up to 16 users" {
    try tk.needNax();
    const Shape = struct { users: usize, per: usize, count: usize, rows: []const usize };
    for ([_]Shape{
        .{ .users = 1, .per = 1, .count = 512, .rows = &.{0} },
        .{ .users = 1, .per = 1, .count = 1, .rows = &.{0} },
        .{ .users = 1, .per = 8, .count = 65, .rows = &.{ 0, 3, 7 } },
        .{ .users = 16, .per = 1, .count = 512, .rows = &.{ 0, 15 } },
        .{ .users = 1, .per = 17, .count = 128, .rows = &.{ 15, 16 } },
        .{ .users = 16, .per = 8, .count = 512, .rows = &.{ 0, 63, 127 } },
        .{ .users = 1, .per = 200, .count = 512, .rows = &.{ 0, 199 } },
        .{ .users = 2, .per = 65, .count = 129, .rows = &.{ 64, 65 } },
        .{ .users = 16, .per = 12, .count = 512, .rows = &.{ 0, 100, 191 } },
    }) |s| {
        var x = try Inputs.window(32, s.users, s.per, s.count);
        defer x.deinit();
        try check(&x, s.rows);
    }
}

fn checkShared(comptime together: c_int) !void {
    try tk.needNax();
    // The last threadgroup is not full, and the window crosses the end of the ring.
    var full = try Inputs.window(32, 1, 201, 512);
    defer full.deinit();
    try checkBy(&full, &.{ 0, 3, 100, 200 }, trials.window(together));
    // A prompt's first tokens: each row reads all up to its own.
    var first = try Inputs.window(16, 1, 129, 1);
    defer first.deinit();
    for (first.rows, 0..) |*r, i| {
        r.first = 0;
        r.count = @intCast(1 + i);
    }
    try checkBy(&first, &.{ 0, 1, 2, 127, 128 }, trials.window(together));
}

test "hy41_tp attention: in fours every row reads its own tokens, a decode step's in tiles at fixed places of the text" {
    var out: [attn.decode_rows]attn.Four = undefined;
    // Three users' rows across the end of a ring, and a text's first ones, which read all tokens so far.
    var windows = try Inputs.window(16, 3, 7, 512);
    defer windows.deinit();
    for (windows.rows[14..], 0..) |*r, i| r.* = .{ .user = 2, .first = 0, .count = @intCast(1 + i), .cap = 520, .token = 0 };
    for ([_]u32{ 64, 128 }) |tile| {
        const fours = trials.windowFours(windows.rows, tile, &out);
        for (fours) |f| {
            const lead = windows.rows[@intCast(f.row)];
            try t.expect(@rem(@as(i32, @intCast(lead.token)) - f.from[0], @as(i32, @intCast(tile))) == 0 and f.from[0] < tile);
        }
        try expectOwn(&windows, fours);
    }
    var block = try Inputs.block(16, 3, 7, 200);
    defer block.deinit();
    var rows: [21]attn.Row = undefined;
    for (&rows, block.rows) |*r, x| r.* = .{ .user = x.user, .first = 0, .count = 200, .cap = 200 };
    try expectOwn(&block, attn.blockFours(&rows, &out));
}

/// Every row of `x` is in one of `fours`, once, with the tokens it reads; keys of the blocks' own rows are the tokens after the user's.
fn expectOwn(x: *Inputs, fours: []const attn.Four) !void {
    const per = x.rows.len / x.kv.len;
    var next: usize = 0;
    for (fours) |f| for (0..@intCast(f.held)) |p| {
        try t.expectEqual(next, @as(usize, @intCast(f.row)) + p);
        try t.expectEqual(x.rows[next].user, @as(u32, @intCast(f.user)));
        try t.expect(f.from[p] >= f.from[0] and f.to[p] <= f.keys);
        const ids = try x.tokensOf(next);
        try t.expectEqual(ids.len, @as(usize, @intCast(f.to[p] - f.from[p])));
        for (ids, @intCast(f.from[p])..) |id, k| {
            const fresh: usize = @intCast(f.fresh);
            const place = if (k < fresh) (@as(usize, @intCast(f.first)) + k) % @as(usize, @intCast(f.cap)) else @as(usize, @intCast(f.own)) + k - fresh - @as(usize, @intCast(f.user)) * per + fresh;
            try t.expectEqual(id, place);
        }
        next += 1;
    };
    try t.expectEqual(x.rows.len, next);
}

test "hy41_tp gpu near: a decode step's rows share loads of their window, 1 to 128 rows of up to 16 users" {
    try tk.needNax();
    inline for (.{ 64, 128 }) |tile| for ([_]struct { usize, usize, usize, []const usize }{
        .{ 1, 1, 512, &.{0} }, .{ 1, 8, 512, &.{ 0, 3, 4, 7 } }, .{ 1, 3, 1, &.{ 0, 2 } }, .{ 3, 5, 65, &.{ 0, 4, 14 } }, .{ 16, 1, 512, &.{ 0, 15 } }, .{ 16, 8, 512, &.{ 0, 63, 127 } },
    }) |s| {
        var x = try Inputs.window(32, s[0], s[1], s[2]);
        defer x.deinit();
        try checkBy(&x, s[3], trials.near(tile));
    };
}

test "hy41_tp gpu near: a row has the words of its own one-row call" {
    inline for (.{ 64, 128 }) |tile| try sameWords(trials.near(tile));
}

test "hy41_tp gpu trials: one and two rows of a prompt to a load of their window" {
    inline for (.{ 1, 2 }) |together| try checkShared(together);
}

test "hy41_tp gpu wide: four rows of a prompt to a load of their window" {
    try checkShared(4);
}

test "hy41_tp gpu attention: indexed layers at 1, 8, 128 and a prompt's 200 rows, with rows that have fewer picks" {
    try tk.needNax();
    for ([_]struct { usize, usize, []const usize }{ .{ 1, 1, &.{0} }, .{ 1, 8, &.{ 0, 2, 7 } }, .{ 16, 8, &.{ 2, 127 } }, .{ 1, 200, &.{ 2, 199 } }, .{ 16, 12, &.{ 2, 191 } } }) |s| {
        var x = try Inputs.indexed(16, s[0], s[1], 4096);
        defer x.deinit();
        try check(&x, s[2]);
    }
}

test "hy41_tp gpu attention: a drafter's blocks of 1 to 8 rows, up to 16 users, behind 2,048 tokens and behind one" {
    try tk.needNax();
    for ([_]struct { usize, usize, usize, []const usize }{ .{ 1, 7, 2048, &.{ 0, 3, 4, 6 } }, .{ 1, 1, 200, &.{0} }, .{ 3, 5, 125, &.{ 0, 4, 9, 14 } }, .{ 16, 7, 2045, &.{ 0, 111 } }, .{ 1, 8, 1, &.{ 0, 7 } } }) |s| {
        var x = try Inputs.block(32, s[0], s[1], s[2]);
        defer x.deinit();
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        var kv: [attn.max_users]l.Array = undefined;
        var rows: [attn.decode_rows]attn.Row = undefined;
        const c = try x.blockCall(&g, kv[0..s[0]], rows[0..x.rows.len]);
        try expectNear(&x, &g, s[3], (try attn.attend(&g, &c)) orelse return error.Declined);
    }
}

test "hy41_tp gap: gpu attention, a drafter's block reads a history that the GPU shortens as one that is as long" {
    try tk.needNax();
    for ([_]struct { usize, usize, usize }{ .{ 1, 7, 2045 }, .{ 1, 7, 61 }, .{ 2, 7, 126 }, .{ 2, 7, 128 }, .{ 1, 7, 1 }, .{ 3, 5, 125 }, .{ 1, 1, 200 } }) |s| {
        var x = try Inputs.block(32, s[0], s[1], s[2]);
        defer x.deinit();
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        var kv: [attn.max_users]l.Array = undefined;
        var rows: [attn.decode_rows]attn.Row = undefined;
        const c = try x.blockCall(&g, kv[0..s[0]], rows[0..x.rows.len]);
        const want = try tk.words(&g, (try attn.attend(&g, &c)) orelse return error.Declined);
        var longer: [attn.max_users]l.Array = undefined;
        var reads: [attn.decode_rows]attn.Row = undefined;
        var less: [attn.max_users]i32 = undefined;
        for (longer[0..s[0]], c.kv, less[0..s[0]], 0..) |*o, a, *n, u| {
            // Rows that would weigh most, and not as many for each user.
            const more: c_int = if (u % 2 == 0) 3 else 1;
            o.* = try g.concat(&.{ a, try g.astype(try g.mulScalar(try g.ones(&.{ more, attn.row_width }, .float32), 9), .bfloat16) }, 0);
            n.* = -more;
        }
        for (reads[0..x.rows.len], c.rows) |*r, own| {
            r.* = own;
            r.count += @intCast(-less[own.user]);
            r.cap = r.count;
        }
        var short = c;
        short.kv = longer[0..s[0]];
        short.rows = reads[0..x.rows.len];
        short.less = try g.fromSlice(i32, less[0..s[0]], &.{@intCast(s[0])});
        try t.expectEqualSlices(u16, want, try tk.words(&g, (try attn.attend(&g, &short)) orelse return error.Declined));
        short.less = null;
        try t.expect(!std.mem.eql(u16, want, try tk.words(&g, (try attn.attend(&g, &short)) orelse return error.Declined)));
    }
}

test "hy41_tp gpu attention: calls side by side have the words each has alone, and one that is not served declines all" {
    try tk.needNax();
    for (0..3) |kind| {
        var xs = [2]Inputs{ try pairOf(kind, 16), try pairOf(kind, 3) };
        defer for (&xs) |*x| x.deinit();
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        var kv: [2][attn.max_users]l.Array = undefined;
        var rows: [2][attn.decode_rows]attn.Row = undefined;
        var calls: [2]attn.Call = undefined;
        for (&calls, &xs, &kv, &rows) |*c, *x, *k, *r| c.* = if (kind == 2) try x.blockCall(&g, k[0..x.kv.len], r[0..x.rows.len]) else try x.call(&g, k[0..x.kv.len]);
        var outs: [2]l.Array = undefined;
        try t.expect(try attn.attendTogether(&g, &calls, &outs));
        for (&calls, outs) |*c, o| try t.expectEqualSlices(u16, try wordsOf(&g, c), try tk.words(&g, o));
        calls[1].sinks = try g.zeros(&.{8}, .float32);
        try t.expect(!try attn.attendTogether(&g, &calls, &outs));
    }
}

/// Window rows, indexed rows or drafters' blocks of `users`.
fn pairOf(kind: usize, users: usize) !Inputs {
    return switch (kind) {
        0 => Inputs.window(32, users, 3, 512),
        1 => Inputs.indexed(16, users, 3, 4096),
        else => Inputs.block(32, users, 7, 125),
    };
}

test "hy41_tp gpu attention: a draft's row has the words of its own one-row call" {
    try sameWords(&attn.partials);
}

fn sameWords(read: *const attn.Read) !void {
    try tk.needNax();
    var x = try Inputs.window(32, 1, 8, 512);
    defer x.deinit();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    var kv: [1]l.Array = undefined;
    const c = try x.call(&g, &kv);
    const all = try tk.words(&g, (try attn.attendBy(&g, &c, read)) orelse return error.Declined);
    for (0..8) |i| {
        const r: c_int = @intCast(i);
        var one = c;
        one.q = try g.sliceAxis(c.q, 0, r, r + 1);
        one.gate = try g.sliceAxis(c.gate, 0, r, r + 1);
        one.angles = try g.sliceAxis(c.angles, 0, r, r + 1);
        one.rows = c.rows[i..][0..1];
        const alone = try tk.words(&g, (try attn.attendBy(&g, &one, read)) orelse return error.Declined);
        try t.expectEqualSlices(u16, alone, all[i * alone.len ..][0..alone.len]);
    }
}

test "hy41_tp attention: the KV's rows are declined by name" {
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const x = try g.zeros(&.{ 3, attn.row_width }, .bfloat16);
    const norm = try g.zeros(&.{attn.latent}, .float32);
    const angles = try g.zeros(&.{ 3, attn.rotary }, .float32);
    const why = attn.kvRowsRefusal(g.s, x, norm, angles);
    try t.expect(why == null or why == .no_gpu);
    try t.expectEqual(.formats, attn.kvRowsRefusal(g.s, try g.astype(x, .float32), norm, angles));
    try t.expectEqual(.formats, attn.kvRowsRefusal(g.s, x, norm, try g.zeros(&.{ 2, attn.rotary }, .float32)));
}

test "hy41_tp gpu attention: the KV's rows are normed and rotated" {
    try tk.needNax();
    var host = tk.Host.init(3);
    defer host.deinit();
    const x = try host.normal(3 * attn.row_width, 3);
    const norm = try host.normal(attn.latent, 1);
    const angles = try host.angles(3);
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const args = .{ try tk.bf16Array(&g, x, &.{ 3, attn.row_width }), try g.fromSlice(f32, norm, &.{attn.latent}), try g.fromSlice(f32, angles, &.{ 3, attn.rotary }) };
    const got = try tk.words(&g, (try attn.kvRows(&g, args[0], args[1], args[2], 1e-5, false)) orelse return error.Declined);
    for (0..3) |r| {
        const row = x[r * attn.row_width ..][0..attn.row_width];
        var want: [attn.row_width]f64 = undefined;
        var sum: f64 = 0;
        for (row[0..attn.latent]) |v| sum += @as(f64, v) * v;
        for (want[0..attn.latent], row[0..attn.latent], norm) |*o, v, w| o.* = @as(f64, v) * w / @sqrt(sum / attn.latent + 1e-5);
        for (0..attn.rotary / 2) |p| {
            const a: f64 = row[attn.latent + 2 * p];
            const b: f64 = row[attn.latent + 2 * p + 1];
            const c: f64 = angles[r * attn.rotary + p];
            const s: f64 = angles[r * attn.rotary + attn.rotary / 2 + p];
            want[attn.latent + 2 * p] = a * c - b * s;
            want[attn.latent + 2 * p + 1] = b * c + a * s;
        }
        try t.expect(tk.distance(got[r * attn.row_width ..][0..attn.row_width], &want) < 0.003);
    }
}

/// The words of `attend` for the call `c`.
fn wordsOf(g: *l.Graph, c: *const attn.Call) ![]const u16 {
    return tk.words(g, (try attn.attend(g, c)) orelse return error.Declined);
}

test "hy41_tp gpu attention: a row's query is normed and multiplied in one launch with the words of the two" {
    try tk.needNax();
    var host = tk.Host.init(5);
    defer host.deinit();
    const k = 1024;
    for ([_]usize{ 32 * attn.value, 16 * attn.value }) |n| {
        const m = try host.matrix(n, k, 8, 0.02);
        for ([_]f32{ 0.01, 1, 3, 40 }) |spread| for (0..4) |_| {
            var g = l.Graph.init(t.allocator, tk.stream());
            defer g.deinit();
            const x = try tk.bf16Array(&g, try host.normal(k, spread), &.{ 1, k });
            const scales = try host.normal(k, 0.2);
            for (scales) |*s| s.* = tk.bf16(1 + s.*);
            const norm = try tk.bf16Array(&g, scales, &.{k});
            const q_b = try m.arrays(&g, &.{@intCast(n)});
            const two = try tk.words(&g, try q_b.times(&g, try g.rmsNorm(x, norm, 1e-5), 8));
            try t.expectEqualSlices(u16, two, try tk.words(&g, (try attn.normedProduct(&g, x, norm, q_b, 1e-5)) orelse return error.Declined));
            // The fault: the normed numbers are not rounded before the product.
            const held = attn.norm_kernel;
            attn.norm_kernel = try host.faulty(&held, "float(bfloat(float(x[k + i]) * inv))", "(float(x[k + i]) * inv)");
            defer attn.norm_kernel = held;
            try t.expect(!std.mem.eql(u16, two, try tk.words(&g, (try attn.normedProduct(&g, x, norm, q_b, 1e-5)) orelse return error.Declined)));
        };
    }
}

test "hy41_tp gpu attention: a row alone goes over the vector units, within the rounding of the matrix unit's words" {
    try tk.needNax();
    for ([_]usize{ 16, 32 }) |heads| for ([_]usize{ 65, 512, 0 }) |count| {
        // 0: an indexed layer's row, 2,048 keys in 32 splits.
        var x = if (count == 0) try Inputs.indexed(heads, 1, 1, 4096) else try Inputs.window(heads, 1, 1, count);
        defer x.deinit();
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        var kv: [1]l.Array = undefined;
        var c = try x.call(&g, &kv);
        const beside = try x.host.alloc(f64, heads * attn.value);
        for (beside, try wordsOf(&g, &c)) |*o, v| o.* = tk.fromBf16(v);
        c.alone = true;
        const apart = tk.distance(try wordsOf(&g, &c), beside);
        // The fault: two lanes of `absorb` change places.
        const held = attn.absorb_vec_kernel;
        attn.absorb_vec_kernel = try x.host.faulty(&held, "part * CW + cw;", "part * CW + (cw ^ 1);");
        defer attn.absorb_vec_kernel = held;
        const faulty = tk.distance(try wordsOf(&g, &c), beside);
        errdefer std.debug.print("{d} heads, {d} tokens: {d:.5}, with the fault {d:.5}\n", .{ heads, count, apart, faulty });
        try t.expect(apart < 0.006);
        try t.expect(faulty > 0.03);
    };
}

/// `out_vec` with nothing shared, asked for early or left out: each simdgroup joins the splits for itself and works out its 4 values one by one.
pub const plain_out_vec: l.Kernel = .{ .name = "hy41tp_plain_out_vec", .inputs = &.{ "pacc", "pm", "pl", "sink", "w", "s", "b", "gate" }, .outputs = &.{"out"}, .body =
    \\#pragma METAL fp contract(off)
    \\const int S = pm_shape[2], h = threadgroup_position_in_grid.y, lane = thread_index_in_simdgroup;
    \\const int first = (threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup) * 4;
    \\float most = sink[h];
    \\for (int j = 0; j < S; ++j) most = metal::max(most, pm[h * S + j]);
    \\float e[32], total = metal::precise::exp(sink[h] - most);
    \\for (int j = 0; j < S; ++j) {
    \\  e[j] = pl[h * S + j] > 0.0f ? metal::precise::exp(pm[h * S + j] - most) : 0.0f;
    \\  total = metal::fma(pl[h * S + j], e[j], total);
    \\}
    \\float z[16], z4[4];
    \\for (int i = 0; i < 16; ++i) {
    \\  z[i] = 0.0f;
    \\  for (int j = 0; j < S; ++j) z[i] = metal::fma(e[j] / total, pacc[(h * S + j) * 512 + lane * 16 + i], z[i]);
    \\}
    \\for (int i = 0; i < 4; ++i) z4[i] = (z[i] + z[4 + i]) + (z[8 + i] + z[12 + i]);
    \\const float zs = (z4[0] + z4[1]) + (z4[2] + z4[3]);
    \\for (int v = first; v < first + 4; ++v) {
    \\  const int row = h * 448 + 192 + v, at = row * 8 + lane / 4;
    \\  float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    \\  for (int i = 0; i < 16; ++i) d[i % 4] = metal::fma(z[i], float((w[row * 128 + lane * 4 + i / 4] >> (i % 4 * 8)) & 255u), d[i % 4]);
    \\  const float y = simd_sum(metal::fma(float(s[at]), (d[0] + d[1]) + (d[2] + d[3]), float(b[at]) * zs));
    \\  const float x = float(gate[h * 256 + v]), g = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    \\  if (lane == 0) out[h * 256 + v] = bfloat(y * (x < 0.0f ? g : 1.0f - g));
    \\}
};

test "hy41_tp gpu one row, attention: attn_out has a plain text's words, up to 2,048 keys" {
    try tk.needNax();
    // 0: a row that picks groups, 2,045 keys in 32 splits. The others: 1, 2, 7, 8, 8, 9, 13, 16, 17, 31, 32 and 32 splits, the last one full or not.
    for ([_]usize{ 16, 32 }) |heads| for ([_]usize{ 0, 64, 65, 448, 449, 512, 513, 800, 1024, 1025, 1984, 1985, 2048 }) |count| {
        var x = if (count == 0) try Inputs.indexed(heads, 1, 1, 4096) else if (count <= 512) try Inputs.window(heads, 1, 1, count) else try Inputs.whole(heads, count);
        defer x.deinit();
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        var kv: [1]l.Array = undefined;
        var c = try x.call(&g, &kv);
        c.alone = true;
        errdefer std.debug.print("{d} heads, {d} tokens\n", .{ heads, count });
        try joins(&x.host, &g, &c, &attn.partials, if (count == 0) 32 else (count + 63) / 64);
    };
}

/// Reads with made-up splits in place of the KV's: one head has none, one has two, one has equal scores, and one's sink is far below.
const Splits = struct {
    var host: tk.Host = undefined;
    var count: usize = 0;

    /// The same numbers at every call.
    fn read(g: *l.Graph, _: *const attn.Call, _: l.Array, _: c_int, h: c_int) anyerror![3]l.Array {
        host.prng = .init(count);
        const heads: usize = @intCast(h);
        const s: c_int = @intCast(count);
        const score = try host.normal(heads * count, 3);
        const mass = try host.normal(heads * count, 1);
        for (mass) |*v| v.* = @exp(v.*);
        for (0..count) |j| {
            if (j >= 2) {
                score[count + j] = -std.math.inf(f32);
                mass[count + j] = 0;
            }
            score[2 * count + j] = -std.math.inf(f32);
            mass[2 * count + j] = 0;
            score[3 * count + j] = 7;
            score[4 * count + j] += 60;
        }
        const sums = try host.normal(heads * count * attn.latent, 1);
        for (sums, 0..) |*v, i| v.* *= mass[i / attn.latent];
        return .{ try g.fromSlice(f32, sums, &.{ 1, h, s, attn.latent }), try g.fromSlice(f32, score, &.{ 1, h, s }), try g.fromSlice(f32, mass, &.{ 1, h, s }) };
    }
};

test "hy41_tp gpu one row, attention: attn_out has a plain text's words for every number of splits, with empty heads" {
    try tk.needNax();
    for ([_]usize{ 16, 32 }) |heads| {
        var x = try Inputs.window(heads, 1, 1, 512);
        defer x.deinit();
        for (1..33) |splits| {
            Splits.host = tk.Host.init(0);
            defer Splits.host.deinit();
            Splits.count = splits;
            var g = l.Graph.init(t.allocator, tk.stream());
            defer g.deinit();
            var kv: [1]l.Array = undefined;
            var c = try x.call(&g, &kv);
            c.alone = true;
            errdefer std.debug.print("{d} heads, {d} splits\n", .{ heads, splits });
            try joins(&x.host, &g, &c, &Splits.read, splits);
        }
    }
}

test "hy41_tp gpu one row, attention: a load makes ten texts of attn_out, and one that Metal refuses is an error" {
    try tk.needNax();
    for ([_]usize{ 16, 32, 64 }) |heads| {
        var x = try Inputs.window(heads, 1, 1, 512);
        defer x.deinit();
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        var kv: [1]l.Array = undefined;
        const c = try x.call(&g, &kv);
        try t.expectEqual(@as(usize, if (heads == 64) 0 else 10), try attn.makeRow(&g, c.kv_b, c.sinks));
        if (heads == 64) continue;
        const own = attn.out_vec_kernel;
        defer attn.out_vec_kernel = own;
        attn.out_vec_kernel = try x.host.faulty(&own, "const int H = pm_shape[1];", "const int H = no_such_name;");
        try t.expect(std.meta.isError(attn.makeRow(&g, c.kv_b, c.sinks)));
    }
}

/// `c`'s words, of a read in `splits` splits, are those of `plain_out_vec`, and planted faults change them: with a text for each number of splits up
/// to 7, and with the text of 8 in their place.
fn joins(host: *tk.Host, g: *l.Graph, c: *const attn.Call, read: *const attn.Read, splits: usize) !void {
    defer attn.short_rows_ready = true;
    for ([_]bool{ true, false }) |ready| {
        if (!ready and splits >= 8) break;
        attn.short_rows_ready = ready;
        const text: usize = if (splits <= 8) 8 else 32;
        try joinsBy(host, g, c, read, splits, if (ready and splits < 8) splits else text);
    }
}

fn joinsBy(host: *tk.Host, g: *l.Graph, c: *const attn.Call, read: *const attn.Read, splits: usize, lanes: usize) !void {
    const k = &attn.out_vec_kernel;
    const own = k.*;
    defer k.* = own;
    k.* = plain_out_vec;
    const want = try readBy(g, c, read);
    k.* = own;
    try t.expectEqualSlices(u16, want, try readBy(g, c, read));
    for ([_]struct { []const u8, []const u8, bool }{
        // Every value takes the first one's gate; the last split is left out.
        .{ "simd_shuffle(factor, ushort(j))", "simd_shuffle(factor, ushort(0))", true },
        .{ "if (j < S) acc", "if (j < S - 1) acc", true },
        // The splits' sums are weighed by the scores of four of them.
        .{ "pm[h * S + lane]", "pm[h * S + (lane & 3)]", splits > 4 },
        // A lane behind the last split has weight.
        .{ "ushort(j)), total) : total;", "ushort(j)), total) : total + 1.0f;", splits != lanes },
    }) |f| {
        k.* = try host.faulty(&own, f[0], f[1]);
        errdefer std.debug.print("{d} splits, {d} lanes, fault {s}\n", .{ splits, lanes, f[1] });
        try t.expectEqual(!f[2], std.mem.eql(u16, want, try readBy(g, c, read)));
    }
}

fn readBy(g: *l.Graph, c: *const attn.Call, read: *const attn.Read) ![]const u16 {
    return tk.words(g, (try attn.attendBy(g, c, read)) orelse return error.Declined);
}

test "hy41_tp gpu attention: a cache row alone, by 256 threads, has the words of a row beside others, by 32" {
    try tk.needNax();
    const saved = forms.probe;
    defer forms.probe = saved;
    forms.probe = .{ .old = .kv };
    var host = tk.Host.init(77);
    defer host.deinit();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    for ([_]f32{ 1e-3, 0.3, 3, 100, 0 }) |spread| {
        const x = try tk.bf16Array(&g, try host.normal(2 * attn.row_width, spread), &.{ 2, attn.row_width });
        const norm = try g.fromSlice(f32, try host.normal(attn.latent, 1), &.{attn.latent});
        const angles = try g.fromSlice(f32, try host.angles(2), &.{ 2, attn.rotary });
        errdefer std.debug.print("spread {d}\n", .{spread});
        const both = try tk.words(&g, (try attn.kvRows(&g, x, norm, angles, 1e-5, false)) orelse return error.Declined);
        for (0..2) |k| {
            const at: c_int = @intCast(k);
            const row = try g.sliceAxis(x, 0, at, at + 1);
            const turn = try g.sliceAxis(angles, 0, at, at + 1);
            const beside = both[k * attn.row_width ..][0..attn.row_width];
            try t.expectEqualSlices(u16, beside, try tk.words(&g, (try attn.kvRows(&g, row, norm, turn, 1e-5, false)) orelse return error.Declined));
            // The faults, which zeros hide: the latent is not normed; the rotary part takes a cosine for a sine.
            if (spread == 0) continue;
            for ([_][2][]const u8{ .{ "bfloat2(scale * (v * norm))", "bfloat2(scale * v)" }, .{ "sn = rot[ROT / 2 + lane]", "sn = rot[lane]" } }) |f| {
                const held = attn.row_one_kernel;
                attn.row_one_kernel = try host.faulty(&held, f[0], f[1]);
                defer attn.row_one_kernel = held;
                try t.expect(!std.mem.eql(u16, beside, try tk.words(&g, (try attn.kvRows(&g, row, norm, turn, 1e-5, false)) orelse return error.Declined)));
            }
        }
    }
}

test "hy41_tp key rows: kept are each head's 192 rows in front, as code, scale and bias give them" {
    var h = tk.Host.init(12);
    defer h.deinit();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const heads = 3;
    const m = try h.matrix(heads * per_head, attn.latent, 8, 0.05);
    const got = try tk.words(&g, (try key_rows.rowsOf(&g, try m.arrays(&g, &.{heads * per_head}))).?);
    try t.expectEqual(heads * attn.key * attn.latent, got.len);
    for (0..heads) |head| for (0..attn.key) |i| for (0..attn.latent) |j| {
        const row = head * per_head + i;
        const group = (row * attn.latent + j) / 64;
        const product = m.scales[group] * @as(f32, @floatFromInt(m.codes[row * attn.latent + j]));
        try t.expectEqual(tk.toBf16(product + m.biases[group]), got[(head * attn.key + i) * attn.latent + j]);
    };
    for ([_]struct { c_int, c_int, u4 }{ .{ 449, 512, 8 }, .{ 448, 1024, 8 }, .{ 448, 512, 4 } }) |c|
        try t.expectEqual(null, try key_rows.rowsOf(&g, try tk.blank(&g, &.{c[0]}, c[1], c[2])));
}

test "hy41_tp gpu key rows: absorb from them is as near to float64 as from the codes, with the same rotary words, a row the same in any company, and planted faults show" {
    try tk.needNax();
    defer key_rows.test_from = null;
    key_rows.test_from = 2;
    for ([_][2]c_int{ .{ 2, 16 }, .{ 5, 32 }, .{ 16, 16 }, .{ 17, 32 }, .{ 96, 32 }, .{ 97, 16 }, .{ 116, 32 }, .{ 500, 16 }, .{ 905, 32 } }) |shape| {
        const r, const h = shape;
        var x = try Inputs.window(@intCast(h), 1, @intCast(r), 512);
        defer x.deinit();
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        var kv: [1]l.Array = undefined;
        var c = try x.call(&g, &kv);
        const held = (try key_rows.rowsOf(&g, c.kv_b)).?;
        var said: [2][]const u16 = undefined;
        for (&said, [_]bool{ false, true }) |*s, on| {
            c.keys = if (on) held else null;
            const was = key_rows.ran;
            s.* = try tk.words(&g, try attn.absorb(&g, &c, r, h));
            try t.expectEqual(was + @intFromBool(on), key_rows.ran);
        }
        // A pack without loss: the rows where they lie in `kv_b`, by this launch and by the tiles of 16 that fewer rows take.
        {
            defer key_rows.test_from = 2;
            var whole = c;
            whole.keys = null;
            whole.kv_b = .{ .w = try g.contiguous(try small_wide.numbers(&g, c.kv_b)), .scales = .{}, .biases = .{} };
            for ([_]c_int{ 2, r + 1 }) |from| {
                key_rows.test_from = from;
                const was = key_rows.ran;
                try t.expectEqualSlices(u16, said[1], try tk.words(&g, try attn.absorb(&g, &whole, r, h)));
                try t.expectEqual(was + @intFromBool(from == 2), key_rows.ran);
            }
        }
        // Rows and heads at both ends and in the middle.
        var far: [2]f64 = @splat(0);
        const rows, const heads = .{ @as(usize, @intCast(r)), @as(usize, @intCast(h)) };
        for ([_]usize{ 0, rows / 2, rows - 1 }) |row| for ([_]usize{ 0, heads / 2, heads - 1 }) |head| {
            const want = x.absorbed(row, head);
            const at = (row * heads + head) * attn.row_width;
            for (&far, said) |*f, s| f.* = @max(f.*, tk.distance(s[at..][0..attn.latent], want[0..attn.latent]));
            try t.expectEqualSlices(u16, said[0][at + attn.latent ..][0..attn.rotary], said[1][at + attn.latent ..][0..attn.rotary]);
        };
        errdefer std.debug.print("{d} rows, {d} heads: {e} from the codes, {e} from the rows\n", .{ r, h, far[0], far[1] });
        try t.expect(far[1] < 1.5 * far[0] and far[1] < 5e-3);
        // The first two rows alone.
        if (r > 2) {
            var two = c;
            two.q = try g.sliceAxis(c.q, 0, 0, 2);
            two.angles = try g.sliceAxis(c.angles, 0, 0, 2);
            const few = try tk.words(&g, try attn.absorb(&g, &two, 2, h));
            try t.expectEqualSlices(u16, said[1][0..few.len], few);
        }
        for ([_][2][]const u8{ .{ "piece[i] = m < R", "piece[i] = m + 1 < R" }, .{ "C[e] += P[e];", "C[e] += k == 128 ? 0.0f : P[e];" } }) |fault| {
            const good = key_rows.kernel;
            defer key_rows.kernel = good;
            key_rows.kernel = try x.host.faulty(&good, fault[0], fault[1]);
            const bad = try tk.words(&g, try attn.absorb(&g, &c, r, h));
            const at = ((rows - 1) * heads + heads - 1) * attn.row_width;
            try t.expect(tk.distance(bad[at..][0..attn.latent], x.absorbed(rows - 1, heads - 1)[0..attn.latent]) > 0.1);
        }
    }
}

test "hy41_tp gpu attention: absorb in fours keeps the exact query and rotary words on full and partial tiles" {
    try tk.needNax();
    for ([_][2]c_int{ .{ 1, 16 }, .{ 3, 32 }, .{ 16, 16 }, .{ 17, 32 }, .{ 56, 32 }, .{ 905, 16 }, .{ 905, 32 } }) |shape| {
        const r, const h = shape;
        var x = try Inputs.window(@intCast(h), 1, @intCast(r), 512);
        defer x.deinit();
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        var kv: [1]l.Array = undefined;
        const c = try x.call(&g, &kv);
        // The one-row kernel also accepts complete and partial tiles.
        const ref = try l.launch(&g, &attn.absorb_kernel, &.{ c.q, c.kv_b.w, c.kv_b.scales, c.kv_b.biases, c.angles }, .{
            .grid = .{ attn.latent, h, @divTrunc(r + 15, 16) },
            .group = 64,
        }, &.{}, 1, .{.{ &.{ r, h, attn.row_width }, .bfloat16 }});
        const want = try tk.words(&g, ref[0]);
        try t.expectEqualSlices(u16, want, try tk.words(&g, try attn.absorb(&g, &c, r, h)));

        // A wrong shift should affect only multi-row queries.
        if (r <= 3) {
            const saved = attn.absorb_four_kernel;
            defer attn.absorb_four_kernel = saved;
            attn.absorb_four_kernel = try x.host.faulty(&saved, "shift[row] = acc;", "shift[row] = acc + 2.0f;");
            const other = try tk.words(&g, try attn.absorb(&g, &c, r, h));
            try t.expectEqual(r == 1, std.mem.eql(u16, want, other));
        }
    }
}

test "hy41_tp gpu attention: target checks with several caches use longer tiles or fewer splits and join on lanes" {
    try tk.needNax();
    const saved = forms.probe;
    defer forms.probe = saved;
    const Shape = struct { users: usize, per: usize, round: usize = 0 };
    for ([_]Shape{
        .{ .users = 1, .per = 8 },
        .{ .users = 2, .per = 1 },
        .{ .users = 2, .per = 3 },
        .{ .users = 8, .per = 1 },
        .{ .users = 3, .per = 3 },
        .{ .users = 8, .per = 2 },
        .{ .users = 3, .per = 6 },
        .{ .users = 10, .per = 2, .round = 40 },
        .{ .users = 8, .per = 3 },
        .{ .users = 9, .per = 3 },
        .{ .users = 7, .per = 4 },
    }) |s| for ([_]bool{ false, true }) |indexed| {
        errdefer std.debug.print("attention {any}, indexed={any}\n", .{ s, indexed });
        var x = if (indexed) try Inputs.indexed(16, s.users, s.per, 4096) else try Inputs.window(32, s.users, s.per, 512);
        defer x.deinit();
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        var kv: [attn.max_users]l.Array = undefined;
        var c = try x.call(&g, kv[0..s.users]);
        c.round = s.round;
        forms.probe = .{ .old = .attention };
        const today = try wordsOf(&g, &c);
        try t.expectEqual(0, forms.probe.attention);
        forms.probe = .{};
        const Seen = struct {
            var splits: c_int = 0;
            fn read(gg: *l.Graph, cc: *const attn.Call, q: l.Array, r: c_int, h: c_int) anyerror![3]l.Array {
                const out = try attn.partials(gg, cc, q, r, h);
                splits = @import("mlx_serve").mlx_ops.shape(out[1])[2];
                return out;
            }
        };
        const got = try readBy(&g, &c, &Seen.read);
        const n = x.rows.len;
        const changed = s.users > 1 and (n <= 8 or (n >= 17 and n <= 27));
        try t.expectEqual(@as(usize, @intFromBool(changed)), forms.probe.attention);
        if (changed) {
            try t.expectEqual(1, forms.probe.lanes);
            try t.expectEqual(@as(c_int, if (indexed and n <= 8) 16 else 4), Seen.splits);
        }
        if (!changed or (n >= 17 and s.round == 0 and !indexed) or (s.round == 40 and indexed))
            try t.expectEqualSlices(u16, today, got);
        try expectNear(&x, &g, &.{ 0, n - 1 }, (try attn.attend(&g, &c)) orelse return error.Declined);
    };
}

test "hy41_tp gpu key rows: KV words and key rows against float64 at the dispatch boundaries" {
    try tk.needNax();
    const saved = forms.probe;
    defer forms.probe = saved;
    defer key_rows.test_from = null;
    for ([_]usize{ 2, 5, 6, 7, 8, 9, 16, 17, 20, 27, 28 }) |rows| for ([_]usize{ 16, 32 }) |heads| {
        errdefer std.debug.print("KV and keys {d} x {d}\n", .{ rows, heads });
        const r: c_int = @intCast(rows);
        const h: c_int = @intCast(heads);
        var x = try Inputs.window(heads, 1, rows, 512);
        defer x.deinit();
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        var kv: [1]l.Array = undefined;
        var c = try x.call(&g, &kv);
        c.keys = (try key_rows.rowsOf(&g, c.kv_b)).?;
        const raw = try tk.bf16Array(&g, try x.host.normal(rows * attn.row_width, 1), &.{ r, attn.row_width });
        const norm = try g.fromSlice(f32, try x.host.normal(attn.latent, 1), &.{attn.latent});
        var said: [2][]const u16 = undefined;
        var cache: [2][]const u16 = undefined;
        for (0..2) |i| {
            key_rows.test_from = if (i == 0) 28 else null;
            forms.probe = if (i == 0) .{ .old = .kv } else .{};
            const before = key_rows.ran;
            said[i] = try tk.words(&g, try attn.absorb(&g, &c, r, h));
            try t.expectEqual(before + @intFromBool(r >= 28 or (i == 1 and (r <= 8 or r >= 17))), key_rows.ran);
            cache[i] = try tk.words(&g, (try attn.kvRows(&g, raw, norm, c.angles, 1e-5, false)) orelse return error.Declined);
            try t.expectEqual(@as(usize, @intFromBool(i == 1 and r <= 8)), forms.probe.kv);
        }
        try t.expectEqualSlices(u16, cache[0], cache[1]);
        if (rows >= 28 or (rows > 8 and rows <= 16)) try t.expectEqualSlices(u16, said[0], said[1]);
        var far: [2]f64 = @splat(0);
        for ([_]usize{ 0, rows / 2, rows - 1 }) |row| for ([_]usize{ 0, heads / 2, heads - 1 }) |head| {
            const want = x.absorbed(row, head);
            const at = (row * heads + head) * attn.row_width;
            for (&far, said) |*f, y| f.* = @max(f.*, tk.distance(y[at..][0..attn.latent], want[0..attn.latent]));
            try t.expectEqualSlices(u16, said[0][at + attn.latent ..][0..attn.rotary], said[1][at + attn.latent ..][0..attn.rotary]);
        };
        try t.expect(far[1] < 1.5 * far[0] and far[1] < 5e-3);
    };
}

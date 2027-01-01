//! The block drafter against the published layers (`tools/make_tiny.py`), and its rounds against plain decoding, whole
//! and shared by two ranks.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const parity = @import("parity_test.zig");
const layer_test = @import("draft_test.zig");
const config = @import("../config.zig");
const fwd = @import("forward.zig");
const block = @import("block.zig");
const testing = std.testing;

const Array = mlx.mlx_array;
const Rank = parity.Rank;
const Pair = parity.Pair;
const Ask = layer_test.Ask;
const Said = layer_test.Said;

/// Rows that cost the same: every guess is worth checking.
const flat: [8]f32 = @splat(10);

fn round(r: *Rank, ask: Ask) !Said {
    var a = ask;
    if (a.ms.len == 0) a.ms = &flat;
    return layer_test.round(r, a);
}
const row = layer_test.row;
const vocab = parity.vocab;
const prompt = parity.prompt;
const bound = parity.bound;

const about = @embedFile("fixtures/block.json");
const listed: kit.sdk.fixture.MemDir = .{ .files = &.{
    .{ .name = "config.json", .bytes = config.tiny_json },
    .{ .name = config.block_shard, .bytes = "" },
    .{ .name = config.block_config, .bytes = about },
} };
/// Guesses in a block of the tiny drafter.
const guesses = 3;

const Files = struct {
    f: parity.Files,
    said: kit.weights.resident.Weights,

    fn open(t: *Files) !void {
        try t.f.open();
        errdefer t.f.close();
        const io = testing.io;
        try t.f.tmp.dir.writeFile(io, .{ .sub_path = "pack/" ++ config.block_shard, .data = @embedFile("fixtures/block.safetensors") });
        try t.f.tmp.dir.createDir(io, "blocks", .default_dir);
        try t.f.tmp.dir.writeFile(io, .{ .sub_path = "blocks/answers.safetensors", .data = @embedFile("fixtures/block_answers.safetensors") });
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        t.said = try kit.weights.resident.loadWeightsFile(testing.allocator, buf[0..try t.f.tmp.dir.realPathFile(io, "blocks", &buf)], "answers.safetensors");
        for ([_][:0]const u8{ "at", "ids", "logits", "scores" }) |n| try mlx.check(mlx.mlx_array_eval(t.said.get(n).?));
    }

    fn close(t: *Files) void {
        t.said.deinit();
        t.f.close();
    }

    fn rank(t: *Files, d: ?abi.DistOps, s: mlx.mlx_stream) !Rank {
        return .openAs(config.tiny_json, &listed.packDir(), t.f.pack, d, s);
    }

    fn pair(t: *Files, p: *Pair, s: mlx.mlx_stream) !void {
        p.group.init(2, s);
        errdefer p.group.deinit();
        p.ranks[0] = try t.rank(p.ops(0), s);
        errdefer p.ranks[0].close();
        p.ranks[1] = try t.rank(p.ops(1), s);
    }

    fn numbers(t: *const Files, name: [:0]const u8) []const u32 {
        const x = t.said.get(name).?;
        return mlx.mlx_array_data_uint32(x).?[0..mlx.mlx_array_size(x)];
    }

    fn logits(t: *const Files, which: usize) []const f32 {
        return mlx.mlx_array_data_float32(t.said.get("logits").?).?[which * guesses * vocab ..][0 .. guesses * vocab];
    }
};

const Asked = struct { token: u32 };

/// The drafter's logits `[guesses, vocab]` and its likeliest chain after the text the cache holds and `token`.
fn ahead(r: *Rank, ask: Asked) !struct { Array, [guesses]u32 } {
    const m = &r.model().m;
    var g = Graph.init(testing.allocator, m.s);
    defer g.deinit();
    const st = layer_test.at(r, r.cache.kv.step, 1);
    const h = try block.guess(&g, m, &st, ask.token);
    const y = try g.adopt(try fwd.logits(m, h));
    const c = try block.choose(&g, m, h, try block.likely(&g, m, h, null), ask.token, 0, 0, &.{});
    try kit.mlx_ops.evalMany(&.{ y, c.told });
    const told = mlx.mlx_array_data_float32(c.told).?;
    var ids: [guesses]u32 = undefined;
    for (&ids, told[0..guesses], told[guesses..][0..guesses]) |*o, x, sure| {
        o.* = @intFromFloat(x);
        try testing.expect(sure > 0 and sure <= 1);
    }
    return .{ g.escape(y), ids };
}

test "glm54_tp block: its guesses are the published layers', for any number of tokens at once" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var t: Files = undefined;
    try t.open();
    defer t.close();
    var p: Pair = undefined;
    try t.pair(&p, s);
    defer p.close();
    var whole = try t.rank(null, s);
    defer whole.close();
    var off = [2]f32{ 0, 0 };
    for ([_]usize{ 40, 7, 1 }) |each| for (t.numbers("at"), 0..) |n, i| {
        try p.clear();
        try whole.clear();
        var from: usize = 0;
        while (from < n) : (from += each) {
            const ids = row(t.f.answers.ids[from..@min(n, from + each)]);
            defer _ = mlx.mlx_array_free(ids);
            for ([_]Array{ try p.step(ids), try whole.step(ids) }) |y| _ = mlx.mlx_array_free(y);
        }
        const ask: Asked = .{ .token = t.f.answers.ids[n] };
        const both = try p.both(@typeInfo(@typeInfo(@TypeOf(ahead)).@"fn".return_type.?).error_union.payload, ask, ahead);
        const a = try both[0];
        const b = try both[1];
        const c = try ahead(&whole, ask);
        defer for ([_]Array{ a[0], b[0], c[0] }) |x| {
            _ = mlx.mlx_array_free(x);
        };
        try kit.mlx_ops.expectBitEqual(a[0], b[0]);
        off[0] = @max(off[0], try layer_test.worst(a[0], t.logits(i)));
        off[1] = @max(off[1], try layer_test.worst(c[0], t.logits(i)));
        for ([_][guesses]u32{ a[1], b[1], c[1] }) |x| try testing.expectEqualSlices(u32, t.numbers("ids")[i * guesses ..][0..guesses], &x);
    };
    std.debug.print("block drafter: a pair is off by {e:.2}, one rank by {e:.2}\n", .{ off[0], off[1] });
    try testing.expect(@max(off[0], off[1]) < bound);
}

test "glm54_tp block: greedy rounds say what plain decoding says, and leave what it leaves" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var t: Files = undefined;
    try t.open();
    defer t.close();
    var plain = try t.rank(null, s);
    defer plain.close();
    var p: Pair = undefined;
    try t.pair(&p, s);
    defer p.close();
    var want: [40]u32 = undefined;
    const ids = t.f.answers.ids[0..prompt];
    try layer_test.plainly(&plain, ids, &want);
    _ = mlx.mlx_array_free(try p.step(row(ids)));
    // A guess of this drafter is seldom right, so rows cost next to nothing where it is to be checked.
    const cheap = [_]f32{ 10, 10.001, 10.002, 10.003 };
    const dear = [_]f32{ 10, 30, 50, 70 };
    var done: usize = 0;
    var i: usize = 0;
    while (done + 6 < want.len) : (i += 1) {
        const right = want[done + 1 ..][0..3];
        var ask: Ask = .{ .t1 = want[done], .cap = 3 };
        switch (i % 6) {
            1 => ask.copy = right,
            2 => ask.ms = &cheap,
            3 => ask.ms = &dear,
            4 => ask.cap = 1,
            5 => ask.cap = 0,
            else => {},
        }
        const said = try p.both(Said, ask, round);
        const a = (try said[0]).round;
        try testing.expectEqualDeep(a, (try said[1]).round);
        try testing.expectEqualSlices(u32, want[done..][0..a.n], a.tokens[0..a.n]);
        try testing.expectEqual(want[done + a.n], a.next_token);
        try testing.expectEqual(@as(u32, switch (i % 6) {
            3, 5 => 1,
            4 => 2,
            else => 4,
        }), if (i % 6 == 2) @max(a.rows, 4) else a.rows);
        if (i % 6 == 1) try testing.expectEqual(@as(u32, 4), a.n);
        done += a.n;
        if (i % 6 == 4) {
            const y = try p.step(row(want[done..][0..1]));
            defer _ = mlx.mlx_array_free(y);
            done += 1;
            try testing.expectEqual(want[done], layer_test.best(mlx.mlx_array_data_float32(y).?[0..vocab]));
        }
    }
    var all: [prompt + want.len]u32 = undefined;
    @memcpy(all[0..prompt], ids);
    @memcpy(all[prompt..], &want);
    for (&p.ranks) |*r| try layer_test.expectEntries(r, &plain, all[0 .. prompt + done]);
}

test "glm54_tp block: a sampled round's logits and law, and what stays after the host accepts" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var t: Files = undefined;
    try t.open();
    defer t.close();
    var plain = try t.rank(null, s);
    defer plain.close();
    var p: Pair = undefined;
    try t.pair(&p, s);
    defer p.close();
    var text: [prompt + 40]u32 = undefined;
    @memcpy(text[0..prompt], t.f.answers.ids[0..prompt]);
    _ = mlx.mlx_array_free(try p.step(row(text[0..prompt])));
    var n: usize = prompt;
    for ([_]u32{ 0, 3, 1, 2, 0, 3 }, 0..) |keep, i| {
        const said = try p.both(Said, Ask{ .t1 = @intCast(17 * i + 5), .cap = 3, .keep = keep, .temperature = 3 }, round);
        const a = try said[0];
        const b = try said[1];
        defer for ([_]Array{ a.logits, a.law, b.logits, b.law }) |x| {
            _ = mlx.mlx_array_free(x);
        };
        try testing.expectEqualDeep(a.round, b.round);
        try kit.mlx_ops.expectBitEqual(a.logits, b.logits);
        try kit.mlx_ops.expectBitEqual(a.law, b.law);
        try testing.expectEqualSlices(c_int, &.{ 4, vocab }, mlx.getShape(a.logits));
        try testing.expectEqualSlices(c_int, &.{ 3, vocab }, mlx.getShape(a.law));
        const law = mlx.mlx_array_data_float32(a.law).?;
        for (0..3) |k| {
            var sum: f32 = 0;
            var some: usize = 0;
            for (law[k * vocab ..][0..vocab]) |x| {
                sum += x;
                some += @intFromBool(x > 0);
            }
            try testing.expectApproxEqAbs(@as(f32, 1), sum, 1e-4);
            try testing.expect(some <= 8 and law[k * vocab + a.round.tokens[k + 1]] > 0);
        }
        @memcpy(text[n..][0..4], a.round.tokens[0..4]);
        try plain.clear();
        const y = try plain.step(row(text[0 .. n + 4]));
        defer _ = mlx.mlx_array_free(y);
        try testing.expect(try layer_test.worst(a.logits, mlx.mlx_array_data_float32(y).?[n * vocab ..][0 .. 4 * vocab]) < bound);
        n += a.round.n;
    }
    for (&p.ranks) |*r| try layer_test.expectEntries(r, &plain, text[0..n]);
}

test "glm54_tp block: guesses are drawn by the law the round reports" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var t: Files = undefined;
    try t.open();
    defer t.close();
    var r = try t.rank(null, s);
    defer r.close();
    _ = mlx.mlx_array_free(try r.step(row(t.f.answers.ids[0..prompt])));
    const m = &r.model().m;
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    const st = layer_test.at(&r, prompt, 1);
    const h = try block.guess(&g, m, &st, 5);
    const y = try block.likely(&g, m, h, null);
    var law: ?[]const f32 = null;
    var seen: [vocab]f32 = @splat(0);
    const draws = 1500;
    for (0..draws) |i| {
        var c = g.scope();
        defer c.deinit();
        const drawn = try block.choose(&c, m, h, y, 5, 3, 1000 * i, &.{});
        if (law == null) law = mlx.mlx_array_data_float32(x: {
            const x = try g.keep(try drawn.law(&c, 1, vocab));
            try mlx.check(mlx.mlx_array_eval(x));
            break :x x;
        }).?[0..vocab];
        try mlx.check(mlx.mlx_array_eval(drawn.told));
        seen[@intFromFloat(mlx.mlx_array_data_float32(drawn.told).?[0])] += 1;
    }
    for (law.?, seen) |share, n| try testing.expectApproxEqAbs(share, n / draws, 0.06);
}

test "glm54_tp block: no row is spent on what follows a stop" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var t: Files = undefined;
    try t.open();
    defer t.close();
    var r = try t.rank(null, s);
    defer r.close();
    for ([_]f32{ 0, 3 }) |heat| {
        try r.clear();
        _ = mlx.mlx_array_free(try r.step(row(t.f.answers.ids[0..prompt])));
        var stop: [1]u32 = undefined;
        var first: u32 = undefined;
        {
            const m = &r.model().m;
            var g = Graph.init(testing.allocator, s);
            defer g.deinit();
            const st = layer_test.at(&r, prompt, 1);
            const h = try block.guess(&g, m, &st, 5);
            // The seed `round` gives at this place.
            const y = try block.choose(&g, m, h, try block.likely(&g, m, h, null), 5, heat, 11 + prompt, &.{});
            try mlx.check(mlx.mlx_array_eval(y.told));
            const told = mlx.mlx_array_data_float32(y.told).?[0..guesses];
            stop = .{@intFromFloat(told[1])};
            first = @intCast(std.mem.indexOfScalar(f32, told, told[1]).?);
        }
        const said = try round(&r, .{ .t1 = 5, .cap = guesses, .stops = &stop, .keep = if (heat > 0) 0 else null, .temperature = heat });
        defer for ([_]Array{ said.logits, said.law }) |x| {
            _ = mlx.mlx_array_free(x);
        };
        // The committed token and the guesses before the stop; a sampled round has the stop too.
        try testing.expectEqual(1 + first + @intFromBool(heat > 0), said.round.rows);
        if (heat > 0) try testing.expectEqualSlices(c_int, &.{ @intCast(first + 1), vocab }, mlx.getShape(said.law));
    }
}

test "glm54_tp block: ranks that timed their rounds differently run the same ones" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var t: Files = undefined;
    try t.open();
    defer t.close();
    var plain = try t.rank(null, s);
    defer plain.close();
    var p: Pair = undefined;
    try t.pair(&p, s);
    defer p.close();
    var want: [40]u32 = undefined;
    const ids = t.f.answers.ids[0..prompt];
    try layer_test.plainly(&plain, ids, &want);
    _ = mlx.mlx_array_free(try p.step(row(ids)));
    p.ranks[0].model().drafts.pace.ms = flat;
    p.ranks[1].model().drafts.pace.ms = .{ 10, 100, 200, 300, 400, 500, 600, 700 };
    var done: usize = 0;
    var i: usize = 0;
    while (done + 6 < want.len) : (i += 1) {
        // The server hands over no costs of its own.
        const said = try p.both(Said, Ask{ .t1 = want[done], .cap = guesses, .keep = if (i % 2 == 1) 0 else null }, layer_test.round);
        const a = try said[0];
        const b = try said[1];
        defer for ([_]Array{ a.logits, a.law, b.logits, b.law }) |x| {
            _ = mlx.mlx_array_free(x);
        };
        try testing.expectEqualDeep(a.round, b.round);
        if (i == 0) try testing.expectEqual(1 + guesses, a.round.rows);
        done += a.round.n;
    }
}

const Barred = struct { token: u32 };

fn barred(r: *Rank, ask: Barred) ![guesses * 8]u32 {
    const m = &r.model().m;
    var g = Graph.init(testing.allocator, m.s);
    defer g.deinit();
    const h = try block.guess(&g, m, &layer_test.at(r, r.cache.kv.step, 1), ask.token);
    // Of each rank's half of the ids, all but every seventh.
    const every = try g.arange(0, vocab, 1, .int32);
    const rest = try g.sub(every, try g.mul(try g.call(mlx.mlx_floor_divide, .{ every, try g.adopt(mlx.mlx_array_new_int(7)) }), try g.adopt(mlx.mlx_array_new_int(7))));
    const mask = try g.less(try g.adopt(mlx.mlx_array_new_int(0)), rest);
    const y = try block.likely(&g, m, h, mask);
    const ids = try g.contiguous(try g.astype(try g.takeAlong(y[0], try g.argsort(y[0], -1), -1), .uint32));
    try kit.mlx_ops.evalMany(&.{ ids, y[1] });
    return mlx.mlx_array_data_uint32(ids).?[0 .. guesses * 8].*;
}

test "glm54_tp block: ranks pick the same likely ids, and none the request may not say" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var t: Files = undefined;
    try t.open();
    defer t.close();
    var one = try t.rank(null, s);
    defer one.close();
    var p: Pair = undefined;
    try t.pair(&p, s);
    defer p.close();
    const ids = t.f.answers.ids[0..prompt];
    _ = mlx.mlx_array_free(try one.step(row(ids)));
    _ = mlx.mlx_array_free(try p.step(row(ids)));
    const want = try barred(&one, .{ .token = 5 });
    for (want) |id| try testing.expect(id % 7 == 0 and id < vocab);
    for (try p.both([guesses * 8]u32, Barred{ .token = 5 }, barred)) |got| try testing.expectEqualSlices(u32, &want, &(try got));
}

test "glm54_tp block: rounds go on after the windows of a long text have dropped rows" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var t: Files = undefined;
    try t.open();
    defer t.close();
    var plain = try t.rank(null, s);
    defer plain.close();
    var r = try t.rank(null, s);
    defer r.close();
    // Every token is read, so that no close call between two tokens' scores decides the result.
    for ([_]*Rank{ &plain, &r }) |x| x.model().cfg.index_topk = 1 << 20;
    var ids: [3100]u32 = undefined;
    for (&ids, 0..) |*x, i| x.* = @intCast((i * i * 7 + i * 31) % 256);
    var want: [30]u32 = undefined;
    try layer_test.plainly(&plain, &ids, &want);
    for ([_]usize{ 0, 1100, 2200 }, [_]usize{ 1100, 2200, 3100 }) |lo, hi| _ = mlx.mlx_array_free(try r.step(row(ids[lo..hi])));
    var done: usize = 0;
    while (done + 5 < want.len) {
        const said = try round(&r, .{ .t1 = want[done], .cap = 3 });
        try testing.expectEqual(@as(u32, 4), said.round.rows);
        try testing.expectEqualSlices(u32, want[done..][0..said.round.n], said.round.tokens[0..said.round.n]);
        done += said.round.n;
        try testing.expectEqual(want[done], said.round.next_token);
    }
    try testing.expect(r.cache.kv.entries[r.model().cfg.blockEntry(1)].base > 0);
}

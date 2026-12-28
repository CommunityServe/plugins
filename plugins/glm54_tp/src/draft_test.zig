//! The draft layer against the official implementation's layer code (`tools/make_tiny.py`), and rounds against plain
//! decoding, whole and shared by two ranks.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const parity = @import("parity_test.zig");
const config = @import("../config.zig");
const root = @import("../plugin.zig");
const fwd = @import("forward.zig");
const draft = @import("draft.zig");
const testing = std.testing;

const Array = mlx.mlx_array;
const Rank = parity.Rank;
const Pair = parity.Pair;
const vocab = parity.vocab;
const total = parity.total;
const prompt = parity.prompt;
const bound = parity.bound;
const Ops = kit.testing.cache_ops.For(kit.testing.cache_ops.Entry);

const json = blk: {
    @setEvalBranchQuota(1 << 20);
    const from = "\"num_nextn_predict_layers\": 0";
    const cut = std.mem.indexOf(u8, config.tiny_json, from).?;
    break :blk config.tiny_json[0..cut] ++ "\"num_nextn_predict_layers\": 1" ++ config.tiny_json[cut + from.len ..];
};
const listed: kit.sdk.fixture.MemDir = .{ .files = &.{ .{ .name = "config.json", .bytes = json }, .{ .name = config.draft_shard, .bytes = "" } } };

const Files = struct {
    f: parity.Files,
    said: kit.weights.resident.Weights,
    guesses: []const u32,
    /// After every pair of the text, then after three guesses that follow it.
    logits: []const f32,

    fn open(t: *Files) !void {
        try t.f.open();
        errdefer t.f.close();
        const io = testing.io;
        try t.f.tmp.dir.writeFile(io, .{ .sub_path = "pack/" ++ config.draft_shard, .data = @embedFile("fixtures/draft.safetensors") });
        try t.f.tmp.dir.createDir(io, "drafts", .default_dir);
        try t.f.tmp.dir.writeFile(io, .{ .sub_path = "drafts/answers.safetensors", .data = @embedFile("fixtures/draft_answers.safetensors") });
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        t.said = try kit.weights.resident.loadWeightsFile(testing.allocator, buf[0..try t.f.tmp.dir.realPathFile(io, "drafts", &buf)], "answers.safetensors");
        const ids = t.said.get("guesses").?;
        const y = t.said.get("logits").?;
        for ([_]Array{ ids, y }) |x| try mlx.check(mlx.mlx_array_eval(x));
        t.guesses = mlx.mlx_array_data_uint32(ids).?[0..3];
        t.logits = mlx.mlx_array_data_float32(y).?[0 .. (total + 2) * vocab];
    }

    fn close(t: *Files) void {
        t.said.deinit();
        t.f.close();
    }

    fn rank(t: *Files, d: ?abi.DistOps, s: mlx.mlx_stream) !Rank {
        return .openAs(json, &listed.packDir(), t.f.pack, d, s);
    }

    fn pair(t: *Files, p: *Pair, s: mlx.mlx_stream) !void {
        p.group.init(2, s);
        errdefer p.group.deinit();
        p.ranks[0] = try t.rank(p.ops(0), s);
        errdefer p.ranks[0].close();
        p.ranks[1] = try t.rank(p.ops(1), s);
    }
};

pub fn row(ids: []const u32) Array {
    return mlx.mlx_array_new_data(ids.ptr, &[_]c_int{ 1, @intCast(ids.len) }, 2, .uint32);
}

pub fn worst(y: Array, want: []const f32) !f32 {
    try mlx.check(mlx.mlx_array_eval(y));
    const got = (mlx.mlx_array_data_float32(y) orelse return error.NoData)[0..mlx.mlx_array_size(y)];
    try testing.expectEqual(want.len, got.len);
    var w: f32 = 0;
    for (got, want) |a, b| {
        if (!std.math.isFinite(a)) return error.NotFinite;
        w = @max(w, @abs(a - b));
    }
    return w;
}

pub fn at(r: *Rank, from: usize, rows: usize) fwd.Step {
    r.cache.slot = .{ .kv = &r.cache.kv, .ssm = r.cache.entries };
    return .{ .ops = &Ops.ops, .cache = r.cache.slot.handle(), .at = @intCast(from), .rows = @intCast(rows) };
}

/// The layer's guesses `[4, vocab]` after the text's last token, whose pair is not in the cache yet, and after the three
/// guesses of the answers.
fn chain(r: *Rank, t: *const Files) !Array {
    const m = &r.model().m;
    var g = Graph.init(testing.allocator, m.s);
    defer g.deinit();
    var said: [4]Array = undefined;
    var aside: fwd.Aside = .{};
    var before = try draft.lastOutput(&g, &at(r, total - 1, 1), m.c.outputEntry());
    for (&said, 0..) |*y, i| {
        const id = try g.adopt(row(if (i == 0) t.f.answers.ids[total - 1 ..] else t.guesses[i - 1 ..][0..1]));
        const got = try draft.guess(&g, m, at(r, total - 1 + i, 1), id, before, if (i == 0) null else &aside);
        before = got.output;
        if (i == 0) aside.picks = got.picks;
        y.* = try got.logits(&g, m);
    }
    const all = try g.concat(&said, 0);
    try mlx.check(mlx.mlx_array_eval(all));
    return g.escape(all);
}

test "glm54_tp drafts: the layer's guesses are the official layer code's, for any number of pairs at once" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var t: Files = undefined;
    try t.open();
    defer t.close();
    var r = try t.rank(null, s);
    defer r.close();
    const m = &r.model().m;
    // All tokens read, picks fetched, picks masked: the tiny layer picks 8 tokens, so its first pairs read all.
    for ([_]c_int{ 8, 0 }) |few| for ([_][]const usize{ &.{47}, &.{ 3, 5, 1, 19, 19 }, &@as([47]usize, @splat(1)) }) |calls| {
        m.limits.few = few;
        m.limits.fetch = if (few == 0) total + 1 else 0;
        try r.clear();
        var g = Graph.init(testing.allocator, s);
        defer g.deinit();
        var last = try g.adopt(try draft.trunk(m, at(&r, 0, 1), try g.adopt(row(t.f.answers.ids[0..1])), true));
        var from: usize = 1;
        var off: f32 = 0;
        for (calls) |n| {
            const ids = try g.adopt(row(t.f.answers.ids[from..][0..n]));
            const h = try g.adopt(try draft.trunk(m, at(&r, from, n), ids, false));
            const all = try g.concat(&.{ last, h }, 1);
            const got = try draft.guess(&g, m, at(&r, from, n), ids, try g.sliceAxis(all, 1, 0, @intCast(n)), null);
            off = @max(off, try worst(try got.logits(&g, m), t.logits[(from - 1) * vocab ..][0 .. n * vocab]));
            last = try g.sliceAxis(all, 1, @intCast(n), @intCast(n + 1));
            from += n;
        }
        std.debug.print("draft layer, {d} calls, picks {s}: off by {e:.2}\n", .{ calls.len, if (few > 0) "fetched" else "masked", off });
        try testing.expect(off < bound);
    };
}

test "glm54_tp drafts: pairs added beside plain forwards give the same guesses, and so do guesses on guesses" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var t: Files = undefined;
    try t.open();
    defer t.close();
    var p: Pair = undefined;
    try t.pair(&p, s);
    defer p.close();
    for ([_][]const usize{ &.{47}, &.{ 2, 5, 1, 19, 20 }, &@as([47]usize, @splat(1)) }) |calls| {
        try p.clear();
        var from: usize = 0;
        for (calls) |n| {
            const ids = row(t.f.answers.ids[from..][0..n]);
            defer _ = mlx.mlx_array_free(ids);
            const y = try p.step(ids);
            defer _ = mlx.mlx_array_free(y);
            try testing.expect(try worst(y, t.f.answers.logits[from * vocab ..][0 .. n * vocab]) < bound);
            from += n;
        }
        const said = try p.both(Array, @as(*const Files, &t), chain);
        const a = try said[0];
        defer _ = mlx.mlx_array_free(a);
        const b = try said[1];
        defer _ = mlx.mlx_array_free(b);
        try kit.mlx_ops.expectBitEqual(a, b);
        const off = try worst(a, t.logits[46 * vocab ..]);
        std.debug.print("pair, {d} calls, then guesses on guesses: off by {e:.2}\n", .{ calls.len, off });
        try testing.expect(off < bound);
    }
}

pub const Ask = struct {
    t1: u32,
    cap: u32 = 0,
    copy: []const u32 = &.{},
    stops: []const u32 = &.{},
    ms: []const f32 = &.{},
    /// Set for a sampled round: how many of its guesses the host keeps, at most.
    keep: ?u32 = null,
    temperature: f32 = 0.8,
};

pub const Said = struct { round: abi.Round, logits: Array = .{}, law: Array = .{} };

/// A round as the server runs one, its caches cut after it.
pub fn round(r: *Rank, ask: Ask) !Said {
    const st = at(r, r.cache.kv.step, 1);
    const f: abi.Forward = .{
        .mode = if (ask.keep == null) .decode else .verify,
        .rows = 1,
        .tokens = .of(&[_]u32{ask.t1}),
        .slots = .of(&[_]u32{1}),
        .positions = .of(&[_]u32{st.at}),
        .caches = .of(&[_]abi.Handle{st.cache}),
        .cache_ops = &Ops.ops,
        .accept_cap = ask.cap,
        .draft_ids = .of(ask.copy),
        .stop_ids = .of(ask.stops),
        .round_ms = .of(ask.ms),
        .draft_temperature = if (ask.keep == null) 0 else ask.temperature,
        .draft_seed = 11 + st.at,
        .settles_round = true,
    };
    const hooks = root.table.spec.?.native_drafter.?;
    var out: abi.ForwardOut = .{};
    if (!(if (ask.keep == null) hooks.step(r.trunk.model, &f, &out) else hooks.verify.?(r.trunk.model, &f, &out)).isOk()) return error.DraftFailed;
    var said: Said = .{ .round = out.round, .logits = .{ .ctx = out.logits.ctx }, .law = .{ .ctx = out.draft_probs.ctx } };
    for ([_]Array{ said.logits, said.law }) |x| if (x.ctx != null) try mlx.check(mlx.mlx_array_eval(x));
    if (ask.keep) |most| {
        said.round.accepted = @min(most, out.round.n - 1);
        if (!hooks.finish.?(r.trunk.model, said.round.accepted, &out).isOk()) return error.DraftFailed;
        said.round.n = 1 + said.round.accepted;
        said.round.position = out.round.position;
    }
    try testing.expectEqual(st.at + said.round.n, said.round.position);
    for (r.cache.kv.entries) |*e| try testing.expect(e.offset >= said.round.position);
    try r.cache.kv.truncate(@intCast(said.round.position), r.trunk.s);
    r.cache.pos = @intCast(said.round.position);
    // The next call may come on another thread, which cannot run what this one's stream has left (`Pair`).
    if (r.model().drafts.ahead) |*a| for ([_]Array{ a.id, a.output, a.leads, a.k, a.v }) |x| try mlx.check(mlx.mlx_array_eval(x));
    if (r.model().drafts.ahead) |*a| if (a.picks) |x| try mlx.check(mlx.mlx_array_eval(x));
    for (r.cache.kv.entries) |*e| for ([_]Array{ e.keys, e.values, e.key_view, e.value_view }) |x| if (x.ctx != null) try mlx.check(mlx.mlx_array_eval(x));
    return said;
}

pub fn best(logits: []const f32) u32 {
    return @intCast(std.mem.indexOfMax(f32, logits));
}

/// Greedy decoding a token at a time: `out[0]` follows `ids`.
pub fn plainly(r: *Rank, ids: []const u32, out: []u32) !void {
    try r.clear();
    var next = ids;
    for (out) |*x| {
        const y = try r.step(row(next));
        defer _ = mlx.mlx_array_free(y);
        x.* = best(mlx.mlx_array_data_float32(y).?[(next.len - 1) * vocab ..][0..vocab]);
        next = x[0..1];
    }
}

/// The rows the entry's buffers hold. The host's own view of them is unread yet, and may belong to another thread.
fn newest(g: *Graph, r: *Rank, entry: u32) ![2]Array {
    const e = &r.cache.kv.entries[entry];
    const n: c_int = @intCast(e.offset - e.base);
    var y: [2]Array = undefined;
    for ([_]Array{ e.keys, e.values }, &y) |x, *o| o.* = try g.reshape(try g.sliceAxis(x, 2, 0, n), &.{ n, -1 });
    return y;
}

/// The entries of the drafts must hold what plain forwards over `ids` leave in them, but for the rows a window dropped.
pub fn expectEntries(got: *Rank, plain: *Rank, ids: []const u32) !void {
    try plain.clear();
    _ = mlx.mlx_array_free(try plain.step(row(ids)));
    var g = Graph.init(testing.allocator, got.trunk.s);
    defer g.deinit();
    const c = &got.model().cfg;
    for (c.visits()..c.entries()) |i_| {
        const entry: u32 = @intCast(i_);
        try testing.expectEqual(ids.len, Ops.ops.len(at(got, 0, 1).cache, entry));
        const a = try newest(&g, got, entry);
        const b = try newest(&g, plain, entry);
        inline for (0..2) |i| {
            const n = @min(mlx.getShape(a[i])[0], mlx.getShape(b[i])[0]);
            try testing.expect(n >= @min(ids.len, if (c.block) |x| x.window else c.window));
            const x = try g.contiguous(try g.sliceAxis(a[i], 0, mlx.getShape(a[i])[0] - n, mlx.getShape(a[i])[0]));
            const y = try g.contiguous(try g.sliceAxis(b[i], 0, mlx.getShape(b[i])[0] - n, mlx.getShape(b[i])[0]));
            try mlx.check(mlx.mlx_array_eval(y));
            try testing.expect(try worst(x, mlx.mlx_array_data_float32(y).?[0..mlx.mlx_array_size(y)]) < bound);
        }
    }
}

test "glm54_tp drafts: greedy rounds say what plain decoding says, and leave what it leaves" {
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
    try plainly(&plain, ids, &want);
    _ = mlx.mlx_array_free(try p.step(row(ids)));
    const ms = [_]f32{ 10, 10.1, 10.2, 10.3, 10.4, 10.5 };
    var done: usize = 0;
    var kept: usize = 0;
    var checked: usize = 0;
    var i: usize = 0;
    while (done + 6 < want.len) : (i += 1) {
        const right = want[done + 1 ..][0..3];
        const half = [_]u32{ want[done + 1], (want[done + 2] + 1) % 256, 3 };
        var ask: Ask = .{ .t1 = want[done] };
        switch (i % 7) {
            0, 1 => ask.cap = 3,
            2 => ask = .{ .t1 = ask.t1, .cap = 3, .copy = right },
            3 => ask = .{ .t1 = ask.t1, .cap = 5, .ms = &ms },
            4 => ask = .{ .t1 = ask.t1, .cap = 5, .copy = &half },
            5 => ask = .{ .t1 = ask.t1, .cap = 3, .copy = right, .stops = right[1..2] },
            else => {},
        }
        const said = try p.both(Said, ask, round);
        const a = (try said[0]).round;
        const b = (try said[1]).round;
        try testing.expectEqualDeep(a, b);
        try testing.expectEqualSlices(u32, want[done..][0..a.n], a.tokens[0..a.n]);
        try testing.expectEqual(want[done + a.n], a.next_token);
        if (i % 7 == 2) try testing.expectEqual(@as(u32, 4), a.n);
        if (i % 7 == 4) try testing.expect(a.n >= 2);
        if (i % 7 == 6) try testing.expectEqual(@as(u32, 1), a.rows);
        done += a.n;
        kept += a.accepted;
        checked += a.rows - 1;
        // A plain step between rounds, as the server mixes them.
        if (i % 7 == 5) {
            const y = try p.step(row(want[done..][0..1]));
            defer _ = mlx.mlx_array_free(y);
            done += 1;
            try testing.expectEqual(want[done], best(mlx.mlx_array_data_float32(y).?[0..vocab]));
        }
    }
    std.debug.print("{d} rounds, {d} tokens, {d} of {d} guesses kept\n", .{ i, done, kept, checked });
    var all: [prompt + want.len]u32 = undefined;
    @memcpy(all[0..prompt], ids);
    @memcpy(all[prompt..], &want);
    for (&p.ranks) |*r| try expectEntries(r, &plain, all[0 .. prompt + done]);
}

test "glm54_tp drafts: a guess made ahead leads to the same guesses as one made in its own round" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var t: Files = undefined;
    try t.open();
    defer t.close();
    var r = try t.rank(null, s);
    defer r.close();
    // More tokens than the layer picks, then fewer.
    for ([_]usize{ prompt, 3 }) |n| {
        try r.clear();
        _ = mlx.mlx_array_free(try r.step(row(t.f.answers.ids[0..n])));
        var next: u32 = 5;
        for (0..12) |i| {
            next = (try round(&r, .{ .t1 = next, .cap = @intCast(i % 4) })).round.next_token;
            var kept = try r.cache.snapshot();
            defer kept.deinit();
            var said: [2][6]u32 = undefined;
            for (&said, 0..) |*o, afresh| {
                try testing.expectEqual(afresh == 1, r.model().drafts.ahead == null);
                const y = try round(&r, .{ .t1 = next, .cap = 5, .keep = 0, .temperature = 0 });
                for ([_]Array{ y.logits, y.law }) |x| _ = mlx.mlx_array_free(x);
                o.* = y.round.tokens[0..6].*;
                try r.cache.restore(&kept);
            }
            try testing.expectEqualSlices(u32, &said[1], &said[0]);
        }
    }
}

test "glm54_tp drafts: a guess made ahead belongs to the request, not to where the host keeps its cache handle" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var t: Files = undefined;
    try t.open();
    defer t.close();
    var r = try t.rank(null, s);
    defer r.close();
    _ = mlx.mlx_array_free(try r.step(row(t.f.answers.ids[0..prompt])));
    const next = (try round(&r, .{ .t1 = 5, .cap = 2 })).round.next_token;
    const st = at(&r, r.cache.kv.step, 1);
    var elsewhere: u64 = 0;
    const handles = [_]abi.Handle{ st.cache, @ptrCast(&elsewhere) };
    for (handles) |h| for ([_]u32{ 1, 2 }) |slot| {
        const f: abi.Forward = .{ .mode = .decode, .rows = 1, .tokens = .of(&[_]u32{next}), .slots = .of(&[_]u32{slot}), .positions = .of(&[_]u32{st.at}), .caches = .of(&[_]abi.Handle{h}) };
        try testing.expectEqual(slot == 1, r.model().drafts.ready(&f) != null);
    };
}

test "glm54_tp drafts: a sampled round's logits and law, and what stays after the host accepts" {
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
        const said = try p.both(Said, Ask{ .t1 = @intCast(17 * i + 5), .cap = 3, .keep = keep }, round);
        const a = try said[0];
        const b = try said[1];
        defer for ([_]Array{ a.logits, a.law, b.logits, b.law }) |x| {
            _ = mlx.mlx_array_free(x);
        };
        try testing.expectEqualDeep(a.round, b.round);
        try kit.mlx_ops.expectBitEqual(a.logits, b.logits);
        try kit.mlx_ops.expectBitEqual(a.law, b.law);
        try testing.expectEqual(@as(u32, 4), a.round.rows);
        try testing.expectEqualSlices(c_int, &.{ 4, vocab }, mlx.getShape(a.logits));
        try testing.expectEqualSlices(c_int, &.{ 3, vocab }, mlx.getShape(a.law));
        const law = mlx.mlx_array_data_float32(a.law).?;
        for (0..3) |k| {
            var sum: f32 = 0;
            for (law[k * vocab ..][0..vocab]) |x| sum += x;
            try testing.expectApproxEqAbs(@as(f32, 1), sum, 1e-4);
            try testing.expect(law[k * vocab + a.round.tokens[k + 1]] > 0);
        }
        // The block's logits are the trunk's.
        @memcpy(text[n..][0..4], a.round.tokens[0..4]);
        try plain.clear();
        const y = try plain.step(row(text[0 .. n + 4]));
        defer _ = mlx.mlx_array_free(y);
        try testing.expect(try worst(a.logits, mlx.mlx_array_data_float32(y).?[n * vocab ..][0 .. 4 * vocab]) < bound);
        n += a.round.n;
    }
    for (&p.ranks) |*r| try expectEntries(r, &plain, text[0..n]);
}

test "glm54_tp drafts: rounds go on after the windows of a long text have dropped rows" {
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
    var want: [40]u32 = undefined;
    try plainly(&plain, &ids, &want);
    for ([_]usize{ 0, 1100, 2200 }, [_]usize{ 1100, 2200, 3100 }) |lo, hi| _ = mlx.mlx_array_free(try r.step(row(ids[lo..hi])));
    var done: usize = 0;
    while (done + 6 < want.len) {
        const said = try round(&r, .{ .t1 = want[done], .cap = 5, .copy = if (done % 2 == 0) &.{ 7, 9, 11, 13, 15 } else &.{} });
        try testing.expectEqualSlices(u32, want[done..][0..said.round.n], said.round.tokens[0..said.round.n]);
        done += said.round.n;
        try testing.expectEqual(want[done], said.round.next_token);
    }
    try testing.expect(r.cache.kv.entries[r.model().cfg.outputEntry()].base > 0);
}

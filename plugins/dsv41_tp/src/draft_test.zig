//! What must hold exactly of a draft round: a row sees the tokens before it and no later one, a round repeats from a fresh
//! state, and the rows it refuses leave no trace. A round's rows share their products, so they round apart from the lone
//! steps': that distance is printed, not judged.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const device = kit.mlx_device;
const dsv41 = @import("deepseek_v41/deepseek_v41.zig");
const dspark = @import("deepseek_v41/dspark.zig");
const Block = @import("deepseek_v41/round.zig").Block;
const batch_test = @import("batch_test.zig");
const Rig = batch_test.Rig;
const Row = batch_test.Row;
const testing = std.testing;

const A = mlx.mlx_array;
const gpa = std.heap.c_allocator;

/// Prompts of both parities of the ratio-2 pool, shorter and longer than the window, the last two past the widest
/// decode-width call; `skip`: the rows a prompt must have past the window for its decoder to run on a replayed tail alone.
const prompts = [_]struct { n: usize, skip: usize = 256 }{ .{ .n = 1 }, .{ .n = 7 }, .{ .n = 14 }, .{ .n = 40 }, .{ .n = 40, .skip = 8 } };
/// Tokens each request is followed for.
const follow = 60;

/// `x`'s shape and bytes into `h`.
fn add(h: *std.hash.Wyhash, x: A, s: mlx.mlx_stream) !void {
    var own = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(own);
    try mlx.check(mlx.mlx_contiguous(&own, x, false, s));
    try mlx.check(mlx.mlx_array_eval(own));
    h.update(std.mem.sliceAsBytes(mlx.getShape(own)));
    h.update((mlx.mlx_array_data_uint8(own) orelse return error.NoData)[0 .. mlx.mlx_array_size(own) * mlx.mlx_array_itemsize(own)]);
}

/// Everything a later step can read of `st`: the window rows in reach, the compressed and index rows in use, the open
/// pooling groups, the history, the drafter's windows and the rows they lack. A ring's slots past the window hold what a rewind left there,
/// a drafter's slots of the rows it lacks what was there before them.
pub fn digest(m: *const dsv41.Dsv41Model, st: *const dsv41.State) !u64 {
    var all: std.ArrayList(u64) = .empty;
    defer all.deinit(gpa);
    try digests(m, st, gpa, &all);
    return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(all.items));
}

/// What `digests` leaves of each layer, in this order; behind the layers the drafter's windows, the rows they lack, and the history.
pub const layer_parts = [_][]const u8{ "window", "pooled rows", "index keys", "open group" };

/// `digest` part by part.
pub fn digests(m: *const dsv41.Dsv41Model, st: *const dsv41.State, a: std.mem.Allocator, out: *std.ArrayList(u64)) !void {
    var sc = dsv41.Scope.init(gpa, m.s);
    defer sc.deinit();
    const lo = st.n - @min(st.n, m.cfg.sliding_window);
    for (st.layers) |*ls| {
        var h = std.hash.Wyhash.init(0);
        if (st.n > 0) try add(&h, try ls.win.read(&sc, lo, st.n), m.s);
        try out.append(a, h.final());
        for ([_]?dsv41.Rows{ ls.comp, ls.idx_k }) |rows| {
            h = .init(0);
            if (rows) |r| {
                h.update(std.mem.asBytes(&r.used));
                if (r.used > 0) try add(&h, try sc.slice(r.array(), 0, 0, r.used), m.s);
            }
            try out.append(a, h.final());
        }
        h = .init(0);
        for ([_]A{ ls.pend_kv, ls.pend_gate }) |x| if (x.ctx != null) try add(&h, x, m.s) else h.update("none");
        try out.append(a, h.final());
    }
    var h = std.hash.Wyhash.init(0);
    const written = st.n - st.late.items.len;
    if (written > lo) for (st.ds) |r| try add(&h, try r.read(&sc, lo, written), m.s);
    try out.append(a, h.final());
    h = .init(0);
    for (st.late.items) |l| try add(&h, try sc.slice(l.main, 0, l.row, l.row + 1), m.s);
    try out.append(a, h.final());
    h = .init(0);
    h.update(std.mem.asBytes(&st.n));
    h.update(std.mem.sliceAsBytes(st.hist.items));
    try out.append(a, h.final());
}

/// A verify of every length, kept to every length, leaves `mdl`'s state as the kept rows alone leave it. Random rows stand for
/// a layer's, so it needs no GPU.
pub fn rewinds(mdl: *dsv41.Dsv41Model) !void {
    const most = dsv41.RING_SLACK;
    for ([_]usize{ 1, 6, 23 }) |before| for (1..most + 1) |rows| for (0..rows + 1) |keep| {
        // The state the kept rows alone leave.
        var want = try dsv41.initState(mdl, gpa);
        defer want.deinit();
        for (0..before + keep) |t| try step(mdl, &want, t, t);
        var st = try dsv41.initState(mdl, gpa);
        defer st.deinit();
        for (0..before) |t| try step(mdl, &st, t, t);
        const pend = try gpa.alloc(A, mdl.n_layers * rows * 2);
        @memset(pend, .{ .ctx = null });
        st.verify = .{ .n0 = before, .rows = rows, .pend = pend };
        // The rows past the kept ones carry other tokens.
        for (0..rows) |k| try step(mdl, &st, before + k, if (k < keep) before + k else 1000 + k);
        try st.settle(mdl, keep);
        try testing.expectEqual(before + keep, st.n);
        try testing.expectEqual(try digest(mdl, &want), try digest(mdl, &st));
        // And a later step finds the same windows.
        for (0..3) |t| for ([_]*dsv41.State{ &want, &st }) |x| try step(mdl, x, before + keep + t, 50 + t);
        try testing.expectEqual(try digest(mdl, &want), try digest(mdl, &st));
    };
}

/// Token `id` at position `n`: what a one-row step moves in each layer, with rows made from the id.
pub fn step(mdl: *dsv41.Dsv41Model, st: *dsv41.State, n: usize, id: usize) !void {
    try layers(mdl, st, n, id, 0, st.layers.len);
    try st.hist.append(gpa, @intCast(id));
    st.n += 1;
}

/// The part of layers `[lo, hi)` in `step`.
pub fn layers(mdl: *dsv41.Dsv41Model, st: *dsv41.State, n: usize, id: usize, lo: usize, hi: usize) !void {
    var sc = dsv41.Scope.init(gpa, mdl.s);
    defer sc.deinit();
    for (st.layers[lo..hi], lo..) |*ls, li| {
        if (st.verify) |*v| v.mark(li, n - v.n0, ls);
        const value = try sc.f(@floatFromInt(id * 64 + li));
        try ls.win.write(try filled(&sc, value, ls.win.width), n, mdl.s);
        const comp = if (ls.comp) |*c| c else continue;
        const open = try filled(&sc, value, comp.width);
        if (mdl.cfg.dsv4_compress_ratios[li] == 2 and ls.pend_kv.ctx == null) {
            for ([_]*A{ &ls.pend_kv, &ls.pend_gate }) |p| dsv41.hold(p, open);
            continue;
        }
        const pooled = if (ls.pend_kv.ctx != null) try sc.add(open, ls.pend_kv) else open;
        for ([_]*A{ &ls.pend_kv, &ls.pend_gate }) |p| dsv41.hold(p, .{ .ctx = null });
        try comp.append(pooled, mdl.s);
        if (ls.idx_k) |*x| try x.append(try filled(&sc, value, x.width), mdl.s);
    }
}

fn filled(sc: *dsv41.Scope, value: A, width: usize) !A {
    return sc.broadcast(value, &.{ 1, @intCast(width) });
}

fn argmax(row: []const f32) u32 {
    var best: usize = 0;
    for (row, 0..) |v, i| if (v > row[best]) {
        best = i;
    };
    return @intCast(best);
}

/// A proposal is tested against the plain pick *after* the committed input. Stop at
/// the first refusal, since later rows no longer have the plain request's prefix.
fn matchingDrafts(plain: []const u32, proposed: []const u32) u32 {
    var k: u32 = 0;
    while (k < proposed.len and plain[k] == proposed[k]) k += 1;
    return k;
}

test "dsv41_tp drafts: count only proposals through the first mismatch" {
    const plain = [_]u32{ 5, 5, 7, 5 };
    try testing.expectEqual(2, matchingDrafts(&plain, &.{ 5, 5, 5, 5 }));
    try testing.expectEqual(0, matchingDrafts(&plain, &.{}));
    try testing.expectEqual(3, matchingDrafts(&plain, &.{ 5, 5, 7 }));
}

/// A round as it ran: its ids, the committed one first, and what it left.
const Round = struct {
    ids: [most]u32 = undefined,
    rows: usize = 0,
    kept: u32 = 0,
    next: u32 = 0,
    end: u64 = 0,
    state: u64 = 0,

    const most = dsv41.RING_SLACK;

    fn drafts(r: *const Round) []const u32 {
        return r.ids[1..r.rows];
    }
};

/// Drafts that differ from `ids` everywhere from `from` on.
fn others(ids: []const u32, from: usize, out: *[Round.most]u32) []const u32 {
    for (ids, out[0..ids.len], 0..) |id, *o, i| o.* = if (i < from) id else (id + 9) % 256;
    return out[0..ids.len];
}

fn Drive(comptime P: type) type {
    return struct {
        const Self = @This();
        const Verified = struct { round: abi.Round, logits: []const f32 };
        rig: Rig(P) = undefined,
        n: usize = 0,
        /// One request by plain steps: `tokens[t]` follows the prompt and `tokens[0..t]`, picked off `logits[t]`. The rounds
        /// take these tokens too, so their rows have a lone step to be measured against.
        tokens: [follow + 1]u32 = undefined,
        logits: [follow + 1][]const f32 = undefined,
        /// The request in slot 2, which takes the rounds: its tokens so far, its rounds, and whether it runs them again.
        t: usize = 0,
        rounds: std.ArrayList(Round) = .empty,
        done: usize = 0,
        again: bool = false,
        shared: []const f32 = &.{},
        kept: usize = 0,
        refused: usize = 0,

        fn start(self: *Self, slot: u32, n: usize) ![]const f32 {
            var prompt: [40]u32 = undefined;
            for (prompt[0..n], 0..) |*t, i| t.* = @intCast((n * 31 + i * 17 + 5) % 256);
            return self.rig.call(.prefill, &.{slot}, &.{0}, prompt[0..n]);
        }

        fn runSolo(self: *Self, n: usize) !void {
            self.n = n;
            self.logits[0] = try self.start(1, n);
            for (0..follow + 1) |t| {
                self.tokens[t] = argmax(self.logits[t]);
                if (t < follow) self.logits[t + 1] = try self.rig.call(.decode, &.{1}, &.{@intCast(n + t)}, &.{self.tokens[t]});
            }
            self.rig.release(1);
        }

        /// The host's forward of a round: the drafts it copied, or none for the drafter's own. `pos` outlives it.
        fn ask(self: *const Self, mode: abi.Mode, pos: *const u32, drafts: []const u32, cap: u32) abi.Forward {
            return .{ .mode = mode, .rows = 1, .tokens = .of(self.tokens[self.t..][0..1]), .slots = .of(&.{2}), .positions = .of(pos[0..1]), .accept_cap = cap, .draft_ids = .of(drafts) };
        }

        /// A verify left open, in place of one that was.
        fn verify(self: *Self, drafts: []const u32, cap: u32) !Verified {
            const pos: u32 = @intCast(self.n + self.t);
            const f = self.ask(.verify, &pos, drafts, cap);
            var out: abi.ForwardOut = .{};
            const v = P.drafter.verify.?(self.rig.m, &f, &out);
            if (!v.isOk()) {
                std.debug.print("verify: {s}\n", .{v.why.slice()});
                return error.Verify;
            }
            try testing.expectEqual(out.round.n, out.round.rows);
            return .{ .round = out.round, .logits = try self.rig.rowsOf(out.logits, out.round.n) };
        }

        /// Keeps the open verify's first `kept` drafts.
        fn finish(self: *Self, kept: u32) !u64 {
            var out: abi.ForwardOut = .{};
            try testing.expect(P.drafter.finish.?(self.rig.m, kept, &out).isOk());
            return out.round.position;
        }

        fn row(self: *const Self, logits: []const f32, k: usize) []const f32 {
            return logits[k * self.rig.vocab ..][0..self.rig.vocab];
        }

        fn state(self: *const Self) !u64 {
            return digest(self.rig.m.mdl, self.rig.m.slots.get(2).?);
        }

        /// `scenario` on a fresh state, then again on another.
        fn twice(self: *Self, comptime scenario: fn (*Self) anyerror!void) !void {
            self.rounds.clearRetainingCapacity();
            for ([_]bool{ false, true }) |again| {
                self.again = again;
                self.t = 0;
                self.done = 0;
                _ = try self.start(2, self.n);
                try scenario(self);
                self.rig.release(2);
            }
            try testing.expectEqual(self.rounds.items.len, self.done);
        }

        /// A round over the host's `drafts`, or the drafter's own where it has none, settled by the trunk's picks or by the
        /// host, which keeps `keep`. The second time it runs split, with other drafts past the kept ones: the same picks,
        /// the same end and the same state.
        fn round(self: *Self, drafts: []const u32, cap: u32, keep: ?u32) !*const Round {
            if (!self.again) try self.rounds.append(self.rig.arena.allocator(), try self.first(drafts, cap, keep));
            const r = &self.rounds.items[self.done];
            self.done += 1;
            errdefer std.debug.print("drafts: prompt {d}, round {d} at step {d}: {d} rows, {d} drafts kept\n", .{ self.n, self.done - 1, self.t, r.rows, r.kept });
            if (self.again) {
                if (drafts.len == 0) {
                    const drafted = (try self.verify(drafts, cap)).round;
                    try testing.expectEqualSlices(u32, r.ids[0..r.rows], drafted.tokens[0..drafted.n]);
                }
                var ids: [Round.most]u32 = undefined;
                const got = try self.verify(others(r.drafts(), r.kept, &ids), cap);
                try testing.expectEqual(r.rows, got.round.n);
                if (keep == null) for (r.drafts()[0..r.kept], 0..) |id, k| try testing.expectEqual(id, argmax(self.row(got.logits, k)));
                try testing.expectEqual(r.next, argmax(self.row(got.logits, r.kept)));
                try testing.expectEqual(r.end, try self.finish(r.kept));
                try testing.expectEqual(r.state, try self.state());
                for (0..1 + matchingDrafts(self.tokens[self.t + 1 ..], r.drafts()[0..r.kept])) |k| try self.rig.apart.add(self.logits[self.t + 1 + k], self.row(got.logits, k));
            }
            const same = matchingDrafts(self.tokens[self.t + 1 ..], r.drafts()[0..r.kept]);
            self.t += same + 1;
            if (same < r.kept) {
                // The round took a draft the plain steps refuse: go on from the plain tokens.
                self.rig.release(2);
                _ = try self.start(2, self.n);
                for (0..self.t) |t| _ = try self.rig.call(.decode, &.{2}, &.{@intCast(self.n + t)}, &.{self.tokens[t]});
            }
            return r;
        }

        fn first(self: *Self, drafts: []const u32, cap: u32, keep: ?u32) !Round {
            const pos: u32 = @intCast(self.n + self.t);
            var r: Round = .{};
            r.ids[0] = self.tokens[self.t];
            if (keep) |kept| {
                const got = try self.verify(drafts, cap);
                r.rows = got.round.n;
                r.kept = kept;
                r.next = argmax(self.row(got.logits, kept));
                r.end = try self.finish(kept);
            } else {
                const f = self.ask(.decode, &pos, drafts, cap);
                var out: abi.ForwardOut = .{};
                const v = P.drafter.step(self.rig.m, &f, &out);
                if (!v.isOk()) {
                    std.debug.print("round: {s}\n", .{v.why.slice()});
                    return error.Round;
                }
                r.rows = out.round.rows;
                r.kept = out.round.accepted;
                r.next = out.round.next_token;
                r.end = out.round.position;
                try testing.expectEqual(P.last_block.n + 1, r.rows);
                try testing.expectEqualSlices(u32, r.ids[0..1], out.round.tokens[0..1]);
                try testing.expectEqualSlices(u32, P.last_block.ids[0..r.kept], out.round.tokens[1..out.round.n]);
            }
            const ran: []const u32 = if (keep == null) &P.last_block.ids else drafts;
            @memcpy(r.ids[1..r.rows], ran[0 .. r.rows - 1]);
            try testing.expectEqual(pos + 1 + r.kept, r.end);
            r.state = try self.state();
            self.kept += r.kept;
            self.refused += r.rows - 1 - r.kept;
            return r;
        }

        /// The host's copies, right for `good` ids and wrong after them, at every width a verify takes.
        fn copies(self: *Self, comptime sampled: bool) !void {
            for ([_]u32{ 0, 1, 2, 3, 5, 8, 15, 4, 0, 7 }, [_]u32{ 3, 0, 1, 12, 4, 7, 0, 1, 15, 8 }) |good, bad| {
                var ids: [15]u32 = undefined;
                @memcpy(ids[0..good], self.tokens[self.t + 1 ..][0..good]);
                for (ids[good..][0..bad], self.t + 1 + good..) |*id, at| id.* = (self.tokens[@min(at, follow)] + 9) % 256;
                const r = try self.round(ids[0 .. good + bad], 15, if (sampled) good / 2 else null);
                try testing.expectEqual(1 + good + bad, r.rows);
            }
        }

        fn greedyCopies(self: *Self) !void {
            try self.copies(false);
        }

        fn sampledCopies(self: *Self) !void {
            try self.copies(true);
        }

        /// The drafter's own drafts.
        fn own(self: *Self) !void {
            const block: u32 = @intCast(self.rig.m.mdl.dspark.?.block);
            while (self.t + 1 + block <= follow) _ = try self.round(&.{}, block, null);
        }

        /// A verify of `rows` rows for each of its drafts, with that one and all after it changed: the rows before keep their
        /// bytes. Two rows that change places show in the run that changes the later one's token.
        fn prefixes(self: *Self) !void {
            self.t = 0;
            _ = try self.start(2, self.n);
            defer self.rig.release(2);
            var asked: usize = 0;
            var heard: usize = 0;
            for ([_]usize{ 2, 4, 6, Round.most }) |rows| {
                const drafts = self.tokens[1..rows];
                const want = try self.verify(drafts, Round.most);
                for (1..rows) |c| {
                    var ids: [Round.most]u32 = undefined;
                    const got = try self.verify(others(drafts, c - 1, &ids), Round.most);
                    for (0..c) |k| {
                        const at: Row = .{ .arm = "other drafts after it", .width = rows, .step = 0, .row = k };
                        try at.check(self.row(want.logits, k), self.row(got.logits, k));
                    }
                    asked += 1;
                    heard += @intFromBool(!std.mem.eql(f32, self.row(want.logits, c), self.row(got.logits, c)));
                }
            }
            // The changed row itself moves, but these packs' heads give a row a single score, and two scores can meet.
            try testing.expect(2 * heard > asked);
        }

        /// What the host may do around a round: give a verify up, which leaves no trace, cap it, end it at a stop id, ask for
        /// one that cannot start.
        fn edges(self: *Self) !void {
            const m = self.rig.m;
            var out: abi.ForwardOut = .{};
            try testing.expect(!P.drafter.finish.?(m, 0, &out).isOk());
            var left: [2]u64 = undefined;
            for (&left, [_]bool{ false, true }) |*end, given_up| {
                self.t = 0;
                _ = try self.start(2, self.n);
                const pos: u32 = @intCast(self.n);
                if (given_up) {
                    _ = try self.verify(&.{ 1, 2, 3, 4, 5, 6 }, 15);
                    // The state stands past the open rows: a step from before them is refused.
                    try testing.expect(!P.drafter.step(m, &self.ask(.decode, &pos, &.{}, 3), &out).isOk());
                }
                try testing.expectEqual(3, (try self.verify(self.tokens[1..4], 2)).round.n);
                try testing.expectEqual(pos + 3, try self.finish(2));
                end.* = try self.state();
            }
            try testing.expectEqual(left[0], left[1]);
            self.t = 3;
            const pos: u32 = @intCast(self.n + 3);
            var f = self.ask(.decode, &pos, &.{ 1, 300, 2 }, 9);
            f.stop_ids = .of(&.{300});
            try testing.expect(P.drafter.step(m, &f, &out).isOk());
            try testing.expectEqual(2, out.round.rows);
            self.rig.release(2);
            try testing.expectEqual(0, m.slots.count());
        }

        /// A round, then a step beside another request, a different one each time. The rounds after it draft again.
        fn company(self: *Self) !void {
            _ = try self.round(self.tokens[1..4], 3, null);
            const beside: usize = if (self.again) 9 else 5;
            const other = argmax(try self.start(3, beside));
            const got = try self.rig.call(.batched_rows, &.{ 3, 2 }, &.{ @intCast(beside), @intCast(self.n + self.t) }, &.{ other, self.tokens[self.t] });
            self.rig.release(3);
            if (self.again) try (Row{ .arm = "shared step", .width = 2, .step = self.t, .row = 1 }).check(self.shared, self.row(got, 1));
            self.shared = self.row(got, 1);
            self.t += 1;
            try testing.expectEqual(1, self.rig.m.slots.get(2).?.late.items.len);
            for (0..3) |_| try testing.expectEqual(4, (try self.round(&.{}, 3, null)).rows);
        }
    };
}

pub fn run(comptime P: type, comptime pack: anytype, rank: u32) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var off: Drive(P) = .{};
    try off.rig.open(pack, rank, false);
    defer off.rig.close();
    try testing.expect(!P.drafter.active.?(off.rig.m));
    var on: Drive(P) = .{};
    try on.rig.open(pack, rank, true);
    defer on.rig.close();
    try testing.expect(P.drafter.active.?(on.rig.m));
    for (prompts) |c| {
        const n = c.n;
        for ([_]*Drive(P){ &off, &on }) |d| d.rig.m.mdl.ced_min_skip = c.skip;
        try off.runSolo(n);
        try on.runSolo(n);
        // The drafter reads the trunk and changes nothing in it.
        for (off.logits, on.logits, 0..) |a, b, t| try (Row{ .arm = "drafter loaded", .width = 1, .step = t, .row = 0 }).check(a, b);
        try on.prefixes();
        try on.twice(Drive(P).greedyCopies);
        try on.twice(Drive(P).sampledCopies);
        on.kept = 0;
        on.refused = 0;
        try on.twice(Drive(P).own);
        std.debug.print("DRAFTS prompt {d}: {d} kept, {d} refused\n", .{ n, on.kept, on.refused });
        try on.edges();
        try on.twice(Drive(P).company);
    }
    on.rig.apart.print("draft rounds");
}

/// One request's plain steps with the drafter's rows written after each and left for later: every step's logits word for word
/// the same, the windows as close as those of a group, and a prompt behind them writes them first.
pub fn aloneLater(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var rig: Rig(P) = undefined;
    try rig.open(pack, 0, true);
    defer rig.close();
    const mdl = rig.m.mdl;
    const window = mdl.cfg.sliding_window;
    var sc = dsv41.Scope.init(gpa, mdl.s);
    defer sc.deinit();
    for ([_]usize{ 1, 5, window + 3 }) |steps| {
        var rows: [2][dspark.max_stages]A = undefined;
        var said: [2]std.hash.Wyhash = @splat(.init(0));
        for ([_]bool{ true, false }, &rows, &said) |always, *kept, *h| {
            _ = try rig.prompt(1, 3);
            defer rig.release(1);
            const st = rig.m.slots.get(1).?;
            // A last token that rode in the pass before it has its row written, one that was a step of its own waits.
            const waits = st.late.items.len;
            try testing.expect(waits <= 1);
            if (always) try dspark.catchUp(mdl, gpa, &.{st});
            for (0..steps) |t| {
                try add(h, try sc.keep(try dsv41.extendLast(mdl, gpa, st, &.{@intCast((t * 37 + 11) % 96)}, .{})), mdl.s);
                try testing.expectEqual(if (always) 1 else @min(waits + t + 1, window), st.late.items.len);
                if (always) try dspark.catchUp(mdl, gpa, &.{st});
            }
            // Two tokens are no plain step: they write what waits.
            _ = try sc.keep(try dsv41.extendAll(mdl, gpa, st, &.{ 5, 9 }, .{}));
            try testing.expectEqual(0, st.late.items.len);
            for (st.ds, kept[0..st.ds.len]) |*r, *x| x.* = try r.read(&sc, st.n - @min(st.n, window), st.n);
            try dsv41.evalAll(kept[0..st.ds.len]);
        }
        try testing.expectEqual(said[0].final(), said[1].final());
        for (rows[0][0..mdl.dspark.?.stages.len], rows[1][0..mdl.dspark.?.stages.len]) |x, y| {
            const shape = mlx.getShape(x);
            const diff = try @import("deepseek_v41/decode/moe_nax.zig").compare(&sc, x, y, @intCast(shape[0]), @intCast(shape[1]));
            try testing.expect(diff.worst < 0.125);
        }
    }
}

/// Requests that took different numbers of plain batched steps, some more than a window, then draft together: the same
/// drafts as with their windows written after every step. The rows of one write share their products, so a window's value
/// may land one code apart.
pub fn pauses(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var rig: Rig(P) = undefined;
    try rig.open(pack, 0, true);
    defer rig.close();
    const mdl = rig.m.mdl;
    const window = mdl.cfg.sliding_window;
    const plain = [_]usize{ 1, 5, window - 1, window, 3 * window + 5 };
    const N = plain.len;
    const most = plain[N - 1];
    var sc = dsv41.Scope.init(gpa, mdl.s);
    defer sc.deinit();
    var windows: [2][N][dspark.max_stages]A = undefined;
    var blocks: [2][N]Block = @splat(@splat(.{}));
    for (&windows, &blocks, [_]bool{ true, false }) |*kept, *drafted, always| {
        // One request more takes every step, so that none is a lone one.
        var states: [N + 1]*dsv41.State = undefined;
        var waits: [N + 1]usize = undefined;
        for (&states, &waits, 0..) |*st, *w, i| {
            _ = try rig.prompt(@intCast(1 + i), i);
            st.* = rig.m.slots.get(@intCast(1 + i)).?;
            w.* = st.*.late.items.len;
        }
        // A prompt of one token is a plain step, whose row waits. The last of two rode in the pass before it, which wrote its row.
        try testing.expectEqualSlices(usize, &.{ 1, 0 }, waits[0..2]);
        defer for (0..N + 1) |i| rig.release(@intCast(1 + i));
        for (0..most) |t| {
            var here: [N + 1]*dsv41.State = undefined;
            var slots: [N + 1]u32 = undefined;
            var positions: [N + 1]u32 = undefined;
            var ids: [N + 1]u32 = undefined;
            var n: usize = 0;
            for (states, 0..) |st, i| if (i == N or t + plain[i] >= most) {
                here[n] = st;
                slots[n] = @intCast(1 + i);
                positions[n] = @intCast(st.n);
                ids[n] = @intCast((t * 37 + i * 11) % 96);
                n += 1;
            };
            _ = try rig.call(.batched_rows, slots[0..n], positions[0..n], ids[0..n]);
            if (always) try dspark.catchUp(mdl, gpa, here[0..n]);
        }
        for (states[0..N], plain, waits[0..N]) |st, k, w| try testing.expectEqual(if (always) 0 else @min(w + k, window), st.late.items.len);
        try dspark.catchUp(mdl, gpa, states[0..N]);
        for (states[0..N], kept) |st, *rows| {
            for (st.ds, rows[0..st.ds.len]) |*r, *x| x.* = try r.read(&sc, st.n - @min(st.n, window), st.n);
            try dsv41.evalAll(rows[0..st.ds.len]);
        }
        var out: [N]?*Block = undefined;
        for (&out, drafted) |*o, *b| o.* = b;
        try dspark.draft(mdl, gpa, states[0..N], &.{ 3, 14, 15, 92, 65 }, &out, mdl.dspark.?.block);
    }
    for (windows[0], windows[1], blocks[0], blocks[1]) |want, got, a, b| {
        for (want[0..mdl.dspark.?.stages.len], got[0..mdl.dspark.?.stages.len]) |x, y| {
            const shape = mlx.getShape(x);
            const diff = try @import("deepseek_v41/decode/moe_nax.zig").compare(&sc, x, y, @intCast(shape[0]), @intCast(shape[1]));
            try testing.expect(diff.worst < 0.125);
        }
        try testing.expectEqual(mdl.dspark.?.block, b.n);
        try testing.expectEqualSlices(u32, a.ids[0..a.n], b.ids[0..b.n]);
    }
}

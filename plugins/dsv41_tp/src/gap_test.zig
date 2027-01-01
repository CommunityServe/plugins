//! What a lone request's draft round begins before the host has read the round before (gap.zig): the tokens and the state of rounds that begin
//! nothing, whatever comes in between.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const device = kit.mlx_device;
const dsv41 = @import("deepseek_v41/deepseek_v41.zig");
const dspark = @import("deepseek_v41/dspark.zig");
const round = @import("deepseek_v41/round.zig");
const gap = @import("deepseek_v41/gap.zig");
const drawn = @import("deepseek_v41/drawn.zig");
const sampled = @import("deepseek_v41/sampled.zig");
const pair_test = @import("pair_test.zig");
const batch_test = @import("batch_test.zig");
const digest = @import("draft_test.zig").digest;
const testing = std.testing;

const A = mlx.mlx_array;
const Parts = gap.Parts;
const freed: Parts = .{ .freed = true };

const Kind = union(enum) {
    /// A round that may verify every draft.
    draft,
    /// One the server lets verify this many.
    cap: u32,
    /// The draft at this place is a stop word.
    stop: u32,
    /// The server rests its drafts.
    plain,
    /// The host copied drafts.
    copy,
    /// Another request's round.
    other,
    /// Another request's prompt.
    prompt,
    /// The request is cancelled, and comes again.
    cancel,
};
/// Every draft may be verified.
const whole = [_]Kind{ .draft, .draft, .draft, .copy, .draft, .draft, .prompt, .draft, .draft, .other, .draft, .draft, .cancel, .draft, .draft, .draft };
/// Rounds are cut to every count of rows, by the server and by a stop word at every place, and rest in plain steps.
const cut = [_]Kind{ .draft, .{ .cap = 2 }, .{ .cap = 1 }, .plain, .plain, .draft, .{ .stop = 0 }, .draft, .{ .stop = 1 }, .draft, .{ .stop = 2 }, .plain, .draft, .draft };
const most = 16;

/// What is planted where a round has begun work behind it.
const Fault = enum { none, token, place };

fn Story(comptime P: type) type {
    return struct {
        const Self = @This();
        plan: []const Kind,
        parts: Parts = .{},
        /// Its prompt's length; 0: a CPU pair without layers, whose states are made up.
        n: usize = 0,
        law: sampled.Law = .{},
        fault: Fault = .none,
        rounds: [2][most]abi.Round = @splat(@splat(.{})),
        left: [2][most]u64 = @splat(@splat(0)),
        counts: [2]gap.Counts = @splat(.{}),
        /// Rounds of the drafter that read none of its drafts.
        bare: [2]u32 = @splat(0),

        fn begin(o: *const Self, m: *P.Model, slot: u32) !u32 {
            if (o.n == 0) {
                const st = try P.start(m, slot);
                st.n = 1;
                try st.hist.append(st.gpa, 7);
                return 1;
            }
            var ids: [513]u32 = undefined;
            for (ids[0..o.n], 0..) |*t, i| t.* = @intCast((i * 37 + 11 + slot) % 96);
            _ = mlx.mlx_array_free(try P.forward(m, slot, ids[0..o.n], 0, .last_row, null));
            return @intCast(o.n);
        }

        pub fn run(o: *Self, r: usize, m: *P.Model) !void {
            P.early.set(true);
            defer P.early.set(true);
            gap.set(o.parts);
            defer gap.set(gap.shipped);
            m.ahead.clear();
            o.bare[r] = 0;
            const block = m.mdl.dspark.?.block;
            var at: [2]u32 = undefined;
            var next: [2]u32 = .{ 2, 5 };
            for (&at, 0..) |*p, i| p.* = try o.begin(m, @intCast(300 + i));
            for (o.plan, o.rounds[r][0..o.plan.len], o.left[r][0..o.plan.len], 0..) |kind, *got, *left, k| {
                switch (kind) {
                    .prompt => if (o.n > 0) {
                        _ = try o.begin(m, 302);
                        try testing.expect(!m.first.there);
                        P.table.release_slot.?(m, 302);
                    },
                    .cancel => {
                        P.table.release_slot.?(m, 300);
                        try testing.expect(!m.first.there and !m.ahead.sent);
                        at[0] = try o.begin(m, 300);
                        next[0] = 2;
                    },
                    else => {},
                }
                const i: usize = @intFromBool(kind == .other);
                const slot: u32 = @intCast(300 + i);
                var stop: [1]u32 = undefined;
                if (kind == .stop) {
                    var b: round.Block = .{};
                    if (m.ahead.n == 1) try dspark.read(m.ahead.picked, &.{&b}, block);
                    stop[0] = b.ids[kind.stop];
                }
                const f: abi.Forward = .{
                    .mode = .verify,
                    .rows = 1,
                    .tokens = .of(next[i..][0..1]),
                    .slots = .of((&slot)[0..1]),
                    .positions = .of(at[i..][0..1]),
                    .accept_cap = switch (kind) {
                        .plain => 0,
                        .cap => |c| c,
                        else => @intCast(block),
                    },
                    .draft_ids = if (kind == .copy) .of(&.{ 3, 3 }) else .{},
                    .stop_ids = if (kind == .stop) .of(&stop) else .{},
                    .draft_temperature = o.law.temperature,
                    .top_p = o.law.top_p,
                    .top_k = o.law.top_k,
                    .min_p = o.law.min_p,
                    .draft_seed = o.law.seed +% k,
                };
                var out: abi.ForwardOut = .{};
                const v = if (o.law.temperature > 0) P.drafter.step_group.?(m, @ptrCast(&f), @ptrCast(&out), 1) else P.drafter.step(m, &f, &out);
                if (!v.isOk()) {
                    std.debug.print("gap: round {d}: {s}\n", .{ k, v.why.slice() });
                    return error.Round;
                }
                got.* = out.round;
                if (f.accept_cap > 0 and f.draft_ids.len == 0) {
                    // Behind drafts nobody believed in a plain step comes: nothing is begun for a round that will not be. Behind all others it is.
                    const ends = kind == .stop and stop[0] == got.next_token;
                    try testing.expectEqual(@as(usize, @intFromBool(got.rows > 1 and !ends)), m.ahead.n);
                    if (got.rows == 1) {
                        try testing.expect(!m.ahead.sent);
                        o.bare[r] += 1;
                    }
                }
                next[i] = got.next_token;
                at[i] = @intCast(got.position);
                const st = m.slots.get(slot).?;
                try testing.expectEqual(got.position, st.n);
                try o.plant(m, k);
                left.* = if (o.n > 0) try digest(m.mdl, st) else 0;
            }
            for ([_]u32{ 300, 301 }) |slot| P.table.release_slot.?(m, slot);
            m.ahead.clear();
            m.first.clear();
            o.counts[r] = gap.counts().*;
        }

        fn plant(o: *const Self, m: *P.Model, k: usize) !void {
            if (o.fault == .none or k != 1) return;
            var sc = dsv41.Scope.init(testing.allocator, m.s);
            defer sc.deinit();
            switch (o.fault) {
                .none => {},
                .token => dsv41.hold(&m.ahead.free.id, try sc.ints(&.{6000}, &.{1})),
                .place => dsv41.hold(&m.ahead.free.pos, try sc.i(6000)),
            }
        }

        /// The ranks ran the same rounds, and everything begun is taken or thrown.
        fn agrees(o: *const Self) !void {
            try testing.expectEqualDeep(o.rounds[0], o.rounds[1]);
            try testing.expectEqualDeep(o.counts[0], o.counts[1]);
            try o.ran(0);
        }

        /// A part that is on began wherever it could, one that is off nowhere, and nothing begun was lost.
        fn ran(o: *const Self, r: usize) !void {
            const c = &o.counts[r];
            try testing.expect(c.drafts.whole());
            try testing.expectEqual(if (o.parts.freed) c.drafts.could else 0, c.drafts.begun);
            if (!o.parts.joined) try testing.expectEqual(0, c.joined);
        }

        /// The tokens a request got in a row, up to a cancel.
        fn words(o: *const Self, out: *[most * 8]u32) []const u32 {
            var n: usize = 0;
            for (o.plan, o.rounds[0][0..o.plan.len]) |kind, got| {
                if (kind == .cancel) break;
                if (kind == .other) continue;
                @memcpy(out[n..][0..got.n], got.tokens[0..got.n]);
                n += got.n;
            }
            return out[0..n];
        }
    };
}

/// Both ranks on the CPU without a layer: the token, the count and the drafts behind them, greedy and drawn. A row whose draw the GPU leaves to the
/// host throws the drafts, on both ranks alike.
pub fn cpuRounds(comptime P: type, pair: *pair_test.Pair(P)) !void {
    // Use greedy draft IDs to isolate the timing of the trunk's sampled picks.
    // The CPU settles drawn proposals on the host. law_test exercises those.
    drawn.set(false);
    defer drawn.set(true);
    const laws = [_]sampled.Law{ .{}, .{ .temperature = 1.5 }, .{ .temperature = 1.5, .top_p = 0.7 }, .{ .temperature = 1.5, .top_k = 3 }, .{ .temperature = 3, .min_p = 0.5 }, .{ .temperature = 1.5, .top_p = 0.2 } };
    var left_open: u32 = 0;
    var bare: u32 = 0;
    var kept: u32 = 0;
    for (laws, 0..) |law, l| for ([_][]const Kind{ &whole, &cut, &@as([most]Kind, @splat(.draft)) }, 0..) |plan, w| for (0..if (l == 0) 1 else 3) |seed| {
        errdefer std.debug.print("gap: law {d}, plan {d}, seed {d}\n", .{ l, w, seed });
        var one = law;
        one.seed = 100 * seed + 1;
        var want: Story(P) = .{ .plan = plan, .law = one };
        try pair.settle(&want);
        var got: Story(P) = .{ .plan = plan, .law = one, .parts = freed };
        try pair.settle(&got);
        try want.agrees();
        try got.agrees();
        try testing.expectEqualDeep(want.rounds, got.rounds);
        try testing.expectEqualStrings(pair_test.Group.calls[0].items, pair_test.Group.calls[1].items);
        const c = &got.counts[0];
        try testing.expect(c.drafts.begun == c.drafts.could and c.drafts.taken > 0 and c.drafts.thrown > 0);
        try testing.expect(want.counts[0].drafts.could == c.drafts.could and want.counts[0].drafts.begun == 0);
        // The last round's, if it began any, are always thrown.
        if (w == 2) left_open += c.drafts.thrown -| 1;
        for (&got.rounds[0]) |*x| kept += x.accepted;
        try testing.expectEqual(want.bare[0], got.bare[0]);
        bare += got.bare[0];
    };
    std.debug.print("GAP {d} drafts kept, {d} times the host drew a row and the drafts went\n", .{ kept, left_open });
    try testing.expect(kept > 0 and left_open > 0 and bare > 0);
    // The GPU's word or place is not the host's.
    for ([_]Fault{ .token, .place }) |fault| {
        var bad: Story(P) = .{ .plan = &@as([4]Kind, @splat(.draft)), .parts = freed, .fault = fault };
        try pair.settle(&bad);
        for (bad.counts) |c| {
            try testing.expectEqual(1, c.drafts.wrong);
            try testing.expect(!c.drafts.whole());
        }
    }
}

fn runs() bool {
    return mlx.metalKernelsAvailable() and !mlx.virtualGpu() and device.naxAvailable();
}

/// One reply, as far as both runs got: a round's end lies elsewhere once a draft was refused in one of them alone.
fn sameWords(want: anytype, got: @TypeOf(want)) !void {
    var a: [most * 8]u32 = undefined;
    var b: [most * 8]u32 = undefined;
    const x = want.words(&a);
    const y = got.words(&b);
    const same = @min(x.len, y.len);
    try testing.expect(same > 0);
    try testing.expectEqualSlices(u32, x[0..same], y[0..same]);
}

/// One rank over a whole model, behind prompts around the window and longer: nothing that began early changes a token or the state.
/// `fused`: the pack has the formats of the joined kernels. Any other keeps its drafts too.
pub fn contexts(comptime P: type, comptime pack: anytype, fused: bool) !void {
    if (!runs()) return error.SkipZigTest;
    var rig: batch_test.Rig(P) = undefined;
    try rig.open(pack, 0, true);
    defer rig.close();
    const window = rig.m.mdl.cfg.sliding_window;
    for ([_]usize{ 2, window - 2, window - 1, window, window + 1, 16, 127, 128, 129, 513 }) |n| for ([_][]const Kind{ &whole, &cut }) |plan| for ([_]sampled.Law{ .{}, .{ .temperature = 1, .top_p = 0.9, .seed = 3 } }) |law| {
        errdefer std.debug.print("gap: behind {d} tokens, plan of {d}, temperature {d}\n", .{ n, plan.len, law.temperature });
        const Run = Story(P);
        var want: Run = .{ .plan = plan, .n = n, .law = law };
        try want.run(0, rig.m);
        var got: Run = .{ .plan = plan, .n = n, .law = law, .parts = freed };
        try got.run(0, rig.m);
        try got.ran(0);
        try testing.expectEqualDeep(want.rounds[0], got.rounds[0]);
        try testing.expectEqualSlices(u64, &want.left[0], &got.left[0]);
        const d = &got.counts[0].drafts;
        try testing.expect(d.taken > 0 and d.thrown > 0);
        // The drafter on the joined kernels, from the host's place and from the GPU's: the same drafts. The reply is today's.
        errdefer std.debug.print("gap: the drafter on the joined kernels\n", .{});
        var host: Run = .{ .plan = plan, .n = n, .law = law, .parts = .{ .joined = true } };
        try host.run(0, rig.m);
        var gpu: Run = .{ .plan = plan, .n = n, .law = law, .parts = .{ .joined = true, .freed = true } };
        try gpu.run(0, rig.m);
        for ([_]*const Run{ &host, &gpu }) |x| {
            try x.ran(0);
            try testing.expectEqual(fused, x.counts[0].joined > 0);
        }
        try testing.expectEqualDeep(host.rounds[0], gpu.rounds[0]);
        try testing.expectEqualSlices(u64, &host.left[0], &gpu.left[0]);
        if (!fused) {
            try testing.expectEqualDeep(want.rounds[0], host.rounds[0]);
            try testing.expectEqualSlices(u64, &want.left[0], &host.left[0]);
        }
        // A round's draws hang on its number, so only the greedy reply can be laid beside today's; a stop word's place hangs on the drafts.
        if (law.temperature == 0 and plan.ptr == &whole) try sameWords(&want, &host);
    };
}

/// Two ranks over a whole model: the same rounds, and one order of link calls. `fused` as in `contexts`.
pub fn ranks(comptime P: type, comptime pack: anytype, fused: bool) !void {
    if (!runs()) return error.SkipZigTest;
    var pair: pair_test.Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    const cutting = [_]Kind{ .draft, .draft, .{ .cap = 1 }, .plain, .draft };
    for ([_][]const Kind{ &@as([3]Kind, @splat(.draft)), &cutting }) |plan| {
        var want: Story(P) = .{ .plan = plan, .n = 16 };
        try pair.settle(&want);
        try want.agrees();
        for ([_]Parts{ freed, gap.shipped }) |parts| {
            errdefer std.debug.print("gap: {any}, plan of {d}\n", .{ parts, plan.len });
            var got: Story(P) = .{ .plan = plan, .n = 16, .parts = parts };
            try pair.settle(&got);
            try got.agrees();
            try testing.expectEqualStrings(pair_test.Group.calls[0].items, pair_test.Group.calls[1].items);
            try testing.expectEqual(parts.joined and fused, got.counts[0].joined > 0);
            // The joined launches may draft otherwise.
            if (parts.joined and fused) continue;
            try testing.expectEqualDeep(want.rounds, got.rounds);
            try testing.expectEqual(want.left, got.left);
        }
    }
}

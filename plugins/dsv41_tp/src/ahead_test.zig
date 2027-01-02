//! More layers than layer 0 of a plain step begun behind the step before (`Dsv41Model.ahead`): the tokens and the state of layer 0 alone,
//! with the launches of wider steps.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const device = kit.mlx_device;
const dsv41 = @import("deepseek_v41/deepseek_v41.zig");
const late_rows = @import("deepseek_v41/late_rows.zig");
const last_rows = @import("deepseek_v41/prompt/last_rows.zig");
const engram_decode = @import("deepseek_v41/decode/engram_decode.zig");
const host_watch = @import("deepseek_v41/host_watch.zig");
const pair_test = @import("pair_test.zig");
const inside_test = @import("inside_test.zig");
const attn = @import("deepseek_v41/decode/decode.zig").attn;
const draft_test = @import("draft_test.zig");
const Group = pair_test.Group;
const testing = std.testing;
const gpa = std.heap.c_allocator;

const A = mlx.mlx_array;

/// What a step that takes begun layers can get wrong: the compressing layer's row (layer 2 in the release) is not taken, or those of layers 1
/// and 2 are exchanged.
const Fault = enum {
    none,
    late_row,
    swapped,

    fn plant(f: Fault, st: *const dsv41.State, b: *dsv41.Begun) void {
        switch (f) {
            .none => {},
            .late_row => {
                var was: dsv41.Untouched = .of(st, b.layers);
                for (1..b.layers) |li| if (st.layers[li].comp != null) std.mem.swap(dsv41.Moved, &b.moved[li], &was.was[li]);
                for (&was.was) |*v| v.clear();
            },
            .swapped => std.mem.swap(dsv41.Moved, &b.moved[1], &b.moved[2]),
        }
    }
};

/// The state's side alone, on rows made up for each layer, so it needs no GPU: `n` layers of a step begun, then let go or
/// taken, at every parity of the pool and past the window's end. A fault in what they moved must show.
pub fn states(mdl: *dsv41.Dsv41Model) !void {
    try twice(mdl);
    for ([_]usize{ 2, 4 }) |want| for (1..40) |before| {
        const n = @min(want, mdl.n_layers - 1);
        for ([_]Fault{ .none, .late_row, .swapped }) |fault| {
            // Layer 2 is the first with more than a window.
            if (fault != .none and n < 3) continue;
            var plain = try dsv41.initState(mdl, gpa);
            defer plain.deinit();
            var st = try dsv41.initState(mdl, gpa);
            defer st.deinit();
            for (0..before) |t| for ([_]*dsv41.State{ &plain, &st }) |x| try draft_test.step(mdl, x, t, t);
            const old = try draft_test.digest(mdl, &st);
            var begun: dsv41.Begun = .{};
            defer begun.clear();
            // One for a token that does not come, then the right one.
            for ([_]usize{ 1000, before }) |id| {
                begun.clear();
                var was: dsv41.Untouched = .of(&st, n);
                try draft_test.layers(mdl, &st, before, id, 0, n);
                was.back(&st, &begun.moved);
                begun.layers = n;
                try testing.expectEqual(n, begun.layers);
                try testing.expectEqual(old, try draft_test.digest(mdl, &st));
            }
            fault.plant(&st, &begun);
            begun.adopt(&st);
            try draft_test.layers(mdl, &st, before, before, n, st.layers.len);
            try st.hist.append(gpa, @intCast(before));
            st.n += 1;
            try draft_test.step(mdl, &plain, before, before);
            const right = try draft_test.digest(mdl, &plain) == try draft_test.digest(mdl, &st);
            try testing.expectEqual(fault == .none, right);
        }
    };
}

/// A step on wrong rows behind a begun part, then the state put back and the step run on the right ones: the state of a step that ran
/// once. `slip`: a part of what the step moved is left behind, which must show.
fn twice(mdl: *dsv41.Dsv41Model) !void {
    for (1..40) |at| for ([_]enum { none, group, rows }{ .none, .group, .rows }) |slip| {
        var plain = try dsv41.initState(mdl, gpa);
        defer plain.deinit();
        var st = try dsv41.initState(mdl, gpa);
        defer st.deinit();
        for (0..at) |t| for ([_]*dsv41.State{ &plain, &st }) |x| try draft_test.step(mdl, x, t, t);
        const old = try draft_test.digest(mdl, &st);
        var before: dsv41.Before = try .of(gpa, &st);
        defer before.deinit(gpa);
        try draft_test.step(mdl, &st, at, 1000);
        // Layers of the step behind it, on the wrong token.
        var begun: dsv41.Begun = .{};
        defer begun.clear();
        const n = @min(4, mdl.n_layers - 1);
        var was: dsv41.Untouched = .of(&st, n);
        try draft_test.layers(mdl, &st, at + 1, 2000, 0, n);
        was.back(&st, &begun.moved);
        const last = for (st.layers, 0..) |*ls, li| {
            if (ls.comp != null) break li;
        } else unreachable;
        switch (slip) {
            .none => {},
            .group => before.layers[last] = .{ .comp = before.layers[last].comp, .idx_k = before.layers[last].idx_k },
            .rows => before.layers[last].comp += 1,
        }
        before.back(&st);
        const same = try draft_test.digest(mdl, &st) == old;
        if (slip == .none) try testing.expect(same);
        if (slip != .none) {
            // An open group is there at every second step only.
            if (slip == .rows) try testing.expect(!same);
            continue;
        }
        for (0..3) |t| for ([_]*dsv41.State{ &plain, &st }) |x| try draft_test.step(mdl, x, at + t, at + t);
        try testing.expectEqual(try draft_test.digest(mdl, &plain), try draft_test.digest(mdl, &st));
    };
}

/// The steps where something comes between: a token that was not the pick, another request's step before, a stop token whose
/// turn goes on.
const Events = struct { count: usize, wrong: usize = none, other: usize = none, stop: usize = none };
const none = 99;
const most_steps = 12;
const slots = [_]u32{ 1, 2, 3 };
/// Between any two of them layers are begun and taken.
const every: Events = .{ .count = most_steps, .wrong = 4, .other = 7, .stop = 9 };

/// Plain steps as the host's rounds, a round with drafts behind them, and a request that ends with layers begun.
fn Steps(comptime P: type) type {
    return struct {
        prompt: []const u32,
        /// Each rank's layers.
        layers: [2]usize,
        /// The launches of wider steps, which the steps are compared with.
        wider: bool = false,
        /// Planted in the layers each step begins.
        fault: Fault = .none,
        drafts: bool,
        /// Behind them a round whose drafts are refused, and a step that takes no begun layers.
        refused: bool = false,
        events: Events,
        /// Greedy steps, steps with the host's sampler, or forwards with that sampler behind each. The last two draw alike.
        how: enum { greedy, sampled, serial } = .greedy,
        /// A step that runs again draws anew: the fault that a seed must not show.
        redraws: bool = false,
        /// From this step on the drive no longer hands the second table's rows over. The step's error is `run`'s.
        broken: usize = none,
        ids: [2][most_steps]u32 = @splat(@splat(0)),
        left: [2][most_steps + 1]u64 = @splat(@splat(0)),
        last: [2]abi.Round = @splat(.{}),
        behind: [2][2]abi.Round = @splat(@splat(.{})),
        /// The prompts whose last id rode in the chunk before it (last_rows.zig): no pass of a row alone.
        rode: [2]usize = @splat(0),
        tally: [2]P.early.Tally = undefined,

        pub fn run(o: *@This(), r: usize, m: *P.Model) !void {
            P.early.set(true);
            defer P.early.set(true);
            pair_test.widerLaunches(o.wider);
            defer pair_test.widerLaunches(false);
            m.mdl.ahead = o.layers[r];
            defer m.mdl.ahead = P.early.most_ahead;
            m.ahead.clear();
            defer m.ahead.clear();
            const n: u32 = @intCast(o.prompt.len);
            const rode = last_rows.ran[0];
            for (slots) |slot| _ = mlx.mlx_array_free(try P.forward(m, slot, o.prompt, 0, .last_row, null));
            o.rode[r] = last_rows.ran[0] - rode;
            var id: u32 = 5;
            var dice: pair_test.Dice = .{ .temperature = 1.5, .s = m.s, .rank = if (o.how == .serial) 0 else r };
            for (0..o.events.count) |t| {
                if (t == o.events.wrong) id = (id + 9) % 96;
                // Another request's step, then a wide one of two others.
                if (t == o.events.other) {
                    _ = mlx.mlx_array_free(try P.forward(m, 2, &.{3}, n, .last_row, null));
                    _ = mlx.mlx_array_free(try P.together(m, &.{ 2, 3 }, &.{ 4, 6 }, .last_row));
                }
                const pos: u32 = n + @as(u32, @intCast(t));
                var stops: [256]u32 = undefined;
                for (&stops, 0..) |*s, i| s.* = @intCast(i);
                if (t == o.broken) {
                    const table = &m.mdl.engrams[1].table;
                    table.w_off = 1 << 40;
                    engram_decode.forget();
                }
                if (o.how == .serial) {
                    m.first.clear();
                    const row = try dsv41.extendLast(m.mdl, gpa, m.slots.get(1).?, &.{id}, .{});
                    defer _ = mlx.mlx_array_free(row);
                    id = try dice.read(row);
                    o.ids[r][t] = id;
                    o.left[r][t] = try draft_test.digest(m.mdl, m.slots.get(1).?);
                    continue;
                }
                var f: abi.Forward = .{ .mode = .decode, .rows = 1, .tokens = .of(&.{id}), .slots = .of(&.{1}), .positions = .of(&.{pos}), .accept_cap = 0, .stop_ids = if (t == o.events.stop) .of(&stops) else .{} };
                const sampler = if (comptime P.early.samples) P.early.Sampler{ .ctx = &dice, .pick = &pair_test.Dice.pick } else {};
                if (!o.redraws) dice.at = t;
                if (comptime P.early.samples) if (o.how == .sampled) {
                    f.sampler = &sampler;
                };
                var out: abi.ForwardOut = .{};
                if (o.broken != none) try P.plain(m, &f, &out) else try testing.expect(P.drafter.step(m, &f, &out).isOk());
                if (o.fault != .none and m.first.there) o.fault.plant(m.slots.get(1).?, &m.first.begun);
                try testing.expectEqual(pos + 1, out.round.position);
                id = out.round.next_token;
                if (t == o.events.stop and id < stops.len) try testing.expect(!m.first.there);
                o.ids[r][t] = id;
                o.left[r][t] = try draft_test.digest(m.mdl, m.slots.get(1).?);
            }
            o.tally[r] = m.slots.get(1).?.tally;
            if (o.drafts) {
                const f: abi.Forward = .{ .mode = .decode, .rows = 1, .tokens = .of(&.{id}), .slots = .of(&.{1}), .positions = .of(&.{n + @as(u32, @intCast(o.events.count))}), .accept_cap = 3 };
                var out: abi.ForwardOut = .{};
                try testing.expect(P.drafter.step(m, &f, &out).isOk());
                o.last[r] = out.round;
                id = out.round.next_token;
            }
            if (o.refused) for (&o.behind[r], [_]u32{ 3, 0 }) |*round, cap| {
                const pos: u32 = @intCast(m.slots.get(1).?.n);
                const f: abi.Forward = .{ .mode = .decode, .rows = 1, .tokens = .of(&.{id}), .slots = .of(&.{1}), .positions = .of(&.{pos}), .accept_cap = cap, .draft_ids = if (cap > 0) .of(&.{ 91, 17, 64 }) else .{} };
                var out: abi.ForwardOut = .{};
                try testing.expect(P.drafter.step(m, &f, &out).isOk());
                round.* = out.round;
                id = out.round.next_token;
            };
            if (o.refused) try testing.expect(o.behind[r][0].rows == 4 and o.behind[r][0].accepted < 3);
            o.left[r][o.events.count] = try draft_test.digest(m.mdl, m.slots.get(1).?);
            for (slots) |slot| P.table.release_slot.?(m, slot);
        }

        /// `rank`'s tokens and states are those of `want`.
        fn same(o: *const @This(), want: *const @This(), rank: usize) !void {
            try testing.expectEqual(want.ids[rank], o.ids[rank]);
            try testing.expectEqual(want.left[rank], o.left[rank]);
            try testing.expectEqualDeep(want.last[rank], o.last[rank]);
            try testing.expectEqualDeep(want.behind[rank], o.behind[rank]);
        }

        /// The same where late rows did not come: every step on begun layers ran again, and there were some.
        fn expectAgain(o: *const @This(), want: *const @This(), rank: usize) !void {
            try o.same(want, rank);
            const t = o.tally[rank];
            try testing.expectEqual(o.events.count, t.step.ran);
            try testing.expect(t.again > 1);
            try testing.expectEqual(t.step.taken, t.again);
        }

        /// `same`, and its count of begun layers is right.
        fn expect(o: *const @This(), want: *const @This(), rank: usize, most: usize) !void {
            try o.same(want, rank);
            const t = o.tally[rank];
            try testing.expectEqual(0, t.again);
            const e = o.events;
            try testing.expectEqualDeep(P.early.Tally.Count{ .ran = @intCast(e.count), .begun = @intCast(e.count), .taken = @intCast(e.count - o.lost(rank)) }, t.step);
            try testing.expectEqual(e.count * @min(o.layers[rank], most), t.layers);
        }

        /// Every step begins. Not taken: the first and those behind an event. A stop id past the list ends nothing.
        fn lost(o: *const @This(), rank: usize) usize {
            const e = o.events;
            const stopped = e.stop < e.count and o.ids[rank][e.stop] < 256;
            return 1 + @as(usize, @intFromBool(e.wrong < e.count)) + @intFromBool(e.other < e.count) + @intFromBool(stopped);
        }

        /// The layers that `run` built for a row alone, of `layers` a pass, with those thrown away: as many as were begun and not taken. A fresh
        /// prompt's last id is such a pass too where it does not ride in the chunk before it.
        fn lone(o: *const @This(), rank: usize, layers: usize, most: usize) usize {
            return o.passes(rank) * layers + (o.lost(rank) + @intFromBool(o.refused)) * @min(o.layers[rank], most);
        }

        /// The greedy steps of one row that ran, a step that ran again twice: each has a head of its own.
        fn plain(o: *const @This(), rank: usize) usize {
            return o.events.count + @intFromBool(o.refused) + o.tally[rank].again;
        }

        fn passes(o: *const @This(), rank: usize) usize {
            return slots.len - o.rode[rank] + o.events.count + @intFromBool(o.events.other < o.events.count) + @intFromBool(o.refused);
        }

        /// Those of `lone` whose launches leave the wait to MLX: a step whose host waits for the tables, up to the last one's layer.
        fn patient(o: *const @This(), rank: usize, mdl: *const dsv41.Dsv41Model, most: usize) usize {
            const taken = o.events.count - o.lost(rank);
            return pair_test.patient(mdl, o.passes(rank) - taken, taken, @min(o.layers[rank], most));
        }
    };
}

fn promptOf(out: []u32) void {
    for (out, 0..) |*t, i| t.* = @intCast((i * 37 + 11) % 96);
}

/// `most`: the layers the pack lets a step begin. Two ranks, whose link needs a pass for each call behind the first that is new,
/// so the steps are few. `lazy` has them all.
pub fn steps(comptime P: type, comptime pack: anytype, most: usize, events: Events, layers: []const usize) !void {
    if (comptime !P.early.hooked) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var pair: pair_test.Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    var prompt: [33]u32 = undefined;
    promptOf(&prompt);
    const model = pair.ranks[0].mdl;
    const drafts = model.dspark != null and events.stop != none;
    try testing.expectEqual(most, dsv41.aheadLayers(model));
    var want: Steps(P) = .{ .prompt = &prompt, .layers = .{ 1, 1 }, .wider = true, .drafts = drafts, .events = events };
    try pair.settle(&want);
    for (layers) |n| {
        var got: Steps(P) = .{ .prompt = &prompt, .layers = .{ n, n }, .drafts = drafts, .events = events };
        try pair.settle(&got);
        for (0..2) |r| try got.expect(&want, r, most);
        try testing.expectEqualStrings(Group.calls[0].items, Group.calls[1].items);
    }
    // Unlike numbers that nobody compared: the ranks' calls part.
    var unlike: Steps(P) = .{ .prompt = &prompt, .layers = .{ 4, 2 }, .drafts = drafts, .events = events };
    for (pair.ranks, 0..) |m, r| {
        Group.begin(r);
        unlike.run(r, m) catch {};
    }
    if (std.mem.eql(u8, Group.calls[0].items, Group.calls[1].items)) return error.FaultNotSeen;
}

pub const few: Events = .{ .count = 4 };
/// Every event once, on two ranks.
pub const each: Events = .{ .count = 6, .wrong = 2, .other = 4, .stop = 4 };

/// A pair where late rows are not there in time on rank 0, on rank 1, on both, at every step that has some: a wrong token, another
/// request and a stop in between. It ends by a round with drafts, or as a request that is cancelled: let go with layers begun, whose rows
/// are still to come. The next run then starts behind it. Tokens and states of a drive that is never slow, and the same calls on both ranks.
pub fn stuck(comptime P: type, comptime pack: anytype) !void {
    if (comptime !P.early.hooked) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var pair: pair_test.Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    defer late_rows.planted = .none;
    defer late_rows.stuck_on = @splat(true);
    var prompt: [33]u32 = undefined;
    promptOf(&prompt);
    var want: [2]Steps(P) = undefined;
    for (&want, [_]bool{ false, true }) |*w, drafts| {
        w.* = .{ .prompt = &prompt, .layers = .{ 1, 1 }, .wider = true, .drafts = drafts, .events = each };
        try pair.settle(w);
    }
    late_rows.planted = .stuck;
    for ([_][2]bool{ .{ true, false }, .{ false, true }, .{ true, true } }) |on| for (&want) |*w| {
        errdefer std.debug.print("ahead, late rows not there in time: rank 0 {}, rank 1 {}, drafts {}\n", .{ on[0], on[1], w.drafts });
        late_rows.stuck_on = on;
        var got: Steps(P) = .{ .prompt = &prompt, .layers = .{ 4, 4 }, .drafts = w.drafts, .events = each };
        try pair.settle(&got);
        for (0..2) |r| try got.expectAgain(w, r);
        try testing.expectEqualStrings(Group.calls[0].items, Group.calls[1].items);
    };
}

/// Sampled steps of a pair with 1, 2 and 4 layers begun, whatever comes between: the tokens and states of forwards and the same draws. The same where
/// late rows are not there in time, so that steps run again: each keeps its draw, or a seed's words would hang on the drive.
pub fn drawn(comptime P: type, comptime pack: anytype, most: usize) !void {
    if (comptime !P.early.samples) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var pair: pair_test.Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    if (pair.ranks[0].mdl.head_part.upper != null) try pair.share();
    defer late_rows.planted = .none;
    var prompt: [33]u32 = undefined;
    promptOf(&prompt);
    var want: Steps(P) = .{ .prompt = &prompt, .layers = .{ 1, 1 }, .drafts = false, .events = each, .how = .serial };
    try pair.settle(&want);
    // The draws are no fixed word: most differ from the one before.
    var unlikes: usize = 0;
    for (want.ids[0][1..each.count], want.ids[0][0 .. each.count - 1]) |x, y| unlikes += @intFromBool(x != y);
    try testing.expect(unlikes > each.count / 2);
    for ([_]usize{ 1, 2, 4 }) |n| {
        errdefer std.debug.print("ahead, sampled: {d} layers begun\n", .{n});
        var got: Steps(P) = .{ .prompt = &prompt, .layers = .{ n, n }, .drafts = false, .events = each, .how = .sampled };
        try pair.settle(&got);
        for (0..2) |r| try got.expect(&want, r, most);
        try testing.expectEqualStrings(Group.calls[0].items, Group.calls[1].items);
    }
    if (pair.ranks[0].mdl.engrams.len < 2) return;
    late_rows.planted = .stuck;
    for ([_]bool{ false, true }) |redraws| {
        var got: Steps(P) = .{ .prompt = &prompt, .layers = .{ 4, 4 }, .drafts = false, .events = each, .how = .sampled, .redraws = redraws };
        try pair.settle(&got);
        if (!redraws) {
            for (0..2) |r| try got.expectAgain(&want, r);
        } else if (std.meta.eql(got.ids, want.ids)) return error.FaultNotSeen;
    }
}

/// `lazy` for sampled steps: the row and the token cross in front of the late row, and a host held until the begun layers have run changes nothing.
pub fn drawnHeld(comptime P: type, comptime pack: anytype) !void {
    if (comptime !P.early.samples) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var pair: pair_test.Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    defer P.early.host_waits = false;
    P.early.eager_link = false;
    P.dist.* = .{ .rank = 0, .world_size = 2, .all_sum = Echo.call(false), .all_gather = Echo.call(true) };
    var prompt: [97]u32 = undefined;
    promptOf(&prompt);
    const m = pair.ranks[0];
    const most = dsv41.aheadLayers(m.mdl);
    var want: Steps(P) = .{ .prompt = &prompt, .layers = .{ 1, 1 }, .drafts = false, .events = every, .how = .serial };
    try want.run(0, m);
    for ([_]usize{ 1, 2, 4 }) |n| for ([_]bool{ false, true }) |held| {
        P.early.host_waits = held;
        errdefer std.debug.print("ahead, sampled, a link with the GPU: {d} layers of a step begun, host held {}\n", .{ n, held });
        var got: Steps(P) = .{ .prompt = &prompt, .layers = .{ n, n }, .drafts = false, .events = every, .how = .sampled };
        try got.run(0, m);
        try got.expect(&want, 0, most);
    };
}

/// A link whose other rank sends what this one does, on the stream and at the time the server's link runs.
pub const Echo = struct {
    pub fn call(comptime gathers: bool) *const fn (?*anyopaque, abi.Array, *abi.Array) callconv(.c) abi.Verdict {
        return &struct {
            fn f(_: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
                const s = mlx.mlx_default_cpu_stream_new();
                defer _ = mlx.mlx_stream_free(s);
                const a: A = .{ .ctx = x.ctx };
                var o = mlx.mlx_array_new();
                const rc = if (gathers) blk: {
                    const two = mlx.mlx_vector_array_new_data(&[_]A{ a, a }, 2);
                    defer _ = mlx.mlx_vector_array_free(two);
                    break :blk mlx.mlx_concatenate_axis(&o, two, 0, s);
                } else mlx.mlx_add(&o, a, a, s);
                if (rc != 0) return .refuse(.failed, "echo");
                out.* = .{ .ctx = o.ctx };
                return .ok;
            }
        }.f;
    }
};

/// One rank over `Echo`: here the pick, the begun layers and the late row meet in the order they have on the pair. Every number of
/// layers with every event, also with the host held until the begun layers have run, as MLX may hold it in a submission. `brakes`: behind a late
/// row the pack's step may have more tasks than MLX lets wait, so that its brake may hold the host until the row is there.
pub fn lazy(comptime P: type, comptime pack: anytype, most: usize, brakes: bool) !void {
    if (comptime !P.early.hooked) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var pair: pair_test.Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    defer P.early.host_waits = false;
    defer late_rows.planted = .none;
    P.early.eager_link = false;
    P.dist.* = .{ .rank = 0, .world_size = 2, .all_sum = Echo.call(false), .all_gather = Echo.call(true) };
    var prompt: [97]u32 = undefined;
    promptOf(&prompt);
    const m = pair.ranks[0];
    const drafts = m.mdl.dspark != null;
    try testing.expectEqual(most, dsv41.aheadLayers(m.mdl));
    var want: Steps(P) = .{ .prompt = &prompt, .layers = .{ 1, 1 }, .wider = true, .drafts = drafts, .events = every };
    try want.run(0, m);
    for ([_]usize{ 1, 2, 4 }) |n| for ([_]bool{ false, true }) |held| {
        P.early.host_waits = held;
        defer P.early.host_waits = false;
        errdefer std.debug.print("ahead, a link with the GPU: {d} layers of a step begun, host held {}\n", .{ n, held });
        var got: Steps(P) = .{ .prompt = &prompt, .layers = .{ n, n }, .drafts = drafts, .events = every };
        try got.run(0, m);
        try got.expect(&want, 0, most);
    };
    for ([_]Fault{ .late_row, .swapped }) |fault| {
        var bad: Steps(P) = .{ .prompt = &prompt, .layers = .{ 4, 4 }, .fault = fault, .drafts = drafts, .events = every };
        bad.run(0, m) catch continue;
        if (std.meta.eql(bad.left[0], want.left[0])) return error.FaultNotSeen;
    }
    if (m.mdl.engrams.len < 2) return;
    // Rows 20 ms late, and the second table's only once the host has submitted the whole step: the same words. Then the faults.
    for ([_]@TypeOf(late_rows.planted){ .slow, .host_first, .exchanged, .old, .unread, .stuck }) |plant| {
        late_rows.planted = plant;
        defer late_rows.planted = .none;
        late_rows.hosts = .{};
        errdefer std.debug.print("ahead, late rows: plant '{t}'; {f}\n", .{ plant, stood(&late_rows.hosts) });
        var got: Steps(P) = .{ .prompt = &prompt, .layers = .{ 4, 4 }, .drafts = drafts, .events = every };
        const ran = got.run(0, m);
        switch (plant) {
            .slow, .host_first => {
                try ran;
                try got.expect(&want, 0, most);
                if (plant == .slow) continue;
                const h = &late_rows.hosts;
                std.debug.print("ahead, late rows: {f}\n", .{stood(h)});
                try testing.expect(h.came > 0);
                if (h.at(.evaluating) + h.at(.building) > 0) return error.WeHoldTheHost;
                if (h.at(.submitting) > 0 and !brakes) return error.MlxHoldsTheHost;
                if (h.slow > 0) return error.MacTooSlow;
            },
            .unread, .stuck => {
                try ran;
                try got.expectAgain(&want, 0);
            },
            else => {
                try ran;
                if (std.meta.eql(got.left[0], want.left[0])) return error.FaultNotSeen;
            },
        }
    }
    // A table that can no longer be read ends the round, as in a step that begins nothing.
    const table = &m.mdl.engrams[1].table;
    const w_off = table.w_off;
    defer table.w_off = w_off;
    var bad: Steps(P) = .{ .prompt = &prompt, .layers = .{ 4, 4 }, .drafts = drafts, .events = every, .broken = 2 };
    try testing.expectError(error.EngramRead, bad.run(0, m));
    m.first.clear();
    for (slots) |slot| P.table.release_slot.?(m, slot);
}

/// Where the host stood while a late row waited for it to submit the step.
fn stood(h: *const host_watch.Ends) std.fmt.Alt(*const host_watch.Ends, tell) {
    return .{ .data = h };
}

fn tell(h: *const host_watch.Ends, w: *std.Io.Writer) !void {
    try w.print("the host submitted the step first {d} times, was held {d} times in MLX's submission, {d} in an evaluation of ours, {d} elsewhere, was at work but late {d} times", .{ h.came, h.at(.submitting), h.at(.evaluating), h.at(.building), h.slow });
}

/// Plain steps over `Echo`, whose sums run on the CPU's stream: with the launches that ring and wait themselves, begun layers or not, the
/// tokens and state of the same steps on MLX's launches, in steps thrown away and behind refused drafts too. Both arrays of every sum of every
/// layer cross that way, and no other, but for the waits where a host stops for a table (`patient`), and the head's floors, one a greedy step alone.
pub fn inside(comptime P: type, comptime pack: anytype, most: usize) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    try inside_test.needFastFences();
    const counts = kit.blocks.fence_inside.counts;
    if (counts() == null) return error.MlxWithoutThePatch;
    var pair: pair_test.Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    try pair.share();
    P.early.eager_link = false;
    P.dist.* = .{ .rank = 0, .world_size = 2, .all_sum = Echo.call(false), .all_gather = Echo.call(true) };
    var prompt: [97]u32 = undefined;
    promptOf(&prompt);
    const m = pair.ranks[0];
    try testing.expect(m.mdl.dspark != null);
    defer inside_test.Way.both.set();
    var want: Steps(P) = undefined;
    for ([_]inside_test.Way{ .{}, .{ .rings = true }, .{ .waits = true }, .both, .both }, [_]usize{ 1, 1, 1, 1, 4 }, 0..) |way, n, k| {
        way.set();
        var got: Steps(P) = .{ .prompt = &prompt, .layers = .{ n, n }, .drafts = true, .events = every, .refused = true };
        const before = counts().?;
        try got.run(0, m);
        const now = counts().?;
        if (k == 0) want = got;
        try got.expect(&want, 0, most);
        try testing.expectEqual(slots.len, got.rode[0]);
        const sums: u64 = 2 * got.lone(0, m.mdl.n_layers, most);
        const waited = sums - 2 * got.patient(0, m.mdl, most);
        std.debug.print("INSIDE {d} layers begun: {d} rung, {d} waited for, of {d} sums\n", .{ n, now[1] - before[1], now[0] - before[0], sums });
        const heads = got.plain(0);
        try testing.expectEqual([2]u64{ heads + if (way.waits) waited else 0, heads + if (way.rings) sums else 0 }, [2]u64{ now[0] - before[0], now[1] - before[1] });
    }
}

/// A pair whose halves of the head share their floors against the same pair without: the same tokens and states, and on both ranks one gather more for
/// every plain step that ran, and for nothing else. Not for layers begun and thrown away, a round with drafts, a prompt or steps with other users; once
/// more for a step that ran again because one rank had no late row.
pub fn floors(comptime P: type, comptime pack: anytype, most: usize) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var pair: pair_test.Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    try pair.share();
    defer late_rows.planted = .none;
    defer late_rows.stuck_on = @splat(true);
    var prompt: [33]u32 = undefined;
    promptOf(&prompt);
    for ([_]bool{ false, true }) |slow| {
        late_rows.planted = if (slow) .stuck else .none;
        late_rows.stuck_on = .{ false, true };
        var runs: [2]Steps(P) = undefined;
        var calls: [2][2]usize = undefined;
        for (&runs, &calls, [_]bool{ false, true }) |*o, *n, on| {
            for (pair.ranks) |m| m.mdl.head_part.shares = on;
            o.* = .{ .prompt = &prompt, .layers = .{ 4, 4 }, .drafts = true, .refused = true, .events = each };
            try pair.settle(o);
            try testing.expectEqualStrings(Group.calls[0].items, Group.calls[1].items);
            const mine = Group.calls[0].items;
            n.* = .{ std.mem.countScalar(u8, mine, 'S'), std.mem.countScalar(u8, mine, 'G') };
        }
        for (0..2) |r| {
            if (slow) try runs[1].expectAgain(&runs[0], r) else try runs[1].expect(&runs[0], r, most);
            try testing.expectEqual(runs[0].tally[r].again, runs[1].tally[r].again);
            try testing.expect(slow or runs[1].lost(r) > 1);
        }
        std.debug.print("ahead, floors: {d} gathers a run without, {d} with, {d} steps ran twice\n", .{ calls[0][1], calls[1][1], runs[1].tally[0].again });
        try testing.expectEqual(calls[0][0], calls[1][0]);
        try testing.expectEqual(calls[0][1] + runs[1].plain(0), calls[1][1]);
    }
}

/// Plain steps over `Echo` on the release's wo_a and lists: with wo_a that asks for the splits first, without the splits that hold no key, and with both,
/// the tokens and state of the same steps without them; every layer of a row alone counted, those thrown away too.
pub fn splits(comptime P: type, comptime pack: anytype, most: usize) !void {
    if (comptime !P.early.hooked) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var pair: pair_test.Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    P.early.eager_link = false;
    P.dist.* = .{ .rank = 0, .world_size = 2, .all_sum = Echo.call(false), .all_gather = Echo.call(true) };
    var prompt: [97]u32 = undefined;
    promptOf(&prompt);
    const m = pair.ranks[0];
    try testing.expectEqual(dsv41.Made{ .first = true, .live = true }, m.mdl.dec.made);
    defer m.mdl.dec.made = .{ .first = true, .live = true };
    // A pass at `p`: layer 0 has no list, in 1 and 2 it holds half the tokens, in 3 and 4 all.
    const emptyAt = struct {
        fn at(p: usize) usize {
            var n: usize = 0;
            for ([_]usize{ 2, 2, 1, 1 }) |ratio| n += 8 - attn.liveSplits(128, 512, p, (p + 1) / ratio);
            return n;
        }
    }.at;
    const lists = &dsv41.lone_lists;
    var want: Steps(P) = undefined;
    for ([_]dsv41.Made{ .{}, .{ .first = true }, .{ .live = true }, .{ .first = true, .live = true }, .{ .first = true, .live = true } }, [_]usize{ 1, 1, 1, 1, 4 }, 0..) |made, n, k| {
        m.mdl.dec.made = made;
        var got: Steps(P) = .{ .prompt = &prompt, .layers = .{ n, n }, .drafts = true, .events = every, .refused = true };
        lists.firsts, lists.empty, lists.left = .{ 0, 0, 0 };
        try got.run(0, m);
        if (k == 0) want = got;
        try got.expect(&want, 0, most);
        try testing.expectEqual(slots.len, got.rode[0]);
        const lone = got.lone(0, m.mdl.n_layers, most);
        std.debug.print("SPLITS {any}: first {d}, empty {d}, left out {d}, {d} layers\n", .{ made, lists.firsts, lists.empty, lists.left, lone });
        try testing.expectEqual(if (made.first) lone else 0, lists.firsts);
        // The steps, the other request's one, and the one behind the refused drafts. The prompts' last rows ride, so their lists are the chunk's.
        var all: usize = emptyAt(prompt.len) + emptyAt(got.behind[0][1].position - 1);
        for (0..every.count) |t| all += emptyAt(prompt.len + t);
        // Of the layers thrown away, 1 and 2 have lists: five or six empty splits each.
        const begun = @min(n, most);
        const thrown = (lone - got.passes(0) * m.mdl.n_layers) / begun;
        const more = lists.empty - all;
        if (begun > 1) try testing.expect(more >= 10 * thrown and more <= 12 * thrown) else try testing.expectEqual(0, more);
        try testing.expectEqual(if (made.live) lists.empty else 0, lists.left);
    }
}

/// A pair where one rank, either of them, has no copy of its half of the head, or cannot share its floor: behind the load both do what the lesser can,
/// their link calls are alike, without the gathers of the floors, and the tokens and states are those of the pair that shares.
pub fn unlikeHeads(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var pair: pair_test.Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    try pair.share();
    var prompt: [33]u32 = undefined;
    promptOf(&prompt);
    const plan: Steps(P) = .{ .prompt = &prompt, .layers = .{ 1, 1 }, .drafts = false, .events = few };
    var want = plan;
    try pair.settle(&want);
    const gathers = std.mem.countScalar(u8, Group.calls[0].items, 'G');
    for ([_]P.Floors{ .no_kernels, .no_room, .unserved }) |word| for (0..2) |rank| {
        errdefer std.debug.print("heads unlike: rank {d} says {t}\n", .{ rank, word });
        for (pair.ranks) |m| try pair_test.Pair(P).copyHead(m);
        const owned = [2]usize{ pair.ranks[0].mdl.owned.items.len, pair.ranks[1].mdl.owned.items.len };
        if (word != .no_kernels) dsv41.dropUpper(pair.ranks[rank].mdl);
        try pair.shareUnlike(rank, word);
        for (pair.ranks, owned) |m, n| {
            try testing.expect(!m.mdl.head_part.shares);
            try testing.expectEqual(word == .no_kernels, m.mdl.head_part.upper != null);
            // The copy's two arrays are gone, not only out of use.
            try testing.expectEqual(if (word == .no_kernels) n else n - 2, m.mdl.owned.items.len);
        }
        var got = plan;
        try pair.settle(&got);
        for (0..2) |r| try got.same(&want, r);
        try testing.expectEqualStrings(Group.calls[0].items, Group.calls[1].items);
        try testing.expectEqual(gathers - want.plain(0), std.mem.countScalar(u8, Group.calls[0].items, 'G'));
    };
}

/// Layer 0's stream and mix for a token that the GPU picked, out of the embedding in its copies: the words of the first of two rows, which
/// take the small launches.
pub fn entry(m: *dsv41.Dsv41Model) !void {
    const hc = m.cfg.dsv4_hc_mult;
    const d = m.cfg.hidden_size;
    var own = dsv41.Scope.init(gpa, m.s);
    defer own.deinit();
    const n = 97;
    const table = try gpa.alloc(f32, n * d);
    defer gpa.free(table);
    var rnd: std.Random.DefaultPrng = .init(1228);
    for (table) |*v| v.* = rnd.random().floatNorm(f32);
    m.act = .bfloat16;
    m.embed = .{ .w = try own.astype(try own.keep(mlx.mlx_array_new_data(table.ptr, &[_]c_int{ n, @intCast(d) }, 2, .float32)), .bfloat16) };
    for ([_]i32{ 0, 1, 48, n - 1 }) |id| {
        var words: [3][2]A = @splat(@splat(.{ .ctx = null }));
        defer for (&words) |*w| for (w) |*x| dsv41.hold(x, .{ .ctx = null });
        dsv41.lone_start.ran = @splat(0);
        // The last: another token, which must show.
        for (&words, [_][]const i32{ &.{ id - 1, 6 }, &.{id - 1}, &.{5} }) |*w, ids| {
            var held: [4]A = @splat(.{ .ctx = null });
            defer for (&held) |*x| dsv41.hold(x, .{ .ctx = null });
            const sp = dsv41.spansOf(&held, 1, 1, 1, 0);
            var sc = dsv41.Scope.init(gpa, m.s);
            defer sc.deinit();
            // Ids that no host has seen yet.
            try dsv41.enterTokens(&sc, m, &sp, try sc.add(try sc.ints(ids, &.{@intCast(ids.len)}), try sc.ints(&.{1}, &.{1})));
            for (w, [_]A{ sp.xs[0], sp.pres[0] }) |*x, y| dsv41.hold(x, try sc.keep(try flat(&sc, try sc.slice(y, 0, 0, 1))));
            try dsv41.evalAll(w);
        }
        try testing.expectEqual(2, dsv41.lone_start.ran[1]);
        for ([_]usize{ 2 * hc * d, 4 * hc }, 0..) |size, i| {
            const want = words[0][i];
            const got = words[1][i];
            try testing.expectEqual(size, mlx.mlx_array_size(want) * mlx.mlx_array_itemsize(want));
            try testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
            try testing.expectEqualSlices(u8, mlx.mlx_array_data_uint8(want).?[0..size], mlx.mlx_array_data_uint8(got).?[0..size]);
        }
        if (std.mem.eql(u8, mlx.mlx_array_data_uint8(words[0][0]).?[0 .. 2 * d], mlx.mlx_array_data_uint8(words[2][0]).?[0 .. 2 * d])) return error.FaultNotSeen;
    }
}

fn flat(sc: *dsv41.Scope, x: A) !A {
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_contiguous(&y, x, false, sc.s));
    return y;
}

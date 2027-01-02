//! Many users' index work, a kind of launch at a time (group_index.zig): the words and the states of the same steps user by user, whatever the
//! users' lengths and whoever joins or leaves, with planted faults that must show. On a Mac's GPU only.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const device = kit.mlx_device;
const dsv41 = @import("deepseek_v41/deepseek_v41.zig");
const group_index = @import("deepseek_v41/group_index.zig");
const idx_score = @import("deepseek_v41/decode/idx_score.zig");
const round_forms = @import("deepseek_v41/round_forms.zig");
const Rig = @import("batch_test.zig").Rig;
const draft_test = @import("draft_test.zig");
const pair_test = @import("pair_test.zig");
const batch = @import("deepseek_v41/batch.zig");
const most_slots = @import("deepseek_v41/round.zig").max_slots;
const testing = std.testing;

/// What a run leaves: each step's logits, and each user's state behind it.
const Run = struct {
    logits: std.ArrayList([]const f32) = .empty,
    states: std.ArrayList(State) = .empty,
    /// Layers whose index work went by kind, and the steps of enough users.
    ran: u32 = 0,
    wide: u32 = 0,

    const State = struct { step: usize, user: usize, at: usize, parts: []const u64 };

    fn same(a: *const Run, b: *const Run) bool {
        return a.differs(b, false) == 0;
    }

    /// How many logit rows and state parts are not `b`'s; with `tell`, a line for each of the first ones.
    fn differs(a: *const Run, b: *const Run, tell: bool) usize {
        if (a.logits.items.len != b.logits.items.len or a.states.items.len != b.states.items.len) return std.math.maxInt(usize);
        var n: usize = 0;
        for (a.logits.items, b.logits.items, 0..) |x, y, call| {
            if (std.mem.eql(u8, std.mem.sliceAsBytes(x), std.mem.sliceAsBytes(y))) continue;
            var other: usize = 0;
            var first: usize = x.len;
            var far: f32 = 0;
            for (x, y, 0..) |v, w, i| if (@as(u32, @bitCast(v)) != @as(u32, @bitCast(w))) {
                other += 1;
                first = @min(first, i);
                far = @max(far, @abs(v - w));
            };
            if (tell and n < 12) std.debug.print("  logits of call {d}: {d} of {d} numbers, the first at {d}, up to {d} apart\n", .{ call, other, x.len, first, far });
            n += 1;
        }
        for (a.states.items, b.states.items) |x, y| for (x.parts, y.parts, 0..) |v, w, i| if (v != w) {
            const each = draft_test.layer_parts.len;
            const layers = (x.parts.len - 3) / each;
            const name = if (i < layers * each) draft_test.layer_parts[i % each] else ([_][]const u8{ "drafter's windows", "drafter's late rows", "history" })[i - layers * each];
            if (tell and n < 24) std.debug.print("  state behind step {d}, user {d} at {d}: layer {d}, {s}\n", .{ x.step, x.user, x.at, i / each, name });
            n += 1;
        };
        return n;
    }
};

/// `n` users and what they bring.
const Case = struct {
    n: usize,
    /// Rows a user: 1 is a plain step; more, a round of as many less one drafts.
    rows: usize = 1,
    /// Prompts of `least` to `least + spread` tokens; user 2's has `odd`, if not 0.
    least: usize = 24,
    spread: usize = 30,
    odd: usize = 0,
    steps: usize = 6,

    /// Whether a user comes to over 128 keys, from which this pack cuts blocks, in the layers with a key a token.
    fn long(c: Case) bool {
        return @max(c.odd, c.least) > 100;
    }

    fn length(c: Case, user: usize) usize {
        if (user == 2 and c.odd != 0) return c.odd;
        return c.least + user * 7 % (c.spread + 1);
    }
};

fn token(user: usize, i: usize) u32 {
    return @intCast((user * 31 + i * 17 + 5) % 256);
}

fn slotOf(user: usize) u32 {
    return @intCast(200 + user);
}

fn prefill(rig: anytype, c: Case, user: usize) !void {
    var ids: [160]u32 = undefined;
    const len = c.length(user);
    for (ids[0..len], 0..) |*t, i| t.* = token(user, i);
    _ = try rig.call(.prefill, &.{slotOf(user)}, &.{0}, ids[0..len]);
}

/// The users' steps, their index work by kind if `on`. Behind step 1 one user leaves, at step 3 another joins, at 4 the order turns.
fn follow(comptime P: type, rig: *Rig(P), on: bool, c: Case) !Run {
    const a = rig.arena.allocator();
    const nd = P.drafter;
    var out: Run = .{};
    rig.m.ahead.clear();
    group_index.set(on);
    defer group_index.set(true);
    const wide = rig.m.mdl.batch.group_slots;
    rig.m.mdl.batch.group_slots = @max(wide, c.n);
    defer rig.m.mdl.batch.group_slots = wide;
    var users: [most_slots]usize = undefined;
    for (users[0..c.n], 0..) |*u, i| u.* = i;
    for (0..c.n) |u| try prefill(rig, c, u);
    defer for (0..c.n + 1) |u| rig.release(slotOf(u));
    var n = c.n;
    for (0..c.steps) |t| {
        if (t == 2 and n > 2) {
            rig.release(slotOf(users[1]));
            std.mem.copyForwards(usize, users[1 .. n - 1], users[2..n]);
            n -= 1;
        }
        if (t == 3 and n < c.n) {
            try prefill(rig, c, c.n);
            users[n] = c.n;
            n += 1;
        }
        if (t == 4) std.mem.swap(usize, &users[0], &users[n - 1]);
        out.wide += @intFromBool(n >= group_index.least);
        var slots: [most_slots]u32 = undefined;
        var pos: [most_slots]u32 = undefined;
        var ids: [most_slots][8]u32 = undefined;
        for (users[0..n], slots[0..n], pos[0..n], ids[0..n]) |u, *slot, *p, *id| {
            slot.* = slotOf(u);
            p.* = @intCast(rig.m.slots.get(slot.*).?.n);
            for (id, 0..) |*x, i| x.* = token(u + 3, p.* + i);
        }
        if (c.rows == 1) {
            var first: [most_slots]u32 = undefined;
            for (first[0..n], ids[0..n]) |*x, id| x.* = id[0];
            try out.logits.append(a, try rig.call(.batched_rows, slots[0..n], pos[0..n], first[0..n]));
        } else {
            var fs: [most_slots]abi.Forward = undefined;
            var outs: [most_slots]abi.ForwardOut = @splat(.{});
            var keep: [most_slots]u32 = undefined;
            for (fs[0..n], 0..) |*f, i| {
                // Users bring unlike counts of rows.
                const drafts = @min(c.rows - 1, 1 + (i + t) % c.rows);
                f.* = .{ .mode = .verify, .rows = 1, .slots = .of(slots[i..][0..1]), .tokens = .of(ids[i][0..1]), .positions = .of(pos[i..][0..1]), .accept_cap = @intCast(drafts), .draft_ids = .of(ids[i][1..][0..drafts]), .settles_round = true };
                keep[i] = @intCast((i + 2 * t) % (drafts + 1));
            }
            try testing.expect(nd.verify_group.?(rig.m, &fs, &outs, @intCast(n)).isOk());
            // The round cuts the drafts to its rows, and keeps none that it did not verify.
            var rows: usize = 0;
            for (outs[0..n], keep[0..n]) |o, *k| {
                rows += o.round.n;
                k.* = @min(k.*, o.round.n - 1);
            }
            try testing.expect(rows <= batch.split_rows);
            for (outs[0..n]) |o| try out.logits.append(a, try rig.rowsOf(o.logits, o.round.n));
            try testing.expect(nd.finish_group.?(rig.m, &slots, &keep, &outs, @intCast(n)).isOk());
        }
        for (slots[0..n], users[0..n]) |slot, u| {
            const st = rig.m.slots.get(slot).?;
            var parts: std.ArrayList(u64) = .empty;
            try draft_test.digests(rig.m.mdl, st, a, &parts);
            try out.states.append(a, .{ .step = t, .user = u, .at = st.n, .parts = parts.items });
        }
    }
    out.ran = group_index.ran;
    return out;
}

pub fn words(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var rig: Rig(P) = undefined;
    try rig.open(pack, 0, true);
    defer rig.close();
    const cases = [_]Case{
        .{ .n = 4 },
        .{ .n = 8 },
        .{ .n = 9 },
        .{ .n = 16 },
        .{ .n = 32 },
        // One user with fewer keys than picks, one whose caches begin larger, one past the length from which blocks are cut, one without a key.
        .{ .n = 9, .odd = 5 },
        .{ .n = 9, .odd = 90 },
        .{ .n = 9, .odd = 140 },
        .{ .n = 9, .odd = 1 },
        // Rounds with drafts.
        .{ .n = 4, .rows = 5 },
        .{ .n = 9, .rows = 4 },
        .{ .n = 16, .rows = 6 },
        .{ .n = 9, .rows = 6, .odd = 1 },
        .{ .n = 9, .rows = 8, .odd = 59 },
        // Caches that are full on the way: MLX's appends grow them from 64 rows, those of half the keys behind 128 tokens.
        .{ .n = 8, .least = 58, .spread = 4 },
        .{ .n = 9, .rows = 6, .least = 58, .spread = 4 },
        .{ .n = 9, .least = 61, .odd = 126 },
        // One long user among short ones in rounds, users on both sides of that length, all of them past it.
        .{ .n = 9, .rows = 8, .odd = 140 },
        .{ .n = 9, .least = 118, .spread = 36 },
        .{ .n = 16, .rows = 6, .least = 118, .spread = 36 },
        .{ .n = 9, .rows = 6, .least = 130, .spread = 24 },
        // Groups past the usual width, as many rows as a round takes.
        .{ .n = 33, .rows = 6 },
        .{ .n = 48, .odd = 1 },
        .{ .n = 64, .rows = 6, .odd = 140 },
        .{ .n = 65, .rows = 5 },
        .{ .n = 96, .rows = 4, .least = 118, .spread = 36 },
        .{ .n = 128, .rows = 3 },
        .{ .n = 192, .rows = 2, .odd = 140 },
    };
    defer group_index.setLong(true);
    var layers: u32 = 0;
    for (rig.m.mdl.layers[0..rig.m.mdl.n_layers]) |*ly| layers += @intFromBool(ly.idx != null);
    // Every case, whatever the one before gave.
    var bad: usize = 0;
    for (cases) |c| for ([_]bool{ false, true }) |together| {
        // The setting changes nothing where no user is long.
        if (together and !c.long()) continue;
        group_index.setLong(together);
        const want = try follow(P, &rig, false, c);
        const got = try follow(P, &rig, true, c);
        const n = want.differs(&got, false);
        // Without it a step with a user of over 128 keys leaves the layers with a key a token as they are.
        const due = got.wide * layers;
        const ran = if (together or !c.long()) got.ran == due else got.ran > 0 and got.ran < due;
        if (n == 0 and ran and want.ran == 0) continue;
        bad += 1;
        std.debug.print("group index: {any}, long ones too: {}: {d} differences, {d} layers by kind, at most {d}{s}\n", .{ c, together, n, got.ran, due, if (ran) "" else ", NOT THE LAYERS DUE" });
        _ = want.differs(&got, true);
        // Once more each: does it stay?
        const today = try follow(P, &rig, false, c);
        const again = try follow(P, &rig, true, c);
        std.debug.print("  again: user by user against itself {d}, by kind against user by user {d}, against itself {d}\n", .{ want.differs(&today, false), want.differs(&again, false), got.differs(&again, false) });
    };
    try faults(P, &rig);
    try testing.expectEqual(0, bad);
}

/// A different merge, rope or weight layout must preserve every logit and the state the next round reads.
pub fn forms(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    defer round_forms.use(round_forms.all);
    round_forms.set(&.{.heads_blocks});
    var rig: Rig(P) = undefined;
    try rig.open(pack, 0, true);
    defer rig.close();
    try testing.expect(rig.m.mdl.batch.wide_proj != null);
    // Compare the two BF16 layouts bit for bit. batch.zig checks the codes product against BF16.
    rig.m.mdl.batch.wide_proj.?.reference_kept = true;
    try testing.expect(for (rig.m.mdl.layers) |ly| {
        if (ly.wq_b.blocks.ctx != null) break true;
    } else false);
    const exact = [_]round_forms.Form{ .one_merge, .rope_in, .heads_blocks };
    const sets = [_][]const round_forms.Form{ exact[0..1], exact[1..2], exact[2..3], &exact };
    var bad: usize = 0;
    // Two, three and four blocks of users, one user without a key, one with more keys than the others. Then groups whose merge takes several launches.
    for ([_]Case{
        .{ .n = 16, .rows = 6 },  .{ .n = 24, .rows = 5, .odd = 1 }, .{ .n = 32, .rows = 6 }, .{ .n = 9, .rows = 8, .odd = 140 },
        .{ .n = 33, .rows = 6 },  .{ .n = 48, .rows = 6, .odd = 1 }, .{ .n = 64, .rows = 6 }, .{ .n = 96, .rows = 4, .odd = 140 },
        .{ .n = 128, .rows = 3 }, .{ .n = 192, .rows = 2 },
    }) |c| {
        round_forms.set(&.{});
        const want = try follow(P, &rig, true, c);
        for (sets) |these| {
            round_forms.set(these);
            const got = try follow(P, &rig, true, c);
            const n = want.differs(&got, false);
            if (n == 0) continue;
            bad += 1;
            std.debug.print("round forms {any}, {any}: {d} differences\n", .{ these, c, n });
            _ = want.differs(&got, true);
        }
    }
    try testing.expectEqual(0, bad);
    round_forms.set(&.{.compress_once});
    _ = try follow(P, &rig, true, .{ .n = 16, .rows = 6 });
}

/// Rounds of 16 users on a pair that deals their index work out, with the forms of a round's order (`round_forms.Form.abreast`, `.heads_in_wait`): the numbers
/// and states of the rounds without them, and each form ran in every round.
pub fn order(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const Rounds = struct {
        const n = 16;
        const count = 2;
        abreast: bool,
        in_wait: bool,
        /// Hashes by rank, round and user: the logits of the round, then the state behind it.
        logits: [2][count][n]u64 = undefined,
        states: [2][count][n]u64 = undefined,

        pub fn run(o: *@This(), rank: usize, m: *P.Model) !void {
            m.ahead.clear();
            const c: Case = .{ .n = n };
            for (0..n) |u| {
                var ids: [64]u32 = undefined;
                for (ids[0..c.length(u)], 0..) |*t, i| t.* = token(u, i) % 96;
                _ = mlx.mlx_array_free(try P.forward(m, slotOf(u), ids[0..c.length(u)], 0, .last_row, null));
            }
            defer for (0..n) |u| P.table.release_slot.?(m, slotOf(u));
            for (0..count) |t| {
                var slots: [n]u32 = undefined;
                var pos: [n]u32 = undefined;
                var ids: [n][6]u32 = undefined;
                var keep: [n]u32 = undefined;
                var fs: [n]abi.Forward = undefined;
                var outs: [n]abi.ForwardOut = @splat(.{});
                for (&fs, 0..) |*f, u| {
                    slots[u] = slotOf(u);
                    pos[u] = @intCast(m.slots.get(slots[u]).?.n);
                    for (&ids[u], 0..) |*x, i| x.* = token(u + 3, pos[u] + i) % 96;
                    // Between three and six rows each, 40 and more together.
                    const drafts = 2 + (u + t) % 4;
                    f.* = .{ .mode = .verify, .rows = 1, .slots = .of(slots[u..][0..1]), .tokens = .of(ids[u][0..1]), .positions = .of(pos[u..][0..1]), .accept_cap = @intCast(drafts), .draft_ids = .of(ids[u][1..][0..drafts]), .settles_round = true };
                    keep[u] = @intCast((u + 2 * t) % (drafts + 1));
                }
                const dealt = group_index.shared_ran;
                const ran = .{ batch.abreast_ran, group_index.heads_ran };
                try testing.expect(P.drafter.verify_group.?(m, &fs, &outs, n).isOk());
                try testing.expect(group_index.shared_ran > dealt);
                try testing.expectEqual(o.abreast, batch.abreast_ran != ran[0]);
                try testing.expectEqual(o.in_wait, group_index.heads_ran != ran[1]);
                for (&outs, 0..) |*x, u| {
                    const y: mlx.mlx_array = .{ .ctx = x.logits.ctx };
                    defer _ = mlx.mlx_array_free(y);
                    try mlx.check(mlx.mlx_array_eval(y));
                    const bytes = mlx.mlx_array_data_uint8(y) orelse return error.NoData;
                    o.logits[rank][t][u] = std.hash.Wyhash.hash(0, bytes[0 .. mlx.mlx_array_size(y) * mlx.mlx_array_itemsize(y)]);
                }
                try testing.expect(P.drafter.finish_group.?(m, &slots, &keep, &outs, n).isOk());
                for (slots, 0..) |slot, u| o.states[rank][t][u] = try draft_test.digest(m.mdl, m.slots.get(slot).?);
            }
        }
    };
    var pair: pair_test.Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    group_index.least_spared = 0;
    defer group_index.least_spared = group_index.least_spared_default;
    defer round_forms.use(round_forms.all);
    const both = round_forms.bit(.abreast) | round_forms.bit(.heads_in_wait);
    round_forms.use(round_forms.all & ~both);
    var want: Rounds = .{ .abreast = false, .in_wait = false };
    try pair.settle(&want);
    var bad: usize = 0;
    for ([_]u16{ round_forms.bit(.abreast), round_forms.bit(.heads_in_wait), both }) |mask| {
        errdefer std.debug.print("round order: forms 0x{x}\n", .{mask});
        round_forms.use(round_forms.all & ~both | mask);
        var got: Rounds = .{ .abreast = round_forms.on(.abreast), .in_wait = round_forms.on(.heads_in_wait) };
        try pair.settle(&got);
        const same = std.meta.eql(want.logits, got.logits) and std.meta.eql(want.states, got.states);
        if (!same) std.debug.print("round order: forms 0x{x} leave other numbers\n", .{mask});
        bad += @intFromBool(!same);
    }
    try testing.expectEqual(0, bad);
}

/// A kernel with a mistake shows, so the launches by kind are looked at.
fn faults(comptime P: type, rig: *Rig(P)) !void {
    const p = dsv41.patched;
    const b = dsv41.buildKernel;
    const k = &rig.m.mdl.dec.idx_score;
    const right = k.*;
    defer k.* = right;
    const wrong = [_]struct { at: *mlx.mlx_fast_metal_kernel, with: mlx.mlx_fast_metal_kernel, name: []const u8 }{
        .{ .at = &k.score, .name = "the newest key unseen", .with = try b("dsv41tp_scores_short", &idx_score.SCORE_INS, &.{"scores"}, comptime p(idx_score.SCORE_SOURCE, "min((meta[0] + row + 1) / ratio, nkeys)", "min((meta[0] + row + 1) / ratio - 1, nkeys)"), idx_score.SCORE_HEADER) },
        .{ .at = &k.pool2, .name = "an open row one number off", .with = try b("dsv41tp_pool2_off", &idx_score.POOL2_INS, &idx_score.POOL2_OUTS, comptime p(idx_score.POOL_SOURCE, "(pend_kv_o + 4 * t)", "(pend_kv_o + ((4 * t) ^ 4))"), idx_score.POOL2_HEADER) },
    };
    defer for (wrong) |w| {
        _ = mlx.mlx_fast_metal_kernel_free(w.with);
    };
    const c: Case = .{ .n = 8, .rows = 4 };
    const want = try follow(P, rig, true, c);
    for (wrong) |w| {
        errdefer std.debug.print("group index: {s} did not show\n", .{w.name});
        const was = w.at.*;
        w.at.* = w.with;
        defer w.at.* = was;
        const got = try follow(P, rig, true, c);
        try testing.expect(!want.same(&got));
    }
}

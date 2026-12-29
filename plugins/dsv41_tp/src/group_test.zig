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
const Rig = @import("batch_test.zig").Rig;
const draft_test = @import("draft_test.zig");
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
    defer group_index.set(false);
    var users: [32]usize = undefined;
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
        var slots: [32]u32 = undefined;
        var pos: [32]u32 = undefined;
        var ids: [32][8]u32 = undefined;
        for (users[0..n], slots[0..n], pos[0..n], ids[0..n]) |u, *slot, *p, *id| {
            slot.* = slotOf(u);
            p.* = @intCast(rig.m.slots.get(slot.*).?.n);
            for (id, 0..) |*x, i| x.* = token(u + 3, p.* + i);
        }
        if (c.rows == 1) {
            var first: [32]u32 = undefined;
            for (first[0..n], ids[0..n]) |*x, id| x.* = id[0];
            try out.logits.append(a, try rig.call(.batched_rows, slots[0..n], pos[0..n], first[0..n]));
        } else {
            var fs: [32]abi.Forward = undefined;
            var outs: [32]abi.ForwardOut = @splat(.{});
            var keep: [32]u32 = undefined;
            for (fs[0..n], 0..) |*f, i| {
                // Users bring unlike counts of rows.
                const drafts = @min(c.rows - 1, 1 + (i + t) % c.rows);
                f.* = .{ .mode = .verify, .rows = 1, .slots = .of(slots[i..][0..1]), .tokens = .of(ids[i][0..1]), .positions = .of(pos[i..][0..1]), .accept_cap = @intCast(drafts), .draft_ids = .of(ids[i][1..][0..drafts]), .settles_round = true };
                keep[i] = @intCast((i + 2 * t) % (drafts + 1));
            }
            try testing.expect(nd.verify_group.?(rig.m, &fs, &outs, @intCast(n)).isOk());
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
    };
    var layers: u32 = 0;
    for (rig.m.mdl.layers[0..rig.m.mdl.n_layers]) |*ly| layers += @intFromBool(ly.idx != null);
    // Every case, whatever the one before gave.
    var bad: usize = 0;
    for (cases) |c| {
        const want = try follow(P, &rig, false, c);
        const got = try follow(P, &rig, true, c);
        const n = want.differs(&got, false);
        // A step with a user of over 128 keys leaves the layers with a key a token as they are.
        const due = got.wide * layers;
        const ran = if (c.odd < 100) got.ran == due else got.ran > 0 and got.ran < due;
        if (n == 0 and ran and want.ran == 0) continue;
        bad += 1;
        std.debug.print("group index: {any}: {d} differences, {d} layers by kind, at most {d}{s}\n", .{ c, n, got.ran, due, if (ran) "" else ", NOT THE LAYERS DUE" });
        _ = want.differs(&got, true);
        // Once more each: does it stay?
        const today = try follow(P, &rig, false, c);
        const again = try follow(P, &rig, true, c);
        std.debug.print("  again: user by user against itself {d}, by kind against user by user {d}, against itself {d}\n", .{ want.differs(&today, false), want.differs(&again, false), got.differs(&again, false) });
    }
    try faults(P, &rig);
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

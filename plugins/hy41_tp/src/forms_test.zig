//! Each form of `forms.zig` in whole passes of the tiny model: the words of a pass without it, and what it says it launched.

const std = @import("std");
const kit = @import("mlx_serve");
const fixture = @import("fixture.zig");
const reference = @import("reference_test.zig");
const forms = @import("forms.zig");
const plugin = @import("../plugin.zig");
const fast = @import("fast/fast.zig");

const mlx = kit.mlx;
const ops = kit.mlx_ops;
const driver = kit.bases.trunk;
const testing = std.testing;
const Bench = reference.Bench;
const A = mlx.mlx_array;

const users = 8;
/// The small pack's tables stand before layers 1 and 4, the release's widths' before layer 1. A step's own first layer is dense.
const Pack = struct {
    layers: usize,
    /// The sums MLX waits for, but for the last: those before a table, and the first layer's, which goes over by itself.
    landed: u64,
    /// The first layer and every fourth behind it.
    fourth: u64,
    /// Whether it has the 512 experts that `routeRows` serves.
    routed: bool = false,
};
const small: Pack = .{ .layers = fixture.layers, .landed = 2, .fourth = 2 };
const wide_pack: Pack = .{ .layers = 3, .landed = 1, .fourth = 1 };

const Call = struct { who: []const usize, rows: u32 = 1, counts: []const u32 = &.{}, prompt: bool = false };
const all = [_]usize{ 5, 0, 7, 2, 1, 6, 3, 4 };
const calls = [_]Call{
    // Prompts, two of them of few rows, whose last layer goes on with one.
    .{ .who = &.{0}, .rows = 90, .prompt = true },
    .{ .who = &.{1}, .rows = 5, .prompt = true },
    .{ .who = &.{2}, .rows = 31, .prompt = true },
    .{ .who = &.{3}, .rows = 2, .prompt = true },
    .{ .who = &.{4}, .rows = 9, .prompt = true },
    .{ .who = &.{5}, .rows = 47, .prompt = true },
    .{ .who = &.{6}, .rows = 12, .prompt = true },
    .{ .who = &.{7}, .rows = 70, .prompt = true },
    // One request's round.
    .{ .who = &.{0}, .rows = 2 },
    .{ .who = &.{1}, .rows = 3 },
    .{ .who = &.{0}, .rows = 4 },
    .{ .who = &.{2}, .rows = 5 },
    .{ .who = &.{0}, .rows = 6 },
    .{ .who = &.{7}, .rows = 7 },
    .{ .who = &.{0}, .rows = 8 },
    .{ .who = &.{1}, .rows = 8 },
    // Rounds of several.
    .{ .who = &.{ 2, 0, 1 }, .rows = 5, .counts = &.{ 2, 5, 1 } },
    .{ .who = &.{ 1, 3 }, .rows = 4 },
    .{ .who = &.{ 7, 5 }, .rows = 3, .counts = &.{ 3, 1 } },
    // Plain steps of 2 to 8.
    .{ .who = all[0..2] },
    .{ .who = all[0..3] },
    .{ .who = all[0..4] },
    .{ .who = all[1..6] },
    .{ .who = all[0..6] },
    .{ .who = all[1..8] },
    .{ .who = all[0..8] },
    // These ask for nothing.
    .{ .who = &.{0} },
    .{ .who = &.{0}, .rows = 9 },
    .{ .who = all[0..8], .rows = 2 },
};
/// For the release's widths without a GPU, where a call takes seconds.
const quick_calls = [_]Call{
    .{ .who = &.{1}, .rows = 5, .prompt = true },
    .{ .who = &.{3}, .rows = 2, .prompt = true },
    .{ .who = &.{1}, .rows = 6 },
    .{ .who = &.{ 1, 3 } },
    .{ .who = &.{1} },
};

fn rowsOf(c: Call) u64 {
    if (c.counts.len == 0) return c.who.len * c.rows;
    var n: u64 = 0;
    for (c.counts) |x| n += x;
    return n;
}

/// What a call should launch.
fn expected(c: Call, mask: forms.Mask, gpu: bool, pair: bool, p: Pack) forms.Count {
    const n = rowsOf(c);
    if (!forms.few(n)) return .{};
    // The last layer of a prompt goes on with one row.
    const cut: u64 = @intFromBool(c.prompt);
    const layers = p.layers;
    return .{
        .passes = 1,
        .rows = n,
        .layers = layers - cut,
        .routed = if (gpu and p.routed and has(mask, .route) != 0) layers - 1 - cut else 0,
        .nears = if (gpu and n == 5 and c.who.len != 5 and has(mask, .near) != 0) layers - 1 - cut else 0,
        .handed = if (has(mask, .fourth) != 0) p.fourth else layers,
        .waited = if (gpu and pair) left(c, mask, p) else 0,
        // Two a layer and the head's, but for what has one row.
        .twice = if (gpu and has(mask, .again) != 0) 2 * layers + 1 - 2 * cut else 0,
    };
}

/// The sums of all of a pair's rows that their reader waits for: not those before a table, nor the last layer's where it was handed over.
fn left(c: Call, mask: forms.Mask, p: Pack) u64 {
    if (!forms.few(rowsOf(c)) or has(mask, .inside) == 0) return 0;
    if (c.prompt) return 2 * p.layers - p.landed - 2;
    return 2 * p.layers - p.landed - @intFromBool(has(mask, .fourth) == 0);
}

/// Whether `mask` has the form, as 0 or 1.
fn has(mask: forms.Mask, f: forms.Form) u1 {
    return @intCast(mask >> @intFromEnum(f) & 1);
}

const only = forms.mask;

fn sameWords(g: *ops.Graph, x: A, y: A) !bool {
    const same = try g.call(mlx.mlx_array_equal, .{ x, y, false });
    try ops.eval(same);
    var yes: bool = undefined;
    try mlx.check(mlx.mlx_array_item_bool(&yes, same));
    return yes;
}

fn packOf(b: *Bench) Pack {
    const m: *plugin.Model = @ptrCast(@alignCast(b.t.model));
    if (m.base.weights.layers.len != wide_pack.layers) return small;
    var p = wide_pack;
    p.routed = m.base.weights.cfg.n_routed_experts == 512;
    return p;
}

/// `base` is the mask they are compared with. `b` may be a pair's rank.
fn expectForms(b: *Bench, base: forms.Mask, masks: []const forms.Mask, gpu: bool, behind: u32) !void {
    const pair = @as(*plugin.Model, @ptrCast(@alignCast(b.t.model))).base.tp.active();
    const layers = @as(*plugin.Model, @ptrCast(@alignCast(b.t.model))).base.weights.layers.len;
    const pack = packOf(b);
    defer forms.set(forms.every);
    // The host's caches are known from the first forward of the kit's own driver.
    var first = try reference.newCache();
    defer first.deinit();
    try ops.eval(try b.g.adopt(try b.t.forward(&first, try b.g.zeros(&.{ 1, 1 }, .int32), .{ .hidden = false })));
    var caches: [2][users]driver.Cache = undefined;
    for (masks) |mask| {
        for (&caches) |*cs| for (cs) |*c| {
            c.* = try reference.newCache();
        };
        defer for (&caches) |*cs| for (cs) |*c| c.deinit();
        for (@as([]const Call, if (!gpu and layers == wide_pack.layers) &quick_calls else &calls), 0..) |call, i| {
            var g = b.g.scope();
            defer g.deinit();
            errdefer std.debug.print("\nerror: FORMS: mask 0x{x}, call {d}, {d} rows, {d} tokens more\n", .{ mask, i, rowsOf(call), behind });
            var said: [2]A = undefined;
            var stayed: [2]u64 = undefined;
            for (&said, &stayed, &caches, [_]forms.Mask{ base, mask }) |*x, *own, *cs, m| {
                forms.set(m);
                const was = forms.count;
                const sums = fast.waits.used;
                if (call.prompt) {
                    const more = if (call.rows > 9) behind else 0;
                    x.* = try b.prompt(&g, &cs[call.who[0]], @intCast(call.rows + more));
                } else x.* = try b.together(&g, cs, call.who, call.rows, call.counts);
                try ops.eval(x.*);
                own.* = (fast.waits.used.sums - sums.sums) - (fast.waits.used.handed - sums.handed);
                var got = forms.count.since(was);
                // How many products a layer has depends on the pack; that there are some, and only where asked, does not.
                const many = gpu and has(m, .many) != 0 and forms.few(rowsOf(call));
                try testing.expectEqual(many, got.many > 0);
                got.many = 0;
                const want = expected(call, m, gpu, pair, pack);
                errdefer std.debug.print("\nerror: FORMS: launched {any}\nerror: FORMS: expected {any}\n", .{ got, want });
                try testing.expectEqual(want, got);
            }
            // The trunk's own count, also without a GPU. One row's sums stay in both, but for the last of a prompt's few rows where every layer goes over.
            if (pair and forms.few(rowsOf(call))) {
                const last: u64 = @intFromBool(call.prompt);
                try testing.expectEqual(stayed[0] + left(call, mask, pack) + last * has(mask, .fourth), stayed[1] + left(call, base, pack) + last * has(base, .fourth));
            }
            for (call.who) |u| for (caches[0][u].kv.entries[0..layers], caches[1][u].kv.entries[0..layers], 0..) |x, y, layer| {
                errdefer std.debug.print("\nerror: FORMS: caches of user {d}, layer {d}\n", .{ u, layer });
                for ([_][2]A{ .{ x.keys, y.keys }, .{ x.values, y.values } }) |p| {
                    const n = @min(ops.shape(p[0])[2], @as(c_int, @intCast(caches[0][u].pos)));
                    if (!try sameWords(&g, try g.sliceAxis(p[0], 2, 0, n), try g.sliceAxis(p[1], 2, 0, n))) return error.OtherCaches;
                }
            };
            if (!try sameWords(&g, said[0], said[1])) return error.OtherLogits;
        }
    }
}

test "hy41_tp forms: in whole passes each form gives the words of a pass without it and counts its launches" {
    var b: Bench = undefined;
    try b.open(.{}, null, null);
    defer b.close();
    try expectForms(&b, 0, &.{ only(&.{.fourth}), only(&.{ .route, .fourth }) }, false, 0);
}

fn linked(rank: u32) kit.abi.plugin.DistOps {
    const Later = @import("pair_test.zig").Later;
    return .{ .rank = rank, .world_size = 2, .all_sum = &Later(false).exchange, .all_gather = &Later(true).exchange };
}

test "hy41_tp forms: on a pair a few rows' sums are left to their readers where asked, before a table they land, and the words are the same" {
    defer fast.waits.forced = null;
    fast.waits.forced = true;
    for (0..2) |rank| {
        var b: Bench = undefined;
        const link = linked(@intCast(rank));
        try b.open(.{ .bits = 4, .released = true }, &link, null);
        defer b.close();
        try expectForms(&b, 0, &.{ only(&.{.inside}), only(&.{ .inside, .fourth }) }, false, 0);
    }
}

test "hy41_tp forms: a few rows hand over the first layer and every fourth where asked" {
    defer forms.set(forms.every);
    var b: Bench = undefined;
    try b.open(.{}, null, null);
    defer b.close();
    var cache = try reference.newCache();
    defer cache.deinit();
    for ([_]struct { c_int, forms.Mask, bool }{ .{ 5, only(&.{.fourth}), false }, .{ 5, 0, true }, .{ 9, only(&.{.fourth}), true } }) |x| {
        forms.set(x[1]);
        const logits = try b.g.adopt(try b.t.forward(&cache, try b.g.zeros(&.{ 1, x[0] }, .int32), .{ .hidden = false }));
        try mlx.check(mlx.mlx_synchronize(b.g.s));
        for (cache.kv.entries, 0..) |e, i| try testing.expectEqual(x[2] or i < small.layers - 1, mlx.arrayIsAvailable(e.keys));
        try ops.eval(logits);
    }
}

test "hy41_tp gpu forms: on the GPU too, with the release's widths: a router of another number of experts is left to the launches apart" {
    try @import("fast/testkit.zig").needNax();
    var b: Bench = undefined;
    try b.openOn(@import("fast/testkit.zig").stream(), .{ .bits = 4, .released = true, .wide = true }, null, null);
    defer b.close();
    try expectForms(&b, 0, &.{only(&.{.route})}, true, 0);
}

test "hy41_tp gpu forms: with the release's 512 experts router, pick and weights of all rows are one launch in every sparse layer, alone and with all" {
    try @import("fast/testkit.zig").needNax();
    var b: Bench = undefined;
    try b.openOn(@import("fast/testkit.zig").stream(), .{ .bits = 4, .released = true, .wide = true, .many = true }, null, null);
    defer b.close();
    try expectForms(&b, 0, &.{ only(&.{.route}), only(&.{ .route, .fourth, .again }) }, true, 0);
}

test "hy41_tp forms: the pack of 512 experts, without a GPU" {
    var b: Bench = undefined;
    try b.open(.{ .bits = 4, .released = true, .wide = true, .many = true }, null, null);
    defer b.close();
    try testing.expect(packOf(&b).routed);
    try expectForms(&b, 0, &.{only(&.{ .route, .fourth })}, false, 0);
}

test "hy41_tp gpu forms: on the GPU too, with the release's widths: all together, below and past 2,048 tokens" {
    try @import("fast/testkit.zig").needNax();
    var b: Bench = undefined;
    try b.openOn(@import("fast/testkit.zig").stream(), .{ .bits = 4, .released = true, .wide = true }, null, null);
    defer b.close();
    for ([_]u32{ 0, 2100 }) |behind| try expectForms(&b, forms.rounding, &.{forms.rounding | only(&.{ .route, .fourth, .again })}, true, behind);
}

test "hy41_tp gpu forms: on the GPU too, with the release's widths: the streams made twice, alone and with all" {
    try @import("fast/testkit.zig").needNax();
    var b: Bench = undefined;
    try b.openOn(@import("fast/testkit.zig").stream(), .{ .bits = 4, .released = true, .wide = true }, null, null);
    defer b.close();
    try expectForms(&b, 0, &.{ only(&.{.again}), only(&.{ .again, .route, .fourth }) }, true, 0);
}

test "hy41_tp gpu forms: over a link the streams' launches of a few rows wait for each sum themselves and the words are the same, on either rank" {
    if (!@import("fast/launch.zig").rings) return error.SkipZigTest;
    try @import("fast/testkit.zig").needNax();
    try @import("fast/ring_test.zig").needFastFences();
    if (fast.waits.counts() == null) return error.MlxWithoutThePatch;
    const own = only(&.{.inside});
    for (0..2) |rank| {
        var b: Bench = undefined;
        const link = linked(@intCast(rank));
        try b.openOn(@import("fast/testkit.zig").stream(), .{ .bits = 4, .released = true, .wide = true }, &link, null);
        defer b.close();
        try expectForms(&b, 0, &.{ own, own | only(&.{.again}), own | only(&.{ .again, .route, .fourth }) }, true, 0);
    }
}

test "hy41_tp forms: at the release's widths, without a GPU: the counts of every fourth layer" {
    var b: Bench = undefined;
    try b.open(.{ .bits = 4, .released = true, .wide = true }, null, null);
    defer b.close();
    try expectForms(&b, 0, &.{only(&.{.fourth})}, false, 0);
}

test "hy41_tp forms: at the release's widths, without a GPU: the sums a pair's rank leaves to their readers" {
    defer fast.waits.forced = null;
    fast.waits.forced = true;
    var b: Bench = undefined;
    const link = linked(1);
    try b.open(.{ .bits = 4, .released = true, .wide = true }, &link, null);
    defer b.close();
    try expectForms(&b, 0, &.{ only(&.{.inside}), only(&.{ .inside, .fourth }) }, false, 0);
}

//! The lossy decode profile's option on the Metal device (`Dfly.typical`), against an independent oracle with a
//! planted fault that must fail: a round with planted drafts keeps the prefix the float64 typical rule keeps over the
//! verify's own logits (mlx-serve's `typicalThreshold`, sdk/spec/mtp_acceptance.zig, in f64 on the host), commits the
//! argmax after it, and counts its lossy keeps; delta 0 keeps the exact greedy prefix; red: a threshold compared with
//! the next row's probability (`Plant.typical_shift`) keeps another prefix.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const config = @import("../config.zig");
const reference = @import("reference.zig");
const gt = @import("gpu_tests.zig");
const dgt = @import("dfly_gpu_tests.zig");
const plugin = @import("../plugin.zig");
const round_mod = @import("round.zig");

const testing = std.testing;
const gpa = std.heap.c_allocator;

/// Every row's logits for `tokens` at `pos` on `cache` (f32, in `a`), the source row kept for slot 1.
fn rowsAt(p: *dgt.Proof, a: std.mem.Allocator, cache: *gt.Dense, tokens: []const u32, pos: u32) ![]f32 {
    const handles = [_]abi.Handle{cache};
    const positions = [_]u32{pos};
    const side = [_]u32{1};
    const f: abi.Forward = .{
        .mode = if (tokens.len > 1) .prefill else .decode,
        .logits = .all_rows,
        .rows = @intCast(tokens.len),
        .tokens = .of(tokens),
        .positions = .of(&positions),
        .caches = .of(&handles),
        .slots = .of(&side),
        .cache_ops = &gt.DenseOps.table,
    };
    var out: abi.ForwardOut = .{};
    if (!plugin.table.forward(p.model, &f, &out).isOk()) return error.ForwardRefused;
    const logits: mlx.mlx_array = .{ .ctx = out.logits.ctx };
    defer _ = mlx.mlx_array_free(logits);
    try mlx.check(mlx.mlx_array_eval(logits));
    const data = mlx.mlx_array_data_float32(logits) orelse return error.NoData;
    return a.dupe(f32, data[0..mlx.mlx_array_size(logits)]);
}

/// The f64 typical rule on one f32 row: its probability of `id` and its threshold min(1, delta x exp(-H)).
const Row = struct { p: f64, thr: f64, best: u32, second: u32, least: u32 };

fn rowOf(r: []const f32, id: u32, delta: f64) Row {
    var best: u32 = 0;
    var least: u32 = 0;
    for (r, 0..) |x, j| {
        if (x > r[best]) best = @intCast(j);
        if (x < r[least]) least = @intCast(j);
    }
    var second: u32 = if (best == 0) 1 else 0;
    for (r, 0..) |x, j| if (j != best and x > r[second]) {
        second = @intCast(j);
    };
    const mx: f64 = r[best];
    var z: f64 = 0;
    for (r) |x| z += @exp(@as(f64, x) - mx);
    const lse = mx + @log(z);
    var h: f64 = 0;
    for (r) |x| {
        const lp = @as(f64, x) - lse;
        h -= @exp(lp) * lp;
    }
    return .{ .p = @exp(@as(f64, r[id]) - lse), .thr = @min(1.0, delta * @exp(-h)), .best = best, .second = second, .least = least };
}

/// A round from `t1` after the prompt on a fresh cache, with `drafts` planted, the drafter's typical delta `delta`.
fn roundAfterPrompt(p: *dgt.Proof, a: std.mem.Allocator, t1: u32, drafts: []const u32, delta: f32, plant_shift: bool) !round_mod.Result {
    const prompt = reference.proof_tokens;
    var cache: gt.Dense = .{};
    defer cache.deinit();
    _ = try rowsAt(p, a, &cache, &prompt, 0);
    const d = p.ld().dfly.?;
    d.cfg.typical = delta;
    defer d.cfg.typical = 0;
    const handles = [_]abi.Handle{&cache};
    const positions = [_]u32{prompt.len};
    const tokens = [_]u32{t1};
    const f: abi.Forward = .{ .mode = .decode, .rows = 1, .tokens = .of(&tokens), .positions = .of(&positions), .caches = .of(&handles), .cache_ops = &gt.DenseOps.table, .accept_cap = 5, .settles_round = true };
    var res: round_mod.Result = .{};
    try round_mod.round(p.ld(), &f, .{ .drafts = drafts, .typical_shift = plant_shift }, &res);
    return res;
}

// Bar: drafts planted from the target's own rows (each the second-likeliest id of its row, the fourth the least
// likely), delta set between them (the geometric mean of the fourth's p / exp(-H) and the others' least), so the f64
// rule keeps three: the round keeps exactly the prefix the f64 rule keeps over a 6-row forward of the same ids
// (three lossy keeps), commits t1 and those drafts, the argmax after them as the next token, and its meter line counts
// the lossy keeps. Delta 0 keeps no draft (none is an argmax). Red: `Plant.typical_shift` keeps another prefix.
test "hy4f gpu: lossydec typical: a round keeps the f64 typical rule's prefix over the verify's logits, then its argmax; exact at delta 0; red: a shifted row" {
    if (gt.skip()) return error.SkipZigTest;
    const p = try dgt.Proof.init();
    defer p.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = reference.proof_tokens;
    const pos: u32 = prompt.len;
    var c0: gt.Dense = .{};
    defer c0.deinit();
    const pr = try rowsAt(p, a, &c0, &prompt, 0);
    const v = pr.len / prompt.len;
    const t1 = rowOf(pr[pr.len - v ..], 0, 1).best;
    // drafts row by row: draft i from the row after t1 and drafts 0 .. i-1
    var ids: [6]u32 = undefined;
    ids[0] = t1;
    for (0..5) |i| {
        var c: gt.Dense = .{};
        defer c.deinit();
        _ = try rowsAt(p, a, &c, &prompt, 0);
        const r = try rowsAt(p, a, &c, ids[0 .. i + 1], pos);
        const ro = rowOf(r[r.len - v ..], 0, 1);
        ids[1 + i] = if (i == 3) ro.least else ro.second;
    }
    // the verify's own logits: one 6-row forward of t1 and the drafts
    var cv: gt.Dense = .{};
    defer cv.deinit();
    _ = try rowsAt(p, a, &cv, &prompt, 0);
    const vr = try rowsAt(p, a, &cv, &ids, pos);
    // delta between the fourth draft's p / exp(-H) and the smallest of the others' (each row's threshold is then
    // under the kept drafts' p and over the fourth's)
    var ratio: f64 = std.math.inf(f64);
    for (0..5) |i| if (i != 3) {
        const ro = rowOf(vr[i * v ..][0..v], ids[1 + i], 1);
        ratio = @min(ratio, ro.p / ro.thr);
    };
    const r3 = rowOf(vr[3 * v ..][0..v], ids[4], 1);
    const low = r3.p / r3.thr;
    std.debug.print("hy4f gpu: lossydec typical: p / exp(-H): kept drafts' least {e}, the fourth's {e}\n", .{ ratio, low });
    try testing.expect(low * 4 < ratio);
    const delta: f64 = @sqrt(low * ratio);
    var want: u32 = 0;
    var argmaxes: [6]u32 = undefined;
    for (0..6) |i| argmaxes[i] = rowOf(vr[i * v ..][0..v], 0, 1).best;
    while (want < 5) : (want += 1) {
        const ro = rowOf(vr[want * v ..][0..v], ids[1 + want], delta);
        std.debug.print("hy4f gpu: lossydec typical row {d}: draft {d} argmax {d} p {e} threshold {e}\n", .{ want, ids[1 + want], argmaxes[want], ro.p, ro.thr });
        if (ids[1 + want] != argmaxes[want] and !(ro.p > ro.thr)) break;
    }
    std.debug.print("hy4f gpu: lossydec typical: delta {e}, the f64 rule keeps {d} drafts\n", .{ delta, want });
    try testing.expectEqual(@as(u32, 3), want);
    const res = try roundAfterPrompt(p, a, t1, ids[1..6], @floatCast(delta), false);
    try testing.expectEqual(want, res.round.accepted);
    try testing.expectEqualSlices(u32, ids[0 .. want + 1], res.round.tokens[0 .. want + 1]);
    try testing.expectEqual(argmaxes[want], res.round.next_token);
    try testing.expectEqual(@as(u64, pos + 1 + want), res.round.position);
    var mb: [256]u8 = undefined;
    p.ld().dfly.?.cfg.typical = @floatCast(delta);
    const line = round_mod.meterLine(p.ld().dfly.?, 0, &mb);
    p.ld().dfly.?.cfg.typical = 0;
    std.debug.print("hy4f gpu: lossydec typical meter: {s}\n", .{line});
    try testing.expect(std.mem.indexOf(u8, line, "lossy_accepts=3") != null);
    // delta 0: the exact greedy accept, no draft is an argmax
    const ex = try roundAfterPrompt(p, a, t1, ids[1..6], 0, false);
    try testing.expectEqual(@as(u32, 0), ex.round.accepted);
    try testing.expectEqual(argmaxes[0], ex.round.next_token);
    _ = round_mod.meterLine(p.ld().dfly.?, 0, &mb);
    // red: the threshold read against the next row's probability
    const red = try roundAfterPrompt(p, a, t1, ids[1..6], @floatCast(delta), true);
    std.debug.print("hy4f gpu: lossydec typical red (shifted row): {d} drafts kept\n", .{red.round.accepted});
    try testing.expect(red.round.accepted != want);
    _ = round_mod.meterLine(p.ld().dfly.?, 0, &mb);
}

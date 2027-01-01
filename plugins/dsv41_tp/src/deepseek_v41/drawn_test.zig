//! Two CPU shards, many independent rounds in each MLX call. On a
//! first refusal restart from the actual replacement before testing y|x.
const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const d = @import("drawn.zig");
const sampled = @import("sampled.zig");
const model = @import("deepseek_v41.zig");
const round = @import("round.zig");
const t = std.testing;
const A = mlx.mlx_array;
const none: A = .{ .ctx = null };
const V = 64;
const H = V / 2;
const n = 384;
const parts = [_]model.HeadPart{
    .{ .lo = 0, .hi = H, .rows = H, .size = 2, .lin = undefined },
    .{ .lo = H, .hi = V, .rows = H, .size = 2, .lin = undefined },
};

fn floats(sc: *model.Scope, x: anytype, cols: c_int) !A {
    return sc.keep(mlx.mlx_array_new_data(x, &.{ n, cols }, 2, .float32));
}

fn target(prev: usize) [V]f32 {
    var p: [V]f32 = undefined;
    for (&p, 0..) |*s, i| {
        const j = (i + 11 * prev) % V;
        s.* = if (j == 9) 2.8 else if (j == 49) 2.1 else @as(f32, @floatFromInt(j % 5)) * 0.2;
    }
    return p;
}

fn scores(prev: usize) [V]f32 {
    var q: [V]f32 = undefined;
    for (&q, 0..) |*s, i| {
        const j = (i + prev * 7) % V;
        s.* = if (j == 3) 4.0 else if (j == 33) 3.5 else if (j % 3 == 0) 1.8 else -1;
    }
    return q;
}

fn greedy(row: *const [V]f32) usize {
    var best: usize = 0;
    for (row, 0..) |score, i| if (score > row[best]) {
        best = i;
    };
    return best;
}

// A weak first forecast only pays if the next one is strong. The latter
// comes from the previous greedy word. Using the sampled word biases x.
fn width(i: usize, previous: usize) u32 {
    var b: round.Block = .{ .n = 2 };
    b.sure[0] = if (i % 5 == 0) 0.95 else 0.5;
    b.sure[1] = if (previous < H) 0.95 else 0.05;
    return round.worth(&b, 2, &.{ .head = true }, &.{ 1, 1.60, 1.70 });
}

const Trial = struct {
    key: d.Key,
    first: u32 = 0,
    second: u32 = 0,
    width: u32 = 0,
    kept: bool = false,
};

/// `ends`: the request's stop words, which the drafter's law leaves out and the model's own keeps.
fn step(s: mlx.mlx_stream, trials: *[n]Trial, k: usize, mask: A, blocked: *const [V]bool, ends: *const [V]bool) !usize {
    var sc = model.Scope.init(std.heap.c_allocator, s);
    defer sc.deinit();
    var q: [n][V]f32 = undefined;
    var p: [n][V]f32 = undefined;
    var local_u: [n]f32 = undefined;
    var rank_u: [n]f32 = undefined;
    var residual_u: [n]f32 = undefined;
    var draws: sampled.Draws = .{};
    for (trials, 0..) |tr, i| {
        // Only a prefix with every previous draft kept can reach k.
        p[i] = target(tr.first);
        q[i] = scores(if (k == 0) i % 2 else tr.first);
        local_u[i] = tr.key.unit(k, .proposal);
        rank_u[i] = tr.key.unit(k, .shard);
        residual_u[i] = tr.key.unit(k, .residual);
        draws.add(.{ .temperature = 1, .seed = tr.key.stream(k, .bonus) }, 1);
    }
    const temp = try sc.f(1);
    const qs = try floats(&sc, &q, V);
    const ps = try floats(&sc, &p, V);
    var mass: [2]A = undefined;
    var sent: [2]A = undefined;
    var halves: [2]sampled.Half = undefined;
    var meta: [2]A = undefined;
    var packets: [2]A = undefined;
    for (parts, 0..) |part, r| {
        const stops = try sc.keep(mlx.mlx_array_new_data(ends[part.lo..].ptr, &.{ 1, H }, 2, .bool_));
        const h = try d.local(&sc, &part, try sc.slice(qs, 1, part.lo, part.hi), stops, temp, try floats(&sc, &local_u, 1));
        mass[r] = h.mass;
        sent[r] = h.sent;
        halves[r] = try .init(&sc, &part, try sc.slice(ps, 1, part.lo, part.hi), mask, &draws);
    }
    for (0..2) |r| meta[r] = try d.join(&sc, sent[0], sent[1], temp, try floats(&sc, &rank_u, 1), r);
    try model.evalAll(&meta);
    const proposed = mlx.mlx_array_data_float32(meta[0]).?[0 .. 3 * n];
    const other = mlx.mlx_array_data_float32(meta[1]).?[0 .. 3 * n];
    var verify: d.Verify = .{};
    for (0..n) |i| {
        try t.expectEqualSlices(f32, proposed[i * 3 ..][0..2], other[i * 3 ..][0..2]);
        verify.ids[i] = @intFromFloat(proposed[i * 3]);
    }
    for (parts, 0..) |part, r| packets[r] = try verify.packet(&sc, &part, halves[r], n);
    const all = try sc.concat(&packets, 0);
    const picked = try sampled.Drawn.init(&sc, &parts[0], try sc.slice(all, 1, 0, d.stride - 1), &draws);
    const bonus = try picked.words(&sc, &draws, none);
    try model.evalAll(&.{ all, bonus });
    const plain = mlx.mlx_array_data_int32(bonus).?[0..n];
    const records = mlx.mlx_array_data_float32(all).?[0 .. 2 * n * d.stride];
    var factors: [2][n]f32 = undefined;
    var prob: [n]f32 = undefined;
    for (0..n) |i| for (0..2) |r| {
        const result = d.probability(records[i * d.stride ..][0..d.stride], records[(i + n) * d.stride ..][0..d.stride], 1, verify.ids[i] / H, r);
        factors[r][i] = result.factor;
        prob[i] = result.p;
    };
    // Batch the residual even for rows whose result we won't use here.
    // The pair fixture separately checks the actual conditional exchange.
    for (parts, 0..) |part, r| {
        const rp = try sc.mul(halves[r].mass, try floats(&sc, &factors[r], 1));
        const rq = try sc.mul(mass[r], try sc.slice(meta[r], 1, 2, 3));
        packets[r] = try d.residual(&sc, &part, rp, rq, try floats(&sc, &residual_u, 1));
    }
    try model.evalAll(&packets);
    const a = mlx.mlx_array_data_float32(packets[0]).?[0 .. 2 * n];
    const b = mlx.mlx_array_data_float32(packets[1]).?[0 .. 2 * n];
    var forbidden: usize = 0;
    for (trials, 0..) |*tr, i| {
        const id = verify.ids[i];
        if (k == 0) tr.width = width(i, greedy(&q[i]));
        const offered = tr.width > k and (k == 0 or tr.kept);
        if (offered) try t.expect(!ends[id]);
        if (offered and blocked[id]) {
            try t.expectEqual(0, prob[i]);
            forbidden += 1;
        }
        const kept = offered and d.accept(tr.key, k, prob[i] / proposed[3 * i + 1]);
        const out: u32 = if (!offered) @intCast(plain[i]) else if (kept) id else @intCast(try d.replacement(a[2 * i ..][0..2].*, b[2 * i ..][0..2].*, tr.key.unit(k, .residual_shard)));
        if (k == 0) {
            tr.first = out;
            tr.kept = kept;
        } else tr.second = out;
    }
    return forbidden;
}

test "dsv41_tp drawn law: two CPU ranks, first word and second given first" {
    try checkLaw(false, &.{});
}

test "dsv41_tp drawn law: suppress peaks of p and q on both ranks, including the bonus" {
    try checkLaw(true, &.{});
}

// No draft is ever a stop word, so a reply ends by a refusal or a bonus alone. That must be as likely as without drafts, or replies grow longer.
test "dsv41_tp drawn law: a reply ends as often as without drafts, its stop words at the peaks of p and q" {
    // p's two peaks and one of q's behind the first row, one on each rank.
    try checkLaw(false, &.{ 9, 49, 3 });
    try checkLaw(true, &.{ 9, 50 });
}

fn checkLaw(masked: bool, stops: []const usize) !void {
    var ends: [V]bool = @splat(false);
    for (stops) |id| ends[id] = true;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = model.Scope.init(t.allocator, s);
    defer sc.deinit();
    // p's two peaks and q's two peaks for each of the two first rows.
    var blocked: [V]bool = @splat(false);
    if (masked) {
        for ([_]usize{ 9, 49, 3, 33, 60, 26 }) |id| blocked[id] = !ends[id];
    }
    const mask = if (masked) try sc.keep(mlx.mlx_array_new_data(&blocked, &.{V}, 1, .bool_)) else none;
    const reachable: f64 = @floatFromInt(std.mem.countScalar(bool, &blocked, false));
    var first: [V]u32 = @splat(0);
    var second: [V][V]u32 = @splat(@splat(0));
    var widths: [3]u32 = @splat(0);
    var kept: u32 = 0;
    var forbidden: usize = 0;
    const batches = 522;
    for (0..batches) |b| {
        var trials: [n]Trial = undefined;
        for (&trials, 0..) |*tr, i| tr.* = .{ .key = .{ .seed = 0x5ca17, .start = 1 + b * n + i } };
        forbidden += try step(s, &trials, 0, mask, &blocked, &ends);
        forbidden += try step(s, &trials, 1, mask, &blocked, &ends);
        for (trials) |tr| {
            first[tr.first] += 1;
            second[tr.first][tr.second] += 1;
            widths[tr.width] += 1;
            kept += @intFromBool(tr.kept);
        }
    }
    var p: [V]f64 = undefined;
    sampled.lawOver(&target(0), &blocked, .{ .temperature = 1 }, &p);
    const z = try sampled.excess(&first, &p);
    var sum: f64 = 0;
    var worst: f64 = 0;
    for (&second, 0..) |*counts, i| {
        if (blocked[i]) continue;
        sampled.lawOver(&target(i), &blocked, .{ .temperature = 1 }, &p);
        const zi = try sampled.excess(counts, &p);
        sum += zi;
        worst = @max(worst, zi);
    }
    const pooled = sum / @sqrt(reachable);
    if (stops.len > 0) {
        // The chance to end at either word, against the count: half a point off shows.
        const all: f64 = n * batches;
        var law: [V]f64 = undefined;
        sampled.lawOver(&target(0), &blocked, .{ .temperature = 1 }, &p);
        var want: [2]f64 = @splat(0);
        var got: [2]f64 = @splat(0);
        for (0..V) |i| {
            sampled.lawOver(&target(i), &blocked, .{ .temperature = 1 }, &law);
            if (ends[i]) {
                want[0] += p[i];
                got[0] += @as(f64, @floatFromInt(first[i])) / all;
            }
            for (0..V) |j| if (ends[j]) {
                if (!blocked[i]) want[1] += p[i] * law[j];
                got[1] += @as(f64, @floatFromInt(second[i][j])) / all;
            };
        }
        for (want, got, 0..) |x, y, k| {
            const off = (y - x) / @sqrt(x * (1 - x) / all);
            std.debug.print("drawn law: word {d} ends the reply with chance {d:.5}, counted {d:.5}, {d:.2} deviations\n", .{ k + 1, x, y, off });
            try t.expect(x > 0.02 and @abs(off) < 5);
        }
    }
    std.debug.print("drawn masked={any} n={d} widths={any} kept={d} suppressed_offers={d} z(first)={d:.3} z(second|first)={d:.3} max={d:.3}\n", .{ masked, n * batches, widths, kept, forbidden, z, pooled, worst });
    try t.expect(z < 5 and pooled < 5 and worst < 6);
    if (masked) try t.expect(forbidden > 10000);
    for (widths) |count| try t.expect(count > 0);
    try t.expect(kept > 10000);
}

test "dsv41_tp drawn support: unequal local cuts, stops and empty halves at non-unit temperature" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = model.Scope.init(t.allocator, s);
    defer sc.deinit();
    const temp = try sc.f(0.7);
    // The local cut on shard 1 keeps 33, which a global cut would lose.
    var raw: [V]f32 = @splat(-12);
    raw[2] = 5;
    raw[7] = 2;
    raw[H] = 3;
    raw[H + 1] = 0;
    for (0..3) |empty| {
        var sent: [2]A = undefined;
        var mass: [2]A = undefined;
        var want: [V]f64 = undefined;
        var sum: f64 = 0;
        for (parts, 0..) |part, r| {
            var stops: [H]bool = undefined;
            for (&stops, part.lo..) |*stop, i| {
                stop.* = r < empty or i == H;
                const allowed = raw[i] >= raw[part.lo + 2 * (1 - r)] - @log(50.0);
                want[i] = if (!stop.* and allowed) @exp(@as(f64, raw[i]) / 0.7) else 0;
                sum += want[i];
            }
            const mask = try sc.keep(mlx.mlx_array_new_data(&stops, &.{ 1, H }, 2, .bool_));
            const row = try sc.keep(mlx.mlx_array_new_data(raw[part.lo..].ptr, &.{ 1, H }, 2, .float32));
            const h = try d.local(&sc, &part, row, mask, temp, try sc.f(0.62));
            sent[r] = h.sent;
            mass[r] = h.mass;
        }
        for (0..2) |r| {
            const meta = try d.join(&sc, sent[0], sent[1], temp, try sc.f(0.99), r);
            try model.evalAll(&.{ meta, mass[r] });
            const data = mlx.mlx_array_data_float32(meta).?[0..3];
            if (empty == 2) {
                try t.expectEqual(0, data[1]);
                var store: d.Store = .{ .width = 1, .picked = meta };
                store.keys[0] = .{ .seed = 7, .start = 22 };
                var verify: d.Verify = .{};
                var law: sampled.Law = .{ .temperature = 0.7 };
                var ids = [_]u32{2};
                try t.expectEqual(0, try verify.offer(.{ .store = &store, .i = 0 }, 0, &ids, &law));
                try t.expectEqual(0, verify.count);
            } else {
                const id: usize = @intFromFloat(data[0]);
                try t.expect(want[id] > 0);
                try t.expectApproxEqAbs(want[id] / sum, @as(f64, data[1]), 0.000002);
                const weights = mlx.mlx_array_data_float32(mass[r]).?[0..H];
                for (weights, r * H..) |m, i| try t.expectApproxEqAbs(want[i] / sum, @as(f64, m * data[2]), 0.000002);
            }
        }
    }
}

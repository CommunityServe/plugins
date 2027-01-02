//! Compare the whole routed result to the same F32 computation on both paths.
//! The CPU exercises the two slot orders and BF16 roundings. Only the GPU test
//! exercises the actual scans, product launches and inverse reduction.
const std = @import("std");
const kit = @import("mlx_serve");
const t = std.testing;
const tk = @import("testkit.zig");
const l = @import("launch.zig");
const experts = @import("experts.zig");
const short = @import("short.zig");
const top = experts.topk;
const bank = 512;
const k = 128;
const n = 64;
const most = 385;

// fixture.zig's wide many pack, rank zero. Each bank starts its own SplitMix
// at the number of codes in the unsharded bank. Keep half of each gate and up
// and half the inputs of each down row.
fn matrix(host: *tk.Host, gated: bool) !tk.Matrix {
    const rows = bank * k;
    const cols: usize = if (gated) k else n;
    const count = rows * cols;
    var rng: std.Random.SplitMix64 = .init(2 * count);
    const step: f32 = 3.46 / (15 * @sqrt(@as(f32, 128)));
    const m: tk.Matrix = .{
        .n = rows,
        .k = cols,
        .bits = 4,
        .words = try host.alloc(u32, count / 8),
        .codes = try host.alloc(u8, count),
        .scales = try host.alloc(f32, count / 64),
        .biases = try host.alloc(f32, count / 64),
    };
    @memset(m.scales, tk.bf16(step));
    @memset(m.biases, tk.bf16(-step * 15 / 2));
    const keep: usize = if (gated) n * k / 8 else n / 8;
    var i: usize = 0;
    for (0..2 * m.words.len) |j| {
        const word: u32 = @truncate(rng.next() >> 20);
        if (j / keep % 2 == 1) continue;
        m.words[i] = word;
        for (0..8) |d| m.codes[i * 8 + d] = @intCast((word >> @intCast(4 * d)) & 15);
        i += 1;
    }
    return m;
}

const Pack = struct {
    up: tk.Matrix,
    down: tk.Matrix,
    x: []const f32,
    ids: []const u32,
    weights: []const f32,

    fn init(host: *tk.Host) !Pack {
        const ids = try host.alloc(u32, most * top);
        const weights = try host.alloc(f32, ids.len);
        const rand = host.prng.random();
        var order: [bank]u32 = undefined;
        for (&order, 0..) |*e, i| e.* = @intCast(i);
        for (0..most) |r| {
            rand.shuffle(u32, &order);
            @memcpy(ids[r * top ..][0..top], order[0..top]);
        }
        for (weights) |*w| w.* = 0.1 + 0.3 * rand.float(f32);
        return .{ .up = try matrix(host, true), .down = try matrix(host, false), .x = try host.normal(most * k, 1), .ids = ids, .weights = weights };
    }

    fn dot(comptime reference: bool, m: tk.Matrix, i: usize, x: []const f32) f32 {
        var sum: f32 = 0;
        for (0..m.k / 64) |j| {
            const at = i * (m.k / 64) + j;
            const s = m.scales[at];
            const b = m.biases[at];
            var prod: f32 = 0;
            var xs: f32 = 0;
            for (x[j * 64 ..][0..64], m.codes[at * 64 ..][0..64]) |v, code| {
                const c: f32 = @floatFromInt(code);
                if (reference) {
                    sum = @mulAdd(f32, v, s * c + b, sum);
                } else {
                    prod = @mulAdd(f32, v, c, prod);
                    xs += v;
                }
            }
            if (!reference) sum = @mulAdd(f32, s, prod, @mulAdd(f32, b, xs, sum));
        }
        return sum;
    }

    fn slot(p: Pack, comptime reference: bool, row: usize, e: usize, out: *[k]f32) void {
        const x = p.x[row * k ..][0..k];
        var inner: [n]f32 = undefined;
        for (&inner, 0..) |*o, i| {
            const at = e * 2 * n + i;
            const gate = @min(dot(reference, p.up, at, x), 10);
            const up = std.math.clamp(dot(reference, p.up, at + n, x), -10, 10);
            const v = gate / (1 + @exp(-gate)) * up;
            o.* = if (reference) v else tk.bf16(v);
        }
        for (out, 0..) |*o, i| {
            const v = dot(reference, p.down, e * k + i, &inner);
            o.* = if (reference) v else tk.bf16(v);
        }
    }

    fn hostRows(p: Pack, host: *tk.Host, comptime form: enum { f32_ref, plan, sorted }) ![]f32 {
        const parts = try host.alloc([k]f32, most * top);
        const inverse = try host.alloc(usize, most * top);
        if (form == .sorted) {
            var next: [bank]usize = @splat(0);
            for (p.ids) |e| next[e] += 1;
            var at: usize = 0;
            for (&next) |*s| {
                const len = s.*;
                s.* = at;
                at += len;
            }
            var rows: [most * top]usize = undefined;
            for (p.ids, inverse, 0..) |e, *place, i| {
                place.* = next[e];
                rows[place.*] = i / top;
                next[e] += 1;
            }
            at = 0;
            for (next, 0..) |end, e| {
                while (at < end) : (at += 1) p.slot(false, rows[at], e, &parts[at]);
            }
        } else for (p.ids, inverse, 0..) |e, *place, i| {
            place.* = i;
            p.slot(form == .f32_ref, i / top, e, &parts[i]);
        }
        const out = try host.alloc(f32, most * k);
        for (0..most) |r| {
            const to = out[r * k ..][0..k];
            @memset(to, 0);
            for (r * top..(r + 1) * top) |i| {
                for (to, &parts[inverse[i]]) |*o, v| o.* = @mulAdd(f32, p.weights[i], v, o.*);
            }
            if (form != .f32_ref) for (to) |*o| {
                o.* = tk.bf16(o.*);
            };
        }
        return out;
    }
};

fn errorOf(out: []const f32, want: []const f32) f64 {
    var d: f64 = 0;
    var s: f64 = 0;
    for (out, want) |v, w| {
        d += @as(f64, v - w) * (v - w);
        s += @as(f64, w) * w;
    }
    return @sqrt(d / s);
}

fn compare(label: []const u8, rows: usize, plan: []const f32, sorted: []const f32, want: []const f32) !void {
    const end = rows * k;
    const a = errorOf(plan[0..end], want[0..end]);
    const b = errorOf(sorted[0..end], want[0..end]);
    std.debug.print("[short-f32] {s} rows={d} plan={d:.9} sorted={d:.9}\n", .{ label, rows, a, b });
    try t.expect(a < 0.012 and b <= a);
    try t.expectEqualSlices(f32, plan[0..end], sorted[0..end]);
}

test "hy41_tp reading: CPU slot order and inverse on a rank of the many pack against F32" {
    var host = tk.Host.init(741);
    defer host.deinit();
    const p = try Pack.init(&host);
    const want = try p.hostRows(&host, .f32_ref);
    const plan = try p.hostRows(&host, .plan);
    const sorted = try p.hostRows(&host, .sorted);
    for ([_]usize{ 192, 256, 384 }) |rows| try compare("host", rows, plan, sorted, want);
}

test "hy41_tp reading: a short sort only replaces a one-copy prompt plan with a wide scan" {
    var w: experts.Weights = .{ .latent = undefined, .shared = undefined, .close = undefined, .gate_up = undefined, .down = undefined, .blocks_only = true, .bits = 4, .limit = 10 };
    for ([_]c_int{ 128, 129, 192, 193, 256, 384, 385 }) |r| {
        const shape = .{ .r = r, .experts = bank, .k = 1536, .n = 768 };
        try t.expectEqual(r >= 129 and r <= 384, short.serves(&w, shape, false));
        try t.expect(!short.serves(&w, shape, true));
        w.blocks_only = false;
        try t.expect(!short.serves(&w, shape, false));
        w.blocks_only = true;
        w.bits = 8;
        try t.expect(!short.serves(&w, shape, false));
        w.bits = 4;
        try t.expectEqual(r > 384, experts.pastPlan(r, bank));
    }
}

test "hy41_tp gpu reading: a short sort counts both sorted products and their inverse and matches the plan against F32" {
    try tk.needNax();
    var host = tk.Host.init(741);
    defer host.deinit();
    const p = try Pack.init(&host);
    const want = try p.hostRows(&host, .f32_ref);
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    var w: experts.Weights = .{
        .latent = undefined,
        .shared = undefined,
        .close = undefined,
        .gate_up = try experts.onlyBlocks(&g, try p.up.arrays(&g, &.{ bank, 2, n })),
        .down = try experts.onlyBlocks(&g, try p.down.arrays(&g, &.{ bank, k })),
        .blocks_only = true,
        .bits = 4,
        .limit = 10,
    };
    const was = experts.wideScan(false);
    defer _ = experts.wideScan(was);
    for ([_]usize{ 128, 129, 192, 256, 384, 385 }) |rows| {
        var few = g.scope();
        defer few.deinit();
        const r: c_int = @intCast(rows);
        const x = try tk.bf16Array(&few, p.x[0 .. rows * k], &.{ r, k });
        const beside = try few.zeros(&.{ r, 2 * n }, .bfloat16);
        const to: experts.Route = .{ .ids = try few.fromSlice(u32, p.ids[0 .. rows * top], &.{ r, top }), .weights = try few.fromSlice(f32, p.weights[0 .. rows * top], &.{ r, top }) };
        const active = rows >= 129 and rows <= 384;
        experts.short_calls = .{ 0, 0 };
        w.prompt_rank = 0;
        const y = (try experts.joined(&few, &w, x, beside, to, false)) orelse return error.Declined;
        const got = try host.alloc(f32, rows * k);
        for (got, try tk.words(&few, try few.sliceAxis(y, 1, 0, k))) |*v, u| v.* = tk.fromBf16(u);
        try t.expect(!experts.wideScan(false));
        try t.expectEqual([2]usize{ @intFromBool(active), 0 }, experts.short_calls);
        if (!active) {
            // At 128 the plan still serves. At 385 the long prompt sort serves.
            try t.expect(errorOf(got, want[0..got.len]) < 0.012);
            continue;
        }
        // A round with the same picks still uses the plan.
        w.prompt_rank = null;
        const ref = (try experts.joined(&few, &w, x, beside, to, false)) orelse return error.Declined;
        const plan = try host.alloc(f32, rows * k);
        for (plan, try tk.words(&few, try few.sliceAxis(ref, 1, 0, k))) |*v, u| v.* = tk.fromBf16(u);
        try t.expectEqual([2]usize{ 1, 0 }, experts.short_calls);
        try compare("metal", rows, plan, got, want);
    }
}

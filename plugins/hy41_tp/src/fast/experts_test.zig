//! `half` at the release's widths against a float64 result from the same numbers. The bank holds 24 experts instead of 512.

const std = @import("std");
const kit = @import("mlx_serve");
const experts = @import("experts.zig");
const ff = @import("../experts.zig");
const few_forms = @import("../forms.zig");
const l = @import("launch.zig");
const round_rows = @import("../rounds.zig").max_rows;
const tk = @import("testkit.zig");
const trials = @import("trials.zig");

const t = std.testing;
const topk = experts.topk;
const bank = 24;
const hidden = 3072;
const k = 1536;
const n = 768;
const limit = 10;

/// Each row's 16 picks among the first `among` experts, none twice.
fn picks(host: *tk.Host, rows: usize, among: u32) ![]u32 {
    const ids = try host.alloc(u32, rows * topk);
    const order = try host.alloc(u32, among);
    for (order, 0..) |*o, i| o.* = @intCast(i);
    for (0..rows) |r| {
        host.prng.random().shuffle(u32, order);
        @memcpy(ids[r * topk ..][0..topk], order[0..topk]);
    }
    return ids;
}

/// Every slot once, in passes of up to `span` of one expert.
fn expectPlan(plan: []const u32, ids: []const u32) !void {
    const slots = ids.len;
    var seen: [round_rows * topk]bool = @splat(false);
    try t.expect(plan[0] >= 1 and plan[0] <= slots);
    try t.expectEqual(0, plan[1]);
    for (plan[1..][0..plan[0]], plan[2..][0..plan[0]]) |a, b| {
        try t.expect(b > a and b - a <= experts.span);
        for (plan[2 + slots + a ..][0 .. b - a]) |s| {
            try t.expect(!seen[s]);
            seen[s] = true;
            try t.expectEqual(ids[plan[2 + slots + a]], ids[s]);
        }
    }
    try t.expectEqual(slots, plan[1 + plan[0]]);
}

test "hy41_tp experts: the grid holds the most items that the picks can make" {
    try t.expectEqual([3]c_int{ 4, 2, 1 }, .{ experts.partsOf(k), experts.partsOf(n), experts.partsOf(64) });
    for ([_][3]c_int{ .{ 1, 768, 16 * 24 }, .{ 16, 1536, 256 * 48 }, .{ 128, 768, (512 + 256) * 24 } }) |c| {
        try t.expectEqual(c[2], experts.itemsOf(.{ .r = c[0], .k = k, .n = n, .experts = 512 }, c[1]));
    }
}

test "hy41_tp experts: a call it does not serve is declined by name" {
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    for ([_]c_int{ 4, 5, 6, 8 }) |bits| {
        const good: experts.Weights = .{
            .latent = try tk.blank(&g, &.{k}, hidden, 8),
            .shared = try tk.blank(&g, &.{2 * n}, hidden, 8),
            .close = try tk.blank(&g, &.{hidden}, k + n, 8),
            .gate_up = try tk.blank(&g, &.{ 512, 2, n }, k, bits),
            .down = try tk.blank(&g, &.{ 512, k }, n, bits),
            .bits = bits,
            .limit = limit,
        };
        const h = try g.zeros(&.{ 3, hidden }, .bfloat16);
        const ids = try g.zeros(&.{ 3, topk }, .uint32);
        const wts = try g.zeros(&.{ 3, topk }, .float32);
        const reason = experts.refusal(g.s, &good, h, ids, wts);
        try t.expect(reason == null or reason == .no_matrix_unit);
        var w = good;
        w.bits = 3;
        try t.expectEqual(.bits, experts.refusal(g.s, &w, h, ids, wts));
        w = good;
        w.bits = if (bits == 8) 4 else 8;
        try t.expectEqual(.formats, experts.refusal(g.s, &w, h, ids, wts));
        w = good;
        w.down = good.gate_up;
        try t.expectEqual(.formats, experts.refusal(g.s, &w, h, ids, wts));
        w = good;
        w.blocks = .{ .gate_up = good.gate_up, .down = good.down };
        try t.expectEqual(if (bits == 4) reason else .formats, experts.refusal(g.s, &w, h, ids, wts));
        w.blocks.?.down = good.gate_up;
        try t.expectEqual(.formats, experts.refusal(g.s, &w, h, ids, wts));
        try t.expectEqual(.formats, experts.refusal(g.s, &good, try g.astype(h, .float32), ids, wts));
        try t.expectEqual(.formats, experts.refusal(g.s, &good, h, ids, try g.zeros(&.{ 2, topk }, .float32)));
        try t.expectEqual(.rows, experts.refusal(g.s, &good, try g.zeros(&.{ experts.max_rows + 1, hidden }, .bfloat16), ids, wts));
        const prompt = experts.refusal(g.s, &good, try g.zeros(&.{ 193, hidden }, .bfloat16), try g.zeros(&.{ 193, topk }, .uint32), try g.zeros(&.{ 193, topk }, .float32));
        try t.expect(if (bits == 5 or bits == 6) prompt == .bits else prompt == reason);
        // The plan of 129 to 192 rows has room for 729 experts, that of 128 for all 1,024.
        for ([_][3]c_int{ .{ 128, 1024, 1 }, .{ 129, 729, 1 }, .{ 129, 730, 0 }, .{ 192, 729, 1 }, .{ 192, 730, 0 }, .{ 192, 1024, 0 } }) |c| {
            w = good;
            w.gate_up = try tk.blank(&g, &.{ c[1], 2, n }, k, bits);
            w.down = try tk.blank(&g, &.{ c[1], k }, n, bits);
            const said = experts.refusal(g.s, &w, try g.zeros(&.{ c[0], hidden }, .bfloat16), try g.zeros(&.{ c[0], topk }, .uint32), try g.zeros(&.{ c[0], topk }, .float32));
            try t.expect(if (c[2] == 1) said == reason else said == .formats);
        }
    }
}

const Block = struct {
    host: tk.Host,
    bits: u4,
    latent: tk.Matrix,
    shared: tk.Matrix,
    close: tk.Matrix,
    gate_up: tk.Matrix,
    down: tk.Matrix,

    /// Gate and up of a spread that reaches the limit in some places.
    fn init(bits: u4) !Block {
        var b: Block = undefined;
        b.host = .init(bits);
        b.bits = bits;
        b.latent = try b.host.matrix(k, hidden, 8, 0.02);
        b.shared = try b.host.matrix(2 * n, hidden, 8, 0.02);
        b.close = try b.host.matrix(hidden, k + n, 8, 0.02);
        b.gate_up = try b.host.matrix(bank * 2 * n, k, bits, 0.12);
        b.down = try b.host.matrix(bank * k, n, bits, 0.02);
        return b;
    }

    fn weights(b: *const Block, g: *l.Graph) !experts.Weights {
        return .{
            .latent = try b.latent.arrays(g, &.{k}),
            .shared = try b.shared.arrays(g, &.{2 * n}),
            .close = try b.close.arrays(g, &.{hidden}),
            .gate_up = try b.gate_up.arrays(g, &.{ bank, 2, n }),
            .down = try b.down.arrays(g, &.{ bank, k }),
            .bits = b.bits,
            .limit = limit,
        };
    }

    fn silu(v: f64) f64 {
        return v / (1 + @exp(-v));
    }

    fn want(b: *const Block, h: []const f32, ids: []const u32, wts: []const f32, out: *[hidden]f64) void {
        var x: [hidden]f64 = undefined;
        for (&x, h) |*o, v| o.* = v;
        var z: [k]f64 = undefined;
        for (&z, 0..) |*o, i| o.* = b.latent.dot(i, &x);
        var joined: [k + n]f64 = @splat(0);
        for (ids, wts) |e, w| {
            var a: [n]f64 = undefined;
            for (&a, 0..) |*o, i| {
                const at = @as(usize, e) * 2 * n + i;
                o.* = silu(@min(b.gate_up.dot(at, &z), limit)) * std.math.clamp(b.gate_up.dot(at + n, &z), -limit, limit);
            }
            for (joined[0..k], 0..) |*o, i| o.* += w * b.down.dot(@as(usize, e) * k + i, &a);
        }
        for (joined[k..], 0..) |*o, i| o.* = silu(b.shared.dot(i, &x)) * b.shared.dot(n + i, &x);
        for (out, 0..) |*o, i| o.* = b.close.dot(i, &joined);
    }
};

/// The words of `half` for `n` of the rows, from row `from` on.
fn some(g: *l.Graph, w: *const experts.Weights, h: []const f32, ids: []const u32, wts: []const f32, from: usize, n_rows: usize, apart: bool) ![]const u16 {
    const r: c_int = @intCast(n_rows);
    const x = try tk.bf16Array(g, h[from * hidden ..][0 .. n_rows * hidden], &.{ r, hidden });
    const picked = try g.fromSlice(u32, ids[from * topk ..][0 .. n_rows * topk], &.{ r, topk });
    const by = try g.fromSlice(f32, wts[from * topk ..][0 .. n_rows * topk], &.{ r, topk });
    return tk.words(g, (try experts.half(g, w, x, .{ .ids = picked, .weights = by }, apart)) orelse return error.Declined);
}

/// `m` times the rows of `x` by the kit's kernel, whatever a round of so many rows has, in calls of no more than it takes.
fn parted(g: *l.Graph, m: l.Packed, x: l.Array) !l.Array {
    const r = kit.mlx_ops.shape(x)[0];
    const calls = @divTrunc(r - 1, kit.blocks.qmm.lane_qmm.MAX_ROWS) + 1;
    var out: [4]l.Array = undefined;
    for (out[0..@intCast(calls)], 0..) |*o, i| {
        const at: c_int = @intCast(i);
        const some_rows = try g.sliceAxis(x, 0, @divTrunc(at * r, calls), @divTrunc((at + 1) * r, calls));
        o.* = try g.adopt((try kit.blocks.qmm.lane_qmm.qmm(some_rows, m.w, m.scales, m.biases, 8, l.Packed.group, g.s)) orelse return error.Declined);
    }
    return g.concat(out[0..@intCast(calls)], 0);
}

/// The words of `half` for all rows, its three products by the kit's kernel.
fn inCalls(g: *l.Graph, w: *const experts.Weights, h: []const f32, ids: []const u32, wts: []const f32, rows: usize) ![]const u16 {
    const r: c_int = @intCast(rows);
    const x = try tk.bf16Array(g, h, &.{ r, hidden });
    const picked = try g.fromSlice(u32, ids, &.{ r, topk });
    const by = try g.fromSlice(f32, wts, &.{ r, topk });
    const sum = (try experts.joined(g, w, try parted(g, w.latent, x), try parted(g, w.shared, x), .{ .ids = picked, .weights = by }, false)) orelse return error.Declined;
    return tk.words(g, try parted(g, w.close, sum));
}

/// The first width above the special 8-bit tiles.
const least = @max(few_forms.tile_rows, experts.vector_rows) + 1;
/// How much further from the true sums than by the kit's product a row may be by MLX's, the worst of the rows looked at. The kit multiplies the codes
/// as they are; MLX makes BF16 weights of them first, and that rounding comes on top of the output's own. On an M5 Ultra 1.10 to 1.47 at 128 to 384
/// rows, and from 4.5 on with the scales blunt.
const mlx_further = 2;

fn check(b: *Block, rows: usize, among: u32, look: []const usize) !void {
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const w = try b.weights(&g);
    const r: c_int = @intCast(rows);
    const h = try b.host.normal(rows * hidden, 1);
    const ids = try picks(&b.host, rows, among);
    const wts = try b.host.alloc(f32, rows * topk);
    for (wts) |*v| v.* = 0.1 + 0.3 * b.host.prng.random().float(f32);
    const ids_array = try g.fromSlice(u32, ids, &.{ r, topk });
    const decode = r <= experts.planned;
    if (decode) {
        const plan = try g.contiguous(try experts.plan(&g, ids_array, r, bank));
        try kit.mlx_ops.eval(plan);
        try expectPlan(kit.mlx.mlx_array_data_uint32(plan).?[0 .. 2 + 2 * ids.len], ids);
        // A row's parts have the same words in a call of its own.
        const x = try b.host.normal(rows * k, 1);
        const all = try tk.words(&g, try experts.passes(&g, &experts.expert_kernel, &w, try tk.bf16Array(&g, x, &.{ r, k }), ids_array, plan));
        for (look) |i| {
            const one = try g.fromSlice(u32, ids[i * topk ..][0..topk], &.{ 1, topk });
            const alone = try experts.passes(&g, &experts.expert_kernel, &w, try tk.bf16Array(&g, x[i * k ..][0..k], &.{ 1, k }), one, try experts.plan(&g, one, 1, bank));
            try t.expectEqualSlices(u16, try tk.words(&g, alone), all[i * topk * k ..][0 .. topk * k]);
        }
    }
    const got = try some(&g, &w, h, ids, wts, 0, rows, false);
    // From 17 rows on MLX makes the last product, past 128 all three: `got` then has other words than a row among few. The plugin's own kernels
    // promise the same ones there too, which shows once the kit's kernel multiplies.
    const by_mlx = decode and rows >= least;
    const by_kit = if (by_mlx) try inCalls(&g, &w, h, ids, wts, rows) else got;
    // The planted fault: the last product's scales with two of their seven bits cut off.
    var blunt = w;
    if (by_mlx) {
        var close = b.close;
        close.scales = try b.host.alloc(f32, b.close.scales.len);
        for (close.scales, b.close.scales) |*o, s| o.* = @bitCast(@as(u32, @bitCast(s)) & 0xfffc0000);
        blunt.close = try close.arrays(&g, &.{hidden});
    }
    const bad = if (by_mlx) try some(&g, &blunt, h, ids, wts, 0, rows, false) else got;
    var further: [2]f64 = .{ 0, std.math.inf(f64) };
    defer if (by_mlx) std.debug.print("[experts] {d} bits, {d} rows: by MLX up to {d:.3} times as far as by the kit, with blunt scales from {d:.3}\n", .{ b.bits, rows, further[0], further[1] });
    for (look) |i| {
        var want: [hidden]f64 = undefined;
        b.want(h[i * hidden ..][0..hidden], ids[i * topk ..][0..topk], wts[i * topk ..][0..topk], &want);
        const d = tk.distance(got[i * hidden ..][0..hidden], &want);
        if (d > 0.012) std.debug.print("{d} bits, row {d} of {d}: distance {d:.5}\n", .{ b.bits, i, rows, d });
        try t.expect(d <= 0.012);
        if (!decode) continue;
        if (by_mlx) {
            const kits = tk.distance(by_kit[i * hidden ..][0..hidden], &want);
            further[0] = @max(further[0], d / kits);
            further[1] = @min(further[1], tk.distance(bad[i * hidden ..][0..hidden], &want) / kits);
            try t.expect(further[0] < mlx_further and further[1] > mlx_further);
        }
        // From here on the same kernels multiply in `by_kit`, so a row's words are the same.
        if (rows > least) {
            const from = @min(i, rows - least);
            const fewer = try inCalls(&g, &w, h[from * hidden ..][0 .. least * hidden], ids[from * topk ..][0 .. least * topk], wts[from * topk ..][0 .. least * topk], least);
            try t.expectEqualSlices(u16, fewer[(i - from) * hidden ..][0..hidden], by_kit[i * hidden ..][0..hidden]);
        }
        // Alone it goes through vector kernels, which round the gate, the up, the sigmoid and their first product too: up to a fifth more in all.
        const alone = tk.distance(try some(&g, &w, h, ids, wts, i, 1, false), &want);
        if (alone >= 1.3 * d) std.debug.print("{d} bits, row {d} of {d}: distance {d:.5}, alone {d:.5}\n", .{ b.bits, i, rows, d, alone });
        try t.expect(alone < 1.3 * d);
    }
}

test "hy41_tp gpu experts: 4 bits at 1 to 192 rows, with experts more rows picked than a pass takes" {
    try tk.needNax();
    var b = try Block.init(4);
    defer b.host.deinit();
    try check(&b, 1, 24, &.{0});
    try check(&b, 2, 24, &.{1});
    try check(&b, 9, 16, &.{ 0, 8 });
    try check(&b, 16, 16, &.{ 0, 15 });
    try check(&b, 17, 16, &.{ 0, 16 });
    try check(&b, 128, 24, &.{ 64, 127 });
    try check(&b, 129, 24, &.{ 0, 128 });
    try check(&b, 192, 24, &.{ 127, 128, 191 });
}

test "hy41_tp gpu experts: a plan of 193 to 384 rows gives each row the words it has among few, and the sorted gathers the same sums" {
    try tk.needNax();
    defer experts.planned = experts.round_plan_rows;
    for ([_]c_int{ round_rows, experts.decode_rows }) |most| {
        experts.planned = most;
        var b = try Block.init(4);
        defer b.host.deinit();
        try check(&b, 193, 24, &.{ 0, 191, 192 });
        try check(&b, 256, 24, &.{ 128, 255 });
        try check(&b, 320, 24, &.{ 255, 256, 319 });
        try check(&b, round_rows, 24, &.{ 0, 255, 256, round_rows - 1 });
    }
}

test "hy41_tp gpu experts: 5 to 8 rows take other kernels where each is another request's, no others do" {
    try tk.needNax();
    var b = try Block.init(4);
    defer b.host.deinit();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const w = try b.weights(&g);
    const h = try b.host.normal(9 * hidden, 1);
    const ids = try picks(&b.host, 9, bank);
    const wts = try b.host.alloc(f32, 9 * topk);
    @memset(wts, 0.25);
    for ([_]usize{ 4, 5, 8, 9 }, [_]bool{ true, true, false, true }) |rows, same| {
        const together = try some(&g, &w, h, ids, wts, 0, rows, false);
        try t.expectEqual(same, std.mem.eql(u16, together, try some(&g, &w, h, ids, wts, 0, rows, true)));
    }
    // 5 rows of one request take them too, and each has the words it has among 4; 6 do not.
    const among4 = try some(&g, &w, h, ids, wts, 0, 4, false);
    {
        const was = few_forms.count;
        const five = try some(&g, &w, h, ids, wts, 0, 5, false);
        try t.expect(std.mem.eql(u16, five, try some(&g, &w, h, ids, wts, 0, 5, true)));
        try t.expect(std.mem.eql(u16, among4, five[0..among4.len]));
        try t.expect(!std.mem.eql(u16, try some(&g, &w, h, ids, wts, 0, 6, false), try some(&g, &w, h, ids, wts, 0, 6, true)));
        const got = few_forms.count.since(was);
        try t.expectEqual(1, got.nears);
    }
}

/// Codes of which few are not zero's, with whole weights: a slot's gate is 0, 8 or past the limit, its up a whole number, often past it.
fn setWhole(host: *tk.Host, m: *const tk.Matrix, gates: bool) void {
    const r = host.prng.random();
    const zero = @as(u8, 1) << @intCast(m.bits - 1);
    for (m.codes, 0..) |*c, i| {
        const gate = gates and i / m.k % (2 * n) < n;
        c.* = if (r.uintLessThan(usize, if (gate) m.k / 2 else m.k / 12) > 0) zero else if (gate) zero + 4 else zero - 7 + r.uintLessThan(u8, 15);
    }
    for (m.scales, m.biases, 0..) |*s, *b, i| {
        s.* = if (gates and i * 64 / m.k % (2 * n) < n) 2 else 1;
        b.* = -s.* * @as(f32, @floatFromInt(zero));
    }
    m.pack();
}

test "hy41_tp gpu experts: the vector kernels give the words of the passes on whole numbers, to the limit and past it" {
    try tk.needNax();
    for ([_]u4{ 4, 5, 6, 8 }) |bits| {
        var host = tk.Host.init(bits);
        defer host.deinit();
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const gate_up = try host.matrix(bank * 2 * n, k, bits, 0.12);
        const down = try host.matrix(bank * k, n, bits, 0.02);
        for ([_]bool{ false, true }) |on_whole| {
            if (on_whole) for ([_]*const tk.Matrix{ &gate_up, &down }) |m| setWhole(&host, m, m == &gate_up);
            var w: experts.Weights = undefined;
            w.blocks = null;
            w.blocks_only = false;
            w.gate_up = try gate_up.arrays(&g, &.{ bank, 2, n });
            w.down = try down.arrays(&g, &.{ bank, k });
            w.bits = bits;
            w.limit = limit;
            for ([_]usize{ 1, 2, 8 }) |rows| {
                const r: c_int = @intCast(rows);
                const x = try host.normal(rows * k, 1);
                if (on_whole) for (x) |*v| {
                    v.* = if (v.* > 0) 1 else 0;
                };
                const low = try tk.bf16Array(&g, x, &.{ r, k });
                const ids = try g.fromSlice(u32, try picks(&host, rows, bank), &.{ r, topk });
                const want = try tk.words(&g, try experts.passes(&g, &experts.expert_kernel, &w, low, ids, try experts.plan(&g, ids, r, bank)));
                const got = try tk.words(&g, (try experts.vectors(&g, &w, low, ids, null)) orelse return error.Declined);
                if (on_whole) {
                    try t.expectEqualSlices(u16, want, got);
                    continue;
                }
                const wide = try host.alloc(f64, want.len);
                for (wide, want) |*o, v| o.* = tk.fromBf16(v);
                try t.expect(tk.distance(got, wide) < 0.006);
            }
            w.limit = limit + 0.5;
            const one = try g.zeros(&.{ 1, k }, .bfloat16);
            try t.expectEqual(null, try experts.vectors(&g, &w, one, try g.zeros(&.{ 1, topk }, .uint32), null));
        }
    }
}

test "hy41_tp experts: one row's second product is cut from the text of the kit that it was compared with" {
    // Another number: the kit's kernel changed. Run the test below on a Mac, and then take the new number.
    try t.expectEqual(14010485220348803364, std.hash.Wyhash.hash(0, experts.down_text));
    try t.expectEqual(4307791102161794596, std.hash.Wyhash.hash(0, experts.down_row_kernel.header));
}

test "hy41_tp experts: a load takes each form of a bank for one row's text once, also behind a bank that has no text" {
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    var forms: experts.RowForms = .{};
    for ([_]struct { bits: c_int, inner: c_int, new: bool }{
        .{ .bits = 8, .inner = 768, .new = true },
        .{ .bits = 4, .inner = 768, .new = true },
        .{ .bits = 4, .inner = 768, .new = false },
        .{ .bits = 4, .inner = 1536, .new = true },
        .{ .bits = 8, .inner = 768, .new = false },
        .{ .bits = 4, .inner = 1536, .new = false },
    }) |b| {
        const side = try g.zeros(&.{ 2, 64, @divExact(b.inner, 64) }, .bfloat16);
        var w: experts.Weights = undefined;
        w.bits = b.bits;
        w.down = .{ .w = try g.zeros(&.{ 2, 64, @divExact(b.inner * b.bits, 32) }, .uint32), .scales = side, .biases = side };
        try t.expectEqual(b.new, forms.isNew(&w));
    }
}

test "hy41_tp gpu one row, experts: the second product has the words of the kit's kernel, a word left out shows, and a text that Metal refuses is not launched again" {
    try tk.needNax();
    defer experts.down_row_ready = true;
    // A rank's half of the experts, and a whole one. 8 bits stay with the kit's kernel.
    for ([_]usize{ 768, 1536 }) |inner| for ([_]u4{ 4, 8 }) |bits| {
        errdefer std.debug.print("{d} inner numbers, {d} bits\n", .{ inner, bits });
        const each: c_int = @intCast(inner);
        var host = tk.Host.init(inner + bits);
        defer host.deinit();
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const gate_up = try host.matrix(bank * 2 * inner, k, bits, 0.12);
        const down = try host.matrix(bank * k, inner, bits, 0.02);
        var w: experts.Weights = undefined;
        w.blocks = null;
        w.blocks_only = false;
        w.gate_up = try gate_up.arrays(&g, &.{ bank, 2, each });
        w.down = try down.arrays(&g, &.{ bank, k });
        w.bits = bits;
        w.limit = limit;
        const own = experts.down_row_kernel;
        defer experts.down_row_kernel = own;
        try t.expectEqual(@intFromBool(bits == 4), try experts.makeRow(&g, &w));
        for (0..4) |_| {
            const x = try tk.bf16Array(&g, try host.normal(k, 1), &.{ 1, k });
            const ids = try g.fromSlice(u32, try picks(&host, 1, bank), &.{ 1, topk });
            experts.down_row_ready = false;
            const want = try tk.words(&g, (try experts.vectors(&g, &w, x, ids, null)) orelse return error.Declined);
            experts.down_row_ready = true;
            try t.expectEqualSlices(u16, want, try tk.words(&g, (try experts.vectors(&g, &w, x, ids, null)) orelse return error.Declined));
            if (bits != 4) continue;
            experts.down_row_kernel = try host.faulty(&own, "i < IT; ++i) {", "i < IT - 1; ++i) {");
            try t.expect(!std.mem.eql(u16, want, try tk.words(&g, (try experts.vectors(&g, &w, x, ids, null)) orelse return error.Declined)));
            experts.down_row_kernel = own;
        }
        if (bits != 4) continue;
        experts.down_row_kernel = try host.faulty(&own, "constexpr int N = OUTER;", "constexpr int N = no_such_name;");
        try t.expect(std.meta.isError(experts.makeRow(&g, &w)));
    };
}

test "hy41_tp gpu trials: experts unpacked to BF16 first give the same parts but for rounding" {
    try tk.needNax();
    const rows = 17;
    for ([_]u4{ 4, 5, 6, 8 }) |bits| {
        var b = try Block.init(bits);
        defer b.host.deinit();
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const w = try b.weights(&g);
        const ids = try g.fromSlice(u32, try picks(&b.host, rows, bank), &.{ rows, topk });
        const x = try tk.bf16Array(&g, try b.host.normal(rows * k, 1), &.{ rows, k });
        const plan = try experts.plan(&g, ids, rows, bank);
        const own = try tk.words(&g, try experts.passes(&g, &experts.expert_kernel, &w, x, ids, plan));
        const other = try tk.words(&g, try experts.passes(&g, &trials.unpacked, &w, x, ids, plan));
        const want = try b.host.alloc(f64, own.len);
        for (want, own) |*o, v| o.* = tk.fromBf16(v);
        try t.expect(tk.distance(other, want) < 0.01);
    }
}

test "hy41_tp gpu experts: 5, 6 and 8 bits" {
    try tk.needNax();
    for ([_]u4{ 5, 6, 8 }) |bits| {
        var b = try Block.init(bits);
        defer b.host.deinit();
        try check(&b, 12, 20, &.{ 0, 11 });
    }
}

test "hy41_tp gpu experts: a prompt's rows by the kit's sorted gathers, 4 and 8 bits" {
    try tk.needNax();
    defer experts.planned = experts.round_plan_rows;
    for ([_]u4{ 4, 8 }) |bits| {
        var b = try Block.init(bits);
        defer b.host.deinit();
        experts.planned = experts.decode_rows;
        try check(&b, 193, 24, &.{ 0, 192 });
        try check(&b, 300, 24, &.{ 1, 299 });
        experts.planned = experts.round_plan_rows;
        try check(&b, round_rows + 1, 24, &.{ 1, round_rows });
    }
}

/// `w` with its banks a second time in blocks.
fn withBlocks(g: *l.Graph, w: experts.Weights) !experts.Weights {
    var out = w;
    out.blocks = .{ .gate_up = try experts.inBlocks(g, w.gate_up), .down = try experts.inBlocks(g, w.down) };
    return out;
}

test "hy41_tp experts: in blocks every word of a bank lies once, where the kernel looks for it" {
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    inline for (.{ .{ &[_]c_int{ 3, 2, 64 }, 192 }, .{ &[_]c_int{ 3, 128 }, 64 }, .{ &[_]c_int{ 3, 128 }, 512 } }) |c| {
        const lead, const inputs = c;
        const rows = 384;
        const groups = inputs / 64;
        var codes: [rows * inputs / 8]u32 = undefined;
        for (&codes, 0..) |*v, i| v.* = @intCast(i);
        // Whole numbers that BF16 does not hold all of, so the words count.
        var numbers: [rows * groups]u16 = undefined;
        for (&numbers, 0..) |*v, i| v.* = @intCast(i + 1);
        var biases: [numbers.len]u16 = undefined;
        for (&biases, 0..) |*v, i| v.* = @intCast(i + 100);
        const wide = lead.* ++ .{inputs / 8};
        const narrow = lead.* ++ .{groups};
        const p: l.Packed = .{
            .w = try g.fromSlice(u32, &codes, &wide),
            .scales = try g.adopt(kit.mlx.mlx_array_new_data(&numbers, &narrow, narrow.len, .bfloat16)),
            .biases = try g.adopt(kit.mlx.mlx_array_new_data(&biases, &narrow, narrow.len, .bfloat16)),
        };
        const b = try experts.inBlocks(&g, p);
        try t.expect(b.has(lead, inputs, 4));
        const w = try g.contiguous(b.w);
        try kit.mlx_ops.eval(w);
        const got = kit.mlx.mlx_array_data_uint32(w).?[0..codes.len];
        const s = try tk.words(&g, b.scales);
        const z = try tk.words(&g, b.biases);
        // expert.metal: a tile's first row `w0`, step `k`, row `r` of the tile.
        for (0..rows / 32) |tile| for (0..groups) |step| for (0..32) |r| {
            const w0 = tile * 32;
            const from = (w0 * (inputs / 2) + step * 1024) / 4 + r * 8;
            for (got[from..][0..8], 0..) |v, i| try t.expectEqual((w0 + r) * (inputs / 8) + step * 8 + i, v);
            const at = w0 * groups + step * 32 + r;
            const i = (w0 + r) * groups + step;
            try t.expectEqual(numbers[i], s[at]);
            try t.expectEqual(biases[i], z[at]);
        };
        const only = try experts.onlyBlocks(&g, p);
        const tile = @import("expert_blocks.zig").tile_inputs;
        const each = if (inputs % tile == 0) tile / 64 else 1;
        const codes_once = try g.contiguous(only.w);
        try kit.mlx_ops.eval(codes_once);
        const actual = kit.mlx.mlx_array_data_uint32(codes_once).?[0..codes.len];
        const scales = try tk.words(&g, only.scales);
        const offsets = try tk.words(&g, only.biases);
        for (0..rows) |row| for (0..groups) |step| {
            const at = ((row / 32 * (groups / each) + step / each) * 32 + row % 32) * each + step % each;
            const source = row * groups + step;
            try t.expectEqualSlices(u32, codes[source * 8 ..][0..8], actual[at * 8 ..][0..8]);
            try t.expectEqual(numbers[source], scales[at]);
            try t.expectEqual(biases[source], offsets[at]);
        };
        const rows_again = try experts.inRows(&g, only);
        try kit.mlx_ops.eval(rows_again.w);
        try t.expectEqualSlices(u32, &codes, kit.mlx.mlx_array_data_uint32(rows_again.w).?[0..codes.len]);
        try t.expectEqualSlices(u16, &numbers, try tk.words(&g, rows_again.scales));
        try t.expectEqualSlices(u16, &biases, try tk.words(&g, rows_again.biases));
        var seen: [codes.len]bool = @splat(false);
        for (got) |v| {
            try t.expect(!seen[v]);
            seen[v] = true;
        }
    }
}

test "hy41_tp gpu experts: one or two layouts give the same words through vectors, plans and sorted gathers" {
    try tk.needNax();
    var b = try Block.init(4);
    defer b.host.deinit();
    const most = round_rows + 1;
    const h = try b.host.normal(most * hidden, 1);
    const ids = try picks(&b.host, most, bank);
    const wts = try b.host.alloc(f32, most * topk);
    for (wts) |*v| v.* = 0.1 + 0.3 * b.host.prng.random().float(f32);
    for (1..most + 1) |rows| {
        if (std.mem.indexOfScalar(usize, &.{ 1, 2, 3, 4, 40, 64, 128, 192, 193, 256, 320, round_rows, most }, rows) == null and (rows < 5 or rows > 36)) continue;
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const w = try b.weights(&g);
        const both = try withBlocks(&g, w);
        var only = w;
        only.blocks_only = true;
        only.gate_up = try experts.onlyBlocks(&g, w.gate_up);
        only.down = try experts.onlyBlocks(&g, w.down);
        // One copy with nothing in it shows which of the two a call reads.
        var hollow = both;
        hollow.gate_up = try tk.blank(&g, &.{ bank, 2, n }, k, 4);
        hollow.down = try tk.blank(&g, &.{ bank, k }, n, 4);
        for ([_]bool{ false, true }) |apart| {
            errdefer std.debug.print("{d} rows, apart {}\n", .{ rows, apart });
            const want = try some(&g, &w, h, ids, wts, 0, rows, apart);
            try t.expectEqualSlices(u16, want, try some(&g, &both, h, ids, wts, 0, rows, apart));
            try t.expectEqualSlices(u16, want, try some(&g, &only, h, ids, wts, 0, rows, apart));
            if (rows == 1 or rows == 193) {
                defer experts.planned = experts.round_plan_rows;
                defer experts.down_row_ready = true;
                experts.planned = experts.decode_rows;
                experts.down_row_ready = false;
                const again = try some(&g, &w, h, ids, wts, 0, rows, apart);
                try t.expectEqualSlices(u16, again, try some(&g, &only, h, ids, wts, 0, rows, apart));
            }
            // 5 rows of one request go to the vector units too.
            const reads = rows > @as(usize, if (apart) 8 else experts.vector_rows + 1);
            try t.expectEqual(reads, std.mem.eql(u16, want, try some(&g, &hollow, h, ids, wts, 0, rows, apart)));
            if (rows == 193 or rows == most) {
                defer experts.planned = experts.round_plan_rows;
                experts.planned = experts.decode_rows;
                const native = try some(&g, &w, h, ids, wts, 0, rows, apart);
                try t.expectEqualSlices(u16, native, try some(&g, &hollow, h, ids, wts, 0, rows, apart));
                try t.expectEqualSlices(u16, native, try some(&g, &both, h, ids, wts, 0, rows, apart));
                // Recreate a load with no second layout. Only the hollow native bank remains.
                var blank = hollow;
                blank.blocks = null;
                try t.expect(!std.mem.eql(u16, native, try some(&g, &blank, h, ids, wts, 0, rows, apart)));
            }
        }
    }
}

test "hy41_tp gpu experts: a prompt's rows through one weight tile a group, or codes unpacked in pairs, keep the words of the kit's launch" {
    try tk.needNax();
    const single = @import("expert_blocks.zig");
    var b = try Block.init(4);
    defer b.host.deinit();
    const most = 200;
    const x = try b.host.normal(most * k, 1);
    // One tile a group takes 28 to 128 rows an expert of the bank, 42 to 192 rows; the kit's launch what is left, with the codes in pairs. With 17 of
    // its 24 experts picked, some have no tile and some more than one.
    for ([_]u32{ bank, 17 }) |among| for ([_]usize{ 16, 30, 41, 42, 57, 72, 100, 143, 150, 192, most }) |rows| {
        errdefer std.debug.print("{d} rows, {d} experts\n", .{ rows, among });
        const by = try sortedOnHost(b.host.arena.allocator(), try picks(&b.host, rows, among), bank);
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const native = try b.weights(&g);
        const banks = (try withBlocks(&g, native)).blocks.?;
        const m: c_int = @intCast(rows * topk);
        const ids = try g.fromSlice(u32, by[1], &.{m});
        const row = try g.fromSlice(u32, by[2], &.{m});
        const table = try kit.blocks.hc.hc_prefill.sigmoidTable(g.s);
        const in = try tk.bf16Array(&g, x[0 .. rows * k], &.{ @intCast(rows), 1, k });
        const shape = [_]c_int{ bank, 2 * n, -1 };
        const pair: l.Packed = .{ .w = try g.reshape(banks.gate_up.w, &shape), .scales = try g.reshape(banks.gate_up.scales, &shape), .biases = try g.reshape(banks.gate_up.biases, &shape) };
        const mm = kit.blocks.moe.gather_qmm_nax;
        const gate = native.gate_up;
        const down = native.down;
        const want = try g.adopt((try mm.sortedGateUpFused(in, row, try g.reshape(gate.w, &shape), try g.reshape(gate.scales, &shape), try g.reshape(gate.biases, &shape), ids, table, limit, 4, 64, false, true, g.s)) orelse return error.Declined);
        const ref = try g.adopt((try mm.sortedGatherPrompt(want, down.w, down.scales, down.biases, ids, 4, 64, false, true, g.s)) orelse return error.Declined);
        const before = single.streamed_calls;
        const act = (try single.sorted(&g, false, in, pair, ids, row, table, limit)) orelse return error.Declined;
        const got = (try single.sorted(&g, false, act, banks.down, ids, null, table, 0)) orelse return error.Declined;
        try t.expectEqualSlices(u16, try tk.words(&g, want), try tk.words(&g, act));
        try t.expectEqualSlices(u16, try tk.words(&g, ref), try tk.words(&g, got));
        try t.expectEqual(before + @as(usize, if (rows >= 42 and rows <= 192) 2 else 0), single.streamed_calls);
    };
}

/// The stable sort of `ids` by expert: where each slot went, the experts in order, the row of each place.
fn sortedOnHost(a: std.mem.Allocator, ids: []const u32, experts_n: usize) ![3][]u32 {
    var out: [3][]u32 = undefined;
    for (&out) |*o| o.* = try a.alloc(u32, ids.len);
    var at: u32 = 0;
    for (0..experts_n) |e| for (ids, 0..) |id, i| if (id == e) {
        out[0][i] = at;
        out[1][at] = id;
        out[2][at] = @intCast(i / topk);
        at += 1;
    };
    return out;
}

test "hy41_tp gpu experts: a prompt's picks are sorted the same by both scans of the kit, from one block of slots to 544" {
    if (!kit.mlx.metalKernelsAvailable() or kit.mlx.noGpuBackend() or kit.mlx.virtualGpu()) return error.SkipZigTest;
    const route = kit.blocks.moe.verify_kernels;
    defer _ = experts.wideScan(false);
    var prng = std.Random.DefaultPrng.init(0x5CA7);
    const rng = prng.random();
    if (comptime experts.has_wide_scan) try t.expect(route.scanWideServes(512) and route.scanWideServes(384) and !route.scanWideServes(500) and !route.scanWideServes(1024));
    for ([_]usize{ 128, 384, 512 }) |experts_n| for ([_]usize{ 33, 385, 500, 512, 513, 905, 1810, 2048, 4096, 8704 }) |rows| {
        if (experts_n != 512 and rows > 2048) continue;
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const ids = try t.allocator.alloc(u32, rows * topk);
        defer t.allocator.free(ids);
        // Half of the slots on a few experts, the last one among them, as real routes are uneven.
        for (ids) |*id| id.* = @intCast(if (rng.boolean()) experts_n - 1 - rng.uintLessThan(usize, 5) else rng.uintLessThan(usize, experts_n));
        const want = try sortedOnHost(t.allocator, ids, experts_n);
        defer for (want) |x| t.allocator.free(x);
        const input = try g.fromSlice(u32, ids, &.{@intCast(ids.len)});
        for ([_]bool{ false, true }) |wide| {
            errdefer std.debug.print("{d} experts, {d} rows, wide {}\n", .{ experts_n, rows, wide });
            _ = experts.wideScan(wide);
            var got = (try route.moePrefillRoutePack(g.s, input, topk, @intCast(experts_n))) orelse return error.Declined;
            defer got.deinit();
            for ([_]l.Array{ got.inverse, got.sorted, got.lhs }, want) |x, y| {
                try kit.mlx_ops.eval(x);
                try t.expectEqualSlices(u32, y, kit.mlx.mlx_array_data_uint32(x).?[0..y.len]);
            }
        }
    };
}

test "hy41_tp gpu experts: a prompt's rows keep their words with the products made beside the router" {
    try tk.needNax();
    var b = try Block.init(4);
    defer b.host.deinit();
    const most = 700;
    const h = try b.host.normal(most * hidden, 1);
    const ids = try picks(&b.host, most, bank);
    const wts = try b.host.alloc(f32, most * topk);
    for (wts) |*v| v.* = 0.1 + 0.3 * b.host.prng.random().float(f32);
    for ([_]usize{ round_rows, round_rows + 1, 500, most }) |rows| {
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const w = try b.weights(&g);
        const r: c_int = @intCast(rows);
        const x = try tk.bf16Array(&g, h[0 .. rows * hidden], &.{ r, hidden });
        const picks_ref: experts.Route = .{
            .ids = try g.fromSlice(u32, ids[0 .. rows * topk], &.{ r, topk }),
            .weights = try g.fromSlice(f32, wts[0 .. rows * topk], &.{ r, topk }),
        };
        const mid = (try experts.joined(&g, &w, try w.latent.times(&g, x, 8), try w.shared.times(&g, x, 8), picks_ref, false)) orelse return error.Declined;
        const want = try tk.words(&g, try w.close.times(&g, mid, 8));
        try t.expectEqualSlices(u16, want, try some(&g, &w, h, ids, wts, 0, rows, false));
    }
}

test "hy41_tp gpu latent sum: the latent rows and the inner numbers apart have the words they have in one launch" {
    try tk.needNax();
    var b = try Block.init(4);
    defer b.host.deinit();
    const most = 700;
    const h = try b.host.normal(most * hidden, 1);
    const ids = try picks(&b.host, most, bank);
    const wts = try b.host.alloc(f32, most * topk);
    for (wts) |*v| v.* = 0.1 + 0.3 * b.host.prng.random().float(f32);
    // Plans, and the sorted gathers past them.
    for ([_]usize{ 9, least, 116, round_rows, round_rows + 1, most }) |rows| {
        errdefer std.debug.print("{d} rows\n", .{rows});
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const w = try b.weights(&g);
        const r: c_int = @intCast(rows);
        const x = try tk.bf16Array(&g, h[0 .. rows * hidden], &.{ r, hidden });
        const to: experts.Route = .{
            .ids = try g.fromSlice(u32, ids[0 .. rows * topk], &.{ r, topk }),
            .weights = try g.fromSlice(f32, wts[0 .. rows * topk], &.{ r, topk }),
        };
        const both = (try experts.joined(&g, &w, try w.latent.times(&g, x, 8), try w.shared.times(&g, x, 8), to, false)) orelse return error.Declined;
        const got = (try experts.latentHalf(&g, &w, w.shared, x, to, false)) orelse return error.Declined;
        const inner = try tk.words(&g, try g.sliceAxis(both, 1, k, k + n));
        try t.expectEqualSlices(u16, try tk.words(&g, try g.sliceAxis(both, 1, 0, k)), try tk.words(&g, got[0]));
        for (got[1..]) |x_inner| try t.expectEqualSlices(u16, inner, try tk.words(&g, x_inner));
    }
}

test "hy41_tp experts: a router with fewer experts than picks is declined" {
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    try t.expectEqual(null, try experts.route(&g, try g.zeros(&.{ 2, 8 }, .float32), try g.zeros(&.{8}, .float32), 3.998));
    try t.expectEqual(.formats, experts.routeRefusal(g.s, try g.zeros(&.{ 2, 8 }, .float32), try g.zeros(&.{8}, .float32)));
    try t.expectEqual(.formats, experts.routeRefusal(g.s, try g.zeros(&.{ 2, 512 }, .bfloat16), try g.zeros(&.{512}, .float32)));
    const why = experts.routeRefusal(g.s, try g.zeros(&.{ 2, 512 }, .float32), try g.zeros(&.{512}, .float32));
    try t.expect(why == null or why == .no_gpu);
}

test "hy41_tp gpu experts: one row passes over experts whose key is no number, as more rows do, and never names one past the last" {
    try tk.needNax();
    var host = tk.Host.init(79);
    defer host.deinit();
    const random = host.prng.random();
    const nan = std.math.nan(f32);
    var seen: usize = 0;
    for (0..8) |round| {
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const router = try tk.bf16Array(&g, try host.normal(512 * hidden, 0.02), &.{ 512, hidden });
        const x = try host.normal(hidden, 1);
        const row = try tk.bf16Array(&g, x, &.{ 1, hidden });
        const bias = try host.alloc(f32, 512);
        for (bias) |*b| b.* = if (random.uintLessThan(u8, 3) == 0) nan else 0.05 * random.floatNorm(f32);
        const by = try g.fromSlice(f32, bias, &.{512});
        errdefer std.debug.print("round {d}\n", .{round});
        const logits = try ff.affinities(&g, try g.astype(router, .float32), try g.astype(row, .float32));
        const apart = try routeWords(&g, (try experts.route(&g, logits, by, 3.998)) orelse return error.Declined);
        try t.expectEqualSlices(u32, &apart, &try routeWords(&g, (try experts.routeRow(&g, router, row, by, 3.998)) orelse return error.Declined));
        {
            const held = experts.row_route_kernel;
            experts.row_route_kernel = try host.faulty(&held, "k > -INFINITY ? k : -INFINITY", "k");
            defer experts.row_route_kernel = held;
            const other = try routeWords(&g, (try experts.routeRow(&g, router, row, by, 3.998)) orelse return error.Declined);
            seen += @intFromBool(!std.mem.eql(u32, &apart, &other));
        }
        // No number at all: the first 16 experts.
        @memset(x, nan);
        const none = try routeWords(&g, (try experts.routeRow(&g, router, try tk.bf16Array(&g, x, &.{ 1, hidden }), by, 3.998)) orelse return error.Declined);
        for (none[0..topk], none[topk..][0..topk], 0..) |id, twice, i| try t.expectEqual([2]u32{ @intCast(i), @intCast(2 * i) }, [2]u32{ id, twice });
    }
    try t.expect(seen > 0);
}

/// F32 `x @ router.T` of `rows` from row `from` on.
fn affinities(g: *l.Graph, router: l.Array, x: []const f32, from: usize, rows: usize) ![]const f32 {
    const y = try ff.affinities(g, router, try g.fromSlice(f32, x[from * hidden ..][0 .. rows * hidden], &.{ @intCast(rows), hidden }));
    try t.expect(l.is(y, .float32, &.{ @intCast(rows), 512 }));
    try kit.mlx.check(kit.mlx.mlx_array_eval(y));
    return kit.mlx.mlx_array_data_float32(y).?[0 .. rows * 512];
}

test "hy41_tp gpu experts: a row's affinities are the same words alone and among up to 32" {
    var host = tk.Host.init(4);
    defer host.deinit();
    const w = try host.normal(512 * hidden, 0.02);
    const x = try host.normal(33 * hidden, 1);
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const router = try g.fromSlice(f32, w, &.{ 512, hidden });
    const many = try affinities(&g, router, x, 0, 33);
    const all = try affinities(&g, router, x, 0, 32);
    for (0..32) |r| for (0..512) |e| {
        var want: f64 = 0;
        var size: f64 = 0;
        for (w[e * hidden ..][0..hidden], x[r * hidden ..][0..hidden]) |a, b| {
            want += @as(f64, a) * b;
            size += @abs(@as(f64, a) * b);
        }
        for ([_]f32{ all[r * 512 + e], many[r * 512 + e] }) |got| try t.expectApproxEqAbs(want, got, 1e-6 * size);
    };
    for (1..32) |rows| {
        const from = 5 * rows % (33 - rows);
        errdefer std.debug.print("{d} rows from row {d}\n", .{ rows, from });
        try t.expectEqualSlices(f32, all[from * 512 ..][0 .. rows * 512], try affinities(&g, router, x, from, rows));
    }
}

test "hy41_tp gpu experts: the router's picks are the best of 512 with the bias, weighed without it" {
    try tk.needNax();
    var host = tk.Host.init(3);
    defer host.deinit();
    const bias = try host.normal(512, 0.05);
    for ([_]usize{ 1, 8, 128, 2048 }) |rows| {
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const r: c_int = @intCast(rows);
        const logits = try host.normal(rows * 512, 2);
        // F32 numbers that BF16 does not hold.
        for (logits) |*v| v.* += 1e-3 * host.prng.random().float(f32);
        const got = (try experts.route(&g, try g.fromSlice(f32, logits, &.{ r, 512 }), try g.fromSlice(f32, bias, &.{512}), 3.998)) orelse return error.Declined;
        try t.expect(l.is(got.ids, .uint32, &.{ r, topk }) and l.is(got.weights, .float32, &.{ r, topk }));
        try kit.mlx.check(kit.mlx.mlx_array_eval(got.ids));
        try kit.mlx.check(kit.mlx.mlx_array_eval(got.weights));
        const ids = kit.mlx.mlx_array_data_uint32(got.ids).?[0 .. rows * topk];
        const weights = kit.mlx.mlx_array_data_float32(got.weights).?[0 .. rows * topk];
        for (0..rows) |i| {
            var score: [512]f64 = undefined;
            var keys: [512]f64 = undefined;
            for (&score, &keys, logits[i * 512 ..][0..512], bias) |*p, *key, v, b| {
                p.* = 1 / (1 + @exp(-@as(f64, v)));
                key.* = p.* + b;
            }
            const mine = ids[i * topk ..][0..topk];
            var taken: [512]bool = @splat(false);
            var worst = std.math.inf(f64);
            var sum: f64 = 0;
            for (mine) |e| {
                try t.expect(e < 512 and !taken[e]);
                taken[e] = true;
                worst = @min(worst, keys[e]);
                sum += score[e];
            }
            for (keys, taken) |key, is| try t.expect(is or key <= worst + 1e-6);
            for (mine, weights[i * topk ..][0..topk]) |e, w| try t.expectApproxEqRel(3.998 * score[e] / sum, w, 2e-6);
        }
    }
}

fn evaluated(comptime T: type, x: l.Array) ![]const T {
    try kit.mlx.check(kit.mlx.mlx_array_eval(x));
    const data = if (T == u32) kit.mlx.mlx_array_data_uint32(x) else kit.mlx.mlx_array_data_float32(x);
    return data.?[0..kit.mlx.mlx_array_size(x)];
}

/// The words of a router's picks: ids, doubled ids, weights.
fn routeWords(g: *l.Graph, to: experts.Route) ![3 * topk]u32 {
    var out: [3 * topk]u32 = undefined;
    @memcpy(out[0..topk], try evaluated(u32, to.ids));
    @memcpy(out[topk..][0..topk], try evaluated(u32, to.twice orelse try g.add(to.ids, to.ids)));
    for (out[2 * topk ..], try evaluated(f32, to.weights)) |*o, v| o.* = @bitCast(v);
    return out;
}

test "hy41_tp gpu experts: one row is routed in two launches with the words of the three that more rows take" {
    try tk.needNax();
    var host = tk.Host.init(44);
    defer host.deinit();
    const random = host.prng.random();
    var moved: usize = 0;
    for (0..24) |round| {
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const w = try host.normal(512 * hidden, 0.02);
        const x = try host.normal(hidden, 1);
        const bias = try host.alloc(f32, 512);
        for (bias) |*b| b.* = 0.05 * random.floatNorm(f32);
        // Near ties: rows of the router twice, equal or with one number a last place apart, under one bias. A third of the rounds has none, a third
        // so many that the last pick lies among them.
        const pairs: usize = switch (round % 3) {
            0 => 0,
            1 => 64,
            else => 256,
        };
        for (0..pairs) |p| {
            const a = 2 * p;
            const twin = w[(a + 1) * hidden ..][0..hidden];
            @memcpy(twin, w[a * hidden ..][0..hidden]);
            bias[a + 1] = bias[a];
            if (p % 2 == 1) {
                const j = random.uintLessThan(usize, hidden);
                twin[j] = tk.fromBf16(kit.testing.kernel_contract.spec.toBf16(twin[j]) ^ 1);
            }
        }
        const router = try tk.bf16Array(&g, w, &.{ 512, hidden });
        const wide = try g.astype(router, .float32);
        const row = try tk.bf16Array(&g, x, &.{ 1, hidden });
        const by = try g.fromSlice(f32, bias, &.{512});
        const logits = try ff.affinities(&g, wide, try g.astype(row, .float32));
        const apart = try routeWords(&g, (try experts.route(&g, logits, by, 3.998)) orelse return error.Declined);
        const joined = (try experts.routeRow(&g, router, row, by, 3.998)) orelse return error.Declined;
        errdefer std.debug.print("round {d}\n", .{round});
        try t.expectEqualSlices(u32, &apart, &try routeWords(&g, joined));
        try t.expect(joined.twice != null);
        // The fault: the lanes are added in another order.
        const held = experts.row_route_kernel;
        experts.row_route_kernel = try host.faulty(&held, "ushort(16 >> n)", "ushort(1 << n)");
        defer experts.row_route_kernel = held;
        const other = try routeWords(&g, (try experts.routeRow(&g, router, row, by, 3.998)) orelse return error.Declined);
        moved += @intFromBool(!std.mem.eql(u32, &apart, &other));
    }
    try t.expect(moved > 0);
}

test "hy41_tp gpu experts: of equal scores one row picks those that more rows pick, in their order" {
    try tk.needNax();
    var host = tk.Host.init(78);
    defer host.deinit();
    const random = host.prng.random();
    var seen: [5]usize = @splat(0);
    for (0..20) |round| {
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const w = try host.normal(512 * hidden, 0.02);
        const bias = try host.alloc(f32, 512);
        for (bias) |*b| b.* = 0.05 * random.floatNorm(f32);
        switch (round % 5) {
            // Equal keys: all of them, and every seventh.
            1 => {
                for (1..512) |e| @memcpy(w[e * hidden ..][0..hidden], w[0..hidden]);
                @memset(bias, 0.1);
            },
            2 => for (0..512) |e| {
                const like = e % 7;
                if (e >= 7) @memcpy(w[e * hidden ..][0..hidden], w[like * hidden ..][0..hidden]);
                bias[e] = bias[like];
            },
            // All 16 among 32 neighbours, and in the last places.
            3 => for (bias[32 * round ..][0..32]) |*b| {
                b.* += 5;
            },
            4 => for (bias[496..]) |*b| {
                b.* += 5;
            },
            else => {},
        }
        const router = try tk.bf16Array(&g, w, &.{ 512, hidden });
        const row = try tk.bf16Array(&g, try host.normal(hidden, 1), &.{ 1, hidden });
        const by = try g.fromSlice(f32, bias, &.{512});
        errdefer std.debug.print("round {d}\n", .{round});
        const logits = try ff.affinities(&g, try g.astype(router, .float32), try g.astype(row, .float32));
        const apart = try routeWords(&g, (try experts.route(&g, logits, by, 3.998)) orelse return error.Declined);
        try t.expectEqualSlices(u32, &apart, &try routeWords(&g, (try experts.routeRow(&g, router, row, by, 3.998)) orelse return error.Declined));
        // The faults: the lanes are added in another order; half of each group is not looked at; the best group is not compared; of equal keys
        // the later expert goes first; a weight is its neighbour's.
        for ([_]struct { *l.Kernel, []const u8, []const u8 }{
            .{ &experts.row_route_kernel, "ushort(16 >> n)", "ushort(1 << n)" },
            .{ &experts.row_route_kernel, "i < 8; ++i) top", "i < 4; ++i) top" },
            .{ &experts.row_route_kernel, "int q = 0; q < 32;", "int q = 2; q < 32;" },
            .{ &experts.row_route_kernel, "w[i] < me", "w[i] > me" },
            .{ &experts.route_weights_kernel, "sigmoids[lane]", "sigmoids[lane ^ 1]" },
        }, &seen) |f, *m| {
            const held = f[0].*;
            f[0].* = try host.faulty(&held, f[1], f[2]);
            defer f[0].* = held;
            const other = try routeWords(&g, (try experts.routeRow(&g, router, row, by, 3.998)) orelse return error.Declined);
            m.* += @intFromBool(!std.mem.eql(u32, &apart, &other));
        }
    }
    errdefer std.debug.print("faults seen in {any} of 20 rounds\n", .{seen});
    try t.expect(seen[0] > 0);
    for (seen[1..]) |m| try t.expect(m >= 4);

    // Another number of experts goes the way of more rows.
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    try t.expectEqual(null, try experts.routeRow(&g, try g.zeros(&.{ 256, hidden }, .bfloat16), try g.zeros(&.{ 1, hidden }, .bfloat16), try g.zeros(&.{256}, .float32), 1));
}

/// The words of row `i` of a router's picks for `rows` rows.
fn rowWords(g: *l.Graph, to: experts.Route, i: usize) ![3 * topk]u32 {
    const at: c_int = @intCast(i);
    return routeWords(g, .{ .ids = try g.contiguous(try g.sliceAxis(to.ids, 0, at, at + 1)), .weights = try g.contiguous(try g.sliceAxis(to.weights, 0, at, at + 1)), .twice = try g.contiguous(try g.sliceAxis(to.twice.?, 0, at, at + 1)) });
}

test "hy41_tp gpu experts: 2 to 21 rows are routed in one launch, each with the words it has alone and in the launches apart" {
    try tk.needNax();
    var host = tk.Host.init(81);
    defer host.deinit();
    const random = host.prng.random();
    var seen: [8]usize = @splat(0);
    for (0..40) |round| {
        const rows = if (round < 21) 2 + round % 7 else 9 + (round - 21) % 13;
        const r: c_int = @intCast(rows);
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const w = try host.normal(512 * hidden, 0.02);
        const x = try host.normal(rows * hidden, 1);
        const bias = try host.alloc(f32, 512);
        for (bias) |*b| b.* = 0.05 * random.floatNorm(f32);
        switch (round % 5) {
            // Equal keys: all of them, every seventh, or 256 near ties.
            1 => {
                for (1..512) |e| @memcpy(w[e * hidden ..][0..hidden], w[0..hidden]);
                @memset(bias, 0.1);
            },
            2 => for (7..512) |e| {
                @memcpy(w[e * hidden ..][0..hidden], w[e % 7 * hidden ..][0..hidden]);
                bias[e] = bias[e % 7];
            },
            3 => for (0..256) |p| {
                const twin = w[(2 * p + 1) * hidden ..][0..hidden];
                @memcpy(twin, w[2 * p * hidden ..][0..hidden]);
                bias[2 * p + 1] = bias[2 * p];
                const j = random.uintLessThan(usize, hidden);
                if (p % 2 == 1) twin[j] = tk.fromBf16(kit.testing.kernel_contract.spec.toBf16(twin[j]) ^ 1);
            },
            // All 16 among 32 neighbours.
            4 => for (bias[14 * round ..][0..32]) |*b| {
                b.* += 5;
            },
            else => {},
        }
        const router = try tk.bf16Array(&g, w, &.{ 512, hidden });
        const many = try tk.bf16Array(&g, x, &.{ r, hidden });
        const by = try g.fromSlice(f32, bias, &.{512});
        errdefer std.debug.print("round {d}, {d} rows\n", .{ round, rows });
        const apart = (try experts.route(&g, try ff.affinities(&g, try g.astype(router, .float32), try g.astype(many, .float32)), by, 3.998)) orelse return error.Declined;
        const joined = (try experts.routeRows(&g, router, many, by, 3.998)) orelse return error.Declined;
        var want: [21][3 * topk]u32 = undefined;
        for (want[0..rows], 0..) |*o, i| {
            errdefer std.debug.print("row {d}\n", .{i});
            const at: c_int = @intCast(i);
            o.* = try routeWords(&g, (try experts.routeRow(&g, router, try g.contiguous(try g.sliceAxis(many, 0, at, at + 1)), by, 3.998)) orelse return error.Declined);
            try t.expectEqualSlices(u32, o, &try rowWords(&g, joined, i));
            const twice = try g.add(apart.ids, apart.ids);
            try t.expectEqualSlices(u32, o, &try rowWords(&g, .{ .ids = apart.ids, .weights = apart.weights, .twice = twice }, i));
        }
        // The faults: another order of the lanes; half of each group; the best group not compared; the later of equal keys first; the row before's
        // numbers; the weights of a neighbour, in two places; the doubled ids of one.
        for ([_][2][]const u8{
            .{ "ushort(16 >> n)", "ushort(1 << n)" },
            .{ "i < 8; ++i) top", "i < 4; ++i) top" },
            .{ "int q = 0; q < 32;", "int q = 2; q < 32;" },
            .{ "w[i] < me", "w[i] > me" },
            .{ "x + row * (D / 4)", "x + max(row - 1, 0) * (D / 4)" },
            .{ "raw[pick]", "raw[pick ^ 1]" },
            .{ "weights[row * PICKS + lane]", "weights[row * PICKS + (lane ^ 1)]" },
            .{ "twice[row * PICKS + lane] =", "twice[row * PICKS + (lane ^ 1)] =" },
        }, &seen) |f, *m| {
            const held = experts.rows_route_kernel;
            experts.rows_route_kernel = try host.faulty(&held, f[0], f[1]);
            defer experts.rows_route_kernel = held;
            const other = (try experts.routeRows(&g, router, many, by, 3.998)) orelse return error.Declined;
            var differs = false;
            for (want[0..rows], 0..) |*o, i| differs = differs or !std.mem.eql(u32, o, &try rowWords(&g, other, i));
            m.* += @intFromBool(differs);
        }
    }
    errdefer std.debug.print("faults seen in {any} of 40 rounds\n", .{seen});
    try t.expect(seen[0] > 0);
    for (seen[1..]) |m| try t.expect(m >= 7);

    // One row, twenty-two and another number of experts go other ways.
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    for ([_][2]c_int{ .{ 512, 1 }, .{ 512, 22 }, .{ 256, 4 } }) |x| try t.expectEqual(null, try experts.routeRows(&g, try g.zeros(&.{ x[0], hidden }, .bfloat16), try g.zeros(&.{ x[1], hidden }, .bfloat16), try g.zeros(&.{x[0]}, .float32), 1));
}

test "hy41_tp gpu few rows: both blocked products give the kit's words before any slot sum" {
    try tk.needNax();
    const single = @import("expert_blocks.zig");
    const moe = kit.blocks.moe;
    var host = tk.Host.init(526);
    defer host.deinit();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const gate = try (try host.matrix(bank * n, k, 4, 0.12)).arrays(&g, &.{ bank, n });
    const up = try (try host.matrix(bank * n, k, 4, 0.12)).arrays(&g, &.{ bank, n });
    const down = try (try host.matrix(bank * k, n, 4, 0.02)).arrays(&g, &.{ bank, k });
    const a = try experts.onlyBlocks(&g, gate);
    const b = try experts.onlyBlocks(&g, up);
    const c = try experts.onlyBlocks(&g, down);
    for (1..9) |rows| {
        var scope = g.scope();
        defer scope.deinit();
        const r: c_int = @intCast(rows);
        const x = try tk.bf16Array(&scope, try host.normal(rows * k, 1), &.{ r, k });
        const ids = try scope.fromSlice(u32, try picks(&host, rows, bank), &.{ r, topk });
        const want = try scope.adopt((try moe.gather_qmv_rows.gatherQmvGateUpRowsScaled(scope.s, x, gate.w, gate.scales, gate.biases, up.w, up.scales, up.biases, ids, 4, 64, .affine, .{ .clamp = limit })) orelse return error.Declined);
        const got = try single.gateUp(&scope, x, .{ a.w, a.scales, a.biases }, .{ b.w, b.scales, b.biases }, ids, n, limit);
        try t.expectEqualSlices(u16, try tk.words(&scope, want), try tk.words(&scope, got));
        const slots = try scope.reshape(ids, &.{r * topk});
        const expected = try scope.adopt((try moe.gather_qmv.gatherQmv(scope.s, want, down.w, down.scales, down.biases, slots, 4, 64, .affine, true)) orelse return error.Declined);
        try t.expectEqualSlices(u16, try tk.words(&scope, expected), try tk.words(&scope, try single.down(&scope, got, c, slots)));
    }
}

test "hy41_tp experts: only 6 to 8 mixed rows in a single 4 bit layout join the vector calls" {
    var w: experts.Weights = undefined;
    for ([_]c_int{ 4, 5, 6, 8 }) |bits| for ([_]bool{ false, true }) |only| {
        w.bits = bits;
        w.blocks_only = only;
        for (2..12) |rows| {
            try t.expect(!ff.vectorBatch(&w, 1, rows));
            try t.expect(ff.vectorBatch(&w, rows, rows));
            for (2..rows) |users| try t.expectEqual(only and bits == 4 and rows >= 6 and rows <= 8, ff.vectorBatch(&w, users, rows));
        }
    };
}

test "hy41_tp gpu experts: mixed checks use the same vector words as separate rows and stay near float64" {
    try tk.needNax();
    const saved = few_forms.probe;
    defer few_forms.probe = saved;
    var b = try Block.init(4);
    defer b.host.deinit();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    var w = try b.weights(&g);
    w.gate_up = try experts.onlyBlocks(&g, w.gate_up);
    w.down = try experts.onlyBlocks(&g, w.down);
    w.blocks_only = true;
    const h = try b.host.normal(8 * hidden, 1);
    const ids = try picks(&b.host, 8, bank);
    const wts = try b.host.alloc(f32, 8 * topk);
    @memset(wts, 0.25);
    for (6..9) |rows| {
        few_forms.probe = .{};
        const today = try some(&g, &w, h, ids, wts, 0, rows, false);
        try t.expectEqual(0, few_forms.probe.vectors);
        const got = try some(&g, &w, h, ids, wts, 0, rows, ff.vectorBatch(&w, 2, rows));
        try t.expectEqual(1, few_forms.probe.vectors);
        try t.expectEqualSlices(u16, today, try some(&g, &w, h, ids, wts, 0, rows, ff.vectorBatch(&w, 1, rows)));
        try t.expectEqualSlices(u16, got, try some(&g, &w, h, ids, wts, 0, rows, true));
        try t.expect(!std.mem.eql(u16, today, got));
        const i = rows - 1;
        var want: [hidden]f64 = undefined;
        b.want(h[i * hidden ..][0..hidden], ids[i * topk ..][0..topk], wts[i * topk ..][0..topk], &want);
        const err = tk.distance(got[i * hidden ..][0..hidden], &want);
        try t.expect(err <= 0.012 and err < 1.3 * tk.distance(today[i * hidden ..][0..hidden], &want));
    }
}

test "hy41_tp gpu reading: a short prompt keeps the release widths' four and two partial sums in order" {
    try tk.needNax();
    var b = try Block.init(4);
    defer b.host.deinit();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    var w = try b.weights(&g);
    // Expand the small test bank to a width served by the wide scan.
    var banks: [128]u32 = undefined;
    for (&banks, 0..) |*e, i| e.* = @intCast(i % bank);
    const indices = try g.fromSlice(u32, &banks, &.{banks.len});
    for ([_]*l.Packed{ &w.gate_up, &w.down }) |p| {
        p.* = try experts.onlyBlocks(&g, .{
            .w = try g.take(p.w, indices, 0),
            .scales = try g.take(p.scales, indices, 0),
            .biases = try g.take(p.biases, indices, 0),
        });
    }
    w.blocks_only = true;
    const h = try b.host.normal(384 * hidden, 1);
    const ids = try picks(&b.host, 384, banks.len);
    const wts = try b.host.alloc(f32, ids.len);
    for (wts) |*v| v.* = 0.1 + 0.3 * b.host.prng.random().float(f32);
    for ([_]usize{ 129, 192, 256, 384 }) |rows| {
        var few = g.scope();
        defer few.deinit();
        experts.short_calls = .{ 0, 0 };
        w.prompt_rank = null;
        const want = try some(&few, &w, h, ids, wts, 0, rows, false);
        try t.expectEqual([2]usize{ 0, 0 }, experts.short_calls);
        w.prompt_rank = 0;
        const got = try some(&few, &w, h, ids, wts, 0, rows, false);
        try t.expectEqual([2]usize{ 1, 0 }, experts.short_calls);
        try t.expectEqualSlices(u16, want, got);
    }
}

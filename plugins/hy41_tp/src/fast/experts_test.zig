//! `half` at the release's widths against a float64 result from the same numbers. The bank holds 24 experts instead of 512.

const std = @import("std");
const kit = @import("mlx_serve");
const experts = @import("experts.zig");
const ff = @import("../experts.zig");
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
    return tk.words(g, (try experts.half(g, w, x, picked, by, apart)) orelse return error.Declined);
}

/// `m` times the rows of `x` in calls of no more than the kit's kernel takes.
fn parted(g: *l.Graph, m: l.Packed, x: l.Array) !l.Array {
    const r = kit.mlx_ops.shape(x)[0];
    const calls = @divTrunc(r - 1, kit.blocks.qmm.lane_qmm.MAX_ROWS) + 1;
    var out: [4]l.Array = undefined;
    for (out[0..@intCast(calls)], 0..) |*o, i| {
        const at: c_int = @intCast(i);
        o.* = try m.times(g, try g.sliceAxis(x, 0, @divTrunc(at * r, calls), @divTrunc((at + 1) * r, calls)), 8);
    }
    return g.concat(out[0..@intCast(calls)], 0);
}

/// The words of `half` for all rows, its three products cut into calls, so that the kit's kernel takes them at any number of rows.
fn inCalls(g: *l.Graph, w: *const experts.Weights, h: []const f32, ids: []const u32, wts: []const f32, rows: usize) ![]const u16 {
    const r: c_int = @intCast(rows);
    const x = try tk.bf16Array(g, h, &.{ r, hidden });
    const picked = try g.fromSlice(u32, ids, &.{ r, topk });
    const by = try g.fromSlice(f32, wts, &.{ r, topk });
    const sum = (try experts.joined(g, w, try parted(g, w.latent, x), try parted(g, w.shared, x), picked, by, false)) orelse return error.Declined;
    return tk.words(g, try parted(g, w.close, sum));
}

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
    // Past the rows the kit's kernel takes, MLX makes the three products and rounds their weights to BF16 first: `got` then has other words.
    // The plugin's own kernels promise the same ones there too, which shows once the kit's kernel multiplies, in several calls.
    const by_kit = if (decode and rows > kit.blocks.qmm.lane_qmm.MAX_ROWS) try inCalls(&g, &w, h, ids, wts, rows) else got;
    for (look) |i| {
        var want: [hidden]f64 = undefined;
        b.want(h[i * hidden ..][0..hidden], ids[i * topk ..][0..topk], wts[i * topk ..][0..topk], &want);
        const d = tk.distance(got[i * hidden ..][0..hidden], &want);
        if (d > 0.012) std.debug.print("{d} bits, row {d} of {d}: distance {d:.5}\n", .{ b.bits, i, rows, d });
        try t.expect(d <= 0.012);
        if (!decode) continue;
        // From here on the same kernels multiply in `by_kit`, so a row's words are the same.
        const least = @max(l.Packed.few, experts.vector_rows) + 1;
        if (rows > least) {
            const from = @min(i, rows - least);
            const fewer = try some(&g, &w, h, ids, wts, from, least, false);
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
    for ([_]usize{ 4, 5, 8, 9 }, [_]bool{ true, false, false, true }) |rows, same| {
        const together = try some(&g, &w, h, ids, wts, 0, rows, false);
        try t.expectEqual(same, std.mem.eql(u16, together, try some(&g, &w, h, ids, wts, 0, rows, true)));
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
                const got = try tk.words(&g, (try experts.vectors(&g, &w, low, ids)) orelse return error.Declined);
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
            try t.expectEqual(null, try experts.vectors(&g, &w, one, try g.zeros(&.{ 1, topk }, .uint32)));
        }
    }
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
        try check(&b, 9, 20, &.{ 0, 8 });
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
    inline for (.{ .{ &[_]c_int{ 3, 2, 64 }, 192 }, .{ &[_]c_int{ 3, 128 }, 64 } }) |c| {
        const lead, const inputs = c;
        const rows = 384;
        const groups = inputs / 64;
        var codes: [rows * inputs / 8]u32 = undefined;
        for (&codes, 0..) |*v, i| v.* = @intCast(i);
        // Whole numbers that BF16 does not hold all of, so the words count.
        var numbers: [rows * groups]u16 = undefined;
        for (&numbers, 0..) |*v, i| v.* = @intCast(i + 1);
        const wide = lead.* ++ .{inputs / 8};
        const narrow = lead.* ++ .{groups};
        const p: l.Packed = .{
            .w = try g.fromSlice(u32, &codes, &wide),
            .scales = try g.adopt(kit.mlx.mlx_array_new_data(&numbers, &narrow, narrow.len, .bfloat16)),
            .biases = try g.adopt(kit.mlx.mlx_array_new_data(&numbers, &narrow, narrow.len, .bfloat16)),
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
            for ([_]u16{ s[at], z[at] }) |v| try t.expectEqual((w0 + r) * groups + step + 1, v);
        };
        var seen: [codes.len]bool = @splat(false);
        for (got) |v| {
            try t.expect(!seen[v]);
            seen[v] = true;
        }
    }
}

test "hy41_tp gpu experts: blocks give the words of the rows at 1, 2, 5 to 36, 40, 64, 128 rows and up to a round's most, and one row more does not read them" {
    try tk.needNax();
    var b = try Block.init(4);
    defer b.host.deinit();
    const most = round_rows + 1;
    const h = try b.host.normal(most * hidden, 1);
    const ids = try picks(&b.host, most, bank);
    const wts = try b.host.alloc(f32, most * topk);
    for (wts) |*v| v.* = 0.1 + 0.3 * b.host.prng.random().float(f32);
    for (1..most + 1) |rows| {
        if (std.mem.indexOfScalar(usize, &.{ 1, 2, 40, 64, 128, 192, 193, 256, 320, round_rows, most }, rows) == null and (rows < 5 or rows > 36)) continue;
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const w = try b.weights(&g);
        const both = try withBlocks(&g, w);
        // One copy with nothing in it shows which of the two a call reads.
        var hollow = both;
        hollow.gate_up = try tk.blank(&g, &.{ bank, 2, n }, k, 4);
        hollow.down = try tk.blank(&g, &.{ bank, k }, n, 4);
        for ([_]bool{ false, true }) |apart| {
            errdefer std.debug.print("{d} rows, apart {}\n", .{ rows, apart });
            const want = try some(&g, &w, h, ids, wts, 0, rows, apart);
            try t.expectEqualSlices(u16, want, try some(&g, &both, h, ids, wts, 0, rows, apart));
            const reads = rows > @as(usize, if (apart) 8 else experts.vector_rows) and rows <= round_rows;
            try t.expectEqual(reads, std.mem.eql(u16, want, try some(&g, &hollow, h, ids, wts, 0, rows, apart)));
        }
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

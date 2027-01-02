//! An Engram layer's one-row launches at the release's widths against the plain path's words.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const tk = @import("testkit.zig");
const ours = @import("engram.zig");
const engram = @import("../engram.zig");
const hc = @import("hc.zig");

const t = std.testing;
const width = 3072;
const heads = 16;
const each = 96;
/// Numbers of spread `by` around `mid`, BF16 `[n]`.
fn vector(h: *tk.Host, g: *l.Graph, n: usize, mid: f32, by: f32) !l.Array {
    const x = try h.normal(n, by);
    for (x) |*v| v.* = tk.bf16(mid + v.*);
    return tk.bf16Array(g, x, &.{@intCast(n)});
}

/// What four tables found for a token, as it comes off the link: BF16 numbers in F32.
fn finds(h: *tk.Host, g: *l.Graph, tables: usize) !l.Array {
    return g.fromSlice(f32, try h.normal(tables * heads * each, 0.02), &.{ @intCast(tables), 1, heads, each });
}

test "hy41_tp gpu engram: the rows of all Engram tables in one launch have the words of each by itself" {
    try tk.needNax();
    var h = tk.Host.init(71);
    defer h.deinit();
    for (0..8) |_| {
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const found = try finds(&h, &g, 4);
        var tables: [4]engram.Table = undefined;
        for (&tables) |*x| x.head_norms = try g.reshape(try vector(&h, &g, heads * each, 1, 0.2), &.{ heads, each });
        const all = (try engram.rowsAtOnce(&g, &tables, found)) orelse return error.Declined;
        for (&tables, 0..) |*x, i| {
            const n: c_int = @intCast(i);
            const alone = try engram.rowOf(&g, x, try g.reshape(try g.sliceAxis(found, 0, n, n + 1), &.{ 1, heads, each }), .bfloat16);
            try t.expectEqualSlices(u16, try tk.words(&g, alone), try tk.words(&g, try g.sliceAxis(all, 0, n, n + 1)));
        }
        // The fault: the next table's norm.
        const held = ours.found_kernel;
        ours.found_kernel = try h.faulty(&held, "t == 1 ? norm1", "t == 1 ? norm2");
        defer ours.found_kernel = held;
        const other = (try engram.rowsAtOnce(&g, &tables, found)) orelse return error.Declined;
        try t.expect(!std.mem.eql(u16, try tk.words(&g, all), try tk.words(&g, other)));
    }
}

/// Rows before a table: streams, what waits in them, the table's vectors and its products. Every number is held as the release holds it.
pub const Gate = struct {
    x: hc.Streams,
    table: engram.Table,
    each: [hc.mult]engram.Table.Stream,
    products: [engram.most_early]l.Array,

    /// `size`: the streams' spread; `lean`: how far the keys lean towards their stream, so that the gates open or close.
    pub fn init(c: *Gate, h: *tk.Host, g: *l.Graph, size: f32, lean: f32) !void {
        return c.initRows(h, g, 1, size, lean);
    }

    pub fn initRows(c: *Gate, h: *tk.Host, g: *l.Graph, count: usize, size: f32, lean: f32) !void {
        const r: c_int = @intCast(count);
        const rows = try h.normal(count * hc.mult * width, size);
        c.x = .{
            .h = try g.fromSlice(f32, rows, &.{ r, hc.mult, width }),
            .gates = try g.fromSlice(f32, try h.normal(count * 2 * hc.mult, 0.5), &.{ r, 2 * hc.mult }),
            .y = try tk.bf16Array(g, try h.normal(count * width, 3), &.{ r, width }),
            .norm = try g.fromSlice(f32, try h.normal(width, 1), &.{width}),
        };
        var kinds: [3][hc.mult]l.Array = undefined;
        var biases: [1 + hc.mult]l.Array = undefined;
        for (&biases, &c.products, 0..) |*b, *p, i| {
            b.* = try vector(h, g, width, 0, 0.1);
            const x = try h.normal(count * width, 1);
            if (i > 0) for (0..count) |k| for (x[k * width ..][0..width], rows[(k * hc.mult + i - 1) * width ..][0..width], 0..) |*v, s, d| {
                v.* = tk.bf16(v.* + (if (i % 2 == 0) lean else -lean) * s / size * @as(f32, if (d % 7 == 0) 0.5 else 1));
            };
            p.* = try tk.bf16Array(g, x, &.{ r, width });
        }
        for (&kinds, [_]f32{ 1, 1, 0 }) |*kind, mid| for (kind) |*x| {
            x.* = try vector(h, g, width, mid, 0.2);
        };
        for (&c.each, 0..) |*s, i| s.* = .{ .key = .{ .m = undefined, .bias = biases[1 + i] }, .key_norm = kinds[0][i], .query_norm = kinds[1][i], .scale = kinds[2][i] };
        const gamma = try vector(h, g, width, 0, 0.3);
        c.table.value = .{ .m = undefined, .bias = biases[0] };
        c.table.gamma = gamma;
        c.table.streams = &c.each;
        c.table.vectors = .{ .bias = try stack(g, &biases), .key_norm = try stack(g, &kinds[0]), .query_norm = try stack(g, &kinds[1]), .scale = try stack(g, &kinds[2]), .gamma = gamma };
    }

    fn stack(g: *l.Graph, xs: []const l.Array) !l.Array {
        return g.reshape(try g.concat(xs, 0), &.{ @intCast(xs.len), width });
    }

    /// The words of the streams that one launch makes, or the ones it takes the place of.
    fn streams(c: *const Gate, g: *l.Graph, one: bool, quiet: bool) ![]const u32 {
        return c.streamsOf(g, one, &.{@intFromBool(quiet)});
    }

    /// `quiet`: 1 at the rows whose token is silent.
    fn streamsOf(c: *const Gate, g: *l.Graph, one: bool, quiet: []const i32) ![]const u32 {
        ours.at_once = one;
        defer ours.at_once = true;
        const silent = try g.equal(try g.fromSlice(i32, quiet, &.{@intCast(quiet.len)}), try g.fromSlice(i32, &.{1}, &.{1}));
        const out = try g.contiguous(try engram.settledWith(g, &c.table, c.x, c.products[0], &c.products, silent, .{ .norm = 1e-5, .hc = 1e-6, .magnitude = 1.7 }, one));
        try kit.mlx_ops.eval(out);
        return @ptrCast((kit.mlx.mlx_array_data_float32(out) orelse return error.NoData)[0 .. quiet.len * hc.mult * width]);
    }
};

test "hy41_tp gpu one row: an Engram table's part in the streams by one launch has the words of the launches it takes the place of" {
    try tk.needNax();
    ours.gate_kernel.handle = null;
    var h = tk.Host.init(73);
    defer h.deinit();
    for (0..16) |round| {
        errdefer std.debug.print("round {d}\n", .{round});
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        var c: Gate = undefined;
        try c.init(&h, &g, ([_]f32{ 2, 0.01, 200 })[round % 3], ([_]f32{ 0, 0.05, 1, 10 })[round % 4]);
        const today = try c.streams(&g, false, false);
        if (round == 0) try t.expectEqual(null, ours.gate_kernel.handle);
        try t.expectEqualSlices(u32, today, try c.streams(&g, true, false));
        // A text runs once its kernel is there.
        try t.expect(ours.gate_kernel.handle != null);
        // At a silent token the table adds nothing, and the sublayer's output is there all the same.
        const quiet = try c.streams(&g, false, true);
        try t.expectEqualSlices(u32, quiet, try c.streams(&g, true, true));
        try t.expect(!std.mem.eql(u32, today, quiet));
        // The faults: the next key's bias, the value's norm for the key's, `y` by the wrong gate, no root, a silent token that is not.
        for ([_][2][]const u8{
            .{ "bias[(1 + s) * D + first + i]", "bias[(1 + (s + 1) % HC) * D + first + i]" },
            .{ "bfloat(k[i] * k_inv)", "bfloat(k[i] * v_inv)" },
            .{ "gates_in[row * 2 * HC + HC + s]", "gates_in[row * 2 * HC + s]" },
            .{ "metal::precise::sqrt(size > 1e-6f ? size : 1e-6f)", "(size > 1e-6f ? size : 1e-6f)" },
            .{ "silent[row] ? 0.0f : add", "silent[row] ? add : add" },
        }, 0..) |f, i| {
            errdefer std.debug.print("the fault {s}\n", .{f[1]});
            const held = ours.gate_kernel;
            ours.gate_kernel = try h.faulty(&held, f[0], f[1]);
            defer ours.gate_kernel = held;
            const silent = i == 4;
            try t.expect(!std.mem.eql(u32, if (silent) quiet else today, try c.streams(&g, true, silent)));
        }
    }
}

test "hy41_tp gpu engram: a table's part in the streams of several rows by one launch has the words of the launches it takes the place of" {
    try tk.needNax();
    var h = tk.Host.init(79);
    defer h.deinit();
    // MLX sums up to 31 rows and more of them by two kernels; 905 are half a prompt pass.
    for ([_]usize{ 2, 3, 28, 31, 32, 73, 121, 905 }, 0..) |count, round| {
        errdefer std.debug.print("{d} rows\n", .{count});
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        var c: Gate = undefined;
        try c.initRows(&h, &g, count, ([_]f32{ 2, 0.01, 200 })[round % 3], ([_]f32{ 1, 0.05, 0, 10 })[round % 4]);
        const quiet = try h.alloc(i32, count);
        for (quiet, 0..) |*q, i| q.* = @intFromBool(i % 5 == 1);
        ours.gate_kernel.handle = null;
        const today = try c.streamsOf(&g, false, quiet);
        try t.expect(ours.gate_kernel.handle == null);
        try t.expectEqualSlices(u32, today, try c.streamsOf(&g, true, quiet));
        try t.expect(ours.gate_kernel.handle != null);
        // Of two rows the second is silent: its value and key do not show.
        if (count == 2 or count > 73) continue;
        // The faults: every row with the first one's gates, silence, sublayer's output, value or key.
        for ([_][2][]const u8{
            .{ "gates_in[row * 2 * HC + HC + s]", "gates_in[HC + s]" },
            .{ "silent[row] ? 0.0f : add", "silent[0] ? 0.0f : add" },
            .{ "(float(y[from + d]) * y_inv)", "(float(y[d]) * y_inv)" },
            .{ "float(value[from + first + i])", "float(value[first + i])" },
            .{ "float(key[from + first + i])", "float(key[first + i])" },
            .{ "stream_in[HC * from + s * D + d]", "stream_in[s * D + d]" },
        }) |f| {
            errdefer std.debug.print("the fault {s}\n", .{f[1]});
            const held = ours.gate_kernel;
            ours.gate_kernel = try h.faulty(&held, f[0], f[1]);
            defer ours.gate_kernel = held;
            try t.expect(!std.mem.eql(u32, today, try c.streamsOf(&g, true, quiet)));
        }
    }
}

test "hy41_tp engram: a round of up to 32 rows asks for the one launch, a prompt at any number" {
    const declined = @import("../declined.zig").seen(.engram_gate);
    var h = tk.Host.init(83);
    defer h.deinit();
    for ([_]struct { usize, bool, bool }{ .{ 1, false, true }, .{ 2, false, true }, .{ 32, false, true }, .{ 33, false, false }, .{ 33, true, true } }) |c| {
        const count, const prompt, const asks = c;
        errdefer std.debug.print("{d} rows, prompt {}\n", .{ count, prompt });
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        var gate: Gate = undefined;
        try gate.initRows(&h, &g, count, 2, 0.05);
        declined.* = .{};
        ours.gate_kernel.handle = null;
        const silent = try g.equal(try g.zeros(&.{@intCast(count)}, .int32), try g.fromSlice(i32, &.{1}, &.{1}));
        _ = try engram.settledWith(&g, &gate.table, gate.x, gate.products[0], &gate.products, silent, .{ .norm = 1e-5, .hc = 1e-6, .magnitude = 1.7 }, prompt);
        try t.expectEqual(asks, ours.gate_kernel.handle != null or declined.why.contains(.no_gpu));
    }
}

/// A table whose rows' codes are their own numbers, four bytes each, with a scale of their own.
const Numbered = struct {
    const names = 120833;

    /// The map's `names` are those of a release: many tokens count as one, the last entry is the pad's.
    fn table(a: std.mem.Allocator, g: *l.Graph, rand: std.Random, id: u32, size: i64) !engram.Table {
        const map = try a.alloc(i32, names);
        for (map) |*m| m.* = rand.intRangeAtMost(i32, 0, 92619);
        map[7] = 92619;
        map[8] = 0;
        // The pad's entry is the last one: its neighbour must be another number, or a read of that one would not show.
        map[names - 2] = 1234;
        map[names - 1] = 43210;
        const sizes = try a.alloc(i64, heads);
        const starts = try a.alloc(i64, heads);
        var rows: i64 = 0;
        for (sizes, starts) |*n, *from| {
            n.* = size + rand.intRangeLessThan(i64, 0, @divTrunc(size, 8));
            from.* = rows;
            rows += n.*;
        }
        const codes = try a.alloc(u32, @intCast(rows));
        const scales = try a.alloc(i32, codes.len);
        for (codes, scales, 0..) |*c, *s, i| {
            c.* = @intCast(i);
            s.* = rand.int(u16);
        }
        const count: c_int = @intCast(codes.len);
        var x: engram.Table = undefined;
        x.names = try g.fromSlice(i32, map, &.{names});
        x.sizes = try engram.longs(g, sizes);
        x.starts = try engram.longs(g, starts);
        x.codes = try g.call(kit.mlx.mlx_view, .{ try g.fromSlice(u32, codes, &.{ count, 1 }), .uint8 });
        x.scales = try g.call(kit.mlx.mlx_view, .{ try g.astype(try g.fromSlice(i32, scales, &.{ count, 1 }), .uint16), .bfloat16 });
        x.host = .{ .odd = engram.multipliers(0, id, 92619), .sizes = sizes, .starts = starts };
        for (&x.odd, x.host.odd) |*o, m| o.* = try engram.longs(g, &.{m});
        try kit.mlx_ops.evalMany(&.{ x.names, x.codes, x.scales });
        return x;
    }

    /// The token of round `i` behind two others: the map's ends, its largest and smallest entry, ids past it, the pad's, then any.
    fn tokens(rand: std.Random, i: usize) [3]i32 {
        const edges = [_]i32{ 0, 1, 7, 8, names - 2, names - 1, names, names + 500, 120002 };
        var out: [3]i32 = undefined;
        for (&out, 0..) |*x, k| x.* = if (i < edges.len * edges.len) edges[(if (k == 2) i / edges.len else i + 4 * k) % edges.len] else rand.intRangeLessThan(i32, 0, names);
        return out;
    }

    fn equal(g: *l.Graph, a: l.Array, b: l.Array) !bool {
        const same = try g.call(kit.mlx.mlx_array_equal, .{ a, b, false });
        try kit.mlx_ops.eval(same);
        var yes: bool = undefined;
        try kit.mlx.check(kit.mlx.mlx_array_item_bool(&yes, same));
        return yes;
    }
};

/// The bytes of `tables` for the last of `ids` by the launches that serve every other call.
fn plainBytes(g: *l.Graph, tables: []const engram.Table, ids: [3]i32, own: [2]u32) !l.Array {
    var each_of: [4]l.Array = undefined;
    for (each_of[0..tables.len], tables) |*x, *of| x.* = try engram.bytesOf(g, of, try engram.hashed(g, of, try g.fromSlice(i32, &ids, &.{ 1, 3 })), own);
    return g.concat(each_of[0..tables.len], 0);
}

test "hy41_tp gpu one row: a token's rows of all Engram tables in one launch are the bytes of the launches it takes the place of" {
    try tk.needNax();
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var held = l.Graph.init(t.allocator, tk.stream());
    defer held.deinit();
    var h = tk.Host.init(76);
    defer h.deinit();
    var rng: std.Random.DefaultPrng = .init(76);
    var tables: [4]engram.Table = undefined;
    for (&tables, 0..) |*x, i| x.* = try Numbered.table(arena.allocator(), &held, rng.random(), @intCast(2 + 10 * i), 40009);
    const faults = [_][2][]const u8{
        .{ "names[metal::min(past[1]", "names[metal::min(past[0]" },
        .{ "if (FIRST + h >= HALF)", "if (FIRST + h > HALF)" },
        .{ "min(id[0], NAMES - 1)", "min(id[0], NAMES - 2)" },
        .{ "i == W ? uchar", "i != W ? uchar" },
    };
    const names = [_][]const u8{ "older_tokens_swapped", "head_8_looks_one_back", "pads_entry_missed", "scale_bytes_swapped" };
    // Of 16 rounds of three calls. Heads 0 to 7 have no head 8, and in one round the oldest token counts as 0.
    const least = [_]usize{ 45, 30, 48, 45 };
    var seen: [4]usize = @splat(0);
    var bad: [4]l.Kernel = undefined;
    for (&bad, faults, names) |*k, f, name| {
        k.* = try h.faulty(&ours.hash_kernel, f[0], f[1]);
        k.name = try std.fmt.allocPrintSentinel(arena.allocator(), "hy41tp_hash_row_{s}", .{name}, 0);
    }
    for (0..250) |i| for ([_][2]u32{ .{ 0, 8 }, .{ 8, 16 }, .{ 0, 16 } }) |own| {
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const ids = Numbered.tokens(rng.random(), i);
        const id = try g.fromSlice(i32, ids[2..], &.{1});
        const past = try g.fromSlice(i32, ids[0..2], &.{2});
        const count = 1 + i % 4;
        const today = try plainBytes(&g, tables[0..count], ids, own);
        errdefer std.debug.print("ids {any}, own {any}, {d} tables\n", .{ ids, own, count });
        try t.expect(try Numbered.equal(&g, today, (try engram.hashedAtOnce(&g, tables[0..count], own, id, past)) orelse return error.Declined));
        // Rounds with four tables. A fault can hide in one: id 8 counts as 0, and then the oldest token changes no hash.
        if (i % 16 == 3) for (&bad, &seen, 0..) |*k, *n, which| {
            const kept = ours.hash_kernel;
            ours.hash_kernel = k.*;
            defer {
                k.* = ours.hash_kernel;
                ours.hash_kernel = kept;
            }
            // The pad's entry is read for an id past the map.
            const newest = if (which == 2) Numbered.names - 1 else ids[2];
            const right = if (which == 2) try plainBytes(&g, &tables, .{ ids[0], ids[1], newest }, own) else today;
            const wrong = (try engram.hashedAtOnce(&g, &tables, own, try g.fromSlice(i32, &.{newest}, &.{1}), past)) orelse return error.Declined;
            n.* += @intFromBool(!try Numbered.equal(&g, right, wrong));
        };
    };
    var hidden = false;
    for (names, seen, least) |name, n, want| {
        std.debug.print("hash_row, planted fault {s}: seen in {d} of 48 calls, at least {d} wanted\n", .{ name, n, want });
        hidden = hidden or n < want;
    }
    try t.expect(!hidden);
}

test "hy41_tp one row: calls that an Engram launch does not take are declined by name" {
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    var h = tk.Host.init(77);
    defer h.deinit();
    var c: Gate = undefined;
    try c.init(&h, &g, 2, 1);
    const silent = try g.zeros(&.{1}, .bool_);
    const v = &c.table.vectors;
    // Null on a GPU with kernels.
    const why = ours.gateRefusal(g.s, c.x, v, &c.products, silent);
    try t.expect(why == null or why == .no_gpu);
    var x = c.x;
    x.y = try g.astype(x.y, .float32);
    try t.expectEqual(.streams, ours.gateRefusal(g.s, x, v, &c.products, silent));
    const two: hc.Streams = .{ .h = try g.zeros(&.{ 2, hc.mult, width }, .float32), .gates = try g.zeros(&.{ 2, 2 * hc.mult }, .float32), .y = try g.zeros(&.{ 2, width }, .bfloat16), .norm = c.x.norm };
    var pairs: [engram.most_early]l.Array = undefined;
    for (&pairs) |*p| p.* = try g.zeros(&.{ 2, width }, .bfloat16);
    try t.expectEqual(why, ours.gateRefusal(g.s, two, v, &pairs, try g.zeros(&.{2}, .bool_)));
    try t.expectEqual(.formats, ours.gateRefusal(g.s, two, v, &pairs, silent));
    try t.expectEqual(.formats, ours.gateRefusal(g.s, two, v, &c.products, try g.zeros(&.{2}, .bool_)));
    var late = two;
    late.waits = true;
    try t.expectEqual(.rows, ours.gateRefusal(g.s, late, v, &pairs, try g.zeros(&.{2}, .bool_)));
    const wide: hc.Streams = .{ .h = try g.zeros(&.{ 1, hc.mult, 6144 }, .float32), .gates = c.x.gates, .y = try g.zeros(&.{ 1, 6144 }, .bfloat16), .norm = try g.zeros(&.{6144}, .float32) };
    try t.expectEqual(.width, ours.gateRefusal(g.s, wide, v, &c.products, silent));
    // As a pack holds the scales whose every vector is F32.
    var other = v.*;
    other.scale = try g.astype(v.scale, .float32);
    try t.expectEqual(.formats, ours.gateRefusal(g.s, c.x, &other, &c.products, silent));
    try t.expectEqual(.formats, ours.gateRefusal(g.s, c.x, v, &c.products, try g.zeros(&.{2}, .bool_)));

    const table: ours.Hashed = .{ .names = try g.zeros(&.{9}, .int32), .codes = try g.zeros(&.{ 20, 6 }, .uint8), .scales = try g.zeros(&.{ 20, 1 }, .bfloat16) };
    const laws = try g.zeros(&.{2 * (3 + 2 * 8)}, .int64);
    const id = try g.zeros(&.{1}, .int32);
    const past = try g.zeros(&.{2}, .int32);
    try t.expectEqual(why, ours.hashRefusal(g.s, &.{ table, table }, laws, .{ 8, 16 }, id, past));
    try t.expectEqual(.tables, ours.hashRefusal(g.s, &.{}, laws, .{ 8, 16 }, id, past));
    try t.expectEqual(.tables, ours.hashRefusal(g.s, &@as([5]ours.Hashed, @splat(table)), laws, .{ 8, 16 }, id, past));
    try t.expectEqual(.formats, ours.hashRefusal(g.s, &.{ table, table }, laws, .{ 0, 16 }, id, past));
    try t.expectEqual(.formats, ours.hashRefusal(g.s, &.{ table, table }, laws, .{ 8, 16 }, try g.zeros(&.{1}, .uint32), past));
    try t.expectEqual(.formats, ours.hashRefusal(g.s, &.{ table, .{ .names = table.names, .codes = table.codes, .scales = try g.zeros(&.{ 19, 1 }, .bfloat16) } }, laws, .{ 8, 16 }, id, past));
}

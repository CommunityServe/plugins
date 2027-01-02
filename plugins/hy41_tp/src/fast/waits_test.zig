//! The launches that wait for the ranks' sum themselves (`waits.zig`), at the release's widths: a product, a sum on the CPU, a launch that reads it,
//! and on to the next product. Every array against the same chain on the launches they take the place of. The planted faults have to show in each of the texts.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const attn = @import("attn.zig");
const engram = @import("engram.zig");
const engram_test = @import("engram_test.zig");
const facts = @import("../rows.zig");
const five = @import("five.zig");
const five_test = @import("five_test.zig");
const hc = @import("hc.zig");
const l = @import("launch.zig");
const ring_test = @import("ring_test.zig");
const needFastFences = ring_test.needFastFences;
const tk = @import("testkit.zig");
const waits = @import("waits.zig");
const fence_inside = kit.blocks.fence_inside;

const t = std.testing;
const Array = l.Array;
const Graph = l.Graph;
const width = 3072;
const inner = 8192;

/// What reads a sum: the mix before a sublayer, the head's, an Engram table's part, a layer's beginning with two products beside it.
const Reader = enum { mix, head, table, five };

/// Slow links make every reader wait. With `mixed` every other chain has quick ones, where the sum may come as its reader looks.
const Links = enum { slow, mixed };

/// How long the CPU's part of a slow link is to take: a reader starts within a few us of its maker's end, so it surely waits.
const slow_us = 35;

fn evalAll(xs: []const Array) !void {
    const v = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
    defer _ = mlx.mlx_vector_array_free(v);
    try mlx.check(mlx.mlx_eval(v));
}

fn bytes(x: Array) ![]const u8 {
    return (mlx.mlx_array_data_uint8(x) orelse return error.NoData)[0 .. mlx.mlx_array_size(x) * mlx.mlx_array_itemsize(x)];
}

fn plus(g: *Graph, cpu: mlx.mlx_stream, x: Array, y: Array) !Array {
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_add(&o, x, y, cpu));
    return g.adopt(o);
}

/// The ranks' sum as MLX sees it: on the CPU's stream, straight from the product. `more` adds make it a little slower; `rest`, rows of zeros, makes it
/// slow: the CPU adds each to the row before it writes the sum. A few operations, however many rows: many would make MLX hand the chain over in pieces,
/// and a reader handed over late waits for nothing.
fn link(g: *Graph, cpu: mlx.mlx_stream, x: Array, part: Array, more: usize, rest: ?Array) !Array {
    var y = x;
    for (0..more + 1) |_| y = try plus(g, cpu, y, part);
    const many = try plus(g, cpu, y, rest orelse return y);
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&o, many, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 1, width }, 2, &[_]c_int{ 1, 1 }, 2, cpu));
    return plus(g, cpu, try g.adopt(o), part);
}

fn zeros(g: *Graph, cpu: mlx.mlx_stream, rows: c_int) !Array {
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&o, &[_]c_int{ rows, width }, 2, .bfloat16, cpu));
    const z = try g.adopt(o);
    try evalAll(&.{z});
    return z;
}

fn nanos() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, @intCast(ts.sec)) * std.time.ns_per_s + @as(i64, @intCast(ts.nsec));
}

/// The quickest of several links, us.
fn least(cpu: mlx.mlx_stream, x: Array, part: Array, rest: ?Array) !f64 {
    var best = std.math.inf(f64);
    for (0..20) |_| {
        var g = Graph.init(t.allocator, cpu);
        defer g.deinit();
        const y = try link(&g, cpu, x, part, 0, rest);
        const from = nanos();
        try evalAll(&.{y});
        best = @min(best, @as(f64, @floatFromInt(nanos() - from)) / 1e3);
    }
    return best;
}

/// Zeros for a link of `slow_us` on this machine.
fn slowRest(g: *Graph, cpu: mlx.mlx_stream, x: Array, part: Array) !Array {
    const few = 16;
    const one = (try least(cpu, x, part, try zeros(g, cpu, 2 * few)) - try least(cpu, x, part, try zeros(g, cpu, few))) / few;
    var rows: c_int = @intFromFloat(@ceil(std.math.clamp(slow_us / @max(one, 1e-3), 1, 1024)));
    // Beside other work `one` may come out too large, and the link too quick: then more rows, measured again.
    for (0..4) |_| {
        const rest = try zeros(g, cpu, rows);
        // What the slow part adds to a plain sum: the rest is MLX's own way through an evaluation.
        const took = try least(cpu, x, part, rest) - try least(cpu, x, part, null);
        std.debug.print("inside: a slow link takes {d:.1} us longer ({d} rows)\n", .{ took, rows });
        if (took >= 20) return rest;
        rows *= 2;
    }
    return error.LinkNotSlow;
}

test "hy41_tp one row, inside: the readers' slow link takes its time and changes no word" {
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var g = Graph.init(t.allocator, cpu);
    defer g.deinit();
    var h = tk.Host.init(1228);
    defer h.deinit();
    var in: [2]Array = undefined;
    for (&in) |*x| x.* = try tk.bf16Array(&g, try h.normal(width, 1), &.{ 1, width });
    const slow = try link(&g, cpu, in[0], in[1], 0, try slowRest(&g, cpu, in[0], in[1]));
    const quick = try plus(&g, cpu, try plus(&g, cpu, in[0], in[1]), in[1]);
    try evalAll(&.{ slow, quick });
    try t.expectEqualSlices(u8, try bytes(quick), try bytes(slow));
}

const Rig = struct {
    /// Of a chain, a sum each.
    const hops = 24;
    /// Arrays a reader leaves.
    const each = 6;
    /// Chains with inputs of their own, taken in turn: a buffer used again never holds the values it is about to get.
    const sets = 4;
    const Out = [hops * each]Array;

    host: tk.Host,
    g: Graph,
    cpu: mlx.mlx_stream,
    w: l.Packed,
    part: Array,
    case: five_test.Case,
    site: hc.Site,
    head: hc.Site,
    call: five.Call,
    gate: engram_test.Gate,
    silent: Array,
    first: [sets]Array,
    rest: [sets]Array,
    links: [sets]?Array,
    want: [sets]Out,
    turn: usize,

    fn open(r: *Rig, links: Links) !void {
        try tk.needNax();
        try needFastFences();
        const before = fence_inside.counts() orelse return error.MlxWithoutThePatch;
        r.turn = 0;
        r.host = .init(1228);
        errdefer r.host.deinit();
        const h = &r.host;
        r.g = .init(t.allocator, tk.stream());
        errdefer r.g.deinit();
        r.w = try (try h.matrix(width, inner, 8, 1 / @sqrt(@as(f32, inner)))).arrays(&r.g, &.{width});
        r.part = try tk.bf16Array(&r.g, try h.normal(width, 1), &.{ 1, width });
        r.case = try .init(1229, 16);
        errdefer r.case.host.deinit();
        try r.case.row(false);
        r.call = try r.case.call(&r.g, &r.site);
        r.head = .{ .mixes = try r.g.fromSlice(f32, r.case.mixes[0 .. 16 * width], &.{ 4, 4 * width }), .scale = try r.g.fromSlice(f32, r.case.scale[0..1], &.{1}), .base = try r.g.fromSlice(f32, r.case.base[0..4], &.{4}), .norm = r.site.norm };
        try r.gate.init(h, &r.g, 2, 0.05);
        r.silent = try r.g.zeros(&.{1}, .bool_);
        r.cpu = mlx.mlx_default_cpu_stream_new();
        errdefer _ = mlx.mlx_stream_free(r.cpu);
        try evalAll(&.{r.part});
        const slow = try slowRest(&r.g, r.cpu, r.part, r.part);
        for (&r.first, &r.rest, &r.links, 0..) |*x, *rest, *how, i| {
            x.* = try tk.bf16Array(&r.g, try h.normal(width, 1), &.{ 1, width });
            rest.* = try tk.bf16Array(&r.g, try h.normal(inner - width, 1), &.{ 1, inner - width });
            how.* = if (links == .mixed and i % 2 == 1) null else slow;
        }
        for (&r.want, 0..) |*want, i| {
            try r.chain(&r.g, i, false, false, want);
            try evalAll(want);
        }
        try t.expectEqual(before, fence_inside.counts().?);
    }

    fn close(r: *Rig) void {
        _ = mlx.mlx_stream_free(r.cpu);
        r.g.deinit();
        r.case.host.deinit();
        r.host.deinit();
    }

    /// Set `i`'s chain, on the launches MLX waits in front of or on those that ring and wait themselves. `drop`: the products' handles are gone before the
    /// evaluation, as in serving, so that the CPU writes the sum over the product's own values.
    fn chain(r: *Rig, g: *Graph, i: usize, own: bool, drop: bool, out: *Out) !void {
        var x = r.first[i];
        for (0..hops) |k| {
            const in = try g.concat(&.{ x, r.rest[i] }, 1);
            var gone = g.scope();
            defer gone.deinit();
            const made = if (own) (try r.w.ringing(if (drop) &gone else g, in)) orelse return error.Declined else try r.w.times(g, in, 8);
            const sum = try link(g, r.cpu, made, r.part, k % 3, r.links[i]);
            const y = if (own) sum else try facts.landed(g, sum, made, made);
            var s = r.call.x;
            s.y = y;
            s.waits = own;
            const o = out[k * each ..][0..each];
            switch (@as(Reader, @fromBackingInt(@intCast(k % 4)))) {
                .mix, .head => |kind| {
                    const e = try hc.enter(g, s, if (kind == .head) &r.head else &r.site, r.call.eps) orelse return error.Declined;
                    o.* = .{ e.x, e.h, e.gates, e.x, e.x, e.x };
                },
                .table => {
                    s.h = r.gate.x.h;
                    const h = try engram.added(g, s, &r.gate.table.vectors, &r.gate.products, r.silent, r.call.eps.norm, 1e-5) orelse return error.Declined;
                    const e = try hc.enter(g, try hc.settled(g, h), &r.site, r.call.eps) orelse return error.Declined;
                    o.* = .{ h, e.x, e.h, e.gates, e.x, e.x };
                    x = e.x;
                    continue;
                },
                .five => {
                    var call = r.call;
                    call.x = s;
                    const f = try five.kernels.enter(g, &call) orelse return error.Declined;
                    o.* = .{ f.a.x, f.a.h, f.a.gates, f.coeff, f.q, f.kv };
                },
            }
            x = o[0];
        }
    }

    /// The next chain on the launches that ring and wait themselves: the first array with other words.
    pub fn next(r: *Rig) !?usize {
        const i = r.turn % sets;
        const drop = r.turn / sets % 2 == 1;
        r.turn += 1;
        var g = r.g.scope();
        defer g.deinit();
        var got: Out = undefined;
        const before = fence_inside.counts().?;
        try r.chain(&g, i, true, drop, &got);
        try evalAll(&got);
        const now = fence_inside.counts().?;
        // Each sum's two ends, and nothing else.
        try t.expectEqual([2]u64{ hops, hops }, [2]u64{ now[0] - before[0], now[1] - before[1] });
        for (&r.want[i], &got, 0..) |a, b, k| if (!std.mem.eql(u8, try bytes(a), try bytes(b))) return k;
        return null;
    }

    fn readerOf(at: usize) Reader {
        return @fromBackingInt(@intCast(at / each % 4));
    }

    fn tell(at: usize) void {
        std.debug.print("inside: other words in array {d} of the reader '{t}' behind sum {d}\n", .{ at % each, readerOf(at), at / each });
    }
};

test "hy41_tp gpu one row, inside: the launches that wait for a sum themselves give the words of MLX's way, over slow links and quick ones" {
    var r: Rig = undefined;
    try r.open(.mixed);
    defer r.close();
    for (0..10 * Rig.sets) |_| if (try r.next()) |at| {
        Rig.tell(at);
        return error.OtherWords;
    };
}

test "hy41_tp gpu one row, inside: soak of the launches that wait, off unless HY41TP_SOAK_S names its seconds, an hour at most" {
    const time = try ring_test.soakSeconds() orelse return;
    var r: Rig = undefined;
    try r.open(.mixed);
    defer r.close();
    try ring_test.soak(&r, time, Rig.hops, Rig.tell);
}

const wait = blk: {
    const from = std.mem.indexOf(u8, waits.prologue, "if (thread_index_in_threadgroup == 0) mlxserve_wait").?;
    const to = std.mem.indexOf(u8, waits.prologue, "threadgroup bfloat4 landed4").?;
    break :blk waits.prologue[from..to];
};
const end =
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const threadgroup bfloat* landed = (const threadgroup bfloat*)landed4;
    \\
;
/// The row by plain loads, which the compiler leaves in their place.
const plain =
    \\for (uint i = thread_index_in_threadgroup; i < uint(D / 4); i += threads_per_threadgroup.x) {
    \\  const volatile device ushort* at = (const volatile device ushort*)y + 4 * i;
    \\  landed4[i] = bfloat4(as_type<bfloat>(ushort(at[0])), as_type<bfloat>(ushort(at[1])), as_type<bfloat>(ushort(at[2])), as_type<bfloat>(ushort(at[3])));
    \\}
    \\
;
const row = "threadgroup bfloat4 landed4[D / 4];\n";
/// The row is taken before the wait.
const read_first = row ++ plain ++ wait ++ end;
/// The row is read behind the wait, but through the caches, which hold what a look before the wait brought there.
const cached = row ++ plain ++ wait ++ plain ++ end;

const Text = struct { slot: *l.Kernel, reads: []const Reader };
const texts = [_]Text{
    .{ .slot = &hc.row_wait_kernel, .reads = &.{ .mix, .head } },
    .{ .slot = &hc.five_wait_kernel, .reads = &.{.five} },
    .{ .slot = &engram.gate_wait_kernel, .reads = &.{.table} },
};

/// The fault in one text after the other, each until it shows, in a reader that has the text. The good ones show nothing before and behind it.
fn faults(prologue: []const u8) !void {
    var r: Rig = undefined;
    try r.open(.slow);
    defer r.close();
    try t.expectEqual(null, try r.next());
    const most = 200;
    for (texts) |x| {
        const good = x.slot.*;
        x.slot.* = try r.host.faulty(&good, waits.prologue, prologue);
        defer {
            if (x.slot.handle) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
            x.slot.* = good;
        }
        const n, const at = for (0..most) |n| {
            if (try r.next()) |at| break .{ n + 1, at };
        } else {
            std.debug.print("inside: the fault in {s} not seen in {d} chains\n", .{ good.name, most });
            return error.FaultNotSeen;
        };
        std.debug.print("inside: the fault in {s} seen in chain {d}, in '{t}'\n", .{ good.name, n, Rig.readerOf(at) });
        try t.expect(std.mem.indexOfScalar(Reader, x.reads, Rig.readerOf(at)) != null);
    }
    for (0..Rig.sets) |_| if (try r.next()) |at| {
        Rig.tell(at);
        return error.OtherWords;
    };
}

test "hy41_tp gpu one row, inside: a sum read before the wait shows in each launch that waits" {
    try faults(read_first);
}

test "hy41_tp gpu one row, inside: a sum read through the caches shows in each launch that waits" {
    try faults(cached);
}

/// Sums of a few rows, each read by a sublayer's streams or the head's.
const Few = struct {
    const hops = 12;
    const Out = [3 * hops]Array;
    first: Array,
    rest: Array,
    part: Array,
    slow: Array,
    x: hc.Streams,

    fn init(r: *Rig, n: c_int) !Few {
        const g, const h = .{ &r.g, &r.host };
        const u: usize = @intCast(n);
        var x = r.call.x;
        x.h = try g.fromSlice(f32, try h.normal(u * 4 * width, 1), &.{ n, 4, width });
        x.gates = try g.fromSlice(f32, try h.normal(u * 8, 1), &.{ n, 8 });
        const many = @max(2, @divTrunc(kit.mlx_ops.shape(r.links[0].?)[0], n));
        const slow = try g.zeros(&.{ many, n, width }, .bfloat16);
        const f: Few = .{
            .first = try tk.bf16Array(g, try h.normal(u * width, 1), &.{ n, width }),
            .rest = try tk.bf16Array(g, try h.normal(u * (inner - width), 1), &.{ n, inner - width }),
            .part = try tk.bf16Array(g, try h.normal(u * width, 1), &.{ n, width }),
            .slow = slow,
            .x = x,
        };
        try evalAll(&.{ f.first, f.rest, f.part, f.slow, x.h, x.gates });
        return f;
    }

    /// The ranks' sum; every other link is slow.
    fn sum(f: *const Few, r: *Rig, g: *Graph, made: Array, slow: bool) !Array {
        const y = try plus(g, r.cpu, made, f.part);
        if (!slow) return y;
        const n = kit.mlx_ops.shape(y)[0];
        const all = try plus(g, r.cpu, y, f.slow);
        var one = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&one, all, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, n, width }, 3, &[_]c_int{ 1, 1, 1 }, 3, r.cpu));
        var flat = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&flat, try g.adopt(one), &[_]c_int{ n, width }, 2, r.cpu));
        return plus(g, r.cpu, try g.adopt(flat), f.part);
    }

    fn chain(f: *const Few, r: *Rig, g: *Graph, own: bool, out: *Out) !void {
        var x = f.first;
        for (0..hops) |k| {
            const made = try r.w.times(g, try g.concat(&.{ x, f.rest }, 1), 8);
            const y = try f.sum(r, g, made, k % 2 == 0);
            var s = f.x;
            s.y = if (own) y else try facts.landed(g, y, made, made);
            s.waits = own;
            const e = try hc.enter(g, s, if (k % 3 == 2) &r.head else &r.site, r.call.eps) orelse return error.Declined;
            out[3 * k ..][0..3].* = .{ e.x, e.h, e.gates };
            x = e.x;
        }
    }

    /// The first array with other words than `want`, on launches that wait.
    fn other(f: *const Few, r: *Rig, want: *const Out) !?usize {
        var g = r.g.scope();
        defer g.deinit();
        var got: Out = undefined;
        const before = fence_inside.counts().?;
        try f.chain(r, &g, true, &got);
        try evalAll(&got);
        try t.expectEqual(hops, fence_inside.counts().?[0] - before[0]);
        for (want, &got, 0..) |a, b, k| if (!std.mem.eql(u8, try bytes(a), try bytes(b))) return k;
        return null;
    }
};

/// `x` for a launch of a few rows.
fn ofRows(comptime x: []const u8, comptime reads: usize) []const u8 {
    return comptime waits.replaced(x, ")y + 4 * i;", ")y + uint(row) * D + 4 * i;", reads);
}

test "hy41_tp gpu forms: inside: a few rows' streams that wait for the sum themselves give the words of MLX's way, and planted faults show" {
    var r: Rig = undefined;
    try r.open(.slow);
    defer r.close();
    for ([_]c_int{ 2, 3, 5, 6, 8 }) |n| {
        const f: Few = try .init(&r, n);
        var want: Few.Out = undefined;
        try f.chain(&r, &r.g, false, &want);
        try evalAll(&want);
        {
            const kernel = &hc.rows_again_wait_kernel;
            errdefer std.debug.print("\nerror: inside: {d} rows, {s}\n", .{ n, kernel.name });
            for (0..20) |_| try t.expectEqual(null, try f.other(&r, &want));
            if (n != 2 and n != 8) continue;
            const good = kernel.*;
            // Every row takes the first one's sum; the sum is read before the wait; it is read behind the wait, but through the caches.
            for ([_][]const u8{ waits.prologue, ofRows(read_first, 1), ofRows(cached, 2) }, 0..) |bad, i| {
                kernel.* = try r.host.faulty(&good, hc.rows_prologue, bad);
                defer {
                    if (kernel.handle) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
                    kernel.* = good;
                }
                for (0..200) |_| {
                    if (try f.other(&r, &want) != null) break;
                } else {
                    std.debug.print("\nerror: inside: fault {d} in {s} not seen at {d} rows\n", .{ i, good.name, n });
                    return error.FaultNotSeen;
                }
            }
            try t.expectEqual(null, try f.other(&r, &want));
        }
    }
}

test "hy41_tp forms: inside: a few rows' texts that wait read the sum behind the wait alone, each row its own" {
    for ([_][]const u8{hc.rows_again_wait_text}) |text| {
        try fence_inside.check(text, .{ .waits = &.{"y"} });
        try t.expectEqual(4, std.mem.count(u8, text, "mlxserve_wait_get(y, "));
        try t.expectEqual(4, std.mem.count(u8, text, "mlxserve_wait_get(y, uint(row) * D + 4 * i"));
        try t.expect(std.mem.indexOf(u8, text, "y[row") == null and std.mem.indexOf(u8, text, ")y)[") == null);
        // A threadgroup past the rows leaves before it waits.
        try t.expect(std.mem.indexOf(u8, text, ">= y_shape[0]) return;").? < std.mem.indexOf(u8, text, "mlxserve_wait(").?);
    }
}

test "hy41_tp one row, inside: the texts that wait read the sum behind the wait alone, and the check finds a text with a planted fault" {
    for (texts) |of| {
        const text = of.slot.body;
        try fence_inside.check(text, .{ .waits = &.{"y"} });
        try t.expectEqual(4, std.mem.count(u8, text, "mlxserve_wait_get(y, "));
        // `y` as a name, in the code and not in a comment: the four alone, and its shape is another name.
        var found: usize = 0;
        var lines = std.mem.splitScalar(u8, text, '\n');
        while (lines.next()) |line| {
            const code = line[0 .. std.mem.indexOf(u8, line, "//") orelse line.len];
            for (code, 0..) |c, i| {
                const inName = struct {
                    fn f(x: u8) bool {
                        return std.ascii.isAlphanumeric(x) or x == '_' or x == '.';
                    }
                }.f;
                found += @intFromBool(c == 'y' and (i == 0 or !inName(code[i - 1])) and (i + 1 == code.len or !inName(code[i + 1])));
            }
        }
        try t.expectEqual(4, found);
        inline for (.{ read_first, cached }) |fault| {
            const at = std.mem.indexOf(u8, text, waits.prologue).?;
            const bad = try std.mem.concat(t.allocator, u8, &.{ text[0..at], fault, text[at + waits.prologue.len ..] });
            defer t.allocator.free(bad);
            try t.expectError(error.FenceTextMismatch, fence_inside.check(bad, .{ .waits = &.{"y"} }));
        }
    }
}

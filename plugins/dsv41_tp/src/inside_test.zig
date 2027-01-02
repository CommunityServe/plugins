//! The launches that ring for the CPU and wait for it themselves (deepseek_v41/inside.zig) as they stand around the pair's sums: wo_b, a
//! sum on the CPU, router, down, a sum on the CPU, expand, and on to the next wo_b, at the release's widths. Every array of the chain against
//! the same chain with MLX's launches around them. On a Mac's GPU only.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const fence_inside = kit.blocks.fence_inside;
const mxfp8_qmv = kit.blocks.qmm.mxfp8_qmv;
const wo_b_ring = @import("deepseek_v41/decode/decode.zig").wo_b_ring;
const dsv41 = @import("deepseek_v41/deepseek_v41.zig");
const fp4 = @import("deepseek_v41/decode/decode.zig").moe_fp4;
const glm5_expand = @import("glm5_next/expand.zig");
const inside = @import("deepseek_v41/inside.zig");
const lone_test = @import("lone_test.zig");
const testing = std.testing;

const A = mlx.mlx_array;
const Scope = dsv41.Scope;
const wide = lone_test.wide;
const D = 5120;
/// Of a chain. Two sums each.
const hops = 24;
/// Arrays a hop leaves: both sums, the stream, the router's seven.
const per_hop = 10;
/// Chains with inputs of their own, taken in turn: a buffer used again never holds the values it is about to get.
const sets = 4;

/// Which ends of a sum the launches serve themselves.
pub const Way = struct {
    rings: bool = false,
    waits: bool = false,

    pub const both: Way = .{ .rings = true, .waits = true };

    pub fn set(w: Way) void {
        inside.rings_off = !w.rings;
        inside.waits_off = !w.waits;
    }
};

/// A pair serves with it. MLX keeps its first look at it, at its first fence, so a test that sets it comes too late: the test program has to
/// start with it. Without it nothing rings or waits inside a kernel.
pub fn needFastFences() !void {
    const v = std.c.getenv("MLX_METAL_FAST_SYNCH");
    if (v != null and std.mem.eql(u8, std.mem.span(v.?), "1")) return;
    std.debug.print("inside: MLX's fast fences are off: start the test program with MLX_METAL_FAST_SYNCH=1\n", .{});
    return error.FastFencesOff;
}

const Inputs = struct {
    ly: dsv41.Layer,
    sa: dsv41.Split,
    unit: dsv41.Split,
    wo_b: dsv41.Lin,
    e: lone_test.Experts,
    part: A,
    h: A,
    x: [hops]A,
    act: [hops]A,

    fn make(b: anytype, sc: *Scope) !Inputs {
        const f = try lone_test.front(b, sc, 384);
        var in: Inputs = .{
            .ly = f.ly,
            .sa = f.sa,
            .unit = try lone_test.unitOf(sc),
            .wo_b = try b.fp8(sc, &.{D}, 4096),
            .e = try lone_test.experts(b, sc),
            .part = try b.bf(sc, &.{ 1, D }),
            .h = try b.bf(sc, &.{ 1, D }),
            .x = undefined,
            .act = undefined,
        };
        // The router's row goes into `down` with its values.
        in.unit.comb = try sc.ones(&.{ 1, 1, 1 }, .float32);
        for (&in.x, &in.act) |*x, *act| {
            x.* = try b.bf(sc, &.{ 1, 4, D });
            act.* = try b.bf(sc, &.{ 1, 7, wide });
        }
        return in;
    }
};

/// A sum of the ranks as MLX sees it: on the CPU's stream, straight from the maker's array. `more` adds make the link a little slower;
/// `rest`, rows of zeros, makes it slow: the CPU adds each to the values before it writes the sum. A few operations, however many rows:
/// many would make MLX hand the chain over in pieces, and a reader handed over late waits for nothing.
fn link(sc: *Scope, cpu: mlx.mlx_stream, x: A, part: A, more: usize, rest: ?A) !A {
    var y = x;
    for (0..more + 1) |_| y = try plus(sc, cpu, y, part);
    const many = try plus(sc, cpu, y, rest orelse return y);
    var o = mlx.mlx_array_new();
    const same = try sc.res(mlx.mlx_slice(&o, many, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 1, D }, 2, &[_]c_int{ 1, 1 }, 2, cpu), &o);
    return plus(sc, cpu, same, part);
}

fn plus(sc: *Scope, cpu: mlx.mlx_stream, x: A, y: A) !A {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_add(&o, x, y, cpu), &o);
}

/// How long the CPU's part of a slow link is to take: a reader starts within a few us of its maker's end, so it surely waits.
const slow_us = 35;

/// Zeros in `sc` for a link of `slow_us` on this machine, by the quickest of several tries.
fn slowRest(sc: *Scope, cpu: mlx.mlx_stream, x: A, part: A) !A {
    const zeros = struct {
        fn of(sc_: *Scope, s: mlx.mlx_stream, rows: c_int) !A {
            var o = mlx.mlx_array_new();
            const z = try sc_.res(mlx.mlx_zeros(&o, &[_]c_int{ rows, D }, 2, .bfloat16, s), &o);
            try dsv41.evalAll(&.{z});
            return z;
        }
    }.of;
    const least = struct {
        fn us(s: mlx.mlx_stream, x_: A, part_: A, rest: ?A) !f64 {
            var best = std.math.inf(f64);
            for (0..20) |_| {
                var own = Scope.init(testing.allocator, s);
                defer own.deinit();
                const y = try link(&own, s, x_, part_, 0, rest);
                const from = nanos();
                try dsv41.evalAll(&.{y});
                best = @min(best, @as(f64, @floatFromInt(nanos() - from)) / 1e3);
            }
            return best;
        }
    }.us;
    const few = 16;
    const row = (try least(cpu, x, part, try zeros(sc, cpu, 2 * few)) - try least(cpu, x, part, try zeros(sc, cpu, few))) / few;
    const rows: c_int = @intFromFloat(@ceil(std.math.clamp(slow_us / @max(row, 1e-3), 1, 1024)));
    const rest = try zeros(sc, cpu, rows);
    // What the slow part adds to a plain sum: the rest is MLX's own way through an evaluation.
    const took = try least(cpu, x, part, rest) - try least(cpu, x, part, null);
    std.debug.print("inside: a slow link takes {d:.1} us longer ({d} rows)\n", .{ took, rows });
    if (took < 20) return error.LinkNotSlow;
    return rest;
}

/// `rest`: of every link of the chain, null for quick ones. `drop`: the makers' handles are gone before the evaluation, as in serving, so that the
/// CPU writes the sum over the maker's own values.
fn chain(b: anytype, sc: *Scope, in: *const Inputs, cpu: mlx.mlx_stream, rest: ?A, way: Way, drop: bool, out: *[hops * per_hop]A) !void {
    way.set();
    defer Way.both.set();
    sc.lone = true;
    var h = in.h;
    for (0..hops) |k| {
        const oa = try sc.slice(h, -1, 0, 4096);
        var gone = Scope.init(sc.a, sc.s);
        defer gone.deinit();
        // Else `down` is the launch of several rows, which does not ring.
        gone.lone = true;
        const makers = if (drop) &gone else sc;
        const y = try dsv41.ownProduct(makers, &b.m, &in.wo_b, oa) orelse return error.Declined;
        const attn = try link(sc, cpu, y, in.part, k % 4, rest);
        var p: [7]A = undefined;
        try testing.expect(try dsv41.ffnPreOne(sc, &b.m, &in.ly, in.x[k], attn, &in.sa, &p));
        const made = try fp4.runDown(makers, b.m.dec.moe_fp4, 1, wide, D, 1, 8, 6, in.act[k], in.e.down.w, in.e.down.s, in.e.sdn.w, in.e.sdn.s, in.e.idx, try sc.reshape(p[4], &.{ 1, 1, D }), in.unit.post, in.unit.comb);
        const ffn = try link(sc, cpu, try makers.reshape(made, &.{ 1, D }), in.part, (k + 1) % 4, rest);
        const o = out[k * per_hop ..][0..per_hop];
        o[0] = attn;
        o[1] = ffn;
        o[2] = try dsv41.hcExpand(sc, p[0], ffn, &.{ .pre = p[1], .post = p[2], .comb = p[3] });
        o[3..].* = p;
        h = p[4];
    }
}

/// Slow links make every reader wait. With `mixed` every other chain has quick ones, where the sum may come as its reader looks.
const Links = enum { slow, mixed };

/// `sets` chains on MLX's launches, evaluated, to run the other ways against.
fn Rig(comptime P: type) type {
    return struct {
        const Self = @This();
        b: lone_test.Bench(P),
        sc: Scope,
        cpu: mlx.mlx_stream,
        in: [sets]Inputs,
        /// Of each chain's links.
        rest: [sets]?A,
        want: [sets][hops * per_hop]A,
        turn: usize = 0,

        fn open(r: *Self, comptime pack: anytype, links: Links) !void {
            r.turn = 0;
            try r.b.open(pack);
            errdefer r.b.close();
            try needFastFences();
            if (fence_inside.counts() == null) return error.MlxWithoutThePatch;
            r.sc = r.b.scope();
            errdefer r.sc.deinit();
            r.cpu = mlx.mlx_default_cpu_stream_new();
            const before = fence_inside.counts().?;
            var slow: ?A = null;
            for (&r.in, &r.want, &r.rest, 0..) |*in, *want, *rest, i| {
                in.* = try Inputs.make(&r.b, &r.sc);
                if (slow == null) {
                    try dsv41.evalAll(&.{ in.h, in.part });
                    slow = try slowRest(&r.sc, r.cpu, in.h, in.part);
                }
                rest.* = if (links == .mixed and i % 2 == 1) null else slow;
                try chain(&r.b, &r.sc, in, r.cpu, rest.*, .{}, false, want);
                try dsv41.evalAll(want);
            }
            try testing.expectEqual(before, fence_inside.counts().?);
        }

        fn close(r: *Self) void {
            _ = mlx.mlx_stream_free(r.cpu);
            r.sc.deinit();
            r.b.close();
        }

        /// The next chain: the first array with other words.
        fn next(r: *Self, way: Way) !?usize {
            const i = r.turn % sets;
            const drop = r.turn / sets % 2 == 1;
            r.turn += 1;
            var sc = r.b.scope();
            defer sc.deinit();
            var got: [hops * per_hop]A = undefined;
            const before = fence_inside.counts().?;
            try chain(&r.b, &sc, &r.in[i], r.cpu, r.rest[i], way, drop, &got);
            const other = try lone_test.differs(&r.want[i], &got);
            // Each sum's two ends, and nothing else.
            const then = fence_inside.counts().?;
            const each: u64 = 2 * hops;
            errdefer std.debug.print("inside: of {d} sums {d} rung for, {d} waited for, {any}, the makers' handles {s}\n", .{ each, then[1] - before[1], then[0] - before[0], way, if (drop) "gone" else "held" });
            try testing.expectEqual(if (way.waits) each else 0, then[0] - before[0]);
            try testing.expectEqual(if (way.rings) each else 0, then[1] - before[1]);
            return other;
        }
    };
}

fn tell(at: usize) void {
    const names = [per_hop][]const u8{ "attention's sum", "the experts' sum", "expand's stream", "x1", "pre", "post", "comb", "the router's row", "picks", "weights" };
    std.debug.print("inside: other words in {s} of hop {d}\n", .{ names[at % per_hop], at / per_hop });
}

/// Each end alone, and both, over slow and quick links.
pub fn chains(comptime P: type, comptime pack: anytype) !void {
    var r: Rig(P) = undefined;
    try r.open(pack, .mixed);
    defer r.close();
    for ([_]Way{ .{ .rings = true }, .{ .waits = true }, .both }) |way| for (0..10 * sets) |_| {
        if (try r.next(way)) |at| {
            tell(at);
            return error.OtherWords;
        }
    };
}

pub const Fault = enum {
    /// A maker counts itself in before its values are made.
    rung_first,
    /// A maker's values stay in the GPU's caches.
    cached,
    /// A maker's ring goes by the eighth part of its groups.
    short_count,
    /// A reader takes its values before the wait.
    read_first,
    /// A reader takes its values behind the wait, but through the caches, which hold what a look before the wait brought there.
    read_cached,
};

const ring_out = "mlxserve_ring(out_fence_ring, out_fence_ring_value, threadgroups_per_grid.x);";
const ring_y = "mlxserve_ring(y_fence_ring, y_fence_ring_value, threadgroups_per_grid.y);";
const first_thread = "if (thread_index_in_threadgroup == 0) ";
const plain_put = blk: {
    @setEvalBranchQuota(1_000_000);
    break :blk dsv41.patched(fence_inside.HEADER, "*(volatile coherent(system) device uint*)y = ", "*(volatile device uint*)y = ");
};
const FFN_PRE_READ_FIRST = blk: {
    const wait = "if (tid == 0) mlxserve_wait(y_fence_wait, y_fence_wait_value, y_fence_wait_late);";
    const t = dsv41.patched(dsv41.FFN_PRE_WAIT_SOURCE, wait, "float soon[ND];\nfor (int c = 0; c < ND; ++c) soon[c] = float(y[int(tid) + c * TG]);\n" ++ wait);
    break :blk dsv41.patched(t, "float(mlxserve_wait_get(y, uint(d)))", "soon[c]");
};
const EXPAND_READ_FIRST = blk: {
    // Volatile: `x` is read once and used behind the wait, and the compiler may move a plain read there.
    const soon = "const volatile device T* early = x + 4 * d4;\nconst float4 soon = float4(float(early[0]), float(early[1]), float(early[2]), float(early[3]));\n";
    const wait = "if (thread_index_in_threadgroup == 0) mlxserve_wait(x_fence_wait, x_fence_wait_value, x_fence_wait_late);";
    const t = dsv41.patched(glm5_expand.EXPAND_WAIT_SOURCE, wait, soon ++ wait);
    break :blk dsv41.patched(t, expand_gets, "soon");
};

const FFN_PRE_READ_CACHED = blk: {
    const wait = "if (tid == 0) mlxserve_wait(y_fence_wait, y_fence_wait_value, y_fence_wait_late);";
    const t = dsv41.patched(dsv41.FFN_PRE_WAIT_SOURCE, wait, "const volatile device ushort* plain = (const volatile device ushort*)y;\nfor (int c = 0; c < ND; ++c) { const ushort soon = plain[int(tid) + c * TG]; (void)soon; }\n" ++ wait);
    break :blk dsv41.patched(t, "float(mlxserve_wait_get(y, uint(d)))", "float(as_type<bfloat>(ushort(plain[uint(d)])))");
};
const EXPAND_READ_CACHED = blk: {
    const soon = "const volatile device ushort* plain = (const volatile device ushort*)x + 4 * d4;\nfor (int c = 0; c < 4; ++c) { const ushort soon = plain[c]; (void)soon; }\n";
    const wait = "if (thread_index_in_threadgroup == 0) mlxserve_wait(x_fence_wait, x_fence_wait_value, x_fence_wait_late);";
    const t = dsv41.patched(glm5_expand.EXPAND_WAIT_SOURCE, wait, soon ++ wait);
    break :blk dsv41.patched(t, expand_gets, "float4(vec<T, 4>(as_type<T>(ushort(plain[0])), as_type<T>(ushort(plain[1])), as_type<T>(ushort(plain[2])), as_type<T>(ushort(plain[3]))))");
};
const expand_gets = "float4(vec<T, 4>(mlxserve_wait_get(x, 4 * d4), mlxserve_wait_get(x, 4 * d4 + 1), mlxserve_wait_get(x, 4 * d4 + 2), mlxserve_wait_get(x, 4 * d4 + 3)))";

test "dsv41_tp lone row, inside: the tests' slow link takes its time and changes no word" {
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var sc = Scope.init(testing.allocator, cpu);
    defer sc.deinit();
    var rnd: std.Random.DefaultPrng = .init(1228);
    var in: [2]A = undefined;
    for (&in) |*x| {
        var vals: [D / 2]u32 = undefined;
        for (&vals) |*v| v.* = (rnd.random().int(u32) & 0x83FF83FF) + 0x3C003C00;
        x.* = try sc.keep(mlx.mlx_array_new_data(&vals, &[_]c_int{ 1, D }, 2, .bfloat16));
    }
    try dsv41.evalAll(&in);
    const rest = try slowRest(&sc, cpu, in[0], in[1]);
    const slow = try link(&sc, cpu, in[0], in[1], 0, rest);
    const quick = try plus(&sc, cpu, try plus(&sc, cpu, in[0], in[1]), in[1]);
    try testing.expectEqual(null, try lone_test.differs(&.{quick}, &.{slow}));
}

test "dsv41_tp lone row, inside: the check of the texts passes the four and finds the planted faults it can without a GPU" {
    try fence_inside.check(wo_b_ring.SOURCE, .{ .rings = &.{"y"} });
    try fence_inside.check(fp4.DOWN_RING_SOURCE, .{ .rings = &.{"out"} });
    try fence_inside.check(dsv41.FFN_PRE_WAIT_SOURCE, .{ .waits = &.{"y"} });
    try fence_inside.check(glm5_expand.EXPAND_WAIT_SOURCE, .{ .waits = &.{"x"} });
    const rung = comptime ring_out ++ "\n" ++ dsv41.patched(fp4.DOWN_RING_SOURCE, ring_out, "");
    try testing.expectError(error.FenceTextMismatch, fence_inside.check(rung, .{ .rings = &.{"out"} }));
    for ([_][]const u8{ FFN_PRE_READ_FIRST, FFN_PRE_READ_CACHED }) |text| try testing.expectError(error.FenceTextMismatch, fence_inside.check(text, .{ .waits = &.{"y"} }));
    for ([_][]const u8{ EXPAND_READ_FIRST, EXPAND_READ_CACHED }) |text| try testing.expectError(error.FenceTextMismatch, fence_inside.check(text, .{ .waits = &.{"x"} }));
}

/// The fault in one kernel after the other, each until it shows; `read_cached` may stay unseen, as a chip may keep nothing of the look before the
/// wait, and the log says so. The good kernels show nothing before and behind it.
pub fn faults(comptime P: type, comptime pack: anytype, fault: Fault) !void {
    var r: Rig(P) = undefined;
    try r.open(pack, .slow);
    defer r.close();
    const way: Way = if (fault == .read_first or fault == .read_cached) .{ .waits = true } else .{ .rings = true };
    // Expand's kernel is built at its first launch.
    try testing.expectEqual(null, try r.next(.both));
    const kernel = dsv41.buildKernel;
    const down = &r.b.m.dec.moe_fp4.down_ring;
    const wo_b = &r.b.m.dec.wo_b_ring;
    const route = &r.b.m.dec.ffn_pre_wait;
    const ins = wo_b_ring.INS;
    const Plant = struct { slot: *mlx.mlx_fast_metal_kernel, k: mlx.mlx_fast_metal_kernel, name: []const u8 };
    const plants: [2]Plant = switch (fault) {
        .rung_first => .{
            .{ .slot = down, .name = "down", .k = try kernel("dsv41tp_down_ring_first", &fp4.DOWN_INS, &.{"out"}, comptime first_thread ++ ring_out ++ "\n" ++ dsv41.patched(fp4.DOWN_RING_SOURCE, ring_out, ""), fence_inside.HEADER ++ fp4.HEADER) },
            .{ .slot = wo_b, .name = "wo_b", .k = try kernel("dsv41tp_wo_b_ring_first", &ins, &.{"y"}, comptime first_thread ++ ring_y ++ "\n" ++ dsv41.patched(wo_b_ring.SOURCE, ring_y, ""), fence_inside.HEADER ++ mxfp8_qmv.HEADER) },
        },
        .cached => .{
            .{ .slot = down, .name = "down", .k = try kernel("dsv41tp_down_ring_cached", &fp4.DOWN_INS, &.{"out"}, fp4.DOWN_RING_SOURCE, plain_put ++ fp4.HEADER) },
            .{ .slot = wo_b, .name = "wo_b", .k = try kernel("dsv41tp_wo_b_ring_cached", &ins, &.{"y"}, wo_b_ring.SOURCE, plain_put ++ mxfp8_qmv.HEADER) },
        },
        .short_count => .{
            .{ .slot = down, .name = "down", .k = try kernel("dsv41tp_down_ring_short", &fp4.DOWN_INS, &.{"out"}, comptime dsv41.patched(fp4.DOWN_RING_SOURCE, "threadgroups_per_grid.x);", "threadgroups_per_grid.x / 8u);"), fence_inside.HEADER ++ fp4.HEADER) },
            .{ .slot = wo_b, .name = "wo_b", .k = try kernel("dsv41tp_wo_b_ring_short", &ins, &.{"y"}, comptime dsv41.patched(wo_b_ring.SOURCE, "threadgroups_per_grid.y);", "threadgroups_per_grid.y / 8u);"), fence_inside.HEADER ++ mxfp8_qmv.HEADER) },
        },
        .read_first => .{
            .{ .slot = route, .name = "router", .k = try kernel("dsv41tp_ffn_pre_read_first", &dsv41.FFN_PRE_INS, &dsv41.FFN_PRE_OUTS, FFN_PRE_READ_FIRST, fence_inside.HEADER) },
            .{ .slot = &glm5_expand.wait_kernel.?, .name = "expand", .k = try kernel("dsv41tp_expand_read_first", &.{ "x", "res", "post", "comb" }, &.{"out"}, EXPAND_READ_FIRST, fence_inside.HEADER) },
        },
        .read_cached => .{
            .{ .slot = route, .name = "router", .k = try kernel("dsv41tp_ffn_pre_read_cached", &dsv41.FFN_PRE_INS, &dsv41.FFN_PRE_OUTS, FFN_PRE_READ_CACHED, fence_inside.HEADER) },
            .{ .slot = &glm5_expand.wait_kernel.?, .name = "expand", .k = try kernel("dsv41tp_expand_read_cached", &.{ "x", "res", "post", "comb" }, &.{"out"}, EXPAND_READ_CACHED, fence_inside.HEADER) },
        },
    };
    defer for (plants) |p| {
        _ = mlx.mlx_fast_metal_kernel_free(p.k);
    };
    // A rare one was seen in 1 of 21 handoffs on its own (link-small, D1): 200 chains are 4,800 of a kernel.
    const most = 200;
    for (plants) |p| {
        const good = p.slot.*;
        p.slot.* = p.k;
        defer p.slot.* = good;
        const n = for (0..most) |n| {
            if (try r.next(way) != null) break n + 1;
        } else {
            std.debug.print("inside: {t} in {s} not seen in {d} chains{s}\n", .{ fault, p.name, most, if (fault == .read_cached) ": this chip does not show it, so right words do not prove that the read goes past the caches" else "" });
            if (fault == .read_cached) continue;
            return error.FaultNotSeen;
        };
        std.debug.print("inside: {t} in {s} seen in chain {d}\n", .{ fault, p.name, n });
    }
    for (0..sets) |_| if (try r.next(.both)) |at| {
        tell(at);
        return error.OtherWords;
    };
}

/// Both ends, chain after chain for DSV41TP_SOAK_S seconds, an hour at most. Off, and passed, without it.
pub fn soak(comptime P: type, comptime pack: anytype) !void {
    const text = std.c.getenv("DSV41TP_SOAK_S") orelse return;
    const seconds = @min(std.fmt.parseInt(i64, std.mem.span(text), 10) catch return error.BadSoakSeconds, 3600);
    var r: Rig(P) = undefined;
    try r.open(pack, .mixed);
    defer r.close();
    const start = now();
    var ran: usize = 0;
    var wrong: usize = 0;
    while (now() - start < seconds) : (ran += 1) if (try r.next(.both)) |at| {
        wrong += 1;
        if (wrong <= 10) tell(at);
    };
    std.debug.print("SOAK {d} s: {d} sums rung and waited for inside the kernels, {d} chains of {d} wrong\n", .{ now() - start, ran * 2 * hops, wrong, ran });
    if (wrong > 0) return error.OtherWords;
    if (ran == 0) return error.NothingRan;
}

fn now() i64 {
    return @divTrunc(nanos(), std.time.ns_per_s);
}

fn nanos() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, @intCast(ts.sec)) * std.time.ns_per_s + @as(i64, @intCast(ts.nsec));
}

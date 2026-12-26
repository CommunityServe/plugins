//! A projection shared by two ranks against the same one whole, at every width a forward calls it.
//!
//! The tolerance is the kernel contract's: each of the two results lies within `gamma(depth) * mag` of the exact sum
//! (`spec.gamma`, `contract.depth`; `mag` the sum of the terms' magnitudes), so they lie within twice that of each
//! other. The ranks' one extra addition fits, since a half sums fewer blocks than `depth` counts for the whole. No
//! term changes: the ranks split between 128-wide blocks, so both read the whole row's activation scales.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const fp8 = @import("fp8_dynamic.zig");
const ref = @import("fp8_dynamic_ref.zig");
const plan = @import("plan.zig");
const depth = @import("contract.zig").depth;
const gamma = kit.testing.kernel_contract.spec.gamma;
const Graph = kit.mlx_ops.Graph;
const testing = std.testing;

const A = mlx.mlx_array;
const experts = 3;
const top = 2;
const wide = 512;
const narrow = 256;

/// `experts` banks of `[out, in]` E4M3 codes with their scales; the dense projection is the first.
const Bank = struct {
    codes: []u8,
    scales: []f32,
    out: usize,
    in: usize,

    fn init(a: std.mem.Allocator, r: std.Random, out: usize, in: usize) !Bank {
        const b: Bank = .{ .codes = try a.alloc(u8, experts * out * in), .scales = try a.alloc(f32, experts * (out / 128) * (in / 128)), .out = out, .in = in };
        for (b.codes) |*c| c.* = r.uintLessThan(u8, 127) | (r.int(u8) & 128);
        for (b.scales) |*v| v.* = 0.0001 * @exp2(3 * r.float(f32));
        return b;
    }

    fn weight(b: Bank, g: *Graph, routed: bool) !fp8.Weight {
        const e: c_int = experts;
        const out: c_int = @intCast(b.out);
        const in: c_int = @intCast(b.in);
        const skip: usize = if (routed) 0 else 1;
        return .{
            .codes = try g.adopt(mlx.mlx_array_new_data(b.codes.ptr, (&[_]c_int{ e, out, in })[skip..].ptr, @intCast(3 - skip), .uint8)),
            .grid = try g.adopt(mlx.mlx_array_new_data(b.scales.ptr, (&[_]c_int{ e, @divExact(out, 128), @divExact(in, 128) })[skip..].ptr, @intCast(3 - skip), .float32)),
        };
    }
};

/// Rank `rank`'s half of `w` along `axis` from the end (2: rows, 1: columns).
fn half(g: *Graph, w: fp8.Weight, axis: usize, rank: c_int) !fp8.Weight {
    var out: fp8.Weight = undefined;
    inline for (.{ "codes", "grid" }) |f| {
        const x = @field(w, f);
        const sh = mlx.getShape(x);
        const n = @divExact(sh[sh.len - axis], 2);
        @field(out, f) = try g.contiguous(try g.sliceAxis(x, sh.len - axis, rank * n, (rank + 1) * n));
    }
    return out;
}

fn f32s(x: A) ![]const f32 {
    try mlx.check(mlx.mlx_array_eval(x));
    return (mlx.mlx_array_data_float32(x) orelse return error.NoData)[0..mlx.mlx_array_size(x)];
}

test "fp8 dynamic: two ranks' halves of a projection give the whole one within the kernel contract, dense and routed" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var prng = std.Random.DefaultPrng.init(53);
    const r = prng.random();
    const down = try Bank.init(a, r, 128, wide);
    const gate = try Bank.init(a, r, narrow, narrow);
    const up = try Bank.init(a, r, narrow, narrow);
    const x = try a.alloc(u16, top * fp8.max_rows * wide);
    for (x) |*v| v.* = plan.f32ToBf16(r.floatNorm(f32));
    const ids = try a.alloc(u32, top * fp8.max_rows);
    for (ids, 0..) |*v, i| v.* = @intCast((i / top + i % top) % experts);

    for ([_]c_int{ 1, 16, 17, fp8.max_rows }) |rows| for ([_]bool{ false, true }) |routed| {
        errdefer std.debug.print("at {d} {s} rows\n", .{ rows, if (routed) "routed" else "dense" });
        var g = Graph.init(testing.allocator, s);
        defer g.deinit();
        const routes: ?fp8.Routes = if (routed) try .initForBank(try g.adopt(mlx.mlx_array_new_data(ids.ptr, &.{ rows, top }, 2, .uint32)), experts, s) else null;
        defer if (routes) |v| v.deinit();

        // Split by inputs (the down projections): each rank sums its own blocks.
        const slots: usize = @intCast(if (routed) rows * top else rows);
        const input = try g.adopt(mlx.mlx_array_new_data(x.ptr, &.{ @intCast(slots), wide }, 2, .bfloat16));
        const w = try down.weight(&g, routed);
        const whole = try g.adopt(try fp8.project(try g.adopt(try fp8.quantize(input, routes, s)), w, null, routes, 0, .float32, s));
        var parts: [2]A = undefined;
        for (&parts, 0..) |*p, rank| {
            const at: c_int = @intCast(rank * wide / 2);
            const q = try g.adopt(try fp8.quantize(try g.contiguous(try g.sliceAxis(input, 1, at, at + wide / 2)), routes, s));
            p.* = try g.adopt(try fp8.project(q, try half(&g, w, 1, @intCast(rank)), null, routes, 0, .float32, s));
        }
        const want = try f32s(whole);
        const got = try f32s(try g.add(parts[0], parts[1]));
        // A direct launch takes its rows in expert order and writes them back in slot order.
        const order: ?[]const u32 = if (routes) |v| if (v.path == .direct) blk: {
            try mlx.check(mlx.mlx_array_eval(v.order.?));
            break :blk mlx.mlx_array_data_uint32(v.order.?).?[0..slots];
        } else null else null;
        const tolerance = 2 * gamma(@floatFromInt(depth(.{ .rows = @intCast(rows), .n = 128, .k = wide })), 0x1p-24);
        var row: usize = 0;
        // Every slot of a narrow call, and some from each part of a wide one.
        while (row < slots) : (row += 1 + slots / 61) {
            const slot = if (order) |o| o[row] else row;
            var q: [wide]u8 = undefined;
            var sx: [wide / 128]f32 = undefined;
            try ref.quantize(x[row * wide ..][0..wide], &q, &sx);
            const e: usize = if (routed) ids[slot] else 0;
            for (0..128) |j| {
                const sum = ref.dot64(&q, down.codes[(e * 128 + j) * wide ..][0..wide], &sx, down.scales[e * wide / 128 ..][0 .. wide / 128]);
                try testing.expectApproxEqAbs(@as(f64, want[slot * 128 + j]), got[slot * 128 + j], tolerance * sum.mag);
            }
        }

        // Split by outputs (the gate and up projections): each rank's rows are the whole one's, bit for bit.
        const q = try g.adopt(try fp8.quantize(try g.adopt(mlx.mlx_array_new_data(x.ptr, &.{ rows, narrow }, 2, .bfloat16)), routes, s));
        const wg = try gate.weight(&g, routed);
        const wu = try up.weight(&g, routed);
        for (&parts, 0..) |*p, rank| p.* = try g.adopt(try fp8.project(q, try half(&g, wg, 2, @intCast(rank)), try half(&g, wu, 2, @intCast(rank)), routes, 10, .bfloat16, s));
        const mid = try g.astype(try g.adopt(try fp8.project(q, wg, wu, routes, 10, .bfloat16, s)), .float32);
        try testing.expectEqualSlices(f32, try f32s(mid), try f32s(try g.contiguous(try g.astype(try g.concat(&parts, 1), .float32))));
    };
}

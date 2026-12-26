//! One launch of a Metal kernel of this folder: the kernel compiled on its first use, the grid in threads, the outputs owned by the graph.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const tk = @import("testkit.zig");

pub const Array = ops.Array;
pub const Graph = ops.Graph;

pub const Kernel = struct {
    name: [*:0]const u8,
    inputs: []const [*:0]const u8,
    outputs: []const [*:0]const u8,
    body: [:0]const u8,
    /// The matrix unit's headers, or nothing.
    header: [:0]const u8 = "",
    handle: ?mlx.mlx_fast_metal_kernel = null,

    fn compiled(k: *Kernel) !mlx.mlx_fast_metal_kernel {
        if (k.handle) |h| return h;
        const ins = mlx.mlx_vector_string_new_data(k.inputs.ptr, k.inputs.len);
        defer _ = mlx.mlx_vector_string_free(ins);
        const outs = mlx.mlx_vector_string_new_data(k.outputs.ptr, k.outputs.len);
        defer _ = mlx.mlx_vector_string_free(outs);
        const h = mlx.mlx_fast_metal_kernel_new(k.name, ins, outs, k.body, k.header, true, false);
        if (h.ctx == null) return error.MetalKernelCompileFailed;
        k.handle = h;
        return h;
    }
};

pub const Out = struct { []const c_int, ops.Dtype };
pub const Int = struct { [*:0]const u8, c_int };

/// Threads in all and in a group; MLX rounds nothing, so `grid` is a multiple of `group`.
pub const Grid = struct { grid: [3]c_int, group: c_int };

pub fn launch(g: *Graph, k: *Kernel, args: []const Array, at: Grid, ints: []const Int, comptime n: usize, outs: [n]Out) ![n]Array {
    std.debug.assert(args.len == k.inputs.len and n == k.outputs.len and @rem(at.grid[0], at.group) == 0);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for (outs) |o| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, o[0].ptr, o[0].len, o[1]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, at.grid[0], at.grid[1], at.grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, at.group, 1, 1));
    for (ints) |i| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, i[0], i[1]));
    const iv = mlx.mlx_vector_array_new_data(args.ptr, args.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try k.compiled(), iv, cfg, g.s));
    var got: [n]Array = undefined;
    for (&got, 0..) |*a, i| {
        var x = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&x, ov, i));
        a.* = try g.adopt(x);
    }
    return got;
}

pub fn gpuCores() c_int {
    return @intCast(kit.mlx_device.device().gpu_cores);
}

/// The timing program turns `filled` off to compare.
pub var fills = true;

/// Rows for the grid of a launch in which a row takes `each` large threadgroups. The GPU runs a few dozen of those faster when empty ones
/// fill it up to its cores: the kernel returns at once in a row past the call's.
pub fn filled(rows: c_int, each: c_int, cores: c_int) c_int {
    return if (fills and rows * each >= 16) @max(rows, @divTrunc(cores + each - 1, each)) else rows;
}

/// Whether the stream runs on a GPU with matrix units.
pub fn ready(s: ops.Stream) bool {
    return mlx.streamIsGpu(s) and kit.mlx_device.naxAvailable();
}

pub fn is(x: Array, dt: ops.Dtype, shape: []const c_int) bool {
    return x.ctx != null and ops.dtype(x) == dt and std.mem.eql(c_int, ops.shape(x), shape);
}

/// A matrix packed in affine groups of 64 inputs: `w` u32 `[.., n, k * bits / 32]`, `scales` and `biases` BF16 `[.., n, k / 64]`.
pub const Packed = struct {
    pub const group = 64;
    /// Rows that MLX multiplies by 8-bit codes in F32, with a vector kernel. From one more on it would round every weight to BF16 first.
    pub const few = 5;

    w: Array,
    scales: Array,
    biases: Array,

    /// Whether it is `[lead.., k]` at `bits`.
    pub fn has(p: Packed, lead: []const c_int, k: c_int, bits: c_int) bool {
        var sh: [4]c_int = undefined;
        @memcpy(sh[0..lead.len], lead);
        const shape = sh[0 .. lead.len + 1];
        shape[lead.len] = @divTrunc(k * bits, 32);
        if (@rem(k, group) != 0 or !is(p.w, .uint32, shape)) return false;
        shape[lead.len] = @divTrunc(k, group);
        return is(p.scales, .bfloat16, shape) and is(p.biases, .bfloat16, shape);
    }

    /// `x` BF16 `[R, k]` times the matrix, up to 128 rows by the kit's kernel, more by MLX. That is also the quickest for a `few` rows, whose
    /// words may then round otherwise than among more. Past 128 rows most words are others in their last places than among fewer, since MLX
    /// rounds every weight to BF16 there. Two calls of the kit's kernel would keep them; by its time for 128 rows they take twice MLX's.
    pub fn times(p: Packed, g: *Graph, x: Array, bits: c_int) !Array {
        if (bits == 8 and warms) try p.warm(x, g.s);
        if (bits != 8 or ops.shape(x)[0] > few) if (try kit.blocks.qmm.lane_qmm.qmm(x, p.w, p.scales, p.biases, @intCast(bits), group, g.s)) |y| return g.adopt(y);
        return g.qmm(x, p.w, p.scales, p.biases, group, bits);
    }

    /// The first call with a matrix of a new shape also runs the kit's kernels for every other number of rows, once. The kit has up to three past
    /// 16 rows and picks by inputs x outputs x rows; Metal compiles each at its first use, some 0.2 s, and the load's own passes stop at 32 rows.
    /// Four users with drafts then lost 1.4 s in their first replies, and 16 users 1.6 s.
    fn warm(p: Packed, x: Array, s: ops.Stream) !void {
        const n, _ = ops.shape(p.w)[0..2].*;
        const k = ops.shape(x)[1];
        if (n >= 1 << 16 or !ready(s) or (try warmed.getOrPut(std.heap.c_allocator, .{ n, k })).found_existing) return;
        for (warm_rows) |rows| {
            var g = Graph.init(std.heap.c_allocator, s);
            defer g.deinit();
            const y = (try kit.blocks.qmm.lane_qmm.qmm(try g.zeros(&.{ rows, k }, .bfloat16), p.w, p.scales, p.biases, 8, group, g.s)) orelse return;
            try ops.eval(try g.adopt(y));
        }
    }
};

/// A load turns it on: tests and timings compile what they use.
pub var warms = false;
var warmed: std.AutoHashMapUnmanaged([2]c_int, void) = .empty;
/// A kernel of the kit serves at least 2.6 times the rows it begins at, or to the last of 128, so none lies between two of these.
const warm_rows = [_]c_int{ 17, 27, 43, 68, 100, 128 };

test "hy41_tp gpu launch: a matrix's first call runs the kit's kernels for every number of rows and changes no word" {
    try tk.needNax();
    var h = tk.Host.init(11);
    defer h.deinit();
    const n, const k = .{ 2112, 3136 };
    const m = try h.matrix(n, k, 8, 0.02);
    const x = try h.normal(8 * k, 1);
    defer warms = false;
    var words: [2][]u16 = undefined;
    for (&words, [_]bool{ false, true }) |*out, on| {
        var g = Graph.init(std.testing.allocator, tk.stream());
        defer g.deinit();
        warms = on;
        const w = try m.arrays(&g, &.{n});
        const y = try w.times(&g, try tk.bf16Array(&g, x, &.{ 8, k }), 8);
        try ops.eval(y);
        out.* = try h.alloc(u16, 8 * n);
        @memcpy(out.*, mlx.mlx_array_data_bfloat16(y).?[0 .. 8 * n]);
        try std.testing.expectEqual(on, warmed.contains(.{ n, k }));
    }
    try std.testing.expectEqualSlices(u16, words[0], words[1]);
}

test "hy41_tp: no kernel of the kit for 8 bits lies between the rows that a load warms" {
    // The kit's limits for an M5 Ultra (`lane_qmm.limits`), in products.
    const kind = struct {
        fn of(products: i64) u2 {
            return if (products <= 3 << 27) 0 else if (products < 1 << 30) 1 else 2;
        }
    }.of;
    var size: i64 = 1 << 18;
    while (size < 1 << 28) : (size += size >> 5) {
        var seen: [3]bool = @splat(false);
        for (warm_rows) |r| seen[kind(size * r)] = true;
        for (17..129) |r| try std.testing.expect(seen[kind(size * @as(i64, @intCast(r)))]);
    }
}

//! One launch of a Metal kernel of this folder: the kernel compiled on its first use, the grid in threads, the outputs owned by the graph.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const dense = @import("projections.zig");
const tk = @import("testkit.zig");
const forms = @import("../forms.zig");
const small_wide = @import("small_wide.zig");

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

/// Threads in all and in a group, `group` by `tall` by `deep`; MLX rounds nothing, so `grid` is a multiple of them.
pub const Grid = struct { grid: [3]c_int, group: c_int, tall: c_int = 1, deep: c_int = 1 };

pub fn launch(g: *Graph, k: *Kernel, args: []const Array, at: Grid, ints: []const Int, comptime n: usize, outs: [n]Out) ![n]Array {
    std.debug.assert(args.len == k.inputs.len and n == k.outputs.len and @rem(at.grid[0], at.group) == 0);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for (outs) |o| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, o[0].ptr, o[0].len, o[1]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, at.grid[0], at.grid[1], at.grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, at.group, at.tall, at.deep));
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

/// A second text for a fused projection on a BF16 matrix. The two forms share the grid, outputs and all operations
/// outside the weight loads and dot products. The plain form has no scale or bias arguments, even as placeholders.
pub const Projection = struct {
    kernel: Kernel,
    weight: usize,

    pub fn init(comptime source: Kernel, comptime weight: usize) Projection {
        comptime {
            const names = source.inputs;
            std.debug.assert(std.mem.eql(u8, std.mem.span(names[weight]), "w"));
            std.debug.assert(std.mem.eql(u8, std.mem.span(names[weight + 1]), "s"));
            std.debug.assert(std.mem.eql(u8, std.mem.span(names[weight + 2]), "b"));
            return .{ .weight = weight, .kernel = .{
                .name = std.mem.span(source.name) ++ "_bf16",
                .inputs = names[0 .. weight + 1] ++ names[weight + 3 ..],
                .outputs = source.outputs,
                .header = source.header,
                .body = bf16 ++ source.body,
            } };
        }
    }

    /// The caller checks the matrix with `supports` before scheduling these kernels.
    pub fn run(p: *Projection, g: *Graph, original: *Kernel, args: []const Array, at: Grid, ints: []const Int, comptime n: usize, outs: [n]Out) ![n]Array {
        const i = p.weight + 1;
        if (args[i].ctx != null) return launch(g, original, args, at, ints, n, outs);
        std.debug.assert(ops.dtype(args[i - 1]) == .bfloat16 and args[i + 1].ctx == null);
        var plain: [8]Array = undefined;
        @memcpy(plain[0..i], args[0..i]);
        @memcpy(plain[i .. args.len - 2], args[i + 2 ..]);
        return launch(g, &p.kernel, plain[0 .. args.len - 2], at, ints, n, outs);
    }
};

pub const bf16 = "#define HY_BF16 1\n";

/// Whether the server this library is built for has products that ring for the CPU inside their own launch. Its MLX says once more at run time.
pub const rings = @hasDecl(kit.blocks, "fence_inside");

/// The kernel text `text` with `to` in place of `from`, which it holds once.
pub fn edited(comptime text: []const u8, comptime from: []const u8, comptime to: []const u8) [:0]const u8 {
    comptime {
        @setEvalBranchQuota(1_000_000);
        const at = std.mem.indexOf(u8, text, from) orelse @compileError("the kernel's text has no \"" ++ from ++ "\"");
        const rest = text[at + from.len ..];
        if (std.mem.indexOf(u8, rest, from) != null) @compileError("the kernel's text has more than one \"" ++ from ++ "\"");
        const whole = (text[0..at] ++ to ++ rest).* ++ [_:0]u8{};
        return &whole;
    }
}

pub fn gpuCores() c_int {
    return @intCast(kit.mlx_device.device().gpu_cores);
}

/// Rows for the grid of a launch in which a row takes `each` large threadgroups. The GPU runs a few dozen of those faster when empty ones
/// fill it up to its cores: the kernel returns at once in a row past the call's.
pub fn filled(rows: c_int, each: c_int, cores: c_int) c_int {
    return if (rows * each >= 16) @max(rows, @divTrunc(cores + each - 1, each)) else rows;
}

/// Whether the stream runs on a GPU with matrix units.
pub fn ready(s: ops.Stream) bool {
    return mlx.streamIsGpu(s) and kit.mlx_device.naxAvailable();
}

pub fn is(x: Array, dt: ops.Dtype, shape: []const c_int) bool {
    return x.ctx != null and ops.dtype(x) == dt and std.mem.eql(c_int, ops.shape(x), shape);
}

/// A BF16 matrix without scales or biases, or one packed in affine groups of 64 inputs: `w` u32 `[.., n, k * bits / 32]`, `scales` and `biases` BF16 `[.., n, k / 64]`.
pub const Packed = struct {
    pub const group = 64;
    /// Rows that MLX multiplies by 8-bit codes in F32, with a vector kernel. From one more on it would round every weight to BF16 first.
    pub const few = 5;

    w: Array,
    scales: Array,
    biases: Array,
    /// The same numbers for wide rounds (`small_wide.blocks`), where a load made them.
    wide: ?Array = null,

    /// A plain BF16 projection. A missing scale alone does not identify this layout.
    pub fn plain(p: Packed, n: c_int, k: c_int) bool {
        return p.scales.ctx == null and p.biases.ctx == null and is(p.w, .bfloat16, &.{ n, k });
    }

    pub fn supports(p: Packed, n: c_int, k: c_int) bool {
        return p.has(&.{n}, k, 8) or p.plain(n, k);
    }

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

    /// `x` BF16 `[R, k]` times the matrix, by a row kernel at 2 to 8 rows and in one tile at 9 to 16 where supported. The
    /// other shapes use the kit's kernel or MLX. Past 128 rows most words are others in their last places than among fewer, since MLX
    /// rounds every weight to BF16 there. Two calls of the kit's kernel would keep them; by its time for 128 rows they take twice MLX's.
    pub fn times(p: Packed, g: *Graph, x: Array, bits: c_int) !Array {
        if (bits == 0) {
            if (try dense.product(g, x, p, .ordinary)) |y| return y;
            return g.matmul(x, try g.transpose(p.w, &.{ 1, 0 }));
        }
        if (bits == 8 and warms) try p.warm(x, g.s);
        const rows: usize = @intCast(ops.shape(x)[0]);
        if (bits == 8 and forms.few(rows)) if (try p.many(g, x)) |y| {
            forms.ran(.many, rows);
            return y;
        };
        if (bits == 8 and forms.extended(rows, .product)) if (try p.tiled(g, x)) |y| {
            forms.launched(.product);
            return y;
        };
        return p.fallback(g, x, bits);
    }

    /// Nine to sixteen rows as a single tile. Each 64-input affine step is the kit's.
    /// More slices of K regroup the F32 additions and can change the last BF16 bit.
    fn tiled(p: Packed, g: *Graph, x: Array) !?Array {
        const r, const k = ops.shape(x)[0..2].*;
        if (r <= forms.most_rows or r > forms.tile_rows or ops.shape(p.w).len != 2) return null;
        const n = ops.shape(p.w)[0];
        const tile = tileOf(n, k) orelse return null;
        if (!p.has(&.{n}, k, 8) or !is(x, .bfloat16, &.{ r, k }) or !ready(g.s)) return null;
        const group_size = 32 * tile.slices;
        const at = Grid{ .grid = .{ @divExact(n, tile.cols) * group_size, 1, 1 }, .group = group_size };
        const ints = [_]Int{ .{ "COLS", tile.cols }, .{ "SLICES", tile.slices } };
        return (try launch(g, &tile_kernel, &.{ x, p.w, p.scales, p.biases }, at, &ints, 1, .{.{ &.{ r, n }, .bfloat16 }}))[0];
    }

    /// The product for widths and shapes declined by both kernels.
    pub fn fallback(p: Packed, g: *Graph, x: Array, bits: c_int) !Array {
        const rows: usize = @intCast(ops.shape(x)[0]);
        if (p.wide) |w| if (bits == 8) if (try small_wide.product(g, w, x)) |y| return y;
        if (bits != 8 or inLanes(rows, @intCast(ops.shape(p.w)[0]), @intCast(ops.shape(x)[1]))) {
            if (try kit.blocks.qmm.lane_qmm.qmm(x, p.w, p.scales, p.biases, @intCast(bits), group, g.s)) |y| return g.adopt(y);
        }
        const y = try g.qmm(x, p.w, p.scales, p.biases, group, bits);
        if (bits == 8) forms.launched(.native);
        return y;
    }

    /// At 17 to 27 rows only the measured query, gate, output, table and closing
    /// products go to MLX early. The dense layer and drafter keep the kit's kernel.
    pub fn inLanes(rows: usize, n: usize, k: usize) bool {
        if (rows <= few or rows > lane_rows) return false;
        if (rows >= mlx_wide) return n < mlx_outputs;
        if (rows <= forms.tile_rows or !forms.enabled(.native)) return true;
        return switch (n) {
            3072 => k != 1536 and k != 2304 and k != 4096 and k != 8192,
            4096, 8192 => k != 1024 and k != 3072,
            else => true,
        };
    }

    /// `x` BF16 `[R, k]`, 2 to 8 rows, times the matrix at 8 bits: each row has the words MLX gives it alone. Null where it does not serve the call:
    /// MLX has other kernels for a row whose length is no multiple of 256.
    pub fn many(p: Packed, g: *Graph, x: Array) !?Array {
        const r, const k = ops.shape(x)[0..2].*;
        const n = ops.shape(p.w)[0];
        if (!forms.few(@intCast(r)) or ops.shape(p.w).len != 2 or @rem(k, 256) != 0 or @rem(n, 4) != 0 or !p.has(&.{n}, k, 8) or !is(x, .bfloat16, &.{ r, k }) or !ready(g.s)) return null;
        const out = try launch(g, &many_kernel, &.{ x, p.w, p.scales, p.biases }, .{ .grid = .{ 16 * n, 1, 1 }, .group = 64 }, &.{.{ "ROWS", r }}, 1, .{.{ &.{ r, n }, .bfloat16 }});
        return out[0];
    }

    /// `times` of one row at 8 bits, the same words, by a kernel that rings for the CPU itself where the row crosses to it, in place of a launch of
    /// MLX's behind it. The array must go to the link as it is: a view, a reshape or `rows.after` between them gets MLX's launch. Null for more
    /// rows, and where the kit or this MLX has no such kernel.
    pub fn ringing(p: Packed, g: *Graph, x: Array) !?Array {
        if (!rings or ops.shape(x)[0] != 1) return null;
        if (p.scales.ctx == null) return dense.product(g, x, p, .ring);
        return try g.adopt(try kit.blocks.qmm.rowqmv.ringing(x, p.w, p.scales, p.biases, 8, group, g.s) orelse return null);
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
        // All row counts share one text per (columns, slices).
        if (tileOf(n, k) != null) {
            var g = Graph.init(std.heap.c_allocator, s);
            defer g.deinit();
            if (try p.tiled(&g, try g.zeros(&.{ forms.tile_rows, k }, .bfloat16))) |y| try ops.eval(y);
        }
        for (2..forms.most_rows + 1) |rows| {
            var g = Graph.init(std.heap.c_allocator, s);
            defer g.deinit();
            try ops.eval(try p.many(&g, try g.zeros(&.{ @intCast(rows), k }, .bfloat16)) orelse return);
        }
    }
};

const Tile = struct { cols: c_int, slices: c_int };

/// Only shapes faster on every paired cold turn at every width, M5 Ultra, 31 Dec.
fn tileOf(n: c_int, k: c_int) ?Tile {
    return switch (k) {
        3072 => switch (n) {
            576, 1024, 1536 => .{ .cols = 16, .slices = 16 },
            4096 => .{ .cols = 32, .slices = 8 },
            else => null,
        },
        1536, 2304 => if (n == 3072) .{ .cols = 16, .slices = 8 } else null,
        1024 => if (n == 4096 or n == 8192) .{ .cols = 32, .slices = 8 } else null,
        else => null,
    };
}

var tile_kernel: Kernel = .{
    .name = "hy41tp_nine_q8",
    .inputs = &.{ "x", "w", "scales", "biases" },
    .outputs = &.{"y"},
    .header = kit.blocks.qmm.lane_qmm.HEADER,
    .body = @embedFile("kernels/nine_q8.metal"),
};

pub var many_kernel: Kernel = .{
    .name = "hy41tp_many_row",
    .inputs = &.{ "x", "w", "scales", "biases" },
    .outputs = &.{"y"},
    .body = @embedFile("kernels/many_row.metal"),
};

/// The most rows that the kit's kernel takes.
pub const lane_rows = 128;
/// The fewest outputs of a product that MLX makes quicker inside a step: the heads' and the expert side's last. The latent query and the key/value
/// row beside it take longer there, though each is quicker alone.
pub const mlx_outputs = 3072;
/// From here on MLX takes every product of `mlx_outputs` or more.
pub const mlx_wide = 28;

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

/// A few rows' products in the release: outputs and inputs.
const release_shapes = [_][2]usize{ .{ 8192, 3072 }, .{ 3072, 8192 }, .{ 8192, 1024 }, .{ 4096, 3072 }, .{ 3072, 4096 }, .{ 4096, 1024 }, .{ 1024, 3072 }, .{ 576, 3072 }, .{ 1536, 3072 }, .{ 3072, 2304 } };

test "hy41_tp gpu launch: 2 to 8 rows by one kernel have the words each has alone, and are as near to float64 as the matrix unit's" {
    try tk.needNax();
    var h = tk.Host.init(29);
    defer h.deinit();
    // The rows before the last, and the last, get other faults.
    const faults = [_][2][]const u8{
        .{ "sum[r] = sum[r] + float(q.w);", "if (r + 1 < ROWS) sum[r] = sum[r] + float(q.w);" },
        .{ "k < K; k += 256", "k < K - 256; k += 256" },
        .{ "scales[at / 64]", "scales[(at / 64) ^ 1]" },
        .{ "xs[(r * K + k) / 4]", "xs[((r ^ 1) * K + k) / 4]" },
        .{ "metal::fma(float(b4[r].z), hi.z, acc)", "(float(b4[r].z) * hi.z + acc) * 1.0001f" },
    };
    var seen: [faults.len]usize = @splat(0);
    var off: [2]f64 = @splat(0);
    // The drafter's join is the longest.
    for (release_shapes ++ [_][2]usize{.{ 3072, 18432 }}) |shape| {
        const n, const k = shape;
        errdefer std.debug.print("\nerror: MANY: {d} x {d}\n", .{ n, k });
        const m = try h.matrix(n, k, 8, 0.02);
        const x = try h.normal(8 * k, 1);
        var g = Graph.init(std.testing.allocator, tk.stream());
        defer g.deinit();
        const w = try m.arrays(&g, &.{@intCast(n)});
        const all = try tk.bf16Array(&g, x, &.{ 8, @intCast(k) });
        var alone: [8]Array = undefined;
        for (&alone, 0..) |*o, i| o.* = try w.times(&g, try g.contiguous(try g.sliceAxis(all, 0, @intCast(i), @intCast(i + 1))), 8);
        const mlxs = try g.concat(&alone, 0);
        for (2..9) |rows| {
            errdefer std.debug.print("\nerror: MANY: {d} rows\n", .{rows});
            const r: c_int = @intCast(rows);
            const some = try g.contiguous(try g.sliceAxis(all, 0, 0, r));
            const want = try g.sliceAxis(mlxs, 0, 0, r);
            try std.testing.expect(try equal(&g, want, try w.many(&g, some) orelse return error.Declined));
            if (rows != 2 and rows != 8) continue;
            for (faults, &seen) |f, *s| {
                const held = many_kernel;
                many_kernel = try h.faulty(&held, f[0], f[1]);
                defer many_kernel = held;
                s.* += @intFromBool(!try equal(&g, want, (try w.many(&g, some)).?));
            }
        }
        // Against float64, beside the matrix unit's: every 37th output.
        const long = try h.alloc(f64, 8 * k);
        for (long, x) |*o, v| o.* = v;
        const sample = n / 37;
        const true_sums = try h.alloc(f64, 8 * sample);
        for (0..8) |row| for (0..sample) |i| {
            true_sums[row * sample + i] = m.dot(37 * i, long[row * k ..][0..k]);
        };
        for ([_]Array{ (try w.many(&g, all)).?, try g.adopt((try kit.blocks.qmm.lane_qmm.qmm(all, w.w, w.scales, w.biases, 8, Packed.group, g.s)).?) }, &off) |y, *o| {
            const v = try tk.words(&g, y);
            const got = try h.alloc(u16, 8 * sample);
            for (0..8) |row| for (0..sample) |i| {
                got[row * sample + i] = v[row * n + 37 * i];
            };
            o.* += tk.distance(got, true_sums);
        }
    }
    errdefer std.debug.print("\nerror: MANY: faults seen {any} of 22; misses {any}\n", .{ seen, off });
    for (seen) |s| try std.testing.expect(s == 22);
    try std.testing.expect(off[0] > 0 and off[0] <= 1.05 * off[1]);
}

test "hy41_tp gpu launch: rows that MLX would not give its long kernel alone, and one or nine of them, are left to it" {
    try tk.needNax();
    var h = tk.Host.init(30);
    defer h.deinit();
    for ([_][3]usize{ .{ 1024, 128, 4 }, .{ 1024, 320, 4 }, .{ 1022, 1024, 4 }, .{ 1024, 1024, 1 }, .{ 1024, 1024, 9 } }) |c| {
        const n, const k, const rows = c;
        var g = Graph.init(std.testing.allocator, tk.stream());
        defer g.deinit();
        const w = try (try h.matrix(n, k, 8, 0.02)).arrays(&g, &.{@intCast(n)});
        try std.testing.expectEqual(null, try w.many(&g, try g.zeros(&.{ @intCast(rows), @intCast(k) }, .bfloat16)));
    }
}

fn equal(g: *Graph, x: Array, y: Array) !bool {
    const same = try g.call(mlx.mlx_array_equal, .{ x, y, false });
    try ops.eval(same);
    var yes: bool = undefined;
    try mlx.check(mlx.mlx_array_item_bool(&yes, same));
    return yes;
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

test {
    _ = dense;
    _ = @import("plain.zig");
    _ = @import("plain_test.zig");
}

test "hy41_tp nine: the Q8 shapes use whole groups and fit the threadgroup" {
    var count: usize = 0;
    for (release_shapes ++ [_][2]usize{ .{ 3072, 1536 }, .{ 13824, 3072 }, .{ 3072, 6912 } }) |shape| {
        const n: c_int = @intCast(shape[0]);
        const k: c_int = @intCast(shape[1]);
        if (tileOf(n, k)) |tile| {
            count += 1;
            try std.testing.expectEqual(0, @rem(n, tile.cols));
            try std.testing.expectEqual(0, @rem(k, 64));
            try std.testing.expect(tile.slices > 1 and tile.slices <= @divExact(k, 64) and tile.slices * 32 <= 1024);
            try std.testing.expect((tile.slices - 1) * 16 * tile.cols * 4 <= 32768);
        }
    }
    try std.testing.expectEqual(8, count);
    try std.testing.expect(tileOf(3072, 8192) == null and tileOf(8192, 3072) == null);
}

test "hy41_tp gpu nine: Q8 products for 1, 2 and 4 writers against the ordinary product and float64" {
    try tk.needNax();
    const t = std.testing;
    const saved = forms.probe;
    defer forms.probe = saved;
    for (release_shapes ++ [_][2]usize{.{ 3072, 1536 }}) |shape| {
        const n, const k = shape;
        if (tileOf(@intCast(n), @intCast(k)) == null) continue;
        var host = tk.Host.init(n * k);
        defer host.deinit();
        const m = try host.matrix(n, k, 8, 0.02);
        const input = try host.normal(4 * 17 * k, 1);
        var g = Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const w = try m.arrays(&g, &.{@intCast(n)});
        for ([_]usize{ 1, 2, 4 }) |users| {
            for ([_]usize{ 8, 9, 12, 16, 17 }) |rows| {
                var scope = g.scope();
                defer scope.deinit();
                const data = try host.alloc(f32, rows * k);
                for (0..rows) |i| {
                    const u = i * users / rows;
                    @memcpy(data[i * k ..][0..k], input[(u * 17 + i) * k ..][0..k]);
                }
                const x = try tk.bf16Array(&scope, data, &.{ @intCast(rows), @intCast(k) });
                forms.probe = .{ .old = .product };
                const plain = try tk.words(&scope, try w.times(&scope, x, 8));
                try t.expectEqual(0, forms.probe.product);
                forms.probe = .{};
                const got = try tk.words(&scope, try w.times(&scope, x, 8));
                const active = rows > 8 and rows <= 16;
                try t.expectEqual(@as(usize, @intFromBool(active)), forms.probe.product);
                if (!active) {
                    try t.expectEqualSlices(u16, plain, got);
                    continue;
                }
                const ref = try host.alloc(f64, rows * n);
                for (ref, plain) |*v, u| v.* = kit.testing.kernel_contract.spec.fromBf16(u);
                try t.expect(tk.distance(got, ref) < 0.001);
                // Stride through the outputs of every row including the last tile.
                var xs: [3072]f64 = undefined;
                var truth: [16 * 32]f64 = undefined;
                var base: [16 * 32]u16 = undefined;
                var sample: [16 * 32]u16 = undefined;
                for (0..rows) |i| {
                    for (xs[0..k], data[i * k ..][0..k]) |*v, a| v.* = a;
                    for (0..32) |j| {
                        const col = j * (n - 1) / 31;
                        truth[i * 32 + j] = m.dot(col, xs[0..k]);
                        base[i * 32 + j] = plain[i * n + col];
                        sample[i * 32 + j] = got[i * n + col];
                    }
                }
                const len = rows * 32;
                const err = tk.distance(sample[0..len], truth[0..len]);
                try t.expect(err < 0.0026 and err <= 1.05 * tk.distance(base[0..len], truth[0..len]));
            }
        }
    }
}

test "hy41_tp gpu products: MLX and kept blocks against the kit and float64, including prefetch layout" {
    try tk.needNax();
    const t = std.testing;
    const saved = forms.probe;
    defer forms.probe = saved;
    const Matrix = @import("../weights.zig").Matrix;
    for (release_shapes ++ [_][2]usize{.{ 3072, 1536 }}) |shape| {
        const n, const k = shape;
        const out: c_int = @intCast(n);
        const cols: c_int = @intCast(k);
        const kept = n == 576 or n == 1024 or n == 1536;
        const most: usize = if (kept) 129 else 28;
        var host = tk.Host.init(n * k);
        defer host.deinit();
        const m = try host.matrix(n, k, 8, 0.02);
        const input = try host.normal(most * k, 1);
        var g = Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        var w = try m.arrays(&g, &.{out});
        if (kept) w.wide = (try small_wide.blocks(&g, w)).?;
        const matrix: Matrix = .{ .bits = 8, .w = w.w, .s = w.scales, .b = w.biases, .wide = w.wide };
        const stride = 128;
        const truth = try host.alloc(f64, most * stride);
        const xs = try host.alloc(f64, k);
        for (0..most) |i| {
            for (xs, input[i * k ..][0..k]) |*v, a| v.* = a;
            for (0..stride) |j| truth[i * stride + j] = m.dot(j * (n - 1) / (stride - 1), xs);
        }
        for ([_]usize{ 17, 20, 27, 28, 40, 41, 48, 64, 65, 128, 129 }) |r| {
            if (r > most) continue;
            errdefer std.debug.print("product {d} x {d}, {d} rows\n", .{ n, k, r });
            var scope = g.scope();
            defer scope.deinit();
            const x = try tk.bf16Array(&scope, input[0 .. r * k], &.{ @intCast(r), cols });
            forms.probe = .{};
            const blocks = kept and r >= 41 and r <= 128;
            try t.expectEqual((if (blocks) w.wide.? else w.w).ctx, matrix.read(r).ctx);
            const before = small_wide.ran;
            const got = try tk.words(&scope, try w.times(&scope, x, 8));
            try t.expectEqual(@as(usize, @intFromBool(blocks)), small_wide.ran - before);
            try t.expectEqual(@as(usize, @intFromBool(!kept or r > 128)), forms.probe.native);
            // Only compare two launches when the kit's lane product differs from the chosen form.
            const reference = if (blocks or (!kept and r < 28))
                try tk.words(&scope, try scope.adopt((try kit.blocks.qmm.lane_qmm.qmm(x, w.w, w.scales, w.biases, 8, 64, scope.s)) orelse return error.Declined))
            else
                null;
            const base = try host.alloc(u16, r * stride);
            const sample = try host.alloc(u16, r * stride);
            for (0..r) |i| for (0..stride) |j| {
                const col = j * (n - 1) / (stride - 1);
                if (reference) |v| base[i * stride + j] = v[i * n + col];
                sample[i * stride + j] = got[i * n + col];
            };
            const err = tk.distance(sample, truth[0..sample.len]);
            try t.expect(err < 0.006);
            if (reference != null) try t.expect(err < 3 * tk.distance(base, truth[0..base.len]));
        }
    }
}

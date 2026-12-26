//! Dynamic E4M3FN projections on a whole 128 x 128 scale grid.
//! copied_from: mlx-serve src/sdk/quant/fp8_dynamic.zig at b41c29277 (trimmed).
const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const device = @import("mlx_serve").mlx_device;
const runs = @import("mlx_serve").quant.gguf.kernels;
const plan = @import("plan.zig");
const Array = mlx.mlx_array;
const Graph = @import("mlx_serve").mlx_ops.Graph;
const block = @import("block.zig");
const grid128 = block.grid128;
pub const quant_source = @embedFile("kernels/fp8_dynamic_quant.metal");
pub const gemm_source = @embedFile("kernels/fp8_dynamic_gemm.metal");
pub const gemm_inputs: []const [*:0]const u8 = &.{ "x", "w", "sc", "up", "us", "order", "offs", "tiles" };
pub const nax_header = @import("mlx_serve").mlx_kernels.source("kernels/hc/hc_prefill_nax_header.metal") ++ "\n#define FP8_NAX 1\n" ++ header;
pub const max_rows: c_int = plan.prompt_rows;
var gemm_kernel: ?mlx.mlx_fast_metal_kernel = null;
var nax_kernel: ?mlx.mlx_fast_metal_kernel = null;
pub const direct_source = @embedFile("kernels/fp8_dynamic_direct.metal");
pub const split_source = @embedFile("kernels/fp8_dynamic_split.metal");
pub const direct_header = header ++ @embedFile("kernels/fp8_dynamic_direct_header.metal");
pub const sort_source = @embedFile("kernels/fp8_dynamic_sort.metal");
pub const sort_inputs: []const [*:0]const u8 = &.{ "x", "order" };
var direct_kernel: ?mlx.mlx_fast_metal_kernel = null;
var split_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sort_kernel: ?mlx.mlx_fast_metal_kernel = null;
pub const gemv_source = @embedFile("kernels/fp8_dynamic_gemv.metal");
pub const header = block.header ++ "\n#define kernel kernel, max_total_threads_per_threadgroup(128)\n";
pub const gemv_inputs: []const [*:0]const u8 = &.{ "x", "w", "sc", "up", "us", "ids", "order" };
var quant_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gemv_kernel: ?mlx.mlx_fast_metal_kernel = null;

pub const Weight = struct {
    codes: Array,
    grid: Array,

    pub fn deinit(w: Weight) void {
        _ = mlx.mlx_array_free(w.codes);
        _ = mlx.mlx_array_free(w.grid);
    }

    fn shape(w: Weight) !plan.Grid {
        return grid128(w.codes, w.grid) orelse error.InvalidFp8Grid;
    }
};

/// The bank `[E, n, k]` of codes as `plan.ExpertTiles`, which the direct path reads with one stride.
pub fn tiled(bank: Array, s: mlx.mlx_stream) !Array {
    var g = Graph.init(std.heap.c_allocator, s);
    defer g.deinit();
    const sh = mlx.getShape(bank);
    const to = try plan.ExpertTiles.shape(sh[0], sh[1], sh[2]);
    const cut = try g.reshape(bank, &.{ to[0], to[1], 32, to[2], 128 });
    return g.escape(try g.contiguous(try g.transpose(cut, &.{ 0, 1, 3, 2, 4 })));
}

pub fn claims(w: Array, sc: Array) bool {
    return grid128(w, sc) != null;
}

/// The prompt path. `baseline` decodes E4M3 to halves on any GPU. `direct` hands the codes themselves to the matrix
/// units, which read them from macOS 27 on: gate and up as one launch, every other projection alone.
pub const Path = enum {
    baseline,
    direct,

    /// Rows in one run of an expert.
    pub fn tile(p: Path) c_int {
        return if (p == .direct) 32 else 16;
    }

    /// Each nonempty expert can add at most one short tile. The two projections
    /// share the same run boundaries and never copy the bank or read counts back.
    pub fn launch(p: Path, jobs: c_int, experts: c_int, n: c_int, limit: c_int) plan.Launch {
        const tiles = @divTrunc(jobs + p.tile() - 1, p.tile()) + @min(jobs, experts);
        if (p == .direct and limit != 0) return .{ .grid = .{ 64, @divExact(n, 32), tiles }, .tg = .{ 64, 1, 1 } };
        const cols: c_int = if (limit == 0) 32 else 16;
        return .{ .grid = .{ 32, @divExact(n, cols), tiles }, .tg = .{ 32, 4, 1 } };
    }
};

pub fn directAvailable() bool {
    const d = device.device();
    return d.nax and d.osAtLeast(27, 0);
}

/// The path every prompt of this process takes, and with it the layout of its expert banks.
pub fn promptPath() Path {
    return if (directAvailable()) .direct else .baseline;
}

/// Flatten [rows,top] once. The direct gate/up leaves its slots in expert order for the down projection's quantizer;
/// every down projection writes in original slot order for the router weights.
pub const Routes = struct {
    ids: Array,
    order: ?Array,
    rows: c_int,
    top: c_int,
    starts: ?[2]Array = null,
    experts: c_int = 0,
    path: Path = .baseline,

    pub fn init(ids: Array, s: mlx.mlx_stream) !Routes {
        return initForBank(ids, 0, s);
    }

    pub fn initForBank(ids: Array, experts: c_int, s: mlx.mlx_stream) !Routes {
        return initFor(ids, experts, promptPath(), s);
    }

    pub fn initFor(ids: Array, experts: c_int, path: Path, s: mlx.mlx_stream) !Routes {
        const sh = mlx.getShape(ids);
        if (mlx.mlx_array_dtype(ids) != .uint32 or sh.len != 2 or sh[0] < 1 or sh[0] > max_rows or sh[1] < 1 or sh[1] > 8) return error.InvalidFp8Routes;
        var flat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, ids, &.{sh[0] * sh[1]}, 1, s));
        // A single token has no cross-token expert reuse to sort for.
        if (sh[0] == 1) return .{ .ids = flat, .order = null, .rows = 1, .top = sh[1] };
        var order = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(order);
        try mlx.check(mlx.mlx_argsort_axis(&order, flat, 0, s));
        var r = Routes{ .ids = flat, .order = order, .rows = sh[0], .top = sh[1] };
        if (sh[0] > 16) {
            if (!mlx.streamIsGpu(s) or experts < 1) return error.InvalidFp8Routes;
            var sorted = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sorted);
            try mlx.check(mlx.mlx_take_axis(&sorted, flat, order, 0, s));
            var starts: [2]Array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
            errdefer for (starts) |v| {
                _ = mlx.mlx_array_free(v);
            };
            try runs.runStarts(sorted, experts, path.tile(), &starts, s);
            r.starts = starts;
            r.path = path;
            r.experts = experts;
        }
        return r;
    }
    pub fn deinit(r: Routes) void {
        _ = mlx.mlx_array_free(r.ids);
        if (r.order) |order| _ = mlx.mlx_array_free(order);
        if (r.starts) |starts| for (starts) |v| {
            _ = mlx.mlx_array_free(v);
        };
    }
};

fn config(l: plan.Launch, shape: []const c_int, dt: mlx.mlx_dtype) !mlx.mlx_fast_metal_kernel_config {
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, shape.ptr, shape.len, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, l.grid[0], l.grid[1], l.grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, l.tg[0], l.tg[1], l.tg[2]));
    return c;
}

pub const max_split_blocks = 64;

fn splitBlocks(rows: c_int, top: c_int, blocks: c_int) c_int {
    const min_blocks: c_int = if (top == 0) 16 else 12;
    return if (blocks >= min_blocks and blocks <= max_split_blocks and (top == 0 or rows == 1)) blocks else 0;
}

/// A zero quantizer tile keeps packed codes. Split dense projections reuse the decoded row across output tiles.
pub fn activation(rows: c_int, routed: bool, blocks: c_int) struct { tile: c_int, words: c_int } {
    if (routed or rows > 16 or (rows == 1 and splitBlocks(rows, 0, blocks) == 0)) return .{ .tile = 0, .words = 33 };
    return .{ .tile = rows, .words = 65 };
}

/// Baseline prompts, routed slots and unsplit single rows use 32 packed words and a scale per block.
/// Other dense GEMV tiles store exact halves in K-major order, with all F32 scales at the end.
/// A rank-two result marks the direct path: contiguous E4M3 rows followed by their F32 scales. `x` holds a row or a slot
/// of `routes`, whose path follows the call's rows: a few of them can have more than 16 slots.
pub fn quantize(x: Array, routes: ?Routes, s: mlx.mlx_stream) !Array {
    return quantizeFor(x, routes != null, if (routes) |r| r.path else promptPath(), s);
}

/// MLX dispatches threads, so the last group can hold fewer than four SIMD groups.
pub fn quantLaunch(rows: c_int, blocks: c_int, planes: bool) plan.Launch {
    return .{ .grid = .{ 32, rows * blocks, 1 }, .tg = .{ 32, if (planes) 4 else 1, 1 } };
}

pub fn quantizeFor(x: Array, routed: bool, path: Path, s: mlx.mlx_stream) !Array {
    if (!mlx.streamIsGpu(s)) return error.Fp8DynamicNeedsMetal;
    const sh = mlx.getShape(x);
    if (mlx.mlx_array_dtype(x) != .bfloat16 or sh.len != 2 or sh[0] < 1 or sh[0] > (if (routed) 8 * max_rows else max_rows) or sh[1] <= 0 or @rem(sh[1], 128) != 0) return error.InvalidFp8Input;
    const blocks = @divExact(sh[1], 128);
    const layout = activation(sh[0], routed, blocks);
    const planes = path == .direct and sh[0] > 16;
    const shape: []const c_int = if (planes) &.{ sh[0], blocks * 33 } else &.{ sh[0], blocks, layout.words };
    const c = try config(quantLaunch(sh[0], blocks, planes), shape, .uint32);
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE", layout.tile));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "PLANES", @intFromBool(planes)));
    const k = try block.kernel(&quant_kernel, "glm53tp_fp8_dynamic_quant", &.{"x"}, "y", quant_source, header);
    return block.applyKernel(k, c, &.{x}, s);
}

pub const Projection = struct {
    launch: plan.Launch,
    tile: c_int,
    cols: c_int,
    /// Number of 128-wide blocks kept in threadgroup memory, or zero for a serial fold.
    split: c_int,
};

pub fn projection(rows: c_int, top: c_int, limit: c_int, n: c_int, blocks: c_int) Projection {
    const split = splitBlocks(rows, top, blocks);
    // At eight rows four outputs fit the same scratch as two at sixteen. Keep at least 2048 SIMD groups.
    const wide = top == 0 and rows == 8 and n >= 4096 and (split != 0 or n >= 8192);
    const base_cols: c_int = if (limit == 0 and (top != 0 or rows >= 4)) 2 else 1;
    const cols = if (wide) 2 * base_cols else base_cols;
    const ks: c_int = if (split != 0) 4 else 1;
    var l = plan.launch(.{ .r = cols, .ks = ks, .rg = @divExact(4, ks) }, n);
    l.grid[2] = @max(1, rows * top);
    return .{ .launch = l, .tile = if (top == 0) rows else 1, .cols = cols, .split = split };
}

pub fn sortLaunch(jobs: c_int, blocks: c_int) plan.Launch {
    return .{ .grid = .{ blocks * 8, jobs, 1 }, .tg = .{ @min(blocks * 8, 128), 1, 1 } };
}

/// The rows of `x` in expert order, once per slot.
pub fn sortCodes(x: Array, order: Array, top: c_int, s: mlx.mlx_stream) !Array {
    const sh = mlx.getShape(x);
    const jobs = sh[0] * top;
    const c = try config(sortLaunch(jobs, @divExact(sh[1], 33)), &.{ jobs, sh[1] }, .uint32);
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROUTES", top));
    const k = try block.kernel(&sort_kernel, "glm53tp_fp8_dynamic_sort", sort_inputs, "y", sort_source, header);
    return block.applyKernel(k, c, &.{ x, order }, s);
}

fn gemm(x: Array, w: Weight, up: ?Weight, routes: ?Routes, limit: c_int, dt: mlx.mlx_dtype, s: mlx.mlx_stream, g: plan.Grid, jobs: c_int) !Array {
    const top = if (routes) |r| r.top else 0;
    const path: Path = if (mlx.getShape(x).len == 2) .direct else .baseline;
    if (routes) |r| if (r.starts == null or r.experts != g.experts.? or r.path != path) return error.InvalidFp8Routes;
    if (g.tiled and path == .baseline) return error.InvalidFp8Layout;
    if (path == .direct and !directAvailable()) return error.Fp8DirectUnavailable;
    const c = try config(path.launch(jobs, g.experts orelse 0, g.n, limit), &.{ jobs, g.n }, dt);
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROUTES", top));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "LIMIT", limit));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
    if (path == .direct) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILED", @intFromBool(g.tiled)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "PLANT", 0));
    }
    const k = if (path == .direct and limit != 0)
        try block.kernel(&split_kernel, "glm53tp_fp8_dynamic_split", gemm_inputs, "y", split_source, direct_header)
    else if (path == .direct)
        try block.kernel(&direct_kernel, "glm53tp_fp8_dynamic_direct", gemm_inputs, "y", direct_source, direct_header)
    else if (device.naxAvailable())
        try block.kernel(&nax_kernel, "glm53tp_fp8_dynamic_gemm_nax", gemm_inputs, "y", gemm_source, nax_header)
    else
        try block.kernel(&gemm_kernel, "glm53tp_fp8_dynamic_gemm", gemm_inputs, "y", gemm_source, header);
    const u = up orelse w;
    const starts = if (routes) |r| r.starts.? else [2]Array{ x, x };
    return block.applyKernel(k, c, &.{ x, w.codes, w.grid, u.codes, u.grid, if (routes) |r| r.order.? else x, starts[0], starts[1] }, s);
}

/// A positive limit fuses two first projections into BF16 clamped SwiGLU. Routed down returns unweighted F32 slots.
pub fn project(x: Array, w: Weight, up: ?Weight, routes: ?Routes, limit: c_int, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !Array {
    if (!mlx.streamIsGpu(s)) return error.Fp8DynamicNeedsMetal;
    const g = try w.shape();
    const xs = mlx.getShape(x);
    const blocks = @divExact(g.k, 128);
    if (mlx.mlx_array_dtype(x) != .uint32) return error.InvalidFp8Input;
    if (xs.len == 2) {
        if (xs[1] != blocks * 33 or (if (routes) |r| r.rows else xs[0]) <= 16) return error.InvalidFp8Input;
    } else if (xs.len != 3 or xs[1] != blocks or xs[2] != activation(xs[0], routes != null, blocks).words) return error.InvalidFp8Input;
    if ((g.experts != null) != (routes != null) or (dt != .float32 and dt != .bfloat16)) return error.InvalidFp8Projection;
    const rows = if (routes) |r| r.rows else xs[0];
    const top = if (routes) |r| r.top else 0;
    if (routes) |r| if (rows > 1 and r.order == null) return error.InvalidFp8Routes;
    const jobs = rows * @max(1, top);
    if (rows < 1 or rows > max_rows or xs[0] != (if (up != null) rows else jobs)) return error.InvalidFp8Rows;
    if (up) |u| {
        if (limit <= 0 or dt != .bfloat16 or !std.meta.eql(g, try u.shape())) return error.InvalidFp8Pair;
    } else if (limit != 0 or (routes != null and dt != .float32)) return error.InvalidFp8Projection;
    if (rows > 16) {
        if (xs.len == 3 or up == null or routes == null) return gemm(x, w, up, routes, limit, dt, s, g, jobs);
        const sorted = try sortCodes(x, routes.?.order.?, top, s);
        defer _ = mlx.mlx_array_free(sorted);
        return gemm(sorted, w, up, routes, limit, dt, s, g, jobs);
    }
    const p = projection(rows, top, limit, g.n, blocks);
    const c = try config(p.launch, &.{ jobs, g.n }, dt);
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    inline for (.{ .{ "TILE", p.tile }, .{ "ROUTES", top }, .{ "LIMIT", limit }, .{ "COLS", p.cols }, .{ "SPLIT", p.split }, .{ "TILED", @intFromBool(g.tiled) } }) |arg|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, arg[0], arg[1]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
    const k = try block.kernel(&gemv_kernel, "glm53tp_fp8_dynamic_gemv", gemv_inputs, "y", gemv_source, header);
    const u = up orelse w;
    return block.applyKernel(k, c, &.{ x, w.codes, w.grid, u.codes, u.grid, if (routes) |r| r.ids else x, if (routes) |r| r.order orelse r.ids else x }, s);
}

pub fn linear(x: Array, w: Array, sc: Array, s: mlx.mlx_stream) anyerror!Array {
    const xs = mlx.getShape(x);
    if (xs.len == 0 or xs.len > 8) return error.InvalidFp8Input;
    const weight = Weight{ .codes = w, .grid = sc };
    const g = try weight.shape();
    if (g.experts != null or xs[xs.len - 1] != g.k) return error.InvalidFp8Projection;
    const rows = mlx.mlx_array_size(x) / @as(usize, @intCast(g.k));
    if (rows < 1 or rows > max_rows) return error.InvalidFp8Rows;
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, x, &.{ @intCast(rows), g.k }, 2, s));
    const q = try quantize(flat, null, s);
    defer _ = mlx.mlx_array_free(q);
    const y = try project(q, weight, null, null, 0, .bfloat16, s);
    if (xs.len == 2) return y;
    defer _ = mlx.mlx_array_free(y);
    var shape: [8]c_int = undefined;
    @memcpy(shape[0..xs.len], xs);
    shape[xs.len - 1] = g.n;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, y, &shape, xs.len, s));
    return out;
}

const t = std.testing;

test {
    _ = @import("fp8_dynamic_ref.zig");
}

test "fp8 dynamic: decode widths 1..16, repeated and disjoint expert slots, dense and rank partials" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const ref = @import("fp8_dynamic_ref.zig");
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const n = 256;
    const e = 4;
    var prng = std.Random.DefaultPrng.init(797);
    const rng = prng.random();
    var x: [16 * n]u16 = undefined;
    for (&x) |*v| v.* = plan.f32ToBf16(rng.floatNorm(f32));
    for ([_]f32{ 448, -0.0, 1.0625, 1.1875, 0x1p-10, -0x3p-10 }, 0..) |v, i| x[i] = plan.f32ToBf16(v);
    @memset(x[128..256], 0);
    var w: [e * n * n]u8 = undefined;
    for (&w) |*v| v.* = rng.uintLessThan(u8, 127) | (rng.int(u8) & 128);
    // Isolate every finite weight code, including the ones that widen from subnormal halves.
    @memset(x[n .. 2 * n], 0);
    x[n] = plan.f32ToBf16(448);
    for (0..256) |i| w[i * n] = if (i & 127 == 127) 0 else @intCast(i);
    var scales: [e * 4]f32 = undefined;
    for (&scales) |*v| v.* = 0.001 + 0.01 * rng.float(f32);
    const bank = Weight{ .codes = mlx.mlx_array_new_data(&w, &.{ e, n, n }, 3, .uint8), .grid = mlx.mlx_array_new_data(&scales, &.{ e, 2, 2 }, 3, .float32) };
    defer bank.deinit();
    const dense = Weight{ .codes = mlx.mlx_array_new_data(&w, &.{ n, n }, 2, .uint8), .grid = mlx.mlx_array_new_data(&scales, &.{ 2, 2 }, 2, .float32) };
    defer dense.deinit();
    try t.expect(claims(bank.codes, bank.grid) and claims(dense.codes, dense.grid));
    try t.expect(!claims(bank.codes, dense.grid) and !claims(bank.codes, bank.codes));
    const uw = try t.allocator.alloc(u8, w.len);
    defer t.allocator.free(uw);
    for (uw) |*v| v.* = rng.uintLessThan(u8, 127) | (rng.int(u8) & 128);
    var us: [e * 4]f32 = undefined;
    for (&us) |*v| v.* = 0.001 + 0.004 * rng.float(f32);
    const up = Weight{ .codes = mlx.mlx_array_new_data(uw.ptr, &.{ e, n, n }, 3, .uint8), .grid = mlx.mlx_array_new_data(&us, &.{ e, 2, 2 }, 3, .float32) };
    defer up.deinit();
    var ids: [32]u32 = undefined;
    for (&ids, 0..) |*v, i| v.* = ([_]u32{ 3, 1, 0, 2, 1, 3, 2, 3 })[i % 8];
    var q: [16 * n]u8 = undefined;
    var sx: [32]f32 = undefined;
    try ref.quantize(&x, &q, &sx);
    var previous: [32 * n]f32 = undefined;
    var first: [16 * n]f32 = undefined;
    for (1..17) |m| {
        const input = mlx.mlx_array_new_data(&x, &.{ @intCast(m), n }, 2, .bfloat16);
        defer _ = mlx.mlx_array_free(input);
        errdefer std.debug.print("at {d} rows\n", .{m});
        const route = mlx.mlx_array_new_data(&ids, &.{ @intCast(m), 2 }, 2, .uint32);
        defer _ = mlx.mlx_array_free(route);
        const routes = try Routes.init(route, s);
        defer routes.deinit();
        try t.expectEqual(m == 1, routes.order == null);
        const quant = try quantize(input, routes, s);
        defer _ = mlx.mlx_array_free(quant);
        if (m == 2) {
            var missing = routes;
            missing.order = null;
            try t.expectError(error.InvalidFp8Routes, project(quant, bank, up, missing, 10, .bfloat16, s));
        }
        try mlx.check(mlx.mlx_array_eval(quant));
        const words = mlx.mlx_array_data_uint32(quant).?;
        for (0..m * 2) |b| {
            try t.expectEqualSlices(u8, q[b * 128 ..][0..128], std.mem.sliceAsBytes(words[b * 33 ..][0..32]));
            try t.expectEqual(@as(u32, @bitCast(sx[b])), words[b * 33 + 32]);
        }
        const tile = try quantize(input, null, s);
        defer _ = mlx.mlx_array_free(tile);
        if (m == 2) {
            try t.expectError(error.InvalidFp8Input, project(quant, dense, null, null, 0, .float32, s));
            try t.expectError(error.InvalidFp8Input, project(tile, bank, up, routes, 10, .bfloat16, s));
        }
        const partial = try project(tile, dense, null, null, 0, .float32, s);
        defer _ = mlx.mlx_array_free(partial);
        const whole = try linear(input, dense.codes, dense.grid, s);
        defer _ = mlx.mlx_array_free(whole);
        const mid = try project(quant, bank, up, routes, 10, .bfloat16, s);
        defer _ = mlx.mlx_array_free(mid);
        const down_x = try quantize(mid, routes, s);
        defer _ = mlx.mlx_array_free(down_x);
        const down = try project(down_x, bank, null, routes, 0, .float32, s);
        defer _ = mlx.mlx_array_free(down);
        for ([_]Array{ partial, whole, mid, down }) |y| try mlx.check(mlx.mlx_array_eval(y));
        const got = mlx.mlx_array_data_float32(partial).?;
        const rounded = mlx.mlx_array_data_bfloat16(whole).?;
        const h = mlx.mlx_array_data_bfloat16(mid).?;
        const d = mlx.mlx_array_data_float32(down).?;
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(previous[0 .. (m - 1) * 2 * n]), std.mem.sliceAsBytes(d[0 .. (m - 1) * 2 * n]));
        @memcpy(previous[0 .. m * 2 * n], d[0 .. m * 2 * n]);
        const r = m - 1;
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(first[0 .. r * n]), std.mem.sliceAsBytes(got[0 .. r * n]));
        @memcpy(first[r * n ..][0..n], got[r * n ..][0..n]);
        const qr = q[r * n ..][0..n];
        const sr = sx[2 * r ..][0..2];
        for (0..n) |j| {
            const v = ref.dot(qr, w[j * n ..][0..n], sr, scales[j / 128 * 2 ..][0..2]);
            try t.expectEqual(v, got[r * n + j]);
            try t.expectEqual(plan.f32ToBf16(v), rounded[r * n + j]);
        }
        for (2 * r..2 * m) |slot| {
            var hq: [n]u8 = undefined;
            var hs: [2]f32 = undefined;
            try ref.quantize(h[slot * n ..][0..n], &hq, &hs);
            for (0..n) |j| {
                const row = ids[slot] * n + j;
                const wr = w[row * n ..][0..n];
                const at = row / 128 * 2;
                const sw = scales[at..][0..2];
                const gate = ref.dot(qr, wr, sr, sw);
                const u = ref.dot(qr, uw[row * n ..][0..n], sr, us[at..][0..2]);
                const want = ref.swiglu(gate, u, 10);
                const actual = plan.bf16ToF32(h[slot * n + j]);
                try t.expectApproxEqAbs(want, actual, 0.016 * @abs(want) + 0x1p-120);
                try t.expectEqual(ref.dot(&hq, wr, &hs, sw), d[slot * n + j]);
            }
        }
    }
}

test "fp8 dynamic: 64-block partials and distinct dense gate/up at every width 1..16" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const ref = @import("fp8_dynamic_ref.zig");
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const n = 128;
    const k = 8192;
    const blocks = k / 128;
    var prng = std.Random.DefaultPrng.init(297);
    const rng = prng.random();
    const codes = try t.allocator.alloc(u8, 2 * n * k);
    defer t.allocator.free(codes);
    for (codes) |*v| v.* = rng.uintLessThan(u8, 127) | (rng.int(u8) & 128);
    var sw: [2][blocks]f32 = undefined;
    var weights: [2]Weight = undefined;
    for (&weights, &sw, 0..) |*w, *sc, i| {
        for (sc) |*v| v.* = 0.0001 + 0.0008 * rng.float(f32);
        w.* = .{
            .codes = mlx.mlx_array_new_data(codes[i * n * k ..].ptr, &.{ n, k }, 2, .uint8),
            .grid = mlx.mlx_array_new_data(sc, &.{ 1, blocks }, 2, .float32),
        };
    }
    defer for (weights) |w| w.deinit();
    var x: [16 * k]u16 = undefined;
    for (&x) |*v| v.* = plan.f32ToBf16(rng.floatNorm(f32));
    var want: [16 * n]f32 = undefined;
    var hidden: [16 * n]f32 = undefined;
    for (1..17) |m| {
        var q: [k]u8 = undefined;
        var sx: [blocks]f32 = undefined;
        try ref.quantize(x[(m - 1) * k ..][0..k], &q, &sx);
        for (0..n) |j| {
            const i = (m - 1) * n + j;
            want[i] = ref.dot(&q, codes[j * k ..][0..k], &sx, &sw[0]);
            hidden[i] = ref.swiglu(want[i], ref.dot(&q, codes[(n + j) * k ..][0..k], &sx, &sw[1]), 10);
        }
        const input = mlx.mlx_array_new_data(&x, &.{ @intCast(m), k }, 2, .bfloat16);
        defer _ = mlx.mlx_array_free(input);
        const packed_x = try quantize(input, null, s);
        defer _ = mlx.mlx_array_free(packed_x);
        const partial = try project(packed_x, weights[0], null, null, 0, .float32, s);
        defer _ = mlx.mlx_array_free(partial);
        const mid = try project(packed_x, weights[0], weights[1], null, 10, .bfloat16, s);
        defer _ = mlx.mlx_array_free(mid);
        try mlx.check(mlx.mlx_array_eval(partial));
        try mlx.check(mlx.mlx_array_eval(mid));
        const got_partial = mlx.mlx_array_data_float32(partial).?[0 .. m * n];
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want[0 .. m * n]), std.mem.sliceAsBytes(got_partial));
        if (m == 16) {
            var swapped = sw[0];
            std.mem.swap(f32, &swapped[31], &swapped[32]);
            var wrong = weights[0];
            wrong.grid = mlx.mlx_array_new_data(&swapped, &.{ 1, blocks }, 2, .float32);
            defer _ = mlx.mlx_array_free(wrong.grid);
            const bad = try project(packed_x, wrong, null, null, 0, .float32, s);
            defer _ = mlx.mlx_array_free(bad);
            try mlx.check(mlx.mlx_array_eval(bad));
            const got = mlx.mlx_array_data_float32(bad).?[0 .. m * n];
            try t.expect(!std.mem.eql(u8, std.mem.sliceAsBytes(want[0 .. m * n]), std.mem.sliceAsBytes(got)));
        }
        for (hidden[0 .. m * n], mlx.mlx_array_data_bfloat16(mid).?[0 .. m * n]) |h, got|
            try t.expect(@abs(plan.bf16ToF32(got) - h) <= 0.016 * @abs(h) + 0x1p-120);
    }
}

test "fp8 dynamic: 17 rows and a whole prompt chunk are served and one row more is refused by name" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const n = 128;
    var eye: [n * n]u8 = @splat(0);
    for (0..n) |i| eye[i * n + i] = @import("fp8_dynamic_ref.zig").encode(1);
    const scale = [_]f32{1};
    const w = Weight{
        .codes = mlx.mlx_array_new_data(&eye, &.{ n, n }, 2, .uint8),
        .grid = mlx.mlx_array_new_data(&scale, &.{ 1, 1 }, 2, .float32),
    };
    defer w.deinit();
    // A peak of 448 fixes the scale at one, so the identity must preserve every BF16 exactly.
    const x = try t.allocator.alloc(u16, (max_rows + 1) * n);
    defer t.allocator.free(x);
    var rng = std.Random.DefaultPrng.init(57);
    for (x, 0..) |*v, i| v.* = plan.f32ToBf16(if (i % n == 0) 448 else @floatFromInt(rng.random().int(i4)));
    for ([_]c_int{ 17, max_rows, max_rows + 1 }) |rows| {
        const input = mlx.mlx_array_new_data(x.ptr, &.{ rows, n }, 2, .bfloat16);
        defer _ = mlx.mlx_array_free(input);
        if (rows > max_rows) {
            try t.expectError(error.InvalidFp8Rows, linear(input, w.codes, w.grid, s));
            try t.expectError(error.InvalidFp8Input, quantize(input, null, s));
            const slots = try quantizeFor(input, true, promptPath(), s);
            defer _ = mlx.mlx_array_free(slots);
            try t.expectError(error.InvalidFp8Rows, project(slots, w, null, null, 0, .bfloat16, s));
            continue;
        }
        const q = try quantize(input, null, s);
        defer _ = mlx.mlx_array_free(q);
        const direct = try project(q, w, null, null, 0, .bfloat16, s);
        defer _ = mlx.mlx_array_free(direct);
        const whole = try linear(input, w.codes, w.grid, s);
        defer _ = mlx.mlx_array_free(whole);
        for ([_]Array{ direct, whole }) |y| {
            try t.expectEqualSlices(c_int, &.{ rows, n }, mlx.getShape(y));
            try mlx.check(mlx.mlx_array_eval(y));
            const len = mlx.mlx_array_size(y);
            try t.expectEqualSlices(u16, x[0..len], mlx.mlx_array_data_bfloat16(y).?[0..len]);
        }
        if (rows == 17) {
            const ids: [17]u32 = @splat(0);
            const route = mlx.mlx_array_new_data(&ids, &.{ rows, 1 }, 2, .uint32);
            defer _ = mlx.mlx_array_free(route);
            try t.expectError(error.InvalidFp8Routes, Routes.init(route, s));
            const routes = try Routes.initForBank(route, 1, s);
            defer routes.deinit();
            var missing = routes;
            missing.starts = null;
            const bank = Weight{
                .codes = mlx.mlx_array_new_data(&eye, &.{ 1, n, n }, 3, .uint8),
                .grid = mlx.mlx_array_new_data(&scale, &.{ 1, 1, 1 }, 3, .float32),
            };
            defer bank.deinit();
            try t.expectError(error.InvalidFp8Routes, project(q, bank, null, missing, 0, .float32, s));
        }
    }
}

test "fp8 dynamic: a tiled bank holds each 32 x 128 block of codes together" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const e, const n, const k = .{ 2, 128, 256 };
    var src: [e * n * k]u8 = undefined;
    for (&src, 0..) |*v, i| v.* = @truncate(i *% 2654435761 >> 13);
    const bank = mlx.mlx_array_new_data(&src, &.{ e, n, k }, 3, .uint8);
    defer _ = mlx.mlx_array_free(bank);
    const out = try tiled(bank, s);
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    for (mlx.mlx_array_data_uint8(out).?[0..src.len], 0..) |v, i| {
        const group, const tile, const row, const col = .{ i / 8192, i / 4096 % 2, i / 128 % 32, i % 128 };
        try t.expectEqual(src[(group * 32 + row) * k + tile * 128 + col], v);
    }
}

test "fp8 dynamic: run starts cover an empty expert and a ragged last tile" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var ids: [17][2]u32 = undefined;
    for (&ids, 0..) |*pair, i| pair.* = .{ if (i % 2 == 0) 0 else 3, 2 };
    const input = mlx.mlx_array_new_data(&ids, &.{ 17, 2 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(input);
    const routes = try Routes.initFor(input, 4, .baseline, s);
    defer routes.deinit();
    const starts = routes.starts orelse return error.MissingRunTable;
    for (starts) |v| try mlx.check(mlx.mlx_array_eval(v));
    // The four experts have 9, 0, 17 and 8 slots, so the third needs two tiles of 16.
    try t.expectEqualSlices(i32, &.{ 0, 9, 9, 26, 34 }, mlx.mlx_array_data_int32(starts[0]).?[0..5]);
    try t.expectEqualSlices(i32, &.{ 0, 1, 1, 3, 4 }, mlx.mlx_array_data_int32(starts[1]).?[0..5]);
}

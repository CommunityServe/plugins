//! The output head as int8 times int8 on the matrix units, over weights laid out in the tiles they read, for the drafter: a draft takes the int8 scores
//! as they are, the trunk checks it anyway. With `head16.rounded` a wide greedy round of the trunk picks by them, too: they choose the few columns that the
//! pack's BF16 weights score again (dec_int8_pick.metal), by a room that no bound proves.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const mlx_device = @import("mlx_serve").mlx_device;
const kernelSource = @import("../../kernel_text.zig").source;
const dsv41 = @import("../deepseek_v41.zig");
const testing = std.testing;

const A = mlx.mlx_array;
const Handle = mlx.mlx_fast_metal_kernel;

/// The rows it takes: below them MLX's product serves, above them no group goes.
pub const least = 33;
pub const most = @import("moe_nax.zig").max_rows;

/// The columns of a row the BF16 weights score, `MOST` in dec_int8_pick.metal.
pub const scored_again = 64;

/// The weights of a tile: 32 columns by 128 inputs.
const tile_columns = 32;
const tile_inputs = 128;

/// One rank's columns of the head.
pub const Weights = struct {
    /// int8 `[n, k]` in tiles, and a column's scale f32 `[n]`.
    codes: A,
    scales: A,
    /// f32 `[2]`: the longest column's squared length and the largest squared scale. They bound the int8 scores' error.
    limit: A,
    /// The pack's BF16 `[n, k]`.
    dense: A,
    /// The fewest rows it takes: 1 where the 8-bit codes are gone.
    from: usize = least,
};

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn dim(x: A, axis: usize) usize {
    return @intCast(mlx.getShape(x)[axis]);
}

/// Whether this Mac runs the matrix-unit launches macOS 27 brought: this head and `wide_proj`.
pub fn available() bool {
    const d = mlx_device.device();
    return d.nax and d.osAtLeast(27, 0);
}

const Out = struct { shape: []const c_int, dt: mlx.mlx_dtype };

fn launch(sc: *dsv41.Scope, k: Handle, in: []const A, outs: []const Out, groups: usize, threads: usize, ints: []const struct { [*:0]const u8, usize }, got: []A) !void {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for (outs) |o| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, o.shape.ptr, o.shape.len, o.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(groups * threads), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(threads), 1, 1));
    for (ints) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const iv = mlx.mlx_vector_array_new_data(in.ptr, in.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, sc.s));
    for (got, 0..) |*o, i| {
        var y = mlx.mlx_array_new();
        o.* = try sc.res(mlx.mlx_vector_array_get(&y, ov, i), &y);
    }
}

/// Rows in int8 with their scales and squared lengths.
const Rows = struct { q: A, s: A, sq: A };

pub const Kernel = struct {
    rows: Handle,
    head: Handle,
    pick: Handle,

    pub fn build() !Kernel {
        const rows = try dsv41.buildKernel("dsv41tp_dec_int8_rows", &.{"x"}, &.{ "q", "s", "sq" }, kernelSource("plugins/deepseek_v41/kernels/dec_int8_rows.metal"), "");
        errdefer _ = mlx.mlx_fast_metal_kernel_free(rows);
        const head = try dsv41.buildKernel("dsv41tp_dec_int8_head", &.{ "x", "w", "sx", "sw" }, &.{"y"}, kernelSource("plugins/deepseek_v41/kernels/dec_int8_head.metal"), kernelSource("plugins/deepseek_v41/kernels/dec_int8_head_header.metal"));
        errdefer _ = mlx.mlx_fast_metal_kernel_free(head);
        return .{
            .rows = rows,
            .head = head,
            .pick = try dsv41.buildKernel("dsv41tp_dec_int8_pick", &.{ "x", "y", "w", "sx", "sq", "limit", "mask" }, &.{"out"}, kernelSource("plugins/deepseek_v41/kernels/dec_int8_pick.metal"), ""),
        };
    }

    pub fn deinit(self: Kernel) void {
        for ([_]Handle{ self.rows, self.head, self.pick }) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
    }

    fn quantize(self: Kernel, sc: *dsv41.Scope, x: A) !Rows {
        const s = mlx.getShape(x);
        var got: [3]A = undefined;
        try launch(sc, self.rows, &.{x}, &.{ .{ .shape = s, .dt = .int8 }, .{ .shape = s[0..1], .dt = .float32 }, .{ .shape = s[0..1], .dt = .float32 } }, dim(x, 0), 1024, &.{}, &got);
        return .{ .q = got[0], .s = got[1], .sq = got[2] };
    }

    /// The int8 weights of the columns `dense` `[n, k]` BF16, evaluated, for the caller to own. Null: a shape or type it does
    /// not serve.
    pub fn weights(self: Kernel, sc: *dsv41.Scope, dense: A) !?Weights {
        const s = mlx.getShape(dense);
        if (mlx.mlx_array_dtype(dense) != .bfloat16 or s.len != 2 or @mod(s[0], tile_columns) != 0 or @mod(s[1], tile_inputs) != 0) return null;
        const r = try self.quantize(sc, dense);
        const tiles = try sc.transpose(try sc.reshape(r.q, &.{ @divExact(s[0], tile_columns), tile_columns, @divExact(s[1], tile_inputs), tile_inputs }), &.{ 0, 2, 1, 3 });
        var c = mlx.mlx_array_new();
        const codes = try sc.reshape(try sc.res(mlx.mlx_contiguous(&c, tiles, false, sc.s), &c), s);
        const limit = try sc.concat(&.{ try sc.max(r.sq, 0, true), try sc.max(try sc.mul(r.s, r.s), 0, true) }, 0);
        try dsv41.evalAll(&.{ codes, r.s, limit });
        return .{ .codes = codes, .scales = r.s, .limit = limit, .dense = dense };
    }

    fn serves(w: *const Weights, x: A) bool {
        const s = mlx.getShape(x);
        return s.len == 2 and s[0] >= w.from and s[0] <= most and dim(w.dense, 1) == @as(usize, @intCast(s[1]));
    }

    fn score(self: Kernel, sc: *dsv41.Scope, w: *const Weights, r: Rows) !A {
        const rows = dim(r.q, 0);
        const n = dim(w.dense, 0);
        var y: [1]A = undefined;
        try launch(sc, self.head, &.{ r.q, w.codes, r.s, w.scales }, &.{.{ .shape = &.{ ci(rows), ci(n) }, .dt = .float16 }}, n / tile_columns, (rows + 31) / 32 * 32, &.{ .{ "K", dim(w.dense, 1) }, .{ "N", n } }, &y);
        return y[0];
    }

    /// The int8 scores `[rows, n]` of the normalized rows `x` `[rows, k]`, or null where the launch does not serve them.
    pub fn scores(self: Kernel, sc: *dsv41.Scope, w: *const Weights, x: A) !?A {
        if (!serves(w, x)) return null;
        return try self.score(sc, w, try self.quantize(sc, try sc.astype(x, .bfloat16)));
    }

    /// Each row's best column by the BF16 weights, f32 `[rows, 3]` of its score, its column and how many columns the int8 scores
    /// left open (above `scored_again` not all were scored), or null as `scores`. `mask` blocks columns of the whole vocabulary, this rank's from `lo` on; none without a context.
    pub fn best(self: Kernel, sc: *dsv41.Scope, w: *const Weights, x: A, mask: A, lo: usize) !?A {
        if (!serves(w, x)) return null;
        const h = try sc.astype(x, .bfloat16);
        const r = try self.quantize(sc, h);
        const rows = dim(h, 0);
        const masked = mask.ctx != null;
        const blocked = if (masked) mask else try sc.astype(try sc.zeros(&.{1}, .bfloat16), .bool_);
        var out: [1]A = undefined;
        try launch(sc, self.pick, &.{ h, try self.score(sc, w, r), w.dense, r.s, r.sq, w.limit, blocked }, &.{.{ .shape = &.{ ci(rows), 3 }, .dt = .float32 }}, rows, 1024, &.{ .{ "K", dim(w.dense, 1) }, .{ "N", dim(w.dense, 0) }, .{ "LO", lo }, .{ "MASKED", @intFromBool(masked) } }, &out);
        return out[0];
    }
};

/// The int8 weights of a head part, owned by the model beside `dense`, or null where they are not served.
pub fn load(m: *dsv41.Dsv41Model, dense: A) !?Weights {
    if (!available()) return null;
    const k = try Kernel.build();
    defer k.deinit();
    var sc = dsv41.Scope.init(m.gpa, m.s);
    defer sc.deinit();
    var w = try k.weights(&sc, dense) orelse return null;
    inline for (.{ "codes", "scales", "limit", "dense" }) |f| {
        var own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&own, @field(w, f)));
        @field(w, f) = try m.own(own);
    }
    return w;
}

fn random(sc: *dsv41.Scope, shape: [2]c_int, scale: f32, seed: u64) !A {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, seed));
    var x = mlx.mlx_array_new();
    return sc.res(mlx.mlx_random_normal(&x, &shape, 2, .bfloat16, 0, scale, key, sc.s), &x);
}

/// The f32 product's winner and score a row, `mask`ed as `best` does.
fn exact(sc: *dsv41.Scope, x: A, dense: A, mask: A, lo: usize) ![2]A {
    const all = try sc.matmul(try sc.astype(x, .float32), try sc.transpose(try sc.astype(dense, .float32), &.{ 1, 0 }));
    const y = if (mask.ctx == null) all else try sc.where(try sc.slice(mask, 0, lo, lo + dim(dense, 0)), try sc.f(-1e30), all);
    return .{ try sc.reduce(mlx.mlx_argmax_axis, y, 1, true), try sc.max(y, 1, true) };
}

fn relative(sc: *dsv41.Scope, want: A, got: A) !f32 {
    const d = try sc.sub(want, try sc.astype(got, .float32));
    const e = try sc.reduce(mlx.mlx_mean_axis, try sc.mul(d, d), 1, false);
    const o = try sc.max(try sc.div(e, try sc.reduce(mlx.mlx_mean_axis, try sc.mul(want, want), 1, false)), 0, false);
    try dsv41.evalAll(&.{o});
    return @sqrt((mlx.mlx_array_data_float32(o) orelse return error.NoData)[0]);
}

test "int8 head: declines what it does not serve" {
    var sc = dsv41.Scope.init(testing.allocator, mlx.mlx_default_cpu_stream_new());
    defer sc.deinit();
    const none: Kernel = .{ .rows = undefined, .head = undefined, .pick = undefined };
    const w: Weights = .{ .codes = undefined, .scales = undefined, .limit = undefined, .dense = try sc.ones(&.{ 32, 128 }, .bfloat16) };
    for ([_][]const c_int{ &.{ 32, 128 }, &.{ most + 1, 128 }, &.{ 64, 256 }, &.{ 1, 64, 128 } }) |s| {
        try testing.expectEqual(null, try none.scores(&sc, &w, try sc.ones(s, .bfloat16)));
        try testing.expectEqual(null, try none.best(&sc, &w, try sc.ones(s, .bfloat16), .{ .ctx = null }, 0));
    }
    for ([_][]const c_int{ &.{ 33, 128 }, &.{ 32, 100 }, &.{ 1, 32, 128 } }) |s| try testing.expectEqual(null, try none.weights(&sc, try sc.ones(s, .bfloat16)));
    try testing.expectEqual(null, try none.weights(&sc, try sc.ones(&.{ 32, 128 }, .float16)));
}

test "int8 head: the winners are the f32 product's, masked, tied and under an outlier" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !available()) return error.SkipZigTest;
    const k = try Kernel.build();
    defer k.deinit();
    var sc = dsv41.Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const n = 2048;
    const size = 640;
    const half = try random(&sc, .{ n / 2, size }, 0.02, 7);
    // Every column twice: the first one has to win.
    const dense = try sc.concat(&.{ half, half }, 0);
    try dsv41.evalAll(&.{dense});
    const w = try k.weights(&sc, dense) orelse return error.Declined;
    const lo = 96;
    for ([_]usize{ 33, 64, 85, 128, 160, 193, 256, 320, 384 }) |rows| for ([_]bool{ false, true }) |outlier| {
        var x = try random(&sc, .{ ci(rows), size }, 0.5, rows);
        // One input 60 times the others leaves the rest two bits in int8.
        if (outlier) x = try sc.concat(&.{ try sc.astype(try sc.mul(try sc.ones(&.{ ci(rows), 1 }, .bfloat16), try sc.f(30)), .bfloat16), try sc.slice(x, 1, 1, size) }, 1);
        const open = try exact(&sc, x, dense, .{ .ctx = null }, 0);
        // Block the first row's winner and its twin for all rows.
        try dsv41.evalAll(&open);
        const first: usize = (mlx.mlx_array_data_uint32(open[0]) orelse return error.NoData)[0];
        const twin = (first + n / 2) % n;
        var blocked: [lo + n]bool = @splat(false);
        blocked[lo + first] = true;
        blocked[lo + twin] = true;
        blocked[first % lo] = true;
        const mask = try sc.keep(mlx.mlx_array_new_data(&blocked, &.{lo + n}, 1, .bool_));
        for ([_]A{ .{ .ctx = null }, mask }) |b| {
            const want = try exact(&sc, x, dense, b, lo);
            const got = try k.best(&sc, &w, x, b, if (b.ctx == null) 0 else lo) orelse return error.Declined;
            try dsv41.evalAll(&.{ got, want[0], want[1] });
            const g = (mlx.mlx_array_data_float32(got) orelse return error.NoData)[0 .. 3 * rows];
            const scores = (mlx.mlx_array_data_float32(want[1]) orelse return error.NoData)[0..rows];
            const ids = (mlx.mlx_array_data_uint32(want[0]) orelse return error.NoData)[0..rows];
            for (0..rows) |i| {
                try testing.expectEqual(ids[i] % (n / 2), @as(u32, @intFromFloat(g[3 * i + 1])));
                // The winner and its twin, unless the mask took them, and never more than the kernel scores.
                try testing.expect(g[3 * i + 2] >= 2 and g[3 * i + 2] <= scored_again);
                try testing.expectApproxEqRel(scores[i], g[3 * i], 1e-4);
            }
        }
        if (!outlier) {
            const all = try sc.matmul(try sc.astype(x, .float32), try sc.transpose(try sc.astype(dense, .float32), &.{ 1, 0 }));
            const e = try relative(&sc, all, try k.scores(&sc, &w, x) orelse return error.Declined);
            try testing.expect(e > 1e-4 and e < 0.03);
        }
    };
}

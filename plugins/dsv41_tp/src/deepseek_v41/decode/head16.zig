//! The pack's own vocabulary head, BF16: every token of the trunk, greedy or drawn, and every score that the server reads comes from it. The sums run in
//! f32 and leave as f32, for a BF16 score of 16 to 32 has steps of an eighth. The drafter reads a rounded copy (int8_head.zig): it only proposes.
//!
//! `DSV41TP_HEAD_8BIT=1`, on both Macs, takes the trunk's scores from 8-bit codes instead, as earlier releases did. That is lossy, and off by default. It
//! reads half the bytes: faster up to 64 rows, slower from 65 on, where the arithmetic counts.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const kernelSource = @import("../../kernel_text.zig").source;
const dsv41 = @import("../deepseek_v41.zig");
const ends = @import("ends.zig");
const ggemm = @import("../prompt/gate_gemm.zig");
const testing = std.testing;

const A = mlx.mlx_array;
const Scope = dsv41.Scope;
const Handle = mlx.mlx_fast_metal_kernel;

pub const env = "DSV41TP_HEAD_8BIT";
var setting = false;

/// What the ranks compare for a setting that is neither 0 nor 1. No load takes it.
const unknown: u8 = 255;

/// The setting for the ranks' check. The load calls it before they compare.
pub fn read() u8 {
    return configure(if (std.c.getenv(env)) |v| std.mem.span(v) else "0");
}

fn configure(v: []const u8) u8 {
    set(false);
    setting = 1 == std.fmt.parseInt(u1, v, 10) catch return unknown;
    return @intFromBool(setting);
}

/// Whether the trunk's scores come from the rounded head.
pub fn rounded() bool {
    return setting;
}

/// For tests.
pub fn set(to: bool) void {
    setting = to;
}

/// Up to so many rows go to the vector units, a text for each count.
pub const few = 9;
/// Up to so many go to MLX's matrix-unit kernel for few rows, more to its regular one. All three hand their f32 sums on.
pub const thin = 160;

/// The simdgroups that take turns in a thin tile's inputs, `PARTS`: 4 up to 64 rows, MLX's own limit.
fn partsOf(rows: usize) usize {
    return if (rows <= 64) 4 else if (rows <= 128) 2 else 1;
}

/// One count of rows for each text: the regular kernel has one for whole tiles of 128 rows and one for others.
pub const widths = [_]usize{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 32, 128, 160, 161, 256 };

const INS = [_][*:0]const u8{ "x", "w" };

pub const Kernels = struct {
    few: Handle,
    thin: Handle,

    pub fn init() !Kernels {
        const rows = try dsv41.buildKernel("dsv41tp_dec_head16_rows", &INS, &.{"y"}, kernelSource("plugins/deepseek_v41/kernels/dec_head16_rows.metal"), "");
        errdefer _ = mlx.mlx_fast_metal_kernel_free(rows);
        return .{ .few = rows, .thin = try dsv41.buildKernel("dsv41tp_dec_head16_thin", &INS, &.{"y"}, kernelSource("plugins/deepseek_v41/kernels/dec_head16_thin.metal"), kernelSource("plugins/deepseek_v41/kernels/dec_int8_head_header.metal")) };
    }

    pub fn deinit(k: Kernels) void {
        for ([_]Handle{ k.few, k.thin }) |h| _ = mlx.mlx_fast_metal_kernel_free(h);
    }

    /// `x` `[rows, k]` times `w` `[n, k]`, both BF16: f32 `[rows, n]`. Null: not served.
    fn scores(self: *const Kernels, sc: *Scope, w: A, x: A) anyerror!?A {
        const s = mlx.getShape(w);
        if (s.len != 2 or mlx.getShape(x).len != 2) return null;
        const n: usize, const k: usize, const rows: usize = .{ @intCast(s[0]), @intCast(s[1]), @intCast(mlx.getShape(x)[0]) };
        if (rows == 0 or n == 0 or n % 32 != 0 or k == 0 or k % 256 != 0 or !ends.is(w, .bfloat16, &.{ n, k }) or !ends.is(x, .bfloat16, &.{ rows, k })) return null;
        if (rows > thin) return try sc.keep(try ggemm.launchSums(sc.s, x, w, .{ @intCast(rows), @intCast(n), @intCast(k) }));
        const out: ends.Out = .{ .shape = .{ rows, n }, .dt = .float32 };
        if (rows > few) {
            const group = 32 * partsOf(rows);
            return try ends.launch(sc, self.thin, &.{ x, w }, out, (rows + 31) / 32 * (n / 32) * group, group, .{ .{ "N", n }, .{ "K", k }, .{ "PARTS", partsOf(rows) } });
        }
        // Two rows read the weights at 1,100 GB/s in every run, one row at 1,030 in one and 620 in another: a lone row goes twice.
        if (rows == 1) return try sc.slice((try self.scores(sc, w, try sc.concat(&.{ x, x }, 0))).?, 0, 0, 1);
        const columns: usize = if (rows > 4) 1 else if (rows > 2) 2 else 4;
        return try ends.launch(sc, self.few, &.{ x, w }, out, n / columns * 32, 64, .{ .{ "R", rows }, .{ "N", n }, .{ "K", k } });
    }
};

/// A rank's columns of the pack's head.
pub const Own = struct {
    /// `[n, k]`, in the pack's type.
    w: A,
    /// Null: MLX's product serves, whose sums end in BF16.
    kern: ?*const Kernels = null,

    /// The scores `[rows, n]` of the normed rows `x`, f32 also behind MLX's product: the ranks send each other parts of one type, whichever has served.
    pub fn scores(o: *const Own, sc: *Scope, x: A) !A {
        if (o.kern) |k| if (try k.scores(sc, o.w, x)) |y| return y;
        return sc.astype(try sc.matmul(x, try sc.t2(o.w)), .float32);
    }
};

test "dsv41_tp head: the setting is 0 or 1" {
    const held = setting;
    defer setting = held;
    for ([_][]const u8{ "0", "1", "", "2", "-1", "on" }, [_]u8{ 0, 1, unknown, unknown, unknown, unknown }) |v, want| {
        set(true);
        try testing.expectEqual(want, configure(v));
        try testing.expectEqual(want == 1, rounded());
    }
    set(true);
    if (std.c.getenv(env) == null) {
        try testing.expectEqual(0, read());
        try testing.expect(!rounded());
    }
}

test "dsv41_tp head: the scores are f32 whatever serves, so that the ranks' parts have one type" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();
    const one = struct {
        fn like(c: *Scope, rows: c_int) !A {
            return c.astype(try c.ones(&.{ rows, 256 }, .float32), .bfloat16);
        }
    };
    // 33 columns are not for the kernels.
    const own: Own = .{ .w = try one.like(&sc, 33) };
    const y = try own.scores(&sc, try one.like(&sc, 2));
    try testing.expect(ends.is(y, .float32, &.{ 2, 33 }));
    try dsv41.evalAll(&.{y});
    for (mlx.mlx_array_data_float32(y).?[0..66]) |v| try testing.expectEqual(256, v);
}

/// `[rows, k]` numbers of `spread` in BF16.
fn random(sc: *Scope, rows: usize, k: usize, spread: f32, seed: u64) !A {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, seed));
    var x = mlx.mlx_array_new();
    return sc.res(mlx.mlx_random_normal(&x, &[_]c_int{ @intCast(rows), @intCast(k) }, 2, .bfloat16, 0, spread, key, sc.s), &x);
}

fn wide(v: u16) f64 {
    return @as(f32, @bitCast(@as(u32, v) << 16));
}

/// The largest distance of `y` `[rows, n]` from the product summed in f64, and of MLX's BF16 product.
fn errors(sc: *Scope, w: A, x: A, y: A) ![2]f64 {
    const s = mlx.getShape(w);
    const n: usize, const k: usize, const rows: usize = .{ @intCast(s[0]), @intCast(s[1]), @intCast(mlx.getShape(x)[0]) };
    const theirs = try sc.astype(try sc.matmul(x, try sc.t2(w)), .float32);
    const flat = try sc.astype(y, .float32);
    try dsv41.evalAll(&.{ w, x, flat, theirs });
    const a = mlx.mlx_array_data_bfloat16(w) orelse return error.NoData;
    const b = mlx.mlx_array_data_bfloat16(x) orelse return error.NoData;
    const got = [2][*]const f32{ mlx.mlx_array_data_float32(flat) orelse return error.NoData, mlx.mlx_array_data_float32(theirs) orelse return error.NoData };
    var worst: [2]f64 = @splat(0);
    for (0..rows) |r| for (0..n) |c| {
        var sum: f64 = 0;
        for (0..k) |j| sum += wide(a[c * k + j]) * wide(b[r * k + j]);
        for (&worst, got) |*o, v| o.* = @max(o.*, @abs(v[r * n + c] - sum));
    };
    return worst;
}

/// The kernels at every width against sums in f64: nearer than MLX's own BF16 product. A shifted column or row shows.
pub fn exact(gpa: std.mem.Allocator) !void {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const k = try Kernels.init();
    defer k.deinit();
    // The regular kernel has other tiles for more columns than rows, as the pack's head has them.
    for ([_][2]usize{ .{ 64, 5120 }, .{ 512, 256 } }) |shape| {
        var held = Scope.init(gpa, s);
        defer held.deinit();
        const w = try random(&held, shape[0], shape[1], 0.02, 3);
        const own: Own = .{ .w = w, .kern = &k };
        for (widths ++ [_]usize{ 10, 16, 17, 33, 60, 64, 65, 96, 300, 384, 420 }) |rows| {
            var sc = Scope.init(gpa, s);
            defer sc.deinit();
            errdefer std.debug.print("head16: {d} rows, {d} x {d}\n", .{ rows, shape[0], shape[1] });
            const x = try random(&sc, rows, shape[1], 4, rows);
            const y = try own.scores(&sc, x);
            try testing.expect(ends.is(y, .float32, &.{ rows, shape[0] }));
            const ours, const theirs = try errors(&sc, w, x, y);
            errdefer std.debug.print("head16: off by {e}, MLX's product by {e}\n", .{ ours, theirs });
            // Scores have a spread of 0.08 times the root of k, 5.7 at 5,120.
            try testing.expect(ours < 1e-4 and ours < theirs / 8);
            const n = shape[0];
            const moved = try sc.concat(&.{ try sc.slice(y, 1, 1, n), try sc.slice(y, 1, 0, 1) }, 1);
            try testing.expect((try errors(&sc, w, x, moved))[0] > 0.1);
        }
    }
}

//! The FP8 kernels' MLX-free facts: the 128 x 128 scale grid, a launch's threads, the E4M3 and BF16 bit forms.
//! copied_from: mlx-serve src/sdk/quant/fp8_block128_gemv.zig at 467a3883e (trimmed).

const std = @import("std");

/// Rows and columns one F32 scale covers.
pub const block = 128;

/// The most rows one prompt launch takes (`fp8_dynamic.project`): a whole prompt chunk of the server.
pub const prompt_rows = 8192;

/// Whole 128 x 128 tiles. An expert axis is present even on a one-expert bank.
pub const Grid = struct {
    n: c_int,
    k: c_int,
    experts: ?c_int = null,
    /// The codes are an `ExpertTiles` bank.
    tiled: bool = false,

    pub fn of(w: []const c_int, s: []const c_int) ?Grid {
        if (w.len == 5) return ExpertTiles.grid(w, s);
        if ((w.len != 2 and w.len != 3) or s.len != w.len) return null;
        const i = w.len - 2;
        if (i == 1 and (w[0] <= 0 or s[0] != w[0])) return null;
        for (w[i..], s[i..]) |d, tiles| {
            if (d <= 0 or @rem(d, block) != 0 or @divExact(d, block) != tiles) return null;
        }
        return .{ .n = w[i], .k = w[i + 1], .experts = if (i == 1) w[0] else null };
    }
};

/// An expert bank whose 32 rows by 128 columns of codes lie together, `[E, n/32, k/128, 32, 128]`: the operand of one
/// matrix unit is one contiguous read. The scales keep their `[E, n/128, k/128]` grid.
pub const ExpertTiles = struct {
    pub fn shape(e: c_int, n: c_int, k: c_int) ![5]c_int {
        if (e <= 0 or n <= 0 or k <= 0 or @rem(n, 128) != 0 or @rem(k, 128) != 0) return error.InvalidFp8Layout;
        return .{ e, @divExact(n, 32), @divExact(k, 128), 32, 128 };
    }

    fn grid(w: []const c_int, s: []const c_int) ?Grid {
        if (w[3] != 32 or w[4] != 128) return null;
        const n = std.math.mul(c_int, w[1], 32) catch return null;
        const k = std.math.mul(c_int, w[2], 128) catch return null;
        var g = Grid.of(&.{ w[0], n, k }, s) orelse return null;
        g.tiled = true;
        return g;
    }
};

/// R output rows per simdgroup, KS partitions of K per row group, RG row groups per threadgroup.
pub const Gemv = struct { r: c_int = 4, ks: c_int = 1, rg: c_int = 4 };

pub const Launch = struct { grid: [3]c_int, tg: [3]c_int };

/// Threadgroups of RG x KS simdgroups; grid y = one threadgroup per R * RG rows.
pub fn launch(p: Gemv, n: c_int) Launch {
    const groups = @divExact(n, p.r * p.rg);
    return .{ .grid = .{ 32, groups * p.rg * p.ks, 1 }, .tg = .{ 32, p.rg * p.ks, 1 } };
}

/// The kernels' e4m3 decode: (code & 127) << 7 with the sign at bit 15, read as a half (the code's value / 256).
pub fn decodeHalf(code: u8) f32 {
    const bits: u16 = (@as(u16, code & 0x7F) << 7) | (@as(u16, code & 0x80) << 8);
    return @floatCast(@as(f16, @bitCast(bits)));
}

pub fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// Round to nearest even (no NaN reaches here).
pub fn f32ToBf16(v: f32) u16 {
    const r: u32 = @bitCast(v);
    return @truncate((r +% 0x7fff +% ((r >> 16) & 1)) >> 16);
}

const testing = std.testing;

test "fp8 dynamic: exact dense and expert grids, distinct from row scales and 64x128" {
    try testing.expectEqual(Grid{ .n = 8192, .k = 1536 }, Grid.of(&.{ 8192, 1536 }, &.{ 64, 12 }).?);
    try testing.expectEqual(Grid{ .experts = 288, .n = 1024, .k = 4096 }, Grid.of(&.{ 288, 1024, 4096 }, &.{ 288, 8, 32 }).?);
    try testing.expect(Grid.of(&.{ 288, 4096, 1024 }, &.{ 288, 32, 8 }) != null);
    for ([_][]const c_int{ &.{ 8, 32 }, &.{ 287, 8, 32 }, &.{ 288, 32, 8 }, &.{ 288, 16, 32 }, &.{ 288, 1024, 32 } }) |s|
        try testing.expect(Grid.of(&.{ 288, 1024, 4096 }, s) == null);
    try testing.expect(Grid.of(&.{ 128, 128 }, &.{ 2, 1 }) == null);
    try testing.expect(Grid.of(&.{ 129, 128 }, &.{ 1, 1 }) == null);
    try testing.expect(Grid.of(&.{ 128, 127 }, &.{ 1, 1 }) == null);
    try testing.expect(Grid.of(&.{ 0, 128, 128 }, &.{ 0, 1, 1 }) == null);
}

test "fp8 dynamic: a tiled bank keeps its grid" {
    const sh = try ExpertTiles.shape(288, 1024, 4096);
    try testing.expectEqual([5]c_int{ 288, 32, 32, 32, 128 }, sh);
    try testing.expectEqual(Grid{ .experts = 288, .n = 1024, .k = 4096, .tiled = true }, Grid.of(&sh, &.{ 288, 8, 32 }).?);
    try testing.expect(Grid.of(&sh, &.{ 288, 32, 8 }) == null);
    try testing.expect(Grid.of(&.{ 288, 32, 32, 128, 32 }, &.{ 288, 8, 32 }) == null);
    try testing.expectError(error.InvalidFp8Layout, ExpertTiles.shape(288, 1024, 200));
}

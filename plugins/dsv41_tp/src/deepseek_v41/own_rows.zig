//! `Rows` for a kit without `shared_rows`: each state of a chat has rows of its own. A snapshot borrows the writer's buffer, and MLX copies it
//! whole at the writer's next append. So a step that fails spoils no other state's rows.
const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const arrayBytes = @import("deepseek_v41.zig").arrayBytes;

const A = mlx.mlx_array;
const S = mlx.mlx_stream;

pub const Rows = struct {
    buf: A = .{ .ctx = null },
    used: usize = 0,
    width: usize,
    dtype: mlx.mlx_dtype,

    pub const Use = enum { live, kept };

    pub fn hold(self: *const Rows, _: Use) !Rows {
        var out = self.*;
        if (self.buf.ctx == null) return out;
        out.buf = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out.buf);
        try mlx.check(mlx.mlx_array_set(&out.buf, self.buf));
        return out;
    }

    pub fn deinit(self: *Rows) void {
        if (self.buf.ctx != null) _ = mlx.mlx_array_free(self.buf);
        self.buf = .{ .ctx = null };
    }

    /// The buffer grows by a quarter. A rollback lowers `used` alone.
    pub fn append(self: *Rows, x: A, s: S) !void {
        const n: usize = @intCast(mlx.getShape(x)[0]);
        if (n == 0) return;
        const end = try std.math.add(usize, self.used, n);
        const cap: usize = if (self.buf.ctx == null) 0 else @intCast(mlx.getShape(self.buf)[0]);
        if (end > cap) self.take(try self.grown(@max(end, 64, cap + cap / 4), s));
        var cast = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cast);
        try mlx.check(mlx.mlx_astype(&cast, x, self.dtype, s));
        self.take(try self.update(self.buf, cast, self.used, s));
        self.used = end;
    }

    fn take(self: *Rows, buf: A) void {
        if (self.buf.ctx != null) _ = mlx.mlx_array_free(self.buf);
        self.buf = buf;
    }

    fn grown(self: *const Rows, cap: usize, s: S) !A {
        var zeros = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(zeros);
        try mlx.check(mlx.mlx_zeros(&zeros, &.{ @intCast(cap), @intCast(self.width) }, 2, self.dtype, s));
        if (self.used == 0) return zeros;
        const old = try self.view(self.used, s);
        defer _ = mlx.mlx_array_free(old);
        const out = try self.update(zeros, old, 0, s);
        _ = mlx.mlx_array_free(zeros);
        return out;
    }

    fn update(self: *const Rows, buf: A, x: A, at: usize, s: S) !A {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        const end = at + @as(usize, @intCast(mlx.getShape(x)[0]));
        try mlx.check(mlx.mlx_slice_update(&out, buf, x, &.{ @intCast(at), 0 }, 2, &.{ @intCast(end), @intCast(self.width) }, 2, &.{ 1, 1 }, 2, s));
        return out;
    }

    /// Rows [0, n) (caller frees).
    pub fn view(self: *const Rows, n: usize, s: S) !A {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_slice(&out, self.buf, &.{ 0, 0 }, 2, &.{ @intCast(n), @intCast(self.width) }, 2, &.{ 1, 1 }, 2, s));
        return out;
    }

    /// The whole buffer, borrowed until the next append; null before the first row.
    pub fn array(self: *const Rows) A {
        return self.buf;
    }

    /// Where the buffer's array is held, for a caller that puts an equal one in its place; null before the first row.
    pub fn place(self: *Rows) ?*A {
        return if (self.buf.ctx != null) &self.buf else null;
    }

    pub fn bytes(self: *const Rows) u64 {
        return arrayBytes(self.buf);
    }

    pub fn billed(self: *const Rows) u64 {
        return self.bytes();
    }

    /// No other state writes in these rows.
    pub fn whole(_: *const Rows) bool {
        return true;
    }

    pub fn spoil(_: *const Rows) void {}
};

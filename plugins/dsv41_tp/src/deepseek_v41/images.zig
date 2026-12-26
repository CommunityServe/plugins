//! A prompt's pictures in the trunk. Every position of a picture's span carries the image token, and the vision tower
//! (media.zig) made one row for each. The host hands both ranks the rows of a prompt step's own positions.
const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const dsv41 = @import("deepseek_v41.zig");

const A = mlx.mlx_array;
const Scope = dsv41.Scope;

/// A prompt step's picture rows, one an image position of its ids, in order. Empty: text.
pub const Rows = struct {
    /// `[keys.len, hidden]` in the activation dtype.
    x: A = .{ .ctx = null },
    /// Each row's hash, the same on both ranks and in a prefix snapshot's key.
    keys: []const u64 = &.{},

    /// The first `n` rows of the host's `media`, `[1, k, hidden]` or `[k, hidden]`; `gpa.free(keys)` and `x` are the
    /// caller's (`deinit`).
    pub fn init(gpa: std.mem.Allocator, media: A, n: usize, hidden: usize, act: mlx.mlx_dtype, s: mlx.mlx_stream) !Rows {
        if (n == 0) return .{};
        if (mlx.mlx_array_size(media) % hidden != 0 or mlx.mlx_array_size(media) / hidden < n) return error.Dsv41TpImageRows;
        var sc = Scope.init(gpa, s);
        defer sc.deinit();
        const flat = try sc.reshape(media, &.{ -1, @intCast(hidden) });
        const cast = try sc.astype(try sc.slice(flat, 0, 0, n), act);
        var own = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(own);
        // Its bytes are hashed in place, so they must be dense.
        try mlx.check(mlx.mlx_contiguous(&own, cast, false, s));
        try mlx.check(mlx.mlx_array_eval(own));
        const bytes: [*]const u8 = @ptrCast(mlx.mlx_array_data_uint8(own) orelse return error.NoData);
        const width = hidden * mlx.mlx_array_itemsize(own);
        const keys = try gpa.alloc(u64, n);
        for (keys, 0..) |*k, i| k.* = std.hash.Wyhash.hash(0, bytes[i * width ..][0..width]);
        return .{ .x = own, .keys = keys };
    }

    pub fn deinit(r: *Rows, gpa: std.mem.Allocator) void {
        if (r.x.ctx != null) _ = mlx.mlx_array_free(r.x);
        gpa.free(r.keys);
        r.* = .{};
    }

    /// The first `n` rows and the rest, the arrays `sc`'s. No rows are `.{}`, so a chunk without a picture is text.
    pub fn split(r: Rows, sc: *Scope, n: usize) ![2]Rows {
        if (n == 0) return .{ .{}, r };
        if (n == r.keys.len) return .{ r, .{} };
        return .{
            .{ .x = try sc.slice(r.x, 0, 0, n), .keys = r.keys[0..n] },
            .{ .x = try sc.slice(r.x, 0, n, r.keys.len), .keys = r.keys[n..] },
        };
    }
};

/// Which pictures a state has taken: a hash over its rows' keys, the same however its prompt was cut.
pub const Chain = struct {
    n: usize = 0,
    key: u64 = 0,

    pub fn add(c: *Chain, keys: []const u64) void {
        for (keys) |k| c.key = std.hash.Wyhash.hash(c.key, std.mem.asBytes(&k));
        c.n += keys.len;
    }

    /// `ids_key`, a prefix's ids alone, with the pictures in it. A text prefix keeps its key.
    pub fn mix(c: Chain, ids_key: u64) u64 {
        return if (c.n == 0) ids_key else std.hash.Wyhash.hash(ids_key, std.mem.asBytes(&[2]u64{ c.n, c.key }));
    }
};

/// `emb` `[L, hidden]` with `rows` at the image positions of `ids`, and the mask `[L]` of those positions.
pub fn splice(sc: *Scope, emb: A, ids: []const u32, token: u32, rows: Rows) !struct { emb: A, mask: A } {
    const idx = try sc.a.alloc(i32, ids.len);
    defer sc.a.free(idx);
    const on = try sc.a.alloc(i32, ids.len);
    defer sc.a.free(on);
    var k: i32 = 0;
    for (ids, idx, on) |t, *i, *o| {
        o.* = @intFromBool(t == token);
        i.* = if (t == token) k else 0;
        k += o.*;
    }
    if (k != rows.keys.len) return error.Dsv41TpImageRows;
    const L: c_int = @intCast(ids.len);
    const mask = try sc.astype(try sc.ints(on, &.{L}), .bool_);
    const picked = try sc.take(rows.x, try sc.ints(idx, &.{L}), 0);
    return .{ .emb = try sc.where(try sc.expand(mask, -1), picked, emb), .mask = mask };
}

// ── tests ──

test "dsv41_tp images: rows keep their order at a prompt's image positions, and a short request is refused" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    const vals = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const media = try sc.keep(mlx.mlx_array_new_data(&vals, &[_]c_int{ 1, 4, 2 }, 3, .float32));
    var rows: Rows = try .init(t.allocator, media, 3, 2, .bfloat16, s);
    defer rows.deinit(t.allocator);
    // The other rank gets the same rows in the dtype they crossed in.
    var other: Rows = try .init(t.allocator, try sc.astype(media, .bfloat16), 3, 2, .bfloat16, s);
    defer other.deinit(t.allocator);
    try t.expectEqualSlices(u64, rows.keys, other.keys);
    try t.expect(rows.keys[0] != rows.keys[1] and rows.keys[1] != rows.keys[2]);
    try t.expectError(error.Dsv41TpImageRows, Rows.init(t.allocator, media, 5, 2, .bfloat16, s));

    const emb = try sc.astype(try sc.reshape(try sc.arange(10, 20), &.{ 5, 2 }), .bfloat16);
    const got = try splice(&sc, emb, &.{ 7, 1, 7, 7, 2 }, 7, rows);
    const out = try sc.astype(got.emb, .float32);
    const mask = try sc.astype(got.mask, .int32);
    try dsv41.evalAll(&.{ out, mask });
    try t.expectEqualSlices(f32, &.{ 1, 2, 12, 13, 3, 4, 5, 6, 18, 19 }, mlx.mlx_array_data_float32(out).?[0..10]);
    try t.expectEqualSlices(i32, &.{ 1, 0, 1, 1, 0 }, mlx.mlx_array_data_int32(mask).?[0..5]);
    // A chunk's own rows, and only as many as it has positions.
    _, const left = try rows.split(&sc, 2);
    const tail = try splice(&sc, emb, &.{ 1, 7, 2, 3, 4 }, 7, left);
    const one = try sc.astype(tail.emb, .float32);
    try dsv41.evalAll(&.{one});
    try t.expectEqualSlices(f32, &.{ 10, 11, 5, 6, 14, 15, 16, 17, 18, 19 }, mlx.mlx_array_data_float32(one).?[0..10]);
    try t.expectError(error.Dsv41TpImageRows, splice(&sc, emb, &.{ 7, 1, 7, 2, 2 }, 7, rows));
}

test "dsv41_tp images: a prefix's key follows its pictures, not how the prompt was cut, and leaves text alone" {
    const t = std.testing;
    const keys = [_]u64{ 11, 22, 33, 44 };
    var whole: Chain = .{};
    whole.add(&keys);
    for (0..keys.len + 1) |cut| {
        var c: Chain = .{};
        c.add(keys[0..cut]);
        if (cut < keys.len) try t.expect(c.mix(5) != whole.mix(5));
        c.add(keys[cut..]);
        try t.expectEqual(whole, c);
    }
    var swapped: Chain = .{};
    swapped.add(&.{ 22, 11, 33, 44 });
    try t.expect(swapped.mix(5) != whole.mix(5) and whole.mix(5) != whole.mix(6));
    try t.expectEqual(5, (Chain{}).mix(5));
}

//! Sparse attention's new rows of all users in one launch: a launch a user leaves most of a large GPU idle, and each waits
//! for the one before it.
//! copied_from: mlx-serve src/plugins/nemochonk/decode_rows.zig at 18091d328, imports rewired to the plugin kit.
const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const device = @import("mlx_serve").mlx_device;
const Scope = @import("mlx_serve").mlx_scope.Scope;
const KernelCfgCache = @import("mlx_serve").mlx_kernel_cache.KernelCfgCache;
const source = @import("kernel_text.zig").source;
const kernels = @import("kernels.zig");
const Array = mlx.mlx_array;

/// Users a launch takes: three buffers each, of the 31 Metal binds.
pub const SLOTS = 8;
/// Widest draft check a launch takes, per user.
pub const MAX_ROWS = 8;
pub const MAX_USERS = 64;
const HD = 256;
const THREADS = 1024;

pub const User = struct {
    /// `[1, 1, N, key_cols]` BF16, whose first 256 columns are the keys.
    keys: Array,
    /// `[1, 1, N, 256]` BF16.
    values: Array,
    /// `[rows, topk]` uint32 positions, or every position where null.
    picks: ?Array,
};

const Key = struct { users: c_int, slots: c_int, rows: c_int, heads: c_int, key_cols: c_int, topk: c_int, scale: u32 };
var cfgs = KernelCfgCache(Key, 1, 64){};

fn header(comptime slots: usize) [:0]const u8 {
    comptime {
        var pick: []const u8 = std.fmt.comptimePrint("x##{d}", .{slots - 1});
        var i = slots - 1;
        while (i > 0) : (i -= 1) pick = std.fmt.comptimePrint("(slot == {d} ? x##{d} : {s})", .{ i - 1, i - 1, pick });
        return std.fmt.comptimePrint("#define SLOTS {d}\n#define PICK(x) {s}\n", .{ slots, pick });
    }
}

fn inputs(comptime slots: usize) [2 + 3 * slots][*:0]const u8 {
    comptime {
        var names: [2 + 3 * slots][*:0]const u8 = undefined;
        names[0..2].* = .{ "q", "meta" };
        for ([_][]const u8{ "keys", "values", "picks" }, 0..) |name, g| {
            for (0..slots) |i| names[2 + g * slots + i] = std.fmt.comptimePrint("{s}{d}", .{ name, i });
        }
        return names;
    }
}

fn kernel(comptime slots: usize) !mlx.mlx_fast_metal_kernel {
    const Cache = struct {
        const n = slots;
        var made: ?mlx.mlx_fast_metal_kernel = null;
    };
    if (Cache.made == null) Cache.made = try kernels.compileKernelEx(std.fmt.comptimePrint("nemochonk_dsa_rows{d}", .{slots}), &comptime inputs(slots), &.{"out"}, source("plugins/nemochonk/kernels/dsa_rows.metal"), comptime header(slots), true);
    return Cache.made.?;
}

/// `q` `[users, rows, heads * 256]` BF16 against each user's own cache, whose last `rows` positions are these rows: the
/// `[users, rows, heads * 256]` BF16 outputs. A user's bits are the same alone and in any group.
pub fn attend(sc: *Scope, q: Array, users: []const User, topk: c_int, scale: f32) !Array {
    if (users.len <= SLOTS) return launch(sc, q, users, topk, scale);
    var parts: [MAX_USERS / SLOTS]Array = undefined;
    var n: usize = 0;
    var at: usize = 0;
    while (at < users.len) : (n += 1) {
        const end = @min(at + SLOTS, users.len);
        if (n == parts.len) return error.TooManyUsers;
        parts[n] = try launch(sc, try sc.slice(q, 0, @intCast(at), @intCast(end)), users[at..end], topk, scale);
        at = end;
    }
    return sc.concat(parts[0..n], 0);
}

fn launch(sc: *Scope, q: Array, users: []const User, topk: c_int, scale: f32) !Array {
    return switch (users.len) {
        0 => error.NoUsers,
        1 => launchSlots(1, sc, q, users, topk, scale),
        2 => launchSlots(2, sc, q, users, topk, scale),
        3, 4 => launchSlots(4, sc, q, users, topk, scale),
        else => launchSlots(8, sc, q, users, topk, scale),
    };
}

fn launchSlots(comptime slots: usize, sc: *Scope, q: Array, users: []const User, topk: c_int, scale: f32) !Array {
    const qsh = mlx.getShape(q);
    const rows = qsh[1];
    const heads = @divExact(qsh[2], HD);
    const key_cols = mlx.getShape(users[0].keys)[3];
    // MLX binds an input of fewer than 8 values in `constant`, where the kernel reads `device`.
    var meta: [@max(8, 2 * slots + 1)]i32 = @splat(0);
    var ins: [2 + 3 * slots]Array = undefined;
    for (0..slots) |i| {
        const u = users[@min(i, users.len - 1)];
        const ksh = mlx.getShape(u.keys);
        if (ksh[3] != key_cols or mlx.getShape(u.values)[2] != ksh[2] or ksh[2] < rows) return error.CacheShape;
        meta[i] = ksh[2] - rows + 1;
        meta[slots + i] = @intFromBool(u.picks != null);
        ins[2 + i] = u.keys;
        ins[2 + slots + i] = u.values;
        ins[2 + 2 * slots + i] = u.picks orelse undefined;
    }
    meta[2 * slots] = @intCast(users.len);
    var none: ?Array = null;
    for (ins[2 + 2 * slots ..], 0..) |*pick, i| if (users[@min(i, users.len - 1)].picks == null) {
        if (none == null) none = try sc.keep(mlx.mlx_array_new_data(&@as([8]u32, @splat(0)), &.{8}, 1, .uint32));
        pick.* = none.?;
    };
    ins[0] = q;
    ins[1] = try sc.keep(mlx.mlx_array_new_data(&meta, &.{meta.len}, 1, .int32));

    const n: c_int = @intCast(users.len);
    const key: Key = .{ .users = n, .slots = slots, .rows = rows, .heads = heads, .key_cols = key_cols, .topk = topk, .scale = @bitCast(scale) };
    const cfg = cfgs.get(key) orelse blk: {
        const groups = kernels.gdpDecodeGroups(n * rows * heads, device.device());
        const c = try kernels.newCfg(&.{ .{ .name = "HEADS", .v = heads }, .{ .name = "ROWS", .v = rows }, .{ .name = "KEY_COLS", .v = key_cols }, .{ .name = "TOPK", .v = topk }, .{ .name = "SCALE", .v = @bitCast(key.scale) } }, &.{.{ .shape = qsh, .dt = .bfloat16 }}, .{ THREADS * groups, 1, 1 }, .{ THREADS, 1, 1 }, null);
        cfgs.put(key, .{c});
        break :blk [1]mlx.mlx_fast_metal_kernel_config{c};
    };
    var out: [1]Array = undefined;
    try kernels.run(sc, try kernel(slots), cfg[0], &ins, &out);
    return out[0];
}

const testing = std.testing;

fn randomBf16(sc: *Scope, seed: u64, shape: []const c_int) !Array {
    const key = try sc.keep(blk: {
        var k = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_key(&k, seed));
        break :blk k;
    });
    var x = mlx.mlx_array_new();
    return sc.astype(try sc.res(mlx.mlx_random_normal(&x, shape.ptr, shape.len, .float32, 0, 1, key, sc.s), &x), .bfloat16);
}

test "nemochonk decode rows: one launch gives each user the bits of its own MLX attention" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const heads = 32;
    const topk = 64;
    const scale: f32 = 1.0 / 16.0;
    // Below 1,024 keys MLX runs the one-pass kernel on every chip.
    const lens = [_]c_int{ 1, 31, 32, 33, 200, 257, 900, 64, 65, 17 };
    var users: [lens.len]User = undefined;
    const q = try randomBf16(&sc, 7, &.{ lens.len, 1, heads * HD });
    var want: [lens.len]Array = undefined;
    for (lens, 0..) |n, i| {
        const cols: c_int = HD + 128;
        const keys = try randomBf16(&sc, 100 + i, &.{ 1, 1, n, cols });
        const values = try randomBf16(&sc, 200 + i, &.{ 1, 1, n, HD });
        var picks: ?Array = null;
        if (n > topk) {
            var ids: [topk]u32 = undefined;
            for (&ids, 0..) |*id, j| id.* = @intCast((j * 37 + i) % @as(usize, @intCast(n)));
            picks = try sc.keep(mlx.mlx_array_new_data(&ids, &.{ 1, topk }, 2, .uint32));
        }
        users[i] = .{ .keys = keys, .values = values, .picks = picks };
        var k = try sc.slice(keys, 3, 0, HD);
        var v = values;
        if (picks) |p| {
            const flat = try sc.reshape(p, &.{topk});
            var kr = mlx.mlx_array_new();
            k = try sc.res(mlx.mlx_take_axis(&kr, k, flat, 2, sc.s), &kr);
            var vr = mlx.mlx_array_new();
            v = try sc.res(mlx.mlx_take_axis(&vr, v, flat, 2, sc.s), &vr);
        }
        const at: c_int = @intCast(i);
        const q_i = try sc.transpose(try sc.reshape(try sc.slice(q, 0, at, at + 1), &.{ 1, 1, heads, HD }), &.{ 0, 2, 1, 3 });
        var r = mlx.mlx_array_new();
        const none: Array = .{ .ctx = null };
        want[i] = try sc.reshape(try sc.res(mlx.mlx_fast_scaled_dot_product_attention(&r, q_i, k, v, scale, "", none, none, false, sc.s), &r), &.{ 1, 1, heads * HD });
    }
    const same = @import("mlx_serve").mlx_ops.expectBitEqual;
    for ([_][2]usize{ .{ 0, 1 }, .{ 1, 3 }, .{ 3, 6 }, .{ 2, 6 }, .{ 0, 8 }, .{ 3, 10 }, .{ 0, 10 } }) |span| {
        const from: c_int = @intCast(span[0]);
        const to: c_int = @intCast(span[1]);
        const got = try attend(&sc, try sc.slice(q, 0, from, to), users[span[0]..span[1]], topk, scale);
        try same(got, try sc.concat(want[span[0]..span[1]], 0));
    }
}

test "nemochonk decode rows: a draft check's rows are the rows decoded one at a time" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const width = 32 * HD;
    const topk = 128;
    const rows = 3;
    const lens = [_]c_int{ 40, 1500, 300 };
    const q = try randomBf16(&sc, 3, &.{ lens.len, rows, width });
    var users: [lens.len]User = undefined;
    for (lens, &users, 0..) |n, *u, i| {
        u.* = .{ .keys = try randomBf16(&sc, 10 + i, &.{ 1, 1, n, HD }), .values = try randomBf16(&sc, 20 + i, &.{ 1, 1, n, HD }), .picks = null };
        if (n > topk) {
            var ids: [rows * topk]u32 = undefined;
            for (&ids, 0..) |*id, j| id.* = @intCast((j * 7 + i) % @as(usize, @intCast(n)));
            u.picks = try sc.keep(mlx.mlx_array_new_data(&ids, &.{ rows, topk }, 2, .uint32));
        }
    }
    const got = try attend(&sc, q, &users, topk, 1.0 / 16.0);
    const same = @import("mlx_serve").mlx_ops.expectBitEqual;
    for (0..rows) |r| {
        const at: c_int = @intCast(r);
        var alone: [lens.len]User = undefined;
        for (lens, users, &alone) |n, u, *one| one.* = .{
            .keys = try sc.slice(u.keys, 2, 0, n - rows + 1 + at),
            .values = try sc.slice(u.values, 2, 0, n - rows + 1 + at),
            .picks = if (u.picks) |p| try sc.slice(p, 0, at, at + 1) else null,
        };
        try same(try sc.slice(got, 1, at, at + 1), try attend(&sc, try sc.slice(q, 1, at, at + 1), &alone, topk, 1.0 / 16.0));
    }
}

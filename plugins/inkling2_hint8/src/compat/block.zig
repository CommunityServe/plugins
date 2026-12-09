const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const abi = kit.abi.plugin;
const row_exact = @import("row_exact.zig");

pub const Array = ops.Array;
pub const Graph = ops.Graph;
pub const Mode = abi.Mode;
pub const Kind = enum { embed, norm, mixer, mlp, seam, head };

pub const Shared = struct {
    eps: f32,
    eps_arr: Array,
    post_eps: f32,
    post_eps_arr: Array,

    pub fn init(eps: f32, post_eps: f32) Shared {
        return .{
            .eps = eps,
            .eps_arr = mlx.mlx_array_new_float(eps),
            .post_eps = post_eps,
            .post_eps_arr = mlx.mlx_array_new_float(post_eps),
        };
    }

    pub fn deinit(self: *Shared) void {
        _ = mlx.mlx_array_free(self.eps_arr);
        _ = mlx.mlx_array_free(self.post_eps_arr);
    }
};

pub const Memo = struct {
    g: *Graph,
    keys: [cap]Key = undefined,
    vals: [cap]Array = undefined,
    n: usize = 0,

    const cap = 16;
    pub const What = enum(u8) { band, decode_mask, angles, cast };
    pub const Key = struct { what: What, n: [7]i64 = @splat(0) };
};

pub const Tree = struct { table: Array, attn: kit.blocks.attention.row_attn.Tree };

pub const Ctx = struct {
    g: *Graph,
    mode: Mode,
    rows: c_int,
    slots: c_int = 1,
    positions: []const u32,
    caches: []const abi.Handle = &.{},
    cache_ops: ?*const abi.CacheOps = null,
    layer: u32 = 0,
    shared: *const Shared,
    mask: Array = .{},
    mask_add: Array = .{},
    mrope: ?[2]Array = null,
    capture_spec: bool = false,
    memo: ?*Memo = null,
    row_exact: row_exact.Lane = .off,
    offload: ?*const abi.Offload = null,
    tree: ?Tree = null,

    pub fn stream(c: *const Ctx) ops.Stream {
        return c.g.s;
    }
    pub fn offset(c: *const Ctx) u32 {
        return c.positions[0];
    }
    pub fn wide(c: *const Ctx) bool {
        return c.rows > 1;
    }
    pub fn cache(c: *const Ctx) abi.Handle {
        return c.caches[0];
    }
    pub fn cacheOps(c: *const Ctx) !*const abi.CacheOps {
        return c.cache_ops orelse error.NoCacheOps;
    }
    pub fn recall(c: *const Ctx, key: Memo.Key) ?Array {
        const m = c.memo orelse return null;
        for (m.keys[0..m.n], m.vals[0..m.n]) |k, v| if (std.meta.eql(k, key)) return v;
        return null;
    }
    pub fn remember(c: *const Ctx, key: Memo.Key, x: Array) !Array {
        const m = c.memo orelse return x;
        if (m.n == Memo.cap) return x;
        const kept = try m.g.keep(x);
        m.keys[m.n] = key;
        m.vals[m.n] = kept;
        m.n += 1;
        return kept;
    }
    pub fn castOnce(c: *const Ctx, x: Array, dt: ops.Dtype) !Array {
        const key: Memo.Key = .{ .what = .cast, .n = .{ @intCast(@intFromPtr(x.ctx)), @intFromEnum(dt), 0, 0, 0, 0, 0 } };
        if (c.recall(key)) |m| return m;
        return c.remember(key, try c.g.astype(x, dt));
    }
};

pub const Mid = struct { h: Array, normed: Array };
pub const End = struct { h: Array, normed: ?Array = null };

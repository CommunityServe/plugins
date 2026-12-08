//! Per-layer recurrent state across slots, matching `sdk/bases/blocks/state.zig` for `compat/block.zig`.

const kit = @import("mlx_serve");
const ops = kit.mlx_ops;
const abi = kit.abi.plugin;
const block = @import("block.zig");

const Array = ops.Array;
const Ctx = block.Ctx;

pub fn get(c: *const Ctx, slot: abi.StateSlot) !?Array {
    const o = try c.cacheOps();
    if (c.caches.len == 1) {
        const a = o.state(c.caches[0], c.layer, slot);
        return if (a.ctx == null) null else try c.g.keep(.{ .ctx = a.ctx });
    }
    const rows = o.state_rows(c.caches.ptr, @intCast(c.caches.len), c.layer, slot, .{ .ctx = c.stream().ctx });
    if (rows.ctx != null) return try c.g.adopt(.{ .ctx = rows.ctx });
    for (c.caches) |h| if (o.state(h, c.layer, slot).ctx != null) return error.BatchedStateUnready;
    return null;
}

pub fn put(c: *const Ctx, slot: abi.StateSlot, value: Array) !void {
    const o = try c.cacheOps();
    if (c.caches.len == 1) return ok(o.set_state(c.caches[0], c.layer, slot, .{ .ctx = value.ctx }));
    return ok(o.set_state_rows(c.caches.ptr, @intCast(c.caches.len), c.layer, slot, .{ .ctx = value.ctx }, .{ .ctx = c.stream().ctx }));
}

fn ok(v: abi.Verdict) !void {
    if (!v.isOk()) return error.CacheOpFailed;
}

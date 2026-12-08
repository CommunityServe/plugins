const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const block = @import("block.zig");
const DenseKVView = kit.blocks.attention.kv_view.DenseKVView;

const Array = block.Array;
const Ctx = block.Ctx;

fn ok(v: abi.Verdict) !void {
    if (!v.isOk()) return error.CacheOpFailed;
}

fn ab(a: Array) abi.Array {
    return .{ .ctx = a.ctx };
}

fn mx(a: abi.Array) Array {
    return .{ .ctx = a.ctx };
}

pub fn append(c: *const Ctx, k: Array, v: Array, keep: u32) !abi.KvView {
    const o = try c.cacheOps();
    var out: abi.KvView = .{};
    try ok(o.append(c.cache(), c.layer, ab(k), ab(v), keep, .{ .ctx = c.stream().ctx }, &out));
    return out;
}

pub fn appendSliding(c: *const Ctx, cache: abi.Handle, k: Array, v: Array, keep: u32, window: u32, ring: u32) !abi.KvView {
    const o = try c.cacheOps();
    const s: abi.Stream = .{ .ctx = c.stream().ctx };
    var out: abi.KvView = .{};
    if (ring > 0)
        try ok(o.append_ring(cache, c.layer, ab(k), ab(v), keep, window, ring, s, &out))
    else
        try ok(o.append(cache, c.layer, ab(k), ab(v), keep, s, &out));
    return out;
}

pub fn view(c: *const Ctx, cache: abi.Handle, layer: u32) !abi.KvView {
    const o = try c.cacheOps();
    var out: abi.KvView = .{};
    try ok(o.view(cache, layer, .{ .ctx = c.stream().ctx }, &out));
    return out;
}

pub fn appendRows(c: *const Ctx, k: Array, v: Array, keep: u32) !void {
    const o = try c.cacheOps();
    try ok(o.append_rows(c.caches.ptr, @intCast(c.caches.len), c.layer, ab(k), ab(v), keep, .{ .ctx = c.stream().ctx }));
}

pub fn release(c: *const Ctx, v: *abi.KvView) void {
    if (c.cache_ops) |o| o.release(v);
}

pub fn dense(v: abi.KvView) DenseKVView {
    return .{
        .k = mx(v.k),
        .v = mx(v.v),
        .owned = false,
        .k_triple_q = mx(v.k_q),
        .k_triple_scales = mx(v.k_scales),
        .k_triple_biases = mx(v.k_biases),
        .v_triple_q = mx(v.v_q),
        .v_triple_scales = mx(v.v_scales),
        .v_triple_biases = mx(v.v_biases),
        .has_quant_triple = v.bits != 0,
        .bits = v.bits,
        .group_size = v.group_size,
        .kv_cap = @intCast(v.capacity),
    };
}

pub fn state(c: *const Ctx, slot: abi.StateSlot) !?Array {
    const o = try c.cacheOps();
    const a = o.state(c.cache(), c.layer, slot);
    return if (a.ctx == null) null else mx(a);
}

pub fn setState(c: *const Ctx, slot: abi.StateSlot, value: Array) !void {
    const o = try c.cacheOps();
    try ok(o.set_state(c.cache(), c.layer, slot, ab(value)));
}

pub fn own(c: *const Ctx, x: ?Array) !?Array {
    return if (x) |a| try c.g.adopt(a) else null;
}

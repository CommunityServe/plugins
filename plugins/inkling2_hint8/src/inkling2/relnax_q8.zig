//! In-register Hadamard H_128 + per-row Q / per-32-key K INT8 quantization for `relative_attention_nax_q8.metal`.
//! Rotates Q `[1, HQ, L, 128]` and K `[1, HKV, S, 128]` by the same orthogonal H_128 (`splitmix64` signs + radix-2
//! FWHT * rsqrt(128)) before symmetric INT8 quantization so `(H_128 q) . (H_128 k) = q . k` without channel outliers.

const std = @import("std");
const c = @import("mlx_c");
const mlx = @import("mlx_serve").mlx;
const ops = @import("mlx_serve").mlx_ops;
const turbonax = @import("turbonax");
const kernels = @import("kernels.zig");

const Graph = ops.Graph;
const Array = ops.Array;

pub const head_dim: c_int = 128;
pub const k_block: c_int = 32;
pub const q_nsg_default: c_int = 4;
pub const k_nsg_default: c_int = 4;
pub const v_nsg_default: c_int = 4;
pub const v_col_groups: c_int = 8;
pub const long_ctx_threshold: c_int = 65536;

/// Resolves `RELNAX_GRID` (`0..15`) for a launch with `window` (`0` = global) and total `keys`:
/// `9` dispatches one kv_head across the grid before moving on; `10` selects `9` for long global reads else `5`;
/// `11` selects `1` for long global reads else `5`; `12`/`13` pack all GQA heads of a kv_head per TG (`BQ=32`/`16`);
/// `14`/`15` select `12`/`13` for long global reads else `6`.
pub fn resolveGridOrd(raw: c_int, window: c_int, keys: c_int) c_int {
    return switch (raw) {
        10 => if (window == 0 and keys >= long_ctx_threshold) 9 else 5,
        11 => if (window == 0 and keys >= long_ctx_threshold) 1 else 5,
        14 => if (window == 0 and keys >= long_ctx_threshold) 12 else 6,
        15 => if (window == 0 and keys >= long_ctx_threshold) 13 else 6,
        else => raw,
    };
}

/// Resolves Q-tile row height (`BQ`) from `RELNAX_LONG_BQ` (`0` = 64, `1` = 128 when `s >= 128`,
/// `2` = 128 on long global reads with `keys >= 65536` and `s >= 128`).
pub fn resolveBq(mode: i32, s: c_int, keys: c_int, window: c_int) c_int {
    return switch (mode) {
        1 => if (s >= 128) 128 else 64,
        2 => if (window == 0 and keys >= long_ctx_threshold and s >= 128) 128 else 64,
        else => 64,
    };
}

const registry = @import("../../config.zig").registry;
const load_plan = @import("load_plan.zig");

/// RELNAX_KCACHE's store: a global layer's int8 keys kept across one slot's prompt chunks, in the serving load
/// (`Loaded.kstore`), keyed by the slot's cache handle and its sequence epoch (`load_plan.SlotStore`).
pub const KStore = load_plan.SlotStore(Array, freeArray);

fn freeArray(a: Array) void {
    if (a.ctx != null) _ = mlx.mlx_array_free(a);
}

/// The serving load's key store for the running forward: set by the engine's forward when RELNAX_KCACHE is planned,
/// null elsewhere.
pub threadlocal var active_kstore: ?*KStore = null;

/// The slot (its cache handle) and the global visit whose keys the running read may keep: set by the attention site
/// around one read of one slot, null elsewhere.
pub const KAt = struct { cache: usize, visit: u32 };
pub threadlocal var kcache_at: ?KAt = null;

fn retained(a: Array) !Array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_set(&out, a));
    return out;
}

/// The keys `k` `[1, kv_heads, keys, 128]` quantized by `rotq_kernel` (codes and per-32-key scales): through the key
/// store where RELNAX_KCACHE serves this read (a global layer, one slot, chunks on 32-key blocks): the earlier chunks'
/// codes and scales the store kept for this sequence, then only the new `s` keys quantized, concatenated. A block's
/// codes and scale depend on its own 32 keys alone, so the result is the full quantize's bits. The result is kept for
/// the next chunk when `keys` ends on a block.
/// The key store's kind of an entry: the quantizer launch that wrote its keys (rotation and SIMD-group count), so an
/// entry serves only the launch that would write the same keys.
pub fn keyKind(no_rot: c_int, k_nsg: c_int) u32 {
    return @as(u32, @intCast(no_rot)) | (@as(u32, @intCast(k_nsg)) << 8);
}

/// Geometric capacity aligned to `k_block` (at least 4096 keys) so `SlotStore` buffers grow `O(log N)` times.
fn nextCap(keys: c_int) c_int {
    const aligned = kBlocks(keys) * k_block;
    const min_cap: c_int = 4096;
    if (aligned <= min_cap) return min_cap;
    const u: u32 = @intCast(aligned);
    const pow2: u32 = std.math.ceilPowerOfTwo(u32, u) catch return aligned;
    return @intCast(pow2);
}

pub fn quantizedKeys(g: *Graph, k: Array, kv_heads: c_int, keys: c_int, s: c_int, window: c_int, no_rot: c_int, k_nsg: c_int) ![2]Array {
    const k_tg: c_int = 32 * k_nsg;
    const store = active_kstore;
    const at = kcache_at;
    const use = store != null and at != null and window == 0;
    const kind = keyKind(no_rot, k_nsg);
    var store_kq: Array = .{};
    var store_ks: Array = .{};
    const pair: [2]Array = blk: {
        if (use and keys > s and @rem(keys - s, k_block) == 0) {
            const prev_keys = keys - s;
            if (store.?.find(at.?.cache, at.?.visit, prev_keys, kind)) |e| {
                const prev_kq = try g.adopt(try retained(e.a));
                const prev_ks = try g.adopt(try retained(e.b));
                const prev_cap = ops.shape(prev_kq)[2];
                const k_new = try g.sliceAxis(k, 2, prev_keys, keys);
                const nk_new = kBlocks(s);
                const fresh = try kernels.launchGrid(g, &rotq_kernel, &.{k_new}, 2, .{
                    .{ .shape = &.{ 1, kv_heads, s, head_dim }, .dtype = .int8 },
                    .{ .shape = &.{kScaleLen(kv_heads, s)}, .dtype = .float32 },
                }, .{ nk_new * k_tg, kv_heads, 1 }, .{ k_tg, 1, 1 }, &.{
                    .{ "T", .{ .dtype = ops.dtype(k) } },
                    .{ "IS_K", .{ .int = 1 } },
                    .{ "NSG", .{ .int = k_nsg } },
                    .{ "NO_ROT", .{ .int = no_rot } },
                });
                const prev_nk = kBlocks(prev_keys);
                const cur_nk = kBlocks(keys);
                const fresh_ks = try g.reshape(fresh[1], &.{ kv_heads, nk_new });
                const cap: c_int = if (prev_cap >= keys) prev_cap else @max(prev_cap * 2, nextCap(keys));
                const next_kq, const next_ks = if (prev_cap >= keys) .{
                    try g.sliceUpdate(prev_kq, fresh[0], &.{ 0, 0, prev_keys, 0 }, &.{ 1, kv_heads, keys, head_dim }),
                    try g.sliceUpdate(prev_ks, fresh_ks, &.{ 0, prev_nk }, &.{ kv_heads, cur_nk }),
                } else blk_grow: {
                    var grown_kq = try g.sliceUpdate(
                        try g.zeros(&.{ 1, kv_heads, cap, head_dim }, .int8),
                        try g.sliceAxis(prev_kq, 2, 0, prev_keys),
                        &.{ 0, 0, 0, 0 },
                        &.{ 1, kv_heads, prev_keys, head_dim },
                    );
                    grown_kq = try g.sliceUpdate(grown_kq, fresh[0], &.{ 0, 0, prev_keys, 0 }, &.{ 1, kv_heads, keys, head_dim });
                    var grown_ks = try g.sliceUpdate(
                        try g.zeros(&.{ kv_heads, kBlocks(cap) }, .float32),
                        try g.sliceAxis(prev_ks, 1, 0, prev_nk),
                        &.{ 0, 0 },
                        &.{ kv_heads, prev_nk },
                    );
                    grown_ks = try g.sliceUpdate(grown_ks, fresh_ks, &.{ 0, prev_nk }, &.{ kv_heads, cur_nk });
                    break :blk_grow .{ grown_kq, grown_ks };
                };
                store_kq = next_kq;
                store_ks = next_ks;
                registry.componentServed(.RELNAX_KCACHE);
                const out_kq = if (cap == keys) next_kq else try g.sliceAxis(next_kq, 2, 0, keys);
                const out_ks = try g.reshape(if (cap == keys) next_ks else try g.sliceAxis(next_ks, 1, 0, cur_nk), &.{kScaleLen(kv_heads, keys)});
                break :blk .{ out_kq, out_ks };
            }
        }
        const fresh = try kernels.launchGrid(g, &rotq_kernel, &.{k}, 2, .{
            .{ .shape = &.{ 1, kv_heads, keys, head_dim }, .dtype = .int8 },
            .{ .shape = &.{kScaleLen(kv_heads, keys)}, .dtype = .float32 },
        }, .{ kBlocks(keys) * k_tg, kv_heads, 1 }, .{ k_tg, 1, 1 }, &.{
            .{ "T", .{ .dtype = ops.dtype(k) } },
            .{ "IS_K", .{ .int = 1 } },
            .{ "NSG", .{ .int = k_nsg } },
            .{ "NO_ROT", .{ .int = no_rot } },
        });
        if (use and @rem(keys, k_block) == 0) {
            const cap = nextCap(keys);
            const cur_nk = kBlocks(keys);
            const fresh_ks = try g.reshape(fresh[1], &.{ kv_heads, cur_nk });
            if (cap == keys) {
                store_kq = fresh[0];
                store_ks = fresh_ks;
            } else {
                store_kq = try g.sliceUpdate(try g.zeros(&.{ 1, kv_heads, cap, head_dim }, .int8), fresh[0], &.{ 0, 0, 0, 0 }, &.{ 1, kv_heads, keys, head_dim });
                store_ks = try g.sliceUpdate(try g.zeros(&.{ kv_heads, kBlocks(cap) }, .float32), fresh_ks, &.{ 0, 0 }, &.{ kv_heads, cur_nk });
            }
        }
        break :blk fresh;
    };
    if (use and @rem(keys, k_block) == 0) {
        const bytes: u64 = @as(u64, @intCast(kv_heads)) * @as(u64, @intCast(keys)) * head_dim + @as(u64, @intCast(kScaleLen(kv_heads, keys))) * 4;
        const a = try retained(store_kq);
        const b = retained(store_ks) catch |e| {
            freeArray(a);
            return e;
        };
        if (!store.?.put(at.?.cache, at.?.visit, keys, kind, a, b, bytes)) registry.componentRefused(.RELNAX_KCACHE, "the slot has no sequence yet, or the keys pass the plan's price");
    }
    return pair;
}

/// SlotStore kind for cached INT8 values quantized by `rotq_kernel` (`IS_K=2` or `3`), distinct from `keyKind`.
pub fn valKind(v_nsg: c_int, v_rot: bool) u32 {
    const base: u32 = if (v_rot) 0x20000 else 0x10000;
    return base | (@as(u32, @intCast(v_nsg)) << 8);
}

/// The values `v` `[1, kv_heads, keys, 128]` quantized by `rotq_kernel` (`IS_K=3` with H_128 when `v_rot` for
/// `RELNAX_PV_Q8_FAST`, else `IS_K=2`): reuses earlier chunk blocks from `SlotStore` under `RELNAX_VCACHE`.
pub fn quantizedValues(g: *Graph, v: Array, kv_heads: c_int, keys: c_int, s: c_int, window: c_int, pv: PvLever, v_rot: bool) ![2]Array {
    const v_tg: c_int = 32 * v_nsg_default;
    const is_k: c_int = if (v_rot) 3 else 2;
    const store = active_kstore;
    const at = kcache_at;
    const use = v_rot and store != null and at != null and window == 0 and registry.planned(.RELNAX_VCACHE) != 0;
    const kind = valKind(v_nsg_default, v_rot);
    const pair: [2]Array = blk: {
        if (use and keys > s and @rem(keys - s, k_block) == 0) {
            const prev_keys = keys - s;
            if (store.?.find(at.?.cache, at.?.visit, prev_keys, kind)) |e| {
                const prev_vq = try g.adopt(try retained(e.a));
                const prev_vs = try g.adopt(try retained(e.b));
                const v_new = try g.sliceAxis(v, 2, prev_keys, keys);
                const nk_new = kBlocks(s);
                const fresh = try kernels.launchGrid(g, &rotq_kernel, &.{v_new}, 2, .{
                    .{ .shape = &.{ 1, kv_heads, s, head_dim }, .dtype = .int8 },
                    .{ .shape = &.{vScaleLen(kv_heads, s)}, .dtype = .float32 },
                }, .{ nk_new * v_tg, kv_heads, 1 }, .{ v_tg, 1, 1 }, &.{
                    .{ "T", .{ .dtype = ops.dtype(v) } },
                    .{ "IS_K", kernels.TArg.by(pv, .{ .int = is_k }) },
                    .{ "NSG", .{ .int = v_nsg_default } },
                    .{ "NO_ROT", .{ .int = 0 } },
                });
                registry.componentServed(.RELNAX_VCACHE);
                break :blk .{
                    try g.concat(&.{ prev_vq, fresh[0] }, 2),
                    try g.reshape(try g.concat(&.{
                        try g.reshape(prev_vs, &.{ kv_heads, kBlocks(prev_keys) * 8 }),
                        try g.reshape(fresh[1], &.{ kv_heads, nk_new * 8 }),
                    }, 1), &.{vScaleLen(kv_heads, keys)}),
                };
            }
        }
        break :blk try kernels.launchGrid(g, &rotq_kernel, &.{v}, 2, .{
            .{ .shape = &.{ 1, kv_heads, keys, head_dim }, .dtype = .int8 },
            .{ .shape = &.{vScaleLen(kv_heads, keys)}, .dtype = .float32 },
        }, .{ kBlocks(keys) * v_tg, kv_heads, 1 }, .{ v_tg, 1, 1 }, &.{
            .{ "T", .{ .dtype = ops.dtype(v) } },
            .{ "IS_K", kernels.TArg.by(pv, .{ .int = is_k }) },
            .{ "NSG", .{ .int = v_nsg_default } },
            .{ "NO_ROT", .{ .int = 0 } },
        });
    };
    if (use and @rem(keys, k_block) == 0) {
        const bytes: u64 = @as(u64, @intCast(kv_heads)) * @as(u64, @intCast(keys)) * head_dim + @as(u64, @intCast(vScaleLen(kv_heads, keys))) * 4;
        const a = try retained(pair[0]);
        const b = retained(pair[1]) catch |e| {
            freeArray(a);
            return e;
        };
        if (!store.?.put(at.?.cache, at.?.visit, keys, kind, a, b, bytes)) registry.componentRefused(.RELNAX_VCACHE, "the slot has no sequence yet, or the values pass the plan's price");
    }
    return pair;
}

// Threadgroup grid order for `relative_attention_nax_q8.metal`, `0..15` (RELNAX_GRID, taken in `runModeWithPreQ`).
// `runModeWithPreQ` sizes the grid for each value and the kernel's `GRID_ORD` maps tiles to heads for each value:
// 0 = x q tile, y head; 1 = x head in the GQA group, y q tile (reversed), z kv head; 2 = x head, y q tile
// (reversed); 3 = the grid of 0 with the q tiles reversed; 4 = x head, y q tile; 5..8 = x (head in the GQA group,
// q tile in a strip of 4, 8, 64 or 128), y kv head, z strip, q tiles reversed; 9 = x (head in the GQA group, q tile in a
// strip of 16), y strip, z kv head, q tiles reversed; 12 and 13 = x q tile in a strip of 8, y kv head, z strip, every GQA
// head of the kv head in one threadgroup (BQ 32 or 16); 10, 11, 14 and 15 resolve to another order (`resolveGridOrd`).

pub const flag_pair_k_q8: u8 = 8;
/// The interior-tile phase-3 loops (`INTERIOR_FAST`): the tiles with no window or causal edge run without the masks.
pub const flag_interior_fast: u8 = 32;
pub const flag_pair_k_pv: u8 = 64;

pub const Q8OptFlags = struct {
    pair_k_opt: bool = false,
    interior_fast: bool = false,
};

/// The opt bits a RELNAX_Q8 value past 24 carries (the registry accepts 31 = mode 23 with PAIR_K, 54 = mode 22 with
/// INTERIOR_FAST, 62 = mode 22 with both; mode 22's P*V accumulate has no threadgroup barrier, which INTERIOR_FAST needs).
pub fn relnaxQ8OptBits(v: u32) Q8OptFlags {
    if (v <= 24) return .{};
    return .{
        .pair_k_opt = (v & (flag_pair_k_q8 | flag_pair_k_pv)) != 0,
        .interior_fast = (v & flag_interior_fast) != 0,
    };
}

/// RELNAX_Q8's handle, as the dispatch site that took the row hands it to `runModeWithPreQ` (null: a test's call).
pub const Q8Lever = @TypeOf(registry.take(.RELNAX_Q8));
/// RELNAX_PV's handle, where its value chose the P*V mode (null: the RELNAX_Q8 mode fixes it).
pub const PvLever = @TypeOf(registry.take(.RELNAX_PV));

pub const rotq_kernel: kernels.Kernel = .{ .int8_rows = .{ .bit_test = "gpu-h8: int8 binding: relnax_q8 rotq's Q, K and V codes and scales are turbonax.quantizeI8 at I8-H128-RF and I8-R0-RF" }, .slot = kernels.kernelSlot("relnax_q8.rotq_kernel"), .origin = .plugin, .rows = &.{.RELNAX_Q8},
    .name = "msv_inkling2_relnax_q8_rotq",
    .ins = &.{"x"},
    .outs = &.{ "q", "scales" },
    .source = @embedFile("../../kernels/relnax_q8_rotq.metal"),
    .contiguous = false,
};

/// Number of 32-key quantization blocks along `keys`.
pub fn kBlocks(keys: c_int) c_int {
    return @divTrunc(keys + k_block - 1, k_block);
}

/// 1D length of per-row `q_scale` (`[HQ * L]`).
pub fn qScaleLen(heads: c_int, seq_len: c_int) c_int {
    return heads * seq_len;
}

/// 1D length of per-32-key `k_scale` (`[HKV * ceil(S / 32)]`).
pub fn kScaleLen(kv_heads: c_int, keys: c_int) c_int {
    return kv_heads * kBlocks(keys);
}

/// 1D length of per-(32-key, 16-col) `v_scale` (`[HKV * ceil(S / 32) * 8]`).
pub fn vScaleLen(kv_heads: c_int, keys: c_int) c_int {
    return kv_heads * kBlocks(keys) * v_col_groups;
}

/// Matches `relative_attention_nax_q8.metal`'s runtime `per_row_q` detection for `L >= 2`.
pub fn isPerRowQ(q_scale_len: c_int, heads: c_int, seq_len: c_int) bool {
    return q_scale_len == heads * seq_len;
}

/// Exact bit-for-bit `splitmix64` sign matching `relnax_q8_rotq.metal`.
pub fn splitmixSign(col: u32) f32 {
    var z: u64 = @as(u64, col) + 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z = z ^ (z >> 31);
    return if ((z & 1) == 0) 1.0 else -1.0;
}

/// Orthogonal H_128 reference transform matching `relnax_q8_rotq.metal`.
pub fn fwht128(vec: *[128]f32) void {
    for (0..128) |idx| {
        vec[idx] *= splitmixSign(@intCast(idx));
    }
    var stride: usize = 1;
    while (stride < 128) : (stride <<= 1) {
        var base: usize = 0;
        while (base < 128) : (base += stride * 2) {
            for (0..stride) |off| {
                const a = vec[base + off];
                const b = vec[base + off + stride];
                vec[base + off] = a + b;
                vec[base + off + stride] = a - b;
            }
        }
    }
    const inv_h: f32 = 1.0 / @sqrt(128.0);
    for (vec) |*elem| elem.* *= inv_h;
}

/// Fused optional H_128 + per-row Q / per-32 K INT8 quantization followed by `relative_attention_nax_q8.metal`
/// (`pv_mode`: 0 = f32 Stile * bf16 V, 1 = bf16 Ptile * bf16 V, 2 = per-row q8 Ptile * per-(32k, 16d) q8 V,
/// 3 = bf16 Ptile + NO_PV_BAR, 4 = bf16 Ptile + PAIR_K, 5 = bf16 Ptile + PAIR_K + NO_PV_BAR;
/// `use_rot`: true applies H_128, false skips rotation via `NO_ROT=1`).
pub fn runMode(
    g: *Graph,
    heads: c_int,
    kv_heads: c_int,
    q: Array,
    k: Array,
    v: Array,
    states: Array,
    relp: Array,
    sinks: Array,
    window: c_int,
    s: c_int,
    keys: c_int,
    r: c_int,
    scale: f32,
    hold_q: c_int,
    pv_mode: u8,
    use_rot: bool,
) !?Array {
    return runModeWithPreQ(g, heads, kv_heads, q, .{}, k, v, states, relp, sinks, window, s, keys, r, scale, hold_q, pv_mode, use_rot, null, null);
}

pub fn runModeWithPreQ(
    g: *Graph,
    heads: c_int,
    kv_heads: c_int,
    q: Array,
    pre_q_scale: Array,
    k: Array,
    v: Array,
    states: Array,
    relp: Array,
    sinks: Array,
    window: c_int,
    s: c_int,
    keys: c_int,
    r: c_int,
    scale: f32,
    hold_q: c_int,
    pv_mode: u8,
    use_rot: bool,
    /// RELNAX_Q8's handle from the dispatch site: its value's opt bits (31: PAIR_K) shape the attention launch.
    q8: Q8Lever,
    /// RELNAX_PV's handle where its value chose `pv_mode` (2: the int8 V quantize is its launch).
    pv: PvLever,
) !?Array {
    const base_pv: u8 = pv_mode & 0x1F;
    if (base_pv > 12) return null;
    if (heads < 1 or kv_heads < 1 or @rem(heads, kv_heads) != 0 or s < 2 or keys < 1) return null;
    const q_sh = ops.shape(q);
    const k_sh = ops.shape(k);
    const v_sh = ops.shape(v);
    const st_sh = ops.shape(states);
    if (q_sh.len != 4 or k_sh.len != 4 or v_sh.len != 4 or st_sh.len != 4) return null;
    const has_pre_q = pre_q_scale.ctx != null and !use_rot and ops.dtype(q) == .int8;
    const q_logical_dt = if (has_pre_q) ops.dtype(k) else ops.dtype(q);
    if (!kernels.relnaxTakes(q_logical_dt, ops.dtype(k), ops.dtype(v), ops.dtype(states), q_sh[3], st_sh[3]) or ops.dtype(relp) != .bfloat16) return null;
    if (q_sh[0] != 1 or k_sh[0] != 1 or v_sh[0] != 1 or q_sh[1] != heads or k_sh[1] != kv_heads or v_sh[1] != kv_heads or q_sh[2] != s or k_sh[2] != keys or v_sh[2] != keys or q_sh[3] != head_dim or k_sh[3] != head_dim or v_sh[3] != head_dim) return null;
    if (has_pre_q and (ops.dtype(pre_q_scale) != .float32 or ops.shape(pre_q_scale).len != 1 or ops.shape(pre_q_scale)[0] != qScaleLen(heads, s))) return null;

    const no_rot: c_int = @intFromBool(!use_rot);
    const q_pair = if (has_pre_q) [2]Array{ q, pre_q_scale } else blk_qp: {
        const q_tg: c_int = 32 * q_nsg_default;
        const q_grid_x: c_int = @divTrunc(s + q_nsg_default - 1, q_nsg_default) * q_tg;
        break :blk_qp try kernels.launchGrid(g, &rotq_kernel, &.{q}, 2, .{
            .{ .shape = &.{ 1, heads, s, head_dim }, .dtype = .int8 },
            .{ .shape = &.{qScaleLen(heads, s)}, .dtype = .float32 },
        }, .{ q_grid_x, heads, 1 }, .{ q_tg, 1, 1 }, &.{
            .{ "T", .{ .dtype = ops.dtype(q) } },
            .{ "IS_K", .{ .int = 0 } },
            .{ "NSG", .{ .int = q_nsg_default } },
            .{ "NO_ROT", .{ .int = no_rot } },
        });
    };

    const opt_flags = if (q8) |lv| relnaxQ8OptBits(lv.u()) else Q8OptFlags{};
    const pair_k_opt: c_int = @intFromBool(opt_flags.pair_k_opt or (pv_mode & flag_pair_k_pv) != 0);
    // INTERIOR_FAST runs three phase-3 loops with per-SIMD-group bounds, so only the P*V modes whose accumulate has no
    // threadgroup barrier (NO_PV_BAR: 3, 5, 6, 7, 9, 10, 11) take it; with PAIR_K it also trims the P tile.
    const has_no_pv_bar = (base_pv == 3 or base_pv == 5 or base_pv == 6 or base_pv == 7 or base_pv == 9 or base_pv == 10 or base_pv == 11 or base_pv == 12);
    const interior_fast: c_int = @intFromBool(has_no_pv_bar and (opt_flags.interior_fast or (pv_mode & flag_interior_fast) != 0));
    const trim_ptile: c_int = if (interior_fast != 0 and pair_k_opt != 0) 1 else 0;
    const k_nsg: c_int = if (!use_rot and interior_fast != 0) 8 else k_nsg_default;
    const k_pair = try quantizedKeys(g, k, kv_heads, keys, s, window, no_rot, k_nsg);

    // The grid order and Q-tile height (exact class: scheduling) on the launch's rows; template args record them served.
    const grid_lv = registry.take(.RELNAX_GRID);
    const raw_grid_ord: c_int = resolveGridOrd(if (grid_lv) |lv| lv.v else 0, window, keys);
    const gqa: c_int = @divExact(heads, kv_heads);
    const grid_ord: c_int = switch (raw_grid_ord) {
        12 => if (gqa * 2 <= 8) 12 else 6,
        13 => if (gqa <= 8) 13 else 6,
        else => raw_grid_ord,
    };
    const bq_lv = registry.take(.RELNAX_LONG_BQ);
    const bq: c_int = switch (grid_ord) {
        12 => 32,
        13 => 16,
        else => resolveBq(if (bq_lv) |lv| lv.v else 0, s, keys, window),
    };
    const tg_x: c_int = switch (grid_ord) {
        12 => gqa * 2 * 32,
        13 => gqa * 32,
        else => @divExact(bq, 16) * 32,
    };
    const TArgEntry = @typeInfo(kernels.TArgs).pointer.child;
    const targs = [_]TArgEntry{
        .{ "T", .{ .dtype = .bfloat16 } },             .{ "D", .{ .int = head_dim } },
        .{ "HQ", .{ .int = heads } },                  .{ "HKV", .{ .int = kv_heads } },
        .{ "R", .{ .int = r } },                       .{ "WINDOW", .{ .int = window } },
        .{ "ALIGN_Q", .{ .flag = @rem(s, bq) == 0 } }, .{ "ALIGN_K", .{ .flag = @rem(keys, 32) == 0 } },
        .{ "RP", .{ .int = ops.shape(relp)[1] } },     .{ "PADL", .{ .int = kernels.relp_before } },
        .{ "HOLD_Q", .{ .int = hold_q } },             .{ "GRID_ORD", kernels.TArg.by(grid_lv, .{ .int = grid_ord }) },
        .{ "BQ", kernels.TArg.by(bq_lv, .{ .int = bq }) }, .{ "PAIR_K_OPT", kernels.TArg.by(if (opt_flags.pair_k_opt) q8 else null, .{ .int = pair_k_opt }) },
    };
    // The interior-tile loops (RELNAX_Q8 54, 55, 62, 63): their template arguments, on that launch only.
    const targs_if = [_]TArgEntry{
        .{ "T", .{ .dtype = .bfloat16 } },             .{ "D", .{ .int = head_dim } },
        .{ "HQ", .{ .int = heads } },                  .{ "HKV", .{ .int = kv_heads } },
        .{ "R", .{ .int = r } },                       .{ "WINDOW", .{ .int = window } },
        .{ "ALIGN_Q", .{ .flag = @rem(s, bq) == 0 } }, .{ "ALIGN_K", .{ .flag = @rem(keys, 32) == 0 } },
        .{ "RP", .{ .int = ops.shape(relp)[1] } },     .{ "PADL", .{ .int = kernels.relp_before } },
        .{ "HOLD_Q", .{ .int = hold_q } },             .{ "GRID_ORD", kernels.TArg.by(grid_lv, .{ .int = grid_ord }) },
        .{ "BQ", kernels.TArg.by(bq_lv, .{ .int = bq }) }, .{ "PAIR_K_OPT", kernels.TArg.by(if (opt_flags.pair_k_opt) q8 else null, .{ .int = pair_k_opt }) },
        .{ "INTERIOR_FAST", kernels.TArg.by(q8, .{ .int = interior_fast }) }, .{ "TRIM_PTILE", .{ .int = trim_ptile } },
    };
    const targs_used: []const TArgEntry = if (interior_fast != 0) &targs_if else &targs;
    const st_c = try g.contiguous(states);
    const sk_c = try g.contiguous(sinks);
    const ks_z = try g.zeros(&.{1}, .int32);
    const sz_a = try g.fromSlice(i32, &.{ s, keys }, &.{2});
    const sc_a = try g.scalar(scale, .float32);
    const nq: c_int = @divTrunc(s + bq - 1, bq);
    const grid: [3]c_int = switch (grid_ord) {
        1 => .{ @divExact(heads, kv_heads) * tg_x, nq, kv_heads },
        2, 4 => .{ heads * tg_x, nq, 1 },
        5 => .{ @divExact(heads, kv_heads) * @min(nq, 4) * tg_x, kv_heads, @divTrunc(nq + 3, 4) },
        6 => .{ @divExact(heads, kv_heads) * @min(nq, 8) * tg_x, kv_heads, @divTrunc(nq + 7, 8) },
        7 => .{ @divExact(heads, kv_heads) * @min(nq, 64) * tg_x, kv_heads, @divTrunc(nq + 63, 64) },
        8 => .{ @divExact(heads, kv_heads) * @min(nq, 128) * tg_x, kv_heads, @divTrunc(nq + 127, 128) },
        9 => .{ @divExact(heads, kv_heads) * 16 * tg_x, @divTrunc(nq + 15, 16), kv_heads },
        12, 13 => .{ 8 * tg_x, kv_heads, @divTrunc(nq + 7, 8) },
        else => .{ nq * tg_x, heads, 1 },
    };
    const tg = [3]c_int{ tg_x, 1, 1 };
    const out_meta = [1]kernels.Out{.{ .shape = &.{ 1, s, heads, head_dim }, .dtype = .bfloat16 }};

    if (base_pv == 2 or base_pv == 11) {
        const v_pair = try quantizedValues(g, v, kv_heads, keys, s, window, pv, base_pv == 11);
        const pv_kernel = if (base_pv == 11) &kernels.relnax_q8_pv_fast_kernel else &kernels.relnax_q8_pv_kernel;
        const out = try kernels.launchGrid(g, pv_kernel, &.{
            q_pair[0],
            k_pair[0],
            v_pair[0],
            q_pair[1],
            k_pair[1],
            v_pair[1],
            st_c,
            sk_c,
            ks_z,
            sz_a,
            sc_a,
            relp,
        }, 1, out_meta, grid, tg, targs_used);
        return out[0];
    }

    const attn_kernel = switch (base_pv) {
        0 => &kernels.relnax_q8_kernel,
        1 => &kernels.relnax_q8_bf16_kernel,
        3 => &kernels.relnax_q8_bf16_nb_kernel,
        4 => &kernels.relnax_q8_bf16_pk_kernel,
        5 => &kernels.relnax_q8_bf16_pknb_kernel,
        6 => &kernels.relnax_q8_bf16_nbrs_kernel,
        7 => &kernels.relnax_q8_bf16_nbrs_id_kernel,
        8 => &kernels.relnax_q8_bf16_rs_id_kernel,
        9 => &kernels.relnax_q8_bf16_nbrs_bar_kernel,
        10 => &kernels.relnax_q8_bf16_nbrs_skip_kernel,
        12 => &kernels.relnax_q8_bf16_nbrs_dt_kernel,
        else => unreachable,
    };
    const out = try kernels.launchGrid(g, attn_kernel, &.{
        q_pair[0],
        k_pair[0],
        v,
        q_pair[1],
        k_pair[1],
        st_c,
        sk_c,
        ks_z,
        sz_a,
        sc_a,
        relp,
    }, 1, out_meta, grid, tg, targs_used);
    return out[0];
}

/// Fused H_128 + per-row Q / per-32 K INT8 quantization followed by `relative_attention_nax_q8.metal`
/// (`pv_mode`: 0 = f32 Stile * bf16 V, 1 = bf16 Ptile * bf16 V, 2 = per-row q8 Ptile * per-(32k, 16d) q8 V).
pub fn runH128Mode(
    g: *Graph,
    heads: c_int,
    kv_heads: c_int,
    q: Array,
    k: Array,
    v: Array,
    states: Array,
    relp: Array,
    sinks: Array,
    window: c_int,
    s: c_int,
    keys: c_int,
    r: c_int,
    scale: f32,
    hold_q: c_int,
    pv_mode: u8,
) !?Array {
    return runMode(g, heads, kv_heads, q, k, v, states, relp, sinks, window, s, keys, r, scale, hold_q, pv_mode, true);
}

/// Fused H_128 + per-row Q / per-32 K INT8 quantization followed by `relative_attention_nax_q8.metal`.
pub fn runH128(
    g: *Graph,
    heads: c_int,
    kv_heads: c_int,
    q: Array,
    k: Array,
    v: Array,
    states: Array,
    relp: Array,
    sinks: Array,
    window: c_int,
    s: c_int,
    keys: c_int,
    r: c_int,
    scale: f32,
    hold_q: c_int,
) !?Array {
    return runH128Mode(g, heads, kv_heads, q, k, v, states, relp, sinks, window, s, keys, r, scale, hold_q, 0);
}

test "mlx-free: relnax_q8: per-row q_scale length is strictly distinct from NQ16 for L >= 2" {
    const heads: c_int = 24;
    var seq_len: c_int = 2;
    while (seq_len <= 2048) : (seq_len += 1) {
        const nq16 = @divTrunc(seq_len + 15, 16);
        try std.testing.expect(nq16 < seq_len);
        try std.testing.expect(isPerRowQ(qScaleLen(heads, seq_len), heads, seq_len));
        try std.testing.expect(!isPerRowQ(heads * nq16, heads, seq_len));
    }
    try std.testing.expectEqual(@as(c_int, 288), kBlocks(9215));
    try std.testing.expectEqual(@as(c_int, 288), kBlocks(9216));
    try std.testing.expectEqual(@as(c_int, 2304), kScaleLen(8, 9215));
}

test "mlx-free: relnax_q8: H_128 preserves dot products and reduces outlier peak" {
    var q_orig: [128]f32 = undefined;
    var k_orig: [128]f32 = undefined;
    var dot_orig: f64 = 0.0;
    for (0..128) |idx| {
        const fi: f32 = @floatFromInt(idx);
        q_orig[idx] = if (idx == 0) 12.0 else @sin(fi * 0.17) * 0.25;
        k_orig[idx] = if (idx == 0) 8.0 else @cos(fi * 0.13) * 0.3;
        dot_orig += @as(f64, q_orig[idx]) * @as(f64, k_orig[idx]);
    }
    var q_rot = q_orig;
    var k_rot = k_orig;
    fwht128(&q_rot);
    fwht128(&k_rot);

    var dot_rot: f64 = 0.0;
    var max_orig_q: f32 = 0.0;
    var max_rot_q: f32 = 0.0;
    for (0..128) |idx| {
        dot_rot += @as(f64, q_rot[idx]) * @as(f64, k_rot[idx]);
        max_orig_q = @max(max_orig_q, @abs(q_orig[idx]));
        max_rot_q = @max(max_rot_q, @abs(q_rot[idx]));
    }
    try std.testing.expectApproxEqAbs(dot_orig, dot_rot, 1e-4);
    try std.testing.expect(max_rot_q < max_orig_q * 0.25);
}

test "mlx-free: relnax_q8: relnaxQ8OptBits" {
    try std.testing.expectEqual(Q8OptFlags{}, relnaxQ8OptBits(23));
    try std.testing.expectEqual(Q8OptFlags{ .pair_k_opt = true }, relnaxQ8OptBits(31));
    try std.testing.expectEqual(Q8OptFlags{ .interior_fast = true }, relnaxQ8OptBits(54));
    try std.testing.expectEqual(Q8OptFlags{ .pair_k_opt = true, .interior_fast = true }, relnaxQ8OptBits(62));
}

test "mlx-free: relnax_q8: resolveGridOrd" {
    try std.testing.expectEqual(@as(c_int, 5), resolveGridOrd(5, 0, 16384));
    try std.testing.expectEqual(@as(c_int, 9), resolveGridOrd(9, 1024, 16384));
    try std.testing.expectEqual(@as(c_int, 5), resolveGridOrd(10, 0, 65535));
    try std.testing.expectEqual(@as(c_int, 5), resolveGridOrd(10, 1024, 131072));
    try std.testing.expectEqual(@as(c_int, 9), resolveGridOrd(10, 0, 65536));
    try std.testing.expectEqual(@as(c_int, 5), resolveGridOrd(11, 0, 65535));
    try std.testing.expectEqual(@as(c_int, 5), resolveGridOrd(11, 1024, 131072));
    try std.testing.expectEqual(@as(c_int, 1), resolveGridOrd(11, 0, 65536));
}

test "mlx-free: relnax_q8: resolveBq" {
    try std.testing.expectEqual(@as(c_int, 64), resolveBq(0, 1024, 131072, 0));
    try std.testing.expectEqual(@as(c_int, 128), resolveBq(1, 1024, 131072, 1024));
    try std.testing.expectEqual(@as(c_int, 64), resolveBq(1, 96, 131072, 0));
    try std.testing.expectEqual(@as(c_int, 64), resolveBq(2, 1024, 65535, 0));
    try std.testing.expectEqual(@as(c_int, 64), resolveBq(2, 1024, 131072, 1024));
    try std.testing.expectEqual(@as(c_int, 128), resolveBq(2, 1024, 65536, 0));
}

// RELNAX_Q8 54 and 62 (lossy row): mode 22's attention with the interior-tile loops (and PAIR_K) stays within f32
// rounding of mode 22 and repeats bit for bit.
test "gpu-h8: relnax_q8 interior-tile loops (RELNAX_Q8=54, 62) match mode 22 and repeat bit for bit" {
    try kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const dev = mlx.mlx_device_new_type(.gpu, 0);
    defer _ = mlx.mlx_device_free(dev);
    const stream = mlx.mlx_stream_new_device(dev);
    defer _ = mlx.mlx_stream_free(stream);
    const scope = registry.testScope();
    defer scope.end();
    const alloc = std.testing.allocator;
    const hq: c_int = 24;
    const hkv: c_int = 8;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const r_ext: c_int = 256;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const cases = [_]struct { l: c_int, s: c_int, win: c_int }{
        .{ .l = 1024, .s = 1024, .win = 256 }, .{ .l = 1024, .s = 2048, .win = 0 }, .{ .l = 500, .s = 1280, .win = 256 },
    };
    for (cases) |tc| {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();
        const q = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * hd), 1, .float32), 0.067)), 0.7), &.{ 1, hq, tc.l, hd }), .bfloat16);
        const k = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.051)), 0.65), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const v = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.039)), 0.6), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const states = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * d_rel), 1, .float32), 0.17)), 0.3), &.{ 1, tc.l, hq, d_rel }), .bfloat16);
        const rel_proj = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_rel * r_ext), 1, .float32), 0.11)), 0.2), &.{ d_rel, r_ext }), .bfloat16);
        const relp = try kernels.relPadArray(&gr, rel_proj, .bfloat16);
        const sinks = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq), 1, .float32), 0.09)), 0.4), &.{ 1, tc.l, hq });
        try ops.evalMany(&.{ q, k, v, states, relp, sinks });
        registry.testInt(.RELNAX_GRID, 0);
        const ref = try gr.astype((try runMode(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 7, false)) orelse return error.MlxOpFailed, .float32);
        try ops.eval(ref);
        const ref_ptr = c.mlx_array_data_float32(.{ .ctx = ref.ctx }) orelse return error.MlxOpFailed;
        const n_elem = mlx.mlx_array_size(ref);
        for ([_]u8{ 7 | flag_interior_fast, 7 | flag_interior_fast | flag_pair_k_pv }) |pv| {
            var runs: [2][*]const f32 = undefined;
            for (&runs) |*run| {
                const got = try gr.astype((try runMode(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, pv, false)) orelse return error.MlxOpFailed, .float32);
                try ops.eval(got);
                run.* = c.mlx_array_data_float32(.{ .ctx = got.ctx }) orelse return error.MlxOpFailed;
            }
            var diff_sq: f64 = 0.0;
            var ref_sq: f64 = 0.0;
            for (0..n_elem) |i| {
                try std.testing.expect(std.math.isFinite(runs[0][i]));
                try std.testing.expectEqual(@as(u32, @bitCast(runs[0][i])), @as(u32, @bitCast(runs[1][i])));
                const d = @as(f64, runs[0][i]) - @as(f64, ref_ptr[i]);
                diff_sq += d * d;
                ref_sq += @as(f64, ref_ptr[i]) * @as(f64, ref_ptr[i]);
            }
            try std.testing.expect(@sqrt(diff_sq / ref_sq) <= 1e-3);
        }
    }
}

test "gpu-h8: relnax_q8 PAIR_K (RELNAX_Q8=31) is bit-identical to mode 23" {
    try kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;

    const dev = mlx.mlx_device_new_type(.gpu, 0);
    defer _ = mlx.mlx_device_free(dev);
    var avail = false;
    _ = mlx.mlx_device_is_available(&avail, dev);
    if (!avail) return;
    const stream = mlx.mlx_stream_new_device(dev);
    defer _ = mlx.mlx_stream_free(stream);

    const scope = registry.testScope();
    defer scope.end();

    const alloc = std.testing.allocator;
    const hq: c_int = 24;
    const hkv: c_int = 8;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const r_ext: c_int = 256;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    const cases = [_]struct { l: c_int, s: c_int, win: c_int, label: []const u8 }{
        .{ .l = 1024, .s = 1024, .win = 256, .label = "slide256_1024_1024" },
        .{ .l = 1024, .s = 2048, .win = 512, .label = "slide512_1024_2048" },
        .{ .l = 1024, .s = 2048, .win = 0, .label = "glob_1024_2048" },
        .{ .l = 2048, .s = 2048, .win = 0, .label = "glob_2048_2048" },
        .{ .l = 500, .s = 1280, .win = 256, .label = "slide256_unalign_500_1280" },
    };

    const opt_modes = [_]struct { name: []const u8, q8_val: u8, pv_mode: u8 }{
        .{ .name = "31_pairk", .q8_val = 31, .pv_mode = 8 | flag_pair_k_pv },
    };

    for (cases) |tc| {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();

        const q = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * hd), 1, .float32), 0.067)), 0.7), &.{ 1, hq, tc.l, hd }), .bfloat16);
        const k = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.051)), 0.65), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const v = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.039)), 0.6), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const states = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * d_rel), 1, .float32), 0.17)), 0.3), &.{ 1, tc.l, hq, d_rel }), .bfloat16);
        const rel_proj = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_rel * r_ext), 1, .float32), 0.11)), 0.2), &.{ d_rel, r_ext }), .bfloat16);
        const relp = try kernels.relPadArray(&gr, rel_proj, .bfloat16);
        const sinks = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq), 1, .float32), 0.09)), 0.4), &.{ 1, tc.l, hq });
        try ops.evalMany(&.{ q, k, v, states, relp, sinks });

        registry.testInt(.RELNAX_GRID, 0);
        const ref_out = (try runMode(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 8, false)) orelse return error.MlxOpFailed;
        const ref_f = try gr.astype(ref_out, .float32);
        try ops.eval(ref_f);

        const ref_ptr = c.mlx_array_data_float32(.{ .ctx = ref_f.ctx }) orelse return error.MlxOpFailed;
        const n_elem = mlx.mlx_array_size(ref_f);

        for (opt_modes) |om| {
            const got_out = (try runMode(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, om.pv_mode, false)) orelse return error.MlxOpFailed;
            const got_f = try gr.astype(got_out, .float32);
            try ops.eval(got_f);

            const got_ptr = c.mlx_array_data_float32(.{ .ctx = got_f.ctx }) orelse return error.MlxOpFailed;
            var max_abs: f64 = 0.0;
            var diff_sq: f64 = 0.0;
            var ref_sq: f64 = 0.0;
            for (0..n_elem) |i| {
                const a: f64 = got_ptr[i];
                const b: f64 = ref_ptr[i];
                try std.testing.expect(std.math.isFinite(a) and std.math.isFinite(b));
                const d = @abs(a - b);
                if (d > max_abs) max_abs = d;
                diff_sq += d * d;
                ref_sq += b * b;
            }
            const rel_l2 = if (ref_sq > 0.0) @sqrt(diff_sq / ref_sq) else @sqrt(diff_sq);
            std.debug.print("relnax_q8 parity [{s}] mode={s} (RELNAX_Q8={d}): max_abs={e:.3} rel_l2={e:.3}\n", .{ tc.label, om.name, om.q8_val, max_abs, rel_l2 });
            try std.testing.expectEqual(@as(f64, 0.0), max_abs);
        }
    }
}

test "gpu-h8: relnax_q8 GRID_ORD=9 is bit-identical to GRID_ORD=0" {
    try kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const dev = mlx.mlx_device_new_type(.gpu, 0);
    defer _ = mlx.mlx_device_free(dev);
    const stream = mlx.mlx_stream_new_device(dev);
    defer _ = mlx.mlx_stream_free(stream);
    const scope = registry.testScope();
    defer scope.end();

    const alloc = std.testing.allocator;
    const hq: c_int = 24;
    const hkv: c_int = 8;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const r_ext: c_int = 256;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    for ([_]struct { l: c_int, s: c_int, win: c_int }{
        .{ .l = 1024, .s = 2048, .win = 0 },
        .{ .l = 500, .s = 1280, .win = 256 },
    }) |tc| {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();
        const q = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * hd), 1, .float32), 0.067)), 0.7), &.{ 1, hq, tc.l, hd }), .bfloat16);
        const k = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.051)), 0.65), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const v = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.039)), 0.6), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const states = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * d_rel), 1, .float32), 0.17)), 0.3), &.{ 1, tc.l, hq, d_rel }), .bfloat16);
        const rel_proj = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_rel * r_ext), 1, .float32), 0.11)), 0.2), &.{ d_rel, r_ext }), .bfloat16);
        const relp = try kernels.relPadArray(&gr, rel_proj, .bfloat16);
        const sinks = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq), 1, .float32), 0.09)), 0.4), &.{ 1, tc.l, hq });
        try ops.evalMany(&.{ q, k, v, states, relp, sinks });

        registry.testInt(.RELNAX_Q8, 62);
        var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(tc.l), .keys = @intCast(tc.s), .global = tc.win == 0, .sliding = tc.win > 0 };
        const prev_fwd = registry.enter(&fwd);
        defer registry.leave(prev_fwd);
        _ = registry.take(.RELNAX_PATH);
        const q8 = registry.take(.RELNAX_Q8);

        registry.testInt(.RELNAX_GRID, 0);
        const ref = try gr.astype((try runModeWithPreQ(&gr, hq, hkv, q, .{}, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 7 | flag_interior_fast | flag_pair_k_pv, false, q8, null)) orelse return error.MlxOpFailed, .float32);

        registry.testInt(.RELNAX_GRID, 9);
        const got = try gr.astype((try runModeWithPreQ(&gr, hq, hkv, q, .{}, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 7 | flag_interior_fast | flag_pair_k_pv, false, q8, null)) orelse return error.MlxOpFailed, .float32);
        try ops.evalMany(&.{ ref, got });

        const ref_ptr = c.mlx_array_data_float32(.{ .ctx = ref.ctx }) orelse return error.MlxOpFailed;
        const got_ptr = c.mlx_array_data_float32(.{ .ctx = got.ctx }) orelse return error.MlxOpFailed;
        for (0..mlx.mlx_array_size(ref)) |i| {
            try std.testing.expect(std.math.isFinite(got_ptr[i]));
            try std.testing.expectEqual(@as(u32, @bitCast(ref_ptr[i])), @as(u32, @bitCast(got_ptr[i])));
        }
    }
}

test "gpu-h8: relnax_q8 RELNAX_LONG_BQ=1 (BQ=128) is bit-identical to BQ=64" {
    try kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const dev = mlx.mlx_device_new_type(.gpu, 0);
    defer _ = mlx.mlx_device_free(dev);
    const stream = mlx.mlx_stream_new_device(dev);
    defer _ = mlx.mlx_stream_free(stream);
    const scope = registry.testScope();
    defer scope.end();

    const alloc = std.testing.allocator;
    const hq: c_int = 24;
    const hkv: c_int = 8;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const r_ext: c_int = 256;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    for ([_]struct { l: c_int, s: c_int, win: c_int }{
        .{ .l = 1024, .s = 2048, .win = 0 },
        .{ .l = 500, .s = 1280, .win = 256 },
    }) |tc| {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();
        const q = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * hd), 1, .float32), 0.067)), 0.7), &.{ 1, hq, tc.l, hd }), .bfloat16);
        const k = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.051)), 0.65), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const v = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.039)), 0.6), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const states = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * d_rel), 1, .float32), 0.17)), 0.3), &.{ 1, tc.l, hq, d_rel }), .bfloat16);
        const rel_proj = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_rel * r_ext), 1, .float32), 0.11)), 0.2), &.{ d_rel, r_ext }), .bfloat16);
        const relp = try kernels.relPadArray(&gr, rel_proj, .bfloat16);
        const sinks = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq), 1, .float32), 0.09)), 0.4), &.{ 1, tc.l, hq });
        try ops.evalMany(&.{ q, k, v, states, relp, sinks });

        registry.testInt(.RELNAX_Q8, 62);
        registry.testInt(.RELNAX_GRID, 9);
        var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(tc.l), .keys = @intCast(tc.s), .global = tc.win == 0, .sliding = tc.win > 0 };
        const prev_fwd = registry.enter(&fwd);
        defer registry.leave(prev_fwd);
        _ = registry.take(.RELNAX_PATH);
        const q8 = registry.take(.RELNAX_Q8);

        registry.testInt(.RELNAX_LONG_BQ, 0);
        const ref = try gr.astype((try runModeWithPreQ(&gr, hq, hkv, q, .{}, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 7 | flag_interior_fast | flag_pair_k_pv, false, q8, null)) orelse return error.MlxOpFailed, .float32);

        registry.testInt(.RELNAX_LONG_BQ, 1);
        const got = try gr.astype((try runModeWithPreQ(&gr, hq, hkv, q, .{}, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 7 | flag_interior_fast | flag_pair_k_pv, false, q8, null)) orelse return error.MlxOpFailed, .float32);
        try ops.evalMany(&.{ ref, got });

        const ref_ptr = c.mlx_array_data_float32(.{ .ctx = ref.ctx }) orelse return error.MlxOpFailed;
        const got_ptr = c.mlx_array_data_float32(.{ .ctx = got.ctx }) orelse return error.MlxOpFailed;
        for (0..mlx.mlx_array_size(ref)) |i| {
            try std.testing.expect(std.math.isFinite(got_ptr[i]));
            try std.testing.expectEqual(@as(u32, @bitCast(ref_ptr[i])), @as(u32, @bitCast(got_ptr[i])));
        }
    }
}

test "gpu-h8: relnax_q8 RELNAX_PV_SKIP matches dense baseline and preserves sink-peaked outputs" {
    try kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const dev = mlx.mlx_device_new_type(.gpu, 0);
    defer _ = mlx.mlx_device_free(dev);
    const stream = mlx.mlx_stream_new_device(dev);
    defer _ = mlx.mlx_stream_free(stream);
    const scope = registry.testScope();
    defer scope.end();

    const alloc = std.testing.allocator;
    const hq: c_int = 24;
    const hkv: c_int = 8;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const r_ext: c_int = 256;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    for ([_]struct { l: c_int, s: c_int, win: c_int, sink_bias: f32 }{
        .{ .l = 1024, .s = 4096, .win = 0, .sink_bias = 0.0 },
        .{ .l = 1024, .s = 4096, .win = 0, .sink_bias = 28.0 },
        .{ .l = 500, .s = 1280, .win = 256, .sink_bias = 0.0 },
    }) |tc| {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();
        const q = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * hd), 1, .float32), 0.067)), 0.7), &.{ 1, hq, tc.l, hd }), .bfloat16);
        const k = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.051)), 0.65), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const v = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.039)), 0.5), 0.4), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const states = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * d_rel), 1, .float32), 0.17)), 0.3), &.{ 1, tc.l, hq, d_rel }), .bfloat16);
        const rel_proj = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_rel * r_ext), 1, .float32), 0.11)), 0.2), &.{ d_rel, r_ext }), .bfloat16);
        const relp = try kernels.relPadArray(&gr, rel_proj, .bfloat16);
        const sinks = try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq), 1, .float32), 0.09)), 1.5), tc.sink_bias), &.{ 1, tc.l, hq });
        try ops.evalMany(&.{ q, k, v, states, relp, sinks });

        registry.testInt(.RELNAX_Q8, 62);
        registry.testInt(.RELNAX_GRID, 9);
        registry.testInt(.RELNAX_LONG_BQ, 1);
        var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(tc.l), .keys = @intCast(tc.s), .global = tc.win == 0, .sliding = tc.win > 0 };
        const prev_fwd = registry.enter(&fwd);
        defer registry.leave(prev_fwd);
        _ = registry.take(.RELNAX_PATH);
        const q8 = registry.take(.RELNAX_Q8);

        const ref = try gr.astype((try runModeWithPreQ(&gr, hq, hkv, q, .{}, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 7 | flag_interior_fast | flag_pair_k_pv, false, q8, null)) orelse return error.MlxOpFailed, .float32);
        const got = try gr.astype((try runModeWithPreQ(&gr, hq, hkv, q, .{}, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 10 | flag_interior_fast | flag_pair_k_pv, false, q8, null)) orelse return error.MlxOpFailed, .float32);
        const got2 = try gr.astype((try runModeWithPreQ(&gr, hq, hkv, q, .{}, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 10 | flag_interior_fast | flag_pair_k_pv, false, q8, null)) orelse return error.MlxOpFailed, .float32);
        try ops.evalMany(&.{ ref, got, got2 });

        const ref_ptr = c.mlx_array_data_float32(.{ .ctx = ref.ctx }) orelse return error.MlxOpFailed;
        const got_ptr = c.mlx_array_data_float32(.{ .ctx = got.ctx }) orelse return error.MlxOpFailed;
        const got2_ptr = c.mlx_array_data_float32(.{ .ctx = got2.ctx }) orelse return error.MlxOpFailed;
        var max_abs: f64 = 0.0;
        var diff_sq: f64 = 0.0;
        var ref_sq: f64 = 0.0;
        for (0..mlx.mlx_array_size(ref)) |i| {
            try std.testing.expect(std.math.isFinite(got_ptr[i]));
            try std.testing.expectEqual(@as(u32, @bitCast(got_ptr[i])), @as(u32, @bitCast(got2_ptr[i])));
            const d = @as(f64, got_ptr[i]) - @as(f64, ref_ptr[i]);
            max_abs = @max(max_abs, @abs(d));
            diff_sq += d * d;
            ref_sq += @as(f64, ref_ptr[i]) * @as(f64, ref_ptr[i]);
        }
        const rel_l2 = if (ref_sq > 0.0) @sqrt(diff_sq / ref_sq) else @sqrt(diff_sq);
        try std.testing.expect(max_abs < 1e-3);
        try std.testing.expect(rel_l2 < 1e-4);
    }
}

test "gpu-h8: relnax_q8 RELNAX_PV_Q8_FAST matches PV_Q8 and BF16 baseline and repeats bit for bit" {
    try kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const dev = mlx.mlx_device_new_type(.gpu, 0);
    defer _ = mlx.mlx_device_free(dev);
    const stream = mlx.mlx_stream_new_device(dev);
    defer _ = mlx.mlx_stream_free(stream);
    const scope = registry.testScope();
    defer scope.end();

    const alloc = std.testing.allocator;
    const hq: c_int = 24;
    const hkv: c_int = 8;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const r_ext: c_int = 256;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    for ([_]struct { l: c_int, s: c_int, win: c_int, sink_bias: f32 }{
        .{ .l = 1024, .s = 4096, .win = 0, .sink_bias = 0.0 },
        .{ .l = 1024, .s = 4096, .win = 0, .sink_bias = 28.0 },
        .{ .l = 500, .s = 1280, .win = 256, .sink_bias = 0.0 },
    }) |tc| {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();
        const q = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * hd), 1, .float32), 0.067)), 0.7), &.{ 1, hq, tc.l, hd }), .bfloat16);
        const k = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.051)), 0.65), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const v = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.039)), 0.5), 0.4), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const states = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * d_rel), 1, .float32), 0.17)), 0.3), &.{ 1, tc.l, hq, d_rel }), .bfloat16);
        const rel_proj = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_rel * r_ext), 1, .float32), 0.11)), 0.2), &.{ d_rel, r_ext }), .bfloat16);
        const relp = try kernels.relPadArray(&gr, rel_proj, .bfloat16);
        const sinks = try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq), 1, .float32), 0.09)), 1.5), tc.sink_bias), &.{ 1, tc.l, hq });
        try ops.evalMany(&.{ q, k, v, states, relp, sinks });

        registry.testInt(.RELNAX_Q8, 62);
        registry.testInt(.RELNAX_GRID, 9);
        registry.testInt(.RELNAX_LONG_BQ, 1);
        var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(tc.l), .keys = @intCast(tc.s), .global = tc.win == 0, .sliding = tc.win > 0 };
        const prev_fwd = registry.enter(&fwd);
        defer registry.leave(prev_fwd);
        _ = registry.take(.RELNAX_PATH);
        const q8 = registry.take(.RELNAX_Q8);

        const ref_bf16 = try gr.astype((try runModeWithPreQ(&gr, hq, hkv, q, .{}, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 7 | flag_interior_fast | flag_pair_k_pv, false, q8, null)) orelse return error.MlxOpFailed, .float32);
        const ref_q8 = try gr.astype((try runModeWithPreQ(&gr, hq, hkv, q, .{}, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 2, false, q8, null)) orelse return error.MlxOpFailed, .float32);
        const got = try gr.astype((try runModeWithPreQ(&gr, hq, hkv, q, .{}, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 11 | flag_interior_fast | flag_pair_k_pv, false, q8, null)) orelse return error.MlxOpFailed, .float32);
        const got2 = try gr.astype((try runModeWithPreQ(&gr, hq, hkv, q, .{}, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 11 | flag_interior_fast | flag_pair_k_pv, false, q8, null)) orelse return error.MlxOpFailed, .float32);
        try ops.evalMany(&.{ ref_bf16, ref_q8, got, got2 });

        const bf16_ptr = c.mlx_array_data_float32(.{ .ctx = ref_bf16.ctx }) orelse return error.MlxOpFailed;
        const q8_ptr = c.mlx_array_data_float32(.{ .ctx = ref_q8.ctx }) orelse return error.MlxOpFailed;
        const got_ptr = c.mlx_array_data_float32(.{ .ctx = got.ctx }) orelse return error.MlxOpFailed;
        const got2_ptr = c.mlx_array_data_float32(.{ .ctx = got2.ctx }) orelse return error.MlxOpFailed;
        var max_abs_q8: f64 = 0.0;
        var diff_sq_q8: f64 = 0.0;
        var ref_sq_q8: f64 = 0.0;
        var diff_sq_bf16: f64 = 0.0;
        var ref_sq_bf16: f64 = 0.0;
        for (0..mlx.mlx_array_size(got)) |i| {
            try std.testing.expect(std.math.isFinite(got_ptr[i]));
            try std.testing.expectEqual(@as(u32, @bitCast(got_ptr[i])), @as(u32, @bitCast(got2_ptr[i])));
            const dq = @as(f64, got_ptr[i]) - @as(f64, q8_ptr[i]);
            max_abs_q8 = @max(max_abs_q8, @abs(dq));
            diff_sq_q8 += dq * dq;
            ref_sq_q8 += @as(f64, q8_ptr[i]) * @as(f64, q8_ptr[i]);
            const db = @as(f64, got_ptr[i]) - @as(f64, bf16_ptr[i]);
            diff_sq_bf16 += db * db;
            ref_sq_bf16 += @as(f64, bf16_ptr[i]) * @as(f64, bf16_ptr[i]);
        }
        const rel_q8 = if (ref_sq_q8 > 0.0) @sqrt(diff_sq_q8 / ref_sq_q8) else @sqrt(diff_sq_q8);
        const rel_bf16 = if (ref_sq_bf16 > 0.0) @sqrt(diff_sq_bf16 / ref_sq_bf16) else @sqrt(diff_sq_bf16);
        try std.testing.expect(max_abs_q8 < 2e-2);
        try std.testing.expect(rel_q8 < 2e-2);
        try std.testing.expect(rel_bf16 < 2e-2);
    }
}

test "gpu-h8: relnax_q8 RELNAX_VCACHE 3-chunk SlotStore is bit-identical to full-prompt PV_Q8_FAST" {
    try kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const dev = mlx.mlx_device_new_type(.gpu, 0);
    defer _ = mlx.mlx_device_free(dev);
    const stream = mlx.mlx_stream_new_device(dev);
    defer _ = mlx.mlx_stream_free(stream);
    const scope = registry.testScope();
    defer scope.end();

    const alloc = std.testing.allocator;
    const hq: c_int = 24;
    const hkv: c_int = 8;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const r_ext: c_int = 256;
    const chunk: c_int = 512;
    const total_keys: c_int = 3 * chunk;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();
    const q_all = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(total_keys * hq * hd), 1, .float32), 0.067)), 0.7), &.{ 1, hq, total_keys, hd }), .bfloat16);
    const k_all = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(total_keys * hkv * hd), 1, .float32), 0.051)), 0.65), &.{ 1, hkv, total_keys, hd }), .bfloat16);
    const v_all = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(total_keys * hkv * hd), 1, .float32), 0.039)), 0.5), 0.4), &.{ 1, hkv, total_keys, hd }), .bfloat16);
    const st_all = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(total_keys * hq * d_rel), 1, .float32), 0.17)), 0.3), &.{ 1, total_keys, hq, d_rel }), .bfloat16);
    const rel_proj = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_rel * r_ext), 1, .float32), 0.11)), 0.2), &.{ d_rel, r_ext }), .bfloat16);
    const relp = try kernels.relPadArray(&gr, rel_proj, .bfloat16);
    const sk_all = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(total_keys * hq), 1, .float32), 0.09)), 0.4), &.{ 1, total_keys, hq });
    try ops.evalMany(&.{ q_all, k_all, v_all, st_all, relp, sk_all });

    const q3 = try gr.sliceAxis(q_all, 2, 2 * chunk, total_keys);
    const st3 = try gr.sliceAxis(st_all, 1, 2 * chunk, total_keys);
    const sk3 = try gr.sliceAxis(sk_all, 1, 2 * chunk, total_keys);

    registry.testInt(.RELNAX_Q8, 62);
    registry.testInt(.RELNAX_GRID, 9);
    registry.testInt(.RELNAX_LONG_BQ, 1);
    registry.testInt(.RELNAX_KCACHE, 1);
    registry.testInt(.RELNAX_PV_Q8_FAST, 1);
    registry.testInt(.RELNAX_VCACHE, 1);

    const prev_store = active_kstore;
    const prev_at = kcache_at;
    defer {
        active_kstore = prev_store;
        kcache_at = prev_at;
    }

    var fwd_ref: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(chunk), .keys = @intCast(total_keys), .global = true, .sliding = false };
    const prev_ref = registry.enter(&fwd_ref);
    _ = registry.take(.RELNAX_PATH);
    const q8_ref = registry.take(.RELNAX_Q8);
    active_kstore = null;
    kcache_at = null;
    const ref = try gr.astype((try runModeWithPreQ(&gr, hq, hkv, q3, .{}, k_all, v_all, st3, relp, sk3, 0, chunk, total_keys, r_ext, scale, 1, 11 | flag_interior_fast | flag_pair_k_pv, false, q8_ref, null)) orelse return error.MlxOpFailed, .float32);
    registry.leave(prev_ref);

    var store: KStore = .{ .bytes_per_key = @as(u64, @intCast(hkv)) * (128 + 4) };
    defer store.deinit();
    const slot: usize = 0x6000;
    store.bump(slot);
    active_kstore = &store;
    kcache_at = .{ .cache = slot, .visit = 2 };

    inline for (1..3) |cidx| {
        const end_k: c_int = @as(c_int, @intCast(cidx)) * chunk;
        const start_k: c_int = end_k - chunk;
        var fwd_c: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(chunk), .keys = @intCast(end_k), .global = true, .sliding = false };
        const prev_c = registry.enter(&fwd_c);
        defer registry.leave(prev_c);
        _ = registry.take(.RELNAX_PATH);
        const q8_c = registry.take(.RELNAX_Q8);
        const out_c = (try runModeWithPreQ(
            &gr,
            hq,
            hkv,
            try gr.sliceAxis(q_all, 2, start_k, end_k),
            .{},
            try gr.sliceAxis(k_all, 2, 0, end_k),
            try gr.sliceAxis(v_all, 2, 0, end_k),
            try gr.sliceAxis(st_all, 1, start_k, end_k),
            relp,
            try gr.sliceAxis(sk_all, 1, start_k, end_k),
            0,
            chunk,
            end_k,
            r_ext,
            scale,
            1,
            11 | flag_interior_fast | flag_pair_k_pv,
            false,
            q8_c,
            null,
        )) orelse return error.MlxOpFailed;
        try ops.evalMany(&.{out_c});
        try std.testing.expect(store.find(slot, 2, end_k, valKind(v_nsg_default, true)) != null);
    }

    var fwd_got: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(chunk), .keys = @intCast(total_keys), .global = true, .sliding = false };
    const prev_got = registry.enter(&fwd_got);
    defer registry.leave(prev_got);
    _ = registry.take(.RELNAX_PATH);
    const q8_got = registry.take(.RELNAX_Q8);
    const got = try gr.astype((try runModeWithPreQ(&gr, hq, hkv, q3, .{}, k_all, v_all, st3, relp, sk3, 0, chunk, total_keys, r_ext, scale, 1, 11 | flag_interior_fast | flag_pair_k_pv, false, q8_got, null)) orelse return error.MlxOpFailed, .float32);
    try ops.evalMany(&.{ ref, got });

    const ref_ptr = c.mlx_array_data_float32(.{ .ctx = ref.ctx }) orelse return error.MlxOpFailed;
    const got_ptr = c.mlx_array_data_float32(.{ .ctx = got.ctx }) orelse return error.MlxOpFailed;
    for (0..mlx.mlx_array_size(ref)) |i| {
        try std.testing.expect(std.math.isFinite(got_ptr[i]));
        try std.testing.expectEqual(@as(u32, @bitCast(ref_ptr[i])), @as(u32, @bitCast(got_ptr[i])));
    }
}

test "gpu-h8: relnax_q8: GQA-packed GRID=12 (BQ=32) and GRID=13 (BQ=16) match GRID=6 on HQ=24 HKV=8" {
    try kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const dev = mlx.mlx_device_new_type(.gpu, 0);
    defer _ = mlx.mlx_device_free(dev);
    const stream = mlx.mlx_stream_new_device(dev);
    defer _ = mlx.mlx_stream_free(stream);
    const scope = registry.testScope();
    defer scope.end();

    const alloc = std.testing.allocator;
    const hq: c_int = 24;
    const hkv: c_int = 8;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const r_ext: c_int = 128;
    const s: c_int = 512;
    const keys: c_int = 1024;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    registry.testInt(.RELNAX_PATH, 1);
    registry.testInt(.RELNAX_Q8, 62);
    registry.testInt(.RELNAX_GRID, 6);

    const q = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s * hq * hd), 1, .float32), 0.067)), 0.8), &.{ 1, hq, s, hd }), .bfloat16);
    const k = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(keys * hkv * hd), 1, .float32), 0.051)), 0.65), &.{ 1, hkv, keys, hd }), .bfloat16);
    const v = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(keys * hkv * hd), 1, .float32), 0.039)), 0.5), 0.4), &.{ 1, hkv, keys, hd }), .bfloat16);
    const st = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s * hq * d_rel), 1, .float32), 0.17)), 0.3), &.{ 1, s, hq, d_rel }), .bfloat16);
    const rel_proj = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_rel * r_ext), 1, .float32), 0.11)), 0.2), &.{ d_rel, r_ext }), .bfloat16);
    const relp = try kernels.relPadArray(&gr, rel_proj, .bfloat16);
    const sk = try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s * hq), 1, .float32), 0.09)), 1.2), 1.0), &.{ 1, s, hq });
    try ops.evalMany(&.{ q, k, v, st, relp, sk });

    var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(s), .keys = @intCast(keys), .global = true, .sliding = false };
    const prev_f = registry.enter(&fwd);
    defer registry.leave(prev_f);
    _ = registry.take(.RELNAX_PATH);
    const q8_lv = registry.take(.RELNAX_Q8);

    const ref = try gr.astype((try runModeWithPreQ(&gr, hq, hkv, q, .{}, k, v, st, relp, sk, 0, s, keys, r_ext, scale, 1, 7 | flag_interior_fast | flag_pair_k_pv, false, q8_lv, null)) orelse return error.MlxOpFailed, .float32);

    for ([_]i32{ 12, 13 }) |gord| {
        registry.testInt(.RELNAX_GRID, gord);
        const got = try gr.astype((try runModeWithPreQ(&gr, hq, hkv, q, .{}, k, v, st, relp, sk, 0, s, keys, r_ext, scale, 1, 7 | flag_interior_fast | flag_pair_k_pv, false, q8_lv, null)) orelse return error.MlxOpFailed, .float32);
        const got2 = try gr.astype((try runModeWithPreQ(&gr, hq, hkv, q, .{}, k, v, st, relp, sk, 0, s, keys, r_ext, scale, 1, 7 | flag_interior_fast | flag_pair_k_pv, false, q8_lv, null)) orelse return error.MlxOpFailed, .float32);
        try ops.evalMany(&.{ ref, got, got2 });
        const ref_ptr = c.mlx_array_data_float32(.{ .ctx = ref.ctx }) orelse return error.MlxOpFailed;
        const got_ptr = c.mlx_array_data_float32(.{ .ctx = got.ctx }) orelse return error.MlxOpFailed;
        const got2_ptr = c.mlx_array_data_float32(.{ .ctx = got2.ctx }) orelse return error.MlxOpFailed;
        for (0..mlx.mlx_array_size(ref)) |i| {
            try std.testing.expect(std.math.isFinite(got_ptr[i]));
            try std.testing.expectEqual(@as(u32, @bitCast(got_ptr[i])), @as(u32, @bitCast(got2_ptr[i])));
            try std.testing.expect(@abs(ref_ptr[i] - got_ptr[i]) < 1e-3);
        }
    }
}

test "gpu-h8: relnax_q8: PV_Q8_FAST with H_128 V-rotation handles 10x V channel outliers tightly" {
    try kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const dev = mlx.mlx_device_new_type(.gpu, 0);
    defer _ = mlx.mlx_device_free(dev);
    const stream = mlx.mlx_stream_new_device(dev);
    defer _ = mlx.mlx_stream_free(stream);
    const scope = registry.testScope();
    defer scope.end();

    const alloc = std.testing.allocator;
    const hq: c_int = 24;
    const hkv: c_int = 8;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const r_ext: c_int = 128;
    const s: c_int = 512;
    const keys: c_int = 1024;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    registry.testInt(.RELNAX_PATH, 1);
    registry.testInt(.RELNAX_Q8, 62);
    registry.testInt(.RELNAX_GRID, 12);
    registry.testInt(.RELNAX_PV_Q8_FAST, 2);

    const q = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s * hq * hd), 1, .float32), 0.067)), 0.8), &.{ 1, hq, s, hd }), .bfloat16);
    const k = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(keys * hkv * hd), 1, .float32), 0.051)), 0.65), &.{ 1, hkv, keys, hd }), .bfloat16);
    // Inject strong per-channel outliers into V so unrotated per-(32k, 16d) INT8 scales distort normal dims while H_128 distributes them.
    const v_base = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(keys * hkv * hd), 1, .float32), 0.039)), 0.25), &.{ 1, hkv, keys, hd });
    var col_w: [128]f32 = @splat(1.0);
    col_w[3] = 48.0;
    col_w[19] = 36.0;
    col_w[97] = 32.0;
    const v_scaled = try gr.astype(try gr.mul(v_base, try gr.fromSlice(f32, &col_w, &.{ 1, 1, 1, hd })), .bfloat16);
    const st = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s * hq * d_rel), 1, .float32), 0.17)), 0.3), &.{ 1, s, hq, d_rel }), .bfloat16);
    const rel_proj = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_rel * r_ext), 1, .float32), 0.11)), 0.2), &.{ d_rel, r_ext }), .bfloat16);
    const relp = try kernels.relPadArray(&gr, rel_proj, .bfloat16);
    const sk = try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s * hq), 1, .float32), 0.09)), 1.2), 1.0), &.{ 1, s, hq });
    try ops.evalMany(&.{ q, k, v_scaled, st, relp, sk });

    var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(s), .keys = @intCast(keys), .global = true, .sliding = false };
    const prev_f = registry.enter(&fwd);
    defer registry.leave(prev_f);
    _ = registry.take(.RELNAX_PATH);
    const q8_lv = registry.take(.RELNAX_Q8);

    const ref_bf16 = try gr.astype((try runModeWithPreQ(&gr, hq, hkv, q, .{}, k, v_scaled, st, relp, sk, 0, s, keys, r_ext, scale, 1, 7 | flag_interior_fast | flag_pair_k_pv, false, q8_lv, null)) orelse return error.MlxOpFailed, .float32);
    const got_unrot = try gr.astype((try runModeWithPreQ(&gr, hq, hkv, q, .{}, k, v_scaled, st, relp, sk, 0, s, keys, r_ext, scale, 1, 2, false, q8_lv, null)) orelse return error.MlxOpFailed, .float32);
    const got_rot = try gr.astype((try runModeWithPreQ(&gr, hq, hkv, q, .{}, k, v_scaled, st, relp, sk, 0, s, keys, r_ext, scale, 1, 11 | flag_interior_fast | flag_pair_k_pv, false, q8_lv, null)) orelse return error.MlxOpFailed, .float32);
    try ops.evalMany(&.{ ref_bf16, got_unrot, got_rot });

    const r_p = c.mlx_array_data_float32(.{ .ctx = ref_bf16.ctx }) orelse return error.MlxOpFailed;
    const u_p = c.mlx_array_data_float32(.{ .ctx = got_unrot.ctx }) orelse return error.MlxOpFailed;
    const o_p = c.mlx_array_data_float32(.{ .ctx = got_rot.ctx }) orelse return error.MlxOpFailed;
    var err_unrot: f64 = 0;
    var err_rot: f64 = 0;
    var ref_n2: f64 = 0;
    for (0..mlx.mlx_array_size(ref_bf16)) |i| {
        const rv = r_p[i];
        const du = rv - u_p[i];
        const dr = rv - o_p[i];
        try std.testing.expect(std.math.isFinite(o_p[i]));
        err_unrot += @as(f64, du) * @as(f64, du);
        err_rot += @as(f64, dr) * @as(f64, dr);
        ref_n2 += @as(f64, rv) * @as(f64, rv);
    }
    const rel_unrot = @sqrt(err_unrot / ref_n2);
    const rel_rot = @sqrt(err_rot / ref_n2);
    std.debug.print("\nPV_Q8 outlier rel_l2: unrot={e:.3} vs rot={e:.3}\n", .{ rel_unrot, rel_rot });
    try std.testing.expect(rel_rot < rel_unrot);
}

test "gpu-h8: relnax_q8: DT_PHASE2=1 (direct-tensor MPP matmul2d Phase 2) matches base_pv=7 and repeats bit for bit" {
    try kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const dev = mlx.mlx_device_new_type(.gpu, 0);
    defer _ = mlx.mlx_device_free(dev);
    const stream = mlx.mlx_stream_new_device(dev);
    defer _ = mlx.mlx_stream_free(stream);
    const scope = registry.testScope();
    defer scope.end();

    const alloc = std.testing.allocator;
    const hq: c_int = 24;
    const hkv: c_int = 8;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const r_ext: c_int = 128;
    const s: c_int = 512;
    const keys: c_int = 2048;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    registry.testInt(.RELNAX_PATH, 1);
    registry.testInt(.RELNAX_Q8, 62);
    registry.testInt(.RELNAX_DT_PHASE2, 1);

    const q = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s * hq * hd), 1, .float32), 0.067)), 0.8), &.{ 1, hq, s, hd }), .bfloat16);
    const k = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(keys * hkv * hd), 1, .float32), 0.051)), 0.65), &.{ 1, hkv, keys, hd }), .bfloat16);
    const v = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(keys * hkv * hd), 1, .float32), 0.039)), 0.5), 0.4), &.{ 1, hkv, keys, hd }), .bfloat16);
    const st = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s * hq * d_rel), 1, .float32), 0.17)), 0.3), &.{ 1, s, hq, d_rel }), .bfloat16);
    const rel_proj = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_rel * r_ext), 1, .float32), 0.11)), 0.2), &.{ d_rel, r_ext }), .bfloat16);
    const relp = try kernels.relPadArray(&gr, rel_proj, .bfloat16);
    const sk = try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s * hq), 1, .float32), 0.09)), 1.2), 1.0), &.{ 1, s, hq });
    try ops.evalMany(&.{ q, k, v, st, relp, sk });

    for ([_]i32{ 6, 12 }) |gord| {
        for ([_]c_int{ 0, 1024 }) |win| {
            registry.testInt(.RELNAX_GRID, gord);
            var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(s), .keys = @intCast(keys), .global = win == 0, .sliding = win > 0 };
            const prev_f = registry.enter(&fwd);
            defer registry.leave(prev_f);
            _ = registry.take(.RELNAX_PATH);
            const q8_lv = registry.take(.RELNAX_Q8);

            const ref = try gr.astype((try runModeWithPreQ(&gr, hq, hkv, q, .{}, k, v, st, relp, sk, win, s, keys, r_ext, scale, 1, 7 | flag_interior_fast | flag_pair_k_pv, false, q8_lv, null)) orelse return error.MlxOpFailed, .float32);
            const got = try gr.astype((try runModeWithPreQ(&gr, hq, hkv, q, .{}, k, v, st, relp, sk, win, s, keys, r_ext, scale, 1, 12 | flag_interior_fast | flag_pair_k_pv, false, q8_lv, null)) orelse return error.MlxOpFailed, .float32);
            const got2 = try gr.astype((try runModeWithPreQ(&gr, hq, hkv, q, .{}, k, v, st, relp, sk, win, s, keys, r_ext, scale, 1, 12 | flag_interior_fast | flag_pair_k_pv, false, q8_lv, null)) orelse return error.MlxOpFailed, .float32);
            try ops.evalMany(&.{ ref, got, got2 });
            const ref_ptr = c.mlx_array_data_float32(.{ .ctx = ref.ctx }) orelse return error.MlxOpFailed;
            const got_ptr = c.mlx_array_data_float32(.{ .ctx = got.ctx }) orelse return error.MlxOpFailed;
            const got2_ptr = c.mlx_array_data_float32(.{ .ctx = got2.ctx }) orelse return error.MlxOpFailed;
            var diff_sq: f64 = 0.0;
            var ref_sq: f64 = 0.0;
            var max_abs: f64 = 0.0;
            for (0..mlx.mlx_array_size(ref)) |i| {
                try std.testing.expect(std.math.isFinite(got_ptr[i]));
                try std.testing.expectEqual(@as(u32, @bitCast(got_ptr[i])), @as(u32, @bitCast(got2_ptr[i])));
                const d = @as(f64, got_ptr[i]) - @as(f64, ref_ptr[i]);
                max_abs = @max(max_abs, @abs(d));
                diff_sq += d * d;
                ref_sq += @as(f64, ref_ptr[i]) * @as(f64, ref_ptr[i]);
            }
            const rel_l2 = if (ref_sq > 0.0) @sqrt(diff_sq / ref_sq) else @sqrt(diff_sq);
            std.debug.print("\nDT_PHASE2 grid={d} win={d}: max_abs={e:.3} rel_l2={e:.3} ref0={d:.4} got0={d:.4}\n", .{ gord, win, max_abs, rel_l2, ref_ptr[0], got_ptr[0] });
            try std.testing.expect(max_abs < 4e-3);
            try std.testing.expect(rel_l2 < 1e-3);
        }
    }
}

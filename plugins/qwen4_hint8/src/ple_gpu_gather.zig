//! Batched GPU zero-copy PLE n-gram table gather (`MLX_SERVE_QWEN4_PLE_GPU_GATHER=1`, `B >= 2`).
//!
//! Wraps `ple_table.EmbeddedBf16Table.held` (already 16 KB page-aligned via `mmap`) once as a zero-copy
//! Metal `uint64 [pages, 512]` buffer and dispatches ONE Metal kernel per round to compute the exact
//! integer n-gram hash + row lookup + BF16 RNE decode (`bf16`, `hint4l_g16_b128f`, `hint4xl_g16m8_b128f`)
//! across all `[B, W]` tree/linear tokens, bit-for-bit identical (0 ULP) to `ple.gatherEmbeddingTree`.

const std = @import("std");
const builtin = @import("builtin");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const log = kit.log;
const cmm = @import("common.zig");
const ple_table = @import("ple_table.zig");
const tnx = @import("turbonax");

const Array = cmm.Array;
const Stream = cmm.Stream;

/// One lane's tree/linear token batch for `gatherBatchGpu`.
pub const TreeGatherLane = struct {
    prev: [ple_table.MAX_NGRAM_SIZE]u32,
    prev_valid: bool,
    ids: []const u32,
    parents: []const i32,
};

var g_ple_gpu_gather_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_ple_gpu_solo_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)

/// Whether `MLX_SERVE_QWEN4_PLE_GPU_GATHER=1` is enabled (default `false` OFF until remote A/B verified).
pub fn pleGpuGatherEnabled() bool {
    const cached = g_ple_gpu_gather_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_PLE_GPU_GATHER")) |v|
        (v[0] == '1' or std.mem.eql(u8, std.mem.span(v), "true"))
    else
        false;
    g_ple_gpu_gather_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Test-only override for `g_ple_gpu_gather_flag` (`0`=unset, `1`=on, `2`=off); returns previous raw state.
pub fn setPleGpuGatherOverrideForTest(val: u8) u8 {
    return g_ple_gpu_gather_flag.swap(val, .monotonic);
}

/// Whether `MLX_SERVE_QWEN4_PLE_GPU_SOLO=1` is enabled for `B=1` solo GPU PLE gather (default `false` OFF).
pub fn pleGpuSoloEnabled() bool {
    const cached = g_ple_gpu_solo_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_PLE_GPU_SOLO")) |v| blk_s: {
        const trimmed = std.mem.trim(u8, std.mem.span(v), " \t\r\n");
        break :blk_s std.mem.eql(u8, trimmed, "1") or std.ascii.eqlIgnoreCase(trimmed, "true");
    } else false;
    g_ple_gpu_solo_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Test-only override for `g_ple_gpu_solo_flag` (`0`=unset, `1`=on, `2`=off); returns previous raw state.
pub fn setPleGpuSoloOverrideForTest(val: u8) u8 {
    return g_ple_gpu_solo_flag.swap(val, .monotonic);
}

const WRAP_ROW_BYTES: usize = 4096;
const WRAP_ELEM_BYTES: usize = @sizeOf(u64);
const WRAP_ROW_ELEMS: usize = WRAP_ROW_BYTES / WRAP_ELEM_BYTES;
const MAX_WRAP_SLOTS: usize = 8;

const WrapToken = struct {
    armed: bool = false,
    fired: bool = false,
};

fn onWrapRelease(payload: ?*anyopaque) callconv(.c) void {
    const tok: *WrapToken = @ptrCast(@alignCast(payload orelse return));
    if (!tok.armed) {
        tok.fired = true;
        return;
    }
    std.heap.page_allocator.destroy(tok);
}

const WrapEntry = struct {
    held_ptr: usize = 0,
    held_len: usize = 0,
    arr: Array = .{ .ctx = null },
    declined: bool = false,
};

var g_wrap_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_wrap_entries: [MAX_WRAP_SLOTS]WrapEntry = @splat(.{});
var g_wrap_next_evict: usize = 0;
var g_wrap_engaged_logged: std.atomic.Value(bool) = .init(false);
var g_wrap_declined_logged: std.atomic.Value(bool) = .init(false);

/// Release any cached zero-copy GPU wrapper for `table.held`. Must be called before `table.unhold()` / `table.close()`
/// when the GPU gather path was used on `table`.
pub fn releaseGpuTableWrap(table: *const ple_table.EmbeddedBf16Table) void {
    const ptr_key: usize = if (table.held.len > 0) @intFromPtr(table.held.ptr) else return;
    const len_key: usize = table.held.len;
    var to_free: Array = .{ .ctx = null };
    {
        _ = std.c.pthread_mutex_lock(&g_wrap_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_wrap_mu);
        for (&g_wrap_entries) |*ent| {
            if (ent.held_ptr == ptr_key and ent.held_len == len_key) {
                to_free = ent.arr;
                ent.* = .{};
                break;
            }
        }
    }
    cmm.freeArr(&to_free);
}

/// Release all cached zero-copy GPU table wrappers.
pub fn releaseAllGpuTableWraps() void {
    var to_free: [MAX_WRAP_SLOTS]Array = @splat(.{ .ctx = null });
    {
        _ = std.c.pthread_mutex_lock(&g_wrap_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_wrap_mu);
        for (&g_wrap_entries, 0..) |*ent, idx| {
            to_free[idx] = ent.arr;
            ent.* = .{};
        }
    }
    for (&to_free) |*a| cmm.freeArr(a);
}

fn getOrWrapResidentTable(table: *const ple_table.EmbeddedBf16Table) !?Array {
    if (comptime builtin.os.tag == .windows) return null;
    if (table.held.len == 0) return null;
    const ptr_key = @intFromPtr(table.held.ptr);
    const len_key = table.held.len;

    {
        _ = std.c.pthread_mutex_lock(&g_wrap_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_wrap_mu);
        for (&g_wrap_entries) |*ent| {
            if (ent.held_ptr == ptr_key and ent.held_len == len_key) {
                if (ent.declined or ent.arr.ctx == null) return null;
                return try cmm.cloneArr(ent.arr);
            }
        }
    }

    const page = std.heap.pageSize();
    const max_buf: usize = mlx.maxBufferLength();
    const aligned_ok = page > 0 and (ptr_key % page) == 0 and len_key >= WRAP_ROW_BYTES and (len_key % WRAP_ROW_BYTES) == 0;
    // Wrap as `uint64 [pages, 512]` (8 B/elem) so large resident PLE tables (e.g. 11.33 GiB HINT4XL,
    // 22+ GiB BF16) stay well below Quicksilver's `op_contract.index_limit` (`maxInt(u32)` elements,
    // i.e. 32 GiB at 8 B/elem vs 4 GiB at `uint8`). Also guarantees `>= 512` elements so `table` is
    // always bound in `device` address space (`>= MAX_CONSTANT_ARRAY_SIZE`).
    const n_elems_u64 = len_key / WRAP_ELEM_BYTES;
    const size_ok = (len_key / WRAP_ROW_BYTES) <= std.math.maxInt(c_int) and
        n_elems_u64 <= std.math.maxInt(u32) and
        (max_buf == 0 or len_key <= max_buf);
    if (!aligned_ok or !size_ok) {
        if (!g_wrap_declined_logged.swap(true, .monotonic)) {
            log.warn(
                "[qwen4_hint8] ple gpu gather declined (aligned={} len={d} max_buf={d}); falling back to CPU\n",
                .{ aligned_ok, len_key, max_buf },
            );
        }
        recordWrapDeclined(ptr_key, len_key);
        return null;
    }

    const tok = try std.heap.page_allocator.create(WrapToken);
    tok.* = .{};
    const shape = [_]c_int{ @intCast(len_key / WRAP_ROW_BYTES), @intCast(WRAP_ROW_ELEMS) };
    const arr = mlx.mlx_array_new_data_managed_payload(
        @ptrCast(table.held.ptr),
        &shape,
        2,
        .uint64,
        tok,
        onWrapRelease,
    );
    if (arr.ctx == null or tok.fired) {
        if (arr.ctx != null) _ = mlx.mlx_array_free(arr);
        std.heap.page_allocator.destroy(tok);
        if (!g_wrap_declined_logged.swap(true, .monotonic)) {
            log.warn("[qwen4_hint8] ple gpu gather declined (Metal refused no-copy wrap for {d} B); falling back to CPU\n", .{len_key});
        }
        recordWrapDeclined(ptr_key, len_key);
        return null;
    }
    tok.armed = true;

    const cloned = cmm.cloneArr(arr) catch |e| {
        _ = mlx.mlx_array_free(arr);
        return e;
    };

    var evicted: Array = .{ .ctx = null };
    {
        _ = std.c.pthread_mutex_lock(&g_wrap_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_wrap_mu);
        var slot_idx: ?usize = null;
        for (&g_wrap_entries, 0..) |*ent, idx| {
            if (ent.held_ptr == ptr_key and ent.held_len == len_key) {
                // Concurrent wrap won the race: drop our fresh handle and use theirs if live.
                if (!ent.declined and ent.arr.ctx != null) {
                    evicted = arr;
                    slot_idx = null;
                    break;
                }
                slot_idx = idx;
                break;
            }
            if (ent.held_ptr == 0 and slot_idx == null) slot_idx = idx;
        }
        if (evicted.ctx == null) {
            const dst_idx = slot_idx orelse blk_ev: {
                const pick = g_wrap_next_evict;
                g_wrap_next_evict = (g_wrap_next_evict + 1) % MAX_WRAP_SLOTS;
                evicted = g_wrap_entries[pick].arr;
                break :blk_ev pick;
            };
            g_wrap_entries[dst_idx] = .{
                .held_ptr = ptr_key,
                .held_len = len_key,
                .arr = arr,
                .declined = false,
            };
        }
    }
    cmm.freeArr(&evicted);

    if (!g_wrap_engaged_logged.swap(true, .monotonic)) {
        const gib: f64 = @as(f64, @floatFromInt(len_key)) / 1073741824.0;
        log.info(
            "[qwen4_hint8] engaged GPU zero-copy PLE table gather ({s}, {d:.2} GiB resident buffer)\n",
            .{ table.format.label(), gib },
        );
    }
    return cloned;
}

fn recordWrapDeclined(ptr_key: usize, len_key: usize) void {
    var evicted: Array = .{ .ctx = null };
    {
        _ = std.c.pthread_mutex_lock(&g_wrap_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_wrap_mu);
        var slot_idx: ?usize = null;
        for (&g_wrap_entries, 0..) |*ent, idx| {
            if (ent.held_ptr == ptr_key and ent.held_len == len_key) {
                evicted = ent.arr;
                ent.* = .{ .held_ptr = ptr_key, .held_len = len_key, .declined = true };
                slot_idx = idx;
                break;
            }
            if (ent.held_ptr == 0 and slot_idx == null) slot_idx = idx;
        }
        if (slot_idx == null) {
            const pick = g_wrap_next_evict;
            g_wrap_next_evict = (g_wrap_next_evict + 1) % MAX_WRAP_SLOTS;
            evicted = g_wrap_entries[pick].arr;
            g_wrap_entries[pick] = .{ .held_ptr = ptr_key, .held_len = len_key, .declined = true };
        } else if (g_wrap_entries[slot_idx.?].held_ptr == 0) {
            g_wrap_entries[slot_idx.?] = .{ .held_ptr = ptr_key, .held_len = len_key, .declined = true };
        }
    }
    cmm.freeArr(&evicted);
}

// `params` int64 layout read by the Metal kernel:
//   [0] total_tokens
//   [1] n_heads
//   [2] heads_per_ngram
//   [3] ngram_size
//   [4] eos
//   [5] dim
//   [6] row_bytes
//   [7] format_code (0=bf16, 1=hint4l_g16_b128f, 2=hint4xl_g16m8_b128f)
//   [8..16) multipliers[0..MAX_NGRAM_SIZE]
//   [16..48) vocab[0..MAX_HEADS]
//   [48..80) offsets[0..MAX_HEADS]
const P_MULT: usize = 8;
const P_VOCAB: usize = P_MULT + ple_table.MAX_NGRAM_SIZE;
const P_OFFSETS: usize = P_VOCAB + ple_table.MAX_HEADS;
const P_LEN: usize = P_OFFSETS + ple_table.MAX_HEADS;
const P_DEV_W: usize = P_LEN;
const P_DEV_LEN: usize = P_LEN + 1;

comptime {
    std.debug.assert(P_MULT == 8 and P_VOCAB == 16 and P_OFFSETS == 48 and P_LEN == 80 and P_DEV_LEN == 81);
}

const PLE_HELPER_HEADER =
    \\template <typename Buf>
    \\static inline ushort q4_ple_u16(Buf b, ulong o) {
    \\  return ushort(b[o]) | ushort(ushort(b[o + 1ul]) << 8);
    \\}
    \\template <typename Buf>
    \\static inline uint q4_ple_u32(Buf b, ulong o) {
    \\  return uint(b[o]) | (uint(b[o + 1ul]) << 8) | (uint(b[o + 2ul]) << 16) | (uint(b[o + 3ul]) << 24);
    \\}
    \\
;

const PLE_GPU_GATHER_HEADER: [:0]const u8 = tnx.hint4l.moe.LUT_HEADER ++ "\n" ++ PLE_HELPER_HEADER;

// 1 simdgroup (32 threads) per (t_flat, head) output row; 4 simdgroups (128 threads) per threadgroup.
// Lane 0 computes the exact 64-bit hash + Euclidean modulo once per row and broadcasts to all 32 lanes.
// All array accesses use direct subscripting / template helpers (zero `const device T*` casts on small arrays).
const PLE_GPU_GATHER_SOURCE: [*:0]const u8 =
    \\// @qs_write_inputs: none
    \\const device uchar* tb = reinterpret_cast<const device uchar*>(table);
    \\const uint sg_global = thread_position_in_grid.x >> 5;
    \\const uint lane = thread_index_in_simdgroup;
    \\const ulong total_toks = ulong(params[0]);
    \\const ulong nh = ulong(params[1]);
    \\const ulong total_rows_out = total_toks * nh;
    \\if (ulong(sg_global) >= total_rows_out) return;
    \\
    \\const ulong t_flat = ulong(sg_global) / nh;
    \\const ulong h = ulong(sg_global) % nh;
    \\const ulong hpn = ulong(params[2]);
    \\const ulong ngram_sz = ulong(params[3]);
    \\const uint eos = uint(params[4]);
    \\const ulong dim = ulong(params[5]);
    \\const ulong row_bytes = ulong(params[6]);
    \\const long fmt = params[7];
    \\
    \\uint row_lo = 0u;
    \\uint row_hi = 0u;
    \\if (lane == 0u) {
    \\  const ulong tok_base = t_flat * ngram_sz;
    \\  ulong mixed = ulong(toks[tok_base]) * ulong(params[8]);
    \\  bool cut = false;
    \\  const ulong order = 2ul + h / hpn;
    \\  for (ulong pos = 1ul; pos < order; ++pos) {
    \\    const uint ptok = toks[tok_base + pos];
    \\    cut = cut || (ptok == eos);
    \\    mixed ^= ulong(cut ? eos : ptok) * ulong(params[8ul + pos]);
    \\  }
    \\  const long vocab = params[16ul + h];
    \\  long r = long(mixed) % vocab;
    \\  if (r < 0l) r += vocab;
    \\  const ulong row_id = ulong(r + params[48ul + h]);
    \\  row_lo = uint(row_id);
    \\  row_hi = uint(row_id >> 32);
    \\}
    \\row_lo = simd_broadcast(row_lo, ushort(0));
    \\row_hi = simd_broadcast(row_hi, ushort(0));
    \\const ulong row_id = (ulong(row_hi) << 32) | ulong(row_lo);
    \\const ulong row_off = row_id * row_bytes;
    \\const ulong out_base = (t_flat * nh + h) * dim;
    \\
    \\if (fmt == 0l) {
    \\  for (uint i = lane; i < uint(dim); i += 32u) {
    \\    const ushort q16 = q4_ple_u16(tb, row_off + ulong(i) * 2ul);
    \\    out[out_base + ulong(i)] = as_type<bfloat>(q16);
    \\  }
    \\} else {
    \\  uint sc_bits = 0u;
    \\  uint sel_word = 0u;
    \\  if (lane == 0u) {
    \\    if (fmt == 1l) {
    \\      sel_word = q4_ple_u32(tb, row_off + 64ul);
    \\      sc_bits = q4_ple_u32(tb, row_off + 68ul);
    \\    } else {
    \\      sc_bits = q4_ple_u32(tb, row_off + 72ul);
    \\    }
    \\  }
    \\  sc_bits = simd_broadcast(sc_bits, ushort(0));
    \\  sel_word = simd_broadcast(sel_word, ushort(0));
    \\  const float sc = as_type<float>(sc_bits);
    \\  for (uint i = lane; i < uint(dim); i += 32u) {
    \\    const uint g = i >> 4;
    \\    const uint cb = uint(tb[row_off + ulong(i >> 1)]);
    \\    const uint code = ((i & 1u) == 0u) ? (cb & 0xFu) : (cb >> 4);
    \\    int8_t lv_i8;
    \\    if (fmt == 1l) {
    \\      const uint lr = (sel_word >> (4u * g)) & 0xFu;
    \\      lv_i8 = HINT4_LUT_G16[(lr << 4) + code];
    \\    } else {
    \\      const uint lr = uint(tb[row_off + 64ul + ulong(g)]);
    \\      lv_i8 = HINT4_LUT_G16_M8[(lr << 4) + code];
    \\    }
    \\    const uint u = as_type<uint>(sc * float(lv_i8));
    \\    const ushort q16 = ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    \\    out[out_base + ulong(i)] = as_type<bfloat>(q16);
    \\  }
    \\}
    \\
;

// Device-ID variant for M3 lazy batched draft: Lane 0 builds each linear-chain n-gram directly
// from unevaluated device `ids_2d [B, W] int32` + host-uploaded `prev_hist [B, ngram_sz - 1] uint32`
// (pre-filled with `eos` when `!prev_valid`). 0-ULP bit-for-bit identical to `PLE_GPU_GATHER_SOURCE`.
const PLE_GPU_GATHER_DEVICE_IDS_SOURCE: [*:0]const u8 =
    \\// @qs_write_inputs: none
    \\const device uchar* tb = reinterpret_cast<const device uchar*>(table);
    \\const uint sg_global = thread_position_in_grid.x >> 5;
    \\const uint lane = thread_index_in_simdgroup;
    \\const ulong total_toks = ulong(params[0]);
    \\const ulong nh = ulong(params[1]);
    \\const ulong total_rows_out = total_toks * nh;
    \\if (ulong(sg_global) >= total_rows_out) return;
    \\
    \\const ulong t_flat = ulong(sg_global) / nh;
    \\const ulong h = ulong(sg_global) % nh;
    \\const ulong hpn = ulong(params[2]);
    \\const ulong ngram_sz = ulong(params[3]);
    \\const uint eos = uint(params[4]);
    \\const ulong dim = ulong(params[5]);
    \\const ulong row_bytes = ulong(params[6]);
    \\const long fmt = params[7];
    \\const ulong w_len = ulong(params[80]);
    \\
    \\uint row_lo = 0u;
    \\uint row_hi = 0u;
    \\if (lane == 0u) {
    \\  const ulong b = t_flat / w_len;
    \\  const ulong ti = t_flat % w_len;
    \\  const ulong ctx_len = ngram_sz - 1ul;
    \\  const ulong id_base = b * w_len;
    \\  const ulong prev_base = b * ctx_len;
    \\  const uint tok0 = uint(ids_2d[id_base + ti]);
    \\  ulong mixed = ulong(tok0) * ulong(params[8]);
    \\  bool cut = false;
    \\  const ulong order = 2ul + h / hpn;
    \\  for (ulong pos = 1ul; pos < order; ++pos) {
    \\    const uint ptok = (ti >= pos)
    \\        ? uint(ids_2d[id_base + ti - pos])
    \\        : prev_hist[prev_base + ctx_len + ti - pos];
    \\    cut = cut || (ptok == eos);
    \\    mixed ^= ulong(cut ? eos : ptok) * ulong(params[8ul + pos]);
    \\  }
    \\  const long vocab = params[16ul + h];
    \\  long r = long(mixed) % vocab;
    \\  if (r < 0l) r += vocab;
    \\  const ulong row_id = ulong(r + params[48ul + h]);
    \\  row_lo = uint(row_id);
    \\  row_hi = uint(row_id >> 32);
    \\}
    \\row_lo = simd_broadcast(row_lo, ushort(0));
    \\row_hi = simd_broadcast(row_hi, ushort(0));
    \\const ulong row_id = (ulong(row_hi) << 32) | ulong(row_lo);
    \\const ulong row_off = row_id * row_bytes;
    \\const ulong out_base = (t_flat * nh + h) * dim;
    \\
    \\if (fmt == 0l) {
    \\  for (uint i = lane; i < uint(dim); i += 32u) {
    \\    const ushort q16 = q4_ple_u16(tb, row_off + ulong(i) * 2ul);
    \\    out[out_base + ulong(i)] = as_type<bfloat>(q16);
    \\  }
    \\} else {
    \\  uint sc_bits = 0u;
    \\  uint sel_word = 0u;
    \\  if (lane == 0u) {
    \\    if (fmt == 1l) {
    \\      sel_word = q4_ple_u32(tb, row_off + 64ul);
    \\      sc_bits = q4_ple_u32(tb, row_off + 68ul);
    \\    } else {
    \\      sc_bits = q4_ple_u32(tb, row_off + 72ul);
    \\    }
    \\  }
    \\  sc_bits = simd_broadcast(sc_bits, ushort(0));
    \\  sel_word = simd_broadcast(sel_word, ushort(0));
    \\  const float sc = as_type<float>(sc_bits);
    \\  for (uint i = lane; i < uint(dim); i += 32u) {
    \\    const uint g = i >> 4;
    \\    const uint cb = uint(tb[row_off + ulong(i >> 1)]);
    \\    const uint code = ((i & 1u) == 0u) ? (cb & 0xFu) : (cb >> 4);
    \\    int8_t lv_i8;
    \\    if (fmt == 1l) {
    \\      const uint lr = (sel_word >> (4u * g)) & 0xFu;
    \\      lv_i8 = HINT4_LUT_G16[(lr << 4) + code];
    \\    } else {
    \\      const uint lr = uint(tb[row_off + 64ul + ulong(g)]);
    \\      lv_i8 = HINT4_LUT_G16_M8[(lr << 4) + code];
    \\    }
    \\    const uint u = as_type<uint>(sc * float(lv_i8));
    \\    const ushort q16 = ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    \\    out[out_base + ulong(i)] = as_type<bfloat>(q16);
    \\  }
    \\}
    \\
;

// Fork-aware device-ID variant for Splash Tree Stage B (`W <= 4` depth-1 fork tree):
// Walks `parent[cur]` per lane mode (`0=LINEAR [-1,0,1,2]`, `1=FORK2 [-1,0,1,0]`, `2=FORK3 [-1,0,0,0]`)
// before falling back to `prev_hist`. 0-ULP bit-for-bit identical to `PLE_GPU_GATHER_SOURCE`.
const PLE_GPU_GATHER_DEVICE_IDS_FORK_SOURCE: [*:0]const u8 =
    \\// @qs_write_inputs: none
    \\const device uchar* tb = reinterpret_cast<const device uchar*>(table);
    \\const uint sg_global = thread_position_in_grid.x >> 5;
    \\const uint lane = thread_index_in_simdgroup;
    \\const ulong total_toks = ulong(params[0]);
    \\const ulong nh = ulong(params[1]);
    \\const ulong total_rows_out = total_toks * nh;
    \\if (ulong(sg_global) >= total_rows_out) return;
    \\
    \\const ulong t_flat = ulong(sg_global) / nh;
    \\const ulong h = ulong(sg_global) % nh;
    \\const ulong hpn = ulong(params[2]);
    \\const ulong ngram_sz = ulong(params[3]);
    \\const uint eos = uint(params[4]);
    \\const ulong dim = ulong(params[5]);
    \\const ulong row_bytes = ulong(params[6]);
    \\const long fmt = params[7];
    \\const ulong w_len = ulong(params[80]);
    \\
    \\uint row_lo = 0u;
    \\uint row_hi = 0u;
    \\if (lane == 0u) {
    \\  const ulong b = t_flat / w_len;
    \\  const ulong ti = t_flat % w_len;
    \\  const ulong ctx_len = ngram_sz - 1ul;
    \\  const ulong id_base = b * w_len;
    \\  const ulong prev_base = b * ctx_len;
    \\  const int raw_mode = lane_modes[b];
    \\  const int mode = (raw_mode == 1 || raw_mode == 2) ? raw_mode : 0;
    \\  const uint tok0 = uint(ids_2d[id_base + ti]);
    \\  ulong mixed = ulong(tok0) * ulong(params[8]);
    \\  bool cut = false;
    \\  const ulong order = 2ul + h / hpn;
    \\  int cur = int(ti);
    \\  ulong hist_off = 0ul;
    \\  for (ulong pos = 1ul; pos < order; ++pos) {
    \\    if (cur >= 0) {
    \\      cur = (cur == 0) ? -1
    \\          : ((cur == 1) ? 0
    \\          : ((cur == 2) ? ((mode == 2) ? 0 : 1)
    \\          : ((mode == 0) ? 2 : 0)));
    \\    }
    \\    uint ptok;
    \\    if (cur >= 0) {
    \\      ptok = uint(ids_2d[id_base + ulong(cur)]);
    \\    } else {
    \\      hist_off += 1ul;
    \\      ptok = prev_hist[prev_base + ctx_len - hist_off];
    \\    }
    \\    cut = cut || (ptok == eos);
    \\    mixed ^= ulong(cut ? eos : ptok) * ulong(params[8ul + pos]);
    \\  }
    \\  const long vocab = params[16ul + h];
    \\  long r = long(mixed) % vocab;
    \\  if (r < 0l) r += vocab;
    \\  const ulong row_id = ulong(r + params[48ul + h]);
    \\  row_lo = uint(row_id);
    \\  row_hi = uint(row_id >> 32);
    \\}
    \\row_lo = simd_broadcast(row_lo, ushort(0));
    \\row_hi = simd_broadcast(row_hi, ushort(0));
    \\const ulong row_id = (ulong(row_hi) << 32) | ulong(row_lo);
    \\const ulong row_off = row_id * row_bytes;
    \\const ulong out_base = (t_flat * nh + h) * dim;
    \\
    \\if (fmt == 0l) {
    \\  for (uint i = lane; i < uint(dim); i += 32u) {
    \\    const ushort q16 = q4_ple_u16(tb, row_off + ulong(i) * 2ul);
    \\    out[out_base + ulong(i)] = as_type<bfloat>(q16);
    \\  }
    \\} else {
    \\  uint sc_bits = 0u;
    \\  uint sel_word = 0u;
    \\  if (lane == 0u) {
    \\    if (fmt == 1l) {
    \\      sel_word = q4_ple_u32(tb, row_off + 64ul);
    \\      sc_bits = q4_ple_u32(tb, row_off + 68ul);
    \\    } else {
    \\      sc_bits = q4_ple_u32(tb, row_off + 72ul);
    \\    }
    \\  }
    \\  sc_bits = simd_broadcast(sc_bits, ushort(0));
    \\  sel_word = simd_broadcast(sel_word, ushort(0));
    \\  const float sc = as_type<float>(sc_bits);
    \\  for (uint i = lane; i < uint(dim); i += 32u) {
    \\    const uint g = i >> 4;
    \\    const uint cb = uint(tb[row_off + ulong(i >> 1)]);
    \\    const uint code = ((i & 1u) == 0u) ? (cb & 0xFu) : (cb >> 4);
    \\    int8_t lv_i8;
    \\    if (fmt == 1l) {
    \\      const uint lr = (sel_word >> (4u * g)) & 0xFu;
    \\      lv_i8 = HINT4_LUT_G16[(lr << 4) + code];
    \\    } else {
    \\      const uint lr = uint(tb[row_off + 64ul + ulong(g)]);
    \\      lv_i8 = HINT4_LUT_G16_M8[(lr << 4) + code];
    \\    }
    \\    const uint u = as_type<uint>(sc * float(lv_i8));
    \\    const ushort q16 = ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    \\    out[out_base + ulong(i)] = as_type<bfloat>(q16);
    \\  }
    \\}
    \\
;

const GatherCfgKey = struct {
    total_toks: c_int,
    emb_dim: c_int,
    grid_x: c_int,
};

var g_kern_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_gather_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g_gather_dev_ids_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g_gather_dev_ids_fork_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g_gather_cfgs: std.AutoHashMapUnmanaged(GatherCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn getOrCreateGatherConfig(total_toks: c_int, emb_dim: c_int, grid_x: c_int) !mlx.mlx_fast_metal_kernel_config {
    const key = GatherCfgKey{
        .total_toks = total_toks,
        .emb_dim = emb_dim,
        .grid_x = grid_x,
    };
    _ = std.c.pthread_mutex_lock(&g_kern_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_kern_mu);
    if (g_gather_cfgs.get(key)) |cached| return cached;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const out_shape = [_]c_int{ 1, total_toks, emb_dim };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_shape, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try g_gather_cfgs.put(std.heap.c_allocator, key, cfg);
    return cfg;
}

fn getGatherKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_kern_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_kern_mu);
    if (g_gather_kernel) |k| return k;
    const in_names = [_][*:0]const u8{ "table", "toks", "params" };
    const out_names = [_][*:0]const u8{"out"};
    const ins = mlx.mlx_vector_string_new_data(&in_names, in_names.len);
    defer _ = mlx.mlx_vector_string_free(ins);
    const outs = mlx.mlx_vector_string_new_data(&out_names, out_names.len);
    defer _ = mlx.mlx_vector_string_free(outs);
    const k = mlx.mlx_fast_metal_kernel_new(
        "qwen4_ple_batch_gpu_gather",
        ins,
        outs,
        PLE_GPU_GATHER_SOURCE,
        PLE_GPU_GATHER_HEADER.ptr,
        true,
        false,
    );
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    g_gather_kernel = k;
    return k;
}

fn getGatherDeviceIdsKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_kern_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_kern_mu);
    if (g_gather_dev_ids_kernel) |k| return k;
    const in_names = [_][*:0]const u8{ "table", "ids_2d", "prev_hist", "params" };
    const out_names = [_][*:0]const u8{"out"};
    const ins = mlx.mlx_vector_string_new_data(&in_names, in_names.len);
    defer _ = mlx.mlx_vector_string_free(ins);
    const outs = mlx.mlx_vector_string_new_data(&out_names, out_names.len);
    defer _ = mlx.mlx_vector_string_free(outs);
    const k = mlx.mlx_fast_metal_kernel_new(
        "qwen4_ple_batch_gpu_gather_dev_ids",
        ins,
        outs,
        PLE_GPU_GATHER_DEVICE_IDS_SOURCE,
        PLE_GPU_GATHER_HEADER.ptr,
        true,
        false,
    );
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    g_gather_dev_ids_kernel = k;
    return k;
}

fn getGatherDeviceIdsForkKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_kern_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_kern_mu);
    if (g_gather_dev_ids_fork_kernel) |k| return k;
    const in_names = [_][*:0]const u8{ "table", "ids_2d", "prev_hist", "lane_modes", "params" };
    const out_names = [_][*:0]const u8{"out"};
    const ins = mlx.mlx_vector_string_new_data(&in_names, in_names.len);
    defer _ = mlx.mlx_vector_string_free(ins);
    const outs = mlx.mlx_vector_string_new_data(&out_names, out_names.len);
    defer _ = mlx.mlx_vector_string_free(outs);
    const k = mlx.mlx_fast_metal_kernel_new(
        "qwen4_ple_batch_gpu_gather_dev_ids_fork",
        ins,
        outs,
        PLE_GPU_GATHER_DEVICE_IDS_FORK_SOURCE,
        PLE_GPU_GATHER_HEADER.ptr,
        true,
        false,
    );
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    g_gather_dev_ids_fork_kernel = k;
    return k;
}

fn formatCode(fmt: ple_table.RowFormat) i64 {
    return switch (fmt) {
        .bf16 => 0,
        .hint4l_g16_b128f => 1,
        .hint4xl_g16m8_b128f => 2,
    };
}

/// Core batched/solo GPU PLE gather (`lanes.len >= 2` gated by `pleGpuGatherEnabled()`,
/// `lanes.len == 1` gated by `pleGpuSoloEnabled()`; `bypass_flag` used by parity test).
pub fn gatherBatchGpuImpl(
    allocator: std.mem.Allocator,
    hash: *const ple_table.NgramHash,
    table: *const ple_table.EmbeddedBf16Table,
    lanes: []const TreeGatherLane,
    bypass_flag: bool,
    s: Stream,
) !?Array {
    if (lanes.len == 0 or !mlx.streamIsGpu(s)) return null;
    if (!bypass_flag) {
        if (lanes.len == 1) {
            if (!pleGpuSoloEnabled()) return null;
        } else {
            if (!pleGpuGatherEnabled()) return null;
        }
    }
    if (!table.isHeld() or table.dim == 0) return null;

    const ngram_sz: usize = hash.ngram_size;
    const ctx_len: usize = ngram_sz - 1;
    const nh: usize = hash.n_heads;
    const dim_u: usize = table.dim;
    const emb_dim: usize = nh * dim_u;
    if (ngram_sz < 2 or ngram_sz > ple_table.MAX_NGRAM_SIZE or nh == 0 or nh > ple_table.MAX_HEADS) return null;

    var total_toks: usize = 0;
    for (lanes) |ln| {
        if (ln.ids.len != ln.parents.len) return error.InvalidPleTreeLane;
        total_toks += ln.ids.len;
    }
    if (total_toks == 0) return null;
    if (total_toks > std.math.maxInt(c_int) or emb_dim > std.math.maxInt(c_int)) return null;
    const total_rows_out: usize = total_toks * nh;
    const n_tgs: usize = (total_rows_out + 3) / 4;
    if (n_tgs * 128 > std.math.maxInt(c_int)) return null;

    const tbl_arr = (try getOrWrapResidentTable(table)) orelse return null;
    defer _ = mlx.mlx_array_free(tbl_arr);

    const toks_len: usize = total_toks * ngram_sz;
    var stack_toks: [8192]u32 = undefined;
    const heap_toks: ?[]u32 = if (toks_len > stack_toks.len) try allocator.alloc(u32, toks_len) else null;
    defer if (heap_toks) |hb| allocator.free(hb);
    const toks_buf: []u32 = heap_toks orelse stack_toks[0..toks_len];

    var t_flat: usize = 0;
    for (lanes) |ln| {
        const prev_base: [ple_table.MAX_NGRAM_SIZE]u32 = if (ln.prev_valid) ln.prev else @splat(hash.eos);
        for (0..ln.ids.len) |ti| {
            var node_prev: [ple_table.MAX_NGRAM_SIZE]u32 = @splat(0);
            var filled: usize = 0;
            var p: i32 = ln.parents[ti];
            while (p >= 0 and filled < ctx_len) {
                node_prev[ctx_len - 1 - filled] = ln.ids[@intCast(p)];
                filled += 1;
                p = ln.parents[@intCast(p)];
            }
            if (filled < ctx_len) {
                const need = ctx_len - filled;
                for (0..need) |j| node_prev[j] = prev_base[filled + j];
            }
            const dst = toks_buf[t_flat * ngram_sz ..][0..ngram_sz];
            dst[0] = ln.ids[ti];
            for (1..ngram_sz) |pos| {
                dst[pos] = node_prev[ctx_len - pos];
            }
            t_flat += 1;
        }
    }

    var p_buf: [P_LEN]i64 = @splat(0);
    p_buf[0] = @intCast(total_toks);
    p_buf[1] = @intCast(nh);
    p_buf[2] = @intCast(hash.heads_per_ngram);
    p_buf[3] = @intCast(ngram_sz);
    p_buf[4] = @intCast(hash.eos);
    p_buf[5] = @intCast(dim_u);
    p_buf[6] = @intCast(table.rowBytes());
    p_buf[7] = formatCode(table.format);
    @memcpy(p_buf[P_MULT .. P_MULT + ple_table.MAX_NGRAM_SIZE], &hash.multipliers);
    @memcpy(p_buf[P_VOCAB .. P_VOCAB + ple_table.MAX_HEADS], &hash.vocab);
    @memcpy(p_buf[P_OFFSETS .. P_OFFSETS + ple_table.MAX_HEADS], &hash.offsets);

    const toks_shape = [_]c_int{ @intCast(total_toks), @intCast(ngram_sz) };
    const toks_arr = mlx.mlx_array_new_data(toks_buf.ptr, &toks_shape, 2, .uint32);
    defer _ = mlx.mlx_array_free(toks_arr);

    const params_arr = mlx.mlx_array_new_data(&p_buf, &[_]c_int{P_LEN}, 1, .int64);
    defer _ = mlx.mlx_array_free(params_arr);

    const kern = try getGatherKernel();
    const cfg = try getOrCreateGatherConfig(@intCast(total_toks), @intCast(emb_dim), @intCast(n_tgs * 128));

    const ins_data = [_]Array{ tbl_arr, toks_arr, params_arr };
    const ins_vec = mlx.mlx_vector_array_new_data(&ins_data, ins_data.len);
    defer _ = mlx.mlx_vector_array_free(ins_vec);
    var outs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs_vec, kern, ins_vec, cfg, s));

    var out_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_arr);
    try mlx.check(mlx.mlx_vector_array_get(&out_arr, outs_vec, 0));
    return out_arr;
}

/// Batched/solo GPU zero-copy PLE table gather (`lanes.len >= 2` gated on `MLX_SERVE_QWEN4_PLE_GPU_GATHER=1`;
/// `lanes.len == 1` gated on `MLX_SERVE_QWEN4_PLE_GPU_SOLO=1`).
/// Returns `[1, sum_k lanes[k].ids.len, n_heads * dim]` bf16, or `null` to fall back to CPU gather.
pub fn gatherBatchGpu(
    allocator: std.mem.Allocator,
    hash: *const ple_table.NgramHash,
    table: *const ple_table.EmbeddedBf16Table,
    lanes: []const TreeGatherLane,
    s: Stream,
) !?Array {
    return gatherBatchGpuImpl(allocator, hash, table, lanes, false, s);
}

/// Whether `gatherBatchGpuDeviceIds` can execute zero-copy on GPU for `(hash, table, s)`.
pub fn canGatherDeviceIdsGpu(
    hash: *const ple_table.NgramHash,
    table: *const ple_table.EmbeddedBf16Table,
    s: Stream,
) bool {
    if (!mlx.streamIsGpu(s) or !table.isHeld() or table.dim == 0) return false;
    const ngram_sz: usize = hash.ngram_size;
    const nh: usize = hash.n_heads;
    if (ngram_sz < 2 or ngram_sz > ple_table.MAX_NGRAM_SIZE or nh == 0 or nh > ple_table.MAX_HEADS) return false;
    const tbl_opt = getOrWrapResidentTable(table) catch return false;
    if (tbl_opt) |tbl_arr| {
        _ = mlx.mlx_array_free(tbl_arr);
        return true;
    }
    return false;
}

/// Device-ID batched GPU zero-copy PLE gather for M3 lazy draft (`ids_2d [B, W] int32/uint32` on device,
/// `prev_hist [B * (ngram_sz - 1)] u32` on host with `eos` pre-filled when `!prev_valid`).
/// Returns `[1, B * W, n_heads * dim]` bf16 (0-ULP bit-for-bit identical to `gatherBatchGpu`), or `null` if unavailable.
pub fn gatherBatchGpuDeviceIds(
    hash: *const ple_table.NgramHash,
    table: *const ple_table.EmbeddedBf16Table,
    ids_2d: Array,
    prev_hist: []const u32,
    b_cnt: usize,
    w_len: usize,
    s: Stream,
) !?Array {
    if (b_cnt < 2 or w_len == 0 or !mlx.streamIsGpu(s)) return null;
    if (!table.isHeld() or table.dim == 0) return null;

    const ngram_sz: usize = hash.ngram_size;
    const ctx_len: usize = ngram_sz - 1;
    const nh: usize = hash.n_heads;
    const dim_u: usize = table.dim;
    const emb_dim: usize = nh * dim_u;
    if (ngram_sz < 2 or ngram_sz > ple_table.MAX_NGRAM_SIZE or nh == 0 or nh > ple_table.MAX_HEADS) return null;
    if (prev_hist.len < b_cnt * ctx_len) return error.InvalidPleTreeLane;

    const total_toks: usize = b_cnt * w_len;
    if (total_toks > std.math.maxInt(c_int) or emb_dim > std.math.maxInt(c_int)) return null;
    const total_rows_out: usize = total_toks * nh;
    const n_tgs: usize = (total_rows_out + 3) / 4;
    if (n_tgs * 128 > std.math.maxInt(c_int)) return null;

    const tbl_arr = (try getOrWrapResidentTable(table)) orelse return null;
    defer _ = mlx.mlx_array_free(tbl_arr);

    var ids_i32_owned: Array = .{ .ctx = null };
    defer cmm.freeArr(&ids_i32_owned);
    const ids_use: Array = if (mlx.mlx_array_dtype(ids_2d) == .int32)
        ids_2d
    else blk_cast: {
        ids_i32_owned = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&ids_i32_owned, ids_2d, .int32, s));
        break :blk_cast ids_i32_owned;
    };

    var p_buf: [P_DEV_LEN]i64 = @splat(0);
    p_buf[0] = @intCast(total_toks);
    p_buf[1] = @intCast(nh);
    p_buf[2] = @intCast(hash.heads_per_ngram);
    p_buf[3] = @intCast(ngram_sz);
    p_buf[4] = @intCast(hash.eos);
    p_buf[5] = @intCast(dim_u);
    p_buf[6] = @intCast(table.rowBytes());
    p_buf[7] = formatCode(table.format);
    @memcpy(p_buf[P_MULT .. P_MULT + ple_table.MAX_NGRAM_SIZE], &hash.multipliers);
    @memcpy(p_buf[P_VOCAB .. P_VOCAB + ple_table.MAX_HEADS], &hash.vocab);
    @memcpy(p_buf[P_OFFSETS .. P_OFFSETS + ple_table.MAX_HEADS], &hash.offsets);
    p_buf[P_DEV_W] = @intCast(w_len);

    const prev_shape = [_]c_int{ @intCast(b_cnt), @intCast(ctx_len) };
    const prev_arr = mlx.mlx_array_new_data(prev_hist.ptr, &prev_shape, 2, .uint32);
    defer _ = mlx.mlx_array_free(prev_arr);

    const params_arr = mlx.mlx_array_new_data(&p_buf, &[_]c_int{P_DEV_LEN}, 1, .int64);
    defer _ = mlx.mlx_array_free(params_arr);

    const kern = try getGatherDeviceIdsKernel();
    const cfg = try getOrCreateGatherConfig(@intCast(total_toks), @intCast(emb_dim), @intCast(n_tgs * 128));

    const ins_data = [_]Array{ tbl_arr, ids_use, prev_arr, params_arr };
    const ins_vec = mlx.mlx_vector_array_new_data(&ins_data, ins_data.len);
    defer _ = mlx.mlx_vector_array_free(ins_vec);
    var outs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs_vec, kern, ins_vec, cfg, s));

    var out_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_arr);
    try mlx.check(mlx.mlx_vector_array_get(&out_arr, outs_vec, 0));
    return out_arr;
}

/// Fork-aware device-ID batched GPU zero-copy PLE gather for Splash Tree Stage B (`W <= 4`,
/// `ids_2d [B, W] int32/uint32` on device, `lane_modes [B] int32` on device: `0=LINEAR, 1=FORK2, 2=FORK3`,
/// `prev_hist [B * (ngram_sz - 1)] u32` on host with `eos` pre-filled when `!prev_valid`).
/// Returns `[1, B * W, n_heads * dim]` bf16 (0-ULP bit-for-bit identical to `gatherBatchGpu`), or `null` if unavailable.
pub fn gatherBatchGpuDeviceIdsFork(
    hash: *const ple_table.NgramHash,
    table: *const ple_table.EmbeddedBf16Table,
    ids_2d: Array,
    prev_hist: []const u32,
    lane_modes: Array,
    b_cnt: usize,
    w_len: usize,
    s: Stream,
) !?Array {
    if (b_cnt < 2 or w_len == 0 or w_len > 4 or !mlx.streamIsGpu(s)) return null;
    if (!table.isHeld() or table.dim == 0) return null;
    if (lane_modes.ctx == null or mlx.mlx_array_dtype(lane_modes) != .int32 or mlx.mlx_array_size(lane_modes) < b_cnt) {
        return error.InvalidPleTreeLane;
    }

    const ngram_sz: usize = hash.ngram_size;
    const ctx_len: usize = ngram_sz - 1;
    const nh: usize = hash.n_heads;
    const dim_u: usize = table.dim;
    const emb_dim: usize = nh * dim_u;
    if (ngram_sz < 2 or ngram_sz > ple_table.MAX_NGRAM_SIZE or nh == 0 or nh > ple_table.MAX_HEADS) return null;
    if (prev_hist.len < b_cnt * ctx_len) return error.InvalidPleTreeLane;

    const total_toks: usize = b_cnt * w_len;
    if (total_toks > std.math.maxInt(c_int) or emb_dim > std.math.maxInt(c_int)) return null;
    const total_rows_out: usize = total_toks * nh;
    const n_tgs: usize = (total_rows_out + 3) / 4;
    if (n_tgs * 128 > std.math.maxInt(c_int)) return null;

    const tbl_arr = (try getOrWrapResidentTable(table)) orelse return null;
    defer _ = mlx.mlx_array_free(tbl_arr);

    var ids_i32_owned: Array = .{ .ctx = null };
    defer cmm.freeArr(&ids_i32_owned);
    const ids_use: Array = if (mlx.mlx_array_dtype(ids_2d) == .int32)
        ids_2d
    else blk_cast: {
        ids_i32_owned = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&ids_i32_owned, ids_2d, .int32, s));
        break :blk_cast ids_i32_owned;
    };

    var p_buf: [P_DEV_LEN]i64 = @splat(0);
    p_buf[0] = @intCast(total_toks);
    p_buf[1] = @intCast(nh);
    p_buf[2] = @intCast(hash.heads_per_ngram);
    p_buf[3] = @intCast(ngram_sz);
    p_buf[4] = @intCast(hash.eos);
    p_buf[5] = @intCast(dim_u);
    p_buf[6] = @intCast(table.rowBytes());
    p_buf[7] = formatCode(table.format);
    @memcpy(p_buf[P_MULT .. P_MULT + ple_table.MAX_NGRAM_SIZE], &hash.multipliers);
    @memcpy(p_buf[P_VOCAB .. P_VOCAB + ple_table.MAX_HEADS], &hash.vocab);
    @memcpy(p_buf[P_OFFSETS .. P_OFFSETS + ple_table.MAX_HEADS], &hash.offsets);
    p_buf[P_DEV_W] = @intCast(w_len);

    const prev_shape = [_]c_int{ @intCast(b_cnt), @intCast(ctx_len) };
    const prev_arr = mlx.mlx_array_new_data(prev_hist.ptr, &prev_shape, 2, .uint32);
    defer _ = mlx.mlx_array_free(prev_arr);

    const params_arr = mlx.mlx_array_new_data(&p_buf, &[_]c_int{P_DEV_LEN}, 1, .int64);
    defer _ = mlx.mlx_array_free(params_arr);

    const kern = try getGatherDeviceIdsForkKernel();
    const cfg = try getOrCreateGatherConfig(@intCast(total_toks), @intCast(emb_dim), @intCast(n_tgs * 128));

    const ins_data = [_]Array{ tbl_arr, ids_use, prev_arr, lane_modes, params_arr };
    const ins_vec = mlx.mlx_vector_array_new_data(&ins_data, ins_data.len);
    defer _ = mlx.mlx_vector_array_free(ins_vec);
    var outs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs_vec, kern, ins_vec, cfg, s));

    var out_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_arr);
    try mlx.check(mlx.mlx_vector_array_get(&out_arr, outs_vec, 0));
    return out_arr;
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn randNormalBf16(rng: std.Random) u16 {
    const sign: u16 = @as(u16, rng.int(u1)) << 15;
    const exp: u16 = rng.intRangeAtMost(u16, 112, 138);
    return sign | (exp << 7) | rng.int(u7);
}

fn makeSyntheticHeldTable(
    allocator: std.mem.Allocator,
    rows: u64,
    dim: u32,
    fmt: ple_table.RowFormat,
    seed: u64,
) !ple_table.EmbeddedBf16Table {
    const rb: usize = fmt.rowBytes(dim);
    const total_bytes: usize = @intCast(rows * rb);
    const page: usize = std.heap.pageSize();
    const map_len: usize = std.mem.alignForward(usize, @max(total_bytes, page), page);
    const mem = try std.posix.mmap(
        null,
        map_len,
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    errdefer std.posix.munmap(mem);

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const rows_u: usize = @intCast(rows);
    switch (fmt) {
        .bf16 => {
            const dst_u16: [*]u16 = @ptrCast(@alignCast(mem.ptr));
            for (0..rows_u * dim) |i| dst_u16[i] = randNormalBf16(rng);
        },
        .hint4l_g16_b128f => {
            for (0..rows_u) |r_i| {
                const row_b = mem[r_i * rb ..][0..rb];
                rng.bytes(row_b[0..68]);
                const sc: f32 = (rng.float(f32) * 2.0 - 1.0) * 0.05;
                std.mem.writeInt(u32, row_b[68..72], @bitCast(sc), .little);
            }
        },
        .hint4xl_g16m8_b128f => {
            for (0..rows_u) |r_i| {
                const row_b = mem[r_i * rb ..][0..rb];
                rng.bytes(row_b[0..72]);
                const sc: f32 = (rng.float(f32) * 2.0 - 1.0) * 0.05;
                std.mem.writeInt(u32, row_b[72..76], @bitCast(sc), .little);
            }
        },
    }

    return .{
        .allocator = allocator,
        .files = &.{},
        .shards = &.{},
        .rows = rows,
        .dim = dim,
        .payload_bytes = total_bytes,
        .format = fmt,
        .held = mem,
    };
}

/// Self-contained GPU parity test comparing CPU `gatherEmbeddingTree` vs GPU `gatherBatchGpu`
/// across `B = 16, 64` and `W = 1, 2, 4` for all three resident table formats (`bf16`, `hint4l_g16_b128f`,
/// `hint4xl_g16m8_b128f`), asserting `max_diff == 0.0` and `bit_diffs == 0` (`0 ULP`).
pub fn runWave12PleGpuGatherParity(s: Stream) !void {
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;
    const ple_mod = @import("ple.zig");

    const vocab_sz: u32 = 248_320;
    const eos_id: u32 = 248_044;
    const ngram_sz: u32 = 3;
    const hpn: u32 = 4; // n_heads = 8, dim = 128 -> emb_dim = 1024 (Qwen4-35B-A3B geometry)
    const dim: u32 = 128;
    const hash = try ple_table.NgramHash.init(vocab_sz, ngram_sz, hpn, 1024, 16, 12345, 0, eos_id);
    const emb_dim: usize = @as(usize, hash.n_heads) * dim;

    const formats = [_]ple_table.RowFormat{ .bf16, .hint4l_g16_b128f, .hint4xl_g16m8_b128f };
    const batches = [_]usize{ 16, 64 };
    const widths = [_]usize{ 1, 2, 4 };

    for (formats, 0..) |fmt, fi| {
        var tbl = try makeSyntheticHeldTable(alloc, hash.total_rows, dim, fmt, 0x12D0_0001 + @as(u64, fi) * 97);
        defer {
            releaseGpuTableWrap(&tbl);
            if (tbl.held.len > 0) std.posix.munmap(tbl.held);
            tbl.held = &.{};
        }

        var prng = std.Random.DefaultPrng.init(0x12D1_0007 + @as(u64, fi) * 31);
        const rng = prng.random();

        for (batches) |b_sz| {
            for (widths) |w_sz| {
                const slot_states = try alloc.alloc(ple_mod.PleSlotState, b_sz);
                defer alloc.free(slot_states);
                const tok_storage = try alloc.alloc(u32, b_sz * w_sz);
                defer alloc.free(tok_storage);
                const par_storage = try alloc.alloc(i32, b_sz * w_sz);
                defer alloc.free(par_storage);
                const glanes = try alloc.alloc(TreeGatherLane, b_sz);
                defer alloc.free(glanes);
                const cpu_parts = try alloc.alloc(Array, b_sz);
                defer {
                    for (cpu_parts) |*pa| cmm.freeArr(pa);
                    alloc.free(cpu_parts);
                }
                @memset(cpu_parts, .{ .ctx = null });

                for (0..b_sz) |bi| {
                    var st_lane: ple_mod.PleSlotState = .{};
                    if ((bi % 5) == 0) {
                        st_lane.prev_valid = false; // exercise all-EOS fresh history
                    } else {
                        st_lane.prev_valid = true;
                        for (0..ngram_sz - 1) |pi| {
                            st_lane.prev[pi] = if ((bi + pi) % 7 == 0) eos_id else rng.uintLessThan(u32, vocab_sz);
                        }
                    }
                    slot_states[bi] = st_lane;

                    const ids_b = tok_storage[bi * w_sz ..][0..w_sz];
                    const pars_b = par_storage[bi * w_sz ..][0..w_sz];
                    for (0..w_sz) |wi| {
                        ids_b[wi] = if ((bi + wi) % 11 == 0) eos_id else rng.uintLessThan(u32, vocab_sz);
                        // Mix linear chains and branching tree topologies at W=4.
                        pars_b[wi] = if (wi == 0)
                            -1
                        else if (w_sz == 4 and (bi & 1) == 1 and wi == 2)
                            0
                        else
                            @intCast(wi - 1);
                    }
                    glanes[bi] = .{
                        .prev = st_lane.prev,
                        .prev_valid = st_lane.prev_valid,
                        .ids = ids_b,
                        .parents = pars_b,
                    };
                    cpu_parts[bi] = try ple_mod.gatherEmbeddingTree(
                        alloc,
                        &hash,
                        &tbl,
                        &slot_states[bi],
                        ids_b,
                        pars_b,
                        @intCast(w_sz),
                    );
                }

                const cvec = mlx.mlx_vector_array_new_data(cpu_parts.ptr, cpu_parts.len);
                defer _ = mlx.mlx_vector_array_free(cvec);
                var cpu_cat = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cpu_cat);
                try mlx.check(mlx.mlx_concatenate_axis(&cpu_cat, cvec, 1, s));

                const gpu_out = (try gatherBatchGpuImpl(alloc, &hash, &tbl, glanes, true, s)) orelse
                    return error.PleGpuGatherUnavailable;
                defer _ = mlx.mlx_array_free(gpu_out);

                const ev_pair = [_]Array{ cpu_cat, gpu_out };
                const ev = mlx.mlx_vector_array_new_data(&ev_pair, ev_pair.len);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));

                const want_elems: usize = b_sz * w_sz * emb_dim;
                if (mlx.mlx_array_size(cpu_cat) != want_elems or mlx.mlx_array_size(gpu_out) != want_elems) {
                    return error.PleGpuGatherShapeMismatch;
                }
                const cpu_u16 = mlx.mlx_array_data_bfloat16(cpu_cat) orelse return error.MlxArrayDataNull;
                const gpu_u16 = mlx.mlx_array_data_bfloat16(gpu_out) orelse return error.MlxArrayDataNull;

                var bit_diffs: usize = 0;
                var max_diff: f32 = 0.0;
                for (0..want_elems) |ei| {
                    if (cpu_u16[ei] != gpu_u16[ei]) {
                        bit_diffs += 1;
                        const d = @abs(bf16ToF32(cpu_u16[ei]) - bf16ToF32(gpu_u16[ei]));
                        if (d > max_diff) max_diff = d;
                    }
                }
                std.debug.print(
                    "  [wave12d ple-gpu-gather fmt={s} B={d} W={d}] elems={d} bit_diffs={d} max_diff={d:.6}\n",
                    .{ fmt.label(), b_sz, w_sz, want_elems, bit_diffs, max_diff },
                );
                if (bit_diffs != 0 or max_diff != 0.0) return error.PleGpuGatherParityFailed;
            }
        }
    }
}

/// Self-contained GPU parity test verifying `gatherBatchGpu(lanes.len=1)` matches CPU `ple.gatherEmbeddingTree`
/// 0-ULP bit-for-bit across all 3 resident table formats (`bf16`, `hint4l_g16_b128f`, `hint4xl_g16m8_b128f`),
/// `W = 1, 4, 8, 12`, both fresh (`prev_valid=false`) and populated (`prev_valid=true`) histories,
/// and branching tree topologies, while confirming `MLX_SERVE_QWEN4_PLE_GPU_SOLO` gating.
pub fn runWave26SoloPleGpuGatherParity(s: Stream) !void {
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;
    const ple_mod = @import("ple.zig");

    const vocab_sz: u32 = 248_320;
    const eos_id: u32 = 248_044;
    const ngram_sz: u32 = 3;
    const hpn: u32 = 4; // n_heads = 8, dim = 128 -> emb_dim = 1024
    const dim: u32 = 128;
    const hash = try ple_table.NgramHash.init(vocab_sz, ngram_sz, hpn, 1024, 16, 26001, 0, eos_id);
    const emb_dim: usize = @as(usize, hash.n_heads) * dim;

    const prev_solo_flag = setPleGpuSoloOverrideForTest(2); // force OFF
    defer _ = setPleGpuSoloOverrideForTest(prev_solo_flag);

    const formats = [_]ple_table.RowFormat{ .bf16, .hint4l_g16_b128f, .hint4xl_g16m8_b128f };
    const widths = [_]usize{ 1, 4, 8, 12 };

    for (formats, 0..) |fmt, fi| {
        var tbl = try makeSyntheticHeldTable(alloc, hash.total_rows, dim, fmt, 0x26B0_0001 + @as(u64, fi) * 101);
        defer {
            releaseGpuTableWrap(&tbl);
            if (tbl.held.len > 0) std.posix.munmap(tbl.held);
            tbl.held = &.{};
        }

        var prng = std.Random.DefaultPrng.init(0x26B1_0007 + @as(u64, fi) * 37);
        const rng = prng.random();

        for (widths) |w_sz| {
            for ([_]bool{ false, true }) |prev_valid| {
                var st_lane: ple_mod.PleSlotState = .{ .prev_valid = prev_valid };
                if (prev_valid) {
                    for (0..ngram_sz - 1) |pi| {
                        st_lane.prev[pi] = if (pi == 0 and w_sz == 8) eos_id else rng.uintLessThan(u32, vocab_sz);
                    }
                }
                var ids_buf: [16]u32 = @splat(0);
                var pars_buf: [16]i32 = @splat(-1);
                for (0..w_sz) |wi| {
                    ids_buf[wi] = if (wi == 3) eos_id else rng.uintLessThan(u32, vocab_sz);
                    pars_buf[wi] = switch (wi) {
                        0 => -1,
                        1 => 0,
                        2 => 0, // fork at depth 1
                        3 => 1,
                        4 => 2,
                        5 => 3,
                        6 => 1, // fork at depth 2
                        7 => 5,
                        8 => 7,
                        9 => 8,
                        10 => 4,
                        else => @intCast(wi - 1),
                    };
                }
                const lane = [_]TreeGatherLane{.{
                    .prev = st_lane.prev,
                    .prev_valid = st_lane.prev_valid,
                    .ids = ids_buf[0..w_sz],
                    .parents = pars_buf[0..w_sz],
                }};

                // Verify opt-in gating: when solo flag is OFF, gatherBatchGpu returns null for lanes.len == 1.
                _ = setPleGpuSoloOverrideForTest(2);
                const off_res = try gatherBatchGpu(alloc, &hash, &tbl, &lane, s);
                if (off_res != null) {
                    _ = mlx.mlx_array_free(off_res.?);
                    return error.PleGpuGatherParityFailed;
                }

                // Enable solo flag and verify 0-ULP bit-for-bit parity vs CPU gatherEmbeddingTree.
                _ = setPleGpuSoloOverrideForTest(1);
                const cpu_arr = try ple_mod.gatherEmbeddingTree(
                    alloc,
                    &hash,
                    &tbl,
                    &st_lane,
                    ids_buf[0..w_sz],
                    pars_buf[0..w_sz],
                    @intCast(w_sz),
                );
                defer _ = mlx.mlx_array_free(cpu_arr);

                const gpu_arr = (try gatherBatchGpu(alloc, &hash, &tbl, &lane, s)) orelse
                    return error.PleGpuGatherUnavailable;
                defer _ = mlx.mlx_array_free(gpu_arr);

                const ev_pair = [_]Array{ cpu_arr, gpu_arr };
                const ev = mlx.mlx_vector_array_new_data(&ev_pair, ev_pair.len);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));

                const want_elems: usize = w_sz * emb_dim;
                if (mlx.mlx_array_size(cpu_arr) != want_elems or mlx.mlx_array_size(gpu_arr) != want_elems) {
                    return error.PleGpuGatherShapeMismatch;
                }
                const cpu_u16 = mlx.mlx_array_data_bfloat16(cpu_arr) orelse return error.MlxArrayDataNull;
                const gpu_u16 = mlx.mlx_array_data_bfloat16(gpu_arr) orelse return error.MlxArrayDataNull;

                var bit_diffs: usize = 0;
                for (0..want_elems) |ei| {
                    if (cpu_u16[ei] != gpu_u16[ei]) bit_diffs += 1;
                }
                std.debug.print(
                    "  [wave26 solo-ple-gpu fmt={s} W={d} prev_valid={}] elems={d} bit_diffs={d}\n",
                    .{ fmt.label(), w_sz, prev_valid, want_elems, bit_diffs },
                );
                if (bit_diffs != 0) return error.PleGpuGatherParityFailed;
            }
        }
    }
}

test "qwen4_hint8: pleGpuSoloEnabled defaults OFF and honors test override" {
    const testing = std.testing;
    const prev = setPleGpuSoloOverrideForTest(0);
    defer _ = setPleGpuSoloOverrideForTest(prev);
    if (std.c.getenv("MLX_SERVE_QWEN4_PLE_GPU_SOLO") == null) {
        try testing.expect(!pleGpuSoloEnabled());
    }
    _ = setPleGpuSoloOverrideForTest(1);
    try testing.expect(pleGpuSoloEnabled());
    _ = setPleGpuSoloOverrideForTest(2);
    try testing.expect(!pleGpuSoloEnabled());
}

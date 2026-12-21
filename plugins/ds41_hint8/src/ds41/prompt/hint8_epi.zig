//! `DS41_HINT8_PF_INT8=5`'s served activation quantize: a producer that holds a whole row writes the row's
//! HINT8-RF codes and scale in its own epilogue, so level 5's int8 GEMM reads ready codes and no quantize pass runs.
//! On the 1214 route (PF_HC_V2, PF_RMS_ROWS):
//!   - `hc_v2_fin` (hc_v2.zig `finLaunch`, every hc_v2 path: the attention side, the FFN side, the tail's next-layer
//!     attention side): the normed rows wq_a+wkv and the shared gate+up read;
//!   - `rms_rows` (`rmsRowsRq`): q_norm's rows, wq_b's input;
//!   - the shared expert's SwiGLU (`sharedActRq`): moe_act.metal's words as a row kernel, the shared down's input.
//! Each variant is its producer's kernel with TurboNAX rq.metal's reference row quantizer appended (`tnx.RQ_HEADER`:
//! the H256 rotation of the stored bf16 values, s = max(a / 127, 1e-20) and the codes by correctly rounded divisions;
//! TurboNAX's own `rq reference` GPU test binds `quantizeI8` to it bit for bit). The stored bf16 words are the
//! producer's, unchanged; the producer offers the codes to the consuming int8 call (`pf_int8.offer`). wo_b's input
//! (wo_a's output, MLX's matmul) and every other producer path keep the separate `quantizeI8` pass.

const std = @import("std");
const env = @import("../../env.zig");
const mlx = @import("mlx_serve").mlx;
const tnx = @import("turbonax");
const dsv41 = @import("../deepseek_v41.zig");
const hv2 = @import("hc_v2.zig");
const pfint8 = @import("pf_int8.zig");
const hint4xl = @import("../../engram_hint4xl.zig");

const A = mlx.mlx_array;

/// The tests' planted defects, one kernel variant each: `words` changes a stored bf16 word of every row (the producer's
/// output must stay the stock kernel's); `scale` takes the row scale as a x (1 / 127) (the codes and scales must stay
/// the standard's). `none` in every served build.
pub const Plant = enum(u2) { none = 0, words = 1, scale = 2 };
pub var plant: Plant = .none;

/// A test's seam: producers offer no codes (the separate pass serves every site), the measurement build's path.
pub var off = false;

/// Whether slot `s`'s producer in layer `ly` writes codes for a call of `rows` rows (`pf_int8.wants`, unless `off`).
pub fn wants(m: *const dsv41.Dsv41Model, ly: *const dsv41.Layer, s: pfint8.Slot, rows: usize) bool {
    return !off and pfint8.wants(m, ly, s, rows);
}

const headers = [3][:0]const u8{
    "// @qs_write_inputs: none\n#define HINT8_RQ_PLANT 0\n" ++ tnx.RQ_HEADER,
    "// @qs_write_inputs: none\n#define HINT8_RQ_PLANT 1\n" ++ tnx.RQ_HEADER,
    "// @qs_write_inputs: none\n#define HINT8_RQ_PLANT 2\n" ++ tnx.RQ_HEADER,
};
const fin_headers = [3][:0]const u8{
    "// @qs_write_inputs: none\n#define HINT8_FIN_RQ 1\n#define HINT8_RQ_PLANT 0\n" ++ tnx.RQ_HEADER,
    "// @qs_write_inputs: none\n#define HINT8_FIN_RQ 1\n#define HINT8_RQ_PLANT 1\n" ++ tnx.RQ_HEADER,
    "// @qs_write_inputs: none\n#define HINT8_FIN_RQ 1\n#define HINT8_RQ_PLANT 2\n" ++ tnx.RQ_HEADER,
};
const rms_headers = [3][:0]const u8{
    "// @qs_write_inputs: none\n#define HINT8_RMS_RQ 1\n#define HINT8_RQ_PLANT 0\n" ++ tnx.RQ_HEADER,
    "// @qs_write_inputs: none\n#define HINT8_RMS_RQ 1\n#define HINT8_RQ_PLANT 1\n" ++ tnx.RQ_HEADER,
    "// @qs_write_inputs: none\n#define HINT8_RMS_RQ 1\n#define HINT8_RQ_PLANT 2\n" ++ tnx.RQ_HEADER,
};

/// The row scale line every epilogue ends with (`rq_am`: the row's largest |rotated value| from `msv_rq_row_amax`).
const SCALE =
    \\#if HINT8_RQ_PLANT == 2
    \\const float rq_s = max(rq_amax * (1.0f / 127.0f), 1.0e-20f);
    \\#else
    \\const float rq_s = msv_rq_scale(rq_amax);
    \\#endif
    \\
;

/// hc_v2_fin's epilogue: rotated values are already in registers (`rq_v`, `rq_am`) directly from `hc_v2_fin`'s store
/// loop (zero `mem_device` barrier, zero device re-read of `h`, 0-ULP identical). Outputs hq [L, D] int8, hs [L] f32.
const FIN_TAIL =
    \\
    \\// DS41_HINT8_PF_INT8=5 (hint8_epi.zig): the row's HINT8-RF codes and scale directly from register `rq_v`.
    \\threadgroup float rq_max[TG / 32];
    \\const float rq_amax = msv_rq_row_amax(rq_am, rq_max, sg, lane, uint(TG / 32));
    \\
++ SCALE ++
    \\for (int j = 0; j < D / 256 / (TG / 32); ++j)
    \\  msv_rq_store(rq_v[j], rq_s, hq + size_t(l) * D + (int(sg) + j * (TG / 32)) * 256 + 8 * int(lane));
    \\if (tid == 0) hs[l] = rq_s;
    \\
;

/// rms_rows' epilogue: reads the row from `smem_out` (zero `mem_device` barrier, zero device re-read, 0-ULP identical).
const RMS_TAIL =
    \\
    \\// DS41_HINT8_PF_INT8=5 (hint8_epi.zig): the row's HINT8-RF codes and scale from `smem_out`.
    \\#if HINT8_RQ_PLANT == 1
    \\if (lid == 0) {
    \\  const T pv = T(float(smem_out[0]) * 2.0f + 1.0f);
    \\  out[gid * size_t(axis_size)] = pv;
    \\  smem_out[0] = pv;
    \\}
    \\#endif
    \\static_assert(AX % 256 == 0, "whole blocks");
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\threadgroup float rq_max[SIMD_SIZE];
    \\float rq_v[8];
    \\float rq_am = 0.0f;
    \\const int rq_k0 = int(simd_group_id) * 256 + 8 * int(simd_lane_id);
    \\const bool rq_on = int(simd_group_id) < AX / 256;
    \\if (rq_on) {
    \\  for (int p = 0; p < 8; ++p) rq_v[p] = float(smem_out[rq_k0 + p]) * msv_rq_sign(uint(rq_k0 + p));
    \\  rq_am = msv_rq_rotate(rq_v, simd_lane_id);
    \\}
    \\const float rq_amax = msv_rq_row_amax(rq_am, rq_max, simd_group_id, simd_lane_id, uint(((AX + 3) / 4 + 31) / 32));
    \\
++ SCALE ++
    \\if (rq_on) msv_rq_store(rq_v, rq_s, oq + gid * size_t(AX) + rq_k0);
    \\if (lid == 0) os[gid] = rq_s;
    \\
;

/// The shared expert's SwiGLU as a row kernel: one threadgroup a row of N (a multiple of 256), N / 8 threads, each
/// thread 8 adjacent columns by moe_act.metal's statements (the same words: its clamp, sigmoid and products in its
/// order), then the row's codes from the rounded values in registers. Outputs out [L, N] T, oq [L, N] int8, os [L] f32.
const ACT_SRC =
    \\const uint row = threadgroup_position_in_grid.x;
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\static_assert(N % 256 == 0, "whole blocks");
    \\threadgroup float rq_max[N / 256];
    \\const device T* yr = y + size_t(row) * 2 * N;
    \\float rq_v[8];
    \\for (int p = 0; p < 8; ++p) {
    \\  const uint c = tid * 8 + uint(p);
    \\  float g = float(yr[c]), u = float(yr[N + c]);
    \\  if (lim[0] > 0.0f) {
    \\    const float lv = lim[0];
    \\    if ((as_type<uint>(g) & 0x7fffffffu) <= 0x7f800000u) g = metal::min(g, lv);
    \\    if ((as_type<uint>(u) & 0x7fffffffu) <= 0x7f800000u) u = metal::clamp(u, -lv, lv);
    \\  }
    \\  const float s = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
    \\  T o = T(g * (g < 0.0f ? s : 1.0f - s) * u * wts[row]);
    \\#if HINT8_RQ_PLANT == 1
    \\  if (tid == 0 && p == 0) o = T(float(o) * 2.0f + 1.0f);
    \\#endif
    \\  out[size_t(row) * N + c] = o;
    \\  rq_v[p] = float(o) * msv_rq_sign(c);
    \\}
    \\float rq_am = msv_rq_rotate(rq_v, lane);
    \\const float rq_amax = msv_rq_row_amax(rq_am, rq_max, sg, lane, uint(N / 256));
    \\
++ SCALE ++
    \\msv_rq_store(rq_v, rq_s, oq + size_t(row) * N + tid * 8);
    \\if (tid == 0) os[row] = rq_s;
    \\
;

pub const fin_outs = hv2.fin_outs ++ [_][*:0]const u8{ "hq", "hs" };

var kern_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var fin_k: [3]?mlx.mlx_fast_metal_kernel = @splat(null);
var rms_k: [3]?mlx.mlx_fast_metal_kernel = @splat(null);
var act_k: [3]?mlx.mlx_fast_metal_kernel = @splat(null);
var woa_join_rq_k: ?mlx.mlx_fast_metal_kernel = null;
var woa_join_rq_into_k: ?mlx.mlx_fast_metal_kernel = null;
var woa_cat_rq_k: ?mlx.mlx_fast_metal_kernel = null;
var eng_h4xl_rq_k: ?mlx.mlx_fast_metal_kernel = null;
/// Rows whose codes an epilogue wrote (a test's proof the producers served).
pub var rows_written: std.atomic.Value(usize) = .init(0);

/// `DS41_HINT8_WOA_JOIN_RQ`: fuse `wo_a` 8-group concat + HINT8-RF H256 quantize for `wo_b` (0-ULP, -23 GB DRAM; default ON under ZERO_MLX=1).
pub fn woaJoinRqOn() bool {
    if (env.getenvPrefixed("WOA_JOIN_RQ")) |raw| {
        return raw[0] == '1' and raw[1] == 0;
    }
    return @import("mlx_serve").zeroMlxEnabled();
}

/// `DS41_HINT8_WOA_JOIN_INTO`: write each wave's `woaJoinRq8` directly into preallocated `[L, 8*GN]` / `[L]`
/// uninitialized buffers via `qsAllocUninit`, eliminating cross-wave `wo_q`/`wo_s` `concat` copies (-5.8 GB DRAM,
/// -40 launches per 16K prefill, 0-ULP; default ON under ZERO_MLX=1).
pub fn woaJoinIntoOn() bool {
    if (!@import("mlx_serve").zeroMlxEnabled()) return false;
    if (env.getenvPrefixed("WOA_JOIN_INTO")) |raw| {
        return raw[0] == '1' and raw[1] == 0;
    }
    return true;
}

/// `DS41_HINT8_WOA_CAT_RQ`: fuse up to 12-span `o_k` concat + HINT8-RF H256 quantize for `wo_a` (0-ULP, -46 GB DRAM; default ON under ZERO_MLX=1).
pub fn woaCatRqOn() bool {
    if (env.getenvPrefixed("WOA_CAT_RQ")) |raw| {
        return raw[0] == '1' and raw[1] == 0;
    }
    return @import("mlx_serve").zeroMlxEnabled();
}

/// `DS41_HINT8_ENGRAM_FUSED_RQ`: 0=off, 1=2-wave direct held HINT4XL gather+decode+quantize,
/// 2=1-wave whole-chunk fused gather/decode/quantize + single whole-stream `engramGate` (0-ULP, -7 GB DRAM; default 2 under ZERO_MLX=1).
pub fn engramFusedRqOn() u8 {
    if (env.getenvPrefixed("ENGRAM_FUSED_RQ")) |raw| {
        if (raw[0] == '2' and raw[1] == 0) return 2;
        if (raw[0] == '1' and raw[1] == 0) return 1;
        return 0;
    }
    return if (@import("mlx_serve").zeroMlxEnabled()) 2 else 0;
}

const WOA_CAT_RQ12_SRC =
    \\const uint tg_idx = threadgroup_position_in_grid.x;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tid = thread_position_in_threadgroup.x;
    \\static_assert(K % 2048 == 0, "K must be multiple of 8x256");
    \\constexpr int NB = K / 2048;
    \\const uint w_rows = uint(meta[1]);
    \\const uint g = tg_idx / w_rows;
    \\const uint r = tg_idx - g * w_rows;
    \\const device bfloat16_t* srcs[12] = { o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11 };
    \\uint prev_r = 0u;
    \\uint span_idx = 11u;
    \\uint span_end = w_rows;
    \\#pragma clang loop unroll(full)
    \\for (uint s = 0u; s < 11u; ++s) {
    \\  const uint re = uint(meta[2u + s]);
    \\  if (span_idx == 11u && r < re) {
    \\    span_idx = s;
    \\    span_end = re;
    \\  } else if (span_idx == 11u) {
    \\    prev_r = re;
    \\  }
    \\}
    \\const uint loc_r = r - prev_r;
    \\const uint span_rows = span_end - prev_r;
    \\const device bfloat16_t* srow = srcs[span_idx] + (size_t(g) * size_t(span_rows) + size_t(loc_r)) * size_t(K);
    \\float rq_v[NB][8];
    \\float rq_am = 0.0f;
    \\#pragma clang loop unroll(full)
    \\for (int j = 0; j < NB; ++j) {
    \\  const uint col = (uint(j) * 8u + sg) * 256u + lane * 8u;
    \\  const uint4 w4 = *(const device uint4*)(srow + col);
    \\#pragma clang loop unroll(full)
    \\  for (int p = 0; p < 8; ++p) {
    \\    const uint u = w4[p >> 1];
    \\    const float fv = as_type<float>((p & 1) ? (u & 0xffff0000u) : (u << 16));
    \\    rq_v[j][p] = fv * msv_rq_sign(col + uint(p));
    \\  }
    \\  rq_am = max(rq_am, msv_rq_rotate(rq_v[j], lane));
    \\}
    \\threadgroup float rq_max[8];
    \\const float rq_amax = msv_rq_row_amax(rq_am, rq_max, sg, lane, 8u);
    \\const float rq_s = msv_rq_scale(rq_amax);
    \\#pragma clang loop unroll(full)
    \\for (int j = 0; j < NB; ++j) {
    \\  const uint col = (uint(j) * 8u + sg) * 256u + lane * 8u;
    \\  msv_rq_store(rq_v[j], rq_s, oq + size_t(tg_idx) * size_t(K) + size_t(col));
    \\}
    \\if (tid == 0u) os[tg_idx] = rq_s;
    \\
;

fn woaCatRqKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&kern_mu);
    defer _ = std.c.pthread_mutex_unlock(&kern_mu);
    if (woa_cat_rq_k) |k| return k;
    const k = try dsv41.buildKernel(
        "dsv41_woa_cat_rq12",
        &.{ "o0", "o1", "o2", "o3", "o4", "o5", "o6", "o7", "o8", "o9", "o10", "o11", "meta" },
        &.{ "oq", "os" },
        WOA_CAT_RQ12_SRC,
        headers[0].ptr,
    );
    woa_cat_rq_k = k;
    return k;
}

var woa_cat_rq_logged: std.atomic.Value(bool) = .init(false);

/// Fused 1..12 span `o_k [G, rows_i, K]` concat + HINT8-RF H256 quantize into `(oq [G*w_rows, K], os [G*w_rows])`.
pub fn woaCatRq12(sc: *dsv41.Scope, os: []const A) !?pfint8.Codes {
    if (os.len == 0 or os.len > 12) return null;
    const sh0 = mlx.getShape(os[0]);
    if (sh0.len != 3 or sh0[0] <= 0 or sh0[2] <= 0 or @rem(sh0[2], 2048) != 0) return null;
    const g: c_int = sh0[0];
    const k: c_int = sh0[2];
    var meta_vals: [13]c_int = @splat(0);
    var w_rows: c_int = 0;
    for (0..12) |i| {
        if (i < os.len) {
            if (mlx.mlx_array_dtype(os[i]) != .bfloat16) return null;
            const shi = mlx.getShape(os[i]);
            if (shi.len != 3 or shi[0] != g or shi[1] <= 0 or shi[2] != k) return null;
            w_rows += shi[1];
        }
        if (i < 11) meta_vals[2 + i] = w_rows;
    }
    if (w_rows <= 0) return null;
    if (!woa_cat_rq_logged.swap(true, .monotonic)) {
        @import("mlx_serve").log.info("[dsv41] DS41_HINT8_WOA_CAT_RQ=1 engaged (fused {d}-span o_k concat + H256 quantize, G={d}, K={d})\n", .{ os.len, sh0[0], sh0[2] });
    }
    meta_vals[0] = g;
    meta_vals[1] = w_rows;
    const meta = try sc.keep(mlx.mlx_array_new_data(&meta_vals, &[_]c_int{13}, 1, .int32));
    var in_arrs: [13]A = undefined;
    for (0..12) |i| in_arrs[i] = if (i < os.len) os[i] else os[0];
    in_arrs[12] = meta;
    const total_rows = g * w_rows;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ total_rows, k }, 2, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{total_rows}, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, total_rows * 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k));
    const iv = mlx.mlx_vector_array_new_data(&in_arrs, in_arrs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try woaCatRqKernel(), iv, cfg, sc.s));
    var oq_raw = mlx.mlx_array_new();
    var os_raw = mlx.mlx_array_new();
    const oq = try sc.res(mlx.mlx_vector_array_get(&oq_raw, ov, 0), &oq_raw);
    const osc = try sc.res(mlx.mlx_vector_array_get(&os_raw, ov, 1), &os_raw);
    _ = rows_written.fetchAdd(@intCast(total_rows), .monotonic);
    return .{ .q = oq, .s = osc };
}

const ENG_H4XL_RQ_HEADER: [:0]const u8 = "// @qs_write_inputs: none\n#define HINT8_RQ_PLANT 0\n" ++ tnx.RQ_HEADER ++ "\n" ++ hint4xl.metal_header;

const ENG_H4XL_RQ_SRC =
    \\const uint row = threadgroup_position_in_grid.x;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tid = thread_position_in_threadgroup.x;
    \\static_assert(NC % 8 == 0, "NC must be multiple of 8");
    \\constexpr int NB = NC / 8;
    \\float rq_v[NB][8];
    \\float rq_am = 0.0f;
    \\#pragma clang loop unroll(full)
    \\for (int j = 0; j < NB; ++j) {
    \\  const uint blk = uint(j) * 8u + sg;
    \\  const device uchar* rec = raw + (size_t(row) * size_t(NC) + size_t(blk)) * 148u;
    \\  bfloat v16[16];
    \\  dsv41_h4xl_16(rec, int(lane >> 1) * 16, v16);
    \\  const int off = int(lane & 1u) * 8;
    \\  const uint col = blk * 256u + lane * 8u;
    \\#pragma clang loop unroll(full)
    \\  for (int p = 0; p < 8; ++p) {
    \\    rq_v[j][p] = float(v16[off + p]) * msv_rq_sign(col + uint(p));
    \\  }
    \\  rq_am = max(rq_am, msv_rq_rotate(rq_v[j], lane));
    \\}
    \\threadgroup float rq_max[8];
    \\const float rq_amax = msv_rq_row_amax(rq_am, rq_max, sg, lane, 8u);
    \\const float rq_s = msv_rq_scale(rq_amax);
    \\#pragma clang loop unroll(full)
    \\for (int j = 0; j < NB; ++j) {
    \\  const uint blk = uint(j) * 8u + sg;
    \\  const uint col = blk * 256u + lane * 8u;
    \\  msv_rq_store(rq_v[j], rq_s, oq + size_t(row) * size_t(NC * 256) + size_t(col));
    \\}
    \\if (tid == 0u) os[row] = rq_s;
    \\
;

fn engH4xlRqKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&kern_mu);
    defer _ = std.c.pthread_mutex_unlock(&kern_mu);
    if (eng_h4xl_rq_k) |k| return k;
    const k = try dsv41.buildKernel(
        "dsv41_h4xl_to_h8_rq",
        &.{"raw"},
        &.{ "oq", "os" },
        ENG_H4XL_RQ_SRC,
        ENG_H4XL_RQ_HEADER.ptr,
    );
    eng_h4xl_rq_k = k;
    return k;
}

var eng_h4xl_rq_logged: std.atomic.Value(bool) = .init(false);

/// `DS41_HINT8_ENGRAM_ZEROCOPY`: 0=off (heap alloc + memcpy), 1=page-aligned no-copy managed buffer
/// (zero memcpy, zero GPU wait, 0-ULP; default under ZERO_MLX=1).
pub fn engramZeroCopyMode() u8 {
    if (env.getenvPrefixed("ENGRAM_ZEROCOPY")) |raw| {
        const s = std.mem.span(raw);
        if (s.len > 0) {
            if (std.mem.eql(u8, s, "0")) return 0;
            if (std.mem.eql(u8, s, "1")) return 1;
        }
    }
    return if (@import("mlx_serve").zeroMlxEnabled()) 1 else 0;
}

/// Fused HINT4XL 148-byte packed record decode + HINT8-RF H256 quantize from an existing `[n_tok*nc, row_bytes] uint8` array.
pub fn engramH4xlRqFromArr(sc: *dsv41.Scope, ra: A, n_tok: usize, nc: usize) !pfint8.Codes {
    if (n_tok == 0 or nc == 0 or nc % 8 != 0 or mlx.mlx_array_dtype(ra) != .uint8) return error.InvalidShape;
    const rsh = mlx.getShape(ra);
    if (rsh.len != 2 or @as(usize, @intCast(rsh[0])) != n_tok * nc or @as(usize, @intCast(rsh[1])) != hint4xl.row_bytes) return error.InvalidShape;
    if (!eng_h4xl_rq_logged.swap(true, .monotonic)) {
        @import("mlx_serve").log.info("[dsv41] DS41_HINT8_ENGRAM_FUSED_RQ={d} engaged (zerocopy={d}, direct held gather + fused HINT4XL->H256 quantize, n_tok={d}, nc={d})\n", .{ engramFusedRqOn(), engramZeroCopyMode(), n_tok, nc });
    }
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ @intCast(n_tok), @intCast(nc * 256) }, 2, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{@intCast(n_tok)}, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @intCast(n_tok * 256), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NC", @intCast(nc)));
    const ins = [_]A{ra};
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try engH4xlRqKernel(), iv, cfg, sc.s));
    var oq_raw = mlx.mlx_array_new();
    var os_raw = mlx.mlx_array_new();
    const oq = try sc.res(mlx.mlx_vector_array_get(&oq_raw, ov, 0), &oq_raw);
    const osc = try sc.res(mlx.mlx_vector_array_get(&os_raw, ov, 1), &os_raw);
    _ = rows_written.fetchAdd(n_tok, .monotonic);
    return .{ .q = oq, .s = osc };
}

/// Fused HINT4XL 148-byte packed record decode + HINT8-RF H256 quantize directly into `(oq [n_tok, nc*256] int8, os [n_tok] f32)`.
pub fn engramH4xlRq(sc: *dsv41.Scope, raw_bytes: []const u8, n_tok: usize, nc: usize) !pfint8.Codes {
    const ra = try sc.keep(mlx.mlx_array_new_data(raw_bytes.ptr, &[_]c_int{ @intCast(n_tok * nc), @intCast(hint4xl.row_bytes) }, 2, .uint8));
    return engramH4xlRqFromArr(sc, ra, n_tok, nc);
}

const WOA_JOIN_RQ_SRC =
    \\const uint row = threadgroup_position_in_grid.x;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tid = thread_position_in_threadgroup.x;
    \\static_assert(GN % 256 == 0, "whole H256 blocks per wo_a group");
    \\constexpr int NB = GN / 256;
    \\const device bfloat16_t* src =
    \\    (sg == 0u) ? y0 : (sg == 1u) ? y1 : (sg == 2u) ? y2 : (sg == 3u) ? y3 :
    \\    (sg == 4u) ? y4 : (sg == 5u) ? y5 : (sg == 6u) ? y6 : y7;
    \\const device bfloat16_t* srow = src + size_t(row) * size_t(GN);
    \\float rq_v[NB][8];
    \\float rq_am = 0.0f;
    \\#pragma clang loop unroll(full)
    \\for (int j = 0; j < NB; ++j) {
    \\  const int c_loc = j * 256 + 8 * int(lane);
    \\  const uint col = sg * uint(GN) + uint(c_loc);
    \\  const uint4 w4 = *(const device uint4*)(srow + c_loc);
    \\#pragma clang loop unroll(full)
    \\  for (int p = 0; p < 8; ++p) {
    \\    const uint u = w4[p >> 1];
    \\    const float fv = as_type<float>((p & 1) ? (u & 0xffff0000u) : (u << 16));
    \\    rq_v[j][p] = fv * msv_rq_sign(col + uint(p));
    \\  }
    \\  rq_am = max(rq_am, msv_rq_rotate(rq_v[j], lane));
    \\}
    \\threadgroup float rq_max[8];
    \\const float rq_amax = msv_rq_row_amax(rq_am, rq_max, sg, lane, 8u);
    \\const float rq_s = msv_rq_scale(rq_amax);
    \\#pragma clang loop unroll(full)
    \\for (int j = 0; j < NB; ++j) {
    \\  const int c_loc = j * 256 + 8 * int(lane);
    \\  msv_rq_store(rq_v[j], rq_s, oq + size_t(row) * size_t(8 * GN) + size_t(sg) * size_t(GN) + size_t(c_loc));
    \\}
    \\if (tid == 0u) os[row] = rq_s;
    \\
;

fn woaJoinRqKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&kern_mu);
    defer _ = std.c.pthread_mutex_unlock(&kern_mu);
    if (woa_join_rq_k) |k| return k;
    const k = try dsv41.buildKernel(
        "dsv41_woa_join_rq8",
        &.{ "y0", "y1", "y2", "y3", "y4", "y5", "y6", "y7" },
        &.{ "oq", "os" },
        WOA_JOIN_RQ_SRC,
        headers[0].ptr,
    );
    woa_join_rq_k = k;
    return k;
}

/// Fused 8-group `wo_a` join + HINT8-RF H256 quantize into `(oq [L, 8*GN] int8, os [L] f32)` (0-ULP identical to
/// `concat(ys, 1)` + `tnx.quantizeI8`).
pub fn woaJoinRq8(sc: *dsv41.Scope, ys: [8]A) !pfint8.Codes {
    const sh = mlx.getShape(ys[0]);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0 or @rem(sh[1], 256) != 0) return error.InvalidShape;
    const rows: c_int = sh[0];
    const gn: c_int = sh[1];
    for (ys) |y| {
        if (mlx.mlx_array_dtype(y) != .bfloat16) return error.InvalidShape;
        const ysh = mlx.getShape(y);
        if (ysh.len != 2 or ysh[0] != rows or ysh[1] != gn) return error.InvalidShape;
    }
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, 8 * gn }, 2, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{rows}, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, rows * 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GN", gn));
    const iv = mlx.mlx_vector_array_new_data(&ys, ys.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try woaJoinRqKernel(), iv, cfg, sc.s));
    var oq_raw = mlx.mlx_array_new();
    var os_raw = mlx.mlx_array_new();
    const oq = try sc.res(mlx.mlx_vector_array_get(&oq_raw, ov, 0), &oq_raw);
    const os = try sc.res(mlx.mlx_vector_array_get(&os_raw, ov, 1), &os_raw);
    _ = rows_written.fetchAdd(@intCast(rows), .monotonic);
    return .{ .q = oq, .s = os };
}

const WOA_JOIN_RQ_INTO_HEADER: [:0]const u8 = "// @qs_write_inputs: dst_q, dst_s\n#define HINT8_RQ_PLANT 0\n" ++ tnx.RQ_HEADER;

const WOA_JOIN_RQ_INTO_SRC =
    \\const uint row = threadgroup_position_in_grid.x;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint tid = thread_position_in_threadgroup.x;
    \\static_assert(GN % 256 == 0, "whole H256 blocks per wo_a group");
    \\constexpr int NB = GN / 256;
    \\const device bfloat16_t* src =
    \\    (sg == 0u) ? y0 : (sg == 1u) ? y1 : (sg == 2u) ? y2 : (sg == 3u) ? y3 :
    \\    (sg == 4u) ? y4 : (sg == 5u) ? y5 : (sg == 6u) ? y6 : y7;
    \\const device bfloat16_t* srow = src + size_t(row) * size_t(GN);
    \\float rq_v[NB][8];
    \\float rq_am = 0.0f;
    \\#pragma clang loop unroll(full)
    \\for (int j = 0; j < NB; ++j) {
    \\  const int c_loc = j * 256 + 8 * int(lane);
    \\  const uint col = sg * uint(GN) + uint(c_loc);
    \\  const uint4 w4 = *(const device uint4*)(srow + c_loc);
    \\#pragma clang loop unroll(full)
    \\  for (int p = 0; p < 8; ++p) {
    \\    const uint u = w4[p >> 1];
    \\    const float fv = as_type<float>((p & 1) ? (u & 0xffff0000u) : (u << 16));
    \\    rq_v[j][p] = fv * msv_rq_sign(col + uint(p));
    \\  }
    \\  rq_am = max(rq_am, msv_rq_rotate(rq_v[j], lane));
    \\}
    \\threadgroup float rq_max[8];
    \\const float rq_amax = msv_rq_row_amax(rq_am, rq_max, sg, lane, 8u);
    \\const float rq_s = msv_rq_scale(rq_amax);
    \\const size_t dst_row = size_t(row_off[0]) + size_t(row);
    \\device int8_t* oq_dst = (device int8_t*)dst_q;
    \\device float* os_dst = (device float*)dst_s;
    \\#pragma clang loop unroll(full)
    \\for (int j = 0; j < NB; ++j) {
    \\  const int c_loc = j * 256 + 8 * int(lane);
    \\  msv_rq_store(rq_v[j], rq_s, oq_dst + dst_row * size_t(8 * GN) + size_t(sg) * size_t(GN) + size_t(c_loc));
    \\}
    \\if (tid == 0u) os_dst[dst_row] = rq_s;
    \\
;

var woa_join_into_logged: std.atomic.Value(bool) = .init(false);

fn woaJoinRqIntoKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&kern_mu);
    defer _ = std.c.pthread_mutex_unlock(&kern_mu);
    if (woa_join_rq_into_k) |k| return k;
    const k = try dsv41.buildKernel(
        "dsv41_woa_join_rq8_into",
        &.{ "y0", "y1", "y2", "y3", "y4", "y5", "y6", "y7", "dst_q", "dst_s", "row_off" },
        &.{"dummy"},
        WOA_JOIN_RQ_INTO_SRC,
        WOA_JOIN_RQ_INTO_HEADER.ptr,
    );
    woa_join_rq_into_k = k;
    return k;
}

/// Fused 8-group `wo_a` join + HINT8-RF H256 quantize written directly into `[row_off .. row_off + rows)`
/// of preallocated `(dst_q [L, 8*GN] int8, dst_s [L] f32)` (skips cross-wave `concat`, 0-ULP identical).
pub fn woaJoinRq8Into(sc: *dsv41.Scope, ys: [8]A, dst_q: A, dst_s: A, row_off: usize) !void {
    const sh = mlx.getShape(ys[0]);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0 or @rem(sh[1], 256) != 0) return error.InvalidShape;
    const rows: c_int = sh[0];
    const gn: c_int = sh[1];
    for (ys) |y| {
        if (mlx.mlx_array_dtype(y) != .bfloat16) return error.InvalidShape;
        const ysh = mlx.getShape(y);
        if (ysh.len != 2 or ysh[0] != rows or ysh[1] != gn) return error.InvalidShape;
    }
    const dq_sh = mlx.getShape(dst_q);
    const ds_sh = mlx.getShape(dst_s);
    if (mlx.mlx_array_dtype(dst_q) != .int8 or mlx.mlx_array_dtype(dst_s) != .float32) return error.InvalidShape;
    if (dq_sh.len != 2 or dq_sh[1] != 8 * gn or ds_sh.len != 1 or ds_sh[0] != dq_sh[0]) return error.InvalidShape;
    if (row_off + @as(usize, @intCast(rows)) > @as(usize, @intCast(dq_sh[0]))) return error.InvalidShape;
    if (!woa_join_into_logged.swap(true, .monotonic)) {
        @import("mlx_serve").log.info("[dsv41] DS41_HINT8_WOA_JOIN_INTO=1 engaged (direct-slice wo_a join+H256 quantize, skipping cross-wave concat, K={d})\n", .{8 * gn});
    }
    const ro_val: [1]c_int = .{@intCast(row_off)};
    const ro = try sc.keep(mlx.mlx_array_new_data(&ro_val, &[_]c_int{1}, 1, .int32));
    var in_arrs: [11]A = undefined;
    for (0..8) |i| in_arrs[i] = ys[i];
    in_arrs[8] = dst_q;
    in_arrs[9] = dst_s;
    in_arrs[10] = ro;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{1}, 1, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, rows * 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GN", gn));
    const iv = mlx.mlx_vector_array_new_data(&in_arrs, in_arrs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try woaJoinRqIntoKernel(), iv, cfg, sc.s));
    var dum_raw = mlx.mlx_array_new();
    _ = try sc.res(mlx.mlx_vector_array_get(&dum_raw, ov, 0), &dum_raw);
    _ = rows_written.fetchAdd(@intCast(rows), .monotonic);
}

/// hc_v2_fin with the epilogue (`hv2.finLaunch` with `rq`), the current plant's variant.
pub fn finKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&kern_mu);
    defer _ = std.c.pthread_mutex_unlock(&kern_mu);
    const p = @intFromEnum(plant);
    if (fin_k[p]) |k| return k;
    const k = try dsv41.buildKernel("dsv41_hc_v2_fin_rq", &hv2.fin_ins, &fin_outs, hv2.fin_source ++ FIN_TAIL, fin_headers[p].ptr);
    fin_k[p] = k;
    return k;
}

fn rmsKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&kern_mu);
    defer _ = std.c.pthread_mutex_unlock(&kern_mu);
    const p = @intFromEnum(plant);
    if (rms_k[p]) |k| return k;
    const iv = mlx.mlx_vector_string_new_data(&[_][*:0]const u8{ "x", "w", "eps" }, 3);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&[_][*:0]const u8{ "out", "oq", "os" }, 3);
    defer _ = mlx.mlx_vector_string_free(ov);
    // As rms_rows: the input read where its rows lie (`x_strides`), not made contiguous.
    const k = mlx.mlx_fast_metal_kernel_new("dsv41_rms_rows_rq", iv, ov, dsv41.rms_rows_source ++ RMS_TAIL, rms_headers[p].ptr, false, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    rms_k[p] = k;
    return k;
}

fn actKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&kern_mu);
    defer _ = std.c.pthread_mutex_unlock(&kern_mu);
    const p = @intFromEnum(plant);
    if (act_k[p]) |k| return k;
    const k = try dsv41.buildKernel("dsv41_shared_act_rq", &dsv41.MOE_ACT_INS, &.{ "out", "oq", "os" }, ACT_SRC, headers[p].ptr);
    act_k[p] = k;
    return k;
}

/// A produced activation with its HINT8-RF codes.
pub const Rows = struct { y: A, c: pfint8.Codes };

fn apply(sc: *dsv41.Scope, k: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config, ins: []const A) ![3]A {
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, sc.s));
    var o: [3]A = undefined;
    for (&o, 0..) |*x, i| {
        var a = mlx.mlx_array_new();
        x.* = try sc.res(mlx.mlx_vector_array_get(&a, ov, i), &a);
    }
    return o;
}

/// `rmsRows`'s words with the epilogue: `x` [rows, AX] bf16 rms-normed by `w`, and the rows' codes. Null where
/// `rmsRows` declines, or AX is no multiple of 256.
pub fn rmsRowsRq(sc: *dsv41.Scope, x: A, w: A, eps: f32) !?Rows {
    const sh = mlx.getShape(x);
    if (sh.len != 2 or @rem(sh[1], 256) != 0 or mlx.mlx_array_dtype(x) != .bfloat16) return null;
    // rmsRows' own conditions (its switch, the stream, the widths, the dtypes): it declines, so does this.
    if (!dsv41.rmsRowsServes(sc, x, w)) return null;
    const n: usize = @intCast(sh[1]);
    const tg = ((n + 3) / 4 + 31) / 32 * 32;
    const ev = try sc.keep(mlx.mlx_array_new_data(&[_]f32{eps}, &[_]c_int{1}, 1, .float32));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ sh[0], sh[1] }, 2, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ sh[0], sh[1] }, 2, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{sh[0]}, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @intCast(tg * @as(usize, @intCast(sh[0]))), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @intCast(tg), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "AX", @intCast(n)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const o = try apply(sc, try rmsKernel(), cfg, &.{ x, w, ev });
    _ = rows_written.fetchAdd(@intCast(sh[0]), .monotonic);
    return .{ .y = o[0], .c = .{ .q = o[1], .s = o[2] } };
}

/// The shared expert's SwiGLU of `y` [L, 2N] (gate, then up) with `wts` [L] f32 and the clamp `lim` [1] f32, as
/// moe_act.metal computes it (`out` [L, N] in `dt`), and the rows' codes. Null for N no multiple of 256 or a dtype
/// other than bf16.
pub fn sharedActRq(sc: *dsv41.Scope, y: A, wts: A, lim: A, dt: mlx.mlx_dtype) !?Rows {
    const sh = mlx.getShape(y);
    if (sh.len != 2 or dt != .bfloat16 or mlx.mlx_array_dtype(y) != .bfloat16 or @rem(sh[1], 512) != 0) return null;
    const n = @divExact(sh[1], 2);
    if (@divExact(n, 8) > 1024) return null;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ sh[0], n }, 2, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ sh[0], n }, 2, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{sh[0]}, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, sh[0] * @divExact(n, 8), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @divExact(n, 8), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    const o = try apply(sc, try actKernel(), cfg, &.{ y, wts, lim });
    _ = rows_written.fetchAdd(@intCast(sh[0]), .monotonic);
    return .{ .y = o[0], .c = .{ .q = o[1], .s = o[2] } };
}

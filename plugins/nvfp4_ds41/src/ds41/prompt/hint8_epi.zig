//! `NVFP4_DS41_PF_INT8=5`'s served activation quantize (design 3.4): a producer that holds a whole row writes the row's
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
const mlx = @import("mlx_serve").mlx;
const tnx = @import("turbonax");
const dsv41 = @import("../deepseek_v41.zig");
const hv2 = @import("hc_v2.zig");
const pfint8 = @import("pf_int8.zig");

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
    "#define HINT8_RQ_PLANT 0\n" ++ tnx.RQ_HEADER,
    "#define HINT8_RQ_PLANT 1\n" ++ tnx.RQ_HEADER,
    "#define HINT8_RQ_PLANT 2\n" ++ tnx.RQ_HEADER,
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

/// hc_v2_fin's epilogue: TG / 32 SIMD groups take the row's D / 256 blocks in turn from the stored h; the rotated values
/// wait in registers for the row's scale. Outputs hq [L, D] int8, hs [L] f32.
const FIN_TAIL =
    \\
    \\// NVFP4_DS41_PF_INT8=5 (hint8_epi.zig): the row's HINT8-RF codes and scale from the stored h.
    \\#if HINT8_RQ_PLANT == 1
    \\if (tid == 0) h[size_t(l) * D] = T(float(h[size_t(l) * D]) * 2.0f + 1.0f);
    \\#endif
    \\static_assert(D % (256 * (TG / 32)) == 0, "whole blocks a SIMD group");
    \\threadgroup_barrier(mem_flags::mem_device);
    \\threadgroup float rq_max[TG / 32];
    \\float rq_v[D / 256 / (TG / 32)][8];
    \\float rq_am = 0.0f;
    \\for (int j = 0; j < D / 256 / (TG / 32); ++j) {
    \\  const int k0 = (int(sg) + j * (TG / 32)) * 256 + 8 * int(lane);
    \\  const device T* rq_src = h + size_t(l) * D + k0;
    \\  for (int p = 0; p < 8; ++p) rq_v[j][p] = float(rq_src[p]) * msv_rq_sign(uint(k0 + p));
    \\  rq_am = max(rq_am, msv_rq_rotate(rq_v[j], lane));
    \\}
    \\const float rq_amax = msv_rq_row_amax(rq_am, rq_max, sg, lane, uint(TG / 32));
    \\
++ SCALE ++
    \\for (int j = 0; j < D / 256 / (TG / 32); ++j)
    \\  msv_rq_store(rq_v[j], rq_s, hq + size_t(l) * D + (int(sg) + j * (TG / 32)) * 256 + 8 * int(lane));
    \\if (tid == 0) hs[l] = rq_s;
    \\
;

/// rms_rows' epilogue: SIMD group g (g < AX / 256) takes block g of the stored row (AX / 128 groups a row, so every
/// block has one); the others add nothing to the row's maximum. Outputs oq [rows, AX] int8, os [rows] f32.
const RMS_TAIL =
    \\
    \\// NVFP4_DS41_PF_INT8=5 (hint8_epi.zig): the row's HINT8-RF codes and scale from the stored row.
    \\#if HINT8_RQ_PLANT == 1
    \\if (lid == 0) out[gid * size_t(axis_size)] = T(float(out[gid * size_t(axis_size)]) * 2.0f + 1.0f);
    \\#endif
    \\static_assert(AX % 256 == 0, "whole blocks");
    \\threadgroup_barrier(mem_flags::mem_device);
    \\threadgroup float rq_max[SIMD_SIZE];
    \\float rq_v[8];
    \\float rq_am = 0.0f;
    \\const int rq_k0 = int(simd_group_id) * 256 + 8 * int(simd_lane_id);
    \\const bool rq_on = int(simd_group_id) < AX / 256;
    \\if (rq_on) {
    \\  const device T* rq_src = out + gid * size_t(axis_size) + rq_k0;
    \\  for (int p = 0; p < 8; ++p) rq_v[p] = float(rq_src[p]) * msv_rq_sign(uint(rq_k0 + p));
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
    \\  if (lim[0] > 0.0f) { g = metal::min(g, lim[0]); u = metal::clamp(u, -lim[0], lim[0]); }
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

var fin_k: [3]?mlx.mlx_fast_metal_kernel = @splat(null);
var rms_k: [3]?mlx.mlx_fast_metal_kernel = @splat(null);
var act_k: [3]?mlx.mlx_fast_metal_kernel = @splat(null);
/// Rows whose codes an epilogue wrote (a test's proof the producers served).
pub var rows_written: std.atomic.Value(usize) = .init(0);

/// hc_v2_fin with the epilogue (`hv2.finLaunch` with `rq`), the current plant's variant.
pub fn finKernel() !mlx.mlx_fast_metal_kernel {
    const p = @intFromEnum(plant);
    if (fin_k[p]) |k| return k;
    const k = try dsv41.buildKernel("dsv41_hc_v2_fin_rq", &hv2.fin_ins, &fin_outs, hv2.fin_source ++ FIN_TAIL, headers[p].ptr);
    fin_k[p] = k;
    return k;
}

fn rmsKernel() !mlx.mlx_fast_metal_kernel {
    const p = @intFromEnum(plant);
    if (rms_k[p]) |k| return k;
    const iv = mlx.mlx_vector_string_new_data(&[_][*:0]const u8{ "x", "w", "eps" }, 3);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&[_][*:0]const u8{ "out", "oq", "os" }, 3);
    defer _ = mlx.mlx_vector_string_free(ov);
    // As rms_rows: the input read where its rows lie (`x_strides`), not made contiguous.
    const k = mlx.mlx_fast_metal_kernel_new("dsv41_rms_rows_rq", iv, ov, dsv41.rms_rows_source ++ RMS_TAIL, headers[p].ptr, false, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    rms_k[p] = k;
    return k;
}

fn actKernel() !mlx.mlx_fast_metal_kernel {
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

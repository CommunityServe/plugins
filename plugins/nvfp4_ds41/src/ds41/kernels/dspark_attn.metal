// @qs_write_inputs: none
// Fused single-pass zero-SMEM, zero-barrier DSpark stage attention + inverse RoPE (`NVFP4_DS41_DSPARK_ATTN`).
// Replaces 18+ unfused FP32 ops (`take` + `concat` + `astype` + 2× `matmul` + softmax + `ropeTail`) per stage
// with ONE dispatch emitting `[B, H * 512]` f32 directly for `dsv41_dec_wo_a_plain`.
//
// Geometry: 1 simdgroup (32 threads) per (row r, head h), grid = (32, H, B) -> 320 simdgroups across 80 cores
// (4 simdgroups/core), each lane owning 16 contiguous dims (d0 = lane * 16 .. d0 + 15).
// Template ints: D (=512), RD (=64), HAS_SLOTS (0 or 1).
// Inputs: q [B, H, D] bf16, kv [B, D] bf16, ds_buf [cap_or_W, D] bf16, slots [W] i32,
//         sink [H] f32, pos [1] i32, periods [RD/2] f32, meta [3] i32 {W, B, H}.
// Output: out [B, H * D] f32.

const uint lane = thread_index_in_simdgroup;
const int h = int(threadgroup_position_in_grid.y);
const int r = int(threadgroup_position_in_grid.z);
const int W = meta[0];
const int B = meta[1];
const int H = meta[2];
if (h >= H || r >= B) return;

const int d0 = int(lane) * 16;
const device uint4* qp4 = (const device uint4*)(q + (size_t(r) * H + h) * D + d0);
const uint4 qr0 = qp4[0];
const uint4 qr1 = qp4[1];

float qv[16];
{
  const uint w[8] = {qr0.x, qr0.y, qr0.z, qr0.w, qr1.x, qr1.y, qr1.z, qr1.w};
#pragma clang loop unroll(full)
  for (short i = 0; i < 8; ++i) {
    const metal::vec<bfloat16_t, 2> bp = as_type<metal::vec<bfloat16_t, 2>>(w[i]);
    qv[i * 2 + 0] = float(bp.x);
    qv[i * 2 + 1] = float(bp.y);
  }
}

float acc[16];
#pragma clang loop unroll(full)
for (short i = 0; i < 16; ++i) acc[i] = 0.0f;

float m_run = sink[h];
float l_run = 1.0f;
const float scale = 0.044194173824159216f; // 1 / sqrt(512)
const int N = W + B;

for (int j = 0; j < N; ++j) {
  const device bfloat16_t* kp = (j < W)
      ? (ds_buf + size_t(HAS_SLOTS ? slots[j] : j) * D + d0)
      : (kv + size_t(j - W) * D + d0);
  const device uint4* kp4 = (const device uint4*)kp;
  const uint4 kr0 = kp4[0];
  const uint4 kr1 = kp4[1];
  const uint w[8] = {kr0.x, kr0.y, kr0.z, kr0.w, kr1.x, kr1.y, kr1.z, kr1.w};

  float kf[16];
  float dot = 0.0f;
#pragma clang loop unroll(full)
  for (short i = 0; i < 8; ++i) {
    const metal::vec<bfloat16_t, 2> bp = as_type<metal::vec<bfloat16_t, 2>>(w[i]);
    const float k0 = float(bp.x);
    const float k1 = float(bp.y);
    kf[i * 2 + 0] = k0;
    kf[i * 2 + 1] = k1;
    dot = metal::fma(qv[i * 2 + 0], k0, dot);
    dot = metal::fma(qv[i * 2 + 1], k1, dot);
  }
  const float score = metal::simd_sum(dot) * scale;
  const float m_new = metal::max(m_run, score);
  const float alpha = metal::fast::exp(m_run - m_new);
  const float p = metal::fast::exp(score - m_new);
  l_run = metal::fma(l_run, alpha, p);
  m_run = m_new;
#pragma clang loop unroll(full)
  for (short i = 0; i < 16; ++i) {
    acc[i] = metal::fma(p, kf[i], acc[i] * alpha);
  }
}

const float inv_l = 1.0f / l_run;
#pragma clang loop unroll(full)
for (short i = 0; i < 16; ++i) acc[i] *= inv_l;

constexpr int HEAD = D - RD;
if (RD > 0 && d0 >= HEAD) {
  const float p_pos = float(pos[0] + r);
#pragma clang loop unroll(full)
  for (short k = 0; k < 16; k += 2) {
    const float theta = p_pos * (1.0f / periods[(d0 + int(k) - HEAD) / 2]);
    const float cs = metal::fast::cos(theta);
    const float sn = metal::fast::sin(theta);
    const float a = acc[k];
    const float b = acc[k + 1];
    acc[k] = a * cs - b * sn;
    acc[k + 1] = a * sn + b * cs;
  }
}

#if defined(DSPARK_ATTN_BF16)
device metal::vec<bfloat16_t, 4>* op4 = (device metal::vec<bfloat16_t, 4>*)(out + (size_t(r) * H + h) * D + d0);
op4[0] = metal::vec<bfloat16_t, 4>(bfloat16_t(acc[0]), bfloat16_t(acc[1]), bfloat16_t(acc[2]), bfloat16_t(acc[3]));
op4[1] = metal::vec<bfloat16_t, 4>(bfloat16_t(acc[4]), bfloat16_t(acc[5]), bfloat16_t(acc[6]), bfloat16_t(acc[7]));
op4[2] = metal::vec<bfloat16_t, 4>(bfloat16_t(acc[8]), bfloat16_t(acc[9]), bfloat16_t(acc[10]), bfloat16_t(acc[11]));
op4[3] = metal::vec<bfloat16_t, 4>(bfloat16_t(acc[12]), bfloat16_t(acc[13]), bfloat16_t(acc[14]), bfloat16_t(acc[15]));
#else
device float4* op4 = (device float4*)(out + (size_t(r) * H + h) * D + d0);
op4[0] = float4(acc[0], acc[1], acc[2], acc[3]);
op4[1] = float4(acc[4], acc[5], acc[6], acc[7]);
op4[2] = float4(acc[8], acc[9], acc[10], acc[11]);
op4[3] = float4(acc[12], acc[13], acc[14], acc[15]);
#endif

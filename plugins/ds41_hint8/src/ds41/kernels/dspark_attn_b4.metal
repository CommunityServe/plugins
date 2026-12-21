// @qs_write_inputs: none
// Direct-ring batched 4-lane DSpark stage attention + inverse RoPE (`DS41_HINT8_BATCH_DSPARK_B4=1`).
// Eliminates per-lane `st.ds[si].read()` (`sc.take` 131 KB ring-copies), `q`/`kv` slices, `heads` concat,
// and cuts stage-attention launches 4x across B=2..16. 0-ULP bit-for-bit identical to per-lane `dspark_attn.metal` (BF16).
//
// Geometry: 1 simdgroup (32 threads) per (row r_glob, head h), grid = (32, H, N_blk * B).
// Inputs (10): q [N_blk*B, H, D] bf16, kv [N_blk*B, D] bf16, ds0..3 [cap_j, D] bf16,
//              sink [H] f32, periods [RD/2] f32, lane_meta [4, 4] i32 {lo, W, cap, pos0}, meta [3] i32 {B, H, N_blk}.
// Output (1): out [N_blk * B, H, D] bf16.

const uint lane = thread_index_in_simdgroup;
const int h = int(threadgroup_position_in_grid.y);
const int rg = int(threadgroup_position_in_grid.z);
const int B = meta[0];
const int H = meta[1];
const int N_blk = meta[2];
if (h >= H || rg >= N_blk * B) return;

// Uniform across the entire simdgroup (all 32 threads share `rg` -> same `slane` and `r`).
const int slane = rg / B;
const int r = rg % B;
const int lo = lane_meta[slane * 4 + 0];
const int W = lane_meta[slane * 4 + 1];
const int cap = lane_meta[slane * 4 + 2];
const int pos0 = lane_meta[slane * 4 + 3];

const device bfloat16_t* ds_l = (slane == 0) ? ds0 : (slane == 1) ? ds1 : (slane == 2) ? ds2 : ds3;
const device bfloat16_t* kv_l = kv + size_t(slane * B) * D;

const int d0 = int(lane) * 16;
const device uint4* qp4 = (const device uint4*)(q + (size_t(rg) * H + h) * D + d0);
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
      ? (ds_l + size_t((lo + j) % cap) * D + d0)
      : (kv_l + size_t(j - W) * D + d0);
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
  const float p_pos = float(pos0 + r);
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

device metal::vec<bfloat16_t, 4>* op4 = (device metal::vec<bfloat16_t, 4>*)(out + (size_t(rg) * H + h) * D + d0);
op4[0] = metal::vec<bfloat16_t, 4>(bfloat16_t(acc[0]), bfloat16_t(acc[1]), bfloat16_t(acc[2]), bfloat16_t(acc[3]));
op4[1] = metal::vec<bfloat16_t, 4>(bfloat16_t(acc[4]), bfloat16_t(acc[5]), bfloat16_t(acc[6]), bfloat16_t(acc[7]));
op4[2] = metal::vec<bfloat16_t, 4>(bfloat16_t(acc[8]), bfloat16_t(acc[9]), bfloat16_t(acc[10]), bfloat16_t(acc[11]));
op4[3] = metal::vec<bfloat16_t, 4>(bfloat16_t(acc[12]), bfloat16_t(acc[13]), bfloat16_t(acc[14]), bfloat16_t(acc[15]));

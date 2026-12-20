// @qs_write_inputs: none
// Single-pass fused S=1 4-lane batched decode attention + sink + in-register inverse RoPE (`NVFP4_DS41_BATCH_ATTN_NOSPLIT=1`).
// Eliminates 100% of split-K `pacc` W+R DRAM traffic (`1.94-7.75 GB/rd` at B=4..16), 40 `attn_merge_batch` launches/rd,
// and `dec_attn_tile_b4`'s `kn` prefetch register array (drops unified SRAM/core well below 96 KiB).
// Inputs (18): q, row_meta, lane_meta, scal, sink, periods, win0..3, comp0..3, topk0..3. Output (1): out [R_blk, H, 512] OT.
constexpr int D = 512;
constexpr int RING = 1 << 24;
constexpr int DS = D / NSG;
constexpr int NU = DS / 32;
constexpr int NT = NSG * 32;
constexpr int EPT = 512 / NT;
constexpr int TPH = 32 / EPT;
typedef metal::vec<T, 8> T8;

static_assert(NSG == 8, "dec_attn_b4_nosplit requires NSG == 8 (NU == 2)");
static_assert(DSP == 1 || DSP == 2, "DSP must be 1 or 2");
static_assert(RD == 0 || (RD % 4 == 0 && RD <= D), "RD must be 0 or multiple of 4 <= D");

const int qi = int(threadgroup_position_in_grid.y);
const int head0 = int(threadgroup_position_in_grid.x) / DSP * 16;
const int dh = int(threadgroup_position_in_grid.x) % DSP;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sg * 32 + lane;

// Uniform across the entire threadgroup (all threads share `qi` -> same stream `slane`).
const int slane = row_meta[qi * 3 + 0];
const int lqi = row_meta[qi * 3 + 1];
const int pos = row_meta[qi * 3 + 2];
const int nc = lane_meta[slane * 4 + 0];
const int window = lane_meta[slane * 4 + 1];
const int cap = lane_meta[slane * 4 + 2];
const int klane = lane_meta[slane * 4 + 3];

const device T* ring_l = (slane == 0) ? win0 : (slane == 1) ? win1 : (slane == 2) ? win2 : win3;
const device T* comp_l = (slane == 0) ? comp0 : (slane == 1) ? comp1 : (slane == 2) ? comp2 : comp3;

const int lo = metal::max(0, pos - window + 1);
const int nw = pos - lo + 1;
const int total = nw + klane;
const int n_groups = (total + 31) / 32;

const short qid = short(lane >> 2);
const short fm = short((qid & 4) | ((lane >> 1) & 3));
const short ff = short((qid & 2) | (lane & 1));
const int d0 = int(sg) * DS + 8 * ff;
const bool pv_mine = (DSP == 1) || (int(sg) / (NSG / DSP) == dh);

if (total <= 0) {
  if (pv_mine) {
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      device OT* orow = out + (size_t(qi) * H + head0 + fm + 8 * i) * D + d0;
      const metal::vec<OT, 4> z = metal::vec<OT, 4>(OT(0.0f));
      *(device metal::vec<OT, 4>*)(orow) = z;
      *(device metal::vec<OT, 4>*)(orow + 4) = z;
      *(device metal::vec<OT, 4>*)(orow + 32) = z;
      *(device metal::vec<OT, 4>*)(orow + 36) = z;
    }
  }
  return;
}

threadgroup int sel[32];
threadgroup float red[NSG][32][20];
threadgroup half p_hi[32][16];
threadgroup half p_lo[32][16];
threadgroup float alpha_s[16];

T8 qv[2][NU];
#pragma clang loop unroll(full)
for (short i = 0; i < 2; ++i)
  #pragma clang loop unroll(full)
  for (short u = 0; u < NU; ++u)
    qv[i][u] = *(const device T8*)(q + (size_t(qi) * H + head0 + fm + 8 * i) * D + d0 + 32 * u);

auto krow = [&](int s) -> const device T* {
  return s >= RING ? ring_l + size_t(s - RING) * D : comp_l + size_t(metal::max(s, 0)) * D;
};

constexpr auto qk_desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<qk_desc, execution_simdgroup> qk_op;
constexpr auto pv_desc = matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<pv_desc, execution_simdgroup> pv_op;

auto qa = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
auto kb = qk_op.template get_right_input_cooperative_tensor<T, T, float>();
auto sc = qk_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
auto pa = pv_op.template get_left_input_cooperative_tensor<half, T, float>();
auto pz = pv_op.template get_left_input_cooperative_tensor<half, T, float>();
auto pb = pv_op.template get_right_input_cooperative_tensor<half, T, float>();
auto o0 = pv_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
auto o1 = pv_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
for (short e = 0; e < 16; ++e) {
  o0[e] = 0.0f;
  o1[e] = 0.0f;
}

const int sh = int(tid) / TPH;
const int sk = (int(tid) % TPH) * EPT;
const int sf = (sk >> 2) & 3, sfm = sh & 7;
const int sl = (((sfm >> 2) & 1) << 4) | (((sf >> 1) & 1) << 3) | ((sfm & 3) << 1) | (sf & 1);
const int se = (sk >> 4) * 8 + (sh >> 3) * 4 + (sk & 3);
const float scale = scal[0];
float m_run = -FLT_MAX, l_run = 0.0f;

#pragma clang loop unroll(disable)
for (int g = 0; g < n_groups; ++g) {
  if (tid < 32u) {
    const int t = g * 32 + int(tid);
    int s = -1;
    if (t < total) {
      if (t < nw) s = RING | ((lo + t) % cap);
      else {
        const int tidx = lqi * klane + t - nw;
        const int c = (slane == 0) ? topk0[tidx] : (slane == 1) ? topk1[tidx] : (slane == 2) ? topk2[tidx] : topk3[tidx];
        if (c >= 0 && c < nc) s = c;
      }
    }
    sel[tid] = s;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  T8 kc[2][2][NU];
  #pragma clang loop unroll(full)
  for (short a = 0; a < 2; ++a)
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      const device T* kr_ = krow(sel[a * 16 + fm + 8 * i]) + d0;
      #pragma clang loop unroll(full)
      for (short u = 0; u < NU; ++u) kc[a][i][u] = *(const device T8*)(kr_ + 32 * u);
    }

  for (short e = 0; e < 16; ++e) sc[e] = 0.0f;
  #pragma clang loop unroll(full)
  for (short t = 0; t < 2 * NU; ++t) {
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      qa[j] = qv[0][t >> 1][4 * (t & 1) + j];
      qa[4 + j] = qv[1][t >> 1][4 * (t & 1) + j];
    }
    #pragma clang loop unroll(full)
    for (short tn = 0; tn < 2; ++tn)
      #pragma clang loop unroll(full)
      for (short i = 0; i < 2; ++i)
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kc[tn][i][t >> 1][4 * (t & 1) + j];
    qk_op.run(qa, kb, sc);
  }
  {
    threadgroup float4* rp = (threadgroup float4*)&red[sg][lane][0];
    rp[0] = float4(sc[0], sc[1], sc[2], sc[3]);
    rp[1] = float4(sc[4], sc[5], sc[6], sc[7]);
    rp[2] = float4(sc[8], sc[9], sc[10], sc[11]);
    rp[3] = float4(sc[12], sc[13], sc[14], sc[15]);
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  {
    float v[EPT];
    #pragma clang loop unroll(full)
    for (int x = 0; x < EPT; ++x) v[x] = 0.0f;
    #pragma clang loop unroll(full)
    for (int s = 0; s < NSG; ++s)
      #pragma clang loop unroll(full)
      for (int x = 0; x < EPT; ++x) v[x] += red[s][sl][se + x];
    bool ok[EPT];
    float gm = -FLT_MAX;
    #pragma clang loop unroll(full)
    for (int x = 0; x < EPT; ++x) {
      ok[x] = sel[sk + x] >= 0;
      gm = ok[x] ? metal::max(gm, v[x]) : gm;
    }
    #pragma clang loop unroll(full)
    for (ushort o = 1; o < TPH; o <<= 1) gm = metal::max(gm, metal::simd_shuffle_xor(gm, o));
    const float m_new = metal::max(m_run, gm);
    const float mo = m_run == -FLT_MAX ? -FLT_MAX : m_run * scale;
    const float mn = m_new == -FLT_MAX ? -FLT_MAX : m_new * scale;
    const float alpha = metal::fast::exp(mo - mn);
    float rs = 0.0f;
    #pragma clang loop unroll(full)
    for (int x = 0; x < EPT; ++x) {
      const float e = ok[x] ? metal::fast::exp(v[x] * scale - mn) : 0.0f;
      const half hi = half(e);
      p_hi[sl][se + x] = hi;
      p_lo[sl][se + x] = half(e - float(hi));
      rs += e;
    }
    #pragma clang loop unroll(full)
    for (ushort o = 1; o < TPH; o <<= 1) rs += metal::simd_shuffle_xor(rs, o);
    l_run = l_run * alpha + rs;
    m_run = m_new;
    if (int(tid) % TPH == 0) alpha_s[sh] = alpha;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  if (pv_mine && g > 0) {
    const float a0 = alpha_s[fm], a1 = alpha_s[fm + 8];
    for (short e = 0; e < 16; ++e) {
      const float a = (e & 4) ? a1 : a0;
      o0[e] *= a;
      o1[e] *= a;
    }
  }
  #pragma clang loop unroll(full)
  for (short ks = 0; ks < 2; ++ks) {
    if (!pv_mine || g * 32 + ks * 16 >= total) break;
    const metal::vec<half, 8> h = *(const threadgroup metal::vec<half, 8>*)(&p_hi[lane][ks * 8]);
    const metal::vec<half, 8> l = *(const threadgroup metal::vec<half, 8>*)(&p_lo[lane][ks * 8]);
    for (short e = 0; e < 8; ++e) {
      pa[e] = h[e];
      pz[e] = l[e];
    }
    #pragma clang loop unroll(full)
    for (short np = 0; np < NU; ++np) {
      #pragma clang loop unroll(full)
      for (short tn = 0; tn < 2; ++tn)
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i)
          #pragma clang loop unroll(full)
          for (short j = 0; j < 4; ++j) pb[tn * 8 + i * 4 + j] = kc[ks][i][np][4 * tn + j];
      if (np == 0) {
        pv_op.run(pa, pb, o0);
        pv_op.run(pz, pb, o0);
      } else {
        pv_op.run(pa, pb, o1);
        pv_op.run(pz, pb, o1);
      }
    }
  }
}

// Ensure all `pv_mine` simdgroups finished reading `alpha_s` before overwriting with sink-merged inv_l.
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

if (int(tid) % TPH == 0) {
  const float s_val = float(sink[head0 + sh]);
  const float m_s = (l_run > 0.0f) ? (m_run * scale) : -INFINITY;
  const float M = metal::max(m_s, s_val);
  const float w_o = (l_run > 0.0f) ? metal::exp(m_s - M) : 0.0f;
  const float tot = metal::exp(s_val - M) + l_run * w_o;
  alpha_s[sh] = (tot > 0.0f) ? (w_o / tot) : 0.0f;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

if (pv_mine) {
  const float w0 = alpha_s[fm];
  const float w1 = alpha_s[fm + 8];
  const float fpos = float(pos);
  auto store4 = [&](device OT* dst, float v0, float v1, float v2, float v3, int d_start) {
    const OT c0 = OT(v0), c1 = OT(v1), c2 = OT(v2), c3 = OT(v3);
    if (RD > 0 && d_start >= D - RD) {
      const int p0 = (d_start - (D - RD)) / 2;
      const float x0 = float(c0), x1 = float(c1);
      const float th0 = fpos * (1.0f / periods[p0]);
      const float cs0 = metal::fast::cos(th0), sn0 = metal::fast::sin(th0);
      const OT r0 = OT(x0 * cs0 - x1 * sn0), r1 = OT(x0 * sn0 + x1 * cs0);
      const float x2 = float(c2), x3 = float(c3);
      const float th1 = fpos * (1.0f / periods[p0 + 1]);
      const float cs1 = metal::fast::cos(th1), sn1 = metal::fast::sin(th1);
      const OT r2 = OT(x2 * cs1 - x3 * sn1), r3 = OT(x2 * sn1 + x3 * cs1);
      *(device metal::vec<OT, 4>*)dst = metal::vec<OT, 4>(r0, r1, r2, r3);
    } else {
      *(device metal::vec<OT, 4>*)dst = metal::vec<OT, 4>(c0, c1, c2, c3);
    }
  };
  #pragma clang loop unroll(full)
  for (short i = 0; i < 2; ++i) {
    const float w = (i == 0) ? w0 : w1;
    device OT* orow = out + (size_t(qi) * H + head0 + fm + 8 * i) * D + d0;
    const short e = i * 4;
    store4(orow,      o0[e] * w,     o0[e + 1] * w,  o0[e + 2] * w,  o0[e + 3] * w,  d0);
    store4(orow + 4,  o0[e + 8] * w, o0[e + 9] * w,  o0[e + 10] * w, o0[e + 11] * w, d0 + 4);
    store4(orow + 32, o1[e] * w,     o1[e + 1] * w,  o1[e + 2] * w,  o1[e + 3] * w,  d0 + 32);
    store4(orow + 36, o1[e + 8] * w, o1[e + 9] * w,  o1[e + 10] * w, o1[e + 11] * w, d0 + 36);
  }
}

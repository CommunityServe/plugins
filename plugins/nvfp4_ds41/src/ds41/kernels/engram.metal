// @qs_write_inputs: none
#pragma clang fp contract(off)
const uint t = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int TG = threads_per_threadgroup.x, j = threadgroup_position_in_grid.y, l = threadgroup_position_in_grid.z;
const int HC = qk_shape[0], D = qk_shape[1];
const size_t xo = (size_t(l) * HC + j) * D, ko = size_t(l) * (HC + 1) * D + size_t(j) * D, vo = size_t(l) * (HC + 1) * D + size_t(HC) * D;
threadgroup float part[3][32];
threadgroup float gate_s;
float sh = 0.0f, sk = 0.0f, sd = 0.0f;
const int blocks = D / (TG * 4), extra = D - blocks * TG * 4;
const bool vec_fast = (sizeof(OT) == 2) && ((D & 3) == 0) && (blocks <= 2);
metal::vec<OT, 4> x_cache[3];
if (vec_fast) {
  for (int b = 0; b <= blocks; ++b) {
    const int c0 = b * TG * 4 + int(t) * 4;
    if (c0 < D) {
      const metal::vec<OT, 4> xv = *(const device metal::vec<OT, 4>*)(x + xo + c0);
      const metal::vec<OT, 4> kv4 = *(const device metal::vec<OT, 4>*)(kv + ko + c0);
      x_cache[b] = xv;
      const size_t qo = size_t(j) * D + c0;
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; ++i) {
        const float hv = float(xv[i]), kk = float(kv4[i]);
        const float h2 = hv * hv, k2 = kk * kk, hq = hv * qk[qo + i];
        const float p = hq * kk;
        sh = h2 + sh;
        sk = k2 + sk;
        sd = p + sd;
      }
    }
  }
} else {
  for (int b = 0; b <= blocks; ++b) {
    const int c0 = b * TG * 4 + int(t) * 4;
    const int n = b < blocks ? 4 : metal::clamp(extra - int(t) * 4, 0, 4);
    for (int i = 0; i < n; ++i) {
      const float hv = float(x[xo + c0 + i]), kk = float(kv[ko + c0 + i]);
      const float h2 = hv * hv, k2 = kk * kk, hq = hv * qk[size_t(j) * D + c0 + i];
      const float p = hq * kk;
      sh = h2 + sh;
      sk = k2 + sk;
      sd = p + sd;
    }
  }
}
if (TG > 1) {
  sh = metal::simd_sum(sh);
  sk = metal::simd_sum(sk);
  sd = metal::simd_sum(sd);
}
if (TG > 32) {
  if (lane == 0) { part[0][sg] = sh; part[1][sg] = sk; part[2][sg] = sd; }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  const bool own = int(t) < TG / 32;
  sh = metal::simd_sum(own ? part[0][t] : 0.0f);
  sk = metal::simd_sum(own ? part[1][t] : 0.0f);
  sd = metal::simd_sum(own ? part[2][t] : 0.0f);
}
if (t == 0) {
  const float mh = sh * cst[0], mk = sk * cst[0];
  const float eh = mh + cst[1], ek = mk + cst[1];
  const float rh = metal::precise::rsqrt(eh), rk = metal::precise::rsqrt(ek);
  const float rr = rh * rk;
  const float d1 = sd * rr;
  const float dot = d1 * cst[2];
  const float ad = metal::abs(dot);
  const bool ad_nan = (as_type<uint>(ad) & 0x7fffffffu) > 0x7f800000u;
  const float mg = metal::precise::sqrt(ad_nan || ad > 1e-6f ? ad : 1e-6f);
  const float s = dot < 0.0f ? -mg : mg;
  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(s)));
  gate_s = s < 0.0f ? y : 1.0f - y;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
const float g = gate_s;
if (vec_fast) {
  for (int b = 0; b <= blocks; ++b) {
    const int c0 = b * TG * 4 + int(t) * 4;
    if (c0 < D) {
      const metal::vec<OT, 4> vv = *(const device metal::vec<OT, 4>*)(kv + vo + c0);
      const metal::vec<OT, 4> xv = x_cache[b];
      metal::vec<OT, 4> ov;
#pragma clang loop unroll(full)
      for (int i = 0; i < 4; ++i) {
        const float gv = g * float(vv[i]);
        ov[i] = OT(float(xv[i]) + gv);
      }
      *(device metal::vec<OT, 4>*)(out + xo + c0) = ov;
    }
  }
} else {
  for (int c = t; c < D; c += TG) {
    const float gv = g * float(kv[vo + c]);
    out[xo + c] = OT(float(x[xo + c]) + gv);
  }
}
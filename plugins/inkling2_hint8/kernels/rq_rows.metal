// The staged int8 tail of the scalar row kernels (`pre.metal`, `norm.metal` ROW 1, `mid.metal` ONE_TG), after a head
// (`pre_rq.metal`, `norm_rq.metal`, `mid_rq.metal`) that staged the row's RQ_J rows in `rq_x` [RQ_J * D] (RQ_T, the
// row dtype) exactly as the kernel stores them: each row rotated and quantized as w8a8's GEMM reads it
// (TurboNAX's `rq.metal`, `RQ_HEADER`), XQ [RQ_J, rq_s, D] int8 and XS [RQ_J, rq_s] f32; SIGNS [D] RQ_T is w8a8's +-1 vector. A SIMD
// group a block of 256 (a lane 8 contiguous values), the RQ_J * D / 256 blocks dealt over the threadgroup's groups.
// One threadgroup a row, every thread live (the barriers).
#ifndef RQ_T
#define RQ_T T
#endif
static_assert(D % 256 == 0 && TG % 32 == 0, "blocks of 256 over whole SIMD groups");
threadgroup_barrier(mem_flags::mem_threadgroup);
constexpr uint RQ_NB = D / 256;
constexpr uint RQ_ALL = RQ_J * RQ_NB;
constexpr uint RQ_CH = (RQ_ALL + NSG - 1) / NSG;
threadgroup float rq_max[RQ_ALL];
float rq_v[RQ_CH][8];
for (uint c = 0; c < RQ_CH; c++) {
  const uint b = sg + NSG * c;
  if (b >= RQ_ALL) break;
  const uint col = (b % RQ_NB) * 256 + lane * 8;
  const threadgroup RQ_T* src = rq_x + (b / RQ_NB) * D + col;
  const vec<RQ_T, 4> s0 = *(const device vec<RQ_T, 4>*)(SIGNS + col);
  const vec<RQ_T, 4> s1 = *(const device vec<RQ_T, 4>*)(SIGNS + col + 4);
  for (int p = 0; p < 4; p++) {
    rq_v[c][p] = float(src[p]) * float(s0[p]);
    rq_v[c][p + 4] = float(src[p + 4]) * float(s1[p]);
  }
  const float am = msv_rq_rotate(rq_v[c], lane);
  if (lane == 0) rq_max[b] = am;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint c = 0; c < RQ_CH; c++) {
  const uint b = sg + NSG * c;
  if (b >= RQ_ALL) break;
  const uint j = b / RQ_NB;
  float amax = rq_max[j * RQ_NB];
  for (uint i = 1; i < RQ_NB; i++) amax = max(amax, rq_max[j * RQ_NB + i]);
  const float sc = msv_rq_scale(amax);
  msv_rq_store(rq_v[c], sc, XQ + (size_t(j) * rq_s + row) * D + (b % RQ_NB) * 256 + lane * 8);
  if (b % RQ_NB == 0 && lane == 0) XS[j * rq_s + row] = sc;
}

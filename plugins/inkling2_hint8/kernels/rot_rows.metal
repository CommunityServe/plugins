// The staged rotation tail of the scalar row kernels at a verify's rows (NORM_ROT: `pre.metal`, `norm_step.metal`),
// after a head (`pre_rot.metal`, `norm_step_rot.metal`) that staged ROT_J rows of ROT_W columns, from column rot_c0, in
// `rot_x` [ROT_J * ROT_W] (T) exactly as the kernel stores them in X: each block of 256 rotated by HINT8's Hadamard
// transform with w8a8's +-1 vector and the 1/16 scale (`msv_rq_rotate`, the rotation `turbonax.rotateHint8X` applies),
// X_ROT [ROT_J, rot_s, D] bf16, the GEMV's pre-rotated input. A SIMD group a block (a lane 8 contiguous values), the
// blocks dealt over the threadgroup's groups. Every thread of the threadgroup live (the barrier).
static_assert(ROT_W % 256 == 0 && TG % 32 == 0, "whole blocks of 256 over whole SIMD groups");
threadgroup_barrier(mem_flags::mem_threadgroup);
constexpr uint ROT_NB = ROT_W / 256;
constexpr uint ROT_ALL = ROT_J * ROT_NB;
for (uint b = sg; b < ROT_ALL; b += NSG) {
  const uint rj = b / ROT_NB;
  const uint col = (b % ROT_NB) * 256 + lane * 8;
  float rv[8];
  for (uint p = 0; p < 8; p++) rv[p] = float(rot_x[rj * ROT_W + col + p]) * msv_rq_sign(rot_c0 + col + p);
  (void)msv_rq_rotate(rv, lane);
  const size_t at = (size_t(rj) * rot_s + row) * D + rot_c0 + col;
  *(device vec<bfloat, 4>*)(X_ROT + at) = vec<bfloat, 4>(bfloat(rv[0]), bfloat(rv[1]), bfloat(rv[2]), bfloat(rv[3]));
  *(device vec<bfloat, 4>*)(X_ROT + at + 4) = vec<bfloat, 4>(bfloat(rv[4]), bfloat(rv[5]), bfloat(rv[6]), bfloat(rv[7]));
}

// @qs_write_inputs: none
// Batched per-row RoPE tail on Q `[R, H, D]` using per-row `pos [R]` i32:
// 1 launch across all N lanes instead of N × 12 unfused slice/rope/concat ops per layer.
// Grid: (32, H, R), TG: (32, 1, 1). Each lane owns 16 contiguous elements (D=512, RD=64).
const uint lane = thread_index_in_simdgroup;
const uint h = threadgroup_position_in_grid.y;
const uint r = threadgroup_position_in_grid.z;
constexpr int HEAD = D - RD;
const int d0 = int(lane) * 16;
const size_t off = (size_t(r) * size_t(H) + size_t(h)) * size_t(D) + size_t(d0);
if (d0 < HEAD) {
  const device uint4* src = (const device uint4*)(q + off);
  device uint4* dst = (device uint4*)(out + off);
  dst[0] = src[0];
  dst[1] = src[1];
  return;
}
const float p = float(pos[r]);
const device T* src = q + off;
device T* dst = out + off;
#pragma unroll
for (int i = 0; i < 16; i += 2) {
  const int pair = (d0 + i - HEAD) / 2;
  const float theta = p * (1.0f / periods[pair]);
  const float cs = metal::fast::cos(theta);
  const float sn = metal::fast::sin(theta);
  const float x1 = float(src[i]);
  const float x2 = float(src[i + 1]);
  dst[i] = T(x1 * cs - x2 * sn);
  dst[i + 1] = T(x1 * sn + x2 * cs);
}

threadgroup bfloat4 storage[2 * 16 * KEY / 4];
threadgroup bfloat* piece = (threadgroup bfloat*)storage;
threadgroup float shift[16];

// Four threads a row, 48 key channels each.
const int row = tid >> 2, i0 = (tid & 3) * (KEY / 4);
const bool live = r0 + row < R;
const device bfloat* qrow = q + (size_t(live ? r0 + row : 0) * HQ + h * HEAD);
float acc = 0.0f;
for (int i = i0; i < i0 + KEY / 4; i += 4) {
  const size_t at = (size_t(h) * PER_HEAD + i) * (LAT / 64) + g;
  const float4 x = live ? float4(*(const device bfloat4*)(qrow + i)) : float4(0.0f);
  const float4 scale = float4(s[at], s[at + 8], s[at + 16], s[at + 24]);
  const float4 v = x * scale;
  const bfloat4 hi = bfloat4(v);
  *(threadgroup bfloat4*)(piece + row * KEY + i) = hi;
  *(threadgroup bfloat4*)(piece + (16 + row) * KEY + i) = bfloat4(v - float4(hi));
  acc = fma(x.x, float(b[at]), acc);
  acc = fma(x.y, float(b[at + 8]), acc);
  acc = fma(x.z, float(b[at + 16]), acc);
  acc = fma(x.w, float(b[at + 24]), acc);
}
// Each aligned quartet stays in one SIMD group. Lane zero adds (0 + 1) + (2 + 3).
acc += simd_shuffle_xor(acc, ushort(1));
acc += simd_shuffle_xor(acc, ushort(2));
if ((tid & 3) == 0) shift[row] = acc;
threadgroup_barrier(mem_flags::mem_threadgroup);

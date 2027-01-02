//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/rows_twin_kept_header.metal and rows_twin_header.metal at 60ae12c3e.
inline vec<bfloat, 4> dsv41_rows_fp8_x4_short(uint q, uint8_t s) {
  const float scale = dsv41_qmv_e8m0(s) * 256.0f;
  const float2 lo = float2(as_type<half2>(((q << 7) & 0x3F803F80u) | ((q << 8) & 0x80008000u))) * scale;
  const float2 hi = float2(as_type<half2>(((q >> 1) & 0x3F803F80u) | (q & 0x80008000u))) * scale;
  const uint p01 = (as_type<uint>(lo.x) >> 16) | (as_type<uint>(hi.x) & 0xFFFF0000u);
  const uint p23 = (as_type<uint>(lo.y) >> 16) | (as_type<uint>(hi.y) & 0xFFFF0000u);
  return as_type<vec<bfloat, 4>>(uint2(p01, p23));
}

// One 16-row tile's partials of every simdgroup summed into simdgroup 0's in fp_qmv_nax's order, then its rows
// [r0, M) stored: the kernels' epilogue for tile `D`, `Ps` the threadgroup's scratch.
template <typename Tile, typename T>
inline void dsv41_rows_store(thread Tile& D, threadgroup float* Ps, device T* y, int r0, int M, int N, uint simd_gid) {
  constexpr int WK = 8;
  constexpr int BN = 32;
  if (simd_gid > 0) {
    D.template store<float, BN, 1>(Ps + (simd_gid - 1) * 16 * BN);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid == 0) {
    for (int i = 0; i < WK - 1; i++) {
      Tile P;
      P.template load<float, BN, 1>(Ps + i * 16 * BN);
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < Tile::kNumFrags; j++) {
        D.val_frags[j] += P.val_frags[j];
      }
    }
    D.store_rows(y + r0 * static_cast<int64_t>(N), N, short(M - r0));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

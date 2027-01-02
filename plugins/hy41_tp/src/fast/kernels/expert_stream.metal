// A prompt's sorted experts, a tile of BM rows by 64 outputs a group, with one unpacked weight tile of 128 inputs in threadgroup memory. The matrix
// unit reads that tile there, and in the down pass the rows too, by itself; each thread has fetched the packed inputs of the next step before the
// products of this one. Order of the inputs and roundings are those of the kit's double-buffered launch, so its words are.
// GATED: an expert's gate rows, then its up rows, the prompt's rows by `rmap`. Else the rows lie sorted.
using namespace omlx_gqmm;
constexpr int STEP = 128, PITCH = STEP + 8, WIDE = GATED ? 2 * N : N;
using Q = AffineQ<bfloat, 64, 4>;
using G = Geo<BM, STEP>;
threadgroup bfloat ws[kBN * PITCH];
uint4 tile;
int column;
if (!tile_of<GX>(tiles, tile_count[0], threadgroup_position_in_grid, WIDE, tile, column)) return;
const uint thread_at = simdgroup_index_in_threadgroup * 32 + thread_index_in_simdgroup;
const bool loads = thread_at < uint(G::kLT);
const int n0 = GATED ? column / 2 : column;
const size_t row0 = size_t(tile.y) * WIDE + n0;
Q gate{scales, biases}, up{scales, biases};
gate.advance(row0 * (K / 64));
const size_t row1 = GATED ? row0 + N : row0;
up.advance(row1 * (K / 64));
const device uchar* codes = (const device uchar*)w;
TileLoader<Q, G, GATED> loader(codes + row0 * (K / 2), codes + row1 * (K / 2), K, gate, up, loads ? thread_at : 0);

// This SIMD group's 32 rows by 32 outputs.
const int m0 = kSM * int(simdgroup_index_in_threadgroup / kWN), n1 = kSN * int(simdgroup_index_in_threadgroup % kWN);
const int held = min(int(kSM), int(tile.z) - m0);
const int slot = int(tile.x) + m0;
uint from[kTM][2];
if (GATED) {
  map_rows(from, rmap, int(tile.x), int(tile.z), m0, K);
} else {
  const short2 at = BaseNAXFrag::get_coord();
  for (short i = 0; i < kTM; i++)
    for (short h = 0; h < 2; h++) from[i][h] = uint(min(slot + i * 16 + h * 8 + int(at.y), x_shape[0] - 1)) * K + at.x;
}
NAXTile<float, kTM, kTN> sums;
sums.clear();
// Rows past the tile are read where there are any, and never stored.
const bool whole = !GATED && slot + (held > 16 ? 32 : 16) <= x_shape[0];
dispatch_bool(held > 16, [&](auto two) {
  dispatch_bool(whole, [&](auto direct) {
    if (loads) loader.fetch(0);
    for (int k = 0; k < K; k += STEP) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (loads) loader.store(ws);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (loads && k + STEP < K) loader.fetch(k / STEP + 1);
      if (held <= 0) continue;
      STEEL_PRAGMA_NO_UNROLL
      for (int d = 0; d < STEP; d += kSK) {
        const threadgroup bfloat* part = ws + n1 * PITCH + d;
        if constexpr (decltype(direct)::value) {
          fed_rows<PITCH>(sums.frag_at(0, 0), sums.frag_at(0, 1), x + size_t(slot) * K + k + d, K, part);
          if constexpr (decltype(two)::value) fed_rows<PITCH>(sums.frag_at(1, 0), sums.frag_at(1, 1), x + size_t(slot + 16) * K + k + d, K, part);
        } else {
          constexpr short parts = decltype(two)::value ? 2 : 1;
          NAXTile<bfloat, parts, kTK> rows;
          load_a_map<bfloat, parts>(rows, x + k + d, from, 0);
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < parts; i++) fed_tile<PITCH>(sums.frag_at(i, 0), sums.frag_at(i, 1), rows.frag_at(i, 0), rows.frag_at(i, 1), part);
        }
      }
    }
  });
});
if (held <= 0) return;
device bfloat* to = y + size_t(slot) * N + n0;
if constexpr (GATED) {
  store_act<bfloat, LIMIT + 1, 0, false>(sums, to + n1 / 2, N, held, sigtab, sigtab, sigtab, tile.y);
} else if (held == kSM) {
  sums.store(to + n1, N);
} else {
  sums.store_safe(to + n1, N, short2(kSN, short(held)));
}

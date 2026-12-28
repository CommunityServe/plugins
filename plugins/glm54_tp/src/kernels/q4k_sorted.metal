// The kit's gather_qmm_nax_mapped over Q4_K banks. EPI 0: one bank. EPI 1: gate and up in one launch, silu(g) * u.
using Q = omlx_gqmm::GlmQ4K<T>;
using G = omlx_gqmm::Geo<BM, BK>;
constexpr int BKP = BK + 16 / sizeof(T);
threadgroup T Ws[(SCHED == 1 ? 2 : 1) * omlx_gqmm::kBN * BKP + PAD / sizeof(T)];
uint4 desc;
int y_col;
if (!omlx_gqmm::tile_of<GX>(tiles, tile_count[0], threadgroup_position_in_grid, params[0], desc, y_col)) return;
Q q{(const device uint4*)blocks, 0};
Q uq{(const device uint4*)up_blocks, 0};
if constexpr (SCHED == 1) {
  omlx_gqmm::gather_mapped_db<T, Q, G, EPI, MAP>(x, rmap, (const device uint8_t*)w, (const device uint8_t*)up_w, q, uq,
      desc, y_col, y, params[0], params[1], Ws, simdgroup_index_in_threadgroup, thread_index_in_simdgroup, sigtab);
} else {
  omlx_gqmm::gather_mapped_seg<T, Q, G, ALIGN_N, ALIGN_K, EPI, MAP>(x, rmap, (const device uint8_t*)w,
      (const device uint8_t*)up_w, q, uq, desc, y_col, y, params[0], params[1], Ws, simdgroup_index_in_threadgroup,
      thread_index_in_simdgroup, sigtab);
}

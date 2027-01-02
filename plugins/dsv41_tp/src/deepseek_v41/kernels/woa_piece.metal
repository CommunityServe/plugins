//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/woa_piece.metal at 60ae12c3 (trimmed).
    // A full piece's grouped wo_a (prompt/woa_piece.zig) as one launch of MLX's fused NAX GEMM body
    // (gate_gemm_nt.metal's statements at transpose_a false, transpose_b true, M, N and K aligned to the tile):
    // part p's grouped heads x_p [G, RS, K] by group g's weight w [G, N, K], stored at y [P RS, G N], row p RS + r,
    // columns g N + j: the rows regroupRows joins from the per-span matmuls. The group is
    // the slow part of threadgroup y, so a group's tiles run together. P (meta[0]) of the eight inputs are read; the launch binds the rest to the last
    // part.
    const device T* parts[8] = {x0, x1, x2, x3, x4, x5, x6, x7};
    const int P = int(meta[0]);
    const int G_ = int(w_shape[0]);
    const int N = int(w_shape[1]);
    const int K = int(w_shape[2]);
    const int RS = int(x0_shape[1]);
    const int lda = K;
    const int ldb = K;
    const int ldd = G_ * N;
    const int tiles_n = N / BN;
    const int tiles_m = P * RS / BM;
    const int swizzle_log = SWZ;
    const int gemm_k_iterations_aligned = K / BK;
    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_group_id = simdgroup_index_in_threadgroup;
    // Find block
    const int rows_y = (tiles_m + (1 << swizzle_log) - 1) >> swizzle_log;
    const int tid_y = ((int(tid.y) % rows_y) << swizzle_log) +
        ((tid.x) & ((1 << swizzle_log) - 1));
    const int tid_x = (tid.x) >> swizzle_log;
    // Exit early if out of bounds
    if (tiles_n <= tid_x || tiles_m <= tid_y) {
      return;
    }
    const int g = int(tid.y) / rows_y;
    // Prepare threadgroup memory
    threadgroup_barrier(mem_flags::mem_none);
    // Find block in A, B, D: the part holding the tile's rows (BM divides RS), the group's weight rows.
    const int c_row = tid_y * BM;
    const int c_col = tid_x * BN;
    const int part = c_row / RS;
    const device T* A = parts[part] + (size_t(g) * size_t(RS) + size_t(c_row - part * RS)) * size_t(lda);
    const device T* B = w + (size_t(g) * size_t(N) + size_t(c_col)) * size_t(ldb);
    device T* D = y + size_t(c_row) * size_t(ldd) + size_t(g) * size_t(N) + size_t(c_col);
    constexpr short SM = BM / WM;
    constexpr short SN = BN / WN;
    constexpr short SK = 32;
    constexpr short TM = SM / 16;
    constexpr short TN = SN / 16;
    const short tm = SM * (simd_group_id / WN);
    const short tn = SN * (simd_group_id % WN);
    A += tm * lda;
    B += tn * ldb;
    D += tm * ldd + tn;
    NAXTile<float, TM, TN> Dtile = f3_gemm_loop<
        T,
        T,
        T,
        SM,
        SN,
        SK,
        BK,
        false,
        true,
        true,
        true,
        true,
        float>(
        A,
        B,
        lda,
        ldb,
        K,
        gemm_k_iterations_aligned,
        SM,
        SN);
    Dtile.store(D, int(ldd));

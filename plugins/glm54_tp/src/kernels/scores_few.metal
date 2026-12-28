    // The scores of a few rows over every token: `scores.metal` with the 32 heads of one row, not 32 rows of one head, in
    // the matrix units' tile. The rows take turns in a simdgroup, so a tile's keys come from memory once.
    constexpr int D = 128;
    const int S = params[0];
    const int P = params[1];
    const int before = params[2];
    const uint lane = thread_index_in_simdgroup;
    const int sn = (int(threadgroup_position_in_grid.x) * int(simdgroups_per_threadgroup) + int(simdgroup_index_in_threadgroup)) * 32;
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    if (sn >= P) return;

    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    const device T* kr[2][2];
    for (short tn = 0; tn < 2; ++tn) {
        for (short i = 0; i < 2; ++i) kr[tn][i] = k + ulong(min(sn + tn * 16 + fm + i * 8, P - 1)) * D + fn;
    }
    for (int s = 0; s < S; ++s) {
        auto a0 = op.template get_left_input_cooperative_tensor<T, T, float>();
        auto a1 = op.template get_left_input_cooperative_tensor<T, T, float>();
        auto b = op.template get_right_input_cooperative_tensor<T, T, float>();
        auto c0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b)>, float>();
        auto c1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b)>, float>();
        for (short e = 0; e < 16; ++e) {
            c0[e] = 0.0f;
            c1[e] = 0.0f;
        }
        const device T* qs = q + ulong(s) * 32 * D + fn;
        for (short kk = 0; kk < D; kk += 16) {
            for (short i = 0; i < 2; ++i) {
                for (short j = 0; j < 4; ++j) {
                    a0[i * 4 + j] = qs[(fm + i * 8) * D + kk + j];
                    a1[i * 4 + j] = qs[(16 + fm + i * 8) * D + kk + j];
                }
            }
            for (short tn = 0; tn < 2; ++tn) {
                for (short i = 0; i < 2; ++i) {
                    for (short j = 0; j < 4; ++j) b[tn * 8 + i * 4 + j] = kr[tn][i][kk + j];
                }
            }
            op.run(a0, b, c0);
            op.run(a1, b, c1);
        }
        float sum[2][4];
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                // Heads fm, fm + 8, fm + 16, fm + 24, as `scores.metal` adds them: equal scores choose equal tokens.
                float x = 0.0f;
                for (short i = 0; i < 2; ++i) x += max(float(c0[tn * 8 + i * 4 + j]), 0.0f) * w[s * 32 + fm + i * 8];
                for (short i = 0; i < 2; ++i) x += max(float(c1[tn * 8 + i * 4 + j]), 0.0f) * w[s * 32 + 16 + fm + i * 8];
                // The lanes that hold the other heads of these tokens.
                x += simd_shuffle_xor(x, ushort(2));
                x += simd_shuffle_xor(x, ushort(4));
                x += simd_shuffle_xor(x, ushort(16));
                sum[tn][j] = x;
            }
        }
        if (fm == 0) {
            for (short tn = 0; tn < 2; ++tn) {
                for (short j = 0; j < 4; ++j) {
                    const int p = sn + tn * 16 + fn + j;
                    if (p < P) y[ulong(s) * P + p] = p <= before + s ? sum[tn][j] : -1e30f;
                }
            }
        }
    }

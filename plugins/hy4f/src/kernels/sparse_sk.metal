// copied_from: CommunityServe/plugins
// plugins/glm53f/src/kernels/dsa_sparse_nax.metal (itself mlx-serve src/plugins/glm5_next/kernels/dsa_sparse_nax.metal,
// from oMLX patches/glm_moe_dsa/sparse_mla_nax.py, Apache-2.0, see NOTICE): the index-row reads, the online exp2 softmax
// that starts at the head's sink, the 16-head x 32-key NAX tiles and the dim-quarter PV.
// Edits (the composed f32 route's precision; Hy4's shapes):
// - q, widened keys and P stay f32 and enter matmul2d as float with relaxed precision on: exactly MLX's f32 GEMM on the tensor
//   units under its TF32 default (mlx steel/gemm/nax.h BaseNAXFrag::mma, matmul2d_descriptor(16, 32, 16, ta, tb, true)
//   on float operands). One P piece in f32 (no fp16 hi/lo split); f32 output.
// - q and keys are 576-wide rows (the latent's 512, then the roped 64), as the absorbed query and the cache hold them:
//   one 36-step k-loop per score tile.
// - MODE (template): 0 the index rows `idx` [L, W]; 1 the sliding window (slot j of the query at view row r reads row
//   r - (W - 1) + j); 2 the causal prefix (slot j reads row j; tiles past the query's own row are not visited).
//   W (template) is the slot count. Rows before 0, past the view or past the query read nothing.
// - 128-bit query loads, four cache elements widened to float4 on load, 128-bit P staging (conflict-free: lane-contiguous float4s), float4 stores.
// - UNROLL, OFF32 (templates; the layouts, sparse_sk.zig `Occ`; 4 and 0 are the base kernel, 2 and 1 the served
//   layout): the QK k-loop unrolled UNROLL deep, and with OFF32 1 the q, key and value rows addressed as 32-bit
//   element offsets from q and kv in place of 64-bit pointers. The same loads into the same fragment slots, the same
//   matmul2d calls on the same accumulators in the same order: the base kernel's words.
//   FAULT (template, the layouts' red checks only): 1 the QK's last k step left out, 2 (OFF32 1) the values read 4
//   columns over.
    using KV4 = metal::vec<KV_T, 4>;
    constexpr int D = 512;
    constexpr int RS = 576;   // a q / key row: latent 512, roped 64
    constexpr int BK = 128;
    constexpr int NT = (W + BK - 1) / BK;
    const int L = params[0];
    const int Kn = params[1];
    const int q_off = params[2];
    const float scale_log2 = scale[0] * 1.44269504088896341f;
    const int qi = int(threadgroup_position_in_grid.x);
    const int hh = int(threadgroup_position_in_grid.y);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = sg * 32 + lane;
    const int hg = int(sg) / 4;
    const int j4 = int(sg) % 4;   // QK + softmax: key quarter; PV: dim quarter
    const int q_abs = q_off + qi;
    const int head0 = hh * 32 + hg * 16;

    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    // Lanes with fn == 0: one per row (fm) of a fragment after the
    // xor-1 / xor-8 row reductions.
    const bool row_writer = (lane & 9u) == 0u;

    threadgroup int sel[2][BK];
    threadgroup int live[2][BK / 32];
    threadgroup float red_max[2][4][16];
    threadgroup float red_sum[2][4][16];
    // P per (head group, 16-key step, half, lane): the lane's 8 fragment slots
    // (rows fm, fm + 8 x keys fn .. fn + 3) as two float4s, lane-contiguous.
    threadgroup float4 p_s[2][BK / 16][2][32];

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto pa = pv_op.template get_left_input_cooperative_tensor<float, float, float>();
    auto pb = pv_op.template get_right_input_cooperative_tensor<float, float, float>();
    auto o0 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    for (short e = 0; e < 16; ++e) {
        o0[e] = 0.0f;
        o1[e] = 0.0f;
        o2[e] = 0.0f;
        o3[e] = 0.0f;
    }
    // The head's learned sink: one more logit in the softmax's denominator, no value (m starts at it, l at exp(0)).
    float m_run[2] = {sinks[head0 + fm] * 1.44269504088896341f, sinks[head0 + fm + 8] * 1.44269504088896341f};
    float l_run[2] = {1.0f, 1.0f};

    const device float* qr0 = q + (ulong(head0 + fm) * L + qi) * RS + fn;
    const device float* qr1 = q + (ulong(head0 + fm + 8) * L + qi) * RS + fn;

    auto stage = [&](int t, int b) {
        if (tid < uint(BK)) {
            const int slot = t * BK + int(tid);
            int kp = -1;
            if (slot < W) {
                if constexpr (MODE == 0) {
                    kp = int(idx[ulong(qi) * W + slot]);
                } else if constexpr (MODE == 1) {
                    kp = q_abs - (W - 1) + slot;
                } else {
                    kp = slot;
                }
            }
            if (kp < 0 || kp >= Kn || kp > q_abs) {
                kp = -1;
            }
            sel[b][tid] = kp;
            const bool any_live = simd_any(kp >= 0);
            if (lane == 0) {
                live[b][sg] = any_live ? 1 : 0;
            }
        }
    };

    // The causal prefix visits only the tiles up to the query's own row.
    const int n_tiles = MODE == 2 ? min(NT, q_abs / BK + 1) : NT;
    stage(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int t = 0; t < n_tiles; ++t) {
        const int buf = t & 1;
        const int tile_keys = min(BK, W - t * BK);
        // A tile with no live key (uniform across the threadgroup) reads nothing.
        if ((live[buf][0] | live[buf][1] | live[buf][2] | live[buf][3]) == 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t + 1 < n_tiles) {
                stage(t + 1, buf ^ 1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        // ---- S = Q K^T for key quarter j4 (16 heads x 32 keys), over the 576-wide row.
        auto qa = qk_op.template get_left_input_cooperative_tensor<float, float, float>();
        auto kb = qk_op.template get_right_input_cooperative_tensor<float, float, float>();
        auto sc = qk_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
        for (short e = 0; e < 16; ++e) {
            sc[e] = 0.0f;
        }
        if (j4 * 32 < tile_keys) {
          if constexpr (UNROLL == 4 && OFF32 == 0 && FAULT == 0) {
            const device KV_T* kr[2][2];
            for (short tn = 0; tn < 2; ++tn) {
                for (short i = 0; i < 2; ++i) {
                    const int kp = sel[buf][j4 * 32 + tn * 16 + fm + i * 8];
                    kr[tn][i] = kv + ulong(max(kp, 0)) * RS + fn;
                }
            }
            _Pragma("clang loop unroll_count(4)")
            for (short kk = 0; kk < RS; kk += 16) {
                const float4 a0 = *(const device float4*)(qr0 + kk);
                const float4 a1 = *(const device float4*)(qr1 + kk);
                for (short j = 0; j < 4; ++j) {
                    qa[j] = a0[j];
                    qa[4 + j] = a1[j];
                }
                for (short tn = 0; tn < 2; ++tn) {
                    for (short i = 0; i < 2; ++i) {
                        const float4 b = float4(*(const device KV4*)(kr[tn][i] + kk));
                        for (short j = 0; j < 4; ++j) {
                            kb[tn * 8 + i * 4 + j] = b[j];
                        }
                    }
                }
                qk_op.run(qa, kb, sc);
            }
          } else {
            // the variants: the served loop's loads, fragment slots and qk_op.run calls in its k order
            const device KV_T* kr[2][2];
            uint ko[2][2];
            for (short tn = 0; tn < 2; ++tn) {
                for (short i = 0; i < 2; ++i) {
                    const int kp = sel[buf][j4 * 32 + tn * 16 + fm + i * 8];
                    if constexpr (OFF32 != 0) {
                        ko[tn][i] = uint(max(kp, 0)) * uint(RS) + uint(fn);
                    } else {
                        kr[tn][i] = kv + ulong(max(kp, 0)) * RS + fn;
                    }
                }
            }
            const uint qo0 = (uint(head0 + fm) * uint(L) + uint(qi)) * uint(RS) + uint(fn);
            const uint qo1 = (uint(head0 + fm + 8) * uint(L) + uint(qi)) * uint(RS) + uint(fn);
            auto qk_step = [&](short kk) {
                float4 a0;
                float4 a1;
                if constexpr (OFF32 != 0) {
                    a0 = *(const device float4*)(q + (qo0 + uint(kk)));
                    a1 = *(const device float4*)(q + (qo1 + uint(kk)));
                } else {
                    a0 = *(const device float4*)(qr0 + kk);
                    a1 = *(const device float4*)(qr1 + kk);
                }
                for (short j = 0; j < 4; ++j) {
                    qa[j] = a0[j];
                    qa[4 + j] = a1[j];
                }
                for (short tn = 0; tn < 2; ++tn) {
                    for (short i = 0; i < 2; ++i) {
                        float4 b;
                        if constexpr (OFF32 != 0) {
                            b = float4(*(const device KV4*)(kv + (ko[tn][i] + uint(kk))));
                        } else {
                            b = float4(*(const device KV4*)(kr[tn][i] + kk));
                        }
                        for (short j = 0; j < 4; ++j) {
                            kb[tn * 8 + i * 4 + j] = b[j];
                        }
                    }
                }
                if (FAULT != 1 || kk != RS - 16) {
                    qk_op.run(qa, kb, sc);
                }
            };
            if constexpr (UNROLL == 2) {
                _Pragma("clang loop unroll_count(2)")
                for (short kk = 0; kk < RS; kk += 16) {
                    qk_step(kk);
                }
            } else {
                _Pragma("clang loop unroll_count(4)")
                for (short kk = 0; kk < RS; kk += 16) {
                    qk_step(kk);
                }
            }
          }
        }
        bool ok[2][4];
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                ok[tn][j] = sel[buf][j4 * 32 + tn * 16 + fn + j] >= 0;
            }
        }
        // Partial row max of the raw scores over the quarter (scale > 0 and
        // rounding is monotonic: max(s) * c == max(s * c) bitwise).
        float pmx[2];
        for (short i = 0; i < 2; ++i) {
            float m = -FLT_MAX;
            for (short tn = 0; tn < 2; ++tn) {
                for (short j = 0; j < 4; ++j) {
                    m = ok[tn][j] ? max(m, float(sc[tn * 8 + i * 4 + j])) : m;
                }
            }
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            pmx[i] = m;
        }
        if (row_writer) {
            red_max[hg][j4][fm] = pmx[0];
            red_max[hg][j4][fm + 8] = pmx[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < n_tiles) {
            stage(t + 1, buf ^ 1);
        }

        // ---- Tile row max (the same value in the 4 simdgroups of the group).
        float factor[2];
        float mnew[2];
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float m = max(max(red_max[hg][0][r], red_max[hg][1][r]),
                                max(red_max[hg][2][r], red_max[hg][3][r]));
            // no usable key in the tile: keep the running max
            const float cand = m == -FLT_MAX ? -FLT_MAX : m * scale_log2;
            mnew[i] = max(m_run[i], cand);
            factor[i] = fast::exp2(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }
        // ---- P of this quarter, once: exp2 in f32, row sums.
        float rs[2] = {0.0f, 0.0f};
        for (short tn = 0; tn < 2; ++tn) {
            float pv[8];
            for (short i = 0; i < 2; ++i) {
                for (short j = 0; j < 4; ++j) {
                    const float e = ok[tn][j]
                        ? fast::exp2(float(sc[tn * 8 + i * 4 + j]) * scale_log2 - mnew[i])
                        : 0.0f;
                    pv[i * 4 + j] = e;
                    rs[i] += e;
                }
            }
            const int ks = j4 * 2 + tn;
            p_s[hg][ks][0][lane] = float4(pv[0], pv[1], pv[2], pv[3]);
            p_s[hg][ks][1][lane] = float4(pv[4], pv[5], pv[6], pv[7]);
        }
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if (row_writer) {
            red_sum[hg][j4][fm] = rs[0];
            red_sum[hg][j4][fm + 8] = rs[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- O = O * factor + P V for dim quarter j4 over the whole tile.
        // (factor == 1 exactly for every row of the simdgroup: O * 1 == O.)
        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            for (short e = 0; e < 16; ++e) {
                const float f = factor[(e >> 2) & 1];
                o0[e] *= f;
                o1[e] *= f;
                o2[e] *= f;
                o3[e] *= f;
            }
        }
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float tsum = ((red_sum[hg][0][r] + red_sum[hg][1][r]) + red_sum[hg][2][r]) + red_sum[hg][3][r];
            l_run[i] = l_run[i] * factor[i] + tsum;
        }
        const int n_ks = (tile_keys + 15) / 16;
        for (short ks = 0; ks < n_ks; ++ks) {
            const float4 h0 = p_s[hg][ks][0][lane];
            const float4 h1 = p_s[hg][ks][1][lane];
            for (short j = 0; j < 4; ++j) {
                pa[j] = h0[j];
                pa[4 + j] = h1[j];
            }
            const int kp0 = sel[buf][ks * 16 + fm];
            const int kp1 = sel[buf][ks * 16 + fm + 8];
          if constexpr (OFF32 == 0) {
            const device KV_T* v0 = kv + ulong(max(kp0, 0)) * RS + j4 * 128 + fn;
            const device KV_T* v1 = kv + ulong(max(kp1, 0)) * RS + j4 * 128 + fn;
            for (short np = 0; np < 4; ++np) {
                for (short tn = 0; tn < 2; ++tn) {
                    const float4 b0 = float4(*(const device KV4*)(v0 + np * 32 + tn * 16));
                    const float4 b1 = float4(*(const device KV4*)(v1 + np * 32 + tn * 16));
                    for (short j = 0; j < 4; ++j) {
                        pb[tn * 8 + j] = b0[j];
                        pb[tn * 8 + 4 + j] = b1[j];
                    }
                }
                if (np == 0) {
                    pv_op.run(pa, pb, o0);
                } else if (np == 1) {
                    pv_op.run(pa, pb, o1);
                } else if (np == 2) {
                    pv_op.run(pa, pb, o2);
                } else {
                    pv_op.run(pa, pb, o3);
                }
            }
          } else {
            // OFF32: the same value fragments through 32-bit element offsets from kv
            const uint vo0 = uint(max(kp0, 0)) * uint(RS) + uint(j4 * 128 + fn);
            const uint vo1 = uint(max(kp1, 0)) * uint(RS) + uint(j4 * 128 + fn);
            for (short np = 0; np < 4; ++np) {
                for (short tn = 0; tn < 2; ++tn) {
                    const uint e = uint(np * 32 + tn * 16) + (FAULT == 2 ? 4u : 0u);
                    const float4 b0 = float4(*(const device KV4*)(kv + (vo0 + e)));
                    const float4 b1 = float4(*(const device KV4*)(kv + (vo1 + e)));
                    for (short j = 0; j < 4; ++j) {
                        pb[tn * 8 + j] = b0[j];
                        pb[tn * 8 + 4 + j] = b1[j];
                    }
                }
                if (np == 0) {
                    pv_op.run(pa, pb, o0);
                } else if (np == 1) {
                    pv_op.run(pa, pb, o1);
                } else if (np == 2) {
                    pv_op.run(pa, pb, o2);
                } else {
                    pv_op.run(pa, pb, o3);
                }
            }
          }
        }
    }

    for (short i = 0; i < 2; ++i) {
        device float* orow = out + (ulong(head0 + fm + i * 8) * L + qi) * D + j4 * 128 + fn;
        const float denom = l_run[i] > 0.0f ? l_run[i] : 1.0f;
        for (short tn = 0; tn < 2; ++tn) {
            const short e = tn * 8 + i * 4;
            *(device float4*)(orow + tn * 16) = float4(o0[e], o0[e + 1], o0[e + 2], o0[e + 3]) / denom;
            *(device float4*)(orow + 32 + tn * 16) = float4(o1[e], o1[e + 1], o1[e + 2], o1[e + 3]) / denom;
            *(device float4*)(orow + 64 + tn * 16) = float4(o2[e], o2[e + 1], o2[e + 2], o2[e + 3]) / denom;
            *(device float4*)(orow + 96 + tn * 16) = float4(o3[e], o3[e + 1], o3[e + 2], o3[e + 3]) / denom;
        }
    }

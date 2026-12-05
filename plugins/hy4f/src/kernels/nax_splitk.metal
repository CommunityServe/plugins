// `Options.router_nax`'s form at 2 ..= 6 rows with TF32 on: an fp16 weight `B` [K, N] (the MoE router as the load keeps it,
// [hidden, E]) times the f32 rows `A` [M, K], f32 out, on the tensor units: the product MLX's split-K NAX GEMM computes
// for `x @ w` on the f32 copy of w (mlx/backend/metal/matmul.cpp `steel_gemm_splitk_axpby_nax`, the kernel MLX runs for
// the router's shape), then its partitions' sum. After MLX's steel NAX headers (kit `lane_qmm.prefillHeader`) and
// kvb_nax.metal (`kvb_gemm_loop`, `kvb_load_a_safe`).
// copied_from: mlx-serve lib/mlx-src/mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_splitk_nax.h@c69303b0
// `gemm_splitk_nax` and steel/gemm/kernels/steel_gemm_splitk.h@c69303b0 `gemm_splitk_accum` (MLX, MIT), the
// non-transposed form (`nn`) with the output f32. Edits:
// - B read as fp16 into the same f32 tiles (each element widened, exactly: the tiles MLX loads from its f32 copy, so
//   every tile matmul is MLX's, in MLX's K order, partition by partition);
// - the shapes (M, K, N), MLX's tiles, swizzle and partition size template constants; the grid 3-D (x the swizzled
//   column tiles, y the swizzled row tiles, z the partition) where MLX's is 1-D partition-major (the launch order, not
//   the values);
// - a threadgroup whose rows are 8 or fewer (decode and verify rows) and whose N is whole tiles takes `kvb_lean_loop`:
//   MLX's `gemm_loop` with the next PF steps' A and B fragments loaded into registers ahead of their tile matmul (no
//   threadgroup barrier, no volatile), each step's tiles the values MLX's step loads, the same tile matmuls in the
//   same order; other threadgroups run MLX's loop (`kvb_gemm_loop`);
// - the planted faults (tests only): FAULT 1 the partition boundary one 32-wide K step late; 2 each partition's first
//   32-wide K step skipped; 3 the lean loop's B tile used one step late; 4 the partitions summed last to first.

// One prefetched step of the lean loop: the thread's A fragment row (its first row; the second is past 8 rows) and its
// B fragments' rows, fp16 as stored.
template <short TK, short TN>
struct KvbLeanSlot {
  float4 a[TK];
  half4 b[TK][TN][2];
};

// The step at K offset `k` into `s`: the elements `NAXTile::load_safe` (A, rows past `sgp_sm` zero) and
// `NAXTile::load` (B) give this thread at that step.
template <short TK, short TN>
METAL_FUNC void kvb_lean_fetch(thread KvbLeanSlot<TK, TN>& s, const device float* Ar, const device half* Bp, const int k, const int ldb, const bool arow) {
  STEEL_PRAGMA_UNROLL
  for (short kk = 0; kk < TK; kk++) {
    if (arow) {
      const device float* a = Ar + k + kk * 16;
      s.a[kk] = float4(a[0], a[1], a[2], a[3]);
    } else {
      s.a[kk] = float4(0.0f);
    }
    STEEL_PRAGMA_UNROLL
    for (short nn = 0; nn < TN; nn++) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 2; i++) {
        s.b[kk][nn][i] = *(const device half4*)(Bp + size_t(k + kk * 16 + i * 8) * size_t(ldb) + nn * 16);
      }
    }
  }
}

// The step's tiles from `s`: A's other fragments and rows zero (load_safe's zeros), B widened to f32.
template <short TM, short TK, short TN>
METAL_FUNC void kvb_lean_tiles(thread NAXTile<float, TM, TK>& At, thread NAXTile<float, TK, TN>& Bt, const thread KvbLeanSlot<TK, TN>& s) {
  At.clear();
  STEEL_PRAGMA_UNROLL
  for (short kk = 0; kk < TK; kk++) {
    thread auto& fa = At.frag_at(0, kk);
    fa[0] = s.a[kk].x;
    fa[1] = s.a[kk].y;
    fa[2] = s.a[kk].z;
    fa[3] = s.a[kk].w;
    STEEL_PRAGMA_UNROLL
    for (short nn = 0; nn < TN; nn++) {
      thread auto& fb = Bt.frag_at(kk, nn);
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 2; i++) {
        const half4 h = s.b[kk][nn][i];
        fb[i * 4 + 0] = float(h.x);
        fb[i * 4 + 1] = float(h.y);
        fb[i * 4 + 2] = float(h.z);
        fb[i * 4 + 3] = float(h.w);
      }
    }
  }
}

// MLX's `gemm_loop` (non-transposed A and B, B fp16 widened) for a simdgroup whose rows `sgp_sm` are 8 or fewer and
// whose columns are whole (`sgp_sn` = SN): the K steps of 32 in order, each step's A and B tiles loaded PF steps
// ahead. A K that is no whole number of BK ends in MLX's guarded remainder loop, as MLX's.
template <short SM, short SN, short SK, short BK, bool kAlignedK, int PF, int FAULT>
METAL_FUNC NAXTile<float, SM / 16, SN / 16> kvb_lean_loop(
    const device float* A,
    const device half* B,
    const int lda,
    const int ldb,
    const int K,
    const int gemm_k_iterations_aligned,
    const short sgp_sm,
    const short sgp_sn) {
  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;

  NAXTile<float, TM, TN> Dtile;
  Dtile.clear();
  if (sgp_sm <= 0 || sgp_sn <= 0) {
    return Dtile;
  }

  const short2 sc = BaseNAXFrag::get_coord();
  const bool arow = sc.y < sgp_sm;
  const device float* Ar = A + int(sc.y) * lda + sc.x;
  const device half* Bp = B + size_t(sc.y) * size_t(ldb) + sc.x;
  const int steps = gemm_k_iterations_aligned * (BK / SK);

  KvbLeanSlot<TK, TN> ring[PF];
  const_for_loop<0, PF, 1>([&](auto p) {
    if (p.value < steps) {
      kvb_lean_fetch(ring[p.value], Ar, Bp, p.value * SK, ldb, arow);
    }
  });
  NAXTile<float, TK, TN> Bprev;
  Bprev.clear();

  STEEL_PRAGMA_NO_UNROLL
  for (int s0 = 0; s0 < steps; s0 += PF) {
    const_for_loop<0, PF, 1>([&](auto p) {
      const int s = s0 + p.value;
      if (s < steps) {
        NAXTile<float, TM, TK> Atile;
        NAXTile<float, TK, TN> Btile;
        kvb_lean_tiles(Atile, Btile, ring[p.value]);
        if (s + PF < steps) {
          kvb_lean_fetch(ring[p.value], Ar, Bp, (s + PF) * SK, ldb, arow);
        }
        if (FAULT == 3) {
          NAXTile<float, TK, TN> cur;
          cur = Btile;
          if (s > 0) {
            Btile = Bprev;
          }
          Bprev = cur;
        }
        tile_matmad_nax(Dtile, Atile, metal::bool_constant<false>{}, Btile, metal::bool_constant<false>{});
      }
    });
  }

  if constexpr (!kAlignedK) {
    simdgroup_barrier(mem_flags::mem_none);
    const short rem_bk = K - gemm_k_iterations_aligned * BK;
    const device float* Ak = A + gemm_k_iterations_aligned * BK;
    const device half* Bk = B + size_t(gemm_k_iterations_aligned) * BK * size_t(ldb);

    STEEL_PRAGMA_NO_UNROLL
    for (int kk1 = 0; kk1 < rem_bk; kk1 += SK) {
      NAXTile<float, TM, TK> Atile;
      NAXTile<float, TK, TN> Btile;
      const short psk = max(0, rem_bk - kk1);
      kvb_load_a_safe(Atile, Ak + kk1, lda, 1, short2(psk, sgp_sm));
      Btile.load_safe(Bk + size_t(kk1) * size_t(ldb), ldb, short2(sgp_sn, psk));
      tile_matmad_nax(Dtile, Atile, metal::bool_constant<false>{}, Btile, metal::bool_constant<false>{});
    }
  }

  return Dtile;
}

// One partition's [M, N] product (`tid.z` the partition) into C [NP, M, N], NP = ceil(K / KP): MLX's
// `gemm_splitk_nax` (module comment). PF = 0: MLX's loop for every threadgroup.
template <int M, int K, int N, int BM, int BN, int BK, int WM, int WN, int SW, int KP, int PF, int FAULT>
METAL_FUNC void kvb_nax_splitk(const device float* A, const device half* B, device float* C, uint simd_group_id, uint3 tid) {
  constexpr bool align_M = (M % BM) == 0;
  constexpr bool align_N = (N % BN) == 0;
  constexpr int tiles_n = (N + BN - 1) / BN;
  constexpr int tiles_m = (M + BM - 1) / BM;
  constexpr int NP = (K + KP - 1) / KP;
  constexpr bool lean_ok = PF > 0 && align_N && (N % 4) == 0;

  // Apply X-Y swizzle
  const int tid_y = (int(tid.y) << SW) + (int(tid.x) & ((1 << SW) - 1));
  const int tid_x = int(tid.x) >> SW;

  // Exit early
  if (tiles_n <= tid_x || tiles_m <= tid_y) {
    return;
  }

  // Calculate partition bounds
  const int part = int(tid.z);
  const int c_row = tid_y * BM;
  const int c_col = tid_x * BN;
  const int k_start = FAULT == 1 ? min(K, KP * part + (part > 0 ? 32 : 0)) : KP * part;
  const int k_end = FAULT == 1 ? (part + 1 < NP ? min(K, KP * (part + 1) + 32) : K) : min(k_start + KP, K);
  const int k_first = FAULT == 2 ? min(k_end, k_start + 32) : k_start;

  A += size_t(k_first) + size_t(c_row) * K;
  B += size_t(c_col) + size_t(k_first) * N;
  C += size_t(M) * N * part + size_t(c_row) * N + c_col;

  // NAX tile configuration
  constexpr short SM = BM / WM;
  constexpr short SN = BN / WN;
  constexpr short SK = 32;

  // Calculate simdgroup offsets and alignment
  const short tm = SM * (simd_group_id / WN);
  const short tn = SN * (simd_group_id % WN);

  const int sgp_sm_int = align_M ? int(SM) : min(int(SM), M - (c_row + tm));
  const short sgp_sm = short(sgp_sm_int);
  const bool is_unaligned_sm = align_M ? false : (sgp_sm != SM);

  const int sgp_sn_int = align_N ? int(SN) : min(int(SN), N - (c_col + tn));
  const short sgp_sn = short(sgp_sn_int);
  const bool is_unaligned_sn = align_N ? false : (sgp_sn != SN);

  A += tm * K;
  B += tn;
  C += tm * N + tn;

  NAXTile<float, SM / 16, SN / 16> Dtile;

  // gemm_loop through the partition, its K alignment checked at runtime (partition-specific)
  const int partition_k_size = max(0, k_end - k_first);
  const int partition_k_iters = partition_k_size / BK;
  const bool partition_k_aligned = (partition_k_size % BK) == 0;

  // Store result
  auto store = [&]() {
    dispatch_bool(align_M || !is_unaligned_sm, [&](auto kAlignedM) {
      dispatch_bool(align_N || !is_unaligned_sn, [&](auto kAlignedN) {
        if constexpr (kAlignedM && kAlignedN) {
          Dtile.store(C, int(N));
        } else {
          Dtile.store_safe(C, int(N), short2(sgp_sn, sgp_sm));
        }
      });
    });
  };

  // the lean loop: a threadgroup-uniform choice (it has no threadgroup barrier)
  if constexpr (lean_ok) {
    if ((M - c_row) <= 8) {
      dispatch_bool(partition_k_aligned, [&](auto kAlignedK) {
        Dtile = kvb_lean_loop<SM, SN, SK, BK, kAlignedK.value, PF, FAULT>(
            A, B, K, N, partition_k_size, partition_k_iters, sgp_sm, sgp_sn);
      });
      store();
      return;
    }
  }

  dispatch_bool(partition_k_aligned, [&](auto kAlignedK) {
    dispatch_bool(align_M || !is_unaligned_sm, [&](auto kAlignedM) {
      dispatch_bool(align_N || !is_unaligned_sn, [&](auto kAlignedN) {
        Dtile = kvb_gemm_loop<SM, SN, SK, BK, kAlignedM.value, kAlignedN.value, kAlignedK.value, 0>(
            A, B, K, 1, N, partition_k_size, partition_k_iters, sgp_sm, sgp_sn);
      });
    });
  });
  store();
}

// The partitions' sum `D` [M, N] of `C` [NP, M, N], one thread an output (grid N x M): MLX's `gemm_splitk_accum`,
// from 0 in partition order (FAULT 4: last to first).
template <int M, int N, int NP, int FAULT>
METAL_FUNC void kvb_splitk_accum(const device float* C, device float* D, uint3 gid) {
  if (int(gid.x) >= N || int(gid.y) >= M) {
    return;
  }
  const size_t at = size_t(gid.x) + size_t(gid.y) * size_t(N);
  constexpr size_t stride = size_t(M) * size_t(N);
  float out = 0;
  if (FAULT == 4) {
    for (int i = NP - 1; i >= 0; i--) {
      out += C[at + size_t(i) * stride];
    }
  } else {
    size_t offset = 0;
    for (int i = 0; i < NP; i++) {
      out += C[at + offset];
      offset += stride;
    }
  }
  D[at] = out;
}

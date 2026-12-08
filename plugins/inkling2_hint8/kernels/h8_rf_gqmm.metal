// Spill-free cooperative Row-Scaled Hadamard INT8 (`I8-H256-RF` / `I8-H64-RF`) grouped GEMM (`64x128` and `128x128`).
// Inputs:
//   - gate_up (`MAP=1, RF_EPI_SWIGLU=1`): XQ [rows, K] i8, XS [rows] f32, W [E, N, K] i8, WS [E, N] f32.
//     Outputs YQ [pairs, N/2] i8 and YS [pairs, N/128] f32 (`I8-H64-B64F`).
//   - down (`MAP=0, RF_EPI_SWIGLU=0`): XQ [pairs, K] i8 and XS [pairs] f32 (`I8-H64-RF`, the gate_up output after
//     `moe_b64_to_rf*.metal`), W [E, N, K] i8, WS [E, N] f32: one exact int32 sum over K, scaled by XS and WS in the
//     epilogue -> Y [pairs, 1, N] T.
// Template args: K, N, BM (16|32|64|128; 16 and 32 a concurrent step's), BN (128|256), MAP (0|1), NSG (4|8|16), SWZ (0 = no swizzle, >=1 = N-strip width); plus dtype T when RF_EPI_SWIGLU == 0.

#ifndef RF_EPI_SWIGLU
#define RF_EPI_SWIGLU 0
#endif

#define H8G_SIGN_OF(k_val, sgn_out) \
  do { \
    ulong _gz = ulong(k_val) + 0x9E3779B97F4A7C15ul; \
    _gz = (_gz ^ (_gz >> 30)) * 0xBF58476D1CE4E5B9ul; \
    _gz = (_gz ^ (_gz >> 27)) * 0x94D049BB133111EBul; \
    _gz = _gz ^ (_gz >> 31); \
    (sgn_out) = (_gz & 1ul) == 0ul ? 1.0f : -1.0f; \
  } while (0)

using namespace mpp::tensor_ops;
constexpr int NT = 32 * NSG, OTP = BN + 4;
// The epilogue stages ER rows a pass (all of a 16-row tile); 16- and 32-row tiles read A in 128-wide K steps like 64.
constexpr int AK = ((BM == 16 || BM == 32 || BM == 64) && (NSG == 8 || NSG == 4)) ? 128 : 64;
constexpr int ER = (BM < 32) ? BM : ((BN == 256) ? 16 : 32);
static_assert(BM == 16 || BM == 32 || BM == 64 || BM == 128, "BM must be 16, 32, 64 or 128");
static_assert(BN == 128 || BN == 256, "BN must be 128 or 256");
static_assert(NSG == 4 || NSG == 8 || NSG == 16, "NSG must be 4, 8, or 16");
static_assert(NT % (BN / 16) == 0, "NT alignment");
static_assert(N % BN == 0 && K % 64 == 0, "invalid N or K alignment");
static_assert(MAP == 0 || K % AK == 0, "MAP=1 requires K % AK == 0");

#if RF_EPI_SWIGLU == 0
constexpr bool DN_PACK_T = (sizeof(T) == 2 && ((BN == 128 && (BM == 16 || BM == 32 || BM == 64 || BM == 128)) || (BN == 256 && BM == 64)));
constexpr int ER_DN = DN_PACK_T ? ((BM <= ER) ? BM : (BM < ER * 2 ? BM : ER * 2)) : (BM < ER ? BM : ER);
constexpr int OTP_DN = DN_PACK_T ? (BN + 8) : OTP;
constexpr int C_OT_DN = DN_PACK_T ? (ER_DN * OTP_DN * int(sizeof(T))) : (ER * OTP * 4);
#else
constexpr int C_OT_DN = 0;
#endif
#if RF_EPI_SWIGLU != 0
constexpr bool GU_PACK_BF = BN >= 128;
constexpr int ER_GU = GU_PACK_BF ? ((BM <= ER) ? BM : (BM < ER * 2 ? BM : ER * 2)) : (BM < ER ? BM : ER);
constexpr int STR_GU = GU_PACK_BF ? (BN + 8) : (BN + 2);
constexpr int C_OT_GU = GU_PACK_BF ? (ER_GU * STR_GU * int(sizeof(bfloat))) : (ER * OTP * 4);
#else
constexpr int C_OT_GU = 0;
#endif
constexpr int C_A = (MAP != 0) ? (2 * BM * AK) : 0;
constexpr int C_OT = (RF_EPI_SWIGLU != 0) ? C_OT_GU : ((MAP == 0) ? C_OT_DN : (ER * OTP * 4));
constexpr int BASE_M = C_A > C_OT ? C_A : C_OT;
constexpr int BASE_OFF = BASE_M;
constexpr int C_SC = (BM + BN) * 4;
#if RF_EPI_SWIGLU != 0
static_assert(BM % ER_GU == 0 && C_OT_GU <= BASE_OFF && (BASE_OFF + C_SC) <= 32768, "invalid GU epilogue staging");
#elif MAP == 0
static_assert(BM % ER_DN == 0 && C_OT_DN <= BASE_OFF && (BASE_OFF + C_SC) <= 32768, "invalid DN epilogue staging");
#else
static_assert(BM % ER == 0 && (ER * OTP * 4) <= BASE_OFF && (BASE_OFF + C_SC) <= 32768, "invalid MAP1 epilogue staging");
#endif
threadgroup uchar smem[BASE_OFF + C_SC] __attribute__((aligned(16)));

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32 + lane;
const uint tg_x = threadgroup_position_in_grid.x;
const uint tg_y = threadgroup_position_in_grid.y;
const uint tile = (SWZ == 0) ? tg_y : (tg_x / uint(SWZ));
const uint n_idx = (SWZ == 0) ? tg_x : (tg_y * uint(SWZ) + (tg_x % uint(SWZ)));
if (tile >= TCOUNT[0] || n_idx >= uint(N / BN)) return;

const uint4 td = ((const device uint4*)TILES)[tile];
const int row_start = int(td.x);
const uint ex = td.y;
const int tile_rows = int(td.z);
const int n0 = int(n_idx) * BN;

threadgroup float* xs_t = (threadgroup float*)(smem + BASE_OFF);
threadgroup float* ws_t = xs_t + BM;
const size_t xs_stride = size_t(XS_strides[0]);
for (uint i = tid; i < uint(BM); i += NT) {
  const int xr = min(int(i), tile_rows - 1);
  const size_t x_row = (MAP != 0) ? size_t(RMAP[row_start + xr]) : size_t(row_start + xr);
  xs_t[i] = XS[x_row * xs_stride];
}
#if RF_EPI_SWIGLU != 0
const float esc = AUX[4 + ex];
for (uint i = tid; i < uint(BN); i += NT) {
  ws_t[i] = WS[size_t(ex) * N + n0 + i] * esc;
}
#else
for (uint i = tid; i < uint(BN); i += NT) {
  ws_t[i] = WS[size_t(ex) * N + n0 + i];
}
#endif

tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW(
    (device int8_t*)W + (size_t(ex) * N + n0) * K,
    dextents<int32_t, 2>(K, BN),
    array<int32_t, 2>({1, K}));

if constexpr (MAP != 0) {
  constexpr int NSL = K / AK;
  constexpr int BPT = (BM * AK) / NT;
  constexpr int NV4 = BPT / 16;
  constexpr int TPR = AK / BPT;
  static_assert(MAP == 0 || (BPT % 16 == 0 && NV4 >= 1 && NV4 <= 4), "16B staging vectorization mismatch");
  static_assert(MAP == 0 || (NT / TPR == BM && AK % BPT == 0), "coalesced staging mismatch");

  threadgroup int8_t* abuf = (threadgroup int8_t*)smem;
  const int ar = min(int(tid) / TPR, tile_rows - 1);
  const size_t a_row = size_t(RMAP[row_start + ar]);
  const device uint4* asrc = (const device uint4*)(XQ + a_row * K + (int(tid) % TPR) * BPT);
  threadgroup uint4* adst = (threadgroup uint4*)(abuf + (int(tid) / TPR) * AK + (int(tid) % TPR) * BPT);
  uint4 r_vec[NV4];
#pragma clang loop unroll(full)
  for (int v = 0; v < NV4; ++v) r_vec[v] = asrc[v];
#pragma clang loop unroll(full)
  for (int v = 0; v < NV4; ++v) adst[v] = r_vec[v];

  using a_tensor = tensor<threadgroup int8_t, extents<int, AK, BM>, tensor_inline>;
  constexpr auto desc = matmul2d_descriptor(BM, BN, AK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto cT = op.template get_destination_cooperative_tensor<a_tensor, decltype(tW.template slice<AK, BN>(0, 0)), int>();
  TNX_FOR_HELD_V(cT, i) cT[i] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int sl = 0; sl < NSL; ++sl) {
    const bool more = sl + 1 < NSL;
    if (more) {
      const int next_v = ((sl + 1) * AK) / 16;
#pragma clang loop unroll(full)
      for (int v = 0; v < NV4; ++v) r_vec[v] = asrc[next_v + v];
    }
    a_tensor sA(abuf + (sl & 1) * (BM * AK), extents<int, AK, BM>(), array<int, 2>({1, AK}));
    auto sW = tW.template slice<AK, BN>(sl * AK, 0);
    op.run(sA, sW, cT);
    if (more) {
      threadgroup uint4* nd = (threadgroup uint4*)((threadgroup int8_t*)adst + ((sl + 1) & 1) * (BM * AK));
#pragma clang loop unroll(full)
      for (int v = 0; v < NV4; ++v) nd[v] = r_vec[v];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#define H8G_SWZ_COL(_col) (((_col) & ~15) | (((_col) + (((_col) >> 3) & 14)) & 15))
// RF_EPI_DUMP (a test's descriptor only): the gate_up epilogue also writes the SwiGLU rows it quantizes, unsigned, to
// YV [rows, N / 2] f32, so a test can quantize them with the reference. It adds stores and changes no value.
#if defined(RF_EPI_DUMP) && RF_EPI_DUMP != 0
#define H8G_EPI_DUMP(row_, cb_, v_, hs_) \
  do { \
    if ((row_) < tile_rows) \
      for (short _d = 0; _d < 8; ++_d) YV[size_t(row_start + (row_)) * size_t(N / 2) + size_t(cb_) + size_t(_d)] = (v_)[_d] * (hs_)[_d]; \
  } while (0)
#else
#define H8G_EPI_DUMP(row_, cb_, v_, hs_) do { } while (0)
#endif
#define H8G_SWIGLU_B64F_EPI(cT_v, clamp_r) \
  do { \
    using _OtT = metal::conditional_t<GU_PACK_BF, bfloat, float>; \
    threadgroup _OtT* _ot = (threadgroup _OtT*)smem; \
    const float _a0 = AUX[0], _a1 = AUX[1], _a2 = AUX[2], _a3 = AUX[3]; \
    constexpr int _TP_ROW = BN / 16; \
    constexpr int _EPI_T = ER_GU * _TP_ROW; \
    const int _cb0 = (n0 >> 1) + 8 * (int(tid) % _TP_ROW); \
    float _hs[8]; \
    _Pragma("clang loop unroll(full)") \
    for (short _p = 0; _p < 8; ++_p) { \
      H8G_SIGN_OF(_cb0 + int(_p), _hs[_p]); \
    } \
    for (int _h = 0; _h < BM / ER_GU; ++_h) { \
      if (ER_GU * _h >= tile_rows) break; \
      if (_h > 0) threadgroup_barrier(mem_flags::mem_threadgroup); \
      if constexpr (BM == ER_GU) { \
        TNX_FOR_HELD((cT_v), _i, _ri, _ci) { \
          const int _xr = (clamp_r) ? min(_ri, tile_rows - 1) : _ri; \
          _ot[_ri * STR_GU + H8G_SWZ_COL(_ci)] = _OtT(float((cT_v)[_i]) * xs_t[_xr] * ws_t[_ci]); \
        } \
      } else { \
        TNX_FOR_HELD((cT_v), _i, _ri, _ci) { \
          const int _r = _ri - ER_GU * _h; \
          const int _xr = (clamp_r) ? min(_ri, tile_rows - 1) : _ri; \
          if (_r >= 0 && _r < ER_GU) _ot[_r * STR_GU + H8G_SWZ_COL(_ci)] = _OtT(float((cT_v)[_i]) * xs_t[_xr] * ws_t[_ci]); \
        } \
      } \
      threadgroup_barrier(mem_flags::mem_threadgroup); \
      for (int _t = int(tid); _t < _EPI_T; _t += NT) { \
      const int _lr = _t / _TP_ROW; \
      const int _c0 = 16 * (_t % _TP_ROW); \
      const int _row = ER_GU * _h + _lr; \
      const int _cb = (n0 >> 1) + (_c0 >> 1); \
      float _v[8]; \
      _Pragma("clang loop unroll(full)") \
      for (short _p = 0; _p < 8; ++_p) { \
        const int _sc = H8G_SWZ_COL(_c0 + 2 * int(_p)); \
        const float2 _gu = float2(*(const threadgroup vec<_OtT, 2>*)(_ot + _lr * STR_GU + _sc)); \
        const float _gt = _gu.x; \
        const float _up = _gu.y; \
        const float _cap = (metal::fast::tanh(_gt * _a0) * _a1) * (metal::fast::tanh(_up * _a2) * _a3); \
        _v[_p] = metal::fast::divide(_cap * _hs[_p], 1.0f + metal::fast::exp2(_gt * (-1.44269504089f))); \
      } \
      H8G_EPI_DUMP(_row, _cb, _v, _hs); \
      _Pragma("clang loop unroll(full)") \
      for (int _bit = 1; _bit < 8; _bit <<= 1) { \
        _Pragma("clang loop unroll(full)") \
        for (int _r = 0; _r < 8; ++_r) { \
          if ((_r & _bit) == 0) { \
            const float _p0 = _v[_r]; \
            const float _q0 = _v[_r + _bit]; \
            _v[_r] = _p0 + _q0; \
            _v[_r + _bit] = _p0 - _q0; \
          } \
        } \
      } \
      _Pragma("clang loop unroll(full)") \
      for (ushort _lb = 1; _lb < 8; _lb <<= 1) { \
        _Pragma("clang loop unroll(full)") \
        for (int _r = 0; _r < 8; ++_r) { \
          const float _o = simd_shuffle_xor(_v[_r], _lb); \
          _v[_r] = (lane & _lb) != 0 ? _o - _v[_r] : _v[_r] + _o; \
        } \
      } \
      float _tmax = 0.0f; \
      _Pragma("clang loop unroll(full)") \
      for (int _r = 0; _r < 8; ++_r) { \
        _v[_r] *= 0.125f; \
        _tmax = max(_tmax, abs(_v[_r])); \
      } \
      _Pragma("clang loop unroll(full)") \
      for (ushort _off = 1; _off < 8; _off <<= 1) _tmax = max(_tmax, simd_shuffle_xor(_tmax, _off)); \
      const float _sv = max(_tmax / 127.0f, 1.0e-20f); \
      const float _inv = 1.0f / _sv; \
      if (_row < tile_rows) { \
        const float4 _q0f = clamp(rint(float4(_v[0], _v[1], _v[2], _v[3]) * _inv), -127.0f, 127.0f); \
        const float4 _q1f = clamp(rint(float4(_v[4], _v[5], _v[6], _v[7]) * _inv), -127.0f, 127.0f); \
        const uint _q0 = as_type<uint>(char4(int4(_q0f))); \
        const uint _q1 = as_type<uint>(char4(int4(_q1f))); \
        *(device uint2*)(YQ + size_t(row_start + _row) * (N / 2) + size_t(_cb)) = uint2(_q0, _q1); \
        if ((_t & 7) == 0) { \
          const int _blk_idx = (n0 / 128) + ((_t % _TP_ROW) >> 3); \
          YS[size_t(row_start + _row) * size_t(N / 128) + size_t(_blk_idx)] = _sv; \
        } \
      } \
      } \
    } \
  } while (0)

#if RF_EPI_SWIGLU != 0
  H8G_SWIGLU_B64F_EPI(cT, false);
#else
  threadgroup float* ot = (threadgroup float*)smem;
  constexpr int TP_ROW = BN / 16;
  constexpr int EPI_T = ER * TP_ROW;
  for (int h = 0; h < BM / ER; ++h) {
    if (ER * h >= tile_rows) break;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TNX_FOR_HELD(cT, i, row_i, col_i) {
      const int r = row_i - ER * h;
      if (r >= 0 && r < ER) ot[r * OTP + col_i] = float(cT[i]) * xs_t[row_i] * ws_t[col_i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int t = int(tid); t < EPI_T; t += NT) {
      const int lr = t / TP_ROW;
      const int c0 = 16 * (t % TP_ROW);
      const int row = ER * h + lr;
      if (row < tile_rows) {
        device T* dst = Y + size_t(row_start + row) * N + n0 + c0;
#pragma clang loop unroll(full)
        for (short q = 0; q < 4; ++q) {
          vec<T, 4> out_v;
#pragma clang loop unroll(full)
          for (short c = 0; c < 4; ++c) out_v[c] = T(ot[lr * OTP + c0 + 4 * q + c]);
          *(device vec<T, 4>*)(dst + 4 * q) = out_v;
        }
      }
    }
  }
#endif
} else {
#if RF_EPI_SWIGLU == 0
  static_assert(MAP == 0, "the down GEMM (RF_EPI_SWIGLU=0) reads its rows in order (MAP=0)");
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX(
      (device int8_t*)XQ + size_t(row_start) * K,
      dextents<int32_t, 2>(K, tile_rows),
      array<int32_t, 2>({1, K}));
  constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto cT = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), int>();
  op.run(tX, tW, cT);

  if constexpr (DN_PACK_T) {
    threadgroup T* ot_t = (threadgroup T*)smem;
    constexpr int TP_ROW = BN / 16;
    constexpr int EPI_T = ER_DN * TP_ROW;
    for (int h = 0; h < BM / ER_DN; ++h) {
      if (ER_DN * h >= tile_rows) break;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if constexpr (BM == ER_DN) {
        TNX_FOR_HELD(cT, i, row_i, col_i) {
          const int xr = min(row_i, tile_rows - 1);
          ot_t[row_i * OTP_DN + col_i] = T(float(cT[i]) * xs_t[xr] * ws_t[col_i]);
        }
      } else {
        TNX_FOR_HELD(cT, i, row_i, col_i) {
          const int r = row_i - ER_DN * h;
          if (r >= 0 && r < ER_DN) {
            const int xr = min(row_i, tile_rows - 1);
            ot_t[r * OTP_DN + col_i] = T(float(cT[i]) * xs_t[xr] * ws_t[col_i]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int t = int(tid); t < EPI_T; t += NT) {
        const int lr = t / TP_ROW;
        const int row = ER_DN * h + lr;
        if (row < tile_rows) {
          const int c0 = 16 * (t % TP_ROW);
          device T* dst = Y + size_t(row_start + row) * N + n0 + c0;
          const threadgroup T* src = ot_t + lr * OTP_DN + c0;
#pragma clang loop unroll(full)
          for (short q = 0; q < 4; ++q) {
            *(device vec<T, 4>*)(dst + 4 * q) = *(const threadgroup vec<T, 4>*)(src + 4 * q);
          }
        }
      }
    }
  } else
  {
    threadgroup float* ot = (threadgroup float*)smem;
    constexpr int TP_ROW = BN / 16;
    constexpr int EPI_T = ER * TP_ROW;
    for (int h = 0; h < BM / ER; ++h) {
      if (ER * h >= tile_rows) break;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      TNX_FOR_HELD(cT, i, row_i, col_i) {
        const int r = row_i - ER * h;
        const int xr = min(row_i, tile_rows - 1);
        if (r >= 0 && r < ER) ot[r * OTP + col_i] = float(cT[i]) * xs_t[xr] * ws_t[col_i];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int t = int(tid); t < EPI_T; t += NT) {
        const int lr = t / TP_ROW;
        const int c0 = 16 * (t % TP_ROW);
        const int row = ER * h + lr;
        if (row < tile_rows) {
          device T* dst = Y + size_t(row_start + row) * N + n0 + c0;
#pragma clang loop unroll(full)
          for (short q = 0; q < 4; ++q) {
            vec<T, 4> out_v;
#pragma clang loop unroll(full)
            for (short c = 0; c < 4; ++c) out_v[c] = T(ot[lr * OTP + c0 + 4 * q + c]);
            *(device vec<T, 4>*)(dst + 4 * q) = out_v;
          }
        }
      }
    }
  }
#else
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX(
      (device int8_t*)XQ + size_t(row_start) * K,
      dextents<int32_t, 2>(K, tile_rows),
      array<int32_t, 2>({1, K}));
  constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto cT = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), int>();
  op.run(tX, tW, cT);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  H8G_SWIGLU_B64F_EPI(cT, true);
#endif
}

#undef H8G_SWIGLU_B64F_EPI
#undef H8G_EPI_DUMP
#undef H8G_SWZ_COL
#undef H8G_SIGN_OF

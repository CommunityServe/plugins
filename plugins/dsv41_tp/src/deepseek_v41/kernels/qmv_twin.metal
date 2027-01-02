//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/qmv_twin.metal at 60ae12c3 (imports rewired to the plugin kit).
// qmv_twin (decode/qmv_twin.zig): MLX's fp_qmv_fast_impl<T, 32, 8> (fp_quantized.h, MLX 266a9bd0), NR rows of x a threadgroup.
const int in_vec_size = int(x_shape[1]);
const int out_vec_size = int(w_shape[0]);
const int n_rows = int(x_shape[0]);
const uint3 tid = threadgroup_position_in_grid;
const uint simd_gid = simdgroup_index_in_threadgroup;
const uint simd_lid = thread_index_in_simdgroup;

constexpr int packs_per_thread = 2;
constexpr int num_simdgroups = 2;
constexpr int pack_factor = 4;
constexpr int bytes_per_pack = 4;
constexpr int group_size = 32;
constexpr int values_per_thread = pack_factor * packs_per_thread;
constexpr int block_size = values_per_thread * 32;
constexpr int scale_step_per_thread = group_size / values_per_thread;

// This threadgroup's output tile and rows of x: NR rows from row r0 of its chunk (a tile's chunks side by side along
// x), nr of them in x
const int n_chunks = (n_rows + NR - 1) / NR;
const int chunk = int(tid.x) % n_chunks;
const int tile = int(tid.x) / n_chunks;
const int r0 = chunk * NR;
const int nr = metal::min(NR, n_rows - r0);

const device uint8_t* ws = (const device uint8_t*)w;
const device uint8_t* sl = scales;
const device T* xr = x;
device T* yr = y;

typedef float U;
thread U x_thread[values_per_thread];
thread U w_thread[RPS][values_per_thread];
thread U s_thread[RPS];
// A row of x's own results
thread U result[NR][RPS];
_Pragma("clang loop unroll(full)")
for (int r = 0; r < NR; r++) {
  _Pragma("clang loop unroll(full)")
  for (int row = 0; row < RPS; row++) {
    result[r][row] = 0;
  }
}

// Adjust positions
const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
const int in_vec_size_g = in_vec_size / group_size;
const int out_row = tile * (num_simdgroups * RPS) + int(simd_gid) * RPS;

ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
sl += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
xr += r0 * in_vec_size + simd_lid * values_per_thread;
yr += r0 * out_vec_size + out_row;

for (int k = 0; k < in_vec_size; k += block_size) {
  // Each output row's scale and weights of this block, dequantized once for every row of x
  _Pragma("clang loop unroll(full)")
  for (int row = 0; row < RPS; row++) {
    const device uint8_t* wl = ws + row * in_vec_size_w;
    s_thread[row] = dsv41_qmv_e8m0(sl[row * in_vec_size_g]);
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < values_per_thread; i++) {
      w_thread[row][i] = dsv41_qmv_e4m3(wl[i]);
    }
  }

  _Pragma("clang loop unroll(full)")
  for (int r = 0; r < NR; r++) {
    if (r < nr) {
      // load_vector<T, U, values_per_thread>(x, x_thread), the row's
      const device T* xv = xr + r * in_vec_size;
      _Pragma("clang loop unroll(full)")
      for (int i = 0; i < values_per_thread; i++) {
        x_thread[i] = xv[i];
      }

      _Pragma("clang loop unroll(full)")
      for (int row = 0; row < RPS; row++) {
        // result[row] += qdot<U, values_per_thread, 8>(wl, x_thread, s), the row's
        U accum = 0;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < values_per_thread; i++) {
          accum += x_thread[i] * w_thread[row][i];
        }
        result[r][row] += s_thread[row] * accum;
      }
    }
  }

  ws += block_size * bytes_per_pack / pack_factor;
  sl += block_size / group_size;
  xr += block_size;
}

_Pragma("clang loop unroll(full)")
for (int r = 0; r < NR; r++) {
  _Pragma("clang loop unroll(full)")
  for (int row = 0; row < RPS; row++) {
    result[r][row] = metal::simd_sum(result[r][row]);
    if (simd_lid == 0 && r < nr) {
      yr[r * out_vec_size + row] = static_cast<T>(result[r][row]);
    }
  }
}

// y = x @ w^T for the Engram's joined projection at 1 row (`Opts.gemv`, src/engram/fused.zig): x f32 [K],
// w bf16 [N, K] as stored, y f32 [N]. MLX's f32 gemv (the served path at 1 row whatever TF32: matmul.cpp routes
// min(M, N) == 1 to `gemv`, `gemv_axbpy`'s non-transposed "gemv" kernel) with the matrix read as stored: each bf16
// widened in the load (`load_unsafe` / `load_safe`'s static_cast) to the f32 MLX's f32 copy holds, so every product
// and sum is MLX's.
// copied_from: MLX mlx/backend/metal/kernels/gemv.h@c69303b0 `GEMVKernel::run` and the `gemv` entry (MIT). Edits: a
// custom kernel's body (mat, in_vec, out_vec are w, x, y); BN 1 (MLX's choice at these shapes: no threadgroup
// reduction), no batch, no axpby; the matrix bf16; FAULT (the tests' planted defect; 0 served). Template ints: K (in),
// N (out), BM, SM, SN, TM, TN (`fused.gemvPlan`, MLX's choice), FAULT. Threadgroups (32, 1, BM), grid as MLX's.
constexpr int BMc = BM;
constexpr int SMc = SM;
constexpr int SNc = SN;
constexpr int TMc = TM;
constexpr int TNc = TN;
constexpr int threadsM = BMc * SMc;
constexpr int threadsN = SNc;
constexpr int blockM = threadsM * TMc;
constexpr int blockN = threadsN * TNc;
const uint3 tid = threadgroup_position_in_grid;
const uint simd_gid = simdgroup_index_in_threadgroup;
const uint simd_lid = thread_index_in_simdgroup;
const int in_vec_size = K;
const int out_vec_size = N;
const int matrix_ld = K;
// Thread local accumulation results
thread float result[TMc] = {0};
thread float inter[TNc];
thread float v_coeff[TNc];
const int thrM = SNc != 32 ? simd_lid / SNc : 0;
const int thrN = SNc != 32 ? simd_lid % SNc : int(simd_lid);
const int simdM = int(SMc * simd_gid);
int bm = (simdM + thrM) * TMc;
int bn = thrN * TNc;
// Block position
int out_row = tid.x * blockM + bm;
// Exit simdgroup if rows out of bound
if (out_row >= out_vec_size) return;
// Adjust tail simdgroup to ensure in bound reads
out_row = out_row + TMc <= out_vec_size ? out_row : out_vec_size - TMc;
// Advance matrix
const device bfloat16_t* mat = w + size_t(out_row) * matrix_ld;
const device float* in_vec = x;
const int n_iter = in_vec_size / blockN;
const int last_iter = blockN * n_iter;
const int leftover = in_vec_size - last_iter;
// Loop over in_vec in blocks of blockN
for (int i = 0; i < n_iter; ++i) {
    for (int tn = 0; tn < TNc; tn++) v_coeff[tn] = static_cast<float>(in_vec[bn + tn]);
    // Per thread work loop
    int mat_offset = 0;
    for (int tm = 0; tm < TMc; tm++) {
        // Load for the row
        for (int tn = 0; tn < TNc; tn++) inter[tn] = static_cast<float>(mat[mat_offset + bn + tn]);
        // Accumulate results (FAULT 1, another sum order: the row's four products added last to first)
        for (int tn = 0; tn < TNc; tn++) {
            const int k = FAULT == 1 ? TNc - 1 - tn : tn;
            result[tm] += inter[k] * v_coeff[k];
        }
        mat_offset += matrix_ld;
    }
    bn += blockN;
}
if (leftover > 0) {
    for (int tn = 0; tn < TNc; tn++) v_coeff[tn] = bn + tn < in_vec_size ? static_cast<float>(in_vec[bn + tn]) : 0.0f;
    for (int tm = 0; tm < TMc; tm++) {
        const device bfloat16_t* r = &mat[tm * matrix_ld];
        for (int tn = 0; tn < TNc; tn++) inter[tn] = bn + tn < in_vec_size ? static_cast<float>(r[bn + tn]) : 0.0f;
        for (int tn = 0; tn < TNc; tn++) result[tm] += inter[tn] * v_coeff[tn];
    }
}
// Simdgroup accumulations
for (int tm = 0; tm < TMc; tm++) {
    for (ushort sn = (SNc / 2); sn >= 1; sn >>= 1) result[tm] += simd_shuffle_down(result[tm], sn);
}
// Write outputs
if (thrN == 0) {
    for (int tm = 0; tm < TMc; tm++) y[out_row + tm] = result[tm];
}

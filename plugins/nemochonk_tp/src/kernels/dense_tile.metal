// A dense product with F32 sums on the matrix units, for a few rows: BF16 rows by stored BF16 weights, or by the bytes and scales of
// `packed_bf16_row.metal` at BITS 8 (BYTES), which the units take as they are.
// A threadgroup owns 16 outputs. Its PARTS simdgroups split K between them and add their sums at the end.
constexpr int COLS = 16;
constexpr int WAVES = K / 256;
constexpr int TILES = (M + 15) / 16;
using Weight = metal::conditional_t<BYTES, int8_t, bfloat>;
// 32 of K: the units want 32 on one side of a tile they get from registers.
constexpr auto desc = matmul2d_descriptor(16, COLS, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroup> op;
const int part = int(simdgroup_index_in_threadgroup);
const int lane = int(thread_index_in_simdgroup);
const int n0 = int(threadgroup_position_in_grid.y) * COLS;
// Of each 16 x 16 fragment a lane holds rows fm and fm + 8, columns fn to fn + 3: four weights stored side by side.
const int quad = lane >> 2;
const int fm = (quad & 4) | ((lane >> 1) & 3);
const int fn = ((quad & 2) | (lane & 1)) * 4;

// Rows and outputs past the end read the last ones and are not written.
const device bfloat* xs[2 * TILES];
for (int r = 0; r < 2 * TILES; ++r) xs[r] = x + size_t(min(r * 8 + fm, M - 1)) * K + fn;
const device uint* bytes[2];
const device bfloat* stored[2];
for (int r = 0; r < 2; ++r) {
    const size_t at = size_t(min(n0 + r * 8 + fm, N - 1)) * K;
    if (BYTES) bytes[r] = reinterpret_cast<const device uint*>(w) + at / 4 + fn / 2;
    else stored[r] = reinterpret_cast<const device bfloat*>(w) + at + fn;
}
const device ushort* groups = reinterpret_cast<const device ushort*>(scales) + size_t(min(n0 + fn, N - 4)) * WAVES * 4;

float total[TILES][8] = {};
for (int wave = WAVES * part / PARTS; wave < WAVES * (part + 1) / PARTS; ++wave) {
    for (int at = 0; at < 4; ++at) {
        // Blocks 0 and 2 of a wave of bytes share their cache lines, then 1 and 3.
        const int block = BYTES ? (at & 1) * 2 + (at >> 1) : at;
        auto a = op.template get_left_input_cooperative_tensor<bfloat, Weight, float>();
        auto b = op.template get_right_input_cooperative_tensor<bfloat, Weight, float>();
        auto c = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
        float sum[TILES][8] = {};
        #pragma clang loop unroll(full)
        for (int step = 0; step < 4; step += 2) {
            #pragma clang loop unroll(full)
            for (int e = 0; e < 4; ++e) {
                const int deep = step + e / 2;
                vec<Weight, 4> v;
                if constexpr (BYTES) v = vec<Weight, 4>(as_type<char4>(bytes[e % 2][wave * 64 + (block & 1) * 32 + deep * 8 + (block >> 1)]));
                else v = *reinterpret_cast<const device bfloat4*>(stored[e % 2] + wave * 256 + block * 64 + deep * 16);
                #pragma clang loop unroll(full)
                for (int i = 0; i < 4; ++i) b[4 * e + i] = v[i];
            }
            #pragma clang loop unroll(full)
            for (int t = 0; t < TILES; ++t) {
                #pragma clang loop unroll(full)
                for (int e = 0; e < 4; ++e) {
                    const bfloat4 v = *reinterpret_cast<const device bfloat4*>(xs[2 * t + e % 2] + wave * 256 + block * 64 + (step + e / 2) * 16);
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < 4; ++i) a[4 * e + i] = v[i];
                }
                #pragma clang loop unroll(full)
                for (int i = 0; i < 8; ++i) c[i] = sum[t][i];
                op.run(a, b, c);
                #pragma clang loop unroll(full)
                for (int i = 0; i < 8; ++i) sum[t][i] = c[i];
            }
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const float scale = BYTES ? as_type<float>(uint(groups[(i * WAVES + wave) * 4 + block]) << 16) : 1.0f;
            #pragma clang loop unroll(full)
            for (int t = 0; t < TILES; ++t) {
                total[t][i] = fma(sum[t][i], scale, total[t][i]);
                total[t][4 + i] = fma(sum[t][4 + i], scale, total[t][4 + i]);
            }
        }
    }
}

threadgroup float shared[PARTS][TILES * 256];
for (int t = 0; t < TILES; ++t) {
    for (int i = 0; i < 8; ++i) shared[part][t * 256 + lane * 8 + i] = total[t][i];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int t = part; t < TILES; t += PARTS) {
    for (int i = 0; i < 8; ++i) {
        float s = 0;
        for (int p = 0; p < PARTS; ++p) s += shared[p][t * 256 + lane * 8 + i];
        const int row = t * 16 + fm + (i / 4) * 8;
        const int n = n0 + fn + i % 4;
        if (row < M && n < N) out[size_t(row) * N + n] = OT(s);
    }
}

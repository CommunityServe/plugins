// The Engram's prologue (src/engram/fused.zig): a forward's table rows to the lookup's embedding,
// emb[t, n * 96 + j] = rms(v[t, n, :])[j] * n_head[n, j], where v[t, n, :] is the decode of table row u = slot[t * N + n]
// (exllamav3 `exl3_ngram_trellis` K 8, row_dim 96, mul1; src/engram/trellis.zig, exllamav3 ngram.cu
// `ngram_dequant_kernel`) with its hash head's bias: the row is decoded in registers here, never written out.
// The decode, element i of a row: state = symbol i | symbol (i - 1 mod 96) << 8 (K 8: stream byte i is symbol i, word
// 1 + i / 2's low byte at even i, high at odd; element 0's previous symbol is element 95's, the tail bite);
// prod = state * 0x83DCD12D; c = half(1024 + prod's four bytes summed) * half(0x1eee) + half(0xc931)); v = half(c * scale
// + bias[head][i]), each half() to nearest even. Both products are exact in f32 (11-bit significands), so the CUDA
// kernel's contracted multiply-adds and the separate ones here round alike (contract off regardless).
// The head norm is `layer.applyRows`' former op chain's, bit for bit: the sum of squares is MLX's own row sum in MLX's
// order for rows of 96 (mlx/backend/metal/reduce.cpp `row_reduce_general_dispatch`, kernels/reduction/reduce_row.h@
// c69303b0: `row_reduce_simple` at 32 rows and more, `row_reduce_looped` below, one simdgroup a row; lane l adds the
// squares of its 4 consecutive elements 4 l .. 4 l + 3 to a running total from 0, lanes 24 .. 31 none, then
// `simd_sum`), then mean = sum * (1 / 96) (MLX's `mean`), + eps, precise::rsqrt, x * r, then * n_head.
// Inputs: rows uint16 [U, 49] (the table's rows as read), heads uint8 [U] (each row's hash head), slot uint32 [T * N],
// bias float16 [N, 96] (the table's head_bias), n_head f32 [N, 96], consts f32 (`fused.consts`: [0] eps, [1] 1 / 96).
// Output emb: MODE 0 f32 [T, N * 96]; MODE 1 (the tests' view of the decode) float16 [T * N, 96], v itself. Ints: N
// heads, MODE, FAULT (the tests' planted defects; 0 served: 1 the sum of squares in another order, 2 element 0's
// previous symbol read as 0 (no tail bite), 3 the next head's bias). One simdgroup a (token, head): grid T * N * 32
// threads, threadgroups of 32; lane l < 24 decodes elements 4 l .. 4 l + 3 from three 16-bit words of the row, reads
// its 4 biases as one 64-bit load and its 4 n_head as one 128-bit load, and stores its 4 outputs as one.
#pragma clang fp contract(off)
constexpr uint NC = uint(N);
constexpr uint HDC = 96u;
constexpr uint WORDS = 49u;
const uint head = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
const uint n = head % NC;
const uint u = slot[head];
float e[4] = {0.0f, 0.0f, 0.0f, 0.0f};
float total = 0.0f;
if (lane < HDC / 4u) {
    const device uint16_t* w = rows + ulong(u) * WORDS;
    const uint hb = FAULT == 3 ? (uint(heads[u]) + 1u) % NC : uint(heads[u]);
    const float sc = float(as_type<half>(ushort(w[0])));
    const uint lo = uint(w[1u + 2u * lane]);
    const uint hi = uint(w[2u + 2u * lane]);
    // symbol 4 l - 1: word 2 l's high byte; lane 0's is symbol 95, word 48's high byte (the tail bite)
    const uint pw = lane == 0u ? (FAULT == 2 ? 0u : uint(w[WORDS - 1u])) : uint(w[2u * lane]);
    const uint sym[5] = {pw >> 8, lo & 0xffu, lo >> 8, hi & 0xffu, hi >> 8};
    const half4 bv = *reinterpret_cast<const device half4*>(bias + hb * HDC + 4u * lane);
    const float k_inv = float(as_type<half>(ushort(0x1eee)));
    const float k_bias = float(as_type<half>(ushort(0xc931)));
    SGEMV_UNROLL for (uint j = 0; j < 4u; ++j) {
        if (ENGRAM_I8 != 0) {
            const int code = int(sym[j + 1u]);
            e[j] = float(half(float(code < 128 ? code : code - 256) * sc));
            continue;
        }
        const uint st = sym[j + 1u] | (sym[j] << 8);
        const uint prod = st * 0x83DCD12Du;
        const float hs = 1024.0f + float((prod & 0xffu) + ((prod >> 8) & 0xffu) + ((prod >> 16) & 0xffu) + (prod >> 24));
        const float cb = float(half(hs * k_inv + k_bias));
        e[j] = float(half(cb * sc + float(bv[j])));
    }
    SGEMV_UNROLL for (uint j = 0; j < 4u; ++j) {
        const uint jj = FAULT == 1 ? 3u - j : j;
        total = e[jj] * e[jj] + total;
    }
}
if (MODE == 1) {
    if (lane < HDC / 4u) {
        SGEMV_UNROLL for (uint j = 0; j < 4u; ++j) emb[ulong(head) * HDC + 4u * lane + j] = e[j];
    }
} else {
    const float ss = simd_sum(total);
    const float r = metal::precise::rsqrt(ss * consts[1] + consts[0]);
    if (lane < HDC / 4u) {
        const float4 nh = *reinterpret_cast<const device float4*>(n_head + n * HDC + 4u * lane);
        float4 o;
        SGEMV_UNROLL for (uint j = 0; j < 4u; ++j) o[j] = (e[j] * r) * nh[j];
        *reinterpret_cast<device float4*>(emb + ulong(head) * HDC + 4u * lane) = o;
    }
}

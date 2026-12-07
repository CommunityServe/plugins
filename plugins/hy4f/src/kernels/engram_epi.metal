// The Engram's epilogue (`Opts.gemv` at 1 ..= 6 rows, `Opts.pf` at prompt rows,
// src/engram/fused.zig): the streams' update from the projections, per token t and stream h: kl = yk[t, h] + bk[h],
// key = rms(kl) * n_key[h], query = rms(x[t, h]) * n_query[h], dot = sum(key * query) * (1 / sqrt(D)),
// gate = sigmoid(sign(dot) * sqrt(max(|dot|, floor))), vl = yv[t] + bv, main = rms(vl) * gamma, then
// out[t, h] = x[t, h] + (gate + scales[h]) * main * keep[t] in the streams' dtype: `layer.applyRows`' op chain after
// the projections in one launch, bit for bit. Each elementwise step is MLX's op: the bias add (MLX's `linear` adds it
// after the matmul), square, mean = sum * (1 / D), + eps, precise::rsqrt, x * r, then * the norm; the dot's products;
// * the f32 1 / sqrt(D); MLX's maximum (a NaN first operand kept), precise::sqrt, its sign ((x > 0) - (x < 0)), its
// sigmoid (1 / (1 + precise::exp(|z|)), 1 - that for z >= 0); (gate + scale) * main, * keep, x + that, the cast to T.
// No product is fused into an add (contract off). Each of the four sums (the key's, the value's and the stream's
// squares, the dot) is MLX's own row sum in MLX's order (mlx/backend/metal/reduce.cpp `row_reduce_general_dispatch`,
// kernels/reduction/reduce_row.h@c69303b0):
// - D <= 64 (`row_reduce_small`): one thread's `thread_reduce` (blocks of 4, then the rest; total = x + total from 0);
// - D > 64: threadgroup TPG = `threadgroup_size_from_row_size(D)` (D = 3072: 768), thread i adding its reads i * 4 ..
//   in blocks of TPG * 4, then the remainder (`per_thread_row_reduce`, N_READS 4; `row_reduce_simple`'s N_WRITES rows
//   a thread keep each row's order); `row_reduce_looped` (fewer than 32 rows: LOOPED_KH for the key, stream and dot
//   sums over T * H rows, LOOPED_V for the value's over T) first adds the partial to 0; then `threadgroup_reduce`:
//   simd_sum, the simdgroups' sums from threadgroup memory (zero past the last) simd_summed by simdgroup 0, whose
//   lane 0 holds the row's sum. The key's, value's and stream's sums share one pass through threadgroup memory (each
//   its own slots: the same values into the same simd_sums).
// Inputs: yk f32 rows of YK_LD (row t's H keys from column 0), yv f32 rows of YV_LD (row t's value from column YV_OFF)
// (the projections' matmuls: under `Opts.gemv` one joined [T, (H + 1) * D] bound to both), x T [T, H, D] (the
// streams), keep f32 [T], bk f32 [H * D], bv f32 [D], n_key, n_query, scales f32 [H, D], gamma_w f32 [D], consts f32
// (`fused.consts`: [0] eps, [2] 1 / D, [3] 1 / sqrt(D), [4] the gate's floor). Output out T [T, H, D]. Template T;
// ints D, H, TPG, LOOPED_KH, LOOPED_V, YK_LD, YV_LD, YV_OFF, VEC (D > 64, and D, YK_LD, YV_LD, YV_OFF multiples of 4:
// each thread's four reads of a block one 128-bit load, every input starting 16-byte aligned as MLX allocates it),
// FAULT (the tests' planted defects: 1 the sums' order, 2 the 128-bit stream load; 0 served). One threadgroup a
// (token, stream): grid T * H * TPG threads. The value's sum is made in each of a token's H threadgroups, the same
// reads in the same order, so each stream reads the same main.
#pragma clang fp contract(off)
constexpr uint DC = uint(D);
constexpr uint HC = uint(H);
constexpr uint TP = uint(TPG);
constexpr uint SGN = TP / 32u;
constexpr bool SMALL = DC <= 64u;
constexpr bool V4 = !SMALL && VEC != 0;
constexpr uint BLOCKS = SMALL ? 0u : DC / (TP * 4u);
constexpr uint EXTRA = SMALL ? 0u : DC - BLOCKS * TP * 4u;
// a thread's elements: 4 a block, then up to 4 of the remainder (slot b * 4 + i: block b's read i; SMALL: every
// thread holds the row's elements it writes, i, i + TP, ...)
constexpr uint PER = SMALL ? (DC + TP - 1u) / TP : 4u * (BLOCKS + 1u);
const uint tg = threadgroup_position_in_grid.x;
const uint t = tg / HC;
const uint h = tg - t * HC;
const uint tid = thread_position_in_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const device float* ykey = yk + ulong(t) * ulong(YK_LD) + ulong(h) * DC;
const device float* yval = yv + ulong(t) * ulong(YV_LD) + ulong(YV_OFF);
const device float* bkey = bk + ulong(h) * DC;
const device float* bval = bv;
const device T* xs = x + (ulong(t) * HC + h) * DC;
threadgroup float red[3u * SGN];
threadgroup float bcast[3];
// block b's first element and how many of its 4 this thread holds (SMALL: unused)
auto blk = [&](uint b, thread uint& n) -> uint {
    if (b < BLOCKS) {
        n = 4u;
        return b * TP * 4u + tid * 4u;
    }
    const uint index = tid * 4u;
    n = index + 4u <= EXTRA ? 4u : (index < EXTRA ? EXTRA - index : 0u);
    return BLOCKS * TP * 4u + index;
};
// the thread's elements, loaded once
float kv[PER];
float vv[PER];
float xv[PER];
uint dd[PER];
bool okv[PER];
if (SMALL) {
    for (uint s = 0; s < PER; ++s) {
        const uint d = tid + s * TP;
        const bool ok = d < DC;
        okv[s] = ok;
        dd[s] = ok ? d : 0u;
        kv[s] = ok ? ykey[d] + bkey[d] : 0.0f;
        vv[s] = ok ? yval[d] + bval[d] : 0.0f;
        xv[s] = ok ? static_cast<float>(xs[d]) : 0.0f;
    }
} else {
    for (uint b = 0; b <= BLOCKS; ++b) {
        uint n;
        const uint d0 = blk(b, n);
        if (V4 && n == 4u) {
            const float4 a = *(const device float4*)(ykey + d0) + *(const device float4*)(bkey + d0);
            const float4 v = *(const device float4*)(yval + d0) + *(const device float4*)(bval + d0);
            float4 xx;
            if (sizeof(T) == 4) {
                xx = *(const device float4*)((const device float*)(xs) + d0);
            } else {
                for (uint i = 0; i < 4u; ++i) xx[i] = static_cast<float>(xs[d0 + i]);
            }
            // FAULT 2 (the tests' 128-bit load defect): two lanes of the stream's load swapped
            if (FAULT == 2) xx = xx.yxzw;
            for (uint i = 0; i < 4u; ++i) {
                okv[b * 4u + i] = true;
                dd[b * 4u + i] = d0 + i;
                kv[b * 4u + i] = a[i];
                vv[b * 4u + i] = v[i];
                xv[b * 4u + i] = xx[i];
            }
        } else {
            for (uint i = 0; i < 4u; ++i) {
                const bool ok = i < n;
                const uint d = d0 + i;
                okv[b * 4u + i] = ok;
                dd[b * 4u + i] = ok ? d : 0u;
                kv[b * 4u + i] = ok ? ykey[d] + bkey[d] : 0.0f;
                vv[b * 4u + i] = ok ? yval[d] + bval[d] : 0.0f;
                xv[b * 4u + i] = ok ? static_cast<float>(xs[d]) : 0.0f;
            }
        }
    }
}
// MLX's per-thread row sum (D > 64) of `v(slot)` in its order; FAULT 1 (another sum order): each group of four reads
// added last to first
auto part = [&](auto v) -> float {
    float total = 0.0f;
    for (uint b = 0; b < BLOCKS; ++b) {
        for (uint i = 0; i < 4u; ++i) total = v(b * 4u + (FAULT == 1 ? 3u - i : i)) + total;
    }
    const uint index = tid * 4u;
    if (index + 4u <= EXTRA) {
        for (uint i = 0; i < 4u; ++i) total = v(BLOCKS * 4u + (FAULT == 1 ? 3u - i : i)) + total;
    } else {
        for (uint i = 0; index + i < EXTRA; ++i) total = v(BLOCKS * 4u + i) + total;
    }
    return total;
};
// MLX's `threadgroup_reduce` of `K` partials at once (each its own slots), the sums on every thread
auto tg_reduce = [&](thread float* tot, uint K) {
    for (uint k = 0; k < K; ++k) tot[k] = simd_sum(tot[k]);
    if (SGN > 1u) {
        if (lane == 0u) for (uint k = 0; k < K; ++k) red[k * SGN + sg] = tot[k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < K; ++k) {
            const float vals = tid < SGN ? red[k * SGN + tid] : 0.0f;
            tot[k] = simd_sum(vals);
        }
    }
    if (tid == 0u) for (uint k = 0; k < K; ++k) bcast[k] = tot[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < K; ++k) tot[k] = bcast[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
};
// MLX's `row_reduce_small` (D <= 64): one thread's sequential sum of `v(d)` over the row (every thread the same)
auto seqsum = [&](auto v) -> float {
    float total = 0.0f;
    for (uint b = 0; b < DC / 4u; ++b) {
        float vals[4];
        for (uint j = 0; j < 4u; ++j) vals[j] = v(b * 4u + j);
        for (uint j = 0; j < 4u; ++j) total = vals[FAULT == 1 ? 3u - j : j] + total;
    }
    for (uint i = (DC / 4u) * 4u; i < DC; ++i) total = v(i) + total;
    return total;
};
const float eps = consts[0];
const float inv_d = consts[2];
float s_k;
float s_v;
float s_x;
if (SMALL) {
    // the sequential sums read every element of the row
    s_k = seqsum([&](uint d) { const float a = ykey[d] + bkey[d]; return a * a; });
    s_v = seqsum([&](uint d) { const float a = yval[d] + bval[d]; return a * a; });
    s_x = seqsum([&](uint d) { const float a = static_cast<float>(xs[d]); return a * a; });
} else {
    float tot[3];
    tot[0] = part([&](uint s) { const float a = kv[s]; return a * a; });
    tot[1] = part([&](uint s) { const float a = vv[s]; return a * a; });
    tot[2] = part([&](uint s) { const float a = xv[s]; return a * a; });
    if (LOOPED_KH != 0) {
        tot[0] = 0.0f + tot[0];
        tot[2] = 0.0f + tot[2];
    }
    if (LOOPED_V != 0) tot[1] = 0.0f + tot[1];
    tg_reduce(tot, 3u);
    s_k = tot[0];
    s_v = tot[1];
    s_x = tot[2];
}
const float r_k = metal::precise::rsqrt(s_k * inv_d + eps);
const float r_v = metal::precise::rsqrt(s_v * inv_d + eps);
const float r_x = metal::precise::rsqrt(s_x * inv_d + eps);
const device float* nk = n_key + ulong(h) * DC;
const device float* nq = n_query + ulong(h) * DC;
float tdot;
if (SMALL) {
    tdot = seqsum([&](uint d) {
        const float kl = ykey[d] + bkey[d];
        const float xx = static_cast<float>(xs[d]);
        return ((kl * r_k) * nk[d]) * ((xx * r_x) * nq[d]);
    });
} else {
    float tot[1];
    tot[0] = part([&](uint s) {
        const uint d = dd[s];
        return ((kv[s] * r_k) * nk[d]) * ((xv[s] * r_x) * nq[d]);
    });
    if (LOOPED_KH != 0) tot[0] = 0.0f + tot[0];
    tg_reduce(tot, 1u);
    tdot = tot[0];
}
const float dot = tdot * consts[3];
const float ad = metal::abs(dot);
const float floor_v = consts[4];
const float mx = metal::isnan(ad) ? ad : (ad > floor_v ? ad : floor_v);
const float mag = metal::precise::sqrt(mx);
const float sgn = float((dot > 0.0f) - (dot < 0.0f));
const float z = mag * sgn;
const float ez = 1.0f / (1.0f + metal::precise::exp(metal::abs(z)));
const float gate = (z < 0.0f) ? ez : 1.0f - ez;
const float kp = keep[t];
const device float* scl = scales + ulong(h) * DC;
device T* o = out + (ulong(t) * HC + h) * DC;
for (uint s = 0; s < PER; ++s) {
    if (!okv[s]) continue;
    const uint d = dd[s];
    const float mn = (vv[s] * r_v) * gamma_w[d];
    const float delta = (gate + scl[d]) * mn;
    const float upd = delta * kp;
    o[d] = static_cast<T>(xv[s] + upd);
}

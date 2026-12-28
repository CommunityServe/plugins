// copied_from: mlx-serve src/plugins/glm5_next/kernels/kda_tail.metal at b41c29277.
// One BF16 pair head per group. Keep MLX Safe math and the rounding points of
// gdn_prework, MLX GEMV (4096 x 128), kda_percore and gdn_normgate (see NOTICE).
constexpr uint W = HEADS * 128, C = 3 * W;
// LATE: of several rows the last one's state alone, and behind it each row's first-stage forget gate and beta, F32.
// BACK: the state after fewer of those rows, from the same words by the same steps.
constexpr uint GATES = W * 128, GATE = 128 + HEADS;
#ifdef BACK
#define A1(i) late[GATES + rw * GATE + (i)]
#define BETA bfloat(late[GATES + rw * GATE + 128 + h])
#else
#define A1(i) float(a1[rw * 128 + (i)])
#define BETA b_in[rw * HEADS + h]
#endif
const uint tid = thread_position_in_threadgroup.x, lane = tid % 32, sg = tid / 32;
const uint h = threadgroup_position_in_grid.x, base = h * 128;
threadgroup bfloat qs[128], ks[128], vs[128], zs[128], ys[128];
#ifdef UNROUNDED_A
threadgroup float as_[128];
#else
threadgroup bfloat as_[128];
#endif
threadgroup float gs[128], beta_s;
const uint rg = tid / 8, ln = tid % 8, d0 = ln * 16;
const uint offset = (base + rg) * 128 + d0;
float4 st[4];
const device float4* S = (const device float4*)(state_in + offset);
for (int i = 0; i < 4; ++i) st[i] = S[i];
const uint ROWS = WINDOW ? qkv_shape[1] : 1;
for (uint rw = 0; rw < ROWS; ++rw) {

#ifdef BACK
if (sg == 1 || sg == 2) {
#else
if (sg < 3) {
#endif
    bfloat act[4];
    float sumsq = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        const uint ch = sg * W + base + lane * 4 + i;
        float acc = 0.0f;
        for (uint tap = 0; tap < 4; ++tap) {
            const uint at = rw + tap;
            const bfloat xv = at < 3 ? conv_state[at * C + ch] : qkv[(at - 3) * C + ch];
            acc += float(xv) * float(conv_w[ch * 4 + tap]);
        }
        const bfloat c = bfloat(acc);
        const bfloat sy = bfloat(1) / (bfloat(1) + metal::exp(metal::abs(c)));
        const bfloat sig = c < bfloat(0) ? sy : bfloat(1) - sy;
        act[i] = c * sig;
        const float value = float(act[i]);
        sumsq += value * value;
#ifndef BACK
        if (WINDOW) {
            if (rw == 0) for (uint j = 0; j < 3; ++j) conv_out[j * C + ch] = conv_state[j * C + ch];
            conv_out[(rw + 3) * C + ch] = qkv[rw * C + ch];
        } else {
            conv_out[ch] = conv_state[C + ch];
            conv_out[C + ch] = conv_state[2 * C + ch];
            conv_out[2 * C + ch] = qkv[ch];
        }
#endif
    }
    if (sg < 2) {
        sumsq = simd_sum(sumsq);
        const float inv = metal::precise::rsqrt(sumsq / 128.0f + 1e-6f / 128.0f);
        const bfloat scale = sg == 0 ? bfloat(1.0f / 128.0f) : bfloat(metal::precise::rsqrt(128.0f));
        for (uint i = 0; i < 4; ++i) {
#ifdef SINGLE_ROUND
            const bfloat v = bfloat(float(scale) * (float(act[i]) * inv));
#else
            const bfloat rms = bfloat(1) * bfloat(float(act[i]) * inv);
            const bfloat v = scale * rms;
#endif
            if (sg == 0) qs[lane * 4 + i] = v;
            else ks[lane * 4 + i] = v;
        }
    } else {
        for (uint i = 0; i < 4; ++i) vs[lane * 4 + i] = act[i];
    }
}

// MLX GEMV reduces four adjacent products per lane, four rows per SIMD group.
float xa[4], xz[4];
for (uint n = 0; n < 4; ++n) {
    xa[n] = A1(lane * 4 + n);
#ifndef BACK
    xz[n] = float(z1[rw * 128 + lane * 4 + n]);
#endif
}
#ifdef BACK
for (uint w = 0; w < 1; ++w) {
    const bool isA = true;
    const device bfloat* m = a2;
#else
for (uint w = 0; w < 2; ++w) {
    const bool isA = w == 0;
    const device bfloat* m = isA ? a2 : z2;
#endif
    float r[4] = {0, 0, 0, 0};
    for (uint t = 0; t < 4; ++t)
        for (uint n = 0; n < 4; ++n)
            r[t] += float(m[(base + sg * 4 + t) * 128 + lane * 4 + n]) * (isA ? xa[n] : xz[n]);
    for (uint t = 0; t < 4; ++t) {
        for (ushort d = 16; d >= 1; d >>= 1) r[t] += simd_shuffle_down(r[t], d);
        if (lane == 0) {
            const uint row = sg * 4 + t;
            if (isA) {
#ifdef UNROUNDED_A
                as_[row] = r[t];
#else
                as_[row] = bfloat(r[t]);
#endif
            } else zs[row] = bfloat(r[t]);
        }
    }
}
if (tid == 0) {
    const bfloat bv = BETA;
    const bfloat by = bfloat(1) / (bfloat(1) + metal::exp(metal::abs(bv)));
    beta_s = float(bv < bfloat(0) ? by : bfloat(1) - by);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid < 128) {
#ifdef SAVE_GATES
    a_out[base + tid] = as_[tid];
    z_out[base + tid] = zs[tid];
#endif
    const float decay = metal::precise::exp(A_log[h]);
    const float x = decay * (float(as_[tid]) + dt_bias[base + tid]);
    const float e = 1 / (1 + metal::exp(metal::abs(x)));
    const float sig = (x < 0) ? e : 1 - e;
    gs[tid] = metal::precise::exp(lower_bound * sig);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// kda_percore's one-step reduction spans eight lanes per value row.
const threadgroup float4* g4 = (const threadgroup float4*)&gs[d0];
const threadgroup bfloat4* k4 = (const threadgroup bfloat4*)&ks[d0];
const threadgroup bfloat4* q4 = (const threadgroup bfloat4*)&qs[d0];
float4 kf[4];
float4 p4 = 0.0f;
for (int i = 0; i < 4; ++i) {
    st[i] = st[i] * g4[i];
    kf[i] = float4(k4[i]);
    p4 += st[i] * kf[i];
}
#ifdef REORDER
float p = (p4.x + p4.z) + (p4.y + p4.w);
#else
float p = (p4.x + p4.y) + (p4.z + p4.w);
#endif
p += simd_shuffle_xor(p, 4);
p += simd_shuffle_xor(p, 2);
p += simd_shuffle_xor(p, 1);
const float delta = (float(vs[rg]) - p) * beta_s;
float4 o4 = 0.0f;
for (int i = 0; i < 4; ++i) {
    st[i] = st[i] + kf[i] * delta;
    o4 += st[i] * float4(q4[i]);
}
float yv = (o4.x + o4.y) + (o4.z + o4.w);
yv += simd_shuffle_xor(yv, 4);
yv += simd_shuffle_xor(yv, 2);
yv += simd_shuffle_xor(yv, 1);
if (ln == 0) ys[rg] = bfloat(yv);
#if defined(LATE) || defined(BACK)
if (rw + 1 == ROWS) {
    device float4* O = (device float4*)(state_out + offset);
    for (int i = 0; i < 4; ++i) O[i] = st[i];
}
#else
device float4* O = (device float4*)(state_out + size_t(rw) * W * 128 + offset);
for (int i = 0; i < 4; ++i) O[i] = st[i];
#endif
#ifdef LATE
if (h == 0 && tid < 128) state_out[GATES + rw * GATE + tid] = float(a1[rw * 128 + tid]);
if (tid == 0) state_out[GATES + rw * GATE + 128 + h] = float(b_in[rw * HEADS + h]);
#endif
threadgroup_barrier(mem_flags::mem_threadgroup);
#ifndef BACK

if (sg == 0) {
    float xs[4];
    float sumsq = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        xs[i] = float(ys[lane * 4 + i]);
        sumsq += xs[i] * xs[i];
    }
    sumsq = simd_sum(sumsq);
    const float inv = metal::precise::rsqrt(sumsq / 128.0f + eps);
    for (uint i = 0; i < 4; ++i) {
        const uint j = lane * 4 + i;
        const bfloat nd = norm_w[j] * bfloat(xs[i] * inv);
        const bfloat zv = zs[j];
        const bfloat sy = bfloat(1) / (bfloat(1) + metal::exp(metal::abs(zv)));
        const bfloat sig = zv < bfloat(0) ? sy : bfloat(1) - sy;
        out[rw * W + base + j] = nd * sig;
    }
}
#endif
if (WINDOW) threadgroup_barrier(mem_flags::mem_threadgroup);
}

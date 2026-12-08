// Inkling 2: reduce greedy argmaxes on demand and walk each lane's verified tree.
// When DIRECT_TGS == 0 (default):
//   grid (B, 1, 1), threadgroup (1, 1, 1).
//   TOKENS [B, W] i32, PARENT [B, W] i32, PMASS [B * W, SHARDS, 4] f32, ACCEPT_CAP [B] u32, STOPS [B, 16] i32, N_STOPS [B] u32.
// When DIRECT_TGS != 0:
//   grid (B * 256, 1, 1), threadgroup (256, 1, 1).
//   TOKENS [B, W] i32, PARENT [B, W] i32, OUT_V [B * W, NUM_TGS] f32, OUT_I [B * W, NUM_TGS] i32, ACCEPT_CAP [B] u32, STOPS [B, 16] i32, N_STOPS [B] u32.
// RESULT [B, 2 + 2 * W] i32: { accepted, next_token, path_rows[0..W-1], emitted_tokens[0..W-1] }.
#ifndef DIRECT_TGS
#define DIRECT_TGS 0
#endif

const uint b = threadgroup_position_in_grid.x;
const uint B = ACCEPT_CAP_shape[0];
if (b >= B) return;

const uint n_stops = N_STOPS[b];
const size_t stop_base = size_t(b) * 16u;
auto is_stop = [&](int tok) -> bool {
    for (uint i = 0u; i < n_stops; ++i) if (STOPS[stop_base + i] == tok) return true;
    return false;
};

const size_t base = size_t(b) * uint(W);
if (W <= 0) return;
const uint cap = min(ACCEPT_CAP[b], uint(W - 1));
const size_t out = size_t(b) * uint(2 + 2 * W);

#if DIRECT_TGS != 0
const uint tid = thread_position_in_threadgroup.x;
const uint sg = tid >> 5;
const uint lane = tid & 31u;

threadgroup float tg_mx[8];
threadgroup int tg_id[8];
threadgroup uint tg_next_cur;
threadgroup uint tg_done;

int path[W];
int emitted[W];
uint cur = 0u;
uint accepted = 0u;
int next_tok = 0;

if (tid == 0u) {
    for (uint i = 0u; i < uint(W); ++i) { path[i] = 0; emitted[i] = 0; }
    emitted[0] = TOKENS[base + 0u];
    tg_next_cur = 0u;
    tg_done = 0u;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

while (tg_done == 0u) {
    const size_t row = base + size_t(tg_next_cur);
    float bv = INK_MASKED;
    int bi = 2147483647;
    for (uint col = tid; col < uint(NUM_TGS); col += 256u) {
        const size_t at = row * uint(NUM_TGS) + col;
        const float v = OUT_V[at];
        const int id = OUT_I[at];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    #pragma clang loop unroll(full)
    for (ushort off = 16; off >= 1; off >>= 1) {
        const float ov = simd_shuffle_down(bv, off);
        const int oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) {
        tg_mx[sg] = bv;
        tg_id[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gmx = tg_mx[0];
        int tok = tg_id[0];
        #pragma clang loop unroll(full)
        for (uint i = 1u; i < 8u; ++i) {
            const float sv = tg_mx[i];
            const int si = tg_id[i];
            if (sv > gmx || (sv == gmx && si < tok)) { gmx = sv; tok = si; }
        }
        next_tok = tok;
        if (accepted >= cap || is_stop(tok)) {
            tg_done = 1u;
        } else {
            uint matched = 0u;
            for (uint child = cur + 1u; child < uint(W); ++child) {
                if (PARENT[base + child] == int(cur) && TOKENS[base + child] == tok) {
                    matched = child;
                    break;
                }
            }
            if (matched == 0u) {
                tg_done = 1u;
            } else {
                ++accepted;
                path[accepted] = int(matched);
                emitted[accepted] = tok;
                cur = matched;
                tg_next_cur = matched;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (tid == 0u) {
    RESULT[out + 0u] = int(accepted);
    RESULT[out + 1u] = next_tok;
    for (uint i = 0u; i < uint(W); ++i) {
        RESULT[out + 2u + i] = path[i];
        RESULT[out + 2u + uint(W) + i] = emitted[i];
    }
}
#else
auto selected_of = [&](uint r) -> int {
    float gmx = INK_MASKED;
    int gid = 2147483647;
    const size_t row = base + r;
    for (uint s = 0u; s < uint(SHARDS); ++s) {
        const size_t at = (row * uint(SHARDS) + s) * 4u;
        const float sm = PMASS[at + 0u];
        const int si = as_type<int>(PMASS[at + 3u]);
        if (sm > gmx || (sm == gmx && si < gid)) { gmx = sm; gid = si; }
    }
    return gid;
};

int path[W];
int emitted[W];
for (uint i = 0u; i < uint(W); ++i) { path[i] = 0; emitted[i] = 0; }

uint cur = 0u;
uint accepted = 0u;
path[0] = 0;
emitted[0] = TOKENS[base + 0u];
int next_tok = 0;

while (true) {
    const int tok = selected_of(cur);
    next_tok = tok;
    if (accepted >= cap || is_stop(tok)) break;
    uint matched = 0u;
    for (uint child = cur + 1u; child < uint(W); ++child) {
        if (PARENT[base + child] == int(cur) && TOKENS[base + child] == tok) {
            matched = child;
            break;
        }
    }
    if (matched == 0u) break;
    ++accepted;
    path[accepted] = int(matched);
    emitted[accepted] = tok;
    cur = matched;
}

RESULT[out + 0u] = int(accepted);
RESULT[out + 1u] = next_tok;
for (uint i = 0u; i < uint(W); ++i) {
    RESULT[out + 2u + i] = path[i];
    RESULT[out + 2u + uint(W) + i] = emitted[i];
}
#endif

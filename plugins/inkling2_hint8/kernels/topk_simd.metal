// Inkling 2: SIMD-group top-K router selection for S rows (zero SMEM, zero barriers).
// Inputs: SC [S, E] f32, RB [E] f32, PR [1] f32.
// Outputs: IDX [1, S, K] u32, WTS [1, S, K] f32.
// Template args: E (128), K (1..32).
// Grid: (32, ((S + 3) / 4) * 4, 1), Threadgroup: (32, 4, 1) (4 rows per TG, 1 simdgroup per row).
static_assert(E <= 128 && K >= 1 && K <= 32, "topk_simd requires E <= 128 and 1 <= K <= 32");

const uint lane = thread_position_in_threadgroup.x;
const uint row = thread_position_in_grid.y;
const uint S = SC_shape[0];
if (row >= S) return;

const uint e0 = lane * 4u;
float4 sc_v = float4(0.0f);
float4 rb_v = float4(0.0f);
if constexpr (E == 128) {
    sc_v = *(const device float4*)(SC + size_t(row) * uint(E) + e0);
    rb_v = *(const device float4*)(RB + e0);
} else {
    const size_t row_base = size_t(row) * uint(E);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        if (e0 + i < uint(E)) {
            sc_v[i] = SC[row_base + e0 + i];
            rb_v[i] = RB[e0 + i];
        }
    }
}

const float4 sig_v = 1.0f / (1.0f + exp(-sc_v));
const float4 key_v = sig_v + rb_v;
bool alive[4] = {
    (E == 128 || e0 + 0u < uint(E)) && (key_v.x == key_v.x),
    (E == 128 || e0 + 1u < uint(E)) && (key_v.y == key_v.y),
    (E == 128 || e0 + 2u < uint(E)) && (key_v.z == key_v.z),
    (E == 128 || e0 + 3u < uint(E)) && (key_v.w == key_v.w),
};

uint my_ex = lane;
float my_raw = 0.0f;
float tot = 0.0f;

for (uint k = 0u; k < uint(K); ++k) {
    float lv = INK_MASKED;
    uint le = 0xFFFFFFFFu;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        if (alive[i] && (le == 0xFFFFFFFFu || key_v[i] > lv)) {
            lv = key_v[i];
            le = e0 + i;
        }
    }
    const float row_max = simd_max(lv);
    const uint cand_e = (le != 0xFFFFFFFFu && lv == row_max) ? le : 0xFFFFFFFFu;
    const uint win_e = simd_min(cand_e);
    if (win_e != 0xFFFFFFFFu) {
        const uint src_lane = win_e >> 2;
        float win_sig_local = 0.0f;
        if (lane == src_lane) {
            const uint sub = win_e & 3u;
            win_sig_local = sig_v[sub];
            alive[sub] = false;
        }
        const float win_sig = simd_shuffle(win_sig_local, ushort(src_lane));
        tot += win_sig;
        if (lane == k) {
            my_ex = win_e;
            my_raw = win_sig;
        }
    }
}

if (lane < uint(K)) {
    IDX[size_t(row) * uint(K) + lane] = my_ex;
    WTS[size_t(row) * uint(K) + lane] = my_raw / (tot + 1e-20f) * PR[0];
}

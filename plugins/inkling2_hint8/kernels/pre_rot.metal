// After pre.metal with ROT 1 (NORM_ROT, a verify's first pass: MSG 0): the row's J inputs as pre.metal stores them in
// X, staged for rot_rows.metal: the whole row at ONE_TG, else this threadgroup's TG columns.
static_assert(!MSG, "the rotated copy is of a first pass's X");
constexpr uint ROT_J = J;
constexpr uint ROT_W = ONE_TG ? D : TG;
const uint rot_c0 = ONE_TG ? 0u : e - t;
const uint rot_s = S;
threadgroup T rot_x[J * ROT_W];
if constexpr (ONE_TG != 0) {
    for (uint i = t, k = 0; i < D; i += TG, k++) for (uint j = 0; j < J; j++) {
        const uint c = min(j, QC - 1);
        const float nw = float(j == 0 ? NW0[i] : (j == 1 ? NW1[i] : NW2[i]));
        rot_x[j * D + i] = T(mine[k * R2 + c] * metal::precise::rsqrt(ss[c] + PR[0]) * nw);
    }
} else {
    for (uint j = 0; j < J; j++) {
        const uint c = min(j, QC - 1);
        const float nw = float(j == 0 ? NW0[e] : (j == 1 ? NW1[e] : NW2[e]));
        rot_x[j * TG + t] = T(mine[c] * metal::precise::rsqrt(ss[c] + PR[0]) * nw);
    }
}

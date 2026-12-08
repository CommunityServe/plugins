// After norm_step.metal with ROT 1 (NORM_ROT, a verify's rows, no router threads): this threadgroup's TG columns of
// the J streams as norm_step.metal stores them in X, staged for rot_rows.metal.
static_assert(E == 0, "the rotated copy has no router threads");
constexpr uint ROT_J = J;
constexpr uint ROT_W = TG;
const uint rot_c0 = e - t;
const uint rot_s = S;
threadgroup T rot_x[J * TG];
for (uint j = 0; j < J; j++) {
    const float nw = float(j == 0 ? NW0[e] : (j == 1 ? NW1[e] : NW2[e]));
    rot_x[j * TG + t] = T(mine[j] * ss[j] * nw);
}

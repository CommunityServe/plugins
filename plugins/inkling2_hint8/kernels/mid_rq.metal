// After mid.metal with RQ 1 (a prompt's rows: MSG 0, ONE_TG): the row's X as mid.metal stores it, staged for
// rq_rows.metal (one row: XQ [S, D], XS [S]).
static_assert(ONE_TG && !MSG, "the int8 copy is of a prompt row's X");
#define RQ_T XT
constexpr uint RQ_J = 1;
const uint rq_s = 0;
threadgroup XT rq_x[D];
for (uint i = t, k = 0; i < D; i += TG, k++) rq_x[i] = XT(mine[k] * metal::precise::rsqrt(ss + PR[1]) * float(PN[i]));

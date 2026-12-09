// Inkling 2: a visit's new conv state NST [1, KT - 1, SW] f32 after S rows, one thread per element: the last KT - 1
// rows of the old state ST followed by the rows' conv inputs [KP | VP | OP | XM] (the k, v and output projections
// and the MLP's output, [1, S, .]: C, C, D and D wide). The S rows are slots of RPS rows, each slot's state
// (ST, NST [S / RPS, KT - 1, SW]) moving on by its rows (RPS == S: one sequence; 1: every row a sequence of its own).
const size_t e = size_t(thread_position_in_grid.x);
const size_t SW = size_t(ST_shape[2]);
const size_t S = size_t(KP_shape[1]);
const size_t RPS = S / size_t(ST_shape[0]);
const size_t C = size_t(KP_shape[2]);
const size_t D = size_t(XM_shape[2]);
const size_t col = e % SW;
// Row `at` of [the slot's ST | its rows].
const size_t slot = e / (size_t(KT - 1) * SW);
const size_t at = RPS + (e / SW) % size_t(KT - 1);
if (at < size_t(KT - 1)) {
    NST[e] = ST[(slot * size_t(KT - 1) + at) * SW + col];
    return;
}
const size_t r = slot * RPS + at - size_t(KT - 1);
if (col < C) NST[e] = float(KP[r * C + col]);
else if (col < 2ul * C) NST[e] = float(VP[r * C + (col - C)]);
else if (col < SW - D) NST[e] = float(OP[r * D + (col - 2ul * C)]);
else NST[e] = float(XM[r * D + (col - (SW - D))]);

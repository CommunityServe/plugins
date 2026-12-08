// Inkling 2: strided conv state update NST [NSLOT, KT - 1, SW] f32 after S rows, one thread per element.
// Inputs: ST, KP, VP, OP, XM; Output: NST; Template arg: KT.
// Walks non-contiguous ST_strides[0..1], KP_strides[1], VP_strides[1], OP_strides[1], XM_strides[1].
// Supports both full XM [NSLOT, S, D] and tail-only XM [1, KT - 1, D] when NSLOT == 1 && XM_shape[1] == KT - 1 && S >= KT - 1.
const uint e = thread_position_in_grid.x;
const uint SW = ST_shape[2];
const uint S = KP_shape[1];
const uint NSLOT = ST_shape[0];
const uint RPS = S / NSLOT;
const uint C = KP_shape[2];
const uint D = XM_shape[2];
const uint XM_S = XM_shape[1];
const uint col = e % SW;
const uint row_out = (e / SW) % (KT - 1);
const uint slot = e / ((KT - 1) * SW);
const uint at = RPS + row_out;
if (at < KT - 1) {
    NST[e] = ST[slot * ST_strides[0] + at * ST_strides[1] + col];
    return;
}
const uint r = slot * RPS + at - (KT - 1);
if (col < C) NST[e] = float(KP[r * KP_strides[1] + col]);
else if (col < 2 * C) NST[e] = float(VP[r * VP_strides[1] + col - C]);
else if (col < SW - D) NST[e] = float(OP[r * OP_strides[1] + col - 2 * C]);
else {
    const uint xm_r = (NSLOT == 1 && XM_S == uint(KT - 1) && S >= uint(KT - 1)) ? row_out : r;
    NST[e] = float(XM[xm_r * XM_strides[1] + col - (SW - D)]);
}

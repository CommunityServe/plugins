// A prompt's decay and beta gates from the fused projection's columns, one head of one row a thread.
const uint row = thread_position_in_grid.x / uint(H);
const uint h = thread_position_in_grid.x % uint(H);
const device bfloat* gates = projected + ulong(row) * ulong(projected_shape[2]) + ulong(COL);
decay[row * uint(H) + h] = nc_decay(float(gates[h]), dt_bias[h], exp_a[h], as_type<float>(FLOOR));
for (uint k = 0; k < uint(KHH); ++k) {
  const uint i = h * uint(KHH) + k;
  beta[row * uint(H * KHH) + i] = nc_beta(float(gates[uint(H) + i]));
}

// hc_row_five: the end of hc_row_one, by the same last threadgroup: the numbers that join products of the five rows
// (`five.metal`) to a product of `x`. coeff = the gates p[0..4], yinv sum_i p[i] gates_in[4 + i], xinv, yinv, 0.
if (tid == 0) {
  float gy = 0.0f;
  for (int i = 0; i < HC; ++i) {
    coeff[i] = p[i];
    gy = fma(p[i], gates_in[row * 8 + HC + i], gy);
  }
  coeff[4] = gy * yinv;
  coeff[5] = xinv;
  coeff[6] = yinv;
  coeff[7] = 0.0f;
}

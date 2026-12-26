// Gathered [2,3] per position. Both ranks consume rank zero's confidence.
if (thread_index_in_threadgroup == 0u) {
  out[0] = g0[3u * dsv41tp_winner(g0[0], g0[3]) + 1u];
  out[1] = g0[2];
  out[2] = g1[3u * dsv41tp_winner(g1[0], g1[3]) + 1u];
  out[3] = g1[2];
  out[4] = g2[3u * dsv41tp_winner(g2[0], g2[3]) + 1u];
  out[5] = g2[2];
  out[6] = g3[3u * dsv41tp_winner(g3[0], g3[3]) + 1u];
  out[7] = g3[2];
  out[8] = g4[3u * dsv41tp_winner(g4[0], g4[3]) + 1u];
  out[9] = g4[2];
}

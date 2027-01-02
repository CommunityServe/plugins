//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/hc_stage_load_plain.metal at 60ae12c3 (imports rewired to the plugin kit).
  if (d < D) for (int i = 0; i < HC; ++i) v[i][c] = float(xr[i * D + d]);
}
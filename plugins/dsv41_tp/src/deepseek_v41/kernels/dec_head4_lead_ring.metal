  // The same two for the pair: past the caches, and the launch rings for the CPU itself. Two zeros make both ranks' eight numbers: MLX hands a kernel
  // fewer than that in constant memory, which nothing may write while it runs.
  head4_put(bar, y - metal::abs(y) * 0.0078126f);
  head4_put(bar + 1, high > -INFINITY && sq > 1e-20f && sq < 1e30f ? metal::sqrt(sq) * 1.00001f : -1.0f);
  head4_put(bar + 2, 0.0f);
  head4_put(bar + 3, 0.0f);
  mlxserve_ring(bar_fence_ring, bar_fence_ring_value, threadgroups_per_grid.x);

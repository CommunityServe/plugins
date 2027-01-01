// At depth zero the greedy embeddings also serve the sampled lanes.
// Give both MLX products contiguous rows in the original order and dtype.
const uint i = thread_index_in_threadgroup, row = threadgroup_position_in_grid.x;
const uint n = cfg[0], k = cfg[3];
const bfloat16_t x = emb[uint(prev[row]) * 256 + i];
rows[row * 256 + i] = x;
if (row < n) {
    const uint src = (row * uint(cfg[2]) + k) * 5120;
    for (uint j = i; j < 5120; j += 256)
        features[row * 5376 + j] = float(hout[src + j]);
    features[row * 5376 + 5120 + i] = float(x);
}

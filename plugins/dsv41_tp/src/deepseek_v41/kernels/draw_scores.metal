// One tile of greedy then compacted drawn trajectories per 128 columns.
// BF16 products are exact in f32. Match markov_step's dot and BF16 round.
// cfg = [greedy rows, drawn rows, width, depth, rank offset, has stops].
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup, group = threadgroup_position_in_grid.x;
constexpr uint chunks = V / 128;
const uint n = cfg[0], m = cfg[1], k = cfg[3];
const uint tile = (group / chunks) * TILE, block = group % chunks;
const float empty = -metal::numeric_limits<float>::infinity();
threadgroup float values[TILE * 8], others[TILE * 8];
float4 x[TILE][2];
float high[TILE], allowed[TILE];
uint best[TILE];
for (uint t = 0; t < TILE; ++t) {
    const uint row = metal::min(tile + t, n + m - 1);
    const uint ix = k == 0 && row >= n ? uint(lanes[row - n]) : row;
    const uint off = uint(prev[ix]) * 256 + 4 * lane;
    for (uint j = 0; j < 2; ++j)
        x[t][j] = float4(*reinterpret_cast<const device bfloat4*>(emb + off + 128 * j));
    high[t] = allowed[t] = empty;
    best[t] = DSV41_MK_NONE;
}
for (uint i = 0; i < 4; ++i) {
    const uint start = block * 128 + i * 32 + sg * 4;
    float acc[TILE][4] = {};
    for (uint j = 0; j < 2; ++j) {
        for (uint c = 0; c < 4; ++c) {
            const uint off = (start + c) * 256 + j * 128 + lane * 4;
            const float4 w = float4(*reinterpret_cast<const device bfloat4*>(mh + off));
            for (uint t = 0; t < TILE; ++t)
                for (uint a = 0; a < 4; ++a)
                    acc[t][c] = metal::fma(w[a], x[t][j][a], acc[t][c]);
        }
    }
    for (uint t = 0; t < TILE; ++t) {
        const uint row = tile + t;
        for (uint c = 0; c < 4; ++c) {
            float dot = acc[t][c];
            for (ushort d = 16; d; d >>= 1) dot += metal::simd_shuffle_down(dot, d);
            if (lane != 0 || row >= n + m) continue;
            const uint col = start + c;
            const uint src = row < n ? row : uint(lanes[row - n]);
            const float v = lg[(src * uint(cfg[2]) + k) * V + col] + float(bfloat16_t(dot));
            if (dsv41_mk_better(v, col, high[t], best[t])) {
                high[t] = v;
                best[t] = col;
            }
            if (row >= n) {
                const uint p = (row - n) * V + col;
                const float y = cfg[5] && stops[p] ? empty : v;
                scores[p] = y;
                allowed[t] = metal::max(allowed[t], y);
            }
        }
    }
}
if (!lane) for (uint t = 0; t < TILE; ++t) {
    values[t * 8 + sg] = high[t];
    others[t * 8 + sg] = tile + t < n ? float(best[t]) : allowed[t];
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (sg < TILE && tile + sg < n + m) {
    const uint row = tile + sg;
    float v = lane < 8 ? values[sg * 8 + lane] : empty;
    float a = lane < 8 ? others[sg * 8 + lane] : empty;
    if (row < n) {
        uint ix = lane < 8 ? uint(a) : DSV41_MK_NONE;
        dsv41_mk_simd_best(v, ix);
        a = float(ix);
    } else {
        v = metal::simd_max(v);
        a = metal::simd_max(a);
    }
    if (!lane) {
        peaks[2 * (row * chunks + block)] = v;
        peaks[2 * (row * chunks + block) + 1] = a;
    }
}

// Pick a positive interval. A rounded endpoint must never select padding,
// an excluded word or a zero-weight plateau. Empty rows return column zero.
struct DrawPick { uint index; float total; float rest; };

inline DrawPick draw_simd(float w, float coin, bool unit, uint lane) {
    const float total = metal::simd_sum(w);
    const float target = unit ? coin * total : coin;
    const float before = metal::simd_prefix_exclusive_sum(w);
    const uint first = metal::simd_min(w > 0 && before + w > target ? lane : 32u);
    const uint last = metal::simd_max(w > 0 ? lane : 0u);
    const uint ix = first < 32 ? first : last;
    const float start = metal::simd_shuffle(before, ushort(ix));
    return {ix, total, metal::max(0.0f, target - start)};
}

// The same two-level reduction as draw_mass. First select a SIMD group,
// then a lane. All 256 threads need the result for the following load.
inline DrawPick draw_select(float w, float coin, bool unit, uint sg, uint lane,
                            threadgroup float* totals, threadgroup DrawPick* out) {
    const float sum = metal::simd_sum(w);
    if (!lane) totals[sg] = sum;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const DrawPick part = draw_simd(lane < 8 ? totals[lane] : 0.0f, coin, unit, lane);
    if (sg == part.index) {
        const DrawPick item = draw_simd(w, part.rest, false, lane);
        if (!lane) *out = DrawPick{sg * 32 + item.index, part.total, item.rest};
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const DrawPick result = *out;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    return result;
}

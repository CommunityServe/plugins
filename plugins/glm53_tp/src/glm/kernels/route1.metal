// copied_from: mlx-serve src/plugins/glm5_next/kernels/route1.metal at b41c29277.
#pragma clang fp contract(off) reassociate(off)
const uint lane = thread_index_in_simdgroup;
constexpr uint count = (EXPERTS + 31) / 32;
uint key[count];
float score[count];
for (uint j = 0; j < count; ++j) {
    const uint i = j * 32 + lane;
    key[j] = 0;
    score[j] = 0;
    if (i >= EXPERTS) continue;
    const float x = logits[i];
    const float y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    score[j] = x < 0 ? y : 1 - y;
    // MLX sorts NaNs last and both zeros together. Reserve zero for removed or absent entries.
    uint u = as_type<uint>(score[j] + bias[i]);
    const uint mag = u & 0x7fffffffu;
    if (mag == 0) u = 0;
    key[j] = mag > 0x7f800000u ? 1u : (u >> 31 ? ~u : u | 0x80000000u);
}
float picked[TOP];
for (uint r = 0; r < TOP; ++r) {
    uint best = 0;
    for (uint j = 0; j < count; ++j) best = metal::max(best, key[j]);
    best = simd_max(best);
    uint id = 0xffffffffu;
    for (uint j = 0; j < count; ++j)
        if (key[j] == best) id = metal::min(id, j * 32 + lane);
    id = simd_min(id);
    picked[r] = simd_shuffle(score[id / 32], ushort(id % 32));
    if (lane == id % 32) key[id / 32] = 0;
    if (lane == 0) ids[r] = id;
}
if (lane != 0) return;
float sum = 0;
for (uint r = 0; r < TOP; ++r) sum = picked[r] + sum;
sum += 1e-20f;
for (uint r = 0; r < TOP; ++r) weights[r] = (picked[r] / sum) * scale;

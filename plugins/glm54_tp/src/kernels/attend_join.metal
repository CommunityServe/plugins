// The parts of a row and head as one softmax, always in the same order. `parts` `[heads, rows, P, 516]` (attend_part.metal). A
// threadgroup a row and head, 128 threads of four numbers.
    const ulong at = ulong(threadgroup_position_in_grid.y) * threadgroups_per_grid.x + threadgroup_position_in_grid.x;
    const device float* mine = parts + at * P * 516;
    const uint four = thread_index_in_threadgroup * 4;
    float most = -FLT_MAX;
    for (int b = 0; b < P; ++b) {
        most = max(most, mine[b * 516 + 512]);
    }
    float4 sum = float4(0.0f);
    float weight = 0.0f;
    for (int b = 0; b < P; ++b) {
        const device float* part = mine + b * 516;
        const float w = part[513];
        if (w > 0.0f) {
            const float f = fast::exp2(part[512] - most);
            sum += *(const device float4*)(part + four) * f;
            weight += w * f;
        }
    }
    const float4 y = sum / (weight > 0.0f ? weight : 1.0f);
    for (int j = 0; j < 4; ++j) {
        out[at * 512 + four + j] = T(y[j]);
    }

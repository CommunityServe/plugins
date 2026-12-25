
    const uint i = thread_position_in_grid.x * 4;
    const uint t = i / N, j = i % N;
    float4 a = float4(float(res[i]), float(res[i + 1]), float(res[i + 2]), float(res[i + 3]));
    #pragma unroll
    for (int k = 0; k < TOPK1; ++k) a += float4(*((const device bfloat4*)(c + size_t(inv[t * TOPK1 + k]) * N + j)));
    y[i] = bfloat(a.x);
    y[i + 1] = bfloat(a.y);
    y[i + 2] = bfloat(a.z);
    y[i + 3] = bfloat(a.w);

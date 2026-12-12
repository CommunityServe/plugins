    uint i = thread_position_in_grid.x;
    uint length = x_shape[2];
    uint t = i % (length / 2);
    uint bc = i / (length / 2);
    float v = 0.0f;
    for (int k = 0; k < 12; ++k) {
        int j = clamp(2 * int(t) - 5 + k, 0, int(length) - 1);
        v += x[bc * length + j] * df[k];
    }
    out[i] = v;

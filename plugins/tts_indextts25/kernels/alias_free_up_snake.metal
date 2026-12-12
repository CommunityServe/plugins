    uint i = thread_position_in_grid.x;
    uint length = x_shape[2];
    uint channels = x_shape[1];
    uint t = i % (2 * length);
    uint bc = i / (2 * length);
    float v = 0.0f;
    for (int k = int((t + 1) % 2); k < 12; k += 2) {
        int j = clamp((int(t) + 5 - k) / 2, 0, int(length) - 1);
        v += x[bc * length + j] * uf[k];
    }
    v *= 2.0f;
    float a = alpha[bc % channels];
    float inv_beta = beta[bc % channels];
    float s = metal::sin(a * v);
    out[i] = v + inv_beta * (s * s);

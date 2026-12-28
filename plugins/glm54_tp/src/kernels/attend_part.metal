// The end of attend.metal where a threadgroup read some of a row's tiles: `out` `[heads, rows, parts, 516]` in F32, a part's sum
// over its keys, then its largest score (in powers of two) and the sum of its weights against that.
    const int parts = int(threadgroups_per_grid.z);
    for (short i = 0; i < 2; ++i) {
        device float* prow = out + ((ulong(head0 + fm + i * 8) * L + qi) * parts + threadgroup_position_in_grid.z) * 516;
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                const short e = tn * 8 + i * 4 + j;
                const int at = j4 * 128 + fn + tn * 16 + j;
                prow[at] = o0[e];
                prow[at + 32] = o1[e];
                prow[at + 64] = o2[e];
                prow[at + 96] = o3[e];
            }
        }
        if (j4 == 0 && row_writer) {
            prow[512] = m_run[i];
            prow[513] = l_run[i];
        }
    }

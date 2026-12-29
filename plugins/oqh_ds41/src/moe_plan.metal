
    const uint P = sizes[0], TMAX = sizes[1];
    threadgroup uint scan[1024];
    const uint tid = thread_position_in_threadgroup.x;
    const int e = int(tid);
    uint lo = 0, cnt = 0;
    if (e <= NE) {
        uint a = 0, b = P;
        while (a < b) { const uint mid = (a + b) >> 1; if (int(flat[order[mid]]) < e) a = mid + 1; else b = mid; }
        lo = a;
        uint a2 = a, b2 = P;
        while (a2 < b2) { const uint mid = (a2 + b2) >> 1; if (int(flat[order[mid]]) <= e) a2 = mid + 1; else b2 = mid; }
        cnt = a2 - a;
    }
    const uint n = (cnt + BM - 1) / BM;
    scan[tid] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = 1; d < 1024; d <<= 1) {
        const uint v = tid >= d ? scan[tid - d] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scan[tid] += v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint off = scan[tid] - n;
    const uint total = scan[1023];
    for (uint j = 0; j < n; ++j) {
        const uint t = off + j;
        tiles[4 * t] = uint(e);
        tiles[4 * t + 1] = lo + j * BM;
        tiles[4 * t + 2] = min(uint(BM), cnt - j * BM);
        tiles[4 * t + 3] = 0u;
    }
    for (uint t = total + tid; t < TMAX; t += 1024) {
        tiles[4 * t] = 0u; tiles[4 * t + 1] = 0u; tiles[4 * t + 2] = 0u; tiles[4 * t + 3] = 0u;
    }
    for (uint p = tid; p < P; p += 1024) inv[order[p]] = p;

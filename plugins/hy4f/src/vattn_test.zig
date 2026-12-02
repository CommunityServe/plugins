//! `Model.verify_attn`, `Model.verify_idx` and `Model.verify_gemm` (`vattn.zig`) on the Metal device, at Hy4's
//! shapes and at the proof fixture's, rows 1 to 6 and 8.
//! `gpu-test` runs these with TF32 off, `gpu-test-tf32` again with TF32 on (the served setting: the score and PV
//! matmuls at 2+ rows on MLX's TF32 GEMM; both forms call them on the same arrays); each asserts the state it ran
//! under (`gt.tf32Default` -> `gt.expectTf32State`).
//! Bar, per case: the fused core's output words equal the composed core's (`model.foldedCore` on the window,
//! `model.gatherCore` on the indexer's rows) word for word, 0 differing; both forms' gap to a float64 core on the host
//! printed (equal, since the words are). Red checks (planted in the kernel): the next head's sink, the mask one key
//! off (the query's own key dropped on the window; the next slot's flag on the gathered rows) make words differ in
//! every case; each thread's partial sum in reverse order (a summation-order change only) makes words differ over
//! Hy4's cases of each mode (a row there has 130 or 513 partial sums; one case can round alike).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const gt = @import("gpu_tests.zig");
const model = @import("model.zig");
const vattn = @import("vattn.zig");

const testing = std.testing;
const gpa = std.heap.c_allocator;

const Graph = ops.Graph;
const Array = ops.Array;

fn host(a: std.mem.Allocator, g: *Graph, x: Array) ![]f32 {
    const y = try g.contiguous(try g.astype(x, .float32));
    try ops.eval(y);
    const d = mlx.mlx_array_data_float32(y) orelse return error.NoData;
    return a.dupe(f32, d[0..mlx.mlx_array_size(y)]);
}

/// The words of `x` that differ from `y`'s.
fn wordsDiffer(x: []const f32, y: []const f32) usize {
    var d: usize = 0;
    for (x, y) |u, v| d += @intFromBool(@as(u32, @bitCast(u)) != @as(u32, @bitCast(v)));
    return d;
}

const Mode = enum { window, sel };

/// One case: `heads` heads, `rows` query rows, `keys` cached rows of `dk` values (the latent its first `lat`); a
/// window of `win` keys (window) or `slots` gathered rows a query (sel).
const Case = struct { mode: Mode, heads: c_int, rows: c_int, keys: c_int, dk: c_int, lat: c_int, win: c_int = 0, slots: c_int = 0, hy4: bool };

/// The float64 core of query `i`, head `h` over the cached rows `rs` (each once): `q` `[H, n, dk]`, `keys` `[t, dk]`.
fn coreF64(q: []const f32, keys: []const f32, cs: Case, h: usize, i: usize, rs: []const usize, sink: f64, scale: f64, out: []f64) void {
    const dk: usize = @intCast(cs.dk);
    const lat: usize = @intCast(cs.lat);
    const n: usize = @intCast(cs.rows);
    const qr = q[(h * n + i) * dk ..][0..dk];
    var sc: [4096]f64 = undefined;
    var mx: f64 = sink;
    for (rs, 0..) |r, j| {
        var s: f64 = 0;
        for (qr, keys[r * dk ..][0..dk]) |x, y| s += @as(f64, x) * y;
        sc[j] = s * scale;
        mx = @max(mx, sc[j]);
    }
    var den: f64 = @exp(sink - mx);
    @memset(out[0..lat], 0);
    for (rs, 0..) |r, j| {
        const e = @exp(sc[j] - mx);
        den += e;
        for (out[0..lat], keys[r * dk ..][0..lat]) |*o, y| o.* += e * y;
    }
    for (out[0..lat]) |*o| o.* /= den;
}

const Got = struct { want: []f32, got: []f32, red: [3]usize };

/// The case's composed core, its fused core and the three planted faults' fused cores, on the host.
fn run(a: std.mem.Allocator, cs: Case, qh: *[]f32, kh: *[]f32, sh: *[]f32, ih: *[]i32, vh: *[]bool) !Got {
    var g = Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    const h = cs.heads;
    const n = cs.rows;
    const t = cs.keys;
    const dk = cs.dk;
    const scale: f32 = 1.0 / @sqrt(@as(f32, if (cs.hy4) 256 else 12));
    const keys = try gt.wave(&g, &.{ 1, 1, t, dk }, 1, 0.1);
    const q = try gt.wave(&g, &.{ 1, h, n, dk }, 0.3, 0.3);
    // sinks near the scores' log-sum, so that a wrong one shows
    const sinks = try g.addScalar(try gt.wave(&g, &.{ 1, h, 1, 1 }, 1, 0.2), if (cs.mode == .sel and cs.hy4) @as(f32, 10) else @as(f32, 8.5));
    qh.* = try host(a, &g, q);
    kh.* = try host(a, &g, keys);
    sh.* = try host(a, &g, sinks);
    var red: [3]usize = undefined;
    switch (cs.mode) {
        .window => {
            // the band as `attendSparse` slices it: a full window, the queries the view's last `n` rows
            const l = cs.win - 1 + n;
            const j0 = t - l;
            const band = try g.sliceAxis(keys, 2, j0, t);
            const qpos0 = t - n;
            const want = try model.foldedCore(&g, q, band, cs.lat, sinks, try model.windowAllowed(&g, qpos0, j0, n, l, cs.win), scale);
            const r0 = vattn.window_runs;
            const got = (try model.foldedCoreWindow(&g, q, band, cs.lat, sinks, qpos0, j0, cs.win, scale, .none)) orelse return error.VattnDeclined;
            try testing.expectEqual(r0 + 1, vattn.window_runs);
            const wh = try host(a, &g, want);
            const gh = try host(a, &g, got);
            for ([_]vattn.Fault{ .next_sink, .mask_shift, .sum_order }, 0..) |f, k| {
                const r = (try model.foldedCoreWindow(&g, q, band, cs.lat, sinks, qpos0, j0, cs.win, scale, f)) orelse return error.VattnDeclined;
                red[k] = wordsDiffer(gh, try host(a, &g, r));
            }
            return .{ .want = wh, .got = gh, .red = red };
        },
        .sel => {
            const w = cs.slots;
            const nu: usize = @intCast(n);
            const wu: usize = @intCast(w);
            const q0: usize = @intCast(t - n);
            // the index rows: a stride pattern below the query, unused slots (-1), rows past the query, then the own
            // group (as sk_test's)
            const idx_h = try a.alloc(i32, nu * wu);
            for (0..nu) |i| for (0..wu) |j| {
                const qr = q0 + i;
                const v: i64 = if (j >= wu - 4) @intCast((qr & ~@as(usize, 3)) + (j - (wu - 4))) else if (j % 97 == 5) -1 else if (j % 101 == 7) @intCast(qr + 1 + j % 5) else @intCast((j * 3 + i * 5) % (qr + 1));
                idx_h[i * wu + j] = @intCast(v);
            };
            const ix = try g.fromSlice(i32, idx_h, &.{ n, w });
            const qp = try g.reshape(try g.arange(@floatFromInt(t - n), @floatFromInt(t), 1, .int32), &.{ n, 1 });
            const valid = try g.call(mlx.mlx_logical_and, .{ try g.call(mlx.mlx_less_equal, .{ ix, qp }), try g.call(mlx.mlx_greater_equal, .{ ix, try g.scalar(0, .int32) }) });
            const safe = try g.maximum(try g.minimum(ix, try g.scalar(@floatFromInt(t - 1), .int32)), try g.scalar(0, .int32));
            const want = try model.gatherCore(&g, q, keys, cs.lat, sinks, safe, valid, scale);
            const r0 = vattn.sel_runs;
            const got = (try gatherCoreSel(&g, q, keys, cs.lat, sinks, safe, valid, scale, .none)) orelse return error.VattnDeclined;
            try testing.expectEqual(r0 + 1, vattn.sel_runs);
            const wh = try host(a, &g, want);
            const gh = try host(a, &g, got);
            for ([_]vattn.Fault{ .next_sink, .mask_shift, .sum_order }, 0..) |f, k| {
                const r = (try gatherCoreSel(&g, q, keys, cs.lat, sinks, safe, valid, scale, f)) orelse return error.VattnDeclined;
                red[k] = wordsDiffer(gh, try host(a, &g, r));
            }
            // the host's copy of the valid slots: at or before the query, not unused
            const vd = try a.alloc(bool, nu * wu);
            for (0..nu) |i| for (0..wu) |j| {
                const v = idx_h[i * wu + j];
                vd[i * wu + j] = v >= 0 and v <= @as(i64, @intCast(q0 + i));
            };
            vh.* = vd;
            ih.* = idx_h;
            return .{ .want = wh, .got = gh, .red = red };
        },
    }
}

test "hy4f gpu: vattn: the fused scale, mask, sink and softmax give the composed core's words at Hy4's shapes (512 window, 2048 indexer rows) and the fixture's, rows 1 to 6 and 8; red checks: a wrong sink, the mask one off, a reordered sum" {
    if (gt.skip()) return error.SkipZigTest;
    try gt.tf32Default("vattn core");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var cases: std.ArrayList(Case) = .empty;
    for ([_]c_int{ 1, 2, 3, 4, 5, 6, 8 }) |n| {
        try cases.append(a, .{ .mode = .window, .heads = 64, .rows = n, .keys = 511 + n + 37, .dk = 576, .lat = 512, .win = 512, .hy4 = true });
        try cases.append(a, .{ .mode = .sel, .heads = 32, .rows = n, .keys = 3000, .dk = 576, .lat = 512, .slots = 2048, .hy4 = true });
        // the drafter proof's geometry: 3 sliding heads, a 6-key window, 2 indexed heads, 12 rows; 12-value keys
        try cases.append(a, .{ .mode = .window, .heads = 3, .rows = n, .keys = 5 + n + 9, .dk = 12, .lat = 8, .win = 6, .hy4 = false });
        try cases.append(a, .{ .mode = .sel, .heads = 2, .rows = n, .keys = 40, .dk = 12, .lat = 8, .slots = 12, .hy4 = false });
    }
    var failed = false;
    var order_moved = [2]usize{ 0, 0 };
    for (cases.items) |cs| {
        var qh: []f32 = undefined;
        var kh: []f32 = undefined;
        var sh: []f32 = undefined;
        var ih: []i32 = undefined;
        var vh: []bool = undefined;
        const r = try run(a, cs, &qh, &kh, &sh, &ih, &vh);
        const differ = wordsDiffer(r.want, r.got);
        // float64 on every query row of heads 0, H/2 and H-1
        const scale: f64 = 1.0 / @sqrt(@as(f64, if (cs.hy4) 256 else 12));
        const n: usize = @intCast(cs.rows);
        const lat: usize = @intCast(cs.lat);
        const t: usize = @intCast(cs.keys);
        var gap_want: f64 = 0;
        var gap_got: f64 = 0;
        var out: [512]f64 = undefined;
        var rs_buf: [4096]usize = undefined;
        const hu: usize = @intCast(cs.heads);
        for ([_]usize{ 0, hu / 2, hu - 1 }) |h| for (0..n) |i| {
            var nr: usize = 0;
            switch (cs.mode) {
                .window => {
                    const qpos = t - n + i;
                    const w: usize = @intCast(cs.win);
                    for (qpos + 1 - w..qpos + 1) |k| {
                        rs_buf[nr] = k;
                        nr += 1;
                    }
                },
                .sel => {
                    const wu: usize = @intCast(cs.slots);
                    for (0..wu) |j| if (vh[i * wu + j]) {
                        rs_buf[nr] = @intCast(ih[i * wu + j]);
                        nr += 1;
                    };
                },
            }
            coreF64(qh, kh, cs, h, i, rs_buf[0..nr], sh[h], scale, &out);
            // the outputs' layout: [1, H, n, lat]
            const o = (h * n + i) * lat;
            for (out[0..lat], r.want[o..][0..lat], r.got[o..][0..lat]) |x, y, z| {
                gap_want = @max(gap_want, @abs(x - y));
                gap_got = @max(gap_got, @abs(x - z));
            }
        };
        std.debug.print("hy4f vattn mode={s} heads={d} rows={d} keys={d} slots={d} tf32={} differ={d}/{d} gap_f64_composed={e} gap_f64_fused={e} red_next_sink={d} red_mask_shift={d} red_sum_order={d}\n", .{ @tagName(cs.mode), cs.heads, cs.rows, cs.keys, if (cs.mode == .window) cs.win - 1 + cs.rows else cs.slots, gt.tf32Run(), differ, r.got.len, gap_want, gap_got, r.red[0], r.red[1], r.red[2] });
        const ok = differ == 0 and gap_got == gap_want and r.red[0] > 0 and r.red[1] > 0;
        if (!ok) failed = true;
        if (cs.hy4) order_moved[@intFromEnum(cs.mode)] += r.red[2];
    }
    // the reversed partial sums move words in each mode over Hy4's cases (a single case can round alike: with TF32 on,
    // window rows 1 and 2 and gathered rows 2 have moved 0 words)
    std.debug.print("hy4f vattn red_sum_order over Hy4's cases (tf32={}): window {d}, gathered {d}\n", .{ gt.tf32Run(), order_moved[0], order_moved[1] });
    try testing.expect(!failed);
    try testing.expect(order_moved[0] > 0 and order_moved[1] > 0);
}

// `Model.verify_idx` (`vattn.qprep`, `model.verifyLogits`) at Hy4's indexer (16 heads of 128 dims, the last 64 roped at
// theta 1e7, 4,373 group keys, positions past 17.5K) and the fixture's (2 heads of 8, 4 roped at 1e4), rows 1 to 6 and
// 8. Bar: the launch's q and head weights equal the composed ops' (`model.indexerQueryFrom`, `model.headWeights`) word
// for word, and so do the logits (`idx_sel.headSum` of the score matmul); the rope's gap to a float64 rope printed for
// both. Red: NeoX pairs and the position one row late move q.
test "hy4f gpu: vattn: the indexer query's rope, concat and head weights in one launch give the composed words at Hy4's and the fixture's shapes, rows 1 to 6 and 8, and so do the logits; red: NeoX pairs, a late position" {
    if (gt.skip()) return error.SkipZigTest;
    try gt.tf32Default("vattn idx");
    const idx_sel = @import("idx_sel.zig");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const Geo = struct { nh: c_int, hd: c_int, rope: c_int, theta: f32, pos: c_int, groups: c_int };
    const geos = [_]Geo{ .{ .nh = 16, .hd = 128, .rope = 64, .theta = 1e7, .pos = 17492, .groups = 4373 }, .{ .nh = 2, .hd = 8, .rope = 4, .theta = 1e4, .pos = 30, .groups = 7 } };
    var failed = false;
    for (geos) |ge| for ([_]c_int{ 1, 2, 3, 4, 5, 6, 8 }) |n| {
        var g = Graph.init(gpa, mlx.gpuStream());
        defer g.deinit();
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(ge.nh * ge.hd)));
        const qm = try gt.wave(&g, &.{ n, ge.nh * ge.hd }, 1.3, 0.7);
        const hwm = try gt.wave(&g, &.{ n, ge.nh }, 2.1, 0.4);
        const keys = try gt.wave(&g, &.{ ge.groups, ge.hd }, 0.9, 1.1);
        const qc = try model.indexerQueryFrom(&g, qm, ge.nh, ge.hd, ge.rope, ge.theta, ge.pos);
        const wc = try model.headWeights(&g, hwm, scale);
        const r0 = vattn.qprep_runs;
        const qp = (try vattn.qprep(&g, qm, hwm, scale, ge.pos, ge.nh, ge.hd, ge.rope, ge.theta, .none)) orelse return error.QprepDeclined;
        try testing.expectEqual(r0 + 1, vattn.qprep_runs);
        const w3 = try g.reshape(qp.w, &.{ ge.nh, n, 1 });
        const kt = try g.transpose(keys, &.{ 1, 0 });
        const lc = (try idx_sel.headSum(&g, try g.matmul(qc, kt), wc)) orelse return error.HeadSumDeclined;
        const l1 = (try idx_sel.headSum(&g, try g.matmul(qp.q, kt), w3)) orelse return error.HeadSumDeclined;
        const qch = try host(a, &g, qc);
        const qfh = try host(a, &g, qp.q);
        const dq = wordsDiffer(qch, qfh);
        const dw = wordsDiffer(try host(a, &g, wc), try host(a, &g, w3));
        const lch = try host(a, &g, lc);
        const d1 = wordsDiffer(lch, try host(a, &g, l1));
        var red: [2]usize = undefined;
        for ([_]vattn.QFault{ .neox, .pos_shift }, 0..) |f, k| {
            const r = (try vattn.qprep(&g, qm, hwm, scale, ge.pos, ge.nh, ge.hd, ge.rope, ge.theta, f)) orelse return error.QprepDeclined;
            red[k] = wordsDiffer(qfh, try host(a, &g, r.q));
        }
        // float64 rope of the rope dims: MLX's frequencies base^(-i / (rope / 2)), traditional pairs
        const qmh = try host(a, &g, qm);
        var gap_c: f64 = 0;
        var gap_f: f64 = 0;
        const nhu: usize = @intCast(ge.nh);
        const hdu: usize = @intCast(ge.hd);
        const ru: usize = @intCast(ge.rope);
        const nu: usize = @intCast(n);
        for (0..nhu) |h| for (0..nu) |i| for (0..ru / 2) |pi| {
            const src = i * nhu * hdu + h * hdu + (hdu - ru) + 2 * pi;
            const x1: f64 = qmh[src];
            const x2: f64 = qmh[src + 1];
            const ang = @as(f64, @floatFromInt(@as(usize, @intCast(ge.pos)) + i)) * std.math.pow(f64, ge.theta, -@as(f64, @floatFromInt(pi)) / @as(f64, @floatFromInt(ru / 2)));
            const want = [2]f64{ x1 * @cos(ang) - x2 * @sin(ang), x1 * @sin(ang) + x2 * @cos(ang) };
            const dst = (h * nu + i) * hdu + (hdu - ru) + 2 * pi;
            for (0..2) |k| {
                gap_c = @max(gap_c, @abs(want[k] - qch[dst + k]));
                gap_f = @max(gap_f, @abs(want[k] - qfh[dst + k]));
            }
        };
        std.debug.print("hy4f vidx heads={d} dim={d} rope={d} rows={d} groups={d} tf32={} q_differ={d}/{d} w_differ={d} logits_differ={d}/{d} rope_gap_f64_composed={e} rope_gap_f64_fused={e} red_neox={d} red_pos_shift={d}\n", .{ ge.nh, ge.hd, ge.rope, n, ge.groups, gt.tf32Run(), dq, qch.len, dw, d1, lch.len, gap_c, gap_f, red[0], red[1] });
        if (dq != 0 or dw != 0 or d1 != 0 or gap_c != gap_f or red[0] == 0 or red[1] == 0) failed = true;
    };
    try testing.expect(!failed);
}

// `Model.verify_gemm` (`vattn.gatherScores`, `vattn.gatherPv`, `model.gatherCoreSelOn`) at Hy4's indexed core (32 heads,
// 2048 gathered rows of 576 values, the latent 512; MLX's tiles bm 64 bn 128 bk 256 on Apple M5 Max, 128 GB: scores K 576 with a
// guarded remainder, PV all aligned) and the fixture's (2 heads, 12 rows of 12, latent 8: every guarded load), rows 2
// to 6 and 8. Where MLX's matmuls run its regular NAX GEMM (TF32 on, the tensor units: `vattn.gemmServes`), bar: the
// in-place scores equal MLX's `matmul(qn, take(rows)^T)` word for word, the in-place PV equals MLX's
// `matmul(probs, take(rows)[.., :lat])` on the same probabilities, and the whole core equals the composed core; red:
// every gathered row one lower moves words in every case, K summed in two halves (an order change only) over Hy4's
// cases. Elsewhere (TF32 off): the launch declines and the core is the composed one's words.
test "hy4f gpu: vattn: gemm: the gathered core's score and PV GEMMs on the cache rows in place give MLX's words at Hy4's and the fixture's shapes, rows 2 to 6 and 8; red: a wrong row, K in two halves" {
    if (gt.skip()) return error.SkipZigTest;
    try gt.tf32Default("vattn gemm");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const Geo = struct { heads: c_int, keys: c_int, dk: c_int, lat: c_int, slots: c_int, hy4: bool };
    const geos = [_]Geo{ .{ .heads = 32, .keys = 3000, .dk = 576, .lat = 512, .slots = 2048, .hy4 = true }, .{ .heads = 2, .keys = 40, .dk = 12, .lat = 8, .slots = 12, .hy4 = false } };
    var failed = false;
    var split_moved: usize = 0;
    var engaged_cases: usize = 0;
    for (geos) |ge| for ([_]c_int{ 2, 3, 4, 5, 6, 8 }) |n| {
        var g = Graph.init(gpa, mlx.gpuStream());
        defer g.deinit();
        const h = ge.heads;
        const t = ge.keys;
        const dk = ge.dk;
        const w = ge.slots;
        const scale: f32 = 1.0 / @sqrt(@as(f32, if (ge.hy4) 256 else 12));
        const keys = try gt.wave(&g, &.{ 1, 1, t, dk }, 1, 0.1);
        const q = try gt.wave(&g, &.{ 1, h, n, dk }, 0.3, 0.3);
        const sinks = try g.addScalar(try gt.wave(&g, &.{ 1, h, 1, 1 }, 1, 0.2), if (ge.hy4) @as(f32, 10) else @as(f32, 8.5));
        // the index rows as the core test's (sk_test's pattern): below the query, unused, past the query, the own group
        const nu: usize = @intCast(n);
        const wu: usize = @intCast(w);
        const q0: usize = @intCast(t - n);
        const idx_h = try a.alloc(i32, nu * wu);
        for (0..nu) |i| for (0..wu) |j| {
            const qr = q0 + i;
            const v: i64 = if (j >= wu - 4) @intCast((qr & ~@as(usize, 3)) + (j - (wu - 4))) else if (j % 97 == 5) -1 else if (j % 101 == 7) @intCast(qr + 1 + j % 5) else @intCast((j * 3 + i * 5) % (qr + 1));
            idx_h[i * wu + j] = @intCast(v);
        };
        const ix = try g.fromSlice(i32, idx_h, &.{ n, w });
        const qp = try g.reshape(try g.arange(@floatFromInt(t - n), @floatFromInt(t), 1, .int32), &.{ n, 1 });
        const valid = try g.call(mlx.mlx_logical_and, .{ try g.call(mlx.mlx_less_equal, .{ ix, qp }), try g.call(mlx.mlx_greater_equal, .{ ix, try g.scalar(0, .int32) }) });
        const safe = try g.maximum(try g.minimum(ix, try g.scalar(@floatFromInt(t - 1), .int32)), try g.scalar(0, .int32));
        const serves = vattn.gemmServes(n);
        // the composed core, and the option's
        const want = try host(a, &g, try model.gatherCore(&g, q, keys, ge.lat, sinks, safe, valid, scale));
        const r0 = vattn.gemm_runs;
        const got_core = (try model.gatherCoreSelOn(&g, q, keys, ge.lat, sinks, safe, valid, scale, .none, true, .none)) orelse return error.VattnDeclined;
        const got = try host(a, &g, got_core);
        const runs = vattn.gemm_runs - r0;
        const d_core = wordsDiffer(want, got);
        // MLX's two matmuls on the take copy, against the in-place GEMMs on the same inputs
        const k2 = try g.reshape(keys, &.{ t, dk });
        const q3 = try g.reshape(q, &.{ h, n, dk });
        const rows = try g.reshape(try g.take(k2, try g.reshape(safe, &.{n * w}), 0), &.{ n, w, dk });
        const raw_mlx = try g.matmul(try g.transpose(q3, &.{ 1, 0, 2 }), try g.transpose(rows, &.{ 0, 2, 1 }));
        const sm = (try vattn.probs(&g, raw_mlx, sinks, scale, h, n, .{ .sel = valid }, .none)) orelse return error.VattnDeclined;
        const pv_mlx = try g.matmul(try g.sliceAxis(sm, 2, 0, w), try g.sliceAxis(rows, 2, 0, ge.lat));
        var d_sc: usize = 0;
        var d_pv: usize = 0;
        var red_row: usize = 0;
        var red_split: usize = 0;
        if (serves) {
            engaged_cases += 1;
            const raw_g = (try vattn.gatherScores(&g, q3, k2, safe, .none)) orelse return error.VattnDeclined;
            const pv_g = (try vattn.gatherPv(&g, sm, k2, safe, ge.lat, .none)) orelse return error.VattnDeclined;
            const raw_h = try host(a, &g, raw_g);
            d_sc = wordsDiffer(try host(a, &g, raw_mlx), raw_h);
            d_pv = wordsDiffer(try host(a, &g, pv_mlx), try host(a, &g, pv_g));
            const rr = (try vattn.gatherScores(&g, q3, k2, safe, .row_shift)) orelse return error.VattnDeclined;
            red_row = wordsDiffer(raw_h, try host(a, &g, rr));
            const rs = (try vattn.gatherScores(&g, q3, k2, safe, .k_split)) orelse return error.VattnDeclined;
            red_split = wordsDiffer(raw_h, try host(a, &g, rs));
            if (ge.hy4) split_moved += red_split;
        }
        std.debug.print("hy4f vgemm heads={d} rows={d} keys={d} slots={d} dk={d} tf32={} serves={} gemm_launches={d} core_differ={d}/{d} scores_differ={d} pv_differ={d} red_row_shift={d} red_k_split={d}\n", .{ h, n, t, w, dk, gt.tf32Run(), serves, runs, d_core, want.len, d_sc, d_pv, red_row, red_split });
        const ok = d_core == 0 and (if (serves) runs == 2 and d_sc == 0 and d_pv == 0 and red_row > 0 else runs == 0);
        if (!ok) failed = true;
    };
    std.debug.print("hy4f vgemm engaged {d} of 12 cases (tf32={}); red_k_split over Hy4's engaged cases {d}\n", .{ engaged_cases, gt.tf32Run(), split_moved });
    try testing.expect(!failed);
    if (engaged_cases > 0) try testing.expect(split_moved > 0);
}

/// `model.gatherCoreSelOn` with its scores and PV on MLX's matmuls (no in-place GEMMs).
fn gatherCoreSel(g: *Graph, q: Array, keys: Array, lat: c_int, sinks: Array, idx: Array, valid: Array, scale: f32, fault: vattn.Fault) !?Array {
    return model.gatherCoreSelOn(g, q, keys, lat, sinks, idx, valid, scale, fault, false, .none);
}

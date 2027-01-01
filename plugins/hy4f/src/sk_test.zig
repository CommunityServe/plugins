//! The prompt attention kernel (`Model.sparse_sk`, `sparse_sk.zig`) on the Metal device. Its proofs run with TF32 on
//! (MLX's default and the served setting; `gpu-test-sk` sets MLX_ENABLE_TF32=1): there the kernel runs, at the composed
//! f32 cores' precision class. In `gpu-test`'s first run (TF32 off) the kernel is not available and the option must
//! leave the logits bit for bit.
//! (a) The kernel at Hy4's shapes against a float64 core on the host and against the composed f32 cores on the same
//!     rows (the gathered core for the indexer's rows, the folded core for the window and the causal prefix): its gap
//!     to float64 within twice theirs. Red checks: the sinks dropped, the index rows shifted by one, the window one
//!     wider each move it past ten times its distance from the composed core.
//! (b1) At Hy4's attention geometry on the proof's thresholds, against the float64 reference: the option's gap within
//!     twice the sparse route's (`Model.attn_sparse` alone); red checks: that route's planted faults (no sink, a window
//!     one wider, no own group).
//! (b2) A 2,608-token run at Hy4's attention geometry and thresholds (the real slot counts): the option against the
//!     sparse route, the max gap and the count of logits that differ, beside the gap between the sparse route and the
//!     base path, per row; the red check: a dropped sink moves the logits by more than twice the option.
//! (c) The served layout (`sparse_sk.Occ.served`: the QK loop 2 deep, 32-bit row offsets) against the base kernel
//!     (`.{}`) word for word at the served shapes; red checks on the served layout: the QK's last k step left out, the
//!     values read 4 columns over.
//! (d) The served layout through the model on (b2)'s run: the base kernel's logits word for word; red: the QK's last
//!     k step left out.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const gt = @import("gpu_tests.zig");
const model = @import("model.zig");
const sparse_sk = @import("sparse_sk.zig");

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

/// The float64 core of query `i` (view row `qrow`), head `h`: `q` `[H, n, 576]`, `keys` `[t, 576]` on the host, the
/// rows `rows` (each read once per listing), the sink logit `sink`; the latent output's 512 values into `out`.
fn coreF64(q: []const f32, keys: []const f32, n: usize, h: usize, i: usize, rows: []const usize, sink: f64, scale: f64, out: []f64) void {
    const qr = q[(h * n + i) * 576 ..][0..576];
    var mx: f64 = sink;
    var sc: [4096]f64 = undefined;
    for (rows, 0..) |r, j| {
        const kr = keys[r * 576 ..][0..576];
        var s: f64 = 0;
        for (qr, kr) |x, y| s += @as(f64, x) * y;
        sc[j] = s * scale;
        mx = @max(mx, sc[j]);
    }
    var den: f64 = @exp(sink - mx);
    @memset(out, 0);
    for (rows, 0..) |r, j| {
        const e = @exp(sc[j] - mx);
        den += e;
        const kr = keys[r * 576 ..][0..512];
        for (out, kr) |*o, y| o.* += e * y;
    }
    for (out) |*o| o.* /= den;
}

/// Per-row largest gaps of `x` against `y` (rows of `v`): the median, the 99th percentile and the largest, and the row.
const RowStats = struct { median: f64, p99: f64, max: f64, row: usize };

fn rowStats(a: std.mem.Allocator, x: []const f32, y: []const f32, v: usize) !RowStats {
    const n = x.len / v;
    const g = try a.alloc(f64, n);
    var at: usize = 0;
    for (g, 0..) |*r, i| {
        r.* = 0;
        for (x[i * v ..][0..v], y[i * v ..][0..v]) |u, w| r.* = @max(r.*, @abs(@as(f64, u) - w));
        if (r.* > g[at]) at = i;
    }
    const mx = g[at];
    std.mem.sort(f64, g, {}, std.sort.asc(f64));
    return .{ .median = g[n / 2], .p99 = g[@min(n - 1, n * 99 / 100)], .max = mx, .row = at };
}

const Case = struct { mode: sparse_sk.Mode, heads: c_int, keys: c_int, rows: c_int, slots: c_int };

/// The rows query `i` (view row `qr`) reads in `cs` (index rows from `idx`, -1 and rows past the query unused).
fn rowsOf(cs: Case, idx: []const i32, i: usize, qr: usize, buf: []usize) []usize {
    var n: usize = 0;
    const w: usize = @intCast(cs.slots);
    for (0..w) |j| {
        const r: i64 = switch (cs.mode) {
            .index => idx[i * w + j],
            .window => @as(i64, @intCast(qr)) - @as(i64, @intCast(w - 1)) + @as(i64, @intCast(j)),
            .causal => @intCast(j),
        };
        if (r < 0 or r > qr or r >= cs.keys) continue;
        buf[n] = @intCast(r);
        n += 1;
    }
    return buf[0..n];
}

// (a) Bar: at each shape the kernel's largest gap to the float64 core (over six query rows, every head) is within twice
// the composed f32 core's on the same rows (plus 1e-6 of the output's scale); each red check moves the kernel's output
// (over every row and head) by more than ten times the kernel's own largest distance from the composed core there.
test "hy4f gpu: sk: the kernel at Hy4's shapes (2048 indexer rows, the 512 window, the causal prefix) against float64 and the composed f32 cores, sinks included" {
    if (gt.skip()) return error.SkipZigTest;
    if (!sparse_sk.available()) {
        std.debug.print("hy4f gpu: sk: kernel not available here (tensor units {}, MLX_ENABLE_TF32 on {}): its proofs run in gpu-test-sk\n", .{ kit.blocks.linear.verify_qmm_nax.verifyQmmNaxAvailable(), gt.tf32Run() });
        return error.SkipZigTest;
    }
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const scale: f64 = 1.0 / 16.0;
    const cases = [_]Case{
        .{ .mode = .index, .heads = 32, .keys = 3000, .rows = 64, .slots = 2048 },
        .{ .mode = .window, .heads = 64, .keys = 1023, .rows = 64, .slots = 512 },
        .{ .mode = .window, .heads = 64, .keys = 1100, .rows = 1100, .slots = 512 },
        .{ .mode = .causal, .heads = 32, .keys = 1100, .rows = 1100, .slots = 2048 },
        // chunks that start past position 0 (the engine's 256-row checkpoint chunks): the causal prefix from row 23
        // and from row 1792 (its view at the threshold's 2048 keys), the window over a view shorter than 511 + rows
        .{ .mode = .causal, .heads = 32, .keys = 279, .rows = 256, .slots = 2048 },
        .{ .mode = .causal, .heads = 32, .keys = 2048, .rows = 256, .slots = 2048 },
        .{ .mode = .window, .heads = 64, .keys = 279, .rows = 256, .slots = 512 },
        .{ .mode = .index, .heads = 32, .keys = 2304, .rows = 256, .slots = 2048 },
    };
    for (cases) |cs| {
        var g = Graph.init(gpa, mlx.gpuStream());
        defer g.deinit();
        const h = cs.heads;
        const t = cs.keys;
        const n = cs.rows;
        const w = cs.slots;
        const keys = try gt.wave(&g, &.{ 1, 1, t, 576 }, 1, 0.1);
        const q = try gt.wave(&g, &.{ 1, h, n, 576 }, 0.3, 0.3);
        // sinks near the scores' log-sum (scores up to about +-5.4 over 512 or 2048 rows), so that dropping them shows
        const sinks = try g.addScalar(try gt.wave(&g, &.{ 1, h, 1, 1 }, 1, 0.2), if (cs.slots > 512) @as(f32, 10) else @as(f32, 8.5));
        const nu: usize = @intCast(n);
        const wu: usize = @intCast(w);
        const q0: usize = @intCast(t - n);
        // the index rows: a stride pattern below the query, unused slots (-1), rows past the query, then the own group
        const idx_h = try a.alloc(i32, if (cs.mode == .index) nu * wu else 1);
        if (cs.mode == .index) for (0..nu) |i| for (0..wu) |j| {
            const qr = q0 + i;
            const v: i64 = if (j >= wu - 4) @intCast((qr & ~@as(usize, 3)) + (j - (wu - 4))) else if (j % 97 == 5) -1 else if (j % 101 == 7) @intCast(qr + 1 + j % 5) else @intCast((j * 3 + i * 5) % (qr + 1));
            idx_h[i * wu + j] = @intCast(v);
        };
        const idx: ?Array = if (cs.mode == .index) try g.fromSlice(i32, idx_h, &.{ n, w }) else null;
        // the composed cores on the same rows (TF32 as served)
        const want = switch (cs.mode) {
            .index => blk: {
                const ix = idx.?;
                const qp = try g.reshape(try g.arange(@floatFromInt(t - n), @floatFromInt(t), 1, .int32), &.{ n, 1 });
                const valid = try g.call(mlx.mlx_logical_and, .{ try g.call(mlx.mlx_less_equal, .{ ix, qp }), try g.call(mlx.mlx_greater_equal, .{ ix, try g.scalar(0, .int32) }) });
                const safe = try g.maximum(try g.minimum(ix, try g.scalar(@floatFromInt(t - 1), .int32)), try g.scalar(0, .int32));
                break :blk try model.gatherCore(&g, q, keys, 512, sinks, safe, valid, @floatCast(scale));
            },
            .window, .causal => blk: {
                const kp = try g.reshape(try g.arange(0, @floatFromInt(t), 1, .int32), &.{ 1, t });
                const qp = try g.reshape(try g.arange(@floatFromInt(t - n), @floatFromInt(t), 1, .int32), &.{ n, 1 });
                var allowed = try g.call(mlx.mlx_less_equal, .{ kp, qp });
                if (cs.mode == .window) allowed = try g.call(mlx.mlx_logical_and, .{ allowed, try g.less(try g.sub(qp, kp), try g.scalar(@floatFromInt(w), .int32)) });
                break :blk try model.foldedCore(&g, q, keys, 512, sinks, allowed, @floatCast(scale));
            },
        };
        const sk1 = try g.reshape(sinks, &.{h});
        const got = (try sparse_sk.attend(&g, q, keys, cs.mode, idx, w, sk1, @floatCast(scale))) orelse return error.SkRefused;
        const red_sink = (try sparse_sk.attend(&g, q, keys, cs.mode, idx, w, try g.broadcast(try g.scalar(-1e30, .float32), &.{h}), @floatCast(scale))) orelse return error.SkRefused;
        const red_rows = switch (cs.mode) {
            .index => (try sparse_sk.attend(&g, q, keys, cs.mode, try g.add(idx.?, try g.scalar(1, .int32)), w, sk1, @floatCast(scale))) orelse return error.SkRefused,
            .window => (try sparse_sk.attend(&g, q, keys, cs.mode, null, w + 1, sk1, @floatCast(scale))) orelse return error.SkRefused,
            .causal => null,
        };
        const qh = try host(a, &g, q);
        const kh = try host(a, &g, keys);
        const sh = try host(a, &g, sinks);
        const gh = try host(a, &g, got);
        const wh = try host(a, &g, want);
        // the red checks move the kernel's output (over every row and head)
        const d_rsink = try gt.maxDiff(&g, red_sink, got);
        const d_rrows: f32 = if (red_rows) |rr| try gt.maxDiff(&g, rr, got) else 0;
        var mag: f64 = 0;
        for (wh) |x| mag = @max(mag, @abs(x));
        // the float64 core on six rows spread over the block (the first, the last and four between), every head
        var d_got: f64 = 0;
        var d_want: f64 = 0;
        const rbuf = try a.alloc(usize, wu);
        const ref = try a.alloc(f64, 512);
        for (0..6) |k| {
            const i = k * (nu - 1) / 5;
            const rows = rowsOf(cs, idx_h, i, q0 + i, rbuf);
            for (0..@intCast(h)) |hd| {
                coreF64(qh, kh, nu, hd, i, rows, sh[hd], scale, ref);
                const at = (hd * nu + i) * 512;
                for (ref, 0..) |r, e| {
                    d_got = @max(d_got, @abs(gh[at + e] - r));
                    d_want = @max(d_want, @abs(wh[at + e] - r));
                }
            }
        }
        var d_gw: f64 = 0;
        var differ: usize = 0;
        for (gh, wh) |x, y| {
            d_gw = @max(d_gw, @abs(@as(f64, x) - y));
            differ += @intFromBool(x != y);
        }
        const bar = 2 * d_want + 1e-6 * mag;
        // the red checks' bar: ten times the kernel's own distance from the composed core over every row and head
        const noise = @max(d_gw, 1e-6 * mag);
        std.debug.print("hy4f sk kernel mode={s} heads={d} keys={d} rows={d} slots={d} |out|={d:.4} vs_f64: sk={e} composed={e} (bar {e}); sk_vs_composed max={e} differ={d}/{d}; red (must pass {e}): sinks_dropped={e} rows={e}\n", .{ @tagName(cs.mode), h, t, n, w, mag, d_got, d_want, bar, d_gw, differ, gh.len, 10 * noise, d_rsink, d_rrows });
        try testing.expect(d_got <= bar);
        try testing.expect(d_rsink > 10 * noise);
        // (a window one wider reads one more row only where a query sits 512 rows into the view)
        if (red_rows != null and !(cs.mode == .window and cs.keys <= cs.slots)) try testing.expect(d_rrows > 10 * noise);
    }
}

// (b1) Bar, at Hy4's attention geometry (32 / 64 heads, the 512 latent, 192 + 64 qk) on the proof's thresholds (12
// indexed keys, a window of 6), where the float64 reference runs: whole prompt, token-by-token decode and two chunks
// (9 rows: the window and the causal prefix; then 21: the indexer's rows). Where the kernel runs, the option's largest
// gap to the reference is within twice the sparse route's (both TF32 as served; plus 1e-6 of the logits' scale), the
// logits move (engaged), and each planted fault in the option's route (no sink, a window one wider, no own group)
// moves them past ten times that bar. Where it does not run: bit for bit.
test "hy4f gpu: sk: at Hy4's attention geometry the prompt kernel sits as close to the float64 reference as the sparse route; its planted faults fail" {
    if (gt.skip()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const p = try gt.Proof.initWith(try gt.proofJson(a, &gt.hy4_attention));
    defer p.deinit();
    const m = &gt.loaded(p).m;
    defer m.sparse_sk = false;
    gt.setSparse(p, true, 4, .none);
    const sp = try gt.runAll(p);
    m.sparse_sk = true;
    const got = try gt.runAll(p);
    var differ: usize = 0;
    for ([_][2][]f32{ .{ got.whole, sp.whole }, .{ got.decode, sp.decode }, .{ got.chunks, sp.chunks } }) |pr| for (pr[0], pr[1]) |x, y| {
        differ += @intFromBool(x != y);
    };
    if (!sparse_sk.available()) {
        std.debug.print("hy4f sk ref available=false differ={d} (the f32 MLX route, bit for bit)\n", .{differ});
        try testing.expectEqual(@as(usize, 0), differ);
        return;
    }
    var mag: f64 = 0;
    for (sp.whole) |x| mag = @max(mag, @abs(x));
    const gs = @max(p.gap(sp.whole, 0), @max(p.gap(sp.decode, 0), p.gap(sp.chunks, 0)));
    const gk = @max(p.gap(got.whole, 0), @max(p.gap(got.decode, 0), p.gap(got.chunks, 0)));
    const bar = 2 * gs + 1e-6 * @max(1.0, mag);
    std.debug.print("hy4f sk ref available=true |logit|={d:.3} vs_f64: sparse whole {e} decode {e} chunks {e}; sk whole {e} decode {e} chunks {e} (bar {e}); sk_vs_sparse whole {e} chunks {e} decode {e}, differ={d}\n", .{ mag, p.gap(sp.whole, 0), p.gap(sp.decode, 0), p.gap(sp.chunks, 0), p.gap(got.whole, 0), p.gap(got.decode, 0), p.gap(got.chunks, 0), bar, gt.spread(got.whole, sp.whole), gt.spread(got.chunks, sp.chunks), gt.spread(got.decode, sp.decode), differ });
    try testing.expect(differ > 0);
    try testing.expect(gk <= bar);
    // the engine's schedule: a short forward (3 rows: the decode path), then chunks that start past position 0 (9 rows
    // at 3: the causal prefix and the window from a non-zero start; 18 rows at 12: the indexer's rows)
    gt.setSparse(p, true, 4, .none);
    m.sparse_sk = false;
    const ss = try schedRun(p);
    m.sparse_sk = true;
    const sg = try schedRun(p);
    const gss = p.gap(ss, 0);
    const gsk = p.gap(sg, 0);
    std.debug.print("hy4f sk ref schedule 3+9+18: vs_f64 sparse {e} sk {e} (bar {e}); sk_vs_sparse {e}\n", .{ gss, gsk, 2 * gss + 1e-6 * @max(1.0, mag), gt.spread(sg, ss) });
    try testing.expect(gsk <= 2 * gss + 1e-6 * @max(1.0, mag));
    for ([_]model.SparseFault{ .no_sink, .window_plus_one, .no_own_group }) |f| {
        gt.setSparse(p, true, 4, f);
        const r = try gt.runAll(p);
        const rg = @max(p.gap(r.whole, 0), p.gap(r.chunks, 0));
        std.debug.print("hy4f sk ref fault={s}: prompt gap {e} (must pass {e})\n", .{ @tagName(f), rg, 10 * bar });
        try testing.expect(rg > 10 * bar);
    }
    gt.setSparse(p, true, 4, .none);
}

/// The proof prompt's logits (every row, in position order) on the engine's schedule: 3 rows, then 9 at 3, then 18.
fn schedRun(p: *gt.Proof) ![]f32 {
    const reference = @import("reference.zig");
    const toks = reference.proof_tokens;
    var cache: gt.Dense = .{};
    defer cache.deinit();
    var rows: std.ArrayList(f32) = .empty;
    const a = p.arena.allocator();
    for ([_][2]usize{ .{ 0, 3 }, .{ 3, 12 }, .{ 12, toks.len } }) |c| try rows.appendSlice(a, try p.forward(&cache, toks[c[0]..c[1]], @intCast(c[0])));
    return rows.items;
}

// The prompt kernel's route has one owner (`sparse_sk.serves`): the bill's facts (plugin.zig `serveOf`, which the
// working set reads) and the forward (`model.attendSparse`) take the same answer from it. At Hy4's attention geometry,
// with the kernel's options on and off, the forward launches the kernel exactly where the bill prices its route. This
// process's device and TF32 setting give the answer (TF32 off: neither; on, on an M5: both).
test "hy4f gpu: sk serve: the bill's prompt-kernel route is the forward's, with the options on and off" {
    if (gt.skip()) return error.SkipZigTest;
    const plugin = @import("../plugin.zig");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const p = try gt.Proof.initWith(try gt.proofJson(a, &gt.hy4_attention));
    defer p.deinit();
    const m = &gt.loaded(p).m;
    defer {
        m.sparse_sk = false;
        gt.setSparse(p, false, 256, .none);
    }
    for ([_]bool{ false, true }) |sk| {
        gt.setSparse(p, true, 4, .none);
        m.sparse_sk = sk;
        var c = m.cfg;
        c.opts.attn_sparse = m.attn_sparse;
        c.opts.sparse_sk = m.sparse_sk;
        const sv = plugin.serveOf(&c);
        const before = sparse_sk.launches;
        _ = try gt.runAll(p);
        const launched = sparse_sk.launches - before;
        std.debug.print("hy4f gpu: sk serve: options {any}: the bill prices the kernel at the indexed layers {any}, the sliding {any}; the forward launched it {d} times (TF32 {any})\n", .{ sk, sv.sk_indexed, sv.sk_sliding, launched, sparse_sk.tf32() });
        try testing.expectEqual(sv.sk_indexed or sv.sk_sliding, launched > 0);
        try testing.expectEqual(sv.sk_indexed, sv.sk_sliding);
        if (!sk) try testing.expect(!sv.sk_indexed);
    }
}

// (b2) The real slot counts end to end (2048 indexer rows, the 512 window, the 2048-slot causal prefix) on a
// 2,608-token run at Hy4's attention geometry and thresholds, against the sparse route. Bar where the kernel runs:
// engaged, and a dropped sink moves chunk 1 by more than twice the option's gap there. This random-weight geometry
// amplifies attention-core rounding by orders of magnitude into the logits (the composed route's own two f32 forms,
// the sparse route against the base path, already differ by ~1e-2 there), so the option's logit gaps are reported per
// row (median, 99th percentile, largest, beside those two forms'), and the class bars are (a)'s and (b1)'s against
// float64. Past the threshold the indexer's discrete top-k turns rounding into other picks at near-ties, as for the
// sparse route against the base path. Where the kernel does not run: bit for bit.
test "hy4f gpu: sk: the prompt kernel on a 2,608-token run at Hy4's attention geometry against the sparse route" {
    if (gt.skip()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = 2600;
    const toks = try gt.randomTokens(a, prompt + 8);
    const p = try gt.Proof.initRun(try gt.proofJson(a, &(gt.hy4_thresholds ++ gt.hy4_attention)), toks, false);
    defer p.deinit();
    const m = &gt.loaded(p).m;
    defer m.sparse_sk = false;
    gt.setSparse(p, true, 256, .none);
    const sparse = try gt.longRun(p, a, toks, prompt);
    m.sparse_sk = true;
    const got = try gt.longRun(p, a, toks, prompt);
    const v: usize = m.cfg.vocab_size;
    const n = prompt * v;
    const chunk1_end = 1000 * v;
    var differ: usize = 0;
    for (got, sparse) |x, y| differ += @intFromBool(x != y);
    if (!sparse_sk.available()) {
        std.debug.print("hy4f sk run available=false differ={d}/{d} (the f32 MLX route, bit for bit)\n", .{ differ, got.len });
        try testing.expectEqual(@as(usize, 0), differ);
        return;
    }
    m.sparse_sk = false;
    gt.setSparse(p, false, 256, .none);
    const base = try gt.longRun(p, a, toks, prompt);
    gt.setSparse(p, true, 256, .no_sink);
    m.sparse_sk = true;
    const red = try gt.longRun(p, a, toks, prompt);
    gt.setSparse(p, true, 256, .none);
    var mag: f64 = 0;
    for (sparse) |x| mag = @max(mag, @abs(x));
    const sk1 = gt.spread(got[0..chunk1_end], sparse[0..chunk1_end]);
    const own1 = gt.spread(sparse[0..chunk1_end], base[0..chunk1_end]);
    const red1 = gt.spread(red[0..chunk1_end], sparse[0..chunk1_end]);
    var d1: usize = 0;
    for (got[0..chunk1_end], sparse[0..chunk1_end]) |x, y| d1 += @intFromBool(x != y);
    const rs = try rowStats(a, got[0..chunk1_end], sparse[0..chunk1_end], v);
    const ro = try rowStats(a, sparse[0..chunk1_end], base[0..chunk1_end], v);
    const rs2 = try rowStats(a, got[chunk1_end..n], sparse[chunk1_end..n], v);
    const ro2 = try rowStats(a, sparse[chunk1_end..n], base[chunk1_end..n], v);
    std.debug.print("hy4f sk rows chunk1 sk_vs_sparse median {e} p99 {e} max {e} (row {d}); sparse_vs_base median {e} p99 {e} max {e} (row {d}); chunk2 sk_vs_sparse median {e} p99 {e} max {e}; sparse_vs_base median {e} p99 {e} max {e}\n", .{ rs.median, rs.p99, rs.max, rs.row, ro.median, ro.p99, ro.max, ro.row, rs2.median, rs2.p99, rs2.max, ro2.median, ro2.p99, ro2.max });
    std.debug.print("hy4f sk run available=true |logit|={d:.3} chunk1 (window+causal): sk_vs_sparse={e} differ={d}/{d}, sparse_vs_base={e}; chunk2 (index+window): sk_vs_sparse={e} sparse_vs_base={e}; decode: sk_vs_sparse={e}; all differ={d}/{d}; red no_sink chunk1={e}\n", .{ mag, sk1, d1, chunk1_end, own1, gt.spread(got[chunk1_end..n], sparse[chunk1_end..n]), gt.spread(sparse[chunk1_end..n], base[chunk1_end..n]), gt.spread(got[n..], sparse[n..]), differ, got.len, red1 });
    try testing.expect(sk1 > 0);
    try testing.expect(red1 > 2 * sk1);
}

/// How many elements of `a` and `b` differ bit for bit, and the largest |a - b|, reduced on the GPU.
/// copied_from: plugins/hy4f/src/kvb_mix_test.zig `bits`
fn bits(g: *Graph, a: Array, b: Array) !struct { differ: usize, n: usize, max: f64 } {
    var t = g.scope();
    defer t.deinit();
    const ua = try t.call(mlx.mlx_view, .{ try t.contiguous(a), @as(ops.Dtype, .uint32) });
    const ub = try t.call(mlx.mlx_view, .{ try t.contiguous(b), @as(ops.Dtype, .uint32) });
    const same = try t.call(mlx.mlx_sum, .{ try t.astype(try t.equal(ua, ub), .int32), false });
    const mx = try t.call(mlx.mlx_max, .{ try t.abs(try t.sub(a, b)), false });
    try ops.evalMany(&.{ same, mx });
    var s: i32 = 0;
    var m: f32 = 0;
    try mlx.check(mlx.mlx_array_item_int32(&s, same));
    try mlx.check(mlx.mlx_array_item_float32(&m, mx));
    const n = mlx.mlx_array_size(a);
    return .{ .differ = n - @as(usize, @intCast(s)), .n = n, .max = m };
}

// (c) The served layout (`sparse_sk.Occ.served`: the QK loop unrolled 2 deep, 32-bit row offsets) at the served
// shapes: the indexer's 2048 rows (32 heads) and the 512 window (64 heads) at a 3,584-row and a 3,125-row prompt chunk
// and the 31-row tail, deep in the prompt (2,304 rows before an indexed chunk, a full ring before a sliding one), and
// the causal prefix below the threshold (2,048 keys at 31 and 2,048 rows). Bar: its output is the base kernel's
// (`attend`, `.{}`) word for word. Red checks on the served layout, each must move words: the QK's last k step left
// out, the values read 4 columns over. TF32 asserted for the process; where the kernel does not run, the proof is not
// run.
test "hy4f gpu: sk skw: the served layout gives the base kernel's words at 3584, 3125 and 31 rows (indexer rows, the window, the causal prefix); planted faults move words" {
    if (gt.skip()) return error.SkipZigTest;
    try gt.tf32Default("sk skw: the served layout");
    if (!sparse_sk.available()) {
        std.debug.print("hy4f gpu: sk skw: kernel not available here (tensor units {}, MLX_ENABLE_TF32 on {}): not run\n", .{ kit.blocks.linear.verify_qmm_nax.verifyQmmNaxAvailable(), gt.tf32Run() });
        return error.SkipZigTest;
    }
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const scale: f32 = 1.0 / 16.0;
    const cases = [_]Case{
        .{ .mode = .index, .heads = 32, .keys = 3584 + 2304, .rows = 3584, .slots = 2048 },
        .{ .mode = .index, .heads = 32, .keys = 3125 + 2304, .rows = 3125, .slots = 2048 },
        .{ .mode = .index, .heads = 32, .keys = 31 + 2304, .rows = 31, .slots = 2048 },
        .{ .mode = .window, .heads = 64, .keys = 3584 + 511, .rows = 3584, .slots = 512 },
        .{ .mode = .window, .heads = 64, .keys = 3125 + 511, .rows = 3125, .slots = 512 },
        .{ .mode = .window, .heads = 64, .keys = 31 + 511, .rows = 31, .slots = 512 },
        .{ .mode = .causal, .heads = 32, .keys = 2048, .rows = 31, .slots = 2048 },
        .{ .mode = .causal, .heads = 32, .keys = 2048, .rows = 2048, .slots = 2048 },
    };
    const served = sparse_sk.Occ.served;
    var nb: [32]u8 = undefined;
    const name = served.name(&nb);
    var total: usize = 0;
    var words: usize = 0;
    for (cases) |cs| {
        var g = Graph.init(gpa, mlx.gpuStream());
        defer g.deinit();
        const h = cs.heads;
        const t = cs.keys;
        const n = cs.rows;
        const w = cs.slots;
        const keys = try gt.wave(&g, &.{ 1, 1, t, 576 }, 1, 0.1);
        const q = try gt.wave(&g, &.{ 1, h, n, 576 }, 0.3, 0.3);
        const sk1 = try g.reshape(try g.addScalar(try gt.wave(&g, &.{ 1, h, 1, 1 }, 1, 0.2), if (w > 512) @as(f32, 10) else @as(f32, 8.5)), &.{h});
        const nu: usize = @intCast(n);
        const wu: usize = @intCast(w);
        const q0: usize = @intCast(t - n);
        // (a)'s index rows: a stride pattern below the query, unused slots (-1), rows past the query, the own group
        const idx: ?Array = if (cs.mode == .index) blk: {
            const idx_h = try a.alloc(i32, nu * wu);
            for (0..nu) |i| for (0..wu) |j| {
                const qr = q0 + i;
                const v: i64 = if (j >= wu - 4) @intCast((qr & ~@as(usize, 3)) + (j - (wu - 4))) else if (j % 97 == 5) -1 else if (j % 101 == 7) @intCast(qr + 1 + j % 5) else @intCast((j * 3 + i * 5) % (qr + 1));
                idx_h[i * wu + j] = @intCast(v);
            };
            break :blk try g.fromSlice(i32, idx_h, &.{ n, w });
        } else null;
        const base = (try sparse_sk.attend(&g, q, keys, cs.mode, idx, w, sk1, scale)) orelse return error.SkRefused;
        try ops.eval(base);
        const differ = blk: {
            var v = g.scope();
            defer v.deinit();
            const got = (try sparse_sk.attendOcc(&v, q, keys, cs.mode, idx, w, sk1, scale, served, .none)) orelse return error.SkRefused;
            const d = try bits(&v, got, base);
            std.debug.print("hy4f sk layout words mode={s} heads={d} rows={d} keys={d} slots={d} layout={s}: {d} of {d} words differ from the base kernel (max {e})\n", .{ @tagName(cs.mode), h, n, t, w, name, d.differ, d.n, d.max });
            words += d.n;
            break :blk d.differ;
        };
        total += differ;
        for ([_]sparse_sk.OccFault{ .qk_step, .pv_cols }) |f| {
            var v = g.scope();
            defer v.deinit();
            const got = (try sparse_sk.attendOcc(&v, q, keys, cs.mode, idx, w, sk1, scale, served, f)) orelse return error.SkRefused;
            const d = try bits(&v, got, base);
            std.debug.print("hy4f sk layout red mode={s} rows={d} layout={s} fault={s}: {d} of {d} words moved (must be > 0)\n", .{ @tagName(cs.mode), n, name, @tagName(f), d.differ, d.n });
            try testing.expect(d.differ > 0);
        }
    }
    std.debug.print("hy4f sk layout words all cases: {d} differing words of {d}\n", .{ total, words });
    try testing.expectEqual(@as(usize, 0), total);
}

// (d) The served layout through the model: the 2,608-token run of (b2) (the real slot counts: the indexer's 2048 rows,
// the 512 window, the causal prefix; prompt chunks, then decode) with the sparse route and the prompt kernel on, the
// served layout against the base kernel. Bar: every logit word for word. Red check: the served layout with the QK's last
// k step left out moves the logits. TF32 asserted for the process; where the kernel does not run, not run.
test "hy4f gpu: sk skw: the served layout through the model on a 2,608-token run gives the base kernel's logits word for word; a planted fault moves them" {
    if (gt.skip()) return error.SkipZigTest;
    try gt.tf32Default("sk skw: the served layout through the model");
    if (!sparse_sk.available()) {
        std.debug.print("hy4f gpu: sk skw: the served layout through the model: kernel not available here (MLX_ENABLE_TF32 on {}): not run\n", .{gt.tf32Run()});
        return error.SkipZigTest;
    }
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = 2600;
    const toks = try gt.randomTokens(a, prompt + 8);
    const p = try gt.Proof.initRun(try gt.proofJson(a, &(gt.hy4_thresholds ++ gt.hy4_attention)), toks, false);
    defer p.deinit();
    const m = &gt.loaded(p).m;
    const saved_occ = m.sk_occ;
    defer {
        m.sparse_sk = false;
        m.sk_occ = saved_occ;
        m.sk_occ_fault = .none;
    }
    gt.setSparse(p, true, 256, .none);
    m.sparse_sk = true;
    m.sk_occ = .{};
    const base = try gt.longRun(p, a, toks, prompt);
    m.sk_occ = sparse_sk.Occ.served;
    const got = try gt.longRun(p, a, toks, prompt);
    var differ: usize = 0;
    for (got, base) |x, y| differ += @intFromBool(@as(u32, @bitCast(x)) != @as(u32, @bitCast(y)));
    var nb: [32]u8 = undefined;
    const name = m.sk_occ.name(&nb);
    std.debug.print("hy4f sk layout run layout={s}: {d} of {d} logit words differ from the base kernel's\n", .{ name, differ, got.len });
    try testing.expectEqual(@as(usize, 0), differ);
    m.sk_occ_fault = .qk_step;
    const red = try gt.longRun(p, a, toks, prompt);
    m.sk_occ_fault = .none;
    var moved: usize = 0;
    for (red, base) |x, y| moved += @intFromBool(@as(u32, @bitCast(x)) != @as(u32, @bitCast(y)));
    std.debug.print("hy4f sk layout run red layout={s} fault=qk_step: {d} of {d} logit words moved (must be > 0)\n", .{ name, moved, red.len });
    try testing.expect(moved > 0);
}

test "hy4f gpu: sk: dense KV precision matches widening the same rounded rows" {
    if (gt.skip() or !sparse_sk.available()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var g = Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    const a = arena.allocator();
    const q = try gt.wave(&g, &.{ 1, 32, 9, 576 }, 0.3, 0.3);
    const k = try gt.wave(&g, &.{ 1, 1, 256, 576 }, 1, 0.1);
    const sinks = try gt.wave(&g, &.{32}, 1, 0.2);
    const idx = try g.broadcast(try g.arange(0, 256, 1, .int32), &.{ 9, 256 });
    for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt| {
        const small = try g.astype(k, dt);
        const wide = try g.astype(small, .float32);
        const va = @import("vattn.zig");
        const q3 = try g.reshape(try g.sliceAxis(q, 2, 0, 8), &.{ 32, 8, 576 });
        const pick8 = try g.sliceAxis(idx, 0, 0, 8);
        const sm = try gt.wave(&g, &.{ 8, 32, 257 }, 0.2, 0.1);
        const k2 = try g.reshape(small, &.{ 256, 576 });
        const w2 = try g.reshape(wide, &.{ 256, 576 });
        const score = (try va.gatherScores(&g, q3, k2, pick8, .none)) orelse return error.DenseCacheRefused;
        const wide_score = (try va.gatherScores(&g, q3, w2, pick8, .none)) orelse return error.WideCacheRefused;
        try testing.expectEqualSlices(f32, try host(a, &g, wide_score), try host(a, &g, score));
        const pv = (try va.gatherPv(&g, sm, k2, pick8, 512, .none)) orelse return error.DenseCacheRefused;
        const wide_pv = (try va.gatherPv(&g, sm, w2, pick8, 512, .none)) orelse return error.WideCacheRefused;
        try testing.expectEqualSlices(f32, try host(a, &g, wide_pv), try host(a, &g, pv));
        for ([_]sparse_sk.Mode{ .window, .causal, .index }) |mode| {
            const pick: ?Array = if (mode == .index) idx else null;
            const expected = (try sparse_sk.attend(&g, q, wide, mode, pick, 256, sinks, 1.0 / 16.0)) orelse return error.WideCacheRefused;
            const want = try host(a, &g, expected);
            for ([_]sparse_sk.Occ{ .{}, .served }) |occ| {
                const actual = (try sparse_sk.attendOcc(&g, q, small, mode, pick, 256, sinks, 1.0 / 16.0, occ, .none)) orelse return error.DenseCacheRefused;
                try testing.expectEqualSlices(f32, want, try host(a, &g, actual));
            }
        }
    }
}

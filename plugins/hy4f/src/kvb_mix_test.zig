//! The kv_b kernels' proofs (`kvb_mix.zig`: `Model.kvb_mix`, `Model.kvb_pf`, `Config.kvb_tile`, `Config.kvb_occ`) on
//! the Metal device (`gpu-test` runs them twice: TF32 off, then on as the engine serves).
//! 1. At Hy4's sizes (32 heads on an indexed layer, 64 on a sliding one; kv_b fp16 [H x 448, 512] split as the loader
//!    splits it): the absorb (the query's strided nope slice [rows, 192] x [192, 512]) and the un-absorb (a latent
//!    [rows, 512] x [512, 256]) at decode and verify widths 1..16 and prompt chunks of 17 to 8192 rows give the
//!    option-off path's values (MLX's f32 matmul on the f32 cast) bit for bit, and lie within a float64 bound
//!    (f32: K x 2^-23, TF32: 2^-10, of sum |x w|) on sampled rows, as the option-off path does; past 16 rows the
//!    absorb's one-launch query (`absorbCat`) equals the option-off concat of the product and the roped part.
//! 2. Red checks at those sizes: the weight's head stride one row short and kv_b's k and v halves swapped (both past
//!    the float64 bound), fp16 accumulation (bits move; its float64 error over four times the option-off path's). The
//!    one-row kernel's product-sum written as fma() is reported against MLX's bits (the comparator's resolution); the
//!    query's roped part taken from the next row (`absorbCat`).
//! 3. The forward on the proof packs with kv_b rounded to fp16 (the pack's dtype): the logits with each option on equal
//!    it off bit for bit over a whole prompt, chunks, decode, verify windows of 2 to 16 rows and a rolled-back verify,
//!    alone and with the served selection's options (`Set.selection`: the indexer cache, the prompt pass's reuse,
//!    cadence and router kit, the selection kernels, the fused hyper-connections), with the sparse route too
//!    (`Set.sparse`), and with the prompt kernel, the host-paced selection and the one-pass hyper-connections too
//!    (`Set.sk`; also at Hy4's attention geometry, `Set.sk_hy4`, where the prompt kernel runs with TF32 on); within
//!    the float64 bar with TF32 off. Red: the head stride.
//! 4. The tile kernel (`Config.kvb_tile`) at Hy4's sizes (32 and 64 heads; rows 17 to 3,584, aligned and not to its
//!    blocks): its absorb, its one-launch query (the roped part contiguous and at the query's strides) and its
//!    un-absorb give `kvb_nax`'s and `kvb_cat`'s words, 0 of them differing, with TF32 on (where it runs; off it is not
//!    taken). Red at those sizes, in the branches they run (whole and partial blocks): the head stride, the first two
//!    K slabs swapped (a pure reorder, inside the float64 bound), fp16 accumulation, the roped part from the next row
//!    and at a row stride one short. The forward (3.) with the tile kernel too.
//! 6. HY4F_PF_KVB_HALF (kvbhalf; NOT EXACT): the tile kernel on fp16 operands within the TF32 float64 bound at Hy4's
//!    sizes, the head stride past it.
//! 5. The tile kernel's 32-bit offset form (`Config.kvb_occ`; kvbocc): at Hy4's sizes the un-absorb in it gives the
//!    base tile kernel's words, 0 differing, the staged rows one row over moving them; and through the forward of (3.)
//!    at Hy4's attention geometry it gives the option-off logits word for word, the staged rows one row over moving
//!    them with the option on only. TF32 on (the tile kernel's only mode).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const quant_abi = kit.abi.quant;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const config = @import("../config.zig");
const plugin = @import("../plugin.zig");
const reference = @import("reference.zig");
const gt = @import("gpu_tests.zig");
const hc_mod = @import("hc.zig");
const pf_test = @import("pf_test.zig");
const pf_reuse = @import("pf_reuse.zig");
const kvb_mix = @import("kvb_mix.zig");

const testing = std.testing;
const gpa = std.heap.c_allocator;
const Array = ops.Array;
const Graph = ops.Graph;
const Dtype = ops.Dtype;

test "hy4f gpu: kvbmix kvb16: target BF16 weights match the widened MLX matmul at decode, verify and prompt widths" {
    if (gt.skip()) return error.SkipZigTest;
    const use_tf32 = try tf32();
    var g = Graph.init(gpa, stream());
    defer g.deinit();
    for ([_]c_int{ 32, 64 }) |heads| {
        for ([_][2]c_int{ .{ 192, 512 }, .{ 512, 256 } }) |shape| {
            const w = try g.astype(try randn(&g, &.{ 1, heads, shape[0], shape[1] }, 0.03, 20270101), .bfloat16);
            const widened = try g.astype(w, .float32);
            for ([_]c_int{ 1, 2, 3, 8, 17, 42, 128, 129 }) |rows| {
                if (rows != 1 and !use_tf32) continue;
                const x = try randn(&g, &.{ 1, heads, rows, shape[0] }, 0.5, 20270101);
                const expected = try g.matmul(x, widened);
                const sw: kvb_mix.Switches = .{ .mix = true, .pf = true, .tile = true, .tile_occ = true, .bf16 = true };
                if (rows > kvb_mix.verify_max_rows and shape[0] == 192) {
                    const pe = try randn(&g, &.{ 1, heads, rows, 64 }, 0.5, 41021);
                    const cat = (try kvb_mix.absorbCat(&g, x, w, pe, sw)) orelse return error.Bf16KvBCatDeclined;
                    const diff = try bits(&g, try g.concat(&.{ expected, pe }, 3), cat);
                    try testing.expectEqual(@as(usize, 0), diff.differ);
                }
                const actual = (try kvb_mix.matmul(&g, x, w, sw)) orelse return error.Bf16KvBKernelDeclined;
                const delta = try bits(&g, expected, actual);
                std.debug.print("hy4f gpu: BF16 kv_b heads={d} rows={d} {d}x{d}: {d}/{d} differing, max {e}\n", .{
                    heads, rows, shape[0], shape[1], delta.differ, delta.n, delta.max,
                });
                try testing.expectEqual(@as(usize, 0), delta.differ);
            }
        }
    }
}

/// TF32 as this process runs it (`gt.tf32Run`): off unless the run set it.
fn tf32() !bool {
    try gt.tf32Default("kvbmix");
    return gt.tf32Run();
}

fn modeName(on: bool) []const u8 {
    return if (on) "on" else "off";
}

fn stream() ops.Stream {
    return mlx.gpuStream();
}

fn randn(g: *Graph, sh: []const c_int, scale: f32, seed: u64) !Array {
    const key = try g.call(mlx.mlx_random_key, .{seed});
    const x = try g.call(mlx.mlx_random_normal, .{ sh.ptr, sh.len, @as(Dtype, .float32), @as(f32, 0), scale, key });
    try ops.eval(x);
    return x;
}

fn readF32(a: std.mem.Allocator, g: *Graph, x: Array) ![]f32 {
    const y = try g.contiguous(try g.astype(x, .float32));
    try ops.eval(y);
    return a.dupe(f32, (mlx.mlx_array_data_float32(y) orelse return error.NoData)[0..mlx.mlx_array_size(y)]);
}

const Bits = struct { differ: usize, n: usize, max: f64 };

/// How many elements of `a` and `b` differ bit for bit, and the largest |a - b|, reduced on the GPU.
fn bits(g: *Graph, a: Array, b: Array) !Bits {
    var t = g.scope();
    defer t.deinit();
    const ua = try t.call(mlx.mlx_view, .{ try t.contiguous(a), @as(Dtype, .uint32) });
    const ub = try t.call(mlx.mlx_view, .{ try t.contiguous(b), @as(Dtype, .uint32) });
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

// ── Hy4's sizes ──

const lat: c_int = 512;
const nope: c_int = 192;
const vh: c_int = 256;
const qk: c_int = 256;
const kvdim: c_int = nope + vh;
/// The same sizes as host indices.
const lat_u: usize = 512;
const nope_u: usize = 192;
const qk_u: usize = 256;
const kvdim_u: usize = 448;

const Kind = enum { absorb, unabsorb };

/// kv_b for `heads` heads: fp16 `[H, 448, 512]`, its host copy, and the loader's halves (`swap`: read as if the v rows
/// came first, the red check).
const Kvb = struct {
    heads: c_int,
    host: []f32,
    wk: Array,
    wv_t: Array,

    fn init(a: std.mem.Allocator, g: *Graph, heads: c_int, seed: u64, swap: bool) !Kvb {
        const kvb = try g.astype(try randn(g, &.{ heads, kvdim, lat }, 0.05, seed), .float16);
        try ops.eval(kvb);
        const k0: c_int = if (swap) vh else 0;
        const v0: c_int = if (swap) 0 else nope;
        const wk = try g.contiguous(try g.reshape(try g.sliceAxis(kvb, 1, k0, k0 + nope), &.{ 1, heads, nope, lat }));
        const wv_t = try g.contiguous(try g.reshape(try g.transpose(try g.sliceAxis(kvb, 1, v0, v0 + vh), &.{ 0, 2, 1 }), &.{ 1, heads, lat, vh }));
        try ops.evalMany(&.{ wk, wv_t });
        return .{ .heads = heads, .host = try readF32(a, g, kvb), .wk = wk, .wv_t = wv_t };
    }

    /// The true layout's weight (k rows first): absorb `W[h][k][n]` = kv_b[h][k][n]; un-absorb `W[h][k][n]` =
    /// kv_b[h][192 + n][k].
    fn at(kv: *const Kvb, kind: Kind, h: usize, k: usize, n: usize) f64 {
        return switch (kind) {
            .absorb => kv.host[(h * kvdim_u + k) * lat_u + n],
            .unabsorb => kv.host[(h * kvdim_u + nope_u + n) * lat_u + k],
        };
    }
};

const Input = struct { x: Array, src: Array };

/// The activation the forward hands the matmul: the absorb's the nope slice of the transposed query (strided, as
/// `attention` slices it), the un-absorb's a contiguous latent output.
fn input(g: *Graph, kind: Kind, heads: c_int, rows: c_int, seed: u64) !Input {
    switch (kind) {
        .absorb => {
            const q = try randn(g, &.{ 1, rows, heads, qk }, 1.0, seed);
            return .{ .x = try g.sliceAxis(try g.transpose(q, &.{ 0, 2, 1, 3 }), 3, 0, nope), .src = q };
        },
        .unabsorb => {
            const o = try randn(g, &.{ 1, heads, rows, lat }, 0.3, seed);
            return .{ .x = o, .src = o };
        },
    }
}

/// Row `r` of the activation, `[H][K]` flat.
fn hostRow(a: std.mem.Allocator, g: *Graph, kind: Kind, in: Input, r: c_int) ![]f32 {
    return switch (kind) {
        .absorb => blk: {
            const row = try readF32(a, g, try g.sliceAxis(in.src, 1, r, r + 1)); // [H][256]
            const h: usize = row.len / qk_u;
            const out = try a.alloc(f32, h * nope_u);
            for (0..h) |i| @memcpy(out[i * nope_u ..][0..nope_u], row[i * qk_u ..][0..nope_u]);
            break :blk out;
        },
        .unabsorb => try readF32(a, g, try g.sliceAxis(in.src, 2, r, r + 1)),
    };
}

fn kn(kind: Kind) struct { k: c_int, n: c_int } {
    return switch (kind) {
        .absorb => .{ .k = nope, .n = lat },
        .unabsorb => .{ .k = lat, .n = vh },
    };
}

fn weight(kv: *const Kvb, kind: Kind) Array {
    return if (kind == .absorb) kv.wk else kv.wv_t;
}

/// The option-off path: MLX's f32 matmul on the f32 cast.
fn base(g: *Graph, x: Array, w: Array) !Array {
    return g.matmul(x, try g.astype(w, .float32));
}

/// Both options on: each row count takes its option's route.
const both: kvb_mix.Switches = .{ .mix = true, .pf = true };

/// The model's `kvbMatmul` with the options on.
fn mixed(g: *Graph, x: Array, w: Array) !Array {
    return (try kvb_mix.matmul(g, x, w, both)) orelse base(g, x, w);
}

/// The absorb's query the option-off way (`model.kvbQuery`): the product beside the roped part `pe`.
fn baseQuery(g: *Graph, x: Array, w: Array, pe: Array) !Array {
    return g.concat(&.{ try base(g, x, w), pe }, 3);
}

/// An absorb input's roped part: the query's last 64 dims of `in.src` `[1, rows, H, 256]`, as `[1, H, rows, 64]`.
fn ropedPart(g: *Graph, in: Input) !Array {
    return g.contiguous(try g.sliceAxis(try g.transpose(in.src, &.{ 0, 2, 1, 3 }), 3, nope, qk));
}

/// The worst float64 error of `out` `[1, H, rows, N]` on rows `rs`, as a share of the bound (`tf32`: 2^-10, else
/// K x 2^-23, of sum |x w|), and as an absolute value.
const Err = struct { ratio: f64 = 0, abs: f64 = 0 };
fn refErr(a: std.mem.Allocator, g: *Graph, kv: *const Kvb, kind: Kind, in: Input, out: Array, rs: []const c_int, tf: bool) !Err {
    const d = kn(kind);
    const k: usize = @intCast(d.k);
    const n: usize = @intCast(d.n);
    const heads: usize = @intCast(kv.heads);
    const coef: f64 = if (tf) std.math.pow(f64, 2, -10) else @as(f64, @floatFromInt(k)) * std.math.pow(f64, 2, -23);
    var e: Err = .{};
    for (rs) |r| {
        const xr = try hostRow(a, g, kind, in, r);
        const got = try readF32(a, g, try g.sliceAxis(out, 2, r, r + 1)); // [H][N]
        for (0..heads) |h| for (0..n) |j| {
            var s: f64 = 0;
            var m: f64 = 0;
            for (0..k) |i| {
                const p = @as(f64, xr[h * k + i]) * kv.at(kind, h, i, j);
                s += p;
                m += @abs(p);
            }
            const err = @abs(@as(f64, got[h * n + j]) - s);
            e.abs = @max(e.abs, err);
            e.ratio = @max(e.ratio, err / (coef * m + 1e-30));
        };
    }
    return e;
}

fn sampleRows(rows: c_int, buf: *[3]c_int) []const c_int {
    buf.* = .{ 0, rows - 1, @divTrunc(rows, 2) };
    return if (rows == 1) buf[0..1] else if (rows <= 16) buf[0..2] else buf[0..3];
}

const prompt_rows = [_]c_int{ 17, 100, 511, 2048, 3584 };

test "hy4f gpu: kvbmix: at Hy4's sizes the kernels give the option-off path's bits at widths 1..16 and prompt chunks to 8192 rows, within the float64 bound" {
    if (gt.skip()) return error.SkipZigTest;
    const tf = try tf32();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var g = Graph.init(gpa, stream());
    defer g.deinit();
    std.debug.print("hy4f gpu: kvbmix (TF32 {s}): device architecture ends '{c}'\n", .{ modeName(tf), kvb_mix.devc() });
    var total: usize = 0;
    var differ: usize = 0;
    var worst: Err = .{};
    var worst_base: Err = .{};
    for ([_]c_int{ 32, 64 }) |heads| {
        const kv = try Kvb.init(a, &g, heads, @intCast(heads), false);
        var rows_list: std.ArrayList(c_int) = .empty;
        for (1..17) |r| try rows_list.append(a, @intCast(r));
        try rows_list.appendSlice(a, &prompt_rows);
        if (heads == 32) try rows_list.append(a, 8192);
        for (rows_list.items) |rows| for ([_]Kind{ .absorb, .unabsorb }) |kind| {
            var t = g.scope();
            defer t.deinit();
            const in = try input(&t, kind, heads, rows, @intCast(1000 * rows + @backingInt(kind)));
            const w = weight(&kv, kind);
            const g0 = kvb_mix.gemv_runs;
            const n0 = kvb_mix.nax_runs;
            const yb = try base(&t, in.x, w);
            const ym = try mixed(&t, in.x, w);
            const b = try bits(&t, yb, ym);
            const launched: kvb_mix.Route = if (kvb_mix.gemv_runs > g0) .gemv else if (kvb_mix.nax_runs > n0) .nax else .mlx;
            try testing.expectEqual(kvb_mix.route(rows, heads, tf, both), launched);
            // past 16 rows, the absorb's one-launch query
            if (kind == .absorb and rows > kvb_mix.verify_max_rows) {
                const pe = try ropedPart(&t, in);
                const cats0 = kvb_mix.cat_runs;
                const qb = try baseQuery(&t, in.x, w, pe);
                const qm = (try kvb_mix.absorbCat(&t, in.x, w, pe, both)) orelse try baseQuery(&t, in.x, w, pe);
                const bq = try bits(&t, qb, qm);
                try testing.expectEqual(tf, kvb_mix.cat_runs > cats0);
                if (bq.differ != 0 or rows >= 2048)
                    std.debug.print("hy4f gpu: kvbmix (TF32 {s}) absorb query (one launch: {any}) {d} heads {d} rows: {d} of {d} differ (max {e})\n", .{ modeName(tf), kvb_mix.cat_runs > cats0, heads, rows, bq.differ, bq.n, bq.max });
                total += bq.n;
                differ += bq.differ;
            }
            var rb: [3]c_int = undefined;
            const rs = sampleRows(rows, &rb);
            const tfp = tf and rows > 1;
            const em = try refErr(a, &t, &kv, kind, in, ym, rs, tfp);
            const eb = try refErr(a, &t, &kv, kind, in, yb, rs, tfp);
            if (b.differ != 0 or rows == 1 or rows == 16 or rows >= 2048)
                std.debug.print("hy4f gpu: kvbmix (TF32 {s}) {s} {d} heads {d} rows ({s}): {d} of {d} differ (max {e}); float64: {e} of the bound ({e} abs), option-off {e}\n", .{ modeName(tf), @tagName(kind), heads, rows, @tagName(launched), b.differ, b.n, b.max, em.ratio, em.abs, eb.ratio });
            total += b.n;
            differ += b.differ;
            worst.ratio = @max(worst.ratio, em.ratio);
            worst.abs = @max(worst.abs, em.abs);
            worst_base.ratio = @max(worst_base.ratio, eb.ratio);
            try testing.expect(em.ratio <= 1 and eb.ratio <= 1);
        };
    }
    std.debug.print("hy4f gpu: kvbmix (TF32 {s}) Hy4 sizes: {d} of {d} values differ from the option-off path; float64: worst {e} of the bound ({e} abs), option-off worst {e}\n", .{ modeName(tf), differ, total, worst.ratio, worst.abs, worst_base.ratio });
    try testing.expectEqual(@as(usize, 0), differ);
}

test "hy4f gpu: kvbmix: red checks at Hy4's sizes: the head stride one row short, kv_b's k and v halves swapped, fp16 accumulation" {
    if (gt.skip()) return error.SkipZigTest;
    const tf = try tf32();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var g = Graph.init(gpa, stream());
    defer g.deinit();
    defer {
        kvb_mix.fault = .none;
        kvb_mix.gemv_fma = false;
    }
    const heads: c_int = 64;
    const kv = try Kvb.init(a, &g, heads, 64, false);
    const kv_swap = try Kvb.init(a, &g, heads, 64, true);
    for ([_]c_int{ 1, 6, 3584 }) |rows| for ([_]Kind{ .absorb, .unabsorb }) |kind| {
        var t = g.scope();
        defer t.deinit();
        const in = try input(&t, kind, heads, rows, @intCast(77 * rows + @backingInt(kind)));
        var rb: [3]c_int = undefined;
        const rs = sampleRows(rows, &rb);
        const tfp = tf and rows > 1;
        const engaged = kvb_mix.route(rows, heads, tf, both) != .mlx;
        const yb = try base(&t, in.x, weight(&kv, kind));
        const eb = try refErr(a, &t, &kv, kind, in, yb, rs, tfp);
        // the comparator's resolution: the one-row product-sum written as fma() against MLX's `+= a * b`
        if (rows == 1) {
            kvb_mix.gemv_fma = true;
            const yf = try mixed(&t, in.x, weight(&kv, kind));
            kvb_mix.gemv_fma = false;
            const bf = try bits(&t, yb, yf);
            std.debug.print("hy4f gpu: kvbmix (TF32 {s}) {s} 1 row, product-sum as fma(): {d} of {d} differ from MLX (max {e})\n", .{ modeName(tf), @tagName(kind), bf.differ, bf.n, bf.max });
        }
        if (!engaged) continue;
        // kv_b's halves swapped: the oracle reads the true layout
        {
            const ys = try mixed(&t, in.x, weight(&kv_swap, kind));
            const es = try refErr(a, &t, &kv, kind, in, ys, rs, tfp);
            const bs = try bits(&t, yb, ys);
            std.debug.print("hy4f gpu: kvbmix red (TF32 {s}) {s} {d} rows, k/v halves swapped: {d} of {d} differ; float64 {e} of the bound\n", .{ modeName(tf), @tagName(kind), rows, bs.differ, bs.n, es.ratio });
            try testing.expect(bs.differ > 0 and es.ratio > 1);
        }
        // the one-launch query's roped part from the next row
        if (kind == .absorb and rows > kvb_mix.verify_max_rows) {
            const pe = try ropedPart(&t, in);
            const qb = try baseQuery(&t, in.x, weight(&kv, kind), pe);
            kvb_mix.fault = .pe_row;
            const qr = try kvb_mix.absorbCat(&t, in.x, weight(&kv, kind), pe, both);
            kvb_mix.fault = .none;
            if (qr) |q| {
                const br = try bits(&t, qb, q);
                std.debug.print("hy4f gpu: kvbmix red (TF32 {s}) absorb query {d} rows, roped part from the next row: {d} of {d} differ\n", .{ modeName(tf), rows, br.differ, br.n });
                try testing.expect(br.differ > 0);
            } else try testing.expect(!tf);
        }
        for ([_]kvb_mix.Fault{ .head_stride, .f16_acc }) |f| {
            kvb_mix.fault = f;
            const yr = try mixed(&t, in.x, weight(&kv, kind));
            kvb_mix.fault = .none;
            const er = try refErr(a, &t, &kv, kind, in, yr, rs, tfp);
            const br = try bits(&t, yb, yr);
            std.debug.print("hy4f gpu: kvbmix red (TF32 {s}) {s} {d} rows, {s}: {d} of {d} differ; float64 {e} of the bound, {e} abs (option-off {e})\n", .{ modeName(tf), @tagName(kind), rows, @tagName(f), br.differ, br.n, er.ratio, er.abs, eb.abs });
            try testing.expect(br.differ > 0);
            // fp16 accumulation on the tensor units' path with TF32 on sits near TF32's own float64 error: there the
            // bits are the check
            switch (f) {
                .head_stride => try testing.expect(er.ratio > 1),
                else => if (!tfp) try testing.expect(er.abs > 4 * eb.abs),
            }
        }
    };
}

// ── the tile kernel (`Config.kvb_tile`) ──

const pf_only: kvb_mix.Switches = .{ .mix = true, .pf = true };
const pf_tile: kvb_mix.Switches = .{ .mix = true, .pf = true, .tile = true };

const tile_rows = [_]c_int{ 17, 33, 100, 1024, 3125, 3584 };

/// The absorb's roped part as the forward hands it: a strided view of the query (`[1, H, rows, 64]` of `[1, rows, H, 256]`).
fn ropedView(g: *Graph, in: Input) !Array {
    return g.sliceAxis(try g.transpose(in.src, &.{ 0, 2, 1, 3 }), 3, nope, qk);
}

test "hy4f gpu: kvbmix: the tile kernel gives kvb_nax's and kvb_cat's words at Hy4's sizes: 32 and 64 heads, rows 17 to 3584, the roped part contiguous and strided" {
    if (gt.skip()) return error.SkipZigTest;
    const tf = try tf32();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var g = Graph.init(gpa, stream());
    defer g.deinit();
    var total: usize = 0;
    var differ: usize = 0;
    var tiled: usize = 0;
    for ([_]c_int{ 32, 64 }) |heads| {
        const kv = try Kvb.init(a, &g, heads, @intCast(500 + heads), false);
        for (tile_rows) |rows| for ([_]Kind{ .absorb, .unabsorb }) |kind| {
            var t = g.scope();
            defer t.deinit();
            const in = try input(&t, kind, heads, rows, @intCast(3000 * rows + @backingInt(kind) + heads));
            const w = weight(&kv, kind);
            const d = kn(kind);
            const yn = try mixed(&t, in.x, w);
            const pe_c = if (kind == .absorb) try ropedPart(&t, in) else in.x;
            const pe_s = if (kind == .absorb) try ropedView(&t, in) else in.x;
            const qn = if (kind == .absorb) (try kvb_mix.absorbCat(&t, in.x, w, pe_c, pf_only)) orelse try baseQuery(&t, in.x, w, pe_c) else in.x;
            try ops.evalMany(&.{ yn, qn });
            var row_differ: usize = 0;
            var row_total: usize = 0;
            const serves = kvb_mix.tileServes(rows, heads, d.k, d.n, tf, pf_tile);
            const t0 = kvb_mix.tile_runs;
            const yt = (try kvb_mix.matmul(&t, in.x, w, pf_tile)) orelse try base(&t, in.x, w);
            try testing.expectEqual(serves, kvb_mix.tile_runs > t0);
            const b = try bits(&t, yn, yt);
            row_differ += b.differ;
            row_total += b.n;
            if (b.differ != 0) std.debug.print("hy4f gpu: kvbmix tile (TF32 {s}) {s} {d} heads {d} rows: {d} of {d} differ from kvb_nax (max {e})\n", .{ modeName(tf), @tagName(kind), heads, rows, b.differ, b.n, b.max });
            if (kind == .absorb) for ([_]Array{ pe_c, pe_s }, [_][]const u8{ "contiguous", "strided" }) |pe, how| {
                const cats0 = kvb_mix.tile_cat_runs;
                const qt = (try kvb_mix.absorbCat(&t, in.x, w, pe, pf_tile)) orelse try baseQuery(&t, in.x, w, pe);
                try testing.expectEqual(serves, kvb_mix.tile_cat_runs > cats0);
                const bq = try bits(&t, qn, qt);
                row_differ += bq.differ;
                row_total += bq.n;
                if (bq.differ != 0) std.debug.print("hy4f gpu: kvbmix tile (TF32 {s}) absorb query ({s} roped part) {d} heads {d} rows: {d} of {d} differ from kvb_cat (max {e})\n", .{ modeName(tf), how, heads, rows, bq.differ, bq.n, bq.max });
            };
            if (serves) tiled += 1;
            std.debug.print("hy4f gpu: kvbmix tile (TF32 {s}) {s} {d} heads {d} rows (tile kernel {s}): {d} of {d} words differ\n", .{ modeName(tf), @tagName(kind), heads, rows, if (serves) "taken" else "not taken", row_differ, row_total });
            total += row_total;
            differ += row_differ;
        };
    }
    std.debug.print("hy4f gpu: kvbmix tile (TF32 {s}) Hy4 sizes: {d} of {d} words differ from kvb_nax / kvb_cat ({d} tiled launches checked)\n", .{ modeName(tf), differ, total, tiled });
    try testing.expectEqual(@as(usize, 0), differ);
    // with TF32 on the tile kernel ran; off, MLX's own route is taken and the kernel never is
    if (tf) try testing.expect(tiled > 0) else try testing.expectEqual(@as(usize, 0), tiled);
}

test "hy4f gpu: kvbmix: the tile kernel's red checks at Hy4's sizes, whole and partial blocks: the head stride, two K slabs swapped, fp16 accumulation, the roped part from the next row and one short of its row stride" {
    if (gt.skip()) return error.SkipZigTest;
    const tf = try tf32();
    if (!tf) {
        // the kernel is not taken with TF32 off (the proof above checks it); its faults have nothing to move
        try testing.expect(!kvb_mix.tileServes(3584, 64, nope, lat, false, pf_tile));
        return;
    }
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var g = Graph.init(gpa, stream());
    defer g.deinit();
    defer kvb_mix.fault = .none;
    for ([_]c_int{ 32, 64 }) |heads| {
        const kv = try Kvb.init(a, &g, heads, @intCast(700 + heads), false);
        for ([_]c_int{ 33, 3125, 3584 }) |rows| for ([_]Kind{ .absorb, .unabsorb }) |kind| {
            var t = g.scope();
            defer t.deinit();
            const in = try input(&t, kind, heads, rows, @intCast(91 * rows + @backingInt(kind) + heads));
            const w = weight(&kv, kind);
            var rb: [3]c_int = undefined;
            const rs = sampleRows(rows, &rb);
            const yn = try mixed(&t, in.x, w);
            const en = try refErr(a, &t, &kv, kind, in, yn, rs, true);
            for ([_]kvb_mix.Fault{ .head_stride, .k_order, .f16_acc }) |f| {
                kvb_mix.fault = f;
                const t0 = kvb_mix.tile_runs;
                const yr = (try kvb_mix.matmul(&t, in.x, w, pf_tile)).?;
                kvb_mix.fault = .none;
                try testing.expect(kvb_mix.tile_runs > t0);
                const br = try bits(&t, yn, yr);
                const er = try refErr(a, &t, &kv, kind, in, yr, rs, true);
                std.debug.print("hy4f gpu: kvbmix tile red (TF32 on) {s} {d} heads {d} rows, {s}: {d} of {d} differ (max {e}); float64 {e} of the bound (kvb_nax {e})\n", .{ @tagName(kind), heads, rows, @tagName(f), br.differ, br.n, br.max, er.ratio, en.ratio });
                try testing.expect(br.differ > 0);
                switch (f) {
                    .head_stride => try testing.expect(er.ratio > 1),
                    // the same products summed in another order: only the words move, the sums stay inside the bound
                    .k_order => try testing.expect(er.ratio <= 1),
                    else => {},
                }
            }
            if (kind != .absorb) continue;
            const pe_c = try ropedPart(&t, in);
            const pe_s = try ropedView(&t, in);
            const qn = (try kvb_mix.absorbCat(&t, in.x, w, pe_c, pf_only)).?;
            for ([_]Array{ pe_c, pe_s }, [_][]const u8{ "contiguous", "strided" }) |pe, how| for ([_]kvb_mix.Fault{ .pe_row, .pe_stride, .k_order }) |f| {
                kvb_mix.fault = f;
                const cats0 = kvb_mix.tile_cat_runs;
                const qr = (try kvb_mix.absorbCat(&t, in.x, w, pe, pf_tile)).?;
                kvb_mix.fault = .none;
                try testing.expect(kvb_mix.tile_cat_runs > cats0);
                const br = try bits(&t, qn, qr);
                // the roped columns alone (the faults on the roped part move only them)
                const bpe = try bits(&t, try t.sliceAxis(qn, 3, lat, lat + qk - nope), try t.sliceAxis(qr, 3, lat, lat + qk - nope));
                std.debug.print("hy4f gpu: kvbmix tile red (TF32 on) absorb query ({s} roped part) {d} heads {d} rows, {s}: {d} of {d} differ, {d} of {d} in the roped part\n", .{ how, heads, rows, @tagName(f), br.differ, br.n, bpe.differ, bpe.n });
                try testing.expect(br.differ > 0);
                switch (f) {
                    .pe_row, .pe_stride => try testing.expectEqual(br.differ, bpe.differ),
                    else => try testing.expectEqual(@as(usize, 0), bpe.differ),
                }
            };
        };
    }
}

const pf_tile_half: kvb_mix.Switches = .{ .mix = true, .pf = true, .tile = true, .half = true };

// HY4F_PF_KVB_HALF (`Switches.half`, kernels/kvb_tile.metal's HM 1; NOT EXACT): the tile kernel on fp16 operands, f32
// accumulators. At Hy4's sizes (32 and 64 heads, the absorb and the un-absorb, the one-launch query) and rows 33, 3125
// and 3584, sampled rows lie within the TF32 float64 bound the served kernel is held to (2^-10 of sum |x w|: TF32's and
// fp16's operands both keep 10 mantissa bits), the words differ from the served kernel's (it ran), and the head stride
// one row short (red) is past the bound. TF32 on (the tile kernel's only mode).
test "hy4f gpu: kvbmix kvbhalf: the tile kernel on fp16 operands lies within the TF32 float64 bound at Hy4's sizes, 33 to 3584 rows, the product and the one-launch query; red: the head stride past it" {
    if (gt.skip()) return error.SkipZigTest;
    if (!try tf32()) {
        try testing.expect(!kvb_mix.tileServes(3584, 64, nope, lat, false, pf_tile_half));
        return;
    }
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var g = Graph.init(gpa, stream());
    defer g.deinit();
    defer kvb_mix.fault = .none;
    var worst: f64 = 0;
    for ([_]c_int{ 32, 64 }) |heads| {
        const kv = try Kvb.init(a, &g, heads, @intCast(900 + heads), false);
        for ([_]c_int{ 33, 3125, 3584 }) |rows| for ([_]Kind{ .absorb, .unabsorb }) |kind| {
            var t = g.scope();
            defer t.deinit();
            const in = try input(&t, kind, heads, rows, @intCast(77 * rows + @backingInt(kind) + heads));
            const w = weight(&kv, kind);
            var rb: [3]c_int = undefined;
            const rs = sampleRows(rows, &rb);
            const yt = (try kvb_mix.matmul(&t, in.x, w, pf_tile)).?;
            const h0 = kvb_mix.tile_half_runs;
            const yh = (try kvb_mix.matmul(&t, in.x, w, pf_tile_half)).?;
            try testing.expect(kvb_mix.tile_half_runs > h0);
            const bh = try bits(&t, yt, yh);
            const et = try refErr(a, &t, &kv, kind, in, yt, rs, true);
            const eh = try refErr(a, &t, &kv, kind, in, yh, rs, true);
            kvb_mix.fault = .head_stride;
            const yr = (try kvb_mix.matmul(&t, in.x, w, pf_tile_half)).?;
            kvb_mix.fault = .none;
            const er = try refErr(a, &t, &kv, kind, in, yr, rs, true);
            const ok = bh.differ > 0 and eh.ratio <= 1 and er.ratio > 1;
            worst = @max(worst, eh.ratio);
            std.debug.print("HY4F_PF_KVB_HALF {s} heads={d} rows={d}: {d} of {d} words differ from the served tile kernel (max {e}); float64 {e} of the bound (served {e}); red head_stride {e} {s}\n", .{ @tagName(kind), heads, rows, bh.differ, bh.n, bh.max, eh.ratio, et.ratio, er.ratio, if (ok) "PASS" else "FAIL" });
            try testing.expect(ok);
            if (kind != .absorb) continue;
            const pe = try ropedView(&t, in);
            const qt = (try kvb_mix.absorbCat(&t, in.x, w, pe, pf_tile)).?;
            const c0 = kvb_mix.tile_half_runs;
            const qh = (try kvb_mix.absorbCat(&t, in.x, w, pe, pf_tile_half)).?;
            try testing.expect(kvb_mix.tile_half_runs > c0);
            const bq = try bits(&t, qt, qh);
            const ep = try refErr(a, &t, &kv, kind, in, try t.sliceAxis(qh, 3, 0, lat), rs, true);
            const bpe = try bits(&t, try t.sliceAxis(qt, 3, lat, lat + qk - nope), try t.sliceAxis(qh, 3, lat, lat + qk - nope));
            const okq = bq.differ > 0 and ep.ratio <= 1 and bpe.differ == 0;
            std.debug.print("HY4F_PF_KVB_HALF query heads={d} rows={d}: {d} of {d} words differ (the roped part {d}); float64 {e} of the bound {s}\n", .{ heads, rows, bq.differ, bq.n, bpe.differ, ep.ratio, if (okq) "PASS" else "FAIL" });
            try testing.expect(okq);
        };
    }
    std.debug.print("HY4F_PF_KVB_HALF worst float64 share of the TF32 bound {e}\n", .{worst});
}

// ── the forward on the proof packs, kv_b in fp16 ──

fn configOf(json: []const u8) !config.Config {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    const dir = mem.packDir();
    var p: abi.Parsed = .{};
    if (!config.parse(&dir, abi.Str.of(json), .{}, null, true, &p).isOk()) return error.ParseRefused;
    defer config.freeParsed(&p);
    return config.of(&p).*;
}

/// `gt.Proof.open` with kv_b rounded to fp16 in the reference's weights and stored fp16 in the pack (a pack's dtype).
/// copied_from: src/gpu_tests.zig `Proof.open`; edits: the fp16 kv_b.
fn openF16(json: []const u8, fused: bool) !*gt.Proof {
    try gt.tf32Default("kvbmix openF16");
    gt.startPass();
    const saved = config.options;
    defer config.options = saved;
    config.options.hc_fused = fused;
    const p = try gpa.create(gt.Proof);
    p.* = .{ .arena = std.heap.ArenaAllocator.init(gpa), .model = undefined, .want = undefined };
    const a = p.arena.allocator();
    const c = try configOf(json);
    const w = try reference.randomWeights(a, &c, 7);
    for (w.layers) |*ly| for (ly.kv_b) |*v| {
        v.* = @floatCast(@as(f16, @floatCast(v.*)));
    };
    p.want = try reference.run(a, &c, &w, &reference.proof_tokens, .none);
    for (try reference.packTensors(a, &c, &w)) |t| {
        var shape: [4]c_int = undefined;
        for (t.shape, 0..) |d, i| shape[i] = @intCast(d);
        var arr = mlx.mlx_array_new_data(t.data.ptr, &shape, @intCast(t.shape.len), .float32);
        if (std.mem.endsWith(u8, t.name, "kv_b_proj.weight")) {
            var h = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&h, arr, .float16, mlx.gpuStream()));
            try mlx.check(mlx.mlx_array_eval(h));
            _ = mlx.mlx_array_free(arr);
            arr = h;
        }
        try p.arrays.put(a, t.name, arr);
    }
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    const dir = mem.packDir();
    if (!config.parse(&dir, abi.Str.of(json), .{}, null, false, &p.parsed).isOk()) return error.ParseRefused;
    const src: quant_abi.Source = .{ .ctx = &p.arrays, .get = gt.sourceGet };
    const ctx: abi.LoadCtx = .{ .model_dir = abi.Str.of("/nonexistent"), .dir = &dir, .parsed = &p.parsed, .stream = .{ .ctx = mlx.gpuStream().ctx }, .weights = &src };
    var v: abi.Verdict = .ok;
    p.model = plugin.table.load(&ctx, &v) orelse return error.LoadRefused;
    return p;
}

/// A whole prompt, two chunks, decode, verify windows of 2..16 rows, a rolled-back verify: every logit in order.
fn schedule(p: *gt.Proof) ![]f32 {
    const toks = &reference.proof_tokens;
    var out: std.ArrayList(f32) = .empty;
    errdefer out.deinit(gpa);
    {
        var cache: gt.Dense = .{};
        defer cache.deinit();
        try out.appendSlice(gpa, try p.forward(&cache, toks, 0));
    }
    {
        var cache: gt.Dense = .{};
        defer cache.deinit();
        try out.appendSlice(gpa, try p.forward(&cache, toks[0..9], 0));
        try out.appendSlice(gpa, try p.forward(&cache, toks[9..], 9));
    }
    for ([_]usize{ 1, 2, 3, 6, 9, 16 }) |wd| {
        var cache: gt.Dense = .{};
        defer cache.deinit();
        var i: usize = 0;
        while (i < toks.len) : (i += wd) {
            const j = @min(toks.len, i + wd);
            try out.appendSlice(gpa, try p.forward(&cache, toks[i..j], @intCast(i)));
        }
    }
    {
        var cache: gt.Dense = .{};
        defer cache.deinit();
        try out.appendSlice(gpa, try p.forward(&cache, toks[0..20], 0));
        try out.appendSlice(gpa, try p.forward(&cache, &.{ toks[20], 1, 2, 3, 4 }, 20));
        try cache.truncate(21, .{ .ctx = stream().ctx });
        for (21..toks.len) |i| try out.appendSlice(gpa, try p.forward(&cache, toks[i .. i + 1], @intCast(i)));
    }
    return out.toOwnedSlice(gpa);
}

fn bitsDiffer(x: []const f32, y: []const f32) usize {
    var n: usize = 0;
    for (x, y) |u, v| n += @intFromBool(@as(u32, @bitCast(u)) != @as(u32, @bitCast(v)));
    return n;
}

fn refGap(p: *const gt.Proof, got: []const f32) f64 {
    const v = p.want[0].len;
    var m: f64 = 0;
    for (0..reference.proof_tokens.len) |i| for (0..v) |j| {
        m = @max(m, @abs(@as(f64, got[i * v + j]) - p.want[i][j]));
    };
    return m;
}

/// The option sets the forward proofs run beside the kv_b options, on the six-layer pack: `selection` the indexer
/// cache, the prompt pass's reuse 3, router kit and cadence 1, the selection kernels (with the fused hyper-connections
/// the pack opens with); `sparse` also the sparse route; `sk` also the prompt kernel, the host-paced selection and the
/// one-pass hyper-connections (both exact; the caller sets `hc.mixes_min_rows = 1` so the one-pass form takes the
/// schedule's prompts); `sk_hy4` `sk`'s at Hy4's attention geometry. `none`: the proof pack, every option off.
const Set = enum { none, selection, sparse, sk, sk_hy4 };

/// `set`'s options on a loaded model.
fn applySet(m: anytype, set: Set) !void {
    if (set == .none) return;
    try testing.expect(m.hc_fused);
    m.cfg.idx_cache = true;
    m.idx_pool_groups = 1;
    m.cfg.sw = .{ .reuse = 3, .router_kit = true, .cadence = 1 };
    m.idx_kernels = true;
    m.attn_sparse = set != .selection;
    m.sparse_sk = set == .sk or set == .sk_hy4;
    m.pf_host = set == .sk or set == .sk_hy4;
    m.hc_onepass = set == .sk or set == .sk_hy4;
}

test "hy4f gpu: kvbmix: the forward's logits with kvb_mix and with kvb_pf equal them off bit for bit on fp16 kv_b, alone and with the selection, sparse-route and prompt-kernel option sets; within the float64 bar; red: the head stride" {
    if (gt.skip()) return error.SkipZigTest;
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    defer kvb_mix.fault = .none;
    const tf = try tf32();
    var ja = std.heap.ArenaAllocator.init(gpa);
    defer ja.deinit();
    const hy4_six = try gt.swapJson(ja.allocator(), pf_test.six_json, &gt.hy4_attention);
    for ([_]Set{ .none, .selection, .sparse, .sk, .sk_hy4 }) |set| {
        const p = try switch (set) {
            .none => openF16(reference.proof_config_json, false),
            .sk_hy4 => openF16(hy4_six, true),
            else => openF16(pf_test.six_json, true),
        };
        defer p.deinit();
        const m = &gt.loaded(p).m;
        try testing.expect(!m.kvb_mix and !m.kvb_pf and !m.cfg.kvb_tile);
        try testing.expectEqual(Dtype.float16, ops.dtype(m.layers[0].attn.wk));
        try applySet(m, set);
        const keep_min = hc_mod.mixes_min_rows;
        if (set == .sk or set == .sk_hy4) hc_mod.mixes_min_rows = 1;
        defer hc_mod.mixes_min_rows = keep_min;
        const what = switch (set) {
            .none => "options off (proof pack)",
            .selection => "the selection options (six-layer pack)",
            .sparse => "the selection options and the sparse route (six-layer pack)",
            .sk => "the selection options, the sparse route and the prompt kernel (six-layer pack)",
            .sk_hy4 => "the selection options, the sparse route and the prompt kernel (six-layer pack, Hy4's attention geometry)",
        };
        const off = try schedule(p);
        defer gpa.free(off);
        const gap_off = refGap(p, off);
        for ([_]u8{ 0, 1, 2 }) |mode| {
            const pf = mode >= 1;
            // mode 2: kvb_pf with the tile kernel
            const tile = mode == 2;
            const name = switch (mode) {
                0 => "kvb_mix",
                1 => "kvb_pf",
                else => "kvb_pf and kvb_tile",
            };
            m.kvb_mix = !pf;
            m.kvb_pf = pf;
            m.cfg.kvb_tile = tile;
            const g0 = kvb_mix.gemv_runs;
            const n0 = kvb_mix.nax_runs;
            const cats0 = kvb_mix.cat_runs;
            const t0 = kvb_mix.tile_runs;
            const tc0 = kvb_mix.tile_cat_runs;
            const on = try schedule(p);
            defer gpa.free(on);
            const gr = kvb_mix.gemv_runs - g0;
            const nr = kvb_mix.nax_runs - n0;
            const cr = kvb_mix.cat_runs - cats0;
            const tr = kvb_mix.tile_runs - t0;
            const tcr = kvb_mix.tile_cat_runs - tc0;
            kvb_mix.fault = .head_stride;
            const red = try schedule(p);
            defer gpa.free(red);
            kvb_mix.fault = .none;
            m.kvb_mix = false;
            m.kvb_pf = false;
            m.cfg.kvb_tile = false;
            const d = bitsDiffer(off, on);
            const dr = bitsDiffer(off, red);
            const gap_on = refGap(p, on);
            std.debug.print("hy4f gpu: kvbmix forward (TF32 {s}, {s}): {d} of {d} logits differ with {s} on ({d} one-row launches, {d} NAX launches, {d} one-launch queries, {d} tile launches, {d} tile queries); whole prompt max |logit - reference| off {e} on {e} (bar {e}); red head stride: {d} differ\n", .{ modeName(tf), what, d, off.len, name, gr, nr, cr, tr, tcr, gap_off, gap_on, gt.tol, dr });
            try testing.expectEqual(@as(usize, 0), d);
            if (tile) {
                // prompt chunks past 16 rows: the tile kernel at Hy4's attention geometry with TF32 on; kvb_nax at the
                // small packs' shapes (the tiling does not serve them); MLX's own with TF32 off
                try testing.expectEqual(@as(u64, 0), gr);
                if (tf and set == .sk_hy4) {
                    try testing.expect(tr > 0 and tcr > 0 and dr > 0 and nr == 0 and cr == 0);
                } else if (tf) {
                    try testing.expect(tr == 0 and tcr == 0 and nr > 0 and cr > 0 and dr > 0);
                } else try testing.expect(tr == 0 and tcr == 0 and nr == 0 and cr == 0 and dr == 0);
            } else if (pf) {
                // prompt chunks past 16 rows: the NAX route with TF32 on, MLX's own with it off
                try testing.expectEqual(@as(u64, 0), gr);
                if (tf) try testing.expect(nr > 0 and cr > 0 and dr > 0) else try testing.expect(nr == 0 and cr == 0 and dr == 0);
            } else {
                try testing.expect(gr > 0 and dr > 0 and cr == 0);
                if (tf) try testing.expect(nr > 0) else try testing.expectEqual(@as(u64, 0), nr);
            }
            if (!tf) try testing.expect(gap_off <= gt.tol and gap_on <= gt.tol);
        }
    }
}

// The tile kernel's 32-bit offset form (`Switches.tile_occ`, `Config.kvb_occ`: the un-absorb's tile launches) at
// Hy4's sizes and tiling: 32 and 64 heads, a 3,584-row and a 3,125-row prompt chunk and a 31-row tail. Bar: it gives the
// base tile kernel's words. Red check, it must move words: the staged A rows one row over (`Fault.occ_rows`). TF32
// asserted for the process; with TF32 off the tile kernel does not run: not run.
test "hy4f gpu: kvbmix kvbocc: the un-absorb's 32-bit offset tile launches give the base tile kernel's words at Hy4's sizes, 3584, 3125 and 31 rows; the staged rows one row over move words" {
    if (gt.skip()) return error.SkipZigTest;
    const tf = try tf32();
    if (!tf) {
        std.debug.print("hy4f gpu: kvbmix kvbocc: TF32 off: the tile kernel does not run here: not run\n", .{});
        return error.SkipZigTest;
    }
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var g = Graph.init(gpa, stream());
    defer g.deinit();
    defer kvb_mix.fault = .none;
    var differ: usize = 0;
    var total: usize = 0;
    for ([_]c_int{ 32, 64 }) |heads| {
        const kv = try Kvb.init(a, &g, heads, @intCast(700 + heads), false);
        for ([_]c_int{ 3584, 3125, 31 }) |rows| {
            var t = g.scope();
            defer t.deinit();
            const in = try input(&t, .unabsorb, heads, rows, @intCast(5000 * rows + @backingInt(Kind.unabsorb) + heads));
            const w = weight(&kv, .unabsorb);
            const run = struct {
                fn f(gr: *Graph, x: Array, wt: Array, occ: bool) !Array {
                    var sw = pf_tile;
                    sw.tile_occ = occ;
                    return (try kvb_mix.matmul(gr, x, wt, sw)) orelse error.KvbTileNotTaken;
                }
            }.f;
            const t0 = kvb_mix.tile_runs;
            const base_out = try run(&t, in.x, w, false);
            try ops.eval(base_out);
            try testing.expect(kvb_mix.tile_runs > t0);
            const o0 = kvb_mix.tile_occ_runs;
            const b = try bits(&t, base_out, try run(&t, in.x, w, true));
            try testing.expect(kvb_mix.tile_occ_runs > o0);
            std.debug.print("hy4f kvbmix kvbocc words unabsorb heads={d} rows={d}: {d} of {d} words differ from the base tile kernel (max {e})\n", .{ heads, rows, b.differ, b.n, b.max });
            differ += b.differ;
            total += b.n;
            kvb_mix.fault = .occ_rows;
            const r = try bits(&t, base_out, try run(&t, in.x, w, true));
            kvb_mix.fault = .none;
            std.debug.print("hy4f kvbmix kvbocc red unabsorb heads={d} rows={d} fault=occ_rows: {d} of {d} words moved (must be > 0)\n", .{ heads, rows, r.differ, r.n });
            try testing.expect(r.differ > 0);
        }
    }
    std.debug.print("hy4f kvbmix kvbocc words all: {d} of {d} words differ\n", .{ differ, total });
    try testing.expectEqual(@as(usize, 0), differ);
}

/// One arm of the `Config.kvb_occ` forward proof: its logits, its un-absorb and absorb tile launches, those in the
/// 32-bit offset form.
const OccArm = struct { logits: []f32, tiles: u64, cats: u64, occ: u64 };

// `Config.kvb_occ` through the model (the tile kernel's 32-bit offset form): the forward of (3.) with `Set.sk_hy4`'s
// options on the six-layer pack at Hy4's attention geometry (the one case where the tile kernel runs), `Model.kvb_pf`
// and `Config.kvb_tile` on. Bar: the logits with the option on equal them off word for word, the offset form taking
// every un-absorb tile launch and the absorb's query keeping the base tile kernel. Red: the staged A rows one row over
// (`Fault.occ_rows`, planted in the offset form only) moves logits with the option on and none with it off (so the on
// arm's words are the offset form's). TF32 asserted for the process; with TF32 off the tile kernel does not run: not
// run.
test "hy4f gpu: kvbmix kvbocc: kvb_occ through the model: the forward's logits with it on equal them off word for word (the prompt-kernel option set, Hy4's attention geometry, kvb_pf and kvb_tile on); red: the staged rows one row over" {
    if (gt.skip()) return error.SkipZigTest;
    const tf = try tf32();
    if (!tf) {
        std.debug.print("hy4f gpu: kvbmix kvbocc: kvb_occ through the model: TF32 off: the tile kernel does not run here: not run\n", .{});
        return error.SkipZigTest;
    }
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    defer kvb_mix.fault = .none;
    const keep_min = hc_mod.mixes_min_rows;
    hc_mod.mixes_min_rows = 1;
    defer hc_mod.mixes_min_rows = keep_min;
    var ja = std.heap.ArenaAllocator.init(gpa);
    defer ja.deinit();
    const hy4_six = try gt.swapJson(ja.allocator(), pf_test.six_json, &gt.hy4_attention);
    const p = try openF16(hy4_six, true);
    defer p.deinit();
    const m = &gt.loaded(p).m;
    try testing.expect(!m.cfg.kvb_occ);
    try applySet(m, .sk_hy4);
    m.kvb_mix = false;
    m.kvb_pf = true;
    m.cfg.kvb_tile = true;
    const run = struct {
        fn f(pp: *gt.Proof, mm: anytype, occ: bool, fault: kvb_mix.Fault) !OccArm {
            mm.cfg.kvb_occ = occ;
            kvb_mix.fault = fault;
            defer kvb_mix.fault = .none;
            const t0 = kvb_mix.tile_runs;
            const tc0 = kvb_mix.tile_cat_runs;
            const o0 = kvb_mix.tile_occ_runs;
            const l = try schedule(pp);
            return .{ .logits = l, .tiles = kvb_mix.tile_runs - t0, .cats = kvb_mix.tile_cat_runs - tc0, .occ = kvb_mix.tile_occ_runs - o0 };
        }
    }.f;
    const off = try run(p, m, false, .none);
    defer gpa.free(off.logits);
    const on = try run(p, m, true, .none);
    defer gpa.free(on.logits);
    const red_on = try run(p, m, true, .occ_rows);
    defer gpa.free(red_on.logits);
    const red_off = try run(p, m, false, .occ_rows);
    defer gpa.free(red_off.logits);
    m.cfg.kvb_occ = false;
    const d = bitsDiffer(off.logits, on.logits);
    const dr = bitsDiffer(off.logits, red_on.logits);
    const dro = bitsDiffer(off.logits, red_off.logits);
    std.debug.print("hy4f kvbmix kvbocc model (TF32 on, the prompt-kernel option set, six-layer pack at Hy4's attention geometry): {d} of {d} logits differ with kvb_occ on (un-absorb tile launches {d} off, {d} on, {d} in the offset form; absorb query tile launches {d} off, {d} on); red staged rows one over: {d} differ on, {d} off (must be > 0, 0)\n", .{ d, off.logits.len, off.tiles, on.tiles, on.occ, off.cats, on.cats, dr, dro });
    try testing.expectEqual(@as(usize, 0), d);
    try testing.expect(off.tiles > 0 and off.cats > 0 and off.occ == 0);
    try testing.expectEqual(off.tiles, on.tiles);
    try testing.expectEqual(off.cats, on.cats);
    try testing.expectEqual(on.tiles, on.occ);
    try testing.expect(dr > 0);
    try testing.expectEqual(@as(usize, 0), dro);
}

/// `kvb_mix.matmulStored`'s launches on halves stored as `dt` so far.
fn storedRuns(dt: ops.Dtype) u64 {
    return if (dt == .float16) kvb_mix.nax_dfly16_runs else kvb_mix.nax_bf16_runs;
}

/// The drafter's kv_b stored as `dt` (`Options.dfly_kvb16`; kvb16): `kvb_mix.matmulStored` on kv_b's halves, at the
/// drafter's Hy4 sizes (32 heads; the absorb's strided nope slice 192 -> 512 and the un-absorb 512 -> 256) for its block
/// and the verify widths 2 to 8 rows: the words of MLX's f32 matmul on the f32 copy (the served lean drafter's halves).
/// Red checks, each must move words: the weight's head stride one row short, the accumulators rounded to fp16. One row
/// (MLX's f32 gemv) declines (asserted); with TF32 off every call declines (asserted).
fn kvb16Case(dt: ops.Dtype) !void {
    const tf = try tf32();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var g = Graph.init(gpa, stream());
    defer g.deinit();
    defer kvb_mix.fault = .none;
    const heads: c_int = 32;
    const kvb = try g.astype(try randn(&g, &.{ heads, kvdim, lat }, 0.05, 901), dt);
    const wk = try g.contiguous(try g.reshape(try g.sliceAxis(kvb, 1, 0, nope), &.{ 1, heads, nope, lat }));
    const wv_t = try g.contiguous(try g.reshape(try g.transpose(try g.sliceAxis(kvb, 1, nope, nope + vh), &.{ 0, 2, 1 }), &.{ 1, heads, lat, vh }));
    const wk32 = try g.astype(wk, .float32);
    const wv32 = try g.astype(wv_t, .float32);
    try ops.evalMany(&.{ wk, wv_t, wk32, wv32 });
    const r0 = storedRuns(dt);
    var differ: usize = 0;
    var words: usize = 0;
    var red = [2]usize{ 0, 0 };
    for (1..9) |nu| for ([_]Kind{ .absorb, .unabsorb }) |kind| {
        const rows: c_int = @intCast(nu);
        var t = g.scope();
        defer t.deinit();
        const in = try input(&t, kind, heads, rows, @intCast(9000 + nu * 2 + @backingInt(kind)));
        const w16 = if (kind == .absorb) wk else wv_t;
        const w32 = if (kind == .absorb) wk32 else wv32;
        const want = try t.matmul(in.x, w32);
        const got = try kvb_mix.matmulStored(&t, in.x, w16);
        if (nu == 1 or !tf) {
            try testing.expect(got == null);
            continue;
        }
        const b = try bits(&t, want, got orelse return error.Kvb16Declined);
        differ += b.differ;
        words += b.n;
        for ([_]kvb_mix.Fault{ .head_stride, .f16_acc }, 0..) |f, fi| {
            kvb_mix.fault = f;
            red[fi] += (try bits(&t, want, (try kvb_mix.matmulStored(&t, in.x, w16)).?)).differ;
            kvb_mix.fault = .none;
        }
    };
    const runs = storedRuns(dt) - r0;
    std.debug.print("hy4f gpu: kvbmix kvb16 {s} (TF32 {s}): {d} of {d} words differ from MLX's f32 matmul on the f32 copy (red: head stride {d}, fp16 accumulation {d}); {d} launches\n", .{ @tagName(dt), modeName(tf), differ, words, red[0], red[1], runs });
    try testing.expectEqual(@as(usize, 0), differ);
    if (tf) {
        try testing.expect(words > 0 and red[0] > 0 and red[1] > 0);
    } else try testing.expectEqual(@as(u64, 0), runs);
}

// The drafter's bf16 kv_b (our packs): `kvb16Case`.
test "hy4f gpu: kvbmix kvb16: the drafter's bf16 NAX GEMM gives MLX's f32 matmul's words on the f32 copy at the drafter's sizes, 2 to 8 rows; red: the head stride, fp16 accumulation" {
    if (gt.skip()) return error.SkipZigTest;
    try kvb16Case(.bfloat16);
}

// The drafter's fp16 kv_b (the turboderp repack's, F16 as turboderp stores it): `kvb16Case` on the model's fp16 kernel.
test "hy4f gpu: kvbmix kvb16 f16: the drafter's fp16 NAX GEMM gives MLX's f32 matmul's words on the f32 copy at the drafter's sizes, 2 to 8 rows; red: the head stride, fp16 accumulation" {
    if (gt.skip()) return error.SkipZigTest;
    try kvb16Case(.float16);
}

test "hy4f gpu: kvbmix kvb16 verify rows can reproduce single-row products exactly" {
    if (gt.skip()) return error.SkipZigTest;
    _ = try tf32();
    var g = Graph.init(gpa, stream());
    defer g.deinit();
    for ([_][2]c_int{ .{ 192, 512 }, .{ 512, 256 } }) |shape| {
        const w = try g.astype(try randn(&g, &.{ 1, 32, shape[0], shape[1] }, 0.03, 13), .bfloat16);
        const one: kvb_mix.Switches = .{ .mix = true, .bf16 = true };
        const many: kvb_mix.Switches = .{ .mix = true, .bf16 = true, .rowwise = true };
        for ([_]c_int{ 2, 3, 4, 8 }) |rows| {
            const x = try g.transpose(try randn(&g, &.{ 1, rows, 32, shape[0] }, 0.5, 12), &.{ 0, 2, 1, 3 });
            const actual = (try kvb_mix.matmul(&g, x, w, many)) orelse return error.MultiRowDeclined;
            var row: c_int = 0;
            while (row < rows) : (row += 1) {
                const expected = (try kvb_mix.matmul(&g, try g.sliceAxis(x, 2, row, row + 1), w, one)).?;
                const delta = try bits(&g, expected, try g.sliceAxis(actual, 2, row, row + 1));
                try testing.expectEqual(@as(usize, 0), delta.differ);
            }
        }
    }
}

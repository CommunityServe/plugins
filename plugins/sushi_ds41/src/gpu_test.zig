//! The Metal tests of `index_nax.zig` (`indexScoresNax` against `indexScoresTile`). The root of
//! `zig build gpu-test -Dmlx-lib=<dir>` only (it links that MLX and sets SUSHI_DS41_GPU_TEST); skipped without an M5.
//! It also runs `vision_key.zig`'s and `ablation_test.zig`'s tests, which need MLX but no M5, and
//! `prefill_pipe_test.zig`, which needs the tiny checkpoint (`DSV41_TINY`). The attention kernel's own Metal tests are
//! the slice's (`dsv41_model.zig`). As the plugin's root does, it is the `mlx_host` of the slice's `sushi_exl3` module.
const std = @import("std");
pub const mlx = @import("sushi/mlx.zig");
pub const log = @import("sushi/log.zig");
pub const io_util = @import("sushi/io_util.zig");
const sc_mod = @import("sushi/dsv41/dsv41_scope.zig");
const kernels = @import("sushi/dsv41/dsv41_kernels.zig");
const inax = @import("index_nax.zig");

const A = sc_mod.A;
const Scope = sc_mod.Scope;
const ci = sc_mod.ci;

test {
    _ = @import("vision_key.zig");
    _ = @import("prefill_pipe_test.zig");
    _ = @import("ablation_test.zig");
}

fn randn(sc: *Scope, shape: []const c_int, seed: u64, dt: mlx.mlx_dtype) !A {
    var key = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_key(&key, seed));
    _ = try sc.keep(key);
    var o = mlx.mlx_array_new();
    const x = try sc.res(mlx.mlx_random_normal(&o, shape.ptr, shape.len, .float32, 0, 1.5, key, sc.s), &o);
    return sc.astype(x, dt);
}

test "sushi_ds41 gpu: indexScoresNax gives indexScoresTile's scores, and a slice scores the whole list's bits" {
    if (std.c.getenv("SUSHI_DS41_GPU_TEST") == null) return error.SkipZigTest;
    if (!inax.fits(32, 128, .bfloat16)) return error.SkipZigTest;
    const testing = std.testing;
    const IH = 32;
    const IHD = 128;
    const wscale: f32 = 1.0 / @sqrt(@as(f32, IHD)) / @sqrt(@as(f32, IH));
    const ICase = struct { L: usize, p0: usize, ratio: usize, nb: usize, dt: mlx.mlx_dtype = .bfloat16 };
    const cases = [_]ICase{
        .{ .L = 256, .p0 = 47104, .ratio = 2, .nb = 23680 }, // a release span at 48k
        .{ .L = 256, .p0 = 47104, .ratio = 2, .nb = 23680, .dt = .float16 },
        .{ .L = 77, .p0 = 931, .ratio = 2, .nb = 504 }, // rows not a multiple of R, keys not of the tile
        .{ .L = 128, .p0 = 0, .ratio = 2, .nb = 64 }, // a prompt's first rows: most keys unseen
        .{ .L = 5, .p0 = 3000, .ratio = 4, .nb = 751 },
    };
    for (cases, 0..) |c, ci_| {
        var sc = Scope.init(testing.allocator, mlx.gpuStream());
        defer sc.deinit();
        const seed: u64 = 0x1dd0 + ci_ * 8;
        const q = try sc.astype(try randn(&sc, &.{ ci(c.L), IH, IHD }, seed, c.dt), .float32);
        const keys = try randn(&sc, &.{ ci(c.nb), IHD }, seed + 1, c.dt);
        const w = try randn(&sc, &.{ ci(c.L), IH }, seed + 2, c.dt);
        const want = try sc_mod.hostF32(try kernels.indexScoresTile(&sc, q, keys, w, wscale, c.p0, c.ratio, 0));
        const got = try sc_mod.hostF32(try inax.indexScoresNax(&sc, q, keys, w, wscale, c.p0, c.ratio, 0));
        // The same f32 sums of the same bf16 products in another order: within a few ulps of the row's peak, and the
        // same -inf columns.
        for (0..c.L) |l| {
            var peak: f64 = 1e-30;
            for (want[l * c.nb ..][0..c.nb]) |v| if (!std.math.isInf(v)) {
                peak = @max(peak, @abs(@as(f64, v)));
            };
            for (got[l * c.nb ..][0..c.nb], want[l * c.nb ..][0..c.nb]) |g, v| {
                errdefer std.debug.print("case {d} row {d}: got {e} want {e} peak {e}\n", .{ ci_, l, g, v, peak });
                try testing.expectEqual(std.math.isInf(v), std.math.isInf(g));
                if (!std.math.isInf(v)) try testing.expect(@abs(@as(f64, g) - @as(f64, v)) <= 1e-6 * peak);
            }
        }
        // A slice from a tile boundary scores the bits of those columns of the whole list.
        const t0 = (c.nb / 2) / 32 * 32;
        if (t0 > 0) {
            const part = try sc_mod.hostF32(try inax.indexScoresNax(&sc, q, try sc.slice(keys, 0, t0, c.nb), w, wscale, c.p0, c.ratio, t0));
            const w2 = c.nb - t0;
            for (0..c.L) |l| try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(got[l * c.nb + t0 ..][0..w2]), std.mem.sliceAsBytes(part[l * w2 ..][0..w2]));
        }
    }
}

test "sushi_ds41 gpu: wide FP4 scan and gather preserve scores and causal masks on partial tiles" {
    if (std.c.getenv("SUSHI_DS41_GPU_TEST") == null or !inax.fits(32, 128, .bfloat16)) return error.SkipZigTest;
    const qat = @import("sushi/dsv41/dsv41_qat.zig");
    var sc = Scope.init(std.testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const rows = 33;
    const nb = 67;
    const q = try randn(&sc, &.{ rows, 32, 128 }, 51, .bfloat16);
    const w = try randn(&sc, &.{ rows, 32 }, 52, .bfloat16);
    const raw = try randn(&sc, &.{ nb, 128 }, 53, .bfloat16);
    const keys = try qat.packFp4(&sc, try qat.qat(&sc, raw, .fp4_ue8m0, 32), .fp4_ue8m0, 32);
    var ids: [rows * 3]i32 = undefined;
    for (0..rows) |l| @memcpy(ids[l * 3 ..][0..3], &[_]i32{ @intCast(l % 3), 6, -1 });
    const blocks = try sc.ints(&ids, &.{ rows, 3 });
    const qf = try sc.astype(q, .float32);
    const scale: f32 = 1.0 / 64.0;
    for ([_]bool{ false, true }) |gather| {
        const want = if (gather) try kernels.indexScoresGather(&sc, qf, keys.codes, keys.scales, w, scale, 99, 2, .fp4_ue8m0, 32, blocks, 8) else try kernels.indexScoresPacked(&sc, qf, keys.codes, keys.scales, w, scale, 99, 2, .fp4_ue8m0, 32);
        const got = if (gather) try kernels.indexScoresWideGatherNax(&sc, q, keys.codes, keys.scales, w, scale, 99, 2, blocks, 8) else try kernels.indexScoresWideNax(&sc, q, keys.codes, keys.scales, w, scale, 99, 2, 0);
        for (try sc_mod.hostF32(want), try sc_mod.hostF32(got)) |v, g| {
            if (std.math.isInf(v)) try std.testing.expectEqual(v, g) else try std.testing.expectApproxEqAbs(v, g, 1e-5 * @max(1, @abs(v)));
        }
    }
}

test "sushi_ds41 gpu: prefill dispatch rejects incompatible tensor layouts before launch" {
    if (std.c.getenv("SUSHI_DS41_GPU_TEST") == null) return error.SkipZigTest;
    var sc = Scope.init(std.testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const codes = try sc.zeros(&.{ 2, 48 }, .uint8);
    const scales = try sc.zeros(&.{ 2, 4 }, .uint8);
    try std.testing.expectError(error.TensorShape, kernels.dequantCompFp4(&sc, codes, scales, 96, 24, .fp4_ue8m0, .bfloat16));
    const vector = try sc.reshape(codes, &.{96});
    try std.testing.expectError(error.TensorShape, kernels.dequantCompFp4(&sc, vector, scales, 96, 32, .fp4_ue8m0, .bfloat16));
    const q = try sc.zeros(&.{ 2, 32, 128 }, .bfloat16);
    const w = try sc.zeros(&.{ 2, 32 }, .bfloat16);
    const packed_keys = try sc.zeros(&.{ 2, 64 }, .uint8);
    try std.testing.expectError(error.TensorShape, kernels.indexScoresWideNax(&sc, q, packed_keys, scales, w, 1, 0, 0, 0));
    const ids = try sc.zeros(&.{ 1, 2 }, .int32);
    try std.testing.expectError(error.TensorShape, kernels.indexScoresWideGatherNax(&sc, q, packed_keys, scales, w, 1, 0, 2, ids, 8));
    try std.testing.expectError(error.TensorShape, kernels.attnFusedPacked(&sc, w, q, q, 0, 128, codes, scales, .fp4_ue8m0, 32, ids, 1, .float32, null, true));
    try std.testing.expect(!kernels.gateLogitsNaxFits(w, q));
}

test "sushi_ds41 gpu: BF16 shared prefill reduce matches the separate sum at 17 and 32 rows" {
    if (std.c.getenv("SUSHI_DS41_GPU_TEST") == null) return error.SkipZigTest;
    const exl3 = @import("sushi_exl3");
    defer exl3.kernels.setDecodeParams(.mul1);
    const rates = [_][3]u32{ .{ 24, 24, 24 }, .{ 32, 32, 40 } };
    for ([_]usize{ 17, 32 }) |rows| {
        try exl3.rate_groups.sharedPrefillCase(std.testing.allocator, mlx.gpuStream(), 512, 256, &rates, &.{ 5, 3 }, rows, 6, 400, 0x91 + rows, .bfloat16);
    }
}

test "sushi_ds41 gpu: multi-tile FP4 scan and gather match the scalar indexer across a streamed causal boundary" {
    if (std.c.getenv("SUSHI_DS41_GPU_TEST") == null or !inax.fits(32, 128, .bfloat16)) return error.SkipZigTest;
    const qat = @import("sushi/dsv41/dsv41_qat.zig");
    var sc = Scope.init(std.testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const rows = 193;
    const nb = 5505;
    const start = 256;
    const p0 = 8101;
    const bs = 8;
    const kb = nb / bs;
    const q = try randn(&sc, &.{ rows, 32, 128 }, 61, .bfloat16);
    const w = try randn(&sc, &.{ rows, 32 }, 62, .bfloat16);
    const raw = try randn(&sc, &.{ nb, 128 }, 63, .bfloat16);
    const keys = try qat.packFp4(&sc, try qat.qat(&sc, raw, .fp4_ue8m0, 32), .fp4_ue8m0, 32);
    const qf = try sc.astype(q, .float32);
    const scale: f32 = 1.0 / 64.0;
    const ids = try std.testing.allocator.alloc(i32, rows * kb);
    defer std.testing.allocator.free(ids);
    for (ids, 0..) |*id, i| id.* = @intCast((i % kb * 13 + i / kb) % kb);
    const blocks = try sc.ints(ids, &.{ rows, kb });
    for ([_]bool{ false, true }) |gather| {
        const want = if (gather)
            try kernels.indexScoresGather(&sc, qf, keys.codes, keys.scales, w, scale, p0, 2, .fp4_ue8m0, 32, blocks, bs)
        else
            try sc.slice(try kernels.indexScoresPacked(&sc, qf, keys.codes, keys.scales, w, scale, p0, 2, .fp4_ue8m0, 32), 1, start, nb);
        const got = if (gather)
            try kernels.indexScoresWideGatherNax(&sc, q, keys.codes, keys.scales, w, scale, p0, 2, blocks, bs)
        else
            try kernels.indexScoresWideNax(&sc, q, try sc.slice(keys.codes, 0, start, nb), try sc.slice(keys.scales, 0, start, nb), w, scale, p0, 2, start);
        const ref = try sc_mod.hostF32(try sc.contiguous(want));
        for (ref, try sc_mod.hostF32(got)) |v, g| {
            if (std.math.isInf(v)) try std.testing.expectEqual(v, g) else try std.testing.expectApproxEqAbs(v, g, 1e-5 * @max(1, @abs(v)));
        }
    }
}

fn expectNearPeak(want: []const f32, got: []const f32, relative: f32) !void {
    var peak: f32 = 0;
    for (want) |v| peak = @max(peak, @abs(v));
    for (want, got) |v, g| try std.testing.expectApproxEqAbs(v, g, peak * relative);
}

test "sushi_ds41 gpu: NAX router matches SIMD logits on a partial tile" {
    if (std.c.getenv("SUSHI_DS41_GPU_TEST") == null) return error.SkipZigTest;
    var sc = Scope.init(std.testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const x = try randn(&sc, &.{ 67, 256 }, 71, .bfloat16);
    const w = try randn(&sc, &.{ 81, 256 }, 72, .bfloat16);
    if (!kernels.gateLogitsNaxFits(x, w)) return error.SkipZigTest;
    try expectNearPeak(try sc_mod.hostF32(try kernels.gateLogits(&sc, x, w)), try sc_mod.hostF32(try kernels.gateLogitsNax(&sc, x, w)), 1e-5);
}

test "sushi_ds41 gpu: KT32 attention with inline and hoisted FP4 matches unpacked SIMD attention" {
    if (std.c.getenv("SUSHI_DS41_GPU_TEST") == null or !kernels.attnNaxFits(16, 256)) return error.SkipZigTest;
    const qat = @import("sushi/dsv41/dsv41_qat.zig");
    var sc = Scope.init(std.testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const rows = 33;
    const q = try randn(&sc, &.{ rows, 16, 256 }, 81, .bfloat16);
    const keys = try randn(&sc, &.{ rows, 256 }, 82, .bfloat16);
    const sink = try randn(&sc, &.{ 16, 1 }, 83, .bfloat16);
    for ([_]usize{ 16, 512 }) |nc| {
        const raw = try randn(&sc, &.{ ci(nc), 256 }, 84, .bfloat16);
        const pk = try qat.packFp4(&sc, try qat.qat(&sc, raw, .fp4_ue8m0, 32), .fp4_ue8m0, 32);
        const reference = try qat.unpackFp4(&sc, pk, .fp4_ue8m0, 32, .bfloat16);
        const hoisted = try kernels.dequantCompFp4(&sc, pk.codes, pk.scales, 256, 32, .fp4_ue8m0, .bfloat16);
        try std.testing.expectEqualSlices(f32, try sc_mod.hostF32(try sc.astype(reference, .float32)), try sc_mod.hostF32(try sc.astype(hoisted, .float32)));
        var ids: [rows * 8]i32 = undefined;
        for (&ids, 0..) |*id, i| id.* = @intCast((i * 7) % nc);
        const picks = try sc.ints(&ids, &.{ rows, 8 });
        const want = try kernels.attnFused(&sc, sink, q, keys, 0, 128, reference, picks, 0.0625, .float32, null, false);
        const got = try kernels.attnFusedPacked(&sc, sink, q, keys, 0, 128, pk.codes, pk.scales, .fp4_ue8m0, 32, picks, 0.0625, .float32, null, true);
        try expectNearPeak(try sc_mod.hostF32(want), try sc_mod.hostF32(got), @floatCast(kernels.attn_nax_bar));
    }
}

test "sushi_ds41 gpu: packed attention refuses a malformed store, query or pick list before either arm launches" {
    if (std.c.getenv("SUSHI_DS41_GPU_TEST") == null) return error.SkipZigTest;
    var sc = Scope.init(std.testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const q = try sc.zeros(&.{ 2, 16, 256 }, .bfloat16);
    const keys = try sc.zeros(&.{ 2, 256 }, .bfloat16);
    const sink = try sc.zeros(&.{ 16, 1 }, .bfloat16);
    const codes = try sc.zeros(&.{ 4, 128 }, .uint8);
    const scales = try sc.zeros(&.{ 4, 16 }, .uint8);
    const picks = try sc.zeros(&.{ 2, 8 }, .int32);
    const Case = struct { q: A, codes: A, scales: A, mode: @import("sushi/dsv41/dsv41_qat.zig").Qat = .fp4_e4m3, picks: A };
    const cases = [_]Case{
        .{ .q = q, .codes = codes, .scales = try sc.zeros(&.{ 4, 4 }, .uint8), .picks = picks },
        .{ .q = q, .codes = codes, .scales = try sc.zeros(&.{ 4, 16 }, .float32), .picks = picks },
        .{ .q = q, .codes = try sc.zeros(&.{ 4, 128 }, .bfloat16), .scales = scales, .picks = picks },
        .{ .q = q, .codes = codes, .scales = scales, .mode = .fp8_ue8m0, .picks = picks },
        .{ .q = try sc.zeros(&.{ 2, 256 }, .bfloat16), .codes = codes, .scales = scales, .picks = picks },
        .{ .q = q, .codes = try sc.zeros(&.{512}, .uint8), .scales = scales, .picks = picks },
        .{ .q = q, .codes = codes, .scales = scales, .picks = try sc.zeros(&.{16}, .int32) },
        .{ .q = q, .codes = codes, .scales = scales, .picks = try sc.zeros(&.{ 1, 8 }, .int32) },
    };
    for (cases) |c| for ([_]bool{ false, true }) |nax| {
        try std.testing.expectError(error.TensorShape, kernels.attnFusedPacked(&sc, sink, c.q, keys, 0, 128, c.codes, c.scales, c.mode, 16, c.picks, 1, .float32, null, nax));
    };
}

test "sushi_ds41 gpu: KT32 attention at the release head (D 512, E4M3 groups of 16, epilogue) matches the SIMD arm inline and hoisted" {
    const h = 64;
    const d = 512;
    const rd = 64;
    const og = 8;
    if (std.c.getenv("SUSHI_DS41_GPU_TEST") == null or !kernels.attnNaxFits(h, d) or !kernels.attnEpilogueFits(h, d, og)) return error.SkipZigTest;
    const qat = @import("sushi/dsv41/dsv41_qat.zig");
    var sc = Scope.init(std.testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const rows = 32;
    const wp = 40;
    const nc = 40;
    const K = 48;
    const q = try randn(&sc, &.{ rows, h, d }, 91, .bfloat16);
    const keys = try randn(&sc, &.{ wp + rows, d }, 92, .bfloat16);
    const sink = try randn(&sc, &.{ h, 1 }, 93, .bfloat16);
    const pk = try qat.packFp4(&sc, try randn(&sc, &.{ nc, d }, 94, .bfloat16), .fp4_e4m3, 16);
    var f: [rd / 2]f32 = undefined;
    qat.invFreqs(&f, rd, 65536, 160000, 16, 32, 1);
    const epi: kernels.Epilogue = .{ .freqs = try sc.floats(&f, &.{rd / 2}), .rd = rd, .pos0 = 30720, .qat = true, .og = og };
    var ids: [rows * K]i32 = undefined;
    for (&ids, 0..) |*id, i| id.* = if (i % 5 == 3) -1 else @intCast((i * 7) % nc);
    const scale: f32 = 1.0 / @sqrt(@as(f32, d));
    // 32 rows read the hoisted table (32 x 48 picks >= 4 x 40 rows); 4 decode the store inside the kernel.
    for ([_]usize{ rows, 4 }) |n| {
        const qn = try sc.slice(q, 0, 0, n);
        const picks = try sc.ints(ids[0 .. n * K], &.{ ci(n), K });
        const want = try kernels.attnFusedPacked(&sc, sink, qn, keys, wp, 128, pk.codes, pk.scales, .fp4_e4m3, 16, picks, scale, .bfloat16, epi, false);
        const got = try kernels.attnFusedPacked(&sc, sink, qn, keys, wp, 128, pk.codes, pk.scales, .fp4_e4m3, 16, picks, scale, .bfloat16, epi, true);
        try expectNearPeak(try sc_mod.hostF32(try sc.astype(want, .float32)), try sc_mod.hostF32(try sc.astype(got, .float32)), @floatCast(kernels.attn_nax_bar * 5000));
    }
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

fn randomTrellis(sc: *Scope, shape: [4]c_int, seed: u64) !A {
    const words = try std.testing.allocator.alloc(u16, @intCast(shape[0] * shape[1] * shape[2] * shape[3]));
    defer std.testing.allocator.free(words);
    var prng = std.Random.DefaultPrng.init(seed);
    for (words) |*w| w.* = prng.random().int(u16);
    return sc.keep(mlx.mlx_array_new_data(words.ptr, &shape, 4, .uint16));
}

test "sushi_ds41 gpu: INT8 dense prefill matches the FP16 GEMM on a grouped projection" {
    if (std.c.getenv("SUSHI_DS41_GPU_TEST") == null) return error.SkipZigTest;
    const exl3 = @import("sushi_exl3");
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    try std.testing.expect(exl3.kernels.int8NaxOn());
    exl3.kernels.setDecodeParams(.mul1);
    defer exl3.kernels.setDecodeParams(.mul1);
    var sc = Scope.init(std.testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const groups = 2;
    const rows = 48;
    const in = 256;
    const out = 384;
    const p: exl3.Proj = .{
        .trellis = try randomTrellis(&sc, .{ groups, in / 16, out / 16, 32 }, 0xd1),
        .suh = try sc.astype(try randn(&sc, &.{ groups, in }, 0xd2, .float32), .float16),
        .svh = try sc.astype(try randn(&sc, &.{ groups, out }, 0xd3, .float32), .float16),
    };
    const x = try randn(&sc, &.{ groups * rows, in }, 0xd4, .bfloat16);
    _ = unsetenv("SUSHI_EXL3_INT8_PREFILL");
    const want = try sc.keep(try exl3.linear.linearGrouped(sc.s, try sc.reshape(x, &.{ groups, rows, in }), p, .mul1));
    _ = setenv("SUSHI_EXL3_INT8_PREFILL", "1", 1);
    defer _ = unsetenv("SUSHI_EXL3_INT8_PREFILL");
    const got = try sc.keep((try exl3.kernels.denseI8(sc.s, x, p.trellis, p.suh, p.svh)) orelse return error.TestUnexpectedResult);
    try expectNearPeak(try sc_mod.hostF32(try sc.astype(want, .float32)), try sc_mod.hostF32(try sc.astype(got, .float32)), 0.05);
}

test "sushi_ds41 gpu: INT8 routed prefill matches the FP16 sorted GEMM on the same quantized rows" {
    if (std.c.getenv("SUSHI_DS41_GPU_TEST") == null) return error.SkipZigTest;
    const exl3 = @import("sushi_exl3");
    if (!exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    try std.testing.expect(exl3.kernels.int8NaxOn());
    exl3.kernels.setDecodeParams(.mul1);
    defer exl3.kernels.setDecodeParams(.mul1);
    var sc = Scope.init(std.testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const experts = 3;
    const per = 40;
    const rows = experts * per;
    const in = 256;
    const out = 128;
    const win = 32;
    const t = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xe1);
    const r = prng.random();
    const xq = try t.alloc(i8, rows * in);
    defer t.free(xq);
    const xs = try t.alloc(f32, rows * in / 128);
    defer t.free(xs);
    const xf = try t.alloc(f32, rows * in);
    defer t.free(xf);
    const eids = try t.alloc(u32, rows);
    defer t.free(eids);
    for (xs) |*v| v.* = 0.01 + 0.01 * r.float(f32);
    for (xq, xf, 0..) |*q, *v, i| {
        q.* = r.intRangeAtMost(i8, -127, 127);
        v.* = @as(f32, @floatFromInt(q.*)) * xs[i / 128];
    }
    for (eids, 0..) |*e, i| e.* = @intCast(i / per);
    const trellis = try randomTrellis(&sc, .{ experts, in / 16, out / 16, 32 }, 0xe2);
    const tab = try exl3.linear.windowTable(experts, per, win);
    _ = try sc.keep(tab.starts);
    _ = try sc.keep(tab.nlives);
    const ids = try sc.keep(mlx.mlx_array_new_data(eids.ptr, &[_]c_int{rows}, 1, .uint32));
    const x16 = try sc.astype(try sc.floats(xf, &.{ rows, in }), .float16);
    const want = try sc.keep(try exl3.kernels.innerGemmSortedTableOrdered(sc.s, x16, trellis, ids, win, true, tab, .tile_major));
    const x8 = try sc.keep(mlx.mlx_array_new_data(xq.ptr, &[_]c_int{ rows, in }, 2, .int8));
    const scl = try sc.floats(xs, &.{ rows, in / 128 });
    const got = try sc.keep(try exl3.kernels.routedI8(sc.s, x8, scl, trellis, ids, win, tab));
    try expectNearPeak(try sc_mod.hostF32(try sc.astype(want, .float32)), try sc_mod.hostF32(try sc.astype(got, .float32)), 0.05);
}

//! Metal GPU parity tests for Ergo EXL3 MoE Expert Parallelism (EP2 vs SOLO) and 9..16-row EXL3 NAX `projectRows`.
//! Built only when `-Dmlx-lib=<dir>` is passed (`zig build gpu-test -Dmlx-lib=...`).

const std = @import("std");
const kit = @import("mlx_serve");
const sushi_exl3 = @import("sushi_exl3");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const mlp = @import("mlp.zig");
const sup = @import("support.zig");

const Array = ops.Array;
const Graph = ops.Graph;
const testing = std.testing;

const FakeDist = struct {
    s: mlx.mlx_stream,
    captured: Array = .{},
    add_captured: bool = false,

    fn allSum(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        const self: *FakeDist = @ptrCast(@alignCast(ctx.?));
        const xa: Array = .{ .ctx = x.ctx };
        if (!self.add_captured) {
            var copy = mlx.mlx_array_new();
            if (mlx.mlx_array_set(&copy, xa) != 0) return .{ .code = .failed, .why = abi.Str.of("copy failed") };
            if (mlx.mlx_array_eval(copy) != 0) {
                _ = mlx.mlx_array_free(copy);
                return .{ .code = .failed, .why = abi.Str.of("eval failed") };
            }
            if (self.captured.ctx != null) _ = mlx.mlx_array_free(self.captured);
            self.captured = copy;
            var ret = mlx.mlx_array_new();
            if (mlx.mlx_array_set(&ret, copy) != 0) return .{ .code = .failed, .why = abi.Str.of("ret copy failed") };
            out.* = .{ .ctx = ret.ctx };
            return .ok;
        }
        var sum = mlx.mlx_array_new();
        if (mlx.mlx_add(&sum, self.captured, xa, self.s) != 0) {
            _ = mlx.mlx_array_free(sum);
            return .{ .code = .failed, .why = abi.Str.of("add failed") };
        }
        out.* = .{ .ctx = sum.ctx };
        return .ok;
    }

    fn allGather(_: ?*anyopaque, _: abi.Array, _: *abi.Array) callconv(.c) abi.Verdict {
        return .{ .code = .unsupported, .why = abi.Str.of("unused") };
    }

    fn opsFor(self: *FakeDist, rank: u32) abi.DistOps {
        return .{
            .ctx = self,
            .rank = rank,
            .world_size = 2,
            .all_sum = &allSum,
            .all_gather = &allGather,
        };
    }

    fn deinit(self: *FakeDist) void {
        if (self.captured.ctx != null) _ = mlx.mlx_array_free(self.captured);
        self.captured = .{};
    }
};

fn toTileMajor(g: *Graph, tr: Array) !Array {
    const sh = ops.shape(tr);
    const e = sh[0];
    const it = sh[1];
    const ot = sh[2];
    const nn = sh[3];
    const r5 = try g.reshape(tr, &.{ e, it, @divExact(ot, 2), 2, nn });
    const t5 = try g.contiguous(try g.transpose(r5, &.{ 0, 2, 1, 3, 4 }));
    return g.reshape(t5, &.{ e, it, ot, nn });
}

fn randF32(a: std.mem.Allocator, prng: *std.Random.DefaultPrng, n: usize, scale: f32) ![]f32 {
    const buf = try a.alloc(f32, n);
    for (buf) |*v| v.* = prng.random().floatNorm(f32) * scale;
    return buf;
}

fn fromU16(g: *Graph, data: []const u16, shape: []const c_int) !Array {
    return g.adopt(mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), .uint16));
}

fn randU16(a: std.mem.Allocator, prng: *std.Random.DefaultPrng, n: usize) ![]u16 {
    const buf = try a.alloc(u16, n);
    prng.random().bytes(std.mem.sliceAsBytes(buf));
    return buf;
}

fn evalAsF32(s: mlx.mlx_stream, arr: Array, a: std.mem.Allocator) ![]f32 {
    var g = Graph.init(a, s);
    defer g.deinit();
    const f32_a = try g.contiguous(if (ops.dtype(arr) == .float32) arr else try g.astype(arr, .float32));
    try ops.eval(f32_a);
    const sh = ops.shape(f32_a);
    var n: usize = 1;
    for (sh) |d| n *= @intCast(d);
    const ptr = mlx.mlx_array_data_float32(f32_a) orelse return error.NullData;
    return a.dupe(f32, ptr[0..n]);
}

const MoeFixture = struct {
    const H = 256;
    const INTER = 256;
    const E = 16;
    const EP = 8;
    const K = 8;
    const SH_I = 256;
    const N = 64; // K4 packed dim (4 * 16)
    const EPS: f32 = 1e-12;

    g: Graph,
    router: Array,
    exp_norm: Array,
    ones_h: Array,
    sh_up: Array,
    sh_dn: Array,
    sh_norm: Array,
    up_tr_pack: Array,
    up_tr_tm: Array,
    up_su: Array,
    up_sv: Array,
    dn_tr_pack: Array,
    dn_tr_tm: Array,
    dn_su: Array,
    dn_sv: Array,

    fn init(a: std.mem.Allocator, s: mlx.mlx_stream, seed: u64) !MoeFixture {
        var prng = std.Random.DefaultPrng.init(seed);
        var g = Graph.init(a, s);
        errdefer g.deinit();

        const r_buf = try randF32(a, &prng, @intCast(E * H), 0.15);
        defer a.free(r_buf);
        const router = try g.astype(try g.fromSlice(f32, r_buf, &.{ E, H }), .bfloat16);

        const en_buf = try randF32(a, &prng, @intCast(E * H), 0.25);
        defer a.free(en_buf);
        for (en_buf) |*v| v.* += 1.0;
        const exp_norm = try g.fromSlice(f32, en_buf, &.{ E, H });

        const ones_h = try g.ones(&.{H}, .float32);

        const su_w = try randF32(a, &prng, @intCast(H * SH_I), 0.08);
        defer a.free(su_w);
        const sh_up = try g.astype(try g.fromSlice(f32, su_w, &.{ H, SH_I }), .bfloat16);

        const sd_w = try randF32(a, &prng, @intCast(SH_I * H), 0.08);
        defer a.free(sd_w);
        const sh_dn = try g.astype(try g.fromSlice(f32, sd_w, &.{ SH_I, H }), .bfloat16);

        const sn_buf = try randF32(a, &prng, @intCast(H), 0.2);
        defer a.free(sn_buf);
        for (sn_buf) |*v| v.* += 1.0;
        const sh_norm = try g.fromSlice(f32, sn_buf, &.{H});

        const up_tr_raw = try randU16(a, &prng, @intCast(E * (H / 16) * (INTER / 16) * N));
        defer a.free(up_tr_raw);
        const up_tr_pack = try fromU16(&g, up_tr_raw, &.{ E, H / 16, INTER / 16, N });
        const up_tr_tm = try toTileMajor(&g, up_tr_pack);

        const up_su_raw = try randF32(a, &prng, @intCast(E * H), 0.5);
        defer a.free(up_su_raw);
        const up_su = try g.astype(try g.fromSlice(f32, up_su_raw, &.{ E, H }), .float16);

        const up_sv_raw = try randF32(a, &prng, @intCast(E * INTER), 0.5);
        defer a.free(up_sv_raw);
        const up_sv = try g.astype(try g.fromSlice(f32, up_sv_raw, &.{ E, INTER }), .float16);

        const dn_tr_raw = try randU16(a, &prng, @intCast(E * (INTER / 16) * (H / 16) * N));
        defer a.free(dn_tr_raw);
        const dn_tr_pack = try fromU16(&g, dn_tr_raw, &.{ E, INTER / 16, H / 16, N });
        const dn_tr_tm = try toTileMajor(&g, dn_tr_pack);

        const dn_su_raw = try randF32(a, &prng, @intCast(E * INTER), 0.5);
        defer a.free(dn_su_raw);
        const dn_su = try g.astype(try g.fromSlice(f32, dn_su_raw, &.{ E, INTER }), .float16);

        const dn_sv_raw = try randF32(a, &prng, @intCast(E * H), 0.5);
        defer a.free(dn_sv_raw);
        const dn_sv = try g.astype(try g.fromSlice(f32, dn_sv_raw, &.{ E, H }), .float16);

        try ops.evalMany(&.{ router, exp_norm, ones_h, sh_up, sh_dn, sh_norm, up_tr_pack, up_tr_tm, up_su, up_sv, dn_tr_pack, dn_tr_tm, dn_su, dn_sv });

        return .{
            .g = g,
            .router = router,
            .exp_norm = exp_norm,
            .ones_h = ones_h,
            .sh_up = sh_up,
            .sh_dn = sh_dn,
            .sh_norm = sh_norm,
            .up_tr_pack = up_tr_pack,
            .up_tr_tm = up_tr_tm,
            .up_su = up_su,
            .up_sv = up_sv,
            .dn_tr_pack = dn_tr_pack,
            .dn_tr_tm = dn_tr_tm,
            .dn_su = dn_su,
            .dn_sv = dn_sv,
        };
    }

    fn deinit(self: *MoeFixture) void {
        self.g.deinit();
    }

    fn runCase(self: *MoeFixture, a: std.mem.Allocator, x: Array, bias: Array, tile_major: bool) !f32 {
        var g = Graph.init(a, self.g.s);
        defer g.deinit();
        const shared = sup.Shared.init(EPS, EPS);
        const pos = [_]u32{0};
        const run_cfg: sup.Run = .{
            .mode = .prefill,
            .rows = ops.shape(x)[1],
            .slots = 1,
            .positions = &pos,
        };
        var ctx = run_cfg.ctx(&g, &shared);

        const up_tr = if (tile_major) self.up_tr_tm else self.up_tr_pack;
        const dn_tr = if (tile_major) self.dn_tr_tm else self.dn_tr_pack;

        const w_solo: mlp.Moe.Weights = .{
            .router = self.router,
            .router_bias = bias,
            .experts_bank = .{ .exl3 = .{
                .up = .{ .trellis = up_tr, .suh = self.up_su, .svh = self.up_sv },
                .down = .{ .trellis = dn_tr, .suh = self.dn_su, .svh = self.dn_sv },
                .tile_major = tile_major,
            } },
            .expert_output_norm = self.exp_norm,
            .ones_h = self.ones_h,
            .shared_up = .{ .w = self.sh_up },
            .shared_down = .{ .w = self.sh_dn },
            .shared_norm = self.sh_norm,
            .top_k = K,
            .experts = E,
            .inter = INTER,
            .route_scale = 2.8284271247461903,
            .dist = null,
        };
        const y_solo = try mlp.Moe.forward(&w_solo, &ctx, x);

        var fd: FakeDist = .{ .s = self.g.s };
        defer fd.deinit();

        const sh_half = @divExact(SH_I, 2);
        const r0_w: mlp.Moe.Weights = .{
            .router = self.router,
            .router_bias = bias,
            .experts_bank = .{ .exl3 = .{
                .up = .{
                    .trellis = try g.contiguous(try g.sliceAxis(up_tr, 0, 0, EP)),
                    .suh = try g.contiguous(try g.sliceAxis(self.up_su, 0, 0, EP)),
                    .svh = try g.contiguous(try g.sliceAxis(self.up_sv, 0, 0, EP)),
                },
                .down = .{
                    .trellis = try g.contiguous(try g.sliceAxis(dn_tr, 0, 0, EP)),
                    .suh = try g.contiguous(try g.sliceAxis(self.dn_su, 0, 0, EP)),
                    .svh = try g.contiguous(try g.sliceAxis(self.dn_sv, 0, 0, EP)),
                },
                .tile_major = tile_major,
            } },
            .expert_output_norm = try g.contiguous(try g.sliceAxis(self.exp_norm, 0, 0, EP)),
            .ones_h = self.ones_h,
            .shared_up = .{ .w = try g.contiguous(try g.sliceAxis(self.sh_up, 1, 0, sh_half)) },
            .shared_down = .{ .w = try g.contiguous(try g.sliceAxis(self.sh_dn, 0, 0, sh_half)) },
            .shared_norm = self.sh_norm,
            .top_k = K,
            .experts = E,
            .inter = INTER,
            .ep_start = 0,
            .ep_count = EP,
            .route_scale = 2.8284271247461903,
            .dist = fd.opsFor(0),
        };
        _ = try mlp.Moe.forward(&r0_w, &ctx, x);

        fd.add_captured = true;
        const r1_w: mlp.Moe.Weights = .{
            .router = self.router,
            .router_bias = bias,
            .experts_bank = .{ .exl3 = .{
                .up = .{
                    .trellis = try g.contiguous(try g.sliceAxis(up_tr, 0, EP, E)),
                    .suh = try g.contiguous(try g.sliceAxis(self.up_su, 0, EP, E)),
                    .svh = try g.contiguous(try g.sliceAxis(self.up_sv, 0, EP, E)),
                },
                .down = .{
                    .trellis = try g.contiguous(try g.sliceAxis(dn_tr, 0, EP, E)),
                    .suh = try g.contiguous(try g.sliceAxis(self.dn_su, 0, EP, E)),
                    .svh = try g.contiguous(try g.sliceAxis(self.dn_sv, 0, EP, E)),
                },
                .tile_major = tile_major,
            } },
            .expert_output_norm = try g.contiguous(try g.sliceAxis(self.exp_norm, 0, EP, E)),
            .ones_h = self.ones_h,
            .shared_up = .{ .w = try g.contiguous(try g.sliceAxis(self.sh_up, 1, sh_half, SH_I)) },
            .shared_down = .{ .w = try g.contiguous(try g.sliceAxis(self.sh_dn, 0, sh_half, SH_I)) },
            .shared_norm = self.sh_norm,
            .top_k = K,
            .experts = E,
            .inter = INTER,
            .ep_start = EP,
            .ep_count = EP,
            .route_scale = 2.8284271247461903,
            .dist = fd.opsFor(1),
        };
        const y_ep = try mlp.Moe.forward(&r1_w, &ctx, x);

        const solo_f = try evalAsF32(self.g.s, y_solo, a);
        defer a.free(solo_f);
        const ep_f = try evalAsF32(self.g.s, y_ep, a);
        defer a.free(ep_f);
        try testing.expectEqual(solo_f.len, ep_f.len);
        var max_diff: f32 = 0.0;
        var max_abs: f32 = 0.0;
        for (solo_f, ep_f) |sv, ev| {
            try testing.expect(!std.math.isNan(sv) and !std.math.isInf(sv));
            try testing.expect(!std.math.isNan(ev) and !std.math.isInf(ev));
            max_diff = @max(max_diff, @abs(sv - ev));
            max_abs = @max(max_abs, @abs(sv));
        }
        try testing.expect(max_abs > 1e-3);
        return max_diff / @max(max_abs, 1.0);
    }
};

test "ergo gpu: EP2 matches SOLO on bs=1 with all-remote (0 local), all-local, and mixed routing" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const a = testing.allocator;
    var fix = try MoeFixture.init(a, s, 0xE260_0001);
    defer fix.deinit();

    var prng = std.Random.DefaultPrng.init(0xBEEF_0001);
    const x_buf = try randF32(a, &prng, @intCast(MoeFixture.H), 0.8);
    defer a.free(x_buf);
    const x = try fix.g.astype(try fix.g.fromSlice(f32, x_buf, &.{ 1, 1, MoeFixture.H }), .bfloat16);

    // 3 routing regimes: all on rank 1 (rank 0 has 0/8), all on rank 0 (rank 1 has 0/8), mixed.
    var b_all_r1: [MoeFixture.E]f32 = @splat(-50.0);
    for (MoeFixture.EP..MoeFixture.E) |i| b_all_r1[i] = 50.0;
    var b_all_r0: [MoeFixture.E]f32 = @splat(-50.0);
    for (0..MoeFixture.EP) |i| b_all_r0[i] = 50.0;
    const b_mixed: [MoeFixture.E]f32 = @splat(0.0);

    for ([_][MoeFixture.E]f32{ b_all_r1, b_all_r0, b_mixed }) |b_arr| {
        const bias = try fix.g.fromSlice(f32, &b_arr, &.{MoeFixture.E});
        for ([_]bool{ true, false }) |tm| {
            const rel = try fix.runCase(a, x, bias, tm);
            try testing.expect(rel < 0.03);
        }
    }
}

test "ergo gpu: EP2 matches SOLO across bs=9 (DSpark verify), bs=64 (prefill), and B=2 S=3 (batched)" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const a = testing.allocator;
    var fix = try MoeFixture.init(a, s, 0xE260_0002);
    defer fix.deinit();

    var prng = std.Random.DefaultPrng.init(0xBEEF_0002);
    const b_mixed: [MoeFixture.E]f32 = @splat(0.0);
    const bias_mixed = try fix.g.fromSlice(f32, &b_mixed, &.{MoeFixture.E});
    // Also test all-remote on bs=9 (so buildGpuWindowTable produces 0 live windows on rank 0!).
    var b_all_r1: [MoeFixture.E]f32 = @splat(-50.0);
    for (MoeFixture.EP..MoeFixture.E) |i| b_all_r1[i] = 50.0;
    const bias_r1 = try fix.g.fromSlice(f32, &b_all_r1, &.{MoeFixture.E});

    const shapes = [_][2]c_int{ .{ 1, 9 }, .{ 1, 64 }, .{ 2, 3 } };
    for (shapes) |sh| {
        const x_buf = try randF32(a, &prng, @intCast(sh[0] * sh[1] * MoeFixture.H), 0.8);
        defer a.free(x_buf);
        const x = try fix.g.astype(try fix.g.fromSlice(f32, x_buf, &.{ sh[0], sh[1], MoeFixture.H }), .bfloat16);
        for ([_]Array{ bias_mixed, bias_r1 }) |bias| {
            for ([_]bool{ true, false }) |tm| {
                const rel = try fix.runCase(a, x, bias, tm);
                try testing.expect(rel < 0.03);
            }
        }
    }
}

/// One EXL3 projection `[in_dim] -> [out_dim]`: 9, 12 and 16 rows through `linear.linear` against each row alone. The rows
/// arm must be what serves them (NAX geometry, rows within `maxRowsFor`), or the check would pass on the GEMM fallback.
fn expectNaxRows(g: *Graph, s: mlx.mlx_stream, a: std.mem.Allocator, prng: *std.Random.DefaultPrng, in_dim: c_int, out_dim: c_int, want_fold: bool, want_kph_over_1: bool) !void {
    const n_pack: c_int = 64;
    const tr_raw = try randU16(a, prng, @intCast(@divExact(in_dim, 16) * @divExact(out_dim, 16) * n_pack));
    defer a.free(tr_raw);
    const su_raw = try randF32(a, prng, @intCast(in_dim), 0.5);
    defer a.free(su_raw);
    const sv_raw = try randF32(a, prng, @intCast(out_dim), 0.5);
    defer a.free(sv_raw);

    const tr = try fromU16(g, tr_raw, &.{ 1, @divExact(in_dim, 16), @divExact(out_dim, 16), n_pack });
    const su = try g.astype(try g.fromSlice(f32, su_raw, &.{ 1, in_dim }), .float16);
    const sv = try g.astype(try g.fromSlice(f32, sv_raw, &.{ 1, out_dim }), .float16);
    const proj: sushi_exl3.Proj = .{ .trellis = tr, .suh = su, .svh = sv };

    for ([_]c_int{ 9, 12, 16 }) |rows| {
        // `linear.run`'s own choice: the rows arm when `rows` is within the geometry's cap
        const geom = sushi_exl3.project_rows.rowsGeometry(in_dim, out_dim, rows, 1);
        try testing.expect(geom.nax);
        try testing.expect(sushi_exl3.linear.force_arm == null);
        try testing.expect(rows <= sushi_exl3.project_rows.maxRowsFor(geom));
        try testing.expectEqual(want_fold, geom.tgrp == 4 and geom.nsplit == 1);
        try testing.expectEqual(want_kph_over_1, geom.kph > 1);

        const x_raw = try randF32(a, prng, @intCast(rows * in_dim), 0.8);
        defer a.free(x_raw);
        const x = try g.astype(try g.fromSlice(f32, x_raw, &.{ rows, in_dim }), .bfloat16);
        const y_multi = try g.adopt(try sushi_exl3.linear.linear(s, x, proj, .mul1));
        const multi_f = try evalAsF32(s, y_multi, a);
        defer a.free(multi_f);

        for (0..@intCast(rows)) |r_i| {
            const r_c: c_int = @intCast(r_i);
            const xr = try g.contiguous(try g.sliceAxis(x, 0, r_c, r_c + 1));
            const yr = try g.adopt(try sushi_exl3.linear.linear(s, xr, proj, .mul1));
            const ref_f = try evalAsF32(s, yr, a);
            defer a.free(ref_f);
            const got_row = multi_f[r_i * @as(usize, @intCast(out_dim)) ..][0..@intCast(out_dim)];
            var max_diff: f32 = 0.0;
            var max_abs: f32 = 0.0;
            for (ref_f, got_row) |rv, gv| {
                try testing.expect(!std.math.isNan(gv) and !std.math.isInf(gv));
                max_diff = @max(max_diff, @abs(rv - gv));
                max_abs = @max(max_abs, @abs(rv));
            }
            try testing.expect(max_diff / @max(max_abs, 1.0) < 0.03);
        }
    }
}

test "ergo gpu: EXL3 projectRows NAX rows 9..16 matches single-row reference on every store path" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    // Without NAX, 9..16 rows ride the sorted GEMM and this would pass without touching the rows kernel.
    if (!sushi_exl3.kernels.gemmNaxOn()) return error.SkipZigTest;
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xE260_0003);
    var g = Graph.init(a, s);
    defer g.deinit();

    // 256 x 256: nsplit 2, one k slice per threadgroup, no fold (the shape this test always ran)
    try expectNaxRows(&g, s, a, &prng, 256, 256, false, false);
    // 256 x 131072 (Ergo's own LM head class, 1024 output blocks): FOLD, kph 1: the fold's store of rows 8..15
    try expectNaxRows(&g, s, a, &prng, 256, 131072, true, false);
    // 1280 x 32768, a NAX-tuned linear of sushi_ds41: FOLD with kph 4, the cap's 32 KiB threadgroup budget at 16 rows
    try expectNaxRows(&g, s, a, &prng, 1280, 32768, true, true);
    // 8192 x 5120, a NAX-tuned linear of sushi_ds41: kph 2 with a k split (KPARTS > 1, the partials store of rows 8..15)
    try expectNaxRows(&g, s, a, &prng, 8192, 5120, false, true);
}

//! MLX-free + GPU parity tests for qwen4_hint8 (filter: "qwen4_hint8:" / "gpu-q4h8:").

const std = @import("std");
const testing = std.testing;
const kit = @import("mlx_serve");
const own = kit.own;
const mlx = kit.mlx;
const tnx = @import("turbonax");
const h8l = @import("hint8_linear.zig");
const h8m = @import("hint8_moe.zig");
const hc = @import("hc.zig");
const gdn = @import("gdn.zig");
const attn = @import("attn.zig");
const mtp = @import("mtp.zig");
const cfg_mod = @import("../config.zig");
const cmm = @import("common.zig");
const ple = @import("ple.zig");
const ple_table = @import("ple_table.zig");
const gdn_dec = kit.blocks.gdn.decode;
const gdn_fused = kit.blocks.gdn.decode_fused;
const row_attn = kit.blocks.attention.row_attn;
const dflash2 = @import("dflash2.zig");
const abi = kit.abi.plugin;

fn makeRandBf16(seed: u64, shape: []const c_int, scale: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    var total: usize = 1;
    for (shape) |d| total *= @intCast(d);
    const buf = try std.heap.c_allocator.alloc(f32, total);
    defer std.heap.c_allocator.free(buf);
    for (buf) |*v| v.* = (rnd.float(f32) * 2.0 - 1.0) * scale;
    var f_arr = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
    defer own.drop(&f_arr);
    var bf = mlx.mlx_array_new();
    defer own.drop(&bf);
    try mlx.check(mlx.mlx_astype(&bf, f_arr, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(bf));
    return own.take(&bf).unwrap();
}

fn readF32(arr: mlx.mlx_array, s: mlx.mlx_stream) ![]f32 {
    var f32_a = mlx.mlx_array_new();
    defer own.drop(&f32_a);
    try mlx.check(mlx.mlx_astype(&f32_a, arr, .float32, s));
    var c_a = mlx.mlx_array_new();
    defer own.drop(&c_a);
    try mlx.check(mlx.mlx_contiguous(&c_a, f32_a, false, s));
    try mlx.check(mlx.mlx_array_eval(c_a));
    const n = mlx.mlx_array_size(c_a);
    const ptr = mlx.mlx_array_data_float32(c_a) orelse return error.Unreadable;
    const out = try std.heap.c_allocator.alloc(f32, n);
    @memcpy(out, ptr[0..n]);
    return out;
}

fn cosine(a: []const f32, b: []const f32) f64 {
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (a, b) |x, y| {
        const xf: f64 = x;
        const yf: f64 = y;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    return dot / (@sqrt(na * nb) + 1e-30);
}

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    var m: f32 = 0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > m) m = d;
    }
    return m;
}

test "qwen4_hint8: NgramHash produces non-trivial prime vocab and row ids" {
    const h = try ple_table.NgramHash.init(248320, 3, 8, 10_000_000, 512, 1234, 0, 248044);
    try testing.expectEqual(@as(u32, 16), h.n_heads);
    try testing.expectEqual(@as(i64, 0), h.offsets[0]);
    try testing.expectEqual(@as(i64, 10_000_019), h.vocab[0]);
    try testing.expectEqual(@as(i64, 23703573157769), h.multipliers[0]);
    var out: [32]i64 = undefined;
    h.rowIds(&[_]u32{ 248044, 248044 }, &[_]u32{ 100, 200 }, &out);
    for (out, 0..) |r, i| {
        const hh = i % 16;
        try testing.expect(r >= h.offsets[hh] and r < h.offsets[hh] + h.vocab[hh]);
    }
}

test "qwen4_hint8: isUnusedModelKey keeps mtp.* weights" {
    try testing.expect(!ple_table.isUnusedModelKey("mtp.fc_embedding.weight"));
    try testing.expect(!ple_table.isUnusedModelKey("mtp.layers.0.self_attn.q_proj.weight"));
    try testing.expect(ple_table.isUnusedModelKey("model.visual.patch_embed.weight"));
    try testing.expect(ple_table.isUnusedModelKey("visual.blocks.0.attn.qkv.weight"));
}

test "gpu-q4h8: 2D HINT8 B256F GEMV and NAX GEMM match BF16 reference" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const k: c_int = 2048;
    const n: c_int = 1024;
    const fmt = tnx.hint8Format(@intCast(k)).?;

    var w_bf = try makeRandBf16(101, &[_]c_int{ n, k }, 0.2, s);
    defer own.drop(&w_bf);
    var qw = try tnx.quantizeI8(w_bf, fmt, .w, s);
    defer qw.deinit();
    var w_t = mlx.mlx_array_new();
    defer own.drop(&w_t);
    try mlx.check(mlx.mlx_transpose(&w_t, w_bf, s));

    const lw_h8: h8l.LinearWeight = .{ .hint8 = .{ .q = qw.q, .s = qw.s, .fmt = fmt, .rows = @intCast(n), .cols = @intCast(k) } };
    const lw_bf: h8l.LinearWeight = .{ .bf16 = w_t };

    for ([_]c_int{ 1, 4, 16, 32, 64 }) |m| {
        var x = try makeRandBf16(@intCast(200 + m), &[_]c_int{ 1, m, k }, 0.5, s);
        defer own.drop(&x);
        var ac: h8l.ActCache = .{};
        defer ac.deinit();

        var y_h8 = try h8l.matmul(x, &lw_h8, &ac, s);
        defer own.drop(&y_h8);
        var y_ref = try h8l.matmul(x, &lw_bf, null, s);
        defer own.drop(&y_ref);

        const a = try readF32(y_h8, s);
        defer std.heap.c_allocator.free(a);
        const b = try readF32(y_ref, s);
        defer std.heap.c_allocator.free(b);
        const cos = cosine(a, b);
        try testing.expect(cos > 0.999);
    }
}

test "gpu-q4h8: 2D HINT8 K=256 RF W8A16 HW NAX GEMV and GEMM match BF16 reference" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const k: c_int = 256;
    const n: c_int = 8192;
    const fmt = tnx.hint8Format(@intCast(k)).?;

    var w_bf = try makeRandBf16(301, &[_]c_int{ n, k }, 0.2, s);
    defer own.drop(&w_bf);
    var qw = try tnx.quantizeI8(w_bf, fmt, .w, s);
    defer qw.deinit();
    var w_t = mlx.mlx_array_new();
    defer own.drop(&w_t);
    try mlx.check(mlx.mlx_transpose(&w_t, w_bf, s));

    const lw_h8: h8l.LinearWeight = .{ .hint8 = .{ .q = qw.q, .s = qw.s, .fmt = fmt, .rows = @intCast(n), .cols = @intCast(k) } };
    const lw_bf: h8l.LinearWeight = .{ .bf16 = w_t };

    for ([_]c_int{ 1, 8, 32 }) |m| {
        var x = try makeRandBf16(@intCast(400 + m), &[_]c_int{ m, k }, 0.5, s);
        defer own.drop(&x);
        var y_h8 = try h8l.matmul(x, &lw_h8, null, s);
        defer own.drop(&y_h8);
        var y_ref = try h8l.matmul(x, &lw_bf, null, s);
        defer own.drop(&y_ref);

        const a = try readF32(y_h8, s);
        defer std.heap.c_allocator.free(a);
        const b = try readF32(y_ref, s);
        defer std.heap.c_allocator.free(b);
        const cos = cosine(a, b);
        try testing.expect(cos > 0.999);
    }
}

test "gpu-q4h8: 3D HINT8 MoE decode gather-GEMV and prefill coop GEMM match BF16 gather_mm" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const e: c_int = 16;
    const k: c_int = 2048;
    const inter: c_int = 512;
    const topk: c_int = 8;
    const fmt_k = tnx.hint8Format(@intCast(k)).?;
    const fmt_i = tnx.hint8Format(@intCast(inter)).?;

    var gu_bf = try makeRandBf16(501, &[_]c_int{ e, inter * 2, k }, 0.15, s);
    defer own.drop(&gu_bf);
    var dn_bf = try makeRandBf16(502, &[_]c_int{ e, k, inter }, 0.15, s);
    defer own.drop(&dn_bf);

    // Quantize each expert via 2D quantizeI8 and build WS in [E, N, K/256] layout.
    var gu_2d = mlx.mlx_array_new();
    defer own.drop(&gu_2d);
    try mlx.check(mlx.mlx_reshape(&gu_2d, gu_bf, &[_]c_int{ e * inter * 2, k }, 2, s));
    var q_gu = try tnx.quantizeI8(gu_2d, fmt_k, .w, s);
    defer q_gu.deinit();
    var gu_q3 = mlx.mlx_array_new();
    defer own.drop(&gu_q3);
    try mlx.check(mlx.mlx_reshape(&gu_q3, q_gu.q, &[_]c_int{ e, inter * 2, k }, 3, s));
    var gu_s3_raw = mlx.mlx_array_new();
    defer own.drop(&gu_s3_raw);
    try mlx.check(mlx.mlx_reshape(&gu_s3_raw, q_gu.s, &[_]c_int{ @divExact(k, 256), e, inter * 2 }, 3, s));
    var gu_s3_tr = mlx.mlx_array_new();
    defer own.drop(&gu_s3_tr);
    try mlx.check(mlx.mlx_transpose_axes(&gu_s3_tr, gu_s3_raw, &[_]c_int{ 1, 2, 0 }, 3, s));
    var gu_s3 = mlx.mlx_array_new();
    defer own.drop(&gu_s3);
    try mlx.check(mlx.mlx_contiguous(&gu_s3, gu_s3_tr, true, s));

    var dn_2d = mlx.mlx_array_new();
    defer own.drop(&dn_2d);
    try mlx.check(mlx.mlx_reshape(&dn_2d, dn_bf, &[_]c_int{ e * k, inter }, 2, s));
    var q_dn = try tnx.quantizeI8(dn_2d, fmt_i, .w, s);
    defer q_dn.deinit();
    var dn_q3 = mlx.mlx_array_new();
    defer own.drop(&dn_q3);
    try mlx.check(mlx.mlx_reshape(&dn_q3, q_dn.q, &[_]c_int{ e, k, inter }, 3, s));
    var dn_s3_raw = mlx.mlx_array_new();
    defer own.drop(&dn_s3_raw);
    try mlx.check(mlx.mlx_reshape(&dn_s3_raw, q_dn.s, &[_]c_int{ @divExact(inter, 256), e, k }, 3, s));
    var dn_s3_tr = mlx.mlx_array_new();
    defer own.drop(&dn_s3_tr);
    try mlx.check(mlx.mlx_transpose_axes(&dn_s3_tr, dn_s3_raw, &[_]c_int{ 1, 2, 0 }, 3, s));
    var dn_s3 = mlx.mlx_array_new();
    defer own.drop(&dn_s3);
    try mlx.check(mlx.mlx_contiguous(&dn_s3, dn_s3_tr, true, s));

    var gu_t = mlx.mlx_array_new();
    defer own.drop(&gu_t);
    try mlx.check(mlx.mlx_transpose_axes(&gu_t, gu_bf, &[_]c_int{ 0, 2, 1 }, 3, s));
    var dn_t = mlx.mlx_array_new();
    defer own.drop(&dn_t);
    try mlx.check(mlx.mlx_transpose_axes(&dn_t, dn_bf, &[_]c_int{ 0, 2, 1 }, 3, s));

    const h8_routed = @FieldType(h8m.RoutedExperts, "hint8"){
        .gate_up_q = gu_q3,
        .gate_up_s = gu_s3,
        .down_q = dn_q3,
        .down_s = dn_s3,
    };
    const bf_routed = @FieldType(h8m.RoutedExperts, "bf16"){
        .gate_up_nk = gu_bf,
        .down_nk = dn_bf,
    };

    var prng = std.Random.DefaultPrng.init(777);
    const rnd = prng.random();
    for ([_]c_int{ 1, 4, 32 }) |m| {
        var x = try makeRandBf16(@intCast(600 + m), &[_]c_int{ m, k }, 0.5, s);
        defer own.drop(&x);

        const idx_host = try std.heap.c_allocator.alloc(i32, @intCast(m * topk));
        defer std.heap.c_allocator.free(idx_host);
        const sc_host = try std.heap.c_allocator.alloc(f32, @intCast(m * topk));
        defer std.heap.c_allocator.free(sc_host);
        for (0..@intCast(m)) |r| {
            var sum_w: f32 = 0;
            for (0..@intCast(topk)) |t_i| {
                idx_host[r * @as(usize, @intCast(topk)) + t_i] = @intCast((r * 3 + t_i * 2) % @as(usize, @intCast(e)));
                const v = 0.2 + rnd.float(f32);
                sc_host[r * @as(usize, @intCast(topk)) + t_i] = v;
                sum_w += v;
            }
            for (0..@intCast(topk)) |t_i| sc_host[r * @as(usize, @intCast(topk)) + t_i] /= sum_w;
        }
        var inds = mlx.mlx_array_new_data(idx_host.ptr, &[_]c_int{ m, topk }, 2, .int32);
        defer own.drop(&inds);
        var sc32 = mlx.mlx_array_new_data(sc_host.ptr, &[_]c_int{ m, topk }, 2, .float32);
        defer own.drop(&sc32);
        var scores = mlx.mlx_array_new();
        defer own.drop(&scores);
        try mlx.check(mlx.mlx_astype(&scores, sc32, .bfloat16, s));

        var ac: h8l.ActCache = .{};
        defer ac.deinit();
        var y_h8 = try h8m.forwardRoutedHint8(x, inds, scores, &h8_routed, &ac, e, topk, k, inter, .bfloat16, s);
        defer own.drop(&y_h8);
        var y_ref = try h8m.forwardRoutedBf16(x, inds, scores, &bf_routed, k, inter, e, null, 1, s);
        defer own.drop(&y_ref);

        const a = try readF32(y_h8, s);
        defer std.heap.c_allocator.free(a);
        const b = try readF32(y_ref, s);
        defer std.heap.c_allocator.free(b);
        const cos = cosine(a, b);
        if (!(cos > 0.998)) {
            std.debug.print("Test3 H8 vs BF16 fail m={d} cos={d:.6}\n", .{ m, cos });
            return error.TestUnexpectedResult;
        }

        if (m <= 4) {
            var x4 = mlx.mlx_array_new();
            defer own.drop(&x4);
            try mlx.check(mlx.mlx_reshape(&x4, x, &[_]c_int{ m, 1, 1, k }, 4, s));
            var empty = mlx.mlx_array_new();
            defer own.drop(&empty);
            var gu_mm = mlx.mlx_array_new();
            defer own.drop(&gu_mm);
            try mlx.check(mlx.mlx_gather_mm(&gu_mm, x4, gu_t, empty, inds, false, s));
            var gu3 = mlx.mlx_array_new();
            defer own.drop(&gu3);
            try mlx.check(mlx.mlx_reshape(&gu3, gu_mm, &[_]c_int{ m, topk, inter * 2 }, 3, s));
            const st3 = [_]c_int{ 1, 1, 1 };
            var g_sl = mlx.mlx_array_new();
            defer own.drop(&g_sl);
            try mlx.check(mlx.mlx_slice(&g_sl, gu3, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ m, topk, inter }, 3, &st3, 3, s));
            var u_sl = mlx.mlx_array_new();
            defer own.drop(&u_sl);
            try mlx.check(mlx.mlx_slice(&u_sl, gu3, &[_]c_int{ 0, 0, inter }, 3, &[_]c_int{ m, topk, inter * 2 }, 3, &st3, 3, s));
            var act_ref = try h8m.swigluUnclamped(g_sl, u_sl, s);
            defer own.drop(&act_ref);
            var act4 = mlx.mlx_array_new();
            defer own.drop(&act4);
            try mlx.check(mlx.mlx_reshape(&act4, act_ref, &[_]c_int{ m, topk, 1, inter }, 4, s));
            var dn_mm = mlx.mlx_array_new();
            defer own.drop(&dn_mm);
            try mlx.check(mlx.mlx_gather_mm(&dn_mm, act4, dn_t, empty, inds, false, s));
            var dn3 = mlx.mlx_array_new();
            defer own.drop(&dn3);
            try mlx.check(mlx.mlx_reshape(&dn3, dn_mm, &[_]c_int{ m, topk, k }, 3, s));
            var w3 = mlx.mlx_array_new();
            defer own.drop(&w3);
            try mlx.check(mlx.mlx_reshape(&w3, scores, &[_]c_int{ m, topk, 1 }, 3, s));
            var wtd = mlx.mlx_array_new();
            defer own.drop(&wtd);
            try mlx.check(mlx.mlx_multiply(&wtd, dn3, w3, s));
            var bf_gmm = mlx.mlx_array_new();
            defer own.drop(&bf_gmm);
            try mlx.check(mlx.mlx_sum_axis(&bf_gmm, wtd, 1, false, s));
            const c_gmm = try readF32(bf_gmm, s);
            defer std.heap.c_allocator.free(c_gmm);
            const cos_gmm = cosine(b, c_gmm);
            if (!(cos_gmm > 0.9999)) {
                std.debug.print("Test3 bf16_moe vs gather_mm fail m={d} cos_gmm={d:.6}\n", .{ m, cos_gmm });
                return error.TestUnexpectedResult;
            }

            // Parity check for fused shared-add BF16 Stage-2 (moeGemvBf16Stage2WsumShared)
            var inds_u32 = mlx.mlx_array_new();
            defer own.drop(&inds_u32);
            var inds_flat = mlx.mlx_array_new();
            defer own.drop(&inds_flat);
            try mlx.check(mlx.mlx_reshape(&inds_flat, inds, &[_]c_int{m * topk}, 1, s));
            try mlx.check(mlx.mlx_astype(&inds_u32, inds_flat, .uint32, s));
            var s1_act = try tnx.bf16_moe.moeGemvBf16Stage1Swiglu(x, bf_routed.gate_up_nk, inds_u32, m * topk, inter, k, topk, s);
            defer own.drop(&s1_act);
            var sh_down = try makeRandBf16(@intCast(310 + m), &[_]c_int{ m, k }, 0.3, s);
            defer own.drop(&sh_down);
            var sh_gate = try makeRandBf16(@intCast(320 + m), &[_]c_int{ m, 1 }, 0.5, s);
            defer own.drop(&sh_gate);
            var y_sh_fus = try tnx.bf16_moe.moeGemvBf16Stage2WsumShared(s1_act, bf_routed.down_nk, inds_u32, scores, sh_down, sh_gate, m, k, inter, topk, s);
            defer own.drop(&y_sh_fus);
            var sh_sig = mlx.mlx_array_new();
            defer own.drop(&sh_sig);
            try mlx.check(mlx.mlx_sigmoid(&sh_sig, sh_gate, s));
            var sh_gated = mlx.mlx_array_new();
            defer own.drop(&sh_gated);
            try mlx.check(mlx.mlx_multiply(&sh_gated, sh_down, sh_sig, s));
            var y_sh_ref = mlx.mlx_array_new();
            defer own.drop(&y_sh_ref);
            try mlx.check(mlx.mlx_add(&y_sh_ref, y_ref, sh_gated, s));
            const got_sh = try readF32(y_sh_fus, s);
            defer std.heap.c_allocator.free(got_sh);
            const ref_sh = try readF32(y_sh_ref, s);
            defer std.heap.c_allocator.free(ref_sh);
            const cos_sh = cosine(got_sh, ref_sh);
            if (!(cos_sh > 0.9999)) {
                std.debug.print("Test3 bf16_moe shared fail m={d} cos={d:.6}\n", .{ m, cos_sh });
                return error.TestUnexpectedResult;
            }
        }
    }
}

test "gpu-q4h8: Python HINT8 converter matches TurboNAX quantizeI8 (QWEN4_ORACLE_FILE)" {
    const path = std.c.getenv("QWEN4_ORACLE_FILE") orelse return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(map);
    var meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta);
    const cpu_s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu_s);
    try mlx.check(mlx.mlx_load_safetensors(&map, &meta, path, cpu_s));

    inline for (.{ "b256f", "rf" }) |tag| {
        var x = mlx.mlx_array_new();
        defer own.drop(&x);
        var q_py = mlx.mlx_array_new();
        defer own.drop(&q_py);
        var s_py = mlx.mlx_array_new();
        defer own.drop(&s_py);
        try mlx.check(mlx.mlx_map_string_to_array_get(&x, map, tag ++ ".x"));
        try mlx.check(mlx.mlx_map_string_to_array_get(&q_py, map, tag ++ ".q"));
        try mlx.check(mlx.mlx_map_string_to_array_get(&s_py, map, tag ++ ".s"));

        const k: usize = @intCast(mlx.getShape(x)[1]);
        const fmt = tnx.hint8Format(k).?;
        var q_tnx = try tnx.quantizeI8(x, fmt, .w, s);
        defer q_tnx.deinit();

        const qp_f = try readF32(q_py, s);
        defer std.heap.c_allocator.free(qp_f);
        const qt_f = try readF32(q_tnx.q, s);
        defer std.heap.c_allocator.free(qt_f);
        var max_q_diff: f32 = 0;
        for (qp_f, qt_f) |a, b| max_q_diff = @max(max_q_diff, @abs(a - b));
        try testing.expectEqual(@as(f32, 0), max_q_diff);

        const sp_f = try readF32(s_py, s);
        defer std.heap.c_allocator.free(sp_f);
        const st_f = try readF32(q_tnx.s, s);
        defer std.heap.c_allocator.free(st_f);
        var max_rel_s: f32 = 0;
        for (sp_f, st_f) |a, b| max_rel_s = @max(max_rel_s, @abs(a - b) / @max(@abs(b), 1e-20));
        try testing.expect(max_rel_s < 1e-6);
    }
}

test "gpu-q4h8: mlx_fast_rope scale=ratio offset=nb_cached matches positions 4*(nb_cached + i)" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const n_new: usize = 6;
    const idx_hd: usize = 128;
    const rope_dims: usize = 64;
    const half: usize = rope_dims / 2;
    const ratio: c_int = 4;
    const nb_cached: c_int = 5;
    const rope_theta: f32 = 1_000_000.0;

    var x = try makeRandBf16(901, &[_]c_int{ 1, 1, @intCast(n_new), @intCast(idx_hd) }, 0.5, s);
    defer own.drop(&x);

    const rope_base = mlx.mlx_optional_float{ .value = rope_theta, .has_value = true };
    const none_freqs = mlx.mlx_array{};
    var y = mlx.mlx_array_new();
    defer own.drop(&y);
    try mlx.check(mlx.mlx_fast_rope(&y, x, @intCast(rope_dims), false, rope_base, @floatFromInt(ratio), nb_cached, none_freqs, s));

    const x_f = try readF32(x, s);
    defer std.heap.c_allocator.free(x_f);
    const y_f = try readF32(y, s);
    defer std.heap.c_allocator.free(y_f);

    var max_err: f32 = 0;
    for (0..n_new) |i| {
        const pos: f64 = @floatFromInt((nb_cached + @as(c_int, @intCast(i))) * ratio);
        const row = i * idx_hd;
        for (0..half) |j| {
            const inv_freq = 1.0 / std.math.pow(f64, rope_theta, @as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(rope_dims)));
            const ang = pos * inv_freq;
            const c_v: f32 = @floatCast(@cos(ang));
            const s_v: f32 = @floatCast(@sin(ang));
            const x0 = x_f[row + j];
            const x1 = x_f[row + half + j];
            const r0 = x0 * c_v - x1 * s_v;
            const r1 = x0 * s_v + x1 * c_v;
            max_err = @max(max_err, @abs(y_f[row + j] - r0));
            max_err = @max(max_err, @abs(y_f[row + half + j] - r1));
        }
        for (rope_dims..idx_hd) |j| {
            max_err = @max(max_err, @abs(y_f[row + j] - x_f[row + j]));
        }
    }
    try testing.expect(max_err < 1e-2);
}

test "gpu-q4h8: joinWeights preserves HINT8 B256F matmul outputs across M=1,4,32" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const k: c_int = 2048;
    const n1: c_int = 512;
    const n2: c_int = 256;
    const fmt = tnx.hint8Format(@intCast(k)).?;

    var w1 = try makeRandBf16(1001, &[_]c_int{ n1, k }, 0.2, s);
    defer own.drop(&w1);
    var w2 = try makeRandBf16(1002, &[_]c_int{ n2, k }, 0.2, s);
    defer own.drop(&w2);
    var qw1 = try tnx.quantizeI8(w1, fmt, .w, s);
    defer qw1.deinit();
    var qw2 = try tnx.quantizeI8(w2, fmt, .w, s);
    defer qw2.deinit();

    const lw1: h8l.LinearWeight = .{ .hint8 = .{ .q = qw1.q, .s = qw1.s, .fmt = fmt, .rows = @intCast(n1), .cols = @intCast(k) } };
    const lw2: h8l.LinearWeight = .{ .hint8 = .{ .q = qw2.q, .s = qw2.s, .fmt = fmt, .rows = @intCast(n2), .cols = @intCast(k) } };
    var joined = try h8l.joinWeights(std.heap.c_allocator, &[_]h8l.LinearWeight{ lw1, lw2 }, s);
    defer joined.deinit();

    for ([_]c_int{ 1, 4, 32 }) |m| {
        var x = try makeRandBf16(@intCast(1100 + m), &[_]c_int{ 1, m, k }, 0.5, s);
        defer own.drop(&x);
        var y_j = try h8l.matmul(x, &joined, null, s);
        defer own.drop(&y_j);
        var y1 = try h8l.matmul(x, &lw1, null, s);
        defer own.drop(&y1);
        var y2 = try h8l.matmul(x, &lw2, null, s);
        defer own.drop(&y2);

        const parts = [_]mlx.mlx_array{ y1, y2 };
        const vec = mlx.mlx_vector_array_new_data(&parts, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        var y_cat = mlx.mlx_array_new();
        defer own.drop(&y_cat);
        try mlx.check(mlx.mlx_concatenate_axis(&y_cat, vec, 2, s));

        const a = try readF32(y_j, s);
        defer std.heap.c_allocator.free(a);
        const b = try readF32(y_cat, s);
        defer std.heap.c_allocator.free(b);
        try testing.expect(cosine(a, b) > 0.9999);
    }
}

test "gpu-q4h8: hcReadPending and hcWriteOrDefer match hcRead and hcWrite" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const c: cfg_mod.Config = .{};
    const hc_cnt: c_int = @intCast(c.hc_count);
    const hidden: c_int = @intCast(c.hidden_size);
    const low: c_int = @intCast(c.hc_lowrank);

    const makeHc = struct {
        fn build(seed: u64, st: mlx.mlx_stream) !hc.HcWeights {
            var nw = try makeRandBf16(seed, &[_]c_int{ 4, 2048 }, 0.5, st);
            defer own.drop(&nw);
            var dw = try makeRandBf16(seed + 1, &[_]c_int{ low, 8192 }, 0.05, st);
            defer own.drop(&dw);
            var uw = try makeRandBf16(seed + 2, &[_]c_int{ 8192, low }, 0.05, st);
            defer own.drop(&uw);
            var iw = try makeRandBf16(seed + 3, &[_]c_int{ 4, 8192 }, 0.05, st);
            defer own.drop(&iw);
            var dt = mlx.mlx_array_new();
            defer own.drop(&dt);
            try mlx.check(mlx.mlx_transpose(&dt, dw, st));
            own.drop(&dw);
            var ut = mlx.mlx_array_new();
            defer own.drop(&ut);
            try mlx.check(mlx.mlx_transpose(&ut, uw, st));
            own.drop(&uw);
            var it = mlx.mlx_array_new();
            defer own.drop(&it);
            try mlx.check(mlx.mlx_transpose(&it, iw, st));
            own.drop(&iw);
            return .{ .norm_w = own.take(&nw).unwrap(), .down = .{ .bf16 = own.take(&dt).unwrap() }, .up = .{ .bf16 = own.take(&ut).unwrap() }, .inject = .{ .bf16 = own.take(&it).unwrap() } };
        }
    }.build;

    var w1 = try makeHc(1200, s);
    defer w1.deinit();
    var w2 = try makeHc(1300, s);
    defer w2.deinit();

    var one = mlx.mlx_array_new_float(1.0);
    defer own.drop(&one);
    var one_bf = mlx.mlx_array_new();
    defer own.drop(&one_bf);
    try mlx.check(mlx.mlx_astype(&one_bf, one, .bfloat16, s));
    var ones_h = mlx.mlx_array_new();
    defer own.drop(&ones_h);
    try mlx.check(mlx.mlx_full(&ones_h, &[_]c_int{hidden}, 1, one_bf, .bfloat16, s));

    const seq_len: c_int = 32;
    var h0 = try makeRandBf16(1400, &[_]c_int{ 1, seq_len, hc_cnt * hidden }, 0.3, s);
    defer own.drop(&h0);
    var blk1 = try makeRandBf16(1401, &[_]c_int{ 1, seq_len, hidden }, 0.3, s);
    defer own.drop(&blk1);

    // Reference path
    var h_ref = mlx.mlx_array_new();
    defer own.drop(&h_ref);
    try mlx.check(mlx.mlx_array_set(&h_ref, h0));
    var r1_ref = try hc.hcRead(&c, &w1, h_ref, ones_h, 1, seq_len, s);
    defer r1_ref.deinit();
    {
        const nx = try hc.hcWrite(&c, h_ref, blk1, r1_ref.inj, 1, seq_len, s);
        own.drop(&h_ref);
        h_ref = nx;
    }
    var r2_ref = try hc.hcRead(&c, &w2, h_ref, ones_h, 1, seq_len, s);
    defer r2_ref.deinit();

    // Deferred/fused path
    var h_opt = mlx.mlx_array_new();
    defer own.drop(&h_opt);
    try mlx.check(mlx.mlx_array_set(&h_opt, h0));
    var pend: ?hc.HcPending = null;
    defer if (pend) |*pd| pd.deinit();
    var r1_opt = try hc.hcReadPending(&c, &h_opt, &w1, ones_h, 1, seq_len, &pend, s);
    defer r1_opt.deinit();
    try hc.hcWriteOrDefer(&c, &h_opt, blk1, r1_opt.inj, 1, seq_len, &w2, &pend, s);
    var r2_opt = try hc.hcReadPending(&c, &h_opt, &w2, ones_h, 1, seq_len, &pend, s);
    defer r2_opt.deinit();
    try hc.hcFlush(&c, &h_opt, 1, seq_len, &pend, s);

    const a = try readF32(r2_opt.mixed, s);
    defer std.heap.c_allocator.free(a);
    const b = try readF32(r2_ref.mixed, s);
    defer std.heap.c_allocator.free(b);
    try testing.expect(cosine(a, b) > 0.9999);
}

test "gpu-q4h8: tnx.hint8_hc and swigluRotHint8 parity" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    try tnx.qwen4.hc.runParityTests(s);

    const pairs: c_int = 10;
    const inter: c_int = 512;
    var y1 = try makeRandBf16(777, &[_]c_int{ pairs, 2 * inter }, 0.7, s);
    defer own.drop(&y1);

    var rot_fused = try tnx.hint8_moe_fused.swigluRotHint8(y1, .bfloat16, s);
    defer own.drop(&rot_fused);

    var gate_sl = mlx.mlx_array_new();
    defer own.drop(&gate_sl);
    var up_sl = mlx.mlx_array_new();
    defer own.drop(&up_sl);
    const g_start = [_]c_int{ 0, 0 };
    const g_stop = [_]c_int{ pairs, inter };
    const u_start = [_]c_int{ 0, inter };
    const u_stop = [_]c_int{ pairs, 2 * inter };
    const strides_2 = [_]c_int{ 1, 1 };
    try mlx.check(mlx.mlx_slice(&gate_sl, y1, &g_start, 2, &g_stop, 2, &strides_2, 2, s));
    try mlx.check(mlx.mlx_slice(&up_sl, y1, &u_start, 2, &u_stop, 2, &strides_2, 2, s));
    var sig = mlx.mlx_array_new();
    defer own.drop(&sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, gate_sl, s));
    var silu_g = mlx.mlx_array_new();
    defer own.drop(&silu_g);
    try mlx.check(mlx.mlx_multiply(&silu_g, gate_sl, sig, s));
    var act_ref = mlx.mlx_array_new();
    defer own.drop(&act_ref);
    try mlx.check(mlx.mlx_multiply(&act_ref, silu_g, up_sl, s));
    var rot_ref = try tnx.rotateHint8(act_ref, 256, .bfloat16, s);
    defer own.drop(&rot_ref);

    const a = try readF32(rot_fused, s);
    defer std.heap.c_allocator.free(a);
    const b = try readF32(rot_ref, s);
    defer std.heap.c_allocator.free(b);
    try testing.expect(cosine(a, b) > 0.9999);

    // Shared expert decode SwiGLU+H256 fusion parity (M=1, 3) against split SwiGLU + h8l.matmul
    var w_sdn = try makeHint8Linear(778, 2048, inter, s);
    defer w_sdn.deinit();
    for ([_]c_int{ 1, 3 }) |m_dec| {
        var s_gu = try makeRandBf16(780 + @as(u64, @intCast(m_dec)), &[_]c_int{ m_dec, 2 * inter }, 0.5, s);
        defer own.drop(&s_gu);
        var s_rot = try tnx.hint8_moe_fused.swigluRotHint8(s_gu, .bfloat16, s);
        defer own.drop(&s_rot);
        var y_fus = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(s_rot, w_sdn.hint8.q, w_sdn.hint8.s, .bfloat16, 4, s);
        defer own.drop(&y_fus);

        var g_sl = mlx.mlx_array_new();
        defer own.drop(&g_sl);
        var u_sl = mlx.mlx_array_new();
        defer own.drop(&u_sl);
        try mlx.check(mlx.mlx_slice(&g_sl, s_gu, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ m_dec, inter }, 2, &strides_2, 2, s));
        try mlx.check(mlx.mlx_slice(&u_sl, s_gu, &[_]c_int{ 0, inter }, 2, &[_]c_int{ m_dec, 2 * inter }, 2, &strides_2, 2, s));
        var sg_arr = mlx.mlx_array_new();
        defer own.drop(&sg_arr);
        try mlx.check(mlx.mlx_sigmoid(&sg_arr, g_sl, s));
        var sl_arr = mlx.mlx_array_new();
        defer own.drop(&sl_arr);
        try mlx.check(mlx.mlx_multiply(&sl_arr, g_sl, sg_arr, s));
        var act_arr = mlx.mlx_array_new();
        defer own.drop(&act_arr);
        try mlx.check(mlx.mlx_multiply(&act_arr, sl_arr, u_sl, s));
        var y_ref = try h8l.matmul(act_arr, &w_sdn, null, s);
        defer own.drop(&y_ref);

        const fy = try readF32(y_fus, s);
        defer std.heap.c_allocator.free(fy);
        const ry = try readF32(y_ref, s);
        defer std.heap.c_allocator.free(ry);
        try testing.expect(cosine(fy, ry) > 0.9999);
    }

    // Parallel W8A8 HC (hcNormQuantDecode + gemvI8B256SmallM + hcSiluRotUpMixWithInj) parity vs hcRead (M=1,3,4, with & without write/inj)
    {
        var c_hc: cfg_mod.Config = .{};
        c_hc.hc_count = 4;
        c_hc.hidden_size = 2048;
        c_hc.rms_norm_eps = 1e-6;
        const hc_cnt: c_int = 4;
        const hidden_hc: c_int = 2048;
        const k_w: c_int = hc_cnt * hidden_hc;
        var norm_w = try makeRandBf16(1810, &[_]c_int{ hc_cnt, hidden_hc }, 0.5, s);
        defer own.drop(&norm_w);
        var dw_lw = try makeHint8Linear(1811, 256, k_w, s);
        defer dw_lw.deinit();
        var uw_lw = try makeHint8Linear(1812, k_w, 256, s);
        defer uw_lw.deinit();
        var iw_arr = try makeRandBf16(1813, &[_]c_int{ hc_cnt, k_w }, 0.05, s);
        defer own.drop(&iw_arr);
        var iw_t = mlx.mlx_array_new();
        defer own.drop(&iw_t);
        try mlx.check(mlx.mlx_transpose(&iw_t, iw_arr, s));
        var w_inj = hc.HcWeights{ .norm_w = try makeRandBf16(1810, &[_]c_int{ hc_cnt, hidden_hc }, 0.5, s), .down = dw_lw, .up = uw_lw, .inject = .{ .bf16 = iw_t } };
        var w_noinj = hc.HcWeights{ .norm_w = norm_w, .down = dw_lw, .up = uw_lw, .inject = null };
        try hc.prepareUpJhs(&w_inj, @intCast(hc_cnt), @intCast(hidden_hc), s);
        defer own.drop(&w_inj.up_jhs_q);
        defer own.drop(&w_inj.up_jhs_s);
        try hc.prepareUpJhs(&w_noinj, @intCast(hc_cnt), @intCast(hidden_hc), s);
        defer own.drop(&w_noinj.up_jhs_q);
        defer own.drop(&w_noinj.up_jhs_s);

        var one_f = mlx.mlx_array_new_float(1.0);
        defer own.drop(&one_f);
        var one_bf = mlx.mlx_array_new();
        defer own.drop(&one_bf);
        try mlx.check(mlx.mlx_astype(&one_bf, one_f, .bfloat16, s));
        var ones_hc = mlx.mlx_array_new();
        defer own.drop(&ones_hc);
        try mlx.check(mlx.mlx_full(&ones_hc, &[_]c_int{hidden_hc}, 1, one_bf, .bfloat16, s));

        for ([_]c_int{ 1, 3, 4, 8 }) |m_hc| {
            var h_in = try makeRandBf16(1820 + @as(u64, @intCast(m_hc)), &[_]c_int{ 1, m_hc, k_w }, 0.3, s);
            defer own.drop(&h_in);
            var prev_out = try makeRandBf16(1830 + @as(u64, @intCast(m_hc)), &[_]c_int{ 1, m_hc, hidden_hc }, 0.3, s);
            defer own.drop(&prev_out);
            var prev_inj = try makeRandBf16(1840 + @as(u64, @intCast(m_hc)), &[_]c_int{ 1, m_hc, hc_cnt, 1 }, 0.5, s);
            defer own.drop(&prev_inj);

            // Case A: no pending write, with inject
            {
                var r_ref = try hc.hcRead(&c_hc, &w_inj, h_in, ones_hc, 1, m_hc, s);
                defer r_ref.deinit();
                var nqd = try tnx.qwen4.hc.hcNormQuantDecode(h_in, w_inj.norm_w, w_inj.inject.?.bf16, null, null, hc_cnt, hidden_hc, m_hc, c_hc.rms_norm_eps, s);
                defer nqd.deinit();
                var dn = try tnx.hint8_decode.gemvI8B256SmallM(nqd.xq, nqd.xs, w_inj.down.hint8.q, w_inj.down.hint8.s, .bfloat16, 2, s);
                defer own.drop(&dn);
                var upm = try tnx.qwen4.hc.hcSiluRotUpMixWithInj(dn, w_inj.up.hint8.q, w_inj.up.hint8.s, nqd.n4, nqd.inj_part, hc_cnt, hidden_hc, m_hc, s);
                defer upm.deinit();

                const mx_got = try readF32(upm.mixed, s);
                defer std.heap.c_allocator.free(mx_got);
                const mx_ref = try readF32(r_ref.mixed, s);
                defer std.heap.c_allocator.free(mx_ref);
                try testing.expect(cosine(mx_got, mx_ref) > 0.999);
                const ij_got = try readF32(upm.inj, s);
                defer std.heap.c_allocator.free(ij_got);
                const ij_ref = try readF32(r_ref.inj, s);
                defer std.heap.c_allocator.free(ij_ref);
                try testing.expect(cosine(ij_got, ij_ref) > 0.9999);
            }

            // Case B: with deferred write, without inject (final mixer)
            {
                var h_written = try hc.hcWrite(&c_hc, h_in, prev_out, prev_inj, 1, m_hc, s);
                defer own.drop(&h_written);
                var r_ref = try hc.hcRead(&c_hc, &w_noinj, h_written, ones_hc, 1, m_hc, s);
                defer r_ref.deinit();
                var nqd = try tnx.qwen4.hc.hcNormQuantDecode(h_in, w_noinj.norm_w, null, prev_out, prev_inj, hc_cnt, hidden_hc, m_hc, c_hc.rms_norm_eps, s);
                defer nqd.deinit();
                var dn = try tnx.hint8_decode.gemvI8B256SmallM(nqd.xq, nqd.xs, w_noinj.down.hint8.q, w_noinj.down.hint8.s, .bfloat16, 2, s);
                defer own.drop(&dn);
                var mx_got_arr = try tnx.qwen4.hc.hcSiluRotUpMix(dn, w_noinj.up.hint8.q, w_noinj.up.hint8.s, nqd.n4, hc_cnt, hidden_hc, m_hc, s);
                defer own.drop(&mx_got_arr);

                const hw_got = try readF32(nqd.h_next, s);
                defer std.heap.c_allocator.free(hw_got);
                const hw_ref = try readF32(h_written, s);
                defer std.heap.c_allocator.free(hw_ref);
                try testing.expect(cosine(hw_got, hw_ref) > 0.99999);
                const mx_got = try readF32(mx_got_arr, s);
                defer std.heap.c_allocator.free(mx_got);
                const mx_ref = try readF32(r_ref.mixed, s);
                defer std.heap.c_allocator.free(mx_ref);
                try testing.expect(cosine(mx_got, mx_ref) > 0.999);
            }

            // 2-Launch Case A: hcNormRotDown (no write, with inject) + hcSiluRotUpMix2WithInj
            {
                var r_ref = try hc.hcRead(&c_hc, &w_inj, h_in, ones_hc, 1, m_hc, s);
                defer r_ref.deinit();
                var nrd = try tnx.qwen4.hc.hcNormRotDown(h_in, w_inj.norm_w, w_inj.down.hint8.q, w_inj.down.hint8.s, w_inj.inject.?.bf16, null, null, hc_cnt, hidden_hc, 256, m_hc, c_hc.rms_norm_eps, s);
                defer nrd.deinit();
                var upm = try tnx.qwen4.hc.hcSiluRotUpMix2WithInj(nrd.down_part, w_inj.up.hint8.q, w_inj.up.hint8.s, nrd.n4, nrd.inj_part, hc_cnt, hidden_hc, m_hc, s);
                defer upm.deinit();

                const mx_got = try readF32(upm.mixed, s);
                defer std.heap.c_allocator.free(mx_got);
                const mx_ref = try readF32(r_ref.mixed, s);
                defer std.heap.c_allocator.free(mx_ref);
                if (!(cosine(mx_got, mx_ref) > 0.9999)) std.debug.print("\nFAIL 2L CaseA mx M={d} cos={d:.6}\n", .{ m_hc, cosine(mx_got, mx_ref) });
                try testing.expect(cosine(mx_got, mx_ref) > 0.9999);
                const ij_got = try readF32(upm.inj, s);
                defer std.heap.c_allocator.free(ij_got);
                const ij_ref = try readF32(r_ref.inj, s);
                defer std.heap.c_allocator.free(ij_ref);
                if (!(cosine(ij_got, ij_ref) > 0.9999)) std.debug.print("\nFAIL 2L CaseA ij M={d} cos={d:.6}\n", .{ m_hc, cosine(ij_got, ij_ref) });
                try testing.expect(cosine(ij_got, ij_ref) > 0.9999);
            }

            // 2-Launch Case B: hcNormRotDown (with deferred write, no inject) + hcSiluRotUpMix2
            {
                var h_written = try hc.hcWrite(&c_hc, h_in, prev_out, prev_inj, 1, m_hc, s);
                defer own.drop(&h_written);
                var r_ref = try hc.hcRead(&c_hc, &w_noinj, h_written, ones_hc, 1, m_hc, s);
                defer r_ref.deinit();
                var nrd = try tnx.qwen4.hc.hcNormRotDown(h_in, w_noinj.norm_w, w_noinj.down.hint8.q, w_noinj.down.hint8.s, null, prev_out, prev_inj, hc_cnt, hidden_hc, 256, m_hc, c_hc.rms_norm_eps, s);
                defer nrd.deinit();
                var mx_got_arr = try tnx.qwen4.hc.hcSiluRotUpMix2(nrd.down_part, w_noinj.up.hint8.q, w_noinj.up.hint8.s, nrd.n4, hc_cnt, hidden_hc, m_hc, s);
                defer own.drop(&mx_got_arr);

                const hw_got = try readF32(nrd.h_next, s);
                defer std.heap.c_allocator.free(hw_got);
                const hw_ref = try readF32(h_written, s);
                defer std.heap.c_allocator.free(hw_ref);
                if (!(cosine(hw_got, hw_ref) > 0.99999)) std.debug.print("\nFAIL 2L CaseB hw M={d} cos={d:.6}\n", .{ m_hc, cosine(hw_got, hw_ref) });
                try testing.expect(cosine(hw_got, hw_ref) > 0.99999);
                const mx_got = try readF32(mx_got_arr, s);
                defer std.heap.c_allocator.free(mx_got);
                const mx_ref = try readF32(r_ref.mixed, s);
                defer std.heap.c_allocator.free(mx_ref);
                if (!(cosine(mx_got, mx_ref) > 0.9999)) std.debug.print("\nFAIL 2L CaseB mx M={d} cos={d:.6}\n", .{ m_hc, cosine(mx_got, mx_ref) });
                try testing.expect(cosine(mx_got, mx_ref) > 0.9999);
            }

            // UP_JHS fused + Split coalesced HC (hcNormRotPar + hcDownGemv + hcSiluRotOnly + hcUpMixJhsOnly) parity vs 2L
            {
                var h_written = try hc.hcWrite(&c_hc, h_in, prev_out, prev_inj, 1, m_hc, s);
                defer own.drop(&h_written);
                var nrd_ref = try tnx.qwen4.hc.hcNormRotDown(h_in, w_inj.norm_w, w_inj.down.hint8.q, w_inj.down.hint8.s, w_inj.inject.?.bf16, prev_out, prev_inj, hc_cnt, hidden_hc, 256, m_hc, c_hc.rms_norm_eps, s);
                defer nrd_ref.deinit();
                var up_ref = try tnx.qwen4.hc.hcSiluRotUpMix2WithInj(nrd_ref.down_part, w_inj.up.hint8.q, w_inj.up.hint8.s, nrd_ref.n4, nrd_ref.inj_part, hc_cnt, hidden_hc, m_hc, s);
                defer up_ref.deinit();
                var up_jhs = try tnx.qwen4.hc.hcSiluRotUpMix2JhsWithInj(nrd_ref.down_part, w_inj.up_jhs_q, w_inj.up_jhs_s, nrd_ref.n4, nrd_ref.inj_part, hc_cnt, hidden_hc, m_hc, s);
                defer up_jhs.deinit();

                var nrp = try tnx.qwen4.hc.hcNormRotPar(h_in, w_inj.norm_w, w_inj.inject.?.bf16, prev_out, prev_inj, hc_cnt, hidden_hc, m_hc, c_hc.rms_norm_eps, .bfloat16, s);
                defer nrp.deinit();
                var dn_split = try tnx.qwen4.hc.hcDownGemv(nrp.n_rot, w_inj.down.hint8.q, w_inj.down.hint8.s, hc_cnt * hidden_hc, 256, m_hc, s);
                defer own.drop(&dn_split);
                var sr = try tnx.qwen4.hc.hcSiluRotOnly(dn_split, nrp.inj_part, hc_cnt, m_hc, false, s);
                defer sr.deinit();
                var mx_split = try tnx.qwen4.hc.hcUpMixJhsOnly(sr.act_rot, w_inj.up_jhs_q, w_inj.up_jhs_s, nrp.n4, hc_cnt, hidden_hc, m_hc, true, s);
                defer own.drop(&mx_split);

                const ref_f = try readF32(up_ref.mixed, s);
                defer std.heap.c_allocator.free(ref_f);
                const jhs_f = try readF32(up_jhs.mixed, s);
                defer std.heap.c_allocator.free(jhs_f);
                const spl_f = try readF32(mx_split, s);
                defer std.heap.c_allocator.free(spl_f);
                for (ref_f, jhs_f, spl_f) |rv, jv, sv| {
                    try testing.expect(@abs(rv - jv) < 2e-2);
                    try testing.expect(@abs(rv - sv) < 2e-2);
                }
                const ij_ref_f = try readF32(up_ref.inj, s);
                defer std.heap.c_allocator.free(ij_ref_f);
                const ij_jhs_f = try readF32(up_jhs.inj, s);
                defer std.heap.c_allocator.free(ij_jhs_f);
                const ij_spl_f = try readF32(sr.inj, s);
                defer std.heap.c_allocator.free(ij_spl_f);
                for (ij_ref_f, ij_jhs_f, ij_spl_f) |rv, jv, sv| {
                    try testing.expect(@abs(rv - jv) < 2e-2);
                    try testing.expect(@abs(rv - sv) < 2e-2);
                }
            }

            // Stream-Parallel + Multi-Row Case A: hcNormRotPar (no write, with inject) + down GEMV + hcSiluRotUpMixWithInj
            {
                var r_ref = try hc.hcRead(&c_hc, &w_inj, h_in, ones_hc, 1, m_hc, s);
                defer r_ref.deinit();
                var nrp = try tnx.qwen4.hc.hcNormRotPar(h_in, w_inj.norm_w, w_inj.inject.?.bf16, null, null, hc_cnt, hidden_hc, m_hc, c_hc.rms_norm_eps, .bfloat16, s);
                defer nrp.deinit();
                var dn = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(nrp.n_rot, w_inj.down.hint8.q, w_inj.down.hint8.s, .bfloat16, 2, s);
                defer own.drop(&dn);
                var upm = try tnx.qwen4.hc.hcSiluRotUpMixWithInj(dn, w_inj.up.hint8.q, w_inj.up.hint8.s, nrp.n4, nrp.inj_part, hc_cnt, hidden_hc, m_hc, s);
                defer upm.deinit();

                const mx_got = try readF32(upm.mixed, s);
                defer std.heap.c_allocator.free(mx_got);
                const mx_ref = try readF32(r_ref.mixed, s);
                defer std.heap.c_allocator.free(mx_ref);
                if (!(cosine(mx_got, mx_ref) > 0.9999)) std.debug.print("\nFAIL 2L CaseA mx M={d} cos={d:.6}\n", .{ m_hc, cosine(mx_got, mx_ref) });
                try testing.expect(cosine(mx_got, mx_ref) > 0.9999);
                const ij_got = try readF32(upm.inj, s);
                defer std.heap.c_allocator.free(ij_got);
                const ij_ref = try readF32(r_ref.inj, s);
                defer std.heap.c_allocator.free(ij_ref);
                if (!(cosine(ij_got, ij_ref) > 0.9999)) std.debug.print("\nFAIL 2L CaseA ij M={d} cos={d:.6}\n", .{ m_hc, cosine(ij_got, ij_ref) });
                try testing.expect(cosine(ij_got, ij_ref) > 0.9999);
            }

            // Stream-Parallel + Multi-Row Case B: hcNormRotPar (with deferred write, no inject) + down GEMV + hcSiluRotUpMix
            {
                var h_written = try hc.hcWrite(&c_hc, h_in, prev_out, prev_inj, 1, m_hc, s);
                defer own.drop(&h_written);
                var r_ref = try hc.hcRead(&c_hc, &w_noinj, h_written, ones_hc, 1, m_hc, s);
                defer r_ref.deinit();
                var nrp = try tnx.qwen4.hc.hcNormRotPar(h_in, w_noinj.norm_w, null, prev_out, prev_inj, hc_cnt, hidden_hc, m_hc, c_hc.rms_norm_eps, .bfloat16, s);
                defer nrp.deinit();
                var dn = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(nrp.n_rot, w_noinj.down.hint8.q, w_noinj.down.hint8.s, .bfloat16, 2, s);
                defer own.drop(&dn);
                var mx_got_arr = try tnx.qwen4.hc.hcSiluRotUpMix(dn, w_noinj.up.hint8.q, w_noinj.up.hint8.s, nrp.n4, hc_cnt, hidden_hc, m_hc, s);
                defer own.drop(&mx_got_arr);

                const hw_got = try readF32(nrp.h_next, s);
                defer std.heap.c_allocator.free(hw_got);
                const hw_ref = try readF32(h_written, s);
                defer std.heap.c_allocator.free(hw_ref);
                try testing.expect(cosine(hw_got, hw_ref) > 0.99999);
                const mx_got = try readF32(mx_got_arr, s);
                defer std.heap.c_allocator.free(mx_got);
                const mx_ref = try readF32(r_ref.mixed, s);
                defer std.heap.c_allocator.free(mx_ref);
                try testing.expect(cosine(mx_got, mx_ref) > 0.9999);

                // Dual-output HC (15C): mixed + mixed_rot (bf16 & f32) parity across 2-launch and 3-launch HC
                var nr_3 = try tnx.qwen4.hc.hcNormRot(h_in, w_noinj.norm_w, null, prev_out, prev_inj, hc_cnt, hidden_hc, m_hc, c_hc.rms_norm_eps, .bfloat16, s);
                defer nr_3.deinit();
                var dn_3 = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(nr_3.n_rot, w_noinj.down.hint8.q, w_noinj.down.hint8.s, .bfloat16, 2, s);
                defer own.drop(&dn_3);
                var nrd_2 = try tnx.qwen4.hc.hcNormRotDown(h_in, w_inj.norm_w, w_inj.down.hint8.q, w_inj.down.hint8.s, w_inj.inject.?.bf16, null, null, hc_cnt, hidden_hc, 256, m_hc, c_hc.rms_norm_eps, s);
                defer nrd_2.deinit();

                for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |rdt| {
                    var up_3 = try tnx.qwen4.hc.hcSiluRotUpMixRot(dn_3, w_noinj.up.hint8.q, w_noinj.up.hint8.s, nr_3.n4, hc_cnt, hidden_hc, m_hc, rdt, s);
                    defer up_3.deinit();
                    var m2_ref = mlx.mlx_array_new();
                    defer own.drop(&m2_ref);
                    try mlx.check(mlx.mlx_reshape(&m2_ref, mx_got_arr, &[_]c_int{ m_hc, hidden_hc }, 2, s));
                    var mr_ref = try tnx.rotateHint8(m2_ref, 256, rdt, s);
                    defer own.drop(&mr_ref);
                    const g3m = try readF32(up_3.mixed, s);
                    defer std.heap.c_allocator.free(g3m);
                    const g3r = try readF32(up_3.mixed_rot, s);
                    defer std.heap.c_allocator.free(g3r);
                    const rr = try readF32(mr_ref, s);
                    defer std.heap.c_allocator.free(rr);
                    try testing.expect(cosine(g3m, mx_ref) > 0.9999);
                    try testing.expect(cosine(g3r, rr) > 0.9999);

                    var up_2 = try tnx.qwen4.hc.hcSiluRotUpMix2RotWithInj(nrd_2.down_part, w_inj.up.hint8.q, w_inj.up.hint8.s, nrd_2.n4, nrd_2.inj_part, hc_cnt, hidden_hc, m_hc, rdt, s);
                    defer up_2.deinit();
                    var mx2_ref = try tnx.qwen4.hc.hcSiluRotUpMix2(nrd_2.down_part, w_inj.up.hint8.q, w_inj.up.hint8.s, nrd_2.n4, hc_cnt, hidden_hc, m_hc, s);
                    defer own.drop(&mx2_ref);
                    var m2b_ref = mlx.mlx_array_new();
                    defer own.drop(&m2b_ref);
                    try mlx.check(mlx.mlx_reshape(&m2b_ref, mx2_ref, &[_]c_int{ m_hc, hidden_hc }, 2, s));
                    var mr2_ref = try tnx.rotateHint8(m2b_ref, 256, rdt, s);
                    defer own.drop(&mr2_ref);
                    const g2m = try readF32(up_2.mixed, s);
                    defer std.heap.c_allocator.free(g2m);
                    const r2m = try readF32(mx2_ref, s);
                    defer std.heap.c_allocator.free(r2m);
                    const g2r = try readF32(up_2.mixed_rot, s);
                    defer std.heap.c_allocator.free(g2r);
                    const r2r = try readF32(mr2_ref, s);
                    defer std.heap.c_allocator.free(r2r);
                    if (!(cosine(g2m, r2m) > 0.9999)) std.debug.print("\nFAIL up2 g2m M={d} cos={d:.6}\n", .{ m_hc, cosine(g2m, r2m) });
                    try testing.expect(cosine(g2m, r2m) > 0.9999);
                    if (!(cosine(g2r, r2r) > 0.9999)) std.debug.print("\nFAIL up2 g2r M={d} cos={d:.6}\n", .{ m_hc, cosine(g2r, r2r) });
                    try testing.expect(cosine(g2r, r2r) > 0.9999);
                }
            }
        }
        // Also verify M=5 (BM=1, grid_y=5 path) for hcSiluRotUpMixRot
        {
            var h5 = try makeRandBf16(1899, &[_]c_int{ 1, 5, k_w }, 0.3, s);
            defer own.drop(&h5);
            var nr5 = try tnx.qwen4.hc.hcNormRot(h5, w_noinj.norm_w, null, null, null, hc_cnt, hidden_hc, 5, c_hc.rms_norm_eps, .bfloat16, s);
            defer nr5.deinit();
            var dn5 = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(nr5.n_rot, w_noinj.down.hint8.q, w_noinj.down.hint8.s, .bfloat16, 2, s);
            defer own.drop(&dn5);
            var mx5_ref = try tnx.qwen4.hc.hcSiluRotUpMix(dn5, w_noinj.up.hint8.q, w_noinj.up.hint8.s, nr5.n4, hc_cnt, hidden_hc, 5, s);
            defer own.drop(&mx5_ref);
            var m5_2d = mlx.mlx_array_new();
            defer own.drop(&m5_2d);
            try mlx.check(mlx.mlx_reshape(&m5_2d, mx5_ref, &[_]c_int{ 5, hidden_hc }, 2, s));
            var mr5_ref = try tnx.rotateHint8(m5_2d, 256, .bfloat16, s);
            defer own.drop(&mr5_ref);
            var up5 = try tnx.qwen4.hc.hcSiluRotUpMixRot(dn5, w_noinj.up.hint8.q, w_noinj.up.hint8.s, nr5.n4, hc_cnt, hidden_hc, 5, .bfloat16, s);
            defer up5.deinit();
            const g5r = try readF32(up5.mixed_rot, s);
            defer std.heap.c_allocator.free(g5r);
            const r5r = try readF32(mr5_ref, s);
            defer std.heap.c_allocator.free(r5r);
            try testing.expect(cosine(g5r, r5r) > 0.9999);

            // Also verify M=5 (BM=1, grid_y=5 path) for hcNormRotDown
            var r5_ref = try hc.hcRead(&c_hc, &w_inj, h5, ones_hc, 1, 5, s);
            defer r5_ref.deinit();
            var nrd5 = try tnx.qwen4.hc.hcNormRotDown(h5, w_inj.norm_w, w_inj.down.hint8.q, w_inj.down.hint8.s, w_inj.inject.?.bf16, null, null, hc_cnt, hidden_hc, 256, 5, c_hc.rms_norm_eps, s);
            defer nrd5.deinit();
            var upm5 = try tnx.qwen4.hc.hcSiluRotUpMix2WithInj(nrd5.down_part, w_inj.up.hint8.q, w_inj.up.hint8.s, nrd5.n4, nrd5.inj_part, hc_cnt, hidden_hc, 5, s);
            defer upm5.deinit();
            const m5_got = try readF32(upm5.mixed, s);
            defer std.heap.c_allocator.free(m5_got);
            const m5_ref_v = try readF32(r5_ref.mixed, s);
            defer std.heap.c_allocator.free(m5_ref_v);
            const c5 = cosine(m5_got, m5_ref_v);
            if (!(c5 > 0.9999)) std.debug.print("\nFAIL M=5 hcNormRotDown cos={d:.6}\n", .{c5});
            try testing.expect(c5 > 0.9999);

            // Also verify M=8 (BM=8, grid_y=1 path with deferred write + inj) for hcNormRotDown + hcSiluRotUpMix2WithInj
            var h8 = try makeRandBf16(1900, &[_]c_int{ 1, 8, k_w }, 0.3, s);
            defer own.drop(&h8);
            var pout8 = try makeRandBf16(1901, &[_]c_int{ 1, 8, hidden_hc }, 0.3, s);
            defer own.drop(&pout8);
            var pinj8 = try makeRandBf16(1902, &[_]c_int{ 1, 8, hc_cnt, 1 }, 0.5, s);
            defer own.drop(&pinj8);
            var h8_wr = try hc.hcWrite(&c_hc, h8, pout8, pinj8, 1, 8, s);
            defer own.drop(&h8_wr);
            var r8_ref = try hc.hcRead(&c_hc, &w_inj, h8_wr, ones_hc, 1, 8, s);
            defer r8_ref.deinit();
            var nrd8 = try tnx.qwen4.hc.hcNormRotDown(h8, w_inj.norm_w, w_inj.down.hint8.q, w_inj.down.hint8.s, w_inj.inject.?.bf16, pout8, pinj8, hc_cnt, hidden_hc, 256, 8, c_hc.rms_norm_eps, s);
            defer nrd8.deinit();
            var upm8 = try tnx.qwen4.hc.hcSiluRotUpMix2WithInj(nrd8.down_part, w_inj.up.hint8.q, w_inj.up.hint8.s, nrd8.n4, nrd8.inj_part, hc_cnt, hidden_hc, 8, s);
            defer upm8.deinit();
            const m8_got = try readF32(upm8.mixed, s);
            defer std.heap.c_allocator.free(m8_got);
            const m8_ref_v = try readF32(r8_ref.mixed, s);
            defer std.heap.c_allocator.free(m8_ref_v);
            const c8 = cosine(m8_got, m8_ref_v);
            if (!(c8 > 0.9999)) std.debug.print("\nFAIL M=8 hcNormRotDown cos={d:.6}\n", .{c8});
            try testing.expect(c8 > 0.9999);
            const h8n_got = try readF32(nrd8.h_next, s);
            defer std.heap.c_allocator.free(h8n_got);
            const h8n_ref = try readF32(h8_wr, s);
            defer std.heap.c_allocator.free(h8n_ref);
            try testing.expect(cosine(h8n_got, h8n_ref) > 0.9999);
            const inj8_got = try readF32(upm8.inj, s);
            defer std.heap.c_allocator.free(inj8_got);
            const inj8_ref = try readF32(r8_ref.inj, s);
            defer std.heap.c_allocator.free(inj8_ref);
            try testing.expect(cosine(inj8_got, inj8_ref) > 0.9999);
        }

        // Epilogue fusion parity: gdnNormGateRot & attnGateMulRot across M=1,3,4
        {
            const eps_epi: f32 = 1e-6;
            const hv_epi: c_int = 32;
            const dv_epi: c_int = 128;
            const h_attn: c_int = 16;
            const d_attn: c_int = 256;
            var nw_epi = try makeRandBf16(2001, &[_]c_int{dv_epi}, 0.5, s);
            defer own.drop(&nw_epi);
            var eps_arr = mlx.mlx_array_new_float(eps_epi);
            defer own.drop(&eps_arr);

            for ([_]c_int{ 1, 3, 4 }) |m_epi| {
                // 1) gdnNormGateRot parity against gdnNormGateFused + rotateHint8
                var y_gdn = try makeRandBf16(2010 + @as(u64, @intCast(m_epi)), &[_]c_int{ 1, m_epi, hv_epi, dv_epi }, 0.4, s);
                defer own.drop(&y_gdn);
                const z_off_epi: c_int = hv_epi * dv_epi * 2; // 8192 (joined_qkvz layout)
                const z_str_epi: c_int = hv_epi * dv_epi * 3; // 12288
                var z_buf_epi = try makeRandBf16(2020 + @as(u64, @intCast(m_epi)), &[_]c_int{ 1, m_epi, z_str_epi }, 0.4, s);
                defer own.drop(&z_buf_epi);

                var ng_ref = (try kit.blocks.gdn.decode_fused.gdnNormGateFused(s, y_gdn, z_buf_epi, z_off_epi, z_str_epi, nw_epi, eps_arr, false, hv_epi, dv_epi, 1, m_epi)).?;
                defer own.drop(&ng_ref);
                var ng_2d = mlx.mlx_array_new();
                defer own.drop(&ng_2d);
                try mlx.check(mlx.mlx_reshape(&ng_2d, ng_ref, &[_]c_int{ m_epi, hv_epi * dv_epi }, 2, s));
                var gdn_rot_ref = try tnx.rotateHint8(ng_2d, 256, .bfloat16, s);
                defer own.drop(&gdn_rot_ref);
                var gdn_rot_got = try tnx.qwen4.epilogue.gdnNormGateRot(y_gdn, z_buf_epi, z_off_epi, z_str_epi, nw_epi, eps_epi, hv_epi, dv_epi, m_epi, .bfloat16, s);
                defer own.drop(&gdn_rot_got);

                const gg = try readF32(gdn_rot_got, s);
                defer std.heap.c_allocator.free(gg);
                const gr = try readF32(gdn_rot_ref, s);
                defer std.heap.c_allocator.free(gr);
                const cg = cosine(gg, gr);
                const dg = maxAbsDiff(gg, gr);
                if (!(cg > 0.9999 and dg < 0.02)) std.debug.print("\nFAIL gdnNormGateRot M={d} cos={d:.6} diff={d:.6} got0={d:.5} ref0={d:.5}\n", .{ m_epi, cg, dg, gg[0], gr[0] });
                try testing.expect(cg > 0.9999);
                try testing.expect(dg < 0.02);

                // 2) attnGateMulRot parity against transpose + stridedSigmoidGateMul + rotateHint8
                var a_in = try makeRandBf16(2030 + @as(u64, @intCast(m_epi)), &[_]c_int{ 1, h_attn, m_epi, d_attn }, 0.4, s);
                defer own.drop(&a_in);
                var q_in = try makeRandBf16(2040 + @as(u64, @intCast(m_epi)), &[_]c_int{ 1, m_epi, h_attn * 2 * d_attn }, 0.4, s);
                defer own.drop(&q_in);

                var qg4 = mlx.mlx_array_new();
                defer own.drop(&qg4);
                try mlx.check(mlx.mlx_reshape(&qg4, q_in, &[_]c_int{ 1, m_epi, h_attn, d_attn * 2 }, 4, s));
                var svec_a = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(svec_a);
                try mlx.check(mlx.mlx_split(&svec_a, qg4, 2, -1, s));
                var gate_a = mlx.mlx_array_new();
                defer own.drop(&gate_a);
                try mlx.check(mlx.mlx_vector_array_get(&gate_a, svec_a, 1));
                const perm_a = [_]c_int{ 0, 2, 1, 3 };
                var a_t = mlx.mlx_array_new();
                defer own.drop(&a_t);
                try mlx.check(mlx.mlx_transpose_axes(&a_t, a_in, &perm_a, 4, s));
                var g4d = (try kit.blocks.attention.gates.stridedSigmoidGateMul(s, a_t, gate_a)).?;
                defer own.drop(&g4d);
                var g2d = mlx.mlx_array_new();
                defer own.drop(&g2d);
                try mlx.check(mlx.mlx_reshape(&g2d, g4d, &[_]c_int{ m_epi, h_attn * d_attn }, 2, s));
                var att_rot_ref = try tnx.rotateHint8(g2d, 256, .bfloat16, s);
                defer own.drop(&att_rot_ref);
                var att_rot_got = try tnx.qwen4.epilogue.attnGateMulRot(a_in, q_in, h_attn, m_epi, h_attn * 2 * d_attn, .bfloat16, s);
                defer own.drop(&att_rot_got);

                const ag = try readF32(att_rot_got, s);
                defer std.heap.c_allocator.free(ag);
                const ar = try readF32(att_rot_ref, s);
                defer std.heap.c_allocator.free(ar);
                const ca = cosine(ag, ar);
                const da = maxAbsDiff(ag, ar);
                if (!(ca > 0.9999 and da < 0.02)) std.debug.print("\nFAIL attnGateMulRot M={d} cos={d:.6} diff={d:.6} got0={d:.5} ref0={d:.5}\n", .{ m_epi, ca, da, ag[0], ar[0] });
                try testing.expect(ca > 0.9999);
                try testing.expect(da < 0.02);
            }

            // 3) Prefill fused epilogue+H256+INT8 quant parity at M=64 and M=77 (non-multiple of 8)
            var w_gdn_out = try makeHint8Linear(2050, 2048, hv_epi * dv_epi, s);
            defer w_gdn_out.deinit();
            const fmt_4k_epi = tnx.hint8Format(4096).?;
            for ([_]c_int{ 64, 77 }) |m_pf| {
                var y_g_pf = try makeRandBf16(2060 + @as(u64, @intCast(m_pf)), &[_]c_int{ 1, m_pf, hv_epi, dv_epi }, 0.4, s);
                defer own.drop(&y_g_pf);
                const z_off_pf: c_int = hv_epi * dv_epi * 2;
                const z_str_pf: c_int = hv_epi * dv_epi * 3;
                var z_buf_pf = try makeRandBf16(2070 + @as(u64, @intCast(m_pf)), &[_]c_int{ 1, m_pf, z_str_pf }, 0.4, s);
                defer own.drop(&z_buf_pf);

                var ng_pf = (try kit.blocks.gdn.decode_fused.gdnNormGateFused(s, y_g_pf, z_buf_pf, z_off_pf, z_str_pf, nw_epi, eps_arr, false, hv_epi, dv_epi, 1, m_pf)).?;
                defer own.drop(&ng_pf);
                var ng_pf_2d = mlx.mlx_array_new();
                defer own.drop(&ng_pf_2d);
                try mlx.check(mlx.mlx_reshape(&ng_pf_2d, ng_pf, &[_]c_int{ m_pf, 4096 }, 2, s));
                var q_ref_g = try tnx.quantizeI8(ng_pf_2d, fmt_4k_epi, .x, s);
                defer q_ref_g.deinit();
                const cfg_pf = tnx.blockConfigFor(fmt_4k_epi, m_pf, 2048, 4096).?;
                var y_ref_g = try tnx.gemmI8Block(q_ref_g.q, w_gdn_out.hint8.q, q_ref_g.s, w_gdn_out.hint8.s, cfg_pf, .bfloat16, s);
                defer own.drop(&y_ref_g);

                var q_got_g = try tnx.qwen4.epilogue.gdnNormGateQuantPrefill(y_g_pf, z_buf_pf, z_off_pf, z_str_pf, nw_epi, eps_epi, hv_epi, dv_epi, m_pf, s);
                defer q_got_g.deinit();
                var y_got_g = try tnx.gemmI8Block(q_got_g.q, w_gdn_out.hint8.q, q_got_g.s, w_gdn_out.hint8.s, cfg_pf, .bfloat16, s);
                defer own.drop(&y_got_g);

                const vg_got = try readF32(y_got_g, s);
                defer std.heap.c_allocator.free(vg_got);
                const vg_ref = try readF32(y_ref_g, s);
                defer std.heap.c_allocator.free(vg_ref);
                try testing.expect(cosine(vg_got, vg_ref) > 0.9999);

                var a_pf = try makeRandBf16(2080 + @as(u64, @intCast(m_pf)), &[_]c_int{ 1, h_attn, m_pf, d_attn }, 0.4, s);
                defer own.drop(&a_pf);
                var q_pf = try makeRandBf16(2090 + @as(u64, @intCast(m_pf)), &[_]c_int{ 1, m_pf, h_attn * 2 * d_attn }, 0.4, s);
                defer own.drop(&q_pf);

                var qg4_pf = mlx.mlx_array_new();
                defer own.drop(&qg4_pf);
                try mlx.check(mlx.mlx_reshape(&qg4_pf, q_pf, &[_]c_int{ 1, m_pf, h_attn, d_attn * 2 }, 4, s));
                var sv_pf = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(sv_pf);
                try mlx.check(mlx.mlx_split(&sv_pf, qg4_pf, 2, -1, s));
                var gate_pf = mlx.mlx_array_new();
                defer own.drop(&gate_pf);
                try mlx.check(mlx.mlx_vector_array_get(&gate_pf, sv_pf, 1));
                const perm_pf = [_]c_int{ 0, 2, 1, 3 };
                var a_t_pf = mlx.mlx_array_new();
                defer own.drop(&a_t_pf);
                try mlx.check(mlx.mlx_transpose_axes(&a_t_pf, a_pf, &perm_pf, 4, s));
                var g4_pf = (try kit.blocks.attention.gates.stridedSigmoidGateMul(s, a_t_pf, gate_pf)).?;
                defer own.drop(&g4_pf);
                var g2_pf = mlx.mlx_array_new();
                defer own.drop(&g2_pf);
                try mlx.check(mlx.mlx_reshape(&g2_pf, g4_pf, &[_]c_int{ m_pf, 4096 }, 2, s));
                var q_ref_a = try tnx.quantizeI8(g2_pf, fmt_4k_epi, .x, s);
                defer q_ref_a.deinit();
                var y_ref_a = try tnx.gemmI8Block(q_ref_a.q, w_gdn_out.hint8.q, q_ref_a.s, w_gdn_out.hint8.s, cfg_pf, .bfloat16, s);
                defer own.drop(&y_ref_a);

                var q_got_a = try tnx.qwen4.epilogue.attnGateMulQuantPrefill(a_pf, q_pf, h_attn, m_pf, h_attn * 2 * d_attn, s);
                defer q_got_a.deinit();
                var y_got_a = try tnx.gemmI8Block(q_got_a.q, w_gdn_out.hint8.q, q_got_a.s, w_gdn_out.hint8.s, cfg_pf, .bfloat16, s);
                defer own.drop(&y_got_a);

                const va_got = try readF32(y_got_a, s);
                defer std.heap.c_allocator.free(va_got);
                const va_ref = try readF32(y_ref_a, s);
                defer std.heap.c_allocator.free(va_ref);
                try testing.expect(cosine(va_got, va_ref) > 0.9999);
            }
        }
        own.drop(&w_inj.norm_w);
    }
    try tnx.qwen4.epilogue.runParityTests(s);
}

test "gpu-q4h8: Q4-G64 draft LM-head quantize & argmax parity (M=1,3)" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const vocab: c_int = 4096;
    const k: c_int = 2048;
    var w_raw = try makeRandBf16(1910, &[_]c_int{ vocab, k }, 0.25, s);
    defer own.drop(&w_raw);
    const fmt = tnx.hint8Format(@intCast(k)).?;
    var qh8 = try tnx.quantizeI8(w_raw, fmt, .w, s);
    defer qh8.deinit();
    try evalAll(&[_]mlx.mlx_array{ qh8.q, qh8.s });
    const lw_h8 = h8l.LinearWeight{ .hint8 = .{ .q = qh8.q, .s = qh8.s, .fmt = fmt, .rows = @intCast(vocab), .cols = @intCast(k) } };
    var qw = try tnx.hint8_decode.quantizeHint8ToQ4G64(qh8.q, qh8.s, s);
    defer qw.deinit();
    try evalAll(&[_]mlx.mlx_array{ qw.q, qw.s });

    // Create 3 inputs strongly aligned with distinct vocab rows so HINT8 top-1 has clear margin -> 100% Q4-G64 top-1 match.
    const w_rows_f = try readF32(w_raw, s);
    defer std.heap.c_allocator.free(w_rows_f);
    const targets = [_]usize{ 7, 1337, 3999 };
    var x_buf: [3 * 2048]u16 = undefined;
    for (0..3) |r| {
        const t = targets[r];
        for (0..2048) |j| {
            const val = w_rows_f[t * 2048 + j] * 2.0;
            const u32b: u32 = @bitCast(val);
            x_buf[r * 2048 + j] = @truncate((u32b + 0x7FFF + ((u32b >> 16) & 1)) >> 16);
        }
    }
    var x3 = mlx.mlx_array_new_data(&x_buf, &[_]c_int{ 3, k }, 2, .bfloat16);
    defer own.drop(&x3);
    var x1 = mlx.mlx_array_new();
    defer own.drop(&x1);
    try mlx.check(mlx.mlx_slice(&x1, x3, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 1, k }, 2, &[_]c_int{ 1, 1 }, 2, s));

    var p1_h8 = (try h8l.greedyArgmaxHint8(x1, &lw_h8, null, s)).?;
    defer own.drop(&p1_h8);
    var p1_q4 = (try h8l.greedyArgmaxQ4G64(x1, &qw, vocab, null, s)).?;
    defer own.drop(&p1_q4);
    var p3_h8 = (try h8l.greedyArgmaxHint8(x3, &lw_h8, null, s)).?;
    defer own.drop(&p3_h8);
    var p3_q4 = (try h8l.greedyArgmaxQ4G64(x3, &qw, vocab, null, s)).?;
    defer own.drop(&p3_q4);
    try evalAll(&[_]mlx.mlx_array{ p1_h8, p1_q4, p3_h8, p3_q4 });
    try testing.expectEqual(mlx.mlx_array_data_int32(p1_h8).?[0], mlx.mlx_array_data_int32(p1_q4).?[0]);
    const g3_h8 = mlx.mlx_array_data_int32(p3_h8).?;
    const g3_q4 = mlx.mlx_array_data_int32(p3_q4).?;
    for (0..3) |i| try testing.expectEqual(g3_h8[i], g3_q4[i]);
}

test "gpu-q4h8: recurSeqFold (swish=false, M=4) matches composed GDN verify path" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const g: kit.blocks.gdn.decode.Geometry = .{ .hk = 16, .hv = 32, .dk = 128, .dv = 128 };
    const seq_len: c_int = 4;
    const key_dim = g.hk * g.dk;
    const val_dim = g.hv * g.dv;
    const c_dim = key_dim * 2 + val_dim;

    var qkv = try makeRandBf16(1501, &[_]c_int{ 1, seq_len, c_dim }, 0.25, s);
    defer own.drop(&qkv);
    var z = try makeRandBf16(1502, &[_]c_int{ 1, seq_len, val_dim }, 0.25, s);
    defer own.drop(&z);
    var a = try makeRandBf16(1503, &[_]c_int{ 1, seq_len, g.hv }, 0.2, s);
    defer own.drop(&a);
    var b = try makeRandBf16(1504, &[_]c_int{ 1, seq_len, g.hv }, 0.2, s);
    defer own.drop(&b);
    var conv_state = try makeRandBf16(1505, &[_]c_int{ 1, 3, c_dim }, 0.25, s);
    defer own.drop(&conv_state);
    var conv_w = try makeRandBf16(1506, &[_]c_int{ c_dim, 4, 1 }, 0.2, s);
    defer own.drop(&conv_w);
    var a_log = try makeRandBf16(1507, &[_]c_int{g.hv}, 0.2, s);
    defer own.drop(&a_log);
    var dt_bias = try makeRandBf16(1508, &[_]c_int{g.hv}, 0.2, s);
    defer own.drop(&dt_bias);
    var norm_w = try makeRandBf16(1509, &[_]c_int{g.dv}, 0.5, s);
    defer own.drop(&norm_w);

    var ssm_state = mlx.mlx_array_new();
    defer own.drop(&ssm_state);
    try mlx.check(mlx.mlx_zeros(&ssm_state, &[_]c_int{ 1, g.hv, g.dv, g.dk }, 4, .float32, s));
    var sc: gdn.GdnScratch = .{};
    defer sc.deinit();
    const cfg: cfg_mod.Config = .{};
    try gdn.ensureScratch(&cfg, &sc, s);

    const fold_in: kit.blocks.gdn.decode.Inputs = .{
        .qkv = qkv,
        .z = z,
        .a = a,
        .b = b,
        .conv_state = conv_state,
        .ssm_state = ssm_state,
        .conv_w = conv_w,
        .A_log = a_log,
        .dt_bias = dt_bias,
        .q_scale = sc.q_scale.get(),
        .k_scale = sc.k_scale.get(),
        .norm_w = norm_w,
        .eps = sc.eps_arr.get(),
        .signs = .{},
    };
    var rec = (try kit.blocks.gdn.decode.recurSeqFold(g, seq_len, fold_in, false, s)) orelse return error.SkipZigTest;
    defer {
        own.drop(&rec.gated);
        own.drop(&rec.conv_state);
        own.drop(&rec.ssm_state);
        own.drop(&rec.state_seq);
        own.drop(&rec.conv_input);
    }

    var pre = (try kit.blocks.gdn.decode_fused.gdnPreworkFused(s, .{
        .qkv = qkv,
        .qkv_off = 0,
        .qkv_stride = c_dim,
        .b = b,
        .b_off = 0,
        .b_stride = g.hv,
        .a = a,
        .a_off = 0,
        .a_stride = g.hv,
        .A_log = a_log,
        .dt_bias = dt_bias,
        .conv_state = conv_state,
        .conv_w = conv_w,
        .q_scale = sc.q_scale.get(),
        .k_scale = sc.k_scale.get(),
        .qk_eps = cfg.rms_norm_eps,
        .hk = g.hk,
        .hv = g.hv,
        .dk = g.dk,
        .dv = g.dv,
        .seq = seq_len,
        .batch = 1,
        .gate = true,
        .g_dtype = .float32,
    })) orelse return error.FusedPreworkDeclined;
    defer {
        own.drop(&pre.q);
        own.drop(&pre.k);
        own.drop(&pre.v);
        own.drop(&pre.conv_state);
        own.drop(&pre.g);
        own.drop(&pre.beta);
    }

    var T_sc = mlx.mlx_array_new_int(seq_len);
    defer own.drop(&T_sc);
    var seq_st = mlx.mlx_array_new_int(1 * g.hv * g.dv * g.dk);
    defer own.drop(&seq_st);
    const kcfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(kcfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &[_]c_int{ 1, seq_len, g.hv, g.dv }, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &[_]c_int{ seq_len, 1, g.hv, g.dv, g.dk }, 5, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &[_]c_int{ 1, g.hv, g.dv, g.dk }, 4, .float32));
    try kit.blocks.gdn.kernels.gdnSetGrid(kcfg, .stock, g.dv, g.hv, 1);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "InT", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "StT", .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "OutT", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "Dk", g.dk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "Dv", g.dv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "Hk", g.hk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "Hv", g.hv));
    const gk = try kit.blocks.gdn.kernels.getGdnKernelSeq(false);
    const ins = [_]mlx.mlx_array{ pre.q, pre.k, pre.v, pre.g, pre.beta, ssm_state, T_sc, seq_st };
    const ivec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(ivec);
    var ovec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ovec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ovec, gk, ivec, kcfg, s));
    var y_ref = mlx.mlx_array_new();
    defer own.drop(&y_ref);
    try mlx.check(mlx.mlx_vector_array_get(&y_ref, ovec, 0));
    var flat_ref = (try kit.blocks.gdn.decode_fused.gdnNormGateFused(s, y_ref, z, 0, val_dim, norm_w, sc.eps_arr.get(), false, g.hv, g.dv, 1, seq_len)) orelse return error.FusedNormGateDeclined;
    defer own.drop(&flat_ref);

    const got = try readF32(rec.gated, s);
    defer std.heap.c_allocator.free(got);
    const ref = try readF32(flat_ref, s);
    defer std.heap.c_allocator.free(ref);
    try testing.expect(cosine(got, ref) > 0.9999);
}

test "gpu-q4h8: RouterGate + fusedSigmoidGateMul parity with separate matmul and sigmoid multiply" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const m: c_int = 4;
    const e: c_int = 256;
    const k_top: c_int = 8;
    const h: c_int = 2048;

    var x = try makeRandBf16(1601, &[_]c_int{ m, h }, 0.3, s);
    defer own.drop(&x);
    var r_logits = try makeRandBf16(1602, &[_]c_int{ m, e }, 1.5, s);
    defer own.drop(&r_logits);
    var seg_w = try makeRandBf16(1603, &[_]c_int{ h, 1 }, 0.2, s);
    defer own.drop(&seg_w);
    var s_down = try makeRandBf16(1604, &[_]c_int{ m, h }, 0.4, s);
    defer own.drop(&s_down);

    var empty_bias = mlx.mlx_array_new();
    defer own.drop(&empty_bias);
    var rt = (try kit.blocks.moe.router_kernel.moeRouterTopK(
        s,
        r_logits,
        empty_bias,
        k_top,
        .softmax,
        true,
        1.0,
        .bfloat16,
        0,
        0,
        .{ .x = x, .w = seg_w },
    )) orelse return error.FusedRouterDeclined;
    defer {
        own.drop(&rt.inds);
        own.drop(&rt.norm_scores);
        own.drop(&rt.gate_logit);
    }

    var gl2 = mlx.mlx_array_new();
    defer own.drop(&gl2);
    try mlx.check(mlx.mlx_reshape(&gl2, rt.gate_logit, &[_]c_int{ m, 1 }, 2, s));
    var fused_out = (try kit.blocks.attention.gates.fusedSigmoidGateMul(s, s_down, gl2, 1)) orelse return error.FusedGateDeclined;
    defer own.drop(&fused_out);

    var ref_l = mlx.mlx_array_new();
    defer own.drop(&ref_l);
    try mlx.check(mlx.mlx_matmul(&ref_l, x, seg_w, s));
    var ref_sig = mlx.mlx_array_new();
    defer own.drop(&ref_sig);
    try mlx.check(mlx.mlx_sigmoid(&ref_sig, ref_l, s));
    var ref_out = mlx.mlx_array_new();
    defer own.drop(&ref_out);
    try mlx.check(mlx.mlx_multiply(&ref_out, s_down, ref_sig, s));

    const got = try readF32(fused_out, s);
    defer std.heap.c_allocator.free(got);
    const ref = try readF32(ref_out, s);
    defer std.heap.c_allocator.free(ref);
    try testing.expect(cosine(got, ref) > 0.9999);
}

test "gpu-q4h8: HeadQsaState snapshot and restore preserves exact raw_tail, pooled, and hist_len" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var hq: mtp.HeadQsaState = .{};
    defer hq.deinit();

    var p0 = try makeRandBf16(1701, &[_]c_int{ 1, 4, 128 }, 0.3, s);
    defer own.drop(&p0);
    var t0 = try makeRandBf16(1702, &[_]c_int{ 1, 2, 128 }, 0.3, s);
    defer own.drop(&t0);
    const p_orig = try readF32(p0, s);
    defer std.heap.c_allocator.free(p_orig);
    const t_orig = try readF32(t0, s);
    defer std.heap.c_allocator.free(t_orig);

    hq.layer.pooled.set(own.take(&p0));
    hq.layer.raw_tail.set(own.take(&t0));
    hq.layer.hist_len = 18;

    var snap0 = try hq.snapshot();
    defer snap0.deinit();

    var p1 = try makeRandBf16(1703, &[_]c_int{ 1, 5, 128 }, 0.3, s);
    defer own.drop(&p1);
    var t1 = try makeRandBf16(1704, &[_]c_int{ 1, 1, 128 }, 0.3, s);
    defer own.drop(&t1);
    hq.layer.pooled.set(own.take(&p1));
    hq.layer.raw_tail.set(own.take(&t1));
    hq.layer.hist_len = 21;

    try hq.restoreSnapshot(&snap0);
    try testing.expectEqual(@as(c_int, 18), hq.layer.hist_len);
    const p_rest = try readF32(hq.layer.pooled.get(), s);
    defer std.heap.c_allocator.free(p_rest);
    const t_rest = try readF32(hq.layer.raw_tail.get(), s);
    defer std.heap.c_allocator.free(t_rest);
    try testing.expectEqualSlices(f32, p_orig, p_rest);
    try testing.expectEqualSlices(f32, t_orig, t_rest);
}

test "gpu-q4h8: HINT4L TurboNAX kernels & forwardRoutedHint4l match unpacked HINT8 across G16/G32 and M=1,4,64" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    try tnx.hint8_moe_fused.runParityTests(s);
    try tnx.hint4l.moe.runParityTests(s);

    const alloc = std.heap.c_allocator;
    const e: usize = 8;
    const k_dim: usize = 512;
    const inter: usize = 256;
    const topk: usize = 4;
    const nb_k = k_dim / 256;
    const nb_i = inter / 256;

    var prng = std.Random.DefaultPrng.init(0x944B1);
    const rnd = prng.random();

    const h4_cases = [_]struct { gs: u32, is_m8: bool }{
        .{ .gs = 16, .is_m8 = false },
        .{ .gs = 32, .is_m8 = false },
        .{ .gs = 16, .is_m8 = true },
    };
    for (h4_cases) |h4c| {
        const g_size = h4c.gs;
        const gu_w_buf = try alloc.alloc(u8, e * 2 * inter * (k_dim / 2));
        defer alloc.free(gu_w_buf);
        const dn_w_buf = try alloc.alloc(u8, e * k_dim * (inter / 2));
        defer alloc.free(dn_w_buf);
        for (gu_w_buf) |*b| b.* = rnd.int(u8);
        for (dn_w_buf) |*b| b.* = rnd.int(u8);

        const gu_s_buf = try alloc.alloc(f32, e * 2 * inter * nb_k);
        defer alloc.free(gu_s_buf);
        const dn_s_buf = try alloc.alloc(f32, e * k_dim * nb_i);
        defer alloc.free(dn_s_buf);
        for (gu_s_buf) |*v| v.* = (0.4 + rnd.float(f32)) / 256.0;
        for (dn_s_buf) |*v| v.* = (0.4 + rnd.float(f32)) / 256.0;

        var gu_q = mlx.mlx_array_new_data(gu_w_buf.ptr, &[_]c_int{ e, 2 * inter, k_dim / 2 }, 3, .uint8);
        defer own.drop(&gu_q);
        var dn_q = mlx.mlx_array_new_data(dn_w_buf.ptr, &[_]c_int{ e, k_dim, inter / 2 }, 3, .uint8);
        defer own.drop(&dn_q);
        var gu_s = mlx.mlx_array_new_data(gu_s_buf.ptr, &[_]c_int{ e, 2 * inter, nb_k }, 3, .float32);
        defer own.drop(&gu_s);
        var dn_s = mlx.mlx_array_new_data(dn_s_buf.ptr, &[_]c_int{ e, k_dim, nb_i }, 3, .float32);
        defer own.drop(&dn_s);

        var gu_m = mlx.mlx_array_new();
        defer own.drop(&gu_m);
        var dn_m = mlx.mlx_array_new();
        defer own.drop(&dn_m);
        if (h4c.is_m8) {
            const gm = try alloc.alloc(u8, e * 2 * inter * (k_dim / 16));
            defer alloc.free(gm);
            const dm = try alloc.alloc(u8, e * k_dim * (inter / 16));
            defer alloc.free(dm);
            for (gm) |*v| v.* = rnd.int(u8);
            for (dm) |*v| v.* = rnd.int(u8);
            gu_m = mlx.mlx_array_new_data(gm.ptr, &[_]c_int{ e, 2 * inter, k_dim / 16 }, 3, .uint8);
            dn_m = mlx.mlx_array_new_data(dm.ptr, &[_]c_int{ e, k_dim, inter / 16 }, 3, .uint8);
        } else if (g_size == 16) {
            const gm = try alloc.alloc(u64, e * 2 * inter * nb_k);
            defer alloc.free(gm);
            const dm = try alloc.alloc(u64, e * k_dim * nb_i);
            defer alloc.free(dm);
            for (gm) |*v| v.* = rnd.int(u64);
            for (dm) |*v| v.* = rnd.int(u64);
            gu_m = mlx.mlx_array_new_data(gm.ptr, &[_]c_int{ e, 2 * inter, nb_k }, 3, .uint64);
            dn_m = mlx.mlx_array_new_data(dm.ptr, &[_]c_int{ e, k_dim, nb_i }, 3, .uint64);
        } else {
            const gm = try alloc.alloc(u32, e * 2 * inter * nb_k);
            defer alloc.free(gm);
            const dm = try alloc.alloc(u32, e * k_dim * nb_i);
            defer alloc.free(dm);
            for (gm) |*v| v.* = rnd.int(u32);
            for (dm) |*v| v.* = rnd.int(u32);
            gu_m = mlx.mlx_array_new_data(gm.ptr, &[_]c_int{ e, 2 * inter, nb_k }, 3, .uint32);
            dn_m = mlx.mlx_array_new_data(dm.ptr, &[_]c_int{ e, k_dim, nb_i }, 3, .uint32);
        }

        const got_g = try h8m.validateHint4lExperts(gu_q, gu_m, gu_s, dn_q, dn_m, dn_s, e, k_dim, inter);
        try testing.expectEqual(g_size, got_g);

        var gu_i8 = try tnx.hint4l.moe.unpackHint4lMoeToI8(gu_q, gu_m, e, 2 * inter, k_dim, g_size, s);
        defer own.drop(&gu_i8);
        var dn_i8 = try tnx.hint4l.moe.unpackHint4lMoeToI8(dn_q, dn_m, e, k_dim, inter, g_size, s);
        defer own.drop(&dn_i8);

        const h4_w: @FieldType(h8m.RoutedExperts, "hint4l") = .{
            .gate_up_q = gu_q,
            .gate_up_m = gu_m,
            .gate_up_s = gu_s,
            .down_q = dn_q,
            .down_m = dn_m,
            .down_s = dn_s,
            .group_size = g_size,
        };
        const h8_w: @FieldType(h8m.RoutedExperts, "hint8") = .{
            .gate_up_q = gu_i8,
            .gate_up_s = gu_s,
            .down_q = dn_i8,
            .down_s = dn_s,
        };

        for ([_]usize{ 1, 4, 64 }) |m_rows| {
            var x = try makeRandBf16(1800 + m_rows + g_size, &[_]c_int{ @intCast(m_rows), k_dim }, 0.5, s);
            defer own.drop(&x);
            const inds_buf = try alloc.alloc(u32, m_rows * topk);
            defer alloc.free(inds_buf);
            const scores_buf = try alloc.alloc(f32, m_rows * topk);
            defer alloc.free(scores_buf);
            for (0..m_rows) |tok| {
                var sum_w: f32 = 0.0;
                for (0..topk) |ti| {
                    inds_buf[tok * topk + ti] = @intCast((tok * 3 + ti * 2) % e);
                    scores_buf[tok * topk + ti] = 0.25 + @as(f32, @floatFromInt(ti)) * 0.1;
                    sum_w += scores_buf[tok * topk + ti];
                }
                for (0..topk) |ti| scores_buf[tok * topk + ti] /= sum_w;
            }
            var inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{ @intCast(m_rows), topk }, 2, .uint32);
            defer own.drop(&inds_arr);
            var sc_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{ @intCast(m_rows), topk }, 2, .float32);
            defer own.drop(&sc_f32);
            var sc_bf = mlx.mlx_array_new();
            defer own.drop(&sc_bf);
            try mlx.check(mlx.mlx_astype(&sc_bf, sc_f32, .bfloat16, s));

            var ac4: h8l.ActCache = .{};
            defer ac4.deinit();
            var ac8: h8l.ActCache = .{};
            defer ac8.deinit();

            var out4 = try h8m.forwardRoutedHint4l(x, inds_arr, sc_bf, &h4_w, &ac4, e, topk, k_dim, inter, .bfloat16, s);
            defer own.drop(&out4);
            var out8 = try h8m.forwardRoutedHint8(x, inds_arr, sc_bf, &h8_w, &ac8, e, topk, k_dim, inter, .bfloat16, s);
            defer own.drop(&out8);

            const got = try readF32(out4, s);
            defer alloc.free(got);
            const ref = try readF32(out8, s);
            defer alloc.free(ref);
            try testing.expect(cosine(got, ref) > 0.9999);

            // W8A8 HINT4L decode GEMV (MODE 8 & 9, WITH_SHARED=0 and 1) parity for M=1,3,4
            if (m_rows == 1 or m_rows == 4) {
                const k_c: c_int = @intCast(k_dim);
                const i_c: c_int = @intCast(inter);
                const tk_c: c_int = @intCast(topk);
                for ([_]c_int{ @intCast(m_rows), 3 }) |mw| {
                    const tp: c_int = mw * tk_c;
                    var x_w = try makeRandBf16(1900 + @as(u64, @intCast(mw)) + g_size, &[_]c_int{ mw, k_c }, 0.5, s);
                    defer own.drop(&x_w);
                    const wi_buf = try alloc.alloc(u32, @intCast(tp));
                    defer alloc.free(wi_buf);
                    const ws_buf = try alloc.alloc(f32, @intCast(tp));
                    defer alloc.free(ws_buf);
                    for (0..@as(usize, @intCast(mw))) |tok| {
                        var sum_w: f32 = 0.0;
                        for (0..topk) |ti| {
                            wi_buf[tok * topk + ti] = @intCast((tok * 3 + ti * 2) % e);
                            ws_buf[tok * topk + ti] = 0.25 + @as(f32, @floatFromInt(ti)) * 0.1;
                            sum_w += ws_buf[tok * topk + ti];
                        }
                        for (0..topk) |ti| ws_buf[tok * topk + ti] /= sum_w;
                    }
                    var inds_flat = mlx.mlx_array_new_data(wi_buf.ptr, &[_]c_int{tp}, 1, .uint32);
                    defer own.drop(&inds_flat);
                    var sc_w32 = mlx.mlx_array_new_data(ws_buf.ptr, &[_]c_int{ mw, tk_c }, 2, .float32);
                    defer own.drop(&sc_w32);
                    var sc_wbf = mlx.mlx_array_new();
                    defer own.drop(&sc_wbf);
                    try mlx.check(mlx.mlx_astype(&sc_wbf, sc_w32, .bfloat16, s));

                    const fmt_i = tnx.hint8Format(@intCast(inter)).?;
                    var qx = try tnx.quantizeActSmallM(x_w, true, s);
                    defer qx.deinit();

                    // Unpacked HINT8 W8A8 reference
                    var y1_ref = try tnx.hint8_moe_fused.moeGemvB256I8(qx.q, qx.s, gu_i8, gu_s, inds_flat, tp, 2 * i_c, k_c, tk_c, true, .bfloat16, s);
                    defer own.drop(&y1_ref);
                    var qa_ref = try tnx.hint8_moe_fused.swigluQuantHint8(y1_ref, fmt_i, s);
                    defer qa_ref.deinit();
                    var y2_ref = try tnx.hint8_moe_fused.moeGemvStage2WeightedSumI8(qa_ref.q, qa_ref.s, dn_i8, dn_s, inds_flat, sc_wbf, mw, k_c, i_c, tk_c, .bfloat16, s);
                    defer own.drop(&y2_ref);

                    // HINT4L W8A8 MODE 8 & 9
                    var y1_h4 = try tnx.hint4l.moe.moeGemvHint4lB256I8(qx.q, qx.s, gu_q, gu_m, gu_s, inds_flat, tp, 2 * i_c, k_c, tk_c, true, g_size, .bfloat16, s);
                    defer own.drop(&y1_h4);
                    var qa_h4 = try tnx.hint8_moe_fused.swigluQuantHint8(y1_h4, fmt_i, s);
                    defer qa_h4.deinit();
                    var y2_h4 = try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSumI8(qa_h4.q, qa_h4.s, dn_q, dn_m, dn_s, inds_flat, sc_wbf, mw, k_c, i_c, tk_c, g_size, .bfloat16, s);
                    defer own.drop(&y2_h4);

                    const g8 = try readF32(y2_h4, s);
                    defer alloc.free(g8);
                    const r8 = try readF32(y2_ref, s);
                    defer alloc.free(r8);
                    const cos_y2 = cosine(g8, r8);
                    if (cos_y2 <= 0.9995) {
                        std.debug.print("HINT4L W8A8 Stage2 cos G={d} M={d}: cos={d:.6} g0={d:.4} r0={d:.4}\n", .{ g_size, mw, cos_y2, g8[0], r8[0] });
                    }
                    try testing.expect(cos_y2 > 0.9995);

                    // WITH_SHARED=1 parity against Stage2I8 + moeAddSharedGate (HINT4L & HINT8)
                    var s_dn = try makeRandBf16(1950 + @as(u64, @intCast(mw)), &[_]c_int{ mw, k_c }, 0.4, s);
                    defer own.drop(&s_dn);
                    var s_gt = try makeRandBf16(1960 + @as(u64, @intCast(mw)), &[_]c_int{ mw, 1 }, 0.7, s);
                    defer own.drop(&s_gt);

                    var h4_unfused = try tnx.hint8_moe_fused.moeAddSharedGate(y2_h4, s_dn, s_gt, mw, k_c, .bfloat16, s);
                    defer own.drop(&h4_unfused);
                    var h4_fused = try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSumSharedI8(qa_h4.q, qa_h4.s, dn_q, dn_m, dn_s, inds_flat, sc_wbf, s_dn, s_gt, mw, k_c, i_c, tk_c, g_size, .bfloat16, s);
                    defer own.drop(&h4_fused);
                    const h4_fa = try readF32(h4_fused, s);
                    defer alloc.free(h4_fa);
                    const h4_ua = try readF32(h4_unfused, s);
                    defer alloc.free(h4_ua);
                    var h4_max: f32 = 0.0;
                    for (h4_fa, h4_ua) |va, vb| h4_max = @max(h4_max, @abs(va - vb));
                    const cos_h4s = cosine(h4_fa, h4_ua);
                    if (cos_h4s <= 0.9999 or h4_max >= 0.05) {
                        std.debug.print("HINT4L SharedI8 G={d} M={d}: cos={d:.6} max_abs={e:.3}\n", .{ g_size, mw, cos_h4s, h4_max });
                    }
                    try testing.expect(cos_h4s > 0.9999 and h4_max < 0.05);

                    var h8_unfused = try tnx.hint8_moe_fused.moeAddSharedGate(y2_ref, s_dn, s_gt, mw, k_c, .bfloat16, s);
                    defer own.drop(&h8_unfused);
                    var h8_fused = try tnx.hint8_moe_fused.moeGemvStage2WeightedSumSharedI8(qa_ref.q, qa_ref.s, dn_i8, dn_s, inds_flat, sc_wbf, s_dn, s_gt, mw, k_c, i_c, tk_c, .bfloat16, s);
                    defer own.drop(&h8_fused);
                    const h8_fa = try readF32(h8_fused, s);
                    defer alloc.free(h8_fa);
                    const h8_ua = try readF32(h8_unfused, s);
                    defer alloc.free(h8_ua);
                    var h8_max: f32 = 0.0;
                    for (h8_fa, h8_ua) |va, vb| h8_max = @max(h8_max, @abs(va - vb));
                    const cos_h8s = cosine(h8_fa, h8_ua);
                    if (cos_h8s <= 0.9999 or h8_max >= 0.05) {
                        std.debug.print("HINT8 SharedI8 G={d} M={d}: cos={d:.6} max_abs={e:.3}\n", .{ g_size, mw, cos_h8s, h8_max });
                    }
                    try testing.expect(cos_h8s > 0.9999 and h8_max < 0.05);

                    // F32/BF16 WITH_SHARED=1 parity against Stage2 + moeAddSharedGate (HINT4L & HINT8)
                    var x_r = try tnx.rotateHint8XWithDtype(x_w, .float32, s);
                    defer own.drop(&x_r);

                    var y1_f4 = try tnx.hint4l.moe.moeGemvHint4lB256(x_r, gu_q, gu_m, gu_s, inds_flat, tp, 2 * i_c, k_c, tk_c, true, g_size, .bfloat16, s);
                    defer own.drop(&y1_f4);
                    var a_r4 = try tnx.hint8_moe_fused.swigluRotHint8(y1_f4, .bfloat16, s);
                    defer own.drop(&a_r4);
                    var y2_f4 = try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSum(a_r4, dn_q, dn_m, dn_s, inds_flat, sc_wbf, mw, k_c, i_c, tk_c, g_size, .bfloat16, s);
                    defer own.drop(&y2_f4);
                    var f4_unfus = try tnx.hint8_moe_fused.moeAddSharedGate(y2_f4, s_dn, s_gt, mw, k_c, .bfloat16, s);
                    defer own.drop(&f4_unfus);
                    var f4_fus = try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSumShared(a_r4, dn_q, dn_m, dn_s, inds_flat, sc_wbf, s_dn, s_gt, mw, k_c, i_c, tk_c, g_size, .bfloat16, s);
                    defer own.drop(&f4_fus);
                    const f4_fa = try readF32(f4_fus, s);
                    defer alloc.free(f4_fa);
                    const f4_ua = try readF32(f4_unfus, s);
                    defer alloc.free(f4_ua);
                    var f4_max: f32 = 0.0;
                    for (f4_fa, f4_ua) |va, vb| f4_max = @max(f4_max, @abs(va - vb));
                    const cos_f4s = cosine(f4_fa, f4_ua);
                    if (cos_f4s <= 0.9999 or f4_max >= 0.05) {
                        std.debug.print("HINT4L Shared G={d} M={d}: cos={d:.6} max_abs={e:.3}\n", .{ g_size, mw, cos_f4s, f4_max });
                    }
                    try testing.expect(cos_f4s > 0.9999 and f4_max < 0.05);

                    var y1_f8 = try tnx.hint8_moe.moeGemvB256(x_r, gu_i8, gu_s, inds_flat, tp, 2 * i_c, k_c, tk_c, true, .bfloat16, s);
                    defer own.drop(&y1_f8);
                    var a_r8 = try tnx.hint8_moe_fused.swigluRotHint8(y1_f8, .bfloat16, s);
                    defer own.drop(&a_r8);
                    var y2_f8 = try tnx.hint8_moe_fused.moeGemvStage2WeightedSum(a_r8, dn_i8, dn_s, inds_flat, sc_wbf, mw, k_c, i_c, tk_c, .bfloat16, s);
                    defer own.drop(&y2_f8);
                    var f8_unfus = try tnx.hint8_moe_fused.moeAddSharedGate(y2_f8, s_dn, s_gt, mw, k_c, .bfloat16, s);
                    defer own.drop(&f8_unfus);
                    var f8_fus = try tnx.hint8_moe_fused.moeGemvStage2WeightedSumShared(a_r8, dn_i8, dn_s, inds_flat, sc_wbf, s_dn, s_gt, mw, k_c, i_c, tk_c, .bfloat16, s);
                    defer own.drop(&f8_fus);
                    const f8_fa = try readF32(f8_fus, s);
                    defer alloc.free(f8_fa);
                    const f8_ua = try readF32(f8_unfus, s);
                    defer alloc.free(f8_ua);
                    var f8_max: f32 = 0.0;
                    for (f8_fa, f8_ua) |va, vb| f8_max = @max(f8_max, @abs(va - vb));
                    const cos_f8s = cosine(f8_fa, f8_ua);
                    if (cos_f8s <= 0.9999 or f8_max >= 0.05) {
                        std.debug.print("HINT8 Shared G={d} M={d}: cos={d:.6} max_abs={e:.3}\n", .{ g_size, mw, cos_f8s, f8_max });
                    }
                    try testing.expect(cos_f8s > 0.9999 and f8_max < 0.05);
                }
            }
        }
    }

    // Fused 2-launch HINT4L-M8 decode parity (MODE 10 + MODE 3 INLINE_ACT_ROT, WITH_SHARED=0 and 1, M=1,3,4)
    {
        const e5: usize = 8;
        const k5: usize = 512;
        const inter5: usize = 512;
        const tk5: usize = 8;
        const gu_w5 = try alloc.alloc(u8, e5 * 2 * inter5 * (k5 / 2));
        defer alloc.free(gu_w5);
        const dn_w5 = try alloc.alloc(u8, e5 * k5 * (inter5 / 2));
        defer alloc.free(dn_w5);
        for (gu_w5) |*b| b.* = rnd.int(u8);
        for (dn_w5) |*b| b.* = rnd.int(u8);
        const gu_m5_buf = try alloc.alloc(u8, e5 * 2 * inter5 * (k5 / 16));
        defer alloc.free(gu_m5_buf);
        const dn_m5_buf = try alloc.alloc(u8, e5 * k5 * (inter5 / 16));
        defer alloc.free(dn_m5_buf);
        for (gu_m5_buf) |*v| v.* = rnd.int(u8);
        for (dn_m5_buf) |*v| v.* = rnd.int(u8);
        const gu_s5_buf = try alloc.alloc(f32, e5 * 2 * inter5 * (k5 / 256));
        defer alloc.free(gu_s5_buf);
        const dn_s5_buf = try alloc.alloc(f32, e5 * k5 * (inter5 / 256));
        defer alloc.free(dn_s5_buf);
        for (gu_s5_buf) |*v| v.* = (0.4 + rnd.float(f32)) / 256.0;
        for (dn_s5_buf) |*v| v.* = (0.4 + rnd.float(f32)) / 256.0;

        var gu_q5 = mlx.mlx_array_new_data(gu_w5.ptr, &[_]c_int{ e5, 2 * inter5, k5 / 2 }, 3, .uint8);
        defer own.drop(&gu_q5);
        var dn_q5 = mlx.mlx_array_new_data(dn_w5.ptr, &[_]c_int{ e5, k5, inter5 / 2 }, 3, .uint8);
        defer own.drop(&dn_q5);
        var gu_m5 = mlx.mlx_array_new_data(gu_m5_buf.ptr, &[_]c_int{ e5, 2 * inter5, k5 / 16 }, 3, .uint8);
        defer own.drop(&gu_m5);
        var dn_m5 = mlx.mlx_array_new_data(dn_m5_buf.ptr, &[_]c_int{ e5, k5, inter5 / 16 }, 3, .uint8);
        defer own.drop(&dn_m5);
        var gu_s5 = mlx.mlx_array_new_data(gu_s5_buf.ptr, &[_]c_int{ e5, 2 * inter5, k5 / 256 }, 3, .float32);
        defer own.drop(&gu_s5);
        var dn_s5 = mlx.mlx_array_new_data(dn_s5_buf.ptr, &[_]c_int{ e5, k5, inter5 / 256 }, 3, .float32);
        defer own.drop(&dn_s5);
        var gu_i8_5 = try tnx.hint4l.moe.unpackHint4lMoeToI8(gu_q5, gu_m5, e5, 2 * inter5, k5, 16, s);
        defer own.drop(&gu_i8_5);
        var dn_i8_5 = try tnx.hint4l.moe.unpackHint4lMoeToI8(dn_q5, dn_m5, e5, k5, inter5, 16, s);
        defer own.drop(&dn_i8_5);
        const h8_w5: @FieldType(h8m.RoutedExperts, "hint8") = .{
            .gate_up_q = gu_i8_5,
            .gate_up_s = gu_s5,
            .down_q = dn_i8_5,
            .down_s = dn_s5,
        };

        for ([_]c_int{ 1, 3, 4 }) |mw| {
            const tp: c_int = mw * @as(c_int, tk5);
            var x5 = try makeRandBf16(1980 + @as(u64, @intCast(mw)), &[_]c_int{ mw, k5 }, 0.5, s);
            defer own.drop(&x5);
            const ib5 = try alloc.alloc(u32, @intCast(tp));
            defer alloc.free(ib5);
            const sb5 = try alloc.alloc(f32, @intCast(tp));
            defer alloc.free(sb5);
            for (0..@as(usize, @intCast(mw))) |tok| {
                var sum_w: f32 = 0.0;
                for (0..tk5) |ti| {
                    ib5[tok * tk5 + ti] = @intCast((tok * 3 + ti) % e5);
                    sb5[tok * tk5 + ti] = 0.25 + @as(f32, @floatFromInt(ti)) * 0.05;
                    sum_w += sb5[tok * tk5 + ti];
                }
                for (0..tk5) |ti| sb5[tok * tk5 + ti] /= sum_w;
            }
            var ia5 = mlx.mlx_array_new_data(ib5.ptr, &[_]c_int{ mw, tk5 }, 2, .uint32);
            defer own.drop(&ia5);
            var ia5_flat = mlx.mlx_array_new();
            defer own.drop(&ia5_flat);
            try mlx.check(mlx.mlx_reshape(&ia5_flat, ia5, &[_]c_int{tp}, 1, s));
            var sf5 = mlx.mlx_array_new_data(sb5.ptr, &[_]c_int{ mw, tk5 }, 2, .float32);
            defer own.drop(&sf5);
            var sbf5 = mlx.mlx_array_new();
            defer own.drop(&sbf5);
            try mlx.check(mlx.mlx_astype(&sbf5, sf5, .bfloat16, s));

            var ac_r: h8l.ActCache = .{};
            defer ac_r.deinit();
            var ref_routed = try h8m.forwardRoutedHint8(x5, ia5, sbf5, &h8_w5, &ac_r, e5, tk5, k5, inter5, .bfloat16, s);
            defer own.drop(&ref_routed);
            var xr5 = try tnx.rotateHint8XWithDtype(x5, .bfloat16, s);
            defer own.drop(&xr5);
            var act5 = try tnx.hint4l.moe.moeGemvHint4lStage1Swiglu(xr5, gu_q5, gu_m5, gu_s5, ia5_flat, tp, inter5, k5, tk5, 16, .bfloat16, s);
            defer own.drop(&act5);
            var got_routed = try tnx.hint4l.moe.moeGemvHint4lStage2RotWsum(act5, dn_q5, dn_m5, dn_s5, ia5_flat, sbf5, mw, k5, inter5, tk5, 16, .bfloat16, s);
            defer own.drop(&got_routed);
            const gr_f = try readF32(got_routed, s);
            defer alloc.free(gr_f);
            const rr_f = try readF32(ref_routed, s);
            defer alloc.free(rr_f);
            try testing.expect(cosine(gr_f, rr_f) > 0.9999);

            var s_dn5 = try makeRandBf16(1990 + @as(u64, @intCast(mw)), &[_]c_int{ mw, k5 }, 0.4, s);
            defer own.drop(&s_dn5);
            var s_gt5 = try makeRandBf16(1995 + @as(u64, @intCast(mw)), &[_]c_int{ mw, 1 }, 0.7, s);
            defer own.drop(&s_gt5);
            var ref_sh = try tnx.hint8_moe_fused.moeAddSharedGate(ref_routed, s_dn5, s_gt5, mw, k5, .bfloat16, s);
            defer own.drop(&ref_sh);
            var got_sh = try tnx.hint4l.moe.moeGemvHint4lStage2RotWsumShared(act5, dn_q5, dn_m5, dn_s5, ia5_flat, sbf5, s_dn5, s_gt5, mw, k5, inter5, tk5, 16, .bfloat16, s);
            defer own.drop(&got_sh);
            const gs_f = try readF32(got_sh, s);
            defer alloc.free(gs_f);
            const rs_f = try readF32(ref_sh, s);
            defer alloc.free(rs_f);
            try testing.expect(cosine(gs_f, rs_f) > 0.9999);

            // MODE 2 + MODE 3 INLINE_ACT_ROT=2 parity (WITH_SHARED=0 and 1)
            var gu5 = try tnx.hint4l.moe.moeGemvHint4lB256(xr5, gu_q5, gu_m5, gu_s5, ia5_flat, tp, 2 * inter5, k5, tk5, true, 16, .bfloat16, s);
            defer own.drop(&gu5);
            var got_m2_routed = try tnx.hint4l.moe.moeGemvHint4lStage2SwigluRotWsum(gu5, dn_q5, dn_m5, dn_s5, ia5_flat, sbf5, mw, k5, inter5, tk5, 16, .bfloat16, s);
            defer own.drop(&got_m2_routed);
            const gm2_f = try readF32(got_m2_routed, s);
            defer alloc.free(gm2_f);
            try testing.expect(cosine(gm2_f, rr_f) > 0.9999);

            var got_m2_sh = try tnx.hint4l.moe.moeGemvHint4lStage2SwigluRotWsumShared(gu5, dn_q5, dn_m5, dn_s5, ia5_flat, sbf5, s_dn5, s_gt5, mw, k5, inter5, tk5, 16, .bfloat16, s);
            defer own.drop(&got_m2_sh);
            const gm2s_f = try readF32(got_m2_sh, s);
            defer alloc.free(gm2s_f);
            try testing.expect(cosine(gm2s_f, rs_f) > 0.9999);
        }
    }
}

test "gpu-q4h8: TurboNAX QSA score, top-k, prefill, and decode parity (S=1,4,6)" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    try tnx.qsa.runParityTests(mlx.gpuStream());
}

fn nowNs() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, @intCast(ts.sec)) * 1_000_000_000 + @as(i64, @intCast(ts.nsec));
}

fn evalSync(arr: mlx.mlx_array) !void {
    const ev = mlx.mlx_vector_array_new_value(arr);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));
}

fn evalAll(arrs: []const mlx.mlx_array) !void {
    const ev = mlx.mlx_vector_array_new_data(arrs.ptr, arrs.len);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));
}

fn freeSlice(arrs: []mlx.mlx_array) void {
    for (arrs) |*a| {
        if (a.ctx != null) {
            own.drop(&a.*);
        }
    }
}

fn benchLinear2d(x: mlx.mlx_array, lw: *const h8l.LinearWeight, s: mlx.mlx_stream, warmup: usize, iters: usize) !f64 {
    for (0..warmup) |_| {
        var y = try h8l.matmul(x, lw, null, s);
        defer own.drop(&y);
        try evalSync(y);
    }
    var outs: [40]mlx.mlx_array = @splat(.{});
    defer freeSlice(&outs);
    const n_it = @min(iters, outs.len);
    const t0 = nowNs();
    for (0..n_it) |i| {
        outs[i] = try h8l.matmul(x, lw, null, s);
    }
    try evalAll(outs[0..n_it]);
    return @as(f64, @floatFromInt(nowNs() - t0)) / (@as(f64, @floatFromInt(n_it)) * 1_000_000.0);
}

fn makeHint8Linear(seed: u64, rows: c_int, cols: c_int, s: mlx.mlx_stream) !h8l.LinearWeight {
    const fmt = tnx.hint8Format(@intCast(cols)) orelse return error.InvalidHint8Shape;
    var w = try makeRandBf16(seed, &[_]c_int{ rows, cols }, 0.2, s);
    defer own.drop(&w);
    const qw = try tnx.quantizeI8(w, fmt, .w, s);
    try evalSync(qw.q);
    try evalSync(qw.s);
    return .{ .hint8 = .{ .q = qw.q, .s = qw.s, .fmt = fmt, .rows = @intCast(rows), .cols = @intCast(cols) } };
}

test "gpu-q4h8: HINT4L real-shape E=256 M=1,4,256 parity and MoE timing (QWEN4_BENCH_PROFILE)" {
    if (std.c.getenv("QWEN4_BENCH_PROFILE") == null) return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    const e: usize = 256;
    const k_dim: usize = 2048;
    const inter: usize = 512;
    const topk: usize = 8;
    const g_size: u32 = 16;
    const nb_k = k_dim / 256;
    const nb_i = inter / 256;

    var prng = std.Random.DefaultPrng.init(0x944E256);
    const rnd = prng.random();

    const gu_w_buf = try alloc.alloc(u8, e * 2 * inter * (k_dim / 2));
    defer alloc.free(gu_w_buf);
    const dn_w_buf = try alloc.alloc(u8, e * k_dim * (inter / 2));
    defer alloc.free(dn_w_buf);
    for (gu_w_buf) |*b| b.* = rnd.int(u8);
    for (dn_w_buf) |*b| b.* = rnd.int(u8);

    const gu_m_buf = try alloc.alloc(u64, e * 2 * inter * nb_k);
    defer alloc.free(gu_m_buf);
    const dn_m_buf = try alloc.alloc(u64, e * k_dim * nb_i);
    defer alloc.free(dn_m_buf);
    for (gu_m_buf) |*v| v.* = rnd.int(u64);
    for (dn_m_buf) |*v| v.* = rnd.int(u64);

    const gu_s_buf = try alloc.alloc(f32, e * 2 * inter * nb_k);
    defer alloc.free(gu_s_buf);
    const dn_s_buf = try alloc.alloc(f32, e * k_dim * nb_i);
    defer alloc.free(dn_s_buf);
    for (gu_s_buf) |*v| v.* = (0.4 + rnd.float(f32)) / 256.0;
    for (dn_s_buf) |*v| v.* = (0.4 + rnd.float(f32)) / 256.0;

    var gu_q = mlx.mlx_array_new_data(gu_w_buf.ptr, &[_]c_int{ e, 2 * inter, k_dim / 2 }, 3, .uint8);
    defer own.drop(&gu_q);
    var dn_q = mlx.mlx_array_new_data(dn_w_buf.ptr, &[_]c_int{ e, k_dim, inter / 2 }, 3, .uint8);
    defer own.drop(&dn_q);
    var gu_m = mlx.mlx_array_new_data(gu_m_buf.ptr, &[_]c_int{ e, 2 * inter, nb_k }, 3, .uint64);
    defer own.drop(&gu_m);
    var dn_m = mlx.mlx_array_new_data(dn_m_buf.ptr, &[_]c_int{ e, k_dim, nb_i }, 3, .uint64);
    defer own.drop(&dn_m);
    var gu_s = mlx.mlx_array_new_data(gu_s_buf.ptr, &[_]c_int{ e, 2 * inter, nb_k }, 3, .float32);
    defer own.drop(&gu_s);
    var dn_s = mlx.mlx_array_new_data(dn_s_buf.ptr, &[_]c_int{ e, k_dim, nb_i }, 3, .float32);
    defer own.drop(&dn_s);
    try evalAll(&[_]mlx.mlx_array{ gu_q, dn_q, gu_m, dn_m, gu_s, dn_s });

    var gu_i8 = try tnx.hint4l.moe.unpackHint4lMoeToI8(gu_q, gu_m, e, 2 * inter, k_dim, g_size, s);
    defer own.drop(&gu_i8);
    var dn_i8 = try tnx.hint4l.moe.unpackHint4lMoeToI8(dn_q, dn_m, e, k_dim, inter, g_size, s);
    defer own.drop(&dn_i8);
    try evalAll(&[_]mlx.mlx_array{ gu_i8, dn_i8 });

    const h4_w: @FieldType(h8m.RoutedExperts, "hint4l") = .{
        .gate_up_q = gu_q,
        .gate_up_m = gu_m,
        .gate_up_s = gu_s,
        .down_q = dn_q,
        .down_m = dn_m,
        .down_s = dn_s,
        .group_size = g_size,
    };
    const h8_w: @FieldType(h8m.RoutedExperts, "hint8") = .{
        .gate_up_q = gu_i8,
        .gate_up_s = gu_s,
        .down_q = dn_i8,
        .down_s = dn_s,
    };

    const fmt_k = tnx.hint8Format(@intCast(k_dim)).?;
    const fmt_i = tnx.hint8Format(@intCast(inter)).?;

    std.debug.print("\n=== REAL-SHAPE MoE PIPELINED BENCH & PARITY (E=256, topk=8, I=512, K=2048) ===\n", .{});
    for ([_]usize{ 1, 3, 4, 8, 12, 16, 256 }) |m_rows| {
        const m_c: c_int = @intCast(m_rows);
        const total_pairs: c_int = m_c * @as(c_int, topk);
        var x = try makeRandBf16(2000 + m_rows, &[_]c_int{ m_c, k_dim }, 0.5, s);
        defer own.drop(&x);
        const inds_buf = try alloc.alloc(u32, m_rows * topk);
        defer alloc.free(inds_buf);
        const scores_buf = try alloc.alloc(f32, m_rows * topk);
        defer alloc.free(scores_buf);
        for (0..m_rows) |tok| {
            var sum_w: f32 = 0.0;
            for (0..topk) |ti| {
                inds_buf[tok * topk + ti] = @intCast((tok * 19 + ti * 31) % e);
                scores_buf[tok * topk + ti] = 0.25 + @as(f32, @floatFromInt(ti)) * 0.1;
                sum_w += scores_buf[tok * topk + ti];
            }
            for (0..topk) |ti| scores_buf[tok * topk + ti] /= sum_w;
        }
        var inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{ m_c, topk }, 2, .uint32);
        defer own.drop(&inds_arr);
        var inds_flat = mlx.mlx_array_new();
        defer own.drop(&inds_flat);
        try mlx.check(mlx.mlx_reshape(&inds_flat, inds_arr, &[_]c_int{total_pairs}, 1, s));
        var sc_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{ m_c, topk }, 2, .float32);
        defer own.drop(&sc_f32);
        var sc_bf = mlx.mlx_array_new();
        defer own.drop(&sc_bf);
        try mlx.check(mlx.mlx_astype(&sc_bf, sc_f32, .bfloat16, s));
        try evalAll(&[_]mlx.mlx_array{ inds_arr, inds_flat, sc_bf });

        // Warmup + parity check
        var ac4: h8l.ActCache = .{};
        defer ac4.deinit();
        var ac8: h8l.ActCache = .{};
        defer ac8.deinit();
        var out4 = try h8m.forwardRoutedHint4l(x, inds_arr, sc_bf, &h4_w, &ac4, e, topk, k_dim, inter, .bfloat16, s);
        defer own.drop(&out4);
        var out8 = try h8m.forwardRoutedHint8(x, inds_arr, sc_bf, &h8_w, &ac8, e, topk, k_dim, inter, .bfloat16, s);
        defer own.drop(&out8);
        const got = try readF32(out4, s);
        defer alloc.free(got);
        const ref = try readF32(out8, s);
        defer alloc.free(ref);
        try testing.expect(cosine(got, ref) > 0.9999);

        const iters: usize = if (m_rows == 256) 10 else 40;

        // Total forwardRoutedHint8 pipelined
        var outs8: [40]mlx.mlx_array = @splat(.{});
        defer freeSlice(&outs8);
        const t8_0 = nowNs();
        for (0..iters) |i| {
            var ac_t: h8l.ActCache = .{};
            defer ac_t.deinit();
            outs8[i] = try h8m.forwardRoutedHint8(x, inds_arr, sc_bf, &h8_w, &ac_t, e, topk, k_dim, inter, .bfloat16, s);
        }
        try evalAll(outs8[0..iters]);
        const ms_h8 = @as(f64, @floatFromInt(nowNs() - t8_0)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

        // Total forwardRoutedHint4l pipelined
        var outs4: [40]mlx.mlx_array = @splat(.{});
        defer freeSlice(&outs4);
        const t4_0 = nowNs();
        for (0..iters) |i| {
            var ac_t: h8l.ActCache = .{};
            defer ac_t.deinit();
            outs4[i] = try h8m.forwardRoutedHint4l(x, inds_arr, sc_bf, &h4_w, &ac_t, e, topk, k_dim, inter, .bfloat16, s);
        }
        try evalAll(outs4[0..iters]);
        const ms_h4 = @as(f64, @floatFromInt(nowNs() - t4_0)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

        // Sub-kernel breakdown
        if (m_rows <= 16) {
            var x_rot = try tnx.rotateHint8XWithDtype(x, .float32, s);
            defer own.drop(&x_rot);
            var y1_8 = try tnx.hint8_moe.moeGemvB256(x_rot, gu_i8, gu_s, inds_flat, total_pairs, inter * 2, k_dim, topk, true, .bfloat16, s);
            defer own.drop(&y1_8);
            var act_rot = try tnx.hint8_moe_fused.swigluRotHint8(y1_8, .float32, s);
            defer own.drop(&act_rot);
            try evalAll(&[_]mlx.mlx_array{ x_rot, y1_8, act_rot });

            var tmp_o: [40]mlx.mlx_array = @splat(.{});
            defer freeSlice(&tmp_o);
            const tr0 = nowNs();
            for (0..iters) |i| tmp_o[i] = try tnx.rotateHint8XWithDtype(x, .float32, s);
            try evalAll(tmp_o[0..iters]);
            const ms_rot = @as(f64, @floatFromInt(nowNs() - tr0)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
            freeSlice(&tmp_o);

            const ts1_8 = nowNs();
            for (0..iters) |i| tmp_o[i] = try tnx.hint8_moe.moeGemvB256(x_rot, gu_i8, gu_s, inds_flat, total_pairs, inter * 2, k_dim, topk, true, .bfloat16, s);
            try evalAll(tmp_o[0..iters]);
            const ms_s1_8 = @as(f64, @floatFromInt(nowNs() - ts1_8)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
            freeSlice(&tmp_o);

            const tsw = nowNs();
            for (0..iters) |i| tmp_o[i] = try tnx.hint8_moe_fused.swigluRotHint8(y1_8, .float32, s);
            try evalAll(tmp_o[0..iters]);
            const ms_sw = @as(f64, @floatFromInt(nowNs() - tsw)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
            freeSlice(&tmp_o);

            const ts2_8 = nowNs();
            for (0..iters) |i| tmp_o[i] = try tnx.hint8_moe_fused.moeGemvStage2WeightedSum(act_rot, dn_i8, dn_s, inds_flat, sc_bf, m_c, k_dim, inter, topk, .bfloat16, s);
            try evalAll(tmp_o[0..iters]);
            const ms_s2_8 = @as(f64, @floatFromInt(nowNs() - ts2_8)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
            freeSlice(&tmp_o);

            const ts1_4 = nowNs();
            for (0..iters) |i| tmp_o[i] = try tnx.hint4l.moe.moeGemvHint4lB256(x_rot, gu_q, gu_m, gu_s, inds_flat, total_pairs, inter * 2, k_dim, topk, true, g_size, .bfloat16, s);
            try evalAll(tmp_o[0..iters]);
            const ms_s1_4 = @as(f64, @floatFromInt(nowNs() - ts1_4)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
            freeSlice(&tmp_o);

            const ts2_4 = nowNs();
            for (0..iters) |i| tmp_o[i] = try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSum(act_rot, dn_q, dn_m, dn_s, inds_flat, sc_bf, m_c, k_dim, inter, topk, g_size, .bfloat16, s);
            try evalAll(tmp_o[0..iters]);
            const ms_s2_4 = @as(f64, @floatFromInt(nowNs() - ts2_4)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
            freeSlice(&tmp_o);

            var ms_coop8: f64 = 0.0;
            if (m_rows >= 8) {
                var qx_c = try tnx.quantizeI8(x, fmt_k, .x, s);
                defer qx_c.deinit();
                var rt0 = try tnx.hint8_moe_fused.moeRouteTilesB256(inds_flat, total_pairs, e, topk, s);
                defer rt0.deinit();
                var qa0 = try tnx.hint8_moe_fused.coopGemmStage1SwigluQuantB256(qx_c.q, gu_i8, qx_c.s, gu_s, rt0.tiles, rt0.count, rt0.rmap, total_pairs, rt0.max_tiles, inter, k_dim, true, s);
                defer qa0.deinit();
                var y_c0 = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256(qa0.q, dn_i8, qa0.s, dn_s, rt0.tiles, rt0.count, rt0.order, sc_bf, total_pairs, rt0.max_tiles, k_dim, inter, m_c, topk, .bfloat16, s);
                defer own.drop(&y_c0);
                try evalSync(y_c0);
                const tc0 = nowNs();
                for (0..16) |i| {
                    var qx_i = try tnx.quantizeI8(x, fmt_k, .x, s);
                    defer qx_i.deinit();
                    var rti = try tnx.hint8_moe_fused.moeRouteTilesB256(inds_flat, total_pairs, e, topk, s);
                    defer rti.deinit();
                    var qai = try tnx.hint8_moe_fused.coopGemmStage1SwigluQuantB256(qx_i.q, gu_i8, qx_i.s, gu_s, rti.tiles, rti.count, rti.rmap, total_pairs, rti.max_tiles, inter, k_dim, true, s);
                    defer qai.deinit();
                    tmp_o[i] = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256(qai.q, dn_i8, qai.s, dn_s, rti.tiles, rti.count, rti.order, sc_bf, total_pairs, rti.max_tiles, k_dim, inter, m_c, topk, .bfloat16, s);
                }
                try evalAll(tmp_o[0..16]);
                freeSlice(&tmp_o);
                ms_coop8 = @as(f64, @floatFromInt(nowNs() - tc0)) / (16.0 * 1_000_000.0);
            }

            var ms_h8_w8: f64 = 0.0;
            var ms_h4_w8: f64 = 0.0;
            if (m_rows <= 4) {
                var qx_w0 = try tnx.quantizeActSmallM(x, true, s);
                defer qx_w0.deinit();
                var y1_w0 = try tnx.hint4l.moe.moeGemvHint4lB256I8(qx_w0.q, qx_w0.s, gu_q, gu_m, gu_s, inds_flat, total_pairs, inter * 2, k_dim, topk, true, g_size, .bfloat16, s);
                defer own.drop(&y1_w0);
                var qa_w0 = try tnx.hint8_moe_fused.swigluQuantHint8(y1_w0, fmt_i, s);
                defer qa_w0.deinit();
                var y2_w0 = try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSumI8(qa_w0.q, qa_w0.s, dn_q, dn_m, dn_s, inds_flat, sc_bf, m_c, k_dim, inter, topk, g_size, .bfloat16, s);
                defer own.drop(&y2_w0);
                try evalSync(y2_w0);

                const tw8 = nowNs();
                for (0..iters) |i| {
                    var qx_i = try tnx.quantizeActSmallM(x, true, s);
                    defer qx_i.deinit();
                    var y1_i = try tnx.hint8_moe_fused.moeGemvB256I8(qx_i.q, qx_i.s, gu_i8, gu_s, inds_flat, total_pairs, inter * 2, k_dim, topk, true, .bfloat16, s);
                    defer own.drop(&y1_i);
                    var qa_i = try tnx.hint8_moe_fused.swigluQuantHint8(y1_i, fmt_i, s);
                    defer qa_i.deinit();
                    tmp_o[i] = try tnx.hint8_moe_fused.moeGemvStage2WeightedSumI8(qa_i.q, qa_i.s, dn_i8, dn_s, inds_flat, sc_bf, m_c, k_dim, inter, topk, .bfloat16, s);
                }
                try evalAll(tmp_o[0..iters]);
                freeSlice(&tmp_o);
                ms_h8_w8 = @as(f64, @floatFromInt(nowNs() - tw8)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

                const tw4 = nowNs();
                for (0..iters) |i| {
                    var qx_i = try tnx.quantizeActSmallM(x, true, s);
                    defer qx_i.deinit();
                    var y1_i = try tnx.hint4l.moe.moeGemvHint4lB256I8(qx_i.q, qx_i.s, gu_q, gu_m, gu_s, inds_flat, total_pairs, inter * 2, k_dim, topk, true, g_size, .bfloat16, s);
                    defer own.drop(&y1_i);
                    var qa_i = try tnx.hint8_moe_fused.swigluQuantHint8(y1_i, fmt_i, s);
                    defer qa_i.deinit();
                    tmp_o[i] = try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSumI8(qa_i.q, qa_i.s, dn_q, dn_m, dn_s, inds_flat, sc_bf, m_c, k_dim, inter, topk, g_size, .bfloat16, s);
                }
                try evalAll(tmp_o[0..iters]);
                freeSlice(&tmp_o);
                ms_h4_w8 = @as(f64, @floatFromInt(nowNs() - tw4)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
            }

            std.debug.print(
                \\  M={d:3} PIPELINED:
                \\    HINT8  total={d:.3}ms (40L={d:.2}ms) | rot={d:.3} S1={d:.3} swigluRot={d:.3} S2={d:.3} (coop8={d:.3}ms, w8a8={d:.3}ms 40L={d:.2}ms)
                \\    HINT4L total={d:.3}ms (40L={d:.2}ms) | rot={d:.3} S1={d:.3} swigluRot={d:.3} S2={d:.3} (w8a8={d:.3}ms 40L={d:.2}ms)
                \\
            , .{
                m_rows,
                ms_h8,
                ms_h8 * 40.0,
                ms_rot,
                ms_s1_8,
                ms_sw,
                ms_s2_8,
                ms_coop8,
                ms_h8_w8,
                ms_h8_w8 * 40.0,
                ms_h4,
                ms_h4 * 40.0,
                ms_rot,
                ms_s1_4,
                ms_sw,
                ms_s2_4,
                ms_h4_w8,
                ms_h4_w8 * 40.0,
            });

            if (m_rows == 3 or m_rows == 8 or m_rows == 12 or m_rows == 16) {
                const uniq_pool: usize = if (m_rows == 3) 15 else 24;
                const ov_inds_buf = try alloc.alloc(u32, @intCast(total_pairs));
                defer alloc.free(ov_inds_buf);
                for (0..m_rows) |tok| {
                    for (0..topk) |ti| {
                        // Tree-like overlap onto ~uniq_pool unique experts across decode/tree tokens
                        ov_inds_buf[tok * topk + ti] = @intCast((ti * 3 + (tok % 3)) % uniq_pool);
                    }
                }
                var ov_inds = mlx.mlx_array_new_data(ov_inds_buf.ptr, &[_]c_int{ m_c, topk }, 2, .uint32);
                defer own.drop(&ov_inds);
                var ov_flat = mlx.mlx_array_new_data(ov_inds_buf.ptr, &[_]c_int{total_pairs}, 1, .uint32);
                defer own.drop(&ov_flat);

                // Warmup grouped vs ungrouped on overlapping routing
                {
                    var grp0 = try tnx.hint8_moe_fused.moeGroupSmallM(ov_flat, total_pairs, e, s);
                    defer grp0.deinit();
                    var g8_1 = try tnx.hint8_moe_fused.moeGroupedGemvB256(x_rot, gu_i8, gu_s, &grp0, null, total_pairs, inter * 2, k_dim, topk, true, .bfloat16, s);
                    defer own.drop(&g8_1);
                    var g8_a = try tnx.hint8_moe_fused.swigluRotHint8(g8_1, .float32, s);
                    defer own.drop(&g8_a);
                    var g8_2 = try tnx.hint8_moe_fused.moeGroupedGemvB256(g8_a, dn_i8, dn_s, &grp0, sc_bf, total_pairs, k_dim, inter, topk, false, .bfloat16, s);
                    defer own.drop(&g8_2);
                    var g8_o = try tnx.hint8_moe_fused.moeSumTopK(g8_2, m_c, k_dim, topk, .bfloat16, s);
                    defer own.drop(&g8_o);
                    var g4_1 = try tnx.hint4l.moe.moeGroupedGemvHint4lB256(x_rot, gu_q, gu_m, gu_s, &grp0, null, total_pairs, inter * 2, k_dim, topk, true, g_size, .bfloat16, s);
                    defer own.drop(&g4_1);
                    var g4_a = try tnx.hint8_moe_fused.swigluRotHint8(g4_1, .float32, s);
                    defer own.drop(&g4_a);
                    var g4_2 = try tnx.hint4l.moe.moeGroupedGemvHint4lB256(g4_a, dn_q, dn_m, dn_s, &grp0, sc_bf, total_pairs, k_dim, inter, topk, false, g_size, .bfloat16, s);
                    defer own.drop(&g4_2);
                    var g4_o = try tnx.hint8_moe_fused.moeSumTopK(g4_2, m_c, k_dim, topk, .bfloat16, s);
                    defer own.drop(&g4_o);
                    try evalAll(&[_]mlx.mlx_array{ g8_o, g4_o });
                }
                const ov_it: usize = 24;
                var ov_out: [24]mlx.mlx_array = @splat(.{});
                const tu8 = nowNs();
                for (0..ov_it) |i| {
                    var y1 = try tnx.hint8_moe.moeGemvB256(x_rot, gu_i8, gu_s, ov_flat, total_pairs, inter * 2, k_dim, topk, true, .bfloat16, s);
                    defer own.drop(&y1);
                    var ar = try tnx.hint8_moe_fused.swigluRotHint8(y1, .float32, s);
                    defer own.drop(&ar);
                    ov_out[i] = try tnx.hint8_moe_fused.moeGemvStage2WeightedSum(ar, dn_i8, dn_s, ov_flat, sc_bf, m_c, k_dim, inter, topk, .bfloat16, s);
                }
                try evalAll(ov_out[0..ov_it]);
                freeSlice(&ov_out);
                const ms_ov_u8 = @as(f64, @floatFromInt(nowNs() - tu8)) / (@as(f64, @floatFromInt(ov_it)) * 1_000_000.0);

                const tg8 = nowNs();
                for (0..ov_it) |i| {
                    var grp = try tnx.hint8_moe_fused.moeGroupSmallM(ov_flat, total_pairs, e, s);
                    defer grp.deinit();
                    var y1 = try tnx.hint8_moe_fused.moeGroupedGemvB256(x_rot, gu_i8, gu_s, &grp, null, total_pairs, inter * 2, k_dim, topk, true, .bfloat16, s);
                    defer own.drop(&y1);
                    var ar = try tnx.hint8_moe_fused.swigluRotHint8(y1, .float32, s);
                    defer own.drop(&ar);
                    var y2p = try tnx.hint8_moe_fused.moeGroupedGemvB256(ar, dn_i8, dn_s, &grp, sc_bf, total_pairs, k_dim, inter, topk, false, .bfloat16, s);
                    defer own.drop(&y2p);
                    ov_out[i] = try tnx.hint8_moe_fused.moeSumTopK(y2p, m_c, k_dim, topk, .bfloat16, s);
                }
                try evalAll(ov_out[0..ov_it]);
                freeSlice(&ov_out);
                const ms_ov_g8 = @as(f64, @floatFromInt(nowNs() - tg8)) / (@as(f64, @floatFromInt(ov_it)) * 1_000_000.0);

                const tu4 = nowNs();
                for (0..ov_it) |i| {
                    var y1 = try tnx.hint4l.moe.moeGemvHint4lB256(x_rot, gu_q, gu_m, gu_s, ov_flat, total_pairs, inter * 2, k_dim, topk, true, g_size, .bfloat16, s);
                    defer own.drop(&y1);
                    var ar = try tnx.hint8_moe_fused.swigluRotHint8(y1, .float32, s);
                    defer own.drop(&ar);
                    ov_out[i] = try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSum(ar, dn_q, dn_m, dn_s, ov_flat, sc_bf, m_c, k_dim, inter, topk, g_size, .bfloat16, s);
                }
                try evalAll(ov_out[0..ov_it]);
                freeSlice(&ov_out);
                const ms_ov_u4 = @as(f64, @floatFromInt(nowNs() - tu4)) / (@as(f64, @floatFromInt(ov_it)) * 1_000_000.0);

                const tg4 = nowNs();
                for (0..ov_it) |i| {
                    var grp = try tnx.hint8_moe_fused.moeGroupSmallM(ov_flat, total_pairs, e, s);
                    defer grp.deinit();
                    var y1 = try tnx.hint4l.moe.moeGroupedGemvHint4lB256(x_rot, gu_q, gu_m, gu_s, &grp, null, total_pairs, inter * 2, k_dim, topk, true, g_size, .bfloat16, s);
                    defer own.drop(&y1);
                    var ar = try tnx.hint8_moe_fused.swigluRotHint8(y1, .float32, s);
                    defer own.drop(&ar);
                    var y2p = try tnx.hint4l.moe.moeGroupedGemvHint4lB256(ar, dn_q, dn_m, dn_s, &grp, sc_bf, total_pairs, k_dim, inter, topk, false, g_size, .bfloat16, s);
                    defer own.drop(&y2p);
                    ov_out[i] = try tnx.hint8_moe_fused.moeSumTopK(y2p, m_c, k_dim, topk, .bfloat16, s);
                }
                try evalAll(ov_out[0..ov_it]);
                freeSlice(&ov_out);
                const ms_ov_g4 = @as(f64, @floatFromInt(nowNs() - tg4)) / (@as(f64, @floatFromInt(ov_it)) * 1_000_000.0);

                std.debug.print(
                    "    TREE-OVERLAP (~{d} uniq exp): H8 ungrp={d:.3}ms vs grp={d:.3}ms | H4L ungrp={d:.3}ms vs grp={d:.3}ms\n",
                    .{ uniq_pool, ms_ov_u8, ms_ov_g8, ms_ov_u4, ms_ov_g4 },
                );
            }
        } else {
            var qx = try tnx.quantizeI8(x, fmt_k, .x, s);
            defer qx.deinit();
            try evalAll(&[_]mlx.mlx_array{ qx.q, qx.s });

            var order = mlx.mlx_array_new();
            defer own.drop(&order);
            try mlx.check(mlx.mlx_argsort_axis(&order, inds_flat, 0, s));
            var sorted_inds = mlx.mlx_array_new();
            defer own.drop(&sorted_inds);
            try mlx.check(mlx.mlx_take_axis(&sorted_inds, inds_flat, order, 0, s));
            var rmap = mlx.mlx_array_new();
            defer own.drop(&rmap);
            {
                var ktop_s = mlx.mlx_array_new_int(topk);
                defer own.drop(&ktop_s);
                var quo = mlx.mlx_array_new();
                defer own.drop(&quo);
                try mlx.check(mlx.mlx_floor_divide(&quo, order, ktop_s, s));
                try mlx.check(mlx.mlx_astype(&rmap, quo, .uint32, s));
            }
            var tiles = try kit.blocks.moe.gather_qmm_nax.scanTiles(sorted_inds, total_pairs, e, 64, s);
            defer tiles.deinit();
            try evalAll(&[_]mlx.mlx_array{ order, sorted_inds, rmap, tiles.tiles, tiles.count });

            var qa_ref = try tnx.hint8_moe_fused.coopGemmStage1SwigluQuantB256(qx.q, gu_i8, qx.s, gu_s, tiles.tiles, tiles.count, rmap, total_pairs, tiles.max_tiles, inter, k_dim, true, s);
            defer qa_ref.deinit();
            var y1_ref = try tnx.hint4l.moe.coopGemmHint4lB256(qx.q, gu_q, gu_m, qx.s, gu_s, tiles.tiles, tiles.count, rmap, total_pairs, tiles.max_tiles, inter * 2, k_dim, true, g_size, .float32, s);
            defer own.drop(&y1_ref);
            try evalAll(&[_]mlx.mlx_array{ qa_ref.q, qa_ref.s, y1_ref });

            var tmp_q: [10]tnx.hint8_moe_fused.QuantI8 = undefined;
            var tmp_qq: [10]mlx.mlx_array = @splat(.{});
            var tmp_o: [10]mlx.mlx_array = @splat(.{});

            const ts1_8 = nowNs();
            for (0..iters) |i| {
                tmp_q[i] = try tnx.hint8_moe_fused.coopGemmStage1SwigluQuantB256(qx.q, gu_i8, qx.s, gu_s, tiles.tiles, tiles.count, rmap, total_pairs, tiles.max_tiles, inter, k_dim, true, s);
                tmp_qq[i] = tmp_q[i].q;
            }
            try evalAll(tmp_qq[0..iters]);
            const ms_s1_8 = @as(f64, @floatFromInt(nowNs() - ts1_8)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
            for (0..iters) |i| tmp_q[i].deinit();

            const ts2_8 = nowNs();
            for (0..iters) |i| tmp_o[i] = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256(qa_ref.q, dn_i8, qa_ref.s, dn_s, tiles.tiles, tiles.count, order, sc_bf, total_pairs, tiles.max_tiles, k_dim, inter, m_c, topk, .bfloat16, s);
            try evalAll(tmp_o[0..iters]);
            const ms_s2_8 = @as(f64, @floatFromInt(nowNs() - ts2_8)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
            freeSlice(&tmp_o);

            const ts1_4 = nowNs();
            for (0..iters) |i| tmp_o[i] = try tnx.hint4l.moe.coopGemmHint4lB256(qx.q, gu_q, gu_m, qx.s, gu_s, tiles.tiles, tiles.count, rmap, total_pairs, tiles.max_tiles, inter * 2, k_dim, true, g_size, .float32, s);
            try evalAll(tmp_o[0..iters]);
            const ms_s1_4 = @as(f64, @floatFromInt(nowNs() - ts1_4)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
            freeSlice(&tmp_o);

            const tsq = nowNs();
            for (0..iters) |i| {
                tmp_q[i] = try tnx.hint8_moe_fused.swigluQuantHint8(y1_ref, fmt_i, s);
                tmp_qq[i] = tmp_q[i].q;
            }
            try evalAll(tmp_qq[0..iters]);
            const ms_sq = @as(f64, @floatFromInt(nowNs() - tsq)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
            for (0..iters) |i| tmp_q[i].deinit();

            const ts2_4 = nowNs();
            for (0..iters) |i| tmp_o[i] = try tnx.hint4l.moe.coopGemmHint4lStage2ScatterB256(qa_ref.q, dn_q, dn_m, qa_ref.s, dn_s, tiles.tiles, tiles.count, order, sc_bf, total_pairs, tiles.max_tiles, k_dim, inter, m_c, topk, g_size, .bfloat16, s);
            try evalAll(tmp_o[0..iters]);
            const ms_s2_4 = @as(f64, @floatFromInt(nowNs() - ts2_4)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
            freeSlice(&tmp_o);

            std.debug.print(
                \\  M={d:3} PIPELINED:
                \\    HINT8  total={d:.3}ms (40L={d:.2}ms) | S1+swq={d:.3} S2scatter={d:.3} (route+quant overhead={d:.3})
                \\    HINT4L total={d:.3}ms (40L={d:.2}ms) | S1={d:.3} swq={d:.3} S2scatter={d:.3} (route+quant overhead={d:.3})
                \\
            , .{
                m_rows,
                ms_h8,
                ms_h8 * 40.0,
                ms_s1_8,
                ms_s2_8,
                @max(0.0, ms_h8 - ms_s1_8 - ms_s2_8),
                ms_h4,
                ms_h4 * 40.0,
                ms_s1_4,
                ms_sq,
                ms_s2_4,
                @max(0.0, ms_h4 - ms_s1_4 - ms_sq - ms_s2_4),
            });
        }
    }

    // Real-shape HINT4L-G16-M8 (n_lut=256, uint8 mscales) parity + timing across M=1,3,256
    {
        const gm8_buf = try alloc.alloc(u8, e * 2 * inter * (k_dim / 16));
        defer alloc.free(gm8_buf);
        const dm8_buf = try alloc.alloc(u8, e * k_dim * (inter / 16));
        defer alloc.free(dm8_buf);
        for (gm8_buf) |*v| v.* = rnd.int(u8);
        for (dm8_buf) |*v| v.* = rnd.int(u8);
        var gu_m8 = mlx.mlx_array_new_data(gm8_buf.ptr, &[_]c_int{ e, 2 * inter, k_dim / 16 }, 3, .uint8);
        defer own.drop(&gu_m8);
        var dn_m8 = mlx.mlx_array_new_data(dm8_buf.ptr, &[_]c_int{ e, k_dim, inter / 16 }, 3, .uint8);
        defer own.drop(&dn_m8);
        var gu_i8_m8 = try tnx.hint4l.moe.unpackHint4lMoeToI8(gu_q, gu_m8, e, 2 * inter, k_dim, 16, s);
        defer own.drop(&gu_i8_m8);
        var dn_i8_m8 = try tnx.hint4l.moe.unpackHint4lMoeToI8(dn_q, dn_m8, e, k_dim, inter, 16, s);
        defer own.drop(&dn_i8_m8);
        try evalAll(&[_]mlx.mlx_array{ gu_m8, dn_m8, gu_i8_m8, dn_i8_m8 });

        const h4_m8: @FieldType(h8m.RoutedExperts, "hint4l") = .{
            .gate_up_q = gu_q,
            .gate_up_m = gu_m8,
            .gate_up_s = gu_s,
            .down_q = dn_q,
            .down_m = dn_m8,
            .down_s = dn_s,
            .group_size = 16,
        };
        const h8_m8_ref: @FieldType(h8m.RoutedExperts, "hint8") = .{
            .gate_up_q = gu_i8_m8,
            .gate_up_s = gu_s,
            .down_q = dn_i8_m8,
            .down_s = dn_s,
        };
        for ([_]usize{ 1, 3, 256 }) |m_rows| {
            const m_c: c_int = @intCast(m_rows);
            const tp: c_int = m_c * @as(c_int, topk);
            var x = try makeRandBf16(2600 + m_rows, &[_]c_int{ m_c, k_dim }, 0.5, s);
            defer own.drop(&x);
            const ib = try alloc.alloc(u32, m_rows * topk);
            defer alloc.free(ib);
            const sb = try alloc.alloc(f32, m_rows * topk);
            defer alloc.free(sb);
            for (0..m_rows) |tok| {
                for (0..topk) |ti| {
                    ib[tok * topk + ti] = @intCast((tok * 19 + ti * 31) % e);
                    sb[tok * topk + ti] = 0.125;
                }
            }
            var ia = mlx.mlx_array_new_data(ib.ptr, &[_]c_int{ m_c, topk }, 2, .uint32);
            defer own.drop(&ia);
            var sf32 = mlx.mlx_array_new_data(sb.ptr, &[_]c_int{ m_c, topk }, 2, .float32);
            defer own.drop(&sf32);
            var sbf = mlx.mlx_array_new();
            defer own.drop(&sbf);
            try mlx.check(mlx.mlx_astype(&sbf, sf32, .bfloat16, s));

            var ac4: h8l.ActCache = .{};
            defer ac4.deinit();
            var ac8: h8l.ActCache = .{};
            defer ac8.deinit();
            var o4 = try h8m.forwardRoutedHint4l(x, ia, sbf, &h4_m8, &ac4, e, topk, k_dim, inter, .bfloat16, s);
            defer own.drop(&o4);
            var orf = try h8m.forwardRoutedHint8(x, ia, sbf, &h8_m8_ref, &ac8, e, topk, k_dim, inter, .bfloat16, s);
            defer own.drop(&orf);
            const g4 = try readF32(o4, s);
            defer alloc.free(g4);
            const r8 = try readF32(orf, s);
            defer alloc.free(r8);
            try testing.expect(cosine(g4, r8) > 0.9999);

            const iters: usize = if (m_rows == 256) 10 else 40;
            var outs4: [40]mlx.mlx_array = @splat(.{});
            defer freeSlice(&outs4);
            const t0 = nowNs();
            for (0..iters) |i| {
                var act: h8l.ActCache = .{};
                defer act.deinit();
                outs4[i] = try h8m.forwardRoutedHint4l(x, ia, sbf, &h4_m8, &act, e, topk, k_dim, inter, .bfloat16, s);
            }
            try evalAll(outs4[0..iters]);
            freeSlice(&outs4);
            const ms_m8 = @as(f64, @floatFromInt(nowNs() - t0)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

            if (m_rows != 256) {
                var ia_flat = mlx.mlx_array_new();
                defer own.drop(&ia_flat);
                try mlx.check(mlx.mlx_reshape(&ia_flat, ia, &[_]c_int{tp}, 1, s));

                var qx_p = try tnx.quantizeActSmallM(x, true, s);
                defer qx_p.deinit();
                var y1_i8 = try tnx.hint4l.moe.moeGemvHint4lB256I8(qx_p.q, qx_p.s, gu_q, gu_m8, gu_s, ia_flat, tp, inter * 2, k_dim, topk, true, 16, .bfloat16, s);
                defer own.drop(&y1_i8);
                var qa_i8 = try tnx.hint8_moe_fused.swigluQuantHint8(y1_i8, fmt_i, s);
                defer qa_i8.deinit();
                var o_i8 = try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSumI8(qa_i8.q, qa_i8.s, dn_q, dn_m8, dn_s, ia_flat, sbf, m_c, k_dim, inter, topk, 16, .bfloat16, s);
                defer own.drop(&o_i8);
                const g_i8 = try readF32(o_i8, s);
                defer alloc.free(g_i8);
                try testing.expect(cosine(g_i8, r8) > 0.999);

                var x_rot_m = try tnx.rotateHint8(x, 256, .float32, s);
                defer own.drop(&x_rot_m);
                try evalAll(&[_]mlx.mlx_array{ ia_flat, x_rot_m });

                const ti8 = nowNs();
                for (0..iters) |i| {
                    var qx = try tnx.quantizeActSmallM(x, true, s);
                    defer qx.deinit();
                    var y1 = try tnx.hint4l.moe.moeGemvHint4lB256I8(qx.q, qx.s, gu_q, gu_m8, gu_s, ia_flat, tp, inter * 2, k_dim, topk, true, 16, .bfloat16, s);
                    defer own.drop(&y1);
                    var q_act = try tnx.hint8_moe_fused.swigluQuantHint8(y1, fmt_i, s);
                    defer q_act.deinit();
                    outs4[i] = try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSumI8(q_act.q, q_act.s, dn_q, dn_m8, dn_s, ia_flat, sbf, m_c, k_dim, inter, topk, 16, .bfloat16, s);
                }
                try evalAll(outs4[0..iters]);
                freeSlice(&outs4);
                const ms_m8_w8a8 = @as(f64, @floatFromInt(nowNs() - ti8)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

                // Legacy 3-launch HINT4L-M8 baseline timing for A/B comparison against fus2L (ms_m8)
                {
                    var y1_w = try tnx.hint4l.moe.moeGemvHint4lB256(x_rot_m, gu_q, gu_m8, gu_s, ia_flat, tp, inter * 2, k_dim, topk, true, 16, .bfloat16, s);
                    defer own.drop(&y1_w);
                    var ar_w = try tnx.hint8_moe_fused.swigluRotHint8(y1_w, .bfloat16, s);
                    defer own.drop(&ar_w);
                    var y2_w = try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSum(ar_w, dn_q, dn_m8, dn_s, ia_flat, sbf, m_c, k_dim, inter, topk, 16, .bfloat16, s);
                    defer own.drop(&y2_w);
                    try evalSync(y2_w);
                }
                const told3 = nowNs();
                for (0..iters) |i| {
                    var xr = try tnx.rotateHint8XWithDtype(x, .bfloat16, s);
                    defer own.drop(&xr);
                    var y1 = try tnx.hint4l.moe.moeGemvHint4lB256(xr, gu_q, gu_m8, gu_s, ia_flat, tp, inter * 2, k_dim, topk, true, 16, .bfloat16, s);
                    defer own.drop(&y1);
                    var ar = try tnx.hint8_moe_fused.swigluRotHint8(y1, .bfloat16, s);
                    defer own.drop(&ar);
                    outs4[i] = try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSum(ar, dn_q, dn_m8, dn_s, ia_flat, sbf, m_c, k_dim, inter, topk, 16, .bfloat16, s);
                }
                try evalAll(outs4[0..iters]);
                freeSlice(&outs4);
                const ms_m8_old3 = @as(f64, @floatFromInt(nowNs() - told3)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

                // 2-launch MODE 2 + MODE 3 INLINE_ACT_ROT=2 baseline for A/B comparison
                {
                    var y1_w = try tnx.hint4l.moe.moeGemvHint4lB256(x_rot_m, gu_q, gu_m8, gu_s, ia_flat, tp, inter * 2, k_dim, topk, true, 16, .bfloat16, s);
                    defer own.drop(&y1_w);
                    var y2_w = try tnx.hint4l.moe.moeGemvHint4lStage2SwigluRotWsum(y1_w, dn_q, dn_m8, dn_s, ia_flat, sbf, m_c, k_dim, inter, topk, 16, .bfloat16, s);
                    defer own.drop(&y2_w);
                    try evalSync(y2_w);
                }
                const tm2 = nowNs();
                for (0..iters) |i| {
                    var xr = try tnx.rotateHint8XWithDtype(x, .bfloat16, s);
                    defer own.drop(&xr);
                    var y1 = try tnx.hint4l.moe.moeGemvHint4lB256(xr, gu_q, gu_m8, gu_s, ia_flat, tp, inter * 2, k_dim, topk, true, 16, .bfloat16, s);
                    defer own.drop(&y1);
                    outs4[i] = try tnx.hint4l.moe.moeGemvHint4lStage2SwigluRotWsum(y1, dn_q, dn_m8, dn_s, ia_flat, sbf, m_c, k_dim, inter, topk, 16, .bfloat16, s);
                }
                try evalAll(outs4[0..iters]);
                freeSlice(&outs4);
                const ms_m8_m2 = @as(f64, @floatFromInt(nowNs() - tm2)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

                if (m_rows == 3) {
                    {
                        var grp_w = try tnx.hint8_moe_fused.moeGroupSmallM(ia_flat, tp, e, s);
                        defer grp_w.deinit();
                        var y1_w = try tnx.hint4l.moe.moeGroupedGemvHint4lB256(x_rot_m, gu_q, gu_m8, gu_s, &grp_w, null, tp, inter * 2, k_dim, topk, true, 16, .bfloat16, s);
                        defer own.drop(&y1_w);
                        var ar_w = try tnx.hint8_moe_fused.swigluRotHint8(y1_w, .float32, s);
                        defer own.drop(&ar_w);
                        var y2_w = try tnx.hint4l.moe.moeGroupedGemvHint4lB256(ar_w, dn_q, dn_m8, dn_s, &grp_w, sbf, tp, k_dim, inter, topk, false, 16, .bfloat16, s);
                        defer own.drop(&y2_w);
                        var sum_w = try tnx.hint8_moe_fused.moeSumTopK(y2_w, m_c, k_dim, topk, .bfloat16, s);
                        defer own.drop(&sum_w);
                        try evalSync(sum_w);
                    }
                    const tgm = nowNs();
                    for (0..iters) |i| {
                        var grp = try tnx.hint8_moe_fused.moeGroupSmallM(ia_flat, tp, e, s);
                        defer grp.deinit();
                        var y1 = try tnx.hint4l.moe.moeGroupedGemvHint4lB256(x_rot_m, gu_q, gu_m8, gu_s, &grp, null, tp, inter * 2, k_dim, topk, true, 16, .bfloat16, s);
                        defer own.drop(&y1);
                        var ar = try tnx.hint8_moe_fused.swigluRotHint8(y1, .float32, s);
                        defer own.drop(&ar);
                        var y2p = try tnx.hint4l.moe.moeGroupedGemvHint4lB256(ar, dn_q, dn_m8, dn_s, &grp, sbf, tp, k_dim, inter, topk, false, 16, .bfloat16, s);
                        defer own.drop(&y2p);
                        outs4[i] = try tnx.hint8_moe_fused.moeSumTopK(y2p, m_c, k_dim, topk, .bfloat16, s);
                    }
                    try evalAll(outs4[0..iters]);
                    freeSlice(&outs4);
                    const ms_m8_grp = @as(f64, @floatFromInt(nowNs() - tgm)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
                    std.debug.print("  HINT4L-M8 M={d:3}: m10fus={d:.3}ms (40L={d:.2}ms) | m2fus={d:.3}ms (40L={d:.2}ms) | old3L={d:.3}ms (40L={d:.2}ms) | w8a8={d:.3}ms (40L={d:.2}ms) | grp={d:.3}ms (40L={d:.2}ms)\n", .{ m_rows, ms_m8, ms_m8 * 40.0, ms_m8_m2, ms_m8_m2 * 40.0, ms_m8_old3, ms_m8_old3 * 40.0, ms_m8_w8a8, ms_m8_w8a8 * 40.0, ms_m8_grp, ms_m8_grp * 40.0 });
                } else {
                    std.debug.print("  HINT4L-M8 M={d:3}: m10fus={d:.3}ms (40L={d:.2}ms) | m2fus={d:.3}ms (40L={d:.2}ms) | old3L={d:.3}ms (40L={d:.2}ms) | w8a8={d:.3}ms (40L={d:.2}ms)\n", .{ m_rows, ms_m8, ms_m8 * 40.0, ms_m8_m2, ms_m8_m2 * 40.0, ms_m8_old3, ms_m8_old3 * 40.0, ms_m8_w8a8, ms_m8_w8a8 * 40.0 });
                }
            } else {
                std.debug.print("  HINT4L-M8 M={d:3}: total={d:.3}ms (40L={d:.2}ms)\n", .{ m_rows, ms_m8, ms_m8 * 40.0 });
            }
        }
    }
}

test "gpu-q4h8: real-shape component micro-profiler M=1,4,256 (QWEN4_BENCH_PROFILE)" {
    if (std.c.getenv("QWEN4_BENCH_PROFILE") == null) return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const c: cfg_mod.Config = .{};

    var w_qkvz = try makeHint8Linear(3001, 12288, 2048, s);
    defer w_qkvz.deinit();
    var w_out = try makeHint8Linear(3002, 2048, 4096, s);
    defer w_out.deinit();
    var w_qkvi = try makeHint8Linear(3003, 9856, 2048, s);
    defer w_qkvi.deinit();
    var w_sgu = try makeHint8Linear(3004, 1024, 2048, s);
    defer w_sgu.deinit();
    var w_sdn = try makeHint8Linear(3005, 2048, 512, s);
    defer w_sdn.deinit();
    var w_rtr = try makeHint8Linear(3006, 256, 2048, s);
    defer w_rtr.deinit();
    var w_lm = try makeHint8Linear(3007, 248320, 2048, s);
    defer w_lm.deinit();

    var norm_w = try makeRandBf16(3100, &[_]c_int{ 4, 2048 }, 0.5, s);
    defer own.drop(&norm_w);
    const dn_w = try makeHint8Linear(3101, 256, 8192, s);
    const up_w = try makeHint8Linear(3102, 8192, 256, s);
    var inj_raw = try makeRandBf16(3103, &[_]c_int{ 4, 8192 }, 0.05, s);
    defer own.drop(&inj_raw);
    var inj_t = mlx.mlx_array_new();
    defer own.drop(&inj_t);
    try mlx.check(mlx.mlx_transpose(&inj_t, inj_raw, s));
    var inj_c = mlx.mlx_array_new();
    defer own.drop(&inj_c);
    try mlx.check(mlx.mlx_contiguous(&inj_c, inj_t, true, s));
    own.drop(&inj_t);
    try evalSync(inj_c);
    var hcw = hc.HcWeights{ .norm_w = norm_w, .down = dn_w, .up = up_w, .inject = .{ .bf16 = own.take(&inj_c).unwrap() } };
    defer {
        hcw.down.deinit();
        hcw.up.deinit();
        if (hcw.inject) |*ij| ij.deinit();
    }
    var ones_h = try makeRandBf16(3104, &[_]c_int{2048}, 1.0, s);
    defer own.drop(&ones_h);

    const g: kit.blocks.gdn.decode.Geometry = .{ .hk = 16, .hv = 32, .dk = 128, .dv = 128 };
    const conv_dim = g.hk * g.dk * 2 + g.hv * g.dv;
    var conv_w = try makeRandBf16(3201, &[_]c_int{ conv_dim, 4, 1 }, 0.2, s);
    defer own.drop(&conv_w);
    var conv_st = try makeRandBf16(3202, &[_]c_int{ 1, 3, conv_dim }, 0.2, s);
    defer own.drop(&conv_st);
    var ssm_st = try makeRandBf16(3203, &[_]c_int{ 1, g.hv, g.dv, g.dk }, 0.1, s);
    defer own.drop(&ssm_st);
    var a_log = try makeRandBf16(3204, &[_]c_int{g.hv}, 0.2, s);
    defer own.drop(&a_log);
    var dt_bias = try makeRandBf16(3205, &[_]c_int{g.hv}, 0.2, s);
    defer own.drop(&dt_bias);
    var gdn_norm_w = try makeRandBf16(3206, &[_]c_int{g.dv}, 0.5, s);
    defer own.drop(&gdn_norm_w);
    var gsc: gdn.GdnScratch = .{};
    defer gsc.deinit();
    try gdn.ensureScratch(&c, &gsc, s);

    const kv_len: c_int = 17728;
    const ratio: c_int = 4;
    const nb: c_int = @divExact(kv_len, ratio);
    const b_topk: c_int = 512;
    var qsa_pooled = try makeRandBf16(3301, &[_]c_int{ 1, nb, 128 }, 0.2, s);
    defer own.drop(&qsa_pooled);
    var k_cache = try makeRandBf16(3302, &[_]c_int{ 1, 2, kv_len, 256 }, 0.2, s);
    defer own.drop(&k_cache);
    var v_cache = try makeRandBf16(3303, &[_]c_int{ 1, 2, kv_len, 256 }, 0.2, s);
    defer own.drop(&v_cache);

    std.debug.print("\n=== REAL-SHAPE PIPELINED NON-MoE PROFILE (80xHC, 30xGDN, 10xAttn, 40xShared/Rtr, 1xLM) ===\n", .{});
    for ([_]c_int{ 1, 3, 4, 256 }) |m| {
        var x_2k = try makeRandBf16(3400 + @as(u64, @intCast(m)), &[_]c_int{ 1, m, 2048 }, 0.3, s);
        defer own.drop(&x_2k);
        var x_4k = try makeRandBf16(3410 + @as(u64, @intCast(m)), &[_]c_int{ 1, m, 4096 }, 0.3, s);
        defer own.drop(&x_4k);
        var x_512 = try makeRandBf16(3420 + @as(u64, @intCast(m)), &[_]c_int{ 1, m, 512 }, 0.3, s);
        defer own.drop(&x_512);
        const iters: usize = if (m == 256) 10 else 40;
        const lm_iters: usize = if (m == 1) 20 else 10;

        const ms_qkvz = try benchLinear2d(x_2k, &w_qkvz, s, 3, iters);
        const ms_out = try benchLinear2d(x_4k, &w_out, s, 3, iters);
        const ms_qkvi = try benchLinear2d(x_2k, &w_qkvi, s, 3, iters);
        const ms_sgu = try benchLinear2d(x_2k, &w_sgu, s, 3, iters);
        const ms_sdn = try benchLinear2d(x_512, &w_sdn, s, 3, iters);
        const ms_rtr = try benchLinear2d(x_2k, &w_rtr, s, 3, iters);
        const ms_lm = if (m <= 4) try benchLinear2d(x_2k, &w_lm, s, 3, lm_iters) else 0.0;

        // HC pipelined
        var h_s = try makeRandBf16(3430 + @as(u64, @intCast(m)), &[_]c_int{ 1, m, 8192 }, 0.3, s);
        defer own.drop(&h_s);
        var blk_out = try makeRandBf16(3440 + @as(u64, @intCast(m)), &[_]c_int{ 1, m, 2048 }, 0.3, s);
        defer own.drop(&blk_out);
        const hc_iters: usize = @min(iters, 20);
        var hc_outs: [40]mlx.mlx_array = @splat(.{});
        defer freeSlice(&hc_outs);
        for (0..2) |_| {
            var h_c = try cmm.cloneArr(h_s);
            defer own.drop(&h_c);
            var pend: ?hc.HcPending = null;
            defer if (pend) |*p| p.deinit();
            var rd = try hc.hcReadPending(&c, &h_c, &hcw, ones_h, 1, m, &pend, s);
            defer rd.deinit();
            try hc.hcWriteOrDefer(&c, &h_c, blk_out, rd.inj, 1, m, &hcw, &pend, s);
            var rd2 = try hc.hcReadPending(&c, &h_c, &hcw, ones_h, 1, m, &pend, s);
            defer rd2.deinit();
            try hc.hcFlush(&c, &h_c, 1, m, &pend, s);
            try evalAll(&[_]mlx.mlx_array{ rd2.mixed, h_c });
        }
        const thc0 = nowNs();
        var h_cur = try cmm.cloneArr(h_s);
        defer own.drop(&h_cur);
        for (0..hc_iters) |i| {
            var pend: ?hc.HcPending = null;
            defer if (pend) |*p| p.deinit();
            var rd = try hc.hcReadPending(&c, &h_cur, &hcw, ones_h, 1, m, &pend, s);
            try hc.hcWriteOrDefer(&c, &h_cur, blk_out, rd.inj, 1, m, &hcw, &pend, s);
            own.drop(&rd.mixed);
            own.drop(&rd.inj);
            var rd2 = try hc.hcReadPending(&c, &h_cur, &hcw, ones_h, 1, m, &pend, s);
            try hc.hcFlush(&c, &h_cur, 1, m, &pend, s);
            own.drop(&rd2.inj);
            hc_outs[i] = rd2.mixed;
            hc_outs[hc_iters + i] = h_cur;
            h_cur = try cmm.cloneArr(h_cur);
        }
        try evalAll(hc_outs[0 .. hc_iters * 2]);
        const ms_hc = (@as(f64, @floatFromInt(nowNs() - thc0)) / (@as(f64, @floatFromInt(hc_iters)) * 1_000_000.0)) / 2.0;
        var ms_hc_one: f64 = 0.0;
        var ms_hc_two: f64 = 0.0;
        if (m <= 4) {
            var hc_first_w = try tnx.qwen4.hc.hcNormRotDown(h_s, hcw.norm_w, hcw.down.hint8.q, hcw.down.hint8.s, hcw.inject.?.bf16, null, null, 4, 2048, 256, m, c.rms_norm_eps, s);
            defer hc_first_w.deinit();
            try evalAll(&[_]mlx.mlx_array{ hc_first_w.n4, hc_first_w.down_part, hc_first_w.inj_part });
            var first_outs: [20]mlx.mlx_array = @splat(.{});
            defer freeSlice(&first_outs);
            const t_first = nowNs();
            for (0..hc_iters) |idx_first| {
                var res_first = try tnx.qwen4.hc.hcNormRotDown(h_s, hcw.norm_w, hcw.down.hint8.q, hcw.down.hint8.s, hcw.inject.?.bf16, null, null, 4, 2048, 256, m, c.rms_norm_eps, s);
                own.drop(&res_first.n4);
                own.drop(&res_first.inj_part);
                first_outs[idx_first] = res_first.down_part;
            }
            try evalAll(first_outs[0..hc_iters]);
            ms_hc_one = @as(f64, @floatFromInt(nowNs() - t_first)) / (@as(f64, @floatFromInt(hc_iters)) * 1_000_000.0);

            var hc_sec_w = try tnx.qwen4.hc.hcSiluRotUpMix2WithInj(hc_first_w.down_part, hcw.up.hint8.q, hcw.up.hint8.s, hc_first_w.n4, hc_first_w.inj_part, 4, 2048, m, s);
            defer hc_sec_w.deinit();
            try evalAll(&[_]mlx.mlx_array{ hc_sec_w.mixed, hc_sec_w.inj });
            var sec_outs: [20]mlx.mlx_array = @splat(.{});
            defer freeSlice(&sec_outs);
            const t_sec = nowNs();
            for (0..hc_iters) |idx_sec| {
                var res_sec = try tnx.qwen4.hc.hcSiluRotUpMix2WithInj(hc_first_w.down_part, hcw.up.hint8.q, hcw.up.hint8.s, hc_first_w.n4, hc_first_w.inj_part, 4, 2048, m, s);
                own.drop(&res_sec.inj);
                sec_outs[idx_sec] = res_sec.mixed;
            }
            try evalAll(sec_outs[0..hc_iters]);
            ms_hc_two = @as(f64, @floatFromInt(nowNs() - t_sec)) / (@as(f64, @floatFromInt(hc_iters)) * 1_000_000.0);
        }

        // GDN pipelined
        var qkv_g = try makeRandBf16(3500 + @as(u64, @intCast(m)), &[_]c_int{ 1, m, conv_dim }, 0.25, s);
        defer own.drop(&qkv_g);
        var z_g = try makeRandBf16(3510 + @as(u64, @intCast(m)), &[_]c_int{ 1, m, 4096 }, 0.25, s);
        defer own.drop(&z_g);
        var a_g = try makeRandBf16(3520 + @as(u64, @intCast(m)), &[_]c_int{ 1, m, g.hv }, 0.2, s);
        defer own.drop(&a_g);
        var b_g = try makeRandBf16(3530 + @as(u64, @intCast(m)), &[_]c_int{ 1, m, g.hv }, 0.2, s);
        defer own.drop(&b_g);
        var g_outs: [40]mlx.mlx_array = @splat(.{});
        defer freeSlice(&g_outs);
        var ms_gdn: f64 = 0;
        if (m == 1) {
            const din = kit.blocks.gdn.decode.Inputs{
                .qkv = qkv_g,
                .z = z_g,
                .a = a_g,
                .b = b_g,
                .conv_state = conv_st,
                .ssm_state = ssm_st,
                .conv_w = conv_w,
                .A_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = gsc.q_scale.get(),
                .k_scale = gsc.k_scale.get(),
                .norm_w = gdn_norm_w,
                .eps = gsc.eps_arr.get(),
                .signs = .{},
            };
            var rw = (try kit.blocks.gdn.decode.recur(g, din, s)).?;
            defer {
                own.drop(&rw.y);
                own.drop(&rw.conv_state);
                own.drop(&rw.ssm_state);
            }
            var ngw = (try kit.blocks.gdn.decode_fused.gdnNormGateFused(s, rw.y, z_g, 0, 4096, gdn_norm_w, gsc.eps_arr.get(), false, g.hv, g.dv, 1, 1)).?;
            defer own.drop(&ngw);
            try evalSync(ngw);
            const tg0 = nowNs();
            for (0..iters) |i| {
                var r = (try kit.blocks.gdn.decode.recur(g, din, s)).?;
                defer {
                    own.drop(&r.y);
                    own.drop(&r.conv_state);
                    own.drop(&r.ssm_state);
                }
                g_outs[i] = (try kit.blocks.gdn.decode_fused.gdnNormGateFused(s, r.y, z_g, 0, 4096, gdn_norm_w, gsc.eps_arr.get(), false, g.hv, g.dv, 1, 1)).?;
            }
            try evalAll(g_outs[0..iters]);
            ms_gdn = @as(f64, @floatFromInt(nowNs() - tg0)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
            freeSlice(&g_outs);

            var fw = (try kit.blocks.gdn.decode.recurSeqFold(g, 1, din, false, s)).?;
            defer {
                own.drop(&fw.gated);
                own.drop(&fw.conv_state);
                own.drop(&fw.ssm_state);
                own.drop(&fw.state_seq);
                own.drop(&fw.conv_input);
            }
            try evalSync(fw.gated);
            const tgf0 = nowNs();
            for (0..iters) |i| {
                var rf = (try kit.blocks.gdn.decode.recurSeqFold(g, 1, din, false, s)).?;
                own.drop(&rf.conv_state);
                own.drop(&rf.ssm_state);
                own.drop(&rf.state_seq);
                own.drop(&rf.conv_input);
                g_outs[i] = rf.gated;
            }
            try evalAll(g_outs[0..iters]);
            const ms_gdn_fold = @as(f64, @floatFromInt(nowNs() - tgf0)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
            std.debug.print("  GDN M=1 A/B: recur+ng={d:.3}ms (30L={d:.2}ms) vs recurSeqFold(1)={d:.3}ms (30L={d:.2}ms)\n", .{ ms_gdn, ms_gdn * 30.0, ms_gdn_fold, ms_gdn_fold * 30.0 });
            ms_gdn = @min(ms_gdn, ms_gdn_fold);
        } else if (m == 3 or m == 4) {
            const din = kit.blocks.gdn.decode.Inputs{
                .qkv = qkv_g,
                .z = z_g,
                .a = a_g,
                .b = b_g,
                .conv_state = conv_st,
                .ssm_state = ssm_st,
                .conv_w = conv_w,
                .A_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = gsc.q_scale.get(),
                .k_scale = gsc.k_scale.get(),
                .norm_w = gdn_norm_w,
                .eps = gsc.eps_arr.get(),
                .signs = .{},
            };
            var rw = (try kit.blocks.gdn.decode.recurSeqFold(g, m, din, false, s)).?;
            defer {
                own.drop(&rw.gated);
                own.drop(&rw.conv_state);
                own.drop(&rw.ssm_state);
                own.drop(&rw.state_seq);
                own.drop(&rw.conv_input);
            }
            try evalSync(rw.gated);
            const tg0 = nowNs();
            for (0..iters) |i| {
                var r = (try kit.blocks.gdn.decode.recurSeqFold(g, m, din, false, s)).?;
                own.drop(&r.conv_state);
                own.drop(&r.ssm_state);
                own.drop(&r.state_seq);
                own.drop(&r.conv_input);
                g_outs[i] = r.gated;
            }
            try evalAll(g_outs[0..iters]);
            const ms_gdn_fold = @as(f64, @floatFromInt(nowNs() - tg0)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
            freeSlice(&g_outs);

            const parents_3 = [_]i32{ -1, 0, 1 };
            const parents_4 = [_]i32{ -1, 0, 1, 2 };
            const path_3 = [_]i32{ 0, 1, 2 };
            const path_4 = [_]i32{ 0, 1, 2, 3 };
            var tbl_buf: [24]i32 = undefined;
            const tbl_len: usize = @intCast(6 * m);
            kit.blocks.gdn.decode.treeTable(if (m == 3) &parents_3 else &parents_4, tbl_buf[0..tbl_len]);
            var tbl_arr = mlx.mlx_array_new_data(&tbl_buf, &[_]c_int{@intCast(tbl_len)}, 1, .int32);
            defer own.drop(&tbl_arr);
            const conv_rows: [3]i32 = .{ m, m + 1, m + 2 };
            const path_sl: []const i32 = if (m == 3) &path_3 else &path_4;
            const tree_in = kit.blocks.gdn.decode.Inputs{
                .qkv = qkv_g,
                .z = .{},
                .a = a_g,
                .b = b_g,
                .conv_state = conv_st,
                .ssm_state = ssm_st,
                .conv_w = conv_w,
                .A_log = a_log,
                .dt_bias = dt_bias,
                .q_scale = gsc.q_scale.get(),
                .k_scale = gsc.k_scale.get(),
                .norm_w = .{},
                .eps = gsc.eps_arr.get(),
                .signs = .{},
            };
            var tw = (try kit.blocks.gdn.decode.recurTree(g, m, tree_in, null, tbl_arr, s)).?;
            var ng0 = (try kit.blocks.gdn.decode_fused.gdnNormGateFused(s, tw.y, z_g, 0, 4096, gdn_norm_w, gsc.eps_arr.get(), false, g.hv, g.dv, 1, m)).?;
            var rp0 = (try kit.blocks.gdn.decode.replay(g, ssm_st, tw.prework, path_sl, tw.conv_input, conv_rows, s)).?;
            try evalAll(&[_]mlx.mlx_array{ ng0, rp0.ssm_state, rp0.conv_state });
            own.drop(&tw.y);
            own.drop(&tw.conv_input);
            own.drop(&tw.prework.k);
            own.drop(&tw.prework.v);
            own.drop(&tw.prework.gb);
            own.drop(&ng0);
            own.drop(&rp0.ssm_state);
            own.drop(&rp0.conv_state);

            const tt0 = nowNs();
            for (0..iters) |i| {
                var tr = (try kit.blocks.gdn.decode.recurTree(g, m, tree_in, null, tbl_arr, s)).?;
                var ng = (try kit.blocks.gdn.decode_fused.gdnNormGateFused(s, tr.y, z_g, 0, 4096, gdn_norm_w, gsc.eps_arr.get(), false, g.hv, g.dv, 1, m)).?;
                var rp = (try kit.blocks.gdn.decode.replay(g, ssm_st, tr.prework, path_sl, tr.conv_input, conv_rows, s)).?;
                own.drop(&tr.y);
                own.drop(&tr.conv_input);
                own.drop(&tr.prework.k);
                own.drop(&tr.prework.v);
                own.drop(&tr.prework.gb);
                own.drop(&rp.conv_state);
                own.drop(&ng);
                g_outs[i] = rp.ssm_state;
            }
            try evalAll(g_outs[0..iters]);
            freeSlice(&g_outs);
            const ms_gdn_tree = @as(f64, @floatFromInt(nowNs() - tt0)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
            std.debug.print("  GDN M={d} A/B: recurTree+ng+replay={d:.3}ms (30L={d:.2}ms) vs recurSeqFold({d})={d:.3}ms (30L={d:.2}ms)\n", .{ m, ms_gdn_tree, ms_gdn_tree * 30.0, m, ms_gdn_fold, ms_gdn_fold * 30.0 });
            ms_gdn = ms_gdn_tree;
        } else {
            const gk = try kit.blocks.gdn.kernels.getGdnKernelSeq(false);
            var T_sc = mlx.mlx_array_new_int(m);
            defer own.drop(&T_sc);
            var seq_st = mlx.mlx_array_new_int(1 * g.hv * g.dv * g.dk);
            defer own.drop(&seq_st);
            const kcfg = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(kcfg);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &[_]c_int{ 1, m, g.hv, g.dv }, 4, .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &[_]c_int{ m, 1, g.hv, g.dv, g.dk }, 5, .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &[_]c_int{ 1, g.hv, g.dv, g.dk }, 4, .bfloat16));
            try kit.blocks.gdn.kernels.gdnSetGrid(kcfg, .stock, g.dv, g.hv, 1);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "InT", .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "StT", .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "OutT", .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "Dk", g.dk));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "Dv", g.dv));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "Hk", g.hk));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "Hv", g.hv));
            const tg0 = nowNs();
            for (0..iters) |i| {
                var p = (try kit.blocks.gdn.decode_fused.gdnPreworkFused(s, .{
                    .qkv = qkv_g,
                    .qkv_off = 0,
                    .qkv_stride = conv_dim,
                    .b = b_g,
                    .b_off = 0,
                    .b_stride = g.hv,
                    .a = a_g,
                    .a_off = 0,
                    .a_stride = g.hv,
                    .A_log = a_log,
                    .dt_bias = dt_bias,
                    .conv_state = conv_st,
                    .conv_w = conv_w,
                    .q_scale = gsc.q_scale.get(),
                    .k_scale = gsc.k_scale.get(),
                    .qk_eps = c.rms_norm_eps,
                    .hk = g.hk,
                    .hv = g.hv,
                    .dk = g.dk,
                    .dv = g.dv,
                    .seq = m,
                    .batch = 1,
                    .gate = true,
                    .g_dtype = .bfloat16,
                })).?;
                defer {
                    own.drop(&p.q);
                    own.drop(&p.k);
                    own.drop(&p.v);
                    own.drop(&p.conv_state);
                    own.drop(&p.g);
                    own.drop(&p.beta);
                }
                const ins = [_]mlx.mlx_array{ p.q, p.k, p.v, p.g, p.beta, ssm_st, T_sc, seq_st };
                const ivec = mlx.mlx_vector_array_new_data(&ins, ins.len);
                defer _ = mlx.mlx_vector_array_free(ivec);
                var ovec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(ovec);
                try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ovec, gk, ivec, kcfg, s));
                var y_g = mlx.mlx_array_new();
                defer own.drop(&y_g);
                try mlx.check(mlx.mlx_vector_array_get(&y_g, ovec, 0));
                g_outs[i] = (try kit.blocks.gdn.decode_fused.gdnNormGateFused(s, y_g, z_g, 0, 4096, gdn_norm_w, gsc.eps_arr.get(), false, g.hv, g.dv, 1, m)).?;
            }
            try evalAll(g_outs[0..iters]);
            ms_gdn = @as(f64, @floatFromInt(nowNs() - tg0)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
        }

        // QSA pipelined (split score / select / gatherSdpa / treeExact)
        var q_idx = try makeRandBf16(3600 + @as(u64, @intCast(m)), &[_]c_int{ 1, 4, m, 128 }, 0.2, s);
        defer own.drop(&q_idx);
        var q_attn = try makeRandBf16(3610 + @as(u64, @intCast(m)), &[_]c_int{ 1, 16, m, 256 }, 0.2, s);
        defer own.drop(&q_attn);
        const a_scale: f32 = 1.0 / @sqrt(256.0);
        const qsa_iters: usize = if (m == 256) 10 else 20;
        var sc_ref = try tnx.qsa.qsaScoreFused(q_idx, qsa_pooled, s);
        defer own.drop(&sc_ref);
        var bl_ref = try tnx.qsa.qsaSelectTopBlocks(sc_ref, kv_len - m, m, nb, ratio, b_topk, s);
        defer own.drop(&bl_ref);
        try evalAll(&[_]mlx.mlx_array{ sc_ref, bl_ref });

        var q_outs: [40]mlx.mlx_array = @splat(.{});
        defer freeSlice(&q_outs);
        const tq_sc0 = nowNs();
        for (0..qsa_iters) |idx_sc| {
            q_outs[idx_sc] = try tnx.qsa.qsaScoreFused(q_idx, qsa_pooled, s);
        }
        try evalAll(q_outs[0..qsa_iters]);
        const ms_qscore = @as(f64, @floatFromInt(nowNs() - tq_sc0)) / (@as(f64, @floatFromInt(qsa_iters)) * 1_000_000.0);
        freeSlice(&q_outs);

        const tq_pk0 = nowNs();
        for (0..qsa_iters) |idx_pk| {
            q_outs[idx_pk] = try tnx.qsa.qsaSelectTopBlocks(sc_ref, kv_len - m, m, nb, ratio, b_topk, s);
        }
        try evalAll(q_outs[0..qsa_iters]);
        const ms_qpick = @as(f64, @floatFromInt(nowNs() - tq_pk0)) / (@as(f64, @floatFromInt(qsa_iters)) * 1_000_000.0);
        const ms_qsel = ms_qscore + ms_qpick;
        freeSlice(&q_outs);

        const tqd0 = nowNs();
        for (0..qsa_iters) |idx_qd| {
            q_outs[idx_qd] = if (m <= 8)
                try tnx.qsa.qsaGatherSdpaDecode(q_attn, k_cache, v_cache, bl_ref, kv_len, ratio, a_scale, s)
            else
                try tnx.qsa.qsaGatherSdpaPrefill(q_attn, k_cache, v_cache, bl_ref, kv_len - m, ratio, a_scale, s);
        }
        try evalAll(q_outs[0..qsa_iters]);
        const ms_qsdpa = @as(f64, @floatFromInt(nowNs() - tqd0)) / (@as(f64, @floatFromInt(qsa_iters)) * 1_000_000.0);
        freeSlice(&q_outs);

        var ms_qtree: f64 = 0.0;
        if (m <= 4) {
            const p0_tr = kv_len - m;
            var hk_tr = mlx.mlx_array_new();
            defer own.drop(&hk_tr);
            var hv_tr = mlx.mlx_array_new();
            defer own.drop(&hv_tr);
            try mlx.check(mlx.mlx_slice(&hk_tr, k_cache, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, 2, p0_tr, 256 }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
            try mlx.check(mlx.mlx_slice(&hv_tr, v_cache, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, 2, p0_tr, 256 }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
            var nk_tr = try makeRandBf16(3620 + @as(u64, @intCast(m)), &[_]c_int{ 1, 2, m, 256 }, 0.2, s);
            defer own.drop(&nk_tr);
            var nv_tr = try makeRandBf16(3630 + @as(u64, @intCast(m)), &[_]c_int{ 1, 2, m, 256 }, 0.2, s);
            defer own.drop(&nv_tr);
            var anc_buf = [4]u32{ 1, 3, 7, 15 };
            var anc_arr = mlx.mlx_array_new_data(&anc_buf, &[_]c_int{m}, 1, .uint32);
            defer own.drop(&anc_arr);
            var tw = try tnx.qsa.qsaGatherSdpaTreeExact(q_attn, hk_tr, hv_tr, nk_tr, nv_tr, bl_ref, anc_arr, p0_tr, ratio, a_scale, 0, s);
            defer own.drop(&tw);
            try evalSync(tw);
            const tqt0 = nowNs();
            for (0..qsa_iters) |idx_qt| {
                q_outs[idx_qt] = try tnx.qsa.qsaGatherSdpaTreeExact(q_attn, hk_tr, hv_tr, nk_tr, nv_tr, bl_ref, anc_arr, p0_tr, ratio, a_scale, 0, s);
            }
            try evalAll(q_outs[0..qsa_iters]);
            ms_qtree = @as(f64, @floatFromInt(nowNs() - tqt0)) / (@as(f64, @floatFromInt(qsa_iters)) * 1_000_000.0);
            freeSlice(&q_outs);
        }
        const ms_qsa = ms_qsel + (if (m <= 4) ms_qtree else ms_qsdpa);

        const tot_2d = (ms_qkvz + ms_out) * 30.0 + (ms_qkvi + ms_out) * 10.0 + (ms_sgu + ms_sdn + ms_rtr) * 40.0 + ms_lm;
        std.debug.print(
            \\M={d:3} PIPELINED:
            \\  HC (x80)        : {d:.3}ms/call  -> {d:.2}ms (L1={d:.3} L2={d:.3})
            \\  GDN qkvz (x30)  : {d:.3}ms/call  -> {d:.2}ms
            \\  GDN out (x30)   : {d:.3}ms/call  -> {d:.2}ms
            \\  Attn qkvi (x10) : {d:.3}ms/call  -> {d:.2}ms
            \\  Attn o_proj(x10): {d:.3}ms/call  -> {d:.2}ms
            \\  Shared (x40)    : {d:.3}ms/call  -> {d:.2}ms (sgu={d:.3} sdn={d:.3})
            \\  Router (x40)    : {d:.3}ms/call  -> {d:.2}ms
            \\  LM head (x1)    : {d:.3}ms
            \\  GDN core (x30)  : {d:.3}ms/call  -> {d:.2}ms
            \\  QSA@17k (x10)   : {d:.3}ms/call  -> {d:.2}ms (score={d:.3} pick={d:.3} dec={d:.3} tree={d:.3})
            \\  SUBTOTAL non-MoE: {d:.2}ms (2D linear subtotal={d:.2}ms)
            \\
        , .{
            m,
            ms_hc,
            ms_hc * 80.0,
            ms_hc_one,
            ms_hc_two,
            ms_qkvz,
            ms_qkvz * 30.0,
            ms_out,
            ms_out * 30.0,
            ms_qkvi,
            ms_qkvi * 10.0,
            ms_out,
            ms_out * 10.0,
            ms_sgu + ms_sdn,
            (ms_sgu + ms_sdn) * 40.0,
            ms_sgu,
            ms_sdn,
            ms_rtr,
            ms_rtr * 40.0,
            ms_lm,
            ms_gdn,
            ms_gdn * 30.0,
            ms_qsa,
            ms_qsa * 10.0,
            ms_qscore,
            ms_qpick,
            ms_qsdpa,
            ms_qtree,
            ms_hc * 80.0 + tot_2d + ms_gdn * 30.0 + ms_qsa * 10.0,
            tot_2d,
        });
    }

    // Cold-DRAM 40-Layer-Equivalent Sub-Benchmark (weights > 256 MiB to bypass SLC on M5 Ultra).
    std.debug.print("\n=== COLD-DRAM 40-LAYER-EQUIVALENT SUB-BENCHMARK (SLC-bypassing) ===\n", .{});
    const cold_iters: usize = 6;

    // 1) Cold-DRAM HC (x80 distinct HC sets = ~340 MiB): L1 vs L2 vs pipelined L1+L2
    {
        const n_hc: usize = 80;
        const hc_dn_q = try std.heap.c_allocator.alloc(mlx.mlx_array, n_hc);
        defer std.heap.c_allocator.free(hc_dn_q);
        const hc_dn_s = try std.heap.c_allocator.alloc(mlx.mlx_array, n_hc);
        defer std.heap.c_allocator.free(hc_dn_s);
        const hc_up_q = try std.heap.c_allocator.alloc(mlx.mlx_array, n_hc);
        defer std.heap.c_allocator.free(hc_up_q);
        const hc_up_s = try std.heap.c_allocator.alloc(mlx.mlx_array, n_hc);
        defer std.heap.c_allocator.free(hc_up_s);
        const hc_inj = try std.heap.c_allocator.alloc(mlx.mlx_array, n_hc);
        defer std.heap.c_allocator.free(hc_inj);
        const hc_nw = try std.heap.c_allocator.alloc(mlx.mlx_array, n_hc);
        defer std.heap.c_allocator.free(hc_nw);
        @memset(hc_dn_q, .{});
        @memset(hc_dn_s, .{});
        @memset(hc_up_q, .{});
        @memset(hc_up_s, .{});
        @memset(hc_inj, .{});
        @memset(hc_nw, .{});
        defer {
            freeSlice(hc_dn_q);
            freeSlice(hc_dn_s);
            freeSlice(hc_up_q);
            freeSlice(hc_up_s);
            freeSlice(hc_inj);
            freeSlice(hc_nw);
        }

        const dn_q_shape = [_]c_int{ 256, 8192 };
        const dn_s_shape = [_]c_int{ 32, 256 };
        const up_q_shape = [_]c_int{ 8192, 256 };
        const up_s_shape = [_]c_int{8192};
        const inj_shape = [_]c_int{ 8192, 4 };
        const nw_shape = [_]c_int{ 4, 2048 };
        for (0..n_hc) |layer_hc| {
            hc_dn_q[layer_hc] = mlx.mlx_array_new();
            hc_dn_s[layer_hc] = mlx.mlx_array_new();
            hc_up_q[layer_hc] = mlx.mlx_array_new();
            hc_up_s[layer_hc] = mlx.mlx_array_new();
            hc_inj[layer_hc] = mlx.mlx_array_new();
            hc_nw[layer_hc] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_ones(&hc_dn_q[layer_hc], &dn_q_shape, 2, .int8, s));
            try mlx.check(mlx.mlx_ones(&hc_dn_s[layer_hc], &dn_s_shape, 2, .float32, s));
            try mlx.check(mlx.mlx_ones(&hc_up_q[layer_hc], &up_q_shape, 2, .int8, s));
            try mlx.check(mlx.mlx_ones(&hc_up_s[layer_hc], &up_s_shape, 1, .float32, s));
            try mlx.check(mlx.mlx_ones(&hc_inj[layer_hc], &inj_shape, 2, .bfloat16, s));
            try mlx.check(mlx.mlx_ones(&hc_nw[layer_hc], &nw_shape, 2, .bfloat16, s));
        }
        try evalAll(hc_dn_q);
        try evalAll(hc_dn_s);
        try evalAll(hc_up_q);
        try evalAll(hc_up_s);
        try evalAll(hc_inj);
        try evalAll(hc_nw);

        for ([_]c_int{ 1, 3, 4 }) |m_val| {
            const x_dt_hc: mlx.mlx_dtype = .bfloat16;
            var h_in_c = try makeRandBf16(3700 + @as(u64, @intCast(m_val)), &[_]c_int{ 1, m_val, 8192 }, 0.2, s);
            defer own.drop(&h_in_c);
            var pout_c = try makeRandBf16(3710 + @as(u64, @intCast(m_val)), &[_]c_int{ 1, m_val, 2048 }, 0.2, s);
            defer own.drop(&pout_c);
            var pinj_c = try makeRandBf16(3720 + @as(u64, @intCast(m_val)), &[_]c_int{ 1, m_val, 4, 1 }, 0.2, s);
            defer own.drop(&pinj_c);
            var n4_in_c = try makeRandBf16(3730 + @as(u64, @intCast(m_val)), &[_]c_int{ 1, m_val, 4, 2048 }, 0.2, s);
            defer own.drop(&n4_in_c);
            var dp_in_c = mlx.mlx_array_new();
            defer own.drop(&dp_in_c);
            try mlx.check(mlx.mlx_ones(&dp_in_c, &[_]c_int{ m_val, 4, 256 }, 3, .float32, s));
            var injp_in_c = mlx.mlx_array_new();
            defer own.drop(&injp_in_c);
            try mlx.check(mlx.mlx_ones(&injp_in_c, &[_]c_int{ m_val, 4, 4 }, 3, .float32, s));
            try evalAll(&[_]mlx.mlx_array{ dp_in_c, injp_in_c });

            // Warmup 2L + 3L_par over all 80
            for (0..n_hc) |layer_hc| {
                var r_first = try tnx.qwen4.hc.hcNormRotDown(h_in_c, hc_nw[layer_hc], hc_dn_q[layer_hc], hc_dn_s[layer_hc], hc_inj[layer_hc], pout_c, pinj_c, 4, 2048, 256, m_val, c.rms_norm_eps, s);
                defer r_first.deinit();
                var r_sec = try tnx.qwen4.hc.hcSiluRotUpMix2WithInj(r_first.down_part, hc_up_q[layer_hc], hc_up_s[layer_hc], r_first.n4, r_first.inj_part, 4, 2048, m_val, s);
                defer r_sec.deinit();
                var nrp = try tnx.qwen4.hc.hcNormRotPar(h_in_c, hc_nw[layer_hc], hc_inj[layer_hc], pout_c, pinj_c, 4, 2048, m_val, c.rms_norm_eps, x_dt_hc, s);
                defer nrp.deinit();
                var dn_warm = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(nrp.n_rot, hc_dn_q[layer_hc], hc_dn_s[layer_hc], .bfloat16, 2, s);
                defer own.drop(&dn_warm);
                var up_warm = try tnx.qwen4.hc.hcSiluRotUpMixWithInj(dn_warm, hc_up_q[layer_hc], hc_up_s[layer_hc], nrp.n4, nrp.inj_part, 4, 2048, m_val, s);
                defer up_warm.deinit();
                if (layer_hc == n_hc - 1) try evalAll(&[_]mlx.mlx_array{ r_sec.mixed, r_sec.inj, up_warm.mixed, up_warm.inj });
            }

            var best_tot: f64 = 1e9;
            var best_l1: f64 = 1e9;
            var best_l2: f64 = 1e9;
            var best_3l: f64 = 1e9;
            var dp_outs: [80]mlx.mlx_array = @splat(.{});
            defer freeSlice(&dp_outs);
            var mix_outs: [80]mlx.mlx_array = @splat(.{});
            defer freeSlice(&mix_outs);

            for (0..cold_iters) |_| {
                var h_loop = try cmm.cloneArr(h_in_c);
                var inj_loop = try cmm.cloneArr(pinj_c);
                const t_cold = nowNs();
                for (0..n_hc) |layer_hc| {
                    var r_first = try tnx.qwen4.hc.hcNormRotDown(h_loop, hc_nw[layer_hc], hc_dn_q[layer_hc], hc_dn_s[layer_hc], hc_inj[layer_hc], pout_c, inj_loop, 4, 2048, 256, m_val, c.rms_norm_eps, s);
                    defer r_first.deinit();
                    own.drop(&h_loop);
                    h_loop = own.take(&r_first.h_next).unwrap();
                    var r_sec = try tnx.qwen4.hc.hcSiluRotUpMix2WithInj(r_first.down_part, hc_up_q[layer_hc], hc_up_s[layer_hc], r_first.n4, r_first.inj_part, 4, 2048, m_val, s);
                    own.drop(&inj_loop);
                    inj_loop = own.take(&r_sec.inj).unwrap();
                    if (layer_hc + 1 == n_hc) {
                        try evalAll(&[_]mlx.mlx_array{ h_loop, r_sec.mixed, inj_loop });
                    }
                    r_sec.deinit();
                }
                const dt_ms = @as(f64, @floatFromInt(nowNs() - t_cold)) / 1_000_000.0;
                if (dt_ms < best_tot) best_tot = dt_ms;
                own.drop(&h_loop);
                own.drop(&inj_loop);

                const t_l1 = nowNs();
                for (0..n_hc) |layer_hc| {
                    var r_first = try tnx.qwen4.hc.hcNormRotDown(h_in_c, hc_nw[layer_hc], hc_dn_q[layer_hc], hc_dn_s[layer_hc], hc_inj[layer_hc], pout_c, pinj_c, 4, 2048, 256, m_val, c.rms_norm_eps, s);
                    dp_outs[layer_hc] = own.take(&r_first.down_part).unwrap();
                    r_first.deinit();
                }
                try evalAll(&dp_outs);
                const dt_l1 = @as(f64, @floatFromInt(nowNs() - t_l1)) / 1_000_000.0;
                if (dt_l1 < best_l1) best_l1 = dt_l1;
                freeSlice(&dp_outs);

                const t_l2 = nowNs();
                for (0..n_hc) |layer_hc| {
                    var r_sec = try tnx.qwen4.hc.hcSiluRotUpMix2WithInj(dp_in_c, hc_up_q[layer_hc], hc_up_s[layer_hc], n4_in_c, injp_in_c, 4, 2048, m_val, s);
                    mix_outs[layer_hc] = own.take(&r_sec.mixed).unwrap();
                    r_sec.deinit();
                }
                try evalAll(&mix_outs);
                const dt_l2 = @as(f64, @floatFromInt(nowNs() - t_l2)) / 1_000_000.0;
                if (dt_l2 < best_l2) best_l2 = dt_l2;
                freeSlice(&mix_outs);

                var h3_loop = try cmm.cloneArr(h_in_c);
                var inj3_loop = try cmm.cloneArr(pinj_c);
                const t_3l = nowNs();
                for (0..n_hc) |layer_hc| {
                    var nrp = try tnx.qwen4.hc.hcNormRotPar(h3_loop, hc_nw[layer_hc], hc_inj[layer_hc], pout_c, inj3_loop, 4, 2048, m_val, c.rms_norm_eps, x_dt_hc, s);
                    defer nrp.deinit();
                    own.drop(&h3_loop);
                    h3_loop = own.take(&nrp.h_next).unwrap();
                    var dn_p = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(nrp.n_rot, hc_dn_q[layer_hc], hc_dn_s[layer_hc], .bfloat16, 2, s);
                    defer own.drop(&dn_p);
                    var up_p = try tnx.qwen4.hc.hcSiluRotUpMixWithInj(dn_p, hc_up_q[layer_hc], hc_up_s[layer_hc], nrp.n4, nrp.inj_part, 4, 2048, m_val, s);
                    own.drop(&inj3_loop);
                    inj3_loop = own.take(&up_p.inj).unwrap();
                    if (layer_hc + 1 == n_hc) {
                        try evalAll(&[_]mlx.mlx_array{ h3_loop, up_p.mixed, inj3_loop });
                    }
                    up_p.deinit();
                }
                const dt_3l = @as(f64, @floatFromInt(nowNs() - t_3l)) / 1_000_000.0;
                if (dt_3l < best_3l) best_3l = dt_3l;
                own.drop(&h3_loop);
                own.drop(&inj3_loop);
            }
            std.debug.print("  Cold HC (x80, ~340MB)   M={d}: 2L={d:.3}ms ({d:.1} GB/s | L1={d:.3} L2={d:.3}) | 3L_par={d:.3}ms ({d:.1} GB/s)\n", .{
                m_val, best_tot, 340.0 / best_tot, best_l1, best_l2, best_3l, 340.0 / best_3l,
            });
        }
    }

    // 2) Cold-DRAM HINT8 2D GEMV (30 distinct [12288, 2048] = ~756 MiB)
    {
        const n_lin: usize = 30;
        const lin_q = try std.heap.c_allocator.alloc(mlx.mlx_array, n_lin);
        defer std.heap.c_allocator.free(lin_q);
        const lin_s = try std.heap.c_allocator.alloc(mlx.mlx_array, n_lin);
        defer std.heap.c_allocator.free(lin_s);
        @memset(lin_q, .{});
        @memset(lin_s, .{});
        defer {
            freeSlice(lin_q);
            freeSlice(lin_s);
        }
        const lq_sh = [_]c_int{ 12288, 2048 };
        const ls_sh = [_]c_int{ 8, 12288 };
        for (0..n_lin) |idx_lin| {
            lin_q[idx_lin] = mlx.mlx_array_new();
            lin_s[idx_lin] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_ones(&lin_q[idx_lin], &lq_sh, 2, .int8, s));
            try mlx.check(mlx.mlx_ones(&lin_s[idx_lin], &ls_sh, 2, .float32, s));
        }
        try evalAll(lin_q);
        try evalAll(lin_s);

        for ([_]c_int{ 1, 3 }) |m_val| {
            var x_lin = try makeRandBf16(3750 + @as(u64, @intCast(m_val)), &[_]c_int{ m_val, 2048 }, 0.3, s);
            defer own.drop(&x_lin);
            var out_lin: [30]mlx.mlx_array = @splat(.{});
            defer freeSlice(&out_lin);
            for (0..n_lin) |idx_lin| {
                var xr = try tnx.rotateHint8XWithDtype(x_lin, .bfloat16, s);
                defer own.drop(&xr);
                out_lin[idx_lin] = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(xr, lin_q[idx_lin], lin_s[idx_lin], .bfloat16, 4, s);
            }
            try evalAll(&out_lin);
            freeSlice(&out_lin);

            var best_lin: f64 = 1e9;
            for (0..cold_iters) |_| {
                const t_lin = nowNs();
                for (0..n_lin) |idx_lin| {
                    var xr = try tnx.rotateHint8XWithDtype(x_lin, .bfloat16, s);
                    defer own.drop(&xr);
                    out_lin[idx_lin] = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(xr, lin_q[idx_lin], lin_s[idx_lin], .bfloat16, 4, s);
                }
                try evalAll(&out_lin);
                const dt_lin = @as(f64, @floatFromInt(nowNs() - t_lin)) / 1_000_000.0;
                if (dt_lin < best_lin) best_lin = dt_lin;
                freeSlice(&out_lin);
            }
            std.debug.print("  Cold 2D HINT8 (x30 12kx2k, 756MB) M={d}: best={d:.3}ms ({d:.1} GB/s)\n", .{ m_val, best_lin, 756.0 / best_lin });
        }
    }

    // 3) Cold-DRAM HINT4L-M8 MoE (40 distinct E=32 tables = 2.28 GiB allocated, ~567MB@M=1 / ~1.70GB@M=3 read)
    {
        const n_moe: usize = 40;
        const gu_q_arr = try std.heap.c_allocator.alloc(mlx.mlx_array, n_moe);
        const gu_m_arr = try std.heap.c_allocator.alloc(mlx.mlx_array, n_moe);
        const gu_s_arr = try std.heap.c_allocator.alloc(mlx.mlx_array, n_moe);
        const dn_q_arr = try std.heap.c_allocator.alloc(mlx.mlx_array, n_moe);
        const dn_m_arr = try std.heap.c_allocator.alloc(mlx.mlx_array, n_moe);
        const dn_s_arr = try std.heap.c_allocator.alloc(mlx.mlx_array, n_moe);
        defer std.heap.c_allocator.free(gu_q_arr);
        defer std.heap.c_allocator.free(gu_m_arr);
        defer std.heap.c_allocator.free(gu_s_arr);
        defer std.heap.c_allocator.free(dn_q_arr);
        defer std.heap.c_allocator.free(dn_m_arr);
        defer std.heap.c_allocator.free(dn_s_arr);
        @memset(gu_q_arr, .{});
        @memset(gu_m_arr, .{});
        @memset(gu_s_arr, .{});
        @memset(dn_q_arr, .{});
        @memset(dn_m_arr, .{});
        @memset(dn_s_arr, .{});
        defer {
            freeSlice(gu_q_arr);
            freeSlice(gu_m_arr);
            freeSlice(gu_s_arr);
            freeSlice(dn_q_arr);
            freeSlice(dn_m_arr);
            freeSlice(dn_s_arr);
        }
        const guq_sh = [_]c_int{ 32, 1024, 1024 };
        const gum_sh = [_]c_int{ 32, 1024, 128 };
        const gus_sh = [_]c_int{ 32, 1024, 8 };
        const dnq_sh = [_]c_int{ 32, 2048, 256 };
        const dnm_sh = [_]c_int{ 32, 2048, 32 };
        const dns_sh = [_]c_int{ 32, 2048, 2 };
        for (0..n_moe) |idx_m| {
            gu_q_arr[idx_m] = mlx.mlx_array_new();
            gu_m_arr[idx_m] = mlx.mlx_array_new();
            gu_s_arr[idx_m] = mlx.mlx_array_new();
            dn_q_arr[idx_m] = mlx.mlx_array_new();
            dn_m_arr[idx_m] = mlx.mlx_array_new();
            dn_s_arr[idx_m] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_ones(&gu_q_arr[idx_m], &guq_sh, 3, .uint8, s));
            try mlx.check(mlx.mlx_ones(&gu_m_arr[idx_m], &gum_sh, 3, .uint8, s));
            try mlx.check(mlx.mlx_ones(&gu_s_arr[idx_m], &gus_sh, 3, .float32, s));
            try mlx.check(mlx.mlx_ones(&dn_q_arr[idx_m], &dnq_sh, 3, .uint8, s));
            try mlx.check(mlx.mlx_ones(&dn_m_arr[idx_m], &dnm_sh, 3, .uint8, s));
            try mlx.check(mlx.mlx_ones(&dn_s_arr[idx_m], &dns_sh, 3, .float32, s));
        }
        try evalAll(gu_q_arr);
        try evalAll(gu_m_arr);
        try evalAll(gu_s_arr);
        try evalAll(dn_q_arr);
        try evalAll(dn_m_arr);
        try evalAll(dn_s_arr);

        for ([_]c_int{ 1, 3 }) |m_val| {
            var x_m = try makeRandBf16(3800 + @as(u64, @intCast(m_val)), &[_]c_int{ m_val, 2048 }, 0.3, s);
            defer own.drop(&x_m);
            var sh_d = try makeRandBf16(3810 + @as(u64, @intCast(m_val)), &[_]c_int{ m_val, 2048 }, 0.2, s);
            defer own.drop(&sh_d);
            var sh_g = try makeRandBf16(3820 + @as(u64, @intCast(m_val)), &[_]c_int{ m_val, 1 }, 0.2, s);
            defer own.drop(&sh_g);
            const tp_m: c_int = m_val * 8;
            var ids_host: [24]u32 = undefined;
            var sc_host_m: [24]f32 = @splat(0.125);
            for (0..@intCast(tp_m)) |pair_idx| ids_host[pair_idx] = @intCast(pair_idx);
            var inds_m = mlx.mlx_array_new_data(&ids_host, &[_]c_int{tp_m}, 1, .uint32);
            defer own.drop(&inds_m);
            var sc_f32_m = mlx.mlx_array_new_data(&sc_host_m, &[_]c_int{tp_m}, 1, .float32);
            defer own.drop(&sc_f32_m);
            var sc_bf_m = mlx.mlx_array_new();
            defer own.drop(&sc_bf_m);
            try mlx.check(mlx.mlx_astype(&sc_bf_m, sc_f32_m, .bfloat16, s));
            try evalAll(&[_]mlx.mlx_array{ inds_m, sc_bf_m });

            var outs_m: [40]mlx.mlx_array = @splat(.{});
            defer freeSlice(&outs_m);
            for (0..n_moe) |idx_m| {
                var xr = try tnx.rotateHint8XWithDtype(x_m, .bfloat16, s);
                defer own.drop(&xr);
                var y_one = try tnx.hint4l.moe.moeGemvHint4lB256(xr, gu_q_arr[idx_m], gu_m_arr[idx_m], gu_s_arr[idx_m], inds_m, tp_m, 1024, 2048, 8, true, 16, .bfloat16, s);
                defer own.drop(&y_one);
                var ar = try tnx.hint8_moe_fused.swigluRotHint8(y_one, .bfloat16, s);
                defer own.drop(&ar);
                outs_m[idx_m] = try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSumShared(ar, dn_q_arr[idx_m], dn_m_arr[idx_m], dn_s_arr[idx_m], inds_m, sc_bf_m, sh_d, sh_g, m_val, 2048, 512, 8, 16, .bfloat16, s);
            }
            try evalAll(&outs_m);
            freeSlice(&outs_m);

            var best_moe: f64 = 1e9;
            var best_s1: f64 = 1e9;
            var best_s2: f64 = 1e9;
            for (0..cold_iters) |_| {
                const ts1 = nowNs();
                for (0..n_moe) |idx_m| {
                    var xr = try tnx.rotateHint8XWithDtype(x_m, .bfloat16, s);
                    defer own.drop(&xr);
                    outs_m[idx_m] = try tnx.hint4l.moe.moeGemvHint4lB256(xr, gu_q_arr[idx_m], gu_m_arr[idx_m], gu_s_arr[idx_m], inds_m, tp_m, 1024, 2048, 8, true, 16, .bfloat16, s);
                }
                try evalAll(&outs_m);
                const dt_s1 = @as(f64, @floatFromInt(nowNs() - ts1)) / 1_000_000.0;
                if (dt_s1 < best_s1) best_s1 = dt_s1;
                freeSlice(&outs_m);

                const tm_all = nowNs();
                for (0..n_moe) |idx_m| {
                    var xr = try tnx.rotateHint8XWithDtype(x_m, .bfloat16, s);
                    defer own.drop(&xr);
                    var y_one = try tnx.hint4l.moe.moeGemvHint4lB256(xr, gu_q_arr[idx_m], gu_m_arr[idx_m], gu_s_arr[idx_m], inds_m, tp_m, 1024, 2048, 8, true, 16, .bfloat16, s);
                    defer own.drop(&y_one);
                    var ar = try tnx.hint8_moe_fused.swigluRotHint8(y_one, .bfloat16, s);
                    defer own.drop(&ar);
                    outs_m[idx_m] = try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSumShared(ar, dn_q_arr[idx_m], dn_m_arr[idx_m], dn_s_arr[idx_m], inds_m, sc_bf_m, sh_d, sh_g, m_val, 2048, 512, 8, 16, .bfloat16, s);
                }
                try evalAll(&outs_m);
                const dt_all = @as(f64, @floatFromInt(nowNs() - tm_all)) / 1_000_000.0;
                if (dt_all < best_moe) best_moe = dt_all;
                freeSlice(&outs_m);
            }
            // Measure standalone S2 across 40 distinct tables
            var ar_m = try makeRandBf16(3830 + @as(u64, @intCast(m_val)), &[_]c_int{ tp_m, 512 }, 0.2, s);
            defer own.drop(&ar_m);
            try evalSync(ar_m);
            for (0..cold_iters) |_| {
                const ts2_only = nowNs();
                for (0..n_moe) |idx_m| {
                    outs_m[idx_m] = try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSumShared(ar_m, dn_q_arr[idx_m], dn_m_arr[idx_m], dn_s_arr[idx_m], inds_m, sc_bf_m, sh_d, sh_g, m_val, 2048, 512, 8, 16, .bfloat16, s);
                }
                try evalAll(&outs_m);
                const dt_s2_only = @as(f64, @floatFromInt(nowNs() - ts2_only)) / 1_000_000.0;
                if (dt_s2_only < best_s2) best_s2 = dt_s2_only;
                freeSlice(&outs_m);
            }
            const est_mb: f64 = if (m_val == 1) 567.0 else 1701.0;
            std.debug.print("  Cold MoE-M8 (x40, ~{d:.0}MB) M={d}: old3L={d:.3}ms ({d:.1} GB/s) | S1={d:.3}ms S2={d:.3}ms\n", .{ est_mb, m_val, best_moe, est_mb / best_moe, best_s1, best_s2 });
        }
    }

    // 4) Cold-DRAM Q4-G64 LM Head (2x 257.7 MiB alternating)
    {
        var w_q4_a = try tnx.hint8_decode.quantizeHint8ToQ4G64(w_lm.hint8.q, w_lm.hint8.s, s);
        defer w_q4_a.deinit();
        var w_q4_b = try tnx.hint8_decode.quantizeHint8ToQ4G64(w_lm.hint8.q, w_lm.hint8.s, s);
        defer w_q4_b.deinit();
        try evalAll(&[_]mlx.mlx_array{ w_q4_a.q, w_q4_a.s, w_q4_b.q, w_q4_b.s });
        var x_lm1 = try makeRandBf16(3901, &[_]c_int{ 1, 2048 }, 0.3, s);
        defer own.drop(&x_lm1);
        var w_a = try tnx.hint8_decode.gemvQ4G64BlockArgmax(x_lm1, w_q4_a.q, w_q4_a.s, .bfloat16, 248320, 0.0, null, 1, s);
        defer own.drop(&w_a);
        var w_b = try tnx.hint8_decode.gemvQ4G64BlockArgmax(x_lm1, w_q4_b.q, w_q4_b.s, .bfloat16, 248320, 0.0, null, 1, s);
        defer own.drop(&w_b);
        try evalAll(&[_]mlx.mlx_array{ w_a, w_b });
        var best_q4: f64 = 1e9;
        var q4_outs: [4]mlx.mlx_array = @splat(.{});
        defer freeSlice(&q4_outs);
        for (0..cold_iters) |_| {
            const t_q4 = nowNs();
            for (0..4) |qi| {
                const pair_qw = if ((qi & 1) == 0) w_q4_a else w_q4_b;
                q4_outs[qi] = try tnx.hint8_decode.gemvQ4G64BlockArgmax(x_lm1, pair_qw.q, pair_qw.s, .bfloat16, 248320, 0.0, null, 1, s);
            }
            try evalAll(&q4_outs);
            const dt_q4 = @as(f64, @floatFromInt(nowNs() - t_q4)) / (4.0 * 1_000_000.0);
            if (dt_q4 < best_q4) best_q4 = dt_q4;
            freeSlice(&q4_outs);
        }
        std.debug.print("  Cold Q4-G64 LM (257.7MB) M=1: best={d:.3}ms ({d:.1} GB/s)\n", .{ best_q4, 257.7 / best_q4 });
    }

    // 5) Cold-DRAM Shared Expert (x40 distinct [1024, 2048] + [2048, 512] = 120MB): 2L sdn vs swfus sdn
    {
        const n_sh: usize = 40;
        const sh_gu_q = try std.heap.c_allocator.alloc(mlx.mlx_array, n_sh);
        const sh_gu_s = try std.heap.c_allocator.alloc(mlx.mlx_array, n_sh);
        const sh_dn_q = try std.heap.c_allocator.alloc(mlx.mlx_array, n_sh);
        const sh_dn_s = try std.heap.c_allocator.alloc(mlx.mlx_array, n_sh);
        defer std.heap.c_allocator.free(sh_gu_q);
        defer std.heap.c_allocator.free(sh_gu_s);
        defer std.heap.c_allocator.free(sh_dn_q);
        defer std.heap.c_allocator.free(sh_dn_s);
        @memset(sh_gu_q, .{});
        @memset(sh_gu_s, .{});
        @memset(sh_dn_q, .{});
        @memset(sh_dn_s, .{});
        defer {
            freeSlice(sh_gu_q);
            freeSlice(sh_gu_s);
            freeSlice(sh_dn_q);
            freeSlice(sh_dn_s);
        }
        const sguq_sh = [_]c_int{ 1024, 2048 };
        const sgus_sh = [_]c_int{ 8, 1024 };
        const sdnq_sh = [_]c_int{ 2048, 512 };
        const sdns_sh = [_]c_int{ 2, 2048 };
        for (0..n_sh) |sh_idx| {
            sh_gu_q[sh_idx] = mlx.mlx_array_new();
            sh_gu_s[sh_idx] = mlx.mlx_array_new();
            sh_dn_q[sh_idx] = mlx.mlx_array_new();
            sh_dn_s[sh_idx] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_ones(&sh_gu_q[sh_idx], &sguq_sh, 2, .int8, s));
            try mlx.check(mlx.mlx_ones(&sh_gu_s[sh_idx], &sgus_sh, 2, .float32, s));
            try mlx.check(mlx.mlx_ones(&sh_dn_q[sh_idx], &sdnq_sh, 2, .int8, s));
            try mlx.check(mlx.mlx_ones(&sh_dn_s[sh_idx], &sdns_sh, 2, .float32, s));
        }
        try evalAll(sh_gu_q);
        try evalAll(sh_gu_s);
        try evalAll(sh_dn_q);
        try evalAll(sh_dn_s);

        for ([_]c_int{ 1, 3 }) |sh_m| {
            var x_sh = try makeRandBf16(3950 + @as(u64, @intCast(sh_m)), &[_]c_int{ sh_m, 2048 }, 0.3, s);
            defer own.drop(&x_sh);
            var sh_outs: [40]mlx.mlx_array = @splat(.{});
            defer freeSlice(&sh_outs);
            for (0..n_sh) |sh_idx| {
                var xr = try tnx.rotateHint8XWithDtype(x_sh, .bfloat16, s);
                defer own.drop(&xr);
                var sgu = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(xr, sh_gu_q[sh_idx], sh_gu_s[sh_idx], .bfloat16, 4, s);
                defer own.drop(&sgu);
                var act = try tnx.hint8_moe_fused.swigluRotHint8(sgu, .bfloat16, s);
                defer own.drop(&act);
                var y2l = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(act, sh_dn_q[sh_idx], sh_dn_s[sh_idx], .bfloat16, 4, s);
                defer own.drop(&y2l);
                sh_outs[sh_idx] = try tnx.hint8_decode.gemvHint8SwigluRotInput(sgu, sh_dn_q[sh_idx], sh_dn_s[sh_idx], .bfloat16, s);
            }
            try evalAll(&sh_outs);
            freeSlice(&sh_outs);

            var best_sh_2l: f64 = 1e9;
            var best_sh_sw: f64 = 1e9;
            for (0..cold_iters) |_| {
                const t_2l = nowNs();
                for (0..n_sh) |sh_idx| {
                    var xr = try tnx.rotateHint8XWithDtype(x_sh, .bfloat16, s);
                    defer own.drop(&xr);
                    var sgu = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(xr, sh_gu_q[sh_idx], sh_gu_s[sh_idx], .bfloat16, 4, s);
                    defer own.drop(&sgu);
                    var act = try tnx.hint8_moe_fused.swigluRotHint8(sgu, .bfloat16, s);
                    defer own.drop(&act);
                    sh_outs[sh_idx] = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(act, sh_dn_q[sh_idx], sh_dn_s[sh_idx], .bfloat16, 4, s);
                }
                try evalAll(&sh_outs);
                const dt_2l = @as(f64, @floatFromInt(nowNs() - t_2l)) / 1_000_000.0;
                if (dt_2l < best_sh_2l) best_sh_2l = dt_2l;
                freeSlice(&sh_outs);

                const t_sw = nowNs();
                for (0..n_sh) |sh_idx| {
                    var xr = try tnx.rotateHint8XWithDtype(x_sh, .bfloat16, s);
                    defer own.drop(&xr);
                    var sgu = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(xr, sh_gu_q[sh_idx], sh_gu_s[sh_idx], .bfloat16, 4, s);
                    defer own.drop(&sgu);
                    sh_outs[sh_idx] = try tnx.hint8_decode.gemvHint8SwigluRotInput(sgu, sh_dn_q[sh_idx], sh_dn_s[sh_idx], .bfloat16, s);
                }
                try evalAll(&sh_outs);
                const dt_sw = @as(f64, @floatFromInt(nowNs() - t_sw)) / 1_000_000.0;
                if (dt_sw < best_sh_sw) best_sh_sw = dt_sw;
                freeSlice(&sh_outs);
            }
            std.debug.print("  Cold Shared (x40, 120MB) M={d}: 2L_sdn={d:.3}ms ({d:.1} GB/s) | swfus={d:.3}ms ({d:.1} GB/s)\n", .{
                sh_m, best_sh_2l, 120.0 / best_sh_2l, best_sh_sw, 120.0 / best_sh_sw,
            });
        }
    }
}

test "gpu-q4h8: Wave 1 fused kernel A/B parity & benchmark (QWEN4_BENCH_PROFILE)" {
    if (std.c.getenv("QWEN4_BENCH_PROFILE") == null) return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    var w_out = try makeHint8Linear(4001, 2048, 4096, s);
    defer w_out.deinit();
    var w_sdn = try makeHint8Linear(4002, 2048, 512, s);
    defer w_sdn.deinit();
    var w_qkvi = try makeHint8Linear(4003, 9856, 2048, s);
    defer w_qkvi.deinit();
    var w_lm = try makeHint8Linear(4004, 248320, 2048, s);
    defer w_lm.deinit();
    var w_lm_q4 = try tnx.hint8_decode.quantizeHint8ToQ4G64(w_lm.hint8.q, w_lm.hint8.s, s);
    defer w_lm_q4.deinit();
    try evalAll(&[_]mlx.mlx_array{ w_lm_q4.q, w_lm_q4.s });
    var w_qkvz = try makeHint8Linear(4005, 12288, 2048, s);
    defer w_qkvz.deinit();

    // Small-shape parity for gemvHint8Fused, greedyArgmaxHint8, and moeGemvStage1SwigluRot
    {
        var x1 = try makeRandBf16(4100, &[_]c_int{ 1, 512 }, 0.4, s);
        defer own.drop(&x1);
        var y_fus = try tnx.hint8_decode.gemvHint8Fused(x1, w_sdn.hint8.q, w_sdn.hint8.s, .bfloat16, s);
        defer own.drop(&y_fus);
        var x_rot = try tnx.rotateHint8XWithDtype(x1, .float32, s);
        defer own.drop(&x_rot);
        var y_ref = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(x_rot, w_sdn.hint8.q, w_sdn.hint8.s, .bfloat16, 4, s);
        defer own.drop(&y_ref);
        const f_v = try readF32(y_fus, s);
        defer alloc.free(f_v);
        const r_v = try readF32(y_ref, s);
        defer alloc.free(r_v);
        try testing.expect(cosine(f_v, r_v) > 0.9999);
    }

    // Parity for gemvHint8SwigluRotInput (HINT8_STEP == 11, M=1,3,4, K=512, N=2048)
    for ([_]c_int{ 1, 3, 4 }) |mp| {
        var xgu_p = try makeRandBf16(4110 + @as(u64, @intCast(mp)), &[_]c_int{ mp, 1024 }, 0.4, s);
        defer own.drop(&xgu_p);
        var act_rot_ref = try tnx.hint8_moe_fused.swigluRotHint8(xgu_p, .bfloat16, s);
        defer own.drop(&act_rot_ref);
        var y_ref_s = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(act_rot_ref, w_sdn.hint8.q, w_sdn.hint8.s, .bfloat16, 2, s);
        defer own.drop(&y_ref_s);
        var y_fus_s = try tnx.hint8_decode.gemvHint8SwigluRotInput(xgu_p, w_sdn.hint8.q, w_sdn.hint8.s, .bfloat16, s);
        defer own.drop(&y_fus_s);
        const fs_v = try readF32(y_fus_s, s);
        defer alloc.free(fs_v);
        const rs_v = try readF32(y_ref_s, s);
        defer alloc.free(rs_v);
        try testing.expect(cosine(fs_v, rs_v) > 0.9999);
    }

    // LM-head greedyArgmaxHint8 parity (exact top-1 match vs matmul + argmax on non-degenerate spiked row)
    {
        var x_lm1 = try makeRandBf16(4101, &[_]c_int{ 1, 2048 }, 0.3, s);
        defer own.drop(&x_lm1);
        var logits_ref = try h8l.matmul(x_lm1, &w_lm, null, s);
        defer own.drop(&logits_ref);
        var arg_ref_u32 = mlx.mlx_array_new();
        defer own.drop(&arg_ref_u32);
        try mlx.check(mlx.mlx_argmax_axis(&arg_ref_u32, logits_ref, -1, false, s));
        var arg_ref_i32 = mlx.mlx_array_new();
        defer own.drop(&arg_ref_i32);
        try mlx.check(mlx.mlx_astype(&arg_ref_i32, arg_ref_u32, .int32, s));
        var pick_fus = (try h8l.greedyArgmaxHint8(x_lm1, &w_lm, null, s)).?;
        defer own.drop(&pick_fus);
        try evalAll(&[_]mlx.mlx_array{ arg_ref_i32, pick_fus });
        const ref_id = mlx.mlx_array_data_int32(arg_ref_i32).?[0];
        const fus_id = mlx.mlx_array_data_int32(pick_fus).?[0];
        std.debug.print("\n=== WAVE 1 A/B BENCH ===\n  LM argmax M=1 parity: ref_id={d} fus_id={d}\n", .{ ref_id, fus_id });
        // Check logit difference at ref_id vs fus_id (only if bf16/f32 tie-break differs).
        if (ref_id != fus_id) {
            const lf = try readF32(logits_ref, s);
            defer alloc.free(lf);
            const diff = @abs(lf[@intCast(ref_id)] - lf[@intCast(fus_id)]);
            std.debug.print("  LM argmax near-tie diff={d:.6}\n", .{diff});
            try testing.expect(diff < 0.05);
        }
    }

    // Fused vs Unfused 2D GEMV timing across M=1, M=3, M=4
    for ([_]c_int{ 1, 3, 4 }) |m| {
        var x2k = try makeRandBf16(4200 + @as(u64, @intCast(m)), &[_]c_int{ m, 2048 }, 0.3, s);
        defer own.drop(&x2k);
        var x4k = try makeRandBf16(4210 + @as(u64, @intCast(m)), &[_]c_int{ m, 4096 }, 0.3, s);
        defer own.drop(&x4k);
        var x512 = try makeRandBf16(4220 + @as(u64, @intCast(m)), &[_]c_int{ m, 512 }, 0.3, s);
        defer own.drop(&x512);

        const iters: usize = 40;
        var outs: [40]mlx.mlx_array = @splat(.{});
        defer freeSlice(&outs);

        const benchFused = struct {
            fn twoLaunch(x: mlx.mlx_array, lw: *const h8l.LinearWeight, st: mlx.mlx_stream, arr: *[40]mlx.mlx_array, n_it: usize) !f64 {
                const nsg: c_int = if (lw.hint8.rows <= 512) 2 else 4;
                {
                    var xr = try tnx.rotateHint8XWithDtype(x, .float32, st);
                    defer own.drop(&xr);
                    var y = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(xr, lw.hint8.q, lw.hint8.s, .bfloat16, nsg, st);
                    defer own.drop(&y);
                    try evalSync(y);
                }
                const t0 = nowNs();
                for (0..n_it) |i| {
                    var xr = try tnx.rotateHint8XWithDtype(x, .float32, st);
                    defer own.drop(&xr);
                    arr[i] = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(xr, lw.hint8.q, lw.hint8.s, .bfloat16, nsg, st);
                }
                try evalAll(arr[0..n_it]);
                freeSlice(arr);
                return @as(f64, @floatFromInt(nowNs() - t0)) / (@as(f64, @floatFromInt(n_it)) * 1_000_000.0);
            }
            fn oneLaunch(x: mlx.mlx_array, lw: *const h8l.LinearWeight, st: mlx.mlx_stream, arr: *[40]mlx.mlx_array, n_it: usize) !f64 {
                {
                    var y = try tnx.hint8_decode.gemvHint8Fused(x, lw.hint8.q, lw.hint8.s, .bfloat16, st);
                    defer own.drop(&y);
                    try evalSync(y);
                }
                const t0 = nowNs();
                for (0..n_it) |i| {
                    arr[i] = try tnx.hint8_decode.gemvHint8Fused(x, lw.hint8.q, lw.hint8.s, .bfloat16, st);
                }
                try evalAll(arr[0..n_it]);
                freeSlice(arr);
                return @as(f64, @floatFromInt(nowNs() - t0)) / (@as(f64, @floatFromInt(n_it)) * 1_000_000.0);
            }
            fn w8a16Launch(x: mlx.mlx_array, lw: *const h8l.LinearWeight, bn: c_int, ks: c_int, st: mlx.mlx_stream, arr: *[40]mlx.mlx_array, n_it: usize) !f64 {
                {
                    var xr = try tnx.rotateHint8XWithDtype(x, .bfloat16, st);
                    defer own.drop(&xr);
                    var y = try tnx.hint8_w8a16_b256.gemvW8a16B256PreRotatedWithOpts(xr, lw.hint8.q, lw.hint8.s, .bfloat16, bn, ks, st);
                    defer own.drop(&y);
                    try evalSync(y);
                }
                const t0 = nowNs();
                for (0..n_it) |i| {
                    var xr = try tnx.rotateHint8XWithDtype(x, .bfloat16, st);
                    defer own.drop(&xr);
                    arr[i] = try tnx.hint8_w8a16_b256.gemvW8a16B256PreRotatedWithOpts(xr, lw.hint8.q, lw.hint8.s, .bfloat16, bn, ks, st);
                }
                try evalAll(arr[0..n_it]);
                freeSlice(arr);
                return @as(f64, @floatFromInt(nowNs() - t0)) / (@as(f64, @floatFromInt(n_it)) * 1_000_000.0);
            }
        };

        const out_2l = try benchFused.twoLaunch(x4k, &w_out, s, &outs, iters);
        const out_1l = try benchFused.oneLaunch(x4k, &w_out, s, &outs, iters);
        const out_w32 = try benchFused.w8a16Launch(x4k, &w_out, 32, 4, s, &outs, iters);
        const out_w64 = try benchFused.w8a16Launch(x4k, &w_out, 64, 2, s, &outs, iters);
        const sdn_2l = try benchFused.twoLaunch(x512, &w_sdn, s, &outs, iters);
        const sdn_1l = try benchFused.oneLaunch(x512, &w_sdn, s, &outs, iters);
        const sdn_w32 = try benchFused.w8a16Launch(x512, &w_sdn, 32, 4, s, &outs, iters);
        var x1k = try makeRandBf16(4225 + @as(u64, @intCast(m)), &[_]c_int{ m, 1024 }, 0.4, s);
        defer own.drop(&x1k);
        {
            var yw = try tnx.hint8_decode.gemvHint8SwigluRotInput(x1k, w_sdn.hint8.q, w_sdn.hint8.s, .bfloat16, s);
            defer own.drop(&yw);
            try evalSync(yw);
        }
        const tsdn_f0 = nowNs();
        for (0..iters) |i| {
            outs[i] = try tnx.hint8_decode.gemvHint8SwigluRotInput(x1k, w_sdn.hint8.q, w_sdn.hint8.s, .bfloat16, s);
        }
        try evalAll(outs[0..iters]);
        freeSlice(&outs);
        const sdn_fus = @as(f64, @floatFromInt(nowNs() - tsdn_f0)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

        const sdn_w64 = try benchFused.w8a16Launch(x512, &w_sdn, 64, 2, s, &outs, iters);
        const qkv_2l = try benchFused.twoLaunch(x2k, &w_qkvi, s, &outs, iters);
        const qkv_1l = try benchFused.oneLaunch(x2k, &w_qkvi, s, &outs, iters);
        const qkv_w32 = try benchFused.w8a16Launch(x2k, &w_qkvi, 32, 4, s, &outs, iters);
        const qkv_w64 = try benchFused.w8a16Launch(x2k, &w_qkvi, 64, 2, s, &outs, iters);
        const qz_2l = try benchFused.twoLaunch(x2k, &w_qkvz, s, &outs, iters);
        const qz_w32 = try benchFused.w8a16Launch(x2k, &w_qkvz, 32, 4, s, &outs, iters);
        const qz_w64 = try benchFused.w8a16Launch(x2k, &w_qkvz, 64, 2, s, &outs, iters);

        // LM head matmul+argmax vs gemvHint8BlockArgmax vs gemvQ4G64BlockArgmax
        const lm_it: usize = 16;
        {
            var y = try h8l.matmul(x2k, &w_lm, null, s);
            defer own.drop(&y);
            var a = mlx.mlx_array_new();
            defer own.drop(&a);
            try mlx.check(mlx.mlx_argmax_axis(&a, y, -1, false, s));
            var p = (try h8l.greedyArgmaxHint8(x2k, &w_lm, null, s)).?;
            defer own.drop(&p);
            var pq4 = (try h8l.greedyArgmaxQ4G64(x2k, &w_lm_q4, 248320, null, s)).?;
            defer own.drop(&pq4);
            try evalAll(&[_]mlx.mlx_array{ a, p, pq4 });
        }
        const tlm0 = nowNs();
        for (0..lm_it) |i| {
            var y = try h8l.matmul(x2k, &w_lm, null, s);
            defer own.drop(&y);
            var a = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_argmax_axis(&a, y, -1, false, s));
            outs[i] = a;
        }
        try evalAll(outs[0..lm_it]);
        freeSlice(&outs);
        const ms_lm_2l = @as(f64, @floatFromInt(nowNs() - tlm0)) / (@as(f64, @floatFromInt(lm_it)) * 1_000_000.0);

        const tlm1 = nowNs();
        for (0..lm_it) |i| {
            outs[i] = (try h8l.greedyArgmaxHint8(x2k, &w_lm, null, s)).?;
        }
        try evalAll(outs[0..lm_it]);
        freeSlice(&outs);
        const ms_lm_blk = @as(f64, @floatFromInt(nowNs() - tlm1)) / (@as(f64, @floatFromInt(lm_it)) * 1_000_000.0);

        const tlm2 = nowNs();
        for (0..lm_it) |i| {
            outs[i] = (try h8l.greedyArgmaxQ4G64(x2k, &w_lm_q4, 248320, null, s)).?;
        }
        try evalAll(outs[0..lm_it]);
        freeSlice(&outs);
        const ms_lm_q4 = @as(f64, @floatFromInt(nowNs() - tlm2)) / (@as(f64, @floatFromInt(lm_it)) * 1_000_000.0);

        std.debug.print(
            \\  M={d}: out[2048,4096] 2L={d:.3} 1L={d:.3} w32={d:.3} w64={d:.3} | sdn[2048,512] 2L={d:.3} 1L={d:.3} swfus={d:.3} w32={d:.3} w64={d:.3} | qkvi[9856,2048] 2L={d:.3} 1L={d:.3} w32={d:.3} w64={d:.3} | qkvz[12288,2048] 2L={d:.3} w32={d:.3} w64={d:.3} | lm mm={d:.3} blk={d:.3} q4={d:.3}
            \\
        , .{ m, out_2l, out_1l, out_w32, out_w64, sdn_2l, sdn_1l, sdn_fus, sdn_w32, sdn_w64, qkv_2l, qkv_1l, qkv_w32, qkv_w64, qz_2l, qz_w32, qz_w64, ms_lm_2l, ms_lm_blk, ms_lm_q4 });
    }

    // MoE Stage1+SwiGLU+Rot parity & A/B timing (M=1, M=4, E=256, topk=8, I=512, K=2048)
    {
        const e: c_int = 256;
        const topk: c_int = 8;
        const inter: c_int = 512;
        const k_dim: c_int = 2048;
        const fmt_k = tnx.hint8Format(@intCast(k_dim)).?;
        var gu_raw = try makeRandBf16(4301, &[_]c_int{ e * 2 * inter, k_dim }, 0.2, s);
        defer own.drop(&gu_raw);
        var qgu = try tnx.quantizeI8(gu_raw, fmt_k, .w, s);
        defer qgu.deinit();
        var gu_q3 = mlx.mlx_array_new();
        defer own.drop(&gu_q3);
        try mlx.check(mlx.mlx_reshape(&gu_q3, qgu.q, &[_]c_int{ e, 2 * inter, k_dim }, 3, s));
        var gu_s3t = mlx.mlx_array_new();
        defer own.drop(&gu_s3t);
        try mlx.check(mlx.mlx_transpose(&gu_s3t, qgu.s, s));
        var gu_s3c = mlx.mlx_array_new();
        defer own.drop(&gu_s3c);
        try mlx.check(mlx.mlx_contiguous(&gu_s3c, gu_s3t, true, s));
        var gu_s3 = mlx.mlx_array_new();
        defer own.drop(&gu_s3);
        try mlx.check(mlx.mlx_reshape(&gu_s3, gu_s3c, &[_]c_int{ e, 2 * inter, @divExact(k_dim, 256) }, 3, s));
        try evalAll(&[_]mlx.mlx_array{ gu_q3, gu_s3 });

        for ([_]c_int{ 1, 4 }) |m| {
            const total_pairs = m * topk;
            var x = try makeRandBf16(4400 + @as(u64, @intCast(m)), &[_]c_int{ m, k_dim }, 0.4, s);
            defer own.drop(&x);
            var x_rot = try tnx.rotateHint8XWithDtype(x, .float32, s);
            defer own.drop(&x_rot);
            const ibuf = try alloc.alloc(u32, @intCast(total_pairs));
            defer alloc.free(ibuf);
            for (0..@intCast(total_pairs)) |idx| ibuf[idx] = @intCast((idx * 29) % 256);
            var inds = mlx.mlx_array_new_data(ibuf.ptr, &[_]c_int{total_pairs}, 1, .uint32);
            defer own.drop(&inds);
            try evalAll(&[_]mlx.mlx_array{ x_rot, inds });

            var y1_u = try tnx.hint8_moe.moeGemvB256(x_rot, gu_q3, gu_s3, inds, total_pairs, inter * 2, k_dim, topk, true, .bfloat16, s);
            defer own.drop(&y1_u);
            var ar_u = try tnx.hint8_moe_fused.swigluRotHint8(y1_u, .float32, s);
            defer own.drop(&ar_u);
            var ar_f = try tnx.hint8_moe_fused.moeGemvStage1SwigluRotWithDtype(x_rot, gu_q3, gu_s3, inds, m, k_dim, inter, topk, .float32, s);
            defer own.drop(&ar_f);
            const vu = try readF32(ar_u, s);
            defer alloc.free(vu);
            const vf = try readF32(ar_f, s);
            defer alloc.free(vf);
            const cos_m = cosine(vf, vu);
            try testing.expect(cos_m > 0.9999);

            var arr: [40]mlx.mlx_array = @splat(.{});
            defer freeSlice(&arr);
            const iters: usize = 40;
            const tu0 = nowNs();
            for (0..iters) |i| {
                var y1 = try tnx.hint8_moe.moeGemvB256(x_rot, gu_q3, gu_s3, inds, total_pairs, inter * 2, k_dim, topk, true, .bfloat16, s);
                defer own.drop(&y1);
                arr[i] = try tnx.hint8_moe_fused.swigluRotHint8(y1, .float32, s);
            }
            try evalAll(arr[0..iters]);
            freeSlice(&arr);
            const ms_u = @as(f64, @floatFromInt(nowNs() - tu0)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

            const tf0 = nowNs();
            for (0..iters) |i| {
                arr[i] = try tnx.hint8_moe_fused.moeGemvStage1SwigluRotWithDtype(x_rot, gu_q3, gu_s3, inds, m, k_dim, inter, topk, .float32, s);
            }
            try evalAll(arr[0..iters]);
            freeSlice(&arr);
            const ms_f = @as(f64, @floatFromInt(nowNs() - tf0)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

            std.debug.print("  MoE S1+SwiGLU+Rot M={d}: cos={d:.6} unfused(2L)={d:.3}ms fused(1L)={d:.3}ms\n", .{ m, cos_m, ms_u, ms_f });
        }
    }
}

test "gpu-q4h8: real-shape S=8192 prefill component breakdown (QWEN4_BENCH_PROFILE)" {
    if (std.c.getenv("QWEN4_BENCH_PROFILE") == null) return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;
    const c: cfg_mod.Config = .{};
    const m: c_int = 8192;
    const iters: usize = 3;

    // 1. 2D weights (HINT8 & BF16 comparison for router & ab)
    var w_qkvz = try makeHint8Linear(5001, 12288, 2048, s);
    defer w_qkvz.deinit();
    var w_out = try makeHint8Linear(5002, 2048, 4096, s);
    defer w_out.deinit();
    var w_qkvi = try makeHint8Linear(5003, 9856, 2048, s);
    defer w_qkvi.deinit();
    var w_sgu = try makeHint8Linear(5004, 1024, 2048, s);
    defer w_sgu.deinit();
    var w_sdn = try makeHint8Linear(5005, 2048, 512, s);
    defer w_sdn.deinit();
    var w_rtr_h8 = try makeHint8Linear(5006, 256, 2048, s);
    defer w_rtr_h8.deinit();
    var w_ab_h8 = try makeHint8Linear(5007, 64, 2048, s);
    defer w_ab_h8.deinit();
    var w_rtr_bf_t = try makeRandBf16(5008, &[_]c_int{ 2048, 256 }, 0.2, s);
    defer own.drop(&w_rtr_bf_t);
    var w_ab_bf_t = try makeRandBf16(5009, &[_]c_int{ 2048, 64 }, 0.2, s);
    defer own.drop(&w_ab_bf_t);
    const w_rtr_bf: h8l.LinearWeight = .{ .bf16 = w_rtr_bf_t };
    const w_ab_bf: h8l.LinearWeight = .{ .bf16 = w_ab_bf_t };

    var x_2k = try makeRandBf16(5010, &[_]c_int{ 1, m, 2048 }, 0.3, s);
    defer own.drop(&x_2k);
    var x_2k_2d = try makeRandBf16(5011, &[_]c_int{ m, 2048 }, 0.3, s);
    defer own.drop(&x_2k_2d);
    var x_4k = try makeRandBf16(5012, &[_]c_int{ 1, m, 4096 }, 0.3, s);
    defer own.drop(&x_4k);
    var x_512 = try makeRandBf16(5013, &[_]c_int{ m, 512 }, 0.3, s);
    defer own.drop(&x_512);
    var x_sgu_out = try makeRandBf16(5014, &[_]c_int{ m, 1024 }, 0.3, s);
    defer own.drop(&x_sgu_out);

    const fmt_2k = tnx.hint8Format(2048).?;
    const fmt_512 = tnx.hint8Format(512).?;
    var qx_2k = try tnx.quantizeI8(x_2k_2d, fmt_2k, .x, s);
    defer qx_2k.deinit();
    try evalAll(&[_]mlx.mlx_array{ qx_2k.q, qx_2k.s });

    const ms_qkvz = try benchLinear2d(x_2k, &w_qkvz, s, 1, iters);
    const ms_out = try benchLinear2d(x_4k, &w_out, s, 1, iters);
    const ms_qkvi = try benchLinear2d(x_2k, &w_qkvi, s, 1, iters);
    const ms_sgu = try benchLinear2d(x_2k_2d, &w_sgu, s, 1, iters);
    const ms_sdn = try benchLinear2d(x_512, &w_sdn, s, 1, iters);
    const ms_rtr_bf = try benchLinear2d(x_2k_2d, &w_rtr_bf, s, 1, iters);
    const ms_ab_bf = try benchLinear2d(x_2k_2d, &w_ab_bf, s, 1, iters);

    var arr: [8]mlx.mlx_array = @splat(.{});
    defer freeSlice(&arr);

    // Pre-quantized NAX INT8 reuse (router & ab reusing qx_2k, and shared fused swigluQuantHint8+gemmI8Block)
    const cfg_rtr = tnx.blockConfigFor(fmt_2k, m, 256, 2048).?;
    const cfg_ab = tnx.blockConfigFor(fmt_2k, m, 64, 2048).?;
    const cfg_sdn = tnx.blockConfigFor(fmt_512, m, 2048, 512).?;
    {
        var y0 = try tnx.gemmI8Block(qx_2k.q, w_rtr_h8.hint8.q, qx_2k.s, w_rtr_h8.hint8.s, cfg_rtr, .bfloat16, s);
        var y1 = try tnx.gemmI8Block(qx_2k.q, w_ab_h8.hint8.q, qx_2k.s, w_ab_h8.hint8.s, cfg_ab, .bfloat16, s);
        var qsa_t = try tnx.hint8_moe_fused.swigluQuantHint8(x_sgu_out, fmt_512, s);
        defer qsa_t.deinit();
        var y2 = try tnx.gemmI8Block(qsa_t.q, w_sdn.hint8.q, qsa_t.s, w_sdn.hint8.s, cfg_sdn, .bfloat16, s);
        defer {
            own.drop(&y0);
            own.drop(&y1);
            own.drop(&y2);
        }
        try evalAll(&[_]mlx.mlx_array{ y0, y1, y2 });
    }
    const tr_h8 = nowNs();
    for (0..iters) |i| arr[i] = try tnx.gemmI8Block(qx_2k.q, w_rtr_h8.hint8.q, qx_2k.s, w_rtr_h8.hint8.s, cfg_rtr, .bfloat16, s);
    try evalAll(arr[0..iters]);
    freeSlice(&arr);
    const ms_rtr_h8_reuse = @as(f64, @floatFromInt(nowNs() - tr_h8)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

    const tab_h8 = nowNs();
    for (0..iters) |i| arr[i] = try tnx.gemmI8Block(qx_2k.q, w_ab_h8.hint8.q, qx_2k.s, w_ab_h8.hint8.s, cfg_ab, .bfloat16, s);
    try evalAll(arr[0..iters]);
    freeSlice(&arr);
    const ms_ab_h8_reuse = @as(f64, @floatFromInt(nowNs() - tab_h8)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

    const tsdn_fus = nowNs();
    for (0..iters) |i| {
        var qs_t = try tnx.hint8_moe_fused.swigluQuantHint8(x_sgu_out, fmt_512, s);
        defer qs_t.deinit();
        arr[i] = try tnx.gemmI8Block(qs_t.q, w_sdn.hint8.q, qs_t.s, w_sdn.hint8.s, cfg_sdn, .bfloat16, s);
    }
    try evalAll(arr[0..iters]);
    freeSlice(&arr);
    const ms_sdn_swq_gemm = @as(f64, @floatFromInt(nowNs() - tsdn_fus)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

    const tqx = nowNs();
    for (0..iters) |i| {
        var qx_t = try tnx.quantizeI8(x_2k_2d, fmt_2k, .x, s);
        own.drop(&qx_t.s);
        arr[i] = qx_t.q;
    }
    try evalAll(arr[0..iters]);
    freeSlice(&arr);
    const ms_quant_2k = @as(f64, @floatFromInt(nowNs() - tqx)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

    // 2. HC prefill S=8192 total + breakdown
    var norm_w = try makeRandBf16(5100, &[_]c_int{ 4, 2048 }, 0.5, s);
    defer own.drop(&norm_w);
    const dn_w = try makeHint8Linear(5101, 256, 8192, s);
    const up_w = try makeHint8Linear(5102, 8192, 256, s);
    var inj_raw = try makeRandBf16(5103, &[_]c_int{ 4, 8192 }, 0.05, s);
    defer own.drop(&inj_raw);
    var inj_t = mlx.mlx_array_new();
    defer own.drop(&inj_t);
    try mlx.check(mlx.mlx_transpose(&inj_t, inj_raw, s));
    var inj_c = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_contiguous(&inj_c, inj_t, true, s));
    own.drop(&inj_t);
    try evalSync(inj_c);
    var hcw = hc.HcWeights{ .norm_w = norm_w, .down = dn_w, .up = up_w, .inject = .{ .bf16 = inj_c } };
    defer {
        hcw.down.deinit();
        hcw.up.deinit();
        if (hcw.inject) |*ij| ij.deinit();
    }
    var ones_h = try makeRandBf16(5104, &[_]c_int{2048}, 1.0, s);
    defer own.drop(&ones_h);
    var h_s = try makeRandBf16(5105, &[_]c_int{ 1, m, 8192 }, 0.3, s);
    defer own.drop(&h_s);
    var blk_out = try makeRandBf16(5106, &[_]c_int{ 1, m, 2048 }, 0.3, s);
    defer own.drop(&blk_out);

    {
        var h_c = try cmm.cloneArr(h_s);
        defer own.drop(&h_c);
        var pend: ?hc.HcPending = null;
        defer if (pend) |*p| p.deinit();
        var rd = try hc.hcReadPending(&c, &h_c, &hcw, ones_h, 1, m, &pend, s);
        defer rd.deinit();
        try hc.hcWriteOrDefer(&c, &h_c, blk_out, rd.inj, 1, m, &hcw, &pend, s);
        var rd2 = try hc.hcReadPending(&c, &h_c, &hcw, ones_h, 1, m, &pend, s);
        defer rd2.deinit();
        try hc.hcFlush(&c, &h_c, 1, m, &pend, s);
        try evalAll(&[_]mlx.mlx_array{ rd2.mixed, h_c });
    }
    const thc0 = nowNs();
    var h_cur = try cmm.cloneArr(h_s);
    defer own.drop(&h_cur);
    for (0..iters) |i| {
        var pend: ?hc.HcPending = null;
        defer if (pend) |*p| p.deinit();
        var rd = try hc.hcReadPending(&c, &h_cur, &hcw, ones_h, 1, m, &pend, s);
        try hc.hcWriteOrDefer(&c, &h_cur, blk_out, rd.inj, 1, m, &hcw, &pend, s);
        own.drop(&rd.mixed);
        own.drop(&rd.inj);
        var rd2 = try hc.hcReadPending(&c, &h_cur, &hcw, ones_h, 1, m, &pend, s);
        try hc.hcFlush(&c, &h_cur, 1, m, &pend, s);
        own.drop(&rd2.inj);
        arr[i] = rd2.mixed;
        arr[iters + i] = h_cur;
        h_cur = try cmm.cloneArr(h_cur);
    }
    try evalAll(arr[0 .. iters * 2]);
    freeSlice(&arr);
    const ms_hc = (@as(f64, @floatFromInt(nowNs() - thc0)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0)) / 2.0;

    // HC sub-step split
    var eps_hc = mlx.mlx_array_new_float(c.rms_norm_eps);
    defer own.drop(&eps_hc);
    var pend_init: kit.blocks.hc.hc_prefill.Pending = .{ .out = blk_out, .inj = try makeRandBf16(5107, &[_]c_int{ 1, m, 4, 1 }, 0.5, s) };
    defer own.drop(&pend_init.inj);
    const n_hc = (try kit.blocks.hc.hc_prefill.norm(s, h_s, norm_w, inj_c, eps_hc, 1, m, pend_init)).?;
    defer n_hc.deinit();
    var n_hc_flat = mlx.mlx_array_new();
    defer own.drop(&n_hc_flat);
    try mlx.check(mlx.mlx_reshape(&n_hc_flat, n_hc.normalized, &[_]c_int{ m, 8192 }, 2, s));
    var dn_hc = try h8l.matmul(n_hc_flat, &hcw.down, null, s);
    defer own.drop(&dn_hc);
    var act_hc = try cmm.silu(dn_hc, s);
    defer own.drop(&act_hc);
    var up_hc = try h8l.matmul(act_hc, &hcw.up, null, s);
    defer own.drop(&up_hc);
    try evalAll(&[_]mlx.mlx_array{ n_hc.stream, n_hc.normalized, dn_hc, up_hc });

    const thcn = nowNs();
    for (0..iters) |i| {
        var nr = (try kit.blocks.hc.hc_prefill.norm(s, h_s, norm_w, inj_c, eps_hc, 1, m, pend_init)).?;
        own.drop(&nr.stream);
        own.drop(&nr.raw_inject);
        arr[i] = nr.normalized;
    }
    try evalAll(arr[0..iters]);
    freeSlice(&arr);
    const ms_hc_norm = @as(f64, @floatFromInt(nowNs() - thcn)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

    const ms_hc_down = try benchLinear2d(n_hc_flat, &hcw.down, s, 1, iters);
    const ms_hc_up = try benchLinear2d(act_hc, &hcw.up, s, 1, iters);
    var up4_hc = mlx.mlx_array_new();
    defer own.drop(&up4_hc);
    try mlx.check(mlx.mlx_reshape(&up4_hc, up_hc, &[_]c_int{ 1, m, 4, 2048 }, 4, s));
    const thcm = nowNs();
    for (0..iters) |i| arr[i] = (try kit.blocks.hc.hc_prefill.mix(s, up4_hc, n_hc.normalized, 1, m)).?;
    try evalAll(arr[0..iters]);
    freeSlice(&arr);
    const ms_hc_mix = @as(f64, @floatFromInt(nowNs() - thcm)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

    // Fused HC prefill substep breakdown (HC_MODE 4 w/ inj + gemmI8Block + HC_MODE 5 + gemmI8 + HC_MODE 6 up_mix)
    const blk_hc_dn = tnx.blockConfigFor(hcw.down.hint8.fmt, m, 256, 8192).?;
    var inj_w_mat = mlx.mlx_array_new();
    defer own.drop(&inj_w_mat);
    try mlx.check(mlx.mlx_array_set(&inj_w_mat, hcw.inject.?.bf16));
    {
        var nq0 = try tnx.qwen4.hc.hcNormQuantPrefill(h_s, norm_w, inj_w_mat, blk_out, inj_c, 4, 2048, m, c.rms_norm_eps, s);
        defer nq0.deinit();
        var dn0 = try tnx.gemmI8Block(nq0.xq, hcw.down.hint8.q, nq0.xs, hcw.down.hint8.s, blk_hc_dn, .bfloat16, s);
        defer own.drop(&dn0);
        var sq0 = try tnx.qwen4.hc.hcSiluQuantRf(dn0, m, s);
        defer sq0.deinit();
        var up0 = try tnx.gemmI8(sq0.act_q, sq0.act_s, hcw.up.hint8.q, hcw.up.hint8.s, .bfloat16, s);
        defer own.drop(&up0);
        var upm0 = try tnx.qwen4.hc.hcUpMixPrefill(sq0.act_q, sq0.act_s, hcw.up.hint8.q, hcw.up.hint8.s, nq0.n4, 4, 2048, m, s);
        defer own.drop(&upm0);
        try evalAll(&[_]mlx.mlx_array{ nq0.h_next, nq0.n4, nq0.xq, nq0.xs, nq0.inj, dn0, sq0.act_q, up0, upm0 });
    }
    const thf1 = nowNs();
    for (0..iters) |i| {
        var nq0 = try tnx.qwen4.hc.hcNormQuantPrefill(h_s, norm_w, inj_w_mat, blk_out, inj_c, 4, 2048, m, c.rms_norm_eps, s);
        own.drop(&nq0.h_next);
        own.drop(&nq0.n4);
        own.drop(&nq0.xs);
        own.drop(&nq0.inj);
        arr[i] = nq0.xq;
    }
    try evalAll(arr[0..iters]);
    freeSlice(&arr);
    const ms_hcf_nq = @as(f64, @floatFromInt(nowNs() - thf1)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

    var nq_ref = try tnx.qwen4.hc.hcNormQuantPrefill(h_s, norm_w, inj_w_mat, blk_out, inj_c, 4, 2048, m, c.rms_norm_eps, s);
    defer nq_ref.deinit();
    try evalAll(&[_]mlx.mlx_array{ nq_ref.xq, nq_ref.xs });
    const thf2 = nowNs();
    for (0..iters) |i| arr[i] = try tnx.gemmI8Block(nq_ref.xq, hcw.down.hint8.q, nq_ref.xs, hcw.down.hint8.s, blk_hc_dn, .bfloat16, s);
    try evalAll(arr[0..iters]);
    freeSlice(&arr);
    const ms_hcf_dn = @as(f64, @floatFromInt(nowNs() - thf2)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

    const thf3 = nowNs();
    for (0..iters) |i| {
        var sq0 = try tnx.qwen4.hc.hcSiluQuantRf(dn_hc, m, s);
        own.drop(&sq0.act_s);
        arr[i] = sq0.act_q;
    }
    try evalAll(arr[0..iters]);
    freeSlice(&arr);
    const ms_hcf_sq = @as(f64, @floatFromInt(nowNs() - thf3)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

    var sq_ref = try tnx.qwen4.hc.hcSiluQuantRf(dn_hc, m, s);
    defer sq_ref.deinit();
    try evalAll(&[_]mlx.mlx_array{ sq_ref.act_q, sq_ref.act_s });
    const thf4 = nowNs();
    for (0..iters) |i| arr[i] = try tnx.gemmI8(sq_ref.act_q, sq_ref.act_s, hcw.up.hint8.q, hcw.up.hint8.s, .bfloat16, s);
    try evalAll(arr[0..iters]);
    freeSlice(&arr);
    const ms_hcf_up = @as(f64, @floatFromInt(nowNs() - thf4)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

    const thf4m = nowNs();
    for (0..iters) |i| arr[i] = try tnx.qwen4.hc.hcUpMixPrefill(sq_ref.act_q, sq_ref.act_s, hcw.up.hint8.q, hcw.up.hint8.s, nq_ref.n4, 4, 2048, m, s);
    try evalAll(arr[0..iters]);
    freeSlice(&arr);
    const ms_hcf_upm = @as(f64, @floatFromInt(nowNs() - thf4m)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

    const thf5 = nowNs();
    for (0..iters) |i| {
        var r0 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_matmul(&r0, n_hc_flat, inj_w_mat, s));
        arr[i] = r0;
    }
    try evalAll(arr[0..iters]);
    freeSlice(&arr);
    const ms_hcf_inj = @as(f64, @floatFromInt(nowNs() - thf5)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

    // 3. GDN core (x30) using production prefill route (pipelined/blocked)
    const g: kit.blocks.gdn.decode.Geometry = .{ .hk = 16, .hv = 32, .dk = 128, .dv = 128 };
    const conv_dim = g.hk * g.dk * 2 + g.hv * g.dv;
    var conv_w = try makeRandBf16(5201, &[_]c_int{ conv_dim, 4, 1 }, 0.2, s);
    defer own.drop(&conv_w);
    var conv_st = try makeRandBf16(5202, &[_]c_int{ 1, 3, conv_dim }, 0.2, s);
    defer own.drop(&conv_st);
    var ssm_st = try makeRandBf16(5203, &[_]c_int{ 1, g.hv, g.dv, g.dk }, 0.1, s);
    defer own.drop(&ssm_st);
    var a_log = try makeRandBf16(5204, &[_]c_int{g.hv}, 0.2, s);
    defer own.drop(&a_log);
    var dt_bias = try makeRandBf16(5205, &[_]c_int{g.hv}, 0.2, s);
    defer own.drop(&dt_bias);
    var gdn_norm_w = try makeRandBf16(5206, &[_]c_int{g.dv}, 0.5, s);
    defer own.drop(&gdn_norm_w);
    var gsc: gdn.GdnScratch = .{};
    defer gsc.deinit();
    try gdn.ensureScratch(&c, &gsc, s);
    var qkv_g = try makeRandBf16(5207, &[_]c_int{ 1, m, conv_dim }, 0.25, s);
    defer own.drop(&qkv_g);
    var z_g = try makeRandBf16(5208, &[_]c_int{ 1, m, 4096 }, 0.25, s);
    defer own.drop(&z_g);
    var a_g = try makeRandBf16(5209, &[_]c_int{ 1, m, g.hv }, 0.2, s);
    defer own.drop(&a_g);
    var b_g = try makeRandBf16(5210, &[_]c_int{ 1, m, g.hv }, 0.2, s);
    defer own.drop(&b_g);

    const gk_mod = kit.blocks.gdn.kernels;
    const blocked_tb: ?u32 = if (gk_mod.gdnBlockedEnabled() and gk_mod.gdnBlockedEligible(m, g.dk, g.dv, g.hk, g.hv))
        gk_mod.gdnBlockTFor(gk_mod.GDN_BLOCK_T, g.dk, 2)
    else
        null;
    const route: gk_mod.GdnRoute = if (blocked_tb == null) .stock else if (gk_mod.gdnPipelinedEnabled("qwen4_exp")) .pipelined else .blocked;
    const gk = try gk_mod.gdnRouteKernel(route, blocked_tb orelse 0, false);
    var T_sc = mlx.mlx_array_new_int(m);
    defer own.drop(&T_sc);
    const kcfg_gdn = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(kcfg_gdn);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg_gdn, &[_]c_int{ 1, m, g.hv, g.dv }, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg_gdn, &[_]c_int{ 1, g.hv, g.dv, g.dk }, 4, .bfloat16));
    try gk_mod.gdnSetGrid(kcfg_gdn, route, g.dv, g.hv, 1);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg_gdn, "InT", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg_gdn, "StT", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg_gdn, "OutT", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg_gdn, "Dk", g.dk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg_gdn, "Dv", g.dv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg_gdn, "Hk", g.hk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg_gdn, "Hv", g.hv));
    {
        var p = (try kit.blocks.gdn.decode_fused.gdnPreworkFused(s, .{
            .qkv = qkv_g,
            .qkv_off = 0,
            .qkv_stride = conv_dim,
            .b = b_g,
            .b_off = 0,
            .b_stride = g.hv,
            .a = a_g,
            .a_off = 0,
            .a_stride = g.hv,
            .A_log = a_log,
            .dt_bias = dt_bias,
            .conv_state = conv_st,
            .conv_w = conv_w,
            .q_scale = gsc.q_scale.get(),
            .k_scale = gsc.k_scale.get(),
            .qk_eps = c.rms_norm_eps,
            .hk = g.hk,
            .hv = g.hv,
            .dk = g.dk,
            .dv = g.dv,
            .seq = m,
            .batch = 1,
            .gate = true,
            .g_dtype = .bfloat16,
        })).?;
        defer {
            own.drop(&p.q);
            own.drop(&p.k);
            own.drop(&p.v);
            own.drop(&p.conv_state);
            own.drop(&p.g);
            own.drop(&p.beta);
        }
        const ins = [_]mlx.mlx_array{ p.q, p.k, p.v, p.g, p.beta, ssm_st, T_sc };
        const ivec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(ivec);
        var ovec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ovec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ovec, gk, ivec, kcfg_gdn, s));
        var y_g = mlx.mlx_array_new();
        defer own.drop(&y_g);
        try mlx.check(mlx.mlx_vector_array_get(&y_g, ovec, 0));
        var ng = (try kit.blocks.gdn.decode_fused.gdnNormGateFused(s, y_g, z_g, 0, 4096, gdn_norm_w, gsc.eps_arr.get(), false, g.hv, g.dv, 1, m)).?;
        defer own.drop(&ng);
        try evalSync(ng);
    }
    const tg0 = nowNs();
    for (0..iters) |i| {
        var p = (try kit.blocks.gdn.decode_fused.gdnPreworkFused(s, .{
            .qkv = qkv_g,
            .qkv_off = 0,
            .qkv_stride = conv_dim,
            .b = b_g,
            .b_off = 0,
            .b_stride = g.hv,
            .a = a_g,
            .a_off = 0,
            .a_stride = g.hv,
            .A_log = a_log,
            .dt_bias = dt_bias,
            .conv_state = conv_st,
            .conv_w = conv_w,
            .q_scale = gsc.q_scale.get(),
            .k_scale = gsc.k_scale.get(),
            .qk_eps = c.rms_norm_eps,
            .hk = g.hk,
            .hv = g.hv,
            .dk = g.dk,
            .dv = g.dv,
            .seq = m,
            .batch = 1,
            .gate = true,
            .g_dtype = .bfloat16,
        })).?;
        defer {
            own.drop(&p.q);
            own.drop(&p.k);
            own.drop(&p.v);
            own.drop(&p.conv_state);
            own.drop(&p.g);
            own.drop(&p.beta);
        }
        const ins = [_]mlx.mlx_array{ p.q, p.k, p.v, p.g, p.beta, ssm_st, T_sc };
        const ivec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(ivec);
        var ovec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ovec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ovec, gk, ivec, kcfg_gdn, s));
        var y_g = mlx.mlx_array_new();
        defer own.drop(&y_g);
        try mlx.check(mlx.mlx_vector_array_get(&y_g, ovec, 0));
        arr[i] = (try kit.blocks.gdn.decode_fused.gdnNormGateFused(s, y_g, z_g, 0, 4096, gdn_norm_w, gsc.eps_arr.get(), false, g.hv, g.dv, 1, m)).?;
    }
    try evalAll(arr[0..iters]);
    freeSlice(&arr);
    const ms_gdn = @as(f64, @floatFromInt(nowNs() - tg0)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

    // Compare against .pipelined route (if supported)
    const gk_pipe = try gk_mod.gdnRouteKernel(.pipelined, 0, false);
    const kcfg_pipe = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(kcfg_pipe);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg_pipe, &[_]c_int{ 1, m, g.hv, g.dv }, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg_pipe, &[_]c_int{ 1, g.hv, g.dv, g.dk }, 4, .bfloat16));
    try gk_mod.gdnSetGrid(kcfg_pipe, .pipelined, g.dv, g.hv, 1);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg_pipe, "InT", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg_pipe, "StT", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg_pipe, "OutT", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg_pipe, "Dk", g.dk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg_pipe, "Dv", g.dv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg_pipe, "Hk", g.hk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg_pipe, "Hv", g.hv));
    {
        var p = (try kit.blocks.gdn.decode_fused.gdnPreworkFused(s, .{
            .qkv = qkv_g,
            .qkv_off = 0,
            .qkv_stride = conv_dim,
            .b = b_g,
            .b_off = 0,
            .b_stride = g.hv,
            .a = a_g,
            .a_off = 0,
            .a_stride = g.hv,
            .A_log = a_log,
            .dt_bias = dt_bias,
            .conv_state = conv_st,
            .conv_w = conv_w,
            .q_scale = gsc.q_scale.get(),
            .k_scale = gsc.k_scale.get(),
            .qk_eps = c.rms_norm_eps,
            .hk = g.hk,
            .hv = g.hv,
            .dk = g.dk,
            .dv = g.dv,
            .seq = m,
            .batch = 1,
            .gate = true,
            .g_dtype = .bfloat16,
        })).?;
        defer {
            own.drop(&p.q);
            own.drop(&p.k);
            own.drop(&p.v);
            own.drop(&p.conv_state);
            own.drop(&p.g);
            own.drop(&p.beta);
        }
        const ins = [_]mlx.mlx_array{ p.q, p.k, p.v, p.g, p.beta, ssm_st, T_sc };
        const ivec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(ivec);
        var ovec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ovec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ovec, gk_pipe, ivec, kcfg_pipe, s));
        var y_g = mlx.mlx_array_new();
        defer own.drop(&y_g);
        try mlx.check(mlx.mlx_vector_array_get(&y_g, ovec, 0));
        var ng = (try kit.blocks.gdn.decode_fused.gdnNormGateFused(s, y_g, z_g, 0, 4096, gdn_norm_w, gsc.eps_arr.get(), false, g.hv, g.dv, 1, m)).?;
        defer own.drop(&ng);
        try evalSync(ng);
    }
    const tgp0 = nowNs();
    for (0..iters) |i| {
        var p = (try kit.blocks.gdn.decode_fused.gdnPreworkFused(s, .{
            .qkv = qkv_g,
            .qkv_off = 0,
            .qkv_stride = conv_dim,
            .b = b_g,
            .b_off = 0,
            .b_stride = g.hv,
            .a = a_g,
            .a_off = 0,
            .a_stride = g.hv,
            .A_log = a_log,
            .dt_bias = dt_bias,
            .conv_state = conv_st,
            .conv_w = conv_w,
            .q_scale = gsc.q_scale.get(),
            .k_scale = gsc.k_scale.get(),
            .qk_eps = c.rms_norm_eps,
            .hk = g.hk,
            .hv = g.hv,
            .dk = g.dk,
            .dv = g.dv,
            .seq = m,
            .batch = 1,
            .gate = true,
            .g_dtype = .bfloat16,
        })).?;
        defer {
            own.drop(&p.q);
            own.drop(&p.k);
            own.drop(&p.v);
            own.drop(&p.conv_state);
            own.drop(&p.g);
            own.drop(&p.beta);
        }
        const ins = [_]mlx.mlx_array{ p.q, p.k, p.v, p.g, p.beta, ssm_st, T_sc };
        const ivec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(ivec);
        var ovec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ovec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ovec, gk_pipe, ivec, kcfg_pipe, s));
        var y_g = mlx.mlx_array_new();
        defer own.drop(&y_g);
        try mlx.check(mlx.mlx_vector_array_get(&y_g, ovec, 0));
        arr[i] = (try kit.blocks.gdn.decode_fused.gdnNormGateFused(s, y_g, z_g, 0, 4096, gdn_norm_w, gsc.eps_arr.get(), false, g.hv, g.dv, 1, m)).?;
    }
    try evalAll(arr[0..iters]);
    freeSlice(&arr);
    const ms_gdn_pipe = @as(f64, @floatFromInt(nowNs() - tgp0)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

    // 4. QSA@kv=16384, S=8192 + Dense SDPA@S=2048 (BF16 vs NAX INT8 QK)
    const kv_len: c_int = 16384;
    const nb: c_int = @divExact(kv_len, 4);
    var qsa_pooled = try makeRandBf16(5301, &[_]c_int{ 1, nb, 128 }, 0.2, s);
    defer own.drop(&qsa_pooled);
    var k_cache = try makeRandBf16(5302, &[_]c_int{ 1, 2, kv_len, 256 }, 0.2, s);
    defer own.drop(&k_cache);
    var v_cache = try makeRandBf16(5303, &[_]c_int{ 1, 2, kv_len, 256 }, 0.2, s);
    defer own.drop(&v_cache);
    var q_idx = try makeRandBf16(5304, &[_]c_int{ 1, 4, m, 128 }, 0.2, s);
    defer own.drop(&q_idx);
    var q_attn = try makeRandBf16(5305, &[_]c_int{ 1, 16, m, 256 }, 0.2, s);
    defer own.drop(&q_attn);
    const a_scale: f32 = 1.0 / @sqrt(256.0);

    var sc_ref = try tnx.qsa.qsaScoreFused(q_idx, qsa_pooled, s);
    defer own.drop(&sc_ref);
    var sc_i8_ref = try tnx.qsa.qsaScoreFusedI8(q_idx, qsa_pooled, s);
    defer own.drop(&sc_i8_ref);
    var bl_ref = try tnx.qsa.qsaSelectTopBlocks(sc_ref, kv_len - m, m, nb, 4, 512, s);
    defer own.drop(&bl_ref);
    var qout_ref = try tnx.qsa.qsaGatherSdpaPrefill(q_attn, k_cache, v_cache, bl_ref, kv_len - m, 4, a_scale, s);
    defer own.drop(&qout_ref);
    var qout_i8_ref = try tnx.qsa.qsaGatherSdpaPrefillI8(q_attn, k_cache, v_cache, bl_ref, kv_len - m, 4, a_scale, s);
    defer own.drop(&qout_i8_ref);
    try evalAll(&[_]mlx.mlx_array{ sc_ref, sc_i8_ref, bl_ref, qout_ref, qout_i8_ref });

    const tqs = nowNs();
    for (0..iters) |i| arr[i] = try tnx.qsa.qsaScoreFused(q_idx, qsa_pooled, s);
    try evalAll(arr[0..iters]);
    freeSlice(&arr);
    const ms_qscore = @as(f64, @floatFromInt(nowNs() - tqs)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

    const tqs8 = nowNs();
    for (0..iters) |i| arr[i] = try tnx.qsa.qsaScoreFusedI8(q_idx, qsa_pooled, s);
    try evalAll(arr[0..iters]);
    freeSlice(&arr);
    const ms_qscore_i8 = @as(f64, @floatFromInt(nowNs() - tqs8)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

    const tqt = nowNs();
    for (0..iters) |i| arr[i] = try tnx.qsa.qsaSelectTopBlocks(sc_ref, kv_len - m, m, nb, 4, 512, s);
    try evalAll(arr[0..iters]);
    freeSlice(&arr);
    const ms_qsel = @as(f64, @floatFromInt(nowNs() - tqt)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

    const tqd = nowNs();
    for (0..iters) |i| arr[i] = try tnx.qsa.qsaGatherSdpaPrefill(q_attn, k_cache, v_cache, bl_ref, kv_len - m, 4, a_scale, s);
    try evalAll(arr[0..iters]);
    freeSlice(&arr);
    const ms_qsdpa = @as(f64, @floatFromInt(nowNs() - tqd)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

    const tqd8 = nowNs();
    for (0..iters) |i| arr[i] = try tnx.qsa.qsaGatherSdpaPrefillI8(q_attn, k_cache, v_cache, bl_ref, kv_len - m, 4, a_scale, s);
    try evalAll(arr[0..iters]);
    freeSlice(&arr);
    const ms_qsdpa_i8 = @as(f64, @floatFromInt(nowNs() - tqd8)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

    // Dense SDPA @ S=2048
    var q_d = try makeRandBf16(5320, &[_]c_int{ 1, 16, 2048, 256 }, 0.2, s);
    defer own.drop(&q_d);
    var k_d = try makeRandBf16(5321, &[_]c_int{ 1, 2, 2048, 256 }, 0.2, s);
    defer own.drop(&k_d);
    var v_d = try makeRandBf16(5322, &[_]c_int{ 1, 2, 2048, 256 }, 0.2, s);
    defer own.drop(&v_d);
    var none_mask = mlx.mlx_array_new();
    defer own.drop(&none_mask);
    {
        var y_bf = mlx.mlx_array_new();
        defer own.drop(&y_bf);
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&y_bf, q_d, k_d, v_d, a_scale, "causal", none_mask, .{}, true, s));
        var y_i8 = (try kit.blocks.attention.nax_attention.attention256Int8Impl(s, q_d, k_d, v_d, a_scale)).?;
        defer own.drop(&y_i8);
        try evalAll(&[_]mlx.mlx_array{ y_bf, y_i8 });
    }
    const tsd_bf = nowNs();
    for (0..iters) |i| {
        var yb = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&yb, q_d, k_d, v_d, a_scale, "causal", none_mask, .{}, true, s));
        arr[i] = yb;
    }
    try evalAll(arr[0..iters]);
    freeSlice(&arr);
    const ms_sdpa_bf = @as(f64, @floatFromInt(nowNs() - tsd_bf)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

    const tsd_i8 = nowNs();
    for (0..iters) |i| arr[i] = (try kit.blocks.attention.nax_attention.attention256Int8Impl(s, q_d, k_d, v_d, a_scale)).?;
    try evalAll(arr[0..iters]);
    freeSlice(&arr);
    const ms_sdpa_i8 = @as(f64, @floatFromInt(nowNs() - tsd_i8)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

    // 5. MoE S=8192 (HINT8 & HINT4L split)
    const e: c_int = 256;
    const topk: c_int = 8;
    const inter: c_int = 512;
    const k_dim: c_int = 2048;
    const total_pairs: c_int = m * topk;
    const g_size: u32 = 16;
    const nb_k: usize = @intCast(@divExact(k_dim, 256));
    const nb_i: usize = @intCast(@divExact(inter, 256));
    var prng = std.Random.DefaultPrng.init(0x58192);
    const rnd = prng.random();
    const gu_w_buf = try alloc.alloc(u8, @as(usize, @intCast(e * 2 * inter)) * @as(usize, @intCast(@divExact(k_dim, 2))));
    defer alloc.free(gu_w_buf);
    const dn_w_buf = try alloc.alloc(u8, @as(usize, @intCast(e * k_dim)) * @as(usize, @intCast(@divExact(inter, 2))));
    defer alloc.free(dn_w_buf);
    for (gu_w_buf) |*b| b.* = rnd.int(u8);
    for (dn_w_buf) |*b| b.* = rnd.int(u8);
    const gu_m_buf = try alloc.alloc(u64, @as(usize, @intCast(e * 2 * inter)) * nb_k);
    defer alloc.free(gu_m_buf);
    const dn_m_buf = try alloc.alloc(u64, @as(usize, @intCast(e * k_dim)) * nb_i);
    defer alloc.free(dn_m_buf);
    for (gu_m_buf) |*v| v.* = rnd.int(u64);
    for (dn_m_buf) |*v| v.* = rnd.int(u64);
    const gu_s_buf = try alloc.alloc(f32, @as(usize, @intCast(e * 2 * inter)) * nb_k);
    defer alloc.free(gu_s_buf);
    const dn_s_buf = try alloc.alloc(f32, @as(usize, @intCast(e * k_dim)) * nb_i);
    defer alloc.free(dn_s_buf);
    for (gu_s_buf) |*v| v.* = (0.4 + rnd.float(f32)) / 256.0;
    for (dn_s_buf) |*v| v.* = (0.4 + rnd.float(f32)) / 256.0;

    var gu_q = mlx.mlx_array_new_data(gu_w_buf.ptr, &[_]c_int{ e, 2 * inter, @divExact(k_dim, 2) }, 3, .uint8);
    defer own.drop(&gu_q);
    var dn_q = mlx.mlx_array_new_data(dn_w_buf.ptr, &[_]c_int{ e, k_dim, @divExact(inter, 2) }, 3, .uint8);
    defer own.drop(&dn_q);
    var gu_m = mlx.mlx_array_new_data(gu_m_buf.ptr, &[_]c_int{ e, 2 * inter, @intCast(nb_k) }, 3, .uint64);
    defer own.drop(&gu_m);
    var dn_m = mlx.mlx_array_new_data(dn_m_buf.ptr, &[_]c_int{ e, k_dim, @intCast(nb_i) }, 3, .uint64);
    defer own.drop(&dn_m);
    var gu_s = mlx.mlx_array_new_data(gu_s_buf.ptr, &[_]c_int{ e, 2 * inter, @intCast(nb_k) }, 3, .float32);
    defer own.drop(&gu_s);
    var dn_s = mlx.mlx_array_new_data(dn_s_buf.ptr, &[_]c_int{ e, k_dim, @intCast(nb_i) }, 3, .float32);
    defer own.drop(&dn_s);
    try evalAll(&[_]mlx.mlx_array{ gu_q, dn_q, gu_m, dn_m, gu_s, dn_s });
    var gu_i8 = try tnx.hint4l.moe.unpackHint4lMoeToI8(gu_q, gu_m, e, 2 * inter, k_dim, g_size, s);
    defer own.drop(&gu_i8);
    var dn_i8 = try tnx.hint4l.moe.unpackHint4lMoeToI8(dn_q, dn_m, e, k_dim, inter, g_size, s);
    defer own.drop(&dn_i8);
    try evalAll(&[_]mlx.mlx_array{ gu_i8, dn_i8 });

    const h4_w: @FieldType(h8m.RoutedExperts, "hint4l") = .{
        .gate_up_q = gu_q,
        .gate_up_m = gu_m,
        .gate_up_s = gu_s,
        .down_q = dn_q,
        .down_m = dn_m,
        .down_s = dn_s,
        .group_size = g_size,
    };
    const h8_w: @FieldType(h8m.RoutedExperts, "hint8") = .{
        .gate_up_q = gu_i8,
        .gate_up_s = gu_s,
        .down_q = dn_i8,
        .down_s = dn_s,
    };
    const ibuf = try alloc.alloc(u32, @intCast(total_pairs));
    defer alloc.free(ibuf);
    const sbuf = try alloc.alloc(f32, @intCast(total_pairs));
    defer alloc.free(sbuf);
    for (0..@intCast(m)) |tok| {
        for (0..@intCast(topk)) |ti| {
            ibuf[tok * @as(usize, @intCast(topk)) + ti] = @intCast((tok * 19 + ti * 31) % 256);
            sbuf[tok * @as(usize, @intCast(topk)) + ti] = 0.125;
        }
    }
    var inds_arr = mlx.mlx_array_new_data(ibuf.ptr, &[_]c_int{ m, topk }, 2, .uint32);
    defer own.drop(&inds_arr);
    var inds_flat = mlx.mlx_array_new();
    defer own.drop(&inds_flat);
    try mlx.check(mlx.mlx_reshape(&inds_flat, inds_arr, &[_]c_int{total_pairs}, 1, s));
    var sc_f32 = mlx.mlx_array_new_data(sbuf.ptr, &[_]c_int{ m, topk }, 2, .float32);
    defer own.drop(&sc_f32);
    var sc_bf = mlx.mlx_array_new();
    defer own.drop(&sc_bf);
    try mlx.check(mlx.mlx_astype(&sc_bf, sc_f32, .bfloat16, s));
    try evalAll(&[_]mlx.mlx_array{ inds_arr, inds_flat, sc_bf });

    // Warmup MoE S=8192
    {
        var ac8: h8l.ActCache = .{};
        defer ac8.deinit();
        var ac4: h8l.ActCache = .{};
        defer ac4.deinit();
        var o8 = try h8m.forwardRoutedHint8(x_2k_2d, inds_arr, sc_bf, &h8_w, &ac8, e, topk, k_dim, inter, .bfloat16, s);
        var o4 = try h8m.forwardRoutedHint4l(x_2k_2d, inds_arr, sc_bf, &h4_w, &ac4, e, topk, k_dim, inter, .bfloat16, s);
        defer {
            own.drop(&o8);
            own.drop(&o4);
        }
        try evalAll(&[_]mlx.mlx_array{ o8, o4 });
    }
    const tm8 = nowNs();
    for (0..2) |i| {
        var ac8: h8l.ActCache = .{};
        defer ac8.deinit();
        arr[i] = try h8m.forwardRoutedHint8(x_2k_2d, inds_arr, sc_bf, &h8_w, &ac8, e, topk, k_dim, inter, .bfloat16, s);
    }
    try evalAll(arr[0..2]);
    freeSlice(&arr);
    const ms_moe8 = @as(f64, @floatFromInt(nowNs() - tm8)) / (2.0 * 1_000_000.0);

    const tm4 = nowNs();
    for (0..2) |i| {
        var ac4: h8l.ActCache = .{};
        defer ac4.deinit();
        arr[i] = try h8m.forwardRoutedHint4l(x_2k_2d, inds_arr, sc_bf, &h4_w, &ac4, e, topk, k_dim, inter, .bfloat16, s);
    }
    try evalAll(arr[0..2]);
    freeSlice(&arr);
    const ms_moe4 = @as(f64, @floatFromInt(nowNs() - tm4)) / (2.0 * 1_000_000.0);

    // MoE sub-kernels at S=8192
    var order = mlx.mlx_array_new();
    defer own.drop(&order);
    try mlx.check(mlx.mlx_argsort_axis(&order, inds_flat, 0, s));
    var sorted_inds = mlx.mlx_array_new();
    defer own.drop(&sorted_inds);
    try mlx.check(mlx.mlx_take_axis(&sorted_inds, inds_flat, order, 0, s));
    var rmap = mlx.mlx_array_new();
    defer own.drop(&rmap);
    {
        var ktop_s = mlx.mlx_array_new_int(topk);
        defer own.drop(&ktop_s);
        var quo = mlx.mlx_array_new();
        defer own.drop(&quo);
        try mlx.check(mlx.mlx_floor_divide(&quo, order, ktop_s, s));
        try mlx.check(mlx.mlx_astype(&rmap, quo, .uint32, s));
    }
    var tiles = try kit.blocks.moe.gather_qmm_nax.scanTiles(sorted_inds, total_pairs, e, 64, s);
    defer tiles.deinit();
    try evalAll(&[_]mlx.mlx_array{ order, sorted_inds, rmap, tiles.tiles, tiles.count });

    var rt_ref = try tnx.hint8_moe_fused.moeRouteTilesB256(inds_flat, total_pairs, e, topk, s);
    try evalAll(&[_]mlx.mlx_array{ rt_ref.tiles, rt_ref.count, rt_ref.rmap, rt_ref.order });
    rt_ref.deinit();
    var rt_arr: [4]tnx.hint8_moe_fused.RouteTilesOut = undefined;
    var rt_ord: [4]mlx.mlx_array = @splat(.{});
    const t_rt = nowNs();
    for (0..4) |i| {
        rt_arr[i] = try tnx.hint8_moe_fused.moeRouteTilesB256(inds_flat, total_pairs, e, topk, s);
        rt_ord[i] = rt_arr[i].order;
    }
    try evalAll(&rt_ord);
    const ms_route = @as(f64, @floatFromInt(nowNs() - t_rt)) / (4.0 * 1_000_000.0);
    for (0..4) |i| rt_arr[i].deinit();

    var qa8_ref = try tnx.hint8_moe_fused.coopGemmStage1SwigluQuantB256(qx_2k.q, gu_i8, qx_2k.s, gu_s, tiles.tiles, tiles.count, rmap, total_pairs, tiles.max_tiles, inter, k_dim, true, s);
    defer qa8_ref.deinit();
    var y1_4_ref = try tnx.hint4l.moe.coopGemmHint4lB256(qx_2k.q, gu_q, gu_m, qx_2k.s, gu_s, tiles.tiles, tiles.count, rmap, total_pairs, tiles.max_tiles, inter * 2, k_dim, true, g_size, .float32, s);
    defer own.drop(&y1_4_ref);
    try evalAll(&[_]mlx.mlx_array{ qa8_ref.q, qa8_ref.s, y1_4_ref });

    var tmp_q: [2]tnx.hint8_moe_fused.QuantI8 = undefined;
    var tmp_qq: [2]mlx.mlx_array = @splat(.{});
    const ts1_8 = nowNs();
    for (0..2) |i| {
        tmp_q[i] = try tnx.hint8_moe_fused.coopGemmStage1SwigluQuantB256(qx_2k.q, gu_i8, qx_2k.s, gu_s, tiles.tiles, tiles.count, rmap, total_pairs, tiles.max_tiles, inter, k_dim, true, s);
        tmp_qq[i] = tmp_q[i].q;
    }
    try evalAll(&tmp_qq);
    const ms_s1_8 = @as(f64, @floatFromInt(nowNs() - ts1_8)) / (2.0 * 1_000_000.0);
    for (0..2) |i| tmp_q[i].deinit();

    const ts2_8 = nowNs();
    for (0..2) |i| arr[i] = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256(qa8_ref.q, dn_i8, qa8_ref.s, dn_s, tiles.tiles, tiles.count, order, sc_bf, total_pairs, tiles.max_tiles, k_dim, inter, m, topk, .bfloat16, s);
    try evalAll(arr[0..2]);
    freeSlice(&arr);
    const ms_s2_8 = @as(f64, @floatFromInt(nowNs() - ts2_8)) / (2.0 * 1_000_000.0);

    const ts1_4 = nowNs();
    for (0..2) |i| arr[i] = try tnx.hint4l.moe.coopGemmHint4lB256(qx_2k.q, gu_q, gu_m, qx_2k.s, gu_s, tiles.tiles, tiles.count, rmap, total_pairs, tiles.max_tiles, inter * 2, k_dim, true, g_size, .float32, s);
    try evalAll(arr[0..2]);
    freeSlice(&arr);
    const ms_s1_4 = @as(f64, @floatFromInt(nowNs() - ts1_4)) / (2.0 * 1_000_000.0);

    const tswq4 = nowNs();
    for (0..2) |i| {
        tmp_q[i] = try tnx.hint8_moe_fused.swigluQuantHint8(y1_4_ref, fmt_512, s);
        tmp_qq[i] = tmp_q[i].q;
    }
    try evalAll(&tmp_qq);
    const ms_swq4 = @as(f64, @floatFromInt(nowNs() - tswq4)) / (2.0 * 1_000_000.0);
    for (0..2) |i| tmp_q[i].deinit();

    const ts1_4_fus = nowNs();
    for (0..2) |i| {
        tmp_q[i] = try tnx.hint4l.moe.coopGemmHint4lStage1SwigluQuantB256(qx_2k.q, gu_q, gu_m, qx_2k.s, gu_s, tiles.tiles, tiles.count, rmap, total_pairs, tiles.max_tiles, inter, k_dim, true, g_size, s);
        tmp_qq[i] = tmp_q[i].q;
    }
    try evalAll(&tmp_qq);
    const ms_s1_4_fus = @as(f64, @floatFromInt(nowNs() - ts1_4_fus)) / (2.0 * 1_000_000.0);
    for (0..2) |i| tmp_q[i].deinit();

    const ts2_4 = nowNs();
    for (0..2) |i| arr[i] = try tnx.hint4l.moe.coopGemmHint4lStage2ScatterB256(qa8_ref.q, dn_q, dn_m, qa8_ref.s, dn_s, tiles.tiles, tiles.count, order, sc_bf, total_pairs, tiles.max_tiles, k_dim, inter, m, topk, g_size, .bfloat16, s);
    try evalAll(arr[0..2]);
    freeSlice(&arr);
    const ms_s2_4 = @as(f64, @floatFromInt(nowNs() - ts2_4)) / (2.0 * 1_000_000.0);

    const tot_non_moe = ms_hc * 80.0 + ms_qkvz * 30.0 + ms_out * 30.0 + ms_qkvi * 10.0 + ms_out * 10.0 +
        (ms_sgu + ms_sdn) * 40.0 + ms_rtr_bf * 40.0 + ms_ab_bf * 30.0 +
        ms_gdn * 30.0 + (ms_qscore_i8 + ms_qsel + ms_qsdpa_i8) * 10.0;
    const tot_h8 = tot_non_moe + ms_moe8 * 40.0;
    const tot_h4 = tot_non_moe + ms_moe4 * 40.0;

    std.debug.print(
        \\
        \\=== REAL-SHAPE S=8192 PREFILL BREAKDOWN (1 chunk = 8192 tok) ===
        \\  HC (x80)           : {d:.3}ms/call -> {d:.1}ms (old: norm={d:.3} dn={d:.3} up={d:.3} mix={d:.3} | new: nq={d:.3} dn={d:.3} sq={d:.3} up={d:.3} up_mix={d:.3} inj={d:.3})
        \\
    , .{
        ms_hc, ms_hc * 80.0, ms_hc_norm, ms_hc_down, ms_hc_up, ms_hc_mix, ms_hcf_nq, ms_hcf_dn, ms_hcf_sq, ms_hcf_up, ms_hcf_upm, ms_hcf_inj,
    });
    std.debug.print(
        \\  GDN qkvz (x30)     : {d:.3}ms/call -> {d:.1}ms
        \\  GDN ab BF16 (x30)  : {d:.3}ms/call -> {d:.1}ms (H8 reuse={d:.3}ms -> {d:.1}ms)
        \\  GDN out (x30)      : {d:.3}ms/call -> {d:.1}ms
        \\  Attn qkvi (x10)    : {d:.3}ms/call -> {d:.1}ms
        \\  Attn o_proj (x10)  : {d:.3}ms/call -> {d:.1}ms
        \\  Shared sgu+sdn(x40): {d:.3}ms/call -> {d:.1}ms (sgu={d:.3} sdn={d:.3} | swq+gemm={d:.3})
        \\  Router BF16 (x40)  : {d:.3}ms/call -> {d:.1}ms (H8 reuse={d:.3}ms -> {d:.1}ms)
        \\
    , .{
        ms_qkvz,                ms_qkvz * 30.0,
        ms_ab_bf,               ms_ab_bf * 30.0,
        ms_ab_h8_reuse,         ms_ab_h8_reuse * 30.0,
        ms_out,                 ms_out * 30.0,
        ms_qkvi,                ms_qkvi * 10.0,
        ms_out,                 ms_out * 10.0,
        ms_sgu + ms_sdn,        (ms_sgu + ms_sdn) * 40.0,
        ms_sgu,                 ms_sdn,
        ms_sdn_swq_gemm,        ms_rtr_bf,
        ms_rtr_bf * 40.0,       ms_rtr_h8_reuse,
        ms_rtr_h8_reuse * 40.0,
    });
    std.debug.print(
        \\  quantizeI8(8k,2k)  : {d:.3}ms/call
        \\  GDN core({s})(x30) : {d:.3}ms/call -> {d:.1}ms (pipelined={d:.3}ms -> {d:.1}ms)
        \\  QSA@16k (x10)      : BF16={d:.3}ms (score={d:.3} sel={d:.3} sdpa={d:.3}) | INT8={d:.3}ms (score={d:.3} sdpa={d:.3}) -> {d:.1}ms
        \\  DenseSDPA@2k (x10) : BF16={d:.3}ms -> {d:.1}ms | INT8_QK={d:.3}ms -> {d:.1}ms
        \\
    , .{
        ms_quant_2k,
        @tagName(route),
        ms_gdn,
        ms_gdn * 30.0,
        ms_gdn_pipe,
        ms_gdn_pipe * 30.0,
        ms_qscore + ms_qsel + ms_qsdpa,
        ms_qscore,
        ms_qsel,
        ms_qsdpa,
        ms_qscore_i8 + ms_qsel + ms_qsdpa_i8,
        ms_qscore_i8,
        ms_qsdpa_i8,
        (ms_qscore_i8 + ms_qsel + ms_qsdpa_i8) * 10.0,
        ms_sdpa_bf,
        ms_sdpa_bf * 10.0,
        ms_sdpa_i8,
        ms_sdpa_i8 * 10.0,
    });
    std.debug.print(
        \\  MoE HINT8 (x40)    : {d:.3}ms/call -> {d:.1}ms (route={d:.3} S1+swq={d:.3} S2sc={d:.3})
        \\  MoE HINT4L (x40)   : {d:.3}ms/call -> {d:.1}ms (S1_old={d:.3}+swq={d:.3} | S1_fus={d:.3} S2sc={d:.3})
        \\  PROJ CHUNK TOTAL   : HINT8={d:.1}ms ({d:.0} tok/s) | HINT4L={d:.1}ms ({d:.0} tok/s)
        \\
    , .{
        ms_moe8, ms_moe8 * 40.0, ms_route,           ms_s1_8, ms_s2_8,
        ms_moe4, ms_moe4 * 40.0, ms_s1_4,            ms_swq4, ms_s1_4_fus,
        ms_s2_4, tot_h8,         8192000.0 / tot_h8, tot_h4,  8192000.0 / tot_h4,
    });

    // HINT4L-M8 (n_lut=256, uint8 mscales) S=8192 inline vs unpack+HINT8-NAX parity & benchmark
    {
        const gm8_buf = try alloc.alloc(u8, @as(usize, @intCast(e * 2 * inter)) * @as(usize, @intCast(@divExact(k_dim, 16))));
        defer alloc.free(gm8_buf);
        const dm8_buf = try alloc.alloc(u8, @as(usize, @intCast(e * k_dim)) * @as(usize, @intCast(@divExact(inter, 16))));
        defer alloc.free(dm8_buf);
        for (gm8_buf) |*b| b.* = rnd.int(u8);
        for (dm8_buf) |*b| b.* = rnd.int(u8);
        var gu_m8 = mlx.mlx_array_new_data(gm8_buf.ptr, &[_]c_int{ e, 2 * inter, @divExact(k_dim, 16) }, 3, .uint8);
        defer own.drop(&gu_m8);
        var dn_m8 = mlx.mlx_array_new_data(dm8_buf.ptr, &[_]c_int{ e, k_dim, @divExact(inter, 16) }, 3, .uint8);
        defer own.drop(&dn_m8);
        try evalAll(&[_]mlx.mlx_array{ gu_m8, dn_m8 });

        var m8_route = try tnx.hint8_moe_fused.moeRouteTilesB256(inds_flat, total_pairs, e, topk, s);
        defer m8_route.deinit();

        const runInline = struct {
            fn call(
                qx_: tnx.QuantI8,
                gq: mlx.mlx_array,
                gm: mlx.mlx_array,
                gs: mlx.mlx_array,
                dq: mlx.mlx_array,
                dm: mlx.mlx_array,
                ds: mlx.mlx_array,
                rt: tnx.hint8_moe_fused.RouteTilesOut,
                sc: mlx.mlx_array,
                fi: h8l.Format,
                tp: c_int,
                ic: c_int,
                kc: c_int,
                mc: c_int,
                tk: c_int,
                st: mlx.mlx_stream,
            ) !mlx.mlx_array {
                var y1 = try tnx.hint4l.moe.coopGemmHint4lB256(qx_.q, gq, gm, qx_.s, gs, rt.tiles, rt.count, rt.rmap, tp, rt.max_tiles, ic * 2, kc, true, 16, .float32, st);
                defer own.drop(&y1);
                var qa = try tnx.hint8_moe_fused.swigluQuantHint8(y1, fi, st);
                defer qa.deinit();
                return try tnx.hint4l.moe.coopGemmHint4lStage2ScatterB256(qa.q, dq, dm, qa.s, ds, rt.tiles, rt.count, rt.order, sc, tp, rt.max_tiles, kc, ic, mc, tk, 16, .bfloat16, st);
            }
        }.call;

        const runUnpack = struct {
            fn call(
                qx_: tnx.QuantI8,
                gq: mlx.mlx_array,
                gm: mlx.mlx_array,
                gs: mlx.mlx_array,
                dq: mlx.mlx_array,
                dm: mlx.mlx_array,
                ds: mlx.mlx_array,
                rt: tnx.hint8_moe_fused.RouteTilesOut,
                sc: mlx.mlx_array,
                ec: c_int,
                tp: c_int,
                ic: c_int,
                kc: c_int,
                mc: c_int,
                tk: c_int,
                st: mlx.mlx_stream,
            ) !mlx.mlx_array {
                var gi8 = try tnx.hint4l.moe.unpackHint4lMoeToI8(gq, gm, ec, ic * 2, kc, 16, st);
                defer own.drop(&gi8);
                var qa = try tnx.hint8_moe_fused.coopGemmStage1SwigluQuantB256(qx_.q, gi8, qx_.s, gs, rt.tiles, rt.count, rt.rmap, tp, rt.max_tiles, ic, kc, true, st);
                defer qa.deinit();
                var di8 = try tnx.hint4l.moe.unpackHint4lMoeToI8(dq, dm, ec, kc, ic, 16, st);
                defer own.drop(&di8);
                return try tnx.hint8_moe_fused.coopGemmStage2ScatterB256(qa.q, di8, qa.s, ds, rt.tiles, rt.count, rt.order, sc, tp, rt.max_tiles, kc, ic, mc, tk, .bfloat16, st);
            }
        }.call;

        // Warmup & parity
        var oi = try runInline(qx_2k, gu_q, gu_m8, gu_s, dn_q, dn_m8, dn_s, m8_route, sc_bf, fmt_512, total_pairs, inter, k_dim, m, topk, s);
        defer own.drop(&oi);
        var ou = try runUnpack(qx_2k, gu_q, gu_m8, gu_s, dn_q, dn_m8, dn_s, m8_route, sc_bf, e, total_pairs, inter, k_dim, m, topk, s);
        defer own.drop(&ou);
        try evalAll(&[_]mlx.mlx_array{ oi, ou });
        const vi = try readF32(oi, s);
        defer alloc.free(vi);
        const vu = try readF32(ou, s);
        defer alloc.free(vu);
        try testing.expect(cosine(vi, vu) > 0.9999);

        const tug = nowNs();
        for (0..2) |i| arr[i] = try tnx.hint4l.moe.unpackHint4lMoeToI8(gu_q, gu_m8, e, inter * 2, k_dim, 16, s);
        try evalAll(arr[0..2]);
        freeSlice(&arr);
        const ms_ug = @as(f64, @floatFromInt(nowNs() - tug)) / (2.0 * 1_000_000.0);

        const tud = nowNs();
        for (0..2) |i| arr[i] = try tnx.hint4l.moe.unpackHint4lMoeToI8(dn_q, dn_m8, e, k_dim, inter, 16, s);
        try evalAll(arr[0..2]);
        freeSlice(&arr);
        const ms_ud = @as(f64, @floatFromInt(nowNs() - tud)) / (2.0 * 1_000_000.0);

        const runHybS1Inline = struct {
            fn call(
                qx_: tnx.QuantI8,
                gq: mlx.mlx_array,
                gm: mlx.mlx_array,
                gs: mlx.mlx_array,
                dq: mlx.mlx_array,
                dm: mlx.mlx_array,
                ds: mlx.mlx_array,
                rt: tnx.hint8_moe_fused.RouteTilesOut,
                sc: mlx.mlx_array,
                fi: h8l.Format,
                ec: c_int,
                tp: c_int,
                ic: c_int,
                kc: c_int,
                mc: c_int,
                tk: c_int,
                st: mlx.mlx_stream,
            ) !mlx.mlx_array {
                var y1 = try tnx.hint4l.moe.coopGemmHint4lB256(qx_.q, gq, gm, qx_.s, gs, rt.tiles, rt.count, rt.rmap, tp, rt.max_tiles, ic * 2, kc, true, 16, .float32, st);
                defer own.drop(&y1);
                var qa = try tnx.hint8_moe_fused.swigluQuantHint8(y1, fi, st);
                defer qa.deinit();
                var di8 = try tnx.hint4l.moe.unpackHint4lMoeToI8(dq, dm, ec, kc, ic, 16, st);
                defer own.drop(&di8);
                return try tnx.hint8_moe_fused.coopGemmStage2ScatterB256(qa.q, di8, qa.s, ds, rt.tiles, rt.count, rt.order, sc, tp, rt.max_tiles, kc, ic, mc, tk, .bfloat16, st);
            }
        }.call;

        const runHybS2Inline = struct {
            fn call(
                qx_: tnx.QuantI8,
                gq: mlx.mlx_array,
                gm: mlx.mlx_array,
                gs: mlx.mlx_array,
                dq: mlx.mlx_array,
                dm: mlx.mlx_array,
                ds: mlx.mlx_array,
                rt: tnx.hint8_moe_fused.RouteTilesOut,
                sc: mlx.mlx_array,
                ec: c_int,
                tp: c_int,
                ic: c_int,
                kc: c_int,
                mc: c_int,
                tk: c_int,
                st: mlx.mlx_stream,
            ) !mlx.mlx_array {
                var gi8 = try tnx.hint4l.moe.unpackHint4lMoeToI8(gq, gm, ec, ic * 2, kc, 16, st);
                defer own.drop(&gi8);
                var qa = try tnx.hint8_moe_fused.coopGemmStage1SwigluQuantB256(qx_.q, gi8, qx_.s, gs, rt.tiles, rt.count, rt.rmap, tp, rt.max_tiles, ic, kc, true, st);
                defer qa.deinit();
                return try tnx.hint4l.moe.coopGemmHint4lStage2ScatterB256(qa.q, dq, dm, qa.s, ds, rt.tiles, rt.count, rt.order, sc, tp, rt.max_tiles, kc, ic, mc, tk, 16, .bfloat16, st);
            }
        }.call;

        const ti4 = nowNs();
        for (0..2) |i| arr[i] = try runInline(qx_2k, gu_q, gu_m8, gu_s, dn_q, dn_m8, dn_s, m8_route, sc_bf, fmt_512, total_pairs, inter, k_dim, m, topk, s);
        try evalAll(arr[0..2]);
        freeSlice(&arr);
        const ms_inl = @as(f64, @floatFromInt(nowNs() - ti4)) / (2.0 * 1_000_000.0);

        const tu4 = nowNs();
        for (0..2) |i| arr[i] = try runUnpack(qx_2k, gu_q, gu_m8, gu_s, dn_q, dn_m8, dn_s, m8_route, sc_bf, e, total_pairs, inter, k_dim, m, topk, s);
        try evalAll(arr[0..2]);
        freeSlice(&arr);
        const ms_unp = @as(f64, @floatFromInt(nowNs() - tu4)) / (2.0 * 1_000_000.0);

        const th1 = nowNs();
        for (0..2) |i| arr[i] = try runHybS1Inline(qx_2k, gu_q, gu_m8, gu_s, dn_q, dn_m8, dn_s, m8_route, sc_bf, fmt_512, e, total_pairs, inter, k_dim, m, topk, s);
        try evalAll(arr[0..2]);
        freeSlice(&arr);
        const ms_h1 = @as(f64, @floatFromInt(nowNs() - th1)) / (2.0 * 1_000_000.0);

        const th2 = nowNs();
        for (0..2) |i| arr[i] = try runHybS2Inline(qx_2k, gu_q, gu_m8, gu_s, dn_q, dn_m8, dn_s, m8_route, sc_bf, e, total_pairs, inter, k_dim, m, topk, s);
        try evalAll(arr[0..2]);
        freeSlice(&arr);
        const ms_h2 = @as(f64, @floatFromInt(nowNs() - th2)) / (2.0 * 1_000_000.0);

        std.debug.print(
            "  HINT4L-M8 S=8192   : inline={d:.3}ms (40L={d:.1}ms) | unpack+H8={d:.3}ms (40L={d:.1}ms; ug={d:.3} ud={d:.3}) | hyb_s1inl={d:.3}ms ({d:.1}ms) | hyb_s2inl={d:.3}ms ({d:.1}ms)\n",
            .{ ms_inl, ms_inl * 40.0, ms_unp, ms_unp * 40.0, ms_ug, ms_ud, ms_h1, ms_h1 * 40.0, ms_h2, ms_h2 * 40.0 },
        );

        // M=1280 tail-chunk crossover benchmark (inline vs unpack+H8)
        {
            const m_tail: c_int = 1280;
            const tp_tail: c_int = m_tail * topk;
            var x_tail = try makeRandBf16(5801, &[_]c_int{ m_tail, k_dim }, 0.3, s);
            defer own.drop(&x_tail);
            var qx_tail = try tnx.quantizeI8(x_tail, fmt_2k, .x, s);
            defer qx_tail.deinit();
            const ib_tail = try alloc.alloc(u32, @intCast(tp_tail));
            defer alloc.free(ib_tail);
            const sb_tail = try alloc.alloc(f32, @intCast(tp_tail));
            defer alloc.free(sb_tail);
            for (0..@intCast(m_tail)) |tok| {
                for (0..@intCast(topk)) |ti| {
                    ib_tail[tok * @as(usize, @intCast(topk)) + ti] = @intCast((tok * 19 + ti * 31) % 256);
                    sb_tail[tok * @as(usize, @intCast(topk)) + ti] = 0.125;
                }
            }
            var inds_tail = mlx.mlx_array_new_data(ib_tail.ptr, &[_]c_int{tp_tail}, 1, .uint32);
            defer own.drop(&inds_tail);
            var sc_f_tail = mlx.mlx_array_new_data(sb_tail.ptr, &[_]c_int{ m_tail, topk }, 2, .float32);
            defer own.drop(&sc_f_tail);
            var sc_bf_tail = mlx.mlx_array_new();
            defer own.drop(&sc_bf_tail);
            try mlx.check(mlx.mlx_astype(&sc_bf_tail, sc_f_tail, .bfloat16, s));
            var rt_tail = try tnx.hint8_moe_fused.moeRouteTilesB256(inds_tail, tp_tail, e, topk, s);
            defer rt_tail.deinit();
            try evalAll(&[_]mlx.mlx_array{ qx_tail.q, qx_tail.s, inds_tail, sc_bf_tail, rt_tail.tiles, rt_tail.count, rt_tail.rmap, rt_tail.order });

            var w_it = try runInline(qx_tail, gu_q, gu_m8, gu_s, dn_q, dn_m8, dn_s, rt_tail, sc_bf_tail, fmt_512, tp_tail, inter, k_dim, m_tail, topk, s);
            defer own.drop(&w_it);
            var w_ut = try runUnpack(qx_tail, gu_q, gu_m8, gu_s, dn_q, dn_m8, dn_s, rt_tail, sc_bf_tail, e, tp_tail, inter, k_dim, m_tail, topk, s);
            defer own.drop(&w_ut);
            try evalAll(&[_]mlx.mlx_array{ w_it, w_ut });

            const ti_t = nowNs();
            for (0..3) |i| arr[i] = try runInline(qx_tail, gu_q, gu_m8, gu_s, dn_q, dn_m8, dn_s, rt_tail, sc_bf_tail, fmt_512, tp_tail, inter, k_dim, m_tail, topk, s);
            try evalAll(arr[0..3]);
            freeSlice(&arr);
            const ms_inl_t = @as(f64, @floatFromInt(nowNs() - ti_t)) / (3.0 * 1_000_000.0);

            const tu_t = nowNs();
            for (0..3) |i| arr[i] = try runUnpack(qx_tail, gu_q, gu_m8, gu_s, dn_q, dn_m8, dn_s, rt_tail, sc_bf_tail, e, tp_tail, inter, k_dim, m_tail, topk, s);
            try evalAll(arr[0..3]);
            freeSlice(&arr);
            const ms_unp_t = @as(f64, @floatFromInt(nowNs() - tu_t)) / (3.0 * 1_000_000.0);

            std.debug.print("  HINT4L-M8 M=1280   : inline={d:.3}ms (40L={d:.1}ms) | unpack+H8={d:.3}ms (40L={d:.1}ms)\n", .{ ms_inl_t, ms_inl_t * 40.0, ms_unp_t, ms_unp_t * 40.0 });
        }
    }

    // Prefill tile sweep for Qwen4 S=8192 bottlenecks: GDN qkvz (12288,2048), GDN out (2048,4096), HC down (256,8192)
    {
        const SweepCand = struct { name: []const u8, base: tnx.Config };
        const qkvz_cands = [_]SweepCand{
            .{ .name = "m2_128x64_sg8_sw3", .base = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
            .{ .name = "m2_256x64_sg8_sw3", .base = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
            .{ .name = "m2_256x64_sg16_sw3", .base = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 16, .swz = 3, .two = false } },
            .{ .name = "m2_128x128_sg8_sw3", .base = .{ .mode = 2, .bm = 128, .bn = 128, .nsg = 8, .swz = 3, .two = false } },
            .{ .name = "m2_128x128_sg16_sw3", .base = .{ .mode = 2, .bm = 128, .bn = 128, .nsg = 16, .swz = 3, .two = false } },
            .{ .name = "m2_64x128_sg8_sw3_2d", .base = .{ .mode = 2, .bm = 64, .bn = 128, .nsg = 8, .swz = 3, .two = true } },
            .{ .name = "m3_64x128_sg8", .base = .{ .mode = 3, .bm = 64, .bn = 128, .nsg = 8, .swz = 0, .two = false } },
        };
        std.debug.print("  PREFILL TILE SWEEP (S=8192):\n", .{});
        std.debug.print("    qkvz(12288,2048):", .{});
        for (qkvz_cands) |cand| {
            const cfg = tnx.tune.withFormat(cand.base, fmt_2k).?;
            var w0 = try tnx.gemmI8Block(qx_2k.q, w_qkvz.hint8.q, qx_2k.s, w_qkvz.hint8.s, cfg, .bfloat16, s);
            defer own.drop(&w0);
            try evalSync(w0);
            const t0 = nowNs();
            for (0..3) |i| arr[i] = try tnx.gemmI8Block(qx_2k.q, w_qkvz.hint8.q, qx_2k.s, w_qkvz.hint8.s, cfg, .bfloat16, s);
            try evalAll(arr[0..3]);
            freeSlice(&arr);
            const ms_c = @as(f64, @floatFromInt(nowNs() - t0)) / (3.0 * 1_000_000.0);
            std.debug.print(" {s}={d:.3}", .{ cand.name, ms_c });
        }
        std.debug.print("\n", .{});

        var x_4k_2d = mlx.mlx_array_new();
        defer own.drop(&x_4k_2d);
        try mlx.check(mlx.mlx_reshape(&x_4k_2d, x_4k, &[_]c_int{ m, 4096 }, 2, s));
        const fmt_4k = tnx.hint8Format(4096).?;
        var qx_4k = try tnx.quantizeI8(x_4k_2d, fmt_4k, .x, s);
        defer qx_4k.deinit();
        try evalAll(&[_]mlx.mlx_array{ qx_4k.q, qx_4k.s });
        std.debug.print("    out (2048,4096) :", .{});
        for (qkvz_cands) |cand| {
            const cfg = tnx.tune.withFormat(cand.base, fmt_4k).?;
            var w0 = try tnx.gemmI8Block(qx_4k.q, w_out.hint8.q, qx_4k.s, w_out.hint8.s, cfg, .bfloat16, s);
            defer own.drop(&w0);
            try evalSync(w0);
            const t0 = nowNs();
            for (0..3) |i| arr[i] = try tnx.gemmI8Block(qx_4k.q, w_out.hint8.q, qx_4k.s, w_out.hint8.s, cfg, .bfloat16, s);
            try evalAll(arr[0..3]);
            freeSlice(&arr);
            const ms_c = @as(f64, @floatFromInt(nowNs() - t0)) / (3.0 * 1_000_000.0);
            std.debug.print(" {s}={d:.3}", .{ cand.name, ms_c });
        }
        std.debug.print("\n", .{});

        const fmt_8k = tnx.hint8Format(8192).?;
        var qx_8k = try tnx.quantizeI8(n_hc_flat, fmt_8k, .x, s);
        defer qx_8k.deinit();
        try evalAll(&[_]mlx.mlx_array{ qx_8k.q, qx_8k.s });
        const hc_cands = [_]SweepCand{
            .{ .name = "m2_128x64_s1", .base = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .split = 1 } },
            .{ .name = "m2_128x64_s2", .base = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .split = 2 } },
            .{ .name = "m2_256x64_s1", .base = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .split = 1 } },
            .{ .name = "m2_256x64_s2", .base = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .split = 2 } },
            .{ .name = "m2_64x128_s2", .base = .{ .mode = 2, .bm = 64, .bn = 128, .nsg = 8, .swz = 3, .split = 2 } },
            .{ .name = "m2_64x128_s4", .base = .{ .mode = 2, .bm = 64, .bn = 128, .nsg = 8, .swz = 3, .split = 4 } },
        };
        std.debug.print("    hcdn(256,8192)  :", .{});
        for (hc_cands) |cand| {
            const cfg = tnx.tune.withFormat(cand.base, fmt_8k).?;
            var w0 = try tnx.gemmI8Block(qx_8k.q, hcw.down.hint8.q, qx_8k.s, hcw.down.hint8.s, cfg, .bfloat16, s);
            defer own.drop(&w0);
            try evalSync(w0);
            const t0 = nowNs();
            for (0..3) |i| arr[i] = try tnx.gemmI8Block(qx_8k.q, hcw.down.hint8.q, qx_8k.s, hcw.down.hint8.s, cfg, .bfloat16, s);
            try evalAll(arr[0..3]);
            freeSlice(&arr);
            const ms_c = @as(f64, @floatFromInt(nowNs() - t0)) / (3.0 * 1_000_000.0);
            std.debug.print(" {s}={d:.3}", .{ cand.name, ms_c });
        }
        std.debug.print("\n", .{});
    }
}

test "gpu-q4h8: tree verify primitives (PLE tree, GDN recurTree+replay, row_attn.sdpa, QSA tree boundary, topK) match serial 1-by-1" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    // Tree layout ("2,3,2", T=8): parents = [-1, 0, 0, 1, 1, 2, 3, 5]
    const tree_toks = [_]u32{ 17, 23, 5, 41, 11, 29, 3, 37 };
    const tree_parents = [_]i32{ -1, 0, 0, 1, 1, 2, 3, 5 };
    var tree: mtp.TreeSpec = .{ .len = 8 };
    tree.tokens[0..8].* = tree_toks;
    tree.parents[0..8].* = tree_parents;
    tree.finalize();

    // 1. mtp.topKLogProbs parity with optional suppress_mask.
    {
        const M: c_int = 2;
        const V: c_int = 37;
        var raw_l: [M * V]f32 = undefined;
        var mask_arr_b: [V]bool = @splat(false);
        mask_arr_b[5] = true;
        mask_arr_b[19] = true;
        for (0..M) |r| {
            for (0..V) |c_i| {
                raw_l[r * V + c_i] = @as(f32, @floatFromInt(@mod(c_i * (7 + r * 3) + 11 * r, 37))) * 0.25 - 4.0;
            }
        }
        raw_l[5] = 99.0; // must be suppressed
        raw_l[V + 19] = 99.0; // must be suppressed
        var logits_arr = mlx.mlx_array_new_data(&raw_l, &[_]c_int{ M, V }, 2, .float32);
        defer own.drop(&logits_arr);
        var mask_mlx = mlx.mlx_array_new_data(&mask_arr_b, &[_]c_int{V}, 1, .bool_);
        defer own.drop(&mask_mlx);

        var cands: [M * 3]mtp.TopKCandidate = undefined;
        try mtp.topKLogProbs(logits_arr, 3, .{ .ctx = mask_mlx.ctx }, &cands, s);
        for (0..M) |r| {
            var max_v: f32 = -1e30;
            for (0..V) |c_i| if (!mask_arr_b[c_i] and raw_l[r * V + c_i] > max_v) {
                max_v = raw_l[r * V + c_i];
            };
            var lse_sum: f64 = 0.0;
            for (0..V) |c_i| if (!mask_arr_b[c_i]) {
                lse_sum += @exp(@as(f64, raw_l[r * V + c_i] - max_v));
            };
            const lse = max_v + @as(f32, @floatCast(@log(lse_sum)));
            try testing.expect(!mask_arr_b[cands[r * 3].tok]);
            for (0..3) |j| {
                const cnd = cands[r * 3 + j];
                const expected_lp = raw_l[r * V + cnd.tok] - lse;
                try testing.expectApproxEqAbs(expected_lp, cnd.lp, 1e-4);
                if (j > 0) try testing.expect(cands[r * 3 + j - 1].lp >= cnd.lp);
            }
        }
    }

    // 2. PLE gatherEmbeddingTree + tree dilated conv (K=4, dilation=3) + advancePrevPath vs serial 1-by-1.
    {
        const hash = try ple_table.NgramHash.init(64, 3, 2, 128, 1, 777, 1, 0);
        const nh: usize = hash.n_heads;
        const last_h = nh - 1;
        const total_rows: usize = @intCast(hash.offsets[last_h] + hash.vocab[last_h]);
        const dim: u32 = 8;
        const row_bytes: usize = @as(usize, dim) * 2;
        const map_len = std.mem.alignForward(usize, total_rows * row_bytes, std.heap.pageSize());
        const mem = try std.posix.mmap(null, map_len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
        var tbl: ple_table.EmbeddedBf16Table = .{
            .allocator = alloc,
            .files = &.{},
            .shards = &.{},
            .rows = total_rows,
            .dim = dim,
            .payload_bytes = total_rows * row_bytes,
            .held = mem,
        };
        defer tbl.unhold();

        const tbl_u16 = std.mem.bytesAsSlice(u16, mem[0 .. total_rows * row_bytes]);
        for (tbl_u16, 0..) |*v, idx| {
            // Valid non-NaN bf16 values in [-1.5, 1.5]
            const f: f32 = (@as(f32, @floatFromInt(@mod(idx * 17 + 3, 97))) - 48.0) / 32.0;
            const bits: u32 = @bitCast(f);
            v.* = @intCast(bits >> 16);
        }

        const k_size: c_int = 4;
        const dilation: c_int = 3;
        const state_len: c_int = (k_size - 1) * dilation;
        const ch: c_int = @intCast(nh * dim); // 16

        var st_init: ple.PleSlotState = .{};
        defer st_init.deinit();
        var init_cs = try makeRandBf16(1801, &[_]c_int{ 1, state_len, ch }, 0.5, s);
        defer own.drop(&init_cs);
        st_init.conv_state.set(own.take(&init_cs));
        const warmup = [_]u32{ 4, 9 };
        var w_emb = try ple.gatherEmbedding(alloc, &hash, &tbl, &st_init, &warmup, 1, 2);
        own.drop(&w_emb);

        var gvn_tree = try makeRandBf16(1802, &[_]c_int{ 1, 8, ch }, 0.4, s);
        defer own.drop(&gvn_tree);
        var conv_w = try makeRandBf16(1803, &[_]c_int{ ch, k_size, 1 }, 0.3, s);
        defer own.drop(&conv_w);

        var tree_emb = try ple.gatherEmbeddingTree(alloc, &hash, &tbl, &st_init, &tree_toks, &tree_parents, 8);
        defer own.drop(&tree_emb);
        const tree_emb_f = try readF32(tree_emb, s);
        defer alloc.free(tree_emb_f);

        // Compute tree dilated conv identically to `mtp.pleVerifyLayer`.
        var conv_cat = blk_cc: {
            const vec = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ st_init.conv_state.get(), gvn_tree }, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            var c_out = mlx.mlx_array_new();
            defer own.drop(&c_out);
            try mlx.check(mlx.mlx_concatenate_axis(&c_out, vec, 1, s));
            break :blk_cc own.take(&c_out).unwrap();
        };
        defer own.drop(&conv_cat);
        var tap_idx: [8 * 4]i32 = undefined;
        for (0..8) |r| {
            const dr: c_int = tree.depths[r];
            for (0..4) |tap| {
                const dist: c_int = @as(c_int, @intCast(3 - tap)) * dilation;
                if (dr >= dist) {
                    var a: i32 = @intCast(r);
                    var stp = dist;
                    while (stp > 0) : (stp -= 1) a = tree_parents[@intCast(a)];
                    tap_idx[r * 4 + tap] = state_len + a;
                } else {
                    tap_idx[r * 4 + tap] = state_len - (dist - dr);
                }
            }
        }
        var cc2 = mlx.mlx_array_new();
        defer own.drop(&cc2);
        try mlx.check(mlx.mlx_reshape(&cc2, conv_cat, &[_]c_int{ state_len + 8, ch }, 2, s));
        var t_arr = mlx.mlx_array_new_data(&tap_idx, &[_]c_int{32}, 1, .int32);
        defer own.drop(&t_arr);
        var gath = mlx.mlx_array_new();
        defer own.drop(&gath);
        try mlx.check(mlx.mlx_take_axis(&gath, cc2, t_arr, 0, s));
        var g3 = mlx.mlx_array_new();
        defer own.drop(&g3);
        try mlx.check(mlx.mlx_reshape(&g3, gath, &[_]c_int{ 8, 4, ch }, 3, s));
        var g3f = mlx.mlx_array_new();
        defer own.drop(&g3f);
        try mlx.check(mlx.mlx_astype(&g3f, g3, .float32, s));
        var w2 = mlx.mlx_array_new();
        defer own.drop(&w2);
        try mlx.check(mlx.mlx_reshape(&w2, conv_w, &[_]c_int{ ch, 4 }, 2, s));
        var wt = mlx.mlx_array_new();
        defer own.drop(&wt);
        try mlx.check(mlx.mlx_transpose_axes(&wt, w2, &[_]c_int{ 1, 0 }, 2, s));
        var wt3 = mlx.mlx_array_new();
        defer own.drop(&wt3);
        try mlx.check(mlx.mlx_reshape(&wt3, wt, &[_]c_int{ 1, 4, ch }, 3, s));
        var wtf = mlx.mlx_array_new();
        defer own.drop(&wtf);
        try mlx.check(mlx.mlx_astype(&wtf, wt3, .float32, s));
        var prd = mlx.mlx_array_new();
        defer own.drop(&prd);
        try mlx.check(mlx.mlx_multiply(&prd, g3f, wtf, s));
        var smf = mlx.mlx_array_new();
        defer own.drop(&smf);
        try mlx.check(mlx.mlx_sum_axis(&smf, prd, 1, false, s));
        var conv_tree_bf = mlx.mlx_array_new();
        defer own.drop(&conv_tree_bf);
        try mlx.check(mlx.mlx_astype(&conv_tree_bf, smf, .bfloat16, s));
        const tree_conv_f = try readF32(conv_tree_bf, s);
        defer alloc.free(tree_conv_f);

        // Verify all branches {0,1,3,6} and {0,2,5} and {0,2,7} serially.
        const branches = [_][]const i32{
            &.{ 0, 1, 3, 6 },
            &.{ 0, 2, 5, 7 },
            &.{ 0, 1, 4 },
        };
        const st3_ple = [_]c_int{ 1, 1, 1 };
        const emb_ch: usize = @intCast(ch);
        for (branches) |br| {
            var ser_cs = try cmm.cloneArr(st_init.conv_state.get());
            defer own.drop(&ser_cs);
            var st_ser: ple.PleSlotState = .{
                .prev = st_init.prev,
                .prev_valid = st_init.prev_valid,
            };
            defer st_ser.deinit();
            st_ser.conv_state.set(own.take(&ser_cs));

            var gvn_rows: [4]mlx.mlx_array = @splat(.{});
            defer freeSlice(&gvn_rows);
            var b_toks: [4]u32 = undefined;
            for (br, 0..) |node_idx, bi| {
                b_toks[bi] = tree_toks[@intCast(node_idx)];
                var g_sl = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(&g_sl, gvn_tree, &[_]c_int{ 0, node_idx, 0 }, 3, &[_]c_int{ 1, node_idx + 1, ch }, 3, &st3_ple, 3, s));
                gvn_rows[bi] = g_sl;
            }
            var ser_emb = try ple.gatherEmbedding(alloc, &hash, &tbl, &st_ser, b_toks[0..br.len], 1, @intCast(br.len));
            defer own.drop(&ser_emb);
            const ser_emb_f = try readF32(ser_emb, s);
            defer alloc.free(ser_emb_f);

            var b_gvn = blk_bg: {
                const vec = mlx.mlx_vector_array_new_data(&gvn_rows, br.len);
                defer _ = mlx.mlx_vector_array_free(vec);
                var c_o = mlx.mlx_array_new();
                defer own.drop(&c_o);
                try mlx.check(mlx.mlx_concatenate_axis(&c_o, vec, 1, s));
                break :blk_bg own.take(&c_o).unwrap();
            };
            defer own.drop(&b_gvn);
            var ser_cat = blk_sc: {
                const vec = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ st_ser.conv_state.get(), b_gvn }, 2);
                defer _ = mlx.mlx_vector_array_free(vec);
                var c_o = mlx.mlx_array_new();
                defer own.drop(&c_o);
                try mlx.check(mlx.mlx_concatenate_axis(&c_o, vec, 1, s));
                break :blk_sc own.take(&c_o).unwrap();
            };
            defer own.drop(&ser_cat);
            var ser_conv = mlx.mlx_array_new();
            defer own.drop(&ser_conv);
            try mlx.check(mlx.mlx_conv1d(&ser_conv, ser_cat, conv_w, 1, 0, dilation, ch, s));
            const ser_conv_f = try readF32(ser_conv, s);
            defer alloc.free(ser_conv_f);

            for (br, 0..) |node_idx, bi| {
                const nu: usize = @intCast(node_idx);
                try testing.expectEqualSlices(f32, ser_emb_f[bi * emb_ch ..][0..emb_ch], tree_emb_f[nu * emb_ch ..][0..emb_ch]);
                for (0..emb_ch) |ci| {
                    try testing.expectApproxEqAbs(ser_conv_f[bi * emb_ch + ci], tree_conv_f[nu * emb_ch + ci], 1e-2);
                }
            }

            // Check `advancePrevPath` matches serial `st_ser.prev`.
            var st_adv: ple.PleSlotState = .{
                .prev = st_init.prev,
                .prev_valid = st_init.prev_valid,
            };
            ple.advancePrevPath(&st_adv, 0, &tree_toks, br, 2);
            try testing.expectEqualSlices(u32, st_ser.prev[0..2], st_adv.prev[0..2]);
        }
    }

    // 3. GDN recurTree + gdnNormGateFused + replay vs serial 1-by-1 GDN recur (Qwen4 hk=16, hv=32, dk=128, dv=128).
    {
        const hk: c_int = 16;
        const hv: c_int = 32;
        const dk: c_int = 128;
        const dv: c_int = 128;
        const g_geom: gdn_dec.Geometry = .{ .hk = hk, .hv = hv, .dk = dk, .dv = dv };
        const conv_dim = 2 * hk * dk + hv * dv;
        const val_dim = hv * dv;

        var qkv = try makeRandBf16(1810, &[_]c_int{ 1, 8, conv_dim }, 0.25, s);
        defer own.drop(&qkv);
        var z = try makeRandBf16(1811, &[_]c_int{ 1, 8, val_dim }, 0.25, s);
        defer own.drop(&z);
        var a = try makeRandBf16(1812, &[_]c_int{ 1, 8, hv }, 0.2, s);
        defer own.drop(&a);
        var b = try makeRandBf16(1813, &[_]c_int{ 1, 8, hv }, 0.2, s);
        defer own.drop(&b);
        var conv_in = try makeRandBf16(1814, &[_]c_int{ 1, 3, conv_dim }, 0.25, s);
        defer own.drop(&conv_in);
        var ssm_in_bf = try makeRandBf16(1815, &[_]c_int{ 1, hv, dv, dk }, 0.1, s);
        defer own.drop(&ssm_in_bf);
        var ssm_in = mlx.mlx_array_new();
        defer own.drop(&ssm_in);
        try mlx.check(mlx.mlx_astype(&ssm_in, ssm_in_bf, .float32, s));
        var conv_w = try makeRandBf16(1816, &[_]c_int{ conv_dim, 4, 1 }, 0.2, s);
        defer own.drop(&conv_w);
        var a_log = try makeRandBf16(1817, &[_]c_int{hv}, 0.2, s);
        defer own.drop(&a_log);
        var dt_bias = try makeRandBf16(1818, &[_]c_int{hv}, 0.2, s);
        defer own.drop(&dt_bias);
        var norm_w = try makeRandBf16(1819, &[_]c_int{dv}, 0.3, s);
        defer own.drop(&norm_w);
        var q_sc = try cmm.scalarOf(1.0 / @sqrt(@as(f32, @floatFromInt(dk))), .bfloat16, s);
        defer own.drop(&q_sc);
        var k_sc = try cmm.scalarOf(1.0 / @sqrt(@as(f32, @floatFromInt(dk))), .bfloat16, s);
        defer own.drop(&k_sc);
        var eps_arr = try cmm.scalarOf(1e-6, .float32, s);
        defer own.drop(&eps_arr);

        var t_tbl: [6 * 8]i32 = undefined;
        gdn_dec.treeTable(&tree_parents, &t_tbl);
        var tbl_arr = mlx.mlx_array_new_data(&t_tbl, &[_]c_int{6 * 8}, 1, .int32);
        defer own.drop(&tbl_arr);

        var rec = (try gdn_dec.recurTree(g_geom, 8, .{
            .qkv = qkv,
            .z = z,
            .a = a,
            .b = b,
            .conv_state = conv_in,
            .ssm_state = ssm_in,
            .conv_w = conv_w,
            .A_log = a_log,
            .dt_bias = dt_bias,
            .q_scale = q_sc,
            .k_scale = k_sc,
            .norm_w = norm_w,
            .eps = eps_arr,
            .signs = .{},
        }, null, tbl_arr, s)) orelse return error.GdnRecurTreeNull;
        defer own.drop(&rec.y);
        defer own.drop(&rec.conv_input);
        defer own.drop(&rec.prework.k);
        defer own.drop(&rec.prework.v);
        defer own.drop(&rec.prework.gb);

        var gated_tree = (try gdn_fused.gdnNormGateFused(s, rec.y, z, 0, val_dim, norm_w, eps_arr, false, hv, dv, 1, 8)) orelse return error.GdnNormGateNull;
        defer own.drop(&gated_tree);
        const gated_f = try readF32(gated_tree, s);
        defer alloc.free(gated_f);

        // Compare against serial 1-by-1 `gdn_dec.recur` + `gdnNormGateFused` on {0,2,5,7} and replay L=1..4.
        const br = [_]i32{ 0, 2, 5, 7 };
        const st3_g = [_]c_int{ 1, 1, 1 };
        for (1..br.len + 1) |L| {
            var cur_c = try cmm.cloneArr(conv_in);
            var cur_s = try cmm.cloneArr(ssm_in);
            defer own.drop(&cur_c);
            defer own.drop(&cur_s);
            for (br[0..L]) |ni| {
                var qkv1 = mlx.mlx_array_new();
                defer own.drop(&qkv1);
                var z1 = mlx.mlx_array_new();
                defer own.drop(&z1);
                var a1 = mlx.mlx_array_new();
                defer own.drop(&a1);
                var b1 = mlx.mlx_array_new();
                defer own.drop(&b1);
                try mlx.check(mlx.mlx_slice(&qkv1, qkv, &[_]c_int{ 0, ni, 0 }, 3, &[_]c_int{ 1, ni + 1, conv_dim }, 3, &st3_g, 3, s));
                try mlx.check(mlx.mlx_slice(&z1, z, &[_]c_int{ 0, ni, 0 }, 3, &[_]c_int{ 1, ni + 1, val_dim }, 3, &st3_g, 3, s));
                try mlx.check(mlx.mlx_slice(&a1, a, &[_]c_int{ 0, ni, 0 }, 3, &[_]c_int{ 1, ni + 1, hv }, 3, &st3_g, 3, s));
                try mlx.check(mlx.mlx_slice(&b1, b, &[_]c_int{ 0, ni, 0 }, 3, &[_]c_int{ 1, ni + 1, hv }, 3, &st3_g, 3, s));
                var r1 = (try gdn_dec.recur(g_geom, .{
                    .qkv = qkv1,
                    .z = z1,
                    .a = a1,
                    .b = b1,
                    .conv_state = cur_c,
                    .ssm_state = cur_s,
                    .conv_w = conv_w,
                    .A_log = a_log,
                    .dt_bias = dt_bias,
                    .q_scale = q_sc,
                    .k_scale = k_sc,
                    .norm_w = norm_w,
                    .eps = eps_arr,
                    .signs = .{},
                }, s)) orelse return error.GdnRecurNull;
                var g1 = (try gdn_fused.gdnNormGateFused(s, r1.y, z1, 0, val_dim, norm_w, eps_arr, false, hv, dv, 1, 1)) orelse return error.GdnNormGateNull;
                defer own.drop(&r1.y);
                defer own.drop(&g1);
                const g1_f = try readF32(g1, s);
                defer alloc.free(g1_f);
                const nu: usize = @intCast(ni);
                const row_off = nu * @as(usize, @intCast(val_dim));
                try testing.expect(cosine(g1_f, gated_f[row_off..][0..@intCast(val_dim)]) > 0.99995);

                own.drop(&cur_c);
                own.drop(&cur_s);
                cur_c = r1.conv_state;
                cur_s = r1.ssm_state;
            }

            var conv_rows: [3]i32 = undefined;
            for (0..3) |ci| {
                const ps = L + ci;
                conv_rows[ci] = if (ps < 3) @intCast(ps) else 3 + br[ps - 3];
            }
            var rep = (try gdn_dec.replay(g_geom, ssm_in, rec.prework, br[0..L], rec.conv_input, conv_rows, s)) orelse return error.GdnReplayNull;
            defer own.drop(&rep.ssm_state);
            defer own.drop(&rep.conv_state);

            const s_ref = try readF32(cur_s, s);
            defer alloc.free(s_ref);
            const s_got = try readF32(rep.ssm_state, s);
            defer alloc.free(s_got);
            const c_ref = try readF32(cur_c, s);
            defer alloc.free(c_ref);
            const c_got = try readF32(rep.conv_state, s);
            defer alloc.free(c_got);
            try testing.expect(cosine(s_got, s_ref) > 0.99999);
            try testing.expectEqualSlices(f32, c_ref, c_got);
        }
    }

    // 4. row_attn.sdpa tree parity at H=8, HKV=2, D=256 (fits 32KB TG) AND mtp.denseTreeSdpa parity at Qwen4 H=16, HKV=2, D=256 vs serial 1-by-1.
    {
        const p_hist: c_int = 64;
        const hd: c_int = 256;
        const h_kv: c_int = 2;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        var path_flat: [8 * 4]i32 = undefined;
        tree.fillRowAttnPaths(&path_flat);
        var d_arr = mlx.mlx_array_new_data(&tree.depths, &[_]c_int{8}, 1, .int32);
        defer own.drop(&d_arr);
        var p_arr = mlx.mlx_array_new_data(&path_flat, &[_]c_int{ 8, 4 }, 2, .int32);
        defer own.drop(&p_arr);

        var fk = try makeRandBf16(1821, &[_]c_int{ 1, h_kv, p_hist + 8, hd }, 0.3, s);
        defer own.drop(&fk);
        var fv = try makeRandBf16(1822, &[_]c_int{ 1, h_kv, p_hist + 8, hd }, 0.3, s);
        defer own.drop(&fv);

        // 4a. row_attn.sdpa vs denseTreeSdpa at H=8 (G=4).
        {
            var q_8 = try makeRandBf16(1820, &[_]c_int{ 1, 8, 8, hd }, 0.3, s);
            defer own.drop(&q_8);
            var ra_out = mlx.mlx_array_new();
            defer own.drop(&ra_out);
            try testing.expect(try row_attn.sdpa(&ra_out, q_8, fk, fv, scale, .{ .depth = d_arr, .path = p_arr, .max_depth = 3 }, s));
            var ref_8 = try mtp.denseTreeSdpa(q_8, fk, fv, p_hist, 8, tree.anc_masks[0..8], scale, s);
            defer own.drop(&ref_8);
            const got_8 = try readF32(ra_out, s);
            defer alloc.free(got_8);
            const exp_8 = try readF32(ref_8, s);
            defer alloc.free(exp_8);
            try testing.expect(cosine(got_8, exp_8) > 0.9999);
        }

        // 4b. denseTreeSdpa at Qwen4 H=16, HKV=2, D=256 vs serial 1-by-1 causal SDPA along branches.
        {
            const h_q: c_int = 16;
            var q_16 = try makeRandBf16(1825, &[_]c_int{ 1, h_q, 8, hd }, 0.3, s);
            defer own.drop(&q_16);
            var tree_out = try mtp.denseTreeSdpa(q_16, fk, fv, p_hist, 8, tree.anc_masks[0..8], scale, s);
            defer own.drop(&tree_out);
            const tree_f = try readF32(tree_out, s);
            defer alloc.free(tree_f);

            const branches = [_][]const i32{
                &.{ 0, 1, 3, 6 },
                &.{ 0, 2, 5, 7 },
            };
            var none_mask = mlx.mlx_array_new();
            defer own.drop(&none_mask);
            const st4_d = [_]c_int{ 1, 1, 1, 1 };
            for (branches) |br| {
                var ser_k = mlx.mlx_array_new();
                defer own.drop(&ser_k);
                var ser_v = mlx.mlx_array_new();
                defer own.drop(&ser_v);
                try mlx.check(mlx.mlx_slice(&ser_k, fk, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, h_kv, p_hist, hd }, 4, &st4_d, 4, s));
                try mlx.check(mlx.mlx_slice(&ser_v, fv, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, h_kv, p_hist, hd }, 4, &st4_d, 4, s));

                for (br) |ni| {
                    var q1 = mlx.mlx_array_new();
                    defer own.drop(&q1);
                    var k1 = mlx.mlx_array_new();
                    defer own.drop(&k1);
                    var v1 = mlx.mlx_array_new();
                    defer own.drop(&v1);
                    try mlx.check(mlx.mlx_slice(&q1, q_16, &[_]c_int{ 0, 0, ni, 0 }, 4, &[_]c_int{ 1, h_q, ni + 1, hd }, 4, &st4_d, 4, s));
                    try mlx.check(mlx.mlx_slice(&k1, fk, &[_]c_int{ 0, 0, p_hist + ni, 0 }, 4, &[_]c_int{ 1, h_kv, p_hist + ni + 1, hd }, 4, &st4_d, 4, s));
                    try mlx.check(mlx.mlx_slice(&v1, fv, &[_]c_int{ 0, 0, p_hist + ni, 0 }, 4, &[_]c_int{ 1, h_kv, p_hist + ni + 1, hd }, 4, &st4_d, 4, s));

                    const next_k = blk_k: {
                        const vec = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ ser_k, k1 }, 2);
                        defer _ = mlx.mlx_vector_array_free(vec);
                        var o = mlx.mlx_array_new();
                        defer own.drop(&o);
                        try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 2, s));
                        break :blk_k own.take(&o).unwrap();
                    };
                    const next_v = blk_v: {
                        const vec = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ ser_v, v1 }, 2);
                        defer _ = mlx.mlx_vector_array_free(vec);
                        var o = mlx.mlx_array_new();
                        defer own.drop(&o);
                        try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 2, s));
                        break :blk_v own.take(&o).unwrap();
                    };
                    own.drop(&ser_k);
                    own.drop(&ser_v);
                    ser_k = next_k;
                    ser_v = next_v;

                    var ser_out = mlx.mlx_array_new();
                    defer own.drop(&ser_out);
                    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&ser_out, q1, ser_k, ser_v, scale, "", none_mask, .{}, false, s));
                    const ser_f = try readF32(ser_out, s);
                    defer alloc.free(ser_f);
                    for (0..@as(usize, @intCast(h_q))) |hh| {
                        const off_s = hh * @as(usize, @intCast(hd));
                        const off_t = (hh * 8 + @as(usize, @intCast(ni))) * @as(usize, @intCast(hd));
                        try testing.expect(cosine(ser_f[off_s..][0..@intCast(hd)], tree_f[off_t..][0..@intCast(hd)]) > 0.9999);
                    }
                }
            }
        }
    }

    // 5. mtp.qsaSelectTreeBlocks + tnx.qsa.qsaGatherSdpaTreeExact boundary parity across p0=504..507.
    {
        const cfg: cfg_mod.Config = .{
            .indexer_n_heads = 4,
            .indexer_head_dim = 128,
            .indexer_compress_ratio = 4,
            .indexer_budget = 256,
            .partial_rotary_factor = 0.25,
            .head_dim = 256,
            .num_attention_heads = 16,
            .num_key_value_heads = 2,
        };
        const ratio: c_int = 4;
        const n_idx: c_int = 4;
        const idx_hd: c_int = 128;
        const hq: c_int = 16;
        const hkv: c_int = 2;
        const hd: c_int = 256;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

        const empty_lw: h8l.LinearWeight = .{ .bf16 = .{} };
        var aw: attn.FullAttnWeights = .{
            .q_proj = empty_lw,
            .k_proj = empty_lw,
            .v_proj = empty_lw,
            .o_proj = empty_lw,
            .q_norm = .{},
            .k_norm = .{},
            .idx_qk = empty_lw,
            .idx_q_norm = try makeRandBf16(1830, &[_]c_int{idx_hd}, 0.5, s),
            .idx_k_norm = try makeRandBf16(1831, &[_]c_int{idx_hd}, 0.5, s),
        };
        defer own.drop(&aw.idx_q_norm);
        defer own.drop(&aw.idx_k_norm);

        var path_flat: [8 * 4]i32 = undefined;
        tree.fillRowAttnPaths(&path_flat);

        const p0_cases = [_]c_int{ 504, 505, 506, 507 };
        for (p0_cases) |p0_val| {
            const nb_hist = @divTrunc(p0_val, ratio);
            const n_htail = @rem(p0_val, ratio);

            var ql: attn.QsaSlotLayer = .{ .hist_len = p0_val };
            defer ql.deinit();
            {
                var pooled_init = try makeRandBf16(1840 + @as(u64, @intCast(p0_val)), &[_]c_int{ 1, nb_hist, idx_hd }, 0.4, s);
                defer own.drop(&pooled_init);
                ql.pooled.set(own.take(&pooled_init));
            }
            if (n_htail > 0) {
                var raw_tail_init = try makeRandBf16(1850 + @as(u64, @intCast(p0_val)), &[_]c_int{ 1, n_htail, idx_hd }, 0.4, s);
                defer own.drop(&raw_tail_init);
                ql.raw_tail.set(own.take(&raw_tail_init));
            }

            var qk = try makeRandBf16(1860 + @as(u64, @intCast(p0_val)), &[_]c_int{ 1, 8, (n_idx + 1) * idx_hd }, 0.4, s);
            defer own.drop(&qk);
            var k_raw = mlx.mlx_array_new();
            defer own.drop(&k_raw);
            try mlx.check(mlx.mlx_slice(&k_raw, qk, &[_]c_int{ 0, 0, n_idx * idx_hd }, 3, &[_]c_int{ 1, 8, (n_idx + 1) * idx_hd }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));

            var blocks = try mtp.qsaSelectTreeBlocks(&cfg, &aw, &ql, qk, k_raw, tree.depths[0..8], &path_flat, 4, tree.max_depth, p0_val, 0, s);
            defer own.drop(&blocks);
            try testing.expect(blocks.ctx != null);

            var hk_arr = try makeRandBf16(1870 + @as(u64, @intCast(p0_val)), &[_]c_int{ 1, hkv, p0_val, hd }, 0.3, s);
            defer own.drop(&hk_arr);
            var hv_arr = try makeRandBf16(1880 + @as(u64, @intCast(p0_val)), &[_]c_int{ 1, hkv, p0_val, hd }, 0.3, s);
            defer own.drop(&hv_arr);
            var nk_arr = try makeRandBf16(1890 + @as(u64, @intCast(p0_val)), &[_]c_int{ 1, hkv, 8, hd }, 0.3, s);
            defer own.drop(&nk_arr);
            var nv_arr = try makeRandBf16(1900 + @as(u64, @intCast(p0_val)), &[_]c_int{ 1, hkv, 8, hd }, 0.3, s);
            defer own.drop(&nv_arr);
            var q_arr = try makeRandBf16(1910 + @as(u64, @intCast(p0_val)), &[_]c_int{ 1, hq, 8, hd }, 0.3, s);
            defer own.drop(&q_arr);

            const nb_tot = @divTrunc(p0_val + tree.max_depth + 1, ratio);
            const nb_limit: c_int = if (nb_tot > nb_hist) nb_hist + 1 else 0;
            var anc_arr = mlx.mlx_array_new_data(&tree.anc_masks, &[_]c_int{8}, 1, .uint32);
            defer own.drop(&anc_arr);
            var tree_out = try tnx.qsa.qsaGatherSdpaTreeExact(q_arr, hk_arr, hv_arr, nk_arr, nv_arr, blocks, anc_arr, p0_val, ratio, scale, nb_limit, s);
            defer own.drop(&tree_out);
            const tree_f = try readF32(tree_out, s);
            defer alloc.free(tree_f);

            // Check branch `{0, 2, 5, 7}` serially using `qsaCommitRawKeys` + single-row QSA!
            const br = [_]i32{ 0, 2, 5, 7 };
            var ser_ql: attn.QsaSlotLayer = .{ .hist_len = ql.hist_len };
            defer ser_ql.deinit();
            var ser_pooled = try cmm.cloneArr(ql.pooled.get());
            defer own.drop(&ser_pooled);
            ser_ql.pooled.set(own.take(&ser_pooled));
            var ser_tail: mlx.mlx_array = if (ql.raw_tail.get().ctx != null) try cmm.cloneArr(ql.raw_tail.get()) else .{};
            defer own.drop(&ser_tail);
            ser_ql.raw_tail.set(own.take(&ser_tail));
            var ser_k = try cmm.cloneArr(hk_arr);
            var ser_v = try cmm.cloneArr(hv_arr);
            defer own.drop(&ser_k);
            defer own.drop(&ser_v);

            const b_sh = mlx.getShape(blocks);

            for (br, 0..) |ni, bi| {
                const st3_q = [_]c_int{ 1, 1, 1 };
                const st4_q = [_]c_int{ 1, 1, 1, 1 };
                var rk1 = mlx.mlx_array_new();
                defer own.drop(&rk1);
                try mlx.check(mlx.mlx_slice(&rk1, k_raw, &[_]c_int{ 0, ni, 0 }, 3, &[_]c_int{ 1, ni + 1, idx_hd }, 3, &st3_q, 3, s));
                var qk1 = mlx.mlx_array_new();
                defer own.drop(&qk1);
                try mlx.check(mlx.mlx_slice(&qk1, qk, &[_]c_int{ 0, ni, 0 }, 3, &[_]c_int{ 1, ni + 1, (n_idx + 1) * idx_hd }, 3, &st3_q, 3, s));
                var depth0 = [_]i32{0};
                var path0 = [_]i32{0};
                const step_pos: c_int = p0_val + @as(c_int, @intCast(bi));
                var ser_blk = try mtp.qsaSelectTreeBlocks(&cfg, &aw, &ser_ql, qk1, rk1, &depth0, &path0, 1, 0, step_pos, 0, s);
                defer own.drop(&ser_blk);
                try mtp.qsaCommitRawKeys(&cfg, &aw, &ser_ql, rk1, ser_ql.hist_len, 0, 1, 1, s);

                // Compare node `ni`'s selected blocks `[1, kb]` with serial `ser_blk [1, kb]` (`commit` already included step `bi`).
                // Wait: at step `bi`, serial query `qk1` was at position `step_pos` with `ser_ql` ALREADY updated by `rk1`!
                var t_blk_sl = blk_ts: {
                    var sl = mlx.mlx_array_new();
                    defer own.drop(&sl);
                    try mlx.check(mlx.mlx_slice(&sl, blocks, &[_]c_int{ 0, ni, 0 }, 3, &[_]c_int{ 1, ni + 1, b_sh[2] }, 3, &st3_q, 3, s));
                    var c_sl = mlx.mlx_array_new();
                    defer own.drop(&c_sl);
                    try mlx.check(mlx.mlx_contiguous(&c_sl, sl, false, s));
                    try mlx.check(mlx.mlx_array_eval(c_sl));
                    break :blk_ts own.take(&c_sl).unwrap();
                };
                defer own.drop(&t_blk_sl);
                var s_blk_c = blk_ss: {
                    var c_ss = mlx.mlx_array_new();
                    defer own.drop(&c_ss);
                    try mlx.check(mlx.mlx_contiguous(&c_ss, ser_blk, false, s));
                    try mlx.check(mlx.mlx_array_eval(c_ss));
                    break :blk_ss own.take(&c_ss).unwrap();
                };
                defer own.drop(&s_blk_c);

                const tp = mlx.mlx_array_data_int32(t_blk_sl) orelse return error.Unreadable;
                const sp = mlx.mlx_array_data_int32(s_blk_c) orelse return error.Unreadable;
                try testing.expectEqualSlices(i32, sp[0..@intCast(b_sh[2])], tp[0..@intCast(b_sh[2])]);

                // Also verify SDPA output for node `ni` matches serial `qsaGatherSdpaTreeExact` at depth `bi`.
                var q1 = mlx.mlx_array_new();
                defer own.drop(&q1);
                var nk1 = mlx.mlx_array_new();
                defer own.drop(&nk1);
                var nv1 = mlx.mlx_array_new();
                defer own.drop(&nv1);
                try mlx.check(mlx.mlx_slice(&q1, q_arr, &[_]c_int{ 0, 0, ni, 0 }, 4, &[_]c_int{ 1, hq, ni + 1, hd }, 4, &st4_q, 4, s));
                try mlx.check(mlx.mlx_slice(&nk1, nk_arr, &[_]c_int{ 0, 0, ni, 0 }, 4, &[_]c_int{ 1, hkv, ni + 1, hd }, 4, &st4_q, 4, s));
                try mlx.check(mlx.mlx_slice(&nv1, nv_arr, &[_]c_int{ 0, 0, ni, 0 }, 4, &[_]c_int{ 1, hkv, ni + 1, hd }, 4, &st4_q, 4, s));

                var ser_out = try tnx.qsa.qsaGatherSdpaTree(q1, ser_k, ser_v, nk1, nv1, ser_blk, null, step_pos, ratio, scale, s);
                defer own.drop(&ser_out);
                const ser_f = try readF32(ser_out, s);
                defer alloc.free(ser_f);

                // Extract row `ni` from `tree_f` (`[1, hq, 8, hd]`).
                for (0..@as(usize, @intCast(hq))) |hh| {
                    const h_off_s = hh * @as(usize, @intCast(hd));
                    const h_off_t = (hh * 8 + @as(usize, @intCast(ni))) * @as(usize, @intCast(hd));
                    try testing.expect(cosine(ser_f[h_off_s..][0..@intCast(hd)], tree_f[h_off_t..][0..@intCast(hd)]) > 0.9999);
                }

                // Append nk1/nv1 onto ser_k/ser_v for next step in branch.
                const next_sk = blk_k: {
                    const vec = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ ser_k, nk1 }, 2);
                    defer _ = mlx.mlx_vector_array_free(vec);
                    var o = mlx.mlx_array_new();
                    defer own.drop(&o);
                    try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 2, s));
                    break :blk_k own.take(&o).unwrap();
                };
                const next_sv = blk_v: {
                    const vec = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ ser_v, nv1 }, 2);
                    defer _ = mlx.mlx_vector_array_free(vec);
                    var o = mlx.mlx_array_new();
                    defer own.drop(&o);
                    try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 2, s));
                    break :blk_v own.take(&o).unwrap();
                };
                own.drop(&ser_k);
                own.drop(&ser_v);
                ser_k = next_sk;
                ser_v = next_sv;
            }
        }
    }
}

test "gpu-q4h8: W8A8 small-M (K=256 RF narrow fused, B256F SIMD/NAX, MoE W8A8) parity and zero default W8A16" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    const base_st = h8l.stats();

    // 1. K=256 RF through h8l.matmul must engage gemmI8NarrowFused (W8A8), NOT W8A16!
    {
        const k: c_int = 256;
        const n: c_int = 8192;
        const fmt = tnx.hint8Format(@intCast(k)).?;
        var w_bf = try makeRandBf16(8101, &[_]c_int{ n, k }, 0.2, s);
        defer own.drop(&w_bf);
        var qw = try tnx.quantizeI8(w_bf, fmt, .w, s);
        defer qw.deinit();
        var w_t = mlx.mlx_array_new();
        defer own.drop(&w_t);
        try mlx.check(mlx.mlx_transpose(&w_t, w_bf, s));
        const lw_h8: h8l.LinearWeight = .{ .hint8 = .{ .q = qw.q, .s = qw.s, .fmt = fmt, .rows = @intCast(n), .cols = @intCast(k) } };
        const lw_bf: h8l.LinearWeight = .{ .bf16 = w_t };

        var x3 = try makeRandBf16(8102, &[_]c_int{ 3, k }, 0.4, s);
        defer own.drop(&x3);
        var y_h8 = try h8l.matmul(x3, &lw_h8, null, s);
        defer own.drop(&y_h8);
        var y_ref = try h8l.matmul(x3, &lw_bf, null, s);
        defer own.drop(&y_ref);
        const a = try readF32(y_h8, s);
        defer alloc.free(a);
        const b = try readF32(y_ref, s);
        defer alloc.free(b);
        try testing.expect(cosine(a, b) > 0.999);

        const after_st = h8l.stats();
        try testing.expectEqual(base_st.gemv_hw, after_st.gemv_hw);
        try testing.expectEqual(base_st.gemv_hw_b256, after_st.gemv_hw_b256);
        try testing.expect(after_st.gemm_narrow > base_st.gemm_narrow);
    }

    // 2. B256F M=3 W8A8 SIMD GEMV + NAX narrow B256F parity vs BF16 reference.
    {
        const m: c_int = 3;
        const k: c_int = 2048;
        const n: c_int = 4096;
        const fmt = tnx.hint8Format(@intCast(k)).?;
        var w_bf = try makeRandBf16(8201, &[_]c_int{ n, k }, 0.2, s);
        defer own.drop(&w_bf);
        var qw = try tnx.quantizeI8(w_bf, fmt, .w, s);
        defer qw.deinit();
        var w_t = mlx.mlx_array_new();
        defer own.drop(&w_t);
        try mlx.check(mlx.mlx_transpose(&w_t, w_bf, s));
        const lw_bf: h8l.LinearWeight = .{ .bf16 = w_t };

        var x3 = try makeRandBf16(8202, &[_]c_int{ m, k }, 0.3, s);
        defer own.drop(&x3);
        var y_ref = try h8l.matmul(x3, &lw_bf, null, s);
        defer own.drop(&y_ref);
        const ref_f = try readF32(y_ref, s);
        defer alloc.free(ref_f);

        var qa_sm = try tnx.quantizeActSmallM(x3, true, s);
        defer qa_sm.deinit();
        var y_simd = try tnx.hint8_decode.gemvI8B256SmallM(qa_sm.q, qa_sm.s, qw.q, qw.s, .bfloat16, 4, s);
        defer own.drop(&y_simd);
        const simd_f = try readF32(y_simd, s);
        defer alloc.free(simd_f);
        const cos_simd = cosine(simd_f, ref_f);
        try testing.expect(cos_simd > 0.9999);

        var y_nax = try tnx.hint8_decode.gemmI8NarrowB256F(qa_sm.q, qa_sm.s, qw.q, qw.s, .bfloat16, 64, 4, s);
        defer own.drop(&y_nax);
        const nax_f = try readF32(y_nax, s);
        defer alloc.free(nax_f);
        const cos_nax = cosine(nax_f, ref_f);
        try testing.expect(cos_nax > 0.9999);
    }

    // 3. MoE M=3 W8A8 Stage-1 + SwiGLUQuant + Stage-2 parity vs F32 MoE GEMV.
    {
        const e: c_int = 16;
        const m: c_int = 3;
        const topk: c_int = 8;
        const k: c_int = 2048;
        const inter: c_int = 512;
        const total_pairs = m * topk;
        const fmt_k = tnx.hint8Format(@intCast(k)).?;
        const fmt_i = tnx.hint8Format(@intCast(inter)).?;

        var gu_raw = try makeRandBf16(8301, &[_]c_int{ e * 2 * inter, k }, 0.2, s);
        defer own.drop(&gu_raw);
        var qgu = try tnx.quantizeI8(gu_raw, fmt_k, .w, s);
        defer qgu.deinit();
        var gu_q3 = mlx.mlx_array_new();
        defer own.drop(&gu_q3);
        try mlx.check(mlx.mlx_reshape(&gu_q3, qgu.q, &[_]c_int{ e, 2 * inter, k }, 3, s));
        var gu_s_t = mlx.mlx_array_new();
        defer own.drop(&gu_s_t);
        try mlx.check(mlx.mlx_transpose(&gu_s_t, qgu.s, s));
        var gu_s3 = mlx.mlx_array_new();
        defer own.drop(&gu_s3);
        try mlx.check(mlx.mlx_reshape(&gu_s3, gu_s_t, &[_]c_int{ e, 2 * inter, @divExact(k, 256) }, 3, s));
        var gu_sc = mlx.mlx_array_new();
        defer own.drop(&gu_sc);
        try mlx.check(mlx.mlx_contiguous(&gu_sc, gu_s3, false, s));

        var dn_raw = try makeRandBf16(8302, &[_]c_int{ e * k, inter }, 0.2, s);
        defer own.drop(&dn_raw);
        var qdn = try tnx.quantizeI8(dn_raw, fmt_i, .w, s);
        defer qdn.deinit();
        var dn_q3 = mlx.mlx_array_new();
        defer own.drop(&dn_q3);
        try mlx.check(mlx.mlx_reshape(&dn_q3, qdn.q, &[_]c_int{ e, k, inter }, 3, s));
        var dn_s_t = mlx.mlx_array_new();
        defer own.drop(&dn_s_t);
        try mlx.check(mlx.mlx_transpose(&dn_s_t, qdn.s, s));
        var dn_s3 = mlx.mlx_array_new();
        defer own.drop(&dn_s3);
        try mlx.check(mlx.mlx_reshape(&dn_s3, dn_s_t, &[_]c_int{ e, k, @divExact(inter, 256) }, 3, s));
        var dn_sc = mlx.mlx_array_new();
        defer own.drop(&dn_sc);
        try mlx.check(mlx.mlx_contiguous(&dn_sc, dn_s3, false, s));

        var inds_buf: [24]u32 = undefined;
        var sc_buf: [24]f32 = undefined;
        for (0..24) |idx| {
            inds_buf[idx] = @intCast((idx * 5) % 16);
            sc_buf[idx] = 1.0 / 8.0;
        }
        var inds_u32 = mlx.mlx_array_new_data(&inds_buf, &[_]c_int{total_pairs}, 1, .uint32);
        defer own.drop(&inds_u32);
        var scores_arr = mlx.mlx_array_new_data(&sc_buf, &[_]c_int{ m, topk }, 2, .float32);
        defer own.drop(&scores_arr);
        var x3 = try makeRandBf16(8303, &[_]c_int{ m, k }, 0.3, s);
        defer own.drop(&x3);

        // Reference F32 MoE GEMV
        var x_rot = try tnx.rotateHint8XWithDtype(x3, .float32, s);
        defer own.drop(&x_rot);
        var y1_ref = try tnx.hint8_moe.moeGemvB256(x_rot, gu_q3, gu_sc, inds_u32, total_pairs, 2 * inter, k, topk, true, .bfloat16, s);
        defer own.drop(&y1_ref);
        var act_rot = try tnx.hint8_moe_fused.swigluRotHint8(y1_ref, .float32, s);
        defer own.drop(&act_rot);
        var y_ref = try tnx.hint8_moe_fused.moeGemvStage2WeightedSum(act_rot, dn_q3, dn_sc, inds_u32, scores_arr, m, k, inter, topk, .bfloat16, s);
        defer own.drop(&y_ref);

        // W8A8 MoE GEMV
        var qx = try tnx.quantizeActSmallM(x3, true, s);
        defer qx.deinit();
        var y1_i8 = try tnx.hint8_moe_fused.moeGemvB256I8(qx.q, qx.s, gu_q3, gu_sc, inds_u32, total_pairs, 2 * inter, k, topk, true, .bfloat16, s);
        defer own.drop(&y1_i8);
        var q_act = try tnx.hint8_moe_fused.swigluQuantHint8(y1_i8, fmt_i, s);
        defer q_act.deinit();
        var y_i8 = try tnx.hint8_moe_fused.moeGemvStage2WeightedSumI8(q_act.q, q_act.s, dn_q3, dn_sc, inds_u32, scores_arr, m, k, inter, topk, .bfloat16, s);
        defer own.drop(&y_i8);

        const a = try readF32(y_i8, s);
        defer alloc.free(a);
        const b = try readF32(y_ref, s);
        defer alloc.free(b);
        const cos_moe = cosine(a, b);
        try testing.expect(cos_moe > 0.9999);
    }

    if (std.c.getenv("QWEN4_W8A8_BENCH") != null) {
        const shapes = [_]struct { label: []const u8, n: c_int, k: c_int, nsg: c_int }{
            .{ .label = "out_proj", .n = 2048, .k = 4096, .nsg = 4 },
            .{ .label = "qkvi", .n = 9856, .k = 2048, .nsg = 4 },
            .{ .label = "qkvz", .n = 12288, .k = 2048, .nsg = 4 },
            .{ .label = "shared_gu", .n = 1024, .k = 2048, .nsg = 4 },
            .{ .label = "shared_dn", .n = 2048, .k = 512, .nsg = 4 },
        };
        const m: c_int = 3;
        const iters: usize = 60;
        var outs: [60]mlx.mlx_array = @splat(.{});
        defer freeSlice(&outs);
        std.debug.print("\n=== M=3 W8A8 vs F32 GEMV BENCH ===\n", .{});
        for (shapes) |sh| {
            const fmt = tnx.hint8Format(@intCast(sh.k)).?;
            var w_bf = try makeRandBf16(8400 + @as(u64, @intCast(sh.n)), &[_]c_int{ sh.n, sh.k }, 0.2, s);
            defer own.drop(&w_bf);
            var qw = try tnx.quantizeI8(w_bf, fmt, .w, s);
            defer qw.deinit();
            var x3 = try makeRandBf16(8500 + @as(u64, @intCast(sh.k)), &[_]c_int{ m, sh.k }, 0.3, s);
            defer own.drop(&x3);

            // Warmup all three
            {
                var xr = try tnx.rotateHint8XWithDtype(x3, .float32, s);
                defer own.drop(&xr);
                var y0 = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(xr, qw.q, qw.s, .bfloat16, sh.nsg, s);
                defer own.drop(&y0);
                var qa = try tnx.quantizeActSmallM(x3, true, s);
                defer qa.deinit();
                var y1 = try tnx.hint8_decode.gemvI8B256SmallM(qa.q, qa.s, qw.q, qw.s, .bfloat16, sh.nsg, s);
                defer own.drop(&y1);
                var y2 = try tnx.hint8_decode.gemmI8NarrowB256F(qa.q, qa.s, qw.q, qw.s, .bfloat16, 64, 4, s);
                defer own.drop(&y2);
                try evalAll(&[_]mlx.mlx_array{ y0, y1, y2 });
            }

            const t_f32_0 = nowNs();
            for (0..iters) |it| {
                var xr = try tnx.rotateHint8XWithDtype(x3, .float32, s);
                defer own.drop(&xr);
                outs[it] = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(xr, qw.q, qw.s, .bfloat16, sh.nsg, s);
            }
            try evalAll(outs[0..iters]);
            freeSlice(&outs);
            const ms_f32 = @as(f64, @floatFromInt(nowNs() - t_f32_0)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

            const t_simd_0 = nowNs();
            for (0..iters) |it| {
                var qa = try tnx.quantizeActSmallM(x3, true, s);
                defer qa.deinit();
                outs[it] = try tnx.hint8_decode.gemvI8B256SmallM(qa.q, qa.s, qw.q, qw.s, .bfloat16, sh.nsg, s);
            }
            try evalAll(outs[0..iters]);
            freeSlice(&outs);
            const ms_simd = @as(f64, @floatFromInt(nowNs() - t_simd_0)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

            const t_nax_0 = nowNs();
            for (0..iters) |it| {
                var qa = try tnx.quantizeActSmallM(x3, true, s);
                defer qa.deinit();
                outs[it] = try tnx.hint8_decode.gemmI8NarrowB256F(qa.q, qa.s, qw.q, qw.s, .bfloat16, 64, 4, s);
            }
            try evalAll(outs[0..iters]);
            freeSlice(&outs);
            const ms_nax = @as(f64, @floatFromInt(nowNs() - t_nax_0)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);

            std.debug.print("  {s} [{d},{d}]: F32_GEMV={d:.3}ms | W8A8_SIMD={d:.3}ms | W8A8_NAX={d:.3}ms\n", .{ sh.label, sh.n, sh.k, ms_f32, ms_simd, ms_nax });
        }

        // MoE E=256 M=3 benchmark
        const e: c_int = 256;
        const topk: c_int = 8;
        const k_m: c_int = 2048;
        const inter_m: c_int = 512;
        const total_pairs = m * topk;
        const fmt_k = tnx.hint8Format(@intCast(k_m)).?;
        const fmt_i = tnx.hint8Format(@intCast(inter_m)).?;
        var gu_raw = try makeRandBf16(8601, &[_]c_int{ e * 2 * inter_m, k_m }, 0.2, s);
        defer own.drop(&gu_raw);
        var qgu = try tnx.quantizeI8(gu_raw, fmt_k, .w, s);
        defer qgu.deinit();
        var gu_q3 = mlx.mlx_array_new();
        defer own.drop(&gu_q3);
        try mlx.check(mlx.mlx_reshape(&gu_q3, qgu.q, &[_]c_int{ e, 2 * inter_m, k_m }, 3, s));
        var gu_s_t = mlx.mlx_array_new();
        defer own.drop(&gu_s_t);
        try mlx.check(mlx.mlx_transpose(&gu_s_t, qgu.s, s));
        var gu_s3 = mlx.mlx_array_new();
        defer own.drop(&gu_s3);
        try mlx.check(mlx.mlx_reshape(&gu_s3, gu_s_t, &[_]c_int{ e, 2 * inter_m, @divExact(k_m, 256) }, 3, s));
        var gu_sc = mlx.mlx_array_new();
        defer own.drop(&gu_sc);
        try mlx.check(mlx.mlx_contiguous(&gu_sc, gu_s3, false, s));

        var dn_raw = try makeRandBf16(8602, &[_]c_int{ e * k_m, inter_m }, 0.2, s);
        defer own.drop(&dn_raw);
        var qdn = try tnx.quantizeI8(dn_raw, fmt_i, .w, s);
        defer qdn.deinit();
        var dn_q3 = mlx.mlx_array_new();
        defer own.drop(&dn_q3);
        try mlx.check(mlx.mlx_reshape(&dn_q3, qdn.q, &[_]c_int{ e, k_m, inter_m }, 3, s));
        var dn_s_t = mlx.mlx_array_new();
        defer own.drop(&dn_s_t);
        try mlx.check(mlx.mlx_transpose(&dn_s_t, qdn.s, s));
        var dn_s3 = mlx.mlx_array_new();
        defer own.drop(&dn_s3);
        try mlx.check(mlx.mlx_reshape(&dn_s3, dn_s_t, &[_]c_int{ e, k_m, @divExact(inter_m, 256) }, 3, s));
        var dn_sc = mlx.mlx_array_new();
        defer own.drop(&dn_sc);
        try mlx.check(mlx.mlx_contiguous(&dn_sc, dn_s3, false, s));

        var inds_buf: [24]u32 = undefined;
        var sc_buf: [24]f32 = undefined;
        for (0..24) |idx| {
            inds_buf[idx] = @intCast((idx * 17) % 256);
            sc_buf[idx] = 1.0 / 8.0;
        }
        var inds_u32 = mlx.mlx_array_new_data(&inds_buf, &[_]c_int{total_pairs}, 1, .uint32);
        defer own.drop(&inds_u32);
        var scores_arr = mlx.mlx_array_new_data(&sc_buf, &[_]c_int{ m, topk }, 2, .float32);
        defer own.drop(&scores_arr);
        var x3 = try makeRandBf16(8603, &[_]c_int{ m, k_m }, 0.3, s);
        defer own.drop(&x3);

        const moe_it: usize = 30;
        {
            var xr = try tnx.rotateHint8XWithDtype(x3, .float32, s);
            defer own.drop(&xr);
            var y1 = try tnx.hint8_moe.moeGemvB256(xr, gu_q3, gu_sc, inds_u32, total_pairs, 2 * inter_m, k_m, topk, true, .bfloat16, s);
            defer own.drop(&y1);
            var ar = try tnx.hint8_moe_fused.swigluRotHint8(y1, .float32, s);
            defer own.drop(&ar);
            var y0 = try tnx.hint8_moe_fused.moeGemvStage2WeightedSum(ar, dn_q3, dn_sc, inds_u32, scores_arr, m, k_m, inter_m, topk, .bfloat16, s);
            defer own.drop(&y0);
            var qx = try tnx.quantizeActSmallM(x3, true, s);
            defer qx.deinit();
            var y1i = try tnx.hint8_moe_fused.moeGemvB256I8(qx.q, qx.s, gu_q3, gu_sc, inds_u32, total_pairs, 2 * inter_m, k_m, topk, true, .bfloat16, s);
            defer own.drop(&y1i);
            var qa = try tnx.hint8_moe_fused.swigluQuantHint8(y1i, fmt_i, s);
            defer qa.deinit();
            var y1_out = try tnx.hint8_moe_fused.moeGemvStage2WeightedSumI8(qa.q, qa.s, dn_q3, dn_sc, inds_u32, scores_arr, m, k_m, inter_m, topk, .bfloat16, s);
            defer own.drop(&y1_out);
            try evalAll(&[_]mlx.mlx_array{ y0, y1_out });
        }

        const tm0 = nowNs();
        for (0..moe_it) |it| {
            var xr = try tnx.rotateHint8XWithDtype(x3, .float32, s);
            defer own.drop(&xr);
            var y1 = try tnx.hint8_moe.moeGemvB256(xr, gu_q3, gu_sc, inds_u32, total_pairs, 2 * inter_m, k_m, topk, true, .bfloat16, s);
            defer own.drop(&y1);
            var ar = try tnx.hint8_moe_fused.swigluRotHint8(y1, .float32, s);
            defer own.drop(&ar);
            outs[it] = try tnx.hint8_moe_fused.moeGemvStage2WeightedSum(ar, dn_q3, dn_sc, inds_u32, scores_arr, m, k_m, inter_m, topk, .bfloat16, s);
        }
        try evalAll(outs[0..moe_it]);
        freeSlice(&outs);
        const ms_moe_f32 = @as(f64, @floatFromInt(nowNs() - tm0)) / (@as(f64, @floatFromInt(moe_it)) * 1_000_000.0);

        const tm1 = nowNs();
        for (0..moe_it) |it| {
            var qx = try tnx.quantizeActSmallM(x3, true, s);
            defer qx.deinit();
            var y1i = try tnx.hint8_moe_fused.moeGemvB256I8(qx.q, qx.s, gu_q3, gu_sc, inds_u32, total_pairs, 2 * inter_m, k_m, topk, true, .bfloat16, s);
            defer own.drop(&y1i);
            var qa = try tnx.hint8_moe_fused.swigluQuantHint8(y1i, fmt_i, s);
            defer qa.deinit();
            outs[it] = try tnx.hint8_moe_fused.moeGemvStage2WeightedSumI8(qa.q, qa.s, dn_q3, dn_sc, inds_u32, scores_arr, m, k_m, inter_m, topk, .bfloat16, s);
        }
        try evalAll(outs[0..moe_it]);
        freeSlice(&outs);
        const ms_moe_i8 = @as(f64, @floatFromInt(nowNs() - tm1)) / (@as(f64, @floatFromInt(moe_it)) * 1_000_000.0);
        std.debug.print("  MoE E=256 M=3: F32={d:.3}ms (40L={d:.2}ms) | W8A8={d:.3}ms (40L={d:.2}ms)\n", .{ ms_moe_f32, ms_moe_f32 * 40.0, ms_moe_i8, ms_moe_i8 * 40.0 });
    }
}

test "gpu-q4h8: Wave 32 mega-fusion parity (moeRotRouterGate, 5-dispatch HINT4L-M8 MoE, gdnRotAndAb)" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    const k_w32: c_int = 2048;
    const e_cnt: c_int = 256;
    const hv_cnt: c_int = 32;
    const inter_w32: c_int = 512;
    const topk_w32: c_int = 8;

    // 1. moeRotRouterGate parity vs unfused (rotateHint8XWithDtype + router + shared_expert_gate) at M=1,3
    {
        var w_r = try makeRandBf16(9101, &[_]c_int{ k_w32, e_cnt }, 0.25, s);
        defer own.drop(&w_r);
        var w_sg = try makeRandBf16(9102, &[_]c_int{ k_w32, 1 }, 0.25, s);
        defer own.drop(&w_sg);

        for ([_]c_int{ 1, 3, 4 }) |m_w32| {
            var x_in = try makeRandBf16(9110 + @as(u64, @intCast(m_w32)), &[_]c_int{ m_w32, k_w32 }, 0.4, s);
            defer own.drop(&x_in);

            var rrg = try tnx.hint8_moe_fused.moeRotRouterGate(x_in, w_r, w_sg, .bfloat16, s);
            defer rrg.deinit();

            var xr_ref = try tnx.rotateHint8XWithDtype(x_in, .bfloat16, s);
            defer own.drop(&xr_ref);
            var rl_ref = mlx.mlx_array_new();
            defer own.drop(&rl_ref);
            try mlx.check(mlx.mlx_matmul(&rl_ref, x_in, w_r, s));
            var sg_ref = mlx.mlx_array_new();
            defer own.drop(&sg_ref);
            try mlx.check(mlx.mlx_matmul(&sg_ref, x_in, w_sg, s));

            const xr_got = try readF32(rrg.x_rot, s);
            defer alloc.free(xr_got);
            const xr_exp = try readF32(xr_ref, s);
            defer alloc.free(xr_exp);
            try testing.expect(cosine(xr_got, xr_exp) > 0.99999);
            try testing.expect(maxAbsDiff(xr_got, xr_exp) < 2e-2);

            const rl_got = try readF32(rrg.r_logits, s);
            defer alloc.free(rl_got);
            const rl_exp = try readF32(rl_ref, s);
            defer alloc.free(rl_exp);
            try testing.expect(cosine(rl_got, rl_exp) > 0.9999);
            try testing.expect(maxAbsDiff(rl_got, rl_exp) < 5e-2);

            const sg_got = try readF32(rrg.sg_logit, s);
            defer alloc.free(sg_got);
            const sg_exp = try readF32(sg_ref, s);
            defer alloc.free(sg_exp);
            try testing.expect(cosine(sg_got, sg_exp) > 0.9999);
            try testing.expect(maxAbsDiff(sg_got, sg_exp) < 5e-2);
        }
    }

    // 2. gdnRotAndAb parity vs unfused (rotateHint8XWithDtype + joined_ab + slice a/b) at M=1,3
    {
        var w_ab = try makeRandBf16(9201, &[_]c_int{ k_w32, 2 * hv_cnt }, 0.25, s);
        defer own.drop(&w_ab);
        const st3_ab = [_]c_int{ 1, 1, 1 };

        for ([_]c_int{ 1, 3, 4 }) |m_w32| {
            var x_in = try makeRandBf16(9210 + @as(u64, @intCast(m_w32)), &[_]c_int{ 1, m_w32, k_w32 }, 0.4, s);
            defer own.drop(&x_in);
            var x_2d = mlx.mlx_array_new();
            defer own.drop(&x_2d);
            try mlx.check(mlx.mlx_reshape(&x_2d, x_in, &[_]c_int{ m_w32, k_w32 }, 2, s));

            var rab = try tnx.qwen4.epilogue.gdnRotAndAb(x_in, w_ab, m_w32, k_w32, hv_cnt, .bfloat16, s);
            defer rab.deinit();

            var xr_ref = try tnx.rotateHint8XWithDtype(x_2d, .bfloat16, s);
            defer own.drop(&xr_ref);
            var ab_ref = mlx.mlx_array_new();
            defer own.drop(&ab_ref);
            try mlx.check(mlx.mlx_matmul(&ab_ref, x_in, w_ab, s));
            var a_ref = mlx.mlx_array_new();
            defer own.drop(&a_ref);
            try mlx.check(mlx.mlx_slice(&a_ref, ab_ref, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, m_w32, hv_cnt }, 3, &st3_ab, 3, s));
            var b_ref = mlx.mlx_array_new();
            defer own.drop(&b_ref);
            try mlx.check(mlx.mlx_slice(&b_ref, ab_ref, &[_]c_int{ 0, 0, hv_cnt }, 3, &[_]c_int{ 1, m_w32, 2 * hv_cnt }, 3, &st3_ab, 3, s));

            const xr_got = try readF32(rab.x_rot, s);
            defer alloc.free(xr_got);
            const xr_exp = try readF32(xr_ref, s);
            defer alloc.free(xr_exp);
            try testing.expect(cosine(xr_got, xr_exp) > 0.99999);
            try testing.expect(maxAbsDiff(xr_got, xr_exp) < 2e-2);

            const a_got = try readF32(rab.a_out, s);
            defer alloc.free(a_got);
            const a_exp = try readF32(a_ref, s);
            defer alloc.free(a_exp);
            try testing.expect(cosine(a_got, a_exp) > 0.9999);
            try testing.expect(maxAbsDiff(a_got, a_exp) < 5e-2);

            const b_got = try readF32(rab.b_out, s);
            defer alloc.free(b_got);
            const b_exp = try readF32(b_ref, s);
            defer alloc.free(b_exp);
            try testing.expect(cosine(b_got, b_exp) > 0.9999);
            try testing.expect(maxAbsDiff(b_got, b_exp) < 5e-2);
        }
    }

    // 3. Full 5-dispatch HINT4L-M8 MoE mega-fusion parity vs unfused path at M=1,3
    {
        const e_sub: c_int = 64;
        const fmt_k = tnx.hint8Format(@intCast(k_w32)).?;
        const fmt_i = tnx.hint8Format(@intCast(inter_w32)).?;

        var prng = std.Random.DefaultPrng.init(9300);
        const rnd = prng.random();
        const e_u: usize = @intCast(e_sub);
        const k_u: usize = @intCast(k_w32);
        const inter_u: usize = @intCast(inter_w32);

        const gu_w_buf = try alloc.alloc(u8, e_u * 2 * inter_u * (k_u / 2));
        defer alloc.free(gu_w_buf);
        const dn_w_buf = try alloc.alloc(u8, e_u * k_u * (inter_u / 2));
        defer alloc.free(dn_w_buf);
        for (gu_w_buf) |*vb| vb.* = rnd.int(u8);
        for (dn_w_buf) |*vb| vb.* = rnd.int(u8);

        const gu_m_buf = try alloc.alloc(u8, e_u * 2 * inter_u * (k_u / 16));
        defer alloc.free(gu_m_buf);
        const dn_m_buf = try alloc.alloc(u8, e_u * k_u * (inter_u / 16));
        defer alloc.free(dn_m_buf);
        for (gu_m_buf) |*vm| vm.* = rnd.int(u8);
        for (dn_m_buf) |*vm| vm.* = rnd.int(u8);

        const gu_s_buf = try alloc.alloc(f32, e_u * 2 * inter_u * (k_u / 256));
        defer alloc.free(gu_s_buf);
        const dn_s_buf = try alloc.alloc(f32, e_u * k_u * (inter_u / 256));
        defer alloc.free(dn_s_buf);
        for (gu_s_buf) |*vs| vs.* = (0.3 + rnd.float(f32)) / 256.0;
        for (dn_s_buf) |*vs| vs.* = (0.3 + rnd.float(f32)) / 256.0;

        var gu_q = mlx.mlx_array_new_data(gu_w_buf.ptr, &[_]c_int{ e_sub, 2 * inter_w32, @divExact(k_w32, 2) }, 3, .uint8);
        defer own.drop(&gu_q);
        var dn_q = mlx.mlx_array_new_data(dn_w_buf.ptr, &[_]c_int{ e_sub, k_w32, @divExact(inter_w32, 2) }, 3, .uint8);
        defer own.drop(&dn_q);
        var gu_m = mlx.mlx_array_new_data(gu_m_buf.ptr, &[_]c_int{ e_sub, 2 * inter_w32, @divExact(k_w32, 16) }, 3, .uint8);
        defer own.drop(&gu_m);
        var dn_m = mlx.mlx_array_new_data(dn_m_buf.ptr, &[_]c_int{ e_sub, k_w32, @divExact(inter_w32, 16) }, 3, .uint8);
        defer own.drop(&dn_m);
        var gu_s = mlx.mlx_array_new_data(gu_s_buf.ptr, &[_]c_int{ e_sub, 2 * inter_w32, @divExact(k_w32, 256) }, 3, .float32);
        defer own.drop(&gu_s);
        var dn_s = mlx.mlx_array_new_data(dn_s_buf.ptr, &[_]c_int{ e_sub, k_w32, @divExact(inter_w32, 256) }, 3, .float32);
        defer own.drop(&dn_s);

        var r_w = try makeRandBf16(9301, &[_]c_int{ k_w32, e_sub }, 0.25, s);
        defer own.drop(&r_w);
        var seg_w = try makeRandBf16(9302, &[_]c_int{ k_w32, 1 }, 0.25, s);
        defer own.drop(&seg_w);

        var sgu_raw = try makeRandBf16(9303, &[_]c_int{ 2 * inter_w32, k_w32 }, 0.25, s);
        defer own.drop(&sgu_raw);
        var q_sgu = try tnx.quantizeI8(sgu_raw, fmt_k, .w, s);
        defer q_sgu.deinit();

        var sdn_raw = try makeRandBf16(9304, &[_]c_int{ k_w32, inter_w32 }, 0.25, s);
        defer own.drop(&sdn_raw);
        var q_sdn = try tnx.quantizeI8(sdn_raw, fmt_i, .w, s);
        defer q_sdn.deinit();

        var empty_bias = mlx.mlx_array_new();
        defer own.drop(&empty_bias);

        for ([_]c_int{ 1, 3, 4 }) |m_w32| {
            var x_in = try makeRandBf16(9310 + @as(u64, @intCast(m_w32)), &[_]c_int{ m_w32, k_w32 }, 0.35, s);
            defer own.drop(&x_in);

            // Mega-fused 5-dispatch sequence
            var rrg = try tnx.hint8_moe_fused.moeRotRouterGate(x_in, r_w, seg_w, .bfloat16, s);
            defer rrg.deinit();
            var rt_fus = (try kit.blocks.moe.router_kernel.moeRouterTopK(s, rrg.r_logits, empty_bias, topk_w32, .softmax, true, 1.0, .bfloat16, 0, 0, null)).?;
            defer own.drop(&rt_fus.inds);
            defer own.drop(&rt_fus.norm_scores);
            var inds_u32 = mlx.mlx_array_new();
            defer own.drop(&inds_u32);
            {
                var flat_idx = mlx.mlx_array_new();
                defer own.drop(&flat_idx);
                try mlx.check(mlx.mlx_reshape(&flat_idx, rt_fus.inds, &[_]c_int{m_w32 * topk_w32}, 1, s));
                try mlx.check(mlx.mlx_astype(&inds_u32, flat_idx, .uint32, s));
            }
            var y1_all = try tnx.hint4l.moe.moeGemvHint4lB256WithShared(rrg.x_rot, gu_q, gu_m, gu_s, inds_u32, q_sgu.q, q_sgu.s, m_w32, 2 * inter_w32, k_w32, topk_w32, 16, .bfloat16, s);
            defer own.drop(&y1_all);
            var act_all = try tnx.hint8_moe_fused.swigluRotHint8(y1_all, .bfloat16, s);
            defer own.drop(&act_all);
            var y_fus = try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSumInlineShared(act_all, dn_q, dn_m, dn_s, inds_u32, rt_fus.norm_scores, q_sdn.q, q_sdn.s, rrg.sg_logit, m_w32, k_w32, inter_w32, topk_w32, 16, .bfloat16, s);
            defer own.drop(&y_fus);

            // Unfused reference
            var xr_ref = try tnx.rotateHint8XWithDtype(x_in, .bfloat16, s);
            defer own.drop(&xr_ref);
            var rl_ref = mlx.mlx_array_new();
            defer own.drop(&rl_ref);
            try mlx.check(mlx.mlx_matmul(&rl_ref, x_in, r_w, s));
            var rt_ref = (try kit.blocks.moe.router_kernel.moeRouterTopK(s, rl_ref, empty_bias, topk_w32, .softmax, true, 1.0, .bfloat16, 0, 0, .{ .x = x_in, .w = seg_w })).?;
            defer own.drop(&rt_ref.inds);
            defer own.drop(&rt_ref.norm_scores);
            defer own.drop(&rt_ref.gate_logit);
            var inds_ref = mlx.mlx_array_new();
            defer own.drop(&inds_ref);
            {
                var flat_ref = mlx.mlx_array_new();
                defer own.drop(&flat_ref);
                try mlx.check(mlx.mlx_reshape(&flat_ref, rt_ref.inds, &[_]c_int{m_w32 * topk_w32}, 1, s));
                try mlx.check(mlx.mlx_astype(&inds_ref, flat_ref, .uint32, s));
            }
            var sgu_y = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(xr_ref, q_sgu.q, q_sgu.s, .bfloat16, 4, s);
            defer own.drop(&sgu_y);
            var sact_rot = try tnx.hint8_moe_fused.swigluRotHint8(sgu_y, .bfloat16, s);
            defer own.drop(&sact_rot);
            var sdn_y = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(sact_rot, q_sdn.q, q_sdn.s, .bfloat16, 4, s);
            defer own.drop(&sdn_y);

            var y1_r = try tnx.hint4l.moe.moeGemvHint4lB256(xr_ref, gu_q, gu_m, gu_s, inds_ref, m_w32 * topk_w32, 2 * inter_w32, k_w32, topk_w32, true, 16, .bfloat16, s);
            defer own.drop(&y1_r);
            var act_r = try tnx.hint8_moe_fused.swigluRotHint8(y1_r, .bfloat16, s);
            defer own.drop(&act_r);
            var y_ref = try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSumShared(act_r, dn_q, dn_m, dn_s, inds_ref, rt_ref.norm_scores, sdn_y, rt_ref.gate_logit, m_w32, k_w32, inter_w32, topk_w32, 16, .bfloat16, s);
            defer own.drop(&y_ref);

            const got_m = try readF32(y_fus, s);
            defer alloc.free(got_m);
            const exp_m = try readF32(y_ref, s);
            defer alloc.free(exp_m);
            const cos_mf = cosine(got_m, exp_m);
            const diff_mf = maxAbsDiff(got_m, exp_m);
            if (cos_mf <= 0.9995 or diff_mf >= 5e-2) {
                std.debug.print("MoE 5-dispatch M={d}: cos={d:.6} max_abs={e:.3}\n", .{ m_w32, cos_mf, diff_mf });
            }
            try testing.expect(cos_mf > 0.9995 and diff_mf < 5e-2);
        }
    }
}

const RooflineSample = struct {
    call_ms: f64,
    enc_ms: f64,
    cpu_pct: f64,
};

const RooflineClock = struct {
    t_start: i64,
    t_enc: i64 = 0,
    ru_start: std.posix.rusage,

    fn begin() RooflineClock {
        return .{
            .t_start = nowNs(),
            .ru_start = std.posix.getrusage(0),
        };
    }

    fn markEncode(self: *RooflineClock) void {
        self.t_enc = nowNs();
    }

    fn finish(self: *const RooflineClock, iters: usize) RooflineSample {
        const t_end = nowNs();
        const ru_end = std.posix.getrusage(0);
        const wall_ns = @max(1, t_end - self.t_start);
        const enc_ns = if (self.t_enc > self.t_start) (self.t_enc - self.t_start) else 0;
        const cpu0_us = @as(f64, @floatFromInt(self.ru_start.utime.sec)) * 1_000_000.0 + @as(f64, @floatFromInt(self.ru_start.utime.usec)) +
            @as(f64, @floatFromInt(self.ru_start.stime.sec)) * 1_000_000.0 + @as(f64, @floatFromInt(self.ru_start.stime.usec));
        const cpu1_us = @as(f64, @floatFromInt(ru_end.utime.sec)) * 1_000_000.0 + @as(f64, @floatFromInt(ru_end.utime.usec)) +
            @as(f64, @floatFromInt(ru_end.stime.sec)) * 1_000_000.0 + @as(f64, @floatFromInt(ru_end.stime.usec));
        const wall_ms = @as(f64, @floatFromInt(wall_ns)) / 1_000_000.0;
        const cpu_ms = @max(0.0, (cpu1_us - cpu0_us) / 1000.0);
        const denom: f64 = @floatFromInt(@max(1, iters));
        return .{
            .call_ms = wall_ms / denom,
            .enc_ms = (@as(f64, @floatFromInt(enc_ns)) / 1_000_000.0) / denom,
            .cpu_pct = 100.0 * cpu_ms / wall_ms,
        };
    }
};

fn printRooflineHeader(phase_title: []const u8) void {
    std.debug.print(
        \\
        \\=== ROOFLINE PHASE: {s} ===
        \\| Kernel | Count | Call(ms) | Chunk(ms) | Enc(ms) | CPU% | TFLOP/s | %NAX | GB/s | %BW | AI | Bottleneck |
        \\|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
        \\
    , .{phase_title});
}

fn emitRooflineRow(
    name: []const u8,
    count: usize,
    smp: RooflineSample,
    gflops_call: f64,
    bytes_mb_call: f64,
    peak_nax: f64,
) void {
    const bw_peak: f64 = 819.0;
    const ms_c = @max(0.0001, smp.call_ms);
    const cnt_f: f64 = @floatFromInt(count);
    const chunk_ms = ms_c * cnt_f;
    const enc_chunk = smp.enc_ms * cnt_f;
    const tflops = gflops_call / ms_c;
    const nax_pct = 100.0 * tflops / peak_nax;
    const gbs = bytes_mb_call / ms_c;
    const bw_pct = 100.0 * gbs / bw_peak;
    const ai = (gflops_call * 1000.0) / @max(0.001, bytes_mb_call);
    const bot: []const u8 = if (smp.enc_ms > 0.35 * ms_c and smp.cpu_pct >= 60.0)
        "CPU-ENC"
    else if (nax_pct >= bw_pct and nax_pct >= 65.0)
        "COMPUTE"
    else if (bw_pct > nax_pct and bw_pct >= 55.0)
        "DRAM-BW"
    else
        "LAT/UNDERUTIL";
    std.debug.print(
        "| {s} | {d} | {d:.3} | {d:.2} | {d:.2} | {d:.1}% | {d:.2} | {d:.1}% | {d:.1} | {d:.1}% | {d:.1} | {s} |\n",
        .{ name, count, smp.call_ms, chunk_ms, enc_chunk, smp.cpu_pct, tflops, nax_pct, gbs, bw_pct, ai, bot },
    );
}

fn benchLinearRoofline(x: mlx.mlx_array, lw: *const h8l.LinearWeight, s: mlx.mlx_stream, warmup: usize, iters: usize) !RooflineSample {
    var outs: [32]mlx.mlx_array = @splat(.{});
    defer freeSlice(&outs);
    const n_it = @min(iters, outs.len);
    const w_rounds = @max(@as(usize, 1), warmup);
    for (0..w_rounds) |_| {
        for (0..n_it) |idx| outs[idx] = try h8l.matmul(x, lw, null, s);
        try evalAll(outs[0..n_it]);
        freeSlice(&outs);
    }
    var clk = RooflineClock.begin();
    for (0..n_it) |idx| {
        outs[idx] = try h8l.matmul(x, lw, null, s);
    }
    clk.markEncode();
    try evalAll(outs[0..n_it]);
    return clk.finish(n_it);
}

test "gpu-q4h8: roofline by phase and kernel (QWEN4_ROOFLINE)" {
    if (std.c.getenv("QWEN4_ROOFLINE") == null and std.c.getenv("QWEN4_BENCH_PROFILE") == null) return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;
    const c: cfg_mod.Config = .{};

    // Report TurboNAX machine() and active blockConfigFor tiles for Qwen4 prefill shapes.
    const mach = tnx.machine();
    const fmt_2k = tnx.hint8Format(2048).?;
    const fmt_4k = tnx.hint8Format(4096).?;
    const fmt_512 = tnx.hint8Format(512).?;
    const fmt_8k = tnx.hint8Format(8192).?;
    const cfg_qkvz = tnx.blockConfigFor(fmt_2k, 8192, 12288, 2048).?;
    const cfg_qkvi = tnx.blockConfigFor(fmt_2k, 8192, 9856, 2048).?;
    const cfg_out = tnx.blockConfigFor(fmt_4k, 8192, 2048, 4096).?;
    const cfg_hcdn = tnx.blockConfigFor(fmt_8k, 8192, 256, 8192).?;
    std.debug.print(
        \\
        \\[roofl-cfg] machine="{s}"
        \\[roofl-cfg] qkvz(12288,2048): mode={d} {d}x{d} nsg={d} swz={d} two={} split={d}
        \\[roofl-cfg] qkvi(9856,2048) : mode={d} {d}x{d} nsg={d} swz={d} two={} split={d}
        \\[roofl-cfg] out (2048,4096) : mode={d} {d}x{d} nsg={d} swz={d} two={} split={d}
        \\[roofl-cfg] hcdn(256,8192)  : mode={d} {d}x{d} nsg={d} swz={d} two={} split={d}
        \\
    , .{
        mach,
        cfg_qkvz.mode,
        cfg_qkvz.bm,
        cfg_qkvz.bn,
        cfg_qkvz.nsg,
        cfg_qkvz.swz,
        cfg_qkvz.two,
        cfg_qkvz.split,
        cfg_qkvi.mode,
        cfg_qkvi.bm,
        cfg_qkvi.bn,
        cfg_qkvi.nsg,
        cfg_qkvi.swz,
        cfg_qkvi.two,
        cfg_qkvi.split,
        cfg_out.mode,
        cfg_out.bm,
        cfg_out.bn,
        cfg_out.nsg,
        cfg_out.swz,
        cfg_out.two,
        cfg_out.split,
        cfg_hcdn.mode,
        cfg_hcdn.bm,
        cfg_hcdn.bn,
        cfg_hcdn.nsg,
        cfg_hcdn.swz,
        cfg_hcdn.two,
        cfg_hcdn.split,
    });

    // ── PHASE 1: PREFILL (S = 8192 chunk, 40 layers) ──
    {
        const m: c_int = 8192;
        const iters: usize = 3;
        var arr: [8]mlx.mlx_array = @splat(.{});
        defer freeSlice(&arr);

        var w_qkvz = try makeHint8Linear(6001, 12288, 2048, s);
        defer w_qkvz.deinit();
        var w_out = try makeHint8Linear(6002, 2048, 4096, s);
        defer w_out.deinit();
        var w_qkvi = try makeHint8Linear(6003, 9856, 2048, s);
        defer w_qkvi.deinit();
        var w_sgu = try makeHint8Linear(6004, 1024, 2048, s);
        defer w_sgu.deinit();
        var w_sdn = try makeHint8Linear(6005, 2048, 512, s);
        defer w_sdn.deinit();
        var w_rtr_bf = h8l.LinearWeight{ .bf16 = try makeRandBf16(6006, &[_]c_int{ 2048, 256 }, 0.2, s) };
        defer w_rtr_bf.deinit();
        var w_ab_bf = h8l.LinearWeight{ .bf16 = try makeRandBf16(6007, &[_]c_int{ 2048, 64 }, 0.2, s) };
        defer w_ab_bf.deinit();

        var x_2k = try makeRandBf16(6010, &[_]c_int{ m, 2048 }, 0.3, s);
        defer own.drop(&x_2k);
        var x_4k = try makeRandBf16(6011, &[_]c_int{ m, 4096 }, 0.3, s);
        defer own.drop(&x_4k);
        var x_512 = try makeRandBf16(6012, &[_]c_int{ m, 512 }, 0.3, s);
        defer own.drop(&x_512);
        var x_sgu_out = try makeRandBf16(6013, &[_]c_int{ m, 1024 }, 0.3, s);
        defer own.drop(&x_sgu_out);

        var qx_2k = try tnx.quantizeI8(x_2k, fmt_2k, .x, s);
        defer qx_2k.deinit();
        var qx_4k = try tnx.quantizeI8(x_4k, fmt_4k, .x, s);
        defer qx_4k.deinit();
        try evalAll(&[_]mlx.mlx_array{ qx_2k.q, qx_2k.s, qx_4k.q, qx_4k.s });

        // quantizeI8(8k, 2k) — pre-warm `iters` buffers in pool so timed eval doesn't pay cold VM faults
        for (0..iters) |idx| {
            var qv = try tnx.quantizeI8(x_2k, fmt_2k, .x, s);
            own.drop(&qv.s);
            arr[idx] = qv.q;
        }
        try evalAll(arr[0..iters]);
        freeSlice(&arr);
        var clk_q2k = RooflineClock.begin();
        for (0..iters) |idx| {
            var qv = try tnx.quantizeI8(x_2k, fmt_2k, .x, s);
            own.drop(&qv.s);
            arr[idx] = qv.q;
        }
        clk_q2k.markEncode();
        try evalAll(arr[0..iters]);
        freeSlice(&arr);
        const smp_q2k = clk_q2k.finish(iters);

        // Linear 2D (end-to-end with quantize vs pure GEMM)
        const smp_qkvz = try benchLinearRoofline(x_2k, &w_qkvz, s, 1, iters);
        const smp_out = try benchLinearRoofline(x_4k, &w_out, s, 1, iters);
        const smp_qkvi = try benchLinearRoofline(x_2k, &w_qkvi, s, 1, iters);
        const smp_sgu = try benchLinearRoofline(x_2k, &w_sgu, s, 1, iters);
        const smp_ab = try benchLinearRoofline(x_2k, &w_ab_bf, s, 1, iters);
        const smp_rtr = try benchLinearRoofline(x_2k, &w_rtr_bf, s, 1, iters);

        // Pure NAX gemmI8Block for qkvz & out (pre-quantized input)
        for (0..iters) |idx| arr[idx] = try tnx.gemmI8Block(qx_2k.q, w_qkvz.hint8.q, qx_2k.s, w_qkvz.hint8.s, cfg_qkvz, .bfloat16, s);
        try evalAll(arr[0..iters]);
        freeSlice(&arr);
        var clk_qkvz_p = RooflineClock.begin();
        for (0..iters) |idx| arr[idx] = try tnx.gemmI8Block(qx_2k.q, w_qkvz.hint8.q, qx_2k.s, w_qkvz.hint8.s, cfg_qkvz, .bfloat16, s);
        clk_qkvz_p.markEncode();
        try evalAll(arr[0..iters]);
        freeSlice(&arr);
        const smp_qkvz_pure = clk_qkvz_p.finish(iters);

        for (0..iters) |idx| arr[idx] = try tnx.gemmI8Block(qx_4k.q, w_out.hint8.q, qx_4k.s, w_out.hint8.s, cfg_out, .bfloat16, s);
        try evalAll(arr[0..iters]);
        freeSlice(&arr);
        var clk_out_p = RooflineClock.begin();
        for (0..iters) |idx| arr[idx] = try tnx.gemmI8Block(qx_4k.q, w_out.hint8.q, qx_4k.s, w_out.hint8.s, cfg_out, .bfloat16, s);
        clk_out_p.markEncode();
        try evalAll(arr[0..iters]);
        freeSlice(&arr);
        const smp_out_pure = clk_out_p.finish(iters);

        // Shared swigluQuantHint8 + gemmI8Block
        const cfg_sdn = tnx.blockConfigFor(fmt_512, m, 2048, 512).?;
        for (0..iters) |idx| {
            var qs = try tnx.hint8_moe_fused.swigluQuantHint8(x_sgu_out, fmt_512, s);
            defer qs.deinit();
            arr[idx] = try tnx.gemmI8Block(qs.q, w_sdn.hint8.q, qs.s, w_sdn.hint8.s, cfg_sdn, .bfloat16, s);
        }
        try evalAll(arr[0..iters]);
        freeSlice(&arr);
        var clk_sdn = RooflineClock.begin();
        for (0..iters) |idx| {
            var qs = try tnx.hint8_moe_fused.swigluQuantHint8(x_sgu_out, fmt_512, s);
            defer qs.deinit();
            arr[idx] = try tnx.gemmI8Block(qs.q, w_sdn.hint8.q, qs.s, w_sdn.hint8.s, cfg_sdn, .bfloat16, s);
        }
        clk_sdn.markEncode();
        try evalAll(arr[0..iters]);
        freeSlice(&arr);
        const smp_sdn = clk_sdn.finish(iters);

        // HC S=8192 kernels
        var hc_nw = try makeRandBf16(6101, &[_]c_int{ 4, 2048 }, 0.5, s);
        defer own.drop(&hc_nw);
        var hc_dn_w = try makeHint8Linear(6102, 256, 8192, s);
        defer hc_dn_w.deinit();
        var hc_up_w = try makeHint8Linear(6103, 8192, 256, s);
        defer hc_up_w.deinit();
        var hc_inj = try makeRandBf16(6104, &[_]c_int{ 8192, 4 }, 0.05, s);
        defer own.drop(&hc_inj);
        var h_s = try makeRandBf16(6105, &[_]c_int{ 1, m, 8192 }, 0.3, s);
        defer own.drop(&h_s);
        var pout_s = try makeRandBf16(6106, &[_]c_int{ 1, m, 2048 }, 0.3, s);
        defer own.drop(&pout_s);
        var pinj_s = try makeRandBf16(6107, &[_]c_int{ 1, m, 4, 1 }, 0.5, s);
        defer own.drop(&pinj_s);

        var nq_ref = try tnx.qwen4.hc.hcNormQuantPrefillNoN4(h_s, hc_nw, hc_inj, pout_s, pinj_s, 4, 2048, m, c.rms_norm_eps, s);
        defer nq_ref.deinit();
        const h_cur_ref = if (nq_ref.h_next.ctx != null) nq_ref.h_next else h_s;
        var sq_ref = try tnx.qwen4.hc.hcDownSiluQuantRfPrefill(nq_ref.xq, nq_ref.xs, hc_dn_w.hint8.q, hc_dn_w.hint8.s, 8192, m, s);
        defer sq_ref.deinit();
        var upm_ref = try tnx.qwen4.hc.hcUpMixPrefillFromH(sq_ref.act_q, sq_ref.act_s, hc_up_w.hint8.q, hc_up_w.hint8.s, h_cur_ref, hc_nw, nq_ref.inv_rms, 4, 2048, m, s);
        defer own.drop(&upm_ref);
        try evalAll(&[_]mlx.mlx_array{ nq_ref.xq, nq_ref.inv_rms, sq_ref.act_q, upm_ref });

        for (0..iters) |idx| {
            var nq_p = try tnx.qwen4.hc.hcNormQuantPrefillNoN4(h_s, hc_nw, hc_inj, pout_s, pinj_s, 4, 2048, m, c.rms_norm_eps, s);
            own.drop(&nq_p.h_next);
            own.drop(&nq_p.inv_rms);
            own.drop(&nq_p.xs);
            own.drop(&nq_p.inj);
            arr[idx] = nq_p.xq;
        }
        try evalAll(arr[0..iters]);
        freeSlice(&arr);
        var clk_hcnq = RooflineClock.begin();
        for (0..iters) |idx| {
            var nq_p = try tnx.qwen4.hc.hcNormQuantPrefillNoN4(h_s, hc_nw, hc_inj, pout_s, pinj_s, 4, 2048, m, c.rms_norm_eps, s);
            own.drop(&nq_p.h_next);
            own.drop(&nq_p.inv_rms);
            own.drop(&nq_p.xs);
            own.drop(&nq_p.inj);
            arr[idx] = nq_p.xq;
        }
        clk_hcnq.markEncode();
        try evalAll(arr[0..iters]);
        freeSlice(&arr);
        const smp_hcnq = clk_hcnq.finish(iters);

        for (0..iters) |idx| {
            var sq_p = try tnx.qwen4.hc.hcDownSiluQuantRfPrefill(nq_ref.xq, nq_ref.xs, hc_dn_w.hint8.q, hc_dn_w.hint8.s, 8192, m, s);
            own.drop(&sq_p.act_s);
            arr[idx] = sq_p.act_q;
        }
        try evalAll(arr[0..iters]);
        freeSlice(&arr);
        var clk_hcdn = RooflineClock.begin();
        for (0..iters) |idx| {
            var sq_p = try tnx.qwen4.hc.hcDownSiluQuantRfPrefill(nq_ref.xq, nq_ref.xs, hc_dn_w.hint8.q, hc_dn_w.hint8.s, 8192, m, s);
            own.drop(&sq_p.act_s);
            arr[idx] = sq_p.act_q;
        }
        clk_hcdn.markEncode();
        try evalAll(arr[0..iters]);
        freeSlice(&arr);
        const smp_hcdn = clk_hcdn.finish(iters);

        for (0..iters) |idx| arr[idx] = try tnx.qwen4.hc.hcUpMixPrefillFromH(sq_ref.act_q, sq_ref.act_s, hc_up_w.hint8.q, hc_up_w.hint8.s, h_cur_ref, hc_nw, nq_ref.inv_rms, 4, 2048, m, s);
        try evalAll(arr[0..iters]);
        freeSlice(&arr);
        var clk_hcupm = RooflineClock.begin();
        for (0..iters) |idx| arr[idx] = try tnx.qwen4.hc.hcUpMixPrefillFromH(sq_ref.act_q, sq_ref.act_s, hc_up_w.hint8.q, hc_up_w.hint8.s, h_cur_ref, hc_nw, nq_ref.inv_rms, 4, 2048, m, s);
        clk_hcupm.markEncode();
        try evalAll(arr[0..iters]);
        freeSlice(&arr);
        const smp_hcupm = clk_hcupm.finish(iters);

        // GDN core (pipelined)
        const g: kit.blocks.gdn.decode.Geometry = .{ .hk = 16, .hv = 32, .dk = 128, .dv = 128 };
        const conv_dim = g.hk * g.dk * 2 + g.hv * g.dv;
        var conv_w = try makeRandBf16(6201, &[_]c_int{ conv_dim, 4, 1 }, 0.2, s);
        defer own.drop(&conv_w);
        var conv_st = try makeRandBf16(6202, &[_]c_int{ 1, 3, conv_dim }, 0.2, s);
        defer own.drop(&conv_st);
        var ssm_st = try makeRandBf16(6203, &[_]c_int{ 1, g.hv, g.dv, g.dk }, 0.1, s);
        defer own.drop(&ssm_st);
        var a_log = try makeRandBf16(6204, &[_]c_int{g.hv}, 0.2, s);
        defer own.drop(&a_log);
        var dt_bias = try makeRandBf16(6205, &[_]c_int{g.hv}, 0.2, s);
        defer own.drop(&dt_bias);
        var gdn_norm_w = try makeRandBf16(6206, &[_]c_int{g.dv}, 0.5, s);
        defer own.drop(&gdn_norm_w);
        var gsc: gdn.GdnScratch = .{};
        defer gsc.deinit();
        try gdn.ensureScratch(&c, &gsc, s);
        var qkv_g = try makeRandBf16(6207, &[_]c_int{ 1, m, conv_dim }, 0.25, s);
        defer own.drop(&qkv_g);
        var z_g = try makeRandBf16(6208, &[_]c_int{ 1, m, 4096 }, 0.25, s);
        defer own.drop(&z_g);
        var a_g = try makeRandBf16(6209, &[_]c_int{ 1, m, g.hv }, 0.2, s);
        defer own.drop(&a_g);
        var b_g = try makeRandBf16(6210, &[_]c_int{ 1, m, g.hv }, 0.2, s);
        defer own.drop(&b_g);
        const gk_mod = kit.blocks.gdn.kernels;
        const gk_pipe = try gk_mod.gdnRouteKernel(.pipelined, 0, false);
        var T_sc = mlx.mlx_array_new_int(m);
        defer own.drop(&T_sc);
        const kcfg_pipe = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(kcfg_pipe);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg_pipe, &[_]c_int{ 1, m, g.hv, g.dv }, 4, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg_pipe, &[_]c_int{ 1, g.hv, g.dv, g.dk }, 4, .bfloat16));
        try gk_mod.gdnSetGrid(kcfg_pipe, .pipelined, g.dv, g.hv, 1);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg_pipe, "InT", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg_pipe, "StT", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg_pipe, "OutT", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg_pipe, "Dk", g.dk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg_pipe, "Dv", g.dv));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg_pipe, "Hk", g.hk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg_pipe, "Hv", g.hv));
        {
            var p = (try kit.blocks.gdn.decode_fused.gdnPreworkFused(s, .{
                .qkv = qkv_g,
                .qkv_off = 0,
                .qkv_stride = conv_dim,
                .b = b_g,
                .b_off = 0,
                .b_stride = g.hv,
                .a = a_g,
                .a_off = 0,
                .a_stride = g.hv,
                .A_log = a_log,
                .dt_bias = dt_bias,
                .conv_state = conv_st,
                .conv_w = conv_w,
                .q_scale = gsc.q_scale.get(),
                .k_scale = gsc.k_scale.get(),
                .qk_eps = c.rms_norm_eps,
                .hk = g.hk,
                .hv = g.hv,
                .dk = g.dk,
                .dv = g.dv,
                .seq = m,
                .batch = 1,
                .gate = true,
                .g_dtype = .bfloat16,
            })).?;
            defer {
                own.drop(&p.q);
                own.drop(&p.k);
                own.drop(&p.v);
                own.drop(&p.conv_state);
                own.drop(&p.g);
                own.drop(&p.beta);
            }
            const ins = [_]mlx.mlx_array{ p.q, p.k, p.v, p.g, p.beta, ssm_st, T_sc };
            const ivec = mlx.mlx_vector_array_new_data(&ins, ins.len);
            defer _ = mlx.mlx_vector_array_free(ivec);
            var ovec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ovec);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ovec, gk_pipe, ivec, kcfg_pipe, s));
            var y_g = mlx.mlx_array_new();
            defer own.drop(&y_g);
            try mlx.check(mlx.mlx_vector_array_get(&y_g, ovec, 0));
            var ng = (try kit.blocks.gdn.decode_fused.gdnNormGateFused(s, y_g, z_g, 0, 4096, gdn_norm_w, gsc.eps_arr.get(), false, g.hv, g.dv, 1, m)).?;
            defer own.drop(&ng);
            try evalSync(ng);
        }
        for (0..iters) |idx| {
            var p = (try kit.blocks.gdn.decode_fused.gdnPreworkFused(s, .{
                .qkv = qkv_g,
                .qkv_off = 0,
                .qkv_stride = conv_dim,
                .b = b_g,
                .b_off = 0,
                .b_stride = g.hv,
                .a = a_g,
                .a_off = 0,
                .a_stride = g.hv,
                .A_log = a_log,
                .dt_bias = dt_bias,
                .conv_state = conv_st,
                .conv_w = conv_w,
                .q_scale = gsc.q_scale.get(),
                .k_scale = gsc.k_scale.get(),
                .qk_eps = c.rms_norm_eps,
                .hk = g.hk,
                .hv = g.hv,
                .dk = g.dk,
                .dv = g.dv,
                .seq = m,
                .batch = 1,
                .gate = true,
                .g_dtype = .bfloat16,
            })).?;
            defer {
                own.drop(&p.q);
                own.drop(&p.k);
                own.drop(&p.v);
                own.drop(&p.conv_state);
                own.drop(&p.g);
                own.drop(&p.beta);
            }
            const ins = [_]mlx.mlx_array{ p.q, p.k, p.v, p.g, p.beta, ssm_st, T_sc };
            const ivec = mlx.mlx_vector_array_new_data(&ins, ins.len);
            defer _ = mlx.mlx_vector_array_free(ivec);
            var ovec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ovec);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ovec, gk_pipe, ivec, kcfg_pipe, s));
            var y_g = mlx.mlx_array_new();
            defer own.drop(&y_g);
            try mlx.check(mlx.mlx_vector_array_get(&y_g, ovec, 0));
            arr[idx] = (try kit.blocks.gdn.decode_fused.gdnNormGateFused(s, y_g, z_g, 0, 4096, gdn_norm_w, gsc.eps_arr.get(), false, g.hv, g.dv, 1, m)).?;
        }
        try evalAll(arr[0..iters]);
        freeSlice(&arr);
        var clk_gdn = RooflineClock.begin();
        for (0..iters) |idx| {
            var p = (try kit.blocks.gdn.decode_fused.gdnPreworkFused(s, .{
                .qkv = qkv_g,
                .qkv_off = 0,
                .qkv_stride = conv_dim,
                .b = b_g,
                .b_off = 0,
                .b_stride = g.hv,
                .a = a_g,
                .a_off = 0,
                .a_stride = g.hv,
                .A_log = a_log,
                .dt_bias = dt_bias,
                .conv_state = conv_st,
                .conv_w = conv_w,
                .q_scale = gsc.q_scale.get(),
                .k_scale = gsc.k_scale.get(),
                .qk_eps = c.rms_norm_eps,
                .hk = g.hk,
                .hv = g.hv,
                .dk = g.dk,
                .dv = g.dv,
                .seq = m,
                .batch = 1,
                .gate = true,
                .g_dtype = .bfloat16,
            })).?;
            defer {
                own.drop(&p.q);
                own.drop(&p.k);
                own.drop(&p.v);
                own.drop(&p.conv_state);
                own.drop(&p.g);
                own.drop(&p.beta);
            }
            const ins = [_]mlx.mlx_array{ p.q, p.k, p.v, p.g, p.beta, ssm_st, T_sc };
            const ivec = mlx.mlx_vector_array_new_data(&ins, ins.len);
            defer _ = mlx.mlx_vector_array_free(ivec);
            var ovec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ovec);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ovec, gk_pipe, ivec, kcfg_pipe, s));
            var y_g = mlx.mlx_array_new();
            defer own.drop(&y_g);
            try mlx.check(mlx.mlx_vector_array_get(&y_g, ovec, 0));
            arr[idx] = (try kit.blocks.gdn.decode_fused.gdnNormGateFused(s, y_g, z_g, 0, 4096, gdn_norm_w, gsc.eps_arr.get(), false, g.hv, g.dv, 1, m)).?;
        }
        clk_gdn.markEncode();
        try evalAll(arr[0..iters]);
        freeSlice(&arr);
        const smp_gdn = clk_gdn.finish(iters);

        // QSA@kv=16384
        const kv_len: c_int = 16384;
        const nb: c_int = @divExact(kv_len, 4);
        var qsa_pooled = try makeRandBf16(6301, &[_]c_int{ 1, nb, 128 }, 0.2, s);
        defer own.drop(&qsa_pooled);
        var k_cache = try makeRandBf16(6302, &[_]c_int{ 1, 2, kv_len, 256 }, 0.2, s);
        defer own.drop(&k_cache);
        var v_cache = try makeRandBf16(6303, &[_]c_int{ 1, 2, kv_len, 256 }, 0.2, s);
        defer own.drop(&v_cache);
        var q_idx = try makeRandBf16(6304, &[_]c_int{ 1, 4, m, 128 }, 0.2, s);
        defer own.drop(&q_idx);
        var q_attn = try makeRandBf16(6305, &[_]c_int{ 1, 16, m, 256 }, 0.2, s);
        defer own.drop(&q_attn);
        const a_scale: f32 = 1.0 / @sqrt(256.0);
        var sc_i8_ref = try tnx.qsa.qsaScoreFusedI8(q_idx, qsa_pooled, s);
        defer own.drop(&sc_i8_ref);
        var bl_ref = try tnx.qsa.qsaSelectTopBlocks(sc_i8_ref, kv_len - m, m, nb, 4, 512, s);
        defer own.drop(&bl_ref);
        var qout_i8_ref = try tnx.qsa.qsaGatherSdpaPrefillI8(q_attn, k_cache, v_cache, bl_ref, kv_len - m, 4, a_scale, s);
        defer own.drop(&qout_i8_ref);
        try evalAll(&[_]mlx.mlx_array{ sc_i8_ref, bl_ref, qout_i8_ref });

        for (0..iters) |idx| arr[idx] = try tnx.qsa.qsaScoreFusedI8(q_idx, qsa_pooled, s);
        try evalAll(arr[0..iters]);
        freeSlice(&arr);
        var clk_qsc = RooflineClock.begin();
        for (0..iters) |idx| arr[idx] = try tnx.qsa.qsaScoreFusedI8(q_idx, qsa_pooled, s);
        clk_qsc.markEncode();
        try evalAll(arr[0..iters]);
        freeSlice(&arr);
        const smp_qsc = clk_qsc.finish(iters);

        for (0..iters) |idx| arr[idx] = try tnx.qsa.qsaSelectTopBlocks(sc_i8_ref, kv_len - m, m, nb, 4, 512, s);
        try evalAll(arr[0..iters]);
        freeSlice(&arr);
        var clk_qsel = RooflineClock.begin();
        for (0..iters) |idx| arr[idx] = try tnx.qsa.qsaSelectTopBlocks(sc_i8_ref, kv_len - m, m, nb, 4, 512, s);
        clk_qsel.markEncode();
        try evalAll(arr[0..iters]);
        freeSlice(&arr);
        const smp_qsel = clk_qsel.finish(iters);

        for (0..iters) |idx| arr[idx] = try tnx.qsa.qsaGatherSdpaPrefillI8(q_attn, k_cache, v_cache, bl_ref, kv_len - m, 4, a_scale, s);
        try evalAll(arr[0..iters]);
        freeSlice(&arr);
        var clk_qsdpa = RooflineClock.begin();
        for (0..iters) |idx| arr[idx] = try tnx.qsa.qsaGatherSdpaPrefillI8(q_attn, k_cache, v_cache, bl_ref, kv_len - m, 4, a_scale, s);
        clk_qsdpa.markEncode();
        try evalAll(arr[0..iters]);
        freeSlice(&arr);
        const smp_qsdpa = clk_qsdpa.finish(iters);

        // MoE HINT4L-M8 S=8192 (route + unpack vs inline)
        const e: c_int = 256;
        const topk: c_int = 8;
        const inter: c_int = 512;
        const k_dim: c_int = 2048;
        const total_pairs: c_int = m * topk;
        var prng = std.Random.DefaultPrng.init(0x68192);
        const rnd = prng.random();
        const gu_w_buf = try alloc.alloc(u8, @as(usize, @intCast(e * 2 * inter)) * @as(usize, @intCast(@divExact(k_dim, 2))));
        defer alloc.free(gu_w_buf);
        const dn_w_buf = try alloc.alloc(u8, @as(usize, @intCast(e * k_dim)) * @as(usize, @intCast(@divExact(inter, 2))));
        defer alloc.free(dn_w_buf);
        for (gu_w_buf) |*vb| vb.* = rnd.int(u8);
        for (dn_w_buf) |*vb| vb.* = rnd.int(u8);
        const gu_m_buf = try alloc.alloc(u8, @as(usize, @intCast(e * 2 * inter)) * @as(usize, @intCast(@divExact(k_dim, 16))));
        defer alloc.free(gu_m_buf);
        const dn_m_buf = try alloc.alloc(u8, @as(usize, @intCast(e * k_dim)) * @as(usize, @intCast(@divExact(inter, 16))));
        defer alloc.free(dn_m_buf);
        for (gu_m_buf) |*vm| vm.* = rnd.int(u8);
        for (dn_m_buf) |*vm| vm.* = rnd.int(u8);
        const gu_s_buf = try alloc.alloc(f32, @as(usize, @intCast(e * 2 * inter)) * @as(usize, @intCast(@divExact(k_dim, 256))));
        defer alloc.free(gu_s_buf);
        const dn_s_buf = try alloc.alloc(f32, @as(usize, @intCast(e * k_dim)) * @as(usize, @intCast(@divExact(inter, 256))));
        defer alloc.free(dn_s_buf);
        for (gu_s_buf) |*vs| vs.* = (0.4 + rnd.float(f32)) / 256.0;
        for (dn_s_buf) |*vs| vs.* = (0.4 + rnd.float(f32)) / 256.0;

        var gu_q = mlx.mlx_array_new_data(gu_w_buf.ptr, &[_]c_int{ e, 2 * inter, @divExact(k_dim, 2) }, 3, .uint8);
        defer own.drop(&gu_q);
        var dn_q = mlx.mlx_array_new_data(dn_w_buf.ptr, &[_]c_int{ e, k_dim, @divExact(inter, 2) }, 3, .uint8);
        defer own.drop(&dn_q);
        var gu_m = mlx.mlx_array_new_data(gu_m_buf.ptr, &[_]c_int{ e, 2 * inter, @divExact(k_dim, 16) }, 3, .uint8);
        defer own.drop(&gu_m);
        var dn_m = mlx.mlx_array_new_data(dn_m_buf.ptr, &[_]c_int{ e, k_dim, @divExact(inter, 16) }, 3, .uint8);
        defer own.drop(&dn_m);
        var gu_s = mlx.mlx_array_new_data(gu_s_buf.ptr, &[_]c_int{ e, 2 * inter, @divExact(k_dim, 256) }, 3, .float32);
        defer own.drop(&gu_s);
        var dn_s = mlx.mlx_array_new_data(dn_s_buf.ptr, &[_]c_int{ e, k_dim, @divExact(inter, 256) }, 3, .float32);
        defer own.drop(&dn_s);
        try evalAll(&[_]mlx.mlx_array{ gu_q, dn_q, gu_m, dn_m, gu_s, dn_s });

        const ibuf = try alloc.alloc(u32, @intCast(total_pairs));
        defer alloc.free(ibuf);
        const sbuf = try alloc.alloc(f32, @intCast(total_pairs));
        defer alloc.free(sbuf);
        for (0..@intCast(m)) |tok| {
            for (0..@intCast(topk)) |ti| {
                ibuf[tok * @as(usize, @intCast(topk)) + ti] = @intCast((tok * 19 + ti * 31) % 256);
                sbuf[tok * @as(usize, @intCast(topk)) + ti] = 0.125;
            }
        }
        var inds_flat = mlx.mlx_array_new_data(ibuf.ptr, &[_]c_int{total_pairs}, 1, .uint32);
        defer own.drop(&inds_flat);
        var sc_f32 = mlx.mlx_array_new_data(sbuf.ptr, &[_]c_int{total_pairs}, 1, .float32);
        defer own.drop(&sc_f32);
        var sc_bf = mlx.mlx_array_new();
        defer own.drop(&sc_bf);
        try mlx.check(mlx.mlx_astype(&sc_bf, sc_f32, .bfloat16, s));
        var rt = try tnx.hint8_moe_fused.moeRouteTilesB256(inds_flat, total_pairs, e, topk, s);
        defer rt.deinit();
        var gu_i8 = try tnx.hint4l.moe.unpackHint4lMoeToI8(gu_q, gu_m, e, 2 * inter, k_dim, 16, s);
        defer own.drop(&gu_i8);
        var dn_i8 = try tnx.hint4l.moe.unpackHint4lMoeToI8(dn_q, dn_m, e, k_dim, inter, 16, s);
        defer own.drop(&dn_i8);
        var qa_act = try tnx.hint8_moe_fused.coopGemmStage1SwigluQuantB256(qx_2k.q, gu_i8, qx_2k.s, gu_s, rt.tiles, rt.count, rt.rmap, total_pairs, rt.max_tiles, inter, k_dim, true, s);
        defer qa_act.deinit();
        try evalAll(&[_]mlx.mlx_array{ inds_flat, sc_bf, gu_i8, dn_i8, qa_act.q, qa_act.s });

        // Warmup MoE substeps
        {
            var q_h4 = try tnx.hint4l.moe.coopGemmHint4lStage1SwigluQuantB256(qx_2k.q, gu_q, gu_m, qx_2k.s, gu_s, rt.tiles, rt.count, rt.rmap, total_pairs, rt.max_tiles, inter, k_dim, true, 16, s);
            defer q_h4.deinit();
            var o_h4 = try tnx.hint4l.moe.coopGemmHint4lStage2ScatterB256(q_h4.q, dn_q, dn_m, q_h4.s, dn_s, rt.tiles, rt.count, rt.order, sc_bf, total_pairs, rt.max_tiles, k_dim, inter, m, topk, 16, .bfloat16, s);
            defer own.drop(&o_h4);
            var o_h8 = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256(qa_act.q, dn_i8, qa_act.s, dn_s, rt.tiles, rt.count, rt.order, sc_bf, total_pairs, rt.max_tiles, k_dim, inter, m, topk, .bfloat16, s);
            defer own.drop(&o_h8);
            try evalAll(&[_]mlx.mlx_array{ o_h4, o_h8 });
        }

        const moe_it: usize = 2;
        for (0..moe_it) |idx| arr[idx] = try tnx.hint4l.moe.unpackHint4lMoeToI8(gu_q, gu_m, e, 2 * inter, k_dim, 16, s);
        try evalAll(arr[0..moe_it]);
        freeSlice(&arr);
        var clk_ugu = RooflineClock.begin();
        for (0..moe_it) |idx| arr[idx] = try tnx.hint4l.moe.unpackHint4lMoeToI8(gu_q, gu_m, e, 2 * inter, k_dim, 16, s);
        clk_ugu.markEncode();
        try evalAll(arr[0..moe_it]);
        freeSlice(&arr);
        const smp_ugu = clk_ugu.finish(moe_it);

        for (0..moe_it) |idx| arr[idx] = try tnx.hint4l.moe.unpackHint4lMoeToI8(dn_q, dn_m, e, k_dim, inter, 16, s);
        try evalAll(arr[0..moe_it]);
        freeSlice(&arr);
        var clk_udn = RooflineClock.begin();
        for (0..moe_it) |idx| arr[idx] = try tnx.hint4l.moe.unpackHint4lMoeToI8(dn_q, dn_m, e, k_dim, inter, 16, s);
        clk_udn.markEncode();
        try evalAll(arr[0..moe_it]);
        freeSlice(&arr);
        const smp_udn = clk_udn.finish(moe_it);

        for (0..moe_it) |idx| {
            var q_tmp = try tnx.hint8_moe_fused.coopGemmStage1SwigluQuantB256(qx_2k.q, gu_i8, qx_2k.s, gu_s, rt.tiles, rt.count, rt.rmap, total_pairs, rt.max_tiles, inter, k_dim, true, s);
            own.drop(&q_tmp.s);
            arr[idx] = q_tmp.q;
        }
        try evalAll(arr[0..moe_it]);
        freeSlice(&arr);
        var clk_s1_h8 = RooflineClock.begin();
        for (0..moe_it) |idx| {
            var q_tmp = try tnx.hint8_moe_fused.coopGemmStage1SwigluQuantB256(qx_2k.q, gu_i8, qx_2k.s, gu_s, rt.tiles, rt.count, rt.rmap, total_pairs, rt.max_tiles, inter, k_dim, true, s);
            own.drop(&q_tmp.s);
            arr[idx] = q_tmp.q;
        }
        clk_s1_h8.markEncode();
        try evalAll(arr[0..moe_it]);
        freeSlice(&arr);
        const smp_s1_h8 = clk_s1_h8.finish(moe_it);

        for (0..moe_it) |idx| arr[idx] = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256(qa_act.q, dn_i8, qa_act.s, dn_s, rt.tiles, rt.count, rt.order, sc_bf, total_pairs, rt.max_tiles, k_dim, inter, m, topk, .bfloat16, s);
        try evalAll(arr[0..moe_it]);
        freeSlice(&arr);
        var clk_s2_h8 = RooflineClock.begin();
        for (0..moe_it) |idx| arr[idx] = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256(qa_act.q, dn_i8, qa_act.s, dn_s, rt.tiles, rt.count, rt.order, sc_bf, total_pairs, rt.max_tiles, k_dim, inter, m, topk, .bfloat16, s);
        clk_s2_h8.markEncode();
        try evalAll(arr[0..moe_it]);
        freeSlice(&arr);
        const smp_s2_h8 = clk_s2_h8.finish(moe_it);

        for (0..moe_it) |idx| {
            var q_h4 = try tnx.hint4l.moe.coopGemmHint4lStage1SwigluQuantB256(qx_2k.q, gu_q, gu_m, qx_2k.s, gu_s, rt.tiles, rt.count, rt.rmap, total_pairs, rt.max_tiles, inter, k_dim, true, 16, s);
            defer q_h4.deinit();
            arr[idx] = try tnx.hint4l.moe.coopGemmHint4lStage2ScatterB256(q_h4.q, dn_q, dn_m, q_h4.s, dn_s, rt.tiles, rt.count, rt.order, sc_bf, total_pairs, rt.max_tiles, k_dim, inter, m, topk, 16, .bfloat16, s);
        }
        try evalAll(arr[0..moe_it]);
        freeSlice(&arr);
        var clk_h4_inl = RooflineClock.begin();
        for (0..moe_it) |idx| {
            var q_h4 = try tnx.hint4l.moe.coopGemmHint4lStage1SwigluQuantB256(qx_2k.q, gu_q, gu_m, qx_2k.s, gu_s, rt.tiles, rt.count, rt.rmap, total_pairs, rt.max_tiles, inter, k_dim, true, 16, s);
            defer q_h4.deinit();
            arr[idx] = try tnx.hint4l.moe.coopGemmHint4lStage2ScatterB256(q_h4.q, dn_q, dn_m, q_h4.s, dn_s, rt.tiles, rt.count, rt.order, sc_bf, total_pairs, rt.max_tiles, k_dim, inter, m, topk, 16, .bfloat16, s);
        }
        clk_h4_inl.markEncode();
        try evalAll(arr[0..moe_it]);
        freeSlice(&arr);
        const smp_h4_inl = clk_h4_inl.finish(moe_it);

        printRooflineHeader("Prefill (S=8192 chunk, 40L: 80 HC, 30 GDN, 10 Attn, 40 HINT4L-M8 MoE)");
        emitRooflineRow("HC norm+quant (no-n4)", 80, smp_hcnq, 0.27, 469.8, 128.9);
        emitRooflineRow("HC down+silu+quant", 80, smp_hcdn, 34.38, 79.7, 236.0);
        emitRooflineRow("HC up+mix (from H)", 80, smp_hcupm, 34.36, 172.0, 236.0);
        emitRooflineRow("GDN quantizeI8(8k,2k)", 30, smp_q2k, 0.03, 50.4, 236.0);
        emitRooflineRow("GDN qkvz pure NAX", 30, smp_qkvz_pure, 412.32, 243.3, 236.0);
        emitRooflineRow("GDN qkvz+quant (matmul)", 30, smp_qkvz, 412.35, 293.7, 236.0);
        emitRooflineRow("GDN ab (64x2048 BF16)", 30, smp_ab, 2.15, 34.9, 128.9);
        emitRooflineRow("GDN core (pipelined)", 30, smp_gdn, 25.77, 268.4, 128.9);
        emitRooflineRow("GDN out pure NAX", 30, smp_out_pure, 137.44, 75.6, 236.0);
        emitRooflineRow("GDN out+quant (matmul)", 30, smp_out, 137.47, 126.0, 236.0);
        emitRooflineRow("Attn qkvi+quant", 10, smp_qkvi, 330.74, 248.9, 236.0);
        emitRooflineRow("QSA@16k score (INT8)", 10, smp_qsc, 34.36, 34.6, 236.0);
        emitRooflineRow("QSA@16k select", 10, smp_qsel, 0.50, 151.0, 128.9);
        emitRooflineRow("QSA@16k SDPA (INT8)", 10, smp_qsdpa, 274.88, 256.0, 236.0);
        emitRooflineRow("Attn o_proj+quant", 10, smp_out, 137.47, 126.0, 236.0);
        emitRooflineRow("MoE router (BF16)", 40, smp_rtr, 8.59, 44.1, 128.9);
        emitRooflineRow("MoE unpack_gu", 40, smp_ugu, 0.00, 838.9, 236.0);
        emitRooflineRow("MoE unpack_dn", 40, smp_udn, 0.00, 419.4, 236.0);
        emitRooflineRow("MoE S1+swq (HINT8)", 40, smp_s1_h8, 274.88, 704.7, 236.0);
        emitRooflineRow("MoE S2sc (HINT8)", 40, smp_s2_h8, 137.44, 335.6, 236.0);
        emitRooflineRow("MoE HINT4L inline (total)", 40, smp_h4_inl, 412.32, 302.1, 236.0);
        emitRooflineRow("Shared sgu (1024x2048)", 40, smp_sgu, 34.36, 52.5, 236.0);
        emitRooflineRow("Shared swq+sdn (2048x512)", 40, smp_sdn, 17.18, 59.8, 236.0);

        // PLE GPU tail (S=8192)
        var smp_ple_tail: RooflineSample = .{ .call_ms = 0, .enc_ms = 0, .cpu_pct = 0 };
        {
            var p_jout = try makeRandBf16(6360, &[_]c_int{ 1, m, 10240 }, 0.2, s);
            defer own.drop(&p_jout);
            var p_st = try makeRandBf16(6361, &[_]c_int{ 1, m, 8192 }, 0.2, s);
            defer own.drop(&p_st);
            var p_nk = try makeRandBf16(6362, &[_]c_int{ 4, 2048 }, 0.3, s);
            defer own.drop(&p_nk);
            var p_nq = try makeRandBf16(6363, &[_]c_int{ 4, 2048 }, 0.3, s);
            defer own.drop(&p_nq);
            var p_nc = try makeRandBf16(6364, &[_]c_int{ 4, 2048 }, 0.3, s);
            defer own.drop(&p_nc);
            var p_cw = try makeRandBf16(6365, &[_]c_int{ 8192, 4, 1 }, 0.3, s);
            defer own.drop(&p_cw);
            try evalAll(&[_]mlx.mlx_array{ p_jout, p_st, p_nk, p_nq, p_nc, p_cw });
            var gn_w = try tnx.qwen4.ple.pleGateNormJoined(p_jout, p_st, p_nk, p_nq, p_nc, 4, 2048, 1, m, c.rms_norm_eps, s);
            defer gn_w.deinit();
            var ca_w = try tnx.qwen4.ple.pleDilatedConvAdd(null, gn_w.gvn, gn_w.gv, p_st, p_cw, 1, m, 8192, 4, 3, s);
            defer ca_w.deinit();
            try evalAll(&[_]mlx.mlx_array{ ca_w.out, ca_w.new_state });
            var clk_ple = RooflineClock.begin();
            for (0..3) |idx| {
                var gn_t = try tnx.qwen4.ple.pleGateNormJoined(p_jout, p_st, p_nk, p_nq, p_nc, 4, 2048, 1, m, c.rms_norm_eps, s);
                defer gn_t.deinit();
                var ca_t = try tnx.qwen4.ple.pleDilatedConvAdd(null, gn_t.gvn, gn_t.gv, p_st, p_cw, 1, m, 8192, 4, 3, s);
                own.drop(&ca_t.new_state);
                arr[idx] = ca_t.out;
            }
            clk_ple.markEncode();
            try evalAll(arr[0..3]);
            freeSlice(arr[0..3]);
            smp_ple_tail = clk_ple.finish(3);
            // Model has 1 PLE layer at idx 1, so report Chunk as 1 call (equivalent to count=40 scale? use count=1 so Chunk=Call!)
            emitRooflineRow("PLE GPU tail (S=8192, 1L)", 1, smp_ple_tail, 0.0, 2.55, 819.0);
        }

        const moe_unpack_tot = (smp_ugu.call_ms + smp_udn.call_ms + smp_s1_h8.call_ms + smp_s2_h8.call_ms);
        const moe_choice = @min(moe_unpack_tot, smp_h4_inl.call_ms);
        const pf_wall_ms = (smp_hcnq.call_ms + smp_hcdn.call_ms + smp_hcupm.call_ms) * 80.0 +
            (smp_qkvz.call_ms + smp_ab.call_ms + smp_gdn.call_ms + smp_out.call_ms) * 30.0 +
            (smp_qkvi.call_ms + smp_qsc.call_ms + smp_qsel.call_ms + smp_qsdpa.call_ms + smp_out.call_ms) * 10.0 +
            (smp_rtr.call_ms + moe_choice + smp_sgu.call_ms + smp_sdn.call_ms) * 40.0;
        const pf_enc_ms = (smp_hcnq.enc_ms + smp_hcdn.enc_ms + smp_hcupm.enc_ms) * 80.0 +
            (smp_qkvz.enc_ms + smp_ab.enc_ms + smp_gdn.enc_ms + smp_out.enc_ms) * 30.0 +
            (smp_qkvi.enc_ms + smp_qsc.enc_ms + smp_qsel.enc_ms + smp_qsdpa.enc_ms + smp_out.enc_ms) * 10.0 +
            (smp_rtr.enc_ms + @min(smp_h4_inl.enc_ms, smp_ugu.enc_ms + smp_udn.enc_ms + smp_s1_h8.enc_ms + smp_s2_h8.enc_ms) + smp_sgu.enc_ms + smp_sdn.enc_ms) * 40.0;
        const pf_gflops: f64 = 48955.0; // Total prefill S=8192 GFLOP (~5.976 GFLOP/tok * 8192)
        const pf_bytes_mb: f64 = 124500.0;
        std.debug.print(
            "| **PHASE 1 TOTAL (S=8192)** | 40 | {d:.3} | {d:.2} | {d:.2} | - | {d:.2} | {d:.1}% | {d:.1} | {d:.1}% | {d:.1} | {d:.0} tok/s |\n",
            .{
                pf_wall_ms,                                 pf_wall_ms,                               pf_enc_ms,
                pf_gflops / pf_wall_ms,                     100.0 * (pf_gflops / pf_wall_ms) / 236.0, pf_bytes_mb / pf_wall_ms,
                100.0 * (pf_bytes_mb / pf_wall_ms) / 819.0, (pf_gflops * 1000.0) / pf_bytes_mb,       8192000.0 / pf_wall_ms,
            },
        );
    }

    // ── PHASE 2: COLD-DRAM DECODE (M=1) & SPEC-VERIFY (M=3) 40-LAYER EQUIVALENT ──
    {
        const cold_iters: usize = 6;
        for ([_]c_int{ 1, 3, 8 }) |m_val| {
            var hdr_buf: [96]u8 = undefined;
            const title = std.fmt.bufPrint(&hdr_buf, "Cold-DRAM Decode/Verify M={d} (40L equiv)", .{m_val}) catch "Cold-DRAM";
            printRooflineHeader(title);

            // 1) Cold HC x80 (~340 MB)
            var smp_hc_l1: RooflineSample = .{ .call_ms = 0, .enc_ms = 0, .cpu_pct = 0 };
            var smp_hc_l2: RooflineSample = .{ .call_ms = 0, .enc_ms = 0, .cpu_pct = 0 };
            {
                const n_hc: usize = 80;
                const hc_dn_q = try alloc.alloc(mlx.mlx_array, n_hc);
                const hc_dn_s = try alloc.alloc(mlx.mlx_array, n_hc);
                const hc_up_q = try alloc.alloc(mlx.mlx_array, n_hc);
                const hc_up_s = try alloc.alloc(mlx.mlx_array, n_hc);
                const hc_inj = try alloc.alloc(mlx.mlx_array, n_hc);
                const hc_nw = try alloc.alloc(mlx.mlx_array, n_hc);
                defer {
                    freeSlice(hc_dn_q);
                    alloc.free(hc_dn_q);
                    freeSlice(hc_dn_s);
                    alloc.free(hc_dn_s);
                    freeSlice(hc_up_q);
                    alloc.free(hc_up_q);
                    freeSlice(hc_up_s);
                    alloc.free(hc_up_s);
                    freeSlice(hc_inj);
                    alloc.free(hc_inj);
                    freeSlice(hc_nw);
                    alloc.free(hc_nw);
                }
                for (0..n_hc) |lh| {
                    hc_dn_q[lh] = mlx.mlx_array_new();
                    hc_dn_s[lh] = mlx.mlx_array_new();
                    hc_up_q[lh] = mlx.mlx_array_new();
                    hc_up_s[lh] = mlx.mlx_array_new();
                    hc_inj[lh] = mlx.mlx_array_new();
                    hc_nw[lh] = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_ones(&hc_dn_q[lh], &[_]c_int{ 256, 8192 }, 2, .int8, s));
                    try mlx.check(mlx.mlx_ones(&hc_dn_s[lh], &[_]c_int{ 32, 256 }, 2, .float32, s));
                    try mlx.check(mlx.mlx_ones(&hc_up_q[lh], &[_]c_int{ 8192, 256 }, 2, .int8, s));
                    try mlx.check(mlx.mlx_ones(&hc_up_s[lh], &[_]c_int{8192}, 1, .float32, s));
                    try mlx.check(mlx.mlx_ones(&hc_inj[lh], &[_]c_int{ 8192, 4 }, 2, .bfloat16, s));
                    try mlx.check(mlx.mlx_ones(&hc_nw[lh], &[_]c_int{ 4, 2048 }, 2, .bfloat16, s));
                }
                try evalAll(hc_dn_q);
                try evalAll(hc_dn_s);
                try evalAll(hc_up_q);
                try evalAll(hc_up_s);
                try evalAll(hc_inj);
                try evalAll(hc_nw);

                var h_in_c = try makeRandBf16(6400 + @as(u64, @intCast(m_val)), &[_]c_int{ 1, m_val, 8192 }, 0.2, s);
                defer own.drop(&h_in_c);
                var pout_c = try makeRandBf16(6410 + @as(u64, @intCast(m_val)), &[_]c_int{ 1, m_val, 2048 }, 0.2, s);
                defer own.drop(&pout_c);
                var pinj_c = try makeRandBf16(6420 + @as(u64, @intCast(m_val)), &[_]c_int{ 1, m_val, 4, 1 }, 0.2, s);
                defer own.drop(&pinj_c);
                var n4_in_c = try makeRandBf16(6430 + @as(u64, @intCast(m_val)), &[_]c_int{ 1, m_val, 4, 2048 }, 0.2, s);
                defer own.drop(&n4_in_c);
                var dp_in_c = mlx.mlx_array_new();
                defer own.drop(&dp_in_c);
                try mlx.check(mlx.mlx_ones(&dp_in_c, &[_]c_int{ m_val, 4, 256 }, 3, .float32, s));
                var injp_in_c = mlx.mlx_array_new();
                defer own.drop(&injp_in_c);
                try mlx.check(mlx.mlx_ones(&injp_in_c, &[_]c_int{ m_val, 4, 4 }, 3, .float32, s));
                try evalAll(&[_]mlx.mlx_array{ dp_in_c, injp_in_c });

                // Warmup
                {
                    var rw = try tnx.qwen4.hc.hcNormRotDown(h_in_c, hc_nw[0], hc_dn_q[0], hc_dn_s[0], hc_inj[0], pout_c, pinj_c, 4, 2048, 256, m_val, c.rms_norm_eps, s);
                    defer rw.deinit();
                    var rs = try tnx.qwen4.hc.hcSiluRotUpMix2WithInj(rw.down_part, hc_up_q[0], hc_up_s[0], rw.n4, rw.inj_part, 4, 2048, m_val, s);
                    defer rs.deinit();
                    try evalAll(&[_]mlx.mlx_array{ rs.mixed, rs.inj });
                }
                var outs_l1: [n_hc]mlx.mlx_array = @splat(.{});
                defer freeSlice(&outs_l1);
                var best_l1: f64 = 1e9;
                for (0..cold_iters) |_| {
                    var clk = RooflineClock.begin();
                    for (0..n_hc) |lh| {
                        var rl1 = try tnx.qwen4.hc.hcNormRotDown(h_in_c, hc_nw[lh], hc_dn_q[lh], hc_dn_s[lh], hc_inj[lh], pout_c, pinj_c, 4, 2048, 256, m_val, c.rms_norm_eps, s);
                        own.drop(&rl1.h_next);
                        own.drop(&rl1.n4);
                        own.drop(&rl1.inj_part);
                        outs_l1[lh] = rl1.down_part;
                    }
                    clk.markEncode();
                    try evalAll(&outs_l1);
                    const smp = clk.finish(n_hc);
                    if (smp.call_ms < best_l1) {
                        best_l1 = smp.call_ms;
                        smp_hc_l1 = smp;
                    }
                    freeSlice(&outs_l1);
                }

                var best_l2: f64 = 1e9;
                for (0..cold_iters) |_| {
                    var clk = RooflineClock.begin();
                    for (0..n_hc) |lh| {
                        var rl2 = try tnx.qwen4.hc.hcSiluRotUpMix2WithInj(dp_in_c, hc_up_q[lh], hc_up_s[lh], n4_in_c, injp_in_c, 4, 2048, m_val, s);
                        own.drop(&rl2.inj);
                        outs_l1[lh] = rl2.mixed;
                    }
                    clk.markEncode();
                    try evalAll(&outs_l1);
                    const smp = clk.finish(n_hc);
                    if (smp.call_ms < best_l2) {
                        best_l2 = smp.call_ms;
                        smp_hc_l2 = smp;
                    }
                    freeSlice(&outs_l1);
                }

                // Coalesced Split L1 + UP_JHS L2 benchmarks
                var nrot_in_c = mlx.mlx_array_new();
                defer own.drop(&nrot_in_c);
                try mlx.check(mlx.mlx_ones(&nrot_in_c, &[_]c_int{ m_val, 8192 }, 2, .bfloat16, s));
                var act_rot_c = mlx.mlx_array_new();
                defer own.drop(&act_rot_c);
                try mlx.check(mlx.mlx_ones(&act_rot_c, &[_]c_int{ m_val, 256 }, 2, .bfloat16, s));
                try evalAll(&[_]mlx.mlx_array{ nrot_in_c, act_rot_c });
                {
                    var nrpw = try tnx.qwen4.hc.hcNormRotPar(h_in_c, hc_nw[0], hc_inj[0], pout_c, pinj_c, 4, 2048, m_val, c.rms_norm_eps, .bfloat16, s);
                    defer nrpw.deinit();
                    var dnw = try tnx.qwen4.hc.hcDownGemv(nrpw.n_rot, hc_dn_q[0], hc_dn_s[0], 8192, 256, m_val, s);
                    defer own.drop(&dnw);
                    var srw = try tnx.qwen4.hc.hcSiluRotOnly(dnw, nrpw.inj_part, 4, m_val, false, s);
                    defer srw.deinit();
                    var upw = try tnx.qwen4.hc.hcUpMixJhsOnly(srw.act_rot, hc_up_q[0], hc_up_s[0], nrpw.n4, 4, 2048, m_val, true, s);
                    defer own.drop(&upw);
                    var jw = try tnx.qwen4.hc.hcSiluRotUpMix2JhsWithInj(dp_in_c, hc_up_q[0], hc_up_s[0], n4_in_c, injp_in_c, 4, 2048, m_val, s);
                    defer jw.deinit();
                    try evalAll(&[_]mlx.mlx_array{ upw, jw.mixed });
                }

                var smp_hc_l1_split: RooflineSample = .{ .call_ms = 0, .enc_ms = 0, .cpu_pct = 0 };
                var best_l1s: f64 = 1e9;
                for (0..cold_iters) |_| {
                    var clk = RooflineClock.begin();
                    for (0..n_hc) |lh| {
                        var nrp_c = try tnx.qwen4.hc.hcNormRotPar(h_in_c, hc_nw[lh], hc_inj[lh], pout_c, pinj_c, 4, 2048, m_val, c.rms_norm_eps, .bfloat16, s);
                        const dn_c = try tnx.qwen4.hc.hcDownGemv(nrp_c.n_rot, hc_dn_q[lh], hc_dn_s[lh], 8192, 256, m_val, s);
                        own.drop(&nrp_c.h_next);
                        own.drop(&nrp_c.n4);
                        own.drop(&nrp_c.n_rot);
                        own.drop(&nrp_c.inj_part);
                        outs_l1[lh] = dn_c;
                    }
                    clk.markEncode();
                    try evalAll(&outs_l1);
                    const smp = clk.finish(n_hc);
                    if (smp.call_ms < best_l1s) {
                        best_l1s = smp.call_ms;
                        smp_hc_l1_split = smp;
                    }
                    freeSlice(&outs_l1);
                }

                var smp_hc_l2_jhs: RooflineSample = .{ .call_ms = 0, .enc_ms = 0, .cpu_pct = 0 };
                var best_l2j: f64 = 1e9;
                for (0..cold_iters) |_| {
                    var clk = RooflineClock.begin();
                    for (0..n_hc) |lh| {
                        var rl2 = try tnx.qwen4.hc.hcSiluRotUpMix2JhsWithInj(dp_in_c, hc_up_q[lh], hc_up_s[lh], n4_in_c, injp_in_c, 4, 2048, m_val, s);
                        own.drop(&rl2.inj);
                        outs_l1[lh] = rl2.mixed;
                    }
                    clk.markEncode();
                    try evalAll(&outs_l1);
                    const smp = clk.finish(n_hc);
                    if (smp.call_ms < best_l2j) {
                        best_l2j = smp.call_ms;
                        smp_hc_l2_jhs = smp;
                    }
                    freeSlice(&outs_l1);
                }

                var smp_hc_l2_split: RooflineSample = .{ .call_ms = 0, .enc_ms = 0, .cpu_pct = 0 };
                var best_l2s: f64 = 1e9;
                for (0..cold_iters) |_| {
                    var clk = RooflineClock.begin();
                    for (0..n_hc) |lh| {
                        var sr_c = try tnx.qwen4.hc.hcSiluRotOnly(dp_in_c, injp_in_c, 4, m_val, true, s);
                        const mx_c = try tnx.qwen4.hc.hcUpMixJhsOnly(sr_c.act_rot, hc_up_q[lh], hc_up_s[lh], n4_in_c, 4, 2048, m_val, true, s);
                        own.drop(&sr_c.act_rot);
                        own.drop(&sr_c.inj);
                        outs_l1[lh] = mx_c;
                    }
                    clk.markEncode();
                    try evalAll(&outs_l1);
                    const smp = clk.finish(n_hc);
                    if (smp.call_ms < best_l2s) {
                        best_l2s = smp.call_ms;
                        smp_hc_l2_split = smp;
                    }
                    freeSlice(&outs_l1);
                }

                const mf: f64 = @floatFromInt(m_val);
                emitRooflineRow("HC L1 (hcNormRotDown)", 80, smp_hc_l1, mf * 0.00426, 2.13, 819.0);
                emitRooflineRow("HC L1 split (NormRot+Down)", 80, smp_hc_l1_split, mf * 0.00426, 2.13, 819.0);
                emitRooflineRow("HC L2 (hcSiluRotUpMix2)", 80, smp_hc_l2, mf * 0.00419, 2.10, 819.0);
                emitRooflineRow("HC L2 (UP_JHS fused)", 80, smp_hc_l2_jhs, mf * 0.00419, 2.10, 819.0);
                emitRooflineRow("HC L2 split (JHS 0-bar)", 80, smp_hc_l2_split, mf * 0.00419, 2.10, 819.0);
            }

            // 2) Cold 2D GDN qkvz (x30, 756 MB): compare SIMT HINT8 (live default), W8A16, and W8A8 small-M
            var smp_c2d: RooflineSample = .{ .call_ms = 0, .enc_ms = 0, .cpu_pct = 0 };
            var smp_c2d_simt: RooflineSample = .{ .call_ms = 0, .enc_ms = 0, .cpu_pct = 0 };
            var smp_c2d_w8a8: RooflineSample = .{ .call_ms = 0, .enc_ms = 0, .cpu_pct = 0 };
            {
                const n_2d: usize = 30;
                const d_q = try alloc.alloc(mlx.mlx_array, n_2d);
                const d_s = try alloc.alloc(mlx.mlx_array, n_2d);
                defer {
                    freeSlice(d_q);
                    alloc.free(d_q);
                    freeSlice(d_s);
                    alloc.free(d_s);
                }
                for (0..n_2d) |li| {
                    d_q[li] = mlx.mlx_array_new();
                    d_s[li] = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_ones(&d_q[li], &[_]c_int{ 12288, 2048 }, 2, .int8, s));
                    try mlx.check(mlx.mlx_ones(&d_s[li], &[_]c_int{ 8, 12288 }, 2, .float32, s));
                }
                try evalAll(d_q);
                try evalAll(d_s);
                var xm = try makeRandBf16(6440 + @as(u64, @intCast(m_val)), &[_]c_int{ m_val, 2048 }, 0.3, s);
                defer own.drop(&xm);
                var xr = try tnx.rotateHint8XWithDtype(xm, .bfloat16, s);
                defer own.drop(&xr);
                var qa_sm = try tnx.quantizeActSmallM(xm, true, s);
                defer qa_sm.deinit();
                try evalAll(&[_]mlx.mlx_array{ xr, qa_sm.q, qa_sm.s });
                var outs_2d: [n_2d]mlx.mlx_array = @splat(.{});
                defer freeSlice(&outs_2d);

                var wv = try tnx.hint8_w8a16_b256.gemvW8a16B256PreRotatedWithOpts(xr, d_q[0], d_s[0], .bfloat16, 64, 2, s);
                defer own.drop(&wv);
                var ws_m = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(xr, d_q[0], d_s[0], .bfloat16, 4, s);
                defer own.drop(&ws_m);
                var ww_m = if (m_val == 1)
                    try tnx.hint8_decode.gemvI8B256SmallM(qa_sm.q, qa_sm.s, d_q[0], d_s[0], .bfloat16, 4, s)
                else
                    try tnx.hint8_decode.gemmI8NarrowB256F(qa_sm.q, qa_sm.s, d_q[0], d_s[0], .bfloat16, 64, 4, s);
                defer own.drop(&ww_m);
                try evalAll(&[_]mlx.mlx_array{ wv, ws_m, ww_m });

                var best_2d: f64 = 1e9;
                for (0..cold_iters) |_| {
                    var clk = RooflineClock.begin();
                    for (0..n_2d) |li| outs_2d[li] = try tnx.hint8_w8a16_b256.gemvW8a16B256PreRotatedWithOpts(xr, d_q[li], d_s[li], .bfloat16, 64, 2, s);
                    clk.markEncode();
                    try evalAll(&outs_2d);
                    const smp = clk.finish(n_2d);
                    if (smp.call_ms < best_2d) {
                        best_2d = smp.call_ms;
                        smp_c2d = smp;
                    }
                    freeSlice(&outs_2d);
                }

                var best_simt: f64 = 1e9;
                for (0..cold_iters) |_| {
                    var clk = RooflineClock.begin();
                    for (0..n_2d) |li| outs_2d[li] = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(xr, d_q[li], d_s[li], .bfloat16, 4, s);
                    clk.markEncode();
                    try evalAll(&outs_2d);
                    const smp = clk.finish(n_2d);
                    if (smp.call_ms < best_simt) {
                        best_simt = smp.call_ms;
                        smp_c2d_simt = smp;
                    }
                    freeSlice(&outs_2d);
                }

                var best_w8a8: f64 = 1e9;
                for (0..cold_iters) |_| {
                    var clk = RooflineClock.begin();
                    for (0..n_2d) |li| {
                        outs_2d[li] = if (m_val == 1)
                            try tnx.hint8_decode.gemvI8B256SmallM(qa_sm.q, qa_sm.s, d_q[li], d_s[li], .bfloat16, 4, s)
                        else
                            try tnx.hint8_decode.gemmI8NarrowB256F(qa_sm.q, qa_sm.s, d_q[li], d_s[li], .bfloat16, 64, 4, s);
                    }
                    clk.markEncode();
                    try evalAll(&outs_2d);
                    const smp = clk.finish(n_2d);
                    if (smp.call_ms < best_w8a8) {
                        best_w8a8 = smp.call_ms;
                        smp_c2d_w8a8 = smp;
                    }
                    freeSlice(&outs_2d);
                }

                const mf: f64 = @floatFromInt(m_val);
                emitRooflineRow("GDN qkvz Cold (W8A16)", 30, smp_c2d, mf * 0.05033, 25.2, 819.0);
                emitRooflineRow("GDN qkvz Cold (SIMT H8)", 30, smp_c2d_simt, mf * 0.05033, 25.2, 819.0);
                emitRooflineRow("GDN qkvz Cold (W8A8)", 30, smp_c2d_w8a8, mf * 0.05033, 25.2, 819.0);
            }

            // 2b) Cold GDN out (x30, 2048x4096) & Attn qkvi (x10, 9856x2048)
            var smp_out_c: RooflineSample = .{ .call_ms = 0, .enc_ms = 0, .cpu_pct = 0 };
            var smp_qkvi_c: RooflineSample = .{ .call_ms = 0, .enc_ms = 0, .cpu_pct = 0 };
            {
                const n_out: usize = 30;
                const oq = try alloc.alloc(mlx.mlx_array, n_out);
                const os = try alloc.alloc(mlx.mlx_array, n_out);
                defer {
                    freeSlice(oq);
                    alloc.free(oq);
                    freeSlice(os);
                    alloc.free(os);
                }
                for (0..n_out) |li| {
                    oq[li] = mlx.mlx_array_new();
                    os[li] = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_ones(&oq[li], &[_]c_int{ 2048, 4096 }, 2, .int8, s));
                    try mlx.check(mlx.mlx_ones(&os[li], &[_]c_int{ 16, 2048 }, 2, .float32, s));
                }
                const n_qkvi: usize = 10;
                const qq = try alloc.alloc(mlx.mlx_array, n_qkvi);
                const qs = try alloc.alloc(mlx.mlx_array, n_qkvi);
                defer {
                    freeSlice(qq);
                    alloc.free(qq);
                    freeSlice(qs);
                    alloc.free(qs);
                }
                for (0..n_qkvi) |li| {
                    qq[li] = mlx.mlx_array_new();
                    qs[li] = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_ones(&qq[li], &[_]c_int{ 9856, 2048 }, 2, .int8, s));
                    try mlx.check(mlx.mlx_ones(&qs[li], &[_]c_int{ 8, 9856 }, 2, .float32, s));
                }
                try evalAll(oq);
                try evalAll(os);
                try evalAll(qq);
                try evalAll(qs);

                var xr4 = try makeRandBf16(6448 + @as(u64, @intCast(m_val)), &[_]c_int{ m_val, 4096 }, 0.3, s);
                defer own.drop(&xr4);
                var xr2 = try makeRandBf16(6452 + @as(u64, @intCast(m_val)), &[_]c_int{ m_val, 2048 }, 0.3, s);
                defer own.drop(&xr2);
                var wo = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(xr4, oq[0], os[0], .bfloat16, 4, s);
                var wq = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(xr2, qq[0], qs[0], .bfloat16, 4, s);
                defer {
                    own.drop(&wo);
                    own.drop(&wq);
                }
                try evalAll(&[_]mlx.mlx_array{ wo, wq });

                var outs_o: [n_out]mlx.mlx_array = @splat(.{});
                defer freeSlice(&outs_o);
                var best_o: f64 = 1e9;
                for (0..cold_iters) |_| {
                    var clk = RooflineClock.begin();
                    for (0..n_out) |li| outs_o[li] = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(xr4, oq[li], os[li], .bfloat16, 4, s);
                    clk.markEncode();
                    try evalAll(&outs_o);
                    const smp = clk.finish(n_out);
                    if (smp.call_ms < best_o) {
                        best_o = smp.call_ms;
                        smp_out_c = smp;
                    }
                    freeSlice(&outs_o);
                }

                var outs_qk: [n_qkvi]mlx.mlx_array = @splat(.{});
                defer freeSlice(&outs_qk);
                var best_qk: f64 = 1e9;
                for (0..cold_iters) |_| {
                    var clk = RooflineClock.begin();
                    for (0..n_qkvi) |li| outs_qk[li] = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(xr2, qq[li], qs[li], .bfloat16, 4, s);
                    clk.markEncode();
                    try evalAll(&outs_qk);
                    const smp = clk.finish(n_qkvi);
                    if (smp.call_ms < best_qk) {
                        best_qk = smp.call_ms;
                        smp_qkvi_c = smp;
                    }
                    freeSlice(&outs_qk);
                }
                const mf: f64 = @floatFromInt(m_val);
                emitRooflineRow("GDN out Cold (SIMT H8)", 30, smp_out_c, mf * 0.01678, 8.42, 819.0);
                emitRooflineRow("Attn qkvi Cold (SIMT H8)", 10, smp_qkvi_c, mf * 0.04037, 20.22, 819.0);
            }

            // 3) Cold MoE-M8 (x40 distinct layers): isolated S1/S2 + full 5-dispatch mega-fusion
            var smp_m_s1: RooflineSample = .{ .call_ms = 0, .enc_ms = 0, .cpu_pct = 0 };
            var smp_m_s2: RooflineSample = .{ .call_ms = 0, .enc_ms = 0, .cpu_pct = 0 };
            var smp_m_mega: RooflineSample = .{ .call_ms = 0, .enc_ms = 0, .cpu_pct = 0 };
            {
                const n_moe: usize = 40;
                const tp_m: c_int = m_val * 8;
                const gq_a = try alloc.alloc(mlx.mlx_array, n_moe);
                const gm_a = try alloc.alloc(mlx.mlx_array, n_moe);
                const gs_a = try alloc.alloc(mlx.mlx_array, n_moe);
                const dq_a = try alloc.alloc(mlx.mlx_array, n_moe);
                const dm_a = try alloc.alloc(mlx.mlx_array, n_moe);
                const ds_a = try alloc.alloc(mlx.mlx_array, n_moe);
                const rtr_a = try alloc.alloc(mlx.mlx_array, n_moe);
                const seg_a = try alloc.alloc(mlx.mlx_array, n_moe);
                const sguq_a = try alloc.alloc(mlx.mlx_array, n_moe);
                const sgus_a = try alloc.alloc(mlx.mlx_array, n_moe);
                const sdnq_a = try alloc.alloc(mlx.mlx_array, n_moe);
                const sdns_a = try alloc.alloc(mlx.mlx_array, n_moe);
                defer {
                    freeSlice(gq_a);
                    alloc.free(gq_a);
                    freeSlice(gm_a);
                    alloc.free(gm_a);
                    freeSlice(gs_a);
                    alloc.free(gs_a);
                    freeSlice(dq_a);
                    alloc.free(dq_a);
                    freeSlice(dm_a);
                    alloc.free(dm_a);
                    freeSlice(ds_a);
                    alloc.free(ds_a);
                    freeSlice(rtr_a);
                    alloc.free(rtr_a);
                    freeSlice(seg_a);
                    alloc.free(seg_a);
                    freeSlice(sguq_a);
                    alloc.free(sguq_a);
                    freeSlice(sgus_a);
                    alloc.free(sgus_a);
                    freeSlice(sdnq_a);
                    alloc.free(sdnq_a);
                    freeSlice(sdns_a);
                    alloc.free(sdns_a);
                }
                for (0..n_moe) |li| {
                    gq_a[li] = mlx.mlx_array_new();
                    gm_a[li] = mlx.mlx_array_new();
                    gs_a[li] = mlx.mlx_array_new();
                    dq_a[li] = mlx.mlx_array_new();
                    dm_a[li] = mlx.mlx_array_new();
                    ds_a[li] = mlx.mlx_array_new();
                    rtr_a[li] = mlx.mlx_array_new();
                    seg_a[li] = mlx.mlx_array_new();
                    sguq_a[li] = mlx.mlx_array_new();
                    sgus_a[li] = mlx.mlx_array_new();
                    sdnq_a[li] = mlx.mlx_array_new();
                    sdns_a[li] = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_ones(&gq_a[li], &[_]c_int{ 64, 1024, 1024 }, 3, .uint8, s));
                    try mlx.check(mlx.mlx_ones(&gm_a[li], &[_]c_int{ 64, 1024, 128 }, 3, .uint8, s));
                    try mlx.check(mlx.mlx_ones(&gs_a[li], &[_]c_int{ 64, 1024, 8 }, 3, .float32, s));
                    try mlx.check(mlx.mlx_ones(&dq_a[li], &[_]c_int{ 64, 2048, 256 }, 3, .uint8, s));
                    try mlx.check(mlx.mlx_ones(&dm_a[li], &[_]c_int{ 64, 2048, 32 }, 3, .uint8, s));
                    try mlx.check(mlx.mlx_ones(&ds_a[li], &[_]c_int{ 64, 2048, 2 }, 3, .float32, s));
                    try mlx.check(mlx.mlx_ones(&rtr_a[li], &[_]c_int{ 2048, 64 }, 2, .bfloat16, s));
                    try mlx.check(mlx.mlx_ones(&seg_a[li], &[_]c_int{ 2048, 1 }, 2, .bfloat16, s));
                    try mlx.check(mlx.mlx_ones(&sguq_a[li], &[_]c_int{ 1024, 2048 }, 2, .int8, s));
                    try mlx.check(mlx.mlx_ones(&sgus_a[li], &[_]c_int{ 8, 1024 }, 2, .float32, s));
                    try mlx.check(mlx.mlx_ones(&sdnq_a[li], &[_]c_int{ 2048, 512 }, 2, .int8, s));
                    try mlx.check(mlx.mlx_ones(&sdns_a[li], &[_]c_int{ 2, 2048 }, 2, .float32, s));
                }
                try evalAll(gq_a);
                try evalAll(gm_a);
                try evalAll(gs_a);
                try evalAll(dq_a);
                try evalAll(dm_a);
                try evalAll(ds_a);
                try evalAll(rtr_a);
                try evalAll(seg_a);
                try evalAll(sguq_a);
                try evalAll(sgus_a);
                try evalAll(sdnq_a);
                try evalAll(sdns_a);

                var xm = try makeRandBf16(6460 + @as(u64, @intCast(m_val)), &[_]c_int{ m_val, 2048 }, 0.3, s);
                defer own.drop(&xm);
                var xr = try tnx.rotateHint8XWithDtype(xm, .bfloat16, s);
                defer own.drop(&xr);
                var arm = try makeRandBf16(6470 + @as(u64, @intCast(m_val)), &[_]c_int{ tp_m, 512 }, 0.2, s);
                defer own.drop(&arm);
                const ind_buf = try alloc.alloc(u32, @intCast(tp_m));
                defer alloc.free(ind_buf);
                for (0..@intCast(tp_m)) |ti| ind_buf[ti] = @intCast((ti * 7) % 64);
                var ind_arr = mlx.mlx_array_new_data(ind_buf.ptr, &[_]c_int{tp_m}, 1, .uint32);
                defer own.drop(&ind_arr);
                var sc_arr = try makeRandBf16(6480, &[_]c_int{ m_val, 8 }, 0.25, s);
                defer own.drop(&sc_arr);
                var empty_bias = mlx.mlx_array_new();
                defer own.drop(&empty_bias);
                var outs_m: [n_moe]mlx.mlx_array = @splat(.{});
                defer freeSlice(&outs_m);

                var w_s1 = try tnx.hint4l.moe.moeGemvHint4lB256(xr, gq_a[0], gm_a[0], gs_a[0], ind_arr, tp_m, 1024, 2048, 8, true, 16, .bfloat16, s);
                var w_s2 = try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSum(arm, dq_a[0], dm_a[0], ds_a[0], ind_arr, sc_arr, m_val, 2048, 512, 8, 16, .bfloat16, s);
                defer {
                    own.drop(&w_s1);
                    own.drop(&w_s2);
                }
                var wrrg = try tnx.hint8_moe_fused.moeRotRouterGate(xm, rtr_a[0], seg_a[0], .bfloat16, s);
                defer wrrg.deinit();
                var wrt = (try kit.blocks.moe.router_kernel.moeRouterTopK(s, wrrg.r_logits, empty_bias, 8, .softmax, true, 1.0, .bfloat16, 0, 0, null)).?;
                defer {
                    own.drop(&wrt.inds);
                    own.drop(&wrt.norm_scores);
                }
                var w_fidx = mlx.mlx_array_new();
                defer own.drop(&w_fidx);
                try mlx.check(mlx.mlx_reshape(&w_fidx, wrt.inds, &[_]c_int{tp_m}, 1, s));
                var w_u32 = mlx.mlx_array_new();
                defer own.drop(&w_u32);
                try mlx.check(mlx.mlx_astype(&w_u32, w_fidx, .uint32, s));
                var w_mg1 = try tnx.hint4l.moe.moeGemvHint4lB256WithShared(wrrg.x_rot, gq_a[0], gm_a[0], gs_a[0], w_u32, sguq_a[0], sgus_a[0], m_val, 1024, 2048, 8, 16, .bfloat16, s);
                defer own.drop(&w_mg1);
                var w_mg_a = try tnx.hint8_moe_fused.swigluRotHint8(w_mg1, .bfloat16, s);
                defer own.drop(&w_mg_a);
                var w_mg2 = try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSumInlineShared(w_mg_a, dq_a[0], dm_a[0], ds_a[0], w_u32, wrt.norm_scores, sdnq_a[0], sdns_a[0], wrrg.sg_logit, m_val, 2048, 512, 8, 16, .bfloat16, s);
                defer own.drop(&w_mg2);
                try evalAll(&[_]mlx.mlx_array{ w_s1, w_s2, w_mg2 });

                var best_s1: f64 = 1e9;
                for (0..cold_iters) |_| {
                    var clk = RooflineClock.begin();
                    for (0..n_moe) |li| outs_m[li] = try tnx.hint4l.moe.moeGemvHint4lB256(xr, gq_a[li], gm_a[li], gs_a[li], ind_arr, tp_m, 1024, 2048, 8, true, 16, .bfloat16, s);
                    clk.markEncode();
                    try evalAll(&outs_m);
                    const smp = clk.finish(n_moe);
                    if (smp.call_ms < best_s1) {
                        best_s1 = smp.call_ms;
                        smp_m_s1 = smp;
                    }
                    freeSlice(&outs_m);
                }

                var best_s2: f64 = 1e9;
                for (0..cold_iters) |_| {
                    var clk = RooflineClock.begin();
                    for (0..n_moe) |li| outs_m[li] = try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSum(arm, dq_a[li], dm_a[li], ds_a[li], ind_arr, sc_arr, m_val, 2048, 512, 8, 16, .bfloat16, s);
                    clk.markEncode();
                    try evalAll(&outs_m);
                    const smp = clk.finish(n_moe);
                    if (smp.call_ms < best_s2) {
                        best_s2 = smp.call_ms;
                        smp_m_s2 = smp;
                    }
                    freeSlice(&outs_m);
                }

                var best_mg: f64 = 1e9;
                for (0..cold_iters) |_| {
                    var clk = RooflineClock.begin();
                    for (0..n_moe) |li| {
                        var rrg = try tnx.hint8_moe_fused.moeRotRouterGate(xm, rtr_a[li], seg_a[li], .bfloat16, s);
                        defer rrg.deinit();
                        var rt_l = (try kit.blocks.moe.router_kernel.moeRouterTopK(s, rrg.r_logits, empty_bias, 8, .softmax, true, 1.0, .bfloat16, 0, 0, null)).?;
                        defer {
                            own.drop(&rt_l.inds);
                            own.drop(&rt_l.norm_scores);
                        }
                        var f_idx = mlx.mlx_array_new();
                        defer own.drop(&f_idx);
                        try mlx.check(mlx.mlx_reshape(&f_idx, rt_l.inds, &[_]c_int{tp_m}, 1, s));
                        var u_idx = mlx.mlx_array_new();
                        defer own.drop(&u_idx);
                        try mlx.check(mlx.mlx_astype(&u_idx, f_idx, .uint32, s));
                        var y1_m = try tnx.hint4l.moe.moeGemvHint4lB256WithShared(rrg.x_rot, gq_a[li], gm_a[li], gs_a[li], u_idx, sguq_a[li], sgus_a[li], m_val, 1024, 2048, 8, 16, .bfloat16, s);
                        defer own.drop(&y1_m);
                        var act_m = try tnx.hint8_moe_fused.swigluRotHint8(y1_m, .bfloat16, s);
                        defer own.drop(&act_m);
                        outs_m[li] = try tnx.hint4l.moe.moeGemvHint4lStage2WeightedSumInlineShared(act_m, dq_a[li], dm_a[li], ds_a[li], u_idx, rt_l.norm_scores, sdnq_a[li], sdns_a[li], rrg.sg_logit, m_val, 2048, 512, 8, 16, .bfloat16, s);
                    }
                    clk.markEncode();
                    try evalAll(&outs_m);
                    const smp = clk.finish(n_moe);
                    if (smp.call_ms < best_mg) {
                        best_mg = smp.call_ms;
                        smp_m_mega = smp;
                    }
                    freeSlice(&outs_m);
                }

                const mf: f64 = @floatFromInt(m_val);
                const s1_mb: f64 = if (m_val == 1) 9.44 else 28.3;
                const s2_mb: f64 = if (m_val == 1) 4.72 else 14.2;
                const mg_mb: f64 = (if (m_val == 1) @as(f64, 14.16) else @as(f64, 42.5)) + 3.41;
                emitRooflineRow("MoE-M8 S1 Cold", 40, smp_m_s1, mf * 0.03355, s1_mb, 819.0);
                emitRooflineRow("MoE-M8 S2 Cold", 40, smp_m_s2, mf * 0.01678, s2_mb, 819.0);
                emitRooflineRow("MoE 5-disp mega Cold", 40, smp_m_mega, mf * 0.05689, mg_mb, 819.0);
            }

            // 4) Cold LM Head greedyArgmaxHint8 (x1, 248320x2048, 517 MB, 2 alternating copies)
            var smp_lm_c: RooflineSample = .{ .call_ms = 0, .enc_ms = 0, .cpu_pct = 0 };
            {
                var lmq: [2]mlx.mlx_array = @splat(.{});
                var lms: [2]mlx.mlx_array = @splat(.{});
                defer {
                    freeSlice(&lmq);
                    freeSlice(&lms);
                }
                for (0..2) |lj| {
                    lmq[lj] = mlx.mlx_array_new();
                    lms[lj] = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_ones(&lmq[lj], &[_]c_int{ 248320, 2048 }, 2, .int8, s));
                    try mlx.check(mlx.mlx_ones(&lms[lj], &[_]c_int{ 8, 248320 }, 2, .float32, s));
                }
                try evalAll(&lmq);
                try evalAll(&lms);
                var xm_lm = try makeRandBf16(6490 + @as(u64, @intCast(m_val)), &[_]c_int{ m_val, 2048 }, 0.3, s);
                defer own.drop(&xm_lm);
                var lm_w = try tnx.hint8_decode.gemvHint8BlockArgmax(xm_lm, lmq[0], lms[0], .bfloat16, 248320, 0.0, null, 1, s);
                defer own.drop(&lm_w);
                try evalSync(lm_w);

                var best_lm: f64 = 1e9;
                for (0..cold_iters) |lj| {
                    var clk = RooflineClock.begin();
                    var y_lm = try tnx.hint8_decode.gemvHint8BlockArgmax(xm_lm, lmq[lj & 1], lms[lj & 1], .bfloat16, 248320, 0.0, null, 1, s);
                    defer own.drop(&y_lm);
                    clk.markEncode();
                    try evalSync(y_lm);
                    const smp = clk.finish(1);
                    if (smp.call_ms < best_lm) {
                        best_lm = smp.call_ms;
                        smp_lm_c = smp;
                    }
                }
                const mf: f64 = @floatFromInt(m_val);
                emitRooflineRow("LM Head argmax Cold", 1, smp_lm_c, mf * 1.017, 516.5, 819.0);
            }

            const dec_sum_ms = (smp_hc_l1.call_ms + smp_hc_l2.call_ms) * 80.0 + smp_c2d_simt.call_ms * 30.0 +
                smp_out_c.call_ms * 30.0 + smp_qkvi_c.call_ms * 10.0 + smp_m_mega.call_ms * 40.0 + smp_lm_c.call_ms;
            const dec_mb_sub: f64 = 340.0 + 756.0 + 252.6 + 202.2 + 516.5 + (if (m_val == 1) @as(f64, 703.0) else @as(f64, 1836.0));
            const mf: f64 = @floatFromInt(m_val);
            const dec_gf_sub: f64 = mf * (80.0 * 0.00845 + 30.0 * 0.05033 + 30.0 * 0.01678 + 10.0 * 0.04037 + 40.0 * 0.05689 + 1.017);
            std.debug.print(
                "| **PHASE 2 LINEARS+HC+MOE+LM** | 40 | {d:.3} | {d:.2} | - | - | {d:.2} | - | {d:.1} | {d:.1}% | {d:.2} | M={d} Cold |\n",
                .{
                    dec_sum_ms,                                dec_sum_ms,
                    dec_gf_sub / dec_sum_ms,                   dec_mb_sub / dec_sum_ms,
                    100.0 * (dec_mb_sub / dec_sum_ms) / 819.0, (dec_gf_sub * 1000.0) / dec_mb_sub,
                    m_val,
                },
            );
        }
    }
}

test "gpu-q4h8: dense NAX tile race on Qwen4 shapes (QWEN4_NAX_RACE)" {
    if (std.c.getenv("QWEN4_NAX_RACE") == null) return error.SkipZigTest;
    if (!tnx.nax()) return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    const RaceCand = struct { label: []const u8, cfg: tnx.Config };

    // Randomized parity check: verify every MODE 4 tile geometry matches MODE 2 (cos > 0.99999, max_abs < 1e-2).
    {
        const p_m: c_int = 317;
        const p_n: c_int = 320;
        const p_k: c_int = 4608;
        const p_nb = @divExact(p_k, 256);
        const p_fmt = tnx.hint8Format(@intCast(p_k)).?;
        var rk_x = mlx.mlx_array_new();
        defer own.drop(&rk_x);
        var rk_w = mlx.mlx_array_new();
        defer own.drop(&rk_w);
        var rk_xs = mlx.mlx_array_new();
        defer own.drop(&rk_xs);
        var rk_ws = mlx.mlx_array_new();
        defer own.drop(&rk_ws);
        defer {
            own.drop(&rk_x);
            own.drop(&rk_w);
            own.drop(&rk_xs);
            own.drop(&rk_ws);
        }
        try mlx.check(mlx.mlx_random_key(&rk_x, 0x67D1));
        try mlx.check(mlx.mlx_random_key(&rk_w, 0x67D2));
        try mlx.check(mlx.mlx_random_key(&rk_xs, 0x67D3));
        try mlx.check(mlx.mlx_random_key(&rk_ws, 0x67D4));
        var lo_q = mlx.mlx_array_new_int(-127);
        defer own.drop(&lo_q);
        var hi_q = mlx.mlx_array_new_int(127);
        defer own.drop(&hi_q);
        var lo_s = mlx.mlx_array_new_float(0.0005);
        defer own.drop(&lo_s);
        var hi_s = mlx.mlx_array_new_float(0.002);
        defer own.drop(&hi_s);
        defer {
            own.drop(&lo_q);
            own.drop(&hi_q);
            own.drop(&lo_s);
            own.drop(&hi_s);
        }
        var pxq = mlx.mlx_array_new();
        defer own.drop(&pxq);
        var pwq = mlx.mlx_array_new();
        defer own.drop(&pwq);
        var pxs = mlx.mlx_array_new();
        defer own.drop(&pxs);
        var pws = mlx.mlx_array_new();
        defer own.drop(&pws);
        defer {
            own.drop(&pxq);
            own.drop(&pwq);
            own.drop(&pxs);
            own.drop(&pws);
        }
        try mlx.check(mlx.mlx_random_randint(&pxq, lo_q, hi_q, &[_]c_int{ p_m, p_k }, 2, .int8, rk_x, s));
        try mlx.check(mlx.mlx_random_randint(&pwq, lo_q, hi_q, &[_]c_int{ p_n, p_k }, 2, .int8, rk_w, s));
        try mlx.check(mlx.mlx_random_uniform(&pxs, lo_s, hi_s, &[_]c_int{ p_nb, p_m }, 2, .float32, rk_xs, s));
        try mlx.check(mlx.mlx_random_uniform(&pws, lo_s, hi_s, &[_]c_int{ p_nb, p_n }, 2, .float32, rk_ws, s));
        try evalAll(&[_]mlx.mlx_array{ pxq, pwq, pxs, pws });

        const ref_cfg = tnx.tune.withFormat(.{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false }, p_fmt).?;
        var y_ref = try tnx.gemmI8Block(pxq, pwq, pxs, pws, ref_cfg, .bfloat16, s);
        defer own.drop(&y_ref);
        const ref_f = try readF32(y_ref, s);
        defer std.heap.c_allocator.free(ref_f);

        const m4_parity_cands = [_]RaceCand{
            .{ .label = "m4_128x64_8", .cfg = .{ .mode = 4, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
            .{ .label = "m4_64x128_8", .cfg = .{ .mode = 4, .bm = 64, .bn = 128, .nsg = 8, .swz = 3, .two = false } },
            .{ .label = "m4_128x128_16", .cfg = .{ .mode = 4, .bm = 128, .bn = 128, .nsg = 16, .swz = 3, .two = false } },
            .{ .label = "m4_128x128_8", .cfg = .{ .mode = 4, .bm = 128, .bn = 128, .nsg = 8, .swz = 3, .two = false } },
            .{ .label = "m4_256x64_8", .cfg = .{ .mode = 4, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
            .{ .label = "m4_64x64_4", .cfg = .{ .mode = 4, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false } },
            .{ .label = "m4_64x128_4", .cfg = .{ .mode = 4, .bm = 64, .bn = 128, .nsg = 4, .swz = 3, .two = false } },
            .{ .label = "m4_128x64_4", .cfg = .{ .mode = 4, .bm = 128, .bn = 64, .nsg = 4, .swz = 3, .two = false } },
            .{ .label = "m4_256x128_16", .cfg = .{ .mode = 4, .bm = 256, .bn = 128, .nsg = 16, .swz = 3, .two = false } },
            .{ .label = "m4_256x64_16", .cfg = .{ .mode = 4, .bm = 256, .bn = 64, .nsg = 16, .swz = 3, .two = false } },
            .{ .label = "m4_128x64_8_sp2", .cfg = .{ .mode = 4, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false, .split = 2 } },
        };
        std.debug.print("\n=== MODE 4 parity check vs MODE 2 (M={d}, N={d}, K={d}) ===\n", .{ p_m, p_n, p_k });
        for (m4_parity_cands) |pc| {
            const pcfg = tnx.tune.withFormat(pc.cfg, p_fmt).?;
            var y_got = try tnx.gemmI8Block(pxq, pwq, pxs, pws, pcfg, .bfloat16, s);
            defer own.drop(&y_got);
            const got_f = try readF32(y_got, s);
            defer std.heap.c_allocator.free(got_f);
            const cos_v = cosine(got_f, ref_f);
            const mad_v = maxAbsDiff(got_f, ref_f);
            std.debug.print("  parity {s}: cos={d:.7} max_abs={e:.3}\n", .{ pc.label, cos_v, mad_v });
            try testing.expect(cos_v > 0.99999);
            try testing.expect(mad_v < 1e-2);
        }
    }

    const RaceShape = struct { name: []const u8, n: c_int, k: c_int, layers: usize };
    const shapes = [_]RaceShape{
        .{ .name = "gdn_qkvz", .n = 12288, .k = 2048, .layers = 30 },
        .{ .name = "attn_qkvi", .n = 9856, .k = 2048, .layers = 10 },
        .{ .name = "out_oproj", .n = 2048, .k = 4096, .layers = 40 },
        .{ .name = "shared_gu", .n = 1024, .k = 2048, .layers = 40 },
        .{ .name = "shared_dn", .n = 2048, .k = 512, .layers = 40 },
        .{ .name = "ple_jkv", .n = 10240, .k = 1024, .layers = 1 },
    };
    const cands = [_]RaceCand{
        // Existing MODE 2 / MODE 3 baselines
        .{ .label = "m2_128x128_16_s3_f", .cfg = .{ .mode = 2, .bm = 128, .bn = 128, .nsg = 16, .swz = 3, .two = false } },
        .{ .label = "m2_128x128_16_s3_t", .cfg = .{ .mode = 2, .bm = 128, .bn = 128, .nsg = 16, .swz = 3, .two = true } },
        .{ .label = "m2_128x128_8_s3_f", .cfg = .{ .mode = 2, .bm = 128, .bn = 128, .nsg = 8, .swz = 3, .two = false } },
        .{ .label = "m2_128x128_8_s3_t", .cfg = .{ .mode = 2, .bm = 128, .bn = 128, .nsg = 8, .swz = 3, .two = true } },
        .{ .label = "m2_128x64_8_s3_f", .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
        .{ .label = "m2_128x64_8_s3_t", .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = true } },
        .{ .label = "m2_128x64_8_s3_sp2", .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false, .split = 2 } },
        .{ .label = "m2_128x128_16_s0_f", .cfg = .{ .mode = 2, .bm = 128, .bn = 128, .nsg = 16, .swz = 0, .two = false } },
        .{ .label = "m2_128x128_16_s4_t", .cfg = .{ .mode = 2, .bm = 128, .bn = 128, .nsg = 16, .swz = 4, .two = true } },
        .{ .label = "m2_256x64_8_s3_f", .cfg = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
        .{ .label = "m2_256x64_8_s3_t", .cfg = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = true } },
        .{ .label = "m2_256x64_16_s3_f", .cfg = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 16, .swz = 3, .two = false } },
        .{ .label = "m2_256x64_16_s3_t", .cfg = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 16, .swz = 3, .two = true } },
        .{ .label = "m2_64x128_8_s3_f", .cfg = .{ .mode = 2, .bm = 64, .bn = 128, .nsg = 8, .swz = 3, .two = false } },
        .{ .label = "m3_fold_64x128_s", .cfg = .{ .mode = 3, .bm = 64, .bn = 128, .nsg = 8, .swz = 0, .two = false } },
        // Additional large-M MODE 2 candidates
        .{ .label = "m2_64x64_4_s3_f", .cfg = .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false } },
        .{ .label = "m2_64x64_4_s3_t", .cfg = .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = true } },
        .{ .label = "m2_64x128_4_s3_f", .cfg = .{ .mode = 2, .bm = 64, .bn = 128, .nsg = 4, .swz = 3, .two = false } },
        .{ .label = "m2_128x64_8_s2_f", .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 2, .two = false } },
        .{ .label = "m2_128x64_8_s4_f", .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 4, .two = false } },
        .{ .label = "m2_256x128_16_s0_f", .cfg = .{ .mode = 2, .bm = 256, .bn = 128, .nsg = 16, .swz = 0, .two = false } },
        .{ .label = "m2_256x128_16_s3_f", .cfg = .{ .mode = 2, .bm = 256, .bn = 128, .nsg = 16, .swz = 3, .two = false } },
        .{ .label = "m2_256x128_16_s3_t", .cfg = .{ .mode = 2, .bm = 256, .bn = 128, .nsg = 16, .swz = 3, .two = true } },
        .{ .label = "m2_256x128_16_s4_f", .cfg = .{ .mode = 2, .bm = 256, .bn = 128, .nsg = 16, .swz = 4, .two = false } },
        .{ .label = "m2_128x128_16_s4_f", .cfg = .{ .mode = 2, .bm = 128, .bn = 128, .nsg = 16, .swz = 4, .two = false } },
        .{ .label = "m2_64x128_8_s3_sp2", .cfg = .{ .mode = 2, .bm = 64, .bn = 128, .nsg = 8, .swz = 3, .two = false, .split = 2 } },
        // New MODE 4 (execution_simdgroup per-SG block-fold) candidates
        .{ .label = "m4_128x64_8_s3_f", .cfg = .{ .mode = 4, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
        .{ .label = "m4_128x64_8_s3_t", .cfg = .{ .mode = 4, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = true } },
        .{ .label = "m4_64x128_8_s3_f", .cfg = .{ .mode = 4, .bm = 64, .bn = 128, .nsg = 8, .swz = 3, .two = false } },
        .{ .label = "m4_64x128_8_s3_t", .cfg = .{ .mode = 4, .bm = 64, .bn = 128, .nsg = 8, .swz = 3, .two = true } },
        .{ .label = "m4_128x128_16_s3_f", .cfg = .{ .mode = 4, .bm = 128, .bn = 128, .nsg = 16, .swz = 3, .two = false } },
        .{ .label = "m4_128x128_16_s3_t", .cfg = .{ .mode = 4, .bm = 128, .bn = 128, .nsg = 16, .swz = 3, .two = true } },
        .{ .label = "m4_128x128_16_s4_f", .cfg = .{ .mode = 4, .bm = 128, .bn = 128, .nsg = 16, .swz = 4, .two = false } },
        .{ .label = "m4_128x128_8_s3_f", .cfg = .{ .mode = 4, .bm = 128, .bn = 128, .nsg = 8, .swz = 3, .two = false } },
        .{ .label = "m4_64x64_4_s3_f", .cfg = .{ .mode = 4, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false } },
        .{ .label = "m4_64x64_4_s3_t", .cfg = .{ .mode = 4, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = true } },
        .{ .label = "m4_64x128_4_s3_f", .cfg = .{ .mode = 4, .bm = 64, .bn = 128, .nsg = 4, .swz = 3, .two = false } },
        .{ .label = "m4_128x64_4_s3_f", .cfg = .{ .mode = 4, .bm = 128, .bn = 64, .nsg = 4, .swz = 3, .two = false } },
        .{ .label = "m4_256x64_8_s3_f", .cfg = .{ .mode = 4, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
        .{ .label = "m4_256x128_16_s3_f", .cfg = .{ .mode = 4, .bm = 256, .bn = 128, .nsg = 16, .swz = 3, .two = false } },
        .{ .label = "m4_128x64_8_s4_f", .cfg = .{ .mode = 4, .bm = 128, .bn = 64, .nsg = 8, .swz = 4, .two = false } },
        .{ .label = "m4_128x64_8_s3_sp2", .cfg = .{ .mode = 4, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false, .split = 2 } },
    };

    const m_dim: c_int = if (std.c.getenv("QWEN4_NAX_RACE_M")) |mv| blk_m: {
        const ms = std.mem.trim(u8, std.mem.span(mv), " \t\r\n");
        break :blk_m std.fmt.parseInt(c_int, ms, 10) catch 8192;
    } else 8192;
    const iters: usize = 6;
    const nax_peak: f64 = 236.0;
    var tot_saved_ms: f64 = 0.0;
    std.debug.print("\n=== QWEN4_NAX_RACE M={d} (warm buffer pool, best of 6, peak=236.0 TFLOP/s) ===\n", .{m_dim});
    for (shapes) |sh| {
        const nb = @divExact(sh.k, 256);
        var xq = mlx.mlx_array_new();
        defer own.drop(&xq);
        var wq = mlx.mlx_array_new();
        defer own.drop(&wq);
        var xs = mlx.mlx_array_new();
        defer own.drop(&xs);
        var ws = mlx.mlx_array_new();
        defer own.drop(&ws);
        var xs_rf = mlx.mlx_array_new();
        defer own.drop(&xs_rf);
        var ws_rf = mlx.mlx_array_new();
        defer own.drop(&ws_rf);
        defer {
            own.drop(&xq);
            own.drop(&wq);
            own.drop(&xs);
            own.drop(&ws);
            own.drop(&xs_rf);
            own.drop(&ws_rf);
        }
        try mlx.check(mlx.mlx_ones(&xq, &[_]c_int{ m_dim, sh.k }, 2, .int8, s));
        try mlx.check(mlx.mlx_ones(&wq, &[_]c_int{ sh.n, sh.k }, 2, .int8, s));
        try mlx.check(mlx.mlx_ones(&xs, &[_]c_int{ nb, m_dim }, 2, .float32, s));
        try mlx.check(mlx.mlx_ones(&ws, &[_]c_int{ nb, sh.n }, 2, .float32, s));
        try mlx.check(mlx.mlx_ones(&xs_rf, &[_]c_int{m_dim}, 1, .float32, s));
        try mlx.check(mlx.mlx_ones(&ws_rf, &[_]c_int{sh.n}, 1, .float32, s));
        try evalAll(&[_]mlx.mlx_array{ xq, wq, xs, ws, xs_rf, ws_rf });

        const gflops: f64 = 2.0 * @as(f64, @floatFromInt(m_dim)) * @as(f64, @floatFromInt(sh.n)) * @as(f64, @floatFromInt(sh.k)) / 1e9;
        const fmt = tnx.hint8Format(@intCast(sh.k)).?;

        const cur_cfg = tnx.blockConfigFor(fmt, m_dim, sh.n, sh.k).?;
        var cur_ms: f64 = 1e9;
        {
            var cur_warm: [iters]mlx.mlx_array = @splat(.{});
            for (0..iters) |wi| cur_warm[wi] = try tnx.gemmI8Block(xq, wq, xs, ws, cur_cfg, .bfloat16, s);
            try evalAll(&cur_warm);
            for (0..iters) |wi| own.drop(&cur_warm[wi]);
            for (0..iters) |_| {
                var clk = RooflineClock.begin();
                var yy = try tnx.gemmI8Block(xq, wq, xs, ws, cur_cfg, .bfloat16, s);
                defer own.drop(&yy);
                clk.markEncode();
                try evalSync(yy);
                const smp = clk.finish(1);
                if (smp.call_ms < cur_ms) cur_ms = smp.call_ms;
            }
        }
        const cur_tops = gflops / cur_ms;

        var best_tops: f64 = 0.0;
        var best_ms: f64 = 1e9;
        var best_label: []const u8 = "";
        for (cands) |cand| {
            const cfg = tnx.tune.withFormat(cand.cfg, fmt) orelse continue;
            var warm_outs: [iters]mlx.mlx_array = @splat(.{});
            for (0..iters) |wi| warm_outs[wi] = try tnx.gemmI8Block(xq, wq, xs, ws, cfg, .bfloat16, s);
            try evalAll(&warm_outs);
            for (0..iters) |wi| own.drop(&warm_outs[wi]);

            var c_ms: f64 = 1e9;
            for (0..iters) |_| {
                var clk = RooflineClock.begin();
                var yy = try tnx.gemmI8Block(xq, wq, xs, ws, cfg, .bfloat16, s);
                defer own.drop(&yy);
                clk.markEncode();
                try evalSync(yy);
                const smp = clk.finish(1);
                if (smp.call_ms < c_ms) c_ms = smp.call_ms;
            }
            const tops = gflops / c_ms;
            if (tops > best_tops) {
                best_tops = tops;
                best_ms = c_ms;
                best_label = cand.label;
            }
            std.debug.print("  race {s} ({d}x{d}) {s}: {d:.3} ms ({d:.2} TFLOP/s, {d:.1}% NAX)\n", .{ sh.name, sh.n, sh.k, cand.label, c_ms, tops, tops / nax_peak * 100.0 });
        }
        // Fold-free mode=0 ceiling check (256x128 nsg=16 swz=0)
        const ff_cfg = tnx.Config{ .mode = 0, .bm = 256, .bn = 128, .nsg = 16, .swz = 0, .two = false };
        var ff_warm: [iters]mlx.mlx_array = @splat(.{});
        for (0..iters) |wi| ff_warm[wi] = try tnx.gemmWith(.int8, ff_cfg, xq, wq, xs_rf, ws_rf, .bfloat16, s);
        try evalAll(&ff_warm);
        for (0..iters) |wi| own.drop(&ff_warm[wi]);
        var ff_ms: f64 = 1e9;
        for (0..iters) |_| {
            var clk = RooflineClock.begin();
            var yf = try tnx.gemmWith(.int8, ff_cfg, xq, wq, xs_rf, ws_rf, .bfloat16, s);
            defer own.drop(&yf);
            clk.markEncode();
            try evalSync(yf);
            const smp = clk.finish(1);
            if (smp.call_ms < ff_ms) ff_ms = smp.call_ms;
        }
        const ff_tops = gflops / ff_ms;
        const delta_ms = (cur_ms - best_ms) * @as(f64, @floatFromInt(sh.layers));
        if (delta_ms > 0) tot_saved_ms += delta_ms;
        std.debug.print("  CURRENT {s} (x{d}): m{d}_{d}x{d}_{d}_s{d}_{s} sp{d}: {d:.3} ms ({d:.2} TF, {d:.1}%) | CEIL m0_256x128: {d:.3} ms ({d:.2} TF) | WINNER {s}: {d:.3} ms ({d:.2} TF, {d:.1}%) | model_save={d:.2} ms\n", .{
            sh.name, sh.layers, cur_cfg.mode, cur_cfg.bm, cur_cfg.bn, cur_cfg.nsg, cur_cfg.swz, if (cur_cfg.two) "t" else "f", cur_cfg.split, cur_ms, cur_tops, cur_tops / nax_peak * 100.0, ff_ms, ff_tops, best_label, best_ms, best_tops, best_tops / nax_peak * 100.0, delta_ms,
        });
    }
    std.debug.print("  TOTAL dense tile savings at M={d}: {d:.2} ms\n", .{ m_dim, tot_saved_ms });
}

test "gpu-q4h8: S=17724 prefill & decode sub-op forensics (QWEN4_PROF_17K)" {
    if (std.c.getenv("QWEN4_PROF_17K") == null) return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;
    const c: cfg_mod.Config = .{};
    const m: c_int = 17724;
    const iters: usize = 3;

    // ── 1. ATTN / QSA SUB-OPS AT S=17724 (kv=17724, nb=4431, topk=512) ──
    {
        const kv: c_int = m;
        const nb: c_int = @divTrunc(kv, 4); // 4431
        const hq: c_int = 16;
        const hkv: c_int = 2;
        const hd: c_int = 256;
        const a_scale: f32 = 1.0 / @sqrt(256.0);
        const fmt_2k = tnx.hint8Format(2048).?;
        const fmt_4k = tnx.hint8Format(4096).?;

        var w_qkvi = try makeHint8Linear(7101, 9856, 2048, s);
        defer w_qkvi.deinit();
        var w_oproj = try makeHint8Linear(7102, 2048, 4096, s);
        defer w_oproj.deinit();
        var x_2k = try makeRandBf16(7103, &[_]c_int{ m, 2048 }, 0.25, s);
        defer own.drop(&x_2k);
        var qx_2k = try tnx.quantizeI8(x_2k, fmt_2k, .x, s);
        defer qx_2k.deinit();
        const cfg_qkvi = tnx.blockConfigFor(fmt_2k, m, 9856, 2048).?;
        const cfg_oproj = tnx.blockConfigFor(fmt_4k, m, 2048, 4096).?;

        var q_proj = try makeRandBf16(7104, &[_]c_int{ 1, m, hq * hd * 2 }, 0.25, s);
        defer own.drop(&q_proj);
        var k_proj = try makeRandBf16(7105, &[_]c_int{ 1, m, hkv * hd }, 0.25, s);
        defer own.drop(&k_proj);
        var v_proj = try makeRandBf16(7106, &[_]c_int{ 1, m, hkv * hd }, 0.25, s);
        defer own.drop(&v_proj);
        var qk_idx = try makeRandBf16(7107, &[_]c_int{ 1, m, 512 }, 0.25, s);
        defer own.drop(&qk_idx);
        var idx_qn = try makeRandBf16(7108, &[_]c_int{128}, 0.5, s);
        defer own.drop(&idx_qn);
        var q_nw = try makeRandBf16(7109, &[_]c_int{256}, 0.5, s);
        defer own.drop(&q_nw);
        var k_nw = try makeRandBf16(7110, &[_]c_int{256}, 0.5, s);
        defer own.drop(&k_nw);
        var pooled = try makeRandBf16(7111, &[_]c_int{ 1, nb, 128 }, 0.2, s);
        defer own.drop(&pooled);
        try evalAll(&[_]mlx.mlx_array{ qx_2k.q, qx_2k.s, q_proj, k_proj, v_proj, qk_idx, idx_qn, q_nw, k_nw, pooled });

        std.debug.print("\n=== QWEN4_PROF_17K: 1. ATTN / QSA SUB-OPS (S=17724, kv=17724, nb=4431) ===\n", .{});

        // qkvi
        {
            var cold_ms: f64 = 0;
            {
                var clk = RooflineClock.begin();
                var y = try tnx.gemmI8Block(qx_2k.q, w_qkvi.hint8.q, qx_2k.s, w_qkvi.hint8.s, cfg_qkvi, .bfloat16, s);
                defer own.drop(&y);
                clk.markEncode();
                try evalSync(y);
                cold_ms = clk.finish(1).call_ms;
            }
            var best_ms: f64 = 1e9;
            for (0..iters) |_| {
                var clk = RooflineClock.begin();
                var y = try tnx.gemmI8Block(qx_2k.q, w_qkvi.hint8.q, qx_2k.s, w_qkvi.hint8.s, cfg_qkvi, .bfloat16, s);
                defer own.drop(&y);
                clk.markEncode();
                try evalSync(y);
                const smp = clk.finish(1);
                if (smp.call_ms < best_ms) best_ms = smp.call_ms;
            }
            std.debug.print("  attn_qkvi (9856x2048): cold={d:.3}ms warm={d:.3}ms x10={d:.2}ms\n", .{ cold_ms, best_ms, best_ms * 10.0 });
        }

        // K19
        var q_idx_ref: mlx.mlx_array = .{};
        defer if (q_idx_ref.ctx != null) {
            own.drop(&q_idx_ref);
        };
        {
            var cold_ms: f64 = 0;
            {
                var clk = RooflineClock.begin();
                q_idx_ref = try tnx.qsa.qsaPrepIdxQOffset(qk_idx, idx_qn, 0, m, 64, c.rope_theta, c.rms_norm_eps, s);
                clk.markEncode();
                try evalSync(q_idx_ref);
                cold_ms = clk.finish(1).call_ms;
            }
            var best_ms: f64 = 1e9;
            for (0..iters) |_| {
                var clk = RooflineClock.begin();
                var qi = try tnx.qsa.qsaPrepIdxQOffset(qk_idx, idx_qn, 0, m, 64, c.rope_theta, c.rms_norm_eps, s);
                defer own.drop(&qi);
                clk.markEncode();
                try evalSync(qi);
                const smp = clk.finish(1);
                if (smp.call_ms < best_ms) best_ms = smp.call_ms;
            }
            std.debug.print("  attn_K19  (PrepIdxQ) : cold={d:.3}ms warm={d:.3}ms x10={d:.2}ms\n", .{ cold_ms, best_ms, best_ms * 10.0 });
        }

        // K12
        var sc_ref: mlx.mlx_array = .{};
        defer if (sc_ref.ctx != null) {
            own.drop(&sc_ref);
        };
        {
            var cold_ms: f64 = 0;
            {
                var clk = RooflineClock.begin();
                sc_ref = try tnx.qsa.qsaScoreFusedI8Causal(q_idx_ref, pooled, 0, 4, .float16, s);
                clk.markEncode();
                try evalSync(sc_ref);
                cold_ms = clk.finish(1).call_ms;
            }
            var best_ms: f64 = 1e9;
            for (0..iters) |_| {
                var clk = RooflineClock.begin();
                var sc = try tnx.qsa.qsaScoreFusedI8Causal(q_idx_ref, pooled, 0, 4, .float16, s);
                defer own.drop(&sc);
                clk.markEncode();
                try evalSync(sc);
                const smp = clk.finish(1);
                if (smp.call_ms < best_ms) best_ms = smp.call_ms;
            }
            std.debug.print("  attn_K12  (ScoreI8)  : cold={d:.3}ms warm={d:.3}ms x10={d:.2}ms\n", .{ cold_ms, best_ms, best_ms * 10.0 });
        }

        // K2
        var blk_ref: mlx.mlx_array = .{};
        defer if (blk_ref.ctx != null) {
            own.drop(&blk_ref);
        };
        {
            var cold_ms: f64 = 0;
            {
                var clk = RooflineClock.begin();
                blk_ref = try tnx.qsa.qsaSelectTopBlocks(sc_ref, 0, m, nb, 4, 512, s);
                clk.markEncode();
                try evalSync(blk_ref);
                cold_ms = clk.finish(1).call_ms;
            }
            var best_ms: f64 = 1e9;
            for (0..iters) |_| {
                var clk = RooflineClock.begin();
                var bl = try tnx.qsa.qsaSelectTopBlocks(sc_ref, 0, m, nb, 4, 512, s);
                defer own.drop(&bl);
                clk.markEncode();
                try evalSync(bl);
                const smp = clk.finish(1);
                if (smp.call_ms < best_ms) best_ms = smp.call_ms;
            }
            std.debug.print("  attn_K2   (Select)   : cold={d:.3}ms warm={d:.3}ms x10={d:.2}ms\n", .{ cold_ms, best_ms, best_ms * 10.0 });
        }

        // Chunked K12+K2 (2048 & 4096) vs full K12+K2 parity & speed at S=17724
        {
            var blk_c = mlx.mlx_array_new();
            defer own.drop(&blk_c);
            try mlx.check(mlx.mlx_contiguous(&blk_c, blk_ref, false, s));
            try evalSync(blk_c);
            const n_el = mlx.mlx_array_size(blk_c);
            const ref_ptr = mlx.mlx_array_data_int32(blk_c) orelse return error.Unreadable;
            const st4_q = [_]c_int{ 1, 1, 1, 1 };
            const st3_p = [_]c_int{ 1, 1, 1 };
            const kb_c: c_int = @min(nb, 512);
            for ([_]c_int{ 2048, 4096 }) |ch| {
                var best_ch_ms: f64 = 1e9;
                var cat_ref: mlx.mlx_array = .{};
                defer if (cat_ref.ctx != null) {
                    own.drop(&cat_ref);
                };
                for (0..iters + 1) |ri| {
                    var clk = RooflineClock.begin();
                    var parts_c: [16]mlx.mlx_array = @splat(.{});
                    var np: usize = 0;
                    defer for (parts_c[0..np]) |*pa| {
                        if (pa.ctx != null) own.drop(pa);
                    };
                    var t0: c_int = 0;
                    while (t0 < m and np < parts_c.len) {
                        const t1: c_int = @min(m, t0 + ch);
                        const s_len: c_int = t1 - t0;
                        const nb_t: c_int = @min(nb, @max(kb_c, @divTrunc(t1, 4)));
                        var q_sl = mlx.mlx_array_new();
                        defer own.drop(&q_sl);
                        try mlx.check(mlx.mlx_slice(&q_sl, q_idx_ref, &[_]c_int{ 0, 0, t0, 0 }, 4, &[_]c_int{ 1, 4, t1, 128 }, 4, &st4_q, 4, s));
                        var q_sl_c = mlx.mlx_array_new();
                        defer own.drop(&q_sl_c);
                        try mlx.check(mlx.mlx_contiguous(&q_sl_c, q_sl, false, s));
                        var p_sl: mlx.mlx_array = if (nb_t < nb) blk_ps: {
                            var psl = mlx.mlx_array_new();
                            defer own.drop(&psl);
                            try mlx.check(mlx.mlx_slice(&psl, pooled, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, nb_t, 128 }, 3, &st3_p, 3, s));
                            break :blk_ps own.take(&psl).unwrap();
                        } else blk_ps2: {
                            var pc = mlx.mlx_array_new();
                            defer own.drop(&pc);
                            try mlx.check(mlx.mlx_contiguous(&pc, pooled, false, s));
                            break :blk_ps2 own.take(&pc).unwrap();
                        };
                        defer own.drop(&p_sl);
                        var p_sl_c = mlx.mlx_array_new();
                        defer own.drop(&p_sl_c);
                        try mlx.check(mlx.mlx_contiguous(&p_sl_c, p_sl, false, s));
                        var sc_s = try tnx.qsa.qsaScoreFusedI8Causal(q_sl_c, p_sl_c, t0, 4, .float16, s);
                        defer own.drop(&sc_s);
                        parts_c[np] = try tnx.qsa.qsaSelectTopBlocks(sc_s, t0, s_len, nb_t, 4, 512, s);
                        np += 1;
                        t0 = t1;
                    }
                    const pvec = mlx.mlx_vector_array_new_data(&parts_c, np);
                    defer _ = mlx.mlx_vector_array_free(pvec);
                    var cat = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_concatenate_axis(&cat, pvec, 1, s));
                    clk.markEncode();
                    try evalSync(cat);
                    const smp = clk.finish(1);
                    if (ri == 0) {
                        cat_ref = cat;
                    } else {
                        if (smp.call_ms < best_ch_ms) best_ch_ms = smp.call_ms;
                        own.drop(&cat);
                    }
                }
                var cat_c = mlx.mlx_array_new();
                defer own.drop(&cat_c);
                try mlx.check(mlx.mlx_contiguous(&cat_c, cat_ref, false, s));
                try evalSync(cat_c);
                const got_ptr = mlx.mlx_array_data_int32(cat_c) orelse return error.Unreadable;
                var mismatches: usize = 0;
                for (ref_ptr[0..n_el], got_ptr[0..n_el]) |rv, gv| {
                    if (rv != gv) mismatches += 1;
                }
                std.debug.print("  attn_K12+K2_chunk{d}: warm={d:.3}ms x10={d:.2}ms mismatches={d}\n", .{ ch, best_ch_ms, best_ch_ms * 10.0, mismatches });
                try testing.expectEqual(@as(usize, 0), mismatches);
            }
        }

        // K26_QUANT
        var prep_ref = (try tnx.qsa.attnPrefillQkvPrepQuant(q_proj, k_proj, v_proj, q_nw, k_nw, hq, hkv, m, 0, 64, c.rope_theta, c.rms_norm_eps, s)).?;
        defer prep_ref.deinit();
        {
            try evalAll(&[_]mlx.mlx_array{ prep_ref.q_q, prep_ref.q_s, prep_ref.k_rope, prep_ref.v_t });
            var best_ms: f64 = 1e9;
            for (0..iters) |_| {
                var clk = RooflineClock.begin();
                var pq = (try tnx.qsa.attnPrefillQkvPrepQuant(q_proj, k_proj, v_proj, q_nw, k_nw, hq, hkv, m, 0, 64, c.rope_theta, c.rms_norm_eps, s)).?;
                defer pq.deinit();
                clk.markEncode();
                try evalAll(&[_]mlx.mlx_array{ pq.q_q, pq.q_s, pq.k_rope, pq.v_t });
                const smp = clk.finish(1);
                if (smp.call_ms < best_ms) best_ms = smp.call_ms;
            }
            std.debug.print("  attn_K26Q (QKVPrepQ) : warm={d:.3}ms x10={d:.2}ms\n", .{ best_ms, best_ms * 10.0 });
        }

        // K14m3 (prequant)
        var ao_ref: mlx.mlx_array = .{};
        defer if (ao_ref.ctx != null) {
            own.drop(&ao_ref);
        };
        {
            var cold_ms: f64 = 0;
            {
                var clk = RooflineClock.begin();
                ao_ref = try tnx.qsa.qsaGatherSdpaPrefillI8Prequant(prep_ref.q_q, prep_ref.q_s, prep_ref.k_rope, prep_ref.v_t, blk_ref, 0, 4, a_scale, s);
                clk.markEncode();
                try evalSync(ao_ref);
                cold_ms = clk.finish(1).call_ms;
            }
            var best_ms: f64 = 1e9;
            for (0..iters) |_| {
                var clk = RooflineClock.begin();
                var ao = try tnx.qsa.qsaGatherSdpaPrefillI8Prequant(prep_ref.q_q, prep_ref.q_s, prep_ref.k_rope, prep_ref.v_t, blk_ref, 0, 4, a_scale, s);
                defer own.drop(&ao);
                clk.markEncode();
                try evalSync(ao);
                const smp = clk.finish(1);
                if (smp.call_ms < best_ms) best_ms = smp.call_ms;
            }
            std.debug.print("  attn_K14  (SDPA_I8)  : cold={d:.3}ms warm={d:.3}ms x10={d:.2}ms\n", .{ cold_ms, best_ms, best_ms * 10.0 });
        }

        // attnGateMulQuantPrefill + o_proj
        {
            var qa_ref = try tnx.qwen4.epilogue.attnGateMulQuantPrefill(ao_ref, q_proj, hq, m, hq * hd * 2, s);
            defer qa_ref.deinit();
            try evalAll(&[_]mlx.mlx_array{ qa_ref.q, qa_ref.s });
            var gate_ms: f64 = 1e9;
            for (0..iters) |_| {
                var clk = RooflineClock.begin();
                var qa = try tnx.qwen4.epilogue.attnGateMulQuantPrefill(ao_ref, q_proj, hq, m, hq * hd * 2, s);
                defer qa.deinit();
                clk.markEncode();
                try evalAll(&[_]mlx.mlx_array{ qa.q, qa.s });
                const smp = clk.finish(1);
                if (smp.call_ms < gate_ms) gate_ms = smp.call_ms;
            }
            var o_warm = try tnx.gemmI8Block(qa_ref.q, w_oproj.hint8.q, qa_ref.s, w_oproj.hint8.s, cfg_oproj, .bfloat16, s);
            defer own.drop(&o_warm);
            try evalSync(o_warm);
            var oproj_ms: f64 = 1e9;
            for (0..iters) |_| {
                var clk = RooflineClock.begin();
                var op = try tnx.gemmI8Block(qa_ref.q, w_oproj.hint8.q, qa_ref.s, w_oproj.hint8.s, cfg_oproj, .bfloat16, s);
                defer own.drop(&op);
                clk.markEncode();
                try evalSync(op);
                const smp = clk.finish(1);
                if (smp.call_ms < oproj_ms) oproj_ms = smp.call_ms;
            }
            std.debug.print("  attn_EpiQ (GateMulQ) : warm={d:.3}ms x10={d:.2}ms\n", .{ gate_ms, gate_ms * 10.0 });
            std.debug.print("  attn_OPrj (2048x4096): warm={d:.3}ms x10={d:.2}ms\n", .{ oproj_ms, oproj_ms * 10.0 });
        }
    }

    // ── 2. PLE AT S=17724 (CPU gather worker scaling + GPU kernels) ──
    {
        std.debug.print("\n=== QWEN4_PROF_17K: 2. PLE SUB-OPS (S=17724, x1) ===\n", .{});
        // CPU random-access gather simulation (256 MB backing table, 141,792 row gathers x 256B = 36.3 MB)
        const table_rows: usize = 1024 * 1024;
        const dim_u: usize = 128;
        const n_queries: usize = @as(usize, @intCast(m)) * 8;
        const table_u16 = try alloc.alloc(u16, table_rows * dim_u);
        defer alloc.free(table_u16);
        const q_rows = try alloc.alloc(usize, n_queries);
        defer alloc.free(q_rows);
        const out_u16 = try alloc.alloc(u16, n_queries * dim_u);
        defer alloc.free(out_u16);
        for (0..table_u16.len) |i| table_u16[i] = @truncate(i);
        var prng = std.Random.DefaultPrng.init(0x17724);
        const rnd = prng.random();
        for (0..n_queries) |qi| q_rows[qi] = rnd.uintLessThan(usize, table_rows);

        const SynthCtx = struct {
            src: []const u16,
            rows: []const usize,
            dst: []u16,
            nw: usize,
            fn run(ctx: *const @This(), wid: usize) void {
                const n = ctx.rows.len;
                const lo = (n * wid) / ctx.nw;
                const hi = (n * (wid + 1)) / ctx.nw;
                const sp = ctx.src.ptr;
                var i = lo;
                while (i < hi) : (i += 1) {
                    if (i + 4 < hi) @prefetch(@as([*]const u8, @ptrCast(sp + ctx.rows[i + 4] * 128)), .{ .rw = .read, .locality = 0, .cache = .data });
                    const s_off = ctx.rows[i] * 128;
                    @memcpy(std.mem.sliceAsBytes(ctx.dst[i * 128 ..][0..128]), std.mem.sliceAsBytes(sp[s_off .. s_off + 128]));
                }
            }
        };
        for ([_]usize{ 8, 16, 24, 32 }) |nw| {
            var best_cpu_ms: f64 = 1e9;
            for (0..4) |_| {
                const t0 = nowNs();
                const ctx = SynthCtx{ .src = table_u16, .rows = q_rows, .dst = out_u16, .nw = nw };
                var thrs: [31]std.Thread = undefined;
                var spawned: usize = 0;
                while (spawned + 1 < nw) : (spawned += 1) {
                    thrs[spawned] = try std.Thread.spawn(.{}, SynthCtx.run, .{ &ctx, spawned + 1 });
                }
                ctx.run(0);
                for (thrs[0..spawned]) |th| th.join();
                const dt = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
                if (dt < best_cpu_ms) best_cpu_ms = dt;
            }
            std.debug.print("  ple_CPU_gather (nw={d}, 141792 rows): best={d:.3}ms\n", .{ nw, best_cpu_ms });
        }

        const fmt_1k = tnx.hint8Format(1024).?;
        var w_jkv = try makeHint8Linear(7201, 10240, 1024, s);
        defer w_jkv.deinit();
        var emb = try makeRandBf16(7202, &[_]c_int{ 1, m, 1024 }, 0.2, s);
        defer own.drop(&emb);
        var emb_2d = mlx.mlx_array_new();
        defer own.drop(&emb_2d);
        try mlx.check(mlx.mlx_reshape(&emb_2d, emb, &[_]c_int{ m, 1024 }, 2, s));
        var stream = try makeRandBf16(7203, &[_]c_int{ 1, m, 8192 }, 0.2, s);
        defer own.drop(&stream);
        var nk = try makeRandBf16(7204, &[_]c_int{ 4, 2048 }, 0.5, s);
        defer own.drop(&nk);
        var nq = try makeRandBf16(7205, &[_]c_int{ 4, 2048 }, 0.5, s);
        defer own.drop(&nq);
        var nc = try makeRandBf16(7206, &[_]c_int{ 4, 2048 }, 0.5, s);
        defer own.drop(&nc);
        var cw = try makeRandBf16(7207, &[_]c_int{ 8192, 4, 1 }, 0.2, s);
        defer own.drop(&cw);
        var qe = try tnx.quantizeI8(emb_2d, fmt_1k, .x, s);
        defer qe.deinit();
        const cfg_jkv = tnx.blockConfigFor(fmt_1k, m, 10240, 1024).?;
        var j_ref = try tnx.gemmI8Block(qe.q, w_jkv.hint8.q, qe.s, w_jkv.hint8.s, cfg_jkv, .bfloat16, s);
        defer own.drop(&j_ref);
        var gn_ref = try tnx.qwen4.ple.pleGateNormJoined(j_ref, stream, nk, nq, nc, 4, 2048, 1, m, c.rms_norm_eps, s);
        defer gn_ref.deinit();
        var ca_ref = try tnx.qwen4.ple.pleDilatedConvAdd(null, gn_ref.gvn, gn_ref.gv, stream, cw, 1, m, 8192, 4, 3, s);
        defer ca_ref.deinit();
        try evalAll(&[_]mlx.mlx_array{ qe.q, qe.s, stream, nk, nq, nc, cw, j_ref, gn_ref.gv, gn_ref.gvn, ca_ref.out });

        var t_q: f64 = 1e9;
        var t_jkv: f64 = 1e9;
        var t_gn: f64 = 1e9;
        var t_ca: f64 = 1e9;
        for (0..iters) |_| {
            {
                var clk = RooflineClock.begin();
                var qv = try tnx.quantizeI8(emb_2d, fmt_1k, .x, s);
                defer qv.deinit();
                clk.markEncode();
                try evalAll(&[_]mlx.mlx_array{ qv.q, qv.s });
                const smp = clk.finish(1);
                if (smp.call_ms < t_q) t_q = smp.call_ms;
            }
            {
                var clk = RooflineClock.begin();
                var j = try tnx.gemmI8Block(qe.q, w_jkv.hint8.q, qe.s, w_jkv.hint8.s, cfg_jkv, .bfloat16, s);
                defer own.drop(&j);
                clk.markEncode();
                try evalSync(j);
                const smp = clk.finish(1);
                if (smp.call_ms < t_jkv) t_jkv = smp.call_ms;
            }
            {
                var clk = RooflineClock.begin();
                var gn = try tnx.qwen4.ple.pleGateNormJoined(j_ref, stream, nk, nq, nc, 4, 2048, 1, m, c.rms_norm_eps, s);
                defer gn.deinit();
                clk.markEncode();
                try evalAll(&[_]mlx.mlx_array{ gn.gv, gn.gvn });
                const smp = clk.finish(1);
                if (smp.call_ms < t_gn) t_gn = smp.call_ms;
            }
            {
                var clk = RooflineClock.begin();
                var ca = try tnx.qwen4.ple.pleDilatedConvAdd(null, gn_ref.gvn, gn_ref.gv, stream, cw, 1, m, 8192, 4, 3, s);
                defer ca.deinit();
                clk.markEncode();
                try evalAll(&[_]mlx.mlx_array{ ca.out, ca.new_state });
                const smp = clk.finish(1);
                if (smp.call_ms < t_ca) t_ca = smp.call_ms;
            }
        }
        std.debug.print("  ple_quantI8 (17724x1024): warm={d:.3}ms | ple_jkv(10240x1024): warm={d:.3}ms\n", .{ t_q, t_jkv });
        std.debug.print("  ple_GateNormJoined: warm={d:.3}ms | ple_DilatedConvAdd: warm={d:.3}ms\n", .{ t_gn, t_ca });
    }

    // ── 3. MOE AT S=17724 (1 layer x40) ──
    {
        std.debug.print("\n=== QWEN4_PROF_17K: 3. MOE SUB-OPS (S=17724, E=256, topk=8, x40) ===\n", .{});
        const e: c_int = 256;
        const topk: c_int = 8;
        const inter: c_int = 512;
        const k_dim: c_int = 2048;
        const total_pairs: c_int = m * topk;
        const fmt_k = tnx.hint8Format(2048).?;
        const fmt_i = tnx.hint8Format(512).?;

        var x_2k = try makeRandBf16(7301, &[_]c_int{ m, k_dim }, 0.25, s);
        defer own.drop(&x_2k);
        var qx = try tnx.quantizeI8(x_2k, fmt_k, .x, s);
        defer qx.deinit();
        var w_rtr = h8l.LinearWeight{ .bf16 = try makeRandBf16(7302, &[_]c_int{ 2048, 256 }, 0.2, s) };
        defer w_rtr.deinit();
        var w_sgg = try makeRandBf16(7303, &[_]c_int{ 1, 2048 }, 0.2, s);
        defer own.drop(&w_sgg);
        var w_sgu = try makeHint8Linear(7304, 1024, 2048, s);
        defer w_sgu.deinit();
        var w_sdn = try makeHint8Linear(7305, 2048, 512, s);
        defer w_sdn.deinit();

        var gu_i8 = try makeRandBf16(7306, &[_]c_int{ e, 2 * inter, k_dim }, 1.0, s);
        defer own.drop(&gu_i8);
        var gu_q = mlx.mlx_array_new();
        defer own.drop(&gu_q);
        try mlx.check(mlx.mlx_astype(&gu_q, gu_i8, .int8, s));
        var dn_i8 = try makeRandBf16(7307, &[_]c_int{ e, k_dim, inter }, 1.0, s);
        defer own.drop(&dn_i8);
        var dn_q = mlx.mlx_array_new();
        defer own.drop(&dn_q);
        try mlx.check(mlx.mlx_astype(&dn_q, dn_i8, .int8, s));
        var gu_s = mlx.mlx_array_new();
        defer own.drop(&gu_s);
        var dn_s = mlx.mlx_array_new();
        defer own.drop(&dn_s);
        try mlx.check(mlx.mlx_ones(&gu_s, &[_]c_int{ e, 2 * inter, @divExact(k_dim, 256) }, 3, .float32, s));
        try mlx.check(mlx.mlx_ones(&dn_s, &[_]c_int{ e, k_dim, @divExact(inter, 256) }, 3, .float32, s));

        const ibuf = try alloc.alloc(u32, @intCast(total_pairs));
        defer alloc.free(ibuf);
        const sbuf = try alloc.alloc(f32, @intCast(total_pairs));
        defer alloc.free(sbuf);
        for (0..@intCast(m)) |tok| {
            for (0..@intCast(topk)) |ti| {
                ibuf[tok * @as(usize, @intCast(topk)) + ti] = @intCast((tok * 19 + ti * 31) % 256);
                sbuf[tok * @as(usize, @intCast(topk)) + ti] = 0.125;
            }
        }
        var inds_u32 = mlx.mlx_array_new_data(ibuf.ptr, &[_]c_int{total_pairs}, 1, .uint32);
        defer own.drop(&inds_u32);
        var sc_f32 = mlx.mlx_array_new_data(sbuf.ptr, &[_]c_int{total_pairs}, 1, .float32);
        defer own.drop(&sc_f32);
        var sc_bf = mlx.mlx_array_new();
        defer own.drop(&sc_bf);
        try mlx.check(mlx.mlx_astype(&sc_bf, sc_f32, .bfloat16, s));
        const cfg_sdn = tnx.blockConfigFor(fmt_i, m, 2048, 512).?;

        try evalAll(&[_]mlx.mlx_array{ qx.q, qx.s, gu_q, dn_q, gu_s, dn_s, inds_u32, sc_bf });

        // Warmup
        var rt_ref = try tnx.hint8_moe_fused.moeRouteTilesB256Bm(inds_u32, total_pairs, e, topk, 64, s);
        defer rt_ref.deinit();
        var s1_ref = try tnx.hint8_moe_fused.coopGemmStage1SwigluQuantB256Bm(qx.q, gu_q, qx.s, gu_s, rt_ref.tiles, rt_ref.count, rt_ref.rmap, total_pairs, rt_ref.max_tiles, inter, k_dim, true, 32, s);
        defer s1_ref.deinit();
        var s2_ref = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256Bm(s1_ref.q, dn_q, s1_ref.s, dn_s, rt_ref.tiles, rt_ref.count, rt_ref.order, sc_bf, total_pairs, rt_ref.max_tiles, k_dim, inter, m, topk, .bfloat16, 64, s);
        defer own.drop(&s2_ref);
        var qs_ref = try tnx.hint8_moe_fused.gemmI8BlockSwigluQuant(qx.q, w_sgu.hint8.q, qx.s, w_sgu.hint8.s, s);
        defer qs_ref.deinit();
        var sd_ref = try tnx.gemmI8Block(qs_ref.q, w_sdn.hint8.q, qs_ref.s, w_sdn.hint8.s, cfg_sdn, .bfloat16, s);
        defer own.drop(&sd_ref);
        var rtr_ref = try h8l.matmul(x_2k, &w_rtr, null, s);
        defer own.drop(&rtr_ref);
        try evalAll(&[_]mlx.mlx_array{ s2_ref, sd_ref, rtr_ref });

        var t_rtr: f64 = 1e9;
        var t_rt: f64 = 1e9;
        var t_s1: f64 = 1e9;
        var t_s2: f64 = 1e9;
        var t_sgu: f64 = 1e9;
        var t_sdn: f64 = 1e9;
        for (0..iters) |_| {
            {
                var clk = RooflineClock.begin();
                var r = try h8l.matmul(x_2k, &w_rtr, null, s);
                defer own.drop(&r);
                clk.markEncode();
                try evalSync(r);
                const smp = clk.finish(1);
                if (smp.call_ms < t_rtr) t_rtr = smp.call_ms;
            }
            {
                var clk = RooflineClock.begin();
                var rt = try tnx.hint8_moe_fused.moeRouteTilesB256Bm(inds_u32, total_pairs, e, topk, 64, s);
                defer rt.deinit();
                clk.markEncode();
                try evalAll(&[_]mlx.mlx_array{ rt.tiles, rt.count, rt.order, rt.rmap });
                const smp = clk.finish(1);
                if (smp.call_ms < t_rt) t_rt = smp.call_ms;
            }
            {
                var clk = RooflineClock.begin();
                var s1 = try tnx.hint8_moe_fused.coopGemmStage1SwigluQuantB256Bm(qx.q, gu_q, qx.s, gu_s, rt_ref.tiles, rt_ref.count, rt_ref.rmap, total_pairs, rt_ref.max_tiles, inter, k_dim, true, 32, s);
                defer s1.deinit();
                clk.markEncode();
                try evalAll(&[_]mlx.mlx_array{ s1.q, s1.s });
                const smp = clk.finish(1);
                if (smp.call_ms < t_s1) t_s1 = smp.call_ms;
            }
            {
                var clk = RooflineClock.begin();
                var s2 = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256Bm(s1_ref.q, dn_q, s1_ref.s, dn_s, rt_ref.tiles, rt_ref.count, rt_ref.order, sc_bf, total_pairs, rt_ref.max_tiles, k_dim, inter, m, topk, .bfloat16, 64, s);
                defer own.drop(&s2);
                clk.markEncode();
                try evalSync(s2);
                const smp = clk.finish(1);
                if (smp.call_ms < t_s2) t_s2 = smp.call_ms;
            }
            {
                var clk = RooflineClock.begin();
                var qs = try tnx.hint8_moe_fused.gemmI8BlockSwigluQuant(qx.q, w_sgu.hint8.q, qx.s, w_sgu.hint8.s, s);
                defer qs.deinit();
                clk.markEncode();
                try evalAll(&[_]mlx.mlx_array{ qs.q, qs.s });
                const smp = clk.finish(1);
                if (smp.call_ms < t_sgu) t_sgu = smp.call_ms;
            }
            {
                var clk = RooflineClock.begin();
                var sd = try tnx.gemmI8Block(qs_ref.q, w_sdn.hint8.q, qs_ref.s, w_sdn.hint8.s, cfg_sdn, .bfloat16, s);
                defer own.drop(&sd);
                clk.markEncode();
                try evalSync(sd);
                const smp = clk.finish(1);
                if (smp.call_ms < t_sdn) t_sdn = smp.call_ms;
            }
        }
        std.debug.print("  moe_router    : warm={d:.3}ms (x40={d:.2}ms)\n", .{ t_rtr, t_rtr * 40.0 });
        std.debug.print("  moe_routeTiles: warm={d:.3}ms (x40={d:.2}ms)\n", .{ t_rt, t_rt * 40.0 });
        std.debug.print("  moe_S1_SwQ_bm32: warm={d:.3}ms (x40={d:.2}ms)\n", .{ t_s1, t_s1 * 40.0 });
        std.debug.print("  moe_S2_Sct_bm64: warm={d:.3}ms (x40={d:.2}ms)\n", .{ t_s2, t_s2 * 40.0 });
        std.debug.print("  moe_Shared_S1Q : warm={d:.3}ms (x40={d:.2}ms)\n", .{ t_sgu, t_sgu * 40.0 });
        std.debug.print("  moe_Shared_Dn  : warm={d:.3}ms (x40={d:.2}ms)\n", .{ t_sdn, t_sdn * 40.0 });
        std.debug.print("  moe_SUM_x40    : {d:.2}ms\n", .{(t_rtr + t_rt + t_s1 + t_s2 + t_sgu + t_sdn) * 40.0});
    }

    // ── 4. HC DECODE M=1,3 COLD 80-SITE PROFILE (HC_MODE=8 + HC_MODE=3 ROT_OUT) ──
    {
        const n_hc: usize = 80;
        const cold_iters: usize = 6;
        const hc_dn_q = try alloc.alloc(mlx.mlx_array, n_hc);
        const hc_dn_s = try alloc.alloc(mlx.mlx_array, n_hc);
        const hc_up_q = try alloc.alloc(mlx.mlx_array, n_hc);
        const hc_up_s = try alloc.alloc(mlx.mlx_array, n_hc);
        const hc_inj = try alloc.alloc(mlx.mlx_array, n_hc);
        const hc_nw = try alloc.alloc(mlx.mlx_array, n_hc);
        defer {
            freeSlice(hc_dn_q);
            alloc.free(hc_dn_q);
            freeSlice(hc_dn_s);
            alloc.free(hc_dn_s);
            freeSlice(hc_up_q);
            alloc.free(hc_up_q);
            freeSlice(hc_up_s);
            alloc.free(hc_up_s);
            freeSlice(hc_inj);
            alloc.free(hc_inj);
            freeSlice(hc_nw);
            alloc.free(hc_nw);
        }
        for (0..n_hc) |lh| {
            hc_dn_q[lh] = mlx.mlx_array_new();
            hc_dn_s[lh] = mlx.mlx_array_new();
            hc_up_q[lh] = mlx.mlx_array_new();
            hc_up_s[lh] = mlx.mlx_array_new();
            hc_inj[lh] = mlx.mlx_array_new();
            hc_nw[lh] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_ones(&hc_dn_q[lh], &[_]c_int{ 256, 8192 }, 2, .int8, s));
            try mlx.check(mlx.mlx_ones(&hc_dn_s[lh], &[_]c_int{ 32, 256 }, 2, .float32, s));
            try mlx.check(mlx.mlx_ones(&hc_up_q[lh], &[_]c_int{ 8192, 256 }, 2, .int8, s));
            try mlx.check(mlx.mlx_ones(&hc_up_s[lh], &[_]c_int{8192}, 1, .float32, s));
            try mlx.check(mlx.mlx_ones(&hc_inj[lh], &[_]c_int{ 8192, 4 }, 2, .bfloat16, s));
            try mlx.check(mlx.mlx_ones(&hc_nw[lh], &[_]c_int{ 4, 2048 }, 2, .bfloat16, s));
        }
        try evalAll(hc_dn_q);
        try evalAll(hc_dn_s);
        try evalAll(hc_up_q);
        try evalAll(hc_up_s);
        try evalAll(hc_inj);
        try evalAll(hc_nw);

        std.debug.print("\n=== QWEN4_PROF_17K: 4. HC DECODE M=1,3 COLD 80-SITE ===\n", .{});
        for ([_]c_int{ 1, 3 }) |m_val| {
            var h_in_c = try makeRandBf16(7400 + @as(u64, @intCast(m_val)), &[_]c_int{ 1, m_val, 8192 }, 0.2, s);
            defer own.drop(&h_in_c);
            var pout_c = try makeRandBf16(7410 + @as(u64, @intCast(m_val)), &[_]c_int{ 1, m_val, 2048 }, 0.2, s);
            defer own.drop(&pout_c);
            var pinj_c = try makeRandBf16(7420 + @as(u64, @intCast(m_val)), &[_]c_int{ 1, m_val, 4, 1 }, 0.2, s);
            defer own.drop(&pinj_c);
            var rw_ref = try tnx.qwen4.hc.hcNormRotDown(h_in_c, hc_nw[0], hc_dn_q[0], hc_dn_s[0], hc_inj[0], pout_c, pinj_c, 4, 2048, 256, m_val, c.rms_norm_eps, s);
            defer rw_ref.deinit();
            {
                var rs = try tnx.qwen4.hc.hcSiluRotUpMix2RotWithInj(rw_ref.down_part, hc_up_q[0], hc_up_s[0], rw_ref.n4, rw_ref.inj_part, 4, 2048, m_val, .bfloat16, s);
                defer rs.deinit();
                try evalAll(&[_]mlx.mlx_array{ rw_ref.down_part, rw_ref.n4, rw_ref.inj_part, rs.mixed, rs.mixed_rot, rs.inj });
            }

            var outs_l1: [n_hc]mlx.mlx_array = @splat(.{});
            defer freeSlice(&outs_l1);
            var best_l1: f64 = 1e9;
            var best_l2: f64 = 1e9;
            for (0..cold_iters) |_| {
                var clk = RooflineClock.begin();
                for (0..n_hc) |lh| {
                    var rl1 = try tnx.qwen4.hc.hcNormRotDown(h_in_c, hc_nw[lh], hc_dn_q[lh], hc_dn_s[lh], hc_inj[lh], pout_c, pinj_c, 4, 2048, 256, m_val, c.rms_norm_eps, s);
                    own.drop(&rl1.h_next);
                    own.drop(&rl1.n4);
                    own.drop(&rl1.inj_part);
                    outs_l1[lh] = rl1.down_part;
                }
                clk.markEncode();
                try evalAll(&outs_l1);
                const smp = clk.finish(n_hc);
                if (smp.call_ms < best_l1) best_l1 = smp.call_ms;
                freeSlice(&outs_l1);
            }
            for (0..cold_iters) |_| {
                var clk = RooflineClock.begin();
                for (0..n_hc) |lh| {
                    var rl2 = try tnx.qwen4.hc.hcSiluRotUpMix2RotWithInj(rw_ref.down_part, hc_up_q[lh], hc_up_s[lh], rw_ref.n4, rw_ref.inj_part, 4, 2048, m_val, .bfloat16, s);
                    own.drop(&rl2.inj);
                    own.drop(&rl2.mixed_rot);
                    outs_l1[lh] = rl2.mixed;
                }
                clk.markEncode();
                try evalAll(&outs_l1);
                const smp = clk.finish(n_hc);
                if (smp.call_ms < best_l2) best_l2 = smp.call_ms;
                freeSlice(&outs_l1);
            }
            const l1_tot = best_l1 * 80.0;
            const l2_tot = best_l2 * 80.0;
            // Per site: down_q=2MB + up_q=2MB = 4MB weights; 80 sites = 320 MB (L1 ~170 MB, L2 ~168 MB)
            std.debug.print("  HC M={d}: L1(NormRotDown)={d:.4}ms/site ({d:.2}ms/80, ~{d:.1} GB/s) | L2(SiluRotUpMix2Rot)={d:.4}ms/site ({d:.2}ms/80, ~{d:.1} GB/s) | TOTAL={d:.2}ms\n", .{
                m_val, best_l1, l1_tot, 170.4 / l1_tot, best_l2, l2_tot, 168.0 / l2_tot, l1_tot + l2_tot,
            });
        }
    }
}

test "gpu-q4h8: ple.forwardBatched matches serial ple.forward across B=3 independent slots" {
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const alloc = std.heap.c_allocator;

    const hash = try ple_table.NgramHash.init(64, 3, 2, 128, 1, 777, 1, 0);
    const nh: usize = hash.n_heads;
    const last_h = nh - 1;
    const total_rows: usize = @intCast(hash.offsets[last_h] + hash.vocab[last_h]);
    const dim: u32 = 8;
    const ple_dim: c_int = @intCast(nh * dim); // 16
    const row_bytes: usize = @as(usize, dim) * 2;
    const map_len = std.mem.alignForward(usize, total_rows * row_bytes, std.heap.pageSize());
    const mem = try std.posix.mmap(null, map_len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    var tbl: ple_table.EmbeddedBf16Table = .{
        .allocator = alloc,
        .files = &.{},
        .shards = &.{},
        .rows = total_rows,
        .dim = dim,
        .payload_bytes = total_rows * row_bytes,
        .held = mem,
    };
    defer tbl.unhold();
    const tbl_raw = std.mem.bytesAsSlice(u16, mem[0 .. total_rows * row_bytes]);
    for (tbl_raw, 0..) |*cell, idx| {
        const val_f: f32 = (@as(f32, @floatFromInt(@mod(idx * 13 + 5, 97))) - 48.0) / 32.0;
        const bits: u32 = @bitCast(val_f);
        cell.* = @intCast(bits >> 16);
    }

    var cfg: cfg_mod.Config = .{};
    cfg.hidden_size = 64;
    cfg.hc_count = 4;
    cfg.ngram_size = 3;
    cfg.ple_conv_kernel = 4;
    cfg.rms_norm_eps = 1e-6;
    const hidden: c_int = @intCast(cfg.hidden_size);
    const hc_cnt: c_int = @intCast(cfg.hc_count);
    const state_len: c_int = (@as(c_int, @intCast(cfg.ple_conv_kernel)) - 1) * @as(c_int, @intCast(cfg.ngram_size));

    var ones_h = mlx.mlx_array_new();
    defer own.drop(&ones_h);
    try mlx.check(mlx.mlx_ones(&ones_h, &[_]c_int{hidden}, 1, .bfloat16, s));

    var pw: ple.PleWeights = .{
        .key_proj = .{ .bf16 = try makeRandBf16(7101, &[_]c_int{ ple_dim, hc_cnt * hidden }, 0.3, s) },
        .value_proj = .{ .bf16 = try makeRandBf16(7102, &[_]c_int{ ple_dim, hidden }, 0.3, s) },
        .norm_key = try makeRandBf16(7103, &[_]c_int{ hc_cnt, hidden }, 0.3, s),
        .norm_query = try makeRandBf16(7104, &[_]c_int{ hc_cnt, hidden }, 0.3, s),
        .norm_conv = try makeRandBf16(7105, &[_]c_int{ hc_cnt, hidden }, 0.3, s),
        .conv_w = try makeRandBf16(7106, &[_]c_int{ hc_cnt * hidden, 4, 1 }, 0.3, s),
    };
    defer pw.deinit();

    const b_cnt: usize = 3;
    var stream_b = try makeRandBf16(7110, &[_]c_int{ 1, @intCast(b_cnt), hc_cnt * hidden }, 0.4, s);
    defer own.drop(&stream_b);
    const toks = [_]u32{ 5, 17, 42 };

    var st_ser: [b_cnt]ple.PleSlotState = .{ .{}, .{}, .{} };
    var st_bat: [b_cnt]ple.PleSlotState = .{ .{}, .{}, .{} };
    defer for (&st_ser) |*st| st.deinit();
    defer for (&st_bat) |*st| st.deinit();
    for (0..b_cnt) |bi| {
        var cs = try makeRandBf16(7120 + @as(u64, bi), &[_]c_int{ 1, state_len, hc_cnt * hidden }, 0.3, s);
        defer own.drop(&cs);
        var cs_b = try cmm.cloneArr(cs);
        defer own.drop(&cs_b);
        st_ser[bi].conv_state.set(own.take(&cs));
        st_bat[bi].conv_state.set(own.take(&cs_b));
        st_ser[bi].prev[0] = @intCast(bi + 1);
        st_ser[bi].prev[1] = @intCast(bi + 3);
        st_ser[bi].prev_valid = true;
        st_bat[bi].prev = st_ser[bi].prev;
        st_bat[bi].prev_valid = true;
    }

    var ser_outs: [b_cnt]mlx.mlx_array = @splat(.{});
    defer for (&ser_outs) |*sa| if (sa.ctx != null) {
        own.drop(&sa.*);
    };
    const st3 = [_]c_int{ 1, 1, 1 };
    for (0..b_cnt) |bi| {
        const b_idx: c_int = @intCast(bi);
        var sl = mlx.mlx_array_new();
        defer own.drop(&sl);
        try mlx.check(mlx.mlx_slice(&sl, stream_b, &[_]c_int{ 0, b_idx, 0 }, 3, &[_]c_int{ 1, b_idx + 1, hc_cnt * hidden }, 3, &st3, 3, s));
        ser_outs[bi] = try ple.forward(alloc, &cfg, &hash, &tbl, &pw, &st_ser[bi], sl, toks[bi .. bi + 1], ones_h, 1, 1, s);
    }
    const svec = mlx.mlx_vector_array_new_data(&ser_outs, b_cnt);
    defer _ = mlx.mlx_vector_array_free(svec);
    var ref_cat = mlx.mlx_array_new();
    defer own.drop(&ref_cat);
    try mlx.check(mlx.mlx_concatenate_axis(&ref_cat, svec, 1, s));

    var ptrs: [b_cnt]*ple.PleSlotState = .{ &st_bat[0], &st_bat[1], &st_bat[2] };
    var bat_out = try ple.forwardBatched(alloc, &cfg, &hash, &tbl, &pw, &ptrs, stream_b, &toks, ones_h, s);
    defer own.drop(&bat_out);

    const ref_f = try readF32(ref_cat, s);
    defer std.heap.c_allocator.free(ref_f);
    const bat_f = try readF32(bat_out, s);
    defer std.heap.c_allocator.free(bat_f);
    try std.testing.expectEqual(ref_f.len, bat_f.len);
    for (ref_f, bat_f) |rv, bv| {
        try std.testing.expectApproxEqAbs(rv, bv, 2e-2);
    }
    for (0..b_cnt) |bi| {
        const cs_ref = try readF32(st_ser[bi].conv_state.get(), s);
        defer std.heap.c_allocator.free(cs_ref);
        const cs_bat = try readF32(st_bat[bi].conv_state.get(), s);
        defer std.heap.c_allocator.free(cs_bat);
        try std.testing.expectEqualSlices(f32, cs_ref, cs_bat);
    }

    // Fused GPU PLE kernels vs unfused MLX baseline at hidden=256 (S=1, 4, 64; B=1 and B=3)
    {
        var cfg2: cfg_mod.Config = .{};
        cfg2.hidden_size = 256;
        cfg2.hc_count = 4;
        cfg2.ngram_size = 3;
        cfg2.ple_conv_kernel = 4;
        cfg2.rms_norm_eps = 1e-6;
        const h2: c_int = 256;
        const hc2: c_int = 4;
        const c2_tot: c_int = hc2 * h2;
        const sl2: c_int = (4 - 1) * 3;
        var ones2 = mlx.mlx_array_new();
        defer own.drop(&ones2);
        try mlx.check(mlx.mlx_ones(&ones2, &[_]c_int{h2}, 1, .bfloat16, s));

        var nk2 = try makeRandBf16(7201, &[_]c_int{ hc2, h2 }, 0.3, s);
        defer own.drop(&nk2);
        var nq2 = try makeRandBf16(7202, &[_]c_int{ hc2, h2 }, 0.3, s);
        defer own.drop(&nq2);
        var nc2 = try makeRandBf16(7203, &[_]c_int{ hc2, h2 }, 0.3, s);
        defer own.drop(&nc2);
        var cw2 = try makeRandBf16(7204, &[_]c_int{ c2_tot, 4, 1 }, 0.25, s);
        defer own.drop(&cw2);

        for ([_]c_int{ 1, 4, 64 }) |seq2| {
            for ([_]c_int{ 1, 3 }) |b2| {
                if (b2 > 1 and seq2 > 4) continue;
                var j_out = try makeRandBf16(7300 + @as(u64, @intCast(seq2 * 10 + b2)), &[_]c_int{ b2, seq2, (hc2 + 1) * h2 }, 0.2, s);
                defer own.drop(&j_out);
                var stream2 = try makeRandBf16(7400 + @as(u64, @intCast(seq2 * 10 + b2)), &[_]c_int{ b2, seq2, c2_tot }, 0.2, s);
                defer own.drop(&stream2);
                var prev2 = try makeRandBf16(7500 + @as(u64, @intCast(seq2 * 10 + b2)), &[_]c_int{ b2, sl2, c2_tot }, 0.2, s);
                defer own.drop(&prev2);

                // Fused GPU path
                var gn = try tnx.qwen4.ple.pleGateNormJoined(j_out, stream2, nk2, nq2, nc2, hc2, h2, b2, seq2, cfg2.rms_norm_eps, s);
                defer gn.deinit();
                var ca = try tnx.qwen4.ple.pleDilatedConvAdd(prev2, gn.gvn, gn.gv, stream2, cw2, b2, seq2, c2_tot, 4, 3, s);
                defer ca.deinit();

                // Reference unfused MLX path
                const st3_r = [_]c_int{ 1, 1, 1 };
                var kr_r = mlx.mlx_array_new();
                defer own.drop(&kr_r);
                var val_r = mlx.mlx_array_new();
                defer own.drop(&val_r);
                try mlx.check(mlx.mlx_slice(&kr_r, j_out, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ b2, seq2, c2_tot }, 3, &st3_r, 3, s));
                try mlx.check(mlx.mlx_slice(&val_r, j_out, &[_]c_int{ 0, 0, c2_tot }, 3, &[_]c_int{ b2, seq2, c2_tot + h2 }, 3, &st3_r, 3, s));

                var key4_r = try cmm.hcGroupNorm(kr_r, nk2, ones2, hc2, h2, cfg2.rms_norm_eps, b2, seq2, s);
                defer own.drop(&key4_r);
                var qry4_r = try cmm.hcGroupNorm(stream2, nq2, ones2, hc2, h2, cfg2.rms_norm_eps, b2, seq2, s);
                defer own.drop(&qry4_r);
                var kq_r = mlx.mlx_array_new();
                defer own.drop(&kq_r);
                try mlx.check(mlx.mlx_multiply(&kq_r, key4_r, qry4_r, s));
                var gate_r = mlx.mlx_array_new();
                defer own.drop(&gate_r);
                try mlx.check(mlx.mlx_sum_axis(&gate_r, kq_r, -1, true, s));
                const g_dt = mlx.mlx_array_dtype(gate_r);
                var inv_sh = try cmm.scalarOf(1.0 / @sqrt(@as(f32, @floatFromInt(h2))), g_dt, s);
                defer own.drop(&inv_sh);
                var gsc_r = mlx.mlx_array_new();
                defer own.drop(&gsc_r);
                try mlx.check(mlx.mlx_multiply(&gsc_r, gate_r, inv_sh, s));
                var gabs_r = mlx.mlx_array_new();
                defer own.drop(&gabs_r);
                try mlx.check(mlx.mlx_abs(&gabs_r, gsc_r, s));
                var fl_r = try cmm.scalarOf(1e-6, g_dt, s);
                defer own.drop(&fl_r);
                var gmx_r = mlx.mlx_array_new();
                defer own.drop(&gmx_r);
                try mlx.check(mlx.mlx_maximum(&gmx_r, gabs_r, fl_r, s));
                var gsq_r = mlx.mlx_array_new();
                defer own.drop(&gsq_r);
                try mlx.check(mlx.mlx_sqrt(&gsq_r, gmx_r, s));
                var gsgn_r = mlx.mlx_array_new();
                defer own.drop(&gsgn_r);
                try mlx.check(mlx.mlx_sign(&gsgn_r, gsc_r, s));
                var gsgd_r = mlx.mlx_array_new();
                defer own.drop(&gsgd_r);
                try mlx.check(mlx.mlx_multiply(&gsgd_r, gsq_r, gsgn_r, s));
                var gsig_r = mlx.mlx_array_new();
                defer own.drop(&gsig_r);
                try mlx.check(mlx.mlx_sigmoid(&gsig_r, gsgd_r, s));
                var val4_r = mlx.mlx_array_new();
                defer own.drop(&val4_r);
                try mlx.check(mlx.mlx_reshape(&val4_r, val_r, &[_]c_int{ b2, seq2, 1, h2 }, 4, s));
                var gv4_r = mlx.mlx_array_new();
                defer own.drop(&gv4_r);
                try mlx.check(mlx.mlx_multiply(&gv4_r, gsig_r, val4_r, s));
                var gv_r = mlx.mlx_array_new();
                defer own.drop(&gv_r);
                try mlx.check(mlx.mlx_reshape(&gv_r, gv4_r, &[_]c_int{ b2, seq2, c2_tot }, 3, s));
                var gvn4_r = try cmm.hcGroupNorm(gv_r, nc2, ones2, hc2, h2, cfg2.rms_norm_eps, b2, seq2, s);
                defer own.drop(&gvn4_r);
                var gvn_r = mlx.mlx_array_new();
                defer own.drop(&gvn_r);
                try mlx.check(mlx.mlx_reshape(&gvn_r, gvn4_r, &[_]c_int{ b2, seq2, c2_tot }, 3, s));
                const p_cat = [_]mlx.mlx_array{ prev2, gvn_r };
                const pv_r = mlx.mlx_vector_array_new_data(&p_cat, 2);
                defer _ = mlx.mlx_vector_array_free(pv_r);
                var cat_r = mlx.mlx_array_new();
                defer own.drop(&cat_r);
                try mlx.check(mlx.mlx_concatenate_axis(&cat_r, pv_r, 1, s));
                var conv_r = mlx.mlx_array_new();
                defer own.drop(&conv_r);
                try mlx.check(mlx.mlx_conv1d(&conv_r, cat_r, cw2, 1, 0, 3, c2_tot, s));
                var cact_r = try cmm.silu(conv_r, s);
                defer own.drop(&cact_r);
                var add_r = mlx.mlx_array_new();
                defer own.drop(&add_r);
                try mlx.check(mlx.mlx_add(&add_r, gv_r, cact_r, s));
                var out_r = mlx.mlx_array_new();
                defer own.drop(&out_r);
                try mlx.check(mlx.mlx_add(&out_r, stream2, add_r, s));
                var nst_r = mlx.mlx_array_new();
                defer own.drop(&nst_r);
                try mlx.check(mlx.mlx_slice(&nst_r, cat_r, &[_]c_int{ 0, seq2, 0 }, 3, &[_]c_int{ b2, seq2 + sl2, c2_tot }, 3, &st3_r, 3, s));

                const got_out = try readF32(ca.out, s);
                defer std.heap.c_allocator.free(got_out);
                const ref_out = try readF32(out_r, s);
                defer std.heap.c_allocator.free(ref_out);
                for (ref_out, got_out) |rv, gv| {
                    try std.testing.expectApproxEqAbs(rv, gv, 3e-2);
                }
                const got_st = try readF32(ca.new_state, s);
                defer std.heap.c_allocator.free(got_st);
                const ref_st = try readF32(nst_r, s);
                defer std.heap.c_allocator.free(ref_st);
                for (ref_st, got_st) |rv, gv| {
                    try std.testing.expectApproxEqAbs(rv, gv, 2e-2);
                }
            }
        }
    }
}

test "gpu-q4h8: MTP Q4 affine linear, joinWeights(.q4), and MoE forward parity (M=1,4)" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    // 1. 2D / 3D Linear Q4-G64 matmul + joinWeights(.q4) vs BF16 reference
    const k_dim: c_int = 512;
    const n1: c_int = 256;
    const n2: c_int = 320;
    var w1_nk = try makeRandBf16(12101, &[_]c_int{ n1, k_dim }, 0.25, s);
    defer own.drop(&w1_nk);
    var w2_nk = try makeRandBf16(12102, &[_]c_int{ n2, k_dim }, 0.25, s);
    defer own.drop(&w2_nk);

    var w1_q4: h8l.LinearWeight = .{ .q4 = try h8l.quantizeBf16ToQ4(w1_nk, 4, 64, s) };
    defer w1_q4.deinit();
    var w2_q4: h8l.LinearWeight = .{ .q4 = try h8l.quantizeBf16ToQ4(w2_nk, 4, 64, s) };
    defer w2_q4.deinit();
    var joined_q4 = try h8l.joinWeights(alloc, &[_]h8l.LinearWeight{ w1_q4, w2_q4 }, s);
    defer joined_q4.deinit();

    const transposeContig = struct {
        fn run(a: mlx.mlx_array, st: mlx.mlx_stream) !mlx.mlx_array {
            var wt = mlx.mlx_array_new();
            defer own.drop(&wt);
            try mlx.check(mlx.mlx_transpose(&wt, a, st));
            var wc = mlx.mlx_array_new();
            defer own.drop(&wc);
            try mlx.check(mlx.mlx_contiguous(&wc, wt, true, st));
            return own.take(&wc).unwrap();
        }
    }.run;

    var w1_bf: h8l.LinearWeight = .{ .bf16 = try transposeContig(w1_nk, s) };
    defer w1_bf.deinit();
    var w2_bf: h8l.LinearWeight = .{ .bf16 = try transposeContig(w2_nk, s) };
    defer w2_bf.deinit();
    var joined_bf = try h8l.joinWeights(alloc, &[_]h8l.LinearWeight{ w1_bf, w2_bf }, s);
    defer joined_bf.deinit();

    var x3 = try makeRandBf16(12103, &[_]c_int{ 1, 4, k_dim }, 0.35, s);
    defer own.drop(&x3);
    var y_q4 = try h8l.matmul(x3, &joined_q4, null, s);
    defer own.drop(&y_q4);
    var y_bf = try h8l.matmul(x3, &joined_bf, null, s);
    defer own.drop(&y_bf);

    const g_lin = try readF32(y_q4, s);
    defer alloc.free(g_lin);
    const r_lin = try readF32(y_bf, s);
    defer alloc.free(r_lin);
    try testing.expect(cosine(g_lin, r_lin) > 0.99);

    // 2. Q4-G64 MoE (routed gather_qmm + Q4 shared expert + BF16 router/gate) vs BF16 reference at M=1,4
    const e_cnt: u32 = 16;
    const inter: u32 = 256;
    const topk: u32 = 4;
    const k_u: u32 = @intCast(k_dim);
    const cfg_moe: cfg_mod.Config = .{
        .hidden_size = k_u,
        .moe_intermediate_size = inter,
        .shared_expert_intermediate_size = inter,
        .num_experts = e_cnt,
        .num_experts_per_tok = topk,
    };

    var rtr_nk = try makeRandBf16(12110, &[_]c_int{ @intCast(e_cnt), k_dim }, 0.2, s);
    defer own.drop(&rtr_nk);
    var seg_nk = try makeRandBf16(12111, &[_]c_int{ 1, k_dim }, 0.2, s);
    defer own.drop(&seg_nk);
    var gu_experts = try makeRandBf16(12112, &[_]c_int{ @intCast(e_cnt), @intCast(2 * inter), k_dim }, 0.2, s);
    defer own.drop(&gu_experts);
    var dn_experts = try makeRandBf16(12113, &[_]c_int{ @intCast(e_cnt), k_dim, @intCast(inter) }, 0.2, s);
    defer own.drop(&dn_experts);
    var sg_nk = try makeRandBf16(12114, &[_]c_int{ @intCast(inter), k_dim }, 0.2, s);
    defer own.drop(&sg_nk);
    var su_nk = try makeRandBf16(12115, &[_]c_int{ @intCast(inter), k_dim }, 0.2, s);
    defer own.drop(&su_nk);
    var sd_nk = try makeRandBf16(12116, &[_]c_int{ k_dim, @intCast(inter) }, 0.2, s);
    defer own.drop(&sd_nk);

    var rtr_bf: h8l.LinearWeight = .{ .bf16 = try transposeContig(rtr_nk, s) };
    defer rtr_bf.deinit();
    var seg_bf: h8l.LinearWeight = .{ .bf16 = try transposeContig(seg_nk, s) };
    defer seg_bf.deinit();
    var rtr_bf2: h8l.LinearWeight = .{ .bf16 = try cmm.cloneArr(rtr_bf.bf16) };
    defer rtr_bf2.deinit();
    var seg_bf2: h8l.LinearWeight = .{ .bf16 = try cmm.cloneArr(seg_bf.bf16) };
    defer seg_bf2.deinit();

    var sg_q4_tmp: h8l.LinearWeight = .{ .q4 = try h8l.quantizeBf16ToQ4(sg_nk, 4, 64, s) };
    defer sg_q4_tmp.deinit();
    var su_q4_tmp: h8l.LinearWeight = .{ .q4 = try h8l.quantizeBf16ToQ4(su_nk, 4, 64, s) };
    defer su_q4_tmp.deinit();
    const sgu_q4 = try h8l.joinWeights(alloc, &[_]h8l.LinearWeight{ sg_q4_tmp, su_q4_tmp }, s);

    var sg_bf_tmp: h8l.LinearWeight = .{ .bf16 = try transposeContig(sg_nk, s) };
    defer sg_bf_tmp.deinit();
    var su_bf_tmp: h8l.LinearWeight = .{ .bf16 = try transposeContig(su_nk, s) };
    defer su_bf_tmp.deinit();
    const sgu_bf = try h8l.joinWeights(alloc, &[_]h8l.LinearWeight{ sg_bf_tmp, su_bf_tmp }, s);

    var gu_tr = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(gu_tr);
    try mlx.check(mlx.mlx_quantize(&gu_tr, gu_experts, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, s));
    var gu_qw = mlx.mlx_array_new();
    defer own.drop(&gu_qw);
    var gu_qs = mlx.mlx_array_new();
    defer own.drop(&gu_qs);
    var gu_qb = mlx.mlx_array_new();
    defer own.drop(&gu_qb);
    try mlx.check(mlx.mlx_vector_array_get(&gu_qw, gu_tr, 0));
    try mlx.check(mlx.mlx_vector_array_get(&gu_qs, gu_tr, 1));
    try mlx.check(mlx.mlx_vector_array_get(&gu_qb, gu_tr, 2));

    var dn_tr = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(dn_tr);
    try mlx.check(mlx.mlx_quantize(&dn_tr, dn_experts, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, s));
    var dn_qw = mlx.mlx_array_new();
    defer own.drop(&dn_qw);
    var dn_qs = mlx.mlx_array_new();
    defer own.drop(&dn_qs);
    var dn_qb = mlx.mlx_array_new();
    defer own.drop(&dn_qb);
    try mlx.check(mlx.mlx_vector_array_get(&dn_qw, dn_tr, 0));
    try mlx.check(mlx.mlx_vector_array_get(&dn_qs, dn_tr, 1));
    try mlx.check(mlx.mlx_vector_array_get(&dn_qb, dn_tr, 2));

    var moe_q4: h8m.MoeWeights = .{
        .router = rtr_bf,
        .routed = .{ .q4 = .{
            .gate_up_w = own.take(&gu_qw).unwrap(),
            .gate_up_s = own.take(&gu_qs).unwrap(),
            .gate_up_b = own.take(&gu_qb).unwrap(),
            .down_w = own.take(&dn_qw).unwrap(),
            .down_s = own.take(&dn_qs).unwrap(),
            .down_b = own.take(&dn_qb).unwrap(),
            .bits = 4,
            .group_size = 64,
        } },
        .shared_gate = .{ .bf16 = .{} },
        .shared_up = .{ .bf16 = .{} },
        .shared_gate_up = sgu_q4,
        .shared_down = .{ .q4 = try h8l.quantizeBf16ToQ4(sd_nk, 4, 64, s) },
        .shared_expert_gate = seg_bf,
    };
    rtr_bf = .{ .bf16 = .{} };
    seg_bf = .{ .bf16 = .{} };
    defer moe_q4.deinit();

    var moe_bf: h8m.MoeWeights = .{
        .router = rtr_bf2,
        .routed = .{ .bf16 = .{ .gate_up_nk = try cmm.cloneArr(gu_experts), .down_nk = try cmm.cloneArr(dn_experts) } },
        .shared_gate = .{ .bf16 = .{} },
        .shared_up = .{ .bf16 = .{} },
        .shared_gate_up = sgu_bf,
        .shared_down = .{ .bf16 = try transposeContig(sd_nk, s) },
        .shared_expert_gate = seg_bf2,
    };
    rtr_bf2 = .{ .bf16 = .{} };
    seg_bf2 = .{ .bf16 = .{} };
    defer moe_bf.deinit();

    for ([_]c_int{ 1, 4 }) |m_test| {
        var xm = try makeRandBf16(12200 + @as(u64, @intCast(m_test)), &[_]c_int{ 1, m_test, k_dim }, 0.35, s);
        defer own.drop(&xm);
        var ym_q4 = try h8m.forward(&cfg_moe, &moe_q4, xm, s);
        defer own.drop(&ym_q4);
        var ym_bf = try h8m.forward(&cfg_moe, &moe_bf, xm, s);
        defer own.drop(&ym_bf);

        const g_m = try readF32(ym_q4, s);
        defer alloc.free(g_m);
        const r_m = try readF32(ym_bf, s);
        defer alloc.free(r_m);
        for (g_m) |v| try testing.expect(!std.math.isNan(v) and !std.math.isInf(v));
        try testing.expect(cosine(g_m, r_m) > 0.99);
    }

    // 3. Q4-G64 MTP HC (down/up Q4-G64 + BF16 inject & mixer with inject=null) vs BF16 HC at M=1,4
    {
        const hc_cfg: cfg_mod.Config = .{ .hidden_size = k_u, .hc_count = 4, .hc_lowrank = 256 };
        const hc_cnt: c_int = @intCast(hc_cfg.hc_count);
        const hc_hidden: c_int = @intCast(hc_cfg.hidden_size);
        const hc_low: c_int = @intCast(hc_cfg.hc_lowrank);
        var nw_hc = try makeRandBf16(12301, &[_]c_int{ hc_cnt, hc_hidden }, 0.4, s);
        defer own.drop(&nw_hc);
        var dn_hc_nk = try makeRandBf16(12302, &[_]c_int{ hc_low, hc_cnt * hc_hidden }, 0.05, s);
        defer own.drop(&dn_hc_nk);
        var up_hc_nk = try makeRandBf16(12303, &[_]c_int{ hc_cnt * hc_hidden, hc_low }, 0.05, s);
        defer own.drop(&up_hc_nk);
        var inj_hc_nk = try makeRandBf16(12304, &[_]c_int{ hc_cnt, hc_cnt * hc_hidden }, 0.05, s);
        defer own.drop(&inj_hc_nk);

        var hc_q4: hc.HcWeights = .{
            .norm_w = try cmm.cloneArr(nw_hc),
            .down = .{ .q4 = try h8l.quantizeBf16ToQ4(dn_hc_nk, 4, 64, s) },
            .up = .{ .q4 = try h8l.quantizeBf16ToQ4(up_hc_nk, 4, 64, s) },
            .inject = .{ .bf16 = try transposeContig(inj_hc_nk, s) },
        };
        defer hc_q4.deinit();
        var hc_bf: hc.HcWeights = .{
            .norm_w = try cmm.cloneArr(nw_hc),
            .down = .{ .bf16 = try transposeContig(dn_hc_nk, s) },
            .up = .{ .bf16 = try transposeContig(up_hc_nk, s) },
            .inject = .{ .bf16 = try transposeContig(inj_hc_nk, s) },
        };
        defer hc_bf.deinit();

        var mix_q4: hc.HcWeights = .{
            .norm_w = try cmm.cloneArr(nw_hc),
            .down = .{ .q4 = try h8l.quantizeBf16ToQ4(dn_hc_nk, 4, 64, s) },
            .up = .{ .q4 = try h8l.quantizeBf16ToQ4(up_hc_nk, 4, 64, s) },
            .inject = null,
        };
        defer mix_q4.deinit();
        var mix_bf: hc.HcWeights = .{
            .norm_w = try cmm.cloneArr(nw_hc),
            .down = .{ .bf16 = try transposeContig(dn_hc_nk, s) },
            .up = .{ .bf16 = try transposeContig(up_hc_nk, s) },
            .inject = null,
        };
        defer mix_bf.deinit();

        var one_sc = mlx.mlx_array_new_float(1.0);
        defer own.drop(&one_sc);
        var one_bf16 = mlx.mlx_array_new();
        defer own.drop(&one_bf16);
        try mlx.check(mlx.mlx_astype(&one_bf16, one_sc, .bfloat16, s));
        var ones_hc = mlx.mlx_array_new();
        defer own.drop(&ones_hc);
        try mlx.check(mlx.mlx_full(&ones_hc, &[_]c_int{hc_hidden}, 1, one_bf16, .bfloat16, s));

        for ([_]c_int{ 1, 4 }) |m_hc| {
            var h_in = try makeRandBf16(12400 + @as(u64, @intCast(m_hc)), &[_]c_int{ 1, m_hc, hc_cnt * hc_hidden }, 0.3, s);
            defer own.drop(&h_in);
            var blk_out = try makeRandBf16(12500 + @as(u64, @intCast(m_hc)), &[_]c_int{ 1, m_hc, hc_hidden }, 0.25, s);
            defer own.drop(&blk_out);

            var h_q4 = try cmm.cloneArr(h_in);
            defer own.drop(&h_q4);
            var pend_q4: ?hc.HcPending = null;
            defer if (pend_q4) |*pd| pd.deinit();
            var r_q4 = try hc.hcReadPending(&hc_cfg, &h_q4, &hc_q4, ones_hc, 1, m_hc, &pend_q4, s);
            defer r_q4.deinit();
            try hc.hcWriteOrDefer(&hc_cfg, &h_q4, blk_out, r_q4.inj, 1, m_hc, &mix_q4, &pend_q4, s);
            var m_q4 = try hc.hcReadPending(&hc_cfg, &h_q4, &mix_q4, ones_hc, 1, m_hc, &pend_q4, s);
            defer m_q4.deinit();

            var h_bf = try cmm.cloneArr(h_in);
            defer own.drop(&h_bf);
            var pend_bf: ?hc.HcPending = null;
            defer if (pend_bf) |*pd| pd.deinit();
            var r_bf = try hc.hcReadPending(&hc_cfg, &h_bf, &hc_bf, ones_hc, 1, m_hc, &pend_bf, s);
            defer r_bf.deinit();
            try hc.hcWriteOrDefer(&hc_cfg, &h_bf, blk_out, r_bf.inj, 1, m_hc, &mix_bf, &pend_bf, s);
            var m_bf = try hc.hcReadPending(&hc_cfg, &h_bf, &mix_bf, ones_hc, 1, m_hc, &pend_bf, s);
            defer m_bf.deinit();

            const g_r = try readF32(r_q4.mixed, s);
            defer alloc.free(g_r);
            const ref_r = try readF32(r_bf.mixed, s);
            defer alloc.free(ref_r);
            const g_mix = try readF32(m_q4.mixed, s);
            defer alloc.free(g_mix);
            const ref_mix = try readF32(m_bf.mixed, s);
            defer alloc.free(ref_mix);
            for (g_r) |v| try testing.expect(!std.math.isNan(v) and !std.math.isInf(v));
            for (g_mix) |v| try testing.expect(!std.math.isNan(v) and !std.math.isInf(v));
            try testing.expect(cosine(g_r, ref_r) > 0.99);
            try testing.expect(cosine(g_mix, ref_mix) > 0.99);
        }
    }
}

fn buildPlantedTopKInputs(w_raw: mlx.mlx_array, vocab: usize, k: usize, m: usize, targets: []const [5]usize, s: mlx.mlx_stream) !mlx.mlx_array {
    const w_rows_f = try readF32(w_raw, s);
    defer std.heap.c_allocator.free(w_rows_f);
    const x_buf = try std.heap.c_allocator.alloc(u16, m * k);
    defer std.heap.c_allocator.free(x_buf);
    const weights = [_]f32{ 3.0, 2.5, 2.0, 1.5, 1.0 };
    for (0..m) |r| {
        const ts = targets[r];
        for (0..k) |j| {
            var acc: f32 = 0.0;
            for (0..5) |ti| {
                const row_idx = ts[ti] % vocab;
                acc += weights[ti] * w_rows_f[row_idx * k + j];
            }
            const u32b: u32 = @bitCast(acc);
            x_buf[r * k + j] = @truncate((u32b + 0x7FFF + ((u32b >> 16) & 1)) >> 16);
        }
    }
    var x_arr = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m), @intCast(k) }, 2, .bfloat16);
    defer own.drop(&x_arr);
    try mlx.check(mlx.mlx_array_eval(x_arr));
    return own.take(&x_arr).unwrap();
}

fn dequantQ4G64F32ForTest(qw: *const tnx.hint8_decode.Q4G64Weight, vocab: usize, k: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    const q_bytes = try std.heap.c_allocator.alloc(u8, vocab * (k / 2));
    defer std.heap.c_allocator.free(q_bytes);
    const s_f16 = try readF32(qw.s, s);
    defer std.heap.c_allocator.free(s_f16);

    var qc = mlx.mlx_array_new();
    defer own.drop(&qc);
    try mlx.check(mlx.mlx_contiguous(&qc, qw.q, false, s));
    try mlx.check(mlx.mlx_array_eval(qc));
    const qptr = mlx.mlx_array_data_uint8(qc) orelse return error.Unreadable;
    @memcpy(q_bytes, qptr[0 .. vocab * (k / 2)]);

    const n_g64 = k / 64;
    const out_f = try std.heap.c_allocator.alloc(f32, vocab * k);
    defer std.heap.c_allocator.free(out_f);
    for (0..vocab) |n| {
        for (0..n_g64) |g| {
            const sc = s_f16[n * n_g64 + g];
            for (0..32) |bi| {
                const byte_v = q_bytes[n * (k / 2) + g * 32 + bi];
                const lo: i32 = @as(i32, byte_v & 0xF) - 8;
                const hi: i32 = @as(i32, byte_v >> 4) - 8;
                out_f[n * k + g * 64 + bi * 2 + 0] = @as(f32, @floatFromInt(lo)) * sc;
                out_f[n * k + g * 64 + bi * 2 + 1] = @as(f32, @floatFromInt(hi)) * sc;
            }
        }
    }
    var f_arr = mlx.mlx_array_new_data(out_f.ptr, &[_]c_int{ @intCast(vocab), @intCast(k) }, 2, .float32);
    defer own.drop(&f_arr);
    try mlx.check(mlx.mlx_array_eval(f_arr));
    return own.take(&f_arr).unwrap();
}

fn dequantQ2G64F32ForTest(q2w: *const tnx.hint8_decode.Q2G64Weight, vocab: usize, k: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    const q_bytes = try std.heap.c_allocator.alloc(u8, vocab * (k / 4));
    defer std.heap.c_allocator.free(q_bytes);
    const s_f16 = try readF32(q2w.s, s);
    defer std.heap.c_allocator.free(s_f16);
    const b_f16 = try readF32(q2w.b, s);
    defer std.heap.c_allocator.free(b_f16);

    var qc = mlx.mlx_array_new();
    defer own.drop(&qc);
    try mlx.check(mlx.mlx_contiguous(&qc, q2w.q, false, s));
    try mlx.check(mlx.mlx_array_eval(qc));
    const qptr = mlx.mlx_array_data_uint8(qc) orelse return error.Unreadable;
    @memcpy(q_bytes, qptr[0 .. vocab * (k / 4)]);

    const n_g64 = k / 64;
    const out_f = try std.heap.c_allocator.alloc(f32, vocab * k);
    defer std.heap.c_allocator.free(out_f);
    for (0..vocab) |n| {
        for (0..n_g64) |g| {
            const sc = s_f16[n * n_g64 + g];
            const bs = b_f16[n * n_g64 + g];
            for (0..16) |bi| {
                const byte_v = q_bytes[n * (k / 4) + g * 16 + bi];
                inline for (0..4) |qi| {
                    const qv: f32 = @floatFromInt((byte_v >> @intCast(qi * 2)) & 3);
                    out_f[n * k + g * 64 + bi * 4 + qi] = qv * sc + bs;
                }
            }
        }
    }
    var f_arr = mlx.mlx_array_new_data(out_f.ptr, &[_]c_int{ @intCast(vocab), @intCast(k) }, 2, .float32);
    defer own.drop(&f_arr);
    try mlx.check(mlx.mlx_array_eval(f_arr));
    return own.take(&f_arr).unwrap();
}

test "gpu-q4h8: gemvQ4G64TopK & Q2-G64 top-32 HINT8 rerank parity & timing (M=1,3,4, top_k=1,4)" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const vocab: c_int = 4096;
    const k: c_int = 2048;

    {
        var w_raw = try makeRandBf16(2026, &[_]c_int{ vocab, k }, 0.25, s);
        defer own.drop(&w_raw);
        const fmt = tnx.hint8Format(@intCast(k)).?;
        var qh8 = try tnx.quantizeI8(w_raw, fmt, .w, s);
        defer qh8.deinit();
        try evalAll(&[_]mlx.mlx_array{ qh8.q, qh8.s });

        var qw = try tnx.hint8_decode.quantizeHint8ToQ4G64(qh8.q, qh8.s, s);
        defer qw.deinit();
        var q2w = try tnx.hint8_decode.quantizeHint8ToQ2G64(qh8.q, qh8.s, s);
        defer q2w.deinit();
        try evalAll(&[_]mlx.mlx_array{ qw.q, qw.s, q2w.q, q2w.s, q2w.b });

        var w_q4_f32 = try dequantQ4G64F32ForTest(&qw, @intCast(vocab), @intCast(k), s);
        defer own.drop(&w_q4_f32);
        var w_q4_t = mlx.mlx_array_new();
        defer own.drop(&w_q4_t);
        try mlx.check(mlx.mlx_transpose(&w_q4_t, w_q4_f32, s));

        var w_q2_f32 = try dequantQ2G64F32ForTest(&q2w, @intCast(vocab), @intCast(k), s);
        defer own.drop(&w_q2_f32);
        var w_q2_t = mlx.mlx_array_new();
        defer own.drop(&w_q2_t);
        try mlx.check(mlx.mlx_transpose(&w_q2_t, w_q2_f32, s));

        const lw_h8 = h8l.LinearWeight{ .hint8 = .{ .q = qh8.q, .s = qh8.s, .fmt = fmt, .rows = @intCast(vocab), .cols = @intCast(k) } };
        const targets = [_][5]usize{
            .{ 11, 200, 1500, 3900, 412 },
            .{ 42, 777, 2048, 3001, 123 },
            .{ 99, 512, 1024, 4090, 2700 },
            .{ 3, 888, 2222, 3333, 1999 },
        };
        var x4 = try buildPlantedTopKInputs(w_raw, @intCast(vocab), @intCast(k), 4, &targets, s);
        defer own.drop(&x4);
        var x1 = mlx.mlx_array_new();
        defer own.drop(&x1);
        try mlx.check(mlx.mlx_slice(&x1, x4, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 1, k }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var x3 = mlx.mlx_array_new();
        defer own.drop(&x3);
        try mlx.check(mlx.mlx_slice(&x3, x4, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 3, k }, 2, &[_]c_int{ 1, 1 }, 2, s));

        var mask_buf: [4096]bool = @splat(false);
        mask_buf[11] = true;
        mask_buf[777] = true;
        var mask_arr = mlx.mlx_array_new_data(&mask_buf, &[_]c_int{vocab}, 1, .bool_);
        defer own.drop(&mask_arr);

        for ([_]c_int{ 1, 3, 4 }) |m| {
            const xm = if (m == 1) x1 else if (m == 3) x3 else x4;
            var x_rot = try tnx.hint8_gemv.rotateHint8XWithDtype(xm, .float16, s);
            defer own.drop(&x_rot);
            var x_rot_f32 = mlx.mlx_array_new();
            defer own.drop(&x_rot_f32);
            try mlx.check(mlx.mlx_astype(&x_rot_f32, x_rot, .float32, s));
            var ref_q4_f32 = mlx.mlx_array_new();
            defer own.drop(&ref_q4_f32);
            try mlx.check(mlx.mlx_matmul(&ref_q4_f32, x_rot_f32, w_q4_t, s));
            var ref_q2_f32 = mlx.mlx_array_new();
            defer own.drop(&ref_q2_f32);
            try mlx.check(mlx.mlx_matmul(&ref_q2_f32, x_rot_f32, w_q2_t, s));
            var ref_h8_bf = try h8l.matmul(xm, &lw_h8, null, s);
            defer own.drop(&ref_h8_bf);

            for ([_]c_int{ 1, 4 }) |top_k| {
                for ([_]?mlx.mlx_array{ null, mask_arr }) |sm_opt| {
                    const sm_abi: abi.Array = if (sm_opt) |sm| .{ .ctx = sm.ctx } else .{};
                    var q4_f32 = try tnx.hint8_decode.gemvQ4G64TopK(xm, qw.q, qw.s, .float32, vocab, top_k, sm_opt, s);
                    defer q4_f32.deinit();
                    var q4_bf = (try h8l.topKQ4G64(xm, &qw, vocab, top_k, sm_opt, s)).?;
                    defer q4_bf.deinit();
                    var q2_bf = (try h8l.topKQ2G64RerankHint8(xm, &q2w, &lw_h8, vocab, top_k, sm_opt, s)).?;
                    defer q2_bf.deinit();
                    try evalAll(&[_]mlx.mlx_array{ q4_f32.ids, q4_f32.logprobs, q4_bf.ids, q4_bf.logprobs, q2_bf.ids, q2_bf.logprobs });

                    var ref_q4_buf: [4 * 4]mtp.TopKCandidate = undefined;
                    var ref_h8_buf: [4 * 4]mtp.TopKCandidate = undefined;
                    const n_cands = @as(usize, @intCast(m)) * @as(usize, @intCast(top_k));
                    try mtp.topKLogProbs(ref_q4_f32, @intCast(top_k), sm_abi, ref_q4_buf[0..n_cands], s);
                    try mtp.topKLogProbs(ref_h8_bf, @intCast(top_k), sm_abi, ref_h8_buf[0..n_cands], s);

                    const q4_f32_ids = mlx.mlx_array_data_int32(q4_f32.ids).?;
                    const q4_f32_lps = mlx.mlx_array_data_float32(q4_f32.logprobs).?;
                    const q4_bf_ids = mlx.mlx_array_data_int32(q4_bf.ids).?;
                    const q4_bf_lps = mlx.mlx_array_data_float32(q4_bf.logprobs).?;
                    const q2_ids = mlx.mlx_array_data_int32(q2_bf.ids).?;
                    const q2_lps = mlx.mlx_array_data_float32(q2_bf.logprobs).?;

                    for (0..n_cands) |i| {
                        try testing.expectEqual(@as(i32, @intCast(ref_q4_buf[i].tok)), q4_f32_ids[i]);
                        try testing.expect(@abs(q4_f32_lps[i] - ref_q4_buf[i].lp) < 0.05);
                        try testing.expectEqual(@as(i32, @intCast(ref_q4_buf[i].tok)), q4_bf_ids[i]);
                        try testing.expect(@abs(q4_bf_lps[i] - ref_q4_buf[i].lp) < 1.0);
                        try testing.expectEqual(@as(i32, @intCast(ref_h8_buf[i].tok)), q2_ids[i]);
                        try testing.expect(@abs(q2_lps[i] - ref_h8_buf[i].lp) < 1.0);
                    }

                    if (top_k == 1) {
                        var q2_arg = (try h8l.greedyArgmaxQ2G64RerankHint8(xm, &q2w, &lw_h8, vocab, sm_opt, s)).?;
                        defer own.drop(&q2_arg);
                        var q2_fast = (try h8l.greedyArgmaxQ2G64Fast(xm, &q2w, vocab, sm_opt, s)).?;
                        defer own.drop(&q2_fast);
                        try evalAll(&[_]mlx.mlx_array{ q2_arg, q2_fast });

                        var ref_q2_buf: [4]mtp.TopKCandidate = undefined;
                        try mtp.topKLogProbs(ref_q2_f32, 1, sm_abi, ref_q2_buf[0..@intCast(m)], s);

                        const q2_arg_ids = mlx.mlx_array_data_int32(q2_arg).?;
                        const q2_fast_ids = mlx.mlx_array_data_int32(q2_fast).?;
                        for (0..@intCast(m)) |mi| {
                            try testing.expectEqual(@as(i32, @intCast(ref_h8_buf[mi].tok)), q2_arg_ids[mi]);
                            try testing.expectEqual(@as(i32, @intCast(ref_q2_buf[mi].tok)), q2_fast_ids[mi]);
                        }
                    }
                }
            }
        }
    }

    // Timing A/B at full Qwen4 LM-head shape (vocab=248320, k=2048)
    const vocab_ab: c_int = 248320;
    const fmt_ab = tnx.hint8Format(@intCast(k)).?;
    var rk_q = mlx.mlx_array_new();
    defer own.drop(&rk_q);
    try mlx.check(mlx.mlx_random_key(&rk_q, 0x2601));
    var rk_s = mlx.mlx_array_new();
    defer own.drop(&rk_s);
    try mlx.check(mlx.mlx_random_key(&rk_s, 0x2602));
    var lo_q = mlx.mlx_array_new_int(-127);
    defer own.drop(&lo_q);
    var hi_q = mlx.mlx_array_new_int(127);
    defer own.drop(&hi_q);
    var lo_s = mlx.mlx_array_new_float(0.002);
    defer own.drop(&lo_s);
    var hi_s = mlx.mlx_array_new_float(0.02);
    defer own.drop(&hi_s);

    var ab_q = mlx.mlx_array_new();
    defer own.drop(&ab_q);
    try mlx.check(mlx.mlx_random_randint(&ab_q, lo_q, hi_q, &[_]c_int{ vocab_ab, k }, 2, .int8, rk_q, s));
    var ab_s = mlx.mlx_array_new();
    defer own.drop(&ab_s);
    try mlx.check(mlx.mlx_random_uniform(&ab_s, lo_s, hi_s, &[_]c_int{ @divExact(k, 256), vocab_ab }, 2, .float32, rk_s, s));
    try evalAll(&[_]mlx.mlx_array{ ab_q, ab_s });

    var ab_q2w = try tnx.hint8_decode.quantizeHint8ToQ2G64(ab_q, ab_s, s);
    defer ab_q2w.deinit();
    try evalAll(&[_]mlx.mlx_array{ ab_q2w.q, ab_q2w.s, ab_q2w.b });
    const ab_lw = h8l.LinearWeight{ .hint8 = .{ .q = ab_q, .s = ab_s, .fmt = fmt_ab, .rows = @intCast(vocab_ab), .cols = @intCast(k) } };

    const ab_iters: usize = 20;
    var ab_outs: [20]mlx.mlx_array = @splat(.{});
    defer freeSlice(&ab_outs);
    for ([_]c_int{ 1, 3 }) |m_ab| {
        var x_ab = try makeRandBf16(2650 + @as(u64, @intCast(m_ab)), &[_]c_int{ m_ab, k }, 0.3, s);
        defer own.drop(&x_ab);

        // Warmup
        {
            var w_tk = (try h8l.topKQ2G64RerankHint8(x_ab, &ab_q2w, &ab_lw, vocab_ab, 1, null, s)).?;
            defer w_tk.deinit();
            var w_rr = (try h8l.greedyArgmaxQ2G64RerankHint8(x_ab, &ab_q2w, &ab_lw, vocab_ab, null, s)).?;
            defer own.drop(&w_rr);
            var w_fst = (try h8l.greedyArgmaxQ2G64Fast(x_ab, &ab_q2w, vocab_ab, null, s)).?;
            defer own.drop(&w_fst);
            var w_h8 = (try h8l.greedyArgmaxHint8(x_ab, &ab_lw, null, s)).?;
            defer own.drop(&w_h8);
            try evalAll(&[_]mlx.mlx_array{ w_tk.ids, w_rr, w_fst, w_h8 });
        }

        const t_lse0 = nowNs();
        for (0..ab_iters) |i| {
            var res = (try h8l.topKQ2G64RerankHint8(x_ab, &ab_q2w, &ab_lw, vocab_ab, 1, null, s)).?;
            own.drop(&res.logprobs);
            ab_outs[i] = res.ids;
        }
        try evalAll(ab_outs[0..ab_iters]);
        freeSlice(&ab_outs);
        const ms_lse = @as(f64, @floatFromInt(nowNs() - t_lse0)) / (@as(f64, @floatFromInt(ab_iters)) * 1_000_000.0);

        const t_rr0 = nowNs();
        for (0..ab_iters) |i| ab_outs[i] = (try h8l.greedyArgmaxQ2G64RerankHint8(x_ab, &ab_q2w, &ab_lw, vocab_ab, null, s)).?;
        try evalAll(ab_outs[0..ab_iters]);
        freeSlice(&ab_outs);
        const ms_rr = @as(f64, @floatFromInt(nowNs() - t_rr0)) / (@as(f64, @floatFromInt(ab_iters)) * 1_000_000.0);

        const t_fst0 = nowNs();
        for (0..ab_iters) |i| ab_outs[i] = (try h8l.greedyArgmaxQ2G64Fast(x_ab, &ab_q2w, vocab_ab, null, s)).?;
        try evalAll(ab_outs[0..ab_iters]);
        freeSlice(&ab_outs);
        const ms_fst = @as(f64, @floatFromInt(nowNs() - t_fst0)) / (@as(f64, @floatFromInt(ab_iters)) * 1_000_000.0);

        const t_h80 = nowNs();
        for (0..ab_iters) |i| ab_outs[i] = (try h8l.greedyArgmaxHint8(x_ab, &ab_lw, null, s)).?;
        try evalAll(ab_outs[0..ab_iters]);
        freeSlice(&ab_outs);
        const ms_h8 = @as(f64, @floatFromInt(nowNs() - t_h80)) / (@as(f64, @floatFromInt(ab_iters)) * 1_000_000.0);

        std.debug.print("  LM-head Q2-G64 A/B (M={d}, V=248320, K=2048): topK_lse+rerank={d:.3}ms | greedy_rerank={d:.3}ms | greedy_fast_norerank={d:.3}ms | full_HINT8={d:.3}ms\n", .{ m_ab, ms_lse, ms_rr, ms_fst, ms_h8 });
    }

    // Decode Q4-G64 pre-rotated parity + timing A/B on [12288, 2048] and [2048, 4096] (M=1,3,4)
    {
        const alloc = std.heap.c_allocator;
        for ([_][2]c_int{ .{ 12288, 2048 }, .{ 2048, 4096 } }) |nk| {
            const n_dec = nk[0];
            const k_dec = nk[1];
            var w_raw = try makeRandBf16(2700 + @as(u64, @intCast(n_dec + k_dec)), &[_]c_int{ n_dec, k_dec }, 0.25, s);
            defer own.drop(&w_raw);
            const fmt_dec = tnx.hint8Format(@intCast(k_dec)).?;
            var qh8 = try tnx.quantizeI8(w_raw, fmt_dec, .w, s);
            defer qh8.deinit();
            var hw = h8l.Hint8Weight{ .q = qh8.q, .s = qh8.s, .fmt = fmt_dec, .rows = @intCast(n_dec), .cols = @intCast(k_dec) };
            defer if (hw.decode_q4) |*dq| dq.deinit();
            try h8l.buildDecodeQ4(&hw, s);
            const dq4 = &hw.decode_q4.?;
            try evalAll(&[_]mlx.mlx_array{ hw.q, hw.s, dq4.w, dq4.scales, dq4.biases });

            for ([_]c_int{ 1, 3, 4 }) |m_dec| {
                var x_dec = try makeRandBf16(2800 + @as(u64, @intCast(n_dec + m_dec)), &[_]c_int{ m_dec, k_dec }, 0.3, s);
                defer own.drop(&x_dec);
                var x_rot = try tnx.hint8_gemv.rotateHint8XWithDtype(x_dec, .bfloat16, s);
                defer own.drop(&x_rot);
                try evalAll(&[_]mlx.mlx_array{x_rot});

                var y_gemv = try tnx.hint8_decode.gemvQ4G64PreRotated(x_rot, dq4.w, dq4.scales, dq4.biases, .bfloat16, s);
                defer own.drop(&y_gemv);
                var y_mlx = mlx.mlx_array_new();
                defer own.drop(&y_mlx);
                try mlx.check(mlx.mlx_quantized_matmul(
                    &y_mlx,
                    x_rot,
                    dq4.w,
                    dq4.scales,
                    dq4.biases,
                    true,
                    mlx.mlx_optional_int.some(64),
                    mlx.mlx_optional_int.some(4),
                    "affine",
                    s,
                ));
                var y_h8 = try tnx.hint8_gemv.gemvHint8PreRotated(x_rot, hw.q, hw.s, .bfloat16, s);
                defer own.drop(&y_h8);

                const g_gemv = try readF32(y_gemv, s);
                defer alloc.free(g_gemv);
                const g_mlx = try readF32(y_mlx, s);
                defer alloc.free(g_mlx);
                const g_h8 = try readF32(y_h8, s);
                defer alloc.free(g_h8);
                try testing.expect(cosine(g_gemv, g_mlx) > 0.9999);
                try testing.expect(maxAbsDiff(g_gemv, g_mlx) < 0.1);
                try testing.expect(cosine(g_gemv, g_h8) > 0.985);

                // Warmup + timing A/B
                for (0..ab_iters) |i| ab_outs[i] = try tnx.hint8_decode.gemvQ4G64PreRotated(x_rot, dq4.w, dq4.scales, dq4.biases, .bfloat16, s);
                try evalAll(ab_outs[0..ab_iters]);
                freeSlice(&ab_outs);
                const t_q4g0 = nowNs();
                for (0..ab_iters) |i| ab_outs[i] = try tnx.hint8_decode.gemvQ4G64PreRotated(x_rot, dq4.w, dq4.scales, dq4.biases, .bfloat16, s);
                try evalAll(ab_outs[0..ab_iters]);
                freeSlice(&ab_outs);
                const ms_q4_gemv = @as(f64, @floatFromInt(nowNs() - t_q4g0)) / (@as(f64, @floatFromInt(ab_iters)) * 1_000_000.0);

                for (0..ab_iters) |i| {
                    var ym = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_quantized_matmul(&ym, x_rot, dq4.w, dq4.scales, dq4.biases, true, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", s));
                    ab_outs[i] = ym;
                }
                try evalAll(ab_outs[0..ab_iters]);
                freeSlice(&ab_outs);
                const t_mlx0 = nowNs();
                for (0..ab_iters) |i| {
                    var ym = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_quantized_matmul(&ym, x_rot, dq4.w, dq4.scales, dq4.biases, true, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", s));
                    ab_outs[i] = ym;
                }
                try evalAll(ab_outs[0..ab_iters]);
                freeSlice(&ab_outs);
                const ms_q4_mlx = @as(f64, @floatFromInt(nowNs() - t_mlx0)) / (@as(f64, @floatFromInt(ab_iters)) * 1_000_000.0);

                for (0..ab_iters) |i| ab_outs[i] = try tnx.hint8_gemv.gemvHint8PreRotated(x_rot, hw.q, hw.s, .bfloat16, s);
                try evalAll(ab_outs[0..ab_iters]);
                freeSlice(&ab_outs);
                const t_h8d0 = nowNs();
                for (0..ab_iters) |i| ab_outs[i] = try tnx.hint8_gemv.gemvHint8PreRotated(x_rot, hw.q, hw.s, .bfloat16, s);
                try evalAll(ab_outs[0..ab_iters]);
                freeSlice(&ab_outs);
                const ms_h8d = @as(f64, @floatFromInt(nowNs() - t_h8d0)) / (@as(f64, @floatFromInt(ab_iters)) * 1_000_000.0);

                std.debug.print("  Decode Q4-G64 A/B (M={d}, N={d}, K={d}): gemvQ4G64PreRotated={d:.3}ms | mlx_qmm={d:.3}ms | gemvHint8PreRotated={d:.3}ms\n", .{ m_dec, n_dec, k_dec, ms_q4_gemv, ms_q4_mlx, ms_h8d });
            }
        }
    }
}

test "gpu-q4h8: qsa prefill paired nax parity (seq=128, hist=256)" {
    if (mlx.noGpuBackend() or !tnx.nax()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    const c_setenv = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };

    const seq: c_int = 128;
    const hist: c_int = 256;
    const kv_len: c_int = hist + seq;
    const ratio: c_int = 4;
    const nb: c_int = @divTrunc(kv_len, ratio);
    const topk: c_int = 32;
    const hq: c_int = 16;
    const hkv: c_int = 2;
    const hd: c_int = 256;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    var q = try makeRandBf16(0x6A01, &[_]c_int{ 1, hq, seq, hd }, 0.5, s);
    defer own.drop(&q);
    var k = try makeRandBf16(0x6A02, &[_]c_int{ 1, hkv, kv_len, hd }, 0.5, s);
    defer own.drop(&k);
    var v = try makeRandBf16(0x6A03, &[_]c_int{ 1, hkv, kv_len, hd }, 0.5, s);
    defer own.drop(&v);
    var q_idx = try makeRandBf16(0x6A04, &[_]c_int{ 1, 4, seq, 128 }, 0.5, s);
    defer own.drop(&q_idx);
    var p_idx = try makeRandBf16(0x6A05, &[_]c_int{ 1, nb, 128 }, 0.5, s);
    defer own.drop(&p_idx);

    var sc = try tnx.qsa.qsaScoreFused(q_idx, p_idx, s);
    defer own.drop(&sc);
    var blk = try tnx.qsa.qsaSelectTopBlocks(sc, hist, seq, nb, ratio, topk, s);
    defer own.drop(&blk);

    _ = c_setenv.setenv("TNX_QSA_PAIRED_NAX", "1", 1);
    var out_k20 = try tnx.qsa.qsaGatherSdpaPrefill(q, k, v, blk, hist, ratio, scale, s);
    defer own.drop(&out_k20);

    _ = c_setenv.setenv("TNX_QSA_PAIRED_NAX", "0", 1);
    var out_k5 = try tnx.qsa.qsaGatherSdpaPrefill(q, k, v, blk, hist, ratio, scale, s);
    defer own.drop(&out_k5);
    _ = c_setenv.unsetenv("TNX_QSA_PAIRED_NAX");

    const cpu_dev = mlx.mlx_device_new_type(.cpu, 0);
    defer _ = mlx.mlx_device_free(cpu_dev);
    const cpu_stream = mlx.mlx_stream_new_device(cpu_dev);
    defer _ = mlx.mlx_stream_free(cpu_stream);
    var out_ref = try tnx.qsa.qsaGatherSdpaPrefill(q, k, v, blk, hist, ratio, scale, cpu_stream);
    defer own.drop(&out_ref);

    const g20 = try readF32(out_k20, s);
    defer alloc.free(g20);
    const g5 = try readF32(out_k5, s);
    defer alloc.free(g5);
    const gref = try readF32(out_ref, s);
    defer alloc.free(gref);

    try testing.expect(maxAbsDiff(g20, g5) <= 2.0e-2);
    try testing.expect(maxAbsDiff(g20, gref) <= 2.0e-2);
}

test "gpu-q4h8: prefill HC no-n4 (hcNormQuantPrefillNoN4 + hcUpMixPrefillFromH) parity (M=64, M=77)" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const hc_cnt: c_int = 4;
    const hidden: c_int = 2048;
    const k_w: c_int = hc_cnt * hidden;
    const low: c_int = 256;
    const eps: f32 = 1e-6;

    var nw = try makeRandBf16(0x5101, &[_]c_int{ hc_cnt, hidden }, 0.4, s);
    defer own.drop(&nw);
    var dw_bf = try makeRandBf16(0x5102, &[_]c_int{ low, k_w }, 0.05, s);
    defer own.drop(&dw_bf);
    var uw_bf = try makeRandBf16(0x5103, &[_]c_int{ k_w, low }, 0.1, s);
    defer own.drop(&uw_bf);
    var iw_nk = try makeRandBf16(0x5104, &[_]c_int{ hc_cnt, k_w }, 0.05, s);
    defer own.drop(&iw_nk);
    var iw_kn = mlx.mlx_array_new();
    defer own.drop(&iw_kn);
    try mlx.check(mlx.mlx_transpose(&iw_kn, iw_nk, s));
    var iw_t = mlx.mlx_array_new();
    defer own.drop(&iw_t);
    try mlx.check(mlx.mlx_contiguous(&iw_t, iw_kn, true, s));

    const fmt_dn = tnx.hint8Format(@intCast(k_w)).?;
    var q_dn = try tnx.quantizeI8(dw_bf, fmt_dn, .w, s);
    defer q_dn.deinit();
    var q_up = try tnx.quantizeI8(uw_bf, tnx.hint8Format(@intCast(low)).?, .w, s);
    defer q_up.deinit();

    for ([_]struct { m_pf: c_int, with_write: bool, with_inj: bool }{
        .{ .m_pf = 64, .with_write = false, .with_inj = true },
        .{ .m_pf = 64, .with_write = true, .with_inj = true },
        .{ .m_pf = 64, .with_write = true, .with_inj = false },
        .{ .m_pf = 77, .with_write = false, .with_inj = true },
        .{ .m_pf = 77, .with_write = true, .with_inj = true },
        .{ .m_pf = 77, .with_write = false, .with_inj = false },
    }) |tc| {
        const m_pf = tc.m_pf;
        const blk_cfg = tnx.blockConfigFor(fmt_dn, m_pf, low, k_w).?;
        var h0 = try makeRandBf16(0x5500 + @as(u64, @intCast(m_pf)), &[_]c_int{ 1, m_pf, k_w }, 0.3, s);
        defer own.drop(&h0);
        var pout = try makeRandBf16(0x5600 + @as(u64, @intCast(m_pf)), &[_]c_int{ 1, m_pf, hidden }, 0.25, s);
        defer own.drop(&pout);
        var pinj = try makeRandBf16(0x5700 + @as(u64, @intCast(m_pf)), &[_]c_int{ 1, m_pf, hc_cnt, 1 }, 0.5, s);
        defer own.drop(&pinj);

        const iw_arg: ?mlx.mlx_array = if (tc.with_inj) iw_t else null;
        const po_arg: ?mlx.mlx_array = if (tc.with_write) pout else null;
        const pi_arg: ?mlx.mlx_array = if (tc.with_write) pinj else null;

        var nq_leg = try tnx.qwen4.hc.hcNormQuantPrefill(h0, nw, iw_arg, po_arg, pi_arg, hc_cnt, hidden, m_pf, eps, s);
        defer nq_leg.deinit();
        var dn_leg = try tnx.gemmI8Block(nq_leg.xq, q_dn.q, nq_leg.xs, q_dn.s, blk_cfg, .bfloat16, s);
        defer own.drop(&dn_leg);
        var sq_leg = try tnx.qwen4.hc.hcSiluQuantRf(dn_leg, m_pf, s);
        defer sq_leg.deinit();
        var mix_leg = try tnx.qwen4.hc.hcUpMixPrefill(sq_leg.act_q, sq_leg.act_s, q_up.q, q_up.s, nq_leg.n4, hc_cnt, hidden, m_pf, s);
        defer own.drop(&mix_leg);

        var nq_nn4 = try tnx.qwen4.hc.hcNormQuantPrefillNoN4(h0, nw, iw_arg, po_arg, pi_arg, hc_cnt, hidden, m_pf, eps, s);
        defer nq_nn4.deinit();
        const h_cur = if (nq_nn4.h_next.ctx != null) nq_nn4.h_next else h0;
        var dn_nn4 = try tnx.gemmI8Block(nq_nn4.xq, q_dn.q, nq_nn4.xs, q_dn.s, blk_cfg, .bfloat16, s);
        defer own.drop(&dn_nn4);
        var sq_nn4 = try tnx.qwen4.hc.hcSiluQuantRf(dn_nn4, m_pf, s);
        defer sq_nn4.deinit();
        var mix_nn4 = try tnx.qwen4.hc.hcUpMixPrefillFromH(sq_nn4.act_q, sq_nn4.act_s, q_up.q, q_up.s, h_cur, nw, nq_nn4.inv_rms, hc_cnt, hidden, m_pf, s);
        defer own.drop(&mix_nn4);

        const a_mix = try readF32(mix_nn4, s);
        defer std.heap.c_allocator.free(a_mix);
        const b_mix = try readF32(mix_leg, s);
        defer std.heap.c_allocator.free(b_mix);
        try testing.expect(maxAbsDiff(a_mix, b_mix) < 1e-3);

        if (tc.with_inj) {
            const a_inj = try readF32(nq_nn4.inj, s);
            defer std.heap.c_allocator.free(a_inj);
            const b_inj = try readF32(nq_leg.inj, s);
            defer std.heap.c_allocator.free(b_inj);
            try testing.expect(maxAbsDiff(a_inj, b_inj) < 1e-3);
        }
        if (tc.with_write) {
            const a_h = try readF32(nq_nn4.h_next, s);
            defer std.heap.c_allocator.free(a_h);
            const b_h = try readF32(nq_leg.h_next, s);
            defer std.heap.c_allocator.free(b_h);
            try testing.expect(maxAbsDiff(a_h, b_h) < 1e-3);
        }
    }
}

test "gpu-q4h8: gdnChunkWyPrefill matches stock GDN kernel (B=1, S=128/256, hk=4, hv=8)" {
    if (mlx.noGpuBackend() or !tnx.nax()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;
    const gdn_kernels = kit.blocks.gdn.kernels;

    const B: c_int = 1;
    const hk: c_int = 4;
    const hv: c_int = 8;
    const dk: c_int = 128;
    const dv: c_int = 128;

    for ([_]c_int{ 128, 256 }) |seq_len| {
        var q = try makeRandBf16(101 + @as(u64, @intCast(seq_len)), &[_]c_int{ B, seq_len, hk, dk }, 0.1, s);
        defer own.drop(&q);
        var k = try makeRandBf16(202 + @as(u64, @intCast(seq_len)), &[_]c_int{ B, seq_len, hk, dk }, 0.1, s);
        defer own.drop(&k);
        var v = try makeRandBf16(303 + @as(u64, @intCast(seq_len)), &[_]c_int{ B, seq_len, hv, dv }, 0.5, s);
        defer own.drop(&v);

        var a_g = try makeRandBf16(404 + @as(u64, @intCast(seq_len)), &[_]c_int{ B, seq_len, hv }, 1.0, s);
        defer own.drop(&a_g);
        var g = mlx.mlx_array_new();
        defer own.drop(&g);
        try mlx.check(mlx.mlx_sigmoid(&g, a_g, s));

        var a_b = try makeRandBf16(505 + @as(u64, @intCast(seq_len)), &[_]c_int{ B, seq_len, hv }, 1.0, s);
        defer own.drop(&a_b);
        var beta = mlx.mlx_array_new();
        defer own.drop(&beta);
        try mlx.check(mlx.mlx_sigmoid(&beta, a_b, s));

        for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |st_dt| {
            var ssm_bf = try makeRandBf16(606 + @as(u64, @intCast(seq_len)), &[_]c_int{ B, hv, dv, dk }, 0.25, s);
            defer own.drop(&ssm_bf);
            var ssm_in = mlx.mlx_array_new();
            defer own.drop(&ssm_in);
            try mlx.check(mlx.mlx_astype(&ssm_in, ssm_bf, st_dt, s));

            var g_st = mlx.mlx_array_new();
            defer own.drop(&g_st);
            try mlx.check(mlx.mlx_astype(&g_st, g, st_dt, s));

            var wy = try tnx.qwen4.gdn_chunk.gdnChunkWyPrefill(q, k, v, g_st, beta, ssm_in, .bfloat16, s);
            defer wy.deinit();

            var t_scalar = mlx.mlx_array_new_int(seq_len);
            defer own.drop(&t_scalar);
            const kcfg = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(kcfg);
            const y_sh = [_]c_int{ B, seq_len, hv, dv };
            const st_sh = [_]c_int{ B, hv, dv, dk };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &y_sh, 4, .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &st_sh, 4, st_dt));
            try gdn_kernels.gdnSetGrid(kcfg, .stock, dv, hv, B);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "InT", .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "StT", st_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "OutT", .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "Dk", dk));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "Dv", dv));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "Hk", hk));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "Hv", hv));

            const ins = [_]mlx.mlx_array{ q, k, v, g_st, beta, ssm_in, t_scalar };
            const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
            defer _ = mlx.mlx_vector_array_free(iv);
            const kern = try gdn_kernels.gdnRouteKernel(.stock, 0, false);
            var ov = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ov);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, s));
            var y_ref = mlx.mlx_array_new();
            defer own.drop(&y_ref);
            var ssm_ref = mlx.mlx_array_new();
            defer own.drop(&ssm_ref);
            try mlx.check(mlx.mlx_vector_array_get(&y_ref, ov, 0));
            try mlx.check(mlx.mlx_vector_array_get(&ssm_ref, ov, 1));

            const gy = try readF32(wy.y, s);
            defer alloc.free(gy);
            const ry = try readF32(y_ref, s);
            defer alloc.free(ry);
            const gs = try readF32(wy.ssm_state, s);
            defer alloc.free(gs);
            const rs = try readF32(ssm_ref, s);
            defer alloc.free(rs);

            try testing.expect(cosine(gy, ry) > 0.999);
            try testing.expect(maxAbsDiff(gy, ry) < 2e-2);
            try testing.expect(cosine(gs, rs) > 0.999);
            try testing.expect(maxAbsDiff(gs, rs) < 2e-2);
        }
    }
    try tnx.qwen4.gdn_chunk.runParityTests(s);
}

test "gpu-q4h8: direct HINT4L-M8 Stage1SwigluQuant + Stage2Scatter parity vs unpacked HINT8 (M=64,128)" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    const e: c_int = 16;
    const inter: c_int = 512;
    const k_dim: c_int = 2048;
    const topk: c_int = 8;
    const nb_k = @divExact(k_dim, 256);
    const nb_i = @divExact(inter, 256);
    var prng = std.Random.DefaultPrng.init(0x5A11_2026);
    const rnd = prng.random();

    const gu_w_buf = try alloc.alloc(u8, @intCast(e * 2 * inter * @divExact(k_dim, 2)));
    defer alloc.free(gu_w_buf);
    const dn_w_buf = try alloc.alloc(u8, @intCast(e * k_dim * @divExact(inter, 2)));
    defer alloc.free(dn_w_buf);
    for (gu_w_buf) |*b| b.* = rnd.int(u8);
    for (dn_w_buf) |*b| b.* = rnd.int(u8);

    const gu_m_buf = try alloc.alloc(u8, @intCast(e * 2 * inter * @divExact(k_dim, 16)));
    defer alloc.free(gu_m_buf);
    const dn_m_buf = try alloc.alloc(u8, @intCast(e * k_dim * @divExact(inter, 16)));
    defer alloc.free(dn_m_buf);
    for (gu_m_buf) |*b| b.* = rnd.int(u8);
    for (dn_m_buf) |*b| b.* = rnd.int(u8);

    const gu_s_buf = try alloc.alloc(f32, @intCast(e * 2 * inter * nb_k));
    defer alloc.free(gu_s_buf);
    const dn_s_buf = try alloc.alloc(f32, @intCast(e * k_dim * nb_i));
    defer alloc.free(dn_s_buf);
    for (gu_s_buf) |*v| v.* = (0.4 + rnd.float(f32)) / 256.0;
    for (dn_s_buf) |*v| v.* = (0.4 + rnd.float(f32)) / 256.0;

    var gu_q = mlx.mlx_array_new_data(gu_w_buf.ptr, &[_]c_int{ e, 2 * inter, @divExact(k_dim, 2) }, 3, .uint8);
    defer own.drop(&gu_q);
    var dn_q = mlx.mlx_array_new_data(dn_w_buf.ptr, &[_]c_int{ e, k_dim, @divExact(inter, 2) }, 3, .uint8);
    defer own.drop(&dn_q);
    var gu_m = mlx.mlx_array_new_data(gu_m_buf.ptr, &[_]c_int{ e, 2 * inter, @divExact(k_dim, 16) }, 3, .uint8);
    defer own.drop(&gu_m);
    var dn_m = mlx.mlx_array_new_data(dn_m_buf.ptr, &[_]c_int{ e, k_dim, @divExact(inter, 16) }, 3, .uint8);
    defer own.drop(&dn_m);
    var gu_s = mlx.mlx_array_new_data(gu_s_buf.ptr, &[_]c_int{ e, 2 * inter, nb_k }, 3, .float32);
    defer own.drop(&gu_s);
    var dn_s = mlx.mlx_array_new_data(dn_s_buf.ptr, &[_]c_int{ e, k_dim, nb_i }, 3, .float32);
    defer own.drop(&dn_s);

    var gu_i8 = try tnx.hint4l.moe.unpackHint4lMoeToI8(gu_q, gu_m, e, 2 * inter, k_dim, 16, s);
    defer own.drop(&gu_i8);
    var dn_i8 = try tnx.hint4l.moe.unpackHint4lMoeToI8(dn_q, dn_m, e, k_dim, inter, 16, s);
    defer own.drop(&dn_i8);

    const fmt_k = tnx.hint8Format(@intCast(k_dim)).?;
    for ([_]c_int{ 64, 128 }) |m| {
        const total_pairs = m * topk;
        var x_bf = try makeRandBf16(@intCast(9100 + m), &[_]c_int{ m, k_dim }, 1.0, s);
        defer own.drop(&x_bf);
        var qx = try tnx.quantizeI8(x_bf, fmt_k, .x, s);
        defer qx.deinit();

        const ibuf = try alloc.alloc(u32, @intCast(total_pairs));
        defer alloc.free(ibuf);
        const sbuf = try alloc.alloc(f32, @intCast(total_pairs));
        defer alloc.free(sbuf);
        for (0..@intCast(m)) |tok| {
            var sw: f32 = 0.0;
            for (0..@intCast(topk)) |ti| {
                ibuf[tok * @as(usize, @intCast(topk)) + ti] = @intCast((tok * 5 + ti * 3) % @as(usize, @intCast(e)));
                sbuf[tok * @as(usize, @intCast(topk)) + ti] = 0.1 + 0.05 * @as(f32, @floatFromInt(ti));
                sw += sbuf[tok * @as(usize, @intCast(topk)) + ti];
            }
            for (0..@intCast(topk)) |ti| sbuf[tok * @as(usize, @intCast(topk)) + ti] /= sw;
        }
        var inds = mlx.mlx_array_new_data(ibuf.ptr, &[_]c_int{total_pairs}, 1, .uint32);
        defer own.drop(&inds);
        var sc_f = mlx.mlx_array_new_data(sbuf.ptr, &[_]c_int{total_pairs}, 1, .float32);
        defer own.drop(&sc_f);
        var sc = mlx.mlx_array_new();
        defer own.drop(&sc);
        try mlx.check(mlx.mlx_astype(&sc, sc_f, .bfloat16, s));

        var rt = try tnx.hint8_moe_fused.moeRouteTilesB256(inds, total_pairs, e, topk, s);
        defer rt.deinit();

        var qa_ref = try tnx.hint8_moe_fused.coopGemmStage1SwigluQuantB256(qx.q, gu_i8, qx.s, gu_s, rt.tiles, rt.count, rt.rmap, total_pairs, rt.max_tiles, inter, k_dim, true, s);
        defer qa_ref.deinit();
        var y_ref = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256(qa_ref.q, dn_i8, qa_ref.s, dn_s, rt.tiles, rt.count, rt.order, sc, total_pairs, rt.max_tiles, k_dim, inter, m, topk, .bfloat16, s);
        defer own.drop(&y_ref);

        var qa_dir = try tnx.hint4l.moe.coopGemmHint4lStage1SwigluQuantB256(qx.q, gu_q, gu_m, qx.s, gu_s, rt.tiles, rt.count, rt.rmap, total_pairs, rt.max_tiles, inter, k_dim, true, 16, s);
        defer qa_dir.deinit();
        var y_dir = try tnx.hint4l.moe.coopGemmHint4lStage2ScatterB256(qa_dir.q, dn_q, dn_m, qa_dir.s, dn_s, rt.tiles, rt.count, rt.order, sc, total_pairs, rt.max_tiles, k_dim, inter, m, topk, 16, .bfloat16, s);
        defer own.drop(&y_dir);

        const r_f = try readF32(y_ref, s);
        defer alloc.free(r_f);
        const d_f = try readF32(y_dir, s);
        defer alloc.free(d_f);
        try testing.expect(cosine(r_f, d_f) > 0.9999);
    }
}

test "gpu-q4h8: Wave 87A HC_MODE=15 HC_WITH_WRITE=2 (moeHcFuse) parity and timing" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const prev_mf = std.c.getenv("TNX_HC_MEGA_FAST");
    const prev_m1 = std.c.getenv("TNX_HC_MEGA_1PASS");
    const prev_bm = std.c.getenv("TNX_HC_MEGA_FAST_BM");
    const prev_pf = std.c.getenv("TNX_HC_MEGA_PART_F16");
    _ = c_env.setenv("TNX_HC_MEGA_FAST", "1", 1);
    _ = c_env.setenv("TNX_HC_MEGA_1PASS", "1", 1);
    _ = c_env.setenv("TNX_HC_MEGA_FAST_BM", "32", 1);
    _ = c_env.setenv("TNX_HC_MEGA_PART_F16", "1", 1);
    defer {
        if (prev_mf) |v| _ = c_env.setenv("TNX_HC_MEGA_FAST", v, 1) else _ = c_env.unsetenv("TNX_HC_MEGA_FAST");
        if (prev_m1) |v| _ = c_env.setenv("TNX_HC_MEGA_1PASS", v, 1) else _ = c_env.unsetenv("TNX_HC_MEGA_1PASS");
        if (prev_bm) |v| _ = c_env.setenv("TNX_HC_MEGA_FAST_BM", v, 1) else _ = c_env.unsetenv("TNX_HC_MEGA_FAST_BM");
        if (prev_pf) |v| _ = c_env.setenv("TNX_HC_MEGA_PART_F16", v, 1) else _ = c_env.unsetenv("TNX_HC_MEGA_PART_F16");
    }

    const hc_cnt: c_int = 4;
    const hidden: c_int = 2048;
    const k_w: c_int = hc_cnt * hidden;
    const eps: f32 = 1e-6;

    var norm_w = try makeRandBf16(8701, &[_]c_int{ hc_cnt, hidden }, 0.5, s);
    defer own.drop(&norm_w);
    var inj_w = try makeRandBf16(8702, &[_]c_int{ k_w, hc_cnt }, 0.05, s);
    defer own.drop(&inj_w);
    var down_lw = try makeHint8Linear(8703, 256, k_w, s);
    defer down_lw.deinit();

    for ([_]c_int{ 64, 77, 1340, 8192 }) |m| {
        var h_in = try makeRandBf16(@intCast(8710 + m), &[_]c_int{ 1, m, k_w }, 0.25, s);
        defer own.drop(&h_in);
        var r_bf = try makeRandBf16(@intCast(8720 + m), &[_]c_int{ m, hidden }, 0.25, s);
        defer own.drop(&r_bf);
        var routed_f32 = mlx.mlx_array_new();
        defer own.drop(&routed_f32);
        try mlx.check(mlx.mlx_astype(&routed_f32, r_bf, .float32, s));
        var shared_bf = try makeRandBf16(@intCast(8730 + m), &[_]c_int{ m, hidden }, 0.25, s);
        defer own.drop(&shared_bf);
        var sg_bf = try makeRandBf16(@intCast(8740 + m), &[_]c_int{ m, 1 }, 0.8, s);
        defer own.drop(&sg_bf);
        var prev_inj = try makeRandBf16(@intCast(8750 + m), &[_]c_int{ 1, m, hc_cnt, 1 }, 0.5, s);
        defer own.drop(&prev_inj);

        var merged_2d = try tnx.hint8_moe_fused.moeAddSharedGate(routed_f32, shared_bf, sg_bf, m, hidden, .bfloat16, s);
        defer own.drop(&merged_2d);
        var merged_3d = mlx.mlx_array_new();
        defer own.drop(&merged_3d);
        try mlx.check(mlx.mlx_reshape(&merged_3d, merged_2d, &[_]c_int{ 1, m, hidden }, 3, s));

        for ([_]bool{ true, false }) |with_inj| {
            const iw_opt: ?mlx.mlx_array = if (with_inj) inj_w else null;
            var ref = try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefill(h_in, norm_w, down_lw.hint8.q, down_lw.hint8.s, iw_opt, merged_3d, prev_inj, hc_cnt, hidden, m, eps, s);
            defer ref.deinit();
            var fus = try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefillMoeFused(h_in, norm_w, down_lw.hint8.q, down_lw.hint8.s, iw_opt, routed_f32, shared_bf, sg_bf, prev_inj, hc_cnt, hidden, m, eps, s);
            defer fus.deinit();

            const hn_r = try readF32(ref.h_next, s);
            defer alloc.free(hn_r);
            const hn_f = try readF32(fus.h_next, s);
            defer alloc.free(hn_f);
            try testing.expect(cosine(hn_r, hn_f) >= 0.99999);

            const ir_r = try readF32(ref.inv_rms, s);
            defer alloc.free(ir_r);
            const ir_f = try readF32(fus.inv_rms, s);
            defer alloc.free(ir_f);
            try testing.expect(cosine(ir_r, ir_f) >= 0.99999);

            const aq_r = try readF32(ref.act_q, s);
            defer alloc.free(aq_r);
            const aq_f = try readF32(fus.act_q, s);
            defer alloc.free(aq_f);
            try testing.expect(cosine(aq_r, aq_f) >= 0.99999);

            if (with_inj) {
                const ij_r = try readF32(ref.inj, s);
                defer alloc.free(ij_r);
                const ij_f = try readF32(fus.inj, s);
                defer alloc.free(ij_f);
                try testing.expect(cosine(ij_r, ij_f) >= 0.99999);
            }
        }
    }

    if (std.c.getenv("QWEN4_ROOFLINE") != null) {
        for ([_]c_int{ 8192, 17724 }) |mb| {
            var h_in = try makeRandBf16(@intCast(8810 + mb), &[_]c_int{ 1, mb, k_w }, 0.25, s);
            defer own.drop(&h_in);
            var r_bf = try makeRandBf16(@intCast(8820 + mb), &[_]c_int{ mb, hidden }, 0.25, s);
            defer own.drop(&r_bf);
            var routed_f32 = mlx.mlx_array_new();
            defer own.drop(&routed_f32);
            try mlx.check(mlx.mlx_astype(&routed_f32, r_bf, .float32, s));
            var shared_bf = try makeRandBf16(@intCast(8830 + mb), &[_]c_int{ mb, hidden }, 0.25, s);
            defer own.drop(&shared_bf);
            var sg_bf = try makeRandBf16(@intCast(8840 + mb), &[_]c_int{mb}, 0.8, s);
            defer own.drop(&sg_bf);
            var prev_inj = try makeRandBf16(@intCast(8850 + mb), &[_]c_int{ 1, mb, hc_cnt, 1 }, 0.5, s);
            defer own.drop(&prev_inj);

            try evalAll(&[_]mlx.mlx_array{ h_in, routed_f32, shared_bf, sg_bf, prev_inj });
            // Warmup
            {
                var mg = try tnx.hint8_moe_fused.moeAddSharedGate(routed_f32, shared_bf, sg_bf, mb, hidden, .bfloat16, s);
                defer own.drop(&mg);
                var ref = try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefill(h_in, norm_w, down_lw.hint8.q, down_lw.hint8.s, inj_w, mg, prev_inj, hc_cnt, hidden, mb, eps, s);
                defer ref.deinit();
                var fus = try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefillMoeFused(h_in, norm_w, down_lw.hint8.q, down_lw.hint8.s, inj_w, routed_f32, shared_bf, sg_bf, prev_inj, hc_cnt, hidden, mb, eps, s);
                defer fus.deinit();
                try evalAll(&[_]mlx.mlx_array{ ref.act_q, fus.act_q });
            }
            var t_sep: f64 = 1e9;
            var t_fus: f64 = 1e9;
            for (0..4) |_| {
                {
                    var clk = RooflineClock.begin();
                    var mg = try tnx.hint8_moe_fused.moeAddSharedGate(routed_f32, shared_bf, sg_bf, mb, hidden, .bfloat16, s);
                    defer own.drop(&mg);
                    var ref = try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefill(h_in, norm_w, down_lw.hint8.q, down_lw.hint8.s, inj_w, mg, prev_inj, hc_cnt, hidden, mb, eps, s);
                    defer ref.deinit();
                    clk.markEncode();
                    try evalAll(&[_]mlx.mlx_array{ ref.h_next, ref.inv_rms, ref.act_q, ref.act_s, ref.inj });
                    const smp = clk.finish(1);
                    if (smp.call_ms < t_sep) t_sep = smp.call_ms;
                }
                {
                    var clk = RooflineClock.begin();
                    var fus = try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefillMoeFused(h_in, norm_w, down_lw.hint8.q, down_lw.hint8.s, inj_w, routed_f32, shared_bf, sg_bf, prev_inj, hc_cnt, hidden, mb, eps, s);
                    defer fus.deinit();
                    clk.markEncode();
                    try evalAll(&[_]mlx.mlx_array{ fus.h_next, fus.inv_rms, fus.act_q, fus.act_s, fus.inj });
                    const smp = clk.finish(1);
                    if (smp.call_ms < t_fus) t_fus = smp.call_ms;
                }
            }
            std.debug.print("  [w87a moe-hc S={d}] sep(add+hc15)={d:.3}ms (38x={d:.2}ms) | fused(hc15_w2)={d:.3}ms (38x={d:.2}ms)\n", .{
                mb, t_sep, t_sep * 38.0, t_fus, t_fus * 38.0,
            });
        }
    }
    std.debug.print("gpu-q4h8: Wave 87A HC_MODE=15 HC_WITH_WRITE=2 parity -> ok\n", .{});
}

test "gpu-q4h8: Wave 87B PLE_MODE=3/4 V2 parity and S=17724 timing" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    const hc_cnt: c_int = 4;
    const hidden: c_int = 2048;
    const c_tot: c_int = hc_cnt * hidden;
    const k_size: c_int = 4;
    const dilation: c_int = 3;
    const state_len: c_int = (k_size - 1) * dilation;
    const eps: f32 = 1e-6;

    var nk = try makeRandBf16(8901, &[_]c_int{ hc_cnt, hidden }, 0.4, s);
    defer own.drop(&nk);
    var nq = try makeRandBf16(8902, &[_]c_int{ hc_cnt, hidden }, 0.4, s);
    defer own.drop(&nq);
    var nc = try makeRandBf16(8903, &[_]c_int{ hc_cnt, hidden }, 0.4, s);
    defer own.drop(&nc);
    var cw = try makeRandBf16(8904, &[_]c_int{ c_tot, k_size, 1 }, 0.25, s);
    defer own.drop(&cw);

    for ([_]c_int{ 17, 65, 1340, 8192 }) |seq| {
        var j_out = try makeRandBf16(@intCast(8910 + seq), &[_]c_int{ 1, seq, (hc_cnt + 1) * hidden }, 0.2, s);
        defer own.drop(&j_out);
        var stream = try makeRandBf16(@intCast(8920 + seq), &[_]c_int{ 1, seq, c_tot }, 0.2, s);
        defer own.drop(&stream);
        var po = try makeRandBf16(@intCast(8930 + seq), &[_]c_int{ 1, seq, hidden }, 0.2, s);
        defer own.drop(&po);
        var pi = try makeRandBf16(@intCast(8940 + seq), &[_]c_int{ 1, seq, hc_cnt, 1 }, 0.5, s);
        defer own.drop(&pi);
        var prev_st = try makeRandBf16(@intCast(8950 + seq), &[_]c_int{ 1, state_len, c_tot }, 0.2, s);
        defer own.drop(&prev_st);

        for ([_]bool{ false, true }) |has_write| {
            var stream_w: mlx.mlx_array = .{};
            defer own.drop(&stream_w);
            var stream_v1 = stream;
            if (has_write) {
                const tmp_cfg: cfg_mod.Config = .{ .hc_count = @intCast(hc_cnt), .hidden_size = @intCast(hidden) };
                stream_w = try hc.hcWrite(&tmp_cfg, stream, po, pi, 1, seq, s);
                stream_v1 = stream_w;
            }
            for ([_]bool{ false, true }) |has_prev| {
                const p_opt: ?mlx.mlx_array = if (has_prev) prev_st else null;
                var gn1 = try tnx.qwen4.ple.pleGateNormJoined(j_out, stream_v1, nk, nq, nc, hc_cnt, hidden, 1, seq, eps, s);
                defer gn1.deinit();
                var ca1 = try tnx.qwen4.ple.pleDilatedConvAdd(p_opt, gn1.gvn, gn1.gv, stream_v1, cw, 1, seq, c_tot, k_size, dilation, s);
                defer ca1.deinit();

                const po_opt: ?mlx.mlx_array = if (has_write) po else null;
                const pi_opt: ?mlx.mlx_array = if (has_write) pi else null;
                var gn2 = try tnx.qwen4.ple.pleGateNormJoinedV2(j_out, stream, po_opt, pi_opt, nk, nq, nc, hc_cnt, hidden, 1, seq, eps, s);
                defer gn2.deinit();
                var ca2 = try tnx.qwen4.ple.pleDilatedConvAddV2(p_opt, gn2.gvn, gn2.gv, cw, 1, seq, c_tot, k_size, dilation, s);
                defer ca2.deinit();

                const o1 = try readF32(ca1.out, s);
                defer alloc.free(o1);
                const o2 = try readF32(ca2.out, s);
                defer alloc.free(o2);
                const cos_o = cosine(o1, o2);
                const max_o = maxAbsDiff(o1, o2);

                const s1 = try readF32(ca1.new_state, s);
                defer alloc.free(s1);
                const s2 = try readF32(ca2.new_state, s);
                defer alloc.free(s2);
                const cos_s = cosine(s1, s2);
                const max_s = maxAbsDiff(s1, s2);
                if (cos_o < 0.9999 or cos_s < 0.99999) {
                    std.debug.print("  [w87b-diag seq={d} write={any} prev={any}] cos_o={d:.6} max_o={d:.4} cos_s={d:.6} max_s={d:.4}\n", .{
                        seq, has_write, has_prev, cos_o, max_o, cos_s, max_s,
                    });
                }
                try testing.expect(cos_o >= 0.9999);
                try testing.expect(cos_s >= 0.99999);
            }
        }
    }

    if (std.c.getenv("QWEN4_ROOFLINE") != null) {
        const mb: c_int = 17724;
        var j_out = try makeRandBf16(8991, &[_]c_int{ 1, mb, (hc_cnt + 1) * hidden }, 0.2, s);
        defer own.drop(&j_out);
        var stream = try makeRandBf16(8992, &[_]c_int{ 1, mb, c_tot }, 0.2, s);
        defer own.drop(&stream);
        var po = try makeRandBf16(8993, &[_]c_int{ 1, mb, hidden }, 0.2, s);
        defer own.drop(&po);
        var pi = try makeRandBf16(8994, &[_]c_int{ 1, mb, hc_cnt, 1 }, 0.5, s);
        defer own.drop(&pi);
        const tmp_cfg: cfg_mod.Config = .{ .hc_count = @intCast(hc_cnt), .hidden_size = @intCast(hidden) };
        try evalAll(&[_]mlx.mlx_array{ j_out, stream, po, pi, nk, nq, nc, cw });

        // Warmup
        {
            var hw = try hc.hcWrite(&tmp_cfg, stream, po, pi, 1, mb, s);
            defer own.drop(&hw);
            var gn1 = try tnx.qwen4.ple.pleGateNormJoined(j_out, hw, nk, nq, nc, hc_cnt, hidden, 1, mb, eps, s);
            defer gn1.deinit();
            var ca1 = try tnx.qwen4.ple.pleDilatedConvAdd(null, gn1.gvn, gn1.gv, hw, cw, 1, mb, c_tot, k_size, dilation, s);
            defer ca1.deinit();
            var gn2 = try tnx.qwen4.ple.pleGateNormJoinedV2(j_out, stream, po, pi, nk, nq, nc, hc_cnt, hidden, 1, mb, eps, s);
            defer gn2.deinit();
            var ca2 = try tnx.qwen4.ple.pleDilatedConvAddV2(null, gn2.gvn, gn2.gv, cw, 1, mb, c_tot, k_size, dilation, s);
            defer ca2.deinit();
            try evalAll(&[_]mlx.mlx_array{ ca1.out, ca2.out });
        }

        var t_v1: f64 = 1e9;
        var t_v2: f64 = 1e9;
        for (0..4) |_| {
            {
                var clk = RooflineClock.begin();
                var hw = try hc.hcWrite(&tmp_cfg, stream, po, pi, 1, mb, s);
                defer own.drop(&hw);
                var gn1 = try tnx.qwen4.ple.pleGateNormJoined(j_out, hw, nk, nq, nc, hc_cnt, hidden, 1, mb, eps, s);
                defer gn1.deinit();
                var ca1 = try tnx.qwen4.ple.pleDilatedConvAdd(null, gn1.gvn, gn1.gv, hw, cw, 1, mb, c_tot, k_size, dilation, s);
                defer ca1.deinit();
                clk.markEncode();
                try evalAll(&[_]mlx.mlx_array{ ca1.out, ca1.new_state });
                const smp = clk.finish(1);
                if (smp.call_ms < t_v1) t_v1 = smp.call_ms;
            }
            {
                var clk = RooflineClock.begin();
                var gn2 = try tnx.qwen4.ple.pleGateNormJoinedV2(j_out, stream, po, pi, nk, nq, nc, hc_cnt, hidden, 1, mb, eps, s);
                defer gn2.deinit();
                var ca2 = try tnx.qwen4.ple.pleDilatedConvAddV2(null, gn2.gvn, gn2.gv, cw, 1, mb, c_tot, k_size, dilation, s);
                defer ca2.deinit();
                clk.markEncode();
                try evalAll(&[_]mlx.mlx_array{ ca2.out, ca2.new_state });
                const smp = clk.finish(1);
                if (smp.call_ms < t_v2) t_v2 = smp.call_ms;
            }
        }
        std.debug.print("  [w87b ple S=17724] v1(hcWrite+GN+conv)={d:.3}ms | v2(GNv2+convV2)={d:.3}ms\n", .{ t_v1, t_v2 });
    }
    std.debug.print("gpu-q4h8: Wave 87B PLE_MODE=3/4 V2 parity -> ok\n", .{});
}

test "gpu-q4h8: Wave 88 SWQ_FAST, EPIQ_FAST, K26_FAST, and gdn_chunk S=17724 tail parity" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const prev_swq = std.c.getenv("TNX_MOE_SWQ_FAST");
    const prev_swz4 = std.c.getenv("TNX_GEMM_SWZ4_Q4");
    defer {
        if (prev_swq) |v| _ = c_env.setenv("TNX_MOE_SWQ_FAST", v, 1) else _ = c_env.unsetenv("TNX_MOE_SWQ_FAST");
        if (prev_swz4) |v| _ = c_env.setenv("TNX_GEMM_SWZ4_Q4", v, 1) else _ = c_env.unsetenv("TNX_GEMM_SWZ4_Q4");
    }

    const do_bench = (std.c.getenv("QWEN4_ROOFLINE") != null or std.c.getenv("QWEN4_PROF_17K") != null);
    const m_17k: c_int = 17724;
    const iters: usize = 6;

    // 1. SWQ_FAST + 2-launch Shared Stage-1 parity (M=77, 1340, 8192) & S=17724 timing
    {
        const k_dim: c_int = 2048;
        const inter: c_int = 512;
        const fmt_k = tnx.hint8Format(@intCast(k_dim)).?;
        const fmt_i = tnx.hint8Format(@intCast(inter)).?;
        var w_sgu = try makeHint8Linear(8801, 2 * inter, k_dim, s);
        defer w_sgu.deinit();

        for ([_]c_int{ 77, 1340 }) |mp| {
            var x_bf = try makeRandBf16(@intCast(8810 + mp), &[_]c_int{ mp, k_dim }, 0.25, s);
            defer own.drop(&x_bf);
            var qx = try tnx.quantizeI8(x_bf, fmt_k, .x, s);
            defer qx.deinit();

            var q_fus = try tnx.hint8_moe_fused.gemmI8BlockSwigluQuant(qx.q, w_sgu.hint8.q, qx.s, w_sgu.hint8.s, s);
            defer q_fus.deinit();

            _ = c_env.setenv("TNX_MOE_SWQ_FAST", "1", 1);
            const cfg_gu = tnx.blockConfigFor(fmt_k, mp, 2 * inter, k_dim).?;
            var s_gu = try tnx.gemmI8Block(qx.q, w_sgu.hint8.q, qx.s, w_sgu.hint8.s, cfg_gu, .bfloat16, s);
            defer own.drop(&s_gu);
            var q_2l = try tnx.hint8_moe_fused.swigluQuantHint8(s_gu, fmt_i, s);
            defer q_2l.deinit();
            _ = c_env.unsetenv("TNX_MOE_SWQ_FAST");

            const fq_f = try readF32(q_fus.q, s);
            defer alloc.free(fq_f);
            const fq_2 = try readF32(q_2l.q, s);
            defer alloc.free(fq_2);
            try testing.expect(cosine(fq_f, fq_2) >= 0.9999);

            const fs_f = try readF32(q_fus.s, s);
            defer alloc.free(fs_f);
            const fs_2 = try readF32(q_2l.s, s);
            defer alloc.free(fs_2);
            try testing.expect(cosine(fs_f, fs_2) >= 0.99999);
        }

        if (do_bench) {
            var x_17k = try makeRandBf16(8820, &[_]c_int{ m_17k, k_dim }, 0.25, s);
            defer own.drop(&x_17k);
            var qx = try tnx.quantizeI8(x_17k, fmt_k, .x, s);
            defer qx.deinit();
            try evalAll(&[_]mlx.mlx_array{ qx.q, qx.s, w_sgu.hint8.q, w_sgu.hint8.s });

            _ = c_env.unsetenv("TNX_GEMM_SWZ4_Q4");
            _ = c_env.unsetenv("TNX_MOE_SWQ_FAST");
            const cfg_def = tnx.blockConfigFor(fmt_k, m_17k, 2 * inter, k_dim).?;
            _ = c_env.setenv("TNX_GEMM_SWZ4_Q4", "1", 1);
            const cfg_swz4 = tnx.blockConfigFor(fmt_k, m_17k, 2 * inter, k_dim).?;
            _ = c_env.unsetenv("TNX_GEMM_SWZ4_Q4");

            // Warmup
            {
                var q0 = try tnx.hint8_moe_fused.gemmI8BlockSwigluQuant(qx.q, w_sgu.hint8.q, qx.s, w_sgu.hint8.s, s);
                defer q0.deinit();
                var g1 = try tnx.gemmI8Block(qx.q, w_sgu.hint8.q, qx.s, w_sgu.hint8.s, cfg_def, .bfloat16, s);
                defer own.drop(&g1);
                var g2 = try tnx.gemmI8Block(qx.q, w_sgu.hint8.q, qx.s, w_sgu.hint8.s, cfg_swz4, .bfloat16, s);
                defer own.drop(&g2);
                _ = c_env.setenv("TNX_MOE_SWQ_FAST", "1", 1);
                var qf = try tnx.hint8_moe_fused.swigluQuantHint8(g1, fmt_i, s);
                defer qf.deinit();
                _ = c_env.unsetenv("TNX_MOE_SWQ_FAST");
                var qb = try tnx.hint8_moe_fused.swigluQuantHint8(g1, fmt_i, s);
                defer qb.deinit();
                try evalAll(&[_]mlx.mlx_array{ q0.q, g1, g2, qf.q, qb.q });
            }

            var t_m18: f64 = 1e9;
            var t_2l_def: f64 = 1e9;
            var t_2l_swz4: f64 = 1e9;
            for (0..iters) |_| {
                {
                    var clk = RooflineClock.begin();
                    var q0 = try tnx.hint8_moe_fused.gemmI8BlockSwigluQuant(qx.q, w_sgu.hint8.q, qx.s, w_sgu.hint8.s, s);
                    defer q0.deinit();
                    clk.markEncode();
                    try evalAll(&[_]mlx.mlx_array{ q0.q, q0.s });
                    const smp = clk.finish(1);
                    if (smp.call_ms < t_m18) t_m18 = smp.call_ms;
                }
                {
                    _ = c_env.setenv("TNX_MOE_SWQ_FAST", "1", 1);
                    var clk = RooflineClock.begin();
                    var g1 = try tnx.gemmI8Block(qx.q, w_sgu.hint8.q, qx.s, w_sgu.hint8.s, cfg_def, .bfloat16, s);
                    defer own.drop(&g1);
                    var qf = try tnx.hint8_moe_fused.swigluQuantHint8(g1, fmt_i, s);
                    defer qf.deinit();
                    clk.markEncode();
                    try evalAll(&[_]mlx.mlx_array{ qf.q, qf.s });
                    _ = c_env.unsetenv("TNX_MOE_SWQ_FAST");
                    const smp = clk.finish(1);
                    if (smp.call_ms < t_2l_def) t_2l_def = smp.call_ms;
                }
                {
                    _ = c_env.setenv("TNX_MOE_SWQ_FAST", "1", 1);
                    var clk = RooflineClock.begin();
                    var g2 = try tnx.gemmI8Block(qx.q, w_sgu.hint8.q, qx.s, w_sgu.hint8.s, cfg_swz4, .bfloat16, s);
                    defer own.drop(&g2);
                    var qf = try tnx.hint8_moe_fused.swigluQuantHint8(g2, fmt_i, s);
                    defer qf.deinit();
                    clk.markEncode();
                    try evalAll(&[_]mlx.mlx_array{ qf.q, qf.s });
                    _ = c_env.unsetenv("TNX_MOE_SWQ_FAST");
                    const smp = clk.finish(1);
                    if (smp.call_ms < t_2l_swz4) t_2l_swz4 = smp.call_ms;
                }
            }
            std.debug.print("  [w88b Shared_S1 S=17724] mode18={d:.3}ms (40x={d:.2}ms) | 2L_def+SWQ_FAST={d:.3}ms (40x={d:.2}ms) | 2L_swz4+SWQ_FAST={d:.3}ms (40x={d:.2}ms)\n", .{
                t_m18, t_m18 * 40.0, t_2l_def, t_2l_def * 40.0, t_2l_swz4, t_2l_swz4 * 40.0,
            });
        }
    }

    // 2. EPIQ_FAST & K26_FAST parity + S=17724 timing
    {
        const hq: c_int = 16;
        const hkv: c_int = 2;
        const hd: c_int = 256;
        const eps: f32 = 1e-6;
        var q_nw = try makeRandBf16(8830, &[_]c_int{hd}, 0.5, s);
        defer own.drop(&q_nw);
        var k_nw = try makeRandBf16(8831, &[_]c_int{hd}, 0.5, s);
        defer own.drop(&k_nw);

        const seq_test: c_int = if (do_bench) m_17k else 1340;
        var j_all = try makeRandBf16(8832, &[_]c_int{ 1, seq_test, 9856 }, 0.25, s);
        defer own.drop(&j_all);
        var qp = mlx.mlx_array_new();
        defer own.drop(&qp);
        var kp = mlx.mlx_array_new();
        defer own.drop(&kp);
        var vp = mlx.mlx_array_new();
        defer own.drop(&vp);
        const st3 = [_]c_int{ 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&qp, j_all, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, seq_test, 8192 }, 3, &st3, 3, s));
        try mlx.check(mlx.mlx_slice(&kp, j_all, &[_]c_int{ 0, 0, 8192 }, 3, &[_]c_int{ 1, seq_test, 8704 }, 3, &st3, 3, s));
        try mlx.check(mlx.mlx_slice(&vp, j_all, &[_]c_int{ 0, 0, 8704 }, 3, &[_]c_int{ 1, seq_test, 9216 }, 3, &st3, 3, s));
        var a_out = try makeRandBf16(8833, &[_]c_int{ 1, hq, seq_test, hd }, 0.25, s);
        defer own.drop(&a_out);
        try evalAll(&[_]mlx.mlx_array{ j_all, qp, kp, vp, a_out, q_nw, k_nw });

        // EPIQ parity & timing
        var eq_b = try tnx.qwen4.epilogue.attnGateMulQuantPrefillMode(a_out, qp, hq, seq_test, hq * hd * 2, null, false, s);
        defer eq_b.deinit();
        var eq_f = try tnx.qwen4.epilogue.attnGateMulQuantPrefillMode(a_out, qp, hq, seq_test, hq * hd * 2, null, true, s);
        defer eq_f.deinit();
        {
            const bq = try readF32(eq_b.q, s);
            defer alloc.free(bq);
            const fq = try readF32(eq_f.q, s);
            defer alloc.free(fq);
            try testing.expect(cosine(bq, fq) >= 0.99999);
            const bs = try readF32(eq_b.s, s);
            defer alloc.free(bs);
            const fs = try readF32(eq_f.s, s);
            defer alloc.free(fs);
            try testing.expect(cosine(bs, fs) >= 0.99999);
        }

        // K26Q parity & timing
        var kq_b = (try tnx.qsa.attnPrefillQkvPrepQuantMode(qp, kp, vp, q_nw, k_nw, hq, hkv, seq_test, 0, 64, 10000000.0, eps, false, s)).?;
        defer kq_b.deinit();
        var kq_f = (try tnx.qsa.attnPrefillQkvPrepQuantMode(qp, kp, vp, q_nw, k_nw, hq, hkv, seq_test, 0, 64, 10000000.0, eps, true, s)).?;
        defer kq_f.deinit();
        {
            const bqq = try readF32(kq_b.q_q, s);
            defer alloc.free(bqq);
            const fqq = try readF32(kq_f.q_q, s);
            defer alloc.free(fqq);
            try testing.expect(cosine(bqq, fqq) >= 0.99999);
            const bkr = try readF32(kq_b.k_rope, s);
            defer alloc.free(bkr);
            const fkr = try readF32(kq_f.k_rope, s);
            defer alloc.free(fkr);
            try testing.expect(cosine(bkr, fkr) >= 0.99999);
            const bvt = try readF32(kq_b.v_t, s);
            defer alloc.free(bvt);
            const fvt = try readF32(kq_f.v_t, s);
            defer alloc.free(fvt);
            try testing.expect(cosine(bvt, fvt) >= 0.99999);
        }

        if (do_bench) {
            var t_eq_b: f64 = 1e9;
            var t_eq_f: f64 = 1e9;
            var t_k26_b: f64 = 1e9;
            var t_k26_f: f64 = 1e9;
            for (0..iters) |_| {
                {
                    var clk = RooflineClock.begin();
                    var qb = try tnx.qwen4.epilogue.attnGateMulQuantPrefillMode(a_out, qp, hq, m_17k, hq * hd * 2, null, false, s);
                    defer qb.deinit();
                    clk.markEncode();
                    try evalAll(&[_]mlx.mlx_array{ qb.q, qb.s });
                    const smp = clk.finish(1);
                    if (smp.call_ms < t_eq_b) t_eq_b = smp.call_ms;
                }
                {
                    var clk = RooflineClock.begin();
                    var qf = try tnx.qwen4.epilogue.attnGateMulQuantPrefillMode(a_out, qp, hq, m_17k, hq * hd * 2, null, true, s);
                    defer qf.deinit();
                    clk.markEncode();
                    try evalAll(&[_]mlx.mlx_array{ qf.q, qf.s });
                    const smp = clk.finish(1);
                    if (smp.call_ms < t_eq_f) t_eq_f = smp.call_ms;
                }
                {
                    var clk = RooflineClock.begin();
                    var kb = (try tnx.qsa.attnPrefillQkvPrepQuantMode(qp, kp, vp, q_nw, k_nw, hq, hkv, m_17k, 0, 64, 10000000.0, eps, false, s)).?;
                    defer kb.deinit();
                    clk.markEncode();
                    try evalAll(&[_]mlx.mlx_array{ kb.q_q, kb.q_s, kb.k_rope, kb.v_t });
                    const smp = clk.finish(1);
                    if (smp.call_ms < t_k26_b) t_k26_b = smp.call_ms;
                }
                {
                    var clk = RooflineClock.begin();
                    var kf = (try tnx.qsa.attnPrefillQkvPrepQuantMode(qp, kp, vp, q_nw, k_nw, hq, hkv, m_17k, 0, 64, 10000000.0, eps, true, s)).?;
                    defer kf.deinit();
                    clk.markEncode();
                    try evalAll(&[_]mlx.mlx_array{ kf.q_q, kf.q_s, kf.k_rope, kf.v_t });
                    const smp = clk.finish(1);
                    if (smp.call_ms < t_k26_f) t_k26_f = smp.call_ms;
                }
            }
            std.debug.print("  [w88c Attn S=17724] EPIQ base={d:.3}ms (10x={d:.2}ms) vs fast={d:.3}ms (10x={d:.2}ms) | K26Q base={d:.3}ms (10x={d:.2}ms) vs fast={d:.3}ms (10x={d:.2}ms)\n", .{
                t_eq_b, t_eq_b * 10.0, t_eq_f, t_eq_f * 10.0, t_k26_b, t_k26_b * 10.0, t_k26_f, t_k26_f * 10.0,
            });
        }
    }

    // 3. gdn_chunk S=17724 tail (n_chunks=277, S_OUT_T=1) execution & finite check
    {
        const prev_tail = std.c.getenv("MLX_SERVE_QWEN4_GDN_WY_TAIL");
        _ = c_env.setenv("MLX_SERVE_QWEN4_GDN_WY_TAIL", "1", 1);
        defer {
            if (prev_tail) |v| _ = c_env.setenv("MLX_SERVE_QWEN4_GDN_WY_TAIL", v, 1) else _ = c_env.unsetenv("MLX_SERVE_QWEN4_GDN_WY_TAIL");
        }
        const hk: c_int = 16;
        const hv: c_int = 32;
        const dk: c_int = 128;
        const conv_dim: c_int = (2 * hk + hv) * dk;
        const value_dim: c_int = hv * dk;
        const qkv_stride: c_int = conv_dim + value_dim;
        var qkv = try makeRandBf16(8850, &[_]c_int{ 1, m_17k, qkv_stride }, 0.1, s);
        defer own.drop(&qkv);
        var ab = try makeRandBf16(8851, &[_]c_int{ 1, m_17k, 2 * hv }, 0.1, s);
        defer own.drop(&ab);
        var a_log_bf = try makeRandBf16(8852, &[_]c_int{hv}, 0.1, s);
        defer own.drop(&a_log_bf);
        var a_log = mlx.mlx_array_new();
        defer own.drop(&a_log);
        try mlx.check(mlx.mlx_astype(&a_log, a_log_bf, .float32, s));
        var dt_bias = try makeRandBf16(8853, &[_]c_int{hv}, 0.1, s);
        defer own.drop(&dt_bias);
        var conv_w = try makeRandBf16(8854, &[_]c_int{ conv_dim, 4, 1 }, 0.1, s);
        defer own.drop(&conv_w);
        var q_sc = try cmm.scalarOf(1.0 / 128.0, .bfloat16, s);
        defer own.drop(&q_sc);
        var k_sc = try cmm.scalarOf(1.0 / @sqrt(128.0), .bfloat16, s);
        defer own.drop(&k_sc);
        var z_bf = mlx.mlx_array_new();
        defer own.drop(&z_bf);
        try mlx.check(mlx.mlx_zeros(&z_bf, &[_]c_int{1}, 1, .bfloat16, s));
        var z_f32 = mlx.mlx_array_new();
        defer own.drop(&z_f32);
        try mlx.check(mlx.mlx_zeros(&z_f32, &[_]c_int{1}, 1, .float32, s));

        var wy = (try tnx.qwen4.gdn_chunk.gdnChunkWyPreworkPrefill(.{
            .qkv = qkv,
            .qkv_off = 0,
            .qkv_stride = qkv_stride,
            .a = ab,
            .a_off = 0,
            .a_stride = 2 * hv,
            .b = ab,
            .b_off = hv,
            .b_stride = 2 * hv,
            .A_log = a_log,
            .dt_bias = dt_bias,
            .conv_state = z_bf,
            .conv_w = conv_w,
            .q_scale = q_sc,
            .k_scale = k_sc,
            .qk_eps = 1e-6,
            .ssm_in = z_f32,
            .hk = hk,
            .hv = hv,
            .out_dtype = .bfloat16,
            .has_conv_init = false,
            .has_ssm_init = false,
        }, s)) orelse return error.GdnWyReturnedNull;
        defer own.drop(&wy.y);
        defer own.drop(&wy.ssm_state);
        defer own.drop(&wy.conv_state);
        try evalAll(&[_]mlx.mlx_array{ wy.y, wy.ssm_state, wy.conv_state });
        const y_sh = mlx.getShape(wy.y);
        try testing.expectEqual(@as(c_int, 1), y_sh[0]);
        try testing.expectEqual(m_17k, y_sh[1]);
        try testing.expectEqual(hv, y_sh[2]);
        try testing.expectEqual(@as(c_int, 128), y_sh[3]);
    }
    std.debug.print("gpu-q4h8: Wave 88 SWQ_FAST, EPIQ_FAST, K26_FAST & gdn_chunk S=17724 tail -> ok\n", .{});
}

test "gpu-q4h8: Wave 89A EPIQ joined j_all parity & S=17724 bench" {
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;
    const h_count: c_int = 16;
    const hd: c_int = 256;
    const q_w: c_int = h_count * 2 * hd; // 8192
    const j_w: c_int = 9856;
    const m_17k: c_int = 17724;
    const do_bench = (std.c.getenv("QWEN4_ROOFLINE") != null or std.c.getenv("QWEN4_PROF_17K") != null);
    const seq_test: c_int = if (do_bench) m_17k else 1340;
    const st3 = [_]c_int{ 1, 1, 1 };

    var attn_out = try makeRandBf16(8901, &[_]c_int{ 1, h_count, seq_test, hd }, 0.3, s);
    defer own.drop(&attn_out);
    var j_all = try makeRandBf16(8902, &[_]c_int{ 1, seq_test, j_w }, 0.3, s);
    defer own.drop(&j_all);

    var q_sl = mlx.mlx_array_new();
    defer own.drop(&q_sl);
    try mlx.check(mlx.mlx_slice(&q_sl, j_all, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, seq_test, q_w }, 3, &st3, 3, s));
    try evalAll(&[_]mlx.mlx_array{ attn_out, j_all, q_sl });

    var ref_q = try tnx.qwen4.epilogue.attnGateMulQuantPrefillMode(attn_out, q_sl, h_count, seq_test, q_w, 1, false, s);
    defer ref_q.deinit();
    var jo_q = try tnx.qwen4.epilogue.attnGateMulQuantPrefillMode(attn_out, j_all, h_count, seq_test, j_w, 1, false, s);
    defer jo_q.deinit();

    {
        const bq = try readF32(ref_q.q, s);
        defer alloc.free(bq);
        const jq = try readF32(jo_q.q, s);
        defer alloc.free(jq);
        try testing.expect(cosine(bq, jq) >= 0.999999);
        const bs = try readF32(ref_q.s, s);
        defer alloc.free(bs);
        const js = try readF32(jo_q.s, s);
        defer alloc.free(js);
        try testing.expect(cosine(bs, js) >= 0.999999);
    }

    if (do_bench) {
        var t_sl: f64 = 1e9;
        var t_jo: f64 = 1e9;
        for (0..4) |_| {
            {
                var clk = RooflineClock.begin();
                var r_i = try tnx.qwen4.epilogue.attnGateMulQuantPrefillMode(attn_out, q_sl, h_count, m_17k, q_w, 1, false, s);
                defer r_i.deinit();
                clk.markEncode();
                try evalAll(&[_]mlx.mlx_array{ r_i.q, r_i.s });
                const smp = clk.finish(1);
                if (smp.call_ms < t_sl) t_sl = smp.call_ms;
            }
            {
                var clk = RooflineClock.begin();
                var j_i = try tnx.qwen4.epilogue.attnGateMulQuantPrefillMode(attn_out, j_all, h_count, m_17k, j_w, 1, false, s);
                defer j_i.deinit();
                clk.markEncode();
                try evalAll(&[_]mlx.mlx_array{ j_i.q, j_i.s });
                const smp = clk.finish(1);
                if (smp.call_ms < t_jo) t_jo = smp.call_ms;
            }
        }
        std.debug.print("  [w89a epiq-joined S=17724] sliced_8192={d:.3}ms (10x={d:.2}ms) | joined_9856={d:.3}ms (10x={d:.2}ms)\n", .{
            t_sl, t_sl * 10.0, t_jo, t_jo * 10.0,
        });
    }
    std.debug.print("gpu-q4h8: Wave 89A EPIQ joined j_all parity -> ok\n", .{});
}

test "gpu-q4h8: Decode Wave 4 MoE Dedup S1/S2 & HC L2 COL_SG=4/8 parity and M=3 Cold bench" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const prev_col = std.c.getenv("TNX_HC_L2_COL_SG");
    const prev_nsg = std.c.getenv("TNX_HC_L2_NSG");
    const prev_s1_rsg = std.c.getenv("TNX_H8_S1_ROWS_SG");
    const prev_s1_nsg = std.c.getenv("TNX_H8_S1_NSG");
    const prev_s2_nsg = std.c.getenv("TNX_H8_S2_NSG");
    defer {
        if (prev_col) |v| _ = c_env.setenv("TNX_HC_L2_COL_SG", v, 1) else _ = c_env.unsetenv("TNX_HC_L2_COL_SG");
        if (prev_nsg) |v| _ = c_env.setenv("TNX_HC_L2_NSG", v, 1) else _ = c_env.unsetenv("TNX_HC_L2_NSG");
        if (prev_s1_rsg) |v| _ = c_env.setenv("TNX_H8_S1_ROWS_SG", v, 1) else _ = c_env.unsetenv("TNX_H8_S1_ROWS_SG");
        if (prev_s1_nsg) |v| _ = c_env.setenv("TNX_H8_S1_NSG", v, 1) else _ = c_env.unsetenv("TNX_H8_S1_NSG");
        if (prev_s2_nsg) |v| _ = c_env.setenv("TNX_H8_S2_NSG", v, 1) else _ = c_env.unsetenv("TNX_H8_S2_NSG");
    }

    const do_bench = (std.c.getenv("QWEN4_ROOFLINE") != null);

    // 1) MoE Stage-1 & Stage-2 Dedup parity at M=3 & M=6 with intentional duplicate experts across tokens
    {
        const e_cnt: c_int = 64;
        const k_dim: c_int = 2048;
        const inter: c_int = 512;
        const topk: c_int = 8;

        var prng = std.Random.DefaultPrng.init(9401);
        const rnd = prng.random();

        const w_gu_buf = try alloc.alloc(i8, @intCast(e_cnt * 2 * inter * k_dim));
        defer alloc.free(w_gu_buf);
        for (w_gu_buf) |*w| w.* = @intCast(@as(i32, rnd.intRangeAtMost(i32, -64, 64)));
        var w_gu = mlx.mlx_array_new_data(w_gu_buf.ptr, &[_]c_int{ e_cnt, 2 * inter, k_dim }, 3, .int8);
        defer own.drop(&w_gu);

        const ws_gu_buf = try alloc.alloc(f32, @intCast(e_cnt * 2 * inter * @divExact(k_dim, 256)));
        defer alloc.free(ws_gu_buf);
        for (ws_gu_buf) |*v| v.* = (rnd.float(f32) * 0.008) + 0.002;
        var ws_gu = mlx.mlx_array_new_data(ws_gu_buf.ptr, &[_]c_int{ e_cnt, 2 * inter, @divExact(k_dim, 256) }, 3, .float32);
        defer own.drop(&ws_gu);

        const w_dn_buf = try alloc.alloc(i8, @intCast(e_cnt * k_dim * inter));
        defer alloc.free(w_dn_buf);
        for (w_dn_buf) |*w| w.* = @intCast(@as(i32, rnd.intRangeAtMost(i32, -64, 64)));
        var w_dn = mlx.mlx_array_new_data(w_dn_buf.ptr, &[_]c_int{ e_cnt, k_dim, inter }, 3, .int8);
        defer own.drop(&w_dn);

        const ws_dn_buf = try alloc.alloc(f32, @intCast(e_cnt * k_dim * @divExact(inter, 256)));
        defer alloc.free(ws_dn_buf);
        for (ws_dn_buf) |*v| v.* = (rnd.float(f32) * 0.008) + 0.002;
        var ws_dn = mlx.mlx_array_new_data(ws_dn_buf.ptr, &[_]c_int{ e_cnt, k_dim, @divExact(inter, 256) }, 3, .float32);
        defer own.drop(&ws_dn);

        for ([_]c_int{ 3, 6 }) |m_val| {
            const tp = m_val * topk;
            var x_rot = try makeRandBf16(@intCast(9410 + m_val), &[_]c_int{ m_val, k_dim }, 0.25, s);
            defer own.drop(&x_rot);
            var act_rot = try makeRandBf16(@intCast(9420 + m_val), &[_]c_int{ tp, inter }, 0.25, s);
            defer own.drop(&act_rot);
            var shared_dn = try makeRandBf16(@intCast(9430 + m_val), &[_]c_int{ m_val, k_dim }, 0.25, s);
            defer own.drop(&shared_dn);
            var gate_logit = try makeRandBf16(@intCast(9440 + m_val), &[_]c_int{ m_val, 1 }, 0.5, s);
            defer own.drop(&gate_logit);
            var scores = try makeRandBf16(@intCast(9450 + m_val), &[_]c_int{ m_val, topk }, 0.2, s);
            defer own.drop(&scores);

            // Intentional heavy reuse across tokens: e.g. 5 shared experts + 3 varying experts per token
            const ind_buf = try alloc.alloc(u32, @intCast(tp));
            defer alloc.free(ind_buf);
            for (0..@intCast(m_val)) |ti| {
                for (0..@intCast(topk)) |ki| {
                    ind_buf[ti * @as(usize, @intCast(topk)) + ki] = if (ki < 5) @intCast(ki * 3 + 1) else @intCast((16 + ti * 3 + ki) % @as(usize, @intCast(e_cnt)));
                }
            }
            var inds = mlx.mlx_array_new_data(ind_buf.ptr, &[_]c_int{tp}, 1, .uint32);
            defer own.drop(&inds);

            var s1_ref = try tnx.hint8_moe_fused.moeGemvStage1B256(x_rot, w_gu, ws_gu, inds, m_val, k_dim, 2 * inter, topk, .bfloat16, s);
            defer own.drop(&s1_ref);
            var s1_d_r1 = try tnx.hint8_moe_fused.moeGemvStage1DedupB256WithOpts(x_rot, w_gu, ws_gu, inds, m_val, k_dim, 2 * inter, topk, 8, 1, .bfloat16, s);
            defer own.drop(&s1_d_r1);
            var s1_d_r2 = try tnx.hint8_moe_fused.moeGemvStage1DedupB256WithOpts(x_rot, w_gu, ws_gu, inds, m_val, k_dim, 2 * inter, topk, 8, 2, .bfloat16, s);
            defer own.drop(&s1_d_r2);

            const r1_f = try readF32(s1_ref, s);
            defer alloc.free(r1_f);
            const d1_f = try readF32(s1_d_r1, s);
            defer alloc.free(d1_f);
            const d2_f = try readF32(s1_d_r2, s);
            defer alloc.free(d2_f);
            try testing.expectEqual(@as(usize, r1_f.len), d1_f.len);
            const c_s1_r1 = cosine(r1_f, d1_f);
            const m_s1_r1 = maxAbsDiff(r1_f, d1_f);
            const c_s1_r2 = cosine(r1_f, d2_f);
            const m_s1_r2 = maxAbsDiff(r1_f, d2_f);
            std.debug.print("  [d4 parity M={d}] S1_r1: cos={d:.7} max={d:.5} | S1_r2: cos={d:.7} max={d:.5}\n", .{ m_val, c_s1_r1, m_s1_r1, c_s1_r2, m_s1_r2 });
            try testing.expect(c_s1_r1 >= 0.999999);
            try testing.expect(m_s1_r1 <= 1e-2);
            try testing.expect(c_s1_r2 >= 0.999999);
            try testing.expect(m_s1_r2 <= 1e-2);

            var s2_ref = try tnx.hint8_moe_fused.moeGemvStage2WeightedSumShared(act_rot, w_dn, ws_dn, inds, scores, shared_dn, gate_logit, m_val, k_dim, inter, topk, .bfloat16, s);
            defer own.drop(&s2_ref);
            var s2_d_n4 = try tnx.hint8_moe_fused.moeGemvStage2DedupWeightedSumSharedWithNsg(act_rot, w_dn, ws_dn, inds, scores, shared_dn, gate_logit, m_val, k_dim, inter, topk, 4, .bfloat16, s);
            defer own.drop(&s2_d_n4);
            var s2_d_n8 = try tnx.hint8_moe_fused.moeGemvStage2DedupWeightedSumSharedWithNsg(act_rot, w_dn, ws_dn, inds, scores, shared_dn, gate_logit, m_val, k_dim, inter, topk, 8, .bfloat16, s);
            defer own.drop(&s2_d_n8);

            const r2_f = try readF32(s2_ref, s);
            defer alloc.free(r2_f);
            const d2_n4_f = try readF32(s2_d_n4, s);
            defer alloc.free(d2_n4_f);
            const d2_n8_f = try readF32(s2_d_n8, s);
            defer alloc.free(d2_n8_f);
            const c_s2_n4 = cosine(r2_f, d2_n4_f);
            const m_s2_n4 = maxAbsDiff(r2_f, d2_n4_f);
            const c_s2_n8 = cosine(r2_f, d2_n8_f);
            const m_s2_n8 = maxAbsDiff(r2_f, d2_n8_f);
            std.debug.print("  [d4 parity M={d}] S2_n4: cos={d:.7} max={d:.5} | S2_n8: cos={d:.7} max={d:.5}\n", .{ m_val, c_s2_n4, m_s2_n4, c_s2_n8, m_s2_n8 });
            try testing.expect(c_s2_n4 >= 0.999999);
            try testing.expect(m_s2_n4 <= 1e-2);
            try testing.expect(c_s2_n8 >= 0.999999);
            try testing.expect(m_s2_n8 <= 1e-2);
        }
    }

    // 2) HC L2 COL_SG=4 and COL_SG=8 parity vs COL_SG=2
    {
        const m_val: c_int = 3;
        const hc_cnt: c_int = 4;
        const hidden: c_int = 2048;
        var prng = std.Random.DefaultPrng.init(9460);
        const rnd = prng.random();

        const up_q_buf = try alloc.alloc(i8, @intCast(hc_cnt * hidden * 256));
        defer alloc.free(up_q_buf);
        for (up_q_buf) |*w| w.* = @intCast(@as(i32, rnd.intRangeAtMost(i32, -64, 64)));
        var up_q = mlx.mlx_array_new_data(up_q_buf.ptr, &[_]c_int{ hc_cnt * hidden, 256 }, 2, .int8);
        defer own.drop(&up_q);

        const up_s_buf = try alloc.alloc(f32, @intCast(hc_cnt * hidden));
        defer alloc.free(up_s_buf);
        for (up_s_buf) |*v| v.* = (rnd.float(f32) * 0.01) + 0.002;
        var up_s = mlx.mlx_array_new_data(up_s_buf.ptr, &[_]c_int{hc_cnt * hidden}, 1, .float32);
        defer own.drop(&up_s);

        var dp = try makeRandBf16(9461, &[_]c_int{ m_val, 8, 256 }, 0.25, s);
        defer own.drop(&dp);
        var n4 = try makeRandBf16(9462, &[_]c_int{ 1, m_val, hc_cnt, hidden }, 0.25, s);
        defer own.drop(&n4);
        var injp = try makeRandBf16(9463, &[_]c_int{ m_val, hc_cnt, hc_cnt }, 0.2, s);
        defer own.drop(&injp);

        var dp_f = mlx.mlx_array_new();
        defer own.drop(&dp_f);
        try mlx.check(mlx.mlx_astype(&dp_f, dp, .float32, s));
        var injp_f = mlx.mlx_array_new();
        defer own.drop(&injp_f);
        try mlx.check(mlx.mlx_astype(&injp_f, injp, .float32, s));

        _ = c_env.setenv("TNX_HC_L2_COL_SG", "2", 1);
        _ = c_env.setenv("TNX_HC_L2_NSG", "4", 1);
        var ref_hc = try tnx.qwen4.hc.hcSiluRotUpMix2JhsWithInj(dp_f, up_q, up_s, n4, injp_f, hc_cnt, hidden, m_val, s);
        defer ref_hc.deinit();
        const ref_m = try readF32(ref_hc.mixed, s);
        defer alloc.free(ref_m);
        const ref_i = try readF32(ref_hc.inj, s);
        defer alloc.free(ref_i);

        for ([_][2][:0]const u8{ .{ "4", "4" }, .{ "4", "2" }, .{ "8", "2" } }) |cfg| {
            _ = c_env.setenv("TNX_HC_L2_COL_SG", cfg[0].ptr, 1);
            _ = c_env.setenv("TNX_HC_L2_NSG", cfg[1].ptr, 1);
            var got_hc = try tnx.qwen4.hc.hcSiluRotUpMix2JhsWithInj(dp_f, up_q, up_s, n4, injp_f, hc_cnt, hidden, m_val, s);
            defer got_hc.deinit();
            const gm = try readF32(got_hc.mixed, s);
            defer alloc.free(gm);
            const gi = try readF32(got_hc.inj, s);
            defer alloc.free(gi);
            const c_m = cosine(ref_m, gm);
            const m_m = maxAbsDiff(ref_m, gm);
            const c_i = cosine(ref_i, gi);
            const m_i = maxAbsDiff(ref_i, gi);
            std.debug.print("  [d4 parity HC COL_SG={s} NSG={s}] mixed: cos={d:.7} max={d:.5} | inj: cos={d:.7} max={d:.5}\n", .{ cfg[0], cfg[1], c_m, m_m, c_i, m_i });
            try testing.expect(c_m >= 0.999999);
            try testing.expect(m_m <= 1e-2);
            try testing.expect(c_i >= 0.999999);
            try testing.expect(m_i <= 1e-2);
        }
    }

    // 3) Cold M=3 microbenchmark across 40 distinct MoE layers & 80 distinct HC sites when QWEN4_ROOFLINE=1
    if (do_bench) {
        const m_val: c_int = 3;
        const n_moe: usize = 40;
        const n_hc: usize = 80;
        const e_cnt: c_int = 256;
        const k_dim: c_int = 2048;
        const inter: c_int = 512;
        const topk: c_int = 8;
        const tp_m: c_int = m_val * topk;
        const cold_iters: usize = 4;

        // MoE Cold arrays (realistic 256-expert footprint)
        const gq_a = try alloc.alloc(mlx.mlx_array, n_moe);
        const gs_a = try alloc.alloc(mlx.mlx_array, n_moe);
        const dq_a = try alloc.alloc(mlx.mlx_array, n_moe);
        const ds_a = try alloc.alloc(mlx.mlx_array, n_moe);
        defer {
            freeSlice(gq_a);
            alloc.free(gq_a);
            freeSlice(gs_a);
            alloc.free(gs_a);
            freeSlice(dq_a);
            alloc.free(dq_a);
            freeSlice(ds_a);
            alloc.free(ds_a);
        }
        for (0..n_moe) |li| {
            gq_a[li] = mlx.mlx_array_new();
            gs_a[li] = mlx.mlx_array_new();
            dq_a[li] = mlx.mlx_array_new();
            ds_a[li] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_ones(&gq_a[li], &[_]c_int{ e_cnt, 2 * inter, k_dim }, 3, .int8, s));
            try mlx.check(mlx.mlx_ones(&gs_a[li], &[_]c_int{ e_cnt, 2 * inter, @divExact(k_dim, 256) }, 3, .float32, s));
            try mlx.check(mlx.mlx_ones(&dq_a[li], &[_]c_int{ e_cnt, k_dim, inter }, 3, .int8, s));
            try mlx.check(mlx.mlx_ones(&ds_a[li], &[_]c_int{ e_cnt, k_dim, @divExact(inter, 256) }, 3, .float32, s));
        }
        try evalAll(gq_a);
        try evalAll(gs_a);
        try evalAll(dq_a);
        try evalAll(ds_a);

        var xr = try makeRandBf16(9470, &[_]c_int{ m_val, k_dim }, 0.25, s);
        defer own.drop(&xr);
        var act_r = try makeRandBf16(9471, &[_]c_int{ tp_m, inter }, 0.25, s);
        defer own.drop(&act_r);
        var sh_d = try makeRandBf16(9472, &[_]c_int{ m_val, k_dim }, 0.25, s);
        defer own.drop(&sh_d);
        var gt_l = try makeRandBf16(9473, &[_]c_int{ m_val, 1 }, 0.5, s);
        defer own.drop(&gt_l);
        var sc_a = try makeRandBf16(9474, &[_]c_int{ m_val, topk }, 0.2, s);
        defer own.drop(&sc_a);

        // Realistic M=3 routing (~20 unique experts out of 24 pairs)
        var ind_buf: [24]u32 = undefined;
        for (0..24) |i| {
            ind_buf[i] = if (i == 8 or i == 16 or i == 17 or i == 20) @intCast(i - 8) else @intCast((i * 11) % 256);
        }
        var ind_arr = mlx.mlx_array_new_data(&ind_buf, &[_]c_int{tp_m}, 1, .uint32);
        defer own.drop(&ind_arr);

        // Warm PSOs
        {
            var a0 = try tnx.hint8_moe_fused.moeGemvStage1B256(xr, gq_a[0], gs_a[0], ind_arr, m_val, k_dim, 2 * inter, topk, .bfloat16, s);
            defer own.drop(&a0);
            var a1 = try tnx.hint8_moe_fused.moeGemvStage1DedupB256WithOpts(xr, gq_a[0], gs_a[0], ind_arr, m_val, k_dim, 2 * inter, topk, 8, 1, .bfloat16, s);
            defer own.drop(&a1);
            var a2 = try tnx.hint8_moe_fused.moeGemvStage1DedupB256WithOpts(xr, gq_a[0], gs_a[0], ind_arr, m_val, k_dim, 2 * inter, topk, 8, 2, .bfloat16, s);
            defer own.drop(&a2);
            var b0 = try tnx.hint8_moe_fused.moeGemvStage2WeightedSumShared(act_r, dq_a[0], ds_a[0], ind_arr, sc_a, sh_d, gt_l, m_val, k_dim, inter, topk, .bfloat16, s);
            defer own.drop(&b0);
            var b1 = try tnx.hint8_moe_fused.moeGemvStage2DedupWeightedSumSharedWithNsg(act_r, dq_a[0], ds_a[0], ind_arr, sc_a, sh_d, gt_l, m_val, k_dim, inter, topk, 4, .bfloat16, s);
            defer own.drop(&b1);
            var b2 = try tnx.hint8_moe_fused.moeGemvStage2DedupWeightedSumSharedWithNsg(act_r, dq_a[0], ds_a[0], ind_arr, sc_a, sh_d, gt_l, m_val, k_dim, inter, topk, 8, .bfloat16, s);
            defer own.drop(&b2);
            try evalAll(&[_]mlx.mlx_array{ a0, a1, a2, b0, b1, b2 });
        }

        var outs_m: [n_moe]mlx.mlx_array = @splat(.{});
        defer freeSlice(&outs_m);

        var t_s1_base: f64 = 1e9;
        var t_s1_d_r1: f64 = 1e9;
        var t_s1_d_r2: f64 = 1e9;
        var t_s2_base: f64 = 1e9;
        var t_s2_d_n4: f64 = 1e9;
        var t_s2_d_n8: f64 = 1e9;

        for (0..cold_iters) |_| {
            {
                var clk = RooflineClock.begin();
                for (0..n_moe) |li| outs_m[li] = try tnx.hint8_moe_fused.moeGemvStage1B256(xr, gq_a[li], gs_a[li], ind_arr, m_val, k_dim, 2 * inter, topk, .bfloat16, s);
                clk.markEncode();
                try evalAll(&outs_m);
                const smp = clk.finish(n_moe);
                if (smp.call_ms < t_s1_base) t_s1_base = smp.call_ms;
                freeSlice(&outs_m);
            }
            {
                var clk = RooflineClock.begin();
                for (0..n_moe) |li| outs_m[li] = try tnx.hint8_moe_fused.moeGemvStage1DedupB256WithOpts(xr, gq_a[li], gs_a[li], ind_arr, m_val, k_dim, 2 * inter, topk, 8, 1, .bfloat16, s);
                clk.markEncode();
                try evalAll(&outs_m);
                const smp = clk.finish(n_moe);
                if (smp.call_ms < t_s1_d_r1) t_s1_d_r1 = smp.call_ms;
                freeSlice(&outs_m);
            }
            {
                var clk = RooflineClock.begin();
                for (0..n_moe) |li| outs_m[li] = try tnx.hint8_moe_fused.moeGemvStage1DedupB256WithOpts(xr, gq_a[li], gs_a[li], ind_arr, m_val, k_dim, 2 * inter, topk, 8, 2, .bfloat16, s);
                clk.markEncode();
                try evalAll(&outs_m);
                const smp = clk.finish(n_moe);
                if (smp.call_ms < t_s1_d_r2) t_s1_d_r2 = smp.call_ms;
                freeSlice(&outs_m);
            }
            {
                var clk = RooflineClock.begin();
                for (0..n_moe) |li| outs_m[li] = try tnx.hint8_moe_fused.moeGemvStage2WeightedSumShared(act_r, dq_a[li], ds_a[li], ind_arr, sc_a, sh_d, gt_l, m_val, k_dim, inter, topk, .bfloat16, s);
                clk.markEncode();
                try evalAll(&outs_m);
                const smp = clk.finish(n_moe);
                if (smp.call_ms < t_s2_base) t_s2_base = smp.call_ms;
                freeSlice(&outs_m);
            }
            {
                var clk = RooflineClock.begin();
                for (0..n_moe) |li| outs_m[li] = try tnx.hint8_moe_fused.moeGemvStage2DedupWeightedSumSharedWithNsg(act_r, dq_a[li], ds_a[li], ind_arr, sc_a, sh_d, gt_l, m_val, k_dim, inter, topk, 4, .bfloat16, s);
                clk.markEncode();
                try evalAll(&outs_m);
                const smp = clk.finish(n_moe);
                if (smp.call_ms < t_s2_d_n4) t_s2_d_n4 = smp.call_ms;
                freeSlice(&outs_m);
            }
            {
                var clk = RooflineClock.begin();
                for (0..n_moe) |li| outs_m[li] = try tnx.hint8_moe_fused.moeGemvStage2DedupWeightedSumSharedWithNsg(act_r, dq_a[li], ds_a[li], ind_arr, sc_a, sh_d, gt_l, m_val, k_dim, inter, topk, 8, .bfloat16, s);
                clk.markEncode();
                try evalAll(&outs_m);
                const smp = clk.finish(n_moe);
                if (smp.call_ms < t_s2_d_n8) t_s2_d_n8 = smp.call_ms;
                freeSlice(&outs_m);
            }
        }
        std.debug.print("  [d4 moe M=3 Cold 40x] S1 base={d:.3}ms | dedup_r1={d:.3}ms | dedup_r2={d:.3}ms || S2 base={d:.3}ms | dedup_n4={d:.3}ms | dedup_n8={d:.3}ms\n", .{
            t_s1_base, t_s1_d_r1, t_s1_d_r2, t_s2_base, t_s2_d_n4, t_s2_d_n8,
        });

        // HC L2 Cold arrays (80 distinct sites)
        const upq_a = try alloc.alloc(mlx.mlx_array, n_hc);
        const ups_a = try alloc.alloc(mlx.mlx_array, n_hc);
        defer {
            freeSlice(upq_a);
            alloc.free(upq_a);
            freeSlice(ups_a);
            alloc.free(ups_a);
        }
        for (0..n_hc) |lh| {
            upq_a[lh] = mlx.mlx_array_new();
            ups_a[lh] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_ones(&upq_a[lh], &[_]c_int{ 4 * k_dim, 256 }, 2, .int8, s));
            try mlx.check(mlx.mlx_ones(&ups_a[lh], &[_]c_int{4 * k_dim}, 1, .float32, s));
        }
        try evalAll(upq_a);
        try evalAll(ups_a);
        var dp_c = try makeRandBf16(9480, &[_]c_int{ m_val, 8, 256 }, 0.2, s);
        defer own.drop(&dp_c);
        var n4_c = try makeRandBf16(9481, &[_]c_int{ 1, m_val, 4, k_dim }, 0.2, s);
        defer own.drop(&n4_c);
        var injp_c = try makeRandBf16(9482, &[_]c_int{ m_val, 4, 4 }, 0.2, s);
        defer own.drop(&injp_c);
        var dp_cf = mlx.mlx_array_new();
        defer own.drop(&dp_cf);
        try mlx.check(mlx.mlx_astype(&dp_cf, dp_c, .float32, s));
        var injp_cf = mlx.mlx_array_new();
        defer own.drop(&injp_cf);
        try mlx.check(mlx.mlx_astype(&injp_cf, injp_c, .float32, s));
        try evalAll(&[_]mlx.mlx_array{ dp_cf, n4_c, injp_cf });

        var outs_hc: [n_hc]mlx.mlx_array = @splat(.{});
        defer freeSlice(&outs_hc);
        var t_hc_c2n4: f64 = 1e9;
        var t_hc_c4n4: f64 = 1e9;
        var t_hc_c4n2: f64 = 1e9;
        var t_hc_c8n2: f64 = 1e9;

        const cfgs = [_][2][:0]const u8{ .{ "2", "4" }, .{ "4", "4" }, .{ "4", "2" }, .{ "8", "2" } };
        var times = [_]f64{ 1e9, 1e9, 1e9, 1e9 };
        for (cfgs, 0..) |cfg, ci| {
            _ = c_env.setenv("TNX_HC_L2_COL_SG", cfg[0].ptr, 1);
            _ = c_env.setenv("TNX_HC_L2_NSG", cfg[1].ptr, 1);
            var w_hc = try tnx.qwen4.hc.hcSiluRotUpMix2JhsWithInj(dp_cf, upq_a[0], ups_a[0], n4_c, injp_cf, 4, k_dim, m_val, s);
            defer w_hc.deinit();
            try evalAll(&[_]mlx.mlx_array{ w_hc.mixed, w_hc.inj });
            for (0..cold_iters) |_| {
                var clk = RooflineClock.begin();
                for (0..n_hc) |lh| {
                    var rl2 = try tnx.qwen4.hc.hcSiluRotUpMix2JhsWithInj(dp_cf, upq_a[lh], ups_a[lh], n4_c, injp_cf, 4, k_dim, m_val, s);
                    own.drop(&rl2.inj);
                    outs_hc[lh] = rl2.mixed;
                }
                clk.markEncode();
                try evalAll(&outs_hc);
                const smp = clk.finish(n_hc);
                if (smp.call_ms < times[ci]) times[ci] = smp.call_ms;
                freeSlice(&outs_hc);
            }
        }
        t_hc_c2n4 = times[0];
        t_hc_c4n4 = times[1];
        t_hc_c4n2 = times[2];
        t_hc_c8n2 = times[3];
        std.debug.print("  [d4 hc L2 M=3 Cold 80x] C2_N4={d:.3}ms | C4_N4={d:.3}ms | C4_N2={d:.3}ms | C8_N2={d:.3}ms\n", .{
            t_hc_c2n4, t_hc_c4n4, t_hc_c4n2, t_hc_c8n2,
        });
    }
    std.debug.print("gpu-q4h8: Decode Wave 4 MoE Dedup & HC L2 COL_SG=4/8 parity -> ok\n", .{});
}

test "gpu-q4h8: Decode Wave 5 gemvHint8Fused, MoE Mega5 V2 SharedM, and HC L1 K1_R1 parity and M=3 Cold bench" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;
    const do_bench = std.c.getenv("QWEN4_ROOFLINE") != null;

    var prng = std.Random.DefaultPrng.init(9501);
    const rnd = prng.random();
    const m_val: c_int = 3;
    const k_dim: c_int = 2048;

    // 1) gemvHint8Fused vs rotateHint8X + gemvHint8PreRotated on (12288, 2048) and (9856, 2048) at M=3
    {
        var x_in = try makeRandBf16(9502, &[_]c_int{ m_val, k_dim }, 0.25, s);
        defer own.drop(&x_in);
        for ([_]c_int{ 12288, 9856 }) |n_dim| {
            const nb_k = @divExact(k_dim, 256);
            const wq_buf = try alloc.alloc(i8, @intCast(n_dim * k_dim));
            defer alloc.free(wq_buf);
            const ws_buf = try alloc.alloc(f32, @intCast(nb_k * n_dim));
            defer alloc.free(ws_buf);
            for (wq_buf) |*v| v.* = rnd.intRangeAtMost(i8, -60, 60);
            for (ws_buf) |*v| v.* = (rnd.float(f32) * 0.01) + 0.002;
            var wq = mlx.mlx_array_new_data(wq_buf.ptr, &[_]c_int{ n_dim, k_dim }, 2, .int8);
            defer own.drop(&wq);
            var ws = mlx.mlx_array_new_data(ws_buf.ptr, &[_]c_int{ nb_k, n_dim }, 2, .float32);
            defer own.drop(&ws);

            var xr = try tnx.rotateHint8XWithDtype(x_in, .bfloat16, s);
            defer own.drop(&xr);
            var ref_arr = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(xr, wq, ws, .bfloat16, 4, s);
            defer own.drop(&ref_arr);
            var got_arr = try tnx.hint8_decode.gemvHint8Fused(x_in, wq, ws, .bfloat16, s);
            defer own.drop(&got_arr);

            const ref_f = try readF32(ref_arr, s);
            defer alloc.free(ref_f);
            const got_f = try readF32(got_arr, s);
            defer alloc.free(got_f);
            const c_val = cosine(ref_f, got_f);
            const m_val_d = maxAbsDiff(ref_f, got_f);
            std.debug.print("  [d5 parity fused-gemv M=3 N={d}] cos={d:.7} max={d:.5}\n", .{ n_dim, c_val, m_val_d });
            try testing.expect(c_val >= 0.99999);
            try testing.expect(m_val_d <= 0.15);
        }
    }

    // 2) moeRotRouterGateSharedM & moeGemvStage1WithSharedM parity at M=3 (K=2048, I=512, E=256, topk=8)
    {
        const e_cnt: c_int = 256;
        const inter: c_int = 512;
        const topk: c_int = 8;
        const tp_m: c_int = m_val * topk;
        const nb_k: c_int = @divExact(k_dim, 256);

        var x_m = try makeRandBf16(9503, &[_]c_int{ m_val, k_dim }, 0.25, s);
        defer own.drop(&x_m);
        var w_r = try makeRandBf16(9504, &[_]c_int{ k_dim, e_cnt }, 0.25, s);
        defer own.drop(&w_r);
        var w_sg = try makeRandBf16(9505, &[_]c_int{ k_dim, 1 }, 0.25, s);
        defer own.drop(&w_sg);

        var r_ref = try tnx.hint8_moe_fused.moeRotRouterGate(x_m, w_r, w_sg, .bfloat16, s);
        defer r_ref.deinit();
        var r_got = try tnx.hint8_moe_fused.moeRotRouterGateSharedM(x_m, w_r, w_sg, .bfloat16, s);
        defer r_got.deinit();

        for ([_][2]mlx.mlx_array{
            .{ r_ref.x_rot, r_got.x_rot },
            .{ r_ref.r_logits, r_got.r_logits },
            .{ r_ref.sg_logit, r_got.sg_logit },
        }, 0..) |pair, pi| {
            const rf = try readF32(pair[0], s);
            defer alloc.free(rf);
            const gf = try readF32(pair[1], s);
            defer alloc.free(gf);
            const cv = cosine(rf, gf);
            const mv = maxAbsDiff(rf, gf);
            std.debug.print("  [d5 parity RotRouterGateSharedM out#{d}] cos={d:.7} max={d:.5}\n", .{ pi, cv, mv });
            try testing.expect(cv >= 0.999999);
            try testing.expect(mv <= 1e-2);
        }

        const gu_q_buf = try alloc.alloc(i8, @intCast(e_cnt * 2 * inter * k_dim));
        defer alloc.free(gu_q_buf);
        const gu_s_buf = try alloc.alloc(f32, @intCast(e_cnt * 2 * inter * nb_k));
        defer alloc.free(gu_s_buf);
        const sgu_q_buf = try alloc.alloc(i8, @intCast(2 * inter * k_dim));
        defer alloc.free(sgu_q_buf);
        const sgu_s_buf = try alloc.alloc(f32, @intCast(nb_k * 2 * inter));
        defer alloc.free(sgu_s_buf);
        for (gu_q_buf) |*v| v.* = rnd.intRangeAtMost(i8, -50, 50);
        for (gu_s_buf) |*v| v.* = (rnd.float(f32) * 0.01) + 0.002;
        for (sgu_q_buf) |*v| v.* = rnd.intRangeAtMost(i8, -50, 50);
        for (sgu_s_buf) |*v| v.* = (rnd.float(f32) * 0.01) + 0.002;

        var gu_q = mlx.mlx_array_new_data(gu_q_buf.ptr, &[_]c_int{ e_cnt, 2 * inter, k_dim }, 3, .int8);
        defer own.drop(&gu_q);
        var gu_s = mlx.mlx_array_new_data(gu_s_buf.ptr, &[_]c_int{ e_cnt, 2 * inter, nb_k }, 3, .float32);
        defer own.drop(&gu_s);
        var sgu_q = mlx.mlx_array_new_data(sgu_q_buf.ptr, &[_]c_int{ 2 * inter, k_dim }, 2, .int8);
        defer own.drop(&sgu_q);
        var sgu_s = mlx.mlx_array_new_data(sgu_s_buf.ptr, &[_]c_int{ nb_k, 2 * inter }, 2, .float32);
        defer own.drop(&sgu_s);

        var ind_p: [24]u32 = undefined;
        for (0..24) |ii| ind_p[ii] = @intCast((ii * 13 + 5) % 256);
        var ind_a = mlx.mlx_array_new_data(&ind_p, &[_]c_int{tp_m}, 1, .uint32);
        defer own.drop(&ind_a);

        var y1_ref = try tnx.hint8_moe_fused.moeGemvStage1WithShared(r_ref.x_rot, gu_q, gu_s, ind_a, sgu_q, sgu_s, m_val, k_dim, inter, topk, .bfloat16, s);
        defer own.drop(&y1_ref);
        var y1_got = try tnx.hint8_moe_fused.moeGemvStage1WithSharedM(r_ref.x_rot, gu_q, gu_s, ind_a, sgu_q, sgu_s, m_val, k_dim, inter, topk, .bfloat16, s);
        defer own.drop(&y1_got);

        const y1_rf = try readF32(y1_ref, s);
        defer alloc.free(y1_rf);
        const y1_gf = try readF32(y1_got, s);
        defer alloc.free(y1_gf);
        const c_s1 = cosine(y1_rf, y1_gf);
        const m_s1 = maxAbsDiff(y1_rf, y1_gf);
        std.debug.print("  [d5 parity Stage1WithSharedM M=3] cos={d:.7} max={d:.5}\n", .{ c_s1, m_s1 });
        try testing.expect(c_s1 >= 0.999999);
        try testing.expect(m_s1 <= 1e-2);
    }

    // 3) Cold M=3 microbenchmark under QWEN4_ROOFLINE=1
    if (do_bench) {
        const n_gdn: usize = 30;
        const n_moe: usize = 40;
        const e_cnt_b: c_int = 32;
        const inter: c_int = 512;
        const topk: c_int = 8;
        const n_qkvz: c_int = 12288;
        const cold_iters: usize = 4;

        // 3a) GDN qkvz 30x 2-disp vs fused
        var x_gdn = try makeRandBf16(9510, &[_]c_int{ m_val, k_dim }, 0.25, s);
        defer own.drop(&x_gdn);
        const wq_g = try alloc.alloc(mlx.mlx_array, n_gdn);
        const ws_g = try alloc.alloc(mlx.mlx_array, n_gdn);
        @memset(wq_g, .{});
        @memset(ws_g, .{});
        defer {
            freeSlice(wq_g);
            alloc.free(wq_g);
            freeSlice(ws_g);
            alloc.free(ws_g);
        }
        for (0..n_gdn) |lg| {
            wq_g[lg] = mlx.mlx_array_new();
            ws_g[lg] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_ones(&wq_g[lg], &[_]c_int{ n_qkvz, k_dim }, 2, .int8, s));
            try mlx.check(mlx.mlx_ones(&ws_g[lg], &[_]c_int{ @divExact(k_dim, 256), n_qkvz }, 2, .float32, s));
        }
        try evalAll(wq_g);
        try evalAll(ws_g);

        const evalArrList = struct {
            fn go(arrs: []const mlx.mlx_array) !void {
                const ev = mlx.mlx_vector_array_new_data(arrs.ptr, arrs.len);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_eval(ev));
            }
        }.go;

        var outs_g: [n_gdn]mlx.mlx_array = @splat(.{});
        defer freeSlice(&outs_g);
        // Warmup
        {
            var xr_w = try tnx.rotateHint8XWithDtype(x_gdn, .bfloat16, s);
            var y_w1 = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(xr_w, wq_g[0], ws_g[0], .bfloat16, 4, s);
            var y_w2 = try tnx.hint8_decode.gemvHint8Fused(x_gdn, wq_g[0], ws_g[0], .bfloat16, s);
            try evalArrList(&[_]mlx.mlx_array{ xr_w, y_w1, y_w2 });
            own.drop(&xr_w);
            own.drop(&y_w1);
            own.drop(&y_w2);
        }
        var t_qkvz_2d: f64 = 1e9;
        var t_qkvz_f: f64 = 1e9;
        for (0..cold_iters) |_| {
            {
                var clk = RooflineClock.begin();
                for (0..n_gdn) |lg| {
                    var xr = try tnx.rotateHint8XWithDtype(x_gdn, .bfloat16, s);
                    defer own.drop(&xr);
                    outs_g[lg] = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(xr, wq_g[lg], ws_g[lg], .bfloat16, 4, s);
                }
                clk.markEncode();
                try evalArrList(&outs_g);
                const smp = clk.finish(n_gdn);
                const g_tot = smp.call_ms * @as(f64, @floatFromInt(n_gdn));
                if (g_tot < t_qkvz_2d) t_qkvz_2d = g_tot;
                freeSlice(&outs_g);
            }
            {
                var clk = RooflineClock.begin();
                for (0..n_gdn) |lg| {
                    outs_g[lg] = try tnx.hint8_decode.gemvHint8Fused(x_gdn, wq_g[lg], ws_g[lg], .bfloat16, s);
                }
                clk.markEncode();
                try evalArrList(&outs_g);
                const smp = clk.finish(n_gdn);
                const g_tot = smp.call_ms * @as(f64, @floatFromInt(n_gdn));
                if (g_tot < t_qkvz_f) t_qkvz_f = g_tot;
                freeSlice(&outs_g);
            }
        }

        // 3b) MoE 40x RotRouterGate+Stage1WithShared base vs V2 SharedM
        const gq_m = try alloc.alloc(mlx.mlx_array, n_moe);
        const gs_m = try alloc.alloc(mlx.mlx_array, n_moe);
        const wr_m = try alloc.alloc(mlx.mlx_array, n_moe);
        const wsg_m = try alloc.alloc(mlx.mlx_array, n_moe);
        const sguq_m = try alloc.alloc(mlx.mlx_array, n_moe);
        const sgus_m = try alloc.alloc(mlx.mlx_array, n_moe);
        @memset(gq_m, .{});
        @memset(gs_m, .{});
        @memset(wr_m, .{});
        @memset(wsg_m, .{});
        @memset(sguq_m, .{});
        @memset(sgus_m, .{});
        defer {
            freeSlice(gq_m);
            alloc.free(gq_m);
            freeSlice(gs_m);
            alloc.free(gs_m);
            freeSlice(wr_m);
            alloc.free(wr_m);
            freeSlice(wsg_m);
            alloc.free(wsg_m);
            freeSlice(sguq_m);
            alloc.free(sguq_m);
            freeSlice(sgus_m);
            alloc.free(sgus_m);
        }
        for (0..n_moe) |li| {
            gq_m[li] = mlx.mlx_array_new();
            gs_m[li] = mlx.mlx_array_new();
            wr_m[li] = mlx.mlx_array_new();
            wsg_m[li] = mlx.mlx_array_new();
            sguq_m[li] = mlx.mlx_array_new();
            sgus_m[li] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_ones(&gq_m[li], &[_]c_int{ e_cnt_b, 2 * inter, k_dim }, 3, .int8, s));
            try mlx.check(mlx.mlx_ones(&gs_m[li], &[_]c_int{ e_cnt_b, 2 * inter, @divExact(k_dim, 256) }, 3, .float32, s));
            try mlx.check(mlx.mlx_ones(&wr_m[li], &[_]c_int{ k_dim, e_cnt_b }, 2, .bfloat16, s));
            try mlx.check(mlx.mlx_ones(&wsg_m[li], &[_]c_int{ k_dim, 1 }, 2, .bfloat16, s));
            try mlx.check(mlx.mlx_ones(&sguq_m[li], &[_]c_int{ 2 * inter, k_dim }, 2, .int8, s));
            try mlx.check(mlx.mlx_ones(&sgus_m[li], &[_]c_int{ @divExact(k_dim, 256), 2 * inter }, 2, .float32, s));
        }
        try evalAll(gq_m);
        try evalAll(gs_m);
        try evalAll(wr_m);
        try evalAll(wsg_m);
        try evalAll(sguq_m);
        try evalAll(sgus_m);

        var ind_b: [24]u32 = undefined;
        for (0..24) |ii| ind_b[ii] = @intCast(ii);
        var ind_arr_b = mlx.mlx_array_new_data(&ind_b, &[_]c_int{m_val * topk}, 1, .uint32);
        defer own.drop(&ind_arr_b);

        // Warmup
        {
            var r_b = try tnx.hint8_moe_fused.moeRotRouterGate(x_gdn, wr_m[0], wsg_m[0], .bfloat16, s);
            defer r_b.deinit();
            var y_b = try tnx.hint8_moe_fused.moeGemvStage1WithShared(r_b.x_rot, gq_m[0], gs_m[0], ind_arr_b, sguq_m[0], sgus_m[0], m_val, k_dim, inter, topk, .bfloat16, s);
            defer own.drop(&y_b);
            var r_v2 = try tnx.hint8_moe_fused.moeRotRouterGateSharedM(x_gdn, wr_m[0], wsg_m[0], .bfloat16, s);
            defer r_v2.deinit();
            var y_v2 = try tnx.hint8_moe_fused.moeGemvStage1WithSharedM(r_v2.x_rot, gq_m[0], gs_m[0], ind_arr_b, sguq_m[0], sgus_m[0], m_val, k_dim, inter, topk, .bfloat16, s);
            defer own.drop(&y_v2);
            try evalArrList(&[_]mlx.mlx_array{ y_b, y_v2 });
        }

        var outs_m: [n_moe * 3]mlx.mlx_array = @splat(.{});
        defer freeSlice(&outs_m);
        var t_moe_v1: f64 = 1e9;
        var t_moe_v2: f64 = 1e9;
        for (0..cold_iters) |_| {
            {
                var clk = RooflineClock.begin();
                for (0..n_moe) |li| {
                    var rr = try tnx.hint8_moe_fused.moeRotRouterGate(x_gdn, wr_m[li], wsg_m[li], .bfloat16, s);
                    outs_m[li * 3 + 0] = try tnx.hint8_moe_fused.moeGemvStage1WithShared(rr.x_rot, gq_m[li], gs_m[li], ind_arr_b, sguq_m[li], sgus_m[li], m_val, k_dim, inter, topk, .bfloat16, s);
                    outs_m[li * 3 + 1] = own.take(&rr.r_logits).unwrap();
                    outs_m[li * 3 + 2] = own.take(&rr.sg_logit).unwrap();
                    rr.deinit();
                }
                clk.markEncode();
                try evalArrList(&outs_m);
                const smp = clk.finish(n_moe);
                const m_tot = smp.call_ms * @as(f64, @floatFromInt(n_moe));
                if (m_tot < t_moe_v1) t_moe_v1 = m_tot;
                freeSlice(&outs_m);
            }
            {
                var clk = RooflineClock.begin();
                for (0..n_moe) |li| {
                    var rr = try tnx.hint8_moe_fused.moeRotRouterGateSharedM(x_gdn, wr_m[li], wsg_m[li], .bfloat16, s);
                    outs_m[li * 3 + 0] = try tnx.hint8_moe_fused.moeGemvStage1WithSharedM(rr.x_rot, gq_m[li], gs_m[li], ind_arr_b, sguq_m[li], sgus_m[li], m_val, k_dim, inter, topk, .bfloat16, s);
                    outs_m[li * 3 + 1] = own.take(&rr.r_logits).unwrap();
                    outs_m[li * 3 + 2] = own.take(&rr.sg_logit).unwrap();
                    rr.deinit();
                }
                clk.markEncode();
                try evalArrList(&outs_m);
                const smp = clk.finish(n_moe);
                const m_tot = smp.call_ms * @as(f64, @floatFromInt(n_moe));
                if (m_tot < t_moe_v2) t_moe_v2 = m_tot;
                freeSlice(&outs_m);
            }
        }
        std.debug.print("  [d5 M=3 Cold] GDN qkvz 30x: 2disp={d:.3}ms fused={d:.3}ms || MoE Rot+S1Shared 40x: base={d:.3}ms v2={d:.3}ms\n", .{
            t_qkvz_2d, t_qkvz_f, t_moe_v1, t_moe_v2,
        });
    }
    std.debug.print("gpu-q4h8: Decode Wave 5 gemvHint8Fused & MoE Mega5 V2 parity -> ok\n", .{});
}

test "gpu-q4h8: Decode Wave 6 D6-1..D6-4 parity and Cold M=3 microbench" {
    const dev = mlx.mlx_device_new_type(.gpu, 0);
    defer _ = mlx.mlx_device_free(dev);
    const s = mlx.mlx_stream_new_device(dev);
    defer _ = mlx.mlx_stream_free(s);

    const alloc = std.heap.c_allocator;
    const do_bench = if (std.c.getenv("QWEN4_ROOFLINE")) |v| std.mem.eql(u8, std.mem.sliceTo(v, 0), "1") else false;

    const c_env = struct {
        extern fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern fn unsetenv(name: [*:0]const u8) c_int;
    };

    // 1) D6-1: gemvHint8PreRotatedWithPipe (NSG=2/4/8, pipe=false/true) at M=3 on (12288, 2048) & (9856, 2048)
    {
        const m_val: c_int = 3;
        const k_dim: c_int = 2048;
        var prng = std.Random.DefaultPrng.init(6100);
        const rnd = prng.random();
        var x_in = try makeRandBf16(6101, &[_]c_int{ m_val, k_dim }, 0.3, s);
        defer own.drop(&x_in);
        var x_rot = try tnx.rotateHint8XWithDtype(x_in, .bfloat16, s);
        defer own.drop(&x_rot);

        for ([_]c_int{ 12288, 9856 }) |n_dim| {
            const wq_buf = try alloc.alloc(i8, @intCast(n_dim * k_dim));
            defer alloc.free(wq_buf);
            for (wq_buf) |*w| w.* = @intCast(@as(i32, rnd.intRangeAtMost(i32, -64, 64)));
            var wq = mlx.mlx_array_new_data(wq_buf.ptr, &[_]c_int{ n_dim, k_dim }, 2, .int8);
            defer own.drop(&wq);

            const ws_buf = try alloc.alloc(f32, @intCast(n_dim));
            defer alloc.free(ws_buf);
            for (ws_buf) |*v| v.* = rnd.float(f32) * 0.01 + 0.002;
            var ws = mlx.mlx_array_new_data(ws_buf.ptr, &[_]c_int{n_dim}, 1, .float32);
            defer own.drop(&ws);

            var y_ref = try tnx.hint8_decode.gemvHint8PreRotatedWithPipe(x_rot, wq, ws, .bfloat16, 4, false, s);
            defer own.drop(&y_ref);
            const ref_f = try readF32(y_ref, s);
            defer alloc.free(ref_f);

            for ([_]struct { nsg: c_int, pipe: bool }{
                .{ .nsg = 2, .pipe = false },
                .{ .nsg = 2, .pipe = true },
                .{ .nsg = 4, .pipe = true },
                .{ .nsg = 8, .pipe = false },
                .{ .nsg = 8, .pipe = true },
            }) |cfg| {
                var y_got = try tnx.hint8_decode.gemvHint8PreRotatedWithPipe(x_rot, wq, ws, .bfloat16, cfg.nsg, cfg.pipe, s);
                defer own.drop(&y_got);
                const got_f = try readF32(y_got, s);
                defer alloc.free(got_f);
                const c_v = cosine(ref_f, got_f);
                const m_v = maxAbsDiff(ref_f, got_f);
                std.debug.print("  [d6-1 parity N={d} NSG={d} PIPE={any}] cos={d:.7} max={d:.5}\n", .{ n_dim, cfg.nsg, cfg.pipe, c_v, m_v });
                try testing.expect(c_v >= 0.999999);
                try testing.expect(m_v <= 2e-2);
            }
        }
    }

    // 2) D6-2: attnPrepFromJoinedWithIdxQ vs attnPrepFromJoined + qsaPrepIdxQ, and qsaScoreDecodeWithExtra vs split score
    {
        const m_val: c_int = 3;
        const hq: c_int = 16;
        const hk: c_int = 2;
        const hd: c_int = 256;
        const n_idx: c_int = 4;
        const idx_hd: c_int = 128;
        const rd: c_int = 64;
        const j_stride: c_int = hq * hd * 2 + 2 * hk * hd + (n_idx + 1) * idx_hd; // 9856
        const rope_theta: f32 = 10_000_000.0;
        const eps: f32 = 1e-6;
        const abs_pos0: c_int = 130;

        var j_all = try makeRandBf16(6201, &[_]c_int{ m_val, j_stride }, 0.35, s);
        defer own.drop(&j_all);
        var q_nw = try makeRandBf16(6202, &[_]c_int{hd}, 0.8, s);
        defer own.drop(&q_nw);
        var k_nw = try makeRandBf16(6203, &[_]c_int{hd}, 0.8, s);
        defer own.drop(&k_nw);
        var iq_nw = try makeRandBf16(6204, &[_]c_int{idx_hd}, 0.8, s);
        defer own.drop(&iq_nw);
        var ik_nw = try makeRandBf16(6205, &[_]c_int{idx_hd}, 0.8, s);
        defer own.drop(&ik_nw);

        var ang_buf: [m_val * rd]f32 = undefined;
        var pos_buf: [m_val]i32 = undefined;
        for (0..@intCast(m_val)) |ri| {
            const p = @as(f64, @floatFromInt(abs_pos0 + @as(c_int, @intCast(ri))));
            pos_buf[ri] = abs_pos0 + @as(c_int, @intCast(ri));
            for (0..32) |pi| {
                const inv_f = std.math.pow(f64, @as(f64, rope_theta), -@as(f64, @floatFromInt(2 * pi)) / @as(f64, rd));
                const th = p * inv_f;
                ang_buf[ri * @as(usize, rd) + pi] = @floatCast(@cos(th));
                ang_buf[ri * @as(usize, rd) + 32 + pi] = @floatCast(@sin(th));
            }
        }
        var angles = mlx.mlx_array_new_data(&ang_buf, &[_]c_int{ m_val, rd }, 2, .float32);
        defer own.drop(&angles);
        var pos_arr = mlx.mlx_array_new_data(&pos_buf, &[_]c_int{m_val}, 1, .int32);
        defer own.drop(&pos_arr);

        var p_ref = try tnx.qwen4.epilogue.attnPrepFromJoined(j_all, q_nw, k_nw, angles, hq, hk, m_val, rd, n_idx, idx_hd, true, eps, s);
        defer p_ref.deinit();
        var j3 = mlx.mlx_array_new();
        defer own.drop(&j3);
        try mlx.check(mlx.mlx_reshape(&j3, j_all, &[_]c_int{ 1, m_val, j_stride }, 3, s));
        const idx_base: c_int = hq * hd * 2 + 2 * hk * hd;
        const i_w: c_int = (n_idx + 1) * idx_hd;
        var qk_sl = mlx.mlx_array_new();
        defer own.drop(&qk_sl);
        try mlx.check(mlx.mlx_slice(&qk_sl, j3, &[_]c_int{ 0, 0, idx_base }, 3, &[_]c_int{ 1, m_val, idx_base + i_w }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        var q_idx_ref = try tnx.qsa.qsaPrepIdxQ(qk_sl, iq_nw, pos_arr, m_val, rd, rope_theta, eps, s);
        defer own.drop(&q_idx_ref);

        var p_fus = try tnx.qwen4.epilogue.attnPrepFromJoinedWithIdxQ(j_all, q_nw, k_nw, iq_nw, angles, hq, hk, m_val, rd, n_idx, idx_hd, true, eps, s);
        defer p_fus.deinit();

        const qr_ref = try readF32(p_ref.q_rope, s);
        defer alloc.free(qr_ref);
        const qr_fus = try readF32(p_fus.q_rope, s);
        defer alloc.free(qr_fus);
        const kr_ref = try readF32(p_ref.k_rope, s);
        defer alloc.free(kr_ref);
        const kr_fus = try readF32(p_fus.k_rope, s);
        defer alloc.free(kr_fus);
        const qi_ref = try readF32(q_idx_ref, s);
        defer alloc.free(qi_ref);
        const qi_fus = try readF32(p_fus.q_idx, s);
        defer alloc.free(qi_fus);

        const c_qi = cosine(qi_ref, qi_fus);
        const m_qi = maxAbsDiff(qi_ref, qi_fus);
        std.debug.print("  [d6-2a parity attnPrepWithIdxQ] q_rope cos={d:.7} | q_idx cos={d:.7} max={d:.5}\n", .{ cosine(qr_ref, qr_fus), c_qi, m_qi });
        try testing.expect(cosine(qr_ref, qr_fus) >= 0.999999);
        try testing.expect(cosine(kr_ref, kr_fus) >= 0.999999);
        try testing.expect(c_qi >= 0.999999);
        try testing.expect(m_qi <= 2e-2);

        const nb_hist: c_int = 64;
        const ratio: c_int = 4;
        var pooled_k = try makeRandBf16(6210, &[_]c_int{ 1, nb_hist, idx_hd }, 0.35, s);
        defer own.drop(&pooled_k);

        for ([_]struct { nq: c_int, htail: c_int }{
            .{ .nq = 4, .htail = 0 },
            .{ .nq = 3, .htail = 2 },
            .{ .nq = 6, .htail = 3 },
        }) |tc_q| {
            const n_q = tc_q.nq;
            const n_htail = tc_q.htail;
            const n_extra: c_int = @divTrunc(n_htail + n_q, ratio); // >= 1
            var q_tc = try makeRandBf16(6220 + @as(u64, @intCast(n_q * 10 + n_htail)), &[_]c_int{ 1, n_idx, n_q, idx_hd }, 0.35, s);
            defer own.drop(&q_tc);
            var kraw_tc = try makeRandBf16(6230 + @as(u64, @intCast(n_q * 10 + n_htail)), &[_]c_int{ 1, n_q, idx_hd }, 0.35, s);
            defer own.drop(&kraw_tc);
            var tail_owned: mlx.mlx_array = .{};
            defer own.drop(&tail_owned);
            if (n_htail > 0) {
                tail_owned = try makeRandBf16(6240 + @as(u64, @intCast(n_q * 10 + n_htail)), &[_]c_int{ 1, n_htail, idx_hd }, 0.35, s);
            }
            const tail_opt: ?mlx.mlx_array = if (n_htail > 0) tail_owned else null;

            var gids_buf: [2 * 8 * 4]i32 = @splat(0);
            var vflags_buf: [2 * 8]i32 = @splat(0);
            for (0..@intCast(n_extra)) |bi| {
                const end_pos = (@as(c_int, @intCast(bi)) + 1) * ratio;
                const start_pos = @as(c_int, @intCast(bi)) * ratio;
                for (0..@intCast(n_q)) |r| {
                    const vis_i = bi * @as(usize, @intCast(n_q)) + r;
                    const completed = (n_htail + @as(c_int, @intCast(r)) + 1) >= end_pos;
                    vflags_buf[vis_i] = if (completed) 1 else 0;
                    if (!completed) continue;
                    for (0..4) |j| {
                        gids_buf[vis_i * 4 + j] = start_pos + @as(c_int, @intCast(j));
                    }
                }
            }
            var g_arr = mlx.mlx_array_new_data(&gids_buf, &[_]c_int{n_extra * n_q * ratio}, 1, .int32);
            defer own.drop(&g_arr);
            var v_arr = mlx.mlx_array_new_data(&vflags_buf, &[_]c_int{n_extra * n_q}, 1, .int32);
            defer own.drop(&v_arr);

            var sc_hist = try tnx.qsa.qsaScoreFused(q_tc, pooled_k, s);
            defer own.drop(&sc_hist);
            var cat_owned: mlx.mlx_array = .{};
            defer own.drop(&cat_owned);
            const cat_raw = if (tail_opt) |t_arr| blk_cat: {
                const cp = [_]mlx.mlx_array{ t_arr, kraw_tc };
                const cv = mlx.mlx_vector_array_new_data(&cp, 2);
                defer _ = mlx.mlx_vector_array_free(cv);
                try mlx.check(mlx.mlx_concatenate_axis(&cat_owned, cv, 1, s));
                break :blk_cat cat_owned;
            } else kraw_tc;
            const cat_rows = n_htail + n_q;
            var cat_2d = mlx.mlx_array_new();
            defer own.drop(&cat_2d);
            try mlx.check(mlx.mlx_reshape(&cat_2d, cat_raw, &[_]c_int{ cat_rows, idx_hd }, 2, s));
            var sc_ex = try tnx.qsa.qsaScoreExtraBlocks(q_tc, cat_2d, ik_nw, g_arr, v_arr, n_q, n_extra, ratio, rd, nb_hist * ratio, rope_theta, eps, s);
            defer own.drop(&sc_ex);
            const sp = [_]mlx.mlx_array{ sc_hist, sc_ex };
            const svec = mlx.mlx_vector_array_new_data(&sp, 2);
            defer _ = mlx.mlx_vector_array_free(svec);
            var tot_ref = mlx.mlx_array_new();
            defer own.drop(&tot_ref);
            try mlx.check(mlx.mlx_concatenate_axis(&tot_ref, svec, 2, s));

            var tot_fus = try tnx.qsa.qsaScoreDecodeWithExtra(q_tc, pooled_k, tail_opt, kraw_tc, ik_nw, g_arr, v_arr, n_q, nb_hist, n_extra, ratio, n_htail, rd, nb_hist * ratio, rope_theta, eps, s);
            defer own.drop(&tot_fus);

            const sr_f = try readF32(tot_ref, s);
            defer alloc.free(sr_f);
            const sf_f = try readF32(tot_fus, s);
            defer alloc.free(sf_f);
            try testing.expectEqual(sr_f.len, sf_f.len);
            var max_fin: f32 = 0.0;
            var dot: f64 = 0.0;
            var na: f64 = 0.0;
            var nb: f64 = 0.0;
            for (sr_f, sf_f) |ra, rb| {
                if (std.math.isInf(ra) or std.math.isInf(rb)) {
                    try testing.expect(std.math.isInf(ra) and ra < 0 and std.math.isInf(rb) and rb < 0);
                    continue;
                }
                max_fin = @max(max_fin, @abs(ra - rb));
                dot += @as(f64, ra) * @as(f64, rb);
                na += @as(f64, ra) * @as(f64, ra);
                nb += @as(f64, rb) * @as(f64, rb);
            }
            const cos_fin: f64 = dot / (@sqrt(na) * @sqrt(nb) + 1e-12);
            std.debug.print("  [d6-2b parity qsaScoreDecodeWithExtra htail={d}] cos={d:.7} max={d:.5}\n", .{ n_htail, cos_fin, max_fin });
            try testing.expect(cos_fin >= 0.999999);
            try testing.expect(max_fin <= 2e-2);
        }
    }

    // 3) D6-3: gdnVerifyTreeSingleDispatchWithFinalState vs gdnVerifyTreeSingleDispatch + gdn_dec.replay
    {
        const m_val: c_int = 3;
        const hk: c_int = 16;
        const hv: c_int = 32;
        const dk: c_int = 128;
        const dv: c_int = 128;
        const q_dim = hk * dk;
        const v_dim = hv * dv;
        const c_dim = 2 * q_dim + v_dim;
        const j_stride = c_dim + v_dim;

        var j_all = try makeRandBf16(6301, &[_]c_int{ 1, m_val, j_stride }, 0.25, s);
        defer own.drop(&j_all);
        var x_in = try makeRandBf16(6302, &[_]c_int{ 1, m_val, 2048 }, 0.25, s);
        defer own.drop(&x_in);
        var w_ab = try makeRandBf16(6303, &[_]c_int{ 2048, 2 * hv }, 0.05, s);
        defer own.drop(&w_ab);
        var conv_in = try makeRandBf16(6304, &[_]c_int{ 1, 3, c_dim }, 0.15, s);
        defer own.drop(&conv_in);
        var ssm_in = try makeRandBf16(6305, &[_]c_int{ 1, hv, dv, dk }, 0.05, s);
        defer own.drop(&ssm_in);
        var conv_w = try makeRandBf16(6306, &[_]c_int{ c_dim, 4, 1 }, 0.15, s);
        defer own.drop(&conv_w);
        var a_log = try makeRandBf16(6307, &[_]c_int{hv}, 0.2, s);
        defer own.drop(&a_log);
        var dt_bias = try makeRandBf16(6308, &[_]c_int{hv}, 0.1, s);
        defer own.drop(&dt_bias);
        var norm_w = try makeRandBf16(6309, &[_]c_int{dv}, 0.5, s);
        defer own.drop(&norm_w);
        var q_sc = try makeRandBf16(6310, &[_]c_int{1}, 0.08, s);
        defer own.drop(&q_sc);
        var k_sc = try makeRandBf16(6311, &[_]c_int{1}, 0.08, s);
        defer own.drop(&k_sc);

        const parents = [_]i32{ -1, 0, 1 };
        var tab_buf: [18]i32 = undefined;
        gdn_dec.treeTable(&parents, &tab_buf);
        var tab_arr = mlx.mlx_array_new_data(&tab_buf, &[_]c_int{18}, 1, .int32);
        defer own.drop(&tab_arr);

        var d1 = try tnx.qwen4.epilogue.gdnVerifyTreeSingleDispatch(
            j_all,
            x_in,
            w_ab,
            conv_in,
            ssm_in,
            conv_w,
            a_log,
            dt_bias,
            q_sc,
            k_sc,
            tab_arr,
            norm_w,
            1e-6,
            hk,
            hv,
            dk,
            dv,
            m_val,
            true,
            .bfloat16,
            s,
        );
        defer d1.deinit();
        const path = [_]i32{ 0, 1, 2 };
        var conv_rows: [3]i32 = undefined;
        for (0..3) |ci| {
            const ps = path.len + ci;
            conv_rows[ci] = 3 + path[ps - 3];
        }
        const pw: gdn_dec.Prework = .{ .k = d1.k, .v = d1.v, .gb = d1.gb };
        var rep = (try gdn_dec.replay(.{ .hk = hk, .hv = hv, .dk = dk, .dv = dv }, ssm_in, pw, &path, d1.conv_input, conv_rows, s)) orelse return error.GdnReplayNull;
        defer own.drop(&rep.ssm_state);
        defer own.drop(&rep.conv_state);

        var df = try tnx.qwen4.epilogue.gdnVerifyTreeSingleDispatchWithFinalState(
            j_all,
            x_in,
            w_ab,
            conv_in,
            ssm_in,
            conv_w,
            a_log,
            dt_bias,
            q_sc,
            k_sc,
            tab_arr,
            norm_w,
            1e-6,
            hk,
            hv,
            dk,
            dv,
            m_val,
            true,
            .bfloat16,
            s,
        );
        defer df.deinit();

        const xr_r = try readF32(d1.x_rot, s);
        defer alloc.free(xr_r);
        const xr_g = try readF32(df.x_rot, s);
        defer alloc.free(xr_g);
        const cs_r = try readF32(rep.conv_state, s);
        defer alloc.free(cs_r);
        const cs_g = try readF32(df.conv_out, s);
        defer alloc.free(cs_g);
        const ss_r = try readF32(rep.ssm_state, s);
        defer alloc.free(ss_r);
        const ss_g = try readF32(df.state_out, s);
        defer alloc.free(ss_g);
        std.debug.print("  [d6-3 parity GDNFinal] x_rot cos={d:.7} | conv cos={d:.7} max={d:.5} | ssm cos={d:.7} max={d:.5}\n", .{
            cosine(xr_r, xr_g), cosine(cs_r, cs_g), maxAbsDiff(cs_r, cs_g), cosine(ss_r, ss_g), maxAbsDiff(ss_r, ss_g),
        });
        try testing.expect(cosine(xr_r, xr_g) >= 0.999999);
        try testing.expect(cosine(cs_r, cs_g) >= 0.999999);
        try testing.expect(maxAbsDiff(cs_r, cs_g) <= 2e-2);
        try testing.expect(cosine(ss_r, ss_g) >= 0.999999);
        try testing.expect(maxAbsDiff(ss_r, ss_g) <= 2e-2);
    }

    // 4) D6-4: hcSiluRotUpMix2RotJhsWithInj (HC_WITH_ROT_OUT=2) vs hcSiluRotUpMix2RotWithInj + hcSiluRotUpMix2WithInj+rotateHint8X
    {
        const m_val: c_int = 3;
        const hc_cnt: c_int = 4;
        const hidden: c_int = 2048;
        var prng = std.Random.DefaultPrng.init(6400);
        const rnd = prng.random();

        const up_q_buf = try alloc.alloc(i8, @intCast(hc_cnt * hidden * 256));
        defer alloc.free(up_q_buf);
        for (up_q_buf) |*w| w.* = @intCast(@as(i32, rnd.intRangeAtMost(i32, -64, 64)));
        var up_q = mlx.mlx_array_new_data(up_q_buf.ptr, &[_]c_int{ hc_cnt * hidden, 256 }, 2, .int8);
        defer own.drop(&up_q);

        const up_s_buf = try alloc.alloc(f32, @intCast(hc_cnt * hidden));
        defer alloc.free(up_s_buf);
        for (up_s_buf) |*v| v.* = rnd.float(f32) * 0.01 + 0.002;
        var up_s = mlx.mlx_array_new_data(up_s_buf.ptr, &[_]c_int{hc_cnt * hidden}, 1, .float32);
        defer own.drop(&up_s);

        var hw = hc.HcWeights{
            .norm_w = .{},
            .down = .{ .bf16 = .{} },
            .up = .{ .hint8 = .{
                .q = up_q,
                .s = up_s,
                .rows = hc_cnt * hidden,
                .cols = 256,
                .fmt = .{ .scale = .row },
            } },
            .inject = null,
        };
        try hc.prepareUpJhs(&hw, hc_cnt, hidden, s);
        defer {
            own.drop(&hw.up_jhs_q);
            own.drop(&hw.up_jhs_s);
        }

        var dp = try makeRandBf16(6401, &[_]c_int{ m_val, 8, 256 }, 0.12, s);
        defer own.drop(&dp);
        var n4 = try makeRandBf16(6402, &[_]c_int{ 1, m_val, hc_cnt, hidden }, 0.25, s);
        defer own.drop(&n4);
        var injp = try makeRandBf16(6403, &[_]c_int{ m_val, hc_cnt, hc_cnt }, 0.2, s);
        defer own.drop(&injp);

        var dp_f = mlx.mlx_array_new();
        defer own.drop(&dp_f);
        try mlx.check(mlx.mlx_astype(&dp_f, dp, .float32, s));
        var injp_f = mlx.mlx_array_new();
        defer own.drop(&injp_f);
        try mlx.check(mlx.mlx_astype(&injp_f, injp, .float32, s));

        _ = c_env.setenv("TNX_HC_L2_COL_SG", "1", 1);
        _ = c_env.setenv("TNX_HC_L2_NSG", "8", 1);
        var ref_rot = try tnx.qwen4.hc.hcSiluRotUpMix2RotWithInj(dp_f, up_q, up_s, n4, injp_f, hc_cnt, hidden, m_val, .bfloat16, s);
        defer ref_rot.deinit();
        var ref_sep = try tnx.qwen4.hc.hcSiluRotUpMix2WithInj(dp_f, up_q, up_s, n4, injp_f, hc_cnt, hidden, m_val, s);
        defer ref_sep.deinit();
        var sep_2d = mlx.mlx_array_new();
        defer own.drop(&sep_2d);
        try mlx.check(mlx.mlx_reshape(&sep_2d, ref_sep.mixed, &[_]c_int{ m_val, hidden }, 2, s));
        var sep_mrot = try tnx.rotateHint8XWithDtype(sep_2d, .bfloat16, s);
        defer own.drop(&sep_mrot);

        var v2 = try tnx.qwen4.hc.hcSiluRotUpMix2RotJhsWithInj(dp_f, hw.up_jhs_q, hw.up_jhs_s, n4, injp_f, hc_cnt, hidden, m_val, .bfloat16, s);
        defer v2.deinit();
        _ = c_env.unsetenv("TNX_HC_L2_COL_SG");
        _ = c_env.unsetenv("TNX_HC_L2_NSG");

        const rm_f = try readF32(ref_rot.mixed, s);
        defer alloc.free(rm_f);
        const rmr_f = try readF32(ref_rot.mixed_rot, s);
        defer alloc.free(rmr_f);
        const smr_f = try readF32(sep_mrot, s);
        defer alloc.free(smr_f);
        const ri_f = try readF32(ref_rot.inj, s);
        defer alloc.free(ri_f);
        const vm_f = try readF32(v2.mixed, s);
        defer alloc.free(vm_f);
        const vmr_f = try readF32(v2.mixed_rot, s);
        defer alloc.free(vmr_f);
        const vi_f = try readF32(v2.inj, s);
        defer alloc.free(vi_f);

        std.debug.print("  [d6-4 parity HC_ROT_V2] mixed cos={d:.7} | mixed_rot(vs rot) cos={d:.7} | mixed_rot(vs sep) cos={d:.7} | inj cos={d:.7}\n", .{
            cosine(rm_f, vm_f), cosine(rmr_f, vmr_f), cosine(smr_f, vmr_f), cosine(ri_f, vi_f),
        });
        try testing.expect(cosine(rm_f, vm_f) >= 0.99999);
        try testing.expect(maxAbsDiff(rm_f, vm_f) <= 2e-2);
        try testing.expect(cosine(rmr_f, vmr_f) >= 0.99999);
        try testing.expect(maxAbsDiff(rmr_f, vmr_f) <= 2e-2);
        try testing.expect(cosine(smr_f, vmr_f) >= 0.999999);
        try testing.expect(maxAbsDiff(smr_f, vmr_f) <= 1e-2);
        try testing.expect(cosine(ri_f, vi_f) >= 0.999999);
        try testing.expect(maxAbsDiff(ri_f, vi_f) <= 2e-2);
    }

    // 5) Cold M=3 microbenchmark for D6-1, D6-3, D6-4 when QWEN4_ROOFLINE=1
    if (do_bench) {
        const m_val: c_int = 3;
        const n_cold: usize = 30;
        const iters: usize = 5;
        var prng = std.Random.DefaultPrng.init(6500);
        const rnd = prng.random();

        // D6-1 Cold 30x GEMV (12288, 2048)
        var x_g = try makeRandBf16(6501, &[_]c_int{ m_val, 2048 }, 0.3, s);
        defer own.drop(&x_g);
        const wqs = try alloc.alloc(mlx.mlx_array, n_cold);
        defer alloc.free(wqs);
        @memset(wqs, .{});
        defer freeSlice(wqs);
        const wss = try alloc.alloc(mlx.mlx_array, n_cold);
        defer alloc.free(wss);
        @memset(wss, .{});
        defer freeSlice(wss);
        const wq_b = try alloc.alloc(i8, 12288 * 2048);
        defer alloc.free(wq_b);
        for (wq_b) |*v| v.* = @intCast(@as(i32, rnd.intRangeAtMost(i32, -32, 32)));
        const ws_b = try alloc.alloc(f32, 12288);
        defer alloc.free(ws_b);
        for (ws_b) |*v| v.* = 0.005;
        for (0..n_cold) |i| {
            wqs[i] = mlx.mlx_array_new_data(wq_b.ptr, &[_]c_int{ 12288, 2048 }, 2, .int8);
            wss[i] = mlx.mlx_array_new_data(ws_b.ptr, &[_]c_int{12288}, 1, .float32);
        }
        var gemv_outs: [n_cold]mlx.mlx_array = undefined;
        @memset(&gemv_outs, .{});
        for (0..2) |_| {
            for (0..n_cold) |i| gemv_outs[i] = try tnx.hint8_decode.gemvHint8PreRotatedWithPipe(x_g, wqs[i], wss[i], .bfloat16, 4, false, s);
            try evalAll(&gemv_outs);
            freeSlice(&gemv_outs);
        }

        var s_g_base = RooflineClock.begin();
        for (0..iters) |_| {
            for (0..n_cold) |i| gemv_outs[i] = try tnx.hint8_decode.gemvHint8PreRotatedWithPipe(x_g, wqs[i], wss[i], .bfloat16, 4, false, s);
            s_g_base.markEncode();
            try evalAll(&gemv_outs);
            freeSlice(&gemv_outs);
        }
        const r_g_base = s_g_base.finish(iters);

        var s_g_pipe = RooflineClock.begin();
        for (0..iters) |_| {
            for (0..n_cold) |i| gemv_outs[i] = try tnx.hint8_decode.gemvHint8PreRotatedWithPipe(x_g, wqs[i], wss[i], .bfloat16, 4, true, s);
            s_g_pipe.markEncode();
            try evalAll(&gemv_outs);
            freeSlice(&gemv_outs);
        }
        const r_g_pipe = s_g_pipe.finish(iters);

        var s_g_n2_pipe = RooflineClock.begin();
        for (0..iters) |_| {
            for (0..n_cold) |i| gemv_outs[i] = try tnx.hint8_decode.gemvHint8PreRotatedWithPipe(x_g, wqs[i], wss[i], .bfloat16, 2, true, s);
            s_g_n2_pipe.markEncode();
            try evalAll(&gemv_outs);
            freeSlice(&gemv_outs);
        }
        const r_g_n2_pipe = s_g_n2_pipe.finish(iters);

        // D6-3 Cold 30x GDN verify+replay vs FinalState
        const c_dim: c_int = 8192;
        var j_g = try makeRandBf16(6520, &[_]c_int{ 1, m_val, 12288 }, 0.2, s);
        defer own.drop(&j_g);
        var xg_in = try makeRandBf16(6521, &[_]c_int{ 1, m_val, 2048 }, 0.2, s);
        defer own.drop(&xg_in);
        var w_ab = try makeRandBf16(6522, &[_]c_int{ 2048, 64 }, 0.05, s);
        defer own.drop(&w_ab);
        var cin_g = try makeRandBf16(6523, &[_]c_int{ 1, 3, c_dim }, 0.1, s);
        defer own.drop(&cin_g);
        var conv_w = try makeRandBf16(6524, &[_]c_int{ c_dim, 4, 1 }, 0.1, s);
        defer own.drop(&conv_w);
        var a_log = try makeRandBf16(6525, &[_]c_int{32}, 0.2, s);
        defer own.drop(&a_log);
        var dt_bias = try makeRandBf16(6526, &[_]c_int{32}, 0.1, s);
        defer own.drop(&dt_bias);
        var norm_w = try makeRandBf16(6527, &[_]c_int{128}, 0.5, s);
        defer own.drop(&norm_w);
        var q_sc = try makeRandBf16(6528, &[_]c_int{1}, 0.08, s);
        defer own.drop(&q_sc);
        var k_sc = try makeRandBf16(6529, &[_]c_int{1}, 0.08, s);
        defer own.drop(&k_sc);
        const ssms = try alloc.alloc(mlx.mlx_array, n_cold);
        defer alloc.free(ssms);
        @memset(ssms, .{});
        defer freeSlice(ssms);
        for (0..n_cold) |i| ssms[i] = try makeRandBf16(6530 + i, &[_]c_int{ 1, 32, 128, 128 }, 0.05, s);
        const par = [_]i32{ -1, 0, 1 };
        var tbuf: [18]i32 = undefined;
        gdn_dec.treeTable(&par, &tbuf);
        var tarr = mlx.mlx_array_new_data(&tbuf, &[_]c_int{18}, 1, .int32);
        defer own.drop(&tarr);
        const path = [_]i32{ 0, 1, 2 };
        const conv_rows = [_]i32{ 3, 4, 5 };

        var ev_gdn: [3 * n_cold]mlx.mlx_array = undefined;
        @memset(&ev_gdn, .{});
        var c_split = RooflineClock.begin();
        for (0..iters) |_| {
            for (0..n_cold) |i| {
                var d1 = try tnx.qwen4.epilogue.gdnVerifyTreeSingleDispatch(j_g, xg_in, w_ab, cin_g, ssms[i], conv_w, a_log, dt_bias, q_sc, k_sc, tarr, norm_w, 1e-6, 16, 32, 128, 128, m_val, true, .bfloat16, s);
                const pw: gdn_dec.Prework = .{ .k = d1.k, .v = d1.v, .gb = d1.gb };
                const rep = (try gdn_dec.replay(.{ .hk = 16, .hv = 32, .dk = 128, .dv = 128 }, ssms[i], pw, &path, d1.conv_input, conv_rows, s)).?;
                ev_gdn[3 * i] = own.take(&d1.x_rot).unwrap();
                ev_gdn[3 * i + 1] = rep.conv_state;
                ev_gdn[3 * i + 2] = rep.ssm_state;
                d1.deinit();
            }
            c_split.markEncode();
            try evalAll(&ev_gdn);
            freeSlice(&ev_gdn);
        }
        const r_gdn_split = c_split.finish(iters);

        var c_fin = RooflineClock.begin();
        for (0..iters) |_| {
            for (0..n_cold) |i| {
                var df = try tnx.qwen4.epilogue.gdnVerifyTreeSingleDispatchWithFinalState(j_g, xg_in, w_ab, cin_g, ssms[i], conv_w, a_log, dt_bias, q_sc, k_sc, tarr, norm_w, 1e-6, 16, 32, 128, 128, m_val, true, .bfloat16, s);
                ev_gdn[3 * i] = own.take(&df.x_rot).unwrap();
                ev_gdn[3 * i + 1] = own.take(&df.conv_out).unwrap();
                ev_gdn[3 * i + 2] = own.take(&df.state_out).unwrap();
                df.deinit();
            }
            c_fin.markEncode();
            try evalAll(&ev_gdn);
            freeSlice(&ev_gdn);
        }
        const r_gdn_fin = c_fin.finish(iters);

        // D6-4 Cold 40x HC RotOut V1 vs V2
        const n_hc: usize = 40;
        var dp_h = try makeRandBf16(6601, &[_]c_int{ m_val, 8, 256 }, 0.12, s);
        defer own.drop(&dp_h);
        var n4_h = try makeRandBf16(6602, &[_]c_int{ 1, m_val, 4, 2048 }, 0.25, s);
        defer own.drop(&n4_h);
        var injp_h = try makeRandBf16(6603, &[_]c_int{ m_val, 4, 4 }, 0.2, s);
        defer own.drop(&injp_h);
        var dp_hf = mlx.mlx_array_new();
        defer own.drop(&dp_hf);
        try mlx.check(mlx.mlx_astype(&dp_hf, dp_h, .float32, s));
        var injp_hf = mlx.mlx_array_new();
        defer own.drop(&injp_hf);
        try mlx.check(mlx.mlx_astype(&injp_hf, injp_h, .float32, s));
        const hq_arr = try alloc.alloc(mlx.mlx_array, n_hc);
        defer alloc.free(hq_arr);
        @memset(hq_arr, .{});
        defer freeSlice(hq_arr);
        const hs_arr = try alloc.alloc(mlx.mlx_array, n_hc);
        defer alloc.free(hs_arr);
        @memset(hs_arr, .{});
        defer freeSlice(hs_arr);
        const hqb = try alloc.alloc(i8, 4 * 2048 * 256);
        defer alloc.free(hqb);
        for (hqb) |*v| v.* = @intCast(@as(i32, rnd.intRangeAtMost(i32, -32, 32)));
        const hsb = try alloc.alloc(f32, 4 * 2048);
        defer alloc.free(hsb);
        for (hsb) |*v| v.* = 0.005;
        for (0..n_hc) |i| {
            hq_arr[i] = mlx.mlx_array_new_data(hqb.ptr, &[_]c_int{ 4 * 2048, 256 }, 2, .int8);
            hs_arr[i] = mlx.mlx_array_new_data(hsb.ptr, &[_]c_int{4 * 2048}, 1, .float32);
        }
        var ev_hc: [3 * n_hc]mlx.mlx_array = undefined;
        @memset(&ev_hc, .{});

        _ = c_env.setenv("TNX_HC_L2_COL_SG", "1", 1);
        _ = c_env.setenv("TNX_HC_L2_NSG", "8", 1);
        var c_hcv1 = RooflineClock.begin();
        for (0..iters) |_| {
            for (0..n_hc) |i| {
                var r1 = try tnx.qwen4.hc.hcSiluRotUpMix2RotWithInj(dp_hf, hq_arr[i], hs_arr[i], n4_h, injp_hf, 4, 2048, m_val, .bfloat16, s);
                ev_hc[3 * i] = own.take(&r1.mixed).unwrap();
                ev_hc[3 * i + 1] = own.take(&r1.mixed_rot).unwrap();
                ev_hc[3 * i + 2] = own.take(&r1.inj).unwrap();
                r1.deinit();
            }
            c_hcv1.markEncode();
            try evalAll(&ev_hc);
            freeSlice(&ev_hc);
        }
        const r_hcv1 = c_hcv1.finish(iters);
        _ = c_env.unsetenv("TNX_HC_L2_COL_SG");
        _ = c_env.unsetenv("TNX_HC_L2_NSG");

        var c_hcv2 = RooflineClock.begin();
        for (0..iters) |_| {
            for (0..n_hc) |i| {
                var r2 = try tnx.qwen4.hc.hcSiluRotUpMix2RotJhsWithInj(dp_hf, hq_arr[i], hs_arr[i], n4_h, injp_hf, 4, 2048, m_val, .bfloat16, s);
                ev_hc[3 * i] = own.take(&r2.mixed).unwrap();
                ev_hc[3 * i + 1] = own.take(&r2.mixed_rot).unwrap();
                ev_hc[3 * i + 2] = own.take(&r2.inj).unwrap();
                r2.deinit();
            }
            c_hcv2.markEncode();
            try evalAll(&ev_hc);
            freeSlice(&ev_hc);
        }
        const r_hcv2 = c_hcv2.finish(iters);

        // D6-2 Cold 10x QSA AttnPrep+IdxScore split vs fused
        const n_attn: usize = 10;
        const n_hist_b: c_int = 64;
        var ja_b = try makeRandBf16(6650, &[_]c_int{ m_val, 9856 }, 0.35, s);
        defer own.drop(&ja_b);
        var qn_b = try makeRandBf16(6651, &[_]c_int{256}, 0.8, s);
        defer own.drop(&qn_b);
        var kn_b = try makeRandBf16(6652, &[_]c_int{256}, 0.8, s);
        defer own.drop(&kn_b);
        var iqn_b = try makeRandBf16(6653, &[_]c_int{128}, 0.8, s);
        defer own.drop(&iqn_b);
        var ikn_b = try makeRandBf16(6654, &[_]c_int{128}, 0.8, s);
        defer own.drop(&ikn_b);
        var pk_b = try makeRandBf16(6655, &[_]c_int{ 1, n_hist_b, 128 }, 0.35, s);
        defer own.drop(&pk_b);
        var tl_b = try makeRandBf16(6656, &[_]c_int{ 1, 2, 128 }, 0.35, s);
        defer own.drop(&tl_b);
        var ab_buf: [m_val * 64]f32 = @splat(0.5);
        var ang_b = mlx.mlx_array_new_data(&ab_buf, &[_]c_int{ m_val, 64 }, 2, .float32);
        defer own.drop(&ang_b);
        const pb_buf = [_]i32{ 258, 259, 260 };
        var pos_b = mlx.mlx_array_new_data(&pb_buf, &[_]c_int{m_val}, 1, .int32);
        defer own.drop(&pos_b);
        const gi_b = [_]i32{ 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4 };
        const vf_b = [_]i32{ 1, 1, 1, 0, 0, 1 };
        var ga_b = mlx.mlx_array_new_data(&gi_b, &[_]c_int{2 * m_val * 4}, 1, .int32);
        defer own.drop(&ga_b);
        var va_b = mlx.mlx_array_new_data(&vf_b, &[_]c_int{2 * m_val}, 1, .int32);
        defer own.drop(&va_b);

        var ev_qsa: [4 * n_attn]mlx.mlx_array = undefined;
        @memset(&ev_qsa, .{});
        var c_qsa_split = RooflineClock.begin();
        for (0..iters) |_| {
            for (0..n_attn) |i| {
                var p0 = try tnx.qwen4.epilogue.attnPrepFromJoined(ja_b, qn_b, kn_b, ang_b, 16, 2, m_val, 64, 4, 128, true, 1e-6, s);
                var j3b = mlx.mlx_array_new();
                defer own.drop(&j3b);
                try mlx.check(mlx.mlx_reshape(&j3b, ja_b, &[_]c_int{ 1, m_val, 9856 }, 3, s));
                var qk_b = mlx.mlx_array_new();
                defer own.drop(&qk_b);
                try mlx.check(mlx.mlx_slice(&qk_b, j3b, &[_]c_int{ 0, 0, 9216 }, 3, &[_]c_int{ 1, m_val, 9856 }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                own.drop(&j3b);
                var qi = try tnx.qsa.qsaPrepIdxQ(qk_b, iqn_b, pos_b, m_val, 64, 10_000_000.0, 1e-6, s);
                own.drop(&qk_b);
                var sh = try tnx.qsa.qsaScoreFused(qi, pk_b, s);
                var cat_b = mlx.mlx_array_new();
                defer own.drop(&cat_b);
                const cp_b = [_]mlx.mlx_array{ tl_b, p0.k_raw };
                const cv_b = mlx.mlx_vector_array_new_data(&cp_b, 2);
                try mlx.check(mlx.mlx_concatenate_axis(&cat_b, cv_b, 1, s));
                _ = mlx.mlx_vector_array_free(cv_b);
                var c2_b = mlx.mlx_array_new();
                defer own.drop(&c2_b);
                try mlx.check(mlx.mlx_reshape(&c2_b, cat_b, &[_]c_int{ 5, 128 }, 2, s));
                own.drop(&cat_b);
                var se = try tnx.qsa.qsaScoreExtraBlocks(qi, c2_b, ikn_b, ga_b, va_b, m_val, 2, 4, 64, 256, 10_000_000.0, 1e-6, s);
                own.drop(&c2_b);
                own.drop(&qi);
                const sp_b = [_]mlx.mlx_array{ sh, se };
                const sv_b = mlx.mlx_vector_array_new_data(&sp_b, 2);
                var ts_b = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_concatenate_axis(&ts_b, sv_b, 2, s));
                _ = mlx.mlx_vector_array_free(sv_b);
                own.drop(&sh);
                own.drop(&se);
                ev_qsa[4 * i] = own.take(&p0.q_rope).unwrap();
                ev_qsa[4 * i + 1] = own.take(&p0.k_rope).unwrap();
                ev_qsa[4 * i + 2] = own.take(&p0.v_t).unwrap();
                ev_qsa[4 * i + 3] = ts_b;
                p0.deinit();
            }
            c_qsa_split.markEncode();
            try evalAll(&ev_qsa);
            freeSlice(&ev_qsa);
        }
        const r_qsa_split = c_qsa_split.finish(iters);

        var c_qsa_fus = RooflineClock.begin();
        for (0..iters) |_| {
            for (0..n_attn) |i| {
                var pf = try tnx.qwen4.epilogue.attnPrepFromJoinedWithIdxQ(ja_b, qn_b, kn_b, iqn_b, ang_b, 16, 2, m_val, 64, 4, 128, true, 1e-6, s);
                const tsf = try tnx.qsa.qsaScoreDecodeWithExtra(pf.q_idx, pk_b, tl_b, pf.k_raw, ikn_b, ga_b, va_b, m_val, n_hist_b, 2, 4, 2, 64, 256, 10_000_000.0, 1e-6, s);
                ev_qsa[4 * i] = own.take(&pf.q_rope).unwrap();
                ev_qsa[4 * i + 1] = own.take(&pf.k_rope).unwrap();
                ev_qsa[4 * i + 2] = own.take(&pf.v_t).unwrap();
                ev_qsa[4 * i + 3] = tsf;
                pf.deinit();
            }
            c_qsa_fus.markEncode();
            try evalAll(&ev_qsa);
            freeSlice(&ev_qsa);
        }
        const r_qsa_fus = c_qsa_fus.finish(iters);

        std.debug.print(
            \\  [d6 M=3 Cold] GEMV 30x(12288,2048): n4_p0={d:.3}ms n4_p1={d:.3}ms n2_p1={d:.3}ms
            \\  [d6 M=3 Cold] QSA 10x: split={d:.3}ms (cpu={d:.0}%) fused={d:.3}ms (cpu={d:.0}%)
            \\  [d6 M=3 Cold] GDN 30x: split={d:.3}ms (cpu={d:.0}%) final={d:.3}ms (cpu={d:.0}%)
            \\  [d6 M=3 Cold] HC Rot 40x: v1={d:.3}ms (cpu={d:.0}%) v2={d:.3}ms (cpu={d:.0}%)
            \\
        , .{
            r_g_base.call_ms,    r_g_pipe.call_ms,    r_g_n2_pipe.call_ms,
            r_qsa_split.call_ms, r_qsa_split.cpu_pct, r_qsa_fus.call_ms,
            r_qsa_fus.cpu_pct,   r_gdn_split.call_ms, r_gdn_split.cpu_pct,
            r_gdn_fin.call_ms,   r_gdn_fin.cpu_pct,   r_hcv1.call_ms,
            r_hcv1.cpu_pct,      r_hcv2.call_ms,      r_hcv2.cpu_pct,
        });
    }
    std.debug.print("gpu-q4h8: Decode Wave 6 D6-1..D6-4 parity & Cold M=3 microbench -> ok\n", .{});
}

test "gpu-q4h8: DFlash2 Wave 2 fused conv V2, split-K attn, and greedy selector parity" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    // 1) dynConvV2Fused STAGE=0 and STAGE=1 parity vs groupedDynConv (+ residual).
    {
        const l_len: c_int = 6;
        const h_dim: c_int = 2048;
        const ks: c_int = 2;
        const gs: c_int = 16;
        const groups: c_int = @divExact(h_dim, gs);

        var x = try makeRandBf16(6701, &[_]c_int{ 1, l_len, h_dim }, 0.3, s);
        defer own.drop(&x);
        var res = try makeRandBf16(6702, &[_]c_int{ 1, l_len, h_dim }, 0.3, s);
        defer own.drop(&res);
        var dyn_flat = try makeRandBf16(6703, &[_]c_int{ 1, l_len, 2 * ks * groups }, 0.3, s);
        defer own.drop(&dyn_flat);
        var base = try makeRandBf16(6704, &[_]c_int{ 2, ks, h_dim }, 0.3, s);
        defer own.drop(&base);

        var dyn5 = mlx.mlx_array_new();
        defer own.drop(&dyn5);
        try mlx.check(mlx.mlx_reshape(&dyn5, dyn_flat, &[_]c_int{ 1, l_len, 2, ks, groups }, 5, s));

        inline for (.{ 0, 1 }) |st| {
            var d_cut = mlx.mlx_array_new();
            defer own.drop(&d_cut);
            try mlx.check(mlx.mlx_slice(&d_cut, dyn5, &[_]c_int{ 0, 0, st, 0, 0 }, 5, &[_]c_int{ 1, l_len, st + 1, ks, groups }, 5, &[_]c_int{ 1, 1, 1, 1, 1 }, 5, s));
            var dyn_st = mlx.mlx_array_new();
            defer own.drop(&dyn_st);
            try mlx.check(mlx.mlx_reshape(&dyn_st, d_cut, &[_]c_int{ 1, l_len, ks, groups }, 4, s));

            var b_cut = mlx.mlx_array_new();
            defer own.drop(&b_cut);
            try mlx.check(mlx.mlx_slice(&b_cut, base, &[_]c_int{ st, 0, 0 }, 3, &[_]c_int{ st + 1, ks, h_dim }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            var base_st = mlx.mlx_array_new();
            defer own.drop(&base_st);
            try mlx.check(mlx.mlx_reshape(&base_st, b_cut, &[_]c_int{ ks, h_dim }, 2, s));

            var conv_ref = try dflash2.groupedDynConv(x, dyn_st, base_st, @intCast(gs), s);
            defer own.drop(&conv_ref);
            var ref_out = conv_ref;
            var ref_sum = mlx.mlx_array_new();
            defer own.drop(&ref_sum);
            if (st == 1) {
                try mlx.check(mlx.mlx_add(&ref_sum, res, conv_ref, s));
                ref_out = ref_sum;
            }

            var fus_out = (try dflash2.dynConvV2Fused(x, dyn_flat, base, res, @intCast(st), @intCast(ks), @intCast(gs), s)) orelse return error.DynConvV2Null;
            defer own.drop(&fus_out);

            const rf = try readF32(ref_out, s);
            defer alloc.free(rf);
            const ff = try readF32(fus_out, s);
            defer alloc.free(ff);
            const cos = cosine(rf, ff);
            const md = maxAbsDiff(rf, ff);
            std.debug.print("  [df2-w2 parity conv stage={d}] cos={d:.7} max_diff={d:.5}\n", .{ st, cos, md });
            try testing.expect(cos >= 0.9999);
            try testing.expect(md <= 2e-2);
        }
    }

    // 2) dflashAttnFused parity across zero-ctx, causal short, causal SW, and bidir SW.
    {
        const hq: c_int = 16;
        const hkv: c_int = 2;
        const hd: c_int = 128;
        const b_len: c_int = 6;
        const cap: c_int = 384;
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const perm_back = [_]c_int{ 0, 2, 1, 3 };
        var none_mask = mlx.mlx_array_new();
        defer own.drop(&none_mask);

        var q = try makeRandBf16(6710, &[_]c_int{ 1, hq, b_len, hd }, 0.35, s);
        defer own.drop(&q);
        var kb = try makeRandBf16(6711, &[_]c_int{ 1, hkv, b_len, hd }, 0.35, s);
        defer own.drop(&kb);
        var vb = try makeRandBf16(6712, &[_]c_int{ 1, hkv, b_len, hd }, 0.35, s);
        defer own.drop(&vb);
        var k_ctx = try makeRandBf16(6713, &[_]c_int{ 1, hkv, cap, hd }, 0.35, s);
        defer own.drop(&k_ctx);
        var v_ctx = try makeRandBf16(6714, &[_]c_int{ 1, hkv, cap, hd }, 0.35, s);
        defer own.drop(&v_ctx);

        const cases = [_]struct { causal: bool, ctx_start: usize, ctx_len: usize, win: u32 }{
            .{ .causal = true, .ctx_start = 0, .ctx_len = 0, .win = 2048 },
            .{ .causal = true, .ctx_start = 8, .ctx_len = 48, .win = 2048 },
            .{ .causal = true, .ctx_start = 12, .ctx_len = 320, .win = 128 },
            .{ .causal = false, .ctx_start = 12, .ctx_len = 320, .win = 128 },
        };

        for (cases) |c| {
            var kv_k = mlx.mlx_array_new();
            defer own.drop(&kv_k);
            var kv_v = mlx.mlx_array_new();
            defer own.drop(&kv_v);
            if (c.ctx_len == 0) {
                try mlx.check(mlx.mlx_array_set(&kv_k, kb));
                try mlx.check(mlx.mlx_array_set(&kv_v, vb));
            } else {
                const start4 = [_]c_int{ 0, 0, @intCast(c.ctx_start), 0 };
                const stop4 = [_]c_int{ 1, hkv, @intCast(c.ctx_start + c.ctx_len), hd };
                const st4 = [_]c_int{ 1, 1, 1, 1 };
                var ks_sl = mlx.mlx_array_new();
                defer own.drop(&ks_sl);
                try mlx.check(mlx.mlx_slice(&ks_sl, k_ctx, &start4, 4, &stop4, 4, &st4, 4, s));
                var vs_sl = mlx.mlx_array_new();
                defer own.drop(&vs_sl);
                try mlx.check(mlx.mlx_slice(&vs_sl, v_ctx, &start4, 4, &stop4, 4, &st4, 4, s));

                const kp = [_]mlx.mlx_array{ ks_sl, kb };
                const kv = mlx.mlx_vector_array_new_data(&kp, 2);
                defer _ = mlx.mlx_vector_array_free(kv);
                try mlx.check(mlx.mlx_concatenate_axis(&kv_k, kv, 2, s));

                const vp = [_]mlx.mlx_array{ vs_sl, vb };
                const vv = mlx.mlx_vector_array_new_data(&vp, 2);
                defer _ = mlx.mlx_vector_array_free(vv);
                try mlx.check(mlx.mlx_concatenate_axis(&kv_v, vv, 2, s));
            }

            var mask_opt = try dflash2.buildBlockMask(100, c.ctx_len, 100 + c.ctx_len, @intCast(b_len), c.win, c.causal, s);
            defer if (mask_opt) |*ma| {
                own.drop(ma);
            };
            var attn_out = mlx.mlx_array_new();
            defer own.drop(&attn_out);
            if (mask_opt) |m_arr| {
                try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q, kv_k, kv_v, attn_scale, "array", m_arr, none_mask, false, s));
            } else if (c.causal) {
                try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q, kv_k, kv_v, attn_scale, "causal", none_mask, none_mask, false, s));
            } else {
                try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q, kv_k, kv_v, attn_scale, "", none_mask, none_mask, false, s));
            }

            var attn_t = mlx.mlx_array_new();
            defer own.drop(&attn_t);
            try mlx.check(mlx.mlx_transpose_axes(&attn_t, attn_out, &perm_back, 4, s));
            var ref_flat = mlx.mlx_array_new();
            defer own.drop(&ref_flat);
            try mlx.check(mlx.mlx_reshape(&ref_flat, attn_t, &[_]c_int{ 1, b_len, hq * hd }, 3, s));

            var fus_flat = try dflash2.dflashAttnFused(
                q,
                kb,
                vb,
                if (c.ctx_len > 0) k_ctx else kb,
                if (c.ctx_len > 0) v_ctx else vb,
                c.ctx_start,
                c.ctx_len,
                c.win,
                c.causal,
                s,
            );
            defer own.drop(&fus_flat);

            const rf = try readF32(ref_flat, s);
            defer alloc.free(rf);
            const ff = try readF32(fus_flat, s);
            defer alloc.free(ff);
            const cos = cosine(rf, ff);
            const md = maxAbsDiff(rf, ff);
            std.debug.print("  [df2-w2 parity attn causal={} ctx={d} win={d}] cos={d:.7} max_diff={d:.5}\n", .{ c.causal, c.ctx_len, c.win, cos, md });
            try testing.expect(cos >= 0.9999);
            try testing.expect(md <= 2e-2);
        }
    }

    // 3) greedySelectFused exact token equality vs selectDraftTokensFromTopKOps.
    {
        const m_val: usize = 6;
        const k_val: usize = 16;
        const r_val: c_int = 64;
        const v_val: c_int = 512;
        const anchor_id: u32 = 42;

        var hp = try makeRandBf16(6720, &[_]c_int{ 1, @intCast(m_val), r_val }, 0.4, s);
        defer own.drop(&hp);
        var pred = try makeRandBf16(6721, &[_]c_int{ v_val, r_val }, 0.4, s);
        defer own.drop(&pred);
        var succ = try makeRandBf16(6722, &[_]c_int{ v_val, r_val }, 0.4, s);
        defer own.drop(&succ);

        var cands_buf: [m_val * k_val]i32 = undefined;
        var unary_buf: [m_val * k_val]f32 = undefined;
        var prng = std.Random.DefaultPrng.init(6723);
        const rnd = prng.random();
        for (0..m_val) |mi| {
            for (0..k_val) |ki| {
                cands_buf[mi * k_val + ki] = @intCast((mi * 37 + ki * 13 + 7) % @as(usize, @intCast(v_val)));
                unary_buf[mi * k_val + ki] = rnd.float(f32) * 2.0 - 0.1 * @as(f32, @floatFromInt(ki));
            }
        }
        var cands_arr = mlx.mlx_array_new_data(&cands_buf, &[_]c_int{@intCast(m_val * k_val)}, 1, .int32);
        defer own.drop(&cands_arr);
        var unary_arr = mlx.mlx_array_new_data(&unary_buf, &[_]c_int{@intCast(m_val * k_val)}, 1, .float32);
        defer own.drop(&unary_arr);

        const sel: dflash2.CandidateSelector = .{
            .hidden_projection = .{ .bf16 = .{} },
            .predecessor_codebook = pred,
            .successor_codebook = succ,
        };
        var ref_toks: [m_val]u32 = undefined;
        var fus_toks: [m_val]u32 = undefined;
        try dflash2.selectDraftTokensFromTopKOps(alloc, &sel, m_val, k_val, cands_arr, unary_arr, hp, anchor_id, false, &ref_toks, s);
        try dflash2.greedySelectFused(cands_arr, unary_arr, hp, pred, succ, anchor_id, m_val, k_val, &fus_toks, s);
        std.debug.print("  [df2-w2 parity greedySelect] ref={any} fus={any}\n", .{ ref_toks, fus_toks });
        try testing.expectEqualSlices(u32, &ref_toks, &fus_toks);
    }

    std.debug.print("gpu-q4h8: DFlash2 Wave 2 fused conv V2, split-K attn, and greedy selector parity -> ok\n", .{});
}

test "gpu-q4h8: DFlash2 Wave 3 fused qkv+rope, swiglu, edges_probs, and best-first tree parity" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    // 1) dflashQkvNormRopeFused parity (TRAD=0 and TRAD=1).
    {
        const b_len: c_int = 6;
        const hq: u32 = 16;
        const hkv: u32 = 2;
        const hd: u32 = 128;
        const q_dim: c_int = @intCast(hq * hd);
        const kv_dim: c_int = @intCast(hkv * hd);
        const tot_dim: c_int = q_dim + 2 * kv_dim;
        const pos: usize = 1234;
        const eps: f32 = 1e-6;
        const theta: f32 = 10_000_000.0;

        var qkv = try makeRandBf16(6801, &[_]c_int{ 1, b_len, tot_dim }, 0.4, s);
        defer own.drop(&qkv);
        var q_norm = try makeRandBf16(6802, &[_]c_int{@intCast(hd)}, 0.8, s);
        defer own.drop(&q_norm);
        var k_norm = try makeRandBf16(6803, &[_]c_int{@intCast(hd)}, 0.8, s);
        defer own.drop(&k_norm);

        var q_raw = try dflash2.sliceLastAxis(qkv, 0, q_dim, s);
        defer own.drop(&q_raw);
        var k_raw = try dflash2.sliceLastAxis(qkv, q_dim, q_dim + kv_dim, s);
        defer own.drop(&k_raw);
        var v_raw = try dflash2.sliceLastAxis(qkv, q_dim + kv_dim, tot_dim, s);
        defer own.drop(&v_raw);

        for ([_]bool{ false, true }) |trad| {
            var q_ref = try dflash2.normAndRopeHeads(q_raw, q_norm, hq, hd, eps, theta, pos, true, trad, s);
            defer own.drop(&q_ref);
            var k_ref = try dflash2.normAndRopeHeads(k_raw, k_norm, hkv, hd, eps, theta, pos, true, trad, s);
            defer own.drop(&k_ref);
            var v_ref = try dflash2.normAndRopeHeads(v_raw, null, hkv, hd, eps, theta, 0, false, false, s);
            defer own.drop(&v_ref);

            var fus = try dflash2.dflashQkvNormRopeFused(qkv, q_norm, k_norm, hq, hkv, hd, eps, theta, pos, trad, s);
            defer own.drop(&fus.q);
            defer own.drop(&fus.k);
            defer own.drop(&fus.v);

            inline for (.{ .{ "q", q_ref, fus.q }, .{ "k", k_ref, fus.k }, .{ "v", v_ref, fus.v } }) |pair| {
                const rf = try readF32(pair[1], s);
                defer alloc.free(rf);
                const ff = try readF32(pair[2], s);
                defer alloc.free(ff);
                const cos = cosine(rf, ff);
                const md = maxAbsDiff(rf, ff);
                std.debug.print("  [df2-w3 parity qkv_rope trad={} {s}] cos={d:.7} max_diff={d:.5}\n", .{ trad, pair[0], cos, md });
                try testing.expect(cos >= 0.99999);
                try testing.expect(md <= 2e-2);
            }
        }

        // Wave 8 dflashKvNormRopeFused parity (B=5, HKV=2, D=128, both trad=false and trad=true).
        const ctx_b: c_int = 5;
        var ctx_kv = try makeRandBf16(6804, &[_]c_int{ 1, ctx_b, 2 * kv_dim }, 0.4, s);
        defer own.drop(&ctx_kv);
        var ck_raw = try dflash2.sliceLastAxis(ctx_kv, 0, kv_dim, s);
        defer own.drop(&ck_raw);
        var cv_raw = try dflash2.sliceLastAxis(ctx_kv, kv_dim, 2 * kv_dim, s);
        defer own.drop(&cv_raw);
        for ([_]bool{ false, true }) |trad| {
            var k_ref = try dflash2.normAndRopeHeads(ck_raw, k_norm, hkv, hd, eps, theta, pos, true, trad, s);
            defer own.drop(&k_ref);
            var v_ref = try dflash2.normAndRopeHeads(cv_raw, null, hkv, hd, eps, theta, 0, false, false, s);
            defer own.drop(&v_ref);
            var fus_kv = try dflash2.dflashKvNormRopeFused(ctx_kv, k_norm, hkv, hd, eps, theta, pos, trad, s);
            defer own.drop(&fus_kv.k);
            defer own.drop(&fus_kv.v);

            const kf_r = try readF32(k_ref, s);
            defer alloc.free(kf_r);
            const kf_f = try readF32(fus_kv.k, s);
            defer alloc.free(kf_f);
            const cos_k = cosine(kf_r, kf_f);
            const md_k = maxAbsDiff(kf_r, kf_f);
            std.debug.print("  [df2-w8 parity kv_rope trad={} k] cos={d:.7} max_diff={d:.5}\n", .{ trad, cos_k, md_k });
            try testing.expect(cos_k >= 0.99999);

            const vf_r = try readF32(v_ref, s);
            defer alloc.free(vf_r);
            const vf_f = try readF32(fus_kv.v, s);
            defer alloc.free(vf_f);
            const cos_v = cosine(vf_r, vf_f);
            const md_v = maxAbsDiff(vf_r, vf_f);
            std.debug.print("  [df2-w8 parity kv_rope trad={} v] cos={d:.7} max_diff={d:.5}\n", .{ trad, cos_v, md_v });
            try testing.expect(cos_v >= 0.999999);
        }

        // Wave 9B circular-ring wrap parity (ctx_start=48, ctx_len=56, cap=64 wraps [48..64] + [0..40]).
        {
            const r_hq: c_int = 16;
            const r_hkv: c_int = 8;
            const r_b: c_int = 8;
            const r_hd: c_int = 128;
            const r_cap: c_int = 64;
            const r_start: c_int = 48;
            const r_len: c_int = 56;
            const st4 = [_]c_int{ 1, 1, 1, 1 };

            var q_r = try makeRandBf16(6850, &[_]c_int{ 1, r_hq, r_b, r_hd }, 0.4, s);
            defer own.drop(&q_r);
            var kb_r = try makeRandBf16(6851, &[_]c_int{ 1, r_hkv, r_b, r_hd }, 0.4, s);
            defer own.drop(&kb_r);
            var vb_r = try makeRandBf16(6852, &[_]c_int{ 1, r_hkv, r_b, r_hd }, 0.4, s);
            defer own.drop(&vb_r);
            var k_ring = try makeRandBf16(6853, &[_]c_int{ 1, r_hkv, r_cap, r_hd }, 0.4, s);
            defer own.drop(&k_ring);
            var v_ring = try makeRandBf16(6854, &[_]c_int{ 1, r_hkv, r_cap, r_hd }, 0.4, s);
            defer own.drop(&v_ring);

            var k_hi = mlx.mlx_array_new();
            defer own.drop(&k_hi);
            try mlx.check(mlx.mlx_slice(&k_hi, k_ring, &[_]c_int{ 0, 0, r_start, 0 }, 4, &[_]c_int{ 1, r_hkv, r_cap, r_hd }, 4, &st4, 4, s));
            var k_lo = mlx.mlx_array_new();
            defer own.drop(&k_lo);
            try mlx.check(mlx.mlx_slice(&k_lo, k_ring, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, r_hkv, r_start + r_len - r_cap, r_hd }, 4, &st4, 4, s));
            var k_lin = mlx.mlx_array_new();
            defer own.drop(&k_lin);
            {
                const kp = [_]mlx.mlx_array{ k_hi, k_lo };
                const kv = mlx.mlx_vector_array_new_data(&kp, 2);
                defer _ = mlx.mlx_vector_array_free(kv);
                try mlx.check(mlx.mlx_concatenate_axis(&k_lin, kv, 2, s));
            }

            var v_hi = mlx.mlx_array_new();
            defer own.drop(&v_hi);
            try mlx.check(mlx.mlx_slice(&v_hi, v_ring, &[_]c_int{ 0, 0, r_start, 0 }, 4, &[_]c_int{ 1, r_hkv, r_cap, r_hd }, 4, &st4, 4, s));
            var v_lo = mlx.mlx_array_new();
            defer own.drop(&v_lo);
            try mlx.check(mlx.mlx_slice(&v_lo, v_ring, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, r_hkv, r_start + r_len - r_cap, r_hd }, 4, &st4, 4, s));
            var v_lin = mlx.mlx_array_new();
            defer own.drop(&v_lin);
            {
                const vp = [_]mlx.mlx_array{ v_hi, v_lo };
                const vv = mlx.mlx_vector_array_new_data(&vp, 2);
                defer _ = mlx.mlx_vector_array_free(vv);
                try mlx.check(mlx.mlx_concatenate_axis(&v_lin, vv, 2, s));
            }

            var ref_out = try dflash2.dflashAttnFused(q_r, kb_r, vb_r, k_lin, v_lin, 0, @intCast(r_len), 2048, true, s);
            defer own.drop(&ref_out);
            var ring_out = try dflash2.dflashAttnFused(q_r, kb_r, vb_r, k_ring, v_ring, @intCast(r_start), @intCast(r_len), 2048, true, s);
            defer own.drop(&ring_out);

            const r_f = try readF32(ref_out, s);
            defer alloc.free(r_f);
            const g_f = try readF32(ring_out, s);
            defer alloc.free(g_f);
            const cos_ring = cosine(r_f, g_f);
            const md_ring = maxAbsDiff(r_f, g_f);
            std.debug.print("  [df2-w9b parity ring_wrap] cos={d:.7} max_diff={d:.5}\n", .{ cos_ring, md_ring });
            try testing.expect(cos_ring >= 0.99999);

            if (tnx.nax()) {
                var nax_out = try dflash2.dflashAttnNax(q_r, kb_r, vb_r, k_ring, v_ring, @intCast(r_start), @intCast(r_len), 2048, true, s);
                defer own.drop(&nax_out);
                const n_f = try readF32(nax_out, s);
                defer alloc.free(n_f);
                const cos_nax = cosine(r_f, n_f);
                const md_nax = maxAbsDiff(r_f, n_f);
                std.debug.print("  [df2-w9b parity ring_wrap_nax] cos={d:.7} max_diff={d:.5}\n", .{ cos_nax, md_nax });
                try testing.expect(cos_nax >= 0.99999);
            }
        }
    }

    // 2) dflashSwigluFused parity.
    {
        const b_len: c_int = 6;
        const inter: c_int = 6144;
        var gu = try makeRandBf16(6810, &[_]c_int{ 1, b_len, 2 * inter }, 0.35, s);
        defer own.drop(&gu);

        var g_sl = try dflash2.sliceLastAxis(gu, 0, inter, s);
        defer own.drop(&g_sl);
        var u_sl = try dflash2.sliceLastAxis(gu, inter, 2 * inter, s);
        defer own.drop(&u_sl);
        var g_act = try cmm.silu(g_sl, s);
        defer own.drop(&g_act);
        var ref_act = mlx.mlx_array_new();
        defer own.drop(&ref_act);
        try mlx.check(mlx.mlx_multiply(&ref_act, g_act, u_sl, s));

        var fus_act = try dflash2.dflashSwigluFused(gu, s);
        defer own.drop(&fus_act);

        const rf = try readF32(ref_act, s);
        defer alloc.free(rf);
        const ff = try readF32(fus_act, s);
        defer alloc.free(ff);
        const cos = cosine(rf, ff);
        const md = maxAbsDiff(rf, ff);
        std.debug.print("  [df2-w3 parity swiglu] cos={d:.7} max_diff={d:.5}\n", .{ cos, md });
        try testing.expect(cos >= 0.99999);
        try testing.expect(md <= 2e-2);
    }

    // 3) dflashEdgesProbsFused parity.
    {
        const r_val: usize = 5;
        const k_val: usize = 16;
        const rank_val: usize = 64;
        const v_val: usize = 512;
        const anchor_id: u32 = 42;

        var hp = try makeRandBf16(6820, &[_]c_int{ 1, @intCast(r_val), @intCast(rank_val) }, 0.3, s);
        defer own.drop(&hp);
        var pred = try makeRandBf16(6821, &[_]c_int{ @intCast(v_val), @intCast(rank_val) }, 0.3, s);
        defer own.drop(&pred);
        var succ = try makeRandBf16(6822, &[_]c_int{ @intCast(v_val), @intCast(rank_val) }, 0.3, s);
        defer own.drop(&succ);

        var cands_buf: [r_val * k_val]i32 = undefined;
        var unary_buf: [r_val * k_val]f32 = undefined;
        var prng = std.Random.DefaultPrng.init(6823);
        const rnd = prng.random();
        for (0..r_val) |ti| {
            for (0..k_val) |ki| {
                cands_buf[ti * k_val + ki] = @intCast((ti * 37 + ki * 13 + 7) % v_val);
                unary_buf[ti * k_val + ki] = rnd.float(f32) * 2.0 - 0.1 * @as(f32, @floatFromInt(ki));
            }
        }
        var cands_arr = mlx.mlx_array_new_data(&cands_buf, &[_]c_int{@intCast(r_val * k_val)}, 1, .int32);
        defer own.drop(&cands_arr);
        var unary_arr = mlx.mlx_array_new_data(&unary_buf, &[_]c_int{@intCast(r_val * k_val)}, 1, .float32);
        defer own.drop(&unary_arr);

        var fus_probs = try dflash2.dflashEdgesProbsFused(cands_arr, unary_arr, hp, pred, succ, anchor_id, r_val, k_val, s);
        defer own.drop(&fus_probs);
        const ff = try readF32(fus_probs, s);
        defer alloc.free(ff);

        const hp_f = try readF32(hp, s);
        defer alloc.free(hp_f);
        const pred_f = try readF32(pred, s);
        defer alloc.free(pred_f);
        const succ_f = try readF32(succ, s);
        defer alloc.free(succ_f);

        const rf = try alloc.alloc(f32, r_val * k_val * k_val);
        defer alloc.free(rf);
        @memset(rf, 0.0);
        var sc: [k_val]f32 = undefined;
        for (0..r_val) |ti| {
            for (0..k_val) |ii| {
                if (ti == 0 and ii > 0) continue;
                const prev_tok: usize = if (ti == 0) anchor_id else @intCast(cands_buf[(ti - 1) * k_val + ii]);
                for (0..k_val) |ji| {
                    const cand_tok: usize = @intCast(cands_buf[ti * k_val + ji]);
                    var acc: f32 = 0.0;
                    for (0..rank_val) |ri| {
                        acc += pred_f[prev_tok * rank_val + ri] * hp_f[ti * rank_val + ri] * succ_f[cand_tok * rank_val + ri];
                    }
                    sc[ji] = unary_buf[ti * k_val + ji] + acc;
                }
                var m_val: f32 = sc[0];
                for (1..k_val) |ji| m_val = @max(m_val, sc[ji]);
                var sum_e: f32 = 0.0;
                for (0..k_val) |ji| {
                    sc[ji] = @exp(sc[ji] - m_val);
                    sum_e += sc[ji];
                }
                const out_off = (ti * k_val + ii) * k_val;
                for (0..k_val) |ji| rf[out_off + ji] = sc[ji] / sum_e;
            }
        }
        const cos = cosine(rf, ff);
        const md = maxAbsDiff(rf, ff);
        std.debug.print("  [df2-w3 parity edges_probs] cos={d:.7} max_diff={d:.6}\n", .{ cos, md });
        try testing.expect(cos >= 0.99999);
        try testing.expect(md <= 1e-3);

        // Wave 7 TRUE_MASS=1 parity: adding constant shift to unary leaves conditional softmax invariant,
        // so mass-scaled probs equal ref_probs * min(1, sum_j exp(tm_unary[t, j])).
        var tm_unary: [r_val * k_val]f32 = undefined;
        for (0..r_val) |ti| {
            for (0..k_val) |ji| tm_unary[ti * k_val + ji] = -3.8 - 0.1 * @as(f32, @floatFromInt(ji));
        }
        var tm_u_arr = mlx.mlx_array_new_data(&tm_unary, &[_]c_int{@intCast(r_val * k_val)}, 1, .float32);
        defer own.drop(&tm_u_arr);
        var tm_probs = try dflash2.dflashEdgesProbsFusedWithMass(cands_arr, tm_u_arr, hp, pred, succ, anchor_id, r_val, k_val, true, s);
        defer own.drop(&tm_probs);
        const tm_f = try readF32(tm_probs, s);
        defer alloc.free(tm_f);
        const tm_ref = try alloc.alloc(f32, r_val * k_val * k_val);
        defer alloc.free(tm_ref);
        @memset(tm_ref, 0.0);
        for (0..r_val) |ti| {
            var um: f32 = 0.0;
            for (0..k_val) |ji| um += @exp(tm_unary[ti * k_val + ji]);
            const mass: f32 = @min(1.0, um);
            for (0..k_val) |ii| {
                if (ti == 0 and ii > 0) continue;
                const prev_tok: usize = if (ti == 0) anchor_id else @intCast(cands_buf[(ti - 1) * k_val + ii]);
                for (0..k_val) |ji| {
                    const cand_tok: usize = @intCast(cands_buf[ti * k_val + ji]);
                    var acc: f32 = 0.0;
                    for (0..rank_val) |ri| {
                        acc += pred_f[prev_tok * rank_val + ri] * hp_f[ti * rank_val + ri] * succ_f[cand_tok * rank_val + ri];
                    }
                    sc[ji] = tm_unary[ti * k_val + ji] + acc;
                }
                var m_val: f32 = sc[0];
                for (1..k_val) |ji| m_val = @max(m_val, sc[ji]);
                var sum_e: f32 = 0.0;
                for (0..k_val) |ji| {
                    sc[ji] = @exp(sc[ji] - m_val);
                    sum_e += sc[ji];
                }
                const out_off = (ti * k_val + ii) * k_val;
                for (0..k_val) |ji| tm_ref[out_off + ji] = sc[ji] * (mass / sum_e);
            }
        }
        const tm_cos = cosine(tm_ref, tm_f);
        const tm_md = maxAbsDiff(tm_ref, tm_f);
        std.debug.print("  [df2-w7 parity edges_probs true_mass] cos={d:.7} max_diff={d:.6}\n", .{ tm_cos, tm_md });
        try testing.expect(tm_cos >= 0.999999);
        try testing.expect(tm_md < 1e-4);
    }

    // 4) buildBestFirstTree: sharp-root linear chain + split-root branch + stop respect.
    {
        const r_val: usize = 5;
        const k_val: usize = 4;
        const w_val: usize = 6;
        var cands: [r_val * k_val]i32 = undefined;
        for (0..r_val) |ti| {
            for (0..k_val) |ji| cands[ti * k_val + ji] = @intCast(100 + ti * 10 + ji);
        }
        var probs: [r_val * k_val * k_val]f32 = @splat(0.01);
        for (0..r_val) |ti| {
            for (0..k_val) |ii| probs[(ti * k_val + ii) * k_val + 0] = 0.95;
        }
        const sharp_tree = dflash2.buildBestFirstTree(1, &cands, &probs, r_val, k_val, w_val, 3, &.{});
        try testing.expectEqual(w_val, sharp_tree.len);
        for (0..w_val) |idx| {
            try testing.expectEqual(if (idx == 0) @as(i32, -1) else @as(i32, @intCast(idx - 1)), sharp_tree.parents[idx]);
        }

        // Split root: P(t0=100|root)=0.52, P(t0=101|root)=0.45, depth>=1 all <= 0.40 => root spawns 2 children, and stop=101 has 0 children.
        @memset(&probs, 0.01);
        probs[0] = 0.52;
        probs[1] = 0.45;
        for (1..r_val) |ti| {
            for (0..k_val) |ii| {
                probs[(ti * k_val + ii) * k_val + 0] = 0.40;
                probs[(ti * k_val + ii) * k_val + 1] = 0.30;
            }
        }
        const split_tree = dflash2.buildBestFirstTree(1, &cands, &probs, r_val, k_val, w_val, 3, &.{101});
        try testing.expectEqual(w_val, split_tree.len);
        try testing.expectEqual(@as(i32, -1), split_tree.parents[0]);
        try testing.expectEqual(@as(i32, 0), split_tree.parents[1]);
        try testing.expectEqual(@as(u32, 100), split_tree.tokens[1]);
        try testing.expectEqual(@as(i32, 0), split_tree.parents[2]);
        try testing.expectEqual(@as(u32, 101), split_tree.tokens[2]);
        try testing.expect(split_tree.is_stop[2]);
        for (1..split_tree.len) |idx| {
            try testing.expect(split_tree.parents[idx] >= 0 and split_tree.parents[idx] < @as(i32, @intCast(idx)));
            try testing.expect(split_tree.parents[idx] != 2);
        }

        // Calibration assertion: uncalibrated (1.0, 1.0) takes depth-1 (0.60*0.70=0.42 > 0.35),
        // while calibrated (0.7, 0.5) branches root first (0.60^0.7 * 0.70^0.7 * 0.5 = 0.273 < 0.35^0.7 = 0.480).
        @memset(&probs, 0.01);
        probs[0] = 0.60;
        probs[1] = 0.35;
        for (1..r_val) |ti| {
            for (0..k_val) |ii| probs[(ti * k_val + ii) * k_val + 0] = 0.70;
        }
        const uncal_tree = dflash2.buildBestFirstTreeCalib(1, &cands, &probs, r_val, k_val, w_val, 3, &.{}, 1.0, 1.0);
        try testing.expectEqual(@as(i32, 1), uncal_tree.parents[2]);
        const cal_tree = dflash2.buildBestFirstTreeCalib(1, &cands, &probs, r_val, k_val, w_val, 3, &.{}, 0.7, 0.5);
        try testing.expectEqual(@as(i32, 0), cal_tree.parents[2]);

        // EV-adaptive pruning assertions:
        const eq_ev = dflash2.buildBestFirstTreeEv(1, &cands, &probs, r_val, k_val, w_val, 3, &.{}, 0.7, 0.5, 0.0, 9.0, 2);
        try testing.expectEqual(cal_tree.len, eq_ev.len);
        try testing.expectEqualSlices(u32, cal_tree.tokens[0..cal_tree.len], eq_ev.tokens[0..eq_ev.len]);
        try testing.expectEqualSlices(i32, cal_tree.parents[0..cal_tree.len], eq_ev.parents[0..eq_ev.len]);

        @memset(&probs, 0.08);
        const low_ev = dflash2.buildBestFirstTreeEv(1, &cands, &probs, r_val, k_val, w_val, 3, &.{}, 1.0, 1.0, 1.0, 9.0, 2);
        try testing.expectEqual(@as(usize, 2), low_ev.len);

        @memset(&probs, 0.01);
        for (0..r_val) |ti| {
            for (0..k_val) |ii| probs[(ti * k_val + ii) * k_val + 0] = 0.95;
        }
        const high_ev = dflash2.buildBestFirstTreeEv(1, &cands, &probs, r_val, k_val, w_val, 3, &.{}, 1.0, 1.0, 1.0, 9.0, 2);
        try testing.expectEqual(w_val, high_ev.len);
    }

    std.debug.print("gpu-q4h8: DFlash2 Wave 3 fused qkv+rope, swiglu, edges_probs, and best-first tree parity -> ok\n", .{});
}

test "gpu-q4h8: DFlash2 Wave 5 NAX attention (dflashAttnNax) & HINT8-NAX linear parity" {
    if (mlx.noGpuBackend() or !tnx.nax()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    // 1) dflashAttnNax parity vs MLX SDPA (B=8, HQ=16, HKV=2, D=128) + 20-iter timing vs dflashAttnFused.
    {
        const hq: c_int = 16;
        const hkv: c_int = 2;
        const hd: c_int = 128;
        const b_len: c_int = 8;
        const cap: c_int = 1024;
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const perm_back = [_]c_int{ 0, 2, 1, 3 };
        var none_mask = mlx.mlx_array_new();
        defer own.drop(&none_mask);

        var q = try makeRandBf16(6901, &[_]c_int{ 1, hq, b_len, hd }, 0.35, s);
        defer own.drop(&q);
        var kb = try makeRandBf16(6902, &[_]c_int{ 1, hkv, b_len, hd }, 0.35, s);
        defer own.drop(&kb);
        var vb = try makeRandBf16(6903, &[_]c_int{ 1, hkv, b_len, hd }, 0.35, s);
        defer own.drop(&vb);
        var k_ctx = try makeRandBf16(6904, &[_]c_int{ 1, hkv, cap, hd }, 0.35, s);
        defer own.drop(&k_ctx);
        var v_ctx = try makeRandBf16(6905, &[_]c_int{ 1, hkv, cap, hd }, 0.35, s);
        defer own.drop(&v_ctx);

        const cases = [_]struct { causal: bool, ctx_start: usize, ctx_len: usize, win: u32 }{
            .{ .causal = true, .ctx_start = 0, .ctx_len = 0, .win = 2048 },
            .{ .causal = true, .ctx_start = 8, .ctx_len = 48, .win = 2048 },
            .{ .causal = true, .ctx_start = 12, .ctx_len = 320, .win = 128 },
            .{ .causal = false, .ctx_start = 12, .ctx_len = 320, .win = 128 },
        };

        for (cases) |c| {
            var kv_k = mlx.mlx_array_new();
            defer own.drop(&kv_k);
            var kv_v = mlx.mlx_array_new();
            defer own.drop(&kv_v);
            if (c.ctx_len == 0) {
                try mlx.check(mlx.mlx_array_set(&kv_k, kb));
                try mlx.check(mlx.mlx_array_set(&kv_v, vb));
            } else {
                const start4 = [_]c_int{ 0, 0, @intCast(c.ctx_start), 0 };
                const stop4 = [_]c_int{ 1, hkv, @intCast(c.ctx_start + c.ctx_len), hd };
                const st4 = [_]c_int{ 1, 1, 1, 1 };
                var ks_sl = mlx.mlx_array_new();
                defer own.drop(&ks_sl);
                try mlx.check(mlx.mlx_slice(&ks_sl, k_ctx, &start4, 4, &stop4, 4, &st4, 4, s));
                var vs_sl = mlx.mlx_array_new();
                defer own.drop(&vs_sl);
                try mlx.check(mlx.mlx_slice(&vs_sl, v_ctx, &start4, 4, &stop4, 4, &st4, 4, s));

                const kp = [_]mlx.mlx_array{ ks_sl, kb };
                const kv = mlx.mlx_vector_array_new_data(&kp, 2);
                defer _ = mlx.mlx_vector_array_free(kv);
                try mlx.check(mlx.mlx_concatenate_axis(&kv_k, kv, 2, s));

                const vp = [_]mlx.mlx_array{ vs_sl, vb };
                const vv = mlx.mlx_vector_array_new_data(&vp, 2);
                defer _ = mlx.mlx_vector_array_free(vv);
                try mlx.check(mlx.mlx_concatenate_axis(&kv_v, vv, 2, s));
            }

            var mask_opt = try dflash2.buildBlockMask(100, c.ctx_len, 100 + c.ctx_len, @intCast(b_len), c.win, c.causal, s);
            defer if (mask_opt) |*ma| {
                own.drop(ma);
            };
            var attn_out = mlx.mlx_array_new();
            defer own.drop(&attn_out);
            if (mask_opt) |m_arr| {
                try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q, kv_k, kv_v, attn_scale, "array", m_arr, none_mask, false, s));
            } else if (c.causal) {
                try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q, kv_k, kv_v, attn_scale, "causal", none_mask, none_mask, false, s));
            } else {
                try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q, kv_k, kv_v, attn_scale, "", none_mask, none_mask, false, s));
            }

            var attn_t = mlx.mlx_array_new();
            defer own.drop(&attn_t);
            try mlx.check(mlx.mlx_transpose_axes(&attn_t, attn_out, &perm_back, 4, s));
            var ref_flat = mlx.mlx_array_new();
            defer own.drop(&ref_flat);
            try mlx.check(mlx.mlx_reshape(&ref_flat, attn_t, &[_]c_int{ 1, b_len, hq * hd }, 3, s));

            var nax_flat = try dflash2.dflashAttnNax(
                q,
                kb,
                vb,
                if (c.ctx_len > 0) k_ctx else kb,
                if (c.ctx_len > 0) v_ctx else vb,
                c.ctx_start,
                c.ctx_len,
                c.win,
                c.causal,
                s,
            );
            defer own.drop(&nax_flat);

            const rf = try readF32(ref_flat, s);
            defer alloc.free(rf);
            const nf = try readF32(nax_flat, s);
            defer alloc.free(nf);
            const cos = cosine(rf, nf);
            const md = maxAbsDiff(rf, nf);
            std.debug.print("  [df2-w5 parity nax_attn causal={} ctx={d} win={d}] cos={d:.7} max_diff={d:.5}\n", .{ c.causal, c.ctx_len, c.win, cos, md });
            try testing.expect(cos >= 0.99995);
            try testing.expect(md <= 2e-2);
        }

        // 20-iter timing comparison: dflashAttnFused vs dflashAttnNax at B=8, ctx=960
        const iters: usize = 20;
        var w_fus = try dflash2.dflashAttnFused(q, kb, vb, k_ctx, v_ctx, 0, 960, 2048, true, s);
        try evalAll(&[_]mlx.mlx_array{w_fus});
        own.drop(&w_fus);
        var w_nax = try dflash2.dflashAttnNax(q, kb, vb, k_ctx, v_ctx, 0, 960, 2048, true, s);
        try evalAll(&[_]mlx.mlx_array{w_nax});
        own.drop(&w_nax);

        var c_fus = RooflineClock.begin();
        for (0..iters) |_| {
            var y = try dflash2.dflashAttnFused(q, kb, vb, k_ctx, v_ctx, 0, 960, 2048, true, s);
            defer own.drop(&y);
            c_fus.markEncode();
            try evalAll(&[_]mlx.mlx_array{y});
        }
        const r_fus = c_fus.finish(iters);

        var c_nax = RooflineClock.begin();
        for (0..iters) |_| {
            var y = try dflash2.dflashAttnNax(q, kb, vb, k_ctx, v_ctx, 0, 960, 2048, true, s);
            defer own.drop(&y);
            c_nax.markEncode();
            try evalAll(&[_]mlx.mlx_array{y});
        }
        const r_nax = c_nax.finish(iters);
        std.debug.print("  [df2-w5 bench attn B=8 ctx=960] fused={d:.3}ms (cpu={d:.0}%) | nax={d:.3}ms (cpu={d:.0}%)\n", .{
            r_fus.call_ms, r_fus.cpu_pct, r_nax.call_ms, r_nax.cpu_pct,
        });
    }

    // 2) HINT8-NAX linear parity & timing at M=8 and M=12 (N=2048,12288; K=2048).
    {
        const k_dim: c_int = 2048;
        const fmt = tnx.hint8Format(@intCast(k_dim)).?;
        for ([_]c_int{ 2048, 12288 }) |n_dim| {
            var w_bf = try makeRandBf16(@intCast(6920 + n_dim), &[_]c_int{ n_dim, k_dim }, 0.2, s);
            defer own.drop(&w_bf);
            var qw = try tnx.quantizeI8(w_bf, fmt, .w, s);
            defer qw.deinit();
            var w_t = mlx.mlx_array_new();
            defer own.drop(&w_t);
            try mlx.check(mlx.mlx_transpose(&w_t, w_bf, s));
            try evalAll(&[_]mlx.mlx_array{ qw.q, qw.s, w_t });

            const bn: c_int = if (n_dim <= 4096) 32 else 64;
            const ks: c_int = if (n_dim <= 4096) 4 else 2;
            const nsg: c_int = if (n_dim <= 512) 2 else 4;

            for ([_]c_int{ 8, 12 }) |m_dim| {
                var x = try makeRandBf16(@intCast(6950 + m_dim + n_dim), &[_]c_int{ m_dim, k_dim }, 0.4, s);
                defer own.drop(&x);
                var y_ref = mlx.mlx_array_new();
                defer own.drop(&y_ref);
                try mlx.check(mlx.mlx_matmul(&y_ref, x, w_t, s));

                var x_rot = try tnx.rotateHint8X(x, s);
                defer own.drop(&x_rot);
                var y_nax = if (m_dim <= tnx.hint8_w8a16_b256.rot_max_m)
                    try tnx.hint8_w8a16_b256.gemvW8a16B256WithOpts(x, qw.q, qw.s, .bfloat16, bn, ks, s)
                else
                    try tnx.hint8_w8a16_b256.gemvW8a16B256PreRotatedWithOpts(x_rot, qw.q, qw.s, .bfloat16, bn, ks, s);
                defer own.drop(&y_nax);

                const rf = try readF32(y_ref, s);
                defer alloc.free(rf);
                const nf = try readF32(y_nax, s);
                defer alloc.free(nf);
                const cos = cosine(rf, nf);
                try testing.expect(cos >= 0.999);

                const iters: usize = 20;
                var c_gemv = RooflineClock.begin();
                for (0..iters) |_| {
                    var y = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(x_rot, qw.q, qw.s, .bfloat16, nsg, s);
                    defer own.drop(&y);
                    c_gemv.markEncode();
                    try evalAll(&[_]mlx.mlx_array{y});
                }
                const r_gemv = c_gemv.finish(iters);

                var c_nax = RooflineClock.begin();
                for (0..iters) |_| {
                    var y = try tnx.hint8_w8a16_b256.gemvW8a16B256PreRotatedWithOpts(x_rot, qw.q, qw.s, .bfloat16, bn, ks, s);
                    defer own.drop(&y);
                    c_nax.markEncode();
                    try evalAll(&[_]mlx.mlx_array{y});
                }
                const r_nax = c_nax.finish(iters);
                std.debug.print("  [df2-w5 bench linear M={d} N={d}x{d}] cos={d:.6} | simd_gemv={d:.3}ms | nax_w8a16={d:.3}ms\n", .{
                    m_dim, n_dim, k_dim, cos, r_gemv.call_ms, r_nax.call_ms,
                });
            }
        }
    }

    std.debug.print("gpu-q4h8: DFlash2 Wave 5 NAX attention (dflashAttnNax) & HINT8-NAX linear parity -> ok\n", .{});
}

test "gpu-q4h8: batched decode B=2 parity (ple fused, gdn, attn)" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    const MockSlotCache = struct {
        k: mlx.mlx_array = .{},
        v: mlx.mlx_array = .{},
        conv: mlx.mlx_array = .{},
        ssm: mlx.mlx_array = .{},
        len_val: u64 = 0,
        stream: mlx.mlx_stream = undefined,

        fn deinit(self: *@This()) void {
            own.drop(&self.k);
            own.drop(&self.v);
            own.drop(&self.conv);
            own.drop(&self.ssm);
        }

        fn of(h: abi.Handle) *@This() {
            return @ptrCast(@alignCast(h.?));
        }

        fn opLen(h: abi.Handle, _: u32) callconv(.c) u64 {
            return of(h).len_val;
        }

        fn opAppend(h: abi.Handle, _: u32, k_in: abi.Array, v_in: abi.Array, _: u32, st: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
            var sl = of(h);
            const ms = mlx.mlx_stream{ .ctx = st.ctx };
            const k_src = mlx.mlx_array{ .ctx = k_in.ctx };
            const v_src = mlx.mlx_array{ .ctx = v_in.ctx };
            if (sl.k.ctx == null) {
                var kc = mlx.mlx_array_new();
                defer own.drop(&kc);
                var vc = mlx.mlx_array_new();
                defer own.drop(&vc);
                if (mlx.mlx_array_set(&kc, k_src) != 0 or mlx.mlx_array_set(&vc, v_src) != 0) {
                    own.drop(&kc);
                    own.drop(&vc);
                    return abi.Verdict.refuse(.failed, "mock clone failed");
                }
                sl.k = own.take(&kc).unwrap();
                sl.v = own.take(&vc).unwrap();
            } else {
                var nk = mlx.mlx_array_new();
                defer own.drop(&nk);
                var nv = mlx.mlx_array_new();
                defer own.drop(&nv);
                const kp = [_]mlx.mlx_array{ sl.k, k_src };
                const vp = [_]mlx.mlx_array{ sl.v, v_src };
                const kv = mlx.mlx_vector_array_new_data(&kp, 2);
                const vv = mlx.mlx_vector_array_new_data(&vp, 2);
                defer _ = mlx.mlx_vector_array_free(kv);
                defer _ = mlx.mlx_vector_array_free(vv);
                if (mlx.mlx_concatenate_axis(&nk, kv, 2, ms) != 0 or mlx.mlx_concatenate_axis(&nv, vv, 2, ms) != 0) {
                    own.drop(&nk);
                    own.drop(&nv);
                    return abi.Verdict.refuse(.failed, "mock concat failed");
                }
                own.drop(&sl.k);
                own.drop(&sl.v);
                sl.k = own.take(&nk).unwrap();
                sl.v = own.take(&nv).unwrap();
            }
            const add_t = mlx.getShape(k_src)[2];
            sl.len_val += @intCast(add_t);

            var ok = mlx.mlx_array_new();
            var ov = mlx.mlx_array_new();
            if (mlx.mlx_array_set(&ok, sl.k) != 0 or mlx.mlx_array_set(&ov, sl.v) != 0) {
                own.drop(&ok);
                own.drop(&ov);
                return abi.Verdict.refuse(.failed, "mock view clone failed");
            }
            out.* = .{
                .size = @sizeOf(abi.KvView),
                .k = .{ .ctx = ok.ctx },
                .v = .{ .ctx = ov.ctx },
                .owned = true,
            };
            return .ok;
        }

        fn opAppendRing(h: abi.Handle, l: u32, k_in: abi.Array, v_in: abi.Array, keep: u32, _: u32, _: u32, st: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
            return opAppend(h, l, k_in, v_in, keep, st, out);
        }

        fn opView(h: abi.Handle, _: u32, _: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
            const sl = of(h);
            out.* = .{
                .size = @sizeOf(abi.KvView),
                .k = .{ .ctx = sl.k.ctx },
                .v = .{ .ctx = sl.v.ctx },
                .owned = false,
            };
            return .ok;
        }

        fn opRelease(view: *abi.KvView) callconv(.c) void {
            if (view.owned) {
                var k: mlx.mlx_array = .{ .ctx = view.k.ctx };
                own.drop(&k);
                var v: mlx.mlx_array = .{ .ctx = view.v.ctx };
                own.drop(&v);
            }
            view.* = .{};
        }

        fn opAppendRows(_: [*]const abi.Handle, _: u32, _: u32, _: abi.Array, _: abi.Array, _: u32, _: abi.Stream) callconv(.c) abi.Verdict {
            return .ok;
        }

        fn opState(h: abi.Handle, _: u32, slot: abi.StateSlot) callconv(.c) abi.Array {
            const sl = of(h);
            return switch (slot) {
                .conv => .{ .ctx = sl.conv.ctx },
                .ssm => .{ .ctx = sl.ssm.ctx },
                else => .{},
            };
        }

        fn opSetState(h: abi.Handle, _: u32, slot: abi.StateSlot, val: abi.Array) callconv(.c) abi.Verdict {
            const sl = of(h);
            var cloned = mlx.mlx_array_new();
            if (val.ctx != null) {
                if (mlx.mlx_array_set(&cloned, .{ .ctx = val.ctx }) != 0) {
                    own.drop(&cloned);
                    return abi.Verdict.refuse(.failed, "mock set_state clone failed");
                }
            }
            switch (slot) {
                .conv => {
                    own.drop(&sl.conv);
                    sl.conv = cloned;
                },
                .ssm => {
                    own.drop(&sl.ssm);
                    sl.ssm = cloned;
                },
                else => own.drop(&cloned),
            }
            return .ok;
        }

        fn opStateRows(_: [*]const abi.Handle, _: u32, _: u32, _: abi.StateSlot, _: abi.Stream) callconv(.c) abi.Array {
            return .{};
        }

        fn opSetStateRows(_: [*]const abi.Handle, _: u32, _: u32, _: abi.StateSlot, _: abi.Array, _: abi.Stream) callconv(.c) abi.Verdict {
            return .ok;
        }

        const ops: abi.CacheOps = .{
            .len = &opLen,
            .append = &opAppend,
            .append_ring = &opAppendRing,
            .view = &opView,
            .release = &opRelease,
            .append_rows = &opAppendRows,
            .state = &opState,
            .set_state = &opSetState,
            .state_rows = &opStateRows,
            .set_state_rows = &opSetStateRows,
        };
    };

    // Part 1: ple.forwardBatched fused path (hidden=256, hc=4, joined_kv != null, B=2, 2 steps)
    {
        const hash = try ple_table.NgramHash.init(256, 3, 2, 128, 1, 777, 1, 0);
        const nh: usize = hash.n_heads;
        const last_h = nh - 1;
        const total_rows: usize = @intCast(hash.offsets[last_h] + hash.vocab[last_h]);
        const dim: u32 = 8;
        const ple_dim: c_int = @intCast(nh * dim); // 16
        const row_bytes: usize = @as(usize, dim) * 2;
        const map_len = std.mem.alignForward(usize, total_rows * row_bytes, std.heap.pageSize());
        const mem = try std.posix.mmap(null, map_len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
        var tbl: ple_table.EmbeddedBf16Table = .{
            .allocator = alloc,
            .files = &.{},
            .shards = &.{},
            .rows = total_rows,
            .dim = dim,
            .payload_bytes = total_rows * row_bytes,
            .held = mem,
        };
        defer tbl.unhold();
        const tbl_raw = std.mem.bytesAsSlice(u16, mem[0 .. total_rows * row_bytes]);
        for (tbl_raw, 0..) |*cell, idx| {
            const val_f: f32 = (@as(f32, @floatFromInt(@mod(idx * 17 + 3, 97))) - 48.0) / 32.0;
            const bits: u32 = @bitCast(val_f);
            cell.* = @intCast(bits >> 16);
        }

        var cfg: cfg_mod.Config = .{};
        cfg.hidden_size = 256;
        cfg.hc_count = 4;
        cfg.ngram_size = 3;
        cfg.ple_conv_kernel = 4;
        cfg.rms_norm_eps = 1e-6;
        const hidden: c_int = @intCast(cfg.hidden_size);
        const hc_cnt: c_int = @intCast(cfg.hc_count);
        const c_tot: c_int = hc_cnt * hidden;
        const state_len: c_int = (@as(c_int, @intCast(cfg.ple_conv_kernel)) - 1) * @as(c_int, @intCast(cfg.ngram_size));

        var ones_h = mlx.mlx_array_new();
        defer own.drop(&ones_h);
        try mlx.check(mlx.mlx_ones(&ones_h, &[_]c_int{hidden}, 1, .bfloat16, s));

        var pw: ple.PleWeights = .{
            .key_proj = .{ .bf16 = try makeRandBf16(7301, &[_]c_int{ ple_dim, hc_cnt * hidden }, 0.25, s) },
            .value_proj = .{ .bf16 = try makeRandBf16(7302, &[_]c_int{ ple_dim, hidden }, 0.25, s) },
            .joined_kv = .{ .bf16 = try makeRandBf16(7303, &[_]c_int{ ple_dim, (hc_cnt + 1) * hidden }, 0.25, s) },
            .norm_key = try makeRandBf16(7304, &[_]c_int{ hc_cnt, hidden }, 0.4, s),
            .norm_query = try makeRandBf16(7305, &[_]c_int{ hc_cnt, hidden }, 0.4, s),
            .norm_conv = try makeRandBf16(7306, &[_]c_int{ hc_cnt, hidden }, 0.4, s),
            .conv_w = try makeRandBf16(7307, &[_]c_int{ c_tot, 4, 1 }, 0.2, s),
        };
        defer pw.deinit();

        var st_ser: [2]ple.PleSlotState = .{ .{}, .{} };
        var st_bat: [2]ple.PleSlotState = .{ .{}, .{} };
        defer for (&st_ser) |*st| st.deinit();
        defer for (&st_bat) |*st| st.deinit();
        for (0..2) |bi| {
            var cs = try makeRandBf16(7310 + @as(u64, bi), &[_]c_int{ 1, state_len, c_tot }, 0.3, s);
            defer own.drop(&cs);
            var cs_b = try cmm.cloneArr(cs);
            defer own.drop(&cs_b);
            st_ser[bi].conv_state.set(own.take(&cs));
            st_bat[bi].conv_state.set(own.take(&cs_b));
            st_ser[bi].prev[0] = @intCast(10 + bi);
            st_ser[bi].prev[1] = @intCast(20 + bi);
            st_ser[bi].prev_valid = true;
            st_bat[bi].prev = st_ser[bi].prev;
            st_bat[bi].prev_valid = true;
        }

        const toks_steps = [_][2]u32{ .{ 15, 42 }, .{ 77, 108 } };
        const st3 = [_]c_int{ 1, 1, 1 };
        for (toks_steps, 0..) |toks, step_i| {
            var stream_b = try makeRandBf16(7320 + @as(u64, step_i), &[_]c_int{ 1, 2, c_tot }, 0.35, s);
            defer own.drop(&stream_b);
            var ser_outs: [2]mlx.mlx_array = @splat(.{});
            defer for (&ser_outs) |*sa| own.drop(sa);
            for (0..2) |bi| {
                const b_idx: c_int = @intCast(bi);
                var sl = mlx.mlx_array_new();
                defer own.drop(&sl);
                try mlx.check(mlx.mlx_slice(&sl, stream_b, &[_]c_int{ 0, b_idx, 0 }, 3, &[_]c_int{ 1, b_idx + 1, c_tot }, 3, &st3, 3, s));
                ser_outs[bi] = try ple.forward(alloc, &cfg, &hash, &tbl, &pw, &st_ser[bi], sl, toks[bi .. bi + 1], ones_h, 1, 1, s);
            }
            const svec = mlx.mlx_vector_array_new_data(&ser_outs, 2);
            defer _ = mlx.mlx_vector_array_free(svec);
            var ref_cat = mlx.mlx_array_new();
            defer own.drop(&ref_cat);
            try mlx.check(mlx.mlx_concatenate_axis(&ref_cat, svec, 1, s));

            var ptrs: [2]*ple.PleSlotState = .{ &st_bat[0], &st_bat[1] };
            var bat_out = try ple.forwardBatched(alloc, &cfg, &hash, &tbl, &pw, &ptrs, stream_b, &toks, ones_h, s);
            defer own.drop(&bat_out);

            const rf = try readF32(ref_cat, s);
            defer alloc.free(rf);
            const bf = try readF32(bat_out, s);
            defer alloc.free(bf);
            const out_cos = cosine(rf, bf);
            var min_st_cos: f64 = 1.0;
            for (0..2) |bi| {
                const cs_r = try readF32(st_ser[bi].conv_state.get(), s);
                defer alloc.free(cs_r);
                const cs_b = try readF32(st_bat[bi].conv_state.get(), s);
                defer alloc.free(cs_b);
                min_st_cos = @min(min_st_cos, cosine(cs_r, cs_b));
            }
            std.debug.print("  [b2-parity ple_fused step={d}] out_cos={d:.7} st_cos={d:.7}\n", .{ step_i, out_cos, min_st_cos });
            try testing.expect(out_cos >= 0.9999);
            try testing.expect(min_st_cos >= 0.9999);
        }
    }

    // Part 2: gdn.forwardBatchedDecode (real Qwen4 geometry: hk=16, hv=32, dk=128, dv=128, hidden=2048, B=2)
    {
        var cfg: cfg_mod.Config = .{};
        cfg.hidden_size = 2048;
        cfg.linear_num_key_heads = 16;
        cfg.linear_num_value_heads = 32;
        cfg.linear_key_head_dim = 128;
        cfg.linear_value_head_dim = 128;
        cfg.linear_conv_kernel_dim = 4;
        cfg.rms_norm_eps = 1e-6;
        cfg.ssm_state_f32 = true;

        const conv_dim: c_int = 8192;
        const hidden: c_int = 2048;
        const val_dim: c_int = 4096;
        const hv: c_int = 32;
        const dk: c_int = 128;
        const dv: c_int = 128;

        var a_log_f32 = try makeRandBf16(7401, &[_]c_int{hv}, 0.25, s);
        defer own.drop(&a_log_f32);
        var a_log = mlx.mlx_array_new();
        defer own.drop(&a_log);
        try mlx.check(mlx.mlx_astype(&a_log, a_log_f32, .float32, s));

        var sc: gdn.GdnScratch = .{};
        defer sc.deinit();
        try gdn.ensureScratch(&cfg, &sc, s);

        // Test both BF16 weights and HINT8 weights (exercising preRotated + gdnNormGateRot epilogue).
        for ([_]bool{ false, true }) |use_h8| {
            var gw: gdn.GdnWeights = .{
                .in_proj_qkv = .{ .bf16 = .{} },
                .in_proj_z = .{ .bf16 = .{} },
                .in_proj_a = .{ .bf16 = .{} },
                .in_proj_b = .{ .bf16 = .{} },
                .joined_qkvz = if (use_h8)
                    try makeHint8Linear(7410, conv_dim + val_dim, hidden, s)
                else
                    .{ .bf16 = try makeRandBf16(7410, &[_]c_int{ hidden, conv_dim + val_dim }, 0.15, s) },
                .joined_ab = .{ .bf16 = try makeRandBf16(7411, &[_]c_int{ hidden, 2 * hv }, 0.15, s) },
                .out_proj = if (use_h8)
                    try makeHint8Linear(7412, hidden, val_dim, s)
                else
                    .{ .bf16 = try makeRandBf16(7412, &[_]c_int{ val_dim, hidden }, 0.15, s) },
                .conv1d_w = try makeRandBf16(7413, &[_]c_int{ conv_dim, 4, 1 }, 0.2, s),
                .a_log = try cmm.cloneArr(a_log),
                .a_log_bf16 = try makeRandBf16(7414, &[_]c_int{hv}, 0.25, s),
                .dt_bias = try makeRandBf16(7415, &[_]c_int{hv}, 0.2, s),
                .norm_w = try makeRandBf16(7416, &[_]c_int{dv}, 0.8, s),
            };
            defer gw.deinit();

            var c_ser = [_]MockSlotCache{ .{ .stream = s }, .{ .stream = s } };
            var c_bat = [_]MockSlotCache{ .{ .stream = s }, .{ .stream = s } };
            defer for (&c_ser) |*cs| cs.deinit();
            defer for (&c_bat) |*cb| cb.deinit();

            for (0..2) |bi| {
                const cv = try makeRandBf16(7420 + @as(u64, bi), &[_]c_int{ 1, 3, conv_dim }, 0.25, s);
                var ss_bf = try makeRandBf16(7430 + @as(u64, bi), &[_]c_int{ 1, hv, dv, dk }, 0.15, s);
                defer own.drop(&ss_bf);
                var ss = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_astype(&ss, ss_bf, .float32, s));
                c_ser[bi].conv = cv;
                c_ser[bi].ssm = ss;
                c_bat[bi].conv = try cmm.cloneArr(cv);
                c_bat[bi].ssm = try cmm.cloneArr(ss);
            }

            const st3 = [_]c_int{ 1, 1, 1 };
            for (0..2) |step_i| {
                var x_b = try makeRandBf16(7440 + @as(u64, step_i), &[_]c_int{ 1, 2, hidden }, 0.2, s);
                defer own.drop(&x_b);

                var ser_outs: [2]mlx.mlx_array = @splat(.{});
                defer for (&ser_outs) |*sa| own.drop(sa);
                for (0..2) |bi| {
                    const b_idx: c_int = @intCast(bi);
                    var x_sl = mlx.mlx_array_new();
                    defer own.drop(&x_sl);
                    try mlx.check(mlx.mlx_slice(&x_sl, x_b, &[_]c_int{ 0, b_idx, 0 }, 3, &[_]c_int{ 1, b_idx + 1, hidden }, 3, &st3, 3, s));
                    ser_outs[bi] = try gdn.forwardWithRot(&cfg, &gw, &sc, x_sl, null, &MockSlotCache.ops, &c_ser[bi], 0, 1, 1, s);
                }
                const svec = mlx.mlx_vector_array_new_data(&ser_outs, 2);
                defer _ = mlx.mlx_vector_array_free(svec);
                var ref_cat = mlx.mlx_array_new();
                defer own.drop(&ref_cat);
                try mlx.check(mlx.mlx_concatenate_axis(&ref_cat, svec, 1, s));

                const handles = [_]abi.Handle{ &c_bat[0], &c_bat[1] };
                var bat_out = try gdn.forwardBatchedDecode(&cfg, &gw, &sc, x_b, null, &MockSlotCache.ops, &handles, 0, s);
                defer own.drop(&bat_out);

                const rf = try readF32(ref_cat, s);
                defer alloc.free(rf);
                const bf = try readF32(bat_out, s);
                defer alloc.free(bf);
                const out_cos = cosine(rf, bf);
                var min_conv: f64 = 1.0;
                var min_ssm: f64 = 1.0;
                for (0..2) |bi| {
                    const cr = try readF32(c_ser[bi].conv, s);
                    defer alloc.free(cr);
                    const cb = try readF32(c_bat[bi].conv, s);
                    defer alloc.free(cb);
                    min_conv = @min(min_conv, cosine(cr, cb));
                    const sr = try readF32(c_ser[bi].ssm, s);
                    defer alloc.free(sr);
                    const sb = try readF32(c_bat[bi].ssm, s);
                    defer alloc.free(sb);
                    min_ssm = @min(min_ssm, cosine(sr, sb));
                }
                std.debug.print("  [b2-parity gdn h8={} step={d}] out_cos={d:.7} conv_cos={d:.7} ssm_cos={d:.7}\n", .{ use_h8, step_i, out_cos, min_conv, min_ssm });
                try testing.expect(out_cos >= 0.999);
                try testing.expect(min_conv >= 0.9999);
                try testing.expect(min_ssm >= 0.999);
            }
        }
    }

    // Part 3: attn.forwardBatchedDecode (real Qwen4 geometry: 16h/2kv, hd=256, rd=64, hidden=2048, B=2)
    {
        var cfg: cfg_mod.Config = .{};
        cfg.hidden_size = 2048;
        cfg.num_attention_heads = 16;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 256;
        cfg.partial_rotary_factor = 0.25;
        cfg.rope_theta = 10_000_000.0;
        cfg.query_pre_attn_scalar = 256;
        cfg.rms_norm_eps = 1e-6;
        cfg.indexer_n_heads = 4;
        cfg.indexer_head_dim = 128;
        cfg.indexer_budget = 2048;
        cfg.indexer_compress_ratio = 4;

        const hidden: c_int = 2048;
        const kv_h: c_int = 2;
        const hd: c_int = 256;
        const qkvi_w: c_int = 16 * 2 * 256 + 2 * 256 + 2 * 256 + 5 * 128; // 9856
        var eps_arr = mlx.mlx_array_new_float(cfg.rms_norm_eps);
        defer own.drop(&eps_arr);

        for ([_]bool{ false, true }) |use_h8| {
            var aw: attn.FullAttnWeights = .{
                .q_proj = .{ .bf16 = .{} },
                .k_proj = .{ .bf16 = .{} },
                .v_proj = .{ .bf16 = .{} },
                .idx_qk = .{ .bf16 = .{} },
                .joined_qkvi = if (use_h8)
                    try makeHint8Linear(7510, qkvi_w, hidden, s)
                else
                    .{ .bf16 = try makeRandBf16(7510, &[_]c_int{ hidden, qkvi_w }, 0.15, s) },
                .o_proj = if (use_h8)
                    try makeHint8Linear(7511, hidden, 16 * hd, s)
                else
                    .{ .bf16 = try makeRandBf16(7511, &[_]c_int{ 16 * hd, hidden }, 0.15, s) },
                .q_norm = try makeRandBf16(7512, &[_]c_int{hd}, 0.8, s),
                .k_norm = try makeRandBf16(7513, &[_]c_int{hd}, 0.8, s),
                .idx_q_norm = try makeRandBf16(7514, &[_]c_int{128}, 0.8, s),
                .idx_k_norm = try makeRandBf16(7515, &[_]c_int{128}, 0.8, s),
            };
            defer aw.deinit();

            const init_lens = [_]c_int{ 50, 58 };
            var c_ser = [_]MockSlotCache{ .{ .stream = s, .len_val = 50 }, .{ .stream = s, .len_val = 58 } };
            var c_bat = [_]MockSlotCache{ .{ .stream = s, .len_val = 50 }, .{ .stream = s, .len_val = 58 } };
            defer for (&c_ser) |*cs| cs.deinit();
            defer for (&c_bat) |*cb| cb.deinit();

            var qsa_ser: [2]attn.QsaSlotLayer = .{ .{ .hist_len = 50 }, .{ .hist_len = 58 } };
            var qsa_bat: [2]attn.QsaSlotLayer = .{ .{ .hist_len = 50 }, .{ .hist_len = 58 } };
            defer for (&qsa_ser) |*qs| qs.deinit();
            defer for (&qsa_bat) |*qb| qb.deinit();

            for (0..2) |bi| {
                const kl = init_lens[bi];
                const k0 = try makeRandBf16(7520 + @as(u64, bi), &[_]c_int{ 1, kv_h, kl, hd }, 0.25, s);
                const v0 = try makeRandBf16(7530 + @as(u64, bi), &[_]c_int{ 1, kv_h, kl, hd }, 0.25, s);
                c_ser[bi].k = k0;
                c_ser[bi].v = v0;
                c_bat[bi].k = try cmm.cloneArr(k0);
                c_bat[bi].v = try cmm.cloneArr(v0);
            }

            const st3 = [_]c_int{ 1, 1, 1 };
            for (0..2) |step_i| {
                const offs = [_]c_int{ init_lens[0] + @as(c_int, @intCast(step_i)), init_lens[1] + @as(c_int, @intCast(step_i)) };
                var x_b = try makeRandBf16(7540 + @as(u64, step_i), &[_]c_int{ 1, 2, hidden }, 0.2, s);
                defer own.drop(&x_b);

                var ser_outs: [2]mlx.mlx_array = @splat(.{});
                defer for (&ser_outs) |*sa| own.drop(sa);
                for (0..2) |bi| {
                    const b_idx: c_int = @intCast(bi);
                    var x_sl = mlx.mlx_array_new();
                    defer own.drop(&x_sl);
                    try mlx.check(mlx.mlx_slice(&x_sl, x_b, &[_]c_int{ 0, b_idx, 0 }, 3, &[_]c_int{ 1, b_idx + 1, hidden }, 3, &st3, 3, s));
                    var ang = try kit.blocks.rope.qk_norm_rope.ropeAngleRows(s, 64, .{ .value = cfg.rope_theta, .has_value = true }, .{}, offs[bi], 1, alloc, 1.0, 1.0);
                    defer own.drop(&ang);
                    ser_outs[bi] = try attn.forwardWithRot(&cfg, &aw, &qsa_ser[bi], x_sl, null, &MockSlotCache.ops, &c_ser[bi], 0, offs[bi], 1, 1, ang, eps_arr, s);
                }
                const svec = mlx.mlx_vector_array_new_data(&ser_outs, 2);
                defer _ = mlx.mlx_vector_array_free(svec);
                var ref_cat = mlx.mlx_array_new();
                defer own.drop(&ref_cat);
                try mlx.check(mlx.mlx_concatenate_axis(&ref_cat, svec, 1, s));

                const handles = [_]abi.Handle{ &c_bat[0], &c_bat[1] };
                var qsa_ptrs = [_]*attn.QsaSlotLayer{ &qsa_bat[0], &qsa_bat[1] };
                var bat_out = try attn.forwardBatchedDecode(alloc, &cfg, &aw, &qsa_ptrs, x_b, null, &MockSlotCache.ops, &handles, 0, &offs, eps_arr, s);
                defer own.drop(&bat_out);

                const rf = try readF32(ref_cat, s);
                defer alloc.free(rf);
                const bf = try readF32(bat_out, s);
                defer alloc.free(bf);
                const out_cos = cosine(rf, bf);
                var min_k: f64 = 1.0;
                var min_v: f64 = 1.0;
                for (0..2) |bi| {
                    const kr = try readF32(c_ser[bi].k, s);
                    defer alloc.free(kr);
                    const kb = try readF32(c_bat[bi].k, s);
                    defer alloc.free(kb);
                    min_k = @min(min_k, cosine(kr, kb));
                    const vr = try readF32(c_ser[bi].v, s);
                    defer alloc.free(vr);
                    const vb = try readF32(c_bat[bi].v, s);
                    defer alloc.free(vb);
                    min_v = @min(min_v, cosine(vr, vb));
                }
                std.debug.print("  [b2-parity attn h8={} step={d}] out_cos={d:.7} k_cos={d:.7} v_cos={d:.7}\n", .{ use_h8, step_i, out_cos, min_k, min_v });
                try testing.expect(out_cos >= 0.999);
                try testing.expect(min_k >= 0.9999);
                try testing.expect(min_v >= 0.9999);
            }
        }
    }

    std.debug.print("gpu-q4h8: batched decode B=2 parity (ple fused, gdn, attn) -> ok\n", .{});
}

test "gpu-q4h8: W10B HC 2-launch BM=5..8 parity" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const prev_v2 = std.c.getenv("TNX_HC_DEC_V2");
    const prev_ks = std.c.getenv("TNX_HC_L1_KSPLIT");
    const prev_rsg = std.c.getenv("TNX_HC_L1_ROWS_SG");
    const prev_col = std.c.getenv("TNX_HC_L2_COL_SG");
    const prev_nsg = std.c.getenv("TNX_HC_L2_NSG");
    defer {
        if (prev_v2) |v| _ = c_env.setenv("TNX_HC_DEC_V2", v, 1) else _ = c_env.unsetenv("TNX_HC_DEC_V2");
        if (prev_ks) |v| _ = c_env.setenv("TNX_HC_L1_KSPLIT", v, 1) else _ = c_env.unsetenv("TNX_HC_L1_KSPLIT");
        if (prev_rsg) |v| _ = c_env.setenv("TNX_HC_L1_ROWS_SG", v, 1) else _ = c_env.unsetenv("TNX_HC_L1_ROWS_SG");
        if (prev_col) |v| _ = c_env.setenv("TNX_HC_L2_COL_SG", v, 1) else _ = c_env.unsetenv("TNX_HC_L2_COL_SG");
        if (prev_nsg) |v| _ = c_env.setenv("TNX_HC_L2_NSG", v, 1) else _ = c_env.unsetenv("TNX_HC_L2_NSG");
    }
    _ = c_env.setenv("TNX_HC_DEC_V2", "1", 1);
    _ = c_env.setenv("TNX_HC_L1_KSPLIT", "1", 1);
    _ = c_env.setenv("TNX_HC_L1_ROWS_SG", "2", 1);
    _ = c_env.setenv("TNX_HC_L2_COL_SG", "1", 1);
    _ = c_env.setenv("TNX_HC_L2_NSG", "8", 1);

    const hc_cnt: c_int = 4;
    const hidden: c_int = 2048;
    const low: c_int = 256;
    const eps: f32 = 1e-6;

    var norm_w = try makeRandBf16(10101, &[_]c_int{ hc_cnt, hidden }, 0.8, s);
    defer own.drop(&norm_w);
    var inj_w = try makeRandBf16(10102, &[_]c_int{ hc_cnt, hc_cnt * hidden }, 0.12, s);
    defer own.drop(&inj_w);
    const dn_lw = try makeHint8Linear(10103, low, hc_cnt * hidden, s);
    var prng = std.Random.DefaultPrng.init(10104);
    const rnd = prng.random();
    const up_q_buf = try alloc.alloc(i8, @intCast(hc_cnt * hidden * low));
    defer alloc.free(up_q_buf);
    for (up_q_buf) |*v| v.* = rnd.intRangeAtMost(i8, -120, 120);
    var up_q = mlx.mlx_array_new_data(up_q_buf.ptr, &[_]c_int{ hc_cnt * hidden, low }, 2, .int8);
    defer own.drop(&up_q);
    const up_s_buf = try alloc.alloc(f32, @intCast(hc_cnt * hidden));
    defer alloc.free(up_s_buf);
    for (up_s_buf) |*v| v.* = rnd.float(f32) * 0.01 + 0.002;
    var up_s = mlx.mlx_array_new_data(up_s_buf.ptr, &[_]c_int{hc_cnt * hidden}, 1, .float32);
    defer own.drop(&up_s);

    var hw = hc.HcWeights{
        .norm_w = norm_w,
        .down = dn_lw,
        .up = .{ .hint8 = .{
            .q = own.take(&up_q).unwrap(),
            .s = own.take(&up_s).unwrap(),
            .rows = hc_cnt * hidden,
            .cols = low,
            .fmt = .{ .scale = .row },
        } },
        .inject = null,
    };
    defer {
        var dn_mut = hw.down;
        dn_mut.deinit();
        own.drop(&hw.up.hint8.q);
        own.drop(&hw.up.hint8.s);
        own.drop(&hw.up_jhs_q);
        own.drop(&hw.up_jhs_s);
    }
    try hc.prepareUpJhs(&hw, hc_cnt, hidden, s);

    const st3 = [_]c_int{ 1, 1, 1 };
    const st4 = [_]c_int{ 1, 1, 1, 1 };
    for ([_]c_int{ 5, 6, 7, 8 }) |m_val| {
        var h_in = try makeRandBf16(10200 + @as(u64, @intCast(m_val)), &[_]c_int{ 1, m_val, hc_cnt * hidden }, 0.25, s);
        defer own.drop(&h_in);
        var pout = try makeRandBf16(10300 + @as(u64, @intCast(m_val)), &[_]c_int{ 1, m_val, hidden }, 0.25, s);
        defer own.drop(&pout);
        var pinj = try makeRandBf16(10400 + @as(u64, @intCast(m_val)), &[_]c_int{ 1, m_val, hc_cnt, 1 }, 0.2, s);
        defer own.drop(&pinj);

        var nrd = try tnx.qwen4.hc.hcNormRotDown(h_in, norm_w, hw.down.hint8.q, hw.down.hint8.s, inj_w, pout, pinj, hc_cnt, hidden, low, m_val, eps, s);
        defer nrd.deinit();
        var upm = try tnx.qwen4.hc.hcSiluRotUpMix2JhsWithInj(nrd.down_part, hw.up_jhs_q, hw.up_jhs_s, nrd.n4, nrd.inj_part, hc_cnt, hidden, m_val, s);
        defer upm.deinit();

        var ref_rows = try alloc.alloc(mlx.mlx_array, @intCast(m_val));
        defer {
            for (ref_rows) |*rr| {
                if (rr.ctx != null) own.drop(rr);
            }
            alloc.free(ref_rows);
        }
        var h_rows = try alloc.alloc(mlx.mlx_array, @intCast(m_val));
        defer {
            for (h_rows) |*hr| {
                if (hr.ctx != null) own.drop(hr);
            }
            alloc.free(h_rows);
        }
        for (0..@intCast(m_val)) |ri| {
            const r_i: c_int = @intCast(ri);
            var h_r = mlx.mlx_array_new();
            defer own.drop(&h_r);
            try mlx.check(mlx.mlx_slice(&h_r, h_in, &[_]c_int{ 0, r_i, 0 }, 3, &[_]c_int{ 1, r_i + 1, hc_cnt * hidden }, 3, &st3, 3, s));
            var p_r = mlx.mlx_array_new();
            defer own.drop(&p_r);
            try mlx.check(mlx.mlx_slice(&p_r, pout, &[_]c_int{ 0, r_i, 0 }, 3, &[_]c_int{ 1, r_i + 1, hidden }, 3, &st3, 3, s));
            var i_r = mlx.mlx_array_new();
            defer own.drop(&i_r);
            try mlx.check(mlx.mlx_slice(&i_r, pinj, &[_]c_int{ 0, r_i, 0, 0 }, 4, &[_]c_int{ 1, r_i + 1, hc_cnt, 1 }, 4, &st4, 4, s));

            var nrd1 = try tnx.qwen4.hc.hcNormRotDown(h_r, norm_w, hw.down.hint8.q, hw.down.hint8.s, inj_w, p_r, i_r, hc_cnt, hidden, low, 1, eps, s);
            defer nrd1.deinit();
            var upm1 = try tnx.qwen4.hc.hcSiluRotUpMix2JhsWithInj(nrd1.down_part, hw.up_jhs_q, hw.up_jhs_s, nrd1.n4, nrd1.inj_part, hc_cnt, hidden, 1, s);
            defer upm1.deinit();
            ref_rows[ri] = own.take(&upm1.mixed).unwrap();
            h_rows[ri] = own.take(&nrd1.h_next).unwrap();
        }
        const mvec = mlx.mlx_vector_array_new_data(ref_rows.ptr, ref_rows.len);
        defer _ = mlx.mlx_vector_array_free(mvec);
        var ref_m = mlx.mlx_array_new();
        defer own.drop(&ref_m);
        try mlx.check(mlx.mlx_concatenate_axis(&ref_m, mvec, 1, s));

        const hvec = mlx.mlx_vector_array_new_data(h_rows.ptr, h_rows.len);
        defer _ = mlx.mlx_vector_array_free(hvec);
        var ref_h = mlx.mlx_array_new();
        defer own.drop(&ref_h);
        try mlx.check(mlx.mlx_concatenate_axis(&ref_h, hvec, 1, s));

        const bat_mf = try readF32(upm.mixed, s);
        defer alloc.free(bat_mf);
        const ref_mf = try readF32(ref_m, s);
        defer alloc.free(ref_mf);
        const bat_hf = try readF32(nrd.h_next, s);
        defer alloc.free(bat_hf);
        const ref_hf = try readF32(ref_h, s);
        defer alloc.free(ref_hf);

        const mix_cos = cosine(ref_mf, bat_mf);
        const mix_diff = maxAbsDiff(ref_mf, bat_mf);
        const h_cos = cosine(ref_hf, bat_hf);
        std.debug.print("  [w10b-hc-bm8 parity M={d}] mix_cos={d:.7} max_diff={d:.5} h_cos={d:.7}\n", .{ m_val, mix_cos, mix_diff, h_cos });
        try testing.expect(mix_cos >= 0.9999);
        try testing.expect(mix_diff < 0.05);
        try testing.expect(h_cos >= 0.9999);
    }

    // Quick isolated M=8 timing comparison: KSPLIT=1 vs KSPLIT=auto (x80 calls equivalent in 1 eval)
    {
        const m_val: c_int = 8;
        var h_in = try makeRandBf16(10901, &[_]c_int{ 1, m_val, hc_cnt * hidden }, 0.25, s);
        defer own.drop(&h_in);
        var pout = try makeRandBf16(10902, &[_]c_int{ 1, m_val, hidden }, 0.25, s);
        defer own.drop(&pout);
        var pinj = try makeRandBf16(10903, &[_]c_int{ 1, m_val, hc_cnt, 1 }, 0.2, s);
        defer own.drop(&pinj);

        for ([_][*:0]const u8{ "1", "2" }) |ks_mode| {
            _ = c_env.setenv("TNX_HC_L1_KSPLIT", ks_mode, 1);
            var nrd_w = try tnx.qwen4.hc.hcNormRotDown(h_in, norm_w, hw.down.hint8.q, hw.down.hint8.s, inj_w, pout, pinj, hc_cnt, hidden, low, m_val, eps, s);
            defer nrd_w.deinit();
            var upm_w = try tnx.qwen4.hc.hcSiluRotUpMix2JhsWithInj(nrd_w.down_part, hw.up_jhs_q, hw.up_jhs_s, nrd_w.n4, nrd_w.inj_part, hc_cnt, hidden, m_val, s);
            defer upm_w.deinit();
            try evalAll(&[_]mlx.mlx_array{ nrd_w.h_next, upm_w.mixed, upm_w.inj });

            var best_ms: f64 = 1e9;
            for (0..10) |_| {
                const t0 = nowNs();
                var it: usize = 0;
                var last_arrs: [3]mlx.mlx_array = undefined;
                while (it < 20) : (it += 1) {
                    var nrd = try tnx.qwen4.hc.hcNormRotDown(h_in, norm_w, hw.down.hint8.q, hw.down.hint8.s, inj_w, pout, pinj, hc_cnt, hidden, low, m_val, eps, s);
                    defer nrd.deinit();
                    var upm = try tnx.qwen4.hc.hcSiluRotUpMix2JhsWithInj(nrd.down_part, hw.up_jhs_q, hw.up_jhs_s, nrd.n4, nrd.inj_part, hc_cnt, hidden, m_val, s);
                    if (it == 19) {
                        last_arrs = .{ nrd.h_next, upm.mixed, upm.inj };
                        nrd.h_next = .{};
                        upm.mixed = .{};
                        upm.inj = .{};
                    }
                    upm.deinit();
                }
                try evalAll(&last_arrs);
                for (&last_arrs) |*a| own.drop(a);
                const dt = @as(f64, @floatFromInt(nowNs() - t0)) / 1_000_000.0;
                if (dt < best_ms) best_ms = dt;
            }
            std.debug.print("  [w10b-hc-bench M=8 ksplit={s} x20] best={d:.3}ms (est x80={d:.3}ms)\n", .{ ks_mode, best_ms, best_ms * 4.0 });
        }
    }

    std.debug.print("gpu-q4h8: W10B HC 2-launch BM=5..8 parity -> ok\n", .{});
}

test "gpu-q4h8: W11A GDN 1-disp f32 branched tree M=3,5,8 parity" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    const hidden: c_int = 2048;
    const hk: c_int = 16;
    const hv: c_int = 32;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const conv_dim: c_int = 2 * hk * dk + hv * dv; // 8192
    const val_dim: c_int = hv * dv; // 4096
    const qkvz_stride: c_int = conv_dim + val_dim; // 12288
    const eps: f32 = 1e-6;

    var conv_w = try makeRandBf16(11101, &[_]c_int{ conv_dim, 4 }, 0.2, s);
    defer own.drop(&conv_w);
    var a_log = try makeRandBf16(11102, &[_]c_int{hv}, 0.5, s);
    defer own.drop(&a_log);
    var dt_bias = try makeRandBf16(11103, &[_]c_int{hv}, 0.3, s);
    defer own.drop(&dt_bias);
    var norm_w = try makeRandBf16(11104, &[_]c_int{dv}, 0.8, s);
    defer own.drop(&norm_w);
    var w_ab = try makeRandBf16(11105, &[_]c_int{ hidden, 2 * hv }, 0.15, s);
    defer own.drop(&w_ab);
    var q_scale = try cmm.scalarOf(1.0 / 128.0, .bfloat16, s);
    defer own.drop(&q_scale);
    var k_scale = try cmm.scalarOf(1.0 / @sqrt(128.0), .bfloat16, s);
    defer own.drop(&k_scale);
    var conv_in = try makeRandBf16(11106, &[_]c_int{ 1, 3, conv_dim }, 0.25, s);
    defer own.drop(&conv_in);

    // Build float32 initial ssm_state [1, hv, dv, dk]
    var prng = std.Random.DefaultPrng.init(11107);
    const rnd = prng.random();
    const st_n: usize = @intCast(hv * dv * dk);
    const st_buf = try alloc.alloc(f32, st_n);
    defer alloc.free(st_buf);
    for (st_buf) |*v| v.* = (rnd.float(f32) * 2.0 - 1.0) * 0.15;
    var ssm_in = mlx.mlx_array_new_data(st_buf.ptr, &[_]c_int{ 1, hv, dv, dk }, 4, .float32);
    defer own.drop(&ssm_in);
    try evalSync(ssm_in);

    const trees = [_]struct { m: c_int, parents: []const i32 }{
        .{ .m = 3, .parents = &[_]i32{ -1, 0, 0 } },
        .{ .m = 5, .parents = &[_]i32{ -1, 0, 1, 0, 2 } },
        .{ .m = 8, .parents = &[_]i32{ -1, 0, 1, 2, 0, 4, 1, 2 } },
    };

    for (trees) |tr| {
        const m_val = tr.m;
        var j_all = try makeRandBf16(11200 + @as(u64, @intCast(m_val)), &[_]c_int{ 1, m_val, qkvz_stride }, 0.2, s);
        defer own.drop(&j_all);
        var x_in = try makeRandBf16(11300 + @as(u64, @intCast(m_val)), &[_]c_int{ 1, m_val, hidden }, 0.2, s);
        defer own.drop(&x_in);

        var tab_buf: [6 * 8]i32 = @splat(0);
        const m_u: usize = @intCast(m_val);
        gdn_dec.treeTable(tr.parents[0..m_u], tab_buf[0 .. 6 * m_u]);
        var tt_arr = mlx.mlx_array_new_data(&tab_buf, &[_]c_int{@intCast(6 * m_u)}, 1, .int32);
        defer own.drop(&tt_arr);

        var ref = try tnx.qwen4.epilogue.gdnVerifyTreeFusedAb(j_all, x_in, w_ab, conv_in, ssm_in, conv_w, a_log, dt_bias, q_scale, k_scale, tt_arr, hk, hv, dk, dv, m_val, false, s);
        defer {
            own.drop(&ref.y);
            own.drop(&ref.conv_input);
            own.drop(&ref.k);
            own.drop(&ref.v);
            own.drop(&ref.gb);
        }
        var ref_rot = try tnx.qwen4.epilogue.gdnNormGateRot(ref.y, j_all, conv_dim, qkvz_stride, norm_w, eps, hv, dv, m_val, .bfloat16, s);
        defer own.drop(&ref_rot);

        var fast = try tnx.qwen4.epilogue.gdnVerifyTreeSingleDispatch(j_all, x_in, w_ab, conv_in, ssm_in, conv_w, a_log, dt_bias, q_scale, k_scale, tt_arr, norm_w, eps, hk, hv, dk, dv, m_val, false, .bfloat16, s);
        defer {
            own.drop(&fast.x_rot);
            own.drop(&fast.conv_input);
            own.drop(&fast.k);
            own.drop(&fast.v);
            own.drop(&fast.gb);
        }

        const r_xr = try readF32(ref_rot, s);
        defer alloc.free(r_xr);
        const f_xr = try readF32(fast.x_rot, s);
        defer alloc.free(f_xr);
        const r_k = try readF32(ref.k, s);
        defer alloc.free(r_k);
        const f_k = try readF32(fast.k, s);
        defer alloc.free(f_k);
        const r_v = try readF32(ref.v, s);
        defer alloc.free(r_v);
        const f_v = try readF32(fast.v, s);
        defer alloc.free(f_v);
        const r_gb = try readF32(ref.gb, s);
        defer alloc.free(r_gb);
        const f_gb = try readF32(fast.gb, s);
        defer alloc.free(f_gb);

        const x_cos = cosine(r_xr, f_xr);
        const x_diff = maxAbsDiff(r_xr, f_xr);
        const k_cos = cosine(r_k, f_k);
        const v_cos = cosine(r_v, f_v);
        const gb_cos = cosine(r_gb, f_gb);
        std.debug.print("  [w11a-gdn-1disp-f32 parity M={d}] xrot_cos={d:.7} max_diff={d:.5} k={d:.7} v={d:.7} gb={d:.7}\n", .{ m_val, x_cos, x_diff, k_cos, v_cos, gb_cos });
        try testing.expect(x_cos >= 0.99999);
        try testing.expect(x_diff < 0.05);
        try testing.expect(k_cos >= 0.999999);
        try testing.expect(v_cos >= 0.999999);
        try testing.expect(gb_cos >= 0.999999);

        if (m_val == 5 or m_val == 8) {
            var outs_ref: [30]mlx.mlx_array = @splat(.{});
            var outs_1d: [30]mlx.mlx_array = @splat(.{});
            defer freeSlice(&outs_ref);
            defer freeSlice(&outs_1d);

            var best_ref: f64 = 1e9;
            var best_1d: f64 = 1e9;
            for (0..8) |_| {
                const t0 = nowNs();
                for (0..30) |li| {
                    var rr = try tnx.qwen4.epilogue.gdnVerifyTreeFusedAb(j_all, x_in, w_ab, conv_in, ssm_in, conv_w, a_log, dt_bias, q_scale, k_scale, tt_arr, hk, hv, dk, dv, m_val, false, s);
                    outs_ref[li] = try tnx.qwen4.epilogue.gdnNormGateRot(rr.y, j_all, conv_dim, qkvz_stride, norm_w, eps, hv, dv, m_val, .bfloat16, s);
                    own.drop(&rr.y);
                    own.drop(&rr.conv_input);
                    own.drop(&rr.k);
                    own.drop(&rr.v);
                    own.drop(&rr.gb);
                }
                try evalAll(&outs_ref);
                const d_ref = @as(f64, @floatFromInt(nowNs() - t0)) / 1_000_000.0;
                if (d_ref < best_ref) best_ref = d_ref;
                freeSlice(&outs_ref);

                const t1 = nowNs();
                for (0..30) |li| {
                    var ff = try tnx.qwen4.epilogue.gdnVerifyTreeSingleDispatch(j_all, x_in, w_ab, conv_in, ssm_in, conv_w, a_log, dt_bias, q_scale, k_scale, tt_arr, norm_w, eps, hk, hv, dk, dv, m_val, false, .bfloat16, s);
                    outs_1d[li] = ff.x_rot;
                    own.drop(&ff.conv_input);
                    own.drop(&ff.k);
                    own.drop(&ff.v);
                    own.drop(&ff.gb);
                }
                try evalAll(&outs_1d);
                const d_1d = @as(f64, @floatFromInt(nowNs() - t1)) / 1_000_000.0;
                if (d_1d < best_1d) best_1d = d_1d;
                freeSlice(&outs_1d);
            }
            std.debug.print("  [w11a-gdn-1disp-f32 30L M={d}] 2-disp(normGateRot)={d:.3}ms | 1-disp={d:.3}ms\n", .{ m_val, best_ref, best_1d });
        }
    }
    std.debug.print("gpu-q4h8: W11A GDN 1-disp f32 branched tree M=3,5,8 parity -> ok\n", .{});
}

test "gpu-q4h8: W12A Grouped MoE V2 M=5,8 parity and 40L cold bench" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    const e_cnt: c_int = 256;
    const k_dim: c_int = 2048;
    const inter: c_int = 512;
    const topk: c_int = 8;

    var prng = std.Random.DefaultPrng.init(12001);
    const rnd = prng.random();

    // Parity weights (randomized int8 + f32 scales, E=256)
    const w_gu_buf = try alloc.alloc(i8, @intCast(e_cnt * 2 * inter * k_dim));
    defer alloc.free(w_gu_buf);
    for (w_gu_buf) |*w| w.* = @intCast(@as(i32, rnd.intRangeAtMost(i32, -64, 64)));
    var w_gu = mlx.mlx_array_new_data(w_gu_buf.ptr, &[_]c_int{ e_cnt, 2 * inter, k_dim }, 3, .int8);
    defer own.drop(&w_gu);

    const ws_gu_buf = try alloc.alloc(f32, @intCast(e_cnt * 2 * inter * @divExact(k_dim, 256)));
    defer alloc.free(ws_gu_buf);
    for (ws_gu_buf) |*v| v.* = (rnd.float(f32) * 0.008) + 0.002;
    var ws_gu = mlx.mlx_array_new_data(ws_gu_buf.ptr, &[_]c_int{ e_cnt, 2 * inter, @divExact(k_dim, 256) }, 3, .float32);
    defer own.drop(&ws_gu);

    const w_dn_buf = try alloc.alloc(i8, @intCast(e_cnt * k_dim * inter));
    defer alloc.free(w_dn_buf);
    for (w_dn_buf) |*w| w.* = @intCast(@as(i32, rnd.intRangeAtMost(i32, -64, 64)));
    var w_dn = mlx.mlx_array_new_data(w_dn_buf.ptr, &[_]c_int{ e_cnt, k_dim, inter }, 3, .int8);
    defer own.drop(&w_dn);

    const ws_dn_buf = try alloc.alloc(f32, @intCast(e_cnt * k_dim * @divExact(inter, 256)));
    defer alloc.free(ws_dn_buf);
    for (ws_dn_buf) |*v| v.* = (rnd.float(f32) * 0.008) + 0.002;
    var ws_dn = mlx.mlx_array_new_data(ws_dn_buf.ptr, &[_]c_int{ e_cnt, k_dim, @divExact(inter, 256) }, 3, .float32);
    defer own.drop(&ws_dn);

    const par_cases = [_]struct { m: c_int, target_u: usize }{
        .{ .m = 5, .target_u = 24 },
        .{ .m = 8, .target_u = 24 },
        .{ .m = 8, .target_u = 32 },
        .{ .m = 8, .target_u = 40 },
        .{ .m = 8, .target_u = 64 },
    };

    for (par_cases) |pc| {
        const m_val = pc.m;
        const tp = m_val * topk;
        const tp_u: usize = @intCast(tp);
        var x_rot = try makeRandBf16(@intCast(12100 + m_val * 10 + @as(c_int, @intCast(pc.target_u))), &[_]c_int{ m_val, k_dim }, 0.25, s);
        defer own.drop(&x_rot);
        var shared_dn = try makeRandBf16(@intCast(12200 + m_val * 10 + @as(c_int, @intCast(pc.target_u))), &[_]c_int{ m_val, k_dim }, 0.25, s);
        defer own.drop(&shared_dn);
        var gate_logit = try makeRandBf16(@intCast(12300 + m_val), &[_]c_int{ m_val, 1 }, 0.5, s);
        defer own.drop(&gate_logit);
        var scores = try makeRandBf16(@intCast(12400 + m_val), &[_]c_int{ m_val, topk }, 0.2, s);
        defer own.drop(&scores);

        var ind_buf: [64]u32 = @splat(0);
        if (pc.target_u == 24) {
            // Ensure multiplicities up to M (5..8) to exercise chunk=5..8 and chunk<=4 branches
            for (0..@intCast(m_val)) |ti| {
                ind_buf[ti * @as(usize, @intCast(topk)) + 0] = 1; // mult = M
                ind_buf[ti * @as(usize, @intCast(topk)) + 1] = if (ti < 5) 4 else @intCast(100 + ti); // mult = 5
                ind_buf[ti * @as(usize, @intCast(topk)) + 2] = if (ti < 2) 9 else @intCast(110 + ti); // mult = 2
                for (3..@intCast(topk)) |ki| {
                    ind_buf[ti * @as(usize, @intCast(topk)) + ki] = @intCast((16 + ti * 5 + ki * 3) % pc.target_u * 3);
                }
            }
        } else {
            for (0..tp_u) |i| {
                ind_buf[i] = @intCast(((i % pc.target_u) * 3 + 1) % @as(usize, @intCast(e_cnt)));
            }
        }
        var inds = mlx.mlx_array_new_data(&ind_buf, &[_]c_int{tp}, 1, .uint32);
        defer own.drop(&inds);

        // Reference pipeline (MODE 24 S1 + swigluRotHint8 + MODE 5 S2 + moeAddSharedGate)
        var ref_s1 = try tnx.hint8_moe_fused.moeGemvStage1B256(x_rot, w_gu, ws_gu, inds, m_val, k_dim, 2 * inter, topk, .bfloat16, s);
        defer own.drop(&ref_s1);
        var ref_act = try tnx.hint8_moe_fused.swigluRotHint8(ref_s1, .bfloat16, s);
        defer own.drop(&ref_act);
        var ref_s2 = try tnx.hint8_moe_fused.moeGemvStage2WeightedSum(ref_act, w_dn, ws_dn, inds, scores, m_val, k_dim, inter, topk, .bfloat16, s);
        defer own.drop(&ref_s2);
        var ref_out = try tnx.hint8_moe_fused.moeAddSharedGate(ref_s2, shared_dn, gate_logit, m_val, k_dim, .bfloat16, s);
        defer own.drop(&ref_out);

        // V2-Full pipeline (moeGroupSmallM + V2 S1 + swigluRotHint8 + V2 S2 + moeSumTopKWithShared)
        var grp = try tnx.hint8_moe_fused.moeGroupSmallM(inds, tp, e_cnt, s);
        defer grp.deinit();
        var v2_s1 = try tnx.hint8_moe_fused.moeGroupedGemvV2B256(x_rot, w_gu, ws_gu, &grp, null, tp, 2 * inter, k_dim, topk, true, .bfloat16, s);
        defer own.drop(&v2_s1);
        var v2_act = try tnx.hint8_moe_fused.swigluRotHint8(v2_s1, .bfloat16, s);
        defer own.drop(&v2_act);
        var v2_s2p = try tnx.hint8_moe_fused.moeGroupedGemvV2B256(v2_act, w_dn, ws_dn, &grp, scores, tp, k_dim, inter, topk, false, .bfloat16, s);
        defer own.drop(&v2_s2p);
        var v2_out = try tnx.hint8_moe_fused.moeSumTopKWithShared(v2_s2p, shared_dn, gate_logit, m_val, k_dim, topk, .bfloat16, s);
        defer own.drop(&v2_out);

        const r1_f = try readF32(ref_s1, s);
        defer alloc.free(r1_f);
        const g1_f = try readF32(v2_s1, s);
        defer alloc.free(g1_f);
        const rf_f = try readF32(ref_out, s);
        defer alloc.free(rf_f);
        const gf_f = try readF32(v2_out, s);
        defer alloc.free(gf_f);

        const s1_cos = cosine(r1_f, g1_f);
        const s1_diff = maxAbsDiff(r1_f, g1_f);
        const full_cos = cosine(rf_f, gf_f);
        const full_diff = maxAbsDiff(rf_f, gf_f);
        std.debug.print("  [w12a-moe-v2 parity M={d} target_u={d}] s1_cos={d:.7} s1_diff={d:.5} | full_cos={d:.7} full_diff={d:.5}\n", .{ m_val, pc.target_u, s1_cos, s1_diff, full_cos, full_diff });
        try testing.expect(s1_cos >= 0.99999);
        try testing.expect(s1_diff < 0.05);
        try testing.expect(full_cos >= 0.99999);
        try testing.expect(full_diff < 0.25);
    }

    // 40-layer Cold-DRAM M=8 benchmark across U = 24, 32, 40, 48, 64 (E=64, K=2048, I=512, topk=8)
    const do_bench = (std.c.getenv("QWEN4_ROOFLINE") != null);
    if (do_bench) {
        const m_val: c_int = 8;
        const tp_m: c_int = 64;
        const n_moe: usize = 40;
        const e_cold: c_int = 64;
        const cold_iters: usize = 4;

        const gq_a = try alloc.alloc(mlx.mlx_array, n_moe);
        const gs_a = try alloc.alloc(mlx.mlx_array, n_moe);
        const dq_a = try alloc.alloc(mlx.mlx_array, n_moe);
        const ds_a = try alloc.alloc(mlx.mlx_array, n_moe);
        defer {
            freeSlice(gq_a);
            alloc.free(gq_a);
            freeSlice(gs_a);
            alloc.free(gs_a);
            freeSlice(dq_a);
            alloc.free(dq_a);
            freeSlice(ds_a);
            alloc.free(ds_a);
        }
        for (0..n_moe) |li| {
            gq_a[li] = mlx.mlx_array_new();
            gs_a[li] = mlx.mlx_array_new();
            dq_a[li] = mlx.mlx_array_new();
            ds_a[li] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_ones(&gq_a[li], &[_]c_int{ e_cold, 2 * inter, k_dim }, 3, .int8, s));
            try mlx.check(mlx.mlx_ones(&gs_a[li], &[_]c_int{ e_cold, 2 * inter, @divExact(k_dim, 256) }, 3, .float32, s));
            try mlx.check(mlx.mlx_ones(&dq_a[li], &[_]c_int{ e_cold, k_dim, inter }, 3, .int8, s));
            try mlx.check(mlx.mlx_ones(&ds_a[li], &[_]c_int{ e_cold, k_dim, @divExact(inter, 256) }, 3, .float32, s));
        }
        try evalAll(gq_a);
        try evalAll(gs_a);
        try evalAll(dq_a);
        try evalAll(ds_a);

        var xr = try makeRandBf16(12500, &[_]c_int{ m_val, k_dim }, 0.25, s);
        defer own.drop(&xr);
        var sh_d = try makeRandBf16(12501, &[_]c_int{ m_val, k_dim }, 0.25, s);
        defer own.drop(&sh_d);
        var gt_l = try makeRandBf16(12502, &[_]c_int{ m_val, 1 }, 0.5, s);
        defer own.drop(&gt_l);
        var sc_a = try makeRandBf16(12503, &[_]c_int{ m_val, topk }, 0.2, s);
        defer own.drop(&sc_a);

        std.debug.print("\n=== W12A 40L Cold-DRAM M=8 Grouped MoE Sweep (E=64, K=2048, I=512, topk=8) ===\n", .{});
        for ([_]usize{ 24, 32, 40, 48, 64 }) |u_cnt| {
            var ibuf: [64]u32 = undefined;
            for (0..64) |i| ibuf[i] = @intCast(i % u_cnt);
            var iarr = mlx.mlx_array_new_data(&ibuf, &[_]c_int{tp_m}, 1, .uint32);
            defer own.drop(&iarr);
            try evalSync(iarr);

            // Unique weight bytes per 40L (S1+S2 routed unique experts only)
            const uniq_gb: f64 = @as(f64, @floatFromInt(n_moe)) * @as(f64, @floatFromInt(u_cnt)) *
                @as(f64, @floatFromInt(2 * inter * k_dim + k_dim * inter)) / 1_000_000_000.0;

            var outs_b: [n_moe]mlx.mlx_array = @splat(.{});
            defer freeSlice(&outs_b);

            var best_base: f64 = 1e9;
            var best_v1: f64 = 1e9;
            var best_v2f: f64 = 1e9;
            var best_v2s: f64 = 1e9;

            // Warm once for u_cnt
            {
                var grp_w = try tnx.hint8_moe_fused.moeGroupSmallM(iarr, tp_m, e_cold, s);
                defer grp_w.deinit();
                var b_s1 = try tnx.hint8_moe_fused.moeGemvStage1B256(xr, gq_a[0], gs_a[0], iarr, m_val, k_dim, 2 * inter, topk, .bfloat16, s);
                defer own.drop(&b_s1);
                var b_a = try tnx.hint8_moe_fused.swigluRotHint8(b_s1, .bfloat16, s);
                defer own.drop(&b_a);
                var b_s2 = try tnx.hint8_moe_fused.moeGemvStage2WeightedSum(b_a, dq_a[0], ds_a[0], iarr, sc_a, m_val, k_dim, inter, topk, .bfloat16, s);
                defer own.drop(&b_s2);
                var b_o = try tnx.hint8_moe_fused.moeAddSharedGate(b_s2, sh_d, gt_l, m_val, k_dim, .bfloat16, s);
                defer own.drop(&b_o);

                var g1_s1 = try tnx.hint8_moe_fused.moeGroupedGemvB256(xr, gq_a[0], gs_a[0], &grp_w, null, tp_m, 2 * inter, k_dim, topk, true, .bfloat16, s);
                defer own.drop(&g1_s1);
                var g1_a = try tnx.hint8_moe_fused.swigluRotHint8(g1_s1, .bfloat16, s);
                defer own.drop(&g1_a);
                var g1_s2 = try tnx.hint8_moe_fused.moeGroupedGemvB256(g1_a, dq_a[0], ds_a[0], &grp_w, sc_a, tp_m, k_dim, inter, topk, false, .bfloat16, s);
                defer own.drop(&g1_s2);
                var g1_sum = try tnx.hint8_moe_fused.moeSumTopK(g1_s2, m_val, k_dim, topk, .bfloat16, s);
                defer own.drop(&g1_sum);
                var g1_o = try tnx.hint8_moe_fused.moeAddSharedGate(g1_sum, sh_d, gt_l, m_val, k_dim, .bfloat16, s);
                defer own.drop(&g1_o);

                var g2_s1 = try tnx.hint8_moe_fused.moeGroupedGemvV2B256(xr, gq_a[0], gs_a[0], &grp_w, null, tp_m, 2 * inter, k_dim, topk, true, .bfloat16, s);
                defer own.drop(&g2_s1);
                var g2_a = try tnx.hint8_moe_fused.swigluRotHint8(g2_s1, .bfloat16, s);
                defer own.drop(&g2_a);
                var g2_s2 = try tnx.hint8_moe_fused.moeGroupedGemvV2B256(g2_a, dq_a[0], ds_a[0], &grp_w, sc_a, tp_m, k_dim, inter, topk, false, .bfloat16, s);
                defer own.drop(&g2_s2);
                var g2_o = try tnx.hint8_moe_fused.moeSumTopKWithShared(g2_s2, sh_d, gt_l, m_val, k_dim, topk, .bfloat16, s);
                defer own.drop(&g2_o);
                try evalAll(&[_]mlx.mlx_array{ b_o, g1_o, g2_o });
            }

            for (0..cold_iters) |_| {
                const t0 = nowNs();
                for (0..n_moe) |li| {
                    var y1 = try tnx.hint8_moe_fused.moeGemvStage1B256(xr, gq_a[li], gs_a[li], iarr, m_val, k_dim, 2 * inter, topk, .bfloat16, s);
                    defer own.drop(&y1);
                    var ar = try tnx.hint8_moe_fused.swigluRotHint8(y1, .bfloat16, s);
                    defer own.drop(&ar);
                    var y2 = try tnx.hint8_moe_fused.moeGemvStage2WeightedSum(ar, dq_a[li], ds_a[li], iarr, sc_a, m_val, k_dim, inter, topk, .bfloat16, s);
                    defer own.drop(&y2);
                    outs_b[li] = try tnx.hint8_moe_fused.moeAddSharedGate(y2, sh_d, gt_l, m_val, k_dim, .bfloat16, s);
                }
                try evalAll(&outs_b);
                const dt0 = @as(f64, @floatFromInt(nowNs() - t0)) / 1_000_000.0;
                if (dt0 < best_base) best_base = dt0;
                freeSlice(&outs_b);

                const t1 = nowNs();
                for (0..n_moe) |li| {
                    var grp = try tnx.hint8_moe_fused.moeGroupSmallM(iarr, tp_m, e_cold, s);
                    defer grp.deinit();
                    var y1 = try tnx.hint8_moe_fused.moeGroupedGemvB256(xr, gq_a[li], gs_a[li], &grp, null, tp_m, 2 * inter, k_dim, topk, true, .bfloat16, s);
                    defer own.drop(&y1);
                    var ar = try tnx.hint8_moe_fused.swigluRotHint8(y1, .bfloat16, s);
                    defer own.drop(&ar);
                    var y2 = try tnx.hint8_moe_fused.moeGroupedGemvB256(ar, dq_a[li], ds_a[li], &grp, sc_a, tp_m, k_dim, inter, topk, false, .bfloat16, s);
                    defer own.drop(&y2);
                    var sm = try tnx.hint8_moe_fused.moeSumTopK(y2, m_val, k_dim, topk, .bfloat16, s);
                    defer own.drop(&sm);
                    outs_b[li] = try tnx.hint8_moe_fused.moeAddSharedGate(sm, sh_d, gt_l, m_val, k_dim, .bfloat16, s);
                }
                try evalAll(&outs_b);
                const dt1 = @as(f64, @floatFromInt(nowNs() - t1)) / 1_000_000.0;
                if (dt1 < best_v1) best_v1 = dt1;
                freeSlice(&outs_b);

                const t2 = nowNs();
                for (0..n_moe) |li| {
                    var grp = try tnx.hint8_moe_fused.moeGroupSmallM(iarr, tp_m, e_cold, s);
                    defer grp.deinit();
                    var y1 = try tnx.hint8_moe_fused.moeGroupedGemvV2B256(xr, gq_a[li], gs_a[li], &grp, null, tp_m, 2 * inter, k_dim, topk, true, .bfloat16, s);
                    defer own.drop(&y1);
                    var ar = try tnx.hint8_moe_fused.swigluRotHint8(y1, .bfloat16, s);
                    defer own.drop(&ar);
                    var y2 = try tnx.hint8_moe_fused.moeGroupedGemvV2B256(ar, dq_a[li], ds_a[li], &grp, sc_a, tp_m, k_dim, inter, topk, false, .bfloat16, s);
                    defer own.drop(&y2);
                    outs_b[li] = try tnx.hint8_moe_fused.moeSumTopKWithShared(y2, sh_d, gt_l, m_val, k_dim, topk, .bfloat16, s);
                }
                try evalAll(&outs_b);
                const dt2 = @as(f64, @floatFromInt(nowNs() - t2)) / 1_000_000.0;
                if (dt2 < best_v2f) best_v2f = dt2;
                freeSlice(&outs_b);

                const t3 = nowNs();
                for (0..n_moe) |li| {
                    var grp = try tnx.hint8_moe_fused.moeGroupSmallM(iarr, tp_m, e_cold, s);
                    defer grp.deinit();
                    var y1 = try tnx.hint8_moe_fused.moeGroupedGemvV2B256(xr, gq_a[li], gs_a[li], &grp, null, tp_m, 2 * inter, k_dim, topk, true, .bfloat16, s);
                    defer own.drop(&y1);
                    var ar = try tnx.hint8_moe_fused.swigluRotHint8(y1, .bfloat16, s);
                    defer own.drop(&ar);
                    var y2 = try tnx.hint8_moe_fused.moeGemvStage2WeightedSum(ar, dq_a[li], ds_a[li], iarr, sc_a, m_val, k_dim, inter, topk, .bfloat16, s);
                    defer own.drop(&y2);
                    outs_b[li] = try tnx.hint8_moe_fused.moeAddSharedGate(y2, sh_d, gt_l, m_val, k_dim, .bfloat16, s);
                }
                try evalAll(&outs_b);
                const dt3 = @as(f64, @floatFromInt(nowNs() - t3)) / 1_000_000.0;
                if (dt3 < best_v2s) best_v2s = dt3;
                freeSlice(&outs_b);
            }

            const bw_v2f = uniq_gb / (best_v2f / 1000.0);
            const bw_v2s = uniq_gb / (best_v2s / 1000.0);
            std.debug.print("  [M=8 U={d:2}/64] base={d:.3}ms | grp_v1={d:.3}ms | grp_v2_full={d:.3}ms ({d:.1} GB/s uniq) | grp_v2_s1only={d:.3}ms ({d:.1} GB/s uniq)\n", .{
                u_cnt, best_base, best_v1, best_v2f, bw_v2f, best_v2s, bw_v2s,
            });
        }
    }

    std.debug.print("gpu-q4h8: W12A Grouped MoE V2 M=5,8 parity and 40L cold bench -> ok\n", .{});
}

test "gpu-q4h8: W12B PLE repeat + Q2 STAGE_X M=4..8 + dflashAttn splits parity and bench" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    // 1. PLE gate-norm repeatability sanity check (verify fixed ple.metal on target box)
    {
        const hc_n: c_int = 4;
        const hidden_n: c_int = 2048;
        const kw: c_int = hc_n * hidden_n;
        var nk = try makeRandBf16(12601, &[_]c_int{ hc_n, hidden_n }, 0.3, s);
        defer own.drop(&nk);
        var nq = try makeRandBf16(12602, &[_]c_int{ hc_n, hidden_n }, 0.3, s);
        defer own.drop(&nq);
        var nc = try makeRandBf16(12603, &[_]c_int{ hc_n, hidden_n }, 0.3, s);
        defer own.drop(&nc);
        for ([_]c_int{ 256, 2048 }) |s_len| {
            var j_in = try makeRandBf16(12610 + @as(u64, @intCast(s_len)), &[_]c_int{ 1, s_len, (hc_n + 1) * hidden_n }, 0.5, s);
            defer own.drop(&j_in);
            var st_in = try makeRandBf16(12620 + @as(u64, @intCast(s_len)), &[_]c_int{ 1, s_len, kw }, 0.5, s);
            defer own.drop(&st_in);
            const n_el: usize = @intCast(s_len * kw);

            var r0 = try tnx.qwen4.ple.pleGateNormJoined(j_in, st_in, nk, nq, nc, hc_n, hidden_n, 1, s_len, 1e-6, s);
            defer r0.deinit();
            try evalAll(&[_]mlx.mlx_array{ r0.gv, r0.gvn });
            const ref_gv = try alloc.dupe(u16, (mlx.mlx_array_data_bfloat16(r0.gv) orelse return error.Unreadable)[0..n_el]);
            defer alloc.free(ref_gv);
            const ref_gvn = try alloc.dupe(u16, (mlx.mlx_array_data_bfloat16(r0.gvn) orelse return error.Unreadable)[0..n_el]);
            defer alloc.free(ref_gvn);
            const reps: usize = if (s_len == 256) 16 else 6;
            for (0..reps) |_| {
                var rc = try tnx.qwen4.ple.pleGateNormJoined(j_in, st_in, nk, nq, nc, hc_n, hidden_n, 1, s_len, 1e-6, s);
                defer rc.deinit();
                try evalAll(&[_]mlx.mlx_array{ rc.gv, rc.gvn });
                const got_gv = (mlx.mlx_array_data_bfloat16(rc.gv) orelse return error.Unreadable)[0..n_el];
                const got_gvn = (mlx.mlx_array_data_bfloat16(rc.gvn) orelse return error.Unreadable)[0..n_el];
                try testing.expectEqualSlices(u16, ref_gv, got_gv);
                try testing.expectEqualSlices(u16, ref_gvn, got_gvn);
            }
        }
        std.debug.print("  [w12b-ple-repeat S=256x16, S=2048x6] byte-identical -> ok\n", .{});
    }

    // 2. Q2-G64 LM-head M=4..8 STAGE_X=0,1,2 parity + Pass1/Pass2 timing breakdown
    {
        const vocab: c_int = 248320;
        const k_dim: c_int = 2048;
        const fmt = tnx.hint8Format(@intCast(k_dim)).?;

        var lo_q = mlx.mlx_array_new_int(-127);
        defer own.drop(&lo_q);
        var hi_q = mlx.mlx_array_new_int(128);
        defer own.drop(&hi_q);
        var rk_q = mlx.mlx_array_new();
        defer own.drop(&rk_q);
        try mlx.check(mlx.mlx_random_key(&rk_q, 12701));
        var h8_q = mlx.mlx_array_new();
        defer own.drop(&h8_q);
        try mlx.check(mlx.mlx_random_randint(&h8_q, lo_q, hi_q, &[_]c_int{ vocab, k_dim }, 2, .int8, rk_q, s));

        var lo_s = mlx.mlx_array_new_float(0.005);
        defer own.drop(&lo_s);
        var hi_s = mlx.mlx_array_new_float(0.02);
        defer own.drop(&hi_s);
        var rk_s = mlx.mlx_array_new();
        defer own.drop(&rk_s);
        try mlx.check(mlx.mlx_random_key(&rk_s, 12702));
        var h8_s = mlx.mlx_array_new();
        defer own.drop(&h8_s);
        try mlx.check(mlx.mlx_random_uniform(&h8_s, lo_s, hi_s, &[_]c_int{ @divExact(k_dim, 256), vocab }, 2, .float32, rk_s, s));
        try evalAll(&[_]mlx.mlx_array{ h8_q, h8_s });

        var q2w = try tnx.hint8_decode.quantizeHint8ToQ2G64(h8_q, h8_s, s);
        defer q2w.deinit();
        try evalAll(&[_]mlx.mlx_array{ q2w.q, q2w.s, q2w.b });

        std.debug.print("\n=== W12B Q2-G64 LM-head M=4..8 STAGE_X Breakdown (V=248320, K=2048) ===\n", .{});
        const bench_iters: usize = 8;
        for ([_]c_int{ 4, 5, 6, 7, 8 }) |m_val| {
            var x_in = try makeRandBf16(12710 + @as(u64, @intCast(m_val)), &[_]c_int{ m_val, k_dim }, 0.3, s);
            defer own.drop(&x_in);
            try evalSync(x_in);

            // Parity check against mode=0 (need_lse=true, top_k=16)
            var ref_p1 = try tnx.hint8_decode.q2Pass1ScanWithStageX(x_in, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, null, true, null, 0, s);
            defer ref_p1.deinit();
            const ref_ov2 = try tnx.hint8_decode.q2Top32RerankPass2(&ref_p1, h8_q, h8_s, .bfloat16, vocab, 16, true, s);
            defer _ = mlx.mlx_vector_array_free(ref_ov2);
            var ref_ids = mlx.mlx_array_new();
            defer own.drop(&ref_ids);
            var ref_lps = mlx.mlx_array_new();
            defer own.drop(&ref_lps);
            try mlx.check(mlx.mlx_vector_array_get(&ref_ids, ref_ov2, 0));
            try mlx.check(mlx.mlx_vector_array_get(&ref_lps, ref_ov2, 1));
            try evalAll(&[_]mlx.mlx_array{ ref_ids, ref_lps });
            const ref_i_s = (mlx.mlx_array_data_int32(ref_ids) orelse return error.Unreadable)[0..@intCast(m_val * 16)];
            const ref_lp_f = try readF32(ref_lps, s);
            defer alloc.free(ref_lp_f);

            const modes = if (m_val == 7) [_]u8{ 0, 1, 2 } else if (m_val == 8) [_]u8{ 0, 1, 2 } else [_]u8{ 0, 1, 2 };
            for ([_][]const u8{ "draft_top16", "verify_argmax" }, [_]bool{ true, false }) |kind_name, need_lse| {
                const topk: c_int = if (need_lse) 16 else 1;
                for (modes) |sx_mode| {
                    // Warm + parity check on first pass
                    {
                        var pw = try tnx.hint8_decode.q2Pass1ScanWithStageX(x_in, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, null, need_lse, null, sx_mode, s);
                        defer pw.deinit();
                        const ovw = try tnx.hint8_decode.q2Top32RerankPass2(&pw, h8_q, h8_s, .bfloat16, vocab, topk, need_lse, s);
                        defer _ = mlx.mlx_vector_array_free(ovw);
                        var idw = mlx.mlx_array_new();
                        defer own.drop(&idw);
                        try mlx.check(mlx.mlx_vector_array_get(&idw, ovw, 0));
                        try evalSync(idw);
                        if (need_lse and sx_mode != 0) {
                            var lpw = mlx.mlx_array_new();
                            defer own.drop(&lpw);
                            try mlx.check(mlx.mlx_vector_array_get(&lpw, ovw, 1));
                            try evalSync(lpw);
                            const got_i_s = (mlx.mlx_array_data_int32(idw) orelse return error.Unreadable)[0..@intCast(m_val * 16)];
                            const got_lp_f = try readF32(lpw, s);
                            defer alloc.free(got_lp_f);
                            try testing.expectEqualSlices(i32, ref_i_s, got_i_s);
                            try testing.expect(maxAbsDiff(ref_lp_f, got_lp_f) < 1e-4);
                        }
                    }

                    var best_p1: f64 = 1e9;
                    var best_p2: f64 = 1e9;
                    var best_tot: f64 = 1e9;
                    for (0..bench_iters) |_| {
                        const tp1 = nowNs();
                        var p1 = try tnx.hint8_decode.q2Pass1ScanWithStageX(x_in, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, null, need_lse, null, sx_mode, s);
                        defer p1.deinit();
                        try evalAll(&[_]mlx.mlx_array{ p1.out_v, p1.out_i });
                        const d_p1 = @as(f64, @floatFromInt(nowNs() - tp1)) / 1_000_000.0;

                        const tp2 = nowNs();
                        const ov2 = try tnx.hint8_decode.q2Top32RerankPass2(&p1, h8_q, h8_s, .bfloat16, vocab, topk, need_lse, s);
                        defer _ = mlx.mlx_vector_array_free(ov2);
                        var out_i = mlx.mlx_array_new();
                        defer own.drop(&out_i);
                        try mlx.check(mlx.mlx_vector_array_get(&out_i, ov2, 0));
                        try evalSync(out_i);
                        const d_p2 = @as(f64, @floatFromInt(nowNs() - tp2)) / 1_000_000.0;

                        const ttot = nowNs();
                        var p1b = try tnx.hint8_decode.q2Pass1ScanWithStageX(x_in, q2w.q, q2w.s, q2w.b, .bfloat16, vocab, null, need_lse, null, sx_mode, s);
                        defer p1b.deinit();
                        const ov2b = try tnx.hint8_decode.q2Top32RerankPass2(&p1b, h8_q, h8_s, .bfloat16, vocab, topk, need_lse, s);
                        defer _ = mlx.mlx_vector_array_free(ov2b);
                        var out_ib = mlx.mlx_array_new();
                        defer own.drop(&out_ib);
                        try mlx.check(mlx.mlx_vector_array_get(&out_ib, ov2b, 0));
                        try evalSync(out_ib);
                        const d_tot = @as(f64, @floatFromInt(nowNs() - ttot)) / 1_000_000.0;

                        if (d_p1 < best_p1) best_p1 = d_p1;
                        if (d_p2 < best_p2) best_p2 = d_p2;
                        if (d_tot < best_tot) best_tot = d_tot;
                    }
                    std.debug.print(
                        "  [M={d} {s:13} sx_mode={d}] p1={d:.3}ms p2={d:.3}ms tot={d:.3}ms (est fmt={s})\n",
                        .{ m_val, kind_name, sx_mode, best_p1, best_p2, best_tot, @tagName(fmt.scale) },
                    );
                }
            }
        }
    }

    // 3. DFlash2 Attention 5-layer Parity & Split-K Sweep (ctx=2048, B=8, HQ=16, HKV=2, D=128)
    {
        const hq: c_int = 16;
        const hkv: c_int = 2;
        const b_len: c_int = 8;
        const hd: c_int = 128;
        const cap: c_int = 2048;
        const ctx_len: usize = 2048;
        const window: u32 = 2048;

        var q_a = try makeRandBf16(12801, &[_]c_int{ 1, hq, b_len, hd }, 0.3, s);
        defer own.drop(&q_a);
        var kb_a = try makeRandBf16(12802, &[_]c_int{ 1, hkv, b_len, hd }, 0.3, s);
        defer own.drop(&kb_a);
        var vb_a = try makeRandBf16(12803, &[_]c_int{ 1, hkv, b_len, hd }, 0.3, s);
        defer own.drop(&vb_a);
        var kc_a = try makeRandBf16(12804, &[_]c_int{ 1, hkv, cap, hd }, 0.3, s);
        defer own.drop(&kc_a);
        var vc_a = try makeRandBf16(12805, &[_]c_int{ 1, hkv, cap, hd }, 0.3, s);
        defer own.drop(&vc_a);
        try evalAll(&[_]mlx.mlx_array{ q_a, kb_a, vb_a, kc_a, vc_a });

        // Reference via MLX SDPA
        const k_pair = [_]mlx.mlx_array{ kc_a, kb_a };
        const k_vec = mlx.mlx_vector_array_new_data(&k_pair, 2);
        defer _ = mlx.mlx_vector_array_free(k_vec);
        var full_k = mlx.mlx_array_new();
        defer own.drop(&full_k);
        try mlx.check(mlx.mlx_concatenate_axis(&full_k, k_vec, 2, s));
        const v_pair = [_]mlx.mlx_array{ vc_a, vb_a };
        const v_vec = mlx.mlx_vector_array_new_data(&v_pair, 2);
        defer _ = mlx.mlx_vector_array_free(v_vec);
        var full_v = mlx.mlx_array_new();
        defer own.drop(&full_v);
        try mlx.check(mlx.mlx_concatenate_axis(&full_v, v_vec, 2, s));
        var none_m = mlx.mlx_array_new();
        defer own.drop(&none_m);
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        var sdpa_raw = mlx.mlx_array_new();
        defer own.drop(&sdpa_raw);
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&sdpa_raw, q_a, full_k, full_v, attn_scale, "causal", none_m, none_m, false, s));
        var sdpa_t = mlx.mlx_array_new();
        defer own.drop(&sdpa_t);
        try mlx.check(mlx.mlx_transpose_axes(&sdpa_t, sdpa_raw, &[_]c_int{ 0, 2, 1, 3 }, 4, s));
        var sdpa_flat = mlx.mlx_array_new();
        defer own.drop(&sdpa_flat);
        try mlx.check(mlx.mlx_reshape(&sdpa_flat, sdpa_t, &[_]c_int{ 1, b_len, hq * hd }, 3, s));
        const sdpa_ref_f = try readF32(sdpa_flat, s);
        defer alloc.free(sdpa_ref_f);

        std.debug.print("\n=== W12B DFlash2 Attn 5L Split-K Sweep (ctx=2048, B=8, HQ=16, HKV=2, D=128) ===\n", .{});
        const sp_cands = [_]c_int{ 0, 8, 12, 16, 20, 24, 32 };
        const window_exact: u32 = @intCast(ctx_len + @as(usize, @intCast(b_len)));
        for ([_]bool{ false, true }) |use_nax| {
            for (sp_cands) |sp_cfg| {
                // Warm with ctx_start=137, window=2048; verify parity vs MLX causal SDPA with window=ctx_len+b_len.
                var y0 = try dflash2.dflashAttnWithSplitsOverride(q_a, kb_a, vb_a, kc_a, vc_a, 137, ctx_len, window, true, use_nax, sp_cfg, s);
                defer own.drop(&y0);
                try evalSync(y0);
                var y0_exact = try dflash2.dflashAttnWithSplitsOverride(q_a, kb_a, vb_a, kc_a, vc_a, 0, ctx_len, window_exact, true, use_nax, sp_cfg, s);
                defer own.drop(&y0_exact);
                const yf = try readF32(y0_exact, s);
                defer alloc.free(yf);
                const cos_a = cosine(sdpa_ref_f, yf);
                const diff_a = maxAbsDiff(sdpa_ref_f, yf);
                try testing.expect(cos_a >= 0.9999);

                var outs_5l: [5]mlx.mlx_array = @splat(.{});
                defer freeSlice(&outs_5l);
                var best_sync_5l: f64 = 1e9;
                for (0..10) |_| {
                    const t0 = nowNs();
                    for (0..5) |li| {
                        outs_5l[li] = try dflash2.dflashAttnWithSplitsOverride(q_a, kb_a, vb_a, kc_a, vc_a, 137, ctx_len, window, true, use_nax, sp_cfg, s);
                    }
                    try evalAll(&outs_5l);
                    const dt = @as(f64, @floatFromInt(nowNs() - t0)) / 1_000_000.0;
                    if (dt < best_sync_5l) best_sync_5l = dt;
                    freeSlice(&outs_5l);
                }

                // Amortized 50-call batch to measure pure GPU time without sync latency
                var outs_50: [50]mlx.mlx_array = @splat(.{});
                defer freeSlice(&outs_50);
                var best_amort_5l: f64 = 1e9;
                for (0..3) |_| {
                    const t0 = nowNs();
                    for (0..50) |bi| {
                        outs_50[bi] = try dflash2.dflashAttnWithSplitsOverride(q_a, kb_a, vb_a, kc_a, vc_a, 137, ctx_len, window, true, use_nax, sp_cfg, s);
                    }
                    try evalAll(&outs_50);
                    const dt = @as(f64, @floatFromInt(nowNs() - t0)) / (10.0 * 1_000_000.0);
                    if (dt < best_amort_5l) best_amort_5l = dt;
                    freeSlice(&outs_50);
                }
                std.debug.print(
                    "  [nax={any:5} sp_cfg={d:2}] cos={d:.7} max_diff={d:.5} | sync_5L={d:.3}ms | pure_gpu_5L={d:.3}ms\n",
                    .{ use_nax, sp_cfg, cos_a, diff_a, best_sync_5l, best_amort_5l },
                );
            }
        }

        // MLX SDPA 5-layer baseline
        var sdpa_outs: [5]mlx.mlx_array = @splat(.{});
        defer freeSlice(&sdpa_outs);
        var best_sdpa_5l: f64 = 1e9;
        for (0..10) |_| {
            const t0 = nowNs();
            for (0..5) |li| {
                var kk = mlx.mlx_array_new();
                defer own.drop(&kk);
                try mlx.check(mlx.mlx_concatenate_axis(&kk, k_vec, 2, s));
                var vv = mlx.mlx_array_new();
                defer own.drop(&vv);
                try mlx.check(mlx.mlx_concatenate_axis(&vv, v_vec, 2, s));
                var sr = mlx.mlx_array_new();
                defer own.drop(&sr);
                try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&sr, q_a, kk, vv, attn_scale, "causal", none_m, none_m, false, s));
                var st = mlx.mlx_array_new();
                defer own.drop(&st);
                try mlx.check(mlx.mlx_transpose_axes(&st, sr, &[_]c_int{ 0, 2, 1, 3 }, 4, s));
                sdpa_outs[li] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_reshape(&sdpa_outs[li], st, &[_]c_int{ 1, b_len, hq * hd }, 3, s));
            }
            try evalAll(&sdpa_outs);
            const dt = @as(f64, @floatFromInt(nowNs() - t0)) / 1_000_000.0;
            if (dt < best_sdpa_5l) best_sdpa_5l = dt;
            freeSlice(&sdpa_outs);
        }
        std.debug.print("  [MLX SDPA+cat+tr  ] sync_5L={d:.3}ms\n", .{best_sdpa_5l});
    }

    std.debug.print("gpu-q4h8: W12B PLE repeat + Q2 STAGE_X M=4..8 + dflashAttn splits -> ok\n", .{});
}

test "gpu-q4h8: Bug Audit R1 regressions (QSA multi-extra-block + PLE shape-aliasing/repeat + QSA Prequant + GDN par repeat + DFlash2 B>8)" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    // 47A: QSA tree/chain verify multi-extra-block parity (hist_len=2051 -> n_htail=3, 9-node chain -> n_extra=3 extra blocks).
    {
        var chain = mtp.TreeSpec.initLinear(&[_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18 });
        const q_len: c_int = 9;
        const p0_val: c_int = 2051;
        const ratio: c_int = 4;
        const n_idx: c_int = 4;
        const idx_hd: c_int = 128;
        const hq: c_int = 16;
        const hkv: c_int = 2;
        const hd: c_int = 256;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const cfg: cfg_mod.Config = .{
            .indexer_n_heads = 4,
            .indexer_head_dim = 128,
            .indexer_compress_ratio = 4,
            .indexer_budget = 256,
            .partial_rotary_factor = 0.25,
            .head_dim = 256,
            .num_attention_heads = 16,
            .num_key_value_heads = 2,
        };
        const empty_lw: h8l.LinearWeight = .{ .bf16 = .{} };
        var aw: attn.FullAttnWeights = .{
            .q_proj = empty_lw,
            .k_proj = empty_lw,
            .v_proj = empty_lw,
            .o_proj = empty_lw,
            .q_norm = .{},
            .k_norm = .{},
            .idx_qk = empty_lw,
            .idx_q_norm = try makeRandBf16(47001, &[_]c_int{idx_hd}, 0.5, s),
            .idx_k_norm = try makeRandBf16(47002, &[_]c_int{idx_hd}, 0.5, s),
        };
        defer own.drop(&aw.idx_q_norm);
        defer own.drop(&aw.idx_k_norm);

        var path_flat: [9 * 9]i32 = @splat(0);
        chain.fillRowAttnPaths(&path_flat);
        const nb_hist = @divTrunc(p0_val, ratio);
        const n_htail = @rem(p0_val, ratio);

        var ql: attn.QsaSlotLayer = .{ .hist_len = p0_val };
        defer ql.deinit();
        {
            var pooled_init = try makeRandBf16(47003, &[_]c_int{ 1, nb_hist, idx_hd }, 0.4, s);
            defer own.drop(&pooled_init);
            ql.pooled.set(own.take(&pooled_init));
        }
        if (n_htail > 0) {
            var raw_tail_init = try makeRandBf16(47004, &[_]c_int{ 1, n_htail, idx_hd }, 0.4, s);
            defer own.drop(&raw_tail_init);
            ql.raw_tail.set(own.take(&raw_tail_init));
        }

        var qk = try makeRandBf16(47005, &[_]c_int{ 1, q_len, (n_idx + 1) * idx_hd }, 0.4, s);
        defer own.drop(&qk);
        var k_raw = mlx.mlx_array_new();
        defer own.drop(&k_raw);
        try mlx.check(mlx.mlx_slice(&k_raw, qk, &[_]c_int{ 0, 0, n_idx * idx_hd }, 3, &[_]c_int{ 1, q_len, (n_idx + 1) * idx_hd }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));

        const stride: usize = @intCast(chain.max_depth + 1);
        var blocks = try mtp.qsaSelectTreeBlocks(&cfg, &aw, &ql, qk, k_raw, chain.depths[0..9], &path_flat, stride, chain.max_depth, p0_val, 0, s);
        defer own.drop(&blocks);
        try testing.expect(blocks.ctx != null);

        var hk_arr = try makeRandBf16(47006, &[_]c_int{ 1, hkv, p0_val, hd }, 0.3, s);
        defer own.drop(&hk_arr);
        var hv_arr = try makeRandBf16(47007, &[_]c_int{ 1, hkv, p0_val, hd }, 0.3, s);
        defer own.drop(&hv_arr);
        var nk_arr = try makeRandBf16(47008, &[_]c_int{ 1, hkv, q_len, hd }, 0.3, s);
        defer own.drop(&nk_arr);
        var nv_arr = try makeRandBf16(47009, &[_]c_int{ 1, hkv, q_len, hd }, 0.3, s);
        defer own.drop(&nv_arr);
        var q_arr = try makeRandBf16(47010, &[_]c_int{ 1, hq, q_len, hd }, 0.3, s);
        defer own.drop(&q_arr);

        const nb_tot = @divTrunc(p0_val + chain.max_depth + 1, ratio);
        const nb_limit: c_int = if (nb_tot > nb_hist) nb_tot else 0;
        var anc_arr = mlx.mlx_array_new_data(&chain.anc_masks, &[_]c_int{q_len}, 1, .uint32);
        defer own.drop(&anc_arr);
        var tree_out = try tnx.qsa.qsaGatherSdpaTreeExact(q_arr, hk_arr, hv_arr, nk_arr, nv_arr, blocks, anc_arr, p0_val, ratio, scale, nb_limit, s);
        defer own.drop(&tree_out);
        const tree_f = try readF32(tree_out, s);
        defer alloc.free(tree_f);

        var ser_ql: attn.QsaSlotLayer = .{ .hist_len = ql.hist_len };
        defer ser_ql.deinit();
        var ser_pooled = try cmm.cloneArr(ql.pooled.get());
        defer own.drop(&ser_pooled);
        ser_ql.pooled.set(own.take(&ser_pooled));
        var ser_tail: mlx.mlx_array = if (ql.raw_tail.get().ctx != null) try cmm.cloneArr(ql.raw_tail.get()) else .{};
        defer own.drop(&ser_tail);
        ser_ql.raw_tail.set(own.take(&ser_tail));
        var ser_k = try cmm.cloneArr(hk_arr);
        var ser_v = try cmm.cloneArr(hv_arr);
        defer own.drop(&ser_k);
        defer own.drop(&ser_v);

        const b_sh = mlx.getShape(blocks);
        for (0..@as(usize, @intCast(q_len))) |ni| {
            const ni_c: c_int = @intCast(ni);
            const st3_q = [_]c_int{ 1, 1, 1 };
            const st4_q = [_]c_int{ 1, 1, 1, 1 };
            var rk1 = mlx.mlx_array_new();
            defer own.drop(&rk1);
            try mlx.check(mlx.mlx_slice(&rk1, k_raw, &[_]c_int{ 0, ni_c, 0 }, 3, &[_]c_int{ 1, ni_c + 1, idx_hd }, 3, &st3_q, 3, s));
            var qk1 = mlx.mlx_array_new();
            defer own.drop(&qk1);
            try mlx.check(mlx.mlx_slice(&qk1, qk, &[_]c_int{ 0, ni_c, 0 }, 3, &[_]c_int{ 1, ni_c + 1, (n_idx + 1) * idx_hd }, 3, &st3_q, 3, s));
            var depth0 = [_]i32{0};
            var path0 = [_]i32{0};
            const step_pos: c_int = p0_val + ni_c;
            var ser_blk = try mtp.qsaSelectTreeBlocks(&cfg, &aw, &ser_ql, qk1, rk1, &depth0, &path0, 1, 0, step_pos, 0, s);
            defer own.drop(&ser_blk);
            try mtp.qsaCommitRawKeys(&cfg, &aw, &ser_ql, rk1, ser_ql.hist_len, 0, 1, 1, s);

            var t_blk_sl = mlx.mlx_array_new();
            defer own.drop(&t_blk_sl);
            try mlx.check(mlx.mlx_slice(&t_blk_sl, blocks, &[_]c_int{ 0, ni_c, 0 }, 3, &[_]c_int{ 1, ni_c + 1, b_sh[2] }, 3, &st3_q, 3, s));
            var t_blk_c = mlx.mlx_array_new();
            defer own.drop(&t_blk_c);
            try mlx.check(mlx.mlx_contiguous(&t_blk_c, t_blk_sl, false, s));
            var s_blk_c = mlx.mlx_array_new();
            defer own.drop(&s_blk_c);
            try mlx.check(mlx.mlx_contiguous(&s_blk_c, ser_blk, false, s));
            try evalAll(&[_]mlx.mlx_array{ t_blk_c, s_blk_c });
            const tp = mlx.mlx_array_data_int32(t_blk_c) orelse return error.Unreadable;
            const sp = mlx.mlx_array_data_int32(s_blk_c) orelse return error.Unreadable;
            try testing.expectEqualSlices(i32, sp[0..@intCast(b_sh[2])], tp[0..@intCast(b_sh[2])]);

            var q1 = mlx.mlx_array_new();
            defer own.drop(&q1);
            var nk1 = mlx.mlx_array_new();
            defer own.drop(&nk1);
            var nv1 = mlx.mlx_array_new();
            defer own.drop(&nv1);
            try mlx.check(mlx.mlx_slice(&q1, q_arr, &[_]c_int{ 0, 0, ni_c, 0 }, 4, &[_]c_int{ 1, hq, ni_c + 1, hd }, 4, &st4_q, 4, s));
            try mlx.check(mlx.mlx_slice(&nk1, nk_arr, &[_]c_int{ 0, 0, ni_c, 0 }, 4, &[_]c_int{ 1, hkv, ni_c + 1, hd }, 4, &st4_q, 4, s));
            try mlx.check(mlx.mlx_slice(&nv1, nv_arr, &[_]c_int{ 0, 0, ni_c, 0 }, 4, &[_]c_int{ 1, hkv, ni_c + 1, hd }, 4, &st4_q, 4, s));

            var ser_out = try tnx.qsa.qsaGatherSdpaTree(q1, ser_k, ser_v, nk1, nv1, ser_blk, null, step_pos, ratio, scale, s);
            defer own.drop(&ser_out);
            const ser_f = try readF32(ser_out, s);
            defer alloc.free(ser_f);
            for (0..@as(usize, @intCast(hq))) |hh| {
                const h_off_s = hh * @as(usize, @intCast(hd));
                const h_off_t = (hh * @as(usize, @intCast(q_len)) + ni) * @as(usize, @intCast(hd));
                try testing.expect(cosine(ser_f[h_off_s..][0..@intCast(hd)], tree_f[h_off_t..][0..@intCast(hd)]) > 0.9999);
                try testing.expect(maxAbsDiff(ser_f[h_off_s..][0..@intCast(hd)], tree_f[h_off_t..][0..@intCast(hd)]) < 2e-2);
            }

            const next_sk = blk_k: {
                const vec = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ ser_k, nk1 }, 2);
                defer _ = mlx.mlx_vector_array_free(vec);
                var o = mlx.mlx_array_new();
                defer own.drop(&o);
                try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 2, s));
                break :blk_k own.take(&o).unwrap();
            };
            const next_sv = blk_v: {
                const vec = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ ser_v, nv1 }, 2);
                defer _ = mlx.mlx_vector_array_free(vec);
                var o = mlx.mlx_array_new();
                defer own.drop(&o);
                try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 2, s));
                break :blk_v own.take(&o).unwrap();
            };
            own.drop(&ser_k);
            own.drop(&ser_v);
            ser_k = next_sk;
            ser_v = next_sv;
        }
        std.debug.print("  [47A qsa multi-extra-block hist=2051 q=9 (n_extra=3)] -> ok\n", .{});
    }

    // 47B: PLE (1,8)->(8,1)->(1,8) V1 shape-aliasing + V2 (1,18)->(2,9)->(1,18) parity & 8-rep repeatability.
    {
        const hc_n: c_int = 4;
        const hidden_n: c_int = 2048;
        const c_tot: c_int = hc_n * hidden_n;
        const k_sz: c_int = 4;
        const dil: c_int = 3;
        const st_len: c_int = (k_sz - 1) * dil;
        const eps: f32 = 1e-6;
        var nk = try makeRandBf16(47101, &[_]c_int{ hc_n, hidden_n }, 0.3, s);
        defer own.drop(&nk);
        var nq = try makeRandBf16(47102, &[_]c_int{ hc_n, hidden_n }, 0.3, s);
        defer own.drop(&nq);
        var nc = try makeRandBf16(47103, &[_]c_int{ hc_n, hidden_n }, 0.3, s);
        defer own.drop(&nc);
        var cw = try makeRandBf16(47104, &[_]c_int{ c_tot, k_sz, 1 }, 0.2, s);
        defer own.drop(&cw);
        var ones_h = mlx.mlx_array_new();
        defer own.drop(&ones_h);
        try mlx.check(mlx.mlx_ones(&ones_h, &[_]c_int{hidden_n}, 1, .bfloat16, s));

        const cases_v1 = [_]struct { b: c_int, seq: c_int }{
            .{ .b = 1, .seq = 8 },
            .{ .b = 8, .seq = 1 },
            .{ .b = 1, .seq = 8 },
        };
        for (cases_v1, 0..) |bs, ci| {
            var j_in = try makeRandBf16(47110 + @as(u64, ci), &[_]c_int{ bs.b, bs.seq, (hc_n + 1) * hidden_n }, 0.25, s);
            defer own.drop(&j_in);
            var st_in = try makeRandBf16(47120 + @as(u64, ci), &[_]c_int{ bs.b, bs.seq, c_tot }, 0.25, s);
            defer own.drop(&st_in);
            var prev_in = try makeRandBf16(47130 + @as(u64, ci), &[_]c_int{ bs.b, st_len, c_tot }, 0.25, s);
            defer own.drop(&prev_in);
            const n_el: usize = @intCast(bs.b * bs.seq * c_tot);

            var gn1_0 = try tnx.qwen4.ple.pleGateNormJoined(j_in, st_in, nk, nq, nc, hc_n, hidden_n, bs.b, bs.seq, eps, s);
            defer gn1_0.deinit();
            const gvn_sh = mlx.getShape(gn1_0.gvn);
            try testing.expectEqual(bs.b, gvn_sh[0]);
            try testing.expectEqual(bs.seq, gvn_sh[1]);
            var ca1_0 = try tnx.qwen4.ple.pleDilatedConvAdd(prev_in, gn1_0.gvn, gn1_0.gv, st_in, cw, bs.b, bs.seq, c_tot, k_sz, dil, s);
            defer ca1_0.deinit();
            const ca1_sh = mlx.getShape(ca1_0.out);
            try testing.expectEqual(bs.b, ca1_sh[0]);
            try testing.expectEqual(bs.seq, ca1_sh[1]);

            try evalAll(&[_]mlx.mlx_array{ ca1_0.out, ca1_0.new_state });
            const ref1_u = try alloc.dupe(u16, (mlx.mlx_array_data_bfloat16(ca1_0.out) orelse return error.Unreadable)[0..n_el]);
            defer alloc.free(ref1_u);
            const o1_f = try readF32(ca1_0.out, s);
            defer alloc.free(o1_f);
            for (o1_f) |v| try testing.expect(std.math.isFinite(v));

            // Unfused MLX reference check
            const st3_u = [_]c_int{ 1, 1, 1 };
            var kr_u = mlx.mlx_array_new();
            defer own.drop(&kr_u);
            var val_u = mlx.mlx_array_new();
            defer own.drop(&val_u);
            try mlx.check(mlx.mlx_slice(&kr_u, j_in, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ bs.b, bs.seq, c_tot }, 3, &st3_u, 3, s));
            try mlx.check(mlx.mlx_slice(&val_u, j_in, &[_]c_int{ 0, 0, c_tot }, 3, &[_]c_int{ bs.b, bs.seq, c_tot + hidden_n }, 3, &st3_u, 3, s));
            var key4_u = try cmm.hcGroupNorm(kr_u, nk, ones_h, hc_n, hidden_n, eps, bs.b, bs.seq, s);
            defer own.drop(&key4_u);
            var qry4_u = try cmm.hcGroupNorm(st_in, nq, ones_h, hc_n, hidden_n, eps, bs.b, bs.seq, s);
            defer own.drop(&qry4_u);
            var kq_u = mlx.mlx_array_new();
            defer own.drop(&kq_u);
            try mlx.check(mlx.mlx_multiply(&kq_u, key4_u, qry4_u, s));
            var gate_u = mlx.mlx_array_new();
            defer own.drop(&gate_u);
            try mlx.check(mlx.mlx_sum_axis(&gate_u, kq_u, -1, true, s));
            const g_dt = mlx.mlx_array_dtype(gate_u);
            var inv_sh = try cmm.scalarOf(1.0 / @sqrt(@as(f32, @floatFromInt(hidden_n))), g_dt, s);
            defer own.drop(&inv_sh);
            var gsc_u = mlx.mlx_array_new();
            defer own.drop(&gsc_u);
            try mlx.check(mlx.mlx_multiply(&gsc_u, gate_u, inv_sh, s));
            var gabs_u = mlx.mlx_array_new();
            defer own.drop(&gabs_u);
            try mlx.check(mlx.mlx_abs(&gabs_u, gsc_u, s));
            var fl_u = try cmm.scalarOf(1e-6, g_dt, s);
            defer own.drop(&fl_u);
            var gmx_u = mlx.mlx_array_new();
            defer own.drop(&gmx_u);
            try mlx.check(mlx.mlx_maximum(&gmx_u, gabs_u, fl_u, s));
            var gsq_u = mlx.mlx_array_new();
            defer own.drop(&gsq_u);
            try mlx.check(mlx.mlx_sqrt(&gsq_u, gmx_u, s));
            var gsgn_u = mlx.mlx_array_new();
            defer own.drop(&gsgn_u);
            try mlx.check(mlx.mlx_sign(&gsgn_u, gsc_u, s));
            var gsgd_u = mlx.mlx_array_new();
            defer own.drop(&gsgd_u);
            try mlx.check(mlx.mlx_multiply(&gsgd_u, gsq_u, gsgn_u, s));
            var gsig_u = mlx.mlx_array_new();
            defer own.drop(&gsig_u);
            try mlx.check(mlx.mlx_sigmoid(&gsig_u, gsgd_u, s));
            var val4_u = mlx.mlx_array_new();
            defer own.drop(&val4_u);
            try mlx.check(mlx.mlx_reshape(&val4_u, val_u, &[_]c_int{ bs.b, bs.seq, 1, hidden_n }, 4, s));
            var gv4_u = mlx.mlx_array_new();
            defer own.drop(&gv4_u);
            try mlx.check(mlx.mlx_multiply(&gv4_u, gsig_u, val4_u, s));
            var gv_u = mlx.mlx_array_new();
            defer own.drop(&gv_u);
            try mlx.check(mlx.mlx_reshape(&gv_u, gv4_u, &[_]c_int{ bs.b, bs.seq, c_tot }, 3, s));
            var gvn4_u = try cmm.hcGroupNorm(gv_u, nc, ones_h, hc_n, hidden_n, eps, bs.b, bs.seq, s);
            defer own.drop(&gvn4_u);
            var gvn_u = mlx.mlx_array_new();
            defer own.drop(&gvn_u);
            try mlx.check(mlx.mlx_reshape(&gvn_u, gvn4_u, &[_]c_int{ bs.b, bs.seq, c_tot }, 3, s));
            const p_cat = [_]mlx.mlx_array{ prev_in, gvn_u };
            const pv_u = mlx.mlx_vector_array_new_data(&p_cat, 2);
            defer _ = mlx.mlx_vector_array_free(pv_u);
            var cat_u = mlx.mlx_array_new();
            defer own.drop(&cat_u);
            try mlx.check(mlx.mlx_concatenate_axis(&cat_u, pv_u, 1, s));
            var conv_u = mlx.mlx_array_new();
            defer own.drop(&conv_u);
            try mlx.check(mlx.mlx_conv1d(&conv_u, cat_u, cw, 1, 0, dil, c_tot, s));
            var cact_u = try cmm.silu(conv_u, s);
            defer own.drop(&cact_u);
            var add_u = mlx.mlx_array_new();
            defer own.drop(&add_u);
            try mlx.check(mlx.mlx_add(&add_u, gv_u, cact_u, s));
            var out_u = mlx.mlx_array_new();
            defer own.drop(&out_u);
            try mlx.check(mlx.mlx_add(&out_u, st_in, add_u, s));
            const ref_u_f = try readF32(out_u, s);
            defer alloc.free(ref_u_f);
            try testing.expect(cosine(ref_u_f, o1_f) >= 0.9999);

            for (0..8) |_| {
                var gn1 = try tnx.qwen4.ple.pleGateNormJoined(j_in, st_in, nk, nq, nc, hc_n, hidden_n, bs.b, bs.seq, eps, s);
                defer gn1.deinit();
                var ca1 = try tnx.qwen4.ple.pleDilatedConvAdd(prev_in, gn1.gvn, gn1.gv, st_in, cw, bs.b, bs.seq, c_tot, k_sz, dil, s);
                defer ca1.deinit();
                try evalSync(ca1.out);
                try testing.expectEqualSlices(u16, ref1_u, (mlx.mlx_array_data_bfloat16(ca1.out) orelse return error.Unreadable)[0..n_el]);
            }
        }

        const cases_v2 = [_]struct { b: c_int, seq: c_int }{
            .{ .b = 1, .seq = 18 },
            .{ .b = 2, .seq = 9 },
            .{ .b = 1, .seq = 18 },
        };
        for (cases_v2, 0..) |bs, ci| {
            var j_in = try makeRandBf16(47140 + @as(u64, ci), &[_]c_int{ bs.b, bs.seq, (hc_n + 1) * hidden_n }, 0.25, s);
            defer own.drop(&j_in);
            var st_in = try makeRandBf16(47150 + @as(u64, ci), &[_]c_int{ bs.b, bs.seq, c_tot }, 0.25, s);
            defer own.drop(&st_in);
            var prev_in = try makeRandBf16(47160 + @as(u64, ci), &[_]c_int{ bs.b, st_len, c_tot }, 0.25, s);
            defer own.drop(&prev_in);
            const n_el: usize = @intCast(bs.b * bs.seq * c_tot);

            var gn1_0 = try tnx.qwen4.ple.pleGateNormJoined(j_in, st_in, nk, nq, nc, hc_n, hidden_n, bs.b, bs.seq, eps, s);
            defer gn1_0.deinit();
            var ca1_0 = try tnx.qwen4.ple.pleDilatedConvAdd(prev_in, gn1_0.gvn, gn1_0.gv, st_in, cw, bs.b, bs.seq, c_tot, k_sz, dil, s);
            defer ca1_0.deinit();

            var gn2_0 = try tnx.qwen4.ple.pleGateNormJoinedV2(j_in, st_in, null, null, nk, nq, nc, hc_n, hidden_n, bs.b, bs.seq, eps, s);
            defer gn2_0.deinit();
            const gvn2_sh = mlx.getShape(gn2_0.gvn);
            try testing.expectEqual(bs.b, gvn2_sh[0]);
            try testing.expectEqual(bs.seq, gvn2_sh[1]);
            var ca2_0 = try tnx.qwen4.ple.pleDilatedConvAddV2(prev_in, gn2_0.gvn, gn2_0.gv, cw, bs.b, bs.seq, c_tot, k_sz, dil, s);
            defer ca2_0.deinit();
            const ca2_sh = mlx.getShape(ca2_0.out);
            try testing.expectEqual(bs.b, ca2_sh[0]);
            try testing.expectEqual(bs.seq, ca2_sh[1]);

            try evalAll(&[_]mlx.mlx_array{ ca1_0.out, ca2_0.out, ca2_0.new_state });
            const ref2_u = try alloc.dupe(u16, (mlx.mlx_array_data_bfloat16(ca2_0.out) orelse return error.Unreadable)[0..n_el]);
            defer alloc.free(ref2_u);

            const o1_f = try readF32(ca1_0.out, s);
            defer alloc.free(o1_f);
            const o2_f = try readF32(ca2_0.out, s);
            defer alloc.free(o2_f);
            try testing.expect(cosine(o1_f, o2_f) >= 0.9999);
            try testing.expect(maxAbsDiff(o1_f, o2_f) <= 2e-2);

            for (0..8) |_| {
                var gn2 = try tnx.qwen4.ple.pleGateNormJoinedV2(j_in, st_in, null, null, nk, nq, nc, hc_n, hidden_n, bs.b, bs.seq, eps, s);
                defer gn2.deinit();
                var ca2 = try tnx.qwen4.ple.pleDilatedConvAddV2(prev_in, gn2.gvn, gn2.gv, cw, bs.b, bs.seq, c_tot, k_sz, dil, s);
                defer ca2.deinit();
                try evalSync(ca2.out);
                try testing.expectEqualSlices(u16, ref2_u, (mlx.mlx_array_data_bfloat16(ca2.out) orelse return error.Unreadable)[0..n_el]);
            }
        }
        std.debug.print("  [47B ple V1 (1,8)->(8,1)->(1,8) + V2 (1,18)->(2,9)->(1,18) 8-rep] -> ok\n", .{});
    }

    // 47C: qsaGatherSdpaPrefillI8Prequant (K26_QUANT + QSA_PREFILL_I8) parity + 4-rep repeatability.
    {
        const seq_len: c_int = 256;
        const offset: c_int = 4096;
        const hq: c_int = 16;
        const hkv: c_int = 2;
        const hd: c_int = 256;
        const ratio: c_int = 4;
        const kv_tot: c_int = offset + seq_len;
        const nb_tot: c_int = @divExact(kv_tot, ratio);
        const a_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

        var qp = try makeRandBf16(47201, &[_]c_int{ 1, seq_len, hq * hd * 2 }, 0.25, s);
        defer own.drop(&qp);
        var kp = try makeRandBf16(47202, &[_]c_int{ 1, seq_len, hkv * hd }, 0.25, s);
        defer own.drop(&kp);
        var vp = try makeRandBf16(47203, &[_]c_int{ 1, seq_len, hkv * hd }, 0.25, s);
        defer own.drop(&vp);
        var qnw = try makeRandBf16(47204, &[_]c_int{hd}, 0.4, s);
        defer own.drop(&qnw);
        var knw = try makeRandBf16(47205, &[_]c_int{hd}, 0.4, s);
        defer own.drop(&knw);
        var hk = try makeRandBf16(47206, &[_]c_int{ 1, hkv, offset, hd }, 0.2, s);
        defer own.drop(&hk);
        var hv = try makeRandBf16(47207, &[_]c_int{ 1, hkv, offset, hd }, 0.2, s);
        defer own.drop(&hv);
        var q_idx = try makeRandBf16(47208, &[_]c_int{ 1, 4, seq_len, 128 }, 0.2, s);
        defer own.drop(&q_idx);
        var pooled = try makeRandBf16(47209, &[_]c_int{ 1, nb_tot, 128 }, 0.2, s);
        defer own.drop(&pooled);
        var sc = try tnx.qsa.qsaScoreFusedI8(q_idx, pooled, s);
        defer own.drop(&sc);
        var bl = try tnx.qsa.qsaSelectTopBlocks(sc, offset, seq_len, nb_tot, ratio, 512, s);
        defer own.drop(&bl);

        var prep_r = (try tnx.qsa.attnPrefillQkvPrep(qp, kp, vp, qnw, knw, hq, hkv, seq_len, offset, 64, 1e7, 1e-6, s)).?;
        defer prep_r.deinit();
        var prep_q = (try tnx.qsa.attnPrefillQkvPrepQuant(qp, kp, vp, qnw, knw, hq, hkv, seq_len, offset, 64, 1e7, 1e-6, s)).?;
        defer prep_q.deinit();

        var fk_r = blk_k: {
            const vec = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ hk, prep_r.k_rope }, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            var o = mlx.mlx_array_new();
            defer own.drop(&o);
            try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 2, s));
            break :blk_k own.take(&o).unwrap();
        };
        defer own.drop(&fk_r);
        var fv_r = blk_v: {
            const vec = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ hv, prep_r.v_t }, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            var o = mlx.mlx_array_new();
            defer own.drop(&o);
            try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 2, s));
            break :blk_v own.take(&o).unwrap();
        };
        defer own.drop(&fv_r);
        var fk_q = blk_kq: {
            const vec = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ hk, prep_q.k_rope }, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            var o = mlx.mlx_array_new();
            defer own.drop(&o);
            try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 2, s));
            break :blk_kq own.take(&o).unwrap();
        };
        defer own.drop(&fk_q);
        var fv_q = blk_vq: {
            const vec = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ hv, prep_q.v_t }, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            var o = mlx.mlx_array_new();
            defer own.drop(&o);
            try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 2, s));
            break :blk_vq own.take(&o).unwrap();
        };
        defer own.drop(&fv_q);

        var y_ref = try tnx.qsa.qsaGatherSdpaPrefill(prep_r.q_rope, fk_r, fv_r, bl, offset, ratio, a_scale, s);
        defer own.drop(&y_ref);
        var y_pq0 = try tnx.qsa.qsaGatherSdpaPrefillI8Prequant(prep_q.q_q, prep_q.q_s, fk_q, fv_q, bl, offset, ratio, a_scale, s);
        defer own.drop(&y_pq0);
        try evalAll(&[_]mlx.mlx_array{ y_ref, y_pq0 });
        const ref_f = try readF32(y_ref, s);
        defer alloc.free(ref_f);
        const got_f = try readF32(y_pq0, s);
        defer alloc.free(got_f);
        try testing.expect(cosine(ref_f, got_f) >= 0.9995);
        try testing.expect(maxAbsDiff(ref_f, got_f) <= 3e-2);

        const n_qsa: usize = @intCast(hq * seq_len * hd);
        const ref_u = try alloc.dupe(u16, (mlx.mlx_array_data_bfloat16(y_pq0) orelse return error.Unreadable)[0..n_qsa]);
        defer alloc.free(ref_u);
        for (0..4) |_| {
            var y_rep = try tnx.qsa.qsaGatherSdpaPrefillI8Prequant(prep_q.q_q, prep_q.q_s, fk_q, fv_q, bl, offset, ratio, a_scale, s);
            defer own.drop(&y_rep);
            try evalSync(y_rep);
            try testing.expectEqualSlices(u16, ref_u, (mlx.mlx_array_data_bfloat16(y_rep) orelse return error.Unreadable)[0..n_qsa]);
        }
        std.debug.print("  [47C qsaGatherSdpaPrefillI8Prequant parity + 4-rep] -> ok\n", .{});
    }

    // 47D: GDN Chunk WY S=2048 8-rep repeatability (step_hm barrier) + DFlash2 B=10 non-NAX rejection.
    {
        const seq_len: c_int = 2048;
        const hk: c_int = 4;
        const hv: c_int = 8;
        const dk: c_int = 128;
        const dv: c_int = 128;
        var q_g = try makeRandBf16(47301, &[_]c_int{ 1, seq_len, hk, dk }, 0.1, s);
        defer own.drop(&q_g);
        var k_g = try makeRandBf16(47302, &[_]c_int{ 1, seq_len, hk, dk }, 0.1, s);
        defer own.drop(&k_g);
        var v_g = try makeRandBf16(47303, &[_]c_int{ 1, seq_len, hv, dv }, 0.3, s);
        defer own.drop(&v_g);
        var ag = try makeRandBf16(47304, &[_]c_int{ 1, seq_len, hv }, 1.0, s);
        defer own.drop(&ag);
        var g_g = mlx.mlx_array_new();
        defer own.drop(&g_g);
        try mlx.check(mlx.mlx_sigmoid(&g_g, ag, s));
        var ab = try makeRandBf16(47305, &[_]c_int{ 1, seq_len, hv }, 1.0, s);
        defer own.drop(&ab);
        var b_g = mlx.mlx_array_new();
        defer own.drop(&b_g);
        try mlx.check(mlx.mlx_sigmoid(&b_g, ab, s));
        var st_g = try makeRandBf16(47306, &[_]c_int{ 1, hv, dv, dk }, 0.2, s);
        defer own.drop(&st_g);

        const n_y: usize = @intCast(seq_len * hv * dv);
        const n_s: usize = @intCast(hv * dv * dk);
        var w0 = try tnx.qwen4.gdn_chunk.gdnChunkWyPrefill(q_g, k_g, v_g, g_g, b_g, st_g, .bfloat16, s);
        defer w0.deinit();
        try evalAll(&[_]mlx.mlx_array{ w0.y, w0.ssm_state });
        const ref_y = try alloc.dupe(u16, (mlx.mlx_array_data_bfloat16(w0.y) orelse return error.Unreadable)[0..n_y]);
        defer alloc.free(ref_y);
        const ref_st = try alloc.dupe(u16, (mlx.mlx_array_data_bfloat16(w0.ssm_state) orelse return error.Unreadable)[0..n_s]);
        defer alloc.free(ref_st);
        const y0_f = try readF32(w0.y, s);
        defer alloc.free(y0_f);
        for (y0_f) |v| try testing.expect(std.math.isFinite(v));

        for (0..8) |_| {
            var wr = try tnx.qwen4.gdn_chunk.gdnChunkWyPrefill(q_g, k_g, v_g, g_g, b_g, st_g, .bfloat16, s);
            defer wr.deinit();
            try evalAll(&[_]mlx.mlx_array{ wr.y, wr.ssm_state });
            try testing.expectEqualSlices(u16, ref_y, (mlx.mlx_array_data_bfloat16(wr.y) orelse return error.Unreadable)[0..n_y]);
            try testing.expectEqualSlices(u16, ref_st, (mlx.mlx_array_data_bfloat16(wr.ssm_state) orelse return error.Unreadable)[0..n_s]);
        }

        var q_b10 = try makeRandBf16(47401, &[_]c_int{ 1, 16, 10, 128 }, 0.2, s);
        defer own.drop(&q_b10);
        var k_b10 = try makeRandBf16(47402, &[_]c_int{ 1, 2, 10, 128 }, 0.2, s);
        defer own.drop(&k_b10);
        var c_b10 = try makeRandBf16(47403, &[_]c_int{ 1, 2, 64, 128 }, 0.2, s);
        defer own.drop(&c_b10);
        try testing.expectError(
            error.FusedAttnUnsupported,
            dflash2.dflashAttnFused(q_b10, k_b10, k_b10, c_b10, c_b10, 0, 32, 2048, true, s),
        );
        std.debug.print("  [47D gdnChunk S=2048 8-rep + dflashAttnFused B=10 reject] -> ok\n", .{});
    }

    std.debug.print("gpu-q4h8: Bug Audit R1 regressions -> ok\n", .{});
}

test "gpu-q4h8: W13B Stage-2 SLOT_SCATTER parity, repeat & S=17724 bench" {
    if (mlx.noGpuBackend() or !tnx.nax()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;
    const do_bench = (std.c.getenv("QWEN4_ROOFLINE") != null);
    const EnvWrap = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };

    // Lossless Zero-Atomic Deterministic Slot-Scatter (TNX_MOE_S2_SLOT_SCATTER=1): parity, 8-rep bit-identity & S=17724 bench
    {
        const s2_envs = [_][*:0]const u8{
            "TNX_MOE_S2_SLOT_SCATTER",
            "TNX_MOE_S2_SLOT_F32",
            "TNX_MOE_S2_SLOT_STRIP",
            "TNX_MOE_S2_NO_ATOMIC",
            "TNX_MOE_S2_SORTED",
            "TNX_MOE_S2_BM",
            "TNX_MOE_S2_BM_MIN_PAIRS",
            "TNX_MOE_S2_BN",
            "TNX_MOE_S2_NSG",
            "TNX_MOE_S2_DIRECT",
            "TNX_MOE_S2_PAIR",
            "TNX_MOE_S2_NREP",
            "TNX_MOE_S2_TILEX",
            "TNX_MOE_S2_OT_ROWS",
            "TNX_MOE_S2_OT_F16",
            "TNX_MOE_EXPERT_PERSIST",
        };
        var s2_prev: [s2_envs.len]?[*:0]const u8 = undefined;
        for (s2_envs, 0..) |nm, idx| s2_prev[idx] = std.c.getenv(nm);
        defer {
            for (s2_envs, 0..) |nm, idx| {
                if (s2_prev[idx]) |v| _ = EnvWrap.setenv(nm, v, 1) else _ = EnvWrap.unsetenv(nm);
            }
        }
        const SlotArmCfg = struct {
            label: []const u8,
            no_atom: [:0]const u8 = "1",
            sorted: [:0]const u8 = "1",
            slot_sc: [:0]const u8 = "1",
            slot_f32: [:0]const u8 = "0",
            strip: [:0]const u8 = "0",
            bm: [:0]const u8 = "64",
            bn: [:0]const u8 = "128",
            nsg: [:0]const u8 = "8",
            direct: [:0]const u8 = "1",
            pair: [:0]const u8 = "0",
            nrep: [:0]const u8 = "1",
            ot_rows: [:0]const u8 = "32",
            ot_f16: [:0]const u8 = "0",
            tilex: [:0]const u8 = "1",
            persist: [:0]const u8 = "0",
        };
        const setSlotArm = struct {
            fn call(cfg: SlotArmCfg) void {
                _ = EnvWrap.setenv("TNX_MOE_EXPERT_PERSIST", cfg.persist, 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_PAIR", cfg.pair, 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_BM", cfg.bm, 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_BM_MIN_PAIRS", "0", 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_BN", cfg.bn, 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_NSG", cfg.nsg, 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_DIRECT", cfg.direct, 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_NREP", cfg.nrep, 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_OT_ROWS", cfg.ot_rows, 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_OT_F16", cfg.ot_f16, 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_TILEX", cfg.tilex, 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_NO_ATOMIC", cfg.no_atom, 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_SORTED", cfg.sorted, 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_SLOT_SCATTER", cfg.slot_sc, 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_SLOT_F32", cfg.slot_f32, 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_SLOT_STRIP", cfg.strip, 1);
            }
        }.call;

        const m_p: c_int = 1340;
        const e_m: c_int = 64;
        const topk: c_int = 8;
        const inter: c_int = 512;
        const k_dim: c_int = 2048;
        const total_pairs = m_p * topk;
        const ig = @divExact(inter, 256);

        var prng = std.Random.DefaultPrng.init(0x13D201);
        const rnd = prng.random();
        const act_q_buf = try alloc.alloc(i8, @intCast(total_pairs * inter));
        defer alloc.free(act_q_buf);
        for (act_q_buf) |*v| v.* = rnd.intRangeAtMost(i8, -96, 96);
        const act_s_buf = try alloc.alloc(f32, @intCast(ig * total_pairs));
        defer alloc.free(act_s_buf);
        for (act_s_buf) |*v| v.* = 0.008 + 0.004 * rnd.float(f32);
        const dn_q_buf = try alloc.alloc(i8, @intCast(e_m * k_dim * inter));
        defer alloc.free(dn_q_buf);
        for (dn_q_buf) |*v| v.* = rnd.intRangeAtMost(i8, -96, 96);
        const dn_s_buf = try alloc.alloc(f32, @intCast(e_m * k_dim * ig));
        defer alloc.free(dn_s_buf);
        for (dn_s_buf) |*v| v.* = 0.003 + 0.002 * rnd.float(f32);
        const inds_buf = try alloc.alloc(u32, @intCast(total_pairs));
        defer alloc.free(inds_buf);
        for (0..@intCast(total_pairs)) |i| inds_buf[i] = rnd.uintLessThan(u32, @intCast(e_m));

        var act_q = mlx.mlx_array_new_data(act_q_buf.ptr, &[_]c_int{ total_pairs, inter }, 2, .int8);
        defer own.drop(&act_q);
        var act_s = mlx.mlx_array_new_data(act_s_buf.ptr, &[_]c_int{ ig, total_pairs }, 2, .float32);
        defer own.drop(&act_s);
        var dn_q = mlx.mlx_array_new_data(dn_q_buf.ptr, &[_]c_int{ e_m, k_dim, inter }, 3, .int8);
        defer own.drop(&dn_q);
        var dn_s = mlx.mlx_array_new_data(dn_s_buf.ptr, &[_]c_int{ e_m, k_dim, ig }, 3, .float32);
        defer own.drop(&dn_s);
        var iarr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{total_pairs}, 1, .uint32);
        defer own.drop(&iarr);
        var sc_a = try makeRandBf16(13401, &[_]c_int{ m_p, topk }, 0.25, s);
        defer own.drop(&sc_a);
        var sh_a = try makeRandBf16(13402, &[_]c_int{ m_p, k_dim }, 0.3, s);
        defer own.drop(&sh_a);
        var gt_a = try makeRandBf16(13403, &[_]c_int{m_p}, 1.0, s);
        defer own.drop(&gt_a);
        var rt = try tnx.hint8_moe_fused.moeRouteTilesB256Bm(iarr, total_pairs, e_m, topk, 64, s);
        defer rt.deinit();
        try evalAll(&[_]mlx.mlx_array{ act_q, act_s, dn_q, dn_s, iarr, sc_a, sh_a, gt_a, rt.tiles, rt.count, rt.order });

        // Reference: deterministic sorted scatter (NO_ATOMIC=1) with & without shared
        setSlotArm(.{ .label = "ref", .no_atom = "1", .sorted = "1", .slot_sc = "0", .direct = "0", .pair = "1" });
        var ref_plain = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256Bm(act_q, dn_q, act_s, dn_s, rt.tiles, rt.count, rt.order, sc_a, total_pairs, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
        defer own.drop(&ref_plain);
        var ref_shared = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(act_q, dn_q, act_s, dn_s, rt.tiles, rt.count, rt.order, sc_a, sh_a, gt_a, total_pairs, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
        defer own.drop(&ref_shared);
        try evalAll(&[_]mlx.mlx_array{ ref_plain, ref_shared });
        const ref_pf = try readF32(ref_plain, s);
        defer alloc.free(ref_pf);
        const ref_sf = try readF32(ref_shared, s);
        defer alloc.free(ref_sf);

        // Lossless SLOT_SCATTER parity + 8-repeat bit-identity across full f32, stripped bf16 & DIRECT/NREP/PAIR/BN256/PERSIST
        const p_cfgs = [_]SlotArmCfg{
            .{ .label = "slot_f32", .slot_f32 = "1", .strip = "0", .direct = "0", .pair = "1" },
            .{ .label = "slot_f32_ot16_nrep1", .slot_f32 = "1", .direct = "0", .pair = "0", .nrep = "1", .ot_rows = "16", .ot_f16 = "0" },
            .{ .label = "slot_f32_ot16_nrep2", .slot_f32 = "1", .direct = "0", .pair = "0", .nrep = "2", .ot_rows = "16", .ot_f16 = "0" },
            .{ .label = "slot_f32_pair2_ot16", .slot_f32 = "1", .direct = "0", .pair = "2", .nrep = "1", .ot_rows = "16", .ot_f16 = "0", .tilex = "0" },
            .{ .label = "slot_f32_strip512", .slot_f32 = "1", .strip = "512", .direct = "0", .pair = "0", .nrep = "4", .ot_rows = "16", .ot_f16 = "0" },
            .{ .label = "strip256_bf16", .slot_f32 = "0", .strip = "256", .direct = "0", .pair = "1" },
            .{ .label = "slot_bf16_dir_nrep2", .slot_f32 = "0", .direct = "1", .pair = "0", .nrep = "2" },
            .{ .label = "slot_bf16_dir_nrep4", .slot_f32 = "0", .direct = "1", .pair = "0", .nrep = "4" },
            .{ .label = "slot_bf16_dir_pair1", .slot_f32 = "0", .direct = "1", .pair = "1", .nrep = "1" },
            .{ .label = "slot_bf16_dir_bn256", .slot_f32 = "0", .direct = "1", .pair = "0", .bn = "256", .nsg = "16" },
            .{ .label = "slot_bf16_dir_persist", .slot_f32 = "0", .direct = "1", .pair = "0", .persist = "1" },
            .{ .label = "slot_ot16_nrep2", .slot_f32 = "0", .direct = "0", .pair = "0", .nrep = "2", .ot_rows = "16", .ot_f16 = "0" },
            .{ .label = "slot_ot32f16_nrep2", .slot_f32 = "0", .direct = "0", .pair = "0", .nrep = "2", .ot_rows = "32", .ot_f16 = "1" },
            .{ .label = "slot_bf16_pair2_ot32f16", .slot_f32 = "0", .direct = "0", .pair = "2", .nrep = "1", .ot_rows = "32", .ot_f16 = "1" },
            .{ .label = "slot_pair1_ot64f16", .slot_f32 = "0", .direct = "0", .pair = "1", .nrep = "1", .ot_rows = "64", .ot_f16 = "1" },
        };
        const n_elems: usize = @intCast(m_p * k_dim);
        for (p_cfgs) |pc| {
            setSlotArm(pc);
            var got_plain = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256Bm(act_q, dn_q, act_s, dn_s, rt.tiles, rt.count, rt.order, sc_a, total_pairs, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
            defer own.drop(&got_plain);
            var got_shared = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(act_q, dn_q, act_s, dn_s, rt.tiles, rt.count, rt.order, sc_a, sh_a, gt_a, total_pairs, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
            defer own.drop(&got_shared);
            try evalAll(&[_]mlx.mlx_array{ got_plain, got_shared });
            const got_pf = try readF32(got_plain, s);
            defer alloc.free(got_pf);
            const got_sf = try readF32(got_shared, s);
            defer alloc.free(got_sf);
            const c_plain = cosine(ref_pf, got_pf);
            const c_shared = cosine(ref_sf, got_sf);
            if (!(c_plain > 0.99999 and c_shared > 0.99999)) {
                std.debug.print("\nFAIL W13 {s} parity: plain={d:.7} shared={d:.7}\n", .{ pc.label, c_plain, c_shared });
            }
            try testing.expect(c_plain > 0.99999);
            try testing.expect(c_shared > 0.99999);

            var rep0_c = mlx.mlx_array_new();
            defer own.drop(&rep0_c);
            try mlx.check(mlx.mlx_contiguous(&rep0_c, got_shared, false, s));
            try evalSync(rep0_c);
            const rep0_ptr = mlx.mlx_array_data_bfloat16(rep0_c) orelse return error.Unreadable;
            const rep0_copy = try alloc.alloc(u16, n_elems);
            defer alloc.free(rep0_copy);
            @memcpy(rep0_copy, rep0_ptr[0..n_elems]);
            for (0..8) |_| {
                var rep_i = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(act_q, dn_q, act_s, dn_s, rt.tiles, rt.count, rt.order, sc_a, sh_a, gt_a, total_pairs, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
                defer own.drop(&rep_i);
                var rep_ic = mlx.mlx_array_new();
                defer own.drop(&rep_ic);
                try mlx.check(mlx.mlx_contiguous(&rep_ic, rep_i, false, s));
                try evalSync(rep_ic);
                const ri_ptr = mlx.mlx_array_data_bfloat16(rep_ic) orelse return error.Unreadable;
                try testing.expectEqualSlices(u16, rep0_copy, ri_ptr[0..n_elems]);
            }
            std.debug.print("  [W13 SLOT_SCATTER {s:21} M={d}] parity=(plain:{d:.7}, shared:{d:.7}) 8-repeat_bit_identical=yes\n", .{ pc.label, m_p, c_plain, c_shared });
        }

        // Explicit refusal-by-name guards for SLOT_SCATTER (no silent fallback or precision downgrade).
        {
            setSlotArm(.{ .label = "refuse_otf16_ot64", .slot_f32 = "1", .direct = "0", .ot_rows = "64", .bn = "128", .ot_f16 = "0" });
            try testing.expectError(
                error.TurboNaxSlotScatterRefused,
                tnx.hint8_moe_fused.coopGemmStage2ScatterB256Bm(act_q, dn_q, act_s, dn_s, rt.tiles, rt.count, rt.order, sc_a, total_pairs, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s),
            );
            setSlotArm(.{ .label = "refuse_bad_pairs", .slot_f32 = "1", .direct = "0", .ot_rows = "16", .ot_f16 = "0" });
            try testing.expectError(
                error.TurboNaxSlotScatterRefused,
                tnx.hint8_moe_fused.coopGemmStage2ScatterB256Bm(act_q, dn_q, act_s, dn_s, rt.tiles, rt.count, rt.order, sc_a, total_pairs - 1, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s),
            );
            setSlotArm(.{ .label = "refuse_bad_slot_f32", .slot_f32 = "2", .direct = "0", .ot_rows = "16", .ot_f16 = "0" });
            try testing.expectError(
                error.TurboNaxSlotScatterRefused,
                tnx.hint8_moe_fused.coopGemmStage2ScatterB256Bm(act_q, dn_q, act_s, dn_s, rt.tiles, rt.count, rt.order, sc_a, total_pairs, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s),
            );
            std.debug.print("  [W13 SLOT_SCATTER refusals] ot64_f32=Refused pairs_mismatch=Refused bad_slot_f32=Refused -> ok\n", .{});
        }

        if (do_bench) {
            const m_b: c_int = 17724;
            const e_b: c_int = 256;
            const tp_b: c_int = m_b * topk;
            var aq_b = try makeRandBf16(13410, &[_]c_int{ tp_b, inter }, 0.25, s);
            defer own.drop(&aq_b);
            var aq_q = try tnx.quantizeI8(aq_b, tnx.hint8Format(inter).?, .w, s);
            defer aq_q.deinit();
            var act_s_t = mlx.mlx_array_new();
            defer own.drop(&act_s_t);
            try mlx.check(mlx.mlx_transpose(&act_s_t, aq_q.s, s));
            var act_s_c = mlx.mlx_array_new();
            defer own.drop(&act_s_c);
            try mlx.check(mlx.mlx_contiguous(&act_s_c, act_s_t, false, s));
            const dn_qb = try alloc.alloc(i8, @intCast(e_b * k_dim * inter));
            defer alloc.free(dn_qb);
            for (dn_qb, 0..) |*v, idx| v.* = dn_q_buf[idx % dn_q_buf.len];
            const dn_sb = try alloc.alloc(f32, @intCast(e_b * k_dim * ig));
            defer alloc.free(dn_sb);
            for (dn_sb, 0..) |*v, idx| v.* = dn_s_buf[idx % dn_s_buf.len];
            const ib_b = try alloc.alloc(u32, @intCast(tp_b));
            defer alloc.free(ib_b);
            for (0..@intCast(tp_b)) |i| ib_b[i] = rnd.uintLessThan(u32, @intCast(e_b));
            var dn_q8 = mlx.mlx_array_new_data(dn_qb.ptr, &[_]c_int{ e_b, k_dim, inter }, 3, .int8);
            defer own.drop(&dn_q8);
            var dn_s8 = mlx.mlx_array_new_data(dn_sb.ptr, &[_]c_int{ e_b, k_dim, ig }, 3, .float32);
            defer own.drop(&dn_s8);
            var ia_b = mlx.mlx_array_new_data(ib_b.ptr, &[_]c_int{tp_b}, 1, .uint32);
            defer own.drop(&ia_b);
            var sc_b = try makeRandBf16(13411, &[_]c_int{ m_b, topk }, 0.25, s);
            defer own.drop(&sc_b);
            var sh_b = try makeRandBf16(13412, &[_]c_int{ m_b, k_dim }, 0.3, s);
            defer own.drop(&sh_b);
            var gt_b = try makeRandBf16(13413, &[_]c_int{m_b}, 1.0, s);
            defer own.drop(&gt_b);
            var rt_b = try tnx.hint8_moe_fused.moeRouteTilesB256Bm(ia_b, tp_b, e_b, topk, 64, s);
            defer rt_b.deinit();
            try evalAll(&[_]mlx.mlx_array{ aq_q.q, act_s_c, dn_q8, dn_s8, ia_b, sc_b, sh_b, gt_b, rt_b.tiles, rt_b.count, rt_b.order });

            const b_arms = [_]SlotArmCfg{
                .{ .label = "atomic_f32", .no_atom = "0", .sorted = "0", .slot_sc = "0", .direct = "0", .pair = "1" },
                .{ .label = "sorted_noatom", .no_atom = "1", .sorted = "1", .slot_sc = "0", .direct = "0", .pair = "1" },
                .{ .label = "slot_f32_ot16_nrep1", .slot_f32 = "1", .direct = "0", .pair = "0", .nrep = "1", .ot_rows = "16", .ot_f16 = "0" },
                .{ .label = "slot_f32_ot16_nrep2", .slot_f32 = "1", .direct = "0", .pair = "0", .nrep = "2", .ot_rows = "16", .ot_f16 = "0" },
                .{ .label = "slot_f32_ot16_nrep4", .slot_f32 = "1", .direct = "0", .pair = "0", .nrep = "4", .ot_rows = "16", .ot_f16 = "0" },
                .{ .label = "slot_f32_pair2_ot16_tx0", .slot_f32 = "1", .direct = "0", .pair = "2", .nrep = "1", .ot_rows = "16", .ot_f16 = "0", .tilex = "0" },
                .{ .label = "slot_f32_pair2_ot16_tx1", .slot_f32 = "1", .direct = "0", .pair = "2", .nrep = "1", .ot_rows = "16", .ot_f16 = "0", .tilex = "1" },
                .{ .label = "slot_f32_strip512_nrep4", .slot_f32 = "1", .strip = "512", .direct = "0", .pair = "0", .nrep = "4", .ot_rows = "16", .ot_f16 = "0" },
                .{ .label = "slot_bf16_ot32f16_nrep2", .slot_f32 = "0", .direct = "0", .pair = "0", .nrep = "2", .ot_rows = "32", .ot_f16 = "1" },
                .{ .label = "slot_bf16_pair2_ot32f16_tx0", .slot_f32 = "0", .direct = "0", .pair = "2", .nrep = "1", .ot_rows = "32", .ot_f16 = "1", .tilex = "0" },
            };
            std.debug.print("=== W13 S2 Prefill S=17724 (40L equiv) ===\n", .{});
            for (b_arms) |ba| {
                setSlotArm(ba);
                {
                    var w0 = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(aq_q.q, dn_q8, act_s_c, dn_s8, rt_b.tiles, rt_b.count, rt_b.order, sc_b, sh_b, gt_b, tp_b, rt_b.max_tiles, k_dim, inter, m_b, topk, .bfloat16, 64, s);
                    defer own.drop(&w0);
                    try evalSync(w0);
                }
                var best_ms: f64 = 1e9;
                for (0..4) |_| {
                    const t0 = nowNs();
                    var y_b = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(aq_q.q, dn_q8, act_s_c, dn_s8, rt_b.tiles, rt_b.count, rt_b.order, sc_b, sh_b, gt_b, tp_b, rt_b.max_tiles, k_dim, inter, m_b, topk, .bfloat16, 64, s);
                    defer own.drop(&y_b);
                    try evalSync(y_b);
                    const dt = @as(f64, @floatFromInt(nowNs() - t0)) / 1_000_000.0;
                    if (dt < best_ms) best_ms = dt;
                }
                std.debug.print("  [S=17724 {s:21}] 1L={d:.3}ms | 40L={d:.1}ms\n", .{ ba.label, best_ms, best_ms * 40.0 });
            }
        }
    }

    std.debug.print("gpu-q4h8: Wave 13 parity & bench -> ok\n", .{});
}

test "gpu-q4h8: w14b_wy_v6 parity repeat and bench" {
    if (mlx.noGpuBackend() or !tnx.nax()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;
    const do_bench = (std.c.getenv("QWEN4_ROOFLINE") != null);
    const EnvWrap = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const envs = [_][*:0]const u8{
        "TNX_GDN_PAR",
        "TNX_GDN_SERIAL_DV",
        "TNX_GDN_WY_FAST",
        "TNX_GDN_WY_PREP_NAX",
        "MLX_SERVE_QWEN4_GDN_WY_TAIL",
        "TNX_GDN_WY_V3",
        "TNX_GDN_WY_V4",
        "TNX_GDN_WY_V5",
        "TNX_GDN_WY_V6",
    };
    var prev: [envs.len]?[*:0]const u8 = undefined;
    for (envs, 0..) |nm, idx| prev[idx] = std.c.getenv(nm);
    defer {
        for (envs, 0..) |nm, idx| {
            if (prev[idx]) |v| _ = EnvWrap.setenv(nm, v, 1) else _ = EnvWrap.unsetenv(nm);
        }
    }
    const setArm = struct {
        fn call(v6: [:0]const u8) void {
            _ = EnvWrap.setenv("TNX_GDN_PAR", "0", 1);
            _ = EnvWrap.setenv("TNX_GDN_SERIAL_DV", "8", 1);
            _ = EnvWrap.setenv("TNX_GDN_WY_FAST", "1", 1);
            _ = EnvWrap.setenv("TNX_GDN_WY_PREP_NAX", "1", 1);
            _ = EnvWrap.setenv("MLX_SERVE_QWEN4_GDN_WY_TAIL", "1", 1);
            _ = EnvWrap.setenv("TNX_GDN_WY_V3", "0", 1);
            _ = EnvWrap.setenv("TNX_GDN_WY_V4", "0", 1);
            _ = EnvWrap.setenv("TNX_GDN_WY_V5", "0", 1);
            _ = EnvWrap.setenv("TNX_GDN_WY_V6", v6, 1);
        }
    }.call;

    const hk: c_int = 16;
    const hv: c_int = 32;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const conv_dim: c_int = (2 * hk + hv) * dk;
    const value_dim: c_int = hv * dv;
    const qkv_stride: c_int = conv_dim + value_dim;
    const ab_stride: c_int = 2 * hv;
    const seq_cases = [_]c_int{ 1340, 17724 };

    var cw = try makeRandBf16(14101, &[_]c_int{ conv_dim, 4, 1 }, 0.15, s);
    defer own.drop(&cw);
    const al_buf = try alloc.alloc(f32, @intCast(hv));
    defer alloc.free(al_buf);
    for (al_buf, 0..) |*v, i| v.* = -0.8 - 0.05 * @as(f32, @floatFromInt(i % 8));
    var a_log = mlx.mlx_array_new_data(al_buf.ptr, &[_]c_int{hv}, 1, .float32);
    defer own.drop(&a_log);
    var dt_bias = try makeRandBf16(14102, &[_]c_int{hv}, 0.2, s);
    defer own.drop(&dt_bias);
    var q_sc = try cmm.scalarOf(1.0 / 128.0, .bfloat16, s);
    defer own.drop(&q_sc);
    var k_sc = try cmm.scalarOf(1.0 / @sqrt(128.0), .bfloat16, s);
    defer own.drop(&k_sc);
    var conv_in = try makeRandBf16(14103, &[_]c_int{ 1, 3, conv_dim }, 0.1, s);
    defer own.drop(&conv_in);
    var ssm_in = try makeRandBf16(14104, &[_]c_int{ 1, hv, dv, dk }, 0.05, s);
    defer own.drop(&ssm_in);
    try evalAll(&[_]mlx.mlx_array{ cw, a_log, dt_bias, q_sc, k_sc, conv_in, ssm_in });

    for (seq_cases) |seq_len| {
        var qkv = try makeRandBf16(@intCast(14200 + seq_len), &[_]c_int{ 1, seq_len, qkv_stride }, 0.15, s);
        defer own.drop(&qkv);
        var ab = try makeRandBf16(@intCast(14300 + seq_len), &[_]c_int{ 1, seq_len, ab_stride }, 0.4, s);
        defer own.drop(&ab);
        try evalAll(&[_]mlx.mlx_array{ qkv, ab });

        const args: tnx.qwen4.gdn_chunk.WyPreworkArgs = .{
            .qkv = qkv,
            .qkv_off = 0,
            .qkv_stride = qkv_stride,
            .a = ab,
            .a_off = 0,
            .a_stride = ab_stride,
            .b = ab,
            .b_off = hv,
            .b_stride = ab_stride,
            .A_log = a_log,
            .dt_bias = dt_bias,
            .conv_state = conv_in,
            .conv_w = cw,
            .q_scale = q_sc,
            .k_scale = k_sc,
            .qk_eps = 1e-6,
            .ssm_in = ssm_in,
            .hk = hk,
            .hv = hv,
            .out_dtype = .bfloat16,
            .has_conv_init = true,
            .has_ssm_init = true,
        };

        setArm("0");
        var base_out = (try tnx.qwen4.gdn_chunk.gdnChunkWyPreworkPrefill(args, s)).?;
        defer base_out.deinit();
        try evalAll(&[_]mlx.mlx_array{ base_out.y, base_out.ssm_state, base_out.conv_state });
        const by_f = try readF32(base_out.y, s);
        defer alloc.free(by_f);
        const bs_f = try readF32(base_out.ssm_state, s);
        defer alloc.free(bs_f);

        setArm("1");
        var v6_out = (try tnx.qwen4.gdn_chunk.gdnChunkWyPreworkPrefill(args, s)).?;
        defer v6_out.deinit();
        try evalAll(&[_]mlx.mlx_array{ v6_out.y, v6_out.ssm_state, v6_out.conv_state });
        const vy_f = try readF32(v6_out.y, s);
        defer alloc.free(vy_f);
        const vs_f = try readF32(v6_out.ssm_state, s);
        defer alloc.free(vs_f);

        const cos_y = cosine(by_f, vy_f);
        const cos_s = cosine(bs_f, vs_f);
        if (!(cos_y >= 0.9999 and cos_s >= 0.9999)) {
            std.debug.print("FAIL w14b_wy_v6 S={d} cos_y={d:.7} cos_s={d:.7}\n", .{ seq_len, cos_y, cos_s });
        }
        try testing.expect(cos_y >= 0.9999);
        try testing.expect(cos_s >= 0.9999);

        if (seq_len == 1340) {
            const n_y: usize = @intCast(seq_len * hv * dv);
            const n_s: usize = @intCast(hv * dv * dk);
            const ref_y = try alloc.dupe(u16, (mlx.mlx_array_data_bfloat16(v6_out.y) orelse return error.Unreadable)[0..n_y]);
            defer alloc.free(ref_y);
            const ref_s = try alloc.dupe(u16, (mlx.mlx_array_data_bfloat16(v6_out.ssm_state) orelse return error.Unreadable)[0..n_s]);
            defer alloc.free(ref_s);
            for (0..8) |_| {
                var r_out = (try tnx.qwen4.gdn_chunk.gdnChunkWyPreworkPrefill(args, s)).?;
                defer r_out.deinit();
                try evalAll(&[_]mlx.mlx_array{ r_out.y, r_out.ssm_state });
                try testing.expectEqualSlices(u16, ref_y, (mlx.mlx_array_data_bfloat16(r_out.y) orelse return error.Unreadable)[0..n_y]);
                try testing.expectEqualSlices(u16, ref_s, (mlx.mlx_array_data_bfloat16(r_out.ssm_state) orelse return error.Unreadable)[0..n_s]);
            }
        }
        std.debug.print("  [w14b_wy_v6 S={d}] parity=(cos_y:{d:.7}, cos_s:{d:.7}) repeat=yes\n", .{ seq_len, cos_y, cos_s });

        if (do_bench) {
            const labels = [_][:0]const u8{ "0", "1" };
            const names = [_][]const u8{ "wy_fast_dv8", "wy_v6_dv8" };
            for (labels, names) |lbl, nm| {
                setArm(lbl);
                {
                    var w0 = (try tnx.qwen4.gdn_chunk.gdnChunkWyPreworkPrefill(args, s)).?;
                    defer w0.deinit();
                    try evalAll(&[_]mlx.mlx_array{ w0.y, w0.ssm_state, w0.conv_state });
                }
                var best_ms: f64 = 1e9;
                for (0..4) |_| {
                    const t0 = nowNs();
                    var wb = (try tnx.qwen4.gdn_chunk.gdnChunkWyPreworkPrefill(args, s)).?;
                    defer wb.deinit();
                    try evalAll(&[_]mlx.mlx_array{ wb.y, wb.ssm_state, wb.conv_state });
                    const dt = @as(f64, @floatFromInt(nowNs() - t0)) / 1_000_000.0;
                    if (dt < best_ms) best_ms = dt;
                }
                std.debug.print("  [w14b_wy_v6 bench S={d} {s:12}] 1L={d:.3}ms | 30L={d:.2}ms\n", .{ seq_len, nm, best_ms, best_ms * 30.0 });
            }
        }
    }
}

test "gpu-q4h8: w14b_qsa_k32 parity repeat and bench" {
    if (mlx.noGpuBackend() or !tnx.nax()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;
    const do_bench = (std.c.getenv("QWEN4_ROOFLINE") != null);
    const ratio: c_int = 4;
    const topk: c_int = 512;

    const Case = struct { rows: c_int, nb: c_int, off: c_int };
    const cases = [_]Case{
        .{ .rows = 257, .nb = 64, .off = 0 },
        .{ .rows = 2060, .nb = 515, .off = 0 },
        .{ .rows = 4096, .nb = 1024, .off = 0 },
        .{ .rows = 17724, .nb = 4431, .off = 0 },
    };

    for (cases) |cs_cfg| {
        var q_idx = try makeRandBf16(@intCast(14400 + cs_cfg.rows), &[_]c_int{ 1, 4, cs_cfg.rows, 128 }, 0.25, s);
        defer own.drop(&q_idx);
        var pooled = try makeRandBf16(@intCast(14500 + cs_cfg.nb), &[_]c_int{ 1, cs_cfg.nb, 128 }, 0.25, s);
        defer own.drop(&pooled);
        try evalAll(&[_]mlx.mlx_array{ q_idx, pooled });

        var sc_ref = try tnx.qsa.qsaScoreFusedI8Causal(q_idx, pooled, cs_cfg.off, ratio, .float16, s);
        defer own.drop(&sc_ref);
        var bl_ref = try tnx.qsa.qsaSelectTopBlocks(sc_ref, cs_cfg.off, cs_cfg.rows, cs_cfg.nb, ratio, topk, s);
        defer own.drop(&bl_ref);
        var bl_k32 = try tnx.qsa.qsaScoreSelectFusedI8(q_idx, pooled, cs_cfg.off, ratio, topk, s);
        defer own.drop(&bl_k32);
        try evalAll(&[_]mlx.mlx_array{ bl_ref, bl_k32 });

        const kb = @min(cs_cfg.nb, topk);
        const n_ids: usize = @intCast(cs_cfg.rows * kb);
        const ref_ptr = (mlx.mlx_array_data_int32(bl_ref) orelse return error.Unreadable)[0..n_ids];
        const k32_ptr = (mlx.mlx_array_data_int32(bl_k32) orelse return error.Unreadable)[0..n_ids];
        var mismatches: usize = 0;
        for (ref_ptr, k32_ptr, 0..) |rv, kv, idx| {
            if (rv != kv) {
                if (mismatches < 8) {
                    const row = idx / @as(usize, @intCast(kb));
                    const col = idx % @as(usize, @intCast(kb));
                    std.debug.print("    mismatch S={d} nb={d} row={d} k={d}: ref={d} k32={d}\n", .{ cs_cfg.rows, cs_cfg.nb, row, col, rv, kv });
                }
                mismatches += 1;
            }
        }
        try testing.expectEqual(@as(usize, 0), mismatches);

        if (cs_cfg.rows == 4096) {
            const ref_rep = try alloc.dupe(i32, k32_ptr);
            defer alloc.free(ref_rep);
            for (0..8) |_| {
                var bl_r = try tnx.qsa.qsaScoreSelectFusedI8(q_idx, pooled, cs_cfg.off, ratio, topk, s);
                defer own.drop(&bl_r);
                try evalSync(bl_r);
                try testing.expectEqualSlices(i32, ref_rep, (mlx.mlx_array_data_int32(bl_r) orelse return error.Unreadable)[0..n_ids]);
            }
        }
    std.debug.print("  [w14b_qsa_k32 S={d} nb={d} kb={d}] mismatches=0/{d} repeat=yes\n", .{ cs_cfg.rows, cs_cfg.nb, kb, n_ids });

        if (do_bench and cs_cfg.rows == 17724) {
            {
                var sc_w = try tnx.qsa.qsaScoreFusedI8Causal(q_idx, pooled, cs_cfg.off, ratio, .float16, s);
                defer own.drop(&sc_w);
                var bl_w = try tnx.qsa.qsaSelectTopBlocks(sc_w, cs_cfg.off, cs_cfg.rows, cs_cfg.nb, ratio, topk, s);
                defer own.drop(&bl_w);
                try evalSync(bl_w);
            }
            var best_unfused: f64 = 1e9;
            for (0..4) |_| {
                const t0 = nowNs();
                var sc_b = try tnx.qsa.qsaScoreFusedI8Causal(q_idx, pooled, cs_cfg.off, ratio, .float16, s);
                defer own.drop(&sc_b);
                var bl_b = try tnx.qsa.qsaSelectTopBlocks(sc_b, cs_cfg.off, cs_cfg.rows, cs_cfg.nb, ratio, topk, s);
                defer own.drop(&bl_b);
                try evalSync(bl_b);
                const dt = @as(f64, @floatFromInt(nowNs() - t0)) / 1_000_000.0;
                if (dt < best_unfused) best_unfused = dt;
            }
            {
                var fw = try tnx.qsa.qsaScoreSelectFusedI8(q_idx, pooled, cs_cfg.off, ratio, topk, s);
                defer own.drop(&fw);
                try evalSync(fw);
            }
            var best_fused: f64 = 1e9;
            for (0..4) |_| {
                const t0 = nowNs();
                var fb = try tnx.qsa.qsaScoreSelectFusedI8(q_idx, pooled, cs_cfg.off, ratio, topk, s);
                defer own.drop(&fb);
                try evalSync(fb);
                const dt = @as(f64, @floatFromInt(nowNs() - t0)) / 1_000_000.0;
                if (dt < best_fused) best_fused = dt;
            }
            std.debug.print("  [w14b_qsa_k32 bench S=17724 nb=4431] unfused_k12_k2: 1L={d:.3}ms (10L={d:.2}ms) | k32_fused: 1L={d:.3}ms (10L={d:.2}ms)\n", .{
                best_unfused, best_unfused * 10.0, best_fused, best_fused * 10.0,
            });
        }
    }
}

test "gpu-q4h8: w14b_det_i32 parity repeat and bench" {
    if (mlx.noGpuBackend() or !tnx.nax()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;
    const do_bench = (std.c.getenv("QWEN4_ROOFLINE") != null);
    const EnvWrap = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const s2_envs = [_][*:0]const u8{
        "TNX_MOE_S2_DET_I32",
        "TNX_MOE_S2_SLOT_SCATTER",
        "TNX_MOE_S2_SLOT_F32",
        "TNX_MOE_S2_NO_ATOMIC",
        "TNX_MOE_S2_SORTED",
        "TNX_MOE_S2_BM",
        "TNX_MOE_S2_BM_MIN_PAIRS",
        "TNX_MOE_S2_BN",
        "TNX_MOE_S2_NSG",
        "TNX_MOE_S2_DIRECT",
        "TNX_MOE_S2_PAIR",
        "TNX_MOE_S2_NREP",
        "TNX_MOE_S2_TILEX",
        "TNX_MOE_S2_OT_ROWS",
        "TNX_MOE_S2_OT_F16",
        "TNX_MOE_EXPERT_PERSIST",
    };
    var prev: [s2_envs.len]?[*:0]const u8 = undefined;
    for (s2_envs, 0..) |nm, idx| prev[idx] = std.c.getenv(nm);
    defer {
        for (s2_envs, 0..) |nm, idx| {
            if (prev[idx]) |v| _ = EnvWrap.setenv(nm, v, 1) else _ = EnvWrap.unsetenv(nm);
        }
    }
    const Arm = struct {
        label: []const u8,
        det_i32: [:0]const u8 = "1",
        slot_sc: [:0]const u8 = "0",
        no_atom: [:0]const u8 = "0",
        sorted: [:0]const u8 = "0",
        bn: [:0]const u8 = "128",
        nsg: [:0]const u8 = "8",
        direct: [:0]const u8 = "0",
        pair: [:0]const u8 = "0",
        nrep: [:0]const u8 = "1",
        tilex: [:0]const u8 = "1",
        ot_rows: [:0]const u8 = "16",
        ot_f16: [:0]const u8 = "0",
    };
    const setArm = struct {
        fn call(c: Arm) void {
            _ = EnvWrap.setenv("TNX_MOE_S2_DET_I32", c.det_i32, 1);
            _ = EnvWrap.setenv("TNX_MOE_S2_SLOT_SCATTER", c.slot_sc, 1);
            _ = EnvWrap.setenv("TNX_MOE_S2_SLOT_F32", "1", 1);
            _ = EnvWrap.setenv("TNX_MOE_S2_NO_ATOMIC", c.no_atom, 1);
            _ = EnvWrap.setenv("TNX_MOE_S2_SORTED", c.sorted, 1);
            _ = EnvWrap.setenv("TNX_MOE_S2_BM", "64", 1);
            _ = EnvWrap.setenv("TNX_MOE_S2_BM_MIN_PAIRS", "0", 1);
            _ = EnvWrap.setenv("TNX_MOE_S2_BN", c.bn, 1);
            _ = EnvWrap.setenv("TNX_MOE_S2_NSG", c.nsg, 1);
            _ = EnvWrap.setenv("TNX_MOE_S2_DIRECT", c.direct, 1);
            _ = EnvWrap.setenv("TNX_MOE_S2_PAIR", c.pair, 1);
            _ = EnvWrap.setenv("TNX_MOE_S2_NREP", c.nrep, 1);
            _ = EnvWrap.setenv("TNX_MOE_S2_TILEX", c.tilex, 1);
            _ = EnvWrap.setenv("TNX_MOE_S2_OT_ROWS", c.ot_rows, 1);
            _ = EnvWrap.setenv("TNX_MOE_S2_OT_F16", c.ot_f16, 1);
            _ = EnvWrap.setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
        }
    }.call;

    const m_p: c_int = 1340;
    const e_m: c_int = 64;
    const topk: c_int = 8;
    const inter: c_int = 512;
    const k_dim: c_int = 2048;
    const tp = m_p * topk;
    const ig = @divExact(inter, 256);

    var prng = std.Random.DefaultPrng.init(0x14B64);
    const rnd = prng.random();
    const act_qb = try alloc.alloc(i8, @intCast(tp * inter));
    defer alloc.free(act_qb);
    for (act_qb) |*v| v.* = rnd.intRangeAtMost(i8, -96, 96);
    const act_sb = try alloc.alloc(f32, @intCast(ig * tp));
    defer alloc.free(act_sb);
    for (act_sb) |*v| v.* = 0.008 + 0.004 * rnd.float(f32);
    const dn_qb = try alloc.alloc(i8, @intCast(e_m * k_dim * inter));
    defer alloc.free(dn_qb);
    for (dn_qb) |*v| v.* = rnd.intRangeAtMost(i8, -96, 96);
    const dn_sb = try alloc.alloc(f32, @intCast(e_m * k_dim * ig));
    defer alloc.free(dn_sb);
    for (dn_sb) |*v| v.* = 0.003 + 0.002 * rnd.float(f32);
    const ib = try alloc.alloc(u32, @intCast(tp));
    defer alloc.free(ib);
    for (0..@intCast(tp)) |i| ib[i] = rnd.uintLessThan(u32, @intCast(e_m));

    var act_q = mlx.mlx_array_new_data(act_qb.ptr, &[_]c_int{ tp, inter }, 2, .int8);
    defer own.drop(&act_q);
    var act_s = mlx.mlx_array_new_data(act_sb.ptr, &[_]c_int{ ig, tp }, 2, .float32);
    defer own.drop(&act_s);
    var dn_q = mlx.mlx_array_new_data(dn_qb.ptr, &[_]c_int{ e_m, k_dim, inter }, 3, .int8);
    defer own.drop(&dn_q);
    var dn_s = mlx.mlx_array_new_data(dn_sb.ptr, &[_]c_int{ e_m, k_dim, ig }, 3, .float32);
    defer own.drop(&dn_s);
    var iarr = mlx.mlx_array_new_data(ib.ptr, &[_]c_int{tp}, 1, .uint32);
    defer own.drop(&iarr);
    var sc_a = try makeRandBf16(14601, &[_]c_int{ m_p, topk }, 0.25, s);
    defer own.drop(&sc_a);
    var sh_a = try makeRandBf16(14602, &[_]c_int{ m_p, k_dim }, 0.3, s);
    defer own.drop(&sh_a);
    var gt_a = try makeRandBf16(14603, &[_]c_int{m_p}, 1.0, s);
    defer own.drop(&gt_a);
    var rt = try tnx.hint8_moe_fused.moeRouteTilesB256Bm(iarr, tp, e_m, topk, 64, s);
    defer rt.deinit();
    try evalAll(&[_]mlx.mlx_array{ act_q, act_s, dn_q, dn_s, iarr, sc_a, sh_a, gt_a, rt.tiles, rt.count, rt.order });

    setArm(.{ .label = "slot_f32_ref", .det_i32 = "0", .slot_sc = "1", .pair = "1" });
    var ref_p = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256Bm(act_q, dn_q, act_s, dn_s, rt.tiles, rt.count, rt.order, sc_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .float32, 64, s);
    defer own.drop(&ref_p);
    var ref_s = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(act_q, dn_q, act_s, dn_s, rt.tiles, rt.count, rt.order, sc_a, sh_a, gt_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
    defer own.drop(&ref_s);
    try evalAll(&[_]mlx.mlx_array{ ref_p, ref_s });
    const ref_pf = try readF32(ref_p, s);
    defer alloc.free(ref_pf);
    const ref_sf = try readF32(ref_s, s);
    defer alloc.free(ref_sf);

    const arms = [_]Arm{
        .{ .label = "det_i32_s1_ot16_n1", .det_i32 = "1", .nrep = "1", .ot_rows = "16" },
        .{ .label = "det_i32_s1_ot16_n4", .det_i32 = "1", .nrep = "4", .ot_rows = "16" },
        .{ .label = "det_i32_s1_direct", .det_i32 = "1", .direct = "1", .nrep = "4", .ot_rows = "16" },
        .{ .label = "det_i32_s1_pair2", .det_i32 = "1", .pair = "2", .nrep = "1", .tilex = "0", .ot_rows = "16" },
        .{ .label = "det_i32_s1_bn64", .det_i32 = "1", .bn = "64", .nsg = "4", .nrep = "1", .ot_rows = "16" },
        .{ .label = "det_i32_d2_ot16_n1", .det_i32 = "2", .nrep = "1", .ot_rows = "16" },
        .{ .label = "det_i32_d2_ot16_n4", .det_i32 = "2", .nrep = "4", .ot_rows = "16" },
        .{ .label = "det_i32_d2_direct", .det_i32 = "2", .direct = "1", .nrep = "4", .ot_rows = "16" },
        .{ .label = "det_i32_d2_pair2", .det_i32 = "2", .pair = "2", .nrep = "1", .tilex = "0", .ot_rows = "16" },
        .{ .label = "det_i32_d2_bn64", .det_i32 = "2", .bn = "64", .nsg = "4", .nrep = "1", .ot_rows = "16" },
    };
    const n_elems: usize = @intCast(m_p * k_dim);
    for (arms) |a| {
        setArm(a);
        var gp = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256Bm(act_q, dn_q, act_s, dn_s, rt.tiles, rt.count, rt.order, sc_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .float32, 64, s);
        defer own.drop(&gp);
        var gs = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(act_q, dn_q, act_s, dn_s, rt.tiles, rt.count, rt.order, sc_a, sh_a, gt_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
        defer own.drop(&gs);
        try evalAll(&[_]mlx.mlx_array{ gp, gs });
        const gpf = try readF32(gp, s);
        defer alloc.free(gpf);
        const gsf = try readF32(gs, s);
        defer alloc.free(gsf);
        const cp = cosine(ref_pf, gpf);
        const cs = cosine(ref_sf, gsf);
        if (!(cp > 0.999999 and cs > 0.999999)) {
            std.debug.print("FAIL {s}: cos_p={d:.7} cos_s={d:.7}\n", .{ a.label, cp, cs });
        }
        try testing.expect(cp > 0.999999);
        try testing.expect(cs > 0.999999);

        const r0 = try alloc.dupe(u16, (mlx.mlx_array_data_bfloat16(gs) orelse return error.Unreadable)[0..n_elems]);
        defer alloc.free(r0);
        for (0..16) |_| {
            var gri = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(act_q, dn_q, act_s, dn_s, rt.tiles, rt.count, rt.order, sc_a, sh_a, gt_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
            defer own.drop(&gri);
            try evalSync(gri);
            try testing.expectEqualSlices(u16, r0, (mlx.mlx_array_data_bfloat16(gri) orelse return error.Unreadable)[0..n_elems]);
        }
        std.debug.print("  [w14b_det_i32 {s:19} M={d}] parity=(p:{d:.7}, s:{d:.7}) 16-rep_bit_identical=yes\n", .{ a.label, m_p, cp, cs });
    }

    // Explicit outlier test for det_i32=2 (scales 1500x so values exceed +-500, forcing Y_OVF=1 and Y_HI active)
    {
        const dn_sb_hi = try alloc.alloc(f32, dn_sb.len);
        defer alloc.free(dn_sb_hi);
        for (dn_sb, 0..) |v, i| dn_sb_hi[i] = v * 1500.0;
        var dn_s_hi = mlx.mlx_array_new_data(dn_sb_hi.ptr, &[_]c_int{ e_m, k_dim, ig }, 3, .float32);
        defer own.drop(&dn_s_hi);
        try evalSync(dn_s_hi);

        setArm(.{ .label = "slot_f32_ref_hi", .det_i32 = "0", .slot_sc = "1", .pair = "1" });
        var ref_hp = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256Bm(act_q, dn_q, act_s, dn_s_hi, rt.tiles, rt.count, rt.order, sc_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .float32, 64, s);
        defer own.drop(&ref_hp);
        var ref_hs = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(act_q, dn_q, act_s, dn_s_hi, rt.tiles, rt.count, rt.order, sc_a, sh_a, gt_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
        defer own.drop(&ref_hs);
        try evalAll(&[_]mlx.mlx_array{ ref_hp, ref_hs });
        const ref_hpf = try readF32(ref_hp, s);
        defer alloc.free(ref_hpf);
        const ref_hsf = try readF32(ref_hs, s);
        defer alloc.free(ref_hsf);

        setArm(.{ .label = "det_i32_d2_outlier", .det_i32 = "2", .nrep = "1", .ot_rows = "16" });
        var gp_h = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256Bm(act_q, dn_q, act_s, dn_s_hi, rt.tiles, rt.count, rt.order, sc_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .float32, 64, s);
        defer own.drop(&gp_h);
        var gs_h = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(act_q, dn_q, act_s, dn_s_hi, rt.tiles, rt.count, rt.order, sc_a, sh_a, gt_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
        defer own.drop(&gs_h);
        try evalAll(&[_]mlx.mlx_array{ gp_h, gs_h });
        const gpf_h = try readF32(gp_h, s);
        defer alloc.free(gpf_h);
        const gsf_h = try readF32(gs_h, s);
        defer alloc.free(gsf_h);
        var max_ref: f32 = 0.0;
        for (ref_hpf) |v| max_ref = @max(max_ref, @abs(v));
        const cp_h = cosine(ref_hpf, gpf_h);
        const cs_h = cosine(ref_hsf, gsf_h);
        try testing.expect(max_ref > 500.0);
        try testing.expect(cp_h > 0.999999);
        try testing.expect(cs_h > 0.999999);

        const r0_h = try alloc.dupe(u16, (mlx.mlx_array_data_bfloat16(gs_h) orelse return error.Unreadable)[0..n_elems]);
        defer alloc.free(r0_h);
        for (0..16) |_| {
            var gri_h = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(act_q, dn_q, act_s, dn_s_hi, rt.tiles, rt.count, rt.order, sc_a, sh_a, gt_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
            defer own.drop(&gri_h);
            try evalSync(gri_h);
            try testing.expectEqualSlices(u16, r0_h, (mlx.mlx_array_data_bfloat16(gri_h) orelse return error.Unreadable)[0..n_elems]);
        }
        std.debug.print("  [w14b_det_i32 det_i32_d2_outlier max={d:.1}] parity=(p:{d:.7}, s:{d:.7}) 16-rep_bit_identical=yes\n", .{ max_ref, cp_h, cs_h });
    }

    if (do_bench) {
        const mb: c_int = 17724;
        const eb: c_int = 256;
        const tpb: c_int = mb * topk;
        var aq_b = try makeRandBf16(14701, &[_]c_int{ tpb, inter }, 0.25, s);
        defer own.drop(&aq_b);
        var aq_q = try tnx.quantizeI8(aq_b, tnx.hint8Format(inter).?, .w, s);
        defer aq_q.deinit();
        var ast = mlx.mlx_array_new();
        defer own.drop(&ast);
        try mlx.check(mlx.mlx_transpose(&ast, aq_q.s, s));
        var asc = mlx.mlx_array_new();
        defer own.drop(&asc);
        try mlx.check(mlx.mlx_contiguous(&asc, ast, false, s));
        const dn_qb2 = try alloc.alloc(i8, @intCast(eb * k_dim * inter));
        defer alloc.free(dn_qb2);
        for (dn_qb2, 0..) |*v, i| v.* = dn_qb[i % dn_qb.len];
        const dn_sb2 = try alloc.alloc(f32, @intCast(eb * k_dim * ig));
        defer alloc.free(dn_sb2);
        for (dn_sb2, 0..) |*v, i| v.* = dn_sb[i % dn_sb.len];
        const ib2 = try alloc.alloc(u32, @intCast(tpb));
        defer alloc.free(ib2);
        for (0..@intCast(tpb)) |i| ib2[i] = rnd.uintLessThan(u32, @intCast(eb));
        var dn_q8 = mlx.mlx_array_new_data(dn_qb2.ptr, &[_]c_int{ eb, k_dim, inter }, 3, .int8);
        defer own.drop(&dn_q8);
        var dn_s8 = mlx.mlx_array_new_data(dn_sb2.ptr, &[_]c_int{ eb, k_dim, ig }, 3, .float32);
        defer own.drop(&dn_s8);
        var ia2 = mlx.mlx_array_new_data(ib2.ptr, &[_]c_int{tpb}, 1, .uint32);
        defer own.drop(&ia2);
        var sc_b = try makeRandBf16(14702, &[_]c_int{ mb, topk }, 0.25, s);
        defer own.drop(&sc_b);
        var sh_b = try makeRandBf16(14703, &[_]c_int{ mb, k_dim }, 0.3, s);
        defer own.drop(&sh_b);
        var gt_b = try makeRandBf16(14704, &[_]c_int{mb}, 1.0, s);
        defer own.drop(&gt_b);
        var rt2 = try tnx.hint8_moe_fused.moeRouteTilesB256Bm(ia2, tpb, eb, topk, 64, s);
        defer rt2.deinit();
        try evalAll(&[_]mlx.mlx_array{ aq_q.q, asc, dn_q8, dn_s8, ia2, sc_b, sh_b, gt_b, rt2.tiles, rt2.count, rt2.order });

        const barms = [_]Arm{
            .{ .label = "atomic_f32", .det_i32 = "0", .slot_sc = "0", .no_atom = "0", .sorted = "0", .pair = "1" },
            .{ .label = "slot_f32_ot16_n4", .det_i32 = "0", .slot_sc = "1", .pair = "0", .nrep = "4", .ot_rows = "16" },
            .{ .label = "det_i32_s1_ot16_n1", .det_i32 = "1", .nrep = "1", .ot_rows = "16" },
            .{ .label = "det_i32_s1_ot16_n4", .det_i32 = "1", .nrep = "4", .ot_rows = "16" },
            .{ .label = "det_i32_s1_direct_n4", .det_i32 = "1", .direct = "1", .nrep = "4", .ot_rows = "16" },
            .{ .label = "det_i32_s1_pair2_tx0", .det_i32 = "1", .pair = "2", .nrep = "1", .tilex = "0", .ot_rows = "16" },
            .{ .label = "det_i32_s1_bn64_nsg4", .det_i32 = "1", .bn = "64", .nsg = "4", .nrep = "1", .ot_rows = "16" },
            .{ .label = "det_i32_d2_ot16_n1", .det_i32 = "2", .nrep = "1", .ot_rows = "16" },
            .{ .label = "det_i32_d2_ot16_n4", .det_i32 = "2", .nrep = "4", .ot_rows = "16" },
            .{ .label = "det_i32_d2_direct_n4", .det_i32 = "2", .direct = "1", .nrep = "4", .ot_rows = "16" },
            .{ .label = "det_i32_d2_pair2_tx0", .det_i32 = "2", .pair = "2", .nrep = "1", .tilex = "0", .ot_rows = "16" },
            .{ .label = "det_i32_d2_bn64_nsg4", .det_i32 = "2", .bn = "64", .nsg = "4", .nrep = "1", .ot_rows = "16" },
        };
        std.debug.print("=== W14C S2 Prefill S=17724 DET_I32 vs SLOT_F32 vs ATOMIC_F32 (40L equiv) ===\n", .{});
        for (barms) |ba| {
            setArm(ba);
            {
                var w0 = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(aq_q.q, dn_q8, asc, dn_s8, rt2.tiles, rt2.count, rt2.order, sc_b, sh_b, gt_b, tpb, rt2.max_tiles, k_dim, inter, mb, topk, .bfloat16, 64, s);
                defer own.drop(&w0);
                try evalSync(w0);
            }
            var best_ms: f64 = 1e9;
            for (0..4) |_| {
                const t0 = nowNs();
                var yb = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(aq_q.q, dn_q8, asc, dn_s8, rt2.tiles, rt2.count, rt2.order, sc_b, sh_b, gt_b, tpb, rt2.max_tiles, k_dim, inter, mb, topk, .bfloat16, 64, s);
                defer own.drop(&yb);
                try evalSync(yb);
                const dt = @as(f64, @floatFromInt(nowNs() - t0)) / 1_000_000.0;
                if (dt < best_ms) best_ms = dt;
            }
            std.debug.print("  [S=17724 {s:20}] 1L={d:.3}ms | 40L={d:.1}ms\n", .{ ba.label, best_ms, best_ms * 40.0 });
        }
    }
}

test "gpu-q4h8: w15a_hc_decode parity repeat and bench" {
    if (mlx.noGpuBackend() or !tnx.nax()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;
    const EnvWrap = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const hc_envs = [_][*:0]const u8{
        "TNX_HC_DEC_V2",
        "TNX_HC_FULL_BM",
        "TNX_HC_L1_V3",
        "TNX_HC_L1_NTG",
        "TNX_HC_L2_NTG",
        "TNX_HC_L1_KSPLIT",
        "TNX_HC_L1_ROWS_SG",
        "TNX_HC_L1_NSG",
        "TNX_HC_L2_COL_SG",
        "TNX_HC_L2_NSG",
    };
    var prev_envs: [hc_envs.len]?[*:0]const u8 = undefined;
    for (hc_envs, 0..) |nm, idx| prev_envs[idx] = std.c.getenv(nm);
    defer {
        for (hc_envs, 0..) |nm, idx| {
            if (prev_envs[idx]) |v| _ = EnvWrap.setenv(nm, v, 1) else _ = EnvWrap.unsetenv(nm);
        }
        tnx.qwen4.hc.reloadHcEnv();
    }
    for (hc_envs) |nm| _ = EnvWrap.unsetenv(nm);
    _ = EnvWrap.setenv("TNX_HC_DEC_V2", "1", 1);
    tnx.qwen4.hc.reloadHcEnv();

    const hc_cnt: c_int = 4;
    const hidden: c_int = 2048;
    const low: c_int = 256;
    const eps: f32 = 1e-6;

    var norm_w = try makeRandBf16(15101, &[_]c_int{ hc_cnt, hidden }, 0.8, s);
    defer own.drop(&norm_w);
    var inj_w = try makeRandBf16(15102, &[_]c_int{ hc_cnt, hc_cnt * hidden }, 0.12, s);
    defer own.drop(&inj_w);
    const dn_lw = try makeHint8Linear(15103, low, hc_cnt * hidden, s);
    var prng = std.Random.DefaultPrng.init(15104);
    const rnd = prng.random();
    const up_q_buf = try alloc.alloc(i8, @intCast(hc_cnt * hidden * low));
    defer alloc.free(up_q_buf);
    for (up_q_buf) |*v| v.* = rnd.intRangeAtMost(i8, -120, 120);
    var up_q = mlx.mlx_array_new_data(up_q_buf.ptr, &[_]c_int{ hc_cnt * hidden, low }, 2, .int8);
    defer own.drop(&up_q);
    const up_s_buf = try alloc.alloc(f32, @intCast(hc_cnt * hidden));
    defer alloc.free(up_s_buf);
    for (up_s_buf) |*v| v.* = rnd.float(f32) * 0.01 + 0.002;
    var up_s = mlx.mlx_array_new_data(up_s_buf.ptr, &[_]c_int{hc_cnt * hidden}, 1, .float32);
    defer own.drop(&up_s);

    var hw = hc.HcWeights{
        .norm_w = norm_w,
        .down = dn_lw,
        .up = .{ .hint8 = .{
            .q = own.take(&up_q).unwrap(),
            .s = own.take(&up_s).unwrap(),
            .rows = hc_cnt * hidden,
            .cols = low,
            .fmt = .{ .scale = .row },
        } },
        .inject = null,
    };
    defer {
        var dn_mut = hw.down;
        dn_mut.deinit();
        own.drop(&hw.up.hint8.q);
        own.drop(&hw.up.hint8.s);
        own.drop(&hw.up_jhs_q);
        own.drop(&hw.up_jhs_s);
    }
    try hc.prepareUpJhs(&hw, hc_cnt, hidden, s);

    // 1) Parity + 8-repeat bit-identity across M = 1, 2, 4, 7, 8
    for ([_]c_int{ 1, 2, 4, 7, 8 }) |m_val| {
        var h_in = try makeRandBf16(15200 + @as(u64, @intCast(m_val)), &[_]c_int{ 1, m_val, hc_cnt * hidden }, 0.25, s);
        defer own.drop(&h_in);
        var pout = try makeRandBf16(15300 + @as(u64, @intCast(m_val)), &[_]c_int{ 1, m_val, hidden }, 0.25, s);
        defer own.drop(&pout);
        var pinj = try makeRandBf16(15400 + @as(u64, @intCast(m_val)), &[_]c_int{ 1, m_val, hc_cnt, 1 }, 0.2, s);
        defer own.drop(&pinj);

        _ = EnvWrap.unsetenv("TNX_HC_FULL_BM");
        _ = EnvWrap.unsetenv("TNX_HC_L1_V3");
        _ = EnvWrap.unsetenv("TNX_HC_L1_NTG");
        _ = EnvWrap.unsetenv("TNX_HC_L2_NTG");
        tnx.qwen4.hc.reloadHcEnv();

        var ref_nrd = try tnx.qwen4.hc.hcNormRotDown(h_in, norm_w, hw.down.hint8.q, hw.down.hint8.s, inj_w, pout, pinj, hc_cnt, hidden, low, m_val, eps, s);
        defer ref_nrd.deinit();
        var ref_upm = try tnx.qwen4.hc.hcSiluRotUpMix2JhsWithInj(ref_nrd.down_part, hw.up_jhs_q, hw.up_jhs_s, ref_nrd.n4, ref_nrd.inj_part, hc_cnt, hidden, m_val, s);
        defer ref_upm.deinit();

        _ = EnvWrap.setenv("TNX_HC_FULL_BM", "1", 1);
        _ = EnvWrap.setenv("TNX_HC_L1_V3", "1", 1);
        _ = EnvWrap.setenv("TNX_HC_L1_NTG", "80", 1);
        _ = EnvWrap.setenv("TNX_HC_L2_NTG", "160", 1);
        tnx.qwen4.hc.reloadHcEnv();

        var got_nrd = try tnx.qwen4.hc.hcNormRotDown(h_in, norm_w, hw.down.hint8.q, hw.down.hint8.s, inj_w, pout, pinj, hc_cnt, hidden, low, m_val, eps, s);
        defer got_nrd.deinit();
        var got_upm = try tnx.qwen4.hc.hcSiluRotUpMix2JhsWithInj(got_nrd.down_part, hw.up_jhs_q, hw.up_jhs_s, got_nrd.n4, got_nrd.inj_part, hc_cnt, hidden, m_val, s);
        defer got_upm.deinit();

        const ref_hf = try readF32(ref_nrd.h_next, s);
        defer alloc.free(ref_hf);
        const got_hf = try readF32(got_nrd.h_next, s);
        defer alloc.free(got_hf);
        const ref_mf = try readF32(ref_upm.mixed, s);
        defer alloc.free(ref_mf);
        const got_mf = try readF32(got_upm.mixed, s);
        defer alloc.free(got_mf);
        const ref_if = try readF32(ref_upm.inj, s);
        defer alloc.free(ref_if);
        const got_if = try readF32(got_upm.inj, s);
        defer alloc.free(got_if);

        const h_cos = cosine(ref_hf, got_hf);
        const mix_cos = cosine(ref_mf, got_mf);
        const inj_cos = cosine(ref_if, got_if);
        const mix_diff = maxAbsDiff(ref_mf, got_mf);
        try testing.expect(h_cos > 0.9999);
        try testing.expect(mix_cos > 0.9999);
        try testing.expect(inj_cos > 0.9999);
        try testing.expect(mix_diff < 0.05);

        const n_mix_elems: usize = @intCast(m_val * hidden);
        var rep0_c = mlx.mlx_array_new();
        defer own.drop(&rep0_c);
        try mlx.check(mlx.mlx_contiguous(&rep0_c, got_upm.mixed, false, s));
        try evalSync(rep0_c);
        const rep0_ptr = mlx.mlx_array_data_bfloat16(rep0_c) orelse return error.Unreadable;
        const rep0_copy = try alloc.alloc(u16, n_mix_elems);
        defer alloc.free(rep0_copy);
        @memcpy(rep0_copy, rep0_ptr[0..n_mix_elems]);
        for (0..8) |_| {
            var r_nrd = try tnx.qwen4.hc.hcNormRotDown(h_in, norm_w, hw.down.hint8.q, hw.down.hint8.s, inj_w, pout, pinj, hc_cnt, hidden, low, m_val, eps, s);
            defer r_nrd.deinit();
            var r_upm = try tnx.qwen4.hc.hcSiluRotUpMix2JhsWithInj(r_nrd.down_part, hw.up_jhs_q, hw.up_jhs_s, r_nrd.n4, r_nrd.inj_part, hc_cnt, hidden, m_val, s);
            defer r_upm.deinit();
            var ri_c = mlx.mlx_array_new();
            defer own.drop(&ri_c);
            try mlx.check(mlx.mlx_contiguous(&ri_c, r_upm.mixed, false, s));
            try evalSync(ri_c);
            const ri_ptr = mlx.mlx_array_data_bfloat16(ri_c) orelse return error.Unreadable;
            try testing.expectEqualSlices(u16, rep0_copy, ri_ptr[0..n_mix_elems]);
        }
        std.debug.print("  [w15a_hc_decode M={d}] h_cos={d:.7} mix_cos={d:.7} inj_cos={d:.7} max_diff={d:.5} 8-rep_identical=yes\n", .{ m_val, h_cos, mix_cos, inj_cos, mix_diff });
    }

    // 2) 80-site timing benchmark at M = 4, 7, 8: Baseline vs W15A (FULL_BM=1 L1_V3=1 L1_NTG=80 L2_NTG=160)
    const HcArm = struct {
        label: []const u8,
        full_bm: ?[:0]const u8,
        l1_v3: ?[:0]const u8,
        l1_ntg: ?[:0]const u8,
        l2_ntg: ?[:0]const u8,
    };
    const arms = [_]HcArm{
        .{ .label = "base_ctrl", .full_bm = null, .l1_v3 = null, .l1_ntg = null, .l2_ntg = null },
        .{ .label = "w15a_v3_n80_160", .full_bm = "1", .l1_v3 = "1", .l1_ntg = "80", .l2_ntg = "160" },
    };
    std.debug.print("=== W15A HC Decode 80-Site Microbench (M=4, 7, 8) ===\n", .{});
    for ([_]c_int{ 4, 7, 8 }) |m_val| {
        var h_in = try makeRandBf16(15500 + @as(u64, @intCast(m_val)), &[_]c_int{ 1, m_val, hc_cnt * hidden }, 0.25, s);
        defer own.drop(&h_in);
        var pout = try makeRandBf16(15600 + @as(u64, @intCast(m_val)), &[_]c_int{ 1, m_val, hidden }, 0.25, s);
        defer own.drop(&pout);
        var pinj = try makeRandBf16(15700 + @as(u64, @intCast(m_val)), &[_]c_int{ 1, m_val, hc_cnt, 1 }, 0.2, s);
        defer own.drop(&pinj);

        for (arms) |arm| {
            if (arm.full_bm) |v| _ = EnvWrap.setenv("TNX_HC_FULL_BM", v, 1) else _ = EnvWrap.unsetenv("TNX_HC_FULL_BM");
            if (arm.l1_v3) |v| _ = EnvWrap.setenv("TNX_HC_L1_V3", v, 1) else _ = EnvWrap.unsetenv("TNX_HC_L1_V3");
            if (arm.l1_ntg) |v| _ = EnvWrap.setenv("TNX_HC_L1_NTG", v, 1) else _ = EnvWrap.unsetenv("TNX_HC_L1_NTG");
            if (arm.l2_ntg) |v| _ = EnvWrap.setenv("TNX_HC_L2_NTG", v, 1) else _ = EnvWrap.unsetenv("TNX_HC_L2_NTG");
            tnx.qwen4.hc.reloadHcEnv();

            {
                var w_nrd = try tnx.qwen4.hc.hcNormRotDown(h_in, norm_w, hw.down.hint8.q, hw.down.hint8.s, inj_w, pout, pinj, hc_cnt, hidden, low, m_val, eps, s);
                defer w_nrd.deinit();
                var w_upm = try tnx.qwen4.hc.hcSiluRotUpMix2JhsWithInj(w_nrd.down_part, hw.up_jhs_q, hw.up_jhs_s, w_nrd.n4, w_nrd.inj_part, hc_cnt, hidden, m_val, s);
                defer w_upm.deinit();
                try evalAll(&[_]mlx.mlx_array{ w_nrd.h_next, w_upm.mixed, w_upm.inj });
            }

            var best_ms: f64 = 1e9;
            for (0..8) |_| {
                const t0 = nowNs();
                var last_arrs: [3]mlx.mlx_array = undefined;
                var cur_h = h_in;
                var own_cur = false;
                var it: usize = 0;
                while (it < 80) : (it += 1) {
                    var nrd = try tnx.qwen4.hc.hcNormRotDown(cur_h, norm_w, hw.down.hint8.q, hw.down.hint8.s, inj_w, pout, pinj, hc_cnt, hidden, low, m_val, eps, s);
                    if (own_cur) own.drop(&cur_h);
                    cur_h = own.take(&nrd.h_next).unwrap();
                    own_cur = true;
                    defer nrd.deinit();
                    var upm = try tnx.qwen4.hc.hcSiluRotUpMix2JhsWithInj(nrd.down_part, hw.up_jhs_q, hw.up_jhs_s, nrd.n4, nrd.inj_part, hc_cnt, hidden, m_val, s);
                    if (it == 79) {
                        last_arrs = .{ cur_h, upm.mixed, upm.inj };
                        upm.mixed = .{};
                        upm.inj = .{};
                    }
                    upm.deinit();
                }
                try evalAll(&last_arrs);
                for (&last_arrs) |*a| own.drop(a);
                const dt = @as(f64, @floatFromInt(nowNs() - t0)) / 1_000_000.0;
                if (dt < best_ms) best_ms = dt;
            }
            std.debug.print("  [M={d} {s:16}] 80-site={d:.3}ms\n", .{ m_val, arm.label, best_ms });
        }
    }
}

test "gpu-q4h8: w15_det_i32_everywhere parity repeat and bench" {
    if (mlx.noGpuBackend() or !tnx.nax()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;
    const do_bench = (std.c.getenv("QWEN4_ROOFLINE") != null);
    const EnvWrap = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const all_envs = [_][*:0]const u8{
        "TNX_MOE_S2_DET_I32",
        "TNX_MOE_S2_FAST",
        "TNX_MOE_S2_FAST_BM",
        "TNX_MOE_S2_FAST_BM128",
        "TNX_MOE_S2_FAST_BN",
        "TNX_MOE_S2_FAST_NSG",
        "TNX_MOE_S2_FAST_OT_ROWS",
        "TNX_MOE_S2_FAST_TILEX",
        "TNX_MOE_S2_FAST_SC_SMEM",
        "TNX_MOE_S2_SLOT_SCATTER",
        "TNX_MOE_S2_NO_ATOMIC",
        "TNX_MOE_S2_SORTED",
        "TNX_MOE_S2_BM",
        "TNX_MOE_S2_BN",
        "TNX_MOE_S2_NSG",
        "TNX_MOE_S2_DIRECT",
        "TNX_MOE_S2_PAIR",
        "TNX_MOE_S2_NREP",
        "TNX_MOE_S2_TILEX",
        "TNX_MOE_S2_OT_ROWS",
        "TNX_MOE_S2_OT_F16",
        "TNX_MOE_EXPERT_PERSIST",
        "TNX_HINT4L_MOE_S2_DET_I32",
    };
    var prev: [all_envs.len]?[*:0]const u8 = undefined;
    for (all_envs, 0..) |nm, idx| prev[idx] = std.c.getenv(nm);
    defer {
        for (all_envs, 0..) |nm, idx| {
            if (prev[idx]) |v| _ = EnvWrap.setenv(nm, v, 1) else _ = EnvWrap.unsetenv(nm);
        }
    }

    // ------------------------------------------------------------
    // Part A: HINT8 Stage2Fast (MODE 29) + DET_I32=1 & DET_I32=2
    // ------------------------------------------------------------
    {
        const H8Arm = struct {
            label: []const u8,
            det_i32: [:0]const u8 = "0",
            fast: [:0]const u8 = "1",
            fast_bn: [:0]const u8 = "64",
            fast_bm: [:0]const u8 = "64",
            fast_bm128: [:0]const u8 = "0",
            slot_sc: [:0]const u8 = "0",
            nrep: [:0]const u8 = "1",
            ot_rows: [:0]const u8 = "16",
        };
        const setH8 = struct {
            fn f(a: H8Arm) void {
                _ = EnvWrap.setenv("TNX_MOE_S2_DET_I32", a.det_i32.ptr, 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_FAST", a.fast.ptr, 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_FAST_BN", a.fast_bn.ptr, 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_FAST_BM", a.fast_bm.ptr, 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_FAST_BM128", a.fast_bm128.ptr, 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_SLOT_SCATTER", a.slot_sc.ptr, 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_NO_ATOMIC", "0", 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_SORTED", "0", 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_DIRECT", "0", 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_EXPERT_PERSIST", "0", 1);
                _ = EnvWrap.unsetenv("TNX_MOE_EXPERT_PERSIST");
                _ = EnvWrap.setenv("TNX_MOE_S2_BM", "64", 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_BN", "128", 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_NSG", "8", 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_PAIR", "1", 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_NREP", a.nrep.ptr, 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_TILEX", "1", 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_OT_ROWS", a.ot_rows.ptr, 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_OT_F16", "0", 1);
            }
        }.f;

        const m_p: c_int = 256;
        const e_m: c_int = 8;
        const k_dim: c_int = 2048;
        const inter: c_int = 512;
        const topk: c_int = 8;
        const ig: c_int = @divExact(inter, 256);
        const tp: c_int = m_p * topk;

        var act_b = try makeRandBf16(16101, &[_]c_int{ tp, inter }, 0.35, s);
        defer own.drop(&act_b);
        var act_q_res = try tnx.quantizeI8(act_b, tnx.hint8Format(inter).?, .w, s);
        defer act_q_res.deinit();
        var act_st = mlx.mlx_array_new();
        defer own.drop(&act_st);
        try mlx.check(mlx.mlx_transpose(&act_st, act_q_res.s, s));
        var act_s = mlx.mlx_array_new();
        defer own.drop(&act_s);
        try mlx.check(mlx.mlx_contiguous(&act_s, act_st, false, s));

        var prng = std.Random.DefaultPrng.init(16102);
        const rnd = prng.random();
        const dn_qb = try alloc.alloc(i8, @intCast(e_m * k_dim * inter));
        defer alloc.free(dn_qb);
        for (dn_qb) |*v| v.* = rnd.intRangeAtMost(i8, -60, 60);
        const dn_sb = try alloc.alloc(f32, @intCast(e_m * k_dim * ig));
        defer alloc.free(dn_sb);
        for (dn_sb) |*v| v.* = 0.005 + rnd.float(f32) * 0.015;
        var dn_q = mlx.mlx_array_new_data(dn_qb.ptr, &[_]c_int{ e_m, k_dim, inter }, 3, .int8);
        defer own.drop(&dn_q);
        var dn_s = mlx.mlx_array_new_data(dn_sb.ptr, &[_]c_int{ e_m, k_dim, ig }, 3, .float32);
        defer own.drop(&dn_s);

        const ib = try alloc.alloc(u32, @intCast(tp));
        defer alloc.free(ib);
        for (0..@intCast(tp)) |i| ib[i] = rnd.uintLessThan(u32, @intCast(e_m));
        var ia = mlx.mlx_array_new_data(ib.ptr, &[_]c_int{tp}, 1, .uint32);
        defer own.drop(&ia);
        var sc_a = try makeRandBf16(16103, &[_]c_int{ m_p, topk }, 0.3, s);
        defer own.drop(&sc_a);
        var sh_a = try makeRandBf16(16104, &[_]c_int{ m_p, k_dim }, 0.3, s);
        defer own.drop(&sh_a);
        var gt_a = try makeRandBf16(16105, &[_]c_int{m_p}, 1.0, s);
        defer own.drop(&gt_a);
        var rt = try tnx.hint8_moe_fused.moeRouteTilesB256Bm(ia, tp, e_m, topk, 64, s);
        defer rt.deinit();
        try evalAll(&[_]mlx.mlx_array{ act_q_res.q, act_s, dn_q, dn_s, ia, sc_a, sh_a, gt_a, rt.tiles, rt.count, rt.order });

        setH8(.{ .label = "slot_f32_ref", .det_i32 = "0", .fast = "0", .slot_sc = "1" });
        var ref_p = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256Bm(act_q_res.q, dn_q, act_s, dn_s, rt.tiles, rt.count, rt.order, sc_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .float32, 64, s);
        defer own.drop(&ref_p);
        var ref_s = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(act_q_res.q, dn_q, act_s, dn_s, rt.tiles, rt.count, rt.order, sc_a, sh_a, gt_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
        defer own.drop(&ref_s);
        try evalAll(&[_]mlx.mlx_array{ ref_p, ref_s });
        const ref_pf = try readF32(ref_p, s);
        defer alloc.free(ref_pf);
        const ref_sf = try readF32(ref_s, s);
        defer alloc.free(ref_sf);
        const n_elems: usize = @intCast(m_p * k_dim);

        const h8_arms = [_]H8Arm{
            .{ .label = "m29_det_i32_s1_bn64", .det_i32 = "1", .fast = "1", .fast_bn = "64", .fast_bm = "64" },
            .{ .label = "m29_det_i32_d2_bn64", .det_i32 = "2", .fast = "1", .fast_bn = "64", .fast_bm = "64" },
            .{ .label = "m29_det_i32_d2_bn128", .det_i32 = "2", .fast = "1", .fast_bn = "128", .fast_bm = "64" },
            .{ .label = "m29_det_i32_d2_bm128", .det_i32 = "2", .fast = "1", .fast_bn = "64", .fast_bm = "128", .fast_bm128 = "1" },
        };
        for (h8_arms) |a| {
            setH8(a);
            var gp = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256Bm(act_q_res.q, dn_q, act_s, dn_s, rt.tiles, rt.count, rt.order, sc_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .float32, 64, s);
            defer own.drop(&gp);
            var gs = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(act_q_res.q, dn_q, act_s, dn_s, rt.tiles, rt.count, rt.order, sc_a, sh_a, gt_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
            defer own.drop(&gs);
            try evalAll(&[_]mlx.mlx_array{ gp, gs });
            const gpf = try readF32(gp, s);
            defer alloc.free(gpf);
            const gsf = try readF32(gs, s);
            defer alloc.free(gsf);
            const cp = cosine(ref_pf, gpf);
            const cs = cosine(ref_sf, gsf);
            try testing.expect(cp > 0.99999);
            try testing.expect(cs > 0.99999);

            const r0 = try alloc.dupe(u16, (mlx.mlx_array_data_bfloat16(gs) orelse return error.Unreadable)[0..n_elems]);
            defer alloc.free(r0);
            for (0..16) |_| {
                var gri = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(act_q_res.q, dn_q, act_s, dn_s, rt.tiles, rt.count, rt.order, sc_a, sh_a, gt_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
                defer own.drop(&gri);
                try evalSync(gri);
                try testing.expectEqualSlices(u16, r0, (mlx.mlx_array_data_bfloat16(gri) orelse return error.Unreadable)[0..n_elems]);
            }
            std.debug.print("  [w15_det_everywhere {s:22} M={d}] parity=(p:{d:.7}, s:{d:.7}) 16-rep_bit_identical=yes\n", .{ a.label, m_p, cp, cs });
        }

        // Outlier check for MODE 29 DET_I32=2 (values > 1000 triggering Y_HI + Y_OVF=1)
        {
            const dn_sb_hi = try alloc.alloc(f32, dn_sb.len);
            defer alloc.free(dn_sb_hi);
            for (dn_sb, 0..) |v, i| dn_sb_hi[i] = v * 1500.0;
            var dn_s_hi = mlx.mlx_array_new_data(dn_sb_hi.ptr, &[_]c_int{ e_m, k_dim, ig }, 3, .float32);
            defer own.drop(&dn_s_hi);
            try evalSync(dn_s_hi);

            setH8(.{ .label = "slot_f32_hi", .det_i32 = "0", .fast = "0", .slot_sc = "1" });
            var ref_hp = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256Bm(act_q_res.q, dn_q, act_s, dn_s_hi, rt.tiles, rt.count, rt.order, sc_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .float32, 64, s);
            defer own.drop(&ref_hp);
            try evalSync(ref_hp);
            const ref_hpf = try readF32(ref_hp, s);
            defer alloc.free(ref_hpf);
            var max_ref: f32 = 0.0;
            for (ref_hpf) |v| max_ref = @max(max_ref, @abs(v));

            setH8(.{ .label = "m29_det_i32_d2_hi", .det_i32 = "2", .fast = "1", .fast_bn = "64", .fast_bm = "64" });
            var got_hp = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256Bm(act_q_res.q, dn_q, act_s, dn_s_hi, rt.tiles, rt.count, rt.order, sc_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .float32, 64, s);
            defer own.drop(&got_hp);
            try evalSync(got_hp);
            const got_hpf = try readF32(got_hp, s);
            defer alloc.free(got_hpf);
            const cp_h = cosine(ref_hpf, got_hpf);
            try testing.expect(max_ref > 1000.0);
            try testing.expect(cp_h > 0.99999);
            std.debug.print("  [w15_det_everywhere m29_det_i32_d2_outlier max={d:.1}] cos={d:.7} -> ok\n", .{ max_ref, cp_h });
        }

        if (do_bench) {
            const mb: c_int = 17724;
            const eb: c_int = 256;
            const tpb: c_int = mb * topk;
            var aq_b = try makeRandBf16(16201, &[_]c_int{ tpb, inter }, 0.25, s);
            defer own.drop(&aq_b);
            var aq_q = try tnx.quantizeI8(aq_b, tnx.hint8Format(inter).?, .w, s);
            defer aq_q.deinit();
            var ast = mlx.mlx_array_new();
            defer own.drop(&ast);
            try mlx.check(mlx.mlx_transpose(&ast, aq_q.s, s));
            var asc = mlx.mlx_array_new();
            defer own.drop(&asc);
            try mlx.check(mlx.mlx_contiguous(&asc, ast, false, s));
            const dn_qb2 = try alloc.alloc(i8, @intCast(eb * k_dim * inter));
            defer alloc.free(dn_qb2);
            for (dn_qb2, 0..) |*v, i| v.* = dn_qb[i % dn_qb.len];
            const dn_sb2 = try alloc.alloc(f32, @intCast(eb * k_dim * ig));
            defer alloc.free(dn_sb2);
            for (dn_sb2, 0..) |*v, i| v.* = dn_sb[i % dn_sb.len];
            const ib2 = try alloc.alloc(u32, @intCast(tpb));
            defer alloc.free(ib2);
            for (0..@intCast(tpb)) |i| ib2[i] = rnd.uintLessThan(u32, @intCast(eb));
            var dn_q8 = mlx.mlx_array_new_data(dn_qb2.ptr, &[_]c_int{ eb, k_dim, inter }, 3, .int8);
            defer own.drop(&dn_q8);
            var dn_s8 = mlx.mlx_array_new_data(dn_sb2.ptr, &[_]c_int{ eb, k_dim, ig }, 3, .float32);
            defer own.drop(&dn_s8);
            var ia2 = mlx.mlx_array_new_data(ib2.ptr, &[_]c_int{tpb}, 1, .uint32);
            defer own.drop(&ia2);
            var sc_b = try makeRandBf16(16202, &[_]c_int{ mb, topk }, 0.25, s);
            defer own.drop(&sc_b);
            var sh_b = try makeRandBf16(16203, &[_]c_int{ mb, k_dim }, 0.3, s);
            defer own.drop(&sh_b);
            var gt_b = try makeRandBf16(16204, &[_]c_int{mb}, 1.0, s);
            defer own.drop(&gt_b);
            var rt2 = try tnx.hint8_moe_fused.moeRouteTilesB256Bm(ia2, tpb, eb, topk, 64, s);
            defer rt2.deinit();
            try evalAll(&[_]mlx.mlx_array{ aq_q.q, asc, dn_q8, dn_s8, ia2, sc_b, sh_b, gt_b, rt2.tiles, rt2.count, rt2.order });

            const barms = [_]H8Arm{
                .{ .label = "m2_atomic_f32", .det_i32 = "0", .fast = "0" },
                .{ .label = "m2_det_i32_d2", .det_i32 = "2", .fast = "0" },
                .{ .label = "m29_fast_f32_bn64", .det_i32 = "0", .fast = "1", .fast_bn = "64", .fast_bm = "64" },
                .{ .label = "m29_det_i32_s1_bn64", .det_i32 = "1", .fast = "1", .fast_bn = "64", .fast_bm = "64" },
                .{ .label = "m29_det_i32_d2_bn64", .det_i32 = "2", .fast = "1", .fast_bn = "64", .fast_bm = "64" },
                .{ .label = "m29_det_i32_d2_bn128", .det_i32 = "2", .fast = "1", .fast_bn = "128", .fast_bm = "64" },
                .{ .label = "m29_det_i32_d2_bm128", .det_i32 = "2", .fast = "1", .fast_bn = "64", .fast_bm = "128", .fast_bm128 = "1" },
            };
            std.debug.print("=== W15 HINT8 Stage2Fast MODE 29 vs MODE 2 Prefill S=17724 (40L equiv) ===\n", .{});
            for (barms) |ba| {
                setH8(ba);
                {
                    var w0 = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(aq_q.q, dn_q8, asc, dn_s8, rt2.tiles, rt2.count, rt2.order, sc_b, sh_b, gt_b, tpb, rt2.max_tiles, k_dim, inter, mb, topk, .bfloat16, 64, s);
                    defer own.drop(&w0);
                    try evalSync(w0);
                }
                var best_ms: f64 = 1e9;
                for (0..4) |_| {
                    const t0 = nowNs();
                    var yb = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(aq_q.q, dn_q8, asc, dn_s8, rt2.tiles, rt2.count, rt2.order, sc_b, sh_b, gt_b, tpb, rt2.max_tiles, k_dim, inter, mb, topk, .bfloat16, 64, s);
                    defer own.drop(&yb);
                    try evalSync(yb);
                    const dt = @as(f64, @floatFromInt(nowNs() - t0)) / 1_000_000.0;
                    if (dt < best_ms) best_ms = dt;
                }
                std.debug.print("  [H8 S=17724 {s:22}] 1L={d:.3}ms | 40L={d:.1}ms\n", .{ ba.label, best_ms, best_ms * 40.0 });
            }
        }
    }

    // ------------------------------------------------------------
    // Part B: HINT4L MODE 5 + MODE 12 PairM with DET_I32=2
    // ------------------------------------------------------------
    {
        const m_p: c_int = 256;
        const e_m: c_int = 8;
        const k_out: c_int = 2048;
        const inter: c_int = 512;
        const topk: c_int = 8;
        const g_size: u32 = 16;
        const tp: c_int = m_p * topk;

        var act_b = try makeRandBf16(16301, &[_]c_int{ tp, inter }, 0.35, s);
        defer own.drop(&act_b);
        var act_q_res = try tnx.quantizeI8(act_b, tnx.hint8Format(inter).?, .w, s);
        defer act_q_res.deinit();
        var act_st = mlx.mlx_array_new();
        defer own.drop(&act_st);
        try mlx.check(mlx.mlx_transpose(&act_st, act_q_res.s, s));
        var act_s = mlx.mlx_array_new();
        defer own.drop(&act_s);
        try mlx.check(mlx.mlx_contiguous(&act_s, act_st, false, s));

        var prng = std.Random.DefaultPrng.init(16302);
        const rnd = prng.random();
        const w_dn_b = try alloc.alloc(u8, @intCast(e_m * k_out * @divExact(inter, 2)));
        defer alloc.free(w_dn_b);
        rnd.bytes(w_dn_b);
        const ms_dn_b = try alloc.alloc(u8, @intCast(e_m * k_out * @divExact(inter, 16)));
        defer alloc.free(ms_dn_b);
        rnd.bytes(ms_dn_b);
        const ws_dn_b = try alloc.alloc(f32, @intCast(e_m * k_out * @divExact(inter, 256)));
        defer alloc.free(ws_dn_b);
        for (ws_dn_b) |*v| v.* = 0.005 + rnd.float(f32) * 0.015;

        var w_dn = mlx.mlx_array_new_data(w_dn_b.ptr, &[_]c_int{ e_m, k_out, @divExact(inter, 2) }, 3, .uint8);
        defer own.drop(&w_dn);
        var ms_dn = mlx.mlx_array_new_data(ms_dn_b.ptr, &[_]c_int{ e_m, k_out, @divExact(inter, 16) }, 3, .uint8);
        defer own.drop(&ms_dn);
        var ws_dn = mlx.mlx_array_new_data(ws_dn_b.ptr, &[_]c_int{ e_m, k_out, @divExact(inter, 256) }, 3, .float32);
        defer own.drop(&ws_dn);

        const ib = try alloc.alloc(u32, @intCast(tp));
        defer alloc.free(ib);
        for (0..@intCast(tp)) |i| ib[i] = rnd.uintLessThan(u32, @intCast(e_m));
        var ia = mlx.mlx_array_new_data(ib.ptr, &[_]c_int{tp}, 1, .uint32);
        defer own.drop(&ia);
        var sc_a = try makeRandBf16(16303, &[_]c_int{ m_p, topk }, 0.3, s);
        defer own.drop(&sc_a);
        var rt = try tnx.hint8_moe_fused.moeRouteTilesB256Bm(ia, tp, e_m, topk, 64, s);
        defer rt.deinit();
        var pt = try tnx.hint4l.moe.routePairTilesHint4l(rt.tiles, rt.count, rt.max_tiles, s);
        defer pt.deinit();
        try evalAll(&[_]mlx.mlx_array{ act_q_res.q, act_s, w_dn, ms_dn, ws_dn, ia, sc_a, rt.tiles, rt.count, rt.order, pt.ptiles, pt.pcount });

        _ = EnvWrap.setenv("TNX_HINT4L_MOE_S2_DET_I32", "0", 1);
        var ref_m5 = try tnx.hint4l.moe.coopGemmHint4lStage2ScatterB256(act_q_res.q, w_dn, ms_dn, act_s, ws_dn, rt.tiles, rt.count, rt.order, sc_a, tp, rt.max_tiles, k_out, inter, m_p, topk, g_size, .bfloat16, s);
        defer own.drop(&ref_m5);
        var ref_m12 = try tnx.hint4l.moe.coopGemmHint4lStage2ScatterPairM(act_q_res.q, w_dn, ms_dn, act_s, ws_dn, pt.ptiles, pt.pcount, rt.order, sc_a, tp, pt.max_ptiles, k_out, inter, m_p, topk, g_size, .bfloat16, s);
        defer own.drop(&ref_m12);
        try evalAll(&[_]mlx.mlx_array{ ref_m5, ref_m12 });
        const ref_m5f = try readF32(ref_m5, s);
        defer alloc.free(ref_m5f);
        const ref_m12f = try readF32(ref_m12, s);
        defer alloc.free(ref_m12f);

        _ = EnvWrap.setenv("TNX_HINT4L_MOE_S2_DET_I32", "2", 1);
        var got_m5 = try tnx.hint4l.moe.coopGemmHint4lStage2ScatterB256(act_q_res.q, w_dn, ms_dn, act_s, ws_dn, rt.tiles, rt.count, rt.order, sc_a, tp, rt.max_tiles, k_out, inter, m_p, topk, g_size, .bfloat16, s);
        defer own.drop(&got_m5);
        var got_m12 = try tnx.hint4l.moe.coopGemmHint4lStage2ScatterPairM(act_q_res.q, w_dn, ms_dn, act_s, ws_dn, pt.ptiles, pt.pcount, rt.order, sc_a, tp, pt.max_ptiles, k_out, inter, m_p, topk, g_size, .bfloat16, s);
        defer own.drop(&got_m12);
        try evalAll(&[_]mlx.mlx_array{ got_m5, got_m12 });
        const got_m5f = try readF32(got_m5, s);
        defer alloc.free(got_m5f);
        const got_m12f = try readF32(got_m12, s);
        defer alloc.free(got_m12f);

        const c5 = cosine(ref_m5f, got_m5f);
        const c12 = cosine(ref_m12f, got_m12f);
        try testing.expect(c5 > 0.99999);
        try testing.expect(c12 > 0.99999);

        const n_h4: usize = @intCast(m_p * k_out);
        const r5_0 = try alloc.dupe(u16, (mlx.mlx_array_data_bfloat16(got_m5) orelse return error.Unreadable)[0..n_h4]);
        defer alloc.free(r5_0);
        const r12_0 = try alloc.dupe(u16, (mlx.mlx_array_data_bfloat16(got_m12) orelse return error.Unreadable)[0..n_h4]);
        defer alloc.free(r12_0);
        for (0..16) |_| {
            var g5i = try tnx.hint4l.moe.coopGemmHint4lStage2ScatterB256(act_q_res.q, w_dn, ms_dn, act_s, ws_dn, rt.tiles, rt.count, rt.order, sc_a, tp, rt.max_tiles, k_out, inter, m_p, topk, g_size, .bfloat16, s);
            defer own.drop(&g5i);
            var g12i = try tnx.hint4l.moe.coopGemmHint4lStage2ScatterPairM(act_q_res.q, w_dn, ms_dn, act_s, ws_dn, pt.ptiles, pt.pcount, rt.order, sc_a, tp, pt.max_ptiles, k_out, inter, m_p, topk, g_size, .bfloat16, s);
            defer own.drop(&g12i);
            try evalAll(&[_]mlx.mlx_array{ g5i, g12i });
            try testing.expectEqualSlices(u16, r5_0, (mlx.mlx_array_data_bfloat16(g5i) orelse return error.Unreadable)[0..n_h4]);
            try testing.expectEqualSlices(u16, r12_0, (mlx.mlx_array_data_bfloat16(g12i) orelse return error.Unreadable)[0..n_h4]);
        }
        std.debug.print("  [w15_det_everywhere hint4l_m5  M={d}] cos={d:.7} 16-rep_bit_identical=yes\n", .{ m_p, c5 });
        std.debug.print("  [w15_det_everywhere hint4l_m12 M={d}] cos={d:.7} 16-rep_bit_identical=yes\n", .{ m_p, c12 });

        // Outlier test for HINT4L MODE 5 + MODE 12 (ws_dn * 1500 -> max > 1000 -> Y_HI + Y_OVF=1)
        {
            const ws_hi_b = try alloc.alloc(f32, ws_dn_b.len);
            defer alloc.free(ws_hi_b);
            for (ws_dn_b, 0..) |v, i| ws_hi_b[i] = v * 1500.0;
            var ws_hi = mlx.mlx_array_new_data(ws_hi_b.ptr, &[_]c_int{ e_m, k_out, @divExact(inter, 256) }, 3, .float32);
            defer own.drop(&ws_hi);
            try evalSync(ws_hi);

            _ = EnvWrap.setenv("TNX_HINT4L_MOE_S2_DET_I32", "0", 1);
            var r5_hi = try tnx.hint4l.moe.coopGemmHint4lStage2ScatterB256(act_q_res.q, w_dn, ms_dn, act_s, ws_hi, rt.tiles, rt.count, rt.order, sc_a, tp, rt.max_tiles, k_out, inter, m_p, topk, g_size, .float32, s);
            defer own.drop(&r5_hi);
            try evalSync(r5_hi);
            const r5_hif = try readF32(r5_hi, s);
            defer alloc.free(r5_hif);
            var max_h4: f32 = 0.0;
            for (r5_hif) |v| max_h4 = @max(max_h4, @abs(v));

            _ = EnvWrap.setenv("TNX_HINT4L_MOE_S2_DET_I32", "2", 1);
            var g5_hi = try tnx.hint4l.moe.coopGemmHint4lStage2ScatterB256(act_q_res.q, w_dn, ms_dn, act_s, ws_hi, rt.tiles, rt.count, rt.order, sc_a, tp, rt.max_tiles, k_out, inter, m_p, topk, g_size, .float32, s);
            defer own.drop(&g5_hi);
            var g12_hi = try tnx.hint4l.moe.coopGemmHint4lStage2ScatterPairM(act_q_res.q, w_dn, ms_dn, act_s, ws_hi, pt.ptiles, pt.pcount, rt.order, sc_a, tp, pt.max_ptiles, k_out, inter, m_p, topk, g_size, .float32, s);
            defer own.drop(&g12_hi);
            try evalAll(&[_]mlx.mlx_array{ g5_hi, g12_hi });
            const g5_hif = try readF32(g5_hi, s);
            defer alloc.free(g5_hif);
            const g12_hif = try readF32(g12_hi, s);
            defer alloc.free(g12_hif);
            const c5_hi = cosine(r5_hif, g5_hif);
            const c12_hi = cosine(r5_hif, g12_hif);
            try testing.expect(max_h4 > 1000.0);
            try testing.expect(c5_hi > 0.99999);
            try testing.expect(c12_hi > 0.99999);
            std.debug.print("  [w15_det_everywhere hint4l_outlier max={d:.1}] cos=(m5:{d:.7}, m12:{d:.7}) -> ok\n", .{ max_h4, c5_hi, c12_hi });
        }

        if (do_bench) {
            const mb: c_int = 17724;
            const eb: c_int = 256;
            const tpb: c_int = mb * topk;
            var aq_b = try makeRandBf16(16401, &[_]c_int{ tpb, inter }, 0.25, s);
            defer own.drop(&aq_b);
            var aq_q = try tnx.quantizeI8(aq_b, tnx.hint8Format(inter).?, .w, s);
            defer aq_q.deinit();
            var ast = mlx.mlx_array_new();
            defer own.drop(&ast);
            try mlx.check(mlx.mlx_transpose(&ast, aq_q.s, s));
            var asc = mlx.mlx_array_new();
            defer own.drop(&asc);
            try mlx.check(mlx.mlx_contiguous(&asc, ast, false, s));

            const w_dn_b2 = try alloc.alloc(u8, @intCast(eb * k_out * @divExact(inter, 2)));
            defer alloc.free(w_dn_b2);
            for (w_dn_b2, 0..) |*v, i| v.* = w_dn_b[i % w_dn_b.len];
            const ms_dn_b2 = try alloc.alloc(u8, @intCast(eb * k_out * @divExact(inter, 16)));
            defer alloc.free(ms_dn_b2);
            for (ms_dn_b2, 0..) |*v, i| v.* = ms_dn_b[i % ms_dn_b.len];
            const ws_dn_b2 = try alloc.alloc(f32, @intCast(eb * k_out * @divExact(inter, 256)));
            defer alloc.free(ws_dn_b2);
            for (ws_dn_b2, 0..) |*v, i| v.* = ws_dn_b[i % ws_dn_b.len];
            const ib2 = try alloc.alloc(u32, @intCast(tpb));
            defer alloc.free(ib2);
            for (0..@intCast(tpb)) |i| ib2[i] = rnd.uintLessThan(u32, @intCast(eb));

            var w_dn2 = mlx.mlx_array_new_data(w_dn_b2.ptr, &[_]c_int{ eb, k_out, @divExact(inter, 2) }, 3, .uint8);
            defer own.drop(&w_dn2);
            var ms_dn2 = mlx.mlx_array_new_data(ms_dn_b2.ptr, &[_]c_int{ eb, k_out, @divExact(inter, 16) }, 3, .uint8);
            defer own.drop(&ms_dn2);
            var ws_dn2 = mlx.mlx_array_new_data(ws_dn_b2.ptr, &[_]c_int{ eb, k_out, @divExact(inter, 256) }, 3, .float32);
            defer own.drop(&ws_dn2);
            var ia2 = mlx.mlx_array_new_data(ib2.ptr, &[_]c_int{tpb}, 1, .uint32);
            defer own.drop(&ia2);
            var sc_b = try makeRandBf16(16402, &[_]c_int{ mb, topk }, 0.25, s);
            defer own.drop(&sc_b);
            var rt2 = try tnx.hint8_moe_fused.moeRouteTilesB256Bm(ia2, tpb, eb, topk, 64, s);
            defer rt2.deinit();
            var pt2 = try tnx.hint4l.moe.routePairTilesHint4l(rt2.tiles, rt2.count, rt2.max_tiles, s);
            defer pt2.deinit();
            try evalAll(&[_]mlx.mlx_array{ aq_q.q, asc, w_dn2, ms_dn2, ws_dn2, ia2, sc_b, rt2.tiles, rt2.count, rt2.order, pt2.ptiles, pt2.pcount });

            std.debug.print("=== W15 HINT4L MODE 5 & MODE 12 PairM Prefill S=17724 (40L equiv) ===\n", .{});
            const H4Bench = struct { label: []const u8, det: [:0]const u8, pairm: bool };
            for ([_]H4Bench{
                .{ .label = "h4_m5_atomic_f32", .det = "0", .pairm = false },
                .{ .label = "h4_m5_det_i32_d2", .det = "2", .pairm = false },
                .{ .label = "h4_m12_pairm_f32", .det = "0", .pairm = true },
                .{ .label = "h4_m12_pairm_det_d2", .det = "2", .pairm = true },
            }) |hb| {
                _ = EnvWrap.setenv("TNX_HINT4L_MOE_S2_DET_I32", hb.det.ptr, 1);
                {
                    var w0 = if (hb.pairm)
                        try tnx.hint4l.moe.coopGemmHint4lStage2ScatterPairM(aq_q.q, w_dn2, ms_dn2, asc, ws_dn2, pt2.ptiles, pt2.pcount, rt2.order, sc_b, tpb, pt2.max_ptiles, k_out, inter, mb, topk, g_size, .bfloat16, s)
                    else
                        try tnx.hint4l.moe.coopGemmHint4lStage2ScatterB256(aq_q.q, w_dn2, ms_dn2, asc, ws_dn2, rt2.tiles, rt2.count, rt2.order, sc_b, tpb, rt2.max_tiles, k_out, inter, mb, topk, g_size, .bfloat16, s);
                    defer own.drop(&w0);
                    try evalSync(w0);
                }
                var best_ms: f64 = 1e9;
                for (0..4) |_| {
                    const t0 = nowNs();
                    var yb = if (hb.pairm)
                        try tnx.hint4l.moe.coopGemmHint4lStage2ScatterPairM(aq_q.q, w_dn2, ms_dn2, asc, ws_dn2, pt2.ptiles, pt2.pcount, rt2.order, sc_b, tpb, pt2.max_ptiles, k_out, inter, mb, topk, g_size, .bfloat16, s)
                    else
                        try tnx.hint4l.moe.coopGemmHint4lStage2ScatterB256(aq_q.q, w_dn2, ms_dn2, asc, ws_dn2, rt2.tiles, rt2.count, rt2.order, sc_b, tpb, rt2.max_tiles, k_out, inter, mb, topk, g_size, .bfloat16, s);
                    defer own.drop(&yb);
                    try evalSync(yb);
                    const dt = @as(f64, @floatFromInt(nowNs() - t0)) / 1_000_000.0;
                    if (dt < best_ms) best_ms = dt;
                }
                std.debug.print("  [H4 S=17724 {s:22}] 1L={d:.3}ms | 40L={d:.1}ms\n", .{ hb.label, best_ms, best_ms * 40.0 });
            }
        }
    }
}

fn evalAllVec(arrs: []const mlx.mlx_array) !void {
    const ev = mlx.mlx_vector_array_new_data(arrs.ptr, arrs.len);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));
}

test "gpu-q4h8: w17c_moe parity repeat and bench" {
    if (mlx.noGpuBackend() or !tnx.nax()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;
    const do_bench = (std.c.getenv("QWEN4_ROOFLINE") != null);
    const EnvWrap = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const envs = [_][*:0]const u8{
        "TNX_MOE_S2_DET_I32",
        "TNX_MOE_S2_FAST",
        "TNX_MOE_S2_OT_ROWS",
        "TNX_MOE_S2_TILEX",
        "TNX_MOE_S2_BM",
        "TNX_MOE_S2_BM_MIN_PAIRS",
        "TNX_MOE_S2_BN",
        "TNX_MOE_S2_NSG",
        "TNX_MOE_S2_SLOT_SCATTER",
        "TNX_MOE_S2_PAIR",
        "TNX_MOE_S2_PAIR_MIN_PAIRS",
        "TNX_MOE_EXPERT_PERSIST",
    };
    var prev: [envs.len]?[*:0]const u8 = undefined;
    for (envs, 0..) |nm, idx| prev[idx] = std.c.getenv(nm);
    defer {
        for (envs, 0..) |nm, idx| {
            if (prev[idx]) |v| _ = EnvWrap.setenv(nm, v, 1) else _ = EnvWrap.unsetenv(nm);
        }
    }

    const k_dim: c_int = 2048;
    const inter: c_int = 512;
    const topk: c_int = 8;
    const ig: c_int = @divExact(inter, 256);

    // Part A: DET_I32=4 vs DET_I32=2 exact bit-identity (normal + outliers >32 and >200) + bench
    {
        std.debug.print("=== W17C MoE-A DET_I32=4 Parity & Bench ===\n", .{});
        const m_p: c_int = 128;
        const e_m: c_int = 16;
        const tp: c_int = m_p * topk;

        var act_b = try makeRandBf16(18101, &[_]c_int{ tp, inter }, 0.4, s);
        defer own.drop(&act_b);
        var act_q = try tnx.quantizeI8(act_b, tnx.hint8Format(inter).?, .w, s);
        defer act_q.deinit();
        var act_st = mlx.mlx_array_new();
        defer own.drop(&act_st);
        try mlx.check(mlx.mlx_transpose(&act_st, act_q.s, s));
        var act_s = mlx.mlx_array_new();
        defer own.drop(&act_s);
        try mlx.check(mlx.mlx_contiguous(&act_s, act_st, false, s));

        var prng = std.Random.DefaultPrng.init(18102);
        const rnd = prng.random();
        const dn_qb = try alloc.alloc(i8, @intCast(e_m * k_dim * inter));
        defer alloc.free(dn_qb);
        for (dn_qb) |*v| v.* = rnd.intRangeAtMost(i8, -110, 110);
        const dn_sb = try alloc.alloc(f32, @intCast(e_m * k_dim * ig));
        defer alloc.free(dn_sb);
        for (dn_sb) |*v| v.* = 0.005 + rnd.float(f32) * 0.015;
        var dn_q = mlx.mlx_array_new_data(dn_qb.ptr, &[_]c_int{ e_m, k_dim, inter }, 3, .int8);
        defer own.drop(&dn_q);
        var dn_s = mlx.mlx_array_new_data(dn_sb.ptr, &[_]c_int{ e_m, k_dim, ig }, 3, .float32);
        defer own.drop(&dn_s);

        const dn_sb_hi = try alloc.alloc(f32, dn_sb.len);
        defer alloc.free(dn_sb_hi);
        for (dn_sb, 0..) |v, i| dn_sb_hi[i] = v * 250.0;
        var dn_s_hi = mlx.mlx_array_new_data(dn_sb_hi.ptr, &[_]c_int{ e_m, k_dim, ig }, 3, .float32);
        defer own.drop(&dn_s_hi);

        const ib = try alloc.alloc(u32, @intCast(tp));
        defer alloc.free(ib);
        for (0..@intCast(tp)) |i| ib[i] = rnd.uintLessThan(u32, @intCast(e_m));
        var ia = mlx.mlx_array_new_data(ib.ptr, &[_]c_int{tp}, 1, .uint32);
        defer own.drop(&ia);
        var sc_a = try makeRandBf16(18103, &[_]c_int{ m_p, topk }, 0.35, s);
        defer own.drop(&sc_a);
        var sh_a = try makeRandBf16(18104, &[_]c_int{ m_p, k_dim }, 0.3, s);
        defer own.drop(&sh_a);
        var gt_a = try makeRandBf16(18105, &[_]c_int{m_p}, 1.0, s);
        defer own.drop(&gt_a);
        var rt = try tnx.hint8_moe_fused.moeRouteTilesB256Bm(ia, tp, e_m, topk, 64, s);
        defer rt.deinit();
        try evalAllVec(&[_]mlx.mlx_array{ act_q.q, act_s, dn_q, dn_s, dn_s_hi, ia, sc_a, sh_a, gt_a, rt.tiles, rt.count, rt.order });

        _ = EnvWrap.setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
        _ = EnvWrap.setenv("TNX_MOE_S2_SLOT_SCATTER", "0", 1);
        _ = EnvWrap.setenv("TNX_MOE_S2_FAST", "0", 1);
        _ = EnvWrap.setenv("TNX_MOE_S2_BM", "64", 1);
        _ = EnvWrap.setenv("TNX_MOE_S2_BN", "128", 1);
        _ = EnvWrap.setenv("TNX_MOE_S2_NSG", "8", 1);
        _ = EnvWrap.setenv("TNX_MOE_S2_TILEX", "1", 1);
        _ = EnvWrap.setenv("TNX_MOE_S2_PAIR", "1", 1);

        const n_el: usize = @intCast(m_p * k_dim);
        for ([_][:0]const u8{ "16", "32" }) |ot_str| {
            _ = EnvWrap.setenv("TNX_MOE_S2_OT_ROWS", ot_str.ptr, 1);
            for ([_]struct { tag: []const u8, dscale: mlx.mlx_array }{
                .{ .tag = "normal", .dscale = dn_s },
                .{ .tag = "outlier>200", .dscale = dn_s_hi },
            }) |tc| {
                _ = EnvWrap.setenv("TNX_MOE_S2_DET_I32", "2", 1);
                var ref2 = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(act_q.q, dn_q, act_s, tc.dscale, rt.tiles, rt.count, rt.order, sc_a, sh_a, gt_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
                defer own.drop(&ref2);
                try evalSync(ref2);

                _ = EnvWrap.setenv("TNX_MOE_S2_DET_I32", "4", 1);
                var got4 = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(act_q.q, dn_q, act_s, tc.dscale, rt.tiles, rt.count, rt.order, sc_a, sh_a, gt_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
                defer own.drop(&got4);
                try evalSync(got4);

                const rf = try readF32(ref2, s);
                defer alloc.free(rf);
                const gf = try readF32(got4, s);
                defer alloc.free(gf);
                const mdiff = maxAbsDiff(rf, gf);
                var max_val: f32 = 0.0;
                for (rf) |v| max_val = @max(max_val, @abs(v));
                if (mdiff != 0.0) {
                    std.debug.print("FAIL w17c DET4 ot={s} {s} max_abs={e:.3}\n", .{ ot_str, tc.tag, mdiff });
                }
                try testing.expectEqual(@as(f32, 0.0), mdiff);

                const g0 = try alloc.dupe(u16, (mlx.mlx_array_data_bfloat16(got4) orelse return error.Unreadable)[0..n_el]);
                defer alloc.free(g0);
                try testing.expectEqualSlices(u16, g0, (mlx.mlx_array_data_bfloat16(ref2) orelse return error.Unreadable)[0..n_el]);
                for (0..16) |_| {
                    var gr = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(act_q.q, dn_q, act_s, tc.dscale, rt.tiles, rt.count, rt.order, sc_a, sh_a, gt_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
                    defer own.drop(&gr);
                    try evalSync(gr);
                    try testing.expectEqualSlices(u16, g0, (mlx.mlx_array_data_bfloat16(gr) orelse return error.Unreadable)[0..n_el]);
                }
                std.debug.print("  [w17c DET4 vs DET2 ot={s} {s:11}] max_abs={d:.1} max_val={d:.1} bit_identical=yes\n", .{ ot_str, tc.tag, mdiff, max_val });
            }
        }

        if (do_bench) {
            const mb: c_int = 17724;
            const eb: c_int = 256;
            const tpb: c_int = mb * topk;
            var aq_b = try makeRandBf16(18151, &[_]c_int{ tpb, inter }, 0.25, s);
            defer own.drop(&aq_b);
            var aq_q = try tnx.quantizeI8(aq_b, tnx.hint8Format(inter).?, .w, s);
            defer aq_q.deinit();
            var ast = mlx.mlx_array_new();
            defer own.drop(&ast);
            try mlx.check(mlx.mlx_transpose(&ast, aq_q.s, s));
            var asc = mlx.mlx_array_new();
            defer own.drop(&asc);
            try mlx.check(mlx.mlx_contiguous(&asc, ast, false, s));

            const dn_qb2 = try alloc.alloc(i8, @intCast(eb * k_dim * inter));
            defer alloc.free(dn_qb2);
            for (dn_qb2, 0..) |*v, i| v.* = dn_qb[i % dn_qb.len];
            const dn_sb2 = try alloc.alloc(f32, @intCast(eb * k_dim * ig));
            defer alloc.free(dn_sb2);
            for (dn_sb2, 0..) |*v, i| v.* = dn_sb[i % dn_sb.len];
            const ib2 = try alloc.alloc(u32, @intCast(tpb));
            defer alloc.free(ib2);
            for (0..@intCast(tpb)) |i| ib2[i] = rnd.uintLessThan(u32, @intCast(eb));

            var dn_q8 = mlx.mlx_array_new_data(dn_qb2.ptr, &[_]c_int{ eb, k_dim, inter }, 3, .int8);
            defer own.drop(&dn_q8);
            var dn_s8 = mlx.mlx_array_new_data(dn_sb2.ptr, &[_]c_int{ eb, k_dim, ig }, 3, .float32);
            defer own.drop(&dn_s8);
            var ia2 = mlx.mlx_array_new_data(ib2.ptr, &[_]c_int{tpb}, 1, .uint32);
            defer own.drop(&ia2);
            var sc_b = try makeRandBf16(18152, &[_]c_int{ mb, topk }, 0.25, s);
            defer own.drop(&sc_b);
            var sh_b = try makeRandBf16(18153, &[_]c_int{ mb, k_dim }, 0.3, s);
            defer own.drop(&sh_b);
            var gt_b = try makeRandBf16(18154, &[_]c_int{mb}, 1.0, s);
            defer own.drop(&gt_b);
            var rt2 = try tnx.hint8_moe_fused.moeRouteTilesB256Bm(ia2, tpb, eb, topk, 64, s);
            defer rt2.deinit();
            try evalAllVec(&[_]mlx.mlx_array{ aq_q.q, asc, dn_q8, dn_s8, ia2, sc_b, sh_b, gt_b, rt2.tiles, rt2.count, rt2.order });

            _ = EnvWrap.setenv("TNX_MOE_S2_BM_MIN_PAIRS", "32768", 1);
            _ = EnvWrap.setenv("TNX_MOE_S2_PAIR_MIN_PAIRS", "4096", 1);
            for ([_]struct { label: []const u8, det: [:0]const u8, ot: [:0]const u8 }{
                .{ .label = "s2_det2_ot16", .det = "2", .ot = "16" },
                .{ .label = "s2_det2_ot32", .det = "2", .ot = "32" },
                .{ .label = "s2_det4_ot16", .det = "4", .ot = "16" },
                .{ .label = "s2_det4_ot32", .det = "4", .ot = "32" },
            }) |ba| {
                _ = EnvWrap.setenv("TNX_MOE_S2_DET_I32", ba.det.ptr, 1);
                _ = EnvWrap.setenv("TNX_MOE_S2_OT_ROWS", ba.ot.ptr, 1);
                {
                    var w0 = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(aq_q.q, dn_q8, asc, dn_s8, rt2.tiles, rt2.count, rt2.order, sc_b, sh_b, gt_b, tpb, rt2.max_tiles, k_dim, inter, mb, topk, .bfloat16, 64, s);
                    defer own.drop(&w0);
                    try evalSync(w0);
                }
                var best_ms: f64 = 1e9;
                for (0..4) |_| {
                    const t0 = nowNs();
                    var yb = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(aq_q.q, dn_q8, asc, dn_s8, rt2.tiles, rt2.count, rt2.order, sc_b, sh_b, gt_b, tpb, rt2.max_tiles, k_dim, inter, mb, topk, .bfloat16, 64, s);
                    defer own.drop(&yb);
                    try evalSync(yb);
                    const dt = @as(f64, @floatFromInt(nowNs() - t0)) / 1_000_000.0;
                    if (dt < best_ms) best_ms = dt;
                }
                std.debug.print("  [MoE-S2 S=17724 {s:14}] 1L={d:.3}ms | 40L={d:.2}ms\n", .{ ba.label, best_ms, best_ms * 40.0 });
            }
        }
    }
}

test "gpu-q4h8: w17g2_batch1 parity repeat and refusal" {
    if (mlx.noGpuBackend() or !tnx.nax()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;
    const EnvWrap = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const envs = [_][*:0]const u8{
        "TNX_MOE_S2_DET_I32",
        "TNX_MOE_S2_FAST",
        "TNX_MOE_S2_OT_ROWS",
        "TNX_MOE_S2_TILEX",
        "TNX_MOE_S2_BM",
        "TNX_MOE_S2_BM_MIN_PAIRS",
        "TNX_MOE_S2_BN",
        "TNX_MOE_S2_NSG",
        "TNX_MOE_S2_SLOT_SCATTER",
        "TNX_MOE_S2_PAIR",
        "TNX_MOE_S2_PAIR_MIN_PAIRS",
        "TNX_MOE_EXPERT_PERSIST",
        "TNX_MOE_RQ_FAST",
        "TNX_MOE_S1_SPLIT",
        "TNX_MOE_S1_SPLIT_DIRECT",
        "TNX_MOE_S1_DIRECT_FUSED",
        "TNX_MOE_S1_SW_BF16",
        "TNX_HC_MEGA_DB2",
        "TNX_HC_MEGA_FAST",
        "TNX_HC_MEGA_FAST_BM",
        "TNX_HC_MEGA_1PASS",
        "TNX_HC_MEGA_PART_F16",
        "TNX_GDN_PAR",
        "TNX_GDN_SERIAL_DV",
        "TNX_GDN_WY_FAST",
        "TNX_GDN_WY_PREP_NAX",
        "MLX_SERVE_QWEN4_GDN_WY_TAIL",
        "TNX_GDN_WY_V3",
        "TNX_GDN_WY_V4",
        "TNX_GDN_WY_V5",
        "TNX_GDN_WY_V6",
        "TNX_GDN_WY_V6_VCONV4",
    };
    var prev: [envs.len]?[*:0]const u8 = undefined;
    for (envs, 0..) |nm, idx| prev[idx] = std.c.getenv(nm);
    defer {
        for (envs, 0..) |nm, idx| {
            if (prev[idx]) |v| _ = EnvWrap.setenv(nm, v, 1) else _ = EnvWrap.unsetenv(nm);
        }
    }

    // 1. DET_I32=5 vs DET_I32=2: 0-outlier parity + forced multi-expert collision parity + 16-rep + >65536 refusal
    {
        std.debug.print("=== W17G2_1 DET_I32=5 Parity, Collision, Repeat & Refusal ===\n", .{});
        const m_p: c_int = 128;
        const k_dim: c_int = 2048;
        const inter: c_int = 512;
        const topk: c_int = 8;
        const e_m: c_int = 16;
        const tp: c_int = m_p * topk;
        const ig: c_int = @divExact(inter, 256);

        var act_b = try makeRandBf16(19101, &[_]c_int{ tp, inter }, 0.45, s);
        defer own.drop(&act_b);
        var act_q = try tnx.quantizeI8(act_b, tnx.hint8Format(inter).?, .w, s);
        defer act_q.deinit();
        var act_st = mlx.mlx_array_new();
        defer own.drop(&act_st);
        try mlx.check(mlx.mlx_transpose(&act_st, act_q.s, s));
        var act_s = mlx.mlx_array_new();
        defer own.drop(&act_s);
        try mlx.check(mlx.mlx_contiguous(&act_s, act_st, false, s));

        var prng = std.Random.DefaultPrng.init(19102);
        const rnd = prng.random();
        const dn_qb = try alloc.alloc(i8, @intCast(e_m * k_dim * inter));
        defer alloc.free(dn_qb);
        for (dn_qb) |*v| v.* = rnd.intRangeAtMost(i8, -110, 110);
        const dn_sb = try alloc.alloc(f32, @intCast(e_m * k_dim * ig));
        defer alloc.free(dn_sb);
        for (dn_sb) |*v| v.* = 0.005 + rnd.float(f32) * 0.015;
        var dn_q = mlx.mlx_array_new_data(dn_qb.ptr, &[_]c_int{ e_m, k_dim, inter }, 3, .int8);
        defer own.drop(&dn_q);
        var dn_s = mlx.mlx_array_new_data(dn_sb.ptr, &[_]c_int{ e_m, k_dim, ig }, 3, .float32);
        defer own.drop(&dn_s);

        const dn_sb_col = try alloc.alloc(f32, dn_sb.len);
        defer alloc.free(dn_sb_col);
        for (0..@intCast(e_m)) |ei| {
            for (0..@intCast(k_dim)) |ki| {
                for (0..@intCast(ig)) |gi| {
                    const idx_s = (ei * @as(usize, @intCast(k_dim)) + ki) * @as(usize, @intCast(ig)) + gi;
                    // Force multi-expert |fv|>=32.0 collisions on cols 0..31 (~32k appends < 65536 cap).
                    dn_sb_col[idx_s] = if (ki < 32) dn_sb[idx_s] * 250.0 else dn_sb[idx_s];
                }
            }
        }
        var dn_s_col = mlx.mlx_array_new_data(dn_sb_col.ptr, &[_]c_int{ e_m, k_dim, ig }, 3, .float32);
        defer own.drop(&dn_s_col);

        const dn_sb_giant = try alloc.alloc(f32, dn_sb.len);
        defer alloc.free(dn_sb_giant);
        for (dn_sb, 0..) |v, i| dn_sb_giant[i] = v * 5000.0;
        var dn_s_giant = mlx.mlx_array_new_data(dn_sb_giant.ptr, &[_]c_int{ e_m, k_dim, ig }, 3, .float32);
        defer own.drop(&dn_s_giant);

        const ib = try alloc.alloc(u32, @intCast(tp));
        defer alloc.free(ib);
        for (0..@intCast(tp)) |i| ib[i] = rnd.uintLessThan(u32, @intCast(e_m));
        var ia = mlx.mlx_array_new_data(ib.ptr, &[_]c_int{tp}, 1, .uint32);
        defer own.drop(&ia);
        var sc_a = try makeRandBf16(19103, &[_]c_int{ m_p, topk }, 0.35, s);
        defer own.drop(&sc_a);
        var sh_a = try makeRandBf16(19104, &[_]c_int{ m_p, k_dim }, 0.3, s);
        defer own.drop(&sh_a);
        var gt_a = try makeRandBf16(19105, &[_]c_int{m_p}, 1.0, s);
        defer own.drop(&gt_a);
        var rt = try tnx.hint8_moe_fused.moeRouteTilesB256Bm(ia, tp, e_m, topk, 64, s);
        defer rt.deinit();
        try evalAllVec(&[_]mlx.mlx_array{ act_q.q, act_s, dn_q, dn_s, dn_s_col, dn_s_giant, ia, sc_a, sh_a, gt_a, rt.tiles, rt.count, rt.order });

        _ = EnvWrap.setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
        _ = EnvWrap.setenv("TNX_MOE_S2_SLOT_SCATTER", "0", 1);
        _ = EnvWrap.setenv("TNX_MOE_S2_FAST", "0", 1);
        _ = EnvWrap.setenv("TNX_MOE_S2_BM", "64", 1);
        _ = EnvWrap.setenv("TNX_MOE_S2_BN", "128", 1);
        _ = EnvWrap.setenv("TNX_MOE_S2_NSG", "8", 1);
        _ = EnvWrap.setenv("TNX_MOE_S2_TILEX", "1", 1);
        _ = EnvWrap.setenv("TNX_MOE_S2_OT_ROWS", "32", 1);
        _ = EnvWrap.setenv("TNX_MOE_S2_PAIR", "1", 1);

        const n_el: usize = @intCast(m_p * k_dim);
        for ([_]struct { tag: []const u8, dscale: mlx.mlx_array }{
            .{ .tag = "normal", .dscale = dn_s },
            .{ .tag = "collision", .dscale = dn_s_col },
        }) |tc| {
            _ = EnvWrap.setenv("TNX_MOE_S2_DET_I32", "2", 1);
            var ref2 = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(act_q.q, dn_q, act_s, tc.dscale, rt.tiles, rt.count, rt.order, sc_a, sh_a, gt_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
            defer own.drop(&ref2);
            try evalSync(ref2);

            _ = EnvWrap.setenv("TNX_MOE_S2_DET_I32", "5", 1);
            var got5 = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(act_q.q, dn_q, act_s, tc.dscale, rt.tiles, rt.count, rt.order, sc_a, sh_a, gt_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
            defer own.drop(&got5);
            try evalSync(got5);

            const rf = try readF32(ref2, s);
            defer alloc.free(rf);
            const gf = try readF32(got5, s);
            defer alloc.free(gf);
            const mdiff = maxAbsDiff(rf, gf);
            try testing.expectEqual(@as(f32, 0.0), mdiff);

            const r0 = (mlx.mlx_array_data_bfloat16(ref2) orelse return error.Unreadable)[0..n_el];
            const g0 = try alloc.dupe(u16, (mlx.mlx_array_data_bfloat16(got5) orelse return error.Unreadable)[0..n_el]);
            defer alloc.free(g0);
            try testing.expectEqualSlices(u16, r0, g0);
            for (0..16) |_| {
                var gr = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(act_q.q, dn_q, act_s, tc.dscale, rt.tiles, rt.count, rt.order, sc_a, sh_a, gt_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
                defer own.drop(&gr);
                try evalSync(gr);
                try testing.expectEqualSlices(u16, g0, (mlx.mlx_array_data_bfloat16(gr) orelse return error.Unreadable)[0..n_el]);
            }
            std.debug.print("  [DET5 {s:10}] max_abs={d:.1} exact_bit_id=yes 16rep=yes\n", .{ tc.tag, mdiff });
        }

        // Forced >65536 outlier capacity overflow must emit NaN refusal (never silent wrap/drop).
        _ = EnvWrap.setenv("TNX_MOE_S2_DET_I32", "5", 1);
        var ovf_out = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(act_q.q, dn_q, act_s, dn_s_giant, rt.tiles, rt.count, rt.order, sc_a, sh_a, gt_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
        defer own.drop(&ovf_out);
        try evalSync(ovf_out);
        const ovf_f = try readF32(ovf_out, s);
        defer alloc.free(ovf_f);
        var nan_cnt: usize = 0;
        for (ovf_f) |v| {
            if (std.math.isNan(v)) nan_cnt += 1;
        }
        try testing.expect(nan_cnt > 0);
        std.debug.print("  [DET5 ovf_refusal] nan_count={d}/{d} -> ok\n", .{ nan_cnt, ovf_f.len });
    }

    // 2. TNX_MOE_RQ_FAST=1 vs baseline MODE 26 bit-for-bit parity
    {
        const m_p: c_int = 77;
        const k_dim: c_int = 512;
        const inter: c_int = 512;
        const topk: c_int = 8;
        const e_m: c_int = 8;
        const tp: c_int = m_p * topk;
        const ig: c_int = @divExact(inter, 256);

        var x_b = try makeRandBf16(19201, &[_]c_int{ m_p, k_dim }, 0.35, s);
        defer own.drop(&x_b);
        var xq = try tnx.quantizeI8(x_b, tnx.hint8Format(k_dim).?, .x, s);
        defer xq.deinit();

        var prng = std.Random.DefaultPrng.init(19202);
        const rnd = prng.random();
        const w_qb = try alloc.alloc(i8, @intCast(e_m * (2 * inter) * k_dim));
        defer alloc.free(w_qb);
        for (w_qb) |*v| v.* = rnd.intRangeAtMost(i8, -100, 100);
        const w_sb = try alloc.alloc(f32, @intCast(e_m * (2 * inter) * @divExact(k_dim, 256)));
        defer alloc.free(w_sb);
        for (w_sb) |*v| v.* = 0.004 + rnd.float(f32) * 0.012;
        var w_gu = mlx.mlx_array_new_data(w_qb.ptr, &[_]c_int{ e_m, 2 * inter, k_dim }, 3, .int8);
        defer own.drop(&w_gu);
        var ws_gu = mlx.mlx_array_new_data(w_sb.ptr, &[_]c_int{ e_m, 2 * inter, @divExact(k_dim, 256) }, 3, .float32);
        defer own.drop(&ws_gu);

        const ib = try alloc.alloc(u32, @intCast(tp));
        defer alloc.free(ib);
        for (0..@intCast(tp)) |i| ib[i] = rnd.uintLessThan(u32, @intCast(e_m));
        var ia = mlx.mlx_array_new_data(ib.ptr, &[_]c_int{tp}, 1, .uint32);
        defer own.drop(&ia);
        var rt = try tnx.hint8_moe_fused.moeRouteTilesB256Bm(ia, tp, e_m, topk, 64, s);
        defer rt.deinit();
        try evalAllVec(&[_]mlx.mlx_array{ xq.q, xq.s, w_gu, ws_gu, rt.tiles, rt.count, rt.rmap });

        _ = EnvWrap.setenv("TNX_MOE_S1_SPLIT", "1", 1);
        _ = EnvWrap.setenv("TNX_MOE_S1_SPLIT_DIRECT", "0", 1);
        _ = EnvWrap.setenv("TNX_MOE_S1_DIRECT_FUSED", "0", 1);
        _ = EnvWrap.setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
        _ = EnvWrap.setenv("TNX_MOE_S1_SW_BF16", "1", 1);

        _ = EnvWrap.setenv("TNX_MOE_RQ_FAST", "0", 1);
        var qa_ref = try tnx.hint8_moe_fused.coopGemmStage1SwigluQuantB256Bm(xq.q, w_gu, xq.s, ws_gu, rt.tiles, rt.count, rt.rmap, tp, rt.max_tiles, inter, k_dim, true, 64, s);
        defer qa_ref.deinit();

        _ = EnvWrap.setenv("TNX_MOE_RQ_FAST", "1", 1);
        var qa_fast = try tnx.hint8_moe_fused.coopGemmStage1SwigluQuantB256Bm(xq.q, w_gu, xq.s, ws_gu, rt.tiles, rt.count, rt.rmap, tp, rt.max_tiles, inter, k_dim, true, 64, s);
        defer qa_fast.deinit();

        try evalAllVec(&[_]mlx.mlx_array{ qa_ref.q, qa_ref.s, qa_fast.q, qa_fast.s });
        const q_rf = try readF32(qa_ref.q, s);
        defer alloc.free(q_rf);
        const q_ff = try readF32(qa_fast.q, s);
        defer alloc.free(q_ff);
        try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(q_rf, q_ff));

        const n_sc: usize = @intCast(ig * tp);
        const s_ref = (mlx.mlx_array_data_float32(qa_ref.s) orelse return error.Unreadable)[0..n_sc];
        const s_fast = (mlx.mlx_array_data_float32(qa_fast.s) orelse return error.Unreadable)[0..n_sc];
        for (0..n_sc) |i| {
            try testing.expectEqual(@as(u32, @bitCast(s_ref[i])), @as(u32, @bitCast(s_fast[i])));
        }
        std.debug.print("  [MOE_RQ_FAST] q_diff=0 s_diff=0 exact_bit_id=yes\n", .{});
    }

    // 3. TNX_HC_MEGA_DB2=1 vs baseline HC_MODE=15 (BM=32, NSG=8, SK=4) exact bit-for-bit parity
    {
        const hc_cnt: c_int = 4;
        const hidden: c_int = 2048;
        const m_p: c_int = 512;
        const k_w: c_int = hc_cnt * hidden;
        const eps: f32 = 1e-6;

        var h_in = try makeRandBf16(19301, &[_]c_int{ 1, m_p, k_w }, 0.3, s);
        defer own.drop(&h_in);
        var norm_w = try makeRandBf16(19302, &[_]c_int{k_w}, 0.5, s);
        defer own.drop(&norm_w);
        var inj_w = try makeRandBf16(19303, &[_]c_int{ k_w, hc_cnt }, 0.25, s);
        defer own.drop(&inj_w);
        const dn_lw = try makeHint8Linear(19304, 256, k_w, s);
        defer {
            var lw_mut = dn_lw;
            lw_mut.deinit();
        }
        var prev_out = try makeRandBf16(19305, &[_]c_int{ 1, m_p, hidden }, 0.2, s);
        defer own.drop(&prev_out);
        var prev_inj = try makeRandBf16(19306, &[_]c_int{ 1, m_p, hc_cnt, 1 }, 0.2, s);
        defer own.drop(&prev_inj);
        try evalAllVec(&[_]mlx.mlx_array{ h_in, norm_w, inj_w, prev_out, prev_inj });

        _ = EnvWrap.setenv("TNX_HC_MEGA_FAST", "1", 1);
        _ = EnvWrap.setenv("TNX_HC_MEGA_FAST_BM", "32", 1);
        _ = EnvWrap.setenv("TNX_HC_MEGA_1PASS", "1", 1);
        _ = EnvWrap.setenv("TNX_HC_MEGA_PART_F16", "1", 1);

        _ = EnvWrap.setenv("TNX_HC_MEGA_DB2", "0", 1);
        var ref_hc = try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefill(h_in, norm_w, dn_lw.hint8.q, dn_lw.hint8.s, inj_w, prev_out, prev_inj, hc_cnt, hidden, m_p, eps, s);
        defer ref_hc.deinit();

        _ = EnvWrap.setenv("TNX_HC_MEGA_DB2", "1", 1);
        var db2_hc = try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefill(h_in, norm_w, dn_lw.hint8.q, dn_lw.hint8.s, inj_w, prev_out, prev_inj, hc_cnt, hidden, m_p, eps, s);
        defer db2_hc.deinit();

        try evalAllVec(&[_]mlx.mlx_array{ ref_hc.act_q, ref_hc.act_s, ref_hc.inj, ref_hc.h_next, db2_hc.act_q, db2_hc.act_s, db2_hc.inj, db2_hc.h_next });
        const aq_rf = try readF32(ref_hc.act_q, s);
        defer alloc.free(aq_rf);
        const aq_df = try readF32(db2_hc.act_q, s);
        defer alloc.free(aq_df);
        try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(aq_rf, aq_df));

        const as_r = (mlx.mlx_array_data_float32(ref_hc.act_s) orelse return error.Unreadable)[0..@intCast(m_p)];
        const as_d = (mlx.mlx_array_data_float32(db2_hc.act_s) orelse return error.Unreadable)[0..@intCast(m_p)];
        for (0..@intCast(m_p)) |i| {
            try testing.expectEqual(@as(u32, @bitCast(as_r[i])), @as(u32, @bitCast(as_d[i])));
        }
        const n_inj: usize = @intCast(m_p * hc_cnt);
        try testing.expectEqualSlices(
            u16,
            (mlx.mlx_array_data_bfloat16(ref_hc.inj) orelse return error.Unreadable)[0..n_inj],
            (mlx.mlx_array_data_bfloat16(db2_hc.inj) orelse return error.Unreadable)[0..n_inj],
        );
        const n_hn: usize = @intCast(m_p * k_w);
        try testing.expectEqualSlices(
            u16,
            (mlx.mlx_array_data_bfloat16(ref_hc.h_next) orelse return error.Unreadable)[0..n_hn],
            (mlx.mlx_array_data_bfloat16(db2_hc.h_next) orelse return error.Unreadable)[0..n_hn],
        );
        std.debug.print("  [HC15_DB2 M={d}] exact_bit_id=yes\n", .{m_p});
    }

    // 4. TNX_GDN_WY_V6_VCONV4=1 vs baseline WY_V6 parity & 8-repeat
    {
        const hk: c_int = 16;
        const hv: c_int = 32;
        const dk: c_int = 128;
        const dv: c_int = 128;
        const conv_dim: c_int = (2 * hk + hv) * dk;
        const value_dim: c_int = hv * dv;
        const qkv_stride: c_int = conv_dim + value_dim;
        const ab_stride: c_int = 2 * hv;

        var cw = try makeRandBf16(19401, &[_]c_int{ conv_dim, 4, 1 }, 0.15, s);
        defer own.drop(&cw);
        const al_buf = try alloc.alloc(f32, @intCast(hv));
        defer alloc.free(al_buf);
        for (al_buf, 0..) |*v, i| v.* = -0.8 - 0.05 * @as(f32, @floatFromInt(i % 8));
        var a_log = mlx.mlx_array_new_data(al_buf.ptr, &[_]c_int{hv}, 1, .float32);
        defer own.drop(&a_log);
        var dt_bias = try makeRandBf16(19402, &[_]c_int{hv}, 0.2, s);
        defer own.drop(&dt_bias);
        var q_sc = try cmm.scalarOf(1.0 / 128.0, .bfloat16, s);
        defer own.drop(&q_sc);
        var k_sc = try cmm.scalarOf(1.0 / @sqrt(128.0), .bfloat16, s);
        defer own.drop(&k_sc);
        var conv_in = try makeRandBf16(19403, &[_]c_int{ 1, 3, conv_dim }, 0.1, s);
        defer own.drop(&conv_in);
        var ssm_in = try makeRandBf16(19404, &[_]c_int{ 1, hv, dv, dk }, 0.05, s);
        defer own.drop(&ssm_in);
        try evalAllVec(&[_]mlx.mlx_array{ cw, a_log, dt_bias, q_sc, k_sc, conv_in, ssm_in });

        _ = EnvWrap.setenv("TNX_GDN_PAR", "0", 1);
        _ = EnvWrap.setenv("TNX_GDN_SERIAL_DV", "8", 1);
        _ = EnvWrap.setenv("TNX_GDN_WY_FAST", "1", 1);
        _ = EnvWrap.setenv("TNX_GDN_WY_PREP_NAX", "1", 1);
        _ = EnvWrap.setenv("MLX_SERVE_QWEN4_GDN_WY_TAIL", "1", 1);
        _ = EnvWrap.setenv("TNX_GDN_WY_V3", "0", 1);
        _ = EnvWrap.setenv("TNX_GDN_WY_V4", "0", 1);
        _ = EnvWrap.setenv("TNX_GDN_WY_V5", "0", 1);
        _ = EnvWrap.setenv("TNX_GDN_WY_V6", "1", 1);

        for ([_]c_int{ 1340, 4097 }) |seq_len| {
            var qkv = try makeRandBf16(@intCast(19500 + seq_len), &[_]c_int{ 1, seq_len, qkv_stride }, 0.15, s);
            defer own.drop(&qkv);
            var ab = try makeRandBf16(@intCast(19600 + seq_len), &[_]c_int{ 1, seq_len, ab_stride }, 0.4, s);
            defer own.drop(&ab);
            try evalAllVec(&[_]mlx.mlx_array{ qkv, ab });

            const args: tnx.qwen4.gdn_chunk.WyPreworkArgs = .{
                .qkv = qkv,
                .qkv_off = 0,
                .qkv_stride = qkv_stride,
                .a = ab,
                .a_off = 0,
                .a_stride = ab_stride,
                .b = ab,
                .b_off = hv,
                .b_stride = ab_stride,
                .A_log = a_log,
                .dt_bias = dt_bias,
                .conv_state = conv_in,
                .conv_w = cw,
                .q_scale = q_sc,
                .k_scale = k_sc,
                .qk_eps = 1e-6,
                .ssm_in = ssm_in,
                .hk = hk,
                .hv = hv,
                .out_dtype = .bfloat16,
                .has_conv_init = true,
                .has_ssm_init = true,
            };

            _ = EnvWrap.setenv("TNX_GDN_WY_V6_VCONV4", "0", 1);
            var ref_out = (try tnx.qwen4.gdn_chunk.gdnChunkWyPreworkPrefill(args, s)).?;
            defer ref_out.deinit();
            try evalAllVec(&[_]mlx.mlx_array{ ref_out.y, ref_out.ssm_state, ref_out.conv_state });

            _ = EnvWrap.setenv("TNX_GDN_WY_V6_VCONV4", "1", 1);
            var vc4_out = (try tnx.qwen4.gdn_chunk.gdnChunkWyPreworkPrefill(args, s)).?;
            defer vc4_out.deinit();
            try evalAllVec(&[_]mlx.mlx_array{ vc4_out.y, vc4_out.ssm_state, vc4_out.conv_state });

            const ry = try readF32(ref_out.y, s);
            defer alloc.free(ry);
            const vy = try readF32(vc4_out.y, s);
            defer alloc.free(vy);
            const rs = try readF32(ref_out.ssm_state, s);
            defer alloc.free(rs);
            const vs = try readF32(vc4_out.ssm_state, s);
            defer alloc.free(vs);

            const cy = cosine(ry, vy);
            const cs = cosine(rs, vs);
            const dy = maxAbsDiff(ry, vy);
            const ds = maxAbsDiff(rs, vs);
            try testing.expect(cy >= 0.99999);
            try testing.expect(cs >= 0.99999);

            const n_y: usize = @intCast(seq_len * hv * dv);
            const n_s: usize = @intCast(hv * dv * dk);
            const y0 = try alloc.dupe(u16, (mlx.mlx_array_data_bfloat16(vc4_out.y) orelse return error.Unreadable)[0..n_y]);
            defer alloc.free(y0);
            const s0 = try alloc.dupe(u16, (mlx.mlx_array_data_bfloat16(vc4_out.ssm_state) orelse return error.Unreadable)[0..n_s]);
            defer alloc.free(s0);
            for (0..8) |_| {
                var r_out = (try tnx.qwen4.gdn_chunk.gdnChunkWyPreworkPrefill(args, s)).?;
                defer r_out.deinit();
                try evalAllVec(&[_]mlx.mlx_array{ r_out.y, r_out.ssm_state });
                try testing.expectEqualSlices(u16, y0, (mlx.mlx_array_data_bfloat16(r_out.y) orelse return error.Unreadable)[0..n_y]);
                try testing.expectEqualSlices(u16, s0, (mlx.mlx_array_data_bfloat16(r_out.ssm_state) orelse return error.Unreadable)[0..n_s]);
            }
            std.debug.print("  [GDN_VCONV4 S={d}] cos_y={d:.7} (diff={e:.2}) cos_s={d:.7} (diff={e:.2}) 8rep=yes\n", .{ seq_len, cy, dy, cs, ds });
        }
    }

    // 5. Dflash2State.appendContextWithFullLen pre-trimmed vs full appendContext exact bit-identity
    {
        const hid: c_int = 256;
        const kv_h: c_int = 2;
        const hd: c_int = 64;
        const kv_dim: c_int = kv_h * hd;
        const win: c_int = 64;
        const full_s: c_int = 96;

        const df_cfg: dflash2.Dflash2Config = .{
            .hidden_size = @intCast(hid),
            .num_hidden_layers = 1,
            .num_attention_heads = 4,
            .num_key_value_heads = @intCast(kv_h),
            .head_dim = @intCast(hd),
            .intermediate_size = 512,
            .sliding_window = @intCast(win),
            .num_target_layers = 2,
        };
        const fc_w = try makeHint8Linear(19701, hid, 2 * hid, s);
        const kv_w = try makeHint8Linear(19702, 2 * kv_dim, hid, s);
        const h_norm = try makeRandBf16(19703, &[_]c_int{hid}, 0.5, s);
        const k_norm = try makeRandBf16(19704, &[_]c_int{hd}, 0.5, s);
        try evalAllVec(&[_]mlx.mlx_array{ h_norm, k_norm });

        var layers_arr = [_]dflash2.Dflash2Layer{.{
            .input_layernorm = .{},
            .post_attention_layernorm = .{},
            .qkv_proj = .{ .bf16 = .{} },
            .kv_proj = kv_w,
            .o_proj = .{ .bf16 = .{} },
            .q_norm = .{},
            .k_norm = k_norm,
            .gate_up_proj = .{ .bf16 = .{} },
            .mlp_down = .{ .bf16 = .{} },
        }};
        var df_w: dflash2.Dflash2Weights = .{
            .allocator = alloc,
            .config = df_cfg,
            .s = s,
            .fc = fc_w,
            .hidden_norm = h_norm,
            .norm = .{},
            .layers = &layers_arr,
        };
        defer {
            var fc_m = df_w.fc;
            fc_m.deinit();
            var kv_m = df_w.layers[0].kv_proj;
            kv_m.deinit();
            own.drop(&df_w.hidden_norm);
            own.drop(&df_w.layers[0].k_norm);
        }

        var c0 = try makeRandBf16(19705, &[_]c_int{ 1, full_s, hid }, 0.3, s);
        defer own.drop(&c0);
        var c1 = try makeRandBf16(19706, &[_]c_int{ 1, full_s, hid }, 0.3, s);
        defer own.drop(&c1);
        var c0_tail = mlx.mlx_array_new();
        defer own.drop(&c0_tail);
        try mlx.check(mlx.mlx_slice(&c0_tail, c0, &[_]c_int{ 0, full_s - win, 0 }, 3, &[_]c_int{ 1, full_s, hid }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        var c1_tail = mlx.mlx_array_new();
        defer own.drop(&c1_tail);
        try mlx.check(mlx.mlx_slice(&c1_tail, c1, &[_]c_int{ 0, full_s - win, 0 }, 3, &[_]c_int{ 1, full_s, hid }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        try evalAllVec(&[_]mlx.mlx_array{ c0, c1, c0_tail, c1_tail });

        var st_full = try dflash2.Dflash2State.init(alloc, &df_w);
        defer st_full.deinit();
        try st_full.appendContext(&df_w, &[_]mlx.mlx_array{ c0, c1 }, 0);
        try evalAllVec(&[_]mlx.mlx_array{ st_full.layers[0].k_buf.get(), st_full.layers[0].v_buf.get() });

        var st_trim = try dflash2.Dflash2State.init(alloc, &df_w);
        defer st_trim.deinit();
        try st_trim.appendContextWithFullLen(&df_w, &[_]mlx.mlx_array{ c0_tail, c1_tail }, 0, @intCast(full_s));
        try evalAllVec(&[_]mlx.mlx_array{ st_trim.layers[0].k_buf.get(), st_trim.layers[0].v_buf.get() });

        try testing.expectEqual(st_full.ctx_len, st_trim.ctx_len);
        try testing.expectEqual(st_full.head, st_trim.head);
        try testing.expectEqual(st_full.base_pos, st_trim.base_pos);
        const n_kv: usize = @intCast(kv_h * win * hd);
        try testing.expectEqualSlices(
            u16,
            (mlx.mlx_array_data_bfloat16(st_full.layers[0].k_buf.get()) orelse return error.Unreadable)[0..n_kv],
            (mlx.mlx_array_data_bfloat16(st_trim.layers[0].k_buf.get()) orelse return error.Unreadable)[0..n_kv],
        );
        try testing.expectEqualSlices(
            u16,
            (mlx.mlx_array_data_bfloat16(st_full.layers[0].v_buf.get()) orelse return error.Unreadable)[0..n_kv],
            (mlx.mlx_array_data_bfloat16(st_trim.layers[0].v_buf.get()) orelse return error.Unreadable)[0..n_kv],
        );
        std.debug.print("  [DF2 pretrim] ctx_len={d} base_pos={d} exact_bit_id=yes\n", .{ st_trim.ctx_len, st_trim.base_pos });
    }
}

test "gpu-q4h8: w17g2_batch2 parity and repeat" {
    if (mlx.noGpuBackend() or !tnx.nax()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;
    const EnvWrap = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const envs = [_][*:0]const u8{
        "TNX_HC_UP_CFG",
        "TNX_HC_UP_V2",
        "TNX_HC_UP_FAST",
        "TNX_HC_UP_HTILE",
        "TNX_HC_UP_SWZ",
        "TNX_HC_MEGA_FAST",
        "TNX_HC_MEGA_FAST_BM",
        "TNX_HC_MEGA_1PASS",
        "TNX_HC_MEGA_PART_F16",
        "TNX_MOE_S1_DIRECT_FUSED",
        "TNX_MOE_S1_SPLIT",
        "TNX_MOE_S1_SPLIT_DIRECT",
        "TNX_MOE_EXPERT_PERSIST",
        "TNX_MOE_S1_SW_BF16",
        "TNX_QSA_K21_MODE",
        "TNX_QSA_PAIRED_NAX",
        "TNX_QSA_ADAPTIVE_PAIR",
        "TNX_QSA_GROUP4",
    };
    var prev: [envs.len]?[*:0]const u8 = undefined;
    for (envs, 0..) |nm, idx| prev[idx] = std.c.getenv(nm);
    defer {
        for (envs, 0..) |nm, idx| {
            if (prev[idx]) |v| _ = EnvWrap.setenv(nm, v, 1) else _ = EnvWrap.unsetenv(nm);
        }
    }

    // 1. HC_MODE=6 CFG=7 (16x256 NSG=8) & CFG=8 (32x256 NSG=8) vs CFG=0 parity & 8-rep
    {
        std.debug.print("=== W17G2_2 HC6 CFG=7/8, MoE M37 PIPE=2, QSA K21 M14/15 ===\n", .{});
        const hc_cnt: c_int = 4;
        const hidden: c_int = 2048;
        const k_w: c_int = hc_cnt * hidden;
        const eps: f32 = 1e-6;

        var norm_w = try makeRandBf16(19801, &[_]c_int{k_w}, 0.5, s);
        defer own.drop(&norm_w);
        const dn_lw = try makeHint8Linear(19802, 256, k_w, s);
        defer {
            var lw_m = dn_lw;
            lw_m.deinit();
        }
        const up_lw = try makeHint8Linear(19803, k_w, 256, s);
        defer {
            var lw_u = up_lw;
            lw_u.deinit();
        }
        try evalAllVec(&[_]mlx.mlx_array{norm_w});

        _ = EnvWrap.setenv("TNX_HC_MEGA_FAST", "1", 1);
        _ = EnvWrap.setenv("TNX_HC_MEGA_FAST_BM", "32", 1);
        _ = EnvWrap.setenv("TNX_HC_MEGA_1PASS", "1", 1);
        _ = EnvWrap.setenv("TNX_HC_MEGA_PART_F16", "1", 1);
        _ = EnvWrap.setenv("TNX_HC_UP_V2", "1", 1);
        _ = EnvWrap.setenv("TNX_HC_UP_FAST", "0", 1);
        _ = EnvWrap.setenv("TNX_HC_UP_HTILE", "0", 1);
        _ = EnvWrap.setenv("TNX_HC_UP_SWZ", "1", 1);

        for ([_]c_int{ 512, 1340 }) |m_p| {
            var h_in = try makeRandBf16(@intCast(19810 + m_p), &[_]c_int{ 1, m_p, k_w }, 0.3, s);
            defer own.drop(&h_in);
            try evalSync(h_in);
            var md = try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefill(h_in, norm_w, dn_lw.hint8.q, dn_lw.hint8.s, null, null, null, hc_cnt, hidden, m_p, eps, s);
            defer md.deinit();
            try evalAllVec(&[_]mlx.mlx_array{ md.act_q, md.act_s, md.inv_rms });

            _ = EnvWrap.setenv("TNX_HC_UP_CFG", "0", 1);
            var ref0 = try tnx.qwen4.hc.hcUpMixPrefillFromH(md.act_q, md.act_s, up_lw.hint8.q, up_lw.hint8.s, h_in, norm_w, md.inv_rms, hc_cnt, hidden, m_p, s);
            defer own.drop(&ref0);
            try evalSync(ref0);
            const rf = try readF32(ref0, s);
            defer alloc.free(rf);

            for ([_][:0]const u8{ "7", "8" }) |cfg_s| {
                _ = EnvWrap.setenv("TNX_HC_UP_CFG", cfg_s.ptr, 1);
                var got = try tnx.qwen4.hc.hcUpMixPrefillFromH(md.act_q, md.act_s, up_lw.hint8.q, up_lw.hint8.s, h_in, norm_w, md.inv_rms, hc_cnt, hidden, m_p, s);
                defer own.drop(&got);
                try evalSync(got);

                const gf = try readF32(got, s);
                defer alloc.free(gf);
                const c_val = cosine(rf, gf);
                const d_val = maxAbsDiff(rf, gf);
                try testing.expect(c_val >= 0.999999);

                const n_el: usize = @intCast(m_p * hidden);
                const g0 = try alloc.dupe(u16, (mlx.mlx_array_data_bfloat16(got) orelse return error.Unreadable)[0..n_el]);
                defer alloc.free(g0);
                for (0..8) |_| {
                    var gr = try tnx.qwen4.hc.hcUpMixPrefillFromH(md.act_q, md.act_s, up_lw.hint8.q, up_lw.hint8.s, h_in, norm_w, md.inv_rms, hc_cnt, hidden, m_p, s);
                    defer own.drop(&gr);
                    try evalSync(gr);
                    try testing.expectEqualSlices(u16, g0, (mlx.mlx_array_data_bfloat16(gr) orelse return error.Unreadable)[0..n_el]);
                }
                std.debug.print("  [HC6 CFG={s} M={d:4}] cos={d:.7} max_abs={e:.2} 8rep=yes\n", .{ cfg_s, m_p, c_val, d_val });
            }
        }
    }

    // 2. MoE MODE 37 PIPE (TNX_MOE_S1_DIRECT_FUSED=2) vs MODE 36 (TNX_MOE_S1_SPLIT_DIRECT=1)
    {
        const m_p: c_int = 128;
        const k_dim: c_int = 2048;
        const inter: c_int = 512;
        const topk: c_int = 8;
        const e_m: c_int = 8;
        const tp: c_int = m_p * topk;
        const ig: c_int = @divExact(inter, 256);

        var x_b = try makeRandBf16(19901, &[_]c_int{ m_p, k_dim }, 0.35, s);
        defer own.drop(&x_b);
        var xq = try tnx.quantizeI8(x_b, tnx.hint8Format(k_dim).?, .x, s);
        defer xq.deinit();

        var prng = std.Random.DefaultPrng.init(19902);
        const rnd = prng.random();
        const w_qb = try alloc.alloc(i8, @intCast(e_m * (2 * inter) * k_dim));
        defer alloc.free(w_qb);
        for (w_qb) |*v| v.* = rnd.intRangeAtMost(i8, -100, 100);
        const w_sb = try alloc.alloc(f32, @intCast(e_m * (2 * inter) * @divExact(k_dim, 256)));
        defer alloc.free(w_sb);
        for (w_sb) |*v| v.* = 0.004 + rnd.float(f32) * 0.012;
        var w_gu = mlx.mlx_array_new_data(w_qb.ptr, &[_]c_int{ e_m, 2 * inter, k_dim }, 3, .int8);
        defer own.drop(&w_gu);
        var ws_gu = mlx.mlx_array_new_data(w_sb.ptr, &[_]c_int{ e_m, 2 * inter, @divExact(k_dim, 256) }, 3, .float32);
        defer own.drop(&ws_gu);

        const ib = try alloc.alloc(u32, @intCast(tp));
        defer alloc.free(ib);
        for (0..@intCast(tp)) |i| ib[i] = rnd.uintLessThan(u32, @intCast(e_m));
        var ia = mlx.mlx_array_new_data(ib.ptr, &[_]c_int{tp}, 1, .uint32);
        defer own.drop(&ia);
        var rt = try tnx.hint8_moe_fused.moeRouteTilesB256Bm(ia, tp, e_m, topk, 64, s);
        defer rt.deinit();
        try evalAllVec(&[_]mlx.mlx_array{ xq.q, xq.s, w_gu, ws_gu, rt.tiles, rt.count, rt.rmap });

        _ = EnvWrap.setenv("TNX_MOE_S1_SPLIT", "1", 1);
        _ = EnvWrap.setenv("TNX_MOE_S1_SPLIT_DIRECT", "1", 1);
        _ = EnvWrap.setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
        _ = EnvWrap.setenv("TNX_MOE_S1_SW_BF16", "1", 1);

        _ = EnvWrap.setenv("TNX_MOE_S1_DIRECT_FUSED", "0", 1);
        var qa_ref = try tnx.hint8_moe_fused.coopGemmStage1SwigluQuantB256Bm(xq.q, w_gu, xq.s, ws_gu, rt.tiles, rt.count, rt.rmap, tp, rt.max_tiles, inter, k_dim, true, 64, s);
        defer qa_ref.deinit();

        _ = EnvWrap.setenv("TNX_MOE_S1_DIRECT_FUSED", "2", 1);
        var qa_pipe = try tnx.hint8_moe_fused.coopGemmStage1SwigluQuantB256Bm(xq.q, w_gu, xq.s, ws_gu, rt.tiles, rt.count, rt.rmap, tp, rt.max_tiles, inter, k_dim, true, 64, s);
        defer qa_pipe.deinit();

        try evalAllVec(&[_]mlx.mlx_array{ qa_ref.q, qa_ref.s, qa_pipe.q, qa_pipe.s });
        const q_rf = try readF32(qa_ref.q, s);
        defer alloc.free(q_rf);
        const q_pf = try readF32(qa_pipe.q, s);
        defer alloc.free(q_pf);
        const n_sc: usize = @intCast(ig * tp);
        const s_ref = (mlx.mlx_array_data_float32(qa_ref.s) orelse return error.Unreadable)[0..n_sc];
        const s_pipe = (mlx.mlx_array_data_float32(qa_pipe.s) orelse return error.Unreadable)[0..n_sc];
        var s_diff_max: f32 = 0.0;
        for (0..n_sc) |i| s_diff_max = @max(s_diff_max, @abs(s_ref[i] - s_pipe[i]));
        const q_cos = cosine(q_rf, q_pf);
        try testing.expect(q_cos >= 0.99999);

        const s_ref0 = try alloc.dupe(u32, @as([*]const u32, @ptrCast(s_pipe.ptr))[0..n_sc]);
        defer alloc.free(s_ref0);
        for (0..8) |_| {
            var qa_rep = try tnx.hint8_moe_fused.coopGemmStage1SwigluQuantB256Bm(xq.q, w_gu, xq.s, ws_gu, rt.tiles, rt.count, rt.rmap, tp, rt.max_tiles, inter, k_dim, true, 64, s);
            defer qa_rep.deinit();
            try evalAllVec(&[_]mlx.mlx_array{ qa_rep.q, qa_rep.s });
            const sr = @as([*]const u32, @ptrCast(mlx.mlx_array_data_float32(qa_rep.s) orelse return error.Unreadable))[0..n_sc];
            try testing.expectEqualSlices(u32, s_ref0, sr);
        }
        std.debug.print("  [M37_PIPE=2] q_cos={d:.7} max_s_diff={e:.2} 8rep=yes\n", .{ q_cos, s_diff_max });
    }

    // 3. QSA K21_MODE=14 (<=8KB + PIPE) & K21_MODE=15 (M11 + PIPE) vs K21_MODE=11
    {
        const m_p: c_int = 512;
        const kv_len: c_int = 4096;
        const n_h: c_int = 16;
        const kv_h: c_int = 2;
        const hd: c_int = 256;
        const topk: c_int = 512;
        const a_scale: f32 = 1.0 / 16.0;
        const q_off: c_int = kv_len - m_p;

        var q_attn = try makeRandBf16(20001, &[_]c_int{ 1, n_h, m_p, hd }, 0.25, s);
        defer own.drop(&q_attn);
        var k_cache = try makeRandBf16(20002, &[_]c_int{ 1, kv_h, kv_len, hd }, 0.25, s);
        defer own.drop(&k_cache);
        var v_cache = try makeRandBf16(20003, &[_]c_int{ 1, kv_h, kv_len, hd }, 0.25, s);
        defer own.drop(&v_cache);

        // Two block schedules: paired (adjacent rows share blocks 0..511 -> union=512 <= 800) and unpaired (union=1024 -> fallback).
        const bl_pair_buf = try alloc.alloc(i32, @intCast(m_p * topk));
        defer alloc.free(bl_pair_buf);
        const bl_unpair_buf = try alloc.alloc(i32, @intCast(m_p * topk));
        defer alloc.free(bl_unpair_buf);
        for (0..@intCast(m_p)) |r| {
            const half_shift: i32 = if ((r & 1) == 1) 512 else 0;
            for (0..@intCast(topk)) |bi| {
                bl_pair_buf[r * @as(usize, @intCast(topk)) + bi] = @intCast(bi);
                bl_unpair_buf[r * @as(usize, @intCast(topk)) + bi] = @as(i32, @intCast(bi)) + half_shift;
            }
        }
        var bl_pair = mlx.mlx_array_new_data(bl_pair_buf.ptr, &[_]c_int{ 1, m_p, topk }, 3, .int32);
        defer own.drop(&bl_pair);
        var bl_unpair = mlx.mlx_array_new_data(bl_unpair_buf.ptr, &[_]c_int{ 1, m_p, topk }, 3, .int32);
        defer own.drop(&bl_unpair);
        try evalAllVec(&[_]mlx.mlx_array{ q_attn, k_cache, v_cache, bl_pair, bl_unpair });

        _ = EnvWrap.setenv("TNX_QSA_PAIRED_NAX", "1", 1);
        _ = EnvWrap.setenv("TNX_QSA_GROUP4", "0", 1);

        const n_out: usize = @intCast(n_h * m_p * hd);
        for ([_]struct { tag: []const u8, bl: mlx.mlx_array, adapt: [:0]const u8 }{
            .{ .tag = "paired", .bl = bl_pair, .adapt = "0" },
            .{ .tag = "unpaired", .bl = bl_unpair, .adapt = "1" },
        }) |qc| {
            _ = EnvWrap.setenv("TNX_QSA_ADAPTIVE_PAIR", qc.adapt.ptr, 1);
            _ = EnvWrap.setenv("TNX_QSA_K21_MODE", "11", 1);
            var ref_o = try tnx.qsa.qsaGatherSdpaPrefillI8(q_attn, k_cache, v_cache, qc.bl, q_off, 4, a_scale, s);
            defer own.drop(&ref_o);
            try evalSync(ref_o);
            const rf = try readF32(ref_o, s);
            defer alloc.free(rf);

            for ([_][:0]const u8{ "14", "15" }) |km| {
                _ = EnvWrap.setenv("TNX_QSA_K21_MODE", km.ptr, 1);
                var got_o = try tnx.qsa.qsaGatherSdpaPrefillI8(q_attn, k_cache, v_cache, qc.bl, q_off, 4, a_scale, s);
                defer own.drop(&got_o);
                try evalSync(got_o);

                const gf = try readF32(got_o, s);
                defer alloc.free(gf);
                const c_val = cosine(rf, gf);
                const d_val = maxAbsDiff(rf, gf);
                try testing.expect(c_val >= 0.999999);

                const g0 = try alloc.dupe(u16, (mlx.mlx_array_data_bfloat16(got_o) orelse return error.Unreadable)[0..n_out]);
                defer alloc.free(g0);
                for (0..8) |_| {
                    var gr = try tnx.qsa.qsaGatherSdpaPrefillI8(q_attn, k_cache, v_cache, qc.bl, q_off, 4, a_scale, s);
                    defer own.drop(&gr);
                    try evalSync(gr);
                    try testing.expectEqualSlices(u16, g0, (mlx.mlx_array_data_bfloat16(gr) orelse return error.Unreadable)[0..n_out]);
                }
                std.debug.print("  [QSA K21_MODE={s} {s:8}] cos={d:.7} max_abs={e:.2} 8rep=yes\n", .{ km, qc.tag, c_val, d_val });
            }
        }
    }
}

test "gpu-q4h8: w17h_gemm_race Qwen4 M=17724 dense HINT8 tile race and bit-exact parity" {
    if (mlx.noGpuBackend() or !tnx.nax()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;
    const race_full = std.c.getenv("QWEN4_W17H_RACE") != null;
    const m_test: c_int = if (race_full) 17724 else 1024;
    const n_iters: usize = if (race_full) 5 else 2;

    const ShapeSpec = struct { name: []const u8, n: c_int, k: c_int, layers: usize };
    const shapes = [_]ShapeSpec{
        .{ .name = "gdn_qkvz", .n = 12288, .k = 2048, .layers = 30 },
        .{ .name = "attn_qkvi", .n = 9856, .k = 2048, .layers = 10 },
        .{ .name = "out_o_proj", .n = 2048, .k = 4096, .layers = 40 },
        .{ .name = "shared_gu", .n = 1024, .k = 2048, .layers = 40 },
        .{ .name = "shared_dn", .n = 2048, .k = 512, .layers = 40 },
        .{ .name = "ple_jkv", .n = 10240, .k = 1024, .layers = 20 },
    };

    const CandSpec = struct { label: []const u8, bm: c_int, bn: c_int, nsg: c_int, swz: c_int, two: bool };
    const cands = [_]CandSpec{
        .{ .label = "128x64_n8_s3_1d", .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false },
        .{ .label = "128x64_n8_s3_2d", .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = true },
        .{ .label = "128x64_n8_s4_1d", .bm = 128, .bn = 64, .nsg = 8, .swz = 4, .two = false },
        .{ .label = "128x64_n8_s4_2d", .bm = 128, .bn = 64, .nsg = 8, .swz = 4, .two = true },
        .{ .label = "64x128_n8_s3_1d", .bm = 64, .bn = 128, .nsg = 8, .swz = 3, .two = false },
        .{ .label = "64x128_n8_s3_2d", .bm = 64, .bn = 128, .nsg = 8, .swz = 3, .two = true },
        .{ .label = "64x128_n8_s4_1d", .bm = 64, .bn = 128, .nsg = 8, .swz = 4, .two = false },
        .{ .label = "64x128_n8_s4_2d", .bm = 64, .bn = 128, .nsg = 8, .swz = 4, .two = true },
        .{ .label = "128x128_n16_s3_1d", .bm = 128, .bn = 128, .nsg = 16, .swz = 3, .two = false },
        .{ .label = "128x128_n16_s3_2d", .bm = 128, .bn = 128, .nsg = 16, .swz = 3, .two = true },
        .{ .label = "128x128_n16_s4_2d", .bm = 128, .bn = 128, .nsg = 16, .swz = 4, .two = true },
        .{ .label = "256x64_n8_s3_1d", .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false },
        .{ .label = "256x64_n16_s3_2d", .bm = 256, .bn = 64, .nsg = 16, .swz = 3, .two = true },
    };

    std.debug.print("=== W17H Dense HINT8 Tile Race (M={d}) ===\n", .{m_test});
    var total_base_ms: f64 = 0;
    var total_best_ms: f64 = 0;
    var best_idx_per_shape: [shapes.len]usize = undefined;

    for (shapes, 0..) |sh, si| {
        const fmt = tnx.hint8Format(@intCast(sh.k)).?;
        var x_bf = try makeRandBf16(@intCast(21000 + si), &[_]c_int{ m_test, sh.k }, 0.25, s);
        defer own.drop(&x_bf);
        var qx = try tnx.quantizeI8(x_bf, fmt, .x, s);
        defer qx.deinit();
        var lw = try makeHint8Linear(@intCast(21100 + si), sh.n, sh.k, s);
        defer lw.deinit();
        try evalAllVec(&[_]mlx.mlx_array{ qx.q, qx.s });
        const hw = &lw.hint8;

        const base_cfg = tnx.blockConfigFor(fmt, m_test, sh.n, sh.k).?;
        var y_ref = try tnx.gemmI8Block(qx.q, hw.q, qx.s, hw.s, base_cfg, .bfloat16, s);
        defer own.drop(&y_ref);
        try evalSync(y_ref);
        const ref_u16 = (mlx.mlx_array_data_bfloat16(y_ref) orelse return error.Unreadable)[0..@intCast(@as(usize, @intCast(m_test)) * @as(usize, @intCast(sh.n)))];
        const ref_copy = try alloc.dupe(u16, ref_u16);
        defer alloc.free(ref_copy);

        // Time base_cfg
        var base_best_ms: f64 = 1e9;
        for (0..n_iters) |_| {
            const t0 = nowNs();
            var yb = try tnx.gemmI8Block(qx.q, hw.q, qx.s, hw.s, base_cfg, .bfloat16, s);
            defer own.drop(&yb);
            try evalSync(yb);
            const dt = @as(f64, @floatFromInt(nowNs() - t0)) / 1_000_000.0;
            if (dt < base_best_ms) base_best_ms = dt;
        }
        total_base_ms += base_best_ms * @as(f64, @floatFromInt(sh.layers));

        const flops = 2.0 * @as(f64, @floatFromInt(m_test)) * @as(f64, @floatFromInt(sh.n)) * @as(f64, @floatFromInt(sh.k));
        std.debug.print("  [shape {s:10} N={d:5} K={d:4} x{d:2}] BASE({d}x{d}_n{d}_s{d}_2d={d}): {d:.3}ms ({d:.1} TF/s, tot={d:.2}ms)\n", .{
            sh.name,
            sh.n,
            sh.k,
            sh.layers,
            base_cfg.bm,
            base_cfg.bn,
            base_cfg.nsg,
            base_cfg.swz,
            @intFromBool(base_cfg.two),
            base_best_ms,
            flops / (base_best_ms * 1e9),
            base_best_ms * @as(f64, @floatFromInt(sh.layers)),
        });

        var best_ms: f64 = base_best_ms;
        var best_ci: usize = 0;
        var found_cand = false;

        for (cands, 0..) |cand, ci| {
            const raw_cfg: tnx.tune.Config = .{
                .mode = 2,
                .bm = cand.bm,
                .bn = cand.bn,
                .nsg = cand.nsg,
                .swz = cand.swz,
                .two = cand.two,
            };
            const cfg = tnx.tune.withFormat(raw_cfg, fmt).?;
            var y_c = try tnx.gemmI8Block(qx.q, hw.q, qx.s, hw.s, cfg, .bfloat16, s);
            defer own.drop(&y_c);
            try evalSync(y_c);
            const got_u16 = (mlx.mlx_array_data_bfloat16(y_c) orelse return error.Unreadable)[0..ref_copy.len];
            try testing.expectEqualSlices(u16, ref_copy, got_u16);

            var c_min_ms: f64 = 1e9;
            for (0..n_iters) |_| {
                const t0 = nowNs();
                var yt = try tnx.gemmI8Block(qx.q, hw.q, qx.s, hw.s, cfg, .bfloat16, s);
                defer own.drop(&yt);
                try evalSync(yt);
                const dt = @as(f64, @floatFromInt(nowNs() - t0)) / 1_000_000.0;
                if (dt < c_min_ms) c_min_ms = dt;
            }
            if (!found_cand or c_min_ms < best_ms) {
                best_ms = c_min_ms;
                best_ci = ci;
                found_cand = true;
            }
            std.debug.print("    {s:18}: {d:.3}ms ({d:.1} TF/s, tot={d:.2}ms) bit_exact=yes\n", .{
                cand.label,
                c_min_ms,
                flops / (c_min_ms * 1e9),
                c_min_ms * @as(f64, @floatFromInt(sh.layers)),
            });
        }
        best_idx_per_shape[si] = best_ci;
        total_best_ms += best_ms * @as(f64, @floatFromInt(sh.layers));
    }
    std.debug.print("  TOTAL BASE={d:.2}ms vs BEST={d:.2}ms (save={d:.2}ms) | OVR=", .{ total_base_ms, total_best_ms, total_base_ms - total_best_ms });
    for (shapes, 0..) |sh, si| {
        const bc = cands[best_idx_per_shape[si]];
        std.debug.print("{s}{d},{d},{d},{d},{d},{d},{d}", .{
            if (si == 0) "" else ";",
            sh.n,
            sh.k,
            bc.bm,
            bc.bn,
            bc.nsg,
            bc.swz,
            @intFromBool(bc.two),
        });
    }
    std.debug.print("\n", .{});
}

test "gpu-q4h8: w17h_hc_upq_nomix HC_MODE=6 WRITE_MIXED=0 CFG=4/5/6 parity 8-repeat and timing" {
    if (mlx.noGpuBackend() or !tnx.nax()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;
    const EnvWrap = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const envs = [_][*:0]const u8{
        "TNX_HC_MEGA_FAST",
        "TNX_HC_MEGA_FAST_BM",
        "TNX_HC_MEGA_1PASS",
        "TNX_HC_MEGA_PART_F16",
        "TNX_HC_UP_V2",
        "TNX_HC_UP_FAST",
        "TNX_HC_UP_HTILE",
        "TNX_HC_UP_SWZ",
        "TNX_HC_UP_CFG",
        "TNX_HC_UPQ_CFG",
        "TNX_HC_UP_Q_HTILE",
        "TNX_HC_UP_Q_BM",
        "TNX_HC_UP_Q_HT_ROWS",
        "TNX_HC_UP_Q_OT_ROWS",
        "TNX_HC_UP_Q_SWZ",
        "TNX_HC_UP_Q_NSG",
    };
    var prev: [envs.len]?[*:0]const u8 = undefined;
    for (envs, 0..) |nm, idx| prev[idx] = std.c.getenv(nm);
    defer {
        for (envs, 0..) |nm, idx| {
            if (prev[idx]) |v| _ = EnvWrap.setenv(nm, v, 1) else _ = EnvWrap.unsetenv(nm);
        }
    }

    _ = EnvWrap.setenv("TNX_HC_MEGA_FAST", "1", 1);
    _ = EnvWrap.setenv("TNX_HC_MEGA_FAST_BM", "32", 1);
    _ = EnvWrap.setenv("TNX_HC_MEGA_1PASS", "1", 1);
    _ = EnvWrap.setenv("TNX_HC_MEGA_PART_F16", "1", 1);
    _ = EnvWrap.setenv("TNX_HC_UP_V2", "1", 1);
    _ = EnvWrap.setenv("TNX_HC_UP_FAST", "0", 1);
    _ = EnvWrap.setenv("TNX_HC_UP_HTILE", "0", 1);
    _ = EnvWrap.setenv("TNX_HC_UP_SWZ", "1", 1);
    _ = EnvWrap.setenv("TNX_HC_UP_CFG", "0", 1);

    const hc_cnt: c_int = 4;
    const hidden: c_int = 2048;
    const k_w: c_int = hc_cnt * hidden;
    const nb = @divExact(hidden, 256);
    const eps: f32 = 1e-6;
    const fmt_2k = tnx.hint8Format(@intCast(hidden)).?;

    var norm_w = try makeRandBf16(22001, &[_]c_int{k_w}, 0.5, s);
    defer own.drop(&norm_w);
    const dn_lw = try makeHint8Linear(22002, 256, k_w, s);
    defer {
        var lw_d = dn_lw;
        lw_d.deinit();
    }
    const up_lw = try makeHint8Linear(22003, k_w, 256, s);
    defer {
        var lw_u = up_lw;
        lw_u.deinit();
    }
    const test_w = try makeHint8Linear(22004, hidden, hidden, s);
    defer {
        var lw_t = test_w;
        lw_t.deinit();
    }
    try evalSync(norm_w);

    std.debug.print("=== W17H HC_MODE=6 WRITE_MIXED=0 CFG=4/5/6 Parity & Timing ===\n", .{});
    for ([_]c_int{ 257, 2048 }) |m_p| {
        var h_in = try makeRandBf16(@intCast(22100 + m_p), &[_]c_int{ 1, m_p, k_w }, 0.3, s);
        defer own.drop(&h_in);
        try evalSync(h_in);
        var md = try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefill(h_in, norm_w, dn_lw.hint8.q, dn_lw.hint8.s, null, null, null, hc_cnt, hidden, m_p, eps, s);
        defer md.deinit();
        try evalAllVec(&[_]mlx.mlx_array{ md.act_q, md.act_s, md.inv_rms });

        var mix_ref = try tnx.qwen4.hc.hcUpMixPrefillFromH(md.act_q, md.act_s, up_lw.hint8.q, up_lw.hint8.s, h_in, norm_w, md.inv_rms, hc_cnt, hidden, m_p, s);
        defer own.drop(&mix_ref);
        var mix_2d = mlx.mlx_array_new();
        defer own.drop(&mix_2d);
        try mlx.check(mlx.mlx_reshape(&mix_2d, mix_ref, &[_]c_int{ m_p, hidden }, 2, s));
        var qa_ref = try tnx.quantizeI8(mix_2d, fmt_2k, .x, s);
        defer qa_ref.deinit();
        const cfg_gemm = tnx.blockConfigFor(fmt_2k, m_p, hidden, hidden).?;
        var y_ref = try tnx.gemmI8Block(qa_ref.q, test_w.hint8.q, qa_ref.s, test_w.hint8.s, cfg_gemm, .bfloat16, s);
        defer own.drop(&y_ref);
        try evalAllVec(&[_]mlx.mlx_array{ mix_ref, qa_ref.q, qa_ref.s, y_ref });

        const ref_qf = try readF32(qa_ref.q, s);
        defer alloc.free(ref_qf);
        const ref_sf = (mlx.mlx_array_data_float32(qa_ref.s) orelse return error.Unreadable)[0..@intCast(nb * m_p)];
        const ref_yf = try readF32(y_ref, s);
        defer alloc.free(ref_yf);
        const ref_mf = try readF32(mix_ref, s);
        defer alloc.free(ref_mf);

        for ([_][:0]const u8{ "4", "5", "6" }) |cfg_s| {
            _ = EnvWrap.setenv("TNX_HC_UPQ_CFG", cfg_s.ptr, 1);
            // 1. WRITE_MIXED=0 kernel
            var uqo = try tnx.qwen4.hc.hcUpMixQuantOnlyPrefillFromH(md.act_q, md.act_s, up_lw.hint8.q, up_lw.hint8.s, h_in, norm_w, md.inv_rms, hc_cnt, hidden, m_p, s);
            defer uqo.deinit();

            // Exercise ActCache null-x_2d fast path with nomix output
            var ac_nomix: h8l.ActCache = .{};
            defer ac_nomix.deinit();
            try ac_nomix.seedQuantB256(uqo.xq.ctx, hidden, uqo.xq, uqo.xs);
            const cached_q = try ac_nomix.getQuant(uqo.xq.ctx, .{}, fmt_2k, s);
            var y_qo = try tnx.gemmI8Block(cached_q.q, test_w.hint8.q, cached_q.s, test_w.hint8.s, cfg_gemm, .bfloat16, s);
            defer own.drop(&y_qo);
            try evalAllVec(&[_]mlx.mlx_array{ uqo.xq, uqo.xs, y_qo });

            const got_qf = try readF32(uqo.xq, s);
            defer alloc.free(got_qf);
            const got_sf = (mlx.mlx_array_data_float32(uqo.xs) orelse return error.Unreadable)[0..@intCast(nb * m_p)];
            const got_yf = try readF32(y_qo, s);
            defer alloc.free(got_yf);

            const cos_q = cosine(ref_qf, got_qf);
            const cos_y = cosine(ref_yf, got_yf);
            var max_s_diff: f32 = 0;
            for (0..ref_sf.len) |i| max_s_diff = @max(max_s_diff, @abs(ref_sf[i] - got_sf[i]));
            try testing.expect(cos_q >= 0.99999);
            try testing.expect(cos_y >= 0.99999);
            try testing.expect(max_s_diff <= 1e-4);

            // 8-repeat determinism on WRITE_MIXED=0
            const q0_len: usize = @intCast(m_p * hidden);
            var q0_view = mlx.mlx_array_new();
            defer own.drop(&q0_view);
            try mlx.check(mlx.mlx_view(&q0_view, uqo.xq, .uint8, s));
            try evalSync(q0_view);
            const q0_u8 = try alloc.dupe(u8, (mlx.mlx_array_data_uint8(q0_view) orelse return error.Unreadable)[0..q0_len]);
            defer alloc.free(q0_u8);
            const s0_u32 = try alloc.dupe(u32, @as([*]const u32, @ptrCast(got_sf.ptr))[0..ref_sf.len]);
            defer alloc.free(s0_u32);
            for (0..8) |_| {
                var uqo_r = try tnx.qwen4.hc.hcUpMixQuantOnlyPrefillFromH(md.act_q, md.act_s, up_lw.hint8.q, up_lw.hint8.s, h_in, norm_w, md.inv_rms, hc_cnt, hidden, m_p, s);
                defer uqo_r.deinit();
                var r_view = mlx.mlx_array_new();
                defer own.drop(&r_view);
                try mlx.check(mlx.mlx_view(&r_view, uqo_r.xq, .uint8, s));
                try evalAllVec(&[_]mlx.mlx_array{ r_view, uqo_r.xs });
                try testing.expectEqualSlices(u8, q0_u8, (mlx.mlx_array_data_uint8(r_view) orelse return error.Unreadable)[0..q0_len]);
                const sr_u32 = @as([*]const u32, @ptrCast(mlx.mlx_array_data_float32(uqo_r.xs) orelse return error.Unreadable))[0..ref_sf.len];
                try testing.expectEqualSlices(u32, s0_u32, sr_u32);
            }

            // 2. WRITE_MIXED=1 kernel with CFG=4/5/6
            var uqm = try tnx.qwen4.hc.hcUpMixQuantPrefillFromH(md.act_q, md.act_s, up_lw.hint8.q, up_lw.hint8.s, h_in, norm_w, md.inv_rms, hc_cnt, hidden, m_p, s);
            defer uqm.deinit();
            var m_view = mlx.mlx_array_new();
            defer own.drop(&m_view);
            try mlx.check(mlx.mlx_view(&m_view, uqm.xq, .uint8, s));
            try evalAllVec(&[_]mlx.mlx_array{ uqm.mixed, m_view, uqm.xs });
            const got_mf = try readF32(uqm.mixed, s);
            defer alloc.free(got_mf);
            const cos_m = cosine(ref_mf, got_mf);
            try testing.expect(cos_m >= 0.999999);
            try testing.expectEqualSlices(u8, q0_u8, (mlx.mlx_array_data_uint8(m_view) orelse return error.Unreadable)[0..q0_len]);

            std.debug.print("  [HC_NOMIX CFG={s} M={d:4}] cos_q={d:.7} max_s={e:.2} cos_y={d:.7} cos_m={d:.7} 8rep=yes wm1_eq=yes\n", .{
                cfg_s, m_p, cos_q, max_s_diff, cos_y, cos_m,
            });
        }
    }

    // Timing at M=17724 (race) or M=2048
    {
        const m_b: c_int = if (std.c.getenv("QWEN4_W17H_RACE") != null) 17724 else 2048;
        const n_it: usize = if (m_b == 17724) 6 else 4;
        var h_b = try makeRandBf16(22901, &[_]c_int{ 1, m_b, k_w }, 0.3, s);
        defer own.drop(&h_b);
        try evalSync(h_b);
        var md_b = try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefill(h_b, norm_w, dn_lw.hint8.q, dn_lw.hint8.s, null, null, null, hc_cnt, hidden, m_b, eps, s);
        defer md_b.deinit();
        try evalAllVec(&[_]mlx.mlx_array{ md_b.act_q, md_b.act_s, md_b.inv_rms });

        var base_best: f64 = 1e9;
        {
            var mw0 = try tnx.qwen4.hc.hcUpMixPrefillFromH(md_b.act_q, md_b.act_s, up_lw.hint8.q, up_lw.hint8.s, h_b, norm_w, md_b.inv_rms, hc_cnt, hidden, m_b, s);
            defer own.drop(&mw0);
            var mq0 = mlx.mlx_array_new();
            defer own.drop(&mq0);
            try mlx.check(mlx.mlx_reshape(&mq0, mw0, &[_]c_int{ m_b, hidden }, 2, s));
            var q0 = try tnx.quantizeI8(mq0, fmt_2k, .x, s);
            defer q0.deinit();
            try evalAllVec(&[_]mlx.mlx_array{ mw0, q0.q, q0.s });
        }
        for (0..n_it) |_| {
            const t0 = nowNs();
            var mw = try tnx.qwen4.hc.hcUpMixPrefillFromH(md_b.act_q, md_b.act_s, up_lw.hint8.q, up_lw.hint8.s, h_b, norm_w, md_b.inv_rms, hc_cnt, hidden, m_b, s);
            defer own.drop(&mw);
            var mq2 = mlx.mlx_array_new();
            defer own.drop(&mq2);
            try mlx.check(mlx.mlx_reshape(&mq2, mw, &[_]c_int{ m_b, hidden }, 2, s));
            var qt = try tnx.quantizeI8(mq2, fmt_2k, .x, s);
            defer qt.deinit();
            try evalAllVec(&[_]mlx.mlx_array{ mw, qt.q, qt.s });
            const dt = @as(f64, @floatFromInt(nowNs() - t0)) / 1_000_000.0;
            if (dt < base_best) base_best = dt;
        }
        std.debug.print("  [HC_NOMIX M={d} TIMING] UpMix+quantizeI8: 1x={d:.3}ms (50x={d:.2}ms)\n", .{ m_b, base_best, base_best * 50.0 });

        for ([_][:0]const u8{ "0", "2", "4", "5", "6" }) |cfg_s| {
            _ = EnvWrap.setenv("TNX_HC_UPQ_CFG", cfg_s.ptr, 1);
            {
                var wq0 = try tnx.qwen4.hc.hcUpMixQuantOnlyPrefillFromH(md_b.act_q, md_b.act_s, up_lw.hint8.q, up_lw.hint8.s, h_b, norm_w, md_b.inv_rms, hc_cnt, hidden, m_b, s);
                defer wq0.deinit();
                try evalAllVec(&[_]mlx.mlx_array{ wq0.xq, wq0.xs });
            }
            var best_c: f64 = 1e9;
            for (0..n_it) |_| {
                const t0 = nowNs();
                var wq = try tnx.qwen4.hc.hcUpMixQuantOnlyPrefillFromH(md_b.act_q, md_b.act_s, up_lw.hint8.q, up_lw.hint8.s, h_b, norm_w, md_b.inv_rms, hc_cnt, hidden, m_b, s);
                defer wq.deinit();
                try evalAllVec(&[_]mlx.mlx_array{ wq.xq, wq.xs });
                const dt = @as(f64, @floatFromInt(nowNs() - t0)) / 1_000_000.0;
                if (dt < best_c) best_c = dt;
            }
            std.debug.print("  [HC_NOMIX M={d} TIMING] QuantOnly CFG={s}: 1x={d:.3}ms (50x={d:.2}ms, save={d:.2}ms)\n", .{
                m_b, cfg_s, best_c, best_c * 50.0, (base_best - best_c) * 50.0,
            });
        }
    }
}

test "gpu-q4h8: w17h_gdn_gqa_pair GDN WY_V6 GQA_PAIR serial and PAR_G2 bit-exact parity 8-repeat and timing" {
    if (mlx.noGpuBackend() or !tnx.nax()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;
    const EnvWrap = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const envs = [_][*:0]const u8{
        "TNX_GDN_PAR",
        "TNX_GDN_PAR_G",
        "TNX_GDN_PAR_ANY",
        "TNX_GDN_PAR_ST_DT",
        "TNX_GDN_SERIAL_DV",
        "TNX_GDN_WY_FAST",
        "TNX_GDN_WY_PREP_NAX",
        "MLX_SERVE_QWEN4_GDN_WY_TAIL",
        "TNX_GDN_WY_V3",
        "TNX_GDN_WY_V4",
        "TNX_GDN_WY_V5",
        "TNX_GDN_WY_V6",
        "TNX_GDN_WY_V6_VCONV4",
        "TNX_GDN_WY_GQA_PAIR",
    };
    var prev: [envs.len]?[*:0]const u8 = undefined;
    for (envs, 0..) |nm, idx| prev[idx] = std.c.getenv(nm);
    defer {
        for (envs, 0..) |nm, idx| {
            if (prev[idx]) |v| _ = EnvWrap.setenv(nm, v, 1) else _ = EnvWrap.unsetenv(nm);
        }
    }

    const hk: c_int = 16;
    const hv: c_int = 32;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const conv_dim: c_int = (2 * hk + hv) * dk;
    const value_dim: c_int = hv * dv;
    const qkv_stride: c_int = conv_dim + value_dim;
    const ab_stride: c_int = 2 * hv;

    var cw = try makeRandBf16(23001, &[_]c_int{ conv_dim, 4, 1 }, 0.15, s);
    defer own.drop(&cw);
    const al_buf = try alloc.alloc(f32, @intCast(hv));
    defer alloc.free(al_buf);
    for (al_buf, 0..) |*v, i| v.* = -0.8 - 0.05 * @as(f32, @floatFromInt(i % 8));
    var a_log = mlx.mlx_array_new_data(al_buf.ptr, &[_]c_int{hv}, 1, .float32);
    defer own.drop(&a_log);
    var dt_bias = try makeRandBf16(23002, &[_]c_int{hv}, 0.2, s);
    defer own.drop(&dt_bias);
    var q_sc = try cmm.scalarOf(1.0 / 128.0, .bfloat16, s);
    defer own.drop(&q_sc);
    var k_sc = try cmm.scalarOf(1.0 / @sqrt(128.0), .bfloat16, s);
    defer own.drop(&k_sc);
    var conv_in = try makeRandBf16(23003, &[_]c_int{ 1, 3, conv_dim }, 0.1, s);
    defer own.drop(&conv_in);
    var ssm_in = try makeRandBf16(23004, &[_]c_int{ 1, hv, dv, dk }, 0.05, s);
    defer own.drop(&ssm_in);
    try evalAllVec(&[_]mlx.mlx_array{ cw, a_log, dt_bias, q_sc, k_sc, conv_in, ssm_in });

    _ = EnvWrap.setenv("TNX_GDN_SERIAL_DV", "8", 1);
    _ = EnvWrap.setenv("TNX_GDN_WY_FAST", "1", 1);
    _ = EnvWrap.setenv("TNX_GDN_WY_PREP_NAX", "1", 1);
    _ = EnvWrap.setenv("MLX_SERVE_QWEN4_GDN_WY_TAIL", "1", 1);
    _ = EnvWrap.setenv("TNX_GDN_WY_V3", "0", 1);
    _ = EnvWrap.setenv("TNX_GDN_WY_V4", "0", 1);
    _ = EnvWrap.setenv("TNX_GDN_WY_V5", "0", 1);
    _ = EnvWrap.setenv("TNX_GDN_WY_V6", "1", 1);
    _ = EnvWrap.setenv("TNX_GDN_WY_V6_VCONV4", "0", 1);
    _ = EnvWrap.setenv("TNX_GDN_PAR_ST_DT", "bf16", 1);

    std.debug.print("=== W17H GDN WY_V6 GQA_PAIR Parity, 8-Repeat & Timing ===\n", .{});
    const ParMode = struct { name: []const u8, par: [:0]const u8, par_g: [:0]const u8, par_any: [:0]const u8 };
    const pmodes = [_]ParMode{
        .{ .name = "serial", .par = "0", .par_g = "2", .par_any = "0" },
        .{ .name = "par_g2", .par = "1", .par_g = "2", .par_any = "1" },
    };

    for (pmodes) |pm| {
        _ = EnvWrap.setenv("TNX_GDN_PAR", pm.par.ptr, 1);
        _ = EnvWrap.setenv("TNX_GDN_PAR_G", pm.par_g.ptr, 1);
        _ = EnvWrap.setenv("TNX_GDN_PAR_ANY", pm.par_any.ptr, 1);

        for ([_]c_int{ 512, 1024 }) |seq_len| {
            var qkv = try makeRandBf16(@intCast(23100 + seq_len), &[_]c_int{ 1, seq_len, qkv_stride }, 0.15, s);
            defer own.drop(&qkv);
            var ab = try makeRandBf16(@intCast(23200 + seq_len), &[_]c_int{ 1, seq_len, ab_stride }, 0.4, s);
            defer own.drop(&ab);
            try evalAllVec(&[_]mlx.mlx_array{ qkv, ab });

            const args: tnx.qwen4.gdn_chunk.WyPreworkArgs = .{
                .qkv = qkv,
                .qkv_off = 0,
                .qkv_stride = qkv_stride,
                .a = ab,
                .a_off = 0,
                .a_stride = ab_stride,
                .b = ab,
                .b_off = hv,
                .b_stride = ab_stride,
                .A_log = a_log,
                .dt_bias = dt_bias,
                .conv_state = conv_in,
                .conv_w = cw,
                .q_scale = q_sc,
                .k_scale = k_sc,
                .qk_eps = 1e-6,
                .ssm_in = ssm_in,
                .hk = hk,
                .hv = hv,
                .out_dtype = .bfloat16,
                .has_conv_init = true,
                .has_ssm_init = true,
            };

            _ = EnvWrap.setenv("TNX_GDN_WY_GQA_PAIR", "0", 1);
            var ref_out = (try tnx.qwen4.gdn_chunk.gdnChunkWyPreworkPrefill(args, s)).?;
            defer ref_out.deinit();
            try evalAllVec(&[_]mlx.mlx_array{ ref_out.y, ref_out.ssm_state });

            _ = EnvWrap.setenv("TNX_GDN_WY_GQA_PAIR", "1", 1);
            var gp_out = (try tnx.qwen4.gdn_chunk.gdnChunkWyPreworkPrefill(args, s)).?;
            defer gp_out.deinit();
            try evalAllVec(&[_]mlx.mlx_array{ gp_out.y, gp_out.ssm_state });

            const n_y: usize = @intCast(seq_len * hv * dv);
            const n_s: usize = @intCast(hv * dv * dk);
            const ref_y_u16 = (mlx.mlx_array_data_bfloat16(ref_out.y) orelse return error.Unreadable)[0..n_y];
            const gp_y_u16 = (mlx.mlx_array_data_bfloat16(gp_out.y) orelse return error.Unreadable)[0..n_y];
            const ref_s_u16 = (mlx.mlx_array_data_bfloat16(ref_out.ssm_state) orelse return error.Unreadable)[0..n_s];
            const gp_s_u16 = (mlx.mlx_array_data_bfloat16(gp_out.ssm_state) orelse return error.Unreadable)[0..n_s];

            try testing.expectEqualSlices(u16, ref_y_u16, gp_y_u16);
            try testing.expectEqualSlices(u16, ref_s_u16, gp_s_u16);

            const y0 = try alloc.dupe(u16, gp_y_u16);
            defer alloc.free(y0);
            const s0 = try alloc.dupe(u16, gp_s_u16);
            defer alloc.free(s0);
            for (0..8) |_| {
                var r_out = (try tnx.qwen4.gdn_chunk.gdnChunkWyPreworkPrefill(args, s)).?;
                defer r_out.deinit();
                try evalAllVec(&[_]mlx.mlx_array{ r_out.y, r_out.ssm_state });
                try testing.expectEqualSlices(u16, y0, (mlx.mlx_array_data_bfloat16(r_out.y) orelse return error.Unreadable)[0..n_y]);
                try testing.expectEqualSlices(u16, s0, (mlx.mlx_array_data_bfloat16(r_out.ssm_state) orelse return error.Unreadable)[0..n_s]);
            }
            std.debug.print("  [GDN_GQA_PAIR {s:6} S={d:4}] exact_bit_id=yes 8rep=yes\n", .{ pm.name, seq_len });
        }
    }

    // Timing at S=17724 (race) or S=2048
    {
        const s_b: c_int = if (std.c.getenv("QWEN4_W17H_RACE") != null) 17724 else 2048;
        const n_it: usize = if (s_b == 17724) 4 else 3;
        var qkv_b = try makeRandBf16(23901, &[_]c_int{ 1, s_b, qkv_stride }, 0.15, s);
        defer own.drop(&qkv_b);
        var ab_b = try makeRandBf16(23902, &[_]c_int{ 1, s_b, ab_stride }, 0.4, s);
        defer own.drop(&ab_b);
        try evalAllVec(&[_]mlx.mlx_array{ qkv_b, ab_b });

        const args_b: tnx.qwen4.gdn_chunk.WyPreworkArgs = .{
            .qkv = qkv_b,
            .qkv_off = 0,
            .qkv_stride = qkv_stride,
            .a = ab_b,
            .a_off = 0,
            .a_stride = ab_stride,
            .b = ab_b,
            .b_off = hv,
            .b_stride = ab_stride,
            .A_log = a_log,
            .dt_bias = dt_bias,
            .conv_state = conv_in,
            .conv_w = cw,
            .q_scale = q_sc,
            .k_scale = k_sc,
            .qk_eps = 1e-6,
            .ssm_in = ssm_in,
            .hk = hk,
            .hv = hv,
            .out_dtype = .bfloat16,
            .has_conv_init = true,
            .has_ssm_init = true,
        };

        const Arms = [_]struct { name: []const u8, par: [:0]const u8, par_any: [:0]const u8, gqa: [:0]const u8 }{
            .{ .name = "ctrl_serial", .par = "0", .par_any = "0", .gqa = "0" },
            .{ .name = "gqa_serial", .par = "0", .par_any = "0", .gqa = "1" },
            .{ .name = "gqa_par_g2", .par = "1", .par_any = "1", .gqa = "1" },
        };
        for (Arms) |a| {
            _ = EnvWrap.setenv("TNX_GDN_PAR", a.par.ptr, 1);
            _ = EnvWrap.setenv("TNX_GDN_PAR_G", "2", 1);
            _ = EnvWrap.setenv("TNX_GDN_PAR_ANY", a.par_any.ptr, 1);
            _ = EnvWrap.setenv("TNX_GDN_WY_GQA_PAIR", a.gqa.ptr, 1);
            {
                var w0 = (try tnx.qwen4.gdn_chunk.gdnChunkWyPreworkPrefill(args_b, s)).?;
                defer w0.deinit();
                try evalAllVec(&[_]mlx.mlx_array{ w0.y, w0.ssm_state });
            }
            var best_ms: f64 = 1e9;
            for (0..n_it) |_| {
                const t0 = nowNs();
                var ro = (try tnx.qwen4.gdn_chunk.gdnChunkWyPreworkPrefill(args_b, s)).?;
                defer ro.deinit();
                try evalAllVec(&[_]mlx.mlx_array{ ro.y, ro.ssm_state });
                const dt = @as(f64, @floatFromInt(nowNs() - t0)) / 1_000_000.0;
                if (dt < best_ms) best_ms = dt;
            }
            std.debug.print("  [GDN S={d} {s:11}] 1L={d:.3}ms (30L={d:.2}ms)\n", .{ s_b, a.name, best_ms, best_ms * 30.0 });
        }
    }
}

test "gpu-q4h8: w17i_gdn_dv8_smem GDN WY_V6 unpaired DV8 SMEM bit-exact parity 8-repeat and S=17724 timing" {
    if (mlx.noGpuBackend() or !tnx.nax()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;
    const EnvWrap = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const envs = [_][*:0]const u8{
        "TNX_GDN_PAR",
        "TNX_GDN_PAR_ANY",
        "TNX_GDN_SERIAL_DV",
        "TNX_GDN_WY_FAST",
        "TNX_GDN_WY_PREP_NAX",
        "MLX_SERVE_QWEN4_GDN_WY_TAIL",
        "TNX_GDN_WY_V3",
        "TNX_GDN_WY_V4",
        "TNX_GDN_WY_V5",
        "TNX_GDN_WY_V6",
        "TNX_GDN_WY_V6_VCONV4",
        "TNX_GDN_WY_GQA_PAIR",
        "TNX_GDN_WY_DV8_SMEM",
    };
    var prev: [envs.len]?[*:0]const u8 = undefined;
    for (envs, 0..) |nm, idx| prev[idx] = std.c.getenv(nm);
    defer {
        for (envs, 0..) |nm, idx| {
            if (prev[idx]) |v| _ = EnvWrap.setenv(nm, v, 1) else _ = EnvWrap.unsetenv(nm);
        }
    }

    const hk: c_int = 16;
    const hv: c_int = 32;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const conv_dim: c_int = (2 * hk + hv) * dk;
    const value_dim: c_int = hv * dv;
    const qkv_stride: c_int = conv_dim + value_dim;
    const ab_stride: c_int = 2 * hv;

    var cw = try makeRandBf16(24001, &[_]c_int{ conv_dim, 4, 1 }, 0.15, s);
    defer own.drop(&cw);
    const al_buf = try alloc.alloc(f32, @intCast(hv));
    defer alloc.free(al_buf);
    for (al_buf, 0..) |*v, i| v.* = -0.8 - 0.05 * @as(f32, @floatFromInt(i % 8));
    var a_log = mlx.mlx_array_new_data(al_buf.ptr, &[_]c_int{hv}, 1, .float32);
    defer own.drop(&a_log);
    var dt_bias = try makeRandBf16(24002, &[_]c_int{hv}, 0.2, s);
    defer own.drop(&dt_bias);
    var q_sc = try cmm.scalarOf(1.0 / 128.0, .bfloat16, s);
    defer own.drop(&q_sc);
    var k_sc = try cmm.scalarOf(1.0 / @sqrt(128.0), .bfloat16, s);
    defer own.drop(&k_sc);
    var conv_in = try makeRandBf16(24003, &[_]c_int{ 1, 3, conv_dim }, 0.1, s);
    defer own.drop(&conv_in);
    var ssm_in = try makeRandBf16(24004, &[_]c_int{ 1, hv, dv, dk }, 0.05, s);
    defer own.drop(&ssm_in);
    try evalAllVec(&[_]mlx.mlx_array{ cw, a_log, dt_bias, q_sc, k_sc, conv_in, ssm_in });

    _ = EnvWrap.setenv("TNX_GDN_PAR", "0", 1);
    _ = EnvWrap.setenv("TNX_GDN_PAR_ANY", "0", 1);
    _ = EnvWrap.setenv("TNX_GDN_SERIAL_DV", "8", 1);
    _ = EnvWrap.setenv("TNX_GDN_WY_FAST", "1", 1);
    _ = EnvWrap.setenv("TNX_GDN_WY_PREP_NAX", "1", 1);
    _ = EnvWrap.setenv("MLX_SERVE_QWEN4_GDN_WY_TAIL", "1", 1);
    _ = EnvWrap.setenv("TNX_GDN_WY_V3", "0", 1);
    _ = EnvWrap.setenv("TNX_GDN_WY_V4", "0", 1);
    _ = EnvWrap.setenv("TNX_GDN_WY_V5", "0", 1);
    _ = EnvWrap.setenv("TNX_GDN_WY_V6", "1", 1);
    _ = EnvWrap.setenv("TNX_GDN_WY_V6_VCONV4", "0", 1);
    _ = EnvWrap.setenv("TNX_GDN_WY_GQA_PAIR", "0", 1);

    std.debug.print("=== W17I GDN WY_V6 DV8_SMEM Parity, 8-Repeat & S=17724 Timing ===\n", .{});
    for ([_]c_int{ 512, 1024 }) |seq_len| {
        var qkv = try makeRandBf16(@intCast(24100 + seq_len), &[_]c_int{ 1, seq_len, qkv_stride }, 0.15, s);
        defer own.drop(&qkv);
        var ab = try makeRandBf16(@intCast(24200 + seq_len), &[_]c_int{ 1, seq_len, ab_stride }, 0.4, s);
        defer own.drop(&ab);
        try evalAllVec(&[_]mlx.mlx_array{ qkv, ab });

        const args: tnx.qwen4.gdn_chunk.WyPreworkArgs = .{
            .qkv = qkv,
            .qkv_off = 0,
            .qkv_stride = qkv_stride,
            .a = ab,
            .a_off = 0,
            .a_stride = ab_stride,
            .b = ab,
            .b_off = hv,
            .b_stride = ab_stride,
            .A_log = a_log,
            .dt_bias = dt_bias,
            .conv_state = conv_in,
            .conv_w = cw,
            .q_scale = q_sc,
            .k_scale = k_sc,
            .qk_eps = 1e-6,
            .ssm_in = ssm_in,
            .hk = hk,
            .hv = hv,
            .out_dtype = .bfloat16,
            .has_conv_init = true,
            .has_ssm_init = true,
        };

        _ = EnvWrap.setenv("TNX_GDN_WY_DV8_SMEM", "0", 1);
        var ref_out = (try tnx.qwen4.gdn_chunk.gdnChunkWyPreworkPrefill(args, s)).?;
        defer ref_out.deinit();
        try evalAllVec(&[_]mlx.mlx_array{ ref_out.y, ref_out.ssm_state });

        _ = EnvWrap.setenv("TNX_GDN_WY_DV8_SMEM", "1", 1);
        var smem_out = (try tnx.qwen4.gdn_chunk.gdnChunkWyPreworkPrefill(args, s)).?;
        defer smem_out.deinit();
        try evalAllVec(&[_]mlx.mlx_array{ smem_out.y, smem_out.ssm_state });

        const n_y: usize = @intCast(seq_len * hv * dv);
        const n_s: usize = @intCast(hv * dv * dk);
        const ref_y_u16 = (mlx.mlx_array_data_bfloat16(ref_out.y) orelse return error.Unreadable)[0..n_y];
        const sm_y_u16 = (mlx.mlx_array_data_bfloat16(smem_out.y) orelse return error.Unreadable)[0..n_y];
        const ref_s_u16 = (mlx.mlx_array_data_bfloat16(ref_out.ssm_state) orelse return error.Unreadable)[0..n_s];
        const sm_s_u16 = (mlx.mlx_array_data_bfloat16(smem_out.ssm_state) orelse return error.Unreadable)[0..n_s];

        try testing.expectEqualSlices(u16, ref_y_u16, sm_y_u16);
        try testing.expectEqualSlices(u16, ref_s_u16, sm_s_u16);

        const y0 = try alloc.dupe(u16, sm_y_u16);
        defer alloc.free(y0);
        const s0 = try alloc.dupe(u16, sm_s_u16);
        defer alloc.free(s0);
        for (0..8) |_| {
            var r_out = (try tnx.qwen4.gdn_chunk.gdnChunkWyPreworkPrefill(args, s)).?;
            defer r_out.deinit();
            try evalAllVec(&[_]mlx.mlx_array{ r_out.y, r_out.ssm_state });
            try testing.expectEqualSlices(u16, y0, (mlx.mlx_array_data_bfloat16(r_out.y) orelse return error.Unreadable)[0..n_y]);
            try testing.expectEqualSlices(u16, s0, (mlx.mlx_array_data_bfloat16(r_out.ssm_state) orelse return error.Unreadable)[0..n_s]);
        }
        std.debug.print("  [GDN_DV8_SMEM S={d:4}] exact_bit_id=yes 8rep=yes\n", .{seq_len});
    }

    {
        const s_b: c_int = 17724;
        var qkv_b = try makeRandBf16(24901, &[_]c_int{ 1, s_b, qkv_stride }, 0.15, s);
        defer own.drop(&qkv_b);
        var ab_b = try makeRandBf16(24902, &[_]c_int{ 1, s_b, ab_stride }, 0.4, s);
        defer own.drop(&ab_b);
        try evalAllVec(&[_]mlx.mlx_array{ qkv_b, ab_b });

        const args_b: tnx.qwen4.gdn_chunk.WyPreworkArgs = .{
            .qkv = qkv_b,
            .qkv_off = 0,
            .qkv_stride = qkv_stride,
            .a = ab_b,
            .a_off = 0,
            .a_stride = ab_stride,
            .b = ab_b,
            .b_off = hv,
            .b_stride = ab_stride,
            .A_log = a_log,
            .dt_bias = dt_bias,
            .conv_state = conv_in,
            .conv_w = cw,
            .q_scale = q_sc,
            .k_scale = k_sc,
            .qk_eps = 1e-6,
            .ssm_in = ssm_in,
            .hk = hk,
            .hv = hv,
            .out_dtype = .bfloat16,
            .has_conv_init = true,
            .has_ssm_init = true,
        };

        for ([_]struct { name: []const u8, dv8: [:0]const u8 }{
            .{ .name = "wy_v6_ctrl", .dv8 = "0" },
            .{ .name = "wy_v6_dv8_smem", .dv8 = "1" },
        }) |a| {
            _ = EnvWrap.setenv("TNX_GDN_WY_DV8_SMEM", a.dv8.ptr, 1);
            {
                var w0 = (try tnx.qwen4.gdn_chunk.gdnChunkWyPreworkPrefill(args_b, s)).?;
                defer w0.deinit();
                try evalAllVec(&[_]mlx.mlx_array{ w0.y, w0.ssm_state });
            }
            var best_ms: f64 = 1e9;
            for (0..4) |_| {
                const t0 = nowNs();
                var ro = (try tnx.qwen4.gdn_chunk.gdnChunkWyPreworkPrefill(args_b, s)).?;
                defer ro.deinit();
                try evalAllVec(&[_]mlx.mlx_array{ ro.y, ro.ssm_state });
                const dt = @as(f64, @floatFromInt(nowNs() - t0)) / 1_000_000.0;
                if (dt < best_ms) best_ms = dt;
            }
            std.debug.print("  [GDN S={d} {s:15}] 1L={d:.3}ms (30L={d:.2}ms)\n", .{ s_b, a.name, best_ms, best_ms * 30.0 });
        }
    }
}

test "gpu-q4h8: w17i_moe_det5_rc DET5 row-hoisted scatter bit-exact parity 8-repeat and M=17724 timing" {
    if (mlx.noGpuBackend() or !tnx.nax()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;
    const EnvWrap = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const envs = [_][*:0]const u8{
        "TNX_MOE_EXPERT_PERSIST",
        "TNX_MOE_S2_SLOT_SCATTER",
        "TNX_MOE_S2_FAST",
        "TNX_MOE_S2_BM",
        "TNX_MOE_S2_BN",
        "TNX_MOE_S2_NSG",
        "TNX_MOE_S2_TILEX",
        "TNX_MOE_S2_OT_ROWS",
        "TNX_MOE_S2_PAIR",
        "TNX_MOE_S2_DET_I32",
        "TNX_MOE_S2_DET5_ROWCHECK",
    };
    var prev: [envs.len]?[*:0]const u8 = undefined;
    for (envs, 0..) |nm, idx| prev[idx] = std.c.getenv(nm);
    defer {
        for (envs, 0..) |nm, idx| {
            if (prev[idx]) |v| _ = EnvWrap.setenv(nm, v, 1) else _ = EnvWrap.unsetenv(nm);
        }
    }

    _ = EnvWrap.setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
    _ = EnvWrap.setenv("TNX_MOE_S2_SLOT_SCATTER", "0", 1);
    _ = EnvWrap.setenv("TNX_MOE_S2_FAST", "0", 1);
    _ = EnvWrap.setenv("TNX_MOE_S2_BM", "64", 1);
    _ = EnvWrap.setenv("TNX_MOE_S2_BN", "128", 1);
    _ = EnvWrap.setenv("TNX_MOE_S2_NSG", "8", 1);
    _ = EnvWrap.setenv("TNX_MOE_S2_TILEX", "1", 1);
    _ = EnvWrap.setenv("TNX_MOE_S2_OT_ROWS", "32", 1);
    _ = EnvWrap.setenv("TNX_MOE_S2_PAIR", "1", 1);
    _ = EnvWrap.setenv("TNX_MOE_S2_DET_I32", "5", 1);

    const k_dim: c_int = 2048;
    const inter: c_int = 512;
    const topk: c_int = 8;
    const e_m: c_int = 256;
    const ig: c_int = @divExact(inter, 256);

    var prng = std.Random.DefaultPrng.init(25001);
    const rnd = prng.random();
    const dn_qb = try alloc.alloc(i8, @intCast(e_m * k_dim * inter));
    defer alloc.free(dn_qb);
    for (dn_qb) |*v| v.* = rnd.intRangeAtMost(i8, -96, 96);
    const dn_sb = try alloc.alloc(f32, @intCast(e_m * k_dim * ig));
    defer alloc.free(dn_sb);
    for (dn_sb) |*v| v.* = 0.005 + rnd.float(f32) * 0.015;
    const dn_sb_col = try alloc.alloc(f32, dn_sb.len);
    defer alloc.free(dn_sb_col);
    for (0..@intCast(e_m)) |ei| {
        for (0..@intCast(k_dim)) |ki| {
            for (0..@intCast(ig)) |gi| {
                const idx_s = (ei * @as(usize, @intCast(k_dim)) + ki) * @as(usize, @intCast(ig)) + gi;
                dn_sb_col[idx_s] = if (ki < 32) dn_sb[idx_s] * 250.0 else dn_sb[idx_s];
            }
        }
    }
    var dn_q = mlx.mlx_array_new_data(dn_qb.ptr, &[_]c_int{ e_m, k_dim, inter }, 3, .int8);
    defer own.drop(&dn_q);
    var dn_s = mlx.mlx_array_new_data(dn_sb.ptr, &[_]c_int{ e_m, k_dim, ig }, 3, .float32);
    defer own.drop(&dn_s);
    var dn_s_col = mlx.mlx_array_new_data(dn_sb_col.ptr, &[_]c_int{ e_m, k_dim, ig }, 3, .float32);
    defer own.drop(&dn_s_col);
    try evalAllVec(&[_]mlx.mlx_array{ dn_q, dn_s, dn_s_col });

    std.debug.print("=== W17I MoE DET5 ROWCHECK Parity, 8-Repeat & M=17724 Timing ===\n", .{});
    for ([_]c_int{ 257, 2048 }) |m_p| {
        const tp: c_int = m_p * topk;
        var a_bf = try makeRandBf16(@intCast(25100 + m_p), &[_]c_int{ tp, inter }, 0.35, s);
        defer own.drop(&a_bf);
        var act_q = try tnx.quantizeI8(a_bf, tnx.hint8Format(@intCast(inter)).?, .x, s);
        defer act_q.deinit();
        const ib = try alloc.alloc(u32, @intCast(tp));
        defer alloc.free(ib);
        for (0..@intCast(tp)) |i| ib[i] = rnd.uintLessThan(u32, @intCast(e_m));
        var ia = mlx.mlx_array_new_data(ib.ptr, &[_]c_int{tp}, 1, .uint32);
        defer own.drop(&ia);
        var sc_a = try makeRandBf16(@intCast(25200 + m_p), &[_]c_int{ m_p, topk }, 0.35, s);
        defer own.drop(&sc_a);
        var sh_a = try makeRandBf16(@intCast(25300 + m_p), &[_]c_int{ m_p, k_dim }, 0.3, s);
        defer own.drop(&sh_a);
        var gt_a = try makeRandBf16(@intCast(25400 + m_p), &[_]c_int{m_p}, 1.0, s);
        defer own.drop(&gt_a);
        var rt = try tnx.hint8_moe_fused.moeRouteTilesB256Bm(ia, tp, e_m, topk, 64, s);
        defer rt.deinit();
        try evalAllVec(&[_]mlx.mlx_array{ act_q.q, act_q.s, ia, sc_a, sh_a, gt_a, rt.tiles, rt.count, rt.order });

        const n_el: usize = @intCast(m_p * k_dim);
        for ([_]struct { tag: []const u8, dscale: mlx.mlx_array }{
            .{ .tag = "normal", .dscale = dn_s },
            .{ .tag = "collision", .dscale = dn_s_col },
        }) |tc| {
            _ = EnvWrap.setenv("TNX_MOE_S2_DET5_ROWCHECK", "0", 1);
            var ref_out = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(act_q.q, dn_q, act_q.s, tc.dscale, rt.tiles, rt.count, rt.order, sc_a, sh_a, gt_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
            defer own.drop(&ref_out);
            try evalSync(ref_out);

            _ = EnvWrap.setenv("TNX_MOE_S2_DET5_ROWCHECK", "1", 1);
            var rc_out = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(act_q.q, dn_q, act_q.s, tc.dscale, rt.tiles, rt.count, rt.order, sc_a, sh_a, gt_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
            defer own.drop(&rc_out);
            try evalSync(rc_out);

            const r0 = (mlx.mlx_array_data_bfloat16(ref_out) orelse return error.Unreadable)[0..n_el];
            const g0 = try alloc.dupe(u16, (mlx.mlx_array_data_bfloat16(rc_out) orelse return error.Unreadable)[0..n_el]);
            defer alloc.free(g0);
            try testing.expectEqualSlices(u16, r0, g0);
            for (0..8) |_| {
                var gr = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(act_q.q, dn_q, act_q.s, tc.dscale, rt.tiles, rt.count, rt.order, sc_a, sh_a, gt_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
                defer own.drop(&gr);
                try evalSync(gr);
                try testing.expectEqualSlices(u16, g0, (mlx.mlx_array_data_bfloat16(gr) orelse return error.Unreadable)[0..n_el]);
            }
            std.debug.print("  [DET5_RC M={d:4} {s:9}] exact_bit_id=yes 8rep=yes\n", .{ m_p, tc.tag });
        }
    }

    {
        const m_p: c_int = 17724;
        const tp: c_int = m_p * topk;
        var a_bf = try makeRandBf16(25901, &[_]c_int{ tp, inter }, 0.35, s);
        defer own.drop(&a_bf);
        var act_q = try tnx.quantizeI8(a_bf, tnx.hint8Format(@intCast(inter)).?, .x, s);
        defer act_q.deinit();
        const ib = try alloc.alloc(u32, @intCast(tp));
        defer alloc.free(ib);
        for (0..@intCast(tp)) |i| ib[i] = rnd.uintLessThan(u32, @intCast(e_m));
        var ia = mlx.mlx_array_new_data(ib.ptr, &[_]c_int{tp}, 1, .uint32);
        defer own.drop(&ia);
        var sc_a = try makeRandBf16(25902, &[_]c_int{ m_p, topk }, 0.35, s);
        defer own.drop(&sc_a);
        var sh_a = try makeRandBf16(25903, &[_]c_int{ m_p, k_dim }, 0.3, s);
        defer own.drop(&sh_a);
        var gt_a = try makeRandBf16(25904, &[_]c_int{m_p}, 1.0, s);
        defer own.drop(&gt_a);
        var rt = try tnx.hint8_moe_fused.moeRouteTilesB256Bm(ia, tp, e_m, topk, 64, s);
        defer rt.deinit();
        try evalAllVec(&[_]mlx.mlx_array{ act_q.q, act_q.s, ia, sc_a, sh_a, gt_a, rt.tiles, rt.count, rt.order });

        for ([_]struct { name: []const u8, rc: [:0]const u8 }{
            .{ .name = "det5_ctrl", .rc = "0" },
            .{ .name = "det5_rowcheck", .rc = "1" },
        }) |a| {
            _ = EnvWrap.setenv("TNX_MOE_S2_DET5_ROWCHECK", a.rc.ptr, 1);
            {
                var w0 = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(act_q.q, dn_q, act_q.s, dn_s, rt.tiles, rt.count, rt.order, sc_a, sh_a, gt_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
                defer own.drop(&w0);
                try evalSync(w0);
            }
            var best_ms: f64 = 1e9;
            for (0..4) |_| {
                const t0 = nowNs();
                var out = try tnx.hint8_moe_fused.coopGemmStage2ScatterB256BmWithShared(act_q.q, dn_q, act_q.s, dn_s, rt.tiles, rt.count, rt.order, sc_a, sh_a, gt_a, tp, rt.max_tiles, k_dim, inter, m_p, topk, .bfloat16, 64, s);
                defer own.drop(&out);
                try evalSync(out);
                const dt = @as(f64, @floatFromInt(nowNs() - t0)) / 1_000_000.0;
                if (dt < best_ms) best_ms = dt;
            }
            std.debug.print("  [MOE_S2 M={d} {s:13}] 1L={d:.3}ms (40L={d:.2}ms)\n", .{ m_p, a.name, best_ms, best_ms * 40.0 });
        }
    }
}

test "gpu-q4h8: w17i_moe_shared_stream MoE 2nd Metal GPU stream bit-exact parity and 4-repeat" {
    if (mlx.noGpuBackend() or !tnx.nax()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;
    const EnvWrap = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const envs = [_][*:0]const u8{
        "TNX_MOE_S2_DET_I32",
        "TNX_MOE_S1_SPLIT",
        "TNX_MOE_S1_SPLIT_DIRECT",
        "MLX_SERVE_QWEN4_MOE_S2_FUSE_SHARED",
        "MLX_SERVE_QWEN4_SHARED_S1_FUSED",
        "MLX_SERVE_QWEN4_MOE_SHARED_STREAM",
    };
    var prev: [envs.len]?[*:0]const u8 = undefined;
    for (envs, 0..) |nm, idx| prev[idx] = std.c.getenv(nm);
    const prev_s1f = h8m.setSharedS1FusedOverrideForTest(1);
    const prev_shs = h8m.setSharedStreamOverrideForTest(0);
    defer {
        _ = h8m.setSharedS1FusedOverrideForTest(prev_s1f);
        _ = h8m.setSharedStreamOverrideForTest(prev_shs);
        for (envs, 0..) |nm, idx| {
            if (prev[idx]) |v| _ = EnvWrap.setenv(nm, v, 1) else _ = EnvWrap.unsetenv(nm);
        }
    }

    _ = EnvWrap.setenv("TNX_MOE_S2_DET_I32", "5", 1);
    _ = EnvWrap.setenv("TNX_MOE_S1_SPLIT", "1", 1);
    _ = EnvWrap.setenv("TNX_MOE_S1_SPLIT_DIRECT", "1", 1);
    _ = EnvWrap.setenv("MLX_SERVE_QWEN4_MOE_S2_FUSE_SHARED", "1", 1);
    _ = EnvWrap.setenv("MLX_SERVE_QWEN4_SHARED_S1_FUSED", "1", 1);

    const k_dim: c_int = 2048;
    const inter: c_int = 512;
    const e_cnt: c_int = 16;
    const topk: c_int = 8;
    const m_p: c_int = 257;
    const fmt_k = tnx.hint8Format(@intCast(k_dim)).?;
    const fmt_i = tnx.hint8Format(@intCast(inter)).?;

    const cfg_moe: cfg_mod.Config = .{
        .hidden_size = @intCast(k_dim),
        .moe_intermediate_size = @intCast(inter),
        .shared_expert_intermediate_size = @intCast(inter),
        .num_experts = @intCast(e_cnt),
        .num_experts_per_tok = @intCast(topk),
    };

    const trContig = struct {
        fn run(a: mlx.mlx_array, st: mlx.mlx_stream) !mlx.mlx_array {
            var t = mlx.mlx_array_new();
            defer own.drop(&t);
            try mlx.check(mlx.mlx_transpose(&t, a, st));
            var c = mlx.mlx_array_new();
            defer own.drop(&c);
            try mlx.check(mlx.mlx_contiguous(&c, t, false, st));
            return own.take(&c).unwrap();
        }
    }.run;

    var rtr_nk = try makeRandBf16(26001, &[_]c_int{ e_cnt, k_dim }, 0.2, s);
    defer own.drop(&rtr_nk);
    var seg_nk = try makeRandBf16(26002, &[_]c_int{ 1, k_dim }, 0.2, s);
    defer own.drop(&seg_nk);
    const rtr_bf: h8l.LinearWeight = .{ .bf16 = try trContig(rtr_nk, s) };
    const seg_bf: h8l.LinearWeight = .{ .bf16 = try trContig(seg_nk, s) };

    var sgu_bf = try makeRandBf16(26003, &[_]c_int{ 2 * inter, k_dim }, 0.2, s);
    defer own.drop(&sgu_bf);
    var q_sgu = try tnx.quantizeI8(sgu_bf, fmt_k, .w, s);
    defer q_sgu.deinit();
    const sgu_lw: h8l.LinearWeight = .{ .hint8 = .{ .q = own.take(&q_sgu.q).unwrap(), .s = own.take(&q_sgu.s).unwrap(), .fmt = fmt_k, .rows = @intCast(2 * inter), .cols = @intCast(k_dim) } };

    var sdn_bf = try makeRandBf16(26004, &[_]c_int{ k_dim, inter }, 0.2, s);
    defer own.drop(&sdn_bf);
    var q_sdn = try tnx.quantizeI8(sdn_bf, fmt_i, .w, s);
    defer q_sdn.deinit();
    const sdn_lw: h8l.LinearWeight = .{ .hint8 = .{ .q = own.take(&q_sdn.q).unwrap(), .s = own.take(&q_sdn.s).unwrap(), .fmt = fmt_i, .rows = @intCast(k_dim), .cols = @intCast(inter) } };

    var gu_bf = try makeRandBf16(26005, &[_]c_int{ e_cnt, 2 * inter, k_dim }, 0.2, s);
    defer own.drop(&gu_bf);
    var gu_2d = mlx.mlx_array_new();
    defer own.drop(&gu_2d);
    try mlx.check(mlx.mlx_reshape(&gu_2d, gu_bf, &[_]c_int{ e_cnt * 2 * inter, k_dim }, 2, s));
    var q_gu = try tnx.quantizeI8(gu_2d, fmt_k, .w, s);
    defer q_gu.deinit();
    var gu_q3 = mlx.mlx_array_new();
    defer own.drop(&gu_q3);
    try mlx.check(mlx.mlx_reshape(&gu_q3, q_gu.q, &[_]c_int{ e_cnt, 2 * inter, k_dim }, 3, s));
    var gu_s3_raw = mlx.mlx_array_new();
    defer own.drop(&gu_s3_raw);
    try mlx.check(mlx.mlx_reshape(&gu_s3_raw, q_gu.s, &[_]c_int{ @divExact(k_dim, 256), e_cnt, 2 * inter }, 3, s));
    var gu_s3_tr = mlx.mlx_array_new();
    defer own.drop(&gu_s3_tr);
    try mlx.check(mlx.mlx_transpose_axes(&gu_s3_tr, gu_s3_raw, &[_]c_int{ 1, 2, 0 }, 3, s));
    var gu_s3 = mlx.mlx_array_new();
    defer own.drop(&gu_s3);
    try mlx.check(mlx.mlx_contiguous(&gu_s3, gu_s3_tr, true, s));

    var dn_bf = try makeRandBf16(26006, &[_]c_int{ e_cnt, k_dim, inter }, 0.2, s);
    defer own.drop(&dn_bf);
    var dn_2d = mlx.mlx_array_new();
    defer own.drop(&dn_2d);
    try mlx.check(mlx.mlx_reshape(&dn_2d, dn_bf, &[_]c_int{ e_cnt * k_dim, inter }, 2, s));
    var q_dn = try tnx.quantizeI8(dn_2d, fmt_i, .w, s);
    defer q_dn.deinit();
    var dn_q3 = mlx.mlx_array_new();
    defer own.drop(&dn_q3);
    try mlx.check(mlx.mlx_reshape(&dn_q3, q_dn.q, &[_]c_int{ e_cnt, k_dim, inter }, 3, s));
    var dn_s3_raw = mlx.mlx_array_new();
    defer own.drop(&dn_s3_raw);
    try mlx.check(mlx.mlx_reshape(&dn_s3_raw, q_dn.s, &[_]c_int{ @divExact(inter, 256), e_cnt, k_dim }, 3, s));
    var dn_s3_tr = mlx.mlx_array_new();
    defer own.drop(&dn_s3_tr);
    try mlx.check(mlx.mlx_transpose_axes(&dn_s3_tr, dn_s3_raw, &[_]c_int{ 1, 2, 0 }, 3, s));
    var dn_s3 = mlx.mlx_array_new();
    defer own.drop(&dn_s3);
    try mlx.check(mlx.mlx_contiguous(&dn_s3, dn_s3_tr, true, s));

    var mw: h8m.MoeWeights = .{
        .router = rtr_bf,
        .routed = .{ .hint8 = .{
            .gate_up_q = own.take(&gu_q3).unwrap(),
            .gate_up_s = own.take(&gu_s3).unwrap(),
            .down_q = own.take(&dn_q3).unwrap(),
            .down_s = own.take(&dn_s3).unwrap(),
        } },
        .shared_gate = .{ .bf16 = .{} },
        .shared_up = .{ .bf16 = .{} },
        .shared_gate_up = sgu_lw,
        .shared_down = sdn_lw,
        .shared_expert_gate = seg_bf,
    };
    defer mw.deinit();

    var x_in = try makeRandBf16(26007, &[_]c_int{ 1, m_p, k_dim }, 0.35, s);
    defer own.drop(&x_in);
    try evalAllVec(&[_]mlx.mlx_array{ x_in, rtr_bf.bf16, seg_bf.bf16, sgu_lw.hint8.q, sgu_lw.hint8.s, sdn_lw.hint8.q, sdn_lw.hint8.s, mw.routed.hint8.gate_up_q, mw.routed.hint8.gate_up_s, mw.routed.hint8.down_q, mw.routed.hint8.down_s });

    const n_out: usize = @intCast(m_p * k_dim);
    _ = h8m.setSharedStreamOverrideForTest(1); // off
    var y_ref = try h8m.forwardLayerWithPreQuant(&cfg_moe, &mw, x_in, null, null, null, 0, s);
    defer own.drop(&y_ref);
    try evalSync(y_ref);

    _ = h8m.setSharedStreamOverrideForTest(2); // on
    var y_shs = try h8m.forwardLayerWithPreQuant(&cfg_moe, &mw, x_in, null, null, null, 0, s);
    defer own.drop(&y_shs);
    try evalSync(y_shs);

    const ref_u16 = (mlx.mlx_array_data_bfloat16(y_ref) orelse return error.Unreadable)[0..n_out];
    const shs_u16 = try alloc.dupe(u16, (mlx.mlx_array_data_bfloat16(y_shs) orelse return error.Unreadable)[0..n_out]);
    defer alloc.free(shs_u16);
    try testing.expectEqualSlices(u16, ref_u16, shs_u16);

    for (0..4) |_| {
        var y_rep = try h8m.forwardLayerWithPreQuant(&cfg_moe, &mw, x_in, null, null, null, 0, s);
        defer own.drop(&y_rep);
        try evalSync(y_rep);
        try testing.expectEqualSlices(u16, shs_u16, (mlx.mlx_array_data_bfloat16(y_rep) orelse return error.Unreadable)[0..n_out]);
    }
    std.debug.print("=== W17I MoE SHARED_STREAM Parity M={d} exact_bit_id=yes 4rep=yes ===\n", .{m_p});
}

test "gpu-q4h8: w17j_det5_hc_fuse 0-ULP bit-exact parity (zero and forced overflow) and S=17724 timing" {
    if (mlx.noGpuBackend() or !tnx.nax()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const prev_mf = std.c.getenv("TNX_HC_MEGA_FAST");
    const prev_m1 = std.c.getenv("TNX_HC_MEGA_1PASS");
    const prev_bm = std.c.getenv("TNX_HC_MEGA_FAST_BM");
    const prev_pf = std.c.getenv("TNX_HC_MEGA_PART_F16");
    _ = c_env.setenv("TNX_HC_MEGA_FAST", "1", 1);
    _ = c_env.setenv("TNX_HC_MEGA_1PASS", "1", 1);
    _ = c_env.setenv("TNX_HC_MEGA_FAST_BM", "32", 1);
    _ = c_env.setenv("TNX_HC_MEGA_PART_F16", "1", 1);
    defer {
        if (prev_mf) |v| _ = c_env.setenv("TNX_HC_MEGA_FAST", v, 1) else _ = c_env.unsetenv("TNX_HC_MEGA_FAST");
        if (prev_m1) |v| _ = c_env.setenv("TNX_HC_MEGA_1PASS", v, 1) else _ = c_env.unsetenv("TNX_HC_MEGA_1PASS");
        if (prev_bm) |v| _ = c_env.setenv("TNX_HC_MEGA_FAST_BM", v, 1) else _ = c_env.unsetenv("TNX_HC_MEGA_FAST_BM");
        if (prev_pf) |v| _ = c_env.setenv("TNX_HC_MEGA_PART_F16", v, 1) else _ = c_env.unsetenv("TNX_HC_MEGA_PART_F16");
    }

    const hc_cnt: c_int = 4;
    const hidden: c_int = 2048;
    const k_w: c_int = hc_cnt * hidden;
    const eps: f32 = 1e-6;

    var norm_w = try makeRandBf16(17901, &[_]c_int{ hc_cnt, hidden }, 0.5, s);
    defer own.drop(&norm_w);
    var inj_w = try makeRandBf16(17902, &[_]c_int{ k_w, hc_cnt }, 0.05, s);
    defer own.drop(&inj_w);
    var down_lw = try makeHint8Linear(17903, 256, k_w, s);
    defer down_lw.deinit();

    const ht_sz: usize = 131072;
    const bl_sz: usize = 4096;

    for ([_]c_int{ 64, 513 }) |m| {
        var h_in = try makeRandBf16(@intCast(17910 + m), &[_]c_int{ 1, m, k_w }, 0.25, s);
        defer own.drop(&h_in);
        var shared_bf = try makeRandBf16(@intCast(17920 + m), &[_]c_int{ m, hidden }, 0.25, s);
        defer own.drop(&shared_bf);
        var sg_bf = try makeRandBf16(@intCast(17930 + m), &[_]c_int{m}, 0.8, s);
        defer own.drop(&sg_bf);
        var prev_inj = try makeRandBf16(@intCast(17940 + m), &[_]c_int{ 1, m, hc_cnt, 1 }, 0.5, s);
        defer own.drop(&prev_inj);

        const n_acc: usize = @intCast(m * hidden);
        const yacc_host = try alloc.alloc(i32, n_acc);
        defer alloc.free(yacc_host);
        for (0..n_acc) |idx| {
            const v: i32 = @intCast(@mod(@as(i64, @intCast(idx * 2654435761)) ^ 0x13579bdf, 8388607));
            yacc_host[idx] = if ((idx & 1) == 0) v else -v;
        }
        var y_acc = mlx.mlx_array_new_data(yacc_host.ptr, &[_]c_int{ m, hidden }, 2, .int32);
        defer own.drop(&y_acc);

        for ([_]bool{ false, true }) |forced_ovf| {
            const htk_host = try alloc.alloc(u32, ht_sz);
            defer alloc.free(htk_host);
            const htv_host = try alloc.alloc(i32, ht_sz);
            defer alloc.free(htv_host);
            const bl_host = try alloc.alloc(u32, bl_sz);
            defer alloc.free(bl_host);
            @memset(htk_host, 0);
            @memset(htv_host, 0);
            @memset(bl_host, 0);
            var stat_host = [_]u32{if (forced_ovf) 1 else 0};

            if (forced_ovf) {
                const probe_offs = [_]usize{ 0, 1, 5, 7, 255, @intCast(hidden + 3), @intCast(hidden + 260), n_acc - 1, n_acc - 8 };
                for (probe_offs, 0..) |off, k_idx| {
                    const key: u32 = @intCast(off + 1);
                    var slot: u32 = (key *% 2654435761) & @as(u32, ht_sz - 1);
                    while (htk_host[slot] != 0) : (slot = (slot + 1) & @as(u32, ht_sz - 1)) {}
                    htk_host[slot] = key;
                    htv_host[slot] = if ((k_idx & 1) == 0) @as(i32, @intCast(k_idx + 1)) else -@as(i32, @intCast(k_idx + 2));
                    const b: u32 = @intCast((off >> 2) & 131071);
                    bl_host[b >> 5] |= (@as(u32, 1) << @intCast(b & 31));
                }
            }

            var htk = mlx.mlx_array_new_data(htk_host.ptr, &[_]c_int{ht_sz}, 1, .uint32);
            defer own.drop(&htk);
            var htv = mlx.mlx_array_new_data(htv_host.ptr, &[_]c_int{ht_sz}, 1, .int32);
            defer own.drop(&htv);
            var bloom = mlx.mlx_array_new_data(bl_host.ptr, &[_]c_int{bl_sz}, 1, .uint32);
            defer own.drop(&bloom);
            var stat = mlx.mlx_array_new_data(&stat_host, &[_]c_int{1}, 1, .uint32);
            defer own.drop(&stat);

            var merged_2d = try tnx.hint8_moe_fused.finalizeDetI32Det5Prepared(y_acc, htk, htv, bloom, stat, shared_bf, sg_bf, m, hidden, .bfloat16, s);
            defer own.drop(&merged_2d);
            var merged_3d = mlx.mlx_array_new();
            defer own.drop(&merged_3d);
            try mlx.check(mlx.mlx_reshape(&merged_3d, merged_2d, &[_]c_int{ 1, m, hidden }, 3, s));

            for ([_]bool{ true, false }) |with_inj| {
                const iw_opt: ?mlx.mlx_array = if (with_inj) inj_w else null;
                var ref = try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefill(h_in, norm_w, down_lw.hint8.q, down_lw.hint8.s, iw_opt, merged_3d, prev_inj, hc_cnt, hidden, m, eps, s);
                defer ref.deinit();
                var fus = try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefillDet5Fused(h_in, norm_w, down_lw.hint8.q, down_lw.hint8.s, iw_opt, y_acc, htk, htv, bloom, stat, shared_bf, sg_bf, prev_inj, hc_cnt, hidden, m, eps, s);
                defer fus.deinit();

                try evalAll(&[_]mlx.mlx_array{ ref.h_next, ref.inv_rms, ref.act_q, ref.act_s, fus.h_next, fus.inv_rms, fus.act_q, fus.act_s });
                const n_h: usize = @intCast(m * k_w);
                const n_ir: usize = @intCast(m * hc_cnt);
                const n_aq: usize = @intCast(m * 256);
                const n_as: usize = @intCast(m);
                try testing.expectEqualSlices(
                    u16,
                    (mlx.mlx_array_data_bfloat16(ref.h_next) orelse return error.Unreadable)[0..n_h],
                    (mlx.mlx_array_data_bfloat16(fus.h_next) orelse return error.Unreadable)[0..n_h],
                );
                const ir_r = (mlx.mlx_array_data_float32(ref.inv_rms) orelse return error.Unreadable)[0..n_ir];
                const ir_f = (mlx.mlx_array_data_float32(fus.inv_rms) orelse return error.Unreadable)[0..n_ir];
                for (ir_r, ir_f) |a, b| try testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
                const aq_r = try readF32(ref.act_q, s);
                defer alloc.free(aq_r);
                const aq_f = try readF32(fus.act_q, s);
                defer alloc.free(aq_f);
                try testing.expectEqualSlices(f32, aq_r[0..n_aq], aq_f[0..n_aq]);
                const as_r = (mlx.mlx_array_data_float32(ref.act_s) orelse return error.Unreadable)[0..n_as];
                const as_f = (mlx.mlx_array_data_float32(fus.act_s) orelse return error.Unreadable)[0..n_as];
                for (as_r, as_f) |a, b| try testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
                if (with_inj) {
                    try evalAll(&[_]mlx.mlx_array{ ref.inj, fus.inj });
                    const n_ij: usize = @intCast(m * hc_cnt);
                    try testing.expectEqualSlices(
                        u16,
                        (mlx.mlx_array_data_bfloat16(ref.inj) orelse return error.Unreadable)[0..n_ij],
                        (mlx.mlx_array_data_bfloat16(fus.inj) orelse return error.Unreadable)[0..n_ij],
                    );
                }
            }
        }
    }
    std.debug.print("=== W17J DET5_HC_FUSE Parity M=64,513 ovf=0/1 inj=0/1 exact_bit_id=yes ===\n", .{});

    if (std.c.getenv("QWEN4_ROOFLINE") != null) {
        const makeZero = struct {
            fn call(sh: []const c_int, dt: mlx.mlx_dtype, st: mlx.mlx_stream) !mlx.mlx_array {
                var arr = mlx.mlx_array_new();
                defer own.drop(&arr);
                try mlx.check(mlx.mlx_zeros(&arr, sh.ptr, sh.len, dt, st));
                return own.take(&arr).unwrap();
            }
        }.call;
        var htk_z = try makeZero(&[_]c_int{ht_sz}, .uint32, s);
        defer own.drop(&htk_z);
        var htv_z = try makeZero(&[_]c_int{ht_sz}, .int32, s);
        defer own.drop(&htv_z);
        var bl_z = try makeZero(&[_]c_int{bl_sz}, .uint32, s);
        defer own.drop(&bl_z);
        var st_z = try makeZero(&[_]c_int{1}, .uint32, s);
        defer own.drop(&st_z);
        try evalAll(&[_]mlx.mlx_array{ htk_z, htv_z, bl_z, st_z });

        for ([_]c_int{ 8192, 17724 }) |mb| {
            var h_in = try makeRandBf16(@intCast(18010 + mb), &[_]c_int{ 1, mb, k_w }, 0.25, s);
            defer own.drop(&h_in);
            var y_acc = try makeZero(&[_]c_int{ mb, hidden }, .int32, s);
            defer own.drop(&y_acc);
            var shared_bf = try makeRandBf16(@intCast(18030 + mb), &[_]c_int{ mb, hidden }, 0.25, s);
            defer own.drop(&shared_bf);
            var sg_bf = try makeRandBf16(@intCast(18040 + mb), &[_]c_int{mb}, 0.8, s);
            defer own.drop(&sg_bf);
            var prev_inj = try makeRandBf16(@intCast(18050 + mb), &[_]c_int{ 1, mb, hc_cnt, 1 }, 0.5, s);
            defer own.drop(&prev_inj);

            try evalAll(&[_]mlx.mlx_array{ h_in, y_acc, shared_bf, sg_bf, prev_inj });
            {
                var mg = try tnx.hint8_moe_fused.finalizeDetI32Det5Prepared(y_acc, htk_z, htv_z, bl_z, st_z, shared_bf, sg_bf, mb, hidden, .bfloat16, s);
                defer own.drop(&mg);
                var ref = try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefill(h_in, norm_w, down_lw.hint8.q, down_lw.hint8.s, inj_w, mg, prev_inj, hc_cnt, hidden, mb, eps, s);
                defer ref.deinit();
                var fus = try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefillDet5Fused(h_in, norm_w, down_lw.hint8.q, down_lw.hint8.s, inj_w, y_acc, htk_z, htv_z, bl_z, st_z, shared_bf, sg_bf, prev_inj, hc_cnt, hidden, mb, eps, s);
                defer fus.deinit();
                try evalAll(&[_]mlx.mlx_array{ ref.act_q, fus.act_q });
            }
            var t_sep: f64 = 1e9;
            var t_fus: f64 = 1e9;
            for (0..4) |_| {
                {
                    var clk = RooflineClock.begin();
                    var mg = try tnx.hint8_moe_fused.finalizeDetI32Det5Prepared(y_acc, htk_z, htv_z, bl_z, st_z, shared_bf, sg_bf, mb, hidden, .bfloat16, s);
                    defer own.drop(&mg);
                    var ref = try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefill(h_in, norm_w, down_lw.hint8.q, down_lw.hint8.s, inj_w, mg, prev_inj, hc_cnt, hidden, mb, eps, s);
                    defer ref.deinit();
                    clk.markEncode();
                    try evalAll(&[_]mlx.mlx_array{ ref.h_next, ref.inv_rms, ref.act_q, ref.act_s, ref.inj });
                    const smp = clk.finish(1);
                    if (smp.call_ms < t_sep) t_sep = smp.call_ms;
                }
                {
                    var clk = RooflineClock.begin();
                    var fus = try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefillDet5Fused(h_in, norm_w, down_lw.hint8.q, down_lw.hint8.s, inj_w, y_acc, htk_z, htv_z, bl_z, st_z, shared_bf, sg_bf, prev_inj, hc_cnt, hidden, mb, eps, s);
                    defer fus.deinit();
                    clk.markEncode();
                    try evalAll(&[_]mlx.mlx_array{ fus.h_next, fus.inv_rms, fus.act_q, fus.act_s, fus.inj });
                    const smp = clk.finish(1);
                    if (smp.call_ms < t_fus) t_fus = smp.call_ms;
                }
            }
            std.debug.print("  [w17j det5-hc S={d}] sep(m45+hc15)={d:.3}ms (38x={d:.2}ms) | fused(hc15_w3)={d:.3}ms (38x={d:.2}ms)\n", .{
                mb, t_sep, t_sep * 38.0, t_fus, t_fus * 38.0,
            });
        }
    }
}

test "gpu-q4h8: w17j_mode34_bm16 router topk gate prefill BM=16 and BM=32 parity and 4-repeat" {
    if (mlx.noGpuBackend() or !tnx.nax()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    const k_dim: c_int = 2048;
    const e_cnt: c_int = 256;
    const topk: c_int = 8;
    var w_r = try makeRandBf16(18101, &[_]c_int{ k_dim, e_cnt }, 0.05, s);
    defer own.drop(&w_r);
    var w_sg = try makeRandBf16(18102, &[_]c_int{ k_dim, 1 }, 0.05, s);
    defer own.drop(&w_sg);

    for ([_]c_int{ 8, 64 }) |m_rows| {
        var x = try makeRandBf16(@intCast(18110 + m_rows), &[_]c_int{ m_rows, k_dim }, 0.35, s);
        defer own.drop(&x);
        try evalAll(&[_]mlx.mlx_array{ x, w_r, w_sg });

        var r_logits = mlx.mlx_array_new();
        defer own.drop(&r_logits);
        try mlx.check(mlx.mlx_matmul(&r_logits, x, w_r, s));
        var routed_ref = try h8m.routeTopK(r_logits, topk, .bfloat16, .{ .x = x, .w = w_sg }, s);
        defer {
            own.drop(&routed_ref.inds);
            own.drop(&routed_ref.scores);
            own.drop(&routed_ref.gate_logit);
        }

        var got = try tnx.hint8_moe_fused.moeRouterTopKGatePrefill(x, w_r, w_sg, topk, .bfloat16, s);
        defer got.deinit();

        try evalAll(&[_]mlx.mlx_array{ routed_ref.inds, routed_ref.scores, routed_ref.gate_logit, got.inds_u32, got.scores, got.sg_logit });
        const ind_r = try readF32(routed_ref.inds, s);
        defer alloc.free(ind_r);
        const ind_g = try readF32(got.inds_u32, s);
        defer alloc.free(ind_g);
        const sc_r = try readF32(routed_ref.scores, s);
        defer alloc.free(sc_r);
        const sc_g = try readF32(got.scores, s);
        defer alloc.free(sc_g);
        const sg_r = try readF32(routed_ref.gate_logit, s);
        defer alloc.free(sg_r);
        const sg_g = try readF32(got.sg_logit, s);
        defer alloc.free(sg_g);

        try testing.expect(cosine(sc_r, sc_g) > 0.9999);
        try testing.expect(cosine(sg_r, sg_g) > 0.99999);

        const n_pairs: usize = @intCast(m_rows * topk);
        const n_rows: usize = @intCast(m_rows);
        const sc0 = try alloc.dupe(u16, (mlx.mlx_array_data_bfloat16(got.scores) orelse return error.Unreadable)[0..n_pairs]);
        defer alloc.free(sc0);
        const sg0 = try alloc.dupe(u16, (mlx.mlx_array_data_bfloat16(got.sg_logit) orelse return error.Unreadable)[0..n_rows]);
        defer alloc.free(sg0);

        // Verify top-k indices set equality per row
        for (0..n_rows) |r_i| {
            var matched: usize = 0;
            for (0..@intCast(topk)) |k0| {
                const v = ind_r[r_i * @as(usize, @intCast(topk)) + k0];
                for (0..@intCast(topk)) |k1| {
                    if (ind_g[r_i * @as(usize, @intCast(topk)) + k1] == v) {
                        matched += 1;
                        break;
                    }
                }
            }
            try testing.expectEqual(@as(usize, @intCast(topk)), matched);
        }

        for (0..4) |_| {
            var rep = try tnx.hint8_moe_fused.moeRouterTopKGatePrefill(x, w_r, w_sg, topk, .bfloat16, s);
            defer rep.deinit();
            try evalAll(&[_]mlx.mlx_array{ rep.scores, rep.sg_logit });
            try testing.expectEqualSlices(u16, sc0, (mlx.mlx_array_data_bfloat16(rep.scores) orelse return error.Unreadable)[0..n_pairs]);
            try testing.expectEqualSlices(u16, sg0, (mlx.mlx_array_data_bfloat16(rep.sg_logit) orelse return error.Unreadable)[0..n_rows]);
        }
        std.debug.print("=== W17J MODE34 Router M={d} cos_sc={d:.6} cos_sg={d:.6} 4rep=yes ===\n", .{ m_rows, cosine(sc_r, sc_g), cosine(sg_r, sg_g) });
    }
}

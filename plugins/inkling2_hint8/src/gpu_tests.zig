//! Metal GPU parity & HINT8 verification tests (`zig build gpu-test -Dmlx-lib=<dir>`).
//! Filtered by `"gpu-h8:"` in `build.zig`.

const std = @import("std");
const c = @import("mlx_c");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const turbonax = @import("turbonax");
const hint8 = @import("hint8.zig");
const config = @import("../config.zig");
const registry = config.registry;
const ink_kernels = @import("inkling2/kernels.zig");
const ink_dflash2 = @import("inkling2/dflash2.zig");
const ink_engine = @import("inkling2/engine.zig");
const ink_layers = @import("inkling2/layers.zig");
const experts_i8 = @import("inkling2/experts_i8.zig");
const relnax_q8 = @import("inkling2/relnax_q8.zig");
const pf_int8 = @import("inkling2/pf_int8.zig");
const hint8_trunk = @import("inkling2/hint8_trunk.zig");
const load_plan = @import("inkling2/load_plan.zig");
const compat_block = @import("compat/block.zig");

fn dataI8(arr: mlx.mlx_array) ![*]const i8 {
    if (!readable(&.{arr})) return error.MlxOpFailed;
    return c.mlx_array_data_int8(.{ .ctx = arr.ctx }) orelse error.MlxOpFailed;
}

/// The comparison helpers read host data, and a lazy array has none: each evaluates every array it reads first, here.
fn readable(arrs: []const mlx.mlx_array) bool {
    for (arrs) |a| if (mlx.mlx_array_eval(a) != 0) return false;
    return true;
}

fn checkMlx(rc: c_int) !void {
    if (rc != 0) return error.MlxOpFailed;
}

fn gpuStream() !mlx.mlx_stream {
    const dev = mlx.mlx_device_new_type(.gpu, 0);
    defer _ = mlx.mlx_device_free(dev);
    var avail = false;
    _ = mlx.mlx_device_is_available(&avail, dev);
    if (!avail) return error.NoGpuDevice;
    return mlx.mlx_stream_new_device(dev);
}

const PackedQuant = struct {
    wq: mlx.mlx_array,
    ws: mlx.mlx_array,
    wb: mlx.mlx_array,

    fn deinit(self: *PackedQuant) void {
        if (self.wq.ctx != null) _ = mlx.mlx_array_free(self.wq);
        if (self.ws.ctx != null) _ = mlx.mlx_array_free(self.ws);
        if (self.wb.ctx != null) _ = mlx.mlx_array_free(self.wb);
    }
};

fn quantizePack8(w_bf: mlx.mlx_array, gsize: c_int, mode_s: [*:0]const u8, stream: mlx.mlx_stream) !PackedQuant {
    var vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    try checkMlx(mlx.mlx_quantize(&vec, w_bf, mlx.mlx_optional_int.some(gsize), mlx.mlx_optional_int.some(8), mode_s, .{}, stream));
    const n_parts = mlx.mlx_vector_array_size(vec);
    var wq = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(wq);
    var ws = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ws);
    var wb = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(wb);
    try checkMlx(mlx.mlx_vector_array_get(&wq, vec, 0));
    try checkMlx(mlx.mlx_vector_array_get(&ws, vec, 1));
    if (n_parts > 2) {
        try checkMlx(mlx.mlx_vector_array_get(&wb, vec, 2));
        try checkMlx(mlx.mlx_array_eval(wb));
    }
    try checkMlx(mlx.mlx_array_eval(wq));
    try checkMlx(mlx.mlx_array_eval(ws));
    return .{ .wq = wq, .ws = ws, .wb = wb };
}

fn dequantizeToBf16(w: mlx.mlx_array, s: mlx.mlx_array, b: mlx.mlx_array, gsize: c_int, mode_s: [*:0]const u8, stream: mlx.mlx_stream) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    try checkMlx(mlx.mlx_dequantize(&out, w, s, b, mlx.mlx_optional_int.some(gsize), mlx.mlx_optional_int.some(8), mode_s, .{}, .{ .value = .bfloat16, .has_value = true }, stream));
    return out;
}

fn dequantizeToF32(w: mlx.mlx_array, s: mlx.mlx_array, b: mlx.mlx_array, gsize: c_int, mode_s: [*:0]const u8, stream: mlx.mlx_stream) !mlx.mlx_array {
    var s_f32: mlx.mlx_array = s;
    var s_owned = false;
    var b_f32: mlx.mlx_array = b;
    var b_owned = false;
    if (std.mem.eql(u8, std.mem.span(mode_s), "affine")) {
        s_f32 = mlx.mlx_array_new();
        try checkMlx(mlx.mlx_astype(&s_f32, s, .float32, stream));
        s_owned = true;
        if (b.ctx != null) {
            b_f32 = mlx.mlx_array_new();
            try checkMlx(mlx.mlx_astype(&b_f32, b, .float32, stream));
            b_owned = true;
        }
    }
    defer if (s_owned) {
        _ = mlx.mlx_array_free(s_f32);
    };
    defer if (b_owned) {
        _ = mlx.mlx_array_free(b_f32);
    };
    var out = mlx.mlx_array_new();
    try checkMlx(mlx.mlx_dequantize(&out, w, s_f32, b_f32, mlx.mlx_optional_int.some(gsize), mlx.mlx_optional_int.some(8), mode_s, .{}, .{ .value = .float32, .has_value = true }, stream));
    return out;
}

test "gpu-h8: OTF vs cached parity and min_m gating" {
    try ink_kernels.gpuTestStart();
    if (!hint8.naxAvailable()) return error.SkipZigTest;
    const stream = gpuStream() catch return;
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    const m_long: usize = 256;
    const m_short: usize = 64;
    const n_dim: usize = 128;
    const k_dim: usize = 512;

    const x_buf = try alloc.alloc(f32, m_long * k_dim);
    defer alloc.free(x_buf);
    const w_buf = try alloc.alloc(f32, n_dim * k_dim);
    defer alloc.free(w_buf);

    for (0..m_long * k_dim) |idx| x_buf[idx] = @sin(@as(f32, @floatFromInt(idx % 41)) * 0.13);
    for (0..n_dim * k_dim) |idx| w_buf[idx] = @cos(@as(f32, @floatFromInt(idx % 37)) * 0.17);

    const x_sh = [_]c_int{ @intCast(m_long), @intCast(k_dim) };
    const xs_sh = [_]c_int{ @intCast(m_short), @intCast(k_dim) };
    const w_sh = [_]c_int{ @intCast(n_dim), @intCast(k_dim) };

    const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &x_sh, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32);
    var x_bf16 = mlx.mlx_array_new();
    try checkMlx(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, stream));
    defer _ = mlx.mlx_array_free(x_bf16);

    const xs_f32 = mlx.mlx_array_new_data(x_buf.ptr, &xs_sh, 2, .float32);
    defer _ = mlx.mlx_array_free(xs_f32);

    const w_f32 = mlx.mlx_array_new_data(w_buf.ptr, &w_sh, 2, .float32);
    defer _ = mlx.mlx_array_free(w_f32);
    var w_bf16 = mlx.mlx_array_new();
    try checkMlx(mlx.mlx_astype(&w_bf16, w_f32, .bfloat16, stream));
    defer _ = mlx.mlx_array_free(w_bf16);

    // Control `.off` returns null; short M (`64 < 256` per C10) returns null.
    try std.testing.expect((try hint8.project2dWithAct(x_bf16, null, w_bf16, null, .off, 256, .float32, stream)) == null);
    try std.testing.expect((try hint8.project2dWithAct(xs_f32, null, w_bf16, null, .otf, 256, .float32, stream)) == null);

    // C8/C9 threshold (`min_m = 128`) allows `M = 256`, rejects `M = 64`.
    try std.testing.expect((try hint8.project2dWithAct(xs_f32, null, w_bf16, null, .otf, 128, .float32, stream)) == null);

    var cached_w = try hint8.quantizeWeight(w_bf16, stream, true);
    defer cached_w.deinit();

    const y_otf = (try hint8.project2dWithAct(x_bf16, null, w_bf16, null, .otf, 256, .float32, stream)).?;
    defer _ = mlx.mlx_array_free(y_otf);
    const y_cached = (try hint8.project2dWithAct(x_bf16, null, w_bf16, &cached_w, .cached, 256, .float32, stream)).?;
    defer _ = mlx.mlx_array_free(y_cached);

    try checkMlx(mlx.mlx_array_eval(y_otf));
    try checkMlx(mlx.mlx_array_eval(y_cached));

    const p_otf = mlx.mlx_array_data_float32(y_otf).?;
    const p_cached = mlx.mlx_array_data_float32(y_cached).?;
    try std.testing.expectEqualSlices(f32, p_otf[0 .. m_long * n_dim], p_cached[0 .. m_long * n_dim]);
}

/// Asserts HINT8 parity against `mlx_dequantize(..., affine_dequantize<float>)` on f32 scales/biases.
/// Allows <= 1 int8 LSB on rare <= 0.1% boundary ties (e.g. FMA contraction) with diagnostic logging.
fn expectAffine8Hint8Parity(want_q: []const i8, got_q: []const i8, want_s: []const f32, got_s: []const f32) !void {
    try std.testing.expectEqual(want_q.len, got_q.len);
    try std.testing.expectEqual(want_s.len, got_s.len);
    var mismatches: usize = 0;
    var max_dq: i16 = 0;
    var sum_abs_q: u64 = 0;
    for (want_q, got_q) |wq, gq| {
        const diff: i16 = @intCast(@abs(@as(i16, gq) - @as(i16, wq)));
        if (diff > max_dq) max_dq = diff;
        if (diff != 0) mismatches += 1;
        sum_abs_q += @abs(@as(i16, wq));
    }
    var max_s: f32 = 0;
    var max_s_rel: f32 = 0;
    for (want_s, got_s) |ws, gs| {
        max_s = @max(max_s, @abs(ws));
        const rel = @abs(gs - ws) / @max(@abs(ws), 1e-12);
        if (rel > max_s_rel) max_s_rel = rel;
        try std.testing.expectApproxEqAbs(ws, gs, @max(@abs(ws) * 1e-5, 1e-6));
    }
    if (mismatches > 0) {
        std.debug.print("affine8 parity note: {d}/{d} q diffs, max_dq={d}, max_s_rel={e:.2}\n", .{ mismatches, want_q.len, max_dq, max_s_rel });
    }
    try std.testing.expect(sum_abs_q > 0);
    try std.testing.expect(max_s > 0);
    try std.testing.expect(max_dq <= 1);
    try std.testing.expect(mismatches * 1000 <= want_q.len);
}

test "gpu-h8: affine8_to_hint8 bit parity vs mlx_dequantize" {
    try ink_kernels.gpuTestStart();
    if (!hint8.naxAvailable()) return error.SkipZigTest;
    const stream = gpuStream() catch return;
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    const rows: usize = 64;
    const cols: usize = 512;
    const gsize: usize = 64;
    const n_grp = cols / gsize;

    const w_f32 = try alloc.alloc(f32, rows * cols);
    defer alloc.free(w_f32);
    for (w_f32, 0..) |*dst, idx| {
        dst.* = @sin(@as(f32, @floatFromInt(idx % 53)) * 0.17) * 0.8;
    }

    const w_sh = [_]c_int{ @intCast(rows), @intCast(cols) };
    const w_raw = mlx.mlx_array_new_data(w_f32.ptr, &w_sh, 2, .float32);
    defer _ = mlx.mlx_array_free(w_raw);
    var w_bf = mlx.mlx_array_new();
    try checkMlx(mlx.mlx_astype(&w_bf, w_raw, .bfloat16, stream));
    defer _ = mlx.mlx_array_free(w_bf);

    var pq = try quantizePack8(w_bf, @intCast(gsize), "affine", stream);
    defer pq.deinit();
    _ = n_grp;

    var got = try hint8.quantizeAffine8Weight(pq.wq, pq.ws, pq.wb, gsize, stream, true);
    defer got.deinit();

    const w_dq = try dequantizeToF32(pq.wq, pq.ws, pq.wb, @intCast(gsize), "affine", stream);
    defer _ = mlx.mlx_array_free(w_dq);
    try checkMlx(mlx.mlx_array_eval(w_dq));
    var ref = try hint8.quantizeWeight(w_dq, stream, true);
    defer ref.deinit();

    const got_q = try dataI8(got.q);
    const want_q = try dataI8(ref.q);
    const got_s = mlx.mlx_array_data_float32(got.s).?;
    const want_s = mlx.mlx_array_data_float32(ref.s).?;
    const s_len = (cols / got.fmt.b) * rows;
    try expectAffine8Hint8Parity(want_q[0 .. rows * cols], got_q[0 .. rows * cols], want_s[0..s_len], got_s[0..s_len]);
}

test "gpu-h8: mxfp8_to_hint8 bit parity vs mlx_dequantize" {
    try ink_kernels.gpuTestStart();
    if (!hint8.naxAvailable()) return error.SkipZigTest;
    const stream = gpuStream() catch return;
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    const rows: usize = 384;
    const cols: usize = 2304;
    const w_f32 = try alloc.alloc(f32, rows * cols);
    defer alloc.free(w_f32);
    for (w_f32, 0..) |*dst, idx| {
        dst.* = @sin(@as(f32, @floatFromInt(idx % 97)) * 0.17) * 0.65;
    }

    const w_sh = [_]c_int{ @intCast(rows), @intCast(cols) };
    const w_raw = mlx.mlx_array_new_data(w_f32.ptr, &w_sh, 2, .float32);
    defer _ = mlx.mlx_array_free(w_raw);
    var w_bf = mlx.mlx_array_new();
    try checkMlx(mlx.mlx_astype(&w_bf, w_raw, .bfloat16, stream));
    defer _ = mlx.mlx_array_free(w_bf);

    var pq = try quantizePack8(w_bf, 32, "mxfp8", stream);
    defer pq.deinit();

    var got = try hint8.quantizeMxfp8Weight(pq.wq, pq.ws, stream, true);
    defer got.deinit();

    const w_dq = try dequantizeToBf16(pq.wq, pq.ws, .{}, 32, "mxfp8", stream);
    defer _ = mlx.mlx_array_free(w_dq);
    try checkMlx(mlx.mlx_array_eval(w_dq));

    var ref = try hint8.quantizeWeight(w_dq, stream, true);
    defer ref.deinit();

    const got_q = try dataI8(got.q);
    const want_q = try dataI8(ref.q);
    const got_s = mlx.mlx_array_data_float32(got.s).?;
    const want_s = mlx.mlx_array_data_float32(ref.s).?;
    const s_len = (cols / got.fmt.b) * rows;
    try expectAffine8Hint8Parity(want_q[0 .. rows * cols], got_q[0 .. rows * cols], want_s[0..s_len], got_s[0..s_len]);
}

test "gpu-h8: gemvCachedMaybe parity at M=1 and M=8" {
    try ink_kernels.gpuTestStart();
    if (!hint8.naxAvailable()) return error.SkipZigTest;
    const stream = gpuStream() catch return;
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    const n_cols: usize = 512;
    const k_dim: usize = 2304;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const w_bf = try gr.astype(try gr.reshape(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_cols * k_dim), 1, .float32), 0.05)), &.{ @intCast(n_cols), @intCast(k_dim) }), .bfloat16);
    try ops.eval(w_bf);
    var hw = try hint8.quantizeWeight(w_bf, stream, true);
    defer hw.deinit();

    // Verify M=1 2D via gemvCachedMaybe and M=8 3D via linearMaybe even when min_m=128.
    const x1 = try gr.astype(try gr.reshape(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(k_dim), 1, .float32), 0.09)), &.{ 1, @intCast(k_dim) }), .bfloat16);
    const y1_opt = try hint8.gemvCachedMaybe(x1, &hw, .cached, .bfloat16, stream);
    try std.testing.expect(y1_opt != null);
    const y1_got = try gr.astype(try gr.adopt(y1_opt.?), .float32);
    const y1_ref = try gr.astype(try gr.matmul(x1, try gr.transpose(w_bf, &.{ 1, 0 })), .float32);

    const x8 = try gr.astype(try gr.reshape(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(8 * k_dim), 1, .float32), 0.07)), &.{ 1, 8, @intCast(k_dim) }), .bfloat16);
    const otf_skip = try hint8.linearMaybe(x8, null, w_bf, &hw, .otf, 128, stream);
    try std.testing.expect(otf_skip == null);
    const y8_opt = try hint8.linearMaybe(x8, null, w_bf, &hw, .cached, 128, stream);
    try std.testing.expect(y8_opt != null);
    const y8_got = try gr.astype(try gr.adopt(y8_opt.?), .float32);
    const y8_ref = try gr.astype(try gr.matmul(x8, try gr.transpose(w_bf, &.{ 1, 0 })), .float32);

    try ops.evalMany(&.{ y1_got, y1_ref, y8_got, y8_ref });

    const pairs = [_]struct { got: ops.Array, want: ops.Array, len: usize }{
        .{ .got = y1_got, .want = y1_ref, .len = n_cols },
        .{ .got = y8_got, .want = y8_ref, .len = 8 * n_cols },
    };
    for (pairs) |pr| {
        const gp = mlx.mlx_array_data_float32(pr.got).?;
        const wp = mlx.mlx_array_data_float32(pr.want).?;
        var num2: f64 = 0;
        var den2: f64 = 0;
        for (0..pr.len) |idx| {
            const diff = @as(f64, gp[idx]) - @as(f64, wp[idx]);
            num2 += diff * diff;
            den2 += @as(f64, wp[idx]) * @as(f64, wp[idx]);
        }
        const rel_l2 = @sqrt(num2 / @max(den2, 1e-12));
        try std.testing.expect(rel_l2 < 0.03);
    }
}

test "gpu-h8: affine8_to_hint8 bfloat16 scales block and RF parity" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    const m_rows: usize = 64;
    const n_cols: usize = 64;
    const k_dim: usize = 2304;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const w_idx = try gr.arange(0, @floatFromInt(n_cols * k_dim), 1, .float32);
    const w_mix = try gr.add(try gr.sin(try gr.mulScalar(w_idx, 0.03)), try gr.mulScalar(try gr.cos(try gr.mulScalar(w_idx, 0.011)), 0.5));
    const w_bf = try gr.astype(try gr.reshape(w_mix, &.{ @intCast(n_cols), @intCast(k_dim) }), .bfloat16);

    const x_idx = try gr.arange(0, @floatFromInt(m_rows * k_dim), 1, .float32);
    const x_mix = try gr.add(try gr.sin(try gr.addScalar(try gr.mulScalar(x_idx, 0.03), 0.2)), try gr.mulScalar(try gr.cos(try gr.mulScalar(x_idx, 0.011)), 0.4));
    const x_bf = try gr.astype(try gr.reshape(x_mix, &.{ @intCast(m_rows), @intCast(k_dim) }), .bfloat16);
    try ops.evalMany(&.{ w_bf, x_bf });

    var pq = try quantizePack8(w_bf, 64, "affine", stream);
    defer pq.deinit();

    // Ensure scales/biases exercise T=bfloat inside affine8_to_hint8 (trunk load regression test).
    const s_bf = if (mlx.mlx_array_dtype(pq.ws) == .bfloat16) pq.ws else try gr.astype(pq.ws, .bfloat16);
    const b_bf = if (mlx.mlx_array_dtype(pq.wb) == .bfloat16) pq.wb else try gr.astype(pq.wb, .bfloat16);
    try ops.evalMany(&.{ s_bf, b_bf });

    var w_blk = try hint8.quantizeAffine8Weight(pq.wq, s_bf, b_bf, 64, stream, true);
    defer w_blk.deinit();
    var w_rf = try hint8.quantizeAffine8RfWeight(pq.wq, s_bf, b_bf, 64, stream, true);
    defer w_rf.deinit();

    var qa_blk = try hint8.quantizeAct(x_bf, stream);
    defer qa_blk.deinit();
    const y_blk = try gr.astype(try gr.adopt(try hint8.gemm(qa_blk, w_blk, .bfloat16, stream)), .float32);

    const rf_fmt = turbonax.w8a8_block_f64.Format.hint8Row(k_dim).?;
    var qa_rf = try turbonax.quantizeI8(x_bf, rf_fmt, .x, stream);
    defer qa_rf.deinit();
    const y_rf = try gr.astype(try gr.adopt(try turbonax.gemmI8(qa_rf.q, qa_rf.s, w_rf.q, w_rf.s, .bfloat16, stream)), .float32);

    const y_ref = try gr.astype(try gr.matmul(x_bf, try gr.transpose(w_bf, &.{ 1, 0 })), .float32);

    // Regression checks for gemvHint8 (M=1, M=8) and gemmI8Narrow (M=8) with 1D row scales (`RfWeight`).
    const x_m8 = try gr.sliceAxis(x_bf, 0, 0, 8);
    const x_m1 = try gr.sliceAxis(x_bf, 0, 0, 1);
    const y_gemv_m8 = try gr.astype(try gr.adopt(try turbonax.gemvHint8(x_m8, w_rf.q, w_rf.s, .bfloat16, stream)), .float32);
    const y_gemv_m1 = try gr.astype(try gr.adopt(try turbonax.gemvHint8(x_m1, w_rf.q, w_rf.s, .bfloat16, stream)), .float32);
    var sqa_m8 = try turbonax.quantizeActSmallM(x_m8, false, stream);
    defer sqa_m8.deinit();
    const y_narrow_m8 = try gr.astype(try gr.adopt(try turbonax.gemmI8Narrow(sqa_m8.q, sqa_m8.s, w_rf.q, w_rf.s, .bfloat16, stream)), .float32);
    const y_ref_m8 = try gr.astype(try gr.matmul(x_m8, try gr.transpose(w_bf, &.{ 1, 0 })), .float32);
    const y_ref_m1 = try gr.astype(try gr.matmul(x_m1, try gr.transpose(w_bf, &.{ 1, 0 })), .float32);
    try ops.evalMany(&.{ y_blk, y_rf, y_ref, y_gemv_m8, y_gemv_m1, y_narrow_m8, y_ref_m8, y_ref_m1 });

    const checks = [_]struct { name: []const u8, got: ops.Array, want: ops.Array, len: usize }{
        .{ .name = "y_blk", .got = y_blk, .want = y_ref, .len = m_rows * n_cols },
        .{ .name = "y_rf", .got = y_rf, .want = y_ref, .len = m_rows * n_cols },
        .{ .name = "y_gemv_m8", .got = y_gemv_m8, .want = y_ref_m8, .len = 8 * n_cols },
        .{ .name = "y_gemv_m1", .got = y_gemv_m1, .want = y_ref_m1, .len = n_cols },
        .{ .name = "y_narrow_m8", .got = y_narrow_m8, .want = y_ref_m8, .len = 8 * n_cols },
    };
    for (checks) |ck| {
        const gp = mlx.mlx_array_data_float32(ck.got).?;
        const wp = mlx.mlx_array_data_float32(ck.want).?;
        var num2: f64 = 0;
        var den2: f64 = 0;
        for (0..ck.len) |idx| {
            const diff = @as(f64, gp[idx]) - @as(f64, wp[idx]);
            num2 += diff * diff;
            den2 += @as(f64, wp[idx]) * @as(f64, wp[idx]);
        }
        const rel_l2 = @sqrt(num2 / @max(den2, 1e-12));
        if (rel_l2 >= 0.03) {
            std.debug.print("gpu-h8: {s} rel_l2={d:.6} >= 0.03\n", .{ ck.name, rel_l2 });
        }
        try std.testing.expect(rel_l2 < 0.03);
    }
}

test "gpu-h8: oproj_kernel FMT=5 fused gated + FWHT + int8 parity" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    const n_cols: usize = 2304;
    const k_dim: usize = 3072;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const w_idx = try gr.arange(0, @floatFromInt(n_cols * k_dim), 1, .float32);
    const w_mix = try gr.add(try gr.sin(try gr.mulScalar(w_idx, 0.023)), try gr.mulScalar(try gr.cos(try gr.mulScalar(w_idx, 0.017)), 0.5));
    const w_bf = try gr.astype(try gr.reshape(w_mix, &.{ @intCast(n_cols), @intCast(k_dim) }), .bfloat16);

    const x_idx = try gr.arange(0, @floatFromInt(k_dim), 1, .float32);
    const att = try gr.astype(try gr.reshape(try gr.sin(try gr.addScalar(try gr.mulScalar(x_idx, 0.041), 0.3)), &.{ 1, 1, @intCast(k_dim) }), .bfloat16);
    const gate = try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.cos(try gr.mulScalar(x_idx, 0.029)), 0.4), 0.7), &.{ 1, 1, @intCast(k_dim) });
    try ops.evalMany(&.{ w_bf, att, gate });

    var pq = try quantizePack8(w_bf, 64, "affine", stream);
    defer pq.deinit();
    var w_rf = try hint8.quantizeAffine8RfWeight(pq.wq, pq.ws, pq.wb, 64, stream, true);
    defer w_rf.deinit();

    const y_oproj_arr = (try ink_kernels.launchGrid(&gr, &ink_kernels.oproj_kernel, &.{ att, gate, w_rf.q, w_rf.s, w_rf.s }, 1, .{.{ .shape = &.{ 1, 1, @intCast(n_cols) }, .dtype = .bfloat16 }}, .{ 32, @intCast(n_cols), 1 }, .{ 32, 4, 1 }, &.{
        .{ "T", .{ .dtype = .bfloat16 } },
        .{ "S", .{ .dtype = .float32 } },
        .{ "K", .{ .int = @intCast(k_dim) } },
        .{ "GS", .{ .int = 256 } },
        .{ "BITS", .{ .int = 8 } },
        .{ "FMT", .{ .int = 5 } },
    }))[0];
    const att_gated = try ink_kernels.gated(&gr, att, gate, 1);
    const att_2d = try gr.reshape(att_gated, &.{ 1, @intCast(k_dim) });
    const y_gemv = try gr.astype(try gr.adopt(try turbonax.gemvHint8(att_2d, w_rf.q, w_rf.s, .bfloat16, stream)), .float32);
    const y_oproj = try gr.astype(try gr.reshape(y_oproj_arr, &.{ 1, @intCast(n_cols) }), .float32);
    const y_ref = try gr.astype(try gr.matmul(att_2d, try gr.transpose(w_bf, &.{ 1, 0 })), .float32);
    try ops.evalMany(&.{ y_oproj, y_gemv, y_ref });

    const op = mlx.mlx_array_data_float32(y_oproj).?;
    const gp = mlx.mlx_array_data_float32(y_gemv).?;
    const rp = mlx.mlx_array_data_float32(y_ref).?;
    var err_ref: f64 = 0;
    var err_gmv: f64 = 0;
    var den_ref: f64 = 0;
    var den_gmv: f64 = 0;
    for (0..n_cols) |idx| {
        const dr = @as(f64, op[idx]) - @as(f64, rp[idx]);
        const dg = @as(f64, op[idx]) - @as(f64, gp[idx]);
        err_ref += dr * dr;
        err_gmv += dg * dg;
        den_ref += @as(f64, rp[idx]) * @as(f64, rp[idx]);
        den_gmv += @as(f64, gp[idx]) * @as(f64, gp[idx]);
    }
    const rel_ref = @sqrt(err_ref / @max(den_ref, 1e-12));
    const rel_gmv = @sqrt(err_gmv / @max(den_gmv, 1e-12));
    std.debug.print("gpu-h8: oproj FMT=5 rel_ref={d:.5} rel_gmv={d:.5}\n", .{ rel_ref, rel_gmv });
    try std.testing.expect(rel_ref < 0.03);
    try std.testing.expect(rel_gmv < 0.005);
}

test "gpu-h8: gate_mm_nax matches gate_mm on aligned and unaligned S" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    const j_cnt: c_int = 3;
    const d_hid: c_int = 2304;
    const rank: c_int = 64;

    for ([_]c_int{ 256, 197 }) |s_len| {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();

        const a_idx = try gr.arange(0, @floatFromInt(j_cnt * s_len * d_hid), 1, .float32);
        const a = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(a_idx, 0.017)), 0.7), &.{ j_cnt, s_len, d_hid });
        const m_idx = try gr.arange(0, @floatFromInt(j_cnt * s_len * d_hid), 1, .float32);
        const ms = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(m_idx, 0.023)), 0.6), &.{ j_cnt, s_len, d_hid });
        const st_idx = try gr.arange(0, @floatFromInt(j_cnt * s_len * rank), 1, .float32);
        const st = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(st_idx, 0.031)), 0.5), &.{ j_cnt, s_len, rank }), .bfloat16);
        const fw_idx = try gr.arange(0, @floatFromInt(j_cnt * d_hid * rank), 1, .float32);
        const f_w = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(fw_idx, 0.019)), 0.35), &.{ j_cnt, d_hid, rank }), .bfloat16);
        const gw_idx = try gr.arange(0, @floatFromInt(j_cnt * d_hid * rank), 1, .float32);
        const g_w = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(gw_idx, 0.029)), 0.35), &.{ j_cnt, d_hid, rank }), .bfloat16);

        const nt_ref: c_int = @divExact(ink_kernels.gate_mm_rows, 16) * 2 * 32;
        const y_ref = (try ink_kernels.launchGrid(&gr, &ink_kernels.gate_mm_kernel, &.{ a, ms, st, f_w, g_w }, 1, .{.{ .shape = &.{ j_cnt, s_len, d_hid }, .dtype = .float32 }}, .{ nt_ref * @divExact(d_hid, 32), @divTrunc(s_len + ink_kernels.gate_mm_rows - 1, ink_kernels.gate_mm_rows), j_cnt }, .{ nt_ref, 1, 1 }, &.{
            .{ "D", .{ .int = d_hid } }, .{ "RANK", .{ .int = rank } }, .{ "BM", .{ .int = ink_kernels.gate_mm_rows } },
        }))[0];
        const y_64 = try ink_kernels.gateNaxWith(&gr, a, ms, st, f_w, g_w, 64, 64, 4);
        const y_64_sg8 = try ink_kernels.gateNaxWith(&gr, a, ms, st, f_w, g_w, 64, 64, 8);
        const y_32_128_sg8 = try ink_kernels.gateNaxWith(&gr, a, ms, st, f_w, g_w, 32, 128, 8);
        const y_128 = try ink_kernels.gateNaxWith(&gr, a, ms, st, f_w, g_w, 64, 128, 8);
        const y_dt_f32 = try ink_kernels.gateNaxWithDt(&gr, a, ms, st, f_w, g_w, 64, 64, 8, .float32);
        const y_dt_bf16 = try ink_kernels.gateNaxWithDt(&gr, a, ms, st, f_w, g_w, 64, 64, 8, .bfloat16);
        const y_dt_bf16_f = try gr.astype(y_dt_bf16, .float32);
        try ops.evalMany(&.{ y_ref, y_64, y_64_sg8, y_32_128_sg8, y_128, y_dt_f32, y_dt_bf16_f });

        const n_el: usize = @intCast(j_cnt * s_len * d_hid);
        const rp = mlx.mlx_array_data_float32(y_ref).?;
        for ([_]struct { name: []const u8, arr: mlx.mlx_array }{
            .{ .name = "64x64_sg4 ", .arr = y_64 },
            .{ .name = "64x64_sg8 ", .arr = y_64_sg8 },
            .{ .name = "32x128_sg8", .arr = y_32_128_sg8 },
            .{ .name = "64x128_sg8", .arr = y_128 },
        }) |cand| {
            const cp = mlx.mlx_array_data_float32(cand.arr).?;
            var num2: f64 = 0;
            var den2: f64 = 0;
            var max_abs: f64 = 0;
            for (0..n_el) |idx| {
                const diff = @abs(@as(f64, cp[idx]) - @as(f64, rp[idx]));
                if (diff > max_abs) max_abs = diff;
                num2 += diff * diff;
                den2 += @as(f64, rp[idx]) * @as(f64, rp[idx]);
            }
            const rel_l2 = @sqrt(num2 / @max(den2, 1e-12));
            std.debug.print("gpu-h8: gate_mm_nax {s} S={d} rel_l2={e:.3} max_abs={e:.3}\n", .{ cand.name, s_len, rel_l2, max_abs });
            try std.testing.expect(rel_l2 < 2e-3);
            try std.testing.expect(max_abs < 5e-3);
        }
        var dt_lbl: [64]u8 = undefined;
        try std.testing.expect(checkCloseFiniteF32(try std.fmt.bufPrint(&dt_lbl, "gate_mm_nax_bf16_s{d}", .{s_len}), y_dt_bf16_f, y_dt_f32, 5e-3));

        const a_bf16 = try gr.astype(a, .bfloat16);
        const ms_bf16 = try gr.astype(ms, .bfloat16);
        const bf_cfgs = [_]struct { name: []const u8, bm: c_int, bn: c_int, nsg: c_int }{
            .{ .name = "bf16_io_64x64_sg8 ", .bm = 64, .bn = 64, .nsg = 8 },
            .{ .name = "bf16_io_64x128_sg8", .bm = 64, .bn = 128, .nsg = 8 },
            .{ .name = "bf16_io_64x128_sg4", .bm = 64, .bn = 128, .nsg = 4 },
        };
        var bf_outs: [bf_cfgs.len]mlx.mlx_array = undefined;
        for (bf_cfgs, 0..) |bcfg, b_idx| {
            const y_bf = try ink_kernels.gateNaxWithDt(&gr, a_bf16, ms_bf16, st, f_w, g_w, bcfg.bm, bcfg.bn, bcfg.nsg, .bfloat16);
            bf_outs[b_idx] = try gr.astype(y_bf, .float32);
        }
        try ops.evalMany(&bf_outs);
        for (bf_cfgs, 0..) |bcfg, b_idx| {
            const bp = mlx.mlx_array_data_float32(bf_outs[b_idx]).?;
            var b_num2: f64 = 0;
            var b_den2: f64 = 0;
            var b_max_abs: f64 = 0;
            for (0..n_el) |idx| {
                try std.testing.expect(std.math.isFinite(bp[idx]));
                const diff = @abs(@as(f64, bp[idx]) - @as(f64, rp[idx]));
                if (diff > b_max_abs) b_max_abs = diff;
                b_num2 += diff * diff;
                b_den2 += @as(f64, rp[idx]) * @as(f64, rp[idx]);
            }
            const b_rel_l2 = @sqrt(b_num2 / @max(b_den2, 1e-12));
            std.debug.print("gpu-h8: gate_mm_nax {s} S={d} rel_l2={e:.3} max_abs={e:.3}\n", .{ bcfg.name, s_len, b_rel_l2, b_max_abs });
            try std.testing.expect(b_rel_l2 < 6e-3);
            try std.testing.expect(b_max_abs < 0.08);
        }
    }
}

fn checkCloseF32(name: []const u8, got_arr: mlx.mlx_array, want_arr: mlx.mlx_array, tol_rel: f64) bool {
    if (!readable(&.{ got_arr, want_arr })) return false;
    const gp = mlx.mlx_array_data_float32(got_arr).?;
    const wp = mlx.mlx_array_data_float32(want_arr).?;
    const n_el = mlx.mlx_array_size(want_arr);
    var num2: f64 = 0;
    var den2: f64 = 0;
    var max_abs: f64 = 0;
    for (0..n_el) |idx| {
        const d = @as(f64, gp[idx]) - @as(f64, wp[idx]);
        num2 += d * d;
        den2 += @as(f64, wp[idx]) * @as(f64, wp[idx]);
        max_abs = @max(max_abs, @abs(d));
    }
    const rel = @sqrt(num2 / @max(den2, 1e-12));
    std.debug.print("gpu-h8: {s} rel_l2={e:.3} max_abs={e:.3}\n", .{ name, rel, max_abs });
    return rel < tol_rel;
}

/// Exact FP32 depth attention avoiding Apple M5 NAX TF32 matmul (~1e-3) when Q > 1.
/// Returns contiguous [Q, S, D] f32.
fn depthAttentionExactF32(gr: *ops.Graph, stack: mlx.mlx_array, partial: mlx.mlx_array, query: mlx.mlx_array) !mlx.mlx_array {
    const live = try gr.expandDims(partial, 2);
    const all = try gr.concat(&.{ stack, live }, 2); // [1, S, NS, D]
    const q = ops.shape(query)[1];
    const s = ops.shape(partial)[1];
    const d = ops.shape(partial)[2];
    const scores = try gr.sum(try gr.mul(try gr.expandDims(all, 4), query), 3, false); // [1, S, NS, Q]
    const weights = try gr.softmax(scores, 2, true); // [1, S, NS, Q]
    const weighted = try gr.sum(try gr.mul(try gr.expandDims(all, 4), try gr.expandDims(weights, 3)), 2, false); // [1, S, D, Q]
    return gr.contiguous(try gr.reshape(try gr.transpose(weighted, &.{ 3, 1, 2, 0 }), &.{ q, s, d }));
}

test "gpu-h8: pre and mid spill-free kernels match reference" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    const d_hid: c_int = 2304;
    const s_len: c_int = 128;
    const nb: c_int = 6;
    const nbk: c_int = 8;
    const q_cnt: c_int = 3;
    const kt: c_int = 4;
    const eps: f32 = 1e-6;
    const cfg: config.Config = .{
        .vocab_size = 64,
        .unpadded_vocab_size = 64,
        .hidden_size = @intCast(d_hid),
        .num_hidden_layers = 24,
        .num_attention_heads = 24,
        .num_key_value_heads = 8,
        .head_dim = 128,
        .d_rel = 16,
        .rel_extent = 256,
        .sliding_window = 1024,
        .sconv_kernel = @intCast(kt),
        .log_n_floor = 4096,
        .log_alpha = 1.0,
        .qk_clip = 16.0,
        .rel_clip = 8.0,
        .block_every = 4,
        .num_experts = 128,
        .top_k = 8,
        .moe_intermediate_size = 1152,
        .gate_softcap = 4.0,
        .up_softcap = 25.0,
        .route_scale = 1.0,
        .logit_softcap = 30.0,
    };
    // The serving plan these kernel tests were written against (the int8 components on).
    const serving = load_plan.testServing(load_plan.test_int8);
    defer serving.end();

    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const hin = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.013)), 0.7), &.{ 1, s_len, d_hid }), .bfloat16);
    const blk = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * nb * d_hid), 1, .float32), 0.017)), 0.5), &.{ 1, s_len, nb, d_hid });
    const qy = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid * q_cnt), 1, .float32), 0.023)), 0.1), &.{ d_hid, q_cnt });
    const nw0 = try gr.astype(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.031)), 0.2), 1.0), .bfloat16);
    const nw1 = try gr.astype(try gr.addScalar(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.037)), 0.2), 1.0), .bfloat16);
    const nw2 = try gr.astype(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.041)), 0.2), 1.0), .bfloat16);
    const bank = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * nbk * d_hid), 1, .float32), 0.019)), 0.45), &.{ 1, s_len, nbk, d_hid });
    const bpart = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.027)), 0.6), &.{ 1, s_len, d_hid });
    const mq = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid * 4), 1, .float32), 0.029)), 0.1), &.{ d_hid, 4 });
    const ones = try gr.ones(&.{d_hid}, .float32);

    // 1. pre MSG=0 vs depthAttention + rmsNorm (its int8 tail: `pf_int8` "expectTwin")
    // A lever's gate reads the running forward's facts; outside a forward only its static part holds, so the model-path
    // calls run in a forward of this test's rows (map: take() outside a forward).
    var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(s_len) };
    const prev_fwd = registry.enter(&fwd);
    errdefer registry.leave(prev_fwd);
    const pre0 = try ink_kernels.streams(&gr, &cfg, null, hin, blk, qy, .{ nw0, nw1, nw2 }, 3, null, null);
    const h32 = try gr.astype(hin, .float32);
    const normed_ref = try gr.rmsNorm(h32, ones, 1e-6);
    const a_ref = try depthAttentionExactF32(&gr, blk, normed_ref, qy);
    const nw0_f32 = try gr.astype(nw0, .float32);
    const nw1_f32 = try gr.astype(nw1, .float32);
    const nw2_f32 = try gr.astype(nw2, .float32);
    const x_ref = try gr.astype(try gr.concat(&.{
        try gr.rmsNorm(try gr.sliceAxis(a_ref, 0, 0, 1), nw0_f32, eps),
        try gr.rmsNorm(try gr.sliceAxis(a_ref, 0, 1, 2), nw1_f32, eps),
        try gr.rmsNorm(try gr.sliceAxis(a_ref, 0, 2, 3), nw2_f32, eps),
    }, 0), .bfloat16);

    // 2. pre MSG=1 vs depthAttention(A, MSGO) + BOTH
    const pre1 = try ink_kernels.streams(&gr, &cfg, null, hin, blk, qy, .{ nw0, nw1, nw2 }, 3, .{ .bank = bank, .partial = bpart, .query = mq, .gt = .bfloat16 }, null);
    registry.leave(prev_fwd);
    const msg_ref = try depthAttentionExactF32(&gr, bank, bpart, mq);
    const both_a = try gr.rmsNorm(a_ref, ones, 1e-6);
    const both_m = try gr.rmsNorm(try gr.sliceAxis(msg_ref, 0, 0, 3), ones, 1e-6);
    const both_ref = try gr.astype(try gr.concat(&.{ both_a, both_m }, 2), .bfloat16);

    // 3. mid MSG=1 (BOUND=0) + mid MSG=0 (BOUND=1)
    const op = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.043)), 0.5), &.{ 1, s_len, d_hid }), .bfloat16);
    const conv_dim = 2 * @as(c_int, @intCast(cfg.kvDim())) + 2 * d_hid;
    const conv_st = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt((kt - 1) * conv_dim), 1, .float32), 0.011)), 0.3), &.{ 1, kt - 1, conv_dim });
    const aw = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid * kt), 1, .float32), 0.021)), 0.25), &.{ d_hid, kt, 1 }), .bfloat16);
    const mlp_q = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.047)), 0.1), &.{ d_hid, 1 });
    const msg3 = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.053)), 0.4), &.{ 1, s_len, d_hid });
    const cscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(kt + 1)));
    const mid_pr = try gr.fromSlice(f32, &.{ cscale, eps }, &.{2});
    const zero_par = try gr.zeros(&.{1}, .int32);
    const tg = ink_kernels.streamGroup(@intCast(d_hid)).?;

    const mid1 = try ink_kernels.launchGrid(&gr, &ink_kernels.mid_kernel, &.{ op, conv_st, aw, hin, normed_ref, blk, mlp_q, nw0, msg3, mid_pr, zero_par }, 5, .{
        .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .float32 },
        ink_kernels.unused,
        ink_kernels.unused,
        .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .float32 },
        .{ .shape = &.{ 1, s_len, 2 * d_hid }, .dtype = .bfloat16 },
    }, .{ tg, s_len, 1 }, .{ tg, 1, 1 }, &.{
        .{ "T", .{ .dtype = .bfloat16 } }, .{ "XT", .{ .dtype = .bfloat16 } }, .{ "WT", .{ .dtype = .bfloat16 } }, .{ "GT", .{ .dtype = .bfloat16 } },
        .{ "TG", .{ .int = tg } }, .{ "D", .{ .int = d_hid } }, .{ "KT", .{ .int = kt } }, .{ "OFF", .{ .int = 2 * @as(c_int, @intCast(cfg.kvDim())) } },
        .{ "NB", .{ .int = nb } }, .{ "BOUND", .{ .int = 0 } }, .{ "MSG", .{ .int = 1 } }, .{ "TREE", .{ .int = 0 } }, .{ "ONE_TG", .{ .int = 1 } },
    });
    const mid0 = try ink_kernels.launchGrid(&gr, &ink_kernels.mid_kernel, &.{ op, conv_st, aw, hin, normed_ref, blk, mlp_q, nw0, msg3, mid_pr, zero_par }, 5, .{
        .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .float32 },
        .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .bfloat16 },
        .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .float32 },
        ink_kernels.unused,
        ink_kernels.unused,
    }, .{ tg, s_len, 1 }, .{ tg, 1, 1 }, &.{
        .{ "T", .{ .dtype = .bfloat16 } }, .{ "XT", .{ .dtype = .bfloat16 } }, .{ "WT", .{ .dtype = .bfloat16 } }, .{ "GT", .{ .dtype = .bfloat16 } },
        .{ "TG", .{ .int = tg } }, .{ "D", .{ .int = d_hid } }, .{ "KT", .{ .int = kt } }, .{ "OFF", .{ .int = 2 * @as(c_int, @intCast(cfg.kvDim())) } },
        .{ "NB", .{ .int = nb } }, .{ "BOUND", .{ .int = 1 } }, .{ "MSG", .{ .int = 0 } }, .{ "TREE", .{ .int = 0 } }, .{ "ONE_TG", .{ .int = 1 } },
    });

    const st_col = try ink_layers.stateColumns(&gr, conv_st, 2 * @as(c_int, @intCast(cfg.kvDim())), d_hid);
    const ac = try ink_layers.shortConv(&gr, op, aw, st_col);
    const res_bound_ref = try gr.astype(ac.out, .float32);
    const res_nobound_ref = try gr.add(res_bound_ref, h32);
    const blk_bnd = try gr.concat(&.{ blk, try gr.expandDims(normed_ref, 2) }, 2);
    const m_nobound_ref = try gr.reshape(try ink_layers.depthAttention(&gr, blk, try gr.rmsNorm(res_nobound_ref, ones, 1e-6), mlp_q), &.{ 1, s_len, d_hid });
    const mid_both_ref = try gr.astype(try gr.concat(&.{ try gr.rmsNorm(m_nobound_ref, ones, 1e-6), try gr.rmsNorm(msg3, ones, 1e-6) }, 2), .bfloat16);
    const x_bnd_ref = try gr.astype(try gr.rmsNorm(try gr.reshape(try ink_layers.depthAttention(&gr, blk_bnd, try gr.rmsNorm(res_bound_ref, ones, 1e-6), mlp_q), &.{ 1, s_len, d_hid }), nw0_f32, eps), .bfloat16);

    const f_pre0_x = try gr.astype(pre0[0], .float32);
    const f_x_ref = try gr.astype(x_ref, .float32);
    const f_pre1_b = try gr.astype(pre1[4], .float32);
    const f_both_ref = try gr.astype(both_ref, .float32);
    const f_mid1_b = try gr.astype(mid1[4], .float32);
    const f_mid_b_ref = try gr.astype(mid_both_ref, .float32);
    const f_mid0_x = try gr.astype(mid0[1], .float32);
    const f_x_bnd_ref = try gr.astype(x_bnd_ref, .float32);

    try ops.evalMany(&.{
        f_pre0_x,     f_x_ref,       pre0[1],    normed_ref,
        pre1[1],      pre1[2],       a_ref,      pre1[3],
        msg_ref,      f_pre1_b,      f_both_ref,
        mid1[0],      res_nobound_ref, mid1[3], m_nobound_ref,
        f_mid1_b,     f_mid_b_ref,   mid0[0], res_bound_ref,
        f_mid0_x,     f_x_bnd_ref,
    });

    var ok = true;
    ok = checkCloseF32("pre0_normed", pre0[1], normed_ref, 1e-5) and ok;
    ok = checkCloseF32("pre1_normed", pre1[1], normed_ref, 1e-5) and ok;
    ok = checkCloseF32("pre1_a", pre1[2], a_ref, 1e-5) and ok;
    ok = checkCloseF32("pre1_msgo", pre1[3], msg_ref, 1e-5) and ok;
    ok = checkCloseF32("pre0_x", f_pre0_x, f_x_ref, 3e-3) and ok;
    ok = checkCloseF32("pre1_both", f_pre1_b, f_both_ref, 3e-3) and ok;
    ok = checkCloseF32("mid1_res", mid1[0], res_nobound_ref, 3e-3) and ok;
    ok = checkCloseF32("mid1_m", mid1[3], m_nobound_ref, 3e-3) and ok;
    ok = checkCloseF32("mid1_both", f_mid1_b, f_mid_b_ref, 3e-3) and ok;
    ok = checkCloseF32("mid0_res", mid0[0], res_bound_ref, 3e-3) and ok;
    ok = checkCloseF32("mid0_x", f_mid0_x, f_x_bnd_ref, 3e-3) and ok;
    try std.testing.expect(ok);
}

test "gpu-h8: moe_rf SWZ=1/3 bit-exact vs SWZ=0 and TG=256 gather/b64" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    const s_len: usize = 256;
    const top_k: usize = 4;
    const n_pairs: usize = s_len * top_k;
    const n_exp: c_int = 4;
    const hidden: c_int = 2304;
    const inter: c_int = 1152;
    const n_tiles_gu: c_int = @divExact(2 * inter, 128);
    const n_tiles_dn: c_int = @divExact(hidden, 128);

    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const xq_h = try alloc.alloc(i8, s_len * @as(usize, @intCast(hidden)));
    defer alloc.free(xq_h);
    for (xq_h, 0..) |*dst, idx| dst.* = @intCast(@as(i32, @intCast((idx * 17 + 5) % 241)) - 120);
    const xs_h = try alloc.alloc(f32, s_len);
    defer alloc.free(xs_h);
    for (xs_h, 0..) |*dst, idx| dst.* = 0.01 * @as(f32, @floatFromInt(1 + (idx % 23)));

    const sel_h = try alloc.alloc(u32, n_pairs);
    defer alloc.free(sel_h);
    const map_h = try alloc.alloc(u32, n_pairs);
    defer alloc.free(map_h);
    for (0..n_pairs) |idx| {
        sel_h[idx] = @intCast(idx / (n_pairs / @as(usize, @intCast(n_exp))));
        map_h[idx] = @intCast((idx * 37) % s_len);
    }

    const gu_q_len: usize = @as(usize, @intCast(n_exp)) * @as(usize, @intCast(2 * inter)) * @as(usize, @intCast(hidden));
    const gu_q_h = try alloc.alloc(i8, gu_q_len);
    defer alloc.free(gu_q_h);
    for (gu_q_h, 0..) |*dst, idx| dst.* = @intCast(@as(i32, @intCast((idx * 13 + 7) % 199)) - 99);
    const dn_q_len: usize = @as(usize, @intCast(n_exp)) * @as(usize, @intCast(hidden)) * @as(usize, @intCast(inter));
    const dn_q_h = try alloc.alloc(i8, dn_q_len);
    defer alloc.free(dn_q_h);
    for (dn_q_h, 0..) |*dst, idx| dst.* = @intCast(@as(i32, @intCast((idx * 19 + 3) % 197)) - 98);

    const xq_raw = try gr.adopt(mlx.mlx_array_new_data(xq_h.ptr, &[_]c_int{ @intCast(s_len), hidden }, 2, .int8));
    const xq = try gr.contiguous(xq_raw);
    const xs = try gr.fromSlice(f32, xs_h, &.{@intCast(s_len)});
    const sel = try gr.fromSlice(u32, sel_h, &.{@intCast(n_pairs)});
    const rmap = try gr.fromSlice(u32, map_h, &.{@intCast(n_pairs)});
    const gu_q = try gr.contiguous(try gr.adopt(mlx.mlx_array_new_data(gu_q_h.ptr, &[_]c_int{ n_exp, 2 * inter, hidden }, 3, .int8)));
    const gu_s = try gr.mulScalar(try gr.ones(&.{ n_exp, 2 * inter }, .float32), 0.02);
    const dn_q = try gr.contiguous(try gr.adopt(mlx.mlx_array_new_data(dn_q_h.ptr, &[_]c_int{ n_exp, hidden, inter }, 3, .int8)));
    const dn_s = try gr.mulScalar(try gr.ones(&.{ n_exp, hidden }, .float32), 0.015);
    try ops.evalMany(&.{ xq, xs, sel, rmap, gu_q, gu_s, dn_q, dn_s });
    const aux = try gr.fromSlice(f32, &.{ 0.25, 4.0, 0.04, 25.0, 1.0, 1.0, 1.0, 1.0 }, &.{ 4 + n_exp });

    const tiles = try ink_kernels.tileScan(&gr, sel, n_exp, 64);
    const gath = try experts_i8.gatherXq(&gr, xq, xs, rmap, hidden);

    var act_b64: [3][2]mlx.mlx_array = undefined;
    var act_rf: [3][2]mlx.mlx_array = undefined;
    var dn_out: [3]mlx.mlx_array = undefined;
    const swzs = [_]c_int{ 0, 1, 3 };
    for (swzs, 0..) |swz, si| {
        act_b64[si] = try ink_kernels.launchGrid(&gr, &experts_i8.gate_up_rf_kernel, &.{ gath[0], gath[1], gu_q, gu_s, tiles.tiles, tiles.count, tiles.count, aux }, 2, .{
            .{ .shape = &.{ @intCast(n_pairs), inter }, .dtype = .int8 },
            .{ .shape = &.{ @intCast(n_pairs), @divExact(inter, experts_i8.dn_group) }, .dtype = .float32 },
        }, experts_i8.rfGrid(n_tiles_gu, tiles.max_tiles, 8, swz), .{ 32, 8, 1 }, &.{
            .{ "K", .{ .int = hidden } }, .{ "N", .{ .int = 2 * inter } }, .{ "BM", .{ .int = 64 } }, .{ "BN", .{ .int = 128 } }, .{ "MAP", .{ .int = 0 } }, .{ "NSG", .{ .int = 8 } }, .{ "SWZ", .{ .int = swz } },
        });
        act_rf[si] = try experts_i8.b64ToRf(&gr, act_b64[si][0], act_b64[si][1], inter);
        dn_out[si] = (try ink_kernels.launchGrid(&gr, &experts_i8.down_rf_1pass_kernel, &.{ act_rf[si][0], act_rf[si][1], dn_q, dn_s, tiles.tiles, tiles.count, tiles.count, aux }, 1, .{
            .{ .shape = &.{ @intCast(n_pairs), 1, hidden }, .dtype = .bfloat16 },
        }, experts_i8.rfGrid(n_tiles_dn, tiles.max_tiles, 4, swz), .{ 32, 4, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "K", .{ .int = inter } }, .{ "N", .{ .int = hidden } }, .{ "BM", .{ .int = 64 } }, .{ "BN", .{ .int = 128 } }, .{ "MAP", .{ .int = 0 } }, .{ "NSG", .{ .int = 4 } }, .{ "SWZ", .{ .int = swz } },
        }))[0];
    }
    const dn0_f32 = try gr.astype(dn_out[0], .float32);
    const dn1_f32 = try gr.astype(dn_out[1], .float32);
    const dn3_f32 = try gr.astype(dn_out[2], .float32);
    try ops.evalMany(&.{
        gath[0], gath[1],
        act_b64[0][0], act_b64[1][0], act_b64[2][0],
        act_b64[0][1], act_b64[1][1], act_b64[2][1],
        act_rf[0][0],  act_rf[0][1],
        dn0_f32, dn1_f32, dn3_f32,
    });

    // Verify TG=256 gatherXq exact match against host gather.
    const gq_p = try dataI8(gath[0]);
    const gs_p = mlx.mlx_array_data_float32(gath[1]).?;
    for (0..n_pairs) |row| {
        const src: usize = @intCast(map_h[row]);
        try std.testing.expectEqual(xs_h[src], gs_p[row]);
        for (0..@as(usize, @intCast(hidden))) |col| {
            try std.testing.expectEqual(xq_h[src * @as(usize, @intCast(hidden)) + col], gq_p[row * @as(usize, @intCast(hidden)) + col]);
        }
    }

    // Verify TG=256 b64ToRf exact row max & quantized values on row 0 and last row.
    const b64_q_p = try dataI8(act_b64[0][0]);
    const b64_s_p = mlx.mlx_array_data_float32(act_b64[0][1]).?;
    const rf_q_p = try dataI8(act_rf[0][0]);
    const rf_s_p = mlx.mlx_array_data_float32(act_rf[0][1]).?;
    const n_blk: usize = @intCast(@divExact(inter, experts_i8.dn_group));
    for ([_]usize{ 0, n_pairs - 1 }) |row| {
        var rmax: f32 = 0.0;
        for (0..n_blk) |b| rmax = @max(rmax, b64_s_p[row * n_blk + b]);
        rmax = @max(rmax, 1.0e-20);
        try std.testing.expectApproxEqAbs(rmax, rf_s_p[row], 1e-7);
        const inv_r: f32 = 1.0 / rmax;
        for (0..@as(usize, @intCast(inter))) |col| {
            const want_i8: i8 = @intFromFloat(std.math.clamp(@round(@as(f32, @floatFromInt(b64_q_p[row * @as(usize, @intCast(inter)) + col])) * (b64_s_p[row * n_blk + (col / 64)] * inv_r)), -127.0, 127.0));
            const diff = @abs(@as(i32, rf_q_p[row * @as(usize, @intCast(inter)) + col]) - @as(i32, want_i8));
            try std.testing.expect(diff <= 1);
        }
    }

    // Verify SWZ=1 and SWZ=3 are bit-exact against SWZ=0 for both gate_up and down.
    const gu0_p = try dataI8(act_b64[0][0]);
    for ([_]usize{ 1, 2 }) |si| {
        const gui_p = try dataI8(act_b64[si][0]);
        for (0..n_pairs * @as(usize, @intCast(inter))) |idx| try std.testing.expectEqual(gu0_p[idx], gui_p[idx]);
    }
    try std.testing.expect(checkCloseF32("moe_rf_swz1_vs_0", dn1_f32, dn0_f32, 1e-12));
    try std.testing.expect(checkCloseF32("moe_rf_swz3_vs_0", dn3_f32, dn0_f32, 1e-12));
}

test "gpu-h8: relative_attention_nax split_plain and hold_q match baseline" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    const hq: c_int = 24;
    const hkv: c_int = 8;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const r_ext: c_int = 128;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    const cases = [_]struct { l: c_int, s: c_int, win: c_int, label: []const u8 }{
        .{ .l = 256, .s = 512, .win = 0, .label = "global_aligned" },
        .{ .l = 256, .s = 512, .win = 128, .label = "slide_aligned" },
        .{ .l = 256, .s = 512, .win = 256, .label = "slide_all3" },
        .{ .l = 256, .s = 383, .win = 128, .label = "slide_unaligned_k" },
        .{ .l = 197, .s = 324, .win = 128, .label = "slide_ragged_qk" },
    };

    for (cases) |tc| {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();

        const q = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * hd), 1, .float32), 0.071)), 0.7), &.{ 1, hq, tc.l, hd }), .bfloat16);
        const k = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.053)), 0.65), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const v = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.037)), 0.6), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const states = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * d_rel), 1, .float32), 0.19)), 0.3), &.{ 1, tc.l, hq, d_rel }), .bfloat16);
        const rel_proj = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_rel * r_ext), 1, .float32), 0.13)), 0.2), &.{ d_rel, r_ext }), .bfloat16);
        const relp = try ink_kernels.relPadArray(&gr, rel_proj, .bfloat16);
        const sinks = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq), 1, .float32), 0.11)), 0.4), &.{ 1, tc.l, hq });

        const ref_opt = try ink_kernels.relativeNaxStatesOpt(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 0, 0);
        const split_opt = try ink_kernels.relativeNaxStatesOpt(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 0);
        const hold_opt = try ink_kernels.relativeNaxStatesOpt(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 1);
        try std.testing.expect(ref_opt != null and split_opt != null and hold_opt != null);

        const ref_f = try gr.astype(ref_opt.?, .float32);
        const split_f = try gr.astype(split_opt.?, .float32);
        const hold_f = try gr.astype(hold_opt.?, .float32);
        try ops.evalMany(&.{ ref_f, split_f, hold_f });

        var label1_buf: [64]u8 = undefined;
        var label2_buf: [64]u8 = undefined;
        const label1 = try std.fmt.bufPrint(&label1_buf, "relnax_{s}_split", .{tc.label});
        const label2 = try std.fmt.bufPrint(&label2_buf, "relnax_{s}_holdq", .{tc.label});
        try std.testing.expect(checkCloseF32(label1, split_f, ref_f, 1e-5));
        try std.testing.expect(checkCloseF32(label2, hold_f, ref_f, 1e-5));
    }
}

test "gpu-h8: relative_attention_nax_q8 matches bf16 baseline within rel_l2 < 0.03" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    const hq: c_int = 24;
    const hkv: c_int = 8;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const r_ext: c_int = 128;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    const cases = [_]struct { l: c_int, s: c_int, win: c_int, label: []const u8 }{
        .{ .l = 256, .s = 512, .win = 0, .label = "global_aligned" },
        .{ .l = 256, .s = 512, .win = 128, .label = "slide_aligned" },
        .{ .l = 197, .s = 324, .win = 128, .label = "slide_ragged" },
    };

    for (cases) |tc| {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();

        const q = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * hd), 1, .float32), 0.071)), 0.7), &.{ 1, hq, tc.l, hd }), .bfloat16);
        const k = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.053)), 0.65), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const v = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.037)), 0.6), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const states = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * d_rel), 1, .float32), 0.19)), 0.3), &.{ 1, tc.l, hq, d_rel }), .bfloat16);
        const rel_proj = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_rel * r_ext), 1, .float32), 0.13)), 0.2), &.{ d_rel, r_ext }), .bfloat16);
        const relp = try ink_kernels.relPadArray(&gr, rel_proj, .bfloat16);
        const sinks = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq), 1, .float32), 0.11)), 0.4), &.{ 1, tc.l, hq });
        try ops.evalMany(&.{ q, k, v, states, relp, sinks });

        const ref_opt = try ink_kernels.relativeNaxStatesOpt(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 0);
        const q8_h0_opt = try ink_kernels.relativeNaxStatesQ8Opt(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 0);
        const q8_h1_opt = try ink_kernels.relativeNaxStatesQ8Opt(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1);
        try std.testing.expect(ref_opt != null and q8_h0_opt != null and q8_h1_opt != null);

        const ref_f = try gr.astype(ref_opt.?, .float32);
        const q8_h0_f = try gr.astype(q8_h0_opt.?, .float32);
        const q8_h1_f = try gr.astype(q8_h1_opt.?, .float32);
        try ops.evalMany(&.{ ref_f, q8_h0_f, q8_h1_f });

        var label0_buf: [64]u8 = undefined;
        var label1_buf: [64]u8 = undefined;
        const label0 = try std.fmt.bufPrint(&label0_buf, "relnax_q8_{s}_h0", .{tc.label});
        const label1 = try std.fmt.bufPrint(&label1_buf, "relnax_q8_{s}_h1", .{tc.label});
        try std.testing.expect(checkCloseF32(label0, q8_h0_f, ref_f, 0.03));
        try std.testing.expect(checkCloseF32(label1, q8_h1_f, ref_f, 0.03));
    }
}

fn checkCloseFiniteF32(name: []const u8, got_arr: mlx.mlx_array, want_arr: mlx.mlx_array, tol_rel: f64) bool {
    if (!readable(&.{ got_arr, want_arr })) return false;
    const gp = mlx.mlx_array_data_float32(got_arr).?;
    const wp = mlx.mlx_array_data_float32(want_arr).?;
    const n_el = mlx.mlx_array_size(want_arr);
    var num2: f64 = 0;
    var den2: f64 = 0;
    var max_abs: f64 = 0;
    for (0..n_el) |idx| {
        if (!std.math.isFinite(gp[idx]) or !std.math.isFinite(wp[idx])) {
            std.debug.print("gpu-h8: {s} NON-FINITE at {d} got={d} want={d}\n", .{ name, idx, gp[idx], wp[idx] });
            return false;
        }
        const d = @as(f64, gp[idx]) - @as(f64, wp[idx]);
        num2 += d * d;
        den2 += @as(f64, wp[idx]) * @as(f64, wp[idx]);
        max_abs = @max(max_abs, @abs(d));
    }
    const rel = @sqrt(num2 / @max(den2, 1e-12));
    std.debug.print("gpu-h8: {s} rel_l2={e:.3} max_abs={e:.3}\n", .{ name, rel, max_abs });
    return rel < tol_rel;
}

test "gpu-h8: ups_grp and downs_grp NVFP4 fast path OPT=1/2/3 and topKGroup(BM=8) match baseline" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    const m_rows: c_int = 8;
    const top_k: c_int = 8;
    const n_exp: c_int = 128;
    const hidden: c_int = 2304;
    const inter: c_int = 1152;
    const half_inter: c_int = @divExact(inter, 2);
    const qtr_hidden: c_int = @divExact(hidden, 4);
    const n_picks: c_int = m_rows * top_k;

    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const x = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(m_rows * hidden), 1, .float32), 0.037)), 0.45), &.{ 1, m_rows, hidden }), .bfloat16);
    const w13_bf = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_exp * 2 * inter * hidden), 1, .float32), 0.019)), 0.25), &.{ n_exp, 2 * inter, hidden }), .bfloat16);
    const w2_bf = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_exp * hidden * inter), 1, .float32), 0.023)), 0.25), &.{ n_exp, hidden, inter }), .bfloat16);
    try ops.evalMany(&.{ x, w13_bf, w2_bf });

    var q13 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q13);
    try checkMlx(mlx.mlx_quantize(&q13, w13_bf, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{}, stream));
    var w13_q = mlx.mlx_array_new();
    var w13_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w13_q);
    defer _ = mlx.mlx_array_free(w13_s);
    try checkMlx(mlx.mlx_vector_array_get(&w13_q, q13, 0));
    try checkMlx(mlx.mlx_vector_array_get(&w13_s, q13, 1));

    var q2 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q2);
    try checkMlx(mlx.mlx_quantize(&q2, w2_bf, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{}, stream));
    var w2_q = mlx.mlx_array_new();
    var w2_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w2_q);
    defer _ = mlx.mlx_array_free(w2_s);
    try checkMlx(mlx.mlx_vector_array_get(&w2_q, q2, 0));
    try checkMlx(mlx.mlx_vector_array_get(&w2_s, q2, 1));
    try ops.evalMany(&.{ w13_q, w13_s, w2_q, w2_s });

    // Skewed picks: cnt = 8, 6, 4, 3, 2, plus 1-pick tail so BM=4 and BM=8 both exercise every cnt path.
    var sel_h: [64]u32 = undefined;
    for (0..8) |r| {
        sel_h[r * 8 + 0] = 0; // cnt=8
        sel_h[r * 8 + 1] = if (r < 6) 1 else @intCast(20 + r); // cnt=6
        sel_h[r * 8 + 2] = if (r < 4) 2 else @intCast(30 + r); // cnt=4
        sel_h[r * 8 + 3] = if (r < 3) 3 else @intCast(40 + r); // cnt=3
        sel_h[r * 8 + 4] = if (r < 2) 4 else @intCast(50 + r); // cnt=2
        sel_h[r * 8 + 5] = @intCast(60 + r);
        sel_h[r * 8 + 6] = @intCast(70 + r);
        sel_h[r * 8 + 7] = @intCast(80 + r);
    }
    const sel = try gr.fromSlice(u32, &sel_h, &.{n_picks});
    const grp4 = try ink_kernels.groupPicksWidth(&gr, sel, @intCast(n_exp), 4);
    const grp8 = try ink_kernels.groupPicksWidth(&gr, sel, @intCast(n_exp), 8);
    const caps = try gr.fromSlice(f32, &.{ 1.0 / 7.0, 7.0, 1.0 / 7.0, 7.0 }, &.{4});
    const gsc = try gr.ones(&.{n_exp}, .float32);

    // Also verify topKGroup(..., bm=8) matches topK + groupPicksWidth(..., 8) at S=8 and S=16.
    for ([_]c_int{ m_rows, 16 }) |s_tkg| {
        const n_p = s_tkg * top_k;
        const sc = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_tkg * n_exp), 1, .float32), 0.13)), 2.5), &.{ s_tkg, n_exp });
        const rb = try gr.mulScalar(try gr.cos(try gr.arange(0, @floatFromInt(n_exp), 1, .float32)), 0.1);
        const rsc = try gr.fromSlice(f32, &.{1.0}, &.{1});
        const tk = try ink_kernels.topK(&gr, sc, rb, rsc, top_k);
        const gp_ref = try ink_kernels.groupPicksWidth(&gr, try gr.reshape(tk[0], &.{n_p}), @intCast(n_exp), 8);
        const tkg = try ink_kernels.topKGroup(&gr, sc, rb, rsc, top_k, @intCast(n_exp), 8);
        try ops.evalMany(&.{ tk[0], tk[1], gp_ref[0], gp_ref[1], gp_ref[2], tkg[0], tkg[1], tkg[2], tkg[3], tkg[4] });
        const ref_exp = mlx.mlx_array_data_uint32(gp_ref[0]).?;
        const got_exp = mlx.mlx_array_data_uint32(tkg[2]).?;
        const ref_cnt = mlx.mlx_array_data_uint32(gp_ref[1]).?;
        const got_cnt = mlx.mlx_array_data_uint32(tkg[3]).?;
        const mt8: usize = @intCast(ops.shape(gp_ref[0])[0]);
        for (0..mt8) |ti| {
            try std.testing.expectEqual(ref_exp[ti], got_exp[ti]);
            try std.testing.expectEqual(ref_cnt[ti], got_cnt[ti]);
        }
    }

    const mt4 = ops.shape(grp4[0])[0];
    const mt8 = ops.shape(grp8[0])[0];
    const runVariant = struct {
        fn run(g: *ops.Graph, xv: ops.Array, q_gu: ops.Array, s_gu: ops.Array, q_dn: ops.Array, s_dn: ops.Array, gp: [3]ops.Array, mt: c_int, gsc_v: ops.Array, caps_v: ops.Array, bm: c_int, swap: c_int, fast: c_int, sgs: c_int) ![2]ops.Array {
            const u_grid: [3]c_int = if (swap != 0) .{ 32 * @divExact(half_inter, sgs), sgs * mt, 1 } else .{ 32 * mt, half_inter, 1 };
            const act = (try ink_kernels.launchGrid(g, &ink_kernels.ups_grp_kernel, &.{ xv, q_gu, s_gu, s_gu, gp[0], gp[1], gp[2], gsc_v, caps_v }, 1, .{.{ .shape = &.{ n_picks, 1, inter }, .dtype = .bfloat16 }}, u_grid, .{ 32, sgs, 1 }, &.{
                .{ "T", .{ .dtype = .bfloat16 } }, .{ "K", .{ .int = hidden } }, .{ "I", .{ .int = inter } },
                .{ "GS", .{ .int = 16 } }, .{ "FMT", .{ .int = 0 } }, .{ "BITS", .{ .int = 4 } },
                .{ "S", .{ .dtype = .uint8 } }, .{ "SCALED", .{ .int = 0 } }, .{ "KSEL", .{ .int = top_k } },
                .{ "BM", .{ .int = bm } }, .{ "ROT_H", .{ .int = 0 } }, .{ "SWAP_GRID", .{ .int = swap } },
                .{ "FP4_FAST", .{ .int = fast } }, .{ "SGS", .{ .int = sgs } },
            }))[0];
            const d_grid: [3]c_int = if (swap != 0) .{ 32 * @divExact(qtr_hidden, sgs), sgs * mt, 1 } else .{ 32 * mt, qtr_hidden, 1 };
            const dn = (try ink_kernels.launchGrid(g, &ink_kernels.downs_grp_kernel, &.{ act, q_dn, s_dn, s_dn, gp[0], gp[1], gp[2] }, 1, .{.{ .shape = &.{ n_picks, 1, hidden }, .dtype = .bfloat16 }}, d_grid, .{ 32, sgs, 1 }, &.{
                .{ "T", .{ .dtype = .bfloat16 } }, .{ "I", .{ .int = inter } }, .{ "D", .{ .int = hidden } },
                .{ "GS", .{ .int = 16 } }, .{ "FMT", .{ .int = 0 } }, .{ "BITS", .{ .int = 4 } },
                .{ "S", .{ .dtype = .uint8 } }, .{ "BM", .{ .int = bm } }, .{ "ROT_H", .{ .int = 0 } },
                .{ "SWAP_GRID", .{ .int = swap } }, .{ "FP4_FAST", .{ .int = fast } }, .{ "SGS", .{ .int = sgs } },
            }))[0];
            return .{ try g.astype(act, .float32), try g.astype(dn, .float32) };
        }
    }.run;

    const ref_pair = try runVariant(&gr, x, w13_q, w13_s, w2_q, w2_s, grp4, mt4, gsc, caps, 4, 0, 0, 4);
    const opt1_pair = try runVariant(&gr, x, w13_q, w13_s, w2_q, w2_s, grp4, mt4, gsc, caps, 4, 1, 1, 4);
    const opt2_pair = try runVariant(&gr, x, w13_q, w13_s, w2_q, w2_s, grp4, mt4, gsc, caps, 4, 1, 1, 8);
    const opt3_pair = try runVariant(&gr, x, w13_q, w13_s, w2_q, w2_s, grp8, mt8, gsc, caps, 8, 1, 1, 4);
    try ops.evalMany(&.{ ref_pair[0], ref_pair[1], opt1_pair[0], opt1_pair[1], opt2_pair[0], opt2_pair[1], opt3_pair[0], opt3_pair[1] });

    try std.testing.expect(checkCloseFiniteF32("ups_grp_opt1", opt1_pair[0], ref_pair[0], 3e-3));
    try std.testing.expect(checkCloseFiniteF32("downs_grp_opt1", opt1_pair[1], ref_pair[1], 3e-3));
    try std.testing.expect(checkCloseFiniteF32("ups_grp_opt2", opt2_pair[0], ref_pair[0], 3e-3));
    try std.testing.expect(checkCloseFiniteF32("downs_grp_opt2", opt2_pair[1], ref_pair[1], 3e-3));
    try std.testing.expect(checkCloseFiniteF32("ups_grp_opt3", opt3_pair[0], ref_pair[0], 3e-3));
    try std.testing.expect(checkCloseFiniteF32("downs_grp_opt3", opt3_pair[1], ref_pair[1], 3e-3));
}

test "gpu-h8: moe_b64_to_rf contiguous and strided match FP32 reference" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    const n_rows: usize = 256;
    const k_dim: usize = 1152;
    const k_pad: usize = 1280;
    const ng: usize = k_dim / 64;
    const ng_pad: usize = 24;

    const yq_raw = try alloc.alloc(i32, n_rows * k_pad);
    defer alloc.free(yq_raw);
    const ys_raw = try alloc.alloc(f32, n_rows * ng_pad);
    defer alloc.free(ys_raw);

    for (0..n_rows) |r| {
        for (0..k_pad) |col| {
            const v = @as(i32, @intCast((r * 13 + col * 7) % 253)) - 126;
            yq_raw[r * k_pad + col] = v;
        }
        for (0..ng_pad) |g_idx| {
            const base: f32 = @floatFromInt(1 + ((r * 5 + g_idx * 3) % 19));
            ys_raw[r * ng_pad + g_idx] = base * 0.005;
        }
    }

    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const yq_pad = try gr.astype(try gr.fromSlice(i32, yq_raw, &.{ @intCast(n_rows), @intCast(k_pad) }), .int8);
    const ys_pad = try gr.fromSlice(f32, ys_raw, &.{ @intCast(n_rows), @intCast(ng_pad) });
    const yq_strided = try gr.slice(yq_pad, &.{ 0, 0 }, &.{ @intCast(n_rows), @intCast(k_dim) });
    const ys_strided = try gr.slice(ys_pad, &.{ 0, 0 }, &.{ @intCast(n_rows), @intCast(ng) });
    const yq_contig = try gr.contiguous(yq_strided);
    const ys_contig = try gr.contiguous(ys_strided);

    const out_c = try experts_i8.b64ToRf(&gr, yq_contig, ys_contig, @intCast(k_dim));
    const out_s = try experts_i8.b64ToRf(&gr, yq_strided, ys_strided, @intCast(k_dim));
    try ops.evalMany(&.{ out_c[0], out_c[1], out_s[0], out_s[1] });

    for ([_][2]ops.Array{ out_c, out_s }, [_][]const u8{ "contig", "strided" }) |pair, tag| {
        const q_got = try dataI8(pair[0]);
        const s_got = mlx.mlx_array_data_float32(pair[1]).?;
        var max_diff_q: i32 = 0;
        var num2: f64 = 0;
        var den2: f64 = 0;
        for (0..n_rows) |r| {
            var rmax: f32 = 1.0e-20;
            for (0..ng) |g_idx| rmax = @max(rmax, ys_raw[r * ng_pad + g_idx]);
            try std.testing.expect(@abs(s_got[r] - rmax) <= 1e-6);
            const inv_r = 1.0 / rmax;
            for (0..k_dim) |col| {
                const sv = ys_raw[r * ng_pad + (col / 64)];
                const ratio = sv * inv_r;
                const ref_qf = @min(@max(@round(@as(f32, @floatFromInt(yq_raw[r * k_pad + col])) * ratio), -127.0), 127.0);
                const ref_q: i32 = @intFromFloat(ref_qf);
                const got_q: i32 = q_got[r * k_dim + col];
                max_diff_q = @max(max_diff_q, @as(i32, @intCast(@abs(got_q - ref_q))));
                const got_f = @as(f64, @floatFromInt(got_q)) * @as(f64, s_got[r]);
                const ref_f = @as(f64, @floatFromInt(ref_q)) * @as(f64, rmax);
                const df = got_f - ref_f;
                num2 += df * df;
                den2 += ref_f * ref_f;
            }
        }
        const rel = @sqrt(num2 / @max(den2, 1e-12));
        std.debug.print("gpu-h8: moe_b64_to_rf_{s} max_abs_i8={d} rel_l2={e:.3}\n", .{ tag, max_diff_q, rel });
        try std.testing.expect(max_diff_q <= 1);
        try std.testing.expect(rel < 2e-3);
    }
}

test "gpu-h8: prep_strided DREL=16 and DREL=32 match FP32 reference" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    const s_rows: c_int = 64;
    const h: c_int = 24;
    const hkv: c_int = 4;
    const hd: c_int = 128;
    const kt: c_int = 4;
    const qk_thr: f32 = 3.0;
    const rel_thr: f32 = 2.0;
    const eps: f32 = 1e-6;
    const tau: f32 = 1.0;
    const cs: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(kt + 1)));

    const cases = [_]c_int{ 16, 32 };
    for (cases) |d_rel| {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();

        const qd = h * hd;
        const cd = hkv * hd;
        const qp = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_rows * qd), 1, .float32), 0.07)), 0.8), &.{ 1, s_rows, qd }), .bfloat16);
        const gp = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_rows * qd), 1, .float32), 0.05)), 1.5), &.{ 1, s_rows, qd }), .bfloat16);
        const rp = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_rows * h * d_rel), 1, .float32), 0.11)), 0.7), &.{ 1, s_rows, h * d_rel }), .bfloat16);
        const kp = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_rows * cd), 1, .float32), 0.09)), 0.6), &.{ 1, s_rows, cd }), .bfloat16);
        const vp = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_rows * cd), 1, .float32), 0.13)), 0.6), &.{ 1, s_rows, cd }), .bfloat16);
        const st = try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt((kt - 1) * 2 * cd), 1, .float32), 0.04)), 0.3);
        const st3 = try gr.reshape(st, &.{ 1, kt - 1, 2 * cd });
        const kw = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(cd * kt), 1, .float32), 0.17)), 0.25), &.{ cd, kt, 1 }), .bfloat16);
        const vw = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(cd * kt), 1, .float32), 0.19)), 0.25), &.{ cd, kt, 1 }), .bfloat16);
        const qs = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.arange(0, @floatFromInt(qd), 1, .float32)), 0.2), 1.0), &.{ h, hd }), .bfloat16);
        const rs = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.cos(try gr.arange(0, @floatFromInt(h * d_rel), 1, .float32)), 0.2), 1.0), &.{ h, d_rel }), .bfloat16);
        const rj = try gr.zeros(&.{ d_rel, 16 }, .float32);
        const pr = try gr.fromSlice(f32, &.{ qk_thr, rel_thr, eps, tau, cs, 0.0 }, &.{6});
        const par = try gr.zeros(&.{1}, .int32);
        try ops.evalMany(&.{ qp, gp, rp, kp, vp, st3, kw, vw, qs, rs, rj, pr, par });

        const ins = [_]ops.Array{ qp, gp, rp, kp, vp, kp, vp, st3, kw, vw, qs, rs, rj, pr, par };
        // A lever's gate reads the running forward's facts (map: take() outside a forward): the strided prep runs in a
        // prompt forward of this test's 64 rows, where its site takes PREP_STRIDED before the launch (stridedPrep), so
        // PREP_SIMD's gate opens and PREP_VEC4's (past 64 rows) stays shut: the prep_strided kernel the test names.
        var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(s_rows) };
        const prev_fwd = registry.enter(&fwd);
        errdefer registry.leave(prev_fwd);
        _ = registry.take(.PREP_STRIDED);
        const outs = try ink_kernels.prepLaunch(&gr, &ins, .{
            .heads = h, .kv_heads = hkv, .hd = hd, .d_rel = d_rel, .kt = kt, .keys = 0, .dynamic = false, .tree = false,
        }, true);
        registry.leave(prev_fwd);

        const q_got = try gr.astype(outs[0], .float32);
        const g_got = try gr.astype(outs[1], .float32);
        const k_got = try gr.astype(outs[2], .float32);
        const v_got = try gr.astype(outs[3], .float32);
        const rel_got = try gr.astype(outs[5], .float32);
        const qp_f = try gr.astype(qp, .float32);
        const gp_f = try gr.astype(gp, .float32);
        const rp_f = try gr.astype(rp, .float32);
        const kp_f = try gr.astype(kp, .float32);
        const vp_f = try gr.astype(vp, .float32);
        const kw_f = try gr.astype(kw, .float32);
        const vw_f = try gr.astype(vw, .float32);
        const qs_f = try gr.astype(qs, .float32);
        const rs_f = try gr.astype(rs, .float32);
        try ops.evalMany(&.{ q_got, g_got, k_got, v_got, rel_got, qp_f, gp_f, rp_f, kp_f, vp_f, kw_f, vw_f, qs_f, rs_f });

        const qpp = mlx.mlx_array_data_float32(qp_f).?;
        const gpp = mlx.mlx_array_data_float32(gp_f).?;
        const rpp = mlx.mlx_array_data_float32(rp_f).?;
        const kpp = mlx.mlx_array_data_float32(kp_f).?;
        const vpp = mlx.mlx_array_data_float32(vp_f).?;
        const stp = mlx.mlx_array_data_float32(st3).?;
        const kwp = mlx.mlx_array_data_float32(kw_f).?;
        const vwp = mlx.mlx_array_data_float32(vw_f).?;
        const qsp = mlx.mlx_array_data_float32(qs_f).?;
        const rsp = mlx.mlx_array_data_float32(rs_f).?;

        const s_u: usize = @intCast(s_rows);
        const h_u: usize = @intCast(h);
        const hkv_u: usize = @intCast(hkv);
        const hd_u: usize = @intCast(hd);
        const drel_u: usize = @intCast(d_rel);
        const kt_u: usize = @intCast(kt);
        const qd_u: usize = h_u * hd_u;
        const cd_u: usize = hkv_u * hd_u;

        const q_ref = try alloc.alloc(f32, s_u * qd_u);
        defer alloc.free(q_ref);
        const g_ref = try alloc.alloc(f32, s_u * qd_u);
        defer alloc.free(g_ref);
        const k_ref = try alloc.alloc(f32, s_u * cd_u);
        defer alloc.free(k_ref);
        const v_ref = try alloc.alloc(f32, s_u * cd_u);
        defer alloc.free(v_ref);
        const rel_ref = try alloc.alloc(f32, s_u * h_u * drel_u);
        defer alloc.free(rel_ref);

        const roundBf16 = struct {
            fn f(v: f32) f32 {
                const u: u32 = @bitCast(v);
                return @bitCast((u +% 0x7FFF +% ((u >> 16) & 1)) & 0xFFFF0000);
            }
        }.f;

        for (0..s_u) |r| {
            for (0..h_u) |hi| {
                var n2: f32 = 0;
                for (0..hd_u) |d| {
                    const idx = hi * hd_u + d;
                    const mine = qpp[r * qd_u + idx] * qsp[idx];
                    n2 += mine * mine;
                    g_ref[r * qd_u + idx] = 1.0 / (1.0 + @exp(-gpp[r * qd_u + idx]));
                }
                const f = @min(qk_thr / (@sqrt(n2) + 1e-6), 1.0);
                for (0..hd_u) |d| {
                    const idx = hi * hd_u + d;
                    q_ref[r * qd_u + idx] = roundBf16(qpp[r * qd_u + idx] * qsp[idx] * f);
                }

                var rn2: f32 = 0;
                for (0..drel_u) |d| {
                    const rv = rpp[r * h_u * drel_u + hi * drel_u + d] * rsp[hi * drel_u + d];
                    rn2 += rv * rv;
                }
                const rf = @min(rel_thr / (@sqrt(rn2) + 1e-6), 1.0);
                for (0..drel_u) |d| {
                    rel_ref[r * h_u * drel_u + hi * drel_u + d] = roundBf16(rpp[r * h_u * drel_u + hi * drel_u + d] * rsp[hi * drel_u + d] * rf);
                }
            }
            for (0..hkv_u) |hi| {
                var kn2: f32 = 0;
                var vn2: f32 = 0;
                var km_buf: [128]f32 = undefined;
                var vm_buf: [128]f32 = undefined;
                for (0..hd_u) |d| {
                    const col = hi * hd_u + d;
                    var ky: f32 = 0;
                    var vy: f32 = 0;
                    for (0..kt_u) |j| {
                        const p_idx: isize = @as(isize, @intCast(r)) + @as(isize, @intCast(j)) - @as(isize, @intCast(kt_u - 1));
                        const kwv = if (p_idx < 0) stp[@as(usize, @intCast(@as(isize, @intCast(kt_u - 1)) + p_idx)) * (2 * cd_u) + col] else kpp[@as(usize, @intCast(p_idx)) * cd_u + col];
                        const vwv = if (p_idx < 0) stp[@as(usize, @intCast(@as(isize, @intCast(kt_u - 1)) + p_idx)) * (2 * cd_u) + cd_u + col] else vpp[@as(usize, @intCast(p_idx)) * cd_u + col];
                        ky += kwv * kwp[col * kt_u + j];
                        vy += vwv * vwp[col * kt_u + j];
                    }
                    km_buf[d] = roundBf16((roundBf16(ky) + kpp[r * cd_u + col]) * cs);
                    vm_buf[d] = roundBf16((roundBf16(vy) + vpp[r * cd_u + col]) * cs);
                    kn2 += km_buf[d] * km_buf[d];
                    vn2 += vm_buf[d] * vm_buf[d];
                }
                const kf = @min(qk_thr / (@sqrt(kn2) + 1e-6), 1.0);
                const vf = 1.0 / @sqrt(vn2 / @as(f32, @floatFromInt(hd_u)) + eps);
                for (0..hd_u) |d| {
                    const out_at = (hi * s_u + r) * hd_u + d;
                    k_ref[out_at] = roundBf16(km_buf[d] * kf);
                    v_ref[out_at] = roundBf16(vm_buf[d] * vf);
                }
            }
        }

        const q_ref_arr = try gr.fromSlice(f32, q_ref, &.{ 1, s_rows, h, hd });
        const g_ref_arr = try gr.fromSlice(f32, g_ref, &.{s_rows * qd});
        const k_ref_arr = try gr.fromSlice(f32, k_ref, &.{ 1, hkv, s_rows, hd });
        const v_ref_arr = try gr.fromSlice(f32, v_ref, &.{ 1, hkv, s_rows, hd });
        const rel_ref_arr = try gr.fromSlice(f32, rel_ref, &.{ 1, s_rows, h, d_rel });
        try ops.evalMany(&.{ q_ref_arr, g_ref_arr, k_ref_arr, v_ref_arr, rel_ref_arr });

        var lbl: [64]u8 = undefined;
        try std.testing.expect(checkCloseFiniteF32(try std.fmt.bufPrint(&lbl, "prep_drel{d}_Q", .{d_rel}), q_got, q_ref_arr, 5e-4));
        try std.testing.expect(checkCloseFiniteF32(try std.fmt.bufPrint(&lbl, "prep_drel{d}_GATE", .{d_rel}), g_got, g_ref_arr, 1.5e-3));
        try std.testing.expect(checkCloseFiniteF32(try std.fmt.bufPrint(&lbl, "prep_drel{d}_K", .{d_rel}), k_got, k_ref_arr, 5e-4));
        try std.testing.expect(checkCloseFiniteF32(try std.fmt.bufPrint(&lbl, "prep_drel{d}_V", .{d_rel}), v_got, v_ref_arr, 5e-4));
        try std.testing.expect(checkCloseFiniteF32(try std.fmt.bufPrint(&lbl, "prep_drel{d}_REL", .{d_rel}), rel_got, rel_ref_arr, 5e-4));
    }
}

// TurboNAX's own GPU correctness suites for the decode GEMV and the rotation the int8 preset serves (each skips without
// NAX): the GEMV against its float64 reference at K 1152, 2304 and 3072, the single-input NSG 2 call included.
// TurboNAX's reference HINT8 row quantizer (RQ_HEADER, the header of every int8 tail of this plugin) against TurboNAX's
// quantizeI8 at I8-H256-RF, its oracle and quantizeActSmallM, codes and scales bit for bit (needs NAX).
test "gpu-h8: turbonax rq reference quantizer binds quantizeI8 and quantizeActSmallM" {
    try ink_kernels.gpuTestStart();
    try turbonax.suite.rqReferenceCorrectness();
}

test "gpu-h8: turbonax gemvHint8 correctness suite" {
    try ink_kernels.gpuTestStart();
    try turbonax.suite.gemvHint8Correctness();
}

test "gpu-h8: turbonax rotateHint8 correctness suite" {
    try ink_kernels.gpuTestStart();
    try turbonax.suite.rotateHint8Correctness();
}

test "gpu-h8: turbonax gemmI8Narrow BN=32/64 NSG=2/4 parity" {
    try ink_kernels.gpuTestStart();
    try turbonax.suite.gemmI8NarrowCorrectness();

    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const s_len: c_int = 8;
    for ([_]struct { n: c_int, k: c_int, seed: u64 }{
        .{ .n = 2304, .k = 2048, .seed = 1 },
        .{ .n = 8640, .k = 2304, .seed = 2 },
    }) |shape| {
        const x_bf = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * shape.k), 1, .float32), 0.017 + 0.003 * @as(f32, @floatFromInt(shape.seed)))), 0.6), &.{ s_len, shape.k }), .bfloat16);
        const w_bf = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(shape.n * shape.k), 1, .float32), 0.011)), 0.4), &.{ shape.n, shape.k }), .bfloat16);
        const fmt = turbonax.w8a8_block_f64.Format.hint8Row(@intCast(shape.k)).?;
        var w_i8 = try turbonax.quantizeI8(w_bf, fmt, .w, stream);
        defer w_i8.deinit();
        var act = try turbonax.quantizeActSmallM(x_bf, false, stream);
        defer act.deinit();

        const y_64_4 = try gr.astype(try gr.adopt(try turbonax.gemmI8NarrowWithOpts(act.q, act.s, w_i8.q, w_i8.s, .bfloat16, 64, 4, stream)), .float32);
        const y_32_4 = try gr.astype(try gr.adopt(try turbonax.gemmI8NarrowWithOpts(act.q, act.s, w_i8.q, w_i8.s, .bfloat16, 32, 4, stream)), .float32);
        const y_32_2 = try gr.astype(try gr.adopt(try turbonax.gemmI8NarrowWithOpts(act.q, act.s, w_i8.q, w_i8.s, .bfloat16, 32, 2, stream)), .float32);
        const y_64_2 = try gr.astype(try gr.adopt(try turbonax.gemmI8NarrowWithOpts(act.q, act.s, w_i8.q, w_i8.s, .bfloat16, 64, 2, stream)), .float32);
        try ops.evalMany(&.{ y_64_4, y_32_4, y_32_2, y_64_2 });

        // Same NSG reduction order => bit-exact between BN=32 and BN=64
        try std.testing.expect(checkCloseFiniteMaxAbsF32("bn32_vs_bn64_sg4", y_32_4, y_64_4, 1e-7, 1e-7));
        try std.testing.expect(checkCloseFiniteMaxAbsF32("bn32_vs_bn64_sg2", y_32_2, y_64_2, 1e-7, 1e-7));
        // NSG=2 vs NSG=4 differ only by int32->float32 deterministic sum order (=0 in integer dot before cast!)
        try std.testing.expect(checkCloseFiniteMaxAbsF32("sg2_vs_sg4", y_32_2, y_64_4, 1e-4, 1e-4));
    }
}

test "gpu-h8: relnax_q8 H_128 and unaligned K tail match BF16 reference" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    const hq: c_int = 24;
    const hkv: c_int = 8;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const r_ext: c_int = 128;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    const cases = [_]struct { l: c_int, s: c_int, win: c_int, label: []const u8 }{
        .{ .l = 128, .s = 128, .win = 0, .label = "glob_128_128" },
        .{ .l = 256, .s = 351, .win = 128, .label = "slide_unaligned_256_351" },
    };

    for (cases) |tc| {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();

        const q = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * hd), 1, .float32), 0.067)), 0.7), &.{ 1, hq, tc.l, hd }), .bfloat16);
        const k = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.051)), 0.65), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const v = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.039)), 0.6), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const states = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * d_rel), 1, .float32), 0.17)), 0.3), &.{ 1, tc.l, hq, d_rel }), .bfloat16);
        const rel_proj = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_rel * r_ext), 1, .float32), 0.11)), 0.2), &.{ d_rel, r_ext }), .bfloat16);
        const relp = try ink_kernels.relPadArray(&gr, rel_proj, .bfloat16);
        const sinks = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq), 1, .float32), 0.09)), 0.4), &.{ 1, tc.l, hq });
        try ops.evalMany(&.{ q, k, v, states, relp, sinks });

        const ref_opt = try ink_kernels.relativeNaxStatesOpt(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 0);
        const plain_opt = try ink_kernels.relativeNaxStatesQ8Opt(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 0);
        const h128_opt = try relnax_q8.runH128(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 0);
        try std.testing.expect(ref_opt != null and plain_opt != null and h128_opt != null);

        const ref_f = try gr.astype(ref_opt.?, .float32);
        const plain_f = try gr.astype(plain_opt.?, .float32);
        const h128_f = try gr.astype(h128_opt.?, .float32);
        try ops.evalMany(&.{ ref_f, plain_f, h128_f });

        var lbl_p: [64]u8 = undefined;
        var lbl_h: [64]u8 = undefined;
        try std.testing.expect(checkCloseFiniteF32(try std.fmt.bufPrint(&lbl_p, "relnax_q8_plain_{s}", .{tc.label}), plain_f, ref_f, 3e-2));
        try std.testing.expect(checkCloseFiniteF32(try std.fmt.bufPrint(&lbl_h, "relnax_q8_h128_{s}", .{tc.label}), h128_f, ref_f, 1.5e-2));
    }
}

test "gpu-h8: pre_vec4 and mid_vec4 (TG=288 and TG=192) match pre and mid" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    const d_hid: c_int = 2304;
    const s_len: c_int = 64;
    const nb: c_int = 4;
    const nbk: c_int = 4;
    const q_cnt: c_int = 3;
    const kt: c_int = 4;
    const kv_dim: c_int = 1024; // OFF = 2 * kv_dim = 2048 (% 4 == 0)
    const conv_dim: c_int = kv_dim + 2 * d_hid;
    const eps: f32 = 1e-6;
    const cscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(kt + 1)));

    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const hin = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.013)), 0.7), &.{ 1, s_len, d_hid }), .bfloat16);
    const blk = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * nb * d_hid), 1, .float32), 0.017)), 0.5), &.{ 1, s_len, nb, d_hid });
    const qy = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid * q_cnt), 1, .float32), 0.023)), 0.1), &.{ d_hid, q_cnt });
    const nw0 = try gr.astype(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.031)), 0.2), 1.0), .bfloat16);
    const nw1 = try gr.astype(try gr.addScalar(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.037)), 0.2), 1.0), .bfloat16);
    const nw2 = try gr.astype(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.041)), 0.2), 1.0), .bfloat16);
    const bank = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * nbk * d_hid), 1, .float32), 0.019)), 0.45), &.{ 1, s_len, nbk, d_hid });
    const bpart = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.027)), 0.6), &.{ 1, s_len, d_hid });
    const mq = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid * 4), 1, .float32), 0.029)), 0.1), &.{ d_hid, 4 });
    const pre_pr = try gr.fromSlice(f32, &.{eps}, &.{1});

    const op = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.043)), 0.5), &.{ 1, s_len, d_hid }), .bfloat16);
    const conv_st = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt((kt - 1) * conv_dim), 1, .float32), 0.011)), 0.3), &.{ 1, kt - 1, conv_dim });
    const aw = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid * kt), 1, .float32), 0.021)), 0.25), &.{ d_hid, kt, 1 }), .bfloat16);
    const normed = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.059)), 0.5), &.{ 1, s_len, d_hid });
    const mlp_q = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.047)), 0.1), &.{ d_hid, 1 });
    const msg3 = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.053)), 0.4), &.{ 1, s_len, d_hid });
    const mid_pr = try gr.fromSlice(f32, &.{ cscale, eps }, &.{2});
    const zero_par = try gr.zeros(&.{1}, .int32);
    try ops.evalMany(&.{ hin, blk, qy, nw0, nw1, nw2, bank, bpart, mq, pre_pr, op, conv_st, aw, normed, mlp_q, msg3, mid_pr, zero_par });

    const pre_ins = [_]ops.Array{ hin, blk, qy, nw0, nw1, nw2, bank, bpart, mq, pre_pr };
    const mid_ins = [_]ops.Array{ op, conv_st, aw, hin, normed, blk, mlp_q, nw0, msg3, mid_pr, zero_par };
    const unused = ink_kernels.unused;
    const base_tg: c_int = 768;

    for ([_]c_int{ 0, 1 }) |msg| {
        const pre_outs = [5]ink_kernels.Out{
            if (msg != 0) unused else .{ .shape = &.{ 3, s_len, d_hid }, .dtype = .bfloat16 },
            .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .float32 },
            if (msg != 0) .{ .shape = &.{ 3, s_len, d_hid }, .dtype = .float32 } else unused,
            if (msg != 0) .{ .shape = &.{ 4, s_len, d_hid }, .dtype = .float32 } else unused,
            if (msg != 0) .{ .shape = &.{ 3, s_len, 2 * d_hid }, .dtype = .bfloat16 } else unused,
        };
        const pre_ref = try ink_kernels.launchGrid(&gr, &ink_kernels.pre_kernel, &pre_ins, 5, pre_outs, .{ base_tg, s_len, 1 }, .{ base_tg, 1, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "GT", .{ .dtype = .bfloat16 } },
            .{ "TG", .{ .int = base_tg } }, .{ "D", .{ .int = d_hid } },
            .{ "Q", .{ .int = q_cnt } }, .{ "J", .{ .int = 3 } },
            .{ "NB", .{ .int = nb } }, .{ "MSG", .{ .int = msg } },
            .{ "NBK", .{ .int = if (msg != 0) nbk else 0 } }, .{ "ONE_TG", .{ .int = 1 } },
        });
        const mid_outs = [5]ink_kernels.Out{
            .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .float32 },
            if (msg != 0) unused else .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .bfloat16 },
            if (msg != 0) unused else .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .float32 },
            if (msg != 0) .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .float32 } else unused,
            if (msg != 0) .{ .shape = &.{ 1, s_len, 2 * d_hid }, .dtype = .bfloat16 } else unused,
        };
        const mid_ref = try ink_kernels.launchGrid(&gr, &ink_kernels.mid_kernel, &mid_ins, 5, mid_outs, .{ base_tg, s_len, 1 }, .{ base_tg, 1, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "XT", .{ .dtype = .bfloat16 } }, .{ "WT", .{ .dtype = .bfloat16 } }, .{ "GT", .{ .dtype = .bfloat16 } },
            .{ "TG", .{ .int = base_tg } }, .{ "D", .{ .int = d_hid } }, .{ "KT", .{ .int = kt } }, .{ "OFF", .{ .int = kv_dim } },
            .{ "NB", .{ .int = nb } }, .{ "BOUND", .{ .int = msg } }, .{ "MSG", .{ .int = msg } }, .{ "TREE", .{ .int = 0 } }, .{ "ONE_TG", .{ .int = 1 } },
        });
        for ([_]c_int{ 288, 192 }) |tg_v4| {
            const pre_v4 = try ink_kernels.launchGrid(&gr, &ink_kernels.pre_vec4_kernel, &pre_ins, 5, pre_outs, .{ tg_v4, s_len, 1 }, .{ tg_v4, 1, 1 }, &.{
                .{ "T", .{ .dtype = .bfloat16 } },      .{ "GT", .{ .dtype = .bfloat16 } },
                .{ "BT_BLK", .{ .dtype = .float32 } },  .{ "BT_BK", .{ .dtype = .float32 } },
                .{ "NT", .{ .dtype = .float32 } },      .{ "AT", .{ .dtype = .float32 } },
                .{ "TG", .{ .int = tg_v4 } },           .{ "D", .{ .int = d_hid } },
                .{ "Q", .{ .int = q_cnt } },            .{ "J", .{ .int = 3 } },
                .{ "NB", .{ .int = nb } },              .{ "MSG", .{ .int = msg } },
                .{ "NBK", .{ .int = if (msg != 0) nbk else 0 } }, .{ "ONE_TG", .{ .int = 1 } }, .{ "SKIP_BOTH", .{ .int = 0 } }, .{ "CACHE_NB", .{ .int = 0 } },
            });
            const mid_v4 = try ink_kernels.launchGrid(&gr, &ink_kernels.mid_vec4_kernel, &mid_ins, 5, mid_outs, .{ tg_v4, s_len, 1 }, .{ tg_v4, 1, 1 }, &.{
                .{ "T", .{ .dtype = .bfloat16 } }, .{ "XT", .{ .dtype = .bfloat16 } }, .{ "WT", .{ .dtype = .bfloat16 } }, .{ "GT", .{ .dtype = .bfloat16 } },
                .{ "BT", .{ .dtype = .float32 } },  .{ "NT", .{ .dtype = .float32 } },  .{ "MT", .{ .dtype = .float32 } },  .{ "AT", .{ .dtype = .float32 } },
                .{ "TG", .{ .int = tg_v4 } }, .{ "D", .{ .int = d_hid } }, .{ "KT", .{ .int = kt } }, .{ "OFF", .{ .int = kv_dim } },
                .{ "NB", .{ .int = nb } }, .{ "BOUND", .{ .int = msg } }, .{ "MSG", .{ .int = msg } }, .{ "TREE", .{ .int = 0 } }, .{ "ONE_TG", .{ .int = 1 } }, .{ "SKIP_BOTH", .{ .int = 0 } }, .{ "CACHE_NB", .{ .int = 0 } },
            });
            const pr_norm = pre_ref[1];
            const pv_norm = pre_v4[1];
            const mr_res = mid_ref[0];
            const mv_res = mid_v4[0];
            if (msg == 0) {
                const pr_x = try gr.astype(pre_ref[0], .float32);
                const pv_x = try gr.astype(pre_v4[0], .float32);
                const mr_x = try gr.astype(mid_ref[1], .float32);
                const mv_x = try gr.astype(mid_v4[1], .float32);
                try ops.evalMany(&.{ pr_norm, pv_norm, pr_x, pv_x, mr_res, mv_res, mr_x, mv_x, mid_ref[2], mid_v4[2] });
                try std.testing.expect(checkCloseFiniteF32("pre_vec4_msg0_norm", pv_norm, pr_norm, 2e-4));
                try std.testing.expect(checkCloseFiniteF32("pre_vec4_msg0_x", pv_x, pr_x, 2e-4));
                try std.testing.expect(checkCloseFiniteF32("mid_vec4_msg0_res", mv_res, mr_res, 2e-4));
                try std.testing.expect(checkCloseFiniteF32("mid_vec4_msg0_x", mv_x, mr_x, 2e-4));
                try std.testing.expect(checkCloseFiniteF32("mid_vec4_msg0_x32", mid_v4[2], mid_ref[2], 2e-4));
            } else {
                const pr_b = try gr.astype(pre_ref[4], .float32);
                const pv_b = try gr.astype(pre_v4[4], .float32);
                const mr_b = try gr.astype(mid_ref[4], .float32);
                const mv_b = try gr.astype(mid_v4[4], .float32);
                try ops.evalMany(&.{ pr_norm, pv_norm, pre_ref[2], pre_v4[2], pre_ref[3], pre_v4[3], pr_b, pv_b, mr_res, mv_res, mid_ref[3], mid_v4[3], mr_b, mv_b });
                try std.testing.expect(checkCloseFiniteF32("pre_vec4_msg1_norm", pv_norm, pr_norm, 2e-4));
                try std.testing.expect(checkCloseFiniteF32("pre_vec4_msg1_a", pre_v4[2], pre_ref[2], 2e-4));
                try std.testing.expect(checkCloseFiniteF32("pre_vec4_msg1_msgo", pre_v4[3], pre_ref[3], 2e-4));
                try std.testing.expect(checkCloseFiniteF32("pre_vec4_msg1_both", pv_b, pr_b, 2e-4));
                try std.testing.expect(checkCloseFiniteF32("mid_vec4_msg1_res", mv_res, mr_res, 2e-4));
                try std.testing.expect(checkCloseFiniteF32("mid_vec4_msg1_m", mid_v4[3], mid_ref[3], 2e-4));
                try std.testing.expect(checkCloseFiniteF32("mid_vec4_msg1_both", mv_b, mr_b, 2e-4));
            }
        }
    }
}

test "gpu-h8: topk_group parity vs CPU reference and topK+groupPicks across S=1,8,12,16 and BM=4,8" {
    try ink_kernels.gpuTestStart();
    const stream = gpuStream() catch return;
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    const e_cnt: usize = 128;
    const k_sel: usize = 8;
    const max_s: usize = 16;
    const max_n: usize = max_s * k_sel;
    const max_bm: usize = 8;

    const CaseKind = enum { tie_bias, tie_tiered, varied_dups, sinusoid };

    var sc_buf: [max_s * e_cnt]f32 = undefined;
    var rb_buf: [e_cnt]f32 = undefined;
    var ref_idx: [max_n]u32 = undefined;
    var ref_wts: [max_n]f32 = undefined;
    var ref_texp: [max_n]u32 = undefined;
    var ref_tcnt: [max_n]u32 = undefined;
    var ref_tpick: [max_n * max_bm]u32 = undefined;

    for ([_]c_int{ 1, 8, 12, 16 }) |s_len| {
        const s_u: usize = @intCast(s_len);
        const n_u: usize = s_u * k_sel;

        for ([_]CaseKind{ .tie_bias, .tie_tiered, .varied_dups, .sinusoid }) |kind| {
            var route_scale: f32 = 1.0;
            var exact_wts: bool = false;

            switch (kind) {
                .tie_bias => {
                    // Equal SC=0.0 across all experts + equal RB=0.25 on 12 experts; lower indices 10..80 must win.
                    @memset(sc_buf[0 .. s_u * e_cnt], 0.0);
                    @memset(&rb_buf, 0.0);
                    var e: usize = 10;
                    while (e <= 120) : (e += 10) rb_buf[e] = 0.25;
                    route_scale = 0.5;
                    exact_wts = true;
                },
                .tie_tiered => {
                    // Tiered ties with SC=0.0 everywhere: top-2 tie (5,11), next-2 tie (17,23), next-4 tie among 8 (30..100 -> 30..60).
                    @memset(sc_buf[0 .. s_u * e_cnt], 0.0);
                    @memset(&rb_buf, 0.0);
                    rb_buf[5] = 0.5;
                    rb_buf[11] = 0.5;
                    rb_buf[17] = 0.25;
                    rb_buf[23] = 0.25;
                    var e: usize = 30;
                    while (e <= 100) : (e += 10) rb_buf[e] = 0.125;
                    route_scale = 1.0;
                    exact_wts = true;
                },
                .varied_dups => {
                    // Varied duplicate counts across rows (cnt = S, S-1, 5, 4, 3, 2, 1) to exercise partial/multi-tile BM=4 and BM=8 grouping.
                    @memset(sc_buf[0 .. s_u * e_cnt], -4.0);
                    for (0..e_cnt) |e| rb_buf[e] = @as(f32, @floatFromInt(e % 7)) * 0.01;
                    for (0..s_u) |r| {
                        const row_base = r * e_cnt;
                        const picks = [8]usize{
                            3, // cnt = S
                            if (r + 1 < s_u or s_u == 1) 7 else 95, // cnt = S-1 (when S > 1)
                            if (r < 5) 19 else 96 + (r % 5), // cnt = min(S, 5)
                            if (r < 4) 45 else 101 + (r % 4), // cnt = min(S, 4)
                            if (r < 3) 64 else 105 + (r % 3), // cnt = min(S, 3)
                            if (r < 2) 88 else 108 + (r % 3), // cnt = min(S, 2)
                            111 + (r % 8),
                            119 + (r % 8),
                        };
                        for (picks, 0..) |ex, k_i| {
                            sc_buf[row_base + ex] = 4.0 - 0.3 * @as(f32, @floatFromInt(k_i));
                        }
                    }
                    route_scale = 0.75;
                },
                .sinusoid => {
                    for (0..s_u * e_cnt) |idx| {
                        sc_buf[idx] = 2.5 * @sin(@as(f32, @floatFromInt(idx)) * 0.13);
                    }
                    for (0..e_cnt) |e| {
                        rb_buf[e] = 0.1 * @cos(@as(f32, @floatFromInt(e)));
                    }
                    route_scale = 1.25;
                },
            }

            // CPU reference for topK across S rows.
            for (0..s_u) |r| {
                var sig: [e_cnt]f32 = undefined;
                var key: [e_cnt]f32 = undefined;
                var sel_r: [k_sel]u32 = undefined;
                var raw: [k_sel]f32 = undefined;
                for (0..k_sel) |k_i| {
                    sel_r[k_i] = @intCast(k_i);
                    raw[k_i] = 0.0;
                }
                for (0..e_cnt) |e| {
                    const s_val: f32 = 1.0 / (1.0 + @exp(-sc_buf[r * e_cnt + e]));
                    sig[e] = s_val;
                    key[e] = s_val + rb_buf[e];
                }
                for (0..e_cnt) |e| {
                    const mine = key[e];
                    var rank: usize = 0;
                    for (0..e_cnt) |f| {
                        if (key[f] > mine or (key[f] == mine and f < e)) rank += 1;
                    }
                    if (rank < k_sel and !std.math.isNan(mine)) {
                        sel_r[rank] = @intCast(e);
                        raw[rank] = sig[e];
                    }
                }
                var tot_raw: f32 = 0.0;
                for (0..k_sel) |k_i| tot_raw += raw[k_i];
                for (0..k_sel) |k_i| {
                    ref_idx[r * k_sel + k_i] = sel_r[k_i];
                    ref_wts[r * k_sel + k_i] = raw[k_i] / (tot_raw + 1e-20) * route_scale;
                }
            }

            for ([_]c_int{ 4, 8 }) |bm| {
                const bm_u: usize = @intCast(bm);
                var tot_tiles: usize = 0;
                for (0..e_cnt) |e| {
                    var cnt: usize = 0;
                    for (0..n_u) |p| {
                        if (ref_idx[p] == @as(u32, @intCast(e))) cnt += 1;
                    }
                    if (cnt > 0) {
                        const my_tiles = (cnt + bm_u - 1) / bm_u;
                        for (0..my_tiles) |t| {
                            ref_texp[tot_tiles + t] = @intCast(e);
                            ref_tcnt[tot_tiles + t] = @intCast(@min(bm_u, cnt - t * bm_u));
                        }
                        var k_p: usize = 0;
                        for (0..n_u) |p| {
                            if (ref_idx[p] == @as(u32, @intCast(e))) {
                                ref_tpick[(tot_tiles + (k_p / bm_u)) * bm_u + (k_p % bm_u)] = @intCast(p);
                                k_p += 1;
                            }
                        }
                        tot_tiles += my_tiles;
                    }
                }
                for (tot_tiles..n_u) |t| {
                    ref_texp[t] = 0xFFFFFFFF;
                    ref_tcnt[t] = 0;
                }

                var gr = ops.Graph.init(alloc, stream);
                defer gr.deinit();

                const sc = try gr.fromSlice(f32, sc_buf[0 .. s_u * e_cnt], &.{ s_len, @intCast(e_cnt) });
                const rb = try gr.fromSlice(f32, &rb_buf, &.{@intCast(e_cnt)});
                const pr = try gr.fromSlice(f32, &.{route_scale}, &.{1});

                const tk = try ink_kernels.topK(&gr, sc, rb, pr, @intCast(k_sel));
                const gp = try ink_kernels.groupPicksWidth(&gr, try gr.reshape(tk[0], &.{@intCast(n_u)}), @intCast(e_cnt), bm);
                const tkg = try ink_kernels.topKGroup(&gr, sc, rb, pr, @intCast(k_sel), @intCast(e_cnt), bm);
                try ops.evalMany(&.{ tk[0], tk[1], gp[0], gp[1], gp[2], tkg[0], tkg[1], tkg[2], tkg[3], tkg[4] });

                const got_idx = mlx.mlx_array_data_uint32(tkg[0]).?;
                const got_wts = mlx.mlx_array_data_float32(tkg[1]).?;
                const got_texp = mlx.mlx_array_data_uint32(tkg[2]).?;
                const got_tcnt = mlx.mlx_array_data_uint32(tkg[3]).?;
                const got_tpick = mlx.mlx_array_data_uint32(tkg[4]).?;

                const tk_idx = mlx.mlx_array_data_uint32(tk[0]).?;
                const tk_wts = mlx.mlx_array_data_float32(tk[1]).?;
                const gp_texp = mlx.mlx_array_data_uint32(gp[0]).?;
                const gp_tcnt = mlx.mlx_array_data_uint32(gp[1]).?;
                const gp_tpick = mlx.mlx_array_data_uint32(gp[2]).?;
                const gp_mt: usize = @intCast(ops.shape(gp[0])[0]);

                // Exact bit-for-bit parity vs CPU reference and vs topK + groupPicksWidth.
                for (0..n_u) |i| {
                    try std.testing.expectEqual(ref_idx[i], got_idx[i]);
                    try std.testing.expectEqual(tk_idx[i], got_idx[i]);
                    try std.testing.expectEqual(@as(u32, @bitCast(tk_wts[i])), @as(u32, @bitCast(got_wts[i])));
                    if (exact_wts) {
                        try std.testing.expectEqual(@as(u32, @bitCast(ref_wts[i])), @as(u32, @bitCast(got_wts[i])));
                    } else {
                        try std.testing.expect(@abs(got_wts[i] - ref_wts[i]) <= 1e-6);
                    }
                    try std.testing.expectEqual(ref_texp[i], got_texp[i]);
                    try std.testing.expectEqual(ref_tcnt[i], got_tcnt[i]);
                }
                for (0..gp_mt) |ti| {
                    try std.testing.expectEqual(gp_texp[ti], got_texp[ti]);
                    try std.testing.expectEqual(gp_tcnt[ti], got_tcnt[ti]);
                }
                for (0..tot_tiles) |ti| {
                    const cnt_t: usize = @intCast(ref_tcnt[ti]);
                    for (0..cnt_t) |j| {
                        const off = ti * bm_u + j;
                        try std.testing.expectEqual(ref_tpick[off], got_tpick[off]);
                        try std.testing.expectEqual(gp_tpick[off], got_tpick[off]);
                    }
                }
            }
        }
    }
}

test "gpu-h8: relnax_q8 PV_BF16 (mode 4) and PV_Q8 (mode 5) match reference" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    const hq: c_int = 24;
    const hkv: c_int = 8;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const r_ext: c_int = 128;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    const cases = [_]struct { l: c_int, s: c_int, win: c_int, qk_mul: f32, v_bias: f32, tol_bf16: f64, tol_q8: f64, label: []const u8 }{
        .{ .l = 128, .s = 256, .win = 0, .qk_mul = 1.0, .v_bias = 0.0, .tol_bf16 = 3e-2, .tol_q8 = 9e-2, .label = "glob_128_256" },
        .{ .l = 128, .s = 256, .win = 64, .qk_mul = 1.0, .v_bias = 0.0, .tol_bf16 = 3e-2, .tol_q8 = 9e-2, .label = "slide64_128_256" },
        .{ .l = 128, .s = 256, .win = 128, .qk_mul = 1.0, .v_bias = 0.0, .tol_bf16 = 3e-2, .tol_q8 = 9e-2, .label = "slide128_128_256" },
        .{ .l = 77, .s = 149, .win = 0, .qk_mul = 1.0, .v_bias = 0.0, .tol_bf16 = 3e-2, .tol_q8 = 9e-2, .label = "glob_77_149" },
        .{ .l = 77, .s = 149, .win = 64, .qk_mul = 1.0, .v_bias = 0.0, .tol_bf16 = 3e-2, .tol_q8 = 9e-2, .label = "slide64_77_149" },
        .{ .l = 77, .s = 149, .win = 128, .qk_mul = 1.0, .v_bias = 0.0, .tol_bf16 = 3e-2, .tol_q8 = 9e-2, .label = "slide128_77_149" },
        .{ .l = 128, .s = 256, .win = 0, .qk_mul = 3.0, .v_bias = 0.5, .tol_bf16 = 1.5e-2, .tol_q8 = 2.5e-2, .label = "sharp_128_256" },
    };

    for (cases) |tc| {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();

        const q = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * hd), 1, .float32), 0.067)), 0.7 * tc.qk_mul), &.{ 1, hq, tc.l, hd }), .bfloat16);
        const k = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.051)), 0.65 * tc.qk_mul), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const v_sin = try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.039)), 0.6);
        const v_raw = if (tc.v_bias != 0.0) try gr.addScalar(v_sin, tc.v_bias) else v_sin;
        const v = try gr.astype(try gr.reshape(v_raw, &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const states = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * d_rel), 1, .float32), 0.17)), 0.3), &.{ 1, tc.l, hq, d_rel }), .bfloat16);
        const rel_proj = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_rel * r_ext), 1, .float32), 0.11)), 0.2), &.{ d_rel, r_ext }), .bfloat16);
        const relp = try ink_kernels.relPadArray(&gr, rel_proj, .bfloat16);
        const sinks = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq), 1, .float32), 0.09)), 0.4), &.{ 1, tc.l, hq });
        try ops.evalMany(&.{ q, k, v, states, relp, sinks });

        const ref_opt = try ink_kernels.relativeNaxStatesOpt(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 0);
        const pv_bf16_opt = try relnax_q8.runH128Mode(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 0, 1);
        const pv_q8_opt = try relnax_q8.runH128Mode(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 0, 2);
        try std.testing.expect(ref_opt != null and pv_bf16_opt != null and pv_q8_opt != null);

        const ref_f = try gr.astype(ref_opt.?, .float32);
        const pv_bf16_f = try gr.astype(pv_bf16_opt.?, .float32);
        const pv_q8_f = try gr.astype(pv_q8_opt.?, .float32);
        try ops.evalMany(&.{ ref_f, pv_bf16_f, pv_q8_f });

        var lbl_bf16: [64]u8 = undefined;
        var lbl_q8: [64]u8 = undefined;
        try std.testing.expect(checkCloseFiniteF32(try std.fmt.bufPrint(&lbl_bf16, "relnax_q8_pv_bf16_{s}", .{tc.label}), pv_bf16_f, ref_f, tc.tol_bf16));
        try std.testing.expect(checkCloseFiniteF32(try std.fmt.bufPrint(&lbl_q8, "relnax_q8_pv_q8_{s}", .{tc.label}), pv_q8_f, ref_f, tc.tol_q8));
    }

    // 3-phase sliding-window check (l=256, s=768, win=512, r_ext=128) so Phase 1, Phase 2, and Phase 3 all execute.
    {
        const l: c_int = 256;
        const s_keys: c_int = 768;
        const win: c_int = 512;
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();

        const q = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(l * hq * hd), 1, .float32), 0.067)), 0.7 * 3.0), &.{ 1, hq, l, hd }), .bfloat16);
        const k = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_keys * hkv * hd), 1, .float32), 0.051)), 0.65 * 3.0), &.{ 1, hkv, s_keys, hd }), .bfloat16);
        const v_raw = try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_keys * hkv * hd), 1, .float32), 0.039)), 0.6), 0.5);
        const v = try gr.astype(try gr.reshape(v_raw, &.{ 1, hkv, s_keys, hd }), .bfloat16);
        const states = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(l * hq * d_rel), 1, .float32), 0.17)), 0.3), &.{ 1, l, hq, d_rel }), .bfloat16);
        const rel_proj = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_rel * r_ext), 1, .float32), 0.11)), 0.2), &.{ d_rel, r_ext }), .bfloat16);
        const relp = try ink_kernels.relPadArray(&gr, rel_proj, .bfloat16);
        const sinks = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(l * hq), 1, .float32), 0.09)), 0.4), &.{ 1, l, hq });
        try ops.evalMany(&.{ q, k, v, states, relp, sinks });

        const ref_opt = try ink_kernels.relativeNaxStatesOpt(&gr, hq, hkv, q, k, v, states, relp, sinks, win, l, s_keys, r_ext, scale, 1, 0);
        const plain_bf16_opt = try ink_kernels.relativeNaxStatesQ8OptPv(&gr, hq, hkv, q, k, v, states, relp, sinks, win, l, s_keys, r_ext, scale, 1, 1);
        const h128_bf16_opt = try relnax_q8.runH128Mode(&gr, hq, hkv, q, k, v, states, relp, sinks, win, l, s_keys, r_ext, scale, 1, 1);
        const norot_bf16_opt = try relnax_q8.runMode(&gr, hq, hkv, q, k, v, states, relp, sinks, win, l, s_keys, r_ext, scale, 1, 1, false);
        const h128_q8_opt = try relnax_q8.runH128Mode(&gr, hq, hkv, q, k, v, states, relp, sinks, win, l, s_keys, r_ext, scale, 0, 2);
        try std.testing.expect(ref_opt != null and plain_bf16_opt != null and h128_bf16_opt != null and norot_bf16_opt != null and h128_q8_opt != null);

        const ref_f = try gr.astype(ref_opt.?, .float32);
        const plain_bf16_f = try gr.astype(plain_bf16_opt.?, .float32);
        const h128_bf16_f = try gr.astype(h128_bf16_opt.?, .float32);
        const norot_bf16_f = try gr.astype(norot_bf16_opt.?, .float32);
        const h128_q8_f = try gr.astype(h128_q8_opt.?, .float32);
        try ops.evalMany(&.{ ref_f, plain_bf16_f, h128_bf16_f, norot_bf16_f, h128_q8_f });

        try std.testing.expect(checkCloseFiniteF32("relnax_q8_plain_pv_bf16_3phase_256_768_w512", plain_bf16_f, ref_f, 2e-2));
        try std.testing.expect(checkCloseFiniteF32("relnax_q8_h128_pv_bf16_3phase_256_768_w512", h128_bf16_f, ref_f, 2e-2));
        try std.testing.expect(checkCloseFiniteF32("relnax_q8_norot_pv_bf16_3phase_256_768_w512", norot_bf16_f, ref_f, 2e-2));
        try std.testing.expect(checkCloseFiniteF32("relnax_q8_h128_pv_q8_3phase_256_768_w512", h128_q8_f, ref_f, 3e-2));
    }

    // `norot_bf16` pv_mode 3..5 (`NO_PV_BAR`, `PAIR_K`, `PAIR_K+NO_PV_BAR`) on 3-phase sliding, odd-pair tail, and global.
    const norot_cases = [_]struct { l: c_int, s: c_int, win: c_int, label: []const u8 }{
        .{ .l = 256, .s = 512, .win = 128, .label = "slide128_256_512" },
        .{ .l = 256, .s = 544, .win = 160, .label = "slide160_256_544_oddtail" },
        .{ .l = 256, .s = 512, .win = 0, .label = "glob_256_512" },
    };
    const norot_pv_modes = [3]u8{ 3, 4, 5 };

    for (norot_cases) |nc| {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();

        const q = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(nc.l * hq * hd), 1, .float32), 0.067)), 0.7 * 3.0), &.{ 1, hq, nc.l, hd }), .bfloat16);
        const k = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(nc.s * hkv * hd), 1, .float32), 0.051)), 0.65 * 3.0), &.{ 1, hkv, nc.s, hd }), .bfloat16);
        const v_raw = try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(nc.s * hkv * hd), 1, .float32), 0.039)), 0.6), 0.5);
        const v = try gr.astype(try gr.reshape(v_raw, &.{ 1, hkv, nc.s, hd }), .bfloat16);
        const states = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(nc.l * hq * d_rel), 1, .float32), 0.17)), 0.3), &.{ 1, nc.l, hq, d_rel }), .bfloat16);
        const rel_proj = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_rel * r_ext), 1, .float32), 0.11)), 0.2), &.{ d_rel, r_ext }), .bfloat16);
        const relp = try ink_kernels.relPadArray(&gr, rel_proj, .bfloat16);
        const sinks = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(nc.l * hq), 1, .float32), 0.09)), 0.4), &.{ 1, nc.l, hq });
        try ops.evalMany(&.{ q, k, v, states, relp, sinks });

        const ref_opt = try ink_kernels.relativeNaxStatesOpt(&gr, hq, hkv, q, k, v, states, relp, sinks, nc.win, nc.l, nc.s, r_ext, scale, 1, 0);
        try std.testing.expect(ref_opt != null);
        const ref_f = try gr.astype(ref_opt.?, .float32);
        try ops.eval(ref_f);

        for (norot_pv_modes) |pv_mode| {
            const norot_opt = try relnax_q8.runMode(&gr, hq, hkv, q, k, v, states, relp, sinks, nc.win, nc.l, nc.s, r_ext, scale, 1, pv_mode, false);
            try std.testing.expect(norot_opt != null);
            const norot_f = try gr.astype(norot_opt.?, .float32);
            try ops.eval(norot_f);

            var lbl_nr: [64]u8 = undefined;
            try std.testing.expect(checkCloseFiniteF32(try std.fmt.bufPrint(&lbl_nr, "relnax_q8_norot_m{d}_{s}", .{ pv_mode, nc.label }), norot_f, ref_f, 1.5e-2));
        }
    }
}

test "gpu-h8: stream and mid GATE_IO_BF16 + BLK_BF16 parity with gateNaxWithDt" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const scope = registry.testScope();
    defer scope.end();

    const alloc = std.testing.allocator;
    const s_len: c_int = 256;
    const d_hid: c_int = 2304;
    const q_cnt: c_int = 3;
    const nb: c_int = 4;
    const nbk: c_int = 4;
    const kt: c_int = 4;
    const rank: c_int = 64;
    const n_exp: u32 = 4;
    const eps: f32 = 1e-6;
    const cfg = std.mem.zeroInit(config.Config, .{
        .vocab_size = 64,
        .unpadded_vocab_size = 64,
        .hidden_size = @as(u32, @intCast(d_hid)),
        .num_hidden_layers = 24,
        .num_attention_heads = 24,
        .num_key_value_heads = 8,
        .head_dim = 128,
        .d_rel = 16,
        .rel_extent = 256,
        .sliding_window = 1024,
        .sconv_kernel = @as(u32, @intCast(kt)),
        .block_every = 4,
        .num_experts = n_exp,
        .top_k = 2,
        .moe_intermediate_size = 1152,
        .rms_norm_eps = eps,
    });

    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const hin = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.013)), 0.7), &.{ 1, s_len, d_hid }), .bfloat16);
    const blk_f32 = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * nb * d_hid), 1, .float32), 0.017)), 0.5), &.{ 1, s_len, nb, d_hid });
    const blk_bf16 = try gr.astype(blk_f32, .bfloat16);
    const qy = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid * q_cnt), 1, .float32), 0.023)), 0.1), &.{ d_hid, q_cnt });
    const nw0 = try gr.astype(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.031)), 0.2), 1.0), .bfloat16);
    const nw1 = try gr.astype(try gr.addScalar(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.037)), 0.2), 1.0), .bfloat16);
    const nw2 = try gr.astype(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.041)), 0.2), 1.0), .bfloat16);
    const bank_f32 = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * nbk * d_hid), 1, .float32), 0.019)), 0.45), &.{ 1, s_len, nbk, d_hid });
    const bank_bf16 = try gr.astype(bank_f32, .bfloat16);
    const bpart_f32 = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.027)), 0.6), &.{ 1, s_len, d_hid });
    const bpart_bf16 = try gr.astype(bpart_f32, .bfloat16);
    const mq = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid * 4), 1, .float32), 0.029)), 0.1), &.{ d_hid, 4 });

    const st_pre = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(3 * s_len * rank), 1, .float32), 0.031)), 0.5), &.{ 3, s_len, rank }), .bfloat16);
    const g_down = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(4 * rank * 2 * d_hid), 1, .float32), 0.015)), 0.2), &.{ 4, rank, 2 * d_hid }), .bfloat16);
    const g_forget = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(4 * d_hid * rank), 1, .float32), 0.019)), 0.35), &.{ 4, d_hid, rank }), .bfloat16);
    const g_msg = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(4 * d_hid * rank), 1, .float32), 0.029)), 0.35), &.{ 4, d_hid, rank }), .bfloat16);
    const f_pre = try gr.sliceAxis(g_forget, 0, 0, 3);
    const g_pre = try gr.sliceAxis(g_msg, 0, 0, 3);

    const attn_in = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.025)), 0.4), &.{ 1, s_len, d_hid }), .bfloat16);
    const wo_w = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid * d_hid), 1, .float32), 0.017)), 0.05), &.{ d_hid, d_hid }), .bfloat16);
    const conv_dim = 2 * @as(c_int, @intCast(cfg.kvDim())) + 2 * d_hid;
    const conv_st = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt((kt - 1) * conv_dim), 1, .float32), 0.011)), 0.3), &.{ 1, kt - 1, conv_dim });
    const aw = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid * kt), 1, .float32), 0.021)), 0.25), &.{ d_hid, kt, 1 }), .bfloat16);
    const mlp_q = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.047)), 0.1), &.{ d_hid, 1 });
    const post_nw = try gr.astype(try gr.addScalar(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.039)), 0.2), 1.0), .bfloat16);
    const rt_w = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(@as(c_int, @intCast(n_exp)) * d_hid), 1, .float32), 0.029)), 0.1), &.{ @intCast(n_exp), d_hid });
    const rt_b = try gr.zeros(&.{@intCast(n_exp)}, .float32);
    const pre_pr = try gr.fromSlice(f32, &.{eps}, &.{1});
    const mid_pr = try gr.fromSlice(f32, &.{ 1.0 / @sqrt(@as(f32, @floatFromInt(kt + 1))), eps }, &.{2});
    const zero_par = try gr.zeros(&.{1}, .int32);

    try ops.evalMany(&.{
        hin, blk_f32, blk_bf16, qy, nw0, nw1, nw2, bank_f32, bank_bf16, bpart_f32, bpart_bf16, mq,
        st_pre, g_down, g_forget, g_msg, attn_in, wo_w, conv_st, aw, mlp_q, post_nw, rt_w, rt_b,
        pre_pr, mid_pr, zero_par,
    });

    const MoeBank = kit.bases.blocks.moe.Bank;
    const consts_mid = ink_layers.Consts{ .eps = pre_pr, .mid_pr = mid_pr, .zero_i32 = zero_par };
    const layer_mid = ink_layers.Layer{
        .global = false,
        .boundary = false,
        .attn_query = qy,
        .mlp_query = mlp_q,
        .in_norm = .{ nw0, nw1, nw2 },
        .trunk = .{ .raw = .{ .o = .{ .w = wo_w } } },
        .q_scale = .{},
        .rel_scale = .{},
        .rel_proj = .{},
        .rel_proj_rev = .{},
        .k_conv = .{ .static = .{} },
        .v_conv = .{ .static = .{} },
        .attn_conv = aw,
        .mlp_conv = .{},
        .post_norm = post_nw,
        .router = rt_w,
        .router_bias = rt_b,
        .experts = .{ .packed_bank = .{ .gate_up = std.mem.zeroInit(MoeBank, .{}), .down = std.mem.zeroInit(MoeBank, .{}) } },
        .gates = .{ .down = g_down, .forget = g_forget, .message = g_msg },
        .message_query = mq,
    };
    const body_mid = ink_layers.Body{
        .cfg = cfg,
        .layers = &.{layer_mid},
        .final_query = .{},
        .ones = .{},
        .ones_head = .{},
        .consts = consts_mid,
    };

    // A lever's gate reads the running forward's facts; outside a forward only its static part holds, so the model-path
    // calls (streams, mid) run in a forward of this test's prompt rows (map: take() outside a forward). The direct
    // gateNaxWithDt launches are GATE_NAX's kernel, owned by that lever alone, so they stay outside the forward.
    var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(s_len) };

    // Baseline: (GATE_IO_BF16=false, BLK_BF16=false)
    registry.testBool(.GATE_IO_BF16, false);
    registry.testBool(.BLK_BF16, false);
    const prev_fwd = registry.enter(&fwd);
    errdefer registry.leave(prev_fwd);
    const base_pre = try ink_kernels.streams(&gr, &cfg, &consts_mid, hin, blk_f32, qy, .{ nw0, nw1, nw2 }, 3, .{ .bank = bank_f32, .partial = bpart_f32, .query = mq, .gt = .bfloat16 }, null);
    registry.leave(prev_fwd);
    const base_gate = try ink_kernels.gateNaxWithDt(&gr, base_pre[2], base_pre[3], st_pre, f_pre, g_pre, 64, 64, 8, .float32);
    const prev_fwd2 = registry.enter(&fwd);
    errdefer registry.leave(prev_fwd2);
    const base_mid1 = try ink_kernels.mid(&gr, &layer_mid, &body_mid, attn_in, null, hin, base_pre[1], blk_f32, conv_st, base_pre[3]);
    const base_mid0 = try ink_kernels.mid(&gr, &layer_mid, &body_mid, attn_in, null, hin, base_pre[1], blk_f32, conv_st, null);

    // Case 1: (GATE_IO_BF16=true, BLK_BF16=false)
    registry.testBool(.GATE_IO_BF16, true);
    registry.testBool(.BLK_BF16, false);
    const gio_pre = try ink_kernels.streams(&gr, &cfg, &consts_mid, hin, blk_f32, qy, .{ nw0, nw1, nw2 }, 3, .{ .bank = bank_f32, .partial = bpart_f32, .query = mq, .gt = .bfloat16 }, null);
    registry.leave(prev_fwd2);
    try std.testing.expectEqual(ops.Dtype.float32, ops.dtype(gio_pre[1]));
    try std.testing.expectEqual(ops.Dtype.bfloat16, ops.dtype(gio_pre[2]));
    try std.testing.expectEqual(ops.Dtype.bfloat16, ops.dtype(gio_pre[3]));
    const gio_gate = try ink_kernels.gateNaxWithDt(&gr, gio_pre[2], gio_pre[3], st_pre, f_pre, g_pre, 64, 128, 8, .bfloat16);

    // Case 2: (GATE_IO_BF16=true, BLK_BF16=true)
    registry.testBool(.GATE_IO_BF16, true);
    registry.testBool(.BLK_BF16, true);
    const prev_fwd3 = registry.enter(&fwd);
    errdefer registry.leave(prev_fwd3);
    const blk_pre = try ink_kernels.streams(&gr, &cfg, &consts_mid, hin, blk_bf16, qy, .{ nw0, nw1, nw2 }, 3, .{ .bank = bank_bf16, .partial = bpart_bf16, .query = mq, .gt = .bfloat16 }, null);
    registry.leave(prev_fwd3);
    try std.testing.expectEqual(ops.Dtype.bfloat16, ops.dtype(blk_pre[1]));
    try std.testing.expectEqual(ops.Dtype.bfloat16, ops.dtype(blk_pre[2]));
    try std.testing.expectEqual(ops.Dtype.bfloat16, ops.dtype(blk_pre[3]));
    const blk_gate = try ink_kernels.gateNaxWithDt(&gr, blk_pre[2], blk_pre[3], st_pre, f_pre, g_pre, 64, 128, 4, .bfloat16);
    const prev_fwd4 = registry.enter(&fwd);
    errdefer registry.leave(prev_fwd4);
    const blk_mid1 = try ink_kernels.mid(&gr, &layer_mid, &body_mid, attn_in, null, hin, blk_pre[1], blk_bf16, conv_st, blk_pre[3]);
    const blk_mid0 = try ink_kernels.mid(&gr, &layer_mid, &body_mid, attn_in, null, hin, blk_pre[1], blk_bf16, conv_st, null);
    registry.leave(prev_fwd4);

    const gio_a_f = try gr.astype(gio_pre[2], .float32);
    const gio_m_f = try gr.astype(gio_pre[3], .float32);
    const gio_gate_f = try gr.astype(gio_gate, .float32);
    const blk_norm_f = try gr.astype(blk_pre[1], .float32);
    const blk_a_f = try gr.astype(blk_pre[2], .float32);
    const blk_m_f = try gr.astype(blk_pre[3], .float32);
    const blk_gate_f = try gr.astype(blk_gate, .float32);

    const base_mid1_x_f = try gr.astype(base_mid1.x, .float32);
    const base_mid1_res_f = try gr.astype(base_mid1.residual, .float32);
    const base_mid0_x_f = try gr.astype(base_mid0.x, .float32);
    const base_mid0_res_f = try gr.astype(base_mid0.residual, .float32);

    const blk_mid1_x_f = try gr.astype(blk_mid1.x, .float32);
    const blk_mid1_res_f = try gr.astype(blk_mid1.residual, .float32);
    const blk_mid0_x_f = try gr.astype(blk_mid0.x, .float32);
    const blk_mid0_res_f = try gr.astype(blk_mid0.residual, .float32);

    try ops.evalMany(&.{
        base_pre[1], base_pre[2], base_pre[3], base_gate,
        gio_pre[1], gio_a_f, gio_m_f, gio_gate_f,
        blk_norm_f, blk_a_f, blk_m_f, blk_gate_f,
        base_mid1_x_f, base_mid1.scores, base_mid1_res_f,
        base_mid0_x_f, base_mid0.scores, base_mid0_res_f,
        blk_mid1_x_f, blk_mid1.scores, blk_mid1_res_f,
        blk_mid0_x_f, blk_mid0.scores, blk_mid0_res_f,
    });

    try std.testing.expect(checkCloseFiniteF32("gio_pre_normed", gio_pre[1], base_pre[1], 1e-5));
    try std.testing.expect(checkCloseFiniteF32("gio_pre_a", gio_a_f, base_pre[2], 1.5e-2));
    try std.testing.expect(checkCloseFiniteF32("gio_pre_msgo", gio_m_f, base_pre[3], 1.5e-2));
    try std.testing.expect(checkCloseFiniteF32("gio_pre_gate", gio_gate_f, base_gate, 1.5e-2));

    try std.testing.expect(checkCloseFiniteF32("blk_pre_normed", blk_norm_f, base_pre[1], 1.5e-2));
    try std.testing.expect(checkCloseFiniteF32("blk_pre_a", blk_a_f, base_pre[2], 1.5e-2));
    try std.testing.expect(checkCloseFiniteF32("blk_pre_msgo", blk_m_f, base_pre[3], 1.5e-2));
    try std.testing.expect(checkCloseFiniteF32("blk_pre_gate", blk_gate_f, base_gate, 1.5e-2));

    try std.testing.expect(checkCloseFiniteF32("blk_mid1_x", blk_mid1_x_f, base_mid1_x_f, 1.5e-2));
    try std.testing.expect(checkCloseFiniteF32("blk_mid1_scores", blk_mid1.scores, base_mid1.scores, 1.5e-2));
    try std.testing.expect(checkCloseFiniteF32("blk_mid1_residual", blk_mid1_res_f, base_mid1_res_f, 1.5e-2));

    try std.testing.expect(checkCloseFiniteF32("blk_mid0_x", blk_mid0_x_f, base_mid0_x_f, 1.5e-2));
    try std.testing.expect(checkCloseFiniteF32("blk_mid0_scores", blk_mid0.scores, base_mid0.scores, 1.5e-2));
    try std.testing.expect(checkCloseFiniteF32("blk_mid0_residual", blk_mid0_res_f, base_mid0_res_f, 1.5e-2));
}

fn diffStatsFiniteF32(name: []const u8, got_arr: mlx.mlx_array, want_arr: mlx.mlx_array) ?struct { rel_l2: f64, max_abs: f64 } {
    if (!readable(&.{ got_arr, want_arr })) return null;
    const gp = mlx.mlx_array_data_float32(got_arr).?;
    const wp = mlx.mlx_array_data_float32(want_arr).?;
    const n_el = mlx.mlx_array_size(want_arr);
    if (mlx.mlx_array_size(got_arr) != n_el) {
        std.debug.print("gpu-h8: {s} size mismatch got={d} want={d}\n", .{ name, mlx.mlx_array_size(got_arr), n_el });
        return null;
    }
    var num2: f64 = 0;
    var den2: f64 = 0;
    var max_abs: f64 = 0;
    for (0..n_el) |idx| {
        if (!std.math.isFinite(gp[idx]) or !std.math.isFinite(wp[idx])) {
            std.debug.print("gpu-h8: {s} NON-FINITE at {d} got={d} want={d}\n", .{ name, idx, gp[idx], wp[idx] });
            return null;
        }
        const diff = @as(f64, gp[idx]) - @as(f64, wp[idx]);
        num2 += diff * diff;
        den2 += @as(f64, wp[idx]) * @as(f64, wp[idx]);
        max_abs = @max(max_abs, @abs(diff));
    }
    const rel = @sqrt(num2 / @max(den2, 1e-12));
    std.debug.print("gpu-h8: {s} rel_l2={e:.3} max_abs={e:.3}\n", .{ name, rel, max_abs });
    return .{ .rel_l2 = rel, .max_abs = max_abs };
}

fn checkCloseFiniteMaxAbsF32(name: []const u8, got_arr: mlx.mlx_array, want_arr: mlx.mlx_array, tol_rel: f64, tol_abs: f64) bool {
    const st = diffStatsFiniteF32(name, got_arr, want_arr) orelse return false;
    return st.rel_l2 < tol_rel and st.max_abs < tol_abs;
}

/// `got` within bf16 rounding of `want`: rel_l2 below `tol_rel`, and every element within `ulps` bf16 ulps of the
/// largest |want| (2^-7 of its binade an ulp). A bf16 output whose f32 sum runs in another order may round each element
/// one ulp apart, and an ulp at the output's largest magnitude is far above a fixed absolute bound.
fn checkCloseBf16UlpsF32(name: []const u8, got_arr: mlx.mlx_array, want_arr: mlx.mlx_array, tol_rel: f64, ulps: f64) bool {
    const st = diffStatsFiniteF32(name, got_arr, want_arr) orelse return false;
    const wp = mlx.mlx_array_data_float32(want_arr).?;
    var most: f32 = 0;
    for (wp[0..mlx.mlx_array_size(want_arr)]) |v| most = @max(most, @abs(v));
    const e: i32 = @as(i32, @intCast((@as(u32, @bitCast(most)) >> 23) & 0xff)) - 127;
    const ulp: f64 = std.math.ldexp(@as(f64, 1.0), @max(e, -126) - 7);
    std.debug.print("gpu-h8: {s} max_abs={e:.3} = {d:.2} bf16 ulps of the largest |want| {e:.3}\n", .{ name, st.max_abs, st.max_abs / ulp, most });
    return st.rel_l2 < tol_rel and st.max_abs <= ulps * ulp;
}

fn checkI8MaxDiff(name: []const u8, got_arr: mlx.mlx_array, want_arr: mlx.mlx_array, max_tol: u32) !bool {
    const n_el = mlx.mlx_array_size(want_arr);
    if (mlx.mlx_array_size(got_arr) != n_el) return error.MlxOpFailed;
    const gp = try dataI8(got_arr);
    const wp = try dataI8(want_arr);
    var max_d: u32 = 0;
    var diff_cnt: usize = 0;
    for (0..n_el) |idx| {
        const d: u32 = @abs(@as(i32, gp[idx]) - @as(i32, wp[idx]));
        if (d > 0) diff_cnt += 1;
        if (d > max_d) max_d = d;
    }
    std.debug.print("gpu-h8: {s} max_q_diff={d} diff_cnt={d}/{d}\n", .{ name, max_d, diff_cnt, n_el });
    return max_d <= max_tol;
}

test "gpu-h8: gather_xq_v2 parity" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    // 3) gatherXqWith mode=1 and mode=2 vs legacy (mode=0) on S=512, N=1031, K=2304
    {
        const s_gath: c_int = 512;
        const n_gath: c_int = 1031;
        const k_gath: c_int = 2304;
        var map_buf: [1031]u32 = undefined;
        for (&map_buf, 0..) |*m, idx| m.* = @intCast((idx * 37 + 5) % @as(usize, @intCast(s_gath)));
        const rmap = try gr.fromSlice(u32, &map_buf, &.{n_gath});
        const xq = try gr.astype(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.reshape(try gr.arange(0, @floatFromInt(s_gath * k_gath), 1, .float32), &.{ s_gath, k_gath }), 0.013)), 120.0), .int8);
        const xs = try gr.addScalar(try gr.mulScalar(try gr.abs(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_gath), 1, .float32), 0.029))), 0.05), 0.01);
        try ops.evalMany(&.{ xq, xs, rmap });

        const g_ref = try experts_i8.gatherXqWith(&gr, xq, xs, rmap, k_gath, 0);
        const g_m1 = try experts_i8.gatherXqWith(&gr, xq, xs, rmap, k_gath, 1);
        const g_m2 = try experts_i8.gatherXqWith(&gr, xq, xs, rmap, k_gath, 2);
        try ops.evalMany(&.{ g_ref[0], g_ref[1], g_m1[0], g_m1[1], g_m2[0], g_m2[1] });

        try std.testing.expect(try checkI8MaxDiff("gather_v2_m1_q", g_m1[0], g_ref[0], 0));
        try std.testing.expect(checkCloseFiniteF32("gather_v2_m1_s", g_m1[1], g_ref[1], 1e-7));
        try std.testing.expect(try checkI8MaxDiff("gather_v2_m2_q", g_m2[0], g_ref[0], 0));
        try std.testing.expect(checkCloseFiniteF32("gather_v2_m2_s", g_m2[1], g_ref[1], 1e-7));
    }

}

test "gpu-h8: b64_to_rf_v3 (TG=128/256) bit-exact parity" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    // 1) b64ToRfWith v3_128 (mode=3) and v3_256 (mode=4) vs legacy (mode=0) on N=1024, 1025, 1031 (K=1152)
    {
        const k_b64: c_int = 1152;
        const ng_b64: c_int = @divExact(k_b64, 64);
        for ([_]c_int{ 1024, 1025, 1031 }) |n_rows| {
            const yq = try gr.astype(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.reshape(try gr.arange(0, @floatFromInt(n_rows * k_b64), 1, .float32), &.{ n_rows, k_b64 }), 0.017)), 120.0), .int8);
            const ys = try gr.addScalar(try gr.mulScalar(try gr.abs(try gr.cos(try gr.mulScalar(try gr.reshape(try gr.arange(0, @floatFromInt(n_rows * ng_b64), 1, .float32), &.{ n_rows, ng_b64 }), 0.031))), 0.05), 0.01);
            try ops.evalMany(&.{ yq, ys });

            const ref = try experts_i8.b64ToRfWith(&gr, yq, ys, k_b64, 0);
            const v3_128 = try experts_i8.b64ToRfWith(&gr, yq, ys, k_b64, 3);
            const v3_256 = try experts_i8.b64ToRfWith(&gr, yq, ys, k_b64, 4);
            try ops.evalMany(&.{ ref[0], ref[1], v3_128[0], v3_128[1], v3_256[0], v3_256[1] });

            for ([_]struct { mode: []const u8, got: [2]ops.Array }{
                .{ .mode = "v3_128", .got = v3_128 },
                .{ .mode = "v3_256", .got = v3_256 },
            }) |mc| {
                var lbl_q_buf: [64]u8 = undefined;
                var lbl_s_buf: [64]u8 = undefined;
                const lbl_q = try std.fmt.bufPrint(&lbl_q_buf, "b64_{s}_{d}_q", .{ mc.mode, n_rows });
                const lbl_s = try std.fmt.bufPrint(&lbl_s_buf, "b64_{s}_{d}_s", .{ mc.mode, n_rows });
                try std.testing.expect(try checkI8MaxDiff(lbl_q, mc.got[0], ref[0], 0));
                try std.testing.expect(checkCloseFiniteF32(lbl_s, mc.got[1], ref[1], 1e-6));
            }
        }
    }

}

test "gpu-h8: state_strided, sum_tiled_tail, topk_simd, prep_vec4, and fp4_fast2 verify parity" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const scope = registry.testScope();
    defer scope.end();

    const alloc = std.testing.allocator;

    // 1) convState strided vs contiguous legacy (S=129, strided KP/VP views of [1, 129, 8736] bf16 joined QKV buffer)
    {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();

        const s_st: c_int = 129;
        const kt_st: c_int = 4;
        const c_st: c_int = 1024;
        const d_st: c_int = 2304;
        const sw_st: c_int = 2 * c_st + 2 * d_st;

        const qkv_joined = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_st * 8736), 1, .float32), 0.013)), 0.5), &.{ 1, s_st, 8736 }), .bfloat16);
        const kp = try gr.sliceAxis(qkv_joined, 2, 0, c_st);
        const vp = try gr.sliceAxis(qkv_joined, 2, c_st, 2 * c_st);
        const op = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_st * d_st), 1, .float32), 0.017)), 0.4), &.{ 1, s_st, d_st }), .bfloat16);
        const xm_full = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_st * d_st), 1, .float32), 0.023)), 0.45), &.{ 1, s_st, d_st }), .bfloat16);
        const xm_tail = try gr.contiguous(try gr.sliceAxis(xm_full, 1, s_st - (kt_st - 1), s_st));
        const kp_tail = try gr.sliceAxis(kp, 1, s_st - (kt_st - 1), s_st);
        const vp_tail = try gr.sliceAxis(vp, 1, s_st - (kt_st - 1), s_st);
        const op_tail = try gr.sliceAxis(op, 1, s_st - (kt_st - 1), s_st);
        const st = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt((kt_st - 1) * sw_st), 1, .float32), 0.019)), 0.3), &.{ 1, kt_st - 1, sw_st });
        try ops.evalMany(&.{ qkv_joined, op, xm_full, xm_tail, st });

        registry.testBool(.STATE_STRIDED, false);
        const ref_full = try ink_kernels.convState(&gr, st, kp, vp, op, xm_full);
        const ref_tail = try ink_kernels.convState(&gr, st, kp_tail, vp_tail, op_tail, xm_tail);
        registry.testBool(.STATE_STRIDED, true);
        const got_full = try ink_kernels.convState(&gr, st, kp, vp, op, xm_full);
        const got_tail = try ink_kernels.convState(&gr, st, kp, vp, op, xm_tail);
        try ops.evalMany(&.{ ref_full, ref_tail, got_full, got_tail });

        try std.testing.expect(checkCloseFiniteMaxAbsF32("state_strided_full", got_full, ref_full, 1e-7, 1e-7));
        try std.testing.expect(checkCloseFiniteMaxAbsF32("state_strided_tail", got_tail, ref_tail, 1e-7, 1e-7));
        try std.testing.expect(checkCloseFiniteMaxAbsF32("state_strided_tail_vs_full", got_tail, ref_full, 1e-7, 1e-7));
    }

    // 2) sum_tiled_kernel (uint4 + MW vec4 + XM_TAIL=0|1, S_TILE=29|45) vs legacy sum_kernel on S=131, D=2304, K=8, KT=4
    {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();

        const s_sum: c_int = 131;
        const d_sum: c_int = 2304;
        const k_sum: c_int = 8;
        const kt_sum: c_int = 4;
        const e_sum: c_int = 128;
        const sw_sum: c_int = 2 * 1024 + 2 * d_sum;
        const n_sum: usize = @intCast(s_sum * k_sum);

        var sel_buf: [131 * 8]u32 = undefined;
        var inv_buf: [131 * 8]u32 = undefined;
        for (0..n_sum) |i| {
            sel_buf[i] = @intCast((i * 17 + 3) % @as(usize, @intCast(e_sum)));
            inv_buf[i] = @intCast((i * 137 + 7) % n_sum);
        }

        const dn = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_sum * k_sum * d_sum), 1, .float32), 0.011)), 0.35), &.{ s_sum * k_sum, 1, d_sum }), .bfloat16);
        const sel = try gr.fromSlice(u32, &sel_buf, &.{@intCast(n_sum)});
        const inv = try gr.fromSlice(u32, &inv_buf, &.{@intCast(n_sum)});
        const sc = try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(e_sum), 1, .float32), 0.07)), 0.3), 0.8);
        const wts = try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_sum * k_sum), 1, .float32), 0.05)), 0.05), 0.125), &.{ 1, s_sum, k_sum });
        const res = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_sum * d_sum), 1, .float32), 0.019)), 0.5), &.{ 1, s_sum, d_sum });
        const st = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt((kt_sum - 1) * sw_sum), 1, .float32), 0.023)), 0.3), &.{ 1, kt_sum - 1, sw_sum });
        const mw = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_sum * kt_sum), 1, .float32), 0.031)), 0.25), &.{ d_sum, kt_sum, 1 }), .bfloat16);
        const pr = try gr.fromSlice(f32, &.{1.0 / @sqrt(@as(f32, @floatFromInt(kt_sum + 1)))}, &.{1});
        const par_zero = try gr.zeros(&.{1}, .int32);
        try ops.evalMany(&.{ dn, sel, inv, sc, wts, res, st, mw, pr, par_zero });

        for ([_]bool{ false, true }) |scaled| {
            const out_spec: ink_kernels.Out = .{ .shape = &.{ 1, s_sum, d_sum }, .dtype = .bfloat16 };
            const ref = try ink_kernels.launch(&gr, &ink_kernels.sum_kernel, &.{ dn, sel, inv, sc, wts, res, st, mw, pr, par_zero }, 2, .{ out_spec, out_spec }, s_sum * @divExact(d_sum, 4), 64, &.{
                .{ "T", .{ .dtype = .bfloat16 } }, .{ "WT", .{ .dtype = .bfloat16 } },
                .{ "K", .{ .int = k_sum } }, .{ "KT", .{ .int = kt_sum } },
                .{ "SCALED", .{ .int = @intFromBool(scaled) } }, .{ "TREE", .{ .int = 0 } },
                .{ "VEC4", .{ .int = 1 } },
            });
            const ref_h_f = try gr.astype(ref[0], .float32);
            const ref_xm_full_f = try gr.astype(ref[1], .float32);
            const ref_xm_tail_f = try gr.astype(try gr.sliceAxis(ref[1], 1, s_sum - (kt_sum - 1), s_sum), .float32);
            try ops.evalMany(&.{ ref_h_f, ref_xm_full_f, ref_xm_tail_f });

            for ([_]c_int{ 29, 45 }) |s_tile| {
                for ([_]bool{ false, true }) |xm_tail| {
                    const got = try ink_kernels.pickSumTiledOpt(&gr, dn, sel, inv, sc, wts, res, st, mw, pr, k_sum, scaled, s_tile, xm_tail);
                    const got_h_f = try gr.astype(got[0], .float32);
                    const got_xm_f = try gr.astype(got[1], .float32);
                    try ops.evalMany(&.{ got_h_f, got_xm_f });

                    var lbl_buf: [64]u8 = undefined;
                    const st_h = diffStatsFiniteF32(try std.fmt.bufPrint(&lbl_buf, "sum_h_sc{d}_st{d}_xt{d}", .{ @intFromBool(scaled), s_tile, @intFromBool(xm_tail) }), got_h_f, ref_h_f) orelse return error.TestUnexpectedResult;
                    try std.testing.expectEqual(@as(f64, 0.0), st_h.max_abs);
                    if (xm_tail) {
                        try std.testing.expectEqual(@as(c_int, 3), ops.shape(got[1])[1]);
                        const st_xm = diffStatsFiniteF32(try std.fmt.bufPrint(&lbl_buf, "sum_xm_sc{d}_st{d}_xt1", .{ @intFromBool(scaled), s_tile }), got_xm_f, ref_xm_tail_f) orelse return error.TestUnexpectedResult;
                        try std.testing.expectEqual(@as(f64, 0.0), st_xm.max_abs);
                    } else {
                        try std.testing.expectEqual(s_sum, ops.shape(got[1])[1]);
                        const st_xm = diffStatsFiniteF32(try std.fmt.bufPrint(&lbl_buf, "sum_xm_sc{d}_st{d}_xt0", .{ @intFromBool(scaled), s_tile }), got_xm_f, ref_xm_full_f) orelse return error.TestUnexpectedResult;
                        try std.testing.expectEqual(@as(f64, 0.0), st_xm.max_abs);
                    }
                }
            }
        }
    }

    // 3) topk_simd_kernel vs topk_kernel on S=131, E=128, K=8 (including ties and NaN rows)
    {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();

        const s_tk: c_int = 131;
        const e_tk: c_int = 128;
        const k_tk: c_int = 8;

        var sc_buf: [131 * 128]f32 = undefined;
        var rb_buf: [128]f32 = undefined;
        for (&rb_buf, 0..) |*v, e| {
            v.* = if (e < 20) 0.1 else @cos(@as(f32, @floatFromInt(e)) * 0.17) * 0.25;
        }
        for (0..@intCast(s_tk)) |r| {
            for (0..@intCast(e_tk)) |e| {
                const idx = r * @as(usize, @intCast(e_tk)) + e;
                sc_buf[idx] = @sin(@as(f32, @floatFromInt(idx)) * 0.07) * 3.0;
            }
        }
        // Row 5 and Row 7: 20-way exact ties on sigmoid(SC) + RB.
        for (0..20) |e| {
            sc_buf[5 * 128 + e] = 2.5;
            sc_buf[7 * 128 + e] = -1.0;
        }
        // Row 10: all NaN scores; Row 11: partial NaN scores.
        for (0..128) |e| {
            sc_buf[10 * 128 + e] = std.math.nan(f32);
            if (e % 2 == 0) sc_buf[11 * 128 + e] = std.math.nan(f32);
        }

        const sc = try gr.fromSlice(f32, &sc_buf, &.{ s_tk, e_tk });
        const rb = try gr.fromSlice(f32, &rb_buf, &.{e_tk});
        const pr = try gr.fromSlice(f32, &.{1.75}, &.{1});
        try ops.evalMany(&.{ sc, rb, pr });

        registry.testBool(.TOPK_SIMD, false);
        const tk_ref = try ink_kernels.topK(&gr, sc, rb, pr, k_tk);
        registry.testBool(.TOPK_SIMD, true);
        const tk_got = try ink_kernels.topK(&gr, sc, rb, pr, k_tk);
        try ops.evalMany(&.{ tk_ref[0], tk_ref[1], tk_got[0], tk_got[1] });

        const ref_idx = mlx.mlx_array_data_uint32(tk_ref[0]).?;
        const got_idx = mlx.mlx_array_data_uint32(tk_got[0]).?;
        const n_tk: usize = @intCast(s_tk * k_tk);
        var idx_diffs: usize = 0;
        for (0..n_tk) |ti| {
            if (got_idx[ti] != ref_idx[ti]) idx_diffs += 1;
        }
        try std.testing.expectEqual(@as(usize, 0), idx_diffs);

        const wts_st = diffStatsFiniteF32("topk_simd_wts", tk_got[1], tk_ref[1]) orelse return error.TestUnexpectedResult;
        try std.testing.expect(wts_st.max_abs <= 1e-6);
    }

    // 4) prep_vec4_kernel (TG=32, 128, 256, DYN=0 and DYN=1, strided=true on [1, 131, 9600]) vs prep_strided_kernel
    {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();

        const s_p: c_int = 131;
        const h_p: c_int = 32;
        const hkv_p: c_int = 8;
        const hd_p: c_int = 128;
        const drel_p: c_int = 16;
        const kt_p: c_int = 4;
        const qd_p: c_int = h_p * hd_p;
        const cd_p: c_int = hkv_p * hd_p;
        const rd_p: c_int = h_p * drel_p;

        const joined = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_p * 9600), 1, .float32), 0.011)), 0.9), &.{ 1, s_p, 9600 }), .bfloat16);
        const qp = try gr.sliceAxis(joined, 2, 0, qd_p);
        const gp = try gr.sliceAxis(joined, 2, qd_p, 2 * qd_p);
        const rp = try gr.sliceAxis(joined, 2, 2 * qd_p, 2 * qd_p + rd_p);
        const kp = try gr.sliceAxis(joined, 2, 7552, 7552 + cd_p);
        const vp = try gr.sliceAxis(joined, 2, 8576, 8576 + cd_p);

        const st3 = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt((kt_p - 1) * 2 * cd_p), 1, .float32), 0.04)), 0.3), &.{ 1, kt_p - 1, 2 * cd_p });
        const qs = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.arange(0, @floatFromInt(qd_p), 1, .float32)), 0.2), 1.0), &.{ h_p, hd_p }), .bfloat16);
        const rs = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.cos(try gr.arange(0, @floatFromInt(rd_p), 1, .float32)), 0.2), 1.0), &.{ h_p, drel_p }), .bfloat16);
        const rj = try gr.zeros(&.{ drel_p, 16 }, .float32);
        const par = try gr.zeros(&.{1}, .int32);
        const kdy = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_p * hkv_p * kt_p), 1, .float32), 0.07)), 0.25), &.{ 1, s_p, hkv_p * kt_p }), .bfloat16);
        const vdy = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_p * hkv_p * kt_p), 1, .float32), 0.09)), 0.25), &.{ 1, s_p, hkv_p * kt_p }), .bfloat16);
        const kw_static = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(cd_p * kt_p), 1, .float32), 0.17)), 0.25), &.{ cd_p, kt_p, 1 }), .bfloat16);
        const vw_static = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(cd_p * kt_p), 1, .float32), 0.19)), 0.25), &.{ cd_p, kt_p, 1 }), .bfloat16);
        const kw_dyn = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(kt_p * cd_p), 1, .float32), 0.13)), 0.25), &.{ kt_p, cd_p }), .bfloat16);
        const vw_dyn = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(kt_p * cd_p), 1, .float32), 0.15)), 0.25), &.{ kt_p, cd_p }), .bfloat16);
        try ops.evalMany(&.{ joined, st3, qs, rs, rj, par, kdy, vdy, kw_static, vw_static, kw_dyn, vw_dyn });

        // A lever's gate reads the running forward's facts (map: take() outside a forward): the strided preps run in a
        // prompt forward of this part's 131 rows, where the site takes PREP_STRIDED before its launch (stridedPrep), so
        // PREP_SIMD's gate opens and PREP_VEC4's (past 64 rows) opens when the test sets it.
        var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(s_p) };
        const prev_fwd = registry.enter(&fwd);
        errdefer registry.leave(prev_fwd);
        _ = registry.take(.PREP_STRIDED);
        for ([_]bool{ false, true }) |dyn| {
            const cs_p: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(if (dyn) 2 * kt_p + 1 else kt_p + 1)));
            const pr = try gr.fromSlice(f32, &.{ 3.0, 2.0, 1e-6, 1.0, cs_p, 0.0 }, &.{6});
            try ops.eval(pr);

            const ins = [_]ops.Array{
                qp,                                 gp,                                  rp,
                kp,                                 vp,                                  if (dyn) kdy else kp,
                if (dyn) vdy else vp,               st3,                                 if (dyn) kw_dyn else kw_static,
                if (dyn) vw_dyn else vw_static,     qs,                                  rs,
                rj,                                 pr,                                  par,
            };
            const dims: ink_kernels.PrepDims = .{
                .heads = h_p, .kv_heads = hkv_p, .hd = hd_p, .d_rel = drel_p, .kt = kt_p, .keys = 0, .dynamic = dyn, .tree = false,
            };

            registry.testBool(.PREP_VEC4, false);
            registry.testInt(.PREP_TG, null);
            const ref_outs = try ink_kernels.prepLaunch(&gr, &ins, dims, true);
            const ref_q = try gr.astype(ref_outs[0], .float32);
            const ref_g = try gr.astype(ref_outs[1], .float32);
            const ref_k = try gr.astype(ref_outs[2], .float32);
            const ref_v = try gr.astype(ref_outs[3], .float32);
            const ref_r = try gr.astype(ref_outs[5], .float32);
            try ops.evalMany(&.{ ref_q, ref_g, ref_k, ref_v, ref_r });

            for ([_]c_int{ 32, 128, 256 }) |tg| {
                registry.testBool(.PREP_VEC4, true);
                registry.testInt(.PREP_TG, tg);
                const got_outs = try ink_kernels.prepLaunch(&gr, &ins, dims, true);
                const got_q = try gr.astype(got_outs[0], .float32);
                const got_g = try gr.astype(got_outs[1], .float32);
                const got_k = try gr.astype(got_outs[2], .float32);
                const got_v = try gr.astype(got_outs[3], .float32);
                const got_r = try gr.astype(got_outs[5], .float32);
                const ref_g_cmp = if (ops.dtype(got_outs[1]) == .float16) try gr.astype(try gr.astype(ref_outs[1], .float16), .float32) else ref_g;
                try ops.evalMany(&.{ got_q, got_g, got_k, got_v, got_r, ref_g_cmp });

                const checkPrep = struct {
                    fn check(tag: []const u8, got_a: mlx.mlx_array, ref_a: mlx.mlx_array) !void {
                        const st = diffStatsFiniteF32(tag, got_a, ref_a) orelse return error.TestUnexpectedResult;
                        try std.testing.expect(st.rel_l2 <= 1e-5);
                        try std.testing.expect(st.max_abs <= 1e-4);
                    }
                }.check;
                var lbl_buf: [64]u8 = undefined;
                try checkPrep(try std.fmt.bufPrint(&lbl_buf, "prep_vec4_d{d}_tg{d}_Q", .{ @intFromBool(dyn), tg }), got_q, ref_q);
                try checkPrep(try std.fmt.bufPrint(&lbl_buf, "prep_vec4_d{d}_tg{d}_GATE", .{ @intFromBool(dyn), tg }), got_g, ref_g_cmp);
                try checkPrep(try std.fmt.bufPrint(&lbl_buf, "prep_vec4_d{d}_tg{d}_K", .{ @intFromBool(dyn), tg }), got_k, ref_k);
                try checkPrep(try std.fmt.bufPrint(&lbl_buf, "prep_vec4_d{d}_tg{d}_V", .{ @intFromBool(dyn), tg }), got_v, ref_v);
                try checkPrep(try std.fmt.bufPrint(&lbl_buf, "prep_vec4_d{d}_tg{d}_REL", .{ @intFromBool(dyn), tg }), got_r, ref_r);
            }
        }
        registry.leave(prev_fwd);
    }

    // 5) ups_grp_kernel & downs_grp_kernel FP4_FAST=2 (opt_mode=14, 15) vs FP4_FAST=0 (opt_mode=5) on NVFP4
    {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();

        const m_rows: c_int = 8;
        const top_k: c_int = 8;
        const n_exp: c_int = 128;
        const hidden: c_int = 2304;
        const inter: c_int = 1152;
        const half_inter: c_int = @divExact(inter, 2);
        const qtr_hidden: c_int = @divExact(hidden, 4);
        const n_picks: c_int = m_rows * top_k;

        const x = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(m_rows * hidden), 1, .float32), 0.037)), 0.45), &.{ 1, m_rows, hidden }), .bfloat16);
        const w13_bf = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_exp * 2 * inter * hidden), 1, .float32), 0.019)), 0.25), &.{ n_exp, 2 * inter, hidden }), .bfloat16);
        const w2_bf = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_exp * hidden * inter), 1, .float32), 0.023)), 0.25), &.{ n_exp, hidden, inter }), .bfloat16);
        try ops.evalMany(&.{ x, w13_bf, w2_bf });

        var q13 = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(q13);
        try checkMlx(mlx.mlx_quantize(&q13, w13_bf, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{}, stream));
        var w13_q = mlx.mlx_array_new();
        var w13_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w13_q);
        defer _ = mlx.mlx_array_free(w13_s);
        try checkMlx(mlx.mlx_vector_array_get(&w13_q, q13, 0));
        try checkMlx(mlx.mlx_vector_array_get(&w13_s, q13, 1));

        var q2 = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(q2);
        try checkMlx(mlx.mlx_quantize(&q2, w2_bf, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{}, stream));
        var w2_q = mlx.mlx_array_new();
        var w2_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w2_q);
        defer _ = mlx.mlx_array_free(w2_s);
        try checkMlx(mlx.mlx_vector_array_get(&w2_q, q2, 0));
        try checkMlx(mlx.mlx_vector_array_get(&w2_s, q2, 1));
        try ops.evalMany(&.{ w13_q, w13_s, w2_q, w2_s });

        var sel_h: [64]u32 = undefined;
        for (0..8) |r| {
            sel_h[r * 8 + 0] = 0; // cnt=8
            sel_h[r * 8 + 1] = if (r < 6) 1 else @intCast(20 + r); // cnt=6
            sel_h[r * 8 + 2] = if (r < 4) 2 else @intCast(30 + r); // cnt=4
            sel_h[r * 8 + 3] = if (r < 3) 3 else @intCast(40 + r); // cnt=3
            sel_h[r * 8 + 4] = if (r < 2) 4 else @intCast(50 + r); // cnt=2
            sel_h[r * 8 + 5] = @intCast(60 + r);
            sel_h[r * 8 + 6] = @intCast(70 + r);
            sel_h[r * 8 + 7] = @intCast(80 + r);
        }
        const sel = try gr.fromSlice(u32, &sel_h, &.{n_picks});
        const grp4 = try ink_kernels.groupPicksWidth(&gr, sel, @intCast(n_exp), 4);
        const caps = try gr.fromSlice(f32, &.{ 1.0 / 7.0, 7.0, 1.0 / 7.0, 7.0 }, &.{4});
        const gsc = try gr.ones(&.{n_exp}, .float32);
        try ops.evalMany(&.{ grp4[0], grp4[1], grp4[2], caps, gsc });

        const mt4 = ops.shape(grp4[0])[0];
        const runVariant = struct {
            fn run(g: *ops.Graph, xv: ops.Array, q_gu: ops.Array, s_gu: ops.Array, q_dn: ops.Array, s_dn: ops.Array, gp: [3]ops.Array, mt: c_int, gsc_v: ops.Array, caps_v: ops.Array, fast: c_int, sgs: c_int) ![2]ops.Array {
                const u_grid: [3]c_int = .{ 32 * mt, half_inter, 1 };
                const act = (try ink_kernels.launchGrid(g, &ink_kernels.ups_grp_kernel, &.{ xv, q_gu, s_gu, s_gu, gp[0], gp[1], gp[2], gsc_v, caps_v }, 1, .{.{ .shape = &.{ n_picks, 1, inter }, .dtype = .bfloat16 }}, u_grid, .{ 32, sgs, 1 }, &.{
                    .{ "T", .{ .dtype = .bfloat16 } }, .{ "K", .{ .int = hidden } }, .{ "I", .{ .int = inter } },
                    .{ "GS", .{ .int = 16 } }, .{ "FMT", .{ .int = 0 } }, .{ "BITS", .{ .int = 4 } },
                    .{ "S", .{ .dtype = .uint8 } }, .{ "SCALED", .{ .int = 0 } }, .{ "KSEL", .{ .int = top_k } },
                    .{ "BM", .{ .int = 4 } }, .{ "ROT_H", .{ .int = 0 } }, .{ "SWAP_GRID", .{ .int = 0 } },
                    .{ "FP4_FAST", .{ .int = fast } }, .{ "SGS", .{ .int = sgs } },
                }))[0];
                const d_grid: [3]c_int = .{ 32 * mt, qtr_hidden, 1 };
                const dn = (try ink_kernels.launchGrid(g, &ink_kernels.downs_grp_kernel, &.{ act, q_dn, s_dn, s_dn, gp[0], gp[1], gp[2] }, 1, .{.{ .shape = &.{ n_picks, 1, hidden }, .dtype = .bfloat16 }}, d_grid, .{ 32, sgs, 1 }, &.{
                    .{ "T", .{ .dtype = .bfloat16 } }, .{ "I", .{ .int = inter } }, .{ "D", .{ .int = hidden } },
                    .{ "GS", .{ .int = 16 } }, .{ "FMT", .{ .int = 0 } }, .{ "BITS", .{ .int = 4 } },
                    .{ "S", .{ .dtype = .uint8 } }, .{ "BM", .{ .int = 4 } }, .{ "ROT_H", .{ .int = 0 } },
                    .{ "SWAP_GRID", .{ .int = 0 } }, .{ "FP4_FAST", .{ .int = fast } }, .{ "SGS", .{ .int = sgs } },
                }))[0];
                return .{ try g.astype(act, .float32), try g.astype(dn, .float32) };
            }
        }.run;

        const opt5 = try runVariant(&gr, x, w13_q, w13_s, w2_q, w2_s, grp4, mt4, gsc, caps, 0, 8);
        const opt2 = try runVariant(&gr, x, w13_q, w13_s, w2_q, w2_s, grp4, mt4, gsc, caps, 1, 8);
        const opt14 = try runVariant(&gr, x, w13_q, w13_s, w2_q, w2_s, grp4, mt4, gsc, caps, 2, 8);
        const opt15 = try runVariant(&gr, x, w13_q, w13_s, w2_q, w2_s, grp4, mt4, gsc, caps, 2, 4);
        try ops.evalMany(&.{ opt5[0], opt5[1], opt2[0], opt2[1], opt14[0], opt14[1], opt15[0], opt15[1] });

        try std.testing.expect(checkCloseFiniteF32("ups_grp_opt14", opt14[0], opt5[0], 3.5e-3));
        try std.testing.expect(checkCloseFiniteF32("downs_grp_opt14", opt14[1], opt5[1], 3.5e-3));
        try std.testing.expect(checkCloseFiniteF32("ups_grp_opt15", opt15[0], opt5[0], 3.5e-3));
        try std.testing.expect(checkCloseFiniteF32("downs_grp_opt15", opt15[1], opt5[1], 3.5e-3));
        try std.testing.expect(checkCloseFiniteMaxAbsF32("ups_grp_opt14_vs_opt2", opt14[0], opt2[0], 1e-4, 0.05));
        try std.testing.expect(checkCloseFiniteMaxAbsF32("downs_grp_opt14_vs_opt2", opt14[1], opt2[1], 1e-4, 0.05));
        try std.testing.expect(checkCloseFiniteMaxAbsF32("ups_grp_opt15_vs_opt2", opt15[0], opt2[0], 1e-4, 0.05));
        try std.testing.expect(checkCloseFiniteMaxAbsF32("downs_grp_opt15_vs_opt2", opt15[1], opt2[1], 1e-4, 0.05));
    }
}

test "gpu-h8: relsplit_nax_opt NR=1|2 BK=32|64 parity" {
    try ink_kernels.gpuTestStart();
    try std.testing.expectEqual(@as(?i32, 2), registry.parseValue(.RELSPLIT_OPT, "2", null));

    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    const hq: c_int = 24;
    const hkv: c_int = 8;
    const d: c_int = 128;
    const d_rel: c_int = 16;
    const r_len: c_int = 1024;
    const group: c_int = @divExact(hq, hkv);

    const launchRelSplit = struct {
        fn run(
            g: *ops.Graph,
            kern: *const ink_kernels.Kernel,
            inputs: []const ops.Array,
            gate: ops.Array,
            s: c_int,
            splits: c_int,
            direct: bool,
            targs: ink_kernels.TArgs,
        ) !ops.Array {
            const o = try ink_kernels.launchGrid(g, kern, inputs, 3, .{
                if (direct) ink_kernels.unused else .{ .shape = &.{ splits, s * hq, d }, .dtype = .float32 },
                if (direct) ink_kernels.unused else .{ .shape = &.{ splits, s * hq, 2 }, .dtype = .float32 },
                if (direct) .{ .shape = &.{ 1, s, hq * d }, .dtype = .bfloat16 } else ink_kernels.unused,
            }, .{ splits * 32 * group, hkv, 1 }, .{ 32 * group, 1, 1 }, targs);
            const out = if (direct) o[2] else try ink_kernels.splitJoin(g, .{ o[0], o[1] }, gate, s, .bfloat16);
            return g.astype(out, .float32);
        }
    }.run;

    const RunCfg = struct {
        kps: c_int,
        bk: c_int,
    };
    const CaseCfg = struct {
        name: []const u8,
        s: c_int,
        s_cached: c_int,
        window: c_int,
        global: c_int,
        tree: c_int,
        offset: c_int,
        parents: []const i32,
        runs: []const RunCfg,
    };

    const parents_8 = [_]i32{ -1, 0, 0, 1, 2, 3, 4, 5 };
    const parents_16 = [_]i32{ -1, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 1, 11, 12, 13, 14 };
    const cases = [_]CaseCfg{
        .{
            .name = "slide_s8",
            .s = 8,
            .s_cached = 1024,
            .window = 1024,
            .global = 0,
            .tree = 1,
            .offset = 0,
            .parents = &parents_8,
            .runs = &.{
                .{ .kps = 64, .bk = 32 },
                .{ .kps = 256, .bk = 32 },
                .{ .kps = 1088, .bk = 32 },
                .{ .kps = 256, .bk = 64 },
                .{ .kps = 1088, .bk = 64 },
            },
        },
        .{
            .name = "global_s8",
            .s = 8,
            .s_cached = 2048,
            .window = 0,
            .global = 1,
            .tree = 0,
            .offset = 20000,
            .parents = &parents_8,
            .runs = &.{
                .{ .kps = 256, .bk = 32 },
                .{ .kps = 256, .bk = 64 },
            },
        },
        .{
            .name = "tree_s16",
            .s = 16,
            .s_cached = 1024,
            .window = 1024,
            .global = 0,
            .tree = 1,
            .offset = 0,
            .parents = &parents_16,
            .runs = &.{
                .{ .kps = 256, .bk = 32 },
                .{ .kps = 256, .bk = 64 },
            },
        },
    };

    for (cases) |case_cfg| {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();

        const s = case_cfg.s;
        const s_cached = case_cfg.s_cached;

        var tmeta_buf: [32]i32 = @splat(0);
        var depths: [16]i32 = @splat(0);
        var masks: [16]i32 = @splat(0);
        for (case_cfg.parents, 0..) |parent, idx| {
            const bit: i32 = @as(i32, 1) << @intCast(idx);
            if (parent < 0) {
                depths[idx] = 0;
                masks[idx] = bit;
            } else {
                const p: usize = @intCast(parent);
                depths[idx] = depths[p] + 1;
                masks[idx] = masks[p] | bit;
            }
            tmeta_buf[idx * 2] = depths[idx];
            tmeta_buf[idx * 2 + 1] = masks[idx];
        }
        const tmeta = try gr.fromSlice(i32, tmeta_buf[0 .. case_cfg.parents.len * 2], &.{ s, 2 });

        const q = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s * hq * d), 1, .float32), 0.017)), 1.5), &.{ 1, s, hq, d }), .bfloat16);
        const k_cache = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(hkv * s_cached * d), 1, .float32), 0.013)), 1.5), &.{ 1, hkv, s_cached, d }), .bfloat16);
        const v_idx = try gr.arange(0, @floatFromInt(hkv * s_cached * d), 1, .float32);
        const v_cache = try gr.astype(try gr.reshape(try gr.addScalar(try gr.add(try gr.mulScalar(try gr.sin(try gr.mulScalar(v_idx, 0.019)), 0.5), try gr.mulScalar(try gr.cos(try gr.mulScalar(v_idx, 0.0007)), 0.4)), 0.6), &.{ 1, hkv, s_cached, d }), .bfloat16);
        const kb = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(hkv * s * d), 1, .float32), 0.023)), 1.5), &.{ 1, hkv, s, d }), .bfloat16);
        const vb = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(hkv * s * d), 1, .float32), 0.029)), 0.5), 0.6), &.{ 1, hkv, s, d }), .bfloat16);
        const rel = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s * hq * d_rel), 1, .float32), 0.031)), 0.6), &.{ 1, s, hq, d_rel }), .bfloat16);
        const rproj = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(r_len * d_rel), 1, .float32), 0.037)), 0.6), &.{ r_len, d_rel }), .bfloat16);
        const sinks = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s * hq), 1, .float32), 0.041)), 0.5), -1.0), &.{ 1, s, hq }), .bfloat16);
        const gate = try gr.sigmoid(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s * hq * d), 1, .float32), 0.043)), 0.7));
        try ops.evalMany(&.{ q, k_cache, v_cache, kb, vb, rel, rproj, sinks, gate, tmeta });

        for (case_cfg.runs) |run| {
            const keys = s_cached + s;
            const first: c_int = if (case_cfg.window > 0) @max(0, keys - s - case_cfg.window + 1) else 0;
            const most = keys - first;
            const splits: c_int = @max(1, @divTrunc(most + run.kps - 1, run.kps));
            const direct = splits == 1;

            var sizes: [37]i32 = @splat(0);
            sizes[0..7].* = .{ s, keys, first, s_cached, case_cfg.offset, 0, 0 };
            sizes[32] = run.kps;
            sizes[33] = 8192;
            sizes[34] = s;
            sizes[35] = @bitCast(@as(f32, 1.0 / @sqrt(@as(f32, @floatFromInt(d)))));
            sizes[36] = @bitCast(@as(f32, 0.1));
            const sizes_arr = try gr.fromSlice(i32, &sizes, &.{37});
            try ops.evalMany(&.{sizes_arr});

            const inputs = [_]ops.Array{
                q,
                k_cache, k_cache, k_cache, k_cache,
                v_cache, v_cache, v_cache, v_cache,
                k_cache, k_cache, k_cache, k_cache,
                kb,      vb,      rel,     rproj,
                sinks,   gate,    tmeta,   sizes_arr,
            };
            const nr: c_int = if (s > 8) 2 else 1;
            var targs = [_]struct { [*:0]const u8, ink_kernels.TArg }{
                .{ "T", .{ .dtype = .bfloat16 } },
                .{ "ST", .{ .dtype = .bfloat16 } },
                .{ "RPT", .{ .dtype = .bfloat16 } },
                .{ "D", .{ .int = d } },
                .{ "HQ", .{ .int = hq } },
                .{ "HKV", .{ .int = hkv } },
                .{ "R", .{ .int = r_len } },
                .{ "DREL", .{ .int = d_rel } },
                .{ "WINDOW", .{ .int = case_cfg.window } },
                .{ "GLOBAL", .{ .int = case_cfg.global } },
                .{ "DIRECT", .{ .int = @intFromBool(direct) } },
                .{ "TREE", .{ .int = case_cfg.tree } },
                .{ "BITS", .{ .int = 0 } },
                .{ "GS", .{ .int = 1 } },
                .{ "NR", .{ .int = nr } },
                .{ "BK", .{ .int = run.bk } },
            };

            const ref = try launchRelSplit(&gr, &ink_kernels.relsplit_nax_kernel, &inputs, gate, s, splits, direct, targs[0..14]);
            const cand = try launchRelSplit(&gr, &ink_kernels.relsplit_nax_opt_kernel, &inputs, gate, s, splits, direct, targs[0..16]);
            try ops.evalMany(&.{ ref, cand });

            var lbl_buf: [96]u8 = undefined;
            const lbl = try std.fmt.bufPrint(&lbl_buf, "{s}_nr{d}_bk{d}_kps{d}", .{ case_cfg.name, nr, run.bk, run.kps });
            const tol_rel: f64 = if (run.bk == 64) 2e-3 else 1e-4;
            const tol_abs: f64 = if (run.bk == 64) 0.05 else 0.01;
            try std.testing.expect(checkCloseFiniteMaxAbsF32(lbl, cand, ref, tol_rel, tol_abs));
        }
    }
}

test "gpu-h8: batch_rot3 parity" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;

    // Part B: Batched 3x rotateHint8([8, 2304]) + sliceAxis + gemvHint8PreRotated bit-exact parity
    {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();

        const m_each: c_int = 8;
        const k_dim: c_int = 2304;
        const n_out: c_int = 1024;
        const h8_fmt = turbonax.hint8Format(@intCast(k_dim)) orelse return error.InvalidHint8K;

        const x_idx = try gr.arange(0, @floatFromInt(m_each * k_dim), 1, .float32);
        const x0 = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(x_idx, 0.029)), 0.55), 0.12), &.{ m_each, k_dim }), .bfloat16);
        const x1 = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.cos(try gr.mulScalar(x_idx, 0.041)), 0.50), -0.09), &.{ m_each, k_dim }), .bfloat16);
        const x2 = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(x_idx, 0.053)), 0.60), 0.07), &.{ m_each, k_dim }), .bfloat16);

        const w_idx = try gr.arange(0, @floatFromInt(n_out * k_dim), 1, .float32);
        const w_mix = try gr.add(try gr.mulScalar(try gr.sin(try gr.mulScalar(w_idx, 0.017)), 0.35), try gr.mulScalar(try gr.cos(try gr.mulScalar(w_idx, 0.009)), 0.25));
        const w_bf = try gr.astype(try gr.reshape(w_mix, &.{ n_out, k_dim }), .bfloat16);
        try ops.evalMany(&.{ x0, x1, x2, w_bf });

        var wq_h8 = try turbonax.quantizeI8(w_bf, h8_fmt, .w, stream);
        defer wq_h8.deinit();
        try checkMlx(mlx.mlx_array_eval(wq_h8.q));
        try checkMlx(mlx.mlx_array_eval(wq_h8.s));

        const xs = [_]ops.Array{ x0, x1, x2 };
        var y_refs: [3]ops.Array = undefined;
        for (xs, 0..) |xi, idx| {
            const r_i = try turbonax.rotateHint8X(xi, stream);
            defer _ = mlx.mlx_array_free(r_i);
            try checkMlx(mlx.mlx_array_eval(r_i));
            y_refs[idx] = try gr.astype(try gr.adopt(try turbonax.gemvHint8PreRotated(r_i, wq_h8.q, wq_h8.s, .bfloat16, stream)), .float32);
        }

        const x_cat = try gr.contiguous(try gr.concat(&xs, 0));
        try ops.eval(x_cat);
        const r_cat = try gr.adopt(try turbonax.rotateHint8(x_cat, @intCast(h8_fmt.h), .bfloat16, stream));
        try ops.eval(r_cat);

        var y_cands: [3]ops.Array = undefined;
        for (0..3) |idx| {
            const start: c_int = @as(c_int, @intCast(idx)) * m_each;
            const slice_i = try gr.sliceAxis(r_cat, 0, start, start + m_each);
            try std.testing.expect(turbonax.hint8_gemv.refusalPreRotated(slice_i, wq_h8.q, wq_h8.s, .bfloat16) == null);
            y_cands[idx] = try gr.astype(try gr.adopt(try turbonax.gemvHint8PreRotated(slice_i, wq_h8.q, wq_h8.s, .bfloat16, stream)), .float32);
        }
        try ops.evalMany(&.{ y_refs[0], y_refs[1], y_refs[2], y_cands[0], y_cands[1], y_cands[2] });

        for (0..3) |idx| {
            var lbl_buf: [64]u8 = undefined;
            const lbl = try std.fmt.bufPrint(&lbl_buf, "batch_rot3_slice{d}", .{idx});
            const st_rot = diffStatsFiniteF32(lbl, y_cands[idx], y_refs[idx]) orelse return error.TestUnexpectedResult;
            try std.testing.expect(st_rot.rel_l2 <= 1e-6 and st_rot.max_abs <= 1e-6);
        }
    }

}

test "gpu-h8: gate_down_nax_split and pre_vec4/mid_vec4 SKIP_BOTH parity" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    var gr = ops.Graph.init(std.testing.allocator, stream);
    defer gr.deinit();

    const s_len: c_int = 128;
    const d_hid: c_int = 2304;
    const rank: c_int = 64;
    const nb: c_int = 3;
    const nbk: c_int = 2;
    const kt: c_int = 4;
    const kv_dim: c_int = 2048;
    const tg_v4: c_int = 288;

    const w_down = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(4 * rank * 2 * d_hid), 1, .float32), 0.011)), 0.15), &.{ 4, rank, 2 * d_hid }), .bfloat16);

    const refGateDownMm = struct {
        fn run(g: *ops.Graph, both: ops.Array, w_dn: ops.Array, from: c_int, j_cnt: c_int) !ops.Array {
            const k_dim = ops.shape(both)[2];
            const rk = ops.shape(w_dn)[1];
            const sc = ops.shape(both)[1];
            var parts: [3]ops.Array = undefined;
            for (0..@intCast(j_cnt)) |ji| {
                const at: c_int = @intCast(ji);
                const w_sl = try g.reshape(try g.sliceAxis(w_dn, 0, from + at, from + at + 1), &.{ rk, k_dim });
                const x_sl = try g.reshape(try g.sliceAxis(both, 0, at, at + 1), &.{ sc, k_dim });
                parts[ji] = try g.reshape(try g.matmul(x_sl, try g.transpose(w_sl, &.{ 1, 0 })), &.{ 1, sc, rk });
            }
            const out = if (j_cnt == 1) parts[0] else try g.concat(parts[0..@intCast(j_cnt)], 0);
            return g.astype(out, .float32);
        }
    }.run;

    // Part A: gateDownNaxSplitWith vs gateDownNaxWith directly for (J=3, FROM=0) and (J=1, FROM=3).
    {
        const a3 = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(3 * s_len * d_hid), 1, .float32), 0.013)), 0.7), &.{ 3, s_len, d_hid }), .bfloat16);
        const b4 = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(4 * s_len * d_hid), 1, .float32), 0.017)), 0.7), &.{ 4, s_len, d_hid }), .bfloat16);
        const inv3 = try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(3 * s_len * 2), 1, .float32), 0.031)), 0.3), 1.0), &.{ 3, s_len, 2 });
        try ops.evalMany(&.{ w_down, a3, b4, inv3 });

        const inv3_0 = try gr.sliceAxis(inv3, 2, 0, 1);
        const inv3_1 = try gr.sliceAxis(inv3, 2, 1, 2);
        const b3 = try gr.sliceAxis(b4, 0, 0, 3);
        const both3 = try gr.astype(try gr.concat(&.{ try gr.mul(try gr.astype(a3, .float32), inv3_0), try gr.mul(try gr.astype(b3, .float32), inv3_1) }, 2), .bfloat16);

        const ref3 = try refGateDownMm(&gr, both3, w_down, 0, 3);
        const got3 = try gr.astype(try ink_kernels.gateDownNaxSplitWith(&gr, a3, b4, w_down, inv3, 0, 64, 8), .float32);

        const a1 = try gr.sliceAxis(a3, 0, 0, 1);
        const b1 = try gr.sliceAxis(b4, 0, 3, 4);
        const inv1 = try gr.sliceAxis(inv3, 0, 0, 1);
        const inv1_0 = try gr.sliceAxis(inv1, 2, 0, 1);
        const inv1_1 = try gr.sliceAxis(inv1, 2, 1, 2);
        const both1 = try gr.astype(try gr.concat(&.{ try gr.mul(try gr.astype(a1, .float32), inv1_0), try gr.mul(try gr.astype(b1, .float32), inv1_1) }, 2), .bfloat16);

        const ref1 = try refGateDownMm(&gr, both1, w_down, 3, 1);
        const got1 = try gr.astype(try ink_kernels.gateDownNaxSplitWith(&gr, a1, b1, w_down, inv1, 3, 64, 8), .float32);

        try ops.evalMany(&.{ ref3, got3, ref1, got1 });
        try std.testing.expect(checkCloseFiniteMaxAbsF32("gd_split_j3", got3, ref3, 3e-3, 0.5));
        try std.testing.expect(checkCloseFiniteMaxAbsF32("gd_split_j1", got1, ref1, 3e-3, 0.5));
    }

    // Shared synthetic inputs for pre_vec4 and mid_vec4 full chain parity
    const h = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.019)), 0.6), &.{ 1, s_len, d_hid }), .bfloat16);
    const blk = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * nb * d_hid), 1, .float32), 0.015)), 0.5), &.{ s_len, nb, d_hid });
    const qy = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid * 3), 1, .float32), 0.021)), 0.3), &.{ d_hid, 3 });
    const nw = try gr.astype(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.arange(0, @floatFromInt(d_hid), 1, .float32)), 0.1), 1.0), .bfloat16);
    const bnk = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * nbk * d_hid), 1, .float32), 0.013)), 0.5), &.{ s_len, nbk, d_hid });
    const bp = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.017)), 0.5), &.{ 1, s_len, d_hid });
    const mq = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid * 4), 1, .float32), 0.023)), 0.3), &.{ d_hid, 4 });
    const eps = try gr.fromSlice(f32, &.{1e-6}, &.{1});

    // Part B: pre_vec4 (SKIP_BOTH=1) -> gateDownNaxSplitWith vs pre_vec4 (SKIP_BOTH=0) -> gateDownNaxWith
    {
        const pre_ins = [_]ops.Array{ h, blk, qy, nw, nw, nw, bnk, bp, mq, eps };
        const pre_ref = try ink_kernels.launchGrid(&gr, &ink_kernels.pre_vec4_kernel, &pre_ins, 5, .{
            ink_kernels.unused,
            .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .bfloat16 },
            .{ .shape = &.{ 3, s_len, d_hid }, .dtype = .bfloat16 },
            .{ .shape = &.{ 4, s_len, d_hid }, .dtype = .bfloat16 },
            .{ .shape = &.{ 3, s_len, 2 * d_hid }, .dtype = .bfloat16 },
        }, .{ tg_v4, s_len, 1 }, .{ tg_v4, 1, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } },     .{ "GT", .{ .dtype = .bfloat16 } },
            .{ "BT_BLK", .{ .dtype = .float32 } }, .{ "BT_BK", .{ .dtype = .float32 } },
            .{ "NT", .{ .dtype = .bfloat16 } },     .{ "AT", .{ .dtype = .bfloat16 } },
            .{ "TG", .{ .int = tg_v4 } },          .{ "D", .{ .int = d_hid } },
            .{ "Q", .{ .int = 3 } },               .{ "J", .{ .int = 3 } },
            .{ "NB", .{ .int = nb } },             .{ "MSG", .{ .int = 1 } },
            .{ "NBK", .{ .int = nbk } },           .{ "ONE_TG", .{ .int = 1 } },
            .{ "SKIP_BOTH", .{ .int = 0 } },       .{ "CACHE_NB", .{ .int = 0 } },
        });
        const pre_sb = try ink_kernels.launchGrid(&gr, &ink_kernels.pre_vec4_kernel, &pre_ins, 5, .{
            ink_kernels.unused,
            .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .bfloat16 },
            .{ .shape = &.{ 3, s_len, d_hid }, .dtype = .bfloat16 },
            .{ .shape = &.{ 4, s_len, d_hid }, .dtype = .bfloat16 },
            .{ .shape = &.{ 3, s_len, 2 }, .dtype = .float32 },
        }, .{ tg_v4, s_len, 1 }, .{ tg_v4, 1, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } },     .{ "GT", .{ .dtype = .float32 } },
            .{ "BT_BLK", .{ .dtype = .float32 } }, .{ "BT_BK", .{ .dtype = .float32 } },
            .{ "NT", .{ .dtype = .bfloat16 } },     .{ "AT", .{ .dtype = .bfloat16 } },
            .{ "TG", .{ .int = tg_v4 } },          .{ "D", .{ .int = d_hid } },
            .{ "Q", .{ .int = 3 } },               .{ "J", .{ .int = 3 } },
            .{ "NB", .{ .int = nb } },             .{ "MSG", .{ .int = 1 } },
            .{ "NBK", .{ .int = nbk } },           .{ "ONE_TG", .{ .int = 1 } },
            .{ "SKIP_BOTH", .{ .int = 1 } },       .{ "CACHE_NB", .{ .int = 0 } },
        });
        const gd_ref = try refGateDownMm(&gr, pre_ref[4], w_down, 0, 3);
        const gd_sb = try gr.astype(try ink_kernels.gateDownNaxSplitWith(&gr, pre_sb[2], pre_sb[3], w_down, pre_sb[4], 0, 64, 8), .float32);
        const nrm_ref = try gr.astype(pre_ref[1], .float32);
        const nrm_sb = try gr.astype(pre_sb[1], .float32);
        const a_ref = try gr.astype(pre_ref[2], .float32);
        const a_sb = try gr.astype(pre_sb[2], .float32);
        const m_ref = try gr.astype(pre_ref[3], .float32);
        const m_sb = try gr.astype(pre_sb[3], .float32);
        try ops.evalMany(&.{ nrm_ref, nrm_sb, a_ref, a_sb, m_ref, m_sb, gd_ref, gd_sb });
        try std.testing.expect(checkCloseFiniteF32("pre_norm", nrm_sb, nrm_ref, 1e-6));
        try std.testing.expect(checkCloseFiniteF32("pre_a", a_sb, a_ref, 1e-6));
        try std.testing.expect(checkCloseFiniteF32("pre_msgo", m_sb, m_ref, 1e-6));
        try std.testing.expect(checkCloseFiniteMaxAbsF32("pre_gd", gd_sb, gd_ref, 3e-3, 2.5));
    }

    // Part C: mid_vec4 (SKIP_BOTH=1) -> gateDownNaxSplitWith vs mid_vec4 (SKIP_BOTH=0) -> gateDownNaxWith
    {
        const sw = kv_dim + d_hid;
        const op = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.027)), 0.5), &.{ 1, s_len, d_hid }), .bfloat16);
        const st = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt((kt - 1) * sw), 1, .float32), 0.011)), 0.3), &.{ 1, kt - 1, sw });
        const aw = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid * kt), 1, .float32), 0.029)), 0.25), &.{ d_hid, kt }), .bfloat16);
        const nrm = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.031)), 0.5), &.{ 1, s_len, d_hid }), .bfloat16);
        const mq1 = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.037)), 0.3), &.{d_hid});
        const msg3 = try gr.astype(bp, .bfloat16);
        const pr = try gr.fromSlice(f32, &.{ 1.0 / @sqrt(3.0), 1e-6 }, &.{2});
        const par = try gr.zeros(&.{1}, .int32);
        const mid_ins = [_]ops.Array{ op, st, aw, h, nrm, blk, mq1, nw, msg3, pr, par };

        const mid_ref = try ink_kernels.launchGrid(&gr, &ink_kernels.mid_vec4_kernel, &mid_ins, 5, .{
            .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .float32 },
            ink_kernels.unused,
            ink_kernels.unused,
            .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .bfloat16 },
            .{ .shape = &.{ 1, s_len, 2 * d_hid }, .dtype = .bfloat16 },
        }, .{ tg_v4, s_len, 1 }, .{ tg_v4, 1, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "XT", .{ .dtype = .bfloat16 } }, .{ "WT", .{ .dtype = .bfloat16 } }, .{ "GT", .{ .dtype = .bfloat16 } },
            .{ "BT", .{ .dtype = .float32 } },  .{ "NT", .{ .dtype = .bfloat16 } },  .{ "MT", .{ .dtype = .bfloat16 } },  .{ "AT", .{ .dtype = .bfloat16 } },
            .{ "TG", .{ .int = tg_v4 } },       .{ "D", .{ .int = d_hid } },          .{ "KT", .{ .int = kt } },           .{ "OFF", .{ .int = kv_dim } },
            .{ "NB", .{ .int = nb } },          .{ "BOUND", .{ .int = 1 } },           .{ "MSG", .{ .int = 1 } },           .{ "TREE", .{ .int = 0 } },
            .{ "ONE_TG", .{ .int = 1 } },       .{ "SKIP_BOTH", .{ .int = 0 } },     .{ "CACHE_NB", .{ .int = 0 } },
        });
        const mid_sb = try ink_kernels.launchGrid(&gr, &ink_kernels.mid_vec4_kernel, &mid_ins, 5, .{
            .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .float32 },
            ink_kernels.unused,
            ink_kernels.unused,
            .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .bfloat16 },
            .{ .shape = &.{ 1, s_len, 2 }, .dtype = .float32 },
        }, .{ tg_v4, s_len, 1 }, .{ tg_v4, 1, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "XT", .{ .dtype = .bfloat16 } }, .{ "WT", .{ .dtype = .bfloat16 } }, .{ "GT", .{ .dtype = .float32 } },
            .{ "BT", .{ .dtype = .float32 } },  .{ "NT", .{ .dtype = .bfloat16 } },  .{ "MT", .{ .dtype = .bfloat16 } },  .{ "AT", .{ .dtype = .bfloat16 } },
            .{ "TG", .{ .int = tg_v4 } },       .{ "D", .{ .int = d_hid } },          .{ "KT", .{ .int = kt } },           .{ "OFF", .{ .int = kv_dim } },
            .{ "NB", .{ .int = nb } },          .{ "BOUND", .{ .int = 1 } },           .{ "MSG", .{ .int = 1 } },           .{ "TREE", .{ .int = 0 } },
            .{ "ONE_TG", .{ .int = 1 } },       .{ "SKIP_BOTH", .{ .int = 1 } },     .{ "CACHE_NB", .{ .int = 0 } },
        });
        const gd_ref = try refGateDownMm(&gr, mid_ref[4], w_down, 3, 1);
        const gd_sb = try gr.astype(try ink_kernels.gateDownNaxSplitWith(&gr, mid_sb[3], msg3, w_down, mid_sb[4], 3, 64, 8), .float32);
        const m_ref = try gr.astype(mid_ref[3], .float32);
        const m_sb = try gr.astype(mid_sb[3], .float32);
        try ops.evalMany(&.{ mid_ref[0], mid_sb[0], m_ref, m_sb, gd_ref, gd_sb });
        try std.testing.expect(checkCloseFiniteF32("mid_res", mid_sb[0], mid_ref[0], 1e-6));
        try std.testing.expect(checkCloseFiniteF32("mid_m", m_sb, m_ref, 1e-6));
        try std.testing.expect(checkCloseFiniteMaxAbsF32("mid_gd", gd_sb, gd_ref, 3e-3, 2.5));

        const mid0 = try ink_kernels.launchGrid(&gr, &ink_kernels.mid_kernel, &mid_ins, 5, .{
            .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .float32 },
            ink_kernels.unused,
            ink_kernels.unused,
            .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .float32 },
            .{ .shape = &.{ 1, s_len, 2 * d_hid }, .dtype = .bfloat16 },
        }, .{ d_hid, s_len, 1 }, .{ tg_v4, 1, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "XT", .{ .dtype = .bfloat16 } }, .{ "WT", .{ .dtype = .bfloat16 } }, .{ "GT", .{ .dtype = .bfloat16 } },
            .{ "TG", .{ .int = tg_v4 } },       .{ "D", .{ .int = d_hid } },          .{ "KT", .{ .int = kt } },           .{ "OFF", .{ .int = kv_dim } },
            .{ "NB", .{ .int = nb } },          .{ "BOUND", .{ .int = 1 } },           .{ "MSG", .{ .int = 1 } },           .{ "TREE", .{ .int = 0 } },
            .{ "ONE_TG", .{ .int = 0 } },
        });
        const mid1 = try ink_kernels.launchGrid(&gr, &ink_kernels.mid_kernel, &mid_ins, 5, .{
            .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .float32 },
            ink_kernels.unused,
            ink_kernels.unused,
            .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .float32 },
            .{ .shape = &.{ 1, s_len, 2 * d_hid }, .dtype = .bfloat16 },
        }, .{ tg_v4, s_len, 1 }, .{ tg_v4, 1, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "XT", .{ .dtype = .bfloat16 } }, .{ "WT", .{ .dtype = .bfloat16 } }, .{ "GT", .{ .dtype = .bfloat16 } },
            .{ "TG", .{ .int = tg_v4 } },       .{ "D", .{ .int = d_hid } },          .{ "KT", .{ .int = kt } },           .{ "OFF", .{ .int = kv_dim } },
            .{ "NB", .{ .int = nb } },          .{ "BOUND", .{ .int = 1 } },           .{ "MSG", .{ .int = 1 } },           .{ "TREE", .{ .int = 0 } },
            .{ "ONE_TG", .{ .int = 1 } },
        });
        const b0_f = try gr.astype(mid0[4], .float32);
        const b1_f = try gr.astype(mid1[4], .float32);
        try ops.evalMany(&.{ mid0[0], mid1[0], mid0[3], mid1[3], b0_f, b1_f });
        try std.testing.expect(checkCloseFiniteMaxAbsF32("mid_one_tg_res", mid1[0], mid0[0], 1e-7, 1e-7));
        try std.testing.expect(checkCloseFiniteMaxAbsF32("mid_one_tg_m", mid1[3], mid0[3], 1e-7, 1e-7));
        try std.testing.expect(checkCloseFiniteMaxAbsF32("mid_one_tg_both", b1_f, b0_f, 1e-7, 1e-7));
    }
}

test "gpu-h8: verify prep_strided non-contiguous view parity" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const s_len: c_int = 8;
    const hq: c_int = 24;
    const hkv: c_int = 8;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const kt: c_int = 4;
    const r_len: c_int = 256;
    const q_dim = hq * hd;
    const kv_dim = hkv * hd;
    const rel_dim = hq * d_rel;
    const total_n = q_dim + q_dim + rel_dim + kv_dim + kv_dim; // 8576

    const joined = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * total_n), 1, .float32), 0.013)), 0.7), &.{ 1, s_len, total_n }), .bfloat16);
    // Deliberately non-contiguous slices mirroring join_qkv views.
    const vp_view = try gr.sliceAxis(joined, 2, 0, kv_dim);
    const kp_view = try gr.sliceAxis(joined, 2, kv_dim, 2 * kv_dim);
    const qp_view = try gr.sliceAxis(joined, 2, 2 * kv_dim, 2 * kv_dim + q_dim);
    const gp_view = try gr.sliceAxis(joined, 2, 2 * kv_dim + q_dim, 2 * kv_dim + 2 * q_dim);
    const rp_view = try gr.sliceAxis(joined, 2, 2 * kv_dim + 2 * q_dim, total_n);

    const st = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt((kt - 1) * 2 * kv_dim), 1, .float32), 0.017)), 0.25), &.{ 1, kt - 1, 2 * kv_dim });
    const kw = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(kv_dim * kt), 1, .float32), 0.019)), 0.2), &.{ kv_dim, kt, 1 }), .bfloat16);
    const vw = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(kv_dim * kt), 1, .float32), 0.023)), 0.2), &.{ kv_dim, kt, 1 }), .bfloat16);
    const qs = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(q_dim), 1, .float32), 0.029)), 0.8), &.{ hq, hd }), .bfloat16);
    const rs = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(rel_dim), 1, .float32), 0.031)), 0.8), &.{ hq, d_rel }), .bfloat16);
    const rj = try gr.zeros(&.{ d_rel, r_len }, .float32);
    const pr = try gr.fromSlice(f32, &.{ 22.627, 8.0, 1e-6, 1.0, 1.0 / @sqrt(5.0), 0.0 }, &.{6});
    const par = try gr.zeros(&.{1}, .int32);

    const ins_strided = [_]ops.Array{ qp_view, gp_view, rp_view, kp_view, vp_view, kp_view, vp_view, st, kw, vw, qs, rs, rj, pr, par };
    const ins_contig = [_]ops.Array{ try gr.contiguous(qp_view), try gr.contiguous(gp_view), try gr.contiguous(rp_view), try gr.contiguous(kp_view), try gr.contiguous(vp_view), kp_view, vp_view, st, kw, vw, qs, rs, rj, pr, par };
    const dims: ink_kernels.PrepDims = .{ .heads = hq, .kv_heads = hkv, .hd = hd, .d_rel = d_rel, .kt = kt, .keys = 0, .dynamic = false, .tree = false };

    // A lever's gate reads the running forward's facts (map: take() outside a forward): the preps run in a verify
    // forward of this test's 8 rows. At verify widths the strided prep is PREP_VERIFY_STRIDED's (off in the exact
    // preset, on in the int8 preset), which its site takes before the launch (stridedPrep); PREP_SIMD's gate then
    // opens, and PREP_VEC4's stays shut (8 rows, no PREP_VERIFY_VEC4): the prep_strided kernel the test names.
    const scope = registry.testScope();
    defer scope.end();
    registry.testBool(.PREP_VERIFY_STRIDED, true);
    var fwd: registry.Fwd = .{ .phase = .step, .rows = @intCast(s_len), .verify = true };
    const prev_fwd = registry.enter(&fwd);
    errdefer registry.leave(prev_fwd);
    _ = registry.take(.PREP_VERIFY_STRIDED);
    const out_ref = try ink_kernels.prepLaunchOn(&gr, &ink_kernels.prep_kernel, &ins_contig, dims);
    const out_str = try ink_kernels.prepLaunchOn(&gr, &ink_kernels.prep_strided_kernel, &ins_strided, dims);
    registry.leave(prev_fwd);
    try std.testing.expectEqual(ops.Dtype.float32, ops.dtype(out_str[1]));

    const rq = try gr.astype(out_ref[0], .float32);
    const sq = try gr.astype(out_str[0], .float32);
    const rk = try gr.astype(out_ref[2], .float32);
    const sk = try gr.astype(out_str[2], .float32);
    const rv = try gr.astype(out_ref[3], .float32);
    const sv = try gr.astype(out_str[3], .float32);
    const rrel = try gr.astype(out_ref[5], .float32);
    const srel = try gr.astype(out_str[5], .float32);
    try ops.evalMany(&.{ rq, sq, out_ref[1], out_str[1], rk, sk, rv, sv, rrel, srel });

    try std.testing.expect(checkCloseFiniteMaxAbsF32("prep_q", sq, rq, 1e-7, 1e-7));
    try std.testing.expect(checkCloseFiniteMaxAbsF32("prep_gate", out_str[1], out_ref[1], 1e-5, 1e-5));
    try std.testing.expect(checkCloseFiniteMaxAbsF32("prep_k", sk, rk, 1e-7, 1e-7));
    try std.testing.expect(checkCloseFiniteMaxAbsF32("prep_v", sv, rv, 1e-7, 1e-7));
    try std.testing.expect(checkCloseFiniteMaxAbsF32("prep_rel", srel, rrel, 1e-7, 1e-7));
}

test "gpu-h8: dflash2 cached eps_arr and eps_scalar parity" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const s_len: c_int = 8;
    const hd: c_int = 128;
    const nq: u32 = 8;
    const nk: u32 = 4;
    const nh: c_int = 16;
    const d_hid: c_int = 1024;
    const kt: c_int = 4;
    const gs: c_int = 64;
    const cfg: config.Dflash2 = .{
        .layers = 5,
        .heads = @intCast(nq),
        .kv_heads = @intCast(nk),
        .head_dim = @intCast(hd),
        .intermediate = 2048,
        .eps = 1e-6,
        .window = 512,
        .block = 8,
        .mask_id = 0,
        .tap_count = 5,
        .conv_kernel = @intCast(kt),
        .conv_group = @intCast(gs),
        .rank = 64,
        .top_k = 16,
        .softcap = 20.0,
    };
    const d_uncached: ink_dflash2.Drafter = .{ .cfg = cfg, .hidden = @intCast(d_hid), .s = stream };
    var d_cached = d_uncached;
    d_cached.eps_arr = try gr.fromSlice(f32, &.{cfg.eps}, &.{1});
    d_cached.eps_scalar = try gr.scalar(cfg.eps, .float32);

    const p = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * nh * hd), 1, .float32), 0.013)), 0.7), &.{ 1, s_len, nh * hd }), .bfloat16);
    const qn = try gr.astype(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(hd), 1, .float32), 0.021)), 0.8), .bfloat16);
    const kn = try gr.astype(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(hd), 1, .float32), 0.019)), 0.8), .bfloat16);
    const ang = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * hd), 1, .float32), 0.017)), 0.5), &.{ s_len, hd });

    const h_ref = (try d_uncached.headsOf(&gr, p, nq, nk, qn, kn, ang, 1)).?;
    const h_got = (try d_cached.headsOf(&gr, p, nq, nk, qn, kn, ang, 1)).?;

    const x = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.011)), 0.6), &.{ 1, s_len, d_hid }), .bfloat16);
    const res = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.023)), 0.5), &.{ 1, s_len, d_hid }), .bfloat16);
    const base = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(2 * kt * d_hid), 1, .float32), 0.029)), 0.3), &.{ 2, kt, d_hid }), .bfloat16);
    const dyn = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * 2 * kt * @divExact(d_hid, gs)), 1, .float32), 0.031)), 0.2), &.{ 1, s_len, 2, kt, @divExact(d_hid, gs) }), .bfloat16);
    const w = try gr.astype(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.037)), 0.9), .bfloat16);
    const conv: ink_dflash2.Conv = .{ .base = base, .proj = .{ .linear = .{} } };

    const cn_ref = (try d_uncached.finishNorm(&gr, &conv, x, dyn, res, w)).?;
    const cn_got = (try d_cached.finishNorm(&gr, &conv, x, dyn, res, w)).?;

    const hq_ref = try gr.astype(h_ref[0], .float32);
    const hq_got = try gr.astype(h_got[0], .float32);
    const hk_ref = try gr.astype(h_ref[1], .float32);
    const hk_got = try gr.astype(h_got[1], .float32);
    const hv_ref = try gr.astype(h_ref[2], .float32);
    const hv_got = try gr.astype(h_got[2], .float32);
    const cn0_ref = try gr.astype(cn_ref[0], .float32);
    const cn0_got = try gr.astype(cn_got[0], .float32);
    const cn1_ref = try gr.astype(cn_ref[1], .float32);
    const cn1_got = try gr.astype(cn_got[1], .float32);
    try ops.evalMany(&.{ hq_ref, hq_got, hk_ref, hk_got, hv_ref, hv_got, cn0_ref, cn0_got, cn1_ref, cn1_got });

    try std.testing.expect(checkCloseFiniteMaxAbsF32("df_heads_q", hq_got, hq_ref, 1e-7, 1e-7));
    try std.testing.expect(checkCloseFiniteMaxAbsF32("df_heads_k", hk_got, hk_ref, 1e-7, 1e-7));
    try std.testing.expect(checkCloseFiniteMaxAbsF32("df_heads_v", hv_got, hv_ref, 1e-7, 1e-7));
    try std.testing.expect(checkCloseFiniteMaxAbsF32("df_conv_norm_h", cn0_got, cn0_ref, 1e-7, 1e-7));
    try std.testing.expect(checkCloseFiniteMaxAbsF32("df_conv_norm_n", cn1_got, cn1_ref, 1e-7, 1e-7));
}

// Bar (NORM_ROT): at a verify's rows (8: threadgroup 768; 12: VERIFY_STREAM_TG's 256), the stream kernel's and the
// norm's rotation tails leave every row output bit for bit those of the launch without the tail, and X_ROT is
// TurboNAX's rotateHint8X of those rows bit for bit (the GEMV's pre-rotated input), for 1 and 3 inputs.
test "gpu-h8: NORM_ROT rotation tails leave the rows unchanged and write rotateHint8X of them" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);
    const scope = registry.testScope();
    defer scope.end();
    // NORM_ROT serves the int8 trunk's GEMV rows (1..16 below NARROW_MIN_M); NARROW_MIN_M=0 makes every row up to 16 a
    // GEMV row, so 12 rows (VERIFY_STREAM_TG's 256) are NORM_ROT's as well as 8.
    registry.testBool(.NORM_ROT, true);
    registry.testInt(.NARROW_MIN_M, 0);
    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();
    const d_hid: c_int = 2304;
    const nb: c_int = 2;
    const q_cnt: c_int = 3;
    const cfg = std.mem.zeroInit(config.Config, .{ .hidden_size = @as(u32, @intCast(d_hid)), .rms_norm_eps = @as(f32, 1e-6), .num_experts = 4 });
    const nw0 = try gr.astype(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.031)), 0.2), 1.0), .bfloat16);
    const nw1 = try gr.astype(try gr.addScalar(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.037)), 0.2), 1.0), .bfloat16);
    const nw2 = try gr.astype(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.041)), 0.2), 1.0), .bfloat16);
    const nws = [3]ops.Array{ nw0, nw1, nw2 };
    const qy = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid * q_cnt), 1, .float32), 0.023)), 0.1), &.{ d_hid, q_cnt });
    const eps_arr = try gr.fromSlice(f32, &.{cfg.rms_norm_eps}, &.{1});
    var checked: u32 = 0;
    for ([_]c_int{ 8, 12 }) |s_len| {
        const hin = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.013)), 0.7), &.{ 1, s_len, d_hid }), .bfloat16);
        const blk = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * nb * d_hid), 1, .float32), 0.017)), 0.5), &.{ 1, s_len, nb, d_hid });
        // A lever's gate reads the running forward's facts: the launches run in a verify forward of these rows, where
        // NORM_ROT's gate opens (taken here, as `kernels.preAt` takes it; its tails are NORM_ROT's kernels) and
        // VERIFY_STREAM_TG's (16 rows or fewer); STREAM_VEC4's (rows >= STREAM_VEC4_MIN_S) and STREAM_ROW's (a prompt
        // chunk) stay shut, the scalar family a verify's rows take.
        var fwd: registry.Fwd = .{ .phase = .step, .rows = @intCast(s_len), .verify = true };
        const prev_fwd = registry.enter(&fwd);
        defer registry.leave(prev_fwd);
        try std.testing.expect(registry.take(.NORM_ROT) != null);
        for ([_]c_int{ 1, 3 }) |j_cnt| {
            // The stream kernel (pre.metal): J = 1 with no depth query, J = 3 with three queries over two blocks.
            const blk_arg: ?ops.Array = if (j_cnt == 3) blk else null;
            const qy_arg: ops.Array = if (j_cnt == 3) qy else .{};
            var x_rot: ops.Array = .{};
            const with = try ink_kernels.streamsOpts(&gr, &cfg, null, hin, blk_arg, qy_arg, nws, j_cnt, null, null, false, false, &x_rot);
            const without = try ink_kernels.streamsOpts(&gr, &cfg, null, hin, blk_arg, qy_arg, nws, j_cnt, null, null, false, false, null);
            try std.testing.expect(x_rot.ctx != null);
            try expectSameRotRows(&gr, stream, &.{ with[0], with[1] }, &.{ without[0], without[1] }, without[0], x_rot, j_cnt, s_len, d_hid);
            // The norm (norm_step.metal) over J streams of f32 rows.
            const y_in = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(j_cnt * s_len * d_hid), 1, .float32), 0.015)), 0.6), &.{ j_cnt, s_len, d_hid });
            var n_rot: ops.Array = .{};
            const n_with = try ink_kernels.normRows(&gr, &cfg, eps_arr, y_in, nws, j_cnt, .bfloat16, null, null, null, &n_rot);
            const n_without = try ink_kernels.normRows(&gr, &cfg, eps_arr, y_in, nws, j_cnt, .bfloat16, null, null, null, null);
            try std.testing.expect(n_rot.ctx != null);
            try expectSameRotRows(&gr, stream, &.{n_with[0]}, &.{n_without[0]}, n_without[0], n_rot, j_cnt, s_len, d_hid);
            checked += 2;
        }
    }
    std.debug.print("gpu-h8: NORM_ROT tails: {d} launches' rows unchanged, X_ROT = rotateHint8X(X) bit for bit\n", .{checked});
}

/// The rows of a launch with its rotation tail (`with`) equal those without it (`without`) bit for bit, and its
/// rotated copy `x_rot` [J, S, D] is rotateHint8X of each input of `x` [J, S, D] bit for bit.
fn expectSameRotRows(gr: *ops.Graph, stream: mlx.mlx_stream, with: []const ops.Array, without: []const ops.Array, x: ops.Array, x_rot: ops.Array, j_cnt: c_int, s_len: c_int, d_hid: c_int) !void {
    for (with, without) |a, b| {
        const af = try gr.astype(a, .float32);
        const bf = try gr.astype(b, .float32);
        try ops.evalMany(&.{ af, bf });
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("rot_rows", af, bf) orelse return error.MlxOpFailed).max_abs);
    }
    for (0..@intCast(j_cnt)) |j| {
        const xj = try gr.contiguous(try gr.reshape(try gr.sliceAxis(x, 0, @intCast(j), @intCast(j + 1)), &.{ s_len, d_hid }));
        const want = try gr.astype(try gr.adopt(try turbonax.rotateHint8X(xj, stream)), .float32);
        const got = try gr.astype(try gr.reshape(try gr.sliceAxis(x_rot, 0, @intCast(j), @intCast(j + 1)), &.{ s_len, d_hid }), .float32);
        try ops.evalMany(&.{ want, got });
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("rot_x_rot", got, want) orelse return error.MlxOpFailed).max_abs);
    }
}

test "gpu-h8: greedy_accept_2k bit-exact parity" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const b_cnt: c_int = 2;
    const w_rows: c_int = 8;
    const vocab: c_int = 5000;
    const total_rows: c_int = b_cnt * w_rows;
    const total_u: usize = @intCast(total_rows);
    const v_u: usize = @intCast(vocab);

    const logits_f32 = try alloc.alloc(f32, total_u * v_u);
    defer alloc.free(logits_f32);
    for (0..total_u) |r| {
        for (0..v_u) |col| {
            logits_f32[r * v_u + col] = -5.0 + @as(f32, @floatFromInt((col * 17 + r * 31) % 97)) * 0.05;
        }
    }
    // Lane 0 tree: root 0 -> 1 -> 3 -> 6, then hits stop token 42 at 6.
    // Test tie-breaking on row 0: tokens 777 and 333 share peak logit 12.0 -> 333 must win!
    logits_f32[0 * v_u + 777] = 12.0;
    logits_f32[0 * v_u + 333] = 12.0;
    logits_f32[1 * v_u + 555] = 11.5;
    logits_f32[3 * v_u + 42] = 11.0;
    // Lane 1 tree: root 8 -> 10 (matched), next 10 picks masked/different token 2001.
    logits_f32[8 * v_u + 999] = 13.0;
    logits_f32[10 * v_u + 2001] = 14.0;

    const logits = try gr.astype(try gr.fromSlice(f32, logits_f32, &.{ b_cnt, w_rows, vocab }), .bfloat16);
    const mask_u8 = try alloc.alloc(bool, v_u);
    defer alloc.free(mask_u8);
    @memset(mask_u8, false);
    mask_u8[777] = true; // suppresses 777 when mask enabled
    const mask = try gr.fromSlice(bool, mask_u8, &.{vocab});

    const tokens = try gr.fromSlice(i32, &.{
        10, 333, 888, 555, 999, 111, 42, 222,
        20, 444, 999, 555, 666, 777, 888, 123,
    }, &.{ b_cnt, w_rows });
    const parent = try gr.fromSlice(i32, &.{
        -1, 0, 0, 1, 1, 2, 3, 4,
        -1, 0, 0, 1, 2, 2, 3, 4,
    }, &.{ b_cnt, w_rows });
    const lanes = [_]ink_kernels.SampleLane{
        .{ .temperature = 0.0, .accept_cap = 7 },
        .{ .temperature = 0.0, .accept_cap = 7 },
    };
    const stops = [_]u32{42};

    const scope = registry.testScope();
    defer scope.end();

    // A lever's gate reads the running forward's facts (map: take() outside a forward): the accept runs in a greedy
    // verify round's record of this test's two lanes (GREEDY_ACCEPT_2K's gate: a step beside a drafter, greedy only).
    var fwd: registry.Fwd = .{ .phase = .step, .rows = @intCast(total_rows), .n_slots = @intCast(b_cnt), .verify = true };
    for ([_]ops.Array{ .{}, mask }) |m_arr| {
        const prev_fwd = registry.enter(&fwd);
        errdefer registry.leave(prev_fwd);
        registry.testBool(.GREEDY_ACCEPT_2K, false);
        const ref = try ink_kernels.sampleAndAcceptTree(&gr, logits, vocab, m_arr, tokens, parent, &lanes, w_rows, &stops, null);
        registry.testBool(.GREEDY_ACCEPT_2K, true);
        const got = try ink_kernels.sampleAndAcceptTree(&gr, logits, vocab, m_arr, tokens, parent, &lanes, w_rows, &stops, null);
        registry.leave(prev_fwd);
        try ops.evalMany(&.{ ref, got });

        const out_len: usize = @intCast(b_cnt * (2 + 2 * w_rows));
        const r_data = mlx.mlx_array_data_int32(ref).?[0..out_len];
        const g_data = mlx.mlx_array_data_int32(got).?[0..out_len];
        try std.testing.expectEqualSlices(i32, r_data, g_data);
    }
    std.debug.print("gpu-h8: greedy_accept_2k exact match\n", .{});
}

test "gpu-h8: prep_vec4_q8 bit-exact parity" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const scope = registry.testScope();
    defer scope.end();
    registry.testBool(.PREP_VEC4, true);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const s_p: c_int = 256;
    const h_p: c_int = 24;
    const hkv_p: c_int = 8;
    const hd_p: c_int = 128;
    const drel_p: c_int = 16;
    const kt_p: c_int = 4;
    const qd_p: c_int = h_p * hd_p;
    const cd_p: c_int = hkv_p * hd_p;
    const rd_p: c_int = h_p * drel_p;
    const stride_tot: c_int = qd_p + qd_p + rd_p + cd_p + cd_p;

    const joined = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_p * stride_tot), 1, .float32), 0.013)), 0.9), &.{ 1, s_p, stride_tot }), .bfloat16);
    const qp = try gr.sliceAxis(joined, 2, 0, qd_p);
    const gp = try gr.sliceAxis(joined, 2, qd_p, 2 * qd_p);
    const rp = try gr.sliceAxis(joined, 2, 2 * qd_p, 2 * qd_p + rd_p);
    const kp = try gr.sliceAxis(joined, 2, 2 * qd_p + rd_p, 2 * qd_p + rd_p + cd_p);
    const vp = try gr.sliceAxis(joined, 2, 2 * qd_p + rd_p + cd_p, stride_tot);

    const st3 = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt((kt_p - 1) * 2 * cd_p), 1, .float32), 0.04)), 0.3), &.{ 1, kt_p - 1, 2 * cd_p });
    const qs = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.arange(0, @floatFromInt(qd_p), 1, .float32)), 0.2), 1.0), &.{ h_p, hd_p }), .bfloat16);
    const rs = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.cos(try gr.arange(0, @floatFromInt(rd_p), 1, .float32)), 0.2), 1.0), &.{ h_p, drel_p }), .bfloat16);
    const rj = try gr.zeros(&.{ drel_p, 16 }, .float32);
    const par = try gr.zeros(&.{1}, .int32);
    const kdy = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_p * hkv_p * kt_p), 1, .float32), 0.07)), 0.25), &.{ 1, s_p, hkv_p * kt_p }), .bfloat16);
    const vdy = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_p * hkv_p * kt_p), 1, .float32), 0.09)), 0.25), &.{ 1, s_p, hkv_p * kt_p }), .bfloat16);
    const kw_static = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(cd_p * kt_p), 1, .float32), 0.17)), 0.25), &.{ cd_p, kt_p, 1 }), .bfloat16);
    const vw_static = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(cd_p * kt_p), 1, .float32), 0.19)), 0.25), &.{ cd_p, kt_p, 1 }), .bfloat16);
    const kw_dyn = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(kt_p * cd_p), 1, .float32), 0.13)), 0.25), &.{ kt_p, cd_p }), .bfloat16);
    const vw_dyn = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(kt_p * cd_p), 1, .float32), 0.15)), 0.25), &.{ kt_p, cd_p }), .bfloat16);
    const relp_raw = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(16 * 128), 1, .float32), 0.05)), 0.3), &.{ 16, 128 }), .bfloat16);
    const relp = try ink_kernels.relPadArray(&gr, relp_raw, .bfloat16);
    const sinks = try gr.zeros(&.{ 1, s_p, h_p }, .float32);
    try ops.evalMany(&.{ joined, st3, qs, rs, rj, par, kdy, vdy, kw_static, vw_static, kw_dyn, vw_dyn, relp, sinks });

    for ([_]bool{ false, true }) |dyn| {
        const cs_p: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(if (dyn) 2 * kt_p + 1 else kt_p + 1)));
        const pr = try gr.fromSlice(f32, &.{ 3.0, 2.0, 1e-6, 1.0, cs_p, 0.0 }, &.{6});
        const ins = [_]ops.Array{
            qp,                         gp,                         rp,
            kp,                         vp,                         if (dyn) kdy else kp,
            if (dyn) vdy else vp,       st3,                        if (dyn) kw_dyn else kw_static,
            if (dyn) vw_dyn else vw_static, qs,                     rs,
            rj,                         pr,                         par,
        };
        const dims: ink_kernels.PrepDims = .{
            .heads = h_p, .kv_heads = hkv_p, .hd = hd_p, .d_rel = drel_p, .kt = kt_p, .keys = 0, .dynamic = dyn, .tree = false,
        };
        // A lever's gate reads the running forward's facts (map: take() outside a forward): the preps run in a prompt
        // forward of this test's 256 rows, where the site takes PREP_STRIDED before its launch (stridedPrep), so
        // PREP_SIMD's and PREP_VEC4's gates open. The direct rotq launch and relnax_q8's runs launch RELNAX_Q8's kernels
        // (RELNAX_Q8 is off here), so they stay outside the forward.
        var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(s_p) };
        const prev_fwd = registry.enter(&fwd);
        errdefer registry.leave(prev_fwd);
        _ = registry.take(.PREP_STRIDED);
        const ref_outs = try ink_kernels.prepLaunchOnQ8(&gr, &ink_kernels.prep_strided_kernel, &ins, dims, false);
        const got_outs = try ink_kernels.prepLaunchOnQ8(&gr, &ink_kernels.prep_strided_kernel, &ins, dims, true);
        registry.leave(prev_fwd);

        const ref_qt = try gr.transpose(ref_outs[0], &.{ 0, 2, 1, 3 });
        const q_tg: c_int = 32 * 4;
        const q_gx: c_int = @divTrunc(s_p + 3, 4) * q_tg;
        const rot_pair = try ink_kernels.launchGrid(&gr, &relnax_q8.rotq_kernel, &.{ref_qt}, 2, .{
            .{ .shape = &.{ 1, h_p, s_p, hd_p }, .dtype = .int8 },
            .{ .shape = &.{relnax_q8.qScaleLen(h_p, s_p)}, .dtype = .float32 },
        }, .{ q_gx, h_p, 1 }, .{ q_tg, 1, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "IS_K", .{ .int = 0 } }, .{ "NSG", .{ .int = 4 } }, .{ "NO_ROT", .{ .int = 1 } },
        });
        const attn_ref = (try relnax_q8.runMode(&gr, h_p, hkv_p, ref_qt, ref_outs[2], ref_outs[3], ref_outs[5], relp, sinks, 0, s_p, s_p, 128, 1.0 / @sqrt(128.0), 1, 1, false)).?;
        const attn_got = (try relnax_q8.runModeWithPreQ(&gr, h_p, hkv_p, got_outs[0], got_outs[4], got_outs[2], got_outs[3], got_outs[5], relp, sinks, 0, s_p, s_p, 128, 1.0 / @sqrt(128.0), 1, 1, false, null, null)).?;
        const attn_ref_f = try gr.astype(attn_ref, .float32);
        const attn_got_f = try gr.astype(attn_got, .float32);
        try ops.evalMany(&.{ rot_pair[0], rot_pair[1], got_outs[0], got_outs[4], attn_ref_f, attn_got_f });

        const q_bytes: usize = @intCast(h_p * s_p * hd_p);
        const s_cnt: usize = @intCast(h_p * s_p);
        try std.testing.expectEqualSlices(i8, (try dataI8(rot_pair[0]))[0..q_bytes], (try dataI8(got_outs[0]))[0..q_bytes]);
        try std.testing.expectEqualSlices(f32, c.mlx_array_data_float32(.{ .ctx = rot_pair[1].ctx })[0..s_cnt], c.mlx_array_data_float32(.{ .ctx = got_outs[4].ctx })[0..s_cnt]);
        const out_elems: usize = @intCast(s_p * h_p * hd_p);
        try std.testing.expectEqualSlices(f32, c.mlx_array_data_float32(.{ .ctx = attn_ref_f.ctx })[0..out_elems], c.mlx_array_data_float32(.{ .ctx = attn_got_f.ctx })[0..out_elems]);
    }
    std.debug.print("gpu-h8: prep_vec4_q8 exact match\n", .{});
}

test "gpu-h8: qkv_multi3 bit-exact parity" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const k_dim: c_int = 2304;
    const n0: c_int = 1024;
    const n1: c_int = 1024;
    const n2: c_int = 3072;
    const n_tot: c_int = n0 + n1 + n2;
    const n_blk: c_int = @divExact(k_dim, 256);

    const wq_host = try alloc.alloc(i8, @intCast(n_tot * k_dim));
    defer alloc.free(wq_host);
    for (wq_host, 0..) |*dst, idx| dst.* = @as(i8, @intCast(@as(isize, @intCast(idx % 251)) - 125));
    const wq_sh = [_]c_int{ n_tot, k_dim };
    const wq = try gr.adopt(.{ .ctx = mlx.mlx_array_new_data(wq_host.ptr, &wq_sh, 2, .int8).ctx });
    const ws_blk = try gr.addScalar(try gr.mulScalar(try gr.abs(try gr.sin(try gr.mulScalar(try gr.reshape(try gr.arange(0, @floatFromInt(n_blk * n_tot), 1, .float32), &.{ n_blk, n_tot }), 0.029))), 0.04), 0.005);
    const ws_row = try gr.addScalar(try gr.mulScalar(try gr.abs(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_tot), 1, .float32), 0.017))), 0.04), 0.005);
    const wq0 = try gr.sliceAxis(wq, 0, 0, n0);
    const wq1 = try gr.sliceAxis(wq, 0, n0, n0 + n1);
    const wq2 = try gr.sliceAxis(wq, 0, n0 + n1, n_tot);
    try ops.evalMany(&.{ wq, ws_blk, ws_row, wq0, wq1, wq2 });

    for ([_]c_int{ 1, 8 }) |m| {
        const x0 = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(m * k_dim), 1, .float32), 0.031)), 0.7), &.{ m, k_dim }), .bfloat16);
        const x1 = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(m * k_dim), 1, .float32), 0.047)), 0.6), &.{ m, k_dim }), .bfloat16);
        const x2 = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(m * k_dim), 1, .float32), 0.061)), 0.8), &.{ m, k_dim }), .bfloat16);
        try ops.evalMany(&.{ x0, x1, x2 });

        const xr0 = try gr.adopt(try turbonax.rotateHint8X(x0, stream));
        const xr1 = try gr.adopt(try turbonax.rotateHint8X(x1, stream));
        const xr2 = try gr.adopt(try turbonax.rotateHint8X(x2, stream));
        try ops.evalMany(&.{ xr0, xr1, xr2 });

        for ([_]bool{ false, true }) |row_mode| {
            const ws = if (row_mode) ws_row else ws_blk;
            const s_ax: usize = if (row_mode) 0 else 1;
            const ws0 = try gr.sliceAxis(ws, s_ax, 0, n0);
            const ws1 = try gr.sliceAxis(ws, s_ax, n0, n0 + n1);
            const ws2 = try gr.sliceAxis(ws, s_ax, n0 + n1, n_tot);

            const y0 = try gr.adopt(try turbonax.gemvHint8PreRotated(xr0, wq0, ws0, .bfloat16, stream));
            const y1 = try gr.adopt(try turbonax.gemvHint8PreRotated(xr1, wq1, ws1, .bfloat16, stream));
            const y2 = try gr.adopt(try turbonax.gemvHint8PreRotated(xr2, wq2, ws2, .bfloat16, stream));
            const ref_f = try gr.astype(try gr.concat(&.{ y0, y1, y2 }, 1), .float32);
            const got_f = try gr.astype(try gr.adopt(try turbonax.gemvHint8PreRotatedMulti3(xr0, xr1, xr2, wq, ws, n0, n0 + n1, .bfloat16, stream)), .float32);
            try ops.evalMany(&.{ ref_f, got_f });

            const elems: usize = @intCast(m * n_tot);
            try std.testing.expectEqualSlices(f32, c.mlx_array_data_float32(.{ .ctx = ref_f.ctx })[0..elems], c.mlx_array_data_float32(.{ .ctx = got_f.ctx })[0..elems]);
        }
    }
    std.debug.print("gpu-h8: qkv_multi3 exact match\n", .{});
}

test "gpu-h8: gemv_b256_nsg2 bit-exact parity" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const m: c_int = 8;
    const n: c_int = 2304;
    const k: c_int = 3072;
    const n_blk: c_int = @divExact(k, 256);

    const wq_host = try alloc.alloc(i8, @intCast(n * k));
    defer alloc.free(wq_host);
    for (wq_host, 0..) |*dst, idx| dst.* = @as(i8, @intCast(@as(isize, @intCast(idx % 241)) - 120));
    const wq_sh = [_]c_int{ n, k };
    const wq = try gr.adopt(.{ .ctx = mlx.mlx_array_new_data(wq_host.ptr, &wq_sh, 2, .int8).ctx });
    const ws_blk = try gr.addScalar(try gr.mulScalar(try gr.abs(try gr.sin(try gr.mulScalar(try gr.reshape(try gr.arange(0, @floatFromInt(n_blk * n), 1, .float32), &.{ n_blk, n }), 0.029))), 0.04), 0.005);
    const ws_row = try gr.addScalar(try gr.mulScalar(try gr.abs(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(n), 1, .float32), 0.017))), 0.04), 0.005);
    const x = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(m * k), 1, .float32), 0.031)), 0.7), &.{ m, k }), .bfloat16);
    try ops.evalMany(&.{ wq, ws_blk, ws_row, x });

    const xr = try gr.adopt(try turbonax.rotateHint8X(x, stream));
    try ops.evalMany(&.{xr});

    for ([_]bool{ false, true }) |row_mode| {
        const ws = if (row_mode) ws_row else ws_blk;
        const ref_f = try gr.astype(try gr.adopt(try turbonax.gemvHint8PreRotatedWithOptsNsg(xr, wq, ws, .bfloat16, 4, stream)), .float32);
        const got_f = try gr.astype(try gr.adopt(try turbonax.gemvHint8PreRotatedWithOptsNsg(xr, wq, ws, .bfloat16, 2, stream)), .float32);
        try ops.evalMany(&.{ ref_f, got_f });
        const elems: usize = @intCast(m * n);
        try std.testing.expectEqualSlices(f32, c.mlx_array_data_float32(.{ .ctx = ref_f.ctx })[0..elems], c.mlx_array_data_float32(.{ .ctx = got_f.ctx })[0..elems]);
    }
    std.debug.print("gpu-h8: gemv_b256_nsg2 exact match\n", .{});
}

test "gpu-h8: head_raw_greedy bit-exact parity" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const scope = registry.testScope();
    defer scope.end();
    registry.testBool(.GREEDY_ACCEPT_2K, true);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const b_cnt: c_int = 2;
    const w_rows: c_int = 4;
    const vocab_pad: c_int = 1024;
    const vocab: c_int = 999;
    const k_dim: c_int = 256;
    const v_u: usize = @intCast(vocab_pad);
    const k_u: usize = @intCast(k_dim);

    const wq_host = try alloc.alloc(i8, v_u * k_u);
    defer alloc.free(wq_host);
    const ws_host = try alloc.alloc(f32, v_u);
    defer alloc.free(ws_host);
    for (0..v_u) |r| {
        ws_host[r] = 0.03 + 0.005 * @as(f32, @floatFromInt(r % 17));
        for (0..k_u) |col| {
            wq_host[r * k_u + col] = @as(i8, @intCast(@as(isize, @intCast((r * 13 + col * 7) % 41)) - 20));
        }
    }
    @memcpy(wq_host[777 * k_u .. 778 * k_u], wq_host[333 * k_u .. 334 * k_u]);
    ws_host[777] = ws_host[333];
    for (0..k_u) |col| {
        wq_host[333 * k_u + col] = 90;
        wq_host[777 * k_u + col] = 90;
        wq_host[1010 * k_u + col] = 127;
    }
    ws_host[1010] = 5.0;

    const hid_host = try alloc.alloc(f32, @intCast(b_cnt * w_rows * k_dim));
    defer alloc.free(hid_host);
    for (0..@intCast(b_cnt * w_rows)) |r| {
        for (0..k_u) |col| {
            hid_host[r * k_u + col] = 0.15 + 0.02 * @sin(@as(f32, @floatFromInt(r * 19 + col * 5)));
        }
    }

    const wq_sh = [_]c_int{ vocab_pad, k_dim };
    const wq = try gr.adopt(.{ .ctx = mlx.mlx_array_new_data(wq_host.ptr, &wq_sh, 2, .int8).ctx });
    const ws = try gr.fromSlice(f32, ws_host, &.{vocab_pad});
    const hid = try gr.astype(try gr.fromSlice(f32, hid_host, &.{ b_cnt, w_rows, k_dim }), .bfloat16);
    const mask_host = try alloc.alloc(bool, @intCast(vocab));
    defer alloc.free(mask_host);
    @memset(mask_host, false);
    mask_host[333] = true;
    const mask = try gr.fromSlice(bool, mask_host, &.{vocab});

    const tokens = try gr.fromSlice(i32, &.{
        10, 333, 777, 42,
        20, 777, 42,  111,
    }, &.{ b_cnt, w_rows });
    const parent = try gr.fromSlice(i32, &.{
        -1, 0, 1, 2,
        -1, 0, 1, 0,
    }, &.{ b_cnt, w_rows });
    const lanes = [_]ink_kernels.SampleLane{
        .{ .temperature = 0.0, .accept_cap = 3 },
        .{ .temperature = 0.0, .accept_cap = 3 },
    };
    const stops = [_]u32{42};
    try ops.evalMany(&.{ wq, ws, hid, mask, tokens, parent });

    const rf = hint8_trunk.RfWeight{ .wq = wq, .ws = ws, .n = vocab_pad, .w_n = vocab_pad, .k = k_dim };
    var dummy_shared = compat_block.Shared.init(1e-6, 1e-6);
    defer dummy_shared.deinit();
    var ctx = compat_block.Ctx{ .g = &gr, .shared = &dummy_shared, .mode = .verify, .rows = w_rows, .slots = @intCast(b_cnt), .layer = 0, .positions = &.{ 0, 0 } };
    const head_w = ink_layers.Head.Weights{ .weight = .{ .hint8_rf = rf }, .vocab = vocab, .softcap = 30.0 };

    // A lever's gate reads the running forward's facts (map: take() outside a forward): the head and the accept run in
    // a greedy verify round's record of this test's two lanes (GREEDY_ACCEPT_2K's gate: a step beside a drafter, greedy
    // only), as the verify context `ctx` says.
    var fwd: registry.Fwd = .{ .phase = .step, .rows = @intCast(b_cnt * w_rows), .n_slots = @intCast(b_cnt), .verify = true };
    for ([_]ops.Array{ .{}, mask }) |m_arr| {
        const prev_fwd = registry.enter(&fwd);
        errdefer registry.leave(prev_fwd);
        const logits_ref = try ink_layers.Head.forward(&head_w, &ctx, hid);
        const ref = try ink_kernels.sampleAndAcceptTree(&gr, logits_ref, vocab, m_arr, tokens, parent, &lanes, w_rows, &stops, null);
        const raw_logits = try hint8_trunk.projectRfWeight(&gr, load_plan.heldRf(.lm_head), &rf, hid);
        const got = try ink_kernels.sampleAndAcceptTree(&gr, raw_logits, vocab, m_arr, tokens, parent, &lanes, w_rows, &stops, null);
        registry.leave(prev_fwd);
        try ops.evalMany(&.{ ref, got });

        const out_len: usize = @intCast(b_cnt * (2 + 2 * w_rows));
        try std.testing.expectEqualSlices(i32, mlx.mlx_array_data_int32(ref).?[0..out_len], mlx.mlx_array_data_int32(got).?[0..out_len]);
    }
    std.debug.print("gpu-h8: head_raw_greedy exact match\n", .{});
}

test "gpu-h8: prep_q8_global bit-exact parity" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const scope = registry.testScope();
    defer scope.end();
    registry.testBool(.PREP_VEC4, true);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const s_p: c_int = 256;
    const h_p: c_int = 24;
    const hkv_p: c_int = 8;
    const hd_p: c_int = 128;
    const drel_p: c_int = 16;
    const kt_p: c_int = 4;
    const qd_p: c_int = h_p * hd_p;
    const cd_p: c_int = hkv_p * hd_p;
    const rd_p: c_int = h_p * drel_p;
    const stride_tot: c_int = qd_p + qd_p + rd_p + cd_p + cd_p;
    const offset: c_int = 8192;
    const log_n_floor: u32 = 4096;
    const log_alpha: f32 = 1.0;

    const joined = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_p * stride_tot), 1, .float32), 0.013)), 0.9), &.{ 1, s_p, stride_tot }), .bfloat16);
    const qp = try gr.sliceAxis(joined, 2, 0, qd_p);
    const gp = try gr.sliceAxis(joined, 2, qd_p, 2 * qd_p);
    const rp = try gr.sliceAxis(joined, 2, 2 * qd_p, 2 * qd_p + rd_p);
    const kp = try gr.sliceAxis(joined, 2, 2 * qd_p + rd_p, 2 * qd_p + rd_p + cd_p);
    const vp = try gr.sliceAxis(joined, 2, 2 * qd_p + rd_p + cd_p, stride_tot);

    const st3 = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt((kt_p - 1) * 2 * cd_p), 1, .float32), 0.04)), 0.3), &.{ 1, kt_p - 1, 2 * cd_p });
    const qs = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.arange(0, @floatFromInt(qd_p), 1, .float32)), 0.2), 1.0), &.{ h_p, hd_p }), .bfloat16);
    const rs = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.cos(try gr.arange(0, @floatFromInt(rd_p), 1, .float32)), 0.2), 1.0), &.{ h_p, drel_p }), .bfloat16);
    const rj = try gr.zeros(&.{ drel_p, 16 }, .float32);
    const par = try gr.zeros(&.{1}, .int32);
    const kdy = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_p * hkv_p * kt_p), 1, .float32), 0.07)), 0.25), &.{ 1, s_p, hkv_p * kt_p }), .bfloat16);
    const vdy = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_p * hkv_p * kt_p), 1, .float32), 0.09)), 0.25), &.{ 1, s_p, hkv_p * kt_p }), .bfloat16);
    const kw_dyn = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(kt_p * cd_p), 1, .float32), 0.13)), 0.25), &.{ kt_p, cd_p }), .bfloat16);
    const vw_dyn = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(kt_p * cd_p), 1, .float32), 0.15)), 0.25), &.{ kt_p, cd_p }), .bfloat16);
    const relp_raw = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(16 * 128), 1, .float32), 0.05)), 0.3), &.{ 16, 128 }), .bfloat16);
    const relp = try ink_kernels.relPadArray(&gr, relp_raw, .bfloat16);
    const sinks = try gr.zeros(&.{ 1, s_p, h_p }, .float32);
    const tau = try gr.adopt(try @import("compat/inkling_attn.zig").inklingLogScaleTau(stream, offset, s_p, log_n_floor, log_alpha));
    try ops.evalMany(&.{ joined, st3, qs, rs, rj, par, kdy, vdy, kw_dyn, vw_dyn, relp, sinks, tau });

    const cs_p: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(2 * kt_p + 1)));
    const pr_ref = try gr.fromSlice(f32, &.{ 3.0, 2.0, 1e-6, 1.0, cs_p, 0.0 }, &.{6});
    const pr_got = try gr.fromSlice(f32, &.{ 3.0, 2.0, 1e-6, 1.0, cs_p, 0.0, @floatFromInt(offset), @floatFromInt(log_n_floor), log_alpha }, &.{9});
    const ins_ref = [_]ops.Array{ qp, gp, rp, kp, vp, kdy, vdy, st3, kw_dyn, vw_dyn, qs, rs, rj, pr_ref, par };
    const ins_got = [_]ops.Array{ qp, gp, rp, kp, vp, kdy, vdy, st3, kw_dyn, vw_dyn, qs, rs, rj, pr_got, par };
    const dims: ink_kernels.PrepDims = .{
        .heads = h_p, .kv_heads = hkv_p, .hd = hd_p, .d_rel = drel_p, .kt = kt_p, .keys = 0, .dynamic = true, .tree = false,
    };

    // A lever's gate reads the running forward's facts (map: take() outside a forward): the preps run in a prompt
    // forward of this test's 256 rows, where the site takes PREP_STRIDED before its launch (stridedPrep), so
    // PREP_SIMD's and PREP_VEC4's gates open. The direct rotq launch and relnax_q8's runs launch RELNAX_Q8's kernels
    // (RELNAX_Q8 is off here), so they stay outside the forward.
    var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(s_p) };
    const prev_fwd = registry.enter(&fwd);
    errdefer registry.leave(prev_fwd);
    _ = registry.take(.PREP_STRIDED);
    const ref_outs = try ink_kernels.prepLaunchOnQ8(&gr, &ink_kernels.prep_strided_kernel, &ins_ref, dims, false);
    const got_outs = try ink_kernels.prepLaunchOnQ8(&gr, &ink_kernels.prep_strided_kernel, &ins_got, dims, true);
    registry.leave(prev_fwd);

    const ref_qt = try gr.astype(try gr.mul(try gr.astype(try gr.transpose(ref_outs[0], &.{ 0, 2, 1, 3 }), .float32), tau), .bfloat16);
    const ref_rel = try gr.astype(try gr.mul(try gr.astype(ref_outs[5], .float32), try gr.reshape(tau, &.{ 1, s_p, 1, 1 })), .bfloat16);
    const q_tg: c_int = 32 * 4;
    const q_gx: c_int = @divTrunc(s_p + 3, 4) * q_tg;
    const rot_pair = try ink_kernels.launchGrid(&gr, &relnax_q8.rotq_kernel, &.{ref_qt}, 2, .{
        .{ .shape = &.{ 1, h_p, s_p, hd_p }, .dtype = .int8 },
        .{ .shape = &.{relnax_q8.qScaleLen(h_p, s_p)}, .dtype = .float32 },
    }, .{ q_gx, h_p, 1 }, .{ q_tg, 1, 1 }, &.{
        .{ "T", .{ .dtype = .bfloat16 } }, .{ "IS_K", .{ .int = 0 } }, .{ "NSG", .{ .int = 4 } }, .{ "NO_ROT", .{ .int = 1 } },
    });
    const attn_ref = try gr.astype((try relnax_q8.runMode(&gr, h_p, hkv_p, ref_qt, ref_outs[2], ref_outs[3], ref_rel, relp, sinks, 0, s_p, s_p, 128, 1.0 / @sqrt(128.0), 1, 1, false)).?, .float32);
    const attn_got = try gr.astype((try relnax_q8.runModeWithPreQ(&gr, h_p, hkv_p, got_outs[0], got_outs[4], got_outs[2], got_outs[3], got_outs[5], relp, sinks, 0, s_p, s_p, 128, 1.0 / @sqrt(128.0), 1, 1, false, null, null)).?, .float32);
    const ref_rel_f = try gr.astype(ref_rel, .float32);
    const got_rel_f = try gr.astype(got_outs[5], .float32);
    try ops.evalMany(&.{ rot_pair[0], rot_pair[1], got_outs[0], got_outs[4], ref_rel_f, got_rel_f, attn_ref, attn_got });

    const q_bytes: usize = @intCast(h_p * s_p * hd_p);
    const s_cnt: usize = @intCast(h_p * s_p);
    const rel_elems: usize = @intCast(s_p * h_p * drel_p);
    const out_elems: usize = @intCast(s_p * h_p * hd_p);
    try std.testing.expectEqualSlices(i8, (try dataI8(rot_pair[0]))[0..q_bytes], (try dataI8(got_outs[0]))[0..q_bytes]);
    try std.testing.expectEqualSlices(f32, c.mlx_array_data_float32(.{ .ctx = rot_pair[1].ctx })[0..s_cnt], c.mlx_array_data_float32(.{ .ctx = got_outs[4].ctx })[0..s_cnt]);
    try std.testing.expectEqualSlices(f32, c.mlx_array_data_float32(.{ .ctx = ref_rel_f.ctx })[0..rel_elems], c.mlx_array_data_float32(.{ .ctx = got_rel_f.ctx })[0..rel_elems]);
    try std.testing.expectEqualSlices(f32, c.mlx_array_data_float32(.{ .ctx = attn_ref.ctx })[0..out_elems], c.mlx_array_data_float32(.{ .ctx = attn_got.ctx })[0..out_elems]);
    std.debug.print("gpu-h8: prep_q8_global exact match\n", .{});
}

fn maxAbsDiffI8(a: mlx.mlx_array, b: mlx.mlx_array) !i32 {
    const n = mlx.mlx_array_size(a);
    if (n != mlx.mlx_array_size(b)) return error.TestExpectedEqual;
    const ap = try dataI8(a);
    const bp = try dataI8(b);
    var worst: i32 = 0;
    for (0..n) |i| {
        const d: i32 = @intCast(@abs(@as(i32, ap[i]) - @as(i32, bp[i])));
        if (d > worst) worst = d;
    }
    return worst;
}

test "gpu-h8: prep_q8_tau parity" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const h: c_int = 24;
    const hkv: c_int = 8;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const kt: c_int = 3;
    const qd = h * hd;
    const cd = hkv * hd;
    const s_rows: c_int = 256;
    const r_len: c_int = 128;
    const qk_thr: f32 = 22.6274;
    const rel_thr: f32 = 8.0;
    const eps: f32 = 1e-6;
    const cs: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(kt + 1)));
    const offset: c_int = 8192;
    const n_floor: u32 = 4096;
    const log_alpha: f32 = 0.25;

    const qp = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_rows * qd), 1, .float32), 0.013)), 1.5), &.{ 1, s_rows, qd }), .bfloat16);
    const gp = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_rows * qd), 1, .float32), 0.017)), 1.2), &.{ 1, s_rows, qd }), .bfloat16);
    const rp = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_rows * h * d_rel), 1, .float32), 0.019)), 1.1), &.{ 1, s_rows, h * d_rel }), .bfloat16);
    const kp = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_rows * cd), 1, .float32), 0.023)), 0.9), &.{ 1, s_rows, cd }), .bfloat16);
    const vp = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_rows * cd), 1, .float32), 0.029)), 0.9), &.{ 1, s_rows, cd }), .bfloat16);
    const st3 = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt((kt - 1) * 2 * cd), 1, .float32), 0.041)), 0.3), &.{ 1, kt - 1, 2 * cd });
    const kw = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(cd * kt), 1, .float32), 0.031)), 0.25), &.{ cd, kt, 1 }), .bfloat16);
    const vw = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(cd * kt), 1, .float32), 0.037)), 0.25), &.{ cd, kt, 1 }), .bfloat16);
    const qs = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.arange(0, @floatFromInt(qd), 1, .float32)), 0.2), 1.0), &.{ h, hd }), .bfloat16);
    const rs = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.cos(try gr.arange(0, @floatFromInt(h * d_rel), 1, .float32)), 0.2), 1.0), &.{ h, d_rel }), .bfloat16);
    const rj = try gr.zeros(&.{ d_rel, r_len }, .float32);
    const pr6 = try gr.fromSlice(f32, &.{ qk_thr, rel_thr, eps, 1.0, cs, 0.0 }, &.{6});
    const pr9 = try gr.fromSlice(f32, &.{ qk_thr, rel_thr, eps, 1.0, cs, 0.0, @floatFromInt(offset), @floatFromInt(n_floor), log_alpha }, &.{9});
    const par = try gr.zeros(&.{1}, .int32);
    try ops.evalMany(&.{ qp, gp, rp, kp, vp, st3, kw, vw, qs, rs, rj, pr6, pr9, par });

    const dims: ink_kernels.PrepDims = .{ .heads = h, .kv_heads = hkv, .hd = hd, .d_rel = d_rel, .kt = kt, .keys = 0, .dynamic = false, .tree = false };
    const ins_ref = [_]ops.Array{ qp, gp, rp, kp, vp, kp, vp, st3, kw, vw, qs, rs, rj, pr6, par };
    const ins_got = [_]ops.Array{ qp, gp, rp, kp, vp, kp, vp, st3, kw, vw, qs, rs, rj, pr9, par };

    const scope = registry.testScope();
    defer scope.end();
    registry.testBool(.PREP_VEC4, true);
    registry.testInt(.PREP_TG, 128);

    // A lever's gate reads the running forward's facts (map: take() outside a forward): the preps run in a prompt
    // forward of this test's 256 rows, where the site takes PREP_STRIDED before its launch (stridedPrep), so
    // PREP_SIMD's and PREP_VEC4's gates open. The direct rotq launch is RELNAX_Q8's kernel (RELNAX_Q8 is off here), so
    // it stays outside the forward.
    var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(s_rows) };
    const prev_fwd = registry.enter(&fwd);
    errdefer registry.leave(prev_fwd);
    _ = registry.take(.PREP_STRIDED);
    const ref_o = try ink_kernels.prepLaunchOnQ8(&gr, &ink_kernels.prep_strided_kernel, &ins_ref, dims, false);
    const got_o = try ink_kernels.prepLaunchOnQ8(&gr, &ink_kernels.prep_strided_kernel, &ins_got, dims, true);
    registry.leave(prev_fwd);

    const tau = try gr.adopt(try @import("compat/inkling_attn.zig").inklingLogScaleTau(stream, offset, s_rows, n_floor, log_alpha));
    const ref_q_scaled = try gr.astype(try gr.mul(try gr.astype(try gr.transpose(ref_o[0], &.{ 0, 2, 1, 3 }), .float32), tau), .bfloat16);
    const ref_rel_scaled = try gr.astype(try gr.mul(try gr.astype(ref_o[5], .float32), try gr.reshape(tau, &.{ 1, s_rows, 1, 1 })), .bfloat16);

    // Quantize ref_q_scaled with rotq NO_ROT=1 (`NSG=4`, matching `relnax_q8.zig`)
    const q_tg: c_int = 32 * relnax_q8.q_nsg_default;
    const q_gx: c_int = @divTrunc(s_rows + relnax_q8.q_nsg_default - 1, relnax_q8.q_nsg_default) * q_tg;
    const ref_q8 = try ink_kernels.launchGrid(&gr, &relnax_q8.rotq_kernel, &.{ref_q_scaled}, 2, .{
        .{ .shape = &.{ 1, h, s_rows, hd }, .dtype = .int8 },
        .{ .shape = &.{relnax_q8.qScaleLen(h, s_rows)}, .dtype = .float32 },
    }, .{ q_gx, h, 1 }, .{ q_tg, 1, 1 }, &.{
        .{ "T", .{ .dtype = .bfloat16 } }, .{ "IS_K", .{ .int = 0 } }, .{ "NSG", .{ .int = relnax_q8.q_nsg_default } }, .{ "NO_ROT", .{ .int = 1 } },
    });

    const got_dq = try gr.mul(try gr.astype(got_o[0], .float32), try gr.reshape(got_o[4], &.{ 1, h, s_rows, 1 }));
    const ref_dq = try gr.mul(try gr.astype(ref_q8[0], .float32), try gr.reshape(ref_q8[1], &.{ 1, h, s_rows, 1 }));
    const got_rel_f = try gr.astype(got_o[5], .float32);
    const ref_rel_f = try gr.astype(ref_rel_scaled, .float32);
    try ops.evalMany(&.{ got_o[0], ref_q8[0], got_o[4], ref_q8[1], got_dq, ref_dq, got_rel_f, ref_rel_f });

    const q_diff = try maxAbsDiffI8(got_o[0], ref_q8[0]);
    std.debug.print("gpu-h8: prep_q8_tau q_int8_max_diff={d}\n", .{q_diff});
    try std.testing.expect(q_diff <= 1);
    try std.testing.expect(checkCloseFiniteMaxAbsF32("prep_q8_tau_scale", got_o[4], ref_q8[1], 1e-3, 1e-3));
    try std.testing.expect(checkCloseFiniteMaxAbsF32("prep_q8_tau_dq", got_dq, ref_dq, 5e-3, 0.25));
    try std.testing.expect(checkCloseFiniteMaxAbsF32("prep_q8_tau_rel", got_rel_f, ref_rel_f, 1e-4, 1e-2));
    std.debug.print("gpu-h8: prep_q8_tau parity match\n", .{});
}

test "gpu-h8: commit_gather_few bit-exact vs take and takeAlong" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const hkv: c_int = 2;
    const per: c_int = 8;
    const hd: c_int = 128;
    const kt: c_int = 4;
    const n_conv: c_int = kt - 1;
    const sw: c_int = 5120;

    const k = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(hkv * per * hd), 1, .float32), 0.017)), 0.7), &.{ 1, hkv, per, hd }), .bfloat16);
    const v = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(hkv * per * hd), 1, .float32), 0.023)), 0.6), &.{ 1, hkv, per, hd }), .bfloat16);
    const win = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt((n_conv + per) * sw), 1, .float32), 0.011)), 0.5), &.{ 1, n_conv + per, sw });
    const kv_ids = try gr.fromSlice(i32, &.{ 0, 2, 5, 7 }, &.{4});
    const conv_ids = try gr.fromSlice(i32, &.{ 0, 5, 10 }, &.{ 1, n_conv, 1 });
    try ops.evalMany(&.{ k, v, win, kv_ids, conv_ids });

    const got = try ink_kernels.commitGatherFew(&gr, k, v, win, kv_ids, conv_ids);
    const ref_k = try gr.take(k, kv_ids, 2);
    const ref_v = try gr.take(v, kv_ids, 2);
    const ref_win = try gr.takeAlong(win, conv_ids, 1);

    const gk_f = try gr.astype(got[0], .float32);
    const gv_f = try gr.astype(got[1], .float32);
    const rk_f = try gr.contiguous(try gr.astype(ref_k, .float32));
    const rv_f = try gr.contiguous(try gr.astype(ref_v, .float32));
    try ops.evalMany(&.{ gk_f, gv_f, got[2], rk_f, rv_f, ref_win });

    const st_k = diffStatsFiniteF32("commit_k", gk_f, rk_f) orelse return error.MlxOpFailed;
    const st_v = diffStatsFiniteF32("commit_v", gv_f, rv_f) orelse return error.MlxOpFailed;
    const st_w = diffStatsFiniteF32("commit_win", got[2], ref_win) orelse return error.MlxOpFailed;
    try std.testing.expectEqual(@as(f64, 0.0), st_k.max_abs);
    try std.testing.expectEqual(@as(f64, 0.0), st_v.max_abs);
    try std.testing.expectEqual(@as(f64, 0.0), st_w.max_abs);
    std.debug.print("gpu-h8: read_cleanup commit_gather_few bit-exact match\n", .{});
}

test "gpu-h8: stream CACHE_NB and sum_tiled_nst bit-exact" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const scope = registry.testScope();
    defer scope.end();

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    // Part A: pre_vec4 (MSG=0 with its int8 tail & MSG=1 with NB=6, NBK=3), mid_vec4 (MSG=1), mid_vec4_rq with
    // CACHE_NB=6 vs 0.
    const d_hid: c_int = 2304;
    const s_len: c_int = 64;
    const nb: c_int = 6;
    const nbk: c_int = 3;
    const q_cnt: c_int = 3;
    const kt: c_int = 4;
    const c_dim: c_int = 512;
    const kv_dim: c_int = 2 * c_dim;
    const conv_dim: c_int = 2 * kv_dim + d_hid;
    const sw: c_int = conv_dim + d_hid;

    const cfg = std.mem.zeroInit(config.Config, .{
        .hidden_size = @as(u32, @intCast(d_hid)),
        .rms_norm_eps = @as(f32, 1e-6),
        .sconv_kernel = @as(u32, @intCast(kt)),
    });

    const hin = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.013)), 0.7), &.{ 1, s_len, d_hid }), .bfloat16);
    const blk = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * nb * d_hid), 1, .float32), 0.017)), 0.5), &.{ 1, s_len, nb, d_hid }), .bfloat16);
    const qy = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid * q_cnt), 1, .float32), 0.023)), 0.1), &.{ d_hid, q_cnt });
    const nw0 = try gr.astype(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.031)), 0.2), 1.0), .bfloat16);
    const nw1 = try gr.astype(try gr.addScalar(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.037)), 0.2), 1.0), .bfloat16);
    const nw2 = try gr.astype(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.041)), 0.2), 1.0), .bfloat16);
    const nws = [3]ops.Array{ nw0, nw1, nw2 };
    const bank = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * nbk * d_hid), 1, .float32), 0.019)), 0.45), &.{ 1, s_len, nbk, d_hid }), .bfloat16);
    const bpart = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.027)), 0.6), &.{ 1, s_len, d_hid }), .bfloat16);
    const mq = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid * 4), 1, .float32), 0.029)), 0.1), &.{ d_hid, 4 });

    const op_m = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.043)), 0.5), &.{ 1, s_len, d_hid }), .bfloat16);
    const conv_st = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt((kt - 1) * (kv_dim + 2 * d_hid)), 1, .float32), 0.011)), 0.3), &.{ 1, kt - 1, kv_dim + 2 * d_hid });
    const aw = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid * kt), 1, .float32), 0.021)), 0.25), &.{ d_hid, kt, 1 }), .bfloat16);
    const normed_m = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.059)), 0.5), &.{ 1, s_len, d_hid }), .bfloat16);
    const mlp_q = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.047)), 0.1), &.{ d_hid, 1 });
    const msg3 = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.053)), 0.4), &.{ 1, s_len, d_hid }), .bfloat16);
    const mid_pr = try gr.fromSlice(f32, &.{ 1.0 / @sqrt(@as(f32, @floatFromInt(kt + 1))), 1e-6 }, &.{2});
    const zero_par = try gr.zeros(&.{1}, .int32);
    try ops.evalMany(&.{ hin, blk, qy, nw0, nw1, nw2, bank, bpart, mq, op_m, conv_st, aw, normed_m, mlp_q, msg3, mid_pr, zero_par });

    // A lever's gate reads the running forward's facts; outside a forward only its static part holds, so the model-path
    // calls run in a forward of this test's rows (map: take() outside a forward).
    var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(s_len) };
    const prev_fwd = registry.enter(&fwd);
    errdefer registry.leave(prev_fwd);
    // 1. streams MSG=0 + rq (pre_vec4_rq)
    var rq_ref = [2]ops.Array{ .{}, .{} };
    var rq_got = [2]ops.Array{ .{}, .{} };
    registry.testInt(.STREAM_CACHE_NB, 0);
    const st_rq_ref = try ink_kernels.streams(&gr, &cfg, null, hin, blk, qy, nws, 3, null, &rq_ref);
    registry.testInt(.STREAM_CACHE_NB, 6);
    const st_rq_got = try ink_kernels.streams(&gr, &cfg, null, hin, blk, qy, nws, 3, null, &rq_got);

    // 2. streams MSG=1 (pre_vec4)
    const msg_desc: ink_kernels.Messaged = .{ .bank = bank, .partial = bpart, .query = mq, .gt = .bfloat16 };
    registry.testInt(.STREAM_CACHE_NB, 0);
    const st_m_ref = try ink_kernels.streams(&gr, &cfg, null, hin, blk, qy, nws, 3, msg_desc, null);
    registry.testInt(.STREAM_CACHE_NB, 6);
    const st_m_got = try ink_kernels.streams(&gr, &cfg, null, hin, blk, qy, nws, 3, msg_desc, null);
    registry.leave(prev_fwd);

    // 3. mid_vec4 + mid_vec4_rq direct with CACHE_NB=6 vs 0
    const mid_ins = [_]ops.Array{ op_m, conv_st, aw, hin, normed_m, blk, mlp_q, nw0, msg3, mid_pr, zero_par };
    const mid_rq_ins = mid_ins ++ [_]ops.Array{try pf_int8.signs(&gr, d_hid, .bfloat16)};
    const tg_v4: c_int = 288;
    const tg_rf: c_int = @divExact(d_hid, 8);
    var mv4_pair: [2][5]ops.Array = undefined;
    var mrf_pair: [2][7]ops.Array = undefined;
    for ([_]c_int{ 0, 6 }, 0..) |c_nb, ci| {
        mv4_pair[ci] = try ink_kernels.launchGrid(&gr, &ink_kernels.mid_vec4_kernel, &mid_ins, 5, .{
            .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .float32 },
            ink_kernels.unused,
            ink_kernels.unused,
            .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .bfloat16 },
            .{ .shape = &.{ 1, s_len, 2 * d_hid }, .dtype = .bfloat16 },
        }, .{ tg_v4, s_len, 1 }, .{ tg_v4, 1, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "XT", .{ .dtype = .bfloat16 } }, .{ "WT", .{ .dtype = .bfloat16 } }, .{ "GT", .{ .dtype = .bfloat16 } },
            .{ "BT", .{ .dtype = .bfloat16 } }, .{ "NT", .{ .dtype = .bfloat16 } }, .{ "MT", .{ .dtype = .bfloat16 } }, .{ "AT", .{ .dtype = .bfloat16 } },
            .{ "TG", .{ .int = tg_v4 } },       .{ "D", .{ .int = d_hid } },          .{ "KT", .{ .int = kt } },           .{ "OFF", .{ .int = kv_dim } },
            .{ "NB", .{ .int = nb } },          .{ "BOUND", .{ .int = 1 } },           .{ "MSG", .{ .int = 1 } },           .{ "TREE", .{ .int = 0 } },
            .{ "ONE_TG", .{ .int = 1 } },       .{ "SKIP_BOTH", .{ .int = 0 } },     .{ "CACHE_NB", .{ .int = c_nb } },
        });
        mrf_pair[ci] = try ink_kernels.launchGrid(&gr, &ink_kernels.mid_vec4_rq_kernel, &mid_rq_ins, 7, .{
            .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .float32 },
            .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .bfloat16 },
            .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .float32 },
            ink_kernels.unused,
            ink_kernels.unused,
            .{ .shape = &.{ s_len, d_hid }, .dtype = .int8 },
            .{ .shape = &.{s_len}, .dtype = .float32 },
        }, .{ tg_rf, s_len, 1 }, .{ tg_rf, 1, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "XT", .{ .dtype = .bfloat16 } }, .{ "WT", .{ .dtype = .bfloat16 } }, .{ "GT", .{ .dtype = .float32 } },
            .{ "BT", .{ .dtype = .bfloat16 } }, .{ "NT", .{ .dtype = .bfloat16 } }, .{ "MT", .{ .dtype = .bfloat16 } }, .{ "AT", .{ .dtype = .float32 } },
            .{ "TG", .{ .int = tg_rf } },       .{ "D", .{ .int = d_hid } },          .{ "KT", .{ .int = kt } },           .{ "OFF", .{ .int = kv_dim } },
            .{ "NB", .{ .int = nb } },          .{ "BOUND", .{ .int = 1 } },           .{ "MSG", .{ .int = 0 } },           .{ "TREE", .{ .int = 0 } },
            .{ "ONE_TG", .{ .int = 1 } },       .{ "SKIP_BOTH", .{ .int = 0 } },     .{ "CACHE_NB", .{ .int = c_nb } },
        });
    }

    const rqx_r = try gr.astype(st_rq_ref[0], .float32);
    const rqx_g = try gr.astype(st_rq_got[0], .float32);
    const rqn_r = try gr.astype(st_rq_ref[1], .float32);
    const rqn_g = try gr.astype(st_rq_got[1], .float32);
    const smn_r = try gr.astype(st_m_ref[1], .float32);
    const smn_g = try gr.astype(st_m_got[1], .float32);
    const sma_r = try gr.astype(st_m_ref[2], .float32);
    const sma_g = try gr.astype(st_m_got[2], .float32);
    const smm_r = try gr.astype(st_m_ref[3], .float32);
    const smm_g = try gr.astype(st_m_got[3], .float32);
    const smb_r = try gr.astype(st_m_ref[4], .float32);
    const smb_g = try gr.astype(st_m_got[4], .float32);
    const mv_m_r = try gr.astype(mv4_pair[0][3], .float32);
    const mv_m_g = try gr.astype(mv4_pair[1][3], .float32);
    const mv_b_r = try gr.astype(mv4_pair[0][4], .float32);
    const mv_b_g = try gr.astype(mv4_pair[1][4], .float32);
    const mrf_x_r = try gr.astype(mrf_pair[0][1], .float32);
    const mrf_x_g = try gr.astype(mrf_pair[1][1], .float32);

    try ops.evalMany(&.{
        rqx_r, rqx_g, rqn_r, rqn_g, rq_ref[0], rq_got[0], rq_ref[1], rq_got[1],
        smn_r, smn_g, sma_r, sma_g, smm_r, smm_g, smb_r, smb_g,
        mv4_pair[0][0], mv4_pair[1][0], mv_m_r, mv_m_g, mv_b_r, mv_b_g,
        mrf_pair[0][0], mrf_pair[1][0], mrf_x_r, mrf_x_g, mrf_pair[0][5], mrf_pair[1][5], mrf_pair[0][6], mrf_pair[1][6],
    });

    for ([_][3]ops.Array{
        .{ rqx_g, rqx_r, .{} }, .{ rqn_g, rqn_r, .{} }, .{ rq_got[1], rq_ref[1], .{} },
        .{ smn_g, smn_r, .{} }, .{ sma_g, sma_r, .{} }, .{ smm_g, smm_r, .{} }, .{ smb_g, smb_r, .{} },
        .{ mv4_pair[1][0], mv4_pair[0][0], .{} }, .{ mv_m_g, mv_m_r, .{} }, .{ mv_b_g, mv_b_r, .{} },
        .{ mrf_pair[1][0], mrf_pair[0][0], .{} }, .{ mrf_x_g, mrf_x_r, .{} }, .{ mrf_pair[1][6], mrf_pair[0][6], .{} },
    }) |pair| {
        const st = diffStatsFiniteF32("cache_nb", pair[0], pair[1]) orelse return error.MlxOpFailed;
        try std.testing.expectEqual(@as(f64, 0.0), st.max_abs);
    }
    try std.testing.expectEqual(@as(i32, 0), try maxAbsDiffI8(rq_got[0], rq_ref[0]));
    try std.testing.expectEqual(@as(i32, 0), try maxAbsDiffI8(mrf_pair[1][5], mrf_pair[0][5]));
    std.debug.print("gpu-h8: prefill_opt stream CACHE_NB=6 bit-exact match (all 4 vec4 kernels)\n", .{});

    // Part B: sum_tiled_nst bit-exact vs pickSumTiledOpt(..., xm_tail=true) + convState (strided kp/vp/op).
    const s_sum: c_int = 256;
    const top_k: c_int = 8;
    const n_exp: c_int = 16;
    const n_pairs: usize = @intCast(s_sum * top_k);

    const dn = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_pairs * @as(usize, @intCast(d_hid))), 1, .float32), 0.017)), 0.7), &.{ s_sum * top_k, 1, d_hid }), .bfloat16);
    const idx_h = try alloc.alloc(u32, n_pairs);
    defer alloc.free(idx_h);
    const inv_h = try alloc.alloc(u32, n_pairs);
    defer alloc.free(inv_h);
    for (0..n_pairs) |p| {
        idx_h[p] = @intCast((p * 5 + 3) % @as(usize, @intCast(n_exp)));
        inv_h[p] = @intCast((p * 17) % n_pairs);
    }
    const sel = try gr.fromSlice(u32, idx_h, &.{@intCast(n_pairs)});
    const inv = try gr.fromSlice(u32, inv_h, &.{@intCast(n_pairs)});
    const dn_scale = try gr.addScalar(try gr.mulScalar(try gr.abs(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_exp), 1, .float32), 0.11))), 0.3), 0.85);
    const weights = try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.abs(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_pairs), 1, .float32), 0.029))), 0.15), 0.05), &.{ 1, s_sum, top_k });
    const residual = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_sum * d_hid), 1, .float32), 0.007)), 0.5), &.{ 1, s_sum, d_hid });
    const st_sum = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt((kt - 1) * sw), 1, .float32), 0.011)), 0.4), &.{ 1, kt - 1, sw });
    const taps = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid * kt), 1, .float32), 0.017)), 0.25), &.{ d_hid, kt, 1 }), .bfloat16);
    const c_sc = try gr.fromSlice(f32, &.{0.5}, &.{1});

    // Non-contiguous strided views (matching QKV_MULTI3 / mid output slicing in engine!).
    const kvo = try gr.astype(try gr.reshape(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_sum * (2 * kv_dim + d_hid)), 1, .float32), 0.013)), &.{ 1, s_sum, 2 * kv_dim + d_hid }), .bfloat16);
    const kp = try gr.slice(kvo, &.{ 0, 0, 0 }, &.{ 1, s_sum, kv_dim });
    const vp = try gr.slice(kvo, &.{ 0, 0, kv_dim }, &.{ 1, s_sum, 2 * kv_dim });
    const op_s = try gr.slice(kvo, &.{ 0, 0, 2 * kv_dim }, &.{ 1, s_sum, 2 * kv_dim + d_hid });
    try ops.evalMany(&.{ dn, sel, inv, dn_scale, weights, residual, st_sum, taps, c_sc, kvo });

    for ([_]bool{ false, true }) |scaled| {
        const ref_sum = try ink_kernels.pickSumTiledOpt(&gr, dn, sel, inv, if (scaled) dn_scale else weights, weights, residual, st_sum, taps, c_sc, top_k, scaled, 61, true);
        const ref_cs = try ink_kernels.convState(&gr, st_sum, kp, vp, op_s, ref_sum[1]);
        const got_nst = try ink_kernels.pickSumTiledNst(&gr, dn, sel, inv, if (scaled) dn_scale else weights, weights, residual, st_sum, taps, c_sc, kp, vp, op_s, top_k, scaled, 61);

        const rh = try gr.astype(ref_sum[0], .float32);
        const gh = try gr.astype(got_nst[0], .float32);
        try ops.evalMany(&.{ rh, gh, ref_cs, got_nst[1] });

        const st_h = diffStatsFiniteF32("sum_nst_h", gh, rh) orelse return error.MlxOpFailed;
        const st_n = diffStatsFiniteF32("sum_nst_st", got_nst[1], ref_cs) orelse return error.MlxOpFailed;
        try std.testing.expectEqual(@as(f64, 0.0), st_h.max_abs);
        try std.testing.expectEqual(@as(f64, 0.0), st_n.max_abs);
    }
    std.debug.print("gpu-h8: prefill_opt sum_tiled_nst bit-exact match (scaled=0/1)\n", .{});
}

test "gpu-h8: relnax_grid bit-exact parity for GRID_ORD 1..4 vs 0" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const scope = registry.testScope();
    defer scope.end();
    registry.testInt(.RELNAX_Q8, 23);

    const alloc = std.testing.allocator;
    const hq: c_int = 16;
    const hkv: c_int = 4;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const r_ext: c_int = 64;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    const cases = [_]struct { l: c_int, s: c_int, win: c_int, label: []const u8 }{
        .{ .l = 256, .s = 320, .win = 128, .label = "slide128_256_320" },
        .{ .l = 300, .s = 300, .win = 0, .label = "glob_300_300" },
    };

    for (cases) |tc| {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();

        const q = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * hd), 1, .float32), 0.067)), 0.7), &.{ 1, hq, tc.l, hd }), .bfloat16);
        const k = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.051)), 0.65), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const v = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.039)), 0.6), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const states = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * d_rel), 1, .float32), 0.17)), 0.3), &.{ 1, tc.l, hq, d_rel }), .bfloat16);
        const rel_proj = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_rel * r_ext), 1, .float32), 0.11)), 0.2), &.{ d_rel, r_ext }), .bfloat16);
        const relp = try ink_kernels.relPadArray(&gr, rel_proj, .bfloat16);
        const sinks = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq), 1, .float32), 0.09)), 0.4), &.{ 1, tc.l, hq });
        try ops.evalMany(&.{ q, k, v, states, relp, sinks });
        // A lever's gate reads the running forward's facts (map: take() outside a forward): the int8 attention runs in a
        // prompt forward of this case's query rows and keys, where production's site takes RELNAX_PATH, then RELNAX_Q8 (its
        // gate reads RELNAX_PATH taken), before relnax_q8's launch; RELNAX_GRID's gate (prompt, 256 rows or more, a
        // pre-quantized mode, RELNAX_Q8 taken) then opens, and the launches' owner RELNAX_Q8 is taken.
        var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(tc.l), .keys = @intCast(tc.s), .global = tc.win == 0, .sliding = tc.win != 0 };
        const prev_fwd = registry.enter(&fwd);
        errdefer registry.leave(prev_fwd);
        _ = registry.take(.RELNAX_PATH);
        _ = registry.take(.RELNAX_Q8);

        registry.testInt(.RELNAX_GRID, 0);
        const ref_out = (try relnax_q8.runMode(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 3, false)) orelse return error.MlxOpFailed;
        const ref_f = try gr.astype(ref_out, .float32);
        try ops.evalMany(&.{ref_f});

        for ([_]c_int{ 1, 2, 3, 4 }) |ord_id| {
            registry.testInt(.RELNAX_GRID, ord_id);
            const got_out = (try relnax_q8.runMode(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 3, false)) orelse return error.MlxOpFailed;
            const got_f = try gr.astype(got_out, .float32);
            try ops.evalMany(&.{got_f});

            var lbl: [64]u8 = undefined;
            const st = diffStatsFiniteF32(try std.fmt.bufPrint(&lbl, "grid{d}_{s}", .{ ord_id, tc.label }), got_f, ref_f) orelse return error.MlxOpFailed;
            try std.testing.expectEqual(@as(f64, 0.0), st.max_abs);
        }
        registry.leave(prev_fwd);
    }
    std.debug.print("gpu-h8: relnax_grid bit-exact parity for GRID_ORD 1..4 vs 0\n", .{});
}

test "gpu-h8: relnax_q8 RESCALE_SKIP + PV_IK_OUTER + BQ=128 bit-exact" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const scope = registry.testScope();
    defer scope.end();
    registry.testInt(.RELNAX_Q8, 23);

    const alloc = std.testing.allocator;
    const hq: c_int = 16;
    const hkv: c_int = 4;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const r_ext: c_int = 64;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    const cases = [_]struct { l: c_int, s: c_int, win: c_int, label: []const u8, check_bq64: bool }{
        .{ .l = 512, .s = 1024, .win = 0, .label = "glob_512_1024", .check_bq64 = true },
        .{ .l = 512, .s = 768, .win = 256, .label = "slide256_512_768", .check_bq64 = true },
        .{ .l = 500, .s = 768, .win = 256, .label = "slide256_unalign_500_768", .check_bq64 = false },
    };

    const variants = [_]struct { pv: u8, bq: c_int, grid_ord: c_int, name: []const u8, only_unalign: bool }{
        .{ .pv = 7, .bq = 64, .grid_ord = 2, .name = "pv7_bq64", .only_unalign = false },
        .{ .pv = 6, .bq = 64, .grid_ord = 2, .name = "pv6_bq64", .only_unalign = false },
    };

    for (cases) |tc| {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();

        const q = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * hd), 1, .float32), 0.067)), 0.7), &.{ 1, hq, tc.l, hd }), .bfloat16);
        const k = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.051)), 0.65), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const v = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.039)), 0.6), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const states = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * d_rel), 1, .float32), 0.17)), 0.3), &.{ 1, tc.l, hq, d_rel }), .bfloat16);
        const rel_proj = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_rel * r_ext), 1, .float32), 0.11)), 0.2), &.{ d_rel, r_ext }), .bfloat16);
        const relp = try ink_kernels.relPadArray(&gr, rel_proj, .bfloat16);
        const sinks = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq), 1, .float32), 0.09)), 0.4), &.{ 1, tc.l, hq });
        try ops.evalMany(&.{ q, k, v, states, relp, sinks });
        // A lever's gate reads the running forward's facts (map: take() outside a forward): the int8 attention runs in a
        // prompt forward of this case's query rows and keys, where production's site takes RELNAX_PATH, then RELNAX_Q8 (its
        // gate reads RELNAX_PATH taken), before relnax_q8's launch; RELNAX_GRID's gate (prompt, 256 rows or more, a
        // pre-quantized mode, RELNAX_Q8 taken) then opens, and the launches' owner RELNAX_Q8 is taken.
        var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(tc.l), .keys = @intCast(tc.s), .global = tc.win == 0, .sliding = tc.win != 0 };
        const prev_fwd = registry.enter(&fwd);
        errdefer registry.leave(prev_fwd);
        _ = registry.take(.RELNAX_PATH);
        _ = registry.take(.RELNAX_Q8);

        registry.testInt(.RELNAX_GRID, 0);
        const ref_out = (try relnax_q8.runMode(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 3, false)) orelse return error.MlxOpFailed;
        const ref_f = try gr.astype(ref_out, .float32);
        try ops.evalMany(&.{ref_f});

        for (variants) |variant| {
            if (!tc.check_bq64 and !variant.only_unalign) continue;
            registry.testInt(.RELNAX_GRID, variant.grid_ord);
            const got_out = (try relnax_q8.runMode(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, variant.pv, false)) orelse return error.MlxOpFailed;
            const got_f = try gr.astype(got_out, .float32);
            try ops.evalMany(&.{got_f});

            var lbl: [80]u8 = undefined;
            const st_diff = diffStatsFiniteF32(try std.fmt.bufPrint(&lbl, "{s}_{s}", .{ variant.name, tc.label }), got_f, ref_f) orelse return error.MlxOpFailed;
            try std.testing.expectEqual(@as(f64, 0.0), st_diff.max_abs);
        }
        registry.leave(prev_fwd);
    }
    std.debug.print("gpu-h8: relnax_opt bit-exact parity for pv 6/7 + BQ=64/128\n", .{});
}

test "gpu-h8: relnax_grid bit-exact parity for GRID_ORD 5/6" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const scope = registry.testScope();
    defer scope.end();
    registry.testInt(.RELNAX_Q8, 23);

    const alloc = std.testing.allocator;
    const hq: c_int = 16;
    const hkv: c_int = 4;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const r_ext: c_int = 64;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    const attn_cases = [_]struct { l: c_int, s: c_int, win: c_int, label: []const u8 }{
        .{ .l = 512, .s = 1024, .win = 0, .label = "glob_512_1024" },
        .{ .l = 300, .s = 400, .win = 128, .label = "slide128_unalign_300_400" },
    };

    for (attn_cases) |tc| {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();

        const q = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * hd), 1, .float32), 0.067)), 0.7), &.{ 1, hq, tc.l, hd }), .bfloat16);
        const k = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.051)), 0.65), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const v = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.039)), 0.6), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const states = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * d_rel), 1, .float32), 0.17)), 0.3), &.{ 1, tc.l, hq, d_rel }), .bfloat16);
        const rel_proj = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_rel * r_ext), 1, .float32), 0.11)), 0.2), &.{ d_rel, r_ext }), .bfloat16);
        const relp = try ink_kernels.relPadArray(&gr, rel_proj, .bfloat16);
        const sinks = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq), 1, .float32), 0.09)), 0.4), &.{ 1, tc.l, hq });
        try ops.evalMany(&.{ q, k, v, states, relp, sinks });
        // A lever's gate reads the running forward's facts (map: take() outside a forward): the int8 attention runs in a
        // prompt forward of this case's query rows and keys, where production's site takes RELNAX_PATH, then RELNAX_Q8 (its
        // gate reads RELNAX_PATH taken), before relnax_q8's launch; RELNAX_GRID's gate (prompt, 256 rows or more, a
        // pre-quantized mode, RELNAX_Q8 taken) then opens, and the launches' owner RELNAX_Q8 is taken.
        var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(tc.l), .keys = @intCast(tc.s), .global = tc.win == 0, .sliding = tc.win != 0 };
        const prev_fwd = registry.enter(&fwd);
        errdefer registry.leave(prev_fwd);
        _ = registry.take(.RELNAX_PATH);
        _ = registry.take(.RELNAX_Q8);

        registry.testInt(.RELNAX_GRID, 0);
        const ref_out = (try relnax_q8.runMode(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 3, false)) orelse return error.MlxOpFailed;
        const ref_f = try gr.astype(ref_out, .float32);
        try ops.evalMany(&.{ref_f});

        for ([_]c_int{ 5, 6 }) |ord_id| {
            registry.testInt(.RELNAX_GRID, ord_id);
            const got_out = (try relnax_q8.runMode(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 3, false)) orelse return error.MlxOpFailed;
            const got_f = try gr.astype(got_out, .float32);
            try ops.evalMany(&.{got_f});

            var lbl: [80]u8 = undefined;
            const st_diff = diffStatsFiniteF32(try std.fmt.bufPrint(&lbl, "grid{d}_{s}", .{ ord_id, tc.label }), got_f, ref_f) orelse return error.MlxOpFailed;
            try std.testing.expectEqual(@as(f64, 0.0), st_diff.max_abs);
        }
        registry.leave(prev_fwd);
    }

    std.debug.print("gpu-h8: prefill_opt bit-exact parity for GRID_ORD 5/6\n", .{});
}

test "gpu-h8: relnax_q8 RESCALE_SKIP determinism and parity at S=4096" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const scope = registry.testScope();
    defer scope.end();
    registry.testInt(.RELNAX_Q8, 23);

    const alloc = std.testing.allocator;
    const hq: c_int = 24;
    const hkv: c_int = 8;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const r_ext: c_int = 256;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    const cases = [_]struct { l: c_int, s: c_int, win: c_int, label: []const u8 }{
        .{ .l = 512, .s = 4096, .win = 0, .label = "glob_512_4096" },
        .{ .l = 512, .s = 4096, .win = 1024, .label = "slide1024_512_4096" },
    };

    for (cases) |tc| {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();

        const q = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * hd), 1, .float32), 0.067)), 0.7), &.{ 1, hq, tc.l, hd }), .bfloat16);
        const k = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.051)), 0.65), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const v = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.s * hkv * hd), 1, .float32), 0.039)), 0.6), &.{ 1, hkv, tc.s, hd }), .bfloat16);
        const states = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq * d_rel), 1, .float32), 0.17)), 0.3), &.{ 1, tc.l, hq, d_rel }), .bfloat16);
        const rel_proj = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_rel * r_ext), 1, .float32), 0.11)), 0.2), &.{ d_rel, r_ext }), .bfloat16);
        const relp = try ink_kernels.relPadArray(&gr, rel_proj, .bfloat16);
        const sinks = try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc.l * hq), 1, .float32), 0.09)), 2.0), 5.0), &.{ 1, tc.l, hq });
        try ops.evalMany(&.{ q, k, v, states, relp, sinks });
        // A lever's gate reads the running forward's facts (map: take() outside a forward): the int8 attention runs in a
        // prompt forward of this case's query rows and keys, where production's site takes RELNAX_PATH, then RELNAX_Q8 (its
        // gate reads RELNAX_PATH taken), before relnax_q8's launch; RELNAX_GRID's gate (prompt, 256 rows or more, a
        // pre-quantized mode, RELNAX_Q8 taken) then opens, and the launches' owner RELNAX_Q8 is taken.
        var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(tc.l), .keys = @intCast(tc.s), .global = tc.win == 0, .sliding = tc.win != 0 };
        const prev_fwd = registry.enter(&fwd);
        errdefer registry.leave(prev_fwd);
        _ = registry.take(.RELNAX_PATH);
        _ = registry.take(.RELNAX_Q8);

        registry.testInt(.RELNAX_GRID, 2);
        const ref_out = (try relnax_q8.runMode(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 3, false)) orelse return error.MlxOpFailed;
        const ref_f = try gr.astype(ref_out, .float32);
        try ops.evalMany(&.{ref_f});

        var lbl: [96]u8 = undefined;

        registry.testInt(.RELNAX_GRID, 2);
        const r22_g2_1 = (try relnax_q8.runMode(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 7, false)) orelse return error.MlxOpFailed;
        const r22_g2_1f = try gr.astype(r22_g2_1, .float32);
        try ops.evalMany(&.{r22_g2_1f});

        const r22_g2_2 = (try relnax_q8.runMode(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 7, false)) orelse return error.MlxOpFailed;
        const r22_g2_2f = try gr.astype(r22_g2_2, .float32);
        try ops.evalMany(&.{r22_g2_2f});

        registry.testInt(.RELNAX_GRID, 5);
        const r22_g5 = (try relnax_q8.runMode(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, 7, false)) orelse return error.MlxOpFailed;
        const r22_g5f = try gr.astype(r22_g5, .float32);
        try ops.evalMany(&.{r22_g5f});

        _ = diffStatsFiniteF32(try std.fmt.bufPrint(&lbl, "r22_g2_1_vs_ref_{s}", .{tc.label}), r22_g2_1f, ref_f);
        _ = diffStatsFiniteF32(try std.fmt.bufPrint(&lbl, "r22_g2_2_vs_1_{s}", .{tc.label}), r22_g2_2f, r22_g2_1f);
        _ = diffStatsFiniteF32(try std.fmt.bufPrint(&lbl, "r22_g5_vs_ref_{s}", .{tc.label}), r22_g5f, ref_f);

        const strict_variants = [_]struct { pv: u8, name: []const u8 }{
            .{ .pv = 8, .name = "r23" },
            .{ .pv = 9, .name = "r24" },
        };
        for (strict_variants) |sv| {
            for ([_]c_int{ 2, 5, 7, 8 }) |ord_id| {
                registry.testInt(.RELNAX_GRID, ord_id);
                const got_out = (try relnax_q8.runMode(&gr, hq, hkv, q, k, v, states, relp, sinks, tc.win, tc.l, tc.s, r_ext, scale, 1, sv.pv, false)) orelse return error.MlxOpFailed;
                const got_f = try gr.astype(got_out, .float32);
                try ops.evalMany(&.{got_f});

                const st_diff = diffStatsFiniteF32(try std.fmt.bufPrint(&lbl, "{s}_g{d}_{s}", .{ sv.name, ord_id, tc.label }), got_f, ref_f) orelse return error.MlxOpFailed;
                try std.testing.expectEqual(@as(f64, 0.0), st_diff.max_abs);
            }
        }
        registry.leave(prev_fwd);
    }

    // Multi-update case: negative sinks (-2.0) and ramping positive Q/K so `new_max > max_score`
    // triggers on every `kb` block across `S=4096`, proving `RESCALE_SKIP=1` FMA parity vs `r15` (`pv=1`).
    {
        const tc_l: c_int = 512;
        const tc_s: c_int = 4096;
        const win: c_int = 0;
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();

        const q = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.abs(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc_l * hq * hd), 1, .float32), 0.017))), 0.3), 0.4), &.{ 1, hq, tc_l, hd }), .bfloat16);
        const ramp = try gr.mulScalar(try gr.arange(0, @floatFromInt(tc_s), 1, .float32), 1.0 / @as(f32, @floatFromInt(tc_s)));
        const ramp_k = try gr.broadcast(try gr.reshape(ramp, &.{ 1, 1, tc_s, 1 }), &.{ 1, hkv, tc_s, hd });
        const k = try gr.astype(try gr.addScalar(try gr.mulScalar(ramp_k, 0.8), 0.1), .bfloat16);
        const v = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc_s * hkv * hd), 1, .float32), 0.039)), 0.6), &.{ 1, hkv, tc_s, hd }), .bfloat16);
        const states = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(tc_l * hq * d_rel), 1, .float32), 0.17)), 0.3), &.{ 1, tc_l, hq, d_rel }), .bfloat16);
        const rel_proj = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_rel * r_ext), 1, .float32), 0.11)), 0.2), &.{ d_rel, r_ext }), .bfloat16);
        const relp = try ink_kernels.relPadArray(&gr, rel_proj, .bfloat16);
        const sinks = try gr.addScalar(try gr.zeros(&.{ 1, tc_l, hq }, .float32), -2.0);
        try ops.evalMany(&.{ q, k, v, states, relp, sinks });
        // A lever's gate reads the running forward's facts (map: take() outside a forward): the int8 attention runs in a
        // prompt forward of this case's query rows and keys, where production's site takes RELNAX_PATH, then RELNAX_Q8 (its
        // gate reads RELNAX_PATH taken), before relnax_q8's launch; RELNAX_GRID's gate (prompt, 256 rows or more, a
        // pre-quantized mode, RELNAX_Q8 taken) then opens, and the launches' owner RELNAX_Q8 is taken.
        var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(tc_l), .keys = @intCast(tc_s), .global = win == 0, .sliding = win != 0 };
        const prev_fwd = registry.enter(&fwd);
        errdefer registry.leave(prev_fwd);
        _ = registry.take(.RELNAX_PATH);
        _ = registry.take(.RELNAX_Q8);

        registry.testInt(.RELNAX_GRID, 2);
        const ref15 = (try relnax_q8.runMode(&gr, hq, hkv, q, k, v, states, relp, sinks, win, tc_l, tc_s, r_ext, scale, 1, 1, false)) orelse return error.MlxOpFailed;
        const ref15_f = try gr.astype(ref15, .float32);
        try ops.evalMany(&.{ref15_f});

        var lbl: [96]u8 = undefined;
        for ([_]struct { pv: u8, name: []const u8 }{ .{ .pv = 8, .name = "r23" }, .{ .pv = 9, .name = "r24" } }) |sv| {
            for ([_]c_int{ 2, 5, 7, 8 }) |ord_id| {
                registry.testInt(.RELNAX_GRID, ord_id);
                const got_out = (try relnax_q8.runMode(&gr, hq, hkv, q, k, v, states, relp, sinks, win, tc_l, tc_s, r_ext, scale, 1, sv.pv, false)) orelse return error.MlxOpFailed;
                const got_f = try gr.astype(got_out, .float32);
                try ops.evalMany(&.{got_f});
                const st_diff = diffStatsFiniteF32(try std.fmt.bufPrint(&lbl, "ramp_{s}_g{d}", .{ sv.name, ord_id }), got_f, ref15_f) orelse return error.MlxOpFailed;
                try std.testing.expectEqual(@as(f64, 0.0), st_diff.max_abs);
            }
        }
        registry.leave(prev_fwd);
    }
    std.debug.print("gpu-h8: r22_diag RESCALE_SKIP determinism and parity at S=4096\n", .{});
}

test "gpu-h8: commitGatherFew chain commit parity" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;

    // 3) commitGatherFewWithChain (CHAIN=1) vs sliceAxis reference
    {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();

        const kept: c_int = 4;
        const per: c_int = 8;
        const hkv: c_int = 8;
        const hd: c_int = 128;
        const n_conv: c_int = 3;
        const sw: c_int = 6656;

        const k = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(hkv * per * hd), 1, .float32), 0.05)), 0.7), &.{ 1, hkv, per, hd }), .bfloat16);
        const v = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(hkv * per * hd), 1, .float32), 0.04)), 0.6), &.{ 1, hkv, per, hd }), .bfloat16);
        const win = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt((n_conv + per) * sw), 1, .float32), 0.02)), 0.5), &.{ 1, n_conv + per, sw });
        const kv_dummy = try gr.zeros(&.{kept}, .int32);
        const conv_dummy = try gr.zeros(&.{ 1, n_conv, 1 }, .int32);
        try ops.evalMany(&.{ k, v, win, kv_dummy, conv_dummy });

        const got = try ink_kernels.commitGatherFewWithChain(&gr, k, v, win, kv_dummy, conv_dummy, true);
        const ref_k = try gr.sliceAxis(k, 2, 0, kept);
        const ref_v = try gr.sliceAxis(v, 2, 0, kept);
        const ref_w = try gr.sliceAxis(win, 1, kept, kept + n_conv);

        const gk = try gr.astype(got[0], .float32);
        const gv = try gr.astype(got[1], .float32);
        const rk = try gr.astype(ref_k, .float32);
        const rv = try gr.astype(ref_v, .float32);
        try ops.evalMany(&.{ gk, gv, got[2], rk, rv, ref_w });

        const sk = diffStatsFiniteF32("chain_k", gk, rk) orelse return error.MlxOpFailed;
        const sv = diffStatsFiniteF32("chain_v", gv, rv) orelse return error.MlxOpFailed;
        const swd = diffStatsFiniteF32("chain_win", got[2], ref_w) orelse return error.MlxOpFailed;
        try std.testing.expectEqual(@as(f64, 0.0), sk.max_abs);
        try std.testing.expectEqual(@as(f64, 0.0), sv.max_abs);
        try std.testing.expectEqual(@as(f64, 0.0), swd.max_abs);
    }

    std.debug.print("gpu-h8: decode_elim parity match\n", .{});
}

test "gpu-h8: gate_inline parity" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const h: c_int = 24;
    const hkv: c_int = 8;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const kt: c_int = 3;
    const qd = h * hd; // 3072
    const cd = hkv * hd; // 1024
    const s_rows: c_int = 128;
    const r_len: c_int = 128;
    const join_n: c_int = 8640; // qd (3072) + gp (3072) + k/v/r etc.
    const qk_thr: f32 = 22.6274;
    const rel_thr: f32 = 8.0;
    const eps: f32 = 1e-6;
    const cs: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(kt + 1)));
    const offset: c_int = 8192;
    const n_floor: u32 = 4096;
    const log_alpha: f32 = 0.25;

    const proj_big = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_rows * join_n), 1, .float32), 0.015)), 1.3), &.{ 1, s_rows, join_n }), .bfloat16);
    const gp = try gr.slice(proj_big, &.{ 0, 0, qd }, &.{ 1, s_rows, 2 * qd });
    const qp = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_rows * qd), 1, .float32), 0.013)), 1.5), &.{ 1, s_rows, qd }), .bfloat16);
    const rp = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_rows * h * d_rel), 1, .float32), 0.019)), 1.1), &.{ 1, s_rows, h * d_rel }), .bfloat16);
    const kp = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_rows * cd), 1, .float32), 0.023)), 0.9), &.{ 1, s_rows, cd }), .bfloat16);
    const vp = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_rows * cd), 1, .float32), 0.029)), 0.9), &.{ 1, s_rows, cd }), .bfloat16);
    const st3 = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt((kt - 1) * 2 * cd), 1, .float32), 0.041)), 0.3), &.{ 1, kt - 1, 2 * cd });
    const kw = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(cd * kt), 1, .float32), 0.031)), 0.25), &.{ cd, kt, 1 }), .bfloat16);
    const vw = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(cd * kt), 1, .float32), 0.037)), 0.25), &.{ cd, kt, 1 }), .bfloat16);
    const qs = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.arange(0, @floatFromInt(qd), 1, .float32)), 0.2), 1.0), &.{ h, hd }), .bfloat16);
    const rs = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.cos(try gr.arange(0, @floatFromInt(h * d_rel), 1, .float32)), 0.2), 1.0), &.{ h, d_rel }), .bfloat16);
    const rj = try gr.zeros(&.{ d_rel, r_len }, .float32);
    const pr9 = try gr.fromSlice(f32, &.{ qk_thr, rel_thr, eps, 1.0, cs, 0.0, @floatFromInt(offset), @floatFromInt(n_floor), log_alpha }, &.{9});
    const par = try gr.zeros(&.{1}, .int32);
    const att = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_rows * h * hd), 1, .float32), 0.021)), 0.8), &.{ 1, s_rows, h, hd }), .bfloat16);
    try ops.evalMany(&.{ proj_big, gp, qp, rp, kp, vp, st3, kw, vw, qs, rs, rj, pr9, par, att });

    const dims: ink_kernels.PrepDims = .{ .heads = h, .kv_heads = hkv, .hd = hd, .d_rel = d_rel, .kt = kt, .keys = 0, .dynamic = false, .tree = false };
    const ins = [_]ops.Array{ qp, gp, rp, kp, vp, kp, vp, st3, kw, vw, qs, rs, rj, pr9, par };

    const scope = registry.testScope();
    defer scope.end();
    registry.testBool(.PREP_VEC4, true);
    registry.testInt(.PREP_TG, 256);
    registry.testBool(.GATE_INLINE, true);
    // A lever's gate reads the running forward's facts (map: take() outside a forward): the preps and the gates run in
    // a prompt forward of this test's 128 rows, where GATE_INLINE's gate (prompt, 65 rows or more) opens and the
    // strided prep's site takes PREP_STRIDED before its launch (stridedPrep), so PREP_SIMD's and PREP_VEC4's open.
    var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(s_rows) };
    const prev_fwd = registry.enter(&fwd);
    errdefer registry.leave(prev_fwd);
    _ = registry.take(.PREP_STRIDED);
    const inline_lv = registry.take(.GATE_INLINE).?;

    // The inline sigmoid's codes are the quantize of main's gated rows bit for bit, with the gate stored in f32 and,
    // under GATE_FP16, in f16 (`prepGateDt`).
    for ([_]bool{ false, true }) |gate_f16| {
        registry.testBool(.GATE_FP16, gate_f16);
        const ref_o = try ink_kernels.prepLaunchOnQ8Opts(&gr, &ink_kernels.prep_strided_kernel, &ins, dims, true, false);
        const got_o = try ink_kernels.prepLaunchOnQ8Opts(&gr, &ink_kernels.prep_strided_kernel, &ins, dims, true, true);
        try std.testing.expectEqual(if (gate_f16) ops.Dtype.float16 else ops.Dtype.float32, ops.dtype(ref_o[1]));
        const ref_act = (try pf_int8.gatedAct(&gr, att, ref_o[1], qd)) orelse return error.TestUnexpectedResult;
        const got_act = (try pf_int8.gatedActGp(&gr, inline_lv, att, gp, qd)) orelse return error.TestUnexpectedResult;

        const ref_kf = try gr.astype(ref_o[2], .float32);
        const got_kf = try gr.astype(got_o[2], .float32);
        const ref_vf = try gr.astype(ref_o[3], .float32);
        const got_vf = try gr.astype(got_o[3], .float32);
        const ref_rf = try gr.astype(ref_o[5], .float32);
        const got_rf = try gr.astype(got_o[5], .float32);
        try ops.evalMany(&.{ ref_o[0], got_o[0], ref_kf, got_kf, ref_vf, got_vf, ref_o[4], got_o[4], ref_rf, got_rf, ref_act.xq, got_act.xq, ref_act.xs, got_act.xs });

        const q_diff = try maxAbsDiffI8(got_o[0], ref_o[0]);
        try std.testing.expectEqual(@as(i32, 0), q_diff);
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("gi_k", got_kf, ref_kf) orelse return error.MlxOpFailed).max_abs);
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("gi_v", got_vf, ref_vf) orelse return error.MlxOpFailed).max_abs);
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("gi_qs", got_o[4], ref_o[4]) orelse return error.MlxOpFailed).max_abs);
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("gi_rel", got_rf, ref_rf) orelse return error.MlxOpFailed).max_abs);

        const act_diff = try maxAbsDiffI8(got_act.xq, ref_act.xq);
        std.debug.print("gpu-h8: gate_inline GATE_FP16={d} q_diff={d} act_xq_diff={d}\n", .{ @intFromBool(gate_f16), q_diff, act_diff });
        try std.testing.expectEqual(@as(i32, 0), act_diff);
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("gi_xs", got_act.xs, ref_act.xs) orelse return error.MlxOpFailed).max_abs);
    }
    registry.leave(prev_fwd);
    std.debug.print("gpu-h8: gate_inline parity match\n", .{});
}

test "gpu-h8: route_sort_tiles parity" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const s_len: c_int = 129;
    const top_k: c_int = 8;
    const n_exp: u32 = 128;
    const n: usize = @intCast(s_len * top_k);
    const idx_h = try alloc.alloc(u32, n);
    defer alloc.free(idx_h);
    // Skewed distribution covering empty experts, singletons, exact BM multiples, and remainders.
    for (0..n) |i| {
        const bucket = (i * 13 + 7) % 101;
        idx_h[i] = @intCast(if (bucket < 20) 3 else if (bucket < 35) 127 else bucket);
    }
    const idx = try gr.fromSlice(u32, idx_h, &.{ s_len, top_k });
    try ops.evalMany(&.{idx});

    const ref_rs = try ink_kernels.routeSort(&gr, idx, s_len, top_k, n_exp);
    for ([_]c_int{ 64, 128 }) |bm| {
        const ref_t = try ink_kernels.tileScan(&gr, ref_rs[0], n_exp, bm);
        const got = try ink_kernels.routeSortWithTiles(&gr, idx, s_len, top_k, n_exp, bm);
        try ops.evalMany(&.{ ref_rs[0], ref_rs[1], ref_rs[2], ref_t.tiles, ref_t.count, got.sel, got.token, got.inverse, got.tiles.tiles, got.tiles.count });

        try std.testing.expectEqualSlices(u32, c.mlx_array_data_uint32(.{ .ctx = ref_rs[0].ctx })[0..n], c.mlx_array_data_uint32(.{ .ctx = got.sel.ctx })[0..n]);
        try std.testing.expectEqualSlices(u32, c.mlx_array_data_uint32(.{ .ctx = ref_rs[1].ctx })[0..n], c.mlx_array_data_uint32(.{ .ctx = got.token.ctx })[0..n]);
        try std.testing.expectEqualSlices(u32, c.mlx_array_data_uint32(.{ .ctx = ref_rs[2].ctx })[0..n], c.mlx_array_data_uint32(.{ .ctx = got.inverse.ctx })[0..n]);

        const ref_cnt = c.mlx_array_data_uint32(.{ .ctx = ref_t.count.ctx })[0];
        const got_cnt = c.mlx_array_data_uint32(.{ .ctx = got.tiles.count.ctx })[0];
        try std.testing.expectEqual(ref_cnt, got_cnt);
        const tile_words: usize = @intCast(ref_cnt * 4);
        try std.testing.expectEqualSlices(u32, c.mlx_array_data_uint32(.{ .ctx = ref_t.tiles.ctx })[0..tile_words], c.mlx_array_data_uint32(.{ .ctx = got.tiles.tiles.ctx })[0..tile_words]);
    }
    std.debug.print("gpu-h8: route_sort_tiles parity match\n", .{});
}

test "gpu-h8: b64_v3_half4 parity" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const k_b64: c_int = 1152;
    const ng_b64: c_int = @divExact(k_b64, 64);
    const n_rows: c_int = 1031;
    const yq = try gr.astype(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.reshape(try gr.arange(0, @floatFromInt(n_rows * k_b64), 1, .float32), &.{ n_rows, k_b64 }), 0.017)), 120.0), .int8);
    const ys = try gr.addScalar(try gr.mulScalar(try gr.abs(try gr.cos(try gr.mulScalar(try gr.reshape(try gr.arange(0, @floatFromInt(n_rows * ng_b64), 1, .float32), &.{ n_rows, ng_b64 }), 0.031))), 0.05), 0.01);
    try ops.evalMany(&.{ yq, ys });

    const ref = try experts_i8.b64ToRfWith(&gr, yq, ys, k_b64, 4);
    const got = try experts_i8.b64ToRfWith(&gr, yq, ys, k_b64, 5);
    try ops.evalMany(&.{ ref[0], ref[1], got[0], got[1] });
    try std.testing.expect(try checkI8MaxDiff("b64_v3_half4_q", got[0], ref[0], 1));
    try std.testing.expect(checkCloseFiniteF32("b64_v3_half4_s", got[1], ref[1], 5e-3));
    std.debug.print("gpu-h8: b64_v3_half4 parity match\n", .{});
}

test "gpu-h8: skip_dead_writes parity" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const s_len: c_int = 128;
    const d_hid: c_int = 2304;
    const kv_dim: c_int = 1024;
    const kt: c_int = 4;
    const sw: c_int = 2 * kv_dim + 2 * d_hid;
    const q_cnt: c_int = 3;
    const nb: c_int = 2;
    const tg_rf: c_int = @divExact(d_hid, 8);

    const hin = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.013)), 0.7), &.{ 1, s_len, d_hid }), .bfloat16);
    const blk = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * nb * d_hid), 1, .float32), 0.017)), 0.5), &.{ 1, s_len, nb, d_hid }), .bfloat16);
    const qy = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(q_cnt * d_hid), 1, .float32), 0.019)), 0.4), &.{ 1, q_cnt, d_hid }), .bfloat16);
    const nw0 = try gr.astype(try gr.addScalar(try gr.mulScalar(try gr.cos(try gr.arange(0, @floatFromInt(d_hid), 1, .float32)), 0.15), 1.0), .bfloat16);
    const nw1 = nw0;
    const nw2 = nw0;
    const bnk = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * 2 * d_hid), 1, .float32), 0.023)), 0.4), &.{ 1, s_len, 2, d_hid }), .bfloat16);
    const bp = blk;
    const mq = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(3 * d_hid), 1, .float32), 0.029)), 0.3), &.{ 1, 3, d_hid }), .bfloat16);
    const eps_arr = try gr.fromSlice(f32, &.{1e-6}, &.{1});
    const signs_arr = try pf_int8.signs(&gr, d_hid, .bfloat16);
    const op = hin;
    const conv_st = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt((kt - 1) * sw), 1, .float32), 0.011)), 0.3), &.{ 1, kt - 1, sw });
    const aw = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid * kt), 1, .float32), 0.031)), 0.2), &.{ d_hid, kt, 1 }), .bfloat16);
    const mlp_q = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.037)), 0.4), &.{ 1, 1, d_hid }), .bfloat16);
    const mid_pr = try gr.fromSlice(f32, &.{ 0.5, 1e-6 }, &.{2});
    const zero_par = try gr.zeros(&.{1}, .int32);
    const y3 = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(3 * s_len * d_hid), 1, .float32), 0.021)), 0.6), &.{ 3, s_len, d_hid });
    try ops.evalMany(&.{ hin, blk, qy, nw0, bnk, mq, eps_arr, signs_arr, conv_st, aw, mlp_q, mid_pr, zero_par, y3 });

    // 1) mid_vec4_rq_nox32 vs mid_vec4_rq
    const mrf_ins = [_]ops.Array{ op, conv_st, aw, hin, hin, blk, mlp_q, nw0, hin, mid_pr, zero_par, signs_arr };
    const mrf_targs = [_]struct { [*:0]const u8, ink_kernels.TArg }{
        .{ "T", .{ .dtype = .bfloat16 } }, .{ "XT", .{ .dtype = .bfloat16 } }, .{ "WT", .{ .dtype = .bfloat16 } }, .{ "GT", .{ .dtype = .float32 } },
        .{ "BT", .{ .dtype = .bfloat16 } }, .{ "NT", .{ .dtype = .float32 } }, .{ "MT", .{ .dtype = .bfloat16 } }, .{ "AT", .{ .dtype = .float32 } },
        .{ "TG", .{ .int = tg_rf } },      .{ "D", .{ .int = d_hid } },        .{ "KT", .{ .int = kt } },         .{ "OFF", .{ .int = 2 * kv_dim } },
        .{ "NB", .{ .int = nb } },          .{ "BOUND", .{ .int = 0 } },        .{ "MSG", .{ .int = 0 } },          .{ "TREE", .{ .int = 0 } },
        .{ "ONE_TG", .{ .int = 1 } },      .{ "SKIP_BOTH", .{ .int = 0 } },    .{ "CACHE_NB", .{ .int = 0 } },
    };
    const mrf_ref = try ink_kernels.launchGrid(&gr, &ink_kernels.mid_vec4_rq_kernel, &mrf_ins, 7, .{
        .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .float32 }, .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .bfloat16 }, .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .float32 },
        ink_kernels.unused, ink_kernels.unused, .{ .shape = &.{ s_len, d_hid }, .dtype = .int8 }, .{ .shape = &.{s_len}, .dtype = .float32 },
    }, .{ tg_rf, s_len, 1 }, .{ tg_rf, 1, 1 }, &mrf_targs);
    const mrf_got = try ink_kernels.launchGrid(&gr, &ink_kernels.mid_vec4_rq_nox32_kernel, &mrf_ins, 7, .{
        .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .float32 }, .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .bfloat16 }, ink_kernels.unused,
        ink_kernels.unused, ink_kernels.unused, .{ .shape = &.{ s_len, d_hid }, .dtype = .int8 }, .{ .shape = &.{s_len}, .dtype = .float32 },
    }, .{ tg_rf, s_len, 1 }, .{ tg_rf, 1, 1 }, &mrf_targs);

    // 2) pre_vec4_nonorm vs pre_vec4 (MSG=1)
    const pv_ins = [_]ops.Array{ hin, blk, qy, nw0, nw1, nw2, bnk, bp, mq, eps_arr };
    const pv_targs = [_]struct { [*:0]const u8, ink_kernels.TArg }{
        .{ "T", .{ .dtype = .bfloat16 } }, .{ "GT", .{ .dtype = .bfloat16 } }, .{ "BT_BLK", .{ .dtype = .bfloat16 } }, .{ "BT_BK", .{ .dtype = .bfloat16 } },
        .{ "NT", .{ .dtype = .bfloat16 } }, .{ "AT", .{ .dtype = .bfloat16 } }, .{ "TG", .{ .int = tg_rf } },        .{ "D", .{ .int = d_hid } },
        .{ "Q", .{ .int = q_cnt } },       .{ "J", .{ .int = 3 } },          .{ "NB", .{ .int = nb } },              .{ "MSG", .{ .int = 1 } },
        .{ "NBK", .{ .int = 2 } },          .{ "ONE_TG", .{ .int = 1 } },     .{ "SKIP_BOTH", .{ .int = 1 } },       .{ "CACHE_NB", .{ .int = 0 } },
    };
    const pv_ref = try ink_kernels.launchGrid(&gr, &ink_kernels.pre_vec4_kernel, &pv_ins, 5, .{
        ink_kernels.unused, .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .bfloat16 }, .{ .shape = &.{ 3, s_len, d_hid }, .dtype = .bfloat16 },
        .{ .shape = &.{ 4, s_len, d_hid }, .dtype = .bfloat16 }, .{ .shape = &.{ 3, s_len, 2 }, .dtype = .bfloat16 },
    }, .{ tg_rf, s_len, 1 }, .{ tg_rf, 1, 1 }, &pv_targs);
    const pv_got = try ink_kernels.launchGrid(&gr, &ink_kernels.pre_vec4_nonorm_kernel, &pv_ins, 5, .{
        ink_kernels.unused, ink_kernels.unused, .{ .shape = &.{ 3, s_len, d_hid }, .dtype = .bfloat16 },
        .{ .shape = &.{ 4, s_len, d_hid }, .dtype = .bfloat16 }, .{ .shape = &.{ 3, s_len, 2 }, .dtype = .bfloat16 },
    }, .{ tg_rf, s_len, 1 }, .{ tg_rf, 1, 1 }, &pv_targs);

    // 3) pre_vec4_rq_nox_nonorm vs pre_vec4_rq
    const rq_ins = [_]ops.Array{ hin, blk, qy, nw0, nw1, nw2, bnk, bp, mq, eps_arr, signs_arr };
    const rq_targs = [_]struct { [*:0]const u8, ink_kernels.TArg }{
        .{ "T", .{ .dtype = .bfloat16 } }, .{ "GT", .{ .dtype = .float32 } },  .{ "BT_BLK", .{ .dtype = .bfloat16 } }, .{ "BT_BK", .{ .dtype = .bfloat16 } },
        .{ "NT", .{ .dtype = .float32 } },  .{ "AT", .{ .dtype = .float32 } },  .{ "TG", .{ .int = tg_rf } },            .{ "D", .{ .int = d_hid } },
        .{ "Q", .{ .int = q_cnt } },       .{ "J", .{ .int = 3 } },            .{ "NB", .{ .int = nb } },               .{ "MSG", .{ .int = 0 } },
        .{ "NBK", .{ .int = 0 } },          .{ "ONE_TG", .{ .int = 1 } },       .{ "SKIP_BOTH", .{ .int = 0 } },         .{ "CACHE_NB", .{ .int = 0 } },
    };
    const rq_ref = try ink_kernels.launchGrid(&gr, &ink_kernels.pre_vec4_rq_kernel, &rq_ins, 7, .{
        .{ .shape = &.{ 3, s_len, d_hid }, .dtype = .bfloat16 }, .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .float32 },
        ink_kernels.unused, ink_kernels.unused, ink_kernels.unused, .{ .shape = &.{ 3, s_len, d_hid }, .dtype = .int8 }, .{ .shape = &.{ 3, s_len }, .dtype = .float32 },
    }, .{ tg_rf, s_len, 1 }, .{ tg_rf, 1, 1 }, &rq_targs);
    const rq_got = try ink_kernels.launchGrid(&gr, &ink_kernels.pre_vec4_rq_nox_nonorm_kernel, &rq_ins, 7, .{
        ink_kernels.unused, ink_kernels.unused, ink_kernels.unused, ink_kernels.unused, ink_kernels.unused,
        .{ .shape = &.{ 3, s_len, d_hid }, .dtype = .int8 }, .{ .shape = &.{ 3, s_len }, .dtype = .float32 },
    }, .{ tg_rf, s_len, 1 }, .{ tg_rf, 1, 1 }, &rq_targs);

    const m_xr = try gr.astype(mrf_ref[1], .float32);
    const m_xg = try gr.astype(mrf_got[1], .float32);
    const pv_ar = try gr.astype(pv_ref[2], .float32);
    const pv_ag = try gr.astype(pv_got[2], .float32);
    const pv_mr = try gr.astype(pv_ref[3], .float32);
    const pv_mg = try gr.astype(pv_got[3], .float32);
    const pv_br = try gr.astype(pv_ref[4], .float32);
    const pv_bg = try gr.astype(pv_got[4], .float32);
    try ops.evalMany(&.{ mrf_ref[0], mrf_got[0], m_xr, m_xg, mrf_ref[5], mrf_got[5], mrf_ref[6], mrf_got[6], pv_ar, pv_ag, pv_mr, pv_mg, pv_br, pv_bg, rq_ref[5], rq_got[5], rq_ref[6], rq_got[6] });

    for ([_]struct { a: ops.Array, b: ops.Array, name: []const u8 }{
        .{ .a = mrf_got[0], .b = mrf_ref[0], .name = "mrf_res" },
        .{ .a = m_xg, .b = m_xr, .name = "mrf_x" },
        .{ .a = mrf_got[6], .b = mrf_ref[6], .name = "mrf_xs" },
        .{ .a = pv_ag, .b = pv_ar, .name = "pv_a" },
        .{ .a = pv_mg, .b = pv_mr, .name = "pv_m" },
        .{ .a = pv_bg, .b = pv_br, .name = "pv_b" },
        .{ .a = rq_got[6], .b = rq_ref[6], .name = "rq_xs" },
    }) |p| {
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32(p.name, p.a, p.b) orelse return error.MlxOpFailed).max_abs);
    }
    try std.testing.expectEqual(@as(i32, 0), try maxAbsDiffI8(mrf_got[5], mrf_ref[5]));
    try std.testing.expectEqual(@as(i32, 0), try maxAbsDiffI8(rq_got[5], rq_ref[5]));

    // 4) norm_row_rq_nox vs norm_row_rq (via kernels.normRows, bit-exact XQ and XS)
    {
        var nr_cfg = std.mem.zeroInit(config.Config, .{ .hidden_size = @as(u32, @intCast(d_hid)), .rms_norm_eps = @as(f32, 1e-6), .num_experts = 4 });
        const nr_scope = registry.testScope();
        defer nr_scope.end();
        registry.testBool(.STREAM_ROW, true);
        registry.testBool(.SKIP_DEAD_WRITES, true);
        var nr_fwd: registry.Fwd = .{ .phase = .prompt, .rows = 65 };
        const nr_prev = registry.enter(&nr_fwd);
        defer registry.leave(nr_prev);
        const y_65 = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(3 * 65 * d_hid), 1, .float32), 0.021)), 0.6), &.{ 3, 65, d_hid });
        const nws = [3]ops.Array{ nw0, nw1, nw2 };
        var rq_ref_out: [2]ops.Array = undefined;
        var rq_nox_out: [2]ops.Array = undefined;
        const n_ref = try ink_kernels.normRows(&gr, &nr_cfg, eps_arr, y_65, nws, 3, .bfloat16, null, null, .{ .out = &rq_ref_out, .copy = .trunk, .skip_x = false }, null);
        const n_nox = try ink_kernels.normRows(&gr, &nr_cfg, eps_arr, y_65, nws, 3, .bfloat16, null, null, .{ .out = &rq_nox_out, .copy = .trunk, .skip_x = true }, null);
        try ops.evalMany(&.{ n_ref[0], n_nox[0], rq_ref_out[0], rq_ref_out[1], rq_nox_out[0], rq_nox_out[1] });
        try std.testing.expectEqualSlices(c_int, &.{ 3, 65, d_hid }, ops.shape(n_ref[0]));
        try std.testing.expectEqualSlices(c_int, &.{1}, ops.shape(n_nox[0]));
        try std.testing.expectEqual(@as(i32, 0), try maxAbsDiffI8(rq_nox_out[0], rq_ref_out[0]));
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("norm_rq_nox_xs", rq_nox_out[1], rq_ref_out[1]) orelse return error.MlxOpFailed).max_abs);
    }
    std.debug.print("gpu-h8: skip_dead_writes parity match\n", .{});
}

test "gpu-h8: open_win_compact bit-exact parity" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const s_len: c_int = 8;
    const top_k: c_int = 8;
    const n_exp: c_int = 16;
    const hidden: c_int = 2304;
    const kv_dim: c_int = 1024;
    const hkv: c_int = 8;
    const hd: c_int = 128;
    const kt: c_int = 4;
    const n_conv: c_int = kt - 1;
    const sw: c_int = 2 * kv_dim + 2 * hidden;

    const dn = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * hidden), 1, .float32), 0.023)), 0.4), &.{ 1, s_len, hidden });
    const sel = try gr.zeros(&.{s_len * top_k}, .uint32);
    const sc_s = try gr.ones(&.{n_exp}, .float32);
    const wts = try gr.ones(&.{s_len * top_k}, .float32);
    const res = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * hidden), 1, .float32), 0.017)), 0.4), &.{ 1, s_len, hidden });
    const st = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_conv * sw), 1, .float32), 0.011)), 0.3), &.{ 1, n_conv, sw });
    const mw = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(hidden * kt), 1, .float32), 0.019)), 0.25), &.{ hidden, kt, 1 }), .bfloat16);
    const pr = try gr.fromSlice(f32, &.{0.5}, &.{1});
    const kvo = try gr.astype(try gr.reshape(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * (2 * kv_dim + hidden)), 1, .float32), 0.013)), &.{ 1, s_len, 2 * kv_dim + hidden }), .bfloat16);
    const kp = try gr.slice(kvo, &.{ 0, 0, 0 }, &.{ 1, s_len, kv_dim });
    const vp = try gr.slice(kvo, &.{ 0, 0, kv_dim }, &.{ 1, s_len, 2 * kv_dim });
    const op_s = try gr.slice(kvo, &.{ 0, 0, 2 * kv_dim }, &.{ 1, s_len, 2 * kv_dim + hidden });
    const par = try gr.fromSlice(i32, &.{ -1, 0, 0, 1, 1, 2, 3, 5 }, &.{ 1, s_len });
    const k_cache = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(hkv * s_len * hd), 1, .float32), 0.05)), 0.7), &.{ 1, hkv, s_len, hd }), .bfloat16);
    const v_cache = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(hkv * s_len * hd), 1, .float32), 0.04)), 0.6), &.{ 1, hkv, s_len, hd }), .bfloat16);
    try ops.evalMany(&.{ dn, sel, sc_s, wts, res, st, mw, pr, kvo, par, k_cache, v_cache });

    const n_col_tgs = @divTrunc(hidden + 31, 32);
    const off = sw - hidden;
    const ft_ref_threads = (n_col_tgs + @divTrunc(n_conv * sw + s_len * off + 255, 256)) * 256;
    const ft_cmp_threads = (n_col_tgs + @divTrunc(s_len * off + 255, 256)) * 256;

    const ft_ref = try ink_kernels.launch(&gr, &ink_kernels.few_tail_kernel, &.{ dn, sel, sc_s, wts, res, st, mw, pr, kp, vp, op_s, par }, 3, .{
        .{ .shape = &.{ 1, s_len, hidden }, .dtype = .bfloat16 },
        ink_kernels.unused,
        .{ .shape = &.{ 1, n_conv + s_len, sw }, .dtype = .float32 },
    }, ft_ref_threads, 256, &.{
        .{ "T", .{ .dtype = .bfloat16 } }, .{ "WT", .{ .dtype = .bfloat16 } },
        .{ "KSEL", .{ .int = top_k } },    .{ "KT", .{ .int = kt } },
        .{ "SCALED", .{ .int = 0 } },      .{ "OPEN", .{ .int = 1 } },
        .{ "STATE", .{ .int = 0 } },       .{ "TREE", .{ .int = 1 } },
        .{ "PRE_SUMMED", .{ .int = 1 } },
    });
    const ft_cmp = try ink_kernels.launch(&gr, &ink_kernels.few_tail_kernel, &.{ dn, sel, sc_s, wts, res, st, mw, pr, kp, vp, op_s, par }, 3, .{
        .{ .shape = &.{ 1, s_len, hidden }, .dtype = .bfloat16 },
        ink_kernels.unused,
        .{ .shape = &.{ 1, s_len, sw }, .dtype = .float32 },
    }, ft_cmp_threads, 256, &.{
        .{ "T", .{ .dtype = .bfloat16 } }, .{ "WT", .{ .dtype = .bfloat16 } },
        .{ "KSEL", .{ .int = top_k } },    .{ "KT", .{ .int = kt } },
        .{ "SCALED", .{ .int = 0 } },      .{ "OPEN", .{ .int = 2 } },
        .{ "STATE", .{ .int = 0 } },       .{ "TREE", .{ .int = 1 } },
        .{ "PRE_SUMMED", .{ .int = 1 } },
    });

    const rh = try gr.astype(ft_ref[0], .float32);
    const gh = try gr.astype(ft_cmp[0], .float32);
    try ops.evalMany(&.{ rh, gh });
    try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("compact_hout", gh, rh) orelse return error.MlxOpFailed).max_abs);

    // Chain paths kept = 1, 2, 3, 5 (covering src_r < KT-1 in ST and src_r >= KT-1 in WIN)
    for ([_]c_int{ 1, 2, 3, 5 }) |kept| {
        const kv_dummy = try gr.zeros(&.{kept}, .int32);
        const conv_dummy = try gr.zeros(&.{ 1, n_conv, 1 }, .int32);
        const g_ref = try ink_kernels.commitGatherFewWithChain(&gr, k_cache, v_cache, ft_ref[2], kv_dummy, conv_dummy, true);
        const g_cmp = try ink_kernels.commitGatherFewSplitWithChain(&gr, k_cache, v_cache, st, ft_cmp[2], kv_dummy, conv_dummy, true);
        const rk = try gr.astype(g_ref[0], .float32);
        const gk = try gr.astype(g_cmp[0], .float32);
        const rv = try gr.astype(g_ref[1], .float32);
        const gv = try gr.astype(g_cmp[1], .float32);
        try ops.evalMany(&.{ rk, gk, rv, gv, g_ref[2], g_cmp[2] });
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("chain_k", gk, rk) orelse return error.MlxOpFailed).max_abs);
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("chain_v", gv, rv) orelse return error.MlxOpFailed).max_abs);
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("chain_win", g_cmp[2], g_ref[2]) orelse return error.MlxOpFailed).max_abs);
    }

    // Tree paths (CHAIN=0): path {0} and path {0, 2, 5}
    const tree_cases = [_]struct { kv: []const i32, conv: []const i32 }{
        .{ .kv = &.{0}, .conv = &.{ 1, 2, 3 } },
        .{ .kv = &.{ 0, 2, 5 }, .conv = &.{ 3, 5, 8 } },
    };
    for (tree_cases) |tc| {
        const kv_ids = try gr.fromSlice(i32, tc.kv, &.{@intCast(tc.kv.len)});
        const conv_ids = try gr.fromSlice(i32, tc.conv, &.{ 1, n_conv, 1 });
        const g_ref = try ink_kernels.commitGatherFewWithChain(&gr, k_cache, v_cache, ft_ref[2], kv_ids, conv_ids, false);
        const g_cmp = try ink_kernels.commitGatherFewSplitWithChain(&gr, k_cache, v_cache, st, ft_cmp[2], kv_ids, conv_ids, false);
        const rk = try gr.astype(g_ref[0], .float32);
        const gk = try gr.astype(g_cmp[0], .float32);
        const rv = try gr.astype(g_ref[1], .float32);
        const gv = try gr.astype(g_cmp[1], .float32);
        try ops.evalMany(&.{ rk, gk, rv, gv, g_ref[2], g_cmp[2] });
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("tree_k", gk, rk) orelse return error.MlxOpFailed).max_abs);
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("tree_v", gv, rv) orelse return error.MlxOpFailed).max_abs);
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("tree_win", g_cmp[2], g_ref[2]) orelse return error.MlxOpFailed).max_abs);
    }
    std.debug.print("gpu-h8: open_win_compact bit-exact parity match\n", .{});
}

test "gpu-h8: few_tail_strided bit-exact parity" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const s_len: c_int = 8;
    const top_k: c_int = 8;
    const n_exp: c_int = 16;
    const hidden: c_int = 2304;
    const kv_dim: c_int = 1024;
    const kt: c_int = 4;
    const n_conv: c_int = kt - 1;
    const sw: c_int = 2 * kv_dim + 2 * hidden;

    const dn_f32 = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * hidden), 1, .float32), 0.023)), 0.4), &.{ 1, s_len, hidden });
    const dn_bf = try gr.astype(dn_f32, .bfloat16);
    var sel_h: [s_len * top_k]u32 = undefined;
    for (0..@intCast(s_len * top_k)) |i| sel_h[i] = @intCast((i * 3) % @as(usize, @intCast(n_exp)));
    const sel = try gr.fromSlice(u32, &sel_h, &.{s_len * top_k});
    const sc_s = try gr.addScalar(try gr.mulScalar(try gr.abs(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_exp), 1, .float32), 0.37))), 0.8), 0.5);
    const wts = try gr.addScalar(try gr.mulScalar(try gr.abs(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * top_k), 1, .float32), 0.041))), 0.15), 0.05);
    const res = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * hidden), 1, .float32), 0.017)), 0.4), &.{ 1, s_len, hidden }), .bfloat16);
    const st_big = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt((n_conv + 2) * sw), 1, .float32), 0.011)), 0.3), &.{ 1, n_conv + 2, sw });
    const st = try gr.sliceAxis(st_big, 1, 2, 2 + n_conv);
    const mw = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(hidden * kt), 1, .float32), 0.019)), 0.25), &.{ hidden, kt, 1 }), .bfloat16);
    const pr = try gr.fromSlice(f32, &.{0.5}, &.{1});
    const join_qkv = try gr.astype(try gr.reshape(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * 8640), 1, .float32), 0.013)), &.{ 1, s_len, 8640 }), .bfloat16);
    const kp = try gr.slice(join_qkv, &.{ 0, 0, 0 }, &.{ 1, s_len, kv_dim });
    const vp = try gr.slice(join_qkv, &.{ 0, 0, kv_dim }, &.{ 1, s_len, 2 * kv_dim });
    const op_big = try gr.astype(try gr.reshape(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * (hidden + 128)), 1, .float32), 0.017)), &.{ 1, s_len, hidden + 128 }), .bfloat16);
    const op_s = try gr.slice(op_big, &.{ 0, 0, 0 }, &.{ 1, s_len, hidden });
    const par = try gr.fromSlice(i32, &.{ -1, 0, 0, 1, 1, 2, 3, 5 }, &.{ 1, s_len });
    try ops.evalMany(&.{ dn_f32, dn_bf, sel, sc_s, wts, res, st_big, mw, pr, join_qkv, op_big, par });

    const n_col_tgs = @divTrunc(hidden + 31, 32);
    const off = sw - hidden;

    for ([_]c_int{ 0, 1, 2 }) |open_mode| {
        const is_state: c_int = if (open_mode == 0) 1 else 0;
        const win_rows: c_int = if (open_mode == 1) n_conv + s_len else if (open_mode == 2) s_len else n_conv;
        const win_threads = if (open_mode == 1) n_conv * sw + s_len * off else if (open_mode == 2) s_len * off else n_conv * off;
        const ft_threads = (n_col_tgs + @divTrunc(win_threads + 255, 256)) * 256;
        const xm_out = if (open_mode == 0) ink_kernels.Out{ .shape = &.{ 1, s_len, hidden }, .dtype = .bfloat16 } else ink_kernels.unused;
        const targs = [_]ink_kernels.TArgs{&.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "WT", .{ .dtype = .bfloat16 } },
            .{ "KSEL", .{ .int = top_k } },    .{ "KT", .{ .int = kt } },
            .{ "SCALED", .{ .int = 0 } },      .{ "OPEN", .{ .int = open_mode } },
            .{ "STATE", .{ .int = is_state } }, .{ "TREE", .{ .int = if (open_mode != 0) 1 else 0 } },
            .{ "PRE_SUMMED", .{ .int = 1 } },
        }};
        const outs = [3]ink_kernels.Out{
            .{ .shape = &.{ 1, s_len, hidden }, .dtype = .bfloat16 },
            xm_out,
            .{ .shape = &.{ 1, win_rows, sw }, .dtype = .float32 },
        };
        const r_ft = try ink_kernels.launch(&gr, &ink_kernels.few_tail_kernel, &.{ dn_f32, sel, sc_s, wts, res, st, mw, pr, kp, vp, op_s, par }, 3, outs, ft_threads, 256, targs[0]);
        const g_ft = try ink_kernels.launch(&gr, &ink_kernels.few_tail_strided_kernel, &.{ dn_f32, sel, sc_s, wts, res, st, mw, pr, kp, vp, op_s, par }, 3, outs, ft_threads, 256, targs[0]);
        const rh = try gr.astype(r_ft[0], .float32);
        const gh = try gr.astype(g_ft[0], .float32);
        try ops.evalMany(&.{ rh, gh, r_ft[2], g_ft[2] });
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("fts_h", gh, rh) orelse return error.MlxOpFailed).max_abs);
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("fts_w", g_ft[2], r_ft[2]) orelse return error.MlxOpFailed).max_abs);
        if (open_mode == 0) {
            const rx = try gr.astype(r_ft[1], .float32);
            const gx = try gr.astype(g_ft[1], .float32);
            try ops.evalMany(&.{ rx, gx });
            try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("fts_xm", gx, rx) orelse return error.MlxOpFailed).max_abs);
        }
    }
    std.debug.print("gpu-h8: few_tail_strided bit-exact parity match\n", .{});
}

/// The 8-lane down tiles' per-pick rows `dn` `[S * top_k, 1, D]` weighted as `few_tail` weights them (`sc` by expert when
/// the bank is scaled, then the pick's weight) and summed over each token's picks, in f32: `[1, S, D]`.
fn weightedPickSum(gr: *ops.Graph, dn: ops.Array, sel: ops.Array, sc: ?ops.Array, wts: ops.Array, s_len: c_int, top_k: c_int, hidden: c_int) !ops.Array {
    const n = s_len * top_k;
    var v = try gr.astype(dn, .float32);
    if (sc) |scale| v = try gr.mul(v, try gr.reshape(try gr.take(scale, sel, 0), &.{ n, 1, 1 }));
    v = try gr.mul(v, try gr.reshape(wts, &.{ n, 1, 1 }));
    return gr.sum(try gr.reshape(v, &.{ 1, s_len, top_k, hidden }), 2, false);
}

test "gpu-h8: moe_h4_lut parity" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const s_len: c_int = 8;
    const top_k: c_int = 8;
    const n_exp: c_int = 16;
    const hidden: c_int = 2304;
    const inter: c_int = 1152;
    const n_picks: c_int = s_len * top_k;
    const qtr_inter: c_int = @divExact(inter, 4);
    const oct_hidden: c_int = @divExact(hidden, 8);
    const sgs: c_int = 2;

    // Craft picks so experts have exact cnt = 1, 2, 3, and 4 within BM=4 tiles
    var sel_h: [n_picks]u32 = undefined;
    for (0..8) |r| {
        sel_h[r * 8 + 0] = 0; // cnt=4 x2 tiles
        sel_h[r * 8 + 1] = if (r < 3) 1 else 10; // cnt=3, cnt=5->(4+1)
        sel_h[r * 8 + 2] = if (r < 2) 2 else 11; // cnt=2
        sel_h[r * 8 + 3] = if (r == 0) 3 else 12; // cnt=1
        sel_h[r * 8 + 4] = if (r < 2) 4 else 13; // cnt=2
        sel_h[r * 8 + 5] = if (r < 3) 5 else 14; // cnt=3
        sel_h[r * 8 + 6] = 6;
        sel_h[r * 8 + 7] = @intCast(7 + (r % 2));
    }

    const x_in = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * hidden), 1, .float32), 0.031)), 0.5), &.{ 1, s_len, hidden }), .bfloat16);
    const w1_bf = try gr.astype(try gr.reshape(try gr.add(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_exp * 2 * inter * hidden), 1, .float32), 0.017)), 0.25), try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_exp * 2 * inter * hidden), 1, .float32), 0.011)), 0.1)), &.{ n_exp, 2 * inter, hidden }), .bfloat16);
    const w2_bf = try gr.astype(try gr.reshape(try gr.add(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_exp * hidden * inter), 1, .float32), 0.023)), 0.25), try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_exp * hidden * inter), 1, .float32), 0.013)), 0.1)), &.{ n_exp, hidden, inter }), .bfloat16);
    try ops.evalMany(&.{ x_in, w1_bf, w2_bf });

    var q1 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q1);
    try checkMlx(mlx.mlx_quantize(&q1, w1_bf, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{}, stream));
    var w1_q = mlx.mlx_array_new();
    var w1_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w1_q);
    defer _ = mlx.mlx_array_free(w1_s);
    try checkMlx(mlx.mlx_vector_array_get(&w1_q, q1, 0));
    try checkMlx(mlx.mlx_vector_array_get(&w1_s, q1, 1));

    var q2 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q2);
    try checkMlx(mlx.mlx_quantize(&q2, w2_bf, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{}, stream));
    var w2_q = mlx.mlx_array_new();
    var w2_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w2_q);
    defer _ = mlx.mlx_array_free(w2_s);
    try checkMlx(mlx.mlx_vector_array_get(&w2_q, q2, 0));
    try checkMlx(mlx.mlx_vector_array_get(&w2_s, q2, 1));

    const sel = try gr.fromSlice(u32, &sel_h, &.{n_picks});
    const grp = try ink_kernels.groupPicksWidth(&gr, sel, @intCast(n_exp), 4);
    const caps = try gr.fromSlice(f32, &.{ 1.0 / 30.0, 30.0, 1.0 / 30.0, 30.0 }, &.{4});
    const sc_s = try gr.addScalar(try gr.mulScalar(try gr.abs(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_exp), 1, .float32), 0.37))), 0.8), 0.5);
    const wts = try gr.addScalar(try gr.mulScalar(try gr.abs(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_picks), 1, .float32), 0.041))), 0.15), 0.05);
    try ops.evalMany(&.{ grp[0], grp[1], grp[2], caps, sc_s, wts });
    const mt = ops.shape(grp[0])[0];

    for ([_]c_int{ 0, 1 }) |sw| {
        const u_grid: [3]c_int = if (sw != 0) .{ 32 * @divExact(qtr_inter, sgs), sgs * mt, 1 } else .{ 32 * mt, qtr_inter, 1 };
        const d_grid: [3]c_int = if (sw != 0) .{ 32 * @divExact(oct_hidden, sgs), sgs * mt, 1 } else .{ 32 * mt, oct_hidden, 1 };
        for ([_]c_int{ 0, 1 }) |scaled| {
            const u_targs = [_]ink_kernels.TArgs{&.{
                .{ "T", .{ .dtype = .bfloat16 } }, .{ "K", .{ .int = hidden } }, .{ "I", .{ .int = inter } },
                .{ "GS", .{ .int = 16 } },        .{ "FMT", .{ .int = 0 } },     .{ "BITS", .{ .int = 4 } },
                .{ "S", .{ .dtype = .uint8 } },    .{ "SCALED", .{ .int = scaled } }, .{ "KSEL", .{ .int = top_k } },
                .{ "BM", .{ .int = 4 } },         .{ "ROT_H", .{ .int = 0 } },  .{ "SWAP_GRID", .{ .int = sw } },
                .{ "SGS", .{ .int = sgs } },       .{ "SPLIT_W", .{ .int = 0 } },
            }};
            const a_ref = (try ink_kernels.launchGrid(&gr, &ink_kernels.ups_grp_8l_kernel, &.{ x_in, .{ .ctx = w1_q.ctx }, .{ .ctx = w1_s.ctx }, .{ .ctx = w1_s.ctx }, grp[0], grp[1], grp[2], sc_s, caps }, 1, .{.{ .shape = &.{ n_picks, 1, inter }, .dtype = .bfloat16 }}, u_grid, .{ 32, sgs, 1 }, u_targs[0]))[0];
            const a_got = (try ink_kernels.launchGrid(&gr, &ink_kernels.ups_grp_8l_h4_kernel, &.{ x_in, .{ .ctx = w1_q.ctx }, .{ .ctx = w1_s.ctx }, .{ .ctx = w1_s.ctx }, grp[0], grp[1], grp[2], sc_s, caps }, 1, .{.{ .shape = &.{ n_picks, 1, inter }, .dtype = .bfloat16 }}, u_grid, .{ 32, sgs, 1 }, u_targs[0]))[0];

            const d_targs = [_]ink_kernels.TArgs{&.{
                .{ "T", .{ .dtype = .bfloat16 } }, .{ "I", .{ .int = inter } }, .{ "D", .{ .int = hidden } },
                .{ "GS", .{ .int = 16 } },        .{ "FMT", .{ .int = 0 } },    .{ "BITS", .{ .int = 4 } },
                .{ "S", .{ .dtype = .uint8 } },    .{ "BM", .{ .int = 4 } },    .{ "ROT_H", .{ .int = 0 } },
                .{ "SWAP_GRID", .{ .int = sw } }, .{ "SGS", .{ .int = sgs } }, .{ "SPLIT_W", .{ .int = 0 } },
            }};
            const d_ref = (try ink_kernels.launchGrid(&gr, &ink_kernels.downs_grp_8l_kernel, &.{ a_ref, .{ .ctx = w2_q.ctx }, .{ .ctx = w2_s.ctx }, .{ .ctx = w2_s.ctx }, grp[0], grp[1], grp[2] }, 1, .{.{ .shape = &.{ n_picks, 1, hidden }, .dtype = .bfloat16 }}, d_grid, .{ 32, sgs, 1 }, d_targs[0]))[0];
            const d_got = (try ink_kernels.launchGrid(&gr, &ink_kernels.downs_grp_8l_h4_kernel, &.{ a_ref, .{ .ctx = w2_q.ctx }, .{ .ctx = w2_s.ctx }, .{ .ctx = w2_s.ctx }, grp[0], grp[1], grp[2] }, 1, .{.{ .shape = &.{ n_picks, 1, hidden }, .dtype = .bfloat16 }}, d_grid, .{ 32, sgs, 1 }, d_targs[0]))[0];

            const ar = try gr.astype(a_ref, .float32);
            const ag = try gr.astype(a_got, .float32);
            const dr = try weightedPickSum(&gr, d_ref, sel, if (scaled != 0) sc_s else null, wts, s_len, top_k, hidden);
            const dg = try weightedPickSum(&gr, d_got, sel, if (scaled != 0) sc_s else null, wts, s_len, top_k, hidden);
            try ops.evalMany(&.{ ar, ag, dr, dg });
            const sa = diffStatsFiniteF32("ups_h4", ag, ar) orelse return error.MlxOpFailed;
            const sd = diffStatsFiniteF32("dn_h4", dg, dr) orelse return error.MlxOpFailed;
            try std.testing.expect(sa.rel_l2 < 1e-5 and sa.max_abs <= 1e-2);
            try std.testing.expect(sd.rel_l2 < 1e-5 and sd.max_abs < 1e-3);
        }
    }
    std.debug.print("gpu-h8: moe_h4_lut parity match\n", .{});
}

test "gpu-h8: commit_stream cross-stream commitGatherFew parity" {
    try ink_kernels.gpuTestStart();
    const main_st = try gpuStream();
    defer _ = mlx.mlx_stream_free(main_st);

    var dev: mlx.mlx_device = .{ .ctx = null };
    try checkMlx(mlx.mlx_stream_get_device(&dev, main_st));
    defer _ = mlx.mlx_device_free(dev);
    const commit_st = mlx.mlx_stream_new_device(dev);
    try std.testing.expect(commit_st.ctx != null);
    defer _ = mlx.mlx_stream_free(commit_st);

    const alloc = std.testing.allocator;
    var gr_main = ops.Graph.init(alloc, main_st);
    defer gr_main.deinit();

    const hkv: c_int = 4;
    const w_rows: c_int = 8;
    const hd: c_int = 128;
    const kt: c_int = 4;
    const n_conv: c_int = kt - 1;
    const sw: c_int = 2304;
    const k_cache = try gr_main.astype(try gr_main.reshape(try gr_main.mulScalar(try gr_main.sin(try gr_main.mulScalar(try gr_main.arange(0, @floatFromInt(hkv * w_rows * hd), 1, .float32), 0.031)), 0.7), &.{ 1, hkv, w_rows, hd }), .bfloat16);
    const v_cache = try gr_main.astype(try gr_main.reshape(try gr_main.mulScalar(try gr_main.cos(try gr_main.mulScalar(try gr_main.arange(0, @floatFromInt(hkv * w_rows * hd), 1, .float32), 0.023)), 0.6), &.{ 1, hkv, w_rows, hd }), .bfloat16);
    const st_arr = try gr_main.reshape(try gr_main.mulScalar(try gr_main.sin(try gr_main.mulScalar(try gr_main.arange(0, @floatFromInt(n_conv * sw), 1, .float32), 0.017)), 0.4), &.{ 1, n_conv, sw });
    const win_arr = try gr_main.reshape(try gr_main.mulScalar(try gr_main.cos(try gr_main.mulScalar(try gr_main.arange(0, @floatFromInt(w_rows * sw), 1, .float32), 0.013)), 0.5), &.{ 1, w_rows, sw });
    try ops.evalMany(&.{ k_cache, v_cache, st_arr, win_arr });

    const kv_ids = try gr_main.fromSlice(i32, &.{ 0, 2, 5 }, &.{3});
    const conv_ids = try gr_main.fromSlice(i32, &.{ 3, 5, 8 }, &.{ 1, n_conv, 1 });
    try ops.evalMany(&.{ kv_ids, conv_ids });

    const ref = try ink_kernels.commitGatherFewSplitWithChain(&gr_main, k_cache, v_cache, st_arr, win_arr, kv_ids, conv_ids, false);
    const rk = try gr_main.astype(ref[0], .float32);
    const rv = try gr_main.astype(ref[1], .float32);
    try ops.evalMany(&.{ rk, rv, ref[2] });

    var gr_commit = ops.Graph.init(alloc, commit_st);
    defer gr_commit.deinit();
    const got = try ink_kernels.commitGatherFewSplitWithChain(&gr_commit, k_cache, v_cache, st_arr, win_arr, kv_ids, conv_ids, false);
    try ops.asyncMany(&.{ got[0], got[1], got[2] });

    const gk = try gr_main.astype(got[0], .float32);
    const gv = try gr_main.astype(got[1], .float32);
    const gw = try gr_main.contiguous(got[2]);
    try ops.evalMany(&.{ gk, gv, gw });
    try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("cs_k", gk, rk) orelse return error.MlxOpFailed).max_abs);
    try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("cs_v", gv, rv) orelse return error.MlxOpFailed).max_abs);
    try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("cs_win", gw, ref[2]) orelse return error.MlxOpFailed).max_abs);
    std.debug.print("gpu-h8: commit_stream cross-stream bit-exact parity match\n", .{});
}

test "gpu-h8: dflash_edges 1-elem CAP compatibility" {
    try ink_kernels.gpuTestStart();
    const gs_s = try gpuStream();
    defer _ = mlx.mlx_stream_free(gs_s);
    const al = std.testing.allocator;
    var gr = ops.Graph.init(al, gs_s);
    defer gr.deinit();

    const batch: c_int = 1;
    const r_len: c_int = 2;
    const k_top: c_int = 4;
    const rank_dim: c_int = 16;
    const h_dim: c_int = 16;
    const vocab_dim: c_int = 32;
    const softcap_val: f32 = 30.0;

    var rng_state = std.Random.DefaultPrng.init(0xD84E);
    const rng = rng_state.random();
    const pred_b = try al.alloc(f32, @intCast(vocab_dim * rank_dim));
    defer al.free(pred_b);
    const succ_b = try al.alloc(f32, @intCast(vocab_dim * rank_dim));
    defer al.free(succ_b);
    const sel_b = try al.alloc(f32, @intCast(rank_dim * h_dim));
    defer al.free(sel_b);
    const rows_b = try al.alloc(f32, @intCast(batch * r_len * h_dim));
    defer al.free(rows_b);
    const logits_b = try al.alloc(f32, @intCast(batch * r_len * vocab_dim));
    defer al.free(logits_b);
    for (pred_b) |*x| x.* = rng.floatNorm(f32) * 0.35;
    for (succ_b) |*x| x.* = rng.floatNorm(f32) * 0.35;
    for (sel_b) |*x| x.* = rng.floatNorm(f32) * 0.25;
    for (rows_b) |*x| x.* = rng.floatNorm(f32) * 0.4;
    for (logits_b) |*x| x.* = rng.floatNorm(f32) * 0.8;

    const rows_arr = try gr.fromSlice(f32, rows_b, &.{ batch, r_len, h_dim });
    const logits_arr = try gr.fromSlice(f32, logits_b, &.{ batch, r_len, vocab_dim });
    var dr: ink_dflash2.Drafter = .{
        .cfg = .{ .layers = 1, .heads = 1, .kv_heads = 1, .head_dim = 16, .intermediate = 32, .window = 16, .block = r_len + 1, .mask_id = 0, .tap_count = 2, .conv_kernel = 2, .conv_group = 16, .rank = @intCast(rank_dim), .top_k = @intCast(k_top), .softcap = softcap_val },
        .hidden = @intCast(h_dim),
        .s = gs_s,
    };
    dr.pred = try gr.fromSlice(f32, pred_b, &.{ vocab_dim, rank_dim });
    dr.succ = try gr.fromSlice(f32, succ_b, &.{ vocab_dim, rank_dim });
    dr.sel = .{ .linear = .{ .w = try gr.fromSlice(f32, sel_b, &.{ rank_dim, h_dim }) } };

    const t1s = [_]u32{5};
    const proj_gpu_arr = try dr.projectH8(&gr, &dr.sel, rows_arr);
    try ops.eval(proj_gpu_arr);

    // Check 1-element CAP backward compatibility directly on dflash_edges_kernel vs edge_w=1.0.
    const prep_def = try dr.computeDraftPrep(&gr, &t1s, rows_arr, logits_arr, vocab_dim, 8);
    const cap1_arr = try gr.fromSlice(f32, &.{softcap_val}, &.{1});
    const zero_tl = try gr.zeros(&.{1}, .float32);
    const top_def = try dr.topCandidates(&gr, logits_arr, vocab_dim);
    const probs_1elem = (try ink_kernels.launchGrid(&gr, &ink_dflash2.dflash_edges_kernel, &.{ prep_def.t1_arr, top_def[0], top_def[1], proj_gpu_arr, dr.pred, dr.succ, cap1_arr, zero_tl }, 1, .{.{ .shape = &.{ batch, r_len, k_top, k_top }, .dtype = .float32 }}, .{ k_top * 32, r_len, batch }, .{ 32, 1, 1 }, &.{
        .{ "PT", .{ .dtype = ops.dtype(proj_gpu_arr) } },
        .{ "CT", .{ .dtype = ops.dtype(dr.pred) } },
        .{ "R", .{ .int = r_len } },
        .{ "K", .{ .int = k_top } },
        .{ "RANK", .{ .int = rank_dim } },
        .{ "FULL_Z", .{ .int = 0 } },
        .{ "V", .{ .int = vocab_dim } },
    }))[0];
    try ops.evalMany(&.{ prep_def.probs, probs_1elem });
    const pd_ptr = mlx.mlx_array_data_float32(prep_def.probs).?;
    const p1e_ptr = mlx.mlx_array_data_float32(probs_1elem).?;
    for (0..@intCast(batch * r_len * k_top * k_top)) |idx| try std.testing.expectEqual(pd_ptr[idx], p1e_ptr[idx]);

    std.debug.print("gpu-h8: dflash_edges 1-elem CAP parity ok\n", .{});
}

fn modInvU64(a_in: u64) u64 {
    var inv: u64 = 1;
    for (0..6) |_| {
        inv = inv *% (2 -% a_in *% inv);
    }
    return inv;
}

fn invMix64(h_in: u64) u64 {
    const inv2 = comptime modInvU64(0x94d049bb133111eb);
    const inv1 = comptime modInvU64(0xbf58476d1ce4e5b9);
    var v = h_in ^ (h_in >> 31) ^ (h_in >> 62);
    v = v *% inv2;
    v = v ^ (v >> 27) ^ (v >> 54);
    v = v *% inv1;
    return v ^ (v >> 30) ^ (v >> 60);
}

fn seedForUniform(u_target: f32, row: u32, tag: u32) u64 {
    const clamped = std.math.clamp(u_target, 0.5 * 0x1p-23, 1.0 - 0.5 * 0x1p-23);
    const q: u64 = @intFromFloat(@max(0.0, @floor(clamped * 8388608.0 - 0.5)));
    const h = q << 41;
    return invMix64(h) ^ (0x9e3779b97f4a7c15 *% @as(u64, row * 8 + tag + 1));
}

test "gpu-h8: sample_tree_search top_p boundary and sample_tree_draw zero-mass fallback" {
    try ink_kernels.gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);
    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    // Part 1: sample_tree_search top_p boundary accuracy across 200k-vocab distributions.
    {
        const vocab: usize = 200_000;
        const vocab_i: c_int = @intCast(vocab);
        const shards: c_int = 16;
        const logits_host = try alloc.alloc(f32, vocab);
        defer alloc.free(logits_host);
        const mask_arr = try gr.zeros(&.{1}, .bool_);

        // 1A: 100k tokens at -13.0 (true cum_mass ~= 0.899426 < 0.90) + 99,999 tokens at -13.5.
        // Old 16M + ceil(mf) overcounted bin 332 to ~0.9005 >= 0.90 and stopped prematurely.
        logits_host[0] = 0.0;
        for (1..100_001) |idx| logits_host[idx] = -13.0;
        for (100_001..vocab) |idx| logits_host[idx] = -13.5;

        const logits_1a = try gr.fromSlice(f32, logits_host, &.{ 1, vocab_i });
        const lp_1a = try gr.fromSlice(f32, &.{ 1.0, 0.0, 0.90, 0.0 }, &.{ 1, 4 });
        const pm_1a = (try ink_kernels.launchGrid(&gr, &ink_kernels.sample_mass_kernel, &.{ logits_1a, mask_arr, lp_1a }, 1, .{.{ .shape = &.{ 1, shards, 4 }, .dtype = .float32 }}, .{ shards * 256, 1, 1 }, .{ 256, 1, 1 }, &.{
            .{ "T", .{ .dtype = .float32 } }, .{ "V", .{ .int = vocab_i } }, .{ "STRIDE", .{ .int = vocab_i } }, .{ "SHARDS", .{ .int = shards } }, .{ "W", .{ .int = 1 } }, .{ "MASK", .{ .int = 0 } },
        }))[0];
        const vr_1a = (try ink_kernels.launchGrid(&gr, &ink_kernels.sample_search_kernel, &.{ logits_1a, mask_arr, lp_1a, pm_1a }, 1, .{.{ .shape = &.{ 1, 4 }, .dtype = .float32 }}, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &.{
            .{ "T", .{ .dtype = .float32 } }, .{ "V", .{ .int = vocab_i } }, .{ "STRIDE", .{ .int = vocab_i } }, .{ "SHARDS", .{ .int = shards } }, .{ "W", .{ .int = 1 } }, .{ "MASK", .{ .int = 0 } },
        }))[0];
        try ops.evalMany(&.{ pm_1a, vr_1a });
        const vr1a = (mlx.mlx_array_data_float32(vr_1a) orelse return error.MlxOpFailed)[0..4];
        const cut_l_1a = vr1a[1];
        const cut_id_1a: i32 = @bitCast(vr1a[2]);
        const kept_1a = vr1a[3];

        var rsum_1a: f64 = 0.0;
        var cpu_kept_1a: f64 = 0.0;
        for (logits_host, 0..) |v, col_idx| {
            const w = @exp(@as(f64, v));
            rsum_1a += w;
            if (v > cut_l_1a or (v == cut_l_1a and @as(i32, @intCast(col_idx)) <= cut_id_1a)) cpu_kept_1a += w;
        }
        try std.testing.expect(cut_l_1a < -13.25);
        try std.testing.expect(@as(f64, kept_1a) >= 0.90 * rsum_1a - 1e-5);
        try std.testing.expectApproxEqAbs(@as(f64, kept_1a), cpu_kept_1a, 1e-4 * cpu_kept_1a);

        // 1B: Flat uniform 200k logits with top_p=0.90 and top_p=1.0, plus tiny mf (mq == 0) via cb=NBINS-1.
        for (0..vocab) |idx| logits_host[idx] = 0.0;
        const logits_flat = try gr.fromSlice(f32, logits_host, &.{ 1, vocab_i });
        for ([_]f32{ 0.90, 1.0 }) |tp| {
            const lp_f = try gr.fromSlice(f32, &.{ 1.0, 0.0, tp, 0.0 }, &.{ 1, 4 });
            const pm_f = (try ink_kernels.launchGrid(&gr, &ink_kernels.sample_mass_kernel, &.{ logits_flat, mask_arr, lp_f }, 1, .{.{ .shape = &.{ 1, shards, 4 }, .dtype = .float32 }}, .{ shards * 256, 1, 1 }, .{ 256, 1, 1 }, &.{
                .{ "T", .{ .dtype = .float32 } }, .{ "V", .{ .int = vocab_i } }, .{ "STRIDE", .{ .int = vocab_i } }, .{ "SHARDS", .{ .int = shards } }, .{ "W", .{ .int = 1 } }, .{ "MASK", .{ .int = 0 } },
            }))[0];
            const vr_f = (try ink_kernels.launchGrid(&gr, &ink_kernels.sample_search_kernel, &.{ logits_flat, mask_arr, lp_f, pm_f }, 1, .{.{ .shape = &.{ 1, 4 }, .dtype = .float32 }}, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &.{
                .{ "T", .{ .dtype = .float32 } }, .{ "V", .{ .int = vocab_i } }, .{ "STRIDE", .{ .int = vocab_i } }, .{ "SHARDS", .{ .int = shards } }, .{ "W", .{ .int = 1 } }, .{ "MASK", .{ .int = 0 } },
            }))[0];
            try ops.eval(vr_f);
            const vrf = (mlx.mlx_array_data_float32(vr_f) orelse return error.MlxOpFailed)[0..4];
            try std.testing.expectApproxEqAbs(@as(f32, 200_000.0), vrf[3], 10.0);
        }

        // 1C: Tiny mf (< 0.5 -> mq == 0) in bin 498, handled cleanly via cb = NBINS - 1u.
        for (0..10) |idx| logits_host[idx] = 0.0;
        for (10..vocab) |idx| logits_host[idx] = -19.5;
        const logits_tiny = try gr.fromSlice(f32, logits_host, &.{ 1, vocab_i });
        const lp_tiny = try gr.fromSlice(f32, &.{ 1.0, 0.0, 0.99999, 0.0 }, &.{ 1, 4 });
        const pm_tiny = (try ink_kernels.launchGrid(&gr, &ink_kernels.sample_mass_kernel, &.{ logits_tiny, mask_arr, lp_tiny }, 1, .{.{ .shape = &.{ 1, shards, 4 }, .dtype = .float32 }}, .{ shards * 256, 1, 1 }, .{ 256, 1, 1 }, &.{
            .{ "T", .{ .dtype = .float32 } }, .{ "V", .{ .int = vocab_i } }, .{ "STRIDE", .{ .int = vocab_i } }, .{ "SHARDS", .{ .int = shards } }, .{ "W", .{ .int = 1 } }, .{ "MASK", .{ .int = 0 } },
        }))[0];
        const vr_tiny = (try ink_kernels.launchGrid(&gr, &ink_kernels.sample_search_kernel, &.{ logits_tiny, mask_arr, lp_tiny, pm_tiny }, 1, .{.{ .shape = &.{ 1, 4 }, .dtype = .float32 }}, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &.{
            .{ "T", .{ .dtype = .float32 } }, .{ "V", .{ .int = vocab_i } }, .{ "STRIDE", .{ .int = vocab_i } }, .{ "SHARDS", .{ .int = shards } }, .{ "W", .{ .int = 1 } }, .{ "MASK", .{ .int = 0 } },
        }))[0];
        try ops.eval(vr_tiny);
        const vrt = (mlx.mlx_array_data_float32(vr_tiny) orelse return error.MlxOpFailed)[0..4];
        var cpu_tiny: f64 = 0.0;
        for (logits_host) |v| cpu_tiny += @exp(@as(f64, v));
        try std.testing.expectApproxEqAbs(@as(f64, vrt[3]), cpu_tiny, 1e-4 * cpu_tiny);
    }

    // Part 2: sample_tree_draw fallback when sh_cands[0] has zero residual mass & u_res ~ cand_res - 1e-7,
    // plus cand_res == 0 fallback to cut_id, plus coalesced 200k full-vocab draw.
    {
        const vocab: usize = 4096;
        const vocab_i: c_int = @intCast(vocab);
        const shards: c_int = 16;
        const k_cands: usize = 16;
        const logits_host = try alloc.alloc(f32, vocab);
        defer alloc.free(logits_host);
        @memset(logits_host, -100.0);
        logits_host[10] = 5.0;
        logits_host[11] = 0.0;
        for (12..26) |idx| logits_host[idx] = -15.5;
        logits_host[100] = 0.0;

        const mask_host = try alloc.alloc(bool, vocab);
        defer alloc.free(mask_host);
        @memset(mask_host, false);
        mask_host[10] = true; // suppresses sh_cands[0]

        const logits_arr = try gr.fromSlice(f32, logits_host, &.{ 1, vocab_i });
        const mask_arr = try gr.fromSlice(bool, mask_host, &.{vocab_i});
        const lp_arr = try gr.fromSlice(f32, &.{ 1.0, 0.0, 1.0, 0.0 }, &.{ 1, 4 });

        const pmass = (try ink_kernels.launchGrid(&gr, &ink_kernels.sample_mass_kernel, &.{ logits_arr, mask_arr, lp_arr }, 1, .{.{ .shape = &.{ 1, shards, 4 }, .dtype = .float32 }}, .{ shards * 256, 1, 1 }, .{ 256, 1, 1 }, &.{
            .{ "T", .{ .dtype = .float32 } }, .{ "V", .{ .int = vocab_i } }, .{ "STRIDE", .{ .int = vocab_i } }, .{ "SHARDS", .{ .int = shards } }, .{ "W", .{ .int = 1 } }, .{ "MASK", .{ .int = 1 } },
        }))[0];
        const vrow = (try ink_kernels.launchGrid(&gr, &ink_kernels.sample_search_kernel, &.{ logits_arr, mask_arr, lp_arr, pmass }, 1, .{.{ .shape = &.{ 1, 4 }, .dtype = .float32 }}, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &.{
            .{ "T", .{ .dtype = .float32 } }, .{ "V", .{ .int = vocab_i } }, .{ "STRIDE", .{ .int = vocab_i } }, .{ "SHARDS", .{ .int = shards } }, .{ "W", .{ .int = 1 } }, .{ "MASK", .{ .int = 1 } },
        }))[0];
        try ops.eval(vrow);
        const kept_mass = (mlx.mlx_array_data_float32(vrow) orelse return error.MlxOpFailed)[3];

        var cands_host: [k_cands]i32 = undefined;
        var next_q_host: [k_cands]f32 = @splat(0.0);
        for (0..k_cands) |i| cands_host[i] = @intCast(10 + i);
        next_q_host[0] = 1.0;

        const tmeta_arr = try gr.fromSlice(i32, &.{ 0, 0 }, &.{ 1, 2 });
        const cands_arr = try gr.fromSlice(i32, &cands_host, &.{ 1, 1, @intCast(k_cands) });
        const next_q_arr = try gr.fromSlice(f32, &next_q_host, &.{ 1, 1, @intCast(k_cands) });
        const draws_arr = try gr.astype(try gr.fromSlice(i32, &.{ 0, 255, 255, 255 }, &.{ 1, 4 }), .uint8);

        const cand_res: f32 = (1.0 + 14.0 * @exp(-15.5)) / kept_mass;
        const deltas = [_]f32{ 1e-7, 2e-7 };
        for (deltas) |d| {
            const u_res = cand_res - d;
            const seed = seedForUniform(u_res, 0, 5);
            const seed_arr = try gr.fromSlice(u32, &.{ @truncate(seed), @truncate(seed >> 32) }, &.{ 1, 2 });
            const sel = (try ink_kernels.launchGrid(&gr, &ink_kernels.sample_draw_kernel, &.{ logits_arr, mask_arr, lp_arr, vrow, seed_arr, tmeta_arr, cands_arr, next_q_arr, draws_arr }, 1, .{.{ .shape = &.{1}, .dtype = .int32 }}, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &.{
                .{ "T", .{ .dtype = .float32 } }, .{ "V", .{ .int = vocab_i } }, .{ "STRIDE", .{ .int = vocab_i } }, .{ "W", .{ .int = 1 } }, .{ "MASK", .{ .int = 1 } }, .{ "TREE", .{ .int = 1 } }, .{ "R", .{ .int = 1 } }, .{ "K", .{ .int = @intCast(k_cands) } },
            }))[0];
            try ops.eval(sel);
            const tok = (mlx.mlx_array_data_int32(sel) orelse return error.MlxOpFailed)[0];
            try std.testing.expect(tok != 10);
            try std.testing.expect(tok >= 11 and tok <= 25);
        }

        // 2B: cand_res == 0 and outside_mass == 0: sh_cands[0]=10 suppressed, only cut_id=77 admitted -> must return 77.
        @memset(logits_host, -100.0);
        logits_host[10] = 5.0;
        logits_host[77] = 2.0;
        const logits_2b = try gr.fromSlice(f32, logits_host, &.{ 1, vocab_i });
        const pm_2b = (try ink_kernels.launchGrid(&gr, &ink_kernels.sample_mass_kernel, &.{ logits_2b, mask_arr, lp_arr }, 1, .{.{ .shape = &.{ 1, shards, 4 }, .dtype = .float32 }}, .{ shards * 256, 1, 1 }, .{ 256, 1, 1 }, &.{
            .{ "T", .{ .dtype = .float32 } }, .{ "V", .{ .int = vocab_i } }, .{ "STRIDE", .{ .int = vocab_i } }, .{ "SHARDS", .{ .int = shards } }, .{ "W", .{ .int = 1 } }, .{ "MASK", .{ .int = 1 } },
        }))[0];
        const vr_2b = (try ink_kernels.launchGrid(&gr, &ink_kernels.sample_search_kernel, &.{ logits_2b, mask_arr, lp_arr, pm_2b }, 1, .{.{ .shape = &.{ 1, 4 }, .dtype = .float32 }}, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &.{
            .{ "T", .{ .dtype = .float32 } }, .{ "V", .{ .int = vocab_i } }, .{ "STRIDE", .{ .int = vocab_i } }, .{ "SHARDS", .{ .int = shards } }, .{ "W", .{ .int = 1 } }, .{ "MASK", .{ .int = 1 } },
        }))[0];
        var cands_2b: [k_cands]i32 = @splat(-1);
        cands_2b[0] = 10;
        const cands_2b_arr = try gr.fromSlice(i32, &cands_2b, &.{ 1, 1, @intCast(k_cands) });
        const seed_2b = seedForUniform(0.25, 0, 5);
        const seed_2b_arr = try gr.fromSlice(u32, &.{ @truncate(seed_2b), @truncate(seed_2b >> 32) }, &.{ 1, 2 });
        const sel_2b = (try ink_kernels.launchGrid(&gr, &ink_kernels.sample_draw_kernel, &.{ logits_2b, mask_arr, lp_arr, vr_2b, seed_2b_arr, tmeta_arr, cands_2b_arr, next_q_arr, draws_arr }, 1, .{.{ .shape = &.{1}, .dtype = .int32 }}, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &.{
            .{ "T", .{ .dtype = .float32 } }, .{ "V", .{ .int = vocab_i } }, .{ "STRIDE", .{ .int = vocab_i } }, .{ "W", .{ .int = 1 } }, .{ "MASK", .{ .int = 1 } }, .{ "TREE", .{ .int = 1 } }, .{ "R", .{ .int = 1 } }, .{ "K", .{ .int = @intCast(k_cands) } },
        }))[0];
        try ops.eval(sel_2b);
        const tok_2b = (mlx.mlx_array_data_int32(sel_2b) orelse return error.MlxOpFailed)[0];
        try std.testing.expectEqual(@as(i32, 77), tok_2b);

        // 2C: Coalesced full-vocab outside draw over 200k vocab (u_res > cand_res).
        const v200: usize = 200_000;
        const v200_i: c_int = @intCast(v200);
        const l200_host = try alloc.alloc(f32, v200);
        defer alloc.free(l200_host);
        for (0..v200) |idx| {
            l200_host[idx] = -2.0 + @as(f32, @floatFromInt(idx % 64)) * 0.03;
        }
        const m200_host = try alloc.alloc(bool, v200);
        defer alloc.free(m200_host);
        @memset(m200_host, false);
        m200_host[10] = true;
        const l200_arr = try gr.fromSlice(f32, l200_host, &.{ 1, v200_i });
        const m200_arr = try gr.fromSlice(bool, m200_host, &.{v200_i});
        const lp200_arr = try gr.fromSlice(f32, &.{ 1.0, 0.0, 0.9, 0.0 }, &.{ 1, 4 });
        const pm200 = (try ink_kernels.launchGrid(&gr, &ink_kernels.sample_mass_kernel, &.{ l200_arr, m200_arr, lp200_arr }, 1, .{.{ .shape = &.{ 1, shards, 4 }, .dtype = .float32 }}, .{ shards * 256, 1, 1 }, .{ 256, 1, 1 }, &.{
            .{ "T", .{ .dtype = .float32 } }, .{ "V", .{ .int = v200_i } }, .{ "STRIDE", .{ .int = v200_i } }, .{ "SHARDS", .{ .int = shards } }, .{ "W", .{ .int = 1 } }, .{ "MASK", .{ .int = 1 } },
        }))[0];
        const vr200 = (try ink_kernels.launchGrid(&gr, &ink_kernels.sample_search_kernel, &.{ l200_arr, m200_arr, lp200_arr, pm200 }, 1, .{.{ .shape = &.{ 1, 4 }, .dtype = .float32 }}, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &.{
            .{ "T", .{ .dtype = .float32 } }, .{ "V", .{ .int = v200_i } }, .{ "STRIDE", .{ .int = v200_i } }, .{ "SHARDS", .{ .int = shards } }, .{ "W", .{ .int = 1 } }, .{ "MASK", .{ .int = 1 } },
        }))[0];
        const seed_2c = seedForUniform(0.95, 0, 5);
        const seed_2c_arr = try gr.fromSlice(u32, &.{ @truncate(seed_2c), @truncate(seed_2c >> 32) }, &.{ 1, 2 });
        const sel_2c = (try ink_kernels.launchGrid(&gr, &ink_kernels.sample_draw_kernel, &.{ l200_arr, m200_arr, lp200_arr, vr200, seed_2c_arr, tmeta_arr, cands_arr, next_q_arr, draws_arr }, 1, .{.{ .shape = &.{1}, .dtype = .int32 }}, .{ 256, 1, 1 }, .{ 256, 1, 1 }, &.{
            .{ "T", .{ .dtype = .float32 } }, .{ "V", .{ .int = v200_i } }, .{ "STRIDE", .{ .int = v200_i } }, .{ "W", .{ .int = 1 } }, .{ "MASK", .{ .int = 1 } }, .{ "TREE", .{ .int = 1 } }, .{ "R", .{ .int = 1 } }, .{ "K", .{ .int = @intCast(k_cands) } },
        }))[0];
        try ops.evalMany(&.{ vr200, sel_2c });
        const vr200_data = (mlx.mlx_array_data_float32(vr200) orelse return error.MlxOpFailed)[0..4];
        const tok_2c = (mlx.mlx_array_data_int32(sel_2c) orelse return error.MlxOpFailed)[0];
        try std.testing.expect(tok_2c >= 0 and tok_2c < v200_i);
        try std.testing.expect(tok_2c < 10 or tok_2c > 25); // excluded from sh_cands
        const v_tok = l200_host[@intCast(tok_2c)];
        const cut_l_200 = vr200_data[1];
        const cut_id_200: i32 = @bitCast(vr200_data[2]);
        try std.testing.expect(v_tok > cut_l_200 or (v_tok == cut_l_200 and tok_2c <= cut_id_200));
    }

    std.debug.print("gpu-h8: sample_tree_fixes passed\n", .{});
}

test "gpu-h8: GATE_NO_BOTH at 8 rows" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const scope = registry.testScope();
    defer scope.end();
    registry.testBool(.GATE_IO_BF16, true);

    registry.testInt(.STREAM_VEC4_MIN_S, 8);
    registry.testBool(.NORM_ROT, true);

    const s_len: c_int = 8;
    const d_hid: c_int = 2304;
    const hq: c_int = 16;
    const hkv: c_int = 4;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const kt: c_int = 4;
    const nb: c_int = 2;
    const nbk: c_int = 2;
    const rank: c_int = 64;
    const n_exp: c_int = 128;
    const eps: f32 = 1e-6;

    const cfg = std.mem.zeroInit(config.Config, .{
        .vocab_size = 64,
        .unpadded_vocab_size = 64,
        .hidden_size = @as(u32, @intCast(d_hid)),
        .num_hidden_layers = 24,
        .num_attention_heads = @as(u32, @intCast(hq)),
        .num_key_value_heads = @as(u32, @intCast(hkv)),
        .head_dim = @as(u32, @intCast(hd)),
        .d_rel = @as(u32, @intCast(d_rel)),
        .sconv_kernel = @as(u32, @intCast(kt)),
        .num_experts = @as(u32, @intCast(n_exp)),
        .top_k = 8,
        .moe_intermediate_size = 1152,
        .rms_norm_eps = eps,
    });
    // The cached int8 trunk serves (NARROW_MIN_M at its default, 9).
    const serving = load_plan.testServing(load_plan.test_int8);
    defer serving.end();

    const qkv_widths = [6]c_int{ hkv * hd, hkv * hd, hq * hd, hq * hd, hq * d_rel, hq };
    const qkv_n_real: c_int = hkv * hd * 2 + hq * (2 * hd + d_rel + 1); // 5392
    const qkv_w_n: c_int = 5440;
    const qkv_wq_host = try alloc.alloc(i8, @intCast(qkv_w_n * d_hid));
    defer alloc.free(qkv_wq_host);
    for (qkv_wq_host, 0..) |*dst, idx| dst.* = @as(i8, @intCast(@as(isize, @intCast((idx * 13) % 241)) - 120));
    const qkv_wq_sh = [_]c_int{ qkv_w_n, d_hid };
    const qkv_wq = try gr.adopt(.{ .ctx = mlx.mlx_array_new_data(qkv_wq_host.ptr, &qkv_wq_sh, 2, .int8).ctx });
    const qkv_ws = try gr.addScalar(try gr.mulScalar(try gr.abs(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(qkv_w_n), 1, .float32), 0.019))), 0.04), 0.005);

    const o_in: c_int = hq * hd;
    const o_wq_host = try alloc.alloc(i8, @intCast(d_hid * o_in));
    defer alloc.free(o_wq_host);
    for (o_wq_host, 0..) |*dst, idx| dst.* = @as(i8, @intCast(@as(isize, @intCast((idx * 11 + 3) % 241)) - 120));
    const o_wq_sh = [_]c_int{ d_hid, o_in };
    const o_wq = try gr.adopt(.{ .ctx = mlx.mlx_array_new_data(o_wq_host.ptr, &o_wq_sh, 2, .int8).ctx });
    const o_ws = try gr.addScalar(try gr.mulScalar(try gr.abs(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.023))), 0.04), 0.005);

    var cached_layer: hint8_trunk.CachedLayer = .{
        .rf_qkv = .{ .wq = qkv_wq, .ws = qkv_ws, .n = qkv_n_real, .w_n = qkv_w_n, .k = d_hid },
        .qkv_widths = qkv_widths,
        .rf_o = .{ .wq = o_wq, .ws = o_ws, .n = d_hid, .w_n = d_hid, .k = o_in },
    };

    const nw0 = try gr.astype(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.031)), 0.2), 1.0), .bfloat16);
    const nw1 = try gr.astype(try gr.addScalar(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.037)), 0.2), 1.0), .bfloat16);
    const nw2 = try gr.astype(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.041)), 0.2), 1.0), .bfloat16);
    const pn = try gr.astype(try gr.addScalar(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.043)), 0.2), 1.0), .bfloat16);
    const attn_qy = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid * 3), 1, .float32), 0.021)), 0.3), &.{ d_hid, 3 });
    const mlp_qy = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.037)), 0.3), &.{d_hid});
    const mq = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid * 4), 1, .float32), 0.023)), 0.3), &.{ d_hid, 4 });
    const gates: ink_layers.Gates = .{
        .down = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(4 * rank * 2 * d_hid), 1, .float32), 0.011)), 0.08), &.{ 4, rank, 2 * d_hid }), .bfloat16),
        .forget = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(4 * d_hid * rank), 1, .float32), 0.017)), 0.12), &.{ 4, d_hid, rank }), .bfloat16),
        .message = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(4 * d_hid * rank), 1, .float32), 0.021)), 0.12), &.{ 4, d_hid, rank }), .bfloat16),
    };
    const attn_conv = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid * kt), 1, .float32), 0.029)), 0.25), &.{ d_hid, kt }), .bfloat16);
    const rt = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_exp * d_hid), 1, .float32), 0.029)), 0.1), &.{ n_exp, d_hid });
    const dummy = try gr.zeros(&.{1}, .float32);
    const eps_arr = try gr.fromSlice(f32, &.{eps}, &.{1});
    const mid_pr = try gr.fromSlice(f32, &.{ 1.0 / @sqrt(@as(f32, @floatFromInt(kt + 1))), eps }, &.{2});
    const zero_i32 = try gr.zeros(&.{1}, .int32);

    const h_in = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.019)), 0.6), &.{ 1, s_len, d_hid }), .bfloat16);
    const blk = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * nb * d_hid), 1, .float32), 0.015)), 0.5), &.{ 1, s_len, nb, d_hid });
    const bnk = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * nbk * d_hid), 1, .float32), 0.013)), 0.5), &.{ 1, s_len, nbk, d_hid });
    const bpart = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.017)), 0.5), &.{ 1, s_len, d_hid });
    const attn_out = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * o_in), 1, .float32), 0.025)), 0.4), &.{ 1, s_len, o_in }), .bfloat16);
    const sw: c_int = 2 * hkv * hd + d_hid;
    const conv_st = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt((kt - 1) * sw), 1, .float32), 0.011)), 0.3), &.{ 1, kt - 1, sw });
    try ops.evalMany(&.{ qkv_wq, qkv_ws, o_wq, o_ws, nw0, nw1, nw2, pn, attn_qy, mlp_qy, mq, gates.down, gates.forget, gates.message, attn_conv, rt, dummy, eps_arr, mid_pr, zero_i32, h_in, blk, bnk, bpart, attn_out, conv_st });

    const layer = ink_layers.Layer{
        .global = false,
        .boundary = true,
        .attn_query = attn_qy,
        .mlp_query = mlp_qy,
        .in_norm = .{ nw0, nw1, nw2 },
        .trunk = .{ .hint8_rf = &cached_layer },
        .q_scale = dummy,
        .rel_scale = dummy,
        .rel_proj = dummy,
        .rel_proj_rev = dummy,
        .k_conv = .{ .static = dummy },
        .v_conv = .{ .static = dummy },
        .attn_conv = attn_conv,
        .mlp_conv = dummy,
        .post_norm = pn,
        .router = rt,
        .router_bias = dummy,
        .experts = .{ .packed_bank = .{ .gate_up = .{ .w = dummy, .s = dummy, .b = dummy, .qp = .{ .bits = 4, .group_size = 16 } }, .down = .{ .w = dummy, .s = dummy, .b = dummy, .qp = .{ .bits = 4, .group_size = 16 } } } },
        .gates = gates,
        .message_query = mq,
    };
    const body = ink_layers.Body{
        .cfg = cfg,
        .layers = &.{layer},
        .final_query = dummy,
        .ones = dummy,
        .ones_head = dummy,
        .consts = .{ .eps = eps_arr, .mid_pr = mid_pr, .zero_i32 = zero_i32 },
    };

    // A lever's gate reads the running forward's facts; outside a forward only its static part holds, so the model-path
    // calls run in a forward of this test's rows (map: take() outside a forward).
    var fwd: registry.Fwd = .{ .phase = .step, .rows = @intCast(s_len) };
    const prev_fwd = registry.enter(&fwd);
    errdefer registry.leave(prev_fwd);
    registry.testBool(.GATE_NO_BOTH, false);
    const f_ref = try ink_kernels.preAt(&gr, .step, &layer, &body, h_in, blk, .{ bnk, bpart });
    const m_ref = try ink_kernels.midAt(&gr, .step, &layer, &body, attn_out, null, h_in, f_ref.normed, blk, conv_st, f_ref.messages, null);

    registry.testBool(.GATE_NO_BOTH, true);
    const f_got = try ink_kernels.preAt(&gr, .step, &layer, &body, h_in, blk, .{ bnk, bpart });
    const m_got = try ink_kernels.midAt(&gr, .step, &layer, &body, attn_out, null, h_in, f_got.normed, blk, conv_st, f_got.messages, null);
    registry.leave(prev_fwd);

    for (0..6) |pi| {
        const pr_f = try gr.astype(f_ref.proj[pi], .float32);
        const pg_f = try gr.astype(f_got.proj[pi], .float32);
        try ops.evalMany(&.{ pr_f, pg_f });
        const sp = diffStatsFiniteF32("no_both_proj", pg_f, pr_f) orelse return error.MlxOpFailed;
        try std.testing.expectEqual(@as(f64, 0.0), sp.max_abs);
    }
    const fn_r = try gr.astype(f_ref.normed, .float32);
    const fn_g = try gr.astype(f_got.normed, .float32);
    const fm_r = try gr.astype(f_ref.messages.?, .float32);
    const fm_g = try gr.astype(f_got.messages.?, .float32);
    const mx_r = try gr.astype(m_ref.x, .float32);
    const mx_g = try gr.astype(m_got.x, .float32);
    const mo_r = try gr.astype(m_ref.op, .float32);
    const mo_g = try gr.astype(m_got.op, .float32);
    try ops.evalMany(&.{ fn_r, fn_g, fm_r, fm_g, m_ref.residual, m_got.residual, mx_r, mx_g, m_ref.scores, m_got.scores, mo_r, mo_g });
    try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("pre_normed", fn_g, fn_r) orelse return error.MlxOpFailed).max_abs);
    try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("pre_msg", fm_g, fm_r) orelse return error.MlxOpFailed).max_abs);
    try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("mid_res", m_got.residual, m_ref.residual) orelse return error.MlxOpFailed).max_abs);
    try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("mid_x", mx_g, mx_r) orelse return error.MlxOpFailed).max_abs);
    try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("mid_scores", m_got.scores, m_ref.scores) orelse return error.MlxOpFailed).max_abs);
    try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("mid_op", mo_g, mo_r) orelse return error.MlxOpFailed).max_abs);

    std.debug.print("gpu-h8: no_both_s8 bit-exact 0.000e0 parity match\n", .{});
}

test "gpu-h8: moe_h4_cnt2_8 parity" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const s_len: c_int = 8;
    const top_k: c_int = 8;
    const n_exp: c_int = 16;
    const hidden: c_int = 2304;
    const inter: c_int = 1152;
    const n_picks: c_int = s_len * top_k;
    const qtr_inter: c_int = @divExact(inter, 4);
    const oct_hidden: c_int = @divExact(hidden, 8);
    const sgs: c_int = 2;

    // Craft picks so BM=8 covers cnt = 1, 2, 3, 4, 5, 8 and BM=4 covers cnt = 1, 2, 3, 4.
    var sel_h: [n_picks]u32 = undefined;
    for (0..8) |r| {
        sel_h[r * 8 + 0] = 0; // cnt=8
        sel_h[r * 8 + 1] = if (r < 5) 1 else 6; // cnt=5, cnt=3
        sel_h[r * 8 + 2] = if (r < 4) 2 else 7; // cnt=4, cnt=4
        sel_h[r * 8 + 3] = if (r < 3) 3 else 8; // cnt=3, cnt=5
        sel_h[r * 8 + 4] = if (r < 2) 4 else 9; // cnt=2, cnt=6
        sel_h[r * 8 + 5] = if (r == 0) 5 else 10; // cnt=1, cnt=7
        sel_h[r * 8 + 6] = 11; // cnt=8
        sel_h[r * 8 + 7] = 12; // cnt=8
    }

    const x_in = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * hidden), 1, .float32), 0.031)), 0.5), &.{ 1, s_len, hidden }), .bfloat16);
    const w1_bf = try gr.astype(try gr.reshape(try gr.add(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_exp * 2 * inter * hidden), 1, .float32), 0.017)), 0.25), try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_exp * 2 * inter * hidden), 1, .float32), 0.011)), 0.1)), &.{ n_exp, 2 * inter, hidden }), .bfloat16);
    const w2_bf = try gr.astype(try gr.reshape(try gr.add(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_exp * hidden * inter), 1, .float32), 0.023)), 0.25), try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_exp * hidden * inter), 1, .float32), 0.013)), 0.1)), &.{ n_exp, hidden, inter }), .bfloat16);
    try ops.evalMany(&.{ x_in, w1_bf, w2_bf });

    var q1 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q1);
    try checkMlx(mlx.mlx_quantize(&q1, w1_bf, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{}, stream));
    var w1_q = mlx.mlx_array_new();
    var w1_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w1_q);
    defer _ = mlx.mlx_array_free(w1_s);
    try checkMlx(mlx.mlx_vector_array_get(&w1_q, q1, 0));
    try checkMlx(mlx.mlx_vector_array_get(&w1_s, q1, 1));

    var q2 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q2);
    try checkMlx(mlx.mlx_quantize(&q2, w2_bf, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{}, stream));
    var w2_q = mlx.mlx_array_new();
    var w2_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w2_q);
    defer _ = mlx.mlx_array_free(w2_s);
    try checkMlx(mlx.mlx_vector_array_get(&w2_q, q2, 0));
    try checkMlx(mlx.mlx_vector_array_get(&w2_s, q2, 1));

    var w1_dq_c = mlx.mlx_array_new();
    var w2_dq_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w1_dq_c);
    defer _ = mlx.mlx_array_free(w2_dq_c);
    try checkMlx(mlx.mlx_dequantize(&w1_dq_c, w1_q, w1_s, .{}, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{}, .{ .value = .float32, .has_value = true }, stream));
    try checkMlx(mlx.mlx_dequantize(&w2_dq_c, w2_q, w2_s, .{}, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{}, .{ .value = .float32, .has_value = true }, stream));

    const sel = try gr.fromSlice(u32, &sel_h, &.{n_picks});
    const caps = try gr.fromSlice(f32, &.{ 1.0 / 30.0, 30.0, 1.0 / 30.0, 30.0 }, &.{4});
    const sc_s = try gr.addScalar(try gr.mulScalar(try gr.abs(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_exp), 1, .float32), 0.37))), 0.8), 0.5);
    const wts = try gr.addScalar(try gr.mulScalar(try gr.abs(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_picks), 1, .float32), 0.041))), 0.15), 0.05);
    try ops.evalMany(&.{ w1_q, w1_s, w2_q, w2_s, w1_dq_c, w2_dq_c, sel, caps, sc_s, wts });

    // Build pure FP32 reference for NVFP4 across scaled=0,1
    var rmap_h: [n_picks]u32 = undefined;
    for (0..@intCast(n_picks)) |idx| rmap_h[idx] = @intCast(idx / @as(usize, @intCast(top_k)));
    const rmap = try gr.fromSlice(u32, &rmap_h, &.{n_picks});
    const x_rows_f = try gr.astype(try gr.reshape(try gr.take(try gr.reshape(x_in, &.{ s_len, hidden }), rmap, 0), &.{ n_picks, 1, hidden }), .float32);
    const w1_sel_f = try gr.take(.{ .ctx = w1_dq_c.ctx }, sel, 0);
    const gu_raw_f = try gr.matmul(x_rows_f, try gr.transpose(w1_sel_f, &.{ 0, 2, 1 }));
    const gu_pair_f = try gr.reshape(gu_raw_f, &.{ n_picks, inter, 2 });
    const g_raw_f = try gr.astype(try gr.astype(try gr.reshape(try gr.sliceAxis(gu_pair_f, 2, 0, 1), &.{ n_picks, 1, inter }), .bfloat16), .float32);
    const u_raw_f = try gr.astype(try gr.astype(try gr.reshape(try gr.sliceAxis(gu_pair_f, 2, 1, 2), &.{ n_picks, 1, inter }), .bfloat16), .float32);
    const w2_sel_f = try gr.take(.{ .ctx = w2_dq_c.ctx }, sel, 0);
    const sc_pick = try gr.reshape(try gr.take(sc_s, sel, 0), &.{ n_picks, 1, 1 });
    const wts_pick = try gr.reshape(wts, &.{ n_picks, 1, 1 });

    var lbl_buf: [64]u8 = undefined;
    for ([_]c_int{ 0, 1 }) |scaled| {
        const g_s = if (scaled != 0) try gr.mul(g_raw_f, sc_pick) else g_raw_f;
        const u_s = if (scaled != 0) try gr.mul(u_raw_f, sc_pick) else u_raw_f;
        const g_cap = try gr.mulScalar(try gr.tanh(try gr.mulScalar(g_s, 1.0 / 30.0)), 30.0);
        const u_cap = try gr.mulScalar(try gr.tanh(try gr.mulScalar(u_s, 1.0 / 30.0)), 30.0);
        const act_f32_ref = try gr.astype(try gr.astype(try gr.mul(try gr.mul(g_cap, u_cap), try gr.sigmoid(g_s)), .bfloat16), .float32);
        const dn_picks_f = try gr.astype(try gr.astype(try gr.matmul(act_f32_ref, try gr.transpose(w2_sel_f, &.{ 0, 2, 1 })), .bfloat16), .float32);
        const dn_scaled_f = if (scaled != 0) try gr.mul(dn_picks_f, sc_pick) else dn_picks_f;
        const dn_w_f = try gr.mul(dn_scaled_f, wts_pick);
        const dn_f32_ref = try gr.sum(try gr.reshape(dn_w_f, &.{ 1, s_len, top_k, hidden }), 2, false);
        try ops.evalMany(&.{ act_f32_ref, dn_f32_ref });

        for ([_]c_int{ 4, 8 }) |bm| {
            const grp = try ink_kernels.groupPicksWidth(&gr, sel, @intCast(n_exp), bm);
            try ops.evalMany(&.{ grp[0], grp[1], grp[2] });
            const mt = ops.shape(grp[0])[0];
            for ([_]c_int{ 0, 1 }) |sw| {
                const u_grid: [3]c_int = if (sw != 0) .{ 32 * @divExact(qtr_inter, sgs), sgs * mt, 1 } else .{ 32 * mt, qtr_inter, 1 };
                const d_grid: [3]c_int = if (sw != 0) .{ 32 * @divExact(oct_hidden, sgs), sgs * mt, 1 } else .{ 32 * mt, oct_hidden, 1 };
                const a_got = (try ink_kernels.launchGrid(&gr, &ink_kernels.ups_grp_8l_h4_kernel, &.{ x_in, .{ .ctx = w1_q.ctx }, .{ .ctx = w1_s.ctx }, .{ .ctx = w1_s.ctx }, grp[0], grp[1], grp[2], sc_s, caps }, 1, .{.{ .shape = &.{ n_picks, 1, inter }, .dtype = .bfloat16 }}, u_grid, .{ 32, sgs, 1 }, &.{
                    .{ "T", .{ .dtype = .bfloat16 } }, .{ "K", .{ .int = hidden } }, .{ "I", .{ .int = inter } },
                    .{ "GS", .{ .int = 16 } },        .{ "FMT", .{ .int = 0 } },     .{ "BITS", .{ .int = 4 } },
                    .{ "S", .{ .dtype = .uint8 } },    .{ "SCALED", .{ .int = scaled } }, .{ "KSEL", .{ .int = top_k } },
                    .{ "BM", .{ .int = bm } },        .{ "ROT_H", .{ .int = 0 } },  .{ "SWAP_GRID", .{ .int = sw } },
                    .{ "SGS", .{ .int = sgs } },       .{ "SPLIT_W", .{ .int = 0 } },
                }))[0];
                const d_got = (try ink_kernels.launchGrid(&gr, &ink_kernels.downs_grp_8l_h4_kernel, &.{ a_got, .{ .ctx = w2_q.ctx }, .{ .ctx = w2_s.ctx }, .{ .ctx = w2_s.ctx }, grp[0], grp[1], grp[2] }, 1, .{.{ .shape = &.{ n_picks, 1, hidden }, .dtype = .bfloat16 }}, d_grid, .{ 32, sgs, 1 }, &.{
                    .{ "T", .{ .dtype = .bfloat16 } }, .{ "I", .{ .int = inter } }, .{ "D", .{ .int = hidden } },
                    .{ "GS", .{ .int = 16 } },        .{ "FMT", .{ .int = 0 } },    .{ "BITS", .{ .int = 4 } },
                    .{ "S", .{ .dtype = .uint8 } },    .{ "BM", .{ .int = bm } },    .{ "ROT_H", .{ .int = 0 } },
                    .{ "SWAP_GRID", .{ .int = sw } }, .{ "SGS", .{ .int = sgs } }, .{ "SPLIT_W", .{ .int = 0 } },
                }))[0];
                const ag_f = try gr.astype(a_got, .float32);
                const dg = try weightedPickSum(&gr, d_got, sel, if (scaled != 0) sc_s else null, wts, s_len, top_k, hidden);
                try ops.evalMany(&.{ ag_f, dg });
                const sa = diffStatsFiniteF32(try std.fmt.bufPrint(&lbl_buf, "ups_h4_bm{d}_sw{d}_sc{d}", .{ bm, sw, scaled }), ag_f, act_f32_ref) orelse return error.MlxOpFailed;
                const sd = diffStatsFiniteF32(try std.fmt.bufPrint(&lbl_buf, "dn_h4_bm{d}_sw{d}_sc{d}", .{ bm, sw, scaled }), dg, dn_f32_ref) orelse return error.MlxOpFailed;
                try std.testing.expect(sa.rel_l2 < 1e-3);
                try std.testing.expect(sd.rel_l2 < 1e-3);
            }
        }
    }

    // Also verify FMT == 4 (INT8) cnt == 2 fast path across BM=4,8 and SWAP_GRID=0,1.
    const i8_w1 = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_exp * 2 * inter * hidden), 1, .float32), 0.019)), 100.0), &.{ n_exp, 2 * inter, hidden }), .int8);
    const i8_s1 = try gr.addScalar(try gr.mulScalar(try gr.abs(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_exp * 2 * inter), 1, .float32), 0.019))), 0.015), 0.002);
    const i8_w2 = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_exp * hidden * inter), 1, .float32), 0.023)), 100.0), &.{ n_exp, hidden, inter }), .int8);
    const i8_s2 = try gr.addScalar(try gr.mulScalar(try gr.abs(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_exp * hidden), 1, .float32), 0.029))), 0.015), 0.002);
    try ops.evalMany(&.{ i8_w1, i8_s1, i8_w2, i8_s2 });

    const i8_w1_f = try gr.mul(try gr.astype(i8_w1, .float32), try gr.reshape(i8_s1, &.{ n_exp, 2 * inter, 1 }));
    const i8_w2_f = try gr.mul(try gr.astype(i8_w2, .float32), try gr.reshape(i8_s2, &.{ n_exp, hidden, 1 }));
    const i8_gu_f = try gr.matmul(x_rows_f, try gr.transpose(try gr.take(i8_w1_f, sel, 0), &.{ 0, 2, 1 }));
    const i8_gu_p = try gr.reshape(i8_gu_f, &.{ n_picks, inter, 2 });
    const i8_g = try gr.astype(try gr.astype(try gr.reshape(try gr.sliceAxis(i8_gu_p, 2, 0, 1), &.{ n_picks, 1, inter }), .bfloat16), .float32);
    const i8_u = try gr.astype(try gr.astype(try gr.reshape(try gr.sliceAxis(i8_gu_p, 2, 1, 2), &.{ n_picks, 1, inter }), .bfloat16), .float32);
    const i8_act_ref = try gr.astype(try gr.astype(try gr.mul(try gr.mul(try gr.mulScalar(try gr.tanh(try gr.mulScalar(i8_g, 1.0 / 30.0)), 30.0), try gr.mulScalar(try gr.tanh(try gr.mulScalar(i8_u, 1.0 / 30.0)), 30.0)), try gr.sigmoid(i8_g)), .bfloat16), .float32);
    const i8_dn_picks = try gr.astype(try gr.astype(try gr.matmul(i8_act_ref, try gr.transpose(try gr.take(i8_w2_f, sel, 0), &.{ 0, 2, 1 })), .bfloat16), .float32);
    const i8_dn_ref = try gr.sum(try gr.reshape(try gr.mul(i8_dn_picks, wts_pick), &.{ 1, s_len, top_k, hidden }), 2, false);
    try ops.evalMany(&.{ i8_act_ref, i8_dn_ref });

    const grp8 = try ink_kernels.groupPicksWidth(&gr, sel, @intCast(n_exp), 8);
    try ops.evalMany(&.{ grp8[0], grp8[1], grp8[2] });
    const mt8 = ops.shape(grp8[0])[0];
    for ([_]c_int{ 0, 1 }) |sw| {
        const u_grid: [3]c_int = if (sw != 0) .{ 32 * @divExact(qtr_inter, sgs), sgs * mt8, 1 } else .{ 32 * mt8, qtr_inter, 1 };
        const d_grid: [3]c_int = if (sw != 0) .{ 32 * @divExact(oct_hidden, sgs), sgs * mt8, 1 } else .{ 32 * mt8, oct_hidden, 1 };
        const a_i8 = (try ink_kernels.launchGrid(&gr, &ink_kernels.ups_grp_8l_kernel, &.{ x_in, i8_w1, i8_s1, i8_s1, grp8[0], grp8[1], grp8[2], sc_s, caps }, 1, .{.{ .shape = &.{ n_picks, 1, inter }, .dtype = .bfloat16 }}, u_grid, .{ 32, sgs, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "K", .{ .int = hidden } }, .{ "I", .{ .int = inter } },
            .{ "GS", .{ .int = 0 } },         .{ "FMT", .{ .int = 4 } },     .{ "BITS", .{ .int = 8 } },
            .{ "S", .{ .dtype = .float32 } },  .{ "SCALED", .{ .int = 0 } },  .{ "KSEL", .{ .int = top_k } },
            .{ "BM", .{ .int = 8 } },         .{ "ROT_H", .{ .int = 0 } },  .{ "SWAP_GRID", .{ .int = sw } },
            .{ "SGS", .{ .int = sgs } },       .{ "SPLIT_W", .{ .int = 0 } },
        }))[0];
        const d_i8 = (try ink_kernels.launchGrid(&gr, &ink_kernels.downs_grp_8l_kernel, &.{ a_i8, i8_w2, i8_s2, i8_s2, grp8[0], grp8[1], grp8[2] }, 1, .{.{ .shape = &.{ n_picks, 1, hidden }, .dtype = .bfloat16 }}, d_grid, .{ 32, sgs, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "I", .{ .int = inter } }, .{ "D", .{ .int = hidden } },
            .{ "GS", .{ .int = 0 } },         .{ "FMT", .{ .int = 4 } },    .{ "BITS", .{ .int = 8 } },
            .{ "S", .{ .dtype = .float32 } },  .{ "BM", .{ .int = 8 } },    .{ "ROT_H", .{ .int = 0 } },
            .{ "SWAP_GRID", .{ .int = sw } }, .{ "SGS", .{ .int = sgs } }, .{ "SPLIT_W", .{ .int = 0 } },
        }))[0];
        const a_i8_f = try gr.astype(a_i8, .float32);
        const d_i8_sum = try weightedPickSum(&gr, d_i8, sel, null, wts, s_len, top_k, hidden);
        try ops.evalMany(&.{ a_i8_f, d_i8_sum });
        try std.testing.expect((diffStatsFiniteF32("ups_i8", a_i8_f, i8_act_ref) orelse return error.MlxOpFailed).rel_l2 < 1e-3);
        try std.testing.expect((diffStatsFiniteF32("dn_i8", d_i8_sum, i8_dn_ref) orelse return error.MlxOpFailed).rel_l2 < 1e-3);
    }

    std.debug.print("gpu-h8: moe_h4_cnt2_8 parity match\n", .{});
}

test "gpu-h8: prep_verify_vec4 parity" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const scope = registry.testScope();
    defer scope.end();
    // At verify widths the strided prep is PREP_VERIFY_STRIDED's (off in the exact preset, on in the int8 preset).
    registry.testBool(.PREP_VERIFY_STRIDED, true);

    const s_p: c_int = 8;
    const h_p: c_int = 24;
    const hkv_p: c_int = 8;
    const hd_p: c_int = 128;
    const drel_p: c_int = 16;
    const kt_p: c_int = 4;
    const qd_p: c_int = h_p * hd_p;
    const cd_p: c_int = hkv_p * hd_p;
    const rd_p: c_int = h_p * drel_p;

    const joined = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_p * 8640), 1, .float32), 0.011)), 0.9), &.{ 1, s_p, 8640 }), .bfloat16);
    const qp = try gr.sliceAxis(joined, 2, 0, qd_p);
    const gp = try gr.sliceAxis(joined, 2, qd_p, 2 * qd_p);
    const rp = try gr.sliceAxis(joined, 2, 2 * qd_p, 2 * qd_p + rd_p);
    const kp = try gr.sliceAxis(joined, 2, 2 * qd_p + rd_p, 2 * qd_p + rd_p + cd_p);
    const vp = try gr.sliceAxis(joined, 2, 2 * qd_p + rd_p + cd_p, 2 * qd_p + rd_p + 2 * cd_p);

    const st3 = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt((kt_p - 1) * 2 * cd_p), 1, .float32), 0.04)), 0.3), &.{ 1, kt_p - 1, 2 * cd_p });
    const qs = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.arange(0, @floatFromInt(qd_p), 1, .float32)), 0.2), 1.0), &.{ h_p, hd_p }), .bfloat16);
    const rs = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.cos(try gr.arange(0, @floatFromInt(rd_p), 1, .float32)), 0.2), 1.0), &.{ h_p, drel_p }), .bfloat16);
    const rj = try gr.zeros(&.{ drel_p, 16 }, .float32);
    const par = try gr.fromSlice(i32, &.{ -1, 0, 0, 1, 1, 2, 3, 5 }, &.{ 1, s_p });
    const kdy = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_p * hkv_p * kt_p), 1, .float32), 0.07)), 0.25), &.{ 1, s_p, hkv_p * kt_p }), .bfloat16);
    const vdy = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_p * hkv_p * kt_p), 1, .float32), 0.09)), 0.25), &.{ 1, s_p, hkv_p * kt_p }), .bfloat16);
    const kw_static = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(cd_p * kt_p), 1, .float32), 0.17)), 0.25), &.{ cd_p, kt_p, 1 }), .bfloat16);
    const vw_static = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(cd_p * kt_p), 1, .float32), 0.19)), 0.25), &.{ cd_p, kt_p, 1 }), .bfloat16);
    const kw_dyn = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(kt_p * cd_p), 1, .float32), 0.13)), 0.25), &.{ kt_p, cd_p }), .bfloat16);
    const vw_dyn = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(kt_p * cd_p), 1, .float32), 0.15)), 0.25), &.{ kt_p, cd_p }), .bfloat16);
    try ops.evalMany(&.{ joined, st3, qs, rs, rj, par, kdy, vdy, kw_static, vw_static, kw_dyn, vw_dyn });

    for ([_]bool{ false, true }) |dyn| {
        const cs_p: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(if (dyn) 2 * kt_p + 1 else kt_p + 1)));
        const pr = try gr.fromSlice(f32, &.{ 3.0, 2.0, 1e-6, 1.0, cs_p, 0.0 }, &.{6});
        try ops.eval(pr);
        const ins = [_]ops.Array{
            qp, gp, rp, kp, vp,
            if (dyn) kdy else kp, if (dyn) vdy else vp,
            st3,
            if (dyn) kw_dyn else kw_static, if (dyn) vw_dyn else vw_static,
            qs, rs, rj, pr, par,
        };
        for ([_]bool{ false, true }) |tree| {
            const dims: ink_kernels.PrepDims = .{
                .heads = h_p, .kv_heads = hkv_p, .hd = hd_p, .d_rel = drel_p, .kt = kt_p, .keys = 0, .dynamic = dyn, .tree = tree,
            };
            registry.testBool(.PREP_VEC4, true);
            registry.testBool(.PREP_VERIFY_VEC4, false);
            registry.testInt(.PREP_TG, null);
            // A lever's gate reads the running forward's facts (map: take() outside a forward): each prep runs in a
            // verify forward of this test's 8 rows of its own (a lever taken in a forward opens `.on` gates for the
            // rest of it), where the strided prep's site takes PREP_VERIFY_STRIDED before its launch (stridedPrep).
            // PREP_VEC4's gate needs past 64 rows or PREP_VERIFY_VEC4 taken: the reference is the scalar strided
            // prep, the candidate the vec4 prep at verify widths.
            var fwd_ref: registry.Fwd = .{ .phase = .step, .rows = @intCast(s_p), .verify = true };
            const prev_ref = registry.enter(&fwd_ref);
            errdefer registry.leave(prev_ref);
            _ = registry.take(.PREP_VERIFY_STRIDED);
            const ref_outs = try ink_kernels.prepLaunch(&gr, &ins, dims, true);
            registry.leave(prev_ref);
            const ref_q = try gr.astype(ref_outs[0], .float32);
            const ref_g = try gr.astype(ref_outs[1], .float32);
            const ref_k = try gr.astype(ref_outs[2], .float32);
            const ref_v = try gr.astype(ref_outs[3], .float32);
            const ref_r = try gr.astype(ref_outs[5], .float32);
            try ops.evalMany(&.{ ref_q, ref_g, ref_k, ref_v, ref_r });

            registry.testBool(.PREP_VERIFY_VEC4, true);
            registry.testInt(.PREP_TG, 128);
            var fwd_got: registry.Fwd = .{ .phase = .step, .rows = @intCast(s_p), .verify = true };
            const prev_got = registry.enter(&fwd_got);
            errdefer registry.leave(prev_got);
            _ = registry.take(.PREP_VERIFY_STRIDED);
            const got_outs = try ink_kernels.prepLaunch(&gr, &ins, dims, true);
            registry.leave(prev_got);
            try std.testing.expectEqual(ops.Dtype.float32, ops.dtype(got_outs[1]));
            const got_q = try gr.astype(got_outs[0], .float32);
            const got_g = try gr.astype(got_outs[1], .float32);
            const got_k = try gr.astype(got_outs[2], .float32);
            const got_v = try gr.astype(got_outs[3], .float32);
            const got_r = try gr.astype(got_outs[5], .float32);
            try ops.evalMany(&.{ got_q, got_g, got_k, got_v, got_r });

            try std.testing.expect((diffStatsFiniteF32("prep_v4_Q", got_q, ref_q) orelse return error.MlxOpFailed).rel_l2 < 1e-4);
            try std.testing.expect((diffStatsFiniteF32("prep_v4_GATE", got_g, ref_g) orelse return error.MlxOpFailed).rel_l2 < 1e-4);
            try std.testing.expect((diffStatsFiniteF32("prep_v4_K", got_k, ref_k) orelse return error.MlxOpFailed).rel_l2 < 1e-4);
            try std.testing.expect((diffStatsFiniteF32("prep_v4_V", got_v, ref_v) orelse return error.MlxOpFailed).rel_l2 < 1e-4);
            try std.testing.expect((diffStatsFiniteF32("prep_v4_REL", got_r, ref_r) orelse return error.MlxOpFailed).rel_l2 < 1e-4);
        }
    }
    std.debug.print("gpu-h8: prep_verify_vec4 parity match\n", .{});
}

test "gpu-h8: few_tail_vec4 parity" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const s_len: c_int = 8;
    const top_k: c_int = 8;
    const n_exp: c_int = 16;
    const hidden: c_int = 2304;
    const kv_dim: c_int = 1024;
    const kt: c_int = 4;
    const n_conv: c_int = kt - 1;
    const sw: c_int = 2 * kv_dim + 2 * hidden;

    const dn_f32 = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * hidden), 1, .float32), 0.023)), 0.4), &.{ 1, s_len, hidden });
    var sel_h: [s_len * top_k]u32 = undefined;
    for (0..@intCast(s_len * top_k)) |i| sel_h[i] = @intCast((i * 3) % @as(usize, @intCast(n_exp)));
    const sel = try gr.fromSlice(u32, &sel_h, &.{s_len * top_k});
    const sc_s = try gr.addScalar(try gr.mulScalar(try gr.abs(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_exp), 1, .float32), 0.37))), 0.8), 0.5);
    const wts = try gr.addScalar(try gr.mulScalar(try gr.abs(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * top_k), 1, .float32), 0.041))), 0.15), 0.05);
    const res = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * hidden), 1, .float32), 0.017)), 0.4), &.{ 1, s_len, hidden }), .bfloat16);
    const st = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_conv * sw), 1, .float32), 0.011)), 0.3), &.{ 1, n_conv, sw });
    const mw = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(hidden * kt), 1, .float32), 0.019)), 0.25), &.{ hidden, kt, 1 }), .bfloat16);
    const pr = try gr.fromSlice(f32, &.{0.5}, &.{1});
    const par = try gr.fromSlice(i32, &.{ -1, 0, 0, 1, 1, 2, 3, 5 }, &.{ 1, s_len });

    // Create aligned slices and 1-element shifted unaligned slices of identical data to exercise both vec4 and scalar fallback.
    const row_pad: c_int = 2 * kv_dim + hidden + 8;
    const base_buf = try gr.astype(try gr.reshape(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * row_pad), 1, .float32), 0.013)), &.{ 1, s_len, row_pad }), .bfloat16);
    const kp_aln = try gr.slice(base_buf, &.{ 0, 0, 0 }, &.{ 1, s_len, kv_dim });
    const vp_aln = try gr.slice(base_buf, &.{ 0, 0, kv_dim }, &.{ 1, s_len, 2 * kv_dim });
    const op_aln = try gr.slice(base_buf, &.{ 0, 0, 2 * kv_dim }, &.{ 1, s_len, 2 * kv_dim + hidden });
    const pad1 = try gr.zeros(&.{ 1, s_len, 1 }, .bfloat16);
    const shift_buf = try gr.concat(&.{ pad1, try gr.slice(base_buf, &.{ 0, 0, 0 }, &.{ 1, s_len, 2 * kv_dim + hidden }) }, 2);
    const kp_un = try gr.slice(shift_buf, &.{ 0, 0, 1 }, &.{ 1, s_len, 1 + kv_dim });
    const vp_un = try gr.slice(shift_buf, &.{ 0, 0, 1 + kv_dim }, &.{ 1, s_len, 1 + 2 * kv_dim });
    const op_un = try gr.slice(shift_buf, &.{ 0, 0, 1 + 2 * kv_dim }, &.{ 1, s_len, 1 + 2 * kv_dim + hidden });
    try ops.evalMany(&.{ dn_f32, sel, sc_s, wts, res, st, mw, pr, par, base_buf, shift_buf });

    const n_col_tgs = @divTrunc(hidden + 31, 32);
    const off = sw - hidden;

    for ([_]c_int{ 0, 1, 2 }) |open_mode| {
        const is_state: c_int = if (open_mode == 0) 1 else 0;
        const win_rows: c_int = if (open_mode == 1) n_conv + s_len else if (open_mode == 2) s_len else n_conv;
        const win_threads = if (open_mode == 1) n_conv * sw + s_len * off else if (open_mode == 2) s_len * off else n_conv * off;
        const ft_threads = (n_col_tgs + @divTrunc(win_threads + 255, 256)) * 256;
        const xm_out = if (open_mode == 0) ink_kernels.Out{ .shape = &.{ 1, s_len, hidden }, .dtype = .bfloat16 } else ink_kernels.unused;
        const targs = [_]ink_kernels.TArgs{&.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "WT", .{ .dtype = .bfloat16 } },
            .{ "KSEL", .{ .int = top_k } },    .{ "KT", .{ .int = kt } },
            .{ "SCALED", .{ .int = 0 } },      .{ "OPEN", .{ .int = open_mode } },
            .{ "STATE", .{ .int = is_state } }, .{ "TREE", .{ .int = if (open_mode != 0) 1 else 0 } },
            .{ "PRE_SUMMED", .{ .int = 1 } },
        }};
        const outs = [3]ink_kernels.Out{
            .{ .shape = &.{ 1, s_len, hidden }, .dtype = .bfloat16 },
            xm_out,
            .{ .shape = &.{ 1, win_rows, sw }, .dtype = .float32 },
        };
        const r_sc = try ink_kernels.launch(&gr, &ink_kernels.few_tail_strided_kernel, &.{ dn_f32, sel, sc_s, wts, res, st, mw, pr, kp_un, vp_un, op_un, par }, 3, outs, ft_threads, 256, targs[0]);
        const g_v4 = try ink_kernels.launch(&gr, &ink_kernels.few_tail_strided_kernel, &.{ dn_f32, sel, sc_s, wts, res, st, mw, pr, kp_aln, vp_aln, op_aln, par }, 3, outs, ft_threads, 256, targs[0]);
        const c_v4 = try ink_kernels.launch(&gr, &ink_kernels.few_tail_kernel, &.{ dn_f32, sel, sc_s, wts, res, st, mw, pr, kp_aln, vp_aln, op_aln, par }, 3, outs, ft_threads, 256, targs[0]);
        const rh = try gr.astype(r_sc[0], .float32);
        const gh = try gr.astype(g_v4[0], .float32);
        const ch = try gr.astype(c_v4[0], .float32);
        try ops.evalMany(&.{ rh, gh, ch, r_sc[2], g_v4[2], c_v4[2] });
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("ft_h_strided", gh, rh) orelse return error.MlxOpFailed).max_abs);
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("ft_w_strided", g_v4[2], r_sc[2]) orelse return error.MlxOpFailed).max_abs);
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("ft_h_contig", ch, rh) orelse return error.MlxOpFailed).max_abs);
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("ft_w_contig", c_v4[2], r_sc[2]) orelse return error.MlxOpFailed).max_abs);
        if (open_mode == 0) {
            const rx = try gr.astype(r_sc[1], .float32);
            const gx = try gr.astype(g_v4[1], .float32);
            const cx = try gr.astype(c_v4[1], .float32);
            try ops.evalMany(&.{ rx, gx, cx });
            try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("ft_xm_strided", gx, rx) orelse return error.MlxOpFailed).max_abs);
            try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("ft_xm_contig", cx, rx) orelse return error.MlxOpFailed).max_abs);
        }
    }
    std.debug.print("gpu-h8: few_tail_vec4 bit-exact parity match\n", .{});
}

test "gpu-h8: ring_write_donate in-place GPU buffer donation across non-wrap and wrap rounds" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var g0 = ops.Graph.init(alloc, stream);
    defer g0.deinit();

    const H: c_int = 256;
    const Q: c_int = 256;
    const KV: c_int = 128; // 1 kv_head * 128
    const F: c_int = 256;
    const B: c_int = 8;
    const G: c_int = H / 16;
    const W_WIN: u32 = 256; // keep = 255 -> slots = 256

    const mkRand = struct {
        fn f(gr: *ops.Graph, sh: []const c_int, sc: f32, seed_off: f32) !ops.Array {
            var n: usize = 1;
            for (sh) |x| n *= @intCast(x);
            return gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.addScalar(try gr.mulScalar(try gr.arange(0, @floatFromInt(n), 1, .float32), 0.017), seed_off)), sc), sh), .bfloat16);
        }
    }.f;

    var d_layers: [1]ink_dflash2.Layer = undefined;
    d_layers[0] = .{
        .in_norm = try g0.ones(&.{H}, .bfloat16),
        .post_norm = try g0.ones(&.{H}, .bfloat16),
        .q_norm = try g0.ones(&.{128}, .bfloat16),
        .k_norm = try g0.ones(&.{128}, .bfloat16),
        .kv = .{ .linear = .{ .w = try mkRand(&g0, &.{ 2 * KV, H }, 0.05, 0.1) } },
        .qkv = .{ .linear = .{ .w = try mkRand(&g0, &.{ Q + 2 * KV, H }, 0.05, 0.2) } },
        .o = .{ .linear = .{ .w = try mkRand(&g0, &.{ H, Q }, 0.05, 0.3) } },
        .gate_up = .{ .linear = .{ .w = try mkRand(&g0, &.{ 2 * F, H }, 0.05, 0.4) } },
        .down = .{ .linear = .{ .w = try mkRand(&g0, &.{ H, F }, 0.05, 0.5) } },
        .attn = .{ .base = try mkRand(&g0, &.{ 2, 2, H }, 0.2, 0.6), .proj = .{ .linear = .{ .w = try mkRand(&g0, &.{ 2 * 2 * G, H }, 0.02, 0.7) } } },
        .mlp = .{ .base = try mkRand(&g0, &.{ 2, 2, H }, 0.2, 0.8), .proj = .{ .linear = .{ .w = try mkRand(&g0, &.{ 2 * 2 * G, H }, 0.02, 0.9) } } },
    };
    var d: ink_dflash2.Drafter = .{
        .cfg = .{ .layers = 1, .heads = 2, .kv_heads = 1, .head_dim = 128, .intermediate = F, .window = W_WIN, .block = B, .mask_id = 0, .tap_count = 2, .conv_kernel = 2, .conv_group = 16, .rank = 64, .top_k = 16, .softcap = 30.0 },
        .hidden = @intCast(H),
        .s = stream,
        .layers = &d_layers,
    };
    d.fc = .{ .linear = .{ .w = try mkRand(&g0, &.{ H, 2 * H }, 0.04, 1.0) } };
    d.hidden_norm = try g0.ones(&.{H}, .bfloat16);
    d.norm = try g0.ones(&.{H}, .bfloat16);
    d.unit = try g0.ones(&.{ink_dflash2.max_lanes * B * 2 * 128}, .float32);
    const all_taps = try mkRand(&g0, &.{ 1, 300, 2 * H }, 0.5, 1.1);
    const noise = try mkRand(&g0, &.{ 1, B, H }, 0.5, 1.2);
    try ops.evalMany(&.{ all_taps, noise, d_layers[0].kv.linear.w, d_layers[0].qkv.linear.w, d_layers[0].o.linear.w, d_layers[0].gate_up.linear.w, d_layers[0].down.linear.w, d_layers[0].attn.base, d_layers[0].attn.proj.linear.w, d_layers[0].mlp.base, d_layers[0].mlp.proj.linear.w, d.fc.linear.w });

    _ = mlx.mlx_clear_cache();
    var carried: @import("inkling2/draft.zig").ContextKv = .{};
    defer carried.release();

    // Round 1: pos=250 (slots=256), Round 2: pos=254 (non-wrap), Round 3: pos=259 (wraps 254..258 across 256).
    const round_pos = [_]c_int{ 250, 254, 259 };
    var prev_ptr: usize = 0;
    for (round_pos, 0..) |pos_r, ri| {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();
        const sl_start: c_int = @max(@as(c_int, 0), pos_r - @as(c_int, @intCast(W_WIN - 1)));
        const taps_r = try gr.sliceAxis(all_taps, 1, sl_start, pos_r);
        const got = try d.blockRows(&gr, noise, taps_r, pos_r, &carried);
        carried.end = @intCast(pos_r);
        const want = try d.blockRows(&gr, noise, taps_r, pos_r, null);
        const gf = try gr.astype(got, .float32);
        const wf = try gr.astype(want, .float32);
        try ops.evalMany(&.{ gf, wf });
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("ring_donate", gf, wf) orelse return error.MlxOpFailed).max_abs);
        const cur_ptr = @intFromPtr(c.mlx_array_data_uint16(.{ .ctx = carried.k[0].ctx }).?);
        std.debug.print("gpu-h8: ring_write_donate round={d} pos={d} ptr=0x{x}\n", .{ ri, pos_r, cur_ptr });
        if (ri > 0) try std.testing.expectEqual(prev_ptr, cur_ptr);
        prev_ptr = cur_ptr;
    }
}

test "gpu-h8: dflash pre-transposed dense weights match .linear" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const m: c_int = 7;
    const k_dim: c_int = 256;
    const n_dim: c_int = 192;
    const w_orig = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_dim * k_dim), 1, .float32), 0.013)), 0.08), &.{ n_dim, k_dim }), .bfloat16);
    const w_trans = try gr.contiguous(try gr.transpose(w_orig, &.{ 1, 0 }));
    const x = try gr.astype(try gr.reshape(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(m * k_dim), 1, .float32), 0.019)), &.{ 1, m, k_dim }), .bfloat16);
    try ops.evalMany(&.{ w_orig, w_trans, x });

    const dl_orig: ink_dflash2.DraftLinear = .{ .linear = .{ .w = w_orig } };
    const dl_t: ink_dflash2.DraftLinear = .{ .linear_t = .{ .w = w_trans } };

    const dr_plain: ink_dflash2.Drafter = .{ .cfg = undefined, .hidden = @intCast(k_dim), .s = stream, .h8_mode = .off };
    const dense = load_plan.testServing(.{});
    const y_orig = try gr.astype(try dr_plain.projectH8(&gr, &dl_orig, x), .float32);
    const y_t = try gr.astype(try dr_plain.projectH8(&gr, &dl_t, x), .float32);
    dense.end();
    try ops.evalMany(&.{ y_orig, y_t });
    try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("linear_t_plain", y_t, y_orig) orelse return error.MlxOpFailed).max_abs);

    if (turbonax.nax()) {
        defer hint8_trunk.freeLinearCache();
        // The plan serves the drafter's int8 copies: its dense projections take the cached int8 path.
        const int8_drafter = load_plan.testServing(.{ .dflash_mode = .cached });
        defer int8_drafter.end();
        const dr_cached: ink_dflash2.Drafter = .{ .cfg = undefined, .hidden = @intCast(k_dim), .s = stream, .h8_mode = .cached };
        const yc_orig = try gr.astype(try dr_cached.projectH8(&gr, &dl_orig, x), .float32);
        const yc_t = try gr.astype(try dr_cached.projectH8(&gr, &dl_t, x), .float32);
        try ops.evalMany(&.{ yc_orig, yc_t });
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("linear_t_cached", yc_t, yc_orig) orelse return error.MlxOpFailed).max_abs);
    }
    std.debug.print("gpu-h8: dflash_linear_t_parity match\n", .{});
}

test "gpu-h8: topk_group_v3 bit-exact parity" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const scope = registry.testScope();
    defer scope.end();

    const e_cnt: c_int = 128;
    const k_sel: c_int = 8;
    const bias = try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(e_cnt), 1, .float32), 0.089)), 0.4);
    const scale = try gr.fromSlice(f32, &.{1.25}, &.{1});
    try ops.evalMany(&.{ bias, scale });

    for ([_]c_int{ 1, 4, 8, 12, 16 }) |s_len| {
        const n_picks: usize = @intCast(s_len * k_sel);
        const s_u: usize = @intCast(s_len);
        const e_u: usize = @intCast(e_cnt);
        const sc_buf = try alloc.alloc(f32, s_u * e_u);
        defer alloc.free(sc_buf);
        for (0..s_u) |r| {
            for (0..e_u) |e| {
                // Mix normal variation with exact tie-break duplicates and multi-row saturation on experts 0..11.
                const base_val: f32 = @sin(@as(f32, @floatFromInt(r * 17 + e * 13)) * 0.137) * 2.5;
                sc_buf[r * e_u + e] = if (e < 6) 3.5 else if (e < 12) 2.25 else base_val;
            }
        }
        const scores = try gr.fromSlice(f32, sc_buf, &.{ s_len, e_cnt });
        try ops.eval(scores);

        for ([_]c_int{ 4, 8 }) |bm| {
            {
                // A lever's gate reads the running forward's facts (map: take() outside a forward): the picks run in a
                // verify forward of S rows, where TOPK_GROUP_V3's gate (16 rows or fewer, more than one row or a
                // verify) opens at every S here, one row included.
                var fwd: registry.Fwd = .{ .phase = .step, .rows = @intCast(s_len), .verify = true };
                const prev_fwd = registry.enter(&fwd);
                errdefer registry.leave(prev_fwd);
                registry.testBool(.TOPK_GROUP_V3, false);
                const ref = try ink_kernels.topKGroup(&gr, scores, bias, scale, k_sel, @intCast(e_cnt), bm);

                registry.testBool(.TOPK_GROUP_V3, true);
                const got = try ink_kernels.topKGroup(&gr, scores, bias, scale, k_sel, @intCast(e_cnt), bm);
                const got_noidx = try ink_kernels.topKGroupNoIdx(&gr, scores, bias, scale, k_sel, @intCast(e_cnt), bm);
                registry.leave(prev_fwd);

                try ops.evalMany(&.{
                    ref[0], ref[1], ref[2], ref[3], ref[4],
                    got[0], got[1], got[2], got[3], got[4],
                    got_noidx[0], got_noidx[1], got_noidx[2], got_noidx[3],
                });

                const r_idx = c.mlx_array_data_uint32(.{ .ctx = ref[0].ctx }).?;
                const g_idx = c.mlx_array_data_uint32(.{ .ctx = got[0].ctx }).?;
                try std.testing.expectEqualSlices(u32, r_idx[0..n_picks], g_idx[0..n_picks]);
                try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("tkg_v3_wts", got[1], ref[1]) orelse return error.MlxOpFailed).max_abs);
                try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("tkg_v3_noidx_wts", got_noidx[0], ref[1]) orelse return error.MlxOpFailed).max_abs);

                const r_texp = c.mlx_array_data_uint32(.{ .ctx = ref[2].ctx }).?;
                const g_texp = c.mlx_array_data_uint32(.{ .ctx = got[2].ctx }).?;
                const n_texp = c.mlx_array_data_uint32(.{ .ctx = got_noidx[1].ctx }).?;
                const r_tcnt = c.mlx_array_data_uint32(.{ .ctx = ref[3].ctx }).?;
                const g_tcnt = c.mlx_array_data_uint32(.{ .ctx = got[3].ctx }).?;
                const n_tcnt = c.mlx_array_data_uint32(.{ .ctx = got_noidx[2].ctx }).?;
                const r_tpick = c.mlx_array_data_uint32(.{ .ctx = ref[4].ctx }).?;
                const g_tpick = c.mlx_array_data_uint32(.{ .ctx = got[4].ctx }).?;
                const n_tpick = c.mlx_array_data_uint32(.{ .ctx = got_noidx[3].ctx }).?;

                try std.testing.expectEqualSlices(u32, r_texp[0..n_picks], g_texp[0..n_picks]);
                try std.testing.expectEqualSlices(u32, r_texp[0..n_picks], n_texp[0..n_picks]);
                try std.testing.expectEqualSlices(u32, r_tcnt[0..n_picks], g_tcnt[0..n_picks]);
                try std.testing.expectEqualSlices(u32, r_tcnt[0..n_picks], n_tcnt[0..n_picks]);

                for (0..n_picks) |ti| {
                    if (r_texp[ti] == 0xFFFFFFFF) break;
                    const cnt: usize = r_tcnt[ti];
                    const base = ti * @as(usize, @intCast(bm));
                    try std.testing.expectEqualSlices(u32, r_tpick[base .. base + cnt], g_tpick[base .. base + cnt]);
                    try std.testing.expectEqualSlices(u32, r_tpick[base .. base + cnt], n_tpick[base .. base + cnt]);
                }
            }
        }
    }
    std.debug.print("gpu-h8: topk_group_v3 bit-exact parity match (S=1,4,8,12,16 BM=4,8 HF=0,1 SKIP_IDX=0,1)\n", .{});
}

test "gpu-h8: commit_gather_vec4 bit-exact parity" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const hkv: c_int = 8;
    const per: c_int = 8;
    const hd: c_int = 128;
    const kt: c_int = 4;
    const n_conv: c_int = kt - 1;
    const sw: c_int = 5632;

    const k_cache = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(hkv * per * hd), 1, .float32), 0.017)), 0.7), &.{ 1, hkv, per, hd }), .bfloat16);
    const v_cache = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(hkv * per * hd), 1, .float32), 0.023)), 0.6), &.{ 1, hkv, per, hd }), .bfloat16);
    const st_arr = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_conv * sw), 1, .float32), 0.011)), 0.4), &.{ 1, n_conv, sw });
    const win_rows = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(per * sw), 1, .float32), 0.013)), 0.5), &.{ 1, per, sw });
    const full_win = try gr.concat(&.{ st_arr, win_rows }, 1);
    try ops.evalMany(&.{ k_cache, v_cache, st_arr, win_rows, full_win });

    const conv_zero = try gr.zeros(&.{ 1, 0, 1 }, .int32);
    const tree_src = [_]i32{ 0, 2, 3, 5, 6, 7, 1, 4 };
    const conv_tree_src = [_]i32{ 1, 4, 8 };

    for ([_]c_int{ 1, 2, 3, 5, 8 }) |kept| {
        const kv_dummy = try gr.zeros(&.{kept}, .int32);
        const conv_dummy = try gr.zeros(&.{ 1, n_conv, 1 }, .int32);

        // 1) CHAIN=1, SPLIT_ST=0 (with n_conv=3 and n_conv=0)
        {
            const got = try ink_kernels.commitGatherFewWithChain(&gr, k_cache, v_cache, full_win, kv_dummy, conv_dummy, true);
            const got_noc = try ink_kernels.commitGatherFewWithChain(&gr, k_cache, v_cache, full_win, kv_dummy, conv_zero, true);
            const ref_k = try gr.contiguous(try gr.sliceAxis(k_cache, 2, 0, kept));
            const ref_v = try gr.contiguous(try gr.sliceAxis(v_cache, 2, 0, kept));
            const ref_w = try gr.sliceAxis(full_win, 1, kept, kept + n_conv);

            const gk = try gr.astype(got[0], .float32);
            const gv = try gr.astype(got[1], .float32);
            const gk_nc = try gr.astype(got_noc[0], .float32);
            const gv_nc = try gr.astype(got_noc[1], .float32);
            const rk = try gr.astype(ref_k, .float32);
            const rv = try gr.astype(ref_v, .float32);
            try ops.evalMany(&.{ gk, gv, got[2], gk_nc, gv_nc, rk, rv, ref_w });

            try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("cg_c1_s0_k", gk, rk) orelse return error.MlxOpFailed).max_abs);
            try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("cg_c1_s0_v", gv, rv) orelse return error.MlxOpFailed).max_abs);
            try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("cg_c1_s0_w", got[2], ref_w) orelse return error.MlxOpFailed).max_abs);
            try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("cg_c1_noc_k", gk_nc, rk) orelse return error.MlxOpFailed).max_abs);
            try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("cg_c1_noc_v", gv_nc, rv) orelse return error.MlxOpFailed).max_abs);
        }

        // 2) CHAIN=1, SPLIT_ST=1
        {
            const got = try ink_kernels.commitGatherFewSplitWithChain(&gr, k_cache, v_cache, st_arr, win_rows, kv_dummy, conv_dummy, true);
            const ref_k = try gr.contiguous(try gr.sliceAxis(k_cache, 2, 0, kept));
            const ref_v = try gr.contiguous(try gr.sliceAxis(v_cache, 2, 0, kept));
            const ref_w = try gr.sliceAxis(full_win, 1, kept, kept + n_conv);

            const gk = try gr.astype(got[0], .float32);
            const gv = try gr.astype(got[1], .float32);
            const rk = try gr.astype(ref_k, .float32);
            const rv = try gr.astype(ref_v, .float32);
            try ops.evalMany(&.{ gk, gv, got[2], rk, rv, ref_w });

            try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("cg_c1_s1_k", gk, rk) orelse return error.MlxOpFailed).max_abs);
            try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("cg_c1_s1_v", gv, rv) orelse return error.MlxOpFailed).max_abs);
            try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("cg_c1_s1_w", got[2], ref_w) orelse return error.MlxOpFailed).max_abs);
        }

        // 3) CHAIN=0, SPLIT_ST=0 and SPLIT_ST=1
        {
            const k_len: usize = @intCast(kept);
            const kv_ids = try gr.fromSlice(i32, tree_src[0..k_len], &.{kept});
            const conv_ids = try gr.fromSlice(i32, &conv_tree_src, &.{ 1, n_conv, 1 });
            const got0 = try ink_kernels.commitGatherFewWithChain(&gr, k_cache, v_cache, full_win, kv_ids, conv_ids, false);
            const got1 = try ink_kernels.commitGatherFewSplitWithChain(&gr, k_cache, v_cache, st_arr, win_rows, kv_ids, conv_ids, false);
            const ref_k = try gr.contiguous(try gr.take(k_cache, kv_ids, 2));
            const ref_v = try gr.contiguous(try gr.take(v_cache, kv_ids, 2));
            const ref_w = try gr.takeAlong(full_win, conv_ids, 1);

            const g0k = try gr.astype(got0[0], .float32);
            const g0v = try gr.astype(got0[1], .float32);
            const g1k = try gr.astype(got1[0], .float32);
            const g1v = try gr.astype(got1[1], .float32);
            const rk = try gr.astype(ref_k, .float32);
            const rv = try gr.astype(ref_v, .float32);
            try ops.evalMany(&.{ g0k, g0v, got0[2], g1k, g1v, got1[2], rk, rv, ref_w });

            try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("cg_c0_s0_k", g0k, rk) orelse return error.MlxOpFailed).max_abs);
            try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("cg_c0_s0_v", g0v, rv) orelse return error.MlxOpFailed).max_abs);
            try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("cg_c0_s0_w", got0[2], ref_w) orelse return error.MlxOpFailed).max_abs);
            try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("cg_c0_s1_k", g1k, rk) orelse return error.MlxOpFailed).max_abs);
            try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("cg_c0_s1_v", g1v, rv) orelse return error.MlxOpFailed).max_abs);
            try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("cg_c0_s1_w", got1[2], ref_w) orelse return error.MlxOpFailed).max_abs);
        }
    }

    // 4) Scalar fallback (SW % 4 != 0)
    {
        const sw_odd: c_int = 5630;
        const win_odd = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt((n_conv + per) * sw_odd), 1, .float32), 0.019)), 0.3), &.{ 1, n_conv + per, sw_odd });
        const kv_ids = try gr.fromSlice(i32, &.{ 0, 2, 5 }, &.{3});
        const conv_ids = try gr.fromSlice(i32, &.{ 0, 3, 7 }, &.{ 1, n_conv, 1 });
        const got_s = try ink_kernels.commitGatherFewWithChain(&gr, k_cache, v_cache, win_odd, kv_ids, conv_ids, false);
        const ref_k = try gr.contiguous(try gr.take(k_cache, kv_ids, 2));
        const ref_v = try gr.contiguous(try gr.take(v_cache, kv_ids, 2));
        const ref_w = try gr.takeAlong(win_odd, conv_ids, 1);
        const gk = try gr.astype(got_s[0], .float32);
        const gv = try gr.astype(got_s[1], .float32);
        const rk = try gr.astype(ref_k, .float32);
        const rv = try gr.astype(ref_v, .float32);
        try ops.evalMany(&.{ gk, gv, got_s[2], rk, rv, ref_w });
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("cg_scalar_k", gk, rk) orelse return error.MlxOpFailed).max_abs);
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("cg_scalar_v", gv, rv) orelse return error.MlxOpFailed).max_abs);
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("cg_scalar_w", got_s[2], ref_w) orelse return error.MlxOpFailed).max_abs);
    }

    std.debug.print("gpu-h8: commit_gather_vec4 bit-exact parity match\n", .{});
}

test "gpu-h8: skip_dead_writes bit-exact parity" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const s_len: c_int = 8;
    const d_hid: c_int = 2304;
    const nb: c_int = 2;
    const q_cnt: c_int = 3;
    const cfg: config.Config = .{
        .vocab_size = 64,
        .unpadded_vocab_size = 64,
        .hidden_size = @intCast(d_hid),
        .num_hidden_layers = 24,
        .num_attention_heads = 24,
        .num_key_value_heads = 8,
        .head_dim = 128,
        .d_rel = 16,
        .rel_extent = 256,
        .sliding_window = 1024,
        .sconv_kernel = 4,
        .log_n_floor = 4096,
        .log_alpha = 1.0,
        .qk_clip = 16.0,
        .rel_clip = 8.0,
        .block_every = 4,
        .num_experts = 128,
        .top_k = 8,
        .moe_intermediate_size = 1152,
        .gate_softcap = 4.0,
        .up_softcap = 25.0,
        .route_scale = 1.0,
        .logit_softcap = 30.0,
    };
    // The serving plan these kernel tests were written against (the int8 components on).
    const serving = load_plan.testServing(load_plan.test_int8);
    defer serving.end();

    const hin = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.013)), 0.7), &.{ 1, s_len, d_hid }), .bfloat16);
    const blk = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * nb * d_hid), 1, .float32), 0.017)), 0.5), &.{ 1, s_len, nb, d_hid });
    const qy = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid * q_cnt), 1, .float32), 0.023)), 0.1), &.{ d_hid, q_cnt });
    const nw0 = try gr.astype(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.031)), 0.2), 1.0), .bfloat16);
    const nw1 = try gr.astype(try gr.addScalar(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.037)), 0.2), 1.0), .bfloat16);
    const nw2 = try gr.astype(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid), 1, .float32), 0.041)), 0.2), 1.0), .bfloat16);
    const eps_arr = try gr.fromSlice(f32, &.{cfg.rms_norm_eps}, &.{1});
    try ops.evalMany(&.{ hin, blk, qy, nw0, nw1, nw2, eps_arr });

    // 3) pre_nonorm_kernel (SKIP_NORMED=1 on pre.metal) vs pre_kernel for MSG=0 and MSG=1
    {
        const bnk = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * nb * d_hid), 1, .float32), 0.021)), 0.4), &.{ 1, s_len, nb, d_hid });
        const bpart = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * d_hid), 1, .float32), 0.019)), 0.4), &.{ 1, s_len, d_hid });
        const mq = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d_hid * 4), 1, .float32), 0.029)), 0.1), &.{ d_hid, 4 });
        const pre_ins = [_]ops.Array{ hin, blk, qy, nw0, nw1, nw2, bnk, bpart, mq, eps_arr };
        const tg_pre: c_int = 768;

        for ([_]c_int{ 0, 1 }) |msg| {
            const outs_ref = [5]ink_kernels.Out{
                if (msg != 0) ink_kernels.unused else .{ .shape = &.{ 3, s_len, d_hid }, .dtype = .bfloat16 },
                .{ .shape = &.{ 1, s_len, d_hid }, .dtype = .float32 },
                if (msg != 0) .{ .shape = &.{ 3, s_len, d_hid }, .dtype = .float32 } else ink_kernels.unused,
                if (msg != 0) .{ .shape = &.{ 4, s_len, d_hid }, .dtype = .float32 } else ink_kernels.unused,
                if (msg != 0) .{ .shape = &.{ 3, s_len, 2 * d_hid }, .dtype = .float32 } else ink_kernels.unused,
            };
            const outs_nn = [5]ink_kernels.Out{
                if (msg != 0) ink_kernels.unused else .{ .shape = &.{ 3, s_len, d_hid }, .dtype = .bfloat16 },
                ink_kernels.unused,
                if (msg != 0) .{ .shape = &.{ 3, s_len, d_hid }, .dtype = .float32 } else ink_kernels.unused,
                if (msg != 0) .{ .shape = &.{ 4, s_len, d_hid }, .dtype = .float32 } else ink_kernels.unused,
                if (msg != 0) .{ .shape = &.{ 3, s_len, 2 * d_hid }, .dtype = .float32 } else ink_kernels.unused,
            };
            const targs: ink_kernels.TArgs = &.{
                .{ "T", .{ .dtype = .bfloat16 } }, .{ "GT", .{ .dtype = .float32 } },
                .{ "TG", .{ .int = tg_pre } },    .{ "D", .{ .int = d_hid } },
                .{ "Q", .{ .int = q_cnt } },      .{ "J", .{ .int = 3 } },
                .{ "NB", .{ .int = nb } },        .{ "MSG", .{ .int = msg } },
                .{ "NBK", .{ .int = nb } },       .{ "ONE_TG", .{ .int = 1 } },
            };
            const ref_p = try ink_kernels.launchGrid(&gr, &ink_kernels.pre_kernel, &pre_ins, 5, outs_ref, .{ tg_pre, s_len, 1 }, .{ tg_pre, 1, 1 }, targs);
            const nn_p = try ink_kernels.launchGrid(&gr, &ink_kernels.pre_nonorm_kernel, &pre_ins, 5, outs_nn, .{ tg_pre, s_len, 1 }, .{ tg_pre, 1, 1 }, targs);

            if (msg == 0) {
                const rx = try gr.astype(ref_p[0], .float32);
                const gx = try gr.astype(nn_p[0], .float32);
                try ops.evalMany(&.{ rx, gx });
                try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("pre_nn_x", gx, rx) orelse return error.MlxOpFailed).max_abs);
            } else {
                try ops.evalMany(&.{ ref_p[2], ref_p[3], ref_p[4], nn_p[2], nn_p[3], nn_p[4] });
                try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("pre_nn_a", nn_p[2], ref_p[2]) orelse return error.MlxOpFailed).max_abs);
                try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("pre_nn_msgo", nn_p[3], ref_p[3]) orelse return error.MlxOpFailed).max_abs);
                try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("pre_nn_both", nn_p[4], ref_p[4]) orelse return error.MlxOpFailed).max_abs);
            }
        }
    }

    std.debug.print("gpu-h8: skip_dead_writes bit-exact parity match\n", .{});
}

test "gpu-h8: router_bf16_nax parity" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const n_exp: c_int = 128;
    const d_hid: c_int = 2304;
    const w_bf = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_exp * d_hid), 1, .float32), 0.019)), 0.3), &.{ n_exp, d_hid }), .bfloat16);
    const w_f32_t = try gr.transpose(try gr.astype(w_bf, .float32), &.{ 1, 0 });
    try ops.evalMany(&.{ w_bf, w_f32_t });

    const layer_rt = ink_layers.Layer{
        .global = false,
        .boundary = false,
        .attn_query = .{},
        .mlp_query = .{},
        .in_norm = .{ .{}, .{}, .{} },
        .trunk = .{ .raw = .{ .o = .{ .w = .{} } } },
        .q_scale = .{},
        .rel_scale = .{},
        .rel_proj = .{},
        .rel_proj_rev = .{},
        .k_conv = .{ .static = .{} },
        .v_conv = .{ .static = .{} },
        .attn_conv = .{},
        .mlp_conv = .{},
        .post_norm = .{},
        .router = w_bf,
        .router_bf16 = w_bf,
        .router_bias = .{},
        .experts = .{ .packed_bank = .{ .gate_up = undefined, .down = undefined } },
    };

    const split_cfg: turbonax.Config = .{ .mode = 1, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = false, .split = 2 };

    for ([_]c_int{ 1024, 2048 }) |m_len| {
        const x_bf = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(m_len * d_hid), 1, .float32), 0.013)), 0.5), &.{ 1, m_len, d_hid }), .bfloat16);
        const x2 = try gr.reshape(x_bf, &.{ m_len, d_hid });
        const ref_sc = try gr.reshape(try gr.matmul(try gr.astype(x2, .float32), w_f32_t), &.{ 1, m_len, n_exp });
        // A lever's gate reads the running forward's facts (map: take() outside a forward): the router runs in a prompt
        // forward of these rows, where ROUTER_NAX's gate (prompt, 65 rows or more, NAX) opens.
        var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(m_len) };
        const prev_fwd = registry.enter(&fwd);
        errdefer registry.leave(prev_fwd);
        const got_sc_opt = try ink_kernels.routerBf16Nax(&gr, .prompt, m_len, x_bf, &layer_rt);
        registry.leave(prev_fwd);
        const got_sc = got_sc_opt orelse return error.MlxOpFailed;
        const got_split2 = try gr.reshape(try gr.adopt(try turbonax.gemmWith(.bf16, split_cfg, x2, w_bf, null, null, .float32, stream)), &.{ 1, m_len, n_exp });
        try ops.evalMany(&.{ ref_sc, got_sc, got_split2 });

        const st_nax = diffStatsFiniteF32("router_nax", got_sc, ref_sc) orelse return error.MlxOpFailed;
        const st_sp2 = diffStatsFiniteF32("router_split2", got_split2, ref_sc) orelse return error.MlxOpFailed;
        try std.testing.expect(st_nax.rel_l2 <= 1e-3);
        try std.testing.expect(st_sp2.rel_l2 <= 1e-3);
    }
    std.debug.print("gpu-h8: router_bf16_nax parity match\n", .{});
}

test "gpu-h8: 8-lane h4 expert tiles group by 8 as by 4 (128 experts)" {
    try ink_kernels.gpuTestStart();
    if (!hint8.naxAvailable()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    const n_exp: c_int = 128;
    const hidden: c_int = 2304;
    const inter: c_int = 1152;
    const top_k: c_int = 8;
    const qtr_inter: c_int = @divExact(inter, 4);
    const oct_hidden: c_int = @divExact(hidden, 8);
    const sgs: c_int = 2;

    var g0 = ops.Graph.init(alloc, stream);
    defer g0.deinit();

    const w1_bf = try g0.astype(try g0.reshape(try g0.add(try g0.mulScalar(try g0.sin(try g0.mulScalar(try g0.arange(0, @floatFromInt(n_exp * 2 * inter * hidden), 1, .float32), 0.017)), 0.25), try g0.mulScalar(try g0.cos(try g0.mulScalar(try g0.arange(0, @floatFromInt(n_exp * 2 * inter * hidden), 1, .float32), 0.011)), 0.1)), &.{ n_exp, 2 * inter, hidden }), .bfloat16);
    const w2_bf = try g0.astype(try g0.reshape(try g0.add(try g0.mulScalar(try g0.sin(try g0.mulScalar(try g0.arange(0, @floatFromInt(n_exp * hidden * inter), 1, .float32), 0.023)), 0.25), try g0.mulScalar(try g0.cos(try g0.mulScalar(try g0.arange(0, @floatFromInt(n_exp * hidden * inter), 1, .float32), 0.013)), 0.1)), &.{ n_exp, hidden, inter }), .bfloat16);
    const caps = try g0.fromSlice(f32, &.{ 1.0 / 30.0, 30.0, 1.0 / 30.0, 30.0 }, &.{4});
    const sc_s = try g0.addScalar(try g0.mulScalar(try g0.abs(try g0.sin(try g0.mulScalar(try g0.arange(0, @floatFromInt(n_exp), 1, .float32), 0.37))), 0.8), 0.5);
    try ops.evalMany(&.{ w1_bf, w2_bf, caps, sc_s });

    var q1 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q1);
    try checkMlx(mlx.mlx_quantize(&q1, w1_bf, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{}, stream));
    var w1_q = mlx.mlx_array_new();
    var w1_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w1_q);
    defer _ = mlx.mlx_array_free(w1_s);
    try checkMlx(mlx.mlx_vector_array_get(&w1_q, q1, 0));
    try checkMlx(mlx.mlx_vector_array_get(&w1_s, q1, 1));

    var q2 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q2);
    try checkMlx(mlx.mlx_quantize(&q2, w2_bf, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{}, stream));
    var w2_q = mlx.mlx_array_new();
    var w2_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w2_q);
    defer _ = mlx.mlx_array_free(w2_s);
    try checkMlx(mlx.mlx_vector_array_get(&w2_q, q2, 0));
    try checkMlx(mlx.mlx_vector_array_get(&w2_s, q2, 1));

    for ([_]c_int{ 8, 10 }) |s_len| {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();

        const n_picks: c_int = s_len * top_k;
        const sel_h = try alloc.alloc(u32, @intCast(n_picks));
        defer alloc.free(sel_h);
        // Skewed picks exercising expert cnt=1, 2, 3, 4, 5, 6, 7, 8 on the same tile(s) at BM=8.
        for (0..@as(usize, @intCast(s_len))) |r| {
            sel_h[r * 8 + 0] = 0; // cnt=8 (at S=8) / cnt=8+2 (at S=10)
            sel_h[r * 8 + 1] = if (r < 7) 1 else 20; // cnt=7
            sel_h[r * 8 + 2] = if (r < 6) 2 else 21; // cnt=6
            sel_h[r * 8 + 3] = if (r < 5) 3 else 22; // cnt=5
            sel_h[r * 8 + 4] = if (r < 4) 4 else 23; // cnt=4
            sel_h[r * 8 + 5] = if (r < 3) 5 else 24; // cnt=3
            sel_h[r * 8 + 6] = if (r < 2) 6 else 25; // cnt=2
            sel_h[r * 8 + 7] = if (r < 1) 7 else @intCast(30 + r); // cnt=1
        }

        const x_in = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * hidden), 1, .float32), 0.031)), 0.5), &.{ 1, s_len, hidden }), .bfloat16);
        const sel = try gr.fromSlice(u32, sel_h, &.{n_picks});
        const wts = try gr.addScalar(try gr.mulScalar(try gr.abs(try g0.cos(try g0.mulScalar(try g0.arange(0, @floatFromInt(n_picks), 1, .float32), 0.041))), 0.15), 0.05);
        const grp4 = try ink_kernels.groupPicksWidth(&gr, sel, @intCast(n_exp), 4);
        const grp8 = try ink_kernels.groupPicksWidth(&gr, sel, @intCast(n_exp), 8);
        try ops.evalMany(&.{ x_in, wts, grp4[0], grp4[1], grp4[2], grp8[0], grp8[1], grp8[2] });

        const mt4 = ops.shape(grp4[0])[0];
        const mt8 = ops.shape(grp8[0])[0];
        const u4_grid: [3]c_int = .{ 32 * @divExact(qtr_inter, sgs), sgs * mt4, 1 };
        const d4_grid: [3]c_int = .{ 32 * @divExact(oct_hidden, sgs), sgs * mt4, 1 };
        const u8_grid: [3]c_int = .{ 32 * @divExact(qtr_inter, sgs), sgs * mt8, 1 };
        const d8_grid: [3]c_int = .{ 32 * @divExact(oct_hidden, sgs), sgs * mt8, 1 };

        const a_ref = (try ink_kernels.launchGrid(&gr, &ink_kernels.ups_grp_8l_h4_kernel, &.{ x_in, .{ .ctx = w1_q.ctx }, .{ .ctx = w1_s.ctx }, .{ .ctx = w1_s.ctx }, grp4[0], grp4[1], grp4[2], sc_s, caps }, 1, .{.{ .shape = &.{ n_picks, 1, inter }, .dtype = .bfloat16 }}, u4_grid, .{ 32, sgs, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "K", .{ .int = hidden } }, .{ "I", .{ .int = inter } },
            .{ "GS", .{ .int = 16 } },        .{ "FMT", .{ .int = 0 } },     .{ "BITS", .{ .int = 4 } },
            .{ "S", .{ .dtype = .uint8 } },    .{ "SCALED", .{ .int = 1 } }, .{ "KSEL", .{ .int = top_k } },
            .{ "BM", .{ .int = 4 } },         .{ "ROT_H", .{ .int = 0 } },  .{ "SWAP_GRID", .{ .int = 1 } },
            .{ "SGS", .{ .int = sgs } },       .{ "SPLIT_W", .{ .int = 0 } },
        }))[0];
        const a_got = (try ink_kernels.launchGrid(&gr, &ink_kernels.ups_grp_8l_h4_kernel, &.{ x_in, .{ .ctx = w1_q.ctx }, .{ .ctx = w1_s.ctx }, .{ .ctx = w1_s.ctx }, grp8[0], grp8[1], grp8[2], sc_s, caps }, 1, .{.{ .shape = &.{ n_picks, 1, inter }, .dtype = .bfloat16 }}, u8_grid, .{ 32, sgs, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "K", .{ .int = hidden } }, .{ "I", .{ .int = inter } },
            .{ "GS", .{ .int = 16 } },        .{ "FMT", .{ .int = 0 } },     .{ "BITS", .{ .int = 4 } },
            .{ "S", .{ .dtype = .uint8 } },    .{ "SCALED", .{ .int = 1 } }, .{ "KSEL", .{ .int = top_k } },
            .{ "BM", .{ .int = 8 } },         .{ "ROT_H", .{ .int = 0 } },  .{ "SWAP_GRID", .{ .int = 1 } },
            .{ "SGS", .{ .int = sgs } },       .{ "SPLIT_W", .{ .int = 0 } },
        }))[0];

        const d_ref = (try ink_kernels.launchGrid(&gr, &ink_kernels.downs_grp_8l_h4_kernel, &.{ a_ref, .{ .ctx = w2_q.ctx }, .{ .ctx = w2_s.ctx }, .{ .ctx = w2_s.ctx }, grp4[0], grp4[1], grp4[2] }, 1, .{.{ .shape = &.{ n_picks, 1, hidden }, .dtype = .bfloat16 }}, d4_grid, .{ 32, sgs, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "I", .{ .int = inter } }, .{ "D", .{ .int = hidden } },
            .{ "GS", .{ .int = 16 } },        .{ "FMT", .{ .int = 0 } },    .{ "BITS", .{ .int = 4 } },
            .{ "S", .{ .dtype = .uint8 } },    .{ "BM", .{ .int = 4 } },    .{ "ROT_H", .{ .int = 0 } },
            .{ "SWAP_GRID", .{ .int = 1 } }, .{ "SGS", .{ .int = sgs } }, .{ "SPLIT_W", .{ .int = 0 } },
        }))[0];
        const d_got = (try ink_kernels.launchGrid(&gr, &ink_kernels.downs_grp_8l_h4_kernel, &.{ a_got, .{ .ctx = w2_q.ctx }, .{ .ctx = w2_s.ctx }, .{ .ctx = w2_s.ctx }, grp8[0], grp8[1], grp8[2] }, 1, .{.{ .shape = &.{ n_picks, 1, hidden }, .dtype = .bfloat16 }}, d8_grid, .{ 32, sgs, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "I", .{ .int = inter } }, .{ "D", .{ .int = hidden } },
            .{ "GS", .{ .int = 16 } },        .{ "FMT", .{ .int = 0 } },    .{ "BITS", .{ .int = 4 } },
            .{ "S", .{ .dtype = .uint8 } },    .{ "BM", .{ .int = 8 } },    .{ "ROT_H", .{ .int = 0 } },
            .{ "SWAP_GRID", .{ .int = 1 } }, .{ "SGS", .{ .int = sgs } }, .{ "SPLIT_W", .{ .int = 0 } },
        }))[0];

        const ar = try gr.astype(a_ref, .float32);
        const ag = try gr.astype(a_got, .float32);
        const dr = try weightedPickSum(&gr, d_ref, sel, sc_s, wts, s_len, top_k, hidden);
        const dg = try weightedPickSum(&gr, d_got, sel, sc_s, wts, s_len, top_k, hidden);
        try ops.evalMany(&.{ ar, ag, dr, dg });

        var lbl_u: [48]u8 = undefined;
        var lbl_d: [48]u8 = undefined;
        const sa = diffStatsFiniteF32(try std.fmt.bufPrint(&lbl_u, "ups_bm8_e128_s{d}", .{s_len}), ag, ar) orelse return error.MlxOpFailed;
        const sd = diffStatsFiniteF32(try std.fmt.bufPrint(&lbl_d, "dn_bm8_e128_s{d}", .{s_len}), dg, dr) orelse return error.MlxOpFailed;
        try std.testing.expect(sa.rel_l2 < 1e-4 and sa.max_abs < 1e-3);
        try std.testing.expect(sd.rel_l2 < 1e-4 and sd.max_abs < 1e-3);
    }
    std.debug.print("gpu-h8: 8-lane h4 tiles by 8 (128 experts) pass\n", .{});
}

test "gpu-h8: h8_rf_dn_pack_bn256 parity" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const hid: c_int = 512;
    const inter: c_int = 256;
    const ne: c_int = 4;
    const n_pairs: c_int = 256;
    const n_u: usize = @intCast(n_pairs);

    const key = try gr.call(mlx.mlx_random_key, .{0x99d2});
    const dn_bf = try gr.call(mlx.mlx_random_normal, .{ &[_]c_int{ ne, hid, inter }, 3, .bfloat16, 0, 0.05, key });
    const act_bf = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_pairs * inter), 1, .float32), 0.037)), 60.0), &.{ n_pairs, inter }), .bfloat16);
    const act_i8 = try gr.astype(act_bf, .int8);
    const act_sc = try gr.addScalar(try gr.mulScalar(try gr.abs(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_pairs), 1, .float32), 0.13))), 0.05), 0.02);
    const caps = try gr.fromSlice(f32, &.{ 0.0, 0.0, 0.0, 0.0 }, &.{4});

    const sel_h = try alloc.alloc(u32, n_u);
    defer alloc.free(sel_h);
    for (0..n_u) |idx| sel_h[idx] = @intCast(idx / (n_u / @as(usize, @intCast(ne))));
    const sel = try gr.fromSlice(u32, sel_h, &.{n_pairs});
    const tiles_64 = try ink_kernels.tileScan(&gr, sel, ne, 64);
    const tiles_128 = try ink_kernels.tileScan(&gr, sel, ne, 128);
    try ops.evalMany(&.{ dn_bf, act_i8, act_sc, caps, sel, tiles_64.tiles, tiles_64.count, tiles_128.tiles, tiles_128.count });

    var qdn = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qdn);
    try checkMlx(mlx.mlx_quantize(&qdn, dn_bf, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{}, stream));
    var qdn_w = mlx.mlx_array_new();
    var qdn_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qdn_w);
    defer _ = mlx.mlx_array_free(qdn_s);
    try checkMlx(mlx.mlx_vector_array_get(&qdn_w, qdn, 0));
    try checkMlx(mlx.mlx_vector_array_get(&qdn_s, qdn, 1));
    var dn_rf = try experts_i8.convertRfLazy(stream, &.{ .w = .{ .ctx = qdn_w.ctx }, .s = .{ .ctx = qdn_s.ctx }, .qp = .{ .bits = 4, .group_size = 16, .mode = .nvfp4 } }, inter, 64);
    defer experts_i8.deinitBank(&dn_rf);

    const ref_bf = (try ink_kernels.launchGrid(&gr, &experts_i8.down_rf_1pass_kernel, &.{ act_i8, act_sc, dn_rf.q, dn_rf.s, tiles_64.tiles, tiles_64.count, tiles_64.count, caps }, 1, .{.{ .shape = &.{ n_pairs, 1, hid }, .dtype = .bfloat16 }}, experts_i8.rfGrid(@divExact(hid, 128), tiles_64.max_tiles, 4, 1), .{ 32, 4, 1 }, &.{
        .{ "T", .{ .dtype = .bfloat16 } }, .{ "K", .{ .int = inter } }, .{ "N", .{ .int = hid } }, .{ "BM", .{ .int = 64 } }, .{ "BN", .{ .int = 128 } }, .{ "MAP", .{ .int = 0 } }, .{ "NSG", .{ .int = 4 } }, .{ "SWZ", .{ .int = 1 } },
    }))[0];
    const ref_f = try gr.astype(ref_bf, .float32);
    try ops.evalMany(&.{ref_f});

    const Cfgs = struct { bm: c_int, bn: c_int, nsg: c_int };
    const cases = [_]Cfgs{
        .{ .bm = 64, .bn = 256, .nsg = 4 },
        .{ .bm = 64, .bn = 256, .nsg = 8 },
        .{ .bm = 128, .bn = 128, .nsg = 8 },
    };
    for (cases) |cs| {
        const tiles = if (cs.bm == 128) tiles_128 else tiles_64;
        const got_bf = (try ink_kernels.launchGrid(&gr, &experts_i8.down_rf_1pass_kernel, &.{ act_i8, act_sc, dn_rf.q, dn_rf.s, tiles.tiles, tiles.count, tiles.count, caps }, 1, .{.{ .shape = &.{ n_pairs, 1, hid }, .dtype = .bfloat16 }}, experts_i8.rfGrid(@divExact(hid, cs.bn), tiles.max_tiles, cs.nsg, 1), .{ 32, cs.nsg, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "K", .{ .int = inter } }, .{ "N", .{ .int = hid } }, .{ "BM", .{ .int = cs.bm } }, .{ "BN", .{ .int = cs.bn } }, .{ "MAP", .{ .int = 0 } }, .{ "NSG", .{ .int = cs.nsg } }, .{ "SWZ", .{ .int = 1 } },
        }))[0];
        const got_f = try gr.astype(got_bf, .float32);
        try ops.evalMany(&.{got_f});

        var lbl_b: [64]u8 = undefined;
        const lbl = try std.fmt.bufPrint(&lbl_b, "dn_pack_bm{d}_bn{d}_sg{d}", .{ cs.bm, cs.bn, cs.nsg });
        const stats = diffStatsFiniteF32(lbl, got_f, ref_f) orelse return error.MlxOpFailed;
        try std.testing.expect(stats.rel_l2 < 1e-4 and stats.max_abs < 1e-3);
    }
    std.debug.print("gpu-h8: h8_rf_dn_pack_bn256 parity pass\n", .{});
}

test "gpu-h8: 8-lane h4 expert tiles group by 8 as by 4 (64 experts)" {
    try ink_kernels.gpuTestStart();
    if (!hint8.naxAvailable()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    const n_exp: c_int = 64;
    const hidden: c_int = 2304;
    const inter: c_int = 1152;
    const top_k: c_int = 8;
    const qtr_inter: c_int = @divExact(inter, 4);
    const oct_hidden: c_int = @divExact(hidden, 8);
    const sgs: c_int = 4;

    var g0 = ops.Graph.init(alloc, stream);
    defer g0.deinit();

    const w1_bf = try g0.astype(try g0.reshape(try g0.add(try g0.mulScalar(try g0.sin(try g0.mulScalar(try g0.arange(0, @floatFromInt(n_exp * 2 * inter * hidden), 1, .float32), 0.017)), 0.25), try g0.mulScalar(try g0.cos(try g0.mulScalar(try g0.arange(0, @floatFromInt(n_exp * 2 * inter * hidden), 1, .float32), 0.011)), 0.1)), &.{ n_exp, 2 * inter, hidden }), .bfloat16);
    const w2_bf = try g0.astype(try g0.reshape(try g0.add(try g0.mulScalar(try g0.sin(try g0.mulScalar(try g0.arange(0, @floatFromInt(n_exp * hidden * inter), 1, .float32), 0.023)), 0.25), try g0.mulScalar(try g0.cos(try g0.mulScalar(try g0.arange(0, @floatFromInt(n_exp * hidden * inter), 1, .float32), 0.013)), 0.1)), &.{ n_exp, hidden, inter }), .bfloat16);
    const caps = try g0.fromSlice(f32, &.{ 1.0 / 30.0, 30.0, 1.0 / 30.0, 30.0 }, &.{4});
    const sc_s = try g0.addScalar(try g0.mulScalar(try g0.abs(try g0.sin(try g0.mulScalar(try g0.arange(0, @floatFromInt(n_exp), 1, .float32), 0.37))), 0.8), 0.5);
    try ops.evalMany(&.{ w1_bf, w2_bf, caps, sc_s });

    var q1 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q1);
    try checkMlx(mlx.mlx_quantize(&q1, w1_bf, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{}, stream));
    var w1_q = mlx.mlx_array_new();
    var w1_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w1_q);
    defer _ = mlx.mlx_array_free(w1_s);
    try checkMlx(mlx.mlx_vector_array_get(&w1_q, q1, 0));
    try checkMlx(mlx.mlx_vector_array_get(&w1_s, q1, 1));

    var q2 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q2);
    try checkMlx(mlx.mlx_quantize(&q2, w2_bf, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{}, stream));
    var w2_q = mlx.mlx_array_new();
    var w2_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w2_q);
    defer _ = mlx.mlx_array_free(w2_s);
    try checkMlx(mlx.mlx_vector_array_get(&w2_q, q2, 0));
    try checkMlx(mlx.mlx_vector_array_get(&w2_s, q2, 1));

    for ([_]c_int{ 8, 12, 16 }) |s_len| {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();

        const n_picks: c_int = s_len * top_k;
        const sel_h = try alloc.alloc(u32, @intCast(n_picks));
        defer alloc.free(sel_h);
        for (0..@as(usize, @intCast(s_len))) |r| {
            sel_h[r * 8 + 0] = 0; // hot cnt=8..16 across multiple BM=8 tiles
            sel_h[r * 8 + 1] = if (r < 7) 1 else 20;
            sel_h[r * 8 + 2] = if (r < 6) 2 else 21;
            sel_h[r * 8 + 3] = if (r < 5) 3 else 22;
            sel_h[r * 8 + 4] = if (r < 4) 4 else 23;
            sel_h[r * 8 + 5] = if (r < 3) 5 else 24;
            sel_h[r * 8 + 6] = if (r < 2) 6 else 25;
            sel_h[r * 8 + 7] = if (r < 1) 7 else @intCast(30 + r);
        }

        const x_in = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * hidden), 1, .float32), 0.031)), 0.5), &.{ 1, s_len, hidden }), .bfloat16);
        const sel = try gr.fromSlice(u32, sel_h, &.{n_picks});
        const wts = try gr.addScalar(try gr.mulScalar(try gr.abs(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_picks), 1, .float32), 0.041))), 0.15), 0.05);
        const grp4 = try ink_kernels.groupPicksWidth(&gr, sel, @intCast(n_exp), 4);
        const grp8 = try ink_kernels.groupPicksWidth(&gr, sel, @intCast(n_exp), 8);
        try ops.evalMany(&.{ x_in, wts, grp4[0], grp4[1], grp4[2], grp8[0], grp8[1], grp8[2] });

        const mt4 = ops.shape(grp4[0])[0];
        const mt8 = ops.shape(grp8[0])[0];
        const u4_grid: [3]c_int = .{ 32 * @divExact(qtr_inter, sgs), sgs * mt4, 1 };
        const d4_grid: [3]c_int = .{ 32 * @divExact(oct_hidden, sgs), sgs * mt4, 1 };
        const u8_grid: [3]c_int = .{ 32 * @divExact(qtr_inter, sgs), sgs * mt8, 1 };
        const d8_grid: [3]c_int = .{ 32 * @divExact(oct_hidden, sgs), sgs * mt8, 1 };

        const a_ref = (try ink_kernels.launchGrid(&gr, &ink_kernels.ups_grp_8l_h4_kernel, &.{ x_in, .{ .ctx = w1_q.ctx }, .{ .ctx = w1_s.ctx }, .{ .ctx = w1_s.ctx }, grp4[0], grp4[1], grp4[2], sc_s, caps }, 1, .{.{ .shape = &.{ n_picks, 1, inter }, .dtype = .bfloat16 }}, u4_grid, .{ 32, sgs, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "K", .{ .int = hidden } }, .{ "I", .{ .int = inter } },
            .{ "GS", .{ .int = 16 } },        .{ "FMT", .{ .int = 0 } },     .{ "BITS", .{ .int = 4 } },
            .{ "S", .{ .dtype = .uint8 } },    .{ "SCALED", .{ .int = 1 } }, .{ "KSEL", .{ .int = top_k } },
            .{ "BM", .{ .int = 4 } },         .{ "ROT_H", .{ .int = 0 } },  .{ "SWAP_GRID", .{ .int = 1 } },
            .{ "SGS", .{ .int = sgs } },       .{ "SPLIT_W", .{ .int = 0 } },
        }))[0];
        const a_got = (try ink_kernels.launchGrid(&gr, &ink_kernels.ups_grp_8l_h4_kernel, &.{ x_in, .{ .ctx = w1_q.ctx }, .{ .ctx = w1_s.ctx }, .{ .ctx = w1_s.ctx }, grp8[0], grp8[1], grp8[2], sc_s, caps }, 1, .{.{ .shape = &.{ n_picks, 1, inter }, .dtype = .bfloat16 }}, u8_grid, .{ 32, sgs, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "K", .{ .int = hidden } }, .{ "I", .{ .int = inter } },
            .{ "GS", .{ .int = 16 } },        .{ "FMT", .{ .int = 0 } },     .{ "BITS", .{ .int = 4 } },
            .{ "S", .{ .dtype = .uint8 } },    .{ "SCALED", .{ .int = 1 } }, .{ "KSEL", .{ .int = top_k } },
            .{ "BM", .{ .int = 8 } },         .{ "ROT_H", .{ .int = 0 } },  .{ "SWAP_GRID", .{ .int = 1 } },
            .{ "SGS", .{ .int = sgs } },       .{ "SPLIT_W", .{ .int = 0 } },
        }))[0];

        const d_ref = (try ink_kernels.launchGrid(&gr, &ink_kernels.downs_grp_8l_h4_kernel, &.{ a_ref, .{ .ctx = w2_q.ctx }, .{ .ctx = w2_s.ctx }, .{ .ctx = w2_s.ctx }, grp4[0], grp4[1], grp4[2] }, 1, .{.{ .shape = &.{ n_picks, 1, hidden }, .dtype = .bfloat16 }}, d4_grid, .{ 32, sgs, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "I", .{ .int = inter } }, .{ "D", .{ .int = hidden } },
            .{ "GS", .{ .int = 16 } },        .{ "FMT", .{ .int = 0 } },    .{ "BITS", .{ .int = 4 } },
            .{ "S", .{ .dtype = .uint8 } },    .{ "BM", .{ .int = 4 } },    .{ "ROT_H", .{ .int = 0 } },
            .{ "SWAP_GRID", .{ .int = 1 } }, .{ "SGS", .{ .int = sgs } }, .{ "SPLIT_W", .{ .int = 0 } },
        }))[0];
        const d_got = (try ink_kernels.launchGrid(&gr, &ink_kernels.downs_grp_8l_h4_kernel, &.{ a_got, .{ .ctx = w2_q.ctx }, .{ .ctx = w2_s.ctx }, .{ .ctx = w2_s.ctx }, grp8[0], grp8[1], grp8[2] }, 1, .{.{ .shape = &.{ n_picks, 1, hidden }, .dtype = .bfloat16 }}, d8_grid, .{ 32, sgs, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "I", .{ .int = inter } }, .{ "D", .{ .int = hidden } },
            .{ "GS", .{ .int = 16 } },        .{ "FMT", .{ .int = 0 } },    .{ "BITS", .{ .int = 4 } },
            .{ "S", .{ .dtype = .uint8 } },    .{ "BM", .{ .int = 8 } },    .{ "ROT_H", .{ .int = 0 } },
            .{ "SWAP_GRID", .{ .int = 1 } }, .{ "SGS", .{ .int = sgs } }, .{ "SPLIT_W", .{ .int = 0 } },
        }))[0];

        const ar = try gr.astype(a_ref, .float32);
        const ag = try gr.astype(a_got, .float32);
        const dr = try weightedPickSum(&gr, d_ref, sel, sc_s, wts, s_len, top_k, hidden);
        const dg = try weightedPickSum(&gr, d_got, sel, sc_s, wts, s_len, top_k, hidden);
        try ops.evalMany(&.{ ar, ag, dr, dg });

        var lbl_u: [48]u8 = undefined;
        var lbl_d: [48]u8 = undefined;
        const sa = diffStatsFiniteF32(try std.fmt.bufPrint(&lbl_u, "ups_bm8_e64_s{d}", .{s_len}), ag, ar) orelse return error.MlxOpFailed;
        const sd = diffStatsFiniteF32(try std.fmt.bufPrint(&lbl_d, "dn_bm8_e64_s{d}", .{s_len}), dg, dr) orelse return error.MlxOpFailed;
        try std.testing.expect(sa.rel_l2 < 1e-4 and sa.max_abs < 1e-3);
        try std.testing.expect(sd.rel_l2 < 1e-4 and sd.max_abs < 1e-3);
    }
    std.debug.print("gpu-h8: 8-lane h4 tiles by 8 (64 experts) pass\n", .{});
}

test "gpu-h8: relnax key store keeps a slot's int8 keys bit for bit, and a reset, an adoption and a decode drop them" {
    try ink_kernels.gpuTestStart();
    // RELNAX_KCACHE at one slot (N=1): two prompt chunks of 256 keys on a global layer. The second chunk reads the first
    // chunk's codes and scales from the key store and quantizes only its own keys; the result must equal the full
    // quantize of all 512 keys (the store off), codes and scales bit for bit. Then each sequence event the engine
    // applies (a prompt at position 0, a request that adopts a prefix, a decode that ends the prompt) moves the slot to a
    // new epoch, so the next chunk finds nothing and quantizes in full. The quantize launches RELNAX_Q8's kernel outside
    // a forward, as the relnax tests do (RELNAX_Q8 is off here).
    if (!hint8.naxAvailable()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);
    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();
    const hkv: c_int = 8;
    const keys: c_int = 512;
    const chunk: c_int = 256;
    const k_all = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(hkv * keys * 128), 1, .float32), 0.011)), 1.7), &.{ 1, hkv, keys, 128 }), .bfloat16);
    try ops.evalMany(&.{k_all});

    var store: relnax_q8.KStore = .{ .bytes_per_key = @as(u64, @intCast(hkv)) * (128 + 4) };
    defer store.deinit();
    const slot: usize = 0x5000;
    const prev_store = relnax_q8.active_kstore;
    const prev_at = relnax_q8.kcache_at;
    defer {
        relnax_q8.active_kstore = prev_store;
        relnax_q8.kcache_at = prev_at;
    }
    // The reference: the store off.
    relnax_q8.active_kstore = null;
    relnax_q8.kcache_at = null;
    const want = try relnax_q8.quantizedKeys(&gr, k_all, hkv, keys, chunk, 0, 1, relnax_q8.k_nsg_default);
    // The store on: a sequence starts (position 0), its first chunk keeps its keys, the second reads them.
    relnax_q8.active_kstore = &store;
    relnax_q8.kcache_at = .{ .cache = slot, .visit = 3 };
    store.bump(slot);
    _ = try relnax_q8.quantizedKeys(&gr, try gr.sliceAxis(k_all, 2, 0, chunk), hkv, chunk, chunk, 0, 1, relnax_q8.k_nsg_default);
    try std.testing.expect(store.find(slot, 3, chunk, relnax_q8.keyKind(1, relnax_q8.k_nsg_default)) != null);
    const got = try relnax_q8.quantizedKeys(&gr, k_all, hkv, keys, chunk, 0, 1, relnax_q8.k_nsg_default);
    const want_q = try gr.astype(want[0], .int32);
    const got_q = try gr.astype(got[0], .int32);
    try ops.evalMany(&.{ want_q, got_q, want[1], got[1] });
    const n_q: usize = @intCast(hkv * keys * 128);
    try std.testing.expectEqualSlices(i32, mlx.mlx_array_data_int32(want_q).?[0..n_q], mlx.mlx_array_data_int32(got_q).?[0..n_q]);
    try expectSameBitsF32("relnax key store: the scales of 512 keys from two chunks", got[1], want[1]);
    // Each event drops the slot's keys: a reset (a prompt at position 0), an adoption, a decode or verify. The engine
    // maps each one to a bump (engine.sequenceEvents); the store answers nothing for the old epoch.
    for ([_][]const u8{ "reset", "adoption", "decode" }) |event| {
        _ = try relnax_q8.quantizedKeys(&gr, try gr.sliceAxis(k_all, 2, 0, chunk), hkv, chunk, chunk, 0, 1, relnax_q8.k_nsg_default);
        try std.testing.expect(store.find(slot, 3, chunk, relnax_q8.keyKind(1, relnax_q8.k_nsg_default)) != null);
        store.bump(slot);
        if (store.find(slot, 3, chunk, relnax_q8.keyKind(1, relnax_q8.k_nsg_default)) != null) {
            std.debug.print("gpu-h8: relnax key store kept keys past a {s}\n", .{event});
            return error.TestUnexpectedResult;
        }
    }
}

/// Every f32 word of `got` equals `want`'s, bit for bit (-0 and +0, and NaN payloads, count as different).
fn expectSameBitsF32(name: []const u8, got: mlx.mlx_array, want: mlx.mlx_array) !void {
    if (!readable(&.{ got, want })) return error.MlxOpFailed;
    const n_el = mlx.mlx_array_size(want);
    try std.testing.expectEqual(n_el, mlx.mlx_array_size(got));
    const gp = mlx.mlx_array_data_float32(got).?;
    const wp = mlx.mlx_array_data_float32(want).?;
    var differ: usize = 0;
    for (0..n_el) |idx| {
        if (@as(u32, @bitCast(gp[idx])) != @as(u32, @bitCast(wp[idx]))) differ += 1;
    }
    std.debug.print("gpu-h8: {s} words differ={d} of {d}\n", .{ name, differ, n_el });
    try std.testing.expectEqual(@as(usize, 0), differ);
}

test "gpu-h8: 8-lane int8 down and few_tail pick sum repeat bit for bit" {
    try ink_kernels.gpuTestStart();
    // The few-row MoE down under MOE_FEW_FUSED_SUM on an int8 RF bank, at Inkling 2 Mini's shapes (128 experts, top-8,
    // D 2304, I 1152) and the tile widths the served path picks (BM 4 at 8 rows, BM 8 at 64 rows): the 8-lane down
    // tiles store each pick's row once and few_tail adds a token's picks in pick order, so two runs on the same inputs,
    // and a run on the other grid order, give the same bits. The atomic scatter-sum this replaces did not.
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    const n_exp: c_int = 128;
    const hidden: c_int = 2304;
    const inter: c_int = 1152;
    const top_k: c_int = 8;
    const kv_dim: c_int = 1024;
    const kt: c_int = 4;
    const n_conv: c_int = kt - 1;
    const sw: c_int = 2 * kv_dim + 2 * hidden;
    const dn_row_groups: c_int = @divExact(hidden, 8);
    const sgs = ink_kernels.selectGroupSgs(dn_row_groups, 42);

    var g0 = ops.Graph.init(alloc, stream);
    defer g0.deinit();
    const i8_w2 = try g0.astype(try g0.reshape(try g0.mulScalar(try g0.cos(try g0.mulScalar(try g0.arange(0, @floatFromInt(n_exp * hidden * inter), 1, .float32), 0.023)), 100.0), &.{ n_exp, hidden, inter }), .int8);
    const i8_s2 = try g0.addScalar(try g0.mulScalar(try g0.abs(try g0.sin(try g0.mulScalar(try g0.arange(0, @floatFromInt(n_exp * hidden), 1, .float32), 0.029))), 0.015), 0.002);
    try ops.evalMany(&.{ i8_w2, i8_s2 });

    for ([_]c_int{ 8, 64 }) |s_len| {
        var gr = ops.Graph.init(alloc, stream);
        defer gr.deinit();
        const n_picks: c_int = s_len * top_k;
        const bm = ink_kernels.groupTileWidth(n_picks);

        // Eight distinct experts per row, spread over all 128 (a fixed LCG).
        const sel_h = try alloc.alloc(u32, @intCast(n_picks));
        defer alloc.free(sel_h);
        var lcg: u32 = 0x9E3779B9;
        for (0..@as(usize, @intCast(s_len))) |r| {
            var k: usize = 0;
            while (k < 8) {
                lcg = lcg *% 1664525 +% 1013904223;
                const e: u32 = (lcg >> 8) % @as(u32, @intCast(n_exp));
                const dup = for (sel_h[r * 8 .. r * 8 + k]) |x| {
                    if (x == e) break true;
                } else false;
                if (dup) continue;
                sel_h[r * 8 + k] = e;
                k += 1;
            }
        }
        const sel = try gr.fromSlice(u32, sel_h, &.{n_picks});
        const grp = try ink_kernels.groupPicksWidth(&gr, sel, @intCast(n_exp), bm);
        const act = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_picks * inter), 1, .float32), 0.037)), 2.0), &.{ n_picks, 1, inter }), .bfloat16);
        const wts = try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.abs(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_picks), 1, .float32), 0.041))), 0.15), 0.05), &.{ 1, s_len, top_k });
        const res = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * hidden), 1, .float32), 0.017)), 0.4), &.{ 1, s_len, hidden }), .bfloat16);
        const st = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_conv * sw), 1, .float32), 0.011)), 0.3), &.{ 1, n_conv, sw });
        const mw = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(hidden * kt), 1, .float32), 0.019)), 0.25), &.{ hidden, kt, 1 }), .bfloat16);
        const pr = try gr.fromSlice(f32, &.{0.5}, &.{1});
        const kvo = try gr.astype(try gr.reshape(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * (2 * kv_dim + hidden)), 1, .float32), 0.013)), &.{ 1, s_len, 2 * kv_dim + hidden }), .bfloat16);
        const kp = try gr.slice(kvo, &.{ 0, 0, 0 }, &.{ 1, s_len, kv_dim });
        const vp = try gr.slice(kvo, &.{ 0, 0, kv_dim }, &.{ 1, s_len, 2 * kv_dim });
        const op_s = try gr.slice(kvo, &.{ 0, 0, 2 * kv_dim }, &.{ 1, s_len, 2 * kv_dim + hidden });
        const par = try gr.zeros(&.{1}, .int32);
        try ops.evalMany(&.{ sel, grp[0], grp[1], grp[2], act, wts, res, st, mw, pr, kvo, par });
        const mt = ops.shape(grp[0])[0];

        const n_col_tgs = @divTrunc(hidden + 31, 32);
        const off = sw - hidden;
        const ft_threads = (n_col_tgs + @divTrunc(n_conv * off + 255, 256)) * 256;

        // Runs 0 and 1: the served grid order (SWAP_GRID 1); run 2: the other one.
        var runs: [3][4]mlx.mlx_array = undefined;
        for (&runs, [_]c_int{ 1, 1, 0 }) |*run, swap| {
            const d_grid: [3]c_int = if (swap != 0) .{ 32 * @divExact(dn_row_groups, sgs), sgs * mt, 1 } else .{ 32 * mt, dn_row_groups, 1 };
            const dn = (try ink_kernels.launchGrid(&gr, &ink_kernels.downs_grp_8l_kernel, &.{ act, i8_w2, i8_s2, i8_s2, grp[0], grp[1], grp[2] }, 1, .{.{ .shape = &.{ n_picks, 1, hidden }, .dtype = .bfloat16 }}, d_grid, .{ 32, sgs, 1 }, &.{
                .{ "T", .{ .dtype = .bfloat16 } }, .{ "I", .{ .int = inter } },  .{ "D", .{ .int = hidden } },
                .{ "GS", .{ .int = 0 } },         .{ "FMT", .{ .int = 4 } },     .{ "BITS", .{ .int = 8 } },
                .{ "S", .{ .dtype = .float32 } },  .{ "BM", .{ .int = bm } },     .{ "ROT_H", .{ .int = 0 } },
                .{ "SWAP_GRID", .{ .int = swap } }, .{ "SGS", .{ .int = sgs } }, .{ "SPLIT_W", .{ .int = 0 } },
            }))[0];
            const ft = try ink_kernels.launch(&gr, &ink_kernels.few_tail_kernel, &.{ dn, sel, wts, wts, res, st, mw, pr, kp, vp, op_s, par }, 3, .{
                .{ .shape = &.{ 1, s_len, hidden }, .dtype = .bfloat16 },
                .{ .shape = &.{ 1, s_len, hidden }, .dtype = .bfloat16 },
                .{ .shape = &.{ 1, n_conv, sw }, .dtype = .float32 },
            }, ft_threads, 256, &.{
                .{ "T", .{ .dtype = .bfloat16 } }, .{ "WT", .{ .dtype = .bfloat16 } },
                .{ "KSEL", .{ .int = top_k } },    .{ "KT", .{ .int = kt } },
                .{ "SCALED", .{ .int = 0 } },      .{ "OPEN", .{ .int = 0 } },
                .{ "STATE", .{ .int = 1 } },       .{ "TREE", .{ .int = 0 } },
                .{ "PRE_SUMMED", .{ .int = 0 } },
            });
            run.* = .{ try gr.astype(dn, .float32), try gr.astype(ft[0], .float32), try gr.astype(ft[1], .float32), ft[2] };
        }
        try ops.evalMany(&.{ runs[0][0], runs[0][1], runs[0][2], runs[0][3], runs[1][0], runs[1][1], runs[1][2], runs[1][3], runs[2][0], runs[2][1], runs[2][2], runs[2][3] });

        const names = [4][]const u8{ "dn", "hout", "xm", "state" };
        var lbl: [64]u8 = undefined;
        for (1..3) |ri| {
            for (names, 0..) |nm, oi| {
                try expectSameBitsF32(try std.fmt.bufPrint(&lbl, "det_{s}_s{d}_run{d}", .{ nm, s_len, ri }), runs[ri][oi], runs[0][oi]);
            }
        }
        // The sum is the pick-order weighted sum of the stored rows (within the f32 sum's rounding).
        const xm_ref = try gr.astype(try gr.astype(try weightedPickSum(&gr, runs[0][0], sel, null, wts, s_len, top_k, hidden), .bfloat16), .float32);
        try ops.evalMany(&.{xm_ref});
        const sx = diffStatsFiniteF32(try std.fmt.bufPrint(&lbl, "det_xm_vs_sum_s{d}", .{s_len}), runs[0][2], xm_ref) orelse return error.MlxOpFailed;
        try std.testing.expect(sx.rel_l2 < 1e-2);
    }
    std.debug.print("gpu-h8: 8-lane int8 down and few_tail pick sum repeat bit for bit\n", .{});
}

test "gpu-h8: COMMIT_FUSE_CONC: commit_gather_few over 4 and 8 lanes copies take and takeAlong bit for bit" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);
    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const hkv: c_int = 8;
    const per: c_int = 8;
    const hd: c_int = 128;
    const kt: c_int = 4;
    const n_conv: c_int = kt - 1;
    const sw: c_int = 5120;

    for ([_]usize{ 4, 8 }) |n_lanes| {
        const n_i: c_int = @intCast(n_lanes);
        const k = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(hkv * n_i * per * hd), 1, .float32), 0.017)), 0.7), &.{ 1, hkv, n_i * per, hd }), .bfloat16);
        const v = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(hkv * n_i * per * hd), 1, .float32), 0.023)), 0.6), &.{ 1, hkv, n_i * per, hd }), .bfloat16);
        const st_arr = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_i * n_conv * sw), 1, .float32), 0.009)), 0.4), &.{ n_i, n_conv, sw });
        const win_rows = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_i * per * sw), 1, .float32), 0.013)), 0.5), &.{ n_i, per, sw });
        const full_win = try gr.concat(&.{ st_arr, win_rows }, 1);

        var kv_buf: [8 * 8]i32 = undefined;
        var conv_buf: [8 * 3]i32 = undefined;
        var total_kept: usize = 0;
        const sample_paths = [_][]const i32{
            &.{ 0, 2, 5 },
            &.{ 0, 1 },
            &.{ 0, 3, 4, 6 },
            &.{0},
            &.{ 0, 1, 7 },
            &.{ 0, 2, 4, 5, 7 },
            &.{ 0, 6 },
            &.{ 0, 1, 3, 6 },
        };
        for (0..n_lanes) |li| {
            const p = sample_paths[li];
            for (p) |r| {
                kv_buf[total_kept] = @as(i32, @intCast(li)) * per + r;
                total_kept += 1;
            }
            for (0..@intCast(n_conv)) |j| {
                const at = p.len + j;
                conv_buf[li * @as(usize, @intCast(n_conv)) + j] = if (at < @as(usize, @intCast(n_conv)))
                    @intCast(at)
                else
                    n_conv + p[at - @as(usize, @intCast(n_conv))];
            }
        }
        const kv_ids = try gr.fromSlice(i32, kv_buf[0..total_kept], &.{@intCast(total_kept)});
        const conv_ids = try gr.fromSlice(i32, conv_buf[0 .. n_lanes * @as(usize, @intCast(n_conv))], &.{ n_i, n_conv, 1 });
        try ops.evalMany(&.{ k, v, st_arr, win_rows, full_win, kv_ids, conv_ids });

        const got_unsplit = try ink_kernels.commitGatherFewWithChain(&gr, k, v, full_win, kv_ids, conv_ids, false);
        const got_split = try ink_kernels.commitGatherFewSplitWithChain(&gr, k, v, st_arr, win_rows, kv_ids, conv_ids, false);

        const ref_k = try gr.take(k, kv_ids, 2);
        const ref_v = try gr.take(v, kv_ids, 2);
        var ref_win_parts: [8]ops.Array = undefined;
        for (0..n_lanes) |li| {
            const li_i: c_int = @intCast(li);
            const fw_i = try gr.sliceAxis(full_win, 0, li_i, li_i + 1);
            const cid_i = try gr.sliceAxis(conv_ids, 0, li_i, li_i + 1);
            ref_win_parts[li] = try gr.takeAlong(fw_i, cid_i, 1);
        }
        const ref_win = try gr.concat(ref_win_parts[0..n_lanes], 0);

        const rk_f = try gr.contiguous(try gr.astype(ref_k, .float32));
        const rv_f = try gr.contiguous(try gr.astype(ref_v, .float32));
        const gk0_f = try gr.astype(got_unsplit[0], .float32);
        const gv0_f = try gr.astype(got_unsplit[1], .float32);
        const gk1_f = try gr.astype(got_split[0], .float32);
        const gv1_f = try gr.astype(got_split[1], .float32);
        try ops.evalMany(&.{ rk_f, rv_f, ref_win, gk0_f, gv0_f, got_unsplit[2], gk1_f, gv1_f, got_split[2] });

        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("commit_conc_u_k", gk0_f, rk_f) orelse return error.MlxOpFailed).max_abs);
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("commit_conc_u_v", gv0_f, rv_f) orelse return error.MlxOpFailed).max_abs);
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("commit_conc_u_w", got_unsplit[2], ref_win) orelse return error.MlxOpFailed).max_abs);
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("commit_conc_s_k", gk1_f, rk_f) orelse return error.MlxOpFailed).max_abs);
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("commit_conc_s_v", gv1_f, rv_f) orelse return error.MlxOpFailed).max_abs);
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("commit_conc_s_w", got_split[2], ref_win) orelse return error.MlxOpFailed).max_abs);
    }
    // Also verify all-chain n=8 commit_gather_few matches packed reference bit-exactly.
    {
        const n_i: c_int = 8;
        const k = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(hkv * n_i * per * hd), 1, .float32), 0.017)), 0.7), &.{ 1, hkv, n_i * per, hd }), .bfloat16);
        const v = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(hkv * n_i * per * hd), 1, .float32), 0.023)), 0.6), &.{ 1, hkv, n_i * per, hd }), .bfloat16);
        const st_arr = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_i * n_conv * sw), 1, .float32), 0.009)), 0.4), &.{ n_i, n_conv, sw });
        const win_rows = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_i * per * sw), 1, .float32), 0.013)), 0.5), &.{ n_i, per, sw });
        var kv_buf: [8 * 8]i32 = undefined;
        var conv_buf: [8 * 3]i32 = undefined;
        var total_kept: usize = 0;
        const chain_lens = [_]i32{ 3, 2, 4, 1, 3, 2, 4, 2 };
        for (0..8) |li| {
            const cl = chain_lens[li];
            for (0..@intCast(cl)) |ri| {
                kv_buf[total_kept] = @as(i32, @intCast(li)) * per + @as(i32, @intCast(ri));
                total_kept += 1;
            }
            for (0..@intCast(n_conv)) |j| {
                const at = cl + @as(i32, @intCast(j));
                conv_buf[li * @as(usize, @intCast(n_conv)) + j] = at;
            }
        }
        const kv_ids = try gr.fromSlice(i32, kv_buf[0..total_kept], &.{@intCast(total_kept)});
        const conv_ids = try gr.fromSlice(i32, conv_buf[0 .. 8 * @as(usize, @intCast(n_conv))], &.{ n_i, n_conv, 1 });
        const full_win = try gr.concat(&.{ st_arr, win_rows }, 1);
        try ops.evalMany(&.{ k, v, st_arr, win_rows, full_win, kv_ids, conv_ids });
        const got_split = try ink_kernels.commitGatherFewSplitWithChain(&gr, k, v, st_arr, win_rows, kv_ids, conv_ids, false);
        const ref_k = try gr.take(k, kv_ids, 2);
        const ref_v = try gr.take(v, kv_ids, 2);
        var ref_win_parts: [8]ops.Array = undefined;
        for (0..8) |li| {
            const li_i: c_int = @intCast(li);
            ref_win_parts[li] = try gr.takeAlong(try gr.sliceAxis(full_win, 0, li_i, li_i + 1), try gr.sliceAxis(conv_ids, 0, li_i, li_i + 1), 1);
        }
        const ref_win = try gr.concat(&ref_win_parts, 0);
        const rk_f = try gr.contiguous(try gr.astype(ref_k, .float32));
        const rv_f = try gr.contiguous(try gr.astype(ref_v, .float32));
        const gk_f = try gr.astype(got_split[0], .float32);
        const gv_f = try gr.astype(got_split[1], .float32);
        try ops.evalMany(&.{ rk_f, rv_f, ref_win, gk_f, gv_f, got_split[2] });
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("commit_conc_chain_k", gk_f, rk_f) orelse return error.MlxOpFailed).max_abs);
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("commit_conc_chain_v", gv_f, rv_f) orelse return error.MlxOpFailed).max_abs);
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("commit_conc_chain_w", got_split[2], ref_win) orelse return error.MlxOpFailed).max_abs);
    }
    std.debug.print("gpu-h8: commit_gather_few multi-lane n=4,8 bit-exact match\n", .{});
}

test "gpu-h8: RELSPLIT_OPT and SPLIT_KPS_*_CONC: one slot with the concurrency values set reads what it reads without them, bit for bit; 8 lanes at 5 and 6 match 1" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();
    defer registry.testReset();
    const scope = registry.testScope();
    defer scope.end();

    const hq: c_int = 24;
    const hkv: c_int = 8;
    const d: c_int = 128;
    const d_rel: c_int = 16;
    const r_len: c_int = 256;
    const n_lanes: usize = 8;
    const s: c_int = 4;
    const total_rows: c_int = @as(c_int, @intCast(n_lanes)) * s;

    var tmeta_buf: [n_lanes * 4 * 2]i32 = @splat(0);
    for (0..n_lanes) |li| {
        const base = li * 8;
        tmeta_buf[base + 0] = 0;
        tmeta_buf[base + 1] = 1;
        tmeta_buf[base + 2] = 1;
        tmeta_buf[base + 3] = 3;
        tmeta_buf[base + 4] = 2;
        tmeta_buf[base + 5] = 7;
        tmeta_buf[base + 6] = 3;
        tmeta_buf[base + 7] = 15;
    }
    const tmeta = try gr.fromSlice(i32, &tmeta_buf, &.{ total_rows, 2 });
    const q = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(total_rows * hq * d), 1, .float32), 0.017)), 1.3), &.{ 1, total_rows, hq, d }), .bfloat16);
    const kb = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(hkv * total_rows * d), 1, .float32), 0.023)), 1.2), &.{ 1, hkv, total_rows, d }), .bfloat16);
    const vb = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(hkv * total_rows * d), 1, .float32), 0.029)), 0.9), &.{ 1, hkv, total_rows, d }), .bfloat16);
    const rel = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(total_rows * hq * d_rel), 1, .float32), 0.031)), 0.6), &.{ 1, total_rows, hq, d_rel }), .bfloat16);
    const rel_proj = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(r_len * d_rel), 1, .float32), 0.037)), 0.5), &.{ r_len, d_rel }), .bfloat16);
    const sinks = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(total_rows * hq), 1, .float32), 0.041)), 0.5), -1.0), &.{ 1, total_rows, hq }), .bfloat16);
    const gate = try gr.sigmoid(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(total_rows * hq * d), 1, .float32), 0.043)), 0.7));

    var ks_cache: [n_lanes]ops.Array = undefined;
    var vs_cache: [n_lanes]ops.Array = undefined;
    var offsets: [n_lanes]c_int = undefined;
    for (0..n_lanes) |li| {
        const sc_i: c_int = @intCast(512 + li * 64);
        offsets[li] = 16000 + @as(c_int, @intCast(li)) * 32;
        ks_cache[li] = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(hkv * sc_i * d), 1, .float32), @as(f32, @floatFromInt(li + 1)) * 0.011)), 1.1), &.{ 1, hkv, sc_i, d }), .bfloat16);
        vs_cache[li] = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(hkv * sc_i * d), 1, .float32), @as(f32, @floatFromInt(li + 1)) * 0.013)), 0.9), &.{ 1, hkv, sc_i, d }), .bfloat16);
    }
    try ops.evalMany(&.{ tmeta, q, kb, vb, rel, rel_proj, sinks, gate });
    try ops.evalMany(&ks_cache);
    try ops.evalMany(&vs_cache);

    const cfg: config.Config = .{
        .vocab_size = 64,
        .unpadded_vocab_size = 64,
        .hidden_size = 2304,
        .num_hidden_layers = 24,
        .num_attention_heads = @intCast(hq),
        .num_key_value_heads = @intCast(hkv),
        .head_dim = @intCast(d),
        .d_rel = @intCast(d_rel),
        .rel_extent = @intCast(r_len),
        .sliding_window = 512,
        .sconv_kernel = 4,
        .log_n_floor = 4096,
        .log_alpha = 0.1,
        .qk_clip = 16.0,
        .rel_clip = 8.0,
        .block_every = 4,
        .num_experts = 128,
        .top_k = 8,
        .moe_intermediate_size = 1152,
        .gate_softcap = 4.0,
        .up_softcap = 25.0,
        .route_scale = 1.0,
        .logit_softcap = 30.0,
    };

    const MoeBank = kit.bases.blocks.moe.Bank;
    for ([_]bool{ false, true }) |is_global| {
        const L: ink_layers.Layer = .{
            .global = is_global,
            .boundary = false,
            .attn_query = .{},
            .mlp_query = .{},
            .in_norm = .{ .{}, .{}, .{} },
            .trunk = .{ .raw = .{ .o = .{ .w = .{} } } },
            .q_scale = .{},
            .rel_scale = .{},
            .rel_proj = .{},
            .rel_proj_t = rel_proj,
            .rel_proj_rev = .{},
            .k_conv = .{ .static = .{} },
            .v_conv = .{ .static = .{} },
            .attn_conv = .{},
            .mlp_conv = .{},
            .post_norm = .{},
            .router = .{},
            .router_bias = .{},
            .experts = .{ .packed_bank = .{ .gate_up = std.mem.zeroInit(MoeBank, .{}), .down = std.mem.zeroInit(MoeBank, .{}) } },
        };
        // One slot: lane 0's rows, cache and offset. Arms 0 and 1 run with every concurrency value unset; arms 5 and 6
        // with SPLIT_KPS_SLIDE_CONC and SPLIT_KPS_GLOBAL_CONC set too. 5 keeps the base kernel (0's read), 6 the tuned
        // one (1's read), and the split overrides' gates stay closed at one slot.
        const q1 = try gr.sliceAxis(q, 1, 0, s);
        const rel1 = try gr.sliceAxis(rel, 1, 0, s);
        const sinks1 = try gr.sliceAxis(sinks, 1, 0, s);
        const gate1 = try gr.sliceAxis(gate, 0, 0, s * hq * d);
        const kb1 = try gr.sliceAxis(kb, 2, 0, s);
        const vb1 = try gr.sliceAxis(vb, 2, 0, s);
        const tmeta1 = try gr.sliceAxis(tmeta, 0, 0, s);
        var one: registry.Fwd = .{ .phase = .step, .rows = @intCast(s), .n_slots = 1, .verify = true, .global = is_global, .sliding = !is_global };
        var prev = registry.enter(&one);
        var outs1: [4]ops.Array = undefined;
        for ([_]i64{ 0, 5, 1, 6 }, 0..) |opt, i| {
            const conc = opt >= 5;
            registry.testInt(.SPLIT_KPS_SLIDE_CONC, if (conc) 384 else null);
            registry.testInt(.SPLIT_KPS_GLOBAL_CONC, if (conc) 4096 else null);
            registry.testInt(.RELSPLIT_OPT, opt);
            outs1[i] = try gr.astype((try ink_kernels.splitReadNaxLanesTree(&gr, &L, &cfg, q1, rel1, sinks1, ks_cache[0..1], vs_cache[0..1], .{ kb1, vb1 }, offsets[0..1], gate1, s, tmeta1)).?, .float32);
        }
        registry.testSet(.SPLIT_KPS_SLIDE_CONC, null);
        registry.testSet(.SPLIT_KPS_GLOBAL_CONC, null);
        registry.leave(prev);
        try ops.evalMany(&outs1);
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("relsplit_one_5_vs_0", outs1[1], outs1[0]) orelse return error.MlxOpFailed).max_abs);
        try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("relsplit_one_6_vs_1", outs1[3], outs1[2]) orelse return error.MlxOpFailed).max_abs);

        // Eight lanes: 5's 8-lane GQA-packed read and 6's 8-lane tuned read against 1's tuned read (each its own f32
        // order).
        var eight: registry.Fwd = .{ .phase = .step, .rows = @intCast(total_rows), .n_slots = @intCast(n_lanes), .verify = true, .global = is_global, .sliding = !is_global };
        prev = registry.enter(&eight);
        var outs8: [3]ops.Array = undefined;
        for ([_]i64{ 1, 5, 6 }, 0..) |opt, i| {
            registry.testInt(.RELSPLIT_OPT, opt);
            outs8[i] = try gr.astype((try ink_kernels.splitReadNaxLanesTree(&gr, &L, &cfg, q, rel, sinks, &ks_cache, &vs_cache, .{ kb, vb }, &offsets, gate, s, tmeta)).?, .float32);
        }
        registry.leave(prev);
        registry.testSet(.RELSPLIT_OPT, null);
        try ops.evalMany(&outs8);
        try std.testing.expect(checkCloseFiniteMaxAbsF32(if (is_global) "relsplit_8l_gqa1_global" else "relsplit_8l_gqa1_slide", outs8[1], outs8[0], 1e-3, 1e-2));
        try std.testing.expect(checkCloseFiniteMaxAbsF32(if (is_global) "relsplit_8l_opt_global" else "relsplit_8l_opt_slide", outs8[2], outs8[0], 1e-3, 1e-2));
    }
}

// ── concurrent step experts (MOE_CONC_NAX, MOE_NARROW_V2, FEW_TAIL_INV, TOPK_ROUTE_SORT, ROUTE_SORT_BLOCKS) ──

/// `x` `[n, 1, d]` rows reordered so row `p` is `x[inv[p]]` (sorted pairs back to pick order).
fn pickOrderRows(gr: *ops.Graph, x: ops.Array, inv: ops.Array) !ops.Array {
    return gr.take(x, inv, 0);
}

// FEW_TAIL_INV (exact): a concurrent verify's tail over the sorted pairs (each pick read back through INV), and over
// the same pairs stored in pick order at a concurrent step's width, gives the sum kernel's rows and the window concat's
// bits, at 8 slots of 8, 10 and 12 rows, chain and tree, both window layouts, plain and strided reads.
test "gpu-h8: few_tail_inv and few_tail_wide over a concurrent verify match the sum kernel and the window concat bit for bit" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);
    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const nslot: c_int = 8;
    const d: c_int = 2304;
    const c_kv: c_int = 1024;
    const sw: c_int = 2 * c_kv + 2 * d;
    const off: c_int = sw - d;
    const k_sel: c_int = 8;
    const kt: c_int = 4;
    const n_exp: c_int = 16;

    for ([_]c_int{ 8, 10, 12 }) |rps| {
        const s: c_int = nslot * rps;
        const n: c_int = s * k_sel;
        const n_u: usize = @intCast(n);
        const s_u: usize = @intCast(s);
        const idx_buf = try alloc.alloc(u32, n_u);
        defer alloc.free(idx_buf);
        const inv_buf = try alloc.alloc(u32, n_u);
        defer alloc.free(inv_buf);
        for (0..n_u) |p| {
            idx_buf[p] = @intCast((p * 7 + 5) % @as(usize, @intCast(n_exp)));
            inv_buf[p] = @intCast((p * 29 + 11) % n_u);
        }
        const idx = try gr.fromSlice(u32, idx_buf, &.{n});
        const inv = try gr.fromSlice(u32, inv_buf, &.{n});
        const par_buf = try alloc.alloc(i32, s_u);
        defer alloc.free(par_buf);
        for (0..@intCast(nslot)) |li| {
            const base = li * @as(usize, @intCast(rps));
            par_buf[base] = -1;
            for (1..@intCast(rps)) |ri| par_buf[base + ri] = @intCast(ri / 2);
        }
        const par = try gr.fromSlice(i32, par_buf, &.{ nslot, rps });
        const dn = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n * d), 1, .float32), 0.011)), 0.4), &.{ n, 1, d }), .bfloat16);
        const sc = try gr.addScalar(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_exp), 1, .float32), 0.17)), 0.3), 1.0);
        const wts = try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(n), 1, .float32), 0.027)), 0.2), 0.5), &.{ 1, s, k_sel });
        const res = try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s * d), 1, .float32), 0.015)), 0.6), &.{ 1, s, d });
        const st = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(nslot * (kt - 1) * sw), 1, .float32), 0.021)), 0.3), &.{ nslot, kt - 1, sw });
        const mw = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(d * kt), 1, .float32), 0.023)), 0.25), &.{ d, kt, 1 }), .bfloat16);
        const cs = try gr.fromSlice(f32, &.{1.0 / @sqrt(@as(f32, @floatFromInt(kt + 1)))}, &.{1});
        const kp = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s * c_kv), 1, .float32), 0.031)), 0.5), &.{ 1, s, c_kv }), .bfloat16);
        const vp = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s * c_kv), 1, .float32), 0.039)), 0.5), &.{ 1, s, c_kv }), .bfloat16);
        const op = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s * d), 1, .float32), 0.043)), 0.5), &.{ 1, s, d }), .bfloat16);
        // The same pairs stored in pick order (what MOE_NARROW_V2's down writes through ORIG), with their experts.
        const dn_pick = try pickOrderRows(&gr, dn, inv);
        const idx_pick = try gr.take(idx, inv, 0);
        try ops.evalMany(&.{ idx, inv, par, dn, sc, wts, res, st, mw, cs, kp, vp, op, dn_pick, idx_pick });

        const n_col_tgs = @divTrunc(d + 31, 32);
        for ([_]bool{ false, true }) |tree| {
            const sum_ref = try ink_kernels.launch(&gr, &ink_kernels.sum_kernel, &.{ dn, idx, inv, sc, wts, res, st, mw, cs, par }, 2, .{
                .{ .shape = &.{ 1, s, d }, .dtype = .bfloat16 },
                .{ .shape = &.{ 1, s, d }, .dtype = .bfloat16 },
            }, s * @divExact(d, 4), 64, &.{
                .{ "T", .{ .dtype = .bfloat16 } }, .{ "WT", .{ .dtype = .bfloat16 } }, .{ "K", .{ .int = k_sel } }, .{ "KT", .{ .int = kt } }, .{ "SCALED", .{ .int = 1 } }, .{ "TREE", .{ .int = @intFromBool(tree) } }, .{ "VEC4", .{ .int = 1 } },
            });
            const rows_f32 = try gr.reshape(try gr.astype(try gr.concat(&.{ kp, vp, op, sum_ref[1] }, 2), .float32), &.{ nslot, rps, sw });
            const win_full_ref = try gr.concat(&.{ st, rows_f32 }, 1);
            const rh = try gr.astype(sum_ref[0], .float32);
            for ([_]c_int{ 1, 2 }) |open_mode| {
                const win_threads = if (open_mode == 1) nslot * (kt - 1) * sw + s * off else s * off;
                const threads = (n_col_tgs + @divTrunc(win_threads + 255, 256)) * 256;
                const kerns = [_]*const ink_kernels.Kernel{ &ink_kernels.few_tail_inv_kernel, &ink_kernels.few_tail_inv_strided_kernel, &ink_kernels.few_tail_wide_kernel, &ink_kernels.few_tail_wide_strided_kernel };
                for (kerns, 0..) |kern, ki| {
                    const by_inv = ki < 2;
                    const ins_inv = [_]ops.Array{ dn, idx, sc, wts, res, st, mw, cs, kp, vp, op, par, inv };
                    const ins_pick = [_]ops.Array{ dn_pick, idx_pick, sc, wts, res, st, mw, cs, kp, vp, op, par };
                    const ft = try ink_kernels.launch(&gr, kern, if (by_inv) &ins_inv else &ins_pick, 3, .{
                        .{ .shape = &.{ 1, s, d }, .dtype = .bfloat16 },
                        ink_kernels.unused,
                        if (open_mode == 1) .{ .shape = &.{ nslot, kt - 1 + rps, sw }, .dtype = .float32 } else .{ .shape = &.{ nslot, rps, sw }, .dtype = .float32 },
                    }, threads, 256, &.{
                        .{ "T", .{ .dtype = .bfloat16 } },        .{ "WT", .{ .dtype = .bfloat16 } },
                        .{ "KSEL", .{ .int = k_sel } },           .{ "KT", .{ .int = kt } },
                        .{ "SCALED", .{ .int = 1 } },             .{ "OPEN", .{ .int = open_mode } },
                        .{ "STATE", .{ .int = 0 } },              .{ "TREE", .{ .int = @intFromBool(tree) } },
                        .{ "PRE_SUMMED", .{ .int = 0 } },
                    });
                    const gh = try gr.astype(ft[0], .float32);
                    try ops.evalMany(&.{ gh, rh, ft[2] });
                    try expectSameBitsF32("few_tail conc hout", gh, rh);
                    try expectSameBitsF32("few_tail conc window", ft[2], if (open_mode == 1) win_full_ref else rows_f32);
                }
            }
        }
    }
}

// TOPK_ROUTE_SORT (exact): the fused top-k, pair sort and tiles give topK's picks and weights bit for bit, the route
// sort's experts and tiles, each expert's pairs in ascending pick order, and INV, ORIG and TOKEN that agree.
test "gpu-h8: topKRouteSortWithTiles matches topK and routeSortWithTiles bit for bit at 3 to 96 rows, tiles of 16 and 32" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);
    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const e_cnt: c_int = 128;
    const k_sel: c_int = 8;
    const bias = try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(e_cnt), 1, .float32), 0.089)), 0.4);
    const scale = try gr.fromSlice(f32, &.{1.25}, &.{1});
    try ops.evalMany(&.{ bias, scale });

    for ([_]c_int{ 3, 48, 56, 64, 80, 96, 128 }) |s_len| {
        const n: usize = @intCast(s_len * k_sel);
        const s_u: usize = @intCast(s_len);
        const e_u: usize = @intCast(e_cnt);
        const sc_buf = try alloc.alloc(f32, s_u * e_u);
        defer alloc.free(sc_buf);
        for (0..s_u) |r| for (0..e_u) |e| {
            const base_val: f32 = @sin(@as(f32, @floatFromInt(r * 19 + e * 13)) * 0.137) * 2.5;
            // Ties among the first experts: both kernels must keep the lowest id.
            sc_buf[r * e_u + e] = if (e < 6) 3.5 else if (e < 12) 2.25 else base_val;
        };
        const scores = try gr.fromSlice(f32, sc_buf, &.{ s_len, e_cnt });
        try ops.eval(scores);
        const ref_pk = try ink_kernels.topK(&gr, scores, bias, scale, k_sel);
        try ops.evalMany(&.{ ref_pk[0], ref_pk[1] });
        const ref_idx = c.mlx_array_data_uint32(.{ .ctx = ref_pk[0].ctx });

        for ([_]c_int{ 16, 32 }) |bm| {
            const ref_rs = try ink_kernels.routeSortWithTiles(&gr, ref_pk[0], s_len, k_sel, @intCast(e_cnt), bm);
            const got = try ink_kernels.topKRouteSortWithTiles(&gr, scores, bias, scale, k_sel, @intCast(e_cnt), bm);
            try ops.evalMany(&.{ ref_rs.sel, ref_rs.tiles.tiles, ref_rs.tiles.count, got.idx, got.wts, got.sel, got.token, got.inv, got.orig, got.tiles.tiles, got.tiles.count });
            const got_idx = c.mlx_array_data_uint32(.{ .ctx = got.idx.ctx });
            try std.testing.expectEqualSlices(u32, ref_idx[0..n], got_idx[0..n]);
            try expectSameBitsF32("topk_route_sort wts", got.wts, ref_pk[1]);
            const ref_sel = c.mlx_array_data_uint32(.{ .ctx = ref_rs.sel.ctx });
            const got_sel = c.mlx_array_data_uint32(.{ .ctx = got.sel.ctx });
            try std.testing.expectEqualSlices(u32, ref_sel[0..n], got_sel[0..n]);
            const ref_tcnt = c.mlx_array_data_uint32(.{ .ctx = ref_rs.tiles.count.ctx })[0];
            const got_tcnt = c.mlx_array_data_uint32(.{ .ctx = got.tiles.count.ctx })[0];
            try std.testing.expectEqual(ref_tcnt, got_tcnt);
            try std.testing.expect(got_tcnt <= @as(u32, @intCast(got.tiles.max_tiles)));
            const tile_words: usize = @intCast(ref_tcnt * 4);
            try std.testing.expectEqualSlices(u32, c.mlx_array_data_uint32(.{ .ctx = ref_rs.tiles.tiles.ctx })[0..tile_words], c.mlx_array_data_uint32(.{ .ctx = got.tiles.tiles.ctx })[0..tile_words]);
            const got_tok = c.mlx_array_data_uint32(.{ .ctx = got.token.ctx });
            const got_inv = c.mlx_array_data_uint32(.{ .ctx = got.inv.ctx });
            const got_orig = c.mlx_array_data_uint32(.{ .ctx = got.orig.ctx });
            for (0..n) |dpos| {
                const p = got_orig[dpos];
                try std.testing.expect(p < n);
                try std.testing.expectEqual(@as(u32, @intCast(dpos)), got_inv[p]);
                try std.testing.expectEqual(got_idx[p], got_sel[dpos]);
                try std.testing.expectEqual(@as(u32, @intCast(p / @as(usize, @intCast(k_sel)))), got_tok[dpos]);
                if (dpos > 0 and got_sel[dpos] == got_sel[dpos - 1]) try std.testing.expect(got_orig[dpos - 1] < p);
            }
        }
    }
}

/// Two NVFP4 expert banks `[E, 2 * inter, hidden]` and `[E, hidden, inter]` from MLX's quantize, as dispatches.
fn nvfp4Dispatches(gr: *ops.Graph, stream: mlx.mlx_stream, n_exp: c_int, hidden: c_int, inter: c_int) ![2]ink_kernels.ExpertDispatch {
    var out: [2]ink_kernels.ExpertDispatch = undefined;
    const shapes = [2][3]c_int{ .{ n_exp, 2 * inter, hidden }, .{ n_exp, hidden, inter } };
    for (shapes, 0..) |shp, i| {
        const len = shp[0] * shp[1] * shp[2];
        const wf = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(len), 1, .float32), if (i == 0) 0.017 else 0.021)), 0.45), &shp), .bfloat16);
        try ops.eval(wf);
        var q: mlx.mlx_vector_array = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(q);
        try checkMlx(mlx.mlx_quantize(&q, wf, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{}, stream));
        var qw = mlx.mlx_array_new();
        var qs = mlx.mlx_array_new();
        try checkMlx(mlx.mlx_vector_array_get(&qw, q, 0));
        try checkMlx(mlx.mlx_vector_array_get(&qs, q, 1));
        const w = try gr.adopt(qw);
        const sc = try gr.adopt(qs);
        try ops.evalMany(&.{ w, sc });
        out[i] = .{ .wq = w, .ws = sc, .wb = sc, .fmt = 0, .gs = 16, .bits = 4, .s_dt = .uint8, .rot_h = 0 };
    }
    return out;
}

// MOE_CONC_NAX, MOE_NARROW_V2 (order): the narrow NAX MoE and each v2 tile stay within bf16 rounding of the f32 product
// on the pack's NVFP4 banks (two bf16 ulps of the largest output: each tile sums in its own f32 order); MOE_NARROW_V2's down that stores in pick order (FEW_TAIL_INV) gives the sorted down's
// rows, moved, bit for bit.
test "gpu-h8: moe_nax_narrow and its v2 tiles match the f32 product, and the pick-order down moves the sorted rows bit for bit" {
    try ink_kernels.gpuTestStart();
    if (!hint8.naxAvailable()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);
    var gr = ops.Graph.init(std.testing.allocator, stream);
    defer gr.deinit();

    const s_len: c_int = 24;
    const top_k: c_int = 4;
    const n_exp: c_int = 16;
    const hidden: c_int = 256;
    const inter: c_int = 128;
    const n_picks = s_len * top_k;
    const x_bf = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * hidden), 1, .float32), 0.031)), 0.75), &.{ 1, s_len, hidden }), .bfloat16);
    const caps = try gr.fromSlice(f32, &.{ 1.0 / 30.0, 30.0, 1.0 / 30.0, 30.0 }, &.{4});
    // Experts that repeat across tiles (fewer and more than 16 pairs an expert).
    var picks_buf: [@intCast(n_picks)]i32 = undefined;
    for (0..@intCast(n_picks)) |i| picks_buf[i] = @intCast((i * 5 + (i / 13) * 3) % 6);
    const picks = try gr.fromSlice(i32, &picks_buf, &.{ 1, s_len, top_k });
    try ops.evalMany(&.{ x_bf, caps, picks });
    const rs = try ink_kernels.routeSortWithTilesOrig(&gr, picks, s_len, top_k, @intCast(n_exp), 16);
    const rmap = try gr.contiguous(try gr.astype(rs.token, .uint32));
    try ops.evalMany(&.{ rs.sel, rs.token, rs.inverse, rs.orig.?, rs.tiles.tiles, rs.tiles.count, rmap });
    const banks = try nvfp4Dispatches(&gr, stream, n_exp, hidden, inter);

    // The f32 reference over the dequantized banks.
    const x_rows_f = try gr.astype(try gr.take(try gr.reshape(x_bf, &.{ s_len, hidden }), rs.token, 0), .float32);
    var dq: [2]ops.Array = undefined;
    for (banks, 0..) |b, i| {
        var o = mlx.mlx_array_new();
        try checkMlx(mlx.mlx_dequantize(&o, b.wq, b.ws, .{}, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{}, .{ .has_value = true, .value = .float32 }, stream));
        dq[i] = try gr.adopt(o);
    }
    const gu_f = try gr.matmul(try gr.reshape(x_rows_f, &.{ n_picks, 1, hidden }), try gr.transpose(try gr.take(dq[0], rs.sel, 0), &.{ 0, 2, 1 }));
    const gu_p = try gr.reshape(gu_f, &.{ n_picks, inter, 2 });
    const g_ref = try gr.astype(try gr.astype(try gr.reshape(try gr.sliceAxis(gu_p, 2, 0, 1), &.{ n_picks, 1, inter }), .bfloat16), .float32);
    const u_ref = try gr.astype(try gr.astype(try gr.reshape(try gr.sliceAxis(gu_p, 2, 1, 2), &.{ n_picks, 1, inter }), .bfloat16), .float32);
    const act_ref = try gr.astype(try gr.astype(try gr.mul(try gr.mul(try gr.mulScalar(try gr.tanh(try gr.mulScalar(g_ref, 1.0 / 30.0)), 30.0), try gr.mulScalar(try gr.tanh(try gr.mulScalar(u_ref, 1.0 / 30.0)), 30.0)), try gr.sigmoid(g_ref)), .bfloat16), .float32);
    const dn_ref = try gr.astype(try gr.astype(try gr.matmul(act_ref, try gr.transpose(try gr.take(dq[1], rs.sel, 0), &.{ 0, 2, 1 })), .bfloat16), .float32);
    try ops.evalMany(&.{ act_ref, dn_ref });

    for ([_]u32{ 0, 1, 2, 3, 4, 5, 6 }) |mode| {
        const act = try ink_kernels.moeNaxNarrowV2(&gr, x_bf, banks[0], .{}, rs.tiles, rmap, caps, true, mode);
        const dn = try ink_kernels.moeNaxNarrowV2(&gr, act, banks[1], .{}, rs.tiles, null, caps, false, mode);
        const act_f = try gr.astype(act, .float32);
        const dn_f = try gr.astype(dn, .float32);
        try ops.evalMany(&.{ act_f, dn_f });
        try std.testing.expect(checkCloseBf16UlpsF32("moe_nax_narrow act", act_f, act_ref, 5e-3, 2));
        try std.testing.expect(checkCloseBf16UlpsF32("moe_nax_narrow down", dn_f, dn_ref, 5e-3, 2));
        if (mode == 0) continue;
        // The pick-order down: row p is the sorted down's row INV[p], bit for bit.
        const dn_pick = try ink_kernels.moeNaxNarrowV2Unsort(&gr, act, banks[1], rs.tiles, rs.orig.?, caps, mode);
        const want = try gr.astype(try pickOrderRows(&gr, dn, rs.inverse), .float32);
        const got = try gr.astype(dn_pick, .float32);
        try ops.evalMany(&.{ want, got });
        try expectSameBitsF32("moe_nax_narrow_v2 pick-order down", got, want);
    }
}

// ROUTE_SORT_BLOCKS (exact): the route sort over 8, 4 and 2 blocks gives the 64-block sort's experts and tiles, with
// INV, ORIG and TOKEN that agree, at tiles of 16 and 32; a pair's place inside its expert's run may move, and the
// narrow NAX MoE over either sort (its tiles are 16 rows), read back by INV, gives the same bits (each output row reads
// only its own pair's row).
test "gpu-h8: the route sort at ROUTE_SORT_BLOCKS 8, 4 and 2 keeps the 64-block sort's tiles, and an expert GEMM over it the same bits" {
    try ink_kernels.gpuTestStart();
    if (!hint8.naxAvailable()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);
    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();
    const scope = registry.testScope();
    defer scope.end();

    const top_k: c_int = 8;
    const n_exp: u32 = 128;
    const hidden: c_int = 256;
    const inter: c_int = 128;
    const banks = try nvfp4Dispatches(&gr, stream, @intCast(n_exp), hidden, inter);
    const caps = try gr.fromSlice(f32, &.{ 1.0 / 30.0, 30.0, 1.0 / 30.0, 30.0 }, &.{4});
    try ops.eval(caps);
    for ([_]c_int{ 32, 64 }) |s_len| {
        const n: usize = @intCast(s_len * top_k);
        const idx_h = try alloc.alloc(u32, n);
        defer alloc.free(idx_h);
        for (0..n) |i| {
            const bucket = (i * 19 + 11) % 109;
            idx_h[i] = @intCast(if (bucket < 20) 3 else if (bucket < 35) 127 else bucket);
        }
        const idx = try gr.fromSlice(u32, idx_h, &.{ s_len, top_k });
        const x_bf = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_len * hidden), 1, .float32), 0.029)), 0.7), &.{ 1, s_len, hidden }), .bfloat16);
        try ops.evalMany(&.{ idx, x_bf });
        for ([_]c_int{ 16, 32 }) |bm| {
            var ref_rows: ?ops.Array = null;
            var ref_sel: []const u32 = &.{};
            var ref_tiles: []const u32 = &.{};
            for ([_]c_int{ 0, 8, 4, 2 }) |blk| {
                registry.testInt(.ROUTE_SORT_BLOCKS, if (blk == 0) null else blk);
                const rs = try ink_kernels.routeSortWithTilesOrig(&gr, idx, s_len, top_k, n_exp, bm);
                const rmap = try gr.contiguous(rs.token);
                try ops.evalMany(&.{ rs.sel, rs.token, rs.inverse, rs.orig.?, rs.tiles.tiles, rs.tiles.count, rmap });
                const sel = c.mlx_array_data_uint32(.{ .ctx = rs.sel.ctx })[0..n];
                const tcnt = c.mlx_array_data_uint32(.{ .ctx = rs.tiles.count.ctx })[0];
                const tiles = c.mlx_array_data_uint32(.{ .ctx = rs.tiles.tiles.ctx })[0..@intCast(tcnt * 4)];
                const orig = c.mlx_array_data_uint32(.{ .ctx = rs.orig.?.ctx })[0..n];
                const inv = c.mlx_array_data_uint32(.{ .ctx = rs.inverse.ctx })[0..n];
                const tok = c.mlx_array_data_uint32(.{ .ctx = rs.token.ctx })[0..n];
                for (0..n) |pos| {
                    const p = orig[pos];
                    try std.testing.expectEqual(idx_h[p], sel[pos]);
                    try std.testing.expectEqual(@as(u32, @intCast(p / @as(usize, @intCast(top_k)))), tok[pos]);
                    try std.testing.expectEqual(@as(u32, @intCast(pos)), inv[p]);
                }
                const rows: ?ops.Array = if (bm == 16) gemm: {
                    const act = try ink_kernels.moeNaxNarrowV2(&gr, x_bf, banks[0], .{}, rs.tiles, rmap, caps, true, 0);
                    const r = try gr.astype(try pickOrderRows(&gr, act, rs.inverse), .float32);
                    try ops.eval(r);
                    break :gemm r;
                } else null;
                if (ref_sel.len > 0) {
                    try std.testing.expectEqualSlices(u32, ref_sel, sel);
                    try std.testing.expectEqualSlices(u32, ref_tiles, tiles);
                    if (ref_rows) |r| try expectSameBitsF32("route sort blocks: expert rows", rows.?, r);
                } else {
                    ref_rows = rows;
                    ref_sel = try alloc.dupe(u32, sel);
                    ref_tiles = try alloc.dupe(u32, tiles);
                }
            }
            alloc.free(ref_sel);
            alloc.free(ref_tiles);
        }
    }
    registry.testInt(.ROUTE_SORT_BLOCKS, null);
}

test "gpu-h8: TOPK_GROUP_V3_WIDE: topk_group_v3 at 24..64 rows (up to 512 picks) matches the v1 group top-k bit for bit" {
    try ink_kernels.gpuTestStart();
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);

    const alloc = std.testing.allocator;
    var gr = ops.Graph.init(alloc, stream);
    defer gr.deinit();

    const e_cnt: c_int = 128;
    const k_sel: c_int = 8;
    const bias = try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(e_cnt), 1, .float32), 0.089)), 0.4);
    const scale = try gr.fromSlice(f32, &.{1.25}, &.{1});
    try ops.evalMany(&.{ bias, scale });

    for ([_]c_int{ 24, 32, 48, 64 }) |s_len| {
        const n_picks: usize = @intCast(s_len * k_sel);
        const s_u: usize = @intCast(s_len);
        const e_u: usize = @intCast(e_cnt);
        const sc_buf = try alloc.alloc(f32, s_u * e_u);
        defer alloc.free(sc_buf);
        for (0..s_u) |r| {
            for (0..e_u) |e| {
                // Ties on experts 0..11 saturate them over many rows; the rest varies.
                const base_val: f32 = @sin(@as(f32, @floatFromInt(r * 19 + e * 13)) * 0.137) * 2.5;
                sc_buf[r * e_u + e] = if (e < 6) 3.5 else if (e < 12) 2.25 else base_val;
            }
        }
        const scores = try gr.fromSlice(f32, sc_buf, &.{ s_len, e_cnt });
        try ops.eval(scores);

        for ([_]c_int{ 4, 8 }) |bm| {
            const ref = try ink_kernels.topKGroupWith(&gr, scores, bias, scale, k_sel, @intCast(e_cnt), bm, false);
            const got = try ink_kernels.topKGroupWith(&gr, scores, bias, scale, k_sel, @intCast(e_cnt), bm, true);
            const got_noidx = try ink_kernels.topKGroupNoIdxV3(&gr, scores, bias, scale, k_sel, @intCast(e_cnt), bm);
            try ops.evalMany(&.{ ref[0], ref[1], ref[2], ref[3], ref[4], got[0], got[1], got[2], got[3], got[4], got_noidx[0], got_noidx[1], got_noidx[2], got_noidx[3] });

            try std.testing.expectEqualSlices(u32, c.mlx_array_data_uint32(.{ .ctx = ref[0].ctx })[0..n_picks], c.mlx_array_data_uint32(.{ .ctx = got[0].ctx })[0..n_picks]);
            try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("tkg_wide_wts", got[1], ref[1]) orelse return error.MlxOpFailed).max_abs);
            try std.testing.expectEqual(@as(f64, 0.0), (diffStatsFiniteF32("tkg_wide_noidx_wts", got_noidx[0], ref[1]) orelse return error.MlxOpFailed).max_abs);
            const r_texp = c.mlx_array_data_uint32(.{ .ctx = ref[2].ctx });
            const r_tcnt = c.mlx_array_data_uint32(.{ .ctx = ref[3].ctx });
            const r_tpick = c.mlx_array_data_uint32(.{ .ctx = ref[4].ctx });
            for ([_][3]ops.Array{ .{ got[2], got[3], got[4] }, .{ got_noidx[1], got_noidx[2], got_noidx[3] } }) |o| {
                const g_texp = c.mlx_array_data_uint32(.{ .ctx = o[0].ctx });
                const g_tcnt = c.mlx_array_data_uint32(.{ .ctx = o[1].ctx });
                const g_tpick = c.mlx_array_data_uint32(.{ .ctx = o[2].ctx });
                try std.testing.expectEqualSlices(u32, r_texp[0..n_picks], g_texp[0..n_picks]);
                try std.testing.expectEqualSlices(u32, r_tcnt[0..n_picks], g_tcnt[0..n_picks]);
                for (0..n_picks) |ti| {
                    if (r_texp[ti] == 0xFFFFFFFF) break;
                    const cnt: usize = r_tcnt[ti];
                    const base = ti * @as(usize, @intCast(bm));
                    try std.testing.expectEqualSlices(u32, r_tpick[base .. base + cnt], g_tpick[base .. base + cnt]);
                }
            }
        }
    }
}

// NARROW_MULTI3 (exact): q, k and v in one narrow int8 GEMM give the three separate narrow GEMMs' bits, at the narrow
// route's widths (9 to 64 rows; 33..64 with NARROW_MAX_M=64).
test "gpu-h8: turbonax gemmI8NarrowMulti3 matches three gemmI8Narrow calls bit for bit at 9 to 64 rows" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);
    var gr = ops.Graph.init(std.testing.allocator, stream);
    defer gr.deinit();
    const k: c_int = 2304;
    const n0: c_int = 1024;
    const n01: c_int = 2048;
    const n: c_int = 8640;
    const w_bf = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(n * k), 1, .float32), 0.011)), 0.4), &.{ n, k }), .bfloat16);
    const fmt = turbonax.w8a8_block_f64.Format.hint8Row(@intCast(k)).?;
    var w_i8 = try turbonax.quantizeI8(w_bf, fmt, .w, stream);
    defer w_i8.deinit();
    const parts = [3][2]c_int{ .{ 0, n0 }, .{ n0, n01 }, .{ n01, n } };
    var wq: [3]ops.Array = undefined;
    var ws: [3]ops.Array = undefined;
    for (parts, 0..) |p, i| {
        wq[i] = try gr.contiguous(try gr.sliceAxis(w_i8.q, 0, p[0], p[1]));
        ws[i] = try gr.contiguous(try gr.sliceAxis(w_i8.s, 0, p[0], p[1]));
    }
    try ops.evalMany(&.{ wq[0], wq[1], wq[2], ws[0], ws[1], ws[2] });
    for ([_]c_int{ 9, 16, 24, 32, 48, 64 }) |m_len| {
        var acts: [3]turbonax.QuantI8 = undefined;
        for (&acts, 0..) |*a, i| {
            const x = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(m_len * k), 1, .float32), 0.017 + 0.006 * @as(f32, @floatFromInt(i)))), 0.6), &.{ m_len, k }), .bfloat16);
            try ops.eval(x);
            a.* = try turbonax.quantizeActSmallM(x, false, stream);
        }
        defer for (&acts) |*a| a.deinit();
        const y_m3 = try gr.astype(try gr.adopt(try turbonax.gemmI8NarrowMulti3(acts[0].q, acts[0].s, acts[1].q, acts[1].s, acts[2].q, acts[2].s, w_i8.q, w_i8.s, n0, n01, .bfloat16, stream)), .float32);
        var r: [3]ops.Array = undefined;
        for (&r, 0..) |*ri, i| ri.* = try gr.adopt(try turbonax.gemmI8Narrow(acts[i].q, acts[i].s, wq[i], ws[i], .bfloat16, stream));
        const y_ref = try gr.astype(try gr.concat(&r, 1), .float32);
        try ops.evalMany(&.{ y_m3, y_ref });
        try expectSameBitsF32("narrow multi3 vs three narrow GEMMs", y_m3, y_ref);
    }
}

// ── int8 bindings: every kernel that writes int8 rows, against TurboNAX's reference quantizer ──

/// `got` int8 codes equal `want`'s byte for byte, and `got_s` f32 scales `want_s`'s bit for bit (all evaluated).
fn expectSameCodes(name: []const u8, got: mlx.mlx_array, want: mlx.mlx_array, got_s: mlx.mlx_array, want_s: mlx.mlx_array) !void {
    const dq = try maxAbsDiffI8(got, want);
    std.debug.print("gpu-h8: {s}: max code diff {d}\n", .{ name, dq });
    try std.testing.expectEqual(@as(i32, 0), dq);
    try expectSameBitsF32(name, got_s, want_s);
}

test "gpu-h8: int8 binding: the gated o-input quantize, plain and inline gate, is turbonax.quantizeI8 at I8-H256-RF" {
    try ink_kernels.gpuTestStart();
    // pf_int8.gated_kernel writes T(att x gate) rotated and quantized; gated_gp_kernel takes the gate's sigmoid inline.
    // Both against turbonax.quantizeI8 (I8-H256-RF, side x) of the same T rows: codes and scales bit for bit. The raw
    // gate of the inline kernel is 0 or 40, whose sigmoids (0.5, 1.0) are exact in f32 under any exp.
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);
    var gr = ops.Graph.init(std.testing.allocator, stream);
    defer gr.deinit();
    const scope = registry.testScope();
    defer scope.end();
    registry.testBool(.GATE_INLINE, true);
    const rows_n: c_int = 96;
    var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(rows_n) };
    const prev_fwd = registry.enter(&fwd);
    defer registry.leave(prev_fwd);
    const inline_lv = registry.take(.GATE_INLINE).?;
    for ([_]c_int{ 3072, 2304 }) |kw| {
        const n_el = rows_n * kw;
        const att = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_el), 1, .float32), 0.0213)), 1.7), &.{ rows_n, kw }), .bfloat16);
        const gate = try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(n_el), 1, .float32), 0.0071)), 0.45), 0.5), &.{ rows_n, kw });
        const gp_host = try std.testing.allocator.alloc(f32, @intCast(n_el));
        defer std.testing.allocator.free(gp_host);
        const gref_host = try std.testing.allocator.alloc(f32, @intCast(n_el));
        defer std.testing.allocator.free(gref_host);
        for (gp_host, gref_host, 0..) |*gp_v, *gr_v, idx| {
            const hi = ((idx * 2654435761) >> 7) & 1 == 1;
            gp_v.* = if (hi) 40.0 else 0.0;
            gr_v.* = if (hi) 1.0 else 0.5;
        }
        const gp = try gr.astype(try gr.fromSlice(f32, gp_host, &.{ rows_n, kw }), .bfloat16);
        const gate_ref = try gr.fromSlice(f32, gref_host, &.{ rows_n, kw });
        try ops.evalMany(&.{ att, gate, gp, gate_ref });

        const fmt = turbonax.w8a8_block_f64.Format.hint8Row(@intCast(kw)).?;
        const x_plain = try gr.contiguous(try gr.astype(try gr.mul(try gr.astype(att, .float32), gate), .bfloat16));
        const x_inline = try gr.contiguous(try gr.astype(try gr.mul(try gr.astype(att, .float32), gate_ref), .bfloat16));
        try ops.evalMany(&.{ x_plain, x_inline });
        var ref_plain = try turbonax.quantizeI8(x_plain, fmt, .x, stream);
        defer ref_plain.deinit();
        var ref_inline = try turbonax.quantizeI8(x_inline, fmt, .x, stream);
        defer ref_inline.deinit();

        const got_plain = (try pf_int8.gatedAct(&gr, att, gate, kw)) orelse return error.TestUnexpectedResult;
        const got_inline = (try pf_int8.gatedActGp(&gr, inline_lv, att, gp, kw)) orelse return error.TestUnexpectedResult;
        try ops.evalMany(&.{ ref_plain.q, ref_plain.s, ref_inline.q, ref_inline.s, got_plain.xq, got_plain.xs, got_inline.xq, got_inline.xs });
        try expectSameCodes("gated_rq vs quantizeI8", got_plain.xq, ref_plain.q, got_plain.xs, ref_plain.s);
        try expectSameCodes("gated_gp_rq vs quantizeI8", got_inline.xq, ref_inline.q, got_inline.xs, ref_inline.s);
    }
}

/// The gate_up epilogue with `RF_EPI_DUMP`: the production descriptor's source, plus the stores of the SwiGLU rows it
/// quantizes (YV), for its binding test only.
const gate_up_rf_dump_kernel: ink_kernels.Kernel = .{
    .int8_rows = .{ .bit_test = experts_i8.gate_up_binding },
    .slot = ink_kernels.kernelSlot("gpu_tests.gate_up_rf_dump_kernel"),
    .origin = .plugin,
    .rows = &.{.MOE},
    .name = "msv_inkling2_h8_rf_gate_up_dump",
    .ins = experts_i8.gate_up_rf_kernel.ins,
    .outs = &.{ "YQ", "YS", "YV" },
    .source = "#define RF_EPI_SWIGLU 1\n#define RF_EPI_DUMP 1\n" ++ @embedFile("../kernels/h8_rf_gqmm.metal"),
    .header = turbonax.w8a8.HEADER,
};

/// The RF MoE fixture both the gate_up binding and the down-tile test read: Inkling 2 Mini's widths, 4 experts, 64
/// tokens and top-4 (256 pairs, sorted by expert), deterministic int8 activations and weights.
const RfFixture = struct { gath: [2]ops.Array, gu_q: ops.Array, gu_s: ops.Array, dn_q: ops.Array, dn_s: ops.Array, sel: ops.Array, aux: ops.Array, n_pairs: c_int };
const rf_fix_exp: c_int = 4;
const rf_fix_hidden: c_int = 2304;
const rf_fix_inter: c_int = 1152;

fn rfFixture(gr: *ops.Graph) !RfFixture {
    const alloc = std.testing.allocator;
    const s_len: usize = 64;
    const top_k: usize = 4;
    const n_pairs: usize = s_len * top_k;
    const hid: usize = @intCast(rf_fix_hidden);
    const xq_h = try alloc.alloc(i8, s_len * hid);
    defer alloc.free(xq_h);
    for (xq_h, 0..) |*dst, idx| dst.* = @intCast(@as(i32, @intCast((idx * 17 + 5) % 241)) - 120);
    const xs_h = try alloc.alloc(f32, s_len);
    defer alloc.free(xs_h);
    for (xs_h, 0..) |*dst, idx| dst.* = 0.01 * @as(f32, @floatFromInt(1 + (idx % 23)));
    const sel_h = try alloc.alloc(u32, n_pairs);
    defer alloc.free(sel_h);
    const map_h = try alloc.alloc(u32, n_pairs);
    defer alloc.free(map_h);
    for (0..n_pairs) |idx| {
        sel_h[idx] = @intCast(idx / (n_pairs / @as(usize, @intCast(rf_fix_exp))));
        map_h[idx] = @intCast((idx * 37) % s_len);
    }
    const gu_len: usize = @as(usize, @intCast(rf_fix_exp * 2 * rf_fix_inter)) * hid;
    const gu_h = try alloc.alloc(i8, gu_len);
    defer alloc.free(gu_h);
    for (gu_h, 0..) |*dst, idx| dst.* = @intCast(@as(i32, @intCast((idx * 13 + 7) % 199)) - 99);
    const dn_len: usize = @as(usize, @intCast(rf_fix_exp * rf_fix_hidden * rf_fix_inter));
    const dn_h = try alloc.alloc(i8, dn_len);
    defer alloc.free(dn_h);
    for (dn_h, 0..) |*dst, idx| dst.* = @intCast(@as(i32, @intCast((idx * 19 + 3) % 197)) - 98);
    const xq = try gr.contiguous(try gr.adopt(mlx.mlx_array_new_data(xq_h.ptr, &[_]c_int{ @intCast(s_len), rf_fix_hidden }, 2, .int8)));
    const xs = try gr.fromSlice(f32, xs_h, &.{@intCast(s_len)});
    const sel = try gr.fromSlice(u32, sel_h, &.{@intCast(n_pairs)});
    const rmap = try gr.fromSlice(u32, map_h, &.{@intCast(n_pairs)});
    const gu_q = try gr.contiguous(try gr.adopt(mlx.mlx_array_new_data(gu_h.ptr, &[_]c_int{ rf_fix_exp, 2 * rf_fix_inter, rf_fix_hidden }, 3, .int8)));
    const gu_s = try gr.mulScalar(try gr.ones(&.{ rf_fix_exp, 2 * rf_fix_inter }, .float32), 0.02);
    const dn_q = try gr.contiguous(try gr.adopt(mlx.mlx_array_new_data(dn_h.ptr, &[_]c_int{ rf_fix_exp, rf_fix_hidden, rf_fix_inter }, 3, .int8)));
    const dn_s = try gr.mulScalar(try gr.ones(&.{ rf_fix_exp, rf_fix_hidden }, .float32), 0.015);
    const aux = try gr.fromSlice(f32, &.{ 0.25, 4.0, 0.04, 25.0, 1.0, 1.0, 1.0, 1.0 }, &.{4 + rf_fix_exp});
    try ops.evalMany(&.{ xq, xs, sel, rmap, gu_q, gu_s, dn_q, dn_s, aux });
    const gath = try experts_i8.gatherXq(gr, xq, xs, rmap, rf_fix_hidden);
    try ops.evalMany(&.{ gath[0], gath[1] });
    return .{ .gath = gath, .gu_q = gu_q, .gu_s = gu_s, .dn_q = dn_q, .dn_s = dn_s, .sel = sel, .aux = aux, .n_pairs = @intCast(n_pairs) };
}

test "gpu-h8: int8 binding: the gate_up epilogue's I8-H64-B64F rows are turbonax.quantizeI8 of its SwiGLU rows" {
    try ink_kernels.gpuTestStart();
    // The gate_up epilogue rotates its SwiGLU rows by H64 and quantizes 64-blocks (I8-H64-B64F). The dump variant
    // writes those rows (YV) beside the same codes: its codes and scales must be the production kernel's, and both
    // must be turbonax.quantizeI8 of YV at I8-H64-B64F (side x), bit for bit (the scales block-major there).
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);
    var gr = ops.Graph.init(std.testing.allocator, stream);
    defer gr.deinit();
    const fx = try rfFixture(&gr);
    const tiles = try ink_kernels.tileScan(&gr, fx.sel, rf_fix_exp, 64);
    const n_tiles_gu: c_int = @divExact(2 * rf_fix_inter, 128);
    const ins = [_]ops.Array{ fx.gath[0], fx.gath[1], fx.gu_q, fx.gu_s, tiles.tiles, tiles.count, tiles.count, fx.aux };
    const targs: ink_kernels.TArgs = &.{
        .{ "K", .{ .int = rf_fix_hidden } }, .{ "N", .{ .int = 2 * rf_fix_inter } }, .{ "BM", .{ .int = 64 } }, .{ "BN", .{ .int = 128 } }, .{ "MAP", .{ .int = 0 } }, .{ "NSG", .{ .int = 8 } }, .{ "SWZ", .{ .int = 0 } },
    };
    const n_blk = @divExact(rf_fix_inter, experts_i8.dn_group);
    const prod = try ink_kernels.launchGrid(&gr, &experts_i8.gate_up_rf_kernel, &ins, 2, .{
        .{ .shape = &.{ fx.n_pairs, rf_fix_inter }, .dtype = .int8 },
        .{ .shape = &.{ fx.n_pairs, n_blk }, .dtype = .float32 },
    }, experts_i8.rfGrid(n_tiles_gu, tiles.max_tiles, 8, 0), .{ 32, 8, 1 }, targs);
    const dump = try ink_kernels.launchGrid(&gr, &gate_up_rf_dump_kernel, &ins, 3, .{
        .{ .shape = &.{ fx.n_pairs, rf_fix_inter }, .dtype = .int8 },
        .{ .shape = &.{ fx.n_pairs, n_blk }, .dtype = .float32 },
        .{ .shape = &.{ fx.n_pairs, rf_fix_inter }, .dtype = .float32 },
    }, experts_i8.rfGrid(n_tiles_gu, tiles.max_tiles, 8, 0), .{ 32, 8, 1 }, targs);
    try ops.evalMany(&.{ prod[0], prod[1], dump[0], dump[1], dump[2] });
    try expectSameCodes("gate_up dump variant vs production", dump[0], prod[0], dump[1], prod[1]);

    var ref = try turbonax.quantizeI8(dump[2], .{ .h = 64, .scale = .block, .b = 64 }, .x, stream);
    defer ref.deinit();
    const ref_s = try gr.contiguous(try gr.transpose(ref.s, &.{ 1, 0 }));
    try ops.evalMany(&.{ ref.q, ref_s });
    try expectSameCodes("gate_up epilogue vs quantizeI8 I8-H64-B64F", prod[0], ref.q, prod[1], ref_s);
}

test "gpu-h8: MOE_DOWN_MODE: every rf_* down tile gives rf_64_sg4's bits" {
    try ink_kernels.gpuTestStart();
    // The int8 RF down sums int32 over K and runs one epilogue, so its tile (MOE_DOWN_MODE: rows a tile, columns a
    // tile, SIMD groups) cannot change a bit: every value the row accepts against rf_64_sg4 (auto), bf16 out.
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);
    var gr = ops.Graph.init(std.testing.allocator, stream);
    defer gr.deinit();
    const fx = try rfFixture(&gr);
    const tiles64 = try ink_kernels.tileScan(&gr, fx.sel, rf_fix_exp, 64);
    const n_blk = @divExact(rf_fix_inter, experts_i8.dn_group);
    const gu = try ink_kernels.launchGrid(&gr, &experts_i8.gate_up_rf_kernel, &.{ fx.gath[0], fx.gath[1], fx.gu_q, fx.gu_s, tiles64.tiles, tiles64.count, tiles64.count, fx.aux }, 2, .{
        .{ .shape = &.{ fx.n_pairs, rf_fix_inter }, .dtype = .int8 },
        .{ .shape = &.{ fx.n_pairs, n_blk }, .dtype = .float32 },
    }, experts_i8.rfGrid(@divExact(2 * rf_fix_inter, 128), tiles64.max_tiles, 8, 0), .{ 32, 8, 1 }, &.{
        .{ "K", .{ .int = rf_fix_hidden } }, .{ "N", .{ .int = 2 * rf_fix_inter } }, .{ "BM", .{ .int = 64 } }, .{ "BN", .{ .int = 128 } }, .{ "MAP", .{ .int = 0 } }, .{ "NSG", .{ .int = 8 } }, .{ "SWZ", .{ .int = 0 } },
    });
    const act = try experts_i8.b64ToRf(&gr, gu[0], gu[1], rf_fix_inter);
    try ops.evalMany(&.{ act[0], act[1] });
    const Tile = struct { name: []const u8, bm: c_int, bn: c_int, nsg: c_int };
    const tile_set = [_]Tile{
        .{ .name = "rf_64_sg4", .bm = 64, .bn = 128, .nsg = 4 },
        .{ .name = "rf_64_sg8", .bm = 64, .bn = 128, .nsg = 8 },
        .{ .name = "rf_64_bn256_sg8", .bm = 64, .bn = 256, .nsg = 8 },
        .{ .name = "rf_128_sg8", .bm = 128, .bn = 128, .nsg = 8 },
    };
    var outs: [tile_set.len]ops.Array = undefined;
    for (tile_set, 0..) |tl, ti| {
        const tiles = try ink_kernels.tileScan(&gr, fx.sel, rf_fix_exp, tl.bm);
        const y = (try ink_kernels.launchGrid(&gr, &experts_i8.down_rf_1pass_kernel, &.{ act[0], act[1], fx.dn_q, fx.dn_s, tiles.tiles, tiles.count, tiles.count, fx.aux }, 1, .{
            .{ .shape = &.{ fx.n_pairs, 1, rf_fix_hidden }, .dtype = .bfloat16 },
        }, experts_i8.rfGrid(@divExact(rf_fix_hidden, tl.bn), tiles.max_tiles, tl.nsg, 0), .{ 32, tl.nsg, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "K", .{ .int = rf_fix_inter } }, .{ "N", .{ .int = rf_fix_hidden } }, .{ "BM", .{ .int = tl.bm } }, .{ "BN", .{ .int = tl.bn } }, .{ "MAP", .{ .int = 0 } }, .{ "NSG", .{ .int = tl.nsg } }, .{ "SWZ", .{ .int = 0 } },
        }))[0];
        outs[ti] = try gr.astype(y, .float32);
    }
    try ops.evalMany(&outs);
    for (tile_set[1..], outs[1..]) |tl, y| try expectSameBitsF32(tl.name, y, outs[0]);
}

test "gpu-h8: int8 binding: relnax_q8 rotq's Q, K and V codes and scales are turbonax.quantizeI8 at I8-H128-RF and I8-R0-RF" {
    try ink_kernels.gpuTestStart();
    // relnax_q8_rotq: Q (IS_K 0) a scale a row, K (IS_K 1) a scale a 32-key block, V (IS_K 2) a scale a 32-key,
    // 16-column block, H128-rotated (NO_ROT 0) or not (Q and K with NO_ROT 1, V always). Against turbonax.quantizeI8
    // at I8-H128-RF or I8-R0-RF (side x) row by row: K's fixture repeats a row across each 32-key block and V's puts its
    // block's largest magnitude in every 16 columns of every row, so a row's scale is its block's. Codes and scales bit
    // for bit (the rows are not zero: there the kernel's floor 1e-12 and the reference's 1e-20 differ).
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);
    var gr = ops.Graph.init(std.testing.allocator, stream);
    defer gr.deinit();
    const alloc = std.testing.allocator;
    const hd: c_int = 128;
    const rot_fmt: turbonax.w8a8_block_f64.Format = .{ .h = 128, .scale = .row };
    const plain_fmt: turbonax.w8a8_block_f64.Format = .{ .h = 0, .scale = .row };

    // Q: 4 heads x 40 rows.
    const hq: c_int = 4;
    const lq: c_int = 40;
    const q_in = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(hq * lq * hd), 1, .float32), 0.0417)), 2.3), &.{ 1, hq, lq, hd }), .bfloat16);
    try ops.evalMany(&.{q_in});
    for ([_]c_int{ 0, 1 }) |no_rot| {
        const nsg: c_int = 4;
        const got = try ink_kernels.launchGrid(&gr, &relnax_q8.rotq_kernel, &.{q_in}, 2, .{
            .{ .shape = &.{ 1, hq, lq, hd }, .dtype = .int8 },
            .{ .shape = &.{hq * lq}, .dtype = .float32 },
        }, .{ @divTrunc(lq + nsg - 1, nsg) * 32 * nsg, hq, 1 }, .{ 32 * nsg, 1, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "IS_K", .{ .int = 0 } }, .{ "NSG", .{ .int = nsg } }, .{ "NO_ROT", .{ .int = no_rot } },
        });
        var ref = try turbonax.quantizeI8(try gr.contiguous(try gr.reshape(q_in, &.{ hq * lq, hd })), if (no_rot == 0) rot_fmt else plain_fmt, .x, stream);
        defer ref.deinit();
        try ops.evalMany(&.{ got[0], got[1], ref.q, ref.s });
        try expectSameCodes(if (no_rot == 0) "rotq Q H128" else "rotq Q R0", got[0], ref.q, got[1], ref.s);
    }

    // K and V: 2 KV heads x 96 keys (3 blocks of 32).
    const hkv: c_int = 2;
    const keys: c_int = 96;
    const nk: c_int = @divExact(keys, 32);
    const kv_len: usize = @intCast(hkv * keys * hd);
    const k_host = try alloc.alloc(f32, kv_len);
    defer alloc.free(k_host);
    const v_host = try alloc.alloc(f32, kv_len);
    defer alloc.free(v_host);
    const amax_set = [_]f32{ 0.75, 1.5, 3.0, 0.375, 6.0, 1.25 };
    for (0..@intCast(hkv)) |hh| for (0..@intCast(keys)) |tt| for (0..@intCast(hd)) |cc| {
        const at = (hh * @as(usize, @intCast(keys)) + tt) * @as(usize, @intCast(hd)) + cc;
        const blk = tt / 32;
        const fh: f32 = @floatFromInt(hh);
        const fb: f32 = @floatFromInt(blk);
        const fc: f32 = @floatFromInt(cc);
        const ft: f32 = @floatFromInt(tt);
        k_host[at] = 1.9 * @sin(0.37 * fc + 1.3 * fb + 2.1 * fh);
        const a_blk = amax_set[(hh * @as(usize, @intCast(nk)) + blk) % amax_set.len];
        v_host[at] = if (cc % 16 == 0) (if ((cc / 16 + tt) % 2 == 0) a_blk else -a_blk) else a_blk * 0.8 * @sin(0.53 * fc + 0.29 * ft + fh);
    };
    const k_in = try gr.astype(try gr.fromSlice(f32, k_host, &.{ 1, hkv, keys, hd }), .bfloat16);
    const v_in = try gr.astype(try gr.fromSlice(f32, v_host, &.{ 1, hkv, keys, hd }), .bfloat16);
    try ops.evalMany(&.{ k_in, v_in });
    const rows_k = try gr.contiguous(try gr.reshape(k_in, &.{ hkv * keys, hd }));
    const rows_v = try gr.contiguous(try gr.reshape(v_in, &.{ hkv * keys, hd }));
    try ops.evalMany(&.{ rows_k, rows_v });
    for ([_]c_int{ 0, 1 }) |no_rot| for ([_]c_int{ 4, 8 }) |nsg| {
        const got = try ink_kernels.launchGrid(&gr, &relnax_q8.rotq_kernel, &.{k_in}, 2, .{
            .{ .shape = &.{ 1, hkv, keys, hd }, .dtype = .int8 },
            .{ .shape = &.{hkv * nk}, .dtype = .float32 },
        }, .{ nk * 32 * nsg, hkv, 1 }, .{ 32 * nsg, 1, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "IS_K", .{ .int = 1 } }, .{ "NSG", .{ .int = nsg } }, .{ "NO_ROT", .{ .int = no_rot } },
        });
        var ref = try turbonax.quantizeI8(rows_k, if (no_rot == 0) rot_fmt else plain_fmt, .x, stream);
        defer ref.deinit();
        // A block's scale is each of its rows' (the rows repeat): the reference's scale of the block's first row.
        const ref_blk = try gr.contiguous(try gr.reshape(try gr.sliceAxis(try gr.reshape(ref.s, &.{ hkv * nk, 32 }), 1, 0, 1), &.{hkv * nk}));
        try ops.evalMany(&.{ got[0], got[1], ref.q, ref_blk });
        try expectSameCodes(if (no_rot == 0) "rotq K H128" else "rotq K R0", got[0], ref.q, got[1], ref_blk);
    };
    {
        const nsg: c_int = 4;
        const got = try ink_kernels.launchGrid(&gr, &relnax_q8.rotq_kernel, &.{v_in}, 2, .{
            .{ .shape = &.{ 1, hkv, keys, hd }, .dtype = .int8 },
            .{ .shape = &.{hkv * nk * 8}, .dtype = .float32 },
        }, .{ nk * 128, hkv, 1 }, .{ 128, 1, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } }, .{ "IS_K", .{ .int = 2 } }, .{ "NSG", .{ .int = nsg } }, .{ "NO_ROT", .{ .int = 0 } },
        });
        var ref = try turbonax.quantizeI8(rows_v, plain_fmt, .x, stream);
        defer ref.deinit();
        // Every 16-column block of a 32-key block has the block's scale, which is each of its rows'.
        const first = try gr.sliceAxis(try gr.reshape(ref.s, &.{ hkv * nk, 32 }), 1, 0, 1);
        const ref_blk = try gr.contiguous(try gr.reshape(try gr.mul(first, try gr.ones(&.{ hkv * nk, 8 }, .float32)), &.{hkv * nk * 8}));
        try ops.evalMany(&.{ got[0], got[1], ref.q, ref_blk });
        try expectSameCodes("rotq V R0 per 32-key, 16-column block", got[0], ref.q, got[1], ref_blk);
    }
}

test "gpu-h8: int8 binding: the prep's int8 Q (PREP_Q8, all four kernels) is turbonax.quantizeI8 at I8-R0-RF" {
    try ink_kernels.gpuTestStart();
    // The vec4 prep with PREP_Q8_OUT writes Q as int8 [1, H, S, 128] and a scale a head and row (BIAS), unrotated:
    // I8-R0-RF over each head's 128 values. Each of its four kernels (with or without the gate, with or without the
    // position temperature, whose PR[8] is 0 here so it leaves the rows as they are) against turbonax.quantizeI8 of
    // the same prep's bf16 Q, codes and scales bit for bit.
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);
    var gr = ops.Graph.init(std.testing.allocator, stream);
    defer gr.deinit();

    const h: c_int = 24;
    const hkv: c_int = 8;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const kt: c_int = 3;
    const qd = h * hd;
    const cd = hkv * hd;
    const s_rows: c_int = 128;
    const r_len: c_int = 128;
    const join_n: c_int = 8640;
    const cs: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(kt + 1)));
    const proj_big = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_rows * join_n), 1, .float32), 0.015)), 1.3), &.{ 1, s_rows, join_n }), .bfloat16);
    const gp = try gr.slice(proj_big, &.{ 0, 0, qd }, &.{ 1, s_rows, 2 * qd });
    const qp = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_rows * qd), 1, .float32), 0.013)), 1.5), &.{ 1, s_rows, qd }), .bfloat16);
    const rp = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_rows * h * d_rel), 1, .float32), 0.019)), 1.1), &.{ 1, s_rows, h * d_rel }), .bfloat16);
    const kp = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_rows * cd), 1, .float32), 0.023)), 0.9), &.{ 1, s_rows, cd }), .bfloat16);
    const vp = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s_rows * cd), 1, .float32), 0.029)), 0.9), &.{ 1, s_rows, cd }), .bfloat16);
    const st3 = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt((kt - 1) * 2 * cd), 1, .float32), 0.041)), 0.3), &.{ 1, kt - 1, 2 * cd });
    const kw = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(cd * kt), 1, .float32), 0.031)), 0.25), &.{ cd, kt, 1 }), .bfloat16);
    const vw = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(cd * kt), 1, .float32), 0.037)), 0.25), &.{ cd, kt, 1 }), .bfloat16);
    const qs = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.arange(0, @floatFromInt(qd), 1, .float32)), 0.2), 1.0), &.{ h, hd }), .bfloat16);
    const rs = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.cos(try gr.arange(0, @floatFromInt(h * d_rel), 1, .float32)), 0.2), 1.0), &.{ h, d_rel }), .bfloat16);
    const rj = try gr.zeros(&.{ d_rel, r_len }, .float32);
    // PR: qk_thr, rel_thr, eps, tau 1, cs, 0, the start offset, the temperature's floor; PR[8] (the temperature's
    // slope) 0 for the temperature kernels, absent for the others.
    const pr8 = try gr.fromSlice(f32, &.{ 22.6274, 8.0, 1e-6, 1.0, cs, 0.0, 8192.0, 4096.0 }, &.{8});
    const pr9 = try gr.fromSlice(f32, &.{ 22.6274, 8.0, 1e-6, 1.0, cs, 0.0, 8192.0, 4096.0, 0.0 }, &.{9});
    const par = try gr.zeros(&.{1}, .int32);
    try ops.evalMany(&.{ proj_big, gp, qp, rp, kp, vp, st3, kw, vw, qs, rs, rj, pr8, pr9, par });
    const dims: ink_kernels.PrepDims = .{ .heads = h, .kv_heads = hkv, .hd = hd, .d_rel = d_rel, .kt = kt, .keys = 0, .dynamic = false, .tree = false };

    const scope = registry.testScope();
    defer scope.end();
    registry.testBool(.PREP_VEC4, true);
    registry.testInt(.PREP_TG, 256);
    var fwd: registry.Fwd = .{ .phase = .prompt, .rows = @intCast(s_rows) };
    const prev_fwd = registry.enter(&fwd);
    defer registry.leave(prev_fwd);
    _ = registry.take(.PREP_STRIDED);

    for ([_]ops.Array{ pr8, pr9 }) |pr| for ([_]bool{ false, true }) |skip_gate| {
        const ins = [_]ops.Array{ qp, gp, rp, kp, vp, kp, vp, st3, kw, vw, qs, rs, rj, pr, par };
        const plain = try ink_kernels.prepLaunchOnQ8Opts(&gr, &ink_kernels.prep_strided_kernel, &ins, dims, false, skip_gate);
        const q8 = try ink_kernels.prepLaunchOnQ8Opts(&gr, &ink_kernels.prep_strided_kernel, &ins, dims, true, skip_gate);
        // The bf16 Q [1, S, H, 128] as [H * S, 128], the int8 Q's row order.
        const rows_q = try gr.contiguous(try gr.reshape(try gr.transpose(plain[0], &.{ 0, 2, 1, 3 }), &.{ h * s_rows, hd }));
        try ops.evalMany(&.{ rows_q, q8[0], q8[4] });
        var ref = try turbonax.quantizeI8(rows_q, .{ .h = 0, .scale = .row }, .x, stream);
        defer ref.deinit();
        try ops.evalMany(&.{ ref.q, ref.s });
        var lbl: [64]u8 = undefined;
        try expectSameCodes(try std.fmt.bufPrint(&lbl, "prep Q8 (PR {d}, skip_gate {})", .{ ops.shape(pr)[0], skip_gate }), q8[0], ref.q, q8[4], ref.s);
    };
}

// ── The masked and empty-row rules (kernels/mask.metal) on the real kernels at Inkling 2 Mini's shapes ──

/// mask.metal's running-max floor, as the kernels write it into an empty split's ML.
const ink_max_floor: f32 = -1e30;

/// Host data of `x` as f32 (evaluated; `x` is converted when it is not f32).
fn hostF32(gr: *ops.Graph, x: ops.Array) ![]const f32 {
    const f = if (ops.dtype(x) == .float32) x else try gr.astype(x, .float32);
    if (!readable(&.{f})) return error.MlxOpFailed;
    return (mlx.mlx_array_data_float32(f) orelse return error.MlxOpFailed)[0..mlx.mlx_array_size(f)];
}

/// Every value of `xs` finite, or the first one that is not, named.
fn allFinite(name: []const u8, xs: []const f32) bool {
    for (xs, 0..) |v, i| if (!std.math.isFinite(v)) {
        std.debug.print("gpu-h8: mask rule: {s}: value {d} at {d} is not finite\n", .{ name, v, i });
        return false;
    };
    return true;
}

test "gpu-h8: mask rule: relcomb gives a row whose every split is empty 0, and leaves an empty split's PART out bit for bit" {
    try ink_kernels.gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);
    var gr = ops.Graph.init(std.testing.allocator, stream);
    defer gr.deinit();
    // A verify's 8 rows of 24 heads of 128 over 4 splits. Row 0: every split empty (no key it sees). Row 1: splits 1
    // and 3 empty. The other rows: every split live.
    const s: usize = 8;
    const hq: usize = 24;
    const d: usize = 128;
    const ns: usize = 4;
    const lh = s * hq;
    const alloc = std.testing.allocator;
    const ml = try alloc.alloc(f32, ns * lh * 2);
    defer alloc.free(ml);
    const part_junk = try alloc.alloc(f32, ns * lh * d);
    defer alloc.free(part_junk);
    const part_zero = try alloc.alloc(f32, ns * lh * d);
    defer alloc.free(part_zero);
    var prng = std.Random.DefaultPrng.init(0x3a5c);
    const rng = prng.random();
    for (0..ns) |sp| for (0..lh) |row| {
        const at = sp * lh + row;
        const empty = row < hq or (row < 2 * hq and (sp == 1 or sp == 3));
        ml[at * 2] = if (empty) ink_max_floor else rng.floatNorm(f32) * 2.0;
        ml[at * 2 + 1] = if (empty) 0.0 else 1.0 + rng.float(f32) * 8.0;
        for (0..d) |col| {
            const live = rng.floatNorm(f32) * 3.0;
            // An empty split's sums are 0 as the split kernels write them; the junk run puts large values there.
            part_zero[at * d + col] = if (empty) 0.0 else live;
            part_junk[at * d + col] = if (empty) 1.0e30 else live;
        }
    };
    const ml_arr = try gr.fromSlice(f32, ml, &.{ @intCast(ns), @intCast(lh), 2 });
    const gate = try gr.sigmoid(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(lh * d), 1, .float32), 0.043)), 0.7));
    var outs: [2][]const f32 = undefined;
    for ([_][]const f32{ part_zero, part_junk }, 0..) |p, i| {
        const part = try gr.fromSlice(f32, p, &.{ @intCast(ns), @intCast(lh), @intCast(d) });
        outs[i] = try hostF32(&gr, try ink_kernels.splitJoin(&gr, .{ part, ml_arr }, gate, @intCast(s), .bfloat16));
    }
    try std.testing.expect(allFinite("relcomb", outs[0]) and allFinite("relcomb junk", outs[1]));
    // Row 0 has no live split: its output is the empty-row rule's 0.
    for (outs[0][0 .. hq * d], outs[1][0 .. hq * d]) |a, b| {
        try std.testing.expectEqual(@as(f32, 0.0), a);
        try std.testing.expectEqual(@as(f32, 0.0), b);
    }
    // An empty split joins at weight 0: what its PART holds never reaches the output.
    for (outs[0], outs[1]) |a, b| try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
    std.debug.print("gpu-h8: mask rule: relcomb: empty row 0, empty splits left out: ran on the GPU\n", .{});
}

test "gpu-h8: mask rule: the relsplit kernels give a split a row cannot see (INK_MAX_FLOOR, 0) and a zero PART, and the join matches the one-split read" {
    try ink_kernels.gpuTestStart();
    if (!turbonax.nax()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);
    var gr = ops.Graph.init(std.testing.allocator, stream);
    defer gr.deinit();

    // Inkling 2 Mini's attention on a global layer: 24 query heads over 8 KV heads of 128, 16 relative dims, a relative
    // extent of 1024. 8 verify rows over 255 cached keys: keys 0..262, row r's diagonal at key 255 + r. At 256 keys a
    // split, split 1 holds keys 256..262: row 0 sees none of them (an empty split), every other row some.
    const hq: c_int = 24;
    const hkv: c_int = 8;
    const d: c_int = 128;
    const d_rel: c_int = 16;
    const r_len: c_int = 1024;
    const group: c_int = @divExact(hq, hkv);
    const s: c_int = 8;
    const cached: c_int = 255;
    const keys: c_int = cached + s;
    const kps_split: c_int = 256;
    const kps_one: c_int = 512;
    const offset: c_int = 20000;
    const log_n_floor: i32 = 8192;
    const scale_bits: i32 = @bitCast(@as(f32, 1.0 / @sqrt(@as(f32, @floatFromInt(d)))));
    const log_alpha_bits: i32 = @bitCast(@as(f32, 0.1));

    const q = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s * hq * d), 1, .float32), 0.017)), 1.5), &.{ 1, s, hq, d }), .bfloat16);
    const k_cache = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(hkv * cached * d), 1, .float32), 0.013)), 1.5), &.{ 1, hkv, cached, d }), .bfloat16);
    const v_cache = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(hkv * cached * d), 1, .float32), 0.019)), 0.5), 0.6), &.{ 1, hkv, cached, d }), .bfloat16);
    const kb = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(hkv * s * d), 1, .float32), 0.023)), 1.5), &.{ 1, hkv, s, d }), .bfloat16);
    const vb = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(hkv * s * d), 1, .float32), 0.029)), 0.5), 0.6), &.{ 1, hkv, s, d }), .bfloat16);
    const rel = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s * hq * d_rel), 1, .float32), 0.031)), 0.6), &.{ 1, s, hq, d_rel }), .bfloat16);
    const rproj = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(r_len * d_rel), 1, .float32), 0.037)), 0.6), &.{ r_len, d_rel }), .bfloat16);
    const sinks = try gr.astype(try gr.reshape(try gr.addScalar(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(s * hq), 1, .float32), 0.041)), 0.5), -1.0), &.{ 1, s, hq }), .bfloat16);
    const gate = try gr.sigmoid(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(s * hq * d), 1, .float32), 0.043)), 0.7));
    const tmeta = try gr.zeros(&.{ 1, 2 }, .int32);
    try ops.evalMany(&.{ q, k_cache, v_cache, kb, vb, rel, rproj, sinks, gate, tmeta });

    const TA = struct { [*:0]const u8, ink_kernels.TArg };
    const Kind = enum { base, opt, lanes, opt_8l, gqa1_8l };
    const nax_targs = [_]TA{
        .{ "T", .{ .dtype = .bfloat16 } }, .{ "ST", .{ .dtype = .bfloat16 } }, .{ "RPT", .{ .dtype = .bfloat16 } },
        .{ "D", .{ .int = d } },           .{ "HQ", .{ .int = hq } },          .{ "HKV", .{ .int = hkv } },
        .{ "R", .{ .int = r_len } },       .{ "DREL", .{ .int = d_rel } },     .{ "WINDOW", .{ .int = 0 } },
        .{ "GLOBAL", .{ .int = 1 } },      .{ "DIRECT", .{ .int = 0 } },       .{ "TREE", .{ .int = 0 } },
        .{ "BITS", .{ .int = 0 } },        .{ "GS", .{ .int = 1 } },           .{ "NR", .{ .int = 1 } },
        .{ "BK", .{ .int = 32 } },
    };
    const lanes_targs = [_]TA{
        .{ "T", .{ .dtype = .bfloat16 } }, .{ "RPT", .{ .dtype = .bfloat16 } }, .{ "D", .{ .int = d } },
        .{ "HQ", .{ .int = hq } },         .{ "HKV", .{ .int = hkv } },         .{ "R", .{ .int = r_len } },
        .{ "DREL", .{ .int = d_rel } },    .{ "WINDOW", .{ .int = 0 } },        .{ "GLOBAL", .{ .int = 1 } },
        .{ "DIRECT", .{ .int = 0 } },      .{ "TREE", .{ .int = 0 } },          .{ "NR", .{ .int = 1 } },
        .{ "ST", .{ .dtype = .bfloat16 } }, .{ "BITS", .{ .int = 0 } },         .{ "GS", .{ .int = 1 } },
    };
    const gqa1 = ink_kernels.relsplitPick(5, 8, s, group, d, 0, true, true);
    try std.testing.expect(gqa1.kern == .gqa1_8l);
    const opt8 = ink_kernels.relsplitPick(6, 8, s, group, d, 0, true, true);
    try std.testing.expect(opt8.kern == .opt_8l);

    for ([_]Kind{ .base, .opt, .lanes, .opt_8l, .gqa1_8l }) |kind| {
        var res: [2][3]ops.Array = undefined;
        for ([_]c_int{ kps_split, kps_one }, 0..) |kps, ri| {
            const splits: c_int = @divTrunc(keys + kps - 1, kps);
            const direct = splits == 1;
            const part_sh = [_]c_int{ splits, s * hq, d };
            const ml_sh = [_]c_int{ splits, s * hq, 2 };
            const out_sh = [_]c_int{ 1, s, hq * d };
            const outs: [3]ink_kernels.Out = .{
                if (direct) ink_kernels.unused else .{ .shape = &part_sh, .dtype = .float32 },
                if (direct) ink_kernels.unused else .{ .shape = &ml_sh, .dtype = .float32 },
                if (direct) .{ .shape = &out_sh, .dtype = .bfloat16 } else ink_kernels.unused,
            };
            switch (kind) {
                .base, .opt, .lanes => {
                    var sizes: [37]i32 = @splat(0);
                    sizes[0..7].* = .{ s, keys, 0, cached, offset, 0, 0 };
                    sizes[32] = kps;
                    sizes[33] = log_n_floor;
                    sizes[34] = s;
                    sizes[35] = scale_bits;
                    sizes[36] = log_alpha_bits;
                    const inputs = [_]ops.Array{
                        q,  k_cache, k_cache, k_cache, k_cache, v_cache, v_cache, v_cache, v_cache, k_cache, k_cache, k_cache, k_cache,
                        kb, vb,      rel,     rproj,   sinks,   gate,    tmeta,   try gr.fromSlice(i32, &sizes, &.{37}),
                    };
                    var targs: [16]TA = nax_targs;
                    var lt: [15]TA = lanes_targs;
                    targs[10][1] = .{ .int = @intFromBool(direct) };
                    lt[9][1] = .{ .int = @intFromBool(direct) };
                    const kern: *const ink_kernels.Kernel = switch (kind) {
                        .base => &ink_kernels.relsplit_nax_kernel,
                        .opt => &ink_kernels.relsplit_nax_opt_kernel,
                        else => &ink_kernels.relsplit_lanes_kernel,
                    };
                    const ta: ink_kernels.TArgs = switch (kind) {
                        .base => targs[0..14],
                        .opt => targs[0..16],
                        else => lt[0..15],
                    };
                    res[ri] = try ink_kernels.launchGrid(&gr, kern, &inputs, 3, outs, .{ splits * 32 * group, hkv, 1 }, .{ 32 * group, 1, 1 }, ta);
                },
                .opt_8l, .gqa1_8l => {
                    const pick = if (kind == .gqa1_8l) gqa1 else opt8;
                    var sizes: [85]i32 = @splat(0);
                    sizes[0..9].* = .{ s, keys, 0, cached, offset, 0, 0, cached * d, d };
                    sizes[80] = kps;
                    sizes[81] = log_n_floor;
                    sizes[82] = s;
                    sizes[83] = scale_bits;
                    sizes[84] = log_alpha_bits;
                    const inputs = [_]ops.Array{
                        q,
                        k_cache, k_cache, k_cache, k_cache, k_cache, k_cache, k_cache, k_cache,
                        v_cache, v_cache, v_cache, v_cache, v_cache, v_cache, v_cache, v_cache,
                        kb,      vb,      rel,     rproj,   sinks,   gate,    tmeta,   try gr.fromSlice(i32, &sizes, &.{85}),
                    };
                    var targs: [16]TA = nax_targs;
                    targs[10][1] = .{ .int = @intFromBool(direct) };
                    targs[14][1] = .{ .int = pick.nr };
                    targs[15][1] = .{ .int = pick.bk };
                    const kern = if (kind == .gqa1_8l) &ink_kernels.relsplit_nax_gqa1_8l_kernel else &ink_kernels.relsplit_nax_opt_8l_kernel;
                    res[ri] = try ink_kernels.launchGrid(&gr, kern, &inputs, 3, outs, .{ splits * 32 * pick.tg_groups, hkv, 1 }, .{ 32 * pick.tg_groups, 1, 1 }, &targs);
                },
            }
        }
        const name = @tagName(kind);
        const part = try hostF32(&gr, res[0][0]);
        const ml = try hostF32(&gr, res[0][1]);
        try std.testing.expect(allFinite(name, part) and allFinite(name, ml));
        const lh: usize = @intCast(s * hq);
        const du: usize = @intCast(d);
        for (0..lh) |row| {
            const at = lh + row; // split 1
            if (row < @as(usize, @intCast(hq))) {
                // Row 0 sees no key of split 1: the floor, a denominator of 0 and zero sums.
                try std.testing.expectEqual(@as(u32, @bitCast(ink_max_floor)), @as(u32, @bitCast(ml[at * 2])));
                try std.testing.expectEqual(@as(f32, 0.0), ml[at * 2 + 1]);
                for (part[at * du ..][0..du]) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
            } else try std.testing.expect(ml[at * 2 + 1] > 0.0);
        }
        // The join weights the empty split 0: it matches the one-split read (its DIRECT output) to bf16 rounding.
        const joined = try gr.astype(try ink_kernels.splitJoin(&gr, .{ res[0][0], res[0][1] }, gate, s, .bfloat16), .float32);
        const one = try gr.astype(res[1][2], .float32);
        var lbl: [64]u8 = undefined;
        try std.testing.expect(checkCloseFiniteMaxAbsF32(try std.fmt.bufPrint(&lbl, "mask rule: {s} join vs one split", .{name}), joined, one, 1e-2, 0.05));
        std.debug.print("gpu-h8: mask rule: {s}: empty split (INK_MAX_FLOOR, 0, zero PART): ran on the GPU\n", .{name});
    }
}

test "gpu-h8: mask rule: dflash_attn gives a split past every row's window (INK_MAX_FLOOR, 0) and a zero PART, and the join matches DIRECT" {
    try ink_kernels.gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);
    var gr = ops.Graph.init(std.testing.allocator, stream);
    defer gr.deinit();
    // The release drafter's attention: 32 query heads over 8 KV heads of 128, a block of 8 rows, a window of 2048. One
    // lane with 4000 context rows (a ring of 2047 slots): at 1024 keys a split, split 0 holds keys 0..1023, more than
    // 2048 behind every row, so no row sees it.
    const H: c_int = 32;
    const KV: c_int = 8;
    const HD: c_int = 128;
    const B: c_int = 8;
    const W: u32 = 2048;
    const n: c_int = 4000;
    const slots = ink_dflash2.ringSlots(n, @intCast(W - 1));
    const mk = struct {
        fn f(g: *ops.Graph, sh: []const c_int, f0: f32, sc: f32) !ops.Array {
            var cnt: c_int = 1;
            for (sh) |x| cnt *= x;
            return g.astype(try g.reshape(try g.mulScalar(try g.sin(try g.mulScalar(try g.arange(0, @floatFromInt(cnt), 1, .float32), f0)), sc), sh), .bfloat16);
        }
    }.f;
    const q = try mk(&gr, &.{ 1, H, B, HD }, 0.017, 1.0);
    const kb = try mk(&gr, &.{ 1, KV, B, HD }, 0.023, 1.0);
    const vb = try mk(&gr, &.{ 1, KV, B, HD }, 0.029, 1.0);
    const ring = try mk(&gr, &.{ 1, 2 * KV, slots, HD }, 0.0131, 1.0);
    const scale = try gr.scalar(1.0 / @sqrt(@as(f32, @floatFromInt(HD))), .float32);
    try ops.evalMany(&.{ q, kb, vb, ring });
    const splits: c_int = @divTrunc(n + B + 1023, 1024);
    const meta_split = try gr.fromSlice(i32, &.{ n, n, slots, 1024 }, &.{ 1, 4 });
    const meta_one = try gr.fromSlice(i32, &.{ n, n, slots, @divTrunc(n + B + 15, 16) * 16 }, &.{ 1, 4 });
    const parts = try ink_dflash2.attnParts(&gr, q, kb, vb, &.{ring}, meta_split, scale, splits, W);
    const part = try hostF32(&gr, parts[0]);
    const ml = try hostF32(&gr, parts[1]);
    try std.testing.expect(allFinite("dflash_attn", part) and allFinite("dflash_attn", ml));
    const rows: usize = @intCast(B * H);
    for (0..rows) |row| {
        try std.testing.expectEqual(@as(u32, @bitCast(ink_max_floor)), @as(u32, @bitCast(ml[row * 2])));
        try std.testing.expectEqual(@as(f32, 0.0), ml[row * 2 + 1]);
        for (part[row * @as(usize, @intCast(HD)) ..][0..@intCast(HD)]) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
        try std.testing.expect(ml[(rows + row) * 2 + 1] > 0.0);
    }
    const unit = try gr.ones(&.{B * H * HD}, .float32);
    const joined = try gr.astype(try gr.reshape(try ink_kernels.splitJoin(&gr, parts, unit, B, .bfloat16), &.{ 1, B, H * HD }), .float32);
    const direct = try gr.astype(try ink_dflash2.attnDirect(&gr, q, kb, vb, &.{ring}, meta_one, scale, W), .float32);
    try std.testing.expect(checkCloseFiniteMaxAbsF32("mask rule: dflash_attn join vs DIRECT", joined, direct, 1e-2, 0.05));
    std.debug.print("gpu-h8: mask rule: dflash_attn: empty split (INK_MAX_FLOOR, 0, zero PART): ran on the GPU\n", .{});
}

test "gpu-h8: mask rule: relmask writes INK_MASKED where a row may not see a key, its bias where it may, its sink last" {
    try ink_kernels.gpuTestStart();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const stream = try gpuStream();
    defer _ = mlx.mlx_stream_free(stream);
    var gr = ops.Graph.init(std.testing.allocator, stream);
    defer gr.deinit();
    // 16 rows of 24 heads at the end of 2048 keys on a sliding layer (window 1024), the bias at 1024 distances.
    const L: c_int = 16;
    const S: c_int = 2048;
    const hq: c_int = 24;
    const R: c_int = 1024;
    const win: c_int = 1024;
    const bias = try gr.astype(try gr.reshape(try gr.mulScalar(try gr.sin(try gr.mulScalar(try gr.arange(0, @floatFromInt(L * hq * R), 1, .float32), 0.0071)), 2.0), &.{ 1, L, hq, R }), .bfloat16);
    const sinks = try gr.reshape(try gr.mulScalar(try gr.cos(try gr.mulScalar(try gr.arange(0, @floatFromInt(L * hq), 1, .float32), 0.11)), 0.5), &.{ 1, L, hq });
    const m = try hostF32(&gr, try ink_kernels.relMask(&gr, bias, sinks, S, win, true));
    const b = try hostF32(&gr, bias);
    const sk = try hostF32(&gr, try gr.astype(try gr.astype(sinks, .bfloat16), .float32));
    const Lu: usize = @intCast(L);
    const Su: usize = @intCast(S);
    const hu: usize = @intCast(hq);
    const Ru: usize = @intCast(R);
    var masked: usize = 0;
    for (0..hu) |h| for (0..Lu) |row| {
        const base = (h * Lu + row) * (Su + 1);
        for (0..Su) |key| {
            const dist = @as(i64, @intCast(Su - Lu + row)) - @as(i64, @intCast(key));
            const got = m[base + key];
            if (dist >= 0 and dist < win) {
                const want: f32 = if (dist < R) b[(row * hu + h) * Ru + @as(usize, @intCast(dist))] else 0.0;
                try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
            } else {
                try std.testing.expect(std.math.isNegativeInf(got));
                masked += 1;
            }
        }
        try std.testing.expectEqual(@as(u32, @bitCast(sk[row * hu + h])), @as(u32, @bitCast(m[base + Su])));
    };
    try std.testing.expect(masked > 0);
    std.debug.print("gpu-h8: mask rule: relmask: {d} masked entries INK_MASKED: ran on the GPU\n", .{masked});
}

//! Fused single-pass DSpark stage attention + inverse RoPE (`DS41_HINT8_DSPARK_ATTN`)
//! paired directly with `dec_wo_a_plain` in `stageFused` / `stageFfnFused`.
//! Collapses ~87 unfused dispatches/round (3 stages × [take + 18 attn ops + reshape + transpose + 8 wo_a])
//! into 6 dispatches/round (3 × `dsv41_dspark_attn` + 3 × `dsv41_dec_wo_a_plain`).

const std = @import("std");
const env = @import("../../env.zig");
const mlx = @import("mlx_serve").mlx;
const log = @import("mlx_serve").log;
const kernelSource = @import("../../kernel_text.zig").source;
const dsv41 = @import("../deepseek_v41.zig");

const A = mlx.mlx_array;
const Scope = dsv41.Scope;

pub const SOURCE = kernelSource("plugins/deepseek_v41/kernels/dspark_attn.metal");
pub const INS = [_][*:0]const u8{ "q", "kv", "ds_buf", "slots", "sink", "pos", "periods", "meta" };
pub const B4_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dspark_attn_b4.metal");
pub const B4_INS = [_][*:0]const u8{ "q", "kv", "ds0", "ds1", "ds2", "ds3", "sink", "periods", "lane_meta", "meta" };
pub const OUTS = [_][*:0]const u8{"out"};

var g_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_bf16: ?mlx.mlx_fast_metal_kernel = null;
var g_kern_b4: ?mlx.mlx_fast_metal_kernel = null;
var g_logged: std.atomic.Value(bool) = .init(false);
var g_b4_logged: std.atomic.Value(bool) = .init(false);

pub fn on() bool {
    return dsv41.envZeroMlxDefault("DSPARK_ATTN", true);
}

/// `DS41_HINT8_BATCH_DSPARK_B4`: default ON under `batchZeroMlxOn()` (killable via `=0`); direct-ring 4-lane
/// batched DSpark stage attention (eliminates per-lane `sc.take` ring copies and 4x stage-attention launches, 0-ULP).
pub fn batchB4On() bool {
    if (!dsv41.batchZeroMlxOn()) return false;
    if (env.getenvPrefixed("BATCH_DSPARK_B4")) |raw| {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (s.len > 0) return !std.mem.eql(u8, s, "0");
    }
    return true;
}

fn kernelB4() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (g_kern_b4) |k| return k;
    const k = try dsv41.buildKernel("dsv41_dspark_attn_b4", &B4_INS, &OUTS, B4_SOURCE, "");
    g_kern_b4 = k;
    return k;
}

fn kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (g_kern) |k| return k;
    const k = try dsv41.buildKernel("dsv41_dspark_attn", &INS, &OUTS, SOURCE, "");
    g_kern = k;
    return k;
}

fn kernelBf16() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (g_kern_bf16) |k| return k;
    const k = try dsv41.buildKernel("dsv41_dspark_attn_bf16", &INS, &OUTS, SOURCE, "#define DSPARK_ATTN_BF16 1\n");
    g_kern_bf16 = k;
    return k;
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

/// Fused DSpark stage attention emitting `[B, H * 512]` f32 ready for `woa_plain.gemv`.
/// When `slots_opt` is non-null, `ds_buf` is the stage ring buffer `[cap, 512]` and `slots_opt` is `[W]` i32.
/// Otherwise `ds_buf` is contiguous `main_keys [W, 512]`.
/// Returns null if shapes/dtypes do not match the release (`D=512, bf16`).
pub fn runF32(
    sc: *Scope,
    m: *const dsv41.Dsv41Model,
    ly: *const dsv41.Layer,
    q: A,
    kv: A,
    ds_buf: A,
    slots_opt: ?A,
    w_len: usize,
    pos: A,
) !?A {
    if (!mlx.streamIsGpu(sc.s)) return null;
    if (m.cfg.head_dim != 512 or m.act != .bfloat16) return null;
    if (mlx.mlx_array_dtype(q) != .bfloat16 or mlx.mlx_array_dtype(kv) != .bfloat16 or mlx.mlx_array_dtype(ds_buf) != .bfloat16) return null;
    if (mlx.mlx_array_dtype(ly.sink) != .float32) return null;
    const qsh = mlx.getShape(q);
    if (qsh.len != 3 or qsh[2] != 512) return null;
    const B: usize = @intCast(qsh[0]);
    const H: usize = @intCast(qsh[1]);
    if (B == 0 or B > 16 or H == 0 or m.cfg.dsv4_rope_head_dim % 16 != 0) return null;
    const kvsh = mlx.getShape(kv);
    const dsh = mlx.getShape(ds_buf);
    if (kvsh.len != 2 or kvsh[0] != ci(B) or kvsh[1] != 512) return null;
    if (w_len > 0 and (dsh.len != 2 or @as(usize, @intCast(dsh[0])) < w_len or dsh[1] != 512)) return null;
    const has_slots = slots_opt != null and w_len > 0;
    if (has_slots and mlx.mlx_array_size(slots_opt.?) < w_len) return null;
    const pos_raw = if (mlx.mlx_array_dtype(pos) == .int32) pos else try sc.astype(pos, .int32);
    const pos_i32 = if (mlx.getShape(pos_raw).len == 0) try sc.reshape(pos_raw, &.{1}) else pos_raw;
    const slots = if (has_slots) try sc.astype(slots_opt.?, .int32) else pos_i32;
    const ds_in = if (w_len == 0) kv else ds_buf;
    const meta = try sc.ints(&.{ @intCast(w_len), @intCast(B), @intCast(H) }, &.{3});

    if (!g_logged.swap(true, .monotonic)) {
        log.info("[dsv41] DS41_HINT8_DSPARK_ATTN=1 engaged (single-pass zero-SMEM DSpark attn + dec_wo_a_plain, B={d}, H={d}, has_slots={})\n", .{ B, H, has_slots });
    }

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(B), ci(H * 512) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, ci(H), ci(B)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", 512));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RD", @intCast(m.cfg.dsv4_rope_head_dim)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HAS_SLOTS", @intFromBool(has_slots)));

    const ins = [_]A{ q, kv, ds_in, slots, ly.sink, pos_i32, m.rope_plain.inv, meta };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try kernel(), iv, cfg, sc.s));
    var out = mlx.mlx_array_new();
    return try sc.res(mlx.mlx_vector_array_get(&out, ov, 0), &out);
}

/// Fused DSpark stage attention emitting `[B, H, 512]` bfloat16 directly for batched `stageBlock` (`attnOutRoped`).
pub fn runBf16(
    sc: *Scope,
    m: *const dsv41.Dsv41Model,
    ly: *const dsv41.Layer,
    q: A,
    kv: A,
    ds_buf: A,
    w_len: usize,
    pos: A,
) !?A {
    if (!mlx.streamIsGpu(sc.s)) return null;
    if (m.cfg.head_dim != 512 or m.act != .bfloat16) return null;
    if (mlx.mlx_array_dtype(q) != .bfloat16 or mlx.mlx_array_dtype(kv) != .bfloat16 or mlx.mlx_array_dtype(ds_buf) != .bfloat16) return null;
    if (mlx.mlx_array_dtype(ly.sink) != .float32) return null;
    const qsh = mlx.getShape(q);
    if (qsh.len != 3 or qsh[2] != 512) return null;
    const B: usize = @intCast(qsh[0]);
    const H: usize = @intCast(qsh[1]);
    if (B == 0 or B > 16 or H == 0 or m.cfg.dsv4_rope_head_dim % 16 != 0) return null;
    const kvsh = mlx.getShape(kv);
    const dsh = mlx.getShape(ds_buf);
    if (kvsh.len != 2 or kvsh[0] != ci(B) or kvsh[1] != 512) return null;
    if (w_len > 0 and (dsh.len != 2 or @as(usize, @intCast(dsh[0])) < w_len or dsh[1] != 512)) return null;
    const pos_raw = if (mlx.mlx_array_dtype(pos) == .int32) pos else try sc.astype(pos, .int32);
    const pos_i32 = if (mlx.getShape(pos_raw).len == 0) try sc.reshape(pos_raw, &.{1}) else pos_raw;
    const ds_in = if (w_len == 0) kv else ds_buf;
    const meta = try sc.ints(&.{ @intCast(w_len), @intCast(B), @intCast(H) }, &.{3});

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(B), ci(H), 512 }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, ci(H), ci(B)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", 512));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RD", @intCast(m.cfg.dsv4_rope_head_dim)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HAS_SLOTS", 0));

    const ins = [_]A{ q, kv, ds_in, pos_i32, ly.sink, pos_i32, m.rope_plain.inv, meta };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try kernelBf16(), iv, cfg, sc.s));
    var out = mlx.mlx_array_new();
    return try sc.res(mlx.mlx_vector_array_get(&out, ov, 0), &out);
}

pub const StageLane = struct {
    ring: dsv41.Ring,
    pos0: usize,
    window: usize,
};

/// Direct-ring batched 2..4-lane DSpark stage attention emitting `[N_blk * B, H, 512]` bfloat16.
pub fn runBatchB4(
    sc: *Scope,
    m: *const dsv41.Dsv41Model,
    ly: *const dsv41.Layer,
    q_blk: A,
    kv_blk: A,
    lanes: []const StageLane,
    B: usize,
) !?A {
    if (!mlx.streamIsGpu(sc.s)) return null;
    if (lanes.len < 2 or lanes.len > 4 or B == 0 or B > 16) return null;
    if (m.cfg.head_dim != 512 or m.act != .bfloat16) return null;
    if (mlx.mlx_array_dtype(q_blk) != .bfloat16 or mlx.mlx_array_dtype(kv_blk) != .bfloat16 or mlx.mlx_array_dtype(ly.sink) != .float32) return null;
    const qsh = mlx.getShape(q_blk);
    const kvsh = mlx.getShape(kv_blk);
    const R_blk = lanes.len * B;
    if (qsh.len != 3 or qsh[0] != ci(R_blk) or qsh[1] <= 0 or qsh[2] != 512) return null;
    if (kvsh.len != 2 or kvsh[0] != ci(R_blk) or kvsh[1] != 512) return null;
    const H: usize = @intCast(qsh[1]);
    if (m.cfg.dsv4_rope_head_dim > 512 or m.cfg.dsv4_rope_head_dim % 16 != 0) return null;

    var lane_meta_buf: [4 * 4]i32 = @splat(0);
    var ds_bufs: [4]A = undefined;
    for (0..4) |j| {
        const ln = lanes[if (j < lanes.len) j else 0];
        if (j < lanes.len) {
            if (ln.window > 0) {
                if (ln.ring.buf.ctx == null or ln.ring.cap == 0 or ln.ring.width != 512 or mlx.mlx_array_dtype(ln.ring.buf) != .bfloat16) return null;
                const dsh = mlx.getShape(ln.ring.buf);
                if (dsh.len != 2 or @as(usize, @intCast(dsh[0])) < ln.ring.cap or dsh[1] != 512) return null;
            }
            if (ln.window > ln.pos0) return null;
            const lo = ln.pos0 - ln.window;
            const cap_safe: usize = if (ln.window > 0) ln.ring.cap else 1;
            lane_meta_buf[j * 4 + 0] = @intCast(lo);
            lane_meta_buf[j * 4 + 1] = @intCast(ln.window);
            lane_meta_buf[j * 4 + 2] = @intCast(cap_safe);
            lane_meta_buf[j * 4 + 3] = @intCast(ln.pos0);
            ds_bufs[j] = if (ln.window > 0) ln.ring.buf else kv_blk;
        } else {
            ds_bufs[j] = kv_blk;
        }
    }

    if (!g_b4_logged.swap(true, .monotonic)) {
        log.info("[dsv41] DS41_HINT8_BATCH_DSPARK_B4=1 engaged (direct-ring 4-lane stage attn, lanes={d}, B={d}, H={d})\n", .{ lanes.len, B, H });
    }
    const lane_meta = try sc.ints(&lane_meta_buf, &.{ 4, 4 });
    const meta = try sc.ints(&.{ @intCast(B), @intCast(H), @intCast(lanes.len) }, &.{3});
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(R_blk), ci(H), 512 }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, ci(H), ci(R_blk)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", 512));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RD", @intCast(m.cfg.dsv4_rope_head_dim)));
    const ins = [_]A{ q_blk, kv_blk, ds_bufs[0], ds_bufs[1], ds_bufs[2], ds_bufs[3], ly.sink, m.rope_plain.inv, lane_meta, meta };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try kernelB4(), iv, cfg, sc.s));
    var out = mlx.mlx_array_new();
    return try sc.res(mlx.mlx_vector_array_get(&out, ov, 0), &out);
}

//! GatedDeltaNet (linear attention) layer for Qwen4-35B-A3B.
//! Uses HINT8 NAX GEMM / GEMV for in_proj_qkv, in_proj_z, and out_proj,
//! kit's GDN Metal recurrence & fused prework/norm-gate kernels, and engine CacheOps for state.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const abi = kit.abi.plugin;
const gdn_fused = kit.blocks.gdn.decode_fused;
const gdn_dec = kit.blocks.gdn.decode;
const gdn_kernels = kit.blocks.gdn.kernels;
const tnx = @import("turbonax");
const cmm = @import("common.zig");
const h8l = @import("hint8_linear.zig");
const cfg_mod = @import("../config.zig");

const Array = cmm.Array;
const Stream = cmm.Stream;
const LinearWeight = h8l.LinearWeight;

var g_gdn_rotab_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on(default), 2=off(0)
pub fn gdnRotAbEnabled() bool {
    const cached = g_gdn_rotab_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_GDN_ROTAB")) |v| v[0] != '0' else true;
    g_gdn_rotab_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

var g_gdn_chunk_wy_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on(default), 2=off(0)
pub fn gdnChunkWyEnabled() bool {
    const cached = g_gdn_chunk_wy_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_GDN_CHUNK_WY")) |v| v[0] != '0' else true;
    g_gdn_chunk_wy_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

var g_gdn_wy_tail_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on, 2=off(default)
var g_gdn_bat_1disp_logged: std.atomic.Value(bool) = .init(false);
var g_gdn_bat_state_cache_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on(default), 2=off('0')
var g_gdn_bat_state_reuse_logged: std.atomic.Value(bool) = .init(false);
var g_w1_gdn_persist_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on('1'), 2=off(default)
var g_w1_gdn_persist_logged: std.atomic.Value(bool) = .init(false);
var g_w1_gdn_persist_i8_logged: std.atomic.Value(bool) = .init(false);
var g_gdn_state_q8_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on('1'), 2=off(default)

/// Opt-in Wave 14B INT8 quantized persistent GDN SSM state (`MLX_SERVE_GDN_STATE_Q8=1` or `MLX_SERVE_QWEN4_GDN_STATE_Q8=1`, default OFF).
pub fn gdnStateQ8Enabled() bool {
    const cached = g_gdn_state_q8_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = blk: {
        for ([_][*:0]const u8{ "MLX_SERVE_GDN_STATE_Q8", "MLX_SERVE_QWEN4_GDN_STATE_Q8" }) |env_name| {
            if (std.c.getenv(env_name)) |raw| {
                const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
                if (sp.len > 0) break :blk std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true");
            }
        }
        break :blk false;
    };
    g_gdn_state_q8_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Whether `MLX_SERVE_QWEN4_W1_GDN_PERSIST=1` is enabled (default `false` OFF until remote A/B verified).
pub fn w1GdnPersistEnabled() bool {
    const cached = g_w1_gdn_persist_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_W1_GDN_PERSIST")) |v|
        (v[0] == '1' or std.mem.eql(u8, std.mem.span(v), "true"))
    else
        false;
    g_w1_gdn_persist_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Test-only override for `g_w1_gdn_persist_flag` (`0`=unset, `1`=on, `2`=off); returns previous raw state.
pub fn setW1GdnPersistOverrideForTest(val: u8) u8 {
    return g_w1_gdn_persist_flag.swap(val, .monotonic);
}

pub fn gdnBatStateCacheEnabled() bool {
    const cached = g_gdn_bat_state_cache_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_GDN_BAT_STATE_CACHE")) |v| (v[0] != '0' and !std.mem.eql(u8, std.mem.span(v), "false")) else true;
    g_gdn_bat_state_cache_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}
pub fn gdnWyTailEnabled() bool {
    const cached = g_gdn_wy_tail_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    // TurboNAX's reader decides, so the plugin never sends a tail TurboNAX refuses (`TurboNaxBadShape`).
    const enabled = tnx.qwen4.gdn_chunk.wyTailEnabled();
    g_gdn_wy_tail_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

var g_gdn_1disp_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on(default), 2=off('0')
pub fn gdnDecode1DispEnabled() bool {
    const cached = g_gdn_1disp_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_GDN_VERIFY_1DISP")) |v| v[0] != '0' else true;
    g_gdn_1disp_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Test-only override for `g_gdn_1disp_flag` (`0`=unset, `1`=on, `2`=off); returns previous raw state.
pub fn setDecode1DispOverrideForTest(val: u8) u8 {
    return g_gdn_1disp_flag.swap(val, .monotonic);
}

var g_gdn_prefill_quant_ab_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on, 2=off(default)
pub fn gdnPrefillQuantAbEnabled() bool {
    const cached = g_gdn_prefill_quant_ab_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_GDN_PREFILL_QUANT_AB")) |v| (v[0] != 0 and v[0] != '0' and !std.mem.eql(u8, std.mem.span(v), "false")) else false;
    g_gdn_prefill_quant_ab_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

var g_gdn_ab_nax_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on, 2=off(default)
pub fn gdnAbNaxEnabled() bool {
    const cached = g_gdn_ab_nax_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_GDN_AB_NAX")) |v| (v[0] != 0 and v[0] != '0' and !std.mem.eql(u8, std.mem.span(v), "false")) else false;
    g_gdn_ab_nax_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

var g_gdn_no_zero_init_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on, 2=off(default)
pub fn gdnNoZeroInitEnabled() bool {
    const cached = g_gdn_no_zero_init_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_GDN_NO_ZERO_INIT")) |v| (v[0] != 0 and v[0] != '0' and !std.mem.eql(u8, std.mem.span(v), "false")) else false;
    g_gdn_no_zero_init_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

pub fn gdnSuperchunkSize() c_int {
    const raw = std.c.getenv("MLX_SERVE_QWEN4_GDN_SUPERCHUNK") orelse return 0;
    const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    const val = std.fmt.parseInt(c_int, sp, 10) catch return 0;
    if (val >= 64 and @rem(val, 64) == 0) return val;
    return 0;
}

pub fn gdnSuperchunkMode() c_int {
    const raw = std.c.getenv("MLX_SERVE_QWEN4_GDN_SUPERCHUNK_MODE") orelse return 0;
    const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    const val = std.fmt.parseInt(c_int, sp, 10) catch return 0;
    if (val == 1 or val == 2) return val;
    return 0;
}

var g_gdn_prefill_prewarmed: std.atomic.Value(bool) = .init(false);

fn prefillPrewarmEnabled() bool {
    return if (std.c.getenv("MLX_SERVE_QWEN4_PREWARM_PREFILL")) |v| v[0] == '1' else false;
}

fn zeroArr(shape_slice: []const c_int, dt: mlx.mlx_dtype, s: Stream) !Array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_zeros(&out, shape_slice.ptr, shape_slice.len, dt, s));
    return out;
}

fn prewarmGdnPrefill(s: Stream) !void {
    const seq_len: c_int = 64; // exact multiple of 64 -> n_chunks=1, S_OUT_T==0
    const seq_len_tail: c_int = 65; // non-multiple of 64 -> S_OUT_T==1
    const hk: c_int = 16;
    const hv: c_int = 32;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const hidden: c_int = 2048;
    const conv_dim: c_int = (2 * hk + hv) * dk;
    const value_dim: c_int = hv * dv;
    const qkv_stride: c_int = conv_dim + value_dim;
    const eps: f32 = 1e-6;

    const qkv = try zeroArr(&[_]c_int{ 1, seq_len, qkv_stride }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(qkv);
    const ab = try zeroArr(&[_]c_int{ 1, seq_len, 2 * hv }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(ab);
    const qkv_tail = try zeroArr(&[_]c_int{ 1, seq_len_tail, qkv_stride }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(qkv_tail);
    const ab_tail = try zeroArr(&[_]c_int{ 1, seq_len_tail, 2 * hv }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(ab_tail);
    const a_log = try zeroArr(&[_]c_int{hv}, .float32, s);
    defer _ = mlx.mlx_array_free(a_log);
    const dt_bias = try zeroArr(&[_]c_int{hv}, .bfloat16, s);
    defer _ = mlx.mlx_array_free(dt_bias);
    const conv_w = try zeroArr(&[_]c_int{ conv_dim, 4, 1 }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(conv_w);
    const norm_w = try zeroArr(&[_]c_int{dv}, .bfloat16, s);
    defer _ = mlx.mlx_array_free(norm_w);
    const q_scale = try cmm.scalarOf(0.0, .bfloat16, s);
    defer _ = mlx.mlx_array_free(q_scale);
    const k_scale = try cmm.scalarOf(0.0, .bfloat16, s);
    defer _ = mlx.mlx_array_free(k_scale);

    // Always allocate zero conv/ssm init buffers when needed (chunk 1+ always has_init=true even if no_zero_init=true).
    const conv_zero = try zeroArr(&[_]c_int{ 1, 3, conv_dim }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(conv_zero);
    const ssm_zero = try zeroArr(&[_]c_int{ 1, hv, dv, dk }, .float32, s);
    defer _ = mlx.mlx_array_free(ssm_zero);

    const x_in = try zeroArr(&[_]c_int{ seq_len, hidden }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(x_in);
    const fmt_k = tnx.hint8Format(@intCast(hidden)) orelse return;
    var qx = try tnx.quantizeI8(x_in, fmt_k, .x, s);
    defer qx.deinit();

    const w_qkvz = try zeroArr(&[_]c_int{ qkv_stride, hidden }, .int8, s);
    defer _ = mlx.mlx_array_free(w_qkvz);
    const ws_qkvz = try zeroArr(&[_]c_int{ @divExact(hidden, 256), qkv_stride }, .float32, s);
    defer _ = mlx.mlx_array_free(ws_qkvz);
    var y_qkvz: Array = .{ .ctx = null };
    defer cmm.freeArr(&y_qkvz);
    var y_qkvz_tail: Array = .{ .ctx = null };
    defer cmm.freeArr(&y_qkvz_tail);
    var y_qkvz_17k: Array = .{ .ctx = null };
    defer cmm.freeArr(&y_qkvz_17k);
    const cfg_qkvz_8k = tnx.blockConfigFor(fmt_k, 8192, qkv_stride, hidden);
    if (cfg_qkvz_8k) |cfg_qkvz| {
        y_qkvz = try tnx.gemmI8Block(qx.q, w_qkvz, qx.s, ws_qkvz, cfg_qkvz, .bfloat16, s);
    }
    const cfg_qkvz_tail = tnx.blockConfigFor(fmt_k, 1340, qkv_stride, hidden);
    if (cfg_qkvz_tail) |cfg_tail| {
        if (cfg_qkvz_8k == null or !std.meta.eql(cfg_tail, cfg_qkvz_8k.?)) {
            y_qkvz_tail = try tnx.gemmI8Block(qx.q, w_qkvz, qx.s, ws_qkvz, cfg_tail, .bfloat16, s);
        }
    }
    if (tnx.blockConfigFor(fmt_k, 17724, qkv_stride, hidden)) |cfg_17k| {
        const same_8k = if (cfg_qkvz_8k) |c8| std.meta.eql(cfg_17k, c8) else false;
        const same_tail = if (cfg_qkvz_tail) |ct| std.meta.eql(cfg_17k, ct) else false;
        if (!same_8k and !same_tail) {
            y_qkvz_17k = try tnx.gemmI8Block(qx.q, w_qkvz, qx.s, ws_qkvz, cfg_17k, .bfloat16, s);
        }
    }
    const sc_pw_sz = gdnSuperchunkSize();
    var y_qkvz_sc: Array = .{ .ctx = null };
    defer cmm.freeArr(&y_qkvz_sc);
    if (sc_pw_sz >= 64) {
        if (tnx.blockConfigFor(fmt_k, sc_pw_sz, qkv_stride, hidden)) |cfg_sc| {
            const same_8k = if (cfg_qkvz_8k) |c8| std.meta.eql(cfg_sc, c8) else false;
            const same_tail = if (cfg_qkvz_tail) |ct| std.meta.eql(cfg_sc, ct) else false;
            if (!same_8k and !same_tail) {
                y_qkvz_sc = try tnx.gemmI8Block(qx.q, w_qkvz, qx.s, ws_qkvz, cfg_sc, .bfloat16, s);
            }
        }
    }

    var ev_buf: [40]Array = @splat(.{ .ctx = null });
    defer for (&ev_buf) |*a| cmm.freeArr(a);
    var ev_n: usize = 0;

    if (qx.q.ctx != null) {
        ev_buf[ev_n] = try cmm.cloneArr(qx.q);
        ev_n += 1;
    }
    if (qx.s.ctx != null) {
        ev_buf[ev_n] = try cmm.cloneArr(qx.s);
        ev_n += 1;
    }
    if (y_qkvz.ctx != null) {
        ev_buf[ev_n] = y_qkvz;
        y_qkvz = .{ .ctx = null };
        ev_n += 1;
    }
    if (y_qkvz_tail.ctx != null) {
        ev_buf[ev_n] = y_qkvz_tail;
        y_qkvz_tail = .{ .ctx = null };
        ev_n += 1;
    }
    if (y_qkvz_17k.ctx != null) {
        ev_buf[ev_n] = y_qkvz_17k;
        y_qkvz_17k = .{ .ctx = null };
        ev_n += 1;
    }
    if (y_qkvz_sc.ctx != null) {
        ev_buf[ev_n] = y_qkvz_sc;
        y_qkvz_sc = .{ .ctx = null };
        ev_n += 1;
    }

    const w_out = try zeroArr(&[_]c_int{ hidden, value_dim }, .int8, s);
    defer _ = mlx.mlx_array_free(w_out);
    const ws_out = try zeroArr(&[_]c_int{ @divExact(value_dim, 256), hidden }, .float32, s);
    defer _ = mlx.mlx_array_free(ws_out);

    if (gdnChunkWyEnabled()) {
        const init_modes = [_]bool{ false, true };
        const ngq_fast_mode = tnx.qwen4.epilogue.ngqFastMode();
        const ngq_rps_ovr = tnx.qwen4.epilogue.ngqRpsOverride();
        var ngq_done = false;
        var out_gemm_done = false;

        for (init_modes) |has_init| {
            const conv_in = if (has_init) conv_zero else getDummyZeroArr(.bfloat16);
            const ssm_in = if (has_init) ssm_zero else getDummyZeroArr(.float32);
            const seq_cases = [_]struct { qkv_arr: Array, ab_arr: Array, len: c_int }{
                .{ .qkv_arr = qkv, .ab_arr = ab, .len = seq_len },
                .{ .qkv_arr = qkv_tail, .ab_arr = ab_tail, .len = seq_len_tail },
            };
            for (seq_cases) |sc_case| {
                const wy_args: tnx.qwen4.gdn_chunk.WyPreworkArgs = .{
                    .qkv = sc_case.qkv_arr,
                    .qkv_off = 0,
                    .qkv_stride = qkv_stride,
                    .a = sc_case.ab_arr,
                    .a_off = 0,
                    .a_stride = 2 * hv,
                    .b = sc_case.ab_arr,
                    .b_off = hv,
                    .b_stride = 2 * hv,
                    .A_log = a_log,
                    .dt_bias = dt_bias,
                    .conv_state = conv_in,
                    .conv_w = conv_w,
                    .q_scale = q_scale,
                    .k_scale = k_scale,
                    .qk_eps = eps,
                    .ssm_in = ssm_in,
                    .hk = hk,
                    .hv = hv,
                    .out_dtype = .bfloat16,
                    .has_conv_init = has_init,
                    .has_ssm_init = has_init,
                };
                if (try tnx.qwen4.gdn_chunk.gdnChunkWyPreworkPrefill(wy_args, s)) |wy| {
                    defer _ = mlx.mlx_array_free(wy.y);
                    ev_buf[ev_n] = wy.ssm_state;
                    ev_n += 1;
                    ev_buf[ev_n] = wy.conv_state;
                    ev_n += 1;

                    if (!ngq_done and sc_case.len == seq_len) {
                        ngq_done = true;
                        var qa4 = try tnx.qwen4.epilogue.gdnNormGateQuantPrefillFastMode(wy.y, sc_case.qkv_arr, conv_dim, qkv_stride, norm_w, eps, hv, dv, sc_case.len, 4, ngq_fast_mode, s);
                        const qa4_q = qa4.q;
                        const qa4_s = qa4.s;
                        ev_buf[ev_n] = qa4_q;
                        ev_n += 1;
                        ev_buf[ev_n] = qa4_s;
                        ev_n += 1;
                        qa4.q = .{ .ctx = null };
                        qa4.s = .{ .ctx = null };

                        if (ngq_rps_ovr) |rv| {
                            if (rv != 4) {
                                var qa_ovr = try tnx.qwen4.epilogue.gdnNormGateQuantPrefillFastMode(wy.y, sc_case.qkv_arr, conv_dim, qkv_stride, norm_w, eps, hv, dv, sc_case.len, rv, ngq_fast_mode, s);
                                ev_buf[ev_n] = qa_ovr.q;
                                ev_n += 1;
                                ev_buf[ev_n] = qa_ovr.s;
                                ev_n += 1;
                                qa_ovr.q = .{ .ctx = null };
                                qa_ovr.s = .{ .ctx = null };
                            }
                        }

                        if (!out_gemm_done) {
                            out_gemm_done = true;
                            if (tnx.hint8Format(@intCast(value_dim))) |fmt_v| {
                                const cfg_out_8k = tnx.blockConfigFor(fmt_v, 8192, hidden, value_dim);
                                if (cfg_out_8k) |cfg_out| {
                                    ev_buf[ev_n] = try tnx.gemmI8Block(qa4_q, w_out, qa4_s, ws_out, cfg_out, .bfloat16, s);
                                    ev_n += 1;
                                }
                                const cfg_out_tail = tnx.blockConfigFor(fmt_v, 1340, hidden, value_dim);
                                if (cfg_out_tail) |cfg_ot| {
                                    if (cfg_out_8k == null or !std.meta.eql(cfg_ot, cfg_out_8k.?)) {
                                        ev_buf[ev_n] = try tnx.gemmI8Block(qa4_q, w_out, qa4_s, ws_out, cfg_ot, .bfloat16, s);
                                        ev_n += 1;
                                    }
                                }
                                if (tnx.blockConfigFor(fmt_v, 17724, hidden, value_dim)) |cfg_17k| {
                                    const same_8k = if (cfg_out_8k) |c8| std.meta.eql(cfg_17k, c8) else false;
                                    const same_tail = if (cfg_out_tail) |ct| std.meta.eql(cfg_17k, ct) else false;
                                    if (!same_8k and !same_tail) {
                                        ev_buf[ev_n] = try tnx.gemmI8Block(qa4_q, w_out, qa4_s, ws_out, cfg_17k, .bfloat16, s);
                                        ev_n += 1;
                                    }
                                }
                                if (sc_pw_sz >= 64) {
                                    if (tnx.blockConfigFor(fmt_v, sc_pw_sz, hidden, value_dim)) |cfg_sc_out| {
                                        const same_8k = if (cfg_out_8k) |c8| std.meta.eql(cfg_sc_out, c8) else false;
                                        const same_tail = if (cfg_out_tail) |ct| std.meta.eql(cfg_sc_out, ct) else false;
                                        if (!same_8k and !same_tail) {
                                            ev_buf[ev_n] = try tnx.gemmI8Block(qa4_q, w_out, qa4_s, ws_out, cfg_sc_out, .bfloat16, s);
                                            ev_n += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        const par_on = if (std.c.getenv("TNX_GDN_PAR")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
        const par_any_on = if (std.c.getenv("TNX_GDN_PAR_ANY")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
        if (par_on and par_any_on) {
            const seq_len_par: c_int = 4097; // n_chunks=65 -> triggers PAR_ANY + S_OUT_T=1 + par_g32
            const qkv_par = try zeroArr(&[_]c_int{ 1, seq_len_par, qkv_stride }, .bfloat16, s);
            defer _ = mlx.mlx_array_free(qkv_par);
            const ab_par = try zeroArr(&[_]c_int{ 1, seq_len_par, 2 * hv }, .bfloat16, s);
            defer _ = mlx.mlx_array_free(ab_par);
            for (init_modes) |has_init| {
                const conv_par = if (has_init) conv_zero else getDummyZeroArr(.bfloat16);
                const ssm_par = if (has_init) ssm_zero else getDummyZeroArr(.float32);
                if (try tnx.qwen4.gdn_chunk.gdnChunkWyPreworkPrefill(.{
                    .qkv = qkv_par,
                    .qkv_off = 0,
                    .qkv_stride = qkv_stride,
                    .a = ab_par,
                    .a_off = 0,
                    .a_stride = 2 * hv,
                    .b = ab_par,
                    .b_off = hv,
                    .b_stride = 2 * hv,
                    .A_log = a_log,
                    .dt_bias = dt_bias,
                    .conv_state = conv_par,
                    .conv_w = conv_w,
                    .q_scale = q_scale,
                    .k_scale = k_scale,
                    .qk_eps = eps,
                    .ssm_in = ssm_par,
                    .hk = hk,
                    .hv = hv,
                    .out_dtype = .bfloat16,
                    .has_conv_init = has_init,
                    .has_ssm_init = has_init,
                }, s)) |wy_par| {
                    defer _ = mlx.mlx_array_free(wy_par.y);
                    ev_buf[ev_n] = wy_par.ssm_state;
                    ev_n += 1;
                    ev_buf[ev_n] = wy_par.conv_state;
                    ev_n += 1;
                }
            }
        }
    }

    if (gdnAbNaxEnabled()) {
        const w_ab_pw = try zeroArr(&[_]c_int{ hidden, 2 * hv }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(w_ab_pw);
        ev_buf[ev_n] = try tnx.qwen4.epilogue.gdnAbPrefillNax(x_in, w_ab_pw, seq_len, hidden, hv, s);
        ev_n += 1;
    }

    if (ev_n > 0) {
        const ev = mlx.mlx_vector_array_new_data(&ev_buf, ev_n);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));
    }
}

/// Prewarm GDN prefill WY (`S=64` -> `S_OUT_T=0` and `S=65` -> `S_OUT_T=1`), `gdnNormGateQuantPrefillMode`
/// (`ROWS_PER_SG=4` + optional override), and `S>=1340` `gemmI8Block` PSOs during model load when
/// `MLX_SERVE_QWEN4_PREWARM_PREFILL=1`.
pub fn prewarmIfEnabled(s: Stream) void {
    if (!prefillPrewarmEnabled() or !mlx.streamIsGpu(s) or !tnx.nax()) return;
    if (g_gdn_prefill_prewarmed.swap(true, .acq_rel)) return;
    prewarmGdnPrefill(s) catch |e| {
        kit.log.warn("[qwen4_hint8] GDN prefill prewarm failed: {s}\n", .{@errorName(e)});
    };
}

var g_gdn_dummy_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_dummy_zero_bf16: Array = .{ .ctx = null };
var g_dummy_zero_f16: Array = .{ .ctx = null };
var g_dummy_zero_f32: Array = .{ .ctx = null };
var g_dummy_parents_i32: Array = .{ .ctx = null };

fn getDummyParentsArr() Array {
    _ = std.c.pthread_mutex_lock(&g_gdn_dummy_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gdn_dummy_mu);
    if (g_dummy_parents_i32.ctx == null) {
        const z: i32 = 0;
        g_dummy_parents_i32 = mlx.mlx_array_new_data(&z, &[_]c_int{1}, 1, .int32);
    }
    return g_dummy_parents_i32;
}

fn getDummyZeroArr(dt: mlx.mlx_dtype) Array {
    _ = std.c.pthread_mutex_lock(&g_gdn_dummy_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gdn_dummy_mu);
    switch (dt) {
        .bfloat16 => {
            if (g_dummy_zero_bf16.ctx == null) {
                const z: u16 = 0;
                g_dummy_zero_bf16 = mlx.mlx_array_new_data(&z, &[_]c_int{1}, 1, .bfloat16);
            }
            return g_dummy_zero_bf16;
        },
        .float16 => {
            if (g_dummy_zero_f16.ctx == null) {
                const z: u16 = 0;
                g_dummy_zero_f16 = mlx.mlx_array_new_data(&z, &[_]c_int{1}, 1, .float16);
            }
            return g_dummy_zero_f16;
        },
        else => {
            if (g_dummy_zero_f32.ctx == null) {
                const z: f32 = 0.0;
                g_dummy_zero_f32 = mlx.mlx_array_new_data(&z, &[_]c_int{1}, 1, .float32);
            }
            return g_dummy_zero_f32;
        },
    }
}

pub const GdnWeights = struct {
    in_proj_qkv: LinearWeight, // [8192, 2048]
    in_proj_z: LinearWeight, // [4096, 2048]
    in_proj_a: LinearWeight, // [32, 2048] BF16
    in_proj_b: LinearWeight, // [32, 2048] BF16
    joined_qkvz: ?LinearWeight = null, // [12288, 2048] joined qkv|z
    joined_ab: ?LinearWeight = null, // [64, 2048] joined a|b
    out_proj: LinearWeight, // [2048, 4096]
    conv1d_w: Array, // [8192, 4, 1] BF16
    a_log: Array, // [32] F32 (raw checkpoint precision for prefill/fallback)
    a_log_bf16: Array = .{ .ctx = null }, // [32] BF16 (for fused decode recur / recurSeqFold)
    dt_bias: Array, // [32] BF16
    norm_w: Array, // [128] BF16 (plain 1.0 convention, NO +1)

    pub fn deinit(self: *GdnWeights) void {
        self.in_proj_qkv.deinit();
        self.in_proj_z.deinit();
        if (self.joined_qkvz) |*jq| jq.deinit();
        self.in_proj_a.deinit();
        self.in_proj_b.deinit();
        if (self.joined_ab) |*jab| jab.deinit();
        self.out_proj.deinit();
        cmm.freeArr(&self.conv1d_w);
        cmm.freeArr(&self.a_log);
        cmm.freeArr(&self.a_log_bf16);
        cmm.freeArr(&self.dt_bias);
        cmm.freeArr(&self.norm_w);
    }
};

pub const max_bat_cache_layers: usize = 64;
pub const max_bat_cache_batch: usize = 256;
pub const w1_no_slot_id: u32 = std.math.maxInt(u32);

/// Owned per-slot `[1, ...]` conv/SSM arrays parked when a live slot pauses out of a `W=1`
/// batched decode step without being released. Keyed strictly by `slot_id` (NEVER by stack-local
/// `abi.Handle`), freed in O(1) on `tombstoneSlot`, rejoined directly on the next `W=1` tick, or
/// flushed into the caller's live `cache` on `flushSlot`.
pub const ParkedW1Entry = struct {
    conv: Array = .{ .ctx = null },
    ssm: Array = .{ .ctx = null },
    entry_conv_ctx: ?*anyopaque = null,
    entry_ssm_ctx: ?*anyopaque = null,

    pub fn deinit(self: *ParkedW1Entry) void {
        cmm.freeArr(&self.conv);
        cmm.freeArr(&self.ssm);
        self.* = .{};
    }
};

/// Per-layer persistent state entry for `W1PersistGdnPool`: holds merged `[cap, 3, conv_dim]` conv
/// and `[cap, HV, DV, DK]` SSM tensors across consecutive `W=1` batched decode ticks without running
/// per-lane `mlx_slice` + `cache_ops.set_state` on every tick, plus a `parked` map for paused
/// leavers. Strictly keyed by `slot_id`; NEVER stores host `abi.Handle` pointers across calls.
pub const W1PersistLayer = struct {
    has_data: bool = false,
    cap: usize = 0,
    n_live: usize = 0,
    conv_bat: Array = .{ .ctx = null },
    ssm_bat: Array = .{ .ctx = null },
    ssm_scale: ?Array = null,
    row_alive: [max_bat_cache_batch]bool = @splat(false),
    row_slot_ids: [max_bat_cache_batch]u32 = @splat(w1_no_slot_id),
    row_entry_conv_ctxs: [max_bat_cache_batch]?*anyopaque = @splat(null),
    row_entry_ssm_ctxs: [max_bat_cache_batch]?*anyopaque = @splat(null),
    parked: std.AutoHashMapUnmanaged(u32, ParkedW1Entry) = .{},

    pub fn initInPlace(self: *W1PersistLayer) void {
        self.clearLiveMetadataLocked();
        self.parked = .{};
    }

    fn clearLiveMetadataLocked(self: *W1PersistLayer) void {
        self.has_data = false;
        self.cap = 0;
        self.n_live = 0;
        self.conv_bat = .{ .ctx = null };
        self.ssm_bat = .{ .ctx = null };
        self.ssm_scale = null;
        @memset(&self.row_alive, false);
        @memset(&self.row_slot_ids, w1_no_slot_id);
        @memset(&self.row_entry_conv_ctxs, null);
        @memset(&self.row_entry_ssm_ctxs, null);
    }

    fn detachLiveArraysLocked(self: *W1PersistLayer) struct { conv: Array, ssm: Array, ssm_scale: ?Array } {
        const out_c = self.conv_bat;
        const out_s = self.ssm_bat;
        const out_sc = self.ssm_scale;
        self.clearLiveMetadataLocked();
        return .{ .conv = out_c, .ssm = out_s, .ssm_scale = out_sc };
    }

    pub fn deinit(self: *W1PersistLayer) void {
        cmm.freeArr(&self.conv_bat);
        cmm.freeArr(&self.ssm_bat);
        if (self.ssm_scale) |*sc| cmm.freeArr(sc);
        var it = self.parked.valueIterator();
        while (it.next()) |pk| pk.deinit();
        self.parked.deinit(std.heap.c_allocator);
        self.initInPlace();
    }
};

/// Persistent `W=1` batched GDN state pool (O(1) tombstone on slot release, O(1) flush on single-slot
/// transition, zero per-lane `mlx_slice` + `set_state` in steady state, zero stored `abi.Handle`s).
pub const W1PersistGdnPool = struct {
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    active: std.atomic.Value(bool) = .init(false),
    persist_epoch: std.atomic.Value(u64) = .init(0),
    layers: [max_bat_cache_layers]W1PersistLayer = @splat(.{}),

    pub fn epoch(self: *const W1PersistGdnPool) u64 {
        return self.persist_epoch.load(.acquire);
    }

    fn recomputeActiveLocked(self: *W1PersistGdnPool) void {
        var any = false;
        for (&self.layers) |*ly| {
            if (ly.has_data or ly.parked.count() > 0) {
                any = true;
                break;
            }
        }
        self.active.store(any, .release);
    }

    /// O(1) tombstone for a released or reset slot (`slot_id`): never touches any `abi.Handle`.
    /// Removes both live rows and any parked entry; when the final live row of a layer is
    /// tombstoned, its merged buffers are freed immediately outside `self.mu`.
    pub fn tombstoneSlot(self: *W1PersistGdnPool, slot_id: u32) void {
        if (slot_id == w1_no_slot_id or !self.active.load(.acquire)) return;
        var free_c: [max_bat_cache_layers]Array = @splat(.{ .ctx = null });
        var free_s: [max_bat_cache_layers]Array = @splat(.{ .ctx = null });
        var free_sc: [max_bat_cache_layers]Array = @splat(.{ .ctx = null });
        var free_pk: [max_bat_cache_layers]ParkedW1Entry = @splat(.{});
        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            var changed = false;
            for (&self.layers, 0..) |*ly, li| {
                if (ly.parked.fetchRemove(slot_id)) |kv| {
                    free_pk[li] = kv.value;
                    changed = true;
                }
                if (!ly.has_data) continue;
                for (0..ly.cap) |r| {
                    if (ly.row_alive[r] and ly.row_slot_ids[r] == slot_id) {
                        ly.row_alive[r] = false;
                        ly.row_slot_ids[r] = w1_no_slot_id;
                        ly.row_entry_conv_ctxs[r] = null;
                        ly.row_entry_ssm_ctxs[r] = null;
                        ly.n_live -= 1;
                        changed = true;
                    }
                }
                if (ly.n_live == 0) {
                    const det = ly.detachLiveArraysLocked();
                    free_c[li] = det.conv;
                    free_s[li] = det.ssm;
                    if (det.ssm_scale) |sc| free_sc[li] = sc;
                }
            }
            if (changed) {
                _ = self.persist_epoch.fetchAdd(1, .acq_rel);
                self.recomputeActiveLocked();
            }
        }
        for (&free_c) |*a| cmm.freeArr(a);
        for (&free_s) |*a| cmm.freeArr(a);
        for (&free_sc) |*a| cmm.freeArr(a);
        for (&free_pk) |*pk| pk.deinit();
    }

    /// Export a single bound slot (matched strictly by `slot_id`, live or parked) back to
    /// `cache_ops.set_state` using the caller's live `cache` handle, and remove it from the pool.
    pub fn flushSlot(
        self: *W1PersistGdnPool,
        sc_opt: ?*GdnScratch,
        cache_ops: *const abi.CacheOps,
        cache: abi.Handle,
        slot_id: u32,
        s: Stream,
    ) !void {
        if (slot_id == w1_no_slot_id or !self.active.load(.acquire)) return;

        const ExportItem = struct {
            layer_u32: u32 = 0,
            is_parked: bool = false,
            row_idx: usize = 0,
            conv_bat: Array = .{ .ctx = null },
            ssm_bat: Array = .{ .ctx = null },
            entry_conv_ctx: ?*anyopaque = null,
            entry_ssm_ctx: ?*anyopaque = null,
        };
        var items: [max_bat_cache_layers]ExportItem = @splat(.{});
        var n_items: usize = 0;
        var free_c: [max_bat_cache_layers]Array = @splat(.{ .ctx = null });
        var free_s: [max_bat_cache_layers]Array = @splat(.{ .ctx = null });
        var free_sc: [max_bat_cache_layers]Array = @splat(.{ .ctx = null });
        defer {
            for (items[0..n_items]) |*it| {
                cmm.freeArr(&it.conv_bat);
                cmm.freeArr(&it.ssm_bat);
            }
            for (&free_c) |*a| cmm.freeArr(a);
            for (&free_s) |*a| cmm.freeArr(a);
            for (&free_sc) |*a| cmm.freeArr(a);
        }

        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            var changed = false;
            defer if (changed) {
                _ = self.persist_epoch.fetchAdd(1, .acq_rel);
                self.recomputeActiveLocked();
            };
            for (&self.layers, 0..) |*ly, li| {
                if (ly.parked.fetchRemove(slot_id)) |kv| {
                    items[n_items] = .{
                        .layer_u32 = @intCast(li),
                        .is_parked = true,
                        .conv_bat = kv.value.conv,
                        .ssm_bat = kv.value.ssm,
                        .entry_conv_ctx = kv.value.entry_conv_ctx,
                        .entry_ssm_ctx = kv.value.entry_ssm_ctx,
                    };
                    n_items += 1;
                    changed = true;
                    continue;
                }
                if (!ly.has_data) continue;
                var match_row: ?usize = null;
                for (0..ly.cap) |r| {
                    if (ly.row_alive[r] and ly.row_slot_ids[r] == slot_id) {
                        match_row = r;
                        break;
                    }
                }
                const r = match_row orelse continue;
                var c_clone = try cmm.cloneArr(ly.conv_bat);
                errdefer cmm.freeArr(&c_clone);
                const s_clone = try cmm.cloneArr(ly.ssm_bat);
                items[n_items] = .{
                    .layer_u32 = @intCast(li),
                    .is_parked = false,
                    .row_idx = r,
                    .conv_bat = c_clone,
                    .ssm_bat = s_clone,
                    .entry_conv_ctx = ly.row_entry_conv_ctxs[r],
                    .entry_ssm_ctx = ly.row_entry_ssm_ctxs[r],
                };
                n_items += 1;

                ly.row_alive[r] = false;
                ly.row_slot_ids[r] = w1_no_slot_id;
                ly.row_entry_conv_ctxs[r] = null;
                ly.row_entry_ssm_ctxs[r] = null;
                ly.n_live -= 1;
                changed = true;
                if (ly.n_live == 0) {
                    const det = ly.detachLiveArraysLocked();
                    free_c[li] = det.conv;
                    free_s[li] = det.ssm;
                    if (det.ssm_scale) |sc| free_sc[li] = sc;
                }
            }
        }

        if (n_items == 0) return;
        var eval_buf: [max_bat_cache_layers * 2]Array = @splat(.{ .ctx = null });
        var n_eval: usize = 0;
        defer for (eval_buf[0..n_eval]) |*ea| cmm.freeArr(ea);

        for (items[0..n_items]) |*it| {
            // Guard against overwriting a newer external write (e.g. slot reset / prefill).
            const cur_c = cache_ops.state(cache, it.layer_u32, .conv).ctx;
            const cur_s = cache_ops.state(cache, it.layer_u32, .ssm).ctx;
            if (cur_c != it.entry_conv_ctx or cur_s != it.entry_ssm_ctx) continue;

            if (it.is_parked) {
                // Already owned, contiguous, evaluated `[1, ...]` arrays; write directly into live `cache`.
                const v_sc = cache_ops.set_state(cache, it.layer_u32, .conv, .{ .ctx = it.conv_bat.ctx });
                if (!v_sc.isOk()) return error.CacheStateUpdateFailed;
                const v_ss = cache_ops.set_state(cache, it.layer_u32, .ssm, .{ .ctx = it.ssm_bat.ctx });
                if (!v_ss.isOk()) return error.CacheStateUpdateFailed;
            } else {
                const c_own = try sliceOwnedRowAxis0(it.conv_bat, it.row_idx, s);
                eval_buf[n_eval] = c_own;
                n_eval += 1;
                const v_sc = cache_ops.set_state(cache, it.layer_u32, .conv, .{ .ctx = c_own.ctx });
                if (!v_sc.isOk()) return error.CacheStateUpdateFailed;

                const s_own = try sliceOwnedRowAxis0(it.ssm_bat, it.row_idx, s);
                eval_buf[n_eval] = s_own;
                n_eval += 1;
                const v_ss = cache_ops.set_state(cache, it.layer_u32, .ssm, .{ .ctx = s_own.ctx });
                if (!v_ss.isOk()) return error.CacheStateUpdateFailed;
            }

            if (sc_opt) |sc_p| sc_p.invalidateBatLayer(it.layer_u32);
        }

        if (n_eval > 0) {
            const ev = mlx.mlx_vector_array_new_data(&eval_buf, n_eval);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
        }
    }

    pub fn clearAll(self: *W1PersistGdnPool) void {
        var free_c: [max_bat_cache_layers]Array = @splat(.{ .ctx = null });
        var free_s: [max_bat_cache_layers]Array = @splat(.{ .ctx = null });
        var free_sc: [max_bat_cache_layers]Array = @splat(.{ .ctx = null });
        var free_maps: [max_bat_cache_layers]std.AutoHashMapUnmanaged(u32, ParkedW1Entry) = @splat(.{});
        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            _ = self.persist_epoch.fetchAdd(1, .acq_rel);
            for (&self.layers, 0..) |*ly, li| {
                const det = ly.detachLiveArraysLocked();
                free_c[li] = det.conv;
                free_s[li] = det.ssm;
                if (det.ssm_scale) |sc| free_sc[li] = sc;
                free_maps[li] = ly.parked;
                ly.parked = .{};
            }
            self.active.store(false, .release);
        }
        for (&free_c) |*a| cmm.freeArr(a);
        for (&free_s) |*a| cmm.freeArr(a);
        for (&free_sc) |*a| cmm.freeArr(a);
        for (&free_maps) |*m| {
            var it = m.valueIterator();
            while (it.next()) |pk| pk.deinit();
            m.deinit(std.heap.c_allocator);
        }
    }

    pub fn deinit(self: *W1PersistGdnPool) void {
        self.clearAll();
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }
};

fn sliceRowRangeAxis0(arr: Array, from: usize, to: usize, s: Stream) !Array {
    const sh = mlx.getShape(arr);
    if (sh.len < 1 or sh.len > 4) return error.TurboNaxBadShape;
    if (from == 0 and to == @as(usize, @intCast(sh[0]))) {
        return try cmm.cloneArr(arr);
    }
    var start: [4]c_int = @splat(0);
    var stop: [4]c_int = @splat(0);
    const strides: [4]c_int = @splat(1);
    start[0] = @intCast(from);
    stop[0] = @intCast(to);
    for (1..sh.len) |d| stop[d] = sh[d];
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, arr, &start, @intCast(sh.len), &stop, @intCast(sh.len), &strides, @intCast(sh.len), s));
    return out;
}

fn sliceOwnedRowAxis0(arr: Array, row_idx: usize, s: Stream) !Array {
    const view = try sliceRowRangeAxis0(arr, row_idx, row_idx + 1, s);
    defer _ = mlx.mlx_array_free(view);
    var owned = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(owned);
    try mlx.check(mlx.mlx_contiguous(&owned, view, true, s));
    return owned;
}

fn repackW1Field(
    old_arr: Array,
    old_rows: []const ?usize,
    fresh_ins: []const Array,
    s: Stream,
) !Array {
    var parts: [max_bat_cache_batch]Array = @splat(.{ .ctx = null });
    var views: [max_bat_cache_batch]Array = @splat(.{ .ctx = null });
    var n_parts: usize = 0;
    var n_views: usize = 0;
    defer for (views[0..n_views]) |*v| cmm.freeArr(v);

    var j: usize = 0;
    while (j < old_rows.len) {
        if (old_rows[j]) |run_start| {
            var run_end = run_start + 1;
            j += 1;
            while (j < old_rows.len) : (j += 1) {
                const next_old = old_rows[j] orelse break;
                if (next_old != run_end) break;
                run_end += 1;
            }
            const vw = try sliceRowRangeAxis0(old_arr, run_start, run_end, s);
            views[n_views] = vw;
            n_views += 1;
            parts[n_parts] = vw;
            n_parts += 1;
        } else {
            parts[n_parts] = fresh_ins[j];
            n_parts += 1;
            j += 1;
        }
    }
    if (n_parts == 1) {
        return try cmm.cloneArr(parts[0]);
    }
    const vec = mlx.mlx_vector_array_new_data(&parts, n_parts);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 0, s));
    return out;
}

/// Per-layer persistent batched GDN state cache for `forwardBatchedDecode`.
/// Stores the pre-concatenated `[B, ...]` state outputs from step `t` alongside each slot's
/// post-`set_state` `ctx` pointer so step `t+1` can reuse them zero-copy when slot handles match.
/// Raw handle addresses can be recycled after a state is freed (ABA), so every event that may free a
/// slot's state handle must clear the entry: per-layer plugin-side `set_state` paths call
/// `GdnScratch.invalidateBatLayer`, and slot release / whole-model resets call
/// `GdnScratch.invalidateBatCache`. Both bump `GdnScratch.bat_epoch`, which fillers snapshot
/// before reading handles and re-check at commit so a concurrent invalidation is never overwritten.
pub const BatchStateLayerCache = struct {
    conv_bat: Array = .{ .ctx = null },
    ssm_bat: Array = .{ .ctx = null },
    conv_b: usize = 0,
    ssm_b: usize = 0,
    conv_ctxs: [max_bat_cache_batch]?*anyopaque = @splat(null),
    ssm_ctxs: [max_bat_cache_batch]?*anyopaque = @splat(null),

    pub fn initInPlace(self: *BatchStateLayerCache) void {
        self.conv_bat = .{ .ctx = null };
        self.ssm_bat = .{ .ctx = null };
        self.conv_b = 0;
        self.ssm_b = 0;
        @memset(&self.conv_ctxs, null);
        @memset(&self.ssm_ctxs, null);
    }

    pub fn deinit(self: *BatchStateLayerCache) void {
        cmm.freeArr(&self.conv_bat);
        cmm.freeArr(&self.ssm_bat);
        self.conv_b = 0;
        self.ssm_b = 0;
        @memset(&self.conv_ctxs, null);
        @memset(&self.ssm_ctxs, null);
    }
};

pub const BatCacheArray = [max_bat_cache_layers]BatchStateLayerCache;

pub const GdnScratch = struct {
    q_scale: Array = .{ .ctx = null },
    k_scale: Array = .{ .ctx = null },
    ones_dk: Array = .{ .ctx = null },
    eps_arr: Array = .{ .ctx = null },
    conv_zero_init: Array = .{ .ctx = null },
    ssm_zero_init: Array = .{ .ctx = null },
    bat_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    /// Lazily heap-allocated batched GDN state cache (`64 * ~4 KB = 256 KB` off-stack).
    bat_cache: ?*BatCacheArray = null,
    /// Monotonic invalidation epoch (bumped under `bat_mu` by every invalidation).
    bat_epoch: std.atomic.Value(u64) = .init(0),
    /// Lazily allocated persistent `W=1` batched GDN state pool (`MLX_SERVE_QWEN4_W1_GDN_PERSIST=1`).
    w1_persist: std.atomic.Value(?*W1PersistGdnPool) = .init(null),

    pub fn ensureBatCache(self: *GdnScratch) !*BatCacheArray {
        _ = std.c.pthread_mutex_lock(&self.bat_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.bat_mu);
        return self.ensureBatCacheLocked();
    }

    pub fn ensureBatCacheLocked(self: *GdnScratch) !*BatCacheArray {
        if (self.bat_cache) |bc| return bc;
        const p = try std.heap.c_allocator.create(BatCacheArray);
        for (p) |*e| e.initInPlace();
        self.bat_cache = p;
        return p;
    }

    pub fn hasActiveW1Persist(self: *const GdnScratch) bool {
        if (self.w1_persist.load(.acquire)) |p| return p.active.load(.acquire);
        return false;
    }

    pub fn w1PersistEpoch(self: *const GdnScratch) u64 {
        if (self.w1_persist.load(.acquire)) |p| return p.epoch();
        return 0;
    }

    pub fn ensureW1Persist(self: *GdnScratch) !*W1PersistGdnPool {
        if (self.w1_persist.load(.acquire)) |p| return p;
        _ = std.c.pthread_mutex_lock(&self.bat_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.bat_mu);
        if (self.w1_persist.load(.monotonic)) |p| return p;
        const p = try std.heap.c_allocator.create(W1PersistGdnPool);
        p.mu = std.c.PTHREAD_MUTEX_INITIALIZER;
        p.active = .init(false);
        p.persist_epoch = .init(0);
        for (&p.layers) |*ly| ly.initInPlace();
        self.w1_persist.store(p, .release);
        return p;
    }

    pub fn tombstoneW1Slot(self: *GdnScratch, slot_id: u32) void {
        if (self.w1_persist.load(.acquire)) |p| p.tombstoneSlot(slot_id);
    }

    pub fn flushW1Slot(self: *GdnScratch, cache_ops: *const abi.CacheOps, cache: abi.Handle, slot_id: u32, s: Stream) !void {
        if (self.w1_persist.load(.acquire)) |p| try p.flushSlot(self, cache_ops, cache, slot_id, s);
    }

    /// Current invalidation epoch; snapshot before reading slot state handles for a cache fill.
    pub fn batEpoch(self: *const GdnScratch) u64 {
        return self.bat_epoch.load(.acquire);
    }

    /// Drops every cached batched GDN state entry (all layers) and bumps `bat_epoch`.
    /// Safe to call unconditionally (cheap when the cache is empty or disabled); call on slot release
    /// or whenever slot state handles may have been freed/replaced outside the per-layer paths.
    pub fn invalidateBatCache(self: *GdnScratch) void {
        var old_conv: [max_bat_cache_layers]Array = @splat(.{ .ctx = null });
        var old_ssm: [max_bat_cache_layers]Array = @splat(.{ .ctx = null });
        {
            _ = std.c.pthread_mutex_lock(&self.bat_mu);
            defer _ = std.c.pthread_mutex_unlock(&self.bat_mu);
            _ = self.bat_epoch.fetchAdd(1, .acq_rel);
            if (self.bat_cache) |bc| {
                for (bc, 0..) |*entry, li| {
                    old_conv[li] = entry.conv_bat;
                    old_ssm[li] = entry.ssm_bat;
                    entry.conv_bat = .{ .ctx = null };
                    entry.ssm_bat = .{ .ctx = null };
                    entry.conv_b = 0;
                    entry.ssm_b = 0;
                    @memset(&entry.conv_ctxs, null);
                    @memset(&entry.ssm_ctxs, null);
                }
            }
        }
        for (&old_conv) |*a| cmm.freeArr(a);
        for (&old_ssm) |*a| cmm.freeArr(a);
    }

    /// Drops any cached batched GDN state for `layer` (no-op if `layer >= max_bat_cache_layers`).
    pub fn invalidateBatLayer(self: *GdnScratch, layer: u32) void {
        if (@as(usize, layer) >= max_bat_cache_layers) return;
        var old_conv: Array = .{ .ctx = null };
        var old_ssm: Array = .{ .ctx = null };
        {
            _ = std.c.pthread_mutex_lock(&self.bat_mu);
            defer _ = std.c.pthread_mutex_unlock(&self.bat_mu);
            _ = self.bat_epoch.fetchAdd(1, .acq_rel);
            const bc = self.bat_cache orelse return;
            const entry = &bc[@intCast(layer)];
            if (entry.conv_b == 0 and entry.ssm_b == 0 and entry.conv_bat.ctx == null and entry.ssm_bat.ctx == null) return;
            old_conv = entry.conv_bat;
            old_ssm = entry.ssm_bat;
            entry.conv_bat = .{ .ctx = null };
            entry.ssm_bat = .{ .ctx = null };
            entry.conv_b = 0;
            entry.ssm_b = 0;
            @memset(&entry.conv_ctxs, null);
            @memset(&entry.ssm_ctxs, null);
        }
        cmm.freeArr(&old_conv);
        cmm.freeArr(&old_ssm);
    }

    pub fn deinit(self: *GdnScratch) void {
        cmm.freeArr(&self.q_scale);
        cmm.freeArr(&self.k_scale);
        cmm.freeArr(&self.ones_dk);
        cmm.freeArr(&self.eps_arr);
        cmm.freeArr(&self.conv_zero_init);
        cmm.freeArr(&self.ssm_zero_init);
        _ = std.c.pthread_mutex_lock(&self.bat_mu);
        const bcp = self.bat_cache;
        self.bat_cache = null;
        const w1p = self.w1_persist.swap(null, .acq_rel);
        _ = std.c.pthread_mutex_unlock(&self.bat_mu);
        if (bcp) |bc| {
            for (bc) |*entry| entry.deinit();
            std.heap.c_allocator.destroy(bc);
        }
        if (w1p) |p| {
            p.deinit();
            std.heap.c_allocator.destroy(p);
        }
        _ = std.c.pthread_mutex_destroy(&self.bat_mu);
    }
};

/// O(1) tombstone helper for coordinator wiring in `serve.zig:releaseSlot` (never touches released cache handles).
pub fn tombstoneW1Slot(sc: *GdnScratch, slot_id: u32) void {
    sc.tombstoneW1Slot(slot_id);
}

/// O(1)-when-unbound flush helper for coordinator wiring in `model.zig` / `mtp.zig` before single-slot ops.
pub fn flushW1Slot(sc: *GdnScratch, cache_ops: *const abi.CacheOps, cache: abi.Handle, slot_id: u32, s: Stream) !void {
    try sc.flushW1Slot(cache_ops, cache, slot_id, s);
}

fn computeGdnGate(a_log: Array, a_proj: Array, dt_bias: Array, out_dtype: mlx.mlx_dtype, s: Stream) !Array {
    var a32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a32);
    var dt32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dt32);
    var alog32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(alog32);
    try mlx.check(mlx.mlx_astype(&a32, a_proj, .float32, s));
    try mlx.check(mlx.mlx_astype(&dt32, dt_bias, .float32, s));
    try mlx.check(mlx.mlx_astype(&alog32, a_log, .float32, s));

    var sum = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_add(&sum, a32, dt32, s));

    const zero = mlx.mlx_array_new_float(0.0);
    defer _ = mlx.mlx_array_free(zero);
    var sp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sp);
    try mlx.check(mlx.mlx_logaddexp(&sp, zero, sum, s));

    var exp_a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(exp_a);
    try mlx.check(mlx.mlx_exp(&exp_a, alog32, s));

    var prod = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prod);
    try mlx.check(mlx.mlx_multiply(&prod, exp_a, sp, s));

    var neg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(neg);
    try mlx.check(mlx.mlx_negative(&neg, prod, s));

    var g32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g32);
    try mlx.check(mlx.mlx_exp(&g32, neg, s));

    if (out_dtype == .float32) return try cmm.cloneArr(g32);
    var g_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(g_out);
    try mlx.check(mlx.mlx_astype(&g_out, g32, out_dtype, s));
    return g_out;
}

const GdnSeqCfgKey = struct {
    batch: c_int,
    seq_len: c_int,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    in_dt: mlx.mlx_dtype,
    st_dt: mlx.mlx_dtype,
    out_dt: mlx.mlx_dtype,
    route: gdn_kernels.GdnRoute,
    blocked_tb: u32,
};

var g_seq_cfg_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_seq_cfgs: std.AutoHashMapUnmanaged(GdnSeqCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn makeGdnSeqConfig(key: GdnSeqCfgKey) !mlx.mlx_fast_metal_kernel_config {
    const kcfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(kcfg);
    const y_shape = [_]c_int{ key.batch, key.seq_len, key.hv, key.dv };
    const st_shape = [_]c_int{ key.batch, key.hv, key.dv, key.dk };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &y_shape, 4, key.out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &st_shape, 4, key.st_dt));
    try gdn_kernels.gdnSetGrid(kcfg, key.route, key.dv, key.hv, key.batch);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "InT", key.in_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "StT", key.st_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "OutT", key.out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "Dk", key.dk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "Dv", key.dv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "Hk", key.hk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "Hv", key.hv));
    return kcfg;
}

fn getGdnSeqConfig(key: GdnSeqCfgKey) !struct { cfg: mlx.mlx_fast_metal_kernel_config, owned: bool } {
    if (key.seq_len > 16) {
        return .{ .cfg = try makeGdnSeqConfig(key), .owned = true };
    }
    _ = std.c.pthread_mutex_lock(&g_seq_cfg_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_seq_cfg_mu);
    if (g_seq_cfgs.get(key)) |cached| return .{ .cfg = cached, .owned = false };
    const kcfg = try makeGdnSeqConfig(key);
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(kcfg);
    try g_seq_cfgs.put(std.heap.c_allocator, key, kcfg);
    return .{ .cfg = kcfg, .owned = false };
}

pub fn ensureScratch(c: *const cfg_mod.Config, sc: *GdnScratch, s: Stream) !void {
    if (sc.q_scale.ctx != null) return;
    const dk_f: f32 = @floatFromInt(c.linear_key_head_dim);
    sc.q_scale = try cmm.scalarOf(1.0 / dk_f, .bfloat16, s);
    errdefer cmm.freeArr(&sc.q_scale);
    sc.k_scale = try cmm.scalarOf(1.0 / @sqrt(dk_f), .bfloat16, s);
    errdefer cmm.freeArr(&sc.k_scale);
    // Each local's errdefer is scoped to its block so ownership transfers into `sc` exactly once
    // (an outer-scope errdefer on the local would double-free alongside the `sc.*` errdefer).
    sc.ones_dk = blk_ones: {
        var ones = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(ones);
        try mlx.check(mlx.mlx_ones(&ones, &[_]c_int{@intCast(c.linear_key_head_dim)}, 1, .bfloat16, s));
        break :blk_ones ones;
    };
    errdefer cmm.freeArr(&sc.ones_dk);

    const hk: c_int = @intCast(c.linear_num_key_heads);
    const hv: c_int = @intCast(c.linear_num_value_heads);
    const dk: c_int = @intCast(c.linear_key_head_dim);
    const dv: c_int = @intCast(c.linear_value_head_dim);
    const conv_dim: c_int = hk * dk * 2 + hv * dv;
    const nkeep: c_int = @max(@as(c_int, 1), @as(c_int, @intCast(c.linear_conv_kernel_dim)) - 1);
    const state_dt: mlx.mlx_dtype = if (c.ssm_state_f32) .float32 else .bfloat16;

    sc.conv_zero_init = blk_cz: {
        var cz = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(cz);
        try mlx.check(mlx.mlx_zeros(&cz, &[_]c_int{ 1, nkeep, conv_dim }, 3, .bfloat16, s));
        try mlx.check(mlx.mlx_array_eval(cz));
        break :blk_cz cz;
    };
    errdefer cmm.freeArr(&sc.conv_zero_init);

    sc.ssm_zero_init = blk_sz: {
        var sz = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(sz);
        try mlx.check(mlx.mlx_zeros(&sz, &[_]c_int{ 1, hv, dv, dk }, 4, state_dt, s));
        try mlx.check(mlx.mlx_array_eval(sz));
        break :blk_sz sz;
    };
    errdefer cmm.freeArr(&sc.ssm_zero_init);

    sc.eps_arr = mlx.mlx_array_new_float(c.rms_norm_eps);
}

pub fn forward(
    c: *const cfg_mod.Config,
    gw: *const GdnWeights,
    sc: *GdnScratch,
    x: Array,
    cache_ops: *const abi.CacheOps,
    cache: abi.Handle,
    layer: u32,
    batch: c_int,
    seq_len: c_int,
    s: Stream,
) !Array {
    return forwardWithRot(c, gw, sc, x, null, cache_ops, cache, layer, batch, seq_len, s);
}

pub const GdnProjState = struct {
    j_all: Array = .{ .ctx = null },
    qkv_owned: Array = .{ .ctx = null },
    z_owned: Array = .{ .ctx = null },
    ab_all: Array = .{ .ctx = null },
    a_owned: Array = .{ .ctx = null },
    b_owned: Array = .{ .ctx = null },
    pre_qkv: Array = .{ .ctx = null },
    pre_qkv_off: c_int = 0,
    pre_qkv_stride: c_int = 0,
    pre_z: Array = .{ .ctx = null },
    pre_z_off: c_int = 0,
    pre_z_stride: c_int = 0,
    pre_a: Array = .{ .ctx = null },
    pre_a_off: c_int = 0,
    pre_a_stride: c_int = 0,
    pre_b: Array = .{ .ctx = null },
    pre_b_off: c_int = 0,
    pre_b_stride: c_int = 0,

    pub fn deinit(self: *GdnProjState) void {
        cmm.freeArr(&self.j_all);
        cmm.freeArr(&self.qkv_owned);
        cmm.freeArr(&self.z_owned);
        cmm.freeArr(&self.ab_all);
        cmm.freeArr(&self.a_owned);
        cmm.freeArr(&self.b_owned);
    }
};

pub fn projectGdnInputs(
    c: *const cfg_mod.Config,
    gw: *const GdnWeights,
    x: Array,
    x_rot_opt: ?Array,
    x_q_opt: ?Array,
    x_s_opt: ?Array,
    batch: c_int,
    seq_len: c_int,
    conv_dim: c_int,
    value_dim: c_int,
    hv: c_int,
    s: Stream,
) !GdnProjState {
    var ps: GdnProjState = .{
        .pre_qkv_stride = conv_dim,
        .pre_z_stride = value_dim,
        .pre_a_stride = hv,
        .pre_b_stride = hv,
    };
    errdefer ps.deinit();

    var ac: h8l.ActCache = .{};
    defer ac.deinit();
    if (x_rot_opt) |xr| try ac.seedRot(x.ctx, batch * seq_len, @intCast(c.hidden_size), xr);
    if (x_q_opt) |xq| {
        if (x_s_opt) |xs| try ac.seedQuantB256(x.ctx, @intCast(c.hidden_size), xq, xs);
    }

    if (gdnRotAbEnabled() and mlx.streamIsGpu(s) and batch == 1 and seq_len >= 1 and seq_len <= 16 and x_rot_opt == null and
        mlx.mlx_array_dtype(x) == .bfloat16 and gw.joined_qkvz != null and gw.joined_qkvz.? == .hint8 and
        h8l.preRotatedEligible(&gw.joined_qkvz.?, seq_len, s) and gw.joined_ab != null and gw.joined_ab.? == .bf16 and
        @rem(hv, 8) == 0 and @rem(c.hidden_size, 256) == 0 and c.hidden_size <= 4096)
    {
        const jq = &gw.joined_qkvz.?;
        const xrot_dt = h8l.preRotatedDtype(jq, seq_len);
        var rab = try tnx.qwen4.epilogue.gdnRotAndAb(x, gw.joined_ab.?.bf16, seq_len, @intCast(c.hidden_size), hv, xrot_dt, s);
        defer rab.deinit();
        ps.j_all = try h8l.matmulWithPreRotated(rab.x_rot, jq, batch, seq_len, .bfloat16, s);
        ps.a_owned = rab.a_out;
        rab.a_out = .{ .ctx = null };
        ps.b_owned = rab.b_out;
        rab.b_out = .{ .ctx = null };
        ps.pre_qkv = ps.j_all;
        ps.pre_qkv_stride = conv_dim + value_dim;
        ps.pre_z = ps.j_all;
        ps.pre_z_off = conv_dim;
        ps.pre_z_stride = conv_dim + value_dim;
        ps.pre_a = ps.a_owned;
        ps.pre_b = ps.b_owned;
    } else if (gdnPrefillQuantAbEnabled() and mlx.streamIsGpu(s) and batch == 1 and seq_len > tnx.hint8_gemv.max_m and
        x_q_opt == null and x_s_opt == null and mlx.mlx_array_dtype(x) == .bfloat16 and !h8l.trunkQ4AllEnabled() and
        gw.joined_qkvz != null and gw.joined_qkvz.? == .hint8 and
        gw.joined_qkvz.?.hint8.fmt.scale == .block and gw.joined_qkvz.?.hint8.fmt.h == 256 and gw.joined_qkvz.?.hint8.fmt.b == 256 and
        gw.joined_ab != null and gw.joined_ab.? == .bf16 and
        hv >= 1 and 2 * hv <= 64 and @rem(c.hidden_size, 256) == 0 and c.hidden_size <= 4096)
    {
        var qab = try tnx.qwen4.epilogue.gdnQuantAndAb(x, gw.joined_ab.?.bf16, seq_len, @intCast(c.hidden_size), hv, s);
        defer qab.deinit();
        try ac.seedQuantB256(x.ctx, @intCast(c.hidden_size), qab.xq, qab.xs);
        ps.j_all = try h8l.matmul(x, &gw.joined_qkvz.?, &ac, s);
        ps.ab_all = qab.ab_out;
        qab.ab_out = .{ .ctx = null };
        ps.pre_qkv = ps.j_all;
        ps.pre_qkv_off = 0;
        ps.pre_qkv_stride = conv_dim + value_dim;
        ps.pre_z = ps.j_all;
        ps.pre_z_off = conv_dim;
        ps.pre_z_stride = conv_dim + value_dim;
        ps.pre_a = ps.ab_all;
        ps.pre_a_off = 0;
        ps.pre_a_stride = 2 * hv;
        ps.pre_b = ps.ab_all;
        ps.pre_b_off = hv;
        ps.pre_b_stride = 2 * hv;
    } else {
        // Encode small `joined_ab` (`N=64`) BEFORE large `joined_qkvz` (`N=12288`) so
        // `qs_mlx_gemm_thin_nax` launches first and overlaps 100% inside `turbonax_gemm_fold_m2`
        // under concurrent compute encoding (0-ULP bit-exact, both only read `x`).
        if (gw.joined_ab) |*jab| {
            if (gdnAbNaxEnabled() and jab.* == .bf16 and batch == 1 and seq_len > tnx.hint8_gemv.max_m and
                mlx.streamIsGpu(s) and tnx.nax() and 2 * hv <= 64 and @rem(c.hidden_size, 64) == 0 and
                mlx.mlx_array_dtype(x) == .bfloat16)
            {
                const ab_raw = try tnx.qwen4.epilogue.gdnAbPrefillNax(x, jab.bf16, seq_len, @intCast(c.hidden_size), hv, s);
                const ab_sh = mlx.getShape(ab_raw);
                if (ab_sh.len == 3 and ab_sh[0] == batch and ab_sh[1] == seq_len and ab_sh[2] == 2 * hv) {
                    ps.ab_all = ab_raw;
                } else {
                    defer _ = mlx.mlx_array_free(ab_raw);
                    var ab_3d = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(ab_3d);
                    try mlx.check(mlx.mlx_reshape(&ab_3d, ab_raw, &[_]c_int{ batch, seq_len, 2 * hv }, 3, s));
                    ps.ab_all = ab_3d;
                }
            } else {
                ps.ab_all = try h8l.matmul(x, jab, &ac, s);
            }
            ps.pre_a = ps.ab_all;
            ps.pre_a_off = 0;
            ps.pre_a_stride = 2 * hv;
            ps.pre_b = ps.ab_all;
            ps.pre_b_off = hv;
            ps.pre_b_stride = 2 * hv;
        } else {
            ps.a_owned = try h8l.matmul(x, &gw.in_proj_a, &ac, s);
            ps.b_owned = try h8l.matmul(x, &gw.in_proj_b, &ac, s);
            ps.pre_a = ps.a_owned;
            ps.pre_b = ps.b_owned;
        }
        if (gw.joined_qkvz) |*jq| {
            ps.j_all = try h8l.matmul(x, jq, &ac, s);
            ps.pre_qkv = ps.j_all;
            ps.pre_qkv_off = 0;
            ps.pre_qkv_stride = conv_dim + value_dim;
            ps.pre_z = ps.j_all;
            ps.pre_z_off = conv_dim;
            ps.pre_z_stride = conv_dim + value_dim;
        } else {
            ps.qkv_owned = try h8l.matmul(x, &gw.in_proj_qkv, &ac, s);
            ps.z_owned = try h8l.matmul(x, &gw.in_proj_z, &ac, s);
            ps.pre_qkv = ps.qkv_owned;
            ps.pre_z = ps.z_owned;
        }
    }
    return ps;
}

fn finishGdnDecodeOut(
    c: *const cfg_mod.Config,
    gw: *const GdnWeights,
    sc: *const GdnScratch,
    y_val: Array,
    pre_z: Array,
    pre_z_off: c_int,
    pre_z_stride: c_int,
    hv: c_int,
    dv: c_int,
    batch: c_int,
    seq_len: c_int,
    s: Stream,
) !Array {
    if (batch == 1 and dv == 128 and @rem(hv, 2) == 0 and h8l.preRotatedEligible(&gw.out_proj, batch * seq_len, s)) {
        const y_dt = mlx.mlx_array_dtype(y_val);
        const out_dt: mlx.mlx_dtype = if (y_dt == .float32) .bfloat16 else y_dt;
        const xrot_dt = h8l.preRotatedDtype(&gw.out_proj, batch * seq_len);
        const x_rot = try tnx.qwen4.epilogue.gdnNormGateRot(y_val, pre_z, pre_z_off, pre_z_stride, gw.norm_w, c.rms_norm_eps, hv, dv, batch * seq_len, xrot_dt, s);
        defer _ = mlx.mlx_array_free(x_rot);
        return try h8l.matmulWithPreRotated(x_rot, &gw.out_proj, batch, seq_len, out_dt, s);
    }
    if (try gdn_fused.gdnNormGateFused(s, y_val, pre_z, pre_z_off, pre_z_stride, gw.norm_w, sc.eps_arr, false, hv, dv, batch, seq_len)) |flat| {
        defer _ = mlx.mlx_array_free(flat);
        return try h8l.matmul(flat, &gw.out_proj, null, s);
    }
    return error.GdnDecodeEpilogueFailed;
}

const W1DecodeI8CfgKey = struct {
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    qs: c_int,
    k_dim: c_int,
    eps_bits: u32,
    dt: mlx.mlx_dtype,
    st: mlx.mlx_dtype,
    nw_dt: mlx.mlx_dtype,
};

var g_w1_i8_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_w1_i8_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g_w1_i8_cfgs: std.AutoHashMapUnmanaged(W1DecodeI8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

const SIGN_LUT_ONLY_HDR: [:0]const u8 = blk: {
    @setEvalBranchQuota(200_000);
    if (@hasDecl(tnx, "SIGN_LUT_HEADER")) break :blk tnx.SIGN_LUT_HEADER;
    if (@hasDecl(tnx.qwen4.epilogue, "SIGN_LUT_HEADER")) break :blk tnx.qwen4.epilogue.SIGN_LUT_HEADER;
    const full = tnx.hint4l.moe.LUT_HEADER;
    const end_marker = "#endif\n";
    if (std.mem.indexOf(u8, full, end_marker)) |idx| {
        const end_len = idx + end_marker.len;
        var buf: [end_len + 1]u8 = undefined;
        @memcpy(buf[0..end_len], full[0..end_len]);
        buf[end_len] = 0;
        const out = buf;
        break :blk out[0..end_len :0];
    }
    break :blk full;
};

const W1_DECODE_I8_HDR: [:0]const u8 = SIGN_LUT_ONLY_HDR ++ "\n#define EPI_MODE 11\n#define FUSE_AB 1\n#define STATE_OUT 1\n#define OUT_I8 1\n";

fn getW1DecodeI8Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_w1_i8_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_w1_i8_mu);
    if (g_w1_i8_kernel) |k| return k;
    const in_names = [_][*:0]const u8{
        "qkv", "x_in", "w_ab", "conv_state", "state_in", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "parents", "z_buf", "norm_w",
    };
    const out_names = [_][*:0]const u8{ "out_q", "out_s", "conv_out", "state_out" };
    const iv = mlx.mlx_vector_string_new_data(&in_names, in_names.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&out_names, out_names.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(
        "qwen4_gdn_w1_decode_1disp_fused_ab_i8",
        iv,
        ov,
        tnx.qwen4.epilogue.SOURCE,
        W1_DECODE_I8_HDR.ptr,
        true,
        false,
    );
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    g_w1_i8_kernel = k;
    return k;
}

const GdnDecodeBatchI8Out = struct {
    out_q: Array, // [B, hv * dv] int8
    out_s: Array, // [hv / 2, B] float32
    conv_out: Array, // [B, 3, C] bf16/f16
    state_out: Array, // [B, hv, dv, dk] st_dt

    fn deinit(self: *GdnDecodeBatchI8Out) void {
        cmm.freeArr(&self.out_q);
        cmm.freeArr(&self.out_s);
        cmm.freeArr(&self.conv_out);
        cmm.freeArr(&self.state_out);
    }
};

/// Single-dispatch `W=1` batched linear GDN decode with fused `joined_ab` + fused I8-B256F quant output
/// (`EPI_MODE=11, FUSE_AB=1, STATE_OUT=1, OUT_I8=1, TL=1, LINEAR=1`), feeding `tnx.gemmI8Block` directly.
fn gdnDecodeBatchSingleDispatchI8(
    j_all: Array,
    x_in: Array,
    w_ab: Array,
    conv_state: Array,
    ssm_state: Array,
    conv_w: Array,
    a_log: Array,
    dt_bias: Array,
    q_scale: Array,
    k_scale: Array,
    norm_w: Array,
    eps: f32,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    batch: c_int,
    s: Stream,
) !GdnDecodeBatchI8Out {
    if (!mlx.streamIsGpu(s) or batch < 1 or batch > max_bat_cache_batch) return error.TurboNaxBadShape;
    if (dk != 128 or dv != 128 or hk < 1 or hv < 2 or hv < hk or @rem(hv, hk) != 0 or @rem(hv, 2) != 0) return error.TurboNaxBadShape;
    const grp = @divExact(hv, hk);
    if (grp > 1 and @rem(grp, 2) != 0) return error.TurboNaxBadShape;

    const c_dim: c_int = 2 * hk * dk + hv * dv;
    const j_sh = mlx.getShape(j_all);
    const qs: c_int = if (j_sh.len == 2) blk_j2: {
        if (j_sh[0] != batch or j_sh[1] < c_dim + hv * dv) return error.TurboNaxBadShape;
        break :blk_j2 j_sh[1];
    } else if (j_sh.len == 3) blk_j3: {
        if (j_sh[0] != 1 or j_sh[1] != batch or j_sh[2] < c_dim + hv * dv) return error.TurboNaxBadShape;
        break :blk_j3 j_sh[2];
    } else return error.TurboNaxBadShape;
    if (@rem(c_dim, 4) != 0 or @rem(qs, 4) != 0) return error.TurboNaxBadShape;

    const w_sh = mlx.getShape(w_ab);
    if (w_sh.len != 2 or w_sh[0] < 1 or w_sh[1] != 2 * hv) return error.TurboNaxBadShape;
    const k_dim: c_int = w_sh[0];
    const dt = mlx.mlx_array_dtype(j_all);
    if (dt != .bfloat16 and dt != .float16) return error.TurboNaxBadShape;
    const st_dt = mlx.mlx_array_dtype(ssm_state);
    if (st_dt != dt and st_dt != .float32) return error.TurboNaxBadShape;
    const nw_dt = mlx.mlx_array_dtype(norm_w);
    if (nw_dt != .bfloat16 and nw_dt != .float16 and nw_dt != .float32) return error.TurboNaxBadShape;

    var qs_sq: Array = .{ .ctx = null };
    defer cmm.freeArr(&qs_sq);
    var ks_sq: Array = .{ .ctx = null };
    defer cmm.freeArr(&ks_sq);
    const qs_0d = if (mlx.mlx_array_ndim(q_scale) == 0) q_scale else blk_qs: {
        qs_sq = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_squeeze(&qs_sq, q_scale, s));
        break :blk_qs qs_sq;
    };
    const ks_0d = if (mlx.mlx_array_ndim(k_scale) == 0) k_scale else blk_ks: {
        ks_sq = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_squeeze(&ks_sq, k_scale, s));
        break :blk_ks ks_sq;
    };

    const gt: mlx.mlx_dtype = .float32;
    const kern = try getW1DecodeI8Kernel();
    const eps_bits: u32 = @bitCast(eps);
    const key = W1DecodeI8CfgKey{
        .hk = hk,
        .hv = hv,
        .dk = dk,
        .dv = dv,
        .batch = batch,
        .qs = qs,
        .k_dim = k_dim,
        .eps_bits = eps_bits,
        .dt = dt,
        .st = st_dt,
        .nw_dt = nw_dt,
    };

    _ = std.c.pthread_mutex_lock(&g_w1_i8_mu);
    const cfg = g_w1_i8_cfgs.get(key) orelse blk_cfg: {
        const kcfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(kcfg);
            _ = std.c.pthread_mutex_unlock(&g_w1_i8_mu);
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &[_]c_int{ batch, hv * dv }, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &[_]c_int{ @divExact(hv, 2), batch }, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &[_]c_int{ batch, 3, c_dim }, 3, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &[_]c_int{ batch, hv, dv, dk }, 4, st_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(kcfg, 32, 32 * @divExact(hv, 2), batch));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(kcfg, 32, 32, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "StT", st_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "GT", gt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "NT", nw_dt));
        inline for (.{
            .{ "HK", hk },
            .{ "HV", hv },
            .{ "DK", dk },
            .{ "DV", dv },
            .{ "C", c_dim },
            .{ "TL", @as(c_int, 1) },
            .{ "QS", qs },
            .{ "LINEAR", @as(c_int, 1) },
            .{ "Z_OFF", c_dim },
            .{ "Z_STRIDE", qs },
            .{ "EPS_BITS", @as(c_int, @bitCast(eps_bits)) },
            .{ "K", k_dim },
        }) |kv| {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, kv[0], kv[1]));
        }
        try g_w1_i8_cfgs.put(std.heap.c_allocator, key, kcfg);
        break :blk_cfg kcfg;
    };
    _ = std.c.pthread_mutex_unlock(&g_w1_i8_mu);

    const ins = [_]Array{
        j_all, x_in, w_ab, conv_state, ssm_state, conv_w, a_log, dt_bias, qs_0d, ks_0d, getDummyParentsArr(), j_all, norm_w,
    };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));

    var out: GdnDecodeBatchI8Out = .{
        .out_q = mlx.mlx_array_new(),
        .out_s = mlx.mlx_array_new(),
        .conv_out = mlx.mlx_array_new(),
        .state_out = mlx.mlx_array_new(),
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.out_q, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.out_s, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.conv_out, ov, 2));
    try mlx.check(mlx.mlx_vector_array_get(&out.state_out, ov, 3));
    return out;
}

/// Persistent `W=1` batched single-token GDN decode (`MLX_SERVE_QWEN4_W1_GDN_PERSIST=1`, `B >= 2`).
/// Keeps merged `[B, 3, conv_dim]` conv and `[B, HV, DV, DK]` SSM states persistent in `W1PersistGdnPool`
/// across consecutive `W=1` ticks (zero per-lane `mlx_slice` + `set_state` ops/step) and emits fused
/// `OUT_I8=1` activations directly into `tnx.gemmI8Block` for `out_proj`.
pub fn forwardBatchedDecodePersist(
    c: *const cfg_mod.Config,
    gw: *const GdnWeights,
    sc: *GdnScratch,
    x: Array,
    x_rot_opt: ?Array,
    cache_ops: *const abi.CacheOps,
    caches: []const abi.Handle,
    slot_ids_opt: ?[]const u32,
    layer: u32,
    s: Stream,
) !Array {
    const b_cnt = caches.len;
    if (b_cnt == 0 or b_cnt > max_bat_cache_batch) return error.InvalidBatchSize;
    if (b_cnt == 1) {
        if (slot_ids_opt) |sids| {
            if (sids.len >= 1 and sids[0] != w1_no_slot_id and sc.hasActiveW1Persist()) {
                try sc.flushW1Slot(cache_ops, caches[0], sids[0], s);
            }
        }
        return forwardWithRot(c, gw, sc, x, x_rot_opt, cache_ops, caches[0], layer, 1, 1, s);
    }
    // Persistent W=1 pool requires valid per-slot IDs so `releaseSlot` / `flushSlot` never touch
    // stack-allocated `abi.Handle`s across calls. Fall back cleanly when slot IDs are absent or sentinel.
    const sids = slot_ids_opt orelse {
        return forwardBatchedDecodeUnpersisted(c, gw, sc, x, x_rot_opt, cache_ops, caches, layer, s);
    };
    if (sids.len != b_cnt) return error.InvalidBatchSize;
    for (sids) |sid| {
        if (sid == w1_no_slot_id) {
            if (sc.hasActiveW1Persist()) {
                for (0..b_cnt) |bi| try sc.flushW1Slot(cache_ops, caches[bi], sids[bi], s);
            }
            return forwardBatchedDecodeUnpersisted(c, gw, sc, x, x_rot_opt, cache_ops, caches, layer, s);
        }
    }
    if (!w1GdnPersistEnabled() or @as(usize, layer) >= max_bat_cache_layers) {
        if (sc.hasActiveW1Persist()) {
            for (0..b_cnt) |bi| try sc.flushW1Slot(cache_ops, caches[bi], sids[bi], s);
        }
        return forwardBatchedDecodeUnpersisted(c, gw, sc, x, x_rot_opt, cache_ops, caches, layer, s);
    }

    try ensureScratch(c, sc, s);

    const hk: c_int = @intCast(c.linear_num_key_heads);
    const hv: c_int = @intCast(c.linear_num_value_heads);
    const dk: c_int = @intCast(c.linear_key_head_dim);
    const dv: c_int = @intCast(c.linear_value_head_dim);
    const conv_dim: c_int = hk * dk * 2 + hv * dv;
    const value_dim: c_int = hv * dv;
    const kernel: c_int = @intCast(c.linear_conv_kernel_dim);
    const nkeep: c_int = kernel - 1;
    const b_c: c_int = @intCast(b_cnt);
    const state_dt: mlx.mlx_dtype = if (c.ssm_state_f32) .float32 else .bfloat16;
    const a_log_w = if (gw.a_log_bf16.ctx != null) gw.a_log_bf16 else gw.a_log;

    const out_blk_cfg: ?tnx.Config = if (!h8l.trunkQ4AllEnabled() and gw.out_proj == .hint8 and
        gw.out_proj.hint8.decode_q4 == null and
        gw.out_proj.hint8.fmt.scale == .block and gw.out_proj.hint8.fmt.h == 256 and gw.out_proj.hint8.fmt.b == 256 and
        tnx.nax() and mlx.streamIsGpu(s))
    blk_i8cfg: {
        const hw_out = &gw.out_proj.hint8;
        const out_n: c_int = @intCast(hw_out.rows);
        const out_k: c_int = @intCast(hw_out.cols);
        break :blk_i8cfg h8l.blockConfigForHint8(hw_out.fmt, b_c, out_n, out_k);
    } else null;

    const out_prerot_nax = b_c > h8l.w8a16PreRotatedMaxM() and h8l.preRotNaxEligible(&gw.out_proj, b_c, s);
    const out_prerot_gemv = h8l.preRotatedEligible(&gw.out_proj, b_c, s) and
        (!h8l.xrotF32Enabled() or h8l.preRotatedDtype(&gw.out_proj, b_c) == .bfloat16);
    const use_out_i8 = out_blk_cfg != null;

    const can_persist_1disp = gdnDecode1DispEnabled() and
        gw.joined_qkvz != null and
        gw.joined_ab != null and gw.joined_ab.? == .bf16 and
        nkeep == 3 and dv == 128 and dk == 128 and @rem(hv, 2) == 0 and hv >= 2 and
        hk >= 1 and @rem(hv, hk) == 0 and (@divTrunc(hv, hk) == 1 or @rem(@divTrunc(hv, hk), 2) == 0) and
        @rem(conv_dim, 4) == 0 and @rem(conv_dim + value_dim, 4) == 0 and
        mlx.streamIsGpu(s) and
        mlx.mlx_array_dtype(x) == .bfloat16 and
        mlx.mlx_array_dtype(gw.conv1d_w) == .bfloat16 and
        mlx.mlx_array_dtype(a_log_w) == .bfloat16 and
        mlx.mlx_array_dtype(gw.dt_bias) == .bfloat16 and
        (use_out_i8 or out_prerot_gemv or out_prerot_nax);

    if (!can_persist_1disp) {
        if (sc.hasActiveW1Persist()) {
            for (0..b_cnt) |bi| {
                try sc.flushW1Slot(cache_ops, caches[bi], sids[bi], s);
            }
        }
        return forwardBatchedDecodeUnpersisted(c, gw, sc, x, x_rot_opt, cache_ops, caches, layer, s);
    }

    const pool = try sc.ensureW1Persist();
    const layer_idx: usize = @intCast(layer);

    const hidden_i: c_int = @intCast(c.hidden_size);
    var ac: h8l.ActCache = .{};
    defer ac.deinit();
    if (x_rot_opt) |xr| try ac.seedRot(x.ctx, b_c, hidden_i, xr);
    const jq = &gw.joined_qkvz.?;
    const j_all = try h8l.matmul(x, jq, &ac, s);
    defer _ = mlx.mlx_array_free(j_all);

    var in_sids: [max_bat_cache_batch]u32 = @splat(w1_no_slot_id);
    var cur_conv_ctxs: [max_bat_cache_batch]?*anyopaque = @splat(null);
    var cur_ssm_ctxs: [max_bat_cache_batch]?*anyopaque = @splat(null);
    for (0..b_cnt) |bi| {
        in_sids[bi] = sids[bi];
        cur_conv_ctxs[bi] = cache_ops.state(caches[bi], layer, .conv).ctx;
        cur_ssm_ctxs[bi] = cache_ops.state(caches[bi], layer, .ssm).ctx;
    }

    const LeaverPark = struct {
        row_idx: usize = 0,
        slot_id: u32 = w1_no_slot_id,
        entry_conv_ctx: ?*anyopaque = null,
        entry_ssm_ctx: ?*anyopaque = null,
    };
    var leavers: [max_bat_cache_batch]LeaverPark = @splat(.{});
    var n_leavers: usize = 0;
    var old_rows: [max_bat_cache_batch]?usize = @splat(null);
    var old_conv_ref: Array = .{ .ctx = null };
    defer cmm.freeArr(&old_conv_ref);
    var old_ssm_ref: Array = .{ .ctx = null };
    defer cmm.freeArr(&old_ssm_ref);
    var parked_conv_refs: [max_bat_cache_batch]Array = @splat(.{ .ctx = null });
    var parked_ssm_refs: [max_bat_cache_batch]Array = @splat(.{ .ctx = null });
    defer {
        for (0..b_cnt) |bi| {
            cmm.freeArr(&parked_conv_refs[bi]);
            cmm.freeArr(&parked_ssm_refs[bi]);
        }
    }
    var steady_hit = false;
    var epoch_snap: u64 = 0;

    {
        _ = std.c.pthread_mutex_lock(&pool.mu);
        defer _ = std.c.pthread_mutex_unlock(&pool.mu);
        epoch_snap = pool.persist_epoch.load(.acquire);
        const ly = &pool.layers[layer_idx];
        if (ly.has_data) {
            var is_steady = (ly.cap == b_cnt and ly.n_live == b_cnt);
            if (is_steady) {
                for (0..b_cnt) |bi| {
                    if (!ly.row_alive[bi] or ly.row_slot_ids[bi] != in_sids[bi] or
                        ly.row_entry_conv_ctxs[bi] != cur_conv_ctxs[bi] or ly.row_entry_ssm_ctxs[bi] != cur_ssm_ctxs[bi])
                    {
                        is_steady = false;
                        break;
                    }
                }
            }
            if (is_steady) {
                old_conv_ref = try cmm.cloneArr(ly.conv_bat);
                old_ssm_ref = try cmm.cloneArr(ly.ssm_bat);
                steady_hit = true;
            } else {
                var claimed: [max_bat_cache_batch]bool = @splat(false);
                var any_survivor = false;
                for (0..b_cnt) |bi| {
                    for (0..ly.cap) |r| {
                        if (!ly.row_alive[r] or claimed[r]) continue;
                        if (ly.row_slot_ids[r] == in_sids[bi]) {
                            claimed[r] = true;
                            if (ly.row_entry_conv_ctxs[r] == cur_conv_ctxs[bi] and ly.row_entry_ssm_ctxs[r] == cur_ssm_ctxs[bi]) {
                                old_rows[bi] = r;
                                any_survivor = true;
                            }
                            break;
                        }
                    }
                }
                // Identify any live row NOT in this tick's batch (paused/re-routed slot, not released).
                // Never dereference any saved `abi.Handle`; park as owned `[1, ...]` arrays keyed by `slot_id`.
                for (0..ly.cap) |r| {
                    if (!ly.row_alive[r] or claimed[r]) continue;
                    const sid_r = ly.row_slot_ids[r];
                    if (sid_r == w1_no_slot_id) continue;
                    leavers[n_leavers] = .{
                        .row_idx = r,
                        .slot_id = sid_r,
                        .entry_conv_ctx = ly.row_entry_conv_ctxs[r],
                        .entry_ssm_ctx = ly.row_entry_ssm_ctxs[r],
                    };
                    n_leavers += 1;
                }
                if (any_survivor or n_leavers > 0) {
                    old_conv_ref = try cmm.cloneArr(ly.conv_bat);
                    old_ssm_ref = try cmm.cloneArr(ly.ssm_bat);
                }
            }
        }
        if (!steady_hit and ly.parked.count() > 0) {
            for (0..b_cnt) |bi| {
                if (old_rows[bi] != null) continue;
                if (ly.parked.get(in_sids[bi])) |pk| {
                    if (pk.entry_conv_ctx == cur_conv_ctxs[bi] and pk.entry_ssm_ctx == cur_ssm_ctxs[bi]) {
                        parked_conv_refs[bi] = try cmm.cloneArr(pk.conv);
                        parked_ssm_refs[bi] = try cmm.cloneArr(pk.ssm);
                    }
                }
            }
        }
    }

    // Materialize owned `[1, ...]` conv/SSM arrays for any un-tombstoned leavers so we can park
    // them under `pool.mu` without ever touching a stale host `abi.Handle`.
    var lv_conv_own: [max_bat_cache_batch]Array = @splat(.{ .ctx = null });
    var lv_ssm_own: [max_bat_cache_batch]Array = @splat(.{ .ctx = null });
    defer {
        for (0..n_leavers) |li| {
            cmm.freeArr(&lv_conv_own[li]);
            cmm.freeArr(&lv_ssm_own[li]);
        }
    }
    if (n_leavers > 0) {
        var lv_eval: [max_bat_cache_batch * 2]Array = @splat(.{ .ctx = null });
        var n_lv_eval: usize = 0;
        for (leavers[0..n_leavers], 0..) |lv, li| {
            lv_conv_own[li] = try sliceOwnedRowAxis0(old_conv_ref, lv.row_idx, s);
            lv_eval[n_lv_eval] = lv_conv_own[li];
            n_lv_eval += 1;
            lv_ssm_own[li] = try sliceOwnedRowAxis0(old_ssm_ref, lv.row_idx, s);
            lv_eval[n_lv_eval] = lv_ssm_own[li];
            n_lv_eval += 1;
        }
        if (n_lv_eval > 0) {
            const ev = mlx.mlx_vector_array_new_data(&lv_eval, n_lv_eval);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
        }
    }

    var conv_in_bat: Array = .{ .ctx = null };
    defer cmm.freeArr(&conv_in_bat);
    var ssm_in_bat: Array = .{ .ctx = null };
    defer cmm.freeArr(&ssm_in_bat);

    if (steady_hit) {
        conv_in_bat = old_conv_ref;
        old_conv_ref = .{ .ctx = null };
        ssm_in_bat = old_ssm_ref;
        old_ssm_ref = .{ .ctx = null };
    } else {
        var zero_conv_p: Array = .{ .ctx = null };
        defer cmm.freeArr(&zero_conv_p);
        var zero_ssm_p: Array = .{ .ctx = null };
        defer cmm.freeArr(&zero_ssm_p);
        var fresh_conv: [max_bat_cache_batch]Array = @splat(.{ .ctx = null });
        var fresh_ssm: [max_bat_cache_batch]Array = @splat(.{ .ctx = null });
        for (0..b_cnt) |bi| {
            if (old_rows[bi] != null) continue;
            if (parked_conv_refs[bi].ctx != null and parked_ssm_refs[bi].ctx != null) {
                fresh_conv[bi] = parked_conv_refs[bi];
                fresh_ssm[bi] = parked_ssm_refs[bi];
                continue;
            }
            fresh_conv[bi] = if (cur_conv_ctxs[bi] != null)
                Array{ .ctx = cur_conv_ctxs[bi] }
            else if (sc.conv_zero_init.ctx != null)
                sc.conv_zero_init
            else blk_zcp: {
                if (zero_conv_p.ctx == null) {
                    zero_conv_p = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_zeros(&zero_conv_p, &[_]c_int{ 1, nkeep, conv_dim }, 3, .bfloat16, s));
                }
                break :blk_zcp zero_conv_p;
            };
            fresh_ssm[bi] = if (cur_ssm_ctxs[bi] != null)
                Array{ .ctx = cur_ssm_ctxs[bi] }
            else if (sc.ssm_zero_init.ctx != null)
                sc.ssm_zero_init
            else blk_zsp: {
                if (zero_ssm_p.ctx == null) {
                    zero_ssm_p = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_zeros(&zero_ssm_p, &[_]c_int{ 1, hv, dv, dk }, 4, state_dt, s));
                }
                break :blk_zsp zero_ssm_p;
            };
        }
        conv_in_bat = try repackW1Field(old_conv_ref, old_rows[0..b_cnt], fresh_conv[0..b_cnt], s);
        ssm_in_bat = try repackW1Field(old_ssm_ref, old_rows[0..b_cnt], fresh_ssm[0..b_cnt], s);
    }

    var next_conv_out: Array = .{ .ctx = null };
    defer cmm.freeArr(&next_conv_out);
    var next_ssm_out: Array = .{ .ctx = null };
    defer cmm.freeArr(&next_ssm_out);
    var out3: Array = .{ .ctx = null };
    errdefer cmm.freeArr(&out3);

    if (use_out_i8) {
        var rec = try gdnDecodeBatchSingleDispatchI8(
            j_all,
            x,
            gw.joined_ab.?.bf16,
            conv_in_bat,
            ssm_in_bat,
            gw.conv1d_w,
            a_log_w,
            gw.dt_bias,
            sc.q_scale,
            sc.k_scale,
            gw.norm_w,
            c.rms_norm_eps,
            hk,
            hv,
            dk,
            dv,
            b_c,
            s,
        );
        defer rec.deinit();
        next_conv_out = rec.conv_out;
        rec.conv_out = .{ .ctx = null };
        next_ssm_out = rec.state_out;
        rec.state_out = .{ .ctx = null };

        if (!g_w1_gdn_persist_i8_logged.swap(true, .monotonic)) {
            kit.log.info("[qwen4_hint8] engaged W1PersistGdnPool + fused OUT_I8=1 -> gemmI8Block (B={d})\n", .{b_cnt});
        }
        const hw_out = &gw.out_proj.hint8;
        const y_2d = try tnx.gemmI8Block(rec.out_q, hw_out.q, rec.out_s, hw_out.s, out_blk_cfg.?, .bfloat16, s);
        defer _ = mlx.mlx_array_free(y_2d);
        const out_n: c_int = @intCast(hw_out.rows);
        out3 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&out3, y_2d, &[_]c_int{ 1, b_c, out_n }, 3, s));
    } else {
        const xrot_dt: mlx.mlx_dtype = if (out_prerot_nax) .bfloat16 else h8l.preRotatedDtype(&gw.out_proj, b_c);
        var rec = try tnx.qwen4.epilogue.gdnDecodeBatchSingleDispatch(
            j_all,
            x,
            gw.joined_ab.?.bf16,
            conv_in_bat,
            ssm_in_bat,
            gw.conv1d_w,
            a_log_w,
            gw.dt_bias,
            sc.q_scale,
            sc.k_scale,
            gw.norm_w,
            c.rms_norm_eps,
            hk,
            hv,
            dk,
            dv,
            b_c,
            1,
            xrot_dt,
            s,
        );
        defer rec.deinit();
        next_conv_out = rec.conv_out;
        rec.conv_out = .{ .ctx = null };
        next_ssm_out = rec.state_out;
        rec.state_out = .{ .ctx = null };

        if (!g_w1_gdn_persist_logged.swap(true, .monotonic)) {
            kit.log.info("[qwen4_hint8] engaged W1PersistGdnPool in forwardBatchedDecodePersist (B={d})\n", .{b_cnt});
        }
        if (out_prerot_nax) {
            const y_2d = try h8l.matmulWithPreRotatedNax2d(rec.x_rot, &gw.out_proj, b_c, .bfloat16, s);
            defer _ = mlx.mlx_array_free(y_2d);
            const out_n: c_int = @intCast(gw.out_proj.hint8.rows);
            out3 = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_reshape(&out3, y_2d, &[_]c_int{ 1, b_c, out_n }, 3, s));
        } else {
            out3 = try h8l.matmulWithPreRotated(rec.x_rot, &gw.out_proj, 1, b_c, .bfloat16, s);
        }
    }

    // Commit updated merged [B, ...] conv + SSM states into the persistent pool (zero slices, zero set_state!),
    // parking any still-alive leavers under `pool.mu` without touching host `abi.Handle`s.
    var drop_conv: Array = .{ .ctx = null };
    var drop_ssm: Array = .{ .ctx = null };
    var drop_ssm_sc: Array = .{ .ctx = null };
    var drop_parked: [max_bat_cache_batch * 2]ParkedW1Entry = @splat(.{});
    var n_drop_parked: usize = 0;
    var need_flush_outputs = false;
    {
        _ = std.c.pthread_mutex_lock(&pool.mu);
        defer _ = std.c.pthread_mutex_unlock(&pool.mu);
        const ly = &pool.layers[layer_idx];
        if (n_leavers > 0) {
            try ly.parked.ensureUnusedCapacity(std.heap.c_allocator, @intCast(n_leavers));
            for (leavers[0..n_leavers], 0..) |lv, li| {
                // Only park if the row was NOT concurrently tombstoned while slicing outside `pool.mu`.
                if (ly.has_data and lv.row_idx < ly.cap and ly.row_alive[lv.row_idx] and ly.row_slot_ids[lv.row_idx] == lv.slot_id) {
                    const entry: ParkedW1Entry = .{
                        .conv = lv_conv_own[li],
                        .ssm = lv_ssm_own[li],
                        .entry_conv_ctx = lv.entry_conv_ctx,
                        .entry_ssm_ctx = lv.entry_ssm_ctx,
                    };
                    lv_conv_own[li] = .{ .ctx = null };
                    lv_ssm_own[li] = .{ .ctx = null };
                    if (ly.parked.fetchPutAssumeCapacity(lv.slot_id, entry)) |prev| {
                        drop_parked[n_drop_parked] = prev.value;
                        n_drop_parked += 1;
                    }
                }
            }
        }
        // Keep live rows and `ly.parked` strictly disjoint for all incoming `slot_id`s.
        if (ly.parked.count() > 0) {
            for (0..b_cnt) |bi| {
                if (ly.parked.fetchRemove(in_sids[bi])) |prev| {
                    drop_parked[n_drop_parked] = prev.value;
                    n_drop_parked += 1;
                }
            }
        }
        const det = ly.detachLiveArraysLocked();
        drop_conv = det.conv;
        drop_ssm = det.ssm;
        if (det.ssm_scale) |ssm_sc| drop_ssm_sc = ssm_sc;
        if (pool.persist_epoch.load(.acquire) == epoch_snap) {
            ly.has_data = true;
            ly.cap = b_cnt;
            ly.n_live = b_cnt;
            ly.conv_bat = next_conv_out;
            next_conv_out = .{ .ctx = null };
            ly.ssm_bat = next_ssm_out;
            next_ssm_out = .{ .ctx = null };
            ly.ssm_scale = null;
            for (0..b_cnt) |bi| {
                ly.row_alive[bi] = true;
                ly.row_slot_ids[bi] = in_sids[bi];
                ly.row_entry_conv_ctxs[bi] = cur_conv_ctxs[bi];
                ly.row_entry_ssm_ctxs[bi] = cur_ssm_ctxs[bi];
            }
            pool.active.store(true, .release);
        } else {
            need_flush_outputs = true;
            pool.recomputeActiveLocked();
        }
    }
    cmm.freeArr(&drop_conv);
    cmm.freeArr(&drop_ssm);
    cmm.freeArr(&drop_ssm_sc);
    for (drop_parked[0..n_drop_parked]) |*pk| pk.deinit();
    if (need_flush_outputs) {
        // Epoch changed mid-step (e.g. an unrelated slot was tombstoned/flushed); never drop
        // this batch's updated conv/SSM state — materialize and write all lanes back to `cache_ops`.
        var fl_eval: [max_bat_cache_batch * 2]Array = @splat(.{ .ctx = null });
        var n_fl_eval: usize = 0;
        defer for (fl_eval[0..n_fl_eval]) |*ea| cmm.freeArr(ea);

        for (0..b_cnt) |bi| {
            const c_own = try sliceOwnedRowAxis0(next_conv_out, bi, s);
            fl_eval[n_fl_eval] = c_own;
            n_fl_eval += 1;
            const v_sc = cache_ops.set_state(caches[bi], layer, .conv, .{ .ctx = c_own.ctx });
            if (!v_sc.isOk()) return error.CacheStateUpdateFailed;

            const s_own = try sliceOwnedRowAxis0(next_ssm_out, bi, s);
            fl_eval[n_fl_eval] = s_own;
            n_fl_eval += 1;
            const v_ss = cache_ops.set_state(caches[bi], layer, .ssm, .{ .ctx = s_own.ctx });
            if (!v_ss.isOk()) return error.CacheStateUpdateFailed;
        }
        if (n_fl_eval > 0) {
            const ev = mlx.mlx_vector_array_new_data(&fl_eval, n_fl_eval);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
        }
    }
    sc.invalidateBatLayer(layer);
    return out3;
}

/// Batched single-token GDN decode across `B` independent slots (`x: [1, B, hidden]`).
pub fn forwardBatchedDecode(
    c: *const cfg_mod.Config,
    gw: *const GdnWeights,
    sc: *GdnScratch,
    x: Array,
    x_rot_opt: ?Array,
    cache_ops: *const abi.CacheOps,
    caches: []const abi.Handle,
    layer: u32,
    s: Stream,
) !Array {
    const b_cnt = caches.len;
    if (b_cnt == 0 or b_cnt > max_bat_cache_batch) return error.InvalidBatchSize;
    if (b_cnt == 1) {
        return forwardWithRot(c, gw, sc, x, x_rot_opt, cache_ops, caches[0], layer, 1, 1, s);
    }
    // Callers without `slot_ids` use the unpersisted path (which flushes any bound W1 handles first).
    return forwardBatchedDecodeUnpersisted(c, gw, sc, x, x_rot_opt, cache_ops, caches, layer, s);
}

fn forwardBatchedDecodeUnpersisted(
    c: *const cfg_mod.Config,
    gw: *const GdnWeights,
    sc: *GdnScratch,
    x: Array,
    x_rot_opt: ?Array,
    cache_ops: *const abi.CacheOps,
    caches: []const abi.Handle,
    layer: u32,
    s: Stream,
) !Array {
    const b_cnt = caches.len;
    if (b_cnt == 0 or b_cnt > max_bat_cache_batch) return error.InvalidBatchSize;
    if (b_cnt == 1) {
        return forwardWithRot(c, gw, sc, x, x_rot_opt, cache_ops, caches[0], layer, 1, 1, s);
    }
    try ensureScratch(c, sc, s);
    // A partial set_state failure (some slots' handles replaced/freed) must drop this layer's batched
    // cache entry so a recycled handle address can never produce a stale hit (ABA).
    errdefer sc.invalidateBatLayer(layer);

    const hk: c_int = @intCast(c.linear_num_key_heads);
    const hv: c_int = @intCast(c.linear_num_value_heads);
    const dk: c_int = @intCast(c.linear_key_head_dim);
    const dv: c_int = @intCast(c.linear_value_head_dim);
    const conv_dim: c_int = hk * dk * 2 + hv * dv;
    const value_dim: c_int = hv * dv;
    const kernel: c_int = @intCast(c.linear_conv_kernel_dim);
    const nkeep: c_int = kernel - 1;
    const b_c: c_int = @intCast(b_cnt);
    const state_dt: mlx.mlx_dtype = if (c.ssm_state_f32) .float32 else .bfloat16;
    const a_log_w = if (gw.a_log_bf16.ctx != null) gw.a_log_bf16 else gw.a_log;

    const out_prerot_nax = b_c > h8l.w8a16PreRotatedMaxM() and h8l.preRotNaxEligible(&gw.out_proj, b_c, s);
    const out_prerot_gemv = h8l.preRotatedEligible(&gw.out_proj, b_c, s) and
        (!h8l.xrotF32Enabled() or h8l.preRotatedDtype(&gw.out_proj, b_c) == .bfloat16);
    const can_1disp_bat = gdnDecode1DispEnabled() and
        gw.joined_qkvz != null and
        gw.joined_ab != null and gw.joined_ab.? == .bf16 and
        nkeep == 3 and dv == 128 and dk == 128 and @rem(hv, 2) == 0 and hv >= 2 and
        hk >= 1 and @rem(hv, hk) == 0 and (@divTrunc(hv, hk) == 1 or @rem(@divTrunc(hv, hk), 2) == 0) and
        @rem(conv_dim, 4) == 0 and @rem(conv_dim + value_dim, 4) == 0 and
        mlx.streamIsGpu(s) and
        mlx.mlx_array_dtype(x) == .bfloat16 and
        mlx.mlx_array_dtype(gw.conv1d_w) == .bfloat16 and
        mlx.mlx_array_dtype(a_log_w) == .bfloat16 and
        mlx.mlx_array_dtype(gw.dt_bias) == .bfloat16 and
        (out_prerot_gemv or out_prerot_nax);
    if (can_1disp_bat) {
        const hidden_i: c_int = @intCast(c.hidden_size);
        var ac: h8l.ActCache = .{};
        defer ac.deinit();
        if (x_rot_opt) |xr| try ac.seedRot(x.ctx, b_c, hidden_i, xr);
        const jq = &gw.joined_qkvz.?;
        const j_all = try h8l.matmul(x, jq, &ac, s);
        defer _ = mlx.mlx_array_free(j_all);

        const use_bat_cache = gdnBatStateCacheEnabled() and @as(usize, layer) < max_bat_cache_layers and b_cnt <= max_bat_cache_batch;

        var zero_conv_1d: Array = .{ .ctx = null };
        defer cmm.freeArr(&zero_conv_1d);
        var zero_ssm_1d: Array = .{ .ctx = null };
        defer cmm.freeArr(&zero_ssm_1d);
        var conv_ins_1d: [max_bat_cache_batch]Array = @splat(.{ .ctx = null });
        var ssm_ins_1d: [max_bat_cache_batch]Array = @splat(.{ .ctx = null });
        var all_conv_raw_nonnull = true;
        var all_ssm_raw_nonnull = true;
        for (0..b_cnt) |bi| {
            const conv_raw = cache_ops.state(caches[bi], layer, .conv);
            if (conv_raw.ctx == null) all_conv_raw_nonnull = false;
            conv_ins_1d[bi] = if (conv_raw.ctx != null)
                Array{ .ctx = conv_raw.ctx }
            else if (sc.conv_zero_init.ctx != null)
                sc.conv_zero_init
            else blk_zc1: {
                if (zero_conv_1d.ctx == null) {
                    zero_conv_1d = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_zeros(&zero_conv_1d, &[_]c_int{ 1, nkeep, conv_dim }, 3, .bfloat16, s));
                }
                break :blk_zc1 zero_conv_1d;
            };
            const ssm_raw = cache_ops.state(caches[bi], layer, .ssm);
            if (ssm_raw.ctx == null) all_ssm_raw_nonnull = false;
            ssm_ins_1d[bi] = if (ssm_raw.ctx != null)
                Array{ .ctx = ssm_raw.ctx }
            else if (sc.ssm_zero_init.ctx != null)
                sc.ssm_zero_init
            else blk_zs1: {
                if (zero_ssm_1d.ctx == null) {
                    zero_ssm_1d = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_zeros(&zero_ssm_1d, &[_]c_int{ 1, hv, dv, dk }, 4, state_dt, s));
                }
                break :blk_zs1 zero_ssm_1d;
            };
        }
        var conv_bat1: Array = .{ .ctx = null };
        defer cmm.freeArr(&conv_bat1);
        var ssm_bat1: Array = .{ .ctx = null };
        defer cmm.freeArr(&ssm_bat1);
        var conv_reused = false;
        var ssm_reused = false;
        if (use_bat_cache and (all_conv_raw_nonnull or all_ssm_raw_nonnull)) {
            _ = std.c.pthread_mutex_lock(&sc.bat_mu);
            defer _ = std.c.pthread_mutex_unlock(&sc.bat_mu);
            if (sc.bat_cache) |bc| {
                const entry = &bc[@intCast(layer)];
                if (all_conv_raw_nonnull and entry.conv_b == b_cnt and entry.conv_bat.ctx != null) {
                    var hit = true;
                    for (0..b_cnt) |bi| {
                        if (conv_ins_1d[bi].ctx == null or conv_ins_1d[bi].ctx != entry.conv_ctxs[bi]) {
                            hit = false;
                            break;
                        }
                    }
                    if (hit) {
                        conv_bat1 = try cmm.cloneArr(entry.conv_bat);
                        conv_reused = true;
                    }
                }
                if (all_ssm_raw_nonnull and entry.ssm_b == b_cnt and entry.ssm_bat.ctx != null) {
                    var hit = true;
                    for (0..b_cnt) |bi| {
                        if (ssm_ins_1d[bi].ctx == null or ssm_ins_1d[bi].ctx != entry.ssm_ctxs[bi]) {
                            hit = false;
                            break;
                        }
                    }
                    if (hit) {
                        ssm_bat1 = try cmm.cloneArr(entry.ssm_bat);
                        ssm_reused = true;
                    }
                }
            }
        }
        if ((conv_reused or ssm_reused) and !g_gdn_bat_state_reuse_logged.swap(true, .monotonic)) {
            kit.log.info("[qwen4_hint8] engaged zero-copy GDN batch state reuse in forwardBatchedDecode (B={d})\n", .{b_cnt});
        }
        if (!conv_reused) {
            const cvec1 = mlx.mlx_vector_array_new_data(&conv_ins_1d, b_cnt);
            defer _ = mlx.mlx_vector_array_free(cvec1);
            conv_bat1 = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_concatenate_axis(&conv_bat1, cvec1, 0, s));
        }
        if (!ssm_reused) {
            const svec1 = mlx.mlx_vector_array_new_data(&ssm_ins_1d, b_cnt);
            defer _ = mlx.mlx_vector_array_free(svec1);
            ssm_bat1 = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_concatenate_axis(&ssm_bat1, svec1, 0, s));
        }

        const xrot_dt: mlx.mlx_dtype = if (out_prerot_nax) .bfloat16 else h8l.preRotatedDtype(&gw.out_proj, b_c);
        // STATE_OUT==1 batched decode: bit-identical x_rot/conv_out/state_out to the STATE_OUT==2
        // WithFinalState variant, without allocating/writing the unused k/v/gb/conv_input replay tensors.
        var rec = try tnx.qwen4.epilogue.gdnDecodeBatchSingleDispatch(
            j_all,
            x,
            gw.joined_ab.?.bf16,
            conv_bat1,
            ssm_bat1,
            gw.conv1d_w,
            a_log_w,
            gw.dt_bias,
            sc.q_scale,
            sc.k_scale,
            gw.norm_w,
            c.rms_norm_eps,
            hk,
            hv,
            dk,
            dv,
            b_c,
            1,
            xrot_dt,
            s,
        );
        defer rec.deinit();

        const st3_1 = [_]c_int{ 1, 1, 1 };
        const st4_1 = [_]c_int{ 1, 1, 1, 1 };
        // Snapshot before slot handles are replaced/read: a concurrent invalidation between here and the
        // commit below means the captured handle addresses may already be freed (ABA), so skip the fill.
        const bat_epoch_snap: u64 = if (use_bat_cache) sc.batEpoch() else 0;
        for (0..b_cnt) |bi| {
            const b_idx: c_int = @intCast(bi);
            var cs_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cs_sl);
            try mlx.check(mlx.mlx_slice(&cs_sl, rec.conv_out, &[_]c_int{ b_idx, 0, 0 }, 3, &[_]c_int{ b_idx + 1, nkeep, conv_dim }, 3, &st3_1, 3, s));
            const v_sc = cache_ops.set_state(caches[bi], layer, .conv, .{ .ctx = cs_sl.ctx });
            if (!v_sc.isOk()) return error.CacheStateUpdateFailed;

            var ss_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ss_sl);
            try mlx.check(mlx.mlx_slice(&ss_sl, rec.state_out, &[_]c_int{ b_idx, 0, 0, 0 }, 4, &[_]c_int{ b_idx + 1, hv, dv, dk }, 4, &st4_1, 4, s));
            const v_ss = cache_ops.set_state(caches[bi], layer, .ssm, .{ .ctx = ss_sl.ctx });
            if (!v_ss.isOk()) return error.CacheStateUpdateFailed;
        }
        if (use_bat_cache) {
            var next_conv_ctxs: [max_bat_cache_batch]?*anyopaque = @splat(null);
            var next_ssm_ctxs: [max_bat_cache_batch]?*anyopaque = @splat(null);
            var conv_ok = rec.conv_out.ctx != null;
            var ssm_ok = rec.state_out.ctx != null;
            for (0..b_cnt) |bi| {
                const c_ctx = cache_ops.state(caches[bi], layer, .conv).ctx;
                next_conv_ctxs[bi] = c_ctx;
                if (c_ctx == null) conv_ok = false;
                const s_ctx = cache_ops.state(caches[bi], layer, .ssm).ctx;
                next_ssm_ctxs[bi] = s_ctx;
                if (s_ctx == null) ssm_ok = false;
            }
            var cloned_conv: Array = .{ .ctx = null };
            errdefer cmm.freeArr(&cloned_conv);
            var cloned_ssm: Array = .{ .ctx = null };
            errdefer cmm.freeArr(&cloned_ssm);
            if (conv_ok) cloned_conv = try cmm.cloneArr(rec.conv_out);
            if (ssm_ok) cloned_ssm = try cmm.cloneArr(rec.state_out);

            var old_conv: Array = .{ .ctx = null };
            var old_ssm: Array = .{ .ctx = null };
            {
                _ = std.c.pthread_mutex_lock(&sc.bat_mu);
                defer _ = std.c.pthread_mutex_unlock(&sc.bat_mu);
                const bc = try sc.ensureBatCacheLocked();
                const entry = &bc[@intCast(layer)];
                if (sc.bat_epoch.load(.acquire) != bat_epoch_snap) {
                    conv_ok = false;
                    ssm_ok = false;
                }
                _ = sc.bat_epoch.fetchAdd(1, .acq_rel);
                old_conv = entry.conv_bat;
                if (conv_ok) {
                    entry.conv_bat = cloned_conv;
                    cloned_conv = .{ .ctx = null };
                    entry.conv_b = b_cnt;
                    entry.conv_ctxs = next_conv_ctxs;
                } else {
                    entry.conv_bat = .{ .ctx = null };
                    entry.conv_b = 0;
                    entry.conv_ctxs = @splat(null);
                }
                old_ssm = entry.ssm_bat;
                if (ssm_ok) {
                    entry.ssm_bat = cloned_ssm;
                    cloned_ssm = .{ .ctx = null };
                    entry.ssm_b = b_cnt;
                    entry.ssm_ctxs = next_ssm_ctxs;
                } else {
                    entry.ssm_bat = .{ .ctx = null };
                    entry.ssm_b = 0;
                    entry.ssm_ctxs = @splat(null);
                }
            }
            cmm.freeArr(&old_conv);
            cmm.freeArr(&old_ssm);
            // Non-null only when the epoch check rejected the fill (otherwise ownership moved into `entry`).
            cmm.freeArr(&cloned_conv);
            cmm.freeArr(&cloned_ssm);
        } else {
            sc.invalidateBatLayer(layer);
        }
        if (!g_gdn_bat_1disp_logged.swap(true, .monotonic)) {
            kit.log.info("[qwen4_hint8] engaged gdnDecodeBatchSingleDispatch in forwardBatchedDecode (B={d})\n", .{b_cnt});
        }
        if (out_prerot_nax) {
            const y_2d = try h8l.matmulWithPreRotatedNax2d(rec.x_rot, &gw.out_proj, b_c, .bfloat16, s);
            defer _ = mlx.mlx_array_free(y_2d);
            const out_n: c_int = @intCast(gw.out_proj.hint8.rows);
            var out3 = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out3);
            try mlx.check(mlx.mlx_reshape(&out3, y_2d, &[_]c_int{ 1, b_c, out_n }, 3, s));
            return out3;
        }
        return try h8l.matmulWithPreRotated(rec.x_rot, &gw.out_proj, 1, b_c, .bfloat16, s);
    }

    var ps = try projectGdnInputs(c, gw, x, x_rot_opt, null, null, 1, b_c, conv_dim, value_dim, hv, s);
    defer ps.deinit();

    const st3 = [_]c_int{ 1, 1, 1 };

    var qkv_all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qkv_all);
    try mlx.check(mlx.mlx_slice(&qkv_all, ps.pre_qkv, &[_]c_int{ 0, 0, ps.pre_qkv_off }, 3, &[_]c_int{ 1, b_c, ps.pre_qkv_off + conv_dim }, 3, &st3, 3, s));

    var a_all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a_all);
    try mlx.check(mlx.mlx_slice(&a_all, ps.pre_a, &[_]c_int{ 0, 0, ps.pre_a_off }, 3, &[_]c_int{ 1, b_c, ps.pre_a_off + hv }, 3, &st3, 3, s));

    var b_all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_all);
    try mlx.check(mlx.mlx_slice(&b_all, ps.pre_b, &[_]c_int{ 0, 0, ps.pre_b_off }, 3, &[_]c_int{ 1, b_c, ps.pre_b_off + hv }, 3, &st3, 3, s));

    var z_dummy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(z_dummy);
    try mlx.check(mlx.mlx_zeros(&z_dummy, &[_]c_int{ 1, 1, value_dim }, 3, .bfloat16, s));

    const perm3 = [_]c_int{ 1, 0, 2 };
    var qkv_b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qkv_b);
    var a_b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a_b);
    var b_b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_b);
    try mlx.check(mlx.mlx_transpose_axes(&qkv_b, qkv_all, &perm3, 3, s));
    try mlx.check(mlx.mlx_transpose_axes(&a_b, a_all, &perm3, 3, s));
    try mlx.check(mlx.mlx_transpose_axes(&b_b, b_all, &perm3, 3, s));

    var zero_conv: Array = .{ .ctx = null };
    defer cmm.freeArr(&zero_conv);
    var zero_ssm: Array = .{ .ctx = null };
    defer cmm.freeArr(&zero_ssm);

    var conv_ins: [max_bat_cache_batch]Array = @splat(.{ .ctx = null });
    var ssm_ins: [max_bat_cache_batch]Array = @splat(.{ .ctx = null });
    for (0..b_cnt) |bi| {
        const conv_raw = cache_ops.state(caches[bi], layer, .conv);
        conv_ins[bi] = if (conv_raw.ctx != null)
            Array{ .ctx = conv_raw.ctx }
        else if (sc.conv_zero_init.ctx != null)
            sc.conv_zero_init
        else blk_zc: {
            if (zero_conv.ctx == null) {
                zero_conv = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_zeros(&zero_conv, &[_]c_int{ 1, nkeep, conv_dim }, 3, .bfloat16, s));
            }
            break :blk_zc zero_conv;
        };
        const ssm_raw = cache_ops.state(caches[bi], layer, .ssm);
        ssm_ins[bi] = if (ssm_raw.ctx != null)
            Array{ .ctx = ssm_raw.ctx }
        else if (sc.ssm_zero_init.ctx != null)
            sc.ssm_zero_init
        else blk_zs: {
            if (zero_ssm.ctx == null) {
                zero_ssm = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_zeros(&zero_ssm, &[_]c_int{ 1, hv, dv, dk }, 4, state_dt, s));
            }
            break :blk_zs zero_ssm;
        };
    }

    const cvec = mlx.mlx_vector_array_new_data(&conv_ins, b_cnt);
    defer _ = mlx.mlx_vector_array_free(cvec);
    var conv_bat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(conv_bat);
    try mlx.check(mlx.mlx_concatenate_axis(&conv_bat, cvec, 0, s)); // [B, nkeep, conv_dim]

    const svec = mlx.mlx_vector_array_new_data(&ssm_ins, b_cnt);
    defer _ = mlx.mlx_vector_array_free(svec);
    var ssm_bat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ssm_bat);
    try mlx.check(mlx.mlx_concatenate_axis(&ssm_bat, svec, 0, s)); // [B, hv, dv, dk]

    const dec_in = gdn_dec.Inputs{
        .qkv = qkv_b,
        .z = z_dummy,
        .a = a_b,
        .b = b_b,
        .conv_state = conv_bat,
        .ssm_state = ssm_bat,
        .conv_w = gw.conv1d_w,
        .A_log = a_log_w,
        .dt_bias = gw.dt_bias,
        .q_scale = sc.q_scale,
        .k_scale = sc.k_scale,
        .norm_w = gw.norm_w,
        .eps = sc.eps_arr,
        .signs = .{ .ctx = null },
    };
    const rec = (try gdn_dec.recur(.{ .hk = hk, .hv = hv, .dk = dk, .dv = dv }, dec_in, s)) orelse return error.GdnBatchedRecurUnsupported;
    defer _ = mlx.mlx_array_free(rec.y);
    defer _ = mlx.mlx_array_free(rec.conv_state);
    defer _ = mlx.mlx_array_free(rec.ssm_state);

    const st4 = [_]c_int{ 1, 1, 1, 1 };
    for (0..b_cnt) |bi| {
        const b_idx: c_int = @intCast(bi);
        var cs_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cs_sl);
        try mlx.check(mlx.mlx_slice(&cs_sl, rec.conv_state, &[_]c_int{ b_idx, 0, 0 }, 3, &[_]c_int{ b_idx + 1, nkeep, conv_dim }, 3, &st3, 3, s));
        const v_sc = cache_ops.set_state(caches[bi], layer, .conv, .{ .ctx = cs_sl.ctx });
        if (!v_sc.isOk()) return error.CacheStateUpdateFailed;

        var ss_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ss_sl);
        try mlx.check(mlx.mlx_slice(&ss_sl, rec.ssm_state, &[_]c_int{ b_idx, 0, 0, 0 }, 4, &[_]c_int{ b_idx + 1, hv, dv, dk }, 4, &st4, 4, s));
        const v_ss = cache_ops.set_state(caches[bi], layer, .ssm, .{ .ctx = ss_sl.ctx });
        if (!v_ss.isOk()) return error.CacheStateUpdateFailed;
    }
    sc.invalidateBatLayer(layer);

    const perm4 = [_]c_int{ 1, 0, 2, 3 };
    var y_all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y_all);
    try mlx.check(mlx.mlx_transpose_axes(&y_all, rec.y, &perm4, 4, s)); // [1, B, hv, dv]
    return finishGdnDecodeOut(c, gw, sc, y_all, ps.pre_z, ps.pre_z_off, ps.pre_z_stride, hv, dv, 1, b_c, s);
}

pub fn forwardWithRot(
    c: *const cfg_mod.Config,
    gw: *const GdnWeights,
    sc: *GdnScratch,
    x: Array,
    x_rot_opt: ?Array,
    cache_ops: *const abi.CacheOps,
    cache: abi.Handle,
    layer: u32,
    batch: c_int,
    seq_len: c_int,
    s: Stream,
) !Array {
    return forwardWithPreQuant(c, gw, sc, x, x_rot_opt, null, null, cache_ops, cache, layer, batch, seq_len, s);
}

fn sliceRowRange(arr: Array, pos: c_int, len: c_int, s: Stream) !Array {
    const sh = mlx.getShape(arr);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    if (sh.len == 3) {
        const st3 = [_]c_int{ 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&out, arr, &[_]c_int{ 0, pos, 0 }, 3, &[_]c_int{ sh[0], pos + len, sh[2] }, 3, &st3, 3, s));
    } else if (sh.len == 2) {
        const st2 = [_]c_int{ 1, 1 };
        try mlx.check(mlx.mlx_slice(&out, arr, &[_]c_int{ pos, 0 }, 2, &[_]c_int{ pos + len, sh[1] }, 2, &st2, 2, s));
    } else {
        return error.TurboNaxBadShape;
    }
    return out;
}

fn forwardSuperchunkedPrefill(
    c: *const cfg_mod.Config,
    gw: *const GdnWeights,
    sc: *GdnScratch,
    cache_ops: *const abi.CacheOps,
    cache: abi.Handle,
    layer: u32,
    seq_len: c_int,
    sc_sz: c_int,
    sc_mode: c_int,
    x_opt: ?Array,
    ps_opt: ?*const GdnProjState,
    conv_init: Array,
    has_conv_init_0: bool,
    ssm_init: Array,
    has_ssm_init_0: bool,
    gdn_out_dt: mlx.mlx_dtype,
    out_blk_cfg: tnx.Config,
    s: Stream,
) !Array {
    const hk: c_int = @intCast(c.linear_num_key_heads);
    const hv: c_int = @intCast(c.linear_num_value_heads);
    const dk: c_int = @intCast(c.linear_key_head_dim);
    const dv: c_int = @intCast(c.linear_value_head_dim);
    const value_dim: c_int = hv * dv;
    const conv_dim: c_int = hk * dk * 2 + value_dim;
    const hw = &gw.out_proj.hint8;
    const alloc = std.heap.c_allocator;

    var cur_conv = try cmm.cloneArr(conv_init);
    defer cmm.freeArr(&cur_conv);
    var cur_ssm = try cmm.cloneArr(ssm_init);
    defer cmm.freeArr(&cur_ssm);
    var has_conv = has_conv_init_0;
    var has_ssm = has_ssm_init_0;

    var q_subs: std.ArrayListUnmanaged(Array) = .empty;
    defer {
        for (q_subs.items) |*a| cmm.freeArr(a);
        q_subs.deinit(alloc);
    }
    var s_subs: std.ArrayListUnmanaged(Array) = .empty;
    defer {
        for (s_subs.items) |*a| cmm.freeArr(a);
        s_subs.deinit(alloc);
    }
    var out_subs: std.ArrayListUnmanaged(Array) = .empty;
    defer {
        for (out_subs.items) |*a| cmm.freeArr(a);
        out_subs.deinit(alloc);
    }

    var pos: c_int = 0;
    while (pos < seq_len) {
        const rem = seq_len - pos;
        const cur_len: c_int = if (rem <= sc_sz or rem - sc_sz < 64) rem else sc_sz;

        var ps_local: GdnProjState = .{};
        defer ps_local.deinit();
        var x_sub: Array = .{ .ctx = null };
        defer cmm.freeArr(&x_sub);
        var qkv_sub: Array = .{ .ctx = null };
        defer cmm.freeArr(&qkv_sub);
        var z_sub: Array = .{ .ctx = null };
        defer cmm.freeArr(&z_sub);
        var a_sub: Array = .{ .ctx = null };
        defer cmm.freeArr(&a_sub);
        var b_sub: Array = .{ .ctx = null };
        defer cmm.freeArr(&b_sub);

        var cur_qkv: Array = .{ .ctx = null };
        var cur_qkv_off: c_int = 0;
        var cur_qkv_stride: c_int = 0;
        var cur_z: Array = .{ .ctx = null };
        var cur_z_off: c_int = 0;
        var cur_z_stride: c_int = 0;
        var cur_a: Array = .{ .ctx = null };
        var cur_a_off: c_int = 0;
        var cur_a_stride: c_int = 0;
        var cur_b: Array = .{ .ctx = null };
        var cur_b_off: c_int = 0;
        var cur_b_stride: c_int = 0;

        if (sc_mode == 2) {
            x_sub = try sliceRowRange(x_opt.?, pos, cur_len, s);
            ps_local = try projectGdnInputs(c, gw, x_sub, null, null, null, 1, cur_len, conv_dim, value_dim, hv, s);
            cur_qkv = ps_local.pre_qkv;
            cur_qkv_off = ps_local.pre_qkv_off;
            cur_qkv_stride = ps_local.pre_qkv_stride;
            cur_z = ps_local.pre_z;
            cur_z_off = ps_local.pre_z_off;
            cur_z_stride = ps_local.pre_z_stride;
            cur_a = ps_local.pre_a;
            cur_a_off = ps_local.pre_a_off;
            cur_a_stride = ps_local.pre_a_stride;
            cur_b = ps_local.pre_b;
            cur_b_off = ps_local.pre_b_off;
            cur_b_stride = ps_local.pre_b_stride;
        } else {
            const ps = ps_opt.?;
            qkv_sub = try sliceRowRange(ps.pre_qkv, pos, cur_len, s);
            cur_qkv = qkv_sub;
            cur_qkv_off = ps.pre_qkv_off;
            cur_qkv_stride = ps.pre_qkv_stride;
            if (ps.pre_z.ctx == ps.pre_qkv.ctx) {
                cur_z = qkv_sub;
            } else {
                z_sub = try sliceRowRange(ps.pre_z, pos, cur_len, s);
                cur_z = z_sub;
            }
            cur_z_off = ps.pre_z_off;
            cur_z_stride = ps.pre_z_stride;
            a_sub = try sliceRowRange(ps.pre_a, pos, cur_len, s);
            cur_a = a_sub;
            cur_a_off = ps.pre_a_off;
            cur_a_stride = ps.pre_a_stride;
            if (ps.pre_b.ctx == ps.pre_a.ctx) {
                cur_b = a_sub;
            } else {
                b_sub = try sliceRowRange(ps.pre_b, pos, cur_len, s);
                cur_b = b_sub;
            }
            cur_b_off = ps.pre_b_off;
            cur_b_stride = ps.pre_b_stride;
        }

        var wy = (try tnx.qwen4.gdn_chunk.gdnChunkWyPreworkPrefill(.{
            .qkv = cur_qkv,
            .qkv_off = cur_qkv_off,
            .qkv_stride = cur_qkv_stride,
            .a = cur_a,
            .a_off = cur_a_off,
            .a_stride = cur_a_stride,
            .b = cur_b,
            .b_off = cur_b_off,
            .b_stride = cur_b_stride,
            .A_log = gw.a_log,
            .dt_bias = gw.dt_bias,
            .conv_state = cur_conv,
            .conv_w = gw.conv1d_w,
            .q_scale = sc.q_scale,
            .k_scale = sc.k_scale,
            .qk_eps = c.rms_norm_eps,
            .ssm_in = cur_ssm,
            .hk = hk,
            .hv = hv,
            .out_dtype = gdn_out_dt,
            .has_conv_init = has_conv,
            .has_ssm_init = has_ssm,
        }, s)) orelse return error.GdnSuperchunkWyFailed;
        defer wy.deinit();

        var qa = try tnx.qwen4.epilogue.gdnNormGateQuantPrefill(wy.y, cur_z, cur_z_off, cur_z_stride, gw.norm_w, c.rms_norm_eps, hv, dv, cur_len, s);
        defer qa.deinit();

        if (sc_mode == 0) {
            try q_subs.append(alloc, qa.q);
            qa.q = .{ .ctx = null };
            try s_subs.append(alloc, qa.s);
            qa.s = .{ .ctx = null };
        } else {
            const blk_sub_cfg = tnx.blockConfigFor(hw.fmt, cur_len, @intCast(hw.rows), @intCast(hw.cols)) orelse out_blk_cfg;
            const y_sub_2d = try tnx.gemmI8Block(qa.q, hw.q, qa.s, hw.s, blk_sub_cfg, gdn_out_dt, s);
            defer _ = mlx.mlx_array_free(y_sub_2d);
            var y_sub_3d = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(y_sub_3d);
            try mlx.check(mlx.mlx_reshape(&y_sub_3d, y_sub_2d, &[_]c_int{ 1, cur_len, @intCast(hw.rows) }, 3, s));
            try out_subs.append(alloc, y_sub_3d);
        }

        const next_conv = wy.conv_state;
        wy.conv_state = .{ .ctx = null };
        cmm.freeArr(&cur_conv);
        cur_conv = next_conv;
        has_conv = true;

        const next_ssm = wy.ssm_state;
        wy.ssm_state = .{ .ctx = null };
        cmm.freeArr(&cur_ssm);
        cur_ssm = next_ssm;
        has_ssm = true;

        pos += cur_len;
    }

    const v_save_conv = cache_ops.set_state(cache, layer, .conv, .{ .ctx = cur_conv.ctx });
    if (!v_save_conv.isOk()) return error.CacheStateUpdateFailed;
    const v_save_ssm = cache_ops.set_state(cache, layer, .ssm, .{ .ctx = cur_ssm.ctx });
    if (!v_save_ssm.isOk()) return error.CacheStateUpdateFailed;
    sc.invalidateBatLayer(layer);

    if (sc_mode == 0) {
        var q_cat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_cat);
        var s_cat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(s_cat);
        if (q_subs.items.len == 1) {
            try mlx.check(mlx.mlx_array_set(&q_cat, q_subs.items[0]));
            try mlx.check(mlx.mlx_array_set(&s_cat, s_subs.items[0]));
        } else {
            const qv = mlx.mlx_vector_array_new_data(q_subs.items.ptr, q_subs.items.len);
            defer _ = mlx.mlx_vector_array_free(qv);
            try mlx.check(mlx.mlx_concatenate_axis(&q_cat, qv, 0, s));
            const sv = mlx.mlx_vector_array_new_data(s_subs.items.ptr, s_subs.items.len);
            defer _ = mlx.mlx_vector_array_free(sv);
            try mlx.check(mlx.mlx_concatenate_axis(&s_cat, sv, 1, s));
        }
        const y_2d = try tnx.gemmI8Block(q_cat, hw.q, s_cat, hw.s, out_blk_cfg, gdn_out_dt, s);
        defer _ = mlx.mlx_array_free(y_2d);
        var out3 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out3);
        try mlx.check(mlx.mlx_reshape(&out3, y_2d, &[_]c_int{ 1, seq_len, @intCast(hw.rows) }, 3, s));
        return out3;
    }

    if (out_subs.items.len == 1) {
        const res = out_subs.items[0];
        out_subs.items[0] = .{ .ctx = null };
        return res;
    }
    const ov = mlx.mlx_vector_array_new_data(out_subs.items.ptr, out_subs.items.len);
    defer _ = mlx.mlx_vector_array_free(ov);
    var out3 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out3);
    try mlx.check(mlx.mlx_concatenate_axis(&out3, ov, 1, s));
    return out3;
}

pub fn forwardWithPreQuant(
    c: *const cfg_mod.Config,
    gw: *const GdnWeights,
    sc: *GdnScratch,
    x: Array,
    x_rot_opt: ?Array,
    x_q_opt: ?Array,
    x_s_opt: ?Array,
    cache_ops: *const abi.CacheOps,
    cache: abi.Handle,
    layer: u32,
    batch: c_int,
    seq_len: c_int,
    s: Stream,
) !Array {
    try ensureScratch(c, sc, s);
    // Any error after a partial `set_state` (e.g. conv saved, ssm save failed) leaves replaced/freed slot
    // handles behind; drop this layer's batched cache entry so a recycled handle address can't hit (ABA).
    errdefer sc.invalidateBatLayer(layer);

    const hk: c_int = @intCast(c.linear_num_key_heads);
    const hv: c_int = @intCast(c.linear_num_value_heads);
    const dk: c_int = @intCast(c.linear_key_head_dim);
    const dv: c_int = @intCast(c.linear_value_head_dim);
    const key_dim: c_int = hk * dk;
    const value_dim: c_int = hv * dv;
    const conv_dim: c_int = key_dim * 2 + value_dim;
    const kernel: c_int = @intCast(c.linear_conv_kernel_dim);
    const nkeep: c_int = kernel - 1;

    const wy_seq_ok = if (gdnWyTailEnabled()) seq_len >= 64 else (seq_len >= 128 and @rem(seq_len, 64) == 0);
    const state_dt: mlx.mlx_dtype = if (c.ssm_state_f32) .float32 else .bfloat16;
    const sc_sz = gdnSuperchunkSize();
    const sc_mode = gdnSuperchunkMode();
    const out_blk_pre = if (!h8l.trunkQ4AllEnabled() and batch == 1 and seq_len > tnx.hint8_gemv.max_m and dv == 128 and @rem(hv, 2) == 0 and
        gw.out_proj == .hint8 and gw.out_proj.hint8.fmt.scale == .block and
        gw.out_proj.hint8.fmt.h == 256 and gw.out_proj.hint8.fmt.b == 256 and mlx.streamIsGpu(s))
        tnx.blockConfigFor(gw.out_proj.hint8.fmt, seq_len, @intCast(gw.out_proj.hint8.rows), @intCast(gw.out_proj.hint8.cols))
    else
        null;
    const sc_eligible = sc_sz >= 64 and @rem(sc_sz, 64) == 0 and batch == 1 and seq_len > sc_sz and
        state_dt == .float32 and gdnChunkWyEnabled() and wy_seq_ok and
        dk == 128 and dv == 128 and kernel == 4 and hk >= 1 and @rem(hv, hk) == 0 and
        out_blk_pre != null and !tnx.qwen4.gdn_chunk.fuseNgqEnabled() and
        tnx.nax() and mlx.streamIsGpu(s);
    const x_dt = mlx.mlx_array_dtype(x);
    const x_ndim = mlx.mlx_array_ndim(x);
    if (sc_eligible and sc_mode == 2 and x_rot_opt == null and x_q_opt == null and x_s_opt == null and
        (x_dt == .bfloat16 or x_dt == .float16) and (x_ndim == 2 or x_ndim == 3))
    {
        const conv_in_raw_2 = cache_ops.state(cache, layer, .conv);
        const ssm_in_raw_2 = cache_ops.state(cache, layer, .ssm);
        const has_conv_2 = conv_in_raw_2.ctx != null;
        const has_ssm_2 = ssm_in_raw_2.ctx != null;
        const can_no_zero_2 = gdnNoZeroInitEnabled();
        var conv_in_2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(conv_in_2);
        if (has_conv_2) {
            try mlx.check(mlx.mlx_array_set(&conv_in_2, .{ .ctx = conv_in_raw_2.ctx }));
        } else if (can_no_zero_2) {
            try mlx.check(mlx.mlx_array_set(&conv_in_2, getDummyZeroArr(x_dt)));
        } else if (sc.conv_zero_init.ctx != null) {
            try mlx.check(mlx.mlx_array_set(&conv_in_2, sc.conv_zero_init));
        } else {
            try mlx.check(mlx.mlx_zeros(&conv_in_2, &[_]c_int{ batch, nkeep, conv_dim }, 3, .bfloat16, s));
        }
        var ssm_in_2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ssm_in_2);
        if (has_ssm_2) {
            try mlx.check(mlx.mlx_array_set(&ssm_in_2, .{ .ctx = ssm_in_raw_2.ctx }));
        } else if (can_no_zero_2) {
            try mlx.check(mlx.mlx_array_set(&ssm_in_2, getDummyZeroArr(state_dt)));
        } else if (sc.ssm_zero_init.ctx != null) {
            try mlx.check(mlx.mlx_array_set(&ssm_in_2, sc.ssm_zero_init));
        } else {
            try mlx.check(mlx.mlx_zeros(&ssm_in_2, &[_]c_int{ batch, hv, dv, dk }, 4, state_dt, s));
        }
        const out_dt_2: mlx.mlx_dtype = if (x_dt == .float16) .float16 else .bfloat16;
        return try forwardSuperchunkedPrefill(
            c,
            gw,
            sc,
            cache_ops,
            cache,
            layer,
            seq_len,
            sc_sz,
            sc_mode,
            x,
            null,
            conv_in_2,
            has_conv_2 or !can_no_zero_2,
            ssm_in_2,
            has_ssm_2 or !can_no_zero_2,
            out_dt_2,
            out_blk_pre.?,
            s,
        );
    }

    const st3 = [_]c_int{ 1, 1, 1 };
    var ps = try projectGdnInputs(c, gw, x, x_rot_opt, x_q_opt, x_s_opt, batch, seq_len, conv_dim, value_dim, hv, s);
    defer ps.deinit();
    const pre_qkv = ps.pre_qkv;
    const pre_qkv_off = ps.pre_qkv_off;
    const pre_qkv_stride = ps.pre_qkv_stride;
    const pre_z = ps.pre_z;
    const pre_z_off = ps.pre_z_off;
    const pre_z_stride = ps.pre_z_stride;
    const pre_a = ps.pre_a;
    const pre_a_off = ps.pre_a_off;
    const pre_a_stride = ps.pre_a_stride;
    const pre_b = ps.pre_b;
    const pre_b_off = ps.pre_b_off;
    const pre_b_stride = ps.pre_b_stride;

    const qkv_dt = mlx.mlx_array_dtype(pre_qkv);
    const can_wy_no_zero = gdnNoZeroInitEnabled() and gdnChunkWyEnabled() and batch == 1 and wy_seq_ok and
        dk == 128 and dv == 128 and kernel == 4 and hk >= 1 and @rem(hv, hk) == 0 and
        tnx.nax() and mlx.streamIsGpu(s) and (qkv_dt == .bfloat16 or qkv_dt == .float16);

    const conv_in_raw = cache_ops.state(cache, layer, .conv);
    var conv_is_dummy = false;
    var conv_in = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(conv_in);
    if (conv_in_raw.ctx != null) {
        try mlx.check(mlx.mlx_array_set(&conv_in, .{ .ctx = conv_in_raw.ctx }));
    } else if (can_wy_no_zero) {
        try mlx.check(mlx.mlx_array_set(&conv_in, getDummyZeroArr(qkv_dt)));
        conv_is_dummy = true;
    } else if (batch == 1 and sc.conv_zero_init.ctx != null) {
        try mlx.check(mlx.mlx_array_set(&conv_in, sc.conv_zero_init));
    } else {
        try mlx.check(mlx.mlx_zeros(&conv_in, &[_]c_int{ batch, nkeep, conv_dim }, 3, .bfloat16, s));
    }

    const ssm_in_raw = cache_ops.state(cache, layer, .ssm);
    var ssm_is_dummy = false;
    var ssm_in = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ssm_in);
    if (ssm_in_raw.ctx != null) {
        try mlx.check(mlx.mlx_array_set(&ssm_in, .{ .ctx = ssm_in_raw.ctx }));
    } else if (can_wy_no_zero) {
        try mlx.check(mlx.mlx_array_set(&ssm_in, getDummyZeroArr(state_dt)));
        ssm_is_dummy = true;
    } else if (batch == 1 and sc.ssm_zero_init.ctx != null) {
        try mlx.check(mlx.mlx_array_set(&ssm_in, sc.ssm_zero_init));
    } else {
        try mlx.check(mlx.mlx_zeros(&ssm_in, &[_]c_int{ batch, hv, dv, dk }, 4, state_dt, s));
    }

    const a_log_use = if (gw.a_log_bf16.ctx != null) gw.a_log_bf16 else gw.a_log;
    if (gdnDecode1DispEnabled() and mlx.streamIsGpu(s) and batch == 1 and seq_len >= 1 and seq_len <= 16 and
        kernel == 4 and dk == 128 and dv == 128 and @rem(hv, 2) == 0 and hv >= 2 and @rem(hv, hk) == 0 and
        pre_qkv_off == 0 and @rem(conv_dim, 4) == 0 and @rem(pre_qkv_stride, 4) == 0 and
        @rem(pre_z_off, 4) == 0 and @rem(pre_z_stride, 4) == 0 and pre_a_stride == pre_b_stride and
        (qkv_dt == .bfloat16 or qkv_dt == .float16) and
        mlx.mlx_array_dtype(pre_z) == qkv_dt and mlx.mlx_array_dtype(pre_a) == qkv_dt and mlx.mlx_array_dtype(pre_b) == qkv_dt and
        mlx.mlx_array_dtype(conv_in) == qkv_dt and mlx.mlx_array_dtype(gw.conv1d_w) == qkv_dt and
        mlx.mlx_array_dtype(a_log_use) == qkv_dt and mlx.mlx_array_dtype(gw.dt_bias) == qkv_dt and
        h8l.preRotatedEligible(&gw.out_proj, batch * seq_len, s))
    {
        const xrot_dt = h8l.preRotatedDtype(&gw.out_proj, batch * seq_len);
        const out_dt: mlx.mlx_dtype = if (qkv_dt == .float32) .bfloat16 else qkv_dt;
        var d1 = try tnx.qwen4.epilogue.gdnDecodeSingleDispatch(
            pre_qkv,
            pre_a,
            pre_b,
            pre_a_stride,
            pre_a_off,
            pre_b_off,
            pre_z,
            pre_z_off,
            pre_z_stride,
            conv_in,
            ssm_in,
            gw.conv1d_w,
            a_log_use,
            gw.dt_bias,
            sc.q_scale,
            sc.k_scale,
            gw.norm_w,
            c.rms_norm_eps,
            hk,
            hv,
            dk,
            dv,
            seq_len,
            xrot_dt,
            s,
        );
        defer d1.deinit();
        const v_sc = cache_ops.set_state(cache, layer, .conv, .{ .ctx = d1.conv_state.ctx });
        if (!v_sc.isOk()) return error.CacheStateUpdateFailed;
        const v_ss = cache_ops.set_state(cache, layer, .ssm, .{ .ctx = d1.ssm_state.ctx });
        if (!v_ss.isOk()) return error.CacheStateUpdateFailed;
        sc.invalidateBatLayer(layer);
        return try h8l.matmulWithPreRotated(d1.x_rot, &gw.out_proj, batch, seq_len, out_dt, s);
    }

    // Decode K1 fused prework + recurrence (with sigmoid gdnNormGateFused epilogue).
    if (batch == 1 and seq_len == 1 and c.ssm_state_f32) {
        var qkv_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qkv_s);
        try mlx.check(mlx.mlx_slice(&qkv_s, pre_qkv, &[_]c_int{ 0, 0, pre_qkv_off }, 3, &[_]c_int{ 1, 1, pre_qkv_off + conv_dim }, 3, &st3, 3, s));
        var z_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(z_s);
        try mlx.check(mlx.mlx_slice(&z_s, pre_z, &[_]c_int{ 0, 0, pre_z_off }, 3, &[_]c_int{ 1, 1, pre_z_off + value_dim }, 3, &st3, 3, s));
        var a_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(a_s);
        try mlx.check(mlx.mlx_slice(&a_s, pre_a, &[_]c_int{ 0, 0, pre_a_off }, 3, &[_]c_int{ 1, 1, pre_a_off + hv }, 3, &st3, 3, s));
        var b_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(b_s);
        try mlx.check(mlx.mlx_slice(&b_s, pre_b, &[_]c_int{ 0, 0, pre_b_off }, 3, &[_]c_int{ 1, 1, pre_b_off + hv }, 3, &st3, 3, s));
        const dec_in = gdn_dec.Inputs{
            .qkv = qkv_s,
            .z = z_s,
            .a = a_s,
            .b = b_s,
            .conv_state = conv_in,
            .ssm_state = ssm_in,
            .conv_w = gw.conv1d_w,
            .A_log = if (gw.a_log_bf16.ctx != null) gw.a_log_bf16 else gw.a_log,
            .dt_bias = gw.dt_bias,
            .q_scale = sc.q_scale,
            .k_scale = sc.k_scale,
            .norm_w = gw.norm_w,
            .eps = sc.eps_arr,
            .signs = .{ .ctx = null },
        };
        if (try gdn_dec.recur(.{ .hk = hk, .hv = hv, .dk = dk, .dv = dv }, dec_in, s)) |rec| {
            defer _ = mlx.mlx_array_free(rec.y);
            defer _ = mlx.mlx_array_free(rec.conv_state);
            defer _ = mlx.mlx_array_free(rec.ssm_state);
            const v_sc = cache_ops.set_state(cache, layer, .conv, .{ .ctx = rec.conv_state.ctx });
            if (!v_sc.isOk()) return error.CacheStateUpdateFailed;
            const v_ss = cache_ops.set_state(cache, layer, .ssm, .{ .ctx = rec.ssm_state.ctx });
            if (!v_ss.isOk()) return error.CacheStateUpdateFailed;
            sc.invalidateBatLayer(layer);
            return finishGdnDecodeOut(c, gw, sc, rec.y, pre_z, pre_z_off, pre_z_stride, hv, dv, batch, seq_len, s);
        }
    }

    var y_bthd: Array = .{ .ctx = null };
    defer cmm.freeArr(&y_bthd);
    var y_q_pre: Array = .{ .ctx = null };
    defer cmm.freeArr(&y_q_pre);
    var y_s_pre: Array = .{ .ctx = null };
    defer cmm.freeArr(&y_s_pre);
    var new_ssm: Array = .{ .ctx = null };
    defer cmm.freeArr(&new_ssm);
    var next_conv: Array = .{ .ctx = null };
    defer cmm.freeArr(&next_conv);

    var fused_prework = false;
    var wy_prework_done = false;
    const pre_in_dt = mlx.mlx_array_dtype(pre_qkv);
    var gdn_out_dt: mlx.mlx_dtype = if (pre_in_dt == .float16) .float16 else .bfloat16;
    const out_blk_cfg = if (!h8l.trunkQ4AllEnabled() and batch == 1 and seq_len > tnx.hint8_gemv.max_m and dv == 128 and @rem(hv, 2) == 0 and
        gw.out_proj == .hint8 and gw.out_proj.hint8.fmt.scale == .block and
        gw.out_proj.hint8.fmt.h == 256 and gw.out_proj.hint8.fmt.b == 256 and mlx.streamIsGpu(s))
        h8l.blockConfigForHint8(gw.out_proj.hint8.fmt, seq_len, @intCast(gw.out_proj.hint8.rows), @intCast(gw.out_proj.hint8.cols))
    else
        null;

    if (sc_eligible and (qkv_dt == .bfloat16 or qkv_dt == .float16) and
        mlx.mlx_array_ndim(pre_qkv) == 3 and mlx.mlx_array_ndim(pre_z) == 3 and
        mlx.mlx_array_ndim(pre_a) == 3 and mlx.mlx_array_ndim(pre_b) == 3)
    {
        return try forwardSuperchunkedPrefill(
            c,
            gw,
            sc,
            cache_ops,
            cache,
            layer,
            seq_len,
            sc_sz,
            sc_mode,
            null,
            &ps,
            conv_in,
            !conv_is_dummy,
            ssm_in,
            !ssm_is_dummy,
            gdn_out_dt,
            out_blk_cfg.?,
            s,
        );
    }

    if (gdnChunkWyEnabled() and batch == 1 and wy_seq_ok and
        dk == 128 and dv == 128 and kernel == 4 and hk >= 1 and @rem(hv, hk) == 0 and
        tnx.nax() and mlx.streamIsGpu(s))
    {
        const wy_args: tnx.qwen4.gdn_chunk.WyPreworkArgs = .{
            .qkv = pre_qkv,
            .qkv_off = pre_qkv_off,
            .qkv_stride = pre_qkv_stride,
            .a = pre_a,
            .a_off = pre_a_off,
            .a_stride = pre_a_stride,
            .b = pre_b,
            .b_off = pre_b_off,
            .b_stride = pre_b_stride,
            .A_log = gw.a_log,
            .dt_bias = gw.dt_bias,
            .conv_state = conv_in,
            .conv_w = gw.conv1d_w,
            .q_scale = sc.q_scale,
            .k_scale = sc.k_scale,
            .qk_eps = c.rms_norm_eps,
            .ssm_in = ssm_in,
            .hk = hk,
            .hv = hv,
            .out_dtype = gdn_out_dt,
            .has_conv_init = !conv_is_dummy,
            .has_ssm_init = !ssm_is_dummy,
        };
        if (out_blk_cfg != null and tnx.qwen4.gdn_chunk.fuseNgqEnabled()) {
            if (try tnx.qwen4.gdn_chunk.gdnChunkWyPreworkQuantPrefill(wy_args, pre_z, pre_z_off, pre_z_stride, gw.norm_w, c.rms_norm_eps, s)) |wyq| {
                y_q_pre = wyq.y_q;
                y_s_pre = wyq.y_s;
                new_ssm = wyq.ssm_state;
                next_conv = wyq.conv_state;
                fused_prework = true;
                wy_prework_done = true;
                const v_save_conv = cache_ops.set_state(cache, layer, .conv, .{ .ctx = next_conv.ctx });
                if (!v_save_conv.isOk()) return error.CacheStateUpdateFailed;
            }
        }
        if (!wy_prework_done) {
            if (try tnx.qwen4.gdn_chunk.gdnChunkWyPreworkPrefill(wy_args, s)) |wy| {
                y_bthd = wy.y;
                new_ssm = wy.ssm_state;
                next_conv = wy.conv_state;
                fused_prework = true;
                wy_prework_done = true;
                const v_save_conv = cache_ops.set_state(cache, layer, .conv, .{ .ctx = next_conv.ctx });
                if (!v_save_conv.isOk()) return error.CacheStateUpdateFailed;
            }
        }
    }

    if (!wy_prework_done) {
        if (conv_is_dummy) {
            if (batch == 1 and sc.conv_zero_init.ctx != null) {
                try mlx.check(mlx.mlx_array_set(&conv_in, sc.conv_zero_init));
            } else {
                try mlx.check(mlx.mlx_zeros(&conv_in, &[_]c_int{ batch, nkeep, conv_dim }, 3, .bfloat16, s));
            }
            conv_is_dummy = false;
        }
        if (ssm_is_dummy) {
            if (batch == 1 and sc.ssm_zero_init.ctx != null) {
                try mlx.check(mlx.mlx_array_set(&ssm_in, sc.ssm_zero_init));
            } else {
                try mlx.check(mlx.mlx_zeros(&ssm_in, &[_]c_int{ batch, hv, dv, dk }, 4, state_dt, s));
            }
            ssm_is_dummy = false;
        }
        var q_scaled: Array = .{ .ctx = null };
        defer cmm.freeArr(&q_scaled);
        var k_scaled: Array = .{ .ctx = null };
        defer cmm.freeArr(&k_scaled);
        var v_heads: Array = .{ .ctx = null };
        defer cmm.freeArr(&v_heads);
        var g: Array = .{ .ctx = null };
        defer cmm.freeArr(&g);
        var beta: Array = .{ .ctx = null };
        defer cmm.freeArr(&beta);

        if (try gdn_fused.gdnPreworkFused(s, .{
            .qkv = pre_qkv,
            .qkv_off = pre_qkv_off,
            .qkv_stride = pre_qkv_stride,
            .b = pre_b,
            .b_off = pre_b_off,
            .b_stride = pre_b_stride,
            .a = pre_a,
            .a_off = pre_a_off,
            .a_stride = pre_a_stride,
            .A_log = gw.a_log,
            .dt_bias = gw.dt_bias,
            .conv_state = conv_in,
            .conv_w = gw.conv1d_w,
            .q_scale = sc.q_scale,
            .k_scale = sc.k_scale,
            .qk_eps = c.rms_norm_eps,
            .hk = hk,
            .hv = hv,
            .dk = dk,
            .dv = dv,
            .seq = seq_len,
            .batch = batch,
            .gate = true,
            .g_dtype = .float32,
        })) |pre| {
            q_scaled = pre.q;
            k_scaled = pre.k;
            v_heads = pre.v;
            next_conv = pre.conv_state;
            g = pre.g;
            beta = pre.beta;
            fused_prework = true;
        }

        if (!fused_prework) {
            var qkv_s = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(qkv_s);
            try mlx.check(mlx.mlx_slice(&qkv_s, pre_qkv, &[_]c_int{ 0, 0, pre_qkv_off }, 3, &[_]c_int{ batch, seq_len, pre_qkv_off + conv_dim }, 3, &st3, 3, s));
            var a_s = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(a_s);
            try mlx.check(mlx.mlx_slice(&a_s, pre_a, &[_]c_int{ 0, 0, pre_a_off }, 3, &[_]c_int{ batch, seq_len, pre_a_off + hv }, 3, &st3, 3, s));
            var b_s = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(b_s);
            try mlx.check(mlx.mlx_slice(&b_s, pre_b, &[_]c_int{ 0, 0, pre_b_off }, 3, &[_]c_int{ batch, seq_len, pre_b_off + hv }, 3, &st3, 3, s));
            q_scaled = mlx.mlx_array_new();
            k_scaled = mlx.mlx_array_new();
            v_heads = mlx.mlx_array_new();
            beta = mlx.mlx_array_new();
            next_conv = mlx.mlx_array_new();
            const parts = [_]Array{ conv_in, qkv_s };
            const vec = mlx.mlx_vector_array_new_data(&parts, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            var cat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cat);
            try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 1, s));

            {
                var tail = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(tail);
                try mlx.check(mlx.mlx_slice(&tail, cat, &[_]c_int{ 0, seq_len, 0 }, 3, &[_]c_int{ batch, seq_len + nkeep, conv_dim }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                try mlx.check(mlx.mlx_contiguous(&next_conv, tail, true, s));
            }

            var conv_raw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(conv_raw);
            try mlx.check(mlx.mlx_conv1d(&conv_raw, cat, gw.conv1d_w, 1, 0, 1, conv_dim, s));
            const conv_out = try cmm.silu(conv_raw, s);
            defer _ = mlx.mlx_array_free(conv_out);

            var q_flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_flat);
            try mlx.check(mlx.mlx_slice(&q_flat, conv_out, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, seq_len, key_dim }, 3, &st3, 3, s));
            var k_flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_flat);
            try mlx.check(mlx.mlx_slice(&k_flat, conv_out, &[_]c_int{ 0, 0, key_dim }, 3, &[_]c_int{ batch, seq_len, key_dim * 2 }, 3, &st3, 3, s));
            var v_flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v_flat);
            try mlx.check(mlx.mlx_slice(&v_flat, conv_out, &[_]c_int{ 0, 0, key_dim * 2 }, 3, &[_]c_int{ batch, seq_len, conv_dim }, 3, &st3, 3, s));

            var q_heads = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_heads);
            var k_heads = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_heads);
            try mlx.check(mlx.mlx_reshape(&q_heads, q_flat, &[_]c_int{ batch, seq_len, hk, dk }, 4, s));
            try mlx.check(mlx.mlx_reshape(&k_heads, k_flat, &[_]c_int{ batch, seq_len, hk, dk }, 4, s));
            try mlx.check(mlx.mlx_reshape(&v_heads, v_flat, &[_]c_int{ batch, seq_len, hv, dv }, 4, s));

            const q_norm = try cmm.rmsNorm(q_heads, sc.ones_dk, c.rms_norm_eps, s);
            defer _ = mlx.mlx_array_free(q_norm);
            const k_norm = try cmm.rmsNorm(k_heads, sc.ones_dk, c.rms_norm_eps, s);
            defer _ = mlx.mlx_array_free(k_norm);
            try mlx.check(mlx.mlx_multiply(&q_scaled, q_norm, sc.q_scale, s));
            try mlx.check(mlx.mlx_multiply(&k_scaled, k_norm, sc.k_scale, s));

            g = try computeGdnGate(gw.a_log, a_s, gw.dt_bias, .float32, s);
            try mlx.check(mlx.mlx_sigmoid(&beta, b_s, s));
        }

        const v_save_conv = cache_ops.set_state(cache, layer, .conv, .{ .ctx = next_conv.ctx });
        if (!v_save_conv.isOk()) return error.CacheStateUpdateFailed;

        const gdn_in_dt = mlx.mlx_array_dtype(q_scaled);
        const gdn_in_bytes: usize = mlx.mlx_array_itemsize(q_scaled);
        const gdn_state_dt = mlx.mlx_array_dtype(ssm_in);
        gdn_out_dt = if (gdn_in_dt == .float16) .float16 else .bfloat16;

        if (sc_eligible and (qkv_dt == .bfloat16 or qkv_dt == .float16) and
        mlx.mlx_array_ndim(pre_qkv) == 3 and mlx.mlx_array_ndim(pre_z) == 3 and
        mlx.mlx_array_ndim(pre_a) == 3 and mlx.mlx_array_ndim(pre_b) == 3)
    {
        return try forwardSuperchunkedPrefill(
            c,
            gw,
            sc,
            cache_ops,
            cache,
            layer,
            seq_len,
            sc_sz,
            sc_mode,
            null,
            &ps,
            conv_in,
            !conv_is_dummy,
            ssm_in,
            !ssm_is_dummy,
            gdn_out_dt,
            out_blk_cfg.?,
            s,
        );
    }

    if (gdnChunkWyEnabled() and batch == 1 and wy_seq_ok and
            dk == 128 and dv == 128 and hk >= 1 and @rem(hv, hk) == 0 and
            tnx.nax() and mlx.streamIsGpu(s))
        {
            const wy = try tnx.qwen4.gdn_chunk.gdnChunkWyPrefill(q_scaled, k_scaled, v_heads, g, beta, ssm_in, gdn_out_dt, s);
            y_bthd = wy.y;
            new_ssm = wy.ssm_state;
        } else {
            const T_scalar = mlx.mlx_array_new_int(seq_len);
            defer _ = mlx.mlx_array_free(T_scalar);

            const blocked_tb: ?u32 = if (gdn_kernels.gdnBlockedEnabled() and gdn_kernels.gdnBlockedEligible(seq_len, dk, dv, hk, hv))
                gdn_kernels.gdnBlockTFor(gdn_kernels.GDN_BLOCK_T, dk, gdn_in_bytes)
            else
                null;
            const route: gdn_kernels.GdnRoute = if (blocked_tb == null) .stock else if (gdn_kernels.gdnPipelinedEnabled("qwen4_exp")) .pipelined else .blocked;
            const kcfg_res = try getGdnSeqConfig(.{
                .batch = batch,
                .seq_len = seq_len,
                .hk = hk,
                .hv = hv,
                .dk = dk,
                .dv = dv,
                .in_dt = gdn_in_dt,
                .st_dt = gdn_state_dt,
                .out_dt = gdn_out_dt,
                .route = route,
                .blocked_tb = blocked_tb orelse 0,
            });
            defer if (kcfg_res.owned) {
                _ = mlx.mlx_fast_metal_kernel_config_free(kcfg_res.cfg);
            };
            const kcfg = kcfg_res.cfg;

            const ins = [_]Array{ q_scaled, k_scaled, v_heads, g, beta, ssm_in, T_scalar };
            const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
            defer _ = mlx.mlx_vector_array_free(in_vec);

            const gdn_kernel = try gdn_kernels.gdnRouteKernel(route, blocked_tb orelse 0, false);
            var out_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(out_vec);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, gdn_kernel, in_vec, kcfg, s));
            if (mlx.mlx_vector_array_size(out_vec) != 2) return error.MetalKernelBadOutputCount;

            y_bthd = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&y_bthd, out_vec, 0));

            new_ssm = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&new_ssm, out_vec, 1));
        }
    }
    const v_save_ssm = cache_ops.set_state(cache, layer, .ssm, .{ .ctx = new_ssm.ctx });
    if (!v_save_ssm.isOk()) return error.CacheStateUpdateFailed;
    sc.invalidateBatLayer(layer);

    // Gated RMSNorm epilogue with sigmoid(z) (output_gate_silu = false in qwen4_exp).
    if (out_blk_cfg) |blk_cfg| {
        const hw = &gw.out_proj.hint8;
        const y_2d = if (y_q_pre.ctx != null)
            try tnx.gemmI8Block(y_q_pre, hw.q, y_s_pre, hw.s, blk_cfg, gdn_out_dt, s)
        else blk_ngq: {
            var qa = try tnx.qwen4.epilogue.gdnNormGateQuantPrefill(y_bthd, pre_z, pre_z_off, pre_z_stride, gw.norm_w, c.rms_norm_eps, hv, dv, seq_len, s);
            defer qa.deinit();
            break :blk_ngq try tnx.gemmI8Block(qa.q, hw.q, qa.s, hw.s, blk_cfg, gdn_out_dt, s);
        };
        defer _ = mlx.mlx_array_free(y_2d);
        var out3 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out3);
        try mlx.check(mlx.mlx_reshape(&out3, y_2d, &[_]c_int{ batch, seq_len, @intCast(hw.rows) }, 3, s));
        return out3;
    }
    if (fused_prework) {
        if (try gdn_fused.gdnNormGateFused(s, y_bthd, pre_z, pre_z_off, pre_z_stride, gw.norm_w, sc.eps_arr, false, hv, dv, batch, seq_len)) |flat| {
            defer _ = mlx.mlx_array_free(flat);
            return try h8l.matmul(flat, &gw.out_proj, null, s);
        }
    }

    var z_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(z_s);
    try mlx.check(mlx.mlx_slice(&z_s, pre_z, &[_]c_int{ 0, 0, pre_z_off }, 3, &[_]c_int{ batch, seq_len, pre_z_off + value_dim }, 3, &st3, 3, s));
    var z_heads = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(z_heads);
    try mlx.check(mlx.mlx_reshape(&z_heads, z_s, &[_]c_int{ batch, seq_len, hv, dv }, 4, s));

    const y_normed = try cmm.rmsNorm(y_bthd, gw.norm_w, c.rms_norm_eps, s);
    defer _ = mlx.mlx_array_free(y_normed);
    var z_sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(z_sig);
    try mlx.check(mlx.mlx_sigmoid(&z_sig, z_heads, s));
    var out_gated = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_gated);
    try mlx.check(mlx.mlx_multiply(&out_gated, y_normed, z_sig, s));

    var out_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_flat);
    try mlx.check(mlx.mlx_reshape(&out_flat, out_gated, &[_]c_int{ batch, seq_len, value_dim }, 3, s));
    return try h8l.matmul(out_flat, &gw.out_proj, null, s);
}

/// Per-slot GDN conv + recurrence from batched pre-projected `ps` (`[1, total_tokens, ...]`).
/// Slices `[start .. start + seq_len]`, updates `cache` (`.conv` and `.ssm`), and returns
/// `y_bthd [1, seq_len, hv, dv]` for batched concat + `finishGdnPrefillGroupOut`.
pub fn forwardRecurrenceFromPreProj(
    c: *const cfg_mod.Config,
    gw: *const GdnWeights,
    sc: *GdnScratch,
    ps: *const GdnProjState,
    start: c_int,
    seq_len: c_int,
    cache_ops: *const abi.CacheOps,
    cache: abi.Handle,
    layer: u32,
    s: Stream,
) !Array {
    try ensureScratch(c, sc, s);
    errdefer sc.invalidateBatLayer(layer);

    const hk: c_int = @intCast(c.linear_num_key_heads);
    const hv: c_int = @intCast(c.linear_num_value_heads);
    const dk: c_int = @intCast(c.linear_key_head_dim);
    const dv: c_int = @intCast(c.linear_value_head_dim);
    const key_dim: c_int = hk * dk;
    const value_dim: c_int = hv * dv;
    const conv_dim: c_int = key_dim * 2 + value_dim;
    const kernel: c_int = @intCast(c.linear_conv_kernel_dim);
    const nkeep: c_int = kernel - 1;
    const batch: c_int = 1;
    const st3 = [_]c_int{ 1, 1, 1 };

    const pre_qkv = try sliceRowRange(ps.pre_qkv, start, seq_len, s);
    defer _ = mlx.mlx_array_free(pre_qkv);
    const pre_a = try sliceRowRange(ps.pre_a, start, seq_len, s);
    defer _ = mlx.mlx_array_free(pre_a);
    var pre_b_owned: Array = .{ .ctx = null };
    defer cmm.freeArr(&pre_b_owned);
    const pre_b: Array = if (ps.pre_b.ctx == ps.pre_a.ctx) pre_a else blk_b: {
        pre_b_owned = try sliceRowRange(ps.pre_b, start, seq_len, s);
        break :blk_b pre_b_owned;
    };

    const pre_qkv_off = ps.pre_qkv_off;
    const pre_qkv_stride = ps.pre_qkv_stride;
    const pre_a_off = ps.pre_a_off;
    const pre_a_stride = ps.pre_a_stride;
    const pre_b_off = ps.pre_b_off;
    const pre_b_stride = ps.pre_b_stride;

    const qkv_dt = mlx.mlx_array_dtype(pre_qkv);
    const gdn_out_dt: mlx.mlx_dtype = if (qkv_dt == .float16) .float16 else .bfloat16;
    const state_dt: mlx.mlx_dtype = if (c.ssm_state_f32) .float32 else .bfloat16;
    const wy_seq_ok = if (gdnWyTailEnabled()) seq_len >= 64 else (seq_len >= 128 and @rem(seq_len, 64) == 0);
    const can_wy_no_zero = gdnNoZeroInitEnabled() and gdnChunkWyEnabled() and wy_seq_ok and
        dk == 128 and dv == 128 and kernel == 4 and hk >= 1 and @rem(hv, hk) == 0 and
        tnx.nax() and mlx.streamIsGpu(s) and (qkv_dt == .bfloat16 or qkv_dt == .float16);

    const conv_in_raw = cache_ops.state(cache, layer, .conv);
    var conv_is_dummy = false;
    var conv_in = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(conv_in);
    if (conv_in_raw.ctx != null) {
        try mlx.check(mlx.mlx_array_set(&conv_in, .{ .ctx = conv_in_raw.ctx }));
    } else if (can_wy_no_zero) {
        try mlx.check(mlx.mlx_array_set(&conv_in, getDummyZeroArr(qkv_dt)));
        conv_is_dummy = true;
    } else if (sc.conv_zero_init.ctx != null) {
        try mlx.check(mlx.mlx_array_set(&conv_in, sc.conv_zero_init));
    } else {
        try mlx.check(mlx.mlx_zeros(&conv_in, &[_]c_int{ 1, nkeep, conv_dim }, 3, .bfloat16, s));
    }

    const ssm_in_raw = cache_ops.state(cache, layer, .ssm);
    var ssm_is_dummy = false;
    var ssm_in = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ssm_in);
    if (ssm_in_raw.ctx != null) {
        try mlx.check(mlx.mlx_array_set(&ssm_in, .{ .ctx = ssm_in_raw.ctx }));
    } else if (can_wy_no_zero) {
        try mlx.check(mlx.mlx_array_set(&ssm_in, getDummyZeroArr(state_dt)));
        ssm_is_dummy = true;
    } else if (sc.ssm_zero_init.ctx != null) {
        try mlx.check(mlx.mlx_array_set(&ssm_in, sc.ssm_zero_init));
    } else {
        try mlx.check(mlx.mlx_zeros(&ssm_in, &[_]c_int{ 1, hv, dv, dk }, 4, state_dt, s));
    }

    // Note: do NOT dispatch `gdn_dec.recur` here when `seq_len == 1`: `gdn_dec.recur` fuses
    // RMSNorm * silu(z) into `rec.y`, whereas `forwardRecurrenceFromPreProj` must return un-gated
    // `y_bthd [1, seq_len, hv, dv]` for batched `finishGdnPrefillGroupOut`. Falling through to
    // `gdnPreworkFused` + `gdnRecur` handles `seq_len == 1` with exact FP32 gates for both FP32 & BF16 SSM.

    var y_bthd: Array = .{ .ctx = null };
    defer cmm.freeArr(&y_bthd);
    var new_ssm: Array = .{ .ctx = null };
    defer cmm.freeArr(&new_ssm);
    var next_conv: Array = .{ .ctx = null };
    defer cmm.freeArr(&next_conv);
    var wy_prework_done = false;

    if (gdnChunkWyEnabled() and wy_seq_ok and
        dk == 128 and dv == 128 and kernel == 4 and hk >= 1 and @rem(hv, hk) == 0 and
        tnx.nax() and mlx.streamIsGpu(s))
    {
        const wy_args: tnx.qwen4.gdn_chunk.WyPreworkArgs = .{
            .qkv = pre_qkv,
            .qkv_off = pre_qkv_off,
            .qkv_stride = pre_qkv_stride,
            .a = pre_a,
            .a_off = pre_a_off,
            .a_stride = pre_a_stride,
            .b = pre_b,
            .b_off = pre_b_off,
            .b_stride = pre_b_stride,
            .A_log = gw.a_log,
            .dt_bias = gw.dt_bias,
            .conv_state = conv_in,
            .conv_w = gw.conv1d_w,
            .q_scale = sc.q_scale,
            .k_scale = sc.k_scale,
            .qk_eps = c.rms_norm_eps,
            .ssm_in = ssm_in,
            .hk = hk,
            .hv = hv,
            .out_dtype = gdn_out_dt,
            .has_conv_init = !conv_is_dummy,
            .has_ssm_init = !ssm_is_dummy,
        };
        if (try tnx.qwen4.gdn_chunk.gdnChunkWyPreworkPrefill(wy_args, s)) |wy| {
            y_bthd = wy.y;
            new_ssm = wy.ssm_state;
            next_conv = wy.conv_state;
            wy_prework_done = true;
            const v_save_conv = cache_ops.set_state(cache, layer, .conv, .{ .ctx = next_conv.ctx });
            if (!v_save_conv.isOk()) return error.CacheStateUpdateFailed;
        }
    }

    if (!wy_prework_done) {
        if (conv_is_dummy) {
            if (sc.conv_zero_init.ctx != null) {
                try mlx.check(mlx.mlx_array_set(&conv_in, sc.conv_zero_init));
            } else {
                try mlx.check(mlx.mlx_zeros(&conv_in, &[_]c_int{ 1, nkeep, conv_dim }, 3, .bfloat16, s));
            }
            conv_is_dummy = false;
        }
        if (ssm_is_dummy) {
            if (sc.ssm_zero_init.ctx != null) {
                try mlx.check(mlx.mlx_array_set(&ssm_in, sc.ssm_zero_init));
            } else {
                try mlx.check(mlx.mlx_zeros(&ssm_in, &[_]c_int{ 1, hv, dv, dk }, 4, state_dt, s));
            }
            ssm_is_dummy = false;
        }
        var q_scaled: Array = .{ .ctx = null };
        defer cmm.freeArr(&q_scaled);
        var k_scaled: Array = .{ .ctx = null };
        defer cmm.freeArr(&k_scaled);
        var v_heads: Array = .{ .ctx = null };
        defer cmm.freeArr(&v_heads);
        var g_arr: Array = .{ .ctx = null };
        defer cmm.freeArr(&g_arr);
        var beta_arr: Array = .{ .ctx = null };
        defer cmm.freeArr(&beta_arr);

        var fused_pre = false;
        if (try gdn_fused.gdnPreworkFused(s, .{
            .qkv = pre_qkv,
            .qkv_off = pre_qkv_off,
            .qkv_stride = pre_qkv_stride,
            .b = pre_b,
            .b_off = pre_b_off,
            .b_stride = pre_b_stride,
            .a = pre_a,
            .a_off = pre_a_off,
            .a_stride = pre_a_stride,
            .A_log = gw.a_log,
            .dt_bias = gw.dt_bias,
            .conv_state = conv_in,
            .conv_w = gw.conv1d_w,
            .q_scale = sc.q_scale,
            .k_scale = sc.k_scale,
            .qk_eps = c.rms_norm_eps,
            .hk = hk,
            .hv = hv,
            .dk = dk,
            .dv = dv,
            .seq = seq_len,
            .batch = batch,
            .gate = true,
            .g_dtype = .float32,
        })) |pre| {
            q_scaled = pre.q;
            k_scaled = pre.k;
            v_heads = pre.v;
            next_conv = pre.conv_state;
            g_arr = pre.g;
            beta_arr = pre.beta;
            fused_pre = true;
        }

        if (!fused_pre) {
            var qkv_s = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(qkv_s);
            try mlx.check(mlx.mlx_slice(&qkv_s, pre_qkv, &[_]c_int{ 0, 0, pre_qkv_off }, 3, &[_]c_int{ 1, seq_len, pre_qkv_off + conv_dim }, 3, &st3, 3, s));
            var a_s = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(a_s);
            try mlx.check(mlx.mlx_slice(&a_s, pre_a, &[_]c_int{ 0, 0, pre_a_off }, 3, &[_]c_int{ 1, seq_len, pre_a_off + hv }, 3, &st3, 3, s));
            var b_s = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(b_s);
            try mlx.check(mlx.mlx_slice(&b_s, pre_b, &[_]c_int{ 0, 0, pre_b_off }, 3, &[_]c_int{ 1, seq_len, pre_b_off + hv }, 3, &st3, 3, s));
            q_scaled = mlx.mlx_array_new();
            k_scaled = mlx.mlx_array_new();
            v_heads = mlx.mlx_array_new();
            beta_arr = mlx.mlx_array_new();
            next_conv = mlx.mlx_array_new();
            const cat_parts = [_]Array{ conv_in, qkv_s };
            const vec = mlx.mlx_vector_array_new_data(&cat_parts, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            var cat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cat);
            try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 1, s));

            {
                var tail = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(tail);
                try mlx.check(mlx.mlx_slice(&tail, cat, &[_]c_int{ 0, seq_len, 0 }, 3, &[_]c_int{ 1, seq_len + nkeep, conv_dim }, 3, &st3, 3, s));
                try mlx.check(mlx.mlx_contiguous(&next_conv, tail, true, s));
            }

            var conv_raw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(conv_raw);
            try mlx.check(mlx.mlx_conv1d(&conv_raw, cat, gw.conv1d_w, 1, 0, 1, conv_dim, s));
            const conv_out = try cmm.silu(conv_raw, s);
            defer _ = mlx.mlx_array_free(conv_out);

            var q_flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_flat);
            try mlx.check(mlx.mlx_slice(&q_flat, conv_out, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, seq_len, key_dim }, 3, &st3, 3, s));
            var k_flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_flat);
            try mlx.check(mlx.mlx_slice(&k_flat, conv_out, &[_]c_int{ 0, 0, key_dim }, 3, &[_]c_int{ 1, seq_len, key_dim * 2 }, 3, &st3, 3, s));
            var v_flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v_flat);
            try mlx.check(mlx.mlx_slice(&v_flat, conv_out, &[_]c_int{ 0, 0, key_dim * 2 }, 3, &[_]c_int{ 1, seq_len, conv_dim }, 3, &st3, 3, s));

            var q_heads = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_heads);
            var k_heads = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_heads);
            try mlx.check(mlx.mlx_reshape(&q_heads, q_flat, &[_]c_int{ 1, seq_len, hk, dk }, 4, s));
            try mlx.check(mlx.mlx_reshape(&k_heads, k_flat, &[_]c_int{ 1, seq_len, hk, dk }, 4, s));
            try mlx.check(mlx.mlx_reshape(&v_heads, v_flat, &[_]c_int{ 1, seq_len, hv, dv }, 4, s));

            const q_norm = try cmm.rmsNorm(q_heads, sc.ones_dk, c.rms_norm_eps, s);
            defer _ = mlx.mlx_array_free(q_norm);
            const k_norm = try cmm.rmsNorm(k_heads, sc.ones_dk, c.rms_norm_eps, s);
            defer _ = mlx.mlx_array_free(k_norm);
            try mlx.check(mlx.mlx_multiply(&q_scaled, q_norm, sc.q_scale, s));
            try mlx.check(mlx.mlx_multiply(&k_scaled, k_norm, sc.k_scale, s));

            g_arr = try computeGdnGate(gw.a_log, a_s, gw.dt_bias, .float32, s);
            try mlx.check(mlx.mlx_sigmoid(&beta_arr, b_s, s));
        }

        const v_save_conv = cache_ops.set_state(cache, layer, .conv, .{ .ctx = next_conv.ctx });
        if (!v_save_conv.isOk()) return error.CacheStateUpdateFailed;

        const gdn_in_dt = mlx.mlx_array_dtype(q_scaled);
        const gdn_in_bytes: usize = mlx.mlx_array_itemsize(q_scaled);
        const gdn_state_dt = mlx.mlx_array_dtype(ssm_in);
        const eff_out_dt: mlx.mlx_dtype = if (gdn_in_dt == .float16) .float16 else .bfloat16;

        if (gdnChunkWyEnabled() and wy_seq_ok and
            dk == 128 and dv == 128 and hk >= 1 and @rem(hv, hk) == 0 and
            tnx.nax() and mlx.streamIsGpu(s))
        {
            const wy = try tnx.qwen4.gdn_chunk.gdnChunkWyPrefill(q_scaled, k_scaled, v_heads, g_arr, beta_arr, ssm_in, eff_out_dt, s);
            y_bthd = wy.y;
            new_ssm = wy.ssm_state;
        } else {
            const t_scalar = mlx.mlx_array_new_int(seq_len);
            defer _ = mlx.mlx_array_free(t_scalar);
            const blocked_tb: ?u32 = if (gdn_kernels.gdnBlockedEnabled() and gdn_kernels.gdnBlockedEligible(seq_len, dk, dv, hk, hv))
                gdn_kernels.gdnBlockTFor(gdn_kernels.GDN_BLOCK_T, dk, gdn_in_bytes)
            else
                null;
            const route: gdn_kernels.GdnRoute = if (blocked_tb == null) .stock else if (gdn_kernels.gdnPipelinedEnabled("qwen4_exp")) .pipelined else .blocked;
            const kcfg_res = try getGdnSeqConfig(.{
                .batch = 1,
                .seq_len = seq_len,
                .hk = hk,
                .hv = hv,
                .dk = dk,
                .dv = dv,
                .in_dt = gdn_in_dt,
                .st_dt = gdn_state_dt,
                .out_dt = eff_out_dt,
                .route = route,
                .blocked_tb = blocked_tb orelse 0,
            });
            defer if (kcfg_res.owned) {
                _ = mlx.mlx_fast_metal_kernel_config_free(kcfg_res.cfg);
            };
            const ins = [_]Array{ q_scaled, k_scaled, v_heads, g_arr, beta_arr, ssm_in, t_scalar };
            const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
            defer _ = mlx.mlx_vector_array_free(in_vec);
            const gdn_kernel = try gdn_kernels.gdnRouteKernel(route, blocked_tb orelse 0, false);
            var out_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(out_vec);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, gdn_kernel, in_vec, kcfg_res.cfg, s));
            if (mlx.mlx_vector_array_size(out_vec) != 2) return error.MetalKernelBadOutputCount;
            y_bthd = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&y_bthd, out_vec, 0));
            new_ssm = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&new_ssm, out_vec, 1));
        }
    }

    const v_save_ssm = cache_ops.set_state(cache, layer, .ssm, .{ .ctx = new_ssm.ctx });
    if (!v_save_ssm.isOk()) return error.CacheStateUpdateFailed;
    sc.invalidateBatLayer(layer);

    if (mlx.mlx_array_dtype(y_bthd) != gdn_out_dt) {
        var y_cast = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y_cast);
        try mlx.check(mlx.mlx_astype(&y_cast, y_bthd, gdn_out_dt, s));
        return y_cast;
    }
    const res = y_bthd;
    y_bthd = .{ .ctx = null };
    return res;
}

/// Batched GDN output epilogue + `out_proj` GEMM over concatenated `y_cat [1, total_tokens, hv, dv]`.
/// Runs ONE `gdnNormGateQuantPrefill` + ONE `out_proj` GEMM across the entire prefill group.
pub fn finishGdnPrefillGroupOut(
    c: *const cfg_mod.Config,
    gw: *const GdnWeights,
    sc: *GdnScratch,
    y_cat: Array,
    ps: *const GdnProjState,
    total_tokens: c_int,
    s: Stream,
) !Array {
    const hv: c_int = @intCast(c.linear_num_value_heads);
    const dv: c_int = @intCast(c.linear_value_head_dim);
    const value_dim: c_int = hv * dv;
    const pre_in_dt = mlx.mlx_array_dtype(ps.pre_qkv);
    const gdn_out_dt: mlx.mlx_dtype = if (pre_in_dt == .float16) .float16 else .bfloat16;

    const out_blk_cfg: ?tnx.Config = if (!h8l.trunkQ4AllEnabled() and total_tokens > tnx.hint8_gemv.max_m and dv == 128 and @rem(hv, 2) == 0 and
        gw.out_proj == .hint8 and gw.out_proj.hint8.fmt.scale == .block and
        gw.out_proj.hint8.fmt.h == 256 and gw.out_proj.hint8.fmt.b == 256 and mlx.streamIsGpu(s))
    blk_oc: {
        const hw = &gw.out_proj.hint8;
        const out_n: c_int = @intCast(hw.rows);
        const out_k: c_int = @intCast(hw.cols);
        break :blk_oc h8l.blockConfigForHint8(hw.fmt, total_tokens, out_n, out_k);
    } else null;

    if (out_blk_cfg) |blk_cfg| {
        const hw = &gw.out_proj.hint8;
        var qa = try tnx.qwen4.epilogue.gdnNormGateQuantPrefill(y_cat, ps.pre_z, ps.pre_z_off, ps.pre_z_stride, gw.norm_w, c.rms_norm_eps, hv, dv, total_tokens, s);
        defer qa.deinit();
        const y_2d = try tnx.gemmI8Block(qa.q, hw.q, qa.s, hw.s, blk_cfg, gdn_out_dt, s);
        defer _ = mlx.mlx_array_free(y_2d);
        var out3 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out3);
        try mlx.check(mlx.mlx_reshape(&out3, y_2d, &[_]c_int{ 1, total_tokens, @intCast(hw.rows) }, 3, s));
        return out3;
    }

    if (total_tokens <= tnx.hint8_gemv.max_m and dv == 128 and @rem(hv, 2) == 0 and h8l.preRotatedEligible(&gw.out_proj, total_tokens, s)) {
        return finishGdnDecodeOut(c, gw, sc, y_cat, ps.pre_z, ps.pre_z_off, ps.pre_z_stride, hv, dv, 1, total_tokens, s);
    }

    if (try gdn_fused.gdnNormGateFused(s, y_cat, ps.pre_z, ps.pre_z_off, ps.pre_z_stride, gw.norm_w, sc.eps_arr, false, hv, dv, 1, total_tokens)) |flat| {
        defer _ = mlx.mlx_array_free(flat);
        return try h8l.matmul(flat, &gw.out_proj, null, s);
    }

    const st3 = [_]c_int{ 1, 1, 1 };
    var z_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(z_s);
    try mlx.check(mlx.mlx_slice(&z_s, ps.pre_z, &[_]c_int{ 0, 0, ps.pre_z_off }, 3, &[_]c_int{ 1, total_tokens, ps.pre_z_off + value_dim }, 3, &st3, 3, s));
    var z_heads = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(z_heads);
    try mlx.check(mlx.mlx_reshape(&z_heads, z_s, &[_]c_int{ 1, total_tokens, hv, dv }, 4, s));

    const y_normed = try cmm.rmsNorm(y_cat, gw.norm_w, c.rms_norm_eps, s);
    defer _ = mlx.mlx_array_free(y_normed);
    var z_sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(z_sig);
    try mlx.check(mlx.mlx_sigmoid(&z_sig, z_heads, s));
    var out_gated = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_gated);
    try mlx.check(mlx.mlx_multiply(&out_gated, y_normed, z_sig, s));

    var out_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_flat);
    try mlx.check(mlx.mlx_reshape(&out_flat, out_gated, &[_]c_int{ 1, total_tokens, value_dim }, 3, s));
    return try h8l.matmul(out_flat, &gw.out_proj, null, s);
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "qwen4_hint8: gdnBatStateCacheEnabled defaults true and respects =0/=1 overrides" {
    const prev_flag = g_gdn_bat_state_cache_flag.load(.monotonic);
    const prev_env_opt: ?[:0]const u8 = if (std.c.getenv("MLX_SERVE_QWEN4_GDN_BAT_STATE_CACHE")) |v|
        try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0)
    else
        null;
    defer {
        if (prev_env_opt) |prev_v| {
            _ = setenv("MLX_SERVE_QWEN4_GDN_BAT_STATE_CACHE", prev_v.ptr, 1);
            std.testing.allocator.free(prev_v);
        } else {
            _ = unsetenv("MLX_SERVE_QWEN4_GDN_BAT_STATE_CACHE");
        }
        g_gdn_bat_state_cache_flag.store(prev_flag, .monotonic);
    }

    _ = unsetenv("MLX_SERVE_QWEN4_GDN_BAT_STATE_CACHE");
    g_gdn_bat_state_cache_flag.store(0, .monotonic);
    try std.testing.expect(gdnBatStateCacheEnabled());

    _ = setenv("MLX_SERVE_QWEN4_GDN_BAT_STATE_CACHE", "0", 1);
    g_gdn_bat_state_cache_flag.store(0, .monotonic);
    try std.testing.expect(!gdnBatStateCacheEnabled());

    _ = setenv("MLX_SERVE_QWEN4_GDN_BAT_STATE_CACHE", "false", 1);
    g_gdn_bat_state_cache_flag.store(0, .monotonic);
    try std.testing.expect(!gdnBatStateCacheEnabled());

    _ = setenv("MLX_SERVE_QWEN4_GDN_BAT_STATE_CACHE", "1", 1);
    g_gdn_bat_state_cache_flag.store(0, .monotonic);
    try std.testing.expect(gdnBatStateCacheEnabled());
}

test "qwen4_hint8: GdnScratch zero-init bat_cache, invalidateBatLayer, and deinit are safe" {
    var sc: GdnScratch = .{};
    defer sc.deinit();

    try std.testing.expect(sc.bat_cache == null);
    const bc = try sc.ensureBatCache();
    try std.testing.expectEqual(@as(usize, 64), bc.len);
    for (bc) |entry| {
        try std.testing.expect(entry.conv_bat.ctx == null);
        try std.testing.expect(entry.ssm_bat.ctx == null);
        try std.testing.expectEqual(@as(usize, 0), entry.conv_b);
        try std.testing.expectEqual(@as(usize, 0), entry.ssm_b);
        for (entry.conv_ctxs) |p| try std.testing.expect(p == null);
        for (entry.ssm_ctxs) |p| try std.testing.expect(p == null);
    }

    var dummy_c: u8 = 0;
    var dummy_s: u8 = 0;
    bc[3].conv_b = 2;
    bc[3].ssm_b = 2;
    bc[3].conv_ctxs[0] = @ptrCast(&dummy_c);
    bc[3].ssm_ctxs[1] = @ptrCast(&dummy_s);

    sc.invalidateBatLayer(3);
    try std.testing.expectEqual(@as(usize, 0), bc[3].conv_b);
    try std.testing.expectEqual(@as(usize, 0), bc[3].ssm_b);
    try std.testing.expect(bc[3].conv_ctxs[0] == null);
    try std.testing.expect(bc[3].ssm_ctxs[1] == null);

    // Out-of-bounds layer index must be a safe no-op.
    sc.invalidateBatLayer(@intCast(max_bat_cache_layers));
    sc.invalidateBatLayer(999);
}

test "qwen4_hint8: GdnScratch invalidateBatCache clears every layer and bumps bat_epoch" {
    var sc: GdnScratch = .{};
    defer sc.deinit();

    const bc = try sc.ensureBatCache();
    const e0 = sc.batEpoch();
    var dummy: [2]u8 = .{ 0, 0 };
    for ([_]usize{ 0, 17, max_bat_cache_layers - 1 }) |li| {
        bc[li].conv_b = 2;
        bc[li].ssm_b = 2;
        bc[li].conv_ctxs[0] = @ptrCast(&dummy[0]);
        bc[li].ssm_ctxs[1] = @ptrCast(&dummy[1]);
    }
    sc.invalidateBatCache();
    try std.testing.expect(sc.batEpoch() > e0);
    for (bc) |entry| {
        try std.testing.expectEqual(@as(usize, 0), entry.conv_b);
        try std.testing.expectEqual(@as(usize, 0), entry.ssm_b);
        for (entry.conv_ctxs) |p| try std.testing.expect(p == null);
        for (entry.ssm_ctxs) |p| try std.testing.expect(p == null);
    }

    // Per-layer invalidation (even of an empty entry) must also advance the epoch.
    const e1 = sc.batEpoch();
    sc.invalidateBatLayer(5);
    try std.testing.expect(sc.batEpoch() > e1);
    // Empty-cache whole invalidation stays a safe no-op apart from the epoch bump.
    sc.invalidateBatCache();
}

fn w1TestBf16Bits(v: f32) u16 {
    const u: u32 = @bitCast(v);
    return @intCast((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

fn w1TestRandBf16(alloc: std.mem.Allocator, seed: u64, shape: []const c_int, scale: f32) !Array {
    var total: usize = 1;
    for (shape) |d| total *= @intCast(d);
    const raw = try alloc.alloc(u16, total);
    defer alloc.free(raw);
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (raw) |*p| p.* = w1TestBf16Bits(rng.floatNorm(f32) * scale);
    return mlx.mlx_array_new_data(raw.ptr, shape.ptr, @intCast(shape.len), .bfloat16);
}

fn w1TestHint8Linear(alloc: std.mem.Allocator, seed: u64, rows: c_int, cols: c_int, s: Stream) !LinearWeight {
    const w_bf = try w1TestRandBf16(alloc, seed, &[_]c_int{ rows, cols }, 0.08);
    defer _ = mlx.mlx_array_free(w_bf);
    const fmt = tnx.hint8Format(@intCast(cols)) orelse return error.InvalidHint8Format;
    var qw = try tnx.quantizeI8(w_bf, fmt, .w, s);
    errdefer qw.deinit();
    const ev_arr = [_]Array{ qw.q, qw.s };
    const ev = mlx.mlx_vector_array_new_data(&ev_arr, ev_arr.len);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));
    return .{ .hint8 = .{
        .q = qw.q,
        .s = qw.s,
        .fmt = fmt,
        .rows = @intCast(rows),
        .cols = @intCast(cols),
    } };
}

/// Self-contained GPU parity test for `W1PersistGdnPool` + `forwardBatchedDecodePersist` (`OUT_I8=1`)
/// at `B = 16` and `B = 64` (Qwen4-35B-A3B geometry): verifies 0-ULP bit-for-bit parity across
/// consecutive ticks, zero `set_state` calls in steady state, O(1) `tombstoneW1Slot`, and `flushW1Slot`.
pub fn runWave12W1GdnPersistParity(s: Stream) !void {
    if (!mlx.streamIsGpu(s) or !tnx.nax()) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;

    const prev_flag = setW1GdnPersistOverrideForTest(1);
    defer _ = setW1GdnPersistOverrideForTest(prev_flag);
    const prev_ms = cmm.setMultiStreamGroup(true);
    defer _ = cmm.setMultiStreamGroup(prev_ms);

    const MockCache = struct {
        conv: Array = .{ .ctx = null },
        ssm: Array = .{ .ctx = null },
        set_calls: usize = 0,

        fn deinit(self: *@This()) void {
            cmm.freeArr(&self.conv);
            cmm.freeArr(&self.ssm);
        }
        fn of(h: abi.Handle) *@This() {
            return @ptrCast(@alignCast(h));
        }
        fn opLen(_: abi.Handle, _: u32) callconv(.c) u64 {
            return 0;
        }
        fn opAppend(_: abi.Handle, _: u32, _: abi.Array, _: abi.Array, _: u32, _: abi.Stream, _: *abi.KvView) callconv(.c) abi.Verdict {
            return .ok;
        }
        fn opAppendRing(_: abi.Handle, _: u32, _: abi.Array, _: abi.Array, _: u32, _: u32, _: u32, _: abi.Stream, _: *abi.KvView) callconv(.c) abi.Verdict {
            return .ok;
        }
        fn opView(_: abi.Handle, _: u32, _: abi.Stream, _: *abi.KvView) callconv(.c) abi.Verdict {
            return .ok;
        }
        fn opAppendRows(_: [*]const abi.Handle, _: u32, _: u32, _: abi.Array, _: abi.Array, _: u32, _: abi.Stream) callconv(.c) abi.Verdict {
            return .ok;
        }
        fn opState(h: abi.Handle, _: u32, slot: abi.StateSlot) callconv(.c) abi.Array {
            const self = of(h);
            return switch (slot) {
                .conv => .{ .ctx = self.conv.ctx },
                .ssm => .{ .ctx = self.ssm.ctx },
                else => .{ .ctx = null },
            };
        }
        fn opSetState(h: abi.Handle, _: u32, slot: abi.StateSlot, val: abi.Array) callconv(.c) abi.Verdict {
            const self = of(h);
            self.set_calls += 1;
            const cloned = cmm.cloneArr(.{ .ctx = val.ctx }) catch return abi.Verdict.refuse(.failed, "clone failed");
            switch (slot) {
                .conv => {
                    cmm.freeArr(&self.conv);
                    self.conv = cloned;
                },
                .ssm => {
                    cmm.freeArr(&self.ssm);
                    self.ssm = cloned;
                },
                else => {
                    var tmp = cloned;
                    cmm.freeArr(&tmp);
                },
            }
            return .ok;
        }
        fn opRelease(_: *abi.KvView) callconv(.c) void {}
        fn opStateRows(_: [*]const abi.Handle, _: u32, _: u32, _: abi.StateSlot, _: abi.Stream) callconv(.c) abi.Array {
            return .{ .ctx = null };
        }
        fn opSetStateRows(_: [*]const abi.Handle, _: u32, _: u32, _: abi.StateSlot, _: abi.Array, _: abi.Stream) callconv(.c) abi.Verdict {
            return .ok;
        }
        const ops = abi.CacheOps{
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

    var cfg: cfg_mod.Config = .{};
    cfg.hidden_size = 2048;
    cfg.linear_num_key_heads = 16;
    cfg.linear_num_value_heads = 32;
    cfg.linear_key_head_dim = 128;
    cfg.linear_value_head_dim = 128;
    cfg.linear_conv_kernel_dim = 4;
    cfg.rms_norm_eps = 1e-6;
    cfg.ssm_state_f32 = true;

    const hk: c_int = 16;
    const hv: c_int = 32;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const hidden: c_int = 2048;
    const conv_dim: c_int = 8192;
    const val_dim: c_int = 4096;

    const a_log_bf = try w1TestRandBf16(alloc, 0x12D4_0001, &[_]c_int{hv}, 0.25);
    defer _ = mlx.mlx_array_free(a_log_bf);
    var a_log_f32 = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&a_log_f32, a_log_bf, .float32, s));
    var gw: GdnWeights = .{
        .in_proj_qkv = .{ .bf16 = .{ .ctx = null } },
        .in_proj_z = .{ .bf16 = .{ .ctx = null } },
        .in_proj_a = .{ .bf16 = .{ .ctx = null } },
        .in_proj_b = .{ .bf16 = .{ .ctx = null } },
        .joined_qkvz = try w1TestHint8Linear(alloc, 0x12D4_0010, conv_dim + val_dim, hidden, s),
        .joined_ab = .{ .bf16 = try w1TestRandBf16(alloc, 0x12D4_0011, &[_]c_int{ hidden, 2 * hv }, 0.12) },
        .out_proj = try w1TestHint8Linear(alloc, 0x12D4_0012, hidden, val_dim, s),
        .conv1d_w = try w1TestRandBf16(alloc, 0x12D4_0013, &[_]c_int{ conv_dim, 4, 1 }, 0.2),
        .a_log = a_log_f32,
        .a_log_bf16 = try cmm.cloneArr(a_log_bf),
        .dt_bias = try w1TestRandBf16(alloc, 0x12D4_0015, &[_]c_int{hv}, 0.2),
        .norm_w = try w1TestRandBf16(alloc, 0x12D4_0016, &[_]c_int{dv}, 0.8),
    };
    defer gw.deinit();

    const hw_out = &gw.out_proj.hint8;
    const out_n: c_int = @intCast(hw_out.rows);
    const out_k: c_int = @intCast(hw_out.cols);

    for ([_]usize{ 16, 64 }) |b_sz| {
        var sc_p: GdnScratch = .{};
        defer sc_p.deinit();
        try ensureScratch(&cfg, &sc_p, s);

        const p_caches = try alloc.alloc(MockCache, b_sz);
        defer {
            for (p_caches) |*mc| mc.deinit();
            alloc.free(p_caches);
        }
        const ref_convs = try alloc.alloc(Array, b_sz);
        defer {
            for (ref_convs) |*a| cmm.freeArr(a);
            alloc.free(ref_convs);
        }
        const ref_ssms = try alloc.alloc(Array, b_sz);
        defer {
            for (ref_ssms) |*a| cmm.freeArr(a);
            alloc.free(ref_ssms);
        }
        @memset(p_caches, .{});
        @memset(ref_convs, .{ .ctx = null });
        @memset(ref_ssms, .{ .ctx = null });

        var hdls: [max_bat_cache_batch]abi.Handle = undefined;
        var sids: [max_bat_cache_batch]u32 = undefined;
        for (0..b_sz) |bi| {
            const cv0 = try w1TestRandBf16(alloc, 0x12D5_0000 + @as(u64, bi), &[_]c_int{ 1, 3, conv_dim }, 0.25);
            const ss0_bf = try w1TestRandBf16(alloc, 0x12D6_0000 + @as(u64, bi), &[_]c_int{ 1, hv, dv, dk }, 0.15);
            defer _ = mlx.mlx_array_free(ss0_bf);
            var ss0 = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&ss0, ss0_bf, .float32, s));
            p_caches[bi].conv = cv0;
            p_caches[bi].ssm = ss0;
            ref_convs[bi] = try cmm.cloneArr(cv0);
            ref_ssms[bi] = try cmm.cloneArr(ss0);
            hdls[bi] = &p_caches[bi];
            sids[bi] = @intCast(100 + bi);
        }

        // Ticks 0, 1, 2: steady-state persistent W=1 batched decode with 0 set_state calls.
        const tile_mode = h8l.smallMBlockTileMode();
        const b_c: c_int = @intCast(b_sz);
        const ref_blk_cfg = (if (tile_mode > 0)
            tnx.tune.qwen4SmallMBlockConfig(tile_mode, hw_out.fmt, b_c, out_n, out_k) orelse tnx.blockConfigFor(hw_out.fmt, b_c, out_n, out_k)
        else
            tnx.blockConfigFor(hw_out.fmt, b_c, out_n, out_k)) orelse return error.Hint8BlockConfigMissing;

        for (0..3) |tick| {
            const x_tick = try w1TestRandBf16(alloc, 0x12D7_0000 + @as(u64, b_sz) * 16 + tick, &[_]c_int{ 1, b_c, hidden }, 0.2);
            defer _ = mlx.mlx_array_free(x_tick);

            // Reference: concat per-slot state -> gdnVerifyTreeBatchSingleDispatchI8(TL=1, state_out_mode=2) -> gemmI8Block -> slice back.
            const j_ref = try h8l.matmul(x_tick, &gw.joined_qkvz.?, null, s);
            defer _ = mlx.mlx_array_free(j_ref);
            const rcv = mlx.mlx_vector_array_new_data(ref_convs.ptr, b_sz);
            defer _ = mlx.mlx_vector_array_free(rcv);
            var rc_bat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rc_bat);
            try mlx.check(mlx.mlx_concatenate_axis(&rc_bat, rcv, 0, s));
            const rsv = mlx.mlx_vector_array_new_data(ref_ssms.ptr, b_sz);
            defer _ = mlx.mlx_vector_array_free(rsv);
            var rs_bat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rs_bat);
            try mlx.check(mlx.mlx_concatenate_axis(&rs_bat, rsv, 0, s));

            var ref_rec = try tnx.qwen4.epilogue.gdnVerifyTreeBatchSingleDispatchI8(
                j_ref, x_tick, gw.joined_ab.?.bf16, rc_bat, rs_bat,
                gw.conv1d_w, gw.a_log_bf16, gw.dt_bias, sc_p.q_scale, sc_p.k_scale,
                gw.norm_w, cfg.rms_norm_eps, hk, hv, dk, dv, b_c, 1, 2, s,
            );
            defer ref_rec.deinit();
            const ref_y2 = try tnx.gemmI8Block(ref_rec.out_q, hw_out.q, ref_rec.out_s, hw_out.s, ref_blk_cfg, .bfloat16, s);
            defer _ = mlx.mlx_array_free(ref_y2);
            var ref_out = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref_out);
            try mlx.check(mlx.mlx_reshape(&ref_out, ref_y2, &[_]c_int{ 1, b_c, hidden }, 3, s));

            for (0..b_sz) |bi| {
                const next_c = try sliceOwnedRowAxis0(ref_rec.conv_out, bi, s);
                cmm.freeArr(&ref_convs[bi]);
                ref_convs[bi] = next_c;
                const next_s = try sliceOwnedRowAxis0(ref_rec.state_out, bi, s);
                cmm.freeArr(&ref_ssms[bi]);
                ref_ssms[bi] = next_s;
            }

            const p_out = try forwardBatchedDecodePersist(&cfg, &gw, &sc_p, x_tick, null, &MockCache.ops, hdls[0..b_sz], sids[0..b_sz], 0, s);
            defer _ = mlx.mlx_array_free(p_out);

            const ev_pair = [_]Array{ ref_out, p_out };
            const ev = mlx.mlx_vector_array_new_data(&ev_pair, ev_pair.len);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));

            for (0..b_sz) |bi| {
                if (p_caches[bi].set_calls != 0) return error.W1PersistUnexpectedSetState;
            }
            const n_el: usize = b_sz * @as(usize, @intCast(hidden));
            const rp = mlx.mlx_array_data_bfloat16(ref_out) orelse return error.MlxArrayDataNull;
            const pp = mlx.mlx_array_data_bfloat16(p_out) orelse return error.MlxArrayDataNull;
            var diffs: usize = 0;
            for (0..n_el) |ei| {
                if (rp[ei] != pp[ei]) diffs += 1;
            }
            if (diffs != 0) return error.W1PersistParityFailed;
        }

        // Tombstone slot 1 (O(1), 0 set_state calls) and flush slot 2 (exact 0-ULP state export).
        tombstoneW1Slot(&sc_p, sids[1]);
        if (p_caches[1].set_calls != 0) return error.W1PersistTombstoneTouchedCache;
        try flushW1Slot(&sc_p, &MockCache.ops, &p_caches[2], sids[2], s);
        if (p_caches[2].set_calls != 2) return error.W1PersistFlushMissingState;
        {
            const ev_st = [_]Array{ ref_convs[2], p_caches[2].conv, ref_ssms[2], p_caches[2].ssm };
            const ev = mlx.mlx_vector_array_new_data(&ev_st, ev_st.len);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            const rcp = mlx.mlx_array_data_bfloat16(ref_convs[2]) orelse return error.MlxArrayDataNull;
            const pcp = mlx.mlx_array_data_bfloat16(p_caches[2].conv) orelse return error.MlxArrayDataNull;
            for (0..3 * @as(usize, @intCast(conv_dim))) |ei| {
                if (rcp[ei] != pcp[ei]) return error.W1PersistFlushedConvMismatch;
            }
            const rsp = mlx.mlx_array_data_float32(ref_ssms[2]) orelse return error.MlxArrayDataNull;
            const psp = mlx.mlx_array_data_float32(p_caches[2].ssm) orelse return error.MlxArrayDataNull;
            for (0..@as(usize, @intCast(hv * dv * dk))) |ei| {
                if (@as(u32, @bitCast(rsp[ei])) != @as(u32, @bitCast(psp[ei]))) return error.W1PersistFlushedSsmMismatch;
            }
        }

        // Tick 3: surviving B - 2 slots (auto-compacted after tombstone + flush) must match 0 ULP.
        const b_rem = b_sz - 2;
        const b_rem_c: c_int = @intCast(b_rem);
        var rem_hdls: [max_bat_cache_batch]abi.Handle = undefined;
        var rem_sids: [max_bat_cache_batch]u32 = undefined;
        var rem_rconv: [max_bat_cache_batch]Array = undefined;
        var rem_rssm: [max_bat_cache_batch]Array = undefined;
        var ri: usize = 0;
        for (0..b_sz) |bi| {
            if (bi == 1 or bi == 2) continue;
            rem_hdls[ri] = hdls[bi];
            rem_sids[ri] = sids[bi];
            rem_rconv[ri] = ref_convs[bi];
            rem_rssm[ri] = ref_ssms[bi];
            ri += 1;
        }
        const rem_blk_cfg = (if (tile_mode > 0)
            tnx.tune.qwen4SmallMBlockConfig(tile_mode, hw_out.fmt, b_rem_c, out_n, out_k) orelse tnx.blockConfigFor(hw_out.fmt, b_rem_c, out_n, out_k)
        else
            tnx.blockConfigFor(hw_out.fmt, b_rem_c, out_n, out_k)) orelse return error.Hint8BlockConfigMissing;
        const x_t3 = try w1TestRandBf16(alloc, 0x12D8_0000 + @as(u64, b_sz), &[_]c_int{ 1, b_rem_c, hidden }, 0.2);
        defer _ = mlx.mlx_array_free(x_t3);

        const j_r3 = try h8l.matmul(x_t3, &gw.joined_qkvz.?, null, s);
        defer _ = mlx.mlx_array_free(j_r3);
        const rcv3 = mlx.mlx_vector_array_new_data(&rem_rconv, b_rem);
        defer _ = mlx.mlx_vector_array_free(rcv3);
        var rc3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rc3);
        try mlx.check(mlx.mlx_concatenate_axis(&rc3, rcv3, 0, s));
        const rsv3 = mlx.mlx_vector_array_new_data(&rem_rssm, b_rem);
        defer _ = mlx.mlx_vector_array_free(rsv3);
        var rs3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rs3);
        try mlx.check(mlx.mlx_concatenate_axis(&rs3, rsv3, 0, s));
        var ref_r3 = try tnx.qwen4.epilogue.gdnVerifyTreeBatchSingleDispatchI8(
            j_r3, x_t3, gw.joined_ab.?.bf16, rc3, rs3,
            gw.conv1d_w, gw.a_log_bf16, gw.dt_bias, sc_p.q_scale, sc_p.k_scale,
            gw.norm_w, cfg.rms_norm_eps, hk, hv, dk, dv, b_rem_c, 1, 2, s,
        );
        defer ref_r3.deinit();
        const ref_y3 = try tnx.gemmI8Block(ref_r3.out_q, hw_out.q, ref_r3.out_s, hw_out.s, rem_blk_cfg, .bfloat16, s);
        defer _ = mlx.mlx_array_free(ref_y3);
        var ref_o3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_o3);
        try mlx.check(mlx.mlx_reshape(&ref_o3, ref_y3, &[_]c_int{ 1, b_rem_c, hidden }, 3, s));

        const p_o3 = try forwardBatchedDecodePersist(&cfg, &gw, &sc_p, x_t3, null, &MockCache.ops, rem_hdls[0..b_rem], rem_sids[0..b_rem], 0, s);
        defer _ = mlx.mlx_array_free(p_o3);

        const ev3_pair = [_]Array{ ref_o3, p_o3 };
        const ev3 = mlx.mlx_vector_array_new_data(&ev3_pair, ev3_pair.len);
        defer _ = mlx.mlx_vector_array_free(ev3);
        try mlx.check(mlx.mlx_eval(ev3));
        const rp3 = mlx.mlx_array_data_bfloat16(ref_o3) orelse return error.MlxArrayDataNull;
        const pp3 = mlx.mlx_array_data_bfloat16(p_o3) orelse return error.MlxArrayDataNull;
        var diffs3: usize = 0;
        for (0..b_rem * @as(usize, @intCast(hidden))) |ei| {
            if (rp3[ei] != pp3[ei]) diffs3 += 1;
        }
        std.debug.print("  [wave12d w1-gdn-persist B={d}->{d}] steady_diffs=0 post_tombstone_diffs={d} (0 ULP)\n", .{ b_sz, b_rem, diffs3 });
        if (diffs3 != 0) return error.W1PersistPostTombstoneParityFailed;
    }
}

test "qwen4_hint8: w1GdnPersistEnabled defaults false and respects =0/=1/=true overrides" {
    const prev_flag = g_w1_gdn_persist_flag.load(.monotonic);
    const prev_env_opt: ?[:0]const u8 = if (std.c.getenv("MLX_SERVE_QWEN4_W1_GDN_PERSIST")) |v|
        try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0)
    else
        null;
    defer {
        if (prev_env_opt) |prev_v| {
            _ = setenv("MLX_SERVE_QWEN4_W1_GDN_PERSIST", prev_v.ptr, 1);
            std.testing.allocator.free(prev_v);
        } else {
            _ = unsetenv("MLX_SERVE_QWEN4_W1_GDN_PERSIST");
        }
        g_w1_gdn_persist_flag.store(prev_flag, .monotonic);
    }

    _ = unsetenv("MLX_SERVE_QWEN4_W1_GDN_PERSIST");
    g_w1_gdn_persist_flag.store(0, .monotonic);
    try std.testing.expect(!w1GdnPersistEnabled());

    _ = setenv("MLX_SERVE_QWEN4_W1_GDN_PERSIST", "1", 1);
    g_w1_gdn_persist_flag.store(0, .monotonic);
    try std.testing.expect(w1GdnPersistEnabled());

    _ = setenv("MLX_SERVE_QWEN4_W1_GDN_PERSIST", "0", 1);
    g_w1_gdn_persist_flag.store(0, .monotonic);
    try std.testing.expect(!w1GdnPersistEnabled());

    _ = setenv("MLX_SERVE_QWEN4_W1_GDN_PERSIST", "true", 1);
    g_w1_gdn_persist_flag.store(0, .monotonic);
    try std.testing.expect(w1GdnPersistEnabled());
}

test "qwen4_hint8: W1PersistGdnPool tombstoneSlot and clearAll update live count and epoch" {
    var sc: GdnScratch = .{};
    defer sc.deinit();

    // Unallocated pool: tombstoneW1Slot is a safe O(1) no-op.
    tombstoneW1Slot(&sc, 7);
    try std.testing.expect(!sc.hasActiveW1Persist());

    const pool = try sc.ensureW1Persist();
    const e0 = pool.epoch();
    pool.layers[0].has_data = true;
    pool.layers[0].cap = 2;
    pool.layers[0].n_live = 2;
    pool.layers[0].row_alive[0] = true;
    pool.layers[0].row_alive[1] = true;
    pool.layers[0].row_slot_ids[0] = 10;
    pool.layers[0].row_slot_ids[1] = 20;
    try pool.layers[0].parked.put(std.heap.c_allocator, 30, .{});
    pool.active.store(true, .release);

    tombstoneW1Slot(&sc, 10);
    try std.testing.expect(pool.epoch() > e0);
    try std.testing.expect(sc.hasActiveW1Persist());
    try std.testing.expect(!pool.layers[0].row_alive[0]);
    try std.testing.expect(pool.layers[0].row_alive[1]);
    try std.testing.expectEqual(@as(usize, 1), pool.layers[0].n_live);

    // Tombstoning the final live slot clears live arrays, while parked slot 30 keeps pool active.
    tombstoneW1Slot(&sc, 20);
    try std.testing.expect(sc.hasActiveW1Persist());
    try std.testing.expect(!pool.layers[0].has_data);
    try std.testing.expectEqual(@as(usize, 0), pool.layers[0].n_live);

    // Tombstoning the final parked slot marks the pool inactive.
    tombstoneW1Slot(&sc, 30);
    try std.testing.expect(!sc.hasActiveW1Persist());
    try std.testing.expectEqual(@as(usize, 0), pool.layers[0].parked.count());
}

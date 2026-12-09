//! Forward pass and per-slot PLE/QSA state management for Qwen4-35B-A3B.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const qk_norm_rope = kit.blocks.rope.qk_norm_rope;
const cmm = @import("common.zig");
const h8l = @import("hint8_linear.zig");
const h8m = @import("hint8_moe.zig");
const hc = @import("hc.zig");
const gdn = @import("gdn.zig");
const attn = @import("attn.zig");
const ple = @import("ple.zig");
const ple_table = @import("ple_table.zig");
const load_mod = @import("load.zig");
const mtp_mod = @import("mtp.zig");
const dflash2_mod = @import("dflash2.zig");

const Array = cmm.Array;

pub const SlotState = struct {
    ple_state: ple.PleSlotState = .{},
    qsa_layers: []attn.QsaSlotLayer,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, num_layers: usize) !SlotState {
        const ql = try allocator.alloc(attn.QsaSlotLayer, num_layers);
        @memset(ql, .{});
        return .{ .qsa_layers = ql, .allocator = allocator };
    }

    pub fn reset(self: *SlotState) void {
        self.ple_state.deinit();
        for (self.qsa_layers) |*q| q.deinit();
    }

    pub fn deinit(self: *SlotState) void {
        self.reset();
        self.allocator.free(self.qsa_layers);
    }
};

pub fn resolveIds(allocator: std.mem.Allocator, f: *const abi.Forward, s: cmm.Stream) !struct { arr: Array, host: []u32 } {
    const n: usize = f.rows;
    const tok_slice = f.tokens.slice();
    if (tok_slice.len == n) {
        const host = try allocator.alloc(u32, n);
        errdefer allocator.free(host);
        @memcpy(host, tok_slice);
        const arr = if (f.ids.ctx != null) blk_ids: {
            const ids_arr = try cmm.cloneArr(.{ .ctx = f.ids.ctx });
            defer _ = mlx.mlx_array_free(ids_arr);
            var ids_2d = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ids_2d);
            try mlx.check(mlx.mlx_reshape(&ids_2d, ids_arr, &[_]c_int{ 1, @intCast(n) }, 2, s));
            var ids_i32 = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(ids_i32);
            try mlx.check(mlx.mlx_astype(&ids_i32, ids_2d, .int32, s));
            break :blk_ids ids_i32;
        } else mlx.mlx_array_new_data(tok_slice.ptr, &[_]c_int{ 1, @intCast(n) }, 2, .uint32);
        return .{ .arr = arr, .host = host };
    }

    if (f.ids.ctx != null) {
        const ids_arr = try cmm.cloneArr(.{ .ctx = f.ids.ctx });
        errdefer _ = mlx.mlx_array_free(ids_arr);
        var ids_2d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ids_2d);
        try mlx.check(mlx.mlx_reshape(&ids_2d, ids_arr, &[_]c_int{ 1, @intCast(n) }, 2, s));
        var ids_i32 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(ids_i32);
        try mlx.check(mlx.mlx_astype(&ids_i32, ids_2d, .int32, s));
        var ids_c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ids_c);
        try mlx.check(mlx.mlx_contiguous(&ids_c, ids_i32, false, s));
        try mlx.check(mlx.mlx_array_eval(ids_c));
        const src = mlx.mlx_array_data_int32(ids_c) orelse return error.TokenIdsUnreadable;
        const host = try allocator.alloc(u32, n);
        for (0..n) |i| host[i] = @intCast(src[i]);
        _ = mlx.mlx_array_free(ids_arr);
        return .{ .arr = ids_i32, .host = host };
    }

    return error.InvalidTokenCount;
}

var async_prefill_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=async(default), 2=sync(0)
var roofline_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on(1), 2=off(default)
var g_ple_async_kick_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on('1'), 2=off(default)
var g_ple_timing_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on('1'), 2=off(default)
var g_mtp_observe_after_lm_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on('1'), 2=off(default)
var g_df2_async_prefill_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on('1'), 2=off(default)
var g_df2_no_flush_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on('1'), 2=off(default)
var g_prefill_eval_every: std.atomic.Value(i32) = .init(-2); // -2=unset, -1=use host f.eval_every, 0=off, >0=override
var g_batch_eval_every: std.atomic.Value(i32) = .init(-1);

fn batchEvalEvery() usize {
    const cached = g_batch_eval_every.load(.monotonic);
    if (cached >= 0) return @intCast(cached);
    const val: i32 = if (std.c.getenv("MLX_SERVE_QWEN4_BATCH_EVAL_EVERY")) |raw| blk: {
        const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseInt(i32, trimmed, 10) catch 1;
        break :blk @max(0, parsed);
    } else 1;
    g_batch_eval_every.store(val, .monotonic);
    return @intCast(val);
}

fn asyncPrefillEnabled() bool {
    const cached = async_prefill_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_ASYNC_PREFILL")) |v| v[0] != '0' else true;
    async_prefill_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

var g_decode_batch_rl_cnt: [17]std.atomic.Value(u32) = @splat(.init(0));

pub fn rooflineEnabled() bool {
    const cached = roofline_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_ROOFLINE")) |v|
        (v[0] != 0 and v[0] != '0')
    else if (std.c.getenv("QWEN4_ROOFLINE")) |v|
        (v[0] != 0 and v[0] != '0')
    else
        false;
    roofline_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

fn pleAsyncKickEnabled() bool {
    const cached = g_ple_async_kick_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_PLE_ASYNC_KICK")) |v| v[0] == '1' else false;
    g_ple_async_kick_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

fn pleTimingEnabled() bool {
    const cached = g_ple_timing_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_PLE_TIMING")) |v| v[0] == '1' else false;
    g_ple_timing_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

fn mtpObserveAfterLmEnabled() bool {
    const cached = g_mtp_observe_after_lm_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_MTP_OBSERVE_AFTER_LM")) |v| v[0] == '1' else false;
    g_mtp_observe_after_lm_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

fn df2AsyncPrefillEnabled() bool {
    const cached = g_df2_async_prefill_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_DF2_ASYNC_PREFILL")) |v| v[0] == '1' else false;
    g_df2_async_prefill_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

fn df2NoFlushEnabled() bool {
    if (!df2AsyncPrefillEnabled()) return false;
    const cached = g_df2_no_flush_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_DF2_NO_FLUSH")) |v| v[0] == '1' else false;
    g_df2_no_flush_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

fn appendDflash2Async(
    m: *load_mod.LoadedModel,
    ms: *mtp_mod.MtpSlotState,
    caps: []const Array,
    pos_off: c_int,
    pos_len: c_int,
) !void {
    const dw = &m.dflash2.?;
    const n_caps = dw.targetLayers().len;
    const ds = try ms.ensureDflash2(m.allocator, dw);
    try ds.appendContextWithFullLen(dw, caps[0..n_caps], @intCast(pos_off), @intCast(pos_len));
    const ev_df = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev_df);
    ds.appendEvalArrays(ev_df);
    if (mlx.mlx_vector_array_size(ev_df) > 0) try mlx.check(mlx.mlx_async_eval(ev_df));
    if (pos_off + pos_len > 0) {
        ms.last_pos = @intCast(pos_off + pos_len - 1);
        ms.has_last_stream = true;
    }
}

fn prefillEvalEvery(host_eval_every: u32) u32 {
    var cached = g_prefill_eval_every.load(.monotonic);
    if (cached == -2) {
        const val: i32 = if (std.c.getenv("MLX_SERVE_QWEN4_PREFILL_EVAL_EVERY")) |raw| blk: {
            const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            const parsed = std.fmt.parseInt(i32, trimmed, 10) catch -1;
            break :blk @max(-1, parsed);
        } else -1;
        g_prefill_eval_every.store(val, .monotonic);
        cached = val;
    }
    return if (cached >= 0) @intCast(cached) else host_eval_every;
}

pub fn rusageUs(ru: std.posix.rusage) f64 {
    const u_us = @as(f64, @floatFromInt(ru.utime.sec)) * 1_000_000.0 + @as(f64, @floatFromInt(ru.utime.usec));
    const s_us = @as(f64, @floatFromInt(ru.stime.sec)) * 1_000_000.0 + @as(f64, @floatFromInt(ru.stime.usec));
    return u_us + s_us;
}

pub fn monoNs() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, @intCast(ts.sec)) * 1_000_000_000 + @as(i64, @intCast(ts.nsec));
}

pub fn syncArr(arr: Array) void {
    if (arr.ctx == null) return;
    const ev = mlx.mlx_vector_array_new_value(arr);
    defer _ = mlx.mlx_vector_array_free(ev);
    mlx.check(mlx.mlx_eval(ev)) catch {};
}

pub fn syncArrs(arrs: []const Array) void {
    const ev = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev);
    for (arrs) |a| {
        if (a.ctx != null) _ = mlx.mlx_vector_array_append_value(ev, a);
    }
    if (mlx.mlx_vector_array_size(ev) > 0) mlx.check(mlx.mlx_eval(ev)) catch {};
}

pub fn forward(
    m: *load_mod.LoadedModel,
    slot: *SlotState,
    mtp_slot: ?*mtp_mod.MtpSlotState,
    f: *const abi.Forward,
    out: *abi.ForwardOut,
) !void {
    const s = m.s;
    const c = m.config;
    const cache_ops = f.cache_ops orelse return error.MissingCacheOps;
    if (f.caches.len == 0) return error.MissingCacheHandle;
    const cache = f.caches.slice()[0];
    const offset: c_int = if (f.positions.len > 0) @intCast(f.positions.slice()[0]) else 0;
    if (offset == 0) {
        slot.reset();
        if (mtp_slot) |ms| ms.reset();
    } else if (mtp_slot) |ms| {
        if (ms.open_verify) |*prev| {
            prev.deinit();
            ms.open_verify = null;
        }
    }

    try gdn.ensureScratch(c, &m.gdn_scratch, s);

    const resolved = try resolveIds(m.allocator, f, s);
    defer _ = mlx.mlx_array_free(resolved.arr);
    defer m.allocator.free(resolved.host);

    const batch: c_int = 1;
    const seq_len: c_int = @intCast(f.rows);
    const hc_cnt: c_int = @intCast(c.hc_count);

    const angles_opt: ?Array = if (c.head_dim == 256 and seq_len >= 1 and seq_len <= 32)
        try qk_norm_rope.ropeAngleRows(
            s,
            @intCast(c.rotaryDims()),
            .{ .value = c.rope_theta, .has_value = true },
            .{ .ctx = null },
            offset,
            seq_len,
            m.allocator,
            1.0,
            1.0,
        )
    else
        null;
    defer if (angles_opt) |ang| {
        _ = mlx.mlx_array_free(ang);
    };
    const eps_arr_opt: ?Array = if (m.gdn_scratch.eps_arr.ctx != null) m.gdn_scratch.eps_arr else null;

    // Embed token ids and tile across hc residual streams: [1, S, hc * hidden]
    var h = blk: {
        var flat_ids = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat_ids);
        try mlx.check(mlx.mlx_reshape(&flat_ids, resolved.arr, &[_]c_int{seq_len}, 1, s));
        var emb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(emb);
        try mlx.check(mlx.mlx_take_axis(&emb, m.embed_w, flat_ids, 0, s));
        var emb3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(emb3);
        try mlx.check(mlx.mlx_reshape(&emb3, emb, &[_]c_int{ batch, seq_len, @intCast(c.hidden_size) }, 3, s));
        var tiled = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(tiled);
        try mlx.check(mlx.mlx_tile(&tiled, emb3, &[_]c_int{ 1, 1, hc_cnt }, 3, s));
        break :blk tiled;
    };
    defer cmm.freeArr(&h);

    var pending: ?hc.HcPending = null;
    defer if (pending) |*pd| pd.deinit();

    const do_ple_timing = pleTimingEnabled();
    const fast_gather = ple.pleFastGatherEnabled();
    const PlePrefetchState = struct {
        allocator: std.mem.Allocator,
        hash: *const ple_table.NgramHash,
        table: *const ple_table.EmbeddedBf16Table,
        slot_state: *ple.PleSlotState,
        ids: []const u32,
        fast_gather: bool,
        do_timing: bool,
        out_u16: ?[]u16 = null,
        emb: Array = .{ .ctx = null },
        hash_ns: i64 = 0,
        gather_ns: i64 = 0,
        upload_ns: i64 = 0,
        thr_tot_ns: i64 = 0,
        err: ?anyerror = null,

        fn run(ctx: *@This()) void {
            const t_thr0 = if (ctx.do_timing) monoNs() else 0;
            var gt: ple.GatherTiming = .{};
            const buf = ple.gatherEmbeddingHostTimed(
                ctx.allocator,
                ctx.hash,
                ctx.table,
                ctx.slot_state,
                ctx.ids,
                ctx.fast_gather,
                if (ctx.do_timing) &gt else null,
            ) catch |e| {
                ctx.err = e;
                return;
            };
            ctx.hash_ns = gt.hash_ns;
            ctx.gather_ns = gt.gather_ns;
            if (ctx.fast_gather and ctx.ids.len >= 512) {
                const tu0 = if (ctx.do_timing) monoNs() else 0;
                ctx.emb = ple.prebuildEmbArray(buf, ctx.hash.n_heads, ctx.table.dim, 1, @intCast(ctx.ids.len));
                ctx.allocator.free(buf);
                if (ctx.do_timing) ctx.upload_ns = monoNs() - tu0;
            } else {
                ctx.out_u16 = buf;
            }
            if (ctx.do_timing) ctx.thr_tot_ns = monoNs() - t_thr0;
        }
    };
    var ple_prefetch: PlePrefetchState = .{
        .allocator = m.allocator,
        .hash = &m.ple_hash,
        .table = &m.ple_table,
        .slot_state = &slot.ple_state,
        .ids = resolved.host,
        .fast_gather = fast_gather,
        .do_timing = do_ple_timing,
    };
    var ple_thr: ?std.Thread = if (seq_len >= 512 and m.layers.len > 1 and m.layers[1].ple != null)
        std.Thread.spawn(.{}, PlePrefetchState.run, .{&ple_prefetch}) catch null
    else
        null;
    defer {
        if (ple_thr) |thr| thr.join();
        if (ple_prefetch.out_u16) |buf| m.allocator.free(buf);
        cmm.freeArr(&ple_prefetch.emb);
    }

    const do_rl = rooflineEnabled();
    const t_fwd_start = if (do_rl) monoNs() else 0;
    const ru_fwd_start = if (do_rl) std.posix.getrusage(0) else undefined;
    var ns_ple: i64 = 0;
    var ns_hc: i64 = 0;
    var ns_gdn: i64 = 0;
    var ns_attn: i64 = 0;
    var ns_moe: i64 = 0;
    var ns_lm: i64 = 0;
    var ns_eval: i64 = 0;

    var df2_caps: [dflash2_mod.max_target_layers]Array = @splat(.{ .ctx = null });
    defer for (&df2_caps) |*ca| cmm.freeArr(ca);
    const df2_active = (m.dflash2 != null and mtp_slot != null);
    const df2_tap_mode = if (df2_active) dflash2_mod.tapMode() else .mean;

    var qi: u32 = 0;
    for (m.layers, 0..) |*l, li| {
        const layer_u32: u32 = @intCast(li);
        if (l.ple) |*pw| {
            var ple_write_pend: ?hc.HcPending = null;
            defer if (ple_write_pend) |*pd| pd.deinit();
            if (pending) |pd| {
                if (ple.pleGpuV2Enabled() and batch == 1 and seq_len >= 64 and pw.joined_kv != null and c.ple_conv_kernel >= 2 and
                    !pd.hasDeferredMoe() and
                    mlx.mlx_array_dtype(pd.out) == .bfloat16 and mlx.mlx_array_dtype(pd.inj) == .bfloat16)
                {
                    ple_write_pend = pd;
                    pending = null;
                }
            }
            if (pending != null) {
                try hc.hcFlush(c, &h, batch, seq_len, &pending, s);
            }
            const ple_po_opt: ?Array = if (ple_write_pend) |pd| pd.out else null;
            const ple_pi_opt: ?Array = if (ple_write_pend) |pd| pd.inj else null;
            const tp0 = if (do_rl) monoNs() else 0;
            var ple_hash_ns: i64 = 0;
            var ple_gather_ns: i64 = 0;
            var ple_upload_ns: i64 = 0;
            var ple_thr_tot_ns: i64 = 0;
            var ple_join_wait_ns: i64 = 0;
            var ple_gpu_ns: i64 = 0;
            const next_h = if (ple_thr) |thr| blk_ple: {
                const tj0 = if (do_ple_timing) monoNs() else 0;
                thr.join();
                ple_thr = null;
                if (do_ple_timing) ple_join_wait_ns = monoNs() - tj0;
                if (ple_prefetch.err) |e| return e;
                ple_hash_ns = ple_prefetch.hash_ns;
                ple_gather_ns = ple_prefetch.gather_ns;
                ple_upload_ns = ple_prefetch.upload_ns;
                ple_thr_tot_ns = ple_prefetch.thr_tot_ns;
                if (ple_prefetch.emb.ctx != null) {
                    const emb_arr = ple_prefetch.emb;
                    ple_prefetch.emb = .{ .ctx = null };
                    defer _ = mlx.mlx_array_free(emb_arr);
                    const tg0 = if (do_ple_timing) monoNs() else 0;
                    const res_h = try ple.forwardWithEmbArrayPending(c, pw, &slot.ple_state, h, emb_arr, ple_po_opt, ple_pi_opt, m.ones_hidden, batch, seq_len, s);
                    if (do_ple_timing) {
                        syncArr(res_h);
                        ple_gpu_ns = monoNs() - tg0;
                    }
                    break :blk_ple res_h;
                }
                const host_u16 = ple_prefetch.out_u16 orelse unreachable;
                ple_prefetch.out_u16 = null;
                defer m.allocator.free(host_u16);
                const tu0 = if (do_ple_timing) monoNs() else 0;
                const emb_arr = ple.prebuildEmbArray(host_u16, m.ple_hash.n_heads, m.ple_table.dim, batch, seq_len);
                defer _ = mlx.mlx_array_free(emb_arr);
                if (do_ple_timing) ple_upload_ns = monoNs() - tu0;
                const tg0 = if (do_ple_timing) monoNs() else 0;
                const res_h = try ple.forwardWithEmbArrayPending(c, pw, &slot.ple_state, h, emb_arr, ple_po_opt, ple_pi_opt, m.ones_hidden, batch, seq_len, s);
                if (do_ple_timing) {
                    syncArr(res_h);
                    ple_gpu_ns = monoNs() - tg0;
                }
                break :blk_ple res_h;
            } else blk_sync_ple: {
                var gt: ple.GatherTiming = .{};
                const host_u16 = try ple.gatherEmbeddingHostTimed(
                    m.allocator,
                    &m.ple_hash,
                    &m.ple_table,
                    &slot.ple_state,
                    resolved.host,
                    fast_gather,
                    if (do_ple_timing) &gt else null,
                );
                defer m.allocator.free(host_u16);
                ple_hash_ns = gt.hash_ns;
                ple_gather_ns = gt.gather_ns;
                const tu0 = if (do_ple_timing) monoNs() else 0;
                const emb_arr = ple.prebuildEmbArray(host_u16, m.ple_hash.n_heads, m.ple_table.dim, batch, seq_len);
                defer _ = mlx.mlx_array_free(emb_arr);
                if (do_ple_timing) ple_upload_ns = monoNs() - tu0;
                const tg0 = if (do_ple_timing) monoNs() else 0;
                const res_h = try ple.forwardWithEmbArrayPending(c, pw, &slot.ple_state, h, emb_arr, ple_po_opt, ple_pi_opt, m.ones_hidden, batch, seq_len, s);
                if (do_ple_timing) {
                    syncArr(res_h);
                    ple_gpu_ns = monoNs() - tg0;
                }
                break :blk_sync_ple res_h;
            };
            if (do_rl) {
                if (!do_ple_timing) syncArr(next_h);
                ns_ple += monoNs() - tp0;
            }
            if (do_ple_timing) {
                const workers = ple_table.pleGatherWorkers();
                const hash_gather_ns = ple_hash_ns + ple_gather_ns;
                if (fast_gather) {
                    kit.log.info(
                        "[ple-timing] S={d} fast={any} workers={d} superpage={any} | gather_total_ms={d:.2} upload_ms={d:.2} thr_tot_ms={d:.2} join_wait_ms={d:.2} ple_gpu_ms={d:.2}\n",
                        .{
                            seq_len,
                            fast_gather,
                            workers,
                            m.ple_table.held_superpage,
                            @as(f64, @floatFromInt(hash_gather_ns)) / 1e6,
                            @as(f64, @floatFromInt(ple_upload_ns)) / 1e6,
                            @as(f64, @floatFromInt(ple_thr_tot_ns)) / 1e6,
                            @as(f64, @floatFromInt(ple_join_wait_ns)) / 1e6,
                            @as(f64, @floatFromInt(ple_gpu_ns)) / 1e6,
                        },
                    );
                } else {
                    kit.log.info(
                        "[ple-timing] S={d} fast={any} workers={d} superpage={any} | hash_ms={d:.2} gather_ms={d:.2} hash_gather_ms={d:.2} upload_ms={d:.2} thr_tot_ms={d:.2} join_wait_ms={d:.2} ple_gpu_ms={d:.2}\n",
                        .{
                            seq_len,
                            fast_gather,
                            workers,
                            m.ple_table.held_superpage,
                            @as(f64, @floatFromInt(ple_hash_ns)) / 1e6,
                            @as(f64, @floatFromInt(ple_gather_ns)) / 1e6,
                            @as(f64, @floatFromInt(hash_gather_ns)) / 1e6,
                            @as(f64, @floatFromInt(ple_upload_ns)) / 1e6,
                            @as(f64, @floatFromInt(ple_thr_tot_ns)) / 1e6,
                            @as(f64, @floatFromInt(ple_join_wait_ns)) / 1e6,
                            @as(f64, @floatFromInt(ple_gpu_ns)) / 1e6,
                        },
                    );
                }
            }
            cmm.freeArr(&h);
            h = next_h;
        }

        // Attention/GDN block under HC read/write (deferred write fused into next hc_mlp read when eligible).
        const thc_a0 = if (do_rl) monoNs() else 0;
        const is_df2_attn_tap = df2_active and df2_tap_mode == .attn_mix and m.dflash2.?.capturesLayer(layer_u32) != null;
        const skip_attn_mixed = hc.hcUpQuantNomixEnabled() and !is_df2_attn_tap and switch (l.attn) {
            .linear => false,
            .full => |*aw| attn.canSkipBf16Mixed(c, aw, batch, seq_len, s),
        };
        var pre_a = try hc.hcReadPendingWithQuantOpts(c, &h, &l.hc_attn, m.ones_hidden, batch, seq_len, &pending, true, skip_attn_mixed, s);
        defer pre_a.deinit();
        if (df2_active and df2_tap_mode == .attn_mix) {
            if (m.dflash2.?.capturesLayer(layer_u32)) |cap_idx| {
                df2_caps[cap_idx] = try cmm.cloneArr(pre_a.mixed);
            }
        }
        if (do_rl) {
            syncArr(if (pre_a.mixed.ctx != null) pre_a.mixed else pre_a.mixed_q);
            ns_hc += monoNs() - thc_a0;
        }
        const a_rot_opt: ?Array = if (pre_a.mixed_rot.ctx != null) pre_a.mixed_rot else null;
        const a_q_opt: ?Array = if (pre_a.mixed_q.ctx != null) pre_a.mixed_q else null;
        const a_s_opt: ?Array = if (pre_a.mixed_s.ctx != null) pre_a.mixed_s else null;
        const tat0 = if (do_rl) monoNs() else 0;
        const attn_out = switch (l.attn) {
            .linear => |*gw| blk_gd: {
                const go = try gdn.forwardWithPreQuant(c, gw, &m.gdn_scratch, pre_a.mixed, a_rot_opt, a_q_opt, a_s_opt, cache_ops, cache, layer_u32, batch, seq_len, s);
                if (do_rl) {
                    syncArr(go);
                    ns_gdn += monoNs() - tat0;
                }
                break :blk_gd go;
            },
            .full => |*aw| blk_full: {
                const ao = try attn.forwardWithPreQuant(c, aw, &slot.qsa_layers[li], pre_a.mixed, a_rot_opt, a_q_opt, a_s_opt, cache_ops, cache, qi, offset, batch, seq_len, angles_opt, eps_arr_opt, s);
                if (do_rl) {
                    syncArr(ao);
                    ns_attn += monoNs() - tat0;
                }
                qi += 1;
                break :blk_full ao;
            },
        };
        defer _ = mlx.mlx_array_free(attn_out);
        try hc.hcWriteOrDefer(c, &h, attn_out, pre_a.inj, batch, seq_len, &l.hc_mlp, &pending, s);

        // MoE block under HC read/write
        const thc_m0 = if (do_rl) monoNs() else 0;
        const is_df2_mlp_tap = df2_active and df2_tap_mode == .mlp_mix and m.dflash2.?.capturesLayer(layer_u32) != null;
        const skip_moe_mixed = hc.hcUpQuantNomixEnabled() and !is_df2_mlp_tap and h8m.canSkipBf16Mixed(c, &l.moe, batch, seq_len, s);
        var pre_m = try hc.hcReadPendingWithQuantOpts(c, &h, &l.hc_mlp, m.ones_hidden, batch, seq_len, &pending, true, skip_moe_mixed, s);
        defer pre_m.deinit();
        if (df2_active and df2_tap_mode == .mlp_mix) {
            if (m.dflash2.?.capturesLayer(layer_u32)) |cap_idx| {
                df2_caps[cap_idx] = try cmm.cloneArr(pre_m.mixed);
            }
        }
        if (do_rl) {
            syncArr(if (pre_m.mixed.ctx != null) pre_m.mixed else pre_m.mixed_q);
            ns_hc += monoNs() - thc_m0;
        }
        const m_rot_opt: ?Array = if (pre_m.mixed_rot.ctx != null) pre_m.mixed_rot else null;
        const m_q_opt: ?Array = if (pre_m.mixed_q.ctx != null) pre_m.mixed_q else null;
        const m_s_opt: ?Array = if (pre_m.mixed_s.ctx != null) pre_m.mixed_s else null;
        const next_no_ple = li + 1 < m.layers.len and m.layers[li + 1].ple == null;
        const df2_post_cap_idx: ?usize = if (df2_active and df2_tap_mode != .attn_mix and df2_tap_mode != .mlp_mix)
            m.dflash2.?.capturesLayer(layer_u32)
        else
            null;
        const defer_mode: h8m.MoeDeferMode = if (next_no_ple and (df2_post_cap_idx == null) and batch == 1 and seq_len >= 64)
            (if (hc.canFuseDet5Prefill(c, &m.layers[li + 1].hc_attn, seq_len))
                .det5
            else if (hc.moeHcFuseEnabled())
                .moe_f32
            else
                .none)
        else
            .none;
        const tmoe0 = if (do_rl) monoNs() else 0;
        var moe_out = try h8m.forwardLayerWithPreQuantDeferred(c, &l.moe, pre_m.mixed, m_rot_opt, m_q_opt, m_s_opt, @intCast(li), defer_mode, s);
        defer moe_out.deinit();
        if (do_rl) {
            switch (moe_out) {
                .merged => |arr| syncArr(arr),
                .deferred => |d| syncArrs(&[_]Array{ d.routed_f32, d.s_down, d.sg_logit }),
                .deferred_det5 => |d| syncArrs(&[_]Array{ d.det5.y_acc, d.det5.ht_key, d.det5.ht_val, d.det5.ovf_bloom, d.det5.ht_stat, d.s_down, d.sg_logit }),
            }
            ns_moe += monoNs() - tmoe0;
        }

        const eff_ev = prefillEvalEvery(f.eval_every);
        const has_eval = eff_ev > 0 and ((li + 1) % eff_ev == 0 or li + 1 == m.layers.len);
        const thcw0 = if (do_rl) monoNs() else 0;
        switch (moe_out) {
            .deferred_det5 => |d| {
                if (next_no_ple) {
                    try hc.hcWriteOrDeferDet5(c, &h, d.det5, d.s_down, d.sg_logit, pre_m.inj, batch, seq_len, &m.layers[li + 1].hc_attn, &pending, s);
                } else {
                    const m_tot = batch * seq_len;
                    const hidden_i: c_int = @intCast(c.hidden_size);
                    const merged_2d = try @import("turbonax").hint8_moe_fused.finalizeDetI32Det5Prepared(
                        d.det5.y_acc,
                        d.det5.ht_key,
                        d.det5.ht_val,
                        d.det5.ovf_bloom,
                        d.det5.ht_stat,
                        d.s_down,
                        d.sg_logit,
                        m_tot,
                        hidden_i,
                        .bfloat16,
                        s,
                    );
                    defer _ = mlx.mlx_array_free(merged_2d);
                    var merged_3d = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(merged_3d);
                    try mlx.check(mlx.mlx_reshape(&merged_3d, merged_2d, &[_]c_int{ batch, seq_len, hidden_i }, 3, s));
                    const next_h = try hc.hcWrite(c, h, merged_3d, pre_m.inj, batch, seq_len, s);
                    cmm.freeArr(&h);
                    h = next_h;
                }
            },
            .deferred => |d| {
                if (next_no_ple) {
                    try hc.hcWriteOrDeferMoe(c, &h, d.routed_f32, d.s_down, d.sg_logit, pre_m.inj, batch, seq_len, &m.layers[li + 1].hc_attn, &pending, s);
                } else {
                    // Fallback if allow_moe_defer were ever true without next_no_ple
                    const m_tot = batch * seq_len;
                    const hidden_i: c_int = @intCast(c.hidden_size);
                    const merged_2d = try @import("turbonax").hint8_moe_fused.moeAddSharedGate(d.routed_f32, d.s_down, d.sg_logit, m_tot, hidden_i, .bfloat16, s);
                    defer _ = mlx.mlx_array_free(merged_2d);
                    var merged_3d = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(merged_3d);
                    try mlx.check(mlx.mlx_reshape(&merged_3d, merged_2d, &[_]c_int{ batch, seq_len, hidden_i }, 3, s));
                    const next_h = try hc.hcWrite(c, h, merged_3d, pre_m.inj, batch, seq_len, s);
                    cmm.freeArr(&h);
                    h = next_h;
                }
            },
            .merged => |mlp_out| {
                if (next_no_ple) {
                    try hc.hcWriteOrDefer(c, &h, mlp_out, pre_m.inj, batch, seq_len, &m.layers[li + 1].hc_attn, &pending, s);
                } else if (li + 1 < m.layers.len and
                    m.layers[li + 1].ple != null and
                    ple.pleGpuV2Enabled() and
                    batch == 1 and
                    seq_len >= 64 and
                    m.layers[li + 1].ple.?.joined_kv != null and
                    c.ple_conv_kernel >= 2 and
                    mlx.mlx_array_dtype(h) == .bfloat16 and
                    mlx.mlx_array_dtype(mlp_out) == .bfloat16 and
                    mlx.mlx_array_dtype(pre_m.inj) == .bfloat16)
                {
                    std.debug.assert(pending == null);
                    var p_out = try cmm.cloneArr(mlp_out);
                    errdefer cmm.freeArr(&p_out);
                    const p_inj = try cmm.cloneArr(pre_m.inj);
                    pending = .{ .out = p_out, .inj = p_inj };
                } else {
                    const next_h = try hc.hcWrite(c, h, mlp_out, pre_m.inj, batch, seq_len, s);
                    cmm.freeArr(&h);
                    h = next_h;
                }
            },
        }
        if (do_rl) ns_hc += monoNs() - thcw0;
        if (df2_post_cap_idx) |cap_idx| {
            const win_c: c_int = if (df2_active) @intCast(m.dflash2.?.config.sliding_window) else 0;
            if (df2AsyncPrefillEnabled() and seq_len > win_c) {
                const t_lo: c_int = seq_len - win_c;
                const h_w: c_int = hc_cnt * @as(c_int, @intCast(c.hidden_size));
                const no_flush = df2NoFlushEnabled() and (pending == null or !pending.?.hasDeferredMoe());
                if (!no_flush and pending != null) {
                    try hc.hcFlush(c, &h, batch, seq_len, &pending, s);
                }
                var h_tail = mlx.mlx_array_new();
                defer cmm.freeArr(&h_tail);
                try mlx.check(mlx.mlx_slice(&h_tail, h, &[_]c_int{ 0, t_lo, 0 }, 3, &[_]c_int{ batch, seq_len, h_w }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                if (no_flush) {
                    if (pending) |pd| {
                        const osh = mlx.getShape(pd.out);
                        var out_tail = mlx.mlx_array_new();
                        errdefer cmm.freeArr(&out_tail);
                        try mlx.check(mlx.mlx_slice(&out_tail, pd.out, &[_]c_int{ 0, t_lo, 0 }, 3, &[_]c_int{ osh[0], seq_len, osh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));

                        const ish = mlx.getShape(pd.inj);
                        var inj_tail = mlx.mlx_array_new();
                        errdefer cmm.freeArr(&inj_tail);
                        try mlx.check(mlx.mlx_slice(&inj_tail, pd.inj, &[_]c_int{ 0, t_lo, 0, 0 }, 4, &[_]c_int{ ish[0], seq_len, ish[2], ish[3] }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));

                        var tmp_pend: ?hc.HcPending = .{
                            .out = out_tail,
                            .inj = inj_tail,
                            .moe_shared = .{ .ctx = null },
                            .moe_sg = .{ .ctx = null },
                        };
                        out_tail = .{ .ctx = null };
                        inj_tail = .{ .ctx = null };
                        defer if (tmp_pend) |*tpd| tpd.deinit();

                        try hc.hcFlush(c, &h_tail, batch, win_c, &tmp_pend, s);
                    }
                }
                df2_caps[cap_idx] = try dflash2_mod.tapHidden(h_tail, &m.mixer, m.ones_hidden, df2_tap_mode, c, s);
            } else {
                if (pending != null) try hc.hcFlush(c, &h, batch, seq_len, &pending, s);
                df2_caps[cap_idx] = try dflash2_mod.tapHidden(h, &m.mixer, m.ones_hidden, df2_tap_mode, c, s);
            }
        }

        const ple_kick = !do_rl and ple_thr != null and li + 1 < m.layers.len and m.layers[li + 1].ple != null and pleAsyncKickEnabled();
        if (has_eval or ple_kick) {
            const tev0 = if (do_rl) monoNs() else 0;
            if (pending) |pd| {
                var eval_buf: [9]Array = if (pd.hasDet5Pending())
                    .{ h, pd.inj, pd.moe_shared, pd.moe_sg, pd.det5_yacc, pd.det5_htk, pd.det5_htv, pd.det5_bloom, pd.det5_stat }
                else if (pd.moe_shared.ctx != null)
                    .{ h, pd.out, pd.inj, pd.moe_shared, pd.moe_sg, .{ .ctx = null }, .{ .ctx = null }, .{ .ctx = null }, .{ .ctx = null } }
                else
                    .{ h, pd.out, pd.inj, .{ .ctx = null }, .{ .ctx = null }, .{ .ctx = null }, .{ .ctx = null }, .{ .ctx = null }, .{ .ctx = null } };
                const eval_n: usize = if (pd.hasDet5Pending()) 9 else if (pd.moe_shared.ctx != null) 5 else 3;
                const ev = mlx.mlx_vector_array_new_data(&eval_buf, eval_n);
                defer _ = mlx.mlx_vector_array_free(ev);
                if (asyncPrefillEnabled()) {
                    try mlx.check(mlx.mlx_async_eval(ev));
                } else {
                    try mlx.check(mlx.mlx_eval(ev));
                }
            } else {
                const ev = mlx.mlx_vector_array_new_value(h);
                defer _ = mlx.mlx_vector_array_free(ev);
                if (asyncPrefillEnabled()) {
                    try mlx.check(mlx.mlx_async_eval(ev));
                } else {
                    try mlx.check(mlx.mlx_eval(ev));
                }
            }
            if (do_rl) ns_eval += monoNs() - tev0;
        }
    }

    try hc.hcFlush(c, &h, batch, seq_len, &pending, s);
    const df2_async = df2_active and df2AsyncPrefillEnabled();
    if (df2_active and !df2_async) {
        const dw = &m.dflash2.?;
        const n_caps = dw.targetLayers().len;
        const ds = try mtp_slot.?.ensureDflash2(m.allocator, dw);
        try ds.appendContext(dw, df2_caps[0..n_caps], @intCast(offset));
        const ev_df = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev_df);
        ds.appendEvalArrays(ev_df);
        if (mlx.mlx_vector_array_size(ev_df) > 0) try mlx.check(mlx.mlx_eval(ev_df));
        if (offset + seq_len > 0) {
            mtp_slot.?.last_pos = @intCast(offset + seq_len - 1);
            mtp_slot.?.has_last_stream = true;
        }
    }
    var deferred_h: Array = .{ .ctx = null };
    defer cmm.freeArr(&deferred_h);
    const mtp_active = (!df2_active and m.mtp != null and mtp_slot != null and mtp_mod.configuredDraftDepth() > 0);
    const can_defer_mtp = mtp_active and mtpObserveAfterLmEnabled() and f.logits == .last_row and !f.want_hidden and seq_len > 1;
    if (mtp_active and !can_defer_mtp) {
        if (m.mtp) |*mw| {
            try mtp_mod.observeTrunk(m, mw, mtp_slot.?, h, resolved.arr, offset, seq_len);
        }
    }

    var mixer_seq: c_int = seq_len;
    if (f.logits == .last_row and !f.want_hidden and seq_len > 1) {
        var last_h = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(last_h);
        try mlx.check(mlx.mlx_slice(&last_h, h, &[_]c_int{ 0, seq_len - 1, 0 }, 3, &[_]c_int{ batch, seq_len, hc_cnt * @as(c_int, @intCast(c.hidden_size)) }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        if (can_defer_mtp) {
            deferred_h = h;
        } else {
            cmm.freeArr(&h);
        }
        h = last_h;
        mixer_seq = 1;
    }

    var mix = try hc.hcReadPending(c, &h, &m.mixer, m.ones_hidden, batch, mixer_seq, &pending, s);
    defer mix.deinit();
    const final_h = mix.mixed; // [1, mixer_seq, hidden]

    if (f.want_hidden) {
        out.hidden = .{ .ctx = (try cmm.cloneArr(final_h)).ctx };
    }
    errdefer if (f.want_hidden) {
        var h_free: Array = .{ .ctx = out.hidden.ctx };
        cmm.freeArr(&h_free);
        out.hidden = .{ .ctx = null };
    };
    if (f.logits == .none) {
        if (df2_async) {
            try appendDflash2Async(m, mtp_slot.?, &df2_caps, offset, seq_len);
        }
        if (do_rl) {
            const wall_ns = @max(1, monoNs() - t_fwd_start);
            const wall_ms = @as(f64, @floatFromInt(wall_ns)) / 1e6;
            const cpu_ms = (rusageUs(std.posix.getrusage(0)) - rusageUs(ru_fwd_start)) / 1000.0;
            const cpu_pct = 100.0 * cpu_ms / wall_ms;
            const sf: f64 = @floatFromInt(seq_len);
            const gflops = sf * 5.65;
            const bytes_mb = sf * 0.25 + 2400.0;
            const phase: []const u8 = if (seq_len == 1) "decode" else if (seq_len <= 16) "verify" else "prefill";
            kit.log.info("[qwen4-roofline] phase={s} S={d} wall_ms={d:.2} encode_ms={d:.2} cpu_pct={d:.1} tflops={d:.2} gbs={d:.1} | hc={d:.2} gdn={d:.2} attn={d:.2} moe={d:.2} ple={d:.2} lm=0.00\n", .{
                phase,                                seq_len,                               wall_ms,                                @as(f64, @floatFromInt(ns_eval)) / 1e6, cpu_pct,                               gflops / wall_ms, bytes_mb / wall_ms,
                @as(f64, @floatFromInt(ns_hc)) / 1e6, @as(f64, @floatFromInt(ns_gdn)) / 1e6, @as(f64, @floatFromInt(ns_attn)) / 1e6, @as(f64, @floatFromInt(ns_moe)) / 1e6,  @as(f64, @floatFromInt(ns_ple)) / 1e6,
            });
        }
        return;
    }

    const head_in = if (f.logits == .last_row and mixer_seq > 1) blk: {
        var last = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(last);
        try mlx.check(mlx.mlx_slice(&last, final_h, &[_]c_int{ 0, mixer_seq - 1, 0 }, 3, &[_]c_int{ batch, mixer_seq, @intCast(c.hidden_size) }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        break :blk last;
    } else try cmm.cloneArr(final_h);
    defer _ = mlx.mlx_array_free(head_in);

    const tlm0 = if (do_rl) monoNs() else 0;
    const logits3 = try h8l.matmul(head_in, &m.lm_head, null, s);
    defer _ = mlx.mlx_array_free(logits3);

    const lsh = mlx.getShape(logits3);
    var logits2 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(logits2);
    try mlx.check(mlx.mlx_reshape(&logits2, logits3, &[_]c_int{ lsh[0] * lsh[1], lsh[2] }, 2, s));
    if (do_rl) {
        syncArr(logits2);
        ns_lm = monoNs() - tlm0;
    }
    if (deferred_h.ctx != null) {
        if (!do_rl) {
            var ev_lm = [_]Array{logits2};
            const ev_vec = mlx.mlx_vector_array_new_data(&ev_lm, 1);
            defer _ = mlx.mlx_vector_array_free(ev_vec);
            try mlx.check(mlx.mlx_async_eval(ev_vec));
        }
        if (m.mtp) |*mw| {
            try mtp_mod.observeTrunk(m, mw, mtp_slot.?, deferred_h, resolved.arr, offset, seq_len);
        }
    }
    if (df2_async) {
        if (!do_rl) {
            var ev_lm = [_]Array{logits2};
            const ev_vec = mlx.mlx_vector_array_new_data(&ev_lm, 1);
            defer _ = mlx.mlx_vector_array_free(ev_vec);
            try mlx.check(mlx.mlx_async_eval(ev_vec));
        }
        try appendDflash2Async(m, mtp_slot.?, &df2_caps, offset, seq_len);
    }
    if (do_rl) {
        const wall_ns = @max(1, monoNs() - t_fwd_start);
        const wall_ms = @as(f64, @floatFromInt(wall_ns)) / 1e6;
        const cpu_ms = (rusageUs(std.posix.getrusage(0)) - rusageUs(ru_fwd_start)) / 1000.0;
        const cpu_pct = 100.0 * cpu_ms / wall_ms;
        const sf: f64 = @floatFromInt(seq_len);
        const gflops = sf * 5.65 + 1.017;
        const bytes_mb = if (seq_len > 16) (sf * 0.25 + 2915.0) else 2915.0;
        const phase: []const u8 = if (seq_len == 1) "decode" else if (seq_len <= 16) "verify" else "prefill";
        kit.log.info("[qwen4-roofline] phase={s} S={d} wall_ms={d:.2} encode_ms={d:.2} cpu_pct={d:.1} tflops={d:.2} gbs={d:.1} | hc={d:.2} gdn={d:.2} attn={d:.2} moe={d:.2} ple={d:.2} lm={d:.2}\n", .{
            phase,                                seq_len,                               wall_ms,                                @as(f64, @floatFromInt(ns_eval)) / 1e6, cpu_pct,                               gflops / wall_ms,                     bytes_mb / wall_ms,
            @as(f64, @floatFromInt(ns_hc)) / 1e6, @as(f64, @floatFromInt(ns_gdn)) / 1e6, @as(f64, @floatFromInt(ns_attn)) / 1e6, @as(f64, @floatFromInt(ns_moe)) / 1e6,  @as(f64, @floatFromInt(ns_ple)) / 1e6, @as(f64, @floatFromInt(ns_lm)) / 1e6,
        });
    }
    out.logits = .{ .ctx = logits2.ctx };
}

/// Batched single-token decode forward over `B` concurrent slots (`f.mode == .batched_rows`, `f.rows == 1`).
pub fn forwardBatched(
    m: *load_mod.LoadedModel,
    slots: []*SlotState,
    mtp_slots: []?*mtp_mod.MtpSlotState,
    f: *const abi.Forward,
    out: *abi.ForwardOut,
) !void {
    const b_cnt = f.positions.len;
    if (b_cnt == 0 or b_cnt > 16 or slots.len != b_cnt or mtp_slots.len != b_cnt) return error.InvalidBatchSize;
    if (f.rows != 1) return error.InvalidBatchRows;
    const tok_slice = f.tokens.slice();
    if (tok_slice.len != b_cnt) return error.InvalidTokenCount;
    const cache_ops = f.cache_ops orelse return error.MissingCacheOps;
    if (f.caches.len < b_cnt) return error.MissingCacheHandle;
    const caches = f.caches.slice()[0..b_cnt];

    const s = m.s;
    const c = m.config;
    const b_c: c_int = @intCast(b_cnt);
    const hc_cnt: c_int = @intCast(c.hc_count);
    const pos_slice = f.positions.slice();

    try gdn.ensureScratch(c, &m.gdn_scratch, s);

    var off_buf: [16]c_int = undefined;
    var ple_buf: [16]*ple.PleSlotState = undefined;
    for (0..b_cnt) |bi| {
        off_buf[bi] = @intCast(pos_slice[bi]);
        if (off_buf[bi] == 0) {
            slots[bi].reset();
            if (mtp_slots[bi]) |ms| ms.reset();
        } else if (mtp_slots[bi]) |ms| {
            ms.reset();
        }
        ple_buf[bi] = &slots[bi].ple_state;
    }

    const eps_arr_opt: ?Array = if (m.gdn_scratch.eps_arr.ctx != null) m.gdn_scratch.eps_arr else null;
    const ids_arr = mlx.mlx_array_new_data(tok_slice.ptr, &[_]c_int{ 1, b_c }, 2, .uint32);
    defer _ = mlx.mlx_array_free(ids_arr);

    var h = blk: {
        var flat_ids = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat_ids);
        try mlx.check(mlx.mlx_reshape(&flat_ids, ids_arr, &[_]c_int{b_c}, 1, s));
        var emb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(emb);
        try mlx.check(mlx.mlx_take_axis(&emb, m.embed_w, flat_ids, 0, s));
        var emb3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(emb3);
        try mlx.check(mlx.mlx_reshape(&emb3, emb, &[_]c_int{ 1, b_c, @intCast(c.hidden_size) }, 3, s));
        var tiled = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(tiled);
        try mlx.check(mlx.mlx_tile(&tiled, emb3, &[_]c_int{ 1, 1, hc_cnt }, 3, s));
        break :blk tiled;
    };
    defer cmm.freeArr(&h);

    var pending: ?hc.HcPending = null;
    defer if (pending) |*pd| pd.deinit();

    const ev_every = batchEvalEvery();
    const do_rl = rooflineEnabled();
    const t_fwd_start: i64 = if (do_rl) monoNs() else 0;
    const ru_fwd_start: std.posix.rusage = if (do_rl) std.posix.getrusage(0) else undefined;
    var ns_ple: i64 = 0;
    var ns_hc: i64 = 0;
    var ns_gdn: i64 = 0;
    var ns_attn: i64 = 0;
    var ns_moe: i64 = 0;
    var ns_lm: i64 = 0;
    var qsa_buf: [16]*attn.QsaSlotLayer = undefined;
    var qi: u32 = 0;

    for (m.layers, 0..) |*l, li| {
        const layer_u32: u32 = @intCast(li);
        if (l.ple) |*pw| {
            const tp0 = if (do_rl) monoNs() else 0;
            try hc.hcFlush(c, &h, 1, b_c, &pending, s);
            const next_h = try ple.forwardBatched(m.allocator, c, &m.ple_hash, &m.ple_table, pw, ple_buf[0..b_cnt], h, tok_slice, m.ones_hidden, s);
            if (do_rl) {
                syncArr(next_h);
                ns_ple += monoNs() - tp0;
            }
            cmm.freeArr(&h);
            h = next_h;
        }

        const thc_a0 = if (do_rl) monoNs() else 0;
        var pre_a = try hc.hcReadPending(c, &h, &l.hc_attn, m.ones_hidden, 1, b_c, &pending, s);
        defer pre_a.deinit();
        if (do_rl) {
            syncArr(if (pre_a.mixed.ctx != null) pre_a.mixed else pre_a.mixed_q);
            ns_hc += monoNs() - thc_a0;
        }
        const a_rot_opt: ?Array = if (pre_a.mixed_rot.ctx != null) pre_a.mixed_rot else null;

        const tat0 = if (do_rl) monoNs() else 0;
        const attn_out = switch (l.attn) {
            .linear => |*gw| blk_gd: {
                const go = try gdn.forwardBatchedDecode(c, gw, &m.gdn_scratch, pre_a.mixed, a_rot_opt, cache_ops, caches, layer_u32, s);
                if (do_rl) {
                    syncArr(go);
                    ns_gdn += monoNs() - tat0;
                }
                break :blk_gd go;
            },
            .full => |*aw| blk_full: {
                for (0..b_cnt) |bi| qsa_buf[bi] = &slots[bi].qsa_layers[li];
                const ao = try attn.forwardBatchedDecode(m.allocator, c, aw, qsa_buf[0..b_cnt], pre_a.mixed, a_rot_opt, cache_ops, caches, qi, off_buf[0..b_cnt], eps_arr_opt, s);
                if (do_rl) {
                    syncArr(ao);
                    ns_attn += monoNs() - tat0;
                }
                qi += 1;
                break :blk_full ao;
            },
        };
        defer _ = mlx.mlx_array_free(attn_out);
        try hc.hcWriteOrDefer(c, &h, attn_out, pre_a.inj, 1, b_c, &l.hc_mlp, &pending, s);

        const thc_m0 = if (do_rl) monoNs() else 0;
        var pre_m = try hc.hcReadPending(c, &h, &l.hc_mlp, m.ones_hidden, 1, b_c, &pending, s);
        defer pre_m.deinit();
        if (do_rl) {
            syncArr(if (pre_m.mixed.ctx != null) pre_m.mixed else pre_m.mixed_q);
            ns_hc += monoNs() - thc_m0;
        }
        const m_rot_opt: ?Array = if (pre_m.mixed_rot.ctx != null) pre_m.mixed_rot else null;
        const tmoe0 = if (do_rl) monoNs() else 0;
        const mlp_out = try h8m.forwardLayerWithRot(c, &l.moe, pre_m.mixed, m_rot_opt, @intCast(li), s);
        defer _ = mlx.mlx_array_free(mlp_out);
        if (do_rl) {
            syncArr(mlp_out);
            ns_moe += monoNs() - tmoe0;
        }

        const thcw0 = if (do_rl) monoNs() else 0;
        if (li + 1 < m.layers.len and m.layers[li + 1].ple == null) {
            try hc.hcWriteOrDefer(c, &h, mlp_out, pre_m.inj, 1, b_c, &m.layers[li + 1].hc_attn, &pending, s);
        } else {
            const next_h = try hc.hcWrite(c, h, mlp_out, pre_m.inj, 1, b_c, s);
            cmm.freeArr(&h);
            h = next_h;
        }
        if (do_rl) ns_hc += monoNs() - thcw0;

        if (ev_every > 0 and li + 1 < m.layers.len and (li + 1) % ev_every == 0) {
            if (pending) |pd| {
                const eval_arr = [_]Array{ h, pd.out, pd.inj };
                const ev = mlx.mlx_vector_array_new_data(&eval_arr, eval_arr.len);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_async_eval(ev));
            } else {
                const ev = mlx.mlx_vector_array_new_value(h);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_async_eval(ev));
            }
        }
    }

    try hc.hcFlush(c, &h, 1, b_c, &pending, s);
    var mix = try hc.hcReadPending(c, &h, &m.mixer, m.ones_hidden, 1, b_c, &pending, s);
    defer mix.deinit();
    const final_h = mix.mixed; // [1, B, hidden]

    if (f.want_hidden) {
        var hid_out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(hid_out);
        try mlx.check(mlx.mlx_reshape(&hid_out, final_h, &[_]c_int{ b_c, 1, @intCast(c.hidden_size) }, 3, s));
        out.hidden = .{ .ctx = hid_out.ctx };
    }
    errdefer if (f.want_hidden) {
        var h_free: Array = .{ .ctx = out.hidden.ctx };
        cmm.freeArr(&h_free);
        out.hidden = .{ .ctx = null };
    };
    if (f.logits == .none) return;

    const tlm0 = if (do_rl) monoNs() else 0;
    const logits3 = try h8l.matmul(final_h, &m.lm_head, null, s);
    defer _ = mlx.mlx_array_free(logits3);
    const lsh = mlx.getShape(logits3);
    var logits2 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(logits2);
    try mlx.check(mlx.mlx_reshape(&logits2, logits3, &[_]c_int{ lsh[1], lsh[2] }, 2, s));
    if (do_rl) {
        syncArr(logits2);
        ns_lm = monoNs() - tlm0;
        const seen = g_decode_batch_rl_cnt[b_cnt].fetchAdd(1, .monotonic);
        if (seen < 5) {
            const wall_ns = @max(1, monoNs() - t_fwd_start);
            const wall_ms = @as(f64, @floatFromInt(wall_ns)) / 1e6;
            const cpu_ms = (rusageUs(std.posix.getrusage(0)) - rusageUs(ru_fwd_start)) / 1000.0;
            const cpu_pct = 100.0 * cpu_ms / wall_ms;
            kit.log.info(
                "[qwen4-roofline] phase=decode_batch B={d} wall_ms={d:.2} cpu_pct={d:.1} | hc={d:.2} gdn={d:.2} attn={d:.2} moe={d:.2} ple={d:.2} lm={d:.2}\n",
                .{
                    b_cnt,                                wall_ms,                               cpu_pct,
                    @as(f64, @floatFromInt(ns_hc)) / 1e6, @as(f64, @floatFromInt(ns_gdn)) / 1e6, @as(f64, @floatFromInt(ns_attn)) / 1e6,
                    @as(f64, @floatFromInt(ns_moe)) / 1e6, @as(f64, @floatFromInt(ns_ple)) / 1e6, @as(f64, @floatFromInt(ns_lm)) / 1e6,
                },
            );
        }
    }
    out.logits = .{ .ctx = logits2.ctx };
}

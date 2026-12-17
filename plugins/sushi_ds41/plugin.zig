//! DeepSeek-V4.1-Flash on sushi's own model code (`src/sushi/`, vendored): its STQ trunk, its rate-grouped experts
//! streamed from the pack's shards, and its layer pipeline. The plugin loads its own tensors (the host reads only one
//! seed tensor), so the speed is sushi's. One request's state at a time; the host's table is the only seam.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
pub const config = @import("config.zig");

// The vendored files reach these through `mlx_host` (the exl3 module) or by relative import.
pub const mlx = @import("src/sushi/mlx.zig");
pub const log = @import("src/sushi/log.zig");
pub const io_util = @import("src/sushi/io_util.zig");
const dsv = @import("src/sushi/dsv41/dsv41_model.zig");
const kernels = @import("src/sushi/dsv41/dsv41_kernels.zig");
const dstream = @import("src/sushi/dsv41/dsv41_stream.zig");
const source = @import("src/sushi/dsv41/dsv41_source.zig");
const engram = @import("src/sushi/dsv41/dsv41_engram.zig");
const stream = @import("src/sushi/expert_stream.zig");
const smodel = @import("src/sushi/model.zig");
const sc = @import("src/sushi/dsv41/dsv41_config.zig");
const vis = @import("src/sushi/dsv41/dsv41_vision.zig");
const rows_policy = @import("src/sushi/dsv41/dspark_rows.zig");
const borrow = @import("src/sushi/dsv41/dsv41_borrow.zig");
const depth_bounds = @import("src/sushi/mtp_depth_bounds.zig");
const vision_common = @import("src/sushi/vision_common.zig");
const index_nax = @import("src/index_nax.zig");
const vision_key = @import("src/vision_key.zig");
const copy_lookup = @import("src/copy_lookup.zig");
const ablation = @import("src/ablation.zig");
const ane_shared = @import("src/ane_shared.zig");
const tap_files = @import("src/tap.zig");
const tp = @import("src/tp.zig");

/// Shown at install and in Settings.
pub const version = "0.2.0";

pub const plugin = kit.sdk.Plugin{
    .name = "sushi_ds41",
    .kind = .model,
    .claims = &config.model_types,
};

pub const table = abi.ModelTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &bill,
    .load = &load,
    .unload = &unload,
    .forward = &forward,
    .cache = &.{ .layout = &layout, .state_bytes = &stateBytes, .aux = &aux_hooks },
    .spec = &.{ .native_drafter = &native_drafter },
    .media = &.{ .tower = &mediaTower, .prepare = &mediaPrepare, .placeholder_rows = &placeholderRows },
    .weights = &.{ .keep_key = &keepHostSeed, .resident_bytes = &residentBytes },
};

const gpa = std.heap.c_allocator;
const Verdict = abi.Verdict;

const Model = struct {
    cfg: sc.Config,
    weights: smodel.Weights,
    mdl: *dsv.Model,
    engine: *stream.Engine,
    experts: *dstream.StqStream,
    tower: ?vis.Dsv41Vision = null,
    s: mlx.mlx_stream,
    /// The raw token ids the state holds (the state's own history is compressed ids).
    ids: std.ArrayList(u32) = .empty,
    /// `ids` by n-gram, for the round's copy arm; follows `ids` lazily and is cleared with it (`clearIds`).
    lookup: copy_lookup.Index = .{},
    /// The prompt being prefilled: its restore point is taken where the state stands at its last token.
    arm: ?Arm = null,
    /// A completed capture waiting for the engine to take it (`auxSnapshot`).
    snap: ?*Snap = null,
    /// How many of a drafted block's rows a round verifies, and when drafting is not worth it (per request).
    policy: rows_policy.Policy = .{},
    /// A round whose verify the engine is accepting (`NativeDrafter.verify` until `finish`).
    open: ?Open = null,
    /// This request's copy rounds, the drafts they verified and kept; logged when the next request starts (`startCopies`).
    copy: CopyStats = .{},
    /// Whether this request still takes copies (`copy_lookup.Backoff`).
    copy_backoff: copy_lookup.Backoff = .{},
    prev_cache_limit: ?usize = null,
    /// The MLX buffer-pool cap in force (`borrow.poolCap` of the last pass's rows): `pool_bytes` at decode widths.
    pool_now: u64 = pool_bytes,
    /// Positions the expert cache was sized to leave room for (a request's state and one prefill chunk's working set).
    billed_context: u64 = default_context,
    /// Calibration (`SUSHI_DS41_TAP_DIR`): where each prompt's tap is written, and how many were.
    tap_dir: ?[]const u8 = null,
    tap_seq: u64 = 0,
    /// A follower's last verify ids, which its `finish` keeps a prefix of, and its restore points by rank 0's id.
    follow_ids: std.ArrayList(u32) = .empty,
    follow_snaps: std.AutoHashMapUnmanaged(u32, *Snap) = .empty,
};

// ── bill ──

fn bill(p: *const abi.Parsed, shape: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    _ = shape;
    const c = config.of(p);
    out.* = .{ .kv_per_token = c.stateBytesPerToken(), .fixed_slot_bytes = c.stateFixedBytes(false), .prefill_attn_keys = &attnKeys, .prefill_bytes = &prefillBytes };
}

fn attnKeys(p: *const abi.Parsed, seq: u64) callconv(.c) u64 {
    const c = config.of(p);
    return @min(seq, @as(u64, c.window) + c.index_topk + 1);
}

fn prefillBytes(p: *const abi.Parsed, seq: u64, chunk: u32, kv_bits: u8, warm: u64) callconv(.c) u64 {
    _ = kv_bits;
    _ = warm;
    return config.of(p).chunkCap(chunk, seq);
}

/// Window layers keep a ring; a compressed layer reads the last KV source at or above it.
fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    const c = config.of(p);
    const first: u32 = if (span) |s| s.first else 0;
    const n = @min(if (span) |s| s.count else c.layers, cap);
    var src: i16 = -1;
    for (0..first) |li| if (c.isKvSource(li)) {
        src = @intCast(li);
    };
    for (out[0..n], first..) |*l, li| {
        const ratio = c.ratios[li];
        const own = c.isKvSource(li);
        if (own) src = @intCast(li);
        l.* = if (ratio == 0)
            .{ .kind = .sliding, .window = c.window, .kv_heads = 1, .k_dim = c.head_dim }
        else
            .{ .kind = .full, .kv_source = if (own) -1 else src, .kv_heads = 1, .k_dim = c.head_dim / ratio };
    }
    return n;
}

// ── weights ──

/// One tensor in the first trunk shard (`model-trunk-00.safetensors`) is the host's load seed: a `keep_key` that rejects
/// every key makes mlx-serve's `loadWith` fail with `NoWeightFiles` when `load_vision` passes an empty tower map. The
/// plugin reads every tensor itself and ignores `LoadCtx.weights`.
const host_seed_key = "layers.0.attn.kv_norm.weight";

fn keepHostSeed(p: *const abi.Parsed, key: abi.Str) callconv(.c) bool {
    _ = p;
    return std.mem.eql(u8, key.slice(), host_seed_key);
}

fn residentBytes(p: *const abi.Parsed, model_dir: abi.Str, settings_json: abi.Str, shards: u64, out: *u64) callconv(.c) Verdict {
    _ = settings_json;
    _ = shards;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = model_dir.slice();
    const trunk = source.residentBytes(io, gpa, dir) catch |e| return Verdict.named(.failed, @errorName(e));
    const tower = if (config.of(p).vision != null) source.visionBytes(io, gpa, dir, vision_common.vision_bf16) catch |e| return Verdict.named(.failed, @errorName(e)) else 0;
    const stages = if (config.private(p).dspark) source.dsparkBytes(io, gpa, dir) catch |e| return Verdict.named(.failed, @errorName(e)) else 0;
    out.* = trunk + tower + stages;
    return .ok;
}

// ── load ──

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    return loadModel(ctx) catch |e| {
        log.err("[sushi_ds41] load failed: {s}\n", .{@errorName(e)});
        out.* = switch (e) {
            error.OutOfMemory => Verdict.refuse(.failed, "sushi_ds41: out of memory"),
            error.SsdBudgetBelowResident => Verdict.refuse(.too_large, "sushi_ds41: the streamed experts do not fit the free memory"),
            error.MetalOnly => Verdict.refuse(.unsupported, "sushi_ds41: its kernels run on Metal only"),
            else => Verdict.refuse(.failed, "sushi_ds41: the pack does not load"),
        };
        return null;
    };
}

fn loadModel(ctx: *const abi.LoadCtx) !*Model {
    const s: mlx.mlx_stream = .{ .ctx = ctx.stream.ctx };
    if (!mlx.streamIsGpu(s)) return error.MetalOnly;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = ctx.model_dir.slice();
    const priv = config.private(ctx.parsed);
    const m = try gpa.create(Model);
    errdefer gpa.destroy(m);
    m.* = .{ .cfg = priv.cfg, .weights = undefined, .mdl = undefined, .engine = undefined, .experts = undefined, .s = s };
    const c = &m.cfg;

    var geo: stream.Geometry = .{
        .layers = @intCast(c.layers),
        .experts = @intCast(c.experts),
        .hidden = c.dim,
        .intermediate = c.moe_inter,
        .exl3_n = priv.exl3_n,
        .exl3_rates = priv.exl3_rates,
        // The order the pack's routed trellis lies in. The store reads it off the index and refuses a geometry that
        // says otherwise, so a pair-major pack needs this named here and not only at the engine below.
        .tile_order = priv.tile_order,
    };
    const per = try stream.expertBillFor(gpa, dir, geo, .exl3_k4);
    geo.shape = per.shape;
    geo.shape.pool_bytes = pool_bytes;
    m.weights = try source.loadResident(io, gpa, dir, .{ .dspark = priv.dspark, .vision = c.vision != null });
    errdefer m.weights.deinit();
    // The stages' storage is built after the room is read (the model builds it from tensors already loaded).
    const stages = if (priv.dspark) try source.dsparkBytes(io, gpa, dir) else 0;
    m.billed_context = ctxSetting(ctx.settings_json.slice()) orelse default_context;
    const room = try expertRoom(ctx, c, m.billed_context) -| stages;
    const ledger = try stream.budgetLedger(room, engram.cacheBytes(c.engram), 0, 0, geo.layers, geo.experts, @intCast(c.top_k), per.expert_bytes, stream.BOUNCE_BYTES, geo.shape);
    const plan = try stream.cachePlanBytesForGeometry(ledger.cache_bytes, geo, per.expert_bytes);
    log.info("[sushi_ds41] expert cache {d:.2} GB ({d} slots a layer) in {d:.2} GB of room\n", .{ gb(plan.cache_bytes), ledger.slots_per_layer, gb(room) });

    m.engine = try gpa.create(stream.Engine);
    errdefer gpa.destroy(m.engine);
    m.engine.* = try stream.Engine.initWithOptions(gpa, dir, geo, plan.cache_bytes, s, .{ .layout = .exl3_k4, .tile_major = true });
    errdefer m.engine.deinit();
    // Every pool preloaded with the pack's most used experts, as sushi's server does: the first requests find them.
    m.engine.warmCache() catch |e| log.warn("[sushi_ds41] expert cache warm failed: {s}\n", .{@errorName(e)});
    m.mdl = try dsv.init(gpa, m.cfg, &m.weights, dir, s, .{ .experts = false, .dspark = priv.dspark });
    errdefer m.mdl.deinit();
    // Joined here, after the experts are resident: joining at the top of the load never completed its TCP handshake
    // across the cable (SYN_SENT forever, 2026-11-06 23:3x), while this spot joined in every window.
    try tp.init();
    if (tp.on()) {
        m.mdl.route_spec = false;
        log.info("[sushi_ds41] tensor parallel: {d} heads, MoE width {d} on this rank; route speculation and the folded hc expand off\n", .{ c.heads, c.moe_inter });
    }
    // As sushi's server does: each matrix-unit arm (the wide-span attention, the decode index scan) serves only if its
    // load-time trial agrees with the SIMD kernel; each logs which kernel serves.
    dsv.setAttnNax(m.mdl, kernels.attn_nax_bar);
    dsv.setIndexNax(m.mdl);
    log.info("[sushi_ds41] wide-span attention: {s}\n", .{if (m.mdl.attn_nax) "matmul2d (the M5's matrix units)" else "attnFused (simdgroup matrices)"});
    log.info("[sushi_ds41] decode index scan: {s}\n", .{if (m.mdl.index_nax) "matmul2d (the M5's matrix units)" else "scalar kernel"});
    ane_shared.setAneShared(m.mdl, ctx.host);
    const idx_nax = index_nax.fits(c.index_heads, c.index_head_dim, .bfloat16);
    log.info("[sushi_ds41] prefill index scores: {s}\n", .{if (idx_nax) "matmul2d (the M5's matrix units)" else "indexScoresTile (simdgroup matrices)"});
    // As sushi's server does: a synced per-stage `[dsv41-prof]` line per wide chunk, and with the verify profile per
    // decode-width chunk too.
    const verify_profile = std.c.getenv("SUSHI_DSV41_VERIFY_PROFILE") != null;
    if (verify_profile or std.c.getenv("SUSHI_DSV41_PREFILL_PROFILE") != null) {
        const pf = try gpa.create(dsv.Profile);
        pf.* = dsv.Profile.init(verify_profile);
        m.mdl.profile = pf;
    }
    if (std.c.getenv("SUSHI_DS41_PREFILL_PIPELINE")) |raw| {
        const text = std.mem.span(raw);
        if (pipeSetting(text)) |n| m.mdl.pipe_depth = n else log.warn("[sushi_ds41] SUSHI_DS41_PREFILL_PIPELINE=\"{s}\" is not a layer count: kept {d} (0 turns the pipeline off)\n", .{ text, m.mdl.pipe_depth });
    }
    // The profiles time each stage when it ends, so they turn the pipeline off (`pipeOn`) whatever the setting.
    if (m.mdl.profile != null)
        log.info("[sushi_ds41] prefill pipeline: off (a SUSHI_DSV41_*_PROFILE diagnostic waits on every layer)\n", .{})
    else if (m.mdl.pipe_depth == 0)
        log.info("[sushi_ds41] prefill pipeline: off (SUSHI_DS41_PREFILL_PIPELINE=0: every layer waits)\n", .{})
    else
        log.info("[sushi_ds41] prefill pipeline: up to {d} prefill-width layers in flight\n", .{m.mdl.pipe_depth});
    if (std.c.getenv("SUSHI_DS41_TAP_DIR")) |d| {
        const tap = try gpa.create(dsv.StreamTap);
        errdefer gpa.destroy(tap);
        tap.* = try dsv.StreamTap.init(gpa, c.layers, tap_rows);
        m.mdl.stream_tap = tap;
        m.tap_dir = std.mem.span(d);
        m.tap_seq = tap_files.nextTapSeq(gpa, m.tap_dir.?);
        log.warn("[sushi_ds41] calibration tap ON: every prompt's per-layer activations and last ids are written to {s} (owner-only files); unset SUSHI_DS41_TAP_DIR to stop\n", .{m.tap_dir.?});
    }
    errdefer if (m.mdl.stream_tap) |t| {
        t.deinit();
        gpa.destroy(t);
        m.mdl.stream_tap = null;
    };
    // The tower borrows its tensors from `m.weights`, which the model left them in.
    if (c.vision != null) m.tower = try vis.Dsv41Vision.init(gpa, .{ .dsv41 = c.* }, &m.weights);
    errdefer if (m.tower) |*t| t.deinit();
    dsv.logMemory(m.mdl);
    m.experts = try gpa.create(dstream.StqStream);
    errdefer gpa.destroy(m.experts);
    m.experts.* = .{ .engine = m.engine, .cfg = &m.mdl.cfg };
    m.mdl.experts = .{ .hook = m.experts.hook() };
    // sushi's expert prefetch is off unless asked for (`--ssd-prefetch`, default 0 since sushi a7242135); the plugin
    // keeps that default.
    log.info("[sushi_ds41] expert prefetch off (sushi's default)\n", .{});

    var prev: usize = 0;
    _ = mlx.mlx_set_cache_limit(&prev, @intCast(pool_bytes));
    m.prev_cache_limit = prev;
    // A failed warm costs the first requests their compiles, not the load.
    const had_error = mlx.errorPending();
    dsv.warmKernels(m.mdl) catch |e| {
        mlx.dropLatchedErrorUnless(had_error);
        log.warn("[sushi_ds41] kernel warm failed ({s}); requests compile their own\n", .{@errorName(e)});
    };
    _ = mlx.mlx_clear_cache();
    // MLX streams belong to the thread that made them, so a follower replays rank 0 on this one and never returns.
    if (tp.on() and tp.rank != 0) return followLoop(m);
    return m;
}

/// Rows the calibration tap keeps per pass: positions -5..-2 from a prompt's prefix pass, -1 from its last-token pass.
const tap_rows = 4;

/// MLX's freed-buffer pool during decode, which the ledger bills.
const pool_bytes: u64 = 1 << 30;
/// The pool a prefill chunk of `sc.prefill_width` rows parks. At `pool_bytes` a 2048-row chunk frees and remakes its
/// buffers op after op, which halves prefill. sushi bounds a wide forward's pool with its MLX transient cap, which the
/// host's MLX does not have, so here the pool keeps a cap of its own and the expert room bills it.
const prefill_pool_bytes: u64 = 8 << 30;
/// The prompt positions the expert cache leaves room for when the model sets no `ctx_size`.
const default_context: u64 = 131072;
/// The host's default prefill chunk, which its admission bills.
const host_chunk: u64 = 8192;
/// What the box keeps unplanned beside the wired margin: the stop under the ceiling, the process's heap and the stream's
/// read buffers.
const host_bytes: u64 = 2_000_000_000 + (1 << 30);
/// Positions a request generates past its prompt.
const generation_rows: u64 = 8192;

fn gb(b: u64) f64 {
    return @as(f64, @floatFromInt(b)) / 1e9;
}

/// The GPU bytes left for the experts once the residents are loaded: the host's ceiling less its wired margin, the
/// process overhead and one request of `context` positions (its state and one prefill chunk's working set).
fn expertRoom(ctx: *const abi.LoadCtx, c: *const sc.Config, context: u64) !u64 {
    const ceiling = if (kit.host.Host.of(ctx.host)) |h| h.memoryCeiling() else |_| mlx.maxRecommendedWorkingSet();
    const request = c.chunkCap(host_chunk, context) +| (context +| generation_rows) *| c.stateBytesPerToken() +| c.stateFixedBytes(false) +|
        (prefill_pool_bytes - pool_bytes);
    return ceiling -| ctx.wired_margin_bytes -| host_bytes -| request;
}

/// The per-model `ctx_size` setting.
fn ctxSetting(settings_json: []const u8) ?u64 {
    if (settings_json.len == 0) return null;
    const S = struct { ctx_size: ?u64 = null };
    const parsed = std.json.parseFromSlice(S, gpa, settings_json, .{ .ignore_unknown_fields = true }) catch return null;
    defer parsed.deinit();
    return parsed.value.ctx_size;
}

fn unload(mp: *anyopaque) callconv(.c) void {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (m.prev_cache_limit) |prev| {
        var unused: usize = 0;
        _ = mlx.mlx_set_cache_limit(&unused, prev);
    }
    if (m.snap) |sn| freeSnap(sn);
    if (m.tower) |*t| t.deinit();
    if (m.mdl.stream_tap) |t| {
        t.deinit();
        gpa.destroy(t);
    }
    m.mdl.deinit();
    m.engine.deinit();
    gpa.destroy(m.engine);
    gpa.destroy(m.experts);
    m.weights.deinit();
    m.ids.deinit(gpa);
    m.lookup.deinit(gpa);
    gpa.destroy(m);
}

// ── forward ──

fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (served()) |refused| return refused;
    if (f.mode == .verify or f.mode == .batched_rows) return Verdict.refuse(.unsupported, "sushi_ds41: no speculative verify or batched rows");
    if (f.capture_layers.len > 0 or f.want_hidden) return Verdict.refuse(.unsupported, "sushi_ds41: no layer capture or hidden rows (not an embedding model)");
    if (f.slots.len > 1 or f.rows == 0) return Verdict.refuse(.unsupported, "sushi_ds41: one slot's rows at a time");
    if (armAblation(m, f)) |refused| return refused;
    defer ablation.disarm(m.mdl);
    const host = hostIds(m, f) catch return Verdict.refuse(.failed, "sushi_ds41: the token ids do not read back");
    defer host.deinit();
    const pos: usize = if (f.positions.len > 0) f.positions.slice()[0] else 0;
    if (pos == 0) reset(m);
    const st = dsv.ensureState(m.mdl) catch return Verdict.refuse(.failed, "sushi_ds41: out of memory");
    if (st.n != pos) return Verdict.refuse(.failed, "sushi_ds41: the position does not follow the model's state");
    if (pos + host.ids.len > m.billed_context + generation_rows) return Verdict.refuse(.failed, "sushi_ds41: the request is longer than the context the expert cache was sized for (raise ctx_size)");
    for (host.ids) |t| if (t >= m.cfg.vocab) return Verdict.refuse(.failed, "sushi_ds41: token id past the vocabulary");
    // Every row's logits come from one pass over the whole span (`run` chunks only a prompt that wants the last row's),
    // so refuse a span wider than the widest prefill pass: a DeepSeek-V4.1 pass past 8,192 rows can hang the machine.
    if (f.logits == .all_rows and host.ids.len > sc.prefill_width + sc.tail_merge_rows) return Verdict.refuse(.too_large, "sushi_ds41: every row's logits past one prefill pass");
    const want: dsv.Want = if (f.logits == .all_rows) .all else .last;
    const rows: ?dsv.VisionRows = if (f.media.ctx != null) .{ .rows = .{ .ctx = f.media.ctx }, .offset = f.media_offset } else null;
    // A host older than `Forward.progress` passes a shorter struct.
    const progress: ?*u64 = if (f.size >= @offsetOf(abi.Forward, "progress") + @sizeOf(?*u64)) f.progress else null;
    // The tap records prompt passes only, never a one-token decode forward.
    const before = tp.sent();
    const logits = leadPrefill(m, host.ids, want, rows, progress, ablation.tapsMode(f.mode)) catch |e| {
        loseSync(before);
        log.err("[sushi_ds41] forward failed: {s}\n", .{@errorName(e)});
        return Verdict.refuse(.failed, "sushi_ds41: the forward failed");
    };
    if (f.logits == .none) _ = mlx.mlx_array_free(logits) else out.logits = .{ .ctx = logits.ctx };
    return .ok;
}

/// Arms the forward's ablation on the model for this call (`ablation.disarm` after); a refusal when the host's table
/// is not one this plugin runs.
fn armAblation(m: *Model, f: *const abi.Forward) ?Verdict {
    const a = (ablation.of(f) catch |e| return switch (e) {
        error.AblationStrength => Verdict.refuse(.unsupported, std.fmt.comptimePrint(
            "sushi_ds41: ablation strength is not in [0, {d}]",
            .{ablation.max_strength},
        )),
        error.AblationSlots => Verdict.refuse(.unsupported, "sushi_ds41: one ablation entry per slot"),
    }) orelse return null;
    ablation.arm(m.mdl, a, m.cfg.dim, m.s) catch |e| return switch (e) {
        error.AblationShape => Verdict.refuse(.unsupported, "sushi_ds41: ablation directions are not [1, dim] f32"),
        else => Verdict.refuse(.failed, "sushi_ds41: the ablation could not be armed"),
    };
    return null;
}

const HostIds = struct {
    ids: []const u32,
    flat: mlx.mlx_array,

    fn deinit(self: HostIds) void {
        if (self.flat.ctx != null) _ = mlx.mlx_array_free(self.flat);
    }
};

/// The forward's token ids on the host: the span, or a still-lazy device array read back.
fn hostIds(m: *Model, f: *const abi.Forward) !HostIds {
    if (f.ids.ctx == null) return .{ .ids = f.tokens.slice(), .flat = .{ .ctx = null } };
    var flat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_astype(&flat, .{ .ctx = f.ids.ctx }, .uint32, m.s));
    try mlx.check(mlx.mlx_array_eval(flat));
    const data = mlx.mlx_array_data_uint32(flat) orelse return error.InvalidInput;
    return .{ .ids = data[0..mlx.mlx_array_size(flat)], .flat = flat };
}

/// Empties the token history and its n-gram index together: a history that is replaced, not extended, must not keep
/// the old one's n-grams.
fn clearIds(m: *Model) void {
    m.ids.clearRetainingCapacity();
    m.lookup.clear();
}

const CopyStats = struct { rounds: u64 = 0, drafted: u64 = 0, accepted: u64 = 0 };

/// A new request's copy arm: the last one's copy rounds are logged and its backoff forgotten. Runs from both places a
/// request starts, a fresh state (`reset`) and a restored prefix (`auxRestoreAt`).
fn startCopies(m: *Model) void {
    if (m.copy.rounds > 0) log.info("[sushi_ds41] copy rounds={d} drafted={d} accepted={d}\n", .{ m.copy.rounds, m.copy.drafted, m.copy.accepted });
    m.copy = .{};
    m.copy_backoff = .{};
}

fn reset(m: *Model) void {
    tp.queue(.reset, .{ 0, 0, 0, 0 }) catch queueFailed();
    startCopies(m);
    dsv.resetState(m.mdl);
    m.open = null;
    clearIds(m);
    m.policy = rows_policy.Policy.init(depth_bounds.active, m.cfg.dspark.block);
}

/// A prompt as sushi runs it: all but its last token in chunks (`prefill_width`, a short tail merged into the last), each
/// told what follows it so the next chunk's Engram rows read while it runs, then the last token alone for the logits.
/// Logits `[rows, vocab]`. `progress` gets the rows forwarded after each chunk (`Forward.progress`).
fn run(m: *Model, ids: []const u32, want: dsv.Want, media: ?dsv.VisionRows, progress: ?*u64, prompt: bool) !mlx.mlx_array {
    const tapping = prompt and m.mdl.stream_tap != null;
    errdefer dsv.pipeDrain(m.mdl) catch {};
    // The tap records the prefix's last chunk and the last token's pass: every layer runs both.
    if (m.mdl.stream_tap) |t| t.clear();
    defer if (m.mdl.stream_tap) |t| {
        t.on = false;
    };
    var rows = media;
    const prefix = if (want == .last and ids.len > 1) ids.len - 1 else 0;
    var at: usize = 0;
    while (at < prefix) {
        var end = @min(at + sc.prefill_width, prefix);
        if (end < prefix and prefix - end < sc.tail_merge_rows) end = prefix;
        const next = if (end < prefix) @min(end + sc.prefill_width, prefix) else ids.len;
        // Another chunk of the prefix follows and is wider than the window (the merge keeps tails of `tail_merge_rows`
        // rows), so its CED tail overwrites this chunk's decoder rows before anything reads them: run this one without
        // its decoder (`extendState`, which refuses a chunk of `window` rows or fewer; sushi's `tailUnread`).
        if (tapping) m.mdl.stream_tap.?.on = end == prefix;
        if (end < prefix and end - at > m.mdl.cfg.window and prefix - end > m.mdl.cfg.window and m.mdl.ced_split != null) try stateRows(m, ids[at..end], ids[end..next], rows) else _ = mlx.mlx_array_free(try forwardRows(m, ids[at..end], .last, ids[end..next], rows));
        if (rows) |*r| r.offset += std.mem.count(u32, ids[at..end], &.{m.cfg.image_token_id});
        at = end;
        if (progress) |p| @atomicStore(u64, p, at, .monotonic);
    }
    // Pipelined state-only layers finish before the restore point reads the state (no-op when nothing is in flight).
    // Progress above counts rows submitted; this is where they are done.
    try dsv.pipeDrain(m.mdl);
    try capture(m);
    if (tapping) m.mdl.stream_tap.?.on = true;
    const logits = try forwardRows(m, ids[prefix..], want, &.{}, rows);
    defer _ = mlx.mlx_array_free(logits);
    if (tapping) {
        tap_files.dumpTap(gpa, m.mdl.stream_tap.?, m.tap_dir.?, m.tap_seq, m.ids.items, m.mdl.ablation != null, m.s) catch |e| log.err("[sushi_ds41] tap dump failed: {s}\n", .{@errorName(e)});
        m.tap_seq += 1;
    }
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_reshape(&o, logits, &[_]c_int{ -1, @intCast(m.cfg.vocab) }, 2, m.s));
    return o;
}

/// The `SUSHI_DS41_PREFILL_PIPELINE` value: prefill layers in flight, capped at `pipe_measured`; only 0 turns the
/// pipeline off. Null when it is no count (a typo, empty, "on"): the caller warns and keeps the default, so a bad value
/// never turns a default-on feature off.
fn pipeSetting(raw: []const u8) ?usize {
    const n = std.fmt.parseInt(usize, raw, 10) catch return null;
    return @min(n, pipe_measured);
}

/// The deepest pipeline measured (M5 Ultra, 2,048-row chunks): a deeper setting is capped here until one is.
const pipe_measured = 2;

/// One pass over `rows`; the logits are the caller's to free (an intermediate chunk's are dropped).
fn forwardRows(m: *Model, rows: []const u32, want: dsv.Want, ahead: []const u32, media: ?dsv.VisionRows) !mlx.mlx_array {
    poolForRows(m, rows.len);
    m.engine.beginForward();
    const logits = try dsv.extendAhead(m.mdl, rows, want, dsv.SPAN, media, ahead);
    m.engine.finishForward(rows.len);
    try m.ids.appendSlice(gpa, rows);
    return logits;
}

/// `forwardRows` for a chunk that leaves only state behind (`dsv.extendState`).
fn stateRows(m: *Model, rows: []const u32, ahead: []const u32, media: ?dsv.VisionRows) !void {
    poolForRows(m, rows.len);
    m.engine.beginForward();
    try dsv.extendState(m.mdl, rows, dsv.SPAN, media, ahead);
    m.engine.finishForward(rows.len);
    try m.ids.appendSlice(gpa, rows);
}

/// Moves MLX's buffer-pool cap to the one a pass of `rows` parks, as sushi's server does per forward
/// (`dsv41_borrow.enterForward`): the decode cap up to a verify block, the prefill cap above it. A lower cap trims
/// lazily, so the clear makes the parked pool what the expert room billed.
fn poolForRows(m: *Model, rows: usize) void {
    const want = borrow.poolCap(rows, pool_bytes, prefill_pool_bytes);
    if (want == m.pool_now) return;
    var prev: usize = 0;
    _ = mlx.mlx_set_cache_limit(&prev, @intCast(want));
    if (want < m.pool_now) _ = mlx.mlx_clear_cache();
    m.pool_now = want;
}

fn stateBytes(mp: *anyopaque) callconv(.c) u64 {
    const m: *Model = @ptrCast(@alignCast(mp));
    return if (m.mdl.dec_state) |*st| dsv.stateBytes(st) else 0;
}

pub fn conformanceFixture(a: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    _ = a;
    return error.NoFixture;
}

test {
    _ = config;
    _ = index_nax;
    _ = @import("src/all_resident_test.zig");
    _ = ablation;
    _ = tap_files;
}

test "sushi_ds41 host load keeps one seed tensor, not the pack" {
    var p: abi.Parsed = .{};
    try std.testing.expect(keepHostSeed(&p, abi.Str.of(host_seed_key)));
    try std.testing.expect(!keepHostSeed(&p, abi.Str.of("layers.0.attn.q_norm.weight")));
    try std.testing.expect(!keepHostSeed(&p, abi.Str.of("norm.weight")));
    try std.testing.expect(!keepHostSeed(&p, abi.Str.of("layers.1.attn.kv_norm.weight")));
}

test "sushi_ds41 prefill pipeline: SUSHI_DS41_PREFILL_PIPELINE parses to layers in flight, only 0 is off, junk keeps the default, capped" {
    const t = std.testing;
    try t.expectEqual(@as(?usize, 0), pipeSetting("0"));
    try t.expectEqual(@as(?usize, 1), pipeSetting("1"));
    try t.expectEqual(@as(?usize, 2), pipeSetting("2"));
    try t.expectEqual(@as(?usize, pipe_measured), pipeSetting("99"));
    for ([_][]const u8{ "", "on", "off", "two", "-1", " 2", "2x" }) |junk| try t.expectEqual(@as(?usize, null), pipeSetting(junk));
}

// ── prefix cache ──

/// `vision_key` is the key of the target's ids under the prompt's image rows (`vision_key.prefixKey`), taken when the
/// prompt began: the host lends the rows to that call only.
const Arm = struct { target: usize, capture: bool, vision_key: u64 = 0 };

/// A restore point: the model's whole state at `n` (`dsv.captureState`), the tokens it was built from, and the key of
/// the image rows those tokens splice in (0 for none), which the host matches beside the ids.
const Snap = struct { slots: []dsv.Slot, n: usize, ids: []u32, vision_key: u64 = 0, id: u32 = 0 };

fn freeSnap(sn: *Snap) void {
    for (sn.slots) |*sl| dsv.freeSlot(sl);
    gpa.free(sn.slots);
    gpa.free(sn.ids);
    gpa.destroy(sn);
}

/// Takes the armed restore point when the state stands at the prompt's last token.
fn capture(m: *Model) !void {
    const a = m.arm orelse return;
    if (!a.capture or m.snap != null) return;
    const st = try dsv.ensureState(m.mdl);
    if (st.n != a.target or m.ids.items.len != a.target) return;
    const sn = try gpa.create(Snap);
    errdefer gpa.destroy(sn);
    sn.n = a.target;
    sn.vision_key = a.vision_key;
    sn.ids = try gpa.dupe(u32, m.ids.items);
    errdefer gpa.free(sn.ids);
    sn.slots = try gpa.alloc(dsv.Slot, dsv.slotCount(m.mdl));
    errdefer gpa.free(sn.slots);
    @memset(sn.slots, dsv.nil_slot);
    try dsv.captureState(m.mdl, sn.slots);
    m.snap = sn;
    m.arm.?.capture = false;
}

fn snapOf(h: abi.Handle) ?*Snap {
    return @ptrCast(@alignCast(h));
}

const aux_hooks = abi.AuxHooks{
    .enabled = &auxEnabled,
    .describe = &auxDescribe,
    .prefix_key = &auxPrefixKey,
    .begin_prompt = &auxBeginPrompt,
    .reserve = &auxOk,
    .commit = &auxCommit,
    .snapshot = &auxSnapshot,
    .restore_at = &auxRestoreAt,
    .slice = &auxSlice,
    .handoff = &auxHandoff,
    .free = &auxFree,
    .bytes = &auxBytes,
    .import_plan = &auxImportPlan,
    .export_arrays = &auxExportArrays,
    .import_arrays = &auxImportArrays,
};

fn auxEnabled(_: *anyopaque) callconv(.c) bool {
    return true;
}

fn auxOk(_: *anyopaque, _: u32, _: u64) callconv(.c) Verdict {
    return .ok;
}

fn auxCommit(mp: *anyopaque, _: u32, len: u64) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    const st = m.mdl.dec_state orelse return Verdict.refuse(.failed, "sushi_ds41: no live state to commit");
    if (len != st.n and (m.snap == null or m.snap.?.n != len)) return Verdict.refuse(.unsupported, "sushi_ds41: commit needs a completed boundary");
    return .ok;
}

/// The key of a prefix beside its ids: a hash of the image rows it covers, so two images (the same placeholder ids)
/// never share a restore point.
fn auxPrefixKey(mp: *anyopaque, ids: abi.Span(u32), rows: abi.Array, out: *u64) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    out.* = 0; // a refused key leaves 0
    out.* = keyOf(m, ids.slice(), rows) catch |e| return Verdict.named(.failed, @errorName(e));
    return .ok;
}

fn keyOf(m: *const Model, ids: []const u32, rows: abi.Array) !u64 {
    const r: ?mlx.mlx_array = if (rows.ctx != null) .{ .ctx = rows.ctx } else null;
    return vision_key.prefixKey(ids, m.cfg.image_token_id, r, m.s);
}

fn auxBeginPrompt(mp: *anyopaque, _: u32, prompt: abi.Span(u32), media: abi.Array, restored_at: u64, capture_on: bool) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (served()) |refused| return refused;
    if (prompt.len == 0) return Verdict.refuse(.failed, "sushi_ds41: an empty prompt");
    // The restore point covers all but the last token; its rows are lent to this call only, so the key is taken now.
    const ids = prompt.slice()[0 .. prompt.len - 1];
    const key = if (capture_on and ids.len > 0) keyOf(m, ids, media) catch |e| return Verdict.named(.failed, @errorName(e)) else 0;
    if (restored_at == 0) {
        reset(m);
    } else {
        const st = dsv.ensureState(m.mdl) catch return Verdict.refuse(.failed, "sushi_ds41: out of memory");
        if (st.n != restored_at or restored_at >= prompt.len or m.ids.items.len != restored_at)
            return Verdict.refuse(.failed, "sushi_ds41: the restored position differs from the prompt boundary");
    }
    armPrompt(m, .{ .target = prompt.len - 1, .capture = capture_on, .vision_key = key });
    tp.queue(.arm, .{ @intCast(prompt.len - 1), @intFromBool(capture_on), @truncate(key), @truncate(key >> 32) }) catch queueFailed();
    return .ok;
}

/// A new prompt's restore point replaces any capture the engine never took.
fn armPrompt(m: *Model, a: Arm) void {
    if (m.snap) |sn| {
        freeSnap(sn);
        m.snap = null;
    }
    m.arm = a;
}

fn auxSnapshot(mp: *anyopaque, _: u32, out: *abi.Handle) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (m.snap) |sn| {
        sn.id = nextSnapId();
        tp.queue(.snap_take, .{ sn.id, 0, 0, 0 }) catch queueFailed();
    }
    out.* = m.snap;
    m.snap = null;
    return .ok;
}

fn auxRestoreAt(mp: *anyopaque, _: u32, h: abi.Handle, pos: u64) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    const sn = snapOf(h) orelse return Verdict.refuse(.unsupported, "sushi_ds41: no snapshot to restore");
    if (pos != sn.n) return Verdict.refuse(.unsupported, "sushi_ds41: restore needs the snapshot's exact position");
    restoreSnap(m, sn) catch |e| return Verdict.named(.failed, @errorName(e));
    tp.queue(.restore, .{ sn.id, 0, 0, 0 }) catch queueFailed();
    return .ok;
}

fn restoreSnap(m: *Model, sn: *const Snap) !void {
    startCopies(m);
    clearIds(m);
    try m.ids.appendSlice(gpa, sn.ids);
    dsv.restoreState(m.mdl, sn.slots, sn.n, sn.ids) catch |e| {
        clearIds(m);
        return e;
    };
}

fn auxSlice(_: *anyopaque, h: abi.Handle, len: u64, out: *abi.Handle) callconv(.c) Verdict {
    out.* = null;
    const sn = snapOf(h) orelse return Verdict.refuse(.unsupported, "sushi_ds41: no snapshot to slice");
    if (len != sn.n) return Verdict.refuse(.unsupported, "sushi_ds41: a snapshot cannot be shortened through its rings");
    const copy = copySnap(sn) catch return Verdict.refuse(.failed, "sushi_ds41: out of memory");
    copy.id = nextSnapId();
    tp.queue(.snap_slice, .{ sn.id, copy.id, 0, 0 }) catch queueFailed();
    out.* = copy;
    return .ok;
}

fn copySnap(sn: *const Snap) !*Snap {
    const copy = try gpa.create(Snap);
    errdefer gpa.destroy(copy);
    copy.* = .{ .n = sn.n, .vision_key = sn.vision_key, .ids = try gpa.dupe(u32, sn.ids), .slots = &.{} };
    errdefer gpa.free(copy.ids);
    copy.slots = try gpa.alloc(dsv.Slot, sn.slots.len);
    @memset(copy.slots, dsv.nil_slot);
    for (sn.slots, copy.slots) |from, *to| for (from, 0..) |x, i| if (x.ctx != null) {
        to[i] = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&to[i], x);
    };
    return copy;
}

/// One state and no per-slot identity: a slot's restore point serves whichever slot continues it.
fn auxHandoff(_: *anyopaque, _: u32, _: u32) callconv(.c) Verdict {
    return .ok;
}

fn auxFree(_: *anyopaque, h: abi.Handle) callconv(.c) void {
    const sn = snapOf(h) orelse return;
    tp.queue(.snap_free, .{ sn.id, 0, 0, 0 }) catch queueFailed();
    freeSnap(sn);
}

fn auxBytes(_: *anyopaque, h: abi.Handle) callconv(.c) u64 {
    const sn = snapOf(h) orelse return 0;
    var total: u64 = sn.ids.len * 4;
    for (sn.slots) |sl| {
        for (sl) |x| total += dsv.arrayBytes(x);
    }
    return total;
}

fn auxDescribe(_: *anyopaque, h: abi.Handle, out: *abi.AuxSnapshotInfo) callconv(.c) Verdict {
    const sn = snapOf(h) orelse return Verdict.refuse(.unsupported, "sushi_ds41: no snapshot to describe");
    out.* = .{ .n = sn.n, .ids = .of(sn.ids), .prefix_key = sn.vision_key };
    return .ok;
}

fn auxImportPlan(_: *anyopaque, _: abi.Str, peak: *u64) callconv(.c) Verdict {
    peak.* = 0;
    return Verdict.refuse(.unsupported, "sushi_ds41: snapshot import is unavailable");
}

fn auxExportArrays(_: *anyopaque, _: abi.Handle, out: *abi.AuxExport) callconv(.c) Verdict {
    out.tensor_len = 0;
    out.names_len = 0;
    out.header_len = 0;
    return Verdict.refuse(.unsupported, "sushi_ds41: snapshot export is unavailable");
}

fn auxImportArrays(_: *anyopaque, _: abi.Span(u32), _: abi.Str, _: abi.Span(abi.AuxTensor), out: *abi.Handle) callconv(.c) Verdict {
    out.* = null;
    return Verdict.refuse(.unsupported, "sushi_ds41: snapshot import is unavailable");
}

test "sushi_ds41 aux: a restore point's image key survives describe and slice; a prefix with no image keys 0" {
    const testing = std.testing;
    const sn = try gpa.create(Snap);
    sn.* = .{ .slots = try gpa.alloc(dsv.Slot, 0), .n = 3, .ids = try gpa.dupe(u32, &.{ 3, 17, 4 }), .vision_key = 0xabc };
    defer freeSnap(sn);
    var m: Model = undefined;
    m.cfg.image_token_id = 17;
    var info: abi.AuxSnapshotInfo = .{};
    try testing.expect(auxDescribe(&m, sn, &info).isOk());
    try testing.expectEqual(@as(u64, 0xabc), info.prefix_key);
    var copy: abi.Handle = null;
    try testing.expect(auxSlice(&m, sn, 3, &copy).isOk());
    defer auxFree(&m, copy);
    try testing.expectEqual(@as(u64, 0xabc), snapOf(copy).?.vision_key);
    try testing.expect(auxDescribe(&m, copy, &info).isOk());
    try testing.expectEqual(@as(u64, 0xabc), info.prefix_key);
    // Neither case reaches MLX: no rows, or rows (a pointer never read) but no image token among the ids.
    var key: u64 = 1;
    try testing.expect(auxPrefixKey(&m, .of(&.{ 3, 17, 4 }), .{}, &key).isOk());
    try testing.expectEqual(@as(u64, 0), key);
    key = 1;
    try testing.expect(auxPrefixKey(&m, .of(&.{ 3, 4, 5 }), .{ .ctx = @ptrFromInt(0x10) }, &key).isOk());
    try testing.expectEqual(@as(u64, 0), key);
}

// ── images ──

/// The host decodes the image to packed RGB8 (one frame); the release's processor bounds it by its own token budget.
fn mediaPrepare(p: *const abi.Parsed, in: *const abi.MediaInput, budget: u64, out: *abi.MediaItem) callconv(.c) Verdict {
    _ = budget;
    if (in.kind != .image or in.frames > 1) return Verdict.refuse(.unsupported, "sushi_ds41: images only");
    const v = config.of(p).vision orelse return Verdict.refuse(.unsupported, "sushi_ds41: this pack has no vision tower");
    const rgb = in.rgb.slice();
    if (in.width == 0 or in.height == 0 or rgb.len < @as(usize, in.width) * in.height * 3) return Verdict.refuse(.failed, "sushi_ds41: the host's image has no pixels");
    const px = vis.preprocess(gpa, rgb, in.height, in.width, vis.Processor.of(v)) catch return Verdict.refuse(.failed, "sushi_ds41: the image's dimensions have no grid");
    // The host copies these float32 bytes on a connection thread (no MLX there) and calls `releasePixels`.
    out.* = .{
        .kind = .image,
        .rows = @intCast(vis.spanRows(px.grid_h, px.grid_w, v.downsample)),
        .grid = .{ 1, px.grid_h, px.grid_w },
        .bytes = .of(px.bytes),
        .free = &releasePixels,
    };
    return .ok;
}

fn releasePixels(item: *abi.MediaItem) callconv(.c) void {
    gpa.free(item.bytes.slice());
    item.bytes = .{};
}

/// The tower reads the host's pixels as a float32 `[grid_h * grid_w, feat]` array it makes on the inference thread.
fn mediaTower(mp: *anyopaque, item: *const abi.MediaItem, out: *abi.Array) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    const t = &(m.tower orelse return Verdict.refuse(.unsupported, "sushi_ds41: this pack has no vision tower"));
    const rows = t.forward(.{ .ctx = item.pixels.ctx }, item.grid[1], item.grid[2]) catch return Verdict.refuse(.failed, "sushi_ds41: the vision tower failed");
    out.* = .{ .ctx = rows.ctx };
    return .ok;
}

/// Every position of an image's span carries the image token; the span's delimiters are the tower's learned rows.
fn placeholderRows(p: *const abi.Parsed, item: *const abi.MediaItem, _: *const abi.TextTokens, out: [*]u32, cap: u32) callconv(.c) u32 {
    const n = @min(item.rows, cap);
    @memset(out[0..n], config.of(p).image_token_id);
    return n;
}

// ── DSpark ──

const native_drafter = abi.NativeDrafter{ .step = &nativeStep, .verify = &nativeVerify, .finish = &nativeFinish };

/// Drafts a round can verify, and the widest verify the model's rings allow.
const max_drafts = 16;
const max_verify_rows: usize = sc.ring_slack;

fn nanosSince(start: std.Io.Timestamp) f32 {
    const io = std.Io.Threaded.global_single_threaded.io();
    return @floatCast(@as(f64, @floatFromInt(start.untilNow(io, .awake).nanoseconds)) / 1e6);
}

fn now() std.Io.Timestamp {
    return std.Io.Timestamp.now(std.Io.Threaded.global_single_threaded.io(), .awake);
}

/// Checks shared by the round's entry points; the state the round starts from.
fn roundEntry(m: *Model, f: *const abi.Forward, out: *const abi.ForwardOut) ?Verdict {
    if (served()) |refused| return refused;
    if (out.size < @sizeOf(abi.ForwardOut)) return Verdict.refuse(.unsupported, "sushi_ds41: the host's ForwardOut has no round");
    if (m.mdl.dspark == null) return Verdict.refuse(.unsupported, "sushi_ds41: the DSpark stages are not loaded");
    if (f.tokens.len != 1) return Verdict.refuse(.unsupported, "sushi_ds41: a round starts from one committed token");
    // A verify the engine never finished (its accept failed) is discarded; the position check below then refuses a
    // stale request.
    if (m.open != null) {
        m.open = null;
        const before = tp.sent();
        leadCall(m, .finish, .{ .arg = 0 }, &.{}) catch |e| return roundFailed(e, before);
        dsv.finishVerify(m.mdl, 0) catch {};
    }
    const st = dsv.ensureState(m.mdl) catch return Verdict.refuse(.failed, "sushi_ds41: out of memory");
    if (f.positions.len > 0 and st.n != f.positions.slice()[0]) return Verdict.refuse(.failed, "sushi_ds41: the position does not follow the model's state");
    if (st.n + max_verify_rows > m.billed_context + generation_rows) return Verdict.refuse(.failed, "sushi_ds41: the request is longer than the context the expert cache was sized for (raise ctx_size)");
    return null;
}

fn roundFailed(e: anyerror, before: ?u32) Verdict {
    loseSync(before);
    log.err("[sushi_ds41] draft round failed: {s}\n", .{@errorName(e)});
    return Verdict.refuse(.failed, "sushi_ds41: the draft round failed");
}

/// One greedy round: the stages draft a block from `t1`, a verify chunk `[t1, drafts]` reads it through the trunk, the
/// longest prefix of drafts the trunk's own argmax agrees with stays and the trunk's token after it is pending.
fn nativeStep(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (roundEntry(m, f, out)) |refused| return refused;
    const before = tp.sent();
    if (armAblation(m, f)) |refused| return refused;
    defer ablation.disarm(m.mdl);
    const suppress: ?mlx.mlx_array = if (f.suppress_mask.ctx != null) .{ .ctx = f.suppress_mask.ctx } else null;
    var open = openRound(m, f.tokens.slice()[0], f.accept_cap) catch |e| return roundFailed(e, before);
    defer _ = mlx.mlx_array_free(open.logits);
    const best = argmaxRows(m, open.logits, suppress, open.rows) catch |e| return roundFailed(e, before);
    defer gpa.free(best);
    var accepted: usize = 0;
    while (accepted + 1 < open.rows and best[accepted] == open.ids[1 + accepted]) accepted += 1;
    closeRound(m, &open, accepted, &out.round) catch |e| return roundFailed(e, before);
    out.round.next_token = best[accepted];
    return .ok;
}

/// The first half of a round the engine accepts under its own sampling: the verified rows and their logits.
fn nativeVerify(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (roundEntry(m, f, out)) |refused| return refused;
    const before = tp.sent();
    if (armAblation(m, f)) |refused| return refused;
    defer ablation.disarm(m.mdl);
    const open = openRound(m, f.tokens.slice()[0], f.accept_cap) catch |e| return roundFailed(e, before);
    out.logits = .{ .ctx = open.logits.ctx };
    out.round.n = @intCast(open.rows);
    out.round.rows = @intCast(open.rows);
    @memcpy(out.round.tokens[0..open.rows], open.ids[0..open.rows]);
    m.open = open;
    return .ok;
}

fn nativeFinish(mp: *anyopaque, accepted: u32, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (served()) |refused| return refused;
    var open = m.open orelse return Verdict.refuse(.failed, "sushi_ds41: no verify is open");
    m.open = null;
    if (accepted >= open.rows) return Verdict.refuse(.failed, "sushi_ds41: more drafts accepted than verified");
    // The logits were handed to the engine in `nativeVerify`. Every rank holds this verify open, so any failure loses
    // the stream.
    closeRound(m, &open, accepted, &out.round) catch |e| return roundFailed(e, null);
    return .ok;
}

/// A drafted and verified block whose verify is open.
const Open = struct {
    ids: [max_drafts + 1]u32,
    rows: usize,
    conf: [max_drafts]f32,
    block_len: usize,
    drafted: bool,
    /// The drafts are the context's own continuation (the copy arm), not a stage block: no confidences to learn from.
    copied: bool,
    draft_ms: f32,
    verify_start: std.Io.Timestamp,
    logits: mlx.mlx_array,
};

fn openRound(m: *Model, t1: u32, cap: u32) !Open {
    if (t1 >= m.cfg.vocab) return error.TokenPastVocabulary;
    const draft_start = now();
    var o: Open = .{ .ids = undefined, .rows = 1, .conf = @splat(0), .block_len = 1, .drafted = false, .copied = false, .draft_ms = 0, .verify_start = undefined, .logits = .{ .ctx = null } };
    o.ids[0] = t1;
    if (try copyDrafts(m, t1, cap, o.ids[1..])) |n| {
        o.rows = 1 + n;
        o.block_len = 1 + n;
        o.drafted = true;
        o.copied = true;
        o.draft_ms = nanosSince(draft_start);
        return verifyOpen(m, o);
    }
    const plain = m.policy.next() == .plain;
    o.drafted = !plain;
    if (!plain) {
        try leadCall(m, .draft, .{ .arg = t1 }, &.{});
        var block = try dsv.draftHeads(m.mdl, t1, .conf);
        defer block.deinit();
        o.block_len = @min(block.ids.len, max_drafts + 1);
        @memcpy(o.ids[0..o.block_len], block.ids[0..o.block_len]);
        @memcpy(o.conf[0 .. o.block_len - 1], block.conf[0 .. o.block_len - 1]);
    }
    o.draft_ms = nanosSince(draft_start);
    const wanted: usize = if (plain) 1 else m.policy.rows(o.conf[0 .. o.block_len - 1]);
    const rows = std.math.clamp(wanted, 1, @min(@as(usize, cap) + 1, max_verify_rows));
    o.rows = @min(rows, o.block_len);
    return verifyOpen(m, o);
}

/// The copy arm: writes the context's continuation after `t1` to `drafts` and returns its length, or null for a stage
/// round.
fn copyDrafts(m: *Model, t1: u32, cap: u32, drafts: []u32) !?usize {
    try m.lookup.sync(gpa, m.ids.items);
    const room = m.copy_backoff.width(@min(@as(usize, cap), max_verify_rows - 1, drafts.len));
    const found = m.lookup.matchBest(t1, @intCast(room));
    const n = copy_lookup.copyLen(found, room, m.cfg.dspark.block);
    if (n == 0 or !m.copy_backoff.take()) return null;
    @memcpy(drafts[0..n], found.?.draft[0..n]);
    return n;
}

/// Verifies `o.rows` of the round's ids as one rewindable chunk.
fn verifyOpen(m: *Model, open: Open) !Open {
    var o = open;
    // The model refuses an image id without rows, and the trunk never picks one: a draft holding it ends the chunk.
    if (m.cfg.image_token_id != 0) if (std.mem.indexOfScalar(u32, o.ids[1..o.rows], m.cfg.image_token_id)) |at| {
        o.rows = 1 + at;
    };
    o.verify_start = now();
    try leadCall(m, .verify, .{ .rows = @intCast(o.rows) }, o.ids[0..o.rows]);
    o.logits = try verifyRows(m, o.ids[0..o.rows]);
    return o;
}

/// Keeps `t1` and `accepted` drafts, teaches the policy what the round bought, and fills the round's tokens and position.
fn closeRound(m: *Model, o: *const Open, accepted: usize, r: *abi.Round) !void {
    try leadCall(m, .finish, .{ .rows = 1, .arg = @intCast(accepted) }, &.{});
    try dsv.finishVerify(m.mdl, accepted);
    const draft_ms = o.draft_ms;
    const verify_ms = nanosSince(o.verify_start);
    try m.ids.appendSlice(gpa, o.ids[0 .. 1 + accepted]);
    if (o.copied) {
        // The stage policy learns from stage blocks only: a copy round's wide verify would move its fitted row price,
        // and so the stage rounds' widths, in requests the copy arm only touches now and then.
        m.copy.rounds += 1;
        m.copy.drafted += o.rows - 1;
        m.copy.accepted += accepted;
        m.copy_backoff.observeCopy(o.rows - 1, accepted, draft_ms + verify_ms);
    } else {
        if (!o.drafted) m.policy.observePlain(verify_ms) else m.policy.observeRound(o.conf[0 .. o.block_len - 1], @intCast(o.rows), @intCast(accepted), draft_ms, verify_ms);
        m.copy_backoff.observeStage(1 + accepted, draft_ms + verify_ms);
    }
    r.n = @intCast(1 + accepted);
    r.accepted = @intCast(accepted);
    r.rows = @intCast(o.rows);
    r.position = (try dsv.ensureState(m.mdl)).n;
    @memcpy(r.tokens[0 .. 1 + accepted], o.ids[0 .. 1 + accepted]);
}

/// The trunk's token at each verify row `[rows, vocab]`, a suppressed id never chosen (the sampler cannot draw it
/// either); host memory, the caller frees.
fn argmaxRows(m: *Model, logits: mlx.mlx_array, suppress: ?mlx.mlx_array, rows: usize) ![]u32 {
    var masked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(masked);
    var src = logits;
    if (suppress) |mask| {
        const neg_inf = mlx.mlx_array_new_float(-std.math.inf(f32));
        defer _ = mlx.mlx_array_free(neg_inf);
        try mlx.check(mlx.mlx_where(&masked, mask, neg_inf, logits, m.s));
        src = masked;
    }
    var idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(idx);
    try mlx.check(mlx.mlx_argmax_axis(&idx, src, -1, false, m.s));
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_astype(&flat, idx, .uint32, m.s));
    try mlx.check(mlx.mlx_array_eval(flat));
    const data = mlx.mlx_array_data_uint32(flat) orelse return error.InvalidInput;
    if (mlx.mlx_array_size(flat) != rows) return error.InvalidInput;
    return gpa.dupe(u32, data[0..rows]);
}

// ── tensor parallel: rank 0 leads, the other ranks replay its calls ──

/// The refusal once a call failed after the other ranks were told to run it: their states may differ.
fn served() ?Verdict {
    if (tp.lost) return Verdict.refuse(.failed, "sushi_ds41: tensor parallel lost sync; restart every rank");
    return null;
}

/// Marks the stream lost when a call failed after rank 0 told the other ranks to run something (`tp.sent` moved
/// since `before`, or null: they were already mid-call); a refusal before that leaves them in step.
fn loseSync(before: ?u32) void {
    if (!tp.on() or tp.lost) return;
    if (before) |b| if (tp.sent() == b) return;
    tp.lost = true;
    log.err("[sushi_ds41] tensor parallel lost sync on rank {d}: a call failed after the other ranks were told to run it; restart every rank\n", .{tp.rank});
}

/// A bookkeeping entry rank 0 could not queue: the other ranks would miss it, so the stream is lost.
fn queueFailed() void {
    if (!tp.on() or tp.lost) return;
    tp.lost = true;
    log.err("[sushi_ds41] tensor parallel lost sync: rank 0 could not queue bookkeeping; restart every rank\n", .{});
}

var snap_ids: u32 = 0;

fn nextSnapId() u32 {
    snap_ids += 1;
    return snap_ids;
}

const CallSpec = struct { rows: u32 = 0, arg: u32 = 0, want_all: bool = false, media: ?dsv.VisionRows = null };

/// Rank 0: tells the other ranks to run the call it is about to run, with the state position they must stand at, the
/// armed ablation and any image rows.
fn leadCall(m: *Model, op: tp.Op, c: CallSpec, ids: []const u32) !void {
    if (!tp.on()) return;
    var h: tp.Header = .{ .op = @intFromEnum(op), .rows = c.rows, .arg = c.arg, .want_all = @intFromBool(c.want_all), .pos = @intCast((try dsv.ensureState(m.mdl)).n) };
    var payload: std.ArrayList(u32) = .empty;
    defer payload.deinit(gpa);
    try payload.appendSlice(gpa, ids);
    if (m.mdl.ablation) |ab| {
        h.ablate = 1;
        try mlx.check(mlx.mlx_array_eval(ab.s));
        h.strength_bits = @bitCast((mlx.mlx_array_data_float32(ab.s) orelse return error.SushiTpAblation)[0]);
        try appendWords(m, &payload, ab.r);
    }
    if (c.media) |v| {
        const shape = mlx.getShape(v.rows);
        if (shape.len == 0 or shape.len > h.media_shape.len) return error.SushiTpMediaShape;
        h.media_ndim = @intCast(shape.len);
        for (shape, h.media_shape[0..shape.len]) |d, *o| o.* = @intCast(d);
        h.media_dtype = @intCast(@intFromEnum(mlx.mlx_array_dtype(v.rows)));
        h.media_offset = @intCast(v.offset);
        try appendWords(m, &payload, v.rows);
    }
    try tp.lead(h, payload.items);
}

/// `x`'s bytes as `uint32` words.
fn appendWords(m: *const Model, out: *std.ArrayList(u32), x: mlx.mlx_array) !void {
    var w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w);
    try mlx.check(mlx.mlx_view(&w, x, .uint32, m.s));
    try mlx.check(mlx.mlx_array_eval(w));
    const data = mlx.mlx_array_data_uint32(w) orelse return error.SushiTpWords;
    try out.appendSlice(gpa, data[0..mlx.mlx_array_size(w)]);
}

/// `forward`'s prompt pass, led: the logits are evaluated before the host gets them, so every collective of the pass
/// runs before the next call's.
fn leadPrefill(m: *Model, ids: []const u32, want: dsv.Want, media: ?dsv.VisionRows, progress: ?*u64, tapping: bool) !mlx.mlx_array {
    try leadCall(m, .prefill, .{ .rows = @intCast(ids.len), .want_all = want == .all, .media = media }, ids);
    try capture(m);
    const logits = try run(m, ids, want, media, progress, tapping);
    if (tp.on()) try mlx.check(mlx.mlx_array_eval(logits));
    return logits;
}

/// A verify chunk's logits, evaluated under tensor parallel for the same reason as `leadPrefill`'s.
fn verifyRows(m: *Model, ids: []const u32) !mlx.mlx_array {
    m.engine.beginForward();
    const logits = try dsv.verify(m.mdl, ids);
    m.engine.finishForward(ids.len);
    if (tp.on()) try mlx.check(mlx.mlx_array_eval(logits));
    return logits;
}

/// Replays rank 0's calls until the stream breaks, which ends the load (and so this rank's process) with the error.
fn followLoop(m: *Model) !*Model {
    log.info("[sushi_ds41] tensor parallel: rank {d} replays rank 0's calls\n", .{tp.rank});
    while (true) {
        const call = tp.follow() catch |e| return followLost(e);
        defer std.heap.c_allocator.free(call.body);
        followCall(m, call) catch |e| return followLost(e);
    }
}

fn followLost(e: anyerror) anyerror {
    tp.lost = true;
    log.err("[sushi_ds41] tensor parallel lost sync on rank {d}: {s}; restart every rank\n", .{ tp.rank, @errorName(e) });
    return e;
}

fn followCall(m: *Model, call: tp.Call) !void {
    const h = call.h;
    try applyBook(m, call.body[0..h.book_words]);
    if ((try dsv.ensureState(m.mdl)).n != h.pos) return error.SushiTpPosition;
    const op = std.enums.fromInt(tp.Op, h.op) orelse return error.SushiTpOp;
    var rest = call.body[h.book_words..];
    const id_words: usize = if (op == .prefill or op == .verify) h.rows else 0;
    const ids = rest[0..id_words];
    rest = rest[id_words..];
    if (h.ablate != 0) {
        try armWords(m, rest[0..m.cfg.dim], @bitCast(h.strength_bits));
        rest = rest[m.cfg.dim..];
    }
    defer ablation.disarm(m.mdl);
    const media = try mediaOf(m, h, rest);
    defer if (media) |v| {
        _ = mlx.mlx_array_free(v.rows);
    };
    switch (op) {
        .prefill => {
            try capture(m);
            const logits = try run(m, ids, if (h.want_all != 0) .all else .last, media, null, false);
            defer _ = mlx.mlx_array_free(logits);
            try mlx.check(mlx.mlx_array_eval(logits));
        },
        .draft => {
            var block = try dsv.draftHeads(m.mdl, h.arg, .conf);
            block.deinit();
        },
        .verify => {
            _ = mlx.mlx_array_free(try verifyRows(m, ids));
            m.follow_ids.clearRetainingCapacity();
            try m.follow_ids.appendSlice(gpa, ids);
        },
        .finish => {
            try dsv.finishVerify(m.mdl, h.arg);
            if (h.rows != 0) try m.ids.appendSlice(gpa, m.follow_ids.items[0 .. 1 + h.arg]);
        },
    }
}

fn armWords(m: *Model, words: []const u32, strength: f32) !void {
    const shape = [_]c_int{ 1, @intCast(m.cfg.dim) };
    const d = mlx.mlx_array_new_data(words.ptr, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(d);
    try ablation.arm(m.mdl, .{ .directions = .{ .ctx = d.ctx }, .strength = strength }, m.cfg.dim, m.s);
}

/// The image rows rank 0 sent, in their own dtype and shape; null without any.
fn mediaOf(m: *const Model, h: tp.Header, words: []const u32) !?dsv.VisionRows {
    if (h.media_ndim == 0) return null;
    const n = h.media_ndim;
    var shape: [3]c_int = undefined;
    var lead_elems: usize = 1;
    for (h.media_shape[0..n], shape[0..n]) |d, *o| o.* = @intCast(d);
    for (h.media_shape[0 .. n - 1]) |d| lead_elems *= d;
    shape[n - 1] = @intCast(words.len / lead_elems);
    const w = mlx.mlx_array_new_data(words.ptr, &shape, @intCast(n), .uint32);
    defer _ = mlx.mlx_array_free(w);
    var rows = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(rows);
    try mlx.check(mlx.mlx_view(&rows, w, @enumFromInt(h.media_dtype), m.s));
    if (mlx.getShape(rows)[n - 1] != h.media_shape[n - 1]) return error.SushiTpMediaShape;
    return .{ .rows = rows, .offset = h.media_offset };
}

/// Rank 0's bookkeeping since its last call, in its order.
fn applyBook(m: *Model, words: []const u32) !void {
    var at: usize = 0;
    while (at + tp.record_words <= words.len) : (at += tp.record_words) {
        const a = words[at + 1 ..][0..4];
        switch (std.enums.fromInt(tp.Book, words[at]) orelse return error.SushiTpBook) {
            .reset => reset(m),
            .arm => armPrompt(m, .{ .target = a[0], .capture = a[1] != 0, .vision_key = @as(u64, a[2]) | (@as(u64, a[3]) << 32) }),
            .snap_take => {
                const sn = m.snap orelse return error.SushiTpNoCapture;
                m.snap = null;
                try m.follow_snaps.put(gpa, a[0], sn);
            },
            .snap_slice => try m.follow_snaps.put(gpa, a[1], try copySnap(m.follow_snaps.get(a[0]) orelse return error.SushiTpNoSnap)),
            .snap_free => if (m.follow_snaps.fetchRemove(a[0])) |kv| freeSnap(kv.value),
            .restore => try restoreSnap(m, m.follow_snaps.get(a[0]) orelse return error.SushiTpNoSnap),
        }
    }
}

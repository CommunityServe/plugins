//! dsv41_tp: DeepSeek-V4.1 served on a two-Mac tensor pair through the server's generic tensor route. Each Mac holds
//! half of every expert and attention head and runs the whole forward on the same ids; the ranks meet only in the
//! collectives the host lends (`LoadCtx.distOps`). The model is the server's own, copied (`src/deepseek_v41`, see
//! `NOTICE`); this file is its table for the pair. A load anywhere but on a two-rank tensor group is refused by
//! name, so a marked pack on one Mac fails its load rather than running on another path.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const device = kit.mlx_device;
const dsv41 = @import("src/deepseek_v41/deepseek_v41.zig");
const engram = @import("src/deepseek_v41/engram.zig");
const expert_vote = @import("src/deepseek_v41/expert_vote.zig");
const int8_head = @import("src/deepseek_v41/decode/int8_head.zig");
const batch = @import("src/deepseek_v41/batch.zig");
const prefix_cache = @import("src/deepseek_v41/prefix.zig");
const dspark = @import("src/deepseek_v41/dspark.zig");
const round = @import("src/deepseek_v41/round.zig");
const sampled = @import("src/deepseek_v41/sampled.zig");
const ablation = @import("src/deepseek_v41/ablation.zig");
const bill_mod = @import("src/deepseek_v41/bill.zig");
const images = @import("src/deepseek_v41/images.zig");
const media = @import("src/deepseek_v41/media.zig");
const shard = @import("src/shard.zig");
const fixture = @import("src/deepseek_v4/fixture.zig");
pub const config = @import("config.zig");

/// Shown at install and in Settings.
pub const version = "0.6.1";

pub const plugin = kit.sdk.Plugin{
    .name = "dsv41_tp",
    .kind = .model,
    .claims = &config.model_types,
};

pub const table = abi.ModelTable{
    .name = abi.Str.of(plugin.name),
    .claims = &config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &bill_mod.bill,
    .passes = &bill_mod.passes,
    .load = &load,
    .unload = &unload,
    .forward = &forward,
    .release_slot = &releaseSlot,
    .cache = &.{ .layout = &layout, .state_bytes = &stateBytes, .aux = &prefix_cache.Hooks(Model).table },
    .weights = &.{ .keep_key = &keepNone, .resident_bytes = &residentBytes },
    .media = &media.Hooks(Model).table,
    .spec = if (config.host_drafts) &.{ .native_drafter = &native_drafter } else null,
    .dist = &.{ .plan = &distPlan, .serve = &distServe, .supports_tensor = &supportsTensor, .supports_pipeline = &noPipeline },
};

const Verdict = abi.Verdict;
const A = mlx.mlx_array;
const gpa = std.heap.c_allocator;

const Model = struct {
    cfg: config.Config,
    weights: kit.weights.resident.Weights,
    mdl: *dsv41.Dsv41Model,
    s: mlx.mlx_stream,
    /// Each live request's decode state, keyed by the same slot id on both ranks.
    /// A prompt or a restore creates it and `releaseSlot` frees it.
    slots: std.AutoHashMapUnmanaged(u32, *dsv41.State) = .empty,
    /// Split verifies awaiting rank zero's counts, in the order it sent them. A solo verify uses entry zero.
    open: [round.max_slots]Round = undefined,
    n_open: usize = 0,
    ahead: Ahead = .{},
    /// The pack's directory, where the vision tower is read for a picture (`media.zig`).
    dir: [:0]const u8 = "",

    /// A replacement verify or a release abandons the whole outstanding group. No row was committed.
    fn discard(m: *Model) void {
        for (m.open[0..m.n_open]) |*r| r.st.discard(m.mdl);
        m.n_open = 0;
    }

    /// `slot`'s state, fresh: a forward at position 0 starts its request over.
    pub fn start(m: *Model, slot: u32) !*dsv41.State {
        m.drop(slot);
        const st = try gpa.create(dsv41.State);
        errdefer gpa.destroy(st);
        st.* = try dsv41.initState(m.mdl, gpa);
        errdefer st.deinit();
        try m.slots.put(gpa, slot, st);
        return st;
    }

    /// `slot`'s state where it holds exactly the `pos` tokens before a forward there, all committed; null for any other.
    pub fn at(m: *const Model, slot: u32, pos: usize) ?*dsv41.State {
        const st = m.slots.get(slot) orelse return null;
        return if (st.n == pos and st.verify == null) st else null;
    }

    pub fn drop(m: *Model, slot: u32) void {
        const e = m.slots.fetchRemove(slot) orelse return;
        if (e.value.verify != null) m.discard();
        e.value.deinit();
        gpa.destroy(e.value);
    }

    /// The rows of `rows` at `ids`' image positions, the caller's to free.
    pub fn pictures(m: *const Model, ids: []const u32, rows: A) !images.Rows {
        return .init(gpa, rows, m.mdl.imageRows(ids), m.cfg.hidden_size, m.mdl.act, m.s);
    }
};

/// Drafts submitted before their round. Both ranks hold the same ones and take the same: all of it
/// comes from the round both just closed and the plan both got. A draft for a context that has changed only fails to verify.
const Ahead = struct {
    lanes: [round.max_slots]struct { slot: u32, pos: usize, first: u32 } = undefined,
    n: usize = 0,
    width: usize = 0,
    picked: A = .{ .ctx = null },

    fn place(a: *const Ahead, slot: u32, pos: usize, first: u32, width: usize) ?usize {
        if (width != a.width) return null;
        for (a.lanes[0..a.n], 0..) |l, i| if (l.slot == slot and l.pos == pos and l.first == first) return i;
        return null;
    }

    pub fn clear(a: *Ahead) void {
        dsv41.hold(&a.picked, .{ .ctx = null });
        a.n = 0;
    }
};

/// The host's collectives for this load: the copied model's sum and gather hooks reach them here.
var dist: abi.DistOps = undefined;

fn collective(comptime which: enum { sum, gather }) *const fn (A) anyerror!A {
    return &struct {
        fn call(x: A) anyerror!A {
            const f = if (which == .sum) dist.all_sum else dist.all_gather;
            var out: abi.Array = .{};
            const v = f(dist.ctx, .{ .ctx = x.ctx }, &out);
            if (!v.isOk()) {
                std.log.err("dsv41_tp: the tensor {t} failed: {s}", .{ which, v.why.slice() });
                return error.Dsv41TpCollective;
            }
            return .{ .ctx = out.ctx };
        }
    }.call;
}

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const d = ctx.distOps() orelse {
        out.* = Verdict.refuse(.unsupported, "dsv41_tp: serves a two-Mac tensor pair only (--dist tensor); this load has no tensor group. Remove mlx-serve-dsv41_tp.json from the pack to serve it on one Mac");
        return null;
    };
    if (d.world_size != 2 or d.rank > 1) {
        out.* = Verdict.refuse(.unsupported, "dsv41_tp: serves a two-Mac tensor pair only; this tensor group is not two ranks");
        return null;
    }
    dist = d.*;
    const s: mlx.mlx_stream = .{ .ctx = ctx.stream.ctx };
    expert_vote.Setting.logUnusable();
    const refused = agreeToLoad(d.rank, readiness(ctx, s, d.rank), drafting(ctx), out) catch |e| blk: {
        std.log.err("dsv41_tp: the ranks' load check failed: {t}", .{e});
        out.* = Verdict.named(.failed, @errorName(e));
        break :blk null;
    };
    if (refused) |r| std.log.warn("dsv41_tp: rank {d} refused the load: {s}", .{ r, out.why.slice() });
    if (!out.isOk()) return null;
    return loadModel(ctx, s, d.rank) catch |e| {
        std.log.err("dsv41_tp: load failed: {t}", .{e});
        out.* = switch (@as(anyerror, e)) {
            error.OutOfMemory => Verdict.refuse(.failed, "dsv41_tp: out of memory"),
            else => Verdict.named(.failed, @errorName(e)),
        };
        return null;
    };
}

/// What a rank finds before it reads any weight. Each refusal names itself the same way on both ranks.
const Readiness = enum(i32) {
    ok,
    no_gpu,
    no_nax,
    wrong_part,
    bad_table,

    fn why(r: Readiness) []const u8 {
        return switch (r) {
            .ok => "",
            .no_gpu => "dsv41_tp: its kernels need a physical Apple GPU on both Macs",
            .no_nax => "dsv41_tp: its prompt path runs on the GPU matrix units (Apple M5 or later) of both Macs; serve the pack without mlx-serve-dsv41_tp.json on this pair",
            .wrong_part => "dsv41_tp: a rank's Engram tables are cut for another rank (EngramCutPartMismatch)",
            .bad_table => "dsv41_tp: a rank's Engram tables are missing or damaged (its log names the table)",
        };
    }
};

fn readiness(ctx: *const abi.LoadCtx, s: mlx.mlx_stream, rank: u32) Readiness {
    if (!mlx.metalKernelsAvailable() or !mlx.streamIsGpu(s) or mlx.virtualGpu()) return .no_gpu;
    if (!device.naxAvailable()) return .no_nax;
    return tablesReady(config.of(ctx.parsed), ctx.model_dir.slice(), rank);
}

/// Every Engram table's header against the config and this rank.
fn tablesReady(c: *const config.Config, dir: []const u8, rank: u32) Readiness {
    for (c.dsv41_engram_layers[0..c.dsv41_n_engram_layers], 0..) |layer, k| {
        var t = engram.Table.openFor(gpa, dir, layer, c.dsv41_engram_rows[k], c.dsv41_engram_head_dim, .{ .rank = rank, .size = 2 }) catch |e| {
            std.log.warn("dsv41_tp: rank {d}'s Engram table of layer {d}: {t}", .{ rank, layer, e });
            return if (e == error.EngramCutPartMismatch) .wrong_part else .bad_table;
        };
        t.close();
    }
    return .ok;
}

/// The words of a rank's load check: as many as a control message of the host's, so a worker that failed before its load
/// (whose failure message is then what this gather receives) reads as a refusal here.
const check_words = 8;
const check_magic: i32 = 0x44533431;

/// Whether this load drafts: the pack parsed with a drafter and this launch did not turn it off.
fn drafting(ctx: *const abi.LoadCtx) bool {
    return config.drafts(ctx.parsed) and config.draftsAllowed(ctx.settings_json.slice());
}

/// What this Mac's kernels follow from: its GPU, by which MLX also cuts its products, then macOS 27's launches and TF32.
/// Both ranks run the indexer, the compressor, the router and the norms whole, so where these differ the ranks round the
/// same rows differently, and no error says so.
fn kernelWords() [2]i32 {
    const d = device.device();
    const gpu = (d.gen & 0xff) << 24 | @as(u32, d.dies) << 16 | (d.gpu_cores & 0xffff);
    return .{ @bitCast(gpu), @as(i32, @intFromBool(int8_head.available())) << 1 | @intFromBool(device.tf32Matmul()) };
}

/// Both ranks gather each other's readiness before either reads a weight, and refuse together by the first rank's name
/// that is not ready: alone, one rank would load for minutes and then wait on a peer that refused. Returns that rank.
fn agreeToLoad(rank: u32, mine: Readiness, drafts: bool, out: *Verdict) !?usize {
    const kernels = kernelWords();
    const row = [check_words]i32{ check_magic, @bitCast(plan_word), @intFromBool(drafts), expert_vote.Setting.requested().word(), kernels[0], kernels[1], @intCast(rank), @backingInt(mine) };
    var all: [2 * check_words]i32 = undefined;
    try gatherWords(&row, &all);
    for ([_][]const i32{ all[0..check_words], all[check_words..] }, 0..) |peer, i| {
        if (peer[0] != check_magic) {
            out.* = Verdict.refuse(.failed, "dsv41_tp: the other rank failed before its load (its log says why): the same pack and this plugin must be on both Macs");
            return null;
        }
        if (peer[1] != row[1]) {
            out.* = Verdict.refuse(.unsupported, "dsv41_tp: the two Macs run different builds of this plugin");
            return null;
        }
        if (peer[2] != row[2]) {
            out.* = Verdict.refuse(.unsupported, "dsv41_tp: one Mac loads the pack's drafter and the other does not: give the model the same mtp setting on both");
            return null;
        }
        if (peer[3] != row[3]) {
            out.* = Verdict.refuse(.unsupported, "dsv41_tp: DSV41TP_EXPERT_VOTE must match on both Macs");
            return null;
        }
        const r = std.enums.fromInt(Readiness, peer[check_words - 1]) orelse return error.Dsv41TpLoadCheck;
        if (r == .ok) continue;
        out.* = .{ .code = .unsupported, .why = .of(r.why()) };
        return i;
    }
    if (all[4] != all[check_words + 4]) {
        out.* = Verdict.refuse(.unsupported, "dsv41_tp: the two Macs have different GPUs and would round the same rows differently: pair Macs with the same chip and GPU cores");
    } else if (all[5] != all[check_words + 5]) {
        out.* = Verdict.refuse(.unsupported, "dsv41_tp: the two Macs would run different kernels: put both on macOS 27 or later, or both on an older one, with the same MLX_ENABLE_TF32");
    }
    return null;
}

/// `row` of both ranks, in rank order.
fn gatherWords(row: []const i32, all: []i32) !void {
    const x = mlx.mlx_array_new_data(row.ptr, &[_]c_int{ 1, @intCast(row.len) }, 2, .int32);
    defer _ = mlx.mlx_array_free(x);
    const g = try collective(.gather)(x);
    defer _ = mlx.mlx_array_free(g);
    try mlx.check(mlx.mlx_array_eval(g));
    if (mlx.mlx_array_size(g) != all.len) return error.Dsv41TpHeaderShape;
    @memcpy(all, (mlx.mlx_array_data_int32(g) orelse return error.NoData)[0..all.len]);
}

fn loadModel(ctx: *const abi.LoadCtx, s: mlx.mlx_stream, rank: u32) !*Model {
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = ctx.model_dir.slice();
    const m = try gpa.create(Model);
    errdefer gpa.destroy(m);
    m.* = .{ .cfg = config.of(ctx.parsed).*, .s = s, .weights = try dsv41.loadPack(io, gpa, dir, drafting(ctx)), .mdl = undefined };
    errdefer m.weights.deinit();
    m.dir = try gpa.dupeSentinel(u8, dir, 0);
    errdefer gpa.free(m.dir);
    const sh: kit.weights.shard.Shard = .{ .rank = rank, .size = 2, .stages = true };
    try shard.shardExperts(&m.weights, sh);
    dsv41.clusterHooks().tp_sum = collective(.sum);
    dsv41.clusterHooks().tp_gather = collective(.gather);
    errdefer dsv41.clusterHooks().* = .{};
    m.mdl = try dsv41.init(gpa, &m.cfg, &m.weights, s, .{ .tp = sh, .pack_dir = dir, .drafts = drafting(ctx) });
    return m;
}

fn unload(mp: *anyopaque) callconv(.c) void {
    const m: *Model = @ptrCast(@alignCast(mp));
    m.ahead.clear();
    var it = m.slots.valueIterator();
    while (it.next()) |st| {
        st.*.deinit();
        gpa.destroy(st.*);
    }
    m.slots.deinit(gpa);
    m.mdl.deinit();
    m.weights.deinit();
    dsv41.clusterHooks().* = .{};
    gpa.free(m.dir);
    gpa.destroy(m);
}

/// One forward, the same on both ranks: the host hands each rank the same mode, slots, ids, positions and logits mode. One
/// slot's rows run alone (a prompt comes whole, `Caps.whole_prompt_prefill`), several slots' next tokens as one step.
fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    const ids = f.tokens.slice();
    const served = unserved(f, if (f.media.ctx != null) m.mdl.imageRows(ids) else 0, m.cfg.hidden_size);
    if (!served.isOk()) return served;
    const ablates = ablationServed(m, f);
    if (!ablates.isOk()) return ablates;
    for (ids) |t| if (t >= m.cfg.vocab_size) return Verdict.refuse(.failed, "dsv41_tp: token id past the vocabulary");
    const slots: []const u32 = if (f.slots.len > 0) f.slots.slice() else &.{0};
    const positions: []const u32 = if (f.positions.len > 0) f.positions.slice() else &.{0};
    const fresh = f.mode != .batched_rows and positions[0] == 0;
    if (!fresh) for (slots, positions) |slot, pos| if (m.at(slot, pos) == null) return Verdict.refuse(.failed, "dsv41_tp: the position does not follow the slot's state");
    var pics: images.Rows = if (f.media.ctx == null) .{} else m.pictures(ids, .{ .ctx = f.media.ctx }) catch |e| return Verdict.named(.failed, @errorName(e));
    defer pics.deinit(gpa);
    // A long tail of a prompt whose start is held asks too: its first chunk's rows are read as a fresh one's are.
    const whole = if (fresh or (f.mode != .batched_rows and ids.len > dsv41.LEAD_MIN)) blk: {
        const hist: []const u32 = if (fresh) &.{} else m.at(slots[0], positions[0]).?.hist.items;
        break :blk checkRanksAgree(ids, pics.keys, f.logits, dsv41.firstWhole(m.mdl, hist, positions[0], ids)) catch |e| {
            std.log.err("dsv41_tp: the ranks do not hold the same prompt: {t}", .{e});
            return Verdict.named(.failed, @errorName(e));
        };
    } else false;
    const progress = if (f.size >= @offsetOf(abi.Forward, "progress") + @sizeOf(?*u64)) f.progress else null;
    const logits = (if (f.mode == .batched_rows) runBatch(m, slots, ids, f.logits) else runArmed(m, f, slots[0], ids, positions[0], whole, progress, pics)) catch |e| {
        // Some layers hold the step's rows and some do not: a retry at the same position must not find these states.
        for (slots) |slot| m.drop(slot);
        std.log.err("dsv41_tp: the forward failed: {t}", .{e});
        return Verdict.named(.failed, @errorName(e));
    };
    out.logits = .{ .ctx = logits.ctx };
    return .ok;
}

/// `.ok` where `f`'s ablations are ones this plugin runs and continue the rows their slots hold. Both ranks get the same
/// tables, so both refuse or neither does, before any collective.
fn ablationServed(m: *const Model, f: *const abi.Forward) Verdict {
    ablation.check(f, m.cfg.hidden_size, m.mdl.n_layers) catch |e| return .{ .code = .unsupported, .why = .of(switch (e) {
        error.AblationSites => "dsv41_tp: only a layered ablation profile whose one site is attn",
        error.AblationKey => "dsv41_tp: an ablation needs the host's key",
        else => "dsv41_tp: the ablation table does not fit the model",
    }) };
    for (f.slots.slice(), f.positions.slice(), 0..) |slot, pos, k| {
        const st = m.at(slot, pos) orelse continue;
        if (!ablation.continues(st, f, k)) return Verdict.refuse(.failed, "dsv41_tp: the slot's rows were computed under another ablation");
    }
    return .ok;
}

/// `.ok` where this route serves `f`, else the refusal that names what it does not. `image_rows`: the picture positions in
/// its ids, each of which needs a row of `hidden` in its media.
fn unserved(f: *const abi.Forward, image_rows: usize, hidden: usize) Verdict {
    const no = struct {
        fn no(comptime why: []const u8) Verdict {
            return Verdict.refuse(.unsupported, "dsv41_tp: " ++ why);
        }
    }.no;
    if (f.mode == .verify) return no("no speculative decoding by the engine's own drafters");
    if (f.capture_layers.len > 0) return no("no layer capture");
    if (f.embeds.ctx != null) return no("token ids only, no embeddings");
    if (f.media.ctx != null) {
        if (image_rows == 0) return no("media with no picture position in its ids");
        if (!f.prefill or f.mode == .batched_rows) return no("pictures in a prompt step only");
        if (f.media_offset != 0 or mlx.mlx_array_size(.{ .ctx = f.media.ctx }) != image_rows * hidden) return no("a prompt step brings the rows of its own picture positions");
    }
    if (f.rows == 0 or f.ids.ctx != null) return no("the tensor route hands the ids on the host");
    if (f.mode != .batched_rows) {
        if (f.slots.len > 1 or f.positions.len > 1) return no("several slots' rows only as a batched decode step");
        return if (f.tokens.len != f.rows) no("the tensor route hands the ids on the host") else .ok;
    }
    if (f.rows != 1) return no("a batched step takes one token a slot (no batched verify or prompt)");
    if (f.slots.len == 0 or f.tokens.len != f.slots.len or f.positions.len != f.slots.len) return no("a batched step takes a token and a position a slot");
    const slots = f.slots.slice();
    for (slots, 0..) |s, k| if (std.mem.indexOfScalar(u32, slots[0..k], s) != null) return no("a slot twice in one batched step");
    return .ok;
}

/// Every slot's next token, the logits `[slots, vocab]` in the host's order. Past `batch.max_states` slots the steps run one
/// after another, cut alike on both ranks.
fn runBatch(m: *Model, slots: []const u32, ids: []const u32, want: abi.Logits) !A {
    var sc = dsv41.Scope.init(gpa, m.s);
    defer sc.deinit();
    var parts: std.ArrayList(A) = .empty;
    defer parts.deinit(gpa);
    var lo: usize = 0;
    while (lo < slots.len) {
        const hi = @min(slots.len, lo + batch.max_states);
        var states: [batch.max_states]*dsv41.State = undefined;
        for (slots[lo..hi], states[0 .. hi - lo]) |slot, *st| st.* = m.slots.get(slot).?;
        // A lone slot's step is the one-slot step.
        const y = if (hi - lo == 1) try dsv41.extendLast(m.mdl, gpa, states[0], ids[lo..hi], .{}) else try batch.step(m.mdl, gpa, states[0 .. hi - lo], ids[lo..hi]);
        try parts.append(gpa, try sc.keep(y));
        lo = hi;
    }
    return handOut(m, sc.out(try sc.concat(parts.items, 0)), want);
}

/// `logits` (freed here) as the host takes them, `[rows, vocab]`; evaluated and dropped where it asks for none.
fn handOut(m: *const Model, logits: A, want: abi.Logits) !A {
    defer _ = mlx.mlx_array_free(logits);
    if (want == .none) {
        // Both ranks finish the step's collectives here: the host evaluates nothing it was not handed.
        try mlx.check(mlx.mlx_array_eval(logits));
        return .{ .ctx = null };
    }
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_reshape(&o, logits, &[_]c_int{ -1, @intCast(m.mdl.vocab) }, 2, m.s));
    return o;
}

pub const native_drafter: abi.NativeDrafter = .{
    .step = &draftStep,
    .verify = &draftVerify,
    .finish = &draftFinish,
    .active = &draftsHere,
    .verify_group = &draftVerifyGroup,
    .finish_group = &draftFinishGroup,
    .group_width = &groupWidth,
    .step_group = &draftStepGroup,
};

fn groupWidth(mp: *anyopaque) callconv(.c) u32 {
    const m: *Model = @ptrCast(@alignCast(mp));
    return @intCast(m.mdl.batch.group_slots);
}

/// Whether this load drafts: the stages are in the pack and the launch left them on.
fn draftsHere(mp: *anyopaque) callconv(.c) bool {
    const m: *Model = @ptrCast(@alignCast(mp));
    return m.mdl.dspark != null;
}

/// One request's draft round: the committed token and the drafts after it, verified.
const Round = struct {
    slot: u32,
    st: *dsv41.State,
    /// The rows' ids, the committed token first.
    ids: [1 + round.max_drafts]u32,
    block: round.Block = .{},
    /// The drafter made the block (its confidences teach `State.calib`); the host copied it from the context otherwise.
    drafted: bool = false,
};

/// `.ok` where a round can start at `f`'s slot, else the refusal that names why not. Nothing has moved.
fn roundServed(m: *Model, f: *const abi.Forward) Verdict {
    const no = struct {
        fn no(comptime why: []const u8) Verdict {
            return Verdict.refuse(.unsupported, "dsv41_tp: " ++ why);
        }
    }.no;
    if (m.mdl.dspark == null) return no("this load has no drafter");
    if (f.rows != 1 or f.slots.len != 1 or f.tokens.len != 1 or f.positions.len != 1) return no("a draft round takes one request and its one committed token");
    if (f.tokens.slice()[0] >= m.cfg.vocab_size) return Verdict.refuse(.failed, "dsv41_tp: token id past the vocabulary");
    const copy = f.draft_ids.slice();
    for (copy[0..round.allowed(copy, f.accept_cap, f.stop_ids.slice())]) |id| {
        if (id >= m.cfg.vocab_size) return Verdict.refuse(.failed, "dsv41_tp: copied draft id past the vocabulary");
    }
    if (m.at(f.slots.slice()[0], f.positions.slice()[0]) == null) return Verdict.refuse(.failed, "dsv41_tp: the position does not follow the slot's state");
    return ablationServed(m, f);
}

/// How many tokens the stages draft for each of `slots` requests.
fn draftWidth(m: *const Model, slots: usize) usize {
    return round.stageWidth(m.mdl.dspark.?.block, slots, round.stageRows(m.mdl.batch.round_rows, dsv41.tp_moe_cap));
}

/// The host can mix copies, stage drafts and plain tokens in one verify. Compact just the stage
/// inputs, then put every block back in host order for the single trunk pass.
fn openRounds(m: *Model, fs: []const abi.Forward, rounds: []Round, results: []A, greedy_mask: ?A) !void {
    var all: [round.max_slots]*dsv41.State = undefined;
    var states: [round.max_slots]*dsv41.State = undefined;
    var first: [round.max_slots]u32 = undefined;
    var drafts: [round.max_slots]?*round.Block = undefined;
    var ready: [round.max_slots]?*round.Block = @splat(null);
    var count: usize = 0;
    const limit = m.mdl.batch.round_rows;
    const width = draftWidth(m, fs.len);
    var early: usize = 0;
    for (fs, rounds, all[0..fs.len]) |*f, *r, *known| {
        const slot = f.slots.slice()[0];
        const st = m.at(slot, f.positions.slice()[0]).?;
        known.* = st;
        r.* = .{ .slot = slot, .st = st, .ids = undefined };
        r.ids[0] = f.tokens.slice()[0];
        if (f.draft_ids.len > 0) {
            r.block.n = round.allowed(f.draft_ids.slice(), f.accept_cap, f.stop_ids.slice());
            @memcpy(r.block.ids[0..r.block.n], f.draft_ids.slice()[0..r.block.n]);
        } else if (f.accept_cap > 0) {
            r.drafted = true;
            if (m.ahead.place(slot, st.n, r.ids[0], width)) |i| {
                ready[i] = &r.block;
                early += 1;
                continue;
            }
            states[count] = st;
            first[count] = r.ids[0];
            drafts[count] = &r.block;
            count += 1;
        }
    }
    if (early > 0) try dspark.read(m.ahead.picked, ready[0..m.ahead.n], width);
    m.ahead.clear();
    try dspark.catchUp(m.mdl, gpa, all[0..fs.len]);
    try dspark.draft(m.mdl, gpa, states[0..count], first[0..count], drafts[0..count], width);
    var blocks: [round.max_slots]batch.Block = undefined;
    var rows = fs.len;
    for (fs, rounds) |*f, *r| {
        if (r.drafted) {
            const n = round.allowed(r.block.ids[0..r.block.n], f.accept_cap, f.stop_ids.slice());
            r.block.n = round.worth(&r.block, n, &r.st.calib, f.round_ms.slice());
        }
        rows += r.block.n;
    }
    // Long copies can push even a three-token stage past the limit.
    // Split verifies retain the full width requested by the sampling host, up to what one pass holds.
    const most = if (greedy_mask != null) limit else batch.max_rows;
    if (rows > most) {
        var offers: [round.max_slots]round.Offer = undefined;
        for (rounds, offers[0..fs.len]) |*r, *o| {
            o.* = .from(&r.block, if (r.drafted) &r.st.calib else null, &r.st.copies);
        }
        round.fit(offers[0..fs.len], most);
        for (rounds, offers[0..fs.len]) |*r, o| r.block.n = o.keep;
    }
    for (fs, rounds, blocks[0..fs.len]) |*f, *r, *block| {
        @memcpy(r.ids[1..][0..r.block.n], r.block.ids[0..r.block.n]);
        block.* = .{ .st = r.st, .ids = r.ids[0 .. 1 + r.block.n], .law = if (greedy_mask != null) lawOf(f) else .{} };
    }
    try batch.verify(m.mdl, gpa, blocks[0..fs.len], results, greedy_mask);
}

/// Commits the round's token and its first `accepted` drafts; the rest leave no trace.
fn closeRound(m: *Model, r: *const Round, accepted: u32) !void {
    std.debug.assert(accepted <= r.block.n);
    try r.st.settle(m.mdl, 1 + accepted);
    if (!r.drafted and r.block.n != 0) r.st.copies.observe(kit.spec.rounds.CopyStats.STRONG, r.block.n, accepted);
    if (r.drafted) for (r.block.sure[0..@min(r.block.n, accepted + 1)], 0..) |c, k| r.st.calib.observe(c, k < accepted);
}

/// A pass broke off with some layers advanced. Drop every participating state.
fn roundLost(m: *Model, rounds: []const Round, e: anyerror) Verdict {
    m.n_open = 0;
    m.ahead.clear();
    for (rounds) |*r| m.drop(r.slot);
    std.log.err("dsv41_tp: the draft round failed: {t}", .{e});
    return Verdict.named(.failed, @errorName(e));
}

/// A greedy request's round, whole (`NativeDrafter.step`). Every rank runs it and ends on the same tokens: the drafts, how
/// many are verified and the trunk's picks all come from gathered words and the host's own.
fn draftStep(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    const served = roundServed(m, f);
    if (!served.isOk()) return served;
    if (m.n_open != 0) return Verdict.refuse(.failed, "dsv41_tp: a verify is still open");
    const one: *[1]abi.ForwardOut = @ptrCast(out);
    stepRounds(m, &.{f.*}, one) catch |e| return roundLost(m, m.open[0..1], e);
    return .ok;
}

fn lawOf(f: *const abi.Forward) sampled.Law {
    if (f.size < @offsetOf(abi.Forward, "min_p") + @sizeOf(f32)) return .{};
    return .{ .temperature = f.draft_temperature, .top_p = f.top_p, .top_k = f.top_k, .min_p = f.min_p, .seed = f.draft_seed };
}

fn lawServed(f: *const abi.Forward) bool {
    if (f.size < @offsetOf(abi.Forward, "min_p") + @sizeOf(f32)) return false;
    const law = lawOf(f);
    return std.meta.eql(law, .{}) or (law.temperature > 0 and law.serves());
}

/// The host sends the same sampling fields to both ranks and shares one model mask across all slots.
/// A slot whose law the fused round does not draw sends the whole group back to verify_group before we start any collective.
fn draftStepGroup(mp: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    // Alone only a sampled request comes here: a greedy one has `step`.
    if (n == 0 or n > m.mdl.batch.group_slots or (n == 1 and fs[0].draft_temperature == 0)) return Verdict.refuse(.unsupported, "dsv41_tp: invalid group width");
    if (m.mdl.tp.size != 2 or m.mdl.tp.rank > 1) return Verdict.refuse(.unsupported, "dsv41_tp: greedy groups require a tensor pair");
    const mask: A = .{ .ctx = fs[0].suppress_mask.ctx };
    for (fs[0..n]) |*f| {
        if (!lawServed(f)) return Verdict.refuse(.unsupported, "dsv41_tp: sampled groups need a split verify");
        if (f.suppress_mask.ctx != mask.ctx) return Verdict.refuse(.unsupported, "dsv41_tp: greedy slots must share a suppress mask");
    }
    if (mask.ctx != null and (mlx.mlx_array_dtype(mask) != .bool_ or !std.mem.eql(c_int, mlx.getShape(mask), &.{@intCast(m.mdl.vocab)})))
        return Verdict.refuse(.failed, "dsv41_tp: expected a boolean suppress mask over the vocabulary");
    if (m.n_open != 0) return Verdict.refuse(.failed, "dsv41_tp: a verify is still open");
    const served = groupServed(m, fs[0..n]);
    if (!served.isOk()) return served;
    stepRounds(m, fs[0..n], outs[0..n]) catch |e| return roundLost(m, m.open[0..n], e);
    return .ok;
}

/// Evaluate all winner IDs together, then settle each slot to its own prefix in host order.
fn stepRounds(m: *Model, fs: []const abi.Forward, outs: []abi.ForwardOut) !void {
    const rounds = m.open[0..fs.len];
    var picks: [round.max_slots]A = undefined;
    const ids = picks[0..fs.len];
    try openRounds(m, fs, rounds, ids, .{ .ctx = fs[0].suppress_mask.ctx });
    defer for (ids) |id| {
        _ = mlx.mlx_array_free(id);
    };
    try dsv41.evalAll(ids);
    var accepted: [round.max_slots]u32 = undefined;
    var words: [batch.max_rows]i32 = undefined;
    var rows: usize = 0;
    for (rounds, ids) |*r, id| {
        const n = 1 + r.block.n;
        @memcpy(words[rows..][0..n], (mlx.mlx_array_data_int32(id) orelse return error.NoData)[0..n]);
        rows += n;
    }
    if (m.mdl.batch.draws.sampled) try m.mdl.batch.draws.settle(gpa, m.mdl, words[0..rows]);
    var at: usize = 0;
    for (rounds, outs, accepted[0..fs.len]) |*r, *out, *keep| {
        const n = 1 + r.block.n;
        const best = words[at..][0..n];
        at += n;
        keep.* = round.kept(best, r.ids[1..n]);
        out.round = .{ .n = 1 + keep.*, .accepted = keep.*, .next_token = @intCast(best[keep.*]), .rows = n };
        @memcpy(out.round.tokens[0..out.round.n], r.ids[0..out.round.n]);
    }
    // The ABI returns only committed tokens. The solo test also needs the first refused proposal.
    if (@import("builtin").is_test and fs.len == 1) Driven.last_block = rounds[0].block;
    try closeRounds(m, rounds, accepted[0..fs.len], outs);
    try draftAhead(m, fs, rounds, outs);
}

/// Submits the drafts the next round needs if every request goes on. One whose next token ends it is left out, and so is a
/// solo request the host copied for: it mostly copies again.
fn draftAhead(m: *Model, fs: []const abi.Forward, rounds: []const Round, outs: []const abi.ForwardOut) !void {
    if (rounds.len == 1 and !rounds[0].drafted) return;
    const a = &m.ahead;
    var states: [round.max_slots]*dsv41.State = undefined;
    var first: [round.max_slots]u32 = undefined;
    for (fs, rounds, outs) |*f, *r, *out| {
        const next = out.round.next_token;
        if (std.mem.indexOfScalar(u32, f.stop_ids.slice(), next) != null) continue;
        states[a.n] = r.st;
        first[a.n] = next;
        a.lanes[a.n] = .{ .slot = r.slot, .pos = r.st.n, .first = next };
        a.n += 1;
    }
    if (a.n == 0) return;
    a.width = draftWidth(m, a.n);
    a.picked = try dspark.submit(m.mdl, gpa, states[0..a.n], first[0..a.n], a.width);
}

/// Solo sampling uses the same split round. The drafts are point masses, so the host needs no draft_probs.
fn draftVerify(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    return draftVerifyGroup(mp, @ptrCast(f), @ptrCast(out), 1);
}

fn draftFinish(mp: *anyopaque, accepted: u32, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (m.n_open != 1) return Verdict.refuse(.failed, "dsv41_tp: no solo verify is open");
    return draftFinishGroup(mp, &.{m.open[0].slot}, &.{accepted}, @ptrCast(out), 1);
}

/// Validate the entire input before either rank starts a collective.
fn groupServed(m: *Model, fs: []const abi.Forward) Verdict {
    for (fs, 0..) |*f, i| {
        if (f.mode != .verify) return Verdict.refuse(.unsupported, "dsv41_tp: expected a verify input");
        const served = roundServed(m, f);
        if (!served.isOk()) return served;
        for (fs[0..i]) |*prev| if (prev.slots.slice()[0] == f.slots.slice()[0])
            return Verdict.refuse(.failed, "dsv41_tp: duplicate slot in a verify group");
    }
    return .ok;
}

fn draftVerifyGroup(mp: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (n == 0 or n > m.mdl.batch.group_slots) return Verdict.refuse(.unsupported, "dsv41_tp: invalid verify group width");
    m.discard();
    const served = groupServed(m, fs[0..n]);
    if (!served.isOk()) return served;
    const rounds = m.open[0..n];
    var logits: [round.max_slots]A = undefined;
    openRounds(m, fs[0..n], rounds, logits[0..n], null) catch |e| return roundLost(m, rounds, e);
    m.n_open = n;
    for (rounds, logits[0..n], outs[0..n]) |*r, x, *out| {
        const rows = 1 + r.block.n;
        out.logits = .{ .ctx = x.ctx };
        out.round = .{ .n = rows, .rows = rows, .position = r.st.verify.?.n0 };
        @memcpy(out.round.tokens[0..rows], r.ids[0..rows]);
    }
    // The host samples, decides each prefix and broadcasts its verdict.
    return .ok;
}

/// Rank zero sends the count of accepted drafts after each slot's committed token. Check every
/// count and the original order before settling even the first slot.
fn draftFinishGroup(mp: *anyopaque, slots: [*]const u32, accepted: [*]const u32, outs: [*]abi.ForwardOut, n: u32) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (n == 0 or n != m.n_open) return Verdict.refuse(.failed, "dsv41_tp: no matching verify group");
    const rounds = m.open[0..n];
    for (rounds, slots[0..n], accepted[0..n]) |*r, slot, keep| {
        if (slot != r.slot or keep > r.block.n) return Verdict.refuse(.failed, "dsv41_tp: slot or accepted count does not match the verify");
    }
    m.n_open = 0;
    closeRounds(m, rounds, accepted[0..n], outs[0..n]) catch |e| return roundLost(m, rounds, e);
    return .ok;
}

fn closeRounds(m: *Model, rounds: []const Round, accepted: []const u32, outs: []abi.ForwardOut) !void {
    if (rounds.len > 1) {
        var states: [round.max_slots]*dsv41.State = undefined;
        for (rounds, states[0..rounds.len]) |*r, *st| st.* = r.st;
        try dspark.commitGroup(m.mdl, gpa, states[0..rounds.len], accepted);
    }
    for (rounds, accepted, outs) |*r, keep, *out| {
        try closeRound(m, r, keep);
        out.round.position = r.st.n;
    }
}

/// The settings every cut of a prompt and of a batch follows from, checked at load: equal builds cut alike.
const plan_word: u32 = @truncate(std.hash.Wyhash.hash(0, version ++ std.fmt.comptimePrint(" chunk={d} step={d} group={d}", .{ dsv41.prompt_chunk, batch.max_states, round.max_slots })));

/// A prompt's first forward, before anything is built: both ranks' rows, logits mode and ids gathered and compared. The
/// host hands both ranks the same forward and nothing else tells a rank what the other runs, so a difference fails the
/// forward by name instead of hanging a collective. `pics`: the keys of the step's picture rows. Returns whether both
/// ranks would run its first chunk whole (`whole`).
fn checkRanksAgree(ids: []const u32, pics: []const u64, want: abi.Logits, whole: bool) !bool {
    var chain: images.Chain = .{};
    chain.add(pics);
    const h = chain.mix(std.hash.Wyhash.hash(1, std.mem.sliceAsBytes(ids)));
    const words = [_]i32{ @intCast(ids.len), @backingInt(want), @bitCast(@as(u32, @truncate(h))), @bitCast(@as(u32, @truncate(h >> 32))), @intFromBool(whole) };
    var got: [2 * words.len]i32 = undefined;
    try gatherWords(&words, &got);
    const same = words.len - 1;
    if (!std.mem.eql(i32, got[0..same], got[words.len..][0..same])) return error.Dsv41TpRanksDisagree;
    return got[same] != 0 and got[words.len + same] != 0;
}

/// `run` under `f`'s ablation, which the slot's state takes first.
fn runArmed(m: *Model, f: *const abi.Forward, slot: u32, ids: []const u32, pos: usize, whole: bool, progress: ?*u64, pics: images.Rows) !A {
    const st = m.at(slot, pos) orelse if (pos == 0) try m.start(slot) else return error.Dsv41TpPosition;
    try ablation.arm(m.mdl, st, f, 0);
    return run(m, slot, ids, pos, f.logits, whole, progress, pics);
}

/// One slot's rows at `pos`. A fresh prompt runs as the server's own pair runs it: every id but the last in chunks, the last
/// as a step of its own. `whole`: as `dsv41.armPrompt`'s. `pics`: the rows of the ids' picture positions.
fn run(m: *Model, slot: u32, ids: []const u32, pos: usize, want: abi.Logits, whole: bool, progress: ?*u64, pics: images.Rows) !A {
    const mdl = m.mdl;
    const st = m.at(slot, pos) orelse if (pos == 0) try m.start(slot) else return error.Dsv41TpPosition;
    const pending = st.prefix.prompt;
    if (pending.len != 0 and (pos >= pending.len or !std.mem.eql(u32, pending[pos..], ids)))
        return error.Dsv41TpPromptMismatch;
    var sc = dsv41.Scope.init(gpa, m.s);
    defer sc.deinit();
    var at: usize = 0;
    var left = pics;
    if ((pos == 0 or pending.len != 0) and want != .all_rows) {
        try dsv41.armPrompt(mdl, st, if (pending.len != 0) pending else ids, whole);
        const prefix = ids.len - 1;
        while (at < prefix) {
            const end = dsv41.chunkEnd(mdl, pos + at, pos + prefix) - pos;
            const chunk, left = try left.split(&sc, if (left.keys.len > 0) mdl.imageRows(ids[at..end]) else 0);
            try dsv41.extendPrompt(mdl, gpa, st, ids[at..end], ids.len - end, chunk);
            at = end;
            if (progress) |p| @atomicStore(u64, p, at, .monotonic);
        }
        try st.prefix.finish(m, m.s, st);
    } else if (pending.len != 0) st.prefix.deinit();
    const logits = try (if (want == .all_rows) dsv41.extendAll(mdl, gpa, st, ids, left) else dsv41.extendLast(mdl, gpa, st, ids[at..], left));
    if (progress) |p| @atomicStore(u64, p, ids.len, .monotonic);
    return handOut(m, logits, want);
}

/// The host is done with `slot`'s request (its end or its cancellation), on every rank.
fn releaseSlot(mp: *anyopaque, slot: u32) callconv(.c) void {
    const m: *Model = @ptrCast(@alignCast(mp));
    m.drop(slot);
}

/// A KV source grows its compressed rows; a compressed layer that is not one reads the last source at or above it;
/// a ratio-0 layer keeps its window. All of it lives in the module's per-slot states, never in the engine's cache.
fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    _ = span;
    const c = config.of(p);
    const n = @min(c.num_hidden_layers, cap);
    var source: i16 = -1;
    for (out[0..n], 0..) |*l, li| {
        const ratio = c.dsv4_compress_ratios[li];
        const own = (c.dsv41_kv_sources >> @intCast(li)) & 1 != 0;
        if (own) source = @intCast(li);
        l.* = if (ratio == 0)
            .{ .kind = .sliding, .window = c.sliding_window, .kv_heads = 1, .k_dim = c.head_dim }
        else
            .{ .kind = .full, .kv_source = if (own) -1 else source, .kv_heads = 1, .k_dim = c.head_dim / ratio };
    }
    return n;
}

fn stateBytes(mp: *anyopaque) callconv(.c) u64 {
    const m: *Model = @ptrCast(@alignCast(mp));
    var bytes: u64 = 0;
    var it = m.slots.valueIterator();
    while (it.next()) |st| bytes += @sizeOf(dsv41.State) + dsv41.stateBytes(st.*);
    return bytes;
}

/// The plugin reads its own weights (`dsv41.loadPack`) and cuts its half itself, so the engine keeps none.
fn keepNone(_: *const abi.Parsed, _: abi.Str) callconv(.c) bool {
    return false;
}

fn residentBytes(p: *const abi.Parsed, model_dir: abi.Str, settings_json: abi.Str, shards: u64, out: *u64) callconv(.c) Verdict {
    _ = settings_json;
    out.* = dsv41.residentDiskBytes(gpa, model_dir.slice(), config.of(p), shards, config.drafts(p)) catch |e| return Verdict.named(.failed, @errorName(e));
    return .ok;
}

fn distPlan(_: *const abi.Parsed, _: u32, _: [*]abi.LayerSpan, _: u32) callconv(.c) u32 {
    return 0;
}

fn distServe(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) Verdict {
    return Verdict.refuse(.unsupported, "dsv41_tp: a tensor pair only, never a layer split");
}

/// Two ranks, each holding half of every head, output group and expert width in whole quant groups.
fn supportsTensor(p: *const abi.Parsed, hosts: u32) callconv(.c) bool {
    const c = config.of(p);
    const group = @max(c.quant_group_size, 1);
    const out_rows = c.dsv4_o_groups * c.dsv4_o_lora_rank; // `wo_b`'s input, cut like the experts' down rows
    return hosts == 2 and c.num_attention_heads % 2 == 0 and c.dsv4_o_groups % 2 == 0 and
        out_rows % (2 * group) == 0 and c.moe_intermediate_size % (2 * group) == 0;
}

fn noPipeline(_: *const abi.Parsed, _: u32) callconv(.c) bool {
    return false;
}

/// The oracle's tiny V4.1 pack, marked for a pair. The suite's load has no tensor group, so the load refuses it as
/// unsupported, by name.
pub fn conformanceFixture(a: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    const files = try fixture.v41Files(a, 7);
    const marked = try a.alloc(kit.sdk.fixture.File, files.len + 1);
    @memcpy(marked[0..files.len], files);
    marked[files.len] = .{ .name = config.marker, .bytes = "{}\n" };
    return .{ .files = marked };
}

// ── tests ──

const testing = std.testing;
const pair_test = @import("src/pair_test.zig");
const batch_test = @import("src/batch_test.zig");
const draft_test = @import("src/draft_test.zig");

fn noCollective(_: ?*anyopaque, _: abi.Array, _: *abi.Array) callconv(.c) Verdict {
    return Verdict.refuse(.failed, "no collective in a test");
}

test "dsv41_tp: a load off a two-rank tensor group is refused by name, before anything loads" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const fx = try conformanceFixture(arena.allocator());
    const mem: kit.sdk.fixture.MemDir = .{ .files = fx.files };
    const dir = mem.packDir();
    try testing.expectEqual(abi.Claim.by_marker, config.claims(.of("deepseek_v41"), .of(fixture.v41_config), &dir));
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&dir, .of(fixture.v41_config), .{}, null, false, &p).isOk());
    defer config.freeParsed(&p);
    var ctx: abi.LoadCtx = .{ .model_dir = .of("/nonexistent"), .dir = &dir, .parsed = &p };
    var v: Verdict = .ok;
    try testing.expect(load(&ctx, &v) == null);
    try testing.expectEqual(Verdict.Code.unsupported, v.code);
    try testing.expect(std.mem.indexOf(u8, v.why.slice(), "two-Mac tensor pair") != null);
    const three: abi.DistOps = .{ .rank = 0, .world_size = 3, .all_sum = &noCollective, .all_gather = &noCollective };
    ctx.dist = &three;
    v = .ok;
    try testing.expect(load(&ctx, &v) == null);
    try testing.expectEqual(Verdict.Code.unsupported, v.code);
    try testing.expect(std.mem.indexOf(u8, v.why.slice(), "not two ranks") != null);
}

test "dsv41_tp: a pack splits across exactly two ranks and never by layers" {
    var p: abi.Parsed = .{};
    const files = [_]kit.sdk.fixture.File{ .{ .name = "config.json", .bytes = fixture.v41_config }, .{ .name = config.marker, .bytes = "{}" } };
    const mem: kit.sdk.fixture.MemDir = .{ .files = &files };
    try testing.expect(config.parse(&mem.packDir(), .of(fixture.v41_config), .{}, null, true, &p).isOk());
    defer config.freeParsed(&p);
    const d = table.dist.?;
    try testing.expect(d.supportsTensor(&p, 2));
    try testing.expect(!d.supportsTensor(&p, 3) and !d.supportsTensor(&p, 4));
    try testing.expect(!d.supportsPipeline(&p, 2));
    // An output projection whose input is one quant group has no half.
    @constCast(config.of(&p)).dsv4_o_lora_rank = 32;
    try testing.expect(!d.supportsTensor(&p, 2));
}

test "dsv41_tp: the host takes this plugin's manifest" {
    const m = kit.dylib.Manifest(@This(), "pin").value;
    try testing.expect(kit.abi.dylib.negotiate(&m, "pin").isOk());
}

test "dsv41_tp: both ranks cut the fixture pack in whole quant groups" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const fx = try conformanceFixture(arena.allocator());
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    for (fx.files) |f| try td.dir.writeFile(testing.io, .{ .sub_path = f.name, .data = f.bytes });
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path[0..try td.dir.realPath(testing.io, &path)];
    for ([_]u32{ 0, 1 }) |rank| {
        var w = try dsv41.loadPack(testing.io, testing.allocator, dir, false);
        defer w.deinit();
        try shard.shardExperts(&w, .{ .rank = rank, .size = 2 });
        for ([_][]const u8{ "weight", "scales" }, [_]c_int{ 16, 1 }) |part, wide| {
            var buf: [64]u8 = undefined;
            const a = w.get(try std.fmt.bufPrint(&buf, "layers.0.attn.wo_b.{s}", .{part})).?;
            try testing.expectEqual(wide, mlx.getShape(a)[1]);
        }
    }
}

test "dsv41_tp: each rank keeps its half of a cut tensor and all of a whole one" {
    const vals = [_]f32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    for ([_]u32{ 0, 1 }) |rank| {
        var w = kit.weights.resident.Weights.init(testing.allocator);
        defer w.deinit();
        try w.put("layers.0.attn.wq_b.weight", mlx.mlx_array_new_data(&vals, &[_]c_int{ 4, 2 }, 2, .float32));
        try w.put("layers.0.ffn.experts.w2.weight", mlx.mlx_array_new_data(&vals, &[_]c_int{ 1, 2, 4 }, 3, .float32));
        try w.put("layers.0.ffn.gate.weight", mlx.mlx_array_new_data(&vals, &[_]c_int{ 2, 4 }, 2, .float32));
        try shard.shardExperts(&w, .{ .rank = rank, .size = 2 });
        const want = [_][3][]const f32{
            .{ &.{ 0, 1, 2, 3 }, &.{ 0, 1, 4, 5 }, &vals },
            .{ &.{ 4, 5, 6, 7 }, &.{ 2, 3, 6, 7 }, &vals },
        };
        for ([_][]const u8{ "layers.0.attn.wq_b.weight", "layers.0.ffn.experts.w2.weight", "layers.0.ffn.gate.weight" }, want[rank]) |name, exp| {
            const a = w.get(name).?;
            try mlx.check(mlx.mlx_array_eval(a));
            try testing.expectEqualSlices(f32, exp, (mlx.mlx_array_data_float32(a) orelse return error.NoData)[0..exp.len]);
        }
    }
}

/// A gather that stacks this rank's row over the other's, whose last word is `skew` more.
fn fakeGather(comptime skew: i32) *const fn (?*anyopaque, abi.Array, *abi.Array) callconv(.c) Verdict {
    return fakeGatherAt(0, skew);
}

/// The same, the word `back` from the end changed.
fn fakeGatherAt(comptime back: usize, comptime skew: i32) *const fn (?*anyopaque, abi.Array, *abi.Array) callconv(.c) Verdict {
    return &struct {
        fn call(_: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) Verdict {
            const a: A = .{ .ctx = x.ctx };
            const s = mlx.mlx_default_cpu_stream_new();
            defer _ = mlx.mlx_stream_free(s);
            var other = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(other);
            const n: usize = mlx.mlx_array_size(a);
            var add: [8]i32 = @splat(0);
            add[n - 1 - back] = skew;
            const bump = mlx.mlx_array_new_data(&add, &[_]c_int{ 1, @intCast(n) }, 2, .int32);
            defer _ = mlx.mlx_array_free(bump);
            if (mlx.mlx_add(&other, a, bump, s) != 0) return Verdict.refuse(.failed, "add");
            const both = mlx.mlx_vector_array_new_data(&[_]A{ a, other }, 2);
            defer _ = mlx.mlx_vector_array_free(both);
            var o = mlx.mlx_array_new();
            if (mlx.mlx_concatenate_axis(&o, both, 0, s) != 0) return Verdict.refuse(.failed, "concat");
            out.* = .{ .ctx = o.ctx };
            return .ok;
        }
    }.call;
}

/// The host's weight load for this plugin on a tensor pair: the options the server passes, which the kit does not export,
/// over the kit's own loader.
fn hostLoad(dir: []const u8, parsed: *const abi.Parsed) !kit.weights.resident.Weights {
    const load_weights = kit.weights.load;
    const Keep = struct {
        parsed: *const abi.Parsed,

        fn call(ctx: *const anyopaque, key: []const u8) bool {
            const k: *const @This() = @ptrCast(@alignCast(ctx));
            return table.weights.keep_key.?(k.parsed, abi.Str.of(key));
        }
    };
    const keep: Keep = .{ .parsed = parsed };
    return load_weights.loadWeightsOpt(testing.io, testing.allocator, dir, .{ .keep_key = .{ .ctx = &keep, .keep = &Keep.call }, .nocache = true });
}

test "dsv41_tp: the host's weight load accepts a pack this plugin keeps nothing of" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const fx = try conformanceFixture(a);
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    for (fx.files) |f| try td.dir.writeFile(testing.io, .{ .sub_path = f.name, .data = f.bytes });
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path[0..try td.dir.realPath(testing.io, &path)];
    const mem: kit.sdk.fixture.MemDir = .{ .files = fx.files };
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&mem.packDir(), .of(fixture.v41_config), .{}, null, false, &p).isOk());
    defer config.freeParsed(&p);
    var w = try hostLoad(dir, &p);
    defer w.deinit();
    try testing.expectEqual(0, w.count());
}

test "dsv41_tp: one rank's refusal refuses the load on both, by name, before a weight is read" {
    var out: Verdict = .ok;
    dist = .{ .rank = 0, .world_size = 2, .all_sum = &noCollective, .all_gather = fakeGather(0) };
    try testing.expectEqual(null, try agreeToLoad(0, .ok, false, &out));
    try testing.expect(out.isOk());
    // This rank is ready, the other's tables are cut for another rank.
    dist.all_gather = fakeGather(@backingInt(Readiness.wrong_part));
    try testing.expectEqual(1, try agreeToLoad(0, .ok, false, &out));
    try testing.expectEqual(Verdict.Code.unsupported, out.code);
    try testing.expect(std.mem.indexOf(u8, out.why.slice(), "EngramCutPartMismatch") != null);
    // Both are ready, and only the other loads the drafter.
    out = .ok;
    dist.all_gather = fakeGatherAt(check_words - 3, 1);
    try testing.expectEqual(null, try agreeToLoad(0, .ok, false, &out));
    try testing.expectEqual(Verdict.Code.unsupported, out.code);
    try testing.expect(std.mem.indexOf(u8, out.why.slice(), "mtp setting") != null);
    out = .ok;
    dist.all_gather = fakeGatherAt(check_words - 4, 1);
    try testing.expectEqual(null, try agreeToLoad(0, .ok, false, &out));
    try testing.expectEqual(Verdict.Code.unsupported, out.code);
    try testing.expect(std.mem.indexOf(u8, out.why.slice(), "DSV41TP_EXPERT_VOTE") != null);
    // Here it is this rank that refuses; its row is the first of the two.
    out = .ok;
    dist.all_gather = fakeGather(0);
    try testing.expectEqual(0, try agreeToLoad(1, .no_nax, false, &out));
    try testing.expect(std.mem.indexOf(u8, out.why.slice(), "M5 or later") != null);
}

/// A gather whose other rank sends this one's row with the kernel words at `ctx`.
fn gatherKernels(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) Verdict {
    const a: A = .{ .ctx = x.ctx };
    if (mlx.mlx_array_eval(a) != 0) return Verdict.refuse(.failed, "eval");
    const mine = mlx.mlx_array_data_int32(a) orelse return Verdict.refuse(.failed, "data");
    var both: [2 * check_words]i32 = undefined;
    for (&both, 0..) |*w, i| w.* = mine[i % check_words];
    both[check_words + 4 ..][0..2].* = @as(*const [2]i32, @ptrCast(@alignCast(ctx.?))).*;
    out.* = .{ .ctx = mlx.mlx_array_new_data(&both, &[_]c_int{ 2, check_words }, 2, .int32).ctx };
    return .ok;
}

test "dsv41_tp: two Macs that would pick different kernels refuse the load by name" {
    const mine: device.Device = .{ .gen = 17, .dies = 2, .nax = true, .os = .{ 27, 0 }, .gpu_cores = 80 };
    var cases: [6]struct { other: device.Device, why: []const u8 } = @splat(.{ .other = mine, .why = "" });
    cases[1].other.os = .{ 27, 3 };
    cases[2].other.os = .{ 26, 4 };
    cases[2].why = "macOS 27";
    cases[3].other.gpu_cores = 60;
    cases[4].other.dies = 1;
    cases[5].other.gen = 18;
    for (cases[3..]) |*c| c.why = "different GPUs";
    defer device.device_override = null;
    for (cases) |c| {
        device.device_override = c.other;
        var theirs = kernelWords();
        device.device_override = mine;
        dist = .{ .ctx = &theirs, .rank = 0, .world_size = 2, .all_sum = &noCollective, .all_gather = &gatherKernels };
        var out: Verdict = .ok;
        try testing.expectEqual(null, try agreeToLoad(0, .ok, false, &out));
        try testing.expectEqual(c.why.len == 0, out.isOk());
        try testing.expect(std.mem.indexOf(u8, out.why.slice(), c.why) != null);
    }
}

test "dsv41_tp: both ranks of a pair end prompts, steps and batched steps on the same logits" {
    try pair_test.run(Driven, fixture.v41Files);
}

test "dsv41_tp: the same with Engram tables, whose rows a batched step reads and exchanges as one" {
    try pair_test.run(Driven, fixture.v41EngramFiles);
}

/// What the tests in `src/` drive of this file.
const Driven = struct {
    pub threadlocal var last_block: round.Block = .{};
    pub const Model = plugin_file.Model;
    pub const config = plugin_file.config;
    pub const table = plugin_file.table;
    pub const drafter = plugin_file.native_drafter;
    pub const load = loadModel;
    pub const start = plugin_file.Model.start;
    pub const unload = plugin_file.unload;
    pub const dist = &plugin_file.dist;
    pub const together = runBatch;

    pub fn agree(ids: []const u32, pics: []const u64, want: abi.Logits) !void {
        _ = try checkRanksAgree(ids, pics, want, false);
    }
    /// A text step.
    pub fn forward(m: *plugin_file.Model, slot: u32, ids: []const u32, pos: usize, want: abi.Logits, progress: ?*u64) !A {
        return run(m, slot, ids, pos, want, false, progress, .{});
    }
    /// A prompt step with `media` at its picture positions, the last row's logits.
    pub fn seen(m: *plugin_file.Model, slot: u32, ids: []const u32, pos: usize, media_rows: A) !A {
        var pics = try m.pictures(ids, media_rows);
        defer pics.deinit(gpa);
        return run(m, slot, ids, pos, .last_row, false, null, pics);
    }
};
const plugin_file = @This();

test "dsv41_tp drafts: a round repeats from a fresh state, and the drafts it refuses leave no trace" {
    try draft_test.run(Driven, fixture.v41DsparkFiles, 0);
}

test "dsv41_tp drafts: the same on the fused decode kernels, in the release's weight formats" {
    try draft_test.run(Driven, fixture.v41ReleaseDsparkFiles, 0);
}

test "dsv41_tp drafts: requests draft after plain batched steps as if their windows had been kept" {
    try draft_test.pauses(Driven, fixture.v41DsparkFiles);
    try draft_test.pauses(Driven, fixture.v41ReleaseDsparkFiles);
}

test "dsv41_tp drafts: both ranks of a pair with Engram tables run the same rounds, whatever drafts they refuse" {
    try pair_test.drafts(Driven, fixture.v41EngramDsparkFiles);
}

test "dsv41_tp ablation: both ranks of a pair ablate every path a request's rows take" {
    try pair_test.ablations(Driven, fixture.v41EngramDsparkFiles);
}

test "dsv41_tp group: CPU ranks agree on mixed drafts and rewind each slot to its own prefix" {
    try pair_test.cpuGroups(Driven);
}

test "dsv41_tp group: both ranks repeat verified IDs, logits and rewinds with Engram" {
    try pair_test.groups(Driven, fixture.v41EngramDsparkFiles);
}

test "dsv41_tp group: a request's mixed-width rounds keep their bytes in any company, on the release kernels" {
    try batch_test.groups(Driven, fixture.v41ReleaseDsparkFiles);
}

test "dsv41_tp drafts: a rewind leaves the state the kept rows alone leave" {
    var p: abi.Parsed = .{};
    try parsedFixture(&p);
    defer config.freeParsed(&p);
    var mdl: dsv41.Dsv41Model = undefined;
    const m = bareModel(&mdl, config.of(&p));
    defer _ = mlx.mlx_stream_free(m.s);
    try draft_test.rewinds(&mdl);
}

test "dsv41_tp batch: a row beside 1 to 34 others keeps its bytes in any company" {
    try batch_test.run(Driven, fixture.v41Files, 0);
}

test "dsv41_tp batch: the same on the fused decode kernels, in the release's weight formats" {
    try batch_test.run(Driven, fixture.v41ReleaseFiles, 1);
}

/// A model with everything a slot's state is made from and nothing a forward launches, so it needs no GPU.
fn bareModel(mdl: *dsv41.Dsv41Model, c: *const config.Config) Model {
    mdl.dspark = null;
    mdl.cfg = c.*;
    mdl.n_layers = c.num_hidden_layers;
    mdl.act = .bfloat16;
    mdl.s = mlx.mlx_default_cpu_stream_new();
    return .{ .cfg = c.*, .weights = undefined, .mdl = mdl, .s = mdl.s };
}

fn parsedFixture(p: *abi.Parsed) !void {
    const files = [_]kit.sdk.fixture.File{ .{ .name = "config.json", .bytes = fixture.v41_config }, .{ .name = config.marker, .bytes = "{}" } };
    const mem: kit.sdk.fixture.MemDir = .{ .files = &files };
    try testing.expect(config.parse(&mem.packDir(), .of(fixture.v41_config), .{}, null, true, p).isOk());
}

test "dsv41_tp slots: 1, 2, 4 and 16 requests each hold their own state, and an ended one frees only its own" {
    var p: abi.Parsed = .{};
    try parsedFixture(&p);
    defer config.freeParsed(&p);
    var mdl: dsv41.Dsv41Model = undefined;
    var m = bareModel(&mdl, config.of(&p));
    defer _ = mlx.mlx_stream_free(m.s);
    defer m.slots.deinit(gpa);
    const width: c_int = @intCast(m.cfg.head_dim);
    var one: u64 = 0;
    for ([_]u32{ 1, 2, 4, 16 }) |n| {
        for (1..n + 1) |slot| {
            const st = try m.start(@intCast(slot));
            // Its own value in the window row of its own position.
            var row = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(row);
            const v = mlx.mlx_array_new_float(@floatFromInt(slot));
            defer _ = mlx.mlx_array_free(v);
            try mlx.check(mlx.mlx_full(&row, &[_]c_int{ 1, width }, 2, v, .float32, m.s));
            try st.layers[0].win.write(row, slot, m.s);
            st.n = slot + 1;
            if (one == 0) one = stateBytes(&m);
        }
        try testing.expectEqual(n * one, stateBytes(&m));
        // The middle one ends; the rest hold what they wrote, where they wrote it.
        const gone = n / 2 + 1;
        releaseSlot(&m, gone);
        releaseSlot(&m, gone);
        try testing.expectEqual((n - 1) * one, stateBytes(&m));
        for (1..n + 1) |slot| {
            const st = m.at(@intCast(slot), slot + 1);
            try testing.expectEqual(slot != gone, st != null);
            try testing.expect(m.at(@intCast(slot), slot) == null);
            if (st) |x| try expectWindow(x, slot, @floatFromInt(slot), m.s);
        }
        // Its id again is a fresh request, with nothing of the one before.
        const again = try m.start(gone);
        try testing.expectEqual(0, again.n);
        try expectWindow(again, gone, 0, m.s);
        // So is a prompt on an id still live (the host's warmup slot).
        const ones = mlx.mlx_array_new_float(1);
        defer _ = mlx.mlx_array_free(ones);
        var row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(row);
        try mlx.check(mlx.mlx_full(&row, &[_]c_int{ 1, width }, 2, ones, .float32, m.s));
        try again.layers[0].win.write(row, 0, m.s);
        const over = try m.start(gone);
        try testing.expectEqual(n, m.slots.count());
        try expectWindow(over, 0, 0, m.s);
        for (1..n + 1) |slot| releaseSlot(&m, @intCast(slot));
        try testing.expectEqual(0, stateBytes(&m));
    }
}

/// Every window row of `st`'s first layer is zero but `pos`'s, which is `want` throughout.
fn expectWindow(st: *const dsv41.State, pos: usize, want: f32, s: mlx.mlx_stream) !void {
    const win = st.layers[0].win;
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, win.buf, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const data = (mlx.mlx_array_data_float32(f) orelse return error.NoData)[0 .. win.cap * win.width];
    for (data, 0..) |v, i| try testing.expectEqual(if (i / win.width == pos % win.cap) want else 0, v);
}

test "dsv41_tp slots: what a batched step does not serve is refused by name, with every state left as it was" {
    var p: abi.Parsed = .{};
    try parsedFixture(&p);
    defer config.freeParsed(&p);
    var mdl: dsv41.Dsv41Model = undefined;
    var m = bareModel(&mdl, config.of(&p));
    defer _ = mlx.mlx_stream_free(m.s);
    defer m.slots.deinit(gpa);
    for ([_]u32{ 5, 6 }) |slot| (try m.start(slot)).n = slot;
    defer for ([_]u32{ 5, 6 }) |slot| releaseSlot(&m, slot);
    const ok: abi.Forward = .{ .mode = .batched_rows, .rows = 1, .tokens = .of(&.{ 1, 2 }), .slots = .of(&.{ 5, 6 }), .positions = .of(&.{ 5, 6 }) };
    const no_table: abi.Ablation = .{};
    var cases: [11]struct { f: abi.Forward, why: []const u8 } = @splat(.{ .f = ok, .why = "" });
    cases[0].f.mode = .verify;
    cases[0].why = "speculative";
    cases[1].f.ablation = &no_table;
    cases[1].why = "ablation";
    cases[2].f.capture_layers = .of(&.{1});
    cases[2].why = "capture";
    cases[3].f.rows = 2;
    cases[3].f.tokens = .of(&.{ 1, 2, 3, 4 });
    cases[3].why = "one token a slot";
    cases[4].f.slots = .of(&.{ 5, 5 });
    cases[4].why = "twice";
    cases[5].f.positions = .of(&.{5});
    cases[5].why = "a position a slot";
    cases[6].f.mode = .decode;
    cases[6].why = "batched decode step";
    cases[7].f.positions = .of(&.{ 5, 7 });
    cases[7].why = "does not follow";
    cases[8].f.slots = .of(&.{ 5, 9 });
    cases[8].why = "does not follow";
    cases[9].f.tokens = .of(&.{ 1, 4096 });
    cases[9].why = "vocabulary";
    // A batch never starts a request, whatever the position says.
    cases[10].f.slots = .of(&.{ 5, 9 });
    cases[10].f.positions = .of(&.{ 5, 0 });
    cases[10].why = "does not follow";
    for (cases) |c| {
        var out: abi.ForwardOut = .{};
        const v = forward(&m, &c.f, &out);
        try testing.expect(!v.isOk() and out.logits.ctx == null);
        if (std.mem.indexOf(u8, v.why.slice(), c.why) == null) {
            std.debug.print("wanted \"{s}\", got \"{s}\"\n", .{ c.why, v.why.slice() });
            return error.WrongRefusal;
        }
        try testing.expect(m.slots.count() == 2 and m.at(5, 5) != null and m.at(6, 6) != null);
    }
}

test "dsv41_tp: a prompt's first forward fails by name when the ranks hold different ids" {
    const ids = [_]u32{ 3, 1, 4, 1, 5 };
    dist = .{ .rank = 0, .world_size = 2, .all_sum = &noCollective, .all_gather = fakeGather(0) };
    try testing.expect(!try checkRanksAgree(&ids, &.{}, .last_row, false));
    dist.all_gather = fakeGatherAt(1, 1);
    try testing.expectError(error.Dsv41TpRanksDisagree, checkRanksAgree(&ids, &.{}, .last_row, false));
}

test "dsv41_tp: a first chunk runs whole where both ranks would" {
    const ids = [_]u32{ 3, 1, 4, 1, 5 };
    dist = .{ .rank = 0, .world_size = 2, .all_sum = &noCollective, .all_gather = fakeGather(0) };
    try testing.expect(try checkRanksAgree(&ids, &.{}, .last_row, true));
    dist.all_gather = fakeGather(-1);
    try testing.expect(!try checkRanksAgree(&ids, &.{}, .last_row, true));
    dist.all_gather = fakeGather(1);
    try testing.expect(!try checkRanksAgree(&ids, &.{}, .last_row, false));
}

test {
    _ = config;
    _ = batch;
    _ = ablation;
    _ = @import("src/deepseek_v41/decode/qmv_twin.zig");
    _ = @import("src/deepseek_v41/decode/moe_nax.zig");
    _ = @import("src/deepseek_v41/decode/wide_proj.zig");
    _ = @import("src/deepseek_v41/decode/int8_head.zig");
    _ = @import("src/deepseek_v41/expert_vote.zig");
    _ = sampled;
    _ = @import("src/deepseek_v41/vision.zig");
    _ = @import("src/deepseek_v41/engram_wide.zig");
    _ = @import("src/deepseek_v41/prompt/seq_split.zig");
    _ = @import("src/deepseek_v41/prompt/chunk_plan.zig");
    _ = @import("src/wide_tail.zig");
    _ = @import("src/deepseek_v41/prompt/dense_tiles.zig");
    _ = @import("src/deepseek_v41/prompt/woa_bands.zig");
}

test "dsv41_tp prefix: module-owned text cache is available to the tensor host" {
    const hooks = table.cache.aux orelse return error.MissingPrefixCache;
    var p: abi.Parsed = .{};
    try parsedFixture(&p);
    defer config.freeParsed(&p);
    var mdl: dsv41.Dsv41Model = undefined;
    var m = bareModel(&mdl, config.of(&p));
    defer _ = mlx.mlx_stream_free(m.s);
    try testing.expect(p.caps.prefix_cache and hooks.enabled(&m));
    var peak: u64 = 123;
    try testing.expectEqual(Verdict.Code.unsupported, hooks.import_plan(&m, .{}, &peak).code);
}

fn prefixTestStep(m: *Model, st: *dsv41.State, id: u32) !void {
    const n = st.n;
    try draft_test.step(m.mdl, st, n, id);
    var sc = dsv41.Scope.init(gpa, m.s);
    defer sc.deinit();
    for (st.ds, 0..) |*r, k| {
        const value = try sc.f(@floatFromInt(id * 3 + k));
        try r.write(try sc.broadcast(value, &.{ 1, @intCast(r.width) }), n, m.s);
    }
}

test "dsv41_tp prefix: both pool parities survive wrap, row growth, donor release and repeated restores" {
    const h = table.cache.aux.?;
    var p: abi.Parsed = .{};
    try parsedFixture(&p);
    defer config.freeParsed(&p);
    var mdl: dsv41.Dsv41Model = undefined;
    var m = bareModel(&mdl, config.of(&p));
    defer _ = mlx.mlx_stream_free(m.s);
    var stages: [2]dsv41.Layer = undefined;
    mdl.dspark = .{ .stages = &stages, .targets = &.{}, .block = 3, .heads = undefined };
    defer m.slots.deinit(gpa);
    var tokens: [154]u32 = undefined;
    for (&tokens, 0..) |*v, i| v.* = @intCast((i * 13 + 5) % 97);
    for ([_]usize{ 61, 62 }) |n| {
        const prompt = tokens[0 .. n + 1];
        try testing.expect(h.begin_prompt(&m, 1, .of(prompt), .{}, 0, true).isOk());
        const st = m.at(1, 0).?;
        for (tokens[0..n]) |id| try prefixTestStep(&m, st, id);
        st.calib.observe(0.9, false);
        st.copies.observe(17, 7, 4);
        const calib = st.calib;
        const copies = st.copies;
        const expected = try draft_test.digest(&mdl, st);
        try st.prefix.finish(&m, m.s, st);
        for (tokens[n..]) |id| try prefixTestStep(&m, st, id);
        const grown = try draft_test.digest(&mdl, st);
        const held = stateBytes(&m);
        var snap: abi.Handle = null;
        try testing.expect(h.snapshot(&m, 1, &snap).isOk() and snap != null);
        defer h.free(&m, snap);
        const bill = h.bytes(&m, snap);
        try testing.expect(bill > @sizeOf(dsv41.State));
        try testing.expectEqual(held - bill, stateBytes(&m));
        var again: abi.Handle = snap;
        try testing.expect(h.snapshot(&m, 1, &again).isOk() and again == null);
        releaseSlot(&m, 1);
        try testing.expectEqual(0, stateBytes(&m));

        var info: abi.AuxSnapshotInfo = .{};
        try testing.expect(h.describe(&m, snap, &info).isOk());
        try testing.expectEqual(n, info.n);
        try testing.expectEqualSlices(u32, tokens[0..n], info.ids.slice());
        var key: u64 = 0;
        try testing.expect(h.prefix_key(&m, .of(tokens[0..n]), .{}, &key).isOk());
        try testing.expectEqual(key, info.prefix_key);
        var sliced: abi.Handle = snap;
        try testing.expectEqual(Verdict.Code.unsupported, h.slice(&m, snap, n - 1, &sliced).code);
        try testing.expect(sliced == null);
        try testing.expect(h.slice(&m, snap, n, &sliced).isOk());
        defer h.free(&m, sliced);
        try testing.expectEqual(bill, h.bytes(&m, sliced));
        // Four concurrent consumers can advance and release in any order.
        for ([_]abi.Handle{ snap, sliced, snap, snap }, 2..) |source, k|
            try testing.expect(h.restore_at(&m, @intCast(k), source, n).isOk());
        for ([_]u32{ 4, 2, 5, 3 }) |slot| {
            const restored = m.at(slot, n).?;
            try testing.expectEqualDeep(calib, restored.calib);
            try testing.expectEqualDeep(copies, restored.copies);
            try testing.expectEqual(expected, try draft_test.digest(&mdl, restored));
            try testing.expect(h.begin_prompt(&m, slot, .of(prompt), .{}, n, false).isOk());
            for (tokens[n..]) |id| try prefixTestStep(&m, restored, id);
            try testing.expectEqual(grown, try draft_test.digest(&mdl, restored));
            releaseSlot(&m, slot);
        }
    }
}

test "dsv41_tp prefix: validate before replacing a live slot, advance a matching boundary and clear cold retries" {
    const h = table.cache.aux.?;
    var p: abi.Parsed = .{};
    try parsedFixture(&p);
    defer config.freeParsed(&p);
    var mdl: dsv41.Dsv41Model = undefined;
    var m = bareModel(&mdl, config.of(&p));
    defer _ = mlx.mlx_stream_free(m.s);
    defer m.slots.deinit(gpa);
    defer for ([_]u32{ 1, 2, 3 }) |slot| releaseSlot(&m, slot);
    const ids = [_]u32{ 1, 2, 3, 4, 5, 6, 7 };
    const st = try m.start(1);
    for (ids[0..3]) |id| try prefixTestStep(&m, st, id);
    // The host can arm at the current position, as at decode-end.
    try testing.expect(h.begin_prompt(&m, 1, .of(ids[0..4]), .{}, 3, true).isOk());
    var snap: abi.Handle = null;
    try testing.expect(h.snapshot(&m, 1, &snap).isOk() and snap != null);
    defer h.free(&m, snap);
    const other = try m.start(2);
    try prefixTestStep(&m, other, 11);
    try testing.expect(!h.restore_at(&m, 2, snap, 2).isOk());
    try testing.expect(m.at(2, 1) == other);
    var foreign = m;
    try testing.expect(!h.restore_at(&foreign, 2, snap, 3).isOk());
    try testing.expect(h.restore_at(&m, 2, snap, 3).isOk());
    try testing.expect(!h.begin_prompt(&m, 2, .of(&.{ 2, 2, 3, 4 }), .{}, 3, true).isOk());
    try testing.expect(!h.begin_prompt(&m, 2, .of(&ids), .{}, 1, true).isOk());
    // A longer prompt goes on from the shorter boundary.
    try testing.expect(h.begin_prompt(&m, 2, .of(&ids), .{}, 3, true).isOk());
    const extended = m.at(2, 3).?;
    try testing.expectEqualSlices(u32, &ids, extended.prefix.prompt);
    for (ids[3..6]) |id| try prefixTestStep(&m, extended, id);
    try extended.prefix.finish(&m, m.s, extended);
    try testing.expect(h.handoff(&m, 2, 3).isOk());
    try testing.expect(m.at(2, 6) == null and m.at(3, 6) == extended);
    var next: abi.Handle = null;
    try testing.expect(h.snapshot(&m, 3, &next).isOk() and next != null);
    defer h.free(&m, next);
    var info: abi.AuxSnapshotInfo = .{};
    try testing.expect(h.describe(&m, next, &info).isOk());
    try testing.expectEqualSlices(u32, ids[0..6], info.ids.slice());
    try testing.expect(h.restore_at(&m, 2, next, 6).isOk());
    try testing.expect(h.begin_prompt(&m, 2, .of(&ids), .{}, 0, false).isOk());
    try testing.expect(!m.slots.contains(2));
    try testing.expect(h.begin_prompt(&m, 2, .of(&ids), .{}, 0, true).isOk());
    var incomplete: abi.Handle = snap;
    try testing.expect(h.snapshot(&m, 2, &incomplete).isOk() and incomplete == null);
}

test "dsv41_tp images: both ranks place a picture's rows on every prompt path, and as its rows would be text" {
    try pair_test.pictures(Driven, fixture.v41ImageFiles, false);
}

test "dsv41_tp images: the same with Engram tables, resumed from a prefix and after another picture" {
    try pair_test.pictures(Driven, fixture.v41EngramImageFiles, true);
}

test "dsv41_tp prefix: real Engram and DSpark ranks replay exact and extended boundaries" {
    try pair_test.prefixes(Driven, fixture.v41EngramDsparkFiles);
}

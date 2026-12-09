//! ERNIE 5.5 Flash Preview on mlx-serve's outside-plugin ABI.
//!
//! The forward is ported from the Apache-2.0 MLX reference in
//! `Mihai-LeanZero/ERNIE-5.5-Flash-Preview-MLX-LeanZero` (`ernie5_5_mlx/ernie5_5_moe.py`, itself a port of Baidu's
//! vLLM-ERNIE plugin). The plugin owns its decode state (`Caps.owns_decode_state`): it keeps each slot's token
//! history and re-runs the trunk over it, which is exact but quadratic; incremental KV caches replace it next.

const std = @import("std");
const kit = @import("mlx_serve");
const c = @import("mlx_c");
const abi = kit.abi.plugin;
pub const config = @import("config.zig");
const model_mod = @import("model.zig");
const ops = @import("ops.zig");
const state_mod = @import("state.zig");
const hc = @import("hc.zig");
const dspark_mod = @import("dspark.zig");
const moe = @import("moe.zig");
const dsa_mod = @import("dsa.zig");

/// Shown at install and in Settings.
pub const version = "0.2.0";

pub const plugin = kit.sdk.Plugin{
    .name = "ernie55",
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
    .forward_group = &forwardGroup,
    .release_slot = &releaseSlot,
    .activate_slot = &activateSlot,
    .cache = &.{},
    .weights = &.{},
    .spec = &.{ .native_drafter = &native_drafter },
    .meters = &meters,
};

/// The DSpark MTP head as a native drafter: each round drafts a block, verifies it through the
/// trunk, keeps the agreeing prefix and rewinds the owned state to it.
const native_drafter = abi.NativeDrafter{
    .step = &mtpStep,
    .verify = &verifyRound,
    .finish = &finishRound,
    .verify_group = &verifyGroup,
    .finish_group = &finishGroup,
    .group_width = &groupWidth,
    .active = &mtpActive,
    .every_round = false,
};

/// How many slots' rounds one batched verify carries: measured on six concurrent requests,
/// eight lanes gave 1.59x aggregate over solo rounds where four gave 1.05x.
fn groupWidth(mp: *anyopaque) callconv(.c) u32 {
    _ = mp;
    return 8;
}

const gpa = std.heap.c_allocator;
const Verdict = abi.Verdict;
const A = c.mlx_array;



/// Prompt rows per forwarded graph: bounds the live intermediates of a long prefill.
const max_chunk: c_int = 1024;

/// Cross-request prefix checkpoints (bounded LRU): a finished request's state is kept so the next
/// request whose prompt extends it resumes instead of re-prefilling the shared prefix.
const prefix_cache_entries = 2;
const prefix_cache_min_tokens: u32 = 512;
const prefix_cache_max_tokens: u32 = 32768;

const Checkpoint = struct {
    /// The committed prefix the state stands at, exactly (the lookup compares these).
    tokens: []u32 = &.{},
    state: state_mod.State = .{ .layers = &.{} },
    draft_keys: []A = &.{},
    draft_offset: u32 = 0,
    draft_rows: u32 = 0,
    /// LRU stamp.
    used: u64 = 0,
    /// Slots resuming from this entry: it must not be evicted while they read its tokens.
    pins: u32 = 0,
};

var checkpoints: [prefix_cache_entries]Checkpoint = @splat(.{});
var checkpoint_clock: u64 = 0;

const Slot = struct {
    id: u32 = 0,
    /// The whole conversation's token ids `[1, n]` int32, for the replay fallback.
    history: A = .{ .ctx = null },
    /// The incremental attention state, valid for `state.pos` tokens.
    state: state_mod.State = .{ .layers = &.{} },
    /// A speculative round's rollback point (the state before its verify rows).
    snap: state_mod.State = .{ .layers = &.{} },
    /// The MTP draft head's context (committed rows only).
    draft: dspark_mod.Dspark.Context = .{},
    /// Rounds to run plain after an unproductive draft round (MTP yields to serial decode).
    yield_skip: u32 = 0,
    /// Accepted-drafts-per-round estimate, in tenths (the yield policy's input).
    acc_ema: u32 = 20,
    /// An active prefix resume: the checkpoint being consumed and how much of it is verified.
    prefix_resume: ?Resume = null,
    /// MTP round counters for this slot's request summary.
    mtp_rounds: u64 = 0,
    mtp_rows: u64 = 0,
    mtp_accepted: u64 = 0,
    mtp_yielded: u64 = 0,
};

const Resume = struct { entry: u32, verified: u32, limit: u32 };

/// The most lanes one group round carries (the engine's `max_native_group`).
const max_lanes = 16;

/// One lane of an open verify: a slot whose block is verified, waiting for the engine's accept.
const OpenLane = struct {
    slot_id: u32 = 0,
    p0: u32 = 0,
    /// The drafts actually verified (the lane's round is `cap + 1` rows).
    cap: u32 = 0,
    /// The verified rows' ids, `t1` first.
    tokens: [abi.max_round_tokens]u32 = undefined,
    /// Every forwarded row's trunk taps `[1, rows, taps]`, kept for the finish's draft context.
    taps: A = .{ .ctx = null },
    /// The drafter law rows `[cap, vocab]` of a sampled round, handed to the engine at the end.
    law: A = .{ .ctx = null },
};

/// An open verify (`NativeDrafter.verify` / `verify_group`): the engine accepts between it and
/// `finish` / `finish_group`, which commit each lane's kept rows. One is open per model at a time.
const OpenVerify = struct {
    active: bool = false,
    /// Rows every lane forwarded: a group pads each lane's block to the widest.
    rows: u32 = 0,
    lanes: [max_lanes]OpenLane = @splat(.{}),
    count: usize = 0,
};

const Loaded = struct {
    m: model_mod.Model,
    stream: abi.Stream,
    /// One state per live slot id (`Caps.slot_state`): the engine interleaves requests, so each
    /// slot keeps its own state, history, draft context and counters until it releases it.
    slots: std.AutoHashMapUnmanaged(u32, *Slot) = .empty,
    /// The verify left open for the engine's accept (`verify` / `finish`).
    open: OpenVerify = .{},
};

/// Resident weights (the pack is ~145 GB) plus the per-token attention state this version keeps.
fn bill(p: *const abi.Parsed, shape: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    const cfg = config.of(p);
    _ = shape;
    var hca: u64 = 0;
    var dsa: u64 = 0;
    for (cfg.compress_ratios) |r| {
        if (r <= 0) {
            dsa += 1;
        } else {
            hca += 1;
        }
    }
    const ratio: u64 = if (hca == 0) 1 else firstRatio(cfg.*);
    // bf16: a DSA layer keeps latent + rope per token, an HCA layer one pooled entry per ratio tokens.
    const per_token = dsa * (@as(u64, cfg.mla_kv_lora_rank) + cfg.mla_qk_rope_head_dim + cfg.index_head_dim) * 2 +
        hca * @as(u64, cfg.head_dim) * 2 / ratio + 4;
    out.* = .{
        .load_bytes = 146_000_000_000,
        .kv_per_token = 4,
        .state_per_token = per_token,
        // The sliding windows, plus the bounded prefix-checkpoint cache (a few saved states).
        .fixed_slot_bytes = hca * @as(u64, cfg.sliding_window) * cfg.head_dim * 2 +
            per_token * prefix_cache_max_tokens * prefix_cache_entries,
    };
}

fn firstRatio(cfg: config.Config) u64 {
    for (cfg.compress_ratios) |r| if (r > 0) return @intCast(r);
    return 1;
}

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const src = ctx.weights orelse {
        out.* = Verdict.refuse(.unsupported, "ernie55: reads the engine's loaded tensors (LoadCtx.weights)");
        return null;
    };
    const cfg = config.of(ctx.parsed).*;
    const ld = gpa.create(Loaded) catch {
        out.* = Verdict.refuse(.failed, "ernie55: out of memory");
        return null;
    };
    ld.* = .{ .m = undefined, .stream = ctx.stream };
    ld.m = model_mod.load(cfg, src.*, .{ .ctx = ctx.stream.ctx }) catch |e| {
        std.log.err("ernie55: loading the pack failed: {s}", .{@errorName(e)});
        gpa.destroy(ld);
        out.* = Verdict.refuse(.failed, "ernie55: loading the pack failed");
        return null;
    };
    return ld;
}

fn freeArrays(v: anytype) void {
    const T = @TypeOf(v);
    switch (@typeInfo(T)) {
        .@"struct" => |st| inline for (st.field_names) |name| freeArrays(@field(v, name)),
        .@"union" => switch (v) {
            inline else => |x| freeArrays(x),
        },
        .optional => if (v) |x| freeArrays(x),
        .pointer => |pt| if (pt.size == .slice) {
            for (v) |x| freeArrays(x);
        },
        else => {},
    }
    if (T == A) _ = c.mlx_array_free(v);
}

fn unload(mp: *anyopaque) callconv(.c) void {
    const ld: *Loaded = @ptrCast(@alignCast(mp));
    closeOpen(ld);
    var it = ld.slots.valueIterator();
    while (it.next()) |s| destroySlot(s.*);
    ld.slots.deinit(gpa);
    deinitCheckpoints();
    hc.deinitCompiled();
    moe.deinitCompiled();
    freeArrays(ld.m);
    gpa.free(ld.m.layers);
    gpa.destroy(ld);
}

/// Frees one slot's state (its id is gone: the engine released it, or the model unloads).
fn destroySlot(s: *Slot) void {
    if (s.history.ctx != null) _ = c.mlx_array_free(s.history);
    unpinResume(s);
    s.state.deinit();
    s.snap.deinit();
    s.draft.deinit();
    gpa.destroy(s);
}

/// The slot's state, created on first use. With `Caps.slot_state` the engine interleaves requests
/// and keeps each slot alive until it releases it, so nothing is reset on a switch.
fn slotOf(ld: *Loaded, id: u32) !*Slot {
    if (ld.slots.get(id)) |s| return s;
    const s = try gpa.create(Slot);
    errdefer gpa.destroy(s);
    s.* = .{ .id = id };
    s.state = try state_mod.State.init(@intCast(ld.m.layers.len));
    errdefer s.state.deinit();
    s.snap = try state_mod.State.init(@intCast(ld.m.layers.len));
    errdefer s.snap.deinit();
    try ld.slots.put(gpa, id, s);
    return s;
}

fn dropSlot(ld: *Loaded, id: u32) void {
    const kv = ld.slots.fetchRemove(id) orelse return;
    destroySlot(kv.value);
}

fn releaseSlot(mp: *anyopaque, slot: u32) callconv(.c) void {
    const ld: *Loaded = @ptrCast(@alignCast(mp));
    // The verify left open for this slot goes with it (the engine never finishes it now).
    if (ld.open.active) {
        var mine = false;
        for (ld.open.lanes[0..ld.open.count]) |lane| mine = mine or lane.slot_id == slot;
        if (mine) closeOpen(ld);
    }
    dropSlot(ld, slot);
}

/// The engine is about to drive the module directly for `slot` (a native draft round): make sure
/// its state exists here, since a round reads what its forwards built.
fn activateSlot(mp: *anyopaque, slot: u32) callconv(.c) Verdict {
    const ld: *Loaded = @ptrCast(@alignCast(mp));
    _ = slotOf(ld, slot) catch return Verdict.refuse(.failed, "ernie55: out of memory for a slot's state");
    return .ok;
}

fn retain(a: A) A {
    var r = c.mlx_array_new();
    _ = c.mlx_array_set(&r, a);
    return r;
}

fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const ld: *Loaded = @ptrCast(@alignCast(mp));
    if (f.capture_layers.len > 0) return Verdict.refuse(.unsupported, "ernie55: no layer capture");
    // A batched tick (`Caps.batches_decode`): several slots' decode rows through one trunk.
    if (f.mode == .batched_rows) {
        return runBatched(ld, f, out) catch |e| {
            std.log.err("ernie55: batched forward failed: {s}", .{@errorName(e)});
            return Verdict.refuse(.failed, "ernie55: batched forward failed");
        };
    }
    if (f.slots.len != 1) return Verdict.refuse(.unsupported, "ernie55: one slot per forward");
    if (f.positions.len != 1) return Verdict.refuse(.unsupported, "ernie55: one position per forward");
    // A chain verify (PLD) is a warm chunk of consecutive rows; a draft tree is not.
    if (f.tree.table.ctx != null) return Verdict.refuse(.unsupported, "ernie55: no draft tree");
    return run(ld, f, out) catch |e| {
        std.log.err("ernie55: forward failed: {s}", .{@errorName(e)});
        return Verdict.refuse(.failed, "ernie55: forward failed");
    };
}

fn run(ld: *Loaded, f: *const abi.Forward, out: *abi.ForwardOut) !Verdict {
    const slot = try slotOf(ld, f.slots.slice()[0]);
    try ensureDraft(ld, slot);
    const rows: c_int = @intCast(f.rows);
    const pos: c_int = @intCast(f.positions.slice()[0]);

    var g = ops.Graph.init(.{ .ctx = ld.stream.ctx });
    defer g.deinit();

    const toks = f.tokens.slice();
    var made_ids = false;
    var ids: A = undefined;
    if (f.ids.ctx != null) {
        ids = .{ .ctx = f.ids.ctx };
    } else {
        if (toks.len != f.rows) return Verdict.refuse(.failed, "ernie55: tokens are not rows");
        ids = c.mlx_array_new_data(toks.ptr, &[_]c_int{ 1, rows }, 2, c.MLX_UINT32);
        made_ids = true;
    }
    defer if (made_ids) {
        _ = c.mlx_array_free(ids);
    };

    // History for the replay fallback: a prompt at position 0 starts a new sequence.
    if (pos == 0) {
        if (slot.history.ctx != null) _ = c.mlx_array_free(slot.history);
        slot.history = retain(ids);
    } else if (slot.history.ctx == null) {
        slot.history = retain(ids);
    } else {
        // A provisional round's rows may have been rolled back: keep the first `pos` tokens.
        var base = slot.history;
        if (ops.shape(base)[1] > pos) base = try g.slice(base, &.{ 0, 0 }, &.{ 1, pos }, &.{ 1, 1 });
        const joined = try g.concatenateAxis(&.{ base, ids }, 1);
        if (slot.history.ctx != null) _ = c.mlx_array_free(slot.history);
        slot.history = retain(joined);
    }

    // A fresh prompt may extend a checkpointed one: restore it and resume after its prefix.
    if (pos == 0) {
        if (historyTokens(slot, 0, rows)) |chunk| {
            if (pickCheckpoint(chunk)) |idx| {
                slot.snap.clear();
                unpinResume(slot);
                restoreCheckpoint(slot, idx);
                checkpoints[idx].pins += 1;
                slot.prefix_resume = .{ .entry = idx, .verified = 0, .limit = @intCast(checkpoints[idx].tokens.len) };
            }
        }
    }

    var input: A = ids;
    var offset: c_int = pos;
    var skip: c_int = 0;
    var drop_all = false;
    if (slot.prefix_resume) |*r| {
        // The rows the restored state already holds are verified and dropped, never re-forwarded.
        const cp = &checkpoints[r.entry];
        if (pos >= r.limit or slot.state.pos != r.limit) {
            unpinResume(slot);
        } else if (historyTokens(slot, pos, @min(pos + rows, @as(c_int, @intCast(r.limit))))) |chunk| {
            const upto: c_int = @min(pos + rows, @as(c_int, @intCast(r.limit)));
            if (!std.mem.eql(u32, cp.tokens[@intCast(pos)..@intCast(upto)], chunk)) {
                var mi: usize = 0;
                while (cp.tokens[@as(usize, @intCast(pos)) + mi] == chunk[mi]) mi += 1;
                const at: u32 = @intCast(@as(usize, @intCast(pos)) + mi);
                // A template tail (its generation prompt) is not stable across turns: cut the
                // restored state back to the agreed prefix instead of replaying the prompt.
                if (at > @as(u32, @intCast(pos)) and try rewindState(ld, slot, r.limit, at)) {
                    rewindDraft(ld, slot, r.limit, at);
                    r.limit = at;
                    std.log.info("ernie55: prefix shortened to {d} tokens", .{at});
                } else {
                    slot.state.clear();
                    unpinResume(slot);
                }
            }
            if (slot.prefix_resume != null) {
                const budget: c_int = @min(@as(c_int, @intCast(r.limit)), pos + rows);
                const drop_n: c_int = budget - pos;
                if (drop_n == rows) {
                    if (f.logits == .none) {
                        drop_all = true;
                    } else if (r.limit > 1 and try rewindState(ld, slot, r.limit, r.limit - 1)) {
                        // The whole chunk is cached but its last row's logits are needed: step
                        // the state back one row and forward only that.
                        rewindDraft(ld, slot, r.limit, r.limit - 1);
                        r.limit -= 1;
                        r.verified = r.limit;
                        skip = @as(c_int, @intCast(r.limit)) - pos;
                    } else {
                        slot.state.clear();
                        unpinResume(slot);
                    }
                } else {
                    skip = drop_n;
                    r.verified = @intCast(budget);
                }
            }
        } else unpinResume(slot);
    }
    if (!drop_all and slot.prefix_resume == null) {
        if (slot.state.valid and slot.state.pos == @as(u32, @intCast(pos))) {
            // Exactly where the state is: a pending snapshot (a fully accepted round) is done.
            slot.snap.clear();
        } else if (slot.snap.valid and slot.snap.pos == @as(u32, @intCast(pos))) {
            // A partially accepted round: the engine re-forwards the accepted prefix from the round's start.
            slot.state.restore(&slot.snap);
        } else {
            // The state is not at this position: forward the whole history from 0 and recapture it.
            if (pos != 0 and ops.shape(slot.history)[1] != pos + rows) {
                return Verdict.refuse(.failed, "ernie55: no history for this position");
            }
            slot.snap.clear();
            slot.state.clear();
            input = slot.history;
            offset = 0;
        }
    }
    if (skip > 0) {
        input = try g.slice(ids, &.{ 0, skip }, &.{ 1, rows }, &.{ 1, 1 });
        offset = pos + skip;
    }
    if (drop_all) return Verdict.ok;
    // The verify rows are provisional: keep the state before them for a rollback.
    if (f.mode == .verify) slot.state.snap(&slot.snap);

    const total: c_int = if (offset == pos) rows else ops.shape(input)[1];
    // Bounded graphs: a long prompt runs as warm-cache chunks instead of one huge graph, and only the
    // last chunk pays for the output head. The chunk shrinks with context so the DSA score block
    // ([heads, chunk, context] f32) stays bounded.
    const ctx_end: c_int = offset + total;
    const adaptive: c_int = @max(64, @min(max_chunk, @divTrunc(24_000_000, @max(1, ctx_end))));
    const chunk: c_int = if (f.logits == .all_rows) total else adaptive;
    var at: c_int = 0;
    while (at < total) : (at += chunk) {
        const n: c_int = @min(chunk, total - at);
        const last = at + n == total;
        var gc = ops.Graph.init(.{ .ctx = ld.stream.ctx });
        defer gc.deinit();
        const part = try gc.slice(input, &.{ 0, at }, &.{ 1, at + n }, &.{ 1, 1 });
        var hidden_row: A = state_mod.empty;
        var taps: A = state_mod.empty;
        const hidden = ld.m.run(&gc, part, offset + at, null, &slot.state, last, if (last and f.want_hidden) &hidden_row else null, if (ld.m.dspark != null and f.mode != .verify) &taps else null) catch |e| {
            slot.state.clear();
            slot.snap.clear();
            return e;
        };
        slot.state.pos = @intCast(offset + at + n);
        slot.state.valid = true;
        if (last and f.want_hidden) {
            const hs = ops.shape(hidden_row);
            const row = try gc.slice(hidden_row, &.{ 0, hs[1] - 1, 0 }, &.{ 1, hs[1], hs[2] }, &.{ 1, 1, 1 });
            out.hidden = .{ .ctx = retain(row).ctx };
        }
        // The logits and the draft context are branches of ONE trunk graph, so they share
        // ONE eval: MLX releases intermediate values after an eval, and a second eval of
        // the taps would re-run the whole trunk.
        var extras: [9]A = undefined;
        var nx: usize = 0;
        if (last and f.logits != .none) {
            const ls = ops.shape(hidden);
            const take: c_int = if (f.logits == .last_row) 1 else n;
            const picked = try gc.slice(hidden, &.{ 0, ls[1] - take, 0 }, &.{ 1, ls[1], ls[2] }, &.{ 1, 1, 1 });
            out.logits = .{ .ctx = retain(picked).ctx };
            extras[nx] = picked;
            nx += 1;
        }
        if (ld.m.dspark) |*d| {
            // Committed rows feed the MTP draft context; a verify's rows are provisional.
            if (f.mode != .verify) {
                try d.observe(&gc, &slot.draft, taps, offset + at, null);
                for (slot.draft.keys) |k| if (k.ctx != null) {
                    extras[nx] = k;
                    nx += 1;
                };
            }
        }
        // Materialize the state with them so the next step never builds on a lazy chain.
        slot.state.evalAll(extras[0..nx]);
    }
    // A completed prompt pass is the prefix a later request resumes from.
    if (slot.prefix_resume) |r| if (r.verified >= r.limit) unpinResume(slot);
    if (f.mode != .verify and total > 1 and f.logits != .none) saveCheckpoint(slot);
    return Verdict.ok;
}

/// One batched decode tick (`Caps.batches_decode`): a row per slot at its own position. Each
/// slot's own state advances; the trunk runs once over every slot's row together, so the
/// weights are read once for the whole group.
fn runBatched(ld: *Loaded, f: *const abi.Forward, out: *abi.ForwardOut) !Verdict {
    const n: usize = f.slots.len;
    if (n == 0 or n > model_mod.max_group) return Verdict.refuse(.unsupported, "ernie55: a batch is 1..32 slots");
    if (f.rows != 1) return Verdict.refuse(.unsupported, "ernie55: batched forwards are one row per slot");
    if (f.positions.len != n) return Verdict.refuse(.unsupported, "ernie55: one position per slot");
    if (f.ids.ctx != null) return Verdict.refuse(.unsupported, "ernie55: batched decode reads tokens");
    const toks = f.tokens.slice();
    if (toks.len != n) return Verdict.refuse(.unsupported, "ernie55: one token per slot");
    const ids = f.slots.slice();
    const poss = f.positions.slice();

    // Every slot's own state, or the serial path when one needs a recovery only it knows how to
    // do (a replay from history, a snapshot restore, a prefix resume): correctness there.
    var slot_ptrs: [model_mod.max_group]*Slot = undefined;
    var states: [model_mod.max_group]?*state_mod.State = undefined;
    for (ids, 0..) |id, k| {
        const s = try slotOf(ld, id);
        try ensureDraft(ld, s);
        if (!(s.state.valid and s.state.pos == poss[k]) or s.prefix_resume != null) return runSerialGroup(ld, f, out);
        slot_ptrs[k] = s;
        states[k] = &s.state;
    }

    var g = ops.Graph.init(.{ .ctx = ld.stream.ctx });
    defer g.deinit();
    const ids2 = try g.fromU32(toks, &.{ @intCast(n), 1 });

    // Each slot's history at its position, exactly as a plain decode step appends it.
    for (slot_ptrs[0..n], 0..) |s, k| {
        const pos: c_int = @intCast(poss[k]);
        const one = try g.fromU32(toks[k..k + 1], &.{ 1, 1 });
        if (s.history.ctx == null) {
            s.history = retain(one);
        } else {
            var base = s.history;
            if (ops.shape(base)[1] > pos) base = try g.slice(base, &.{ 0, 0 }, &.{ 1, pos }, &.{ 1, 1 });
            const joined = try g.concatenateAxis(&.{ base, one }, 1);
            _ = c.mlx_array_free(s.history);
            s.history = retain(joined);
        }
    }

    var hidden: A = state_mod.empty;
    var taps: A = state_mod.empty;
    const logits = try ld.m.runBatch(&g, ids2, .{
        .rows = 1,
        .offsets = poss,
        .states = states[0..n],
    }, true, if (f.want_hidden) &hidden else null, if (ld.m.dspark != null) &taps else null);

    // Each slot's row feeds its own draft context, in the same graph as the trunk.
    if (ld.m.dspark) |*d| {
        const tsh = ops.shape(taps);
        for (slot_ptrs[0..n], 0..) |s, k| {
            const kc: c_int = @intCast(k);
            const tap_k = try g.slice(taps, &.{ 0, kc, 0 }, &.{ 1, kc + 1, tsh[2] }, &.{ 1, 1, 1 });
            try d.observe(&g, &s.draft, tap_k, @intCast(poss[k]), null);
        }
    }
    for (slot_ptrs[0..n], 0..) |s, k| {
        s.state.pos = poss[k] + 1;
        s.state.valid = true;
        // Exactly where the state was: a pending snapshot (a fully accepted round) is done.
        s.snap.clear();
    }

    // ONE eval for every slot's state and draft keys beside the logits: a second eval would
    // re-run the trunk (MLX releases intermediate values after an eval).
    var list: std.ArrayList(A) = .empty;
    defer list.deinit(gpa);
    for (slot_ptrs[0..n]) |s| s.state.collectArrays(&list);
    for (slot_ptrs[0..n]) |s| for (s.draft.keys) |kk| {
        if (kk.ctx != null) list.append(gpa, kk) catch {};
    };
    list.append(gpa, logits) catch {};
    if (hidden.ctx != null) list.append(gpa, hidden) catch {};
    ops.Graph.forceAll(list.items);

    out.logits = .{ .ctx = retain(logits).ctx };
    if (hidden.ctx != null) out.hidden = .{ .ctx = retain(hidden).ctx };
    return Verdict.ok;
}

/// A batch whose slots cannot share one trunk graph runs as one serial forward per slot; the
/// per-slot results are concatenated back into the batch's row order.
fn runSerialGroup(ld: *Loaded, f: *const abi.Forward, out: *abi.ForwardOut) !Verdict {
    const n: usize = f.slots.len;
    var logits: [model_mod.max_group]A = @splat(state_mod.empty);
    var hidden: [model_mod.max_group]A = @splat(state_mod.empty);
    var made: usize = 0;
    defer {
        for (logits[0..made]) |a| _ = c.mlx_array_free(a);
        for (hidden[0..made]) |a| {
            if (a.ctx != null) _ = c.mlx_array_free(a);
        }
    }
    for (0..n) |k| {
        var f1 = f.*;
        f1.slots = .of(f.slots.slice()[k .. k + 1]);
        f1.positions = .of(f.positions.slice()[k .. k + 1]);
        f1.tokens = .of(f.tokens.slice()[k .. k + 1]);
        f1.rows = 1;
        f1.logits = .last_row;
        f1.ids = .{};
        var o1: abi.ForwardOut = .{};
        const v = try run(ld, &f1, &o1);
        if (!v.isOk()) return v;
        logits[k] = .{ .ctx = o1.logits.ctx };
        hidden[k] = .{ .ctx = o1.hidden.ctx };
        made += 1;
    }
    var g = ops.Graph.init(.{ .ctx = ld.stream.ctx });
    defer g.deinit();
    var lg = logits[0];
    for (logits[1..n]) |a| lg = try g.concatenateAxis(&.{ lg, a }, 1);
    out.logits = .{ .ctx = retain(lg).ctx };
    if (hidden[0].ctx != null) {
        var hd = hidden[0];
        for (hidden[1..n]) |a| hd = try g.concatenateAxis(&.{ hd, a }, 1);
        out.hidden = .{ .ctx = retain(hd).ctx };
    }
    return Verdict.ok;
}

/// Several slots' prompt spans as one call (`Caps.batches_prefill`): each row forwards as `run`
/// would carry it alone. A row that needs `run`'s own bookkeeping (a pending snapshot, a prefix
/// resume, a history replay) runs serially; plain rows share one batched trunk, chunked as `run`
/// chunks it, and each row's own logits, hidden rows and draft context come out of the one graph.
fn forwardGroup(mp: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) Verdict {
    const ld: *Loaded = @ptrCast(@alignCast(mp));
    return runPrefillGroup(ld, fs[0..n], outs[0..n]) catch |e| {
        std.log.err("ernie55: group prefill failed: {s}", .{@errorName(e)});
        return Verdict.refuse(.failed, "ernie55: group prefill failed");
    };
}

fn runPrefillGroup(ld: *Loaded, fs: []const abi.Forward, outs: []abi.ForwardOut) !Verdict {
    if (fs.len == 0 or fs.len > model_mod.max_group or fs.len != outs.len)
        return Verdict.refuse(.unsupported, "ernie55: a group is 1..32 slots");
    for (fs) |*f| {
        if (!plainPrefillRow(ld, f)) return runPrefillSerial(ld, fs, outs);
    }
    return runPrefillRows(ld, fs, outs);
}

fn runPrefillSerial(ld: *Loaded, fs: []const abi.Forward, outs: []abi.ForwardOut) !Verdict {
    for (fs, outs) |*f, *o| {
        const v = try run(ld, f, o);
        if (!v.isOk()) return v;
    }
    return Verdict.ok;
}

/// Rows a batched prefill can carry: a prompt span whose state is exactly at its position, with
/// none of the bookkeeping `run` would do first (a prefix resume, a pending snapshot, a
/// checkpointed prefix to restore).
fn plainPrefillRow(ld: *Loaded, f: *const abi.Forward) bool {
    if (f.rows == 0 or f.slots.len != 1 or f.positions.len != 1) return false;
    if (f.tokens.len != 0 or f.ids.ctx == null) return false;
    if (f.mode == .verify or f.mode == .batched_rows) return false;
    const pos: u32 = f.positions.slice()[0];
    const slot = ld.slots.get(f.slots.slice()[0]) orelse return false;
    if (slot.prefix_resume != null or slot.snap.valid) return false;
    if (slot.state.valid) {
        if (slot.state.pos != pos) return false;
    } else if (pos != 0) return false;
    // At a fresh prompt a checkpointed prefix would restore and verify rows instead of forwarding them.
    if (pos == 0) {
        const ids: A = .{ .ctx = f.ids.ctx };
        const data: [*c]const u32 = if (c.mlx_array_dtype(ids) == c.MLX_INT32)
            @ptrCast(c.mlx_array_data_int32(ids))
        else
            c.mlx_array_data_uint32(ids);
        if (data == null) return false;
        if (pickCheckpoint(data[0..@intCast(f.rows)]) != null) return false;
    }
    return true;
}

/// The batched prefill: every row's span through one trunk graph per step, with `run`'s adaptive
/// chunking so the graph stays bounded. Rows step together but keep their own lengths.
fn runPrefillRows(ld: *Loaded, fs: []const abi.Forward, outs: []abi.ForwardOut) !Verdict {
    const n = fs.len;
    var slot_ptrs: [model_mod.max_group]*Slot = undefined;
    var total: [model_mod.max_group]c_int = undefined;
    var off: [model_mod.max_group]c_int = undefined;
    var states: [model_mod.max_group]?*state_mod.State = undefined;
    var ids_in: [model_mod.max_group]A = undefined;
    for (fs, 0..) |*f, k| {
        const slot = try slotOf(ld, f.slots.slice()[0]);
        try ensureDraft(ld, slot);
        slot_ptrs[k] = slot;
        total[k] = @intCast(f.rows);
        off[k] = @intCast(f.positions.slice()[0]);
        states[k] = &slot.state;
        ids_in[k] = .{ .ctx = f.ids.ctx };
    }
    // History exactly as `run` appends it: a prompt at position 0 starts over, a later span extends.
    for (0..n) |k| {
        const s = slot_ptrs[k];
        if (off[k] == 0) {
            if (s.history.ctx != null) _ = c.mlx_array_free(s.history);
            s.history = retain(ids_in[k]);
        } else if (s.history.ctx == null) {
            s.history = retain(ids_in[k]);
        } else {
            var gh = ops.Graph.init(.{ .ctx = ld.stream.ctx });
            defer gh.deinit();
            var base = s.history;
            if (ops.shape(base)[1] > off[k]) base = try gh.slice(base, &.{ 0, 0 }, &.{ 1, off[k] }, &.{ 1, 1 });
            const joined = try gh.concatenateAxis(&.{ base, ids_in[k] }, 1);
            gh.force(joined);
            _ = c.mlx_array_free(s.history);
            s.history = retain(joined);
        }
    }

    var at: [model_mod.max_group]c_int = @splat(0);
    var left: [model_mod.max_group]c_int = total;
    while (true) {
        var any = false;
        var step: [model_mod.max_group]u32 = @splat(0);
        for (0..n) |k| {
            if (left[k] == 0) continue;
            // `run`'s adaptive chunk: the graph stays bounded as the context grows.
            const ctx_end: c_int = off[k] + at[k] + left[k];
            const adaptive: c_int = @max(64, @min(max_chunk, @divTrunc(24_000_000, @max(1, ctx_end))));
            step[k] = @intCast(@min(adaptive, left[k]));
            any = true;
        }
        if (!any) break;
        var g = ops.Graph.init(.{ .ctx = ld.stream.ctx });
        defer g.deinit();
        var counts: [model_mod.max_group]u32 = @splat(0);
        var pos: [model_mod.max_group]u32 = @splat(0);
        var active: [model_mod.max_group]A = undefined;
        var na: usize = 0;
        var head = false;
        for (0..n) |k| {
            counts[k] = step[k];
            pos[k] = @intCast(off[k] + at[k]);
            if (step[k] == 0) continue;
            const nk: c_int = @intCast(step[k]);
            active[na] = try g.slice(ids_in[k], &.{ 0, at[k] }, &.{ 1, at[k] + nk }, &.{ 1, 1 });
            na += 1;
            if (at[k] + nk == total[k]) head = true;
        }
        var all = active[0];
        for (active[1..na]) |part| all = try g.concatenateAxis(&.{ all, part }, 1);
        var hidden: A = state_mod.empty;
        var taps: A = state_mod.empty;
        const logits = try ld.m.runBatch(&g, all, .{
            .rows = 0,
            .counts = counts[0..n],
            .offsets = pos[0..n],
            .states = states[0..n],
        }, head, if (head) &hidden else null, if (ld.m.dspark != null) &taps else null);

        var list: std.ArrayList(A) = .empty;
        defer list.deinit(gpa);
        for (slot_ptrs[0..n]) |s| s.state.collectArrays(&list);
        var start: c_int = 0;
        for (0..n) |k| {
            if (step[k] == 0) continue;
            const s = slot_ptrs[k];
            const nk: c_int = @intCast(step[k]);
            s.state.pos = @intCast(pos[k] + step[k]);
            s.state.valid = true;
            if (ld.m.dspark) |*d| {
                const tsh = ops.shape(taps);
                const tap_k = try g.slice(taps, &.{ 0, start, 0 }, &.{ 1, start + nk, tsh[2] }, &.{ 1, 1, 1 });
                try d.observe(&g, &s.draft, tap_k, @intCast(pos[k]), null);
            }
            if (at[k] + nk == total[k]) {
                // As `run` returns them: the hidden is the last forwarded row, the logits are the
                // last `take` rows of the head's output.
                const hs = ops.shape(hidden);
                if (fs[k].want_hidden) {
                    const last = try g.slice(hidden, &.{ 0, start + nk - 1, 0 }, &.{ 1, start + nk, hs[2] }, &.{ 1, 1, 1 });
                    list.append(gpa, last) catch {};
                    outs[k].hidden = .{ .ctx = retain(last).ctx };
                }
                if (fs[k].logits != .none) {
                    const ls = ops.shape(logits);
                    const take: c_int = if (fs[k].logits == .last_row) 1 else nk;
                    const picked = try g.slice(logits, &.{ 0, start + nk - take, 0 }, &.{ 1, start + nk, ls[2] }, &.{ 1, 1, 1 });
                    list.append(gpa, picked) catch {};
                    outs[k].logits = .{ .ctx = retain(picked).ctx };
                }
            }
            at[k] += nk;
            left[k] -= nk;
            start += nk;
        }
        if (ld.m.dspark != null) for (slot_ptrs[0..n]) |s| for (s.draft.keys) |kk| {
            if (kk.ctx != null) list.append(gpa, kk) catch {};
        };
        // ONE eval of the step: every slot's state, draft context and the rows kept this step.
        ops.Graph.forceAll(list.items);
    }
    // A completed prompt pass is the prefix a later request resumes from.
    for (slot_ptrs[0..n], 0..) |s, k| {
        if (fs[k].mode != .verify and total[k] > 1 and fs[k].logits != .none) saveCheckpoint(s);
    }
    return Verdict.ok;
}

var meter_buf: [256]u8 = undefined;

/// The slot's round counters, reported in its request summary and reset there.
fn meters(mp: *anyopaque, slot_id: u32, out: *abi.Str) callconv(.c) void {
    const ld: *Loaded = @ptrCast(@alignCast(mp));
    const slot = ld.slots.get(slot_id) orelse {
        out.* = abi.Str.of("");
        return;
    };
    const per_round: f64 = if (slot.mtp_rounds == 0) 0 else @as(f64, @floatFromInt(slot.mtp_accepted)) / @as(f64, @floatFromInt(slot.mtp_rounds));
    const text = std.fmt.bufPrint(&meter_buf, "ernie55 MTP: {d} rounds, {d} verify rows, {d} drafts kept ({d:.2}/round), {d} yielded\n", .{
        slot.mtp_rounds, slot.mtp_rows, slot.mtp_accepted, per_round, slot.mtp_yielded,
    }) catch "";
    out.* = abi.Str.of(text);
    slot.mtp_rounds = 0;
    slot.mtp_rows = 0;
    slot.mtp_accepted = 0;
    slot.mtp_yielded = 0;
}

/// Ends a prefix resume: the checkpoint it reads is no longer pinned.
fn unpinResume(slot: *Slot) void {
    if (slot.prefix_resume) |r| {
        if (checkpoints[r.entry].pins > 0) checkpoints[r.entry].pins -= 1;
        slot.prefix_resume = null;
    }
}

/// Keeps the slot's committed prefix as an LRU checkpoint (the oldest unpinned entry is reused).
fn saveCheckpoint(slot: *Slot) void {
    if (!slot.state.valid or slot.state.pos < prefix_cache_min_tokens or slot.state.pos > prefix_cache_max_tokens) return;
    if (slot.history.ctx == null) return;
    const hs = ops.shape(slot.history);
    if (hs[1] < @as(c_int, @intCast(slot.state.pos))) return;
    var harr = slot.history;
    const hvec = c.mlx_vector_array_new_data(&harr, 1);
    _ = c.mlx_eval(hvec);
    _ = c.mlx_vector_array_free(hvec);
    // The ids may arrive as int32 (the engine's array) or uint32 (built from the token list):
    // both are the same 4-byte ids, so read the bits through the matching accessor.
    const data: [*c]const u32 = if (c.mlx_array_dtype(slot.history) == c.MLX_INT32)
        @ptrCast(c.mlx_array_data_int32(slot.history))
    else
        c.mlx_array_data_uint32(slot.history);
    if (data == null) return;
    var pick: ?*Checkpoint = null;
    const n: usize = slot.state.pos;
    for (&checkpoints) |*cp| {
        // An entry for the same prefix is refreshed, not duplicated (pinned or not: its tokens
        // stay identical, and a resumer has already copied what it reads).
        if (cp.tokens.len == n and std.mem.eql(u32, cp.tokens, data[0..n])) {
            pick = cp;
            break;
        }
        // Another slot is still reading a pinned entry: never evict it.
        if (cp.pins > 0) continue;
        if (pick == null or cp.used < pick.?.used) pick = cp;
    }
    const target = pick orelse return;
    const toks = gpa.dupe(u32, data[0..n]) catch return;
    if (target.tokens.len > 0) gpa.free(target.tokens);
    target.tokens = toks;
    if (target.state.layers.len == 0) target.state = state_mod.State.init(@intCast(slot.state.layers.len)) catch return;
    target.state.clear();
    slot.state.snap(&target.state);
    if (target.draft_keys.len == 0 and slot.draft.keys.len > 0)
        target.draft_keys = gpa.alloc(A, slot.draft.keys.len) catch return;
    for (target.draft_keys, slot.draft.keys) |*dst, src| state_mod.put(dst, src);
    target.draft_offset = slot.draft.offset;
    target.draft_rows = slot.draft.rows;
    checkpoint_clock += 1;
    target.used = checkpoint_clock;
    std.log.info("ernie55: prefix checkpoint at {d} tokens", .{target.tokens.len});
}

/// `history[from..to]` on the host (a materialized read; history is the exact token sequence).
fn historyTokens(slot: *Slot, from: c_int, to: c_int) ?[]const u32 {
    if (slot.history.ctx == null) return null;
    const hs = ops.shape(slot.history);
    if (hs[1] < to) return null;
    var harr = slot.history;
    const vec = c.mlx_vector_array_new_data(&harr, 1);
    _ = c.mlx_eval(vec);
    _ = c.mlx_vector_array_free(vec);
    const data: [*c]const u32 = if (c.mlx_array_dtype(slot.history) == c.MLX_INT32)
        @ptrCast(c.mlx_array_data_int32(slot.history))
    else
        c.mlx_array_data_uint32(slot.history);
    if (data == null) return null;
    return data[@intCast(from)..@intCast(to)];
}

/// The longest checkpoint whose visible tokens match this prompt chunk (its tail is verified as
/// the later chunks arrive).
fn pickCheckpoint(chunk: []const u32) ?u32 {
    var best: ?u32 = null;
    for (&checkpoints, 0..) |*cp, i| {
        if (cp.tokens.len == 0) continue;
        const n = @min(cp.tokens.len, chunk.len);
        if (!std.mem.eql(u32, cp.tokens[0..n], chunk[0..n])) continue;
        if (best == null or cp.tokens.len > checkpoints[best.?].tokens.len) best = @intCast(i);
    }
    return best;
}

/// Puts checkpoint `idx` into the slot: its state and its draft context.
fn restoreCheckpoint(slot: *Slot, idx: u32) void {
    const cp = &checkpoints[idx];
    slot.state.clear();
    cp.state.snap(&slot.state);
    if (cp.draft_keys.len > 0) {
        for (slot.draft.keys, cp.draft_keys) |*k, src| state_mod.put(k, src);
        slot.draft.offset = cp.draft_offset;
        slot.draft.rows = cp.draft_rows;
    }
    checkpoint_clock += 1;
    cp.used = checkpoint_clock;
    std.log.info("ernie55: prefix resume at {d} tokens", .{cp.tokens.len});
}

fn deinitCheckpoints() void {
    for (&checkpoints) |*cp| {
        if (cp.tokens.len > 0) gpa.free(cp.tokens);
        cp.tokens = &.{};
        cp.state.deinit();
        cp.state = .{ .layers = &.{} };
        for (cp.draft_keys) |*k| state_mod.put(k, state_mod.empty);
        if (cp.draft_keys.len > 0) gpa.free(cp.draft_keys);
        cp.draft_keys = &.{};
        cp.used = 0;
    }
}

fn ensureDraft(ld: *Loaded, slot: *Slot) !void {
    if (ld.m.dspark != null and slot.draft.keys.len == 0)
        slot.draft = try ld.m.dspark.?.initContext(gpa);
}

fn mtpActive(mp: *anyopaque) callconv(.c) bool {
    const ld: *Loaded = @ptrCast(@alignCast(mp));
    return ld.m.dspark != null;
}

fn mtpStep(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const ld: *Loaded = @ptrCast(@alignCast(mp));
    const d = if (ld.m.dspark) |*x| x else return Verdict.refuse(.unsupported, "ernie55: no dspark head");
    if (f.slots.len != 1 or f.positions.len != 1) return Verdict.refuse(.unsupported, "ernie55: one slot per round");
    if (f.tokens.len != 1) return Verdict.refuse(.unsupported, "ernie55: a round starts from one token");
    const slot = slotOf(ld, f.slots.slice()[0]) catch return Verdict.refuse(.failed, "ernie55: out of memory for a slot's state");
    ensureDraft(ld, slot) catch return Verdict.refuse(.failed, "ernie55: out of memory");
    const p0: c_int = @intCast(f.positions.slice()[0]);
    const t1: u32 = f.tokens.slice()[0];
    if (!(slot.state.valid and slot.state.pos == @as(u32, @intCast(p0))))
        return Verdict.refuse(.failed, "ernie55: state is not at the round's position");
    out.round = mtpRound(ld, d, slot, f, p0, t1) catch |e| {
        std.log.err("ernie55: MTP round failed: {s}", .{@errorName(e)});
        slot.state.clear();
        slot.snap.clear();
        return Verdict.refuse(.failed, "ernie55: MTP round failed");
    };
    return Verdict.ok;
}

/// Opens the verify `f` asks for (`NativeDrafter.verify`): draft its block, forward it through the
/// trunk, and keep the rows provisional (snapshot taken, no commit).
fn verifyRound(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const ld: *Loaded = @ptrCast(@alignCast(mp));
    const fs: [*]const abi.Forward = @ptrCast(f);
    const outs: [*]abi.ForwardOut = @ptrCast(out);
    return openVerify(ld, fs[0..1], outs[0..1]) catch |e| {
        std.log.err("ernie55: verify failed: {s}", .{@errorName(e)});
        return Verdict.refuse(.failed, "ernie55: verify failed");
    };
}

/// Opens the verifies of a whole group (`NativeDrafter.verify_group`): every lane's block is padded
/// to the group's widest and forwarded as one batched trunk.
fn verifyGroup(mp: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) Verdict {
    const ld: *Loaded = @ptrCast(@alignCast(mp));
    return openVerify(ld, fs[0..n], outs[0..n]) catch |e| {
        std.log.err("ernie55: group verify failed: {s}", .{@errorName(e)});
        return Verdict.refuse(.failed, "ernie55: group verify failed");
    };
}

fn openVerify(ld: *Loaded, fs: []const abi.Forward, outs: []abi.ForwardOut) !Verdict {
    const d = if (ld.m.dspark) |*x| x else return Verdict.refuse(.unsupported, "ernie55: no dspark head");
    if (fs.len == 0 or fs.len > max_lanes or fs.len != outs.len) return Verdict.refuse(.unsupported, "ernie55: a round is 1..16 slots");
    // A verify while one is open discards the open one (its provisional rows roll back).
    discardOpen(ld);
    var lanes: [max_lanes]OpenLane = @splat(.{});
    var maxcap: c_int = 0;
    for (fs, 0..) |*f, k| {
        if (f.slots.len != 1 or f.positions.len != 1 or f.tokens.len != 1) return Verdict.refuse(.unsupported, "ernie55: one slot per lane");
        const slot = try slotOf(ld, f.slots.slice()[0]);
        try ensureDraft(ld, slot);
        const p0: c_int = @intCast(f.positions.slice()[0]);
        const t1: u32 = f.tokens.slice()[0];
        if (!(slot.state.valid and slot.state.pos == @as(u32, @intCast(p0))))
            return Verdict.refuse(.failed, "ernie55: state is not at the round's position");
        const bs: c_int = @intCast(d.block_size);
        const want: c_int = if (f.accept_cap == 0) @min(bs, @as(c_int, abi.max_round_tokens) - 1) else @min(@as(c_int, @intCast(f.accept_cap)), bs);
        // At long context a verify row costs more than the drafts return: verify t1 alone.
        const cap: c_int = if (p0 > 4096) 0 else want;
        lanes[k].slot_id = slot.id;
        lanes[k].p0 = @intCast(p0);
        lanes[k].cap = @intCast(cap);
        lanes[k].tokens[0] = t1;
        // The engine's copy plan gives the drafts to verify; the rest of a short copy is drafted.
        var have: c_int = 0;
        if (f.draft_ids.len > 0) {
            const cp = f.draft_ids.slice();
            have = @min(cap, @as(c_int, @intCast(cp.len)));
            @memcpy(lanes[k].tokens[1..@intCast(1 + have)], cp[0..@intCast(have)]);
        }
        if (cap > have) {
            var drafts: [abi.max_round_tokens]u32 = undefined;
            // A copied draft has no law of ours: a partly copied block stays point masses.
            var law: A = .{ .ctx = null };
            try draftBlock(ld, d, slot, f, t1, cap, &drafts, if (have == 0) &law else null);
            @memcpy(lanes[k].tokens[1 + @as(usize, @intCast(have))..@intCast(1 + cap)], drafts[@intCast(have)..@intCast(cap)]);
            lanes[k].law = law;
        }
        maxcap = @max(maxcap, cap);
    }
    const rows: c_int = 1 + maxcap;
    const n = fs.len;
    // Every lane's rows, slot-major, each block padded to the group's widest with t1.
    var idbuf: [max_lanes * 16]u32 = undefined;
    const per = @as(usize, @intCast(rows));
    for (0..n) |k| {
        const base = k * per;
        idbuf[base] = lanes[k].tokens[0];
        for (1..per) |r| {
            idbuf[base + r] = if (r <= lanes[k].cap) lanes[k].tokens[r] else lanes[k].tokens[0];
        }
    }
    var states: [max_lanes]?*state_mod.State = undefined;
    var offs: [max_lanes]u32 = undefined;
    for (lanes[0..n], 0..) |lane, k| {
        const slot = ld.slots.get(lane.slot_id).?;
        states[k] = &slot.state;
        offs[k] = lane.p0;
        slot.state.snap(&slot.snap);
    }
    var g = ops.Graph.init(.{ .ctx = ld.stream.ctx });
    defer g.deinit();
    const ids = try g.fromU32(idbuf[0 .. n * per], &.{ @intCast(n), rows });
    var taps: A = state_mod.empty;
    const logits = try ld.m.runBatch(&g, ids, .{ .rows = rows, .offsets = offs[0..n], .states = states[0..n] }, true, null, &taps);
    for (lanes[0..n]) |lane| {
        const slot = ld.slots.get(lane.slot_id).?;
        slot.state.pos = lane.p0 + @as(u32, @intCast(rows));
    }
    // ONE eval of the trunk's consumers (every lane's state, logits, taps): a second eval re-runs it.
    var list: std.ArrayList(A) = .empty;
    defer list.deinit(gpa);
    for (lanes[0..n]) |lane| ld.slots.get(lane.slot_id).?.state.collectArrays(&list);
    list.append(gpa, logits) catch {};
    list.append(gpa, taps) catch {};
    ops.Graph.forceAll(list.items);

    const ls = ops.shape(logits);
    const ts = ops.shape(taps);
    for (lanes[0..n], outs[0..n], 0..) |*lane, *o, k| {
        const start: c_int = @intCast(k * per);
        const nrows: c_int = @intCast(1 + lane.cap);
        const row = try g.slice(logits, &.{ 0, start, 0 }, &.{ 1, start + nrows, ls[2] }, &.{ 1, 1, 1 });
        o.logits = .{ .ctx = retain(try g.reshape(row, &.{ nrows, ls[2] })).ctx };
        o.round.n = @intCast(nrows);
        o.round.rows = @intCast(nrows);
        o.round.position = lane.p0 + @as(u32, @intCast(nrows));
        for (0..@intCast(nrows)) |i| o.round.tokens[i] = lane.tokens[i];
        const tap = try g.slice(taps, &.{ 0, start, 0 }, &.{ 1, start + @as(c_int, @intCast(rows)), ts[2] }, &.{ 1, 1, 1 });
        lane.taps = retain(tap);
        o.draft_probs = .{ .ctx = lane.law.ctx };
        lane.law = .{ .ctx = null };
    }
    ld.open = .{ .active = true, .rows = @intCast(rows), .lanes = lanes, .count = n };
    return Verdict.ok;
}

/// The open verify's second half (`NativeDrafter.finish`): keeps `t1` and the first `accepted`
/// drafts, rewinds the state to them, and commits them to the draft context and the history.
fn finishRound(mp: *anyopaque, accepted: u32, out: *abi.ForwardOut) callconv(.c) Verdict {
    const ld: *Loaded = @ptrCast(@alignCast(mp));
    const outs: [*]abi.ForwardOut = @ptrCast(out);
    return finishLanes(ld, &.{accepted}, outs[0..1]) catch |e| {
        std.log.err("ernie55: finish failed: {s}", .{@errorName(e)});
        return Verdict.refuse(.failed, "ernie55: finish failed");
    };
}

/// `finish` for the group `verify_group` left open (`NativeDrafter.finish_group`).
fn finishGroup(mp: *anyopaque, slots: [*]const u32, accepted: [*]const u32, outs: [*]abi.ForwardOut, n: u32) callconv(.c) Verdict {
    const ld: *Loaded = @ptrCast(@alignCast(mp));
    _ = slots;
    return finishLanes(ld, accepted[0..n], outs[0..n]) catch |e| {
        std.log.err("ernie55: group finish failed: {s}", .{@errorName(e)});
        return Verdict.refuse(.failed, "ernie55: group finish failed");
    };
}

fn finishLanes(ld: *Loaded, accepted: []const u32, outs: []abi.ForwardOut) !Verdict {
    if (!ld.open.active) return Verdict.refuse(.failed, "ernie55: no open verify");
    if (accepted.len != ld.open.count or outs.len != ld.open.count) return Verdict.refuse(.failed, "ernie55: finish lanes do not match the open verify");
    const d = if (ld.m.dspark) |*x| x else return Verdict.refuse(.unsupported, "ernie55: no dspark head");
    for (ld.open.lanes[0..ld.open.count], accepted, outs) |*lane, acc, *o| try commitLane(ld, d, lane, acc, o);
    closeOpen(ld);
    return Verdict.ok;
}

/// Commits one lane's kept rows: truncates the verify to them (or replays them when a compressor
/// window completed inside it), feeds the draft context, and appends the history.
fn commitLane(ld: *Loaded, d: *dspark_mod.Dspark, lane: *OpenLane, accepted: u32, out: *abi.ForwardOut) !void {
    const slot = try slotOf(ld, lane.slot_id);
    const p0: u32 = lane.p0;
    const keep: u32 = 1 + @min(accepted, lane.cap);
    const position: u32 = p0 + keep;
    if (keep == ld.open.rows) {
        // Fully accepted: the state stands after every verify row; feed the draft context all of them.
        var g = ops.Graph.init(.{ .ctx = ld.stream.ctx });
        defer g.deinit();
        try d.observe(&g, &slot.draft, lane.taps, @intCast(p0), null);
        var list: std.ArrayList(A) = .empty;
        defer list.deinit(gpa);
        slot.state.collectArrays(&list);
        for (slot.draft.keys) |kk| {
            if (kk.ctx != null) list.append(gpa, kk) catch {};
        }
        ops.Graph.forceAll(list.items);
        slot.snap.clear();
    } else {
        var replay = false;
        {
            var g = ops.Graph.init(.{ .ctx = ld.stream.ctx });
            defer g.deinit();
            // Keep the verify's first rows rather than replaying them; the taps slice with them.
            if (try truncateAfterVerify(ld, slot, p0, ld.open.rows, position)) {
                const ts = ops.shape(lane.taps);
                const kept = try g.slice(lane.taps, &.{ 0, 0, 0 }, &.{ 1, @intCast(keep), ts[2] }, &.{ 1, 1, 1 });
                try d.observe(&g, &slot.draft, kept, @intCast(p0), null);
                slot.snap.clear();
            } else {
                replay = true;
            }
        }
        if (replay) {
            // A window completed inside the verify: roll back to the round's start and re-run the kept rows.
            slot.state.restore(&slot.snap);
            var g = ops.Graph.init(.{ .ctx = ld.stream.ctx });
            defer g.deinit();
            const ids = try g.fromU32(lane.tokens[0..keep], &.{ 1, @intCast(keep) });
            var taps: A = state_mod.empty;
            _ = try ld.m.run(&g, ids, @intCast(p0), null, &slot.state, true, null, &taps);
            slot.state.pos = position;
            try d.observe(&g, &slot.draft, taps, @intCast(p0), null);
            slot.state.evalAll(&.{taps});
            slot.draft.evalAll();
        } else {
            slot.state.evalAll(&.{});
            slot.draft.evalAll();
        }
        slot.state.pos = position;
    }
    appendHistory(ld, slot, lane.tokens[0..keep]) catch {};
    out.round.position = position;
    slot.mtp_rounds += 1;
    slot.mtp_rows += ld.open.rows;
    slot.mtp_accepted += @min(accepted, lane.cap);
    // Acceptance tracking, as the greedy step does: the plain stretch grows while a round is not paying.
    const min_tenths: u32 = @min(60, 15 + p0 * 15 / 8192);
    if (lane.cap == 0) {
        if (slot.yield_skip > 0) slot.yield_skip -= 1;
    } else {
        slot.acc_ema = (3 * slot.acc_ema + accepted * 10) / 4;
        slot.yield_skip = if (slot.acc_ema < min_tenths) @min(64, @max(8, slot.yield_skip * 2)) else 0;
    }
}

/// Frees the open verify's bookkeeping (its rows stay as the finish left them).
fn closeOpen(ld: *Loaded) void {
    for (ld.open.lanes[0..ld.open.count]) |*lane| {
        if (lane.taps.ctx != null) _ = c.mlx_array_free(lane.taps);
        if (lane.law.ctx != null) _ = c.mlx_array_free(lane.law);
    }
    ld.open = .{};
}

/// Abandons the open verify: every lane's provisional rows roll back to its round's start.
fn discardOpen(ld: *Loaded) void {
    if (!ld.open.active) return;
    for (ld.open.lanes[0..ld.open.count]) |lane| {
        if (ld.slots.get(lane.slot_id)) |s| {
            if (s.snap.valid) s.state.restore(&s.snap);
        }
    }
    closeOpen(ld);
}

/// Drops the state's rows after `to` (it stands at `from`): every structure is an append, so this
/// is a suffix cut, except when a compressor window completed in between (then it fails untouched).
fn rewindState(ld: *Loaded, slot: *Slot, from: u32, to: u32) !bool {
    const ratio: u32 = blk: {
        for (ld.m.layers) |*layer| {
            if (!layer.is_dsa) break :blk layer.attention.hca.compress_ratio;
        }
        break :blk 0;
    };
    if (ratio != 0 and from / ratio != to / ratio) return false;
    var g = ops.Graph.init(.{ .ctx = ld.stream.ctx });
    defer g.deinit();
    const dropped: c_int = @intCast(from - to);
    for (ld.m.layers, slot.state.layers) |*layer, *ls| {
        if (layer.is_dsa) {
            ls.dsa.n = to;
            continue;
        }
        const hca = &layer.attention.hca;
        const d: c_int = @intCast(hca.head_dim);
        const ks = ops.shape(ls.hca.keys);
        if (dropped > ks[0]) return false;
        // The window buffer must still cover what the queries after `to` attend.
        if (ls.hca.key_n < hca.window and ls.hca.key_n != from) return false;
        state_mod.put(&ls.hca.keys, try g.slice(ls.hca.keys, &.{ 0, 0 }, &.{ ks[0] - dropped, ks[1] }, &.{ 1, 1 }));
        ls.hca.key_n -= @intCast(dropped);
        ls.hca.pooled_n = to / ratio;
        const part: c_int = @intCast(to % ratio);
        const ps = ops.shape(ls.hca.part_kv);
        if (ps[0] > part) {
            state_mod.put(&ls.hca.part_kv, try g.slice(ls.hca.part_kv, &.{ 0, 0 }, &.{ part, d }, &.{ 1, 1 }));
            state_mod.put(&ls.hca.part_gate, try g.slice(ls.hca.part_gate, &.{ 0, 0 }, &.{ part, d }, &.{ 1, 1 }));
        }
        ls.hca.part_n = @intCast(part);
    }
    slot.state.pos = to;
    return true;
}

/// Rewinds the draft context with the state (its keys are the committed rows' tail).
fn rewindDraft(ld: *Loaded, slot: *Slot, from: u32, to: u32) void {
    const dropped: u32 = from - to;
    if (dropped == 0 or slot.draft.keys.len == 0 or dropped > slot.draft.rows) return;
    var g = ops.Graph.init(.{ .ctx = ld.stream.ctx });
    defer g.deinit();
    const drop: c_int = @intCast(dropped);
    for (slot.draft.keys) |*k| {
        if (k.ctx == null) continue;
        const ks = ops.shape(k.*);
        const keep = ks[2] - drop;
        if (keep <= 0) {
            state_mod.put(k, state_mod.empty);
            continue;
        }
        const sliced = g.slice(k.*, &.{ 0, 0, 0, 0 }, &.{ ks[0], ks[1], keep, ks[3] }, &.{ 1, 1, 1, 1 }) catch continue;
        state_mod.put(k, sliced);
    }
    slot.draft.rows -= dropped;
    slot.draft.offset -= dropped;
}

/// Cuts the state the verify left back to `new_pos`, keeping its first rows: every structure is a
/// plain suffix append, except when a compressor window completed inside the chunk (then the part
/// buffer was reset mid-chunk and the caller must replay instead). Returns false without touching
/// anything in that case.
fn truncateAfterVerify(ld: *Loaded, slot: *Slot, p0: u32, rows: u32, new_pos: u32) !bool {
    if (!try rewindState(ld, slot, p0 + rows, new_pos)) return false;
    return true;
}

/// The DSpark block drafts for `t1`: `cap` ids, each slot's bias from the last pick. A sampled
/// round (`Forward.draft_temperature` above zero, `laws` asked) draws each draft from the Markov
/// law at that temperature, seeded by the engine, and returns the law's rows `[cap, vocab]` f32 so
/// the engine can accept exactly (Leviathan residual). Greedy rounds argmax and return no law.
fn draftBlock(ld: *Loaded, d: *dspark_mod.Dspark, slot: *Slot, f: *const abi.Forward, t1: u32, cap: c_int, drafts: *[abi.max_round_tokens]u32, laws: ?*A) !void {
    if (cap == 0) return;
    const vocab: c_int = ops.shape(ld.m.lm_head)[0];
    const temp = f.draft_temperature;
    const sampled = temp > 0 and laws != null;
    var g = ops.Graph.init(.{ .ctx = ld.stream.ctx });
    defer g.deinit();
    const block = try d.block(&g, &slot.draft, t1, ld.m.embed, ld.m.lm_head);
    var idx: A = try g.fromU32(&.{t1}, &.{1});
    var picks: [abi.max_round_tokens]A = undefined;
    var rows: [abi.max_round_tokens]A = undefined;
    for (0..@intCast(cap)) |i| {
        const row = try g.slice(block, &.{ @intCast(i), 0 }, &.{ @intCast(i + 1), vocab }, &.{ 1, 1 });
        var z = try d.markov(&g, idx, row);
        if (f.suppress_mask.ctx != null) z = try g.where(.{ .ctx = f.suppress_mask.ctx }, try g.scalar(-std.math.inf(f32)), z);
        if (sampled) {
            const scaled = try g.div(try g.astype(z, c.MLX_FLOAT32), try g.scalar(temp));
            rows[i] = try g.softmaxAxis(scaled, -1, false);
            // A key per position, derived from the engine's seed: the draws are deterministic.
            const key = try g.randomKey(f.draft_seed +% @as(u64, i) *% 0x9E3779B97F4A7C15);
            idx = try g.randomCategorical(scaled, -1, key);
            picks[i] = idx;
        } else {
            idx = try g.argmaxAxis(z, -1, false);
            picks[i] = idx;
        }
    }
    const stacked = try g.concatenateAxis(picks[0..@intCast(cap)], 0);
    if (sampled) {
        const law = try g.concatenateAxis(rows[0..@intCast(cap)], 0);
        ops.Graph.forceAll(&.{ stacked, law });
        const data = c.mlx_array_data_uint32(stacked);
        for (0..@intCast(cap)) |i| drafts[i] = data[i];
        laws.?.* = retain(law);
        return;
    }
    g.force(stacked);
    const data = c.mlx_array_data_uint32(stacked);
    for (0..@intCast(cap)) |i| drafts[i] = data[i];
}

fn mtpRound(ld: *Loaded, d: *dspark_mod.Dspark, slot: *Slot, f: *const abi.Forward, p0: c_int, t1: u32) !abi.Round {
    if (slot.yield_skip > 0 or p0 > 4096) {
        // The drafts have not been paying (or the context makes a verify row cost far more than a
        // plain one): forward t1 alone this round and retry drafting later.
        if (slot.yield_skip > 0) slot.yield_skip -= 1;
        var g = ops.Graph.init(.{ .ctx = ld.stream.ctx });
        defer g.deinit();
        const ids = try g.fromU32(&.{t1}, &.{ 1, 1 });
        var taps: A = state_mod.empty;
        const logits = try ld.m.run(&g, ids, p0, null, &slot.state, true, null, &taps);
        const am = try g.argmaxAxis(logits, -1, false);
        ops.Graph.forceAll(&.{ am, taps });
        const next = c.mlx_array_data_uint32(am)[0];
        try d.observe(&g, &slot.draft, taps, p0, null);
        slot.state.pos = @intCast(p0 + 1);
        slot.state.evalAll(&.{});
        slot.draft.evalAll();
        appendHistory(ld, slot, &.{t1}) catch {};
        var round: abi.Round = .{};
        round.n = 1;
        round.next_token = next;
        round.rows = 1;
        round.position = @intCast(p0 + 1);
        round.tokens[0] = t1;
        slot.mtp_yielded += 1;
        return round;
    }
    // One drafted round must beat that many plain rows on average: the bar rises with context,
    // where each verify row costs more attention while the weights amortize the same.
    const min_tenths: u32 = @min(60, 15 + @as(u32, @intCast(@max(0, p0))) * 15 / 8192);
    const bs: c_int = @intCast(d.block_size);
    const cap: c_int = if (f.accept_cap == 0) @min(bs, @as(c_int, abi.max_round_tokens) - 1) else @min(@as(c_int, @intCast(f.accept_cap)), bs);

    // Draft: block logits, then the Markov chain over slots (each slot's bias from the last pick).
    var drafts: [abi.max_round_tokens]u32 = undefined;
    try draftBlock(ld, d, slot, f, t1, cap, &drafts, null);

    // Verify: one chunk of [t1, drafts...] through the trunk, keeping a rollback point.
    var ids_buf: [abi.max_round_tokens]u32 = undefined;
    ids_buf[0] = t1;
    @memcpy(ids_buf[1..@intCast(1 + cap)], drafts[0..@intCast(cap)]);
    var accepted: u32 = 0;
    var next_token: u32 = 0;
    var replay = false;
    {
        var g = ops.Graph.init(.{ .ctx = ld.stream.ctx });
        defer g.deinit();
        slot.state.snap(&slot.snap);
        const ids = try g.fromU32(ids_buf[0..@intCast(1 + cap)], &.{ 1, 1 + cap });
        var taps: A = state_mod.empty;
        const logits = try ld.m.run(&g, ids, p0, null, &slot.state, true, null, &taps);
        const am = try g.argmaxAxis(logits, -1, false); // [1, 1+cap]
        ops.Graph.forceAll(&.{ am, taps });
        const data = c.mlx_array_data_uint32(am);
        while (accepted < cap and data[accepted] == drafts[accepted]) accepted += 1;
        next_token = data[accepted];
        slot.state.pos = @intCast(p0 + 1 + cap);
        if (accepted == cap) {
            try d.observe(&g, &slot.draft, taps, p0, null);
            slot.snap.clear();
        } else {
            const new_pos: u32 = @intCast(p0 + 1 + @as(c_int, @intCast(accepted)));
            // Keep the verify's first rows rather than replaying them; the taps slice with them.
            if (try truncateAfterVerify(ld, slot, @intCast(p0), @intCast(1 + cap), new_pos)) {
                const ts = ops.shape(taps);
                const kept = try g.slice(taps, &.{ 0, 0, 0 }, &.{ 1, @intCast(1 + accepted), ts[2] }, &.{ 1, 1, 1 });
                try d.observe(&g, &slot.draft, kept, p0, null);
                slot.snap.clear();
            } else {
                replay = true;
            }
        }
    }

    if (replay) {
        // A window completed inside the verify: roll back to the round's start and re-run the kept rows.
        slot.state.restore(&slot.snap);
        var g = ops.Graph.init(.{ .ctx = ld.stream.ctx });
        defer g.deinit();
        const ids = try g.fromU32(ids_buf[0..@intCast(1 + accepted)], &.{ @as(c_int, 1), @intCast(1 + accepted) });
        var taps: A = state_mod.empty;
        _ = try ld.m.run(&g, ids, p0, null, &slot.state, true, null, &taps);
        slot.state.pos = @intCast(p0 + 1 + @as(c_int, @intCast(accepted)));
        try d.observe(&g, &slot.draft, taps, p0, null);
        slot.state.evalAll(&.{taps});
    }

    slot.state.evalAll(&.{});
    slot.draft.evalAll();

    slot.mtp_rounds += 1;
    slot.mtp_rows += @intCast(1 + cap);
    slot.mtp_accepted += accepted;
    // Track acceptance and yield when a drafted round is not paying: the plain stretch doubles
    // (8, 16, 32, 64) while retries stay unproductive, and drafting resumes once one pays.
    slot.acc_ema = (3 * slot.acc_ema + accepted * 10) / 4;
    slot.yield_skip = if (slot.acc_ema < min_tenths) @min(64, @max(8, slot.yield_skip * 2)) else 0;

    // Commit the kept tokens to the replay history.
    const n_tokens: u32 = 1 + accepted;
    appendHistory(ld, slot, ids_buf[0..n_tokens]) catch {};

    var round: abi.Round = .{};
    round.n = n_tokens;
    round.accepted = accepted;
    round.next_token = next_token;
    round.rows = @intCast(1 + cap);
    round.position = @intCast(p0 + @as(c_int, @intCast(n_tokens)));
    for (0..n_tokens) |i| round.tokens[i] = ids_buf[i];
    return round;
}

fn appendHistory(ld: *Loaded, slot: *Slot, tokens: []const u32) !void {
    var g = ops.Graph.init(.{ .ctx = ld.stream.ctx });
    defer g.deinit();
    const ids = try g.fromU32(tokens, &.{ 1, @intCast(tokens.len) });
    if (slot.history.ctx == null) {
        slot.history = retain(ids);
        return;
    }
    const joined = try g.concatenateAxis(&.{ slot.history, ids }, 1);
    _ = c.mlx_array_free(slot.history);
    slot.history = retain(joined);
}

/// The conformance fixture: a tiny ERNIE-shaped config. The weights and the forward land with the port.
pub fn conformanceFixture(a: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    const files = [_]kit.sdk.fixture.File{
        .{ .name = "config.json", .bytes =
        \\{"model_type":"ernie5_5_moe","vocab_size":64,"hidden_size":32,"intermediate_size":64,
        \\"num_hidden_layers":1,"num_attention_heads":4,"head_dim":16,"q_lora_rank":16,"o_groups":2,"o_lora_rank":8,
        \\"sliding_window":8,"compress_ratios":[128],"hc_mult":4,"hc_sinkhorn_iters":2,
        \\"moe_intermediate_size":16,"moe_latent_size":8,"n_routed_experts":8,"num_experts_per_tok":2,
        \\"hybrid_mla_num_attention_heads":4,"hybrid_mla_kv_lora_rank":8,"hybrid_mla_qk_nope_head_dim":8,
        \\"hybrid_mla_qk_rope_head_dim":8,"hybrid_mla_v_head_dim":16,"index_n_heads":4,"index_head_dim":8,
        \\"index_topk":4,"rope_theta":10000,"compress_rope_theta":10000,"max_position_embeddings":1024}
        },
        .{ .name = "generation_config.json", .bytes = "{\"temperature\":0.6}" },
    };
    return .{ .files = try a.dupe(kit.sdk.fixture.File, &files) };
}

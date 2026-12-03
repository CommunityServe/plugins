//! DSpark behind the engine's served-drafter seam (`abi.NativeDrafter`). mlx-serve's in-tree deepseek_v41 runs its
//! rounds on an engine-private path (the engine's `spec/dspark.zig` calling the module); an outside plugin has only the
//! seam, so the engine's served-drafter rounds decide what each round runs (its round ladder, its copies of the
//! context in `Forward.draft_ids`, its sampled accept) and this file runs them on the copied module's own round
//! functions (`dsparkDraft`, `dsparkDraftSampled`, `dsparkBeginWith`, `dsparkRoundWith`, `dsparkFinish`), as the in-tree
//! path's `moduleRound` does:
//! - `step`: a greedy round, the module's exact argmax accept (`dsparkRoundWith`, under the sampler's suppress mask);
//! - `verify` + `finish`: a sampled round, the engine accepting under the request's sampling: `verify` leaves the
//!   module's verify open and hands the rows' logits (and, with `draft_temperature`, the drafts' law, as the in-tree
//!   `NVFP4_DS41_DRAFT_SAMPLE` draws them), `finish` keeps what the engine accepted.
//! Not here (the in-tree path's own): its confidence and policy2 width policies (the engine's ladder prices the rows),
//! group rounds (one request's round at a time), and a request's prompt ids in the draft vocabulary
//! (`DRAFT_VOCAB_PROMPT`: the seam hands no prompt; the pack's `draft-vocab.txt` serves alone).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const dsv41 = @import("ds41/deepseek_v41.zig");
const runner = @import("ds41/plugin.zig");

const Verdict = abi.Verdict;
const gpa = std.heap.c_allocator;

pub const native_drafter = abi.NativeDrafter{ .step = &step, .verify = &verify, .finish = &finish };

/// One open sampled verify (`verify` .. `finish`): one request's round at a time.
var open: ?dsv41.DsparkPending = null;

/// The slots whose state has its draft-vocabulary mode for its request (`dsv41.draftVocabMode`), cleared when the
/// engine releases the slot (`released`). The in-tree path sets it once a request, before its first round.
var moded: std.AutoHashMapUnmanaged(u32, bool) = .empty;

/// The engine released `slot`: its next request sets its draft-vocabulary mode again.
pub fn released(slot: u32) void {
    _ = moded.remove(slot);
}

fn refuse(comptime why: []const u8) Verdict {
    return Verdict.refuse(.failed, "nvfp4_ds41: " ++ why);
}

fn failed(e: anyerror) Verdict {
    std.log.err("nvfp4_ds41: a DSpark round failed: {t}", .{e});
    return Verdict.named(.failed, @errorName(e));
}

/// What a round starts from: the module, its active state, `t1`, and the round's checks.
const Entry = struct { mdl: *dsv41.Dsv41Model, st: *dsv41.State, t1: u32 };

fn enter(mp: *anyopaque, f: *const abi.Forward, out: *const abi.ForwardOut, greedy: bool) union(enum) { ok: Entry, no: Verdict } {
    if (out.size < @sizeOf(abi.ForwardOut)) return .{ .no = refuse("the host's ForwardOut has no round") };
    const mdl = runner.moduleOf(mp);
    if (mdl.dspark == null) return .{ .no = refuse("the DSpark stages are not loaded") };
    if (f.tokens.len != 1) return .{ .no = refuse("a round starts from one committed token") };
    // A verify the engine never finished (its accept failed) keeps nothing past `t1`.
    if (open) |stale| {
        var p = stale;
        open = null;
        if (mdl.dec_state) |*st| if (dsv41.dsparkFinish(mdl, gpa, st, &p, 0, 0)) |r| {
            var kept = r;
            kept.deinit(gpa);
        } else |_| {};
        p.deinit();
    }
    const st = if (mdl.dec_state) |*s| s else return .{ .no = refuse("no state to draft from (no prompt forward yet)") };
    if (f.positions.len > 0 and st.n != f.positions.slice()[0]) return .{ .no = refuse("the position does not follow the model's state") };
    const slot: u32 = if (f.slots.len > 0) f.slots.slice()[0] else 0;
    if (!(moded.get(slot) orelse false)) {
        dsv41.draftVocabMode(mdl, st, greedy);
        moded.put(gpa, slot, true) catch return .{ .no = refuse("out of memory") };
    }
    mdl.suppress = .{ .ctx = f.suppress_mask.ctx };
    return .{ .ok = .{ .mdl = mdl, .st = st, .t1 = f.tokens.slice()[0] } };
}

/// The drafts this round verifies: the engine's copy of the context (`draft_ids`) or the stages' block, at most
/// `accept_cap` and the module's verify width, and none from the first stop id on (a round that commits a stop would
/// leave the state past what the request keeps).
fn draftFor(e: Entry, f: *const abi.Forward) !dsv41.DsparkDraft {
    var d = if (f.draft_ids.len > 0) blk: {
        const copy = f.draft_ids.slice();
        const ids = try gpa.alloc(u32, copy.len + 1);
        ids[0] = e.t1;
        @memcpy(ids[1..], copy);
        break :blk dsv41.DsparkDraft{ .ids = ids, .len = copy.len, .logits = &.{}, .confidence = &.{} };
    } else try dsv41.dsparkDraft(e.mdl, gpa, e.st, e.t1);
    trim(&d, f, e.mdl);
    return d;
}

fn trim(d: *dsv41.DsparkDraft, f: *const abi.Forward, mdl: *const dsv41.Dsv41Model) void {
    d.len = @min(d.len, f.accept_cap, dsv41.maxVerifyDrafts(mdl));
    const stops = f.stop_ids.slice();
    for (d.ids[1 .. d.len + 1], 0..) |id, k| if (std.mem.indexOfScalar(u32, stops, id) != null) {
        d.len = k;
        break;
    };
}

fn write(out: *abi.ForwardOut, r: *const dsv41.DsparkRound, rows: usize, position: usize) void {
    const n = @min(r.tokens.len, abi.max_round_tokens);
    out.round.n = @intCast(n);
    out.round.accepted = r.accepted;
    out.round.next_token = r.next_token;
    out.round.rows = @intCast(rows);
    out.round.position = position;
    @memcpy(out.round.tokens[0..n], r.tokens[0..n]);
}

/// A greedy round: draft (or take the engine's copy), verify `[t1, drafts]`, keep the longest prefix the trunk's
/// masked argmax agrees with, the trunk's token after it pending.
fn step(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const e = switch (enter(mp, f, out, true)) {
        .ok => |x| x,
        .no => |v| return v,
    };
    var d = draftFor(e, f) catch |err| return failed(err);
    defer d.deinit(gpa);
    var r = dsv41.dsparkRoundWith(e.mdl, gpa, e.st, e.t1, &d, f.accept_cap) catch |err| return failed(err);
    defer r.deinit(gpa);
    write(out, &r, d.len + 1, e.st.n);
    return .ok;
}

/// The first half of a sampled round: the drafts (drawn from the drafts' own law at `draft_temperature` when the
/// switch serves, else argmax or the engine's copy) and the verify's logits `[rows, vocab]` f32; the verify stays open.
fn verify(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const e = switch (enter(mp, f, out, false)) {
        .ok => |x| x,
        .no => |v| return v,
    };
    var q: mlx.mlx_array = .{ .ctx = null };
    var d = blk: {
        if (f.draft_ids.len == 0 and f.draft_temperature > 0 and dsv41.draftSampleServes(e.mdl)) {
            const sd = sampled(e, f.draft_temperature, f.draft_seed) catch |err| return failed(err);
            q = sd.q;
            var dd = sd.d;
            trim(&dd, f, e.mdl);
            break :blk dd;
        }
        break :blk draftFor(e, f) catch |err| return failed(err);
    };
    defer d.deinit(gpa);
    var p = dsv41.dsparkBeginWith(e.mdl, gpa, e.st, e.t1, &d) catch |err| {
        if (q.ctx != null) _ = mlx.mlx_array_free(q);
        return failed(err);
    };
    var logits = mlx.mlx_array_new();
    mlx.check(mlx.mlx_astype(&logits, p.vl_g, .float32, e.mdl.s)) catch |err| {
        _ = mlx.mlx_array_free(logits);
        if (q.ctx != null) _ = mlx.mlx_array_free(q);
        if (dsv41.dsparkFinish(e.mdl, gpa, e.st, &p, 0, 0)) |r| {
            var kept = r;
            kept.deinit(gpa);
        } else |_| {}
        p.deinit();
        return failed(err);
    };
    const rows = p.b + 1;
    out.logits = .{ .ctx = logits.ctx };
    if (q.ctx != null) {
        out.draft_probs = .{ .ctx = (rowsOf(q, p.b, e.mdl.s) catch |err| {
            _ = mlx.mlx_array_free(q);
            return failed(err);
        }).ctx };
        _ = mlx.mlx_array_free(q);
    }
    out.round.n = @intCast(rows);
    out.round.rows = @intCast(rows);
    @memcpy(out.round.tokens[0..rows], p.verify[0..rows]);
    open = p;
    return .ok;
}

/// The second half: keep `t1` and the first `accepted` drafts of the open verify.
fn finish(mp: *anyopaque, accepted: u32, out: *abi.ForwardOut) callconv(.c) Verdict {
    const mdl = runner.moduleOf(mp);
    var p = open orelse return refuse("no verify is open");
    open = null;
    defer p.deinit();
    if (accepted > p.b) return refuse("more drafts accepted than verified");
    const st = if (mdl.dec_state) |*s| s else return refuse("the open verify's state is gone");
    var r = dsv41.dsparkFinish(mdl, gpa, st, &p, accepted, 0) catch |err| return failed(err);
    defer r.deinit(gpa);
    write(out, &r, p.b + 1, st.n);
    return .ok;
}

/// A sampled draft (the in-tree path's `draftSampled`): the block's uniforms from a fresh key of the round's seed, its
/// tokens drawn from softmax(row / T) of the Markov-biased rows, and their law `q`.
fn sampled(e: Entry, temperature: f32, seed: u64) !dsv41.SampledDraft {
    const s = e.mdl.s;
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, seed));
    const lo = mlx.mlx_array_new_float(0);
    defer _ = mlx.mlx_array_free(lo);
    const hi = mlx.mlx_array_new_float(1);
    defer _ = mlx.mlx_array_free(hi);
    var u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u);
    try mlx.check(mlx.mlx_random_uniform(&u, lo, hi, &[_]c_int{ @intCast(e.mdl.ds_block), @intCast(e.mdl.vocab) }, 2, .float32, key, s));
    return dsv41.dsparkDraftSampled(e.mdl, gpa, e.st, e.t1, u, 1 / @max(temperature, 1e-5));
}

/// The first `n` rows of the drafts' law `q` [block, vocab] (a new reference), as many as the verify carries.
fn rowsOf(q: mlx.mlx_array, n: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(q);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, q, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(n), sh[1] }, 2, &[_]c_int{ 1, 1 }, 2, s));
    return out;
}

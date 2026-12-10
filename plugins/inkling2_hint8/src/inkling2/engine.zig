//! Thinking Machines Inkling 2 Mini (`inkling2_loop`, text and images), in mlx-lm's layout (`models/inkling2`), oMLX's oQ or as released:
//! 24 layers of weights applied 48 times per token, the middle 12 run three times, each pass with its own KV cache and conv
//! windows and, after the first, messages from the pass before. The stream between layers is depth attention over
//! saved blocks, not a plain residual, so the forward is the plugin's own loop (`layers.zig`), not a base's.

const std = @import("std");
const log = @import("mlx_serve").log;
const abi = @import("mlx_serve").abi.plugin;
const load_plan = @import("load_plan.zig");
const sdk = @import("mlx_serve").sdk;
const mlx = @import("mlx_serve").mlx;
const device = @import("mlx_serve").mlx_device;
const ops = @import("mlx_serve").mlx_ops;
const bases = @import("../compat/bases.zig");
const block = @import("../compat/block.zig");
const run_mod = @import("../compat/run.zig");
const loader = @import("../compat/llama_load.zig");
const layers = @import("layers.zig");
const kernels = @import("kernels.zig");
const relnax_q8 = @import("relnax_q8.zig");
const pf_int8 = @import("pf_int8.zig");
const experts_i8 = @import("experts_i8.zig");
const hint8_trunk = @import("hint8_trunk.zig");
const vision = @import("vision.zig");
const media = @import("media.zig");
const draft = @import("draft.zig");
const dflash2 = @import("dflash2.zig");
const kv = @import("../compat/kv.zig");
const rounds = @import("../compat/rounds.zig");
const sdk_host = @import("mlx_serve").host;
const verifyQmmNaxAvailable = @import("mlx_serve").blocks.linear.verify_qmm_nax.verifyQmmNaxAvailable;
pub const config = @import("../../config.zig");
/// The levers' handles (`registry.take`), the fixed rows (`registry.fixed`), the forward's record and the load's record.
const registry = config.registry;

pub const plugin = config.plugin;

const b = bases.blocks;
const Array = mlx.mlx_array;
const Linear = b.linear.Linear;
const gpa = std.heap.c_allocator;

/// MLX's nvfp4 global scale is the block's amax; the codes times their block scales carry it over 6 x 448.
const nvfp4_global_unit: f32 = 6.0 * 448.0;
/// `At.affine8`'s group, `tests/convert_inkling2.py`'s GROUP_SIZE.
const q8_group = 64;
/// Tensors the load's `At.affine8` quantized, for its engagement line.
var q8_tensors: u32 = 0;

/// The dense `[out, in]` `l` (unowned) as MLX's 8-bit affine at `q8_group`, evaluated; its dense handle released.
fn quant8(l: Linear, s: mlx.mlx_stream) !Linear {
    var v = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(v);
    try mlx.check(mlx.mlx_quantize(&v, l.w, mlx.mlx_optional_int.some(q8_group), mlx.mlx_optional_int.some(8), "affine", .{ .ctx = null }, s));
    var parts: [3]Array = @splat(.{ .ctx = null });
    errdefer for (parts) |p| if (p.ctx != null) {
        _ = mlx.mlx_array_free(p);
    };
    for (&parts, 0..) |*p, k| {
        p.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(p, v, k));
    }
    try ops.evalMany(&parts);
    _ = mlx.mlx_array_free(l.w);
    return .{ .w = parts[0], .s = parts[1], .b = parts[2], .bits = 8, .group_size = q8_group, .mode = .affine };
}

/// The slots whose rounds one verify carries, and whose rings the Spec keeps (the current one and `max_open - 1` parked).
const max_open = 16;

/// Online per-slot logistic calibration for DFlash2 tree node selection (`logit(p) = slope * logit(q) + intercept[pos]`).
/// Kept per slot on `Spec` so fresh greedy requests start from the identical deterministic prior.
const TreeCalib = struct {
    slope: f32 = 0.7,
    intercepts: [8]f32 = .{ 0.0, -0.35, -0.8, -0.75, -0.75, -0.85, -0.45, -0.45 },
    lr: f32 = 0.04,

    fn observeWithMode(c: *TreeCalib, pos: usize, q: f32, accepted: bool, subprob_q_cal: bool) void {
        if (pos >= c.intercepts.len or !(q > 0.0) or !(q <= 1.0)) return;
        const qc = std.math.clamp(q, 1e-6, 1.0 - 1e-6);
        const lq = @log(qc / (1.0 - qc));
        const slope_eff: f32 = if (subprob_q_cal) 1.0 else c.slope;
        const z = slope_eff * lq + c.intercepts[pos];
        const p = 1.0 / (1.0 + @exp(-z));
        const err = @as(f32, if (accepted) 1.0 else 0.0) - p;
        c.intercepts[pos] = std.math.clamp(c.intercepts[pos] + c.lr * err, -3.5, 2.5);
        if (!subprob_q_cal) {
            c.slope = std.math.clamp(c.slope + (c.lr * 0.25) * err * lq, 0.25, 2.0);
        }
    }

    fn observe(c: *TreeCalib, pos: usize, q: f32, accepted: bool) void {
        c.observeWithMode(pos, q, accepted, false);
    }

    fn observeSubprob(c: *TreeCalib, pos: usize, q_cal: f32, accepted: bool) void {
        c.observeWithMode(pos, q_cal, accepted, true);
    }
};

/// What the bundled drafter reads off the trunk's forwards: the taps (the stream entering a few visits, and the
/// final-normed output) at the newest committed positions of a sequence. The ring is one engine slot's (`select`);
/// the other slots that ran lately keep theirs parked, so interleaved requests each draft from their own context.
/// A forward that does not continue its slot's ring restarts it.
pub const Spec = struct {
    /// The visits whose input is a tap; the last tap is the final-normed output.
    visits: []const u32,
    /// Rows kept: the drafter's window less the block's anchor.
    keep: c_int,
    /// Pre-allocated slack ring `[1, cap, taps * hidden]`, live window `[ring_start..ring_len)` (at most `keep` rows),
    /// and the position after its last row.
    ring: Array = .{},
    ring_start: c_int = 0,
    ring_len: c_int = 0,
    end: u64 = 0,
    /// The drafter's context keys and values projected from the ring, parked and released with it.
    context: draft.ContextKv = .{},
    /// The engine slot the ring is of, and the rings of other slots, the least recently parked replaced first.
    owner: u32 = 0,
    /// Positions of an adopted ring (`adopt`) the new request's sequence shares; the next push may cut back to them.
    agree: u64 = 0,
    /// What the drafter's confidence in a draft has been worth on the slot's sequence (another's says nothing of it).
    calib: rounds.Calibration = .{ .head = true },
    /// Per-slot online logistic calibration for DFlash2 tree expansion.
    tree_calib: TreeCalib = .{},
    /// Decayed acceptance counts for sampled bundled-drafter group sizing (`stepGroupBundled`).
    group_hit: f32 = 0,
    group_seen: f32 = 0,
    parked: [max_open - 1]Parked = @splat(.{}),
    clock: u64 = 0,
    /// Set for a verify: the visits read the caches without appending and leave their rows here.
    opens: ?[]kernels.Open = null,
    /// A verify's taps `[1, S, taps * hidden]`, held until its accept.
    held: Array = .{},
    /// Set when a drafter layer attends every committed position: a push hands it each forward's rows, all of them.
    full: ?*const draft.Drafter = null,
    /// Speculative Round `N+1` DFlash2 candidate/edge prep enqueued at the end of solo Round `N` `stepGroup`.
    pre_draft: PreDraft = .{},
    /// PRE_DRAFT_CONC's next tree for a group of 2..8 greedy lanes, built at the end of a group's round: the next round
    /// of the same lanes, at the same positions, tokens, width, stops, copies and calibration, verifies it as built.
    group_pre_draft: GroupPreDraft = .{},

    pub const GroupPreDraft = struct {
        valid: bool = false,
        n: usize = 0,
        slot_ids: [max_open]u32 = @splat(0),
        positions: [max_open]u64 = @splat(0),
        t1s: [max_open]u32 = @splat(0),
        w_rows: u32 = 0,
        max_children: c_int = 4,
        r: c_int = 0,
        k: c_int = 0,
        stops_hash: u64 = 0,
        copy_hashes: [max_open]u64 = @splat(0),
        calib_slopes: [max_open]f32 = @splat(0),
        calib_intercepts: [max_open][8]f32 = @splat(@splat(0)),
        cands: Array = .{},
        tree_tokens: Array = .{},
        tree_parent: Array = .{},
        tree_tmeta: Array = .{},
        tree_next_q: Array = .{},
        tree_draws: Array = .{},
        tree_scores: Array = .{},

        pub fn clear(self: *GroupPreDraft) void {
            for ([_]Array{
                self.cands,
                self.tree_tokens,
                self.tree_parent,
                self.tree_tmeta,
                self.tree_next_q,
                self.tree_draws,
                self.tree_scores,
            }) |a| if (a.ctx != null) {
                _ = mlx.mlx_array_free(a);
            };
            self.* = .{};
        }
    };

    pub const PreDraft = struct {
        valid: bool = false,
        tree_valid: bool = false,
        slot: u32 = 0,
        pos: u64 = 0,
        t1: u32 = 0,
        w_rows: u32 = 0,
        max_children: c_int = 4,
        r: c_int = 0,
        k: c_int = 0,
        stops_hash: u64 = 0,
        copy_hash: u64 = 0,
        calib_slope: f32 = 0,
        calib_intercepts: [8]f32 = @splat(0),
        t1_arr: Array = .{},
        cands: Array = .{},
        probs: Array = .{},
        tree_tokens: Array = .{},
        tree_parent: Array = .{},
        tree_tmeta: Array = .{},
        tree_next_q: Array = .{},
        tree_draws: Array = .{},
        tree_scores: Array = .{},

        pub fn clear(self: *PreDraft) void {
            for ([_]Array{
                self.t1_arr,
                self.cands,
                self.probs,
                self.tree_tokens,
                self.tree_parent,
                self.tree_tmeta,
                self.tree_next_q,
                self.tree_draws,
                self.tree_scores,
            }) |a| if (a.ctx != null) {
                _ = mlx.mlx_array_free(a);
            };
            self.* = .{};
        }
    };

    const Parked = struct { owner: u32 = 0, ring: Array = .{}, ring_start: c_int = 0, ring_len: c_int = 0, end: u64 = 0, at: u64 = 0, context: draft.ContextKv = .{}, calib: rounds.Calibration = .{ .head = true }, tree_calib: TreeCalib = .{}, group_hit: f32 = 0, group_seen: f32 = 0, pre_draft: PreDraft = .{} };

    /// Makes slot `from`'s ring slot `slot`'s, valid for the positions before `agree` (`Forward.adopt_slot`): a new
    /// request that repeats `from`'s sequence that far continues its drafter.
    pub fn adopt(sp: *Spec, from: u32, slot: u32, agree: u64) void {
        sp.select(from);
        sp.pre_draft.clear();
        sp.group_pre_draft.clear();
        sp.owner = slot;
        sp.agree = agree;
    }

    /// Makes `slot`'s ring the current one.
    pub fn select(sp: *Spec, slot: u32) void {
        if (slot == sp.owner) return;
        sp.clock += 1;
        var to: usize = 0;
        var found = false;
        for (sp.parked, 0..) |p, i| {
            if (p.ring.ctx != null and p.owner == slot) {
                to = i;
                found = true;
                break;
            }
            if (p.at < sp.parked[to].at) to = i;
        }
        var theirs = sp.parked[to];
        if (!found) {
            if (theirs.ring.ctx != null) _ = mlx.mlx_array_free(theirs.ring);
            theirs.context.release();
            theirs.pre_draft.clear();
        }
        sp.parked[to] = .{ .owner = sp.owner, .ring = sp.ring, .ring_start = sp.ring_start, .ring_len = sp.ring_len, .end = sp.end, .at = sp.clock, .context = sp.context, .calib = sp.calib, .tree_calib = sp.tree_calib, .group_hit = sp.group_hit, .group_seen = sp.group_seen, .pre_draft = sp.pre_draft };
        sp.ring = if (found) theirs.ring else .{};
        sp.ring_start = if (found) theirs.ring_start else 0;
        sp.ring_len = if (found) theirs.ring_len else 0;
        sp.end = if (found) theirs.end else 0;
        sp.context = if (found) theirs.context else .{};
        sp.calib = if (found) theirs.calib else .{ .head = true };
        sp.tree_calib = if (found) theirs.tree_calib else .{};
        sp.group_hit = if (found) theirs.group_hit else 0;
        sp.group_seen = if (found) theirs.group_seen else 0;
        sp.pre_draft = if (found) theirs.pre_draft else .{};
        sp.owner = slot;
    }

    /// The context rows before `position`; 0 when the ring ends elsewhere.
    pub fn rows(sp: *const Spec, position: u64) c_int {
        return if (sp.ring.ctx != null and sp.ring_len > sp.ring_start and sp.end == position) sp.ring_len - sp.ring_start else 0;
    }

    /// Zero-copy view of the live window `[1, ring_len - ring_start, taps * hidden]`.
    pub fn ringView(sp: *const Spec, g: *ops.Graph) !Array {
        return g.sliceAxis(sp.ring, 1, sp.ring_start, sp.ring_len);
    }

    /// The taps of the rows from `first` on (`parts` side by side): they extend the ring in place or compact/restart it.
    fn push(sp: *Spec, g: *ops.Graph, first: u64, parts: []const ops.Array) !void {
        try sp.pushOpt(g, first, parts, true);
    }

    fn pushOpt(sp: *Spec, g: *ops.Graph, first: u64, parts: []const ops.Array, flush: bool) !void {
        sp.pre_draft.clear();
        sp.group_pre_draft.clear();
        const n = ops.shape(parts[0])[1];
        if (n == 0) return;
        const used = sp.ring_len - sp.ring_start;
        // An adopted ring the request repeats past `first` is cut back to it, its newest rows a later turn's.
        if (sp.ring.ctx != null and used > 0 and first < sp.end and first <= sp.agree and sp.end - first < used) {
            sp.ring_len -= @intCast(sp.end - first);
            sp.end = first;
            sp.context.cut(first);
        }
        sp.agree = 0;
        const continues = sp.rows(first) > 0;
        if (!continues) {
            sp.context.release();
            sp.ring_start = 0;
            sp.ring_len = 0;
        }
        if (sp.full) |d| try d.appendFull(g, &sp.context, parts, first);
        const taps = try draft.Drafter.sideBySide(g, parts, @max(0, n - sp.keep), n);
        const tsh = ops.shape(taps);
        const n_new = tsh[1];
        const width = tsh[2];
        const dt = ops.dtype(taps);
        const slack: c_int = @min(sp.keep, 512);
        const cap: c_int = sp.keep + slack;
        const reuse = sp.ring.ctx != null and ops.shape(sp.ring)[1] >= cap and ops.shape(sp.ring)[2] == width and ops.dtype(sp.ring) == dt;
        var next_start: c_int = undefined;
        var next_len: c_int = undefined;
        var next_arr: Array = undefined;
        if (reuse and sp.ring_len + n_new <= ops.shape(sp.ring)[1]) {
            // Donate `sp.ring` in place: free the old handle before `asyncMany` so MLX sees refcount 1.
            const at = sp.ring_len;
            next_arr = g.escape(try g.sliceUpdate(sp.ring, taps, &.{ 0, at, 0 }, &.{ 1, at + n_new, width }));
            next_len = at + n_new;
            next_start = @max(sp.ring_start, next_len - sp.keep);
            _ = mlx.mlx_array_free(sp.ring);
            sp.ring = .{};
        } else {
            var buf = try g.zeros(&.{ 1, cap, width }, dt);
            var keep_old: c_int = 0;
            if (continues and sp.ring_len > sp.ring_start and n_new < sp.keep) {
                keep_old = @min(sp.ring_len - sp.ring_start, sp.keep - n_new);
                const tail = try g.sliceAxis(sp.ring, 1, sp.ring_len - keep_old, sp.ring_len);
                buf = try g.sliceUpdate(buf, tail, &.{ 0, 0, 0 }, &.{ 1, keep_old, width });
            }
            buf = try g.sliceUpdate(buf, taps, &.{ 0, keep_old, 0 }, &.{ 1, keep_old + n_new, width });
            next_arr = g.escape(buf);
            next_start = 0;
            next_len = keep_old + n_new;
            if (sp.ring.ctx != null) {
                _ = mlx.mlx_array_free(sp.ring);
                sp.ring = .{};
            }
        }
        // Evaluated now: left lazy, each forward would hang another update off the last.
        {
            errdefer {
                _ = mlx.mlx_array_free(next_arr);
                sp.ring_start = 0;
                sp.ring_len = 0;
                sp.end = 0;
            }
            if (flush) try ops.asyncMany(&.{next_arr});
        }
        sp.ring = next_arr;
        sp.ring_start = next_start;
        sp.ring_len = next_len;
        sp.end = first + @as(u64, @intCast(n));
    }

    fn deinit(sp: *Spec) void {
        sp.pre_draft.clear();
        sp.group_pre_draft.clear();
        for ([_]Array{ sp.ring, sp.held }) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        for (sp.parked) |p| if (p.ring.ctx != null) {
            _ = mlx.mlx_array_free(p.ring);
        };
        sp.context.release();
        for (&sp.parked) |*p| {
            p.context.release();
            p.pre_draft.clear();
        }
    }
};

pub const Model = struct {
    pub const batches_decode = true;

    pub const Weights = struct {
        embed: b.embed.TableEmbed.Weights,
        embed_norm: Array,
        final_norm: Array,
        head: layers.Head.Weights,
        body: layers.Body,
        /// The drafter's taps; null on a pack without one.
        spec: ?*Spec = null,
    };

    /// One forward of `ids` (`[1, rows]` int32). Results are owned by `g`.
    pub fn forward(w: *const Weights, shared: *const block.Shared, g: *ops.Graph, ids: ops.Array, run: run_mod.Run) !run_mod.Out {
        var c = run.ctx(g, shared);
        // The embedding is normed before the media rows land on it, as mlx-lm's `embed_inputs`.
        const h = try run.input(g, try g.rmsNorm(try b.embed.TableEmbed.forward(&w.embed, &c, ids), w.embed_norm, w.body.cfg.rms_norm_eps), ids);
        if (run.slots == 1) return sequence(w, shared, g, h, run);
        // A verify of several slots' blocks: all their rows as one sequence, each slot's behind its own cache and state.
        if (run.rows > 1 and w.spec != null and w.spec.?.opens != null) return sequence(w, shared, g, try g.reshape(h, &.{ 1, run.slots * run.rows, -1 }), run);
        // Batched slots, a row each, ride the kernels as rows; elsewhere (a CPU stream, several rows) a slot at a time.
        if (run.rows == 1 and kernels.batches(g, &w.body, h, run.slots)) {
            var out = try sequence(w, shared, g, try g.reshape(h, &.{ 1, run.slots, -1 }), run);
            if (out.hidden.ctx != null) out.hidden = try g.reshape(out.hidden, &.{ run.slots, 1, -1 });
            return out;
        }
        const n: usize = @intCast(run.slots);
        if (n > kernels.max_slots) return error.TooManySlots;
        var logits: [kernels.max_slots]ops.Array = undefined;
        var hidden: [kernels.max_slots]ops.Array = undefined;
        for (0..n) |i| {
            const at: c_int = @intCast(i);
            var one = run;
            one.slots = 1;
            one.positions = run.positions[i .. i + 1];
            one.caches = if (run.caches.len > i) run.caches[i .. i + 1] else &.{};
            const out = try sequence(w, shared, g, try g.sliceAxis(h, 0, at, at + 1), one);
            logits[i] = out.logits;
            hidden[i] = out.hidden;
        }
        return .{
            .logits = if (logits[0].ctx != null) try g.concat(logits[0..n], 0) else .{},
            .hidden = if (hidden[0].ctx != null) try g.concat(hidden[0..n], 0) else .{},
        };
    }

    /// Profile lines printed for short forwards, by slot count (1..8; 0 = more).
    var prof_decode_prints_by_slots: [9]u32 = @splat(0);

    fn printForwardProfile(prof: *const kernels.ForwardProfile, slots: c_int, rows: c_int, offset: u64, mode: abi.Mode, wall_ns: u64) void {
        var act_bytes: usize = 0;
        var pk_bytes: usize = 0;
        _ = mlx.mlx_get_active_memory(&act_bytes);
        _ = mlx.mlx_get_peak_memory(&pk_bytes);
        const wall_ms = @as(f64, @floatFromInt(wall_ns)) / 1e6;
        const sum_ns = prof.sumNs();
        const sum_ms = @as(f64, @floatFromInt(sum_ns)) / 1e6;
        const denom: f64 = if (sum_ns > 0) @as(f64, @floatFromInt(sum_ns)) else 1.0;
        const pct = struct {
            fn f(ns: u64, d: f64) f64 {
                return 100.0 * @as(f64, @floatFromInt(ns)) / d;
            }
        }.f;
        const ms = struct {
            fn f(ns: u64) f64 {
                return @as(f64, @floatFromInt(ns)) / 1e6;
            }
        }.f;
        const rf_tot = prof.moe_rf_tile_ns + prof.moe_rf_gather_ns + prof.moe_rf_gu_ns + prof.moe_rf_b64_ns + prof.moe_rf_dn_ns;
        const nv_tot = prof.moe_nvfp4_gu_ns + prof.moe_nvfp4_dn_ns;
        const few_tot = prof.moe_few_ups_ns + prof.moe_few_downs_ns + prof.moe_few_tail_ns;
        log.info(
            "[HINT8_PROF] slots={d} rows={d} off={d} mode={s} wall={d:.2}ms sum={d:.2}ms act={d:.2}GB peak={d:.2}GB (visits={d} slide={d} global={d} rf={d} nvfp4={d} conv={d})\n",
            .{
                slots,
                rows,
                offset,
                @tagName(mode),
                wall_ms,
                sum_ms,
                @as(f64, @floatFromInt(act_bytes)) / 1e9,
                @as(f64, @floatFromInt(pk_bytes)) / 1e9,
                prof.visits,
                prof.slide_visits,
                prof.global_visits,
                prof.rf_visits,
                prof.nvfp4_visits,
                prof.conv_layers,
            },
        );
        log.info(
            "  pre={d:.2}ms({d:.1}%) prep={d:.2}ms({d:.1}%) att_s={d:.2}ms({d:.1}% app={d:.2}) att_g={d:.2}ms({d:.1}% app={d:.2}) o={d:.2}ms({d:.1}%) mid={d:.2}ms({d:.1}%)\n" ++
                "  route={d:.2}ms({d:.1}%) conv={d:.2}ms({d:.1}%) sum={d:.2}ms({d:.1}%) cstate={d:.2}ms({d:.1}%) head={d:.2}ms({d:.1}%)\n",
            .{
                ms(prof.pre_ns),
                pct(prof.pre_ns, denom),
                ms(prof.prep_ns),
                pct(prof.prep_ns, denom),
                ms(prof.attend_slide_ns),
                pct(prof.attend_slide_ns, denom),
                ms(prof.attend_slide_append_ns),
                ms(prof.attend_global_ns),
                pct(prof.attend_global_ns, denom),
                ms(prof.attend_global_append_ns),
                ms(prof.o_proj_ns),
                pct(prof.o_proj_ns, denom),
                ms(prof.mid_post_ns),
                pct(prof.mid_post_ns, denom),
                ms(prof.moe_route_ns),
                pct(prof.moe_route_ns, denom),
                ms(prof.moe_conv_ns),
                pct(prof.moe_conv_ns, denom),
                ms(prof.moe_sum_ns),
                pct(prof.moe_sum_ns, denom),
                ms(prof.conv_state_ns),
                pct(prof.conv_state_ns, denom),
                ms(prof.final_head_ns),
                pct(prof.final_head_ns, denom),
            },
        );
        log.info(
            "  moe_rf={d:.2}ms({d:.1}%) [tile={d:.2} gather={d:.2} gu={d:.2} b64={d:.2} dn={d:.2}]\n" ++
                "  moe_nvfp4={d:.2}ms({d:.1}%) [gu={d:.2} dn={d:.2}] | moe_few={d:.2}ms({d:.1}%) [ups={d:.2} downs={d:.2} tail={d:.2}]\n",
            .{
                ms(rf_tot),
                pct(rf_tot, denom),
                ms(prof.moe_rf_tile_ns),
                ms(prof.moe_rf_gather_ns),
                ms(prof.moe_rf_gu_ns),
                ms(prof.moe_rf_b64_ns),
                ms(prof.moe_rf_dn_ns),
                ms(nv_tot),
                pct(nv_tot, denom),
                ms(prof.moe_nvfp4_gu_ns),
                ms(prof.moe_nvfp4_dn_ns),
                ms(few_tot),
                pct(few_tot, denom),
                ms(prof.moe_few_ups_ns),
                ms(prof.moe_few_downs_ns),
                ms(prof.moe_few_tail_ns),
            },
        );
        log.info(
            "  pre_sub(rank={d}): streams={d:.2} gdown={d:.2} gmm={d:.2} norm={d:.2} qkv={d:.2} ms\n" ++
                "  mid_sub: kern={d:.2} gdown={d:.2} gmm={d:.2} norm={d:.2} router={d:.2} ms\n",
            .{
                prof.gate_rank,
                ms(prof.pre_streams_ns),
                ms(prof.pre_gdown_ns),
                ms(prof.pre_gmm_ns),
                ms(prof.pre_norm_ns),
                ms(prof.pre_qkv_ns),
                ms(prof.mid_kern_ns),
                ms(prof.mid_gdown_ns),
                ms(prof.mid_gmm_ns),
                ms(prof.mid_norm_ns),
                ms(prof.mid_router_ns),
            },
        );
    }

    /// The forward over the embedded rows `h_in`: one sequence's `[1, S, D]`, or batched slots as rows `[1, N, D]`.
    fn sequence(w: *const Weights, shared: *const block.Shared, g: *ops.Graph, h_in: ops.Array, run: run_mod.Run) !run_mod.Out {
        var prof: kernels.ForwardProfile = .{};
        const slot_bucket: usize = if (run.slots >= 1 and run.slots <= 8) @intCast(run.slots) else 0;
        const do_prof = registry.fixedOn(.PROFILE) and kernels.active_prof == null and (run.rows * run.slots >= 256 or prof_decode_prints_by_slots[slot_bucket] < 4);
        const t_fwd0 = if (do_prof) kernels.ForwardProfile.nowNs() else 0;
        if (do_prof) kernels.active_prof = &prof;
        defer if (do_prof) {
            kernels.active_prof = null;
        };
        var split_meta_cache: kernels.SplitMetaCache = .{ .g = g };
        const prev_split_meta = kernels.active_split_meta;
        kernels.active_split_meta = &split_meta_cache;
        defer kernels.active_split_meta = prev_split_meta;
        const cfg = &w.body.cfg;
        var c = run.ctx(g, shared);
        var h = h_in;
        const grouped = run.slots > 1 and run.rows > 1;
        const batched = run.slots > 1 and !grouped;

        // The open depth blocks, stacked `[1, rows, n_blocks, hidden]`.
        var blocks: ?ops.Array = null;
        var n_blocks: c_int = 0;
        // A later pass restarts from the loop's input and reads the pass before through `bank` and `bank_partial`.
        var loop_in: ops.Array = .{};
        var loop_stack: ?ops.Array = null;
        var loop_blocks: c_int = 0;
        var bank: ops.Array = .{};
        var bank_partial: ops.Array = .{};

        const visits = cfg.visits();
        const lc = cfg.loopcd;
        const spec: ?*Spec = if (batched) null else w.spec;
        var taps: [config.max_taps]ops.Array = undefined;
        // LoopCD reference state captured at the end of pass `lc.ref_pass - 1`.
        var ref_h: ops.Array = .{};
        var ref_bank: ops.Array = .{};
        var ref_blocks: ?ops.Array = null;
        // A prompt chunk's eval points hand the graph to the GPU and go on building (a verify, batched slots and a
        // backend other than Metal keep main's synchronous eval points).
        const h8_load = kernels.Load.of(run.mode);
        // The forward's facts every lever's gate reads (`registry.take`): its phase, the rows its visits see (a grouped
        // verify's slots by their rows, batched slots a row each), its slots, and whether it reads a drafter's open
        // window. Inside a round it narrows the round's record (its sampling).
        var fwd = registry.narrow(.{ .rows = @as(u32, @intCast(run.rows)) * @as(u32, @intCast(run.slots)) });
        fwd.phase = if (h8_load == .prompt) .prompt else .step;
        fwd.n_slots = @intCast(run.slots);
        fwd.verify = if (spec) |sp| sp.opens != null else false;
        fwd.ring = cfg.ring > 0;
        const prev_fwd = registry.enter(&fwd);
        defer registry.leave(prev_fwd);
        // The expert scratch's policy is the serving plan's (`load_plan.Scratch`): a step frees the scratch unless it
        // was converted at load or ready, and a chunk-scoped scratch goes at the chunk's end.
        const served_plan: ?*const load_plan.Load = if (load_plan.serving) |*sp| sp else null;
        const sc: load_plan.Scratch = if (served_plan) |sp| sp.scratch else .{};
        if (h8_load != .prompt and !sc.keepsAcrossSteps()) {
            if (experts_i8.freeCoreScratch()) _ = mlx.mlx_clear_cache();
        }
        defer if (sc.freesEachChunk()) {
            if (experts_i8.freeCoreScratch()) _ = mlx.mlx_clear_cache();
        };
        const moe_served = if (served_plan) |sp| sp.moe_served else false;
        const h8_moe_scratch_active = h8_load == .prompt and moe_served and run.rows >= 256 and blk_scratch: {
            for (w.body.layers) |*L| if (L.i8Experts() == null) break :blk_scratch true;
            break :blk_scratch false;
        };
        var eval_run = run;
        eval_run.eval_every = prefillEvalEvery(
            run.eval_every,
            h8_moe_scratch_active,
            if (h8_load == .prompt) registry.fixed(.EVAL_EVERY) else -1,
            if (h8_load == .prompt) registry.knob(.PREFILL_EVAL_1024) else 0,
            @intCast(run.rows),
        );
        const async_lv = registry.take(.PREFILL_ASYNC);
        const prompt_async = if (async_lv) |lv| prefillAsync(lv, eval_run.eval_every, mlx.metalKernelsAvailable()) else false;
        const preconv_mode: load_plan.Preconv = if (h8_load == .prompt) sc.in_forward else .off;
        if (preconv_mode == .upfront) {
            experts_i8.prebuildCoreScratchRange(g.s, cfg, w.body.layers, cfg.core_start, cfg.core_end, run.rows, ops.dtype(h));
        }
        // The row of the prompt's checkpoint inside these rows, and each visit's conv state there, filed after the
        // visits (`Run.prompt_checkpoints`).
        const cut = try cutRow(&run);
        var cuts: [config.max_visits]ops.Array = undefined;
        var cuts_from: usize = 0;
        const verify_early_flush: usize = if (h8_load != .prompt and eval_run.eval_every == 0) verifyEarlyFlush() else 0;
        for (0..visits) |v| {
            const at = cfg.visit(@intCast(v));
            if (cfg.core() > 0 and at.layer == cfg.core_start) {
                if (at.pass == 0) {
                    loop_in = h;
                    loop_stack = blocks;
                    loop_blocks = n_blocks;
                } else {
                    bank = try g.contiguous(try g.sliceAxis(blocks.?, 2, loop_blocks + 1, n_blocks));
                    bank_partial = try layers.passOutput(g, &w.body, h);
                    if (ops.dtype(bank) != ops.dtype(bank_partial)) {
                        bank_partial = try g.astype(bank_partial, ops.dtype(bank));
                    }
                    if (h.ctx != loop_in.ctx) g.drop(h);
                    h = loop_in;
                    blocks = loop_stack;
                    n_blocks = loop_blocks;
                }
            }
            if (spec) |sp| for (sp.visits, 0..) |tap, k| if (tap == v) {
                taps[k] = try g.keep(h);
            };
            const L = &w.body.layers[at.layer];
            var lg = g.scope();
            defer lg.deinit();
            c.g = &lg;
            c.layer = @intCast(v);
            const messaged = at.pass > 0;
            const open: ?*kernels.Open = if (spec) |sp| (if (sp.opens) |o| &o[v] else null) else null;
            const stepped: ?layers.Post = try kernels.visitWithLayer(&c, L, at.layer, &w.body, h, blocks, if (messaged) .{ bank, bank_partial } else null, open, cut);
            // A verify's rows must not reach the caches, nor batched slots the one-sequence chain.
            if (stepped == null and (open != null or batched)) return error.Inkling2KernelVisit;
            const out = stepped orelse try layers.layerForward(L, &w.body, &c, h, blocks, if (messaged) try layers.messagesFor(&lg, L, bank, bank_partial) else null, cut);
            c.g = g;
            if (cut > 0) cuts[v] = try g.keep(out.cut);
            const old = h;
            h = try g.keep(out.h);
            if (out.blocks) |stack| {
                blocks = try g.keep(stack);
                n_blocks += 1;
            }
            if (old.ctx != loop_in.ctx) g.drop(old);
            try run.capture(g, @intCast(v), h);
            if (cfg.core() > 0 and lc.mode != .off and at.layer == cfg.core_end - 1) {
                if (at.pass == lc.ref_pass - 1) {
                    ref_h = try g.keep(h);
                    if (lc.mode == .hidden) {
                        if (n_blocks > loop_blocks + 1) ref_bank = try g.keep(try g.sliceAxis(blocks.?, 2, loop_blocks + 1, n_blocks));
                    } else if (blocks) |bk| {
                        ref_blocks = try g.keep(bk);
                    }
                }
                if (lc.mode == .hidden and lc.omega > 0 and at.pass == cfg.passes - 1) {
                    const old_h = h;
                    h = try loopcdHidden(g, h, ref_h, lc.omega);
                    if (old_h.ctx != loop_in.ctx) g.drop(old_h);
                    if (ref_bank.ctx != null and n_blocks > loop_blocks + 1) {
                        const prefix = try g.sliceAxis(blocks.?, 2, 0, loop_blocks + 1);
                        const cur_bank = try g.sliceAxis(blocks.?, 2, loop_blocks + 1, n_blocks);
                        var guided_bank = try layers.passOutput(g, &w.body, try loopcdExtrapolateF32(g, cur_bank, ref_bank, lc.omega));
                        if (ops.dtype(guided_bank) != ops.dtype(prefix)) {
                            guided_bank = try g.astype(guided_bank, ops.dtype(prefix));
                        }
                        blocks = try g.concat(&.{ prefix, guided_bank }, 2);
                    }
                }
            }
            if (prompt_async) {
                try cadenceAsync(&eval_run, cfg, v, cfg.cacheEntries(), h, g.s);
            } else {
                const n_entries = cfg.cacheEntries();
                const at_cadence = if (eval_run.eval_every > 0)
                    ((v + 1) % eval_run.eval_every == 0 or v + 1 == n_entries)
                else
                    (v + 1 == n_entries);
                if (at_cadence) {
                    if (registry.take(.SLIDE_SUB_CAP)) |sub| {
                        const from_l: usize = if (eval_run.eval_every > 0) (v / eval_run.eval_every) * eval_run.eval_every else 0;
                        try flushSlideKvViews(&eval_run, cfg, from_l, @min(n_entries, v + 1), h, g.s, true);
                        sub.served();
                    } else {
                        try eval_run.cadence(v, n_entries, h);
                    }
                } else {
                    try eval_run.cadence(v, n_entries, h);
                }
            }
            if (verify_early_flush > 0 and v + 1 == verify_early_flush and v + 1 < visits) {
                const cadence_pipelined = eval_run.pipeline_every > 0 and (v + 1) % eval_run.pipeline_every == 0 and v + 1 < cfg.cacheEntries();
                if (!cadence_pipelined) try ops.asyncMany(&.{h});
            }
            if (preconv_mode == .staggered and cfg.core_start > 0 and v < cfg.core_start) {
                const n_core: usize = @intCast(cfg.core_end - cfg.core_start);
                const n_pro: usize = @intCast(cfg.core_start);
                const c0: u32 = cfg.core_start + @as(u32, @intCast((v * n_core) / n_pro));
                const c1: u32 = cfg.core_start + @as(u32, @intCast(((v + 1) * n_core) / n_pro));
                experts_i8.prebuildCoreScratchRange(g.s, cfg, w.body.layers, c0, c1, run.rows, ops.dtype(h));
            } else if (preconv_mode == .cadence and cfg.core_start > 0 and v < cfg.core_start) {
                const step_ev: usize = @max(@as(usize, eval_run.eval_every), 1);
                if ((v + 1) % step_ev == 0 or v + 1 == cfg.core_start) {
                    const prev_end: usize = if (v + 1 > step_ev) v + 1 - step_ev else 0;
                    const n_core: usize = @intCast(cfg.core_end - cfg.core_start);
                    const n_pro: usize = @intCast(cfg.core_start);
                    const c0: u32 = cfg.core_start + @as(u32, @intCast((prev_end * n_core) / n_pro));
                    const c1: u32 = cfg.core_start + @as(u32, @intCast(((v + 1) * n_core) / n_pro));
                    experts_i8.prebuildCoreScratchRange(g.s, cfg, w.body.layers, c0, c1, run.rows, ops.dtype(h));
                }
            }
            if (sc.scope == .all and h8_load == .prompt and !experts_i8.isLoopedCoreLayer(cfg, at.layer) and experts_i8.takesRfScratch(h8_load, run.rows, cfg, L, at.layer, ops.dtype(h))) {
                const cadence_fired = eval_run.eval_every > 0 and ((v + 1) % eval_run.eval_every == 0 or v + 1 == cfg.cacheEntries());
                if (!cadence_fired) try ops.asyncMany(&.{h});
            }
            if (cfg.core() > 0 and at.pass == cfg.passes - 1 and sc.releasesAtLastPass()) {
                experts_i8.releaseCoreScratchLayer(at.layer);
            }
            if (cut > 0 and try evalCuts(&eval_run, v, cfg.cacheEntries(), cuts[cuts_from .. v + 1])) cuts_from = v + 1;
        }
        if (prompt_async) async_lv.?.served();
        const t_head0 = if (do_prof) kernels.ForwardProfile.nowNs() else 0;
        const stepped: ?ops.Array = try kernels.finalStream(g, &w.body, h, blocks, w.final_norm);
        var final = stepped orelse try g.astype(try g.rmsNorm(try layers.finalInput(g, &w.body, h, blocks), w.final_norm, cfg.rms_norm_eps), ops.dtype(h));
        if (spec) |sp| {
            // The newest rows' taps, side by side; a verify's wait for its accept.
            taps[sp.visits.len] = final;
            const from: c_int = if (sp.full != null or grouped) 0 else @max(0, run.rows - sp.keep);
            const end = if (grouped) run.rows * run.slots else run.rows;
            var parts: [config.max_taps]ops.Array = undefined;
            for (taps[0 .. sp.visits.len + 1], parts[0 .. sp.visits.len + 1]) |x, *part| part.* = try g.sliceAxis(x, 1, from, end);
            if (sp.opens != null) {
                if (sp.held.ctx != null) {
                    _ = mlx.mlx_array_free(sp.held);
                    sp.held = .{};
                }
                sp.held = g.escape(try g.concat(parts[0 .. sp.visits.len + 1], 2));
            } else try sp.push(g, run.positions[0] + @as(u64, @intCast(from)), parts[0 .. sp.visits.len + 1]);
        }
        if (batched) final = try g.reshape(final, &.{ run.slots, 1, -1 });
        // A prompt's head over its last row alone (PROMPT_HEAD's gate: one sequence's prompt rows on NAX, with
        // PROMPT_TAIL); else main's `Run.finish`.
        var res = if (registry.take(.PROMPT_HEAD)) |ph| blk: {
            const out = try finishPrompt(&run, g, &c, final, &w.head);
            ph.served();
            break :blk out;
        } else try run.finish(g, &c, final, layers.Head, &w.head);
        if (do_prof) {
            kernels.ForwardProfile.syncEval(&.{ final, res.logits, res.hidden });
            prof.final_head_ns += kernels.ForwardProfile.nowNs() - t_head0;
            const wall_ns = kernels.ForwardProfile.nowNs() - t_fwd0;
            const pos0: u64 = if (run.positions.len > 0) run.positions[0] else 0;
            printForwardProfile(&prof, run.slots, run.rows, pos0, run.mode, wall_ns);
            if (run.rows * run.slots < 256 and prof_decode_prints_by_slots[slot_bucket] < 4) prof_decode_prints_by_slots[slot_bucket] += 1;
        }
        if (cfg.usesRefCoda()) {
            // LoopCD-Logits / Adaptive: advance the reference branch's own coda caches so prefill and decode stay exact.
            var rh = ref_h;
            var rblocks = ref_blocks;
            const coda_n = cfg.coda();
            for (0..coda_n) |ci| {
                const v_ref: usize = visits + ci;
                const layer_idx = cfg.core_end + @as(u32, @intCast(ci));
                var lg = g.scope();
                defer lg.deinit();
                c.g = &lg;
                c.layer = @intCast(v_ref);
                const L = &w.body.layers[layer_idx];
                const open: ?*kernels.Open = if (spec) |sp| (if (sp.opens) |o| &o[v_ref] else null) else null;
                const stepped_ref: ?layers.Post = try kernels.visitWithLayer(&c, L, layer_idx, &w.body, rh, rblocks, null, open, cut);
                if (stepped_ref == null and (open != null or batched)) return error.Inkling2KernelVisit;
                const post = stepped_ref orelse try layers.layerForward(L, &w.body, &c, rh, rblocks, null, cut);
                c.g = g;
                if (cut > 0) cuts[v_ref] = try g.keep(post.cut);
                const old_r = rh;
                rh = try g.keep(post.h);
                if (post.blocks) |stack| rblocks = try g.keep(stack);
                g.drop(old_r);
                try eval_run.cadence(v_ref, cfg.cacheEntries(), rh);
                if (cut > 0 and try evalCuts(&run, v_ref, cfg.cacheEntries(), cuts[cuts_from .. v_ref + 1])) cuts_from = v_ref + 1;
            }
            if (run.logits != .none) {
                const stepped_rf: ?ops.Array = try kernels.finalStream(g, &w.body, rh, rblocks, w.final_norm);
                var ref_final = stepped_rf orelse try g.astype(try g.rmsNorm(try layers.finalInput(g, &w.body, rh, rblocks), w.final_norm, cfg.rms_norm_eps), ops.dtype(rh));
                if (batched) ref_final = try g.reshape(ref_final, &.{ run.slots, 1, -1 });
                const rsh = ops.shape(ref_final);
                const ref_in = if (run.logits == .last_row and rsh[1] > 1)
                    try g.sliceAxis(ref_final, 1, rsh[1] - 1, rsh[1])
                else
                    ref_final;
                const z_ref_3d = try layers.Head.forward(&w.head, &c, ref_in);
                const zsh = ops.shape(z_ref_3d);
                const z_ref = try g.reshape(z_ref_3d, &.{ zsh[0] * zsh[1], zsh[2] });
                res.logits = try loopcdLogits(g, res.logits, z_ref, lc.mode, lc.omega);
            }
        }
        if (cut > 0) try fileCut(&run, cuts[0..cfg.cacheEntries()]);
        return res;
    }
};

/// The row, counted from the forward's first, of the one checkpoint a prompt forward files inside its rows
/// (`Run.prompt_checkpoints`); 0 = none asked.
fn cutRow(r: *const run_mod.Run) !c_int {
    if (r.prompt_checkpoints.len == 0) return 0;
    const first: u64 = r.positions[0];
    const at = r.prompt_checkpoints[0];
    if (r.prompt_checkpoints.len > 1 or r.slots != 1 or at <= first or at >= first + @as(u64, @intCast(r.rows))) return error.Inkling2PromptCheckpoint;
    return @intCast(at - first);
}

/// The cut states since the last eval point, as async evals at the forward's eval points: left lazy, each holds its
/// visit's conv inputs over every row of the forward. True when it evaluated.
fn evalCuts(r: *const run_mod.Run, layer: usize, n: usize, pending: []const ops.Array) !bool {
    if (r.eval_every == 0 or ((layer + 1) % r.eval_every != 0 and layer + 1 != n)) return false;
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (pending) |x| _ = mlx.mlx_vector_array_append_value(vec, x);
    try mlx.check(mlx.mlx_async_eval(vec));
    return true;
}

/// Files the prompt's checkpoint: every cache entry's conv state at the cut (`CacheOps.checkpoint`). A host that serves
/// none gets none.
fn fileCut(r: *const run_mod.Run, states: []const ops.Array) !void {
    const co = r.cache_ops orelse return;
    const file = co.checkpointOp() orelse return;
    var ls: [config.max_visits]abi.LayerState = undefined;
    for (states, ls[0..states.len], 0..) |x, *l, i| l.* = .{ .layer = @intCast(i), .conv = .{ .ctx = x.ctx } };
    const v = file(r.caches[0], r.prompt_checkpoints[0], .of(ls[0..states.len]));
    if (!v.isOk()) return error.Inkling2CheckpointRefused;
}

/// `Run.finish` for a prompt: the last row's logits from a head call over that row alone, and for `.all_rows` the rows
/// before it from a call of their own, so a `.last_row` ask is the last row of an `.all_rows` one and a prompt's last
/// chunk never runs the head over all its rows.
fn finishPrompt(r: *const run_mod.Run, g: *ops.Graph, c: *block.Ctx, final: ops.Array, head: *const layers.Head.Weights) !run_mod.Out {
    var out: run_mod.Out = .{};
    if (r.want_hidden) out.hidden = final;
    if (r.logits == .none) return out;
    const s = ops.shape(final)[1];
    const last_3d = try layers.Head.forward(head, c, try g.sliceAxis(final, 1, s - 1, s));
    const vocab = ops.shape(last_3d)[2];
    const last = try g.reshape(last_3d, &.{ 1, vocab });
    out.logits = switch (r.logits) {
        .last_row => last,
        .all_rows => try g.concat(&.{ try g.reshape(try layers.Head.forward(head, c, try g.sliceAxis(final, 1, 0, s - 1)), &.{ s - 1, vocab }), last }, 0),
        .none => unreachable,
    };
    return out;
}

/// `strong + omega * (strong - weak)` in f32.
fn loopcdExtrapolateF32(g: *ops.Graph, strong: ops.Array, weak: ops.Array, omega: f32) !ops.Array {
    const s = try g.astype(strong, .float32);
    const wk = try g.astype(weak, .float32);
    return g.add(s, try g.mulScalar(try g.sub(s, wk), omega));
}

/// LoopCD-Hidden (Eq. 2): extrapolates in f32 and casts back to `strong`'s dtype.
fn loopcdHidden(g: *ops.Graph, strong: ops.Array, weak: ops.Array, omega: f32) !ops.Array {
    return g.astype(try loopcdExtrapolateF32(g, strong, weak, omega), ops.dtype(strong));
}

/// LoopCD-Logits (Eq. 3) with fixed strength or adaptive top-2 probability margin gating (Eq. 4):
///   fixed:    z' = z_R + omega * (z_R - z_b)
///   adaptive: p_R = softmax(z_R), omega = omega_max * (1 - (p_(1) - p_(2))), z' = z_R + omega * (z_R - z_b)
pub fn loopcdLogits(g: *ops.Graph, z_strong: ops.Array, z_weak: ops.Array, mode: config.LoopCd.Mode, omega: f32) !ops.Array {
    const zs = try g.astype(z_strong, .float32);
    if (omega == 0) return zs;
    const zw = try g.astype(z_weak, .float32);
    const diff = try g.sub(zs, zw);
    const w_eff = switch (mode) {
        .logits => try g.scalar(omega, .float32),
        .adaptive => blk: {
            if (ops.shape(zs)[1] < 2) return zs;
            const probs = try g.softmax(zs, -1, true);
            const top2 = try g.call(mlx.mlx_topk_axis, .{ probs, @as(c_int, 2), @as(c_int, -1) });
            const t0 = try g.sliceAxis(top2, 1, 0, 1);
            const t1 = try g.sliceAxis(top2, 1, 1, 2);
            // topk returns the 2 largest probabilities in unspecified order; |t0 - t1| = p_(1) - p_(2).
            const margin = try g.abs(try g.sub(t0, t1));
            const unc = try g.maximum(try g.sub(try g.scalar(1.0, .float32), margin), try g.scalar(0.0, .float32));
            break :blk try g.mulScalar(unc, omega);
        },
        else => return zs,
    };
    return g.add(zs, try g.mul(w_eff, diff));
}

pub const table = abi.ModelTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &bill,
    .load = &load,
    .unload = &unload,
    .forward = &forward,
    .cache = &.{ .layout = config.layout },
    .weights = &.{ .resident_bytes = &residentBytes },
    .media = &.{ .tower = &media.tower, .prepare = &media.prepare },
    .spec = &.{ .native_drafter = &.{ .step = &draftStep, .verify = &draftVerify, .finish = &draftFinish, .active = &draftActive, .verify_group = &draftVerifyGroup, .finish_group = &draftFinishGroup, .group_width = &draftGroupWidth, .step_group = &draftStepGroup } },
    .ready = &loadReady,
};

/// The load is ready: the pipeline record closes, so no launch from here on does work for it. Under the plan's
/// PRECONV=ready (`Scratch.at_ready`), the core (and under scope `all` every) layer's RF scratch is materialized here,
/// after `load()` has returned and the host has released `ctx.weights`.
fn loadReady(mp: *anyopaque) callconv(.c) void {
    kernels.pipes.ready();
    const m: *Loaded = @ptrCast(@alignCast(mp));
    const c = &m.base.weights.body.cfg;
    if (m.plan.scratch.at_ready) {
        _ = mlx.mlx_clear_cache();
        const all_noncore = m.plan.scratch.convertsAll();
        const from_l: u32 = if (all_noncore) 0 else c.core_start;
        const to_l: u32 = if (all_noncore) @intCast(m.layers.len) else c.core_end;
        experts_i8.prebuildCoreScratchRangeSync(m.base.s, c, m.layers, from_l, to_l, 4096, .bfloat16);
        _ = mlx.mlx_clear_cache();
        log.info("[inkling2_hint8] preconv=ready materialized scratch layers {d}..{d}\n", .{ from_l, to_l });
    }
}

/// A refusal when a forward carries more distinct stop ids than a round's accept holds (`kernels.max_stop_ids`): the
/// host then steps it plainly and checks every stop id itself, so none is dropped.
fn stopsFit(fs: []const abi.Forward) ?abi.Verdict {
    for (fs) |*f| {
        const ids = stopIds(f);
        var distinct: usize = 0;
        for (ids, 0..) |sid, i| {
            if (std.mem.indexOfScalar(u32, ids[0..i], sid) == null) distinct += 1;
        }
        if (distinct > kernels.max_stop_ids) return abi.Verdict.refuse(.unsupported, "more stop ids than a round's accept holds");
    }
    return null;
}

fn draftStep(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    sequenceEventsAll(m, solo(f));
    if (stopsFit(solo(f))) |v| return v;
    round(m, f, out) catch |e| return .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
    return .ok;
}

fn draftStepGroup(mp: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    if (n == 0 or n > max_open) return .{ .code = .failed, .why = abi.Str.of("Inkling2TooManyOpen") };
    sequenceEventsAll(m, fs[0..n]);
    if (stopsFit(fs[0..n])) |v| return v;
    return stepGroup(m, fs[0..n], outs[0..n]) catch |e| .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
}

fn draftVerify(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    sequenceEventsAll(m, solo(f));
    if (stopsFit(solo(f))) |v| return v;
    verifyGroup(m, solo(f), @as([*]abi.ForwardOut, @ptrCast(out))[0..1]) catch |e| return .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
    return .ok;
}

fn draftVerifyGroup(mp: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    if (n == 0 or n > max_open) return .{ .code = .failed, .why = abi.Str.of("Inkling2TooManyOpen") };
    sequenceEventsAll(m, fs[0..n]);
    if (stopsFit(fs[0..n])) |v| return v;
    verifyGroup(m, fs[0..n], outs[0..n]) catch |e| return .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
    return .ok;
}

/// Slots whose rounds pay as one verify. The DFlash2 draft's: `max_open` on the tensor unit (it reads a block's keys for
/// four slots a launch), else 8. The bundled head's: 8 on the tensor unit (batched draft + BM=8 grouped MoE), else 2.
pub fn groupWidth(dflash2_draft: bool, nax: bool) u32 {
    if (!dflash2_draft) return if (nax) 8 else 2;
    return if (nax) max_open else 8;
}

fn draftGroupWidth(mp: *anyopaque) callconv(.c) u32 {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    return groupWidth(m.drafter2 != null, device.naxAvailable());
}

fn draftActive(mp: *anyopaque) callconv(.c) bool {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    return m.blockWidth() > 0;
}

fn draftFinish(mp: *anyopaque, accepted: u32, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    finishGroup(m, null, &.{accepted}, @as([*]abi.ForwardOut, @ptrCast(out))[0..1]) catch |e| return .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
    return .ok;
}

fn draftFinishGroup(mp: *anyopaque, slots: [*]const u32, accepted: [*]const u32, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    if (n == 0 or n > max_open) return .{ .code = .failed, .why = abi.Str.of("Inkling2TooManyOpen") };
    finishGroup(m, slots[0..n], accepted[0..n], outs[0..n]) catch |e| return .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
    return .ok;
}

/// The trunk's pick per row of `logits` `[rows, vocab]` under the sampler's suppress mask `[vocab]` bool: `[rows]`.
fn picks(g: *ops.Graph, logits: ops.Array, suppress: abi.Array) !ops.Array {
    const masked = if (suppress.ctx == null) logits else try g.where(.{ .ctx = suppress.ctx }, try g.scalar(-std.math.inf(f32), .float32), logits);
    return g.astype(try g.argmax(masked, -1, false), .int32);
}

/// One slot's share of an open verify (or of its plain step): the drafter proposed after the committed token `t1`.
const Lane = struct {
    slot: u32 = 0,
    position: u32 = 0,
    cache: ?abi.Handle = null,
    drafts: u32 = 0,
    /// `t1`, then the drafts.
    ids: [abi.max_round_tokens]u32 = undefined,
    /// The law sampled drafts were drawn from `[drafts, vocab]` f32 (`Forward.draft_temperature`); unset for point masses.
    law: ops.Array = .{},
    /// The drafter's confidence in each argmax draft it verifies (none for a copy or a drawn draft).
    sure: [abi.max_round_tokens]f32 = undefined,
    sure_n: u32 = 0,
    /// A sampled or async-greedy block's ids/confidence still on the GPU behind verify's graph.
    pending: ops.Array = .{},
    pending_conf: ops.Array = .{},
    /// `t1`'s ids `[1]`, the drafts proposed after it, and what the lane asked of the drafter (`draftWanted`).
    first: ops.Array = .{},
    proposed: ops.Array = .{},
    want: ?Want = null,
};

fn printZ(buf: []u8, comptime fmt: []const u8, args: anytype) ![:0]u8 {
    const n = (try std.fmt.bufPrint(buf[0 .. buf.len - 1], fmt, args)).len;
    buf[n] = 0;
    return buf[0..n :0];
}

/// A lane's call on the drafter: `t1`'s normed embedding, the drafts it may make, the law to draw them from.
const Want = struct { anchor: ops.Array, cap: u32, law: ?draft.Drafter.Law, round_ms: []const f32, stops: []const u32 };

/// A round's open verify (or its plain step) of one slot or several: the trunk read each slot's `t1` and the drafts the
/// drafter was sure of as ONE forward that appends nothing, `rows` rows a slot (the shorter blocks padded), its graph
/// keeping what a commit reads (each visit's rows in `opens`, the taps in `held`). One slot with no context, or no draft
/// worth a row, took a plain step that appended `t1` already.
const Opened = struct {
    g: *ops.Graph,
    fo: abi.ForwardOut = .{},
    opens: []kernels.Open = &.{},
    cache_ops: ?*const abi.CacheOps = null,
    lanes: [max_open]Lane = undefined,
    n: usize = 0,
    rows: u32 = 1,
    held: ops.Array = .{},

    fn deinit(o: *Opened) void {
        for ([_]abi.Array{ o.fo.logits, o.fo.hidden, .{ .ctx = o.held.ctx } }) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(.{ .ctx = x.ctx });
        };
        gpa.free(o.opens);
        o.g.deinit();
        gpa.destroy(o.g);
    }

    fn plain(o: *const Opened) bool {
        return o.opens.len == 0;
    }
};

/// A round's forward goes to the GPU every this many visits while the rest of its graph is built.
pub fn verifyEvalEvery() u32 {
    return @intCast(registry.fixed(.VERIFY_EVAL_EVERY));
}

pub fn verifyEarlyFlush() u32 {
    return @intCast(registry.fixed(.VERIFY_EARLY_FLUSH));
}

/// A round's record (`registry.Fwd`): a step over `slots` lanes' verify rows, sampled when any lane samples. The
/// round's levers (TREE, the flushes, the pre-draft, the async greedy draft, the raw-head accept) read it; the trunk's
/// forward inside the round narrows it.
fn roundRecord(slots: usize, sampled: bool) registry.Fwd {
    var f = registry.narrow(.{});
    f.phase = .step;
    f.n_slots = @intCast(slots);
    f.sampled = sampled;
    f.verify = true;
    return f;
}

/// Whether any of `fs` draws its drafts (`Forward.draft_temperature`).
fn anySampled(fs: []const abi.Forward) bool {
    for (fs) |*f| if (f.size >= @offsetOf(abi.Forward, "draft_seed") + @sizeOf(u64) and f.draft_temperature > 0) return true;
    return false;
}

pub fn clampTreeMaxChildren(parsed: ?c_int, w_rows: u32) c_int {
    const req = parsed orelse return 4;
    const lim: c_int = @intCast(@min(@max(w_rows, 1), 8));
    return std.math.clamp(req, 1, lim);
}

fn treeMaxChildren(w_rows: u32) c_int {
    const req = registry.fixed(.TREE_MAX_CHILDREN);
    return clampTreeMaxChildren(if (req < 0) null else req, w_rows);
}

fn stopsHash(stop_list: []const u32) u64 {
    var h: u64 = 0x9E3779B97F4A7C15 ^ @as(u64, stop_list.len);
    for (stop_list) |s_id| {
        h ^= @as(u64, s_id) +% 0x9E3779B97F4A7C15 +% (h << 6) +% (h >> 2);
    }
    return h;
}

fn copyHash(copy_ids: []const u32) u64 {
    if (copy_ids.len == 0) return 0;
    var h: u64 = 0xcbf29ce484222325 ^ @as(u64, copy_ids.len);
    for (copy_ids) |tok| {
        h ^= @as(u64, tok);
        h *%= 0x100000001b3;
    }
    return if (h == 0) 1 else h;
}

fn stopIds(f: *const abi.Forward) []const u32 {
    return if (f.size >= @offsetOf(abi.Forward, "stop_ids") + @sizeOf(abi.Span(u32))) f.stop_ids.slice() else &.{};
}

/// `lane`'s first row and the drafts the engine gave it (a copy of its context); a lane the drafter should draft for is
/// left asking (`Lane.want`, answered by `draftWanted`).
fn draftLane(m: *Loaded, o: *Opened, lane: *Lane, f: *const abi.Forward) !void {
    const w = &m.base.weights;
    const cfg = &w.body.cfg;
    const g = o.g;
    const t1 = f.tokens.slice()[0];
    const position = lane.position;
    lane.ids[0] = t1;
    const sp = w.spec;
    if (sp) |x| x.select(lane.slot);
    const context: c_int = if (sp) |x| x.rows(position) else 0;
    const cap: u32 = if (m.blockWidth() > 0) @min(f.accept_cap, m.blockWidth() - 1) else 0;
    lane.first = try g.fromSlice(i32, &.{@intCast(t1)}, &.{1});
    const given: []const u32 = if (f.size >= @offsetOf(abi.Forward, "draft_ids") + @sizeOf(abi.Span(u32))) f.draft_ids.slice() else &.{};
    // A sampled round's width is the engine's (`accept_cap`), chosen before any draft is drawn: the drafter makes
    // only that many.
    const law: ?draft.Drafter.Law = if (f.size >= @offsetOf(abi.Forward, "draft_seed") + @sizeOf(u64) and f.draft_temperature > 0)
        .{ .temperature = f.draft_temperature, .seed = f.draft_seed, .steps = cap }
    else
        null;
    const round_ms: []const f32 = if (f.size >= @offsetOf(abi.Forward, "round_ms") + @sizeOf(abi.Span(f32))) f.round_ms.slice() else &.{};
    const stops = stopIds(f);
    if (given.len > 0) {
        // The engine's drafts (a copy of the context): verified as given, up to a stop id, which ends the turn.
        var ids: [abi.max_round_tokens]i32 = undefined;
        for (given[0..@min(given.len, f.accept_cap, abi.max_round_tokens - 1)]) |id| {
            if (std.mem.indexOfScalar(u32, stops, id) != null) break;
            ids[lane.drafts] = @intCast(id);
            lane.ids[1 + lane.drafts] = id;
            lane.drafts += 1;
        }
        if (lane.drafts > 0) lane.proposed = try g.fromSlice(i32, ids[0..lane.drafts], &.{@intCast(lane.drafts)});
    } else if (cap > 0 and context > 0) {
        const pos = [_]u32{position};
        const r: run_mod.Run = .{ .mode = .verify, .rows = 1, .positions = &pos, .caches = f.caches.slice(), .cache_ops = f.cache_ops };
        var c = r.ctx(g, &m.base.shared);
        const anchor = try g.rmsNorm(try b.embed.TableEmbed.forward(&w.embed, &c, try g.reshape(lane.first, &.{ 1, 1 })), w.embed_norm, cfg.rms_norm_eps);
        lane.want = .{ .anchor = anchor, .cap = cap, .law = law, .round_ms = round_ms, .stops = stops };
    }
}

/// Answers every lane's call on the drafter: multi-lane calls batch through `dflash2.draftBatch` or `draft.draftBatch`,
/// sharing layer projections, `lm_head` and the Markov fold read across lanes.
fn draftWanted(m: *Loaded, o: *Opened) !void {
    const w = &m.base.weights;
    const sp = w.spec.?;
    const g = o.g;
    var asking: [max_open]*Lane = undefined;
    var n: usize = 0;
    for (o.lanes[0..o.n]) |*lane| if (lane.want != null) {
        asking[n] = lane;
        n += 1;
    };
    if (n == 0) return;
    if (m.drafter2) |d2| {
        var batched = n > 1;
        for (asking[0..n]) |lane| batched = batched and lane.want.?.law != null;
        if (batched) {
            var contexts: [max_open]draft.ContextKv = undefined;
            var ctx_copied: usize = 0;
            defer for (0..ctx_copied) |k| {
                sp.select(asking[k].slot);
                sp.context = contexts[k];
            };
            var lanes: [max_open]dflash2.Drafter.DraftLane = undefined;
            var temperatures: [max_open]f32 = undefined;
            for (asking[0..n], 0..) |lane, k| {
                sp.select(lane.slot);
                const want = lane.want.?;
                contexts[k] = sp.context;
                ctx_copied += 1;
                lanes[k] = .{ .t1 = lane.first, .anchor = want.anchor, .taps = try sp.ringView(g), .position = @intCast(lane.position), .cache = &contexts[k], .steps = want.cap };
                temperatures[k] = want.law.?.temperature;
            }
            var blocks: [max_open]draft.Drafter.Block = undefined;
            try d2.draftBatch(g, lanes[0..n], .{ .temperatures = temperatures[0..n], .seed = asking[0].want.?.law.?.seed }, &w.head.weight, w.head.vocab, &blocks);
            for (asking[0..n], 0..) |lane, k| {
                sp.select(lane.slot);
                sp.context = contexts[k];
            }
            ctx_copied = 0;
            for (asking[0..n], blocks[0..n]) |lane, drafted| {
                sp.select(lane.slot);
                lane.proposed = try adoptDrafted(g, sp, lane, drafted);
            }
            return;
        }
    } else if (m.drafter) |d1| if (n > 1) {
        var all_sampled = true;
        var all_greedy = true;
        for (asking[0..n]) |lane| {
            all_sampled = all_sampled and lane.want.?.law != null;
            all_greedy = all_greedy and lane.want.?.law == null;
        }
        if (all_sampled or all_greedy) {
            var contexts: [max_open]draft.ContextKv = undefined;
            var ctx_copied: usize = 0;
            defer for (0..ctx_copied) |k| {
                sp.select(asking[k].slot);
                sp.context = contexts[k];
            };
            var lanes: [max_open]draft.Drafter.DraftLane = undefined;
            var temperatures: [max_open]f32 = undefined;
            for (asking[0..n], 0..) |lane, k| {
                sp.select(lane.slot);
                const want = lane.want.?;
                contexts[k] = sp.context;
                ctx_copied += 1;
                lanes[k] = .{ .t1 = lane.first, .anchor = want.anchor, .taps = try sp.ringView(g), .position = @intCast(lane.position), .cache = &contexts[k], .steps = want.cap };
                if (all_sampled) temperatures[k] = want.law.?.temperature;
            }
            if (all_sampled) {
                var blocks: [max_open]draft.Drafter.Block = undefined;
                try d1.draftBatch(g, lanes[0..n], &w.head.weight.linear, w.head.vocab, w.head.softcap, .{ .temperatures = temperatures[0..n], .seed = asking[0].want.?.law.?.seed }, &blocks);
                for (asking[0..n], 0..) |lane, k| {
                    sp.select(lane.slot);
                    sp.context = contexts[k];
                }
                ctx_copied = 0;
                for (asking[0..n], blocks[0..n]) |lane, drafted| {
                    sp.select(lane.slot);
                    lane.proposed = try adoptDrafted(g, sp, lane, drafted);
                }
            } else {
                const packed_b = try d1.draftBatchPacked(g, lanes[0..n], &w.head.weight.linear, w.head.vocab, w.head.softcap, null);
                for (asking[0..n], 0..) |lane, k| {
                    sp.select(lane.slot);
                    sp.context = contexts[k];
                }
                ctx_copied = 0;
                try ops.evalMany(&.{ packed_b.tokens, packed_b.confidence });
                const cols: usize = @intCast(ops.shape(packed_b.tokens)[1]);
                const all_toks = mlx.mlx_array_data_int32(packed_b.tokens) orelse return error.Inkling2DraftRound;
                const all_sure = mlx.mlx_array_data_float32(packed_b.confidence) orelse return error.Inkling2DraftRound;
                for (asking[0..n], 0..) |lane, k| {
                    sp.select(lane.slot);
                    const want = lane.want.?;
                    const row_toks = all_toks[k * cols ..][0..cols];
                    const row_sure = all_sure[k * cols ..][0..cols];
                    const cap = @min(want.cap, @as(u32, @intCast(cols)));
                    lane.drafts = draftsToVerify(row_sure[0..cap], row_toks[0..cap], want.stops, &sp.calib, want.round_ms);
                    for (0..lane.drafts) |j| lane.ids[1 + j] = @intCast(row_toks[j]);
                    lane.sure_n = lane.drafts;
                    @memcpy(lane.sure[0..lane.drafts], row_sure[0..lane.drafts]);
                    lane.proposed = if (lane.drafts > 0) try g.fromSlice(i32, row_toks[0..lane.drafts], &.{@intCast(lane.drafts)}) else .{};
                }
            }
            return;
        }
    };
    for (asking[0..n]) |lane| {
        sp.select(lane.slot);
        const want = lane.want.?;
        const view = try sp.ringView(g);
        const drafted = if (m.drafter2) |d2|
            try d2.draft(g, lane.first, want.anchor, view, @intCast(lane.position), &w.head.weight, w.head.vocab, &sp.context, want.law)
        else
            try m.drafter.?.draft(g, lane.first, want.anchor, view, @intCast(lane.position), &w.head.weight.linear, w.head.vocab, w.head.softcap, &sp.context, want.law);
        lane.proposed = try adoptDrafted(g, sp, lane, drafted);
    }
}

/// Counts leading draft tokens before any stop id (matching synchronous `draftsToVerify` stop clipping).
pub fn greedyStopPrefixLen(tokens: []const i32, stops: []const u32) u32 {
    var n: u32 = 0;
    while (n < tokens.len) : (n += 1) {
        const tok = tokens[n];
        if (tok >= 0 and std.mem.indexOfScalar(u32, stops, @intCast(tok)) != null) break;
    }
    return n;
}

/// The ids `lane` verifies after `t1` from the block the drafter made. A sampled block (`law`) starts on the GPU while the
/// verify's graph is built behind it, its ids read by `settleDraft`; when `ASYNC_GREEDY_DRAFT=1`, a greedy block also
/// overlaps GPU drafting with verify graph build (`openGroup`) and is settled in `round` alongside the verify logits.
fn adoptDrafted(g: *ops.Graph, sp: *Spec, lane: *Lane, drafted: draft.Drafter.Block) !ops.Array {
    const want = lane.want.?;
    if (want.law != null) {
        const started = [_]ops.Array{ drafted.tokens, drafted.probs };
        const vec = mlx.mlx_vector_array_new_data(&started, started.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_async_eval(vec));
        lane.drafts = want.cap;
        lane.pending = drafted.tokens;
        lane.law = drafted.probs;
        return drafted.tokens;
    }
    // A lane asks the drafter only with drafts to make (`draftLane`: `want.cap` > 0).
    if (registry.take(.ASYNC_GREEDY_DRAFT)) |ag| {
        const started = [_]ops.Array{ drafted.tokens, drafted.confidence };
        const vec = mlx.mlx_vector_array_new_data(&started, started.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_async_eval(vec));
        lane.drafts = want.cap;
        lane.pending = drafted.tokens;
        lane.pending_conf = drafted.confidence;
        const tok_len = ops.shape(drafted.tokens)[0];
        ag.served();
        return if (tok_len == @as(c_int, @intCast(want.cap)))
            drafted.tokens
        else
            try g.sliceAxis(drafted.tokens, 0, 0, @intCast(want.cap));
    }
    try ops.evalMany(&.{ drafted.tokens, drafted.confidence });
    const sure = mlx.mlx_array_data_float32(drafted.confidence) orelse return error.Inkling2DraftRound;
    const tokens = mlx.mlx_array_data_int32(drafted.tokens) orelse return error.Inkling2DraftRound;
    lane.drafts = draftsToVerify(sure[0..want.cap], tokens[0..want.cap], want.stops, &sp.calib, want.round_ms);
    for (0..lane.drafts) |k| lane.ids[1 + k] = @intCast(tokens[k]);
    lane.sure_n = lane.drafts;
    @memcpy(lane.sure[0..lane.drafts], sure[0..lane.drafts]);
    return g.sliceAxis(drafted.tokens, 0, 0, @intCast(lane.drafts));
}

/// Drafts after each of `fs`' tokens (a slot each) and reads their blocks as one forward (or steps plainly): `fo.logits`
/// are the rows', `rows` a slot.
fn openGroup(m: *Loaded, fs: []const abi.Forward) !*Opened {
    kernels.setHost(m.host);
    const w = &m.base.weights;
    const cfg = &w.body.cfg;
    const g = try gpa.create(ops.Graph);
    g.* = ops.Graph.init(gpa, m.base.s);
    const o = try gpa.create(Opened);
    o.* = .{ .g = g, .cache_ops = fs[0].cache_ops };
    errdefer {
        o.deinit();
        gpa.destroy(o);
    }
    var ids: [max_open]ops.Array = undefined;
    var slot_ids: [max_open]u32 = undefined;
    var positions: [max_open]u32 = undefined;
    var handles: [max_open]abi.Handle = undefined;
    for (fs, 0..) |*f, i| {
        const lane = &o.lanes[i];
        lane.* = .{ .slot = f.slots.slice()[0], .position = f.positions.slice()[0], .cache = f.caches.slice()[0] };
        slot_ids[i] = lane.slot;
        positions[i] = lane.position;
        handles[i] = lane.cache.?;
        o.n = i + 1;
        try draftLane(m, o, lane, f);
    }
    try draftWanted(m, o);
    if (roundProfMode() > 0) g_rp_last_draft_end_ns = kernels.ForwardProfile.nowNs();
    for (o.lanes[0..o.n], ids[0..o.n]) |*lane, *x| x.* = if (lane.drafts == 0) lane.first else try g.concat(&.{ lane.first, lane.proposed }, 0);
    if (o.n == 1 and o.lanes[0].drafts == 0) {
        const f = &fs[0];
        m.split.follow(true);
        const v = run_mod.tableForward(Model, &m.base, &.{ .mode = .decode, .logits = .last_row, .rows = 1, .tokens = f.tokens, .slots = f.slots, .positions = f.positions, .caches = f.caches, .cache_ops = f.cache_ops, .pipeline_every = verifyEvalEvery() }, &o.fo);
        try roundForwardOk(v, "the zero-draft row");
        return o;
    }
    var rows: u32 = 2;
    for (o.lanes[0..o.n]) |lane| rows = @max(rows, 1 + lane.drafts);
    o.rows = rows;
    var parts: [2 * max_open]ops.Array = undefined;
    var k: usize = 0;
    for (o.lanes[0..o.n], ids[0..o.n]) |lane, lane_ids| {
        parts[k] = lane_ids;
        k += 1;
        if (rows > 1 + lane.drafts) {
            parts[k] = try g.zeros(&.{@intCast(rows - 1 - lane.drafts)}, .int32);
            k += 1;
        }
    }
    const sp = w.spec.?;
    o.opens = try gpa.alloc(kernels.Open, cfg.cacheEntries());
    @memset(o.opens, .{ .g = g });
    sp.opens = o.opens;
    defer sp.opens = null;
    const all_ids = try g.concat(parts[0..k], 0);
    m.split.follow(false);
    const v = run_mod.tableForward(Model, &m.base, &.{
        .mode = if (o.n == 1) .verify else .batched_rows,
        .logits = .all_rows,
        .rows = @intCast(rows),
        .tokens = .{},
        .ids = .{ .ctx = all_ids.ctx },
        .slots = .of(slot_ids[0..o.n]),
        .positions = .of(positions[0..o.n]),
        .caches = .of(handles[0..o.n]),
        .cache_ops = o.cache_ops,
        .pipeline_every = verifyEvalEvery(),
    }, &o.fo);
    try roundForwardOk(v, "the verify");
    // Other slots' rounds may open before this one's accept: its taps stay with it.
    o.held = sp.held;
    sp.held = .{};
    return o;
}

/// A round's forward verdict as the round's error: the forward's own error name (its `why`) goes to the log first, since
/// the round reports every forward failure as `Inkling2DraftRound`.
fn roundForwardOk(v: abi.Verdict, comptime what: []const u8) error{Inkling2DraftRound}!void {
    if (v.isOk()) return;
    log.err("[inkling2_hint8] draft round: " ++ what ++ " forward failed: {s}\n", .{v.why.slice()});
    return error.Inkling2DraftRound;
}

/// The drafts a round verifies. An argmax block stops before a stop id (`Forward.stop_ids`), which ends the turn, and
/// keeps the count that buys the most expected tokens per ms of the round (`round_ms` by the drafts verified,
/// `Forward.round_ms`; empty = every draft), each draft's acceptance read off the drafter's confidence in it. A drawn
/// block (`calib` null) is as wide as it was asked and ends on its stop id, which the engine tests and never commits:
/// a cut on what was drawn skews the output, and the turn ended less often than the trunk ends it.
fn draftsToVerify(sure: []const f32, tokens: []const i32, stops: []const u32, calib: ?*const rounds.Calibration, round_ms: []const f32) u32 {
    var n: u32 = 0;
    while (n < sure.len and n < rounds.MAX_DRAFTS and std.mem.indexOfScalar(u32, stops, @intCast(tokens[n])) == null) n += 1;
    const cal = calib orelse return @intCast(@min(n + 1, sure.len, rounds.MAX_DRAFTS));
    if (round_ms.len < n + 1) return n;
    var p: [rounds.MAX_DRAFTS]f32 = undefined;
    for (sure[0..n], p[0..n]) |c, *o| o.* = cal.probability(c);
    var costs: rounds.Costs = @splat(std.math.inf(f32));
    @memcpy(costs[1 .. n + 2], round_ms[0 .. n + 1]);
    return rounds.chooseRows(p[0..n], &costs).rows - 1;
}

/// Keeps each lane's `t1` and its first `accepted` drafts: their keys, values and conv windows committed, as the serial
/// steps would have left them, and their taps on the ring.
fn commitLanes(m: *Loaded, o: *Opened, accepted: []const u32) !void {
    if (o.plain()) return;
    const sp = m.base.weights.spec.?;
    var paths: [max_open][]const u32 = undefined;
    var slots: [max_open]u32 = undefined;
    var positions: [max_open]u32 = undefined;
    var handles: [max_open]abi.Handle = undefined;
    for (o.lanes[0..o.n], accepted, 0..) |*lane, a, i| {
        if (a > lane.drafts) return error.Inkling2DraftRound;
        sp.select(lane.slot);
        for (lane.sure[0..@min(lane.sure_n, a + 1)], 0..) |c, k| sp.calib.observe(c, k < a);
        paths[i] = chain[0 .. 1 + a];
        slots[i] = lane.slot;
        positions[i] = lane.position;
        handles[i] = lane.cache orelse return error.Inkling2DraftRound;
    }
    try keepPaths(m, o.g, o.opens, o.held, o.rows, slots[0..o.n], positions[0..o.n], handles[0..o.n], o.cache_ops, paths[0..o.n]);
}

/// A chain's rows, the path a block's accepted prefix takes.
const chain: [abi.max_round_tokens]u32 = std.simd.iota(u32, abi.max_round_tokens);

/// Keeps each lane's accepted path (`paths[i]`, rows of lane i's `rows` in the verify): one commit of every lane's
/// keys, values and conv states, each lane's taps along its path on its ring, and the rings evaluated together
/// (or collected into `out_eval` / `out_views` for a combined async flush).
fn pushRingsCollect(
    m: *Loaded,
    g: *ops.Graph,
    held: ops.Array,
    rows: usize,
    slots: []const u32,
    positions: []const u32,
    paths: []const []const u32,
    out_eval: ?*std.ArrayList(Array),
) !void {
    const sp = m.base.weights.spec.?;
    const n = paths.len;
    var idx: [max_open * abi.max_round_tokens]i32 = undefined;
    var total: usize = 0;
    var chains = true;
    for (paths, 0..) |path, i| for (path, 0..) |r, k| {
        if (total >= idx.len) return error.Inkling2DraftRound;
        idx[total] = @intCast(i * rows + r);
        total += 1;
        chains = chains and r == k;
    };
    const taps = if (chains) held else try g.take(held, try g.fromSlice(i32, idx[0..total], &.{@intCast(total)}), 1);
    var rings: [max_open]ops.Array = undefined;
    var at: c_int = 0;
    for (paths, slots, positions, 0..) |path, slot, position, i| {
        const from: c_int = if (chains) @intCast(i * rows) else at;
        const kept: c_int = @intCast(path.len);
        sp.select(slot);
        try sp.pushOpt(g, position, &.{try g.sliceAxis(taps, 1, from, from + kept)}, false);
        rings[i] = sp.ring;
        at += kept;
    }
    if (out_eval) |ev| {
        try ev.appendSlice(gpa, rings[0..n]);
    } else {
        try ops.asyncMany(rings[0..n]);
    }
}

fn keepPathsCollect(
    m: *Loaded,
    g: *ops.Graph,
    opens: []const kernels.Open,
    held: ops.Array,
    rows: usize,
    slots: []const u32,
    positions: []const u32,
    handles: []const abi.Handle,
    cache_ops: ?*const abi.CacheOps,
    paths: []const []const u32,
    flush_mode: u8,
    out_eval: ?*std.ArrayList(Array),
    out_views: ?*std.ArrayList(abi.KvView),
) !void {
    const n = paths.len;
    const run: run_mod.Run = .{ .mode = .verify, .rows = 1, .slots = @intCast(n), .positions = positions, .caches = handles, .cache_ops = cache_ops };
    var c = run.ctx(g, &m.base.shared);
    try kernels.commitPathsCollect(&c, &m.base.weights.body.cfg, opens, paths, flush_mode, out_eval, out_views);
    try pushRingsCollect(m, g, held, rows, slots, positions, paths, out_eval);
}

fn keepPaths(m: *Loaded, g: *ops.Graph, opens: []const kernels.Open, held: ops.Array, rows: usize, slots: []const u32, positions: []const u32, handles: []const abi.Handle, cache_ops: ?*const abi.CacheOps, paths: []const []const u32) !void {
    if (registry.take(.FLUSH_COMMIT)) |fc| {
        const fc_mode: u8 = @intCast(fc.u());
        var eval_list: std.ArrayList(Array) = .empty;
        defer eval_list.deinit(gpa);
        var eval_views: std.ArrayList(abi.KvView) = .empty;
        defer {
            if (cache_ops) |co| for (eval_views.items) |*vw| co.release(vw);
            eval_views.deinit(gpa);
        }
        try keepPathsCollect(m, g, opens, held, rows, slots, positions, handles, cache_ops, paths, fc_mode, &eval_list, &eval_views);
        try ops.asyncMany(eval_list.items);
        fc.served();
    } else {
        try keepPathsCollect(m, g, opens, held, rows, slots, positions, handles, cache_ops, paths, 0, null, null);
    }
}

fn solo(f: *const abi.Forward) []const abi.Forward {
    return @as([*]const abi.Forward, @ptrCast(f))[0..1];
}

fn closeOpen(o: *Opened) void {
    o.deinit();
    gpa.destroy(o);
}

threadlocal var g_rp_rounds: u64 = 0;
threadlocal var g_rp_draft_ns: u64 = 0;
threadlocal var g_rp_verify_ns: u64 = 0;
threadlocal var g_rp_commit_ns: u64 = 0;
threadlocal var g_rp_total_ns: u64 = 0;
threadlocal var g_rp_accepts: u64 = 0;
threadlocal var g_rp_last_draft_end_ns: u64 = 0;
threadlocal var g_rp_pd_ns: u64 = 0;
threadlocal var g_rp_commit_graph_ns: u64 = 0;
threadlocal var g_rp_commit_submit_ns: u64 = 0;

fn roundProfMode() u8 {
    return @intCast(registry.fixed(.ROUND_PROF));
}

/// One greedy round (`NativeDrafter.step`).
fn round(m: *Loaded, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    var rec = roundRecord(1, false);
    const prev_rec = registry.enter(&rec);
    defer registry.leave(prev_rec);
    const rp_on = roundProfMode() > 0;
    const t_rp0 = if (rp_on) kernels.ForwardProfile.nowNs() else 0;
    const o = try openGroup(m, solo(f));
    defer closeOpen(o);
    const t_rp1 = if (rp_on) g_rp_last_draft_end_ns else 0;
    const lane = &o.lanes[0];
    const picked = try picks(o.g, .{ .ctx = o.fo.logits.ctx }, f.suppress_mask);
    if (lane.pending.ctx != null and lane.pending_conf.ctx != null) {
        try ops.evalMany(&.{ picked, lane.pending, lane.pending_conf });
        const tokens = mlx.mlx_array_data_int32(lane.pending) orelse return error.Inkling2DraftRound;
        const sure = mlx.mlx_array_data_float32(lane.pending_conf) orelse return error.Inkling2DraftRound;
        const cap_n: usize = lane.drafts;
        const eff_drafts = greedyStopPrefixLen(tokens[0..cap_n], stopIds(f));
        for (0..eff_drafts) |k| lane.ids[1 + k] = @intCast(tokens[k]);
        lane.sure_n = eff_drafts;
        @memcpy(lane.sure[0..eff_drafts], sure[0..eff_drafts]);
        lane.drafts = eff_drafts;
    } else {
        try ops.eval(picked);
    }
    const t_rp2 = if (rp_on) kernels.ForwardProfile.nowNs() else 0;
    const want = mlx.mlx_array_data_int32(picked) orelse return error.Inkling2DraftRound;
    var accepted: u32 = 0;
    while (accepted < lane.drafts and want[accepted] == @as(i32, @intCast(lane.ids[1 + accepted]))) accepted += 1;
    try commitLanes(m, o, &.{accepted});
    if (rp_on) {
        const t_rp3 = kernels.ForwardProfile.nowNs();
        g_rp_rounds += 1;
        g_rp_draft_ns += if (t_rp1 >= t_rp0) t_rp1 - t_rp0 else 0;
        g_rp_verify_ns += if (t_rp2 >= t_rp1) t_rp2 - t_rp1 else 0;
        g_rp_commit_ns += if (t_rp3 >= t_rp2) t_rp3 - t_rp2 else 0;
        g_rp_total_ns += if (t_rp3 >= t_rp0) t_rp3 - t_rp0 else 0;
        g_rp_accepts += accepted;
        if (g_rp_rounds % 50 == 0) {
            const rn_f = @as(f64, @floatFromInt(g_rp_rounds));
            log.info(
                "[HINT8_ROUND_PROF] n={d} avg_acc={d:.2} draft={d:.2}ms verify={d:.2}ms commit_cpu={d:.2}ms total={d:.2}ms\n",
                .{
                    g_rp_rounds,
                    @as(f64, @floatFromInt(g_rp_accepts)) / rn_f,
                    @as(f64, @floatFromInt(g_rp_draft_ns)) / (1e6 * rn_f),
                    @as(f64, @floatFromInt(g_rp_verify_ns)) / (1e6 * rn_f),
                    @as(f64, @floatFromInt(g_rp_commit_ns)) / (1e6 * rn_f),
                    @as(f64, @floatFromInt(g_rp_total_ns)) / (1e6 * rn_f),
                },
            );
        }
    }
    out.round = .{ .n = 1 + accepted, .accepted = accepted, .next_token = @intCast(want[accepted]), .rows = 1 + lane.drafts, .position = @as(u64, lane.position) + 1 + accepted };
    @memcpy(out.round.tokens[0 .. 1 + accepted], lane.ids[0 .. 1 + accepted]);
}

/// The first half of a sampled round (`NativeDrafter.verify`, `verify_group`): each request's rows' ids and logits
/// `[rows, vocab]` f32 for the engine to accept, the verify kept open until `finishGroup` (a new one discards it).
fn verifyGroup(m: *Loaded, fs: []const abi.Forward, outs: []abi.ForwardOut) !void {
    var rec = roundRecord(fs.len, anySampled(fs));
    const prev_rec = registry.enter(&rec);
    defer registry.leave(prev_rec);
    if (m.opened) |x| {
        closeOpen(x);
        m.opened = null;
    }
    const o = try openGroup(m, fs);
    errdefer closeOpen(o);
    const rows: c_int = @intCast(o.rows);
    // Left lazy: the engine's accept evaluates the verify with it, one evaluation a round.
    const all = try o.g.astype(try o.g.reshape(.{ .ctx = o.fo.logits.ctx }, &.{ rows * @as(c_int, @intCast(o.n)), -1 }), .float32);
    var out_done: usize = 0;
    errdefer for (outs[0..out_done]) |*out| {
        if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
        if (out.size >= @offsetOf(abi.ForwardOut, "draft_probs") + @sizeOf(abi.Array) and out.draft_probs.ctx != null) {
            _ = mlx.mlx_array_free(.{ .ctx = out.draft_probs.ctx });
        }
        out.logits = .{};
        if (out.size >= @offsetOf(abi.ForwardOut, "draft_probs") + @sizeOf(abi.Array)) out.draft_probs = .{};
    };
    for (fs, outs, o.lanes[0..o.n], 0..) |*f, *out, *lane, i| {
        if (lane.pending.ctx != null) try settleDraft(o.g, lane, stopIds(f));
        const n: u32 = 1 + lane.drafts;
        const at: c_int = @intCast(i * o.rows);
        const logits_arr = if (o.n == 1 and n == o.rows) all else try o.g.sliceAxis(all, 0, at, at + @as(c_int, @intCast(n)));
        out.logits = .{ .ctx = o.g.escape(logits_arr).ctx };
        if (lane.law.ctx != null and out.size >= @offsetOf(abi.ForwardOut, "draft_probs") + @sizeOf(abi.Array)) out.draft_probs = .{ .ctx = o.g.escape(lane.law).ctx };
        out.round = .{ .n = n, .rows = n, .position = lane.position };
        @memcpy(out.round.tokens[0..n], lane.ids[0..n]);
        out_done += 1;
    }
    m.opened = o;
}

/// Reads the ids of a sampled draft left on the GPU (`Lane.pending`), now that the verify's graph stands, and ends the
/// block at the first stop id (which the engine tests and never commits): the verify's later rows go unread.
fn settleDraft(g: *ops.Graph, lane: *Lane, stops: []const u32) !void {
    try ops.eval(lane.pending);
    const tokens = mlx.mlx_array_data_int32(lane.pending) orelse return error.Inkling2DraftRound;
    var n: u32 = 0;
    while (n < lane.drafts and std.mem.indexOfScalar(u32, stops, @intCast(tokens[n])) == null) n += 1;
    const keep = @min(n + 1, lane.drafts);
    for (0..keep) |k| lane.ids[1 + k] = @intCast(tokens[k]);
    if (keep < lane.drafts and lane.law.ctx != null) lane.law = try g.sliceAxis(lane.law, 0, 0, @intCast(keep));
    lane.drafts = keep;
}

/// The second half (`NativeDrafter.finish`, `finish_group`): keeps each slot's `t1` and the first `accepted` drafts of
/// the open verify, `slots` in the order `verifyGroup` took them (null: the one slot).
fn finishGroup(m: *Loaded, slots: ?[]const u32, accepted: []const u32, outs: []abi.ForwardOut) !void {
    const o = m.opened orelse return error.Inkling2NoOpenVerify;
    var sampled = false;
    for (o.lanes[0..o.n]) |lane| sampled = sampled or lane.law.ctx != null;
    var rec = roundRecord(o.n, sampled);
    const prev_rec = registry.enter(&rec);
    defer registry.leave(prev_rec);
    m.opened = null;
    defer closeOpen(o);
    if (accepted.len != o.n) return error.Inkling2NoOpenVerify;
    if (slots) |s| for (s, o.lanes[0..o.n]) |slot, lane| if (slot != lane.slot) return error.Inkling2NoOpenVerify;
    try commitLanes(m, o, accepted);
    for (accepted, outs, o.lanes[0..o.n]) |a, *out, lane| out.round.position = @as(u64, lane.position) + 1 + (if (o.plain()) 0 else a);
}

/// A lane's verify rows (the nodes of its draft tree) by the round's lanes and whether one of them samples, with the
/// tensor unit and without it. Every row reads its experts' banks, so more lanes take fewer rows each, and a sampled
/// lane, which keeps fewer of its rows, fewer again. Past `kernels.packed_rows` rows (at 6 a lane) the experts read
/// through MLX's gather, whose cost grows slowly with rows: there 6 pay again (measured on an M5 Ultra).
/// TREE_WIDTH_B4 and TREE_WIDTH_B8 (knobs, 0 = this rule) set the rows a lane of a greedy round at 3..4 and at 5..8
/// lanes where the round's rows stay within `kernels.packed_rows`; one and two lanes, and a round with a sampled lane
/// (which keeps fewer of its rows), keep the rule.
pub fn treeWidth(n: usize, sampled: bool) u32 {
    return treeWidthOn(n, sampled, device.naxAvailable());
}

fn treeWidthOn(n: usize, sampled: bool, nax: bool) u32 {
    if (!nax) return if (n == 1) 8 else if (n <= 4) 5 else 4;
    if (n > 2 and !sampled) {
        const ov: i32 = if (n <= 4) registry.knob(.TREE_WIDTH_B4) else registry.knob(.TREE_WIDTH_B8);
        if (ov >= 4 and ov <= kernels.open_rows and n * @as(usize, @intCast(ov)) <= kernels.packed_rows) return @intCast(ov);
    }
    if (n * 6 > kernels.packed_rows) return 6;
    if (sampled) return if (n <= 2) 6 else if (n <= 4) 5 else 4;
    return if (n <= 2) 8 else if (n <= 4) 6 else 4;
}

/// Verify rows per lane for a grouped bundled-drafter round (`stepGroupBundled`), picking the width `2..block`
/// with the highest expected tokens/ms under the group's empirical acceptance rate `acc` and packed-bank cost curve.
pub fn bundledGroupRows(n: usize, block_len: u32, acc: f32) u32 {
    const p = std.math.clamp(acc, 0.05, 0.99);
    const max_w: u32 = @min(block_len, @max(@as(u32, 2), @as(u32, @intCast(kernels.packed_rows)) / @as(u32, @intCast(@max(n, 1)))));
    var best_w: u32 = 2;
    var best_rate: f32 = 0;
    var expected: f32 = 1.0;
    var alive: f32 = 1.0;
    var w: u32 = 2;
    while (w <= max_w) : (w += 1) {
        alive *= p;
        expected += alive;
        const total_rows: f32 = @floatFromInt(n * @as(usize, w));
        const drafts: f32 = @floatFromInt(w - 1);
        const ms = 24.5 + 0.75 * total_rows + 0.35 * drafts;
        const rate = expected / ms;
        if (rate > best_rate * 1.01) {
            best_rate = rate;
            best_w = w;
        }
    }
    return best_w;
}

/// One batched bundled-drafter round for `2..max_open` lanes (`NativeDrafter.step_group`), greedy, sampled or mixed:
/// drafts all lanes in one batched pass, runs verify + argmax or GPU rejection sampling in one sync; copy groups decline.
fn stepGroupBundled(m: *Loaded, fs: []const abi.Forward, outs: []abi.ForwardOut) !abi.Verdict {
    const d1 = m.drafter orelse return abi.Verdict.refuse(.unsupported, "no bundled drafter");
    const n = fs.len;
    if (n < 2 or !mlx.streamIsGpu(m.base.s) or !kernels.enabled())
        return abi.Verdict.refuse(.unsupported, "bundled solo or cpu");
    const w = &m.base.weights;
    const cfg = &w.body.cfg;
    const sp = w.spec orelse return abi.Verdict.refuse(.unsupported, "no spec state");
    var rec = roundRecord(n, anySampled(fs));
    const prev_rec = registry.enter(&rec);
    defer registry.leave(prev_rec);
    if (m.opened) |x| {
        closeOpen(x);
        m.opened = null;
    }

    var slot_ids: [max_open]u32 = undefined;
    var positions: [max_open]u32 = undefined;
    var handles: [max_open]abi.Handle = undefined;
    var t1_ids: [max_open]i32 = undefined;
    var stops: [kernels.max_stop_ids]u32 = undefined;
    var n_stops: usize = 0;
    var sampled = false;
    var max_cap: u32 = 0;
    var hit_sum: f32 = 0;
    var seen_sum: f32 = 0;
    var grp_hit_sum: f32 = 0;
    var grp_seen_sum: f32 = 0;
    for (fs, 0..) |*f, i| {
        if (i > 0 and f.suppress_mask.ctx != fs[0].suppress_mask.ctx) return abi.Verdict.refuse(.unsupported, "mixed suppress_mask in group");
        const given: []const u32 = if (f.size >= @offsetOf(abi.Forward, "draft_ids") + @sizeOf(abi.Span(u32))) f.draft_ids.slice() else &.{};
        if (given.len > 0) return abi.Verdict.refuse(.unsupported, "copy drafts in group");
        const slot = f.slots.slice()[0];
        const pos = f.positions.slice()[0];
        sp.select(slot);
        if (sp.rows(pos) == 0 or f.accept_cap == 0) return abi.Verdict.refuse(.unsupported, "lane needs plain step");
        for (sp.calib.hit, sp.calib.seen) |h, se| {
            hit_sum += h;
            seen_sum += se;
        }
        grp_hit_sum += sp.group_hit;
        grp_seen_sum += sp.group_seen;
        max_cap = @max(max_cap, f.accept_cap);
        slot_ids[i] = slot;
        positions[i] = pos;
        handles[i] = f.caches.slice()[0];
        t1_ids[i] = @intCast(f.tokens.slice()[0]);
        for (stopIds(f)) |sid| {
            if (std.mem.indexOfScalar(u32, stops[0..n_stops], sid) != null) continue;
            if (n_stops == stops.len) return abi.Verdict.refuse(.unsupported, "the group's lanes carry more stop ids than a round holds");
            stops[n_stops] = sid;
            n_stops += 1;
        }
        sampled = sampled or (f.size >= @offsetOf(abi.Forward, "draft_seed") + @sizeOf(u64) and f.draft_temperature > 0);
    }
    var g = ops.Graph.init(gpa, m.base.s);
    defer g.deinit();
    if (sampled and !kernels.markovRuns(&g, d1.rnn.w, d1.fold, @intCast(d1.cfg.rank)))
        return abi.Verdict.refuse(.unsupported, "sampled bundled needs markov kernel");

    const acc_rate: f32 = if (sampled)
        (grp_hit_sum + 6.0 * 0.65) / (grp_seen_sum + 6.0)
    else
        (hit_sum + 6.0 * 0.72) / (seen_sum + 6.0);
    const target_rows = bundledGroupRows(n, d1.cfg.block, acc_rate);
    const drafts: u32 = @min(target_rows - 1, @min(d1.cfg.block - 1, max_cap));
    if (drafts == 0) return abi.Verdict.refuse(.unsupported, "zero drafts");
    const w_rows: u32 = 1 + drafts;

    const t1_mat = try g.fromSlice(i32, t1_ids[0..n], &.{ @intCast(n), 1 });
    const erun: run_mod.Run = .{ .mode = .verify, .rows = 1, .slots = @intCast(n), .positions = positions[0..n], .caches = handles[0..n], .cache_ops = fs[0].cache_ops };
    var ec = erun.ctx(&g, &m.base.shared);
    const anchors = try g.rmsNorm(try b.embed.TableEmbed.forward(&w.embed, &ec, t1_mat), w.embed_norm, cfg.rms_norm_eps);

    var contexts: [max_open]draft.ContextKv = undefined;
    var ctx_copied: usize = 0;
    defer for (0..ctx_copied) |i| {
        sp.select(slot_ids[i]);
        sp.context = contexts[i];
    };
    var draft_lanes: [max_open]draft.Drafter.DraftLane = undefined;
    var seeds: [max_open]u64 = undefined;
    var sample_lanes: [max_open]kernels.SampleLane = undefined;
    for (fs, 0..) |*f, i| {
        sp.select(slot_ids[i]);
        contexts[i] = sp.context;
        ctx_copied += 1;
        const at: c_int = @intCast(i);
        draft_lanes[i] = .{
            .t1 = try g.reshape(try g.sliceAxis(t1_mat, 0, at, at + 1), &.{1}),
            .anchor = try g.sliceAxis(anchors, 0, at, at + 1),
            .taps = try sp.ringView(&g),
            .position = @intCast(positions[i]),
            .cache = &contexts[i],
            .steps = drafts,
        };
        const temp: f32 = if (f.size >= @offsetOf(abi.Forward, "draft_seed") + @sizeOf(u64) and f.draft_temperature > 0) f.draft_temperature else 0.0;
        const seed: u64 = if (f.size >= @offsetOf(abi.Forward, "draft_seed") + @sizeOf(u64)) f.draft_seed else 0;
        const top_k: u32 = if (f.size >= @offsetOf(abi.Forward, "top_k") + @sizeOf(u32)) f.top_k else 0;
        const top_p: f32 = if (f.size >= @offsetOf(abi.Forward, "top_p") + @sizeOf(f32)) f.top_p else 1.0;
        const min_p: f32 = if (f.size >= @offsetOf(abi.Forward, "min_p") + @sizeOf(f32)) f.min_p else 0.0;
        seeds[i] = seed;
        sample_lanes[i] = .{
            .temperature = temp,
            .top_k = top_k,
            .top_p = top_p,
            .min_p = min_p,
            .seed = seed ^ 0x9E3779B97F4A7C15,
            .accept_cap = @min(f.accept_cap, drafts),
            .stops = stopIds(f),
        };
    }

    var packed_b: draft.Drafter.BatchBlock = .{ .tokens = .{}, .confidence = .{} };
    var sampled_b: draft.Drafter.SampledBlock = .{ .tokens = .{}, .cands = .{}, .probs = .{}, .draws = .{}, .k = 0 };
    var all_tokens: ops.Array = .{};
    var parent: ops.Array = .{};
    var tmeta: ops.Array = .{};
    var next_q: ops.Array = .{};
    var draws_full: ops.Array = .{};
    const all_ids = if (!sampled) blk: {
        packed_b = try d1.draftBatchPacked(&g, draft_lanes[0..n], &w.head.weight.linear, w.head.vocab, w.head.softcap, null);
        try ops.asyncMany(&.{ packed_b.tokens, packed_b.confidence });
        break :blk try g.reshape(try g.concat(&.{ t1_mat, packed_b.tokens }, 1), &.{@intCast(n * w_rows)});
    } else blk: {
        sampled_b = try d1.draftBatchSampled(&g, draft_lanes[0..n], sample_lanes[0..n], seeds[0..n], &w.head.weight.linear, w.head.vocab, w.head.softcap);
        const b_i: c_int = @intCast(n);
        const w_i: c_int = @intCast(w_rows);
        all_tokens = try g.concat(&.{ t1_mat, sampled_b.tokens }, 1);
        var par_buf: [max_open * kernels.open_rows]i32 = undefined;
        var meta_buf: [max_open * kernels.open_rows * 2]i32 = undefined;
        for (0..n) |i| for (0..w_rows) |r_idx| {
            par_buf[i * w_rows + r_idx] = @as(i32, @intCast(r_idx)) - 1;
            meta_buf[(i * w_rows + r_idx) * 2 + 0] = @intCast(r_idx);
            meta_buf[(i * w_rows + r_idx) * 2 + 1] = 0;
        };
        parent = try g.fromSlice(i32, par_buf[0 .. n * w_rows], &.{ b_i, w_i });
        tmeta = try g.fromSlice(i32, meta_buf[0 .. n * w_rows * 2], &.{ b_i * w_i, 2 });
        next_q = try g.concat(&.{ sampled_b.probs, try g.zeros(&.{ b_i, 1, sampled_b.k }, .float32) }, 1);
        const ff_leaf = try g.broadcast(try g.scalar(255, .uint8), &.{ b_i, 1 });
        const d0 = try g.expandDims(try g.concat(&.{ sampled_b.draws, ff_leaf }, 1), 2);
        const ff_pad = try g.broadcast(try g.scalar(255, .uint8), &.{ b_i, w_i, 3 });
        draws_full = try g.concat(&.{ d0, ff_pad }, 2);
        try ops.asyncMany(&.{ all_tokens, sampled_b.cands, next_q, draws_full });
        break :blk try g.reshape(all_tokens, &.{@intCast(n * w_rows)});
    };
    for (0..n) |i| {
        sp.select(slot_ids[i]);
        sp.context = contexts[i];
    }
    ctx_copied = 0;

    const opens = try gpa.alloc(kernels.Open, cfg.cacheEntries());
    defer gpa.free(opens);
    @memset(opens, .{ .g = &g });
    sp.opens = opens;
    defer sp.opens = null;

    var fo: abi.ForwardOut = .{};
    defer {
        if (fo.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = fo.logits.ctx });
        if (fo.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = fo.hidden.ctx });
    }
    m.split.follow(false);
    const v = run_mod.tableForward(Model, &m.base, &.{
        .mode = .batched_rows,
        .logits = .all_rows,
        .rows = w_rows,
        .tokens = .{},
        .ids = .{ .ctx = all_ids.ctx },
        .slots = .of(slot_ids[0..n]),
        .positions = .of(positions[0..n]),
        .caches = .of(handles[0..n]),
        .cache_ops = fs[0].cache_ops,
        .pipeline_every = verifyEvalEvery(),
    }, &fo);
    const held = sp.held;
    sp.held = .{};
    defer if (held.ctx != null) {
        _ = mlx.mlx_array_free(held);
    };
    if (!v.isOk()) return v;
    if (registry.take(.FLUSH_VERIFY_TAIL)) |fvt| {
        if (fo.logits.ctx != null) {
            try ops.asyncMany(&.{.{ .ctx = fo.logits.ctx }});
            fvt.served();
        } else fvt.refused("the verify left no logits to flush");
    }

    var paths: [max_open][]const u32 = undefined;
    if (!sampled) {
        const flat_logits = try g.reshape(.{ .ctx = fo.logits.ctx }, &.{ @intCast(n * w_rows), -1 });
        const picked = try picks(&g, flat_logits, fs[0].suppress_mask);
        try ops.evalMany(&.{ packed_b.tokens, packed_b.confidence, picked });
        const draft_data = mlx.mlx_array_data_int32(packed_b.tokens) orelse return error.Inkling2DraftRound;
        const sure_data = mlx.mlx_array_data_float32(packed_b.confidence) orelse return error.Inkling2DraftRound;
        const want_data = mlx.mlx_array_data_int32(picked) orelse return error.Inkling2DraftRound;

        for (fs, 0..) |*f, i| {
            const lane_stops = stopIds(f);
            const lane_drafts = draft_data[i * drafts .. (i + 1) * drafts];
            const lane_sure = sure_data[i * drafts .. (i + 1) * drafts];
            const lane_want = want_data[i * w_rows .. (i + 1) * w_rows];
            const lane_cap = @min(drafts, f.accept_cap);
            var accepted: u32 = 0;
            while (accepted < lane_cap) : (accepted += 1) {
                const dtok: u32 = @intCast(lane_drafts[accepted]);
                if (std.mem.indexOfScalar(u32, lane_stops, dtok) != null) break;
                if (lane_want[accepted] != lane_drafts[accepted]) break;
            }
            sp.select(slot_ids[i]);
            for (lane_sure[0..@min(lane_cap, accepted + 1)], 0..) |conf, k| sp.calib.observe(conf, k < accepted);
            const kept: c_int = @intCast(1 + accepted);
            paths[i] = chain[0..@intCast(kept)];

            outs[i].round = .{
                .n = @intCast(kept),
                .accepted = accepted,
                .next_token = @intCast(lane_want[accepted]),
                .rows = w_rows,
                .position = @as(u64, positions[i]) + @as(u64, @intCast(kept)),
            };
            outs[i].round.tokens[0] = @intCast(t1_ids[i]);
            for (0..accepted) |k| outs[i].round.tokens[1 + k] = @intCast(lane_drafts[k]);
        }
    } else {
        const result = try kernels.sampleAndAcceptTree(
            &g,
            .{ .ctx = fo.logits.ctx },
            w.head.vocab,
            .{ .ctx = fs[0].suppress_mask.ctx },
            all_tokens,
            parent,
            sample_lanes[0..n],
            @intCast(w_rows),
            stops[0..n_stops],
            .{ .tmeta = tmeta, .cands = sampled_b.cands, .next_q = next_q, .draws = draws_full, .r = @intCast(drafts), .k = sampled_b.k },
        );
        try ops.eval(result);
        const res_data = mlx.mlx_array_data_int32(result) orelse return error.Inkling2DraftRound;
        const stride = 2 + 2 * @as(usize, w_rows);
        for (fs, 0..) |*f, i| {
            const row = res_data[i * stride .. (i + 1) * stride];
            const accepted: u32 = @intCast(row[0]);
            const next_token: u32 = @intCast(row[1]);
            const kept: usize = 1 + @as(usize, accepted);
            if (kept > w_rows or kept > abi.max_round_tokens) return error.Inkling2DraftRound;

            sp.select(slot_ids[i]);
            const lane_cap = @min(drafts, f.accept_cap);
            const tested = @min(lane_cap, accepted + 1);
            sp.group_hit = sp.group_hit * 0.92 + @as(f32, @floatFromInt(accepted));
            sp.group_seen = sp.group_seen * 0.92 + @as(f32, @floatFromInt(tested));
            paths[i] = chain[0..kept];

            outs[i].round = .{
                .n = @intCast(kept),
                .accepted = accepted,
                .next_token = next_token,
                .rows = w_rows,
                .position = @as(u64, positions[i]) + @as(u64, @intCast(kept)),
            };
            for (0..kept) |k| outs[i].round.tokens[k] = @intCast(row[2 + w_rows + k]);
        }
    }
    try keepPaths(m, &g, opens, held, w_rows, slot_ids[0..n], positions[0..n], handles[0..n], fs[0].cache_ops, paths[0..n]);
    return .ok;
}

/// One DFlash2 round for `1..max_open` lanes, greedy, sampled or mixed (`NativeDrafter.step_group`): the draft tree, its
/// verify, the accept and the path's commit stay on the GPU, and the host reads one small result a round.
fn stepGroup(m: *Loaded, fs: []const abi.Forward, outs: []abi.ForwardOut) !abi.Verdict {
    const sg_rp = roundProfMode();
    const t_sg0 = if (sg_rp > 0) kernels.ForwardProfile.nowNs() else 0;
    kernels.setHost(m.host);
    const sp = m.base.weights.spec orelse return abi.Verdict.refuse(.unsupported, "no spec state");
    const d2 = m.drafter2 orelse return stepGroupBundled(m, fs, outs);
    var rec = roundRecord(fs.len, anySampled(fs));
    const prev_rec = registry.enter(&rec);
    defer registry.leave(prev_rec);
    const tree_lv = registry.take(.TREE) orelse return abi.Verdict.refuse(.unsupported, "tree verify disabled");
    // Every exit names what happened to TREE: served at the round's end, refused (with its reason) where the round
    // hands the group back, refused on an error.
    errdefer tree_lv.refused("the round failed");
    if (!mlx.streamIsGpu(m.base.s) or !kernels.enabled()) {
        tree_lv.refused("a CPU stream or the step kernels off");
        return abi.Verdict.refuse(.unsupported, "tree verify disabled");
    }
    const w = &m.base.weights;
    const cfg = &w.body.cfg;
    const n = fs.len;
    if (m.opened) |x| {
        closeOpen(x);
        m.opened = null;
    }

    var slot_ids: [max_open]u32 = undefined;
    var positions: [max_open]u32 = undefined;
    var handles: [max_open]abi.Handle = undefined;
    var t1_ids: [max_open]i32 = undefined;
    var stops: [kernels.max_stop_ids]u32 = undefined;
    var n_stops: usize = 0;
    var sampled = false;
    for (fs, 0..) |*f, i| {
        if (i > 0 and f.suppress_mask.ctx != fs[0].suppress_mask.ctx) {
            tree_lv.refused("the group's lanes carry different suppress masks");
            return abi.Verdict.refuse(.unsupported, "mixed suppress_mask in group");
        }
        const slot = f.slots.slice()[0];
        const pos = f.positions.slice()[0];
        sp.select(slot);
        // A lane with no draft left to keep rides a group (its walk keeps none); alone it steps plainly.
        if (sp.rows(pos) == 0 or (n == 1 and f.accept_cap == 0)) {
            tree_lv.refused("a lane has no draft to keep (it steps plainly)");
            return abi.Verdict.refuse(.unsupported, "lane needs plain step");
        }
        slot_ids[i] = slot;
        positions[i] = pos;
        handles[i] = f.caches.slice()[0];
        t1_ids[i] = @intCast(f.tokens.slice()[0]);
        for (stopIds(f)) |sid| {
            if (std.mem.indexOfScalar(u32, stops[0..n_stops], sid) != null) continue;
            if (n_stops == stops.len) {
                tree_lv.refused("the group's lanes carry more stop ids than a round holds");
                return abi.Verdict.refuse(.unsupported, "the group's lanes carry more stop ids than a round holds");
            }
            stops[n_stops] = sid;
            n_stops += 1;
        }
        sampled = sampled or (f.size >= @offsetOf(abi.Forward, "draft_seed") + @sizeOf(u64) and f.draft_temperature > 0);
    }

    const w_rows = treeWidth(n, sampled);
    rec.rows = @intCast(n * w_rows);
    const max_children = treeMaxChildren(w_rows);
    var g = ops.Graph.init(gpa, m.base.s);
    defer g.deinit();

    sp.select(slot_ids[0]);
    var pd = sp.pre_draft;
    sp.pre_draft = .{};
    defer pd.clear();
    const pre_hit = pd.valid and n == 1 and slot_ids[0] == pd.slot and positions[0] == pd.pos and t1_ids[0] == @as(i32, @intCast(pd.t1)) and w_rows == pd.w_rows;
    // PRE_DRAFT_CONC's tree from the group's last round, when this round is that one's continuation lane for lane.
    var gpd = sp.group_pre_draft;
    sp.group_pre_draft = .{};
    defer gpd.clear();
    const stops_h = stopsHash(stops[0..n_stops]);
    const group_pre_hit = gpd.valid and n > 1 and !sampled and gpd.n == n and gpd.w_rows == w_rows and
        gpd.max_children == max_children and gpd.stops_hash == stops_h and blk_g: {
        for (fs, 0..) |*f, i| {
            sp.select(slot_ids[i]);
            const host_copy: []const u32 = if (f.size >= @offsetOf(abi.Forward, "draft_ids") + @sizeOf(abi.Span(u32))) f.draft_ids.slice() else &.{};
            if (gpd.slot_ids[i] != slot_ids[i] or gpd.positions[i] != positions[i] or gpd.t1s[i] != @as(u32, @intCast(t1_ids[i])) or
                gpd.copy_hashes[i] != copyHash(host_copy) or gpd.calib_slopes[i] != sp.tree_calib.slope or
                !std.mem.eql(f32, &gpd.calib_intercepts[i], &sp.tree_calib.intercepts)) break :blk_g false;
        }
        break :blk_g true;
    };
    const any_pre_hit = pre_hit or group_pre_hit;

    // Embed all lanes' anchor tokens in one batched embed + rmsNorm (skipped on pre-draft hit).
    const anchors: Array = if (!any_pre_hit) blk_anc: {
        const t1_mat = try g.fromSlice(i32, t1_ids[0..n], &.{ @intCast(n), 1 });
        const erun: run_mod.Run = .{ .mode = .verify, .rows = 1, .slots = @intCast(n), .positions = positions[0..n], .caches = handles[0..n], .cache_ops = fs[0].cache_ops };
        var ec = erun.ctx(&g, &m.base.shared);
        break :blk_anc try g.rmsNorm(try b.embed.TableEmbed.forward(&w.embed, &ec, t1_mat), w.embed_norm, cfg.rms_norm_eps);
    } else .{};

    var contexts: [max_open]draft.ContextKv = undefined;
    var tree_ctx_copied: usize = 0;
    defer for (0..tree_ctx_copied) |i| {
        sp.select(slot_ids[i]);
        sp.context = contexts[i];
    };
    var tree_lanes: [max_open]dflash2.Drafter.TreeLane = undefined;
    var sample_lanes: [max_open]kernels.SampleLane = undefined;
    for (fs, 0..) |*f, i| {
        sp.select(slot_ids[i]);
        contexts[i] = sp.context;
        tree_ctx_copied += 1;
        const temp: f32 = if (f.size >= @offsetOf(abi.Forward, "draft_seed") + @sizeOf(u64) and f.draft_temperature > 0) f.draft_temperature else 0.0;
        const seed: u64 = if (f.size >= @offsetOf(abi.Forward, "draft_seed") + @sizeOf(u64)) f.draft_seed else 0;
        const top_k: u32 = if (f.size >= @offsetOf(abi.Forward, "top_k") + @sizeOf(u32)) f.top_k else 0;
        const top_p: f32 = if (f.size >= @offsetOf(abi.Forward, "top_p") + @sizeOf(f32)) f.top_p else 1.0;
        const min_p: f32 = if (f.size >= @offsetOf(abi.Forward, "min_p") + @sizeOf(f32)) f.min_p else 0.0;
        const host_copy: []const u32 = if (f.size >= @offsetOf(abi.Forward, "draft_ids") + @sizeOf(abi.Span(u32))) f.draft_ids.slice() else &.{};
        const at: c_int = @intCast(i);
        tree_lanes[i] = .{
            .t1 = @intCast(t1_ids[i]),
            .anchor = if (any_pre_hit) .{} else if (n == 1) anchors else try g.sliceAxis(anchors, 0, at, at + 1),
            .taps = if (any_pre_hit) .{} else try sp.ringView(&g),
            .position = @intCast(positions[i]),
            .cache = &contexts[i],
            .temperature = temp,
            .seed = seed,
            .calib_slope = sp.tree_calib.slope,
            .calib_intercepts = sp.tree_calib.intercepts,
            .copy = host_copy,
            .copy_rate = 0.9,
        };
        sample_lanes[i] = .{
            .temperature = temp,
            .top_k = top_k,
            .top_p = top_p,
            .min_p = min_p,
            .seed = seed ^ 0x9E3779B97F4A7C15,
            .accept_cap = @min(f.accept_cap, w_rows - 1),
            .stops = stopIds(f),
        };
    }

    var used_prebuilt_tree = false;
    const tree = if (pre_hit) blk_hit: {
        const hit_t1 = try g.adopt(pd.t1_arr);
        pd.t1_arr = .{};
        const hit_cands = try g.adopt(pd.cands);
        pd.cands = .{};
        const hit_probs = try g.adopt(pd.probs);
        pd.probs = .{};
        const can_use_prebuilt = pd.tree_valid and
            tree_lanes[0].temperature <= 0.0 and
            pd.max_children == max_children and
            pd.copy_hash == copyHash(tree_lanes[0].copy) and
            pd.stops_hash == stopsHash(stops[0..n_stops]) and
            pd.calib_slope == tree_lanes[0].calib_slope and
            std.mem.eql(f32, &pd.calib_intercepts, &tree_lanes[0].calib_intercepts);
        if (can_use_prebuilt) {
            const tokens = try g.adopt(pd.tree_tokens);
            pd.tree_tokens = .{};
            const parent = try g.adopt(pd.tree_parent);
            pd.tree_parent = .{};
            const tmeta = try g.adopt(pd.tree_tmeta);
            pd.tree_tmeta = .{};
            const next_q = try g.adopt(pd.tree_next_q);
            pd.tree_next_q = .{};
            const draws = try g.adopt(pd.tree_draws);
            pd.tree_draws = .{};
            const scores = try g.adopt(pd.tree_scores);
            pd.tree_scores = .{};
            const prebuilt: dflash2.Drafter.TreeBlock = .{
                .tokens = tokens,
                .parent = parent,
                .tmeta = tmeta,
                .cands = hit_cands,
                .next_q = next_q,
                .draws = draws,
                .scores = scores,
                .w = @intCast(pd.w_rows),
                .r = pd.r,
                .k = pd.k,
            };
            pd.tree_valid = false;
            pd.valid = false;
            used_prebuilt_tree = true;
            break :blk_hit prebuilt;
        }
        const hit_prep: dflash2.Drafter.DraftPrep = .{
            .t1_arr = hit_t1,
            .cands = hit_cands,
            .probs = hit_probs,
            .w = @intCast(pd.w_rows),
            .r = pd.r,
            .k = pd.k,
        };
        pd.valid = false;
        break :blk_hit try d2.finishTreeFromPrep(&g, hit_prep, tree_lanes[0..1], max_children, stops[0..n_stops]);
    } else if (group_pre_hit) blk_ghit: {
        // Each array the graph adopts leaves the record (the record's `clear` frees the rest on an error).
        const tokens = try g.adopt(gpd.tree_tokens);
        gpd.tree_tokens = .{};
        const parent = try g.adopt(gpd.tree_parent);
        gpd.tree_parent = .{};
        const tmeta = try g.adopt(gpd.tree_tmeta);
        gpd.tree_tmeta = .{};
        const hit_cands = try g.adopt(gpd.cands);
        gpd.cands = .{};
        const next_q = try g.adopt(gpd.tree_next_q);
        gpd.tree_next_q = .{};
        const draws = try g.adopt(gpd.tree_draws);
        gpd.tree_draws = .{};
        const scores = try g.adopt(gpd.tree_scores);
        gpd.tree_scores = .{};
        const prebuilt: dflash2.Drafter.TreeBlock = .{
            .tokens = tokens,
            .parent = parent,
            .tmeta = tmeta,
            .cands = hit_cands,
            .next_q = next_q,
            .draws = draws,
            .scores = scores,
            .w = @intCast(gpd.w_rows),
            .r = gpd.r,
            .k = gpd.k,
        };
        gpd.valid = false;
        used_prebuilt_tree = true;
        break :blk_ghit prebuilt;
    } else try d2.draftTreeBatch(&g, tree_lanes[0..n], &w.head.weight, w.head.vocab, @intCast(w_rows), max_children, stops[0..n_stops]);
    // The draft runs on the GPU while the host builds the verify behind it.
    if (!used_prebuilt_tree) {
        try ops.asyncMany(&.{ tree.tokens, tree.parent, tree.tmeta, tree.cands, tree.next_q, tree.draws, tree.scores });
    }
    if (sg_rp >= 2) try ops.evalMany(&.{ tree.tokens, tree.parent, tree.tmeta, tree.cands, tree.next_q, tree.draws, tree.scores });
    const t_sg1 = if (sg_rp > 0) kernels.ForwardProfile.nowNs() else 0;
    for (0..n) |i| {
        sp.select(slot_ids[i]);
        sp.context = contexts[i];
    }
    tree_ctx_copied = 0;

    const opens = try gpa.alloc(kernels.Open, cfg.cacheEntries());
    defer gpa.free(opens);
    const tctx: kernels.TreeCtx = .{ .parent = tree.parent, .meta = tree.tmeta };
    for (opens) |*o| o.* = .{ .g = &g, .tree = tctx };
    sp.opens = opens;
    defer sp.opens = null;

    // The greedy accept by the raw int8 head's argmax (HEAD_RAW_GREEDY's gate: every lane greedy, the native int8
    // head, GREEDY_ACCEPT_2K set).
    const raw_head = registry.take(.HEAD_RAW_GREEDY);
    if (raw_head) |rh| if (w.head.weight != .hint8_rf) rh.refused("the head is not the int8 RF copy");
    const use_raw_head_greedy = raw_head != null and w.head.weight == .hint8_rf;
    const want_hidden_only = use_raw_head_greedy;

    var fo: abi.ForwardOut = .{};
    defer {
        if (fo.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = fo.logits.ctx });
        if (fo.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = fo.hidden.ctx });
    }
    m.split.follow(stepGroupSplit());
    const v = run_mod.tableForward(Model, &m.base, &.{
        .mode = if (n == 1) .verify else .batched_rows,
        .logits = if (want_hidden_only) .none else .all_rows,
        .want_hidden = want_hidden_only,
        .rows = w_rows,
        .tokens = .{},
        .ids = .{ .ctx = tree.tokens.ctx },
        .slots = .of(slot_ids[0..n]),
        .positions = .of(positions[0..n]),
        .caches = .of(handles[0..n]),
        .cache_ops = fs[0].cache_ops,
        .ablation = if (n == 1) fs[0].ablation else null,
        .pipeline_every = verifyEvalEvery(),
    }, &fo);
    const held = sp.held;
    sp.held = .{};
    defer if (held.ctx != null) {
        _ = mlx.mlx_array_free(held);
    };
    if (!v.isOk()) {
        tree_lv.refused("the verify handed the round back");
        return v;
    }
    const tail_flush = registry.take(.FLUSH_VERIFY_TAIL);
    if (tail_flush) |fvt| {
        if (!use_raw_head_greedy and fo.logits.ctx != null) {
            try ops.asyncMany(&.{.{ .ctx = fo.logits.ctx }});
            fvt.served();
        } else if (!use_raw_head_greedy) fvt.refused("the verify left no logits to flush");
    }

    const result = if (use_raw_head_greedy) blk_rg: {
        // Greedy tree walk only depends on monotonic ordering, so skip F32 softcap materialization.
        const hid: Array = .{ .ctx = fo.hidden.ctx };
        const raw_logits = try hint8_trunk.projectRfWeight(&g, load_plan.heldRf(.lm_head), &w.head.weight.hint8_rf, hid);
        if (tail_flush) |fvt| {
            try ops.asyncMany(&.{raw_logits});
            fvt.served();
        }
        break :blk_rg try kernels.sampleAndAcceptTree(
            &g,
            raw_logits,
            w.head.vocab,
            .{ .ctx = fs[0].suppress_mask.ctx },
            tree.tokens,
            tree.parent,
            sample_lanes[0..n],
            @intCast(w_rows),
            stops[0..n_stops],
            null,
        );
    } else try kernels.sampleAndAcceptTree(
        &g,
        .{ .ctx = fo.logits.ctx },
        w.head.vocab,
        .{ .ctx = fs[0].suppress_mask.ctx },
        tree.tokens,
        tree.parent,
        sample_lanes[0..n],
        @intCast(w_rows),
        stops[0..n_stops],
        .{ .tmeta = tree.tmeta, .cands = tree.cands, .next_q = tree.next_q, .draws = tree.draws, .r = tree.r, .k = tree.k },
    );
    if (raw_head) |rh| if (use_raw_head_greedy) rh.served();
    // Single GPU→CPU sync per round: reads ~1.5 KB (accepted paths, next tokens, tree calibration scores).
    try ops.evalMany(&.{ result, tree.scores, tree.parent });
    const t_sg2 = if (sg_rp > 0) kernels.ForwardProfile.nowNs() else 0;
    const res_data = mlx.mlx_array_data_int32(result) orelse return error.Inkling2DraftRound;
    const sc_data = mlx.mlx_array_data_float32(tree.scores) orelse return error.Inkling2DraftRound;
    const par_data = mlx.mlx_array_data_int32(tree.parent) orelse return error.Inkling2DraftRound;
    const stride = 2 + 2 * @as(usize, w_rows);

    var path_rows: [max_open][kernels.open_rows]u32 = undefined;
    var paths: [max_open][]const u32 = undefined;
    for (0..n) |i| {
        const row = res_data[i * stride .. (i + 1) * stride];
        const accepted: u32 = @intCast(row[0]);
        const next_token: u32 = @intCast(row[1]);
        const kept: usize = 1 + @as(usize, accepted);
        if (kept > w_rows or kept > abi.max_round_tokens) return error.Inkling2DraftRound;
        const path = path_rows[i][0..kept];
        for (path, 0..) |*p, k| p.* = @intCast(row[2 + k]);
        paths[i] = path;

        sp.select(slot_ids[i]);
        // Update per-slot online logistic calibration along accepted path + rejected children.
        const use_subprob_cal = (sample_lanes[i].temperature <= 0.0) and ((registry.fixed(.TREE_OPT) & 8) != 0);
        const sc_lane = sc_data[i * w_rows .. (i + 1) * w_rows];
        const par_lane = par_data[i * w_rows .. (i + 1) * w_rows];
        for (1..kept) |k| {
            const q = sc_lane[path[k]];
            if (q > 0.0) sp.tree_calib.observeWithMode(k - 1, q, true, use_subprob_cal);
        }
        const last_row: i32 = @intCast(path[kept - 1]);
        var best_rej_q: f32 = -1.0;
        for (1..w_rows) |r_idx| {
            if (par_lane[r_idx] == last_row and sc_lane[r_idx] > best_rej_q) best_rej_q = sc_lane[r_idx];
        }
        // A walk the lane's cap stopped rejected nothing.
        if (best_rej_q > 0.0 and accepted < sample_lanes[i].accept_cap) sp.tree_calib.observeWithMode(kept - 1, best_rej_q, false, use_subprob_cal);

        outs[i].round = .{
            .n = @intCast(kept),
            .accepted = accepted,
            .next_token = next_token,
            .rows = w_rows,
            .position = @as(u64, positions[i]) + @as(u64, @intCast(kept)),
        };
        for (0..kept) |k| outs[i].round.tokens[k] = @intCast(row[2 + w_rows + k]);
    }
    const next_tok = outs[0].round.next_token;
    // Any lane's stop ends the group's next block (with one lane, that lane's).
    var hit_stop = false;
    for (outs[0..n]) |*out| {
        if (std.mem.indexOfScalar(u32, stops[0..n_stops], out.round.next_token) != null) hit_stop = true;
        for (out.round.tokens[0..out.round.n]) |tk| {
            if (std.mem.indexOfScalar(u32, stops[0..n_stops], tk) != null) hit_stop = true;
        }
        if (hit_stop) break;
    }
    // PRE_DRAFT's gate: a round of one slot whose block fits the open window. A round that hit a stop has no next
    // block to draft.
    const pre_draft = registry.take(.PRE_DRAFT);
    if (pre_draft) |pd_lv| if (hit_stop) pd_lv.refused("the round hit a stop: no next block to draft");
    const do_pre_draft = pre_draft != null and !hit_stop;
    // PRE_DRAFT_CONC's gate: a group of 2..8 greedy lanes. A round that hit a stop has no next block to draft, and a
    // lane's block past the open window cannot be verified as built.
    const pre_conc = registry.take(.PRE_DRAFT_CONC);
    if (pre_conc) |lv| {
        if (hit_stop) {
            lv.refused("the round hit a stop: no next block to draft");
        } else if (w_rows > kernels.open_rows) lv.refused("a lane's block passes the open window");
    }
    const do_pre_conc = pre_conc != null and !hit_stop and w_rows <= kernels.open_rows;
    var step_pd_ns: u64 = 0;
    var step_commit_graph_ns: u64 = 0;
    var step_commit_submit_ns: u64 = 0;
    if (do_pre_draft) {
        const first_lv = registry.take(.PRE_DRAFT_FIRST);
        const pd_first: u8 = if (first_lv) |l| @intCast(l.u()) else 0;
        const split_lv = registry.take(.PRE_DRAFT_SPLIT_FLUSH);
        if (split_lv) |l| if (pd_first != 0) l.refused("PRE_DRAFT_FIRST commits ahead of the draft: no split flush");
        const split_flush = (pd_first == 0) and split_lv != null;
        const tree_lv2 = registry.take(.PRE_DRAFT_TREE);
        const pre_tree = tree_lv2 != null or (!sampled and pd_first == 2);
        var eval_list: std.ArrayList(Array) = .empty;
        defer eval_list.deinit(gpa);
        var eval_views: std.ArrayList(abi.KvView) = .empty;
        defer {
            if (fs[0].cache_ops) |co| for (eval_views.items) |*vw| co.release(vw);
            eval_views.deinit(gpa);
        }
        // The split flush commits through `keepPaths`, which reads FLUSH_COMMIT itself.
        const fc_lv = if (split_flush) null else registry.take(.FLUSH_COMMIT);
        const fc_mode: u8 = if (fc_lv) |l| @intCast(l.u()) else 0;
        if (pd_first != 0) {
            try pushRingsCollect(m, &g, held, w_rows, slot_ids[0..n], positions[0..n], paths[0..n], &eval_list);
        } else if (split_flush) {
            const t_cg0 = if (sg_rp == 3) kernels.ForwardProfile.nowNs() else 0;
            try keepPaths(m, &g, opens, held, w_rows, slot_ids[0..n], positions[0..n], handles[0..n], fs[0].cache_ops, paths[0..n]);
            split_lv.?.served();
            if (sg_rp == 3) {
                const t_cg1 = kernels.ForwardProfile.nowNs();
                step_commit_graph_ns += if (t_cg1 >= t_cg0) t_cg1 - t_cg0 else 0;
            }
        } else {
            const t_cg0 = if (sg_rp == 3) kernels.ForwardProfile.nowNs() else 0;
            try keepPathsCollect(
                m,
                &g,
                opens,
                held,
                w_rows,
                slot_ids[0..n],
                positions[0..n],
                handles[0..n],
                fs[0].cache_ops,
                paths[0..n],
                fc_mode,
                &eval_list,
                if (fc_mode == 1 or fc_mode == 3) &eval_views else null,
            );
            if (sg_rp == 3) {
                const t_cg1 = kernels.ForwardProfile.nowNs();
                step_commit_graph_ns += if (t_cg1 >= t_cg0) t_cg1 - t_cg0 else 0;
            }
        }
        const t_pd0 = if (sg_rp == 3) kernels.ForwardProfile.nowNs() else 0;
        sp.select(slot_ids[0]);
        const next_ctx_rows = sp.rows(outs[0].round.position);
        if (tree_lv2) |l| if (next_ctx_rows == 0) l.refused("the slot has no context to draft the next block from");
        if (next_ctx_rows > 0) {
            var next_pos_arr = [_]u32{@intCast(outs[0].round.position)};
            const next_t1_arr = [_]i32{@intCast(next_tok)};
            const next_t1_mat = try g.fromSlice(i32, &next_t1_arr, &.{ 1, 1 });
            const next_erun: run_mod.Run = .{
                .mode = .verify,
                .rows = 1,
                .slots = 1,
                .positions = &next_pos_arr,
                .caches = handles[0..1],
                .cache_ops = fs[0].cache_ops,
            };
            var next_ec = next_erun.ctx(&g, &m.base.shared);
            const next_anchors = try g.rmsNorm(try b.embed.TableEmbed.forward(&w.embed, &next_ec, next_t1_mat), w.embed_norm, cfg.rms_norm_eps);
            var next_ctx = sp.context;
            var next_ctx_copied = true;
            defer if (next_ctx_copied) {
                sp.context = next_ctx;
            };
            const prep_next = try d2.draftPrepBatch(
                &g,
                &.{.{
                    .t1 = next_tok,
                    .anchor = next_anchors,
                    .taps = try sp.ringView(&g),
                    .position = @intCast(outs[0].round.position),
                    .cache = &next_ctx,
                }},
                &w.head.weight,
                w.head.vocab,
                @intCast(w_rows),
            );
            sp.context = next_ctx;
            next_ctx_copied = false;
            sp.pre_draft.clear();
            if (pre_tree) {
                const pre_lanes = [_]dflash2.Drafter.TreeLane{.{
                    .t1 = next_tok,
                    .anchor = .{},
                    .taps = .{},
                    .position = @intCast(outs[0].round.position),
                    .cache = null,
                    .temperature = 0.0,
                    .seed = 0,
                    .calib_slope = sp.tree_calib.slope,
                    .calib_intercepts = sp.tree_calib.intercepts,
                    .copy = &.{},
                    .copy_rate = 0.9,
                }};
                const tb_next = try d2.finishTreeFromPrep(&g, prep_next, &pre_lanes, max_children, stops[0..n_stops]);
                if (tree_lv2) |l| l.served();
                sp.pre_draft = .{
                    .valid = true,
                    .tree_valid = true,
                    .slot = slot_ids[0],
                    .pos = outs[0].round.position,
                    .t1 = next_tok,
                    .w_rows = w_rows,
                    .max_children = max_children,
                    .r = prep_next.r,
                    .k = prep_next.k,
                    .stops_hash = stopsHash(stops[0..n_stops]),
                    .copy_hash = copyHash(&.{}),
                    .calib_slope = sp.tree_calib.slope,
                    .calib_intercepts = sp.tree_calib.intercepts,
                    .t1_arr = g.escape(prep_next.t1_arr),
                    .cands = g.escape(prep_next.cands),
                    .probs = g.escape(prep_next.probs),
                    .tree_tokens = g.escape(tb_next.tokens),
                    .tree_parent = g.escape(tb_next.parent),
                    .tree_tmeta = g.escape(tb_next.tmeta),
                    .tree_next_q = g.escape(tb_next.next_q),
                    .tree_draws = g.escape(tb_next.draws),
                    .tree_scores = g.escape(tb_next.scores),
                };
                try eval_list.appendSlice(gpa, &.{
                    sp.pre_draft.t1_arr,
                    sp.pre_draft.cands,
                    sp.pre_draft.probs,
                    sp.pre_draft.tree_tokens,
                    sp.pre_draft.tree_parent,
                    sp.pre_draft.tree_tmeta,
                    sp.pre_draft.tree_next_q,
                    sp.pre_draft.tree_draws,
                    sp.pre_draft.tree_scores,
                });
            } else {
                sp.pre_draft = .{
                    .valid = true,
                    .slot = slot_ids[0],
                    .pos = outs[0].round.position,
                    .t1 = next_tok,
                    .w_rows = w_rows,
                    .r = prep_next.r,
                    .k = prep_next.k,
                    .t1_arr = g.escape(prep_next.t1_arr),
                    .cands = g.escape(prep_next.cands),
                    .probs = g.escape(prep_next.probs),
                };
                try eval_list.appendSlice(gpa, &.{ sp.pre_draft.cands, sp.pre_draft.probs });
            }
        }
        if (sg_rp == 3) {
            const t_pd1 = kernels.ForwardProfile.nowNs();
            step_pd_ns = if (t_pd1 >= t_pd0) t_pd1 - t_pd0 else 0;
        }
        if (pd_first != 0) {
            if (pd_first != 3) {
                if (eval_list.items.len > 0) {
                    const t_cs0 = if (sg_rp == 3) kernels.ForwardProfile.nowNs() else 0;
                    try ops.asyncMany(eval_list.items);
                    if (sg_rp == 3) {
                        const t_cs1 = kernels.ForwardProfile.nowNs();
                        step_commit_submit_ns += if (t_cs1 >= t_cs0) t_cs1 - t_cs0 else 0;
                    }
                }
                eval_list.clearRetainingCapacity();
            }
            const t_cg0 = if (sg_rp == 3) kernels.ForwardProfile.nowNs() else 0;
            const commit_run: run_mod.Run = .{ .mode = .verify, .rows = 1, .slots = @intCast(n), .positions = positions[0..n], .caches = handles[0..n], .cache_ops = fs[0].cache_ops };
            var commit_ctx = commit_run.ctx(&g, &m.base.shared);
            try kernels.commitPathsCollect(&commit_ctx, cfg, opens, paths[0..n], fc_mode, &eval_list, if (fc_mode == 1 or fc_mode == 3) &eval_views else null);
            if (sg_rp == 3) {
                const t_cg1 = kernels.ForwardProfile.nowNs();
                step_commit_graph_ns += if (t_cg1 >= t_cg0) t_cg1 - t_cg0 else 0;
            }
        }
        if (eval_list.items.len > 0) {
            const t_cs0 = if (sg_rp == 3) kernels.ForwardProfile.nowNs() else 0;
            try ops.asyncMany(eval_list.items);
            if (sg_rp == 3) {
                const t_cs1 = kernels.ForwardProfile.nowNs();
                step_commit_submit_ns += if (t_cs1 >= t_cs0) t_cs1 - t_cs0 else 0;
            }
        }
        if (fc_lv) |l| l.served();
        if (first_lv) |l| l.served();
        pre_draft.?.served();
    } else if (do_pre_conc) {
        const pc_lv = pre_conc.?;
        errdefer pc_lv.refused("the round failed");
        var eval_list: std.ArrayList(Array) = .empty;
        defer eval_list.deinit(gpa);
        var eval_views: std.ArrayList(abi.KvView) = .empty;
        defer {
            if (fs[0].cache_ops) |co| for (eval_views.items) |*vw| co.release(vw);
            eval_views.deinit(gpa);
        }
        const fc_lv = registry.take(.FLUSH_COMMIT);
        const fc_mode: u8 = if (fc_lv) |l| @intCast(l.u()) else 0;
        // Every lane's taps along its path go on its ring first: the next block drafts from them.
        try pushRingsCollect(m, &g, held, w_rows, slot_ids[0..n], positions[0..n], paths[0..n], &eval_list);
        const t_pd0 = if (sg_rp == 3) kernels.ForwardProfile.nowNs() else 0;
        var ready = true;
        var next_pos_arr: [max_open]u32 = undefined;
        var next_t1_arr: [max_open]i32 = undefined;
        for (0..n) |i| {
            sp.select(slot_ids[i]);
            if (sp.rows(outs[i].round.position) == 0) {
                ready = false;
                break;
            }
            next_pos_arr[i] = @intCast(outs[i].round.position);
            next_t1_arr[i] = @intCast(outs[i].round.next_token);
        }
        if (!ready) pc_lv.refused("a lane has no context to draft the next block from");
        if (ready) {
            const next_t1_mat = try g.fromSlice(i32, next_t1_arr[0..n], &.{ @intCast(n), 1 });
            const next_erun: run_mod.Run = .{
                .mode = .verify,
                .rows = 1,
                .slots = @intCast(n),
                .positions = next_pos_arr[0..n],
                .caches = handles[0..n],
                .cache_ops = fs[0].cache_ops,
            };
            var next_ec = next_erun.ctx(&g, &m.base.shared);
            const next_anchors = try g.rmsNorm(try b.embed.TableEmbed.forward(&w.embed, &next_ec, next_t1_mat), w.embed_norm, cfg.rms_norm_eps);
            // Each lane's drafter context advances over its fresh rows; the copies go back to their slots.
            var next_contexts: [max_open]draft.ContextKv = undefined;
            var ctx_copied: usize = 0;
            defer for (0..ctx_copied) |i| {
                sp.select(slot_ids[i]);
                sp.context = next_contexts[i];
            };
            var prep_lanes: [max_open]dflash2.Drafter.PrepLane = undefined;
            var pre_tree_lanes: [max_open]dflash2.Drafter.TreeLane = undefined;
            for (0..n) |i| {
                sp.select(slot_ids[i]);
                next_contexts[i] = sp.context;
                ctx_copied += 1;
                const at: c_int = @intCast(i);
                prep_lanes[i] = .{
                    .t1 = outs[i].round.next_token,
                    .anchor = try g.sliceAxis(next_anchors, 0, at, at + 1),
                    .taps = try sp.ringView(&g),
                    .position = @intCast(outs[i].round.position),
                    .cache = &next_contexts[i],
                };
                pre_tree_lanes[i] = .{
                    .t1 = outs[i].round.next_token,
                    .anchor = .{},
                    .taps = .{},
                    .position = @intCast(outs[i].round.position),
                    .cache = null,
                    .temperature = 0.0,
                    .seed = 0,
                    .calib_slope = sp.tree_calib.slope,
                    .calib_intercepts = sp.tree_calib.intercepts,
                    .copy = &.{},
                    .copy_rate = 0.9,
                };
            }
            const prep_next = try d2.draftPrepBatch(&g, prep_lanes[0..n], &w.head.weight, w.head.vocab, @intCast(w_rows));
            const tb_next = try d2.finishTreeFromPrep(&g, prep_next, pre_tree_lanes[0..n], max_children, stops[0..n_stops]);
            sp.group_pre_draft.clear();
            sp.group_pre_draft = .{
                .valid = true,
                .n = n,
                .w_rows = w_rows,
                .max_children = max_children,
                .r = prep_next.r,
                .k = prep_next.k,
                .stops_hash = stops_h,
                .cands = g.escape(prep_next.cands),
                .tree_tokens = g.escape(tb_next.tokens),
                .tree_parent = g.escape(tb_next.parent),
                .tree_tmeta = g.escape(tb_next.tmeta),
                .tree_next_q = g.escape(tb_next.next_q),
                .tree_draws = g.escape(tb_next.draws),
                .tree_scores = g.escape(tb_next.scores),
            };
            for (0..n) |i| {
                sp.group_pre_draft.slot_ids[i] = slot_ids[i];
                sp.group_pre_draft.positions[i] = outs[i].round.position;
                sp.group_pre_draft.t1s[i] = outs[i].round.next_token;
                sp.group_pre_draft.copy_hashes[i] = copyHash(&.{});
                sp.group_pre_draft.calib_slopes[i] = pre_tree_lanes[i].calib_slope;
                sp.group_pre_draft.calib_intercepts[i] = pre_tree_lanes[i].calib_intercepts;
            }
            try eval_list.appendSlice(gpa, &.{
                sp.group_pre_draft.cands,
                sp.group_pre_draft.tree_tokens,
                sp.group_pre_draft.tree_parent,
                sp.group_pre_draft.tree_tmeta,
                sp.group_pre_draft.tree_next_q,
                sp.group_pre_draft.tree_draws,
                sp.group_pre_draft.tree_scores,
            });
            pc_lv.served();
        }
        if (sg_rp == 3) {
            const t_pd1 = kernels.ForwardProfile.nowNs();
            step_pd_ns = if (t_pd1 >= t_pd0) t_pd1 - t_pd0 else 0;
        }
        // The commit of every lane's path, flushed with the draft in one async eval.
        const t_cg0 = if (sg_rp == 3) kernels.ForwardProfile.nowNs() else 0;
        const commit_run: run_mod.Run = .{ .mode = .verify, .rows = 1, .slots = @intCast(n), .positions = positions[0..n], .caches = handles[0..n], .cache_ops = fs[0].cache_ops };
        var commit_ctx = commit_run.ctx(&g, &m.base.shared);
        try kernels.commitPathsCollect(&commit_ctx, cfg, opens, paths[0..n], fc_mode, &eval_list, if (fc_mode == 1 or fc_mode == 3) &eval_views else null);
        if (sg_rp == 3) {
            const t_cg1 = kernels.ForwardProfile.nowNs();
            step_commit_graph_ns += if (t_cg1 >= t_cg0) t_cg1 - t_cg0 else 0;
        }
        if (eval_list.items.len > 0) {
            const t_cs0 = if (sg_rp == 3) kernels.ForwardProfile.nowNs() else 0;
            try ops.asyncMany(eval_list.items);
            if (sg_rp == 3) {
                const t_cs1 = kernels.ForwardProfile.nowNs();
                step_commit_submit_ns += if (t_cs1 >= t_cs0) t_cs1 - t_cs0 else 0;
            }
        }
        if (fc_lv) |l| l.served();
    } else {
        const t_cg0 = if (sg_rp == 3) kernels.ForwardProfile.nowNs() else 0;
        try keepPaths(m, &g, opens, held, w_rows, slot_ids[0..n], positions[0..n], handles[0..n], fs[0].cache_ops, paths[0..n]);
        if (sg_rp == 3) {
            const t_cg1 = kernels.ForwardProfile.nowNs();
            step_commit_graph_ns += if (t_cg1 >= t_cg0) t_cg1 - t_cg0 else 0;
        }
    }
    if (sg_rp >= 2) {
        _ = mlx.mlx_synchronize(m.base.s);
    }
    if (sg_rp > 0) {
        const t_sg3 = kernels.ForwardProfile.nowNs();
        var sg_acc: u64 = 0;
        for (0..n) |ri| sg_acc += outs[ri].round.accepted;
        g_rp_rounds += 1;
        g_rp_draft_ns += if (t_sg1 >= t_sg0) t_sg1 - t_sg0 else 0;
        g_rp_verify_ns += if (t_sg2 >= t_sg1) t_sg2 - t_sg1 else 0;
        g_rp_commit_ns += if (t_sg3 >= t_sg2) t_sg3 - t_sg2 else 0;
        g_rp_total_ns += if (t_sg3 >= t_sg0) t_sg3 - t_sg0 else 0;
        g_rp_accepts += sg_acc;
        if (sg_rp == 3) {
            g_rp_pd_ns += step_pd_ns;
            g_rp_commit_graph_ns += step_commit_graph_ns;
            g_rp_commit_submit_ns += step_commit_submit_ns;
        }
        if (g_rp_rounds % 50 == 0) {
            const rn_f = @as(f64, @floatFromInt(g_rp_rounds));
            log.info(
                "[HINT8_ROUND_PROF] mode={d} n={d} lanes={d} w_rows={d} avg_acc={d:.2} draft={d:.2}ms verify={d:.2}ms commit={d:.2}ms total={d:.2}ms\n",
                .{
                    sg_rp,
                    g_rp_rounds,
                    n,
                    w_rows,
                    @as(f64, @floatFromInt(g_rp_accepts)) / rn_f,
                    @as(f64, @floatFromInt(g_rp_draft_ns)) / (1e6 * rn_f),
                    @as(f64, @floatFromInt(g_rp_verify_ns)) / (1e6 * rn_f),
                    @as(f64, @floatFromInt(g_rp_commit_ns)) / (1e6 * rn_f),
                    @as(f64, @floatFromInt(g_rp_total_ns)) / (1e6 * rn_f),
                },
            );
            if (sg_rp == 3) {
                log.info(
                    "[HINT8_COMMIT_PROF] n={d} pd={d:.2}ms commit_graph={d:.2}ms commit_submit={d:.2}ms\n",
                    .{
                        g_rp_rounds,
                        @as(f64, @floatFromInt(g_rp_pd_ns)) / (1e6 * rn_f),
                        @as(f64, @floatFromInt(g_rp_commit_graph_ns)) / (1e6 * rn_f),
                        @as(f64, @floatFromInt(g_rp_commit_submit_ns)) / (1e6 * rn_f),
                    },
                );
            }
        }
    }
    tree_lv.served();
    return .ok;
}

const nowUs = @import("../compat/io_util.zig").nowUs;

fn msSince(t0: i64) f32 {
    return @as(f32, @floatFromInt(nowUs() - t0)) / 1000;
}

/// The facts a bill reads: the device and the host's `"accel"` (from the `settings_json` the host bills under), a GPU
/// stream assumed (a CPU load bills a plan it does not build: an over-bill, never an under-bill).
fn billFacts(c: *const config.Config, accel: bool) load_plan.Facts {
    return .{
        .nax = verifyQmmNaxAvailable() and device.naxAvailable(),
        .gpu = true,
        .accel = accel,
        .drafts = draftsOn(device.deviceGeneration().gen, config.fusedOn(&c.settings)),
        .darwin = @import("builtin").os.tag.isDarwin(),
    };
}

/// Resident bytes above `shards`: the sum of the load's own plan (`load_plan.Load.decide`, which the load builds and
/// checks): every conversion and copy it lists (`extraBytes`) and the most it holds for a while (`peakBytes`).
fn billExtraBytes(c: *const config.Config, f: load_plan.Facts) u64 {
    const l = load_plan.Load.decide(c, f);
    return l.extraBytes() + l.peakBytes();
}

/// The pack's shards plus every byte the load's plan lists (`billExtraBytes`), under the `settings_json` the host bills
/// with (it re-bills under `"accel":false` when the copies do not fit).
fn residentBytes(p: *const abi.Parsed, _: abi.Str, settings_json: abi.Str, shards: u64, out: *u64) callconv(.c) abi.Verdict {
    const c = config.of(p);
    const model = switch (registry.resolveModel(settings_json.slice())) {
        .ok => |m| m,
        .refused => |why| return abi.Verdict.named(.failed, why),
    };
    out.* = shards + billExtraBytes(c, billFacts(c, model.accel));
    return .ok;
}

/// The engine's default arithmetic over the shell and the layout, plus the drafter's context (`draftStatePerToken`).
fn bill(p: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    out.* = .{ .state_per_token = config.draftStatePerToken(p) + load_plan.kcacheStatePerToken(config.of(p)) };
}

pub const Loaded = struct {
    base: bases.Model(Model),
    layers: []layers.Layer = &.{},
    owned: loader.Owned = .{},
    /// The image tower and merger; null on a pack shipped without them.
    tower: ?vision.Tower = null,
    /// The bundled drafter and the taps it reads; null on a pack shipped without one.
    drafter: ?*draft.Drafter = null,
    /// The DFlash2 draft beside the pack, which serves in place of the bundled one.
    drafter2: ?*dflash2.Drafter = null,
    /// A sampled round's verify, of one slot or a group, open until its finish.
    opened: ?*Opened = null,
    spec: Spec = .{ .visits = &.{}, .keep = 0 },
    tap_visits: [config.max_taps]u32 = @splat(0),
    /// The host's command-buffer split, moved per forward (`BufferSplit`).
    split: BufferSplit = .{},
    /// The host table captured at load, bound into `kernels` for cached GPU launches.
    host: ?*const anyopaque = null,
    /// What the load built and serves (`load_plan.Load.decide`); `load_plan.serving` while it serves.
    plan: load_plan.Load = undefined,
    /// The load's record of every lever (eligible, served, refused): `registry.install` makes it the one written.
    record: registry.Record = .{},
    /// RELNAX_KCACHE's key store (`load_plan.SlotStore`), when the plan keeps keys (`bytes_per_key` > 0): this load's,
    /// keyed by slot and sequence epoch, released at unload.
    kstore: relnax_q8.KStore = .{},

    /// The block the loaded drafter proposes (the anchor and its masks); 0 = none.
    fn blockWidth(m: *const Loaded) u32 {
        if (m.drafter2) |d| return d.cfg.block;
        if (m.drafter) |d| return d.cfg.block;
        return 0;
    }

    /// The slots' drafter state as the load left it (no open verify; every ring, context and calibration dropped), the
    /// weights and the load's settings kept: a test that takes a load another test used starts where a fresh load does.
    pub fn freshSlots(m: *Loaded) void {
        if (m.opened) |o| closeOpen(o);
        m.opened = null;
        const fresh: Spec = .{ .visits = m.spec.visits, .keep = m.spec.keep, .full = m.spec.full, .tree_calib = .{} };
        m.spec.deinit();
        m.spec = fresh;
    }

    fn release(m: *Loaded) void {
        m.kstore.deinit();
        if (m.tower) |*t| t.deinit();
        if (m.opened) |o| closeOpen(o);
        if (m.drafter) |d| d.deinit();
        if (m.drafter2) |d| d.deinit();
        switch (m.base.weights.head.weight) {
            .hint8_rf => |*rf| rf.deinit(),
            .linear => {},
        }
        hint8_trunk.freeCachedTrunk(m.layers);
        // The expert scratch is the serving load's (one load at a time): it goes with the load.
        _ = experts_i8.freeCoreScratch();
        m.spec.deinit();
        m.owned.release();
        gpa.free(m.layers);
        m.base.shared.deinit();
    }
};

fn unload(mp: *anyopaque) callconv(.c) void {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    // Each requested lever: never eligible, eligible and never served (a site bug), served, or refused and why.
    var line_buf: [8192]u8 = undefined;
    log.info("{s}\n", .{registry.unloadLine(&m.record, &line_buf)});
    m.split.follow(false);
    kernels.clearHost(m.host);
    m.release();
    load_plan.serve(null);
    registry.uninstall();
    gpa.destroy(m);
}

fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    kernels.setHost(m.host);
    sequenceEvents(&m.kstore, f);
    const kstore_prev = relnax_q8.active_kstore;
    defer relnax_q8.active_kstore = kstore_prev;
    relnax_q8.active_kstore = if (m.kstore.bytes_per_key > 0 and f.mode == .prefill) &m.kstore else null;
    if (f.slots.len == 1) {
        const slot = f.slots.slice()[0];
        const from: u32 = if (f.size >= @offsetOf(abi.Forward, "adopt_len") + @sizeOf(u64)) f.adopt_slot else 0;
        if (from != 0 and from != slot) m.spec.adopt(from, slot, f.adopt_len) else m.spec.select(slot);
    }
    m.split.follow(f.rows == 1);
    return run_mod.tableForward(Model, &m.base, f, out);
}

/// The slot lifecycle's events on the key store (`load_plan.SlotStore`): each slot of `f` whose forward starts another
/// sequence, or ends its prompt, moves to a new epoch, so no kept key outlives its sequence: a decode or verify (the
/// prompt is done), a prompt at position 0 (a reset, or a cancelled slot's next request), a request that adopts an
/// earlier one's prefix (`adopt_slot`; the host's prefix reuse names it on the request's first prompt forward).
pub fn sequenceEvents(st: *relnax_q8.KStore, f: *const abi.Forward) void {
    if (st.bytes_per_key == 0) return;
    const adopted = f.size >= @offsetOf(abi.Forward, "adopt_len") + @sizeOf(u64) and f.adopt_slot != 0;
    const caches = f.caches.slice();
    const positions = f.positions.slice();
    for (caches, 0..) |h, i| {
        const cache = @intFromPtr(h orelse continue);
        const starts = f.mode != .prefill or adopted or (i < positions.len and positions[i] == 0);
        if (starts) st.bump(cache);
    }
}

/// A native drafter's step or verify ends its slots' prompts (`sequenceEvents`).
fn sequenceEventsAll(m: *Loaded, fs: []const abi.Forward) void {
    for (fs) |*f| sequenceEvents(&m.kstore, f);
}

/// A prompt's `eval_every`: the `EVAL_EVERY` setting when it is set (>= 0); at auto, PREFILL_EVAL_1024 (`short`, a knob)
/// for a run of at most 1024 rows when it is set, else the host's cadence; either capped at 2 while the experts' prompt
/// scratch is active, which bounds how many layers' scratch the GPU holds at once.
pub fn prefillEvalEvery(host_every: u32, moe_scratch_on: bool, setting: i32, short: i32, rows: u32) u32 {
    if (setting >= 0) return @intCast(setting);
    if (short > 0 and rows <= 1024) {
        const v: u32 = @intCast(short);
        return if (moe_scratch_on) @min(v, 2) else v;
    }
    if (moe_scratch_on) return if (host_every > 0) @min(host_every, 2) else 2;
    return host_every;
}

fn stepGroupSplit() bool {
    return registry.fixedOn(.STEP_GROUP_SPLIT);
}

/// Whether a forward's eval points run as async evals, PREFILL_ASYNC's handle `lv` taken (its gate: a prompt chunk of 2
/// rows or more on NAX; every GPU without NAX, M1-M4, keeps main's synchronous eval points): on a Metal build with eval
/// points, else the handle's refusal.
pub fn prefillAsync(lv: anytype, eval_every: u32, metal: bool) bool {
    if (!metal) {
        lv.refused("not a Metal build");
        return false;
    }
    if (eval_every == 0) {
        lv.refused("the chunk has no eval points (EVAL_EVERY=0)");
        return false;
    }
    return true;
}

/// Evaluates the sliding KV views of visits `from_l..to_l_excl` (SLIDE_SUB_CAP's cadence flush, its handle taken).
fn flushSlideKvViews(r: *const run_mod.Run, cfg: *const config.Config, from_l: usize, to_l_excl: usize, h: ops.Array, s: mlx.mlx_stream, sync: bool) !void {
    const co = r.cache_ops orelse return;
    var vec = mlx.mlx_vector_array_new_value(h);
    defer _ = mlx.mlx_vector_array_free(vec);
    var rel_views: [64]abi.KvView = undefined;
    var n_rel: usize = 0;
    defer for (rel_views[0..n_rel]) |*vw| co.release(vw);
    if (r.eval_every > 0) {
        const n = cfg.cacheEntries();
        for (r.caches) |cache| for (0..n) |l| {
            const st = co.state(cache, @intCast(l), .conv);
            if (st.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, .{ .ctx = st.ctx });
        };
    }
    for (r.caches) |cache| {
        for (from_l..to_l_excl) |l| {
            if (cfg.global[cfg.visit(@intCast(l)).layer]) continue;
            var vw: abi.KvView = .{};
            if (co.view(cache, @intCast(l), .{ .ctx = s.ctx }, &vw).isOk()) {
                if (n_rel == rel_views.len) {
                    const flush_err = if (sync) mlx.mlx_eval(vec) else mlx.mlx_async_eval(vec);
                    if (flush_err != 0) {
                        co.release(&vw);
                        try mlx.check(flush_err);
                    }
                    for (rel_views[0..n_rel]) |*rel_vw| co.release(rel_vw);
                    n_rel = 0;
                    _ = mlx.mlx_vector_array_free(vec);
                    vec = mlx.mlx_vector_array_new();
                }
                if (vw.k.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, .{ .ctx = vw.k.ctx });
                if (vw.v.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, .{ .ctx = vw.v.ctx });
                rel_views[n_rel] = vw;
                n_rel += 1;
            }
        }
    }
    if (mlx.mlx_vector_array_size(vec) > 0) {
        if (sync) try mlx.check(mlx.mlx_eval(vec)) else try mlx.check(mlx.mlx_async_eval(vec));
    }
}

/// `Run.cadence`'s eval points as async evals of the same arrays (the stream and the conv states): the CPU builds the
/// next visits while the GPU runs these. The same graph, so the same values.
fn cadenceAsync(r: *const run_mod.Run, cfg: *const config.Config, layer: usize, n: usize, h: ops.Array, s: mlx.mlx_stream) !void {
    if (r.eval_every == 0 or ((layer + 1) % r.eval_every != 0 and layer + 1 != n)) return;
    var vec = mlx.mlx_vector_array_new_value(h);
    defer _ = mlx.mlx_vector_array_free(vec);
    var rel_views: [64]abi.KvView = undefined;
    var n_rel: usize = 0;
    defer if (r.cache_ops) |co| for (rel_views[0..n_rel]) |*vw| co.release(vw);
    if (r.cache_ops) |co| {
        for (r.caches) |cache| for (0..n) |l| {
            const st = co.state(cache, @intCast(l), .conv);
            if (st.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, .{ .ctx = st.ctx });
        };
        // SLIDE_SUB_CAP's cadence flush of the sliding KV views (its gate: a prompt chunk of 2048 rows or more with a
        // sliding ring).
        if (registry.take(.SLIDE_SUB_CAP)) |sub| {
            defer sub.served();
            const start = (layer / r.eval_every) * r.eval_every;
            for (r.caches) |cache| {
                for (start..@min(n, layer + 1)) |l| {
                    if (cfg.global[cfg.visit(@intCast(l)).layer]) continue;
                    var vw: abi.KvView = .{};
                    if (co.view(cache, @intCast(l), .{ .ctx = s.ctx }, &vw).isOk()) {
                        if (n_rel == rel_views.len) {
                            const flush_err = mlx.mlx_async_eval(vec);
                            if (flush_err != 0) {
                                co.release(&vw);
                                try mlx.check(flush_err);
                            }
                            for (rel_views[0..n_rel]) |*rel_vw| co.release(rel_vw);
                            n_rel = 0;
                            _ = mlx.mlx_vector_array_free(vec);
                            vec = mlx.mlx_vector_array_new();
                        }
                        if (vw.k.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, .{ .ctx = vw.k.ctx });
                        if (vw.v.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, .{ .ctx = vw.v.ctx });
                        rel_views[n_rel] = vw;
                        n_rel += 1;
                    }
                }
            }
        }
    }
    if (mlx.mlx_vector_array_size(vec) > 0) {
        try mlx.check(mlx.mlx_async_eval(vec));
    }
}

/// A load's settings refusal (`error.SettingsRefused`): the registry's text, which lives as long as the plugin.
var settings_refusal: []const u8 = "";

fn load(ctx: *const abi.LoadCtx, out: *abi.Verdict) callconv(.c) ?*anyopaque {
    return loadModel(ctx) catch |e| {
        out.* = if (e == error.SettingsRefused) abi.Verdict.named(.failed, settings_refusal) else .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
        if (e == error.SettingsRefused) log.err("[inkling2_hint8] {s}\n", .{settings_refusal});
        return null;
    };
}

/// The context the host asks the load to serve (0 = unknown or the model's largest), where the host's table has it.
fn servedContext(ctx: *const abi.LoadCtx) u64 {
    if (comptime @hasField(abi.LoadCtx, "served_context")) {
        if (ctx.size < @offsetOf(abi.LoadCtx, "served_context") + @sizeOf(u64)) return 0;
        return ctx.served_context;
    } else return 0;
}

/// What tensors are read with: the pack, what the model owns and the layer. Each read names the tensor twice: in
/// mlx-lm's layout, then as the release publishes it (`release`: thinkingmachines' own names under `model.llm`,
/// which mlx-lm renames at load). oMLX's oQ layout (`oq`) is read by mlx-lm's name, renamed.
const At = struct {
    r: *loader.Reader,
    o: *loader.Owned,
    layer: ?u32 = null,
    release: bool,
    /// oMLX's oQ layout: mlx-lm's tensors under `oqLeaf`'s names, the projections off one input stored joined along
    /// their rows, a looped layer's gates and message queries stacked under the layer.
    oq: bool = false,
    /// The dense attention projections, dynamic-conv projections, embedding and head as 8-bit affine at load
    /// (`MLX_SERVE_INKLING2_TRUNK_Q8=1`, opt-in; unset keeps them dense): MLX's quantize at group 64, the values
    /// `tests/convert_inkling2.py --bits 8` stores.
    q8: bool = false,

    /// `l` (unowned) as 8-bit affine when `q8` and it is dense, its dense handle released; else `l`.
    fn affine8(a: At, l: Linear) !Linear {
        if (!a.q8 or l.s.ctx != null or l.w.ctx == null) return l;
        q8_tensors += 1;
        return quant8(l, a.r.s);
    }

    fn name(a: At, buf: []u8, comptime leaf: []const u8, comptime rel: []const u8) ![]const u8 {
        if (a.release) return if (a.layer) |i| a.r.name(buf, "layers.{d}." ++ rel, .{i}) else a.r.name(buf, rel, .{});
        if (a.oq) {
            const short = comptime oqLeaf(leaf);
            return if (a.layer) |i| a.r.name(buf, "layers.{d}." ++ short, .{i}) else a.r.name(buf, short, .{});
        }
        return if (a.layer) |i| a.r.name(buf, "layers.{d}." ++ leaf, .{i}) else a.r.name(buf, leaf, .{});
    }

    fn need(a: At, comptime leaf: []const u8, comptime rel: []const u8) !Array {
        var buf: [256]u8 = undefined;
        const x = try a.r.need(try a.name(&buf, leaf, rel));
        errdefer _ = mlx.mlx_array_free(x);
        try a.o.own(x);
        return x;
    }

    /// The tensor evaluated as f32 and reshaped (null = as stored).
    fn float(a: At, comptime leaf: []const u8, comptime rel: []const u8, shape: ?[]const c_int) !Array {
        var buf: [256]u8 = undefined;
        const raw = try a.r.need(try a.name(&buf, leaf, rel));
        defer _ = mlx.mlx_array_free(raw);
        return a.owned32(raw, shape, 1);
    }

    /// A depth query (`rows` of them) as the forward holds it, `[hidden, rows]` f32 times hidden^-0.5: a layer's own
    /// tensor in mlx-lm's layout; entry `index` of `attn_res.<rel>`, or `attn_res.<rel>` itself (`index` null), in
    /// the release.
    fn query(a: At, comptime leaf: []const u8, comptime rel: []const u8, index: ?u32, rows: c_int, hidden: c_int) !Array {
        var buf: [256]u8 = undefined;
        const full = if (!a.release)
            try a.name(&buf, leaf, "")
        else if (index) |i|
            try a.r.name(&buf, "attn_res." ++ rel ++ ".{d}", .{i})
        else
            try a.r.name(&buf, "attn_res." ++ rel, .{});
        var g = ops.Graph.init(gpa, a.r.s);
        defer g.deinit();
        const raw = try g.adopt(try a.r.need(full));
        return a.depthQuery(&g, try g.reshape(try g.astype(raw, .float32), &.{ 1, rows, hidden }));
    }

    /// Queries `[N, rows, hidden]` f32 as `[N, hidden, rows]` times hidden^-0.5 (one array when N is 1).
    fn depthQuery(a: At, g: *ops.Graph, q: Array) !Array {
        const sh = ops.shape(q);
        const scaled = try g.mulScalar(try g.contiguous(try g.transpose(q, &.{ 0, 2, 1 })), 1.0 / @sqrt(@as(f32, @floatFromInt(sh[2]))));
        return a.keep(g, if (sh[0] == 1) try g.reshape(scaled, &.{ sh[2], sh[1] }) else scaled);
    }

    fn owned32(a: At, raw: Array, shape: ?[]const c_int, times: f32) !Array {
        var g = ops.Graph.init(gpa, a.r.s);
        defer g.deinit();
        var x = try g.astype(raw, .float32);
        if (shape) |sh| x = try g.reshape(x, sh);
        if (times != 1) x = try g.mulScalar(x, times);
        return a.keep(&g, x);
    }

    /// `x` evaluated, owned by the model.
    fn keep(a: At, g: *ops.Graph, x: Array) !Array {
        try ops.eval(x);
        const out = g.escape(x);
        errdefer _ = mlx.mlx_array_free(out);
        try a.o.own(out);
        return out;
    }

    /// A projection in the checkpoint's layout (`[out, in]` when dense).
    fn proj(a: At, comptime leaf: []const u8, comptime rel: []const u8, in_dim: u32) !Linear {
        const l = try a.projRaw(leaf, rel, in_dim);
        errdefer for ([_]Array{ l.w, l.s, l.b, l.bias }) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        try a.o.linear(l);
        return l;
    }

    /// The tensor with its axes permuted, evaluated.
    fn permuted(a: At, comptime leaf: []const u8, comptime rel: []const u8, axes: []const c_int) !Array {
        var buf: [256]u8 = undefined;
        const raw = try a.r.need(try a.name(&buf, leaf, rel));
        defer _ = mlx.mlx_array_free(raw);
        var g = ops.Graph.init(gpa, a.r.s);
        defer g.deinit();
        return a.keep(&g, try g.transpose(raw, axes));
    }

    /// A depthwise conv kernel `[C, K, 1]`; the release stores `[C, 1, K]`, oQ `[C, K]`.
    fn kernel(a: At, comptime leaf: []const u8, comptime rel: []const u8) !Array {
        if (a.release) return a.permuted(leaf, rel, &.{ 0, 2, 1 });
        if (!a.oq) return a.need(leaf, rel);
        var buf: [256]u8 = undefined;
        const raw = try a.r.need(try a.name(&buf, leaf, rel));
        defer _ = mlx.mlx_array_free(raw);
        var g = ops.Graph.init(gpa, a.r.s);
        defer g.deinit();
        const sh = ops.shape(raw);
        return a.keep(&g, try g.reshape(raw, &.{ sh[0], sh[1], 1 }));
    }

    /// Rows `[start, start + n)` of a projection, evaluated and unowned: a part of one oQ stores joined.
    fn rowsOf(a: At, l: Linear, start: c_int, n: c_int) !Linear {
        var g = ops.Graph.init(gpa, a.r.s);
        defer g.deinit();
        var out = l;
        out.w = .{};
        out.s = .{};
        out.b = .{};
        errdefer for ([_]Array{ out.w, out.s, out.b }) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        for ([_]Array{ l.w, l.s, l.b }, [_]*Array{ &out.w, &out.s, &out.b }) |src, dst| if (src.ctx != null) {
            const cut = try g.contiguous(try g.sliceAxis(src, 0, start, start + n));
            try ops.eval(cut);
            dst.* = g.escape(cut);
        };
        return out;
    }

    /// The projection oQ stores under `base` (mlx-lm's leaf), cut into parts of `widths` rows; `base`'s own handles
    /// are freed.
    fn cutRows(a: At, comptime base: []const u8, in_dim: u32, widths: []const c_int, parts: []const *Linear) !void {
        const whole = try a.projRaw(base, "", in_dim);
        defer for ([_]Array{ whole.w, whole.s, whole.b }) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        var total: c_int = 0;
        for (widths) |n| total += n;
        if (ops.shape(whole.w)[0] != total) return error.Inkling2PackLayoutUnknown;
        var done: usize = 0;
        errdefer for (parts[0..done]) |p| {
            for ([_]Array{ p.w, p.s, p.b }) |x| if (x.ctx != null) {
                _ = mlx.mlx_array_free(x);
            };
            p.* = .{};
        };
        var start: c_int = 0;
        for (parts, widths) |p, n| {
            p.* = try a.rowsOf(whole, start, n);
            done += 1;
            start += n;
        }
    }

    /// A projection the caller owns once it has tried a join.
    fn projRaw(a: At, comptime leaf: []const u8, comptime rel: []const u8, in_dim: u32) !Linear {
        var buf: [256]u8 = undefined;
        return a.affine8(try a.r.tableAt(try a.name(&buf, leaf, rel), in_dim));
    }

    /// Dense projections off one input joined along their rows: the parts become row views of the joined weight, as
    /// `loader.join` leaves a quantized group.
    fn joinRows(a: At, parts: []const *Linear) !b.linear.Joined {
        var g = ops.Graph.init(gpa, a.r.s);
        defer g.deinit();
        var ws: [4]Array = undefined;
        var j: b.linear.Joined = .{};
        for (parts, 0..) |p, i| {
            ws[i] = p.w;
            j.widths[i] = ops.shape(p.w)[0];
        }
        j.lin = .{ .w = try a.keep(&g, try g.contiguous(try g.concat(ws[0..parts.len], 0))) };
        var start: c_int = 0;
        for (parts, j.widths[0..parts.len]) |p, n| {
            const view = try g.sliceAxis(j.lin.w, 0, start, start + n);
            _ = mlx.mlx_array_free(p.w);
            p.w = g.escape(view);
            start += n;
        }
        return j;
    }

    /// `loader.join` with zero rows behind the parts up to a multiple of 64: the tensor unit's quantized matmul kernels
    /// take an output width of whole tiles only, and a verify's rows fell to a slow lane without them. `widths` name
    /// the parts alone, so a reader never slices the pad.
    fn joinQuant(a: At, parts: []const *Linear) !b.linear.Joined {
        const q0 = parts[0].*;
        for (parts) |p| if (p.s.ctx == null or p.mode == .gguf or p.bits != q0.bits or p.group_size != q0.group_size or p.mode != q0.mode or (p.b.ctx == null) != (q0.b.ctx == null) or ops.dtype(p.w) != ops.dtype(q0.w) or ops.dtype(p.s) != ops.dtype(q0.s)) {
            return loader.join(a.o, parts, a.r.s);
        };
        var g = ops.Graph.init(gpa, a.r.s);
        defer g.deinit();
        var triples: [3][5]Array = undefined;
        var j: b.linear.Joined = .{};
        var sum: c_int = 0;
        for (parts, 0..) |p, i| {
            triples[0][i] = p.w;
            triples[1][i] = p.s;
            triples[2][i] = p.b;
            j.widths[i] = ops.shape(p.w)[0];
            sum += j.widths[i];
        }
        const pad = @rem(64 - @rem(sum, 64), 64);
        var count = parts.len;
        if (pad > 0) {
            for (&triples, [_]Array{ q0.w, q0.s, q0.b }) |*t, like| if (like.ctx != null) {
                t[count] = try g.zeros(&.{ pad, ops.shape(like)[1] }, ops.dtype(like));
            };
            count += 1;
        }
        var fused: [3]Array = @splat(.{});
        for (&fused, &triples, [_]Array{ q0.w, q0.s, q0.b }) |*f, *t, like| {
            if (like.ctx != null) f.* = try a.keep(&g, try g.contiguous(try g.concat(t[0..count], 0)));
        }
        var start: c_int = 0;
        for (parts, j.widths[0..parts.len]) |p, n| {
            for ([_]*Array{ &p.w, &p.s, &p.b }, fused) |x, f| if (f.ctx != null) {
                const view = try g.sliceAxis(f, 0, start, start + n);
                _ = mlx.mlx_array_free(x.*);
                x.* = g.escape(view);
            };
            start += n;
        }
        j.lin = .{ .w = fused[0], .s = fused[1], .b = fused[2], .bits = q0.bits, .group_size = q0.group_size, .mode = q0.mode };
        return j;
    }

    /// Six quantized projections `[k, v, q, gate, r, sink]` joined in one 64-row-aligned buffer so `join_qkv`,
    /// `join_kv` (`[0..kv_rows]`) and `join_q` (`[kv_rows..total]`) share storage with zero extra memory when
    /// `kv_rows` is already a multiple of 64.
    fn joinQuant6(a: At, parts: [6]*Linear) !?struct { qkv: layers.Joined6, kv: b.linear.Joined, q: b.linear.Joined } {
        const q0 = parts[0].*;
        for (parts) |p| if (p.s.ctx == null or p.mode == .gguf or p.bits != q0.bits or p.group_size != q0.group_size or p.mode != q0.mode or (p.b.ctx == null) != (q0.b.ctx == null) or ops.dtype(p.w) != ops.dtype(q0.w) or ops.dtype(p.s) != ops.dtype(q0.s)) {
            return null;
        };
        const kv_rows = ops.shape(parts[0].w)[0] + ops.shape(parts[1].w)[0];
        if (@rem(kv_rows, 64) != 0) return null;
        var g = ops.Graph.init(gpa, a.r.s);
        defer g.deinit();
        var triples: [3][7]Array = undefined;
        var j6: layers.Joined6 = .{};
        var sum: c_int = 0;
        for (parts, 0..) |p, i| {
            triples[0][i] = p.w;
            triples[1][i] = p.s;
            triples[2][i] = p.b;
            j6.widths[i] = ops.shape(p.w)[0];
            sum += j6.widths[i];
        }
        const pad = @rem(64 - @rem(sum, 64), 64);
        var count: usize = 6;
        if (pad > 0) {
            for (&triples, [_]Array{ q0.w, q0.s, q0.b }) |*t, like| if (like.ctx != null) {
                t[count] = try g.zeros(&.{ pad, ops.shape(like)[1] }, ops.dtype(like));
            };
            count += 1;
        }
        var fused: [3]Array = @splat(.{});
        for (&fused, &triples, [_]Array{ q0.w, q0.s, q0.b }) |*f, *t, like| {
            if (like.ctx != null) f.* = try a.keep(&g, try g.contiguous(try g.concat(t[0..count], 0)));
        }
        const total = sum + pad;
        var start: c_int = 0;
        for (parts, j6.widths) |p, n| {
            for ([_]*Array{ &p.w, &p.s, &p.b }, fused) |x, f| if (f.ctx != null) {
                const view = try g.sliceAxis(f, 0, start, start + n);
                _ = mlx.mlx_array_free(x.*);
                x.* = g.escape(view);
            };
            start += n;
        }
        j6.lin = .{ .w = fused[0], .s = fused[1], .b = fused[2], .bits = q0.bits, .group_size = q0.group_size, .mode = q0.mode };
        var jkv: b.linear.Joined = .{ .widths = .{ j6.widths[0], j6.widths[1], 0, 0 } };
        var jq: b.linear.Joined = .{ .widths = .{ j6.widths[2], j6.widths[3], j6.widths[4], j6.widths[5] } };
        jkv.lin = .{ .bits = q0.bits, .group_size = q0.group_size, .mode = q0.mode };
        jq.lin = .{ .bits = q0.bits, .group_size = q0.group_size, .mode = q0.mode };
        for ([_]*Array{ &jkv.lin.w, &jkv.lin.s, &jkv.lin.b }, [_]*Array{ &jq.lin.w, &jq.lin.s, &jq.lin.b }, fused) |kvd, qd, f| {
            if (f.ctx != null) {
                kvd.* = try a.keep(&g, try g.sliceAxis(f, 0, 0, kv_rows));
                qd.* = try a.keep(&g, try g.sliceAxis(f, 0, kv_rows, total));
            }
        }
        return .{ .qkv = j6, .kv = jkv, .q = jq };
    }

    /// `cut`: a global layer's kernel projection where the pack stores it behind the k or v projection's rows (oQ).
    /// `proj_at` owns any retained raw `proj` (`tmp_at` when streaming-converted to `hint8_rf`, `a` otherwise).
    fn conv(a: At, proj_at: At, comptime x: []const u8, global: bool, hidden: u32, cut: ?Linear) !layers.Conv {
        const leaf = "self_attn." ++ x ++ "_sconv";
        const rel = "attn." ++ x ++ "_sconv";
        if (!global) return .{ .static = try a.kernel(leaf ++ ".conv1d.weight", rel ++ ".weight") };
        return .{
            .dynamic = .{
                .static = try a.need(leaf ++ ".static_weight", rel ++ ".static_w"),
                // The release's is a bare `[out, in]` tensor, with no `.weight` leaf for the format to find.
                .proj = if (cut) |l| l else if (proj_at.release) blk: {
                    var buf: [256]u8 = undefined;
                    const base = try proj_at.name(&buf, "", rel ++ ".weight_proj");
                    // A hint8-rf pack stores the bare tensor's int8 copy as `<name>.weight` and `<name>.scales`.
                    if (try proj_at.r.rfTensor(base, .linear, 256)) |t| {
                        const l: Linear = .{ .w = t.w, .s = t.s, .pack_rf = true };
                        try proj_at.o.linear(l);
                        break :blk l;
                    }
                    const l = try proj_at.affine8(.{ .w = try proj_at.r.need(base) });
                    try proj_at.o.linear(l);
                    break :blk l;
                } else try proj_at.proj(leaf ++ ".weight_proj", "", hidden),
            },
        };
    }

    /// The release's per-expert multiplier on a bank's output: its amax over its outer denominator, in the converter's
    /// order of operations, so both layouts hold the same multiplier bit for bit. `scale` keeps its value when absent.
    fn releaseScale(a: At, scale_owned: *loader.Owned, comptime rel: []const u8, scale: *Array) !void {
        var buf: [256]u8 = undefined;
        var g = ops.Graph.init(gpa, a.r.s);
        defer g.deinit();
        const sc_at: At = .{ .r = a.r, .o = scale_owned, .layer = a.layer, .release = a.release, .oq = a.oq, .q8 = false };
        const amax = try a.r.share(try a.name(&buf, "", rel ++ "_weight_amax"));
        if (amax.ctx == null) return;
        const den = try g.adopt(try a.r.need(try a.name(&buf, "", rel ++ "_weight_outer_scale_denominator")));
        const global = try g.mul(try g.astype(try g.adopt(amax), .float32), try g.div(try g.scalar(nvfp4_global_unit, .float32), try g.astype(den, .float32)));
        scale.* = try sc_at.keep(&g, try g.mulScalar(global, 1.0 / nvfp4_global_unit));
    }

    /// A GGUF bank's per-expert multiplier on its output, whatever its layout (sdk/quant/gguf/arch/inkling2.zig).
    fn expertScale(a: At, scale_owned: *loader.Owned, comptime leaf: []const u8, scale: *Array) !void {
        var buf: [256]u8 = undefined;
        const sc_at: At = .{ .r = a.r, .o = scale_owned, .layer = a.layer, .release = a.release, .oq = a.oq, .q8 = false };
        const es = try a.r.share(try a.name(&buf, leaf ++ ".expert_scale", ""));
        if (es.ctx == null) return;
        defer _ = mlx.mlx_array_free(es);
        scale.* = try sc_at.owned32(es, null, 1.0);
    }

    /// mlx-lm's NVFP4 bank's global scale.
    fn globalScale(a: At, scale_owned: *loader.Owned, comptime leaf: []const u8, scale: *Array) !void {
        var buf: [256]u8 = undefined;
        const sc_at: At = .{ .r = a.r, .o = scale_owned, .layer = a.layer, .release = a.release, .oq = a.oq, .q8 = false };
        const gs = try a.r.share(try a.name(&buf, leaf ++ ".global_scale", ""));
        if (gs.ctx == null) return;
        defer _ = mlx.mlx_array_free(gs);
        scale.* = try sc_at.owned32(gs, null, 1.0 / nvfp4_global_unit);
    }

    /// This layer's bank as a `hint8-rf` pack's int8 RF bank (I8 [E, N, K], F32 [E, N], h `h`; the reader checks it),
    /// owned by `owner`, with the per-expert multiplier the pack keeps beside it in `scale` (the source's tensors, as
    /// `bank` reads them); null when the pack holds the source's bank there.
    fn rfBank(a: At, owner: *loader.Owned, scale_owned: *loader.Owned, comptime leaf: []const u8, comptime rel: []const u8, h: c_int, scale: *Array) !?layers.I8Bank {
        var buf: [256]u8 = undefined;
        const t = (try a.r.rfTensor(try a.name(&buf, leaf, rel), .bank, @intCast(h))) orelse return null;
        try owner.own(t.w);
        try owner.own(t.s);
        if (a.release) try a.releaseScale(scale_owned, rel, scale) else {
            try a.expertScale(scale_owned, leaf, scale);
            try a.globalScale(scale_owned, leaf, scale);
        }
        return .{ .q = t.w, .s = t.s };
    }

    /// An expert bank `[E, out, in]`. `a.o` owns the bank tensors; `scale_owned` owns any per-expert global multiplier.
    fn bank(a: At, scale_owned: *loader.Owned, comptime leaf: []const u8, comptime rel: []const u8, in_dim: u32, scale: *Array) !b.moe.Bank {
        var buf: [256]u8 = undefined;
        var g = ops.Graph.init(gpa, a.r.s);
        defer g.deinit();
        var w: Array = undefined;
        var scales: Array = undefined;
        if (a.release) {
            const raw_w = try g.adopt(try a.r.need(try a.name(&buf, "", rel ++ "_weight")));
            const raw_s = try g.adopt(try a.r.need(try a.name(&buf, "", rel ++ "_weight_scale")));
            w = try a.keep(&g, try g.call(mlx.mlx_view, .{ raw_w, .uint32 }));
            scales = try a.keep(&g, try g.call(mlx.mlx_view, .{ raw_s, .uint8 }));
            try a.releaseScale(scale_owned, rel, scale);
        } else {
            try a.expertScale(scale_owned, leaf, scale);
            scales = try a.r.share(try a.name(&buf, leaf ++ ".scales", ""));
            var sc_owned = false;
            errdefer if (!sc_owned and scales.ctx != null) {
                _ = mlx.mlx_array_free(scales);
            };
            if (scales.ctx == null or mlx.mlx_array_dtype(scales) != .uint8) {
                _ = mlx.mlx_array_free(scales);
                sc_owned = true;
                const bk = try a.r.bank(try a.name(&buf, leaf, ""), in_dim);
                errdefer for ([_]Array{ bk.w, bk.s, bk.b }) |x| if (x.ctx != null) {
                    _ = mlx.mlx_array_free(x);
                };
                try a.o.linear(.{ .w = bk.w, .s = bk.s, .b = bk.b });
                return bk;
            }
            try a.o.own(scales);
            sc_owned = true;
            w = try a.need(leaf ++ ".weight", "");
            try a.globalScale(scale_owned, leaf, scale);
        }
        const bits = @as(u32, @intCast(ops.shape(w)[2])) * 32 / in_dim;
        const group = in_dim / @as(u32, @intCast(ops.shape(scales)[2]));
        var bk: b.moe.Bank = .{ .w = w, .s = scales, .qp = .{ .bits = bits, .group_size = group } };
        bk.qp.mode = if (bits == 4 and group == 16) .nvfp4 else if (bits == 4 and group == 32) .mxfp4 else if (bits == 8 and group == 32) .mxfp8 else return error.Inkling2ExpertQuantLayout;
        return bk;
    }

    /// A looped layer's four message gates, stacked.
    fn gates(a: At) !layers.Gates {
        var buf: [256]u8 = undefined;
        var g = ops.Graph.init(gpa, a.r.s);
        defer g.deinit();
        if (a.oq) {
            // `loop_down` [4, 2, D, rank] and `loop_gain_forget` [4, rank, 2 D]: the message gate's columns, then the
            // forget gate's. oQ widens the down projection to f32; it is held at the pack's float width, as mlx-lm's
            // layout holds it, so both serve the same text.
            const norm = try g.adopt(try a.r.need(try a.name(&buf, "post_attention_layernorm.weight", "")));
            const down = try g.astype(try g.adopt(try a.r.need(try a.name(&buf, "loop_down", ""))), ops.dtype(norm));
            const both = try g.adopt(try a.r.need(try a.name(&buf, "loop_gain_forget", "")));
            const sh = ops.shape(down);
            const d = sh[2];
            return .{
                .down = try a.keep(&g, try g.reshape(try g.contiguous(try g.transpose(down, &.{ 0, 3, 1, 2 })), &.{ sh[0], sh[3], 2 * d })),
                .forget = try a.keep(&g, try g.contiguous(try g.transpose(try g.sliceAxis(both, 2, d, 2 * d), &.{ 0, 2, 1 }))),
                .message = try a.keep(&g, try g.contiguous(try g.transpose(try g.sliceAxis(both, 2, 0, d), &.{ 0, 2, 1 }))),
            };
        }
        var down: [4]Array = undefined;
        var forget: [4]Array = undefined;
        var message: [4]Array = undefined;
        inline for (.{ "q", "k", "v", "mlp" }, .{ "attn", "k", "v", "mlp" }, 0..) |x, rel, i| {
            const leaf = x ++ "_message_gate";
            const ctl = "controllers." ++ rel;
            down[i] = try g.expandDims(try g.adopt(try a.r.need(try a.name(&buf, leaf ++ ".down_proj.weight", ctl ++ ".down_weight"))), 0);
            forget[i] = try g.expandDims(try g.adopt(try a.r.need(try a.name(&buf, leaf ++ ".forget_gate_proj.weight", ctl ++ ".forget_weight"))), 0);
            message[i] = try g.expandDims(try g.adopt(try a.r.need(try a.name(&buf, leaf ++ ".message_gate_proj.weight", ctl ++ ".gain_weight"))), 0);
        }
        return .{ .down = try a.keep(&g, try g.concat(&down, 0)), .forget = try a.keep(&g, try g.concat(&forget, 0)), .message = try a.keep(&g, try g.concat(&message, 0)) };
    }

    /// Looped layer `index`'s q, k, v and mlp message queries as a depth query `[hidden, 4]`; the release holds
    /// `[query, mlp]` and `[key, value]` rows per looped layer in two tensors.
    fn messageQuery(at: At, core: c_int, hidden: c_int, index: c_int) !Array {
        // The queries are the model's, not a layer's.
        const a: At = .{ .r = at.r, .o = at.o, .release = at.release, .oq = at.oq };
        var buf: [256]u8 = undefined;
        var g = ops.Graph.init(gpa, a.r.s);
        defer g.deinit();
        if (a.oq) {
            // oQ keeps a looped layer's four rows under the layer.
            const raw = try g.adopt(try at.r.need(try at.name(&buf, "loop_message.query", "")));
            return a.depthQuery(&g, try g.reshape(try g.astype(raw, .float32), &.{ 1, 4, hidden }));
        }
        if (!a.release) {
            const raw = try g.adopt(try a.r.need(try a.name(&buf, "message_input.query", "")));
            return a.depthQuery(&g, try g.sliceAxis(try g.reshape(try g.astype(raw, .float32), &.{ core, 4, hidden }), 0, index, index + 1));
        }
        var parts: [2]Array = undefined;
        inline for (.{ "middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries" }, &parts) |leaf, *p| {
            const raw = try g.adopt(try a.r.need(try a.name(&buf, "", leaf)));
            p.* = try g.sliceAxis(try g.reshape(try g.astype(raw, .float32), &.{ core, 2, hidden }), 0, index, index + 1);
        }
        return a.depthQuery(&g, try g.concat(&.{ try g.sliceAxis(parts[0], 1, 0, 1), parts[1], try g.sliceAxis(parts[0], 1, 1, 2) }, 1));
    }
};

/// mlx-lm's leaf as oMLX's oQ layout names it: the renamed stem, the rest of the leaf kept.
fn oqLeaf(comptime leaf: []const u8) []const u8 {
    const renames = .{
        .{ "embed_tokens", "embed" },
        .{ "attention_input.query", "attn_input.query" },
        .{ "input_layernorm", "attn_norm" },
        .{ "q_input_layernorm", "q_input_norm" },
        .{ "k_input_layernorm", "k_input_norm" },
        .{ "v_input_layernorm", "v_input_norm" },
        .{ "post_attention_layernorm", "mlp_norm" },
        .{ "post_attention_convolution.conv1d.weight", "attn_conv" },
        .{ "post_mlp_convolution.conv1d.weight", "mlp_conv" },
        .{ "self_attn.k_sconv.conv1d.weight", "attn.k_conv" },
        .{ "self_attn.v_sconv.conv1d.weight", "attn.v_conv" },
        .{ "self_attn.k_sconv.static_weight", "attn.k_static" },
        .{ "self_attn.v_sconv.static_weight", "attn.v_static" },
        .{ "self_attn.q_l2_clip.scale", "attn.q_scale" },
        .{ "self_attn.rel_l2_clip.scale", "attn.r_scale" },
        .{ "self_attn.rel_logits_proj.proj", "attn.rel_proj" },
        .{ "self_attn.", "attn." },
        .{ "mlp.gate.weight", "mlp.router_weight" },
        .{ "mlp.gate.e_score_correction_bias", "mlp.router_bias" },
        .{ "mlp.experts.gate_up_proj", "mlp.experts.w13" },
        .{ "mlp.experts.down_proj", "mlp.experts.w2" },
    };
    inline for (renames) |r| {
        if (std.mem.startsWith(u8, leaf, r[0])) return r[1] ++ leaf[r[0].len..];
    }
    return leaf;
}

/// The facts the plan decides on for a load of `ctx` on stream `s` (the load's, and the pack writer's).
fn planFacts(ctx: *const abi.LoadCtx, s: mlx.mlx_stream) !load_plan.Facts {
    const c = config.of(ctx.parsed);
    const model_settings = switch (registry.resolveModel(ctx.settings_json.slice())) {
        .ok => |ms| ms,
        .refused => |why| {
            settings_refusal = why;
            return error.SettingsRefused;
        },
    };
    return .{
        .nax = verifyQmmNaxAvailable() and device.naxAvailable(),
        .gpu = mlx.streamIsGpu(s),
        .accel = model_settings.accel,
        .drafts = draftsOn(device.deviceGeneration().gen, config.fusedOn(&c.settings)),
        .darwin = @import("builtin").os.tag.isDarwin(),
    };
}

fn loadModel(ctx: *const abi.LoadCtx) !*Loaded {
    const c = config.of(ctx.parsed);
    registry.log_fn = &logLine;
    // Each layout by its embedding's name: mlx-lm's, the release's, oMLX's oQ.
    const layouts = [_]struct { prefix: []const u8, probe: []const u8, release: bool = false, oq: bool = false }{
        .{ .prefix = "model.language_model", .probe = "embed_tokens.weight" },
        .{ .prefix = "model.llm", .probe = "embed.weight", .release = true },
        .{ .prefix = "model", .probe = "embed.weight", .oq = true },
    };
    var release = false;
    var oq = false;
    var r = for (layouts) |l| {
        release = l.release;
        oq = l.oq;
        break loader.Reader.open(ctx, c.block_json, &.{l.prefix}, l.probe) catch |e| switch (e) {
            error.MissingWeight => continue,
            else => return e,
        };
    } else return error.Inkling2PackLayoutUnknown;
    defer r.close();
    // What this load builds and serves: the one plan the bill (`billFacts`, `billExtraBytes`) also sums.
    const facts = try planFacts(ctx, r.s);
    const plan = load_plan.Load.decide(c, facts);
    // A hint8-rf pack: its HINT8-RF tensors are read as they are (the reader checks each), on the plan that serves it.
    r.rf = if (c.hint8_rf) |*mk| mk else null;
    if (plan.packRefusal(c)) |why| {
        settings_refusal = why;
        return error.SettingsRefused;
    }
    const m = try gpa.create(Loaded);
    errdefer gpa.destroy(m);
    const empty_body: layers.Body = .{ .cfg = c.*, .layers = &.{}, .final_query = .{}, .ones = .{}, .ones_head = .{} };
    m.* = .{ .base = .{
        .weights = .{
            .embed = .{ .table = .{}, .hidden = @intCast(c.hidden_size), .act = .bfloat16 },
            .embed_norm = .{},
            .final_norm = .{},
            .head = .{ .weight = .{ .linear = .{} }, .vocab = 0, .softcap = 1.0 },
            .body = empty_body,
        },
        .shared = bases.Shared.init(c.rms_norm_eps, c.rms_norm_eps),
        .a = gpa,
        .s = r.s,
        .placeholders = ctx.parsed.placeholder_ids,
    }, .plan = plan };
    m.kstore.bytes_per_key = load_plan.kcacheBytesPerKey(c);
    // One load at a time: the parse's settings, the plan's facts and this load's record become the serving ones; a
    // second concurrent load is refused by name.
    if (registry.install(&c.settings, withKernels(plan.loadFacts(c, facts, servedContext(ctx), plan.drafter != .none)), &m.record)) |why| {
        settings_refusal = why;
        return error.SettingsRefused;
    }
    errdefer registry.uninstall();
    load_plan.serve(plan);
    errdefer load_plan.serve(null);
    errdefer m.release();
    m.layers = try gpa.alloc(layers.Layer, c.num_hidden_layers);
    const empty_bank: @import("mlx_serve").bases.blocks.moe.Bank = .{
        .w = .{},
        .qp = .{ .bits = 0, .group_size = 0, .mode = .affine },
    };
    const empty_layer: layers.Layer = .{
        .global = false,
        .boundary = false,
        .mlp_query = .{},
        .in_norm = .{ .{}, .{}, .{} },
        .q_scale = .{},
        .rel_scale = .{},
        .rel_proj = .{},
        .rel_proj_rev = .{},
        .k_conv = .{ .static = .{} },
        .v_conv = .{ .static = .{} },
        .attn_conv = .{},
        .mlp_conv = .{},
        .post_norm = .{},
        .router = .{},
        .router_bias = .{},
        .experts = .{ .packed_bank = .{ .gate_up = empty_bank, .down = empty_bank } },
    };
    for (m.layers) |*L| L.* = empty_layer;
    const pf = plan.pf;
    if (pf.inert) |why| log.info("[inkling2] int8 accelerator inert (level={d}): {s}; the exact path serves\n", .{ pf.level, why });
    const native_trunk = plan.native_trunk;
    const native_moe = plan.native_moe;
    const native_head = plan.head == .native_rf;
    const draft_bits_eff: u32 = plan.dflash_bits;
    const use_native_dflash = plan.dflash_mode == .cached;
    const q8 = plan.trunk_q8;
    var dir_buf: [512]u8 = undefined;
    q8_tensors = 0;
    // Each layer as the plan lists it; `built` measures what the load made against what the plan priced.
    var built: load_plan.Built = .{};
    var moe_rf_layers: u32 = 0;
    for (m.layers, 0..) |*L, i| {
        L.* = try loadLayer(.{ .r = &r, .o = &m.owned, .layer = @intCast(i), .release = release, .oq = oq, .q8 = q8 }, c, @intCast(i), &plan, &built);
        if (L.experts == .hint8_rf) moe_rf_layers += 1;
        if (native_trunk or native_moe) _ = mlx.mlx_clear_cache();
    }
    if (!native_trunk) switch (pf.trunk) {
        .none => {},
        .pf_int8 => try pf_int8.trunkLoad(&m.owned, r.s, c, m.layers, pf),
        .hint8_cached => _ = try hint8_trunk.loadCachedTrunk(r.s, m.layers),
    };
    if (!native_moe and pf.experts) try experts_i8.loadCopies(&m.owned, r.s, c, m.layers, pf.level);
    // What the load built against the plan: a bank of another format, another count, or more bytes refuses the load.
    if (plan.checkBuilt(&built)) |why| {
        settings_refusal = why;
        return error.SettingsRefused;
    }
    log.info("[inkling2_hint8] native single-copy HINT8: trunk={any} moe_rf={d}/{d} (widened {d} of WIDEN_NONCORE={d}, converted {d}) head={any} dflash={any} extra_mb={d:.1} (built; the plan priced {d:.1} and a {d:.1} MB peak)\n", .{ native_trunk, moe_rf_layers, c.num_hidden_layers, built.widened, plan.widen_noncore, built.converted, native_head, use_native_dflash, @as(f64, @floatFromInt(built.total())) / 1e6, @as(f64, @floatFromInt(plan.extraBytes())) / 1e6, @as(f64, @floatFromInt(plan.peakBytes())) / 1e6 });
    if (plan.scratch.at_load) {
        const all_noncore = plan.scratch.convertsAll();
        const from_l: u32 = if (all_noncore) 0 else c.core_start;
        const to_l: u32 = if (all_noncore) @intCast(m.layers.len) else c.core_end;
        experts_i8.prebuildCoreScratchRangeSync(r.s, c, m.layers, from_l, to_l, 4096, .bfloat16);
        log.info("[inkling2_hint8] preconv=load materialized scratch layers {d}..{d}\n", .{ from_l, to_l });
    }

    const at: At = .{ .r = &r, .o = &m.owned, .release = release, .oq = oq, .q8 = q8 };
    const hidden: c_int = @intCast(c.hidden_size);
    var nb: [256]u8 = undefined;
    const embed = try r.tableAt(try at.name(&nb, "embed_tokens", "embed"), c.hidden_size);
    {
        errdefer for ([_]Array{ embed.w, embed.s, embed.b, embed.bias }) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        try m.owned.linear(embed);
    }
    const embed_weight: b.embed.TableEmbed.Weights = .{ .table = embed, .hidden = hidden, .act = .bfloat16 };
    var head_committed = false;
    var head_weight: layers.HeadWeight = if (native_head) blk_hd: {
        const raw_head = try r.tableAt(if (release) try at.name(&nb, "", "unembed") else "lm_head", c.hidden_size);
        defer for ([_]Array{ raw_head.w, raw_head.s, raw_head.b }) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        const rf = (try hint8_trunk.quantizeLinearRfPadded(&raw_head, r.s)) orelse return error.Inkling2UnsupportedLayout;
        _ = mlx.mlx_clear_cache();
        break :blk_hd .{ .hint8_rf = rf };
    } else blk_lin: {
        const head = try at.affine8(try r.tableAt(if (release) try at.name(&nb, "", "unembed") else "lm_head", c.hidden_size));
        errdefer for ([_]Array{ head.w, head.s, head.b, head.bias }) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        try m.owned.linear(head);
        break :blk_lin .{ .linear = head };
    };
    errdefer if (!head_committed) switch (head_weight) {
        .hint8_rf => |*rf| rf.deinit(),
        .linear => {},
    };
    if (q8) log.info("[inkling2] trunk_q8 engaged: {d} dense tensors at 8-bit affine, group {d}\n", .{ q8_tensors, q8_group });
    var ones: [2]Array = undefined;
    for (&ones, [_]c_int{ hidden, @intCast(c.head_dim) }) |*x, n| {
        x.* = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(x.*);
        try mlx.check(mlx.mlx_ones(x, &[_]c_int{n}, 1, .float32, r.s));
        try m.owned.own(x.*);
    }
    var consts_g = ops.Graph.init(gpa, r.s);
    defer consts_g.deinit();
    const kt: c_int = @intCast(c.sconv_kernel);
    const cs_static: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(kt + 1)));
    const cs_dyn: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(2 * kt + 1)));
    const attn_sc: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
    const consts: layers.Consts = .{
        .eps = try at.keep(&consts_g, try consts_g.fromSlice(f32, &.{c.rms_norm_eps}, &.{1})),
        .caps = try at.keep(&consts_g, try consts_g.fromSlice(f32, &.{ 1.0 / c.gate_softcap, c.gate_softcap, 1.0 / c.up_softcap, c.up_softcap }, &.{4})),
        .route_scale = try at.keep(&consts_g, try consts_g.fromSlice(f32, &.{c.route_scale}, &.{1})),
        .conv_scale = try at.keep(&consts_g, try consts_g.fromSlice(f32, &.{cs_static}, &.{1})),
        .mid_pr = try at.keep(&consts_g, try consts_g.fromSlice(f32, &.{ cs_static, c.rms_norm_eps }, &.{2})),
        .prep_pr_static = try at.keep(&consts_g, try consts_g.fromSlice(f32, &.{ c.qk_clip, c.rel_clip, c.rms_norm_eps, 1.0, cs_static, 0.0 }, &.{6})),
        .prep_pr_dyn = try at.keep(&consts_g, try consts_g.fromSlice(f32, &.{ c.qk_clip, c.rel_clip, c.rms_norm_eps, 1.0, cs_dyn, 0.0 }, &.{6})),
        .attn_scale = try at.keep(&consts_g, try consts_g.scalar(attn_sc, .float32)),
        .rel_params = try at.keep(&consts_g, try consts_g.fromSlice(f32, &.{ attn_sc, c.log_alpha }, &.{2})),
        .zero_i32 = try at.keep(&consts_g, try consts_g.zeros(&.{1}, .int32)),
        .zero_tmeta = try at.keep(&consts_g, try consts_g.zeros(&.{ 1, 2 }, .int32)),
    };
    m.base.weights = .{
        .embed = embed_weight,
        .embed_norm = try at.need("embed_norm.weight", "embed_norm.weight"),
        .final_norm = try at.need("norm.weight", "norm.weight"),
        .head = .{ .weight = head_weight, .vocab = @intCast(c.unpadded_vocab_size), .softcap = c.logit_softcap },
        .body = .{
            .cfg = c.*,
            .layers = m.layers,
            .final_query = try at.query("final_input.query", "output_query", null, 1, hidden),
            .ones = ones[0],
            .ones_head = ones[1],
            .consts = consts,
        },
    };
    head_committed = true;
    // The forward's components read the served modes from the serving plan (`load_plan.serving`), never a request
    // that did not serve.
    if (c.vision) |v| {
        if (try vision.Tower.load(ctx, v, c.block_json)) |tw| {
            var tow = tw;
            tow.h8_mode = plan.vision_mode;
            m.tower = tow;
        }
    }
    const drafts_on = facts.drafts;
    if (drafts_on and c.dflash2 != null) {
        const dc = c.dflash2.?;
        var dir: [std.fs.max_path_bytes]u8 = undefined;
        const d = try dflash2.Drafter.load(try std.fmt.bufPrint(&dir, "{s}/{s}", .{ ctx.model_dir.slice(), config.dflash2_dir }), dc, c.hidden_size, &m.base.weights.head.weight, r.s, draft_bits_eff, use_native_dflash);
        d.h8_mode = plan.dflash_mode;
        m.drafter2 = d;
        log.info("[inkling2] drafter: dflash2 ({s}, hint8_rf={any}, bits={d})\n", .{ config.dflash2_dir, use_native_dflash, draft_bits_eff });
        // The mask token's row as the anchor's: through the table, then its norm.
        var g = ops.Graph.init(gpa, r.s);
        defer g.deinit();
        const pos = [_]u32{0};
        const run: run_mod.Run = .{ .mode = .decode, .rows = 1, .positions = &pos };
        var cx = run.ctx(&g, &m.base.shared);
        const ids = try g.fromSlice(i32, &.{@intCast(dc.mask_id)}, &.{ 1, 1 });
        try d.setMask(&g, try g.rmsNorm(try b.embed.TableEmbed.forward(&m.base.weights.embed, &cx, ids), m.base.weights.embed_norm, c.rms_norm_eps));
        m.tap_visits = dc.taps;
        m.spec = .{ .visits = m.tap_visits[0 .. dc.tap_count - 1], .keep = @intCast(dc.window - 1) };
        m.base.weights.spec = &m.spec;
    } else if (drafts_on) if (c.draft) |dc| if (try draft.Drafter.load(ctx, dc, c.hidden_size, &m.base.weights.head.weight.linear, r.s, draft_bits, plan.markov_q8)) |d| {
        m.drafter = d;
        log.info("[inkling2] drafter: the bundled mtp head\n", .{});
        m.tap_visits = dc.taps;
        m.spec = .{ .visits = m.tap_visits[0 .. dc.tap_count - 1], .keep = @intCast(dc.window - 1) };
        if (dc.fullBytesPerToken() > 0) m.spec.full = d;
        m.base.weights.spec = &m.spec;
    };
    // What served against what was asked: a value set in the environment that does not serve refuses the load; the
    // one settings line is printed from the comparison.
    {
        var served_buf: [24]registry.Served = undefined;
        const served = plan.served(c, facts, m.tower != null, m.drafter != null, &built, &served_buf);
        var line_buf: [8192]u8 = undefined;
        const rep = registry.compare(&c.settings, served, withKernels(plan.loadFacts(c, facts, servedContext(ctx), plan.drafts(m.drafter != null))), &line_buf);
        if (rep.refused) |why| {
            settings_refusal = why;
            return error.SettingsRefused;
        }
        log.info("{s}\n", .{rep.line});
        var obs_buf: [2048]u8 = undefined;
        const obs = registry.observed(&obs_buf);
        if (obs.len > 0) log.info("[inkling2_hint8] observed, not the plugin's (MLX's and the host's): {s}\n", .{obs});
    }
    // The parse's quant block and cache namespace are freed with it; the forward reads none of them.
    m.base.weights.body.cfg.block_json = "{}";
    m.base.weights.body.cfg.cache_ns = "";
    m.split = BufferSplit.of(ctx.host);
    m.host = ctx.host;
    kernels.setHost(ctx.host);
    if (c.loopcd.mode != .off) {
        log.info("[inkling2] loopcd: mode={s} omega={d:.3} ref_pass={d} passes={d} (visits={d} caches={d})\n", .{
            @tagName(c.loopcd.mode), c.loopcd.omega, c.loopcd.ref_pass, c.passes, c.visits(), c.cacheEntries(),
        });
    }

    // `INKLING2_HINT8_PIPELINES_AT_LOAD`: this build, machine and composition's recorded launches replayed, their
    // pipelines built before ready; first launches until ready (`loadReady`) append to the record. Only where the
    // kernels run (Metal).
    if (if (kernels.enabled()) pipelinesDir(plan.pipelines, &c.settings, &dir_buf) else null) |dir| {
        var own_buf: [512]u8 = undefined;
        const key = @import("fit_key.zig").own(&own_buf) catch "unkeyed";
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(key);
        h.update(&registry.composition(&c.settings));
        const src_digest = kernels.sourcesDigest();
        h.update(&src_digest);
        var digest: [32]u8 = undefined;
        h.final(&digest);
        const hex = std.fmt.bytesToHex(digest[0..12].*, .lower);
        var path_buf: [600]u8 = undefined;
        const path = try std.fmt.bufPrint(&path_buf, "{s}/inkling2-pipelines-{s}.txt", .{ dir, &hex });
        const t0 = nowUs();
        const got = kernels.pipelinesAtLoad(m.base.s, path) catch |e| blk: {
            log.warn("[inkling2] pipelines at load: {s}\n", .{@errorName(e)});
            break :blk [3]usize{ 0, 0, 0 };
        };
        log.info("[inkling2] pipelines at load: {d} built from {d} recorded launches ({d} lines unreadable) in {d:.1} ms ({s})\n", .{ got[0], got[1], got[2], msSince(t0), path });
    }
    experts_i8.precompileRfConvert(r.s, c, m.layers, plan.scratch);
    return m;
}

/// The plugin's log line writer, bound into the registry (`registry.log_fn`) at load: a lever's first refusal of each
/// reason prints through it.
fn logLine(msg: []const u8) void {
    log.info("{s}", .{msg});
}

/// The plugin's kernels, counted once: those that are its own sources and all of them (the load line's claim).
const kernel_counts = blk: {
    var own = 0;
    for (kernels.all_kernels) |k| {
        if (k.origin == .plugin) own += 1;
    }
    break :blk .{ .plugin = own, .all = kernels.all_kernels.len };
};

/// `f` with the kernel counts the load line's claim reads.
fn withKernels(f: registry.LoadFacts) registry.LoadFacts {
    var x = f;
    x.kernels_plugin = kernel_counts.plugin;
    x.kernels_all = kernel_counts.all;
    return x;
}

/// The folder the pipelines record lives in (PIPELINES_AT_LOAD as the plan read it, `p`): the folder it names, else
/// `~/.mlx-serve/inkling2` (made when missing; none in a test build, which stays hermetic); null when off.
fn pipelinesDir(p: load_plan.Pipelines, s: *const registry.Settings, buf: []u8) ?[]const u8 {
    switch (p) {
        .off => return null,
        .set => return s.pathText(),
        .default => {},
    }
    if (@import("builtin").is_test) return null;
    const home = registry.home() orelse return null;
    _ = std.c.mkdir(printZ(buf, "{s}/.mlx-serve", .{home}) catch return null, 0o755);
    const dir = printZ(buf, "{s}/.mlx-serve/inkling2", .{home}) catch return null;
    _ = std.c.mkdir(dir, 0o755);
    return dir;
}
/// The width the bundled MTP drafter's projections are held at: its weights are read every round, and drafts are only
/// proposals. The DFlash2 drafter takes its width from the load plan (`DFLASH_BITS`).
const draft_bits = 8;

fn cmdBufMb() i32 {
    return registry.fixed(.CMD_BUF_MB);
}

/// The host's MB split as the load found it, which the plugin moves per forward (`follow`) and puts back at unload;
/// nothing to do on a host without the member.
const BufferSplit = struct {
    gpu: ?*const sdk_host.abi.HostGpu = null,
    prev_ops: i32 = 0,
    prev_mb: i32 = 0,
    lifted: bool = false,

    fn of(raw: ?*const anyopaque) BufferSplit {
        const h = sdk_host.Host.of(raw) catch return .{};
        const set = h.commandBufferLimits() orelse return .{};
        var prev_ops: i32 = 0;
        var prev_mb: i32 = 0;
        // Below 1 keeps a value: this reads the pair.
        if (!set(h.gpu().ctx, 0, 0, &prev_ops, &prev_mb).isOk()) return .{};
        return .{ .gpu = h.gpu(), .prev_ops = prev_ops, .prev_mb = prev_mb };
    }

    /// The lifted split (CMD_BUF_MB) for a one-row forward, the host's for a wider one at any context. MLX keeps every
    /// buffer a command buffer uses alive until that buffer completes, so a wide forward under the lifted split holds
    /// many more of its temporaries at once: a 23K-token prompt's last chunk lifted at positions >= 16384 raised the
    /// peak footprint from 30.8 to 53.5 GB (exact) and 42.0 to 54.9 GB (int8), and its 1M prompt by about 12 GB, with
    /// no prefill speed gained at 512K or 1M. A one-row forward's temporaries are small.
    fn follow(sp: *BufferSplit, lift: bool) void {
        const g = sp.gpu orelse return;
        if (lift == sp.lifted) return;
        var ops_now: i32 = 0;
        var mb_now: i32 = 0;
        const ops_lim: i32 = if (lift) 0 else sp.prev_ops;
        const mb_lim: i32 = if (lift) cmdBufMb() else sp.prev_mb;
        if (g.command_buffer_limits(g.ctx, ops_lim, mb_lim, &ops_now, &mb_now).isOk()) sp.lifted = lift;
    }
};

/// Whether the bundled drafter loads: with the kernels on (only they serve a verify) and on an Apple9+ GPU (M3 on) or
/// an unknown one. On an M1 a few-row verify costs so much more than a step that drafted decode ran under serial.
fn draftsOn(gen: u32, fused: bool) bool {
    return fused and (gen == 0 or gen >= 15);
}

/// An array's bytes (0 for none).
fn arrBytes(x: Array) u64 {
    if (x.ctx == null) return 0;
    return mlx.mlx_array_size(x) * mlx.mlx_array_itemsize(x);
}

/// A bank's storage as the plan's one rule reads it (`load_plan.bankClass`).
fn bankFacts(bk: *const b.moe.Bank) load_plan.BankFacts {
    if (bk.s.ctx == null) return .{ .mode = .dense, .bits = 16 };
    return .{
        .mode = std.meta.stringToEnum(load_plan.Mode, @tagName(bk.qp.mode)) orelse .other,
        .bits = bk.qp.bits,
        .group = bk.qp.group_size,
        .biased = bk.b.ctx != null,
    };
}

/// Layer `i` as the plan lists it (`plan.layers[i]`): its trunk packed or int8 RF, its experts kept, widened or
/// converted. A bank whose format is not the one the plan priced is refused; a pack the parse could not read is
/// decided here by the plan's own rule (`load_plan.expertBuild`). `built` takes what the layer made.
/// The trunk's six input projections as `loadLayer` reads them (mlx-lm's leaf under `self_attn.`, the release's name
/// under `attn.`), its output projection, and the two expert banks (mlx-lm's leaf, the release's name).
const trunk_leaves = [_][]const u8{ "q_proj", "gate_proj", "r_proj", "sink_proj", "k_proj", "v_proj" };
const trunk_rels = [_][]const u8{ "wq_du", "gate_attn", "wr_du", "attn_sink_proj", "wk_dv", "wv_dv" };
const o_leaf = "self_attn.o_proj";
const o_rel = "attn.wo_ud";
const gu_leaf = "mlp.experts.gate_up_proj";
const gu_rel = "mlp.experts.w13";
const dn_leaf = "mlp.experts.down_proj";
const dn_rel = "mlp.experts.w2";

fn loadLayer(at: At, c: *const config.Config, i: u32, plan: *const load_plan.Load, built: *load_plan.Built) !layers.Layer {
    const native_trunk = plan.native_trunk;
    const hidden = c.hidden_size;
    const global = c.global[i];
    const in_norm: [3]Array = if (global)
        .{
            try at.need("q_input_layernorm.weight", "q_input_norm.weight"),
            try at.need("k_input_layernorm.weight", "k_input_norm.weight"),
            try at.need("v_input_layernorm.weight", "v_input_norm.weight"),
        }
    else
        @splat(try at.need("input_layernorm.weight", "attn_norm.weight"));

    var trunk_tmp: loader.Owned = .{};
    defer trunk_tmp.release();
    const tr_at: At = if (native_trunk)
        .{ .r = at.r, .o = &trunk_tmp, .layer = at.layer, .release = at.release, .oq = at.oq, .q8 = false }
    else
        at;

    var lins: [6]Linear = @splat(.{});
    var lins_owned: [6]bool = @splat(false);
    errdefer for (lins, lins_owned) |l, owned| if (!owned) {
        for ([_]Array{ l.w, l.s, l.b }) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
    };
    // oQ's kernel projections of a global layer, stored behind its k and v rows.
    var kernel_proj: [2]?Linear = @splat(null);
    if (tr_at.oq) {
        const q: c_int = @intCast(c.num_attention_heads * c.head_dim);
        const kvw: c_int = @intCast(c.num_key_value_heads * c.head_dim);
        const r: c_int = @intCast(c.num_attention_heads * c.d_rel);
        const heads: c_int = @intCast(c.num_attention_heads);
        const taps: c_int = @intCast(c.num_key_value_heads * c.sconv_kernel);
        if (global) {
            try tr_at.cutRows("self_attn.q_proj", hidden, &.{ q, r, q, heads }, &.{ &lins[0], &lins[2], &lins[1], &lins[3] });
            inline for (.{ "k", "v" }, lins[4..6], &kernel_proj) |x, *l, *kp| {
                var kernel: Linear = undefined;
                try tr_at.cutRows("self_attn." ++ x ++ "_proj", hidden, &.{ kvw, taps }, &.{ l, &kernel });
                var k_owned = false;
                errdefer if (!k_owned) for ([_]Array{ kernel.w, kernel.s, kernel.b }) |arr| if (arr.ctx != null) {
                    _ = mlx.mlx_array_free(arr);
                };
                try tr_at.o.linear(kernel);
                k_owned = true;
                kp.* = kernel;
            }
        } else try tr_at.cutRows("self_attn.in_proj", hidden, &.{ q, kvw, kvw, r, q, heads }, &.{ &lins[0], &lins[4], &lins[5], &lins[2], &lins[1], &lins[3] });
    } else inline for (&lins, trunk_leaves, trunk_rels) |*l, leaf, rel|
        l.* = try tr_at.projRaw("self_attn." ++ leaf, "attn." ++ rel, hidden);

    // The projections are owned after the step that keeps them: the native trunk builds its copies from them and the
    // load's scratch (`trunk_tmp`) frees them; the raw trunk's joins free the dense weights they replace with views
    // of the joined one, so the owner takes the views, never a handle a join freed (a double free at unload).
    const o_lin = try tr_at.proj(o_leaf, o_rel, c.num_attention_heads * c.head_dim);
    var k_conv = try at.conv(tr_at, "k", global, hidden, kernel_proj[0]);
    var v_conv = try at.conv(tr_at, "v", global, hidden, kernel_proj[1]);

    var trunk_committed = false;
    const trunk_storage: layers.TrunkStorage = if (native_trunk) blk_rf: {
        for (lins, 0..) |l, li| {
            try tr_at.o.linear(l);
            lins_owned[li] = true;
        }
        const kd: ?*const Linear = if (k_conv == .dynamic) (if (k_conv.dynamic.proj) |*p| p else null) else null;
        const vd: ?*const Linear = if (v_conv == .dynamic) (if (v_conv.dynamic.proj) |*p| p else null) else null;
        // A hint8-rf pack carries every trunk projection's int8 copy: one it lacks would be converted here, which a
        // pack's load never does.
        if (c.hint8_rf != null) {
            var all_rf = o_lin.pack_rf;
            for (lins) |l| all_rf = all_rf and l.pack_rf;
            if (kd) |p| all_rf = all_rf and p.pack_rf;
            if (vd) |p| all_rf = all_rf and p.pack_rf;
            if (!all_rf) {
                log.err("[inkling2_hint8] layer {d}: the hint8-rf pack does not carry every trunk projection as int8\n", .{i});
                return error.Hint8RfTrunkIncomplete;
            }
        }
        const ch = try hint8_trunk.buildLayerCached(at.r.s, global, &lins, &o_lin, kd, vd);
        if (k_conv == .dynamic) k_conv.dynamic.proj = null;
        if (v_conv == .dynamic) v_conv.dynamic.proj = null;
        break :blk_rf .{ .hint8_rf = ch };
    } else blk_raw: {
        const quantized = lins[0].s.ctx != null;
        var join_q: b.linear.Joined = .{};
        var join_kv: b.linear.Joined = .{};
        var join_qkv: layers.Joined6 = .{};
        if (!global and quantized) {
            if (try tr_at.joinQuant6(.{ &lins[4], &lins[5], &lins[0], &lins[1], &lins[2], &lins[3] })) |j6| {
                join_qkv = j6.qkv;
                join_kv = j6.kv;
                join_q = j6.q;
            }
        }
        if (!join_q.built()) {
            join_q = if (quantized) try tr_at.joinQuant(&.{ &lins[0], &lins[1], &lins[2], &lins[3] }) else try tr_at.joinRows(&.{ &lins[0], &lins[1], &lins[2], &lins[3] });
            join_kv = if (global) b.linear.Joined{} else if (quantized) try tr_at.joinQuant(&.{ &lins[4], &lins[5] }) else try tr_at.joinRows(&.{ &lins[4], &lins[5] });
        }
        for (lins, 0..) |l, li| {
            try tr_at.o.linear(l);
            lins_owned[li] = true;
        }
        break :blk_raw .{ .raw = .{
            .q = lins[0],
            .gate = lins[1],
            .r = lins[2],
            .sink = lins[3],
            .k = lins[4],
            .v = lins[5],
            .o = o_lin,
            .join_q = join_q,
            .join_kv = join_kv,
            .join_qkv = join_qkv,
        } };
    };
    errdefer if (!trunk_committed) switch (trunk_storage) {
        .hint8_rf => |ch| {
            ch.deinit();
            gpa.destroy(ch);
        },
        else => {},
    };

    const rel_proj = try at.need("self_attn.rel_logits_proj.proj", "attn.rel_logits_proj.proj");
    var g = ops.Graph.init(gpa, at.r.s);
    defer g.deinit();
    const extent = ops.shape(rel_proj)[1];
    const rel_proj_t = try at.keep(&g, try g.contiguous(try g.transpose(rel_proj, &.{ 1, 0 })));
    const rel_proj_pad = try at.keep(&g, try kernels.relPadArray(&g, rel_proj, .bfloat16));
    const rel_proj_rev = try at.keep(&g, try g.take(try g.astype(rel_proj, .float32), try g.arange(@floatFromInt(extent - 1), -1, -1, .int32), 1));
    const router = try at.float("mlp.gate.weight", "mlp.gate.weight", null);
    const router_bf16 = try at.keep(&g, try g.astype(router, .bfloat16));
    built.copies += arrBytes(rel_proj_t) + arrBytes(rel_proj_pad) + arrBytes(rel_proj_rev) + arrBytes(router_bf16);
    var L: layers.Layer = .{
        .global = global,
        .boundary = i % c.block_every == 0,
        // Layer 0 has no attention input, so the release's query i - 1 is layer i's.
        .attn_query = if (i > 0) try at.query("attention_input.query", "attn_queries", i - 1, if (global) 3 else 1, @intCast(hidden)) else .{},
        .mlp_query = try at.query("mlp_input.query", "mlp_queries", i, 1, @intCast(hidden)),
        .in_norm = in_norm,
        .trunk = trunk_storage,
        .q_scale = try at.need("self_attn.q_l2_clip.scale", "attn.q_l2_clip.scale"),
        .rel_scale = try at.need("self_attn.rel_l2_clip.scale", "attn.rel_l2_clip.scale"),
        .rel_proj = rel_proj,
        .rel_proj_t = rel_proj_t,
        .rel_proj_pad = rel_proj_pad,
        .rel_proj_rev = rel_proj_rev,
        .k_conv = k_conv,
        .v_conv = v_conv,
        .attn_conv = try at.kernel("post_attention_convolution.conv1d.weight", "attn_sconv.weight"),
        .mlp_conv = try at.kernel("post_mlp_convolution.conv1d.weight", "mlp_sconv.weight"),
        .post_norm = try at.need("post_attention_layernorm.weight", "mlp_norm.weight"),
        .router = router,
        .router_bf16 = router_bf16,
        .router_bias = try at.float("mlp.gate.e_score_correction_bias", "mlp.gate.bias", null),
        .experts = undefined,
    };
    var moe_tmp: loader.Owned = .{};
    defer moe_tmp.release();
    const moe_at: At = .{ .r = at.r, .o = &moe_tmp, .layer = at.layer, .release = at.release, .oq = at.oq, .q8 = false };
    const want = plan.layers[i];
    // A hint8-rf pack's int8 RF banks, read as they are (the plan's `pack_rf`); else the source's banks.
    var pack_banks: ?[2]layers.I8Bank = null;
    var gu_raw: b.moe.Bank = undefined;
    var dn_raw: b.moe.Bank = undefined;
    if (want.experts == .pack_rf) {
        const gu = try moe_at.rfBank(at.o, at.o, gu_leaf, gu_rel, experts_i8.rf_gu_h, &L.gate_up_scale);
        const dn = try moe_at.rfBank(at.o, at.o, dn_leaf, dn_rel, experts_i8.rf_dn_h, &L.down_scale);
        if (gu == null or dn == null) {
            log.err("[inkling2_hint8] layer {d}: the hint8-rf pack's header lists int8 expert banks it does not carry\n", .{i});
            return error.Hint8RfBankMissing;
        }
        pack_banks = .{ gu.?, dn.? };
    } else {
        gu_raw = try moe_at.bank(at.o, gu_leaf, gu_rel, hidden, &L.gate_up_scale);
        dn_raw = try moe_at.bank(at.o, dn_leaf, dn_rel, c.moe_intermediate_size, &L.down_scale);
    }
    {
        var aux_g = ops.Graph.init(gpa, at.r.s);
        defer aux_g.deinit();
        const banks: c_int = @intCast(c.num_experts);
        const caps_a = try aux_g.fromSlice(f32, &.{ 1.0 / c.gate_softcap, c.gate_softcap, 1.0 / c.up_softcap, c.up_softcap }, &.{4});
        const per_a = if (L.gate_up_scale.ctx != null)
            try aux_g.reshape(try aux_g.astype(L.gate_up_scale, .float32), &.{banks})
        else
            try aux_g.ones(&.{banks}, .float32);
        L.gate_up_aux = try at.keep(&aux_g, try aux_g.contiguous(try aux_g.concat(&.{ caps_a, per_a }, 0)));
        built.copies += arrBytes(L.gate_up_aux);
    }
    // The experts as the plan lists them, by the one rule on the banks this layer read.
    const class: load_plan.BankClass = if (pack_banks != null) .rf_pack else load_plan.layerClass(load_plan.bankClass(bankFacts(&gu_raw)), load_plan.bankClass(bankFacts(&dn_raw)));
    const is_core = c.core() > 0 and i >= c.core_start and i < c.core_end;
    const experts: load_plan.ExpertBuild = if (want.class == .unknown)
        load_plan.expertBuild(plan.native_moe, is_core, class, built.widened, plan.widen_noncore)
    else if (class != want.class) {
        built.mismatch = i;
        log.err("[inkling2_hint8] layer {d}'s expert banks are {s}; the plan priced {s}\n", .{ i, @tagName(class), @tagName(want.class) });
        return error.Inkling2BankFormatNotPlanned;
    } else want.experts;
    switch (experts) {
        .widened => built.widened += 1,
        .converted => built.converted += 1,
        .kept, .pack_rf => {},
    }
    if (pack_banks) |pb| {
        L.experts = .{ .hint8_rf = .{ .gate_up = pb[0], .down = pb[1], .gu_h = experts_i8.rf_gu_h, .dn_h = experts_i8.rf_dn_h } };
    } else if (experts != .kept) {
        const gu_i8 = try experts_i8.convertRf(at.o, at.r.s, &gu_raw, @intCast(hidden), experts_i8.rf_gu_h);
        const dn_i8 = try experts_i8.convertRf(at.o, at.r.s, &dn_raw, @intCast(c.moe_intermediate_size), experts_i8.rf_dn_h);
        // The copy less the pack's banks it replaces (freed with `moe_tmp`).
        const rf_b = arrBytes(gu_i8.q) + arrBytes(gu_i8.s) + arrBytes(dn_i8.q) + arrBytes(dn_i8.s);
        const packed_b = arrBytes(gu_raw.w) + arrBytes(gu_raw.s) + arrBytes(gu_raw.b) + arrBytes(dn_raw.w) + arrBytes(dn_raw.s) + arrBytes(dn_raw.b);
        built.layers += rf_b -| packed_b;
        L.experts = .{ .hint8_rf = .{ .gate_up = gu_i8, .down = dn_i8, .gu_h = experts_i8.rf_gu_h, .dn_h = experts_i8.rf_dn_h } };
    } else {
        try at.o.list.appendSlice(gpa, moe_tmp.list.items);
        moe_tmp.list.clearRetainingCapacity();
        L.experts = .{ .packed_bank = .{ .gate_up = gu_raw, .down = dn_raw } };
    }
    if (i >= c.core_start and i < c.core_end) {
        L.gates = try at.gates();
        L.message_query = try at.messageQuery(@intCast(c.core()), @intCast(hidden), @intCast(i - c.core_start));
    }
    trunk_committed = true;
    return L;
}

/// The tiny pack the conformance suite runs, at `config.fixture_config`'s geometry: 8 layers of width 64 (global at
/// 1, 5 and 7), the loop over layers 2..6 three times, 4 experts of 24, 60 of 64 vocab rows real; seeded random f32.
pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    const fx = sdk.fixture;
    return .{ .files = try a.dupe(fx.File, &.{
        .{ .name = "config.json", .bytes = config.fixture_config },
        .{ .name = "model.safetensors", .bytes = try fx.safetensors(a, try fixtureTensors(a)) },
    }) };
}

/// The fixture's tensors, in mlx-lm's layout.
pub fn fixtureTensors(a: std.mem.Allocator) ![]sdk.fixture.Tensor {
    const fx = sdk.fixture;
    const V = 64;
    const H = 64;
    const KV = 32;
    const HD = 16;
    const HEADS = 4;
    const KVH = 2;
    const DR = 4;
    const E = 4;
    const MI = 24;
    const K = 4;
    const RANK = 8;
    const global = [_]bool{ false, true, false, false, false, true, false, true };
    var tensors: std.ArrayList(fx.Tensor) = .empty;
    var seed: u64 = 43;
    const Put = struct {
        a: std.mem.Allocator,
        list: *std.ArrayList(fx.Tensor),
        seed: *u64,
        layer: ?usize = null,
        fn rand(p: @This(), comptime leaf: []const u8, shape: []const u64, scale: f32, offset: f32) !void {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            p.seed.* += 1;
            const data = try fx.randomF32(p.a, p.seed.*, n, scale);
            for (data) |*x| x.* += offset;
            const name = if (p.layer) |i|
                try std.fmt.allocPrint(p.a, "model.language_model.layers.{d}." ++ leaf, .{i})
            else if (comptime std.mem.startsWith(u8, leaf, "lm_head"))
                try p.a.dupe(u8, leaf)
            else
                try p.a.dupe(u8, "model.language_model." ++ leaf);
            try p.list.append(p.a, .{ .name = name, .shape = try p.a.dupe(u64, shape), .data = data });
        }
    };
    var p: Put = .{ .a = a, .list = &tensors, .seed = &seed };
    try p.rand("embed_tokens.weight", &.{ V, H }, 0.5, 0);
    try p.rand("lm_head.weight", &.{ V, H }, 0.5, 0);
    try p.rand("embed_norm.weight", &.{H}, 0.1, 1);
    try p.rand("norm.weight", &.{H}, 0.1, 1);
    try p.rand("final_input.query", &.{H}, 0.5, 0);
    try p.rand("message_input.query", &.{ 4, 4, H }, 0.5, 0);
    for (global, 0..) |g, i| {
        p.layer = i;
        if (i > 0) try p.rand("attention_input.query", if (g) &.{ 3, H } else &.{H}, 0.5, 0);
        try p.rand("mlp_input.query", &.{H}, 0.5, 0);
        if (g) {
            inline for (.{ "q", "k", "v" }) |x| try p.rand(x ++ "_input_layernorm.weight", &.{H}, 0.1, 1);
            inline for (.{ "k", "v" }) |x| {
                try p.rand("self_attn." ++ x ++ "_sconv.static_weight", &.{ K, KV }, 0.2, 0);
                try p.rand("self_attn." ++ x ++ "_sconv.weight_proj.weight", &.{ KVH * K, H }, 0.1, 0);
            }
        } else {
            try p.rand("input_layernorm.weight", &.{H}, 0.1, 1);
            inline for (.{ "k", "v" }) |x| try p.rand("self_attn." ++ x ++ "_sconv.conv1d.weight", &.{ KV, K, 1 }, 0.2, 0);
        }
        try p.rand("self_attn.q_proj.weight", &.{ HEADS * HD, H }, 0.2, 0);
        try p.rand("self_attn.k_proj.weight", &.{ KV, H }, 0.2, 0);
        try p.rand("self_attn.v_proj.weight", &.{ KV, H }, 0.2, 0);
        try p.rand("self_attn.r_proj.weight", &.{ HEADS * DR, H }, 0.2, 0);
        try p.rand("self_attn.o_proj.weight", &.{ H, HEADS * HD }, 0.1, 0);
        try p.rand("self_attn.gate_proj.weight", &.{ HEADS * HD, H }, 0.1, 0);
        try p.rand("self_attn.sink_proj.weight", &.{ HEADS, H }, 0.1, 0);
        try p.rand("self_attn.q_l2_clip.scale", &.{ HEADS, HD }, 0.1, 1);
        try p.rand("self_attn.rel_l2_clip.scale", &.{ HEADS, DR }, 0.1, 1);
        try p.rand("self_attn.rel_logits_proj.proj", &.{ DR, if (g) 8 else 6 }, 0.5, 0);
        try p.rand("post_attention_convolution.conv1d.weight", &.{ H, K, 1 }, 0.2, 0);
        try p.rand("post_mlp_convolution.conv1d.weight", &.{ H, K, 1 }, 0.2, 0);
        try p.rand("post_attention_layernorm.weight", &.{H}, 0.1, 1);
        try p.rand("mlp.gate.weight", &.{ E, H }, 0.2, 0);
        try p.rand("mlp.gate.e_score_correction_bias", &.{E}, 0.1, 0);
        try p.rand("mlp.experts.gate_up_proj.weight", &.{ E, 2 * MI, H }, 0.1, 0);
        try p.rand("mlp.experts.down_proj.weight", &.{ E, H, MI }, 0.1, 0);
        if (i >= 2 and i < 6) inline for (.{ "q", "k", "v", "mlp" }) |x| {
            try p.rand(x ++ "_message_gate.down_proj.weight", &.{ RANK, 2 * H }, 0.1, 0);
            try p.rand(x ++ "_message_gate.forget_gate_proj.weight", &.{ H, RANK }, 0.3, 0);
            try p.rand(x ++ "_message_gate.message_gate_proj.weight", &.{ H, RANK }, 0.3, 0);
        };
    }
    return tensors.items;
}

// ── tests ──

test {
    _ = config;
    _ = layers;
    _ = vision;
    _ = media;
    _ = draft;
    _ = @import("fit_key.zig");
    _ = dflash2;
}

// Bar: two slots that take turns each keep the taps of their own sequence; with every place taken a new slot
// replaces the ring parked longest.
test "gpu-h8: draft taps: each engine slot keeps its own ring" {
    try kernels.gpuTestStart();
    const a = std.testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = ops.Graph.init(a, s);
    defer g.deinit();
    var sp: Spec = .{ .visits = &.{}, .keep = 4 };
    defer sp.deinit();
    const row = try g.ones(&.{ 1, 1, 2 }, .float32);
    sp.select(7);
    try sp.push(&g, 10, &.{row});
    try sp.push(&g, 11, &.{row});
    sp.select(9);
    try std.testing.expectEqual(@as(c_int, 0), sp.rows(12));
    try sp.push(&g, 12, &.{row});
    sp.select(7);
    try std.testing.expectEqual(@as(c_int, 2), sp.rows(12));
    sp.select(9);
    try std.testing.expectEqual(@as(c_int, 1), sp.rows(13));
    // The next slots park the ones before them in the free places; the last takes the place of 7, parked longest.
    for (1..max_open) |id| {
        sp.select(@intCast(100 + id));
        try sp.push(&g, 0, &.{row});
    }
    sp.select(9);
    try std.testing.expectEqual(@as(c_int, 1), sp.rows(13));
    sp.select(7);
    try std.testing.expectEqual(@as(c_int, 0), sp.rows(12));
}

// Bar: the drafter loads from an M3 on (and where the generation is unknown), never on an M1 (g13) or M2 (g14).
// Bar: a new slot that adopts an earlier one's ring continues it from a position their sequences share, the rows after
// it dropped; a push past what they share, or a ring the adopter never had, restarts.
test "gpu-h8: draft taps: an adopted ring continues from the positions its sequence shares" {
    try kernels.gpuTestStart();
    const a = std.testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = ops.Graph.init(a, s);
    defer g.deinit();
    var sp: Spec = .{ .visits = &.{}, .keep = 4 };
    defer sp.deinit();
    const rows = try g.ones(&.{ 1, 3, 2 }, .float32);
    sp.select(7);
    try sp.push(&g, 0, &.{rows});
    try sp.push(&g, 3, &.{rows});
    try std.testing.expectEqual(@as(c_int, 4), sp.rows(6));
    // Slot 8 repeats 7's first five positions: the ring cut back to them, two rows past them added.
    sp.adopt(7, 8, 5);
    try sp.push(&g, 5, &.{try g.sliceAxis(rows, 1, 0, 2)});
    try std.testing.expectEqual(@as(u32, 8), sp.owner);
    try std.testing.expectEqual(@as(c_int, 4), sp.rows(7));
    // Past what the sequences share, the ring restarts.
    sp.adopt(8, 9, 3);
    try sp.push(&g, 5, &.{try g.sliceAxis(rows, 1, 0, 1)});
    try std.testing.expectEqual(@as(c_int, 1), sp.rows(6));
    // The adopted slot's ring moved: slot 8 holds none now.
    sp.select(8);
    try std.testing.expectEqual(@as(c_int, 0), sp.rows(7));
}

// Bar: the slack ring buffer retains exact row values across in-place appends, periodic compaction, cut, park/select
// and restart.
test "gpu-h8: draft taps: slack ring retains exact rows across wraparound, compaction, cut and park" {
    try kernels.gpuTestStart();
    const a = std.testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = ops.Graph.init(a, s);
    defer g.deinit();
    var sp: Spec = .{ .visits = &.{}, .keep = 4 };
    defer sp.deinit();
    sp.select(1);
    // Push 13 distinct rows (past keep=4 and cap=keep+slack=8, forcing compaction twice).
    for (0..13) |i| {
        const v: f32 = @floatFromInt(i + 1);
        const row = try g.fromSlice(f32, &.{ v, v * 10.0 }, &.{ 1, 1, 2 });
        try sp.push(&g, @intCast(i), &.{row});
        try std.testing.expectEqual(@as(c_int, @intCast(@min(i + 1, 4))), sp.rows(@intCast(i + 1)));
    }
    const expectRows = struct {
        fn check(gr: *ops.Graph, spec: *const Spec, want: []const f32) !void {
            const view = try gr.contiguous(try spec.ringView(gr));
            try ops.eval(view);
            const sh = ops.shape(view);
            try std.testing.expectEqual(@as(c_int, @intCast(want.len)), sh[1]);
            const data = mlx.mlx_array_data_float32(view) orelse return error.TestUnexpectedResult;
            for (want, 0..) |w, idx| {
                try std.testing.expectEqual(w, data[idx * 2]);
                try std.testing.expectEqual(w * 10.0, data[idx * 2 + 1]);
            }
        }
    }.check;
    try expectRows(&g, &sp, &.{ 10, 11, 12, 13 });
    // Park slot 1, push into slot 2, then return to slot 1: live window stays exact.
    sp.select(2);
    try sp.push(&g, 0, &.{try g.fromSlice(f32, &.{ 99, 990 }, &.{ 1, 1, 2 })});
    sp.select(1);
    try std.testing.expectEqual(@as(c_int, 4), sp.rows(13));
    try expectRows(&g, &sp, &.{ 10, 11, 12, 13 });
    // Adopt and cut back 2 rows to position 11, then push row 100 at position 11.
    sp.adopt(1, 3, 11);
    try sp.push(&g, 11, &.{try g.fromSlice(f32, &.{ 100, 1000 }, &.{ 1, 1, 2 })});
    try std.testing.expectEqual(@as(c_int, 3), sp.rows(12));
    try expectRows(&g, &sp, &.{ 10, 11, 100 });
    // Discontinuous push restarts cleanly without keeping stale rows.
    try sp.push(&g, 50, &.{try g.fromSlice(f32, &.{ 500, 5000 }, &.{ 1, 1, 2 })});
    try std.testing.expectEqual(@as(c_int, 1), sp.rows(51));
    try expectRows(&g, &sp, &.{500});
}

test "mlx-free: key store: a decode, a prompt at position 0 and an adopting request start a slot's next sequence; a later chunk does not" {
    var st: relnax_q8.KStore = .{ .bytes_per_key = 1 };
    defer st.deinit();
    var cell: u8 = 0;
    const caches = [_]abi.Handle{@ptrCast(&cell)};
    const cache = @intFromPtr(caches[0].?);
    const at0 = [_]u32{0};
    const at256 = [_]u32{256};
    var f: abi.Forward = .{ .mode = .prefill, .rows = 256, .tokens = .{}, .caches = .of(&caches), .positions = .of(&at0) };
    sequenceEvents(&st, &f);
    const e1 = st.epochOf(cache);
    try std.testing.expect(e1 != 0);
    // The prompt's next chunk continues the sequence.
    f.positions = .of(&at256);
    sequenceEvents(&st, &f);
    try std.testing.expectEqual(e1, st.epochOf(cache));
    // A decode ends the prompt.
    f.mode = .decode;
    f.rows = 1;
    sequenceEvents(&st, &f);
    const e2 = st.epochOf(cache);
    try std.testing.expect(e2 != e1);
    // A request that adopts an earlier one's prefix starts another sequence at any position.
    f.mode = .prefill;
    f.rows = 256;
    f.adopt_slot = 7;
    f.adopt_len = 256;
    sequenceEvents(&st, &f);
    try std.testing.expect(st.epochOf(cache) != e2);
    // With the store off (no price), nothing moves.
    var off: relnax_q8.KStore = .{};
    defer off.deinit();
    sequenceEvents(&off, &f);
    try std.testing.expectEqual(@as(u64, 0), off.epochOf(cache));
}

test "mlx-free: the bundled drafter loads on Apple9 and later only" {
    for ([_]u32{ 13, 14 }) |g| try std.testing.expect(!draftsOn(g, true));
    for ([_]u32{ 0, 15, 16, 17 }) |g| try std.testing.expect(draftsOn(g, true));
    try std.testing.expect(!draftsOn(17, false));
}

// Bar: an argmax block stops before a stop id (the trunk's token carries it) and a drawn one ends on it; an untimed
// round verifies every other draft, a timed one the drafts its drafter's confidence makes worth their rows.
test "mlx-free: draft: only a drawn block verifies a stop, and a timed round only the drafts worth their rows" {
    const sure = [_]f32{ 0.99, 0.99, 0.99, 0.99 };
    const tokens = [_]i32{ 5, 9, 2, 8 };
    const cal: rounds.Calibration = .{ .head = true };
    try std.testing.expectEqual(@as(u32, 4), draftsToVerify(&sure, &tokens, &.{}, &cal, &.{}));
    try std.testing.expectEqual(@as(u32, 1), draftsToVerify(&sure, &tokens, &.{ 70, 9 }, &cal, &.{}));
    try std.testing.expectEqual(@as(u32, 0), draftsToVerify(&sure, &tokens, &.{5}, &cal, &.{}));
    try std.testing.expectEqual(@as(u32, 1), draftsToVerify(&sure, &tokens, &.{5}, null, &.{}));
    try std.testing.expectEqual(@as(u32, 2), draftsToVerify(&sure, &tokens, &.{ 70, 9 }, null, &.{}));
    // A round of 13 ms with none verified, 4.5 ms over it for the first row and 1.3 ms a row after.
    const ms = [_]f32{ 13, 17.5, 18.8, 20.1, 21.4 };
    try std.testing.expectEqual(@as(u32, 4), draftsToVerify(&sure, &tokens, &.{}, &cal, &ms));
    // A doubt mid-block cuts there; a block opening on one is not verified at all.
    try std.testing.expectEqual(@as(u32, 2), draftsToVerify(&.{ 0.99, 0.99, 0.05, 0.99 }, &tokens, &.{}, &cal, &ms));
    try std.testing.expectEqual(@as(u32, 0), draftsToVerify(&.{ 0.05, 0.99, 0.99, 0.99 }, &tokens, &.{}, &cal, &ms));
    // A drawn block is verified whole.
    try std.testing.expectEqual(@as(u32, 4), draftsToVerify(&.{ 0.2, 0.2, 0.2, 0.2 }, &tokens, &.{}, null, &ms));
}

// Bar: `bundledGroupRows` stays within `2..block`, keeps `n * rows <= packed_rows`, widens with acceptance, and keeps
// 2-lane rounds wide enough (`>= 5` at 0.65 acc) not to cap speculative yield.
test "mlx-free: draft: bundledGroupRows stays within packed_rows and adapts to acceptance" {
    for ([_]usize{ 2, 4, 6, 8 }) |n| {
        const low = bundledGroupRows(n, 8, 0.35);
        const mid = bundledGroupRows(n, 8, 0.70);
        const high = bundledGroupRows(n, 8, 0.90);
        try std.testing.expect(low >= 2 and low <= mid and mid <= high and high <= 8);
        try std.testing.expect(n * @as(usize, high) <= @as(usize, @intCast(kernels.packed_rows)));
    }
    try std.testing.expect(bundledGroupRows(2, 8, 0.65) >= 5);
}

// Bar: LoopCD-Logits fixed (Eq. 3) and adaptive margin gating (Eq. 4) match their closed-form f64 formulas
// across tied, dominant, and intermediate probability rows, and omega = 0 leaves z_R unchanged.
test "gpu-h8: loopcd: fixed and adaptive logit guidance formulas" {
    try kernels.gpuTestStart();
    const a = std.testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = ops.Graph.init(a, s);
    defer g.deinit();
    // Row 0: exact top-2 tie (margin = 0 -> w = omega_max).
    // Row 1: dominant token (margin ~ 1 -> w ~ 0).
    // Row 2: intermediate margin.
    const zs_data = [_]f32{
        2.0, 2.0, -5.0, -5.0,
        20.0, 0.0, -1.0, -2.0,
        1.5, 1.0, 0.0, -1.0,
    };
    const zw_data = [_]f32{
        0.5, 1.0, 0.0, -1.0,
        1.0, 2.0, 0.0, 0.0,
        0.2, 1.4, -0.5, 0.1,
    };
    const zs = try g.fromSlice(f32, &zs_data, &.{ 3, 4 });
    const zw = try g.fromSlice(f32, &zw_data, &.{ 3, 4 });

    // Fixed omega = 0.5
    const fixed = try loopcdLogits(&g, zs, zw, .logits, 0.5);
    try ops.eval(fixed);
    const fd = mlx.mlx_array_data_float32(fixed).?;
    for (0..12) |i| try std.testing.expectApproxEqAbs(zs_data[i] + 0.5 * (zs_data[i] - zw_data[i]), fd[i], 1e-5);

    // Zero omega -> exact identity
    const zero = try loopcdLogits(&g, zs, zw, .adaptive, 0.0);
    try ops.eval(zero);
    const zd = mlx.mlx_array_data_float32(zero).?;
    for (0..12) |i| try std.testing.expectEqual(zs_data[i], zd[i]);

    // Adaptive omega_max = 0.8
    const adapt = try loopcdLogits(&g, zs, zw, .adaptive, 0.8);
    try ops.eval(adapt);
    const ad = mlx.mlx_array_data_float32(adapt).?;
    for (0..3) |r| {
        const row_s = zs_data[r * 4 ..][0..4];
        const row_w = zw_data[r * 4 ..][0..4];
        var mx: f64 = -std.math.inf(f64);
        for (row_s) |v| mx = @max(mx, @as(f64, v));
        var se: f64 = 0;
        for (row_s) |v| se += @exp(@as(f64, v) - mx);
        var p1: f64 = 0;
        var p2: f64 = 0;
        for (row_s) |v| {
            const p = @exp(@as(f64, v) - mx) / se;
            if (p > p1) {
                p2 = p1;
                p1 = p;
            } else if (p > p2) {
                p2 = p;
            }
        }
        const we = 0.8 * @max(0.0, 1.0 - (p1 - p2));
        for (0..4) |j| {
            const want: f32 = @floatCast(@as(f64, row_s[j]) + we * (@as(f64, row_s[j]) - @as(f64, row_w[j])));
            try std.testing.expectApproxEqAbs(want, ad[r * 4 + j], 1e-5);
        }
    }
}

test "mlx-free: a prompt's eval points run async on Metal only, and never for a step or one row (PREFILL_ASYNC's gate)" {
    defer registry.testReset();
    const scope = registry.testScope();
    defer scope.end();
    var prompt: registry.Fwd = .{ .phase = .prompt, .rows = 64 };
    const prev = registry.enter(&prompt);
    defer registry.leave(prev);
    const lv = registry.take(.PREFILL_ASYNC) orelse return error.TestUnexpectedResult;
    try std.testing.expect(prefillAsync(lv, 2, true));
    try std.testing.expect(!prefillAsync(lv, 2, false));
    try std.testing.expect(!prefillAsync(lv, 0, true));
    var step: registry.Fwd = .{ .phase = .step, .rows = 64 };
    _ = registry.enter(&step);
    try std.testing.expect(registry.take(.PREFILL_ASYNC) == null);
    var one: registry.Fwd = .{ .phase = .prompt, .rows = 1 };
    _ = registry.enter(&one);
    try std.testing.expect(registry.take(.PREFILL_ASYNC) == null);
    // PREFILL_ASYNC=0 serves main's synchronous eval points.
    _ = registry.enter(&prompt);
    registry.testBool(.PREFILL_ASYNC, false);
    try std.testing.expect(registry.take(.PREFILL_ASYNC) == null);
}

test "mlx-free: prefillEvalEvery: a set cadence wins, auto caps the expert scratch's at 2" {
    try std.testing.expectEqual(@as(u32, 4), prefillEvalEvery(4, false, -1, 0, 512));
    try std.testing.expectEqual(@as(u32, 2), prefillEvalEvery(4, true, -1, 0, 512));
    try std.testing.expectEqual(@as(u32, 2), prefillEvalEvery(0, true, -1, 0, 512));
    try std.testing.expectEqual(@as(u32, 1), prefillEvalEvery(1, true, -1, 0, 512));
    try std.testing.expectEqual(@as(u32, 0), prefillEvalEvery(0, false, -1, 0, 512));
    try std.testing.expectEqual(@as(u32, 1), prefillEvalEvery(4, true, 1, 0, 512));
    try std.testing.expectEqual(@as(u32, 4), prefillEvalEvery(4, true, 4, 0, 512));
    try std.testing.expectEqual(@as(u32, 0), prefillEvalEvery(4, false, 0, 0, 512));
    // PREFILL_EVAL_1024: never over a set EVAL_EVERY; at auto, runs of at most 1024 rows, still capped under the scratch.
    try std.testing.expectEqual(@as(u32, 4), prefillEvalEvery(4, false, 4, 12, 512));
    try std.testing.expectEqual(@as(u32, 12), prefillEvalEvery(4, false, -1, 12, 1024));
    try std.testing.expectEqual(@as(u32, 4), prefillEvalEvery(4, false, -1, 12, 1025));
    try std.testing.expectEqual(@as(u32, 2), prefillEvalEvery(4, true, -1, 12, 512));
    try std.testing.expectEqual(@as(u32, 2), prefillEvalEvery(4, true, -1, 12, 2048));
}

// Bar (map rows 27, 48, the bill rows): the bill is the sum of the load's own plan: under "accel":false nothing int8 is
// billed, only the copies every load makes; with it, the lazy head beside the dense head and the vision tower's cached
// copies are each billed on top.
test "mlx-free: the bill prices every copy the load makes, and none int8 under accel:false" {
    const registry_t = config.registry;
    var c: config.Config = undefined;
    c.vocab_size = 201024;
    c.unpadded_vocab_size = 201024;
    c.hidden_size = 2304;
    c.num_hidden_layers = 24;
    c.num_attention_heads = 16;
    c.num_key_value_heads = 8;
    c.head_dim = 128;
    c.d_rel = 16;
    c.rel_extent = 8192;
    c.sliding_window = 512;
    c.sconv_kernel = 4;
    c.top_k = 8;
    c.loopcd = .{};
    c.banks = @splat(.{});
    c.banks_read = false;
    c.num_experts = 128;
    c.moe_intermediate_size = 1152;
    c.core_start = 6;
    c.core_end = 18;
    c.passes = 3;
    c.quant = .{};
    c.global = @splat(false);
    c.vision = .{};
    c.dflash2 = null;
    c.draft = .{ .layers = 1, .heads = 1, .kv_heads = 1, .head_dim = 2, .intermediate = 2, .window = 2, .block = 2, .rank = 1, .tap_count = 2 };
    c.settings = switch (registry_t.resolve(&.{ registry_t.prefix ++ "LM_HEAD=cached", registry_t.prefix ++ "VISION=cached" })) {
        .ok => |st| st,
        .refused => return error.TestUnexpectedResult,
    };
    const on: load_plan.Facts = .{};
    const head_b = config.hint8RfBytes(@import("../hint8_types.zig").pad64(@as(u64, c.vocab_size)), c.hidden_size);
    const every = load_plan.Load.decide(&c, .{ .accel = false }).copies;
    const base = every.router_bf16 + every.rel + every.gate_up_aux;
    try std.testing.expect(base > 0);
    try std.testing.expectEqual(base + head_b + config.hint8VisionCachedBytes(&c), billExtraBytes(&c, on));
    try std.testing.expectEqual(base, billExtraBytes(&c, .{ .accel = false }));
    try std.testing.expectEqual(base, billExtraBytes(&c, .{ .nax = false }));
}

test "mlx-free: greedyStopPrefixLen matches synchronous greedy semantics" {
    const stops = [_]u32{ 200006, 999 };
    const no_stop = [_]i32{ 10, 20, 30, 40 };
    const mid_stop = [_]i32{ 10, 200006, 30, 40 };
    const first_stop = [_]i32{ 999, 20 };
    try std.testing.expectEqual(@as(u32, 4), greedyStopPrefixLen(&no_stop, &stops));
    try std.testing.expectEqual(@as(u32, 1), greedyStopPrefixLen(&mid_stop, &stops));
    try std.testing.expectEqual(@as(u32, 0), greedyStopPrefixLen(&first_stop, &stops));
}

test "mlx-free: clampTreeMaxChildren clamps to the block" {
    try std.testing.expectEqual(@as(c_int, 4), clampTreeMaxChildren(null, 8));
    try std.testing.expectEqual(@as(c_int, 4), clampTreeMaxChildren(null, 2));
    try std.testing.expectEqual(@as(c_int, 3), clampTreeMaxChildren(3, 8));
    try std.testing.expectEqual(@as(c_int, 2), clampTreeMaxChildren(4, 2));
    try std.testing.expectEqual(@as(c_int, 1), clampTreeMaxChildren(0, 8));
}

test "mlx-free: TreeCalib.observe accepts q == 1.0 and ignores out-of-range or NaN q" {
    var cal: TreeCalib = .{};
    const orig_inter0 = cal.intercepts[0];
    const orig_slope = cal.slope;

    cal.observe(0, 1.0, true);
    try std.testing.expect(cal.intercepts[0] != orig_inter0);
    try std.testing.expect(cal.slope != orig_slope);

    const after_inter0 = cal.intercepts[0];
    const after_slope = cal.slope;
    cal.observe(0, std.math.nan(f32), true);
    cal.observe(0, -1.0, true);
    cal.observe(0, 0.0, true);
    cal.observe(0, 1.5, true);
    cal.observe(cal.intercepts.len, 0.5, true);
    try std.testing.expectEqual(after_inter0, cal.intercepts[0]);
    try std.testing.expectEqual(after_slope, cal.slope);
}

// ── the hint8-rf pack writer (`zig build pack-hint8`) ──

// The pack's format (reader, files, writer) is TurboNAX's (`turbonax.pack`); the plugin keeps its tensor list and
// the load's conversions, which call TurboNAX's converters (`turbonax.hint8_convert`) as the load does.
const turbonax = @import("turbonax");
const hint8_rf = turbonax.pack.rf;
const pack_files = turbonax.pack.files;
const pack_writer = turbonax.pack.writer;

/// The marker's h: 256 by default, 64 for the experts' down banks (`rf_gu_h`, `rf_dn_h`).
const pack_suffixes = [_]pack_files.Suffix{.{ .suffix = dn_rel, .h = @intCast(experts_i8.rf_dn_h) }};

/// One HINT8-RF tensor as the load-time conversion makes it, the source's rows (rule 23): codes `w`, scales `s`,
/// evaluated, contiguous and owned by the caller's `Owned`.
const RfOut = struct { base: []const u8, kind: hint8_rf.Kind, h: u32, w: Array, s: Array };

pub const PackWritten = pack_writer.Written;

fn packRefuse(comptime why: []const u8, args: anytype) error{Hint8PackRefused} {
    log.err("[inkling2_hint8] pack writer: " ++ why ++ "\n", args);
    return error.Hint8PackRefused;
}

/// `x` contiguous and evaluated, a new reference owned by `o`.
fn ownedReady(o: *loader.Owned, s: mlx.mlx_stream, x: Array) !Array {
    var g = ops.Graph.init(gpa, s);
    defer g.deinit();
    const c = try g.contiguous(x);
    try ops.eval(c);
    const out = g.escape(c);
    errdefer _ = mlx.mlx_array_free(out);
    try o.own(out);
    return out;
}

/// A trunk or head projection's HINT8-RF tensor: `hint8_trunk.quantizeLinearRf` (the load's conversion), its rows
/// `[0, n)`. A K that 256 does not divide is refused (the pack's trunk and head are `I8-H256-RF`).
fn packLinear(o: *loader.Owned, s: mlx.mlx_stream, base: []const u8, l: *const Linear) !RfOut {
    var rw = (try hint8_trunk.quantizeLinearRf(l, s, true)) orelse return packRefuse("{s}: the int8 RF conversion does not take it", .{base});
    defer rw.deinit();
    if (@rem(rw.k, 256) != 0) return packRefuse("{s}: K {d} is not a multiple of 256", .{ base, rw.k });
    var g = ops.Graph.init(gpa, s);
    defer g.deinit();
    const q = if (rw.w_n != rw.n) try g.sliceAxis(rw.wq, 0, 0, rw.n) else rw.wq;
    const sc = if (rw.w_n != rw.n) try g.sliceAxis(rw.ws, 0, 0, rw.n) else rw.ws;
    return .{ .base = base, .kind = .linear, .h = 256, .w = try ownedReady(o, s, q), .s = try ownedReady(o, s, sc) };
}

/// An expert bank's HINT8-RF tensor: `experts_i8.convertRf` (the load's conversion) at h `h`, its rows checked
/// against the source's.
fn packBank(o: *loader.Owned, s: mlx.mlx_stream, base: []const u8, bk: *const b.moe.Bank, k: u32, h: c_int) !RfOut {
    const rf = try experts_i8.convertRf(o, s, bk, @intCast(k), h);
    const src = ops.shape(bk.w);
    const q = ops.shape(rf.q);
    const sc = ops.shape(rf.s);
    if (q.len != 3 or sc.len != 2 or q[0] != src[0] or q[1] != src[1] or q[2] != @as(c_int, @intCast(k)) or sc[0] != q[0] or sc[1] != q[1])
        return packRefuse("{s}: the int8 RF bank's shape is not the source's [E, N, K]", .{base});
    return .{ .base = base, .kind = .bank, .h = @intCast(h), .w = try ownedReady(o, s, rf.q), .s = try ownedReady(o, s, rf.s) };
}

/// An evaluated contiguous array's bytes.
fn arrayBytes(x: Array) ![]const u8 {
    const p = mlx.mlx_array_data_uint8(x) orelse return error.NoData;
    return p[0 .. mlx.mlx_array_size(x) * mlx.mlx_array_itemsize(x)];
}

fn shapeU64(a: std.mem.Allocator, x: Array) ![]const u64 {
    const sh = ops.shape(x);
    const out = try a.alloc(u64, sh.len);
    for (sh, out) |d, *o| o.* = @intCast(d);
    return out;
}

/// `outs` as the writer's tensors (`<base>.weight` I8 codes, `<base>.scales` F32 row scales), their bytes in the arrays.
fn rfTensors(a: std.mem.Allocator, outs: []const RfOut) ![]pack_writer.RfTensor {
    const ts = try a.alloc(pack_writer.RfTensor, outs.len);
    for (outs, ts) |t, *o| {
        if (ops.dtype(t.w) != .int8 or ops.dtype(t.s) != .float32) return packRefuse("{s}: the int8 RF tensor is not I8 codes with F32 scales", .{t.base});
        o.* = .{ .base = t.base, .codes = try arrayBytes(t.w), .codes_shape = try shapeU64(a, t.w), .scales = try arrayBytes(t.s), .scales_shape = try shapeU64(a, t.s) };
    }
    return ts;
}

/// Writes the hint8-rf pack of the release `ctx` loads (parsed at the int8 preset, the release's layout) into
/// `out_dir`, by the load's own conversions, with the source's rows (rules 20 to 24):
/// - per layer, the trunk's projections and the dynamic convs' projections when the plan builds the int8 trunk, and
///   the expert banks the plan widens or converts (gate_up at h 256, down at h 64); then the head;
/// - every other tensor copied byte for byte, each source shard under its own name without the tensors replaced;
/// - config.json with the `hint8_quant` marker (`source` names the release), and the index.
/// Never replaces or removes a file. Refuses by name: a source that is already a hint8-rf pack, another layout, an
/// output folder inside the source, a plan with no int8 trunk, head or experts, and a source tensor it cannot place.
pub fn writeHint8Pack(ctx: *const abi.LoadCtx, out_dir: []const u8, source: []const u8) !PackWritten {
    const c = config.of(ctx.parsed);
    const src_dir = ctx.model_dir.slice();
    if (c.hint8_rf != null) return packRefuse("{s} is already a hint8-rf pack", .{src_dir});
    // TurboNAX's writer checks the output folder and reads the source's tensor list before anything is converted.
    var w = try pack_writer.Writer.init(gpa, src_dir, out_dir);
    defer w.deinit();
    const a = w.allocator();
    const marker = try pack_writer.markerOf(a, 256, &pack_suffixes);
    var r = loader.Reader.open(ctx, c.block_json, &.{"model.llm"}, "embed.weight") catch |e| switch (e) {
        error.MissingWeight => return packRefuse("the writer reads the release's layout (model.llm.*) only", .{}),
        else => return e,
    };
    defer r.close();
    const plan = load_plan.Load.decide(c, try planFacts(ctx, r.s));
    if (!plan.native_trunk or plan.head != .native_rf or !plan.native_moe)
        return packRefuse("the plan builds no int8 trunk, head or experts: the writer runs at the int8 preset on a NAX device", .{});
    const hidden = c.hidden_size;
    var nb: [256]u8 = undefined;
    for (0..c.num_hidden_layers) |li| {
        const i: u32 = @intCast(li);
        var own: loader.Owned = .{};
        defer own.release();
        var outs: std.ArrayList(RfOut) = .empty;
        const at: At = .{ .r = &r, .o = &own, .layer = i, .release = true, .oq = false, .q8 = false };
        // The trunk, as `loadLayer` reads it.
        inline for (trunk_leaves, trunk_rels) |leaf, rel| {
            const base = try a.dupe(u8, try at.name(&nb, "", "attn." ++ rel));
            const l = try at.proj("self_attn." ++ leaf, "attn." ++ rel, hidden);
            try outs.append(a, try packLinear(&own, r.s, base, &l));
            try w.replaceLinear(base);
        }
        {
            const base = try a.dupe(u8, try at.name(&nb, "", o_rel));
            const l = try at.proj(o_leaf, o_rel, c.num_attention_heads * c.head_dim);
            try outs.append(a, try packLinear(&own, r.s, base, &l));
            try w.replaceLinear(base);
        }
        // A global layer's dynamic convs: the release's bare `[out, in]` projection.
        if (c.global[i]) {
            inline for (.{ "k", "v" }) |x| {
                const rel = "attn." ++ x ++ "_sconv.weight_proj";
                const base = try a.dupe(u8, try at.name(&nb, "", rel));
                const l: Linear = .{ .w = try at.need("", rel) };
                try outs.append(a, try packLinear(&own, r.s, base, &l));
                try w.replaceExact(&.{base});
                try w.noOtherSibling(base, 0);
            }
        }
        // The experts the plan widens or converts; the per-expert multipliers (amax, denominator) stay in the pack.
        const want = plan.layers[i];
        if (want.class == .unknown) return packRefuse("layer {d}: the plan could not read the expert banks' formats", .{i});
        if (want.experts == .widened or want.experts == .converted) {
            var sc_gu: Array = .{};
            var sc_dn: Array = .{};
            const gu = try at.bank(&own, gu_leaf, gu_rel, hidden, &sc_gu);
            const dn = try at.bank(&own, dn_leaf, dn_rel, c.moe_intermediate_size, &sc_dn);
            const gu_base = try a.dupe(u8, try at.name(&nb, "", gu_rel));
            try outs.append(a, try packBank(&own, r.s, gu_base, &gu, hidden, experts_i8.rf_gu_h));
            const dn_base = try a.dupe(u8, try at.name(&nb, "", dn_rel));
            try outs.append(a, try packBank(&own, r.s, dn_base, &dn, c.moe_intermediate_size, experts_i8.rf_dn_h));
            for ([_][]const u8{ gu_base, dn_base }) |bb| {
                try w.replaceExact(&.{ try std.fmt.allocPrint(a, "{s}_weight", .{bb}), try std.fmt.allocPrint(a, "{s}_weight_scale", .{bb}) });
                // The pack's own names for the bank must be free in the source.
                try w.noOtherSibling(bb, 0);
            }
        }
        const shard = try std.fmt.allocPrint(a, "hint8-rf-{d:0>3}.safetensors", .{i});
        try w.addShard(shard, try rfTensors(a, outs.items), &marker);
        log.info("[inkling2_hint8] pack writer: layer {d}: {d} int8 RF tensors in {s}\n", .{ i, outs.items.len, shard });
        _ = mlx.mlx_clear_cache();
    }
    {
        var own: loader.Owned = .{};
        defer own.release();
        const at: At = .{ .r = &r, .o = &own, .release = true, .oq = false, .q8 = false };
        const base = try a.dupe(u8, try at.name(&nb, "", "unembed"));
        const raw = try r.tableAt(base, hidden);
        try own.linear(raw);
        const one = [_]RfOut{try packLinear(&own, r.s, base, &raw)};
        try w.replaceLinear(base);
        try w.addShard("hint8-rf-head.safetensors", try rfTensors(a, &one), &marker);
    }
    // Every other tensor byte for byte, the index, then config.json with the marker (the pack is whole only then).
    const done = try w.finish(256, &pack_suffixes, source);
    log.info("[inkling2_hint8] pack writer: {s}: {d} int8 RF tensors, {d} tensors kept byte for byte, {d} replaced, {d} shards\n", .{ out_dir, done.quantized, done.kept, done.dropped, done.shards });
    return done;
}

// ── the served pack, loaded once a preset (INKLING2_PACK) ──

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;
extern "c" fn fseek(stream: *std.c.FILE, offset: c_long, whence: c_int) c_int;
extern "c" fn ftell(stream: *std.c.FILE) c_long;

/// The host's `PackDir` over a pack folder on disk, by libc reads (the load test's; the server passes its own).
const DiskPack = struct {
    root: []const u8,

    fn of(ctx: ?*anyopaque) *const DiskPack {
        return @ptrCast(@alignCast(ctx.?));
    }

    fn open(ctx: ?*anyopaque, rel: abi.Str) ?*std.c.FILE {
        var buf: [4096]u8 = undefined;
        const p = std.fmt.bufPrint(&buf, "{s}/{s}\x00", .{ of(ctx).root, rel.slice() }) catch return null;
        return std.c.fopen(@ptrCast(p.ptr), "rb");
    }

    fn exists(ctx: ?*anyopaque, rel: abi.Str) callconv(.c) bool {
        const fh = open(ctx, rel) orelse return false;
        _ = std.c.fclose(fh);
        return true;
    }

    fn fileBytes(ctx: ?*anyopaque, rel: abi.Str) callconv(.c) u64 {
        const fh = open(ctx, rel) orelse return 0;
        defer _ = std.c.fclose(fh);
        if (fseek(fh, 0, 2) != 0) return 0;
        const at = ftell(fh);
        return if (at > 0) @intCast(at) else 0;
    }

    fn read(ctx: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
        const fh = open(ctx, rel) orelse return abi.Verdict.refuse(.failed, "missing");
        defer _ = std.c.fclose(fh);
        if (fileBytes(ctx, rel) > cap) return abi.Verdict.refuse(.too_large, "too large");
        len.* = std.c.fread(buf, 1, cap, fh);
        return .{};
    }

    fn header(ctx: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
        const fh = open(ctx, rel) orelse return abi.Verdict.refuse(.failed, "missing");
        defer _ = std.c.fclose(fh);
        var n8: [8]u8 = undefined;
        if (std.c.fread(&n8, 1, 8, fh) != 8) return abi.Verdict.refuse(.failed, "short");
        const hn = std.mem.readInt(u64, &n8, .little);
        if (hn > cap) return abi.Verdict.refuse(.too_large, "too large");
        const want: usize = @intCast(hn);
        len.* = std.c.fread(buf, 1, want, fh);
        return if (len.* == want) .{} else abi.Verdict.refuse(.failed, "short");
    }

    fn list(_: ?*anyopaque, _: abi.Str, _: [*]u8, _: usize, _: *usize) callconv(.c) abi.Verdict {
        return abi.Verdict.refuse(.unsupported, "no listing");
    }

    fn packDir(self: *const DiskPack) abi.PackDir {
        return .{ .ctx = @constCast(self), .exists = exists, .read = read, .safetensors_header = header, .list = list, .file_bytes = fileBytes };
    }
};

/// The pack's tensors, every shard its index names, in one table.
fn packWeights(a: std.mem.Allocator, pdir: *const abi.PackDir, dir: []const u8) !@import("../compat/weights.zig").Weights {
    const wmod = @import("../compat/weights.zig");
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();
    const idx_name = abi.Str.of("model.safetensors.index.json");
    const cap: usize = @intCast(pdir.file_bytes(pdir.ctx, idx_name));
    const buf = try ar.alloc(u8, cap);
    var len: usize = 0;
    if (!pdir.read(pdir.ctx, idx_name, buf.ptr, cap, &len).isOk()) return error.IndexUnreadable;
    const Index = struct { weight_map: std.json.ArrayHashMap([]const u8) };
    const idx = try std.json.parseFromSliceLeaky(Index, ar, buf[0..len], .{ .ignore_unknown_fields = true });
    var all = wmod.Weights.init(a);
    errdefer all.deinit();
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    for (idx.weight_map.map.values()) |shard| {
        if (seen.contains(shard)) continue;
        try seen.put(ar, shard, {});
        var w = try wmod.loadWeightsFile(a, dir, shard);
        var it = w.map.iterator();
        while (it.next()) |e| {
            try all.put(e.key_ptr.*, e.value_ptr.*);
            a.free(e.key_ptr.*);
        }
        w.map.deinit();
    }
    return all;
}

test "gpu-h8: settings: each preset loads the served pack within its bill, with the plan's facts and the kernel counts (INKLING2_PACK)" {
    try kernels.gpuTestStart();
    // No skip: a gate without the pack or without NAX fails here (the design's table-wide check runs on the box).
    const dir = registry.fixture(.INKLING2_PACK) orelse {
        std.debug.print("INKLING2_PACK is unset: the load test needs the served pack\n", .{});
        return error.TestUnexpectedResult;
    };
    if (mlx.noGpuBackend() or !mlx.metalKernelsAvailable() or !verifyQmmNaxAvailable()) {
        std.debug.print("the load test needs a Metal GPU with NAX\n", .{});
        return error.TestUnexpectedResult;
    }
    const a = std.heap.c_allocator;
    const pack: DiskPack = .{ .root = dir };
    const pdir = pack.packDir();
    var cfg_buf: [1 << 20]u8 = undefined;
    var cfg_len: usize = 0;
    try std.testing.expect(pdir.read(pdir.ctx, abi.Str.of("config.json"), &cfg_buf, cfg_buf.len, &cfg_len).isOk());
    const preset_var = registry.prefix ++ "PRESET";
    defer _ = unsetenv(preset_var);
    for ([_][:0]const u8{ "exact", "int8" }) |preset| {
        std.debug.print("gpu-h8: load test {s}: parse\n", .{preset});
        _ = setenv(preset_var, preset.ptr, 1);
        var parsed: abi.Parsed = .{};
        try std.testing.expect(config.parse(&pdir, abi.Str.of(cfg_buf[0..cfg_len]), .{}, null, false, &parsed).isOk());
        defer config.freeParsed(&parsed);
        std.debug.print("gpu-h8: load test {s}: weights\n", .{preset});
        var w = try packWeights(a, &pdir, dir);
        defer w.deinit();
        const src = w.source();
        const s = mlx.gpuStream();
        const ctx: abi.LoadCtx = .{ .model_dir = abi.Str.of(dir), .dir = &pdir, .parsed = &parsed, .stream = .{ .ctx = s.ctx }, .weights = &src };
        var out: abi.Verdict = .{};
        std.debug.print("gpu-h8: load test {s}: load ({d} tensors)\n", .{ preset, w.count() });
        const mp = load(&ctx, &out) orelse {
            // A load whose build exceeds its plan (load_plan.checkBuilt) or whose settings refuse fails here, by name.
            std.debug.print("preset {s}: the load failed: {s}\n", .{ preset, out.why.slice() });
            return error.TestUnexpectedResult;
        };
        // A failed expectation below still unloads, so no later test finds a load serving.
        var unloaded = false;
        defer if (!unloaded) unload(mp);
        std.debug.print("gpu-h8: load test {s}: loaded\n", .{preset});
        const int8 = std.mem.eql(u8, preset, "int8");
        const f = registry.facts();
        try std.testing.expect(f.known and f.nax and f.fused);
        try std.testing.expectEqual(@as(u32, kernels.all_kernels.len), f.kernels_all);
        try std.testing.expect(f.kernels_plugin > 0 and f.kernels_plugin < f.kernels_all);
        try std.testing.expectEqual(int8, f.trunk_cached);
        try std.testing.expectEqual(int8, f.int8_gemv);
        try std.testing.expect(registry.record() != null);
        const plan = load_plan.serving orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(int8, plan.native_trunk);
        try std.testing.expect(plan.widened <= 7);
        // Nothing launched outside a forward is recorded: the load leaves no lever eligible.
        try std.testing.expect(registry.siteBug(registry.record().?) == null);
        unloaded = true;
        unload(mp);
        // One load at a time: the record and the plan end with the load.
        try std.testing.expect(registry.record() == null and load_plan.serving == null);
    }
}

// ── the hint8-rf pack: the writer's tensors read back by the loader, and the standard's test rows ──

extern "c" fn mkdtemp(template: [*:0]u8) ?[*:0]u8;

/// A test's scratch folder: a source (`src/`) and the pack TurboNAX's writer makes of it (`out/`); the test removes
/// the files and folders it made.
const PackScratch = struct {
    tmpl: [31:0]u8 = "/tmp/inkling2-hint8-pack-XXXXXX".*,
    dir: []const u8 = "",

    fn make(p: *PackScratch) !void {
        p.dir = std.mem.span(mkdtemp(&p.tmpl) orelse return error.TestUnexpectedResult);
    }

    fn done(p: *PackScratch, a: std.mem.Allocator) void {
        for (pack_scratch_files) |rel| {
            if (pack_files.pathZ(a, p.dir, rel)) |f| {
                _ = std.c.unlink(f.ptr);
            } else |_| {}
        }
        for ([_][]const u8{ "src", "out" }) |rel| {
            if (pack_files.pathZ(a, p.dir, rel)) |d| {
                _ = std.c.rmdir(d.ptr);
            } else |_| {}
        }
        _ = std.c.rmdir(&p.tmpl);
    }
};

const pack_shard = "hint8-rf-test.safetensors";
const pack_scratch_files = [_][]const u8{ "src/config.json", "src/model.safetensors", "out/config.json", "out/model.safetensors.index.json", "out/model.safetensors", "out/" ++ pack_shard };

/// Reads `dir/name` whole.
fn readAll(a: std.mem.Allocator, dir: []const u8, name: []const u8) ![]u8 {
    const fin = try pack_files.openIn(a, dir, name);
    defer _ = std.c.fclose(fin.f);
    var bytes: std.ArrayList(u8) = .empty;
    var buf: [1 << 16]u8 = undefined;
    while (true) {
        const n = std.c.fread(&buf, 1, buf.len, fin.f);
        try bytes.appendSlice(a, buf[0..n]);
        if (n < buf.len) break;
    }
    return bytes.items;
}

/// `outs` written as a hint8-rf pack by TurboNAX's writer (`turbonax.pack.writer`) from a scratch source that holds the
/// tensors they replace (a projection's `.weight`, a bank's `_weight` and `_weight_scale`) and one tensor it keeps;
/// the pack's converted shard read back as the host reads a pack (MLX's safetensors load), and the marker read back
/// from the pack's config.json.
fn packRoundTrip(a: std.mem.Allocator, dir: []const u8, outs: []const RfOut) !struct { w: @import("../compat/weights.zig").Weights, marker: hint8_rf.Marker } {
    const src = try std.fmt.allocPrint(a, "{s}/src", .{dir});
    const out = try std.fmt.allocPrint(a, "{s}/out", .{dir});
    if (std.c.mkdir((try a.dupeSentinel(u8, src, 0)).ptr, 0o755) != 0) return error.TestUnexpectedResult;
    const one = [_]u8{0x5A};
    var adds: std.ArrayList(pack_files.Add) = .empty;
    for (outs) |t| switch (t.kind) {
        .linear => try adds.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.weight", .{t.base}), .dtype = "U8", .shape = &.{1}, .bytes = &one }),
        .bank => for ([_][]const u8{ "_weight", "_weight_scale" }) |sfx| {
            try adds.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}{s}", .{ t.base, sfx }), .dtype = "U8", .shape = &.{1}, .bytes = &one });
        },
    };
    try adds.append(a, .{ .name = "model.llm.norm.weight", .dtype = "U8", .shape = &.{1}, .bytes = &one });
    {
        const f = try pack_files.createOut(a, src, "model.safetensors");
        const none: std.StringHashMapUnmanaged(void) = .empty;
        _ = try pack_files.writeShard(a, @as(?pack_files.FileIn, null), 0, .{}, &none, adds.items, f);
        if (std.c.fclose(f.f) != 0) return error.TestUnexpectedResult;
        const cf = try pack_files.createOut(a, src, "config.json");
        try cf.writeAll("{\"model_type\": \"inkling2_loop\"}\n");
        if (std.c.fclose(cf.f) != 0) return error.TestUnexpectedResult;
    }
    var w = try pack_writer.Writer.init(gpa, src, out);
    defer w.deinit();
    const marker = try pack_writer.markerOf(a, 256, &pack_suffixes);
    for (outs) |t| switch (t.kind) {
        .linear => try w.replaceLinear(t.base),
        .bank => try w.replaceExact(&.{ try std.fmt.allocPrint(a, "{s}_weight", .{t.base}), try std.fmt.allocPrint(a, "{s}_weight_scale", .{t.base}) }),
    };
    try w.addShard(pack_shard, try rfTensors(a, outs), &marker);
    const done = try w.finish(256, &pack_suffixes, "test");
    try std.testing.expectEqual(@as(u32, @intCast(outs.len)), done.quantized);
    try std.testing.expectEqual(@as(u32, 1), done.kept);
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, a, try readAll(a, out, "config.json"), .{});
    const m = switch (hint8_rf.parse(doc.object)) {
        .ok => |mk| mk,
        else => return error.TestUnexpectedResult,
    };
    return .{ .w = try @import("../compat/weights.zig").loadWeightsFile(gpa, out, pack_shard), .marker = m };
}

/// Each of `outs` read back by the loader (`loader.rfTensorOf`, rules 22 to 24) is its load-time buffers, codes and
/// scales bit for bit; a projection's padded copy (`quantizeLinearRfPadded`, the buffers the load keeps) is the one the
/// source gives (`want_padded`, null for a bank).
fn expectReadBack(src: *const @import("mlx_serve").abi.quant.Source, m: *const hint8_rf.Marker, outs: []const RfOut, want_padded: []const ?hint8_trunk.RfWeight) !void {
    for (outs, want_padded) |t, wp| {
        const got = (try loader.rfTensorOf(src, m, t.base, t.kind, t.h)) orelse {
            std.debug.print("{s}: the loader does not read it as HINT8-RF\n", .{t.base});
            return error.TestUnexpectedResult;
        };
        defer _ = mlx.mlx_array_free(got.w);
        defer _ = mlx.mlx_array_free(got.s);
        try ops.expectBitEqual(got.w, t.w);
        try ops.expectBitEqual(got.s, t.s);
        if (wp) |want| {
            const lin: Linear = .{ .w = got.w, .s = got.s, .pack_rf = true };
            var pad = (try hint8_trunk.quantizeLinearRfPadded(&lin, mlx.gpuStream())) orelse return error.TestUnexpectedResult;
            defer pad.deinit();
            try std.testing.expectEqual(want.n, pad.n);
            try std.testing.expectEqual(want.w_n, pad.w_n);
            try ops.expectBitEqual(pad.wq, want.wq);
            try ops.expectBitEqual(pad.ws, want.ws);
        }
        std.debug.print("gpu-h8: hint8-rf pack: {s} ({s}, h {d}) reads back bit for bit\n", .{ t.base, @tagName(t.kind), t.h });
    }
}

fn affine8Parts(g: *ops.Graph, x: Array, gs: c_int) ![3]Array {
    var qv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qv);
    try mlx.check(mlx.mlx_quantize(&qv, x, mlx.mlx_optional_int.some(gs), mlx.mlx_optional_int.some(8), "affine", .{}, g.s));
    var parts: [3]Array = .{ .{}, .{}, .{} };
    for (0..mlx.mlx_vector_array_size(qv)) |pi| {
        var arr = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&arr, qv, pi));
        parts[pi] = try g.adopt(arr);
    }
    return parts;
}

fn packNaxOrSkip(what: []const u8) !void {
    if (mlx.noGpuBackend() or !mlx.metalKernelsAvailable() or !verifyQmmNaxAvailable()) {
        std.debug.print("gpu-h8: hint8-rf pack: {s}: SKIPPED, it needs a Metal GPU with NAX\n", .{what});
        return error.SkipZigTest;
    }
}

test "gpu-h8: hint8-rf pack: a fixture's projections and banks, written by the pack writer and read back by the loader, are the load-time buffers bit for bit" {
    try kernels.gpuTestStart();
    // The whole writer compiles with the gate's tests (the pack-hint8 step runs it).
    _ = &writeHint8Pack;
    try packNaxOrSkip("fixture");
    // The load-time conversions run in a forward of this test's rows (a lever's gate reads the running forward).
    var fwd: registry.Fwd = .{ .phase = .prompt, .rows = 1 };
    const prev_fwd = registry.enter(&fwd);
    defer registry.leave(prev_fwd);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const s = mlx.gpuStream();
    var g = ops.Graph.init(gpa, s);
    defer g.deinit();
    var own: loader.Owned = .{};
    defer own.release();
    var kk: [4]Array = undefined;
    for (&kk, 0..) |*kx, i| kx.* = try g.call(mlx.mlx_random_key, .{0x48385246 + i});
    // A dense projection whose rows the load pads (96 to 128), an affine 8-bit projection, an affine 8-bit gate_up
    // bank (the Metal converter) and a dense down bank at h 64.
    const dense: Linear = .{ .w = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 96, 2304 }, 2, .bfloat16, 0, 0.05, kk[0] }) };
    const ap = try affine8Parts(&g, try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 192, 2304 }, 2, .bfloat16, 0, 0.05, kk[1] }), 64);
    const affine: Linear = .{ .w = ap[0], .s = ap[1], .b = ap[2], .bits = 8, .group_size = 64, .mode = .affine };
    const bp = try affine8Parts(&g, try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 2, 256, 2304 }, 3, .bfloat16, 0, 0.04, kk[2] }), 64);
    const gu: b.moe.Bank = .{ .w = bp[0], .s = bp[1], .b = bp[2], .qp = .{ .bits = 8, .group_size = 64, .mode = .affine } };
    const dn: b.moe.Bank = .{ .w = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 2, 2304, 256 }, 3, .bfloat16, 0, 0.04, kk[3] }), .qp = .{ .bits = 16, .group_size = 0 } };
    try ops.evalMany(&.{ dense.w, affine.w, gu.w, dn.w });
    const outs = [_]RfOut{
        try packLinear(&own, s, "model.llm.layers.0.attn.wq_du", &dense),
        try packLinear(&own, s, "model.llm.layers.0.attn.wo_ud", &affine),
        try packBank(&own, s, "model.llm.layers.0." ++ gu_rel, &gu, 2304, experts_i8.rf_gu_h),
        try packBank(&own, s, "model.llm.layers.0." ++ dn_rel, &dn, 256, experts_i8.rf_dn_h),
    };
    // The writer keeps the source's rows: 96, not the load's 128.
    try std.testing.expectEqual(@as(c_int, 96), ops.shape(outs[0].w)[0]);
    // The load-time buffers: each conversion as the load runs it, from the source.
    var want_dense = (try hint8_trunk.quantizeLinearRfPadded(&dense, s)).?;
    defer want_dense.deinit();
    var want_affine = (try hint8_trunk.quantizeLinearRfPadded(&affine, s)).?;
    defer want_affine.deinit();
    try std.testing.expectEqual(@as(c_int, 128), want_dense.w_n);
    var load_own: loader.Owned = .{};
    defer load_own.release();
    const gu_load = try experts_i8.convertRf(&load_own, s, &gu, 2304, experts_i8.rf_gu_h);
    const dn_load = try experts_i8.convertRf(&load_own, s, &dn, 256, experts_i8.rf_dn_h);
    try ops.expectBitEqual(outs[2].w, gu_load.q);
    try ops.expectBitEqual(outs[2].s, gu_load.s);
    try ops.expectBitEqual(outs[3].w, dn_load.q);
    try ops.expectBitEqual(outs[3].s, dn_load.s);
    var scratch: PackScratch = .{};
    try scratch.make();
    defer scratch.done(a);
    var rt = try packRoundTrip(a, scratch.dir, &outs);
    defer rt.w.deinit();
    try std.testing.expectEqual(@as(u32, 8), rt.w.count());
    const src = rt.w.source();
    const wants = [_]?hint8_trunk.RfWeight{ want_dense, want_affine, null, null };
    try expectReadBack(&src, &rt.marker, &outs, &wants);
    // The loader refuses the down bank read at the gate_up's h (the marker gives 64).
    try std.testing.expectError(error.Hint8RfTensorRefused, loader.rfTensorOf(&src, &rt.marker, outs[3].base, .bank, 256));
}

test "gpu-h8: hint8-rf pack: the standard's I8-H256-RF and I8-H64-RF test rows through the load-time quantizers give its codes and scales" {
    try kernels.gpuTestStart();
    if (mlx.noGpuBackend() or !mlx.metalKernelsAvailable()) {
        std.debug.print("gpu-h8: hint8-rf pack: test rows: SKIPPED, they need a Metal GPU\n", .{});
        return error.SkipZigTest;
    }
    var fwd: registry.Fwd = .{ .phase = .prompt, .rows = 1 };
    const prev_fwd = registry.enter(&fwd);
    defer registry.leave(prev_fwd);
    const s = mlx.gpuStream();
    // The standard's rows (Row-scaled HINT8): x[k] = ((73k + seed) mod 255 - 127) / 16, and the codes and scale its
    // reference quantizer gives.
    const Row = struct { k: c_int, h: c_int, seed: i32, scale: u32, first: [16]i8, last: [8]i8, sum: i64, abs_sum: i64 };
    const rows = [_]Row{
        .{ .k = 256, .h = 256, .seed = 11, .scale = 0x3DDEFDFC, .first = .{ 36, 48, -8, 6, 9, 70, -20, -10, -62, 6, -66, 82, -88, -57, 69, 9 }, .last = .{ 40, 18, -38, -69, -96, 51, -10, 3 }, .sum = 1077, .abs_sum = 8739 },
        .{ .k = 128, .h = 64, .seed = 5, .scale = 0x3DEE3C79, .first = .{ 83, 7, -50, 50, -4, 28, 19, 11, -45, 29, 29, 23, -61, -22, -4, 25 }, .last = .{ -17, 13, 57, 57, -6, -47, 45, 0 }, .sum = 699, .abs_sum = 4017 },
    };
    for (rows) |row| {
        var x: [256]f32 = undefined;
        const k: usize = @intCast(row.k);
        for (x[0..k], 0..) |*v, i| v.* = @as(f32, @floatFromInt(@mod(@as(i32, @intCast(i)) * 73 + row.seed, 255) - 127)) / 16.0;
        const bank_x = mlx.mlx_array_new_data(&x, &[_]c_int{ 1, 1, row.k }, 3, .float32);
        defer _ = mlx.mlx_array_free(bank_x);
        // The expert banks' load-time conversion (`experts_i8.convertRf`) at the row's h; at h 256 the trunk's too
        // (`hint8_trunk.quantizeLinearRf`, whose h is K's largest power of two to 256).
        var own: loader.Owned = .{};
        defer own.release();
        const bk = try experts_i8.convertRf(&own, s, &.{ .w = bank_x, .qp = .{ .bits = 16, .group_size = 0 } }, row.k, row.h);
        var got: [2][2]Array = .{ .{ bk.q, bk.s }, .{ .{}, .{} } };
        var trunk: ?hint8_trunk.RfWeight = null;
        defer if (trunk) |*t| t.deinit();
        if (row.h == 256) {
            const lin_x = mlx.mlx_array_new_data(&x, &[_]c_int{ 1, row.k }, 2, .float32);
            defer _ = mlx.mlx_array_free(lin_x);
            trunk = (try hint8_trunk.quantizeLinearRf(&.{ .w = lin_x }, s, true)) orelse return error.TestUnexpectedResult;
            got[1] = .{ trunk.?.wq, trunk.?.ws };
        }
        for (got, 0..) |pair, which| {
            if (pair[0].ctx == null) continue;
            var g = ops.Graph.init(gpa, s);
            defer g.deinit();
            const q = try g.contiguous(try g.reshape(pair[0], &.{row.k}));
            const sc = try g.contiguous(try g.astype(try g.reshape(pair[1], &.{1}), .float32));
            try ops.evalMany(&.{ q, sc });
            const codes: []const i8 = @ptrCast((mlx.mlx_array_data_uint8(q) orelse return error.NoData)[0..k]);
            const scale = (mlx.mlx_array_data_float32(sc) orelse return error.NoData)[0];
            var sum: i64 = 0;
            var abs_sum: i64 = 0;
            for (codes) |cv| {
                sum += cv;
                abs_sum += if (cv < 0) -@as(i64, cv) else cv;
            }
            std.debug.print("gpu-h8: I8-H{d}-RF K={d} via {s}: scale 0x{X:0>8}, codes[0..7] {any}, sum {d}, sum|c| {d}\n", .{ row.h, row.k, if (which == 0) "experts_i8.convertRf" else "hint8_trunk.quantizeLinearRf", @as(u32, @bitCast(scale)), codes[0..8], sum, abs_sum });
            try std.testing.expectEqual(row.scale, @as(u32, @bitCast(scale)));
            try std.testing.expectEqualSlices(i8, &row.first, codes[0..16]);
            try std.testing.expectEqualSlices(i8, &row.last, codes[k - 8 .. k]);
            try std.testing.expectEqual(row.sum, sum);
            try std.testing.expectEqual(row.abs_sum, abs_sum);
        }
    }
}

test "gpu-h8: hint8-rf pack: one real layer of each kind from INKLING2_PACK, written and read back, is the load-time buffers bit for bit" {
    try kernels.gpuTestStart();
    const dir = registry.fixture(.INKLING2_PACK) orelse {
        std.debug.print("gpu-h8: hint8-rf pack: real layers: SKIPPED, INKLING2_PACK is unset\n", .{});
        return error.SkipZigTest;
    };
    try packNaxOrSkip("real layers");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const pack: DiskPack = .{ .root = dir };
    const pdir = pack.packDir();
    var cfg_buf: [1 << 20]u8 = undefined;
    var cfg_len: usize = 0;
    try std.testing.expect(pdir.read(pdir.ctx, abi.Str.of("config.json"), &cfg_buf, cfg_buf.len, &cfg_len).isOk());
    const preset_var = registry.prefix ++ "PRESET";
    _ = setenv(preset_var, "int8", 1);
    defer _ = unsetenv(preset_var);
    var parsed: abi.Parsed = .{};
    try std.testing.expect(config.parse(&pdir, abi.Str.of(cfg_buf[0..cfg_len]), .{}, null, false, &parsed).isOk());
    defer config.freeParsed(&parsed);
    const c = config.of(&parsed);
    var w = try packWeights(gpa, &pdir, dir);
    defer w.deinit();
    const wsrc = w.source();
    const s = mlx.gpuStream();
    const ctx: abi.LoadCtx = .{ .model_dir = abi.Str.of(dir), .dir = &pdir, .parsed = &parsed, .stream = .{ .ctx = s.ctx }, .weights = &wsrc };
    var r = try loader.Reader.open(&ctx, c.block_json, &.{"model.llm"}, "embed.weight");
    defer r.close();
    const plan = load_plan.Load.decide(c, try planFacts(&ctx, r.s));
    try std.testing.expect(plan.native_trunk and plan.head == .native_rf and plan.native_moe);
    var fwd: registry.Fwd = .{ .phase = .prompt, .rows = 1 };
    const prev_fwd = registry.enter(&fwd);
    defer registry.leave(prev_fwd);
    var own: loader.Owned = .{};
    defer own.release();
    var nb: [256]u8 = undefined;
    // Layer 0's q and o, the first global layer's dynamic conv projection, the head, and the first layer whose experts
    // the plan converts or widens: its gate_up (h 256) and down (h 64).
    const g_layer: u32 = for (0..c.num_hidden_layers) |li| {
        if (c.global[li]) break @intCast(li);
    } else return error.TestUnexpectedResult;
    const e_layer: u32 = for (0..c.num_hidden_layers) |li| {
        if (plan.layers[li].experts == .converted or plan.layers[li].experts == .widened) break @intCast(li);
    } else return error.TestUnexpectedResult;
    const at0: At = .{ .r = &r, .o = &own, .layer = 0, .release = true, .oq = false, .q8 = false };
    const atg: At = .{ .r = &r, .o = &own, .layer = g_layer, .release = true, .oq = false, .q8 = false };
    const ate: At = .{ .r = &r, .o = &own, .layer = e_layer, .release = true, .oq = false, .q8 = false };
    const ath: At = .{ .r = &r, .o = &own, .release = true, .oq = false, .q8 = false };
    const q_lin = try at0.proj("self_attn.q_proj", "attn.wq_du", c.hidden_size);
    const o_lin = try at0.proj(o_leaf, o_rel, c.num_attention_heads * c.head_dim);
    const conv_lin: Linear = .{ .w = try atg.need("", "attn.k_sconv.weight_proj") };
    const head_lin = try r.tableAt(try a.dupe(u8, try ath.name(&nb, "", "unembed")), c.hidden_size);
    try own.linear(head_lin);
    var sc_gu: Array = .{};
    var sc_dn: Array = .{};
    const gu = try ate.bank(&own, gu_leaf, gu_rel, c.hidden_size, &sc_gu);
    const dn = try ate.bank(&own, dn_leaf, dn_rel, c.moe_intermediate_size, &sc_dn);
    const lins = [_]*const Linear{ &q_lin, &o_lin, &conv_lin, &head_lin };
    const lin_names = [_][]const u8{
        try a.dupe(u8, try at0.name(&nb, "", "attn.wq_du")),
        try a.dupe(u8, try at0.name(&nb, "", o_rel)),
        try a.dupe(u8, try atg.name(&nb, "", "attn.k_sconv.weight_proj")),
        try a.dupe(u8, try ath.name(&nb, "", "unembed")),
    };
    var outs: [6]RfOut = undefined;
    var want: [6]?hint8_trunk.RfWeight = @splat(null);
    defer for (&want) |*wp| if (wp.*) |*x| x.deinit();
    for (lins, lin_names, 0..) |l, n, i| {
        outs[i] = try packLinear(&own, s, n, l);
        want[i] = (try hint8_trunk.quantizeLinearRfPadded(l, s)) orelse return error.TestUnexpectedResult;
    }
    outs[4] = try packBank(&own, s, try a.dupe(u8, try ate.name(&nb, "", gu_rel)), &gu, c.hidden_size, experts_i8.rf_gu_h);
    outs[5] = try packBank(&own, s, try a.dupe(u8, try ate.name(&nb, "", dn_rel)), &dn, c.moe_intermediate_size, experts_i8.rf_dn_h);
    var load_own: loader.Owned = .{};
    defer load_own.release();
    for ([_]*const b.moe.Bank{ &gu, &dn }, [_]u32{ c.hidden_size, c.moe_intermediate_size }, [_]c_int{ experts_i8.rf_gu_h, experts_i8.rf_dn_h }, outs[4..6]) |bk, k, h, t| {
        const l = try experts_i8.convertRf(&load_own, s, bk, @intCast(k), h);
        try ops.expectBitEqual(t.w, l.q);
        try ops.expectBitEqual(t.s, l.s);
    }
    // TurboNAX's retrofit reference on these real tensors (`turbonax.suite.retrofitDiff`): each packed projection and
    // bank's conversion against the source's dequantize then the formats' quantizer, every code and scale bit for bit,
    // over its first 256 rows (a bank: its first two experts).
    const Src = turbonax.pack.retrofit.Source;
    var n_retro: usize = 0;
    for (lins, outs[0..4]) |l, t| {
        const sk: Src = if (l.s.ctx == null) continue else if (l.mode == .mxfp8 and l.bits == 8) .mxfp8 else if (l.mode == .affine and l.bits == 8) .affine8 else continue;
        const sh = ops.shape(t.w);
        const qa: turbonax.QuantI8 = .{ .q = t.w, .s = t.s };
        const rows: usize = @min(@as(usize, @intCast(sh[0])), 256);
        const bad = try turbonax.suite.retrofitDiff(.{ .src = sk, .w = l.w, .sc = l.s, .bi = if (sk == .affine8 and l.b.ctx != null) l.b else null }, &qa, .{ .h = 256, .scale = .row }, rows, @intCast(sh[1]), s);
        std.debug.print("gpu-h8: hint8-rf pack: {s} ({s}) vs the retrofit reference, {d} rows: {d} values differ\n", .{ t.base, @tagName(sk), rows, bad });
        try std.testing.expectEqual(@as(usize, 0), bad);
        n_retro += 1;
    }
    for ([_]*const b.moe.Bank{ &gu, &dn }, outs[4..6]) |bk, t| {
        const sk: Src = if (bk.s.ctx == null) continue else if (bk.qp.mode == .nvfp4 and bk.qp.bits == 4) .nvfp4 else if (bk.qp.mode == .mxfp8 and bk.qp.bits == 8) .mxfp8 else if (bk.qp.mode == .affine and bk.qp.bits == 8) .affine8 else continue;
        const sh = ops.shape(t.w);
        const qa: turbonax.QuantI8 = .{ .q = t.w, .s = t.s };
        const rows: usize = 2 * @as(usize, @intCast(sh[1]));
        const bad = try turbonax.suite.retrofitDiff(.{ .src = sk, .w = bk.w, .sc = bk.s, .bi = if (sk == .affine8 and bk.b.ctx != null) bk.b else null }, &qa, .{ .h = t.h, .scale = .row }, rows, @intCast(sh[2]), s);
        std.debug.print("gpu-h8: hint8-rf pack: {s} ({s}, h {d}) vs the retrofit reference, {d} rows: {d} values differ\n", .{ t.base, @tagName(sk), t.h, rows, bad });
        try std.testing.expectEqual(@as(usize, 0), bad);
        n_retro += 1;
    }
    std.debug.print("gpu-h8: hint8-rf pack: real layers: layer 0 (q, o), global layer {d} (k conv), the head, experts of layer {d}; {d} packed tensors checked against the retrofit reference\n", .{ g_layer, e_layer, n_retro });
    var scratch: PackScratch = .{};
    try scratch.make();
    defer scratch.done(a);
    var rt = try packRoundTrip(a, scratch.dir, &outs);
    defer rt.w.deinit();
    const src = rt.w.source();
    try expectReadBack(&src, &rt.marker, &outs, &want);
}

test "pack-hint8: write the hint8-rf pack of the release at INKLING2_PACK into INKLING2_PACK_OUT (INKLING2_PACK_SOURCE names its source)" {
    try kernels.gpuTestStart();
    // The pack-hint8 step (not a gate): no skip, a missing input fails by name.
    const dir = registry.fixture(.INKLING2_PACK) orelse {
        std.debug.print("pack-hint8: INKLING2_PACK (the release) is unset\n", .{});
        return error.TestUnexpectedResult;
    };
    const out = registry.fixture(.INKLING2_PACK_OUT) orelse {
        std.debug.print("pack-hint8: INKLING2_PACK_OUT (a new folder outside the release) is unset\n", .{});
        return error.TestUnexpectedResult;
    };
    if (mlx.noGpuBackend() or !mlx.metalKernelsAvailable() or !verifyQmmNaxAvailable()) {
        std.debug.print("pack-hint8: the writer needs a Metal GPU with NAX (the int8 preset's plan)\n", .{});
        return error.TestUnexpectedResult;
    }
    const source = registry.fixture(.INKLING2_PACK_SOURCE) orelse std.fs.path.basename(dir);
    const pack: DiskPack = .{ .root = dir };
    const pdir = pack.packDir();
    var cfg_buf: [1 << 20]u8 = undefined;
    var cfg_len: usize = 0;
    try std.testing.expect(pdir.read(pdir.ctx, abi.Str.of("config.json"), &cfg_buf, cfg_buf.len, &cfg_len).isOk());
    const preset_var = registry.prefix ++ "PRESET";
    _ = setenv(preset_var, "int8", 1);
    defer _ = unsetenv(preset_var);
    var parsed: abi.Parsed = .{};
    try std.testing.expect(config.parse(&pdir, abi.Str.of(cfg_buf[0..cfg_len]), .{}, null, false, &parsed).isOk());
    defer config.freeParsed(&parsed);
    var w = try packWeights(gpa, &pdir, dir);
    defer w.deinit();
    const wsrc = w.source();
    const s = mlx.gpuStream();
    const ctx: abi.LoadCtx = .{ .model_dir = abi.Str.of(dir), .dir = &pdir, .parsed = &parsed, .stream = .{ .ctx = s.ctx }, .weights = &wsrc };
    const done = try writeHint8Pack(&ctx, out, source);
    std.debug.print("pack-hint8: {s}: {d} int8 RF tensors, {d} source tensors kept byte for byte, {d} replaced, {d} shards, {d} data bytes\n", .{ out, done.quantized, done.kept, done.dropped, done.shards, done.bytes });
    try std.testing.expect(done.quantized > 0 and done.dropped > 0 and done.kept > 0);
}

test "mlx-free: engine: TREE_WIDTH_B4 and TREE_WIDTH_B8 move only 3..8 lanes' rows, and PRE_DRAFT_CONC and DFLASH_BATCH never open at one slot" {
    const t = std.testing;
    const scope = registry.testScope();
    defer scope.end();
    defer registry.testReset();
    // DFLASH_BATCH is int8-only: the whole test, baseline included, runs under the int8 preset.
    registry.testInt8Preset();
    var base: [9][2]u32 = undefined;
    for (1..9) |n| for (0..2) |sm| {
        base[n][sm] = treeWidthOn(n, sm == 1, true);
    };
    registry.testInt(.TREE_WIDTH_B4, 8);
    registry.testInt(.TREE_WIDTH_B8, 8);
    for (1..9) |n| for (0..2) |sm| {
        const got = treeWidthOn(n, sm == 1, true);
        // One and two lanes, and sampled rounds, keep the rule; greedy 3..8 lanes take the knob within packed_rows.
        if (n <= 2 or sm == 1) try t.expectEqual(base[n][sm], got) else try t.expectEqual(@as(u32, 8), got);
    };
    // A width whose rows pass packed_rows keeps the rule.
    registry.testInt(.TREE_WIDTH_B8, 16);
    for (5..9) |n| try t.expectEqual(base[n][0], treeWidthOn(n, false, true));
    // Without the tensor unit the knobs do nothing.
    for (1..9) |n| try t.expectEqual(if (n == 1) @as(u32, 8) else if (n <= 4) @as(u32, 5) else @as(u32, 4), treeWidthOn(n, false, false));

    // PRE_DRAFT_CONC (a group's pre-draft) and DFLASH_BATCH (a batched draft's kernels) open at 2..8 slots only: at
    // one slot their take is null, so the one-slot round and draft run as with the rows off.
    registry.testBool(.PRE_DRAFT_CONC, true);
    registry.testBool(.DFLASH_BATCH, true);
    {
        var one: registry.Fwd = .{ .phase = .step, .rows = 8, .n_slots = 1, .verify = true };
        const prev = registry.enter(&one);
        defer registry.leave(prev);
        try t.expect(registry.take(.PRE_DRAFT_CONC) == null);
        try t.expect(registry.take(.DFLASH_BATCH) == null);
    }
    {
        var two: registry.Fwd = .{ .phase = .step, .rows = 16, .n_slots = 2, .verify = true };
        const prev = registry.enter(&two);
        defer registry.leave(prev);
        try t.expect(registry.take(.PRE_DRAFT_CONC) != null);
        try t.expect(registry.take(.DFLASH_BATCH) != null);
        // A sampled group drafts each round afresh.
        two.sampled = true;
        try t.expect(registry.take(.PRE_DRAFT_CONC) == null);
    }
}

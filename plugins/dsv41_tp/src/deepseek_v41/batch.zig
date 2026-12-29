//! One trunk pass for a plain decode batch or a group of draft blocks. Each rank follows the host's slot order,
//! with each slot's rows together in token order. Each layer sums attention and experts once across the batch,
//! and the output head gathers once. The kernels can split a large batch into smaller launches.
//!
//! Plain steps and group verifies run the head once across all slots, even when drafts take the batch past 16 rows.
//! Each request keeps its own position, window, pool, picks and attention scores.
//! Both ranks and repeats of a batch agree bit for bit. Up to 32 rows a row's bits follow from its request, its place
//! and the batch's shape alone. From 33 rows the pick widths beside it (`attentionParts`) and the expert vote can change
//! them too. Another shape rounds differently.
//!
//! Each slot takes its rows in order, each before the next reads it. A verify's rows share their products too, so they
//! round apart from the plain steps'.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const log = kit.log;
const dsv41 = @import("deepseek_v41.zig");
const ablation = @import("ablation.zig");
const engram = @import("engram.zig");
const round = @import("round.zig");
const engram_wide = @import("engram_wide.zig");
const engram_parts = @import("engram_parts.zig");
const sampled = @import("sampled.zig");
const expert_vote = @import("expert_vote.zig");
const dspark = @import("dspark.zig");
const dkern = @import("decode/decode.zig");
const narrow = @import("narrow.zig");
const group_index = @import("group_index.zig");
const early_work = @import("start.zig");
const late_rows = @import("late_rows.zig");
const wob = @import("decode/wo_b.zig");
const gtwin = @import("decode/gemv_twin.zig");

const A = mlx.mlx_array;
const none: A = .{ .ctx = null };
const Model = dsv41.Dsv41Model;
const Scope = dsv41.Scope;
const State = dsv41.State;
const Split = dsv41.Split;

/// The most requests one plain step takes. A group can have more rows, up to a ring's slack per slot.
pub const max_states = 32;
pub const verify_rows = dsv41.RING_SLACK;
/// The most rows of a round the server scores itself: sixteen requests' longest blocks. More requests share them.
pub const split_rows = round.default_slots * verify_rows;
/// The most rows one pass takes.
pub const max_rows = @max(max_states, split_rows, dkern.moe_nax.max_rows);
comptime {
    if (engram.HELD_ROWS < @as(usize, max_rows) * 32) @compileError("a wide round's Engram rows pass the LRU by: raise HELD_ROWS");
}
/// The product twins and experts have independent launch limits.
const launch_rows = @min(gtwin.max_rows, dkern.qmv_twin.max_rows);

const merge_rows = dsv41.patched(dsv41.ATTN_MERGE_SOURCE, "meta[0] + i", "meta[i]");

/// Two attention launches with the same split count. Select the input block
/// once per row. Only the input index is local, so output and RoPE positions
/// keep their original sequence across the block boundary.
fn buildSplitMerge() !mlx.mlx_fast_metal_kernel {
    const source = comptime dsv41.patched(merge_rows,
        \\const int H = pm_shape[1];
        \\const size_t base = (size_t(i) * H + h) * S;
    ,
        \\const int H = left_m_shape[1], first_rows = left_m_shape[0];
        \\const bool use_right = i >= first_rows;
        \\const device float* pacc = use_right ? right_acc : left_acc;
        \\const device float* pm = use_right ? right_m : left_m;
        \\const device float* pl = use_right ? right_l : left_l;
        \\const size_t base = (size_t(use_right ? i - first_rows : i) * H + h) * S;
    );
    return dsv41.buildKernel("dsv41tp_split_merge", &.{ "left_acc", "left_m", "left_l", "right_acc", "right_m", "right_l", "sink", "meta", "periods" }, &.{"out"}, source, dsv41.UNROPE_HEADER);
}

/// What a step over several requests launches that one request's step does not.
pub const Kernels = struct {
    /// One hc expand for the FFN mixes of 17 rows to a round's limit.
    wide_hc: bool = false,
    /// The experts' matrix-unit launches at `dkern.moe_nax.serves` rows; null: the twin launches in parts of `dsv41.tp_moe_cap`.
    moe_nax: ?dkern.moe_nax.Kernels = null,
    /// The most rows a greedy group verifies in one round, and the most requests a round groups (`group_width` tells the
    /// host). Both grow with the matrix-unit experts: every stage then drafts its whole block and `round.fit` keeps the
    /// likeliest.
    round_rows: usize = dsv41.tp_moe_cap,
    group_slots: usize = round.default_slots,
    /// Lossy (expert_vote.zig): the second route of a grouped round, and its rules.
    vote: ?mlx.mlx_fast_metal_kernel = null,
    votes: expert_vote.Setting = .{},
    /// The Engram projection of 33 and more rows on the matrix units.
    engram_wide: bool = false,
    /// A wide round's output projections; with it the index layers' products take every row at once.
    wide_proj: ?dkern.wide_proj.Kernel = null,
    int8_head: ?dkern.int8_head.Kernel = null,
    draft_act: ?@import("draft_act.zig").Activation = null,
    markov: ?@import("markov.zig").Kernels = null,
    draws: sampled.Draws = .{},
    /// The query, window and merge kernels with a position a row.
    rope: ?mlx.mlx_fast_metal_kernel = null,
    kv_row: ?mlx.mlx_fast_metal_kernel = null,
    merge: ?mlx.mlx_fast_metal_kernel = null,
    split_merge: ?mlx.mlx_fast_metal_kernel = null,
    users: ?mlx.mlx_fast_metal_kernel = null,
    users_logged: [2]bool = @splat(false),
    picks_logged: bool = false,
    /// `dkern.wo_a` with a position a row.
    wo_a: ?dkern.wo_a.Kernel = null,
    /// MLX's one-row mxfp8 product over several rows; null where this GPU's words are not MLX's (`twinAgrees`).
    twin: ?dkern.qmv_twin.Twin = null,
    /// Only six-row solo verifies, compared with six-row MLX on this shard.
    solo_wo_b: ?wob.Kernel = null,

    pub fn init(gpa: std.mem.Allocator, m: *const Model) !Kernels {
        var k: Kernels = .{ .wo_a = try dkern.wo_a.buildRows() };
        errdefer k.deinit();
        const rope = comptime dsv41.patched(dsv41.ROPE_TAIL_SOURCE, "float(row + off)", "float(off[row])");
        const kv = comptime dsv41.patched(dsv41.KV_ROW_SOURCE, "float(l + off)", "float(off[l])");
        k.rope = try dsv41.buildKernel("dsv41tp_rope_rows", &.{ "x", "periods", "off", "scal" }, &.{"out"}, rope, dsv41.FP8_HEADER);
        k.kv_row = try dsv41.buildKernel("dsv41tp_kv_rows", &.{ "x", "w", "periods", "off", "eps" }, &.{"out"}, kv, dsv41.FP8_HEADER);
        k.merge = try dsv41.buildKernel("dsv41tp_attn_merge_rows", &dsv41.ATTN_MERGE_INS, &.{"out"}, merge_rows, dsv41.UNROPE_HEADER);
        k.split_merge = try buildSplitMerge();
        k.draft_act = try @import("draft_act.zig").Activation.init(gpa, m);
        k.markov = try dspark.checkedMarkov(gpa, m);
        // `hcStage` restarts each lane at each copy. An aligned copy visits the wide mix's flattened columns in order.
        k.wide_hc = dsv41.hcFused() and
            m.hc_tg == 1024 and m.act == .bfloat16 and m.cfg.hidden_size == 5120 and m.cfg.dsv4_hc_mult == 4;
        const nax = kit.mlx_device.naxAvailable();
        k.engram_wide = nax;
        if (dkern.int8_head.available()) k.wide_proj = try dkern.wide_proj.Kernel.build();
        if (m.head_part.int8 != null) k.int8_head = try dkern.int8_head.Kernel.build();
        if (nax) {
            k.moe_nax = try dkern.moe_nax.build();
            k.round_rows = dkern.moe_nax.max_rows;
            k.group_slots = round.max_slots;
            k.votes = .requested();
            if (k.votes.best != 0) {
                k.vote = try expert_vote.build();
                log.info("[dsv41_tp] DSV41TP_EXPERT_VOTE={d} LOSSY: from 33 rows on an expert only one row wants, past its {d} best, is not read\n", .{ k.votes.best, k.votes.best });
                if (k.votes.pairs > 0) log.info("[dsv41_tp] DSV41TP_EXPERT_VOTE={d},{d},{d} LOSSY: from {d} rows neither is one two rows want, past their {d} best\n", .{ k.votes.best, k.votes.pairs, k.votes.from, k.votes.from, k.votes.pairs });
            }
        }
        log.info("[dsv41_tp] rounds of up to {d} requests and {d} rows; matrix-unit experts {s}, Engram {s}, projections {s}, int8 head {s}, wide mix {s}, draft activation {s}, Markov chain {s}\n", .{
            k.group_slots, k.round_rows, onOff(k.moe_nax != null), onOff(k.engram_wide), onOff(k.wide_proj != null), onOff(k.int8_head != null), onOff(k.wide_hc), onOff(k.draft_act != null), onOff(k.markov != null),
        });
        k.users = try dkern.attn.buildUsers();
        k.twin = try dkern.qmv_twin.Twin.build();
        const on = try twinAgrees(gpa, m, &k.twin.?);
        if (!on) {
            k.twin.?.deinit();
            k.twin = null;
        }
        if (m.dspark != null) {
            k.solo_wo_b = checkedWoB(gpa, m) catch |err| blk: {
                if (err != error.MlxError and err != error.MetalKernelCompileFailed) return err;
                var buf: [1024]u8 = undefined;
                log.info("[dsv41_tp] six-row wo_b probe failed: {s}\n", .{mlx.takeError(&buf) orelse @errorName(err)});
                break :blk null;
            };
            log.info("[dsv41_tp] six-row wo_b NAX twin {s}\n", .{onOff(k.solo_wo_b != null)});
        }
        log.info("[dsv41_tp] batched decode: up to {d} requests a step, qmv_twin {s}\n", .{ max_states, onOff(on) });
        return k;
    }

    pub fn deinit(k: *Kernels) void {
        if (k.markov) |*mk| mk.deinit();
        if (k.draft_act) |*a| a.deinit();
        if (k.moe_nax) |x| x.deinit();
        if (k.wide_proj) |x| x.deinit();
        if (k.int8_head) |x| x.deinit();
        k.draws.drop();
        if (k.vote) |x| _ = mlx.mlx_fast_metal_kernel_free(x);
        if (k.rope) |x| _ = mlx.mlx_fast_metal_kernel_free(x);
        if (k.kv_row) |x| _ = mlx.mlx_fast_metal_kernel_free(x);
        if (k.merge) |x| _ = mlx.mlx_fast_metal_kernel_free(x);
        if (k.split_merge) |x| _ = mlx.mlx_fast_metal_kernel_free(x);
        if (k.users) |x| _ = mlx.mlx_fast_metal_kernel_free(x);
        if (k.wo_a) |x| x.deinit();
        if (k.twin) |*t| t.deinit();
        if (k.solo_wo_b) |v| v.deinit();
        k.* = .{};
    }
};

fn onOff(on: bool) []const u8 {
    return if (on) "on" else "off";
}

fn probeRows(sc: *Scope, k: usize) !A {
    const vals = try sc.a.alloc(f32, launch_rows * k);
    defer sc.a.free(vals);
    var rnd: std.Random.DefaultPrng = .init(1);
    // Over 16 binary orders, so that a row's sum rounds: sums of like values come out exact in any order of adding.
    for (vals) |*v| v.* = (2 * rnd.random().float(f32) - 1) * @exp2(-16 * rnd.random().float(f32));
    return sc.astype(try sc.keep(mlx.mlx_array_new_data(vals.ptr, &[_]c_int{ launch_rows, ci(k) }, 2, .float32)), .bfloat16);
}

/// Compare loaded MXFP8 weights with MLX at six rows. The one-row probe
/// exercises a different reduction, so it cannot validate this launch.
fn checkedWoB(gpa: std.mem.Allocator, m: *const Model) !?wob.Kernel {
    if (!mlx.streamIsGpu(m.s) or !kit.mlx_device.naxAvailable() or m.act != .bfloat16 or m.layers.len == 0) return null;
    for (m.layers) |*ly| if (!wob.serves(&ly.wo_b)) return null;
    const k = try wob.Kernel.build();
    var keep = false;
    defer if (!keep) k.deinit();
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const x = try sc.slice(try probeRows(&sc, wob.inputs), 0, 0, wob.rows);
    for (m.layers) |*ly| {
        const y = try k.apply(&sc, &ly.wo_b, x) orelse return null;
        if (!try sameBytes(y, try ly.wo_b.apply(&sc, x), &sc)) return null;
    }
    keep = true;
    return k;
}

/// Check the first layer's `wo_b` against MLX's one-row words on this GPU and version. Exercise both kernels
/// and the eight-row kernel's second chunk, once partial and once full.
fn twinAgrees(gpa: std.mem.Allocator, m: *const Model, twin: *const dkern.qmv_twin.Twin) !bool {
    const l = &m.layers[0].wo_b;
    if (!isMxfp8(l) or m.act != .bfloat16) return false;
    const k: usize = 4 * dim(l.w, 1);
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const x = try probeRows(&sc, k);
    const each = try eachRow(&sc, l, x);
    for ([_]usize{ 4, 8, 9, launch_rows }) |n| {
        const y = try sc.keep(try twin.linear(sc.s, try sc.slice(x, 0, 0, n), l.w, l.s) orelse return false);
        if (!try sameBytes(y, try sc.slice(each, 0, 0, n), &sc)) return false;
    }
    return true;
}

fn sameBytes(a: A, b: A, sc: *Scope) !bool {
    const eq = try sc.keep(blk: {
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_equal(&o, try sc.view(a, .uint16), try sc.view(b, .uint16), false, sc.s));
        break :blk o;
    });
    try mlx.check(mlx.mlx_array_eval(eq));
    var same = false;
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    return same;
}

fn isMxfp8(l: *const dsv41.Lin) bool {
    return l.s.ctx != null and l.b.ctx == null and l.qp.mode == .mxfp8 and l.qp.bits == 8 and l.qp.group_size == 32;
}

/// `l` over `x`, a row a request, each row the words `l.apply` gives it alone.
pub fn rowWords(sc: *Scope, m: *const Model, l: *const dsv41.Lin, x: A) !A {
    // Put adjacent row tiles of each output in the same grid so they can share cached weights.
    if (dim(x, 0) > launch_rows and isMxfp8(l)) {
        if (m.batch.twin) |*t| if (try t.linear(sc.s, x, l.w, l.s)) |y| return sc.keep(y);
    }
    var ys: [max_rows]A = undefined;
    var i: usize = 0;
    while (cut(dim(x, 0), launch_rows, i)) |r| : (i += 1) {
        const part = try sc.slice(x, 0, r[0], r[1]);
        ys[i] = try launchWords(sc, m, l, part);
    }
    return sc.concat(ys[0..i], 0);
}

fn launchWords(sc: *Scope, m: *const Model, l: *const dsv41.Lin, x: A) !A {
    if (l.s.ctx == null) {
        if (try gtwin.linear(sc.s, x, l.w)) |y| return sc.keep(y);
    } else if (isMxfp8(l)) if (m.batch.twin) |*t| if (try t.linear(sc.s, x, l.w, l.s)) |y| return sc.keep(y);
    return eachRow(sc, l, x);
}

fn eachRow(sc: *Scope, l: *const dsv41.Lin, x: A) !A {
    var ys: [max_rows]A = undefined;
    const n = dim(x, 0);
    for (ys[0..n], 0..) |*y, k| y.* = try l.apply(sc, try row(sc, x, k));
    return sc.concat(ys[0..n], 0);
}

fn row(sc: *Scope, x: A, k: usize) !A {
    return sc.slice(x, 0, k, k + 1);
}

fn splitRows(sc: *Scope, sp: *const Split, lo: usize, hi: usize) !Split {
    return .{ .pre = try sc.slice(sp.pre, 0, lo, hi), .post = try sc.slice(sp.post, 0, lo, hi), .comb = try sc.slice(sp.comb, 0, lo, hi) };
}

fn joinSplits(sc: *Scope, parts: []const Split) !Split {
    var out: Split = undefined;
    inline for (.{ "pre", "post", "comb" }) |f| {
        var xs: [max_rows]A = undefined;
        for (parts, xs[0..parts.len]) |p, *x| x.* = @field(p, f);
        @field(out, f) = try sc.concat(xs[0..parts.len], 0);
    }
    return out;
}

fn dim(x: A, axis: usize) usize {
    return @intCast(mlx.getShape(x)[axis]);
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

/// The most rows of a step whose layers go to the GPU a few at a time (`dsv41.handsOver`).
const few_rows = 8;

/// Part `i` of `n` rows cut into near-equal runs of at most `most`; null past the last.
fn cut(n: usize, most: usize, i: usize) ?[2]usize {
    const parts = (n + most - 1) / most;
    return if (i < parts) .{ i * n / parts, (i + 1) * n / parts } else null;
}

/// What crosses layers in a step: every row of the stream and its mix in one array each (`sp`, one span for the
/// batch), and the picks each row's layers hand down.
pub const Step = struct {
    slots: usize,
    /// Row k is `states[k]`'s token at position `at[k]`.
    states: []const *State,
    at: []const usize,
    sp: *const dsv41.Spans,
    /// The rows' main rows at each of the drafter's target layers.
    targets: usize = 0,
    main: [8]A = @splat(none),
    topks: [max_rows]A = @splat(none),
    cands: [max_rows]A = @splat(none),
    /// The candidate blocks of a run of rows picked together, at its first row; `cands` holds each row's own.
    run_cands: [max_rows]A = @splat(none),
    /// The picks of a request's rows from this one on, in one array; `topks` holds each row's own.
    lists: [max_rows]A = @splat(none),

    fn deinit(b: *Step) void {
        for (b.topks[0..b.states.len], b.cands[0..b.states.len], b.run_cands[0..b.states.len], b.lists[0..b.states.len]) |*t, *c, *r, *l| {
            dsv41.hold(l, none);
            dsv41.hold(t, none);
            dsv41.hold(c, none);
            dsv41.hold(r, none);
        }
        for (&b.main) |*x| dsv41.hold(x, none);
    }

    /// Row k is about to enter layer `li`'s state: a verify notes what a rewind to that row needs.
    fn enter(b: *const Step, li: usize, k: usize) void {
        const st = b.states[k];
        if (st.verify) |*v| v.mark(li, b.at[k] - v.n0, &st.layers[li]);
    }

    /// Slice each slot's target rows before finish can commit any prefix to its stage windows. A plain step's
    /// requests share the whole array until a round needs their windows.
    fn saveMain(b: *const Step, sc: *Scope, all: A, window: usize) !void {
        var lo: usize = 0;
        while (lo < b.states.len) {
            const st = b.states[lo];
            const v = if (st.verify) |*v| v else {
                try st.keepLate(all, lo, window);
                lo += 1;
                continue;
            };
            const hi = lo + v.rows;
            dsv41.hold(&v.main, if (v.rows == b.states.len) all else try sc.slice(all, 0, lo, hi));
            lo = hi;
        }
    }

    fn shared(b: *const Step, k: usize) dsv41.Shared {
        return .{ .topk = b.topks[k], .cand = b.cands[k] };
    }

    fn keep(b: *Step, k: usize, sh: *const dsv41.Shared) void {
        dsv41.hold(&b.topks[k], sh.topk);
        dsv41.hold(&b.cands[k], sh.cand);
        dsv41.hold(&b.lists[k], none);
    }

    /// The candidate blocks of `n` rows from `k`, `[n, kb]`: as their launch left them, else joined; none where the rows
    /// have none. Null: some have, or a row holds the block mask of MLX's own path, as wide as the blocks that row sees.
    fn runCands(b: *const Step, sc: *Scope, k: usize, n: usize) !?A {
        const whole = b.run_cands[k];
        if (whole.ctx != null and dim(whole, 0) == n) return whole;
        var have: usize = 0;
        for (b.cands[k..][0..n]) |c| if (c.ctx != null) {
            if (mlx.mlx_array_dtype(c) != .int32) return null;
            have += 1;
        };
        if (have == 0) return none;
        return if (have == n) try sc.concat(b.cands[k..][0..n], 0) else null;
    }

    /// The picks of the rows of one slot from row `k` on, as many as one launch takes, off the joined queries `iq` and
    /// weights `iw`: how many rows got them, 0 where a row goes alone.
    fn pickRun(b: *Step, sc: *Scope, m: *Model, li: usize, k: usize, iw: A, iq: A, out: []dsv41.FusedReads) !usize {
        const st = b.states[k];
        var left: usize = 1;
        while (k + left < b.states.len and b.states[k + left] == st) left += 1;
        const n = dsv41.picksRun(.of(m), m.layers[li].ratio, b.at[k], left);
        if (n < 2) return 0;
        var sh: dsv41.Shared = .{ .cand = try b.runCands(sc, k, n) orelse return 0 };
        if (!try dsv41.picksTogether(sc, m, st, li, try sc.slice(iw, 0, k, k + n), try sc.slice(iq, 0, k, k + n), b.at[k], &sh, out[0..n])) return 0;
        dsv41.hold(&b.run_cands[k], sh.cand);
        for (k..k + n, out[0..n], 0..) |row_k, rd, i| {
            dsv41.hold(&b.topks[row_k], rd.topk);
            dsv41.hold(&b.lists[row_k], none);
            dsv41.hold(&b.cands[row_k], if (sh.cand.ctx != null) try sc.slice(sh.cand, 0, i, i + 1) else none);
        }
        return n;
    }
};

/// `ids[k]` forwarded at `states[k]`'s end, for each k: the rows' logits `[N, vocab]` f32 in that order (caller frees). N is
/// 1..`max_states`, no state twice. After an error the states are not usable: some layers hold the token and some do not.
pub fn step(m: *Model, gpa: std.mem.Allocator, states: []const *State, ids: []const u32) !A {
    const N = states.len;
    if (N < 1 or N > max_states or ids.len != N) return error.Dsv41BatchWidth;
    for (states, 0..) |st, k| {
        if (st.decoder_stale) return error.Dsv41DecodeOnStaleState;
        if (std.mem.indexOfScalar(*State, states[0..k], st) != null) return error.Dsv41BatchState;
    }
    return run(m, gpa, states, ids, N, null, null);
}

/// The first layers of a group's next plain step, submitted before the host knew its tokens: `dsv41.Begun` for a row a request.
pub const Begun = struct {
    x: A = none,
    pre: A = none,
    topks: [max_states]A = @splat(none),
    cands: [max_states]A = @splat(none),
    layers: usize = 0,
    moved: [max_states][early_work.most_ahead]dsv41.Moved = @splat(@splat(.{})),
    late: ?*late_rows.Late = null,

    pub fn clear(b: *Begun) void {
        for ([_]*A{ &b.x, &b.pre }) |x| dsv41.hold(x, none);
        for (&b.topks, &b.cands) |*t, *c| {
            dsv41.hold(t, none);
            dsv41.hold(c, none);
        }
        for (&b.moved) |*of| for (of) |*v| v.clear();
        if (b.late) |l| l.close();
        b.late = null;
        b.layers = 0;
    }
};

/// A group's plain step that ends in its picks. It goes on behind the layers `begun` for the same rows. The model picks under
/// `mask`, or the host's `sampler` does, which knows the mask itself.
pub const Plain = struct {
    begun: ?*const Begun = null,
    mask: A,
    sampler: ?*const early_work.Sampler = null,
    /// The rows that go on, and their picks: `next` as the ids of the step behind, `twin` once more `[rows, 1]`, submitted with the
    /// step, for another thread to look at.
    on: []const u32 = &.{},
    next: ?*A = null,
    twin: ?*A = null,
};

/// `step` that ends in the picked ids (int32 `[N]`), submitted and not waited for. The caller frees them.
pub fn stepPicks(m: *Model, gpa: std.mem.Allocator, states: []const *State, ids: []const u32, plain: *const Plain) !A {
    if (states.len < 2 or states.len > max_states or ids.len != states.len) return error.Dsv41BatchWidth;
    for (states) |st| if (st.decoder_stale) return error.Dsv41DecodeOnStaleState;
    // The model's own picks, not a round's draws.
    m.batch.draws.begin();
    return run(m, gpa, states, ids, states.len, plain.mask, plain);
}

/// Submits the first `layers` layers (`dsv41.aheadLayers`) of the plain step behind the states' last one, on the tokens `ids`
/// (int32 `[N]`) that step picked: `dsv41.beginStep` for several requests. The states stay as they are.
pub fn begin(m: *Model, gpa: std.mem.Allocator, states: []const *State, ids: A, layers: usize, out: *Begun) !void {
    const N = states.len;
    std.debug.assert(N >= 2 and N <= max_states and layers <= early_work.most_ahead);
    m.ablation = try .rows(gpa, states);
    defer m.ablation.close(gpa);
    var at: [max_states]usize = undefined;
    for (at[0..N], states) |*p, st| p.* = st.n;
    var held: [4]A = @splat(none);
    defer for (&held) |*x| dsv41.hold(x, none);
    var sp = dsv41.spansOf(&held, 1, N, N, 0);
    sp.ncols = if (m.hash) |*h| h.cols() else 0;
    sp.late = out.late;
    var b: Step = .{ .slots = N, .states = states, .at = at[0..N], .sp = &sp };
    defer b.deinit();
    var was: [max_states]dsv41.Untouched = undefined;
    for (was[0..N], states) |*w, st| w.* = .of(st, layers);
    defer for (was[0..N], states, out.moved[0..N]) |*w, st, *to| w.back(st, to);
    {
        var sc = Scope.init(gpa, m.s);
        defer sc.deinit();
        try dsv41.enterTokens(&sc, m, &sp, ids);
    }
    var ev: std.ArrayList(A) = .empty;
    defer ev.deinit(gpa);
    for (0..layers) |li| {
        var sc = Scope.init(gpa, m.s);
        defer sc.deinit();
        try layer(&sc, m, &b, li, false);
        // Layer 0 goes alone: the late rows cross behind its sums.
        if (li != 0 and li + 1 != layers) continue;
        ev.clearRetainingCapacity();
        try ev.appendSlice(gpa, &.{ sp.xs[0], sp.pres[0] });
        for (states, b.topks[0..N], b.cands[0..N]) |st, t, c| {
            for ([_]A{ t, c }) |x| if (x.ctx != null) try ev.append(gpa, x);
            for (st.layers[@min(li, 1) .. li + 1]) |*ls| try dsv41.appendLayerState(gpa, &ev, ls);
        }
        try dsv41.asyncEvalAll(ev.items);
        if (li == 0 and layers > 1) if (out.late) |l| try l.send(0, dsv41.clusterHooks().tp_gather orelse return error.DsvTpNotJoined);
    }
    dsv41.hold(&out.x, sp.xs[0]);
    dsv41.hold(&out.pre, sp.pres[0]);
    for (out.topks[0..N], out.cands[0..N], b.topks[0..N], b.cands[0..N]) |*t, *c, bt, bc| {
        dsv41.hold(t, bt);
        dsv41.hold(c, bc);
    }
    out.layers = layers;
}

pub const Block = struct { st: *State, ids: []const u32, law: sampled.Law = .{} };

/// Open one verify per slot. Each caller-owned result covers just its block. Greedy steps supply
/// a greedy_mask (possibly empty) for token ids, drawn by each block's law. Split verifies need full logits.
pub fn verify(m: *Model, gpa: std.mem.Allocator, blocks: []const Block, results: []A, greedy_mask: ?A) !void {
    if (blocks.len == 0 or blocks.len > round.max_slots or blocks.len != results.len) return error.Dsv41BatchWidth;
    var total: usize = 0;
    for (blocks) |block| total += block.ids.len;
    if (total > max_rows) return error.Dsv41BatchWidth;
    var states: [max_rows]*State = undefined;
    var ids: [max_rows]u32 = undefined;
    var n: usize = 0;
    const draws = &m.batch.draws;
    draws.begin();
    for (blocks) |block| {
        const st = block.st;
        const rows = block.ids.len;
        if (rows == 0 or rows > verify_rows) return error.Dsv41BatchWidth;
        if (st.decoder_stale) return error.Dsv41DecodeOnStaleState;
        if (st.verify != null) return error.Dsv41BatchState;
        const pend = try st.gpa.alloc(A, m.n_layers * rows * 2);
        @memset(pend, none);
        st.verify = .{ .n0 = st.n, .rows = rows, .pend = pend };
        @memset(states[n..][0..rows], st);
        @memcpy(ids[n..][0..rows], block.ids);
        draws.add(block.law, rows);
        n += rows;
    }
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const all = try sc.keep(try run(m, gpa, states[0..n], ids[0..n], blocks.len, greedy_mask, null));
    var lo: usize = 0;
    for (blocks, results) |block, *out| {
        const hi = lo + block.ids.len;
        out.* = if (blocks.len == 1) all else try sc.slice(all, 0, lo, hi);
        lo = hi;
    }
    for (results) |*out| out.* = sc.out(out.*);
}

fn run(m: *Model, gpa: std.mem.Allocator, states: []const *State, ids: []const u32, slots: usize, greedy_mask: ?A, plain: ?*const Plain) !A {
    const N = states.len;
    m.ablation = try .rows(gpa, states);
    defer m.ablation.close(gpa);
    var at: [max_rows]usize = undefined;
    const targets: usize = if (m.dspark) |d| d.targets.len else 0;
    for (at[0..N], states, 0..) |*p, st, k| p.* = if (k > 0 and st == states[k - 1]) at[k - 1] + 1 else st.n;

    const begun = if (plain) |p| p.begun else null;
    const late = if (begun) |g| g.late else null;
    if (late) |l| {
        l.taken = true;
        for (states, ids) |st, id| try st.hist.append(st.gpa, m.compressedId(id, false));
    }
    // Every request's n-grams off its own history, read and exchanged as one grid.
    const cols: usize = if (m.hash) |*h| h.cols() else 0;
    const eng_ids = try gpa.alloc(u32, if (late != null) 0 else N * m.engrams.len * cols);
    defer gpa.free(eng_ids);
    if (late == null) for (states, 0..) |st, k| {
        const mine = try dsv41.engramIds(m, gpa, st, ids[k..][0..1], false);
        defer gpa.free(mine);
        @memcpy(eng_ids[k * mine.len ..][0..mine.len], mine);
    };
    var tables: [engram.MAX_LAYERS]*const engram.Table = undefined;
    for (m.engrams, tables[0..m.engrams.len]) |*e, *t| t.* = &e.table;
    const prefetch: ?*engram.Prefetch = if (m.engrams.len > 0 and late == null) try .start(gpa, tables[0..m.engrams.len], &.{.{ .at = 0, .len = N, .ids = eng_ids }}, cols, N) else null;
    defer if (prefetch) |pf| pf.finish();
    var flight: dsv41.EngramFlight = .{ .layers = m.engrams };
    defer flight.deinit();

    var held: [4]A = @splat(none);
    defer for (&held) |*x| dsv41.hold(x, none);
    var sp = dsv41.spansOf(&held, 1, N, N, 0);
    sp.ncols = cols;
    sp.prefetch = prefetch;
    sp.flight = &flight;
    sp.late = late;
    var b: Step = .{ .slots = slots, .states = states, .at = at[0..N], .sp = &sp, .targets = targets };
    defer b.deinit();
    if (begun) |g| {
        dsv41.hold(&sp.xs[0], g.x);
        dsv41.hold(&sp.pres[0], g.pre);
        for (b.topks[0..N], b.cands[0..N], g.topks[0..N], g.cands[0..N]) |*t, *c, gt, gc| {
            dsv41.hold(t, gt);
            dsv41.hold(c, gc);
        }
        for (states, g.moved[0..N]) |st, *of| for (1..g.layers) |li| of[li].write(&st.layers[li]);
    } else {
        var sc = Scope.init(gpa, m.s);
        defer sc.deinit();
        try dsv41.enterTokens(&sc, m, &sp, try sc.ints(@ptrCast(ids), &.{ci(N)}));
    }

    var ev: std.ArrayList(A) = .empty;
    defer ev.deinit(gpa);
    // Up to eight rows leave the GPU's hand-overs further apart, as a row alone does. Both ranks run the same rows.
    const few = N <= few_rows;
    const first: usize = if (begun) |g| g.layers else 0;
    // The begun layers had the first table's rows.
    if (late != null) flight.sent[0] = true;
    if (first > 0) try sp.sendEngram(first - 1);
    // The first layer whose states no evaluation has been asked for.
    var behind = first;
    for (first..m.n_layers) |li| {
        // The prefetch reader is already running. Layer zero can use its own
        // inputs before the packet for layer one becomes available.
        const overlap = li == 0 and prefetch != null and m.engrams[0].layer == 1 and mlx.streamIsGpu(m.s);
        if (!overlap) try sp.sendEngram(li);
        var sc = Scope.init(gpa, m.s);
        defer sc.deinit();
        try layer(&sc, m, &b, li, overlap);
        // As one request's step: the layers go to the GPU as they are built. The step's end takes what is left.
        if (!dsv41.handsOver(m, few, li - first)) continue;
        ev.clearRetainingCapacity();
        try ev.appendSlice(gpa, &.{ sp.xs[0], sp.pres[0] });
        for (states, b.topks[0..N], b.cands[0..N], 0..) |st, t, c, k| {
            for ([_]A{ t, c }) |x| if (x.ctx != null) try ev.append(gpa, x);
            if (k + 1 == N or states[k + 1] != st) for (st.layers[behind .. li + 1]) |*ls| try dsv41.appendLayerState(gpa, &ev, ls);
        }
        behind = li + 1;
        try dsv41.asyncEvalAll(ev.items);
    }

    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const sampler = if (plain) |p| p.sampler else null;
    const result = if (sampler) |x| try dspark.drawnRows(&sc, m, try headRows(&sc, m, &b), x, N) else if (greedy_mask) |mask| if (m.batch.draws.sampled)
        try m.batch.draws.pick(&sc, m, try headRows(&sc, m, &b), mask)
    else
        try int8Winners(&sc, m, &b, mask) orelse try dspark.greedyHead(&sc, m, try headRows(&sc, m, &b), mask) else try dsv41.headJoin(&sc, m, try headRows(&sc, m, &b));
    const main = if (targets > 0) try sc.concat(b.main[0..targets], -1) else none;
    // Kept unevaluated, a plain step's main rows would hold every copy of the stream they average.
    ev.clearRetainingCapacity();
    try ev.append(gpa, result);
    if (plain) |p| if (p.on.len > 0) {
        const next = if (p.on.len == N) result else try sc.take(result, try sc.ints(@ptrCast(p.on), &.{ci(p.on.len)}), 0);
        if (p.next) |to| dsv41.hold(to, next);
        if (p.twin) |to| dsv41.hold(to, try sc.reshape(next, &.{ ci(p.on.len), 1 }));
        for ([_]?*A{ p.next, p.twin }) |to| if (to) |x| try ev.append(gpa, x.*);
    };
    if (targets > 0 and states[0].verify == null) try ev.append(gpa, main);
    for (states, 0..) |st, k| if (k + 1 == N or states[k + 1] != st) for (st.layers[behind..m.n_layers]) |*ls| try dsv41.appendLayerState(gpa, &ev, ls);
    try dsv41.asyncEvalAll(ev.items);
    for (states) |st| st.n += 1;
    if (targets > 0) try b.saveMain(&sc, main, m.cfg.sliding_window);
    return sc.out(result);
}

/// A wide greedy group's winners by the int8 head, or null where it does not serve them.
fn int8Winners(sc: *Scope, m: *Model, b: *const Step, mask: A) !?A {
    const k = m.batch.int8_head orelse return null;
    const w = if (m.head_part.int8) |*w| w else return null;
    if (b.slots < 2 or b.slots > m.batch.group_slots or b.states.len < dkern.int8_head.least) return null;
    const h = try sc.rms(try dsv41.hcCollapse(sc, b.sp.xs[0], b.sp.pres[0]), m.norm, m.cfg.rms_norm_eps);
    const best = try k.best(sc, w, h, mask, m.head_part.lo) orelse return null;
    return try dspark.joinBest(sc, m, try sc.slice(best, 1, 0, 2));
}

/// One head product over every row of the step, each row collapsed with its own mix.
fn headRows(sc: *Scope, m: *const Model, b: *const Step) !A {
    return dsv41.headOf(sc, m, try dsv41.hcCollapse(sc, b.sp.xs[0], b.sp.pres[0]));
}

/// Layer `li` over every request's row: `dsv41.block` with its two sums joined.
/// `overlap`: the wait for the next layer's Engram packet runs behind this layer's experts.
fn layer(sc: *Scope, m: *Model, b: *Step, li: usize, overlap: bool) !void {
    const ly = &m.layers[li];
    const sp = b.sp;
    const x = try engramIn(sc, m, sp, li);
    if (b.targets > 0) if (m.dspark.?.target(li)) |t| {
        dsv41.hold(&b.main[t], try dspark.mainRow(sc, m, x));
    };
    var sa: Split = undefined;
    const ao = try fusedAttention(sc, m, b, li, x, &sa) orelse try rowAttention(sc, m, b, li, x, &sa);
    const attended = try ablation.attn(sc, m, li, try dsv41.tpDecodeSum(sc, m, ao));
    const p = try ffnIn(sc, m, li, x, attended, &sa, b.slots);
    const experts = (if (m.batch.moe_nax != null and sp.L > dsv41.tp_moe_cap) try expertRows(sc, m, ly, p[4..7], dkern.moe_nax.max_rows) else null) orelse
        try expertRows(sc, m, ly, p[4..7], dsv41.tp_moe_cap) orelse
        (if (sp.L > dkern.moe_fp4.max_rows) try expertRows(sc, m, ly, p[4..7], dkern.moe_fp4.max_rows) else null) orelse
        (try expertRows(sc, m, ly, p[4..7], 1)).?;
    // Both ranks: the layer's first sum, the gather, its second sum. Submitting the experts submits the first sum.
    if (overlap) {
        try dsv41.asyncEvalAll(&.{experts});
        try sp.sendEngram(li);
    }
    const mixed = try dsv41.tpDecodeSum(sc, m, experts);
    dsv41.hold(&sp.xs[0], try dsv41.hcExpand(sc, p[0], mixed, &.{ .pre = p[1], .post = p[2], .comb = p[3] }));
    dsv41.hold(&sp.pres[0], p[1]);
}

/// This rank's experts over every row's normed input, routes and weights `h`, at most `most` rows a launch; null where the
/// fused kernels decline several rows.
fn expertRows(sc: *Scope, m: *const Model, ly: *const dsv41.Layer, h: *const [3]A, most: usize) !?A {
    const rows = dim(h[0], 0);
    if (rows <= most and most > 1) return dsv41.moeFused(sc, m, ly, h[0], h[1], h[2]);
    var ys: [max_rows]A = undefined;
    var i: usize = 0;
    while (cut(rows, most, i)) |r| : (i += 1) {
        var part: [3]A = undefined;
        for (h, &part) |x, *o| o.* = try sc.slice(x, 0, r[0], r[1]);
        ys[i] = try dsv41.moeFused(sc, m, ly, part[0], part[1], part[2]) orelse
            if (most > 1) return null else try dsv41.moePartial(sc, m, ly, part[0], part[1], part[2]);
    }
    return try sc.concat(ys[0..i], 0);
}

/// The stream entering layer `li`, its Engram write in it (`dsv41.spanIn`).
fn engramIn(sc: *Scope, m: *const Model, sp: *const dsv41.Spans, li: usize) !A {
    for (m.engrams, 0..) |*e, ek| if (e.layer == li) {
        const rows = try sc.reshape(try dsv41.prefetchedEngram(sc, sp, e, ek, 0), &.{ ci(sp.L), -1 });
        const x = try sc.astype(rows, m.act);
        return dsv41.engramGate(sc, m, e.qk, sp.xs[0], try engramRows(sc, m, e, x, sp.xs[0]));
    };
    return sp.xs[0];
}

/// An Engram layer's projection of `x`, each row the words it has alone. Up to `engram_parts.max_rows` rows each rank computes
/// half of the outputs, as for a row alone: decided by the step's rows, which both ranks share. `stream`: the rows' hidden state.
pub fn engramRows(sc: *Scope, m: *const Model, e: *const dsv41.EngramLayer, x: A, stream: A) !A {
    if (dim(x, 0) <= engram_parts.max_rows) if (e.half) |*h| return engram_parts.join(sc, m, try rowWords(sc, m, h, x), stream);
    const wide = if (m.batch.engram_wide) try engram_wide.project(sc, &e.wkv, x) else null;
    return wide orelse rowWords(sc, m, &e.wkv, x);
}

/// The attention input and query projection of a batch, two compiled regions. The query latent also feeds the indexer.
const Queries = struct { h: A, q: A, kv: A, qr: A };

fn qRows(sc: *Scope, m: *const Model, b: *const Step, li: usize, x: A, sa: *Split) !?Queries {
    if (b.slots == 1) return null;
    var a: [4]A = undefined;
    try dsv41.runRegion(sc, m, li, .attn_in, &.{ x, b.sp.pres[0] }, &a);
    sa.* = .{ .pre = a[0], .post = a[1], .comb = a[2] };
    var q: [3]A = undefined;
    try dsv41.runRegion(sc, m, li, .q_rows, &.{a[3]}, &q);
    // Submit the first local projections while the CPU prepares the slots' positions.
    if (li == 0 and mlx.streamIsGpu(sc.s)) {
        try dsv41.asyncEvalAll(&q);
    }
    return .{ .h = a[3], .q = q[0], .kv = q[1], .qr = q[2] };
}

/// An index layer's product over the round's rows: `rowWords`, or MLX's own over all of them with `wide_proj`.
fn indexRows(sc: *Scope, m: *const Model, l: *const dsv41.Lin, x: A) !A {
    if (m.batch.wide_proj != null and dim(x, 0) >= dkern.wide_proj.least) return l.apply(sc, x);
    return rowWords(sc, m, l, x);
}

/// The compiled projections leave the window, compressor and indexer to this step. Every RoPE position is the owning
/// request's.
pub fn projectBlock(sc: *Scope, m: *Model, li: usize, at: []const usize, q: Queries, rows: []dsv41.FusedRows, grouped: bool) !dsv41.FusedRows {
    const ly = &m.layers[li];
    const pos = try positions(sc, at, null);
    const fwd = dsv41.ropeFor(m, li).fwd;
    const heads = try dsv41.ropeQatOn(sc, m, m.batch.rope.?, q.q, fwd, pos, 1, null, null);
    const kv = try dsv41.kvRowOn(sc, m, m.batch.kv_row.?, ly, fwd, q.kv, pos);
    var comp: ?A = null;
    if (ly.comp) |*cw| {
        if (ly.ratio == 1) {
            comp = try indexRows(sc, m, &cw.wkv, q.h);
        } else {
            const h = try sc.astype(q.h, .float32);
            comp = if (dsv41.denseF32xServes(&cw.wkv, h)) try dsv41.denseF32xRows(sc, m, &cw.wkv, h) else try eachRow(sc, &cw.wkv, h);
        }
    }
    var iw: ?A = null;
    var iq: ?A = null;
    if (ly.idx) |*idx| {
        iw = try indexRows(sc, m, &idx.weights_proj, q.h);
        const y = try indexRows(sc, m, &idx.wq_b, q.qr);
        const z = try sc.reshape(y, &.{ ci(at.len), ci(m.cfg.dsv4_index_n_heads), ci(m.cfg.dsv4_index_head_dim) });
        iq = try dsv41.ropeQatOn(sc, m, m.batch.rope.?, z, m.rope_yarn.fwd, pos, 1, .fp4_ue8m0, .float32);
    }
    const all: dsv41.FusedRows = .{ .q = heads, .kv = kv, .comp = comp, .iw = iw, .iq = iq };
    try splitProjections(sc, rows, all, grouped);
    return all;
}

/// A grouped launch reads the query block directly and writes each slot's window once.
/// Only a declined attention launch needs individual query views.
fn splitProjections(sc: *Scope, rows: []dsv41.FusedRows, all: dsv41.FusedRows, grouped: bool) !void {
    for (rows, 0..) |*o, k| o.* = .{
        .q = if (grouped) none else try row(sc, all.q, k),
        .kv = if (grouped) none else try row(sc, all.kv, k),
        .comp = if (all.comp) |c| try row(sc, c, k) else null,
        .iw = if (all.iw) |c| try row(sc, c, k) else null,
        .iq = if (all.iq) |c| try row(sc, c, k) else null,
    };
}

fn queryRow(sc: *Scope, rw: dsv41.FusedRows, qblock: ?A, k: usize) !A {
    return if (rw.q.ctx != null) rw.q else row(sc, qblock.?, k);
}

const max_projection_runs = (verify_rows + dkern.max_rows - 1) / dkern.max_rows;

/// The fused projections of a solo verify or a small draft group, in near-equal launches of at most `dkern.max_rows` rows.
/// `base`: what `at` counts from, where the host does not know it.
pub fn fusedProjections(sc: *Scope, m: *Model, ly: *const dsv41.Layer, at: []const usize, base: ?A, x: A, pre: A, sa: *Split, out: []dsv41.FusedRows) !?[]const dsv41.FusedRows {
    var sas: [max_projection_runs]Split = undefined;
    var ins: [max_projection_runs]dkern.in_proj.Out = undefined;
    var i: usize = 0;
    while (cut(at.len, dkern.max_rows, i)) |r| : (i += 1) {
        const lo, const hi = r;
        const pos = try positions(sc, at[lo..hi], base);
        const xr = if (at.len <= dkern.max_rows) x else try sc.slice(x, 0, lo, hi);
        const pr = if (at.len <= dkern.max_rows) pre else try sc.slice(pre, 0, lo, hi);
        const a = try dkern.in_proj.run(sc, &m.dec.in_proj, m, ly, xr, pr, true) orelse return null;
        const w = try dkern.wq_b.run(sc, m, m.dec.wq_b, ly, a.qa, a.kv, a.z, pos) orelse return null;
        ins[i] = a;
        sas[i] = w.sa;
        out[i] = .{ .q = w.q, .kv = w.kv_row, .comp = a.comp, .iw = a.iw, .iq = w.q_idx };
    }
    sa.* = if (i == 1) sas[0] else try joinSplits(sc, sas[0..i]);
    return out[0..i];
}

/// This rank's attention output. No state moves until all projection kernels have accepted the layer.
fn fusedAttention(sc: *Scope, m: *Model, b: *Step, li: usize, x: A, sa: *Split) !?A {
    const N = b.states.len;
    var rows: [max_rows]dsv41.FusedRows = undefined;
    // Keep the solo reductions where the fused kernels serve the layer. Small
    // differences in the latent also feed the quantized index queries.
    var solo: ?dsv41.FusedRows = null;
    var joined: ?dsv41.FusedRows = null;
    const grouped = b.slots > 1 and m.batch.users != null;
    var launches: [max_projection_runs]dsv41.FusedRows = undefined;
    const runs = if (b.slots > 1 and !narrow.users(N, b.slots)) null else try fusedProjections(sc, m, &m.layers[li], b.at, null, x, b.sp.pres[0], sa, &launches);
    if (runs) |parts| {
        if (parts.len == 1) {
            joined = parts[0];
            if (N > 1 and b.slots == 1) solo = parts[0];
        }
        // As behind `qRows`: the GPU has work while the host prepares the slots.
        if (b.slots > 1 and li == 0 and mlx.streamIsGpu(sc.s)) {
            for (parts) |part| try dsv41.asyncEvalAll(&.{ part.q, part.kv });
        }
        var lo: usize = 0;
        for (parts) |part| {
            const hi = lo + dim(part.q, 0);
            // A solo block already writes the full window and reads the full
            // queries. Materialize individual queries only if soloOut declines.
            try splitProjections(sc, rows[lo..hi], part, solo != null or (grouped and joined != null));
            lo = hi;
        }
    } else {
        const q = try qRows(sc, m, b, li, x, sa) orelse return null;
        joined = try projectBlock(sc, m, li, b.at, q, rows[0..N], grouped);
    }
    const first = b.states[0];
    const fresh = if (solo) |run_rows| try dsv41.writeWindow(sc, &first.layers[li], run_rows.kv, b.at[0]) else null;
    var pooled = if (solo) |run_rows| (if (run_rows.comp) |comp| try dsv41.poolVerify(sc, m, first, li, comp) else false) else false;
    // A solo verify in several launches still moves its state once. Row by row, each append copied the request's whole
    // key and row caches, since the picks of the row before it still read them.
    const blocks = grouped or (b.slots == 1 and N > 1 and solo == null);
    var reads: [max_rows]dsv41.FusedReads = undefined;
    if (grouped) if (joined) |*all| if (try group_index.reads(sc, m, b, li, all, reads[0..N])) {
        return joinedOut(sc, m, b, li, rows[0..N], reads[0..N], all.q);
    };
    // Rows below this one have their picks from a launch they shared.
    var picked: usize = 0;
    for (b.states, rows[0..N], reads[0..N], 0..) |st, *rw, *rd, k| {
        var sh = b.shared(k);
        if (blocks and (k == 0 or st != b.states[k - 1])) {
            const count = if (st.verify) |v| v.rows else 1;
            pooled = false;
            // All positions of a slot are consecutive and the grouped
            // read is clipped to each token's own visible key count.
            if (joined) |block| {
                try st.layers[li].win.write(try sc.slice(block.kv, 0, k, k + count), b.at[k], sc.s);
            } else try writeWindow(sc, &st.layers[li].win, b.at[k], rows[k..][0..count]);
            if (count > 1) if (try compBlock(sc, joined, rows[k..][0..count], k)) |comp| {
                pooled = try dsv41.poolVerify(sc, m, st, li, comp);
            };
        }
        if (!pooled) b.enter(li, k);
        // A row's keys and pooled rows are in place where its slot pooled as a whole, or the layer pools nothing.
        if (k >= picked and (blocks or solo != null) and (pooled or m.layers[li].comp == null)) if (joined) |all| if (all.iq) |iq| {
            const run_rows = try b.pickRun(sc, m, li, k, all.iw.?, iq, reads[k..N]);
            picked = k + run_rows;
            if (run_rows > 0 and !m.batch.picks_logged) {
                log.info("[dsv41_tp] index picks together engaged layer={d} rows={d}\n", .{ li, run_rows });
                m.batch.picks_logged = true;
            }
        };
        if (k < picked) continue;
        rd.* = if (blocks or solo != null) try dsv41.fusedPicks(sc, m, st, li, rw, b.at[k], 1, &sh, pooled) else try dsv41.fusedReads(sc, m, st, li, rw, b.at[k], &sh);
        b.keep(k, &sh);
    }
    if (solo) |run_rows| if (try soloOut(sc, m, b, li, run_rows.q, fresh, reads[0..N])) |ao| return ao;
    const qblock = if (joined) |j| j.q else null;
    if (try joinedOut(sc, m, b, li, rows[0..N], reads[0..N], qblock)) |ao| return ao;
    var ys: [max_rows]A = undefined;
    for (ys[0..N], b.states, 0..) |*y, st, k| {
        rows[k].q = try queryRow(sc, rows[k], qblock, k);
        y.* = try dsv41.fusedAttnOut(sc, m, st, li, &rows[k], b.at[k], reads[k], null);
    }
    return try sc.concat(ys[0..N], 0);
}

/// The compressor's rows of one slot, `rows` from row `k` of the step: cut from the joined projection, else joined.
fn compBlock(sc: *Scope, joined: ?dsv41.FusedRows, rows: []const dsv41.FusedRows, k: usize) !?A {
    if (joined) |block| return if (block.comp) |comp| try sc.slice(comp, 0, k, k + rows.len) else null;
    var comps: [verify_rows]A = undefined;
    for (rows, comps[0..rows.len]) |rw, *c| c.* = rw.comp orelse return null;
    return try sc.concat(comps[0..rows.len], 0);
}

/// A ring has a full verify block of slack. Even after the last write the first query
/// still sees its entire window. The kernel stops at each row's own position.
fn writeWindow(sc: *Scope, win: *dsv41.Ring, p0: usize, rows: []const dsv41.FusedRows) !void {
    var kv: [verify_rows]A = undefined;
    for (rows, kv[0..rows.len]) |rw, *k| k.* = rw.kv;
    try win.write(try sc.concat(kv[0..rows.len], 0), p0, sc.s);
}

/// A query's split boundaries depend on its pick width. Never pad to join unequal widths.
/// At equal widths each query keeps its picks, and the last cache contains every earlier prefix.
fn soloOut(sc: *Scope, m: *const Model, b: *const Step, li: usize, q: A, fresh: ?dkern.attn.Fresh, reads: []const dsv41.FusedReads) !?A {
    const ly = &m.layers[li];
    if (m.batch.wo_a == null or !isMxfp8(&ly.wo_a)) return null;
    const last = reads[reads.len - 1];
    const width = pickWidth(last);
    var picks: [dkern.max_rows]A = undefined;
    for (reads, 0..) |rd, k| {
        if (pickWidth(rd) != width) return null;
        picks[k] = rd.topk;
    }
    const ids = if (width > 0) try sc.concat(picks[0..reads.len], 0) else none;
    const win = b.states[0].layers[li].win;
    const p = try dsv41.tailPartials(sc, m, q, win, fresh, last.comp, ids, b.at[0], dsv41.attnScale(m)) orelse return null;
    // From four rows the consecutive kernel rounds the merged heads to BF16 before the
    // matrix unit projection. Its positions start at b.at[0].
    if (reads.len >= 4) {
        if (try dkern.wo_a.apply(sc, m, ly, m.dec.wo_a, ly.rope(m).inv, try positions(sc, b.at, null), p.acc, p.m, p.l)) |oa| {
            if (try rowsOut(sc, m, ly, oa, 1)) |out| return out;
            if (reads.len == wob.rows) if (m.batch.solo_wo_b) |k| {
                if (try k.apply(sc, &ly.wo_b, oa)) |out| return out;
            };
            return try ly.wo_b.apply(sc, oa);
        }
    }
    return trunkOutput(sc, m, ly, b.at, &.{p});
}

fn pickWidth(rd: dsv41.FusedReads) usize {
    return if (rd.comp.ctx == null) 0 else dim(rd.topk, 1);
}

/// Group only adjacent rows of the same pick width. A transition from no picks to
/// compressed keys may occur in the middle of a slot.
fn attentionParts(sc: *Scope, m: *Model, b: *const Step, li: usize, rows: []const dsv41.FusedRows, reads: []const dsv41.FusedReads, qblock: ?A, parts: []dkern.attn.Partials) !?[]const dkern.attn.Partials {
    const scale = dsv41.attnScale(m);
    var lo: usize = 0;
    var n: usize = 0;
    while (lo < rows.len) : (n += 1) {
        const picks = dkern.attn.picks(reads[lo]);
        if (b.slots > 1 and dkern.attn.servesPicks(picks)) if (m.batch.users) |ku| {
            var users: [dkern.attn.USERS]dkern.attn.User = undefined;
            var count: usize = 0;
            var hi = lo;
            while (count < users.len and hi < rows.len and dkern.attn.picks(reads[hi]) == picks) : (count += 1) {
                const st = b.states[hi];
                const start = hi;
                hi += 1;
                while (hi < rows.len and b.states[hi] == st and dkern.attn.picks(reads[hi]) == picks) hi += 1;
                users[count] = .{ .win = st.layers[li].win, .p0 = b.at[start], .reads = reads[start..hi] };
            }
            if (hi > lo + 1) {
                const q = if (qblock) |all| try sc.slice(all, 0, lo, hi) else blk: {
                    var qs: [dkern.attn.USERS * verify_rows]A = undefined;
                    for (rows[lo..hi], qs[0 .. hi - lo]) |rw, *x| x.* = rw.q;
                    break :blk try sc.concat(qs[0 .. hi - lo], 0);
                };
                if (try dkern.attn.usersPartials(sc, ku, m, q, users[0..count], scale, b.states.len)) |p| {
                    const logged = &m.batch.users_logged[@intFromBool(picks > 0)];
                    if (!logged.*) {
                        log.info("[dsv41_tp] grouped attention engaged slots={d} rows={d} picks={d}\n", .{ count, hi - lo, picks });
                        logged.* = true;
                    }
                    parts[n] = p;
                    lo = hi;
                    continue;
                }
            }
        };
        const rd = reads[lo];
        parts[n] = try dsv41.tailPartials(sc, m, try queryRow(sc, rows[lo], qblock, lo), b.states[lo].layers[li].win, rd.fresh, rd.comp, rd.topk, b.at[lo], scale) orelse return null;
        lo += 1;
    }
    return parts[0..n];
}

fn joinedOut(sc: *Scope, m: *Model, b: *const Step, li: usize, rows: []const dsv41.FusedRows, reads: []const dsv41.FusedReads, qblock: ?A) !?A {
    const solo = b.slots == 1;
    if (solo and m.batch.wo_a == null) return null;
    var buf: [max_rows]dkern.attn.Partials = undefined;
    const ready = try attentionParts(sc, m, b, li, rows, reads, qblock, buf[0..b.states.len]);
    const ly = &m.layers[li];
    // The solo MXFP8 kernel keeps the merged heads in f32 through inverse RoPE
    // and sums wo_a in head order. A BF16 merge can change the next index picks.
    if (solo) return if (ready) |parts| try trunkOutput(sc, m, ly, b.at, parts) else null;
    var runs: [max_rows]A = undefined;
    if (ready) |parts| return try attnOutRows(sc, m, li, try mergeHeads(sc, m, li, b.at, parts, &runs), b.slots);
    // Even when a split kernel declines, only the scores and inverse RoPE are per request.
    const heads = runs[0..b.states.len];
    for (heads, b.states, b.at, rows, reads, 0..) |*o, st, n, rw, rd, k|
        o.* = try dsv41.attnDecode(sc, m, ly, try queryRow(sc, rw, qblock, k), st.layers[li].win, rd.comp, rd.topk, n, dsv41.attnScale(m), dsv41.ropeFor(m, li).inv);
    return try attnOutRows(sc, m, li, heads, b.slots);
}

/// The grouped wo_a and wo_b take every row, even across changes of split count.
fn attnOutRows(sc: *Scope, m: *const Model, li: usize, runs: []const A, slots: usize) !A {
    const heads = try sc.concat(runs, 0);
    const rows = dim(heads, 0);
    if (narrow.output(rows, slots)) {
        const ly = &m.layers[li];
        const grouped = try sc.transpose(try sc.reshape(heads, &.{ ci(rows), ci(dim(ly.wo_a.w, 0)), -1 }), &.{ 1, 0, 2 });
        if (try rowsOut(sc, m, ly, try dsv41.attnOutA(sc, m, ly, grouped, null, false), slots)) |ao| return ao;
    }
    var ao: [1]A = undefined;
    try dsv41.runRegion(sc, m, li, .attn_out, &.{heads}, &ao);
    return ao[0];
}

/// `at`, or `at` behind the int32 scalar `base`.
fn positions(sc: *Scope, at: []const usize, base: ?A) !A {
    var offsets: [max_rows]i32 = undefined;
    for (at, offsets[0..at.len]) |n, *o| o.* = ci(n);
    const own = try sc.ints(offsets[0..at.len], &.{ci(at.len)});
    return if (base) |b| sc.add(own, b) else own;
}

fn splitEnd(parts: []const dkern.attn.Partials, lo: usize, limit: usize) usize {
    var hi = lo + 1;
    while (hi < parts.len and hi - lo < limit and parts[hi].splits == parts[lo].splits) hi += 1;
    return hi;
}

fn joinParts(sc: *Scope, parts: []const dkern.attn.Partials) ![3]A {
    var joined: [3]A = undefined;
    inline for (.{ "acc", "m", "l" }, &joined) |f, *j| {
        var xs: [dsv41.region_rows]A = undefined;
        for (parts, xs[0..parts.len]) |p, *o| o.* = @field(p, f);
        j.* = try sc.concat(xs[0..parts.len], 0);
    }
    return joined;
}

/// The paired kernel takes device pointers. MLX binds arrays with fewer than
/// eight elements as constant pointers, so keep the original merge in that case.
fn pairRows(parts: []const dkern.attn.Partials) ?usize {
    if (parts.len != 2 or parts[0].splits != parts[1].splits) return null;
    const shape = mlx.getShape(parts[0].acc);
    if (shape.len != 4 or shape[1] < 8 or shape[2] != parts[0].splits) return null;
    var n: usize = 0;
    for (parts) |p| {
        const dims = mlx.getShape(p.acc);
        if (dims.len != 4 or dims[0] <= 0 or !std.mem.eql(c_int, dims[1..], shape[1..])) return null;
        if (mlx.mlx_array_dtype(p.acc) != .float32) return null;
        for ([_]A{ p.m, p.l }) |a| {
            if (mlx.mlx_array_dtype(a) != .float32 or !std.mem.eql(c_int, mlx.getShape(a), dims[0..3])) return null;
        }
        n += @intCast(dims[0]);
    }
    return n;
}

/// Inverse-rotate the heads at each request's own position. Only the merge needs equal split counts.
/// The paired kernel takes a wider group two blocks at a time: the caller joins the merged heads, a fraction of the FP32 partials.
pub fn mergeHeads(sc: *Scope, m: *const Model, li: usize, at: []const usize, parts: []const dkern.attn.Partials, runs: []A) ![]const A {
    var n: usize = 0;
    var lo: usize = 0;
    var pos: usize = 0;
    while (lo < parts.len) : (n += 1) {
        if (m.batch.split_merge) |kernel| if (pairRows(parts[lo..@min(parts.len, lo + 2)])) |count| {
            const a = parts[lo];
            const b = parts[lo + 1];
            const meta = try positions(sc, at[pos..][0..count], null);
            runs[n] = try dsv41.attnMergeBlocks(sc, m, kernel, &m.layers[li], .{ a.acc, a.m, a.l }, .{ b.acc, b.m, b.l }, a.splits, meta, dsv41.ropeFor(m, li).inv);
            lo += 2;
            pos += count;
            continue;
        };
        const hi = splitEnd(parts, lo, dsv41.region_rows);
        const joined = try joinParts(sc, parts[lo..hi]);
        const count = dim(joined[0], 0);
        runs[n] = try dsv41.attnMergeOn(sc, m, m.batch.merge.?, &m.layers[li], joined, parts[lo].splits, try positions(sc, at[pos..][0..count], null), dsv41.ropeFor(m, li).inv);
        lo = hi;
        pos += count;
    }
    std.debug.assert(pos == at.len);
    return runs[0..n];
}

/// Charge the FP32 merge, inverse RoPE and wo_a once. The caller ends attn_out after wo_b.
pub fn fusedOutput(sc: *Scope, m: *const Model, ly: *const dsv41.Layer, at: []const usize, base: ?A, parts: []const dkern.attn.Partials) !?A {
    const kw = m.batch.wo_a orelse return null;
    if (!isMxfp8(&ly.wo_a)) return null;
    const oa = try joinedWoA(sc, m, ly, kw, at, base, parts) orelse return null;
    return try rowWords(sc, m, &ly.wo_b, oa);
}

/// `fusedOutput` of one user's rows of the trunk. The drafter's keep the words they had, and with them the drafts.
fn trunkOutput(sc: *Scope, m: *const Model, ly: *const dsv41.Layer, at: []const usize, parts: []const dkern.attn.Partials) !?A {
    if (narrow.output(at.len, 1)) if (m.batch.wo_a) |kw| if (isMxfp8(&ly.wo_a)) {
        const oa = try joinedWoA(sc, m, ly, kw, at, null, parts) orelse return null;
        return try rowsOut(sc, m, ly, oa, 1) orelse try rowWords(sc, m, &ly.wo_b, oa);
    };
    return fusedOutput(sc, m, ly, at, null, parts);
}

/// wo_b on vectors, where that serves the step's rows.
fn rowsOut(sc: *Scope, m: *const Model, ly: *const dsv41.Layer, oa: A, slots: usize) !?A {
    return if (narrow.output(dim(oa, 0), slots)) dkern.wo_b_rows.apply(sc, m.dec.wo_b_rows, &ly.wo_b, oa) else null;
}

/// Merge adjacent rows with the same split count. Each has its own inverse RoPE position.
pub fn joinedWoA(sc: *Scope, m: *const Model, ly: *const dsv41.Layer, kw: dkern.wo_a.Kernel, at: []const usize, base: ?A, parts: []const dkern.attn.Partials) !?A {
    var oas: [max_rows]A = undefined;
    var n: usize = 0;
    var lo: usize = 0;
    var pos: usize = 0;
    while (lo < parts.len) {
        var count = dim(parts[lo].acc, 0);
        var hi = lo + 1;
        while (hi < parts.len and parts[hi].splits == parts[lo].splits) : (hi += 1) {
            const next = dim(parts[hi].acc, 0);
            if (hi - lo >= dsv41.region_rows or count + next > dkern.wo_a.grid_rows) break;
            count += next;
        }
        const joined = try joinParts(sc, parts[lo..hi]);
        // Each grid shares the weight rows across independent eight-row tiles.
        var off: usize = 0;
        while (off < count) : (n += 1) {
            const end = @min(count, off + dkern.wo_a.grid_rows);
            var piece = joined;
            if (count > dkern.wo_a.grid_rows) for (&piece) |*x| {
                x.* = try sc.slice(x.*, 0, off, end);
            };
            const offsets = try positions(sc, at[pos + off .. pos + end], base);
            oas[n] = try dkern.wo_a.apply(sc, m, ly, kw, ly.rope(m).inv, offsets, piece[0], piece[1], piece[2]) orelse return null;
            off = end;
        }
        lo = hi;
        pos += count;
    }
    std.debug.assert(pos == at.len);
    return try sc.concat(oas[0..n], 0);
}

/// `fusedAttention` where the fused kernels decline: each request's row through the one-row step's compiled stretches.
fn rowAttention(sc: *Scope, m: *Model, b: *Step, li: usize, x: A, sa: *Split) !A {
    var ys: [max_rows]A = undefined;
    var sas: [max_rows]Split = undefined;
    const N = b.states.len;
    for (b.states, ys[0..N], sas[0..N], 0..) |st, *y, *s, k| {
        var a: [4]A = undefined; // the attention's pre, post, comb; its input
        try dsv41.runRegion(sc, m, li, .attn_in, &.{ try row(sc, x, k), try row(sc, b.sp.pres[0], k) }, &a);
        s.* = .{ .pre = a[0], .post = a[1], .comb = a[2] };
        var sh = b.shared(k);
        b.enter(li, k);
        y.* = try dsv41.attentionPart(sc, m, st, li, a[3], b.at[k], &sh, null);
        b.keep(k, &sh);
    }
    sa.* = try joinSplits(sc, sas[0..N]);
    return sc.concat(ys[0..N], 0);
}

fn useWideHc(k: *const Kernels, n: usize) bool {
    return k.wide_hc and n > dsv41.region_rows and n <= dkern.moe_nax.max_rows;
}

test "dsv41_tp batch: one hc expand serves the FFN mixes of 17 rows to a round's limit on the release's shape alone" {
    for ([_]bool{ false, true }) |enabled| {
        const k: Kernels = .{ .wide_hc = enabled };
        for (0..max_rows + 1) |n| try std.testing.expectEqual(enabled and n >= 17 and n <= dkern.moe_nax.max_rows, useWideHc(&k, n));
    }
}

/// Keep the lone step's fused launch. From two rows use the compiled region, whose gate sums each row on its own.
/// A wide group's routes over the normed rows `h`, voted on where it has a rule.
fn wideRoutes(sc: *Scope, m: *const Model, ly: *const dsv41.Layer, h: A, rule: ?expert_vote.Rule, draft: bool) !dsv41.Routes {
    const logits = try dsv41.gateRows(sc, m, ly, h);
    const own = try dsv41.routeFrom(sc, m, ly, logits);
    const r = rule orelse return own;
    const kern = m.batch.vote orelse return own;
    expert_vote.note(dim(h, 0), r, m.tp.rank, draft);
    return dsv41.routeOn(sc, kern, .of(m, ly), logits, .{ .picks = own.idx, .rule = r });
}

/// This rank's experts over a draft group's rows `h`, routed and launched as the trunk's; null where the group is too
/// narrow or too wide for the matrix-unit launches, or they are not there.
pub fn draftExperts(sc: *Scope, m: *const Model, ly: *const dsv41.Layer, h: A) !?A {
    const N = dim(h, 0);
    const nax = m.batch.moe_nax orelse return null;
    if (!dkern.moe_nax.servesDraft(N)) return null;
    const r = try wideRoutes(sc, m, ly, h, if (m.batch.votes.best > 0) m.batch.votes.rule(N) else null, true);
    return dkern.moe_nax.fused(sc, m, m.dec.moe_fp4, nax, ly, h, r.idx, r.wts, &m.tp_units[N - 1]);
}

pub fn ffnIn(sc: *Scope, m: *const Model, li: usize, x: A, ao: A, sa: *const Split, slots: usize) ![7]A {
    const N = dim(x, 0);
    var out: [7]A = undefined;
    if (N == 1) {
        try dsv41.ffnPre(sc, m, li, x, ao, sa, &out);
        return out;
    }
    if (narrow.router(N, slots) and mlx.streamIsGpu(sc.s) and try dsv41.ffnPreOne(sc, m, &m.layers[li], x, ao, sa, &out)) return out;
    if (N > dsv41.region_rows and mlx.streamIsGpu(sc.s)) {
        // A wide stage otherwise rebuilds each expanded row for every mix.
        // On the aligned Flash shape the wide mix visits each lane in the same order.
        const ly = &m.layers[li];
        const pf = if (useWideHc(&m.batch, N))
            try dsv41.hcExpandNormFused(sc, m, x, ao, sa, sa.pre, &ly.hc_ffn, ly.ffn_norm)
        else
            try dsv41.hcStage(sc, m, x, .{ .y = ao, .sp = sa }, sa.pre, &ly.hc_ffn, ly.ffn_norm);
        const r = try wideRoutes(sc, m, ly, pf.h, if (m.batch.votes.best > 0 and dkern.moe_nax.serves(N)) m.batch.votes.rule(N) else null, false);
        return .{ pf.x1, pf.sp.pre, pf.sp.post, pf.sp.comb, pf.h, r.idx, r.wts };
    }
    const most = dsv41.region_rows;
    const runs = (max_rows + most - 1) / most;
    var parts: [runs][7]A = undefined;
    var i: usize = 0;
    while (cut(N, most, i)) |r| : (i += 1) {
        const lo, const hi = r;
        const xr = if (N <= most) x else try sc.slice(x, 0, lo, hi);
        const ar = if (N <= most) ao else try sc.slice(ao, 0, lo, hi);
        const sr = if (N <= most) sa.* else try splitRows(sc, sa, lo, hi);
        try dsv41.runRegion(sc, m, li, .ffn_pre, &.{ xr, ar, sr.pre, sr.post, sr.comb }, &parts[i]);
    }
    if (i == 1) return parts[0];
    for (&out, 0..) |*o, j| {
        var xs: [runs]A = undefined;
        for (parts[0..i], xs[0..i]) |p, *v| v.* = p[j];
        o.* = try sc.concat(xs[0..i], 0);
    }
    return out;
}

test "dsv41_tp batch: merging attention heads stops at the limit or a change of splits" {
    var parts: [16]dkern.attn.Partials = undefined;
    for (&parts) |*p| p.splits = 2;
    for ([_]usize{ 2, 3, 8, 9, 16 }) |n| {
        const hi = splitEnd(parts[0..n], 0, dkern.wo_a.lone_rows);
        try std.testing.expectEqual(@min(n, 8), hi);
        if (hi < n) try std.testing.expectEqual(n, splitEnd(parts[0..n], hi, dkern.wo_a.lone_rows));
    }
    try std.testing.expectEqual(16, splitEnd(&parts, 0, dsv41.region_rows));
    parts[5].splits = 1;
    try std.testing.expectEqual(5, splitEnd(&parts, 0, dkern.wo_a.lone_rows));
    try std.testing.expectEqual(6, splitEnd(&parts, 5, dkern.wo_a.lone_rows));
    try std.testing.expectEqual(14, splitEnd(&parts, 6, dkern.wo_a.lone_rows));
}

/// Count calls at a region boundary and echo the first argument in up to seven outputs.
const RegionProbe = struct {
    fn call(out: *mlx.mlx_vector_array, in: mlx.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
        const calls: *usize = @ptrCast(@alignCast(payload.?));
        calls.* += 1;
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        if (mlx.mlx_vector_array_get(&x, in, 0) != 0) return -1;
        const ys: [7]A = @splat(x);
        out.* = mlx.mlx_vector_array_new_data(&ys, ys.len);
        return 0;
    }
};

test "dsv41_tp batch: a group's rows share one attn_in and one q_rows call, a single request's take neither" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    var m: Model = undefined;
    m.batch = .{};
    var regions = [_]@TypeOf(m.regions[0]){.{ .m = &m, .li = 0 }};
    m.regions = &regions;
    var calls: [2]usize = undefined;
    for ([_]dsv41.Region{ .attn_in, .q_rows }, &calls) |kind, *count|
        regions[0].fns[@backingInt(kind)] = mlx.mlx_closure_new_func_payload(&RegionProbe.call, count, null);
    defer for (regions[0].fns) |f| {
        if (f.ctx != null) _ = mlx.mlx_closure_free(f);
    };
    var st: State = .{ .gpa = t.allocator, .layers = &.{} };
    // Past `region_rows` a region runs uncompiled, over real layers.
    const most = dsv41.region_rows;
    const states: [most]*State = @splat(&st);
    var ids: [most]i32 = undefined;
    for (&ids, 0..) |*id, i| id.* = ci(i);
    for (1..most + 1) |n| {
        calls = .{ 0, 0 };
        const x = try sc.ints(ids[0..n], &.{ci(n)});
        var held: [4]A = @splat(x);
        const sp = dsv41.spansOf(&held, 1, n, n, 0);
        var b: Step = .{ .slots = n, .states = states[0..n], .sp = &sp, .at = undefined };
        var sa: Split = undefined;
        const got = try qRows(&sc, &m, &b, 0, x, &sa);
        try t.expectEqual(n > 1, got != null);
        for (calls) |count| try t.expectEqual(@as(usize, @intFromBool(n > 1)), count);
        if (got) |q| for ([_]A{ sa.pre, sa.post, sa.comb, q.h, q.q, q.kv, q.qr }) |y| {
            try t.expectEqual(n, dim(y, 0));
            try t.expectEqualSlices(i32, ids[0..n], mlx.mlx_array_data_int32(y).?[0..n]);
        };
        st.verify = .{ .n0 = 0, .rows = n, .pend = &.{} };
        b.slots = 1;
        try t.expect(try qRows(&sc, &m, &b, 0, x, &sa) == null);
        if (n >= 2) {
            b.slots = 2;
            try t.expect(try qRows(&sc, &m, &b, 0, x, &sa) != null);
        }
        st.verify = null;
    }
}

test "dsv41_tp batch: the compiled attn_out fallback projects all heads in one call across split boundaries" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    var m: Model = undefined;
    m.batch = .{};
    var regions = [_]@TypeOf(m.regions[0]){.{ .m = &m, .li = 0 }};
    m.regions = &regions;
    var calls: usize = 0;
    const f = mlx.mlx_closure_new_func_payload(&RegionProbe.call, &calls, null);
    defer _ = mlx.mlx_closure_free(f);
    regions[0].fns[@backingInt(dsv41.Region.attn_out)] = f;
    var ids: [16]i32 = undefined;
    for (&ids, 0..) |*id, i| id.* = ci(i);
    for (2..17) |n| {
        calls = 0;
        const first = try sc.ints(ids[0..1], &.{1});
        const rest = try sc.ints(ids[1..n], &.{ci(n - 1)});
        const y = try attnOutRows(&sc, &m, 0, &.{ first, rest }, 1);
        try t.expectEqual(1, calls);
        try dsv41.evalAll(&.{y});
        try t.expectEqual(n, dim(y, 0));
        try t.expectEqualSlices(i32, ids[0..n], mlx.mlx_array_data_int32(y).?[0..n]);
    }
}

test "dsv41_tp batch: one head product for plain steps and verifies, preserving row order and vocabulary padding" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    // Row i selects column i. The three logits of the last shard are padded to four
    // for the gather, so the shape [rows, 3] identifies the actual head product.
    const d = 64;
    var x: [max_states][d]f32 = @splat(@splat(0));
    for (&x, 0..) |*r, i| r[i] = 1;
    const stream = try sc.keep(mlx.mlx_array_new_data(&x, &[_]c_int{ max_states, 1, d }, 3, .float32));
    const pre = try sc.ones(&.{ max_states, 1 }, .float32);
    var m: Model = undefined;
    m.batch = .{};
    m.cfg.rms_norm_eps = 0;
    m.norm = try sc.ones(&.{d}, .float32);
    const w = try sc.reshape(try sc.astype(try sc.arange(0, 3 * d), .float32), &.{ 3, d });
    m.head_part = .{ .lin = .{ .w = w }, .lo = 4, .hi = 7, .rows = 4, .size = 2 };
    var st: State = .{ .gpa = t.allocator, .layers = &.{} };
    const states: [max_states]*State = @splat(&st);
    for ([_]usize{ 0, 1, 2 }) |verify_slots| {
        const limit = if (verify_slots == 1) @as(usize, verify_rows) else max_states;
        for (@max(1, verify_slots)..limit + 1) |n| {
            if (verify_slots != 0) st.verify = .{ .n0 = 0, .rows = n / verify_slots, .pend = &.{} };
            var held = [_]A{ try sc.slice(stream, 0, 0, n), try sc.slice(pre, 0, 0, n), none, none };
            const sp = dsv41.spansOf(&held, 1, n, n, 0);
            const b: Step = .{ .slots = if (verify_slots == 0) n else verify_slots, .states = states[0..n], .sp = &sp, .at = undefined };
            var step_sc = Scope.init(t.allocator, s);
            defer step_sc.deinit();
            const y = try headRows(&step_sc, &m, &b);
            var products: usize = 0;
            for (step_sc.items.items) |a| {
                const shape = mlx.getShape(a);
                if (shape.len != 2 or shape[1] != 3 or shape[0] == d) continue;
                try t.expectEqual(ci(n), shape[0]);
                products += 1;
            }
            try t.expectEqual(1, products);
            try t.expectEqualSlices(c_int, &.{ ci(n), 4 }, mlx.getShape(y));
            try dsv41.evalAll(&.{y});
            const data = mlx.mlx_array_data_float32(y).?;
            for (0..n) |i| {
                for (0..3) |j| try t.expectApproxEqAbs(@as(f32, @floatFromInt(8 * (j * d + i))), data[4 * i + j], 0.001);
                try t.expectEqual(0, data[4 * i + 3]);
            }
        }
    }
}

test "dsv41_tp batch: CPU fallback runs ffn_pre once per cut up to a full verify group" {
    // Count calls at the region boundary on CPU. Echo the stream in all seven outputs.
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(std.testing.allocator, s);
    defer sc.deinit();
    var m: Model = undefined;
    var layers: [1]dsv41.Layer = undefined;
    var regions = [_]@TypeOf(m.regions[0]){.{ .m = &m, .li = 0 }};
    m.layers = &layers;
    m.regions = &regions;
    var calls: usize = 0;
    const f = mlx.mlx_closure_new_func_payload(&RegionProbe.call, &calls, null);
    defer _ = mlx.mlx_closure_free(f);
    m.regions[0].fns[@backingInt(dsv41.Region.ffn_pre)] = f;
    var ids: [max_rows]i32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i);
    for (2..max_rows + 1) |n| {
        if (n > max_states and n != 33 and n != 79 and n != max_rows) continue;
        calls = 0;
        const x = try sc.ints(ids[0..n], &.{ci(n)});
        const ys = try ffnIn(&sc, &m, 0, x, x, &.{ .pre = x, .post = x, .comb = x }, 2);
        try std.testing.expectEqual((n + 15) / 16, calls);
        try dsv41.evalAll(&ys);
        for (ys) |y| {
            try std.testing.expectEqual(n, dim(y, 0));
            try std.testing.expectEqualSlices(i32, ids[0..n], mlx.mlx_array_data_int32(y).?[0..n]);
        }
    }
}

test "dsv41_tp batch: a step's rows are cut into near-equal runs, every row in one" {
    const t = std.testing;
    for (1..max_rows + 1) |n| for ([_]usize{ 1, 3, 6, 8 }) |most| {
        var at: usize = 0;
        var i: usize = 0;
        while (cut(n, most, i)) |r| : (i += 1) {
            try t.expectEqual(at, r[0]);
            try t.expect(r[1] > r[0] and r[1] - r[0] <= most);
            at = r[1];
        }
        try t.expectEqual(n, at);
    };
}

test "dsv41_tp group: pooling marks and target rows start over at each slot" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    var m: Model = undefined;
    m.s = s;
    m.act = .float32;
    m.n_layers = 1;
    m.cfg = .{ .head_dim = 4, .sliding_window = 4 };
    var stages: [1]dsv41.Layer = undefined;
    m.dspark = .{ .stages = &stages, .targets = &.{0}, .block = 3, .heads = undefined };
    var a = try dsv41.initState(&m, t.allocator);
    defer a.deinit();
    var b = try dsv41.initState(&m, t.allocator);
    defer b.deinit();
    const states = [_]*State{ &a, &a, &a, &b, &b };
    var batch_step: Step = .{ .slots = 2, .states = &states, .at = &.{ 12, 13, 14, 5, 6 }, .targets = 1, .sp = undefined };
    defer batch_step.deinit();
    const main = try sc.ints(&.{ 11, 12, 13, 41, 42 }, &.{ 5, 1 });
    dsv41.hold(&batch_step.main[0], main);
    for ([_]*State{ &a, &b }, [_]usize{ 12, 5 }, [_]usize{ 3, 2 }) |st, pos, rows| {
        const pend = try t.allocator.alloc(A, 2 * rows);
        @memset(pend, none);
        st.verify = .{ .n0 = pos, .rows = rows, .pend = pend };
        st.n = pos + rows;
    }
    for (states, 0..) |st, k| {
        dsv41.hold(&st.layers[0].pend_kv, try sc.i(ci(k + 1)));
        batch_step.enter(0, k);
    }
    try batch_step.saveMain(&sc, main, 4);
    for ([_]*State{ &a, &b }, [_][]const i32{ &.{ 11, 12, 13 }, &.{ 41, 42 } }, [_]usize{ 2, 1 }) |st, want, keep| {
        const x = st.verify.?.main;
        try mlx.check(mlx.mlx_array_eval(x));
        try t.expectEqualSlices(i32, want, mlx.mlx_array_data_int32(x).?[0..want.len]);
        // The real stage projection is Metal-only. Check the restored pooling state on CPU.
        dsv41.hold(&st.verify.?.main, none);
        try st.settle(&m, keep);
        var value: i32 = undefined;
        try mlx.check(mlx.mlx_array_item_int32(&value, st.layers[0].pend_kv));
        try t.expectEqual(if (st == &a) @as(i32, 3) else 5, value);
    }
    // A plain step's requests keep their own rows of it.
    const plain: Step = .{ .slots = 2, .states = &.{ &b, &a }, .at = &.{ 7, 15 }, .targets = 1, .sp = undefined };
    try plain.saveMain(&sc, main, 4);
    for (plain.states, 0..) |st, k| {
        try t.expectEqual(1, st.late.items.len);
        try t.expectEqual(k, st.late.items[0].row);
        try t.expect(mlx.mlx_array_data_int32(st.late.items[0].main) == mlx.mlx_array_data_int32(main));
    }
}

test "dsv41_tp batch: verify experts run in full or balanced 64-row parts independently of product cuts" {
    const t = std.testing;
    try t.expectEqual(64, dsv41.tp_moe_cap);
    for ([_]usize{ 5, 16, 17, 48, 64, 65, 96, 129, 256 }) |n| {
        var i: usize = 0;
        var end: usize = 0;
        while (cut(n, dsv41.tp_moe_cap, i)) |r| : (i += 1) {
            try t.expectEqual(end, r[0]);
            try t.expect(r[1] - r[0] <= 64);
            try t.expect(r[1] - r[0] >= @min(n, 32));
            end = r[1];
        }
        try t.expectEqual((n + 63) / 64, i);
        try t.expectEqual(n, end);
    }
}

test "dsv41_tp batch: a grouped ring write retains every proposal's causal window across wrap and rewind" {
    const t = std.testing;
    const window = 8;
    const cap = window + verify_rows;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    const old = try sc.reshape(try sc.arange(0, cap), &.{ cap, 1 });
    var ring: dsv41.Ring = .{ .buf = sc.out(old), .cap = cap, .width = 1 };
    defer _ = mlx.mlx_array_free(ring.buf);
    const start = cap - 2;
    var rows: [verify_rows]dsv41.FusedRows = undefined;
    for (&rows, 0..) |*rw, i| rw.kv = try sc.ints(&.{ci(start + i + 100)}, &.{ 1, 1 });
    try writeWindow(&sc, &ring, start, &rows);
    for (0..verify_rows) |i| {
        const lo = start + i + 1 - window;
        const got = try ring.read(&sc, lo, lo + window);
        try dsv41.evalAll(&.{got});
        for (0..window) |k| try t.expectEqual(ci(if (lo + k < start) lo + k else lo + k + 100), mlx.mlx_array_data_int32(got).?[k]);
    }
    const next = start + 3;
    rows[0].kv = try sc.ints(&.{-1}, &.{ 1, 1 });
    try writeWindow(&sc, &ring, next, rows[0..1]);
    const got = try ring.read(&sc, next + 1 - window, next + 1);
    try dsv41.evalAll(&.{got});
    try t.expectEqualSlices(i32, &.{ 18, 19, 20, 21, 122, 123, 124, -1 }, mlx.mlx_array_data_int32(got).?[0..window]);
}

test "dsv41_tp batch: a group's rows keep their own request's positions" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    var at: [max_rows]usize = undefined;
    for (&at, 0..) |*p, i| p.* = (i % verify_rows) + (i / verify_rows) * 317;
    const pos = try positions(&sc, &at, null);
    try dsv41.evalAll(&.{pos});
    const got = mlx.mlx_array_data_int32(pos).?;
    for (at, 0..) |p, i| try t.expectEqual(ci(p), got[i]);
    // Behind a place the host does not know.
    const behind = try positions(&sc, &at, try sc.i(1000));
    try dsv41.evalAll(&.{behind});
    for (at, 0..) |p, i| try t.expectEqual(ci(1000 + p), mlx.mlx_array_data_int32(behind).?[i]);
}

test "dsv41_tp picks together: a run stops at six rows, at the first key and where candidate blocks begin" {
    const g: dkern.topk.Geom = .{};
    const edge = g.kb * g.bs;
    for ([_][4]usize{
        // ratio, position, rows left, rows in the run
        .{ 1, 3000, 1, 1 },
        .{ 1, 3000, 4, 4 },
        .{ 1, 3000, 9, 6 },
        .{ 1, 0, 6, 6 },
        .{ 2, 0, 6, 1 },
        .{ 2, 1, 6, 6 },
        .{ 1, g.k - 3, 6, 6 },
        .{ 1, edge - 3, 6, 3 },
        .{ 1, edge, 6, 6 },
        .{ 2, 2 * edge - 2, 6, 3 },
    }) |c| try std.testing.expectEqual(c[3], dsv41.picksRun(g, c[0], c[1], c[2]));
}

/// Two requests' rows at an index layer that makes candidate blocks and at one that reads them: together against a row at
/// a time.
const PickRig = struct {
    const kb = 2048;
    /// The index of a pack: the release's.
    const Index = struct { heads: c_int = 32, width: c_int = 128, topk: u32 = 512, kb: u32 = kb, bs: u32 = 8 };
    const rows = [2]usize{ 6, 3 };
    const all = rows[0] + rows[1];
    const Slip = enum { none, neighbour_keys, short_last_row, other_key_count };

    sc: Scope,
    m: Model = undefined,
    layers: [2]dsv41.Layer = undefined,
    caches: [2][2]dsv41.LState = undefined,
    states: [2]State = undefined,
    at: [all]usize = undefined,
    iw: A = undefined,
    iq: A = undefined,

    fn noise(r: *PickRig, shape: []const c_int, seed: u64) !A {
        var n: usize = 1;
        for (shape) |d| n *= @intCast(d);
        const vals = try r.sc.a.alloc(f32, n);
        defer r.sc.a.free(vals);
        var rnd: std.Random.DefaultPrng = .init(seed);
        for (vals) |*v| v.* = 2 * rnd.random().float(f32) - 1;
        return r.sc.keep(mlx.mlx_array_new_data(vals.ptr, shape.ptr, @intCast(shape.len), .float32));
    }

    fn open(r: *PickRig, s: mlx.mlx_stream, ix: Index, ratio: usize, from: [2]usize) !void {
        r.* = .{ .sc = .init(std.testing.allocator, s) };
        errdefer r.sc.deinit();
        r.m.s = s;
        r.m.n_layers = 2;
        r.m.cfg = .{ .dsv4_index_n_heads = @intCast(ix.heads), .dsv4_index_head_dim = @intCast(ix.width), .dsv4_index_topk = ix.topk, .dsv41_kv_sources = 1, .dsv41_index_sources = 3, .dsv41_candidate_source = 0, .dsv41_candidate_topk_blocks = ix.kb, .dsv41_candidate_block_size = ix.bs };
        for (&r.layers, 0..) |*ly, li| {
            r.m.cfg.dsv4_compress_ratios[li] = @intCast(ratio);
            ly.ratio = @intCast(ratio);
            ly.comp = null;
            ly.idx = .{ .wq_b = .{ .w = none }, .weights_proj = .{ .w = none }, .wk = null, .k_norm = none };
        }
        r.m.layers = &r.layers;
        var k: usize = 0;
        for (&r.states, &r.caches, from, rows, 0..) |*st, *ls, p0, n, u| {
            const keys = (p0 + n) / ratio;
            for (ls) |*l| l.* = .{ .win = undefined };
            // The newest keys are the loudest: a row that sees one more or one less picks other keys.
            const loud = try r.sc.mul(try r.noise(&.{ ci(keys), ix.width }, 10 + u), try r.sc.where(try r.sc.op2(mlx.mlx_less, try r.sc.reshape(try r.sc.arange(0, keys), &.{ -1, 1 }), try r.sc.i(ci(keys - @min(keys, 8)))), try r.sc.f(1), try r.sc.f(8)));
            ls[0].idx_k = .{ .width = @intCast(ix.width), .dtype = .bfloat16 };
            ls[0].comp = .{ .width = 4, .dtype = .bfloat16 };
            try ls[0].idx_k.?.append(loud, s);
            try ls[0].comp.?.append(try r.noise(&.{ ci(keys), 4 }, 20 + u), s);
            st.* = .{ .gpa = std.testing.allocator, .layers = ls };
            for (0..n) |i| r.at[k + i] = p0 + i;
            k += n;
        }
        r.iq = try r.noise(&.{ all, ix.heads, ix.width }, 3);
        r.iw = try r.sc.astype(try r.sc.op1(mlx.mlx_abs, try r.noise(&.{ all, ix.heads }, 4)), .bfloat16);
    }

    fn close(r: *PickRig) void {
        for (&r.caches) |*ls| for ([_]*dsv41.Rows{ &ls[0].idx_k.?, &ls[0].comp.? }) |x| {
            _ = mlx.mlx_array_free(x.buf);
        };
        r.sc.deinit();
    }

    fn state(r: *PickRig, k: usize) *State {
        return &r.states[@intFromBool(k >= rows[0])];
    }

    /// Whether every row's picks, blocks and key count at both layers are what it gets alone. `slip`: a mistake planted in
    /// the first layer's shared launch.
    fn same(r: *PickRig, slip: Slip, runs: *std.ArrayList(usize)) !bool {
        const sc = &r.sc;
        var states: [all]*State = undefined;
        for (&states, 0..) |*st, k| st.* = r.state(k);
        var b: Step = .{ .slots = 2, .states = &states, .at = &r.at, .sp = undefined };
        defer b.deinit();
        var alone: [all]dsv41.Shared = @splat(.{});
        var equal = true;
        for (0..2) |li| {
            var k: usize = 0;
            while (k < all) {
                var out: [all]dsv41.FusedReads = undefined;
                const user: usize = @intFromBool(k >= rows[0]);
                const mine = r.caches[user][0].idx_k.?;
                if (li == 0) switch (slip) {
                    .none => {},
                    .neighbour_keys => r.caches[user][0].idx_k = r.caches[1 - user][0].idx_k,
                    .short_last_row => r.at[k] -= 1,
                    .other_key_count => r.at[k] += 1,
                };
                const n = blk: {
                    defer {
                        r.caches[user][0].idx_k = mine;
                        if (li == 0) switch (slip) {
                            .none, .neighbour_keys => {},
                            .short_last_row => r.at[k] += 1,
                            .other_key_count => r.at[k] -= 1,
                        };
                    }
                    break :blk try b.pickRun(sc, &r.m, li, k, r.iw, r.iq, out[k..]);
                };
                if (slip == .none) try runs.append(std.testing.allocator, n);
                if (n == 0) {
                    var sh = b.shared(k);
                    const rw = try r.lone(k);
                    out[k] = try dsv41.fusedPicks(sc, &r.m, r.state(k), li, &rw, r.at[k], 1, &sh, true);
                    b.keep(k, &sh);
                }
                for (k..k + @max(n, 1)) |i| {
                    const rw = try r.lone(i);
                    const want = try dsv41.fusedPicks(sc, &r.m, r.state(i), li, &rw, r.at[i], 1, &alone[i], true);
                    for ([_][2]A{ .{ want.topk, out[i].topk }, .{ want.topk, b.topks[i] }, .{ alone[i].cand, b.cands[i] } }) |pair| {
                        if ((pair[0].ctx == null) != (pair[1].ctx == null)) equal = false else if (pair[0].ctx != null) equal = try sameBytes(pair[0], pair[1], sc) and equal;
                    }
                    const len = struct {
                        fn of(x: A) usize {
                            return if (x.ctx == null) 0 else dim(x, 0);
                        }
                    }.of;
                    equal = equal and len(want.comp) == len(out[i].comp);
                }
                k += @max(n, 1);
            }
        }
        return equal;
    }

    fn lone(r: *PickRig, k: usize) !dsv41.FusedRows {
        return .{ .q = none, .kv = none, .comp = null, .iw = try row(&r.sc, r.iw, k), .iq = try row(&r.sc, r.iq, k) };
    }

    fn check(r: *PickRig, want: []const usize, slips: []const Slip) !void {
        var runs: std.ArrayList(usize) = .empty;
        defer runs.deinit(std.testing.allocator);
        try std.testing.expect(try r.same(.none, &runs));
        try std.testing.expectEqualSlices(usize, want, runs.items);
        for (slips) |slip| std.testing.expect(!try r.same(slip, &runs)) catch |e| {
            std.debug.print("planted {t} went unseen\n", .{slip});
            return e;
        };
    }
};

test "dsv41_tp picks together: rows that pick every key they see get their own reach" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var r: PickRig = undefined;
    for ([_]struct { ratio: usize, from: [2]usize, runs: []const usize }{
        .{ .ratio = 1, .from = .{ 300, 40 }, .runs = &.{ 6, 3, 6, 3 } },
        .{ .ratio = 2, .from = .{ 101, 700 }, .runs = &.{ 6, 3, 6, 3 } },
        // Its first row sees no key at all.
        .{ .ratio = 2, .from = .{ 0, 9 }, .runs = &.{ 0, 5, 3, 0, 5, 3 } },
    }) |c| {
        try r.open(s, .{}, c.ratio, c.from);
        defer r.close();
        r.m.dec.topk.tg = 1024;
        // Off by one position moves no group of two at every row, but it does at some.
        try r.check(c.runs, if (c.from[0] == 0) &.{} else &.{ .short_last_row, .other_key_count });
    }
}

test "dsv41_tp picks together: rows that hold block masks go alone, whatever the masks' widths" {
    mlx.installErrorHandler(); // so that a failed join is an error here and not the end of the process
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var r: PickRig = undefined;
    // The fused scorer does not serve these heads: MLX's own path then leaves a mask over the blocks a row sees.
    const ix: PickRig.Index = .{ .heads = 8, .width = 32, .topk = 4, .kb = 3, .bs = 2 };
    try r.open(s, ix, 1, .{ 7, 9 });
    defer r.close();
    var states: [PickRig.all]*State = undefined;
    for (&states, 0..) |*st, k| st.* = r.state(k);
    var b: Step = .{ .slots = 2, .states = &states, .at = &r.at, .sp = undefined };
    defer b.deinit();
    for ([_]bool{ true, false }) |own_width| {
        for (r.at, 0..) |p, k| dsv41.hold(&b.cands[k], try r.sc.zeros(&.{ 1, ci(if (own_width) (p + 1 + ix.bs - 1) / ix.bs else 8) }, .bool_));
        var out: [PickRig.all]dsv41.FusedReads = undefined;
        for ([_]usize{ 0, PickRig.rows[0] }) |k| try std.testing.expectEqual(0, try b.pickRun(&r.sc, &r.m, 1, k, r.iw, r.iq, out[k..]));
        for (b.cands[0..PickRig.all], b.topks[0..PickRig.all]) |c, t| try std.testing.expect(mlx.mlx_array_dtype(c) == .bool_ and dim(c, 0) == 1 and t.ctx == null);
    }
}

test "dsv41_tp picks together: one launch gives each row of a request the picks and blocks it gets alone" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !kit.mlx_device.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var r: PickRig = undefined;
    const scorer = try dkern.idx_score.build();
    defer @constCast(&scorer).deinit();
    var topk = try dkern.topk.Kernels.build();
    defer topk.deinit();
    try dkern.topk.probe(std.testing.allocator, &topk, s);
    for ([_]struct { ratio: usize, from: [2]usize, runs: []const usize }{
        .{ .ratio = 1, .from = .{ 3000, 700 }, .runs = &.{ 6, 3, 6, 3 } },
        .{ .ratio = 2, .from = .{ 9001, 1500 }, .runs = &.{ 6, 3, 6, 3 } },
        // Some rows pick every key they see, the last ones of the same launch no longer do.
        .{ .ratio = 1, .from = .{ 508, 900 }, .runs = &.{ 6, 3, 6, 3 } },
        // Candidate blocks begin in the middle of the first request's rows.
        .{ .ratio = 1, .from = .{ PickRig.kb * 8 - 3, 20000 }, .runs = &.{ 3, 3, 3, 3, 3, 3 } },
    }) |c| {
        try r.open(s, .{}, c.ratio, c.from);
        defer r.close();
        r.m.dec.idx_score = scorer;
        r.m.dec.topk = topk;
        try r.check(c.runs, &.{ .neighbour_keys, .short_last_row, .other_key_count });
    }
}

test "grouped projections keep index rows and recover exact queries on fallback" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    const x = try sc.reshape(try sc.arange(0, 12), &.{ 4, 3 });
    const all: dsv41.FusedRows = .{ .q = x, .kv = x, .comp = x, .iw = x, .iq = x };
    var rows: [4]dsv41.FusedRows = undefined;
    for ([_]bool{ true, false }) |grouped| {
        const before = sc.items.items.len;
        try splitProjections(&sc, &rows, all, grouped);
        try t.expectEqual(rows.len * @as(usize, if (grouped) 3 else 5), sc.items.items.len - before);
        for (rows, 0..) |rw, k| {
            const q = try queryRow(&sc, rw, if (grouped) x else null, k);
            for ([_]A{ q, rw.iw.?, rw.iq.?, rw.comp.? }) |a| {
                try mlx.check(mlx.mlx_array_eval(a));
                try t.expectEqualSlices(i32, &.{ ci(k * 3), ci(k * 3 + 1), ci(k * 3 + 2) }, mlx.mlx_array_data_int32(a).?[0..3]);
            }
        }
    }
}

test "dsv41_tp solo verify: deferred queries recover each row without slicing keys" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(std.testing.allocator, s);
    defer sc.deinit();
    const x = try sc.slice(try probeRows(&sc, 8), 0, 0, wob.rows);
    var rs: [wob.rows]dsv41.FusedRows = undefined;
    try splitProjections(&sc, &rs, .{ .q = x, .kv = x, .comp = x, .iw = null, .iq = null }, true);
    for (rs, 0..) |r, i| {
        try std.testing.expect(r.q.ctx == null and r.kv.ctx == null);
        const q = try queryRow(&sc, r, x, i);
        try std.testing.expect(try sameBytes(q, r.comp.?, &sc));
    }
}

test "dsv41_tp solo wo_b: require packed MXFP8 on both axes with no affine bias" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(std.testing.allocator, s);
    defer sc.deinit();
    const w = try sc.zeros(&.{ wob.outputs, wob.inputs / 4 }, .uint32);
    const scales = try sc.zeros(&.{ wob.outputs, wob.inputs / 32 }, .uint8);
    try dsv41.evalAll(&.{ w, scales });
    var l: dsv41.Lin = .{ .w = w, .s = scales, .qp = .{ .group_size = 32, .bits = 8, .mode = .mxfp8 } };
    try std.testing.expect(wob.serves(&l));
    l.b = scales;
    try std.testing.expect(!wob.serves(&l));
    l.b = none;
    l.qp.group_size = 64;
    try std.testing.expect(!wob.serves(&l));
    l.qp.group_size = 32;
    l.w = try sc.slice(w, 0, 0, wob.outputs - 1);
    try std.testing.expect(!wob.serves(&l));
    l.w = w;
    l.s = try sc.slice(scales, 1, 0, wob.inputs / 32 - 1);
    try std.testing.expect(!wob.serves(&l));
}

test "dsv41_tp solo wo_b: Metal matches MLX on six rows and declines five" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !kit.mlx_device.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const a = std.testing.allocator;
    var sc = Scope.init(a, s);
    defer sc.deinit();
    var rnd: std.Random.DefaultPrng = .init(41);
    const codes = try a.alloc(u8, wob.outputs * wob.inputs);
    defer a.free(codes);
    rnd.random().bytes(codes);
    for (codes) |*c| c.* &= 0xbf;
    const w = try sc.keep(mlx.mlx_array_new_data(codes.ptr, &.{ wob.outputs, wob.inputs / 4 }, 2, .uint32));
    @memset(codes[0 .. wob.outputs * wob.inputs / 32], 120);
    const scales = try sc.keep(mlx.mlx_array_new_data(codes.ptr, &.{ wob.outputs, wob.inputs / 32 }, 2, .uint8));
    var layers: [1]dsv41.Layer = undefined;
    layers[0].wo_b = .{ .w = w, .s = scales, .qp = .{ .group_size = 32, .bits = 8, .mode = .mxfp8 } };
    var m: Model = undefined;
    m.s = s;
    m.layers = &layers;
    m.act = .bfloat16;
    const k = try checkedWoB(a, &m) orelse return error.SixRowWoBMismatch;
    defer k.deinit();
    const x = try sc.slice(try probeRows(&sc, wob.inputs), 0, 0, 5);
    try std.testing.expect(try k.apply(&sc, &layers[0].wo_b, x) == null);
}

test "dsv41_tp paired attention merge requires matching FP32 partials" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    const Part = dkern.attn.Partials;
    var parts: [2]Part = undefined;
    for (&parts, [_]c_int{ 3, 5 }) |*p, n| p.* = .{
        .acc = try sc.zeros(&.{ n, 16, 8, 512 }, .float32),
        .m = try sc.ones(&.{ n, 16, 8 }, .float32),
        .l = try sc.ones(&.{ n, 16, 8 }, .float32),
        .splits = 8,
    };
    try t.expectEqual(@as(?usize, 8), pairRows(&parts));
    try t.expect(pairRows(parts[0..1]) == null);
    try t.expect(pairRows(&(parts ++ [_]Part{parts[0]})) == null);
    var bad = parts;
    bad[1].splits = 4;
    try t.expect(pairRows(&bad) == null);
    bad = parts;
    bad[1].m = parts[0].m;
    try t.expect(pairRows(&bad) == null);
    bad = parts;
    bad[1].l = try sc.astype(bad[1].l, .bfloat16);
    try t.expect(pairRows(&bad) == null);
    bad = parts;
    bad[1].acc = try sc.slice(bad[1].acc, 1, 0, 8);
    try t.expect(pairRows(&bad) == null);
}

test "dsv41_tp grouped attention: fewer splits give the same heads within rounding" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !kit.mlx_device.naxAvailable()) return error.SkipZigTest;
    for ([_]usize{ 512, 0 }) |picks| try checkFewSplits(picks);
}

/// 32 requests of four rows with a 128-row window each and `picks` picks a row.
fn checkFewSplits(picks: usize) !void {
    const t = std.testing;
    const slots = 32;
    const each = 4;
    const steps = [_]usize{ 1, slots * each };
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    const merge = try dsv41.buildKernel("dsv41tp_attn_merge_rows", &dsv41.ATTN_MERGE_INS, &.{"out"}, merge_rows, dsv41.UNROPE_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(merge);
    const pair = try buildSplitMerge();
    defer _ = mlx.mlx_fast_metal_kernel_free(pair);
    const kern = try dkern.attn.buildUsers();
    defer _ = mlx.mlx_fast_metal_kernel_free(kern);
    var ly: [1]dsv41.Layer = undefined;
    ly[0].sink = try sc.ones(&.{ 1, 32, 1 }, .float32);
    var m: Model = undefined;
    m.n_layers = 1;
    m.layers = &ly;
    m.act = .bfloat16;
    m.cfg.sliding_window = 128;
    m.cfg.dsv4_compress_ratios[0] = 0;
    m.cfg.dsv4_rope_head_dim = 64;
    m.rope_plain.inv = try sc.astype(try sc.arange(1, 33), .float32);
    m.batch = .{ .merge = merge, .split_merge = pair };

    var rnd: std.Random.DefaultPrng = .init(61);
    const Draw = struct {
        fn normal(scope: *Scope, r: std.Random, shape: []const c_int) !A {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const v = try t.allocator.alloc(f32, n);
            defer t.allocator.free(v);
            for (v) |*x| x.* = r.floatNorm(f32);
            const x = try scope.astype(try scope.keep(mlx.mlx_array_new_data(v.ptr, shape.ptr, @intCast(shape.len), .float32)), .bfloat16);
            try dsv41.evalAll(&.{x});
            return x;
        }
    };
    const cap = m.cfg.sliding_window + dsv41.RING_SLACK;
    const pool = 1024;
    const q = try Draw.normal(&sc, rnd.random(), &.{ slots * each, 32, 512 });
    var reads: [slots * each]dsv41.FusedReads = undefined;
    var users: [slots]dkern.attn.User = undefined;
    var at: [slots * each]usize = undefined;
    for (&users, 0..) |*u, i| {
        const block = reads[i * each ..][0..each];
        u.* = .{ .win = .{ .buf = try Draw.normal(&sc, rnd.random(), &.{ ci(cap), 512 }), .cap = cap, .width = 512 }, .p0 = 5000 + 97 * i, .reads = block };
        const comp = if (picks > 0) try Draw.normal(&sc, rnd.random(), &.{ pool, 512 }) else none;
        for (block, 0..) |*rd, r| {
            at[i * each + r] = u.p0 + r;
            rd.* = .{ .fresh = null, .comp = comp };
            var ids: [512]i32 = undefined;
            const step_ = pool / ids.len;
            for (&ids, 0..) |*o, k| o.* = @intCast(k * step_ + rnd.random().uintLessThan(usize, step_));
            if (picks > 0) {
                rd.topk = try sc.ints(ids[0..picks], &.{ 1, ci(picks) });
                try dsv41.evalAll(&.{rd.topk});
            }
        }
    }
    const Run = struct {
        fn heads(scope: *Scope, model: *const Model, k: mlx.mlx_fast_metal_kernel, query: A, all: []const dkern.attn.User, positions_: []const usize, total: usize) !A {
            var parts: [slots / dkern.attn.USERS]dkern.attn.Partials = undefined;
            const n = all.len / dkern.attn.USERS;
            const rows = dkern.attn.USERS * each;
            for (parts[0..n], 0..) |*o, i|
                o.* = try dkern.attn.usersPartials(scope, k, model, try scope.slice(query, 0, i * rows, (i + 1) * rows), all[i * dkern.attn.USERS ..][0..dkern.attn.USERS], 0.0442, total) orelse return error.UsersDeclined;
            var runs: [slots / dkern.attn.USERS]A = undefined;
            return scope.concat(try mergeHeads(scope, model, 0, positions_[0 .. n * rows], parts[0..n], &runs), 0);
        }
    };
    var out: [steps.len]A = undefined;
    for (&out, steps) |*o, total| o.* = try sc.astype(try Run.heads(&sc, &m, kern, q, &users, &at, total), .float32);
    try dsv41.evalAll(&out);
    const size = slots * each * 32 * 512;
    const want = mlx.mlx_array_data_float32(out[0]).?[0..size];
    var top: f32 = 0;
    for (want) |v| top = @max(top, @abs(v));
    for (out[1..], steps[1..]) |o, total| {
        var off: f32 = 0;
        for (want, mlx.mlx_array_data_float32(o).?[0..size]) |a, b| off = @max(off, @abs(a - b));
        // Two BF16 steps at the largest head value.
        t.expect(top > 0 and off <= top / 64) catch |err| {
            std.debug.print("{d} picks, a step of {d} rows: off by {d} of {d}\n", .{ picks, total, off, top });
            return err;
        };
    }
}

test "dsv41_tp paired attention merge: Metal matches concatenation bitwise across unequal blocks and position resets" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    try checkPairedMerge(.{ 3, 8, 29, 24 }, 4, 8, 41);
    // Compare the full pair with both split counts seen in grouped verification.
    try checkPairedMerge(.{ 32, 32, 32, 32 }, 4, 8, 42);
    try checkPairedMerge(.{ 31, 33, 24, 40 }, 8, 4, 43);
    try checkPairedMerge(.{ 1, 63, 63, 1 }, 4, 8, 44);
    try checkPairedMerge(.{ 31, 29, 30, 31 }, 8, 4, 45);
    // Four blocks of one split count, a group of 32 requests: two pairs against one concatenation.
    try checkPairedMerge(.{ 32, 32, 32, 32 }, 4, 4, 46);
    try checkPairedMerge(.{ 3, 40, 24, 29 }, 8, 8, 47);
}

fn checkPairedMerge(rows: [4]usize, sa: usize, sb: usize, seed: u64) !void {
    const t = std.testing;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    const kernel = try dsv41.buildKernel("dsv41tp_attn_merge_rows", &dsv41.ATTN_MERGE_INS, &.{"out"}, merge_rows, dsv41.UNROPE_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(kernel);
    const pair = try buildSplitMerge();
    defer _ = mlx.mlx_fast_metal_kernel_free(pair);
    var ly: [1]dsv41.Layer = undefined;
    ly[0].sink = try sc.ones(&.{ 1, 32, 1 }, .float32);
    var m: Model = undefined;
    m.n_layers = 1;
    m.layers = &ly;
    m.act = .bfloat16;
    m.cfg.dsv4_compress_ratios[0] = 0;
    m.cfg.dsv4_rope_head_dim = 64;
    m.rope_plain.inv = try sc.astype(try sc.arange(1, 33), .float32);
    var positions_buf: [128]usize = undefined;
    const at = positions_buf[0 .. rows[0] + rows[1] + rows[2] + rows[3]];
    for (at, 0..) |*p, i| p.* = if (i % 8 == 0) 0 else (997 * i + 41) % 32768;
    var rnd: std.Random.DefaultPrng = .init(seed);
    // Two pairs of blocks. Different split counts force two merges, so the
    // second pair must read a suffix of the positions, after the first pair.
    var parts: [4]dkern.attn.Partials = undefined;
    for (&parts, rows, [_]usize{ sa, sa, sb, sb }) |*p, n, splits| {
        const size = n * 32 * splits;
        const vals = try t.allocator.alloc(u32, size * 512);
        defer t.allocator.free(vals);
        rnd.random().bytes(std.mem.sliceAsBytes(vals));
        // Finite signed FP32 inputs, distributed across multiple exponents.
        for (vals) |*v| v.* = (v.* & 0x83ffffff) | 0x3c000000;
        const shape = [_]c_int{ ci(n), 32, ci(splits), 512 };
        const acc = try sc.keep(mlx.mlx_array_new_data(vals.ptr, &shape, 4, .float32));
        for (vals[0..size], 0..) |*v, i| {
            if (i % 7 == 0) v.* = @bitCast(-std.math.inf(f32));
        }
        const mx = try sc.keep(mlx.mlx_array_new_data(vals.ptr, &shape, 3, .float32));
        for (vals[0..size], 0..) |*v, i| v.* = if (i % 7 == 0) 0 else v.* & 0x7fffffff;
        const total = try sc.keep(mlx.mlx_array_new_data(vals.ptr, &shape, 3, .float32));
        p.* = .{ .acc = acc, .m = mx, .l = total, .splits = ci(splits) };
    }
    m.batch = .{ .merge = kernel };
    var gold: [4]A = undefined;
    const ref = try mergeHeads(&sc, &m, 0, at, &parts, &gold);
    try t.expectEqual(@as(usize, if (sa == sb) 1 else 2), ref.len);
    m.batch.split_merge = pair;
    var paired: [4]A = undefined;
    const got = try mergeHeads(&sc, &m, 0, at, &parts, &paired);
    try t.expectEqual(2, got.len);
    for (got, [_]c_int{ ci(rows[0] + rows[1]), ci(rows[2] + rows[3]) }) |y, n| try t.expectEqualSlices(c_int, &.{ n, 32, 512 }, mlx.getShape(y));
    try t.expect(try sameBytes(try sc.concat(ref, 0), try sc.concat(got, 0), &sc));
    // An odd block at the end takes the original merge, whose join of one block copies nothing.
    if (sa == sb) {
        const three = rows[0] + rows[1] + rows[2];
        const odd = try mergeHeads(&sc, &m, 0, at[0..three], parts[0..3], &paired);
        try t.expectEqual(2, odd.len);
        try t.expect(try sameBytes(try sc.slice(ref[0], 0, 0, three), try sc.concat(odd, 0), &sc));
    }
}

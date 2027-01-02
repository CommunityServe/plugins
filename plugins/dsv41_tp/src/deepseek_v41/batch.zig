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
const round_gaps = @import("round_gaps.zig");
const round = @import("round.zig");
const row_steps = @import("row_steps.zig");
const ride_rounds = @import("prompt/ride_rounds.zig");
const engram_wide = @import("engram_wide.zig");
const engram_parts = @import("engram_parts.zig");
const sampled = @import("sampled.zig");
const FusedDraw = @import("draw_fused.zig").Kernels;
const expert_vote = @import("expert_vote.zig");
const dspark = @import("dspark.zig");
const dkern = @import("decode/decode.zig");
const narrow = @import("narrow.zig");
const few_forms = @import("few.zig");
const group_index = @import("group_index.zig");
const round_forms = @import("round_forms.zig");
const trunk = @import("trunk.zig");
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

/// The most requests one plain step takes, where the load groups no more (`Kernels.stepSlots`). A group can have more rows, up to a ring's slack
/// per slot.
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

/// The blocks one launch of `wholeHeads` merges: those of a group of the usual width. A launch binds four buffers a block and four more, so Metal's
/// 31 would end it at six.
const whole_blocks = round.usual_slots / dkern.attn.USERS;

/// `merge_rows` over `n` blocks of one split count, written as the half `[groups, rows, k]` that `wo_a`'s launch reads. The blocks' rows come from
/// their shapes, so uneven drafts make no new kernel.
fn wholeMerge(comptime n: usize) [:0]const u8 {
    comptime {
        var pick: []const u8 = "const int H = p0_m_shape[1];\nint at = i;\nconst device float* pacc = p0_acc;\nconst device float* pm = p0_m;\nconst device float* pl = p0_l;\n";
        for (1..n) |b| pick = pick ++ std.fmt.comptimePrint("if (at >= p{d}_m_shape[0]) {{\nat -= p{d}_m_shape[0];\npacc = p{d}_acc;\npm = p{d}_m;\npl = p{d}_l;\n", .{ b - 1, b - 1, b, b, b });
        for (1..n) |_| pick = pick ++ "}\n";
        const picked = dsv41.patched(merge_rows,
            \\const int H = pm_shape[1];
            \\const size_t base = (size_t(i) * H + h) * S;
        , pick ++ "const size_t base = (size_t(at) * H + h) * S;");
        const placed = dsv41.patched(picked, "out[(size_t(i) * H + h) * D + d] = ",
            \\const int HG = H / GR;
            \\out[((size_t(h / HG) * meta_shape[0] + i) * HG + h % HG) * D + d] = half(float(
        );
        return dsv41.patched(placed, "meta[i], periods);", "meta[i], periods)));");
    }
}

fn buildWholeMerge() ![whole_blocks]?mlx.mlx_fast_metal_kernel {
    var out: [whole_blocks]?mlx.mlx_fast_metal_kernel = @splat(null);
    errdefer freeAll(&out);
    inline for (&out, 1..) |*o, n| {
        const ins = comptime blk: {
            var names: []const [*:0]const u8 = &.{};
            for (0..n) |b| for ([_][]const u8{ "acc", "m", "l" }) |x| {
                names = names ++ [_][*:0]const u8{std.fmt.comptimePrint("p{d}_{s}", .{ b, x })};
            };
            break :blk names ++ [_][*:0]const u8{ "sink", "meta", "periods" };
        };
        o.* = try dsv41.buildKernel(std.fmt.comptimePrint("dsv41tp_whole_merge{d}", .{n}), ins, &.{"out"}, comptime wholeMerge(n), dsv41.UNROPE_HEADER);
    }
    return out;
}

fn freeAll(ks: []?mlx.mlx_fast_metal_kernel) void {
    for (ks) |*k| if (k.*) |x| {
        _ = mlx.mlx_fast_metal_kernel_free(x);
        k.* = null;
    };
}

/// What a step over several requests launches that one request's step does not.
pub const Kernels = struct {
    /// One hc expand for the FFN mixes of 17 rows to a round's limit.
    wide_hc: bool = false,
    /// Both ranks can use the fused norm for the next layer.
    pair_mix: bool = false,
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
    draw_fused: ?FusedDraw = null,
    draws: sampled.Draws = .{},
    /// Only during a verify with drafts sampled from the stage head.
    proposals: ?*@import("drawn.zig").Verify = null,
    /// What the rounds of many requests took.
    price: row_steps.Price = .{},
    /// The query, window and merge kernels with a position a row.
    rope: ?mlx.mlx_fast_metal_kernel = null,
    kv_row: ?mlx.mlx_fast_metal_kernel = null,
    merge: ?mlx.mlx_fast_metal_kernel = null,
    split_merge: ?mlx.mlx_fast_metal_kernel = null,
    /// By the number of blocks, less one.
    whole_merge: [whole_blocks]?mlx.mlx_fast_metal_kernel = @splat(null),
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
        const kv = comptime dsv41.patched(dsv41.KV_ROW_SOURCE, "float(l + off)", "float(off[l])");
        k.rope = try buildRope();
        k.kv_row = try dsv41.buildKernel("dsv41tp_kv_rows", &.{ "x", "w", "periods", "off", "eps" }, &.{"out"}, kv, dsv41.FP8_HEADER);
        k.merge = try dsv41.buildKernel("dsv41tp_attn_merge_rows", &dsv41.ATTN_MERGE_INS, &.{"out"}, merge_rows, dsv41.UNROPE_HEADER);
        k.split_merge = try buildSplitMerge();
        k.whole_merge = try buildWholeMerge();
        k.draft_act = try @import("draft_act.zig").Activation.init(gpa, m);
        k.markov = try dspark.checkedMarkov(gpa, m);
        if (k.markov != null and @import("drawn.zig").on()) k.draw_fused = FusedDraw.probe(gpa, m);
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
            k.group_slots = round.groupWidth();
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

    /// The most requests one plain step takes: a wider group's all share its experts.
    pub fn stepSlots(k: *const Kernels) usize {
        return @max(max_states, k.group_slots);
    }

    pub fn fusedDraw(k: *const Kernels, n: usize) ?*const FusedDraw {
        if (n == 0 or n > round.max_slots) return null;
        return if (k.draw_fused) |*f| f else null;
    }

    pub fn deinit(k: *Kernels) void {
        if (k.draw_fused) |*f| f.deinit();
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
        freeAll(&k.whole_merge);
        if (k.users) |x| _ = mlx.mlx_fast_metal_kernel_free(x);
        if (k.wo_a) |x| x.deinit();
        if (k.twin) |*t| t.deinit();
        if (k.solo_wo_b) |v| v.deinit();
        k.* = .{};
    }
};

/// Compiles over zeros what a round of two to eight writers launches at 5 to 32 rows: its stream mixes, products (few.zig), lists and their merge.
/// Each row count makes its own choices here, as in a round. Without an exchange: each rank does it alone. One that cannot be made fails the load.
pub fn warmSmall(m: *Model) !void {
    if (!mlx.streamIsGpu(m.s)) return;
    const start = kit.util.crt.monotonicMs();
    // A layer without picks and one with them: their lists are cut apart.
    var seen: [2]bool = @splat(false);
    for (0..m.n_layers) |li| {
        const kind = @intFromBool(m.ratio(li) > 0);
        if (seen[kind]) continue;
        seen[kind] = true;
        for (5..dkern.wide_proj.least) |rows| {
            errdefer log.warn("[rows] a group's launches of {d} rows cannot be made here\n", .{rows});
            const saved = trunk.enter(2, rows, false);
            defer trunk.leave(saved);
            try makeSmall(m, li, rows);
        }
    }
    log.info("[rows] a group's launches of 5 to {d} rows made in {d} ms\n", .{ dkern.wide_proj.least - 1, kit.util.crt.monotonicMs() - start });
}

fn makeSmall(m: *Model, li: usize, rows: usize) !void {
    var sc = Scope.init(m.gpa, m.s);
    defer sc.deinit();
    const R = ci(rows);
    const d = ci(m.cfg.hidden_size);
    const hd = ci(m.cfg.head_dim);
    const heads = ci(m.cfg.num_attention_heads);
    if (m.batch.wide_hc) {
        const sp = try few_forms.mix(&sc, m, try sc.zeros(&.{ R, 4, d }, m.act), &m.layers[li].hc_attn, try dsv41.hcEps(&sc, m), few_forms.mixCols(2, rows, true, false));
        try dsv41.evalAll(&.{ sp.pre, sp.post, sp.comb });
    }
    if (try few_forms.queries(&sc, m, li, try sc.zeros(&.{ R, d }, m.act), 2)) |p| try dsv41.evalAll(&.{ p.q, p.kv });
    if (try few_forms.output(&sc, m, li, try sc.zeros(&.{ R, heads, hd }, m.act), 2, rows)) |y| try dsv41.evalAll(&.{y});

    // Two users' lists of one length, and the merge of their splits.
    const kern = m.batch.users orelse return;
    const cap = m.cfg.sliding_window + dsv41.RING_SLACK;
    var reads: [2 * verify_rows]dsv41.FusedReads = undefined;
    for (reads[0..rows]) |*r| r.* = if (m.ratio(li) > 0)
        .{ .fresh = null, .comp = try sc.zeros(&.{ 1, hd }, .bfloat16), .topk = try sc.zeros(&.{ 1, ci(m.cfg.dsv4_index_topk) }, .int32) }
    else
        .{ .fresh = null };
    var users: [2]dkern.attn.User = undefined;
    for (&users, [_][]const dsv41.FusedReads{ reads[0 .. rows / 2], reads[rows / 2 .. rows] }) |*u, own|
        u.* = .{ .win = .{ .buf = try sc.zeros(&.{ ci(cap), hd }, .bfloat16), .cap = cap, .width = m.cfg.head_dim }, .p0 = 0, .reads = own };
    const p = try dkern.attn.usersPartials(&sc, kern, m, try sc.zeros(&.{ R, heads, hd }, .bfloat16), &users, dsv41.attnScale(m), rows) orelse return;
    const at: [2 * verify_rows]usize = @splat(0);
    var runs: [1]A = undefined;
    try dsv41.evalAll(try mergeHeads(&sc, m, li, at[0..rows], &.{p}, &runs));
}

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
    /// Mix beside the link sum. Null leaves the mix in the stage,
    /// zero selects the wide grid and a positive count selects the small one.
    mix_cols: ?usize = null,
    attn_h: A = none,
    topks: [max_rows]A = @splat(none),
    cands: [max_rows]A = @splat(none),
    /// The candidate blocks of a run of rows picked together, at its first row; `cands` holds each row's own.
    run_cands: [max_rows]A = @splat(none),
    /// The picks of a request's rows from this one on, in one array; `topks` holds each row's own.
    lists: [max_rows]A = @splat(none),

    fn deinit(b: *Step) void {
        dsv41.hold(&b.attn_h, none);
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
    pub fn runCands(b: *const Step, sc: *Scope, k: usize, n: usize) !?A {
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
/// 1..`Kernels.stepSlots`, no state twice. After an error the states are not usable: some layers hold the token and some do not.
pub fn step(m: *Model, gpa: std.mem.Allocator, states: []const *State, ids: []const u32) !A {
    const N = states.len;
    if (N < 1 or N > m.batch.stepSlots() or ids.len != N) return error.Dsv41BatchWidth;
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
    // The drafter and prompts share the projection handles. Select a layout
    // only during the eager trunk launches and restore it even on error.
    const saved = trunk.enter(slots, N, m.chunk != null);
    defer trunk.leave(saved);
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
    round_gaps.mark(.hashed);
    var tables: [engram.MAX_LAYERS]*const engram.Table = undefined;
    for (m.engrams, tables[0..m.engrams.len]) |*e, *t| t.* = &e.table;
    const prefetch: ?*engram.Prefetch = if (m.engrams.len > 0 and late == null) try .start(gpa, tables[0..m.engrams.len], &.{.{ .at = 0, .len = N, .ids = eng_ids }}, cols, N) else null;
    defer if (prefetch) |pf| pf.finish();
    round_gaps.mark(.reading);
    // A prompt's chunk that waits runs inside this trunk. An ablation belongs to one pass, so rows under one leave it.
    const chunk: ?*ride_rounds.Chunk = if (m.chunk) |c| (if (c.state == .waits and begun == null and m.ablation.parts.len == 0 and slots >= ride_rounds.least_writers) c else null) else null;
    var flight: dsv41.EngramFlight = .{ .layers = m.engrams, .price = if (chunk == null and plain == null and row_steps.serves(slots)) &m.batch.price else null };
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
    // A round inside a prompt's chunk hands its layers over in two parts, each with its own launches.
    b.mix_cols = mixAtSum(&m.batch, slots, N, m.chunk != null, chunk != null);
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
    // Behind a prompt's chunk: the layers it left.
    var from = first;
    if (chunk) |c| {
        var ride: Ride = .{ .m = m, .gpa = gpa, .b = &b, .few = few, .ev = &ev, .behind = &behind };
        defer ride.close();
        var rider: ride_rounds.Rider = .{ .ctx = &ride, .rows = N, .front = &Ride.front, .back = &Ride.back };
        m.rider = &rider;
        defer m.rider = null;
        try c.go();
        from = rider.next;
        ride_rounds.note(N, from, m.n_layers);
    }
    for (from..m.n_layers) |li| {
        // The prefetch reader is already running. Layer zero can use its own
        // inputs before the packet for layer one becomes available.
        const overlap = li == 0 and prefetch != null and m.engrams[0].layer == 1 and mlx.streamIsGpu(m.s);
        if (!overlap) try sp.sendEngram(li);
        var sc = Scope.init(gpa, m.s);
        defer sc.deinit();
        try layer(&sc, m, &b, li, overlap);
        // As one request's step: the layers go to the GPU as they are built. The step's end takes what is left.
        if (dsv41.handsOver(m, few, li - first)) try handOver(gpa, &b, &ev, &behind, li + 1);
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
    round_gaps.mark(.built);
    for (states) |st| st.n += 1;
    if (targets > 0) try b.saveMain(&sc, main, m.cfg.sliding_window);
    return sc.out(result);
}

/// A wide greedy group's winners by the int8 head, for a load that takes the trunk's scores from the rounded head: no bound says that the columns it
/// scores again hold the best. Null where it does not serve them.
fn int8Winners(sc: *Scope, m: *Model, b: *const Step, mask: A) !?A {
    if (m.head_part.own != null) return null;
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

fn mixAtSum(k: *const Kernels, slots: usize, n: usize, hosted: bool, riding: bool) ?usize {
    if (riding or slots < 2 or !k.pair_mix or !k.wide_hc) return null;
    const cols = few_forms.mixCols(slots, n, true, hosted);
    if (cols != 0) return cols;
    // A hosted round can still take the usual wide path if it does not carry the chunk.
    return if (useWideHc(k, n) and round_forms.on(.mix_wait)) 0 else null;
}

fn canPrepare(m: *const Model, next: usize) bool {
    if (next >= m.n_layers) return false;
    // Engram changes the stream before its norm.
    for (m.engrams) |*e| if (e.layer == next) return false;
    return true;
}

fn sumAndMix(sc: *Scope, m: *const Model, local: A, x: A, hc: *const dsv41.Hc, cols: usize, out: *Split) !A {
    // Only the first sibling crosses to the CPU. The second can start the mix
    // behind its flag without reading the sum or waiting for it.
    const pair = try sc.beside(local, x);
    const sum = try dsv41.tpDecodeSum(sc, m, pair[0]);
    out.* = try few_forms.mix(sc, m, pair[1], hc, try dsv41.hcEps(sc, m), cols);
    return sum;
}

/// The layers from `behind` up to `end`, all built, go to the GPU.
fn handOver(gpa: std.mem.Allocator, b: *const Step, ev: *std.ArrayList(A), behind: *usize, end: usize) !void {
    const N = b.states.len;
    ev.clearRetainingCapacity();
    try ev.appendSlice(gpa, &.{ b.sp.xs[0], b.sp.pres[0] });
    for (b.states, b.topks[0..N], b.cands[0..N], 0..) |st, t, c, k| {
        for ([_]A{ t, c }) |x| if (x.ctx != null) try ev.append(gpa, x);
        if (k + 1 == N or b.states[k + 1] != st) for (st.layers[behind.*..end]) |*ls| try dsv41.appendLayerState(gpa, ev, ls);
    }
    behind.* = end;
    try dsv41.asyncEvalAll(ev.items);
}

/// The trunk's layers as a prompt's chunk runs them inside its own, a layer in two parts around the experts of both (prompt/ride_rounds.zig).
const Ride = struct {
    m: *Model,
    gpa: std.mem.Allocator,
    b: *Step,
    few: bool,
    ev: *std.ArrayList(A),
    behind: *usize,
    /// The layer between its two parts.
    sc: ?Scope = null,
    ffn: [7]A = undefined,

    fn close(r: *Ride) void {
        if (r.sc) |*sc| sc.deinit();
        r.sc = null;
    }

    fn front(ctx: *anyopaque, li: usize) anyerror![3]A {
        const r: *Ride = @ptrCast(@alignCast(ctx));
        std.debug.assert(r.sc == null);
        if (r.behind.* < li and !r.few) try handOver(r.gpa, r.b, r.ev, r.behind, li);
        try r.b.sp.sendEngram(li);
        r.sc = Scope.init(r.gpa, r.m.s);
        r.ffn = try toExperts(&r.sc.?, r.m, r.b, li, false);
        return r.ffn[4..7].*;
    }

    fn back(ctx: *anyopaque, li: usize, part: A, now: bool) anyerror!void {
        const r: *Ride = @ptrCast(@alignCast(ctx));
        defer r.close();
        try behindExperts(&r.sc.?, r.m, r.b, li, r.ffn[0..4], part, false);
        if (now and dsv41.handsOver(r.m, r.few, li)) try handOver(r.gpa, r.b, r.ev, r.behind, li + 1);
    }
};

/// Layer `li` over every request's row: `dsv41.block` with its two sums joined.
/// `overlap`: the wait for the next layer's Engram packet runs behind this layer's experts.
fn layer(sc: *Scope, m: *Model, b: *Step, li: usize, overlap: bool) !void {
    const ly = &m.layers[li];
    const sp = b.sp;
    const prepare = b.mix_cols != null and canPrepare(m, li + 1);
    const p = try toExperts(sc, m, b, li, prepare);
    const experts = (if (m.batch.moe_nax != null and sp.L > dsv41.tp_moe_cap) try expertRows(sc, m, ly, p[4..7], dkern.moe_nax.max_rows) else null) orelse
        try expertRows(sc, m, ly, p[4..7], dsv41.tp_moe_cap) orelse
        (if (sp.L > dkern.moe_fp4.max_rows) try expertRows(sc, m, ly, p[4..7], dkern.moe_fp4.max_rows) else null) orelse
        (try expertRows(sc, m, ly, p[4..7], 1)).?;
    // Both ranks: the layer's first sum, the gather, its second sum. Submitting the experts submits the first sum.
    if (overlap) {
        try dsv41.asyncEvalAll(&.{experts});
        round_gaps.mark(.experts);
        try sp.sendEngram(li);
    }
    try behindExperts(sc, m, b, li, p[0..4], experts, prepare);
}

/// Layer `li` up to its experts, as `ffnIn` leaves it: the FFN's stream and mix, then the experts' input, routes and weights.
/// `prepare`: the mix waits behind the experts' sum, for `behindExperts` with the same.
fn toExperts(sc: *Scope, m: *Model, b: *Step, li: usize, prepare: bool) ![7]A {
    const x = try engramIn(sc, m, b.sp, li);
    if (b.targets > 0) if (m.dspark.?.target(li)) |t| {
        dsv41.hold(&b.main[t], try dspark.mainRow(sc, m, x));
    };
    var sa: Split = undefined;
    const ao = try fusedAttention(sc, m, b, li, x, &sa) orelse try rowAttention(sc, m, b, li, x, &sa);
    const sum = if (b.attn_h.ctx != null)
        try sumAndMix(sc, m, ao, x, &m.layers[li].hc_attn, b.mix_cols.?, &sa)
    else
        try dsv41.tpDecodeSum(sc, m, ao);
    return ffnInputs(sc, m, li, x, try ablation.attn(sc, m, li, sum), &sa, b.slots, prepare);
}

/// The layer's end: the ranks' parts summed and folded into the stream, `ffn` as `toExperts` left its first four.
fn behindExperts(sc: *Scope, m: *const Model, b: *Step, li: usize, ffn: *const [4]A, experts: A, prepare: bool) !void {
    const sp = b.sp;
    if (prepare) {
        var sf: Split = undefined;
        const mixed = try sumAndMix(sc, m, experts, ffn[0], &m.layers[li].hc_ffn, b.mix_cols.?, &sf);
        const next = try dsv41.hcExpandNormLaunch(sc, m, ffn[0], mixed, &sf, sf.pre, m.layers[li + 1].attn_norm, try dsv41.hcEps(sc, m));
        dsv41.hold(&sp.xs[0], next.x1);
        dsv41.hold(&sp.pres[0], sf.pre);
        dsv41.hold(&b.attn_h, next.h);
    } else {
        const mixed = try dsv41.tpDecodeSum(sc, m, experts);
        dsv41.hold(&sp.xs[0], try dsv41.hcExpand(sc, ffn[0], mixed, &.{ .pre = ffn[1], .post = ffn[2], .comb = ffn[3] }));
        dsv41.hold(&sp.pres[0], ffn[1]);
        dsv41.hold(&b.attn_h, none);
    }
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
/// `row`, `comp`: the window row and the compressor's rows, where `abreast` has made them.
const Queries = struct { h: A, q: A, kv: A, qr: A, roped: bool = false, row: ?A = null, comp: ?A = null };

fn qRows(sc: *Scope, m: *const Model, b: *const Step, li: usize, x: A, sa: *Split) !?Queries {
    if (b.slots == 1) return null;
    var a: [4]A = undefined;
    if (b.attn_h.ctx != null) {
        a = .{ none, none, none, b.attn_h };
    } else try dsv41.runRegion(sc, m, li, .attn_in, &.{ x, b.sp.pres[0] }, &a);
    sa.* = .{ .pre = a[0], .post = a[1], .comb = a[2] };
    // Layer 0 starts before its positions are made.
    if (li > 0 and b.at.len >= dkern.wide_proj.least_query) {
        if (round_forms.on(.rope_in) and round_forms.on(.abreast)) if (try abreast(sc, m, li, a[3], try positions(sc, b.at, null))) |q| return q;
        const roped = if (round_forms.on(.rope_in)) try dsv41.roundRowsRoped(sc, m, li, a[3], try positions(sc, b.at, null)) else null;
        if (roped) |p| return .{ .h = a[3], .q = p.q, .kv = p.kv, .qr = p.qr, .roped = true };
    }
    var q: [3]A = undefined;
    if (try few_forms.queries(sc, m, li, a[3], b.slots)) |p| {
        q = .{ p.q, p.kv, p.qr };
    } else try dsv41.runRegion(sc, m, li, .q_rows, &.{a[3]}, &q);
    // Submit the first local projections while the CPU prepares the slots' positions.
    if (li == 0 and mlx.streamIsGpu(sc.s)) {
        try dsv41.asyncEvalAll(&q);
        round_gaps.mark(.first);
    }
    return .{ .h = a[3], .q = q[0], .kv = q[1], .qr = q[2] };
}

/// For tests: the layers whose launches stood side by side.
pub var abreast_ran: u32 = 0;

/// `dsv41.roundRowsRoped` with the launches that wait for the same rows side by side: the compressor's product beside the query's, the window row beside
/// the query's norm. A group's caches are more arrays than MLX walks breadth first, so by itself it puts each of them behind the other.
fn abreast(sc: *Scope, m: *const Model, li: usize, h: A, pos: A) !?Queries {
    const ly = &m.layers[li];
    var y = try dsv41.roundProduct(sc, m, li, h) orelse return null;
    var comp = try compressed(sc, m, ly, h) orelse none;
    try group_index.behind(sc, &.{ &comp, &y });
    var p = try dsv41.latentOf(sc, m, ly, y);
    var kv = try dsv41.kvRowOn(sc, m, m.batch.kv_row.?, ly, dsv41.ropeFor(m, li).fwd, p.kv, pos);
    try group_index.behind(sc, &.{ &kv, &p.qr });
    const q = try dsv41.headsRoped(sc, m, li, p.qr, pos) orelse return null;
    abreast_ran +%= 1;
    return .{ .h = h, .q = q, .kv = p.kv, .qr = p.qr, .roped = true, .row = kv, .comp = if (comp.ctx != null) comp else null };
}

/// The compressor's rows of a round's hidden rows `h`, null in a layer without one.
fn compressed(sc: *Scope, m: *const Model, ly: *const dsv41.Layer, h: A) !?A {
    const cw = if (ly.comp) |*c| c else return null;
    if (ly.ratio == 1) return try indexRows(sc, m, &cw.wkv, h);
    if (m.batch.wide_proj) |k| if (dim(h, 0) >= dkern.wide_proj.least_query and round_forms.on(.compress_once)) {
        if (try k.compressor(sc, cw.wkv.w, h)) |y| return y;
    };
    const x = try sc.astype(h, .float32);
    return if (dsv41.denseF32xServes(&cw.wkv, x)) try dsv41.denseF32xRows(sc, m, &cw.wkv, x) else try eachRow(sc, &cw.wkv, x);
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
    const heads = if (q.roped) q.q else try dsv41.ropeQatOn(sc, m, m.batch.rope.?, q.q, fwd, pos, 1, null, null);
    const kv = q.row orelse try dsv41.kvRowOn(sc, m, m.batch.kv_row.?, ly, fwd, q.kv, pos);
    const comp = q.comp orelse try compressed(sc, m, ly, q.h);
    var iw: ?A = null;
    var iq: ?A = null;
    if (ly.idx) |*idx| {
        iw = try indexRows(sc, m, &idx.weights_proj, q.h);
        const y = try indexRows(sc, m, &idx.wq_b, q.qr);
        const z = try sc.reshape(y, &.{ ci(at.len), ci(m.cfg.dsv4_index_n_heads), ci(m.cfg.dsv4_index_head_dim) });
        iq = try dsv41.ropeQatOn(sc, m, m.batch.rope.?, z, m.rope_yarn.fwd, pos, 1, .fp4_ue8m0, .float32);
    }
    const all: dsv41.FusedRows = .{ .q = heads, .kv = kv, .comp = comp, .iw = iw, .iq = iq, .qr = if (q.roped) q.qr else null };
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
            round_gaps.mark(.first);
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
    if (ready) |parts| return try wholeOutput(sc, m, li, b.at, parts, b.slots) orelse try attnOutRows(sc, m, li, try mergeHeads(sc, m, li, b.at, parts, &runs), b.slots);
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
    if (try few_forms.output(sc, m, li, heads, slots, rows)) |y| return y;
    var ao: [1]A = undefined;
    try dsv41.runRegion(sc, m, li, .attn_out, &.{heads}, &ao);
    return ao[0];
}

/// The rope launch with a position a row.
fn buildRope() !mlx.mlx_fast_metal_kernel {
    const rope = comptime dsv41.patched(dsv41.ROPE_TAIL_SOURCE, "float(row + off)", "float(off[row])");
    return dsv41.buildKernel("dsv41tp_rope_rows", &.{ "x", "periods", "off", "scal" }, &.{"out"}, rope, dsv41.FP8_HEADER);
}

/// `at`, or `at` behind the int32 scalar `base`.
pub fn positions(sc: *Scope, at: []const usize, base: ?A) !A {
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
    return if (parts.len == 2) alikeRows(parts) else null;
}

/// The rows of `parts` where one text can read them all: one split count, one shape behind the rows, f32.
fn alikeRows(parts: []const dkern.attn.Partials) ?usize {
    const shape = mlx.getShape(parts[0].acc);
    if (shape.len != 4 or shape[1] < 8 or shape[2] != parts[0].splits) return null;
    var n: usize = 0;
    for (parts) |p| {
        if (p.splits != parts[0].splits) return null;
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

/// `attnOutRows` of `mergeHeads`, the same words without the copies between the merge, `wo_a` and `wo_b`; null where today's launches run.
fn wholeOutput(sc: *Scope, m: *const Model, li: usize, at: []const usize, parts: []const dkern.attn.Partials, slots: usize) !?A {
    if (at.len < dkern.wide_proj.least or !round_forms.on(.one_merge)) return null;
    const k = m.batch.wide_proj orelse return null;
    if (parts.len == 0 or m.batch.whole_merge[@min(parts.len, whole_blocks) - 1] == null) return null;
    if (parts.len > whole_blocks and (slots <= round.usual_slots or !wholeRuns(parts))) return null;
    if (alikeRows(parts) != at.len) return null;
    const ly = &m.layers[li];
    const width = dkern.wide_proj.Kernel.bothServes(&ly.wo_a, &ly.wo_b, at.len) orelse return null;
    const heads = dim(parts[0].acc, 1);
    const groups = dim(ly.wo_a.w, 0);
    if (heads % groups != 0 or heads / groups * dim(parts[0].acc, 3) != width) return null;
    return try k.both(sc, &ly.wo_a, &ly.wo_b, try wholeHeads(sc, m, li, at, parts, groups));
}

/// Whether each launch of `wholeHeads` has the rows its positions need: MLX binds fewer than eight as constants, another text.
fn wholeRuns(parts: []const dkern.attn.Partials) bool {
    var i: usize = 0;
    while (cut(parts.len, whole_blocks, i)) |r| : (i += 1) {
        var rows: usize = 0;
        for (parts[r[0]..r[1]]) |p| rows += dim(p.acc, 0);
        if (rows < 8) return false;
    }
    return true;
}

/// Merges of more than one launch. Only tests read it.
pub var joined_merges: u32 = 0;

/// The merged heads of `parts`, inverse-roped, as half `[groups, rows, k]`. The blocks of a group past the usual width take several launches, whose
/// heads are joined for the one product behind them: a second product would read its weights again.
fn wholeHeads(sc: *Scope, m: *const Model, li: usize, at: []const usize, parts: []const dkern.attn.Partials, groups: usize) !A {
    if (parts.len <= whole_blocks) return wholeLaunch(sc, m, li, at, parts, groups);
    joined_merges +%= 1;
    var runs: [max_rows / whole_blocks + 1]A = undefined;
    var n: usize = 0;
    var lo: usize = 0;
    while (cut(parts.len, whole_blocks, n)) |r| : (n += 1) {
        const mine = parts[r[0]..r[1]];
        var hi = lo;
        for (mine) |p| hi += dim(p.acc, 0);
        runs[n] = try wholeLaunch(sc, m, li, at[lo..hi], mine, groups);
        lo = hi;
    }
    return sc.concat(runs[0..n], 1);
}

fn wholeLaunch(sc: *Scope, m: *const Model, li: usize, at: []const usize, parts: []const dkern.attn.Partials, groups: usize) !A {
    const heads = dim(parts[0].acc, 1);
    const d = dim(parts[0].acc, 3);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(groups), ci(at.len), ci(heads / groups * d) }, 3, .float16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(d), ci(heads), ci(at.len)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(d), 1, 1));
    for ([_]struct { [*:0]const u8, c_int }{ .{ "D", ci(d) }, .{ "S", parts[0].splits }, .{ "RD", @intCast(m.cfg.dsv4_rope_head_dim) }, .{ "GR", ci(groups) } }) |a|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, a[0], a[1]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OT", m.act));
    var ins: [3 * whole_blocks + 3]A = undefined;
    for (parts, 0..) |p, i| ins[3 * i ..][0..3].* = .{ p.acc, p.m, p.l };
    ins[3 * parts.len ..][0..3].* = .{ m.layers[li].sink, try positions(sc, at, null), dsv41.ropeFor(m, li).inv };
    const iv = mlx.mlx_vector_array_new_data(&ins, 3 * parts.len + 3);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, m.batch.whole_merge[parts.len - 1].?, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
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

test "dsv41_tp ride merge: only the ordinary round can carry the next mix, even if a chunk leaves layers behind" {
    const saved = round_forms.current();
    defer round_forms.use(saved);
    round_forms.use(round_forms.all);
    const k: Kernels = .{ .wide_hc = true, .pair_mix = true };
    for ([_]usize{ 16, 5 }, [_]usize{ 48, 20 }) |writers, rows| {
        const small = round_forms.enter(writers);
        defer round_forms.leave(small);
        try std.testing.expectEqual(null, mixAtSum(&k, writers, rows, true, true));
        try std.testing.expectEqual(0, mixAtSum(&k, writers, rows, true, false).?);
        try std.testing.expectEqual(@as(usize, if (rows == 20) 3 else 0), mixAtSum(&k, writers, rows, false, false).?);
    }
}

test "dsv41_tp mix_wait: only eligible groups, skip Engram and the end, small grids independent of the wide setting" {
    const t = std.testing;
    defer round_forms.use(round_forms.all);
    var m: Model = undefined;
    m.n_layers = 40;
    var e: [2]dsv41.EngramLayer = undefined;
    e[0].layer = 1;
    e[1].layer = 14;
    m.engrams = &e;
    for (1..41) |next| try t.expectEqual(next != 1 and next != 14 and next < 40, canPrepare(&m, next));
    for ([_]bool{ false, true }) |on| {
        round_forms.set(if (on) &.{.mix_wait} else &.{});
        try t.expectEqual(null, mixAtSum(&.{ .wide_hc = true }, 28, 96, false, false));
        for ([_]bool{ false, true }) |wide| {
            const k: Kernels = .{ .wide_hc = wide, .pair_mix = true };
            for (1..max_rows + 2) |n| {
                const saved = trunk.enter(2, n, false);
                defer trunk.leave(saved);
                try t.expectEqual(null, mixAtSum(&k, 1, n, false, false));
                const old = on and wide and n > dsv41.region_rows and n <= max_rows;
                try t.expectEqual(old, mixAtSum(&k, 2, n, true, false) != null);
                try t.expectEqual(null, mixAtSum(&k, 2, n, true, true));
                const small = wide and n >= 5 and n <= 26;
                const cols = mixAtSum(&k, 2, n, false, false);
                try t.expectEqual(old or small, cols != null);
                try t.expectEqual(small, (cols orelse 0) != 0);
            }
        }
    }
}

pub fn checkMixWait(b: anytype) !void {
    const same = @import("../lone_test.zig").expectSame;
    const m = &b.m;
    const d = 5120;
    m.cfg.hidden_size = d;
    try std.testing.expect(dsv41.hcFused() and m.hc_tg == 1024);
    var pool = b.scope();
    defer pool.deinit();
    const stream = try b.bf(&pool, &.{ max_rows, 4, d });
    const expert = try b.bf(&pool, &.{ max_rows, d });
    const attn = try b.bf(&pool, &.{ max_rows, d });
    const wa = try b.bf(&pool, &.{d});
    const wf = try b.bf(&pool, &.{d});
    var mixes: [2]dsv41.Hc = undefined;
    for (&mixes) |*hc| hc.* = .{
        .fn_w = try b.f32s(&pool, &.{ 24, 4 * d }),
        .scale = try b.f32s(&pool, &.{24}),
        .base = try b.f32s(&pool, &.{24}),
    };
    // Exercise both the wide reference and every grid used by small groups.
    for (5..max_rows + 1) |n| for ([_]bool{ false, true }) |small| {
        const outer = if (small) trunk.enter(2, n, false) else trunk.enter(0, 0, false);
        defer trunk.leave(outer);
        const cols = if (small) few_forms.mixCols(2, n, true, false) else 0;
        if (small and cols == 0 or !small and n <= dsv41.region_rows) continue;
        var sc = b.scope();
        defer sc.deinit();
        const x = try sc.slice(stream, 0, 0, n);
        const ex = try sc.slice(expert, 0, 0, n);
        const ao = try sc.slice(attn, 0, 0, n);
        const eps = try dsv41.hcEps(&sc, m);
        const sf = try dsv41.hcMixSplitWide(&sc, m, x, &mixes[0], eps);
        if (!small and n >= 36 and n <= 53) {
            const saved = trunk.enter(8, n, false);
            defer trunk.leave(saved);
            // Where a round takes the mixes by simdgroup, both ways give one set of words.
            const own = try dsv41.hcMixSplitWide(&sc, m, x, &mixes[0], eps);
            try same(&.{ sf.pre, sf.post, sf.comb }, &.{ own.pre, own.post, own.comb });
            const by_g = try few_forms.mix(&sc, m, x, &mixes[0], eps, 0);
            try same(&.{ sf.pre, sf.post, sf.comb }, &.{ by_g.pre, by_g.post, by_g.comb });
        }
        const y = try dsv41.tpDecodeSum(&sc, m, ex);
        const xs = try dsv41.hcExpand(&sc, x, y, &sf);
        const pa = try dsv41.hcPreNormWide(&sc, m, xs, sf.pre, &mixes[1], wa);
        const a = try dsv41.tpDecodeSum(&sc, m, ao);
        const ff = try dsv41.hcExpandNormLaunch(&sc, m, xs, a, &pa.sp, pa.sp.pre, wf, eps);
        var after_x: Split = undefined;
        const got_y = try sumAndMix(&sc, m, ex, x, &mixes[0], cols, &after_x);
        const got = try dsv41.hcExpandNormLaunch(&sc, m, x, got_y, &after_x, after_x.pre, wa, eps);
        try dsv41.asyncEvalAll(&.{ got.x1, after_x.pre });
        var after_a: Split = undefined;
        const got_a = try sumAndMix(&sc, m, ao, got.x1, &mixes[1], cols, &after_a);
        const got_ff = try dsv41.hcExpandNormLaunch(&sc, m, got.x1, got_a, &after_a, after_a.pre, wf, eps);
        try same(&.{ y, sf.pre, sf.post, sf.comb, xs, pa.h, a, pa.sp.pre, pa.sp.post, pa.sp.comb, ff.x1, ff.h }, &.{
            got_y, after_x.pre, after_x.post, after_x.comb, got.x1, got.h, got_a, after_a.pre, after_a.post, after_a.comb, got_ff.x1, got_ff.h,
        });
    };
}

/// Keep the lone step's fused launch. From two rows use the compiled region, whose gate sums each row on its own.
/// A wide group's routes over the normed rows `h`, voted on where it has a rule.
fn wideRoutes(sc: *Scope, m: *const Model, ly: *const dsv41.Layer, h: A, rule: ?expert_vote.Rule, draft: bool) !dsv41.Routes {
    const logits = try dsv41.gateRows(sc, m, ly, h);
    const own = try dsv41.routeFrom(sc, m, ly, logits);
    const r = rule orelse return own;
    // A later proposal must never vote on the target law of an earlier one.
    if (!draft and m.batch.proposals != null) return own;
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
    return dkern.moe_nax.fused(sc, m, m.dec.moe_fp4, nax, ly, h, r.idx, r.wts, &m.tp_units[N - 1], true);
}

pub fn ffnIn(sc: *Scope, m: *const Model, li: usize, x: A, ao: A, sa: *const Split, slots: usize) ![7]A {
    return ffnInputs(sc, m, li, x, ao, sa, slots, false);
}

fn ffnInputs(sc: *Scope, m: *const Model, li: usize, x: A, ao: A, sa: *const Split, slots: usize, defer_mix: bool) ![7]A {
    const N = dim(x, 0);
    var out: [7]A = undefined;
    if (N == 1) {
        try dsv41.ffnPre(sc, m, li, x, ao, sa, &out);
        return out;
    }
    if (narrow.router(N, slots) and mlx.streamIsGpu(sc.s) and try dsv41.ffnPreOne(sc, m, &m.layers[li], x, ao, sa, &out)) return out;
    // A deferred split must also bypass the compiled FFN region at 16 rows or fewer.
    if ((defer_mix or N > dsv41.region_rows) and mlx.streamIsGpu(sc.s)) {
        // A wide stage otherwise rebuilds each expanded row for every mix.
        // On the aligned Flash shape the wide mix visits each lane in the same order.
        const ly = &m.layers[li];
        const pf: dsv41.Staged = if (defer_mix) blk: {
            const f = try dsv41.hcExpandNormLaunch(sc, m, x, ao, sa, sa.pre, ly.ffn_norm, try dsv41.hcEps(sc, m));
            break :blk .{ .x1 = f.x1, .sp = .{ .pre = none, .post = none, .comb = none }, .h = f.h };
        } else if (useWideHc(&m.batch, N))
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
    // The probe supplies a compiled region and row IDs, without projection weights.
    narrow.set(false);
    defer narrow.set(true);
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    var m: Model = undefined;
    m.batch = .{};
    var regions = [_]@TypeOf(m.regions[0]){.{ .m = &m, .li = 0 }};
    m.regions = &regions;
    m.dec.wo_a_few = null;
    m.chunk = null;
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
        // Even eligible groups must reach the region once when the handles are missing.
        for ([_]usize{ 1, 2, n }, 1..) |slots, count| {
            const y = try attnOutRows(&sc, &m, 0, &.{ first, rest }, slots);
            try t.expectEqual(count, calls);
            try dsv41.evalAll(&.{y});
            try t.expectEqual(n, dim(y, 0));
            try t.expectEqualSlices(i32, ids[0..n], mlx.mlx_array_data_int32(y).?[0..n]);
        }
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

const PickRig = RigOf(&.{ 6, 3 });

/// Requests of `rows` rows at two index layers, the first makes candidate blocks and the second reads them, or the second makes them: together
/// against a row at a time, and all requests together (`group_index`) against the step's own loop.
fn RigOf(comptime counts: []const usize) type {
    return struct {
        const Rig = @This();
        const kb = 2048;
        /// The index of a pack: the release's.
        const Index = struct { heads: c_int = 32, width: c_int = 128, topk: u32 = 512, kb: u32 = kb, bs: u32 = 8, source: i32 = 0, seed: u64 = 0 };
        const rows = counts[0..counts.len].*;
        const all = blk: {
            var n: usize = 0;
            for (rows) |x| n += x;
            break :blk n;
        };
        const Slip = enum { none, neighbour_keys, short_last_row, other_key_count };

        sc: Scope,
        m: Model = undefined,
        layers: [2]dsv41.Layer = undefined,
        caches: [rows.len][2]dsv41.LState = undefined,
        states: [rows.len]State = undefined,
        at: [all]usize = undefined,
        iw: A = undefined,
        iq: A = undefined,

        fn noise(r: *Rig, shape: []const c_int, seed: u64) !A {
            var key = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_random_key(&key, seed));
            _ = try r.sc.keep(key);
            var o = mlx.mlx_array_new();
            return r.sc.res(mlx.mlx_random_uniform(&o, try r.sc.f(-1), try r.sc.f(1), shape.ptr, shape.len, .float32, key, r.sc.s), &o);
        }

        fn open(r: *Rig, s: mlx.mlx_stream, ix: Index, ratio: usize, from: [rows.len]usize) !void {
            r.* = .{ .sc = .init(std.testing.allocator, s) };
            errdefer r.sc.deinit();
            r.m.s = s;
            r.m.tp = .{ .rank = 0, .size = 1 };
            r.m.n_layers = 2;
            r.m.cfg = .{ .dsv4_index_n_heads = @intCast(ix.heads), .dsv4_index_head_dim = @intCast(ix.width), .dsv4_index_topk = ix.topk, .dsv41_kv_sources = 1, .dsv41_index_sources = 3, .dsv41_candidate_source = ix.source, .dsv41_candidate_topk_blocks = ix.kb, .dsv41_candidate_block_size = ix.bs };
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
                const loud = try r.sc.mul(try r.noise(&.{ ci(keys), ix.width }, 100 * ix.seed + 10 + u), try r.sc.where(try r.sc.op2(mlx.mlx_less, try r.sc.reshape(try r.sc.arange(0, keys), &.{ -1, 1 }), try r.sc.i(ci(keys - @min(keys, 8)))), try r.sc.f(1), try r.sc.f(8)));
                ls[0].idx_k = .{ .width = @intCast(ix.width), .dtype = .bfloat16 };
                ls[0].comp = .{ .width = 4, .dtype = .bfloat16 };
                try ls[0].idx_k.?.append(loud, s);
                try ls[0].comp.?.append(try r.noise(&.{ ci(keys), 4 }, 20 + u), s);
                st.* = .{ .gpa = std.testing.allocator, .layers = ls, .verify = .{ .n0 = p0, .rows = n, .pend = &.{} } };
                for (0..n) |i| r.at[k + i] = p0 + i;
                k += n;
            }
            r.iq = try r.noise(&.{ all, ix.heads, ix.width }, 3);
            r.iw = try r.sc.astype(try r.sc.op1(mlx.mlx_abs, try r.noise(&.{ all, ix.heads }, 4)), .bfloat16);
        }

        fn close(r: *Rig) void {
            for (&r.caches) |*ls| for ([_]*dsv41.Rows{ &ls[0].idx_k.?, &ls[0].comp.? }) |x| {
                x.deinit();
            };
            r.sc.deinit();
        }

        fn userOf(k: usize) usize {
            var end: usize = 0;
            for (rows, 0..) |n, u| {
                end += n;
                if (k < end) return u;
            }
            unreachable;
        }

        fn state(r: *Rig, k: usize) *State {
            return &r.states[userOf(k)];
        }

        /// Plants `slip` for the request of row `k`, or takes it `back`.
        fn plant(r: *Rig, slip: Slip, k: usize, back: bool) void {
            const u = userOf(k);
            switch (slip) {
                .none => {},
                .neighbour_keys => std.mem.swap(?dsv41.Rows, &r.caches[u][0].idx_k, &r.caches[(u + 1) % rows.len][0].idx_k),
                .short_last_row => r.at[k] = if (back) r.at[k] + 1 else r.at[k] - 1,
                .other_key_count => r.at[k] = if (back) r.at[k] - 1 else r.at[k] + 1,
            }
        }

        /// What the step's own loop gives the rows from `k` on: how many went together, 0 where the row goes alone.
        fn own(r: *Rig, b: *Step, li: usize, k: usize, slip: Slip, out: []dsv41.FusedReads) !usize {
            const n = blk: {
                r.plant(slip, k, false);
                defer r.plant(slip, k, true);
                break :blk try b.pickRun(&r.sc, &r.m, li, k, r.iw, r.iq, out);
            };
            if (n > 0) return n;
            var sh = b.shared(k);
            const rw = try r.lone(k);
            out[0] = try dsv41.fusedPicks(&r.sc, &r.m, r.state(k), li, &rw, r.at[k], 1, &sh, true);
            b.keep(k, &sh);
            return 0;
        }

        fn step(r: *Rig, states: *[all]*State) Step {
            for (states, 0..) |*st, k| st.* = r.state(k);
            return .{ .slots = rows.len, .states = states, .at = &r.at, .sp = undefined };
        }

        fn equals(r: *Rig, a: A, b: A) !bool {
            return if (a.ctx == null or b.ctx == null) a.ctx == b.ctx else sameBytes(a, b, &r.sc);
        }

        /// Whether `group_index` leaves the picks, blocks and lists of the step's own loop at both layers. Null: it does not take a layer.
        /// `pair`: on both ranks of one, which share the users.
        fn byKind(r: *Rig, slip: Slip, pair: bool) !?bool {
            var states: [3][all]*State = undefined;
            var today = r.step(&states[0]);
            defer today.deinit();
            var both: [2]Step = .{ r.step(&states[1]), r.step(&states[2]) };
            defer for (&both) |*b| b.deinit();
            const kinds = both[0..if (pair) 2 else 1];
            defer r.m.tp = .{ .rank = 0, .size = 1 };
            var rows_of: dsv41.FusedRows = .{ .q = none, .kv = none, .comp = null, .iw = r.iw, .iq = r.iq };
            var equal = true;
            for (0..2) |li| {
                {
                    r.plant(slip, 0, false);
                    defer r.plant(slip, 0, true);
                    // A rank learns what the other sends when the layer is made for the second time.
                    for (0..if (pair) 2 else 1) |turn| for (kinds, 0..) |*kind, rank| {
                        r.m.tp = .{ .rank = @intCast(rank), .size = @intCast(kinds.len) };
                        TwoRanks.begin(rank, turn == 1);
                        // The blocks this layer has left would be read as an earlier layer's.
                        if (li == r.m.cfg.dsv41_candidate_source) for (kind.cands[0..all], kind.run_cands[0..all]) |*c, *whole| {
                            dsv41.hold(c, none);
                            dsv41.hold(whole, none);
                        };
                        if (!try group_index.picksOf(&r.sc, &r.m, kind, li, &rows_of)) return null;
                    };
                }
                var out: [all]dsv41.FusedReads = undefined;
                var k: usize = 0;
                while (k < all) {
                    const n = @max(try r.own(&today, li, k, .none, out[k..]), 1);
                    for (kinds) |*kind| {
                        for (k..k + n) |i| {
                            equal = try r.equals(today.topks[i], kind.topks[i]) and equal;
                            equal = try r.equals(today.cands[i], kind.cands[i]) and equal;
                        }
                        const list = kind.lists[k];
                        equal = equal and (list.ctx == null) == (today.topks[k].ctx == null) and (list.ctx == null or dim(list, 0) == n);
                        if (list.ctx != null and dim(list, 0) == n) for (k..k + n, 0..) |i, at| {
                            equal = try r.equals(today.topks[i], try r.sc.slice(list, 0, at, at + 1)) and equal;
                        };
                    }
                    k += n;
                }
            }
            return equal;
        }

        /// Whether every row's picks, blocks and key count at both layers are what it gets alone. `slip`: a mistake planted in
        /// the first layer's shared launch.
        fn same(r: *Rig, slip: Slip, runs: *std.ArrayList(usize)) !bool {
            const sc = &r.sc;
            var states: [all]*State = undefined;
            var b = r.step(&states);
            defer b.deinit();
            var alone: [all]dsv41.Shared = @splat(.{});
            var equal = true;
            for (0..2) |li| {
                var k: usize = 0;
                while (k < all) {
                    var out: [all]dsv41.FusedReads = undefined;
                    const n = try r.own(&b, li, k, if (li == 0) slip else .none, out[k..]);
                    if (slip == .none) try runs.append(std.testing.allocator, n);
                    for (k..k + @max(n, 1)) |i| {
                        const rw = try r.lone(i);
                        const want = try dsv41.fusedPicks(sc, &r.m, r.state(i), li, &rw, r.at[i], 1, &alone[i], true);
                        for ([_][2]A{ .{ want.topk, out[i].topk }, .{ want.topk, b.topks[i] }, .{ alone[i].cand, b.cands[i] } }) |pair| {
                            equal = try r.equals(pair[0], pair[1]) and equal;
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

        fn lone(r: *Rig, k: usize) !dsv41.FusedRows {
            return .{ .q = none, .kv = none, .comp = null, .iw = try row(&r.sc, r.iw, k), .iq = try row(&r.sc, r.iq, k) };
        }

        fn check(r: *Rig, want: []const usize, slips: []const Slip) !void {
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
}

/// Index launches on a machine without Metal (`dkern.stand_in`): the words of each go by its text, its shape and every input, as a kernel's do.
const FakeLaunch = struct {
    const Kind = enum { scores, gathered, direct, whole, chunk, merge };
    /// The launches so far, by their texts, shapes and order.
    var order: u64 = 0;
    var seen: std.EnumSet(Kind) = .empty;

    fn make(ins: []const A, text: []const u8, shape: []const c_int, dtype: mlx.mlx_dtype, s: mlx.mlx_stream) anyerror!A {
        const has = struct {
            fn f(t: []const u8, part: []const u8) bool {
                return std.mem.indexOf(u8, t, part) != null;
            }
        }.f;
        seen.insert(if (std.mem.eql(u8, text, "scores")) (if (ins.len == 6) .gathered else .scores) else if (shape.len == 3) .chunk else if (has(text, "GATHER")) .direct else if (has(text, "BPT")) .whole else .merge);
        var h: std.hash.Wyhash = .init(0);
        h.update(text);
        h.update(std.mem.sliceAsBytes(shape));
        for (ins) |x| h.update(std.mem.sliceAsBytes(mlx.getShape(x)));
        order = std.hash.Wyhash.hash(order, std.mem.asBytes(&h.final()));
        for (ins) |x| {
            var flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(flat);
            try mlx.check(mlx.mlx_contiguous(&flat, x, false, s));
            try mlx.check(mlx.mlx_array_eval(flat));
            const bytes = mlx.mlx_array_data_uint8(flat).?[0 .. mlx.mlx_array_size(flat) * mlx.mlx_array_itemsize(flat)];
            // A long table is looked at in 64 places and at its end.
            var at: usize = 0;
            while (at < bytes.len) : (at += @max(bytes.len / 64, 1024)) h.update(bytes[at..@min(at + 1024, bytes.len)]);
            h.update(bytes[bytes.len -| 4096..]);
        }
        var n: usize = 1;
        for (shape) |d| n *= @intCast(d);
        const out = try std.testing.allocator.alloc(u32, n);
        defer std.testing.allocator.free(out);
        var rnd: std.Random.DefaultPrng = .init(h.final());
        rnd.random().bytes(std.mem.sliceAsBytes(out));
        return mlx.mlx_array_new_data(out.ptr, shape.ptr, @intCast(shape.len), dtype);
    }
};

/// The link of a pair whose ranks are built one after the other in this process.
const TwoRanks = struct {
    var rank: usize = 0;
    /// Both parts are known.
    var known = false;
    var asked: usize = 0;
    var sent: [2]A = @splat(none);
    /// For a planted fault: the parts arrive in the other order.
    var crossed = false;

    fn begin(who: usize, second: bool) void {
        rank = who;
        known = second;
        asked = 0;
    }

    fn gather(x: A) anyerror!A {
        asked += 1;
        // A layer has one.
        if (asked != 1 or mlx.mlx_array_dtype(x) != .int32 or mlx.getShape(x).len != 1) return error.UnlikeRanks;
        if (!known) dsv41.hold(&sent[rank], x);
        const parts = if (known) sent else [2]A{ x, x };
        if (dim(parts[0], 0) != dim(parts[1], 0)) return error.UnlikeRanks;
        const v = mlx.mlx_vector_array_new_data(&.{ parts[@intFromBool(crossed)], parts[@intFromBool(!crossed)] }, 2);
        defer _ = mlx.mlx_vector_array_free(v);
        const s = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(s);
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_concatenate_axis(&o, v, 0, s));
        return o;
    }

    fn close() void {
        for (&sent) |*x| dsv41.hold(x, none);
    }
};

/// Requests of any lengths at once: one long among short, some on both sides of a length where the route changes, all long, and drawn ones.
/// Each gets the picks, blocks and lists of the step's own loop, with the long ones' setting in every layer, without it where no request is long.
fn anyLengths(s: mlx.mlx_stream, kernels: ?struct { scorer: dkern.idx_score.Kernels, topk: dkern.topk.Kernels }) !void {
    const t = std.testing;
    const Rig = RigOf(&.{ 6, 3, 1, 8, 2, 5 });
    const e = Rig.kb * 8;
    const fixed = [_][6]usize{
        .{ 1700, 20000, 3000, 0, 12000, 5000 },
        .{ e - 5, e - 1, e, e + 1, e - 9, e - 3 },
        .{ 2 * e - 5, 2 * e - 1, 2 * e, 2 * e + 1, 2 * e - 9, 3000 },
        .{ 20000, 33000, 40000, 17000, 2 * e + 9000, 64000 },
        .{ 9000, 12000, 510, 7000, 100, 16000 },
        // Longer than the agents' chats: the source cuts its rows, too.
        .{ 9000, 140000, 510, 7000, 270000, 16000 },
    };
    defer group_index.setLong(true);
    defer group_index.setShared(true);
    defer group_index.least_spared = group_index.least_spared_default;
    defer group_index.most_scores = group_index.most_scores_default;
    const hooks = dsv41.clusterHooks().*;
    dsv41.clusterHooks().tp_gather = TwoRanks.gather;
    defer dsv41.clusterHooks().* = hooks;
    defer TwoRanks.close();
    // Of the layers with users dealt out: the scores of all, and of the rank with more.
    var dealt: [2]u64 = @splat(0);
    var all_dealt = true;
    var rnd: std.Random.DefaultPrng = .init(20261229);
    var declined: usize = 0;
    const drawn = 8;
    for (0..4 * fixed.len + drawn) |i| {
        const ratio = 1 + i % 2;
        var from: [6]usize = undefined;
        if (i < 4 * fixed.len) from = fixed[i / 4] else for (&from) |*p| {
            const near = rnd.random().uintLessThan(usize, 20);
            p.* = switch (rnd.random().uintLessThan(u8, 3)) {
                0 => ratio * e + near - 10,
                1 => ratio * 2 * e + near - 10,
                else => 10 + rnd.random().uintLessThan(usize, 80000),
            };
        }
        // The planted neighbour has the keys the first one's launch wants.
        if (from[0] + 4 > from[1]) from[0] = from[1] - 4;
        errdefer std.debug.print("requests at {any}, ratio {d}, blocks made in layer {d}\n", .{ from, ratio, i / 2 % 2 });
        // Every third time the requests take turns.
        group_index.most_scores = if (i % 3 == 0) 1 << 20 else group_index.most_scores_default;
        var order: [2]u64 = undefined;
        // Two ranks that hold other numbers make the same launches in the same order.
        for (&order, 0..) |*o, rank| {
            var r: Rig = undefined;
            try r.open(s, .{ .source = @intCast(i / 2 % 2), .seed = rank }, ratio, from);
            defer r.close();
            if (kernels) |k| {
                r.m.dec.idx_score = k.scorer;
                r.m.dec.topk = k.topk;
            } else {
                r.m.dec.topk.tg = 1024;
                r.m.dec.topk.absent = try r.sc.ints(&.{0}, &.{1});
            }
            FakeLaunch.order = 0;
            group_index.setLong(true);
            try t.expectEqual(true, try r.byKind(.none, false));
            o.* = FakeLaunch.order;
            if (rank > 0) break;
            var long = false;
            for (from, Rig.rows) |p, n| long = long or (p + n) / ratio > e;
            try t.expectEqual(@as(u32, if (long) 2 else 0), group_index.long_ran);
            for ([_]Rig.Slip{ .neighbour_keys, .short_last_row, .other_key_count }) |slip| {
                errdefer std.debug.print("planted {t} went unseen\n", .{slip});
                try t.expectEqual(false, try r.byKind(slip, false));
            }
            {
                // On a pair each rank scores its own users, and both have all picks.
                group_index.setShared(true);
                defer group_index.setShared(true);
                group_index.least_spared = 1;
                group_index.shared_ran = 0;
                group_index.shared_all = 0;
                group_index.shared_most = 0;
                try t.expectEqual(true, try r.byKind(.none, true));
                // Two layers, two ranks, two turns.
                all_dealt = all_dealt and group_index.shared_ran == 8;
                dealt[0] += group_index.shared_all;
                dealt[1] += group_index.shared_most;
                for ([_]Rig.Slip{ .neighbour_keys, .short_last_row, .other_key_count }) |slip| {
                    errdefer std.debug.print("planted {t} went unseen on a pair\n", .{slip});
                    // Keys that do not fit the rows make a part of another length than both ranks count on: refused by name, not sent.
                    try t.expectEqual(false, r.byKind(slip, true) catch |err| switch (err) {
                        error.Dsv41TpGroupIndex => false,
                        else => return err,
                    });
                }
                TwoRanks.crossed = true;
                defer TwoRanks.crossed = false;
                try t.expectEqual(false, try r.byKind(.none, true));
                // Too little to spare: both score all, and nothing crosses.
                group_index.least_spared = std.math.maxInt(usize);
                group_index.shared_ran = 0;
                try t.expectEqual(true, try r.byKind(.none, true));
                try t.expectEqual(0, group_index.shared_ran);
            }
            group_index.setLong(false);
            try t.expectEqual(if (long) null else true, try r.byKind(.none, false));
            declined += @intFromBool(long);
            if (kernels != null) {
                order[1] = o.*;
                break;
            }
        }
        try t.expectEqual(order[0], order[1]);
    }
    try t.expect(declined > 10 and declined < 4 * fixed.len + drawn);
    errdefer std.debug.print("the rank with more has {d} of {d} thousand scores\n", .{ dealt[1], dealt[0] });
    try t.expect(all_dealt and dealt[1] * 2 >= dealt[0] and dealt[1] * 10 < dealt[0] * 7);
}

test "dsv41_tp picks together: requests of any lengths go through the same launches by kind as one by one" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    dkern.stand_in = &FakeLaunch.make;
    defer dkern.stand_in = null;
    FakeLaunch.seen = .empty;
    try anyLengths(s, null);
    try std.testing.expect(FakeLaunch.seen.eql(.full));
}

test "dsv41_tp group index: requests of any lengths get the picks and blocks they get one by one" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !kit.mlx_device.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const scorer = try dkern.idx_score.build();
    defer @constCast(&scorer).deinit();
    var topk = try dkern.topk.Kernels.build();
    defer topk.deinit();
    try dkern.topk.probe(std.testing.allocator, &topk, s);
    try anyLengths(s, .{ .scorer = scorer, .topk = topk });
}

/// A pair deals out these chats at both layers: both ranks have the picks and blocks of the step's own loop, and see parts that cross.
/// `alone`: rank 1 has no run of its own, its part only fills up.
fn dealsOut(comptime counts: []const usize, from: [counts.len]usize, alone: bool) !void {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    for (0..4) |i| {
        const ratio = 1 + i % 2;
        errdefer std.debug.print("requests at {any}, ratio {d}, blocks made in layer {d}\n", .{ from, ratio, i / 2 });
        var r: RigOf(counts) = undefined;
        try r.open(s, .{ .source = @intCast(i / 2) }, ratio, from);
        defer r.close();
        r.m.dec.topk.tg = 1024;
        r.m.dec.topk.absent = try r.sc.ints(&.{0}, &.{1});
        group_index.shared_ran = 0;
        try t.expectEqual(true, try r.byKind(.none, true));
        // Two layers, two ranks, two turns.
        try t.expectEqual(8, group_index.shared_ran);
        try mlx.check(mlx.mlx_array_eval(TwoRanks.sent[1]));
        const words = mlx.mlx_array_data_int32(TwoRanks.sent[1]).?[0..mlx.mlx_array_size(TwoRanks.sent[1])];
        try t.expectEqual(alone, std.mem.allEqual(i32, words, 0));
        TwoRanks.crossed = true;
        defer TwoRanks.crossed = false;
        try t.expectEqual(false, try r.byKind(.none, true));
    }
}

/// The settings and the link under which a test deals chats out, on a machine without Metal.
const Dealing = struct {
    hooks: @TypeOf(dsv41.clusterHooks().*),

    fn begin(least_spared: usize) Dealing {
        const d: Dealing = .{ .hooks = dsv41.clusterHooks().* };
        dsv41.clusterHooks().tp_gather = TwoRanks.gather;
        dkern.stand_in = &FakeLaunch.make;
        group_index.setLong(true);
        group_index.setShared(true);
        group_index.least_spared = least_spared;
        return d;
    }

    fn end(d: *const Dealing) void {
        dsv41.clusterHooks().* = d.hooks;
        dkern.stand_in = null;
        group_index.setLong(false);
        group_index.setShared(false);
        group_index.least_spared = group_index.least_spared_default;
        group_index.most_scores = group_index.most_scores_default;
        TwoRanks.close();
    }
};

test "dsv41_tp picks together: a pair deals out one, two and three chats, and a step's most rows" {
    const d = Dealing.begin(0);
    defer d.end();
    // One run: the second rank has none.
    try dealsOut(&.{6}, .{20000}, true);
    try dealsOut(&.{1}, .{40000}, true);
    // One chat of two runs, one for each rank.
    try dealsOut(&.{8}, .{20000}, false);
    try dealsOut(&.{ 2, 1 }, .{ 9000, 40000 }, false);
    try dealsOut(&.{ 8, 2, 5 }, .{ 40000, 3000, 20000 }, false);
    // More rows of one chat than any round has: twelve runs, on both ranks.
    try dealsOut(&.{ 70, 3 }, .{ 20000, 9000 }, false);
    // 32 chats of 12 rows, some without a key or with fewer than are picked, some long. Then each rank's part takes turns, too.
    var from: [32]usize = undefined;
    for (&from, 0..) |*p, u| p.* = if (u < 4) 200 * u else 1300 * u;
    for ([_]usize{ group_index.most_scores_default, 1 << 20 }) |most| {
        group_index.most_scores = most;
        try dealsOut(&@as([32]usize, @splat(12)), from, false);
    }
}

test "dsv41_tp picks together: a pair deals out only what spares each rank enough" {
    const d = Dealing.begin(group_index.least_spared_default);
    defer d.end();
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    // A chat's eight rows are runs of six and two. One long chat gives a rank 780,000 scores and leaves the other 260,000 and the short chat's.
    for ([_]struct { [2]usize, u32 }{ .{ .{ 130000, 3000 }, 0 }, .{ .{ 130000, 130000 }, 8 } }) |c| {
        var r: RigOf(&.{ 8, 8 }) = undefined;
        // Blocks made in the second layer: no run has some before, so both layers score every key.
        try r.open(s, .{ .source = 1 }, 1, c[0]);
        defer r.close();
        r.m.dec.topk.tg = 1024;
        r.m.dec.topk.absent = try r.sc.ints(&.{0}, &.{1});
        group_index.shared_ran = 0;
        try std.testing.expectEqual(true, try r.byKind(.none, true));
        // Two layers, two ranks, two turns.
        try std.testing.expectEqual(c[1], group_index.shared_ran);
    }
}

test "dsv41_tp picks together: a rank without a run of its own sends behind the layer's queries, too" {
    const d = Dealing.begin(0);
    defer d.end();
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const Rig = RigOf(&.{6});
    var r: Rig = undefined;
    try r.open(s, .{}, 1, .{20000});
    defer r.close();
    r.m.dec.topk.tg = 1024;
    r.m.dec.topk.absent = try r.sc.ints(&.{0}, &.{1});
    var states: [Rig.all]*State = undefined;
    var b = r.step(&states);
    defer b.deinit();
    r.m.tp = .{ .rank = 1, .size = 2 };
    TwoRanks.begin(1, false);
    const iq = try r.sc.add(r.iq, try r.sc.f(0));
    var all: dsv41.FusedRows = .{ .q = none, .kv = none, .comp = null, .iw = r.iw, .iq = iq };
    try std.testing.expect(try group_index.picksOf(&r.sc, &r.m, &b, 0, &all));
    try std.testing.expect(!try hasRun(iq));
    // The sums before this layer stand behind its queries. A gather that does not wait for them could cross first, on this rank alone.
    try mlx.check(mlx.mlx_array_eval(TwoRanks.sent[1]));
    try std.testing.expect(try hasRun(iq));
}

/// Whether what makes `x` has run.
fn hasRun(x: A) !bool {
    var y = false;
    try mlx.check(mlx._mlx_array_is_available(&y, x));
    return y;
}

/// `FakeLaunch` whose products and window rows run only when something reads them, as the GPU's do: a test sees what waits for what.
const LazyLaunch = struct {
    var made: [8]A = @splat(none);
    var n: usize = 0;

    fn make(ins: []const A, text: []const u8, shape: []const c_int, dtype: mlx.mlx_dtype, s: mlx.mlx_stream) anyerror!A {
        const window = std.mem.eql(u8, text, "window rows");
        if (!window and !std.mem.eql(u8, text, "wide product")) return FakeLaunch.make(ins, text, shape, dtype, s);
        var sc = Scope.init(std.testing.allocator, s);
        defer sc.deinit();
        const x = try sc.astype(ins[0], .float32);
        var y = if (window) x else try sc.matmul(x, try sc.t2(try sc.astype(ins[1], .float32)));
        // Roped, a row by its position.
        if (ins.len == 4) y = try sc.mul(y, try sc.add(try sc.f(1), try sc.mul(try sc.reshape(try sc.astype(ins[3], .float32), &.{ -1, 1 }), try sc.f(1e-3))));
        y = try sc.astype(try sc.reshape(y, shape), dtype);
        dsv41.hold(&made[n], y);
        n += 1;
        return sc.out(y);
    }

    /// The launch whose rows have `width` numbers.
    fn of(width: usize) !A {
        for (made[0..n]) |x| if (dim(x, 1) == width) return x;
        return error.NotLaunched;
    }

    fn forget() void {
        for (&made) |*x| dsv41.hold(x, none);
        n = 0;
    }
};

/// A layer of a wide round for `LazyLaunch`: two heads of 64 numbers, a query latent of 128, hidden rows of 512.
const RoundLayer = struct {
    const rows = 48;
    const width = 128;
    const head = 64;
    const compressed_width = 96;

    fn noise(sc: *Scope, seed: u64, shape: []const c_int) !A {
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, seed));
        var x = mlx.mlx_array_new();
        return sc.res(mlx.mlx_random_normal(&x, shape.ptr, shape.len, .bfloat16, 0, 0.1, key, sc.s), &x);
    }

    fn fill(sc: *Scope, m: *Model, ly: *dsv41.Layer) !void {
        m.cfg.head_dim = head;
        m.cfg.dsv4_rope_head_dim = 32;
        const periods = try sc.astype(try sc.arange(1, 17), .float32);
        m.rope_plain = .{ .fwd = periods, .inv = periods };
        m.rope_yarn = m.rope_plain;
        m.batch = .{};
        const k: mlx.mlx_fast_metal_kernel = .{ .ctx = null };
        m.batch.wide_proj = .{ .codes = k, .codes16 = k, .codes_joined = k, .dense = k, .dense_slim = k, .dense_roped = k, .blocks = k, .blocks_roped = k, .codes_roped = k };
        m.batch.kv_row = k;
        ly.q_kv = .{ .w = none, .kept = try noise(sc, 1, &.{ width + head, 512 }) };
        ly.wq_b = .{ .w = none, .kept = try noise(sc, 2, &.{ 2 * head, width }) };
        ly.q_norm = try sc.ones(&.{width}, .bfloat16);
        ly.kv_norm = try sc.ones(&.{head}, .bfloat16);
    }
};

test "dsv41_tp round order: the compressor runs beside the query product and the window row beside the query's norm, the same words" {
    const t = std.testing;
    dkern.stand_in = &LazyLaunch.make;
    defer dkern.stand_in = null;
    defer LazyLaunch.forget();
    defer round_forms.use(round_forms.all);
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    var m: Model = undefined;
    m.cfg = .{};
    m.n_layers = 2;
    var layers: [2]dsv41.Layer = undefined;
    const ly = &layers[1];
    try RoundLayer.fill(&sc, &m, ly);
    m.layers = &layers;
    ly.idx = null;
    const n = RoundLayer.rows;
    var st: State = .{ .gpa = t.allocator, .layers = &.{} };
    const states: [n]*State = @splat(&st);
    var at: [n]usize = undefined;
    for (&at, 0..) |*p, i| p.* = 100 + 7 * i;
    // A layer that pools two rows into one, and one without a compressor.
    for ([_]bool{ true, false }) |pools| {
        ly.ratio = if (pools) 2 else 0;
        m.cfg.dsv4_compress_ratios[1] = ly.ratio;
        ly.comp = if (pools) .{ .wkv = .{ .w = try RoundLayer.noise(&sc, 3, &.{ RoundLayer.compressed_width, 512 }) }, .norm = none } else null;
        var words: [2][4]A = undefined;
        for (&words, [_]bool{ false, true }) |*w, on| {
            errdefer std.debug.print("pools {}, side by side {}\n", .{ pools, on });
            LazyLaunch.forget();
            round_forms.use(if (on) round_forms.all else round_forms.all & ~round_forms.bit(.abreast));
            const ran = abreast_ran;
            var b: Step = .{ .slots = 8, .states = &states, .sp = undefined, .at = &at };
            b.attn_h = try sc.add(try RoundLayer.noise(&sc, 4, &.{ n, 512 }), try sc.astype(try sc.f(0), .bfloat16));
            var sa: Split = undefined;
            const q = (try qRows(&sc, &m, &b, 1, b.attn_h, &sa)).?;
            try t.expect(q.roped);
            try t.expectEqual(@intFromBool(on), abreast_ran - ran);
            var rows: [n]dsv41.FusedRows = undefined;
            const all = try projectBlock(&sc, &m, 1, &at, q, &rows, true);
            try t.expectEqual(pools, all.comp != null);
            // What reads the first of two finds the second made, too.
            const product = try LazyLaunch.of(RoundLayer.width + RoundLayer.head);
            const window = try LazyLaunch.of(RoundLayer.head);
            try t.expect(!try hasRun(product) and !try hasRun(window));
            if (all.comp) |x| {
                try mlx.check(mlx.mlx_array_eval(x));
                try t.expectEqual(on, try hasRun(product));
            }
            try mlx.check(mlx.mlx_array_eval(q.qr));
            try t.expect(try hasRun(product));
            try t.expectEqual(on, try hasRun(window));
            w.* = .{ all.q, all.kv, q.qr, all.comp orelse all.kv };
        }
        for (words[0], words[1]) |a, x| try t.expect(try sameBytes(a, x, &sc));
    }
}

test "dsv41_tp heads in the wait: a rank sends its picks first, then makes the heads and windows, and only then waits for the other's picks" {
    const t = std.testing;
    const d = Dealing.begin(0);
    defer d.end();
    dkern.stand_in = &LazyLaunch.make;
    defer LazyLaunch.forget();
    defer round_forms.use(round_forms.all);
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const users = RoundLayer.rows / 6;
    const Rig = RigOf(&@as([users]usize, @splat(6)));
    var r: Rig = undefined;
    var from: [users]usize = undefined;
    for (&from, 0..) |*p, i| p.* = 2000 + 300 * i;
    try r.open(s, .{}, 1, from);
    defer r.close();
    r.m.dec.topk.tg = 1024;
    r.m.dec.topk.absent = try r.sc.ints(&.{0}, &.{1});
    try RoundLayer.fill(&r.sc, &r.m, &r.layers[0]);
    const pos = try positions(&r.sc, &r.at, null);
    // What is asked for first: this rank's part, or the heads.
    for ([_]usize{ 0, 1 }) |rank| for ([_]bool{ true, false }) |part_first| {
        var picked: [2]A = undefined;
        for (&picked, [_]bool{ false, true }) |*x, on| {
            errdefer std.debug.print("rank {d}, heads in the wait {}, its part first {}\n", .{ rank, on, part_first });
            LazyLaunch.forget();
            round_forms.use(if (on) round_forms.all else round_forms.all & ~round_forms.bit(.heads_in_wait));
            const ran = group_index.heads_ran;
            const zero = try r.sc.astype(try r.sc.f(0), .bfloat16);
            const kv = try r.sc.add(try RoundLayer.noise(&r.sc, 6, &.{ RoundLayer.rows, 4 }), zero);
            for (&r.caches, from, 0..) |*ls, p0, u| {
                ls[0].win = .{ .buf = r.sc.out(try r.sc.zeros(&.{ 64, 4 }, .bfloat16)), .cap = 64, .width = 4 };
                try ls[0].win.write(try r.sc.slice(kv, 0, 6 * u, 6 * u + 6), p0, s);
            }
            defer for (&r.caches) |*ls| dsv41.hold(&ls[0].win.buf, none);
            const qr = try r.sc.add(try RoundLayer.noise(&r.sc, 5, &.{ RoundLayer.rows, RoundLayer.width }), zero);
            const today = (try dsv41.headsRoped(&r.sc, &r.m, 0, qr, pos)).?;
            var all: dsv41.FusedRows = .{ .q = today, .kv = none, .comp = null, .iw = r.iw, .iq = r.iq, .qr = qr };
            var states: [Rig.all]*State = undefined;
            var b = r.step(&states);
            defer b.deinit();
            r.m.tp = .{ .rank = @intCast(rank), .size = 2 };
            defer r.m.tp = .{ .rank = 0, .size = 1 };
            TwoRanks.begin(rank, false);
            try t.expect(try group_index.picksOf(&r.sc, &r.m, &b, 0, &all));
            try t.expectEqual(@intFromBool(on), group_index.heads_ran - ran);
            try t.expectEqual(on, all.q.ctx != today.ctx);
            const sent = TwoRanks.sent[rank];
            if (part_first) {
                // Its part leaves without them.
                try mlx.check(mlx.mlx_array_eval(sent));
                try t.expect(!try hasRun(all.q));
                for (&r.caches) |*ls| try t.expect(!try hasRun(ls[0].win.buf));
            } else {
                // They come behind its part.
                try t.expect(!try hasRun(sent));
                try mlx.check(mlx.mlx_array_eval(all.q));
                try t.expectEqual(on, try hasRun(sent));
            }
            // The other's picks are waited for behind all of them.
            try mlx.check(mlx.mlx_array_eval(b.topks[0]));
            try t.expectEqual(on or !part_first, try hasRun(all.q));
            for (&r.caches) |*ls| try t.expectEqual(on, try hasRun(ls[0].win.buf));
            try t.expect(try sameBytes(today, all.q, &r.sc));
            x.* = try r.sc.concat(b.topks[0..Rig.all], 0);
            try dsv41.evalAll(&.{x.*});
        }
        try t.expect(try sameBytes(picked[0], picked[1], &r.sc));
    };
}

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

const ListDraw = struct {
    fn normal(scope: *Scope, r: std.Random, shape: []const c_int) !A {
        const t = std.testing;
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

/// What a group's lists and their merge need of a model, at the release's sizes. The caller frees `m.batch`.
fn listModel(sc: *Scope, m: *Model, ly: *[1]dsv41.Layer) !void {
    ly[0].sink = try sc.ones(&.{ 1, 32, 1 }, .float32);
    m.s = sc.s;
    m.n_layers = 1;
    m.layers = ly;
    m.act = .bfloat16;
    m.cfg.sliding_window = 128;
    m.cfg.dsv4_compress_ratios[0] = 0;
    m.cfg.dsv4_rope_head_dim = 64;
    m.rope_plain.inv = try sc.astype(try sc.arange(1, 33), .float32);
    m.batch = .{};
    errdefer m.batch.deinit();
    m.batch.merge = try dsv41.buildKernel("dsv41tp_attn_merge_rows", &dsv41.ATTN_MERGE_INS, &.{"out"}, merge_rows, dsv41.UNROPE_HEADER);
    m.batch.split_merge = try buildSplitMerge();
    m.batch.users = try dkern.attn.buildUsers();
}

test "dsv41_tp small lists: a small group's cut keeps the words at 12 rows, and elsewhere the distance from the sums in f64" {
    const t = std.testing;
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !kit.mlx_device.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var held = Scope.init(t.allocator, s);
    defer held.deinit();
    var ly: [1]dsv41.Layer = undefined;
    var m: Model = undefined;
    try listModel(&held, &m, &ly);
    defer m.batch.deinit();
    var rnd: std.Random.DefaultPrng = .init(71);
    for ([_]usize{ 2, 4, 8 }) |slots| for ([_]usize{ 10, 11, 12, 13, 14, 15, 16, 24, 32 }) |rows| {
        errdefer std.debug.print("small lists: {d} requests, {d} rows\n", .{ slots, rows });
        try checkSmallList(&m, rnd.random(), slots, rows);
    };
}

/// `rows` rows of `slots` requests, the first with less than a window behind it: the cut of the round's own launch beside the one that other launches take.
fn checkSmallList(m: *const Model, random: std.Random, slots: usize, rows: usize) !void {
    const t = std.testing;
    const same = @import("../lone_test.zig").expectSame;
    const D = 512;
    const pool = 700;
    const scale: f32 = 0.0442;
    const cap = m.cfg.sliding_window + dsv41.RING_SLACK;
    var sc = Scope.init(t.allocator, m.s);
    defer sc.deinit();
    const q = try ListDraw.normal(&sc, random, &.{ ci(rows), 32, D });
    var reads: [32]dsv41.FusedReads = undefined;
    var users: [8]dkern.attn.User = undefined;
    var ids: [32][512]i32 = undefined;
    var at: [32]usize = undefined;
    var lo: usize = 0;
    for (users[0..slots], 0..) |*u, i| {
        const n = rows / slots + @intFromBool(i < rows % slots);
        const comp = try ListDraw.normal(&sc, random, &.{ pool, D });
        u.* = .{ .win = .{ .buf = try ListDraw.normal(&sc, random, &.{ ci(cap), D }), .cap = cap, .width = D }, .p0 = if (i == 0) 40 else 997 * i + 131, .reads = reads[lo..][0..n] };
        for (lo..lo + n, 0..) |r, k| {
            at[r] = u.p0 + k;
            // A pick past the end or none counts for nothing.
            for (&ids[r], 0..) |*id, j| id.* = if (i == 0 and j > 70) -1 else random.intRangeLessThan(i32, 0, pool + 8);
            reads[r] = .{ .fresh = null, .comp = comp, .topk = try sc.ints(&ids[r], &.{ 1, 512 }) };
        }
        lo += n;
    }
    const Run = struct { parts: dkern.attn.Partials, heads: A };
    var runs: [2]Run = undefined;
    for (&runs, [_]bool{ false, true }) |*run_, own| {
        const saved = trunk.enter(slots, rows, !own);
        defer trunk.leave(saved);
        dkern.attn.lists_cut = 0;
        const p = try dkern.attn.usersPartials(&sc, m.batch.users.?, m, q, users[0..slots], scale, rows) orelse return error.UsersDeclined;
        try t.expectEqual(@intFromBool(own and ((rows >= 11 and rows <= 15) or rows == 24 or rows == 32)), dkern.attn.lists_cut);
        try t.expectEqual(@as(c_int, if (dkern.attn.lists_cut == 1 and rows != 12) 5 else 8), p.splits);
        var merged: [1]A = undefined;
        run_.* = .{ .parts = p, .heads = (try mergeHeads(&sc, m, 0, at[0..rows], &.{p}, &merged))[0] };
        try dsv41.evalAll(&.{ p.acc, p.m, p.l, run_.heads });
    }
    const old, const new = runs;
    if (new.parts.splits == old.parts.splits) return same(&.{ old.parts.acc, old.parts.m, old.parts.l, old.heads }, &.{ new.parts.acc, new.parts.m, new.parts.l, new.heads });

    const beside = try dkern.moe_nax.compare(&sc, old.heads, new.heads, rows, 32 * D);
    errdefer std.debug.print("small lists: the merged heads {any}\n", .{beside});
    try t.expect(beside.worst < 0.001 and beside.equal > 0.99 and beside.control > 0.3);
    const queries = try sc.astype(q, .float32);
    try dsv41.evalAll(&.{queries});
    lo = 0;
    for (users[0..slots]) |u| {
        const ring = try sc.astype(u.win.buf, .float32);
        const comp = try sc.astype(u.reads[0].comp, .float32);
        try dsv41.evalAll(&.{ ring, comp });
        for (0..u.reads.len) |k| for ([_]usize{ 0, 31 }) |h| {
            const at_row = lo + k;
            var keys: [128 + 512][]const f32 = undefined;
            var n: usize = 0;
            for (at[at_row] + 1 -| m.cfg.sliding_window..at[at_row] + 1) |p| {
                keys[n] = mlx.mlx_array_data_float32(ring).?[p % cap * D ..][0..D];
                n += 1;
            }
            for (ids[at_row]) |id| if (id >= 0 and id < pool) {
                keys[n] = mlx.mlx_array_data_float32(comp).?[@as(usize, @intCast(id)) * D ..][0..D];
                n += 1;
            };
            const exact = attend64(mlx.mlx_array_data_float32(queries).?[(at_row * 32 + h) * D ..][0..D], keys[0..n], scale);
            const before = off64(exact, merge64(old.parts, at_row, h, 8));
            const now = off64(exact, merge64(new.parts, at_row, h, 5));
            errdefer std.debug.print("small lists: row {d}, head {d} is {d} from the sums in f64, its old cut {d}\n", .{ at_row, h, now, before });
            try t.expect(now < 1e-4 and now <= 1.5 * before + 1e-6);
            // A split that is left out shows; the first request's short list ends in the first ones.
            if (u.p0 != 40) try t.expect(off64(exact, merge64(new.parts, at_row, h, 4)) > 1e-3);
        };
        lo += u.reads.len;
    }
}

/// One head's softmax over `keys`, which are the values too, in f64.
fn attend64(q: []const f32, keys: []const []const f32, scale: f32) [512]f64 {
    var scores: [128 + 512]f64 = undefined;
    var top = -std.math.inf(f64);
    for (keys, scores[0..keys.len]) |key, *o| {
        var sum: f64 = 0;
        for (q, key) |a, b| sum += @as(f64, a) * b;
        o.* = sum * scale;
        top = @max(top, o.*);
    }
    var out: [512]f64 = @splat(0);
    var all: f64 = 0;
    for (keys, scores[0..keys.len]) |key, score| {
        const w = @exp(score - top);
        all += w;
        for (&out, key) |*o, v| o.* += w * v;
    }
    for (&out) |*o| o.* /= all;
    return out;
}

/// The first `splits` partials of a row's head, merged in f64.
fn merge64(p: dkern.attn.Partials, r: usize, head: usize, splits: usize) [512]f64 {
    const S: usize = @intCast(p.splits);
    const base = (r * 32 + head) * S;
    const acc = mlx.mlx_array_data_float32(p.acc).?[base * 512 ..][0 .. S * 512];
    const tops = mlx.mlx_array_data_float32(p.m).?[base..][0..S];
    const sums = mlx.mlx_array_data_float32(p.l).?[base..][0..S];
    var top = -std.math.inf(f64);
    for (tops[0..splits]) |v| top = @max(top, v);
    var out: [512]f64 = @splat(0);
    var all: f64 = 0;
    for (0..splits) |i| {
        if (sums[i] == 0) continue;
        const w = @exp(@as(f64, tops[i]) - top);
        all += w * sums[i];
        for (&out, acc[i * 512 ..][0..512]) |*o, v| o.* += w * v;
    }
    for (&out) |*o| o.* /= all;
    return out;
}

/// The RMS distance of `b` from `a` beside `a`'s own size.
fn off64(a: [512]f64, b: [512]f64) f64 {
    var off: f64 = 0;
    var all: f64 = 0;
    for (a, b) |x, y| {
        off += (x - y) * (x - y);
        all += x * x;
    }
    return @sqrt(off / all);
}

test "dsv41_tp small warm-up: every form a small group's round takes is made before the first one" {
    const t = std.testing;
    const metal = mlx.metalKernelsAvailable() and !mlx.virtualGpu() and kit.mlx_device.naxAvailable();
    const s = if (metal) mlx.gpuStream() else mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    var ly: [1]dsv41.Layer = undefined;
    var m: Model = undefined;
    m.gpa = t.allocator;
    m.s = s;
    m.chunk = null;
    m.hc_tg = 1024;
    m.cfg = .{ .hidden_size = 5120, .num_attention_heads = 32, .head_dim = 512, .rms_norm_eps = 1e-6, .dsv4_hc_mult = 4, .dsv4_hc_sinkhorn_iters = 20, .dsv4_hc_eps = 1e-6, .dsv4_index_topk = 512 };
    // Without Metal the products alone run, on MLX's own.
    if (metal) try listModel(&sc, &m, &ly) else {
        m.n_layers = 1;
        m.layers = &ly;
        m.act = .bfloat16;
        m.batch = .{};
    }
    defer if (metal) m.batch.deinit();
    m.cfg.dsv4_compress_ratios[0] = 1;
    m.rope_yarn.inv = try sc.astype(try sc.arange(1, 33), .float32);
    m.batch.wide_hc = metal;
    m.batch.wide_proj = if (metal) try dkern.wide_proj.Kernel.build() else std.mem.zeroes(dkern.wide_proj.Kernel);
    m.dec.wo_a_few = if (metal) try dkern.wo_a.Few.build() else std.mem.zeroes(dkern.wo_a.Few);
    defer if (metal) m.dec.wo_a_few.?.deinit();
    const kernels: [3]mlx.mlx_fast_metal_kernel = if (metal) .{
        try dsv41.buildKernel("dsv41tp_hc_mix", &.{ "x", "fn", "scale", "base", "eps" }, &.{"z"}, dsv41.HC_MIX_SOURCE, ""),
        try dsv41.buildKernel("dsv41tp_hc_split", &.{ "z", "eps" }, &.{ "pre", "post", "comb" }, dsv41.HC_SPLIT_SOURCE, ""),
        try dsv41.buildKernel("dsv41tp_hc_stage", &dsv41.HC_STAGE_INS, &dsv41.HC_STAGE_OUTS, dsv41.HC_STAGE_SOURCE, ""),
    } else undefined;
    defer if (metal) for (kernels) |k| {
        _ = mlx.mlx_fast_metal_kernel_free(k);
    };
    if (metal) m.hc_mix_kernel, m.hc_split_kernel, m.hc_stage_kernel = kernels;
    const weights = dkern.wide_proj.weights;
    ly[0].q_kv = try weights(&sc, 1, 256 + 512, 5120);
    ly[0].q_norm = try sc.ones(&.{256}, .bfloat16);
    ly[0].wq_b = try weights(&sc, 1, 1024, 256);
    ly[0].wo_a = try weights(&sc, 4, 256, 4096);
    ly[0].wo_a.blocks = try dkern.wo_a.codeBlocks(&sc, ly[0].wo_a.w);
    ly[0].wo_b = try weights(&sc, 1, 512, 1024);
    ly[0].hc_attn = .{ .fn_w = try sc.ones(&.{ 24, 4 * 5120 }, .float32), .scale = try sc.ones(&.{24}, .float32), .base = try sc.zeros(&.{24}, .float32) };
    const old = dkern.stand_in;
    defer dkern.stand_in = old;
    dkern.stand_in = if (metal) null else &few_forms.emulate;
    few_forms.launches = .{};
    dkern.attn.lists_cut = 0;
    if (metal) try warmSmall(&m) else for (5..33) |rows| {
        const saved = trunk.enter(2, rows, false);
        defer trunk.leave(saved);
        try makeSmall(&m, 0, rows);
    }
    try t.expectEqual(few_forms.Counts{ .mixes = if (metal) 22 else 0, .qkv = 17, .narrow = 16, .qb = 17, .oa = 28, .ob = 17 }, few_forms.launches);
    try t.expectEqual(@as(usize, if (metal) 7 else 0), dkern.attn.lists_cut);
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
    var ly: [1]dsv41.Layer = undefined;
    var m: Model = undefined;
    try listModel(&sc, &m, &ly);
    defer m.batch.deinit();
    const kern = m.batch.users.?;

    var rnd: std.Random.DefaultPrng = .init(61);
    const Draw = ListDraw;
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

test "dsv41_tp batch: one merge for a whole group keeps the words of today's merges and of the outputs behind them" {
    const t = std.testing;
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !kit.mlx_device.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    defer round_forms.use(round_forms.all);
    var held = Scope.init(t.allocator, s);
    defer held.deinit();
    const Draw = struct {
        fn normal(sc: *Scope, seed: u64, shape: []const c_int) !A {
            var key = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(key);
            try mlx.check(mlx.mlx_random_key(&key, seed));
            var x = mlx.mlx_array_new();
            return sc.res(mlx.mlx_random_normal(&x, shape.ptr, shape.len, .float32, 0, 1, key, sc.s), &x);
        }
    };
    const H = 32;
    const D = 512;
    const groups = 4;
    var ly: [1]dsv41.Layer = undefined;
    ly[0].sink = try held.ones(&.{ 1, H, 1 }, .float32);
    ly[0].wo_a = try dkern.wide_proj.weights(&held, groups, 64, H / groups * D);
    ly[0].wo_b = try dkern.wide_proj.weights(&held, 1, 64, groups * 64);
    var m: Model = undefined;
    m.n_layers = 1;
    m.layers = &ly;
    m.act = .bfloat16;
    m.cfg.dsv4_compress_ratios[0] = 0;
    m.cfg.dsv4_rope_head_dim = 64;
    m.rope_plain.inv = try held.astype(try held.arange(1, 33), .float32);
    m.batch = .{
        .merge = try dsv41.buildKernel("dsv41tp_attn_merge_rows", &dsv41.ATTN_MERGE_INS, &.{"out"}, merge_rows, dsv41.UNROPE_HEADER),
        .split_merge = try buildSplitMerge(),
        .whole_merge = try buildWholeMerge(),
        .wide_proj = try dkern.wide_proj.Kernel.build(),
        .round_rows = dkern.moe_nax.max_rows,
    };
    defer m.batch.deinit();
    // One to four blocks, even and uneven, both sides of the steps in the products' parts. More take several launches of the merge.
    var many: [24]usize = undefined;
    for (&many, 0..) |*rows, i| rows.* = ([_]usize{ 23, 9, 16 })[i % 3];
    for ([_][]const usize{ &.{33}, &.{ 8, 25 }, &.{ 31, 9, 24 }, &.{ 32, 32, 32, 32 }, &.{ 24, 40, 8, 25 }, &.{ 60, 1, 70, 61 }, &.{ 24, 40, 8, 25, 33 }, many[0..8], many[0..12], &many }, 0..) |blocks, i| {
        var sc = Scope.init(t.allocator, s);
        defer sc.deinit();
        const splits: c_int = if (i % 2 == 0) 5 else 2;
        var parts: [many.len]dkern.attn.Partials = undefined;
        const slots: usize = if (blocks.len > whole_blocks) round.usual_slots + 1 else round.usual_slots;
        var rows: usize = 0;
        for (blocks, parts[0..blocks.len], 0..) |n, *p, b| {
            const seed = 10 * i + 100 * b;
            p.* = .{ .acc = try Draw.normal(&sc, seed, &.{ ci(n), H, splits, D }), .m = try Draw.normal(&sc, seed + 1, &.{ ci(n), H, splits }), .l = try Draw.normal(&sc, seed + 2, &.{ ci(n), H, splits }), .splits = splits };
            rows += n;
        }
        const ps = parts[0..blocks.len];
        var at: [max_rows]usize = undefined;
        for (at[0..rows], 0..) |*p, r| p.* = 1000 + 1327 * r % 170_000;
        var runs: [max_rows]A = undefined;
        const heads = try sc.concat(try mergeHeads(&sc, &m, 0, at[0..rows], ps, &runs), 0);
        const want = try sc.astype(try sc.transpose(try sc.reshape(heads, &.{ ci(rows), groups, -1 }), &.{ 1, 0, 2 }), .float16);
        try t.expect(try sameBytes(want, try wholeHeads(&sc, &m, 0, at[0..rows], ps, groups), &sc));

        round_forms.set(&.{});
        try t.expectEqual(null, try wholeOutput(&sc, &m, 0, at[0..rows], ps, slots));
        round_forms.set(&.{.one_merge});
        // Groups of the usual width keep their launches.
        if (blocks.len > whole_blocks) try t.expectEqual(null, try wholeOutput(&sc, &m, 0, at[0..rows], ps, round.usual_slots));
        const out = try dsv41.attnOutRoped(&sc, &m, &ly[0], heads);
        try t.expect(try sameBytes(out, try wholeOutput(&sc, &m, 0, at[0..rows], ps, slots) orelse return error.WholeDeclined, &sc));
        at[rows - 1] += 1;
        try t.expect(!try sameBytes(out, try wholeOutput(&sc, &m, 0, at[0..rows], ps, slots) orelse return error.WholeDeclined, &sc));
        ps[blocks.len - 1].splits += 1;
        try t.expectEqual(null, try wholeOutput(&sc, &m, 0, at[0..rows], ps, slots));
    }
}

test "dsv41_tp batch: a launch of the merge with fewer than eight rows leaves a wide group to the launches by block" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    for ([_]struct { []const usize, bool }{
        .{ &.{ 2, 2, 2, 2, 8 }, false },       .{ &.{ 2, 6, 2, 2, 4 }, true },                .{ &.{ 8, 8, 8, 8, 8 }, true },
        .{ &.{ 8, 8, 8, 1, 2, 3, 1 }, false }, .{ &.{ 1, 1, 7, 1, 1, 6, 1, 1, 1, 5 }, true },
    }) |c| {
        var parts: [10]dkern.attn.Partials = undefined;
        for (c[0], parts[0..c[0].len]) |rows, *p| p.* = .{ .acc = try sc.zeros(&.{ ci(rows), 1, 1, 1 }, .float32), .m = undefined, .l = undefined, .splits = 1 };
        try t.expectEqual(c[1], wholeRuns(parts[0..c[0].len]));
    }
}

test "dsv41_tp batch: query heads roped in their product, from either copy of the weight, keep the words of the product and the rope launch" {
    const t = std.testing;
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !kit.mlx_device.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const k = try dkern.wide_proj.Kernel.build();
    defer k.deinit();
    const rope = try buildRope();
    defer _ = mlx.mlx_fast_metal_kernel_free(rope);
    var held = Scope.init(t.allocator, s);
    defer held.deinit();
    const Draw = struct {
        fn normal(sc: *Scope, seed: u64, shape: []const c_int) !A {
            var key = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(key);
            try mlx.check(mlx.mlx_random_key(&key, seed));
            var x = mlx.mlx_array_new();
            const y = try sc.res(mlx.mlx_random_normal(&x, shape.ptr, shape.len, .bfloat16, 0, 0.1, key, sc.s), &x);
            try dsv41.evalAll(&.{y});
            return y;
        }
    };
    var m: Model = undefined;
    m.cfg.dsv4_rope_head_dim = 64;
    var l: dsv41.Lin = .{ .w = none, .kept = try Draw.normal(&held, 1, &.{ 1024, 1280 }) };
    l.blocks = try dkern.wide_proj.blocksOf(&held, l.kept);
    defer round_forms.use(round_forms.all);
    const periods = try held.astype(try held.arange(1, 33), .float32);
    const most = @min(max_rows, dkern.wide_proj.most);
    const all = try Draw.normal(&held, 2, &.{ ci(most), 1280 });
    var at: [most]usize = undefined;
    for (&at, 0..) |*p, i| p.* = 1000 + 1327 * i % 170_000;
    for (dkern.wide_proj.least_query..most + 1) |rows| {
        var sc = Scope.init(t.allocator, s);
        defer sc.deinit();
        const x = try sc.slice(all, 0, 0, rows);
        const pos = try positions(&sc, at[0..rows], null);
        const heads = [_]c_int{ ci(rows), 2, 512 };
        round_forms.set(&.{});
        const y = try k.kept(&sc, &l, x) orelse return error.KeptDeclined;
        round_forms.set(&.{.heads_blocks});
        try t.expect(try sameBytes(y, try k.kept(&sc, &l, x) orelse return error.KeptDeclined, &sc));
        const want = try dsv41.ropeQatOn(&sc, &m, rope, try sc.reshape(y, &heads), periods, pos, 1, null, null);
        for ([_]A{ pos, pos, try sc.add(pos, try sc.i(1)) }, [_]bool{ true, true, false }, 0..) |p, same, i| {
            round_forms.set(if (i == 0) &.{} else &.{.heads_blocks});
            const got = try k.roped(&sc, &l, x, .{ .pos = p, .periods = periods, .head = 512, .last = 64 }) orelse return error.RopedDeclined;
            try t.expectEqual(same, try sameBytes(want, try sc.reshape(got, &heads), &sc));
        }
    }
}

test "dsv41_tp batch: query heads from the pack's codes, roped in their product, match the kept bf16 weight's to rounding at every width" {
    const t = std.testing;
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !kit.mlx_device.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    defer round_forms.use(round_forms.all);
    const k = try dkern.wide_proj.Kernel.build();
    defer k.deinit();
    var held = Scope.init(t.allocator, s);
    defer held.deinit();
    var l = try dkern.wide_proj.weights(&held, 1, 1024, 1280);
    l.kept = try l.dense(&held, .bfloat16);
    // Every scale twice as large, beside the same kept weight: only a launch over the codes sees it.
    var twice = l;
    twice.s = try held.astype(try held.add(l.s, try held.i(1)), .uint8);
    const periods = try held.astype(try held.arange(1, 33), .float32);
    try dsv41.evalAll(&.{ l.kept, twice.s, periods });
    var at: [dkern.wide_proj.most]usize = undefined;
    for (&at, 0..) |*p, i| p.* = 1000 + 1327 * i % 170_000;
    for (dkern.wide_proj.least_query..dkern.wide_proj.most + 1) |rows| {
        var sc = Scope.init(t.allocator, s);
        defer sc.deinit();
        const x = try dkern.wide_proj.inputs(&sc, 1, rows, 1280);
        const pos = try positions(&sc, at[0..rows], null);
        const turn: dkern.wide_proj.Kernel.Rope = .{ .pos = pos, .periods = periods, .head = 512, .last = 64 };
        round_forms.set(&.{});
        const want = try k.roped(&sc, &l, x, turn) orelse return error.RopedDeclined;
        try t.expect(try sameBytes(want, try k.roped(&sc, &twice, x, turn) orelse return error.RopedDeclined, &sc));
        const saved = round_forms.enter(28);
        defer round_forms.leave(saved);
        const got = try k.roped(&sc, &l, x, turn) orelse return error.RopedDeclined;
        const doubled = try k.roped(&sc, &twice, x, turn) orelse return error.RopedDeclined;
        var moved = turn;
        moved.pos = try sc.add(pos, try sc.i(1));
        const other = try k.roped(&sc, &l, x, moved) orelse return error.RopedDeclined;
        const near = try dkern.moe_nax.compare(&sc, want, got, rows, 1024);
        errdefer std.debug.print("{d} rows: {any}\n", .{ rows, near });
        // A block's scale is a power of two on its sums, so the words may all be the bf16 weight's.
        try t.expect(near.control > 0.5 and near.worst < 0.01);
        try t.expect((try dkern.moe_nax.compare(&sc, want, doubled, rows, 1024)).worst > 0.9);
        // The places turn the heads.
        try t.expect((try dkern.moe_nax.compare(&sc, want, other, rows, 1024)).worst > 0.02);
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

test "dsv41_tp drawn: fused proposals and replacements cover the full group" {
    var k: Kernels = .{};
    try std.testing.expect(k.fusedDraw(1) == null);
    k.draw_fused = @as(FusedDraw, undefined);
    for (0..round.max_slots + 2) |n| try std.testing.expectEqual(n >= 1 and n <= round.max_slots, k.fusedDraw(n) != null);
}

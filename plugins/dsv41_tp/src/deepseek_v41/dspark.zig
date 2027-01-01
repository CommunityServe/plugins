//! DSpark: DeepSeek-V4.1's own drafter. From the last committed token it drafts a block of tokens at once: the token and
//! noise through a few small stages over a window of the trunk's committed rows, the trunk's head, then a Markov table that
//! picks the ids one after the other, and a confidence for each. The trunk verifies the block (`batch.verify`), so a draft
//! never changes a token, only how many a round commits.
//!
//! Each rank holds its slice of the stages as it does of the trunk's layers, its rows of the head and of the Markov head, and
//! drafts. Ids and confidences are read off one gather a position, so both ranks hold the same block.
//! copied_from: mlx-serve src/plugins/deepseek_v41/deepseek_v41.zig at 60ae12c3 (`draftBatchedUnder`, adapted).

const std = @import("std");
const drawn = @import("drawn.zig");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const log = kit.log;
const dsv41 = @import("deepseek_v41.zig");
const ends = @import("decode/ends.zig");
const head4 = @import("decode/head4.zig");
const early_work = @import("start.zig");
const gap = @import("gap.zig");
const round = @import("round.zig");
const round_forms = @import("round_forms.zig");
const batch = @import("batch.zig");
const moe_fp4 = @import("decode/moe_fp4.zig");
const Partials = @import("decode/attn.zig").Partials;

const A = mlx.mlx_array;
const none: A = .{ .ctx = null };
const Model = dsv41.Dsv41Model;
const Scope = dsv41.Scope;
const State = dsv41.State;
const Layer = dsv41.Layer;

pub const max_stages = 8;

comptime {
    std.debug.assert(round.max_drafts < dsv41.RING_SLACK);
}

pub const Weights = struct {
    stages: []Layer,
    /// The trunk layers whose entering streams the drafter reads.
    targets: []const u8,
    /// Tokens a block drafts.
    block: usize,
    heads: Heads,

    pub fn target(d: *const Weights, li: usize) ?usize {
        return for (d.targets, 0..) |t, k| {
            if (t == li) break k;
        } else null;
    }
};

const Heads = struct {
    main_proj: dsv41.Lin,
    main_norm: A,
    /// The last stage's.
    norm: A,
    /// The bigram table `[vocab, rank]` and this rank's rows of its head.
    embed: A,
    head: A,
    /// f32 `[1, dim + rank]`.
    conf: A,
};

/// The pack's stages and heads; null for a pack without them. Runs after the trunk's layers and head have loaded.
pub fn load(m: *Model, w: *dsv41.Weights) !?Weights {
    const c = &m.cfg;
    const n = c.dsparkStages();
    const targets = c.dsv4_n_dspark_target_layers;
    if (n == 0 or dsv41.getOpt(w, "mtp.0.main_proj.weight", .{}) == null) {
        log.warn("[dsv41_tp] the pack has no DSpark stages: no drafts\n", .{});
        return null;
    }
    const block: usize = c.dsv4_dspark_block_size;
    if (n > max_stages or targets == 0 or block > round.max_drafts) return error.Dsv41DsparkShape;
    const stages = try m.gpa.alloc(Layer, n);
    errdefer m.gpa.free(stages);
    for (stages, 0..) |*ly, si| ly.* = try dsv41.loadLayer(m, w, "mtp", si);
    const last = n - 1;
    const rank = c.dsv4_dspark_markov_rank;
    const whole = try dense(m, w, rank, "mtp.{d}.markov_head.", .{ "markov_w2", "head" }, last, m.act);
    const head = try dsv41.ownRows(m, whole, m.head_part.lo, m.head_part.hi);
    dsv41.release(m, w, whole);
    log.info("[dsv41_tp] DSpark: {d} stages draft {d} tokens a round, split over the ranks\n", .{ n, block });
    return .{
        .stages = stages,
        .targets = m.cfg.dsv4_dspark_target_layers[0..targets],
        .block = block,
        .heads = .{
            .main_proj = try dsv41.getLin(w, c.hidden_size * targets, "mtp.0.main_proj", .{}),
            .main_norm = try dsv41.ownCast(m, try dsv41.getW(w, "mtp.0.main_norm.weight", .{}), m.act),
            .norm = try dsv41.ownCast(m, try dsv41.getW(w, "mtp.{d}.norm.weight", .{last}), m.act),
            .embed = try dense(m, w, rank, "mtp.{d}.markov_head.", .{ "markov_w1", "embed" }, last, m.act),
            .head = head,
            .conf = try dense(m, w, c.hidden_size + rank, "mtp.{d}.confidence_head.", .{"proj"}, last, .float32),
        },
    };
}

/// A weight read dense, in `dt`, the pack's own released, under the first of `names` the pack has (the release's, then a converter's).
fn dense(m: *Model, w: *dsv41.Weights, in_dim: usize, comptime pfx: []const u8, comptime names: anytype, last: usize, dt: mlx.mlx_dtype) !A {
    inline for (names) |name| if (dsv41.getOpt(w, pfx ++ name ++ ".weight", .{last}) != null) {
        const l = try dsv41.getLin(w, in_dim, pfx ++ name, .{last});
        defer for ([_]A{ l.w, l.s, l.b }) |x| if (x.ctx != null) dsv41.release(m, w, x);
        if (l.s.ctx == null) return dsv41.ownCast(m, l.w, dt);
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_dequantize(&o, l.w, l.s, l.b, mlx.mlx_optional_int.some(@intCast(l.qp.group_size)), mlx.mlx_optional_int.some(@intCast(l.qp.bits)), l.qp.mode.cstr(), none, .{ .value = dt, .has_value = true }, m.s));
        _ = try m.own(o);
        try mlx.check(mlx.mlx_array_eval(o));
        return o;
    };
    log.err("[dsv41_tp] missing the drafter's " ++ pfx ++ names[0] ++ "\n", .{last});
    return error.MissingWeight;
}

fn dim(x: A, axis: usize) usize {
    return @intCast(mlx.getShape(x)[axis]);
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

/// What a target layer gives the drafter of the stream `x` `[L, hc, dim]` entering it: its copies' mean.
pub fn mainRow(sc: *Scope, m: *const Model, x: A) !A {
    var o = mlx.mlx_array_new();
    return sc.astype(try sc.res(mlx.mlx_mean_axis(&o, try sc.astype(x, .float32), 1, false, sc.s), &o), m.act);
}

/// Each stage's window rows of the committed positions [p0, p0 + n), from their main rows `[n, targets * dim]`.
pub fn commitMain(sc: *Scope, m: *Model, st: *State, main: A, p0: usize) !void {
    return commitRows(sc, m, st, main, p0, false);
}

/// One slot's accepted prefix. Both projections use one-row reductions even when
/// several tokens share a launch. The window kernel rotates row k at position p0 + k.
pub fn commitPrefix(sc: *Scope, m: *Model, st: *State, main: A, p0: usize) !void {
    return commitRows(sc, m, st, main, p0, true);
}

fn commitLinear(sc: *Scope, m: *const Model, l: *const dsv41.Lin, x: A, one_row: bool) !A {
    return if (one_row) batch.rowWords(sc, m, l, x) else l.apply(sc, x);
}

/// Metal and Accelerate may round the batched normalization differently.
fn prefixNorm(sc: *Scope, x: A, norm: A, eps: f32) !A {
    var rows: [round.max_slots * dsv41.RING_SLACK]A = undefined;
    const n = dim(x, 0);
    for (rows[0..n], 0..) |*r, k| r.* = try sc.rms(try sc.slice(x, 0, k, k + 1), norm, eps);
    return sc.concat(rows[0..n], 0);
}

fn commitInput(sc: *Scope, m: *const Model, main: A, one_row: bool) !A {
    const hd = &m.dspark.?.heads;
    const proj = try commitLinear(sc, m, &hd.main_proj, main, one_row);
    return if (one_row) prefixNorm(sc, proj, hd.main_norm, m.cfg.rms_norm_eps) else sc.rms(proj, hd.main_norm, m.cfg.rms_norm_eps);
}

fn commitRows(sc: *Scope, m: *Model, st: *State, main: A, p0: usize, comptime one_row: bool) !void {
    const d = &m.dspark.?;
    const x = try commitInput(sc, m, main, one_row);
    const pos = try sc.i(ci(p0));
    for (st.ds, d.stages) |*ring, *ly| {
        const kv = try dsv41.kvRow(sc, m, ly, m.rope_plain.fwd, try commitLinear(sc, m, &ly.wkv, x, one_row), pos);
        try ring.write(kv, p0, sc.s);
    }
}

fn canCommit(m: *const Model, states: []const *State) bool {
    if (m.batch.kv_row == null or states.len < 2) return false;
    for (states) |st| if (st.verify.?.main.ctx == null) return false;
    return true;
}

pub fn commitBeforeRead(m: *Model, gpa: std.mem.Allocator, states: []const *State, ids: []const A) !void {
    if (!canCommit(m, states) or !round_forms.on(.step0)) return;
    // The per-slot views were made after submission. Give them their own event
    // so the host's read need not wait for the windows too.
    try dsv41.asyncEvalAll(ids);
    // Rejected rows fit in the slack. Only settle changes the visible end.
    try writeGroup(m, gpa, states, null);
}

/// Commit draft windows for a group without advancing the trunk. The kept
/// rows are consecutive within each slot but have different starting positions.
/// A null main tells settle the slot has no remaining window work.
pub fn commitGroup(m: *Model, gpa: std.mem.Allocator, states: []const *State, accepted: []const u32) !void {
    if (!canCommit(m, states)) return;
    try writeGroup(m, gpa, states, accepted);
}

fn writeGroup(m: *Model, gpa: std.mem.Allocator, states: []const *State, accepted: ?[]const u32) !void {
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    var parts: [round.max_slots]Part = undefined;
    for (states, parts[0..states.len], 0..) |st, *part, i| {
        const v = &st.verify.?;
        const n = if (accepted) |a| a[i] + 1 else v.rows;
        std.debug.assert(n <= v.rows);
        part.* = .{ .st = st, .main = if (n == v.rows) v.main else try sc.slice(v.main, 0, 0, n), .n = n, .p0 = v.n0 };
    }
    try commitParts(&sc, m, parts[0..states.len]);
    for (states) |st| dsv41.hold(&st.verify.?.main, none);
}

/// Writes the rows plain steps left (`State.late`) into the windows, all requests' in one product as a prompt's are:
/// never more rows than the plain steps since the last write, nor than a window.
pub fn catchUp(m: *Model, gpa: std.mem.Allocator, states: []const *State) !void {
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    var parts: [round.max_slots]Part = undefined;
    var n: usize = 0;
    for (states) |st| if (st.late.items.len > 0) {
        parts[n] = try latePart(&sc, st);
        n += 1;
    };
    if (n == 0) return;
    try commitParts(&sc, m, parts[0..n]);
    for (states) |st| st.dropLate();
}

/// Consecutive main rows `[n, targets * dim]` of one request, the first at position `p0`.
const Part = struct { st: *State, main: A, n: usize, p0: usize };

fn latePart(sc: *Scope, st: *State) !Part {
    const late = st.late.items;
    const rows = try sc.a.alloc(A, late.len);
    defer sc.a.free(rows);
    for (rows, late) |*r, l| r.* = try sc.slice(l.main, 0, l.row, l.row + 1);
    return .{ .st = st, .main = try sc.concat(rows, 0), .n = late.len, .p0 = st.n - late.len };
}

fn commitParts(sc: *Scope, m: *Model, parts: []const Part) !void {
    const d = &m.dspark.?;
    var mains: [round.max_slots]A = undefined;
    var pos: std.ArrayList(i32) = .empty;
    defer pos.deinit(sc.a);
    for (parts, mains[0..parts.len]) |p, *x| {
        x.* = p.main;
        for (0..p.n) |j| try pos.append(sc.a, ci(p.p0 + j));
    }
    const at = try sc.ints(pos.items, &.{ci(pos.items.len)});
    const x = try commitInput(sc, m, try sc.concat(mains[0..parts.len], 0), false);
    var windows: [round.max_slots * max_stages]A = undefined;
    var count: usize = 0;
    for (d.stages, 0..) |*ly, si| {
        const kv = try dsv41.kvRowOn(sc, m, m.batch.kv_row.?, ly, m.rope_plain.fwd, try commitLinear(sc, m, &ly.wkv, x, false), at);
        var lo: usize = 0;
        for (parts) |p| {
            try p.st.ds[si].write(try sc.slice(kv, 0, lo, lo + p.n), p.p0, sc.s);
            windows[count] = p.st.ds[si].buf;
            count += 1;
            lo += p.n;
        }
    }
    try dsv41.asyncEvalAll(windows[0..count]);
}

/// Draft the slots that need the stages together. A copied block or a one-token verify never enters
/// this batch. The stages share projections and sums, the Markov chains share one gather per position.
pub fn draft(m: *Model, gpa: std.mem.Allocator, states: []const *State, first: []const u32, blocks: []const ?*round.Block, B: usize) !void {
    return draftWith(m, gpa, states, first, blocks, B, null);
}

pub fn draftWith(m: *Model, gpa: std.mem.Allocator, states: []const *State, first: []const u32, blocks: []const ?*round.Block, B: usize, plan: ?*const drawn.Plan) !void {
    if (states.len == 0) return;
    const picked = try propose(m, gpa, states, first, B, null, plan);
    defer _ = mlx.mlx_array_free(picked);
    try read(picked, blocks, B);
}

/// `draft` submitted and not waited for: `read` takes the words. The caller frees them.
pub fn submit(m: *Model, gpa: std.mem.Allocator, states: []const *State, first: []const u32, B: usize, plan: ?*const drawn.Plan) !A {
    const picked = try propose(m, gpa, states, first, B, null, plan);
    errdefer _ = mlx.mlx_array_free(picked);
    try dsv41.asyncEvalAll(&.{picked});
    return picked;
}

/// A lone request's next token (int32 `[1]`) and its position (int32 scalar), still on the GPU.
pub const Free = struct {
    id: A = none,
    pos: A = none,

    pub fn clear(f: *Free) void {
        for ([_]*A{ &f.id, &f.pos }) |x| dsv41.hold(x, none);
    }

    /// Whether both are what the host has. They are computed by the time the drafts are.
    pub fn is(f: *const Free, id: u32, pos: usize) !bool {
        try dsv41.evalAll(&.{ f.id, f.pos });
        const i = (mlx.mlx_array_data_int32(f.id) orelse return error.NoData)[0];
        const p = (mlx.mlx_array_data_int32(f.pos) orelse return error.NoData)[0];
        return i == @as(i32, @bitCast(id)) and p == ci(pos);
    }
};

/// Whether a lone request that commits at least one token after `n` can draft from a `Free`: its window is full whatever
/// the round keeps, so only the position moves.
pub fn canFree(m: *const Model, st: *const State, n: usize) bool {
    return st.ds.len == 0 or n + 1 >= m.cfg.sliding_window;
}

/// The free token behind a verify of `drafts` at `n0`, whose picks are `best` (int32, a row each): the pick after the
/// last kept draft, by `round.kept`'s rule. A sampled row whose draw did not settle picks -1: the count ends there, and the host draws another token.
pub fn freeAfter(sc: *Scope, best: A, drafts: []const u32, n0: usize) !Free {
    var want: [round.max_drafts + 1]i32 = undefined;
    for (drafts, want[0..drafts.len]) |d, *w| w.* = ci(d);
    want[drafts.len] = -3; // neither a pick nor a host draw (-1) or failed row (-2)
    const rows = drafts.len + 1;
    const flat = try sc.reshape(best, &.{ci(rows)});
    const same = try sc.op2(mlx.mlx_equal, flat, try sc.ints(want[0..rows], &.{ci(rows)}));
    const kept = try sc.astype(try argmax(sc, try sc.sub(try sc.i(1), try sc.astype(same, .int32))), .int32);
    return .{ .id = try sc.take(flat, try sc.reshape(kept, &.{1}), 0), .pos = try sc.add(kept, try sc.i(ci(n0 + 1))) };
}

/// `submit` for a lone request whose next token is still on the GPU. The rows of `st`'s open verify all go into the
/// windows first: those past the kept ones lie in the ring's slack.
pub fn submitFree(m: *Model, gpa: std.mem.Allocator, st: *State, free: Free, B: usize, plan: ?*const drawn.Plan) !A {
    const v = &st.verify.?;
    if (v.main.ctx != null) {
        var sc = Scope.init(gpa, m.s);
        defer sc.deinit();
        if (v.rows == 1) try commitMain(&sc, m, st, v.main, v.n0) else try commitPrefix(&sc, m, st, v.main, v.n0);
        try st.evalDrafter();
        dsv41.hold(&v.main, none);
    }
    const picked = try propose(m, gpa, &.{st}, &.{0}, B, free, plan);
    errdefer _ = mlx.mlx_array_free(picked);
    try dsv41.asyncEvalAll(&.{picked});
    return picked;
}

/// `first` and the states' ends are read off the host's, or for a lone request off `free`.
fn propose(m: *Model, gpa: std.mem.Allocator, states: []const *State, first: []const u32, B: usize, free: ?Free, plan: ?*const drawn.Plan) !A {
    const d = &m.dspark.?;
    const c = &m.cfg;
    std.debug.assert(B > 0 and B <= d.block);
    const N = states.len;
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    var ids: [round.max_slots * round.max_drafts]i32 = @splat(@intCast(c.dsv4_dspark_noise_token_id));
    for (states, first, 0..) |st, t1, i| {
        if (st.decoder_stale) return error.Dsv41DecodeOnStaleState;
        ids[i * B] = @intCast(t1);
    }
    const known = try sc.ints(ids[0 .. N * B], &.{ci(N * B)});
    const all = if (free) |f| (if (B == 1) f.id else try sc.concat(&.{ f.id, try sc.slice(known, 0, 1, B) }, 0)) else known;
    const emb = try m.embed.rows(&sc, all, m.act);
    var x = try sc.broadcast(try sc.expand(emb, 1), &.{ ci(N * B), ci(c.dsv4_hc_mult), ci(c.hidden_size) });
    var pre = try dsv41.onehotPre(&sc, m, N * B);
    for (d.stages, 0..) |*ly, si| {
        x = try stage(&sc, m, ly, states, si, x, &pre, if (free) |f| f.pos else null);
        try dsv41.asyncEvalAll(&.{ x, pre });
    }
    return sc.out(try pickIds(&sc, m, try dsv41.hcCollapse(&sc, x, pre), if (free) |f| f.id else try sc.ints(@ptrCast(first), &.{ci(N)}), plan));
}

/// Waits for a group's words. `blocks` has an entry for each of its slots, null where the block is no longer wanted.
pub fn read(picked: A, blocks: []const ?*round.Block, B: usize) !void {
    try dsv41.evalAll(&.{picked});
    const rows = (mlx.mlx_array_data_float32(picked) orelse return error.NoData)[0 .. 2 * blocks.len * B];
    for (blocks, 0..) |want, i| {
        const out = want orelse continue;
        out.* = .{ .n = @intCast(B) };
        for (out.ids[0..B], out.sure[0..B], i * B..) |*id, *sure, k| {
            id.* = @intFromFloat(rows[2 * k]);
            sure.* = round.sigmoid(rows[2 * k + 1]);
        }
    }
}

fn stage(sc: *Scope, m: *Model, ly: *const Layer, states: []const *State, si: usize, x: A, pre: *A, end: ?A) !A {
    var sa: dsv41.Split = undefined;
    const ao = try attention(sc, m, ly, states, si, x, pre.*, &sa, end);
    const y = try dsv41.tpSum(sc, m, ao);
    const pf = try dsv41.hcExpandPreNorm(sc, m, x, y, &sa, sa.pre, &ly.hc_ffn, ly.ffn_norm);
    pre.* = pf.sp.pre;
    const experts = try stageExperts(sc, m, ly, states.len, pf.h);
    const mixed = try dsv41.tpSum(sc, m, experts);
    return dsv41.hcExpand(sc, pf.x1, mixed, &pf.sp);
}

/// This rank's part of the stage's experts over the rows `h` of `slots` requests.
fn stageExperts(sc: *Scope, m: *Model, ly: *const Layer, slots: usize, h: A) !A {
    if (slots > 1) if (try batch.draftExperts(sc, m, ly, h)) |y| return y;
    const routes = try dsv41.route(sc, m, ly, h);
    return stageRouted(sc, m, ly, slots, h, routes.idx, routes.wts);
}

/// Whether the experts of a stage's `rows` rows of `slots` requests use the trunk's narrow launches. The same on every rank.
pub fn fusedStage(slots: usize, rows: usize) bool {
    return slots >= 1 and slots <= 4 and rows >= 1 and rows <= moe_fp4.few_rows;
}

var stage_logged = false;

/// `stageExperts` behind its routes. The trunk's launches round each rank's part to the activation's type, so a draft can differ in its last place.
pub fn stageRouted(sc: *Scope, m: *Model, ly: *const Layer, slots: usize, h: A, idx: A, wts: A) !A {
    const rows = dim(h, 0);
    if (fusedStage(slots, rows)) if (try moe_fp4.fused(sc, m, m.dec.moe_fp4, ly, h, idx, wts, &m.tp_units[rows - 1], none)) |y| {
        if (!stage_logged) log.info("[dsv41-lone] a stage's experts of {d} rows on the trunk's launches\n", .{rows});
        stage_logged = true;
        return y;
    };
    return stagePartial(sc, m, ly, slots, h, idx, wts);
}

/// The separate products for other widths and for layers without the narrow format.
pub fn stagePartial(sc: *Scope, m: *Model, ly: *const Layer, slots: usize, h: A, idx: A, wts: A) !A {
    const act = if (slots == 1) m.batch.draft_act else null;
    const fused = if (act) |*a| try a.partial(sc, ly, h, idx, wts) else null;
    return fused orelse try dsv41.moePartial(sc, m, ly, h, idx, wts);
}

/// Draft positions are contiguous within each slot. A launch can cross a slot boundary,
/// but every query attends to its own committed window and its entire proposal block. `end`: a lone state's, where the
/// host does not know it yet.
fn attention(sc: *Scope, m: *Model, ly: *const Layer, states: []const *State, si: usize, x: A, pre: A, sa: *dsv41.Split, end: ?A) !A {
    const n = dim(x, 0);
    const B = @divExact(n, states.len);
    const few = (states.len > 1 or gap.on().joined) and n <= dsv41.region_rows;
    const wide = states.len > 1 and !few and m.batch.rope != null and m.batch.kv_row != null;
    var at: [dsv41.region_rows]usize = undefined;
    var fused: [dsv41.region_rows]dsv41.FusedRows = undefined;
    if (few) for (states, 0..) |st, i| {
        for (at[i * B ..][0..B], 0..) |*pos, j| pos.* = if (end == null) st.n + j else j;
    };
    const runs = if (few) try batch.fusedProjections(sc, m, ly, at[0..n], end, x, pre, sa, &fused) else null;
    const rows: dsv41.Proj = if (runs) |parts| blk: {
        var q: [dsv41.region_rows]A = undefined;
        var kv: [dsv41.region_rows]A = undefined;
        for (parts, 0..) |part, j| {
            q[j] = part.q;
            kv[j] = part.kv;
        }
        break :blk .{ .q = try sc.concat(q[0..parts.len], 0), .kv = try sc.concat(kv[0..parts.len], 0), .qr = none };
    } else blk: {
        const pa = try dsv41.hcPreNorm(sc, m, x, pre, &ly.hc_attn, ly.attn_norm);
        sa.* = pa.sp;
        // A wide group reads the packed Q/KV product.
        var separate = ly.*;
        separate.q_kv = null;
        break :blk try dsv41.qkvRows(sc, m, if (wide) ly else &separate, pa.h);
    };
    if (wide) {
        var positions: [round.max_slots * round.max_drafts]i32 = undefined;
        for (states, 0..) |st, i| {
            for (positions[i * B ..][0..B], 0..) |*p, j| p.* = ci(st.n + j);
        }
        const pos = try sc.ints(positions[0..n], &.{ci(n)});
        const q = try dsv41.ropeQatOn(sc, m, m.batch.rope.?, rows.q, m.rope_plain.fwd, pos, 1.0, null, null);
        const kv = try dsv41.kvRowOn(sc, m, m.batch.kv_row.?, ly, m.rope_plain.fwd, rows.kv, pos);
        const normalized = try groupHeads(sc, m, ly, states, si, q, kv, B);
        const joined = try dsv41.ropeQatOn(sc, m, m.batch.rope.?, normalized, m.rope_plain.inv, pos, 1.0, null, null);
        return dsv41.attnOutRoped(sc, m, ly, joined);
    }
    var blocks: [round.max_slots]Scores = undefined;
    for (states, blocks[0..states.len], 0..) |st, *block, i| {
        const mine: dsv41.Proj = if (states.len == 1) rows else .{
            .q = try sc.slice(rows.q, 0, i * B, (i + 1) * B),
            .kv = try sc.slice(rows.kv, 0, i * B, (i + 1) * B),
            .qr = none,
        };
        const pj = if (runs != null) mine else try dsv41.ropeProj(sc, m, ly, m.rope_plain.fwd, mine, end orelse try sc.i(ci(st.n)));
        const window: usize = m.cfg.sliding_window;
        const seen = if (end) |e| try st.ds[si].readBefore(sc, e, window) else try st.ds[si].read(sc, st.n - @min(st.n, window), st.n);
        block.* = try blockScores(sc, m, ly, seen, pj);
    }
    if (few) {
        // One split per proposal. Leave the sink term and normalization to wo_a.
        var parts: [round.max_slots]Partials = undefined;
        for (blocks[0..states.len], parts[0..states.len]) |block, *part| part.* = .{
            .acc = try sc.expand(block.acc, 2),
            .m = block.top,
            .l = block.sum,
            .splits = 1,
        };
        if (try batch.fusedOutput(sc, m, ly, at[0..n], end, parts[0..states.len])) |ao| {
            if (states.len == 1 and runs != null) gap.counts().joined += 1;
            return ao;
        }
    }
    var heads: [round.max_slots]A = undefined;
    for (states, blocks[0..states.len], heads[0..states.len]) |st, block, *h| {
        const total = try sc.add(block.sum, try sc.op1(mlx.mlx_exp, try sc.sub(ly.sink, block.top)));
        const normalized = try sc.astype(try sc.div(block.acc, total), m.act);
        h.* = try dsv41.ropeTail(sc, m, normalized, m.rope_plain.inv, end orelse try sc.i(ci(st.n)), 1.0);
    }
    const joined = try sc.concat(heads[0..states.len], 0);
    return dsv41.attnOutRoped(sc, m, ly, joined);
}

/// The stage's attention for a group, its slots grouped by committed window length. One matrix
/// per slot, with B queries sharing its window and its entire proposal block.
fn groupHeads(sc: *Scope, m: *Model, ly: *const Layer, states: []const *State, si: usize, q: A, kv: A, B: usize) !A {
    const H = dim(q, 1);
    const D = dim(q, 2);
    var heads: [round.max_slots]A = undefined;
    var count: usize = 0;
    var lo: usize = 0;
    while (lo < states.len) {
        const window = @min(states[lo].n, m.cfg.sliding_window);
        var hi = lo;
        // Two contiguous views suffice even across the end of a ring. Combine
        // all views in a single concatenation instead of gathering each ring.
        var pieces: [3 * round.max_slots]A = undefined;
        var k: usize = 0;
        while (hi < states.len and @min(states[hi].n, m.cfg.sliding_window) == window) : (hi += 1) {
            const st = states[hi];
            const ring = &st.ds[si];
            std.debug.assert(window <= ring.cap);
            if (window != 0) {
                const start = (st.n - window) % ring.cap;
                const len = @min(window, ring.cap - start);
                pieces[k] = try sc.slice(ring.buf, 0, start, start + len);
                k += 1;
                if (len < window) {
                    pieces[k] = try sc.slice(ring.buf, 0, 0, window - len);
                    k += 1;
                }
            }
            pieces[k] = try sc.slice(kv, 0, hi * B, (hi + 1) * B);
            k += 1;
        }
        const N = hi - lo;
        const K = window + B;
        const keys = try sc.astype(try sc.reshape(try sc.concat(pieces[0..k], 0), &.{ ci(N), ci(K), ci(D) }), .float32);
        const rows = if (N == states.len) q else try sc.slice(q, 0, lo * B, hi * B);
        const queries = try sc.astype(try sc.reshape(rows, &.{ ci(N), ci(B * H), ci(D) }), .float32);
        const dots = try sc.matmul(queries, try sc.transpose(keys, &.{ 0, 2, 1 }));
        const logits = try sc.mul(try sc.reshape(dots, &.{ ci(N * B), ci(H), ci(K) }), try sc.f(dsv41.attnScale(m)));
        const top = try sc.op2(mlx.mlx_maximum, try sc.max(logits, -1, true), ly.sink);
        const p = try sc.op1(mlx.mlx_exp, try sc.sub(logits, top));
        const total = try sc.add(try sc.sum(p, -1, true), try sc.op1(mlx.mlx_exp, try sc.sub(ly.sink, top)));
        const acc = try sc.matmul(try sc.reshape(p, &.{ ci(N), ci(B * H), ci(K) }), keys);
        heads[count] = try sc.astype(try sc.div(try sc.reshape(acc, &.{ ci(N * B), ci(H), ci(D) }), total), m.act);
        count += 1;
        lo = hi;
    }
    return sc.concat(heads[0..count], 0);
}

const Scores = struct { acc: A, top: A, sum: A };

/// `seen`: the window's rows in order.
fn blockScores(sc: *Scope, m: *Model, ly: *const Layer, seen: A, pj: dsv41.Proj) !Scores {
    const keys = try sc.astype(try sc.concat(&.{ seen, pj.kv }, 0), .float32);
    const logits = try sc.mul(try sc.matmul(try sc.astype(pj.q, .float32), try sc.t2(keys)), try sc.f(dsv41.attnScale(m)));
    const top = try sc.op2(mlx.mlx_maximum, try sc.max(logits, -1, true), ly.sink);
    const p = try sc.op1(mlx.mlx_exp, try sc.sub(logits, top));
    return .{ .acc = try sc.matmul(p, keys), .top = top, .sum = try sc.sum(p, -1, true) };
}

/// Position k of every block, with the slot dimension leading.
fn position(sc: *Scope, x: A, k: usize) !A {
    return sc.reshape(try sc.slice(x, 1, k, k + 1), &.{ ci(dim(x, 0)), -1 });
}

/// [N, 2 * B] alternating ids and confidence logits. For each slot, the first rank with the largest
/// logit supplies the id. Rank zero always supplies the confidence used to price the verify rows.
/// With a sampling plan, flatten these pairs and append the proposal probabilities and ids for the same host read.
fn pickIds(sc: *Scope, m: *Model, h: A, first: A, plan: ?*const drawn.Plan) !A {
    const gather = dsv41.clusterHooks().tp_gather orelse return error.DsvTpNotJoined;
    return pickWith(sc, m, h, first, gather, if (m.batch.markov) |*k| k else null, plan);
}

const Markov = @import("markov.zig").Kernels;

fn pickWith(sc: *Scope, m: *const Model, h: A, first: A, gather: *const fn (A) anyerror!A, kernels: ?*const Markov, plan: ?*const drawn.Plan) !A {
    const hd = &m.dspark.?.heads;
    const part = &m.head_part;
    const normed = try sc.rms(h, hd.norm, m.cfg.rms_norm_eps);
    const wide = if (m.batch.int8_head) |k| (if (part.int8) |*w| try k.scores(sc, w, normed) else null) else null;
    // The codes are gone where the int8 head serves every width. The load checks its own launches before it has that head.
    const scores2d = try sc.astype(wide orelse if (part.lin.w.ctx != null) try part.lin.apply(sc, normed) else try part.own.?.scores(sc, normed), .float32);
    return pickScores(sc, m, scores2d, h, first, gather, kernels, plan);
}

/// Run either Markov chain on the same trunk scores, including in the bit test.
pub fn pickScores(sc: *Scope, m: *const Model, scores2d: A, h: A, first: A, gather: *const fn (A) anyerror!A, kernels: ?*const Markov, plan: ?*const drawn.Plan) !A {
    const hd = &m.dspark.?.heads;
    const part = &m.head_part;
    const N = dim(first, 0);
    const B = @divExact(dim(h, 0), N);
    const shape = [_]c_int{ ci(N), ci(B), -1 };
    // A group can consume one ahead lane or compact to just one late lane.
    if (plan == null and N == 1 and B == 5) {
        if (kernels) |mk| return mk.chain(sc, m, scores2d, h, first, gather);
    }
    var chain: ?drawn.Chain = if (plan) |p| try .init(sc, p, part) else null;
    if (chain) |*c| {
        if (m.batch.fusedDraw(N)) |f| return f.chain(sc, m, c, scores2d, h, first, N, B, gather);
    }
    const logits = try sc.reshape(scores2d, &shape);
    const hidden = try sc.reshape(try sc.astype(h, .float32), &shape);
    var cur = first;
    var out: [round.max_drafts]A = undefined;
    for (out[0..B], 0..) |*o, k| {
        // The first bias serves both chains. Later positions use the previous
        // greedy ids followed by the sampled ids. Only greedy ids set confidence.
        const two = chain != null and k != 0;
        const inputs = if (two) try sc.concat(&.{ cur, chain.?.prev }, 0) else cur;
        const embeddings = try sc.take(hd.embed, inputs, 0);
        const bias = try sc.astype(try sc.matmul(embeddings, try sc.t2(hd.head)), .float32);
        const e = if (two) try sc.slice(embeddings, 0, 0, N) else embeddings;
        const base = try position(sc, logits, k);
        const row = try sc.add(base, if (two) try sc.slice(bias, 0, 0, N) else bias);
        const id = try sc.add(try sc.astype(try argmax(sc, row), .float32), try sc.f(@floatFromInt(part.lo)));
        const conf = try sc.matmul(try sc.concat(&.{ try position(sc, hidden, k), try sc.astype(e, .float32) }, -1), try sc.t2(hd.conf));
        const mine = try sc.concat(&.{ try sc.max(row, -1, true), try sc.expand(id, 1), conf }, -1);
        // [rank, slot, (score, id, confidence)] -> [slot, rank, 3].
        const gathered = if (chain) |*c| try c.exchange(sc, k, mine, row, base, bias, gather) else try sc.keep(try gather(mine));
        const all = try sc.transpose(try sc.reshape(gathered, &.{ ci(part.size), ci(N), 3 }), &.{ 1, 0, 2 });
        const scores = try sc.reshape(try sc.slice(all, 2, 0, 1), &.{ ci(N), ci(part.size) });
        const ids = try sc.reshape(try sc.slice(all, 2, 1, 2), &.{ ci(N), ci(part.size) });
        const picked = try sc.takeAlong(ids, try sc.expand(try argmax(sc, scores), 1), 1);
        const sure = try sc.reshape(try sc.slice(try sc.slice(all, 1, 0, 1), 2, 2, 3), &.{ ci(N), 1 });
        o.* = try sc.concat(&.{ picked, sure }, -1);
        cur = try sc.astype(try sc.reshape(picked, &.{ci(N)}), .int32);
    }
    const greedy = try sc.concat(out[0..B], -1);
    return if (chain) |*c| c.finish(sc, greedy, B) else greedy;
}

/// Compile all five positions during loading. Duplicate this rank's local
/// result so the probe can never take part in a production collective.
pub fn localGather(x: A) !A {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(std.heap.c_allocator, s);
    defer sc.deinit();
    return sc.out(try sc.concat(&.{ x, x }, 0));
}

pub fn checkedMarkov(gpa: std.mem.Allocator, m: *const Model) !?Markov {
    var k = (try Markov.init(m)) orelse return null;
    var keep = false;
    defer if (!keep) k.deinit();
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const raw = try sc.reshape(try sc.arange(0, 5 * 5120), &.{ 5, 5120 });
    const h = try sc.astype(try sc.op1(mlx.mlx_sin, try sc.astype(raw, .float32)), .bfloat16);
    const first = try sc.ints(&.{41}, &.{1});
    const ref = try pickWith(&sc, m, h, first, &localGather, null, null);
    const got = try pickWith(&sc, m, h, first, &localGather, &k, null);
    try dsv41.evalAll(&.{ ref, got });
    const want = mlx.mlx_array_data_uint8(ref) orelse return error.NoData;
    const have = mlx.mlx_array_data_uint8(got) orelse return error.NoData;
    if (!std.mem.eql(u8, want[0..40], have[0..40])) return null;
    keep = true;
    return k;
}

fn argmax(sc: *Scope, x: A) !A {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_argmax_axis(&o, x, -1, false, sc.s), &o);
}

/// A greedy step returns ids only. Exchange two f32 words per verified row instead of a vocabulary shard.
pub fn greedyHead(sc: *Scope, m: *const Model, logits: A, mask: A) !A {
    const part = &m.head_part;
    // Keep an exact index even for a head too wide to express every local id in f32.
    if (part.rows > 1 << 24) {
        const all = try dsv41.headJoin(sc, m, logits);
        const kept = if (mask.ctx == null) all else try sc.where(mask, try sc.f(-std.math.inf(f32)), all);
        return sc.astype(try argmax(sc, kept), .int32);
    }
    if (!sc.lone or !m.dec.made.best) return joinBest(sc, m, try localBest(sc, part, logits, mask));
    // Either form of a rank's best has the same words, and the ranks gather once either way.
    const best = try ends.best(sc, m.dec.ends.best, part, logits, mask) orelse return joinBest(sc, m, try localBest(sc, part, logits, mask));
    return joinOne(sc, m, best);
}

/// The draw of the host's sampler from a lone row, int32 `[1]`. It needs every logit, so the ranks' `logits` are the whole head's. Both ranks
/// take rank 0's draw, for two GPUs need not sample one row alike.
pub fn drawnHead(sc: *Scope, m: *const Model, logits: A, sampler: *const early_work.Sampler) !A {
    return drawnRows(sc, m, logits, sampler, 1);
}

/// `drawnHead` of `n` requests' rows, whose sampler draws for all of them at once: int32 `[n]`.
pub fn drawnRows(sc: *Scope, m: *const Model, logits: A, sampler: *const early_work.Sampler, n: usize) !A {
    if (comptime !early_work.samples) return error.NoSampler;
    const row = try dsv41.headJoin(sc, m, logits);
    var id: kit.abi.plugin.Array = .{};
    const v = sampler.pick(sampler.ctx, .{ .ctx = row.ctx }, &id);
    if (!v.isOk()) {
        kit.log.err("dsv41_tp: the server's sampler refused a row: {s}\n", .{v.why.slice()});
        return error.NoDraw;
    }
    const own = try sc.astype(try sc.reshape(try sc.keep(.{ .ctx = id.ctx }), &.{@intCast(n)}), .int32);
    if (m.tp.size == 1) return own;
    const gather = dsv41.clusterHooks().tp_gather orelse return error.DsvTpNotJoined;
    return sc.slice(try sc.keep(try gather(own)), 0, 0, n);
}

/// `joinBest` of a lone row.
fn joinOne(sc: *Scope, m: *const Model, best: A) !A {
    const part = &m.head_part;
    const gather = dsv41.clusterHooks().tp_gather orelse return error.DsvTpNotJoined;
    const all = try sc.keep(try gather(best));
    if (m.dec.made.token) if (try ends.token(sc, m.dec.ends.token, part, all)) |id| return id;
    return rankBest(sc, part, all);
}

/// `greedyHead` of the lone normed row `xn` without the head's product (decode/head4.zig). With `HeadPart.shares` the ranks gather once more, so then both
/// come here or neither; without it they gather the same two numbers either way. Null: not served.
pub fn shortHead(sc: *Scope, m: *const Model, st: *State, xn: A, mask: A) !?A {
    const part = &m.head_part;
    const upper = part.upper orelse return null;
    const share: ?head4.Share = if (part.shares) dsv41.clusterHooks().tp_gather orelse return error.DsvTpNotJoined else null;
    const got = try head4.pick(sc, dsv41.shortKernels(m, part), part, upper, xn, mask, share) orelse return null;
    try st.scored.add(st.gpa, got.full, share != null);
    return try joinOne(sc, m, got.best);
}

/// The ranks' own winners, `[rows, 2]` of score and local column, as the vocabulary's ids.
pub fn joinBest(sc: *Scope, m: *const Model, best: A) !A {
    const gather = dsv41.clusterHooks().tp_gather orelse return error.DsvTpNotJoined;
    return rankBest(sc, &m.head_part, try sc.keep(try gather(best)));
}

pub fn localBest(sc: *Scope, part: *const dsv41.HeadPart, logits: A, mask: A) !A {
    const n = part.hi - part.lo;
    const real = if (n == part.rows) logits else try sc.slice(logits, 1, 0, n);
    const scores = try sc.astype(real, .float32);
    const kept = if (mask.ctx == null) scores else try sc.where(try sc.slice(mask, 0, part.lo, part.hi), try sc.f(-std.math.inf(f32)), scores);
    const id = try sc.expand(try argmax(sc, kept), 1);
    return sc.concat(&.{ try sc.takeAlong(kept, id, 1), try sc.astype(id, .float32) }, 1);
}

/// Contiguous shards in increasing rank order preserve argmax's first-id rule on ties.
pub fn rankBest(sc: *Scope, part: *const dsv41.HeadPart, gathered: A) !A {
    const rows = dim(gathered, 0) / part.size;
    const shape = [_]c_int{ ci(part.size), ci(rows) };
    const pair = try sc.reshape(gathered, &.{ ci(part.size), ci(rows), 2 });
    const scores = try sc.reshape(try sc.slice(pair, 2, 0, 1), &shape);
    const ids = try sc.reshape(try sc.slice(pair, 2, 1, 2), &shape);
    const rank = try sc.reduce(mlx.mlx_argmax_axis, scores, 0, true);
    const local = try sc.astype(try sc.takeAlong(ids, rank, 0), .int32);
    const offset = try sc.mul(try sc.astype(rank, .int32), try sc.i(ci(part.rows)));
    return sc.reshape(try sc.add(local, offset), &.{ci(rows)});
}

test "dsv41_tp rows, gaps: the GPU's count, token and place are the host's for 1 to 6 rows, and the window ends there" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    const window = 128;
    const cap = window + dsv41.RING_SLACK;
    for ([_]usize{ 16, 127, 128, 129, 143, 288, 513, 5000 }) |n0| for (1..7) |rows| for (0..rows) |stop| for ([_]enum { other, open, again }{ .other, .open, .again }) |why| {
        // The picks agree up to row `stop`: there another word, or none where the draw is the host's; and again behind it.
        var best: [6]i32 = .{ 9, 2, 4, 1, 0, 5 };
        const drafts = [_]u32{ 9, 2, 4, 1, 0 };
        if (why == .open) best[stop] = -1 else if (stop + 1 < rows) best[stop] = 77;
        if (why != .again) for (best[stop + 1 .. rows]) |*b| {
            b.* = 88;
        };
        const kept = round.kept(best[0..rows], drafts[0 .. rows - 1]);
        try t.expectEqual(stop, kept);
        const free = try freeAfter(&sc, try sc.ints(best[0..rows], &.{ci(rows)}), drafts[0 .. rows - 1], n0);
        try t.expect(try free.is(@bitCast(best[kept]), n0 + 1 + kept));
        try t.expect(!try free.is(@bitCast(best[kept]), n0 + kept) and !try free.is(55, n0 + 1 + kept));
        const end = n0 + 1 + kept;
        if (end < window) continue;
        // Each slot holds the position written there last: the round's own rows too, all of them.
        var cells: [cap]i32 = @splat(-1);
        for ((n0 + rows) -| cap..n0 + rows) |p| cells[p % cap] = ci(p);
        const ring: dsv41.Ring = .{ .buf = try sc.ints(&cells, &.{ cap, 1 }), .cap = cap, .width = 1 };
        const got = try ring.readBefore(&sc, free.pos, window);
        try dsv41.evalAll(&.{got});
        for ((mlx.mlx_array_data_int32(got) orelse return error.NoData)[0..window], end - window..) |g, p| try t.expectEqual(ci(p), g);
    };
}

test "dsv41_tp solo greedy: rank-local winners agree with the full masked vocabulary, including ties and padding" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    const ranks = [_]dsv41.HeadPart{
        .{ .lin = undefined, .lo = 0, .hi = 3, .rows = 3, .size = 2 },
        .{ .lin = undefined, .lo = 3, .hi = 5, .rows = 3, .size = 2 },
    };
    const lhs = [_]f32{ -7, -7, -9, 2, 4, 4, 11, 5, 6, 8, 1, 0 };
    const rhs = [_]f32{ -8, -9, 0, 4, 4, 0, 6, 13, 0, 9, 5, 0 };
    const blocked = [_]bool{ true, false, false, false, true };
    const mask = try sc.keep(mlx.mlx_array_new_data(&blocked, &.{5}, 1, .bool_));
    for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |dtype| {
        const a = try sc.astype(try sc.keep(mlx.mlx_array_new_data(&lhs, &.{ 4, 3 }, 2, .float32)), dtype);
        const b = try sc.astype(try sc.keep(mlx.mlx_array_new_data(&rhs, &.{ 4, 3 }, 2, .float32)), dtype);
        const all = try sc.astype(try dsv41.vocabJoin(&sc, try sc.concat(&.{ a, b }, 0), 2, 5), .float32);
        for ([_]A{ none, mask }) |m| {
            const gold = if (m.ctx == null) all else try sc.where(m, try sc.f(-std.math.inf(f32)), all);
            const want = try sc.astype(try argmax(&sc, gold), .int32);
            const left = try localBest(&sc, &ranks[0], a, m);
            const right = try localBest(&sc, &ranks[1], b, m);
            try t.expectEqualSlices(c_int, &.{ 4, 2 }, mlx.getShape(right));
            const ids = try rankBest(&sc, &ranks[1], try sc.concat(&.{ left, right }, 0));
            try dsv41.evalAll(&.{ ids, want });
            try t.expectEqualSlices(i32, mlx.mlx_array_data_int32(want).?[0..4], mlx.mlx_array_data_int32(ids).?[0..4]);
        }
    }
}

test "dsv41_tp step0: no rejected row enters a short or wrapped window after settle" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const window = 128;
    const cap = window + dsv41.RING_SLACK;
    var m: Model = undefined;
    m.batch = .{};
    defer round_forms.use(round_forms.all);
    round_forms.set(&.{.step0});
    for ([_]usize{ 1, cap - 1, 2 * cap + 5 }) |n0| {
        for (1..batch.verify_rows + 1) |rows| for (1..rows + 1) |keep| {
            var sc = Scope.init(t.allocator, s);
            defer sc.deinit();
            var st: State = .{ .gpa = t.allocator, .layers = &.{}, .n = n0 + rows };
            defer st.deinit();
            st.verify = .{ .n0 = n0, .rows = rows, .pend = &.{} };
            try commitBeforeRead(&m, t.allocator, &.{&st}, &.{});
            var ring: dsv41.Ring = .{ .buf = sc.out(try sc.zeros(&.{ cap, 1 }, .int32)), .cap = cap, .width = 1 };
            defer _ = mlx.mlx_array_free(ring.buf);
            const x = try sc.reshape(try sc.arange(0, n0 + rows), &.{ -1, 1 });
            try ring.write(try sc.slice(x, 0, 0, n0), 0, s);
            try ring.write(try sc.slice(x, 0, n0, n0 + rows), n0, s);
            try st.settle(&m, keep);
            try t.expectEqual(n0 + keep, st.n);
            const lo = st.n -| window;
            const view = try ring.read(&sc, lo, st.n);
            try dsv41.evalAll(&.{view});
            for (mlx.mlx_array_data_int32(view).?[0 .. st.n - lo], lo..) |v, i| try t.expectEqual(ci(i), v);
        };
    }
}

test "dsv41_tp step0: all group widths, bit off commits the prefix, bit on commits before the read" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const t = std.testing;
    defer round_forms.use(round_forms.all);
    const s = mlx.gpuStream();
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    const d = 32;
    var eye: [d][d]f32 = @splat(@splat(0));
    for (&eye, 0..) |*row, i| row[i] = 1;
    const linear: dsv41.Lin = .{ .w = try sc.keep(mlx.mlx_array_new_data(&eye, &[_]c_int{ d, d }, 2, .float32)) };
    const norm = try sc.ones(&.{d}, .float32);
    var layers: [1]Layer = undefined;
    layers[0].wkv = linear;
    layers[0].kv_norm = norm;
    var m: Model = undefined;
    m.s = s;
    m.act = .float32;
    m.n_layers = 0;
    m.cfg = .{ .sliding_window = batch.verify_rows, .head_dim = d, .dsv4_rope_head_dim = 0, .rms_norm_eps = 1e-6 };
    m.rope_plain.fwd = norm;
    m.dspark = .{ .stages = &layers, .targets = &.{}, .block = 1, .heads = undefined };
    m.dspark.?.heads.main_proj = linear;
    m.dspark.?.heads.main_norm = norm;
    const source = comptime dsv41.patched(dsv41.KV_ROW_SOURCE, "float(l + off)", "float(off[l])");
    m.batch = .{ .kv_row = try dsv41.buildKernel("dsv41tp_kv_rows", &.{ "x", "w", "periods", "off", "eps" }, &.{"out"}, source, dsv41.FP8_HEADER) };
    defer _ = mlx.mlx_fast_metal_kernel_free(m.batch.kv_row.?);
    // Identity projections and unit RMS make each signed row its own exact FP8 reference at either product width.
    var signs: [batch.max_rows][d]f32 = undefined;
    for (&signs, 0..) |*row, i| for (row, 0..) |*x, j| {
        x.* = if ((i + 1) & (@as(usize, 1) << @intCast(j)) != 0) -1 else 1;
    };
    const main = try sc.keep(mlx.mlx_array_new_data(&signs, &[_]c_int{ batch.max_rows, d }, 2, .float32));
    const picks = try sc.arange(0, batch.max_rows);
    try dsv41.asyncEvalAll(&.{picks});
    for ([_]bool{ false, true }) |on| {
        round_forms.set(if (on) &.{.step0} else &.{});
        for (2..batch.max_rows + 1) |width| {
            var inner = Scope.init(t.allocator, s);
            defer inner.deinit();
            const n = @min(width, round.max_slots);
            var slots: [round.max_slots]State = undefined;
            var ptrs: [round.max_slots]*State = undefined;
            var ids: [round.max_slots]A = undefined;
            var keeps: [round.max_slots]u32 = undefined;
            var made: usize = 0;
            defer for (slots[0..made]) |*st| st.deinit();
            var lo: usize = 0;
            for (slots[0..n], 0..) |*st, i| {
                st.* = try dsv41.initState(&m, t.allocator);
                made += 1;
                ptrs[i] = st;
                const rows = @min(batch.verify_rows, width - lo - (n - i - 1));
                const at = st.ds[0].cap - 1 + i;
                st.verify = .{ .n0 = at, .rows = rows, .main = inner.out(try inner.slice(main, 0, lo, lo + rows)), .pend = &.{} };
                ids[i] = try inner.slice(picks, 0, lo, lo + rows);
                keeps[i] = @intCast(i % rows);
                lo += rows;
            }
            if (width == 2) {
                try commitBeforeRead(&m, t.allocator, ptrs[0..1], ids[0..1]);
                const saved = slots[1].verify.?.main;
                slots[1].verify.?.main = none;
                defer slots[1].verify.?.main = saved;
                try commitBeforeRead(&m, t.allocator, ptrs[0..n], ids[0..n]);
                try t.expect(slots[0].verify.?.main.ctx != null);
            }
            try commitBeforeRead(&m, t.allocator, ptrs[0..n], ids[0..n]);
            try dsv41.evalAll(ids[0..n]);
            for (slots[0..n]) |*st| try t.expectEqual(on, st.verify.?.main.ctx == null);
            try commitGroup(&m, t.allocator, ptrs[0..n], keeps[0..n]);
            lo = 0;
            for (slots[0..n], 0..) |*st, i| {
                const v = st.verify.?;
                try t.expect(v.main.ctx == null);
                try t.expectEqual(ci(lo), mlx.mlx_array_data_int32(ids[i]).?[0]);
                try st.settle(&m, keeps[i] + 1);
                const buf = st.ds[0].buf;
                try dsv41.evalAll(&.{buf});
                const data = mlx.mlx_array_data_float32(buf).?;
                for (0..v.rows) |k| {
                    const start = (v.n0 + k) % st.ds[0].cap * d;
                    const want: [d]f32 = if (on or k <= keeps[i]) signs[lo + k] else @splat(0);
                    try t.expectEqualSlices(f32, &want, data[start..][0..d]);
                }
                lo += v.rows;
            }
        }
    }
}

test "dsv41_tp solo commit: the kept prefix projects with the same words as one token at a time" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    var m: Model = undefined;
    m.s = s;
    m.batch = .{};
    const w: dsv41.Lin = .{ .w = try sc.astype(try sc.reshape(try sc.arange(0, 3 * 8), &.{ 3, 8 }), .float32) };
    const x = try sc.astype(try sc.reshape(try sc.arange(0, dsv41.RING_SLACK * 8), &.{ dsv41.RING_SLACK, 8 }), .float32);
    const norm = try sc.ones(&.{3}, .float32);
    m.cfg = .{ .rms_norm_eps = 1e-5 };
    m.dspark = .{ .stages = &.{}, .targets = &.{}, .block = 3, .heads = undefined };
    m.dspark.?.heads.main_proj = w;
    m.dspark.?.heads.main_norm = norm;
    var rows: [dsv41.RING_SLACK]A = undefined;
    for (&rows, 0..) |*r, k| r.* = try sc.rms(try w.apply(&sc, try sc.slice(x, 0, k, k + 1)), norm, 1e-5);
    const refs = try sc.concat(&rows, 0);
    for (2..rows.len + 1) |keep| {
        const part = try sc.slice(x, 0, 0, keep);
        const got = try commitInput(&sc, &m, part, true);
        const grouped = try commitInput(&sc, &m, part, false);
        try dsv41.evalAll(&.{ refs, got, grouped });
        const want = mlx.mlx_array_data_float32(refs).?[0 .. keep * 3];
        try t.expectEqualSlices(f32, want, mlx.mlx_array_data_float32(got).?[0 .. keep * 3]);
        for (want, 0..) |v, i| try t.expectApproxEqAbs(v, mlx.mlx_array_data_float32(grouped).?[i], 2e-6);
    }
}

test "dsv41_tp grouped DSpark: wide scores match independent windows across wraps, mixed lengths and sinks" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    var m: Model = undefined;
    m.s = s;
    m.act = .float32;
    m.cfg = .{ .head_dim = 4, .sliding_window = 5 };
    var ly: Layer = undefined;
    ly.sink = try sc.astype(try sc.ints(&.{ -2, 0, 3 }, &.{ 1, 3, 1 }), .float32);
    const N = 16;
    const H = 3;
    const D = 4;
    const cap = 8;
    var states: [N]State = undefined;
    var ptrs: [N]*State = undefined;
    var rings: [N]dsv41.Ring = undefined;
    for (&states, &rings, 0..) |*st, *ring, i| {
        const buf = try sc.op1(mlx.mlx_sin, try sc.astype(try sc.arange(i * cap * D, (i + 1) * cap * D), .float32));
        ring.* = .{ .buf = try sc.reshape(buf, &.{ cap, D }), .cap = cap, .width = D };
        st.* = .{ .gpa = t.allocator, .layers = &.{}, .ds = rings[i..][0..1], .n = 8 + i };
        ptrs[i] = st;
    }
    for ([_]usize{ 3, 4 }) |B| {
        if (B == 4) {
            for (&states, [_]usize{ 1, 1, 3, 7, 10, 9, 11, 8, 2, 2, 6, 9, 10, 13, 22, 14 }) |*st, n| st.n = n;
        }
        const data = try sc.op1(mlx.mlx_cos, try sc.astype(try sc.arange(0, N * B * H * D), .float32));
        const q = try sc.reshape(data, &.{ ci(N * B), H, D });
        const kv = try sc.reshape(try sc.slice(data, 0, 0, N * B * D), &.{ ci(N * B), D });
        const got = try groupHeads(&sc, &m, &ly, &ptrs, 0, q, kv, B);
        var refs: [N]A = undefined;
        for (&states, &refs, 0..) |*st, *ref, i| {
            const block = try blockScores(&sc, &m, &ly, try st.ds[0].read(&sc, st.n - @min(st.n, m.cfg.sliding_window), st.n), .{
                .q = try sc.slice(q, 0, i * B, (i + 1) * B),
                .kv = try sc.slice(kv, 0, i * B, (i + 1) * B),
                .qr = none,
            });
            const total = try sc.add(block.sum, try sc.op1(mlx.mlx_exp, try sc.sub(ly.sink, block.top)));
            ref.* = try sc.div(block.acc, total);
        }
        const want = try sc.concat(&refs, 0);
        try dsv41.evalAll(&.{ got, want });
        try t.expectEqualSlices(c_int, &.{ ci(N * B), H, D }, mlx.getShape(got));
        for (0..N * B * H * D) |i| try t.expectApproxEqAbs(mlx.mlx_array_data_float32(want).?[i], mlx.mlx_array_data_float32(got).?[i], 2e-6);
    }
}

test "dsv41_tp plain steps: the windows get a request's own last rows, in order and at their positions" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const window = 128;
    for ([_]usize{ 1, 5, 127, 128, 300 }) |k| {
        var sc = Scope.init(t.allocator, s);
        defer sc.deinit();
        var st: State = .{ .gpa = t.allocator, .layers = &.{}, .n = 40 };
        defer st.deinit();
        var last: A = none;
        for (0..k) |step| {
            // Three requests a step. This one changes its row, and row r of step n holds 3n + r.
            last = try sc.astype(try sc.reshape(try sc.arange(3 * step, 3 * step + 3), &.{ 3, 1 }), .float32);
            try dsv41.evalAll(&.{last});
            try st.keepLate(last, step % 3, window);
            st.n += 1;
        }
        const n: usize = @min(k, window);
        // The step's array itself, not a copy, and a request counts its own row of it.
        try t.expectEqual(mlx.mlx_array_data_float32(last), mlx.mlx_array_data_float32(st.late.items[n - 1].main));
        try t.expectEqual(n * @sizeOf(f32), dsv41.stateBytes(&st, .whole) - st.late.capacity * @sizeOf(@TypeOf(st.late.items[0])));
        const part = try latePart(&sc, &st);
        try t.expectEqual(n, part.n);
        try t.expectEqual(40 + k - n, part.p0);
        try dsv41.evalAll(&.{part.main});
        try t.expectEqualSlices(c_int, &.{ ci(n), 1 }, mlx.getShape(part.main));
        for (mlx.mlx_array_data_float32(part.main).?[0..n], k - n..) |v, step| try t.expectEqual(@as(f32, @floatFromInt(3 * step + step % 3)), v);
    }
}

test "dsv41_tp stages: narrow experts serve one to four writers up to 32 rows" {
    const t = std.testing;
    for (1..5) |writers| try t.expect(fusedStage(writers, 5 * writers));
    try t.expect(fusedStage(4, 32) and !fusedStage(5, 25) and !fusedStage(4, 33) and !fusedStage(1, 0) and !fusedStage(0, 5));
}

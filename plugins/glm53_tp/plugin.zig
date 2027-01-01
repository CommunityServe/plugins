//! glm53_tp: GLM-5.3-Flash's FP8 release served on a two-Mac tensor pair through the server's generic tensor route.
//! Each Mac holds half of every head, dense layer and expert and runs the whole forward on the same ids; the ranks meet
//! only in the collectives the host lends (`LoadCtx.distOps`). The trunk is the kit's KDA-hybrid base, the layer loop a
//! copy of the server's own GLM's (`src/glm`), the FP8 kernels ours (`src/fp8`). A load anywhere but on a two-rank tensor
//! group is refused by name, so a marked pack on one Mac fails its load rather than running on another path.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const base = kit.bases.kda_hybrid;
const Shard = kit.weights.shard.Shard;
const fp8 = @import("src/fp8/fp8_dynamic.zig");
const layers = @import("src/glm/forward.zig");
const kda = @import("src/glm/kda.zig");
const kda_tail = @import("src/glm/kda_tail.zig");
const draft = @import("src/glm/draft.zig");
const drafts = @import("src/drafts.zig");
const budget = @import("src/budget.zig");
const pack = @import("src/load.zig");
const trunk = @import("src/trunk.zig");
const Rank = @import("src/rank.zig").Rank;
const logitsOf = @import("src/rank.zig").logits;
const few_rows = @import("src/rank.zig").few_rows;
const own_pool = @import("src/own_pool.zig");
const fixture = @import("src/fixture.zig");
pub const config = @import("config.zig");

/// Shown at install and in Settings.
pub const version = "0.4.8";

pub const plugin = kit.sdk.Plugin{
    .name = "glm53_tp",
    .kind = .model,
    .claims = &config.model_types,
};

pub const table = abi.ModelTable{
    .name = abi.Str.of(plugin.name),
    .claims = &config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &bill,
    .passes = &passes,
    .load = &load,
    .unload = &unload,
    .forward = &forward,
    .release_slot = &releaseSlot,
    .cache = &.{ .layout = &layout },
    .weights = &.{ .keep_key = &keepNone },
    .spec = &.{ .native_drafter = &.{
        .step = &draftRound,
        .verify = &draftVerify,
        .finish = &draftFinish,
        .verify_group = &draftVerifyGroup,
        .finish_group = &draftFinishGroup,
        .group_width = &draftGroupWidth,
    } },
    .dist = &.{ .plan = &distPlan, .serve = &distServe, .supports_tensor = &supportsTensor, .supports_pipeline = &noPipeline, .rank_bytes = rank_hook },
};

const passes: abi.PassHooks = blk: {
    var h: abi.PassHooks = .{ .widest = &widestPass, .chunk = &passRows };
    // A server without the field empties its buffer pool between two passes.
    if (@hasField(abi.PassHooks, "keeps_pool")) h.keeps_pool = true;
    break :blk h;
};

const Verdict = abi.Verdict;
const A = mlx.mlx_array;
const gpa = std.heap.c_allocator;

pub const Model = struct {
    /// The config at this rank's widths, which the trunk points at.
    cfg: config.Config,
    rank: Rank,
    routers: []A,
    /// The round between its two halves.
    open: ?drafts.Open = null,
    /// What the requests' rounds have kept.
    book: budget.Book = .{},
    /// The guess after the last call, where that was a greedy round.
    ahead: ?drafts.Ahead = null,
    /// The pool cap to put back, null when this model did not lower it.
    pool_before: ?usize = null,

    fn free(m: *Model) void {
        m.closeOpen();
        drafts.drop(&m.ahead);
        gpa.free(m.routers);
        gpa.destroy(m);
    }

    /// Lets go of a round nobody will finish.
    fn closeOpen(m: *Model) void {
        if (m.open) |*o| o.deinit();
        m.open = null;
    }
};

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const d = ctx.distOps() orelse {
        out.* = Verdict.refuse(.unsupported, "glm53_tp: serves a two-Mac tensor pair only (--dist tensor); this load has no tensor group. Remove mlx-serve-glm53_tp.json from the pack to serve it without the plugin");
        return null;
    };
    if (d.world_size != 2 or d.rank > 1) {
        out.* = Verdict.refuse(.unsupported, "glm53_tp: serves a two-Mac tensor pair only; this tensor group is not two ranks");
        return null;
    }
    const s: mlx.mlx_stream = .{ .ctx = ctx.stream.ctx };
    if (!mlx.metalKernelsAvailable() or !mlx.streamIsGpu(s) or mlx.virtualGpu()) {
        out.* = Verdict.refuse(.unsupported, "glm53_tp: its FP8 kernels need a physical Apple GPU on both Macs");
        return null;
    }
    return loadModel(ctx, s, d.*) catch |e| {
        std.log.err("glm53_tp: load failed: {t}", .{e});
        out.* = switch (@as(anyerror, e)) {
            error.OutOfMemory => Verdict.refuse(.failed, "glm53_tp: out of memory"),
            else => Verdict.named(.failed, @errorName(e)),
        };
        return null;
    };
}

/// The model of rank `d.rank` of `d.world_size`.
pub fn loadModel(ctx: *const abi.LoadCtx, s: mlx.mlx_stream, d: abi.DistOps) !*Model {
    const io = std.Io.Threaded.global_single_threaded.io();
    const whole = config.of(ctx.parsed);
    const sh: Shard = .{ .rank = d.rank, .size = d.world_size };
    const m = try gpa.create(Model);
    m.routers = &.{};
    m.open = null;
    m.book = .{};
    m.ahead = null;
    m.pool_before = null;
    errdefer m.free();
    m.cfg = pack.rankConfig(whole, sh.size);
    const guesses = config.drafts(whole);
    m.routers = try gpa.alloc(A, m.cfg.num_hidden_layers + @intFromBool(guesses));
    @memset(m.routers, .{});
    var w = try pack.rankWeights(io, gpa, ctx.model_dir.slice(), whole, sh, s);
    defer w.deinit();
    m.rank = .{ .dist = d, .trunk = undefined, .routers = m.routers };
    if (guesses) m.rank.draft = @as(draft.Draft, undefined);
    m.rank.trunk = try trunk.bind(&m.cfg, &w, m.routers, if (m.rank.draft) |*x| x else null, s);
    errdefer trunk.free(m.rank.trunk);
    m.rank.kda_plan = try kda.planOn(m.cfg.linear_num_value_heads, s);
    m.rank.kda_tail = try kda_tail.serves(&m.cfg, s);
    // The stacked experts' sources stay in MLX's pool otherwise, at sizes no forward asks for.
    try mlx.check(mlx.mlx_clear_cache());
    m.pool_before = own_pool.lower();
    if (!@hasField(abi.PassHooks, "keeps_pool")) kit.log.warn("glm53_tp: built for a server without keeps_pool (each pass of a prompt makes its buffers anew)\n", .{});
    return m;
}

fn unload(mp: *anyopaque) callconv(.c) void {
    const m: *Model = @ptrCast(@alignCast(mp));
    const before = m.pool_before;
    trunk.free(m.rank.trunk);
    m.free();
    own_pool.restore(before);
}

/// One slot's rows or a token for each of several, the same on both ranks: the host hands each rank the same ids,
/// positions and logits mode.
fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (f.mode == .verify) return Verdict.refuse(.unsupported, "glm53_tp: prompt and decode rows only");
    if (f.caches.len == 0 or f.positions.len != f.caches.len or f.rows == 0) return Verdict.refuse(.unsupported, "glm53_tp: a forward without its slots' rows");
    if (f.caches.len > 1 and f.rows > 1) return Verdict.refuse(.unsupported, "glm53_tp: several rows for one slot only");
    if (f.media.ctx != null or f.embeds.ctx != null or f.capture_layers.len > 0) return Verdict.refuse(.unsupported, "glm53_tp: text rows only, no layer capture");
    const ops = f.cache_ops orelse return Verdict.refuse(.unsupported, "glm53_tp: a forward without cache_ops");
    drafts.drop(&m.ahead);
    (if (f.caches.len > 1) together(m, ops, f, out) else run(m, ops, f, out)) catch |e| return failed("forward", e);
    return .ok;
}

/// A greedy round: guess, read, keep what the trunk agrees with.
fn draftRound(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    out.round = drafts.step(&m.rank, &m.ahead, f) catch |e| return failed("draft round", e);
    return .ok;
}

fn draftVerify(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    return draftVerifyGroup(mp, @ptrCast(f), @ptrCast(out), 1);
}

fn draftFinish(mp: *anyopaque, accepted: u32, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    const request: u32 = if (m.open) |*o| o.requests[0] else 0;
    return draftFinishGroup(mp, @ptrCast(&request), @ptrCast(&accepted), @ptrCast(out), 1);
}

fn draftGroupWidth(_: *anyopaque) callconv(.c) u32 {
    return drafts.max_group;
}

fn draftVerifyGroup(mp: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (n == 0 or n > drafts.max_group) return Verdict.refuse(.unsupported, "glm53_tp: a draft round of too many requests");
    for (fs[0..n], 0..) |*f, i| for (fs[0..i]) |*other| {
        if (std.mem.eql(u32, f.slots.slice(), other.slots.slice())) return Verdict.refuse(.failed, "glm53_tp: a request twice in one draft round");
    };
    // Their requests are gone: the slots they were read into must not be touched.
    m.closeOpen();
    drafts.drop(&m.ahead);
    m.open = drafts.verify(&m.rank, &m.book, fs[0..n], outs[0..n]) catch |e| return failed("draft round", e);
    return .ok;
}

/// The requests come in the order their verify took them.
fn draftFinishGroup(mp: *anyopaque, requests: [*]const u32, accepted: [*]const u32, outs: [*]abi.ForwardOut, n: u32) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    const o = if (m.open) |*o| o else return Verdict.refuse(.failed, "glm53_tp: no draft round is open");
    if (n != o.n or !std.mem.eql(u32, requests[0..n], o.requests[0..n])) return Verdict.refuse(.failed, "glm53_tp: another draft round is open");
    defer m.closeOpen();
    o.close(&m.rank, accepted[0..n]) catch |e| return failed("draft round", e);
    for (outs[0..n], o.at[0..n], accepted[0..n]) |*out, at, kept| out.round.position = at + 1 + kept;
    return .ok;
}

/// A request has ended. Both ranks get the call between the same two rounds.
fn releaseSlot(mp: *anyopaque, request: u32) callconv(.c) void {
    const m: *Model = @ptrCast(@alignCast(mp));
    m.book.release(request);
}

fn failed(comptime what: []const u8, e: anyerror) Verdict {
    std.log.err("glm53_tp: the " ++ what ++ " failed: {t}", .{e});
    return Verdict.named(.failed, @errorName(e));
}

/// The call's rows, at most one prompt launch's at a time: the host adds a short rest of a prompt to its last pass.
fn run(m: *Model, ops: *const abi.CacheOps, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    var g = kit.mlx_ops.Graph.init(gpa, m.rank.trunk.s);
    defer g.deinit();
    const ids = try g.adopt(try base.host.tokenIds(f));
    const rows: c_int = @intCast(f.rows);
    const want: abi.Logits = if (f.want_hidden) .all_rows else f.logits;
    var hidden: std.ArrayList(A) = .empty;
    defer hidden.deinit(gpa);
    var filed: ?layers.Filed = null;
    defer if (filed) |*x| x.deinit();
    const wanted = kit.bases.run.promptCheckpoints(f);
    if (wanted.len > 1) return error.Glm53TpSeveralCheckpoints;
    if (wanted.len == 1) filed = try .init(@intCast(wanted[0]), m.cfg.num_hidden_layers, m.rank.trunk.s);
    const files = if (filed) |*x| x else null;
    var at: c_int = 0;
    while (at < rows) {
        const end = @min(rows, at + fp8.max_rows);
        const pos = [_]u32{f.positions.slice()[0] + @as(u32, @intCast(at))};
        const st: layers.Step = .{ .slots = .{ .ops = ops, .caches = f.caches.slice(), .positions = &pos }, .counts = &.{end - at}, .eval_every = f.eval_every, .files = files };
        const part: abi.Logits = if (end < rows and want == .last_row) .none else want;
        const span = try g.sliceAxis(ids, 1, at, end);
        // The draft layer reads every row's output.
        if (try layers.hidden(&m.rank, &st, span, if (m.rank.draft != null) .all_rows else part)) |h| {
            const output = try g.adopt(h);
            if (m.rank.draft != null) if (files) |x| try draft.rememberPast(&m.rank, st.slots, x, span, output) else try draft.remember(&m.rank, st.slots, st.counts, span, output);
            if (part != .none) try hidden.append(gpa, output);
        }
        at = end;
    }
    if (files) |x| {
        const file = ops.checkpointOp() orelse return error.Glm53TpNoCheckpoints;
        const v = file(f.caches.slice()[0], x.at, .of(x.states));
        if (!v.isOk()) return error.Glm53TpCheckpoint;
    }
    if (want == .none) return;
    const all = try g.concat(hidden.items, 1);
    if (f.want_hidden) out.hidden = .{ .ctx = g.escape(all).ctx };
    if (f.logits == .none) return;
    out.logits = .{ .ctx = (try logitsOf(&m.rank, all, f.logits == .last_row)).ctx };
}

const one_each: [few_rows]c_int = @splat(1);

/// A token for each of several slots, `few_rows` slots a launch.
fn together(m: *Model, ops: *const abi.CacheOps, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    var g = kit.mlx_ops.Graph.init(gpa, m.rank.trunk.s);
    defer g.deinit();
    const slots = f.caches.len;
    const ids = try g.reshape(try g.adopt(try base.host.tokenIds(f)), &.{ 1, -1 });
    var hidden: std.ArrayList(A) = .empty;
    defer hidden.deinit(gpa);
    var logits: std.ArrayList(A) = .empty;
    defer logits.deinit(gpa);
    var at: usize = 0;
    while (at < slots) {
        // Gathered before the next launch's sums: neither needs the other, so MLX would choose the order.
        if (logits.getLastOrNull()) |x| try kit.mlx_ops.asyncMany(&.{x});
        const end = @min(slots, at + few_rows);
        const st: layers.Step = .{ .slots = .{ .ops = ops, .caches = f.caches.slice()[at..end], .positions = f.positions.slice()[at..end] }, .counts = one_each[0 .. end - at] };
        const span = try g.sliceAxis(ids, 1, @intCast(at), @intCast(end));
        const output = try g.adopt((try layers.hidden(&m.rank, &st, span, .all_rows)).?);
        if (m.rank.draft != null) try draft.remember(&m.rank, st.slots, st.counts, span, output);
        try hidden.append(gpa, output);
        if (f.logits != .none) try logits.append(gpa, try g.adopt(try logitsOf(&m.rank, output, false)));
        at = end;
    }
    if (f.want_hidden) out.hidden = .{ .ctx = g.escape(try g.concat(hidden.items, 1)).ctx };
    if (f.logits != .none) out.logits = .{ .ctx = g.escape(try g.concat(logits.items, 0)).ctx };
}

/// KDA layers keep a recurrent state; every fourth layer caches one latent row `k` and the indexer's key and pool gate
/// `v` a token, unrotated and whole on each rank.
fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    _ = span;
    const c = config.of(p);
    const n = @min(c.num_hidden_layers, cap);
    for (out[0..n], 0..) |*l, li| l.* = if (c.isLinearLayer(@intCast(li)))
        .{ .kind = .linear }
    else
        .{ .kind = .full, .nope = true, .kv_heads = 1, .k_dim = c.dsa_kv_lora_rank, .v_dim = 2 * c.dsa_index_head_dim };
    return n;
}

/// A rank's own bytes: the caches are whole on each, the draft layer's among them, and the recurrent state is its half of
/// the heads.
fn bill(p: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    const c = config.of(p);
    out.* = .{
        .kv_per_token = @as(u64, c.attnLayerCount() + @intFromBool(config.drafts(c))) * (c.dsa_kv_lora_rank + 2 * c.dsa_index_head_dim) * 2,
        .ssm_checkpoint = pack.rankConfig(c, 2).ssmCheckpointBytes(4),
        .prefill_bytes = &promptBytes,
    };
}

/// A rank's bytes beside the weights in a pass of `chunk` rows into a cache of `seq` tokens: the caches, the state before
/// and after, the stream around a sublayer, a query's picked tokens and pool scores, and the experts' slots, the widest
/// rows of a layer. Those count twice: one span's sum is on the wire while the other's kernels run. A draft round needs
/// the state after each of its rows instead, never at the same time.
fn promptBytes(p: *const abi.Parsed, seq: u64, chunk: u32, _: u8, _: u64) callconv(.c) u64 {
    const c = config.of(p);
    var own: abi.Bill = .{};
    bill(p, &.{}, &own);
    const width: u64 = c.hidden_size;
    const stream = 2 * c.dsv4_hc_mult * width * 2;
    const picked = 4 * @min(seq, @as(u64, c.dsa_index_topk) + c.dsa_index_kpool - 1);
    const scores = 4 * (seq / c.dsa_index_kpool);
    // A slot's middle row in BF16 and in FP8, then its output in F32.
    const slots = @as(u64, c.num_experts_per_tok) * (3 * @as(u64, c.moe_intermediate_size) / 2 + 4 * width);
    const kept = seq * own.kv_per_token + 2 * own.ssm_checkpoint;
    const pass = @min(seq, chunk) * (stream + picked + scores + 2 * slots);
    const round = if (config.drafts(c)) few_rows * own.ssm_checkpoint else 0;
    return (kept + @max(pass, round) + kit.bill.prefill.PREFILL_RUNTIME_FLOOR_BYTES) * 5 / 4;
}

/// A pass fills one prompt launch: the ranks run dry between two passes, and a wider one is cut into launches anyway.
/// Left to the host, a model of experts gets half of that, whatever `--prefill-chunk` says.
fn widestPass(p: *const abi.Parsed, room: u64, context: u64, explicit: u32, ladder: u32) callconv(.c) u32 {
    var rows: u32 = if (explicit != 0) @min(explicit, fp8.max_rows) else fp8.max_rows;
    while (rows > ladder and promptBytes(p, context, rows, 0, 0) > room) rows /= 2;
    return rows;
}

fn passRows(_: *const abi.Parsed, _: u64, widest: u32) callconv(.c) u32 {
    return widest;
}

/// The plugin reads the pack and cuts its half itself, so the engine keeps none.
fn keepNone(_: *const abi.Parsed, _: abi.Str) callconv(.c) bool {
    return false;
}

const RankHook = @typeInfo(@FieldType(abi.DistHooks, "rank_bytes")).optional.child;

/// In the order this kit's server calls it: mlx-serve's own, or the one without settings of the fork's releases up to `mac-20261226`.
/// The server cannot tell them apart when it loads the library, so a kit with any other order must not compile.
const rank_hook: RankHook = switch (RankHook) {
    *const @TypeOf(rankBytes) => &rankBytes,
    *const @TypeOf(rankBytesWithoutSettings) => &rankBytesWithoutSettings,
    else => @compileError("glm53_tp: this kit's DistHooks.rank_bytes takes its arguments in an order the plugin does not know"),
};

/// What a rank holds of the pack, whole or cut for it already; both ranks hold the same.
pub fn rankBytes(p: *const abi.Parsed, model_dir: abi.Str, _: abi.Str, _: u32, size: u32, out: *u64) callconv(.c) Verdict {
    const io = std.Io.Threaded.global_single_threaded.io();
    out.* = pack.residentBytes(io, gpa, model_dir.slice(), config.of(p), size) catch |e| return Verdict.named(.failed, @errorName(e));
    return .ok;
}

fn rankBytesWithoutSettings(p: *const abi.Parsed, model_dir: abi.Str, rank: u32, size: u32, out: *u64) callconv(.c) Verdict {
    return rankBytes(p, model_dir, .of("{}"), rank, size, out);
}

fn distPlan(_: *const abi.Parsed, _: u32, _: [*]abi.LayerSpan, _: u32) callconv(.c) u32 {
    return 0;
}

fn distServe(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) Verdict {
    return Verdict.refuse(.unsupported, "glm53_tp: a tensor pair only, never a layer split");
}

fn supportsTensor(p: *const abi.Parsed, hosts: u32) callconv(.c) bool {
    return hosts == 2 and pack.splits(config.of(p), hosts);
}

fn noPipeline(_: *const abi.Parsed, _: u32) callconv(.c) bool {
    return false;
}

/// The tiny FP8 pack, marked for a pair. The suite's load has no tensor group, so the load refuses it as unsupported,
/// by name.
pub fn conformanceFixture(a: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    return .{ .files = try fixture.files(a) };
}

// ── tests ──

const testing = std.testing;

fn noCollective(_: ?*anyopaque, _: abi.Array, _: *abi.Array) callconv(.c) Verdict {
    return Verdict.refuse(.failed, "no collective in a test");
}

/// The tiny pack's `load` on `dist`, which must refuse it as unsupported, naming `why`, before it reads the pack.
fn expectRefused(dist: ?*const abi.DistOps, why: []const u8) !void {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{ .{ .name = "config.json", .bytes = fixture.config_json }, .{ .name = config.marker, .bytes = "{}" } } };
    const dir = mem.packDir();
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&dir, .of(fixture.config_json), .{}, null, false, &p).isOk());
    defer config.freeParsed(&p);
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var v: Verdict = .ok;
    try testing.expect(load(&.{ .model_dir = .of("/nonexistent"), .dir = &dir, .parsed = &p, .stream = .{ .ctx = s.ctx }, .dist = dist }, &v) == null);
    try testing.expectEqual(Verdict.Code.unsupported, v.code);
    try testing.expect(std.mem.indexOf(u8, v.why.slice(), why) != null);
}

test "glm53_tp: a load without a tensor group is refused by name" {
    try expectRefused(null, "two-Mac tensor pair only (--dist tensor)");
}

test "glm53_tp: a load on a group of three ranks is refused by name" {
    try expectRefused(&.{ .world_size = 3, .all_sum = &noCollective, .all_gather = &noCollective }, "not two ranks");
}

test "glm53_tp: a rank without a physical Apple GPU is refused by name" {
    if (mlx.metalKernelsAvailable() and !mlx.noGpuBackend() and !mlx.virtualGpu()) return error.SkipZigTest;
    try expectRefused(&.{ .world_size = 2, .all_sum = &noCollective, .all_gather = &noCollective }, "physical Apple GPU");
}

test "glm53_tp: a pack splits across exactly two ranks, in whole scale blocks, and never by layers" {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = fixture.config_json }} };
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&mem.packDir(), .of(fixture.config_json), .{}, null, true, &p).isOk());
    defer config.freeParsed(&p);
    const d = table.dist.?;
    try testing.expect(d.supportsTensor(&p, 2));
    try testing.expect(!d.supportsTensor(&p, 3) and !d.supportsTensor(&p, 4));
    try testing.expect(!d.supportsPipeline(&p, 2));
    // An expert one block wide has no half.
    @constCast(config.of(&p)).moe_intermediate_size = 128;
    try testing.expect(!d.supportsTensor(&p, 2));
}

test "glm53_tp: a prompt pass fills one launch, or takes the launch flag's rows, or what the memory holds" {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = fixture.config_json }} };
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&mem.packDir(), .of(fixture.config_json), .{}, null, true, &p).isOk());
    defer config.freeParsed(&p);
    const hooks = table.passHooks().?;
    if (@hasField(abi.PassHooks, "keeps_pool")) try testing.expect(hooks.keepsPool());
    var b: abi.Bill = .{};
    table.bill(&p, &.{}, &b);
    const room = b.prefill_bytes.?(&p, 65536, 8192, 0, 0);
    for ([_][4]u64{
        // budget, --prefill-chunk, the host's ladder, the pass
        .{ room, 0, 2048, 8192 },     .{ 2 * room, 16384, 2048, 8192 }, .{ room, 1024, 8192, 1024 },
        .{ room - 1, 0, 2048, 4096 }, .{ 0, 0, 2048, 2048 },            .{ 0, 0, 8192, 8192 },
    }) |x| {
        const rows = hooks.widest(&p, x[0], 65536, @intCast(x[1]), @intCast(x[2]));
        try testing.expectEqual(x[3], rows);
        try testing.expectEqual(rows, hooks.chunk(&p, 100_000, rows));
    }
}

test "glm53_tp: the bills of a group's requests hold the states its round files" {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = fixture.config_json }} };
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&mem.packDir(), .of(fixture.config_json), .{}, null, true, &p).isOk());
    defer config.freeParsed(&p);
    // The release's recurrent layers.
    const c = @constCast(config.of(&p));
    c.num_hidden_layers = 45;
    c.linear_num_key_heads = 64;
    c.linear_num_value_heads = 64;
    var b: abi.Bill = .{};
    table.bill(&p, &.{}, &b);
    const each = b.prefill_bytes.?(&p, 100, 8192, 0, 0);
    for (1..budget.max_requests + 1) |n| {
        // The states before and after beside the round's.
        const states = budget.limit(n) + 2 * n;
        try testing.expect(n * each >= states * b.ssm_checkpoint);
    }
}

test "glm53_tp: the host takes this plugin's manifest" {
    const m = kit.dylib.Manifest(@This(), "pin").value;
    try testing.expect(kit.abi.dylib.negotiate(&m, "pin").isOk());
}

test {
    _ = config;
    _ = @import("src/load.zig");
    _ = @import("src/pair_test.zig");
    _ = @import("src/drafts.zig");
    _ = budget;
    _ = @import("src/glm/contract.zig");
    _ = @import("src/glm/router.zig");
    _ = @import("src/glm/one_row_contract.zig");
    _ = @import("src/glm/rows.zig");
    _ = @import("src/glm/bf16_rows_contract.zig");
    _ = @import("src/glm/joined_contract.zig");
    _ = @import("src/glm/sparse_contract.zig");
    _ = @import("src/glm/kda_tail_contract.zig");
    _ = @import("src/glm/prefetch.zig");
    _ = @import("src/glm/kda.zig");
    _ = @import("src/fp8/contract.zig");
    _ = @import("src/fp8/plan.zig");
    _ = @import("src/fp8/split_test.zig");
    _ = own_pool;
}

//! Hy4.1-flash's text model (`hy_v4_flash`) as an outside plugin, whole or as one rank of a tensor pair.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const run = kit.bases.run;
const trunk = @import("src/trunk.zig");
const bill = @import("src/bill.zig");
const drafter = @import("src/drafter.zig");
const rounds = @import("src/rounds.zig");
const weights = @import("src/weights.zig");
const launch = @import("src/fast/launch.zig");
const start = @import("src/start.zig");
const forms = @import("src/forms.zig");
const latent_sum = @import("src/latent_sum.zig");
const read_once = @import("src/read_once.zig");
const trial = @import("src/trial.zig");
const pass_trace = @import("src/pass_trace.zig");
const waits = @import("src/fast/waits.zig");
const fast = @import("src/fast/fast.zig");
const decode_rows = fast.experts.decode_rows;
pub const config = @import("config.zig");

/// Shown at install and in Settings.
pub const version = "0.4.3";

pub const plugin = kit.sdk.Plugin{
    .name = "hy41_tp",
    .kind = .model,
    .claims = &config.model_types,
};

pub const table: abi.ModelTable = .{
    .name = .of(plugin.name),
    .claims = &config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &bill.bill,
    .passes = &passes,
    .load = &load,
    .unload = &unload,
    .forward = &forward,
    .release_slot = &releaseSlot,
    .spec = &.{ .native_drafter = &rounds.Hooks(roundsOf).table },
    .cache = &.{ .layout = &config.layout },
    .weights = &.{ .keep_key = &keepNone },
    .dist = &.{ .plan = &noPlan, .serve = &noStage, .supports_tensor = &supportsTensor, .supports_pipeline = &noPipeline, .rank_bytes = rank_hook },
};

const passes: abi.PassHooks = blk: {
    var h: abi.PassHooks = .{ .widest = &bill.widestPass, .chunk = &bill.passRows };
    // mlx-serve main has no such field: there the server empties its buffer pool between two passes.
    if (@hasField(abi.PassHooks, "keeps_pool")) h.keeps_pool = true;
    break :blk h;
};

const gpa = std.heap.c_allocator;

/// More than one layer's launches bind, in MLX's unit of 2^20 numbers. By its own limit MLX ends a command buffer behind each launch that
/// binds a whole bank of experts; by this one only the forward does, which hands over every layer.
pub const buffer_mb = 1024;

pub const Model = struct {
    base: run.Model(trunk.Trunk),
    weights: kit.mlx_ops.Graph,
    arena: std.heap.ArenaAllocator,
    rounds: ?rounds.Rounds = null,
    split: kit.host.BufferSplit = .{},
    /// Whether both ranks reported their draw readiness and trial participation.
    asked: bool = false,
    trace_prompts: bool = false,
    draw_ready: bool = false,
    /// The bytes that this rank has room for to add latent rows, until the first forward: 0 where it has none, or not the pack for it.
    latent: u64 = 0,

    /// Which way the experts are read, for either pack, as the calls themselves choose it; for a pack without loss also what the 4-bit one has
    /// and it has not. Behind `makeTexts`, which finds out whether Metal takes the texts.
    fn sayExperts(m: *Model) void {
        const w = &m.base.weights;
        const e = for (w.layers) |*x| switch (x.mlp) {
            .dense => {},
            .experts => |*e| break e,
        } else return;
        const ready = launch.ready(m.base.s);
        var own: [256]u8 = undefined;
        var each: [256]u8 = undefined;
        const once = read_once.most(w.cfg, e);
        kit.log.info("hy41_tp: the experts' launches by the rows of one request: {s}; with a row for each request: {s}; two halves of a prompt read them {s} up to {d} rows\n", .{
            e.ways(w.cfg.swiglu_limit, ready, false, fast.experts.max_rows, &own) catch |err| @errorName(err),
            e.ways(w.cfg.swiglu_limit, ready, true, fast.experts.decode_rows, &each) catch |err| @errorName(err),
            if (once > 0) "in one launch" else "each for itself",
            if (once > 0) once else @as(c_int, fast.experts.max_rows),
        });
        if (e.lossless != null) kit.log.info("hy41_tp: not on this pack: vectors for 5 rows of one request, latent rows on the link for a prompt of 385 to 959 (1.1 GB more a Mac); the trial's bf16_head changes nothing\n", .{});
    }

    /// Has Metal compile the kernels that one row's step launches with its lengths as constants: here, and in no reply. Where it cannot, such steps keep
    /// the launches that more rows take.
    fn makeTexts(m: *Model) void {
        if (!launch.ready(m.base.s)) return;
        const w = &m.base.weights;
        const from = kit.util.io_util.nowMsMonotonic(std.Io.Threaded.global_single_threaded.io());
        var g: kit.mlx_ops.Graph = .init(gpa, m.base.s);
        defer g.deinit();
        var made: usize = 0;
        fast.attn.short_rows_ready = true;
        for (w.layers) |*x| {
            const a = &x.attention;
            // A BF16 matrix once `fast.attn` says that its `makeRow` takes one: today's would launch with scales that such a matrix has not.
            if (a.kv_b.bits != 8 and !(a.kv_b.bits == 0 and @hasDecl(fast.attn, "makes_bf16"))) continue;
            const n = fast.attn.makeRow(&g, a.kv_b.codes(), a.sinks) catch |err| no: {
                fast.attn.short_rows_ready = false;
                break :no left("the attention's output", err);
            };
            made += n;
            if (n > 0 or !fast.attn.short_rows_ready) break;
        }
        fast.five.query_wide_ready = true;
        for (w.layers) |*x| {
            const a = &x.attention;
            if (a.q_b.bits != 8 and !(a.q_b.bits == 0 and @hasDecl(fast.five, "makes_bf16"))) continue;
            const n = fast.five.makeRow(&g, a.q_norm, a.q_b.codes()) catch |err| no: {
                fast.five.query_wide_ready = false;
                break :no left("the query", err);
            };
            made += n;
            if (n > 0 or !fast.five.query_wide_ready) break;
        }
        fast.experts.down_row_ready = true;
        var seen: fast.experts.RowForms = .{};
        for (w.layers) |*x| switch (x.mlp) {
            .dense => {},
            .experts => |*e| if (e.gate_up.bits != 0) {
                const bank = e.codes(w.cfg.swiglu_limit);
                if (!seen.isNew(&bank)) continue;
                made += fast.experts.makeRow(&g, &bank) catch |err| {
                    fast.experts.down_row_ready = false;
                    _ = left("the experts' second product", err);
                    break;
                };
            },
        };
        var seen12: fast.expert12.Forms = .{};
        for (w.layers) |*x| switch (x.mlp) {
            .dense => {},
            .experts => |*e| if (e.lossless) |*banks| {
                made += fast.expert12.make(&g, banks, w.cfg.swiglu_limit, &seen12) catch |err| {
                    fast.expert12.usable = false;
                    kit.log.err("hy41_tp: the experts' kernels for 12 bits could not be made ({t}): MLX unpacks the experts for every pass, right and many times slower\n", .{err});
                    break;
                };
            },
        };
        for (w.layers) |*x| switch (x.mlp) {
            .dense => {},
            .experts => |*e| if (e.narrow) |narrow| {
                made += fast.experts.makeRoute(&g, narrow, e.bias) catch |err| left("the router of a few rows", err);
                break;
            },
        };
        w.head.warmHead(&g) catch |err| kit.log.warn("hy41_tp: BF16 vocabulary head warm-up failed ({t})\n", .{err});
        if (m.rounds) |*r| {
            made += r.makeChain(&g) catch |err| left("the drafter's picks", err);
        }
        if (m.rounds) |*r| made += r.makePick(&g) catch |err| no: {
            kit.log.info("hy41_tp: the pick's kernels could not be made ({t}): the first greedy reply compiles them\n", .{err});
            break :no 0;
        };
        kit.log.info("hy41_tp: {d} kernels for one row made in {d} ms\n", .{ made, kit.util.io_util.nowMsMonotonic(std.Io.Threaded.global_single_threaded.io()) - from });
    }

    fn left(what: []const u8, err: anyerror) usize {
        kit.log.info("hy41_tp: one row's kernel for {s} could not be made ({t}): it takes the one of more rows\n", .{ what, err });
        return 0;
    }

    /// From here on the model drafts with `d`.
    pub fn draftWith(m: *Model, d: drafter.Drafter) !void {
        const w = &m.base.weights;
        const picks = try m.arena.allocator().alloc(?mlx.mlx_array, d.facts.targets.len);
        @memset(picks, null);
        m.rounds = .{
            .a = gpa,
            .s = m.base.s,
            .shared = &m.base.shared,
            .d = d,
            .t = .{ .cfg = w.cfg, .embed = w.embed, .head = w.head, .turns = w.turns, .tp = m.base.tp },
            .model = m,
            .forward = &forward,
            .side = .{ .layers = d.facts.targets, .picks = picks },
            .trace = .init(),
        };
        for (w.layers) |*l| switch (l.mlp) {
            .experts => |*e| if (e.gate_up.bits != 0 and !fast.experts.anyRows(e.gate_up.bits, w.cfg.swiglu_limit)) {
                m.rounds.?.most = decode_rows;
            },
            .dense => {},
        };
        w.side = &m.rounds.?.side;
    }
};

fn roundsOf(mp: *anyopaque) ?*rounds.Rounds {
    const m: *Model = @ptrCast(@alignCast(mp));
    return if (m.rounds) |*r| r else null;
}

fn releaseSlot(mp: *anyopaque, slot: u32) callconv(.c) void {
    if (roundsOf(mp)) |r| r.release(slot);
    forms.tell(slot);
}

/// The load reads the pack itself: the engine would hold every tensor whole until it is done.
fn keepNone(_: *const abi.Parsed, _: abi.Str) callconv(.c) bool {
    return false;
}

fn supportsTensor(p: *const abi.Parsed, hosts: u32) callconv(.c) bool {
    return hosts == 2 and config.splits(config.of(p));
}

const RankHook = @typeInfo(@FieldType(abi.DistHooks, "rank_bytes")).optional.child;

/// In the order this kit's server calls it: mlx-serve's own, or the one without settings of the releases of github.com/thoro/mlx-serve.
/// The server cannot tell them apart when it loads the library, so a kit with any other order must not compile.
const rank_hook: RankHook = switch (RankHook) {
    *const @TypeOf(rankBytes) => &rankBytes,
    *const @TypeOf(rankBytesWithoutSettings) => &rankBytesWithoutSettings,
    else => @compileError("hy41_tp: this kit's DistHooks.rank_bytes takes its arguments in an order the plugin does not know"),
};

pub fn rankBytes(p: *const abi.Parsed, model_dir: abi.Str, _: abi.Str, rank: u32, _: u32, out: *u64) callconv(.c) abi.Verdict {
    out.* = bill.rankBytes(std.Io.Threaded.global_single_threaded.io(), gpa, model_dir.slice(), p, rank) catch |e| return .named(.failed, @errorName(e));
    return .ok;
}

fn rankBytesWithoutSettings(p: *const abi.Parsed, model_dir: abi.Str, rank: u32, size: u32, out: *u64) callconv(.c) abi.Verdict {
    return rankBytes(p, model_dir, .of("{}"), rank, size, out);
}

fn noPipeline(_: *const abi.Parsed, _: u32) callconv(.c) bool {
    return false;
}

fn noPlan(_: *const abi.Parsed, _: u32, _: [*]abi.LayerSpan, _: u32) callconv(.c) u32 {
    return 0;
}

fn noStage(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) abi.Verdict {
    return .refuse(.unsupported, "hy41_tp: no layer split");
}

fn load(ctx: *const abi.LoadCtx, out: *abi.Verdict) callconv(.c) ?*anyopaque {
    return loadModel(ctx) catch |e| {
        out.* = .named(.failed, @errorName(e));
        return null;
    };
}

fn loadModel(ctx: *const abi.LoadCtx) !*Model {
    const c = config.of(ctx.parsed);
    const s: mlx.mlx_stream = .{ .ctx = ctx.stream.ctx };
    const m = try gpa.create(Model);
    m.* = .{
        .base = .{ .weights = undefined, .shared = .init(c.rms_norm_eps, c.rms_norm_eps), .a = gpa, .s = s },
        .weights = .init(gpa, s),
        .arena = .init(gpa),
    };
    errdefer unload(m);
    m.split = .of(ctx.host, buffer_mb);
    m.base.tp = try .fromLoadCtx(ctx);
    m.trace_prompts = m.base.tp.rank == 0 and pass_trace.wanted();
    if (m.base.tp.active() and !supportsTensor(ctx.parsed, m.base.tp.world_size)) return error.DistShardUneven;
    // Estimate before reading the tensors. Still exchange the load word on a header error
    // so the other rank can finish its vote.
    const plan = bill.held(std.Io.Threaded.global_single_threaded.io(), gpa, ctx.model_dir.slice(), ctx.parsed, if (m.base.tp.active()) m.base.tp.rank else null);
    var copies: bill.Copies = if (plan) |h| .here(ctx.parsed, &h) else |_| .{ .blocks = .no_room, .head = .unused };
    if (copies.bf16 == .on and !(bill.matrix_unit orelse launch.ready(s))) copies.bf16 = .no_matrix_unit;
    // Before reading any weights: a rank that failed midway through loading would no longer answer.
    if (m.base.tp.active()) {
        var g = m.weights.scope();
        defer g.deinit();
        const local = loadWord(fast.experts.oneExperts(), config.kind(ctx.parsed)) | (if (copies.bf16 == .on) expand_flag else 0);
        const all = try weights.exchanged(&g, m.base.tp, try g.fromSlice(i32, &.{local}, &.{1}));
        try kit.mlx_ops.eval(all);
        const flags = mlx.mlx_array_data_int32(all) orelse return error.NoData;
        if (mlx.mlx_array_size(all) != 2) return error.HY41TP_PluginBuild_Mismatch;
        for (flags[0..2]) |word| {
            const diff = word ^ local;
            if (diff & ~(expand_flag | kind_flag | one_flag) != 0) return error.HY41TP_PluginBuild_Mismatch;
            if (diff & kind_flag != 0) return error.HY41_PACK_KIND_Mismatch;
            if (diff & one_flag != 0) return error.HY41TP_ONE_EXPERTS_Mismatch;
            if (word & expand_flag == 0 and copies.bf16 == .on) copies.bf16 = .peer;
        }
    }
    const held = try plan;
    forms.agreed = false;
    forms.draw_ready = false;
    fast.expert12.load();
    read_once.joined12 = 0;
    var pack = try kit.weights.load.loadWeightsOpt(std.Io.Threaded.global_single_threaded.io(), gpa, ctx.model_dir.slice(), .{ .shard_experts = true, .nocache = true });
    defer pack.deinit();
    const a = m.arena.allocator();
    const r: weights.Reader = .{ .g = &m.weights, .src = &pack, .cfg = c, .tp = m.base.tp, .blocks = copies.blocks == .on, .blocks_only = copies.blocks == .only, .lossless = held.lossless };
    m.base.weights = try trunk.load(a, &r, config.silent(ctx.parsed));
    // draftWith inherits this very same rank-local head.
    if (copies.bf16 == .on) try m.base.weights.head.expandHead(&m.weights);
    if (config.drafter(ctx.parsed)) |f| try m.draftWith(try .read(a, &r, f));
    const nowMs = kit.util.io_util.nowMsMonotonic;
    const io = std.Io.Threaded.global_single_threaded.io();
    var ms: i64 = 0;
    if (m.rounds) |*x| if (copies.head == .on) {
        const head = m.base.weights.head.codes();
        // The file's reading does not count.
        try kit.mlx_ops.eval(head.w);
        ms = nowMs(io);
        x.t.upper = try .of(&m.weights, head);
        ms = nowMs(io) - ms;
        if (x.t.upper == null) copies.head = .no_bound;
    };
    const ceiling = kit.system.deviceWorkingSet();
    bill.copied.store(copies.given(c, &held, ceiling), .monotonic);
    if (copies.latent == .on) m.latent = held.latent;
    launch.warms = true;
    // The wholes that halves were cut from stay in MLX's pool otherwise, at sizes no forward asks for.
    try mlx.check(mlx.mlx_clear_cache());
    kit.log.info("hy41_tp: kernels {s}; drafter {s}\n", .{ if (launch.ready(s)) "on" else "off, no GPU with a matrix unit", config.draftState(ctx.parsed) });
    if (start.without.len > 0) kit.log.warn("hy41_tp: built for a server without {s}\n", .{start.without});
    m.makeTexts();
    if (m.base.tp.active()) {
        if (m.rounds) |*x| {
            var g = m.weights.scope();
            defer g.deinit();
            const before = nowMs(io);
            m.draw_ready = @import("src/drawn.zig").warm(&g, kit.mlx_ops.shape(x.t.head.w)[0], x.d.facts.block) catch |err| no: {
                kit.log.warn("hy41_tp: fused draw unavailable ({t}), using the MLX graph\n", .{err});
                break :no false;
            };
            if (m.draw_ready) kit.log.info("hy41_tp: fused draw kernels made in {d} ms\n", .{nowMs(io) - before});
        }
    }
    if (m.base.tp.active()) {
        kit.log.info("hy41_tp: one row's launches that ring and wait for the link themselves: {s}\n", .{if (waits.counts() != null) "on" else "off, this server's MLX has none"});
    }
    kit.log.info("hy41_tp: pack {t}\n", .{config.kind(ctx.parsed)});
    if (held.lossless) {
        kit.log.info("hy41_tp: experts once, at 12 bits without loss, {d} MB; the other matrices as the release has them\n", .{held.experts >> 20});
        kit.log.info("hy41_tp: the bill: {d} MB of weights and {d} MB for two chats of 1M tokens, a pass and kept prompts, of {d} MB that the GPU may hold\n", .{ held.all >> 20, bill.beside(c) >> 20, ceiling >> 20 });
    } else if (fast.experts.oneExperts()) {
        kit.log.info("hy41_tp: experts once, as {s} ({t}), {d} MB\n", .{ if (r.blocks_only) "blocks" else "rows", copies.blocks, held.experts >> 20 });
    } else kit.log.info("hy41_tp: HY41TP_ONE_EXPERTS=0, experts a second time in blocks: {t}, {d} MB\n", .{ copies.blocks, if (copies.blocks == .on) held.experts >> 20 else 0 });
    m.sayExperts();
    if (fast.keys.held > 0) kit.log.info("hy41_tp: the rows of {d} layers' kv_b that make keys a second time in BF16\n", .{fast.keys.held});
    fast.keys.held = 0;
    if (copies.head == .on) {
        kit.log.info("hy41_tp: the head a second time in 4 bits: on, {d} MB, made in {d} ms\n", .{ held.head / 1_000_000, ms });
    } else kit.log.info("hy41_tp: the head a second time in 4 bits: {t}, every token comes from the whole head\n", .{copies.head});
    if (copies.latent != .unused and !held.lossless) kit.log.info("hy41_tp: the shared expert whole, for a prompt's sums of latent rows: {t}, {d} MB\n", .{ copies.latent, m.latent / 1_000_000 });
    if (m.base.weights.head.bits == 0 and kit.mlx_ops.dtype(m.base.weights.head.w) == .bfloat16) {
        kit.log.info("hy41_tp: BF16 vocabulary head from pack, +0 MB\n", .{});
    } else kit.log.info("hy41_tp: BF16 vocabulary head beside codes (trial bit 6): {t}, +{d} MB\n", .{ copies.bf16, if (copies.bf16 == .on) held.expanded / 1_000_000 else 0 });
    return m;
}

// The one-word load exchange carries a tag, 28 bits of build identity, the pack's
// kind, a layout bit and one vote. Both votes must be set to reserve the expanded head.
const one_flag: i32 = 1 << 0;
const kind_flag: i32 = 1 << 1;
const expand_flag: i32 = 1 << 30;

pub fn loadWord(one: bool, kind: config.Kind) i32 {
    comptime std.debug.assert(std.enums.values(config.Kind).len == 2);
    const tag: u32 = ((@import("hy41_build").identity << 2) & 0x3ffffffc) | 0x80000000;
    return @as(i32, @bitCast(tag)) | (if (one) one_flag else 0) | (if (kind == .lossless) kind_flag else 0);
}

/// Only ask about the draw kernels after both loads succeeded. Makes what both ranks have room for from the halves they hold.
pub fn agree(m: *Model) !void {
    var both = trial.wanted();
    // With what the ranks agreed on by then.
    defer trial.load(both);
    if (!m.base.tp.active()) {
        m.asked = true;
        return;
    }
    const ready = 1;
    const listens = 2;
    const latent = 4;
    const local: i32 = (if (m.draw_ready) @as(i32, ready) else 0) | (if (both) @as(i32, listens) else 0) | (if (m.latent > 0) @as(i32, latent) else 0);
    const common = try weights.common(&m.weights, m.base.tp, local);
    // The other rank has its answer, too: a second question would find nobody.
    m.asked = true;
    forms.agreed = true;
    forms.draw_ready = common & ready != 0;
    both = common & listens != 0;
    if (common & latent != 0) {
        if (try latent_sum.hold(m.arena.allocator(), &m.weights, m.base.tp, &m.base.weights)) |wholes| m.base.weights.wholes = wholes;
        try mlx.check(mlx.mlx_clear_cache());
    }
    if (m.latent > 0 and m.base.weights.wholes.len == 0) {
        kit.log.info("hy41_tp: no sums of latent rows, one of the Macs has no room for them\n", .{});
        _ = bill.copied.fetchSub(m.latent, .monotonic);
        m.latent = 0;
    }
}

fn unload(mp: *anyopaque) callconv(.c) void {
    const m: *Model = @ptrCast(@alignCast(mp));
    m.split.follow(false);
    bill.copied.store(0, .monotonic);
    if (m.rounds) |*r| r.deinit();
    // The kit's products keep each matrix's scales alive, and a copy of them.
    kit.blocks.qmm.lane_qmm.release(@intFromPtr(m));
    m.weights.deinit();
    m.arena.deinit();
    m.base.shared.deinit();
    gpa.destroy(m);
}

fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    var head: pass_trace.Head = undefined;
    const probe = head.begin(m.trace_prompts and f.mode == .prefill, if (f.cache_ops) |ops| pass_trace.from(ops) else null);
    if (!m.asked) agree(m) catch |e| return .named(.failed, @errorName(e));
    // Whatever comes in place of the step that was begun needs its caches at rest.
    if (m.rounds) |*r| if (r.side.make == null and r.side.take == null) r.let(f.slots.slice());
    // A round's call has room for its longest block in each request.
    const counts = if (m.base.weights.side) |side| side.counts else &.{};
    if (m.rounds) |*r| if (r.side.make == null and counts.len == 0) r.sent(f);
    var rows: usize = if (counts.len > 0) 0 else f.rows * @max(f.slots.len, 1);
    for (counts) |n| rows += n;
    if (counts.len == 0) _ = trial.pass(if (f.mode != .batched_rows) f.tokens.slice() else &.{}, if (f.positions.len > 0) f.positions.slice()[0] else 1, rows);
    // Not for a prompt: a command buffer keeps the memory of all its launches until it is over.
    m.split.follow(counts.len > 0 or rows <= decode_rows);
    if (probe) |h| m.base.weights.pass_head = h;
    defer if (probe != null) {
        m.base.weights.pass_head = null;
    };
    const v = run.tableForward(trunk.Trunk, &m.base, f, out);
    // What only begins a step leaves nothing to draft from.
    if (m.rounds) |*r| if (r.side.make == null) r.remember(f, v.isOk()) catch |e| return .named(.failed, @errorName(e));
    if (v.isOk()) if (probe) |h| h.finish(f.rows, if (f.positions.len > 0) f.positions.slice()[0] else 0);
    return v;
}

pub fn conformanceFixture(a: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    return .{ .files = try @import("src/fixture.zig").files(a, .{}, null) };
}

// ── tests ──

test "hy41_tp: the library, the package and plugin.json name one version" {
    // The ranks of a pair compare the library's.
    const Said = struct { version: []const u8 };
    const said = try std.json.parseFromSlice(Said, std.testing.allocator, @embedFile("plugin.json"), .{ .ignore_unknown_fields = true });
    defer said.deinit();
    try std.testing.expectEqualStrings(said.value.version, version);
    try std.testing.expect(std.mem.indexOf(u8, @embedFile("build.zig.zon"), "    .version = \"" ++ version ++ "\",") != null);
}

test "hy41_tp: the host takes this plugin's manifest" {
    const M = kit.dylib.Manifest(@This(), "test");
    try std.testing.expectEqualStrings("hy41_tp", M.value.name.slice());
}

test {
    _ = config;
    _ = trunk;
    _ = read_once;
    _ = trial;
    _ = bill;
    _ = rounds;
    _ = @import("src/budget.zig");
    _ = @import("src/chances.zig");
    _ = @import("src/engram.zig");
    _ = @import("src/start.zig");
    _ = forms;
    _ = @import("src/gap.zig");
    _ = @import("src/forms_test.zig");
    _ = @import("src/reference_test.zig");
    _ = @import("src/pair_test.zig");
    _ = @import("src/drafter_test.zig");
    _ = @import("src/rounds_test.zig");
    _ = @import("src/drawn.zig");
    _ = @import("src/fast/fast.zig");
}

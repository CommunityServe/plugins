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
const waits = @import("src/fast/waits.zig");
const fast = @import("src/fast/fast.zig");
const decode_rows = fast.experts.decode_rows;
pub const config = @import("config.zig");

/// Shown at install and in Settings.
pub const version = "0.3.13";

pub const plugin = kit.sdk.Plugin{
    .name = "hy41_tp",
    .kind = .model,
    .claims = &config.model_types,
};

pub const table = abi.ModelTable{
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
    /// Whether the ranks know each other's `forms`.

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
            if (a.kv_b.bits != 8) continue;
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
            if (a.q_b.bits != 8) continue;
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
        if (forms.on(.route)) for (w.layers) |*x| switch (x.mlp) {
            .dense => {},
            .experts => |*e| if (e.narrow) |narrow| {
                made += fast.experts.makeRoute(&g, narrow, e.bias) catch |err| left("the router of a few rows", err);
                break;
            },
        };
        if (forms.on(.chain)) if (m.rounds) |*r| {
            made += r.makeChain(&g) catch |err| left("the drafter's picks", err);
        };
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
            .d = d,
            .t = .{ .cfg = w.cfg, .embed = w.embed, .head = w.head, .turns = w.turns, .tp = m.base.tp },
            .model = m,
            .forward = &forward,
            .side = .{ .layers = d.facts.targets, .picks = picks },
            .sampled = start.sampled(),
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
    if (m.base.tp.active() and !supportsTensor(ctx.parsed, m.base.tp.world_size)) return error.DistShardUneven;
    var pack = try kit.weights.load.loadWeightsOpt(std.Io.Threaded.global_single_threaded.io(), gpa, ctx.model_dir.slice(), .{ .shard_experts = true, .nocache = true });
    defer pack.deinit();
    const a = m.arena.allocator();
    const held = try bill.held(std.Io.Threaded.global_single_threaded.io(), gpa, ctx.model_dir.slice(), ctx.parsed, if (m.base.tp.active()) m.base.tp.rank else null);
    var copies: bill.Copies = .here(ctx.parsed, &held);
    const r: weights.Reader = .{ .g = &m.weights, .src = &pack, .cfg = c, .tp = m.base.tp, .blocks = copies.blocks == .on };
    m.base.weights = try trunk.load(a, &r, config.silent(ctx.parsed));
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
    bill.copied.store(copies.bytes(&held), .monotonic);
    launch.warms = true;
    // The wholes that halves were cut from stay in MLX's pool otherwise, at sizes no forward asks for.
    try mlx.check(mlx.mlx_clear_cache());
    kit.log.info("hy41_tp: kernels {s}; drafter {s}\n", .{ if (launch.ready(s)) "on" else "off, no GPU with a matrix unit", config.draftState(ctx.parsed) });
    if (!start.hooked and m.rounds != null) kit.log.warn("[hy41_tp] built for a server without plain_rounds: no plain step begins early, whatever server loads it\n", .{});
    m.makeTexts();
    if (m.base.tp.active()) {
        kit.log.info("hy41_tp: one row's launches that ring and wait for the link themselves: {s}\n", .{if (waits.counts() != null) "on" else "off, this server's MLX has none"});
    }
    kit.log.info("hy41_tp: experts a second time in blocks: {t}, {d} MB\n", .{ copies.blocks, if (copies.blocks == .on) held.experts >> 20 else 0 });
    if (copies.head == .on) {
        kit.log.info("hy41_tp: the head a second time in 4 bits: on, {d} MB, made in {d} ms\n", .{ held.head / 1_000_000, ms });
    } else kit.log.info("hy41_tp: the head a second time in 4 bits: {t}, every token comes from the whole head\n", .{copies.head});
    return m;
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
    // Whatever comes in place of the step that was begun needs its caches at rest.
    if (m.rounds) |*r| if (r.side.make == null and r.side.take == null) r.let(f.slots.slice());
    // A round's call has room for its longest block in each request.
    const counts = if (m.base.weights.side) |side| side.counts else &.{};
    if (m.rounds) |*r| if (r.side.make == null and counts.len == 0) r.sent(f);
    var rows: usize = if (counts.len > 0) 0 else f.rows * @max(f.slots.len, 1);
    for (counts) |n| rows += n;
    // Not for a prompt: a command buffer keeps the memory of all its launches until it is over.
    m.split.follow(counts.len > 0 or rows <= decode_rows);
    const v = run.tableForward(trunk.Trunk, &m.base, f, out);
    // What only begins a step leaves nothing to draft from.
    if (m.rounds) |*r| if (r.side.make == null) r.remember(f, v.isOk()) catch |e| return .named(.failed, @errorName(e));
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
    _ = bill;
    _ = rounds;
    _ = @import("src/budget.zig");
    _ = @import("src/engram.zig");
    _ = @import("src/start.zig");
    _ = forms;
    _ = @import("src/gap.zig");
    _ = @import("src/forms_test.zig");
    _ = @import("src/reference_test.zig");
    _ = @import("src/pair_test.zig");
    _ = @import("src/drafter_test.zig");
    _ = @import("src/rounds_test.zig");
    _ = @import("src/fast/fast.zig");
}

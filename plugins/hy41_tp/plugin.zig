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
const fast = @import("src/fast/fast.zig");
const decode_rows = fast.experts.decode_rows;
pub const config = @import("config.zig");

/// Shown at install and in Settings.
pub const version = "0.3.2";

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
    const blocks = bill.blocksHere(ctx.parsed, &held);
    const r: weights.Reader = .{ .g = &m.weights, .src = &pack, .cfg = c, .tp = m.base.tp, .blocks = blocks == .on };
    m.base.weights = try trunk.load(a, &r, config.silent(ctx.parsed));
    if (config.drafter(ctx.parsed)) |f| try m.draftWith(try .read(a, &r, f));
    bill.copied.store(if (blocks == .on) held.experts else 0, .monotonic);
    launch.warms = !bill.leftOut("warm");
    // The wholes that halves were cut from stay in MLX's pool otherwise, at sizes no forward asks for.
    try mlx.check(mlx.mlx_clear_cache());
    kit.log.info("hy41_tp: kernels {s}; drafter {s}\n", .{ if (launch.ready(s)) "on" else "off, no GPU with a matrix unit", config.draftState(ctx.parsed) });
    kit.log.info("hy41_tp: experts a second time in blocks: {t}, {d} MB\n", .{ blocks, if (blocks == .on) held.experts >> 20 else 0 });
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
    // A round's call has room for its longest block in each request.
    const counts = if (m.base.weights.side) |side| side.counts else &.{};
    var rows: usize = if (counts.len > 0) 0 else f.rows * @max(f.slots.len, 1);
    for (counts) |n| rows += n;
    // Not for a prompt: a command buffer keeps the memory of all its launches until it is over.
    m.split.follow(counts.len > 0 or rows <= decode_rows);
    const v = run.tableForward(trunk.Trunk, &m.base, f, out);
    if (m.rounds) |*r| r.remember(f, v.isOk()) catch |e| return .named(.failed, @errorName(e));
    return v;
}

pub fn conformanceFixture(a: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    return .{ .files = try @import("src/fixture.zig").files(a, .{}, null) };
}

// ── tests ──

test "hy41_tp: the host takes this plugin's manifest" {
    const M = kit.dylib.Manifest(@This(), "test");
    try std.testing.expectEqualStrings("hy41_tp", M.value.name.slice());
}

test {
    _ = config;
    _ = bill;
    _ = rounds;
    _ = @import("src/budget.zig");
    _ = @import("src/engram.zig");
    _ = @import("src/reference_test.zig");
    _ = @import("src/pair_test.zig");
    _ = @import("src/drafter_test.zig");
    _ = @import("src/rounds_test.zig");
    _ = @import("src/fast/fast.zig");
}

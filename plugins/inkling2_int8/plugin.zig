//! inkling2_int8: Inkling 2 Mini's paths that are not mlx-serve's exact path, as an accelerator plugin (`abi.accel`).
//! mlx-serve's own inkling2 serves the model, exact at its defaults, and calls this plugin at its sites; a site this
//! plugin declines (`unsupported`) runs inkling2's exact code. Order class (the same math in another order): the
//! tensor-unit attention read (`attn_read`), the tiled message gates (`gates`), and the prompt tail schedule. Lossy:
//! PF_INT8's int8 trunk projections (`project`) and routed experts (`experts`), TRUNK_Q8 (`dense`) and MARKOV_Q8
//! (`markov`). The kernels are TurboNAX's (`turbonax.inkling2`); inkling2 calls the sites on NAX (M5) only.

const std = @import("std");
const kit = @import("mlx_serve");
pub const config = @import("config.zig");
const launch = @import("src/launch.zig");
const relnax = @import("src/relnax.zig");
const gates = @import("src/gates.zig");
const trunk = @import("src/trunk.zig");
const experts = @import("src/experts.zig");
const dense = @import("src/dense.zig");
const markov = @import("src/markov.zig");

const mlx = kit.mlx;
const ops = kit.mlx_ops;
const abi = kit.abi.accel;
const Verdict = abi.Verdict;
const Graph = ops.Graph;
const gpa = std.heap.c_allocator;

/// Shown at install and in Settings.
pub const version = "0.1.0";

pub const plugin = config.plugin;

pub const table = abi.AccelTable{
    .name = abi.Str.of(config.name),
    .claims = &config.claims,
    .schedules = &config.schedules,
    .bill = &config.bill,
    .open = &open,
    .attach = &attach,
    .close = &close,
    .attn_read = &attnRead,
    .gates = &gatesSite,
    .project = &project,
    .experts = &expertsSite,
    .dense = &denseSite,
    .markov = &markovSite,
};

/// A load's state.
const State = struct {
    host: ?kit.host.Host = null,
    opts: config.Options = .{},
    /// The load built nothing it bills (the host declined the bill, or no NAX).
    inert: bool = false,
    trunk: trunk.Copies = .{},
    experts: experts.Copies = .{},
    markov: markov.Cache = .{},

    fn say(st: *const State, level: kit.abi.host.LogLevel, comptime fmt: []const u8, args: anytype) void {
        if (st.host) |h| return h.log(level, "[inkling2_int8] " ++ fmt, args);
        switch (level) {
            .err => kit.log.err("[inkling2_int8] " ++ fmt, args),
            .warn => kit.log.warn("[inkling2_int8] " ++ fmt, args),
            else => kit.log.info("[inkling2_int8] " ++ fmt, args),
        }
    }
};

const declined: Verdict = Verdict.refuse(.unsupported, "inkling2_int8: declined");
const oom: Verdict = Verdict.refuse(.failed, "inkling2_int8: out of memory");

fn stateOf(p: ?*anyopaque) ?*State {
    return @ptrCast(@alignCast(p orelse return null));
}

fn open(ctx: *abi.LoadCtx) callconv(.c) Verdict {
    const opts = config.fromEnv() catch |e| {
        kit.log.err("[inkling2_int8] {s}: " ++ config.level_env ++ " is 0, 1 or 2 and each INKLING2_INT8_* switch 0 or 1\n", .{@errorName(e)});
        return Verdict.named(.failed, @errorName(e));
    };
    const st = gpa.create(State) catch return oom;
    st.* = .{ .host = kit.host.Host.of(ctx.host) catch null, .opts = opts };
    st.inert = ctx.declined or !kit.mlx_device.naxAvailable() or !mlx.streamIsGpu(.{ .ctx = ctx.stream.ctx });
    ctx.state = st;
    st.say(.info, "relnax {s}, gate_mm {s}, prompt tail {s}, PF_INT8={d}, TRUNK_Q8 {s}, MARKOV_Q8 {s}{s}\n", .{
        onOff(opts.relnax), onOff(opts.gate_mm), onOff(opts.prompt_tail), opts.pf_int8, onOff(opts.trunk_q8), onOff(opts.markov_q8),
        if (ctx.declined) "; the host declined the bill: nothing billed is built" else "",
    });
    return .ok;
}

fn onOff(b: bool) []const u8 {
    return if (b) "on" else "off";
}

fn attach(ctx: *abi.LoadCtx) callconv(.c) Verdict {
    const st = stateOf(ctx.state) orelse return Verdict.refuse(.failed, "inkling2_int8: attach before open");
    if (st.inert or st.opts.pf_int8 == 0) return .ok;
    const s: mlx.mlx_stream = .{ .ctx = ctx.stream.ctx };
    const shapes = ctx.geometry.shapes.slice();
    trunk.build(&st.trunk, s, shapes, ctx) catch |e| return failed(st, "trunk copies", e);
    st.say(.info, "PF_INT8={d} built at load: trunk, {d} int8 projections, {d:.2} GB\n", .{ st.opts.pf_int8, st.trunk.count, gb(st.trunk.bytes) });
    if (st.opts.pf_int8 == 2) {
        const done = experts.build(&st.experts, s, shapes, ctx) catch |e| return failed(st, "expert copies", e);
        st.say(.info, "PF_INT8=2 built at load: routed experts, {d} layers' int8 banks, {d:.2} GB\n", .{ done, gb(st.experts.bytes) });
    }
    return .ok;
}

fn gb(b: u64) f64 {
    return @as(f64, @floatFromInt(b)) / 1e9;
}

fn failed(st: *const State, comptime what: []const u8, e: anyerror) Verdict {
    st.say(.err, what ++ ": {s}\n", .{@errorName(e)});
    return Verdict.named(.failed, @errorName(e));
}

fn close(ctx: *abi.LoadCtx) callconv(.c) void {
    const st = stateOf(ctx.state) orelse return;
    st.trunk.deinit();
    st.experts.deinit();
    st.markov.deinit();
    gpa.destroy(st);
    ctx.state = null;
}

fn graphOf(s: abi.Stream) Graph {
    return Graph.init(gpa, .{ .ctx = s.ctx });
}

fn attnRead(state: ?*anyopaque, a: *const abi.AttnRead, s: abi.Stream, out: *abi.Array) callconv(.c) Verdict {
    const st = stateOf(state) orelse return declined;
    if (!st.opts.relnax or !relnax.takes(a)) return declined;
    var g = graphOf(s);
    defer g.deinit();
    const y = relnax.read(&g, a) catch |e| return Verdict.named(.failed, @errorName(e));
    out.* = launch.abiArr(g.escape(y));
    return .ok;
}

fn gatesSite(state: ?*anyopaque, a: *const abi.Gates, s: abi.Stream, out: *abi.Array) callconv(.c) Verdict {
    const st = stateOf(state) orelse return declined;
    if (!st.opts.gate_mm or !gates.takes(a)) return declined;
    var g = graphOf(s);
    defer g.deinit();
    const y = gates.gates(&g, a) catch |e| return Verdict.named(.failed, @errorName(e));
    out.* = launch.abiArr(g.escape(y));
    return .ok;
}

fn project(state: ?*anyopaque, a: *abi.Project, s: abi.Stream) callconv(.c) Verdict {
    const st = stateOf(state) orelse return declined;
    if (st.opts.pf_int8 == 0) return declined;
    var g = graphOf(s);
    defer g.deinit();
    const ys = (trunk.project(&g, &st.trunk, a) catch |e| return Verdict.named(.failed, @errorName(e))) orelse return declined;
    for (ys[0..a.n], a.outs[0..a.n]) |y, *o| o.* = launch.abiArr(g.escape(y));
    return .ok;
}

fn expertsSite(state: ?*anyopaque, a: *const abi.Experts, s: abi.Stream, out: *abi.Array) callconv(.c) Verdict {
    const st = stateOf(state) orelse return declined;
    if (st.opts.pf_int8 != 2) return declined;
    var g = graphOf(s);
    defer g.deinit();
    const y = (experts.run(&g, &st.experts, a) catch |e| return Verdict.named(.failed, @errorName(e))) orelse return declined;
    out.* = launch.abiArr(g.escape(y));
    return .ok;
}

fn denseSite(state: ?*anyopaque, a: *const abi.Dense, s: abi.Stream, out: *abi.Weight) callconv(.c) Verdict {
    const st = stateOf(state) orelse return declined;
    if (!st.opts.trunk_q8) return declined;
    out.* = dense.quant8(a, .{ .ctx = s.ctx }) catch |e| return Verdict.named(.unsupported, @errorName(e));
    return .ok;
}

fn markovSite(state: ?*anyopaque, a: *abi.Markov, s: abi.Stream) callconv(.c) Verdict {
    const st = stateOf(state) orelse return declined;
    if (!st.opts.markov_q8 or st.inert) return declined;
    var g = graphOf(s);
    defer g.deinit();
    const ok = markov.block(&g, &st.markov, a) catch |e| return Verdict.named(.failed, @errorName(e));
    if (!ok) return declined;
    a.tokens = launch.abiArr(g.escape(launch.arr(a.tokens)));
    a.confidence = launch.abiArr(g.escape(launch.arr(a.confidence)));
    return .ok;
}

/// The conformance suite's fixture: a tiny Inkling 2 Mini config (the plugin claims it; it reads nothing else).
pub fn conformanceFixture(a: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    _ = a;
    return .{ .files = &.{.{ .name = "config.json", .bytes = "{\"model_type\":\"inkling2_loop\"}" }} };
}

test {
    _ = @import("config.zig");
    _ = @import("src/gpu_tests.zig");
}

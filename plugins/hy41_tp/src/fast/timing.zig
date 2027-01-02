//! Times this folder's kernels alone, on random numbers of the release's shapes: `zig build timing -Dmlx-lib=<dir> -- [group]`.
//! Each line runs a chain of layers with weights of their own, each layer waiting for the one before, as in the model.

const std = @import("std");
const kit = @import("mlx_serve");
const Config = @import("../../config.zig").Config;
const dfly = @import("../drafter.zig");
const ff = @import("../experts.zig");
const trunk = @import("../trunk.zig");
const ahead = @import("ahead.zig");
const attn = @import("attn.zig");
const experts = @import("experts.zig");
const hc = @import("hc.zig");
const head = @import("head.zig");
const indexer = @import("indexer.zig");
const l = @import("launch.zig");
const trials = @import("trials.zig");
const Coded = @import("../weights.zig").Matrix;

const mlx = kit.mlx;
const ops = kit.mlx_ops;
const Array = l.Array;
const Graph = l.Graph;
const Stopwatch = kit.util.io_util.Stopwatch;

pub const hidden = 3072;
const groups = .{ .attention = attention, .router = router, .experts = routed, .streams = streams, .indexer = index, .drafter = drafter, .head = logits, .products = products, .lanes = lanes, .loads = loads, .steps = steps, .near = near, .blocks = blocks, .trials = tried, .wide = wide, .crowd = crowd, .chains = @import("chains.zig").chains };

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    mlx.installErrorHandler();
    // The products that the server takes, not MLX's 8-bit ones.
    kit.mlx_state.applyMlxInt8Pin();
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or !l.ready(mlx.gpuStream())) std.process.fatal("these kernels need a Metal GPU with matrix units", .{});
    var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
    defer g.deinit();
    warm = try .init(init.io, &g);
    var known = false;
    inline for (@typeInfo(@TypeOf(groups)).@"struct".field_names) |name| if (args.len < 2 or std.mem.eql(u8, args[1], name)) {
        known = true;
        std.debug.print("{s}\n", .{name});
        try @field(groups, name)(init.io);
    };
    if (!known) std.process.fatal("no group {s}", .{args[1]});
}

/// Random numbers that are in memory before the clock starts.
pub fn normal(g: *Graph, shape: []const c_int, dt: ops.Dtype, scale: f32) !Array {
    const x = try g.call(mlx.mlx_random_normal, .{ shape.ptr, shape.len, dt, @as(f32, 0), scale, mlx.mlx_array{ .ctx = null } });
    try ops.eval(x);
    return x;
}

/// `[lead.., k]` weights of about 0.05 at `bits`.
pub fn matrix(g: *Graph, lead: []const c_int, k: c_int, bits: c_int) !l.Packed {
    var sh: [4]c_int = undefined;
    @memcpy(sh[0..lead.len], lead);
    const shape = sh[0 .. lead.len + 1];
    shape[lead.len] = @divExact(k * bits, 32);
    const w = try g.call(mlx.mlx_random_bits, .{ shape.ptr, shape.len, @as(c_int, 4), mlx.mlx_array{ .ctx = null } });
    try ops.eval(w);
    shape[lead.len] = @divExact(k, 64);
    const step = 0.17 / @as(f32, @floatFromInt(@as(u32, 1) << @intCast(bits)));
    const s = try constant(g, shape, step);
    return .{ .w = w, .scales = s, .biases = try constant(g, shape, -0.085) };
}

fn constant(g: *Graph, shape: []const c_int, v: f32) !Array {
    const x = try g.contiguous(try g.astype(try g.full(shape, try g.fromSlice(f32, &.{v}, &.{}), .float32), .bfloat16));
    try ops.eval(x);
    return x;
}

/// Some 10 ms of the matrix unit before each chain. The GPU's clock is up behind it, and the host has handed the chain over before it ends, so
/// neither a slow clock nor the host's work nor the way to the GPU and back is in a layer's time. Its result, one number, is all but zero.
const Lead = struct {
    a: Array,
    times: usize = 1,

    fn init(io: std.Io, g: *Graph) !Lead {
        var x: Lead = .{ .a = try normal(g, &.{ 4096, 4096 }, .bfloat16, 1e-3) };
        while (true) : (x.times *= 2) {
            // The first evaluation of a length may compile.
            var took: u64 = 0;
            for (0..2) |_| {
                var h = Graph.init(std.heap.c_allocator, mlx.gpuStream());
                defer h.deinit();
                const out = try x.work(&h);
                const clock = Stopwatch.init(io);
                try ops.eval(out);
                took = clock.read();
            }
            if (took > 10 * std.time.ns_per_ms) return x;
        }
    }

    fn work(x: *const Lead, g: *Graph) !Array {
        var y = x.a;
        for (0..x.times) |_| y = try g.matmul(y, x.a);
        return g.astype(try g.reshape(try g.slice(y, &.{ 0, 0 }, &.{ 1, 1 }), &.{1}), .float32);
    }
};

var warm: Lead = undefined;

const runs = 7;

fn us(clock: Stopwatch) f64 {
    return @as(f64, @floatFromInt(clock.read())) / 1e3;
}

/// The us of a chain of `layers` by itself.
fn alone(io: std.Io, layers: usize, ctx: anytype) !f64 {
    var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
    defer g.deinit();
    const out = try ctx.build(&g, layers, try g.zeros(&.{1}, .float32));
    const clock = Stopwatch.init(io);
    try ops.eval(out);
    return us(clock);
}

/// The us of the lead with a chain of `layers` behind it, and those the host took to build and hand over the chain.
fn behindLead(io: std.Io, layers: usize, ctx: anytype) ![2]f64 {
    var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
    defer g.deinit();
    const first = try warm.work(&g);
    const clock = Stopwatch.init(io);
    try ops.asyncMany(&.{first});
    const from = us(clock);
    const out = try ctx.build(&g, layers, first);
    try ops.asyncMany(&.{out});
    const host = us(clock) - from;
    try ops.eval(out);
    return .{ us(clock), host };
}

/// What the first runs took longer than the second ones, in ms, in all since it was set to 0. Forms new to the process compile there.
var first_ms: f64 = 0;

/// Prints and returns the us of a layer of `ctx`, which reads `bytes`: what a chain of `layers` takes longer than one of a sixth of them, by the
/// quickest of `runs` runs each, and by the middle ones. `ctx.build` makes a chain that waits for the number it is given. Beside it stand the
/// host's us a layer; if they are more, the GPU waited for the host.
pub fn time(io: std.Io, layers: usize, bytes: usize, comptime label: []const u8, args: anytype, ctx: anytype) !f64 {
    const n = [_]usize{ @max(1, layers / 6), layers };
    const first = (try alone(io, n[0], ctx) - try alone(io, n[0], ctx)) / 1e3;
    first_ms += first;
    var gpu: [2][runs]f64 = undefined;
    var host: [2][runs]f64 = undefined;
    for (0..runs) |i| for (n, &gpu, &host) |many, *a, *b| {
        a[i], b[i] = try behindLead(io, many, ctx);
    };
    for ([_]*[runs]f64{ &gpu[0], &gpu[1], &host[0], &host[1] }) |x| std.mem.sort(f64, x, {}, std.sort.asc(f64));
    const more: f64 = @floatFromInt(n[1] - n[0]);
    const quickest = (gpu[1][0] - gpu[0][0]) / more;
    std.debug.print("  " ++ label ++ ": {d:.2} us a layer (middle {d:.2}; the host {d:.2}; the first run {d:.1} ms more), {d:.2} MB read, {d:.0} GB/s\n", args ++ .{
        quickest,
        (gpu[1][runs / 2] - gpu[0][runs / 2]) / more,
        (host[1][0] - host[0][0]) / more,
        first,
        @as(f64, @floatFromInt(bytes)) / 1e6,
        @as(f64, @floatFromInt(bytes)) / 1e3 / quickest,
    });
    return quickest;
}

// ── attention ──

const Attention = struct {
    const most = 12;
    calls: [most]attn.Call,
    read: *const attn.Read = &attn.partials,

    /// The layer before's output is a layer's gate, and in its queries by one more small launch: with the gate alone MLX runs the reads of one
    /// layer beside the end of another.
    pub fn build(x: *const Attention, g: *Graph, layers: usize, first: Array) !Array {
        var out = try g.add(x.calls[0].gate, try g.astype(first, .bfloat16));
        for (x.calls[0..layers]) |c| {
            var call = c;
            call.gate = out;
            call.alone = c.rows.len == 1;
            call.q = try g.add(c.q, out);
            out = (try attn.attendBy(g, &call, x.read)) orelse return error.Declined;
        }
        return out;
    }
};

/// `block`: the rows of drafters' blocks, behind so many tokens.
/// `keys`: which tokens a window layer's rows read, each those up to its own as in the model, all the same or none that another row reads.
const Reads = struct { h: c_int, users: usize, per: usize, picks: c_int = 0, block: usize = 0, keys: enum { neighbouring, same, separate } = .neighbouring };
const window_prompt: Reads = .{ .h = 32, .users = 1, .per = 2048, .picks = 0 };

fn attention(io: std.Io) !void {
    // One Mac's heads: 32 of a window layer, 16 of an indexed one.
    for ([_]Reads{
        .{ .h = 32, .users = 1, .per = 1, .picks = 0 },
        .{ .h = 32, .users = 1, .per = 8, .picks = 0 },
        .{ .h = 32, .users = 16, .per = 1, .picks = 0 },
        .{ .h = 32, .users = 16, .per = 8, .picks = 0 },
        .{ .h = 16, .users = 1, .per = 1, .picks = 511 },
        .{ .h = 16, .users = 1, .per = 8, .picks = 511 },
        .{ .h = 16, .users = 16, .per = 1, .picks = 511 },
        .{ .h = 16, .users = 16, .per = 8, .picks = 511 },
        window_prompt,
        .{ .h = 16, .users = 1, .per = 2048, .picks = 511 },
    }) |s| _ = try attended(io, s, .none);
}

/// How much of what several rows load comes from a cache: the same launch and as many loads, over keys that are shared or not.
fn loads(io: std.Io) !void {
    for ([_]usize{ 8, 128 }) |per| inline for (.{ .same, .neighbouring, .separate }) |keys| {
        std.debug.print("  {t} keys\n", .{keys});
        _ = try attended(io, .{ .h = 32, .users = 1, .per = per, .keys = keys }, .none);
    };
}

/// A decode step's window rows, with a load of the keys for each and with one for up to four.
fn near(io: std.Io) !void {
    for ([_][2]usize{ .{ 1, 1 }, .{ 1, 4 }, .{ 1, 8 }, .{ 16, 1 }, .{ 16, 2 }, .{ 16, 4 }, .{ 16, 8 } }) |s| _ = try attended(io, .{ .h = 32, .users = s[0], .per = s[1] }, .near);
}

fn drafter(io: std.Io) !void {
    for ([_]Reads{ .{ .h = 32, .users = 1, .per = 7, .block = 2041 }, .{ .h = 32, .users = 1, .per = 4, .block = 2041 }, .{ .h = 32, .users = 16, .per = 7, .block = 2041 } }) |s| _ = try attended(io, s, .none);
    for ([_]c_int{ 4, 5, 6, 8 }) |bits| {
        var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
        defer g.deinit();
        var d: Dense = try .init(&g, Drafts.up, bits);
        for ([_]c_int{ 1, 4, 16 }) |n| _ = try d.at(io, &g, 7 * n);
    }
    for ([_]usize{ 1, 16 }) |users| _ = try drafted(io, users);
}

/// A dense layer's feed-forward products, `up` numbers wide inside.
const Dense = struct {
    const most = 5;
    x: Array = undefined,
    up: c_int,
    bits: c_int,
    each: [most]struct { gate_up: l.Packed, down: l.Packed },

    fn init(g: *Graph, up: c_int, bits: c_int) !Dense {
        var d: Dense = .{ .up = up, .bits = bits, .each = undefined };
        for (&d.each) |*e| e.* = .{ .gate_up = try matrix(g, &.{2 * up}, hidden, bits), .down = try matrix(g, &.{hidden}, up, bits) };
        return d;
    }

    fn at(d: *Dense, io: std.Io, g: *Graph, rows: c_int) !f64 {
        d.x = try normal(g, &.{ rows, hidden }, .bfloat16, 1);
        const bytes = 3 * d.up * hidden * @divExact(d.bits * 8 + 4, 4);
        return time(io, most, @intCast(@divExact(bytes, 16)), "{d} rows, dense products {d} wide at {d} bits", .{ rows, d.up, d.bits }, d);
    }

    /// A layer's input is the layer before's output.
    pub fn build(d: *const Dense, g: *Graph, layers: usize, first: Array) !Array {
        var x = try g.add(d.x, try g.astype(first, .bfloat16));
        for (d.each[0..layers]) |*e| x = try e.down.times(g, try g.sliceAxis(try e.gate_up.times(g, x, d.bits), 1, 0, d.up), d.bits);
        return x;
    }
};

/// Whole passes of the drafter in the plugin's own code, each behind the last draft of the one before, on one Mac: it asks no other rank for the
/// better token of its half of the vocabulary.
const Drafts = struct {
    const most = 3;
    const up = 3 * hidden;
    const depth = 7;
    /// Tokens a block reads of each target layer.
    const past = 2041;
    d: *const dfly.Drafter,
    t: *const dfly.Target,
    from: []const dfly.Source,

    pub fn build(x: *const Drafts, g: *Graph, passes: usize, first: Array) !Array {
        const users: c_int = @intCast(x.from.len);
        var next = try g.astype(try g.broadcast(first, &.{users}), .int32);
        for (0..passes) |_| {
            const made = try dfly.draft(x.d, x.t, g, x.from, next, depth);
            // How sure it is of a draft is below 1 and adds nothing to a token.
            const last = try g.add(made.ids, try g.astype(made.sure, .int32));
            next = try g.reshape(try g.sliceAxis(last, 1, depth - 1, depth), &.{users});
        }
        return next;
    }
};

fn coded(g: *Graph, n: c_int, k: c_int) !Coded {
    const m = try matrix(g, &.{n}, k, 8);
    return .{ .w = m.w, .s = m.scales, .b = m.biases, .bits = 8 };
}

/// A pass of the drafter for `users` blocks. Returns its us.
fn drafted(io: std.Io, users: usize) !f64 {
    var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
    defer g.deinit();
    const heads = 32;
    const row = try normal(&g, &.{hidden}, .bfloat16, 1);
    const norm = try normal(&g, &.{hidden}, .float32, 1);
    var each: [5]@typeInfo(@FieldType(dfly.Drafter, "layers")).pointer.child = undefined;
    for (&each) |*e| e.* = .{
        .attn_norm = norm,
        .attention = .{
            .q_a = try coded(&g, 1024, hidden),
            .q_norm = try normal(&g, &.{1024}, .bfloat16, 1),
            .q_b = try coded(&g, heads * attn.value, 1024),
            .kv_a = try coded(&g, attn.row_width, hidden),
            .kv_norm = try normal(&g, &.{attn.latent}, .float32, 1),
            .kv_b = try coded(&g, heads * (attn.key + attn.value), attn.latent),
            .gate = try coded(&g, heads * attn.value, hidden),
            .sinks = try normal(&g, &.{heads}, .float32, 1),
            .out = try coded(&g, hidden, heads * attn.value),
            .index = null,
        },
        .attn_out = norm,
        .mlp_norm = norm,
        .mlp = .{ .gate_up = try coded(&g, 2 * Drafts.up, hidden), .down = try coded(&g, hidden, Drafts.up) },
    };
    const low = 128;
    const d: dfly.Drafter = .{
        .facts = &.{ .targets = &.{ 25, 29, 33, 37, 41 }, .mask_id = 1, .block = Drafts.depth + 1 },
        .layers = &each,
        .norm = row,
        .first_norm = row,
        .last_norm = row,
        .join = try coded(&g, hidden, 2 * hidden),
        .gates = @splat(row),
        .correction = .{
            .row_norm = row,
            .token_norm = row,
            .row = try coded(&g, 2 * hidden, hidden),
            .token = try coded(&g, 2 * hidden, hidden),
            .down = try coded(&g, low, hidden),
            .out = try coded(&g, words, low),
            .scale = try normal(&g, &.{Drafts.depth}, .bfloat16, 1),
        },
        .sure = .{ try normal(&g, &.{ hidden, 1 }, .bfloat16, 0.01), try normal(&g, &.{ low, 1 }, .bfloat16, 0.01) },
        .sure_bias = try normal(&g, &.{1}, .bfloat16, 1),
    };
    // What a pass reads of the rest; the kernels take every call, so nothing asks for more.
    var cfg: Config = undefined;
    cfg.rms_norm_eps = 1e-5;
    cfg.hidden_size = hidden;
    const t: dfly.Target = .{ .cfg = &cfg, .embed = try normal(&g, &.{ words, hidden }, .bfloat16, 1), .head = try coded(&g, words, hidden), .turns = try normal(&g, &.{ 1, 1, attn.rotary / 2 }, .float32, 1), .tp = .{} };
    var kept: [attn.max_users][each.len]Array = undefined;
    var from: [attn.max_users]dfly.Source = undefined;
    for (from[0..users], kept[0..users]) |*f, *k| {
        for (k) |*a| a.* = try normal(&g, &.{ Drafts.past, attn.row_width }, .bfloat16, 1);
        f.* = .{ .past = Drafts.past, .hidden = try normal(&g, &.{ 1, hidden }, .bfloat16, 1), .history = k };
    }
    const passes: Drafts = .{ .d = &d, .t = &t, .from = from[0..users] };
    const took = try time(io, Drafts.most, 0, "{d} blocks, a whole pass of {d} drafts each", .{ users, Drafts.depth }, &passes);
    defer trunk.submits = true;
    for ([_]bool{ false, true }) |submits| {
        trunk.submits = submits;
        const whole, const host = try fromIdle(io, &passes);
        std.debug.print("    one behind an idle GPU, handed over {s}: {d:.0} us, the first {d:.0} of them the host's\n", .{ if (submits) "layer by layer" else "whole", whole, host });
    }
    return took;
}

/// The us from the host's first call for a layer of `ctx` to its numbers, and those until all was handed over: the quickest of `runs` runs, each
/// after a rest as between two rounds.
fn fromIdle(io: std.Io, ctx: anytype) ![2]f64 {
    var best: [2]f64 = .{ std.math.inf(f64), 0 };
    for (0..runs) |_| {
        var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
        defer g.deinit();
        const first = try g.zeros(&.{1}, .float32);
        try ops.eval(first);
        try std.Io.sleep(io, .fromMilliseconds(2), .awake);
        const clock = Stopwatch.init(io);
        const out = try ctx.build(&g, 1, first);
        try ops.asyncMany(&.{out});
        const host = us(clock);
        try ops.eval(out);
        const whole = us(clock);
        if (whole < best[0]) best = .{ whole, host };
    }
    return best;
}

/// Times the plugin's reads and, beside them, trial ones: a prompt's with one and two or with four rows to a load of the window, or a decode step's
/// in tiles of 64 and 128 keys. Returns the plugin's us a layer.
fn attended(io: std.Io, s: Reads, trial: enum { none, narrow, wide, near }) !f64 {
    var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
    defer g.deinit();
    const n = s.users * s.per;
    const r: c_int = @intCast(n);
    const tokens: c_int = if (s.block > 0) @intCast(s.block) else if (s.picks > 0) 16384 else if (s.keys == .separate) @intCast(512 * n) else 2560;
    var rows: [attn.max_rows]attn.Row = undefined;
    for (rows[0..n], 0..) |*w, i| {
        const at: u32 = @intCast(switch (s.keys) {
            .neighbouring => @as(usize, @intCast(tokens)) - s.per + i % s.per,
            .same => @as(usize, @intCast(tokens)) - 1,
            .separate => 512 * i + 511,
        });
        w.* = if (s.block > 0) .{ .user = @intCast(i / s.per), .first = 0, .count = @intCast(s.block), .cap = @intCast(s.block) } else if (s.picks > 0) .{ .user = @intCast(i / s.per), .first = at / 4 * 4, .count = at % 4 + 1, .cap = @intCast(tokens) } else .{ .user = @intCast(i / s.per), .first = at - 511, .count = 512, .cap = @intCast(tokens), .token = at - 511 };
    }
    var kv: [Attention.most][attn.max_users]Array = undefined;
    var x: Attention = .{ .calls = undefined };
    const ids = try std.heap.c_allocator.alloc(i32, n * @as(usize, @intCast(s.picks)));
    defer std.heap.c_allocator.free(ids);
    for (ids, 0..) |*id, i| id.* = @intCast(i % 511 * 7);
    for (&x.calls, &kv) |*c, *k| {
        for (k[0..s.users]) |*a| a.* = try normal(&g, &.{ tokens, attn.row_width }, .bfloat16, 1);
        c.* = .{
            .q = try normal(&g, &.{ r, s.h * attn.value }, .bfloat16, 1),
            .angles = try normal(&g, &.{ r, attn.rotary }, .float32, 1),
            .kv_b = try matrix(&g, &.{s.h * (attn.key + attn.value)}, attn.latent, 8),
            .kv = k[0..s.users],
            .rows = rows[0..n],
            .picks = if (s.picks > 0) try g.fromSlice(i32, ids, &.{ r, s.picks }) else null,
            .own = if (s.block > 0) try normal(&g, &.{ r, attn.row_width }, .bfloat16, 1) else null,
            .sinks = try normal(&g, &.{s.h}, .float32, 1),
            .gate = try normal(&g, &.{ r, s.h * attn.value }, .bfloat16, 1),
        };
    }
    const read: usize = if (s.block > 0) s.block else if (s.picks > 0) attn.budget else 512;
    // 16 heads of a row load its keys for the scores and their latent parts again for the sums, and their queries again for each 32 keys.
    const h: usize = @intCast(s.h);
    const row_loads = n * h / 16 * read * 2 * (attn.row_width + attn.latent);
    const kv_b = h * (attn.key + attn.value) * (attn.latent + 32) + n * h / 16 * read * attn.row_width;
    const four_loads = row_loads / s.per * ((s.per + 3) / 4);
    const bytes = (if (s.block > 0) four_loads else row_loads) + kv_b;
    const own = try time(io, Attention.most, bytes, "{d} users x {d} rows, {d} heads, {d} tokens a row", .{ s.users, s.per, s.h, read }, &x);
    if (s.block > 0) {
        for (&x.calls) |*c| c.own = null;
        _ = try time(io, Attention.most, row_loads + kv_b, "  the same without the blocks' own tokens, a load for each row", .{}, &x);
    }
    if (trial == .near) inline for (.{ 64, 128 }) |tile| {
        x.read = trials.near(tile);
        _ = try time(io, Attention.most, four_loads + kv_b, "  the same, up to 4 rows to a load, {d} keys a threadgroup", .{tile}, &x);
    };
    inline for (.{ 1, 2, 4 }) |rows_a_load| if (trial == if (rows_a_load == 4) .wide else .narrow) {
        x.read = trials.window(rows_a_load);
        _ = try time(io, Attention.most, row_loads / rows_a_load + kv_b, "  the same, {d} rows to a load", .{rows_a_load}, &x);
    };
    return own;
}

// ── experts ──

const Experts = struct {
    const most = 12;
    w: experts.Weights,
    h: Array,
    ids: [most]Array,
    weights: Array,
    apart: bool,

    /// A layer's input is the layer before's output.
    pub fn build(x: *const Experts, g: *Graph, layers: usize, first: Array) !Array {
        var h = try g.add(x.h, try g.astype(first, .bfloat16));
        for (x.ids[0..layers]) |ids| h = (try experts.half(g, &x.w, h, .{ .ids = try behindRows(g, ids, h), .weights = x.weights }, x.apart)) orelse return error.Declined;
        return h;
    }
};

/// `ids` once the rows `h` are there, by two small launches. The plan reads nothing else, so MLX would run it beside the layer before.
fn behindRows(g: *Graph, ids: Array, h: Array) !Array {
    return g.where(try g.less(try g.sliceAxis(h, 1, 0, experts.topk), try g.scalarLike(h, 0)), ids, ids);
}

/// The experts' plan and two products alone. No `kernel`: by the kit's vector kernels, without a plan.
const Products = struct {
    x: *const Experts,
    kernel: ?*l.Kernel,

    /// A layer's latent rows are the first of the parts of the layer before.
    pub fn build(p: *const Products, g: *Graph, layers: usize, first: Array) !Array {
        const r = ops.shape(p.x.h)[0];
        var low = try g.add(try g.sliceAxis(p.x.h, 1, 0, 1536), try g.astype(first, .bfloat16));
        for (p.x.ids[0..layers]) |all| {
            const ids = try behindRows(g, all, low);
            const parts = if (p.kernel) |k| try experts.passes(g, k, &p.x.w, low, ids, try experts.plan(g, ids, r, 512)) else (try experts.vectors(g, &p.x.w, low, ids, null)) orelse return error.Declined;
            low = try g.sliceAxis(parts, 0, 0, r);
        }
        return low;
    }
};

/// The picks of users with `per` rows each, a fifth of a later row's taken over from the user's first, and how many experts they name.
pub fn picks(random: std.Random, ids: [][experts.topk]u32, per: usize) usize {
    var named: std.StaticBitSet(512) = .empty;
    for (ids, 0..) |*row, r| for (row, 0..) |*id, j| {
        id.* = if (r % per > 0 and random.float(f32) < 0.2) ids[r - r % per][j] else random.uintLessThan(u32, 512);
        while (std.mem.indexOfScalar(u32, row[0..j], id.*) != null) id.* = random.uintLessThan(u32, 512);
        named.set(id.*);
    };
    return named.count();
}

fn routed(io: std.Io) !void {
    try chosen(io, false);
}

/// Times the experts' half of a layer, or for `forms` its two products alone in both forms.
fn chosen(io: std.Io, forms: bool) !void {
    for ([_]c_int{ 4, 5, 6, 8 }) |bits| {
        var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
        defer g.deinit();
        const w = try expertsOf(&g, bits);
        for ([_][2]usize{ .{ 1, 1 }, .{ 1, 8 }, .{ 16, 1 }, .{ 16, 8 }, .{ 1, 2048 } }) |s| {
            if (s[0] * s[1] > experts.decode_rows and (forms or bits == 5 or bits == 6)) continue;
            _ = try half(io, &g, &w, s, forms);
        }
    }
}

/// The experts' half of a layer at 4 bits with the banks in rows and in blocks.
fn blocks(io: std.Io) !void {
    var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
    defer g.deinit();
    const rows = try expertsOf(&g, 4);
    var both = rows;
    both.blocks = .{ .gate_up = try inBlocks(&g, rows.gate_up), .down = try inBlocks(&g, rows.down) };
    for ([_][2]usize{ .{ 1, 5 }, .{ 1, 8 }, .{ 16, 1 }, .{ 16, 2 }, .{ 36, 1 }, .{ 16, 3 }, .{ 16, 4 }, .{ 16, 8 } }) |s| {
        for ([_]*const experts.Weights{ &rows, &both }, [_][]const u8{ "rows", "blocks" }) |w, name| {
            std.debug.print("{s}: ", .{name});
            _ = try half(io, &g, w, s, false);
        }
    }
    // Up to 4 rows, or 8 of different users, the kit's vector kernels read the rows: would the matrix unit on blocks do as well?
    for ([_][2]usize{ .{ 1, 1 }, .{ 1, 2 }, .{ 1, 4 }, .{ 4, 1 }, .{ 8, 1 } }) |s| {
        for ([_]*const experts.Weights{ &rows, &both }, [_]?*l.Kernel{ null, &experts.expert_kernel }, [_][]const u8{ "the kit's vectors", "blocks" }) |w, kernel, name| {
            const x, const named = try routedInput(&g, w, s);
            _ = try time(io, Experts.most, named * 3 * inner * latent * 36 / 64 / Experts.most, "products alone, {s}: {d} users x {d} rows", .{ name, s[0], s[1] }, &Products{ .x = &x, .kernel = kernel });
        }
    }
}

fn inBlocks(g: *Graph, p: l.Packed) !l.Packed {
    const b = try experts.inBlocks(g, p);
    var out = b;
    for ([_]*Array{ &out.w, &out.scales, &out.biases }) |x| {
        x.* = try g.contiguous(x.*);
        try ops.eval(x.*);
    }
    return out;
}

const latent = 1536;
const inner = 768;

pub fn expertsOf(g: *Graph, bits: c_int) !experts.Weights {
    return .{
        .latent = try matrix(g, &.{latent}, hidden, 8),
        .shared = try matrix(g, &.{2 * inner}, hidden, 8),
        .close = try matrix(g, &.{hidden}, latent + inner, 8),
        .gate_up = try matrix(g, &.{ 512, 2, inner }, latent, bits),
        .down = try matrix(g, &.{ 512, latent }, inner, bits),
        .bits = bits,
        .limit = 10,
    };
}

/// Rows and picks of `s`, the users and the rows of each, and how many experts all layers' picks name.
fn routedInput(g: *Graph, w: *const experts.Weights, s: [2]usize) !struct { Experts, usize } {
    var prng = std.Random.DefaultPrng.init(1);
    const rows = s[0] * s[1];
    const r: c_int = @intCast(rows);
    var x: Experts = .{ .w = w.*, .h = try normal(g, &.{ r, hidden }, .bfloat16, 1), .ids = undefined, .weights = try normal(g, &.{ r, experts.topk }, .float32, 0.2), .apart = s[1] == 1 };
    var named: usize = 0;
    for (&x.ids) |*a| {
        var ids: [experts.max_rows][experts.topk]u32 = undefined;
        named += picks(prng.random(), ids[0..rows], s[1]);
        a.* = try g.fromSlice(u32, @as([*]const u32, @ptrCast(&ids))[0 .. rows * experts.topk], &.{ r, experts.topk });
    }
    return .{ x, named };
}

/// `s`: the users and the rows of each. Returns the us a layer.
fn half(io: std.Io, g: *Graph, w: *const experts.Weights, s: [2]usize, forms: bool) !f64 {
    const x, const named = try routedInput(g, w, s);
    const expert = 3 * inner * latent * (@as(usize, @intCast(w.bits)) * 8 + 4) / 64;
    const dense = hidden * (latent + 2 * inner + latent + inner) * 68 / 64;
    const what = .{ w.bits, s[0], s[1], named / Experts.most };
    if (!forms) return time(io, Experts.most, named * expert / Experts.most + dense, "{d} bits, {d} users x {d} rows, {d} experts read", what, &x);
    const own = try time(io, Experts.most, named * expert / Experts.most, "{d} bits, {d} users x {d} rows, {d} experts read, products alone, codes into the matrix unit", what, &Products{ .x = &x, .kernel = &experts.expert_kernel });
    _ = try time(io, Experts.most, named * expert / Experts.most, "  the same, unpacked to BF16 first", .{}, &Products{ .x = &x, .kernel = &trials.unpacked });
    return own;
}

// ── kernels that the plugin does not launch, beside its own ──

fn tried(io: std.Io) !void {
    _ = try attended(io, window_prompt, .narrow);
    try chosen(io, true);
}

/// By itself, because a pipeline may be granted fewer than its 512 threads.
fn wide(io: std.Io) !void {
    _ = try attended(io, window_prompt, .wide);
}

// ── head ──

/// A Mac's half of the vocabulary.
const words = 60416;

const Head = struct {
    const most = 3;
    each: [most]l.Packed,
    x: Array = undefined,
    form: enum { own, f32_rows, bf16 } = .own,

    fn init(g: *Graph) !Head {
        var h: Head = .{ .each = undefined };
        for (&h.each) |*w| w.* = try matrix(g, &.{words}, hidden, 8);
        return h;
    }

    /// The likeliest token of each row, which the next head's rows wait for.
    pub fn build(h: *const Head, g: *Graph, layers: usize, first: Array) !Array {
        var best = first;
        for (h.each[0..layers]) |w| {
            const x = try g.add(h.x, try g.astype(best, .bfloat16));
            best = try g.argmax(switch (h.form) {
                .own => try head.times(g, w, x, 8),
                .f32_rows => try g.qmm(try g.astype(x, .float32), w.w, w.scales, w.biases, l.Packed.group, 8),
                .bf16 => try w.times(g, x, 8),
            }, 1, true);
        }
        return best;
    }
};

fn logits(io: std.Io) !void {
    var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
    defer g.deinit();
    var h: Head = try .init(&g);
    const bytes = words * hidden * 68 / 64;
    for ([_]c_int{ 1, 8, 16, 128 }) |rows| {
        h.x = try normal(&g, &.{ rows, hidden }, .bfloat16, 1);
        h.form = .own;
        _ = try time(io, Head.most, bytes, "{d} rows and their best tokens, F32", .{rows}, &h);
        h.form = .f32_rows;
        if (rows < head.least) _ = try time(io, Head.most, bytes * @as(usize, @intCast(rows)), "  the same, not filled up", .{}, &h);
        h.form = .bf16;
        _ = try time(io, Head.most, bytes, "  the same in BF16", .{}, &h);
    }
}

// ── router ──

const Router = struct {
    const most = 41;
    cfg: Config,
    x: Array,
    each: [most]ff.Experts,
    /// The plugin's own choice of the experts, or the product alone in one of its two forms.
    part: enum { whole, matrices, vectors } = .whole,

    fn init(g: *Graph) !Router {
        // What the choice of the experts reads of either.
        var x: Router = .{ .cfg = undefined, .x = undefined, .each = undefined };
        x.cfg.num_experts_per_tok = experts.topk;
        x.cfg.routed_scaling_factor = 3.998;
        const bias = try normal(g, &.{512}, .float32, 0.05);
        for (&x.each) |*m| {
            m.narrow = try normal(g, &.{ 512, hidden }, .bfloat16, 0.02);
            m.router = try g.astype(m.narrow.?, .float32);
            try ops.eval(m.router);
            m.bias = bias;
        }
        return x;
    }

    fn at(x: *Router, io: std.Io, g: *Graph, rows: usize) !f64 {
        // In the model the rows are BF16; more than one is made F32 first, which `build` leaves to its small launch.
        const lone = rows == 1 and x.part == .whole;
        x.x = try normal(g, &.{ @intCast(rows), hidden }, if (lone) .bfloat16 else .float32, 1);
        return time(io, most, @as(usize, hidden * 512) * @as(usize, if (lone) 2 else 4), "{d} rows{s}", .{ rows, switch (x.part) {
            .whole => "",
            .matrices => ", the product alone by matrices",
            .vectors => ", the product alone by vectors",
        } }, x);
    }

    /// The plugin's own choice of the experts. The small launch that makes a layer's rows wait for the picks before them stands for the one
    /// that makes them F32 in the model.
    pub fn build(r: *const Router, g: *Graph, layers: usize, first: Array) !Array {
        const dt = ops.dtype(r.x);
        var x = try g.add(r.x, try g.astype(first, dt));
        for (r.each[0..layers]) |*m| {
            const y = switch (r.part) {
                .whole => (try ff.route(g, &r.cfg, m, x, true)).weights,
                .matrices => try g.matmul(x, try g.transpose(m.router, &.{ 1, 0 })),
                .vectors => try g.reshape(try g.matmul(m.router, try g.reshape(x, &.{ -1, hidden, 1 })), &.{ -1, 512 }),
            };
            x = try g.add(r.x, try g.astype(try g.sliceAxis(y, 1, 0, 1), dt));
        }
        return x;
    }
};

fn router(io: std.Io) !void {
    var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
    defer g.deinit();
    var x: Router = try .init(&g);
    for ([_]@FieldType(Router, "part"){ .whole, .matrices, .vectors }) |part| {
        x.part = part;
        for ([_]usize{ 1, 2, 8, 16, 32, 64, 128 }) |rows| _ = try x.at(io, &g, rows);
    }
    x.part = .whole;
    _ = try x.at(io, &g, 2048);
}

// ── hyper-connections ──

const Sites = struct {
    const most = 84;
    x: hc.Streams,
    sites: [most]hc.Site,
    /// Null: as the plugin does it.
    by: ?hc.Form = null,

    fn init(g: *Graph) !Sites {
        var s: Sites = .{ .x = undefined, .sites = undefined };
        for (&s.sites) |*site| site.* = .{ .mixes = try normal(g, &.{ 8, 4 * hidden }, .float32, 0.02), .scale = try normal(g, &.{2}, .float32, 1), .base = try normal(g, &.{8}, .float32, 1), .norm = try normal(g, &.{hidden}, .float32, 1) };
        return s;
    }

    /// A call of so many rows.
    fn rows(s: *Sites, g: *Graph, r: c_int) !void {
        s.x = .{ .h = try normal(g, &.{ r, 4, hidden }, .float32, 1), .gates = try normal(g, &.{ r, 8 }, .float32, 1), .y = try normal(g, &.{ r, hidden }, .bfloat16, 1), .norm = try normal(g, &.{hidden}, .float32, 1) };
    }

    /// Each sublayer hands its input back as its output.
    pub fn build(s: *const Sites, g: *Graph, layers: usize, first: Array) !Array {
        var x = s.x;
        x.gates = try g.add(x.gates, first);
        for (s.sites[0..layers]) |*site| {
            const eps: hc.Eps = .{ .norm = 1e-5, .hc = 1e-3, .magnitude = 1 };
            const in = if (s.by) |form| try hc.enterBy(g, x, site, eps, form) else (try hc.enter(g, x, site, eps)) orelse return error.Declined;
            x = .{ .h = in.h, .gates = in.gates, .y = in.x, .norm = site.norm };
        }
        return x.y;
    }
};

/// The forms at every row count, the plugin's own named so.
fn streams(io: std.Io) !void {
    const d = hidden;
    var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
    defer g.deinit();
    var s: Sites = try .init(&g);
    for ([_]c_int{ 1, 2, 8, 16, 17, 32, 64, 128, 2048 }) |r| {
        const rows: usize = @intCast(r);
        try s.rows(&g, r);
        // A row's own numbers: its streams read, written and read again.
        const own = rows * 3 * 4 * d * 4;
        const weights = 8 * 4 * d * 4;
        for ([_]hc.Form{ .{ .row = .{} }, .{ .row = .{ .threads = 256 } }, .{ .eight = 4 }, .{ .eight = 16 } }) |form| {
            if (r > 128 and form == .row) continue;
            s.by = form;
            const mark = if (std.meta.eql(form, hc.Form.of(r))) ", the plugin's" else "";
            _ = switch (form) {
                .row => |by| try time(io, Sites.most, weights * rows + own, "{d} rows, {d} threadgroups of {d} a row{s}", .{ r, by.slices, by.threads, mark }, &s),
                .eight => |slices| try time(io, Sites.most, weights * ((rows + 7) / 8) + own, "{d} rows, two launches, the mixes of eight in {d} threadgroups{s}", .{ r, slices, mark }, &s),
            };
        }
    }
}

// ── indexer ──

const Index = struct {
    const most = 12;
    q: Array,
    share: Array,
    angles: Array,
    caches: [most][attn.max_users]Array,
    users: usize,
    tokens: []const indexer.Token,

    /// A layer waits for the one before by its angles, made from that one's picks in one more small launch.
    pub fn build(x: *const Index, g: *Graph, layers: usize, first: Array) !Array {
        var angles = try g.add(x.angles, first);
        for (x.caches[0..layers]) |*c| {
            const picked = (try indexer.picks(g, x.q, x.share, c[0..x.users], x.tokens, angles)) orelse return error.Declined;
            angles = try g.astype(try g.sliceAxis(picked, 1, 0, attn.rotary), .float32);
        }
        return angles;
    }
};

fn index(io: std.Io) !void {
    for ([_][3]usize{ .{ 1, 1, 20_000 }, .{ 1, 8, 20_000 }, .{ 16, 1, 20_000 }, .{ 16, 8, 20_000 }, .{ 1, 1, 100_000 }, .{ 1, 8, 100_000 }, .{ 1, 1, 1_000_000 }, .{ 1, 2048, 32_000 }, .{ 1, 2048, 128_000 } }) |s| _ = try searched(io, s);
}

/// `s`: the users, the rows of each and the tokens of each. Returns the us a layer.
fn searched(io: std.Io, s: [3]usize) !f64 {
    var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
    defer g.deinit();
    const n = s[0] * s[1];
    const r: c_int = @intCast(n);
    var tokens: [attn.max_rows]indexer.Token = undefined;
    for (tokens[0..n], 0..) |*k, i| k.* = .{ .user = @intCast(i / s[1]), .at = @intCast(s[2] - s[1] + i % s[1]) };
    var x: Index = .{ .q = try normal(&g, &.{ r, indexer.heads * indexer.dim }, .bfloat16, 1), .share = try normal(&g, &.{ r, indexer.heads }, .bfloat16, 1), .angles = try normal(&g, &.{ r, attn.rotary }, .float32, 1), .caches = undefined, .users = s[0], .tokens = tokens[0..n] };
    for (&x.caches) |*c| for (c[0..s[0]]) |*a| {
        a.* = try normal(&g, &.{ @intCast(s[2]), indexer.dim }, .bfloat16, 1);
    };
    // Of each user's rows, every fourth.
    return time(io, Index.most, s[0] * s[2] / 4 * indexer.dim * 2, "{d} users x {d} rows, {d} tokens", .{ s[0], s[1], s[2] }, &x);
}

// ── attention's matrices ──

const Matrices = struct {
    const most = 12;
    x: Array,
    each: [most]struct { q_a: l.Packed, kv_a: l.Packed, q_b: l.Packed, gate: l.Packed, out: l.Packed },
    /// `ahead.read` of what a layer multiplies by first: none, before the layer, or in its place.
    read: enum { none, before, alone } = .none,

    /// One Mac's `heads`.
    fn init(g: *Graph, heads: c_int) !Matrices {
        var m: Matrices = .{ .x = undefined, .each = undefined };
        for (&m.each) |*e| e.* = .{ .q_a = try matrix(g, &.{1024}, hidden, 8), .kv_a = try matrix(g, &.{attn.row_width}, hidden, 8), .q_b = try matrix(g, &.{heads * attn.value}, 1024, 8), .gate = try matrix(g, &.{heads * attn.value}, hidden, 8), .out = try matrix(g, &.{hidden}, heads * attn.value, 8) };
        return m;
    }

    fn at(m: *Matrices, io: std.Io, g: *Graph, rows: usize) !f64 {
        const outs: usize = @intCast(ops.shape(m.each[0].gate.w)[0]);
        m.x = try normal(g, &.{ @intCast(rows), hidden }, .bfloat16, 1);
        return time(io, most, (hidden * (1024 + attn.row_width + 2 * outs) + 1024 * outs) * 68 / 64, "{d} rows, {d} heads", .{ rows, outs / attn.value }, m);
    }

    /// A layer's input is the layer before's output.
    pub fn build(m: *const Matrices, g: *Graph, layers: usize, first: Array) !Array {
        var x = try g.add(m.x, try g.astype(first, .bfloat16));
        for (m.each[0..layers]) |*e| {
            if (m.read != .none) {
                const sums = (try ahead.read(g, &.{ e.q_a.w, e.kv_a.w, e.gate.w }, x)) orelse return error.Declined;
                x = if (m.read == .alone) sums else try behind(g, x, sums);
                if (m.read == .alone) continue;
            }
            const kv = try e.kv_a.times(g, x, 8);
            const q = try e.q_b.times(g, try e.q_a.times(g, x, 8), 8);
            x = try behind(g, try e.out.times(g, try g.mul(q, try e.gate.times(g, x, 8)), 8), kv);
        }
        return x;
    }

    /// `x`, once `first` is computed too.
    fn behind(g: *Graph, x: Array, first: Array) !Array {
        const xs = mlx.mlx_vector_array_new_data(&.{x}, 1);
        defer _ = mlx.mlx_vector_array_free(xs);
        const deps = mlx.mlx_vector_array_new_data(&.{first}, 1);
        defer _ = mlx.mlx_vector_array_free(deps);
        var out = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out);
        try mlx.check(mlx.mlx_depends(&out, xs, deps));
        return g.call(mlx.mlx_vector_array_get, .{ out, 0 });
    }
};

fn products(io: std.Io) !void {
    var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
    defer g.deinit();
    for ([_]c_int{ 32, 16 }) |heads| {
        var m: Matrices = try .init(&g, heads);
        for ([_]usize{ 128, 8, 1 }) |rows| _ = try m.at(io, &g, rows);
        // What reading ahead saves: the one row's time and the read's alone, less that of both.
        inline for (.{ .alone, .before }) |read| {
            m.read = read;
            _ = try time(io, Matrices.most, hidden * (1024 + attn.row_width + @as(usize, @intCast(heads)) * attn.value) * 68 / 64, "  the first three read ahead, {s}", .{if (read == .alone) "nothing else" else "then the row"}, &m);
        }
    }
}

/// The kit's row kernel on both sides of its blocks of 16 and 32 rows: in 32 columns at 8 bits and in 64 at 4, there as wide as a dense
/// model of 27B.
fn lanes(io: std.Io) !void {
    var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
    defer g.deinit();
    for ([_][2]c_int{ .{ Drafts.up, 8 }, .{ 17408, 4 } }) |form| {
        var d: Dense = try .init(&g, form[0], form[1]);
        for ([_]c_int{ 6, 16, 17, 32, 33, 64, 128 }) |rows| _ = try d.at(io, &g, rows);
    }
}

// ── a whole step ──

/// What the parts above add up to in a decode step of the model's 42 layers, the first of them dense, for `trunk_ms` in rounds.zig: one user's
/// rows up to 8, 16 users' from 16 on. One Mac cannot time the link: its sums and exchanges are an estimate here. A pass of the drafter stands
/// beside it. Then what the first runs add, in the order a server meets them: a prompt's pass, steps of more and more rows, longer texts. Only a
/// process that has run nothing else shows them all.
fn steps(io: std.Io) !void {
    const link_ms = 0.031;
    const at = [_][2]usize{ .{ 1, 2048 }, .{ 1, 1 }, .{ 1, 2 }, .{ 1, 4 }, .{ 1, 8 }, .{ 16, 1 }, .{ 16, 2 }, .{ 16, 4 }, .{ 16, 8 } };
    var ms: [at.len]f64 = undefined;
    var firsts: [at.len]f64 = undefined;
    var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
    defer g.deinit();
    const w = try expertsOf(&g, 4);
    var gates: Router = try .init(&g);
    var sites: Sites = try .init(&g);
    var wide_heads: Matrices = try .init(&g, 32);
    var few_heads: Matrices = try .init(&g, 16);
    var dense: Dense = try .init(&g, 6912, 8);
    var top: Head = try .init(&g);
    for (at, &ms, &firsts) |s, *all, *first| {
        first_ms = 0;
        const rows = s[0] * s[1];
        try sites.rows(&g, @intCast(rows));
        // Of a prompt only the last row is asked for its token.
        const said = if (rows > experts.decode_rows) 1 else rows;
        top.x = try normal(&g, &.{ @intCast(said), hidden }, .bfloat16, 1);
        const window = try wide_heads.at(io, &g, rows) + try attended(io, .{ .h = 32, .users = s[0], .per = s[1] }, .none);
        const indexed = try few_heads.at(io, &g, rows) + try attended(io, .{ .h = 16, .users = s[0], .per = s[1], .picks = 511 }, .none) + try searched(io, .{ s[0], s[1], 20_000 });
        const picked = try half(io, &g, &w, s, false) + try gates.at(io, &g, rows);
        const mixed = try time(io, Sites.most, 0, "{d} rows, streams", .{rows}, &sites);
        const once = try dense.at(io, &g, @intCast(rows)) + try time(io, Head.most, 0, "{d} rows, head", .{said}, &top);
        all.* = (30 * window + 12 * indexed + 41 * picked + 84 * mixed + once) / 1e3;
        first.* = first_ms;
    }
    const drafts = [_]f64{ try drafted(io, 1), try drafted(io, 16) };
    // The pick has a form of its own for each doubling of the text up to 32,768 tokens, and one more behind that. The steps above had 20,000.
    const long = [_]usize{ 3_000, 6_000, 12_000, 48_000 };
    var longs: [long.len]f64 = undefined;
    for (long, &longs) |tokens, *first| {
        first_ms = 0;
        _ = try searched(io, .{ 1, 1, tokens });
        first.* = first_ms;
    }
    std.debug.print("rows ", .{});
    for (at[1..]) |s| std.debug.print(" {d},", .{s[0] * s[1]});
    std.debug.print("\nms   ", .{});
    for (ms[1..]) |x| std.debug.print(" {d:.1},", .{x + 84 * link_ms});
    std.debug.print(" {d:.1} of them for 84 small sums over the link, as an estimate\n", .{84 * link_ms});
    for ([_]usize{ 1, 16 }, drafts) |users, x| std.debug.print("a pass of the drafter for {d} users: {d:.2} ms, {d:.1} of them for its exchanges, as an estimate\n", .{ users, x / 1e3 + Drafts.depth * link_ms, Drafts.depth * link_ms });
    std.debug.print("a prompt's 2048 rows without the link: {d:.0} ms\nfirst runs, ms more, each behind those before it:\n", .{ms[0]});
    for (at, firsts) |s, x| std.debug.print("  {d} rows: {d:.1}\n", .{ s[0] * s[1], x });
    for (long, longs) |tokens, x| std.debug.print("  1 row behind {d} tokens: {d:.1}\n", .{ tokens, x });
}

// ── steps of more than 128 rows ──

/// Reads of the caches in calls of at most 16 users, as the model makes them; `parts` calls of `users` users with `per` rows each.
const Crowd = struct {
    parts: usize,
    users: usize,
    per: usize,

    fn rows(c: Crowd) usize {
        return c.parts * c.users * c.per;
    }

    fn of(c: Crowd, g: *Graph, x: Array, part: usize) !Array {
        const n: c_int = @intCast(c.users * c.per);
        const i: c_int = @intCast(part);
        return g.sliceAxis(x, 0, i * n, (i + 1) * n);
    }
};

const max_parts = 2;

const CrowdAttention = struct {
    const most = 12;
    c: Crowd,
    each: [most]struct { q: Array, angles: Array, kv_b: l.Packed, sinks: Array, kv: [max_parts][attn.max_users]Array },
    rows: []const attn.Row,
    picks: ?Array,
    gate: Array,

    pub fn build(x: *const CrowdAttention, g: *Graph, layers: usize, first: Array) !Array {
        var out = try g.add(x.gate, try g.astype(first, .bfloat16));
        for (x.each[0..layers]) |*e| {
            const q = try g.add(e.q, out);
            var parts: [max_parts]Array = undefined;
            for (parts[0..x.c.parts], 0..) |*p, i| p.* = (try attn.attend(g, &.{
                .q = try x.c.of(g, q, i),
                .angles = try x.c.of(g, e.angles, i),
                .kv_b = e.kv_b,
                .kv = e.kv[i][0..x.c.users],
                .rows = x.rows,
                .picks = if (x.picks) |all| try x.c.of(g, all, i) else null,
                .sinks = e.sinks,
                .gate = try x.c.of(g, out, i),
            })) orelse return error.Declined;
            out = if (x.c.parts == 1) parts[0] else try g.concat(parts[0..x.c.parts], 0);
        }
        return out;
    }
};

fn crowdAttended(io: std.Io, c: Crowd, h: c_int, picked: bool) !f64 {
    var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
    defer g.deinit();
    const r: c_int = @intCast(c.rows());
    const tokens: u32 = if (picked) 16384 else 2560;
    var rows: [384]attn.Row = undefined;
    for (rows[0 .. c.users * c.per], 0..) |*w, i| {
        const at: u32 = @intCast(tokens - c.per + i % c.per);
        const user: u32 = @intCast(i / c.per);
        w.* = if (picked) .{ .user = user, .first = at / 4 * 4, .count = at % 4 + 1, .cap = tokens } else .{ .user = user, .first = at - 511, .count = 512, .cap = tokens, .token = at - 511 };
    }
    var x: CrowdAttention = .{ .c = c, .each = undefined, .rows = rows[0 .. c.users * c.per], .picks = null, .gate = try normal(&g, &.{ r, h * attn.value }, .bfloat16, 1) };
    if (picked) {
        const ids = try std.heap.c_allocator.alloc(i32, c.rows() * 511);
        defer std.heap.c_allocator.free(ids);
        for (ids, 0..) |*id, i| id.* = @intCast(i % 511 * 7);
        x.picks = try g.fromSlice(i32, ids, &.{ r, 511 });
    }
    for (&x.each) |*e| {
        e.* = .{
            .q = try normal(&g, &.{ r, h * attn.value }, .bfloat16, 1),
            .angles = try normal(&g, &.{ r, attn.rotary }, .float32, 1),
            .kv_b = try matrix(&g, &.{h * (attn.key + attn.value)}, attn.latent, 8),
            .sinks = try normal(&g, &.{h}, .float32, 1),
            .kv = undefined,
        };
        for (e.kv[0..c.parts]) |*k| for (k[0..c.users]) |*a| {
            a.* = try normal(&g, &.{ @intCast(tokens), attn.row_width }, .bfloat16, 1);
        };
    }
    return time(io, CrowdAttention.most, 0, "{d} calls of {d} users x {d} rows, {d} heads", .{ c.parts, c.users, c.per, h }, &x);
}

const CrowdIndex = struct {
    const most = 12;
    c: Crowd,
    q: Array,
    share: Array,
    angles: Array,
    caches: [most][max_parts][attn.max_users]Array,
    tokens: []const indexer.Token,

    pub fn build(x: *const CrowdIndex, g: *Graph, layers: usize, first: Array) !Array {
        var angles = try g.add(x.angles, first);
        for (x.caches[0..layers]) |*c| {
            var parts: [max_parts]Array = undefined;
            for (parts[0..x.c.parts], 0..) |*p, i| p.* = (try indexer.picks(g, try x.c.of(g, x.q, i), try x.c.of(g, x.share, i), c[i][0..x.c.users], x.tokens, try x.c.of(g, angles, i))) orelse return error.Declined;
            const picked = if (x.c.parts == 1) parts[0] else try g.concat(parts[0..x.c.parts], 0);
            angles = try g.astype(try g.sliceAxis(picked, 1, 0, attn.rotary), .float32);
        }
        return angles;
    }
};

fn crowdSearched(io: std.Io, c: Crowd) !f64 {
    var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
    defer g.deinit();
    const texts = 20_000;
    const r: c_int = @intCast(c.rows());
    var tokens: [384]indexer.Token = undefined;
    for (tokens[0 .. c.users * c.per], 0..) |*k, i| k.* = .{ .user = @intCast(i / c.per), .at = @intCast(texts - c.per + i % c.per) };
    var x: CrowdIndex = .{ .c = c, .q = try normal(&g, &.{ r, indexer.heads * indexer.dim }, .bfloat16, 1), .share = try normal(&g, &.{ r, indexer.heads }, .bfloat16, 1), .angles = try normal(&g, &.{ r, attn.rotary }, .float32, 1), .caches = undefined, .tokens = tokens[0 .. c.users * c.per] };
    for (&x.caches) |*e| for (e[0..c.parts]) |*k| for (k[0..c.users]) |*a| {
        a.* = try normal(&g, &.{ texts, indexer.dim }, .bfloat16, 1);
    };
    return time(io, CrowdIndex.most, 0, "{d} calls of {d} users x {d} rows, {d} tokens", .{ c.parts, c.users, c.per, texts }, &x);
}

/// As `steps`, for rounds of 128 to 384 rows of 16 and 32 users, without the link. The caches are read in the calls the model makes, 16 users each;
/// the experts by a plan and by the sorted gathers.
fn crowd(io: std.Io) !void {
    const at = [_]Crowd{
        .{ .parts = 1, .users = 16, .per = 8 },  .{ .parts = 1, .users = 16, .per = 12 }, .{ .parts = 1, .users = 16, .per = 16 },
        .{ .parts = 2, .users = 16, .per = 4 },  .{ .parts = 2, .users = 16, .per = 6 },  .{ .parts = 2, .users = 16, .per = 8 },
        .{ .parts = 2, .users = 16, .per = 10 }, .{ .parts = 2, .users = 16, .per = 12 },
    };
    const names = [_][]const u8{ "window reads", "indexed reads", "pick of the groups", "attention's matrices", "router", "streams", "dense layer, head", "experts, a plan", "experts, sorted" };
    var ms: [at.len][names.len]f64 = undefined;
    var g = Graph.init(std.heap.c_allocator, mlx.gpuStream());
    defer g.deinit();
    var w = try expertsOf(&g, 4);
    w.blocks = .{ .gate_up = try inBlocks(&g, w.gate_up), .down = try inBlocks(&g, w.down) };
    var gates: Router = try .init(&g);
    var sites: Sites = try .init(&g);
    var wide_heads: Matrices = try .init(&g, 32);
    var few_heads: Matrices = try .init(&g, 16);
    var dense: Dense = try .init(&g, 6912, 8);
    var top: Head = try .init(&g);
    defer experts.planned = experts.round_plan_rows;
    for (at, &ms) |c, *m| {
        const rows = c.rows();
        const s = [2]usize{ c.parts * c.users, c.per };
        try sites.rows(&g, @intCast(rows));
        top.x = try normal(&g, &.{ @intCast(rows), hidden }, .bfloat16, 1);
        m[0] = 30 * try crowdAttended(io, c, 32, false);
        m[1] = 12 * try crowdAttended(io, c, 16, true);
        m[2] = 12 * try crowdSearched(io, c);
        m[3] = 30 * try wide_heads.at(io, &g, rows) + 12 * try few_heads.at(io, &g, rows);
        m[4] = 41 * try gates.at(io, &g, rows);
        m[5] = 84 * try time(io, Sites.most, 0, "{d} rows, streams", .{rows}, &sites);
        m[6] = try dense.at(io, &g, @intCast(rows)) + try time(io, Head.most, 0, "{d} rows, head", .{rows}, &top);
        for ([_]c_int{ 384, 0 }, m[7..9]) |most, *x| {
            experts.planned = most;
            // Up to `decode_rows` rows there is only the plan.
            x.* = 41 * try half(io, &g, &w, s, false);
        }
    }
    // For the script that chooses the cap, a line a load.
    for (at, ms) |c, m| {
        std.debug.print("crowd {d} {d}", .{ c.parts * c.users, c.rows() });
        for (m) |x| std.debug.print(" {d:.2}", .{x / 1e3});
        std.debug.print("\n", .{});
    }
    std.debug.print("crowd-names", .{});
    for (names) |n| std.debug.print("|{s}", .{n});
    std.debug.print("\n", .{});
}

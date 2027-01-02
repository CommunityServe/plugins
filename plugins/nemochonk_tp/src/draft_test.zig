//! Draft rounds against plain steps, on one rank and on two in one process, with the server's own caches.
const std = @import("std");
const testing = std.testing;
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const Scope = kit.mlx_scope.Scope;
const plugin = @import("../plugin.zig");
const draft = @import("draft.zig");
const KVCache = kit.testing.kv_cache.KVCache;
const Entry = kit.testing.cache_ops.Entry;
const Caches = kit.testing.cache_ops.For(Entry);
const MockGroup = kit.testing.tensor_group.MockGroup;
const Loaded = kit.testing.conformance.Loaded;
const Resident = kit.weights.resident.Resident;
const loadWeights = kit.weights.load.loadWeights;
const Array = mlx.mlx_array;
const Model = plugin.Model;

pub const drafting: plugin.FixtureOptions = .{ .mtp = true, .heads = 4, .gdp_heads = 4 };
const small: plugin.FixtureOptions = .{ .mtp = true, .heads = 4, .gdp_heads = 4, .dtype = .BF16, .topk = 16, .moe_intermediate = 128, .mxfp4_experts = true };

/// The host's side of one request: its caches, and what it does with them around a round.
const Request = struct {
    m: *Model,
    id: u32,
    kv: KVCache,
    ssm: []Entry,
    slot: Caches.Slot,
    pos: u32 = 0,

    fn open(m: *Model, id: u32) !*Request {
        const self = try testing.allocator.create(Request);
        errdefer testing.allocator.destroy(self);
        const ssm = try testing.allocator.alloc(Entry, m.w.blocks.len);
        errdefer testing.allocator.free(ssm);
        @memset(ssm, .{});
        self.* = .{ .m = m, .id = id, .kv = try .init(testing.allocator, @intCast(m.w.blocks.len)), .ssm = ssm, .slot = undefined };
        self.slot = .{ .kv = &self.kv, .ssm = ssm };
        return self;
    }

    fn close(self: *Request) void {
        draft.releaseSlot(self.m, self.id);
        self.kv.deinit();
        for (self.ssm) |e| for ([_]Array{ e.conv_state, e.ssm_state, e.spec_state_seq, e.spec_conv_input }) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        testing.allocator.free(self.ssm);
        testing.allocator.destroy(self);
    }

    /// A prompt or one plain step: the trunk's next token.
    fn run(self: *Request, tokens: []const u32, mode: abi.Mode) !u32 {
        var out: abi.ForwardOut = .{};
        const v = plugin.table.forward(self.m, &.{
            .mode = mode,
            .rows = @intCast(tokens.len),
            .tokens = .of(tokens),
            .slots = .of(&.{self.id}),
            .positions = .of(&.{self.pos}),
            .caches = .of(&.{self.slot.handle()}),
            .cache_ops = &Caches.ops,
            .prefill = mode == .prefill,
        }, &out);
        if (!v.isOk()) {
            std.debug.print("forward: {s}\n", .{v.why.slice()});
            return error.ForwardFailed;
        }
        const logits: Array = .{ .ctx = out.logits.ctx };
        defer _ = mlx.mlx_array_free(logits);
        try mlx.check(mlx.mlx_array_eval(logits));
        self.pos += @intCast(tokens.len);
        var best: u32 = 0;
        const x = (mlx.mlx_array_data_float32(logits) orelse return error.NoData)[0..self.m.cfg.vocab_size];
        for (x, 0..) |a, i| if (a > x[best]) {
            best = @intCast(i);
        };
        return best;
    }

    fn ask(self: *Request, t1: *const [1]u32, o: Opts) abi.Forward {
        return .{
            .mode = .verify,
            .rows = 1,
            .tokens = .of(t1),
            .slots = .of((&self.id)[0..1]),
            .positions = .of((&self.pos)[0..1]),
            .caches = undefined,
            .cache_ops = &Caches.ops,
            .accept_cap = o.cap,
            .draft_ids = .of(o.copy),
            .stop_ids = .of(o.stops),
            .round_ms = .of(o.ms),
            .draft_temperature = o.temperature,
            .draft_seed = 7,
            .settles_round = true,
        };
    }

    /// The host's rows rule after a round.
    fn settle(self: *Request, committed: u32, position: u64) !void {
        try testing.expectEqual(@as(u64, self.pos) + committed, position);
        for (self.kv.entries) |*e| if (e.initialized and e.offset >= self.pos) try testing.expect(e.offset >= position);
        try self.kv.truncate(@intCast(position), self.m.s);
        self.pos = @intCast(position);
    }
};

const Opts = struct {
    cap: u32 = 3,
    copy: []const u32 = &.{},
    stops: []const u32 = &.{},
    ms: []const f32 = &.{},
    temperature: f32 = 0,
};

/// One greedy round of `rs`, as the host drives it: a lone request through `step`.
fn round(rs: []const *Request, t1s: []const u32, opts: []const Opts, out: []abi.Round) !void {
    var fs: [draft.MAX_LANES]abi.Forward = undefined;
    var handles: [draft.MAX_LANES][1]abi.Handle = undefined;
    var firsts: [draft.MAX_LANES][1]u32 = undefined;
    var outs: [draft.MAX_LANES]abi.ForwardOut = @splat(.{});
    for (rs, t1s, opts, 0..) |r, t1, o, i| {
        handles[i] = .{r.slot.handle()};
        firsts[i] = .{t1};
        fs[i] = r.ask(&firsts[i], o);
        fs[i].caches = .of(&handles[i]);
    }
    const h = &draft.hooks;
    const v = if (rs.len == 1) h.step(rs[0].m, &fs[0], &outs[0]) else h.step_group.?(rs[0].m, &fs, &outs, @intCast(rs.len));
    if (!v.isOk()) {
        std.debug.print("round: {s}\n", .{v.why.slice()});
        return error.RoundFailed;
    }
    for (rs, outs[0..rs.len], out) |r, o, *x| {
        x.* = o.round;
        try r.settle(x.n, x.position);
    }
}

/// An open check of one request, as a sampled request has it.
const Checked = struct {
    round: abi.Round,
    law: Array,
    logits: Array,

    fn open(r: *Request, t1: u32, o: Opts) !Checked {
        const first = [1]u32{t1};
        const handle = [1]abi.Handle{r.slot.handle()};
        var f = r.ask(&first, o);
        f.caches = .of(&handle);
        var out: abi.ForwardOut = .{};
        const v = draft.hooks.verify.?(r.m, &f, &out);
        if (!v.isOk()) {
            std.debug.print("verify: {s}\n", .{v.why.slice()});
            return error.VerifyFailed;
        }
        const self: Checked = .{ .round = out.round, .law = .{ .ctx = out.draft_probs.ctx }, .logits = .{ .ctx = out.logits.ctx } };
        for ([_]Array{ self.law, self.logits }) |x| if (x.ctx != null) try mlx.check(mlx.mlx_array_eval(x));
        return self;
    }

    fn finish(self: *Checked, r: *Request, accepted: u32) !void {
        var out: abi.ForwardOut = .{};
        const v = draft.hooks.finish.?(r.m, accepted, &out);
        if (!v.isOk()) return error.FinishFailed;
        try r.settle(1 + accepted, out.round.position);
        for ([_]Array{ self.law, self.logits }) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        self.* = undefined;
    }
};

const prompts = [_][]const u32{
    &.{ 3, 9, 27, 41, 12, 7, 33, 50, 18 },
    &.{ 60, 2, 5, 44, 21 },
    &.{ 8, 8, 31, 14, 55, 6, 1, 0, 17, 29, 36, 40, 52, 11 },
};
const LONG = 20;

fn plain(m: *Model, prompt: []const u32, out: []u32) !void {
    const r = try Request.open(m, 90);
    defer r.close();
    out[0] = try r.run(prompt, .prefill);
    for (out[1..], out[0 .. out.len - 1]) |*next, t| next.* = try r.run(&.{t}, .decode);
}

/// The reply of plain steps, by rounds whose drafts are the head's, or a copy of `truth` wrong at its third token.
fn byRounds(m: *Model, prompt: []const u32, truth: []const u32, copies: bool) !void {
    const r = try Request.open(m, 1);
    defer r.close();
    var t1 = try r.run(prompt, .prefill);
    var at: usize = 0;
    while (at + 5 < truth.len) {
        try testing.expectEqual(truth[at], t1);
        const copy = [_]u32{ truth[at + 1], truth[at + 2], truth[at + 3] ^ 1 };
        var got: [1]abi.Round = undefined;
        try round(&.{r}, &.{t1}, &.{.{ .copy = if (copies) &copy else &.{} }}, &got);
        try testing.expectEqual(4, got[0].rows);
        try testing.expectEqual(got[0].accepted + 1, got[0].n);
        if (copies) try testing.expectEqual(2, got[0].accepted);
        try testing.expectEqualSlices(u32, truth[at..][0..got[0].n], got[0].tokens[0..got[0].n]);
        at += got[0].n;
        t1 = got[0].next_token;
    }
    try testing.expectEqual(truth[at], t1);
}

/// Prompts of three requests in one round after another: the head's drafts, copies, a last token and a stop.
fn byGroups(m: *Model, truths: []const [LONG]u32) !void {
    var rs: [prompts.len]*Request = undefined;
    var t1s: [prompts.len]u32 = undefined;
    for (&rs, &t1s, prompts, 0..) |*r, *t1, p, i| {
        r.* = try Request.open(m, @intCast(i + 1));
        t1.* = try r.*.run(p, .prefill);
    }
    defer for (rs) |r| r.close();
    var at: [prompts.len]usize = @splat(0);
    for (0..6) |turn| {
        var opts: [prompts.len]Opts = @splat(.{});
        const copy = truths[1][at[1] + 1 ..][0..2];
        if (turn != 2) opts[1].copy = copy;
        if (turn == 3) opts[2].cap = 0;
        if (turn == 4) opts[1].stops = copy[1..2];
        var got: [prompts.len]abi.Round = undefined;
        try round(&rs, &t1s, &opts, &got);
        for (got, &t1s, &at, truths, 0..) |g, *t1, *pos, truth, i| {
            try testing.expectEqualSlices(u32, truth[pos.*..][0..g.n], g.tokens[0..g.n]);
            pos.* += g.n;
            t1.* = g.next_token;
            try testing.expectEqual(truth[pos.*], t1.*);
            if (i == 2 and turn == 3) try testing.expectEqual(1, g.rows);
        }
        // Kept whole, but for a stop token, which comes back as the next one.
        if (turn != 2) try testing.expectEqual(@as(u32, if (turn == 4 and copy[0] == copy[1]) 0 else if (turn == 4) 1 else 2), got[1].accepted);
    }
}

fn near(got: Array, want: Array, tol: f32) !void {
    try testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
    const n = mlx.mlx_array_size(want);
    const a = (mlx.mlx_array_data_float32(got) orelse return error.NoData)[0..n];
    const b = (mlx.mlx_array_data_float32(want) orelse return error.NoData)[0..n];
    for (a, b) |x, y| try testing.expectApproxEqAbs(y, x, tol);
}

/// The law of the same drafts from rounded weights: close words can swap at the end of the shortlist, the others agree.
fn nearLaw(got: Array, want: Array, tol: f32) !void {
    const sh = mlx.getShape(want);
    const words: usize = @intCast(sh[1]);
    const a = mlx.mlx_array_data_float32(got) orelse return error.NoData;
    const b = mlx.mlx_array_data_float32(want) orelse return error.NoData;
    for (0..@intCast(sh[0])) |r| {
        var kept: u32 = 0;
        var swapped: u32 = 0;
        for (a[r * words ..][0..words], b[r * words ..][0..words]) |x, y| {
            if (x == 0 and y == 0) continue;
            if (x == 0 or y == 0) {
                swapped += 1;
                continue;
            }
            kept += 1;
            try testing.expectApproxEqAbs(y, x, tol);
        }
        errdefer std.debug.print("row {d}: {d} words in both, {d} in one\n", .{ r, kept, swapped });
        try testing.expect(if (tol < 1e-3) swapped == 0 else swapped <= 4 and kept >= 12);
    }
}

/// Drafts, their law and the trunk's logits after a prompt, steps, copies and rejected drafts are those after one prompt of
/// the same tokens.
fn sameHistory(m: *Model, truth: []const u32, tol: f32) !void {
    const prompt = prompts[0];
    const a = try Request.open(m, 1);
    defer a.close();
    var t1 = try a.run(prompt[0..4], .prefill);
    t1 = try a.run(prompt[4..], .prefill);
    var at: usize = 0;
    for (0..2) |_| {
        t1 = try a.run(&.{t1}, .decode);
        at += 1;
    }
    var got: [1]abi.Round = undefined;
    const wrong = [_]u32{ truth[at + 1], truth[at + 2] ^ 1, 5 };
    try round(&.{a}, &.{t1}, &.{.{ .copy = &wrong }}, &got);
    at += got[0].n;
    var open = try Checked.open(a, got[0].next_token, .{ .temperature = 1 });
    try open.finish(a, 0);
    at += 1;
    t1 = try a.run(&.{truth[at]}, .decode);
    at += 1;
    try testing.expectEqual(truth[at], t1);

    const b = try Request.open(m, 2);
    defer b.close();
    const whole = try std.mem.concat(testing.allocator, u32, &.{ prompt, truth[0..at] });
    defer testing.allocator.free(whole);
    try testing.expectEqual(t1, try b.run(whole, .prefill));

    var x = try Checked.open(a, t1, .{ .temperature = 1 });
    var y: Checked = undefined;
    {
        errdefer x.finish(a, 0) catch {};
        try testing.expectEqual(4, x.round.n);
        try testing.expectEqualSlices(c_int, &.{ 3, @intCast(m.cfg.vocab_size) }, mlx.getShape(x.law));
        const p = mlx.mlx_array_data_float32(x.law) orelse return error.NoData;
        for (0..3) |k| {
            var sum: f32 = 0;
            for (p[k * m.cfg.vocab_size ..][0..m.cfg.vocab_size]) |v| sum += v;
            try testing.expectApproxEqAbs(1, sum, 1e-4);
            try testing.expect(p[k * m.cfg.vocab_size + x.round.tokens[k + 1]] > 0);
        }
    }
    var law = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(law);
    var logits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(logits);
    _ = mlx.mlx_array_set(&law, x.law);
    _ = mlx.mlx_array_set(&logits, x.logits);
    const ids = x.round.tokens;
    try x.finish(a, 3);
    y = try Checked.open(b, t1, .{ .temperature = 1 });
    defer y.finish(b, 3) catch {};
    try testing.expectEqualSlices(u32, ids[0..4], y.round.tokens[0..4]);
    try nearLaw(law, y.law, tol);
    try near(logits, y.logits, tol * 100);
}

/// A request that comes back with its caches but another history (a restored prompt) drafts from its first step on.
fn restored(m: *Model, truth: []const u32) !void {
    const r = try Request.open(m, 1);
    defer r.close();
    const t1 = try r.run(prompts[0], .prefill);
    draft.releaseSlot(m, 1);
    r.id = 5;
    var got: [1]abi.Round = undefined;
    try round(&.{r}, &.{t1}, &.{.{}}, &got);
    try testing.expectEqual(1, got[0].rows);
    try testing.expectEqual(truth[1], got[0].next_token);
    try round(&.{r}, &.{got[0].next_token}, &.{.{}}, &got);
    try testing.expectEqual(4, got[0].rows);
    // A check nobody finishes goes with its request.
    const open = try Checked.open(r, got[0].next_token, .{});
    for ([_]Array{ open.law, open.logits }) |x| if (x.ctx != null) {
        _ = mlx.mlx_array_free(x);
    };
    draft.releaseSlot(m, 5);
    try testing.expect(m.drafter.?.open == null);
    try testing.expectEqual(0, m.drafter.?.slots.items.len);
}

/// Plain steps cost the head nothing more once a request has never asked for a round, and leave one that has its history.
fn quiet(m: *Model) !void {
    var truth: [48]u32 = undefined;
    try plain(m, prompts[1], &truth);
    for ([_]bool{ false, true }) |drafted| {
        const r = try Request.open(m, 1);
        defer r.close();
        try testing.expectEqual(truth[0], try r.run(prompts[1], .prefill));
        var at: usize = 0;
        var got: [1]abi.Round = undefined;
        if (drafted) {
            try round(&.{r}, &.{truth[0]}, &.{.{}}, &got);
            at = got[0].n;
        }
        for (0..36) |_| {
            try testing.expectEqual(truth[at + 1], try r.run(&.{truth[at]}, .decode));
            at += 1;
        }
        const s = m.drafter.?.slots.items[0];
        try testing.expectEqual(drafted, s.cache.len > 0);
        try testing.expectEqual(drafted, s.last != null);
        for (0..2) |turn| {
            try round(&.{r}, &.{truth[at]}, &.{.{}}, &got);
            try testing.expectEqual(@as(u32, if (drafted or turn > 0) 4 else 1), got[0].rows);
            try testing.expectEqualSlices(u32, truth[at..][0..got[0].n], got[0].tokens[0..got[0].n]);
            at += got[0].n;
            try testing.expectEqual(truth[at], got[0].next_token);
        }
    }
}

fn everything(m: *Model, truths: []const [LONG]u32, tol: f32) !void {
    var again: [LONG]u32 = undefined;
    try plain(m, prompts[0], &again);
    try testing.expectEqualSlices(u32, &truths[0], &again);
    for ([_]bool{ false, true }) |copies| try byRounds(m, prompts[0], &truths[0], copies);
    try byGroups(m, truths);
    try sameHistory(m, &truths[0], tol);
    try restored(m, &truths[0]);
    try quiet(m);
}

// `MockGroup` joins the last axis, the ABI the first.
fn gatherRows(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
    const rc: *MockGroup.RankCtx = @ptrCast(@alignCast(ctx.?));
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();
    const part: Array = .{ .ctx = x.ctx };
    const flat = sc.reshape(part, &.{-1}) catch return .refuse(.failed, "flatten gather input");
    var joined: abi.Array = .{};
    const v = rc.group.distOps(rc.rank).all_gather(ctx, .{ .ctx = flat.ctx }, &joined);
    if (!v.isOk()) return v;
    defer _ = mlx.mlx_array_free(.{ .ctx = joined.ctx });
    const rows = sc.reshape(.{ .ctx = joined.ctx }, &.{ -1, mlx.getShape(part)[1] }) catch return .refuse(.failed, "reshape gather output");
    out.* = .{ .ctx = sc.out(rows).ctx };
    return .ok;
}

const Side = struct {
    group: *MockGroup,
    m: *Model,
    truths: []const [LONG]u32,
    tol: f32,
    err: ?anyerror = null,

    fn run(self: *Side, rank: u32) void {
        if (!self.group.enter(rank)) return;
        defer self.group.leave(rank);
        const s = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(s);
        const saved = self.m.s;
        self.m.s = s;
        defer self.m.s = saved;
        everything(self.m, self.truths, self.tol) catch |e| {
            if (@errorReturnTrace()) |t| std.debug.dumpErrorReturnTrace(t);
            self.err = e;
            self.group.abort();
        };
    }
};

fn prove(opts: plugin.FixtureOptions, gpu: bool, tol: f32) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pack = try Loaded.openWith(testing.io, a, "nemochonk_tp", &plugin.table, try plugin.fixtureWith(a, 1, opts), .{ .gpu = gpu });
    defer pack.close();
    const whole: *Model = @ptrCast(@alignCast(pack.model));
    var truths: [prompts.len][LONG]u32 = undefined;
    for (&truths, prompts) |*t, p| try plain(whole, p, t);
    try everything(whole, &truths, tol);
    if (gpu) return;

    var group: MockGroup = undefined;
    group.init(2, pack.stream);
    defer group.deinit();
    var ops: [2]abi.DistOps = undefined;
    var sides: [2]Side = undefined;
    var loaded: usize = 0;
    defer for (sides[0..loaded]) |side| plugin.table.unload(side.m);
    for (&sides, &ops, 0..) |*side, *op, rank| {
        op.* = group.distOps(@intCast(rank));
        op.all_gather = &gatherRows;
        // A load takes its tensors out of the map.
        var res = Resident.adopt(try loadWeights(testing.io, testing.allocator, pack.staged.path));
        defer res.deinit();
        const src = res.source();
        side.* = .{ .group = &group, .truths = &truths, .tol = tol, .m = try plugin.loadModel(&.{
            .model_dir = .of(pack.staged.path),
            .dir = &pack.staged.dir,
            .parsed = &pack.parsed,
            .stream_kind = .cpu,
            .stream = .{ .ctx = pack.stream.ctx },
            .weights = &src,
            .dist = op,
        }) };
        loaded += 1;
    }
    var threads: [2]std.Thread = undefined;
    for (&threads, &sides, 0..) |*t, *side, rank| t.* = try std.Thread.spawn(.{}, Side.run, .{ side, @as(u32, @intCast(rank)) });
    for (threads) |t| t.join();
    for (sides) |side| if (side.err) |e| return e;
}

test "nemochonk drafts: rounds give plain steps' tokens, and any mix of steps leaves the history of one prompt, on one and two ranks" {
    try prove(drafting, false, 1e-4);
}

test "nemochonk drafts: Metal rounds of BF16 weights give plain steps' tokens" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try prove(small, true, 0.02);
}

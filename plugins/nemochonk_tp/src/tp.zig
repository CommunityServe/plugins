//! NemoChonk tensor ranks reduce mixer and feed-forward partials in F32 before the residual or latent norm.
//! copied_from: mlx-serve src/plugins/nemochonk/tp.zig at 18091d328, imports rewired to the plugin kit.

const std = @import("std");
const builtin = @import("builtin");
const abi = @import("mlx_serve").abi.plugin;
const mlx = @import("mlx_serve").mlx;
const Scope = @import("mlx_serve").mlx_scope.Scope;
const Array = mlx.mlx_array;
const Tp = @import("mlx_serve").bases.tp.Tp;
const Linear = @import("weights.zig").Linear;
const levers = @import("levers.zig");

pub const Rank = struct {
    group: Tp = .{},
    /// Submits each sum as it is made: the caller has other work to queue before the first reader of the result.
    eager: bool = false,
    sim_f32_partials: if (builtin.is_test) bool else void = if (builtin.is_test) false else {},

    pub inline fn f32Partials(self: Rank) bool {
        return builtin.is_test and self.sim_f32_partials;
    }

    pub inline fn projectPartial(self: Rank, sc: *Scope, w: *const Linear, x: Array) !Array {
        if (!self.f32Partials()) return try w.narrow(sc, x, .float32) orelse w.forward(sc, x);
        const xf = try sc.astype(x, .float32);
        if (w.s.ctx == null) return sc.matmul(xf, try sc.astype(w.w, .float32));
        var y = mlx.mlx_array_new();
        const out = try sc.res(mlx.mlx_quantized_matmul(&y, xf, w.w, w.s, w.b, true, .some(@intCast(w.group_size)), .some(@intCast(w.bits)), w.mode.cstr(), sc.s), &y);
        if (mlx.mlx_array_dtype(out) != .float32) return error.RoundedProjectionPartial;
        return out;
    }

    pub inline fn projectSum(self: Rank, sc: *Scope, w: *const Linear, x: Array) !Array {
        const reduced = try self.sum(sc, try self.projectPartial(sc, w, x));
        // A narrow step's partials stay F32 through the sum.
        if (!self.f32Partials() and !w.narrow_rows) return reduced;
        const dt = mlx.mlx_array_dtype(if (w.s.ctx == null) w.w else x);
        return if (mlx.mlx_array_dtype(reduced) == dt) reduced else sc.astype(reduced, dt);
    }

    pub fn fromLoadCtx(ctx: *const abi.LoadCtx) !Rank {
        const group = try Tp.fromLoadCtx(ctx);
        if (ctx.tp_size > 1 and ctx.distOps() == null) return error.DistMissingCollectives;
        if (ctx.tp_size != 0 and (ctx.tp_size != group.world_size or ctx.tp_rank != group.rank))
            return error.DistRankMismatch;
        return .{ .group = group };
    }

    pub fn active(self: Rank) bool {
        return self.group.active();
    }

    pub fn worker(self: Rank) bool {
        return self.group.rank != 0;
    }

    pub fn part(self: Rank, width: u32) !u32 {
        if (width % self.group.world_size != 0) return error.DistShardUneven;
        return width / self.group.world_size;
    }

    pub fn sum(self: Rank, sc: *Scope, x: Array) !Array {
        if (!self.active()) return x;
        const dt = mlx.mlx_array_dtype(x);
        // One BF16 add rounds like the F32 sum and its cast. More ranks would round between their adds.
        const same = dt == .float32 or (dt == .bfloat16 and levers.active.wire == .bf16 and self.group.world_size == 2);
        const input = if (same) x else try sc.astype(x, .float32);
        const ops = self.group.ops.?;
        var out: abi.Array = .{};
        const v = ops.all_sum(ops.ctx, .{ .ctx = input.ctx }, &out);
        if (!v.isOk() or out.ctx == null) return error.DistCollectiveFailed;
        const reduced = try sc.keep(.{ .ctx = out.ctx });
        // Never the cast: submitted together, the GPU would wait for the link before the work queued next.
        if (self.eager) try submit(&.{reduced});
        return if (same) reduced else sc.astype(reduced, dt);
    }

    /// Whether every rank has the words `mine`. Ranks with other weights or picks would add parts of different sums.
    pub fn sameWords(self: Rank, s: mlx.mlx_stream, mine: levers.Words) !bool {
        var sc = Scope.init(std.heap.c_allocator, s);
        defer sc.deinit();
        const all = try self.gatherRows(&sc, try sc.keep(mlx.mlx_array_new_data(&mine, &.{ 1, mine.len }, 2, .int32)));
        try mlx.check(mlx.mlx_array_eval(all));
        const got = (mlx.mlx_array_data_int32(all) orelse return error.NoData)[0..mlx.mlx_array_size(all)];
        if (got.len != mine.len * self.group.world_size) return error.DistCollectiveFailed;
        for (0..self.group.world_size) |r| if (!std.mem.eql(i32, &mine, got[r * mine.len ..][0..mine.len])) return false;
        return true;
    }

    fn transposeContiguous(sc: *Scope, x: Array) !Array {
        const t = try sc.transpose(x, &.{ 1, 0 });
        var c = mlx.mlx_array_new();
        return sc.res(mlx.mlx_contiguous(&c, t, false, sc.s), &c);
    }

    /// Every rank's `[n, ...]` rows, rank 0's first: `[size * n, ...]`.
    pub fn gatherRows(self: Rank, sc: *Scope, x: Array) !Array {
        const ops = self.group.ops.?;
        var out: abi.Array = .{};
        const v = ops.all_gather(ops.ctx, .{ .ctx = x.ctx }, &out);
        if (!v.isOk() or out.ctx == null) return error.DistCollectiveFailed;
        return sc.keep(.{ .ctx = out.ctx });
    }

    pub fn gather(self: Rank, sc: *Scope, logits: Array) !Array {
        if (!self.active()) return logits;
        const input = try transposeContiguous(sc, logits);
        return transposeContiguous(sc, try self.gatherRows(sc, input));
    }
};

/// Starts work now, so the next piece is built while it runs.
pub fn submit(xs: []const Array) !void {
    const vec = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_async_eval(vec));
}

const testing = std.testing;
const plugin = @import("../plugin.zig");
const dsa = @import("dsa.zig");
const moe = @import("moe.zig");
const rank_bytes = @import("rank_bytes.zig");
const MockGroup = @import("mlx_serve").testing.tensor_group.MockGroup;
const conformance = @import("mlx_serve").testing.conformance;
const Loaded = conformance.Loaded;
const cache = @import("sdk/test_cache.zig");
const parity = @import("mlx_serve").testing.parity;
const Resident = @import("mlx_serve").weights.resident.Resident;
const loadWeights = @import("mlx_serve").weights.load.loadWeights;
const quant = @import("mlx_serve").abi.quant;

pub fn open(a: std.mem.Allocator, opts: plugin.FixtureOptions) !Loaded {
    var tensor = opts;
    tensor.gdp_heads = @max(4, opts.gdp_heads);
    tensor.heads = @max(4, opts.heads);
    return Loaded.open(testing.io, a, "nemochonk", &plugin.table, try plugin.fixtureWith(a, 1, tensor));
}

fn loadCtx(pack: *const Loaded, src: *const quant.Source, ops: ?*const abi.DistOps) abi.LoadCtx {
    return .{
        .model_dir = .of(pack.staged.path),
        .dir = &pack.staged.dir,
        .parsed = &pack.parsed,
        .stream_kind = .of(mlx.streamIsGpu(pack.stream)),
        .stream = .{ .ctx = pack.stream.ctx },
        .weights = src,
        .dist = ops,
    };
}

fn resident(pack: *const Loaded) !Resident {
    return Resident.adopt(try loadWeights(testing.io, testing.allocator, pack.staged.path));
}

pub fn loadTestRank(pack: *const Loaded, ops: *const abi.DistOps) !*plugin.Model {
    var res = try resident(pack);
    defer res.deinit();
    const m = try plugin.loadModel(&loadCtx(pack, &res.source(), ops));
    errdefer plugin.table.unload(m);
    try expectRankBytes(&pack.parsed, pack.staged.path, ops, m);
    // Some of the stand-in groups run one rank after the other and count a step's collectives.
    m.words = null;
    return m;
}

pub fn expectRankBytes(parsed: *const abi.Parsed, path: []const u8, ops: *const abi.DistOps, m: *const plugin.Model) !void {
    const bill = if (rank_bytes.host_asks) plugin.table.dist.?.rankBytes() orelse return error.MissingRankBytes else &rank_bytes.rankBytes;
    var billed: u64 = 0;
    const v = if (comptime @TypeOf(bill) == *const @TypeOf(rank_bytes.rankBytes)) bill(parsed, .of(path), .of("{}"), ops.rank, ops.world_size, &billed) else bill(parsed, .of(path), ops.rank, ops.world_size, &billed);
    if (!v.isOk()) {
        std.debug.print("{s}: {s}\n", .{ path, v.why.slice() });
        return error.RankBytesRefused;
    }
    const held = try heldBytes(m);
    // Packed and int8 copies are billed at their worst case, and the drafts' output layer is a GPU's only.
    if (levers.active.pack == .off and levers.active.int8 == .off and m.mtp == null) try testing.expectEqual(held, billed) else try testing.expect(held <= billed);
}

/// The Metal and GB10 BF16 heads read the trunk directly. The CPU test stream also builds a fallback transpose, left out here.
fn heldBytes(m: *const plugin.Model) !u64 {
    var trunk = try m.w.arrays(.{});
    defer trunk.deinit(std.heap.c_allocator);
    if (m.mtp) |*h| try h.collect(&trunk);
    var held: u64 = 0;
    if (m.drafter) |d| if (d.coarse) |c| try trunk.appendSlice(std.heap.c_allocator, &c.parts);
    for (trunk.items) |x| held += mlx.mlx_array_size(x) * mlx.mlx_array_itemsize(x);
    return held;
}

pub fn freeOut(out: *abi.ForwardOut) void {
    for ([_]abi.Array{ out.logits, out.hidden }) |x| if (x.ctx != null) {
        _ = mlx.mlx_array_free(.{ .ctx = x.ctx });
    };
    out.* = .{};
}

/// Keep the lazy boundary visible to the bench, which drains the greedy pick with the logits.
pub fn build(m: *plugin.Model, tokens: []const u32, pos: u32, ops: *const abi.CacheOps, handle: abi.Handle, opts: struct {
    mode: abi.Mode,
    logits: abi.Logits,
    want_hidden: bool,
    eval_every: u32,
    media: abi.Array = .{},
    /// The ids as the host's overlapped steps bring them, instead of `tokens`.
    ids: abi.Array = .{},
}) !abi.ForwardOut {
    return buildForward(m, &.{
        .mode = opts.mode,
        .rows = @intCast(tokens.len),
        .tokens = .of(if (opts.ids.ctx != null) &.{} else tokens),
        .ids = opts.ids,
        .logits = opts.logits,
        .want_hidden = opts.want_hidden,
        .slots = .of(&.{0}),
        .positions = .of(&.{pos}),
        .caches = .of(&.{handle}),
        .cache_ops = ops,
        .eval_every = opts.eval_every,
        .media = opts.media,
    });
}

fn buildForward(m: *plugin.Model, f: *const abi.Forward) !abi.ForwardOut {
    var out: abi.ForwardOut = .{};
    const v = plugin.table.forward(m, f, &out);
    if (!v.isOk()) {
        freeOut(&out);
        std.debug.print("nemochonk forward failed with {s}\n", .{v.why.slice()});
        return error.ForwardFailed;
    }
    return out;
}

pub const Step = struct {
    model: *plugin.Model,
    state: cache.TestCache,
    eval_every: u32 = 2,
    media: Array = .{},
    /// One-row steps bring their ids as an array.
    lazy: bool = false,
    picks: [1]?Array = .{null},
    out: abi.ForwardOut = .{},
    err: ?anyerror = null,

    pub fn clear(self: *Step) void {
        freeOut(&self.out);
        if (self.picks[0]) |idx| _ = mlx.mlx_array_free(idx);
        self.picks[0] = null;
    }

    fn attention(self: *Step, sc: *Scope, x: Array, pos: u32) !Array {
        const m = self.model;
        var parts: [1]Array = undefined;
        return dsa.forward(sc, &m.cfg, m.cfg.blocks[1], &m.w.blocks[1].mixer.dsa, x, &cache.ops, &.{self.state.handle()}, 1, &.{pos}, &self.picks, &parts, .{}, null);
    }

    pub fn forward(self: *Step, tokens: []const u32, pos: u32, logits: abi.Logits, leader: bool) !void {
        const ids: Array = if (self.lazy and tokens.len == 1) mlx.mlx_array_new_data(tokens.ptr, &.{ 1, 1 }, 2, .int32) else .{};
        defer if (ids.ctx != null) {
            _ = mlx.mlx_array_free(ids);
        };
        self.out = try build(self.model, tokens, pos, &cache.ops, self.state.handle(), .{
            .mode = if (pos == 0) .prefill else .decode,
            .logits = logits,
            .want_hidden = leader,
            .eval_every = self.eval_every,
            .media = .{ .ctx = self.media.ctx },
            .ids = .{ .ctx = ids.ctx },
        });
        try self.eval();
    }

    fn eval(self: *Step) !void {
        for ([_]abi.Array{ self.out.logits, self.out.hidden }) |x| if (x.ctx != null) {
            try mlx.check(mlx.mlx_array_eval(.{ .ctx = x.ctx }));
        };
    }

    pub fn run(self: *Step, group: *MockGroup, rank: u32, tokens: []const u32, pos: u32, logits: abi.Logits) void {
        if (!group.enter(rank)) return;
        defer group.leave(rank);
        const s = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(s);
        const saved = self.model.s;
        self.model.s = s;
        defer self.model.s = saved;
        self.forward(tokens, pos, logits, rank == 0) catch |err| {
            self.err = err;
            group.abort();
        };
    }
};

fn expectRelative(got: []const f32, want: []const f32) !void {
    var err: f64 = 0;
    var norm: f64 = 0;
    for (got, want) |g, w| {
        const d: f64 = g - w;
        err += d * d;
        norm += w * w;
    }
    try testing.expect(@sqrt(err / norm) < 1e-2);
}

// CPU GatherMM only accepts F32. Widen the banks (the MTP head's too) losslessly after loading the BF16 slices.
pub fn cpuBanks(m: *plugin.Model) !void {
    try cpuBank(m, &m.w.blocks[1].ffn.moe);
    if (m.mtp) |*h| if (h.ffn == .moe) try cpuBank(m, &h.ffn.moe);
}

fn cpuBank(m: *plugin.Model, w: *@import("weights.zig").MoeWeights) !void {
    var sc = Scope.init(testing.allocator, m.s);
    defer sc.deinit();
    for ([_]*Array{ &w.w1.w, &w.w2.w }) |bank| {
        try testing.expectEqual(.bfloat16, mlx.mlx_array_dtype(bank.*));
        const f = try sc.astype(bank.*, .float32);
        try mlx.check(mlx.mlx_array_eval(f));
        _ = mlx.mlx_array_free(bank.*);
        bank.* = sc.out(f);
    }
}

fn gdpWidths(cfg: *const plugin.config.Config) [6]u32 {
    const h = cfg.gdp_num_heads;
    const q = h * cfg.gdp_qk_head_dim;
    const gate = h * cfg.gdp_v_head_dim;
    const k = cfg.gdp_num_householder;
    return .{ q, q * k, gate * k, gate, h, h * k };
}

// Join each projection across ranks before putting the fused sequence back together.
fn join(sc: *Scope, parts: []const Array, axis: usize, widths: []const u32) !Array {
    const ax: c_int = @intCast(axis);
    if (widths.len == 0) return sc.concat(parts, ax);
    var slices: [6 * 4]Array = undefined;
    var start: c_int = 0;
    for (widths, 0..) |width, i| {
        const end = start + @as(c_int, @intCast(@divExact(width, parts.len)));
        for (parts, 0..) |part, r| slices[i * parts.len + r] = try sc.slice(part, axis, start, end);
        start = end;
    }
    for (parts) |part| try testing.expectEqual(start, mlx.getShape(part)[axis]);
    return sc.concat(slices[0 .. widths.len * parts.len], ax);
}

fn expectStates(ref: *const Step, steps: []const Step) !void {
    const cfg = &ref.model.cfg;
    const widths = gdpWidths(cfg);
    var sc = Scope.init(testing.allocator, ref.model.s);
    defer sc.deinit();
    var ssm: [4]Array = undefined;
    var conv: [4]Array = undefined;
    const heads: c_int = @intCast(@divExact(cfg.gdp_num_heads, steps.len));
    const channels: c_int = @intCast(@divExact(cfg.gdpConvDim(), steps.len));
    for (steps, 0..) |st, r| {
        ssm[r] = st.state.layers[0].ssm;
        conv[r] = st.state.layers[0].conv;
        try testing.expectEqualSlices(c_int, &.{ 1, heads, @intCast(cfg.gdp_v_head_dim), @intCast(cfg.gdp_qk_head_dim) }, mlx.getShape(ssm[r]));
        try testing.expectEqualSlices(c_int, &.{ 1, @intCast(cfg.gdp_conv_kernel - 1), channels }, mlx.getShape(conv[r]));
    }
    const whole = ref.state.layers[0];
    try testing.expect(try parity.maxAbsDiffF32(try sc.concat(ssm[0..steps.len], 1), whole.ssm, sc.s) <= 1e-4);
    try testing.expect(try parity.maxAbsDiffF32(try join(&sc, conv[0..steps.len], 2, widths[0..3]), whole.conv, sc.s) <= 1e-4);
}

// The cached V and the selected indices can both be strided views.
pub fn expectSameBits(sc: *Scope, a: Array, b: Array) !void {
    try testing.expectEqualSlices(c_int, mlx.getShape(a), mlx.getShape(b));
    try testing.expectEqual(mlx.mlx_array_dtype(a), mlx.mlx_array_dtype(b));
    var av = mlx.mlx_array_new();
    var bv = mlx.mlx_array_new();
    const bits_a = try sc.res(mlx.mlx_view(&av, a, .uint8, sc.s), &av);
    const bits_b = try sc.res(mlx.mlx_view(&bv, b, .uint8, sc.s), &bv);
    try testing.expect(try parity.qsaArraysAllEqual(bits_a, bits_b, sc.s));
}

fn expectAttention(ref: *Step, steps: []Step) !void {
    var sc = Scope.init(testing.allocator, ref.model.s);
    defer sc.deinit();
    const emb = ref.model.w.embed.w;
    for ([_]c_int{ 0, 7 }, [_]c_int{ 7, 8 }) |start, end| {
        defer ref.clear();
        defer for (steps) |*st| st.clear();
        const x = try sc.reshape(try sc.slice(emb, 0, start, end), &.{ 1, end - start, mlx.getShape(emb)[1] });
        const want = try ref.attention(&sc, x, @intCast(start));
        const picks = ref.picks[0] orelse return error.MissingTopk;
        try testing.expectEqualSlices(c_int, &.{ end - start, 4 }, mlx.getShape(picks));
        var sum: Array = .{};
        for (steps, 0..) |*st, r| {
            const part = try st.attention(&sc, x, @intCast(start));
            try expectSameBits(&sc, picks, st.picks[0] orelse return error.MissingTopk);
            try expectSameBits(&sc, ref.state.layers[1].k, st.state.layers[1].k);
            try expectSameBits(&sc, ref.state.layers[1].v, st.state.layers[1].v);
            const f = try sc.astype(part, .float32);
            sum = if (r == 0) f else try sc.add(sum, f);
        }
        if (mlx.mlx_array_dtype(emb) == .float32) {
            try testing.expect(try parity.maxAbsDiffF32(sum, want, sc.s) <= 1e-4);
        } else {
            try expectRelative(try parity.hostF32(sum), try parity.hostF32(try sc.astype(want, .float32)));
        }
    }
}

// MockGroup joins the last axis. Gather flat buffers to model the ABI's axis-zero concatenation.
pub fn mockGather(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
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

fn simulate(opts: plugin.FixtureOptions, check: enum { logits, duplicate, state, attention, batch, gpu_batch }) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const gpu = check == .gpu_batch;
    const a = arena.allocator();
    var pack = if (gpu) try Loaded.openWith(testing.io, a, "nemochonk", &plugin.table, try plugin.fixtureWith(a, 1, opts), .{ .gpu = true }) else try open(a, opts);
    defer pack.close();
    const whole: *plugin.Model = @ptrCast(@alignCast(pack.model));
    const widen_banks = opts.dtype == .BF16 and !opts.mxfp4_experts and check != .attention and !gpu;
    if (widen_banks) try cpuBanks(whole);
    const layers = whole.cfg.num_blocks;
    var sums = whole.cfg.gdpLayerCount() + whole.cfg.dsaLayerCount();
    for (whole.cfg.blocks[0..layers]) |block| if (block.ffn != .none) {
        sums += 1;
    };
    for ([_]u32{ 2, 4 }) |n| {
        var group: MockGroup = undefined;
        group.init(n, pack.stream);
        defer group.deinit();
        var ref: Step = .{ .model = whole, .state = try cache.TestCache.init(testing.allocator, layers) };
        defer ref.state.deinit();
        var steps: [4]Step = undefined;
        var loaded: usize = 0;
        defer for (steps[0..loaded]) |*st| {
            st.state.deinit();
            plugin.table.unload(st.model);
        };
        for (steps[0..n], 0..) |*st, r| {
            var ops = group.distOps(@intCast(r));
            ops.all_gather = &mockGather;
            // Duplicate the slice while keeping the mock rendezvous distinct.
            if (check == .duplicate) ops.rank = 0;
            const m = try loadTestRank(&pack, &ops);
            errdefer plugin.table.unload(m);
            if (widen_banks) try cpuBanks(m);
            st.* = .{ .model = m, .state = try cache.TestCache.init(testing.allocator, layers), .lazy = true };
            loaded += 1;
        }
        if (check == .batch or gpu) {
            try batchProof(&group, &ref, steps[0..n], opts);
            continue;
        }
        if (check == .attention) {
            try expectAttention(&ref, steps[0..n]);
            continue;
        }
        var pos: u32 = 0;
        const chunks = [_][]const u32{ &.{ 3, 17, 5, 42, 9, 61, 12 }, &.{25}, &.{31}, &.{55} };
        for (chunks, [_]abi.Logits{ .all_rows, .last_row, .last_row, .none }) |tokens, logits| {
            defer pos += @intCast(tokens.len);
            defer ref.clear();
            try ref.forward(tokens, pos, logits, true);
            group.resetStep();
            const before = group.collectives.load(.acquire);
            defer for (steps[0..n]) |*st| st.clear();
            var threads: [4]std.Thread = undefined;
            for (steps[0..n], 0..) |*st, r| {
                threads[r] = std.Thread.spawn(.{}, Step.run, .{ st, &group, @as(u32, @intCast(r)), tokens, pos, logits }) catch |e| {
                    group.abort();
                    for (threads[0..r]) |th| th.join();
                    return e;
                };
            }
            for (threads[0..n]) |th| th.join();
            for (steps[0..n]) |st| if (st.err) |e| return e;

            if (check == .state) try expectStates(&ref, steps[0..n]);
            try testing.expectEqual(sums + @as(u32, @intFromBool(logits != .none)), group.collectives.load(.acquire) - before);
            var sc = Scope.init(testing.allocator, pack.stream);
            defer sc.deinit();
            const hidden: Array = .{ .ctx = steps[0].out.hidden.ctx };
            try testing.expect(hidden.ctx != null);
            if (logits == .none) {
                try testing.expectEqual(.sum, group.op_kind);
                for (steps[0..n]) |st| {
                    try testing.expect(st.out.logits.ctx == null and st.out.hidden.ctx != null);
                    try expectSameBits(&sc, hidden, .{ .ctx = st.out.hidden.ctx });
                }
                continue;
            }
            try testing.expectEqual(.gather, group.op_kind);
            const got: Array = .{ .ctx = steps[0].out.logits.ctx };
            const want: Array = .{ .ctx = ref.out.logits.ctx };
            try testing.expect(got.ctx != null and want.ctx != null);
            try testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
            for (steps[1..n]) |st| {
                try testing.expect(st.out.logits.ctx != null);
                try expectSameBits(&sc, got, .{ .ctx = st.out.logits.ctx });
            }
            if (check == .duplicate) {
                try testing.expect(try parity.maxAbsDiffF32(got, want, pack.stream) > 1e-4);
                return;
            }
            if (opts.dtype == .F32) {
                try testing.expect(try parity.maxAbsDiffF32(got, want, pack.stream) <= 1e-4);
            } else {
                const actual = try parity.hostF32(got);
                const expected = try parity.hostF32(want);
                const proof = @import("proof_test.zig");
                const stats = try proof.cosineAndMaxDiff(actual, expected);
                try proof.expectLogitParity(actual, expected, whole.cfg.vocab_size, stats);
            }
        }
    }
}

pub const BatchRun = struct {
    slots: []const u32,
    positions: []const u32,
    tokens: []const u32,
    mode: abi.Mode,

    pub fn request(b: BatchRun, states: *[3]cache.TestCache, handles: *[3]abi.Handle, eval_every: u32) abi.Forward {
        for (b.slots, 0..) |id, i| handles[i] = states[id].handle();
        return .{
            .mode = b.mode,
            .rows = @intCast(@divExact(b.tokens.len, b.slots.len)),
            .tokens = .of(b.tokens),
            .slots = .of(b.slots),
            .positions = .of(b.positions),
            .caches = .of(handles[0..b.slots.len]),
            .cache_ops = &cache.ops,
            .eval_every = eval_every,
        };
    }

    pub fn call(b: BatchRun, step: *Step, states: *[3]cache.TestCache) !void {
        var handles: [3]abi.Handle = undefined;
        step.out = try buildForward(step.model, &b.request(states, &handles, step.eval_every));
        try step.eval();
    }

    pub fn run(b: BatchRun, group: *MockGroup, rank: u32, step: *Step, states: *[3]cache.TestCache) void {
        if (!group.enter(rank)) return;
        defer group.leave(rank);
        const saved = step.model.s;
        step.model.s = if (mlx.streamIsGpu(saved)) mlx.mlx_default_gpu_stream_new() else mlx.mlx_default_cpu_stream_new();
        defer {
            _ = mlx.mlx_stream_free(step.model.s);
            step.model.s = saved;
        }
        b.call(step, states) catch |err| {
            step.err = err;
            group.abort();
        };
    }

    fn onRanks(b: BatchRun, group: *MockGroup, steps: []Step, states: [][3]cache.TestCache) ![]const f32 {
        group.resetStep();
        const before = group.collectives.load(.acquire);
        var threads: [4]std.Thread = undefined;
        for (steps) |*st| st.clear();
        for (steps, 0..) |*st, r| {
            threads[r] = std.Thread.spawn(.{}, run, .{ b, group, @as(u32, @intCast(r)), st, &states[r] }) catch |err| {
                group.abort();
                for (threads[0..r]) |th| th.join();
                return err;
            };
        }
        for (threads[0..steps.len]) |th| th.join();
        for (steps) |st| if (st.err) |err| return err;
        // GDP, dense FFN, DSA, MoE and the vocabulary gather each run once for the whole batch.
        try testing.expectEqual(5, group.collectives.load(.acquire) - before);
        const got = try parity.hostF32(.{ .ctx = steps[0].out.logits.ctx });
        for (steps[1..]) |st| try testing.expectEqualSlices(f32, got, try parity.hostF32(.{ .ctx = st.out.logits.ctx }));
        return got;
    }
};

fn freshSlot(sets: [][3]cache.TestCache, id: usize, layers: usize) !void {
    for (sets) |*set| {
        const fresh = try cache.TestCache.init(testing.allocator, layers);
        set[id].deinit();
        set[id] = fresh;
    }
}

fn batchProof(group: *MockGroup, ref: *Step, steps: []Step, opts: plugin.FixtureOptions) !void {
    const a = testing.allocator;
    const layers = ref.model.cfg.num_blocks;
    // Each replay has one whole model and up to four ranks, all with independent slot histories.
    var caches: [10][3]cache.TestCache = undefined;
    const batched = caches[0..5];
    const alone = caches[5..10];
    var ready: usize = 0;
    defer for (caches[0..ready]) |*set| for (set) |*c| c.deinit();
    for (&caches) |*set| {
        var done: usize = 0;
        errdefer for (set[0..done]) |*c| c.deinit();
        for (set) |*c| {
            c.* = try cache.TestCache.init(a, layers);
            done += 1;
        }
        ready += 1;
    }
    defer ref.clear();
    defer for (steps) |*st| st.clear();
    const v = ref.model.cfg.vocab_size;
    const proof = @import("proof_test.zig");
    const gpu = mlx.streamIsGpu(ref.model.s);
    const tf32 = gpu and @import("mlx_serve").mlx_device.tf32Matmul();
    const schedule = [_]BatchRun{
        .{ .mode = .prefill, .slots = &.{ 0, 2 }, .positions = &.{ 0, 0 }, .tokens = &.{ 3, 17, 5, 42, 9, 61 } },
        .{ .mode = .prefill, .slots = &.{2}, .positions = &.{3}, .tokens = &.{ 4, 8, 24 } },
        .{ .mode = .batched_rows, .slots = &.{ 0, 2 }, .positions = &.{ 3, 6 }, .tokens = &.{ 15, 55 } },
        .{ .mode = .prefill, .slots = &.{1}, .positions = &.{0}, .tokens = &.{ 7, 12 } },
        .{ .mode = .batched_rows, .slots = &.{ 2, 1, 0 }, .positions = &.{ 7, 2, 4 }, .tokens = &.{ 31, 25, 16 } },
        .{ .mode = .batched_rows, .slots = &.{ 1, 0, 2 }, .positions = &.{ 0, 5, 8 }, .tokens = &.{ 10, 11, 13 } },
    };
    const history = try a.alloc(f32, schedule.len * 3 * v);
    defer a.free(history);
    const reference = try a.alloc(f32, history.len);
    defer a.free(reference);
    for (schedule, 0..) |b, k| {
        if (k == schedule.len - 1) try freshSlot(batched, 1, layers);
        ref.clear();
        try b.call(ref, &batched[0]);
        const want = try parity.hostF32(.{ .ctx = ref.out.logits.ctx });
        const got = try b.onRanks(group, steps, batched[1..]);
        try testing.expectEqual(v * b.slots.len, got.len);
        try testing.expectEqual(got.len, want.len);
        @memcpy(history[k * 3 * v ..][0..got.len], got);
        @memcpy(reference[k * 3 * v ..][0..want.len], want);
        if (opts.exact_sums) {
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
        } else if (opts.dtype != .F32) {
            try proof.expectLogitParity(got, want, v, try proof.cosineAndMaxDiff(got, want));
        }
    }

    // Run each request to completion alone, including the fresh request that reuses B's engine slot.
    var drift: [4]struct { layout: f32 = 0, ranks: f32 = 0 } = @splat(.{});
    for (0..3) |id| {
        for (schedule, 0..) |b, k| {
            const i = std.mem.indexOfScalar(u32, b.slots, @intCast(id)) orelse continue;
            const rows = @divExact(b.tokens.len, b.slots.len);
            const single: BatchRun = .{
                .mode = if (rows == 1) .decode else .prefill,
                .slots = b.slots[i..][0..1],
                .positions = b.positions[i..][0..1],
                .tokens = b.tokens[i * rows ..][0..rows],
            };
            const reused = id == 1 and k == schedule.len - 1;
            if (reused) try freshSlot(alone, id, layers);
            const serial = try single.onRanks(group, steps, alone[1..]);
            const start = (k * 3 + i) * v;
            const row = history[start..][0..v];
            if (opts.dtype != .F32) {
                try proof.expectLogitParity(row, serial, v, try proof.cosineAndMaxDiff(row, serial));
                continue;
            }
            ref.clear();
            try single.call(ref, &alone[0]);
            const solo = try parity.hostF32(.{ .ctx = ref.out.logits.ctx });
            const batch = reference[start..][0..v];
            if (opts.exact_sums) {
                for (serial, row, solo, batch) |x, y, ref_x, ref_y| {
                    try testing.expect(std.math.isFinite(ref_y - ref_x));
                    try testing.expectApproxEqAbs(x, y, @abs(ref_y - ref_x));
                }
            } else {
                if (!gpu) for (serial, row) |x, y| try testing.expectApproxEqAbs(x, y, 1e-4);
                // Regrouping a dense sum can cross a TF32 rounding boundary in the next projection.
                // Bound both same-layout comparisons by this request's own one-device layout drift.
                const d = &drift[if (reused) 3 else id];
                d.layout = @max(d.layout, (try proof.cosineAndMaxDiff(batch, solo)).max_diff);
                d.ranks = @max(d.ranks, (try proof.cosineAndMaxDiff(batch, row)).max_diff);
                d.ranks = @max(d.ranks, (try proof.cosineAndMaxDiff(solo, serial)).max_diff);
            }
        }
    }
    if (opts.dtype == .F32 and !opts.exact_sums) {
        for (drift) |d| try testing.expectApproxEqAbs(0, d.ranks, if (tf32) d.layout else 1e-4);
    }
}

test "nemochonk tensor: exact F32 sums give bit-identical batched logits at two and four ranks" {
    // Accelerate's eight-wide rsqrt can round differently from the scalar tail. Keep GDP norms vectorized even at TP4.
    for ([_]u32{ 32, 64 }) |head_dim| {
        try simulate(.{ .gdp_heads = 4 * 8, .heads = 4, .head_dim = head_dim, .exact_sums = true }, .batch);
    }
}

test "nemochonk tensor: Metal exact F32 sums match one device at the same batch layout" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    // A 64-wide head keeps Metal on vector SDPA even when a shard has only one query head.
    // Each lane adds only zeros to one contribution. Changing row count can switch Metal from GEMV to TF32 GEMM.
    try simulate(.{ .gdp_heads = 4, .heads = 4, .head_dim = 64, .exact_sums = true }, .gpu_batch);
}

test "nemochonk tensor: three slots interleave prefill, decode and reuse on two and four ranks" {
    try simulate(.{}, .batch);
}

// Packed gathers keep both expert projections in BF16 on CPU and Metal, with one scale group per TP4 shard.
const bf16_batch: plugin.FixtureOptions = .{ .gdp_heads = 4, .heads = 4, .dtype = .BF16, .topk = 16, .moe_intermediate = 128, .mxfp4_experts = true };

/// The shipped GDP head geometry, which Metal decodes in one launch for several slots (`kernels.gdpDecode`).
const one_launch_batch = blk: {
    var o = bf16_batch;
    o.gdp_qk_dim = 128;
    o.gdp_v_dim = 64;
    break :blk o;
};

test "nemochonk tensor: BF16 batched and serial ranks agree across interleaved slots" {
    try simulate(bf16_batch, .batch);
    try simulate(one_launch_batch, .batch);
}

test "nemochonk tensor: Metal batched and serial ranks agree across interleaved slots" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    try simulate(.{ .gdp_heads = 4, .heads = 4 }, .gpu_batch);
    try simulate(bf16_batch, .gpu_batch);
    try simulate(one_launch_batch, .gpu_batch);
    // Wide enough for the decode expert kernel at four ranks.
    var wide = bf16_batch;
    wide.latent = 256;
    wide.moe_intermediate = 1024;
    try simulate(wide, .gpu_batch);
}

/// Two ranks without threads: a first pass over the ranks records their partials, a second returns the sum.
const TwoPass = struct {
    s: mlx.mlx_stream,
    parts: [2]Array = @splat(.{}),
    total: Array = .{},
    rank: u32 = 0,

    fn ops(self: *TwoPass, rank: u32) abi.DistOps {
        return .{ .ctx = self, .rank = rank, .world_size = 2, .all_sum = &sum, .all_gather = &mockGather };
    }

    fn sum(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        const self: *TwoPass = @ptrCast(@alignCast(ctx.?));
        const in: Array = .{ .ctx = x.ctx };
        if (self.total.ctx == null) _ = mlx.mlx_array_set(&self.parts[self.rank], in);
        var y = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&y, if (self.total.ctx == null) in else self.total);
        out.* = .{ .ctx = y.ctx };
        return .ok;
    }

    fn deinit(self: *TwoPass) void {
        for ([_]Array{ self.parts[0], self.parts[1], self.total }) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
    }
};

/// `forwardMoeRank` at two ranks, without the wire.
fn routedPair(sc: *Scope, ranks: [2]*const plugin.Model, x: Array) ![2]Array {
    var pass: TwoPass = .{ .s = sc.s };
    defer pass.deinit();
    var out: [2]Array = undefined;
    for (0..2) |round| {
        for (ranks, &out, 0..) |m, *y, r| {
            pass.rank = @intCast(r);
            y.* = try moe.forwardMoeRank(sc, &m.cfg, &m.w.blocks[1].ffn.moe, x, x, .{ .group = .{ .rank = pass.rank, .world_size = 2, .ops = pass.ops(pass.rank) } }, null, null);
        }
        if (round == 0) try mlx.check(mlx.mlx_add(&pass.total, pass.parts[0], pass.parts[1], sc.s));
    }
    return out;
}

fn checkRoutedRows(gpu: bool) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var opts = bf16_batch;
    opts.latent = 256;
    opts.moe_intermediate = 512;
    var pack = if (gpu) try Loaded.openWith(testing.io, a, "nemochonk", &plugin.table, try plugin.fixtureWith(a, 1, opts), .{ .gpu = true }) else try open(a, opts);
    defer pack.close();
    const whole: *const plugin.Model = @ptrCast(@alignCast(pack.model));
    var load: TwoPass = .{ .s = pack.stream };
    const left = try loadTestRank(&pack, &load.ops(0));
    defer plugin.table.unload(left);
    const right = try loadTestRank(&pack, &load.ops(1));
    defer plugin.table.unload(right);
    defer plugin.kernels.mx_expert_off = false;
    for ([_]c_int{ 1, 4, 9, 16 }) |rows| {
        var sc = Scope.init(testing.allocator, pack.stream);
        defer sc.deinit();
        const x = try sc.reshape(try sc.slice(whole.w.embed.w, 0, 0, rows), &.{ rows, 1, -1 });
        var one: [2][]const f32 = undefined;
        var pair: [2][]const f32 = undefined;
        for ([_]bool{ true, false }, &one, &pair) |off, *o, *t| {
            plugin.kernels.mx_expert_off = off;
            const before = plugin.kernels.expert_paths;
            const y = try moe.forwardMoe(&sc, &whole.cfg, &whole.w.blocks[1].ffn.moe, x, x);
            o.* = try parity.hostF32(try sc.astype(y, .float32));
            const ys = try routedPair(&sc, .{ left, right }, x);
            try expectSameBits(&sc, ys[0], ys[1]);
            t.* = try parity.hostF32(try sc.astype(ys[0], .float32));
            // Five sublayers of two projections: one device, and two ranks twice.
            const got = plugin.kernels.expert_paths;
            const runs = rows > moe.UNSORTED_MAX_TOKENS and @import("mlx_serve").mlx_device.naxAvailable();
            const sorted_stock = rows > moe.UNSORTED_MAX_TOKENS and !runs;
            const served = gpu and !off and !sorted_stock;
            try testing.expectEqual(@as(usize, if (served and !runs) 10 else 0), got.picks - before.picks);
            try testing.expectEqual(@as(usize, if (served and runs) 10 else 0), got.runs - before.runs);
            try testing.expectEqual(@as(usize, if (served) 0 else 10), got.other - before.other);
        }
        try expectRelative(one[1], one[0]);
        try expectRelative(pair[1], pair[0]);
        try expectRelative(pair[1], one[1]);
    }
}

test "nemochonk tensor: routed rows on one device and two ranks agree at decode widths" {
    try checkRoutedRows(false);
}

test "nemochonk tensor: Metal decode experts match today's gathers on one device and two ranks" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    try checkRoutedRows(true);
}

test "nemochonk tensor: two and four simulated ranks give one device's logits for prefill and decode" {
    try simulate(.{}, .logits);
}

test "nemochonk levers: experts under the mixer sum keep one device's logits, batched bits and sum count" {
    defer levers.active = .{};
    for ([_]bool{ false, true }) |overlap| {
        levers.active = levers.stock.with(.{ .overlap = overlap });
        try simulate(.{}, .logits);
        try simulate(.{ .gdp_heads = 4 * 8, .heads = 4, .head_dim = 64, .exact_sums = true }, .batch);
        try simulateHead(.{ .exact_sums = true }, false);
    }
}

test "nemochonk levers: an eager sum is submitted as it is made, another waits for its caller" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();
    const x = try sc.reshape(try sc.scalar(2), &.{1});
    for ([_]bool{ false, true }) |eager| {
        var link: WireLog = .{};
        var rank = link.rank(2);
        rank.eager = eager;
        const y = try rank.sum(&sc, x);
        try mlx.check(mlx.mlx_synchronize(s));
        try testing.expectEqual(eager, mlx.arrayIsAvailable(y));
    }
}

/// A two-rank link that adds nothing and records what it was handed.
const WireLog = struct {
    dtypes: [8]mlx.mlx_dtype = undefined,
    widths: [8]c_int = undefined,
    n: usize = 0,

    fn rank(self: *WireLog, size: u32) Rank {
        return .{ .group = .{ .rank = 0, .world_size = size, .ops = .{ .ctx = self, .rank = 0, .world_size = size, .all_sum = &sum, .all_gather = &mockGather } } };
    }

    fn sum(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        const self: *WireLog = @ptrCast(@alignCast(ctx.?));
        const in: Array = .{ .ctx = x.ctx };
        const sh = mlx.getShape(in);
        self.dtypes[self.n] = mlx.mlx_array_dtype(in);
        self.widths[self.n] = sh[sh.len - 1];
        self.n += 1;
        var y = mlx.mlx_array_new();
        const s = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(s);
        _ = mlx.mlx_add(&y, in, in, s);
        out.* = .{ .ctx = y.ctx };
        return .ok;
    }
};

test "nemochonk levers: two ranks send BF16 partials at their own width and get the F32 sum's bits" {
    defer levers.active = .{};
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();
    var raw = mlx.mlx_array_new();
    const ramp = try sc.res(mlx.mlx_arange(&raw, -300, 300, 0.37, .float32, s), &raw);
    const bf = try sc.astype(ramp, .bfloat16);
    var sums: [2]Array = undefined;
    for ([_]levers.Wire{ .f32, .bf16 }, &sums, [_]mlx.mlx_dtype{ .float32, .bfloat16 }) |wire, *y, sent| {
        levers.active = levers.stock.with(.{ .wire = wire });
        var link: WireLog = .{};
        y.* = try link.rank(2).sum(&sc, bf);
        try testing.expectEqual(sent, link.dtypes[0]);
        // Partials a narrow step keeps in F32 cross as F32, and so does everything between more than two ranks.
        _ = try link.rank(2).sum(&sc, ramp);
        _ = try link.rank(4).sum(&sc, bf);
        try testing.expectEqualSlices(mlx.mlx_dtype, &.{ .float32, .float32 }, link.dtypes[1..link.n]);
    }
    try expectSameBits(&sc, sums[0], sums[1]);
}

test "nemochonk levers: the experts' sum on its own leaves the MoE output's bits alone" {
    defer levers.active = .{};
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try open(arena.allocator(), .{});
    defer pack.close();
    const whole: *const plugin.Model = @ptrCast(@alignCast(pack.model));
    var load: TwoPass = .{ .s = pack.stream };
    const m = try loadTestRank(&pack, &load.ops(0));
    defer plugin.table.unload(m);
    var sc = Scope.init(testing.allocator, pack.stream);
    defer sc.deinit();
    const h: c_int = @intCast(whole.cfg.hidden_size);
    const latent: c_int = @intCast(whole.cfg.moe_latent_size);
    for ([_]c_int{ 40, 32, 1 }) |rows| {
        const x = try sc.reshape(try sc.slice(whole.w.embed.w, 0, 0, rows), &.{ 1, rows, h });
        var outs: [2]Array = undefined;
        for ([_]bool{ false, true }, &outs) |split, *y| {
            levers.active = levers.stock.with(.{ .split = split });
            var link: WireLog = .{};
            y.* = try moe.forwardMoeRank(&sc, &m.cfg, &m.w.blocks[1].ffn.moe, x, x, link.rank(2), null, null);
            // A decode step keeps the joint sum: a second message costs it more than it hides.
            const want: []const c_int = if (split and rows > 32) &.{ latent, h } else &.{h + latent};
            try testing.expectEqualSlices(c_int, want, link.widths[0..link.n]);
        }
        for (outs[1..]) |y| try expectSameBits(&sc, outs[0], y);
    }
}

test "nemochonk levers: two halves in flight give the bits of two smaller chunks" {
    defer levers.active = .{};
    var tokens: [160]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast((i * 29 + 7) % 64);
    const cut = @import("halves.zig").firstRows(tokens.len);
    try testing.expect(cut > 0 and cut < tokens.len);
    inline for (.{ plugin.FixtureOptions{}, plugin.FixtureOptions{ .dtype = .BF16, .topk = 16 } }, .{ 3, 1 }) |opts, reps| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        var deep = opts;
        deep.gdp_heads = 4;
        deep.heads = 4;
        var pack = try Loaded.open(testing.io, arena.allocator(), "nemochonk", &plugin.table, try plugin.fixtureWith(arena.allocator(), reps, deep));
        defer pack.close();
        const layers = (@as(*const plugin.Model, @ptrCast(@alignCast(pack.model)))).cfg.num_blocks;
        var group: MockGroup = undefined;
        group.init(2, pack.stream);
        defer group.deinit();
        var steps: [2]Step = undefined;
        var states: [2]cache.TestCache = undefined;
        var ready: usize = 0;
        defer for (steps[0..ready], states[0..ready]) |*st, *plain| {
            st.state.deinit();
            plain.deinit();
            plugin.table.unload(st.model);
        };
        for (&steps, &states, 0..) |*st, *plain, r| {
            var ops = group.distOps(@intCast(r));
            ops.all_gather = &mockGather;
            const m = try loadTestRank(&pack, &ops);
            errdefer plugin.table.unload(m);
            if (deep.dtype == .BF16) for (m.w.blocks[0..layers]) |*b| if (b.ffn == .moe) try cpuBank(m, &b.ffn.moe);
            st.* = .{ .model = m, .state = try cache.TestCache.init(testing.allocator, layers) };
            plain.* = try cache.TestCache.init(testing.allocator, layers);
            ready += 1;
        }
        var sc = Scope.init(testing.allocator, pack.stream);
        defer sc.deinit();
        var hidden: [3]Array = undefined;
        var counts: [3]u32 = undefined;
        // The chunk in two halves at once, then the same halves as two forwards on fresh caches.
        for ([_][2]usize{ .{ 0, tokens.len }, .{ 0, cut }, .{ cut, tokens.len } }, &hidden, &counts, 0..) |span, *h, *n, k| {
            levers.active = levers.stock.with(.{ .halves = k == 0 });
            if (k == 1) for (&steps, &states) |*st, *plain| std.mem.swap(cache.TestCache, &st.state, plain);
            n.* = try onBoth(&group, &steps, tokens[span[0]..span[1]], @intCast(span[0]));
            h.* = sc.out(try sc.astype(.{ .ctx = steps[0].out.hidden.ctx }, .float32));
            try mlx.check(mlx.mlx_array_eval(h.*));
            for (&steps) |*st| st.clear();
        }
        defer for (hidden) |h| {
            _ = mlx.mlx_array_free(h);
        };
        try testing.expectEqual(counts[1] + counts[2], counts[0]);
        try expectSameBits(&sc, hidden[0], try sc.concat(hidden[1..], 1));
        // `states` holds what the halves left, `steps` what the two forwards left.
        for (&steps, &states) |*st, *halves| for (st.state.layers, halves.layers) |a, b| {
            inline for (.{ "k", "v", "conv", "ssm" }) |f| if (@field(a, f).ctx != null) try expectSameBits(&sc, @field(a, f), @field(b, f));
        };
    }
}

/// One prefill on both ranks: the collectives it took.
fn onBoth(group: *MockGroup, steps: *[2]Step, tokens: []const u32, pos: u32) !u32 {
    group.resetStep();
    const before = group.collectives.load(.acquire);
    var threads: [2]std.Thread = undefined;
    for (steps, 0..) |*st, r| threads[r] = std.Thread.spawn(.{}, Step.run, .{ st, group, @as(u32, @intCast(r)), tokens, pos, .none }) catch |e| {
        group.abort();
        for (threads[0..r]) |th| th.join();
        return e;
    };
    for (threads) |th| th.join();
    for (steps) |st| if (st.err) |e| return e;
    return group.collectives.load(.acquire) - before;
}

test "nemochonk tensor: ranks started with different switches are told apart on both sides" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var group: MockGroup = undefined;
    group.init(2, s);
    defer group.deinit();
    const Side = struct {
        fn run(g: *MockGroup, r: u32, mine: levers.Levers, same: *?bool) void {
            if (!g.enter(r)) return;
            defer g.leave(r);
            const own = mlx.mlx_default_cpu_stream_new();
            defer _ = mlx.mlx_stream_free(own);
            var ops = g.distOps(r);
            ops.all_gather = &mockGather;
            const rank: Rank = .{ .group = .{ .ops = ops, .rank = r, .world_size = 2 } };
            same.* = rank.sameWords(own, mine.words()) catch return g.abort();
        }
    };
    for ([_]levers.Levers{ .{}, .{ .pack = .int8, .int8 = .dense }, .{ .vote = .{ .best = 3 } } }, [_]bool{ true, false, false }) |other, want| {
        group.resetStep();
        var same: [2]?bool = .{ null, null };
        const peer = try std.Thread.spawn(.{}, Side.run, .{ &group, 1, other, &same[1] });
        Side.run(&group, 0, .{}, &same[0]);
        peer.join();
        for (same) |got| try testing.expectEqual(want, got orelse return error.DistCollectiveFailed);
    }
}

test "nemochonk tensor: a rank loads without the others, and the ranks compare their switches where a request starts" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try open(arena.allocator(), .{});
    defer pack.close();
    // A second rank that answers a gather with this one's words, the first of them off by `off`.
    const Other = struct {
        off: i32,
        asked: u32 = 0,

        fn gather(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.asked += 1;
            const mine: Array = .{ .ctx = x.ctx };
            const n = mlx.mlx_array_size(mine);
            var both: [32]i32 = undefined;
            if (2 * n > both.len or mlx.mlx_array_eval(mine) != 0) return .refuse(.failed, "words");
            const words = (mlx.mlx_array_data_int32(mine) orelse return .refuse(.failed, "words"))[0..n];
            @memcpy(both[0..n], words);
            @memcpy(both[n..][0..n], words);
            both[n] +%= self.off;
            out.* = .{ .ctx = mlx.mlx_array_new_data(&both, &.{ 2, @intCast(n) }, 2, .int32).ctx };
            return .ok;
        }
        fn sum(_: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
            var o = mlx.mlx_array_new();
            if (mlx.mlx_array_set(&o, .{ .ctx = x.ctx }) != 0) return .refuse(.failed, "copy");
            out.* = .{ .ctx = o.ctx };
            return .ok;
        }
    };
    for ([_]i32{ 0, 1 }) |off| {
        var res = try resident(&pack);
        defer res.deinit();
        var other: Other = .{ .off = off };
        var ops: abi.DistOps = .{ .ctx = &other, .rank = 0, .world_size = 2, .all_sum = &Other.sum, .all_gather = &Other.gather };
        const m = try plugin.loadModel(&loadCtx(&pack, &res.source(), &ops));
        defer plugin.table.unload(m);
        try testing.expectEqual(0, other.asked);
        var st: Step = .{ .model = m, .state = try cache.TestCache.init(testing.allocator, m.cfg.num_blocks) };
        defer st.state.deinit();
        defer st.clear();
        if (off != 0) {
            try testing.expectError(error.ForwardFailed, st.forward(&.{ 3, 5 }, 0, .none, true));
            continue;
        }
        try st.forward(&.{ 3, 5 }, 0, .none, true);
        st.clear();
        try st.forward(&.{7}, 2, .none, true);
        try testing.expectEqual(1, other.asked);
        st.clear();
        // The other rank may have loaded again since.
        try st.forward(&.{ 5, 3 }, 0, .none, true);
        try testing.expectEqual(2, other.asked);
    }
}

test "nemochonk tensor: rank zero alone loads the image tower, and image rows give every rank one device's output" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try open(arena.allocator(), .{ .exact_sums = true });
    defer pack.close();
    const tower: plugin.config.VisionConfig = .{ .hidden_size = 4, .num_hidden_layers = 0, .num_attention_heads = 1, .patch_size = 1 };
    const whole: *plugin.Model = @ptrCast(@alignCast(pack.model));
    whole.cfg.vision = tower;
    @constCast(plugin.config.of(&pack.parsed)).vision = tower;
    const h: c_int = @intCast(whole.cfg.hidden_size);
    var sc = Scope.init(testing.allocator, pack.stream);
    defer sc.deinit();
    const rows = try sc.mulS(try sc.reshape(try sc.slice(whole.w.embed.w, 0, 40, 42), &.{ 1, 2, h }), 3);
    // The ranks run on threads of their own, which cannot compute it.
    try mlx.check(mlx.mlx_array_eval(rows));
    const ids = [_]u32{ 3, tower.image_token_id, tower.image_token_id, 42, 9 };

    var group: MockGroup = undefined;
    group.init(2, pack.stream);
    defer group.deinit();
    var steps: [2]Step = undefined;
    var ready: usize = 0;
    defer for (steps[0..ready]) |*st| {
        st.clear();
        st.state.deinit();
        plugin.table.unload(st.model);
    };
    for (&steps, 0..) |*st, r| {
        var ops = group.distOps(@intCast(r));
        ops.all_gather = &mockGather;
        var res = try resident(&pack);
        defer res.deinit();
        const Key = struct { []const u8, []const c_int };
        for ([_]Key{
            .{ "vision_encoder.patch_conv.weight", &.{ 4, 3, 1, 1 } },
            .{ "vision_encoder.ln_pre.weight", &.{4} },
            .{ "pre_mm_projector_norm.weight", &.{4} },
            .{ "patch_merger.merging_layer.weight", &.{ 4, 16 } },
            .{ "vision_language_adapter.w_in.weight", &.{ h, 4 } },
            .{ "vision_language_adapter.w_out.weight", &.{ h, h } },
        }) |key| {
            var x = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_ones(&x, key[1].ptr, key[1].len, .float32, pack.stream));
            try res.weights.put(key[0], x);
        }
        const m = try plugin.loadModel(&loadCtx(&pack, &res.source(), &ops));
        errdefer plugin.table.unload(m);
        m.words = null;
        try testing.expectEqual(r == 0, m.vision != null);
        st.* = .{ .model = m, .state = try cache.TestCache.init(testing.allocator, m.cfg.num_blocks), .media = rows };
        ready += 1;
    }
    _ = try onBoth(&group, &steps, &ids, 0);
    const got: Array = .{ .ctx = steps[0].out.hidden.ctx };
    for ([_]Array{ rows, .{} }) |media| {
        var one: Step = .{ .model = whole, .state = try cache.TestCache.init(testing.allocator, whole.cfg.num_blocks), .media = media };
        defer one.state.deinit();
        defer one.clear();
        try one.forward(&ids, 0, .none, true);
        const off = try parity.maxAbsDiffF32(got, .{ .ctx = one.out.hidden.ctx }, pack.stream);
        if (media.ctx != null) try testing.expect(off <= 1e-4) else try testing.expect(off > 1e-2);
    }
}

test "nemochonk tensor: without images rank zero's bill leaves out the image tower, as rank one's always does" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const header =
        \\{"tok_embeddings.weight":{"dtype":"BF16","shape":[4,8],"data_offsets":[0,64]},"vision_encoder.patch_conv.weight":{"dtype":"BF16","shape":[4,3,1,1],"data_offsets":[64,88]}}
    ;
    var file: [8 + header.len + 88]u8 = @splat(0);
    std.mem.writeInt(u64, file[0..8], header.len, .little);
    @memcpy(file[8..][0..header.len], header);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "model.safetensors", .data = &file });
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path[0..try tmp.dir.realPath(testing.io, &path)];
    var cfg: plugin.config.Config = .{ .vision = .{} };
    const parsed: abi.Parsed = .{ .private = &cfg, .caps = .{ .images = true } };
    const Case = struct { rank: u32, settings: []const u8, tower: u64 };
    for ([_]Case{
        .{ .rank = 0, .settings = "{}", .tower = 24 },
        .{ .rank = 0, .settings = "", .tower = 24 },
        .{ .rank = 0, .settings = "{\"vision\":false}", .tower = 0 },
        .{ .rank = 1, .settings = "{}", .tower = 0 },
    }) |c| {
        var billed: u64 = 0;
        try testing.expect(rank_bytes.rankBytes(&parsed, .of(dir), .of(c.settings), c.rank, 2, &billed).isOk());
        try testing.expectEqual(64 + c.tower, billed);
    }
}

test "nemochonk levers: the memory bill covers the extra copies on one device and on every rank" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const bill = plugin.table.weights.resident_bytes orelse return error.MissingResidentBytes;
    const active = &@import("levers.zig").active;
    defer active.* = .{};
    // The index's projections are most of the attention's fused input here.
    const index: plugin.FixtureOptions = .{ .dtype = .BF16, .hidden = 512, .head_dim = 16, .intermediate = 32, .gdp_qk_dim = 8, .gdp_v_dim = 8, .index_heads = 8, .index_dim = 512 };
    for ([_]levers.Levers{ levers.stock.with(.{ .pack = .bf12 }), levers.stock.with(.{ .pack = .int8 }), levers.stock.with(.{ .int8 = .dense }) }) |arm| {
        active.* = arm;
        var pack = try open(arena.allocator(), index);
        defer pack.close();
        var most: u64 = 0;
        try testing.expect(bill(&pack.parsed, .of(pack.staged.path), .of(""), 0, &most).isOk());
        try testing.expect(try heldBytes(@ptrCast(@alignCast(pack.model))) <= most);
    }
    var opts = bf16_batch;
    opts.latent = 256;
    opts.moe_intermediate = 512;
    active.* = levers.stock;
    var plain = try open(arena.allocator(), opts);
    defer plain.close();
    var billed: u64 = 0;
    try testing.expect(bill(&plain.parsed, .of(plain.staged.path), .of(""), 0, &billed).isOk());
    try testing.expectEqual(try heldBytes(@ptrCast(@alignCast(plain.model))), billed);

    active.pack = .bf12;
    var pack = try open(arena.allocator(), opts);
    defer pack.close();
    const held = try heldBytes(@ptrCast(@alignCast(pack.model)));
    try testing.expect(held > billed);
    try testing.expect(bill(&pack.parsed, .of(pack.staged.path), .of(""), 0, &billed).isOk());
    try testing.expect(held <= billed);
    // Without packed copies a rank's bill is exact, so the router's BF16 weight has to be in it.
    for ([_]levers.Levers{ .{}, levers.stock.with(.{ .pack = .bf12 }), levers.stock.with(.{ .router = .fused }), levers.stock.with(.{ .int8 = .dense }), levers.stock.with(.{ .pack = .int8 }) }) |arm| {
        active.* = arm;
        var load: TwoPass = .{ .s = pack.stream };
        for (0..2) |r| plugin.table.unload(try loadTestRank(&pack, &load.ops(@intCast(r))));
    }
}

test "nemochonk tensor: routed experts without a shared expert still sum once" {
    try simulate(.{ .shared = false }, .logits);
}

test "nemochonk tensor: BF16 ranks meet the logit parity bounds for prefill and decode" {
    // Keep attention dense so BF16 rounding cannot change which keys are selected.
    try simulate(.{ .dtype = .BF16, .topk = 16 }, .logits);
}

test "nemochonk tensor: two ranks loaded with the same slice do not give one device's logits" {
    try simulate(.{}, .duplicate);
}

test "nemochonk tensor: a rank keeps the recurrent state of its own GDP heads" {
    try simulate(.{}, .state);
}

test "nemochonk tensor: a rank's attention partials add up to one device's attention output" {
    inline for (.{ .F32, .BF16 }) |dtype| try simulate(.{ .dtype = dtype }, .attention);
}

/// One MTP head forward on one model: the head reads `hidden`, or its own last output when null.
const HeadRun = struct {
    model: *plugin.Model,
    state: cache.TestCache,
    out: abi.ForwardOut = .{},
    err: ?anyerror = null,

    fn forward(self: *HeadRun, tokens: []const u32, pos: u32, hidden: ?Array) !void {
        var last = self.out;
        defer freeOut(&last);
        self.out = .{};
        const x = hidden orelse Array{ .ctx = last.hidden.ctx };
        const v = @import("proof_test.zig").headForward(self.model, &.{
            .mode = if (tokens.len > 1) .prefill else .decode,
            .rows = @intCast(tokens.len),
            .tokens = .of(tokens),
            .slots = .of(&.{1}),
            .positions = .of(&[_]u32{pos}),
            .caches = .of(&.{self.state.handle()}),
            .cache_ops = &cache.ops,
            .hidden_in = .{ .ctx = x.ctx },
            .want_hidden = true,
        }, &self.out);
        if (!v.isOk()) {
            std.debug.print("MTP head: {s}\n", .{v.why.slice()});
            return error.HeadRefused;
        }
        try mlx.check(mlx.mlx_array_eval(.{ .ctx = self.out.hidden.ctx }));
    }

    fn run(self: *HeadRun, group: *MockGroup, rank: u32, tokens: []const u32, pos: u32, hidden: ?Array) void {
        if (!group.enter(rank)) return;
        defer group.leave(rank);
        const s = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(s);
        const saved = self.model.s;
        self.model.s = s;
        defer self.model.s = saved;
        self.forward(tokens, pos, hidden) catch |err| {
            self.err = err;
            group.abort();
        };
    }

    fn close(self: *HeadRun) void {
        freeOut(&self.out);
        self.state.deinit();
    }
};

/// Rows `[1, n, H]` of a fixed pattern, as the trunk's hidden rows a head step reads.
fn headRows(sc: *Scope, n: usize, h: u32, seed: f32) !Array {
    const v = try sc.a.alloc(f32, n * h);
    defer sc.a.free(v);
    for (v, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i)) * 0.37 + seed);
    return sc.keep(mlx.mlx_array_new_data(v.ptr, &[_]c_int{ 1, @intCast(n), @intCast(h) }, 3, .float32));
}

/// A history past the head's top-k, a decode row and two rows chained from the head's own output, on every rank.
fn simulateHead(opts: plugin.FixtureOptions, duplicate: bool) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var with = opts;
    with.mtp = true;
    var pack = try open(a, with);
    defer pack.close();
    const whole: *plugin.Model = @ptrCast(@alignCast(pack.model));
    const widen = opts.dtype == .BF16;
    if (widen) try cpuBanks(whole);
    var sc = Scope.init(testing.allocator, pack.stream);
    defer sc.deinit();
    const H = whole.cfg.hidden_size;
    const steps = [_]struct { tokens: []const u32, hidden: ?Array }{
        .{ .tokens = &.{ 3, 17, 5, 42, 9, 61, 12 }, .hidden = try headRows(&sc, 7, H, 0) },
        .{ .tokens = &.{25}, .hidden = try headRows(&sc, 1, H, 1.5) },
        .{ .tokens = &.{31}, .hidden = null },
        .{ .tokens = &.{55}, .hidden = null },
    };
    for ([_]u32{ 2, 4 }) |n| {
        var group: MockGroup = undefined;
        group.init(n, pack.stream);
        defer group.deinit();
        var ref: HeadRun = .{ .model = whole, .state = try cache.TestCache.init(testing.allocator, 1) };
        defer ref.close();
        var runs: [4]HeadRun = undefined;
        var loaded: usize = 0;
        defer for (runs[0..loaded]) |*r| {
            r.close();
            plugin.table.unload(r.model);
        };
        for (runs[0..n], 0..) |*r, i| {
            var ops = group.distOps(@intCast(i));
            ops.all_gather = &mockGather;
            if (duplicate) ops.rank = 0;
            const m = try loadTestRank(&pack, &ops);
            errdefer plugin.table.unload(m);
            if (widen) try cpuBanks(m);
            r.* = .{ .model = m, .state = try cache.TestCache.init(testing.allocator, 1) };
            loaded += 1;
        }
        var pos: u32 = 0;
        for (steps) |st| {
            defer pos += @intCast(st.tokens.len);
            try ref.forward(st.tokens, pos, st.hidden);
            group.resetStep();
            const before = group.collectives.load(.acquire);
            var threads: [4]std.Thread = undefined;
            for (runs[0..n], 0..) |*r, i| {
                threads[i] = std.Thread.spawn(.{}, HeadRun.run, .{ r, &group, @as(u32, @intCast(i)), st.tokens, pos, st.hidden }) catch |e| {
                    group.abort();
                    for (threads[0..i]) |th| th.join();
                    return e;
                };
            }
            for (threads[0..n]) |th| th.join();
            for (runs[0..n]) |r| if (r.err) |e| return e;
            // One sum after the attention's output projection, one joint sum in the MoE.
            try testing.expectEqual(2, group.collectives.load(.acquire) - before);
            const got: Array = .{ .ctx = runs[0].out.hidden.ctx };
            const want: Array = .{ .ctx = ref.out.hidden.ctx };
            for (runs[1..n]) |r| try expectSameBits(&sc, got, .{ .ctx = r.out.hidden.ctx });
            if (duplicate) {
                try testing.expect(try parity.maxAbsDiffF32(got, want, pack.stream) > 1e-4);
                return;
            }
            if (opts.dtype == .F32) {
                try testing.expect(try parity.maxAbsDiffF32(got, want, pack.stream) <= 1e-6);
            } else {
                const stats = try @import("proof_test.zig").cosineAndMaxDiff(try parity.hostF32(got), try parity.hostF32(want));
                try testing.expect(stats.cos > 0.9995 and stats.rel_l2 < 0.05);
            }
        }
    }
}

test "nemochonk tensor: a cut MTP head gives one device's rows on every rank, two sums a step" {
    try simulateHead(.{ .exact_sums = true }, false);
}

test "nemochonk tensor: a BF16 cut MTP head meets the parity bounds" {
    try simulateHead(.{ .dtype = .BF16, .topk = 16 }, false);
}

test "nemochonk tensor: a rank loads and bills its part of the MTP head where the pack has one" {
    for ([_]bool{ true, false }) |mtp| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        var pack = try open(arena.allocator(), .{ .mtp = mtp });
        defer pack.close();
        var group: MockGroup = undefined;
        group.init(2, pack.stream);
        defer group.deinit();
        for (0..2) |r| {
            const ops = group.distOps(@intCast(r));
            const m = try loadTestRank(&pack, &ops);
            defer plugin.table.unload(m);
            try testing.expect(mtp == (m.mtp != null) and mtp == (m.drafter != null));
        }
    }
}

test "nemochonk tensor: two ranks holding the same slice of the MTP head do not give one device's rows" {
    try simulateHead(.{}, true);
}

// A narrower matmul can reorder the sum. The tied fixture's diagonal sums squares.
fn expectTiedF32(k: usize, xs: []const f32, ws: []const f32, got: []const f32, want: []const f32) !void {
    for (got, want, 0..) |g, y, i| {
        const limit = @import("proof_test.zig").headBound(xs, ws, k, i, y);
        try testing.expect(std.math.isFinite(limit));
        try testing.expectApproxEqAbs(y, g, limit);
    }
}

fn checkHead(opts: plugin.FixtureOptions, affine: bool) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try open(arena.allocator(), opts);
    defer pack.close();
    const dense: *plugin.Model = @ptrCast(@alignCast(pack.model));
    for ([_]u32{ 2, 4 }) |n| {
        var group: MockGroup = undefined;
        group.init(n, pack.stream);
        defer group.deinit();
        for (0..n) |r| {
            var sc = Scope.init(testing.allocator, pack.stream);
            defer sc.deinit();
            var res = try resident(&pack);
            defer res.deinit();
            if (affine) try quantize(&sc, &res, if (opts.tied) "tok_embeddings" else "output", .affine);
            const src = res.source();
            const whole = try plugin.loadModel(&loadCtx(&pack, &src, null));
            defer plugin.table.unload(whole);
            const m = try plugin.loadModel(&loadCtx(&pack, &src, &group.distOps(@intCast(r))));
            defer plugin.table.unload(m);
            const width: c_int = @intCast(@divExact(whole.cfg.vocab_size, n));
            const start = @as(c_int, @intCast(r)) * width;
            try testing.expect(m.w.lm_head.w.ctx != null);
            for ([_]c_int{ 1, 4, 9 }) |rows| {
                const x = try sc.slice(dense.w.embed.w, 0, 0, rows);
                const full = try plugin.projectLmHead(&sc, whole, x);
                const want = try sc.slice(full, 1, start, start + width);
                const got = try plugin.projectLmHead(&sc, m, x);
                try testing.expectEqualSlices(c_int, &.{ rows, width }, mlx.getShape(got));
                try testing.expectEqual(.float32, mlx.mlx_array_dtype(got));
                if (opts.dtype == .F32 and opts.tied and !affine) {
                    const xs = try parity.hostF32(x);
                    const ws = try parity.hostF32(m.w.lm_head.w);
                    const expected = try parity.hostF32(try sc.reshape(want, &.{-1}));
                    try expectTiedF32(opts.hidden, xs, ws, try parity.hostF32(got), expected);
                } else if (opts.dtype == .F32) {
                    try testing.expect(try parity.maxAbsDiffF32(got, want, sc.s) <= 1e-6);
                } else {
                    try expectRelative(try parity.hostF32(got), try parity.hostF32(try sc.reshape(want, &.{-1})));
                }
            }
            inline for (.{ "w", "s", "b" }, .{ "weight", "scales", "biases" }) |field, suffix| {
                const full = @field(whole.w.lm_head, field);
                if (full.ctx != null) {
                    const key = if (opts.tied) "tok_embeddings." ++ suffix else "output." ++ suffix;
                    try testing.expectEqual(opts.tied, src.tensor(key).ctx != null);
                    if (opts.tied) try expectSameBits(&sc, full, @field(m.w.embed, field));
                    const slice = try sc.slice(full, 0, start, start + width);
                    try expectSameBits(&sc, slice, @field(m.w.lm_head, field));
                }
            }
            if (affine and !opts.tied) try testing.expectEqual(.float32, mlx.mlx_array_dtype(m.w.lm_head.s));
            if (opts.tied and !affine) {
                const slice = try sc.slice(m.w.embed.w, 0, start, start + width);
                try testing.expect((try parity.hostF32(slice)).ptr != (try parity.hostF32(m.w.lm_head.w)).ptr);
            }
        }
    }
}

test "nemochonk tensor: a rank's logits are its vocabulary columns of one device's" {
    try checkHead(.{}, false);
    try checkHead(.{ .dtype = .BF16 }, false);
    try checkHead(.{ .dtype = .BF16 }, true);
}

test "nemochonk tensor: a tied head leaves the embedding whole on a rank" {
    try checkHead(.{ .tied = true }, false);
    try checkHead(.{ .tied = true, .dtype = .BF16 }, true);
    try simulate(.{ .tied = true }, .logits);
}

test "nemochonk tensor: a tied F32 self-dot tolerates a change in reduction order" {
    // Each small square is half an ulp at 16, so only the grouped sum retains them.
    const row = [_]f32{ 4, 0x1p-10, 0x1p-10 } ++ @as([61]f32, @splat(0));
    const a = row[0] * row[0];
    const b = row[1] * row[1];
    const c = row[2] * row[2];
    const serial = (a + b) + c;
    const grouped = a + (b + c);
    try testing.expect(grouped - serial > 1e-6);
    try expectTiedF32(row.len, &row, &row, &.{grouped}, &.{serial});
}

fn projections(m: *const plugin.Model) [7]Array {
    const dense = &m.w.blocks[0].ffn.dense;
    const routed = &m.w.blocks[1].ffn.moe;
    const shared = &routed.shared.?;
    return .{ dense.w1.w, dense.w2.w, shared.w1.w, shared.w2.w, routed.w1.w, routed.w2.w, m.w.blocks[1].mixer.dsa.wo.w };
}

fn fused(m: *const plugin.Model) Array {
    return m.w.blocks[1].mixer.dsa.qkv_proj.w;
}

fn fusedWidth(cfg: *const plugin.config.Config, n: u32) c_int {
    return @intCast((cfg.num_attention_heads / n + 2 * cfg.num_key_value_heads) * cfg.head_dim + cfg.dsa_index_head_dim + cfg.dsa_index_heads);
}

test "nemochonk tensor: dense rank projections keep the one-device stride order" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    inline for (.{ .F32, .BF16 }) |dtype| {
        var pack = try open(arena.allocator(), .{ .dtype = dtype });
        defer pack.close();
        var group: MockGroup = undefined;
        group.init(2, pack.stream);
        defer group.deinit();
        const ops = group.distOps(1);
        var res = try resident(&pack);
        defer res.deinit();
        const m = try plugin.loadModel(&loadCtx(&pack, &res.source(), &ops));
        defer plugin.table.unload(m);
        const ref: *const plugin.Model = @ptrCast(@alignCast(pack.model));
        try testing.expect(m.w.lm_head.w.ctx != null);
        try testing.expectEqualSlices(c_int, &.{ 32, 64 }, mlx.getShape(m.w.lm_head.w));
        const strides = mlx.arrayStridesIfAvailable(m.w.lm_head.w) orelse return error.LazyProjection;
        try testing.expectEqualSlices(usize, &.{ 64, 1 }, strides[0..2]);
        for (projections(ref) ++ .{fused(ref)}, projections(m) ++ .{fused(m)}) |whole, part| {
            try mlx.check(mlx.mlx_array_eval(whole));
            const full = mlx.mlx_array_strides(whole);
            const local = mlx.arrayStridesIfAvailable(part) orelse return error.LazyProjection;
            const n = mlx.getShape(whole).len;
            try testing.expectEqual(full[n - 2], local[n - 2]);
            try testing.expectEqual(full[n - 1] > full[n - 2], local[n - 1] > local[n - 2]);
            if (n == 3) try testing.expectEqual(full[0] > full[2], local[0] > local[2]);
        }
    }
}

const gdp_names = .{ "wq", "wk", "wv", "wo_gate", "w_decay", "w_beta", "wo" };

pub fn gdpArrays(m: *const plugin.Model) [6]Array {
    const g = &m.w.blocks[0].mixer.gdp;
    return .{ g.in_proj.w, g.conv_w_f32, g.wo.w, g.exp_a, g.dt_bias, g.o_norm_f32 };
}

test "nemochonk tensor: a rank's load cuts GDP heads, query heads, feed-forward widths and vocabulary, releases their sources and leaves nothing lazy" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try open(arena.allocator(), .{});
    defer pack.close();
    const ref: *const plugin.Model = @ptrCast(@alignCast(pack.model));
    const whole = gdpArrays(ref) ++ projections(ref) ++ .{ref.w.lm_head.w};
    const cfg = plugin.config.of(&pack.parsed);
    const widths = gdpWidths(cfg);
    const q: c_int = @intCast(cfg.num_attention_heads * cfg.head_dim);
    for ([_]u32{ 2, 4 }) |n| {
        var group: MockGroup = undefined;
        group.init(n, pack.stream);
        defer group.deinit();
        var sc = Scope.init(testing.allocator, pack.stream);
        defer sc.deinit();
        var parts: [whole.len][4]Array = undefined;
        const axes = [_]usize{ 1, 0, 0, 0, 0, 2, 1, 0, 1, 0, 2, 1, 0, 0 };
        var queries: [4]Array = undefined;
        const local_q = @divExact(q, @as(c_int, @intCast(n)));
        const tail = try sc.slice(fused(ref), 1, q, fusedWidth(cfg, 1));
        for (0..n) |r| {
            var res = try resident(&pack);
            defer res.deinit();
            const src = res.source();
            const ops = group.distOps(@intCast(r));
            const m = try plugin.loadModel(&loadCtx(&pack, &src, &ops));
            defer plugin.table.unload(m);
            var arrays = try m.w.arrays(m.lm_head_t);
            defer arrays.deinit(std.heap.c_allocator);
            for (arrays.items) |x| try testing.expect(mlx.arrayIsAvailable(x));
            inline for (gdp_names) |name| try testing.expect(src.tensor("layers.0.attention." ++ name ++ ".weight").ctx == null);
            inline for (.{ "q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight", "decay.A_log", "decay.dt_bias", "o_norm.weight" }) |key|
                try testing.expect(src.tensor("layers.0.attention." ++ key).ctx == null);
            try testing.expectEqual(4, cfg.gdp_num_heads);
            try testing.expectEqual(4 / n, m.cfg.gdp_num_heads);
            inline for (.{ "wq", "wo" }) |name| try testing.expect(src.tensor("layers.2.attention." ++ name ++ ".weight").ctx == null);
            inline for (.{
                "wk.weight",                   "wv.weight",         "indexer.q_input_norm.weight", "indexer.q_input_norm.bias",
                "indexer.wq_b.weight",         "indexer.wk.weight", "indexer.k_norm.weight",       "indexer.k_norm.bias",
                "indexer.weights_proj.weight",
            }) |key|
                try testing.expect(src.tensor("layers.2.attention." ++ key).ctx != null);
            try testing.expectEqual(4, cfg.num_attention_heads);
            try testing.expectEqual(4 / n, m.cfg.num_attention_heads);
            try testing.expectEqual(cfg.num_key_value_heads, m.cfg.num_key_value_heads);
            try testing.expectEqual(cfg.dsa_index_heads, m.cfg.dsa_index_heads);
            try testing.expectEqual(cfg.dsa_index_head_dim, m.cfg.dsa_index_head_dim);
            try testing.expect(m.w.blocks[1].mixer.dsa.qkv_includes_idx);
            try testing.expectEqual(fusedWidth(cfg, n), mlx.getShape(fused(m))[1]);
            queries[r] = try sc.slice(fused(m), 1, 0, local_q);
            try testing.expect(try parity.qsaArraysAllEqual(tail, try sc.slice(fused(m), 1, local_q, fusedWidth(cfg, n)), sc.s));
            inline for (.{ "w1", "w2" }) |proj| {
                try testing.expect(src.tensor("layers.1.ffn.ffn." ++ proj ++ ".weight").ctx == null);
                try testing.expect(src.tensor("layers.2.shared_experts." ++ proj ++ ".weight").ctx == null);
                for (0..m.cfg.num_experts) |e| {
                    var buf: [80]u8 = undefined;
                    const key = try std.fmt.bufPrint(&buf, "layers.2.experts.{d}." ++ proj ++ ".weight", .{e});
                    try testing.expect(src.tensor(key).ctx == null);
                }
            }
            try testing.expect(src.tensor("output.weight").ctx == null);
            try testing.expect(src.tensor("tok_embeddings.weight").ctx != null);
            try expectSameBits(&sc, ref.w.embed.w, m.w.embed.w);
            try testing.expect(m.w.lm_head.w.ctx != null and m.lm_head_t.ctx != null);
            try testing.expectEqualSlices(c_int, &.{ @intCast(cfg.hidden_size), @intCast(cfg.vocab_size / n) }, mlx.getShape(m.lm_head_t));
            for (gdpArrays(m) ++ projections(m) ++ .{m.w.lm_head.w}, whole, axes, &parts) |x, orig, axis, *p| {
                try testing.expectEqual(mlx.getShape(orig)[axis], mlx.getShape(x)[axis] * @as(c_int, @intCast(n)));
                p[r] = try sc.keep(sc.out(x));
            }
        }
        try testing.expect(try parity.qsaArraysAllEqual(try sc.slice(fused(ref), 1, 0, q), try join(&sc, queries[0..n], 1, &.{}), sc.s));
        for (&parts, whole, axes, 0..) |*p, orig, axis, i| {
            const joined = try join(&sc, p[0..n], axis, switch (i) {
                0 => &widths,
                1 => widths[0..3],
                else => &.{},
            });
            try testing.expectEqualSlices(c_int, mlx.getShape(orig), mlx.getShape(joined));
            try testing.expect(try parity.qsaArraysAllEqual(orig, joined, pack.stream));
        }
    }
}

pub fn quantize(sc: *Scope, res: *Resident, base: []const u8, mode: @import("mlx_serve").quant.params.QuantMode) !void {
    var buf: [100]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, "{s}.weight", .{base});
    var q = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q);
    try mlx.check(mlx.mlx_quantize(&q, res.weights.get(name).?, .some(32), .some(if (mode == .mxfp8) 8 else 4), mode.cstr(), .{}, sc.s));
    var w = mlx.mlx_array_new();
    const words = try sc.res(mlx.mlx_vector_array_get(&w, q, 0), &w);
    var bytes = mlx.mlx_array_new();
    res.weights.replace(name, sc.out(if (mode == .affine) words else try sc.res(mlx.mlx_view(&bytes, words, .uint8, sc.s), &bytes)));
    const scales = switch (mode) {
        .affine => "scales",
        .mxfp4 => "weight_scale",
        .mxfp8 => "qscale_weight",
        else => unreachable,
    };
    var s = mlx.mlx_array_new();
    const scale_name = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ base, scales });
    try res.weights.put(scale_name, sc.out(try sc.res(mlx.mlx_vector_array_get(&s, q, 1), &s)));
    if (mode == .affine) {
        var b = mlx.mlx_array_new();
        const bias_name = try std.fmt.bufPrint(&buf, "{s}.biases", .{base});
        try res.weights.put(bias_name, sc.out(try sc.res(mlx.mlx_vector_array_get(&b, q, 2), &b)));
    }
}

test "nemochonk tensor: quantized GDP projections follow the same heads as their scales" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try open(arena.allocator(), .{});
    defer pack.close();
    var sc = Scope.init(testing.allocator, pack.stream);
    defer sc.deinit();
    const widths = gdpWidths(plugin.config.of(&pack.parsed));
    inline for (.{ .affine, .mxfp8 }) |mode| {
        var group: MockGroup = undefined;
        group.init(2, sc.s);
        defer group.deinit();
        var models: [3]*plugin.Model = undefined;
        var loaded: usize = 0;
        defer for (models[0..loaded]) |m| plugin.table.unload(m);
        for (&models, 0..) |*m, r| {
            var res = try resident(&pack);
            defer res.deinit();
            inline for (gdp_names) |name| try quantize(&sc, &res, "layers.0.attention." ++ name, mode);
            const src = res.source();
            m.* = try plugin.loadModel(&loadCtx(&pack, &src, if (r == 2) null else &group.distOps(@intCast(r))));
            loaded += 1;
            if (r != 2) {
                const wo = m.*.w.blocks[0].mixer.gdp.wo;
                try testing.expectEqual(widths[3] / 2, wo.group_size * @as(u32, @intCast(mlx.getShape(wo.s)[1])));
                var it = res.weights.map.keyIterator();
                while (it.next()) |key| try testing.expect(!std.mem.startsWith(u8, key.*, "layers.0.attention."));
            }
        }
        inline for (.{ "in_proj", "wo" }, 0..) |proj, axis| {
            inline for (.{ "w", "s", "b" }) |field| {
                var arrays: [3]Array = undefined;
                for (&arrays, models) |*x, m| x.* = @field(@field(m.w.blocks[0].mixer.gdp, proj), field);
                if (mode == .affine or !std.mem.eql(u8, field, "b")) {
                    for (arrays) |x| try testing.expect(x.ctx != null);
                    for (arrays[0..2]) |x| try testing.expectEqual(mlx.getShape(arrays[2])[axis], 2 * mlx.getShape(x)[axis]);
                    const joined = try join(&sc, arrays[0..2], axis, if (axis == 0) &widths else &.{});
                    try testing.expect(try parity.qsaArraysAllEqual(arrays[2], joined, sc.s));
                }
            }
        }

        var res = try resident(&pack);
        defer res.deinit();
        try quantize(&sc, &res, "layers.0.attention.wo", mode);
        var four: MockGroup = undefined;
        four.init(4, sc.s);
        defer four.deinit();
        try testing.expectError(error.DistShardUneven, plugin.loadModel(&loadCtx(&pack, &res.source(), &four.distOps(1))));
    }
}

test "nemochonk tensor: quantized attention projections follow the same query heads as their scales" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try open(arena.allocator(), .{});
    defer pack.close();
    var narrow = try open(arena.allocator(), .{ .head_dim = 16 });
    defer narrow.close();
    var sc = Scope.init(testing.allocator, pack.stream);
    defer sc.deinit();
    inline for (.{ .affine, .mxfp8 }) |mode| {
        for ([_]u32{ 2, 4 }) |n| {
            var group: MockGroup = undefined;
            group.init(n, sc.s);
            defer group.deinit();
            for (0..n) |r| {
                var res = try resident(&pack);
                defer res.deinit();
                inline for (.{ "wq", "wo" }) |name| try quantize(&sc, &res, "layers.2.attention." ++ name, mode);
                const src = res.source();
                const whole = try plugin.loadModel(&loadCtx(&pack, &src, null));
                defer plugin.table.unload(whole);
                const m = try plugin.loadModel(&loadCtx(&pack, &src, &group.distOps(@intCast(r))));
                defer plugin.table.unload(m);
                inline for (.{ "wq", "wo" }, 0..) |name, axis| {
                    inline for (.{ "w", "s", "b" }) |field| {
                        const full = @field(@field(whole.w.blocks[1].mixer.dsa, name), field);
                        const part = @field(@field(m.w.blocks[1].mixer.dsa, name), field);
                        if (mode == .mxfp8 and std.mem.eql(u8, field, "b")) {
                            try testing.expect(full.ctx == null and part.ctx == null);
                        } else {
                            try testing.expect(full.ctx != null and part.ctx != null);
                            const width = @divExact(mlx.getShape(full)[axis], @as(c_int, @intCast(n)));
                            const start = @as(c_int, @intCast(r)) * width;
                            const want = try sc.slice(full, axis, start, start + width);
                            try expectSameBits(&sc, want, part);
                        }
                    }
                    inline for (.{ "weight", "scales", "biases", "qscale_weight" }) |suffix|
                        try testing.expect(src.tensor("layers.2.attention." ++ name ++ "." ++ suffix).ctx == null);
                }
            }
        }
        var res = try resident(&narrow);
        defer res.deinit();
        try quantize(&sc, &res, "layers.2.attention.wo", mode);
        var four: MockGroup = undefined;
        four.init(4, narrow.stream);
        defer four.deinit();
        try testing.expectError(error.DistShardUneven, plugin.loadModel(&loadCtx(&narrow, &res.source(), &four.distOps(1))));
    }
}

fn packExperts(pack: *const Loaded, res: *Resident) !void {
    var sc = Scope.init(testing.allocator, pack.stream);
    defer sc.deinit();
    for (0..4) |e| for ([_][]const u8{ "w1", "w2" }) |proj| {
        var buf: [80]u8 = undefined;
        try quantize(&sc, res, try std.fmt.bufPrint(&buf, "layers.2.experts.{d}.{s}", .{ e, proj }), .mxfp4);
    };
}

test "nemochonk tensor: packed experts cannot split a scale group" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try open(arena.allocator(), .{});
    defer pack.close();
    var res = try resident(&pack);
    defer res.deinit();
    try packExperts(&pack, &res);
    var group: MockGroup = undefined;
    group.init(2, pack.stream);
    defer group.deinit();
    const ops = group.distOps(1);
    try testing.expectError(error.DistShardUneven, plugin.loadModel(&loadCtx(&pack, &res.source(), &ops)));
}

test "nemochonk tensor: affine triples and raw MXFP8 follow the same rank as their scales" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try open(arena.allocator(), .{ .moe_intermediate = 128 });
    defer pack.close();
    var sc = Scope.init(testing.allocator, pack.stream);
    defer sc.deinit();
    var res = try resident(&pack);
    defer res.deinit();
    inline for (.{ "w1", "w2" }) |proj| {
        try quantize(&sc, &res, "layers.1.ffn.ffn." ++ proj, .affine);
        try quantize(&sc, &res, "layers.2.shared_experts." ++ proj, .mxfp8);
    }
    const src = res.source();
    const whole = try plugin.loadModel(&loadCtx(&pack, &src, null));
    defer plugin.table.unload(whole);
    var group: MockGroup = undefined;
    group.init(4, pack.stream);
    defer group.deinit();
    const ops = group.distOps(2);
    const m = try plugin.loadModel(&loadCtx(&pack, &src, &ops));
    defer plugin.table.unload(m);
    inline for (.{ "w1", "w2" }, 0..) |proj, axis| {
        inline for (.{ "weight", "scales", "biases" }) |suffix|
            try testing.expect(src.tensor("layers.1.ffn.ffn." ++ proj ++ "." ++ suffix).ctx == null);
        try testing.expect(src.tensor("layers.2.shared_experts." ++ proj ++ ".qscale_weight").ctx == null);
        inline for (.{ 0, 1 }) |i| {
            const full = if (i == 0) whole.w.blocks[0].ffn.dense else whole.w.blocks[1].ffn.moe.shared.?;
            const part = if (i == 0) m.w.blocks[0].ffn.dense else m.w.blocks[1].ffn.moe.shared.?;
            inline for (.{ "w", "s", "b" }) |field| {
                const orig = @field(@field(full, proj), field);
                const x = @field(@field(part, proj), field);
                if (orig.ctx != null) {
                    const len = @divExact(mlx.getShape(orig)[axis], 4);
                    try testing.expectEqual(len, mlx.getShape(x)[axis]);
                    try testing.expect(try parity.qsaArraysAllEqual(x, try sc.slice(orig, axis, 2 * len, 3 * len), sc.s));
                }
            }
        }
    }
}

fn bankOutput(sc: *Scope, m: *const plugin.Model, x: Array, ids: Array) !Array {
    const w = &m.w.blocks[1].ffn.moe;
    const h = try moe.gatherBank(sc, x, &w.w1, ids, false);
    const act = try moe.clampedRelu2(sc, h, m.cfg.activation_tanh_clamp_scale, mlx.mlx_array_dtype(x));
    // Only the down projection needs F32 partials for the width-split comparison.
    return moe.gatherBank(sc, try sc.astype(act, .float32), &w.w2, ids, false);
}

test "nemochonk tensor: clampedRelu2 rounds the BF16 activation before the F32 bank partial" {
    const bf = @import("mlx_serve").testing.kernel_contract.spec;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try open(arena.allocator(), .{ .dtype = .BF16, .mxfp4_experts = true });
    defer pack.close();
    const m: *const plugin.Model = @ptrCast(@alignCast(pack.model));
    var sc = Scope.init(testing.allocator, pack.stream);
    defer sc.deinit();
    const x = try sc.reshape(try sc.slice(m.w.embed.w, 0, 0, 2), &.{ 4, 1, 32 });
    const ids = try sc.keep(mlx.mlx_array_new_data(&[_]u32{ 2, 1, 3, 0 }, &.{4}, 1, .uint32));
    const w = &m.w.blocks[1].ffn.moe;
    const h = try moe.gatherBank(&sc, x, &w.w1, ids, false);
    var values: [4 * 32]f32 = undefined;
    for (&values, try parity.hostF32(try sc.astype(h, .float32))) |*v, z|
        v.* = bf.fromBf16(plugin.kernels.referenceBf16Relu2(z));
    const act = try sc.keep(mlx.mlx_array_new_data(&values, &.{ 4, 1, 32 }, 3, .float32));
    const want = try moe.gatherBank(&sc, act, &w.w2, ids, false);
    try expectSameBits(&sc, want, try bankOutput(&sc, m, x, ids));
}

test "nemochonk tensor: a packed MXFP4 bank cut by width sums to the whole bank's output" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try open(arena.allocator(), .{ .moe_intermediate = 128 });
    defer pack.close();
    var sc = Scope.init(testing.allocator, pack.stream);
    defer sc.deinit();
    var res = try resident(&pack);
    defer res.deinit();
    try packExperts(&pack, &res);
    const whole = try plugin.loadModel(&loadCtx(&pack, &res.source(), null));
    defer plugin.table.unload(whole);
    const x = try sc.reshape(try sc.slice(whole.w.embed.w, 0, 0, 2), &.{ 4, 1, 32 });
    const ids = try sc.keep(mlx.mlx_array_new_data(&[_]u32{ 2, 1, 3, 0 }, &.{4}, 1, .uint32));
    const want = try bankOutput(&sc, whole, x, ids);
    for ([_]u32{ 2, 4 }) |n| {
        var group: MockGroup = undefined;
        group.init(n, sc.s);
        defer group.deinit();
        var sum: Array = .{};
        for (0..n) |r| {
            var local = try resident(&pack);
            defer local.deinit();
            try packExperts(&pack, &local);
            const ops = group.distOps(@intCast(r));
            const m = try plugin.loadModel(&loadCtx(&pack, &local.source(), &ops));
            defer plugin.table.unload(m);
            var it = local.weights.map.keyIterator();
            while (it.next()) |key| try testing.expect(!std.mem.startsWith(u8, key.*, "layers.2.experts."));
            const y = try bankOutput(&sc, m, x, ids);
            sum = if (r == 0) y else try sc.add(sum, y);
        }
        try expectRelative(try parity.hostF32(sum), try parity.hostF32(want));
    }
}

fn refused(verdict: abi.Verdict, why: []const u8) !void {
    try testing.expectEqual(.unsupported, verdict.code);
    try testing.expectEqualStrings(why, verdict.why.slice());
}

test "nemochonk tensor: refusals by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try conformance.Pack(plugin).open(arena.allocator());
    defer pack.close();
    try testing.expect(pack.parsed.caps.tensor_batched and pack.parsed.caps.tensor_follows_verify);
    const hooks = plugin.table.dist orelse return error.MissingDistHooks;
    try testing.expect(hooks.supportsTensor(&pack.parsed, 2));
    for ([_]u32{ 1, 3, 4, 8, 9 }) |n| try testing.expect(!hooks.supportsTensor(&pack.parsed, n));
    var two = try Loaded.open(testing.io, arena.allocator(), "nemochonk", &plugin.table, try plugin.fixtureWith(arena.allocator(), 1, .{ .gdp_heads = 8 }));
    defer two.close();
    try testing.expect(hooks.supportsTensor(&two.parsed, 2));
    for ([_]u32{ 4, 8 }) |n| try testing.expect(!hooks.supportsTensor(&two.parsed, n));
    var eight = try open(arena.allocator(), .{ .gdp_heads = 8, .heads = 8 });
    defer eight.close();
    try testing.expect(hooks.supportsTensor(&eight.parsed, 8));
    try testing.expect(!hooks.supportsPipeline(&pack.parsed, 2));
    var cfg = plugin.config.of(&pack.parsed).*;
    const parsed: abi.Parsed = .{ .private = &cfg };
    cfg.intermediate_size = 127;
    try testing.expect(!hooks.supportsTensor(&parsed, 2));
    cfg.intermediate_size = 128;
    cfg.moe_intermediate_size = 31;
    try testing.expect(!hooks.supportsTensor(&parsed, 2));
    cfg.gdp_num_heads = 8;
    cfg.quant = .{ .bits = 4, .group_size = 32 };
    cfg.moe_intermediate_size = 64;
    try testing.expect(!hooks.supportsTensor(&parsed, 2));
    cfg.moe_intermediate_size = 128;
    try testing.expect(!hooks.supportsTensor(&parsed, 2));
    cfg.num_attention_heads = 4;
    try testing.expect(hooks.supportsTensor(&parsed, 2));
    cfg.gdp_num_heads = 4;
    try testing.expect(!hooks.supportsTensor(&parsed, 2));
    cfg.gdp_num_heads = 8;
    cfg.quant.group_size = 128;
    try testing.expect(!hooks.supportsTensor(&parsed, 2));

    var group: MockGroup = undefined;
    group.init(2, pack.stream);
    defer group.deinit();
    var res = try resident(&pack);
    defer res.deinit();
    const src = res.source();
    var four: MockGroup = undefined;
    four.init(4, pack.stream);
    defer four.deinit();
    try testing.expectError(error.DistShardUneven, plugin.loadModel(&loadCtx(&pack, &src, &four.distOps(0))));
    try testing.expectError(error.DistShardUneven, loadTestRank(&two, &four.distOps(0)));
    var ctx = loadCtx(&pack, &src, null);
    ctx.tp_size = 2;
    try testing.expectError(error.DistMissingCollectives, plugin.loadModel(&ctx));
    const ops = group.distOps(0);
    ctx.dist = &ops;
    ctx.tp_rank = 1;
    try testing.expectError(error.DistRankMismatch, plugin.loadModel(&ctx));
    ctx.tp_rank = 0;
    ctx.tp_size = 4;
    try testing.expectError(error.DistRankMismatch, plugin.loadModel(&ctx));
    ctx.tp_size = 2;
    cfg = plugin.config.of(&pack.parsed).*;
    cfg.vocab_size += 1;
    ctx.parsed = &parsed;
    try testing.expect(!hooks.supportsTensor(&parsed, 2));
    try testing.expectError(error.DistShardUneven, plugin.loadModel(&ctx));
    // Incomplete tower weights would fail if a worker loaded them.
    cfg = plugin.config.of(&pack.parsed).*;
    cfg.vision = .{};
    var with_heads = pack.parsed;
    with_heads.private = &cfg;
    ctx.parsed = &with_heads;
    const worker = group.distOps(1);
    ctx.dist = &worker;
    ctx.tp_rank = 1;
    try res.weights.put("vision_encoder.patch_conv.weight", mlx.mlx_array_new_int(1));
    const m = try plugin.loadModel(&ctx);
    defer plugin.table.unload(m);
    try testing.expect(m.vision == null and m.mtp == null);
    var out: abi.ForwardOut = .{};
    var f: abi.Forward = .{ .mode = .verify, .tokens = .{}, .rows = 2, .caches = .of(&.{ null, null }) };
    try refused(hooks.serve(m, &f, &out), "nemochonk: pipeline unsupported");
    try refused(plugin.table.forward(m, &f, &out), "nemochonk tensor: grouped verify unsupported");
    f.mode = .batched_rows;
    f.rows = 1;
    f.positions = .of(&.{ 0, 0 });
    f.cache_ops = &cache.ops;
    f.media = .{ .ctx = m.w.embed.w.ctx };
    try refused(plugin.table.forward(m, &f, &out), "nemochonk: batched media unsupported");
    try testing.expect(m.drafter == null and plugin.table.spec.?.trunk_weight == null);
}

test "nemochonk tensor: a rank's fused attention rows go through the CUDA pad" {
    if (!mlx.cudaAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    inline for (.{ .F32, .BF16 }) |dtype| {
        const fx = try plugin.fixtureWith(a, 1, .{ .dtype = dtype, .heads = 4, .gdp_heads = 4, .topk = 32 });
        var pack = try Loaded.openWith(testing.io, a, "nemochonk", &plugin.table, fx, .{ .gpu = true });
        defer pack.close();
        const cfg = plugin.config.of(&pack.parsed);
        for ([_]u32{ 2, 4 }) |n| {
            var group: MockGroup = undefined;
            group.init(n, pack.stream);
            defer group.deinit();
            for (0..n) |r| {
                const m = try loadTestRank(&pack, &group.distOps(@intCast(r)));
                defer plugin.table.unload(m);
                try testing.expect(mlx.streamOnGpuDevice(m.s) and m.w.blocks[1].mixer.dsa.qkv_includes_idx);
                const width = mlx.getShape(fused(m))[1];
                try testing.expectEqual(fusedWidth(cfg, n), width);
                try testing.expect((@as(usize, @intCast(width)) * mlx.mlx_array_itemsize(fused(m))) % 16 != 0);
                var sc = Scope.init(testing.allocator, m.s);
                defer sc.deinit();
                var st: Step = .{ .model = m, .state = try cache.TestCache.init(testing.allocator, cfg.num_blocks) };
                defer st.state.deinit();
                defer st.clear();
                const x = try sc.reshape(try sc.slice(m.w.embed.w, 0, 0, 26), &.{ 1, 26, @intCast(cfg.hidden_size) });
                const out = try st.attention(&sc, x, 0);
                try testing.expect(st.picks[0] == null);
                for ([_]Array{ st.state.layers[1].k, st.state.layers[1].v }) |kv| {
                    try mlx.check(mlx.mlx_array_eval(kv));
                    try testing.expectEqual(0, (mlx.mlx_array_strides(kv)[2] * mlx.mlx_array_itemsize(kv)) % 16);
                }
                try mlx.check(mlx.mlx_array_eval(out));
            }
        }
    }
}

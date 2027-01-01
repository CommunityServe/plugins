//! The DFly2 drafter and its rounds on the Metal device, against the float64 references: the drafter proof geometry
//! (`dfly_reference.proof_config_json`: 5 target layers, a 2-layer drafter on crossed target layers) with seeded f32
//! weights through the plugin's own parse (the switch on), load, forward and round, on `gpu_tests`' dense cache (the
//! engine's truncate after a round done here, as the host's native round does it).
//! (a) the drafted logits and the source row the prompt leaves match the float64 drafter over the float64 target;
//! (b) drafted greedy rounds commit exactly plain greedy decode's tokens, with planted partial accepts and with the
//!     drafter's own proposals; the red check: a planted wrong accept changes the output;
//! (c) a partial accept's rewind leaves the cache, the source row and the Engram history as the accepted rows' own
//!     forward (and plain decode) leave them.
//! copied_from: CommunityServe/plugins plugins/inkling2/src/draft_gpu_tests.zig (`Proof`'s forward, round and
//! truncate, the drafted-run loop, the rewind comparison); edits: Hy4's drafter and tail, the Engram history.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const quant_abi = kit.abi.quant;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const config = @import("../config.zig");
const reference = @import("reference.zig");
const dref = @import("dfly_reference.zig");
const gt = @import("gpu_tests.zig");
const plugin = @import("../plugin.zig");
const load_mod = @import("load.zig");
const round_mod = @import("round.zig");
const dfly = @import("dfly.zig");
const engram_hook = @import("engram_hook.zig");
const eg = @import("engram/gpu_test.zig");
const engram_fused = @import("engram/fused.zig");

const testing = std.testing;
const gpa = std.heap.c_allocator;
const tol = reference.tol;

pub const Proof = struct {
    arena: std.heap.ArenaAllocator,
    arrays: gt.Arrays = .empty,
    parsed: abi.Parsed = .{},
    model: *anyopaque,
    c: config.Config,
    w: reference.Weights,
    dw: dref.Weights,
    st: reference.State,

    pub fn init() !*Proof {
        return initFused(false);
    }

    /// `init` loaded with `Options.hc_fused` set to `fused`.
    pub fn initFused(fused: bool) !*Proof {
        return initJson(dref.proof_config_json, fused, false);
    }

    /// `init` with the tiny Engram at decoder layer 1 (`engram/gpu_test.zig` `ProofEngram`), loaded with
    /// `Options.engram_gemv` set to `gemv`; the float64 target's state (`st`) applies the Engram's float64 update.
    fn initEngram(pe: *const eg.ProofEngram, gemv: bool) !*Proof {
        const saved = config.options;
        defer config.options = saved;
        config.options.engram_gemv = gemv;
        return make(dref.proof_config_json, false, false, pe, false);
    }

    /// `initFused` on the drafter proof config `json_in` (a variant of `dref.proof_config_json`); with `keep_tf32`
    /// MLX_ENABLE_TF32 stays as the run set it (else off where the run left it unset: `gt.tf32Off`); asserted either way.
    fn initJson(json_in: []const u8, fused: bool, keep_tf32: bool) !*Proof {
        return make(json_in, fused, keep_tf32, null, false);
    }

    pub fn initDfly21() !*Proof {
        return make(dref.proof_config_json, false, false, null, true);
    }

    /// `initJson`, with the Engram `pe` spliced into the config (`initEngram`) where given.
    fn make(json_in: []const u8, fused: bool, keep_tf32: bool, pe: ?*const eg.ProofEngram, dfly21: bool) !*Proof {
        if (keep_tf32) try gt.expectTf32State(gt.tf32Run(), "dfly Proof.initJson") else try gt.tf32Off("dfly Proof.initJson");
        const saved = config.options;
        defer config.options = saved;
        config.options.hc_fused = fused;
        const p = try gpa.create(Proof);
        p.arena = std.heap.ArenaAllocator.init(gpa);
        const a = p.arena.allocator();
        const json = if (pe != null) try pe.?.splice(a, json_in) else try a.dupe(u8, json_in);
        p.c = if (pe != null) try configOf(json) else dref.proofConfigOf(json);
        if (dfly21) {
            p.c.dfly.?.logit_correction = .{ .intermediate_size = 24, .rank = 4 };
            p.c.dfly.?.drafts = config.dfly21_drafts;
        }
        p.w = try reference.randomWeights(a, &p.c, 7);
        p.dw = try dref.randomWeights(a, &p.c, 11);
        _ = try reference.runEngram(a, &p.c, &p.w, &reference.proof_tokens, .none, &p.st, if (pe) |e| e.ref() else null);
        p.arrays = .empty;
        if (pe) |e| try e.put(a, &p.arrays);
        const trunk = try reference.packTensors(a, &p.c, &p.w);
        const drafter = try dref.packTensors(a, &p.c, &p.dw);
        for ([_][]const kit.sdk.fixture.Tensor{ trunk, drafter }) |ts| for (ts) |t| {
            var shape: [4]c_int = undefined;
            for (t.shape, 0..) |d, i| shape[i] = @intCast(d);
            try p.arrays.put(a, t.name, mlx.mlx_array_new_data(t.data.ptr, &shape, @intCast(t.shape.len), .float32));
        };
        const mem: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
        const dir = mem.packDir();
        p.parsed = .{};
        if (!config.parseWith(&dir, abi.Str.of(json), .{}, null, false, dflyOn(), &p.parsed).isOk()) return error.ParseRefused;
        if (dfly21) {
            @constCast(config.of(&p.parsed)).dfly = p.c.dfly;
            p.parsed.spec.native_block = config.max_dfly_block;
        }
        const src: quant_abi.Source = .{ .ctx = &p.arrays, .get = gt.sourceGet };
        const ctx: abi.LoadCtx = .{ .model_dir = abi.Str.of(if (pe) |e| e.fx.path() else "/nonexistent"), .dir = &dir, .parsed = &p.parsed, .stream = .{ .ctx = mlx.gpuStream().ctx }, .weights = &src };
        var v: abi.Verdict = .ok;
        p.model = plugin.table.load(&ctx, &v) orelse return error.LoadRefused;
        // With `Config.idx_cache` the fixture's few groups keep some pooled keys between forwards (3 > idx_dim / ratio,
        // `model.pool_min_groups`), so a round's rejected rows meet kept keys past the round's position.
        p.ld().m.idx_pool_groups = 3;
        return p;
    }

    pub fn deinit(p: *Proof) void {
        plugin.table.unload(p.model);
        var it = p.arrays.valueIterator();
        while (it.next()) |x| _ = mlx.mlx_array_free(x.*);
        config.freeParsed(&p.parsed);
        p.arena.deinit();
        gpa.destroy(p);
    }

    pub fn ld(p: *Proof) *load_mod.Loaded {
        return @ptrCast(@alignCast(p.model));
    }

    /// The forward's last-row argmax for `tokens` at `pos` on `cache`.
    fn forward(p: *Proof, cache: *gt.Dense, tokens: []const u32, pos: u32) !u32 {
        const handles = [_]abi.Handle{cache};
        const positions = [_]u32{pos};
        const f: abi.Forward = .{
            .mode = if (tokens.len > 1) .prefill else .decode,
            .logits = .last_row,
            .rows = @intCast(tokens.len),
            .tokens = .of(tokens),
            .positions = .of(&positions),
            .caches = .of(&handles),
            .cache_ops = &gt.DenseOps.table,
        };
        var out: abi.ForwardOut = .{};
        if (!plugin.table.forward(p.model, &f, &out).isOk()) return error.ForwardRefused;
        const logits: mlx.mlx_array = .{ .ctx = out.logits.ctx };
        defer _ = mlx.mlx_array_free(logits);
        return argmaxLast(logits);
    }

    /// Every row's logits for `tokens` at `pos` on `cache` as f32 host rows (in `a`), the forward's source row kept for
    /// slot 1: slot 0's (the drafted run's) drafter state stays as it is.
    fn forwardSide(p: *Proof, a: std.mem.Allocator, cache: *gt.Dense, tokens: []const u32, pos: u32) ![]f32 {
        const handles = [_]abi.Handle{cache};
        const positions = [_]u32{pos};
        const side = [_]u32{1};
        const f: abi.Forward = .{
            .mode = if (tokens.len > 1) .prefill else .decode,
            .logits = .all_rows,
            .rows = @intCast(tokens.len),
            .tokens = .of(tokens),
            .positions = .of(&positions),
            .caches = .of(&handles),
            .slots = .of(&side),
            .cache_ops = &gt.DenseOps.table,
        };
        var out: abi.ForwardOut = .{};
        if (!plugin.table.forward(p.model, &f, &out).isOk()) return error.ForwardRefused;
        const logits: mlx.mlx_array = .{ .ctx = out.logits.ctx };
        defer _ = mlx.mlx_array_free(logits);
        return f32Host(a, .{ .ctx = logits.ctx });
    }

    /// One round from `t1` at `pos` on `cache` on a host that settles, then the host's settle (the truncate to the
    /// round's position).
    fn round(p: *Proof, cache: *gt.Dense, t1: u32, pos: u32, cap: u32, plant: round_mod.Plant) !round_mod.Result {
        return p.roundOn(cache, t1, pos, cap, plant, .{ .settles = true });
    }

    const Host = struct { settles: bool, stops: []const u32 = &.{} };

    /// `round` on `host`: one that does not settle hands no `settles_round` and truncates nothing.
    fn roundOn(p: *Proof, cache: *gt.Dense, t1: u32, pos: u32, cap: u32, plant: round_mod.Plant, host: Host) !round_mod.Result {
        const handles = [_]abi.Handle{cache};
        const positions = [_]u32{pos};
        const tokens = [_]u32{t1};
        const f: abi.Forward = .{ .mode = .decode, .rows = 1, .tokens = .of(&tokens), .positions = .of(&positions), .caches = .of(&handles), .cache_ops = &gt.DenseOps.table, .accept_cap = cap, .stop_ids = .of(host.stops), .settles_round = host.settles };
        var res: round_mod.Result = .{};
        try round_mod.round(p.ld(), &f, plant, &res);
        if (host.settles) try truncate(cache, @intCast(res.round.position));
        return res;
    }
};

/// The options in force with the drafter on.
fn dflyOn() config.Options {
    var o = config.options;
    o.dfly = true;
    return o;
}

/// The drafter proof config `json` (with the Engram's fields) as the plugin parses it, the drafter on.
fn configOf(json: []const u8) !config.Config {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    const dir = mem.packDir();
    var p: abi.Parsed = .{};
    if (!config.parseWith(&dir, abi.Str.of(json), .{}, null, true, dflyOn(), &p).isOk()) return error.ParseRefused;
    defer config.freeParsed(&p);
    return config.of(&p).*;
}

fn argmaxLast(logits: mlx.mlx_array) !u32 {
    var g = ops.Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    const sh = ops.shape(logits);
    const flat = try g.reshape(logits, &.{ -1, sh[sh.len - 1] });
    const n = ops.shape(flat)[0];
    const best = try g.astype(try g.argmax(try g.sliceAxis(flat, 0, n - 1, n), -1, false), .uint32);
    try ops.eval(best);
    return (mlx.mlx_array_data_uint32(best) orelse return error.NoData)[0];
}

/// The engine's truncate on the dense cache: every layer's K and V cut to `len` rows.
fn truncate(cache: *gt.Dense, len: c_int) !void {
    for (&cache.k, &cache.v) |*k, *v| inline for (.{ k, v }) |x| if (x.ctx != null and ops.shape(x.*)[2] > len) {
        var g = ops.Graph.init(gpa, mlx.gpuStream());
        defer g.deinit();
        const cut = try g.contiguous(try g.sliceAxis(x.*, 2, 0, len));
        try ops.eval(cut);
        _ = mlx.mlx_array_free(x.*);
        x.* = g.escape(cut);
    };
}

fn f32Host(a: std.mem.Allocator, x: ops.Array) ![]f32 {
    var g = ops.Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    const y = try g.contiguous(try g.astype(x, .float32));
    try ops.eval(y);
    const data = mlx.mlx_array_data_float32(y) orelse return error.NoData;
    return a.dupe(f32, data[0..mlx.mlx_array_size(y)]);
}

/// The largest gap between two arrays of one shape.
fn arrayGap(x: ops.Array, y: ops.Array) !f64 {
    const a = std.testing.allocator;
    if (!std.mem.eql(c_int, ops.shape(x), ops.shape(y))) return std.math.inf(f64);
    const u = try f32Host(a, x);
    defer a.free(u);
    const v = try f32Host(a, y);
    defer a.free(v);
    var m: f64 = 0;
    for (u, v) |p, q| m = @max(m, @abs(@as(f64, p) - q));
    return m;
}

/// The largest gap between two caches over every layer's K and V.
fn cacheGap(x: *const gt.Dense, y: *const gt.Dense, layers: usize) !f64 {
    var m: f64 = 0;
    for (0..layers) |l| for ([_][2]mlx.mlx_array{ .{ x.k[l], y.k[l] }, .{ x.v[l], y.v[l] } }) |pr| {
        m = @max(m, try arrayGap(pr[0], pr[1]));
    };
    return m;
}

/// Plain greedy decode of `n` tokens after the prompt: the prompt's argmax, then one decode forward a token.
fn plainRun(p: *Proof, n: usize, out: []u32) !void {
    var cache: gt.Dense = .{};
    defer cache.deinit();
    const prompt = reference.proof_tokens;
    out[0] = try p.forward(&cache, &prompt, 0);
    for (1..n) |i| out[i] = try p.forward(&cache, &.{out[i - 1]}, @intCast(prompt.len + i - 1));
}

/// A new reference on `x` (the caller frees it).
fn ref(x: mlx.mlx_array) mlx.mlx_array {
    var r = mlx.mlx_array_new();
    _ = mlx.mlx_array_set(&r, x);
    return r;
}

fn tailOf(p: *Proof) *dfly.Tail {
    return p.ld().dfly.?.tailFor(0);
}

// Bar: after the 30-token prompt (past the indexer's threshold, so both index layers select), the slot's source row is
// the float64 target's (hidden within the bar, selections bit for bit, crossed per draft layer), and a 5-draft draft
// from it gives the float64 drafter's logits within the bar and its tokens.
test "hy4f gpu: the drafter's logits and the prompt's source row match the float64 drafter over the float64 target" {
    if (gt.skip()) return error.SkipZigTest;
    const p = try Proof.init();
    defer p.deinit();
    var cache: gt.Dense = .{};
    defer cache.deinit();
    const prompt = reference.proof_tokens;
    const t1 = try p.forward(&cache, &prompt, 0);
    const src_pos = prompt.len - 1;
    const tail = tailOf(p);
    try testing.expectEqual(@as(u32, prompt.len), tail.at);
    var ta = std.heap.ArenaAllocator.init(gpa);
    defer ta.deinit();
    const a = ta.allocator();
    const hid = try f32Host(a, .{ .ctx = tail.hidden.ctx });
    var hgap: f64 = 0;
    for (hid, p.st.hidden[src_pos]) |x, y| hgap = @max(hgap, @abs(@as(f64, x) - y));
    const d = p.c.dfly.?;
    for (0..d.layers) |i| {
        const want = p.st.sel[d.index_layers[i]][src_pos].?;
        const got_arr: ops.Array = .{ .ctx = tail.sel[i].ctx };
        try testing.expect(got_arr.ctx != null);
        var g = ops.Graph.init(gpa, mlx.gpuStream());
        defer g.deinit();
        const u8s = try g.contiguous(try g.astype(got_arr, .uint32));
        try ops.eval(u8s);
        const got = (mlx.mlx_array_data_uint32(u8s) orelse return error.NoData)[0..mlx.mlx_array_size(u8s)];
        try testing.expectEqual(want.len, got.len);
        for (want, got) |wv, gv| try testing.expectEqual(wv, gv != 0);
    }
    var g = ops.Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    const dr = try dfly.draft(p.ld().dfly.?, &p.ld().m, &g, &gt.DenseOps.table, &cache, tail, t1, prompt.len, config.dfly_drafts);
    try ops.evalMany(&.{ dr.tokens, dr.logits });
    const want = try dref.draft(a, &p.c, &p.w, &p.dw, &p.st, src_pos, t1, config.dfly_drafts, .none);
    const lg = try f32Host(a, dr.logits);
    const v = p.c.vocab_size;
    var gap: f64 = 0;
    for (0..config.dfly_drafts) |s| for (0..v) |j| {
        gap = @max(gap, @abs(@as(f64, lg[s * v + j]) - want.logits[s][j]));
    };
    const toks = (mlx.mlx_array_data_uint32(dr.tokens) orelse return error.NoData)[0..config.dfly_drafts];
    std.debug.print("hy4f gpu: drafter: max |logit - reference| {e} (bar {e}), source hidden {e}, drafts {any} vs {any}\n", .{ gap, tol, hgap, toks, want.tokens });
    try testing.expect(gap <= tol and hgap <= tol);
    try testing.expectEqualSlices(u32, want.tokens, toks);
}

test "hy4f gpu: DFly2.1 anchor logits and confidence match the float64 reference across seven slots" {
    if (gt.skip()) return error.SkipZigTest;
    const p = try Proof.initDfly21();
    defer p.deinit();
    const a = p.arena.allocator();
    var cache: gt.Dense = .{};
    defer cache.deinit();
    const prompt = reference.proof_tokens;
    const anchor = try p.forward(&cache, &prompt, 0);
    const tail = tailOf(p);
    try testing.expectEqual(@as(u32, prompt.len), tail.at);
    var g = ops.Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    const count = config.dfly21_drafts;
    const want = try dref.draft(a, &p.c, &p.w, &p.dw, &p.st, prompt.len - 1, anchor, count, .none);
    const got = try dfly.draft(p.ld().dfly.?, &p.ld().m, &g, &gt.DenseOps.table, &cache, tail, anchor, prompt.len, count);
    const logits = try f32Host(a, got.logits);
    const confidence = try f32Host(a, got.confidence orelse return error.MissingDflyConfidence);
    try ops.eval(got.tokens);
    const tokens = (mlx.mlx_array_data_uint32(got.tokens) orelse return error.NoData)[0..count];
    try testing.expectEqualSlices(u32, want.tokens, tokens);
    var logit_gap: f64 = 0;
    var confidence_gap: f64 = 0;
    for (want.logits, want.confidence.?, 0..) |row, prob, s| {
        for (row, logits[s * row.len ..][0..row.len]) |ref_logit, actual| {
            logit_gap = @max(logit_gap, @abs(ref_logit - actual));
        }
        confidence_gap = @max(confidence_gap, @abs(prob - confidence[s]));
    }
    std.debug.print("hy4f gpu: DFly2.1 seven-slot logit gap {e}, confidence gap {e}\n", .{ logit_gap, confidence_gap });
    try testing.expect(logit_gap <= tol and confidence_gap <= tol);
    const one = try dfly.draft(p.ld().dfly.?, &p.ld().m, &g, &gt.DenseOps.table, &cache, tail, anchor, prompt.len, 1);
    try testing.expectEqualSlices(f32, logits[0..p.c.vocab_size], try f32Host(a, one.logits));
    try testing.expectEqualSlices(f32, confidence[0..1], try f32Host(a, one.confidence.?));

    p.ld().m.cfg.dfly_batch_head = true;
    for ([_]u32{ 1, 2, count }) |depth| {
        const batched = try dfly.draft(p.ld().dfly.?, &p.ld().m, &g, &gt.DenseOps.table, &cache, tail, anchor, prompt.len, depth);
        try ops.eval(batched.tokens);
        const batched_tokens = (mlx.mlx_array_data_uint32(batched.tokens) orelse return error.NoData)[0..depth];
        try testing.expectEqualSlices(u32, tokens[0..depth], batched_tokens);
        const batched_logits = try f32Host(a, batched.logits);
        for (logits[0 .. depth * p.c.vocab_size], batched_logits) |expected, actual| {
            try testing.expectApproxEqAbs(expected, actual, 1e-5);
        }
        const batched_confidence = try f32Host(a, batched.confidence.?);
        for (confidence[0..depth], batched_confidence) |expected, actual| {
            try testing.expectApproxEqAbs(expected, actual, 1e-5);
        }
    }

    const result = try p.round(&cache, anchor, prompt.len, count, .{});
    try testing.expectEqual(@as(u32, count + 1), result.round.rows);
    try testing.expectEqualSlices(u32, want.tokens, result.drafts[0..count]);
    var meter: [256]u8 = undefined;
    try testing.expect(std.mem.indexOf(u8, round_mod.meterLine(p.ld().dfly.?, 0, &meter), "mean_confidence=") != null);
    var plain: [count + 2]u32 = undefined;
    try plainRun(p, plain.len, &plain);
    try testing.expectEqualSlices(u32, plain[0..result.round.n], result.round.tokens[0..result.round.n]);
    try testing.expectEqual(plain[result.round.n], result.round.next_token);

    var exact_cache: gt.Dense = .{};
    defer exact_cache.deinit();
    try testing.expectEqual(anchor, try p.forward(&exact_cache, &prompt, 0));
    const retained = try p.round(&exact_cache, anchor, prompt.len, count, .{ .drafts = plain[1 .. 1 + count] });
    try testing.expectEqual(@as(u32, count), retained.round.accepted);
    try testing.expectEqual(plain[count + 1], retained.round.next_token);
}

// Bar: at every draft count (`Dfly.cfg.drafts` 1 ..= 5), rounds from the prompt, planted (the plain stream with one
// wrong draft every other round: the second, or the only one) and then the drafter's own, commit plain greedy decode's
// 24 tokens exactly, every row up to the first rejection reproducing plain greedy, every accepted draft its verify
// row's argmax, no round verifying more than the count; the request's meter line counts the rounds and accepted drafts,
// then resets. The red check: the same planted run accepting one wrong draft a round no longer commits the plain tokens.
test "hy4f gpu: drafted greedy rounds commit exactly plain greedy decode's tokens at every draft count, and a planted wrong accept does not" {
    if (gt.skip()) return error.SkipZigTest;
    const p = try Proof.init();
    defer p.deinit();
    try greedyRounds(p, "switches off");
}

// The index switches (`indexSwitches`: the fused HC load, `idx_cache`, prompt reuse level 3, the kit router,
// `idx_kernels`) under the drafter: the same rounds commit plain greedy decode's tokens (both under the same switches)
// at every draft count.
test "hy4f gpu: drafted greedy rounds on the index switches (hc_fused, idx_cache, pf reuse 3, router_kit, idx_kernels) commit exactly plain greedy decode's tokens at every draft count" {
    if (gt.skip()) return error.SkipZigTest;
    const pf_reuse = @import("pf_reuse.zig");
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    const p = try Proof.initFused(true);
    defer p.deinit();
    try testing.expect(p.ld().m.hc_fused);
    indexSwitches(p, 0);
    try greedyRounds(p, "index switches");
}

/// A 5-draft draft from the prompt's source row on a fresh cache: its logits on the host (in `a`) and tokens.
fn promptDraft(p: *Proof, a: std.mem.Allocator) !struct { logits: []f32, tokens: [config.dfly_drafts]u32, t1: u32 } {
    var cache: gt.Dense = .{};
    defer cache.deinit();
    const prompt = reference.proof_tokens;
    const t1 = try p.forward(&cache, &prompt, 0);
    var g = ops.Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    const dr = try dfly.draft(p.ld().dfly.?, &p.ld().m, &g, &gt.DenseOps.table, &cache, tailOf(p), t1, prompt.len, config.dfly_drafts);
    try ops.evalMany(&.{ dr.tokens, dr.logits });
    var toks: [config.dfly_drafts]u32 = undefined;
    @memcpy(&toks, (mlx.mlx_array_data_uint32(dr.tokens) orelse return error.NoData)[0..config.dfly_drafts]);
    return .{ .logits = try f32Host(a, dr.logits), .tokens = toks, .t1 = t1 };
}

// Bar: each drafter option on the host switches (`hostSwitches`; the drafter's sparse attention, its lean load, both):
// the 5-draft logits from the prompt's source row within the float64 drafter's bar (gap printed), their entries against
// the switch-off arm counted (the option's exactness class), engaged (a fault planted in the option's own path moves the
// logits), and drafted greedy rounds commit plain greedy decode's tokens at every draft count (the drafter only
// proposes; the verify decides).
test "hy4f gpu: dfly sparse and lean on the host switches (index switches, cadence 1, attn_sparse, sparse_sk, pf_host, hc_onepass): drafter logits within the float64 bar, drafted greedy rounds commit plain greedy's tokens" {
    if (gt.skip()) return error.SkipZigTest;
    // an MLX failure names its cause and fails the test (the default handler exits the process unnamed)
    mlx.installErrorHandler();
    const pf_reuse = @import("pf_reuse.zig");
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    // the lean load at the parse, so the load builds the fused weights; the arms then toggle `cfg.lean`
    const p = blk: {
        const saved = config.options;
        defer config.options = saved;
        config.options.dfly_lean = true;
        break :blk try Proof.initFused(true);
    };
    defer p.deinit();
    const m = &p.ld().m;
    // sparse_sk needs Hy4's attention geometry for its kernel: this fixture keeps the sparse switches' route
    hostSwitches(p);
    defer {
        m.attn_sparse = false;
        m.sparse_sk = false;
        m.pf_host = false;
        m.hc_onepass = false;
    }
    const d = p.ld().dfly.?;
    try testing.expect(d.cfg.lean);
    defer {
        d.cfg.sparse = false;
        d.cfg.lean = false;
        d.fault = .none;
    }
    var ta = std.heap.ArenaAllocator.init(gpa);
    defer ta.deinit();
    const a = ta.allocator();
    d.cfg.lean = false;
    const base = try promptDraft(p, a);
    const want = try dref.draft(a, &p.c, &p.w, &p.dw, &p.st, reference.proof_tokens.len - 1, base.t1, config.dfly_drafts, .none);
    const v = p.c.vocab_size;
    const Gap = struct {
        fn of(x: []const f32, w: []const []const f64, vv: usize) f64 {
            var gm: f64 = 0;
            for (0..config.dfly_drafts) |si| for (0..vv) |j| {
                gm = @max(gm, @abs(@as(f64, x[si * vv + j]) - w[si][j]));
            };
            return gm;
        }
    };
    const g0 = Gap.of(base.logits, want.logits, v);
    std.debug.print("hy4f dfly option arm=off gap={e} bar={e} drafts={any} want={any}\n", .{ g0, tol, base.tokens, want.tokens });
    try testing.expect(g0 <= tol);
    const Arm = struct { name: []const u8, sparse: bool, lean: bool };
    const arms = [_]Arm{ .{ .name = "sparse", .sparse = true, .lean = false }, .{ .name = "lean", .sparse = false, .lean = true }, .{ .name = "sparse+lean", .sparse = true, .lean = true } };
    for (arms) |arm| {
        d.cfg.sparse = arm.sparse;
        d.cfg.lean = arm.lean;
        const got = try promptDraft(p, a);
        const gap = Gap.of(got.logits, want.logits, v);
        var differ: usize = 0;
        var dmax: f64 = 0;
        for (base.logits, got.logits) |x, y| {
            differ += @intFromBool(@as(u32, @bitCast(x)) != @as(u32, @bitCast(y)));
            dmax = @max(dmax, @abs(@as(f64, x) - y));
        }
        // engaged: the lever's own planted fault moves the logits
        d.fault = if (arm.sparse) .sparse_no_causal else .lean_gate_shift;
        const red = try promptDraft(p, a);
        d.fault = .none;
        var moved: f64 = 0;
        for (got.logits, red.logits) |x, y| moved = @max(moved, @abs(@as(f64, x) - y));
        std.debug.print("hy4f dfly option arm={s} gap={e} bar={e} differ_from_off={d}/{d} max_diff={e} drafts={any} red_fault_moves={e}\n", .{ arm.name, gap, tol, differ, base.logits.len, dmax, got.tokens, moved });
        try testing.expect(gap <= tol);
        try testing.expect(moved > 0);
        try greedyRounds(p, arm.name);
    }
}

// `Config.engram_gemv` under the drafter: with the tiny Engram at decoder layer 1, the prompt's source row is the
// float64 target's (with the Engram's float64 update; hidden within the bar), and drafted greedy rounds commit plain
// greedy decode's tokens at every draft count, the switch off and on; under the switch every round's verify (2 ..= 6
// rows) and every plain decode step take the Engram's three launches, off it the prologue alone (the same forwards:
// more launches on).
test "hy4f gpu: drafted greedy rounds with an Engram commit exactly plain greedy decode's tokens at every draft count, engram_gemv off and on" {
    if (gt.skip()) return error.SkipZigTest;
    const pe = try eg.ProofEngram.init("dfly", &reference.proof_tokens);
    defer pe.deinit();
    var off_calls: u64 = 0;
    for ([_]bool{ false, true }) |gemv| {
        const p = try Proof.initEngram(pe, gemv);
        defer p.deinit();
        const e = p.ld().engram orelse return error.NoEngram;
        try testing.expectEqual(gemv, e.w[0].kv != null);
        var ta = std.heap.ArenaAllocator.init(gpa);
        defer ta.deinit();
        const row = try promptRow(p, ta.allocator(), &p.st);
        var hgap: f64 = 0;
        for (row.hidden, p.st.hidden[reference.proof_tokens.len - 1]) |x, y| hgap = @max(hgap, @abs(@as(f64, x) - y));
        std.debug.print("hy4f engram gemv dfly gemv={d}: source hidden gap to the float64 target with the Engram {e} (bar {e}), selections differ {d}\n", .{ @intFromBool(gemv), hgap, tol, row.sel_differ });
        try testing.expect(hgap <= tol);
        try testing.expectEqual(@as(usize, 0), row.sel_differ);
        const k0 = engram_fused.launches.load(.monotonic) + engram_fused.mlx_projections.load(.monotonic);
        try greedyRounds(p, if (gemv) "Engram, engram_gemv on" else "Engram, switch off");
        const k1 = engram_fused.launches.load(.monotonic) + engram_fused.mlx_projections.load(.monotonic);
        try testing.expect(k1 > k0);
        if (gemv) try testing.expect(k1 - k0 > off_calls) else off_calls = k1 - k0;
    }
}

// The Engram's keep-warm read (`HY4F_ENGRAM_WARM`, store.zig's module doc) under the drafter, with the tiny Engram at
// decoder layer 1 and engram_gemv as served: the prompt's source row and the drafted run's decisions (`roundsDigest`)
// are the switch off's bit for bit, drafted greedy rounds commit plain greedy decode's tokens at every draft count,
// and the warm thread read rows meanwhile (a 200 us idle). Its red check is engram_gemv_test.zig's `engram warm`.
test "hy4f gpu: engram warm dfly: drafted greedy rounds with an Engram and the keep-warm read as with it off (the source row and the rounds' digest bit for bit), plain greedy's tokens at every draft count" {
    if (gt.skip()) return error.SkipZigTest;
    const pf_test = @import("pf_test.zig");
    const pe = try eg.ProofEngram.init("dflywarm", &reference.proof_tokens);
    defer pe.deinit();
    var ta = std.heap.ArenaAllocator.init(gpa);
    defer ta.deinit();
    var hidden: [2][]f32 = undefined;
    var dg: [2]Digest = undefined;
    var warm: u64 = 0;
    for ([_]u32{ 0, 200 }, 0..) |us, i| {
        engram_hook.warm_test = us;
        const made = Proof.initEngram(pe, true);
        engram_hook.warm_test = null;
        const p = try made;
        defer p.deinit();
        const e = p.ld().engram orelse return error.NoEngram;
        try testing.expectEqual(us != 0, e.store.warm != null);
        hidden[i] = (try promptRow(p, ta.allocator(), &p.st)).hidden;
        dg[i] = try roundsDigest(p);
        try greedyRounds(p, if (us != 0) "Engram, keep-warm on" else "Engram, keep-warm off");
        if (us != 0) warm = e.store.warmReads();
    }
    const differ = try pf_test.bitDiff(hidden[0], hidden[1]);
    std.debug.print("hy4f engram warm dfly: rounds digest on {s} off {s}; source hidden differs {d}/{d}; warm reads {d}\n", .{ dg[1].line(), dg[0].line(), differ, hidden[0].len, warm });
    try testing.expectEqual(dg[0].h, dg[1].h);
    try testing.expectEqual(@as(usize, 0), differ);
    try testing.expect(warm > 0);
}

/// The prompt's source row against the float64 target's (`st`): the selections' entries that differ (every draft
/// layer's, crossed), and the source hidden as f32 on the host (in `a`).
fn promptRow(p: *Proof, a: std.mem.Allocator, st: *const reference.State) !struct { sel_differ: usize, hidden: []f32 } {
    var cache: gt.Dense = .{};
    defer cache.deinit();
    const prompt = reference.proof_tokens;
    _ = try p.forward(&cache, &prompt, 0);
    const tail = tailOf(p);
    if (tail.at != prompt.len) return error.TailNotAtPrompt;
    const d = p.c.dfly.?;
    var differ: usize = 0;
    for (0..d.layers) |i| {
        const want = st.sel[d.index_layers[i]][prompt.len - 1].?;
        if (tail.sel[i].ctx == null) return error.NoSelection;
        var g = ops.Graph.init(gpa, mlx.gpuStream());
        defer g.deinit();
        const u = try g.contiguous(try g.astype(.{ .ctx = tail.sel[i].ctx }, .uint32));
        try ops.eval(u);
        const got = (mlx.mlx_array_data_uint32(u) orelse return error.NoData)[0..mlx.mlx_array_size(u)];
        if (got.len != want.len) return error.SelectionLength;
        for (want, got) |wv, gv| differ += @intFromBool(wv != (gv != 0));
    }
    return .{ .sel_differ = differ, .hidden = try f32Host(a, .{ .ctx = tail.hidden.ctx }) };
}

// Bar: on the index switches at prompt cadence 1 with `attn_sparse` the prompt's source-row selections are the float64
// target's bit for bit, so the drafter's capture reads the gathered path's own selections; drafted greedy rounds then
// commit plain greedy decode's tokens (both under the same switches) at every draft count. Engaged: a planted fault in
// the arm's own path (its sink dropped) moves the source hidden. Red check: the gathered path without the own group
// (`sparse_fault = .no_own_group`) changes the captured selections.
test "hy4f gpu: dfly under the sparse attention on the index switches at cadence 1: the source row's selections stay the float64 target's, drafted greedy rounds commit plain greedy's tokens" {
    if (gt.skip()) return error.SkipZigTest;
    const pf_reuse = @import("pf_reuse.zig");
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    const p = try Proof.initFused(true);
    defer p.deinit();
    const m = &p.ld().m;
    indexSwitches(p, 1);
    defer {
        m.attn_sparse = false;
        m.sparse_fault = .none;
    }
    var ta = std.heap.ArenaAllocator.init(gpa);
    defer ta.deinit();
    const a = ta.allocator();
    const Arm = struct { name: []const u8, sparse: bool };
    const arms = [_]Arm{.{ .name = "sparse", .sparse = true }};
    for (arms) |arm| {
        m.attn_sparse = arm.sparse;
        const st = &p.st;
        const row = try promptRow(p, a, st);
        var moved: f64 = std.math.inf(f64);
        if (arm.sparse) {
            m.sparse_fault = .no_sink;
            const f = try promptRow(p, a, st);
            m.sparse_fault = .none;
            moved = 0;
            for (row.hidden, f.hidden) |x, y| moved = @max(moved, @abs(@as(f64, x) - y));
        }
        // red: the gathered route's capture without the own group
        var red: usize = 0;
        if (arm.sparse) {
            m.sparse_fault = .no_own_group;
            red = (try promptRow(p, a, st)).sel_differ;
            m.sparse_fault = .none;
        }
        std.debug.print("hy4f dfly attn arm={s} sel_differ={d} fault_moves_hidden={e} red_no_own_group_sel_differ={d}\n", .{ arm.name, row.sel_differ, moved, red });
        try testing.expectEqual(@as(usize, 0), row.sel_differ);
        try testing.expect(moved > 0);
        if (arm.sparse) try testing.expect(red > 0);
        try greedyRounds(p, arm.name);
    }
}

/// Plain greedy decode's first 24 tokens after the proof prompt against drafted greedy rounds at every draft count:
/// planted drafts (every other round one wrong), the drafter's own, and a planted wrong accept (the red check).
fn greedyRounds(p: *Proof, what: []const u8) !void {
    const n = 24;
    var plain: [n]u32 = undefined;
    try plainRun(p, n, &plain);
    const prompt = reference.proof_tokens;
    const d = p.ld().dfly.?;
    for ([_]u32{ 1, 2, 3, 4, 5 }) |nd| inline for (.{ .planted, .drafter, .wrong }) |arm| {
        d.cfg.drafts = nd;
        var cache: gt.Dense = .{};
        defer cache.deinit();
        var got: [n + config.dfly_block]u32 = undefined;
        got[0] = try p.forward(&cache, &prompt, 0);
        var have: usize = 1;
        var pos: u32 = prompt.len;
        var rounds: usize = 0;
        var kept: usize = 0;
        while (have < n) : (rounds += 1) {
            const cap: u32 = @intCast(n - have - 1);
            var plant: [config.dfly_drafts]u32 = undefined;
            const pl: round_mod.Plant = if (arm == .drafter) .{} else blk: {
                const k = @min(nd, n - have - 1);
                for (0..k) |i| plant[i] = plain[have + i];
                if (k > 0 and rounds % 2 == 0) plant[@min(1, k - 1)] = (plant[@min(1, k - 1)] + 1) % 256;
                break :blk .{ .drafts = plant[0..k], .accept_wrong = arm == .wrong };
            };
            const res = try p.round(&cache, got[have - 1], pos, cap, pl);
            const r = res.round;
            try testing.expect(r.rows <= nd + 1);
            if (arm != .wrong) {
                for (0..r.accepted + 1) |i| {
                    try testing.expectEqual(plain[have - 1 + i], r.tokens[i]);
                    try testing.expectEqual(plain[have + i], res.argmax[i]);
                }
                for (0..r.accepted) |i| try testing.expectEqual(res.argmax[i], res.drafts[i]);
            }
            for (r.tokens[1..r.n], 1..) |t, i| got[have + i - 1] = t;
            have += r.n - 1;
            got[have] = r.next_token;
            have += 1;
            kept += r.accepted;
            pos = @intCast(r.position);
        }
        std.debug.print("hy4f gpu: drafted run, {s} ({s}, {d} drafts): {d} rounds, {d} drafts accepted\n", .{ what, @tagName(arm), nd, rounds, kept });
        var mb: [256]u8 = undefined;
        const line = round_mod.meterLine(d, 0, &mb);
        var want_buf: [96]u8 = undefined;
        try testing.expect(std.mem.indexOf(u8, line, try std.fmt.bufPrint(&want_buf, "mode=dfly attempts={d} accepts={d} ", .{ rounds, kept })) != null);
        try testing.expectEqual(@as(usize, 0), round_mod.meterLine(d, 0, &mb).len);
        if (arm == .wrong) {
            try testing.expect(!std.mem.eql(u32, &plain, got[0..n]));
        } else {
            try testing.expectEqualSlices(u32, &plain, got[0..n]);
            if (arm == .planted) try testing.expect(kept > 0);
        }
    };
    d.cfg.drafts = config.dfly_drafts;
}

/// The drafted-rounds proof at the run's numerics (`greedyRounds` or `likeRounds`): drafted == plain greedy where a
/// 1-row forward and a 2..6-row forward compute the same f32 numerics (`widthExact`: f32 rows with MLX's TF32 off, as on
/// the small fixtures, whose proofs force TF32 off); elsewhere like for like (`likeRounds`).
///
/// Why plain greedy is not the reference elsewhere (the sk switches at Hy4's attention geometry, the drafter proof's
/// thresholds): the largest logit gap between w-row forwards (w = 2..6) and 1-row plain decode over the same tokens,
/// the indices of 23 where the w-row argmax leaves plain's, and the top-2 margins (plain; width 2) at the first one:
///
///   config               TF32  SK                 max gap  indices parting  first: plain margin; width-2 margin
///   f32 rows, fp16 kv_b  off   on = off (no kernel) 5e-5    0                -
///   f32 rows, fp16 kv_b  on    on                 2.78     2                index 20: 0.1095; 0.0877
///   f32 rows, fp16 kv_b  on    off (MLX's route)  2.80     1                index 20: 0.0442; 0.0859
///   bf16 rows            off   on = off           3.1      2-3              index 15: 0.4976; 0.3035
///   bf16 rows            on    on                 3.06     5                index 7:  0.7476; 0.0627
///   bf16 rows            on    off                1.25     3                index 3:  0.0180; 0.0044
///
/// The cause is the forward's width, not `sparse_sk` (which takes only forwards past 8 rows: here the shared 30-row
/// prompt): MLX c69303b0 mlx/backend/metal/matmul.cpp runs an f32 matmul of M == 1 as `gemv` in full f32 (~1648);
/// `gemv_wide` serves 2..15 rows for fp16 / bf16 outputs only; an f32 matmul of 2+ rows goes to `steel_matmul`, whose
/// `use_nax` (:964-966) picks the TF32 NAX GEMM (:1087). bf16 rows round differently at 1 row and at 2+ rows even with
/// TF32 off. Every round's argmaxes equalled a w-row forward's over the same tokens on a cache built the same way.
fn draftedRounds(p: *Proof, what: []const u8) !void {
    if (widthExact(p)) {
        std.debug.print("hy4f gpu: drafted rounds ({s}): f32 rows, TF32 off: drafted == plain greedy\n", .{what});
        return greedyRounds(p, what);
    }
    std.debug.print("hy4f gpu: drafted rounds ({s}): {s} rows, TF32 {s}: like for like\n", .{ what, @tagName(p.ld().m.act), if (gt.tf32Run()) "on" else "off" });
    return likeRounds(p, what);
}

/// Whether a 1-row and a 2..6-row forward compute the same f32 numerics: f32 rows and MLX's TF32 off (MLX reads
/// MLX_ENABLE_TF32 once a process: `gt.tf32Run`).
fn widthExact(p: *Proof) bool {
    return p.ld().m.act == .float32 and !gt.tf32Run();
}

/// `greedyRounds`' runs (24 tokens after the proof prompt at 1..5 drafts: planted drafts, every other round one wrong;
/// the drafter's own; a planted wrong accept), each held like for like: every round's verify rows' argmaxes equal a
/// forward's of the same rows (`t1` and the round's drafts) at the same position on the cache as it stood before the
/// round (a copy: that forward's source row goes to slot 1), every row compared, the last rounds' one-row verifies
/// included; and the acceptance is exact against the verify's own argmaxes (the accepted drafts are its argmaxes, the
/// first draft past them is not, the next token is the argmax after the last accepted). The round's meter line counts
/// its rounds and accepted drafts. Red check: the planted wrong accept fails the acceptance in at least one round. Plain
/// greedy is reported beside each run, not held.
fn likeRounds(p: *Proof, what: []const u8) !void {
    const n = 24;
    var ta = std.heap.ArenaAllocator.init(gpa);
    defer ta.deinit();
    const a = ta.allocator();
    var plain: [n]u32 = undefined;
    try plainRun(p, n, &plain);
    const prompt = reference.proof_tokens;
    const d = p.ld().dfly.?;
    const v: usize = p.c.vocab_size;
    for ([_]u32{ 1, 2, 3, 4, 5 }) |nd| inline for (.{ .planted, .drafter, .wrong }) |arm| {
        d.cfg.drafts = nd;
        var cache: gt.Dense = .{};
        defer cache.deinit();
        var got: [n + config.dfly_block]u32 = undefined;
        got[0] = try p.forward(&cache, &prompt, 0);
        var have: usize = 1;
        var pos: u32 = prompt.len;
        var rounds: usize = 0;
        var kept: usize = 0;
        var rows_checked: usize = 0;
        var accept_bad: usize = 0;
        while (have < n) : (rounds += 1) {
            const cap: u32 = @intCast(n - have - 1);
            var plant: [config.dfly_drafts]u32 = undefined;
            const pl: round_mod.Plant = if (arm == .drafter) .{} else blk: {
                const k = @min(nd, n - have - 1);
                for (0..k) |i| plant[i] = plain[@min(have + i, n - 1)];
                if (k > 0 and rounds % 2 == 0) plant[@min(1, k - 1)] = (plant[@min(1, k - 1)] + 1) % 256;
                break :blk .{ .drafts = plant[0..k], .accept_wrong = arm == .wrong };
            };
            var before = cloneDense(&cache);
            defer before.deinit();
            const t1 = got[have - 1];
            const res = try p.round(&cache, t1, pos, cap, pl);
            const r = res.round;
            try testing.expect(r.rows >= 1 and r.rows <= nd + 1);
            // like for like: the same rows at the same position on the cache as it stood
            var ids: [config.dfly_block]u32 = undefined;
            ids[0] = t1;
            for (1..r.rows) |i| ids[i] = res.drafts[i - 1];
            const tf = try p.forwardSide(a, &before, ids[0..r.rows], pos);
            for (0..r.rows) |i| try testing.expectEqual(argmaxRow(tf[i * v ..][0..v]), res.argmax[i]);
            rows_checked += r.rows;
            // the acceptance against the verify's own argmaxes
            var ok = r.accepted + 1 <= r.rows and r.next_token == res.argmax[r.accepted];
            if (ok) for (0..r.accepted) |i| {
                ok = ok and res.drafts[i] == res.argmax[i];
            };
            if (ok and r.accepted + 1 < r.rows) ok = res.drafts[r.accepted] != res.argmax[r.accepted];
            if (arm == .wrong) accept_bad += @intFromBool(!ok) else try testing.expect(ok);
            for (r.tokens[1..r.n], 1..) |t, i| got[have + i - 1] = t;
            have += r.n - 1;
            got[have] = r.next_token;
            have += 1;
            kept += r.accepted;
            pos = @intCast(r.position);
        }
        const same_as_plain = std.mem.eql(u32, &plain, got[0..n]);
        std.debug.print("hy4f gpu: like-for-like drafted run, {s} ({s}, {d} drafts): {d} rounds, {d} drafts accepted, {d} verify rows equal to the same rows' forward, {d} rounds whose acceptance left the verify's argmaxes; plain greedy's tokens: {s}\n", .{ what, @tagName(arm), nd, rounds, kept, rows_checked, accept_bad, if (same_as_plain) "the same" else "other (the width's numerics)" });
        var mb: [256]u8 = undefined;
        const line = round_mod.meterLine(d, 0, &mb);
        var want_buf: [96]u8 = undefined;
        try testing.expect(std.mem.indexOf(u8, line, try std.fmt.bufPrint(&want_buf, "mode=dfly attempts={d} accepts={d} ", .{ rounds, kept })) != null);
        try testing.expectEqual(@as(usize, 0), round_mod.meterLine(d, 0, &mb).len);
        if (arm == .wrong) try testing.expect(accept_bad > 0);
        if (arm == .planted) try testing.expect(kept > 0);
    };
    d.cfg.drafts = config.dfly_drafts;
}

/// A second handle on every layer's K, V and states of `src` (the arrays shared, not copied: a forward on either
/// grows its own).
fn cloneDense(src: *const gt.Dense) gt.Dense {
    var c: gt.Dense = .{};
    for (&c.k, &c.v, &c.conv, &c.ssm, src.k, src.v, src.conv, src.ssm) |*k, *vv, *cv, *sm, sk, sv, scv, ssm| {
        if (sk.ctx != null) k.* = ref(sk);
        if (sv.ctx != null) vv.* = ref(sv);
        if (scv.ctx != null) cv.* = ref(scv);
        if (ssm.ctx != null) sm.* = ref(ssm);
    }
    return c;
}

fn argmaxRow(r: []const f32) u32 {
    var b: usize = 0;
    for (r, 0..) |x, i| if (x > r[b]) {
        b = i;
    };
    return @intCast(b);
}

// Bar: a round verifying t1 and three drafts, the second wrong, keeps one; then every layer's K and V (the indexed
// layers' latents and token keys, the sliding rings) are those of a forward of the two kept tokens alone within 1e-5 and
// of plain decode within the bar, the source row is that forward's (hidden within 1e-5, selections bit for bit), the
// next round from it verifies as plain decode does, and the Engram history moves on by the kept ids alone.
test "hy4f gpu: a partial accept's rewind leaves the cache, the source row and the Engram history as the kept rows' own forward" {
    if (gt.skip()) return error.SkipZigTest;
    const p = try Proof.init();
    defer p.deinit();
    var plain: [8]u32 = undefined;
    try plainRun(p, plain.len, &plain);
    const prompt = reference.proof_tokens;
    const pos: u32 = prompt.len;
    const layers = p.c.num_hidden_layers;
    var drafted: gt.Dense = .{};
    defer drafted.deinit();
    _ = try p.forward(&drafted, &prompt, 0);
    const plant = [_]u32{ plain[1], (plain[2] + 1) % 256, plain[3] };
    const res = try p.round(&drafted, plain[0], pos, 7, .{ .drafts = &plant });
    try testing.expectEqual(@as(u32, 1), res.round.accepted);
    try testing.expectEqual(@as(u64, pos + 2), res.round.position);
    // the drafted cache's source row, held before the reference forwards replace it
    const t = tailOf(p);
    try testing.expectEqual(pos + 2, t.at);
    const dh = ref(t.hidden);
    defer _ = mlx.mlx_array_free(dh);
    var ds: [config.max_dfly_layers]mlx.mlx_array = undefined;
    for (t.sel[0..p.c.dfly.?.layers], ds[0..p.c.dfly.?.layers]) |s, *o| {
        try testing.expect(s.ctx != null);
        o.* = ref(s);
    }
    defer for (ds[0..p.c.dfly.?.layers]) |s| {
        _ = mlx.mlx_array_free(s);
    };
    var serial: gt.Dense = .{};
    defer serial.deinit();
    _ = try p.forward(&serial, &prompt, 0);
    _ = try p.forward(&serial, &.{plain[0]}, pos);
    _ = try p.forward(&serial, &.{plain[1]}, pos + 1);
    var whole: gt.Dense = .{};
    defer whole.deinit();
    _ = try p.forward(&whole, &prompt, 0);
    _ = try p.forward(&whole, &.{ plain[0], plain[1] }, pos);
    const vs_whole = try cacheGap(&drafted, &whole, layers);
    const vs_serial = try cacheGap(&drafted, &serial, layers);
    const wt = tailOf(p);
    const h_gap = try arrayGap(dh, .{ .ctx = wt.hidden.ctx });
    var sel_gap: f64 = 0;
    for (ds[0..p.c.dfly.?.layers], wt.sel[0..p.c.dfly.?.layers]) |x, y| sel_gap = @max(sel_gap, try arrayGap(x, y));
    std.debug.print("hy4f gpu: rewind: largest cache gap vs the kept rows' forward {e:.3}, vs plain decode {e:.3}; source hidden {e:.3}, selections {e:.3}\n", .{ vs_whole, vs_serial, h_gap, sel_gap });
    try testing.expect(vs_whole < 1e-5 and vs_serial < tol and h_gap < 1e-5 and sel_gap == 0);
    // the next round from the rewound cache verifies plain's continuation
    const nx = try p.round(&drafted, res.round.next_token, pos + 2, 7, .{ .drafts = plain[3..6] });
    try testing.expectEqual(plain[2], res.round.next_token);
    try testing.expectEqual(@as(u32, 3), nx.round.accepted);
    try testing.expectEqualSlices(u32, plain[3..7], nx.argmax[0..4]);
    // the Engram history: a verify of 4 ids that keeps 2 leaves what their serial forwards leave
    var hv: gt.Dense = .{};
    defer hv.deinit();
    var hs: gt.Dense = .{};
    defer hs.deinit();
    var hb: [2]u32 = undefined;
    const before = [_]u32{ 11, 12 };
    const ids = [_]u32{ 13, 14, 15, 16 };
    for ([_]*gt.Dense{ &hv, &hs }) |hc| try engram_hook.setHistory(&gt.DenseOps.table, hc, &.{}, &before);
    try engram_hook.setHistory(&gt.DenseOps.table, &hv, &before, &ids);
    try round_mod.rewindHistory(&gt.DenseOps.table, &hv, &before, &ids, 1);
    try engram_hook.setHistory(&gt.DenseOps.table, &hs, &before, ids[0..1]);
    var mid: [2]u32 = undefined;
    @memcpy(&mid, try engram_hook.history(&gt.DenseOps.table, &hs, 3, &hb));
    try engram_hook.setHistory(&gt.DenseOps.table, &hs, &mid, ids[1..2]);
    var got: [2]u32 = undefined;
    @memcpy(&got, try engram_hook.history(&gt.DenseOps.table, &hv, 4, &hb));
    try testing.expectEqualSlices(u32, &.{ 13, 14 }, &got);
    try testing.expectEqualSlices(u32, &got, try engram_hook.history(&gt.DenseOps.table, &hs, 4, &hb));
}

/// The target's kv_b halves cast to fp16 (a pack's dtype; the fixture stores f32), evaluated, held by `hg` (which
/// must outlive the proof's forwards).
fn fp16Kvb(p: *Proof, hg: *ops.Graph) !void {
    for (p.ld().m.layers) |*ly| {
        ly.attn.wk = try hg.contiguous(try hg.astype(ly.attn.wk, .float16));
        ly.attn.wv_t = try hg.contiguous(try hg.astype(ly.attn.wv_t, .float16));
        try ops.evalMany(&.{ ly.attn.wk, ly.attn.wv_t });
    }
}

/// The index switches on a drafter proof (the fused HC is the load's: `Proof.initFused(true)`): `idx_cache`, the
/// prompt pass's reuse level 3 with the kit router and cadence `cadence`, `idx_kernels`.
fn indexSwitches(p: *Proof, cadence: u8) void {
    const m = &p.ld().m;
    m.cfg.idx_cache = true;
    m.cfg.sw = .{ .reuse = 3, .router_kit = true, .cadence = cadence };
    m.idx_kernels = true;
}

/// The sparse switches: the index switches at cadence 1 and `attn_sparse`.
fn sparseSwitches(p: *Proof) void {
    indexSwitches(p, 1);
    p.ld().m.attn_sparse = true;
}

/// The sk switches: the sparse switches and `sparse_sk`.
fn skSwitches(p: *Proof) void {
    sparseSwitches(p);
    p.ld().m.sparse_sk = true;
}

/// The host switches: the sk switches, `pf_host` and `hc_onepass`, the one-pass mixes at the served threshold
/// (`hc.mixes_min_rows`: no prompt here takes the dispatch, as served it never takes decode or verify rows; the
/// switch-on vs switch-off tests take it at 1 row).
fn hostSwitches(p: *Proof) void {
    skSwitches(p);
    p.ld().m.pf_host = true;
    p.ld().m.hc_onepass = true;
}

const Digest = struct {
    h: u64,
    rounds: usize,
    buf: [64]u8 = undefined,
    fn line(d: *Digest) []const u8 {
        return std.fmt.bufPrint(&d.buf, "fnv={x:0>16} rounds={d}", .{ d.h, d.rounds }) catch unreachable;
    }
};

/// A drafted run's decisions at 5 drafts (the drafter's own and planted ones, every other round one wrong) and plain
/// greedy's tokens folded into one FNV-1a digest, under the proof's switches; each run commits plain greedy's tokens.
fn roundsDigest(p: *Proof) !Digest {
    const d = p.ld().dfly.?;
    d.cfg.drafts = 5;
    defer d.cfg.drafts = config.dfly_drafts;
    const n = 24;
    var plain: [n]u32 = undefined;
    try plainRun(p, n, &plain);
    var h: u64 = 0xcbf29ce484222325;
    for (plain) |t| foldWord(&h, t);
    const prompt = reference.proof_tokens;
    var rounds_all: usize = 0;
    inline for (.{ .drafter, .planted }) |arm| {
        var cache: gt.Dense = .{};
        defer cache.deinit();
        var got: [n + config.dfly_block]u32 = undefined;
        got[0] = try p.forward(&cache, &prompt, 0);
        foldWord(&h, got[0]);
        var have: usize = 1;
        var pos: u32 = prompt.len;
        var rounds: usize = 0;
        while (have < n) : (rounds += 1) {
            const cap: u32 = @intCast(n - have - 1);
            var plant: [config.dfly_drafts]u32 = undefined;
            const pl: round_mod.Plant = if (arm == .drafter) .{} else blk: {
                const k: usize = @min(5, n - have - 1);
                for (0..k) |i| plant[i] = plain[have + i];
                if (k > 0 and rounds % 2 == 0) plant[@min(1, k - 1)] = (plant[@min(1, k - 1)] + 1) % 256;
                break :blk .{ .drafts = plant[0..k] };
            };
            const res = try p.round(&cache, got[have - 1], pos, cap, pl);
            const r = res.round;
            for (r.tokens[0..r.n]) |t| foldWord(&h, t);
            for (res.argmax[0..r.rows]) |t| foldWord(&h, t);
            for (res.drafts[0 .. r.rows - 1]) |t| foldWord(&h, t);
            foldWord(&h, r.accepted);
            foldWord(&h, r.next_token);
            foldWord(&h, @intCast(r.position));
            for (r.tokens[1..r.n], 1..) |t, i| got[have + i - 1] = t;
            have += r.n - 1;
            got[have] = r.next_token;
            have += 1;
            pos = @intCast(r.position);
        }
        var mb: [256]u8 = undefined;
        _ = round_mod.meterLine(d, 0, &mb);
        try testing.expectEqualSlices(u32, &plain, got[0..n]);
        rounds_all += rounds;
    }
    return .{ .h = h, .rounds = rounds_all };
}

// The drafter's digests: one drafted run's decisions under a switch set as one FNV-1a digest (`roundsDigest`: plain
// greedy's 24 tokens, then each round's committed tokens, verify argmaxes, drafts, accepted count, next token and
// position at 5 drafts, the drafter's own drafts and then planted ones, every other round one wrong), to hold a
// branch's path to another tree's bit for bit: the same test runs in both trees and the printed digests must match.
// Each run also commits plain greedy's tokens.

test "hy4f gpu: digest: index switches dfly: the drafted greedy rounds on the index switches (hc_fused, idx_cache, pf reuse 3, router_kit, idx_kernels; 5 drafts) as one digest to compare across trees" {
    if (gt.skip()) return error.SkipZigTest;
    const pf_reuse = @import("pf_reuse.zig");
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    const p = try Proof.initFused(true);
    defer p.deinit();
    indexSwitches(p, 0);
    var dg = try roundsDigest(p);
    std.debug.print("hy4f digest index kernels dfly: {s}\n", .{dg.line()});
}

test "hy4f gpu: digest: sparse attention dfly: the drafted greedy rounds on the sparse switches (index switches, cadence 1, attn_sparse; 5 drafts) as one digest to compare across trees" {
    if (gt.skip()) return error.SkipZigTest;
    const pf_reuse = @import("pf_reuse.zig");
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    const p = try Proof.initFused(true);
    defer p.deinit();
    sparseSwitches(p);
    defer p.ld().m.attn_sparse = false;
    var dg = try roundsDigest(p);
    std.debug.print("hy4f digest sparse attention dfly: {s}\n", .{dg.line()});
}

test "hy4f gpu: digest: sparse core dfly: the drafted greedy rounds on the sk switches (sparse switches, sparse_sk; 5 drafts) as one digest to compare across trees" {
    if (gt.skip()) return error.SkipZigTest;
    const pf_reuse = @import("pf_reuse.zig");
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    const p = try Proof.initFused(true);
    defer p.deinit();
    const m = &p.ld().m;
    skSwitches(p);
    defer m.attn_sparse = false;
    defer m.sparse_sk = false;
    var dg = try roundsDigest(p);
    std.debug.print("hy4f digest sparse core dfly: {s}\n", .{dg.line()});
}

// Bar: `pf_host` on the sk switches leaves the drafted run's decisions (the digest) as the switch off leaves them, and
// drafted greedy rounds commit plain greedy decode's tokens at every draft count (planted, the drafter's own, and the
// planted wrong accept as the red check). Engaged: the switch's top-k launches ran.
test "hy4f gpu: idxsel pf host: drafted greedy rounds on the sk switches with pf_host as with it off, and plain greedy's tokens at every draft count" {
    if (gt.skip()) return error.SkipZigTest;
    const pf_reuse = @import("pf_reuse.zig");
    const model = @import("model.zig");
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    const p = try Proof.initFused(true);
    defer p.deinit();
    skSwitches(p);
    const m = &p.ld().m;
    defer {
        m.attn_sparse = false;
        m.pf_host = false;
    }
    var off = try roundsDigest(p);
    m.pf_host = true;
    model.pf_host_stats = .{};
    var on = try roundsDigest(p);
    const st = model.pf_host_stats;
    std.debug.print("hy4f digest pf host dfly: {s} (off {s}) topk={d} headsum={d}\n", .{ on.line(), off.line(), st.topk, st.headsum });
    try testing.expectEqual(off.h, on.h);
    try testing.expect(st.topk > 0 and st.headsum == st.topk);
    try greedyRounds(p, "pf host");
}

// `sparse_sk` under the drafter, at Hy4's attention geometry (32 / 64 heads, the 512 latent; the drafter proof's
// thresholds: the prompt takes the kernel's window and index-row modes), on the sparse switches, in both of gpu-test's
// TF32 settings. Bar: where the kernel runs (TF32 on, gpu-test-sk), engaged (the prompt's source hidden moves from the
// sparse switches' own); then the drafted-rounds proof at the run's numerics (`draftedRounds`) with SK on and off, f32
// rows and bf16 rows: with f32 rows and TF32 off (gpu-test's first run, where the kernel is not available) drafted ==
// plain greedy at drafts 1..5; elsewhere like for like (every verify row's argmax equals the same rows' forward, the
// acceptance exact against them, the planted wrong accept caught). The source row's selections against the float64
// target: reported.
test "hy4f gpu: sk: drafted greedy rounds with sparse_sk at Hy4's attention geometry on the sparse switches, SK on and off, f32 and bf16 rows, at the run's numerics (drafted == plain with f32 rows and TF32 off, else like for like) at drafts 1..5" {
    if (gt.skip()) return error.SkipZigTest;
    const sparse_sk = @import("sparse_sk.zig");
    const pf_reuse = @import("pf_reuse.zig");
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    var ta = std.heap.ArenaAllocator.init(gpa);
    defer ta.deinit();
    const a = ta.allocator();
    const p = try Proof.initJson(try gt.swapJson(a, dref.proof_config_json, &gt.hy4_attention), true, true);
    defer p.deinit();
    const m = &p.ld().m;
    sparseSwitches(p);
    const act = m.act;
    defer {
        m.attn_sparse = false;
        m.sparse_sk = false;
        m.act = act;
    }
    if (sparse_sk.available()) {
        const off = try promptRow(p, a, &p.st);
        m.sparse_sk = true;
        const on = try promptRow(p, a, &p.st);
        var moved: f64 = 0;
        for (off.hidden, on.hidden) |x, y| moved = @max(moved, @abs(@as(f64, x) - y));
        std.debug.print("hy4f sk dfly source hidden moved {e}; selections vs the float64 target: sk off {d}, sk {d} differ\n", .{ moved, off.sel_differ, on.sel_differ });
        try testing.expect(moved > 0);
    } else std.debug.print("hy4f sk dfly kernel not available here (MLX_ENABLE_TF32 on {}): SK on runs the sparse switches' route\n", .{gt.tf32Run()});
    const Arm = struct { act: ops.Dtype, sk: bool, name: []const u8 };
    for ([_]Arm{
        .{ .act = .float32, .sk = true, .name = "sparse switches + sparse_sk, f32 rows" },
        .{ .act = .float32, .sk = false, .name = "sparse switches, f32 rows" },
        .{ .act = .bfloat16, .sk = true, .name = "sparse switches + sparse_sk, bf16 rows" },
    }) |arm| {
        m.act = arm.act;
        m.sparse_sk = arm.sk;
        try draftedRounds(p, arm.name);
    }
}

// `kvb_mix` and `kvb_pf`, each alone, under the drafter on the host switches, the target's kv_b halves in fp16 (a
// pack's dtype; the fixture stores f32, so they are cast once after the load, for every arm): plain greedy decode gives
// the same tokens with the switch off and on; each switch's drafted runs' decisions equal the switch-off ones at 1..5
// drafts; drafted greedy rounds (verify rows 2..6; the prompt's 30 rows `kvb_pf`'s) commit plain greedy's tokens at
// every draft count on the drafter proof's geometry, and with TF32 on at Hy4's attention geometry (32 / 64 heads, the
// 512 latent: SK's kernel runs there) hold like for like (`draftedRounds`: a 1-row f32 matmul is MLX's gemv, 2..6 rows
// its TF32 NAX GEMM). Run as `gpu-test` runs it: TF32 off, then on.
test "hy4f gpu: kvbmix: drafted greedy rounds on the host switches with kvb_mix and with kvb_pf on fp16 kv_b commit plain greedy's tokens at every draft count" {
    if (gt.skip()) return error.SkipZigTest;
    const pf_reuse = @import("pf_reuse.zig");
    // MLX's TF32 as this process holds it (`gt.tf32Run`)
    const run_tf = gt.tf32Run();
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    var ta = std.heap.ArenaAllocator.init(gpa);
    defer ta.deinit();
    for ([_]bool{ false, true }) |hy4| {
        if (hy4 and !run_tf) continue;
        const json = if (hy4) try gt.swapJson(ta.allocator(), dref.proof_config_json, &gt.hy4_attention) else dref.proof_config_json;
        const p = try Proof.initJson(json, true, run_tf);
        defer p.deinit();
        try kvbDrafted(p, run_tf, if (hy4) "Hy4's attention geometry" else "the drafter proof's geometry", hy4);
    }
}

/// `hy4`: Hy4's attention geometry, its drafted rounds held at the run's numerics (`draftedRounds`); else drafted ==
/// plain greedy (`greedyRounds`).
fn kvbDrafted(p: *Proof, run_tf: bool, geo: []const u8, hy4: bool) !void {
    const kvb_mix = @import("kvb_mix.zig");
    const m = &p.ld().m;
    hostSwitches(p);
    defer {
        m.attn_sparse = false;
        m.sparse_sk = false;
        m.pf_host = false;
        m.hc_onepass = false;
        m.kvb_mix = false;
        m.kvb_pf = false;
    }
    var hg = ops.Graph.init(gpa, mlx.gpuStream());
    defer hg.deinit();
    try fp16Kvb(p, &hg);
    const n = 24;
    var off: [n]u32 = undefined;
    try plainRun(p, n, &off);
    // The switches' class, asserted: every drafted run's decisions (each round's tokens, verify argmaxes, drafts, accepted
    // count, next token and position; the drafter's own drafts and planted ones, at 1..5 drafts) the same with each switch
    // on as with both off.
    const trace_off = try draftedTrace(p);
    // The drafted rounds (`kvbRounds`: at Hy4's geometry `draftedRounds`, drafted == plain greedy with f32 rows and TF32
    // off and like for like otherwise; on the drafter proof's geometry drafted == plain greedy), asserted in every arm,
    // the switch-off one (the host switches alone on this fp16 kv_b) first; all three run before the test fails.
    var failed: [3]bool = @splat(false);
    var wb0: [96]u8 = undefined;
    kvbRounds(p, hy4, try std.fmt.bufPrint(&wb0, "host switches alone (TF32 {s}, {s})", .{ if (run_tf) "on" else "off", geo })) catch |e| {
        std.debug.print("hy4f gpu: kvb drafted FAIL (TF32 {s}, {s}): the host switches alone, kvb_mix and kvb_pf off: {s}\n", .{ if (run_tf) "on" else "off", geo, @errorName(e) });
        failed[0] = true;
        drainMeter(p);
    };
    defer for (failed, 0..) |f, i| if (f) std.debug.print("hy4f gpu: kvb drafted summary (TF32 {s}, {s}): arm {d} (0 both off, 1 kvb_mix, 2 kvb_pf) failed\n", .{ if (run_tf) "on" else "off", geo, i });
    for ([_]bool{ false, true }) |pf| {
        m.kvb_mix = !pf;
        m.kvb_pf = pf;
        const name = if (pf) "kvbpf" else "kvbmix";
        var on: [n]u32 = undefined;
        const g0 = kvb_mix.gemv_runs;
        const n0 = kvb_mix.nax_runs;
        const cat0 = kvb_mix.cat_runs;
        try plainRun(p, n, &on);
        try testing.expectEqualSlices(u32, &off, &on);
        const trace_on = try draftedTrace(p);
        var same: usize = 0;
        for (trace_off, trace_on) |x, y| same += @intFromBool(x == y);
        std.debug.print("hy4f gpu: {s} drafted (TF32 {s}, {s}): drafted runs' decisions at 1..5 drafts equal the switch-off ones at {d} of 5 draft counts\n", .{ name, if (run_tf) "on" else "off", geo, same });
        try testing.expectEqualSlices(u64, &trace_off, &trace_on);
        var wb: [96]u8 = undefined;
        kvbRounds(p, hy4, try std.fmt.bufPrint(&wb, "host switches + {s} (TF32 {s}, {s})", .{ name, if (run_tf) "on" else "off", geo })) catch |e| {
            std.debug.print("hy4f gpu: kvb drafted FAIL (TF32 {s}, {s}): {s}: {s}\n", .{ if (run_tf) "on" else "off", geo, name, @errorName(e) });
            failed[@as(usize, 1) + @intFromBool(pf)] = true;
            drainMeter(p);
        };
        const gr = kvb_mix.gemv_runs - g0;
        const nr = kvb_mix.nax_runs - n0;
        const cr = kvb_mix.cat_runs - cat0;
        std.debug.print("hy4f gpu: {s} drafted (TF32 {s}, {s}): plain greedy equal with the switch off and on; {d} one-row launches, {d} NAX launches, {d} one-launch queries\n", .{ name, if (run_tf) "on" else "off", geo, gr, nr, cr });
        if (pf) {
            try testing.expectEqual(@as(u64, 0), gr);
            if (run_tf) try testing.expect(cr > 0) else try testing.expect(nr == 0 and cr == 0);
        } else {
            try testing.expect(gr > 0 and cr == 0);
            if (run_tf) try testing.expect(nr > 0) else try testing.expectEqual(@as(u64, 0), nr);
        }
    }
    for (failed) |f| try testing.expect(!f);
}

/// One forward's logits, every row, as host f32 `[rows][V]` (`Proof.forward` with `.all_rows`).
fn forwardRows(p: *Proof, a: std.mem.Allocator, cache: *gt.Dense, tokens: []const u32, pos: u32) ![]f32 {
    const handles = [_]abi.Handle{cache};
    const positions = [_]u32{pos};
    const f: abi.Forward = .{
        .mode = if (tokens.len > 1) .prefill else .decode,
        .logits = .all_rows,
        .rows = @intCast(tokens.len),
        .tokens = .of(tokens),
        .positions = .of(&positions),
        .caches = .of(&handles),
        .cache_ops = &gt.DenseOps.table,
    };
    var out: abi.ForwardOut = .{};
    if (!plugin.table.forward(p.model, &f, &out).isOk()) return error.ForwardRefused;
    const logits: mlx.mlx_array = .{ .ctx = out.logits.ctx };
    defer _ = mlx.mlx_array_free(logits);
    return f32Host(a, logits);
}

/// A drafted run's decisions at each draft count 1..5, folded FNV-1a (no plain-greedy check): the drafter's own drafts
/// and planted ones (every other round one wrong), each round's committed tokens, verify argmaxes, drafts, accepted
/// count, next token and position.
fn draftedTrace(p: *Proof) ![5]u64 {
    const d = p.ld().dfly.?;
    defer d.cfg.drafts = config.dfly_drafts;
    const n = 24;
    var plain: [n]u32 = undefined;
    try plainRun(p, n, &plain);
    const prompt = reference.proof_tokens;
    var out: [5]u64 = undefined;
    for (1..6) |nd| {
        d.cfg.drafts = @intCast(nd);
        var h: u64 = 0xcbf29ce484222325;
        inline for (.{ .drafter, .planted }) |arm| {
            var cache: gt.Dense = .{};
            defer cache.deinit();
            var got: [n + config.dfly_block]u32 = undefined;
            got[0] = try p.forward(&cache, &prompt, 0);
            foldWord(&h, got[0]);
            var have: usize = 1;
            var pos: u32 = prompt.len;
            var rounds: usize = 0;
            while (have < n) : (rounds += 1) {
                const cap: u32 = @intCast(n - have - 1);
                var plant: [config.dfly_drafts]u32 = undefined;
                const pl: round_mod.Plant = if (arm == .drafter) .{} else blk: {
                    const k = @min(nd, n - have - 1);
                    for (0..k) |i| plant[i] = plain[have + i];
                    if (k > 0 and rounds % 2 == 0) plant[@min(1, k - 1)] = (plant[@min(1, k - 1)] + 1) % 256;
                    break :blk .{ .drafts = plant[0..k] };
                };
                const res = try p.round(&cache, got[have - 1], pos, cap, pl);
                const r = res.round;
                for (r.tokens[0..r.n]) |t| foldWord(&h, t);
                for (res.argmax[0..r.rows]) |t| foldWord(&h, t);
                for (res.drafts[0 .. r.rows - 1]) |t| foldWord(&h, t);
                foldWord(&h, r.accepted);
                foldWord(&h, r.next_token);
                foldWord(&h, @intCast(r.position));
                for (r.tokens[1..r.n], 1..) |t, i| got[have + i - 1] = t;
                have += r.n - 1;
                got[have] = r.next_token;
                have += 1;
                pos = @intCast(r.position);
            }
        }
        drainMeter(p);
        out[nd - 1] = h;
    }
    return out;
}

fn foldWord(hp: *u64, w: u32) void {
    for (0..4) |i| {
        hp.* ^= (w >> @intCast(8 * i)) & 0xff;
        hp.* *%= 0x100000001b3;
    }
}

/// The drafter's round meter read and cleared (a failed run leaves its rounds counted).
fn drainMeter(p: *Proof) void {
    var mb: [256]u8 = undefined;
    _ = round_mod.meterLine(p.ld().dfly.?, 0, &mb);
}

fn kvbRounds(p: *Proof, hy4: bool, what: []const u8) !void {
    if (hy4) return draftedRounds(p, what);
    return greedyRounds(p, what);
}

// The drafter on the host switches with a bf16 pack's rows (`Model.act` set as a bf16 pack's load sets it; the fixture
// is f32): drafted greedy rounds commit plain greedy decode's tokens (both under the same rows) at every draft count.
// `sparse_sk`'s kernel needs Hy4's attention geometry: off here, on in the sk proof below.
test "hy4f gpu: drafted greedy rounds on the host switches (cadence 1, attn_sparse, sparse_sk, pf_host, hc_onepass) with the projections' rows bf16 (a bf16 pack's) commit plain greedy's tokens at every draft count" {
    if (gt.skip()) return error.SkipZigTest;
    const pf_reuse = @import("pf_reuse.zig");
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    const p = try Proof.initFused(true);
    defer p.deinit();
    const m = &p.ld().m;
    hostSwitches(p);
    defer {
        m.pf_host = false;
        m.hc_onepass = false;
        m.attn_sparse = false;
        m.sparse_sk = false;
    }
    const act = m.act;
    defer m.act = act;
    m.act = .bfloat16;
    try greedyRounds(p, "host switches, bf16 rows");
}

// The host switches at Hy4's attention geometry (32 / 64 heads, the 512 latent), where `sparse_sk`'s kernel takes the
// prompt (TF32 as served: gpu-test-sk): drafted rounds hold at the run's numerics (`draftedRounds`: like for like at
// TF32 or bf16 rows) at every draft count with a bf16 pack's rows, `sparse_sk` on, and off as the sparse switches'
// route.
test "hy4f gpu: sk: drafted greedy rounds on the host switches at Hy4's attention geometry with bf16 rows (SK on and off) hold at the run's numerics (draftedRounds) at drafts 1..5" {
    if (gt.skip()) return error.SkipZigTest;
    const sparse_sk = @import("sparse_sk.zig");
    if (!sparse_sk.available()) return error.SkipZigTest;
    const pf_reuse = @import("pf_reuse.zig");
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    var ta = std.heap.ArenaAllocator.init(gpa);
    defer ta.deinit();
    const a = ta.allocator();
    const p = try Proof.initJson(try gt.swapJson(a, dref.proof_config_json, &gt.hy4_attention), true, true);
    defer p.deinit();
    const m = &p.ld().m;
    hostSwitches(p);
    defer {
        m.pf_host = false;
        m.hc_onepass = false;
    }
    const act = m.act;
    defer {
        m.attn_sparse = false;
        m.sparse_sk = false;
        m.act = act;
    }
    // every arm runs, each outcome printed, then each is held to plain greedy: bf16 rows (a bf16 pack's) with
    // `sparse_sk` on and off (the sparse switches' route at the same geometry)
    const Arm = struct { act: ops.Dtype, sk: bool, name: []const u8 };
    const arms = [_]Arm{
        .{ .act = .bfloat16, .sk = true, .name = "bf16 rows, SK on" },
        .{ .act = .bfloat16, .sk = false, .name = "bf16 rows, SK off" },
    };
    var failed: usize = 0;
    for (arms) |arm| {
        m.act = arm.act;
        m.sparse_sk = arm.sk;
        if (draftedRounds(p, arm.name)) |_| {
            std.debug.print("hy4f sk dfly {s}: drafted rounds hold at the run's numerics (draftedRounds) at drafts 1..5\n", .{arm.name});
        } else |e| {
            failed += 1;
            std.debug.print("hy4f sk dfly {s}: drafted rounds fail draftedRounds ({s})\n", .{ arm.name, @errorName(e) });
        }
    }
    try testing.expectEqual(@as(usize, 0), failed);
}

// Bar: `hc_onepass` (exact) on the sk switches with `pf_host`, the prompts' mixes on their kernel
// (`hc.mixes_min_rows = 1`, so the proof prompt takes the dispatch as a 512-row and longer prompt does): the drafted
// run's decisions (the digest) are the switch-off run's, and drafted greedy rounds commit plain greedy decode's tokens
// at every draft count (the verify windows keep `hc.pre`), the planted wrong accept as the red check. Engaged: the
// dispatch's launches ran.
test "hy4f gpu: hc onepass: the pf_host arm's drafted greedy rounds with hc_onepass as with it off, and plain greedy's tokens at every draft count" {
    if (gt.skip()) return error.SkipZigTest;
    const pf_reuse = @import("pf_reuse.zig");
    const hc = @import("hc.zig");
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    const keep_min = hc.mixes_min_rows;
    hc.mixes_min_rows = 1;
    defer hc.mixes_min_rows = keep_min;
    const p = try Proof.initFused(true);
    defer p.deinit();
    skSwitches(p);
    const m = &p.ld().m;
    m.pf_host = true;
    defer {
        m.attn_sparse = false;
        m.pf_host = false;
        m.hc_onepass = false;
    }
    var off = try roundsDigest(p);
    m.hc_onepass = true;
    const r0 = hc.onepass_runs;
    var on = try roundsDigest(p);
    const runs = hc.onepass_runs - r0;
    std.debug.print("hy4f digest hc onepass dfly: {s} (switch off {s}) onepass launches {d}\n", .{ on.line(), off.line(), runs });
    try testing.expectEqual(off.h, on.h);
    try testing.expect(runs > 0);
    try greedyRounds(p, "hc onepass");
}

// The kv_b switches under the drafter: the host switches with `kvb_pf`, `kvb_mix` and the drafter's sparse attention on
// together, the target's kv_b halves in fp16 as a pack's (as the kvbmix proof). Bar: drafted greedy rounds hold at the
// run's numerics (`draftedRounds`: drafted == plain greedy with f32 rows and TF32 off, like for like otherwise) at
// drafts 1..5, on the drafter proof's geometry and, with TF32 on, at Hy4's attention geometry. Engaged: `kvb_mix`'s
// one-row launches ran (and, with TF32 on, `kvb_pf`'s one-launch queries), and the drafter's sparse attention's planted
// fault (every query reads every block row) moves the drafter's logits. The one-pass mixes at their served threshold
// (no prompt here takes them, as in the drafted proofs above).
test "hy4f gpu: kvb dfly sparse: drafted greedy rounds with kvb_pf, kvb_mix and the drafter's sparse attention on together on the host switches hold at the run's numerics (draftedRounds) at drafts 1..5" {
    if (gt.skip()) return error.SkipZigTest;
    const kvb_mix = @import("kvb_mix.zig");
    const pf_reuse = @import("pf_reuse.zig");
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    const run_tf = gt.tf32Run();
    var ta = std.heap.ArenaAllocator.init(gpa);
    defer ta.deinit();
    const a = ta.allocator();
    for ([_]bool{ false, true }) |hy4| {
        if (hy4 and !run_tf) continue;
        const geo = if (hy4) "Hy4's attention geometry" else "the drafter proof's geometry";
        const json = if (hy4) try gt.swapJson(a, dref.proof_config_json, &gt.hy4_attention) else dref.proof_config_json;
        const p = try Proof.initJson(json, true, run_tf);
        defer p.deinit();
        const m = &p.ld().m;
        const d = p.ld().dfly.?;
        hostSwitches(p);
        defer {
            m.attn_sparse = false;
            m.sparse_sk = false;
            m.pf_host = false;
            m.hc_onepass = false;
            m.kvb_mix = false;
            m.kvb_pf = false;
            d.cfg.sparse = false;
            d.fault = .none;
        }
        var hg = ops.Graph.init(gpa, mlx.gpuStream());
        defer hg.deinit();
        try fp16Kvb(p, &hg);
        kvbSwitches(p);
        const g0 = kvb_mix.gemv_runs;
        const cat0 = kvb_mix.cat_runs;
        var wb: [96]u8 = undefined;
        try draftedRounds(p, try std.fmt.bufPrint(&wb, "kv_b switches (TF32 {s}, {s})", .{ if (run_tf) "on" else "off", geo }));
        const gr = kvb_mix.gemv_runs - g0;
        const cr = kvb_mix.cat_runs - cat0;
        const got = try promptDraft(p, a);
        d.fault = .sparse_no_causal;
        const red = try promptDraft(p, a);
        d.fault = .none;
        var moved: f64 = 0;
        for (got.logits, red.logits) |x, y| moved = @max(moved, @abs(@as(f64, x) - y));
        std.debug.print("hy4f kvb dfly sparse: TF32 {s}, {s}: drafted rounds hold; kvb_mix one-row launches {d}, kvb_pf one-launch queries {d}; dfly sparse red (no causal) moves the drafter's logits {e}\n", .{ if (run_tf) "on" else "off", geo, gr, cr, moved });
        try testing.expect(gr > 0);
        if (run_tf) try testing.expect(cr > 0);
        try testing.expect(moved > 0);
    }
}

/// The kv_b switches' three on the host switches: `kvb_mix`, `kvb_pf` and the drafter's sparse attention (the caller
/// casts kv_b to fp16 first: `fp16Kvb`).
fn kvbSwitches(p: *Proof) void {
    p.ld().m.kvb_mix = true;
    p.ld().m.kvb_pf = true;
    p.ld().dfly.?.cfg.sparse = true;
}

/// The drafter's projections (`lin`'s weights) cast to bf16 in its store, a bf16 pack's dtype (the fixture's are f32),
/// evaluated.
fn bf16Drafter(d: *dfly.Dfly) !void {
    return castDrafter(d, .bfloat16, false);
}

/// The drafter's projections (`lin`'s weights: the separate ones and, where the lean load joined them, the joins) cast
/// to `dt` in its store, evaluated; with `kvb` also kv_b's per-head halves (`wk`, `wv_t`): a bf16 pack's dtypes, or the
/// turboderp repack's (fp16 projections and kv_b). The fixture's are f32.
pub fn castDrafter(d: *dfly.Dfly, dt: ops.Dtype, kvb: bool) !void {
    const g = &d.store;
    var ws: [12 * config.max_dfly_layers + 5]*ops.Array = undefined;
    var n: usize = 0;
    for (d.layers[0..d.cfg.layers]) |*ly| {
        for ([_]*ops.Array{ &ly.q_a, &ly.q_b, &ly.kv_a, &ly.gate, &ly.o, &ly.mlp_gate, &ly.mlp_up, &ly.mlp_down, &ly.qkg, &ly.mlp_gu }) |x| if (x.ctx != null) {
            ws[n] = x;
            n += 1;
        };
        if (kvb) for ([_]*ops.Array{ &ly.wk, &ly.wv_t }) |x| {
            ws[n] = x;
            n += 1;
        };
    }
    for ([_]*ops.Array{ &d.eh, &d.hc_gate, &d.hc_up, &d.hc_down, &d.hc_gu }) |x| if (x.ctx != null) {
        ws[n] = x;
        n += 1;
    };
    var vals: [ws.len]ops.Array = undefined;
    for (ws[0..n], vals[0..n]) |x, *o| {
        x.* = try g.contiguous(try g.astype(x.*, dt));
        o.* = x.*;
    }
    try ops.evalMany(vals[0..n]);
}

/// One draft of `dfly_drafts` from bonus token `t1` at `p0` (the slot's tail there): its tokens and its logits
/// `[drafts x vocab]` on the host (in `a`).
fn draftAt(p: *Proof, a: std.mem.Allocator, cache: *gt.Dense, t1: u32, p0: u32) !struct { tokens: [config.dfly_drafts]u32, logits: []f32 } {
    var g = ops.Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    const dr = try dfly.draft(p.ld().dfly.?, &p.ld().m, &g, &gt.DenseOps.table, cache, tailOf(p), t1, p0, config.dfly_drafts);
    try ops.evalMany(&.{ dr.tokens, dr.logits });
    var toks: [config.dfly_drafts]u32 = undefined;
    @memcpy(&toks, (mlx.mlx_array_data_uint32(dr.tokens) orelse return error.NoData)[0..config.dfly_drafts]);
    return .{ .tokens = toks, .logits = try f32Host(a, dr.logits) };
}

// `Config.dfly_gemv` (src/small_gemv.zig) under the drafter on the host switches with the kv_b switches' three
// (`kvbSwitches`). Bar: with the fixture's f32 weights the switch takes no call (no launch, the logits bit for bit the
// switch off's). With the projections cast to bf16 (a bf16 pack's drafter) every drafter linear runs on the kernel (1
// fusion + 8 a layer + 3 a draft step launches a draft); along plain greedy decode's first 8 positions, the drafts on
// and off agree token for token up to any step where they part, and a parting step's off-logit margin between the two
// tokens is within twice that step's largest logit gap (the kernel's reordered sum can only flip a near tie); drafted
// greedy rounds then commit plain greedy decode's tokens at every draft count with the switch on and off.
test "hy4f gpu: dfly gemv: on the host and kv_b switches, f32 weights stay on MLX bit for bit; a bf16 drafter runs every linear on the kernel, its drafts agree with MLX's up to near ties, and drafted greedy rounds commit plain greedy's tokens on and off" {
    if (gt.skip()) return error.SkipZigTest;
    const dg = @import("small_gemv.zig");
    const pf_reuse = @import("pf_reuse.zig");
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    const p = try Proof.initFused(true);
    defer p.deinit();
    const m = &p.ld().m;
    defer m.attn_sparse = false;
    defer m.cfg.dfly_gemv = false;
    const d = p.ld().dfly.?;
    hostSwitches(p);
    kvbSwitches(p);
    defer {
        m.sparse_sk = false;
        m.pf_host = false;
        m.hc_onepass = false;
        m.kvb_pf = false;
        m.kvb_mix = false;
        d.cfg.sparse = false;
    }
    var ta = std.heap.ArenaAllocator.init(gpa);
    defer ta.deinit();
    const a = ta.allocator();
    const prompt = reference.proof_tokens;
    const per_draft: u64 = 1 + 8 * @as(u64, d.cfg.layers) + 3 * config.dfly_drafts;
    {
        var cache: gt.Dense = .{};
        defer cache.deinit();
        const t1 = try p.forward(&cache, &prompt, 0);
        m.cfg.dfly_gemv = false;
        const off = try draftAt(p, a, &cache, t1, prompt.len);
        m.cfg.dfly_gemv = true;
        const before = dg.launches.load(.monotonic);
        const on = try draftAt(p, a, &cache, t1, prompt.len);
        try testing.expectEqual(before, dg.launches.load(.monotonic));
        try testing.expectEqualSlices(u32, &off.tokens, &on.tokens);
        for (off.logits, on.logits) |x, y| try testing.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)));
    }
    try bf16Drafter(d);
    var cache: gt.Dense = .{};
    defer cache.deinit();
    var t = try p.forward(&cache, &prompt, 0);
    var pos: u32 = prompt.len;
    const v = p.c.vocab_size;
    var steps: usize = 0;
    var agree: usize = 0;
    var parted: usize = 0;
    var differ: usize = 0;
    var words: usize = 0;
    var gap: f64 = 0;
    for (0..8) |_| {
        m.cfg.dfly_gemv = false;
        const before = dg.launches.load(.monotonic);
        const off = try draftAt(p, a, &cache, t, pos);
        try testing.expectEqual(before, dg.launches.load(.monotonic));
        m.cfg.dfly_gemv = true;
        const on = try draftAt(p, a, &cache, t, pos);
        try testing.expectEqual(before + per_draft, dg.launches.load(.monotonic));
        for (0..config.dfly_drafts) |s| {
            const lo = off.logits[s * v ..][0..v];
            const ln = on.logits[s * v ..][0..v];
            var sg: f64 = 0;
            for (lo, ln) |x, y| {
                differ += @intFromBool(@as(u32, @bitCast(x)) != @as(u32, @bitCast(y)));
                sg = @max(sg, @abs(@as(f64, x) - y));
            }
            words += v;
            gap = @max(gap, sg);
            steps += 1;
            if (on.tokens[s] == off.tokens[s]) {
                agree += 1;
                continue;
            }
            // a parting step: a near tie in the off logits; the later steps feed on different tokens
            const margin = @as(f64, lo[off.tokens[s]]) - lo[on.tokens[s]];
            std.debug.print("hy4f dfly gemv draft at {d} step {d}: {d} (on) vs {d} (off), off margin {e}, step gap {e}\n", .{ pos, s, on.tokens[s], off.tokens[s], margin, sg });
            try testing.expect(margin <= 2 * sg);
            parted += 1;
            break;
        }
        t = try p.forward(&cache, &.{t}, pos);
        pos += 1;
    }
    std.debug.print("hy4f dfly gemv bf16 drafter: {d} launches a draft; drafted tokens agree {d}/{d} steps, {d} drafts parted at a near tie; logits differ {d}/{d} words, max |on - off| {e}\n", .{ per_draft, agree, steps, parted, differ, words, gap });
    m.cfg.dfly_gemv = true;
    try greedyRounds(p, "host and kv_b switches, bf16 drafter, dfly_gemv on");
    m.cfg.dfly_gemv = false;
    try greedyRounds(p, "host and kv_b switches, bf16 drafter, dfly_gemv off");
}
// `Config.dfly_gemv` with the drafter at the turboderp repack's dtypes (`castDrafter` fp16: its projections and kv_b
// halves; `Dfly.kvb16` on, which takes the fp16 halves where MLX runs its NAX GEMM, TF32 on) on the host and kv_b
// switches. Bar: every drafter linear runs on the kernel in fp16 (1 fusion + 8 a layer + 3 a draft step launches a
// draft); drafted greedy rounds commit plain greedy decode's tokens (the
// speculation-off run) at every draft count with the switch on and off.
test "hy4f gpu: dfly gemv f16: on the host and kv_b switches, an fp16 drafter runs every linear on the kernel in fp16, and drafted greedy rounds commit plain greedy's tokens with dfly_gemv on and off" {
    if (gt.skip()) return error.SkipZigTest;
    const dg = @import("small_gemv.zig");
    const pf_reuse = @import("pf_reuse.zig");
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    const p = try Proof.initFused(true);
    defer p.deinit();
    const m = &p.ld().m;
    defer m.attn_sparse = false;
    defer m.cfg.dfly_gemv = false;
    const d = p.ld().dfly.?;
    hostSwitches(p);
    kvbSwitches(p);
    d.cfg.kvb16 = true;
    defer {
        m.sparse_sk = false;
        m.pf_host = false;
        m.hc_onepass = false;
        m.kvb_pf = false;
        m.kvb_mix = false;
        d.cfg.sparse = false;
        d.cfg.kvb16 = false;
    }
    try castDrafter(d, .float16, true);
    var ta = std.heap.ArenaAllocator.init(gpa);
    defer ta.deinit();
    const a = ta.allocator();
    const prompt = reference.proof_tokens;
    const per_draft: u64 = 1 + 8 * @as(u64, d.cfg.layers) + 3 * config.dfly_drafts;
    var cache: gt.Dense = .{};
    defer cache.deinit();
    const t1 = try p.forward(&cache, &prompt, 0);
    m.cfg.dfly_gemv = true;
    const before = dg.launches.load(.monotonic);
    const on = try draftAt(p, a, &cache, t1, prompt.len);
    const launched = dg.launches.load(.monotonic) - before;
    m.cfg.dfly_gemv = false;
    const off = try draftAt(p, a, &cache, t1, prompt.len);
    std.debug.print("hy4f dfly gemv f16 drafter: {d} launches a draft (want {d}); drafts on {any}, off {any}\n", .{ launched, per_draft, on.tokens, off.tokens });
    try testing.expectEqual(per_draft, launched);
    m.cfg.dfly_gemv = true;
    try greedyRounds(p, "host and kv_b switches, fp16 drafter, dfly_gemv on");
    m.cfg.dfly_gemv = false;
    try greedyRounds(p, "host and kv_b switches, fp16 drafter, dfly_gemv off");
}
// `verify_attn` alone, with `verify_idx`, and with both and `verify_gemm` (`vattn.zig`) on the host and kv_b switches
// (the fixture has no EXL3 linears, so the fused gate and the quant's options do not apply), at the drafter proof's
// geometry and, in the TF32 run, at Hy4's attention geometry. Bar, per arm: every row's logits of a forward at widths
// 1..6 after the prompt (a decode and each verify width) equal the switches off's word for word; the drafted run's
// decisions at drafts 1..5 (`draftedTrace`) equal the switches off's; the drafted-rounds proof at the run's numerics
// holds with them on (`draftedRounds`: drafted == plain greedy with f32 rows and TF32 off). Engaged: the window's and
// the gathered rows' launches ran, the query's with `verify_idx` only, the gathered GEMMs with `verify_gemm` where MLX
// runs its NAX GEMM (TF32 on). Red checks: the core kernel's next-head sink, the query kernel's NeoX pairs and the
// GEMMs' wrong gathered row move the logits where their switch runs; elsewhere their faults must change nothing.
test "hy4f gpu: vattn: verify_attn alone, with verify_idx and with verify_gemm on the host and kv_b switches: decode and verify logits at widths 1..6 equal the switches off's word for word, the drafted run's decisions too, drafted rounds hold; red: a wrong sink, NeoX pairs move the logits" {
    if (gt.skip()) return error.SkipZigTest;
    const vattn = @import("vattn.zig");
    const pf_reuse = @import("pf_reuse.zig");
    const pf_test = @import("pf_test.zig");
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    const run_tf = gt.tf32Run();
    var ta = std.heap.ArenaAllocator.init(gpa);
    defer ta.deinit();
    const a = ta.allocator();
    for ([_]bool{ false, true }) |hy4| {
        if (hy4 and !run_tf) continue;
        const geo = if (hy4) "Hy4's attention geometry" else "the drafter proof's geometry";
        const json = if (hy4) try gt.swapJson(a, dref.proof_config_json, &gt.hy4_attention) else dref.proof_config_json;
        const p = try Proof.initJson(json, true, run_tf);
        defer p.deinit();
        const m = &p.ld().m;
        const d = p.ld().dfly.?;
        hostSwitches(p);
        defer {
            m.attn_sparse = false;
            m.sparse_sk = false;
            m.pf_host = false;
            m.hc_onepass = false;
            m.kvb_mix = false;
            m.kvb_pf = false;
            m.verify_attn = false;
            m.vattn_fault = .none;
            m.verify_idx = false;
            m.vidx_fault = .none;
            m.verify_gemm = false;
            m.vgemm_fault = .none;
            d.cfg.sparse = false;
        }
        var hg = ops.Graph.init(gpa, mlx.gpuStream());
        defer hg.deinit();
        try fp16Kvb(p, &hg);
        kvbSwitches(p);
        // every row's logits of a forward of `w` rows (the proof's tokens after the prompt) on the prompt's cache
        const Widths = struct {
            fn logits(pp: *Proof, al: std.mem.Allocator) ![6][]f32 {
                var out: [6][]f32 = undefined;
                const prompt = reference.proof_tokens;
                for (1..7) |w| {
                    var cache: gt.Dense = .{};
                    defer cache.deinit();
                    _ = try pp.forward(&cache, &prompt, 0);
                    out[w - 1] = try forwardRows(pp, al, &cache, prompt[1 .. 1 + w], prompt.len);
                }
                return out;
            }
        };
        m.verify_attn = false;
        m.verify_idx = false;
        const off = try Widths.logits(p, a);
        const t_off = try draftedTrace(p);
        var ok = true;
        // verify_attn alone, with verify_idx, with verify_idx and verify_gemm
        const Arm = struct { idx: bool, gemm: bool };
        for ([_]Arm{ .{ .idx = false, .gemm = false }, .{ .idx = true, .gemm = false }, .{ .idx = true, .gemm = true } }) |arm| {
            const vidx = arm.idx;
            m.verify_attn = true;
            m.verify_idx = vidx;
            m.verify_gemm = arm.gemm;
            const gserves = arm.gemm and vattn.gemmServes(2);
            const w0 = vattn.window_runs;
            const s0 = vattn.sel_runs;
            const q0 = vattn.qprep_runs;
            const g0 = vattn.gemm_runs;
            const on = try Widths.logits(p, a);
            const t_on = try draftedTrace(p);
            const wr = vattn.window_runs - w0;
            const sr = vattn.sel_runs - s0;
            const qr = vattn.qprep_runs - q0;
            const gr = vattn.gemm_runs - g0;
            var differ: usize = 0;
            var total: usize = 0;
            for (off, on) |x, y| {
                differ += try pf_test.bitDiff(x, y);
                total += x.len;
            }
            m.vattn_fault = .next_sink;
            const red = try Widths.logits(p, a);
            m.vattn_fault = .none;
            m.vidx_fault = .neox;
            const red_q = try Widths.logits(p, a);
            m.vidx_fault = .none;
            m.vgemm_fault = .row_shift;
            const red_g = try Widths.logits(p, a);
            m.vgemm_fault = .none;
            const lvl: u8 = @intFromBool(vidx);
            var red_differ: usize = 0;
            var red_q_differ: usize = 0;
            var red_g_differ: usize = 0;
            for (on, red, red_q, red_g) |x, y, z, u| {
                red_differ += try pf_test.bitDiff(x, y);
                red_q_differ += try pf_test.bitDiff(x, z);
                red_g_differ += try pf_test.bitDiff(x, u);
            }
            const same_trace = std.mem.eql(u64, &t_off, &t_on);
            std.debug.print("hy4f vattn model (TF32 {s}, {s}, verify_idx={d}, verify_gemm={d}): widths 1..6 logits differ {d}/{d}; drafted trace equal at drafts 1..5: {}; launches window {d}, gathered {d}, qprep {d}, gemm {d}; red next-head sink differ {d}, NeoX pairs differ {d}, wrong gathered row differ {d}\n", .{ if (run_tf) "on" else "off", geo, lvl, @intFromBool(arm.gemm), differ, total, same_trace, wr, sr, qr, gr, red_differ, red_q_differ, red_g_differ });
            ok = ok and differ == 0 and same_trace and wr > 0 and sr > 0 and red_differ > 0 and (if (vidx) qr > 0 and red_q_differ > 0 else qr == 0 and red_q_differ == 0);
            ok = ok and (if (gserves) gr > 0 and red_g_differ > 0 else gr == 0 and red_g_differ == 0);
            var wb: [160]u8 = undefined;
            try draftedRounds(p, try std.fmt.bufPrint(&wb, "verify_attn + verify_idx={d} + verify_gemm={d} on the kv_b switches (TF32 {s}, {s})", .{ lvl, @intFromBool(arm.gemm), if (run_tf) "on" else "off", geo }));
        }
        try testing.expect(ok);
    }
}

// Bar: on a host that does not settle the caches after a round (no `Forward.settles_round`), every round drafts nothing,
// planted drafts and the drafter's own alike: one verify row, `t1` committed, and the rounds still commit plain
// greedy's tokens with nothing truncated. The same planted run on a settling host drafts (the red check).
test "hy4f gpu: a host that does not settle the caches gets rounds with no drafts that commit plain greedy's tokens" {
    if (gt.skip()) return error.SkipZigTest;
    const p = try Proof.init();
    defer p.deinit();
    const n = 12;
    var plain: [n]u32 = undefined;
    try plainRun(p, n, &plain);
    const prompt = reference.proof_tokens;
    for ([_]bool{ false, true }) |settles| inline for (.{ .planted, .drafter }) |arm| {
        var cache: gt.Dense = .{};
        defer cache.deinit();
        var got: [n + config.dfly_block]u32 = undefined;
        got[0] = try p.forward(&cache, &prompt, 0);
        var have: usize = 1;
        var pos: u32 = prompt.len;
        var verified: usize = 0;
        while (have < n) {
            const k: usize = @min(config.dfly_drafts, n - have - 1);
            const pl: round_mod.Plant = if (arm == .drafter) .{} else .{ .drafts = plain[have..][0..k] };
            const res = try p.roundOn(&cache, got[have - 1], pos, @intCast(n - have - 1), pl, .{ .settles = settles });
            const r = res.round;
            if (!settles) try testing.expectEqual(@as(u32, 1), r.rows);
            verified += r.rows - 1;
            for (r.tokens[1..r.n], 1..) |t, i| got[have + i - 1] = t;
            have += r.n - 1;
            got[have] = r.next_token;
            have += 1;
            pos = @intCast(r.position);
        }
        try testing.expectEqualSlices(u32, &plain, got[0..n]);
        if (settles and arm == .planted) try testing.expect(verified > 0);
        if (!settles) try testing.expectEqual(@as(usize, 0), verified);
    };
}

// Bar: a round never verifies a stop id's draft or any draft after it (`Forward.stop_ids`): planted drafts of plain
// greedy's stream with its second draft made a stop verify only the first; the round commits plain greedy's tokens up
// to there. With no stop ids the same round verifies every planted draft.
test "hy4f gpu: a round verifies no draft from a stop id on" {
    if (gt.skip()) return error.SkipZigTest;
    const p = try Proof.init();
    defer p.deinit();
    const n = 8;
    var plain: [n]u32 = undefined;
    try plainRun(p, n, &plain);
    const prompt = reference.proof_tokens;
    const drafts = plain[1..][0..4];
    for ([_]bool{ false, true }) |stop| {
        var cache: gt.Dense = .{};
        defer cache.deinit();
        try testing.expectEqual(plain[0], try p.forward(&cache, &prompt, 0));
        const stops = [_]u32{drafts[1]};
        const res = try p.roundOn(&cache, plain[0], prompt.len, 7, .{ .drafts = drafts }, .{ .settles = true, .stops = if (stop) &stops else &.{} });
        const r = res.round;
        // the first draft equal to the stop (the second, unless the stream repeats it earlier) and none after it
        const before: u32 = @intCast(std.mem.indexOfScalar(u32, drafts, drafts[1]).?);
        const kept_drafts: u32 = @min(config.dfly_drafts, drafts.len);
        const want_rows: u32 = if (stop) before + 1 else kept_drafts + 1;
        try testing.expectEqual(want_rows, r.rows);
        for (r.tokens[0..r.n], 0..) |t, i| try testing.expectEqual(plain[i], t);
        try testing.expectEqual(r.position, @as(u64, prompt.len) + r.n);
    }
}

// Bar: a load with the drafter hands the engine a drafter that declares every round (`NativeDrafter.every_round`), so
// the engine runs no plain ticks or probes beside its rounds (a width-1 tick sums its rows in another order than the
// round's verify), and the engine's size gate reaches the field.
test "hy4f gpu: the loaded drafter declares every round" {
    if (gt.skip()) return error.SkipZigTest;
    const p = try Proof.init();
    defer p.deinit();
    const nd = plugin.table.spec.?.native_drafter orelse return error.TestExpectedDrafter;
    try testing.expect(nd.size >= @offsetOf(abi.NativeDrafter, "every_round") + @sizeOf(bool));
    try testing.expect(nd.every_round);
}

test "hy4f gpu: DFly2.1 adaptive verification keeps the target greedy stream through caps and slot reuse" {
    if (gt.skip()) return error.SkipZigTest;
    const p = try Proof.initDfly21();
    defer p.deinit();
    const d = p.ld().dfly.?;
    d.cfg.adaptive = true;
    p.ld().m.cfg.dfly_batch_head = true;
    var plain: [25]u32 = undefined;
    try plainRun(p, plain.len, &plain);
    const prompt = reference.proof_tokens;
    var cache: gt.Dense = .{};
    defer cache.deinit();
    var anchor = try p.forward(&cache, &prompt, 0);
    var committed: usize = 0;
    var rounds: usize = 0;
    while (committed < plain.len - 1) {
        const budget = [_]u32{ 0, 1, 2, 3 };
        const cap = @min(budget[rounds % 4], plain.len - 2 - committed);
        const res = try p.round(&cache, anchor, @intCast(prompt.len + committed), @intCast(cap), .{});
        try testing.expect(res.round.rows >= 1 and res.round.rows <= @as(u32, 1) + @min(cap, 3));
        const next = committed + res.round.n;
        try testing.expectEqualSlices(u32, plain[committed..next], res.round.tokens[0..res.round.n]);
        try testing.expectEqual(plain[next], res.round.next_token);
        try testing.expectEqual(prompt.len + next, tailOf(p).at);
        anchor = res.round.next_token;
        committed = next;
        rounds += 1;
    }
    const hits = tailOf(p).policy.widths;
    try testing.expectEqual(rounds, hits[0] + hits[1] + hits[2] + hits[3]);
    try testing.expect(hits[0] > 0 and hits[1] > 0);
    var meter: [256]u8 = undefined;
    _ = round_mod.meterLine(d, 0, &meter);
    try testing.expectEqual(config.Adaptive{}, tailOf(p).policy);
    tailOf(p).policy.observe(1, 0);
    var fresh: gt.Dense = .{};
    defer fresh.deinit();
    _ = try p.forward(&fresh, &prompt, 0);
    try testing.expectEqual(config.Adaptive{}, tailOf(p).policy);
}

test "hy4f gpu: DFly2.1 wide verifier respects greedy caps and committed tokens" {
    if (gt.skip()) return error.SkipZigTest;
    const p = try Proof.initDfly21();
    defer p.deinit();
    const d = p.ld().dfly.?;
    d.cfg.adaptive = true;
    p.ld().m.cfg.dfly_batch_head = true;
    var plain: [25]u32 = undefined;
    try plainRun(p, plain.len, &plain);
    const prompt = reference.proof_tokens;
    var cache: gt.Dense = .{};
    defer cache.deinit();
    var anchor = try p.forward(&cache, &prompt, 0);
    var committed: usize = 0;
    var rounds: usize = 0;
    while (committed < plain.len - 1) {
        tailOf(p).policy.first = 1;
        tailOf(p).policy.streak = 2;
        const cap = @min((rounds + 7) % 8, plain.len - 2 - committed);
        const res = try p.round(&cache, anchor, @intCast(prompt.len + committed), @intCast(cap), .{});
        try testing.expect(res.round.rows >= 1 and res.round.rows <= 1 + cap);
        const next = committed + res.round.n;
        try testing.expectEqualSlices(u32, plain[committed..next], res.round.tokens[0..res.round.n]);
        try testing.expectEqual(plain[next], res.round.next_token);
        try testing.expectEqual(prompt.len + next, tailOf(p).at);
        anchor = res.round.next_token;
        committed = next;
        rounds += 1;
    }
    var count: u64 = 0;
    for (tailOf(p).policy.widths) |hits| count += hits;
    try testing.expectEqual(rounds, count);
    var meter: [256]u8 = undefined;
    _ = round_mod.meterLine(d, 0, &meter);
    try testing.expectEqual(config.Adaptive{}, tailOf(p).policy);
}

//! The default-off switches (`config.Switches`) proved on the Metal device against their 0, bit for bit: every logit
//! of a schedule (a whole prompt, three decode steps, the prompt again in two chunks), on a six-layer proof pack in
//! Hy4's layer order (`six_json`), with one attention piece and with many, the switch's 0 itself run twice (MLX's
//! determinism), each run also within the float64 reference's bar. Red checks: a 1-ulp change of one weight (the
//! final norm's first) must move the logits, so a bitwise match is not a comparator that sees nothing; each switch's
//! counters show it engaged.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const config = @import("../config.zig");
const model = @import("model.zig");
const reference = @import("reference.zig");
const gt = @import("gpu_tests.zig");
const pf_reuse = @import("pf_reuse.zig");
const hc = @import("hc.zig");

const testing = std.testing;
const gpa = std.heap.c_allocator;

/// The proof geometry (`reference.proof_config_json`) over six layers in the pack's order of its layers 0 to 5: an
/// indexed layer with the dense MLP, an indexed MoE layer, three sliding MoE layers, an indexed MoE layer.
pub const six_json =
    \\{"architectures":["HYV4FlashForConditionalGeneration"],"model_type":"hy_v4_flash","text_config":{
    \\"vocab_size":260,"hidden_size":32,"num_hidden_layers":6,"rms_norm_eps":1e-05,"eos_token_id":256,
    \\"bos_token_id":257,"pad_token_id":258,"max_position_embeddings":4096,
    \\"layer_types":["deepseek_sparse_attention","deepseek_sparse_attention","sliding_attention","sliding_attention","sliding_attention","deepseek_sparse_attention"],
    \\"swa_pattern":[0,0,1,1,1,0],"mlp_layer_types":["dense","sparse","sparse","sparse","sparse","sparse"],
    \\"num_attention_heads":2,"swa_num_attention_heads":3,"q_lora_rank":16,"kv_lora_rank":16,"qk_nope_head_dim":8,
    \\"qk_rope_head_dim":4,"v_head_dim":8,"swa_qk_nope_head_dim":8,"swa_qk_rope_head_dim":4,"swa_v_head_dim":8,
    \\"sliding_window":6,"rope_parameters":{"sliding_attention":{"rope_theta":100,"rope_type":"default"},
    \\"deepseek_sparse_attention":{"rope_theta":10000,"rope_type":"default"}},
    \\"compressed_indexer_num_attention_heads":2,"compressed_indexer_head_dim":8,"compressed_indexer_compress_ratio":4,
    \\"compressed_indexer_group_topk":3,"compressed_indexer_candidate_topk":12,"compressed_indexer_key_pooling":"gated",
    \\"use_compressed_indexer":true,"compressed_indexer_skip_fine_select":true,"gated_mla":true,"learnable_sink":true,
    \\"sandwich_norm":true,"gating_type":"elementwise","hidden_act":"silu","hc_mult":4,"hc_eps":1e-06,
    \\"hc_magnitude":2.0,"intermediate_size":24,"moe_intermediate_size":8,"routed_expert_hidden_size":12,
    \\"n_routed_experts":6,"num_experts_per_tok":2,"n_shared_experts":1,"n_group":1,"topk_group":1,
    \\"routed_scaling_factor":2.5,"swiglu_limit":0.3,"moe_router_use_sigmoid":true,"moe_router_enable_expert_bias":true,
    \\"norm_topk_prob":true,"engram_layer_ids":[]}}
;
pub const six_layers = 6;

/// The prompt forwards of `schedule` (all of more than one row) and their layers.
const schedule_prompts = 3;

/// The decode steps' tokens after the whole prompt.
const decode_tokens = [_]u32{ 72, 101, 108 };

/// Every logit of the schedule, row after row: the 30-token prompt whole on a fresh cache and three decode steps after
/// it, then the prompt on a fresh cache in chunks of 9 and 21 rows. The first 30 rows are the whole prompt's.
pub fn schedule(p: *gt.Proof) ![]f32 {
    var out: std.ArrayList(f32) = .empty;
    errdefer out.deinit(gpa);
    const toks = &reference.proof_tokens;
    {
        var cache: gt.Dense = .{};
        defer cache.deinit();
        try out.appendSlice(gpa, try p.forward(&cache, toks, 0));
        for (decode_tokens, 0..) |t, i| try out.appendSlice(gpa, try p.forward(&cache, &.{t}, @intCast(toks.len + i)));
    }
    {
        var cache: gt.Dense = .{};
        defer cache.deinit();
        try out.appendSlice(gpa, try p.forward(&cache, toks[0..9], 0));
        try out.appendSlice(gpa, try p.forward(&cache, toks[9..], 9));
    }
    return out.toOwnedSlice(gpa);
}

/// The values of `x` and `y` whose f32 bits differ.
pub fn bitDiff(x: []const f32, y: []const f32) !usize {
    if (x.len != y.len) return error.LengthMismatch;
    var n: usize = 0;
    for (x, y) |a, b| n += @intFromBool(@as(u32, @bitCast(a)) != @as(u32, @bitCast(b)));
    return n;
}

/// The whole prompt's rows of a schedule's logits within the float64 reference's bar.
pub fn expectReference(p: *const gt.Proof, logits: []const f32, what: []const u8) !void {
    const v = p.want[0].len;
    const g = p.gap(logits[0 .. reference.proof_tokens.len * v], 0);
    std.debug.print("hy4f gpu: {s}: max |logit - float64 reference| {e} (bar {e})\n", .{ what, g, gt.tol });
    try testing.expect(g <= gt.tol);
}

/// The red check every bitwise proof here leans on: one weight one ulp up (the final norm's first, switches off)
/// moves the logits, so a bitwise match is not a comparator blind to a last-bit change.
pub fn expectUlpMoves(p: *gt.Proof, base: []const f32) !void {
    const m = &gt.loaded(p).m;
    const sw = m.cfg.sw;
    const orig = m.norm;
    m.cfg.sw = .{};
    defer {
        m.norm = orig;
        m.cfg.sw = sw;
    }
    const n = mlx.mlx_array_size(orig);
    var g = ops.Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    const c = try g.contiguous(orig);
    try ops.eval(c);
    const v = try gpa.dupe(f32, (mlx.mlx_array_data_float32(c) orelse return error.NoData)[0..n]);
    defer gpa.free(v);
    v[0] = std.math.nextAfter(f32, v[0], std.math.inf(f32));
    const bumped = mlx.mlx_array_new_data(v.ptr, &[_]c_int{@intCast(n)}, 1, .float32);
    defer _ = mlx.mlx_array_free(bumped);
    m.norm = bumped;
    const moved = try schedule(p);
    defer gpa.free(moved);
    const d = try bitDiff(base, moved);
    std.debug.print("hy4f gpu: red check: the final norm's first weight one ulp up moves {d} of {d} logits\n", .{ d, base.len });
    try testing.expect(d > 0);
}

test "hy4f gpu: pf cadence: cadence 1 (`Switches.cadence`) gives cadence 0's logits bit for bit, whole prompt, chunks and decode, one attention piece and many" {
    if (gt.skip()) return error.SkipZigTest;
    const p = try gt.Proof.initWith(six_json);
    defer p.deinit();
    const m = &gt.loaded(p).m;
    try testing.expectEqual(@as(u8, 0), m.cfg.sw.cadence);
    const piece_budgets = [_]u64{ m.attn_piece_bytes, 3 * 31 * 4 * 4 };
    for (piece_budgets, 0..) |budget, bi| {
        m.attn_piece_bytes = budget;
        m.cfg.sw.cadence = 0;
        model.pf_evals = .{};
        const base = try schedule(p);
        defer gpa.free(base);
        try testing.expectEqual(@as(u64, schedule_prompts * six_layers), model.pf_evals.waits);
        try testing.expectEqual(@as(u64, 0), model.pf_evals.commits);
        try expectReference(p, base, if (bi == 0) "pf cadence 0, one piece" else "pf cadence 0, many pieces");
        // level 0 against itself: MLX's kernels give the same bits run to run
        const again = try schedule(p);
        defer gpa.free(again);
        try testing.expectEqual(@as(usize, 0), try bitDiff(base, again));
        {
            m.cfg.sw.cadence = 1;
            model.pf_evals = .{};
            const got = try schedule(p);
            defer gpa.free(got);
            const d = try bitDiff(base, got);
            const ev = model.pf_evals;
            std.debug.print("hy4f gpu: pf cadence 1 ({s}): {d} of {d} logits differ from level 0 (waits {d}, commits {d})\n", .{ if (bi == 0) "one piece" else "many pieces", d, base.len, ev.waits, ev.commits });
            try testing.expectEqual(@as(usize, 0), d);
            // engaged: no layer waited; every prompt layer committed
            try testing.expectEqual(@as(u64, 0), ev.waits);
            try testing.expectEqual(schedule_prompts * six_layers, ev.commits);
        }
        if (bi == 0) try expectUlpMoves(p, base);
    }
    m.cfg.sw.cadence = 0;
}

/// MLX's cache limit now (read by a raise, which never trims, and put back).
fn cacheLimit() usize {
    const b: pf_reuse.Mlx = .{};
    const prev = b.setCacheLimit(std.math.maxInt(usize));
    _ = b.setCacheLimit(prev);
    return prev;
}

/// Every logit of the prompt in three chunks (9, 10 and 11 rows) on a fresh cache and the three decode steps after it;
/// `limits` MLX's cache limit after each of the six forwards, `stats` the reuse counts of the three chunks. `hook`: the
/// prompt's length handed over first, as the engine's `CacheHooks.resume_prompt` does (plugin.zig `resumePrompt`).
/// Returns MLX's peak memory over the six forwards (reset first) in `peak`.
fn chunkedDecode(p: *gt.Proof, hook: bool, limits: *[6]usize, stats: *[3]pf_reuse.Stats, peak: *usize) ![]f32 {
    var out: std.ArrayList(f32) = .empty;
    errdefer out.deinit(gpa);
    const toks = &reference.proof_tokens;
    var cache: gt.Dense = .{};
    defer cache.deinit();
    pf_reuse.prompt_end = null;
    if (hook) pf_reuse.promptStart(&gt.loaded(p).m.cfg, toks.len);
    _ = mlx.mlx_reset_peak_memory();
    const cuts = [_]u32{ 0, 9, 19, toks.len };
    for (0..3) |i| {
        try out.appendSlice(gpa, try p.forward(&cache, toks[cuts[i]..cuts[i + 1]], cuts[i]));
        limits[i] = cacheLimit();
        stats[i] = pf_reuse.schedule.stats;
    }
    for (decode_tokens, 0..) |t, i| {
        try out.appendSlice(gpa, try p.forward(&cache, &.{t}, @intCast(toks.len + i)));
        limits[3 + i] = cacheLimit();
    }
    peak.* = (pf_reuse.Mlx{}).peak();
    return out.toOwnedSlice(gpa);
}

// Bar (prefill reuse 3, pfhold; exact): with the prompt's length from the engine's hook, one run from layer 0 carried
// across the prompt's chunks gives level 0's logits bit for bit through the decode after it (composed
// and the fused hyper-connections with the index cache, alone and with cadence 1). The served base limit (2048 MiB) is set: it stays
// raised between the chunks, the last chunk ends the run at its own end, and every decode step sees 2048 MiB with
// nothing left to put back. Without the hook's length each chunk's run ends with it. MLX's peak memory of each arm is
// printed (its active memory; the cache's bytes are the stats' cache_max). Red: the 1-ulp weight change moves the
// logits.
test "hy4f gpu: pf reuse 3 pfhold: one run from layer 0 carried across a three-chunk prompt gives level 0's logits bit for bit through the decode after it (composed, and the fused hyper-connections with the index cache; alone and with cadence 1); the limit stays raised between the chunks, the last chunk puts it back to 2048 MiB at its end; without the prompt's length no chunk carries" {
    if (gt.skip()) return error.SkipZigTest;
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    defer pf_reuse.prompt_end = null;
    const served: usize = 2048 << 20;
    for ([_]bool{ false, true }) |fused| {
        const p = try gt.Proof.open(six_json, fused);
        defer p.deinit();
        const m = &gt.loaded(p).m;
        try testing.expectEqual(@as(u8, 0), m.cfg.sw.reuse);
        m.cfg.idx_cache = fused;
        m.idx_pool_groups = 1;
        defer {
            m.cfg.sw = .{};
            m.cfg.idx_cache = false;
        }
        const b: pf_reuse.Mlx = .{};
        const before = b.setCacheLimit(served);
        defer _ = b.setCacheLimit(before);
        const what = if (fused) "hc fused + idx cache" else "composed";
        const limit0 = cacheLimit();
        try testing.expectEqual(served, limit0);
        var limits: [6]usize = undefined;
        var st: [3]pf_reuse.Stats = undefined;
        var peak: usize = 0;
        const base = try chunkedDecode(p, true, &limits, &st, &peak);
        defer gpa.free(base);
        try expectReference(p, base, if (fused) "pf reuse 0 (hc fused + idx cache), three chunks" else "pf reuse 0, three chunks");
        for (limits) |l| try testing.expectEqual(limit0, l);
        // level 0 keeps no prompt length
        try testing.expectEqual(@as(?u64, null), pf_reuse.prompt_end);
        for ([_]u8{ 0, 1 }) |cadence| {
            m.cfg.sw = .{ .reuse = 3, .cadence = cadence };
            const backs = pf_reuse.schedule.put_backs;
            var peak3: usize = 0;
            const got = try chunkedDecode(p, true, &limits, &st, &peak3);
            defer gpa.free(got);
            const d0 = try bitDiff(base, got);
            std.debug.print("hy4f gpu: pfhold pf reuse 3 ({s}, cadence {d}): {d} of {d} logits differ from level 0; chunks runs {d},{d},{d} holds {d},{d},{d} drops {d},{d},{d} carried {any},{any},{any} carry_in {d},{d} B cache_max {d},{d},{d} B\n", .{ what, cadence, d0, got.len, st[0].runs, st[1].runs, st[2].runs, st[0].holds, st[1].holds, st[2].holds, st[0].drops, st[1].drops, st[2].drops, st[0].carried, st[1].carried, st[2].carried, st[1].carry_in, st[2].carry_in, st[0].cache_max, st[1].cache_max, st[2].cache_max });
            std.debug.print("hy4f gpu: pfhold pf reuse 3 ({s}, cadence {d}): limit {d} -> {d},{d},{d} | decode {d},{d},{d}; put back {d}; MLX peak level 0 {d} B, level 3 {d} B\n", .{ what, cadence, limit0, limits[0], limits[1], limits[2], limits[3], limits[4], limits[5], pf_reuse.schedule.put_backs - backs, peak, peak3 });
            try testing.expectEqual(@as(usize, 0), d0);
            // chunk 1 starts the run at layer 0 (layers 1-5 held); chunks 2 and 3 go on with it from layer 0
            try testing.expect(st[0].runs == 1 and st[0].holds == 5 and st[0].drops == 0 and !st[0].carried);
            try testing.expect(st[1].runs == 0 and st[1].holds == 6 and st[1].drops == 0 and st[1].carried);
            // the last chunk ends the run at its end: the decode steps see the served limit, nothing is put back
            try testing.expect(st[2].runs == 0 and st[2].holds == 6 and st[2].drops == 1 and st[2].carried);
            for (limits[0..2]) |l| try testing.expect(l > limit0);
            for (limits[2..]) |l| try testing.expectEqual(served, l);
            try testing.expectEqual(backs, pf_reuse.schedule.put_backs);
            try testing.expectEqual(@as(?u64, null), pf_reuse.prompt_end);
            try testing.expect(pf_reuse.schedule.base == null and !pf_reuse.schedule.active and pf_reuse.schedule.depth == 0);
        }
        // without the hook's length (an older host): each chunk's run from layer 0 ends with it
        m.cfg.sw = .{ .reuse = 3 };
        var peakn: usize = 0;
        const nohook = try chunkedDecode(p, false, &limits, &st, &peakn);
        defer gpa.free(nohook);
        try testing.expectEqual(@as(usize, 0), try bitDiff(base, nohook));
        for (limits) |l| try testing.expectEqual(limit0, l);
        for (st) |s| try testing.expect(s.runs == 1 and s.holds == 5 and s.drops == 1 and !s.carried);
        // the red check on this pack's switches-off schedule
        m.cfg.sw = .{};
        const whole = try schedule(p);
        defer gpa.free(whole);
        try expectUlpMoves(p, whole);
    }
}

test "hy4f gpu: pf switches on the index cache: cadence 1, prefill reuse 3 and the router kit, each alone, give the index cache's logits bit for bit" {
    if (gt.skip()) return error.SkipZigTest;
    const p = try gt.Proof.initWith(six_json);
    defer p.deinit();
    const m = &gt.loaded(p).m;
    m.cfg.idx_cache = true;
    defer m.cfg.idx_cache = false;
    // the fixture's few groups: keep some (as the idxcache proofs do)
    m.idx_pool_groups = 1;
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    defer m.cfg.sw = .{};
    const base = try schedule(p);
    defer gpa.free(base);
    try expectReference(p, base, "the index cache on");
    const cases = [_]config.Switches{ .{ .cadence = 1 }, .{ .reuse = 3 }, .{ .router_kit = true } };
    for (cases) |sw| {
        m.cfg.sw = sw;
        const got = try schedule(p);
        defer gpa.free(got);
        const d = try bitDiff(base, got);
        std.debug.print("hy4f gpu: on the index cache, cadence {d} reuse {d} router_kit {any}: {d} of {d} logits differ from the index cache alone\n", .{ sw.cadence, sw.reuse, sw.router_kit, d, base.len });
        try testing.expectEqual(@as(usize, 0), d);
    }
    try expectUlpMoves(p, base);
}

/// The rows of a schedule's logits the float64 reference has (the whole prompt's and the two chunks') within its bar:
/// the largest gap.
fn referenceGap(p: *const gt.Proof, logits: []const f32) f64 {
    const v = p.want[0].len;
    const n = reference.proof_tokens.len;
    const chunks = (n + decode_tokens.len) * v;
    return @max(p.gap(logits[0 .. n * v], 0), p.gap(logits[chunks..][0 .. n * v], 0));
}

// The index cache with prefill reuse 3, and the fused hyper-connections (`Model.hc_fused`) on it, on the six-layer pack.
// The fused hyper-connections are reorder-class, so they are held to the float64 bar; the options on top of them are
// exact, so they are held to the fused path's own bits. The schedule's 9-row chunk and decode steps take the one-launch
// sites (the expand deferred), its 21- and 30-row prompts the mixes, collapse and expand launches.
test "hy4f gpu: hc on the index cache: every option off within the float64 bar; the fused hyper-connections with the index cache and prefill reuse 3 within it; with them, the index cache and prefill reuse (and cadence, the router kit) give the fused logits bit for bit" {
    if (gt.skip()) return error.SkipZigTest;
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    // (a) every option off: the composed path within the float64 bar
    const pc = try gt.Proof.open(six_json, false);
    defer pc.deinit();
    const mc = &gt.loaded(pc).m;
    try testing.expect(!mc.hc_fused and !mc.cfg.idx_cache);
    try testing.expectEqual(config.Switches{}, mc.cfg.sw);
    const off = try schedule(pc);
    defer gpa.free(off);
    const g_off = referenceGap(pc, off);
    std.debug.print("hy4f gpu: hc on the index cache: every option off: max |logit - float64 reference| {e} (bar {e})\n", .{ g_off, gt.tol });
    try testing.expect(g_off <= gt.tol);
    // the composed index cache with reuse 3 (for the print: fused against it is a reorder, not asserted bitwise)
    mc.cfg.idx_cache = true;
    mc.idx_pool_groups = 1;
    mc.cfg.sw = .{ .reuse = 3 };
    const composed = try schedule(pc);
    defer gpa.free(composed);
    try testing.expect(referenceGap(pc, composed) <= gt.tol);

    const pf = try gt.Proof.open(six_json, true);
    defer pf.deinit();
    const m = &gt.loaded(pf).m;
    try testing.expect(m.hc_fused);
    m.idx_pool_groups = 1;
    defer {
        m.cfg.sw = .{};
        m.cfg.idx_cache = false;
    }
    // the fused path, every other option off: the bits (c) holds the options to
    const fused = try schedule(pf);
    defer gpa.free(fused);
    // (b) the fused hyper-connections with the index cache and reuse 3
    m.cfg.idx_cache = true;
    m.cfg.sw = .{ .reuse = 3 };
    const b = try schedule(pf);
    defer gpa.free(b);
    const g_b = referenceGap(pf, b);
    const st = pf_reuse.schedule.stats; // the last prompt forward (21 rows): one run from layer 0, layers 1-5 held
    std.debug.print("hy4f gpu: hc on the index cache: hc fused + idx cache + pf reuse 3: max |logit - float64 reference| {e} (bar {e}); {d} of {d} logits differ from the composed path (reorder class); pf reuse runs {d} holds {d}\n", .{ g_b, gt.tol, try bitDiff(composed, b), b.len, st.runs, st.holds });
    try testing.expect(g_b <= gt.tol);
    try testing.expectEqual(@as(u32, 1), st.runs);
    try testing.expectEqual(@as(u32, 5), st.holds);
    // (c) the exact options on and off on the fused path: the fused logits bit for bit
    const Case = struct { idx: bool, sw: config.Switches };
    const cases = [_]Case{
        .{ .idx = true, .sw = .{} },
        .{ .idx = false, .sw = .{ .reuse = 3 } },
        .{ .idx = true, .sw = .{ .reuse = 3 } },
        .{ .idx = true, .sw = .{ .reuse = 3, .cadence = 1 } },
        .{ .idx = true, .sw = .{ .reuse = 3, .router_kit = true } },
    };
    for (cases) |cs| {
        m.cfg.idx_cache = cs.idx;
        m.cfg.sw = cs.sw;
        model.pf_evals = .{};
        const got = try schedule(pf);
        defer gpa.free(got);
        const d = try bitDiff(fused, got);
        std.debug.print("hy4f gpu: hc on the index cache: hc fused, idx_cache {any} reuse {d} cadence {d} router_kit {any}: {d} of {d} logits differ from hc fused alone (commits {d})\n", .{ cs.idx, cs.sw.reuse, cs.sw.cadence, cs.sw.router_kit, d, got.len, model.pf_evals.commits });
        try testing.expectEqual(@as(usize, 0), d);
        if (cs.sw.cadence != 0) try testing.expect(model.pf_evals.commits > 0 and model.pf_evals.waits == 0);
    }
    // red checks: one weight one ulp up moves the fused path's logits; the stale stream at an Engram layer's
    // materialize point (layers 1 and 2 marked, none served) leaves the bar
    m.cfg.idx_cache = true;
    m.cfg.sw = .{ .reuse = 3 };
    try expectUlpMoves(pf, b);
    m.cfg.engram[1] = true;
    m.cfg.engram[2] = true;
    defer {
        m.cfg.engram[1] = false;
        m.cfg.engram[2] = false;
        hc.fault = .none;
    }
    const marked = try schedule(pf);
    defer gpa.free(marked);
    try testing.expect(referenceGap(pf, marked) <= gt.tol);
    hc.fault = .stale_engram;
    const red = try schedule(pf);
    defer gpa.free(red);
    const g_red = referenceGap(pf, red);
    std.debug.print("hy4f gpu: hc on the index cache red: stale Engram stream: {e} = {d:.0}x the bar\n", .{ g_red, g_red / gt.tol });
    try testing.expect(g_red > 10 * gt.tol);
}

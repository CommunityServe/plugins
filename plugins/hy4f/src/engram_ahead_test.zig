//! `Config.engram_ahead` through the plugin's parse, load, `CacheHooks.resume_prompt` (the engine's call before a
//! prefill) and forward on the proof pack carrying the tiny Engram at decoder layer 1 (`engram/gpu_test.zig`
//! `ProofEngram`) on tables of about a thousand rows a head, so each chunk of the 30-token prompt names table rows the
//! chunks before it did not. The prompt in chunks of 8, 8, 8 and 6 rows after the hook, arms `hc_fused` off and on, the
//! switch on against off:
//! - 0 differing logits, and with TF32 off both within the float64 bar (gpu-test-tf32 runs this test again with TF32
//!   on; `Proof.make` asserts the process's TF32 state against MLX's own matmul);
//! - off, a chunk after the first reads rows of its own; on, none (the chunk before read them into the LRU), and the
//!   hook's prompt is released at the last chunk;
//! - the red check: the read-ahead serving each chunk the rows of the chunk before (`store.Fault.ahead_stale`) moves
//!   the logits;
//! - with `engram_pf` and `engram_gemv` on too (the three Engram switches): 0 differing logits against all three off,
//!   the 8-row chunks on the prompt prologue and epilogue around MLX's matmuls, the 6-row one on the update's three
//!   launches over the joined weight (`fused.launches` grows), and every chunk after the first reading none of its rows
//!   itself.
//! `engadopt`: `engram_adopt` beside `engram_ahead` against `engram_ahead` alone on the same chunks: 0 differing
//! logits, every chunk after the first adopted; a prompt whose second chunk is not the hooked one's rebuilds that
//! chunk's rows (0 differing logits, none adopted), and adopting it unchecked (`store.Fault.adopt_unchecked`) moves
//! the logits.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const config = @import("../config.zig");
const gt = @import("gpu_tests.zig");
const pf = @import("pf_test.zig");
const reference = @import("reference.zig");
const store = @import("engram/store.zig");
const eg = @import("engram/gpu_test.zig");
const fused = @import("engram/fused.zig");
const plugin = @import("../plugin.zig");

const testing = std.testing;
const gpa = std.heap.c_allocator;

/// The prompt's chunks: every one a prompt chunk, the last shorter (the read-ahead's guess of the next chunk is this
/// chunk's size, capped at the prompt's end).
const chunks = [_]usize{ 8, 8, 8, 6 };

/// Table sizes of the 2 orders' 2 heads.
const moduli = [4]u64{ 1009, 1013, 1019, 1021 };

/// The Engram options a proof pack opens with (the rest as the process holds them).
const Engram = struct { ahead: bool = false, pf: bool = false, gemv: bool = false, adopt: bool = false };

/// The proof pack with the Engram, `Options.hc_fused` set to `hc_fused` and the Engram options `o`; the process's
/// options put back after the load.
fn openWith(json: []const u8, pe: *const eg.ProofEngram, hc_fused: bool, o: Engram) !*gt.Proof {
    const saved = config.options;
    defer config.options = saved;
    config.options.engram_ahead = o.ahead;
    config.options.engram_pf = o.pf;
    config.options.engram_gemv = o.gemv;
    config.options.engram_adopt = o.adopt;
    const pk = pe.pack();
    return gt.Proof.openEngram(json, hc_fused, &pk);
}

/// The proof pack with the Engram, `engram_ahead` set to `on`.
fn open(json: []const u8, pe: *const eg.ProofEngram, hc_fused: bool, on: bool) !*gt.Proof {
    return openWith(json, pe, hc_fused, .{ .ahead = on });
}

/// `open` with `engram_ahead`, `engram_pf` and `engram_gemv` all on, and `engram_adopt` where `adopt`.
fn openAll(json: []const u8, pe: *const eg.ProofEngram, hc_fused: bool, adopt: bool) !*gt.Proof {
    return openWith(json, pe, hc_fused, .{ .ahead = true, .pf = true, .gemv = true, .adopt = adopt });
}

/// The engine's prefill of the prompt on a fresh cache: the hook with the whole prompt, then `chunks`, `fault` set
/// through each chunk's forward. The logits (in `a`), the rows each chunk read itself, the gap to the reference.
fn run(p: *gt.Proof, a: std.mem.Allocator, fault: store.Fault) !struct { logits: []f32, misses: [chunks.len]u64, gap: f64 } {
    const toks = &reference.proof_tokens;
    const e = gt.loaded(p).engram orelse return error.NoEngram;
    try testing.expectEqual(@as(u64, 0), plugin.table.cache.resume_prompt.?(p.model, 0, .of(toks), .{}));
    var cache: gt.Dense = .{};
    defer cache.deinit();
    var out: std.ArrayList(f32) = .empty;
    var misses: [chunks.len]u64 = undefined;
    var gap: f64 = 0;
    var at: usize = 0;
    for (chunks, 0..) |n, i| {
        const m0 = e.stats().misses;
        store.fault = fault;
        const got = p.forward(&cache, toks[at..][0..n], @intCast(at));
        store.fault = .none;
        const g = try got;
        gap = @max(gap, p.gap(g, at));
        try out.appendSlice(a, g);
        misses[i] = e.stats().misses - m0;
        at += n;
    }
    return .{ .logits = out.items, .misses = misses, .gap = gap };
}

// Bar: the module's doc.
test "hy4f gpu: engahead: engram_ahead through resume_prompt and the forward on the proof pack with an Engram, hc_fused off and on: 0 differing logits against the switch off over a prompt in 4 chunks, every chunk after the first reading none of its rows itself; the chunk before's rows served moves them" {
    if (gt.skip()) return error.SkipZigTest;
    comptime var sum: usize = 0;
    inline for (chunks) |n| sum += n;
    comptime std.debug.assert(sum == reference.proof_tokens.len);
    const pe = try eg.ProofEngram.initModuli("ahead", &reference.proof_tokens, moduli);
    defer pe.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const json = try pe.splice(a, reference.proof_config_json);
    for ([_]bool{ false, true }) |hc_fused| {
        const off = try open(json, pe, hc_fused, false);
        defer off.deinit();
        const on = try open(json, pe, hc_fused, true);
        defer on.deinit();
        // the red check on its own pack: a cold LRU, as the switch-on pack's before its run
        const red_p = try open(json, pe, hc_fused, true);
        defer red_p.deinit();
        try testing.expect(gt.loaded(on).m.cfg.engram_ahead and !gt.loaded(off).m.cfg.engram_ahead);
        // held at the opens (`Proof.make` asserts it against MLX's own matmul)
        const tf32 = gt.tf32Run();
        const ro = try run(off, a, .none);
        // off, the hook keeps nothing
        try testing.expect(gt.loaded(off).ahead.ids == null);
        const rn = try run(on, a, .none);
        try testing.expect(gt.loaded(on).ahead.ids == null);
        const rr = try run(red_p, a, .ahead_stale);
        const differ = try pf.bitDiff(ro.logits, rn.logits);
        const red = try pf.bitDiff(ro.logits, rr.logits);
        const ahead_rows = gt.loaded(on).engram.?.stats().ahead_rows;
        const arm = if (hc_fused) "hc_fused" else "switches off";
        std.debug.print("hy4f engram ahead forward {s} TF32={d}: logits differ {d}/{d}; rows a chunk read itself off {any} on {any} ({d} read ahead); max |logit - float64| on {e} off {e} (bar {e}, held with TF32 off); red, the chunk before's rows served: logits differ {d}\n", .{ arm, @intFromBool(tf32), differ, ro.logits.len, ro.misses, rn.misses, ahead_rows, rn.gap, ro.gap, gt.tol, red });
        try testing.expectEqual(@as(usize, 0), differ);
        if (!tf32) try testing.expect(rn.gap <= gt.tol and ro.gap <= gt.tol);
        // the first chunk reads its own rows either way; off, each later chunk reads rows of its own, on none
        try testing.expectEqual(ro.misses[0], rn.misses[0]);
        for (ro.misses[1..], rn.misses[1..]) |mo, mn| {
            try testing.expect(mo > 0);
            try testing.expectEqual(@as(u64, 0), mn);
        }
        try testing.expect(ahead_rows > 0);
        try testing.expect(red > 0);
        // `engram_ahead` with `engram_pf` and `engram_gemv`, then with `engram_adopt` too: the switches-off
        // logits bit for bit
        for ([_]bool{ false, true }) |adopt| {
            const all_p = try openAll(json, pe, hc_fused, adopt);
            defer all_p.deinit();
            const la = gt.loaded(all_p);
            try testing.expect(la.m.cfg.engram_ahead and la.m.cfg.engram_pf and la.m.cfg.engram_gemv);
            try testing.expect(la.engram.?.pf and la.engram.?.w[0].kv != null);
            const k0 = fused.launches.load(.monotonic);
            const rall = try run(all_p, a, .none);
            const launched = fused.launches.load(.monotonic) - k0;
            const differ_all = try pf.bitDiff(ro.logits, rall.logits);
            const adopted_all = la.engram.?.stats().adopted;
            std.debug.print("hy4f engram ahead pf gemv{s} forward {s} TF32={d}: logits differ {d}/{d} against all off; rows a chunk read itself {any}; Engram kernel launches {d}; chunks adopted {d}; max |logit - float64| {e}\n", .{ if (adopt) " adopt" else "", arm, @intFromBool(tf32), differ_all, ro.logits.len, rall.misses, launched, adopted_all, rall.gap });
            try testing.expect(la.engram.?.store.adopt == adopt);
            try testing.expectEqual(@as(u64, if (adopt) chunks.len - 1 else 0), adopted_all);
            try testing.expectEqual(@as(usize, 0), differ_all);
            if (!tf32) try testing.expect(rall.gap <= gt.tol);
            try testing.expect(launched > 0);
            try testing.expectEqual(ro.misses[0], rall.misses[0]);
            for (rall.misses[1..]) |mn| try testing.expectEqual(@as(u64, 0), mn);
        }
    }
}

/// The proof pack with `engram_ahead` on, `Options.hc_fused` set to `hc_fused` and `engram_adopt` to `adopt`.
fn openAdopt(json: []const u8, pe: *const eg.ProofEngram, hc_fused: bool, adopt: bool) !*gt.Proof {
    return openWith(json, pe, hc_fused, .{ .ahead = true, .adopt = adopt });
}

/// The engine's prefill on a fresh cache, the hook given `hooked` and the forwards fed `toks` (as long), in `chunks`,
/// `fault` set through each chunk's forward: the logits (in `a`), the rows each chunk read itself, and (`toks` the proof
/// tokens) the gap to the reference.
fn runPrompt(p: *gt.Proof, a: std.mem.Allocator, hooked: []const u32, toks: []const u32, fault: store.Fault) !struct { logits: []f32, misses: [chunks.len]u64, gap: f64 } {
    const e = gt.loaded(p).engram orelse return error.NoEngram;
    try testing.expectEqual(@as(u64, 0), plugin.table.cache.resume_prompt.?(p.model, 0, .of(hooked), .{}));
    const with_gap = std.mem.eql(u32, toks, &reference.proof_tokens);
    var cache: gt.Dense = .{};
    defer cache.deinit();
    var out: std.ArrayList(f32) = .empty;
    var misses: [chunks.len]u64 = undefined;
    var gap: f64 = 0;
    var at: usize = 0;
    for (chunks, 0..) |n, i| {
        const m0 = e.stats().misses;
        store.fault = fault;
        const got = p.forward(&cache, toks[at..][0..n], @intCast(at));
        store.fault = .none;
        const g = try got;
        if (with_gap) gap = @max(gap, p.gap(g, at));
        try out.appendSlice(a, g);
        misses[i] = e.stats().misses - m0;
        at += n;
    }
    return .{ .logits = out.items, .misses = misses, .gap = gap };
}

// Bar: 0 differing logits against `engram_ahead` alone in both TF32 states (gpu-test and gpu-test-tf32), the
// float64 bar held with TF32 off; the red check moves the logits.
test "hy4f gpu: engadopt: engram_adopt beside engram_ahead through resume_prompt and the forward on the proof pack with an Engram, hc_fused off and on: 0 differing logits against engram_ahead alone over a prompt in 4 chunks, each chunk after the first adopting the read-ahead's batch and reading none of its rows itself; a prompt whose second chunk is not the hooked one's rebuilds that chunk's rows (0 differing logits) and, adopted unchecked, moves the logits" {
    if (gt.skip()) return error.SkipZigTest;
    const pe = try eg.ProofEngram.initModuli("adopt", &reference.proof_tokens, moduli);
    defer pe.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const json = try pe.splice(a, reference.proof_config_json);
    const toks: []const u32 = &reference.proof_tokens;
    // the prompt the mismatch runs feed: the hooked one with its second chunk's ids reversed
    var other: [reference.proof_tokens.len]u32 = reference.proof_tokens;
    std.mem.reverse(u32, other[chunks[0] .. chunks[0] + chunks[1]]);
    try testing.expect(!std.mem.eql(u32, &other, toks));
    for ([_]bool{ false, true }) |hc_fused| {
        const ah = try openAdopt(json, pe, hc_fused, false);
        defer ah.deinit();
        const ad = try openAdopt(json, pe, hc_fused, true);
        defer ad.deinit();
        // the mismatch runs on their own packs: cold LRUs, as the runs above start
        const ah_m = try openAdopt(json, pe, hc_fused, false);
        defer ah_m.deinit();
        const ad_m = try openAdopt(json, pe, hc_fused, true);
        defer ad_m.deinit();
        const red_p = try openAdopt(json, pe, hc_fused, true);
        defer red_p.deinit();
        try testing.expect(gt.loaded(ad).engram.?.store.adopt and !gt.loaded(ah).engram.?.store.adopt);
        // held at the opens (`Proof.make` asserts it against MLX's own matmul)
        const tf32 = gt.tf32Run();
        const r_ah = try runPrompt(ah, a, toks, toks, .none);
        const r_ad = try runPrompt(ad, a, toks, toks, .none);
        const m_ah = try runPrompt(ah_m, a, toks, &other, .none);
        const m_ad = try runPrompt(ad_m, a, toks, &other, .none);
        const m_red = try runPrompt(red_p, a, toks, &other, .adopt_unchecked);
        const differ = try pf.bitDiff(r_ah.logits, r_ad.logits);
        const m_differ = try pf.bitDiff(m_ah.logits, m_ad.logits);
        const red = try pf.bitDiff(m_ah.logits, m_red.logits);
        const adopted = gt.loaded(ad).engram.?.stats().adopted;
        const m_adopted = gt.loaded(ad_m).engram.?.stats().adopted;
        const red_adopted = gt.loaded(red_p).engram.?.stats().adopted;
        const arm = if (hc_fused) "hc_fused" else "switches off";
        std.debug.print("hy4f engram adopt forward {s} TF32={d}: logits differ against ahead alone {d}/{d} ({d} chunks adopted; rows a chunk read itself ahead {any} adopt {any}); max |logit - float64| {e} (bar {e}, held with TF32 off); the second chunk not the hooked one's: differ {d} ({d} adopted); red, adopted unchecked: differ {d} ({d} adopted)\n", .{ arm, @intFromBool(tf32), differ, r_ah.logits.len, adopted, r_ah.misses, r_ad.misses, r_ad.gap, gt.tol, m_differ, m_adopted, red, red_adopted });
        try testing.expectEqual(@as(usize, 0), differ);
        if (!tf32) try testing.expect(r_ad.gap <= gt.tol and r_ah.gap <= gt.tol);
        try testing.expectEqual(@as(u64, chunks.len - 1), adopted);
        try testing.expectEqual(r_ah.misses[0], r_ad.misses[0]);
        for (r_ah.misses[1..], r_ad.misses[1..]) |mh, md| {
            try testing.expectEqual(@as(u64, 0), mh);
            try testing.expectEqual(@as(u64, 0), md);
        }
        try testing.expectEqual(@as(usize, 0), m_differ);
        try testing.expectEqual(@as(u64, 0), m_adopted);
        try testing.expectEqual(@as(u64, 1), red_adopted);
        try testing.expect(red > 0);
        try testing.expect(gt.loaded(ad).ahead.ids == null and gt.loaded(ad_m).ahead.ids == null);
    }
}

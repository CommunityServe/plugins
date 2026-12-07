//! `Config.engram_gemv` through the plugin's parse, load and forward on the proof pack carrying the tiny Engram at
//! decoder layer 1 (`engram/gpu_test.zig` `ProofEngram`: hidden 32, 4 streams, 4 heads of 96; the float64 reference
//! applies the Engram module's own float64 update there). Arms: `hc_fused` off and on (the load's). Per arm, the switch
//! on against off:
//! - the prompt in chunks cycling 1 ..= 6 rows and token-by-token decode: 0 differing logits (the Engram layer on the
//!   three launches at every chunk and decode step), and with TF32 off every chunk within the float64 bar (with TF32
//!   on the switch off's own chain is TF32's: the gap printed; gpu-test-tf32 runs this test again, the served path);
//! - the whole 30-row prompt: the Engram on the prologue and MLX's op chain over the widened weight, 0 differing logits;
//! - the red check: the epilogue's sums in another order move decode's logits.
//! `Config.engram_pf` the same way: `engram_gemv` off and on, the whole prompt and its chunks of 7, 8 and 15 rows on
//! the prologue and epilogue around MLX's matmuls, 0 differing logits against both switches off; the epilogue's sums in
//! another order move the whole prompt's.
//! The drafted greedy rounds with the same Engram are `dfly_gpu_tests.zig`'s.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const config = @import("../config.zig");
const gt = @import("gpu_tests.zig");
const pf = @import("pf_test.zig");
const reference = @import("reference.zig");
const fused = @import("engram/fused.zig");
const eg = @import("engram/gpu_test.zig");
const engram_hook = @import("engram_hook.zig");

const testing = std.testing;
const gpa = std.heap.c_allocator;

/// The proof pack with the Engram, `Options.hc_fused` set to `hc_fused` and `engram_gemv` to `on`.
fn open(json: []const u8, pe: *const eg.ProofEngram, hc_fused: bool, on: bool) !*gt.Proof {
    return openSwitches(json, pe, hc_fused, on, false);
}

/// `open` with `engram_pf` set to `pf_on` as well; the process's options put back after the load.
fn openSwitches(json: []const u8, pe: *const eg.ProofEngram, hc_fused: bool, on: bool, pf_on: bool) !*gt.Proof {
    const saved = config.options;
    defer config.options = saved;
    config.options.engram_gemv = on;
    config.options.engram_pf = pf_on;
    const pk = pe.pack();
    return gt.Proof.openEngram(json, hc_fused, &pk);
}

/// The forwards a run's chunks take for `n` tokens (sizes cycling 1 ..= 6).
fn chunkCount(n: usize) usize {
    var left = n;
    var w: usize = 1;
    var c: usize = 0;
    while (left > 0) : (w = w % 6 + 1) {
        left -= @min(w, left);
        c += 1;
    }
    return c;
}

/// The prompt in chunks cycling 1 ..= 6 rows, then token-by-token decode on a fresh cache: the logits (in `a`) and the
/// largest gap to the reference.
fn run(p: *gt.Proof, a: std.mem.Allocator) !struct { logits: []f32, gap: f64 } {
    var out: std.ArrayList(f32) = .empty;
    var gap: f64 = 0;
    const toks = &reference.proof_tokens;
    {
        var cache: gt.Dense = .{};
        defer cache.deinit();
        var at: usize = 0;
        var w: usize = 1;
        while (at < toks.len) : (w = w % 6 + 1) {
            const n = @min(w, toks.len - at);
            const got = try p.forward(&cache, toks[at..][0..n], @intCast(at));
            gap = @max(gap, p.gap(got, at));
            try out.appendSlice(a, got);
            at += n;
        }
    }
    {
        var cache: gt.Dense = .{};
        defer cache.deinit();
        for (toks, 0..) |t, i| {
            const got = try p.forward(&cache, &.{t}, @intCast(i));
            gap = @max(gap, p.gap(got, i));
            try out.appendSlice(a, got);
        }
    }
    return .{ .logits = out.items, .gap = gap };
}

// Bar: the module's doc.
test "hy4f gpu: engram gemv: engram_gemv through the forward on the proof pack with an Engram, hc_fused off and on: 0 differing logits against the switch off in chunks of 1 ..= 6 rows, decode and the whole prompt; the epilogue's sums in another order move them" {
    if (gt.skip()) return error.SkipZigTest;
    const pe = try eg.ProofEngram.init("fwd", &reference.proof_tokens);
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
        const tf32 = try eg.expectTf32State("forward");
        const eo = gt.loaded(on).engram orelse return error.NoEngram;
        const ef = gt.loaded(off).engram orelse return error.NoEngram;
        try testing.expect(gt.loaded(on).m.cfg.engram_gemv and !gt.loaded(off).m.cfg.engram_gemv);
        try testing.expect(eo.w[0].kv != null and ef.w[0].kv == null);
        const arm = if (hc_fused) "hc_fused" else "switches off";
        const ro = try run(off, a);
        const k0 = fused.launches.load(.monotonic);
        const p0 = fused.mlx_projections.load(.monotonic);
        const rn = try run(on, a);
        // one Engram layer: three launches a forward of 1 ..= 6 rows (the projections on MLX's matmul with TF32 off
        // past 1 row)
        const fwds = chunkCount(reference.proof_tokens.len) + reference.proof_tokens.len;
        try testing.expectEqual(3 * fwds, (fused.launches.load(.monotonic) - k0) + (fused.mlx_projections.load(.monotonic) - p0));
        // the whole prompt: the prologue and MLX's op chain over the widened weight, bit for bit
        var ca: gt.Dense = .{};
        defer ca.deinit();
        var cb: gt.Dense = .{};
        defer cb.deinit();
        const wo = try off.forward(&ca, &reference.proof_tokens, 0);
        const k1 = fused.launches.load(.monotonic);
        const wn = try on.forward(&cb, &reference.proof_tokens, 0);
        try testing.expectEqual(k1 + 1, fused.launches.load(.monotonic));
        const whole_differ = try pf.bitDiff(wo, wn);
        const differ = try pf.bitDiff(ro.logits, rn.logits);
        // the red check: the Engram's kernels reach the logits
        var cr: gt.Dense = .{};
        defer cr.deinit();
        var co: gt.Dense = .{};
        defer co.deinit();
        var red: usize = 0;
        for (reference.proof_tokens, 0..) |t, i| {
            const lo = try off.forward(&co, &.{t}, @intCast(i));
            fused.fault = .epi_order;
            const ln = on.forward(&cr, &.{t}, @intCast(i));
            fused.fault = .none;
            red += try pf.bitDiff(lo, try ln);
        }
        std.debug.print("hy4f engram gemv forward {s} TF32={d}: chunks 1..6 + decode logits differ {d}/{d}; whole prompt differs {d}/{d}; max |logit - float64| on {e} off {e} (bar {e}, held with TF32 off); red epilogue order: decode logits differ {d}\n", .{ arm, @intFromBool(tf32), differ, ro.logits.len, whole_differ, wo.len, rn.gap, ro.gap, gt.tol, red });
        try testing.expectEqual(@as(usize, 0), differ);
        try testing.expectEqual(@as(usize, 0), whole_differ);
        if (!tf32) try testing.expect(rn.gap <= gt.tol and ro.gap <= gt.tol);
        try testing.expect(red > 0);
    }
}

fn sleepMs(ms: u64) void {
    const ts: std.c.timespec = .{ .sec = @intCast(ms / 1000), .nsec = @intCast((ms % 1000) * 1_000_000) };
    _ = std.c.nanosleep(&ts, null);
}

// Bar: the Engram's keep-warm read (`HY4F_ENGRAM_WARM`, store.zig's module doc) beside the served Engram path
// (engram_gemv): in chunks of 1 ..= 6 rows (the verify widths) and token-by-token decode the logits are the switch
// off's bit for bit while the warm thread reads rows (at a 200 us idle, so it reads between and during the proof's
// forwards); red: a warm read written into the LRU (`store.fault = .warm_clobber`) moves decode's logits. The drafter's
// rounds with it are dfly_gpu_tests.zig's `engram warm dfly`.
test "hy4f gpu: engram warm: the keep-warm read beside the forward on the proof pack with an Engram, hc_fused off and on: 0 differing logits against it off in chunks of 1 ..= 6 rows and decode while the warm thread reads rows; a warm read written into the LRU moves them" {
    if (gt.skip()) return error.SkipZigTest;
    const store = engram_hook.engram.store;
    const pe = try eg.ProofEngram.init("warm", &reference.proof_tokens);
    defer pe.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const json = try pe.splice(a, reference.proof_config_json);
    for ([_]bool{ false, true }) |hc_fused| {
        engram_hook.warm_test = 0;
        const opened_off = open(json, pe, hc_fused, true);
        engram_hook.warm_test = null;
        const off = try opened_off;
        defer off.deinit();
        engram_hook.warm_test = 200;
        const opened = open(json, pe, hc_fused, true);
        engram_hook.warm_test = null;
        const on = try opened;
        defer on.deinit();
        const eo = gt.loaded(on).engram orelse return error.NoEngram;
        const ef = gt.loaded(off).engram orelse return error.NoEngram;
        try testing.expect(eo.store.warm != null and ef.store.warm == null);
        const arm = if (hc_fused) "hc_fused" else "switches off";
        const ro = try run(off, a);
        const w0 = eo.store.warmReads();
        const rn = try run(on, a);
        const warm = eo.store.warmReads() - w0;
        const differ = try pf.bitDiff(ro.logits, rn.logits);
        // the red check: one warm read with the fault set writes its row into every LRU slot; decode's rows then
        // come from those slots
        store.fault = .warm_clobber;
        const w1 = eo.store.warmReads();
        var tries: usize = 0;
        while (eo.store.warmReads() == w1 and tries < 2000) : (tries += 1) sleepMs(1);
        store.fault = .none;
        try testing.expect(eo.store.warmReads() > w1);
        var co: gt.Dense = .{};
        defer co.deinit();
        var cr: gt.Dense = .{};
        defer cr.deinit();
        var red: usize = 0;
        for (reference.proof_tokens, 0..) |t, i| {
            const lo = try off.forward(&co, &.{t}, @intCast(i));
            const ln = try on.forward(&cr, &.{t}, @intCast(i));
            red += try pf.bitDiff(lo, ln);
        }
        std.debug.print("hy4f engram warm forward {s}: chunks 1..6 + decode logits differ {d}/{d}; warm reads during the run {d}; red (a warm read into the LRU): decode logits differ {d}\n", .{ arm, differ, ro.logits.len, warm, red });
        try testing.expectEqual(@as(usize, 0), differ);
        try testing.expect(warm > 0);
        try testing.expect(red > 0);
    }
}

/// The prompt chunks of the `engram_pf` proof: every one a prompt chunk (more than `fused.max_rows`).
const pf_chunks = [_]usize{ 7, 8, 15 };

/// The whole prompt in one forward, then in `pf_chunks` on a fresh cache: the logits (in `a`) and the largest gap to
/// the reference.
fn runPrompt(p: *gt.Proof, a: std.mem.Allocator) !struct { whole: []f32, chunks: []f32, gap: f64 } {
    const toks = &reference.proof_tokens;
    var ca: gt.Dense = .{};
    defer ca.deinit();
    const whole = try a.dupe(f32, try p.forward(&ca, toks, 0));
    var gap = p.gap(whole, 0);
    var out: std.ArrayList(f32) = .empty;
    var cb: gt.Dense = .{};
    defer cb.deinit();
    var at: usize = 0;
    for (pf_chunks) |n| {
        const got = try p.forward(&cb, toks[at..][0..n], @intCast(at));
        gap = @max(gap, p.gap(got, at));
        try out.appendSlice(a, got);
        at += n;
    }
    return .{ .whole = whole, .chunks = out.items, .gap = gap };
}

// Bar: the module's doc.
test "hy4f gpu: engram pf: engram_pf through the forward on the proof pack with an Engram, hc_fused off and on, engram_gemv off and on: 0 differing logits against both switches off over the whole prompt and its chunks of 7, 8 and 15 rows; the epilogue's sums in another order move them" {
    if (gt.skip()) return error.SkipZigTest;
    // the state claimed (`kit.mlx_device.tf32Matmul`, the run's MLX_ENABLE_TF32) asserted against MLX's own matmul
    const tf32 = try eg.expectTf32State("pf forward");
    comptime var sum: usize = 0;
    inline for (pf_chunks) |n| sum += n;
    comptime std.debug.assert(sum == reference.proof_tokens.len);
    const pe = try eg.ProofEngram.init("fwdpf", &reference.proof_tokens);
    defer pe.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const json = try pe.splice(a, reference.proof_config_json);
    for ([_]bool{ false, true }) |hc_fused| {
        const off = try openSwitches(json, pe, hc_fused, false, false);
        defer off.deinit();
        try testing.expect(!gt.loaded(off).m.cfg.engram_pf);
        const ro = try runPrompt(off, a);
        for ([_]bool{ false, true }) |gemv| {
            const on = try openSwitches(json, pe, hc_fused, gemv, true);
            defer on.deinit();
            const eo = gt.loaded(on).engram orelse return error.NoEngram;
            try testing.expect(gt.loaded(on).m.cfg.engram_pf and eo.pf and (eo.w[0].kv != null) == gemv);
            const k0 = fused.launches.load(.monotonic);
            const p0 = fused.mlx_projections.load(.monotonic);
            const rn = try runPrompt(on, a);
            // one Engram layer: the prologue and epilogue, and MLX's projections, a forward
            const fwds = 1 + pf_chunks.len;
            try testing.expectEqual(2 * fwds, fused.launches.load(.monotonic) - k0);
            try testing.expectEqual(fwds, fused.mlx_projections.load(.monotonic) - p0);
            const whole_differ = try pf.bitDiff(ro.whole, rn.whole);
            const chunk_differ = try pf.bitDiff(ro.chunks, rn.chunks);
            // the red check: the epilogue reaches the logits
            var cr: gt.Dense = .{};
            defer cr.deinit();
            fused.fault = .epi_order;
            const lr = on.forward(&cr, &reference.proof_tokens, 0);
            fused.fault = .none;
            const red = try pf.bitDiff(ro.whole, try lr);
            const arm = if (hc_fused) "hc_fused" else "switches off";
            std.debug.print("hy4f engram pf forward {s} gemv={d} TF32={d}: whole prompt logits differ {d}/{d}; chunks 7, 8, 15 differ {d}/{d}; max |logit - float64| on {e} off {e} (bar {e}, held with TF32 off); red epilogue order: whole prompt logits differ {d}\n", .{ arm, @intFromBool(gemv), @intFromBool(tf32), whole_differ, ro.whole.len, chunk_differ, ro.chunks.len, rn.gap, ro.gap, gt.tol, red });
            try testing.expectEqual(@as(usize, 0), whole_differ);
            try testing.expectEqual(@as(usize, 0), chunk_differ);
            if (!tf32) try testing.expect(rn.gap <= gt.tol and ro.gap <= gt.tol);
            try testing.expect(red > 0);
        }
    }
}

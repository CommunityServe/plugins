//! Cross-tree digests: the six-layer proof pack (`pf_test.six_json`) loaded with the fused hyper-connections
//! (`Proof.open(json, true)`), a fixed set of options on it, and every logit of `pf_test.schedule` (a whole prompt, three
//! decode steps, the prompt in two chunks) folded into an FNV-1a digest of their f32 words, printed. Each option set
//! builds on the one before:
//! - cache reuse (`setCacheReuse`): the index cache, prefill reuse 3 and the router kit;
//! - index kernels (`setIndexKernels`): and the indexer kernels; also with the projections' inputs in bf16
//!   (`Model.act`, a bf16 pack's: the fixture is f32);
//! - sparse attention (`setSparseAttention`): and cadence 1 and the sparse attention route;
//! - sparse core (`setSparseCore`): and the sparse core on one kernel per layer kind.
//! The same file runs in another tree; the printed digests must match. The host-paced selection and the one-pass
//! hyper-connections are proved bit for bit against their switch-off logits on the sparse-core options here too.

const std = @import("std");
const gt = @import("gpu_tests.zig");
const pf_test = @import("pf_test.zig");
const pf_reuse = @import("pf_reuse.zig");

const gpa = std.heap.c_allocator;
const testing = std.testing;

/// The index cache (with the fixture's few groups kept, as the idxcache proofs do), prefill reuse 3 and the router kit
/// on a loaded proof pack (the fused hyper-connections are the load's: `Proof.open(json, true)`).
pub fn setCacheReuse(p: *gt.Proof) void {
    const m = &gt.loaded(p).m;
    m.cfg.idx_cache = true;
    m.idx_pool_groups = 1;
    m.cfg.sw = .{ .reuse = 3, .router_kit = true };
}

/// `setCacheReuse`'s options and the indexer kernels.
pub fn setIndexKernels(p: *gt.Proof) void {
    setCacheReuse(p);
    gt.loaded(p).m.idx_kernels = true;
}

/// `setIndexKernels`' options, cadence 1 and the sparse attention route.
pub fn setSparseAttention(p: *gt.Proof) void {
    setIndexKernels(p);
    const m = &gt.loaded(p).m;
    m.cfg.sw.cadence = 1;
    m.attn_sparse = true;
}

/// `setSparseAttention`'s options and the prompt route's sparse core on one kernel per layer kind (`Model.sparse_sk`).
pub fn setSparseCore(p: *gt.Proof) void {
    setSparseAttention(p);
    gt.loaded(p).m.sparse_sk = true;
}

/// FNV-1a over the f32 words of `x`.
pub fn digest(x: []const f32) u64 {
    var h: u64 = 0xcbf29ce484222325;
    for (x) |v| {
        const w: u32 = @bitCast(v);
        for (0..4) |i| {
            h ^= (w >> @intCast(8 * i)) & 0xff;
            h *%= 0x100000001b3;
        }
    }
    return h;
}

test "hy4f gpu: digest: cache reuse and index kernels: the logits over the six-layer schedule with the fused hyper-connections, the index cache, prefill reuse 3 and the router kit, then with the indexer kernels as well (f32 and bf16 rows), as digests to compare across trees" {
    if (gt.skip()) return error.SkipZigTest;
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    const p = try gt.Proof.open(pf_test.six_json, true);
    defer p.deinit();
    setCacheReuse(p);
    const reuse = try pf_test.schedule(p);
    defer gpa.free(reuse);
    std.debug.print("hy4f digest cache reuse: fnv={x:0>16} logits={d}\n", .{ digest(reuse), reuse.len });
    setIndexKernels(p);
    defer gt.loaded(p).m.idx_kernels = false;
    const kernels = try pf_test.schedule(p);
    defer gpa.free(kernels);
    std.debug.print("hy4f digest index kernels: fnv={x:0>16} logits={d}\n", .{ digest(kernels), kernels.len });
    const m = &gt.loaded(p).m;
    const act = m.act;
    m.act = .bfloat16;
    defer m.act = act;
    const b16 = try pf_test.schedule(p);
    defer gpa.free(b16);
    std.debug.print("hy4f digest index kernels bf16: fnv={x:0>16} logits={d}\n", .{ digest(b16), b16.len });
}

test "hy4f gpu: digest: sparse attention: the logits over the six-layer schedule with the index-kernel options, cadence 1 and the sparse attention route, as a digest to compare across trees" {
    if (gt.skip()) return error.SkipZigTest;
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    const p = try gt.Proof.open(pf_test.six_json, true);
    defer p.deinit();
    setSparseAttention(p);
    const got = try pf_test.schedule(p);
    defer gpa.free(got);
    std.debug.print("hy4f digest sparse attention: fnv={x:0>16} logits={d}\n", .{ digest(got), got.len });
}

test "hy4f gpu: digest: sparse core: the logits over the six-layer schedule with the sparse-attention options and the sparse core on one kernel per layer kind, as a digest to compare across trees" {
    if (gt.skip()) return error.SkipZigTest;
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    const p = try gt.Proof.open(pf_test.six_json, true);
    defer p.deinit();
    setSparseCore(p);
    const got = try pf_test.schedule(p);
    defer gpa.free(got);
    std.debug.print("hy4f digest sparse core: fnv={x:0>16} logits={d}\n", .{ digest(got), got.len });
}

// Bar (`Model.pf_host`, exact): on the sparse-core options the schedule's logits with the host-paced selection are the
// switch-off logits bit for bit (so the sparse-core digest), with the selection in one piece (the proofs' default
// budget) and in many (a budget of 6 rows a piece: the pieces handed to the GPU one ahead of the host's wait), and
// (TF32 off) within the float64 reference's bar. Engaged: the top-k and one-pass logits ran on every selection, the
// pieces were handed over where there are several. Red check: the kernel's own-group drop
// (`sparse_fault = .no_own_group`) moves the logits.
// pfsel: with many pieces, selection depths (`Switches.sel_depth`) 2, 4 and 8 give depth 1's logits bit for bit, with
// fewer host waits than depth 1 at the same hand-overs; the red check moves the logits at each depth.
test "hy4f gpu: idxsel pf host: the sparse-core options' logits with the host-paced selection equal it off bit for bit over the six-layer schedule, one selection piece and many (pfsel: at selection depths 2, 4 and 8 too)" {
    if (gt.skip()) return error.SkipZigTest;
    const model = @import("model.zig");
    const config = @import("../config.zig");
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    const p = try gt.Proof.open(pf_test.six_json, true);
    defer p.deinit();
    setSparseCore(p);
    const m = &gt.loaded(p).m;
    defer {
        m.pf_host = false;
        m.sparse_fault = .none;
        m.attn_piece_bytes = config.attn_piece_bytes;
        m.cfg.sw.sel_depth = 1;
    }
    try testing.expectEqual(@as(u8, 1), m.cfg.sw.sel_depth);
    const budgets = [_]u64{ m.attn_piece_bytes, 3 * 31 * 4 * 4 };
    for (budgets, 0..) |budget, bi| {
        const what = if (bi == 0) "one piece" else "many pieces";
        m.attn_piece_bytes = budget;
        m.pf_host = false;
        const off = try pf_test.schedule(p);
        defer gpa.free(off);
        m.pf_host = true;
        model.pf_host_stats = .{};
        const on = try pf_test.schedule(p);
        defer gpa.free(on);
        const st = model.pf_host_stats;
        m.sparse_fault = .no_own_group;
        const red = try pf_test.schedule(p);
        defer gpa.free(red);
        m.sparse_fault = .none;
        const d = try pf_test.bitDiff(off, on);
        const rd = try pf_test.bitDiff(on, red);
        std.debug.print("hy4f digest host selection {s}: fnv={x:0>16} (off {x:0>16}) logits={d} differ={d} topk={d} headsum={d} handed_over={d} red_no_own_group_differ={d}\n", .{ what, digest(on), digest(off), on.len, d, st.topk, st.headsum, st.commits, rd });
        try testing.expectEqual(@as(usize, 0), d);
        // the float64 bar holds with TF32 off (the gpu-test-tf32 run's other forwards print theirs past it)
        if (!gt.tf32Run()) try pf_test.expectReference(p, on, "pf host");
        try testing.expect(st.topk > 0 and st.headsum == st.topk);
        if (bi == 0) try testing.expectEqual(@as(u64, 0), st.commits) else try testing.expect(st.commits > 0);
        try testing.expect(rd > 0);
        if (bi == 0) continue;
        // pfsel: the host waits for the piece `depth` before, the same kernels in the same order
        for ([_]u8{ 2, 4, 8 }) |depth| {
            m.cfg.sw.sel_depth = depth;
            model.pf_host_stats = .{};
            const deep = try pf_test.schedule(p);
            defer gpa.free(deep);
            const sd = model.pf_host_stats;
            m.sparse_fault = .no_own_group;
            const dred = try pf_test.schedule(p);
            defer gpa.free(dred);
            m.sparse_fault = .none;
            m.cfg.sw.sel_depth = 1;
            const dd = try pf_test.bitDiff(on, deep);
            const doff = try pf_test.bitDiff(off, deep);
            const drd = try pf_test.bitDiff(deep, dred);
            std.debug.print("hy4f digest host selection many pieces, pfsel depth {d}: fnv={x:0>16} logits={d} differ_from_depth_1={d} differ_from_off={d} handed_over={d} waits={d} (depth 1: {d}) overlapped={d} running_max={d} red_no_own_group_differ={d}\n", .{ depth, digest(deep), deep.len, dd, doff, sd.commits, sd.waits, st.waits, sd.overlapped, sd.running_max, drd });
            try testing.expectEqual(@as(usize, 0), dd);
            try testing.expectEqual(@as(usize, 0), doff);
            try testing.expectEqual(st.commits, sd.commits);
            try testing.expect(sd.waits < st.waits);
            try testing.expect(sd.running_max <= depth);
            try testing.expect(drd > 0);
        }
    }
}

// Bar (`Model.hc_onepass`, exact) on the host-selection options (the sparse-core options and `Model.pf_host`): every
// logit with the one-pass hyper-connections is the switch-off logit bit for bit, (1) over the six-layer schedule (the
// whole prompt, decode, the prompt in 9 + 21 rows) at the default mixes threshold (512 rows: no forward of the
// schedule takes the dispatch) and with it at 1 row (the prompts' mixes on their kernel: the 30- and 21-row prompts
// take it, the 9-row chunk and decode keep `hc.pre`), and (2) over a served-like schedule at the default threshold:
// 256-row prompt pieces (the separate hyper-connection kernels), a 3,328-row piece (the dispatch) and three decode
// rows. The switch-off digest is the host-selection arm's. Engaged: the launches ran where the dispatch serves and
// nowhere else. Red check: the uniform comb (`hc.fault = .comb`) moves the dispatch's logits.
test "hy4f gpu: hc onepass: the host-selection options with the one-pass hyper-connections equal them off bit for bit over the six-layer schedule and a served-like 256 + 256 + 3,328-row schedule" {
    if (gt.skip()) return error.SkipZigTest;
    const hc = @import("hc.zig");
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    const p = try gt.Proof.open(pf_test.six_json, true);
    defer p.deinit();
    setSparseCore(p);
    const m = &gt.loaded(p).m;
    m.pf_host = true;
    defer {
        m.pf_host = false;
        m.hc_onepass = false;
        hc.fault = .none;
    }
    const keep_min = hc.mixes_min_rows;
    defer hc.mixes_min_rows = keep_min;
    for ([_]c_int{ keep_min, 1 }) |mm| {
        hc.mixes_min_rows = mm;
        m.hc_onepass = false;
        const off = try pf_test.schedule(p);
        defer gpa.free(off);
        m.hc_onepass = true;
        const r0 = hc.onepass_runs;
        const on = try pf_test.schedule(p);
        defer gpa.free(on);
        const runs = hc.onepass_runs - r0;
        const d = try pf_test.bitDiff(off, on);
        std.debug.print("hy4f digest hc onepass six-layer mixes_min_rows={d}: off fnv={x:0>16} on fnv={x:0>16}: {d} of {d} logits differ, {d} onepass launches\n", .{ mm, digest(off), digest(on), d, on.len, runs });
        try testing.expectEqual(@as(usize, 0), d);
        if (mm == keep_min) try testing.expectEqual(@as(u64, 0), runs) else try testing.expect(runs > 0);
        if (mm == 1) {
            hc.fault = .comb;
            const red = try pf_test.schedule(p);
            defer gpa.free(red);
            hc.fault = .none;
            const rd = try pf_test.bitDiff(on, red);
            std.debug.print("hy4f digest hc onepass red, uniform comb: {d} of {d} logits move\n", .{ rd, on.len });
            try testing.expect(rd > 0);
        }
    }
    // the served-like schedule at the default threshold
    hc.mixes_min_rows = keep_min;
    const toks = try gpa.alloc(u32, 3840 + 3);
    defer gpa.free(toks);
    var rng = std.Random.DefaultPrng.init(77);
    for (toks) |*t| t.* = rng.random().uintLessThan(u32, 256);
    toks[0] = 257;
    const pieces = [_][2]u32{ .{ 0, 256 }, .{ 256, 512 }, .{ 512, 3840 }, .{ 3840, 3841 }, .{ 3841, 3842 }, .{ 3842, 3843 } };
    var outs: [2]std.ArrayList(f32) = .{ .empty, .empty };
    defer for (&outs) |*o| o.deinit(gpa);
    var runs: [2]u64 = undefined;
    for (0..2) |arm| {
        m.hc_onepass = arm == 1;
        const r0 = hc.onepass_runs;
        var cache: gt.Dense = .{};
        defer cache.deinit();
        for (pieces) |pc| {
            const before = hc.onepass_runs;
            try outs[arm].appendSlice(gpa, try p.forward(&cache, toks[pc[0]..pc[1]], pc[0]));
            const n = hc.onepass_runs - before;
            // the dispatch runs on the 3,328-row piece alone
            if (arm == 1) {
                if (pc[1] - pc[0] >= @as(u32, @intCast(keep_min))) try testing.expect(n > 0) else try testing.expectEqual(@as(u64, 0), n);
            }
        }
        runs[arm] = hc.onepass_runs - r0;
    }
    const sd = try pf_test.bitDiff(outs[0].items, outs[1].items);
    std.debug.print("hy4f digest hc onepass served-like 256 + 256 + 3328 + 3 decode: off fnv={x:0>16} on fnv={x:0>16}: {d} of {d} logits differ, {d} onepass launches\n", .{ digest(outs[0].items), digest(outs[1].items), sd, outs[1].items.len, runs[1] });
    try testing.expectEqual(@as(usize, 0), sd);
    try testing.expect(runs[1] > 0 and runs[0] == 0);
}

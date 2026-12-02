//! The sparse attention route on the prompt pass's options (the fused hyper-connections, `Config.idx_cache`,
//! `Switches.reuse` 3, `Switches.router_kit`, `Switches.cadence` 1, `Model.idx_kernels`) on the six-layer proof pack,
//! over `pf_test.schedule` (a whole prompt, three decode steps, the prompt in two chunks):
//! - the sparse route off: the float64 bar, and the logits as a digest (`digest_test.digest`) to compare across
//!   builds;
//! - `Model.attn_sparse`: within the float64 bar, its logits against the route-off arm counted (its exactness class),
//!   engaged where a planted fault in its own path moves the logits.

const std = @import("std");
const gt = @import("gpu_tests.zig");
const pf_test = @import("pf_test.zig");
const pf_reuse = @import("pf_reuse.zig");
const reference = @import("reference.zig");
const digest_test = @import("digest_test.zig");

const testing = std.testing;
const gpa = std.heap.c_allocator;

/// The rows of a schedule's logits the reference has (the whole prompt's and the two chunks'): the largest gap
/// (`Proof.gap`).
fn referenceGap(p: *const gt.Proof, logits: []const f32) f64 {
    const v = p.want[0].len;
    const n = reference.proof_tokens.len;
    const chunks = (n + 3) * v;
    return @max(p.gap(logits[0 .. n * v], 0), p.gap(logits[chunks..][0 .. n * v], 0));
}

/// The prompt pass's options on a loaded six-layer pack (opened with the fused hyper-connections): the indexer cache
/// (the fixture's few groups: some kept), reuse 3, the router kit, cadence 1 and the selection kernels.
fn promptPassOptions(p: *gt.Proof) void {
    const m = &gt.loaded(p).m;
    m.cfg.idx_cache = true;
    m.idx_pool_groups = 1;
    m.cfg.sw = .{ .reuse = 3, .router_kit = true, .cadence = 1 };
    m.idx_kernels = true;
}

test "hy4f gpu: attn on the prompt pass's options: the sparse route off within the float64 bar; attn_sparse within the float64 bar, its bits against the route-off arm counted" {
    if (gt.skip()) return error.SkipZigTest;
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    const p = try gt.Proof.open(pf_test.six_json, true);
    defer p.deinit();
    promptPassOptions(p);
    const m = &gt.loaded(p).m;
    try testing.expect(m.hc_fused and m.idx_kernels and !m.attn_sparse);
    defer {
        m.attn_sparse = false;
        m.sparse_fault = .none;
        m.idx_kernels = false;
    }
    const base = try pf_test.schedule(p);
    defer gpa.free(base);
    const g0 = referenceGap(p, base);
    std.debug.print("hy4f attn arm=off fnv={x:0>16} gap={e} bar={e}\n", .{ digest_test.digest(base), g0, gt.tol });
    try testing.expect(g0 <= gt.tol);
    m.attn_sparse = true;
    const got = try pf_test.schedule(p);
    defer gpa.free(got);
    const g = referenceGap(p, got);
    const d = try pf_test.bitDiff(base, got);
    var dmax: f64 = 0;
    for (base, got) |x, y| dmax = @max(dmax, @abs(@as(f64, x) - y));
    // engaged: a planted fault in the route's own path moves its logits
    m.sparse_fault = .no_sink;
    const r = try pf_test.schedule(p);
    defer gpa.free(r);
    m.sparse_fault = .none;
    const red_sparse = try pf_test.bitDiff(got, r);
    std.debug.print("hy4f attn arm=sparse gap={e} bar={e} differ_from_off={d}/{d} max_diff={e} red_sparse_no_sink={d}\n", .{ g, gt.tol, d, base.len, dmax, red_sparse });
    try testing.expect(g <= gt.tol);
    try testing.expect(red_sparse > 0);
    m.attn_sparse = false;
}

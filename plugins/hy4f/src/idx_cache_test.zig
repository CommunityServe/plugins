//! The kept indexer keys' exactness proofs (`Config.idx_cache`, `Config.idx_pooli`) on the Metal device. The kept
//! group keys (`model.cachedGroupKeys`) are held to the option-off path (`model.groupKeys`, every group pooled afresh)
//! bit for bit:
//! 1. at Hy4's indexer geometry (the pack's config: 128 dims, ratio 4, rope 64 at theta 1e7) over a 17.5K-token
//!    schedule of prompt chunks, decode steps, a verify rolled back to two of its five rows, and a restore that leaves
//!    the state ahead of the cache;
//! 2. through the plugin's forward on the proof pack: the logits and every indexed layer's kept keys with the option
//!    on equal the option off at each forward, across chunks, the threshold, decode, a rolled-back verify and two cuts;
//! 3. the kept keys written in place (`Config.idx_pooli`) over (1.)'s schedule: the served state's words, the buffer's
//!    address unmoved.
//! Red checks: a stale group the guard is not told of and a rope one group off (1); a state kept from another
//! sequence (2); a held reference that moves the buffer, the written-groups guard off (3). `gpu-test` runs these twice:
//! TF32 off (its default run) and on (`MLX_ENABLE_TF32=1`, the engine's default).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const config = @import("../config.zig");
const model = @import("model.zig");
const reference = @import("reference.zig");
const gt = @import("gpu_tests.zig");

const testing = std.testing;
const gpa = std.heap.c_allocator;
const Array = ops.Array;

/// TF32 as this process runs it: off unless the run set it (as `gpu_tests.Proof.init` leaves it).
fn tf32() ![]const u8 {
    try gt.tf32Default("idxcache");
    return if (gt.tf32Run()) "on" else "off";
}

fn stream() ops.Stream {
    return mlx.gpuStream();
}

/// The elements of `x` and `y` whose f32 bits differ; the shapes must match.
fn bitDiff(x: Array, y: Array) !usize {
    if (!std.mem.eql(c_int, ops.shape(x), ops.shape(y))) return error.ShapeMismatch;
    var g = ops.Graph.init(gpa, stream());
    defer g.deinit();
    const cx = try g.contiguous(x);
    const cy = try g.contiguous(y);
    try ops.evalMany(&.{ cx, cy });
    const n = mlx.mlx_array_size(cx);
    const dx = (mlx.mlx_array_data_float32(cx) orelse return error.NoData)[0..n];
    const dy = (mlx.mlx_array_data_float32(cy) orelse return error.NoData)[0..n];
    var bad: usize = 0;
    for (dx, dy) |a, b| bad += @intFromBool(@as(u32, @bitCast(a)) != @as(u32, @bitCast(b)));
    return bad;
}

fn fill(v: []f32, seed: u64, scale: f32, center: f32) void {
    var r = std.Random.DefaultPrng.init(seed);
    for (v) |*x| x.* = center + scale * (r.random().float(f32) * 2 - 1);
}

fn packConfig() !config.Config {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = config.pack_config }} };
    const dir = mem.packDir();
    var p: abi.Parsed = .{};
    if (!config.parse(&dir, abi.Str.of(config.pack_config), .{}, null, true, &p).isOk()) return error.ParseRefused;
    defer config.freeParsed(&p);
    return config.of(&p).*;
}

/// One indexed layer's token keys and kept state at Hy4's geometry, driven forward by forward.
const Keys = struct {
    c: *const config.Config,
    ix: *const model.Indexer,
    rows: []f32,
    d: *gt.Dense,
    hd: usize,
    forwards: u32 = 0,
    elems: usize = 0,
    bad: usize = 0,

    /// A forward whose keys run `p0 .. t` (`p0` as the guard is told it): the kept keys against a whole recompute.
    /// Returns the elements that differ.
    fn run(k: *Keys, p0: u32, t: u32) !usize {
        var g = ops.Graph.init(gpa, stream());
        defer g.deinit();
        const tks = try g.fromSlice(f32, k.rows[0 .. t * k.hd], &.{ @intCast(t), @intCast(k.hd) });
        try ops.eval(tks);
        const got = try model.cachedGroupKeys(k.c, &g, k.ix, &gt.DenseOps.table, k.d, 0, tks, 0, @intCast(p0), model.pool_min_groups);
        try ops.eval(got);
        const want = try model.groupKeys(k.c, &g, k.ix, tks);
        try ops.eval(want);
        if (ops.shape(got)[0] != @as(c_int, @intCast(t / k.c.idx_ratio))) return error.KeptGroupCount;
        return bitDiff(got, want);
    }

    /// `run` as an honest forward of rows `p0 .. t`, tallied.
    fn step(k: *Keys, p0: u32, t: u32) !void {
        const b = try k.run(p0, t);
        k.forwards += 1;
        k.elems += (t / k.c.idx_ratio) * k.hd;
        k.bad += b;
    }
};

test "hy4f gpu: idxcache: the kept group keys at Hy4's geometry equal a whole recompute bit for bit over 17.5K tokens of chunks, decode, a rolled-back verify and a restore" {
    if (gt.skip()) return error.SkipZigTest;
    const mode = try tf32();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const c = try packConfig();
    const hd: usize = c.idx_head_dim;
    const r: usize = c.idx_ratio;
    try testing.expectEqual(@as(usize, 128), hd);
    try testing.expectEqual(@as(usize, 4), r);
    var g = ops.Graph.init(gpa, stream());
    defer g.deinit();
    const w = try a.alloc(f32, 2 * hd * hd + r * hd + hd);
    fill(w[0 .. 2 * hd * hd], 1, 0.15, 0);
    fill(w[2 * hd * hd ..][0 .. r * hd], 2, 1.0, 0);
    fill(w[2 * hd * hd + r * hd ..], 3, 0.3, 1.0);
    const ix: model.Indexer = .{
        .q = .{},
        .hw = .{},
        .tk = .{},
        .tk_norm = .{},
        .kv = try g.fromSlice(f32, w[0 .. hd * hd], &.{ @intCast(hd), @intCast(hd) }),
        .kg = try g.fromSlice(f32, w[hd * hd .. 2 * hd * hd], &.{ @intCast(hd), @intCast(hd) }),
        .ape = try g.fromSlice(f32, w[2 * hd * hd ..][0 .. r * hd], &.{ @intCast(r), @intCast(hd) }),
        .key_norm = try g.fromSlice(f32, w[2 * hd * hd + r * hd ..], &.{@intCast(hd)}),
    };
    const cap: usize = 17_600;
    // the token keys are RMS-normed in the model: about unit scale
    const rows = try a.alloc(f32, cap * hd);
    fill(rows, 11, 1.7, 0);
    var d: gt.Dense = .{};
    defer d.deinit();
    var k: Keys = .{ .c = &c, .ix = &ix, .rows = rows, .d = &d, .hd = hd };

    // the prompt in 2048-row chunks (the first, at the threshold, reads no keys), its last chunk 1105 rows
    var p0: u32 = 2048;
    while (p0 < 16384) : (p0 += 2048) try k.step(p0, p0 + 2048);
    try k.step(16384, 17489);
    // decode
    var t: u32 = 17489;
    for (0..40) |_| {
        try k.step(t, t + 1);
        t += 1;
    }
    // a verify of 5 rows with 2 accepted: the next forward starts at the cut, over new rows
    fill(rows[t * hd .. (t + 5) * hd], 12, 1.7, 0);
    try k.step(t, t + 5);
    t += 2;
    fill(rows[t * hd ..], 13, 1.7, 0);
    for (0..20) |_| {
        try k.step(t, t + 1);
        t += 1;
    }
    // a restore at 9001 that leaves the state ahead, another continuation from there
    t = 9001;
    fill(rows[t * hd ..], 14, 1.7, 0);
    try k.step(t, t + 2048);
    t += 2048;
    for (0..20) |_| {
        try k.step(t, t + 1);
        t += 1;
    }
    while (t % 4 != 0) : (t += 1) try k.step(t, t + 1);

    // red: a verify of 5 rows at a group's start rolled back to 1; a forward of 3 new rows told it starts at t + 5
    // (no cut) reuses the group over the rejected rows; told the truth, the same forward is exact
    fill(rows[t * hd .. (t + 5) * hd], 15, 1.7, 0);
    try k.step(t, t + 5);
    fill(rows[(t + 1) * hd ..], 16, 1.7, 0);
    const stale = try k.run(t + 5, t + 4);
    try k.step(t + 1, t + 4);
    t += 4;
    // red: the last 64 groups pooled with their rope one group off
    const groups: c_int = @intCast(t / r);
    const lo = groups - model.pool_min_groups;
    const tks = try g.fromSlice(f32, rows[0 .. t * hd], &.{ @intCast(t), @intCast(hd) });
    const off_by_one = try model.groupKeysAt(&c, &g, &ix, try g.sliceAxis(tks, 0, lo * 4, groups * 4), lo + 1);
    const want = try g.sliceAxis(try model.groupKeys(&c, &g, &ix, tks), 0, lo, groups);
    const rope_bad = try bitDiff(off_by_one, want);

    std.debug.print("hy4f gpu: idxcache keys (TF32 {s}): {d} forwards up to {d} tokens, {d} of {d} kept key values differ from a whole recompute\n", .{ mode, k.forwards, 17_531, k.bad, k.elems });
    std.debug.print("hy4f gpu: idxcache keys red (TF32 {s}): a stale group the guard is not told of: {d} values differ; the rope one group off: {d} of {d} differ\n", .{ mode, stale, rope_bad, @as(usize, @intCast(groups - lo)) * hd });
    try testing.expectEqual(@as(usize, 0), k.bad);
    try testing.expect(stale > 0);
    try testing.expect(rope_bad > 0);
}

/// The proof pack's forward twice per step, the option off and on, each on its own cache.
const Twin = struct {
    p: *gt.Proof,
    m: *model.Model,
    off: *gt.Dense,
    on: *gt.Dense,
    forwards: u32 = 0,
    logits: usize = 0,
    logit_bad: usize = 0,
    key_checks: u32 = 0,
    key_bad: usize = 0,
    misplaced: u32 = 0,

    fn fwd(w: *Twin, toks: []const u32, pos: u32) !void {
        w.m.cfg.idx_cache = false;
        const a = try w.p.forward(w.off, toks, pos);
        w.m.cfg.idx_cache = true;
        const b = try w.p.forward(w.on, toks, pos);
        w.forwards += 1;
        w.logits += a.len;
        for (a, b) |x, y| w.logit_bad += @intFromBool(@as(u32, @bitCast(x)) != @as(u32, @bitCast(y)));
        const end: u32 = pos + @as(u32, @intCast(toks.len));
        var g = ops.Graph.init(gpa, stream());
        defer g.deinit();
        for (w.m.layers, 0..) |*ly, l| {
            if (!ly.indexed) continue;
            const st = w.on.ssm[l];
            // a forward past the threshold keeps one key per complete group; one below it keeps none
            if (end <= w.m.cfg.candidate()) {
                w.misplaced += @intFromBool(st.ctx != null);
                continue;
            }
            if (st.ctx == null) {
                w.misplaced += 1;
                continue;
            }
            const tks = try g.reshape(.{ .ctx = w.on.v[l].ctx }, &.{ @intCast(end), -1 });
            w.key_bad += try bitDiff(.{ .ctx = st.ctx }, try model.groupKeys(&w.m.cfg, &g, &ly.attn.indexer.?, tks));
            w.key_checks += 1;
        }
    }

    fn cut(w: *Twin, n: u32) !void {
        const s: abi.Stream = .{ .ctx = stream().ctx };
        try w.off.truncate(n, s);
        try w.on.truncate(n, s);
    }
};

test "hy4f gpu: idxcache: the forward's logits and kept keys with idx_cache on equal it off bit for bit across chunks, decode, a rolled-back verify and cuts" {
    if (gt.skip()) return error.SkipZigTest;
    const mode = try tf32();
    const p = try gt.Proof.init();
    defer p.deinit();
    const m = &gt.loaded(p).m;
    defer m.cfg.idx_cache = false;
    // the fixture's groups are few: pool the fewest the rule allows, so the kept prefix is exercised
    m.idx_pool_groups = 1;
    const toks = &reference.proof_tokens;
    {
        var off: gt.Dense = .{};
        defer off.deinit();
        var on: gt.Dense = .{};
        defer on.deinit();
        var w: Twin = .{ .p = p, .m = m, .off = &off, .on = &on };
        try w.fwd(toks[0..9], 0); // below the threshold of 12
        try w.fwd(toks[9..17], 9); // past it: 4 groups kept
        try w.fwd(toks[17..18], 17);
        // a verify of 5 rows at 18, its first accepted: group 4 (16..19) was pooled over a rejected draft
        try w.fwd(&.{ toks[18], 1, 2, 3, 4 }, 18);
        try w.cut(19);
        for (19..24) |i| try w.fwd(toks[i .. i + 1], @intCast(i));
        // a restore at 14: the state is ahead of the cache
        try w.cut(14);
        try w.fwd(toks[14..26], 14);
        // a cut below the threshold, a forward there, then past it again
        try w.cut(10);
        try w.fwd(toks[10..11], 10);
        try w.fwd(toks[11..30], 11);
        try w.fwd(&.{ 72, 101 }, 30);
        try w.fwd(&.{108}, 32);
        std.debug.print("hy4f gpu: idxcache forward (TF32 {s}): {d} forwards, {d} of {d} logits differ on vs off; {d} kept-key checks, {d} values differ from a recompute; {d} states misplaced\n", .{ mode, w.forwards, w.logit_bad, w.logits, w.key_checks, w.key_bad, w.misplaced });
        try testing.expectEqual(@as(usize, 0), w.logit_bad);
        try testing.expectEqual(@as(usize, 0), w.key_bad);
        try testing.expectEqual(@as(u32, 0), w.misplaced);
        try testing.expect(w.key_checks >= 20);
    }
    // red: the kept state of another sequence (the first 20 tokens reversed) planted at 20 moves the logits
    var off: gt.Dense = .{};
    defer off.deinit();
    var on: gt.Dense = .{};
    defer on.deinit();
    var other: gt.Dense = .{};
    defer other.deinit();
    var w: Twin = .{ .p = p, .m = m, .off = &off, .on = &on };
    try w.fwd(toks[0..20], 0);
    var rev: [20]u32 = undefined;
    for (&rev, 0..) |*x, i| x.* = toks[19 - i];
    m.cfg.idx_cache = true;
    _ = try p.forward(&other, &rev, 0);
    for (m.layers, 0..) |*ly, l| {
        if (!ly.indexed) continue;
        _ = mlx.mlx_array_free(on.ssm[l]);
        on.ssm[l] = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&on.ssm[l], other.ssm[l]);
    }
    w.logit_bad = 0;
    w.key_bad = 0;
    for (20..30) |i| try w.fwd(toks[i .. i + 1], @intCast(i));
    std.debug.print("hy4f gpu: idxcache forward red (TF32 {s}): another sequence's kept keys over 10 decode steps: {d} logits and {d} key values differ\n", .{ mode, w.logit_bad, w.key_bad });
    try testing.expect(w.logit_bad > 0);
    try testing.expect(w.key_bad > 0);
}

// ── `Config.idx_pooli` (idxpooli): the kept group keys written in place ──

/// The data address of a cache state (evaluated), 0 where none.
fn stateAddr(st: mlx.mlx_array) usize {
    if (st.ctx == null) return 0;
    return @intFromPtr(mlx.mlx_array_data_float32(st) orelse return 0);
}

// The written-groups record is keyed to the buffer the grow step makes, never inferred from an address. At Hy4's indexer
// geometry: a kept buffer written by an in-place forward (1,024 groups at 4,096 tokens), freed (the slot's state dropped
// with MLX's cache holding the buffer alone), then grown again at the same rows: MLX hands the new buffer the freed
// one's address, and the new buffer counts as written to none, so the forward re-pools every group into it. Without
// the grow step's own record the reused address reads as the freed buffer's 1,024 groups written.
test "hy4f gpu: idxcache idxpooli regrow: a grown buffer at a freed buffer's address counts as written to none" {
    if (gt.skip()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const c = try packConfig();
    const hd: usize = c.idx_head_dim;
    const r: usize = c.idx_ratio;
    var g = ops.Graph.init(gpa, stream());
    defer g.deinit();
    const w = try a.alloc(f32, 2 * hd * hd + r * hd + hd);
    fill(w[0 .. 2 * hd * hd], 1, 0.15, 0);
    fill(w[2 * hd * hd ..][0 .. r * hd], 2, 1.0, 0);
    fill(w[2 * hd * hd + r * hd ..], 3, 0.3, 1.0);
    const ix: model.Indexer = .{
        .q = .{},
        .hw = .{},
        .tk = .{},
        .tk_norm = .{},
        .kv = try g.fromSlice(f32, w[0 .. hd * hd], &.{ @intCast(hd), @intCast(hd) }),
        .kg = try g.fromSlice(f32, w[hd * hd .. 2 * hd * hd], &.{ @intCast(hd), @intCast(hd) }),
        .ape = try g.fromSlice(f32, w[2 * hd * hd ..][0 .. r * hd], &.{ @intCast(r), @intCast(hd) }),
        .key_norm = try g.fromSlice(f32, w[2 * hd * hd + r * hd ..], &.{@intCast(hd)}),
    };
    const t: u32 = 4096;
    const rows = try a.alloc(f32, t * hd);
    fill(rows, 11, 1.7, 0);
    var cache: gt.Dense = .{};
    defer cache.deinit();
    const ops_t = &gt.DenseOps.table;
    // grow, then an in-place forward writes every group: the record says 1,024 groups written
    try model.growGroupKeysLayer(&c, stream(), ops_t, &cache, 0, t);
    {
        var gg = ops.Graph.init(gpa, stream());
        defer gg.deinit();
        const tks = try gg.fromSlice(f32, rows, &.{ @intCast(t), @intCast(hd) });
        const got = try model.cachedGroupKeysInPlace(&c, &gg, &ix, ops_t, &cache, 0, tks, 0, 0, model.pool_min_groups);
        try ops.evalMany(&.{got.keys});
    }
    const st0: Array = .{ .ctx = cache.ssm[0].ctx };
    const addr0 = stateAddr(cache.ssm[0]);
    try testing.expectEqual(@as(c_int, 1024), model.pooliWritten(&cache, 0, st0));
    // the state dropped: its buffer, freed, is the only one in MLX's cache (the stream synchronized first, so no
    // completed command buffer still holds it, and again after, so its release has run)
    _ = mlx.mlx_synchronize(stream());
    _ = mlx.mlx_clear_cache();
    try testing.expect(ops_t.set_state(&cache, 0, .ssm, .{}).isOk());
    _ = mlx.mlx_synchronize(stream());
    // grown again at the same rows: MLX reuses the freed buffer
    try model.growGroupKeysLayer(&c, stream(), ops_t, &cache, 0, t);
    const st1: Array = .{ .ctx = cache.ssm[0].ctx };
    const addr1 = stateAddr(cache.ssm[0]);
    const written = model.pooliWritten(&cache, 0, st1);
    std.debug.print("hy4f gpu: idxcache idxpooli regrow: the written buffer at 0x{x} (1,024 groups), the grown one at 0x{x} (the freed address reused: {any}): written {d}\n", .{ addr0, addr1, addr0 == addr1, written });
    try testing.expect(addr0 != 0 and addr1 == addr0);
    try testing.expectEqual(@as(c_int, 0), written);
}

// Bar (`Config.idx_pooli`), at Hy4's geometry over the idxcache sequence (17.5K tokens of 2048-row chunks, 40 decode steps,
// a 5-row verify with 2 accepted, a restore at 9001 that leaves the buffer ahead, decode across group boundaries), with
// `Config.idx_poolf` off (the re-pool by MLX ops) and on (its fresh-groups launch, TF32 on): beside the served kept state
// (`model.cachedGroupKeys` on its own cache), the in-place buffer's first G rows give the served state's words and a whole
// recompute's at every forward; donation identity: across every forward that kept the buffer's capacity, its data
// address did not move (MLX's slice update took it over). Red: an extra reference held on the buffer before each update
// (MLX cannot donate it, so the update copies it) moves the address at every update. Guard: a forward told it starts
// past what the buffer holds written re-pools from the written groups (the served words); red: the guard off reads the
// unwritten rows.
test "hy4f gpu: idxcache idxpooli: the in-place kept keys give the served state's words at Hy4's geometry (chunks, decode, a rolled-back verify, a restore), the buffer's address unmoved; red: a held reference moves it" {
    if (gt.skip()) return error.SkipZigTest;
    const mode = try tf32();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var c = try packConfig();
    const hd: usize = c.idx_head_dim;
    const r: usize = c.idx_ratio;
    var g = ops.Graph.init(gpa, stream());
    defer g.deinit();
    const w = try a.alloc(f32, 2 * hd * hd + r * hd + hd);
    fill(w[0 .. 2 * hd * hd], 1, 0.15, 0);
    fill(w[2 * hd * hd ..][0 .. r * hd], 2, 1.0, 0);
    fill(w[2 * hd * hd + r * hd ..], 3, 0.3, 1.0);
    const ix: model.Indexer = .{
        .q = .{},
        .hw = .{},
        .tk = .{},
        .tk_norm = .{},
        .kv = try g.fromSlice(f32, w[0 .. hd * hd], &.{ @intCast(hd), @intCast(hd) }),
        .kg = try g.fromSlice(f32, w[hd * hd .. 2 * hd * hd], &.{ @intCast(hd), @intCast(hd) }),
        .ape = try g.fromSlice(f32, w[2 * hd * hd ..][0 .. r * hd], &.{ @intCast(r), @intCast(hd) }),
        .key_norm = try g.fromSlice(f32, w[2 * hd * hd + r * hd ..], &.{@intCast(hd)}),
    };
    const cap: usize = 17_600;
    const rows = try a.alloc(f32, cap * hd);
    defer model.pooliReleaseHeld();
    for ([_]bool{ false, true }) |poolf| {
        c.idx_poolf = poolf;
        fill(rows, 11, 1.7, 0);
        var served: gt.Dense = .{};
        defer served.deinit();
        var inplace: gt.Dense = .{};
        defer inplace.deinit();
        const S = struct {
            c: *const config.Config,
            ix: *const model.Indexer,
            rows: []f32,
            hd: usize,
            served: *gt.Dense,
            inplace: *gt.Dense,
            forwards: u32 = 0,
            bad_served: usize = 0,
            bad_whole: usize = 0,
            elems: usize = 0,
            kept: u32 = 0,
            moved: u32 = 0,
            updates0: u64 = 0,

            fn step(s: *@This(), p0: u32, t: u32) !void {
                var gg = ops.Graph.init(gpa, stream());
                defer gg.deinit();
                const tks = try gg.fromSlice(f32, s.rows[0 .. t * s.hd], &.{ @intCast(t), @intCast(s.hd) });
                try ops.eval(tks);
                // the buffer grown in its own step before the forward's graph, as `model.slot` grows it
                try model.growGroupKeysLayer(s.c, stream(), &gt.DenseOps.table, s.inplace, 0, t);
                const before = s.inplace.ssm[0];
                const cap0: c_int = if (before.ctx != null) ops.shape(.{ .ctx = before.ctx })[0] else 0;
                const addr0 = stateAddr(before);
                const ups0 = model.pooli_updates;
                const want = try model.cachedGroupKeys(s.c, &gg, s.ix, &gt.DenseOps.table, s.served, 0, tks, 0, @intCast(p0), model.pool_min_groups);
                const got = try model.cachedGroupKeysInPlace(s.c, &gg, s.ix, &gt.DenseOps.table, s.inplace, 0, tks, 0, @intCast(p0), model.pool_min_groups);
                const whole = try model.groupKeys(s.c, &gg, s.ix, tks);
                try ops.evalMany(&.{ want, got.keys, whole });
                s.bad_served += try bitDiff(want, got.keys);
                s.bad_whole += try bitDiff(whole, got.keys);
                s.elems += (t / s.c.idx_ratio) * s.hd;
                s.forwards += 1;
                const after = s.inplace.ssm[0];
                const cap1 = ops.shape(.{ .ctx = after.ctx })[0];
                if (addr0 != 0 and cap1 == cap0 and model.pooli_updates > ups0) {
                    s.kept += 1;
                    s.moved += @intFromBool(stateAddr(after) != addr0);
                }
            }
        };
        var k: S = .{ .c = &c, .ix = &ix, .rows = rows, .hd = hd, .served = &served, .inplace = &inplace, .updates0 = model.pooli_updates };
        var p0: u32 = 2048;
        while (p0 < 16384) : (p0 += 2048) try k.step(p0, p0 + 2048);
        try k.step(16384, 17489);
        var t: u32 = 17489;
        for (0..40) |_| {
            try k.step(t, t + 1);
            t += 1;
        }
        fill(rows[t * hd .. (t + 5) * hd], 12, 1.7, 0);
        try k.step(t, t + 5);
        t += 2;
        fill(rows[t * hd ..], 13, 1.7, 0);
        for (0..20) |_| {
            try k.step(t, t + 1);
            t += 1;
        }
        t = 9001;
        fill(rows[t * hd ..], 14, 1.7, 0);
        try k.step(t, t + 2048);
        t += 2048;
        for (0..24) |_| {
            try k.step(t, t + 1);
            t += 1;
        }
        const updates = model.pooli_updates - k.updates0;
        // red: an extra reference held on the buffer at each update: MLX copies it, the address moves
        const moved0 = k.moved;
        const kept0 = k.kept;
        model.pooli_hold_fault = true;
        for (0..12) |_| {
            try k.step(t, t + 1);
            t += 1;
        }
        model.pooli_hold_fault = false;
        model.pooliReleaseHeld();
        const red_moved = k.moved - moved0;
        const red_kept = k.kept - kept0;
        // the written-groups guard: a forward told it starts 8 rows past what the buffer was written to (its capacity
        // holds the rows, unwritten) takes the re-pool from the written groups, as the served state's row count makes
        // it; red: with the guard off the unwritten rows are read
        const sb0 = k.bad_served;
        const wb0 = k.bad_whole;
        try k.step(t + 8, t + 9);
        const guard_bad = (k.bad_served - sb0) + (k.bad_whole - wb0);
        t += 9;
        model.pooli_guard_off = true;
        const wb1 = k.bad_whole;
        try k.step(t + 8, t + 9);
        model.pooli_guard_off = false;
        const guard_red = k.bad_whole - wb1;
        k.bad_served = sb0;
        k.bad_whole = wb0 + guard_bad;
        std.debug.print("hy4f gpu: idxcache idxpooli (TF32 {s}, idx_poolf {any}): {d} forwards, {d} of {d} kept key values differ from the served state, {d} from a whole recompute; {d} in-place updates; donation identity: the buffer moved at {d} of {d} updates that kept its capacity; red (a held reference): moved at {d} of {d}; guard: a state ahead of its writes {d} values differ (red, the guard off: {d})\n", .{ mode, poolf, k.forwards, k.bad_served, k.elems, k.bad_whole, updates, moved0, kept0, red_moved, red_kept, guard_bad, guard_red });
        try testing.expectEqual(@as(usize, 0), k.bad_served);
        try testing.expectEqual(@as(usize, 0), k.bad_whole);
        try testing.expect(updates > 0 and kept0 > 10);
        try testing.expectEqual(@as(u32, 0), moved0);
        try testing.expect(red_kept > 0 and red_moved == red_kept);
        try testing.expectEqual(@as(usize, 0), guard_bad);
        try testing.expect(guard_red > 0);
    }
}

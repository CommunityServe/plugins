//! The fused norm finishes (src/norm_fused.zig): the forward with each fused finish against the forward without it,
//! every logit word for word, on src/gate_fused_test.zig's fixture (each projection an option reaches a random K6 EXL3
//! linear on a stand-in for turboexl3_hy4f's table, so it runs turboexl3 as on a pack) and its schedule: a 40-row and a
//! 20-row prompt chunk, three decode steps and a 6-row verify forward; the fused call at both prompt chunks of every
//! site, declined at the decode and verify rows (this build has no decode-row epilogue), its fused and declined counts
//! printed by row count.
//! Arms: every option off and the route options on (`gft.setRoute`), the rows bf16 and f32, the option alone and beside
//! the fused finishes whose output it reads or feeds (the fused gate, SwiGLU and q_b rope, and the other norm
//! finishes), each against the forward with every one of them off. TF32: each proof's setup sets MLX_ENABLE_TF32 only
//! where it is unset and asserts the state MLX ran (`gt.tf32Default`); gpu-test runs these proofs in its TF32-off
//! process and again in its TF32-on one (build.zig). Red: the option with turboexl3's planted fault
//! (turboexl3 src/models/hy4f/rms.zig `plant`) must move the logits. Every name holds the one-word filter fusedfin.

const std = @import("std");
const model_mod = @import("model.zig");
const gt = @import("gpu_tests.zig");
const gft = @import("gate_fused_test.zig");
const pf_reuse = @import("pf_reuse.zig");
const hc_mod = @import("hc.zig");
const norm_fused = @import("norm_fused.zig");
const Cfg = @import("../config.zig").Config;
const Codebook = @import("../config.zig").Codebook;
const t3 = @import("turboexl3");

const testing = std.testing;

/// Per forward of the schedule: the option's fused calls and declines
const Tally = [gft.schedule.len][2]u64;

/// Every logit of the schedule on a new cache, as f32 words; each forward's calls and declines on `c` in `tally`
fn sequence(f: *gft.GateFixture, c: *const norm_fused.Count, tally: *Tally) ![]u32 {
    var cache: gt.Dense = .{};
    defer cache.deinit();
    var out: std.ArrayList(u32) = .empty;
    var pos: usize = 0;
    for (gft.schedule, 0..) |n, i| {
        const before = [2]u64{ c.calls, c.declined };
        const got = try f.forward(&cache, gft.tokens[pos .. pos + n], @intCast(pos));
        tally[i] = .{ c.calls - before[0], c.declined - before[1] };
        for (got) |x| try out.append(f.arena.allocator(), @bitCast(x));
        pos += n;
    }
    return out.items;
}

/// Every fused finish off: the gate, SwiGLU and q_b rope finishes and the norm finishes
fn allOff(c: *Cfg) void {
    c.gate_fused = false;
    c.swiglu_fused = false;
    c.qb_rope_fused = false;
    c.addnorm_fused = false;
    c.qnorm_fused = false;
    c.kvnorm_fused = false;
    c.down_prep_fused = false;
    c.gate_prep_fused = false;
}

/// The fused gate, SwiGLU and q_b rope on
fn linearFinishes(c: *Cfg) void {
    c.gate_fused = true;
    c.swiglu_fused = true;
    c.qb_rope_fused = true;
}

fn none(_: *Cfg) void {}

/// An arm's other options, on beside the proof's
const With = struct { name: []const u8, set: *const fn (*Cfg) void };
const alone: With = .{ .name = "alone", .set = &none };
const with_linear: With = .{ .name = "gate+swiglu+qb_rope", .set = &linearFinishes };

/// pg2 in this test build's turboexl3 at the fixture's shapes (Hy4's table has none there): one admitted 128-wide tile
/// at the gate's (256 -> 128, 256 -> 256), o_proj's (128 -> 256) and q_b's (128 -> 128, 128 -> 256) shapes, split K on
/// (as the served pg2 at o_proj); the same table in a proof's off and on forwards, so the q norm's pg2-only path and
/// o_proj's pg2 from prepared rows run where they would on Hy4's shapes
var fixture_entries: [4]t3.pgemm.Entry = undefined;

fn fixturePg2(on: bool) void {
    if (!on) return t3.hy4f_pg2.unserve();
    var tile = t3.pgemm.candidates[0];
    for (t3.pgemm.candidates) |c| if (c.admitted() and c.bn == 128) {
        tile = c;
        break;
    };
    const shapes = [_][2]u32{ .{ 256, 128 }, .{ 256, 256 }, .{ 128, 256 }, .{ 128, 128 } };
    for (shapes, &fixture_entries) |sh, *e| e.* = .{ .k = sh[0], .n = sh[1], .tile = tile };
    t3.pgemm.host_table.get().* = &fixture_entries;
    t3.pgemm.split_k.get().* = true;
    t3.pgemm.mode.get().* = .on;
}

/// One option's proof
const Item = struct {
    /// the option's tag: its lines' prefix
    name: []const u8,
    count: *norm_fused.Count,
    /// the option's sites in one forward of the fixture
    sites: u64,
    opts: gft.GateFixture.Opts,
    /// the option on (and what it needs)
    on: *const fn (*Cfg) void,
    /// the arms; the first is the red check's
    with: []const With,
    /// rms.zig's planted fault (the red check where `gate_fault` is null)
    fault: ?t3.hy4f_rms.Fault = null,
    /// the fewest rows a site fires at (17: past the decode rows; 33: `linear`'s matmul path, pg2's)
    fire_min: usize = 17,
    /// the fixture's pg2 table on in every forward (`fixturePg2`)
    pg2: bool = false,
    /// the fused down prepare's site rule: layer 0's dense MLP turned away once a forward
    /// (`norm_fused.down_prep_dense_skipped`)
    dense_skip: bool = false,
    /// the fused o_proj prepare's red: the gate's planted fault (`t3.hy4f_gate`), else rms.zig's
    gate_fault: ?t3.hy4f_gate.Fault = null,
};

fn prove(comptime it: Item) !void {
    if (gt.skip()) return error.SkipZigTest;
    try gt.tf32Default("hy4f gpu: " ++ it.name ++ "'s proof (fusedfin)");
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    const f = try gft.GateFixture.init(it.opts);
    defer f.deinit();
    const m = &f.loaded().m;
    const saved = gft.Saved.of(m);
    defer saved.restore(m);
    // the one-pass hyper-connections on the 40- and 20-row prompt chunks (past `hc.pre_max_rows`)
    const keep_min = hc_mod.mixes_min_rows;
    defer hc_mod.mixes_min_rows = keep_min;
    defer t3.hy4f_rms.unplant();
    fixturePg2(it.pg2);
    defer fixturePg2(false);
    var base: []u32 = &.{};
    var failed: usize = 0;
    for ([_]bool{ false, true }) |route| for ([_]model_mod.Dtype{ .bfloat16, .float32 }) |act| {
        gft.setRoute(m, route);
        hc_mod.mixes_min_rows = if (route) 1 else keep_min;
        m.act = act;
        allOff(&m.cfg);
        var t0: Tally = undefined;
        const before = [2]u64{ it.count.calls, it.count.declined };
        const want = try sequence(f, it.count, &t0);
        // off: the option's code is not reached
        try testing.expectEqual(before[0], it.count.calls);
        try testing.expectEqual(before[1], it.count.declined);
        var finite: usize = 0;
        for (want) |w| finite += @intFromBool(std.math.isFinite(@as(f32, @bitCast(w))));
        for (it.with) |w| {
            allOff(&m.cfg);
            w.set(&m.cfg);
            it.on(&m.cfg);
            var tally: Tally = undefined;
            const skip0 = norm_fused.down_prep_dense_skipped;
            const got = try sequence(f, it.count, &tally);
            const skipped = norm_fused.down_prep_dense_skipped - skip0;
            allOff(&m.cfg);
            const apart = gft.wordsApart(want, got);
            // every site fused at the prompt chunks' rows, declined at the decode steps' and the verify's
            var bad_rows: usize = 0;
            for (gft.schedule, tally) |rows, row| {
                const want_fused: u64 = if (rows >= it.fire_min) it.sites else 0;
                const ok = row[0] == want_fused and row[1] == it.sites - want_fused;
                bad_rows += @intFromBool(!ok);
                std.debug.print("{s} rows route={any} act={s} with={s} rows={d} fused={d} declined={d} {s}\n", .{ it.name, route, @tagName(act), w.name, rows, row[0], row[1], if (ok) "PASS" else "FAIL" });
            }
            // the fused down prepare's site rule: the dense MLP turned away at each forward (and nothing counted for
            // the others)
            const want_skip: u64 = if (it.dense_skip) gft.schedule.len else 0;
            const ok = want.len == got.len and finite == want.len and apart == 0 and bad_rows == 0 and (!it.dense_skip or skipped == want_skip);
            failed += @intFromBool(!ok);
            std.debug.print("{s} route={any} act={s} with={s} logits={d} finite={d} differing={d} sites={d} dense_turned_away={d} {s}\n", .{ it.name, route, @tagName(act), w.name, want.len, finite, apart, it.sites, skipped, if (ok) "PASS" else "FAIL" });
        }
        if (route and act == .bfloat16) base = want;
    };
    // red: the route options at bf16, the option alone, with turboexl3's planted fault in its finish
    gft.setRoute(m, true);
    hc_mod.mixes_min_rows = 1;
    m.act = .bfloat16;
    allOff(&m.cfg);
    it.with[0].set(&m.cfg);
    it.on(&m.cfg);
    var tr: Tally = undefined;
    if (it.gate_fault) |gf| try t3.hy4f_gate.plant(gf) else try t3.hy4f_rms.plant(it.fault.?);
    const red = sequence(f, it.count, &tr);
    t3.hy4f_rms.unplant();
    t3.hy4f_gate.unplant();
    const moved = gft.wordsApart(base, try red);
    std.debug.print("{s} red planted={s} differing={d}/{d} {s}\n", .{ it.name, if (it.gate_fault) |gf| @tagName(gf) else @tagName(it.fault.?), moved, base.len, if (moved > 0) "PASS" else "FAIL" });
    try testing.expectEqual(@as(usize, 0), failed);
    try testing.expect(moved > 0);
}

fn addnormOn(c: *Cfg) void {
    c.addnorm_fused = true;
}

fn swigluOn(c: *Cfg) void {
    c.swiglu_fused = true;
}

// The fused add-norm's sites: the shared expert's down on the MoE layers
test "hy4f gpu: addnorm fused: the shared-down finish with the add and the MLP post-norm (fusedfin) gives every logit of the option off word for word (a 40-row and a 20-row prompt chunk, three decode steps, a 6-row verify forward), alone and with the fused SwiGLU, every option off and with the route options on, the rows bf16 and f32; red: the add left out moves them" {
    try prove(.{ .name = "hy4f addnorm fused", .count = &norm_fused.addnorm, .sites = gft.layers - 1, .opts = .{ .mlp_exl3 = true }, .on = &addnormOn, .with = &.{ alone, .{ .name = "swiglu", .set = &swigluOn } }, .fault = .no_add });
}

fn qnormOn(c: *Cfg) void {
    c.qnorm_fused = true;
}

fn qbRopeOn(c: *Cfg) void {
    c.qb_rope_fused = true;
}

// The fused q norm's sites: q_a on every layer (q_b from its prepared rows: `linear`'s finish alone, or with the rope
// under the fused q_b rope)
test "hy4f gpu: qnorm fused: the q_a finish with the q norm and q_b's prepare (fusedfin) gives every logit of the option off word for word (a 40-row and a 20-row prompt chunk, three decode steps, a 6-row verify forward), with the fused q_b rope and pg2 at the fixture's shapes (q_b's rope finish from the prepared rows in pg2's launch; the 40-row chunk only), every option off and with the route options on, the rows bf16 and f32; red: q_b's prepare without its suh moves them" {
    // the q norm only beside the rope finish, where q_b keeps pg2's launch (the fixture's table; the matmul path's
    // rows, so the 40-row chunk)
    try prove(.{ .name = "hy4f qnorm fused", .count = &norm_fused.qnorm_count, .sites = gft.layers, .opts = .{ .qb_exl3 = true, .qa_exl3 = true }, .on = &qnormOn, .with = &.{.{ .name = "qb_rope+pg2", .set = &qbRopeOn }}, .fault = .prep_no_suh, .fire_min = 33, .pg2 = true });
}

fn kvnormOn(c: *Cfg) void {
    c.kvnorm_fused = true;
}

// The fused kv norm's sites: kv_a on every layer
test "hy4f gpu: kvnorm fused: the kv_a finish with the kv norm and k_pe's rope (fusedfin) gives every logit of the option off word for word (a 40-row and a 20-row prompt chunk, three decode steps, a 6-row verify forward), alone and with the fused gate, SwiGLU and q_b rope, every option off and with the route options on, the rows bf16 and f32; red: c_kv without its weight moves them" {
    try prove(.{ .name = "hy4f kvnorm fused", .count = &norm_fused.kvnorm_count, .sites = gft.layers, .opts = .{ .kva_exl3 = true }, .on = &kvnormOn, .with = &.{ alone, with_linear }, .fault = .kv_no_weight });
}

fn downPrepOn(c: *Cfg) void {
    c.swiglu_fused = true;
    c.down_prep_fused = true;
}

fn rmsBoth(c: *Cfg) void {
    c.addnorm_fused = true;
}

// The fused down prepare's sites: the SwiGLU finish of layer 0's dense MLP and of every shared expert (the down from its
// prepared rows: `linear`'s finish alone, or with the norm under the fused add-norm)
test "hy4f gpu: down prep fused: the SwiGLU finish writing the down linear's prepared rows (fusedfin) fires at the shared experts and is turned away at layer 0's dense MLP (downPrepAt), and gives every logit of the option off word for word (a 40-row and a 20-row prompt chunk, three decode steps, a 6-row verify forward), with the fused SwiGLU, alone and with the fused add-norm, every option off and with the route options on, the rows bf16 and f32; red: the prepare without its suh moves them" {
    // the shared experts alone (model.zig `downPrepAt`), layer 0's dense MLP (EXL3 here) turned away
    try prove(.{ .name = "hy4f down prep fused", .count = &norm_fused.down_prep, .sites = gft.layers - 1, .opts = .{ .mlp_exl3 = true }, .on = &downPrepOn, .with = &.{ alone, .{ .name = "addnorm", .set = &rmsBoth } }, .fault = .swiglu_no_suh, .dense_skip = true });
}

fn gatePrepOn(c: *Cfg) void {
    c.gate_fused = true;
    c.gate_prep_fused = true;
}

// The fused o_proj prepare's sites: the gate on every layer, o_proj from its prepared rows
test "hy4f gpu: gate prep fused: the gate finish writing o_proj's prepared rows (fusedfin) gives every logit of the option off word for word (a 40-row and a 20-row prompt chunk, three decode steps, a 6-row verify forward), with the fused gate, pg2 off and at the fixture's shapes (the gate's finish in pg2's launch, o_proj's pg2 from the prepared rows), every option off and with the route options on, the rows bf16 and f32; red: o_proj's prepare without its suh moves them" {
    try prove(.{ .name = "hy4f gate prep fused", .count = &norm_fused.gate_prep, .sites = gft.layers, .opts = .{}, .on = &gatePrepOn, .with = &.{alone}, .gate_fault = .prep_no_suh });
    try prove(.{ .name = "hy4f gate prep fused pg2", .count = &norm_fused.gate_prep, .sites = gft.layers, .opts = .{}, .on = &gatePrepOn, .with = &.{alone}, .gate_fault = .prep_no_suh, .pg2 = true });
}

fn everyOn(c: *Cfg) void {
    linearFinishes(c);
    c.addnorm_fused = true;
    c.qnorm_fused = true;
    c.kvnorm_fused = true;
    c.down_prep_fused = true;
    c.gate_prep_fused = true;
}

// Every norm finish with the gate, SwiGLU and q_b rope finishes on the fixture with every reach EXL3: each option's
// calls at its sites; on an mcg pack and on a mul1 pack (the pack's codebook through the parse and the load to every
// fused finish, the stand-in table's `matmul` at the same codebook). Red: on each, the fused finishes decoding with the
// other codebook (`gate_fused.useCodebook`) must move the logits.
test "hy4f gpu: fused finishes all: every norm finish with the fused gate, SwiGLU and q_b rope (fusedfin) gives every logit of every option off word for word (a 40-row and a 20-row prompt chunk, three decode steps, a 6-row verify forward), every option off and with the route options on, the rows bf16 and f32, on an mcg and on a mul1 pack; red: the finishes at the other codebook move them" {
    if (gt.skip()) return error.SkipZigTest;
    try gt.tf32Default("hy4f gpu: every fused finish's proof (fusedfin)");
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    var failed: usize = 0;
    for ([_]Codebook{ .mcg, .mul1 }) |cb| failed += try allFinishes(cb);
    try testing.expectEqual(@as(usize, 0), failed);
}

fn allFinishes(cb: Codebook) !usize {
    const f = try gft.GateFixture.init(.{
        .mlp_exl3 = true,
        .qb_exl3 = true,
        .kvb_f16 = true,
        .qa_exl3 = true,
        .kva_exl3 = true,
        .codebook = cb,
    });
    defer f.deinit();
    const m = &f.loaded().m;
    const saved = gft.Saved.of(m);
    defer saved.restore(m);
    const keep_min = hc_mod.mixes_min_rows;
    defer hc_mod.mixes_min_rows = keep_min;
    fixturePg2(true);
    defer fixturePg2(false);
    // each option's sites and the forwards it fires at: both prompt chunks, or (the q norm on pg2) the 40-row one
    const counts = [_]struct { c: *norm_fused.Count, sites: u64, fired: u64 = gft.prompt_forwards }{
        .{ .c = &norm_fused.addnorm, .sites = gft.layers - 1 },
        .{ .c = &norm_fused.qnorm_count, .sites = gft.layers, .fired = 1 },
        .{ .c = &norm_fused.kvnorm_count, .sites = gft.layers },
        .{ .c = &norm_fused.down_prep, .sites = gft.layers - 1 },
        .{ .c = &norm_fused.gate_prep, .sites = gft.layers },
    };
    var failed: usize = 0;
    for ([_]bool{ false, true }) |route| for ([_]model_mod.Dtype{ .bfloat16, .float32 }) |act| {
        gft.setRoute(m, route);
        hc_mod.mixes_min_rows = if (route) 1 else keep_min;
        m.act = act;
        allOff(&m.cfg);
        var t0: Tally = undefined;
        const want = try sequence(f, counts[0].c, &t0);
        var before: [counts.len][2]u64 = undefined;
        for (counts, &before) |c, *b| b.* = .{ c.c.calls, c.c.declined };
        everyOn(&m.cfg);
        var t1: Tally = undefined;
        const got = try sequence(f, counts[0].c, &t1);
        allOff(&m.cfg);
        const apart = gft.wordsApart(want, got);
        var bad_counts: usize = 0;
        // each option fused at both prompt chunks of each of its sites and declined at the four decode-row forwards
        for (counts, before) |c, b| bad_counts += @intFromBool(c.c.calls - b[0] != c.sites * c.fired or c.c.declined - b[1] != c.sites * (gft.schedule.len - c.fired));
        var finite: usize = 0;
        for (want) |w| finite += @intFromBool(std.math.isFinite(@as(f32, @bitCast(w))));
        const ok = want.len == got.len and finite == want.len and apart == 0 and bad_counts == 0;
        failed += @intFromBool(!ok);
        std.debug.print("hy4f fused finishes all codebook={s} route={any} act={s} logits={d} finite={d} differing={d} options_off_count={d} {s}\n", .{ @tagName(cb), route, @tagName(act), want.len, finite, apart, bad_counts, if (ok) "PASS" else "FAIL" });
        if (!route or act != .bfloat16) continue;
        // red: every finish decoding with the other codebook than the pack's (the stand-in table's `matmul` keeps the
        // pack's): the logits must move
        const other: Codebook = if (cb == .mcg) .mul1 else .mcg;
        @import("gate_fused.zig").useCodebook(other);
        everyOn(&m.cfg);
        var t2: Tally = undefined;
        const red = sequence(f, counts[0].c, &t2);
        allOff(&m.cfg);
        @import("gate_fused.zig").useCodebook(cb);
        const moved = gft.wordsApart(want, try red);
        failed += @intFromBool(moved == 0);
        std.debug.print("hy4f fused finishes all red codebook={s} finishes_at={s} differing={d}/{d} {s}\n", .{ @tagName(cb), @tagName(other), moved, want.len, if (moved > 0) "PASS" else "FAIL" });
    };
    return failed;
}

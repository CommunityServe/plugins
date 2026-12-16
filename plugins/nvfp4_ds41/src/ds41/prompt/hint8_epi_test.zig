//! `NVFP4_DS41_PF_INT8=5`'s producer epilogues (hint8_epi.zig) at the release's shapes, 8,191 and 16,384 rows:
//!   E1. hc_v2_fin (the attention side and the FFN side): every stored word (the normed rows, the mixes, the split)
//!       is the stock kernel's, and the rows' codes and scales are the HINT8 standard's (hint8_trunk_test.zig's oracle);
//!   E2. rms_rows (q_norm's 1,280 columns, read where they lie in q_kv's output, as served): the same;
//!   E3. the shared expert's SwiGLU row kernel (2,304 columns): moe_act's words and the standard's codes;
//!   E4. a level-5 forward of 1,200 rows: the producers serve wq_a+wkv, wq_b and the shared expert's two sites (only
//!       wo_b takes the separate pass), and every row's logits equal those of the same forward with every site on the
//!       separate quantizeI8 pass (the measurement build's route), bit for bit.
//! Planted, each must fail: a stored word changed (`Plant.words`), the scale as a x (1/127) (`Plant.scale`).

const std = @import("std");
const env = @import("../../env.zig");
const mlx = @import("mlx_serve").mlx;
const dsv41 = @import("../deepseek_v41.zig");
const pfint8 = @import("pf_int8.zig");
const hepi = @import("hint8_epi.zig");
const hv2 = @import("hc_v2.zig");
const fixture = @import("../decode/fixture.zig");
const t8 = @import("hint8_trunk_test.zig");

const testing = std.testing;
const A = mlx.mlx_array;

/// Words of `b` that differ from `a`'s (bf16 or f32 arrays of one shape).
fn wordsMoved(sc: *dsv41.Scope, a: A, b: A) !usize {
    const gpa = testing.allocator;
    try testing.expectEqualSlices(c_int, mlx.getShape(a), mlx.getShape(b));
    if (mlx.mlx_array_dtype(a) == .bfloat16) {
        const x = try t8.hostU16(sc, a);
        defer gpa.free(x);
        const y = try t8.hostU16(sc, b);
        defer gpa.free(y);
        var n: usize = 0;
        for (x, y) |p, q| n += @intFromBool(p != q);
        return n;
    }
    const x = try dsv41.hostF32(a);
    defer gpa.free(x);
    const y = try dsv41.hostF32(b);
    defer gpa.free(y);
    var n: usize = 0;
    for (x, y) |p, q| n += @intFromBool(!t8.bitsEq(p, q));
    return n;
}

/// The codes `c` of the bf16 rows `y` against the standard: the full check (`t8.checkAct`) unplanted; under a plant,
/// the number of codes and scales that differ.
fn codesAgainst(sc: *dsv41.Scope, label: []const u8, y: A, c: pfint8.Codes, planted: bool) !usize {
    const gpa = testing.allocator;
    const sh = mlx.getShape(y);
    const m: usize = @intCast(sh[0]);
    const k: usize = @intCast(sh[1]);
    const y16 = try t8.hostU16(sc, y);
    defer gpa.free(y16);
    const q = try t8.hostBytes(sc, c.q);
    defer gpa.free(q);
    const s = try dsv41.hostF32(c.s);
    defer gpa.free(s);
    if (!planted) {
        _ = try t8.checkAct(label, y16, m, k, t8.i8s(q), s);
        return 0;
    }
    var ref = try t8.reference(.standard, m, k, t8.Bf16Rows{ .x = y16, .k = k }, t8.Bf16Rows.row);
    defer ref.deinit();
    const d = t8.diff(t8.i8s(q), s, &ref);
    return d.codes + d.scales;
}

/// One producer's check at one plant: `stock` its stock outputs, `rq` the epilogue variant's (the same words first,
/// then the codes).
fn checkProducer(sc: *dsv41.Scope, label: []const u8, stock: []const A, rq: []const A, y: A, c: pfint8.Codes) !void {
    var moved: usize = 0;
    for (stock, rq) |a, b| moved += try wordsMoved(sc, a, b);
    const off = try codesAgainst(sc, label, y, c, hepi.plant != .none);
    std.debug.print("[hint8-epi] {s} rows {d} plant {s}: {d} stored words differ from the stock kernel's; {d} codes and scales differ from the standard\n", .{ label, mlx.getShape(y)[0], @tagName(hepi.plant), moved, off });
    switch (hepi.plant) {
        .none => try testing.expectEqual(@as(usize, 0), moved),
        .words => try testing.expect(moved > 0),
        .scale => {
            try testing.expectEqual(@as(usize, 0), moved);
            try testing.expect(off > 0);
        },
    }
}

const plants = [_]hepi.Plant{ .none, .words, .scale };

test "dsv41 pf int8 hint8 epi E1: hc_v2_fin's epilogue keeps every stored word (attention side, FFN side) and writes the standard's codes and scales at 8,191 and 16,384 rows; a changed word and an a x (1/127) scale are caught" {
    if (t8.skip()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fixture.Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 8, .ctx = 0 });
    defer fx.deinit();
    const ly = fx.layer(20);
    defer hepi.plant = .none;
    for (t8.pass_rows) |L| {
        var sc = dsv41.Scope.init(gpa, fx.m.s);
        defer sc.deinit();
        const x = try sc.keep(try fx.normal(&.{ @intCast(L), @intCast(hv2.HC), @intCast(hv2.D) }, .bfloat16, 0, 1));
        const cpre = try sc.keep(try fx.cpre(L));
        const y = try sc.keep(try fx.normal(&.{ @intCast(L), @intCast(hv2.D) }, .bfloat16, 0, 1));
        const a0 = try hv2.attnWith(&sc, fx.m, x, cpre, &ly.hc_attn, ly.attn_norm, false);
        const f0 = try hv2.ffnWith(&sc, fx.m, x, y, &a0.n.sp, &ly.hc_ffn, ly.ffn_norm, false);
        for (plants) |p| {
            hepi.plant = p;
            const a1 = try hv2.attnWith(&sc, fx.m, x, cpre, &ly.hc_attn, ly.attn_norm, true);
            try checkProducer(&sc, "hc_v2_fin attention side", &.{ a0.z, a0.n.sp.pre, a0.n.sp.post, a0.n.sp.comb, a0.n.h }, &.{ a1.z, a1.n.sp.pre, a1.n.sp.post, a1.n.sp.comb, a1.n.h }, a1.n.h, a1.q8.?);
            const f1 = try hv2.ffnWith(&sc, fx.m, x, y, &a0.n.sp, &ly.hc_ffn, ly.ffn_norm, true);
            try checkProducer(&sc, "hc_v2_fin FFN side", &.{ f0.z, f0.n.sp.pre, f0.n.sp.post, f0.n.sp.comb, f0.n.h }, &.{ f1.z, f1.n.sp.pre, f1.n.sp.post, f1.n.sp.comb, f1.n.h }, f1.n.h, f1.q8.?);
        }
        hepi.plant = .none;
    }
}

test "dsv41 pf int8 hint8 epi E2: rms_rows' epilogue keeps q_norm's words (its rows read where they lie in q_kv's output) and writes the standard's codes and scales at 8,191 and 16,384 rows; a changed word and an a x (1/127) scale are caught" {
    if (t8.skip()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fixture.Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 8, .ctx = 0 });
    defer fx.deinit();
    const ly = fx.layer(20);
    const eps = fx.m.cfg.rms_norm_eps;
    defer hepi.plant = .none;
    for (t8.pass_rows) |L| {
        var sc = dsv41.Scope.init(gpa, fx.m.s);
        defer sc.deinit();
        // q_kv's output [L, 1,792]: q_norm reads its first 1,280 columns in place (t8.activations' edge rows first).
        const qkv = try sc.keep(try t8.activations(fx, &sc, L, 1792));
        const qa = try sc.slice(qkv, -1, 0, 1280);
        const stock = (try dsv41.rmsRows(&sc, qa, ly.q_norm, eps)) orelse return error.TestUnexpectedResult;
        for (plants) |p| {
            hepi.plant = p;
            const r = (try hepi.rmsRowsRq(&sc, qa, ly.q_norm, eps)) orelse return error.TestUnexpectedResult;
            try checkProducer(&sc, "rms_rows q_norm", &.{stock}, &.{r.y}, r.y, r.c);
        }
        hepi.plant = .none;
    }
}

test "dsv41 pf int8 hint8 epi E3: the shared SwiGLU row kernel keeps moe_act's words (clamped rows among them) and writes the standard's codes and scales at 8,191 and 16,384 rows; a changed word and an a x (1/127) scale are caught" {
    if (t8.skip()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fixture.Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 8, .ctx = 0 });
    defer fx.deinit();
    const inter: c_int = @intCast(fx.m.cfg.moe_intermediate_size);
    defer hepi.plant = .none;
    for (t8.pass_rows) |L| {
        var sc = dsv41.Scope.init(gpa, fx.m.s);
        defer sc.deinit();
        // Gate and up at N(0, 4): some values past the clamp at 10.
        const y = try sc.keep(try fx.normal(&.{ @intCast(L), 2 * inter }, .bfloat16, 0, 4));
        const wts = try sc.ones(&.{@intCast(L)}, .float32);
        const lim = try sc.keep(mlx.mlx_array_new_data(&[_]f32{fx.m.cfg.dsv4_swiglu_limit}, &[_]c_int{1}, 1, .float32));
        const stock = try dsv41.flatKernel(&sc, fx.m.moe_act_kernel, &.{ y, wts, lim }, &.{ @intCast(L), inter }, .bfloat16, L * @as(usize, @intCast(inter)), &.{.{ .name = "N", .v = inter }});
        for (plants) |p| {
            hepi.plant = p;
            const r = (try hepi.sharedActRq(&sc, y, wts, lim, .bfloat16)) orelse return error.TestUnexpectedResult;
            try checkProducer(&sc, "shared SwiGLU", &.{stock}, &.{r.y}, r.y, r.c);
        }
        hepi.plant = .none;
    }
}

fn tokens(n: usize, salt: usize, vocab: usize) ![]u32 {
    const p = try testing.allocator.alloc(u32, n);
    for (p, 0..) |*t, i| t.* = @intCast((i * 7919 + salt * 104729 + 11) % vocab);
    return p;
}

/// Every row's logits of a 1,200-row prompt from a fresh state, and the level-5 calls served from codes and by the pass.
fn forward(fx: *fixture.Fixture, p: []const u32, off: bool) !struct { y: A, ready: u32, pass: u32 } {
    hepi.off = off;
    defer hepi.off = false;
    const r0 = pfint8.ready_calls.load(.monotonic);
    const p0 = pfint8.pass_calls.load(.monotonic);
    try dsv41.reset(fx.m, testing.allocator);
    const y = try dsv41.extendAllResumable(fx.m, testing.allocator, p);
    try mlx.check(mlx.mlx_array_eval(y));
    return .{ .y = y, .ready = pfint8.ready_calls.load(.monotonic) - r0, .pass = pfint8.pass_calls.load(.monotonic) - p0 };
}

test "dsv41 pf int8 hint8 epi E4: a level-5 forward takes wq_a+wkv, wq_b and the shared expert's sites from their producers' codes (wo_b alone by the pass), and its every row's logits equal the separate-pass forward's bit for bit" {
    if (t8.skip()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const lv = env.override(.NVFP4_DS41_PF_INT8, "5");
    defer lv.restore();
    const fx = try fixture.Fixture.initFull(gpa, 8, 1024, 70);
    defer fx.deinit();
    const layers = fx.m.trunk8.plan.layers;
    try testing.expectEqual(@as(usize, 3), layers);
    const p = try tokens(1200, 70, fx.m.vocab);
    defer gpa.free(p);
    const a = try forward(fx, p, true);
    defer _ = mlx.mlx_array_free(a.y);
    const b = try forward(fx, p, false);
    defer _ = mlx.mlx_array_free(b.y);
    var sc = dsv41.Scope.init(gpa, fx.m.s);
    defer sc.deinit();
    const moved = try wordsMoved(&sc, a.y, b.y);
    std.debug.print("[hint8-epi] forward 1,200 rows, {d} wide layers: separate passes {d} calls ({d} from codes); epilogues {d} from codes, {d} by the pass; {d} of {d} logits differ\n", .{ layers, a.pass, a.ready, b.ready, b.pass, moved, mlx.mlx_array_size(a.y) });
    try testing.expectEqual(@as(u32, 0), a.ready);
    try testing.expectEqual(@as(u32, 5 * @as(u32, @intCast(layers))), a.pass);
    try testing.expectEqual(@as(u32, 4 * @as(u32, @intCast(layers))), b.ready);
    try testing.expectEqual(@as(u32, @intCast(layers)), b.pass);
    try testing.expectEqual(@as(usize, 0), moved);
}

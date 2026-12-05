//! The fused q_b rope (src/qb_rope.zig): the forward with q_b's prompt rope in its finish against the forward without
//! it, every logit word for word. The fixture is gate_fused_test.zig's (`GateFixture`) on its q_b geometry
//! (`qb_config_json`: q heads 48 + 16 wide, so q_b is 128 -> 128 and 128 -> 256, the rope dims 48 to 63 of each head),
//! with each layer's q_b a random K6 EXL3 linear on its stand-in for turboexl3_hy4f's table, so q_b runs turboexl3 as
//! on a pack (and the gate, o_proj, layer 0's dense MLP and the shared experts as well, for the arms with the other
//! fused finishes on). Its schedule (a 40-row prompt chunk at position 0 on `linear`'s matmul path, a 20-row chunk at
//! position 40 on its register path, three decode steps and a 6-row verify forward): the fused call at both prompt
//! chunks of every layer, declined at the decode rows, its counts printed by row count. Arms: every option off and the
//! route options on (`gft.setRoute`; the one-pass hyper-connections on the chunks: `hc.mixes_min_rows = 1`), act bf16
//! and f32; in each the option alone and with the fused gate and SwiGLU as well. Red: the fused finish with MLX's CPU
//! fallback frequency, exp of the natural log (turboexl3's planted near match), must move the logits.

const std = @import("std");
const gt = @import("gpu_tests.zig");
const pf_reuse = @import("pf_reuse.zig");
const model_mod = @import("model.zig");
const qb_rope = @import("qb_rope.zig");
const gft = @import("gate_fused_test.zig");
const hc_mod = @import("hc.zig");
const t3 = @import("turboexl3");

const testing = std.testing;

test "hy4f gpu: qb rope fused: the q_b rope finish gives every logit of the option off word for word (a 40-row and a 20-row prompt chunk, three decode steps, a 6-row verify forward), alone and with the fused gate and SwiGLU, every option off and with the route options on, the rows bf16 and f32; red: the fallback frequency moves them" {
    if (gt.skip()) return error.SkipZigTest;
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    const f = try gft.GateFixture.init(.{ .mlp_exl3 = true, .qb_exl3 = true });
    defer f.deinit();
    const m = &f.loaded().m;
    const saved = gft.Saved.of(m);
    defer saved.restore(m);
    // the one-pass hyper-connections on the 40- and 20-row prompt chunks (past `hc.pre_max_rows`)
    const keep_min = hc_mod.mixes_min_rows;
    defer hc_mod.mixes_min_rows = keep_min;
    defer t3.hy4f_qrope.unplant();
    var base: []u32 = &.{};
    for ([_]bool{ false, true }) |route| for ([_]model_mod.Dtype{ .bfloat16, .float32 }) |act| {
        gft.setRoute(m, route);
        hc_mod.mixes_min_rows = if (route) 1 else keep_min;
        m.act = act;
        m.cfg.gate_fused = false;
        m.cfg.swiglu_fused = false;
        m.cfg.qb_rope_fused = false;
        const q0 = .{ qb_rope.calls, qb_rope.declined };
        const want = try f.sequence();
        try testing.expectEqual(q0[0], qb_rope.calls);
        try testing.expectEqual(q0[1], qb_rope.declined);
        // the option alone
        m.cfg.qb_rope_fused = true;
        var tally: gft.Tally = undefined;
        const got = try f.sequenceTally(&tally);
        const bad_rows = gft.printTally("hy4f qb rope fused", route, act, &tally, 4, gft.layers, false);
        // with the fused gate and SwiGLU as well
        m.cfg.gate_fused = true;
        m.cfg.swiglu_fused = true;
        var tally_all: gft.Tally = undefined;
        const all = try f.sequenceTally(&tally_all);
        const bad_all = gft.printTally("hy4f qb rope fused with all", route, act, &tally_all, 4, gft.layers, false) +
            gft.printTally("hy4f qb rope fused with all: gate", route, act, &tally_all, 0, gft.layers, false) +
            gft.printTally("hy4f qb rope fused with all: swiglu", route, act, &tally_all, 2, gft.layers, false);
        m.cfg.gate_fused = false;
        m.cfg.swiglu_fused = false;
        m.cfg.qb_rope_fused = false;
        var calls: u64 = 0;
        var declined: u64 = 0;
        for (tally) |row| {
            calls += row[4];
            declined += row[5];
        }
        var finite: usize = 0;
        for (want) |w| finite += @intFromBool(std.math.isFinite(@as(f32, @bitCast(w))));
        const apart = gft.wordsApart(want, got);
        const apart_all = gft.wordsApart(want, all);
        const ok = want.len == got.len and want.len == all.len and finite == want.len and apart == 0 and apart_all == 0 and
            calls == gft.layers * gft.prompt_forwards and declined == gft.layers * gft.decode_forwards and bad_rows == 0 and bad_all == 0;
        std.debug.print("hy4f qb rope fused route={any} act={s} logits={d} finite={d} differing={d} differing_with_all={d} fused_calls={d} declined={d} {s}\n", .{ route, @tagName(act), want.len, finite, apart, apart_all, calls, declined, if (ok) "PASS" else "FAIL" });
        try testing.expectEqual(want.len, got.len);
        try testing.expectEqual(want.len, all.len);
        try testing.expectEqual(want.len, finite);
        try testing.expectEqual(@as(usize, 0), apart);
        try testing.expectEqual(@as(usize, 0), apart_all);
        // fused at both prompt chunks of every layer, declined at the decode and verify rows
        try testing.expectEqual(@as(u64, gft.layers * gft.prompt_forwards), calls);
        try testing.expectEqual(@as(u64, gft.layers * gft.decode_forwards), declined);
        try testing.expectEqual(@as(usize, 0), bad_rows);
        try testing.expectEqual(@as(usize, 0), bad_all);
        if (route and act == .bfloat16) base = want;
    };
    // red: the route options at bf16 with the fused finish's fallback frequency (turboexl3's planted near match)
    gft.setRoute(m, true);
    hc_mod.mixes_min_rows = 1;
    m.act = .bfloat16;
    m.cfg.qb_rope_fused = true;
    try t3.hy4f_qrope.plant(.freq_ln);
    const red = try f.sequence();
    t3.hy4f_qrope.unplant();
    const moved = gft.wordsApart(base, red);
    std.debug.print("hy4f qb rope fused red planted=freq_ln differing={d}/{d} {s}\n", .{ moved, base.len, if (moved > 0) "PASS" else "FAIL" });
    try testing.expect(moved > 0);
}

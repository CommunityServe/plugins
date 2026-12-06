//! The fused SwiGLU (src/swiglu_fused.zig): the forward with the SwiGLU in up's finish against the forward without it,
//! every logit word for word. The fixture is gate_fused_test.zig's (`GateFixture`) with layer 0's dense MLP and every
//! layer's shared expert (gate, up and down) made random K6 EXL3 linears on its stand-in for turboexl3_hy4f's table as
//! well, so their SwiGLU runs turboexl3 as on a pack: 4 sites a forward (layer 0's dense MLP, 3 shared experts). Its
//! schedule (a 40-row prompt chunk on `linear`'s matmul path, a 20-row chunk on its register path, three decode steps on
//! its decode launch, a 6-row DFly2 verify forward on the chain's lean GEMV): the fused call at both prompt chunks of
//! every site, declined at the decode and verify rows (no decode-row finish in this build), its fused and declined
//! counts printed by row count. Arms: every option off and the route options on (`gft.setRoute`; the one-pass
//! hyper-connections on the chunks: `hc.mixes_min_rows = 1`), each with the projections' rows in bf16 (a bf16 pack's
//! `act`) and in f32 (an f32 pack's); in each the option alone and with the fused gate as well. Red: the fused finish
//! with the gate and up swapped (turboexl3's planted fault) must move the logits.

const std = @import("std");
const gt = @import("gpu_tests.zig");
const pf_reuse = @import("pf_reuse.zig");
const model_mod = @import("model.zig");
const gate_fused = @import("gate_fused.zig");
const swiglu_fused = @import("swiglu_fused.zig");
const gft = @import("gate_fused_test.zig");
const hc_mod = @import("hc.zig");
const t3 = @import("turboexl3");

const testing = std.testing;

/// The SwiGLU sites of a forward: layer 0's dense MLP and the shared experts of the other three layers
const sites = gft.layers;

test "hy4f gpu: swiglu fused: the SwiGLU finish gives every logit of the option off word for word (a 40-row and a 20-row prompt chunk, three decode steps, a 6-row verify forward), alone and with the fused gate, every option off and with the route options on, the rows bf16 and f32; red: the gate and up swapped moves them" {
    if (gt.skip()) return error.SkipZigTest;
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    const f = try gft.GateFixture.init(.{ .mlp_exl3 = true });
    defer f.deinit();
    const m = &f.loaded().m;
    const saved = gft.Saved.of(m);
    defer saved.restore(m);
    // the one-pass hyper-connections on the 40- and 20-row prompt chunks (past `hc.pre_max_rows`)
    const keep_min = hc_mod.mixes_min_rows;
    defer hc_mod.mixes_min_rows = keep_min;
    defer t3.hy4f_swiglu.unplant();
    var base: []u32 = &.{};
    for ([_]bool{ false, true }) |route| for ([_]model_mod.Dtype{ .bfloat16, .float32 }) |act| {
        gft.setRoute(m, route);
        hc_mod.mixes_min_rows = if (route) 1 else keep_min;
        m.act = act;
        m.cfg.gate_fused = false;
        m.cfg.swiglu_fused = false;
        const s0 = .{ swiglu_fused.calls, swiglu_fused.declined, gate_fused.calls };
        const want = try f.sequence();
        try testing.expectEqual(s0[0], swiglu_fused.calls);
        try testing.expectEqual(s0[1], swiglu_fused.declined);
        // the option alone: the gate's finish stays the chain
        m.cfg.swiglu_fused = true;
        var tally: gft.Tally = undefined;
        const got = try f.sequenceTally(&tally);
        const calls = swiglu_fused.calls - s0[0];
        const declined = swiglu_fused.declined - s0[1];
        try testing.expectEqual(s0[2], gate_fused.calls);
        // every site fused at both prompt chunks, declined at the decode steps' and the verify's rows
        const bad_rows = gft.printTally("hy4f swiglu fused", route, act, &tally, 2, sites, false);
        // with the fused gate as well
        m.cfg.gate_fused = true;
        var tally_both: gft.Tally = undefined;
        const both = try f.sequenceTally(&tally_both);
        const bad_both = gft.printTally("hy4f swiglu fused with gate", route, act, &tally_both, 2, sites, false) + gft.printTally("hy4f swiglu fused with gate: gate", route, act, &tally_both, 0, gft.layers, false);
        m.cfg.gate_fused = false;
        m.cfg.swiglu_fused = false;
        const gate_calls = gate_fused.calls - s0[2];
        var finite: usize = 0;
        for (want) |w| finite += @intFromBool(std.math.isFinite(@as(f32, @bitCast(w))));
        const apart = gft.wordsApart(want, got);
        const apart_both = gft.wordsApart(want, both);
        const ok = want.len == got.len and want.len == both.len and finite == want.len and apart == 0 and apart_both == 0 and
            calls == sites * gft.prompt_forwards and declined == sites * gft.decode_forwards and gate_calls == gft.layers * gft.prompt_forwards and bad_rows == 0 and bad_both == 0;
        std.debug.print("hy4f swiglu fused route={any} act={s} logits={d} finite={d} differing={d} differing_with_gate_fused={d} fused_calls={d} declined={d} gate_fused_calls={d} {s}\n", .{ route, @tagName(act), want.len, finite, apart, apart_both, calls, declined, gate_calls, if (ok) "PASS" else "FAIL" });
        try testing.expectEqual(want.len, got.len);
        try testing.expectEqual(want.len, both.len);
        try testing.expectEqual(want.len, finite);
        try testing.expectEqual(@as(usize, 0), apart);
        try testing.expectEqual(@as(usize, 0), apart_both);
        // prompt rows alone (no decode-row finish in this build): the decode steps' and the verify's rows decline
        try testing.expectEqual(@as(u64, sites * gft.prompt_forwards), calls);
        try testing.expectEqual(@as(u64, sites * gft.decode_forwards), declined);
        try testing.expectEqual(@as(u64, gft.layers * gft.prompt_forwards), gate_calls);
        try testing.expectEqual(@as(usize, 0), bad_rows);
        try testing.expectEqual(@as(usize, 0), bad_both);
        if (route and act == .bfloat16) base = want;
    };
    // red: the route options at bf16 with the fused finish's gate and up swapped (turboexl3's planted fault)
    gft.setRoute(m, true);
    hc_mod.mixes_min_rows = 1;
    m.act = .bfloat16;
    m.cfg.swiglu_fused = true;
    try t3.hy4f_swiglu.plant(.swapped);
    const red = try f.sequence();
    t3.hy4f_swiglu.unplant();
    const moved = gft.wordsApart(base, red);
    std.debug.print("hy4f swiglu fused red planted=swapped differing={d}/{d} {s}\n", .{ moved, base.len, if (moved > 0) "PASS" else "FAIL" });
    try testing.expect(moved > 0);
}

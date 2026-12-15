//! `NVFP4_DS41_PF_INT8`'s one owner (`pf_int8.Plan`, the model's `Table`): every path that once built int8
//! weights inside a request, outside the bill, now finds no table entry and runs the exact path. On the release's
//! shapes (`decode/fixture.zig`): the whole model's six layers, CED split at 3, and a pair worker's layers 20 and 21.

const std = @import("std");
const env = @import("../../env.zig");
const mlx = @import("mlx_serve").mlx;
const device = @import("mlx_serve").mlx_device;
const dsv41 = @import("../deepseek_v41.zig");
const pfint8 = @import("pf_int8.zig");
const fixture = @import("../decode/fixture.zig");

const testing = std.testing;
const A = mlx.mlx_array;

fn skip() bool {
    return !mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable();
}

fn tokens(n: usize, salt: usize, vocab: usize) ![]u32 {
    const p = try testing.allocator.alloc(u32, n);
    for (p, 0..) |*t, i| t.* = @intCast((i * 7919 + salt * 104729 + 11) % vocab);
    return p;
}

fn evalFree(x: A) !void {
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_array_eval(x));
}

/// The whole-model fixture at level 4: its table holds the encoder layers' (0..2) five slots, 15 weights.
fn full4(seed: u64) !*fixture.Fixture {
    const fx = try fixture.Fixture.initFull(testing.allocator, 8, 1024, seed);
    errdefer fx.deinit();
    try testing.expectEqual(@as(?usize, 3), fx.m.ced_split);
    try testing.expectEqual(@as(usize, 3), fx.m.trunk8.plan.layers);
    try testing.expectEqual(@as(usize, 15), fx.m.trunk8.count());
    return fx;
}

test "dsv41 pf int8 eligibility T1: with CED=0 a 1,200-row prompt runs the decoder layers wide, and they run exact: no int8 weight is made after load" {
    if (skip()) return error.SkipZigTest;
    const lv = env.override(.NVFP4_DS41_PF_INT8, "4");
    defer lv.restore();
    const ced = env.override(.NVFP4_DS41_CED, "0");
    defer ced.restore();
    dsv41.resetCedEnvForTest();
    defer dsv41.resetCedEnvForTest();
    const fx = try full4(1);
    defer fx.deinit();
    const p = try tokens(1200, 1, fx.m.vocab);
    defer testing.allocator.free(p);
    const live = pfint8.live.load(.monotonic);
    const calls = pfint8.trunk_calls.load(.monotonic);
    try dsv41.reset(fx.m, testing.allocator);
    try evalFree(try dsv41.extendResumable(fx.m, testing.allocator, p, null));
    try testing.expect(pfint8.trunk_calls.load(.monotonic) > calls); // the encoder layers ran int8
    try testing.expectEqual(live, pfint8.live.load(.monotonic));
    try testing.expectEqual(@as(usize, 15), fx.m.trunk8.count());
}

test "dsv41 pf int8 eligibility T2: with CED on, a 1,200-row prompt that wants every row's logits runs the decoder layers wide, and they run exact: no int8 weight is made after load" {
    if (skip()) return error.SkipZigTest;
    const lv = env.override(.NVFP4_DS41_PF_INT8, "4");
    defer lv.restore();
    const fx = try full4(2);
    defer fx.deinit();
    const p = try tokens(1200, 2, fx.m.vocab);
    defer testing.allocator.free(p);
    const live = pfint8.live.load(.monotonic);
    try dsv41.reset(fx.m, testing.allocator);
    try evalFree(try dsv41.extendAllResumable(fx.m, testing.allocator, p));
    try testing.expectEqual(live, pfint8.live.load(.monotonic));
    try testing.expectEqual(@as(usize, 15), fx.m.trunk8.count());
}

test "dsv41 pf int8 eligibility T3: a two-Mac pair worker is inert (single-Mac only): nothing is built at load or by a wide call on its layers" {
    if (skip()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const lv = env.override(.NVFP4_DS41_PF_INT8, "4");
    defer lv.restore();
    const live = pfint8.live.load(.monotonic);
    const fx = try fixture.Fixture.init(gpa, .{ .lo = 20, .hi = 22, .experts = 8, .ctx = 0, .experts_fp4 = true });
    defer fx.deinit();
    try testing.expect(fx.m.pair != null);
    try testing.expect(!fx.m.trunk8.plan.on());
    try testing.expect(std.mem.indexOf(u8, fx.m.trunk8.plan.inert.?, "single-Mac only") != null);
    var sc = dsv41.Scope.init(gpa, fx.m.s);
    defer sc.deinit();
    const x = try fx.normal(&.{ 1024, @intCast(fx.m.cfg.hidden_size) }, .bfloat16, 0, 1);
    defer _ = mlx.mlx_array_free(x);
    const calls = pfint8.trunk_calls.load(.monotonic);
    const pj = try dsv41.qkvRows(&sc, fx.m, fx.layer(20), x);
    try dsv41.evalAll(&.{ pj.q, pj.kv });
    try testing.expectEqual(calls, pfint8.trunk_calls.load(.monotonic));
    try testing.expectEqual(live, pfint8.live.load(.monotonic));
}

test "dsv41 pf int8 eligibility T4: the bill holds what the load builds (levels 3 and 4); a builder planted one layer past the plan fails the load" {
    if (skip()) return error.SkipZigTest;
    for ([_][:0]const u8{ "3", "4" }, [_]usize{ 6, 15 }) |v, n| {
        const lv = env.override(.NVFP4_DS41_PF_INT8, v.ptr);
        defer lv.restore();
        const fx = try fixture.Fixture.initFull(testing.allocator, 8, 1024, 4);
        defer fx.deinit();
        try testing.expectEqual(n, fx.m.trunk8.count());
        try testing.expectEqual(pfint8.residentBytes(&fx.m.cfg), fx.m.trunk8.bytes());
    }
    const lv = env.override(.NVFP4_DS41_PF_INT8, "4");
    defer lv.restore();
    const live = pfint8.live.load(.monotonic);
    pfint8.plan_plant = true;
    defer pfint8.plan_plant = false;
    try testing.expectError(error.Dsv41Int8OverBill, fixture.Fixture.initFull(testing.allocator, 8, 1024, 4));
    try testing.expectEqual(live, pfint8.live.load(.monotonic));
}

test "dsv41 pf int8 eligibility T5: load, unload, load: the unload frees every int8 weight, and the second load builds its own from its own weights" {
    if (skip()) return error.SkipZigTest;
    const lv = env.override(.NVFP4_DS41_PF_INT8, "4");
    defer lv.restore();
    const live = pfint8.live.load(.monotonic);
    {
        const fx = try full4(5);
        try testing.expectEqual(live + 15, pfint8.live.load(.monotonic));
        fx.deinit();
    }
    try testing.expectEqual(live, pfint8.live.load(.monotonic));
    const fx = try full4(6);
    defer fx.deinit();
    try testing.expectEqual(live + 15, pfint8.live.load(.monotonic));
    // Each entry is this model's: the same codes as a fresh int8 weight of its own linear.
    var sc = dsv41.Scope.init(testing.allocator, fx.m.s);
    defer sc.deinit();
    for (0..3) |li| {
        var w = (try pfint8.weightOf(&sc, &fx.layer(li).wq_b)).?;
        defer w.deinit();
        var eq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(eq);
        try mlx.check(mlx.mlx_array_equal(&eq, w.wq, fx.m.trunk8.get(li, .wq_b).?.kit.wq, false, sc.s));
        try mlx.check(mlx.mlx_array_eval(eq));
        var same: bool = false;
        try mlx.check(mlx.mlx_array_item_bool(&same, eq));
        try testing.expect(same);
    }
}

test "dsv41 pf int8 eligibility T6: with CED=0 a perplexity window (every row's logits, a fresh state, 2,048 rows) runs the decoder layers exact: no int8 weight is made after load" {
    if (skip()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const lv = env.override(.NVFP4_DS41_PF_INT8, "4");
    defer lv.restore();
    const ced = env.override(.NVFP4_DS41_CED, "0");
    defer ced.restore();
    dsv41.resetCedEnvForTest();
    defer dsv41.resetCedEnvForTest();
    const fx = try full4(7);
    defer fx.deinit();
    const p = try tokens(2048, 7, fx.m.vocab);
    defer gpa.free(p);
    const live = pfint8.live.load(.monotonic);
    var st = try dsv41.initState(fx.m, gpa);
    defer st.deinit();
    try evalFree(try dsv41.extend(fx.m, gpa, &st, p, .all));
    try testing.expectEqual(live, pfint8.live.load(.monotonic));
}

test "dsv41 pf int8 preset: precision lossy picks level 5 (HINT8-RF) with no PF_INT8 set and bills its wide pass on a NAX machine; PF_INT8 and the prefill stack off win over it" {
    const lev = @import("../levers.zig");
    const C = struct {
        hidden_size: u32 = 5120,
        dsv4_q_lora_rank: u32 = 1280,
        num_attention_heads: u32 = 64,
        head_dim: u32 = 512,
        dsv4_o_groups: u32 = 8,
        dsv4_o_lora_rank: u32 = 1024,
        moe_intermediate_size: u32 = 2304,
    };
    const c = C{};
    const rows: u64 = 38656;
    const unset = env.override(.NVFP4_DS41_PF_INT8, null);
    defer unset.restore();
    const stack = env.override(.NVFP4_DS41_STACK_PREFILL, null);
    defer stack.restore();
    const lossy = env.override(.NVFP4_DS41_PRECISION, "lossy");
    defer {
        lossy.restore();
        lev.refresh();
    }
    lev.refresh();
    // The plan's facts given (a NAX GPU): the same on any device. Level 5 bills level 4's 120,852 bytes a row of a wide
    // pass and the next layer's held wq_a+wkv codes (5,120 + 4).
    try testing.expectEqual(pfint8.HINT8_LEVEL, pfint8.levelOf(&c));
    try testing.expectEqual(rows * 125_976, pfint8.Plan.of(pfint8.levelOf(&c), 1, .{}).transientBytes(&c, rows, 2048));
    {
        const pin = env.override(.NVFP4_DS41_PF_INT8, "4");
        defer pin.restore();
        try testing.expectEqual(@as(u32, 4), pfint8.levelOf(&c));
        try testing.expectEqual(rows * 120_852, pfint8.Plan.of(pfint8.levelOf(&c), 1, .{}).transientBytes(&c, rows, 2048));
    }
    {
        const off = env.override(.NVFP4_DS41_STACK_PREFILL, "0");
        defer {
            off.restore();
            lev.refresh();
        }
        lev.refresh();
        try testing.expectEqual(@as(u32, 0), pfint8.levelOf(&c));
    }
}

test "dsv41 pf int8 pack defaults: a pack that stores the HINT8 trunk serves level 5 and its bf16 head with no environment set; a native pack stays lossless with the 8-bit head; HEAD8 or the precision set wins" {
    const lev = @import("../levers.zig");
    const Marked = struct {
        dsv41_hint8_trunk: bool = true,
        dsv41_hint8_layers: u32 = 20,
    };
    const Native = struct {
        dsv41_hint8_trunk: bool = false,
        dsv41_hint8_layers: u32 = 0,
    };
    const marked = Marked{};
    const native = Native{};
    const pf = env.override(.NVFP4_DS41_PF_INT8, null);
    defer pf.restore();
    const h8 = env.override(.NVFP4_DS41_HEAD8, null);
    defer h8.restore();
    const pr = env.override(.NVFP4_DS41_PRECISION, null);
    defer pr.restore();
    const ds = env.override(.NVFP4_DS41_STACK_DECODE, null);
    defer ds.restore();
    const sp = env.override(.NVFP4_DS41_STACK_PREFILL, null);
    defer sp.restore();
    lev.refresh();
    defer lev.refresh();
    // No environment: the marked pack's composition, and the native pack's defaults.
    try testing.expectEqual(pfint8.HINT8_LEVEL, pfint8.levelOf(&marked));
    try testing.expect(!pfint8.head8Of(&marked));
    try testing.expectEqual(@as(u32, 0), pfint8.levelOf(&native));
    try testing.expect(pfint8.head8Of(&native));
    // HEAD8 set wins either way on the marked pack; on the native pack it is the lever as always.
    {
        const o = env.override(.NVFP4_DS41_HEAD8, "1");
        defer o.restore();
        try testing.expect(pfint8.head8Of(&marked));
        try testing.expectEqual(pfint8.HINT8_LEVEL, pfint8.levelOf(&marked));
    }
    {
        const o = env.override(.NVFP4_DS41_HEAD8, "0");
        defer o.restore();
        try testing.expect(!pfint8.head8Of(&native));
    }
    // The precision set (lossless too) chooses both: the lever defaults, the 8-bit head and no int8 trunk.
    {
        const o = env.override(.NVFP4_DS41_PRECISION, "lossless");
        defer {
            o.restore();
            lev.refresh();
        }
        lev.refresh();
        try testing.expect(pfint8.head8Of(&marked));
        try testing.expectEqual(@as(u32, 0), pfint8.levelOf(&marked));
    }
}

test "dsv41 pf int8 settings line: a pack that stores the HINT8 trunk reads precision=lossy by its marker; PF_INT8 or the precision set, or a native pack, reads the environment's" {
    const lev = @import("../levers.zig");
    const Marked = struct {
        dsv41_hint8_trunk: bool = true,
        dsv41_hint8_layers: u32 = 20,
    };
    const Native = struct {
        dsv41_hint8_trunk: bool = false,
        dsv41_hint8_layers: u32 = 0,
    };
    const marked = Marked{};
    const native = Native{};
    const pf = env.override(.NVFP4_DS41_PF_INT8, null);
    defer pf.restore();
    const pr = env.override(.NVFP4_DS41_PRECISION, null);
    defer pr.restore();
    const sp = env.override(.NVFP4_DS41_STACK_PREFILL, null);
    defer sp.restore();
    lev.refresh();
    defer lev.refresh();
    var buf: [4096]u8 = undefined;
    // No environment: the marked pack's line names the marker and its level; the native pack's reads lossless.
    try testing.expectEqual(@as(?u32, pfint8.HINT8_LEVEL), pfint8.markerLevel(&marked));
    const ml = lev.settingsLine(&buf, .{ .pf_int8 = pfint8.markerLevel(&marked) });
    try testing.expect(std.mem.startsWith(u8, ml, "[dsv41] settings: precision=lossy (the pack's hint8_trunk marker: PF_INT8=5) "));
    try testing.expect(std.mem.endsWith(u8, ml, " accept=exact"));
    try testing.expectEqual(@as(?u32, null), pfint8.markerLevel(&native));
    try testing.expect(std.mem.startsWith(u8, lev.settingsLine(&buf, .{ .pf_int8 = pfint8.markerLevel(&native) }), "[dsv41] settings: precision=lossless "));
    // PF_INT8 set: the environment chooses, the marker nothing; the line names the variable.
    {
        const o = env.override(.NVFP4_DS41_PF_INT8, "4");
        defer o.restore();
        lev.refresh();
        try testing.expectEqual(@as(?u32, null), pfint8.markerLevel(&marked));
        const l = lev.settingsLine(&buf, .{ .pf_int8 = pfint8.markerLevel(&marked) });
        try testing.expect(std.mem.startsWith(u8, l, "[dsv41] settings: precision=lossless "));
        try testing.expect(std.mem.indexOf(u8, l, "PF_INT8=4") != null);
    }
    // The precision set: the environment's lossy preset, its acceptance.
    {
        const o = env.override(.NVFP4_DS41_PRECISION, "lossy");
        defer o.restore();
        lev.refresh();
        try testing.expectEqual(@as(?u32, null), pfint8.markerLevel(&marked));
        try testing.expect(std.mem.startsWith(u8, lev.settingsLine(&buf, .{ .pf_int8 = pfint8.markerLevel(&marked) }), "[dsv41] settings: precision=lossy stacks_off="));
    }
}

test "dsv41 routed bank: the experts' format is the served bank's, gate and up fused at load (gate unset) or gate alone; none where no bank was loaded" {
    const none: A = .{ .ctx = null };
    const w = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(w);
    const mx4: dsv41.QuantParams = .{ .mode = .mxfp4, .bits = 4, .group_size = 32 };
    // 1214's banks: gate and up fused into gu, gate and up unset.
    const fused: dsv41.Experts = .{ .gate = .{ .w = none }, .up = .{ .w = none }, .down = .{ .w = w, .qp = mx4 }, .gu = .{ .w = w, .qp = mx4 } };
    const b = dsv41.routedBank(&fused) orelse return error.NoBank;
    try testing.expectEqual(dsv41.QuantParams{ .mode = .mxfp4, .bits = 4, .group_size = 32 }, b.qp);
    // Gate and up apart: the gate bank.
    const apart: dsv41.Experts = .{ .gate = .{ .w = w, .qp = mx4 }, .up = .{ .w = w, .qp = mx4 }, .down = .{ .w = w, .qp = mx4 } };
    try testing.expectEqual(@as(u32, 4), dsv41.routedBank(&apart).?.qp.bits);
    // A streamed bank or an outside quant plugin's weights: no in-memory bank.
    const streamed: dsv41.Experts = .{ .gate = .{ .w = none }, .up = .{ .w = none }, .down = .{ .w = none } };
    try testing.expect(dsv41.routedBank(&streamed) == null);
}

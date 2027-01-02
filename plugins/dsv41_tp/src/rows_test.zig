//! The launches of 2 to 6 rows (narrow.zig), each against the separate launches of its rows, a row at a time, at the release's widths: the same raw words,
//! or, where they round apart from today's, no further from float64. Each with planted faults that must show. On a Mac's GPU only.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const device = kit.mlx_device;
const dsv41 = @import("deepseek_v41/deepseek_v41.zig");
const batch = @import("deepseek_v41/batch.zig");
const narrow = @import("deepseek_v41/narrow.zig");
const inside = @import("deepseek_v41/inside.zig");
const dspark = @import("deepseek_v41/dspark.zig");
const dkern = @import("deepseek_v41/decode/decode.zig");
const lone = @import("lone_test.zig");
const batch_test = @import("batch_test.zig");
const Rig = batch_test.Rig;
const digest = @import("draft_test.zig").digest;
const fp4 = dkern.moe_fp4;
const testing = std.testing;

const A = mlx.mlx_array;
const Scope = dsv41.Scope;
const gpa = std.heap.c_allocator;
const d = 5120;

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn cut(sc: *Scope, sp: *const dsv41.Split, i: usize) !dsv41.Split {
    return .{ .pre = try sc.slice(sp.pre, 0, i, i + 1), .post = try sc.slice(sp.post, 0, i, i + 1), .comb = try sc.slice(sp.comb, 0, i, i + 1) };
}

/// The rows' launches joined.
fn joined(sc: *Scope, comptime n: usize, rows: []const [n]A) ![n]A {
    var out: [n]A = undefined;
    for (&out, 0..) |*o, j| {
        var xs: [narrow.most]A = undefined;
        for (rows, xs[0..rows.len]) |r, *x| x.* = r[j];
        o.* = try sc.concat(xs[0..rows.len], 0);
    }
    return out;
}

/// Stream, router and picks of 2 to 6 rows in one launch, against each row's own (`FFN_PRE_LONE_SOURCE`) and the text of all shapes. Every other round has
/// no gate, so the biases alone order the experts, with many equal keys. Planted: a row that reads its neighbour's logits, part of the experts'
/// sum or picks' place, and one that arrives at another row's counter.
pub fn router(comptime P: type, comptime pack: anytype) !void {
    inside.waits_off = true;
    defer inside.waits_off = false;
    var b: lone.Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    defer narrow.set(true);
    const right = b.m.dec.ffn_pre_rows;
    const S = dsv41.FFN_PRE_ROWS_SOURCE;
    const faults = .{
        .{ "logits + size_t(l) * E + e, metal", "logits + size_t(l > 0 ? l - 1 : l) * E + e, metal" },
        .{ "float(y[size_t(l) * D + d])", "float(y[size_t(l > 0 ? l - 1 : l) * D + d])" },
        .{ "    idx[l * TOPK + e] = pick;", "    idx[l * TOPK + e] = l == 1 ? pick ^ 1u : pick;" },
        .{ "cp[j] = cpre[l * HC + j]", "cp[j] = cpre[j]" },
    };
    var wrong: [faults.len]mlx.mlx_fast_metal_kernel = undefined;
    inline for (faults, &wrong) |f, *k| k.* = try dsv41.buildKernel("dsv41tp_dec_ffn_pre_rows_fault", &dsv41.FFN_PRE_INS, &dsv41.FFN_PRE_OUTS, comptime dsv41.patched(S, f[0], f[1]), "");
    defer for (wrong) |k| {
        _ = mlx.mlx_fast_metal_kernel_free(k);
    };
    var seen: [faults.len]usize = @splat(0);
    var launches: usize = 0;
    for (0..4) |round| for (narrow.least..narrow.most + 1) |n| {
        errdefer std.debug.print("rows: the router of {d} rows, round {d}\n", .{ n, round });
        var sc = b.scope();
        defer sc.deinit();
        var f = try lone.front(&b, &sc, 384);
        f.x = try b.bf(&sc, &.{ ci(n), 4, d });
        f.y = try b.bf(&sc, &.{ ci(n), d });
        f.sa = try dsv41.hcSplitWide(&sc, &b.m, try b.f32s(&sc, &.{ ci(n), 24 }), try dsv41.hcEps(&sc, &b.m));
        if (round % 2 == 1) {
            f.ly.gate_w = try sc.zeros(&.{ 384, d }, .bfloat16);
            var bias: [384]f32 = undefined;
            for (&bias) |*v| v.* = @as(f32, @floatFromInt(b.rnd.random().uintLessThan(u32, 9))) / 4;
            f.ly.gate_bias = try sc.keep(mlx.mlx_array_new_data(&bias, &[_]c_int{ 1, 384 }, 2, .float32));
        }
        var each: [narrow.most][7]A = undefined;
        for (each[0..n], 0..) |*o, i| {
            sc.lone = true;
            defer sc.lone = false;
            const sp = try cut(&sc, &f.sa, i);
            try testing.expect(try dsv41.ffnPreOne(&sc, &b.m, &f.ly, try sc.slice(f.x, 0, i, i + 1), try sc.slice(f.y, 0, i, i + 1), &sp, o));
        }
        const want = try joined(&sc, 7, each[0..n]);
        var got: [7]A = undefined;
        for ([_]mlx.mlx_fast_metal_kernel{ b.m.dec.ffn_pre, right }) |k| {
            b.m.dec.ffn_pre_rows = k;
            defer b.m.dec.ffn_pre_rows = right;
            try testing.expect(try dsv41.ffnPreOne(&sc, &b.m, &f.ly, f.x, f.y, &f.sa, &got));
            try lone.expectSame(&want, &got);
        }
        // Launches side by side count on words of their own.
        var many: [12][7]A = undefined;
        for (&many) |*o| try testing.expect(try dsv41.ffnPreOne(&sc, &b.m, &f.ly, f.x, f.y, &f.sa, o));
        try dsv41.evalAll(@as(*[12 * 7]A, @ptrCast(&many)));
        for (&many) |*o| try lone.expectSame(&want, o);
        launches += 1;
        for (wrong, &seen) |k, *s| {
            b.m.dec.ffn_pre_rows = k;
            defer b.m.dec.ffn_pre_rows = right;
            try testing.expect(try dsv41.ffnPreOne(&sc, &b.m, &f.ly, f.x, f.y, &f.sa, &got));
            s.* += @intFromBool(try lone.differs(&want, &got) != null);
        }
    };
    std.debug.print("rows: the router's faults seen in {any} of {d} launches\n", .{ seen, launches });
    for (seen) |s| try testing.expect(s > 0);
}

/// Which experts the rows pick: a row's own six all apart, as they come, the same six in another order, or one expert in every slot of every row, which
/// takes more slots than a pass has.
const Picks = enum { apart, mixed, alike, one };

/// The rows' picks, `k` a row: no expert twice, some in common, all in common, or one expert for every pick.
fn deal(rnd: std.Random, kind: Picks, order: []u32, k: usize, picks: []u32) void {
    const last: u32 = @intCast(order.len - 1);
    rnd.shuffle(u32, order);
    for (0..picks.len / k) |r| {
        switch (kind) {
            .apart => {},
            .mixed => rnd.shuffle(u32, order),
            .alike => rnd.shuffle(u32, order[0..k]),
            .one => @memset(order[0..k], last),
        }
        @memcpy(picks[r * k ..][0..k], order[if (kind == .apart) r * k else 0..][0..k]);
    }
}

/// Layer 0 with `n` routed experts and a shared one of the release's widths.
fn expertLayer(b: anytype, sc: *Scope, n: c_int) !dsv41.Layer {
    var ly = b.m.layers[0];
    const gu = try b.fp4(sc, &.{ n, 2 * lone.wide }, d);
    const down = try b.fp4(sc, &.{ n, d }, lone.wide);
    ly.experts.gu = .{ .w = gu.w, .s = gu.s, .qp = gu.qp };
    ly.experts.down = .{ .w = down.w, .s = down.s, .qp = down.qp };
    ly.experts.views = null;
    ly.experts.nib = null; // These banks have their own scales.
    ly.shared_gu = try b.fp8(sc, &.{2 * lone.wide}, d);
    ly.shared[2] = try b.fp8(sc, &.{d}, lone.wide);
    return ly;
}

fn unitOf(sc: *Scope, n: usize) !dsv41.Split {
    return .{ .pre = try sc.zeros(&.{ ci(n), 1, d }, .bfloat16), .post = try sc.ones(&.{ ci(n), 1 }, .float32), .comb = try sc.zeros(&.{ ci(n), 1, 1 }, .float32) };
}

/// `s` with two scales a byte, the even one low, packed on the CPU: no part of `moe_nax.packScales`.
fn halved(sc: *Scope, s: A) !A {
    try dsv41.evalAll(&.{s});
    const n = mlx.mlx_array_size(s);
    const from = (mlx.mlx_array_data_uint8(s) orelse return error.NoData)[0..n];
    const to = try gpa.alloc(u8, n / 2);
    defer gpa.free(to);
    for (to, 0..) |*o, i| {
        std.debug.assert(from[2 * i] >> 4 == 7 and from[2 * i + 1] >> 4 == 7);
        o.* = from[2 * i] & 15 | from[2 * i + 1] << 4;
    }
    const sh = mlx.getShape(s);
    return sc.keep(mlx.mlx_array_new_data(to.ptr, &[_]c_int{ sh[0], sh[1], @divExact(sh[2], 2) }, 3, .uint8));
}

/// Compare with the separate gate/up and down products on the original byte scales at every boundary.
/// Swapping either product's scale nibbles must change a word exactly where packed scales are used.
pub fn packedExperts(comptime P: type, comptime pack: anytype) !void {
    var b: lone.Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    const m = &b.m;
    const n_experts = 24;
    const k = 6;
    const most = 33;
    var banks = b.scope();
    defer banks.deinit();
    var ly = try expertLayer(&b, &banks, n_experts);
    ly.experts.nib = .{ try halved(&banks, ly.experts.gu.?.s), try halved(&banks, ly.experts.down.s) };
    var kern = m.dec.moe_fp4;
    kern.lim = try banks.keep(mlx.mlx_array_new_data(&[_]f32{0.01}, &[_]c_int{1}, 1, .float32));
    const wrong_half = try fp4.Few.buildNib("_nib_fault", comptime dsv41.patched(fp4.NIB_HEADER, "(4u * (i & 1u))", "(4u * (~i & 1u))"));
    defer for (wrong_half) |w| {
        _ = mlx.mlx_fast_metal_kernel_free(w);
    };
    var faults: [2]fp4.Kernels = @splat(kern);
    for (fp4.Few.nib_names, 0..) |name, i| {
        const up = std.mem.endsWith(u8, name, "up");
        faults[if (up) 0 else 1].few.nib[i] = wrong_half[i];
    }
    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8, 16, 32, most }) |n| for (std.enums.values(Picks)) |kind| {
        if (kind == .apart and n * k > n_experts) continue;
        errdefer std.debug.print("rows: packed experts at {d} rows, picks {t}\n", .{ n, kind });
        var sc = b.scope();
        defer sc.deinit();
        var order: [n_experts]u32 = undefined;
        for (&order, 0..) |*o, e| o.* = @intCast(e);
        var picks: [most * k]u32 = undefined;
        deal(b.rnd.random(), kind, &order, k, picks[0 .. n * k]);
        const x = try b.bf(&sc, &.{ ci(n), d });
        const idx = try sc.keep(mlx.mlx_array_new_data(&picks, &[_]c_int{ ci(n), k }, 2, .uint32));
        const wts = try b.f32s(&sc, &.{ ci(n), k });
        const unit = try unitOf(&sc, n);
        const g = fp4.upArgs(m, &ly, x, idx, wts, fp4.twin_rows) orelse return error.Declined;
        const want = [_]A{try plainExperts(&sc, kern, &ly, g, x, idx, wts, &unit)};
        for (faults) |f| {
            const other = try lone.differs(&want, &.{try fp4.fused(&sc, m, f, &ly, x, idx, wts, &unit, .{ .ctx = null }) orelse return error.Declined});
            try testing.expectEqual(n <= 32, other != null);
        }
        try lone.expectSame(&want, &.{try fp4.fused(&sc, m, kern, &ly, x, idx, wts, &unit, .{ .ctx = null }) orelse return error.Declined});
    };
}

/// The largest distance of a row of `width` numbers of `got` from `want`'s, as a share of the row's length.
fn farthest(sc: *Scope, width: usize, want: A, got: A) !f64 {
    const two = [2]A{ try sc.astype(want, .float32), try sc.astype(got, .float32) };
    try dsv41.evalAll(&two);
    try testing.expectEqualSlices(c_int, mlx.getShape(two[0]), mlx.getShape(two[1]));
    const n = mlx.mlx_array_size(two[0]);
    const w = (mlx.mlx_array_data_float32(two[0]) orelse return error.NoData)[0..n];
    const g = (mlx.mlx_array_data_float32(two[1]) orelse return error.NoData)[0..n];
    var worst: f64 = 0;
    var at: usize = 0;
    while (at < n) : (at += width) {
        var off: f64 = 0;
        var all: f64 = 0;
        for (w[at..][0..width], g[at..][0..width]) |p, q| {
            off += (@as(f64, p) - q) * (@as(f64, p) - q);
            all += @as(f64, p) * p;
        }
        try testing.expect(all > 0);
        worst = @max(worst, @sqrt(off / all));
    }
    return worst;
}

/// One user's `wo_a` of 2 to 8 rows from its codes in blocks, with a position a row and with the first row's alone, against the ordinary projection
/// without the extra layout. Planted: a product that reads the neighbour group's heads, and heads roped back by the position of the row before.
pub fn fewOutput(comptime P: type, comptime pack: anytype) !void {
    var b: lone.Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    const wo_a = dkern.wo_a;
    const m = &b.m;
    const each = m.batch.wo_a orelse return error.NoRowsKernel;
    const saved = m.dec.wo_a_few;
    const right = try wo_a.Few.build();
    defer right.deinit();
    var wrong: [2]wo_a.Few = @splat(right);
    wrong[0].product = try dsv41.buildKernel("dsv41tp_dec_wo_a_blocks_fault", &.{ "x", "w", "scales" }, &.{"y"}, comptime dsv41.patched(dkern.wide_proj.CODES_BLOCKS_SOURCE, "x + (size_t(g) * R + r0) * K", "x + (size_t((g + 1) % 4) * R + r0) * K"), dkern.wide_proj.CODES_BLOCKS_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(wrong[0].product);
    wrong[1].heads = try dsv41.buildKernel("dsv41tp_dec_wo_a_heads_fault", wo_a.INS[0..6], &.{"out"}, comptime dsv41.patched(wo_a.HEADS_SOURCE, "float(EACH ? meta[m] : meta[0] + m)", "float((EACH ? meta[m] : meta[0] + m) - 1)"), "");
    defer _ = mlx.mlx_fast_metal_kernel_free(wrong[1].heads);
    defer m.dec.wo_a_few = saved;
    var worst: f64 = 0;
    var least: f64 = 1e9;
    for ([_]usize{ 1, 2, 3, 4, 5, 6, 7, 8, 9 }) |n| for ([_]wo_a.Kernel{ m.dec.wo_a, each }) |kern| {
        errdefer std.debug.print("rows: wo_a of {d} rows, positions {t}\n", .{ n, kern.positions });
        // The launch for rows in a row ends at 6; to 8 the one with a position each stands for it, on the same positions.
        const past = kern.positions == .consecutive and n > dkern.max_rows;
        if (past and n > 8) continue;
        var sc = b.scope();
        defer sc.deinit();
        var ly = m.layers[0];
        ly.wo_a = try b.fp8(&sc, &.{ 4, 1024 }, 4096);
        ly.sink = try b.f32s(&sc, &.{ 1, 32, 1 });
        const p = [_]A{ try b.f32s(&sc, &.{ ci(n), 32, 8, 512 }), try b.f32s(&sc, &.{ ci(n), 32, 8 }), try sc.ones(&.{ ci(n), 32, 8 }, .float32) };
        const inv = dsv41.ropeFor(m, 0).inv;
        var at: [9]i32 = undefined;
        for (&at, 0..) |*x, i| x.* = @intCast(4711 + i);
        const meta = try sc.ints(at[0..n], &.{ci(n)});
        const want = try wo_a.apply(&sc, m, &ly, if (past) each else kern, inv, meta, p[0], p[1], p[2]) orelse return error.Declined;
        ly.wo_a.blocks = try wo_a.codeBlocks(&sc, ly.wo_a.w);
        if (wo_a.servesFew(n)) for (wrong) |w| {
            m.dec.wo_a_few = w;
            least = @min(least, try farthest(&sc, 4096, want, try wo_a.apply(&sc, m, &ly, kern, inv, meta, p[0], p[1], p[2]) orelse return error.Declined));
        };
        m.dec.wo_a_few = right;
        worst = @max(worst, try farthest(&sc, 4096, want, try wo_a.apply(&sc, m, &ly, kern, inv, meta, p[0], p[1], p[2]) orelse return error.Declined));
    };
    std.debug.print("rows: wo_a from codes in blocks is {e:.2} of a row's length from today's, the faults {e:.2}\n", .{ worst, least });
    try testing.expect(worst < 0.01 and least > 0.05);
}

/// The experts of a drafter's stage, three picks a row, for one to four writers and at 32 rows: the trunk's narrow launches, near the separate
/// products they stand for. Planted: down rows that read the activation of the pick beside.
pub fn stageExperts(comptime P: type, comptime pack: anytype) !void {
    var b: lone.Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    const m = &b.m;
    const n_experts = 24;
    const k = 3;
    var banks = b.scope();
    defer banks.deinit();
    const ly = try expertLayer(&b, &banks, n_experts);
    const right = m.dec.moe_fp4;
    const wrong = try dsv41.buildKernel("dsv41tp_dec_moe_fp4_stage_fault", &fp4.TWIN_DOWN_INS, &.{"parts"}, comptime dsv41.patched(fp4.TWIN_DOWN_SOURCE, "xr[i] = sl / TOPK * (TOPK + 1) + sl % TOPK;", "xr[i] = sl / TOPK * (TOPK + 1) + (sl + 1) % TOPK;"), fp4.TWIN_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(wrong);
    defer m.dec.moe_fp4 = right;
    var worst: f64 = 0;
    var least: f64 = 1e9;
    for ([_][2]usize{ .{ 1, 5 }, .{ 2, 10 }, .{ 3, 15 }, .{ 4, 20 }, .{ 4, 32 }, .{ 1, 3 }, .{ 1, 8 } }) |c| {
        const slots, const n = c;
        errdefer std.debug.print("rows: a stage of {d} rows of {d} writers\n", .{ n, slots });
        var sc = b.scope();
        defer sc.deinit();
        var order: [n_experts]u32 = undefined;
        for (&order, 0..) |*o, e| o.* = @intCast(e);
        var picks: [32 * k]u32 = undefined;
        deal(b.rnd.random(), .mixed, &order, k, picks[0 .. n * k]);
        const h = try b.bf(&sc, &.{ ci(n), d });
        const idx = try sc.keep(mlx.mlx_array_new_data(&picks, &[_]c_int{ ci(n), k }, 2, .uint32));
        const wts = try b.f32s(&sc, &.{ ci(n), k });
        m.tp_units[n - 1] = try unitOf(&sc, n);
        const want = try dspark.stagePartial(&sc, m, &ly, slots, h, idx, wts);
        if (n >= fp4.twin_from) {
            m.dec.moe_fp4.twin_down = wrong;
            least = @min(least, try farthest(&sc, d, want, try dspark.stageRouted(&sc, m, &ly, slots, h, idx, wts)));
            m.dec.moe_fp4 = right;
        }
        worst = @max(worst, try farthest(&sc, d, want, try dspark.stageRouted(&sc, m, &ly, slots, h, idx, wts)));
    }
    std.debug.print("rows: a stage's experts on the trunk's launches are {e:.2} of a row's length from the separate products, the fault {e:.2}\n", .{ worst, least });
    try testing.expect(worst < 0.02 and least > 0.2);
}

/// A rank's experts with every launch written out: the row by row gate/up and `down` up to four rows, the twin launches from five on, all in groups of
/// 256 threads.
fn plainExperts(sc: *Scope, kern: fp4.Kernels, ly: *const dsv41.Layer, g: fp4.Up, x: A, idx: A, wts: A, unit: *const dsv41.Split) !A {
    const y = if (g.rows < fp4.twin_from)
        try fp4.moeDown(sc, kern, ly, try fp4.runUp(sc, kern, g.rows, g.k, g.n, g.topk, x, g.w, g.s, g.sw, g.ss, idx, wts), idx, unit.pre, unit) orelse return error.Declined
    else twin: {
        const dn = fp4.downArgs(ly, g.rows, g.n, g.topk, unit.pre, unit, fp4.twin_rows) orelse return error.Declined;
        const plan = try fp4.runTwinPlan(sc, kern, idx, g, 4);
        const parts = try fp4.runTwinDown(sc, kern, dn, g, try fp4.runTwinUp(sc, kern, g, x, idx, wts, plan), idx, plan, fp4.downPass(g.rows), false);
        break :twin try fp4.runTwinSum(sc, kern, g.rows, g.topk, dn.n, dn.hc, parts, unit.pre, unit.post, unit.comb);
    };
    return sc.reshape(y, &.{ ci(g.rows), d });
}

/// Gate/up with each expert read once (`moe_fp4.runOnce`), and a rank's whole experts with it and with `down` in small groups, against the other launches
/// (`plainExperts`) for 2 to 9 rows at the release's widths, one rank's half. The clamp is low enough to bite. Planted: a second pass that starts over,
/// the weight of the slot before, a last slot left out, the column beside; the last one shows in the whole experts at 3, 4 and 6 rows and at no other
/// count, and one that small groups alone have at 5 to 8 (`small_fault`).
pub fn experts(comptime P: type, comptime pack: anytype) !void {
    var b: lone.Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    const m = &b.m;
    const n_experts = 24;
    const k = 6;
    const most = 9;
    var banks = b.scope();
    defer banks.deinit();
    const ly = try expertLayer(&b, &banks, n_experts);
    var kern = m.dec.moe_fp4;
    kern.lim = try banks.keep(mlx.mlx_array_new_data(&[_]f32{0.01}, &[_]c_int{1}, 1, .float32));
    const faults = .{
        .{ "for (uint s = u; s < S;) {", "for (uint s = u, z = 0; z < 2; ++z, s = u) {" },
        .{ "wt[m] = wts[s];", "wt[m] = wts[s > 0 ? s - 1 : 0];" },
        .{ "for (; s < S && m < uint(RG)", "for (; s < S - 1 && m < uint(RG)" },
        once_fault,
    };
    var wrong: [faults.len]fp4.Kernels = @splat(kern);
    inline for (faults, &wrong) |f, *w| w.once_up = try dsv41.buildKernel("dsv41tp_dec_moe_fp4_once_up_fault", &fp4.UP_INS, &.{"out"}, comptime dsv41.patched(fp4.ONCE_UP_SOURCE, f[0], f[1]), fp4.TWIN_HEADER);
    defer for (wrong) |w| {
        _ = mlx.mlx_fast_metal_kernel_free(w.once_up);
    };
    var small = kern;
    small.twin_down = try dsv41.buildKernel("dsv41tp_dec_moe_fp4_down_fault", &fp4.TWIN_DOWN_INS, &.{"parts"}, comptime dsv41.patched(fp4.TWIN_DOWN_SOURCE, small_fault[0], small_fault[1]), fp4.TWIN_HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(small.twin_down);
    var seen: [faults.len]usize = @splat(0);
    for (2..most + 1) |n| for (std.enums.values(Picks)) |kind| {
        if (kind == .apart and n * k > n_experts) continue;
        errdefer std.debug.print("rows: experts of {d} rows, picks {t}\n", .{ n, kind });
        var sc = b.scope();
        defer sc.deinit();
        var order: [n_experts]u32 = undefined;
        for (&order, 0..) |*o, e| o.* = @intCast(e);
        var picks: [most * k]u32 = undefined;
        deal(b.rnd.random(), kind, &order, k, picks[0 .. n * k]);
        const x = try b.bf(&sc, &.{ ci(n), d });
        const idx = try sc.keep(mlx.mlx_array_new_data(&picks, &[_]c_int{ ci(n), k }, 2, .uint32));
        const wts = try b.f32s(&sc, &.{ ci(n), k });
        const unit = try unitOf(&sc, n);
        const g = fp4.upArgs(m, &ly, x, idx, wts, fp4.max_rows) orelse return error.Declined;
        const want = [_]A{ try fp4.runUp(&sc, kern, g.rows, g.k, g.n, g.topk, x, g.w, g.s, g.sw, g.ss, idx, wts), try plainExperts(&sc, kern, &ly, g, x, idx, wts, &unit) };
        // The faults first: a launch that left something out would find the right words of `want` in a buffer used again.
        for (wrong, &seen) |w, *f| f.* += @intFromBool(try lone.differs(want[0..1], &.{try fp4.runOnce(&sc, w, g, x, idx, wts)}) != null);
        for ([_]fp4.Kernels{ wrong[faults.len - 1], small }, [_]Faulty.Which{ .once, .down }) |w, which| {
            const other = try lone.differs(want[1..], &.{try fp4.fused(&sc, m, w, &ly, x, idx, wts, &unit, .{ .ctx = null }) orelse return error.Declined});
            try testing.expectEqual(Faulty.serves(which, n, n), other != null);
        }
        try lone.expectSame(&want, &.{ try fp4.runOnce(&sc, kern, g, x, idx, wts), try fp4.fused(&sc, m, kern, &ly, x, idx, wts, &unit, .{ .ctx = null }) orelse return error.Declined });
    };
    std.debug.print("rows: faults in the experts read once seen in {any} launches\n", .{seen});
    for (seen) |s| try testing.expect(s > 0);
}

fn queries(sc: *Scope, m: *const dsv41.Dsv41Model, l: *const dsv41.Layer, x: [4]A) ![6]A {
    const w = try dkern.wq_b.run(sc, m, m.dec.wq_b, l, x[0], x[1], x[2], x[3]) orelse return error.Declined;
    return .{ w.q, w.q_idx orelse w.q, w.kv_row, w.sa.pre, w.sa.post, w.sa.comb };
}

/// wq_b of 2 to 6 rows with the narrow projection, which deals the first of them to twice the threadgroups, on a layer without and one with an indexer, against its rows alone. The rows stand at places of
/// their own, as several users' do. A weight with a turned sign and rows at other places must show.
pub fn query(comptime P: type, comptime pack: anytype) !void {
    var b: lone.Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    defer narrow.set(true);
    const m = &b.m;
    m.cfg.num_attention_heads = 32;
    for (narrow.least..narrow.most + 1) |n| for (m.layers[0..2]) |*from| {
        errdefer std.debug.print("rows: wq_b of {d} rows\n", .{n});
        var sc = b.scope();
        defer sc.deinit();
        var ly = from.*;
        ly.wq_b = try b.fp8(&sc, &.{16384}, 1280);
        var at: [2][narrow.most]i32 = undefined;
        for (0..n) |i| {
            at[0][i] = @intCast(4000 + 977 * (i / 2) + i % 2);
            at[1][i] = @intCast(4000 + i);
        }
        var in = [_]A{ try b.bf(&sc, &.{ ci(n), 1280 }), try b.bf(&sc, &.{ ci(n), 512 }), try b.f32s(&sc, &.{ ci(n), 24 }), try sc.ints(at[0][0..n], &.{ci(n)}) };
        var each: [narrow.most][6]A = undefined;
        narrow.set(false);
        for (each[0..n], 0..) |*o, i| {
            var row: [4]A = undefined;
            for (in, &row) |x, *y| y.* = try sc.slice(x, 0, i, i + 1);
            sc.lone = true;
            defer sc.lone = false;
            o.* = try queries(&sc, m, &ly, row);
        }
        const want = try joined(&sc, 6, each[0..n]);
        try lone.expectSame(&want, &try queries(&sc, m, &ly, in));
        narrow.set(true);
        try lone.expectSame(&want, &try queries(&sc, m, &ly, in));
        if (n > 2) {
            in[3] = try sc.ints(at[1][0..n], &.{ci(n)});
            try lone.expectOther(&want, &try queries(&sc, m, &ly, in));
            in[3] = try sc.ints(at[0][0..n], &.{ci(n)});
        }
        ly.wq_b.w = try lone.flipped(&sc, ly.wq_b.w);
        try lone.expectOther(&want, &try queries(&sc, m, &ly, in));
    };
}

/// The product of the f32 weight `w` with the bf16 rows `x` in float64 on the CPU.
fn exact(sc: *Scope, w: A, x: A) ![]f64 {
    const xf = try sc.astype(x, .float32);
    try dsv41.evalAll(&.{ w, xf });
    const n: usize = @intCast(mlx.getShape(w)[0]);
    const k: usize = @intCast(mlx.getShape(w)[1]);
    const rows: usize = @intCast(mlx.getShape(x)[0]);
    const wv = mlx.mlx_array_data_float32(w).?;
    const xv = mlx.mlx_array_data_float32(xf).?;
    const y = try gpa.alloc(f64, rows * n);
    for (0..rows) |r| for (0..n) |o| {
        var s: f64 = 0;
        for (wv[o * k ..][0..k], xv[r * k ..][0..k]) |a, c| s += @as(f64, a) * c;
        y[r * n + o] = s;
    };
    return y;
}

/// The root of the mean square of `y`'s distance from `want`, over `want`'s own.
fn apart(sc: *Scope, want: []const f64, y: A) !f64 {
    const f = try sc.astype(y, .float32);
    try dsv41.evalAll(&.{f});
    try testing.expectEqual(want.len, mlx.mlx_array_size(f));
    var e: f64 = 0;
    var all: f64 = 0;
    for (want, mlx.mlx_array_data_float32(f).?[0..want.len]) |a, c| {
        e += (a - c) * (a - c);
        all += a * a;
    }
    return @sqrt(e / all);
}

/// A prompt's last `n` rows in a pass of their own and inside one of 4,196 (whole_tail.zig), each against float64. By themselves MLX sums their router in three
/// parts of K, and under 1,024 rows their output product reads the packed weight. The router's sums are f32: in one chain they may be some times further off
/// than in parts, and stay a hundred times under what a row's own bf16 rounding moves them (4.6e-4 and more, calculated). Rows one place off must show.
pub fn tails(comptime P: type, comptime pack: anytype) !void {
    var b: lone.Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    const pass = 4196;
    const looked = 32;
    for ([_]usize{ 512, 1000, 1428, 1706 }) |n| for ([_]bool{ true, false }) |gate| {
        const what = if (gate) "router" else "wo_b";
        errdefer std.debug.print("rows: {s} of a prompt's last {d} rows\n", .{ what, n });
        var sc = b.scope();
        defer sc.deinit();
        const f = try lone.front(&b, &sc, 384);
        const l = try b.fp8(&sc, &.{d}, 4096);
        const x = try b.bf(&sc, &.{ pass, if (gate) d else 4096 });
        var y: [2]A = undefined;
        for (&y, [_]A{ try sc.slice(x, 0, pass - n, pass), x }) |*o, in| o.* = if (gate) try dsv41.gateLogits(&sc, &b.m, &f.ly, in) else try l.apply(&sc, in);
        const truth = try exact(&sc, if (gate) try sc.astype(f.ly.gate_w, .float32) else try l.dense(&sc, .float32), try sc.slice(x, 0, pass - looked, pass));
        defer gpa.free(truth);
        const own = try apart(&sc, truth, try sc.slice(y[0], 0, n - looked, n));
        const inner = try apart(&sc, truth, try sc.slice(y[1], 0, pass - looked, pass));
        std.debug.print("rows: {s} of a prompt's last {d} rows, error against float64 {e:.3} in a pass of their own, {e:.3} inside a longer one\n", .{ what, n, own, inner });
        try testing.expect(inner <= if (gate) @max(own, 4.6e-6) else 1.1 * own);
        try testing.expect(try apart(&sc, truth, try sc.slice(y[1], 0, pass - looked - 1, pass - 1)) > 0.1);
    };
}

/// wo_b of 2 to 6 rows on vectors: the words of the kit's one-row kernel, a row at a time, and no further from float64 than what serves those rows
/// today. Two halves of an input block traded, and a row in place of another, must show.
pub fn output(comptime P: type, comptime pack: anytype) !void {
    var b: lone.Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    defer narrow.set(true);
    const k = dkern.wo_b_rows;
    const faults = .{ .{ "float(xr[i])", "float(xr[i ^ 8])" }, .{ "(size_t)m * K + k;", "(size_t)(m > 0 ? m - 1 : m) * K + k;" } };
    var wrong: [faults.len]mlx.mlx_fast_metal_kernel = undefined;
    inline for (faults, &wrong) |f, *w| w.* = try dsv41.buildKernel("dsv41tp_dec_wo_b_rows_fault", &k.INS, &.{"y"}, comptime dsv41.patched(k.SOURCE, f[0], f[1]), kit.blocks.qmm.mxfp8_qmv.HEADER);
    defer for (wrong) |w| {
        _ = mlx.mlx_fast_metal_kernel_free(w);
    };
    for (narrow.least..narrow.most + 1) |n| {
        errdefer std.debug.print("rows: wo_b of {d} rows\n", .{n});
        var sc = b.scope();
        defer sc.deinit();
        const l = try b.fp8(&sc, &.{d}, 4096);
        const x = try b.bf(&sc, &.{ ci(n), 4096 });
        var each: [narrow.most][1]A = undefined;
        for (each[0..n], 0..) |*o, i| o[0] = try sc.keep(try kit.blocks.qmm.mxfp8_qmv.linear(try sc.slice(x, 0, i, i + 1), l.w, l.s, sc.s) orelse return error.Declined);
        const want = try joined(&sc, 1, each[0..n]);
        const got = try k.apply(&sc, b.m.dec.wo_b_rows, &l, x) orelse return error.Declined;
        try lone.expectSame(&want, &.{got});
        for (wrong) |w| try lone.expectOther(&want, &.{(try k.apply(&sc, w, &l, x)).?});
        const truth = try exact(&sc, try l.dense(&sc, .float32), x);
        defer gpa.free(truth);
        const ours = try apart(&sc, truth, got);
        const today = try apart(&sc, truth, if (n < 4) try batch.rowWords(&sc, &b.m, &l, x) else try l.apply(&sc, x));
        std.debug.print("rows: wo_b of {d} rows, error against float64 {e:.3}, today's {e:.3}\n", .{ n, ours, today });
        try testing.expect(ours <= 1.1 * today);
    }
    var sc = b.scope();
    defer sc.deinit();
    const l = try b.fp8(&sc, &.{d}, 4096);
    for ([_]c_int{ 1, 9 }) |n| try testing.expectEqual(null, try k.apply(&sc, b.m.dec.wo_b_rows, &l, try b.bf(&sc, &.{ n, 4096 })));
    const odd = try b.fp8(&sc, &.{d + 4}, 4096);
    try testing.expectEqual(null, try k.apply(&sc, b.m.dec.wo_b_rows, &odd, try b.bf(&sc, &.{ 2, 4096 })));
}

/// The fused input and query launches over rows of several users: each row the words of its lone step's, whichever rows are beside it, on a layer of
/// each kind.
pub fn users(comptime P: type, comptime pack: anytype) !void {
    var b: lone.Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    defer narrow.set(true);
    const m = b.rig.m.mdl;
    const hc: c_int = @intCast(m.cfg.dsv4_hc_mult);
    for (m.layers[0..m.n_layers]) |*ly| for (narrow.least..narrow.most + 1) |n| {
        errdefer std.debug.print("rows: {d} users' projections\n", .{n});
        var sc = b.scope();
        defer sc.deinit();
        const x = try b.bf(&sc, &.{ ci(n), hc, @intCast(m.cfg.hidden_size) });
        const pre = try b.f32s(&sc, &.{ ci(n), hc });
        var at: [narrow.most]usize = undefined;
        for (at[0..n], 0..) |*p, i| p.* = 3 + 97 * i;
        narrow.set(true);
        const got = try projections(&sc, m, ly, at[0..n], x, pre);
        narrow.set(false);
        var each: [narrow.most][8]A = undefined;
        for (each[0..n], 0..) |*o, i| o.* = try projections(&sc, m, ly, at[i..][0..1], try sc.slice(x, 0, i, i + 1), try sc.slice(pre, 0, i, i + 1));
        const want = try joined(&sc, 8, each[0..n]);
        try lone.expectSame(&want, &got);
        // Planted: the last two users' places traded.
        std.mem.swap(usize, &at[n - 1], &at[n - 2]);
        try lone.expectOther(&want, &try projections(&sc, m, ly, at[0..n], x, pre));
    };
}

fn projections(sc: *Scope, m: *dsv41.Dsv41Model, ly: *const dsv41.Layer, at: []const usize, x: A, pre: A) ![8]A {
    var sa: dsv41.Split = undefined;
    var parts: [4]dsv41.FusedRows = undefined;
    const got = try batch.fusedProjections(sc, m, ly, at, null, x, pre, &sa, &parts) orelse return error.Declined;
    var out: [8]A = undefined;
    inline for (.{ "q", "kv", "comp", "iw", "iq" }, 0..) |f, j| {
        var xs: [4]A = undefined;
        for (got, xs[0..got.len]) |p, *y| {
            const v = @field(p, f);
            y.* = if (@TypeOf(v) == A) v else v orelse p.kv;
        }
        out[j] = try sc.concat(xs[0..got.len], 0);
    }
    out[5..8].* = .{ sa.pre, sa.post, sa.comb };
    return out;
}

/// A planted fault of the experts read once: the column beside.
const once_fault = .{ "(2 * N) + n0;", "(2 * N) + (n0 ^ 1);" };

/// A planted fault that `down` has in small groups alone: the weights of the columns beside.
const small_fault = .{ "* N + d0;\n  for (uint s = s0;", "* N + (d0 ^ (simdgroups_per_threadgroup == 2 ? uint(NC * DC) : 0u));\n  for (uint s = s0;" };

/// The kernels of the launches, each with a fault: rows behind the first that read its mix, in the projections and in the router, halves of an
/// input block traded, `once_fault` and `small_fault`.
pub const Faulty = struct {
    pub const Which = enum { projections, router, output, once, down };
    projections: mlx.mlx_fast_metal_kernel,
    router: mlx.mlx_fast_metal_kernel,
    output: mlx.mlx_fast_metal_kernel,
    once: mlx.mlx_fast_metal_kernel,
    down: mlx.mlx_fast_metal_kernel,
    /// No fault: the row by row gate/up in the place of the experts read once. It takes the same launch.
    plain: mlx.mlx_fast_metal_kernel,
    once_nib: mlx.mlx_fast_metal_kernel,
    down_nib: mlx.mlx_fast_metal_kernel,

    pub fn build() !Faulty {
        return .{
            .projections = try dsv41.buildKernel("dsv41tp_dec_wq_b_model_fault", &dkern.wq_b.INS, &dkern.wq_b.OUTS, comptime dsv41.patched(dkern.wq_b.SOURCE, "zr = z + l * MIX;", "zr = z;"), dkern.wq_b.HEADER),
            .router = try dsv41.buildKernel("dsv41tp_dec_ffn_pre_model_fault", &dsv41.FFN_PRE_INS, &dsv41.FFN_PRE_OUTS, comptime dsv41.patched(dsv41.FFN_PRE_SOURCE, "cp[j] = cpre[l * HC + j]", "cp[j] = cpre[j]"), ""),
            .output = try dsv41.buildKernel("dsv41tp_dec_wo_b_rows_model_fault", &dkern.wo_b_rows.INS, &.{"y"}, comptime dsv41.patched(dkern.wo_b_rows.SOURCE, "float(xr[i])", "float(xr[i ^ 8])"), kit.blocks.qmm.mxfp8_qmv.HEADER),
            .once = try dsv41.buildKernel("dsv41tp_dec_moe_fp4_once_up_model_fault", &fp4.UP_INS, &.{"out"}, comptime dsv41.patched(fp4.ONCE_UP_SOURCE, once_fault[0], once_fault[1]), fp4.TWIN_HEADER),
            .down = try dsv41.buildKernel("dsv41tp_dec_moe_fp4_down_model_fault", &fp4.TWIN_DOWN_INS, &.{"parts"}, comptime dsv41.patched(fp4.TWIN_DOWN_SOURCE, small_fault[0], small_fault[1]), fp4.TWIN_HEADER),
            .once_nib = try dsv41.buildKernel("dsv41tp_dec_moe_fp4_once_up_model_fault_nib", &fp4.UP_INS, &.{"out"}, comptime dsv41.patched(fp4.ONCE_UP_SOURCE, once_fault[0], once_fault[1]), fp4.NIB_HEADER),
            .down_nib = try dsv41.buildKernel("dsv41tp_dec_moe_fp4_down_model_fault_nib", &fp4.TWIN_DOWN_INS, &.{"parts"}, comptime dsv41.patched(fp4.TWIN_DOWN_SOURCE, small_fault[0], small_fault[1]), fp4.NIB_HEADER),
            .plain = try dsv41.buildKernel("dsv41tp_dec_moe_fp4_up_model", &fp4.UP_INS, &.{"out"}, fp4.UP_SOURCE, fp4.TWIN_HEADER),
        };
    }

    pub fn deinit(f: Faulty) void {
        for ([_]mlx.mlx_fast_metal_kernel{ f.projections, f.router, f.output, f.once, f.down, f.plain, f.once_nib, f.down_nib }) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
    }

    fn nibIndex(comptime slot: []const u8) usize {
        for (fp4.Few.nib_names, 0..) |name, i| if (std.mem.eql(u8, name, slot)) return i;
        unreachable;
    }

    pub fn plant(f: Faulty, dec: *dsv41.Dec, which: Which) void {
        switch (which) {
            .projections => dec.wq_b = f.projections,
            .router => {
                dec.ffn_pre = f.router;
                dec.ffn_pre_rows = f.router;
            },
            .output => dec.wo_b_rows = f.output,
            .once => {
                dec.moe_fp4.once_up = f.once;
                dec.moe_fp4.few.nib[comptime nibIndex("once_up")] = f.once_nib;
            },
            .down => {
                dec.moe_fp4.twin_down = f.down;
                dec.moe_fp4.few.nib[comptime nibIndex("twin_down")] = f.down_nib;
            },
        }
    }

    /// Whether the launch serves `rows` rows of `slots` requests.
    pub fn serves(which: Which, rows: usize, slots: usize) bool {
        return switch (which) {
            // One user's rounds had the fused projections before, at every count.
            .projections => slots == 1 or narrow.users(rows, slots),
            .router => narrow.router(rows, slots),
            .output => narrow.output(rows, slots),
            .once => rows == 3 or rows == 4 or rows == 6,
            .down => rows >= 5 and rows <= 8,
        };
    }

    /// `run` with the row by row gate/up gives the same words, and with each fault in place shows it exactly where its launch serves `rows` rows of
    /// `slots` requests: so the launch ran there, and nowhere else. The fixture's widths take the text of all shapes, a lone row too, so no lone step may
    /// run inside `run`.
    fn check(f: Faulty, mdl: *dsv41.Dsv41Model, rows: usize, slots: usize, want: u64, context: anytype) !void {
        const right = mdl.dec;
        defer mdl.dec = right;
        mdl.dec.moe_fp4.once_up = f.plain;
        mdl.dec.moe_fp4.few.nib[comptime nibIndex("once_up")] = right.moe_fp4.few.nib[comptime nibIndex("up")];
        try testing.expectEqual(want, try context.run());
        for (std.enums.values(Which)) |which| {
            errdefer std.debug.print("rows: a fault in the {t} of {d} rows of {d}\n", .{ which, rows, slots });
            mdl.dec = right;
            f.plant(&mdl.dec, which);
            try testing.expectEqual(serves(which, rows, slots), want != try context.run());
        }
    }
};

fn hashed(rows: []const f32) u64 {
    return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(rows));
}

/// The most rows of a verify.
const widest = dsv41.RING_SLACK;

/// One user's verify of 2 to 8 rows through the whole model. Where wo_b keeps its kernel, logits and state are what they are with the setting
/// off; the kept row's are the same whatever drafts come behind it. A fault in either kernel shows at the row counts it serves and at no other.
pub fn verifies(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var rig: Rig(P) = undefined;
    try rig.open(pack, 0, true);
    defer rig.close();
    defer narrow.set(true);
    const faulty: Faulty = try .build();
    defer faulty.deinit();
    narrow.set(true);
    try dsv41.warmRows(rig.m.mdl);
    // Prompts with and without compressed rows, of both parities.
    for ([_]usize{ 0, 3, 13, 14 }) |k| for (narrow.least..widest + 1) |n| {
        errdefer std.debug.print("rows: a verify of {d} rows behind prompt {d}\n", .{ n, k });
        narrow.set(false);
        const before = try Verify(P).of(&rig, k, n, n);
        narrow.set(true);
        const one = try Verify(P).of(&rig, k, n, n);
        const two = try Verify(P).of(&rig, k, n, 1);
        if (!narrow.output(n, 1)) {
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(before.logits), std.mem.sliceAsBytes(one.logits));
            try testing.expectEqual(before.state, one.state);
        }
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(one.logits[0..rig.vocab]), std.mem.sliceAsBytes(two.logits[0..rig.vocab]));
        try testing.expectEqual(one.first, two.first);
        const Again = struct {
            rig: *Rig(P),
            k: usize,
            n: usize,
            fn run(c: @This()) !u64 {
                return hashed((try Verify(P).of(c.rig, c.k, c.n, c.n)).logits);
            }
        };
        try faulty.check(rig.m.mdl, n, 1, hashed(one.logits), Again{ .rig = &rig, .k = k, .n = n });
    };
}

/// A verify of `n` rows behind prompt `k`, its drafts other ones from row `same` on: every row's logits, the state with all rows kept, and with the
/// first alone.
fn Verify(comptime P: type) type {
    return struct {
        logits: []const f32,
        state: u64,
        first: u64,

        fn of(rig: *Rig(P), k: usize, n: usize, same: usize) !@This() {
            var states: [2]u64 = undefined;
            var logits: []const f32 = undefined;
            for (&states, [_]usize{ n - 1, 0 }) |*state, kept| {
                // The prompt's last row is a step of one row, which no fault may touch.
                const dec = rig.m.mdl.dec;
                rig.m.mdl.dec = rig.right;
                _ = try rig.prompt(2, k);
                defer rig.release(2);
                rig.m.mdl.dec = dec;
                const pos: u32 = @intCast(rig.m.slots.get(2).?.n);
                var ids: [widest]u32 = undefined;
                for (ids[0..n], 0..) |*id, i| id.* = @intCast((k * 13 + i * 41 + 3 + @as(usize, if (i < same) 0 else 9)) % 256);
                const f: kit.abi.plugin.Forward = .{ .mode = .verify, .rows = 1, .tokens = .of(ids[0..1]), .slots = .of(&.{2}), .positions = .of((&pos)[0..1]), .accept_cap = @intCast(n - 1), .draft_ids = .of(ids[1..n]) };
                var out: kit.abi.plugin.ForwardOut = .{};
                try testing.expect(P.drafter.verify.?(rig.m, &f, &out).isOk());
                try testing.expectEqual(n, out.round.n);
                logits = try rig.rowsOf(out.logits, n);
                var end: kit.abi.plugin.ForwardOut = .{};
                try testing.expect(P.drafter.finish.?(rig.m, @intCast(kept), &end).isOk());
                state.* = try digest(rig.m.mdl, rig.m.slots.get(2).?);
            }
            return .{ .logits = logits, .state = states[0], .first = states[1] };
        }
    };
}

/// Plain steps of 2 to 9 users on the narrow kernels: a request's rows are the same whatever requests are beside it, a fault in a launch shows where the
/// forms serve and nowhere else, and there every step is compared with the generic reference. Then requests that end, join and step alone between two
/// steps, on new slots and on ones used before.
pub fn steps(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var rig: Rig(P) = undefined;
    try rig.open(pack, 1, false);
    defer rig.close();
    defer narrow.set(true);
    const faulty: Faulty = try .build();
    defer faulty.deinit();
    try rig.runAlone();
    for (2..10) |n| {
        errdefer std.debug.print("rows: a plain step of {d} users\n", .{n});
        narrow.set(false);
        const before = try rig.places(n, 0, 0);
        narrow.set(true);
        const now = try rig.places(n, 0, 0);
        if (!narrow.users(n, n)) for (before, now) |a, c| try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(c));
        try rig.company(n);
        const Again = struct {
            rig: *Rig(P),
            n: usize,
            fn run(c: @This()) !u64 {
                return hashed((try c.rig.placesOn(c.n, 0, 0, c.rig.m.mdl.dec))[0]);
            }
        };
        try faulty.check(rig.m.mdl, n, n, hashed(now[0]), Again{ .rig = &rig, .n = n });
    }
    rig.recording = true;
    try rig.churn(false);
    rig.replay = 0;
    try rig.churn(true);
    try testing.expectEqual(rig.recorded.items.len, rig.replay.?);
    rig.apart.print("rows");
}

/// Draft rounds of 2 to 4 users on the narrow kernels, of 2 to 16 rows in all and of unlike rows a request: what a request gets is the same whatever
/// requests are beside it and whatever drafts come after, its state follows the drafts the host keeps, and both are what they are with it off.
pub fn rounds(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var rig: Rig(P) = undefined;
    try rig.open(pack, 0, true);
    defer rig.close();
    defer narrow.set(true);
    narrow.set(true);
    try rig.runAlone();
    for (2..5) |n| {
        try batch_test.group(P, &rig, n);
        var runs: [2]batch_test.GroupRun = @splat(.{});
        for (&runs, [_]bool{ false, true }) |*r, on| {
            narrow.set(on);
            try r.run(P, &rig, n, 0, 0, batch_test.GroupRun.copied);
        }
        for (0..n) |i| try runs[0].expectSame(&runs[1], rig.vocab, i, batch_test.GroupRun.copied);
    }
    rig.apart.print("rows, draft rounds");
}

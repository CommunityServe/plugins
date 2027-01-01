//! Each launch of a lone row's step (`Scope.lone`) against the one that wider steps take, on random inputs at the release's
//! widths, one tensor rank's half of them: the same raw words (`output`: the same but for rounding), and a planted fault that must show. On a Mac's GPU only.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const device = kit.mlx_device;
const dsv41 = @import("deepseek_v41/deepseek_v41.zig");
const dspark = @import("deepseek_v41/dspark.zig");
const dkern = @import("deepseek_v41/decode/decode.zig");
const inside = @import("deepseek_v41/inside.zig");
const parts = @import("deepseek_v41/engram_parts.zig");
const Rig = @import("batch_test.zig").Rig;
const testing = std.testing;

const A = mlx.mlx_array;
const Scope = dsv41.Scope;
const gpa = std.heap.c_allocator;
/// Fresh weights and inputs each.
const rounds = 4;

/// The release fixture's kernels and settings under arrays of the real widths. `m` is a copy to change freely.
pub fn Bench(comptime P: type) type {
    return struct {
        const Self = @This();
        rig: Rig(P),
        m: dsv41.Dsv41Model,
        rnd: std.Random.DefaultPrng,

        pub fn open(b: *Self, comptime pack: anytype) !void {
            if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
            try b.rig.open(pack, 1, false);
            b.m = b.rig.m.mdl.*;
            b.rnd = .init(1227);
        }

        pub fn close(b: *Self) void {
            b.rig.close();
        }

        pub fn scope(b: *Self) Scope {
            return .init(gpa, b.m.s);
        }

        /// Random 32-bit words under `keep`, each plus `base`.
        fn words(b: *Self, sc: *Scope, shape: []const c_int, dt: mlx.mlx_dtype, keep: u32, base: u32) !A {
            var n: usize = switch (dt) {
                .uint8 => 1,
                .bfloat16 => 2,
                else => 4,
            };
            for (shape) |d| n *= @intCast(d);
            const vals = try gpa.alloc(u32, n / 4);
            defer gpa.free(vals);
            std.debug.assert(n % 4 == 0);
            for (vals) |*v| v.* = (b.rnd.random().int(u32) & keep) + base;
            return sc.keep(mlx.mlx_array_new_data(vals.ptr, shape.ptr, @intCast(shape.len), dt));
        }

        /// Values of both signs over eight exponents: the order of a sum shows in its rounding.
        pub fn bf(b: *Self, sc: *Scope, shape: []const c_int) !A {
            return b.words(sc, shape, .bfloat16, 0x83FF83FF, 0x3C003C00);
        }

        pub fn f32s(b: *Self, sc: *Scope, shape: []const c_int) !A {
            return b.words(sc, shape, .float32, 0x83FFFFFF, 0x3C000000);
        }

        /// An mxfp8 (or, with `four`, mxfp4) weight `[lead.., k]`, no code of it infinite.
        fn quantized(b: *Self, sc: *Scope, lead: []const c_int, k: c_int, four: bool) !dsv41.Lin {
            var shape: [4]c_int = undefined;
            @memcpy(shape[0..lead.len], lead);
            const sh = shape[0 .. lead.len + 1];
            sh[lead.len] = if (four) @divExact(k, 8) else @divExact(k, 4);
            const w = try b.words(sc, sh, .uint32, if (four) 0xFFFFFFFF else 0xBFBFBFBF, 0);
            sh[lead.len] = @divExact(k, 32);
            const s = try b.words(sc, sh, .uint8, 0x03030303, 0x76767676);
            return .{ .w = w, .s = s, .qp = .{ .bits = if (four) 4 else 8, .group_size = 32, .mode = if (four) .mxfp4 else .mxfp8 } };
        }

        pub fn fp4(b: *Self, sc: *Scope, lead: []const c_int, k: c_int) !dsv41.Lin {
            return b.quantized(sc, lead, k, true);
        }

        pub fn fp8(b: *Self, sc: *Scope, lead: []const c_int, k: c_int) !dsv41.Lin {
            return b.quantized(sc, lead, k, false);
        }
    };
}

/// The first of `a` whose bytes are not `b`'s.
pub fn differs(a: []const A, b: []const A) !?usize {
    try testing.expectEqual(a.len, b.len);
    try dsv41.evalAll(a);
    try dsv41.evalAll(b);
    for (a, b, 0..) |x, y, i| {
        try testing.expectEqual(mlx.mlx_array_dtype(x), mlx.mlx_array_dtype(y));
        try testing.expectEqualSlices(c_int, mlx.getShape(x), mlx.getShape(y));
        const n = mlx.mlx_array_size(x) * mlx.mlx_array_itemsize(x);
        if (!std.mem.eql(u8, mlx.mlx_array_data_uint8(x).?[0..n], mlx.mlx_array_data_uint8(y).?[0..n])) return i;
    }
    return null;
}

pub fn expectSame(want: []const A, got: []const A) !void {
    const i = try differs(want, got) orelse return;
    std.debug.print("lone row: other words in output {d}\n", .{i});
    return error.OtherWords;
}

pub fn expectOther(want: []const A, got: []const A) !void {
    if (try differs(want, got) == null) return error.FaultNotSeen;
}

/// `x` (evaluated uint32) with one sign bit of every word turned, so every output row shows it.
pub fn flipped(sc: *Scope, x: A) !A {
    const n = mlx.mlx_array_size(x);
    const vals = try gpa.alloc(u32, n);
    defer gpa.free(vals);
    @memcpy(std.mem.sliceAsBytes(vals), mlx.mlx_array_data_uint8(x).?[0 .. 4 * n]);
    for (vals) |*v| v.* ^= 0x80;
    const shape = mlx.getShape(x);
    return sc.keep(mlx.mlx_array_new_data(vals.ptr, shape.ptr, @intCast(shape.len), .uint32));
}

/// The FFN's front of one row at the release's widths, `count` experts.
pub fn front(b: anytype, sc: *Scope, count: c_int) !struct { ly: dsv41.Layer, x: A, y: A, sa: dsv41.Split } {
    const d = 5120;
    var ly = b.m.layers[0];
    ly.hc_ffn = .{ .fn_w = try b.f32s(sc, &.{ 24, 4 * d }), .scale = try b.f32s(sc, &.{24}), .base = try b.f32s(sc, &.{24}) };
    ly.ffn_norm = try b.bf(sc, &.{d});
    ly.gate_w = try b.bf(sc, &.{ count, d });
    ly.gate_bias = try b.f32s(sc, &.{ 1, count });
    ly.top_k = 6;
    const z = try b.f32s(sc, &.{ 1, 24 });
    return .{ .ly = ly, .x = try b.bf(sc, &.{ 1, 4, d }), .y = try b.bf(sc, &.{ 1, d }), .sa = try dsv41.hcSplitWide(sc, &b.m, z, try dsv41.hcEps(sc, &b.m)) };
}

/// The router of a lone row: stream, mixes, normed row, picks and weights. Rounds without a gate, where the biases alone order the experts, leave
/// many equal keys, and some that are no number: those are passed over, and where fewer than the picks are numbers the lowest experts fill up.
/// Planted: two strips in the other order, a ranking that leaves out the first eight, a sum without the last pick, a NaN ranked as it comes.
pub fn router(comptime P: type, comptime pack: anytype) !void {
    // The text without a wait: inside_test.zig has the other.
    inside.waits_off = true;
    defer inside.waits_off = false;
    var b: Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    const right = b.m.dec.ffn_pre_lone;
    const nan = std.math.nan(f32);
    const faults = .{
        .{ "xs[j] = row8[block + 32 * j];", "xs[j] = row8[block + 32 * (j ^ 1)];" },
        .{ "int q = 0; q < RANKED / 4; q += 2", "int q = 2; q < RANKED / 4; q += 2" },
        .{ "r < TOPK; ++r) sum +=", "r < TOPK - 1; ++r) sum +=" },
        .{ "k > -INFINITY ? k : -INFINITY", "k" },
    };
    var wrong: [faults.len]mlx.mlx_fast_metal_kernel = undefined;
    inline for (faults, &wrong) |f, *k| k.* = try dsv41.buildKernel("dsv41tp_dec_ffn_pre_lone_fault", &dsv41.FFN_PRE_INS, &dsv41.FFN_PRE_OUTS, comptime dsv41.patched(dsv41.FFN_PRE_LONE_SOURCE, f[0], f[1]), "");
    defer for (wrong) |k| {
        _ = mlx.mlx_fast_metal_kernel_free(k);
    };
    var seen: [faults.len]usize = @splat(0);
    for (0..5 * rounds) |round| {
        var sc = b.scope();
        defer sc.deinit();
        var f = try front(&b, &sc, 384);
        if (round >= rounds) {
            f.ly.gate_w = try sc.zeros(&.{ 384, 5120 }, .bfloat16);
            var bias: [384]f32 = undefined;
            for (&bias, 0..) |*v, e| v.* = switch (round % 5) {
                0 => 0,
                1 => if (e % 8 == 7) 1 else -1,
                2 => if (e >= 376) 2 else -1,
                3 => @as(f32, @floatFromInt(b.rnd.random().uintLessThan(u32, 9))) / 4,
                else => if (b.rnd.random().uintLessThan(u32, 3) == 0) nan else b.rnd.random().floatNorm(f32),
            };
            f.ly.gate_bias = try sc.keep(mlx.mlx_array_new_data(&bias, &[_]c_int{ 1, 384 }, 2, .float32));
        }
        errdefer std.debug.print("lone row: the router's round {d}\n", .{round});
        var want: [7]A = undefined;
        var got: [7]A = undefined;
        try testing.expect(try dsv41.ffnPreOne(&sc, &b.m, &f.ly, f.x, f.y, &f.sa, &want));
        sc.lone = true;
        defer sc.lone = false;
        try testing.expect(try dsv41.ffnPreOne(&sc, &b.m, &f.ly, f.x, f.y, &f.sa, &got));
        try expectSame(&want, &got);
        for (wrong, &seen) |k, *n| {
            b.m.dec.ffn_pre_lone = k;
            defer b.m.dec.ffn_pre_lone = right;
            try testing.expect(try dsv41.ffnPreOne(&sc, &b.m, &f.ly, f.x, f.y, &f.sa, &got));
            n.* += @intFromBool(try differs(&want, &got) != null);
        }
    }
    std.debug.print("lone row: the router's faults seen in {any} of {d} rounds\n", .{ seen, 5 * rounds });
    for (seen) |n| try testing.expect(n > 0);
    // Two numbers among the keys: both, then the lowest of the others. Wider steps may pick others there.
    var sc = b.scope();
    defer sc.deinit();
    sc.lone = true;
    var f = try front(&b, &sc, 384);
    f.ly.gate_w = try sc.zeros(&.{ 384, 5120 }, .bfloat16);
    var bias: [384]f32 = @splat(nan);
    bias[2] = 1;
    bias[200] = 2;
    f.ly.gate_bias = try sc.keep(mlx.mlx_array_new_data(&bias, &[_]c_int{ 1, 384 }, 2, .float32));
    var got: [7]A = undefined;
    try testing.expect(try dsv41.ffnPreOne(&sc, &b.m, &f.ly, f.x, f.y, &f.sa, &got));
    try dsv41.evalAll(&got);
    try testing.expectEqualSlices(u32, &.{ 200, 2, 0, 1, 3, 4 }, mlx.mlx_array_data_uint32(got[5]).?[0..6]);
}

/// wq_b on twice the threadgroups, on a layer without and one with an indexer.
pub fn query(comptime P: type, comptime pack: anytype) !void {
    var b: Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    const m = &b.m;
    m.cfg.num_attention_heads = 32;
    for (0..rounds) |i| for (m.layers[0..2]) |*from| {
        var sc = b.scope();
        defer sc.deinit();
        var ly = from.*;
        ly.wq_b = try b.fp8(&sc, &.{16384}, 1280);
        const in = [_]A{ try b.bf(&sc, &.{ 1, 1280 }), try b.bf(&sc, &.{ 1, 512 }), try b.f32s(&sc, &.{ 1, 24 }), try sc.ints(&.{@intCast(4000 + 77 * i)}, &.{1}) };
        const run = struct {
            fn run(s: *Scope, mdl: *const dsv41.Dsv41Model, l: *const dsv41.Layer, x: [4]A) ![6]A {
                const w = try dkern.wq_b.run(s, mdl, mdl.dec.wq_b, l, x[0], x[1], x[2], x[3]) orelse return error.Declined;
                return .{ w.q, w.q_idx orelse w.q, w.kv_row, w.sa.pre, w.sa.post, w.sa.comb };
            }
        }.run;
        const want = try run(&sc, m, &ly, in);
        sc.lone = true;
        defer sc.lone = false;
        try expectSame(&want, &try run(&sc, m, &ly, in));
        ly.wq_b.w = try flipped(&sc, ly.wq_b.w);
        try expectOther(&want, &try run(&sc, m, &ly, in));
    };
}

/// The first launch without its mixes and the mixes beside it, with their split, at the release's widths. Mixes of another stream must show.
pub fn mixes(comptime P: type, comptime pack: anytype) !void {
    var b: Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    const m = &b.m;
    const d = 5120;
    m.cfg.hidden_size = d;
    const k = &m.dec.in_proj;
    for (0..rounds) |_| {
        var sc = b.scope();
        defer sc.deinit();
        var ly = m.layers[0];
        ly.idx = null;
        ly.comp = null;
        ly.q_kv = try b.fp8(&sc, &.{1792}, d);
        ly.hc_attn = .{ .fn_w = try b.f32s(&sc, &.{ 24, 4 * d }), .scale = try b.f32s(&sc, &.{24}), .base = try b.f32s(&sc, &.{24}) };
        ly.attn_norm = try b.bf(&sc, &.{d});
        ly.wq_b = try b.fp8(&sc, &.{16384}, 1280);
        m.cfg.num_attention_heads = 32;
        const x = try b.bf(&sc, &.{ 1, 4, d });
        const pre = try b.f32s(&sc, &.{ 1, 4 });
        const one = try dkern.in_proj.run(&sc, k, m, &ly, x, pre, true) orelse return error.Declined;
        const w = try dkern.wq_b.run(&sc, m, m.dec.wq_b, &ly, one.qa, one.kv, one.z, try sc.ints(&.{77}, &.{1})) orelse return error.Declined;
        const want = [_]A{ one.h, one.qa, one.kv, one.z, w.sa.pre, w.sa.post, w.sa.comb };
        const two = try dkern.in_proj.run(&sc, k, m, &ly, x, pre, false) orelse return error.Declined;
        for ([_]A{ x, try b.bf(&sc, &.{ 1, 4, d }) }, 0..) |of, i| {
            const z = try dkern.in_proj.mixes(&sc, k, m, &ly, of, pre);
            const sa = try dsv41.hcSplitWide(&sc, m, z, try dsv41.hcEps(&sc, m));
            const got = [_]A{ two.h, two.qa, two.kv, z, sa.pre, sa.post, sa.comb };
            if (i == 0) try expectSame(&want, &got) else try expectOther(want[3..4], got[3..4]);
        }
    }
}

/// wo_a in tiles at the release's width; a kernel whose tiles start in the wrong place must show.
pub fn tiles(comptime P: type, comptime pack: anytype) !void {
    var b: Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    const wo_a = dkern.wo_a;
    const m = &b.m;
    const right = m.dec.wo_a_tiles;
    var wrong = right;
    wrong.handle = try dsv41.buildKernel("dsv41tp_dec_wo_a_tiles_fault", &wo_a.INS, &wo_a.OUTS, comptime dsv41.patched(wo_a.TILES_SOURCE, "metal::min(tile, 2)", "metal::min(tile, 1)"), wo_a.HEADER);
    defer wrong.deinit();
    for (0..rounds) |i| {
        var sc = b.scope();
        defer sc.deinit();
        var ly = m.layers[0];
        const w = try b.fp8(&sc, &.{ 4, 1024 }, 4096);
        ly.wo_a = w;
        ly.sink = try b.f32s(&sc, &.{ 1, 32, 1 });
        const p = [_]A{ try b.f32s(&sc, &.{ 1, 32, 8, 512 }), try b.f32s(&sc, &.{ 1, 32, 8 }), try sc.ones(&.{ 1, 32, 8 }, .float32) };
        const inv = dsv41.ropeFor(m, 0).inv;
        const meta = try sc.ints(&.{ @intCast(4000 + 77 * i), 1, 0, 8, 24, 0 }, &.{6});
        const want = [_]A{try wo_a.apply(&sc, m, &ly, m.dec.wo_a, inv, meta, p[0], p[1], p[2]) orelse return error.Declined};
        sc.lone = true;
        defer sc.lone = false;
        try expectSame(&want, &.{(try wo_a.apply(&sc, m, &ly, m.dec.wo_a, inv, meta, p[0], p[1], p[2])).?});
        m.dec.wo_a_tiles = wrong;
        defer m.dec.wo_a_tiles = right;
        try expectOther(&want, &.{(try wo_a.apply(&sc, m, &ly, m.dec.wo_a, inv, meta, p[0], p[1], p[2])).?});
    }
}

/// wo_a that asks for the splits first, against the tiles that ask for them last: one to eight splits, scores apart, all alike with the sink's among
/// them, splits without a key, and one whose sum is no number. A split's row taken for another's and a split left out must show.
pub fn asks(comptime P: type, comptime pack: anytype) !void {
    var b: Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    const wo_a = dkern.wo_a;
    const m = &b.m;
    try testing.expect(m.dec.made.first);
    const right = m.dec.wo_a_first;
    var wrong = [_]wo_a.Kernel{ right, right };
    wrong[0].handle = try dsv41.buildKernel("dsv41tp_dec_wo_a_first_fault_row", &wo_a.INS, &wo_a.OUTS, comptime dsv41.patched(wo_a.FIRST_SOURCE, "ask[j] = rows2[j * (D / 2)]", "ask[j] = rows2[((j + 1) % S) * (D / 2)]"), wo_a.HEADER);
    defer wrong[0].deinit();
    wrong[1].handle = try dsv41.buildKernel("dsv41tp_dec_wo_a_first_fault_left", &wo_a.INS, &wo_a.OUTS, comptime dsv41.patched(wo_a.FIRST_SOURCE, "pl[base + lane] : 0.0f;", "(lane == 1 ? 0.0f : pl[base + lane]) : 0.0f;"), wo_a.HEADER);
    defer wrong[1].deinit();
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    const was = dsv41.lone_lists.firsts;
    var launches: usize = 0;
    for (1..9) |s| for ([_]enum { apart, alike, empty, nan_mass, nan_score }{ .apart, .alike, .empty, .nan_mass, .nan_score }) |kind| {
        if (kind == .empty and s < 3) continue;
        errdefer std.debug.print("wo_a first: {d} splits, {t}\n", .{ s, kind });
        var sc = b.scope();
        defer sc.deinit();
        sc.lone = true;
        const S: c_int = @intCast(s);
        var ly = m.layers[0];
        ly.wo_a = try b.fp8(&sc, &.{ 4, 1024 }, 4096);
        ly.sink = if (kind == .alike) try sc.ones(&.{ 1, 32, 1 }, .float32) else try b.f32s(&sc, &.{ 1, 32, 1 });
        var p = [_]A{ try b.f32s(&sc, &.{ 1, 32, S, 512 }), if (kind == .alike) try sc.ones(&.{ 1, 32, S }, .float32) else try b.f32s(&sc, &.{ 1, 32, S }), try sc.ones(&.{ 1, 32, S }, .float32) };
        // The splits from `from` on: without a key, or as the attention leaves one that met a score which is no number.
        const from = if (kind == .empty) 2 else s - 1;
        const n: c_int = @intCast(s - from);
        const tail: ?[3]f32 = switch (kind) {
            .apart, .alike => null,
            .empty => .{ 0, -inf, 0 },
            .nan_mass => .{ nan, -inf, nan },
            .nan_score => .{ nan, nan, nan },
        };
        if (tail) |v| for (&p, [_][]const c_int{ &.{ 1, 32, n, 512 }, &.{ 1, 32, n }, &.{ 1, 32, n } }, v) |*x, shape, k| {
            const end = try sc.astype(try sc.broadcast(try sc.f(k), shape), .float32);
            x.* = if (from == 0) try flat(&sc, end) else try sc.concat(&.{ try sc.slice(x.*, 2, 0, from), end }, 2);
        };
        const inv = dsv41.ropeFor(m, 0).inv;
        const meta = try sc.ints(&.{ @intCast(61 + 977 * s), 1, 0, 8, 24, 0 }, &.{6});
        const run = struct {
            fn run(c: *Scope, mdl: *dsv41.Dsv41Model, layer: *const dsv41.Layer, i: A, at: A, x: [3]A, first: bool) ![1]A {
                mdl.dec.made.first = first;
                defer mdl.dec.made.first = true;
                return .{try dkern.wo_a.apply(c, mdl, layer, mdl.dec.wo_a, i, at, x[0], x[1], x[2]) orelse return error.Declined};
            }
        }.run;
        const want = try run(&sc, m, &ly, inv, meta, p, false);
        const got = try run(&sc, m, &ly, inv, meta, p, true);
        launches += 1;
        if (kind == .nan_mass or kind == .nan_score) {
            // Which bits a number that is none has is nobody's promise.
            try expectSame(&try numbers(&sc, want[0]), &try numbers(&sc, got[0]));
            continue;
        }
        try expectSame(&want, &got);
        if (kind == .empty) {
            try expectSame(&want, &try run(&sc, m, &ly, inv, meta, .{ try sc.slice(p[0], 2, 0, 2), try sc.slice(p[1], 2, 0, 2), try sc.slice(p[2], 2, 0, 2) }, true));
            launches += 1;
        }
        if (s < 2) continue;
        // Equal weights hide which row was whose.
        for (wrong[if (kind == .alike) 1 else 0..]) |w| {
            m.dec.wo_a_first = w;
            defer m.dec.wo_a_first = right;
            try expectOther(&want, &try run(&sc, m, &ly, inv, meta, p, true));
            launches += 1;
        }
    };
    try testing.expectEqual(launches, dsv41.lone_lists.firsts - was);
}

/// Where `x` is a number, and those numbers with zeros for the rest.
fn numbers(sc: *Scope, x: A) ![2]A {
    const y = try sc.astype(x, .float32);
    const is = try sc.op2(mlx.mlx_equal, y, y);
    return .{ is, try sc.where(is, y, try sc.f(0)) };
}

fn flat(sc: *Scope, x: A) !A {
    var y = mlx.mlx_array_new();
    return sc.res(mlx.mlx_contiguous(&y, x, false, sc.s), &y);
}

/// The attention over a list that is not full, in the splits that hold a key alone and in all eight, each through wo_a: the same words before and behind
/// the first full window, whichever text wo_a has. A split too few and cuts by the number launched must show.
pub fn lists(comptime P: type, comptime pack: anytype) !void {
    var b: Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    const attn = dkern.attn;
    const m = &b.m;
    try testing.expectEqual(dsv41.Made{ .first = true, .live = true }, m.dec.made);
    const cap = m.cfg.sliding_window + dsv41.RING_SLACK;
    const scale: f32 = 0.0442;
    const recut = try dsv41.buildKernel("dsv41tp_dec_attn_live_fault", &attn.FRESH_INS, &attn.OUTS, attn.FRESH_SOURCE, attn.HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(recut);
    var seen: [attn.MAX_SPLITS + 1]bool = @splat(false);
    var recuts: usize = 0;
    for ([_]usize{ 7, 40, 61, 127, 128, 200, 299, 361, 431, 432, 511 }) |p0| for ([_]usize{ 1, 2 }) |ratio| {
        var sc = b.scope();
        defer sc.deinit();
        sc.lone = true;
        errdefer std.debug.print("live splits: row at {d}, ratio {d}\n", .{ p0, ratio });
        const reach = (p0 + 1) / ratio;
        var ids: [512]i32 = undefined;
        for (&ids, 0..) |*id, i| id.* = if (i < reach) @intCast(i) else -1;
        const topk = try sc.ints(&ids, &.{ 1, 512 });
        const q = try b.bf(&sc, &.{ 1, 32, 512 });
        const comp = try b.bf(&sc, &.{ @intCast(reach), 512 });
        const f: attn.Fresh = .{ .ring = .{ .buf = try b.bf(&sc, &.{ @intCast(cap), 512 }), .cap = cap, .width = 512 }, .kv = try b.bf(&sc, &.{ 1, 512 }) };
        var ly = m.layers[0];
        ly.wo_a = try b.fp8(&sc, &.{ 4, 1024 }, 4096);
        ly.sink = try b.f32s(&sc, &.{ 1, 32, 1 });
        const out = struct {
            fn out(c: *Scope, mdl: *const dsv41.Dsv41Model, layer: *const dsv41.Layer, at: usize, p: attn.Partials) ![1]A {
                return .{try dkern.wo_a.apply(c, mdl, layer, mdl.dec.wo_a, dsv41.ropeFor(mdl, 0).inv, try c.ints(&.{ @intCast(at), 1, 0, 8, 24, 0 }, &.{6}), p.acc, p.m, p.l) orelse return error.Declined};
            }
        }.out;
        const all = try attn.partialsFresh(&sc, m.dec.attn_fresh, m, q, f, comp, topk, p0, scale) orelse return error.Declined;
        const want = try out(&sc, m, &ly, p0, all);
        const n = attn.liveSplits(m.cfg.sliding_window, 512, p0, reach);
        seen[n] = true;
        if (n == attn.MAX_SPLITS) continue;
        const few = try attn.partialsLive(&sc, m.dec.attn_live, m, q, f, comp, topk, p0, scale, n) orelse return error.Declined;
        try testing.expectEqual(@as(c_int, @intCast(n)), few.splits);
        try expectSame(&.{ try flat(&sc, try sc.slice(all.acc, 2, 0, n)), try flat(&sc, try sc.slice(all.m, 2, 0, n)), try flat(&sc, try sc.slice(all.l, 2, 0, n)) }, &.{ few.acc, few.m, few.l });
        for ([_]bool{ false, true }) |first| {
            m.dec.made.first = first;
            defer m.dec.made.first = true;
            try expectSame(&want, &try out(&sc, m, &ly, p0, few));
            if (n > 1) {
                const less: attn.Partials = .{ .acc = try sc.slice(few.acc, 2, 0, n - 1), .m = try sc.slice(few.m, 2, 0, n - 1), .l = try sc.slice(few.l, 2, 0, n - 1), .splits = few.splits - 1 };
                try expectOther(&want, &try out(&sc, m, &ly, p0, less));
            }
        }
        // Cut by the number launched, where such a split holds its keys: the splits themselves are others.
        const total: usize = @as(usize, @min(p0 + 1, 128)) + 512;
        if (n > 1 and (total + n - 1) / n <= 128) {
            const other = (try attn.partialsLive(&sc, recut, m, q, f, comp, topk, p0, scale, n)).?;
            try expectOther(&.{few.acc}, &.{other.acc});
            recuts += 1;
        }
    };
    try testing.expect(recuts > 0);
    // Every count of splits a list can have here ran.
    for (seen[2..], 2..) |s, n| if (!s) {
        std.debug.print("live splits: no list of {d}\n", .{n});
        return error.SplitsNotSeen;
    };
}

/// The picks of a list with a place for every key, from scores that are no number, of either sign, or -inf: every key the row reaches, in order, then -1.
/// `livePartials` leaves out splits by their number alone.
pub fn fullLists(comptime P: type, comptime pack: anytype) !void {
    var b: Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    const m = &b.m;
    // No number: positive, negative, and the one whose order is that of an empty place.
    const odd = [_]u32{ 0x7FC00000, 0xFFC00000, 0xFFFFFFFF, 0x7F800000, 0xFF800000 };
    for ([_]usize{ 1, 9, 62, 300, 511, 512 }) |n| for (0..odd.len + 2) |kind| for ([_]usize{ 1, 2 }) |ratio| {
        errdefer std.debug.print("full lists: {d} keys, scores {d}, ratio {d}\n", .{ n, kind, ratio });
        var sc = b.scope();
        defer sc.deinit();
        sc.lone = true;
        var scores: [512]u32 = undefined;
        for (scores[0..n], 0..) |*s, i| {
            const drawn = (b.rnd.random().int(u32) & 0x83FFFFFF) + 0x3C000000;
            s.* = if (kind < odd.len) odd[kind] else if (kind == odd.len and i % 3 != 0) odd[b.rnd.random().uintLessThan(usize, odd.len)] else drawn;
        }
        const x = try sc.keep(mlx.mlx_array_new_data(&scores, &[_]c_int{ 1, @intCast(n) }, 2, .float32));
        // The row reaches all keys but, for an even kind, the last.
        const reach = if (kind % 2 == 0 and n > 1) n - 1 else n;
        const got = (try dkern.topk.select(&sc, m, &m.dec.topk, .{ .scores = x, .p0 = reach * ratio - 1, .ratio = ratio }) orelse return error.Declined).picks;
        var ids: [512]i32 = undefined;
        for (&ids, 0..) |*id, i| id.* = if (i < reach) @intCast(i) else -1;
        try expectSame(&.{try sc.ints(&ids, &.{ 1, 512 })}, &.{got});
    };
}

/// Texts that the load cannot compile, each alone and both: the load goes on, says so, and a step has the words of the texts before them.
pub fn unmade(comptime P: type, comptime pack: anytype) !void {
    // The next test in this process must not find the planted error.
    defer _ = mlx.takeErrorIf("Unable to build metal library");
    var b: Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    const m = &b.m;
    const wo_a = dkern.wo_a;
    const attn = dkern.attn;
    const right = .{ m.dec.wo_a_first, m.dec.attn_live };
    var first = right[0];
    first.handle = try dsv41.buildKernel("dsv41tp_dec_wo_a_first_unmade", &wo_a.INS, &wo_a.OUTS, comptime dsv41.patched(wo_a.FIRST_SOURCE, "float2 ask[S];", "float2 ask[S]; no such word;"), wo_a.HEADER);
    defer first.deinit();
    // It fails for lists of five splits only: one count that cannot be made leaves out the text.
    const live = try dsv41.buildKernel("dsv41tp_dec_attn_live_unmade", &attn.FRESH_INS, &attn.OUTS, comptime dsv41.patched(attn.LIVE_SOURCE, "threadgroup int sel[BK];", "static_assert(S != 5, \"planted\"); threadgroup int sel[BK];"), attn.HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(live);
    var sc = b.scope();
    defer sc.deinit();
    sc.lone = true;
    const ly = &m.layers[2];
    const heads: c_int = @intCast(mlx.mlx_array_size(ly.sink));
    const p = [_]A{ try b.f32s(&sc, &.{ 1, heads, 8, 512 }), try b.f32s(&sc, &.{ 1, heads, 8 }), try sc.ones(&.{ 1, heads, 8 }, .float32) };
    const meta = try sc.ints(&.{ 61, 1, 0, 8, 24, 0 }, &.{6});
    const inv = dsv41.ropeFor(m, 2).inv;
    const want = [_]A{(try wo_a.apply(&sc, m, ly, m.dec.wo_a, inv, meta, p[0], p[1], p[2])).?};
    for ([_][2]bool{ .{ true, true }, .{ false, true }, .{ true, false }, .{ false, false } }) |sound| {
        errdefer std.debug.print("texts that compile: {any}\n", .{sound});
        m.dec.wo_a_first = if (sound[0]) right[0] else first;
        m.dec.attn_live = if (sound[1]) right[1] else live;
        try dsv41.warmLone(m);
        try testing.expectEqual(dsv41.Made{ .first = sound[0], .live = sound[1] }, m.dec.made);
        const was = dsv41.lone_lists.firsts;
        try expectSame(&want, &.{(try wo_a.apply(&sc, m, ly, m.dec.wo_a, inv, meta, p[0], p[1], p[2])).?});
        try testing.expectEqual(@intFromBool(sound[0]), dsv41.lone_lists.firsts - was);
    }
}

/// A row's experts at the release's widths: banks of `bank` experts, picks and their weights.
pub const Experts = struct { up: dsv41.Lin, down: dsv41.Lin, sup: dsv41.Lin, sdn: dsv41.Lin, idx: A, wts: A };
const bank = 8;
pub const wide = 1152;

pub fn experts(b: anytype, sc: *Scope) !Experts {
    var picks: [bank]u32 = .{ 0, 1, 2, 3, 4, 5, 6, 7 };
    b.rnd.random().shuffle(u32, &picks);
    return .{
        .up = try b.quantized(sc, &.{ bank, 2 * wide }, 5120, true),
        .down = try b.quantized(sc, &.{ bank, 5120 }, wide, true),
        .sup = try b.fp8(sc, &.{2 * wide}, 5120),
        .sdn = try b.fp8(sc, &.{5120}, wide),
        .idx = try sc.keep(mlx.mlx_array_new_data(&picks, &[_]c_int{ 1, 6 }, 2, .uint32)),
        .wts = try b.f32s(sc, &.{ 1, 6 }),
    };
}

/// The FFN's unit expand at the release's width (`tp_units`).
pub fn unitOf(sc: *Scope) !dsv41.Split {
    return .{ .pre = try sc.zeros(&.{ 1, 1, 5120 }, .bfloat16), .post = try sc.ones(&.{ 1, 1 }, .float32), .comb = try sc.zeros(&.{ 1, 1, 1 }, .float32) };
}

/// The down launch with shared activations; a kernel that gives the second column the first one's shared expert must show.
pub fn twins(comptime P: type, comptime pack: anytype) !void {
    // The text that does not ring: inside_test.zig has the other.
    inside.rings_off = true;
    defer inside.rings_off = false;
    var b: Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    const fp4 = dkern.moe_fp4;
    const k = b.m.dec.moe_fp4;
    var wrong = k;
    wrong.down_twins = try dsv41.buildKernel("dsv41tp_dec_moe_fp4_down_twins_fault", &fp4.DOWN_INS, &.{"out"}, comptime dsv41.patched(fp4.DOWN_TWINS_SOURCE, "d0 + c + (sgi - uint(TOPK)) * NC, xs", "d0 + c, xs"), fp4.HEADER);
    defer _ = mlx.mlx_fast_metal_kernel_free(wrong.down_twins);
    const run = struct {
        fn run(sc: *Scope, kern: fp4.Kernels, act: A, e: *const Experts, u: *const dsv41.Split) !A {
            return fp4.runDown(sc, kern, 1, wide, 5120, 1, 8, 6, act, e.down.w, e.down.s, e.sdn.w, e.sdn.s, e.idx, u.pre, u.post, u.comb);
        }
    }.run;
    try testing.expectEqual(8, fp4.downCols(wide, 5120, 1).?);
    for (0..rounds) |_| {
        var sc = b.scope();
        defer sc.deinit();
        const e = try experts(&b, &sc);
        const act = try b.bf(&sc, &.{ 1, 7, wide });
        const unit = try unitOf(&sc);
        const want = [_]A{try run(&sc, k, act, &e, &unit)};
        sc.lone = true;
        defer sc.lone = false;
        try expectSame(&want, &.{try run(&sc, k, act, &e, &unit)});
        try expectOther(&want, &.{try run(&sc, wrong, act, &e, &unit)});
    }
}

/// wo_b on the kit's kernel rounds apart from MLX's: no value may be further off than a hundredth of the mean size, and a
/// weight with a sign turned in every word must be.
pub fn output(comptime P: type, comptime pack: anytype) !void {
    var b: Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    for (0..rounds) |_| {
        var sc = b.scope();
        defer sc.deinit();
        var l = try b.fp8(&sc, &.{5120}, 4096);
        const x = try b.bf(&sc, &.{ 1, 4096 });
        const want = try sc.astype(try l.apply(&sc, x), .float32);
        const near = try furthest(&sc, want, try dsv41.ownProduct(&sc, &b.m, &l, x) orelse return error.Declined);
        std.debug.print("lone row: wo_b at most {e:.2} of the mean size from MLX's\n", .{near});
        try testing.expect(near < 0.01);
        l.w = try flipped(&sc, l.w);
        try testing.expect(try furthest(&sc, want, (try dsv41.ownProduct(&sc, &b.m, &l, x)).?) > 0.01);
    }
}

/// wo_b's launch that rings, in threadgroups of 32 outputs, against the kit's plain one, where nothing crosses. Two pairs of a group traded must
/// show, and outputs that are not whole groups go to the plain one.
pub fn ringOutput(comptime P: type, comptime pack: anytype) !void {
    var b: Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    if (inside.counts() == null) return error.MlxWithoutThePatch;
    const k = dkern.wo_b_ring;
    const wrong = try inside.build("dsv41tp_dec_wo_b_ring32_fault", &k.INS, &.{"y"}, comptime dsv41.patched(k.SOURCE, "made[j], made[j + 1]", "made[j ^ 2], made[(j ^ 2) + 1]"), kit.blocks.qmm.mxfp8_qmv.HEADER, .{ .rings = &.{"y"} });
    defer _ = mlx.mlx_fast_metal_kernel_free(wrong);
    for (0..rounds) |_| for ([_]c_int{ 5120, 32, 5124 }) |n| {
        var sc = b.scope();
        defer sc.deinit();
        const l = try b.fp8(&sc, &.{n}, 4096);
        const x = try b.bf(&sc, &.{ 1, 4096 });
        const got = try k.apply(&sc, b.m.dec.wo_b_ring, &l, x);
        try testing.expectEqual(@rem(n, k.per) == 0, got != null);
        inside.rings_off = true;
        defer inside.rings_off = false;
        const want = try dsv41.ownProduct(&sc, &b.m, &l, x) orelse return error.Declined;
        try expectSame(&.{want}, &.{got orelse continue});
        try expectOther(&.{want}, &.{(try k.apply(&sc, wrong, &l, x)).?});
    };
}

/// Each launch at a lone step's end at the release's widths, against the chain that other steps take. Planted: other inputs, and in each
/// text a fault: a simdgroup's sum left out, the last of equal scores, two streams exchanged, the last of equal ranks.
pub fn ends(comptime P: type, comptime pack: anytype) !void {
    var b: Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    const m = &b.m;
    const d = 5120;
    m.cfg.hidden_size = d;
    const e = dkern.ends;
    const k = m.dec.ends;
    const wrong: e.Kernels = .{
        .last = try dsv41.buildKernel("dsv41tp_dec_last_fault", &dkern.in_proj.STAGE_INS, &dkern.in_proj.STAGE_OUTS, comptime dsv41.patched(e.LAST_SOURCE, "lane < uint(NSG)", "lane + 1 < uint(NSG)"), dkern.in_proj.HEADER),
        .best = try dsv41.buildKernel("dsv41tp_dec_best_fault", &e.BEST_INS, &.{"best"}, comptime dsv41.patched(e.BEST_SOURCE, "if (v > top)", "if (v >= top)"), ""),
        .token = try dsv41.buildKernel("dsv41tp_dec_token_fault", &e.TOKEN_INS, &.{"id"}, comptime dsv41.patched(e.TOKEN_SOURCE, "] > bests", "] >= bests"), ""),
        .main = try dsv41.buildKernel("dsv41tp_dec_main_fault", &e.MAIN_INS, &.{"mains"}, comptime dsv41.patched(e.MAIN_SOURCE, "k == 1 ? x1 : x2", "k == 1 ? x2 : x1"), ""),
    };
    defer wrong.deinit();
    var ties_seen = false;
    var ranks_seen = false;
    for (0..rounds) |i| {
        var sc = b.scope();
        defer sc.deinit();
        m.norm = try b.bf(&sc, &.{d});
        var xs: [e.targets]A = undefined;
        for (&xs) |*x| x.* = try b.bf(&sc, &.{ 1, 4, d });
        const pre = try b.f32s(&sc, &.{ 1, 4 });

        const h = [_]A{try sc.rms(try dsv41.hcCollapse(&sc, xs[0], pre), m.norm, m.cfg.rms_norm_eps)};
        try expectSame(&h, &.{(try e.last(&sc, m, k.last, xs[0], pre)).?});
        try expectOther(&h, &.{(try e.last(&sc, m, k.last, xs[1], pre)).?});
        try expectOther(&h, &.{(try e.last(&sc, m, wrong.last, xs[0], pre)).?});

        var rows: [e.targets]A = undefined;
        for (&rows, xs) |*r, x| r.* = try dspark.mainRow(&sc, m, x);
        const main = [_]A{try sc.concat(&rows, -1)};
        try expectSame(&main, &.{try e.mainRows(&sc, m, k.main, &xs)});
        try expectOther(&main, &.{try e.mainRows(&sc, m, k.main, &.{ xs[1], xs[0], xs[2] })});
        try expectOther(&main, &.{try e.mainRows(&sc, m, wrong.main, &xs)});

        // 16 bits of a score leave ties in plenty; the third round has one highest score in many columns.
        const n = 64640;
        var logits = try b.words(&sc, &.{ 1, n }, .bfloat16, if (i == 2) 0x000F000F else 0x83FF83FF, 0x3C003C00);
        const blocked = try gpa.alloc(bool, 2 * n);
        defer gpa.free(blocked);
        for (blocked) |*x| x.* = b.rnd.random().boolean();
        const mask = try sc.keep(mlx.mlx_array_new_data(blocked.ptr, &[_]c_int{2 * n}, 1, .bool_));
        for ([_]usize{ 0, 1 }) |r| for ([_]A{ .{ .ctx = null }, mask }) |lo| {
            const part: dsv41.HeadPart = .{ .lin = undefined, .lo = r * n, .hi = (r + 1) * n, .rows = n, .size = 2 };
            const best = [_]A{try dspark.localBest(&sc, &part, logits, lo)};
            try expectSame(&best, &.{(try e.best(&sc, k.best, &part, logits, lo)).?});
            if (try differs(&best, &.{(try e.best(&sc, wrong.best, &part, logits, lo)).?}) != null) ties_seen = true;
            const other = try b.bf(&sc, &.{ 1, n });
            try expectOther(&best, &.{(try e.best(&sc, k.best, &part, other, lo)).?});
            logits = try b.words(&sc, &.{ 1, n }, .bfloat16, if (i == 2) 0x000F000F else 0x83FF83FF, 0x3C003C00);
        };
        const part: dsv41.HeadPart = .{ .lin = undefined, .lo = 0, .hi = n, .rows = n, .size = 2 };
        for ([_][4]f32{ .{ 3, 17, 5, 64639 }, .{ 5, 17, 5, 4 }, .{ 6, 9, -5, 4 }, .{ -std.math.inf(f32), 0, -std.math.inf(f32), 0 } }) |v| {
            const all = try sc.keep(mlx.mlx_array_new_data(&v, &[_]c_int{ 2, 2 }, 2, .float32));
            const id = [_]A{try dspark.rankBest(&sc, &part, all)};
            try expectSame(&id, &.{(try e.token(&sc, k.token, &part, all)).?});
            if (try differs(&id, &.{(try e.token(&sc, wrong.token, &part, all)).?}) != null) ranks_seen = true;
        }
    }
    try testing.expect(ties_seen and ranks_seen);
}

/// The largest difference of two rows over the first one's mean size.
fn furthest(sc: *Scope, want: A, got: A) !f64 {
    const g = try sc.astype(got, .float32);
    try dsv41.evalAll(&.{ want, g });
    const n = mlx.mlx_array_size(want);
    try testing.expectEqual(n, mlx.mlx_array_size(g));
    var sum: f64 = 0;
    var most: f64 = 0;
    for (mlx.mlx_array_data_float32(want).?[0..n], mlx.mlx_array_data_float32(g).?[0..n]) |a, c| {
        try testing.expect(std.math.isFinite(a) and std.math.isFinite(c));
        sum += @abs(a);
        most = @max(most, @abs(@as(f64, a) - c));
    }
    return most / (sum / @as(f64, @floatFromInt(n)));
}

/// A row in the window ring by one launch at the release's width, at every kind of slot, against `Ring.write`; the row one slot further must show.
pub fn rings(comptime P: type, comptime pack: anytype) !void {
    var b: Bench(P) = undefined;
    try b.open(pack);
    defer b.close();
    const right = b.m.dec.ring;
    const wrong = try dsv41.buildKernel("dsv41tp_dec_ring_fault", &dkern.ring.INS, &dkern.ring.OUTS, comptime dsv41.patched(dkern.ring.SOURCE, "uint(slot[0])", "uint(slot[0]) + 1"), "");
    defer _ = mlx.mlx_fast_metal_kernel_free(wrong);
    const cap = 144;
    for ([_]usize{ 0, 1, 77, cap - 2, cap, 5 * cap + 100 }) |p0| {
        var sc = b.scope();
        defer sc.deinit();
        // Any 16 bits, the ones that are no number among them: a copy keeps them.
        const old = try b.words(&sc, &.{ cap, 512 }, .bfloat16, 0xFFFFFFFF, 0);
        const row = try b.words(&sc, &.{ 1, 512 }, .bfloat16, 0xFFFFFFFF, 0);
        var ring: dsv41.Ring = .{ .buf = .{ .ctx = null }, .cap = cap, .width = 512 };
        dsv41.hold(&ring.buf, old);
        defer dsv41.hold(&ring.buf, .{ .ctx = null });
        const got = [_]A{try dkern.ring.put(&sc, right, &ring, row, p0) orelse return error.Declined};
        const bad = [_]A{try dkern.ring.put(&sc, wrong, &ring, row, p0) orelse return error.Declined};
        try testing.expect(try dkern.ring.put(&sc, right, &ring, try sc.astype(row, .float32), p0) == null);
        try ring.write(row, p0, sc.s);
        try expectSame(&.{ring.buf}, &got);
        try expectOther(&.{ring.buf}, &bad);
    }
}

/// The Engram projection at the release's size, cut by outputs: halves, smaller pieces, single tiles at both ends. Two
/// neighbouring pieces traded must show.
pub fn cuts() !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    var rnd: std.Random.DefaultPrng = .init(1227);
    const n = 25600;
    for (0..2) |_| {
        var sc = Scope.init(gpa, mlx.gpuStream());
        defer sc.deinit();
        const e = try parts.sample(&sc, rnd.random(), n, 6144);
        const want = try e.l.apply(&sc, e.x);
        for ([_]usize{ n / 2, 1256, 312 }) |cols| {
            var got: std.ArrayList(A) = .empty;
            defer got.deinit(gpa);
            for ([_][2]usize{ .{ 0, parts.tile }, .{ n - parts.tile, n } }) |end| {
                const y = try (try parts.view(&sc, &e.l, end[0], end[1])).apply(&sc, e.x);
                try expectSame(&.{try sc.slice(want, 1, end[0], end[1])}, &.{y});
            }
            var at: usize = 0;
            while (at < n) : (at += cols) try got.append(gpa, try (try parts.view(&sc, &e.l, at, @min(n, at + cols))).apply(&sc, e.x));
            try expectSame(&.{want}, &.{try sc.concat(got.items, 1)});
            std.mem.swap(A, &got.items[0], &got.items[1]);
            try expectOther(&.{want}, &.{try sc.concat(got.items, 1)});
        }
    }
}

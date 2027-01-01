//! Small grouped steps and verifies. Keep the product choices outside the
//! compiled regions. The optional block copy can be absent on either rank.
const builtin = @import("builtin");
const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const dsv41 = @import("deepseek_v41.zig");
const dkern = @import("decode/decode.zig");

const A = mlx.mlx_array;
const Scope = dsv41.Scope;
const Model = dsv41.Dsv41Model;
const Layer = dsv41.Layer;
const Lin = dsv41.Lin;
const Wide = dkern.wide_proj.Kernel;
const Kind = enum { qkv, qb, oa, ob };

fn ci(n: usize) c_int {
    return @intCast(n);
}

// Only tests count the actual launches, independently for each rank.
const Counts = struct { qkv: usize = 0, qb: usize = 0, oa: usize = 0, ob: usize = 0, mixes: usize = 0 };
threadlocal var launches: if (builtin.is_test) Counts else void = if (builtin.is_test) .{} else {};

/// Bare steps of five or more writers use the same path as verify. A lone
/// writer has its own merge and projection. From 33 the wide path takes over.
fn eligible(slots: usize, rows: usize) bool {
    return slots >= 2 and slots <= rows and (slots <= 8 or slots == rows) and (rows >= 6 or (rows == 5 and slots == 5)) and rows < dkern.wide_proj.least;
}

fn split(comptime which: Kind, rows: usize) usize {
    if (which == .oa) return 8;
    // A cold chain of 40 layers (fewnext, 31 December) saved >1 us on
    // both projections from 17. Q/KV traded places with MLX up to 25.
    if (rows < (if (which == .qkv) @as(usize, 26) else 17)) return 0;
    return if (which == .qb) 2 else 8;
}

fn take(comptime which: Kind, slots: usize, rows: usize) bool {
    return eligible(slots, rows) and split(which, rows) != 0;
}

/// The codes and scales are unchanged. Partial sums on the matrix units
/// have a different addition order from MLX and can change the last BF16 bit.
fn product(comptime which: Kind, sc: *Scope, m: *const Model, l: *const Lin, x: A, slots: usize) !?A {
    const shape = mlx.getShape(x);
    if (shape.len != (if (which == .oa) @as(usize, 3) else 2)) return null;
    const rows: usize = @intCast(shape[shape.len - 2]);
    if (!take(which, slots, rows) or m.chunk != null or m.act != .bfloat16) return null;
    const kernel = if (which == .oa) (m.dec.wo_a_few orelse return null).product else (m.batch.wide_proj orelse return null).codes;
    const y = try Wide.few(sc, kernel, l, x, split(which, rows), which == .oa) orelse return null;
    if (builtin.is_test) @field(launches, @tagName(which)) += 1;
    return y;
}

/// Same latent norm and head order as roundRows. Both calls can decline
/// individually, e.g. if one product has a different weight format.
pub fn queries(sc: *Scope, m: *const Model, li: usize, x: A, slots: usize) !?dsv41.Proj {
    const r: usize = @intCast(mlx.getShape(x)[0]);
    if (!take(.qkv, slots, r) and !take(.qb, slots, r)) return null;
    if (m.chunk != null or m.batch.wide_proj == null or m.act != .bfloat16) return null;
    const ly = &m.layers[li];
    const f = if (ly.q_kv) |*w| w else return null;
    const joined = try product(.qkv, sc, m, f, x, slots) orelse try f.apply(sc, x);
    const latent = try dsv41.latentOf(sc, m, ly, joined);
    const q = try product(.qb, sc, m, &ly.wq_b, latent.qr, slots) orelse try ly.wq_b.apply(sc, latent.qr);
    return .{ .q = try sc.reshape(q, &.{ ci(r), -1, ci(m.cfg.head_dim) }), .kv = latent.kv, .qr = latent.qr };
}

/// The blocked product accepts already merged, inverse-rotated heads. Its
/// output is in row order, ready for wo_b without a separate regroup.
pub fn output(sc: *Scope, m: *const Model, li: usize, heads: A, slots: usize, rows: usize) !?A {
    const a = take(.oa, slots, rows) and m.dec.wo_a_few != null;
    const b = take(.ob, slots, rows) and m.batch.wide_proj != null;
    if ((!a and !b) or m.chunk != null or m.act != .bfloat16) return null;
    const ly = &m.layers[li];
    const groups = mlx.getShape(ly.wo_a.w)[0];
    const x = try sc.transpose(try sc.reshape(heads, &.{ ci(rows), groups, -1 }), &.{ 1, 0, 2 });
    const first = try product(.oa, sc, m, &ly.wo_a, x, slots);
    if (first == null and !b) return null;
    const oa = first orelse try dsv41.attnOutA(sc, m, ly, x, null, false);
    return try product(.ob, sc, m, &ly.wo_b, oa, slots) orelse try ly.wo_b.apply(sc, oa);
}

/// Only the agreed Flash shape can start the next norm across a sum.
/// A nonzero choice uses two stream rows per group.
pub fn mixCols(slots: usize, rows: usize, agreed: bool, hosted: bool) usize {
    if (!agreed or hosted or !eligible(slots, rows)) return 0;
    return switch (rows) {
        11, 12 => 2,
        13, 14, 17...20, 26 => 3,
        16, 21...25 => 4,
        else => 0,
    };
}

pub fn mix(sc: *Scope, m: *const Model, x: A, hc: *const dsv41.Hc, eps: A, cols: usize) !dsv41.Split {
    if (cols == 0) return dsv41.hcMixSplitWide(sc, m, x, hc, eps);
    const z = try dsv41.hcMixTiles(sc, m, x, hc, eps, 2, cols);
    const sp = try dsv41.hcSplitWide(sc, m, z, eps);
    if (builtin.is_test) launches.mixes += 1;
    return sp;
}

const t = std.testing;

test "dsv41_tp few: the widths by requests and rows" {
    launches = .{};
    for ([_]usize{ 1, 2, 4, 5, 8, 9, 16, 26, 32 }) |slots| {
        for (1..385) |n| {
            const group = slots > 1 and slots <= n and (slots <= 8 or slots == n);
            try t.expectEqual(group and n >= @as(usize, if (slots == 5) 5 else 6) and n <= 32, take(.oa, slots, n));
            inline for (.{ Kind.qkv, Kind.qb, Kind.ob }) |kind| {
                try t.expectEqual(group and n >= @as(usize, if (kind == .qkv) 26 else 17) and n <= 32, take(kind, slots, n));
            }
            try t.expectEqual(0, mixCols(slots, n, false, false));
            try t.expectEqual(0, mixCols(slots, n, true, true));
            const cols = mixCols(slots, n, true, false);
            // Independent table indexed from eleven, including the gap at fifteen.
            const widths = [_]usize{ 2, 2, 3, 3, 0, 4, 3, 3, 3, 3, 4, 4, 4, 4, 4, 3 };
            const expected = if (group and n >= 11 and n <= 26) widths[n - 11] else 0;
            try t.expectEqual(expected, cols);
            if (cols != 0) try t.expect(24 % cols == 0);
        }
        // A shape check by itself must leave every count at zero.
        try t.expectEqual(Counts{}, launches);
    }
}

fn flat(sc: *Scope, y: A) !A {
    const s = mlx.getShape(y);
    if (s.len == 2) return y;
    return sc.reshape(try sc.transpose(y, &.{ 1, 0, 2 }), &.{ s[1], s[0] * s[2] });
}

/// On Linux, exercise the actual dispatch and argument preparation. Recover the
/// original codes from the packed tiles and use MLX to stand in for Metal.
fn emulate(ins: []const A, text: []const u8, shape: []const c_int, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !A {
    try t.expectEqualStrings("wide product", text);
    try t.expectEqual(3, ins.len);
    try t.expectEqual(.float16, mlx.mlx_array_dtype(ins[0]));
    try t.expectEqual(.bfloat16, dt);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    const w = mlx.getShape(ins[1]);
    const grouped = w.len == 3;
    const codes = if (grouped) blk: {
        const tiles = try sc.reshape(try sc.view(ins[1], .uint8), &.{ -1, @divExact(w[2], 8), 32, 32 });
        const plain = try sc.transpose(tiles, &.{ 0, 2, 1, 3 });
        const bytes = try sc.reshape(plain, &.{ w[0], w[1], 4 * w[2] });
        break :blk try sc.view(bytes, .uint32);
    } else ins[1];
    const l: Lin = .{ .w = codes, .s = ins[2], .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 } };
    const x = try sc.astype(ins[0], .bfloat16);
    const y = try l.apply(&sc, if (grouped) x else try sc.reshape(x, &.{ shape[0], -1 }));
    const out = try flat(&sc, y);
    try t.expectEqualSlices(c_int, shape, mlx.getShape(out));
    return sc.out(out);
}

fn checkProduct(comptime which: Kind, m: *Model) !void {
    const groups = if (which == .oa) 2 else 1;
    const k = if (which == .qb) 256 else 1024;
    const n = 64;
    var bank = Scope.init(t.allocator, m.s);
    defer bank.deinit();
    var l = try dkern.wide_proj.weights(&bank, groups, n, k);
    if (which == .oa) l.blocks = try dkern.wo_a.codeBlocks(&bank, l.w);
    const dense = try l.dense(&bank, .float32);
    const wt = if (groups > 1) try bank.transpose(dense, &.{ 0, 2, 1 }) else try bank.t2(dense);
    const first = switch (which) {
        .oa => 6,
        .qkv => 26,
        .qb, .ob => 17,
    };
    for ([_]usize{ first - 1, first, 4, 8, 9, 20, 26, 27, 32, 33 }) |r| {
        var sc = Scope.init(t.allocator, m.s);
        defer sc.deinit();
        const x = try dkern.wide_proj.inputs(&sc, groups, r, k);
        const ref = try flat(&sc, try sc.matmul(try sc.astype(x, .float32), wt));
        const plain = try flat(&sc, try l.apply(&sc, x));
        const normal = try dkern.moe_nax.compare(&sc, ref, plain, r, groups * n);
        try t.expect(normal.worst < 0.01 and normal.control > 0.5);
        for ([_]usize{ 1, 2, 4, 8, r }) |writers| {
            launches = .{};
            const got = try product(which, &sc, m, &l, x, writers);
            const ran = (r >= first or (which == .oa and writers == 5 and r == 5)) and r <= 32 and writers >= 2 and writers <= r;
            try t.expectEqual(ran, got != null);
            var counts: Counts = .{};
            @field(counts, @tagName(which)) = @intFromBool(ran);
            try t.expectEqual(counts, launches);
            const y = got orelse continue;
            try t.expectEqualSlices(c_int, mlx.getShape(plain), mlx.getShape(y));
            const err = try dkern.moe_nax.compare(&sc, ref, y, r, groups * n);
            // control compares every result against the neighboring reference row.
            try t.expect(err.worst < 0.01 and err.control > 0.5);
            try t.expect((try dkern.moe_nax.compare(&sc, plain, y, r, groups * n)).worst < 0.01);
        }
    }
    if (which == .oa) {
        launches = .{};
        l.blocks = .{ .ctx = null };
        const x = try dkern.wide_proj.inputs(&bank, groups, 6, k);
        try t.expect(try product(.oa, &bank, m, &l, x, 2) == null);
        try t.expectEqual(Counts{}, launches);
    }
}

test "dsv41_tp few: grouped and plain products at both boundaries, counts and F32 reference with shifted row control" {
    const metal = mlx.metalKernelsAvailable() and !mlx.virtualGpu() and kit.mlx_device.naxAvailable();
    const s = if (metal) mlx.gpuStream() else mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var m: Model = undefined;
    m.s = s;
    m.chunk = null;
    m.act = .bfloat16;
    m.batch = .{};
    m.batch.wide_proj = if (metal) try Wide.build() else std.mem.zeroes(Wide);
    defer if (metal) m.batch.wide_proj.?.deinit();
    m.dec.wo_a_few = if (metal) try dkern.wo_a.Few.build() else std.mem.zeroes(dkern.wo_a.Few);
    defer if (metal) m.dec.wo_a_few.?.deinit();
    const old = dkern.stand_in;
    defer dkern.stand_in = old;
    dkern.stand_in = if (metal) null else &emulate;
    inline for (std.enums.values(Kind)) |kind| try checkProduct(kind, &m);
    try checkGrouped(&m);
}

fn checkGrouped(m: *Model) !void {
    var bank = Scope.init(t.allocator, m.s);
    defer bank.deinit();
    var layers: [1]Layer = undefined;
    const ly = &layers[0];
    m.layers = &layers;
    m.cfg.head_dim = 256;
    m.cfg.rms_norm_eps = 1e-6;
    ly.q_kv = try dkern.wide_proj.weights(&bank, 1, 512, 1024);
    ly.q_norm = try bank.ones(&.{256}, .bfloat16);
    ly.wq_b = try dkern.wide_proj.weights(&bank, 1, 2048, 256);
    ly.wo_a = try dkern.wide_proj.weights(&bank, 2, 512, 1024);
    ly.wo_a.blocks = try dkern.wo_a.codeBlocks(&bank, ly.wo_a.w);
    ly.wo_b = try dkern.wide_proj.weights(&bank, 1, 1024, 1024);
    const blocks = ly.wo_a.blocks;
    const wide = m.batch.wide_proj;
    var chunk: @import("prompt/ride_rounds.zig").Chunk = undefined;
    for ([_]usize{ 5, 6, 16, 17, 25, 26, 32 }) |r| {
        var sc = Scope.init(t.allocator, m.s);
        defer sc.deinit();
        const slots = if (r == 5) r else @min(r, 8);
        const x = try dkern.wide_proj.inputs(&sc, 1, r, 1024);
        const heads = try dkern.wide_proj.inputs(&sc, 1, r, 2048);
        const p = try dsv41.qkvRows(&sc, m, ly, x);
        const y = try dsv41.attnOutRoped(&sc, m, ly, heads);
        // With and without each optional handle, as well as a hosted round.
        for ([_]bool{ true, false, true, false, true }, [_]bool{ false, true, true, false, true }, 0..) |has_blocks, has_wide, i| {
            const hosted = i == 4;
            ly.wo_a.blocks = if (has_blocks) blocks else .{ .ctx = null };
            m.batch.wide_proj = if (has_wide) wide else null;
            m.chunk = if (hosted) &chunk else null;
            defer {
                ly.wo_a.blocks = blocks;
                m.batch.wide_proj = wide;
                m.chunk = null;
            }
            launches = .{};
            const q = try queries(&sc, m, 0, x, slots);
            const a = try output(&sc, m, 0, heads, slots, r);
            const second = has_wide and r >= 17 and !hosted;
            const first = has_blocks and !hosted;
            try t.expectEqual(Counts{
                .oa = @intFromBool(first),
                .ob = @intFromBool(second),
                .qkv = @intFromBool(second and r >= 26),
                .qb = @intFromBool(second),
            }, launches);
            try t.expectEqual(second, q != null);
            try t.expectEqual(first or second, a != null);
            if (q) |got| {
                try close(&sc, p.q, got.q, r);
                try close(&sc, p.kv, got.kv, r);
                try close(&sc, p.qr, got.qr, r);
            }
            if (a) |out| try close(&sc, y, out, r);
        }
    }
}

fn close(sc: *Scope, a: A, b: A, rows: usize) !void {
    try t.expectEqualSlices(c_int, mlx.getShape(a), mlx.getShape(b));
    const err = try dkern.moe_nax.compare(sc, a, b, rows, mlx.mlx_array_size(a) / rows);
    try t.expect(err.worst < 0.015 and err.control > 0.5);
}

test "dsv41_tp few: two-row mixes, full F32 splits, controls and wrong scale" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !kit.mlx_device.naxAvailable()) return error.SkipZigTest;
    const words = @import("../lone_test.zig");
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var m: Model = undefined;
    m.s = s;
    m.hc_tg = 1024;
    m.cfg.dsv4_hc_mult = 4;
    m.cfg.dsv4_hc_sinkhorn_iters = 20;
    m.cfg.rms_norm_eps = 1e-6;
    m.cfg.dsv4_hc_eps = 1e-6;
    m.hc_stage_kernel = try dsv41.buildKernel("dsv41tp_hc_stage", &dsv41.HC_STAGE_INS, &dsv41.HC_STAGE_OUTS, dsv41.HC_STAGE_SOURCE, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(m.hc_stage_kernel);
    m.hc_mix_kernel = try dsv41.buildKernel("dsv41tp_hc_mix", &.{ "x", "fn", "scale", "base", "eps" }, &.{"z"}, dsv41.HC_MIX_SOURCE, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(m.hc_mix_kernel);
    m.hc_split_kernel = try dsv41.buildKernel("dsv41tp_hc_split", &.{ "z", "eps" }, &.{ "pre", "post", "comb" }, dsv41.HC_SPLIT_SOURCE, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(m.hc_split_kernel);
    var bank = Scope.init(t.allocator, s);
    defer bank.deinit();
    const eps = try dsv41.hcEps(&bank, &m);
    const hc: dsv41.Hc = .{
        .fn_w = try bank.astype(try dkern.wide_proj.inputs(&bank, 1, 24, 4 * 5120), .float32),
        .scale = try bank.mul(try bank.ones(&.{24}, .float32), try bank.f(0.01)),
        .base = try bank.zeros(&.{24}, .float32),
    };
    var fault = hc;
    fault.scale = try bank.mul(hc.scale, try bank.f(-1));
    const all = try dkern.wide_proj.inputs(&bank, 27, 4, 5120);
    const norm = try bank.ones(&.{5120}, .bfloat16);
    for (10..28) |n| {
        var sc = Scope.init(t.allocator, s);
        defer sc.deinit();
        const x = try sc.slice(all, 0, 0, n);
        const ref = if (n <= dsv41.region_rows)
            (try dsv41.hcStage(&sc, &m, x, null, try sc.ones(&.{ ci(n), 4 }, .float32), &hc, norm)).sp
        else
            try dsv41.hcMixSplitWide(&sc, &m, x, &hc, eps);
        for ([_]usize{ 1, 2, 4, 8 }) |writers| {
            launches = .{};
            const cols = mixCols(writers, n, true, false);
            const got = try mix(&sc, &m, x, &hc, eps, cols);
            const ran = writers > 1 and ((n >= 11 and n <= 14) or (n >= 16 and n <= 26));
            try t.expectEqual(Counts{ .mixes = @intFromBool(ran) }, launches);
            try words.expectSame(&.{ ref.pre, ref.post, ref.comb }, &.{ got.pre, got.post, got.comb });
            if (ran and writers == 2) {
                const bad = try mix(&sc, &m, x, &fault, eps, cols);
                try words.expectOther(&.{ ref.pre, ref.post, ref.comb }, &.{ bad.pre, bad.post, bad.comb });
            }
        }
    }
}

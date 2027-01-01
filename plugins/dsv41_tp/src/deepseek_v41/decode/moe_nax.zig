//! A rank's experts on the matrix units, for calls of up to 384 rows: up to sixteen slots of an expert a pass, its
//! weights read and decoded once for all of them. The sums round in another order than `moe_fp4`'s.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const log = @import("mlx_serve").log;
const kernelSource = @import("../../kernel_text.zig").source;
const dsv41 = @import("../deepseek_v41.zig");
const fp4 = @import("moe_fp4.zig");
const round_forms = @import("../round_forms.zig");

const A = mlx.mlx_array;

/// The most rows of a greedy round, and of one launch of the experts. The plan's threadgroup memory ends here: 31.0 of 32.8 KB with
/// `plan_experts` experts and six a row.
pub const max_rows = 384;
const plan_experts = 384;

/// The most rows of a draft group: thirty-two requests with five drafts each.
pub const draft_rows = @max(160, max_rows);
/// Slots a pass, and rows a shared pass: the matrix unit's tile.
const span = 16;

const HEADER = fp4.HEADER ++ kernelSource("plugins/deepseek_v41/kernels/dec_moe_nax_header.metal");
const UP_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_moe_nax_up.metal");
const DOWN_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_moe_nax_down.metal");
const UP_INS = fp4.UP_INS ++ [_][*:0]const u8{"plan"};

/// `HEADER` for routed scales of four bits (`packScales`): byte s / 2 of a weight row holds its scales s and s + 1, the even one low, and the
/// kernel puts back the high nibble 7. Order and count of the loads stay, an expert reads 3 % fewer bytes. The shared expert keeps its bytes.
const NIB_HEADER = dsv41.patched(dsv41.patched(HEADER,
    \\const device uint8_t* sp = sc + (row + fy) * (K / 32) + fx;
,
    \\constexpr uint SBITS = SHARED ? 8u : 4u;
    \\  constexpr uint SR = uint(K) / 256 * SBITS + uint(K) % 256 * SBITS / 256;  // scale bytes a weight row
    \\  const device uint8_t* sp = sc + (row + fy) * SR + (SHARED ? fx : fx >> 1);
),
    \\es[g][r] = sp[JR[r] * (K / 32) + 4 * (k0 + g)];
,
    \\if constexpr (SHARED) es[g][r] = sp[JR[r] * SR + 4 * (k0 + g)];
    \\        else es[g][r] = uchar(0x70 | ((sp[JR[r] * SR + 2 * (k0 + g)] >> (4 * (fx & 1))) & 15));
);

pub const Kernels = struct {
    up: mlx.mlx_fast_metal_kernel,
    down: mlx.mlx_fast_metal_kernel,
    /// Both launches on `NIB_HEADER`; null in a load that made no packed scales.
    nib_up: ?mlx.mlx_fast_metal_kernel = null,
    nib_down: ?mlx.mlx_fast_metal_kernel = null,

    pub fn deinit(self: Kernels) void {
        inline for (.{ self.up, self.down }) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
        inline for (.{ self.nib_up, self.nib_down }) |k| if (k) |x| {
            _ = mlx.mlx_fast_metal_kernel_free(x);
        };
    }
};

pub fn build() !Kernels {
    var k = try buildOn("", HEADER);
    errdefer k.deinit();
    if (round_forms.on(.nib)) {
        const n = try buildOn("_nib", NIB_HEADER);
        k.nib_up = n.up;
        k.nib_down = n.down;
    }
    return k;
}

/// `s` `[experts, rows, k / 32]` in e8m0 bytes as `[experts, rows, k / 64]`, two scales a byte, in uint16 words of one byte's worth. Null
/// where `0x70 | nibble` does not give every byte back: a scale outside 112..127.
fn nibbles(sc: *dsv41.Scope, s: A) !?A {
    const w = try sc.view(s, .uint16);
    const low = try sc.astype(try sc.u(15), .uint16);
    const four = try sc.astype(try sc.u(4), .uint16);
    var hi = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_right_shift(&hi, w, four, sc.s));
    _ = try sc.keep(hi);
    var x = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_bitwise_and(&x, w, low, sc.s));
    _ = try sc.keep(x);
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_bitwise_and(&y, hi, try sc.astype(try sc.u(0xF0), .uint16), sc.s));
    // The two nibbles do not overlap, so the sum is their OR.
    const two = try sc.add(x, try sc.keep(y));
    // What the kernel reads back: the even scale in the low byte, the odd one in the high byte.
    var odd = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_right_shift(&odd, two, four, sc.s));
    _ = try sc.keep(odd);
    var up = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_multiply(&up, odd, try sc.astype(try sc.u(256), .uint16), sc.s));
    _ = try sc.keep(up);
    const back = try sc.add(try sc.add(x, up), try sc.astype(try sc.u(0x7070), .uint16));
    var eq = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_equal(&eq, back, w, false, sc.s));
    _ = try sc.keep(eq);
    try mlx.check(mlx.mlx_array_eval(eq));
    var same = false;
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    return if (same) two else null;
}

fn packable(s: A) bool {
    if (s.ctx == null or mlx.mlx_array_dtype(s) != .uint8) return false;
    const sh = mlx.getShape(s);
    return sh.len == 3 and @rem(sh[2], 2) == 0;
}

/// A scale outside 112..127 leaves this layer on the original byte kernels.
pub fn packScales(m: *dsv41.Dsv41Model, up: A, down: A) !?[2]A {
    if (!packable(up) or !packable(down)) return null;
    var sc = dsv41.Scope.init(m.gpa, m.s);
    defer sc.deinit();
    const a = try nibbles(&sc, up);
    const b = if (a != null) try nibbles(&sc, down) else null;
    const two = [2]A{ a orelse return null, b orelse return null };
    var out: [2]A = undefined;
    for (two, &out) |t, *o| {
        var all = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&all, t, .uint8, m.s));
        _ = try m.own(all);
        try mlx.check(mlx.mlx_array_eval(all));
        const sh = mlx.getShape(all);
        var one = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&one, all, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, sh[1], sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, m.s));
        o.* = try m.own(one);
    }
    return out;
}

/// The packed scales `fused` reads now: where the form is on and the load has its kernels and the layer's copy.
fn nibOf(nax: Kernels, e: *const dsv41.Experts, comptime grouped: bool) ?[2]A {
    // Short prompt segments also use these kernels and always read the original bytes.
    if (!grouped or nax.nib_up == null or nax.nib_down == null or !round_forms.on(.nib)) return null;
    return e.nib;
}

fn buildOn(comptime suffix: []const u8, comptime header: [:0]const u8) !Kernels {
    const up = try dsv41.buildKernel("dsv41tp_dec_moe_nax_up" ++ suffix, &UP_INS, &.{"out"}, UP_SOURCE, header);
    errdefer _ = mlx.mlx_fast_metal_kernel_free(up);
    return .{ .up = up, .down = try dsv41.buildKernel("dsv41tp_dec_moe_nax_down" ++ suffix, &fp4.TWIN_DOWN_INS, &.{"parts"}, DOWN_SOURCE, header) };
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

/// Threads a threadgroup: small groups, one simdgroup an item.
const threads = 64;

/// Simdgroups in flight a core where gate/up pulls its items. Fewer leave the memory idle, more finish later.
const in_flight = 24;

/// The groups that pull, or 0 where the cores are unknown or the items too few.
fn pullers(items: usize, cores: usize) usize {
    const groups = cores * in_flight * 32 / threads;
    return if (groups * threads / 32 < items) groups else 0;
}

/// `[rows, topk + 1, n]`, as `moe_fp4.moeUp` lays it out.
pub fn runUp(sc: *dsv41.Scope, kern: fp4.Kernels, nax: Kernels, g: fp4.Up, x: A, idx: A, wts: A, plan: A) !A {
    std.debug.assert(g.rows <= draft_rows and g.k % 128 == 0 and g.n % 16 == 0);
    const most = groupsOf(g, g.n / 16);
    const pull = pullers(most * threads / 32, @import("mlx_serve").mlx_device.device().gpu_cores);
    const groups = if (pull > 0) pull else most;
    return fp4.twinLaunch(sc, nax.up, &.{ x, g.w, g.s, g.sw, g.ss, idx, wts, kern.lim, plan }, &.{ ci(g.rows), ci(g.topk + 1), ci(g.n) }, .bfloat16, .{ groups * threads, 1 }, threads, &.{
        .{ "K", g.k }, .{ "N", g.n }, .{ "TOPK", g.topk }, .{ "PULL", @intFromBool(pull > 0) },
    }, true);
}

/// The rows `fused` takes. Fewer run the twin launches (moe_fp4.zig).
pub fn serves(rows: usize) bool {
    return rows > 32 and rows <= max_rows;
}

/// The same for a draft group.
pub fn servesDraft(rows: usize) bool {
    return rows > 32 and rows <= draft_rows;
}

var logged = false;

/// `moe_fp4.fused` on the matrix units. Null where the layer is not in the served formats.
pub fn fused(sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, kern: fp4.Kernels, nax: Kernels, ly: *const dsv41.Layer, h: A, idx: A, wts: A, unit: *const dsv41.Split, comptime grouped: bool) !?A {
    if (!mlx.streamIsGpu(sc.s)) return null;
    var g = fp4.upArgs(m, ly, h, idx, wts, draft_rows) orelse return null;
    var d = fp4.downArgs(ly, g.rows, g.n, g.topk, unit.pre, unit, draft_rows) orelse return null;
    const bank = ly.experts.down.w;
    if (g.experts == 0 or g.experts > plan_experts or mlx.getShape(bank)[0] != ci(g.experts)) return null;
    if (g.k % 128 != 0 or g.n % 128 != 0 or d.n % 32 != 0) return null;
    var on = nax;
    if (nibOf(nax, &ly.experts, grouped)) |s| {
        on.up = nax.nib_up.?;
        on.down = nax.nib_down.?;
        g.s = s[0];
        d.s = s[1];
    }
    const plan = try fp4.runTwinPlan(sc, kern, idx, g, span);
    const parts = try runDown(sc, on, g, d, try runUp(sc, kern, on, g, h, idx, wts, plan), idx, plan);
    const y = try fp4.runTwinSum(sc, kern, g.rows, g.topk, d.n, d.hc, parts, unit.pre, unit.post, unit.comb);
    if (!logged) {
        logged = true;
        log.info("[dsv41-moe-nax] engaged rows={d} topk={d} experts={d} rank={d}\n", .{ g.rows, g.topk, g.experts, m.tp.rank });
    }
    return try sc.reshape(y, &.{ ci(g.rows), ci(g.k) });
}

/// The most groups the routes can fill, `per` items a pass.
fn groupsOf(g: fp4.Up, per: usize) usize {
    const passes = @min(g.rows * g.topk, g.experts + g.rows * g.topk / span) + (g.rows + span - 1) / span;
    const sgs = threads / 32;
    return (passes * per + sgs - 1) / sgs;
}

/// The slot sums `[rows * (topk + 1), n]` in f32 `moe_fp4.runTwinSum` adds up.
pub fn runDown(sc: *dsv41.Scope, nax: Kernels, g: fp4.Up, d: fp4.Down, act: A, idx: A, plan: A) !A {
    std.debug.assert(g.rows <= draft_rows and d.k % 128 == 0 and d.n % 32 == 0);
    const groups = groupsOf(g, d.n / 32);
    return fp4.twinLaunch(sc, nax.down, &.{ act, d.w, d.s, d.sw, d.ss, idx, plan }, &.{ ci(g.rows * (g.topk + 1)), ci(d.n) }, .float32, .{ groups * threads, 1 }, threads, &.{
        .{ "K", d.k }, .{ "N", d.n }, .{ "TOPK", g.topk },
    }, true);
}

const Part = enum { up, down, whole };

/// What one side made: the twin launches cut at their own 64 rows, so up to six pieces.
const Out = struct {
    parts: [(draft_rows + fp4.twin_rows - 1) / fp4.twin_rows]A = undefined,
    n: usize = 0,

    fn add(self: *Out, a: A) void {
        self.parts[self.n] = a;
        self.n += 1;
    }

    fn joined(self: *const Out, sc: *dsv41.Scope) !A {
        return if (self.n == 1) self.parts[0] else sc.concat(self.parts[0..self.n], 0);
    }
};

const Inputs = struct { x: A, act: A, idx: A, wts: A };

/// The twin launches up to the slot sums; `down` reads `in.act`, `whole` its own gate/up.
fn runTwin(sc: *dsv41.Scope, kern: fp4.Kernels, g: fp4.Up, d: fp4.Down, in: Inputs, idx: A, part: Part) !Out {
    var out: Out = .{};
    var lo: usize = 0;
    while (lo < g.rows) {
        const hi = @min(g.rows, lo + fp4.twin_rows);
        var h = g;
        h.rows = hi - lo;
        const ids = try sc.slice(idx, 0, lo, hi);
        var y = try sc.slice(in.act, 0, lo, hi);
        if (part != .down) y = try fp4.runTwinUp(sc, kern, h, try sc.slice(in.x, 0, lo, hi), ids, try sc.slice(in.wts, 0, lo, hi), try fp4.runTwinPlan(sc, kern, ids, h, 4));
        if (part != .up) {
            const pass = fp4.downPass(h.rows);
            y = try fp4.runTwinDown(sc, kern, d, h, y, ids, try fp4.runTwinPlan(sc, kern, ids, h, pass.span), pass, false);
        }
        out.add(y);
        lo = hi;
    }
    return out;
}

fn runNax(sc: *dsv41.Scope, kern: fp4.Kernels, nax: Kernels, g: fp4.Up, d: fp4.Down, in: Inputs, idx: A, part: Part) !Out {
    const plan = try fp4.runTwinPlan(sc, kern, idx, g, span);
    const y = if (part == .down) in.act else try runUp(sc, kern, nax, g, in.x, idx, in.wts, plan);
    var out: Out = .{};
    out.add(if (part == .up) y else try runDown(sc, nax, g, d, y, idx, plan));
    return out;
}

const topk = 6;

pub const Diff = struct { worst: f64, equal: f64, control: f64 };

/// The largest relative RMS difference of any slot, the share of equal words, and what the check says of a slot
/// compared with the one after it.
pub fn compare(sc: *dsv41.Scope, a: A, b: A, slots: usize, n: usize) !Diff {
    const fa = try sc.astype(a, .float32);
    const fb = try sc.astype(b, .float32);
    try dsv41.evalAll(&.{ fa, fb });
    const x = (mlx.mlx_array_data_float32(fa) orelse return error.NoData)[0 .. slots * n];
    const y = (mlx.mlx_array_data_float32(fb) orelse return error.NoData)[0 .. slots * n];
    var out: Diff = .{ .worst = 0, .equal = 0, .control = std.math.inf(f64) };
    var same: usize = 0;
    for (0..slots) |s| {
        const next = (s + 1) % slots;
        var d: f64 = 0;
        var moved: f64 = 0;
        var sum: f64 = 0;
        for (0..n) |i| {
            const u: f64 = x[s * n + i];
            const v: f64 = y[s * n + i];
            const o: f64 = y[next * n + i];
            if (!std.math.isFinite(u) or !std.math.isFinite(v)) return error.NotFinite;
            d += (u - v) * (u - v);
            moved += (u - o) * (u - o);
            sum += u * u;
            same += @intFromBool(u == v);
        }
        if (sum == 0) return error.EmptySlot;
        out.worst = @max(out.worst, @sqrt(d / sum));
        out.control = @min(out.control, @sqrt(moved / sum));
    }
    out.equal = @as(f64, @floatFromInt(same)) / @as(f64, @floatFromInt(slots * n));
    return out;
}

fn bits(sc: *dsv41.Scope, shape: []const c_int, seed: u64) !A {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, seed));
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_bits(&o, shape.ptr, shape.len, 4, key, sc.s));
    return sc.keep(o);
}

/// e8m0 bytes 118 to 121, so a scale read from the wrong place shows.
pub fn scaleBytes(sc: *dsv41.Scope, shape: []const c_int, seed: u64) !A {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, seed));
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_randint(&o, try sc.i(118), try sc.i(122), shape.ptr, shape.len, .int32, key, sc.s));
    return sc.astype(try sc.keep(o), .uint8);
}

test "moe nax: gate/up pulls its items only where the cores are known and the items many" {
    try std.testing.expectEqual(960, pullers(8000, 80));
    try std.testing.expectEqual(0, pullers(1920, 80));
    try std.testing.expectEqual(960, pullers(1921, 80));
    try std.testing.expectEqual(0, pullers(8000, 0));
}

test "moe nax: serves a round from 33 rows to its limit, and a draft group of thirty-two requests" {
    for (0..max_rows + 65) |rows| {
        try std.testing.expectEqual(rows >= 33 and rows <= max_rows, serves(rows));
        try std.testing.expectEqual(rows >= 33 and rows <= draft_rows, servesDraft(rows));
    }
}

test "moe nax: the plan of the widest round over all experts is the routes, expert by expert" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    var sc = dsv41.Scope.init(std.testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    var kern = try fp4.build(10);
    defer kern.deinit();
    const slots = max_rows * topk;
    var routes: [slots]u32 = undefined;
    // Popular experts first: from one row up to hundreds each.
    for (0..max_rows) |r| for (0..topk) |j| {
        routes[r * topk + j] = @intCast(if (j < 2) j else (r * (j + 1) + 64 * j) % plan_experts);
    };
    var want: [2 + 2 * slots]u32 = @splat(0);
    var at: usize = 0;
    for (0..plan_experts) |e| {
        const first = at;
        for (routes, 0..) |id, i| if (id == e) {
            if ((at - first) % span == 0) {
                want[1 + want[0]] = @intCast(at);
                want[0] += 1;
            }
            want[2 + slots + at] = @intCast(i);
            at += 1;
        };
    }
    want[1 + want[0]] = slots;
    const none: A = .{ .ctx = null };
    const g: fp4.Up = .{ .rows = max_rows, .k = 0, .n = 0, .topk = topk, .experts = plan_experts, .w = none, .s = none, .sw = none, .ss = none };
    const idx = try sc.keep(mlx.mlx_array_new_data(&routes, &[_]c_int{ max_rows, topk }, 2, .uint32));
    const plan = try fp4.runTwinPlan(&sc, kern, idx, g, span);
    try dsv41.evalAll(&.{plan});
    try std.testing.expectEqualSlices(u32, &want, (mlx.mlx_array_data_uint32(plan) orelse return error.NoData)[0..want.len]);
}

test "moe nax: both launches match the twin launches to rounding, with full and partly filled tiles" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !@import("mlx_serve").mlx_device.naxAvailable()) return error.SkipZigTest;
    const k = 1024;
    const n = 1152;
    const few = 16;
    var sc = dsv41.Scope.init(std.testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    var kern = try fp4.build(10);
    defer kern.deinit();
    const nax = try build();
    defer nax.deinit();
    const mask = try sc.u(0xBFBFBFBF);
    const sw = try sc.keep(try maskBits(&sc, &.{ 2 * n, k / 4 }, 3, mask));
    const dw = try sc.keep(try maskBits(&sc, &.{ k, n / 4 }, 8, mask));
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 5));
    for ([_]usize{ 33, 40, 64, 128, 160, 192, 193, 256, 320, 384 }) |rows| {
        const g: fp4.Up = .{ .rows = rows, .k = k, .n = n, .topk = topk, .experts = few, .w = try bits(&sc, &.{ few, 2 * n, k / 8 }, 1), .s = try scaleBytes(&sc, &.{ few, 2 * n, k / 32 }, 2), .sw = sw, .ss = try scaleBytes(&sc, &.{ 2 * n, k / 32 }, 4) };
        const d: fp4.Down = .{ .k = n, .n = k, .hc = 1, .nc = fp4.downCols(n, k, 1).?, .w = try bits(&sc, &.{ few, k, n / 8 }, 6), .s = try scaleBytes(&sc, &.{ few, k, n / 32 }, 7), .sw = dw, .ss = try scaleBytes(&sc, &.{ k, n / 32 }, 9) };
        var routes: [draft_rows][topk]u32 = undefined;
        for (&routes, 0..) |*r, i| for (r, 0..) |*id, j| {
            id.* = @intCast((3 * i + j) % few);
        };
        var ws: [draft_rows * topk]f32 = undefined;
        for (&ws, 0..) |*v, i| v.* = 0.05 + 0.01 * @as(f32, @floatFromInt(i % 29));
        var x = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ ci(rows), k }, 2, .bfloat16, 0, 0.5, key, sc.s));
        const idx = try sc.keep(mlx.mlx_array_new_data(&routes, &[_]c_int{ ci(rows), topk }, 2, .uint32));
        const wts = try sc.keep(mlx.mlx_array_new_data(&ws, &[_]c_int{ ci(rows), topk }, 2, .float32));
        var in: Inputs = .{ .x = try sc.keep(x), .act = undefined, .idx = idx, .wts = wts };
        in.act = in.x;
        in.act = try (try runTwin(&sc, kern, g, d, in, idx, .up)).joined(&sc);
        for ([_]Part{ .up, .down, .whole }) |part| {
            const want = try (try runTwin(&sc, kern, g, d, in, idx, part)).joined(&sc);
            const got = try (try runNax(&sc, kern, nax, g, d, in, idx, part)).joined(&sc);
            const e = try compare(&sc, want, got, rows * (topk + 1), if (part == .up) n else k);
            try std.testing.expect(e.control > 0.5);
            try std.testing.expect(e.worst < 0.01);
        }
    }
}

/// The header with each pair of inputs taken from its word by mask and shift, as it was up to 0.6.3.
const BY_MASK = dsv41.patched(HEADER,
    \\          vec<T, 4> xw = as_type<vec<T, 4>>(SHARED ? (t == 0 ? xv[h].xy : xv[h].zw) : (t == 0 ? xv[h].xz : xv[h].yw));
    \\          a[4 * h + 0] = xw[0];
    \\          a[4 * h + (SHARED ? 1 : 2)] = xw[1];
    \\          a[4 * h + (SHARED ? 2 : 1)] = xw[2];
    \\          a[4 * h + 3] = xw[3];
,
    \\          const uint2 xw = SHARED ? (t == 0 ? xv[h].xy : xv[h].zw) : (t == 0 ? xv[h].xz : xv[h].yw);
    \\          a[4 * h + 0] = as_type<T>(ushort(xw.x & 0xFFFFu));
    \\          a[4 * h + (SHARED ? 1 : 2)] = as_type<T>(ushort(xw.x >> 16));
    \\          a[4 * h + (SHARED ? 2 : 1)] = as_type<T>(ushort(xw.y & 0xFFFFu));
    \\          a[4 * h + 3] = as_type<T>(ushort(xw.y >> 16));
);

test "moe nax: inputs read as bf16 give the words of inputs taken out by mask, at every width" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !@import("mlx_serve").mlx_device.naxAvailable()) return error.SkipZigTest;
    const k = 256;
    const n = 128;
    const few = 16;
    var kept = dsv41.Scope.init(std.testing.allocator, mlx.gpuStream());
    defer kept.deinit();
    var kern = try fp4.build(10);
    defer kern.deinit();
    const nax = try build();
    defer nax.deinit();
    const old = try buildOn("_by_mask", BY_MASK);
    defer old.deinit();
    const mask = try kept.u(0xBFBFBFBF);
    var g: fp4.Up = .{ .rows = max_rows, .k = k, .n = n, .topk = topk, .experts = few, .w = try bits(&kept, &.{ few, 2 * n, k / 8 }, 1), .s = try scaleBytes(&kept, &.{ few, 2 * n, k / 32 }, 2), .sw = try kept.keep(try maskBits(&kept, &.{ 2 * n, k / 4 }, 3, mask)), .ss = try scaleBytes(&kept, &.{ 2 * n, k / 32 }, 4) };
    const d: fp4.Down = .{ .k = n, .n = k, .hc = 1, .nc = fp4.downCols(n, k, 1).?, .w = try bits(&kept, &.{ few, k, n / 8 }, 6), .s = try scaleBytes(&kept, &.{ few, k, n / 32 }, 7), .sw = try kept.keep(try maskBits(&kept, &.{ k, n / 4 }, 8, mask)), .ss = try scaleBytes(&kept, &.{ k, n / 32 }, 9) };
    var routes: [max_rows][topk]u32 = undefined;
    for (&routes, 0..) |*r, i| for (r, 0..) |*id, j| {
        id.* = @intCast((3 * i + j) % few);
    };
    var ws: [max_rows * topk]f32 = undefined;
    for (&ws, 0..) |*v, i| v.* = 0.05 + 0.01 * @as(f32, @floatFromInt(i % 29));
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 5));
    var x = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ max_rows, k }, 2, .bfloat16, 0, 0.5, key, kept.s));
    const all = try kept.keep(x);
    const idx = try kept.keep(mlx.mlx_array_new_data(&routes, &[_]c_int{ max_rows, topk }, 2, .uint32));
    const wts = try kept.keep(mlx.mlx_array_new_data(&ws, &[_]c_int{ max_rows, topk }, 2, .float32));
    for (33..max_rows + 1) |rows| {
        var sc = dsv41.Scope.init(std.testing.allocator, mlx.gpuStream());
        defer sc.deinit();
        g.rows = rows;
        const ids = try sc.slice(idx, 0, 0, rows);
        const in: Inputs = .{ .x = try sc.slice(all, 0, 0, rows), .act = undefined, .idx = ids, .wts = try sc.slice(wts, 0, 0, rows) };
        for ([_]Part{ .up, .whole }) |part| {
            const want = try (try runNax(&sc, kern, old, g, d, in, ids, part)).joined(&sc);
            const got = try (try runNax(&sc, kern, nax, g, d, in, ids, part)).joined(&sc);
            const e = try compare(&sc, want, got, rows * (topk + 1), if (part == .up) n else k);
            try std.testing.expect(e.control > 0.5);
            try std.testing.expectEqual(1, e.equal);
        }
    }
}

test "moe nax: scales of four bits are the bytes' low nibbles, two a byte, and a byte outside 112 to 127 is refused" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = dsv41.Scope.init(std.testing.allocator, s);
    defer sc.deinit();
    var bytes: [2 * 3 * 8]u8 = undefined;
    for (&bytes, 0..) |*b, i| b.* = @intCast(112 + (7 * i + i / 5) % 16);
    const two = try sc.astype((try nibbles(&sc, try sc.keep(mlx.mlx_array_new_data(&bytes, &[_]c_int{ 2, 3, 8 }, 3, .uint8)))).?, .uint8);
    try dsv41.evalAll(&.{two});
    try std.testing.expectEqualSlices(c_int, &.{ 2, 3, 4 }, mlx.getShape(two));
    for ((mlx.mlx_array_data_uint8(two) orelse return error.NoData)[0 .. bytes.len / 2], 0..) |b, i| {
        try std.testing.expectEqual(bytes[2 * i], 0x70 | (b & 15));
        try std.testing.expectEqual(bytes[2 * i + 1], 0x70 | (b >> 4));
    }
    for ([_]u8{ 111, 128, 0, 255 }) |bad| for ([_]usize{ 0, 17, 47 }) |at| {
        var wrong = bytes;
        wrong[at] = bad;
        try std.testing.expectEqual(null, try nibbles(&sc, try sc.keep(mlx.mlx_array_new_data(&wrong, &[_]c_int{ 2, 3, 8 }, 3, .uint8))));
    };
}

test "moe nax: packed scales are read only with the form on, in a load that has their kernels and the layer's copy" {
    defer round_forms.use(round_forms.all);
    const none: A = .{ .ctx = null };
    const some: mlx.mlx_fast_metal_kernel = .{ .ctx = @ptrFromInt(64) };
    const today: Kernels = .{ .up = some, .down = some };
    const both: Kernels = .{ .up = some, .down = some, .nib_up = some, .nib_down = some };
    const plain: dsv41.Experts = .{ .gate = .{ .w = none }, .up = .{ .w = none }, .down = .{ .w = none } };
    var copied = plain;
    copied.nib = .{ none, none };
    round_forms.set(&.{});
    try std.testing.expect(nibOf(both, &copied, true) == null);
    round_forms.set(&.{.nib});
    try std.testing.expect(nibOf(both, &copied, true) != null);
    try std.testing.expect(nibOf(both, &copied, false) == null);
    try std.testing.expect(nibOf(today, &copied, true) == null and nibOf(both, &plain, true) == null);
    try std.testing.expect(!packable(none));
}

test "moe nax: scales of four bits give the words of the bytes at every width, and bytes read as nibbles do not" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !@import("mlx_serve").mlx_device.naxAvailable()) return error.SkipZigTest;
    const k = 256;
    const n = 128;
    const few = 16;
    var kept = dsv41.Scope.init(std.testing.allocator, mlx.gpuStream());
    defer kept.deinit();
    var kern = try fp4.build(10);
    defer kern.deinit();
    defer round_forms.use(round_forms.all);
    round_forms.use(0);
    const nax = try build();
    defer nax.deinit();
    try std.testing.expect(nax.nib_up == null and nax.nib_down == null);
    round_forms.set(&.{.nib});
    const both = try build();
    defer both.deinit();
    const nib: Kernels = .{ .up = both.nib_up.?, .down = both.nib_down.? };
    const mask = try kept.u(0xBFBFBFBF);
    var g: fp4.Up = .{ .rows = max_rows, .k = k, .n = n, .topk = topk, .experts = few, .w = try bits(&kept, &.{ few, 2 * n, k / 8 }, 1), .s = try scaleBytes(&kept, &.{ few, 2 * n, k / 32 }, 2), .sw = try kept.keep(try maskBits(&kept, &.{ 2 * n, k / 4 }, 3, mask)), .ss = try scaleBytes(&kept, &.{ 2 * n, k / 32 }, 4) };
    const d: fp4.Down = .{ .k = n, .n = k, .hc = 1, .nc = fp4.downCols(n, k, 1).?, .w = try bits(&kept, &.{ few, k, n / 8 }, 6), .s = try scaleBytes(&kept, &.{ few, k, n / 32 }, 7), .sw = try kept.keep(try maskBits(&kept, &.{ k, n / 4 }, 8, mask)), .ss = try scaleBytes(&kept, &.{ k, n / 32 }, 9) };
    var routes: [max_rows][topk]u32 = undefined;
    for (&routes, 0..) |*r, i| for (r, 0..) |*id, j| {
        id.* = @intCast((3 * i + j) % few);
    };
    var ws: [max_rows * topk]f32 = undefined;
    for (&ws, 0..) |*v, i| v.* = 0.05 + 0.01 * @as(f32, @floatFromInt(i % 29));
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 5));
    var x = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ max_rows, k }, 2, .bfloat16, 0, 0.5, key, kept.s));
    const all = try kept.keep(x);
    const idx = try kept.keep(mlx.mlx_array_new_data(&routes, &[_]c_int{ max_rows, topk }, 2, .uint32));
    const wts = try kept.keep(mlx.mlx_array_new_data(&ws, &[_]c_int{ max_rows, topk }, 2, .float32));
    var g4 = g;
    g4.s = try kept.astype((try nibbles(&kept, g.s)).?, .uint8);
    var d4 = d;
    d4.s = try kept.astype((try nibbles(&kept, d.s)).?, .uint8);
    for (33..max_rows + 1) |rows| {
        var sc = dsv41.Scope.init(std.testing.allocator, mlx.gpuStream());
        defer sc.deinit();
        g.rows = rows;
        g4.rows = rows;
        const ids = try sc.slice(idx, 0, 0, rows);
        const in: Inputs = .{ .x = try sc.slice(all, 0, 0, rows), .act = undefined, .idx = ids, .wts = try sc.slice(wts, 0, 0, rows) };
        for ([_]Part{ .up, .whole }) |part| {
            const want = try (try runNax(&sc, kern, nax, g, d, in, ids, part)).joined(&sc);
            const got = try (try runNax(&sc, kern, nib, g4, d4, in, ids, part)).joined(&sc);
            const e = try compare(&sc, want, got, rows * (topk + 1), if (part == .up) n else k);
            try std.testing.expect(e.control > 0.5);
            try std.testing.expectEqual(1, e.equal);
            if (rows % 64 != 33) continue;
            // The planted fault: the new kernels on the bytes take scales from other places.
            const off = try compare(&sc, want, try (try runNax(&sc, kern, nib, g, d, in, ids, part)).joined(&sc), rows * (topk + 1), if (part == .up) n else k);
            try std.testing.expect(off.equal < 1);
        }
    }
}

pub fn maskBits(sc: *dsv41.Scope, shape: []const c_int, seed: u64, mask: A) !A {
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_bitwise_and(&o, try bits(sc, shape, seed), mask, sc.s));
    return o;
}

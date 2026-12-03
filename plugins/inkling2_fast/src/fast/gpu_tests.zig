//! The GPU tests (`zig build gpu-test -Dmlx-lib=<dir>`), on an M5 (NAX): every test name starts `gpu-i8:`, so the
//! MLX-free step's `inkling2_fast` filter never runs one. They are mlx-serve's tests of these kernels at d163e053f
//! (`experts_i8.zig`, `proof_test.zig`), which left mlx-serve with them.

const std = @import("std");
const kit = @import("mlx_serve");
const nax = @import("turbonax").inkling2;
const launch = @import("launch.zig");
const experts = @import("experts.zig");
const relnax = @import("relnax.zig");

const mlx = kit.mlx;
const ops = kit.mlx_ops;
const abi = @import("../vendor/accel_abi.zig");
const Graph = ops.Graph;
const Array = ops.Array;
const testing = std.testing;
const gpa = std.heap.c_allocator;

// Inkling 2 Mini's expert shapes, 16 experts of its 128, 1,024 tokens of 8 picks.
const t_hidden: c_int = 2304;
const t_inter: c_int = 1152;
const t_experts: c_int = 16;
const t_tokens: c_int = 1024;
const t_top: c_int = 8;
const caps_host = [4]f32{ 1.0 / 4.0, 4.0, 1.0 / 25.0, 25.0 };

fn skipUnlessNax() !void {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable() or !kit.mlx_device.naxAvailable()) return error.SkipZigTest;
}

fn hostArray(data: anytype, shape: []const c_int, dt: mlx.mlx_dtype) mlx.mlx_array {
    return mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), dt);
}

/// `x` evaluated as f32 on the host; the values live as long as `g`.
fn hostF32(g: *Graph, x: Array) ![]const f32 {
    const f = try g.astype(x, .float32);
    try ops.eval(f);
    return (mlx.mlx_array_data_float32(f) orelse return error.NoData)[0..mlx.mlx_array_size(f)];
}

fn sameBits(g: *Graph, x: Array, y: Array) !bool {
    const a = try hostF32(g, x);
    const b = try hostF32(g, y);
    return a.len == b.len and std.mem.eql(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b));
}

fn randomCodes(a: std.mem.Allocator, rng: std.Random, len: usize) ![]i8 {
    const v = try a.alloc(i8, len);
    for (v) |*x| x.* = @intCast(rng.intRangeAtMost(i32, -127, 127));
    return v;
}

fn randomScales(a: std.mem.Allocator, rng: std.Random, len: usize, base: f32) ![]f32 {
    const v = try a.alloc(f32, len);
    for (v) |*x| x.* = base * (0.5 + rng.float(f32));
    return v;
}

fn randomRow(g: *Graph, a: std.mem.Allocator, rng: std.Random, shape: []const c_int, scale: f32, dt: ops.Dtype) !Array {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const v = try a.alloc(f32, n);
    for (v) |*x| x.* = scale * (2.0 * rng.float(f32) - 1.0);
    return g.astype(try g.adopt(hostArray(@as([]const f32, v), shape, .float32)), dt);
}

/// Sorted picks over `experts` with a heavy expert (0), an empty one (5) and the rest even: tiles full, partial and
/// absent (`w8a8_grouped.reference.routing`).
fn routing(ids: []u32, n_experts: usize) void {
    const weight = struct {
        fn of(e: usize) usize {
            return if (e == 5) 0 else if (e == 0) 8 else 1;
        }
    };
    var total: usize = 0;
    for (0..n_experts) |e| total += weight.of(e);
    var pos: usize = 0;
    for (0..n_experts) |e| {
        for (0..@min(ids.len * weight.of(e) / total, ids.len - pos)) |_| {
            ids[pos] = @intCast(e);
            pos += 1;
        }
    }
    while (pos < ids.len) : (pos += 1) ids[pos] = @intCast(n_experts - 1);
}

// Bar: at Inkling 2 Mini's shapes over full, partial and empty expert tiles, the cooperative GEMMs (served) write the
// grouped GEMMs' bits: the gate_up's int8 act and its scales, then the down's bf16 rows; a bank with one gate_up code
// changed differs (the planted control).
test "gpu-i8: the cooperative expert GEMMs write the grouped GEMMs' bits" {
    try skipUnlessNax();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var g = Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(0x18eb);
    const rng = prng.random();
    const hid: usize = @intCast(t_hidden);
    const inter: usize = @intCast(t_inter);
    const ne: usize = @intCast(t_experts);
    const nt: usize = @intCast(t_tokens);
    const n: usize = nt * @as(usize, @intCast(t_top));
    const ids = try a.alloc(u32, n);
    routing(ids, ne);
    const map = try a.alloc(u32, n);
    for (map, 0..) |*v, i| v.* = @intCast((i * 73 + 11) % nt);
    const pairs: c_int = @intCast(n);
    const sel = try g.adopt(hostArray(ids, &.{pairs}, .uint32));
    const token = try g.adopt(hostArray(map, &.{pairs}, .uint32));
    var scale_host: [16]f32 = undefined;
    for (&scale_host, 0..) |*v, e| v.* = 0.5 + @as(f32, @floatFromInt(e)) / 32.0;
    const scale = try g.adopt(hostArray(@as([]const f32, &scale_host), &.{t_experts}, .float32));
    const gq = try randomCodes(a, rng, ne * 2 * inter * hid);
    var p: experts.Pair = .{
        .gate_up = .{ .q = try g.adopt(hostArray(gq, &.{ t_experts, 2 * t_inter, t_hidden }, .int8)), .s = try g.adopt(hostArray(try randomScales(a, rng, ne * 2 * inter * hid / 128, 1e-2), &.{ t_experts, 2 * t_inter, @divExact(t_hidden, 128) }, .float32)) },
        .down = .{ .q = try g.adopt(hostArray(try randomCodes(a, rng, ne * hid * inter), &.{ t_experts, t_hidden, t_inter }, .int8)), .s = try g.adopt(hostArray(try randomScales(a, rng, ne * hid * inter / 64, 1e-2), &.{ t_experts, t_hidden, @divExact(t_inter, 64) }, .float32)) },
    };
    const caps = try g.adopt(hostArray(@as([]const f32, &caps_host), &.{4}, .float32));
    const xq = try g.adopt(hostArray(try randomCodes(a, rng, nt * hid), &.{ t_tokens, t_hidden }, .int8));
    const xs = try g.adopt(hostArray(try randomScales(a, rng, nt * hid / 128, 1e-3), &.{ t_tokens, @divExact(t_hidden, 128) }, .float32));
    const grouped = try experts.runOn(&g, &p, xq, xs, token, sel, caps, scale, .bfloat16, .grouped);
    const coop = try experts.runOn(&g, &p, xq, xs, token, sel, caps, scale, .bfloat16, .coop);
    const same = [3]bool{ try sameBits(&g, grouped[0], coop[0]), try sameBits(&g, grouped[1], coop[1]), try sameBits(&g, grouped[2], coop[2]) };
    const gp = try a.dupe(i8, gq);
    gp[2 * inter * hid + 7 * hid + 3] = if (gp[2 * inter * hid + 7 * hid + 3] == 0) 1 else 0;
    p.gate_up.q = try g.adopt(hostArray(gp, &.{ t_experts, 2 * t_inter, t_hidden }, .int8));
    const planted = try experts.runOn(&g, &p, xq, xs, token, sel, caps, scale, .bfloat16, .grouped);
    const caught = !try sameBits(&g, planted[2], coop[2]);
    std.debug.print("[inkling2_fast] cooperative vs grouped GEMMs: act codes {}, act scales {}, down rows {} bit for bit; planted bank caught {}\n", .{ same[0], same[1], same[2], caught });
    try testing.expect(same[0] and same[1] and same[2]);
    try testing.expect(caught);
}

/// `rint`'s rounding (ties to even), as the kernels round.
fn roundEven(x: f32) f32 {
    const r = @round(x);
    return if (@abs(x - @trunc(x)) == 0.5) 2.0 * @round(x / 2.0) else r;
}

// Bar: the standalone 128-group quantizer (`i8_rows_entry.metal` + `i8_rows.metal`) writes the rule the mid and norm
// twins wrote, on stored bf16 rows: code = clamp(rint(x * (127 / amax)), -127, 127) and scale amax / 127 (0 for a zero
// group), exactly; at 70 rows and Inkling 2 Mini's width, a zero group included. Control: the rule with 1 / s for 127 /
// amax (mlx-serve's rq_rows rule) differs somewhere.
test "gpu-i8: the standalone 128-group quantizer writes the twins' rule on stored rows" {
    try skipUnlessNax();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var g = Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(0x18ef);
    const rng = prng.random();
    const rows: c_int = 70;
    var x = try randomRow(&g, a, rng, &.{ 1, rows, t_hidden }, 3.0, .bfloat16);
    // Row 1's first group is zero.
    const host_in = try a.dupe(f32, try hostF32(&g, x));
    const row1: usize = @intCast(t_hidden);
    @memset(host_in[row1..][0..128], 0);
    x = try g.astype(try g.adopt(hostArray(@as([]const f32, host_in), &.{ 1, rows, t_hidden }, .float32)), .bfloat16);
    const xv = try hostF32(&g, x);
    const q = try experts.quantRows(&g, x);
    const codes = try hostF32(&g, q[0]);
    const scales = try hostF32(&g, q[1]);
    var bad: usize = 0;
    var other_rule: usize = 0;
    for (0..xv.len / 128) |gi| {
        const part = xv[gi * 128 ..][0..128];
        var am: f32 = 0;
        for (part) |v| am = @max(am, @abs(v));
        const inv: f32 = if (am > 0) 127.0 / am else 0;
        const s = am / 127.0;
        if (scales[gi] != s) bad += 1;
        for (part, 0..) |v, i| {
            if (codes[gi * 128 + i] != std.math.clamp(roundEven(v * inv), -127.0, 127.0)) bad += 1;
            const alt: f32 = if (s > 0) std.math.clamp(roundEven(v * (1.0 / s)), -127.0, 127.0) else 0;
            if (codes[gi * 128 + i] != alt) other_rule += 1;
        }
    }
    std.debug.print("[inkling2_fast] 128-group quantizer: {d} codes or scales off the rule; {d} off the 1 / s rule (control)\n", .{ bad, other_rule });
    try testing.expectEqual(@as(usize, 0), bad);
    try testing.expect(other_rule > 0);
}

var relmask_kernel: launch.Kernel = .{ .name = "msv_inkling2_relmask", .ins = &.{ "rel", "sinks", "sizes" }, .outs = &.{"M"}, .source = nax.relmask };

/// mlx-serve's mask over a few rows' relative bias (`kernels.relMask`): `[1, H, S, keys + 1]` in the bias's dtype.
fn relMask(g: *Graph, bias: Array, sinks: Array, keys: c_int, window: c_int) !Array {
    const sh = ops.shape(bias);
    const dt = ops.dtype(bias);
    const mask = try launch.launchGrid(g, &relmask_kernel, &.{ bias, sinks, try g.fromSlice(i32, &.{ sh[1], keys }, &.{2}) }, 1, .{.{ .shape = &.{ 1, sh[2], sh[1], keys + 1 }, .dtype = dt }}, .{ @divTrunc(keys + 1 + 31, 32) * 32, sh[1], sh[2] }, .{ 32, 1, 1 }, &.{
        .{ "T", .{ .dtype = dt } }, .{ "HQ", .{ .int = sh[2] } }, .{ "R", .{ .int = sh[3] } }, .{ "WINDOW", .{ .int = window } }, .{ "SINK", .{ .int = 1 } },
    });
    return mask[0];
}

fn maxAbsDiff(g: *Graph, x: Array, y: Array) !f32 {
    const d = try g.call(mlx.mlx_max, .{ try g.abs(try g.sub(try g.astype(x, .float32), try g.astype(y, .float32))), false });
    try ops.eval(d);
    var v: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&v, d));
    return v;
}

// Bar: the tensor-unit read (`attn_read`) against mlx-serve's mask kernel and MLX's attention over the projected bias on
// the same rows, at head dim 128 and 8 heads over 2 KV heads, global and banded, from the start and behind earlier
// keys, row counts on and off its 64-row tiles: within 5e-2 of unit-RMS bf16 values (mlx-serve's bar).
test "gpu-i8: the tensor-unit read is the masked chain's" {
    try skipUnlessNax();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(13000);
    const rng = prng.random();
    const R = 16;
    const scale = 1.0 / @sqrt(128.0);
    for ([_]c_int{ 0, 48 }) |window| for ([_]c_int{ 70, 128 }) |rows| for ([_]c_int{ 0, 40 }) |offset| {
        var g = Graph.init(gpa, mlx.gpuStream());
        defer g.deinit();
        const total = offset + rows;
        const keys = if (window == 0) total else @min(total, window + rows - 1);
        const q = try g.transpose(try randomRow(&g, a, rng, &.{ 1, rows, 8, 128 }, 0.6, .bfloat16), &.{ 0, 2, 1, 3 });
        const st = try randomRow(&g, a, rng, &.{ 1, rows, 8, 16 }, 0.5, .bfloat16);
        const proj = try randomRow(&g, a, rng, &.{ 16, R }, 0.25, .bfloat16);
        const bias = try g.matmul(st, proj);
        const relp = try g.contiguous(try g.concat(&.{ try g.zeros(&.{ 16, nax.relp_before }, .bfloat16), proj, try g.zeros(&.{ 16, nax.relp_after }, .bfloat16) }, 1));
        const sinks = try randomRow(&g, a, rng, &.{ 1, rows, 8 }, 1.0, .float32);
        const k = try randomRow(&g, a, rng, &.{ 1, 2, keys, 128 }, 0.6, .bfloat16);
        const v = try randomRow(&g, a, rng, &.{ 1, 2, keys, 128 }, 1.0, .bfloat16);
        const zero = try g.zeros(&.{ 1, 2, 1, 128 }, .bfloat16);
        const read = try g.sdpa(q, try g.concat(&.{ k, zero }, 2), try g.concat(&.{ v, zero }, 2), scale, .{ .array = try relMask(&g, bias, sinks, keys, window) });
        const want = try g.contiguous(try g.transpose(read, &.{ 0, 2, 1, 3 }));
        const site: abi.AttnRead = .{ .q = launch.abiArr(q), .k = launch.abiArr(k), .v = launch.abiArr(v), .states = launch.abiArr(st), .relp = launch.abiArr(relp), .sinks = launch.abiArr(sinks), .heads = 8, .kv_heads = 2, .window = window, .rows = rows, .keys = keys, .r = R, .pad_before = nax.relp_before, .scale = scale };
        try testing.expect(relnax.takes(&site));
        const got = try relnax.read(&g, &site);
        const d = try maxAbsDiff(&g, try g.contiguous(got), want);
        if (!(d <= 5e-2)) std.debug.print("[inkling2_fast] tensor-unit read, window {d}, rows {d}, offset {d}: max diff {d:.6}\n", .{ window, rows, offset, d });
        try testing.expect(d <= 5e-2);
    };
}

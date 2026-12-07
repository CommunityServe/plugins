//! The GPU tests (`zig build gpu-test -Dmlx-lib=<dir>`), on an M5 (NAX): every test name starts `gpu-i8:` or
//! `gpu-ink2:`, so the MLX-free step's `inkling2_fast` filter never runs one. They are mlx-serve's tests of these
//! kernels at d163e053f (`experts_i8.zig`, `pf_int8.zig`, `w8a8_grouped.zig`, `proof_test.zig`) and #1396's at
//! f793c23fd (`proof_test.zig`), which left mlx-serve with them: the bit-for-bit forms, the lossy paths' error budgets
//! against float64, and the copied runner's one-row long-cache read.

const std = @import("std");
const kit = @import("mlx_serve");
const nax = @import("turbonax").inkling2;
const launch = @import("launch.zig");
const experts = @import("experts.zig");
const relnax = @import("relnax.zig");
const options = @import("options.zig");
const trunk = @import("trunk.zig");
const ink2_kernels = @import("../ink2/kernels.zig");
const ink2_layers = @import("../ink2/layers.zig");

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

fn softSwiglu(gate: f64, up: f64) f64 {
    const capped = (std.math.tanh(gate * caps_host[0]) * caps_host[1]) * (std.math.tanh(up * caps_host[2]) * caps_host[3]);
    return capped / (1.0 + @exp(-gate));
}

/// The f64 GEMM of int8 operands over groups of `group`: row `xq` (`k` codes, `k / group` scales `xs`) against expert
/// rows `wq` `[n, k]` with scales `ws` `[n, k / group]`, into `out` `[n]`; `mag` gets each output's sum of |terms|.
fn refRow(xq: []const f32, xs: []const f32, wq: []const f32, ws: []const f32, k: usize, n: usize, group: usize, out: []f64, mag: []f64) void {
    const kg = k / group;
    for (0..n) |col| {
        var y: f64 = 0;
        var m: f64 = 0;
        for (0..kg) |j| {
            var c: i64 = 0;
            for (j * group..(j + 1) * group) |kk| c += @as(i64, @intFromFloat(xq[kk])) * @as(i64, @intFromFloat(wq[col * k + kk]));
            const t = @as(f64, xs[j]) * @as(f64, ws[col * kg + j]) * @as(f64, @floatFromInt(c));
            y += t;
            m += @abs(t);
        }
        out[col] = y;
        mag[col] = m;
    }
}

/// Pairs a host reference checks: the first and last of each expert's run, and every 127th.
fn samples(a: std.mem.Allocator, ids: []const u32) ![]usize {
    var out: std.ArrayList(usize) = .empty;
    for (ids, 0..) |e, i| {
        const first = i == 0 or ids[i - 1] != e;
        const last = i + 1 == ids.len or ids[i + 1] != e;
        if (first or last or i % 127 == 0) try out.append(a, i);
    }
    return out.toOwnedSlice(a);
}

fn intsAsF32(a: std.mem.Allocator, v: []const i8) ![]f32 {
    const f = try a.alloc(f32, v.len);
    for (v, f) |x, *y| y.* = @floatFromInt(x);
    return f;
}

// Bar: the served (cooperative) gate_up's int8 SwiGLU and down's bf16 rows are the f64 sums of their own int8 operands
// at Inkling 2 Mini's shapes: codes within half a step (and a 1e-4 slack) of the f64 act, scales within 1e-4, down
// outputs within a bf16 rounding plus 2^-16 of their terms' magnitude; full, partial and empty expert tiles.
test "gpu-i8: the int8 gate_up and down kernels serve the f64 sums of their int8 operands" {
    try skipUnlessNax();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var g = Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(0x18e7);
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

    const xq = try randomCodes(a, rng, nt * hid);
    const xs = try randomScales(a, rng, nt * hid / 128, 1e-3);
    const gq = try randomCodes(a, rng, ne * 2 * inter * hid);
    const gs = try randomScales(a, rng, ne * 2 * inter * hid / 128, 1e-2);
    const dq = try randomCodes(a, rng, ne * hid * inter);
    const ds = try randomScales(a, rng, ne * hid * inter / 64, 1e-2);
    var scale_host: [16]f32 = undefined;
    for (&scale_host, 0..) |*v, e| v.* = 0.5 + @as(f32, @floatFromInt(e)) / 32.0;
    const p: experts.Pair = .{
        .gate_up = .{ .q = try g.adopt(hostArray(gq, &.{ t_experts, 2 * t_inter, t_hidden }, .int8)), .s = try g.adopt(hostArray(gs, &.{ t_experts, 2 * t_inter, @divExact(t_hidden, 128) }, .float32)) },
        .down = .{ .q = try g.adopt(hostArray(dq, &.{ t_experts, t_hidden, t_inter }, .int8)), .s = try g.adopt(hostArray(ds, &.{ t_experts, t_hidden, @divExact(t_inter, 64) }, .float32)) },
    };
    const caps = try g.adopt(hostArray(@as([]const f32, &caps_host), &.{4}, .float32));
    const scale = try g.adopt(hostArray(@as([]const f32, &scale_host), &.{t_experts}, .float32));
    const xq_arr = try g.adopt(hostArray(xq, &.{ t_tokens, t_hidden }, .int8));
    const xs_arr = try g.adopt(hostArray(xs, &.{ t_tokens, @divExact(t_hidden, 128) }, .float32));
    const out = try experts.runOn(&g, &p, xq_arr, xs_arr, token, sel, caps, scale, .bfloat16, .coop);
    const yq = try hostF32(&g, out[0]);
    const ys = try hostF32(&g, out[1]);
    const yd = try hostF32(&g, out[2]);

    const xqf = try intsAsF32(a, xq);
    const gqf = try intsAsF32(a, gq);
    const dqf = try intsAsF32(a, dq);
    const prod = try a.alloc(f64, 2 * inter);
    const pmag = try a.alloc(f64, 2 * inter);
    const dref = try a.alloc(f64, hid);
    const dmag = try a.alloc(f64, hid);
    const want = try a.alloc(f64, inter);
    var bad_codes: usize = 0;
    var bad_scales: usize = 0;
    var bad_down: usize = 0;
    var worst_down: f64 = 0;
    const picked = try samples(a, ids);
    for (picked) |r| {
        const e: usize = ids[r];
        const t: usize = map[r];
        refRow(xqf[t * hid ..][0..hid], xs[t * hid / 128 ..][0 .. hid / 128], gqf[e * 2 * inter * hid ..][0 .. 2 * inter * hid], gs[e * 2 * inter * hid / 128 ..][0 .. 2 * inter * hid / 128], hid, 2 * inter, 128, prod, pmag);
        for (0..inter) |i| want[i] = softSwiglu(prod[2 * i] * scale_host[e], prod[2 * i + 1] * scale_host[e]);
        for (0..inter / 64) |j| {
            var am: f64 = 0;
            for (want[j * 64 ..][0..64]) |v| am = @max(am, @abs(v));
            const got_s: f64 = ys[r * (inter / 64) + j];
            if (@abs(got_s - am / 127.0) > 1e-4 * am / 127.0 + 1e-30) bad_scales += 1;
            for (0..64) |i| {
                const c = j * 64 + i;
                if (@abs(@as(f64, yq[r * inter + c]) * got_s - want[c]) > 0.5 * got_s + 1e-4 * am) bad_codes += 1;
            }
        }
        refRow(yq[r * inter ..][0..inter], ys[r * (inter / 64) ..][0 .. inter / 64], dqf[e * hid * inter ..][0 .. hid * inter], ds[e * hid * inter / 64 ..][0 .. hid * inter / 64], inter, hid, 64, dref, dmag);
        for (0..hid) |col| {
            const err = @abs(@as(f64, yd[r * hid + col]) - dref[col]);
            const bound = 0x1p-8 * @abs(dref[col]) + 0x1p-16 * dmag[col] + 1e-30;
            worst_down = @max(worst_down, err / bound);
            if (err > bound) bad_down += 1;
        }
    }
    std.debug.print("[inkling2_fast] int8 experts, {d} pairs checked: {d} codes and {d} scales off the f64 act, {d} down outputs past their bound (worst {d:.3} of it)\n", .{ picked.len, bad_codes, bad_scales, bad_down, worst_down });
    try testing.expectEqual(@as(usize, 0), bad_codes);
    try testing.expectEqual(@as(usize, 0), bad_scales);
    try testing.expectEqual(@as(usize, 0), bad_down);
}

/// A random NVFP4 bank `[E, n, k]` (MLX's quantize of normal bf16 values at `sd`): { words, scales }.
fn nvfp4Bank(g: *Graph, shape: [3]c_int, sd: f32, seed: u64) ![2]Array {
    const key = try g.call(mlx.mlx_random_key, .{seed});
    const wf = try g.call(mlx.mlx_random_normal, .{ &shape, 3, .bfloat16, 0, sd, key });
    var q = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q);
    try mlx.check(mlx.mlx_quantize(&q, wf, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{}, g.s));
    var w = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&w, q, 0));
    var sc = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&sc, q, 1));
    return .{ try g.adopt(w), try g.adopt(sc) };
}

/// `b` as the bank inkling2 lends.
fn nvfp4Weight(b: [2]Array) abi.Weight {
    return .{ .w = launch.abiArr(b[0]), .scales = launch.abiArr(b[1]), .mode = .nvfp4, .bits = 4, .group_size = 16 };
}

/// MLX's f32 dequantize of an NVFP4 bank, on the host.
fn nvfp4Values(g: *Graph, b: [2]Array) ![]const f32 {
    return hostF32(g, try g.call(mlx.mlx_dequantize, .{ b[0], b[1], Array{}, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", Array{}, mlx.mlx_optional_dtype{ .value = .float32, .has_value = true } }));
}

/// l2 distance of `got` from `want` over `want`'s l2, and the largest |difference| over `want`'s largest |value|.
fn relative(got: []const f64, want: []const f64) [2]f64 {
    var d2: f64 = 0;
    var w2: f64 = 0;
    var dm: f64 = 0;
    var wm: f64 = 0;
    for (got, want) |x, y| {
        d2 += (x - y) * (x - y);
        w2 += y * y;
        dm = @max(dm, @abs(x - y));
        wm = @max(wm, @abs(y));
    }
    return .{ @sqrt(d2 / w2), dm / wm };
}

// Bar: the whole served int8 chain (the 128-group quantizer over a bf16 MLP input with outlier channels, the load's
// int8 copies of NVFP4 banks, the cooperative GEMMs) stays within 3% (relative l2) of the f64 expert outputs over the
// NVFP4 values; the exact bf16 path's distance prints beside it (the int8 arm is the inexact one).
test "gpu-i8: the int8 chain of NVFP4 banks stays within its error budget of the f64 product" {
    try skipUnlessNax();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const st = mlx.gpuStream();
    var g = Graph.init(gpa, st);
    defer g.deinit();
    const gnax = @import("../vendor/gather_qmm_nax.zig");
    const hid: usize = @intCast(t_hidden);
    const inter: usize = @intCast(t_inter);
    const nt: usize = @intCast(t_tokens);
    const n: usize = nt * @as(usize, @intCast(t_top));
    const ids = try a.alloc(u32, n);
    routing(ids, @intCast(t_experts));
    const map = try a.alloc(u32, n);
    for (map, 0..) |*v, i| v.* = @intCast((i * 73 + 11) % nt);
    const pairs: c_int = @intCast(n);
    const sel = try g.adopt(hostArray(ids, &.{pairs}, .uint32));
    const token = try g.adopt(hostArray(map, &.{pairs}, .uint32));
    const gu = try nvfp4Bank(&g, .{ t_experts, 2 * t_inter, t_hidden }, 0.02, 0x51);
    const dw = try nvfp4Bank(&g, .{ t_experts, t_hidden, t_inter }, 0.03, 0x52);
    const gu8 = try experts.convert(st, nvfp4Weight(gu), t_hidden, nax.gu_group);
    const dw8 = try experts.convert(st, nvfp4Weight(dw), t_inter, nax.dn_group);
    const p: experts.Pair = .{
        .gate_up = .{ .q = try g.adopt(gu8.q), .s = try g.adopt(gu8.s) },
        .down = .{ .q = try g.adopt(dw8.q), .s = try g.adopt(dw8.s) },
    };
    const caps = try g.adopt(hostArray(@as([]const f32, &caps_host), &.{4}, .float32));

    // The MLP input: normal bf16 rows, two outlier channels at 12 sigma.
    const key = try g.call(mlx.mlx_random_key, .{0x53});
    const xn = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ t_tokens, t_hidden }, 2, .bfloat16, 0, 1, key });
    const xh = try a.dupe(f32, try hostF32(&g, xn));
    for (0..nt) |t| for ([_]usize{ 7, 1500 }) |c| {
        xh[t * hid + c] *= 12.0;
    };
    const x_bf = try g.astype(try g.adopt(hostArray(@as([]const f32, xh), &.{ t_tokens, t_hidden }, .float32)), .bfloat16);
    const xb = try hostF32(&g, x_bf);
    const q = try experts.quantRows(&g, x_bf);
    const y8 = try hostF32(&g, (try experts.runOn(&g, &p, q[0], q[1], token, sel, caps, Array{}, .bfloat16, .coop))[2]);

    // The exact bf16 path over the same banks: the interleaved gate_up epilogue, then the sorted gather.
    const aux = try g.contiguous(try g.concat(&.{ caps, try g.ones(&.{t_experts}, .float32) }, 0));
    const x3 = try g.reshape(x_bf, &.{ t_tokens, 1, t_hidden });
    const act16 = (try gnax.sortedGateUpInterleaved(x3, token, gu[0], gu[1], Array{}, sel, aux, 4, 16, true, true, st)) orelse return error.KernelDeclinedTestShape;
    const y16_arr = (try gnax.sortedGatherPrompt(try g.adopt(act16), dw[0], dw[1], Array{}, sel, 4, 16, true, true, st)) orelse return error.KernelDeclinedTestShape;
    const y16 = try hostF32(&g, try g.adopt(y16_arr));

    // The f64 truth over the NVFP4 values (exact in f32) and the bf16 input.
    const wg = try nvfp4Values(&g, gu);
    const wd = try nvfp4Values(&g, dw);
    const picked = try samples(a, ids);
    const ref = try a.alloc(f64, picked.len * hid);
    const got8 = try a.alloc(f64, picked.len * hid);
    const got16 = try a.alloc(f64, picked.len * hid);
    const act = try a.alloc(f64, inter);
    for (picked, 0..) |r, pi| {
        const e: usize = ids[r];
        const x = xb[@as(usize, map[r]) * hid ..][0..hid];
        for (0..inter) |i| {
            var gate: f64 = 0;
            var up: f64 = 0;
            const rg = wg[(e * 2 * inter + 2 * i) * hid ..][0..hid];
            const ru = wg[(e * 2 * inter + 2 * i + 1) * hid ..][0..hid];
            for (x, rg, ru) |xv, gv, uv| {
                gate += @as(f64, xv) * gv;
                up += @as(f64, xv) * uv;
            }
            act[i] = softSwiglu(gate, up);
        }
        for (0..hid) |col| {
            var y: f64 = 0;
            for (act, wd[(e * hid + col) * inter ..][0..inter]) |av, wv| y += av * wv;
            ref[pi * hid + col] = y;
            got8[pi * hid + col] = y8[r * hid + col];
            got16[pi * hid + col] = y16[r * hid + col];
        }
    }
    const d8 = relative(got8, ref);
    const d16 = relative(got16, ref);
    std.debug.print("[inkling2_fast] expert outputs vs f64 over the NVFP4 values, {d} pairs: int8 l2 {d:.4} max {d:.4}; exact bf16 l2 {d:.4} max {d:.4}\n", .{ picked.len, d8[0], d8[1], d16[0], d16[1] });
    try testing.expect(d8[0] <= 0.03);
}

// Bar: a bank's copy holds the bytes the bill gives it (`options.bankBytes`), and each code times its group's scale is
// MLX's dequantized value within half a step.
test "gpu-i8: a bank's int8 copy holds its billed bytes and MLX's dequantized values within half a step" {
    try skipUnlessNax();
    const st = mlx.gpuStream();
    var g = Graph.init(gpa, st);
    defer g.deinit();
    const b = try nvfp4Bank(&g, .{ 20, 256, 512 }, 0.02, 0x5a);
    const copy = try experts.convert(st, nvfp4Weight(b), 512, 128);
    const q = try g.adopt(copy.q);
    const s = try g.adopt(copy.s);
    try testing.expectEqual(options.bankBytes(20, 256, 512, 128), mlx.mlx_array_size(q) + 4 * mlx.mlx_array_size(s));
    const deq = try nvfp4Values(&g, b);
    const qh = try hostF32(&g, q);
    const sh = try hostF32(&g, s);
    var bad: usize = 0;
    for (deq, qh, 0..) |v, c, i| {
        // Half a step, plus the f32 rounding of the scale and its reciprocal at |c| <= 127: NVFP4 values sit on ties.
        const step = sh[i / 128];
        if (@abs(@as(f64, c) * step - v) > step * (0.5 + 128.0 * 0x1p-22) + 1e-30) bad += 1;
    }
    try testing.expectEqual(@as(usize, 0), bad);
}

/// The f64 product of `x` `[m, k]` and `w` `[n, k]` at every `stride`th output column, over its rms: the int8 path's
/// relative error there.
fn relError(got: []const f32, x: []const f32, w: []const f32, m: usize, k: usize, n: usize, stride: usize) f64 {
    var d2: f64 = 0;
    var w2: f64 = 0;
    for (0..m) |r| {
        var col: usize = 0;
        while (col < n) : (col += stride) {
            var y: f64 = 0;
            for (x[r * k ..][0..k], w[col * k ..][0..k]) |xa, wb| y += @as(f64, xa) * wb;
            const e = @as(f64, got[r * n + col]) - y;
            d2 += e * e;
            w2 += y * y;
        }
    }
    return @sqrt(d2 / w2);
}

// Bar: a joined q | gate | r | sink projection (6,552 rows, padded to 6,592) on the int8 path, from a dense bf16 weight
// and from its 8-bit affine pack, is within w8a8's own bound (relative rms 0.02) of the f64 product of a bf16 input
// with outlier channels, at 300 rows; the planted control (the input's rows a row late) is past it; a call at
// `packed_rows` rows keeps the exact path.
test "gpu-i8: a trunk projection on the int8 path stays within w8a8's bound of the f64 product" {
    try skipUnlessNax();
    const st = mlx.gpuStream();
    var g = Graph.init(gpa, st);
    defer g.deinit();
    const m: c_int = 300;
    const k: c_int = 2304;
    const n: c_int = 6552;
    const kx = try g.call(mlx.mlx_random_key, .{0x7a});
    const xr = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 1, m, k }, 3, .float32, 0, 1, kx });
    var gain: [2304]f32 = undefined;
    for (&gain, 0..) |*v, i| v.* = if (i % 197 == 3) 20.0 else 1.0;
    const x = try g.astype(try g.mul(xr, try g.fromSlice(f32, &gain, &.{k})), .bfloat16);
    const kw = try g.call(mlx.mlx_random_key, .{0x7b});
    const w = try g.astype(try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ n, k }, 2, .float32, 0, 0.02, kw }), .bfloat16);
    var qv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qv);
    try mlx.check(mlx.mlx_quantize(&qv, w, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{}, st));
    var parts: [3]Array = undefined;
    for (&parts, 0..) |*pt, i| {
        var arr = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&arr, qv, i));
        pt.* = try g.adopt(arr);
    }
    const dense: abi.Weight = .{ .w = launch.abiArr(w) };
    const affine: abi.Weight = .{ .w = launch.abiArr(parts[0]), .scales = launch.abiArr(parts[1]), .biases = launch.abiArr(parts[2]), .mode = .affine, .bits = 8, .group_size = 64 };
    const want: abi.Shape = .{ .n = @intCast(n), .k = @intCast(k) };
    const xh = try hostF32(&g, x);
    const wd = try hostF32(&g, w);
    const wa = try hostF32(&g, try g.call(mlx.mlx_dequantize, .{ parts[0], parts[1], parts[2], mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", Array{}, mlx.mlx_optional_dtype{ .value = .float32, .has_value = true } }));
    const late = try g.concat(&.{ try g.sliceAxis(x, 1, 1, m), try g.sliceAxis(x, 1, 0, 1) }, 1);
    var errs: [3]f64 = undefined;
    for ([_]abi.Weight{ dense, affine, dense }, [_][]const f32{ wd, wa, wd }, [_]Array{ x, x, late }, &errs) |l, wh, xin, *e| {
        var t = (try trunk.weightOf(st, l, want)) orelse return error.TestUnexpectedResult;
        defer t.w.deinit();
        try testing.expectEqual(@as(c_int, 6592), t.w.n);
        var slots: [trunk.Copies.slots]?trunk.Trunk8 = @splat(null);
        slots[0] = t;
        const c: trunk.Copies = .{ .layers = &slots };
        var p: abi.Project = .{ .layer = 0, .n = 1, .x = launch.abiArr(xin) };
        const y = ((try trunk.project(&g, &c, &p)) orelse return error.TestUnexpectedResult)[0];
        try testing.expectEqual(n, ops.shape(y)[2]);
        e.* = relError(try hostF32(&g, try g.contiguous(y)), xh, wh, @intCast(m), @intCast(k), @intCast(n), 7);
        if (e == &errs[0]) {
            // A call at `packed_rows` rows keeps the exact path.
            var few: abi.Project = .{ .layer = 0, .n = 1, .x = launch.abiArr(try g.sliceAxis(x, 1, 0, @intCast(trunk.packed_rows))) };
            try testing.expect((try trunk.project(&g, &c, &few)) == null);
        }
    }
    std.debug.print("[inkling2_fast] trunk projection vs f64: dense {d:.4}, 8-bit affine {d:.4}, planted {d:.4} (bound 0.02)\n", .{ errs[0], errs[1], errs[2] });
    try testing.expect(errs[0] < 0.02 and errs[1] < 0.02);
    try testing.expect(errs[2] > 0.02);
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

// Bar: a long cache's one-row read through `relread` + `relcomb` matches MLX's attention under the same bias and sinks
// (bf16 and f16, 24 query heads over 8 KV heads of 128, the keys a view of a longer buffer, run on the kernels directly
// at lengths under `relread_min_keys`) within 1e-2, and `relRead` takes a cache from `relread_min_keys` keys and
// declines a sliding visit and a shorter cache.
test "gpu-ink2: the one-row split read matches MLX's attention over a long cache" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(17000);
    const rng = prng.random();
    const r: c_int = 16;
    const heads: c_int = 24;
    const kv_heads: c_int = 8;
    const hd: c_int = 128;
    const scale: f32 = 1.0 / @sqrt(@as(f32, 128));
    const sdpa = kit.bases.blocks.decoder_attention.sdpaSinks;
    for ([_]ops.Dtype{ .bfloat16, .float16 }) |dt| for ([_]c_int{ 4099, 20011 }) |keys| {
        var g = Graph.init(gpa, mlx.gpuStream());
        defer g.deinit();
        var L: ink2_layers.Layer = undefined;
        L.global = true;
        L.rel_proj = try g.zeros(&.{ 16, r }, .float32);
        const consts: ink2_layers.Consts = .{ .ones_gate = try g.ones(&.{heads * hd}, .float32), .attn_scale = try g.scalar(scale, .float32) };
        const q = try randomRow(&g, a, rng, &.{ 1, heads, 1, hd }, 1.0, dt);
        const k = try g.sliceAxis(try randomRow(&g, a, rng, &.{ 1, kv_heads, keys + 64, hd }, 1.0, dt), 2, 0, keys);
        const v = try g.sliceAxis(try randomRow(&g, a, rng, &.{ 1, kv_heads, keys + 64, hd }, 1.0, dt), 2, 0, keys);
        // prep's bias row: zero before the last R keys.
        const near = try randomRow(&g, a, rng, &.{ 1, heads, 1, r }, 1.0, dt);
        const bias = try g.concat(&.{ try g.zeros(&.{ 1, heads, 1, keys - r }, dt), near }, 3);
        const sinks = try randomRow(&g, a, rng, &.{heads}, 1.0, dt);
        // relRead's own launches, under its threshold.
        const parts = try ink2_kernels.relReadParts(&g, q, k, v, bias, sinks, r, consts.attn_scale);
        const got = try ink2_kernels.splitJoin(&g, parts, consts.ones_gate, 1, dt);
        const want = try sdpa(&g, q, k, v, scale, "array", bias, sinks, false);
        const d = try maxAbsDiff(&g, try g.reshape(got, &.{heads * hd}), try g.reshape(want, &.{heads * hd}));
        if (!(d <= 1e-2)) std.debug.print("[inkling2_fast] one-row split read ({s}, {d} keys): max diff {d:.6}\n", .{ @tagName(dt), keys, d });
        try testing.expect(d <= 1e-2);
        var sliding = L;
        sliding.global = false;
        try testing.expect((try ink2_kernels.relRead(&g, &sliding, &consts, q, k, v, bias, sinks, scale)) == null);
        // The threshold's two sides, unevaluated: a lazy cache costs no memory.
        for ([_]c_int{ ink2_kernels.relread_min_keys - 1, ink2_kernels.relread_min_keys }) |n| {
            const lk = try g.zeros(&.{ 1, kv_heads, n, hd }, dt);
            const lb = try g.zeros(&.{ 1, heads, 1, n }, dt);
            const served = try ink2_kernels.relRead(&g, &L, &consts, q, lk, lk, lb, sinks, scale);
            try testing.expectEqual(n >= ink2_kernels.relread_min_keys, served != null);
        }
    };
}

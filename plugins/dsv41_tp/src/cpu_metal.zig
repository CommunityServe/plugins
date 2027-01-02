//! For tests without a GPU: MLX's calls for a Metal kernel, answered on the CPU in f64 at once. The kernels are those a prompt and a step launch
//! with f32 activations, so a pair runs its whole passes on Linux and every row is as exact in a launch of 1 row as of 100. Results leave rounded
//! once, to the output's type. A kernel it does not know gives zeros and is counted (`strangers`); a load's probes launch such kernels.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const A = mlx.mlx_array;
const gpa = std.heap.c_allocator;

pub var strangers: usize = 0;
pub var launches: usize = 0;
/// Launches of `combineProduct`.
pub var combined: usize = 0;
pub var last_stranger: []const u8 = "";

/// Activations leave as bf16, each off by a share up to `size` before it is rounded, as another launch class's sums leave them. The same numbers get
/// the same errors, so both ranks do.
pub const Jitter = struct {
    seed: u64,
    size: f64,

    fn of(j: Jitter, v: f64) f64 {
        var x = (j.seed *% 0x9e3779b97f4a7c15) ^ @as(u64, @bitCast(v));
        for ([_]u64{ 0xbf58476d1ce4e5b9, 0x94d049bb133111eb }) |by| x = (x ^ (x >> 29)) *% by;
        return v * (1 + j.size * (@as(f64, @floatFromInt((x ^ (x >> 32)) >> 11)) / (1 << 52) - 1));
    }
};
pub var jitter: ?Jitter = null;

/// The launches answered, by what went in: `Pair.settle` runs a program again and again.
var memo: std.AutoHashMapUnmanaged(u64, []const A) = .empty;

/// Between two programs: the memory goes.
pub fn forget() void {
    var it = memo.valueIterator();
    while (it.next()) |xs| {
        for (xs.*) |x| _ = mlx.mlx_array_free(x);
        gpa.free(xs.*);
    }
    memo.clearAndFree(gpa);
}

fn keyOf(name: []const u8, in: []const A, c: *const Config) !u64 {
    var h: std.hash.Wyhash = .init(if (jitter) |j| j.seed ^ @as(u64, @bitCast(j.size)) else 0);
    h.update(name);
    h.update(std.mem.sliceAsBytes(c.values[0..c.args]));
    for (c.outs[0..c.n]) |*o| h.update(std.mem.sliceAsBytes(o.shape[0..o.dims]));
    for (in) |x| {
        h.update(std.mem.sliceAsBytes(mlx.getShape(x)));
        h.update(&.{@intCast(@backingInt(mlx.mlx_array_dtype(x)))});
        const n = mlx.mlx_array_size(x) * mlx.mlx_array_itemsize(x);
        if (n > 0) h.update((mlx.mlx_array_data_uint8(x) orelse return error.NoData)[0..n]);
    }
    return h.final();
}

const Kernel = struct { name: []const u8 };
const Out = struct { shape: [4]c_int = undefined, dims: usize, dtype: mlx.mlx_dtype };
const Config = struct {
    outs: [16]Out = undefined,
    n: usize = 0,
    names: [24][24]u8 = undefined,
    values: [24]c_int = undefined,
    args: usize = 0,

    fn put(c: *Config, name: [*:0]const u8, v: c_int) void {
        const s = std.mem.span(name);
        if (s.len >= 24 or c.args == c.names.len) return;
        @memset(&c.names[c.args], 0);
        @memcpy(c.names[c.args][0..s.len], s);
        c.values[c.args] = v;
        c.args += 1;
    }

    fn find(c: *const Config, name: []const u8) ?usize {
        return for (c.names[0..c.args], c.values[0..c.args]) |*n, v| {
            if (std.mem.eql(u8, std.mem.sliceTo(n, 0), name)) break @intCast(v);
        } else null;
    }

    fn get(c: *const Config, name: []const u8) usize {
        return c.find(name) orelse std.debug.panic("cpu_metal: no template argument {s}", .{name});
    }
};

fn configOf(c: mlx.mlx_fast_metal_kernel_config) *Config {
    return @ptrCast(@alignCast(c.ctx.?));
}

fn configNew() callconv(.c) mlx.mlx_fast_metal_kernel_config {
    const c = gpa.create(Config) catch @panic("OOM");
    c.* = .{};
    return .{ .ctx = c };
}

fn configFree(c: mlx.mlx_fast_metal_kernel_config) callconv(.c) c_int {
    if (c.ctx != null) gpa.destroy(configOf(c));
    return 0;
}

fn addOutput(c: mlx.mlx_fast_metal_kernel_config, shape: [*]const c_int, size: usize, dtype: mlx.mlx_dtype) callconv(.c) c_int {
    const o = &configOf(c).outs[configOf(c).n];
    o.* = .{ .dims = size, .dtype = dtype };
    @memcpy(o.shape[0..size], shape[0..size]);
    configOf(c).n += 1;
    return 0;
}

fn three(_: mlx.mlx_fast_metal_kernel_config, _: c_int, _: c_int, _: c_int) callconv(.c) c_int {
    return 0;
}

fn initValue(_: mlx.mlx_fast_metal_kernel_config, _: f32) callconv(.c) c_int {
    return 0;
}

fn verbose(_: mlx.mlx_fast_metal_kernel_config, _: bool) callconv(.c) c_int {
    return 0;
}

fn argType(c: mlx.mlx_fast_metal_kernel_config, name: [*:0]const u8, v: mlx.mlx_dtype) callconv(.c) c_int {
    configOf(c).put(name, @intCast(@backingInt(v)));
    return 0;
}

fn argInt(c: mlx.mlx_fast_metal_kernel_config, name: [*:0]const u8, v: c_int) callconv(.c) c_int {
    configOf(c).put(name, v);
    return 0;
}

fn argBool(c: mlx.mlx_fast_metal_kernel_config, name: [*:0]const u8, v: bool) callconv(.c) c_int {
    configOf(c).put(name, @intFromBool(v));
    return 0;
}

fn kernelNew(name: [*:0]const u8, _: mlx.mlx_vector_string, _: mlx.mlx_vector_string, _: [*:0]const u8, _: [*:0]const u8, _: bool, _: bool) callconv(.c) mlx.mlx_fast_metal_kernel {
    const k = gpa.create(Kernel) catch @panic("OOM");
    // MLX's caller put `_t` and 16 digits of the text's digest behind it.
    const whole = std.mem.span(name);
    const end = if (std.mem.lastIndexOf(u8, whole, "_t")) |at| if (whole.len - at == 18) at else whole.len else whole.len;
    k.* = .{ .name = gpa.dupe(u8, whole[0..end]) catch @panic("OOM") };
    return .{ .ctx = k };
}

fn kernelFree(k: mlx.mlx_fast_metal_kernel) callconv(.c) c_int {
    const p: *Kernel = @ptrCast(@alignCast(k.ctx orelse return 0));
    gpa.free(p.name);
    gpa.destroy(p);
    return 0;
}

/// One launch: its inputs read out, and what it writes.
const Launch = struct {
    a: std.mem.Allocator,
    name: []const u8,
    c: *const Config,
    in: []const A,
    s: mlx.mlx_stream,
    act: mlx.mlx_dtype,
    out: [16][]f64 = undefined,
    /// In place of `out[i]`, for integers past f32's.
    words: [16]?[]u32 = @splat(null),

    /// Input `i` as f64.
    fn read(l: *const Launch, i: usize) ![]f64 {
        const x = try l.floats(l.in[i]);
        const to = try l.a.alloc(f64, x.len);
        for (to, x) |*t, v| t.* = v;
        return to;
    }

    fn floats(l: *const Launch, x: A) ![]const f32 {
        var wide = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wide);
        try mlx.check(mlx.mlx_astype(&wide, x, .float32, l.s));
        var own = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(own);
        try mlx.check(mlx.mlx_contiguous(&own, wide, false, l.s));
        try mlx.check(mlx.mlx_array_eval(own));
        return l.a.dupe(f32, (mlx.mlx_array_data_float32(own) orelse return error.NoData)[0..mlx.mlx_array_size(own)]);
    }

    fn readWords(l: *const Launch, i: usize) ![]const u32 {
        var own = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(own);
        try mlx.check(mlx.mlx_contiguous(&own, l.in[i], false, l.s));
        try mlx.check(mlx.mlx_array_eval(own));
        return l.a.dupe(u32, (mlx.mlx_array_data_uint32(own) orelse return error.NoData)[0..mlx.mlx_array_size(own)]);
    }

    fn dim(l: *const Launch, i: usize, axis: usize) usize {
        return @intCast(mlx.getShape(l.in[i])[axis]);
    }

    fn arg(l: *const Launch, name: []const u8) usize {
        return l.c.get(name);
    }

    /// `v` as the kernel's activations (its type `T` or `OT`) hold it.
    fn cast(l: *const Launch, v: f64) f64 {
        return if (jitter) |j| as(.bfloat16, j.of(v)) else as(l.act, v);
    }
};

fn as(t: mlx.mlx_dtype, v: f64) f64 {
    const x: f32 = @floatCast(v);
    return switch (t) {
        .float32 => x,
        .float16 => @as(f16, @floatCast(x)),
        .bfloat16 => blk: {
            if (!std.math.isFinite(x)) break :blk x;
            const b: u32 = @bitCast(x);
            const up = (b >> 16) + @intFromBool((b & 0xffff) > 0x8000 or ((b & 0xffff) == 0x8000 and (b >> 16) & 1 == 1));
            break :blk @as(f32, @bitCast(up << 16));
        },
        else => v,
    };
}

fn fp8(v: f64) f64 {
    const f: f32 = @floatCast(v);
    var b: u32 = @bitCast(f);
    const sign = b & 0x80000000;
    b ^= sign;
    var bits: u32 = undefined;
    if (b >= 543 << 21) bits = 0x7e else if (b < 121 << 23) {
        const dm: u32 = 141 << 23;
        bits = @as(u32, @bitCast(@as(f32, @bitCast(b)) + @as(f32, @bitCast(dm)))) -% dm;
    } else {
        const odd = (b >> 20) & 1;
        b +%= (@as(u32, @bitCast(@as(i32, 7 - 127))) << 23) +% 0x7ffff;
        b +%= odd;
        bits = b >> 20;
    }
    bits = (bits & 0xff) | sign >> 24;
    const low: u16 = @intCast(bits & 127);
    const u: u16 = (low << 7) | (((low + 1) >> 7) << 14) | @as(u16, @intCast((bits >> 7) & 1)) << 15;
    return @as(f64, @as(f16, @bitCast(u))) * 256;
}

fn pow2ceil(v: f64) f64 {
    const b: u32 = @bitCast(@as(f32, @floatCast(v)));
    return @as(f32, @bitCast((((b >> 23) & 0xff) + @intFromBool(b & 0x7fffff != 0)) << 23));
}

fn e2m1(v: f64) f64 {
    const m = @abs(v);
    const n: usize = @as(usize, @intFromBool(m > 0.25)) + @intFromBool(m > 1.25) + @intFromBool(m > 2.5) + @intFromBool(m > 5) + @intFromBool(m >= 0.75) + @intFromBool(m >= 1.75) + @intFromBool(m >= 3.5);
    const lut = [8]f64{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    return std.math.sign(v) * lut[n];
}

fn turned(x1: f64, x2: f64, theta: f64, even: bool) f64 {
    return if (even) x1 * @cos(theta) - x2 * @sin(theta) else x1 * @sin(theta) + x2 * @cos(theta);
}

/// The last `rd` of `x`'s channels turned by the row's position. `sign` -1 is `periods` as they come: an inverse table holds its sign already.
fn rope(row: []f64, rd: usize, periods: []const f64, at: f64) void {
    const head = row.len - rd;
    for (0..rd / 2) |p| {
        const x1 = row[head + 2 * p];
        const x2 = row[head + 2 * p + 1];
        const theta = at / periods[p];
        row[head + 2 * p] = turned(x1, x2, theta, true);
        row[head + 2 * p + 1] = turned(x1, x2, theta, false);
    }
}

fn ropeTail(l: *Launch) !void {
    const x = try l.read(0);
    const periods = try l.read(1);
    const off = try l.read(2);
    const scale = (try l.read(3))[0];
    const shape = mlx.getShape(l.in[0]);
    const d: usize = @intCast(shape[shape.len - 1]);
    const wide = l.arg("ROW");
    const kind = l.arg("QK");
    var i: usize = 0;
    while (i < x.len) : (i += d) {
        const row = i / wide;
        const at = scale * (if (off.len > 1) off[row] else @as(f64, @floatFromInt(row)) + off[0]);
        rope(x[i..][0..d], l.arg("RD"), periods, at);
        for (x[i..][0..d]) |*v| v.* = l.cast(v.*);
    }
    if (kind != 0) {
        const lanes: usize = if (kind == 2) 16 else 32;
        i = 0;
        while (i < x.len) : (i += lanes) {
            var most: f64 = 0;
            for (x[i..][0..lanes]) |v| most = @max(most, @abs(v));
            const by = if (kind == 1) pow2ceil(@max(most, 6 * 1.17549435e-38) / 6) else fp8(@max(most, 6 * 0.001953125) / 6);
            for (x[i..][0..lanes]) |*v| v.* = e2m1(std.math.clamp(@as(f64, @as(f32, @floatCast(v.* / by))), -6, 6)) * by;
        }
    }
    for (l.out[0], x) |*o, v| o.* = l.cast(v);
}

fn ropeTailOnly(l: *Launch) !void {
    const x = try l.read(0);
    const periods = try l.read(1);
    const off = (try l.read(2))[0];
    const scale = (try l.read(3))[0];
    const d = l.dim(0, 2);
    const rd = l.arg("RD");
    const heads = l.dim(0, 1);
    for (0..x.len / d) |t| {
        rope(x[t * d ..][0..d], rd, periods, scale * (@as(f64, @floatFromInt(t / heads)) + off));
        @memcpy(l.out[0][t * rd ..][0..rd], x[t * d + d - rd ..][0..rd]);
    }
}

fn dotOf(a: []const f64, b: []const f64) f64 {
    @setFloatMode(.optimized);
    var sum: f64 = 0;
    for (a, b) |x, y| sum += x * y;
    return sum;
}

fn rmsNormed(l: *const Launch, row: []f64, w: []const f64, eps: f64) void {
    const inv = 1 / @sqrt(dotOf(row, row) / @as(f64, @floatFromInt(row.len)) + eps);
    for (row, w) |*v, by| v.* = l.cast(by * l.cast(v.* * inv));
}

fn kvRow(l: *Launch) !void {
    const x = try l.read(0);
    const w = try l.read(1);
    const periods = try l.read(2);
    const off = try l.read(3);
    const eps = (try l.read(4))[0];
    const d = l.dim(0, 1);
    for (0..x.len / d) |r| {
        const row = x[r * d ..][0..d];
        rmsNormed(l, row, w, eps);
        rope(row, l.arg("RD"), periods, if (off.len > 1) off[r] else @as(f64, @floatFromInt(r)) + off[0]);
        var i: usize = 0;
        while (i < d) : (i += 32) {
            var most: f64 = 1e-4;
            for (row[i..][0..32]) |*v| {
                v.* = l.cast(v.*);
                most = @max(most, @abs(v.*));
            }
            const by = pow2ceil(most / 448);
            for (row[i..][0..32]) |*v| v.* = fp8(std.math.clamp(v.* / by, -448, 448)) * by;
        }
    }
    @memcpy(l.out[0], x);
}

/// The mixes of a row's flattened stream.
fn mixes(row: []const f64, fn_w: []const f64, scale: []const f64, base: []const f64, eps: f64, z: []f64) void {
    const inv = 1 / @sqrt(dotOf(row, row) / @as(f64, @floatFromInt(row.len)) + eps);
    for (z, 0..) |*o, m| {
        o.* = dotOf(row, fn_w[m * row.len ..][0..row.len]) * inv * scale[m] + base[m];
    }
}

fn split(z: []const f64, hc: usize, iters: usize, e: f64, pre: []f64, post: []f64, comb: []f64) void {
    for (0..hc) |i| {
        pre[i] = 1 / (1 + @exp(-z[i])) + e;
        post[i] = 2 / (1 + @exp(-z[hc + i]));
    }
    for (0..hc) |a| {
        const from = z[2 * hc + a * hc ..][0..hc];
        const to = comb[a * hc ..][0..hc];
        const most = std.mem.max(f64, from);
        var sum: f64 = 0;
        for (to, from) |*t, v| {
            t.* = @exp(v - most);
            sum += t.*;
        }
        for (to) |*t| t.* = t.* / sum + e;
    }
    for (0..2 * iters - 1) |t| for (0..hc) |i| {
        var sum: f64 = 0;
        for (0..hc) |k| sum += if (t % 2 == 1) comb[i * hc + k] else comb[k * hc + i];
        for (0..hc) |k| (if (t % 2 == 1) &comb[i * hc + k] else &comb[k * hc + i]).* /= sum + e;
    };
}

/// The stream's copies collapsed by `cpre` and normed.
fn collapsed(l: *const Launch, x: []const f64, cpre: []const f64, w: []const f64, eps: f64, h: []f64) void {
    @memset(h, 0);
    for (cpre, 0..) |c, j| for (h, x[j * h.len ..][0..h.len]) |*o, v| {
        o.* += c * v;
    };
    for (h) |*o| o.* = l.cast(o.*);
    rmsNormed(l, h, w, eps);
}

fn expanded(l: *const Launch, x: []const f64, y: []const f64, post: []const f64, comb: []const f64, x1: []f64) void {
    const hc = post.len;
    for (0..hc) |i| {
        const to = x1[i * y.len ..][0..y.len];
        for (to, y) |*o, v| o.* = post[i] * v;
        for (0..hc) |j| for (to, x[j * y.len ..][0..y.len]) |*o, v| {
            o.* += comb[j * hc + i] * v;
        };
        for (to) |*o| o.* = l.cast(o.*);
    }
}

fn hcMix(l: *Launch) !void {
    const x = try l.read(0);
    const f = try l.read(1);
    const scale = try l.read(2);
    const base = try l.read(3);
    const eps = try l.read(4);
    const n = l.dim(1, 1);
    for (0..x.len / n) |r| mixes(x[r * n ..][0..n], f, scale, base, eps[0], l.out[0][r * scale.len ..][0..scale.len]);
    if (l.in.len < 7) return;
    // hc_mix_norm: the rows collapsed and normed too.
    const cpre = try l.read(5);
    const w = try l.read(6);
    const hc = l.arg("HC");
    for (0..x.len / n) |r| collapsed(l, x[r * n ..][0..n], cpre[r * hc ..][0..hc], w, eps[0], l.out[1][r * w.len ..][0..w.len]);
}

fn hcSplit(l: *Launch) !void {
    const z = try l.read(0);
    const e = (try l.read(1))[1];
    const hc = l.arg("HC");
    const n = (2 + hc) * hc;
    for (0..z.len / n) |r| split(z[r * n ..][0..n], hc, l.arg("ITERS"), e, l.out[0][r * hc ..][0..hc], l.out[1][r * hc ..][0..hc], l.out[2][r * hc * hc ..][0 .. hc * hc]);
}

fn hcNorm(l: *Launch) !void {
    const z = try l.read(0);
    const x = try l.read(1);
    const cpre = try l.read(2);
    const w = try l.read(3);
    const eps = try l.read(4);
    const hc = l.arg("HC");
    const n = (2 + hc) * hc;
    for (0..z.len / n) |r| {
        split(z[r * n ..][0..n], hc, l.arg("ITERS"), eps[1], l.out[0][r * hc ..][0..hc], l.out[1][r * hc ..][0..hc], l.out[2][r * hc * hc ..][0 .. hc * hc]);
        collapsed(l, x[r * hc * w.len ..][0 .. hc * w.len], cpre[r * hc ..][0..hc], w, eps[0], l.out[3][r * w.len ..][0..w.len]);
    }
}

fn hcStage(l: *Launch) !void {
    const expand = l.in.len >= 10;
    const at: usize = if (expand) 4 else 1;
    const x = try l.read(0);
    const cpre = try l.read(at);
    const w = try l.read(at + 1);
    const f = try l.read(at + 2);
    const scale = try l.read(at + 3);
    const base = try l.read(at + 4);
    const eps = try l.read(at + 5);
    const hc = l.arg("HC");
    const n = hc * w.len;
    const y = if (expand) try l.read(1) else x;
    const post = if (expand) try l.read(2) else x;
    const comb = if (expand) try l.read(3) else x;
    for (0..x.len / n) |r| {
        var row = x[r * n ..][0..n];
        if (expand) {
            expanded(l, row, y[r * w.len ..][0..w.len], post[r * hc ..][0..hc], comb[r * hc * hc ..][0 .. hc * hc], l.out[2][r * n ..][0..n]);
            row = l.out[2][r * n ..][0..n];
        }
        collapsed(l, row, cpre[r * hc ..][0..hc], w, eps[0], l.out[0][r * w.len ..][0..w.len]);
        if (l.out[1].len > 1) mixes(row, f, scale, base, eps[0], l.out[1][r * scale.len ..][0..scale.len]);
    }
}

fn hcExpandNorm(l: *Launch) !void {
    const y = try l.read(0);
    const x = try l.read(1);
    const post = try l.read(2);
    const comb = try l.read(3);
    const cpre = try l.read(4);
    const w = try l.read(5);
    const eps = try l.read(6);
    const hc = l.arg("HC");
    const n = hc * w.len;
    for (0..x.len / n) |r| {
        const to = l.out[1][r * n ..][0..n];
        expanded(l, x[r * n ..][0..n], y[r * w.len ..][0..w.len], post[r * hc ..][0..hc], comb[r * hc * hc ..][0 .. hc * hc], to);
        collapsed(l, to, cpre[r * hc ..][0..hc], w, eps[0], l.out[0][r * w.len ..][0..w.len]);
    }
}

/// The kit's own expand.
fn kitExpand(l: *Launch) !void {
    const y = try l.read(0);
    const x = try l.read(1);
    const post = try l.read(2);
    const comb = try l.read(3);
    const hc = l.arg("HC");
    const d = l.arg("D");
    for (0..y.len / d) |r| expanded(l, x[r * hc * d ..][0 .. hc * d], y[r * d ..][0..d], post[r * hc ..][0..hc], comb[r * hc * hc ..][0 .. hc * hc], l.out[0][r * hc * d ..][0 .. hc * d]);
}

fn indexScores(l: *Launch) !void {
    const q = try l.read(0);
    const keys = try l.read(1);
    const w = try l.read(2);
    const meta = try l.read(3);
    const by = (try l.read(4))[0];
    const heads = l.dim(0, 1);
    const d = l.dim(0, 2);
    const n = l.dim(1, 0);
    for (0..l.dim(0, 0)) |r| {
        const seen: usize = @intFromFloat(@divFloor(meta[0] + @as(f64, @floatFromInt(r)) + 1, meta[1]));
        for (0..n) |k| {
            var sum: f64 = 0;
            for (0..heads) |h| sum += w[r * heads + h] * by * @max(dotOf(q[(r * heads + h) * d ..][0..d], keys[k * d ..][0..d]), 0);
            l.out[0][r * n + k] = if (k < seen) sum else -std.math.inf(f64);
        }
    }
}

/// The places of the `K` largest, ties to the lower one, in their order. `dec_topk` brings the rows' reach: -1 past it and past the scores.
fn topk(l: *Launch) !void {
    const x = try l.read(0);
    const n = l.dim(0, 1);
    const k = l.arg("K");
    const meta: ?[]const f64 = if (l.in.len > 1) try l.read(1) else null;
    // The scores of a row's candidate blocks, `BS` keys each.
    const cand: ?[]const f64 = if (meta != null and l.arg("GATHER") != 0) try l.read(2) else null;
    const bs = if (cand != null) l.arg("BS") else 1;
    const want = @min(k, n);
    const taken = try l.a.alloc(bool, n);
    for (0..l.dim(0, 0)) |r| {
        const row = x[r * n ..][0..n];
        const reach = if (meta) |m| @divFloor(m[0] + @as(f64, @floatFromInt(r)) + 1, m[1]) else std.math.inf(f64);
        const blocks: ?[]const f64 = if (cand) |c| c[r * (n / bs) ..][0 .. n / bs] else null;
        @memset(taken, false);
        if (blocks) |b| for (row, 0..) |*v, j| if (b[j / bs] < 0) {
            v.* = -std.math.inf(f64);
        };
        for (0..want) |_| {
            var best: ?usize = null;
            for (row, taken, 0..) |v, t, j| if (!t and (best == null or v > row[best.?])) {
                best = j;
            };
            taken[best.?] = true;
        }
        const to = l.out[0][r * k ..][0..k];
        @memset(to, -1);
        var at: usize = 0;
        for (taken, 0..) |t, i| if (t) {
            const id = if (blocks) |b| b[i / bs] * @as(f64, @floatFromInt(bs)) + @as(f64, @floatFromInt(i % bs)) else @as(f64, @floatFromInt(i));
            if (id >= 0 and id < reach) to[at] = id;
            at += 1;
        };
    }
}

fn route(l: *Launch) !void {
    try routed(l, try l.read(0), try l.read(1), (try l.read(2))[0], l.arg("K"), l.out[0], l.out[1]);
}

/// The `k` experts of each row of the logits `z`, best first, and their weights.
fn routed(l: *Launch, z: []const f64, bias: []const f64, by: f64, k: usize, ids: []f64, weights: []f64) !void {
    const rows = ids.len / k;
    const n = z.len / rows;
    const s = try l.a.alloc(f64, n);
    const v = try l.a.alloc(f64, n);
    for (0..rows) |r| {
        for (s, v, 0..) |*sc, *b, e| {
            const x = z[r * n + e];
            sc.* = @sqrt(@max(x, 0) + std.math.log1p(@exp(-@abs(x))));
            b.* = sc.* + bias[(if (bias.len == n) 0 else r) * n + e];
        }
        var sum: f64 = 0;
        for (ids[r * k ..][0..k], weights[r * k ..][0..k]) |*id, *w| {
            const at = std.mem.indexOfMax(f64, v);
            id.* = @floatFromInt(at);
            w.* = s[at];
            sum += s[at];
            v[at] = -std.math.inf(f64);
        }
        const div = if (l.arg("NORM") != 0) sum + 1e-20 else 1;
        for (weights[r * k ..][0..k]) |*w| w.* = w.* / div * by;
    }
}

/// A few rows' expand, stage, router and picks in one launch.
fn ffnPre(l: *Launch) !void {
    try hcStage(l);
    products(l.out[0], try l.read(10), l.dim(10, 1), l.out[3]);
    try routed(l, l.out[3], try l.read(11), (try l.read(12))[0], l.arg("TOPK"), l.out[4], l.out[5]);
}

/// `x @ w^T`: the router, and a dense linear over f32 rows.
fn product(l: *Launch) !void {
    products(try l.read(0), try l.read(1), l.dim(1, 1), l.out[0]);
}

fn products(x: []const f64, w: []const f64, d: usize, to: []f64) void {
    const n = w.len / d;
    for (0..x.len / d) |r| for (to[r * n ..][0..n], 0..) |*o, e| {
        o.* = dotOf(x[r * d ..][0..d], w[e * d ..][0..d]);
    };
}

fn moeAct(l: *Launch) !void {
    const y = try l.read(0);
    const w = try l.read(1);
    const lim = (try l.read(2))[0];
    const n = l.arg("N");
    for (0..y.len / (2 * n)) |r| for (0..n) |c| {
        var g = y[r * 2 * n + c];
        var u = y[(r * 2 + 1) * n + c];
        if (lim > 0) {
            g = @min(g, lim);
            u = std.math.clamp(u, -lim, lim);
        }
        l.out[0][r * n + c] = l.cast(g / (1 + @exp(-g)) * u * w[r]);
    };
}

fn moeCombine(l: *Launch) !void {
    const dn = try l.read(0);
    const inv = try l.read(1);
    const sh = try l.read(2);
    const d = l.arg("D");
    const k = l.arg("K");
    for (0..sh.len / d) |r| for (0..d) |c| {
        var v = sh[r * d + c];
        for (inv[r * k ..][0..k]) |p| v += dn[@as(usize, @intFromFloat(p)) * d + c];
        l.out[0][r * d + c] = l.cast(v);
    };
}

/// The shared expert's product rounded once, then `moeCombine` of it.
fn combineProduct(l: *Launch) !void {
    combined += 1;
    const n = l.dim(1, 0);
    products(try l.read(0), try l.read(1), l.dim(1, 1), l.out[0]);
    const dn = try l.read(2);
    const inv = try l.read(3);
    const k = l.arg("TOPK");
    for (l.out[0], 0..) |*o, i| {
        var v = l.cast(o.*);
        for (inv[i / n * k ..][0..k]) |p| v += dn[@as(usize, @intFromFloat(p)) * n + i % n];
        o.* = l.cast(v);
    }
}

fn engram(l: *Launch) !void {
    const x = try l.read(0);
    const kv = try l.read(1);
    const qk = try l.read(2);
    const cst = try l.read(3);
    const hc = l.dim(2, 0);
    const d = l.dim(2, 1);
    for (0..x.len / (hc * d)) |r| for (0..hc) |j| {
        const h = x[(r * hc + j) * d ..][0..d];
        const key = kv[(r * (hc + 1) + j) * d ..][0..d];
        const value = kv[(r * (hc + 1) + hc) * d ..][0..d];
        var sums = [3]f64{ 0, 0, 0 };
        for (h, key, qk[j * d ..][0..d]) |a, b, q| {
            sums[0] += a * a;
            sums[1] += b * b;
            sums[2] += a * q * b;
        }
        const dot = sums[2] / @sqrt((sums[0] * cst[0] + cst[1]) * (sums[1] * cst[0] + cst[1])) * cst[2];
        const g = std.math.copysign(@sqrt(@max(@abs(dot), 1e-6)), if (dot < 0) @as(f64, -1) else 1);
        const gate = 1 / (1 + @exp(-g));
        for (l.out[0][(r * hc + j) * d ..][0..d], h, value) |*o, a, v| o.* = l.cast(a + gate * v);
    };
}

/// The rows (window, then picks) of each query summed by their scores, `S` parts of them; one part is merged with the sink here.
fn attention(l: *Launch) !void {
    const q = try l.read(0);
    const ring = try l.read(1);
    const comp = try l.read(2);
    const picks = try l.read(3);
    const meta = try l.read(5);
    const scale = (try l.read(6))[0];
    const heads = l.dim(0, 1);
    const d = l.arg("D");
    const parts = l.arg("S");
    const m = blk: {
        var m: [6]usize = undefined;
        for (&m, meta[0..6]) |*to, v| to.* = @intFromFloat(v);
        break :blk m;
    };
    const k = m[2];
    for (0..l.dim(0, 0)) |r| for (0..heads) |h| {
        const pos = m[0] + r;
        const lo = pos + 1 -| m[3];
        const near = pos - lo + 1;
        const chunk = (near + k + parts - 1) / parts;
        const qr = q[(r * heads + h) * d ..][0..d];
        for (0..parts) |p| {
            const base = (r * heads + h) * parts + p;
            const acc = l.out[0][base * d ..][0..d];
            var most = -std.math.inf(f64);
            var den: f64 = 0;
            var t = p * chunk;
            while (t < @min(near + k, (p + 1) * chunk)) : (t += 1) {
                const row = if (t < near) ring[(lo + t) % m[4] * d ..][0..d] else blk: {
                    const c = picks[r * k + t - near];
                    if (c < 0 or c >= @as(f64, @floatFromInt(m[5]))) continue;
                    break :blk comp[@as(usize, @intFromFloat(c)) * d ..][0..d];
                };
                const s = dotOf(qr, row) * scale;
                const top = @max(most, s);
                const old = if (den > 0) @exp(most - top) else 0;
                const new = @exp(s - top);
                den = den * old + new;
                for (acc, row) |*a, v| a.* = a.* * old + new * v;
                most = top;
            }
            if (l.c.n > 1) {
                l.out[1][base] = most;
                l.out[2][base] = den;
            } else {
                const sink = (try l.read(4))[h];
                const top = @max(most, sink);
                const by = if (den > 0) @exp(most - top) else 0;
                const total = @exp(sink - top) + den * by;
                for (acc) |*a| a.* = l.cast(a.* * by / total);
                if (l.arg("RD") > 0) rope(acc, l.arg("RD"), try l.read(7), @floatFromInt(pos));
            }
        }
    };
}

fn attnMerge(l: *Launch) !void {
    try merged(l, l.out[0]);
}

/// Every head of every row merged from its splits, turned back by the row's position: `meta` holds the first one or, for `ROWS` that stand alone, each.
fn merged(l: *Launch, out: []f64) !void {
    const acc = try l.read(0);
    const tops = try l.read(1);
    const dens = try l.read(2);
    const sink = try l.read(3);
    const meta = try l.read(4);
    const periods = try l.read(5);
    const heads = l.dim(1, 1);
    const d = l.arg("D");
    const parts = l.arg("S");
    const each = std.mem.endsWith(u8, l.name, "_rows");
    for (0..l.dim(1, 0)) |r| for (0..heads) |h| {
        const base = (r * heads + h) * parts;
        var top = sink[h];
        for (tops[base..][0..parts]) |v| top = @max(top, v);
        var total = @exp(sink[h] - top);
        const to = out[(r * heads + h) * d ..][0..d];
        @memset(to, 0);
        for (0..parts) |p| if (dens[base + p] > 0) {
            const by = @exp(tops[base + p] - top);
            total += dens[base + p] * by;
            for (to, acc[(base + p) * d ..][0..d]) |*t, v| t.* += v * by;
        };
        for (to) |*t| t.* = l.cast(t.* / total);
        if (l.arg("RD") > 0) rope(to, l.arg("RD"), periods, if (each) meta[r] else meta[0] + @as(f64, @floatFromInt(r)));
    };
}

/// The merge, then the grouped 8-bit projection of the heads (`w` in e4m3, a power of two for every 32 of them).
fn mergeProject(l: *Launch) !void {
    const heads = l.arg("H");
    const d = l.arg("D");
    const x = try l.a.alloc(f64, l.dim(1, 0) * heads * d);
    try merged(l, x);
    const words = try l.readWords(6);
    const scales = try l.read(7);
    const w = try l.a.alloc(f64, words.len * 4);
    for (w, 0..) |*v, i| {
        const b: u8 = @truncate(words[i / 4] >> @intCast(8 * (i % 4)));
        const e: i32 = (b >> 3) & 15;
        const m: f64 = @floatFromInt(b & 7);
        const size = if (e == 0) std.math.ldexp(m / 8, -6) else std.math.ldexp(1 + m / 8, e - 7);
        v.* = std.math.ldexp(if (b & 128 != 0) -size else size, @as(i32, @intFromFloat(scales[i / 32])) - 127);
    }
    const n = l.arg("OL");
    const wide = l.arg("HPG") * d;
    for (0..x.len / wide) |i| for (l.out[0][i * n ..][0..n], 0..) |*o, e| {
        o.* = l.cast(dotOf(x[i * wide ..][0..wide], w[(i % (heads / l.arg("HPG")) * n + e) * wide ..][0..wide]));
    };
}

/// A prompt's pairs by expert, stable: each one's row, expert, weight and new place, then the tiles of the matrix-unit launches and their count.
fn routeSort(l: *Launch) !void {
    const ids = try l.readWords(0);
    const weights = try l.readWords(1);
    for (l.words[0..8], l.out[0..8]) |*w, o| {
        w.* = try l.a.alloc(u32, o.len);
        @memset(w.*.?, 0);
    }
    const k: u32 = @intCast(l.arg("TOPK"));
    var to: u32 = 0;
    for (0..l.arg("E")) |e| {
        const from = to;
        for (ids, weights, 0..) |id, w, i| if (id == e) {
            l.words[0].?[to] = @as(u32, @intCast(i)) / k;
            l.words[1].?[to] = id;
            l.words[2].?[to] = w;
            l.words[3].?[i] = to;
            to += 1;
        };
        for ([_]usize{ 4, 6 }, [_]u32{ @intCast(l.arg("GU")), @intCast(l.arg("DN")) }) |t, width| {
            var at = from;
            while (at < to) : (at += width) {
                const n = &l.words[t + 1].?[0];
                l.words[t].?[4 * n.* ..][0..4].* = .{ at, @intCast(e), @min(width, to - at), 0 };
                n.* += 1;
            }
        }
    }
}

/// Only the sort above reads the counts, and it counts by itself.
fn nothing(_: *Launch) !void {}

const known = [_]struct { []const u8, *const fn (*Launch) anyerror!void }{
    .{ "dsv41tp_rope_tail_only", &ropeTailOnly },
    .{ "dsv41tp_rope_tail", &ropeTail },
    .{ "dsv41tp_rope_rows", &ropeTail },
    .{ "dsv41tp_kv_row", &kvRow },
    .{ "dsv41tp_kv_rows", &kvRow },
    .{ "dsv41tp_hc_mix", &hcMix },
    .{ "dsv41tp_hc_mix_norm", &hcMix },
    .{ "dsv41tp_hc_split", &hcSplit },
    .{ "dsv41tp_hc_norm", &hcNorm },
    .{ "dsv41tp_hc_stage", &hcStage },
    .{ "dsv41tp_hc_stage_x", &hcStage },
    .{ "dsv41tp_hc_expand_norm", &hcExpandNorm },
    .{ "glm5_hc_expand", &kitExpand },
    .{ "dsv41tp_index_scores", &indexScores },
    .{ "dsv41tp_index_tile", &indexScores },
    .{ "dsv41tp_topk", &topk },
    .{ "dsv41tp_dec_topk", &topk },
    .{ "dsv41tp_route", &route },
    .{ "dsv41tp_route_one_barrier", &route },
    .{ "dsv41tp_dec_ffn_pre", &ffnPre },
    .{ "dsv41tp_dec_ffn_pre_lone", &ffnPre },
    .{ "dsv41tp_dec_ffn_pre_rows", &ffnPre },
    .{ "dsv41tp_dec_ffn_pre_wait", &ffnPre },
    .{ "dsv41tp_gate", &product },
    .{ "dsv41tp_dense_f32x", &product },
    .{ "dsv41tp_gate16_gemm", &product },
    .{ "dsv41tp_dense_gemm", &product },
    .{ "prefill_route_hist", &nothing },
    .{ "dsv41tp_moe_csort", &routeSort },
    .{ "dsv41tp_moe_act", &moeAct },
    .{ "dsv41tp_moe_combine", &moeCombine },
    .{ "dsv41tp_combine_epi_gemm", &combineProduct },
    .{ "dsv41tp_engram", &engram },
    .{ "dsv41tp_attn_decode", &attention },
    .{ "dsv41tp_attn_split", &attention },
    .{ "dsv41tp_attn_merge", &attnMerge },
    .{ "dsv41tp_dec_wo_a_rows", &mergeProject },
};

fn apply(outputs: *mlx.mlx_vector_array, k: mlx.mlx_fast_metal_kernel, inputs: mlx.mlx_vector_array, config: mlx.mlx_fast_metal_kernel_config, s: mlx.mlx_stream) callconv(.c) c_int {
    const name = @as(*const Kernel, @ptrCast(@alignCast(k.ctx.?))).name;
    answer(outputs, name, inputs, configOf(config), s) catch |e| {
        std.debug.print("cpu_metal: {s}: {t}\n", .{ name, e });
        return 1;
    };
    return 0;
}

fn answer(outputs: *mlx.mlx_vector_array, name: []const u8, inputs: mlx.mlx_vector_array, c: *const Config, s: mlx.mlx_stream) !void {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const in = try a.alloc(A, mlx.mlx_vector_array_size(inputs));
    for (in, 0..) |*x, i| {
        x.* = mlx.mlx_array_new();
        var given = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(given);
        try mlx.check(mlx.mlx_vector_array_get(&given, inputs, i));
        try mlx.check(mlx.mlx_contiguous(x, given, false, s));
        try mlx.check(mlx.mlx_array_eval(x.*));
    }
    defer for (in) |x| {
        _ = mlx.mlx_array_free(x);
    };
    launches += 1;
    const key = try keyOf(name, in, c);
    if (memo.get(key)) |xs| {
        for (xs) |x| try mlx.check(mlx.mlx_vector_array_append_value(outputs.*, x));
        return;
    }
    var made: std.ArrayList(A) = .empty;
    const act = c.find("T") orelse c.find("OT");
    var l: Launch = .{ .a = a, .name = name, .c = c, .in = in, .s = s, .act = if (act) |t| @fromBackingInt(@as(@typeInfo(mlx.mlx_dtype).@"enum".tag_type, @intCast(t))) else .float32 };
    for (c.outs[0..c.n], l.out[0..c.n]) |*o, *to| {
        var n: usize = 1;
        for (o.shape[0..o.dims]) |x| n *= @intCast(x);
        to.* = try a.alloc(f64, n);
        @memset(to.*, 0);
    }
    const run = for (known) |f| {
        if (std.mem.eql(u8, f[0], name)) break f[1];
    } else null;
    if (run) |f| try f(&l) else {
        strangers += 1;
        if (!std.mem.eql(u8, last_stranger, name)) std.debug.print("cpu_metal does not know {s}\n", .{name});
        last_stranger = gpa.dupe(u8, name) catch "";
    }
    for (c.outs[0..c.n], l.out[0..c.n], l.words[0..c.n]) |*o, from, words| {
        var y = mlx.mlx_array_new();
        if (words) |w| {
            _ = mlx.mlx_array_free(y);
            y = mlx.mlx_array_new_data(w.ptr, &o.shape, @intCast(o.dims), .uint32);
        } else {
            const f = try a.alloc(f32, from.len);
            for (f, from) |*t, v| t.* = @floatCast(v);
            const raw = mlx.mlx_array_new_data(f.ptr, &o.shape, @intCast(o.dims), .float32);
            defer _ = mlx.mlx_array_free(raw);
            try mlx.check(mlx.mlx_astype(&y, raw, o.dtype, s));
        }
        try mlx.check(mlx.mlx_array_eval(y));
        try mlx.check(mlx.mlx_vector_array_append_value(outputs.*, y));
        try made.append(gpa, y);
    }
    const old = try memo.fetchPut(gpa, key, try made.toOwnedSlice(gpa));
    if (old) |o| {
        for (o.value) |x| _ = mlx.mlx_array_free(x);
        gpa.free(o.value);
    }
}

comptime {
    @export(&configNew, .{ .name = "mlx_fast_metal_kernel_config_new" });
    @export(&configFree, .{ .name = "mlx_fast_metal_kernel_config_free" });
    @export(&addOutput, .{ .name = "mlx_fast_metal_kernel_config_add_output_arg" });
    @export(&three, .{ .name = "mlx_fast_metal_kernel_config_set_grid" });
    @export(&three, .{ .name = "mlx_fast_metal_kernel_config_set_thread_group" });
    @export(&initValue, .{ .name = "mlx_fast_metal_kernel_config_set_init_value" });
    @export(&verbose, .{ .name = "mlx_fast_metal_kernel_config_set_verbose" });
    @export(&argType, .{ .name = "mlx_fast_metal_kernel_config_add_template_arg_dtype" });
    @export(&argInt, .{ .name = "mlx_fast_metal_kernel_config_add_template_arg_int" });
    @export(&argBool, .{ .name = "mlx_fast_metal_kernel_config_add_template_arg_bool" });
    @export(&kernelNew, .{ .name = "mlx_fast_metal_kernel_new" });
    @export(&kernelFree, .{ .name = "mlx_fast_metal_kernel_free" });
    @export(&apply, .{ .name = "mlx_fast_metal_kernel_apply" });
}

//! What the kernel tests share: random inputs held on the host as the numbers a kernel reads, and the distance to a float64 result.

const std = @import("std");
const kit = @import("mlx_serve");
const experts = @import("experts.zig");
const l = @import("launch.zig");
const mlx = kit.mlx;
const spec = kit.testing.kernel_contract.spec;

const Array = l.Array;

/// Skips a test that launches a kernel where there is no Metal GPU with matrix units.
pub fn needNax() !void {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !kit.mlx_device.naxAvailable()) return error.SkipZigTest;
    // As the server does: MLX by itself rounds the rows of its large quantized products to 8 bits.
    kit.mlx_state.applyMlxInt8Pin();
}

/// A stream the tests build arrays on, whether or not there is a GPU.
pub fn stream() mlx.mlx_stream {
    mlx.installErrorHandler();
    return if (mlx.noGpuBackend()) mlx.mlx_default_cpu_stream_new() else mlx.gpuStream();
}

pub const Host = struct {
    arena: std.heap.ArenaAllocator,
    prng: std.Random.DefaultPrng,

    pub fn init(seed: u64) Host {
        return .{ .arena = .init(std.testing.allocator), .prng = .init(seed) };
    }

    pub fn deinit(h: *Host) void {
        h.arena.deinit();
    }

    pub fn alloc(h: *Host, comptime T: type, n: usize) ![]T {
        return h.arena.allocator().alloc(T, n);
    }

    /// `n` normal numbers of spread `scale`, as BF16 holds them.
    pub fn normal(h: *Host, n: usize, scale: f32) ![]f32 {
        const x = try h.alloc(f32, n);
        for (x) |*v| v.* = bf16(scale * h.prng.random().floatNorm(f32));
        return x;
    }

    /// The kernel `k` with a planted fault: `to` in place of `from`, which its text holds once.
    pub fn faulty(h: *Host, k: *const l.Kernel, from: []const u8, to: []const u8) !l.Kernel {
        const a = h.arena.allocator();
        try std.testing.expectEqual(1, std.mem.count(u8, k.body, from));
        const at = std.mem.indexOf(u8, k.body, from).?;
        var bad = k.*;
        bad.handle = null;
        bad.name = try std.fmt.allocPrintSentinel(a, "{s}_fault", .{k.name}, 0);
        bad.body = try std.fmt.allocPrintSentinel(a, "{s}{s}{s}", .{ k.body[0..at], to, k.body[at + from.len ..] }, 0);
        return bad;
    }

    /// `rows` rows of 32 cosines, then their 32 sines.
    pub fn angles(h: *Host, rows: usize) ![]f32 {
        const x = try h.alloc(f32, rows * 64);
        for (0..rows) |r| for (0..32) |p| {
            const t = 6.2 * h.prng.random().float(f32);
            x[r * 64 + p] = @cos(t);
            x[r * 64 + 32 + p] = @sin(t);
        };
        return x;
    }

    /// A `[n, k]` matrix of about `spread`, in affine groups of 64, its codes offset as a real pack's are.
    pub fn matrix(h: *Host, n: usize, k: usize, bits: u4, spread: f32) !Matrix {
        const m: Matrix = .{ .n = n, .k = k, .bits = bits, .codes = try h.alloc(u8, n * k), .scales = try h.alloc(f32, n * k / 64), .biases = try h.alloc(f32, n * k / 64), .words = try h.alloc(u32, n * k * bits / 32) };
        const r = h.prng.random();
        const levels: f32 = @floatFromInt(@as(u32, 1) << bits);
        r.bytes(m.codes);
        for (m.codes) |*c| c.* &= @intCast((@as(u16, 1) << bits) - 1);
        for (m.scales, m.biases) |*s, *b| {
            s.* = bf16(spread * 3.46 / levels * (0.5 + r.float(f32)));
            b.* = bf16(-s.* * levels * (0.45 + 0.1 * r.float(f32)));
        }
        m.pack();
        return m;
    }
};

pub const Matrix = struct {
    n: usize,
    k: usize,
    bits: u4,
    codes: []u8,
    scales: []f32,
    biases: []f32,
    words: []u32,

    /// Writes the codes into the words.
    pub fn pack(m: *const Matrix) void {
        @memset(m.words, 0);
        for (m.codes, 0..) |c, i| {
            const j = i * m.bits;
            m.words[j / 32] |= @truncate(@as(u64, c) << @intCast(j % 32));
            if (j % 32 + m.bits > 32) m.words[j / 32 + 1] |= @as(u32, c) >> @intCast(32 - j % 32);
        }
    }

    pub fn at(m: *const Matrix, i: usize, j: usize) f64 {
        const g = (i * m.k + j) / 64;
        return @as(f64, m.scales[g]) * @as(f64, @floatFromInt(m.codes[i * m.k + j])) + m.biases[g];
    }

    /// Row `i` times `x`.
    pub fn dot(m: *const Matrix, i: usize, x: []const f64) f64 {
        var sum: f64 = 0;
        for (x, 0..) |v, j| sum += v * m.at(i, j);
        return sum;
    }

    /// The arrays a kernel reads, with `lead` before the last axis.
    pub fn arrays(m: *const Matrix, g: *l.Graph, lead: []const c_int) !l.Packed {
        var sh: [4]c_int = undefined;
        @memcpy(sh[0..lead.len], lead);
        const shape = sh[0 .. lead.len + 1];
        shape[lead.len] = @intCast(m.k * m.bits / 32);
        const w = try g.fromSlice(u32, m.words, shape);
        shape[lead.len] = @intCast(m.k / 64);
        return .{ .w = w, .scales = try bf16Array(g, m.scales, shape), .biases = try bf16Array(g, m.biases, shape) };
    }
};

/// A packed matrix `[lead.., inputs]` of zeros.
pub fn blank(g: *l.Graph, lead: []const c_int, inputs: c_int, bits: c_int) !l.Packed {
    var sh: [4]c_int = undefined;
    @memcpy(sh[0..lead.len], lead);
    const shape = sh[0 .. lead.len + 1];
    shape[lead.len] = @divExact(inputs * bits, 32);
    const w = try g.zeros(shape, .uint32);
    shape[lead.len] = @divExact(inputs, 64);
    return .{ .w = w, .scales = try g.zeros(shape, .bfloat16), .biases = try g.zeros(shape, .bfloat16) };
}

pub const fromBf16 = spec.fromBf16;
pub const toBf16 = spec.toBf16;

pub fn bf16(v: f32) f32 {
    return spec.fromBf16(spec.toBf16(v));
}

pub fn bf16Array(g: *l.Graph, x: []const f32, shape: []const c_int) !Array {
    const u = try std.testing.allocator.alloc(u16, x.len);
    defer std.testing.allocator.free(u);
    for (u, x) |*o, v| o.* = spec.toBf16(v);
    return g.adopt(mlx.mlx_array_new_data(u.ptr, shape.ptr, @intCast(shape.len), .bfloat16));
}

/// An evaluated BF16 array's words, row by row.
pub fn words(g: *l.Graph, x: Array) ![]const u16 {
    const c = try g.contiguous(x);
    try mlx.check(mlx.mlx_array_eval(c));
    return (mlx.mlx_array_data_bfloat16(c) orelse return error.NoData)[0..mlx.mlx_array_size(c)];
}

/// The root of the squared differences over the root of `want`'s squares; infinite where `got` is not finite.
pub fn distance(got: []const u16, want: []const f64) f64 {
    var d: f64 = 0;
    var s: f64 = 0;
    for (got, want) |u, w| {
        const v: f64 = spec.fromBf16(u);
        if (!std.math.isFinite(v)) return std.math.inf(f64);
        d += (v - w) * (v - w);
        s += w * w;
    }
    return @sqrt(d / s);
}

/// The BF16 numbers nearest to an 8-bit matrix's, rounded once behind the sum.
pub fn unpacked(g: *l.Graph, p: l.Packed) !Array {
    const w = try g.call(mlx.mlx_dequantize, .{
        p.w,                           try g.astype(p.scales, .float32), try g.astype(p.biases, .float32),
        mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8),     "affine",
        mlx.mlx_array{ .ctx = null },  mlx.mlx_optional_dtype.none(),
    });
    return g.astype(w, .bfloat16);
}

/// Normal numbers that MLX draws, for shapes too large for `Host`.
pub fn normal(g: *l.Graph, shape: []const c_int, dt: kit.mlx_ops.Dtype, scale: f32) !Array {
    const x = try g.call(mlx.mlx_random_normal, .{ shape.ptr, shape.len, dt, @as(f32, 0), scale, mlx.mlx_array{ .ctx = null } });
    try kit.mlx_ops.eval(x);
    return x;
}

/// `[lead.., k]` weights of about 0.05 at `bits`, from random codes.
pub fn matrix(g: *l.Graph, lead: []const c_int, k: c_int, bits: c_int) !l.Packed {
    var sh: [4]c_int = undefined;
    @memcpy(sh[0..lead.len], lead);
    const shape = sh[0 .. lead.len + 1];
    shape[lead.len] = @divExact(k * bits, 32);
    const w = try g.call(mlx.mlx_random_bits, .{ shape.ptr, shape.len, @as(c_int, 4), mlx.mlx_array{ .ctx = null } });
    try kit.mlx_ops.eval(w);
    shape[lead.len] = @divExact(k, 64);
    const step = 0.17 / @as(f32, @floatFromInt(@as(u32, 1) << @intCast(bits)));
    return .{ .w = w, .scales = try constant(g, shape, step), .biases = try constant(g, shape, -0.085) };
}

fn constant(g: *l.Graph, shape: []const c_int, v: f32) !Array {
    const x = try g.contiguous(try g.astype(try g.full(shape, try g.fromSlice(f32, &.{v}, &.{}), .float32), .bfloat16));
    try kit.mlx_ops.eval(x);
    return x;
}

/// The release's experts on one rank of a pair.
pub fn expertsOf(g: *l.Graph, bits: c_int) !experts.Weights {
    const hidden = 3072;
    const latent = 1536;
    const inner = 768;
    return .{
        .latent = try matrix(g, &.{latent}, hidden, 8),
        .shared = try matrix(g, &.{2 * inner}, hidden, 8),
        .close = try matrix(g, &.{hidden}, latent + inner, 8),
        .gate_up = try matrix(g, &.{ 512, 2, inner }, latent, bits),
        .down = try matrix(g, &.{ 512, latent }, inner, bits),
        .bits = bits,
        .limit = 10,
    };
}

/// Each row's experts, for requests of `per` rows: a request's later rows take every fifth from its first. Returns how many experts all name.
pub fn picks(random: std.Random, ids: [][experts.topk]u32, per: usize) usize {
    var named: std.StaticBitSet(512) = .empty;
    for (ids, 0..) |*row, r| for (row, 0..) |*id, j| {
        id.* = if (r % per > 0 and random.float(f32) < 0.2) ids[r - r % per][j] else random.uintLessThan(u32, 512);
        while (std.mem.indexOfScalar(u32, row[0..j], id.*) != null) id.* = random.uintLessThan(u32, 512);
        named.set(id.*);
    };
    return named.count();
}

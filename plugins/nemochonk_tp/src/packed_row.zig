//! Lossless 12-bit and 11-bit storage for dense BF16 weights, read by narrow decode matmuls.
//! Sign and mantissa stay whole. The exponent becomes an offset into a window chosen per tensor, and the few
//! values outside it are kept in a side list. Wider inputs keep reading the plain copy, so this costs memory.
//! `INT8` is the LOSSY third form: a signed byte a value and one BF16 scale for each `GROUP` values of a row.
//! copied_from: mlx-serve src/plugins/nemochonk/packed_row.zig at 18091d328, imports rewired to the plugin kit.
const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const Scope = @import("mlx_serve").mlx_scope.Scope;
const kernels = @import("kernels.zig");
const naxAvailable = @import("mlx_serve").mlx_device.naxAvailable;
const Array = mlx.mlx_array;
const gpa = std.heap.c_allocator;

const WAVE = 256;
const LANES = 32;
const GROUP = 64;
/// `Packed.bits` of the lossy form, past every exponent width.
pub const INT8 = 8;

pub const Packed = struct {
    sign_mant: Array = .{},
    exps: Array = .{},
    offsets: Array = .{},
    escapes: Array = .{},
    base: Array = .{},
    bits: c_int = 0,
    k: c_int = 0,
    n: c_int = 0,

    pub fn deinit(self: *Packed) void {
        inline for (.{ self.sign_mant, self.exps, self.offsets, self.escapes, self.base }) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        self.* = .{};
    }

    pub fn ready(self: *const Packed) bool {
        return self.bits != 0;
    }

    pub fn bytes(self: *const Packed) usize {
        var total: usize = 0;
        for ([_]Array{ self.sign_mant, self.exps, self.offsets, self.escapes }) |a| total += mlx.mlx_array_size(a) * mlx.mlx_array_itemsize(a);
        return total;
    }
};

/// Host form of one packed tensor.
const Host = struct {
    bits: u5,
    base: u8,
    sign_mant: []u8,
    exps: []u8,
    offsets: []u32,
    escapes: []u16,

    fn deinit(self: *Host) void {
        gpa.free(self.sign_mant);
        gpa.free(self.exps);
        gpa.free(self.offsets);
        gpa.free(self.escapes);
    }
};

/// Where wave value (lane, i) sits in the row: i 0..3 is the lane's first step, 4..7 its second.
fn index(lane: usize, i: usize) usize {
    return lane * 4 + (i & 3) + (i >> 2) * 128;
}

fn exponent(w: u16) u8 {
    return @truncate(w >> 7);
}

const Window = struct { base: u8, outside: usize };

fn bestWindow(hist: *const [256]usize, total: usize, width: usize) Window {
    var inside: usize = 0;
    for (hist[0..width]) |c| inside += c;
    var best: Window = .{ .base = 0, .outside = total - inside };
    for (1..256 - width + 1) |b| {
        inside = inside - hist[b - 1] + hist[b + width - 1];
        if (total - inside < best.outside) best = .{ .base = @intCast(b), .outside = total - inside };
    }
    return best;
}

const max_threads = 24;

/// Runs `job.run(first_row, last_row, part)` over disjoint row ranges.
fn overRows(job: anytype, rows: usize) !void {
    const n = @min(@min(std.Thread.getCpuCount() catch 1, max_threads), rows);
    var threads: [max_threads]std.Thread = undefined;
    var started: usize = 0;
    defer for (threads[0..started]) |t| t.join();
    for (0..n) |i| {
        threads[i] = try std.Thread.spawn(.{}, @TypeOf(job.*).run, .{ job, rows * i / n, rows * (i + 1) / n, i });
        started += 1;
    }
}

const Count = struct {
    w: []const u16,
    k: usize,
    hist: [max_threads][256]usize = @splat(@splat(0)),
    fn run(self: *Count, lo: usize, hi: usize, part: usize) void {
        var h: [256]usize = @splat(0);
        for (self.w[lo * self.k .. hi * self.k]) |v| h[exponent(v)] += 1;
        self.hist[part] = h;
    }
};

const CountEscapes = struct {
    w: []const u16,
    k: usize,
    base: u8,
    width: u8,
    offsets: []u32,
    fn run(self: *CountEscapes, lo: usize, hi: usize, _: usize) void {
        for (lo * self.k / WAVE..hi * self.k / WAVE) |wave| {
            var c: u32 = 0;
            for (self.w[wave * WAVE ..][0..WAVE]) |v| c += @intFromBool(exponent(v) -% self.base >= self.width);
            self.offsets[wave] = c;
        }
    }
};

const Encode = struct {
    w: []const u16,
    k: usize,
    h: *Host,
    bad: std.atomic.Value(bool) = .init(false),
    fn run(self: *Encode, lo: usize, hi: usize, _: usize) void {
        const h = self.h;
        const esc = (@as(u32, 1) << h.bits) - 1;
        const step: usize = h.bits; // eight codes of `bits` bits are `bits` bytes
        for (lo * self.k / WAVE..hi * self.k / WAVE) |wave| {
            const src = self.w[wave * WAVE ..][0..WAVE];
            var at: usize = h.offsets[wave];
            for (0..LANES) |lane| {
                var codes: u32 = 0;
                for (0..8) |i| {
                    const v = src[index(lane, i)];
                    h.sign_mant[(wave * LANES + lane) * 8 + i] = @truncate((v >> 8 & 0x80) | (v & 0x7f));
                    const d: u32 = exponent(v) -% h.base;
                    const code = if (d >= esc) esc else d;
                    if (code == esc) {
                        h.escapes[at] = v;
                        at += 1;
                    }
                    codes |= code << @intCast(i * h.bits);
                }
                const le = std.mem.toBytes(std.mem.nativeToLittle(u32, codes));
                @memcpy(h.exps[(wave * LANES + lane) * step ..][0..step], le[0..step]);
            }
            var back: [WAVE]u16 = undefined;
            decodeWave(h, wave, &back);
            if (!std.mem.eql(u16, &back, src)) self.bad.store(true, .monotonic);
        }
    }
};

fn decodeWave(h: *const Host, wave: usize, out: *[WAVE]u16) void {
    const esc = (@as(u32, 1) << h.bits) - 1;
    const step: usize = h.bits;
    var at: usize = h.offsets[wave];
    for (0..LANES) |lane| {
        var le: [4]u8 = @splat(0);
        @memcpy(le[0..step], h.exps[(wave * LANES + lane) * step ..][0..step]);
        const codes = std.mem.readInt(u32, &le, .little);
        for (0..8) |i| {
            const code = codes >> @intCast(i * h.bits) & esc;
            const sm: u16 = h.sign_mant[(wave * LANES + lane) * 8 + i];
            if (code == esc) {
                out[index(lane, i)] = h.escapes[at];
                at += 1;
            } else out[index(lane, i)] = (sm & 0x80) << 8 | @as(u16, @intCast(code + h.base)) << 7 | (sm & 0x7f);
        }
    }
}

/// Largest share of values outside the window worth packing: past it the side list costs more than it saves.
fn maxOutside(bits: u5) f64 {
    return if (bits == 4) 0.02 else 0.07;
}

/// The most a packed copy of `values` weights holds: `encode` refuses a tensor with more than `maxOutside` in the side list.
pub fn bytesAtMost(values: u64, bits: u5) u64 {
    if (bits == INT8) return values + values / GROUP * 2 + 64 + @sizeOf(c_int);
    const outside: u64 = @intFromFloat(@ceil(maxOutside(bits) * @as(f64, @floatFromInt(values))));
    return values + values * bits / 8 + values / WAVE * 4 + 2 * @max(outside, 16) + @sizeOf(c_int);
}

/// Null when the tensor does not fit the codec. Every wave is decoded again and compared with its source.
fn encode(w: []const u16, k: usize, n: usize, bits: u5) !?Host {
    if (k == 0 or k % WAVE != 0 or n == 0 or w.len != k * n) return null;
    var count: Count = .{ .w = w, .k = k };
    try overRows(&count, n);
    var hist: [256]usize = @splat(0);
    for (count.hist) |part| for (&hist, part) |*a, b| {
        a.* += b;
    };
    const width = (@as(usize, 1) << bits) - 1;
    const win = bestWindow(&hist, w.len, width);
    if (@as(f64, @floatFromInt(win.outside)) > maxOutside(bits) * @as(f64, @floatFromInt(w.len))) return null;
    const waves = w.len / WAVE;
    var h: Host = .{ .bits = bits, .base = win.base, .sign_mant = &.{}, .exps = &.{}, .offsets = &.{}, .escapes = &.{} };
    errdefer h.deinit();
    h.sign_mant = try gpa.alloc(u8, w.len);
    h.exps = try gpa.alloc(u8, waves * LANES * bits);
    h.offsets = try gpa.alloc(u32, waves);
    // MLX binds an input under 8 elements as `constant`; the kernel reads a `device` pointer.
    h.escapes = try gpa.alloc(u16, @max(win.outside, 16));
    @memset(h.escapes, 0);
    var marks: CountEscapes = .{ .w = w, .k = k, .base = win.base, .width = @intCast(width), .offsets = h.offsets };
    try overRows(&marks, n);
    var total: u32 = 0;
    for (h.offsets) |*o| {
        const c = o.*;
        o.* = total;
        total += c;
    }
    var job: Encode = .{ .w = w, .k = k, .h = &h };
    try overRows(&job, n);
    if (job.bad.load(.monotonic)) return error.PackedWeightMismatch;
    return h;
}

fn bf16(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

const EncodeInt8 = struct {
    w: []const u16,
    k: usize,
    codes: []u8,
    scales: []u16,
    bad: std.atomic.Value(bool) = .init(false),
    fn run(self: *EncodeInt8, lo: usize, hi: usize, _: usize) void {
        for (lo * self.k / WAVE..hi * self.k / WAVE) |wave| {
            const src = self.w[wave * WAVE ..][0..WAVE];
            const scales = self.scales[wave * (WAVE / GROUP) ..][0 .. WAVE / GROUP];
            for (scales, 0..) |*scale, g| {
                var top: f32 = 0;
                for (src[g * GROUP ..][0..GROUP]) |v| {
                    if (!std.math.isFinite(bf16(v))) self.bad.store(true, .monotonic);
                    top = @max(top, @abs(bf16(v)));
                }
                // Rounded up, so the largest value still fits 127 steps.
                const bits: u32 = @bitCast(top / 127);
                scale.* = @intCast((bits + 0xffff) >> 16);
            }
            for (0..LANES) |lane| for (0..8) |i| {
                const at = index(lane, i);
                const scale = bf16(scales[at / GROUP]);
                const code = if (scale == 0) 0 else std.math.clamp(@round(bf16(src[at]) / scale), -127, 127);
                const byte: i8 = if (std.math.isNan(code)) 0 else @intFromFloat(code);
                self.codes[(wave * LANES + lane) * 8 + i] = @bitCast(byte);
            };
        }
    }
};

/// Null when a value is not finite. The side lists stay empty.
fn encodeInt8(w: []const u16, k: usize, n: usize) !?Host {
    if (k == 0 or k % WAVE != 0 or n == 0 or w.len != k * n) return null;
    var h: Host = .{ .bits = INT8, .base = 0, .sign_mant = &.{}, .exps = &.{}, .offsets = &.{}, .escapes = &.{} };
    errdefer h.deinit();
    h.sign_mant = try gpa.alloc(u8, w.len);
    const scales = try gpa.alloc(u16, w.len / GROUP);
    defer gpa.free(scales);
    // MLX binds an input under 8 elements as `constant`; the kernel reads `device` pointers.
    h.offsets = try gpa.alloc(u32, 8);
    @memset(h.offsets, 0);
    h.escapes = try gpa.alloc(u16, 16);
    @memset(h.escapes, 0);
    var job: EncodeInt8 = .{ .w = w, .k = k, .codes = h.sign_mant, .scales = scales };
    try overRows(&job, n);
    if (job.bad.load(.monotonic)) {
        h.deinit();
        return null;
    }
    h.exps = try gpa.dupe(u8, std.mem.sliceAsBytes(scales));
    return h;
}

fn upload(h: *const Host, k: c_int, n: c_int) !Packed {
    const lanes: c_int = @intCast(h.sign_mant.len / 8);
    var p: Packed = .{ .bits = h.bits, .k = k, .n = n };
    errdefer p.deinit();
    p.sign_mant = mlx.mlx_array_new_data(h.sign_mant.ptr, &.{ lanes, 2 }, 2, .uint32);
    p.exps = mlx.mlx_array_new_data(h.exps.ptr, &.{@intCast(h.exps.len)}, 1, .uint8);
    p.offsets = mlx.mlx_array_new_data(h.offsets.ptr, &.{@intCast(h.offsets.len)}, 1, .uint32);
    p.escapes = mlx.mlx_array_new_data(h.escapes.ptr, &.{@intCast(h.escapes.len)}, 1, .uint16);
    p.base = mlx.mlx_array_new_int(h.base);
    inline for (.{ p.sign_mant, p.exps, p.offsets, p.escapes, p.base }) |a| if (a.ctx == null) return error.OutOfMemory;
    return p;
}

/// Packs evaluated BF16 rows `[n, k]`, given as that array or as its `[k, n]` transposed view.
pub fn pack(w: Array, transposed: bool, bits: u5) !?Packed {
    if (w.ctx == null or mlx.mlx_array_dtype(w) != .bfloat16) return null;
    const sh = mlx.getShape(w);
    if (sh.len != 2) return null;
    const k = sh[if (transposed) 0 else 1];
    const n = sh[if (transposed) 1 else 0];
    // A threadgroup's simdgroups take 4 or 8 rows between them.
    if (@mod(k, WAVE) != 0 or @mod(n, 8) != 0) return null;
    const strides = mlx.arrayStridesIfAvailable(w) orelse return null;
    if (strides[if (transposed) 0 else 1] != 1 or strides[if (transposed) 1 else 0] != k) return null;
    const data = mlx.mlx_array_data_bfloat16(w) orelse return null;
    const values = data[0..mlx.mlx_array_size(w)];
    var h = (if (bits == INT8) try encodeInt8(values, @intCast(k), @intCast(n)) else try encode(values, @intCast(k), @intCast(n), bits)) orelse return null;
    defer h.deinit();
    return try upload(&h, k, n);
}

/// Widest step the plain F32 row kernels take.
pub const MAX_ROWS = 8;
/// Widest step the ALUs multiply: their work grows with every row, and past these the stored weights win.
pub const ALU_ROWS = 12;
/// Widest step any packed kernel is built for.
pub const WIDEST = 32;

const Key = struct { k: c_int, n: c_int, m: c_int, bits: c_int, x_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
var configs = @import("mlx_serve").mlx_kernel_cache.KernelCfgCache(Key, 1, 64){};
var kernel: ?mlx.mlx_fast_metal_kernel = null;
pub const source = @import("kernel_text.zig").source("plugins/nemochonk/kernels/packed_bf16_row.metal");
const header = "#define kernel kernel, max_total_threads_per_threadgroup(128)\n";

/// Dot products a simdgroup keeps for one input row: more of them hide the latency of long reads.
fn outputsPerSimd(k: c_int, n: c_int) c_int {
    const bytes = 2 * @as(i64, k) * n;
    if (k < 2048 or k > 16384 or bytes >= 256 << 20) return 1;
    if (n >= 8192 and k <= 8192) return 4;
    return if (n > 4096 or bytes >= 64 << 20) 2 else 1;
}

/// The matrix units take int8 weights as stored. The lossless forms would have to be unpacked for them first.
fn tiled(p: *const Packed) bool {
    return p.bits == INT8 and naxAvailable();
}

/// Widest step the row kernels take in a model packed at `bits`: as far as they beat the stored weights.
pub fn widest(bits: c_int) c_int {
    return if (bits == INT8 and naxAvailable()) WIDEST else ALU_ROWS;
}

/// `x` `[m, k]` times the packed rows, rounded once to `out_dt`. Null for a step past `widest`, or where no kernel can run.
pub fn forward(sc: *Scope, p: *const Packed, x: Array, out_dt: mlx.mlx_dtype) !?Array {
    if (!p.ready() or !mlx.metalKernelsAvailable() or !mlx.streamIsGpu(sc.s)) return null;
    const sh = mlx.getShape(x);
    if (sh.len != 2 or sh[0] < 1 or sh[0] > widest(p.bits) or sh[1] != p.k) return null;
    // At every width, so a row's bits stay the same whoever shares its step.
    if (tiled(p) and mlx.mlx_array_dtype(x) == .bfloat16) return try onTiles(sc, p, x, out_dt, PARTS);
    return try onAlus(sc, p, x, out_dt);
}

/// The bits of `kernels.lmHeadBf16F32` (`INT8`: of the same sum over the rounded weights). A row's bits never depend on the rows beside it.
fn onAlus(sc: *Scope, p: *const Packed, x: Array, out_dt: mlx.mlx_dtype) !Array {
    const sh = mlx.getShape(x);
    if (kernel == null) kernel = try kernels.compileKernelEx("nemochonk_packed_bf16_row", &.{ "x", "sign_mant", "exps", "offsets", "escapes", "e_base" }, &.{"out"}, source, header, true);
    const x_dt = mlx.mlx_array_dtype(x);
    const m = sh[0];
    const key: Key = .{ .k = p.k, .n = p.n, .m = m, .bits = p.bits, .x_dt = x_dt, .out_dt = out_dt };
    const cfg = configs.get(key) orelse blk: {
        // Several input rows already share each weight read, so one output per simdgroup is enough.
        const rows = if (m == 1) outputsPerSimd(p.k, p.n) else 1;
        const simdgroups: c_int = if (rows == 4) 2 else 4;
        const c = try kernels.newCfg(
            &.{ .{ .name = "K", .v = p.k }, .{ .name = "N", .v = p.n }, .{ .name = "M", .v = m }, .{ .name = "ROWS", .v = rows }, .{ .name = "BITS", .v = p.bits } },
            &.{.{ .shape = &.{ m, p.n }, .dt = out_dt }},
            .{ 32 * simdgroups, @divExact(p.n, rows * simdgroups), 1 },
            .{ 32 * simdgroups, 1, 1 },
            null,
        );
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OT", out_dt));
        configs.put(key, .{c});
        break :blk [1]mlx.mlx_fast_metal_kernel_config{c};
    };
    var out: [1]Array = undefined;
    try kernels.run(sc, kernel.?, cfg[0], &.{ x, p.sign_mant, p.exps, p.offsets, p.escapes, p.base }, &out);
    return out[0];
}

/// Outputs of a threadgroup of `dense_tile.metal`, and the most simdgroups that split its K.
const TILE = 16;
const PARTS = 8;
const TileKey = struct { k: c_int, n: c_int, m: c_int, bytes: bool, parts: c_int, out_dt: mlx.mlx_dtype };
var tile_configs = @import("mlx_serve").mlx_kernel_cache.KernelCfgCache(TileKey, 1, 64){};
var tile_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// The `INT8` product on the matrix units. They sum in another order than the ALUs, so the last bits differ from `onAlus`.
fn onTiles(sc: *Scope, p: *const Packed, x: Array, out_dt: mlx.mlx_dtype, parts: c_int) !Array {
    return tiles(sc, x, p.sign_mant, p.exps, p.k, p.n, out_dt, parts);
}

/// BF16 `x` `[m, k]`, m up to `WIDEST`, times stored BF16 rows `w` `[n, k]`, summed in F32 on the matrix units. Null where they are missing
/// or the shape does not fit.
pub fn stored(sc: *Scope, x: Array, w: Array, out_dt: mlx.mlx_dtype) !?Array {
    const sh = mlx.getShape(x);
    const wsh = mlx.getShape(w);
    if (!mlx.metalKernelsAvailable() or !mlx.streamIsGpu(sc.s) or !naxAvailable()) return null;
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .bfloat16) return null;
    if (sh.len != 2 or wsh.len != 2 or sh[0] < 1 or sh[0] > WIDEST or sh[1] != wsh[1] or @mod(wsh[1], WAVE) != 0 or @mod(wsh[0], 8) != 0) return null;
    return try tiles(sc, x, w, null, wsh[1], wsh[0], out_dt, PARTS);
}

/// `scales` null: `w` is BF16.
fn tiles(sc: *Scope, x: Array, w: Array, scales: ?Array, k: c_int, n: c_int, out_dt: mlx.mlx_dtype, most: c_int) !Array {
    const source_of = @import("kernel_text.zig").source;
    if (tile_kernel == null) tile_kernel = try kernels.compileKernelEx("nemochonk_dense_tile", &.{ "x", "w", "scales" }, &.{"out"}, source_of("plugins/nemochonk/kernels/dense_tile.metal"), source_of("kernels/common/mpp_tensor_ops.metal"), true);
    const m = mlx.getShape(x)[0];
    const parts = @min(most, @divExact(k, WAVE));
    const key: TileKey = .{ .k = k, .n = n, .m = m, .bytes = scales != null, .parts = parts, .out_dt = out_dt };
    const cfg = tile_configs.get(key) orelse blk: {
        const c = try kernels.newCfg(
            &.{ .{ .name = "K", .v = k }, .{ .name = "N", .v = n }, .{ .name = "M", .v = m }, .{ .name = "PARTS", .v = parts } },
            &.{.{ .shape = &.{ m, n }, .dt = out_dt }},
            .{ 32 * parts, @divTrunc(n + TILE - 1, TILE), 1 },
            .{ 32 * parts, 1, 1 },
            null,
        );
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OT", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(c, "BYTES", scales != null));
        tile_configs.put(key, .{c});
        break :blk [1]mlx.mlx_fast_metal_kernel_config{c};
    };
    var out: [1]Array = undefined;
    // BF16 weights have no scales: the kernel gets a second view of them and reads nothing through it.
    try kernels.run(sc, tile_kernel.?, cfg[0], &.{ x, w, scales orelse w }, &out);
    return out[0];
}

const testing = std.testing;

/// Weights as Flash stores them: exponents crowd below 1/16, with a few far outside every window.
/// Those stop at 2^64, so a row's sum stays finite.
fn sampleWeights(rng: std.Random, w: []u16, outside: f32) void {
    for (w) |*v| {
        const sm = rng.int(u16) & 0x807f;
        const e: u16 = if (rng.float(f32) < outside) rng.uintLessThan(u16, 192) else 114 + rng.uintLessThan(u16, 7);
        v.* = sm | e << 7;
    }
}

test "nemochonk packed BF16: both codecs give every bit back, and hostile tensors stay raw" {
    var prng = std.Random.DefaultPrng.init(1221);
    const k = 1536;
    const n = 48;
    const w = try testing.allocator.alloc(u16, k * n);
    defer testing.allocator.free(w);
    for ([_]u5{ 3, 4 }) |bits| {
        sampleWeights(prng.random(), w, 0.01);
        // Signed zeros, subnormals, infinities and NaN payloads all take the side list or the window unchanged.
        w[0..8].* = .{ 0, 0x8000, 1, 0x807f, 0x7f80, 0xff80, 0x7fc1, 0xffff };
        var h = (try encode(w, k, n, bits)) orelse return error.NotPacked;
        defer h.deinit();
        const packed_bytes = h.sign_mant.len + h.exps.len + h.offsets.len * 4 + h.escapes.len * 2;
        try testing.expect(packed_bytes * 100 < w.len * 2 * 80);
        try testing.expect(packed_bytes + @sizeOf(c_int) <= bytesAtMost(w.len, bits));
        for (0..w.len / WAVE) |wave| {
            var back: [WAVE]u16 = undefined;
            decodeWave(&h, wave, &back);
            try testing.expectEqualSlices(u16, w[wave * WAVE ..][0..WAVE], &back);
        }
        sampleWeights(prng.random(), w, 0.3);
        try testing.expect(try encode(w, k, n, bits) == null);
    }
}

test "nemochonk packed int8: each value is within half a step of its group's scale, and a hostile tensor stays raw" {
    var prng = std.Random.DefaultPrng.init(88);
    const k = 1536;
    const n = 48;
    const w = try testing.allocator.alloc(u16, k * n);
    defer testing.allocator.free(w);
    sampleWeights(prng.random(), w, 0);
    @memset(w[GROUP .. 2 * GROUP], 0x8000); // a group of zeros
    var h = (try encodeInt8(w, k, n)) orelse return error.NotPacked;
    defer h.deinit();
    try testing.expect(h.sign_mant.len + h.exps.len + h.offsets.len * 4 + h.escapes.len * 2 + @sizeOf(c_int) <= bytesAtMost(w.len, INT8));
    for (0..w.len / WAVE) |wave| for (0..LANES) |lane| for (0..8) |i| {
        const at = wave * WAVE + index(lane, i);
        const scale = bf16(std.mem.readInt(u16, h.exps[at / GROUP * 2 ..][0..2], .little));
        const code: i8 = @bitCast(h.sign_mant[(wave * LANES + lane) * 8 + i]);
        try testing.expect(@abs(@as(f32, @floatFromInt(code)) * scale - bf16(w[at])) <= scale * 0.5001);
        var top: f32 = 0;
        for (w[at / GROUP * GROUP ..][0..GROUP]) |v| top = @max(top, @abs(bf16(v)));
        try testing.expect(scale * 127 >= top and scale * 127 <= top * 1.01);
    };
    w[70] = 0x7f80;
    try testing.expect(try encodeInt8(w, k, n) == null);
}

test "nemochonk packed int8: a row's bits do not depend on its neighbours and match the rounded weights' product" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var prng = std.Random.DefaultPrng.init(513);
    const expectBitEqual = @import("mlx_serve").mlx_ops.expectBitEqual;
    for ([_][2]c_int{ .{ 5632, 15440 }, .{ 1280, 5632 }, .{ 5632, 1536 }, .{ 4096, 5632 }, .{ 5632, 4744 }, .{ 256, 64 } }) |d| {
        const k, const n = d;
        errdefer std.debug.print("K={d} N={d}\n", .{ k, n });
        const host = try testing.allocator.alloc(u16, @intCast(k * n));
        defer testing.allocator.free(host);
        sampleWeights(prng.random(), host, 0);
        var sc = Scope.init(testing.allocator, s);
        defer sc.deinit();
        const wt = try sc.transpose(try sc.keep(mlx.mlx_array_new_data(host.ptr, &.{ n, k }, 2, .bfloat16)), &.{ 1, 0 });
        try mlx.check(mlx.mlx_array_eval(wt));
        var p = (try pack(wt, true, INT8)) orelse return error.NotPacked;
        defer p.deinit();
        const rounded = try testing.allocator.alloc(f32, host.len);
        defer testing.allocator.free(rounded);
        const codes: [*]const i8 = @ptrCast(mlx.mlx_array_data_uint32(p.sign_mant).?);
        const scales: [*]const u8 = mlx.mlx_array_data_uint8(p.exps).?;
        for (0..host.len / WAVE) |wave| for (0..LANES) |lane| for (0..8) |i| {
            const at = wave * WAVE + index(lane, i);
            rounded[at] = @as(f32, @floatFromInt(codes[(wave * LANES + lane) * 8 + i])) * bf16(std.mem.readInt(u16, scales[at / GROUP * 2 ..][0..2], .little));
        };
        const parity = @import("mlx_serve").testing.parity;
        const x8 = try sc.keep(try parity.testRandWeightBf16(prng.random(), &.{ 8, k }, s));
        const x32 = try sc.concat(&.{ x8, try sc.mulLike(x8, -0.5), try sc.mulLike(x8, 2), try sc.mulLike(x8, 0.25) }, 0);
        const x = try parity.hostF32(try sc.astype(x8, .float32));
        const width: usize = @intCast(k);
        const outs: usize = @intCast(n);
        for ([_]bool{ false, true }) |on_tiles| {
            if (on_tiles and !naxAvailable()) continue;
            errdefer std.debug.print("tiles={}\n", .{on_tiles});
            const rows: c_int = if (on_tiles) WIDEST else 8;
            const all = if (on_tiles) (try forward(&sc, &p, x32, .float32)) orelse return error.NotDispatched else try onAlus(&sc, &p, x8, .float32);
            // On the host in F64: MLX's F32 matmul on NAX rounds more than these kernels.
            const y = try parity.hostF32(all);
            for (0..400) |_| {
                const m = prng.random().uintLessThan(usize, 8);
                const out = prng.random().uintLessThan(usize, outs);
                var sum: f64 = 0;
                var size: f64 = 0;
                for (x[m * width ..][0..width], rounded[out * width ..][0..width]) |xv, wv| {
                    const term = @as(f64, xv) * wv;
                    sum += term;
                    size += @abs(term);
                }
                try testing.expectApproxEqAbs(sum, y[m * outs + out], size * 1e-5);
            }
            for ([_]c_int{ 1, 2, 4, 13, 16, 17, 24 }) |m| for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |dt| {
                if (m > rows) continue;
                const part = try sc.slice(x32, 0, 0, m);
                const got = if (on_tiles) (try forward(&sc, &p, part, dt)) orelse return error.NotDispatched else try onAlus(&sc, &p, part, dt);
                try expectBitEqual(got, try sc.astype(try sc.slice(all, 0, 0, m), dt));
            };
            // The later rows are the first eight times powers of two, so their bits show a row's place does not matter.
            if (on_tiles) for ([_]f32{ -0.5, 2, 0.25 }, 1..) |by, at| {
                const first: c_int = @intCast(8 * at);
                try expectBitEqual(try sc.slice(all, 0, first, first + 8), try sc.mulS(try sc.slice(all, 0, 0, 8), by));
            };
        }
    }
}

test "nemochonk packed BF16: rows match the plain F32 kernel bit for bit on Metal, alone or together" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var prng = std.Random.DefaultPrng.init(512);
    const expectBitEqual = @import("mlx_serve").mlx_ops.expectBitEqual;
    // Flash pair shapes: GDP in and out, shared w2, latent down and up, and a wide slice.
    for ([_][2]c_int{ .{ 5632, 15440 }, .{ 1280, 5632 }, .{ 3584, 5632 }, .{ 5632, 1536 }, .{ 1536, 5632 }, .{ 4096, 5632 }, .{ 5632, 4744 } }) |d| {
        const k, const n = d;
        const host = try testing.allocator.alloc(u16, @intCast(k * n));
        defer testing.allocator.free(host);
        for ([_]f32{ 0, 0.0005, 0.015 }) |outside| {
            sampleWeights(prng.random(), host, outside);
            var sc = Scope.init(testing.allocator, s);
            defer sc.deinit();
            const w = try sc.keep(mlx.mlx_array_new_data(host.ptr, &.{ n, k }, 2, .bfloat16));
            const wt = try sc.transpose(w, &.{ 1, 0 });
            try mlx.check(mlx.mlx_array_eval(wt));
            const wide = try sc.keep(try @import("mlx_serve").testing.parity.testRandWeightBf16(prng.random(), &.{ WIDEST, k }, s));
            const plain = try kernels.lmHeadBf16F32(&sc, wide, w);
            for ([_]u5{ 3, 4 }) |bits| {
                errdefer std.debug.print("K={d} N={d} bits={d} outside={d}\n", .{ k, n, bits, outside });
                var p = (try pack(wt, true, bits)) orelse return error.NotPacked;
                defer p.deinit();
                for ([_]c_int{ 1, 2, 4, 8, 9, 16, 24, 32 }) |m| {
                    const x = try sc.slice(wide, 0, WIDEST - m, WIDEST);
                    const want = try sc.slice(plain, 0, WIDEST - m, WIDEST);
                    try expectBitEqual(try onAlus(&sc, &p, x, .float32), want);
                    try expectBitEqual(try onAlus(&sc, &p, x, .bfloat16), try sc.astype(want, .bfloat16));
                }
            }
        }
    }
}

test "nemochonk packed tiles: a few rows by stored BF16 weights are within rounding of the F64 sum, wherever a row lies" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable() or !naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var prng = std.Random.DefaultPrng.init(514);
    const parity = @import("mlx_serve").testing.parity;
    const expectBitEqual = @import("mlx_serve").mlx_ops.expectBitEqual;
    // The router, a rank's half of a projection, and one whose last threadgroup is half full.
    for ([_][2]c_int{ .{ 5632, 512 }, .{ 1280, 5632 }, .{ 5632, 4744 }, .{ 256, 64 } }) |d| {
        const k, const n = d;
        errdefer std.debug.print("K={d} N={d}\n", .{ k, n });
        var sc = Scope.init(testing.allocator, s);
        defer sc.deinit();
        const w = try sc.keep(try parity.testRandWeightBf16(prng.random(), &.{ n, k }, s));
        const x16 = try sc.keep(try parity.testRandWeightBf16(prng.random(), &.{ 16, k }, s));
        const x32 = try sc.concat(&.{ x16, try sc.mulLike(x16, -2) }, 0);
        const all = (try stored(&sc, x32, w, .float32)) orelse return error.NotDispatched;
        try expectBitEqual(try sc.slice(all, 0, 16, 32), try sc.mulS(try sc.slice(all, 0, 0, 16), -2));
        for ([_]c_int{ 1, 9, 16, 17 }) |m| try expectBitEqual((try stored(&sc, try sc.slice(x32, 0, 0, m), w, .float32)) orelse return error.NotDispatched, try sc.slice(all, 0, 0, m));
        const x = try parity.hostF32(try sc.astype(x16, .float32));
        const wf = try parity.hostF32(try sc.astype(w, .float32));
        const y = try parity.hostF32(all);
        const width: usize = @intCast(k);
        for (0..400) |_| {
            const m = prng.random().uintLessThan(usize, 16);
            const out = prng.random().uintLessThan(usize, @intCast(n));
            var sum: f64 = 0;
            var size: f64 = 0;
            for (x[m * width ..][0..width], wf[out * width ..][0..width]) |xv, wv| {
                const term = @as(f64, xv) * wv;
                sum += term;
                size += @abs(term);
            }
            try testing.expectApproxEqAbs(sum, y[m * @as(usize, @intCast(n)) + out], size * 1e-5);
        }
    }
}

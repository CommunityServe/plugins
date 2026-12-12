//! RoPE variants the model uses, matching the LeanZero reference:
//! - HCA and the compressor: DeepSeek-V4 YaRN (`DeepseekV4RoPE`) at `compress_rope_theta`, with the YaRN ramp
//!   over `rope_scaling`, `freq_scale = compress_ratio` for the compressor, and interleaved pairs.
//! - DSA and the indexer: plain RoPE at `rope_theta` (DSA interleaved, indexer NeoX).

const std = @import("std");
const c = @import("mlx_c");
const ops = @import("ops.zig");
const A = c.mlx_array;

pub const Kind = enum { plain, yarn };
pub const Yarn = struct { factor: f32, orig_max: u32, beta_fast: f32, beta_slow: f32 };

pub const Rope = struct {
    kind: Kind,
    head_dim: c_int,
    dims: c_int,
    traditional: bool,
    base: f32,
    freq_scale: u32,
    freqs_fwd: A,
    freqs_inv: A,

    /// `head_dim` is the last dimension of the tensors it rotates; `dims` the rotary width.
    pub fn init(
        base: f32,
        dims: u32,
        head_dim: u32,
        traditional: bool,
        yarn: ?Yarn,
        freq_scale: u32,
        stream: c.mlx_stream,
    ) !Rope {
        const half = head_dim / 2;
        const fwd = try std.heap.c_allocator.alloc(f32, half);
        defer std.heap.c_allocator.free(fwd);
        const inv = try std.heap.c_allocator.alloc(f32, half);
        defer std.heap.c_allocator.free(inv);
        fill(base, dims, head_dim, yarn, freq_scale, false, fwd);
        fill(base, dims, head_dim, yarn, freq_scale, true, inv);
        const shape = [_]c_int{@intCast(half)};
        const f = c.mlx_array_new_data(fwd.ptr, &shape, 1, c.MLX_FLOAT32);
        const i = c.mlx_array_new_data(inv.ptr, &shape, 1, c.MLX_FLOAT32);
        _ = stream;
        return .{
            .kind = if (yarn != null) .yarn else .plain,
            .head_dim = @intCast(head_dim),
            .dims = @intCast(dims),
            .traditional = traditional,
            .base = base,
            .freq_scale = freq_scale,
            .freqs_fwd = f,
            .freqs_inv = i,
        };
    }

    pub fn deinit(self: *Rope) void {
        _ = c.mlx_array_free(self.freqs_fwd);
        _ = c.mlx_array_free(self.freqs_inv);
    }

    pub fn apply(g: *ops.Graph, self: *const Rope, x: A, offset: c_int, inverse: bool) !A {
        const off = if (self.freq_scale != 1) @divTrunc(offset, @as(c_int, @intCast(self.freq_scale))) else offset;
        const base: c.mlx_optional_float = if (self.kind == .plain) .{ .value = self.base, .has_value = true } else .{ .has_value = false };
        const freqs = if (self.kind == .plain) A{ .ctx = null } else if (inverse) self.freqs_inv else self.freqs_fwd;
        return g.op(c.mlx_fast_rope, .{ x, self.head_dim, self.traditional, base, 1.0, off, freqs });
    }
};

/// `out[j]` is the frequency (the inverse of the per-pair angular step) for pair `j`, with `inf` on the
/// non-rotary prefix channels that head_dim beyond dims adds.
fn fill(base: f32, dims: u32, head_dim: u32, yarn: ?Yarn, freq_scale: u32, inverse: bool, out: []f32) void {
    const b: f64 = base;
    const d: f64 = @floatFromInt(dims);
    var buf: [4096]f64 = undefined;
    const inv_freq = buf[0 .. dims / 2];
    for (inv_freq, 0..) |*v, j| {
        const e: f64 = @as(f64, @floatFromInt(2 * j)) / d;
        v.* = 1.0 / std.math.pow(f64, b, e);
    }
    if (yarn) |y| if (y.orig_max != 0) {
        const orig: f64 = @floatFromInt(y.orig_max);
        const corr = struct {
            fn f(base_: f64, dims_: f64, orig_: f64, n: f64) f64 {
                return dims_ * @log(orig_ / (n * 2.0 * std.math.pi)) / (2.0 * @log(base_));
            }
        }.f;
        const low_f = @floor(corr(b, d, orig, y.beta_fast));
        const high_f = @ceil(corr(b, d, orig, y.beta_slow));
        const low: f64 = @max(low_f, 0);
        const high: f64 = @min(high_f, d - 1);
        const hi = if (low == high) high + 0.001 else high;
        const factor: f64 = y.factor;
        for (inv_freq, 0..) |*v, j| {
            const ramp = (@as(f64, @floatFromInt(j)) - low) / (hi - low);
            const smooth = 1.0 - std.math.clamp(ramp, 0.0, 1.0);
            v.* = v.* / factor * (1.0 - smooth) + v.* * smooth;
        }
    };
    const nope_pairs = (head_dim - dims) / 2;
    for (out, 0..) |*o, j| {
        if (j < nope_pairs) {
            o.* = std.math.inf(f32);
            continue;
        }
        var f: f32 = @floatCast(1.0 / inv_freq[j - nope_pairs]);
        if (freq_scale != 1) f /= @floatFromInt(freq_scale);
        o.* = if (inverse) -f else f;
    }
}

test "rope freqs: YaRN leaves the low-frequency tail unsmoothed and the plain form is the pure geometric ramp" {
    var plain: [8]f32 = undefined;
    fill(10000, 8, 8, null, 1, false, &plain);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), plain[0], 1e-6);
    try std.testing.expect(plain[7] < plain[0]);
    var prefixed: [16]f32 = undefined;
    fill(160000, 8, 16, .{ .factor = 16, .orig_max = 65536, .beta_fast = 32, .beta_slow = 1 }, 128, false, &prefixed);
    try std.testing.expect(std.math.isInf(prefixed[0]));
    try std.testing.expect(std.math.isFinite(prefixed[15]));
}

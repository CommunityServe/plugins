//! Qwen3.5/3.6 (Qwen3-VL) vision tower + preprocessing math for mlx-serve.
//!
//! Mirrors mlx-vlm `qwen3_vl/vision.py` (the ViT) and `qwen3_vl/processing_qwen3_vl.py`
//! (`_smart_resize_image`). This file currently holds the pure preprocessing math
//! (`smartResizeImage`); the MLX ViT encoder (`QwenVision`) lands alongside it and
//! is dispatched from `vision.VisionEncoder` when `config.qwen_vision` is set.
//!
//! Image tokens per image = `(grid_h/merge) * (grid_w/merge)` where
//! `grid_h = resized_H/patch`, `grid_w = resized_W/patch` — a DYNAMIC count, unlike
//! Gemma 4's fixed 280.

const std = @import("std");

/// Qwen3VLImageProcessor fallbacks (processing_qwen3_vl.py:96-98). Checkpoint
/// processor metadata overrides these when present.
pub const FACTOR: u32 = 32; // patch_size(16) * merge_size(2)
pub const MIN_PIXELS: u32 = 56 * 56; // 3136
pub const MAX_PIXELS: u32 = 14 * 14 * 4 * 1280; // 1003520

pub const Resized = struct { h: u32, w: u32 };

/// Engine ceiling on the image area, whatever the checkpoint's processor
/// declares. Qwen3.8 packs ship `longest_edge: 16777216` (16.7 Mpx); the
/// reference survives that behind flash attention, while our ViT
/// MATERIALIZES the full bidirectional score matrix per layer — a 5100x3300
/// photo became 65k patches and an uncatchable Metal OOM (live, 26.8.9).
/// 1536x1536: ~9.2k patches, ~2.7 GB of bf16 scores per layer at 16 heads;
/// a 1920x1080 screenshot is barely touched (2.07 -> 2.36 Mpx cap).
pub const ENGINE_MAX_PIXELS: u32 = 1536 * 1536;

pub const PixelBounds = struct { min: u32, max: u32, clamped: bool };

/// The bounds the resize actually uses: the checkpoint's when sane, the
/// processor defaults otherwise, and never above ENGINE_MAX_PIXELS.
pub fn effectivePixelBounds(cfg_min: u32, cfg_max: u32) PixelBounds {
    const min = if (cfg_min > 0) cfg_min else MIN_PIXELS;
    const declared = if (cfg_max >= min) cfg_max else @max(MAX_PIXELS, min);
    const max = @max(min, @min(declared, ENGINE_MAX_PIXELS));
    return .{ .min = min, .max = max, .clamped = max < declared };
}

/// Python `round()` is round-half-to-EVEN (banker's rounding); Zig's
/// `std.math.round` is round-half-away-from-zero. `_smart_resize_image` uses the
/// Python builtin, so we must match it for byte-faithful grids. Inputs here are
/// always positive (image dimensions / factor).
pub fn roundHalfEven(x: f64) f64 {
    const fl = std.math.floor(x);
    const frac = x - fl;
    if (frac < 0.5) return fl;
    if (frac > 0.5) return fl + 1.0;
    // Exactly .5 → choose the even neighbour.
    return if (@mod(fl, 2.0) == 0.0) fl else fl + 1.0;
}

/// Faithful port of `_smart_resize_image` (processing_qwen3_vl.py:93-116): snap
/// each side to a multiple of `factor`, then rescale into [min_pixels, max_pixels]
/// preserving aspect ratio. Returns the resized (H, W) in pixels.
pub fn smartResizeImage(height: u32, width: u32, factor: u32, min_pixels: u32, max_pixels: u32) Resized {
    const fh: f64 = @floatFromInt(height);
    const fw: f64 = @floatFromInt(width);
    const ff: f64 = @floatFromInt(factor);
    const fmin: f64 = @floatFromInt(min_pixels);
    const fmax: f64 = @floatFromInt(max_pixels);

    var h_bar = roundHalfEven(fh / ff) * ff;
    var w_bar = roundHalfEven(fw / ff) * ff;
    if (h_bar * w_bar > fmax) {
        const beta = @sqrt((fh * fw) / fmax);
        h_bar = @max(ff, std.math.floor(fh / beta / ff) * ff);
        w_bar = @max(ff, std.math.floor(fw / beta / ff) * ff);
    } else if (h_bar * w_bar < fmin) {
        const beta = @sqrt(fmin / (fh * fw));
        h_bar = std.math.ceil(fh * beta / ff) * ff;
        w_bar = std.math.ceil(fw * beta / ff) * ff;
    }
    return .{ .h = @intFromFloat(h_bar), .w = @intFromFloat(w_bar) };
}

/// Convenience wrapper using the Qwen3VL processor defaults.
pub fn smartResizeDefault(height: u32, width: u32) Resized {
    return smartResizeImage(height, width, FACTOR, MIN_PIXELS, MAX_PIXELS);
}

/// Resampling kernels, matching Pillow's. Qwen's processor asks for BICUBIC,
/// Muse-Glimmer's for LANCZOS.
pub const Filter = enum {
    bilinear,
    bicubic,
    lanczos,

    fn support(self: Filter) f64 {
        return switch (self) {
            .bilinear => 1.0,
            .bicubic => 2.0,
            .lanczos => 3.0,
        };
    }

    /// Triangle / Keys bicubic (a = -0.5) / Lanczos-3.
    fn weight(self: Filter, distance: f64) f64 {
        const x = @abs(distance);
        switch (self) {
            .bilinear => return if (x < 1.0) 1.0 - x else 0.0,
            .bicubic => {
                if (x <= 1.0) return (1.5 * x - 2.5) * x * x + 1.0;
                if (x < 2.0) return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
                return 0.0;
            },
            .lanczos => {
                if (x >= 3.0) return 0.0;
                return sinc(x) * sinc(x / 3.0);
            },
        }
    }
};

fn sinc(x: f64) f64 {
    if (x == 0.0) return 1.0;
    const t = x * std.math.pi;
    return @sin(t) / t;
}

const RESAMPLE_PRECISION_BITS: u6 = 22;
const RESAMPLE_PRECISION_SCALE: f64 = @floatFromInt(@as(i64, 1) << RESAMPLE_PRECISION_BITS);
const RESAMPLE_ROUNDING_BIAS: i64 = @as(i64, 1) << (RESAMPLE_PRECISION_BITS - 1);

const ResampleBound = struct {
    start: usize,
    len: usize,
};

const ResampleCoefficients = struct {
    bounds: []ResampleBound,
    weights: []i32,
    kernel_size: usize,

    fn deinit(self: *ResampleCoefficients, allocator: std.mem.Allocator) void {
        allocator.free(self.weights);
        allocator.free(self.bounds);
        self.* = undefined;
    }
};

/// Precompute one separable Pillow-style resize axis. Downscaling widens the
/// filter footprint by `input_len / output_len`; this anti-aliasing step is the
/// material difference between Image.resize(BICUBIC) and a fixed 4-tap sampler.
/// Separable-axis geometry, shared by every consumer of this filter so the
/// fixed-point image path and the float matrix path cannot drift apart.
const AxisGeometry = struct {
    scale: f64,
    support: f64,
    inverse_filter_scale: f64,

    fn init(input_len: usize, output_len: usize, filter: Filter) AxisGeometry {
        const scale = @as(f64, @floatFromInt(input_len)) / @as(f64, @floatFromInt(output_len));
        const filter_scale = @max(scale, 1.0);
        return .{
            .scale = scale,
            .support = filter.support() * filter_scale,
            .inverse_filter_scale = 1.0 / filter_scale,
        };
    }

    fn kernelSize(self: AxisGeometry) usize {
        return @intFromFloat(@ceil(self.support) * 2.0 + 1.0);
    }

    /// The clipped input window contributing to one output coordinate, plus its
    /// filter center. Pillow's half-pixel convention throughout.
    fn window(self: AxisGeometry, output_index: usize, input_len: usize) !struct { start: usize, count: usize, center: f64 } {
        const center = (@as(f64, @floatFromInt(output_index)) + 0.5) * self.scale;
        const raw_start: i64 = @intFromFloat(center - self.support + 0.5);
        const raw_end: i64 = @intFromFloat(center + self.support + 0.5);
        const start = if (raw_start <= 0) 0 else @min(@as(usize, @intCast(raw_start)), input_len);
        const end = if (raw_end <= 0) 0 else @min(@as(usize, @intCast(raw_end)), input_len);
        if (end <= start) return error.InvalidResampleCoefficients;
        return .{ .start = start, .count = end - start, .center = center };
    }

    /// Normalized (sum == 1) tap weights for one output coordinate.
    fn taps(self: AxisGeometry, dst: []f64, start: usize, center: f64, filter: Filter) !void {
        var total: f64 = 0.0;
        for (dst, 0..) |*w, i| {
            const source_center = @as(f64, @floatFromInt(start + i)) + 0.5;
            w.* = filter.weight((source_center - center) * self.inverse_filter_scale);
            total += w.*;
        }
        if (total == 0.0) return error.InvalidResampleCoefficients;
        for (dst) |*w| w.* /= total;
    }
};

fn buildResampleCoefficients(
    allocator: std.mem.Allocator,
    input_len: usize,
    output_len: usize,
    filter: Filter,
) !ResampleCoefficients {
    if (input_len == 0 or output_len == 0) return error.InvalidImageDimensions;

    const geo = AxisGeometry.init(input_len, output_len, filter);
    const kernel_size = geo.kernelSize();
    const weights_len = try std.math.mul(usize, output_len, kernel_size);

    const bounds = try allocator.alloc(ResampleBound, output_len);
    errdefer allocator.free(bounds);
    const weights = try allocator.alloc(i32, weights_len);
    errdefer allocator.free(weights);

    const taps = try allocator.alloc(f64, kernel_size);
    defer allocator.free(taps);

    for (0..output_len) |output_index| {
        const win = try geo.window(output_index, input_len);
        try geo.taps(taps[0..win.count], win.start, win.center, filter);

        // Pillow converts each normalized coefficient to signed 22-bit fixed
        // point before applying it to uint8 image rows.
        const row = weights[output_index * kernel_size ..][0..win.count];
        for (row, taps[0..win.count]) |*weight, value| {
            const scaled = value * RESAMPLE_PRECISION_SCALE;
            weight.* = @intFromFloat(if (scaled < 0.0) scaled - 0.5 else scaled + 0.5);
        }
        bounds[output_index] = .{ .start = win.start, .len = win.count };
    }

    return .{ .bounds = bounds, .weights = weights, .kernel_size = kernel_size };
}

/// Dense `[output_len, input_len]` row-major resample matrix in f32, so an
/// axis can be resampled by a matmul instead of a gather. Same taps as the
/// image path — including the anti-aliasing footprint widening on downscale,
/// which is what makes this equal to torch's `interpolate(..., antialias=True)`
/// and unequal to a fixed 2-tap bilinear.
pub fn resampleWeightMatrix(
    allocator: std.mem.Allocator,
    dst: []f32,
    input_len: usize,
    output_len: usize,
    filter: Filter,
) !void {
    if (input_len == 0 or output_len == 0) return error.InvalidImageDimensions;
    std.debug.assert(dst.len == output_len * input_len);
    @memset(dst, 0);

    const geo = AxisGeometry.init(input_len, output_len, filter);
    const taps = try allocator.alloc(f64, geo.kernelSize());
    defer allocator.free(taps);

    for (0..output_len) |output_index| {
        const win = try geo.window(output_index, input_len);
        try geo.taps(taps[0..win.count], win.start, win.center, filter);
        const row = dst[output_index * input_len ..][0..input_len];
        for (taps[0..win.count], 0..) |value, i| row[win.start + i] = @floatCast(value);
    }
}

/// Torch's antialiased bicubic resize keeps both passes in float32, including
/// overshoot outside [0,255]. RADIO normalizes this result without a u8 boundary.
pub fn resizeRgbBicubicFloatChw(
    allocator: std.mem.Allocator,
    dst: []f32,
    rgb: []const u8,
    source_h: u32,
    source_w: u32,
    target_h: u32,
    target_w: u32,
) !void {
    if (source_h == 0 or source_w == 0 or target_h == 0 or target_w == 0) return error.InvalidImageDimensions;
    const plane: usize = @as(usize, target_h) * target_w;
    if (rgb.len != @as(usize, source_h) * source_w * 3 or dst.len != plane * 3) return error.InvalidImageBuffer;
    const intermediate = try allocator.alloc(f32, @as(usize, source_h) * target_w * 3);
    defer allocator.free(intermediate);
    const horizontal = AxisGeometry.init(source_w, target_w, .bicubic);
    const vertical = AxisGeometry.init(source_h, target_h, .bicubic);
    const taps = try allocator.alloc(f64, @max(horizontal.kernelSize(), vertical.kernelSize()));
    defer allocator.free(taps);
    for (0..target_w) |x| {
        const win = try horizontal.window(x, source_w);
        try horizontal.taps(taps[0..win.count], win.start, win.center, .bicubic);
        for (0..source_h) |y| {
            inline for (0..3) |c| {
                var sum: f32 = 0;
                for (taps[0..win.count], 0..) |weight, k| {
                    sum += @as(f32, @floatFromInt(rgb[(y * source_w + win.start + k) * 3 + c])) * @as(f32, @floatCast(weight));
                }
                intermediate[(y * target_w + x) * 3 + c] = sum;
            }
        }
    }
    for (0..target_h) |y| {
        const win = try vertical.window(y, source_h);
        try vertical.taps(taps[0..win.count], win.start, win.center, .bicubic);
        for (0..target_w) |x| {
            inline for (0..3) |c| {
                var sum: f32 = 0;
                for (taps[0..win.count], 0..) |weight, k| {
                    sum += intermediate[((win.start + k) * target_w + x) * 3 + c] * @as(f32, @floatCast(weight));
                }
                dst[c * plane + y * target_w + x] = sum;
            }
        }
    }
}

fn clipFixedResample(value: i64) u8 {
    const rounded = @divFloor(value, @as(i64, 1) << RESAMPLE_PRECISION_BITS);
    return @intCast(std.math.clamp(rounded, 0, 255));
}

fn normalizeQwenPixel(value: u8) f32 {
    return @as(f32, @floatFromInt(value)) / 127.5 - 1.0;
}

pub fn resizeRgbBicubicNormalizedChw(
    allocator: std.mem.Allocator,
    dst: []f32,
    rgb: []const u8,
    source_h: u32,
    source_w: u32,
    target_h: u32,
    target_w: u32,
) !void {
    return resizeRgbNormalizedChw(allocator, dst, rgb, source_h, source_w, target_h, target_w, .bicubic);
}

/// Pillow-compatible resize of interleaved RGB, followed by float32 CHW
/// normalization (mean/std 0.5 — both processors use it). Each separable pass
/// is quantized to uint8, matching the reference's `PIL.Image.resize` boundary.
pub fn resizeRgbNormalizedChw(
    allocator: std.mem.Allocator,
    dst: []f32,
    rgb: []const u8,
    source_h: u32,
    source_w: u32,
    target_h: u32,
    target_w: u32,
    filter: Filter,
) !void {
    const source_plane: usize = @as(usize, source_h) * source_w;
    const target_plane: usize = @as(usize, target_h) * target_w;
    if (source_h == 0 or source_w == 0 or target_h == 0 or target_w == 0)
        return error.InvalidImageDimensions;
    if (rgb.len != source_plane * 3 or dst.len != target_plane * 3)
        return error.InvalidImageBuffer;

    var horizontal_owned: ?[]u8 = null;
    defer if (horizontal_owned) |buffer| allocator.free(buffer);
    const horizontal: []const u8 = if (target_w != source_w) resize: {
        const horizontal_len = try std.math.mul(usize, @as(usize, source_h) * target_w, 3);
        const buffer = try allocator.alloc(u8, horizontal_len);
        horizontal_owned = buffer;

        var coefficients = try buildResampleCoefficients(allocator, source_w, target_w, filter);
        defer coefficients.deinit(allocator);
        for (0..source_h) |y| {
            for (0..target_w) |x| {
                const bound = coefficients.bounds[x];
                const weights = coefficients.weights[x * coefficients.kernel_size ..][0..bound.len];
                inline for (0..3) |channel| {
                    var sum: i64 = RESAMPLE_ROUNDING_BIAS;
                    for (weights, 0..) |weight, source_offset| {
                        const source = (y * source_w + bound.start + source_offset) * 3 + channel;
                        sum += @as(i64, rgb[source]) * @as(i64, weight);
                    }
                    buffer[(y * target_w + x) * 3 + channel] = clipFixedResample(sum);
                }
            }
        }
        break :resize buffer;
    } else rgb;

    if (target_h != source_h) {
        var coefficients = try buildResampleCoefficients(allocator, source_h, target_h, filter);
        defer coefficients.deinit(allocator);
        for (0..target_h) |y| {
            const bound = coefficients.bounds[y];
            const weights = coefficients.weights[y * coefficients.kernel_size ..][0..bound.len];
            for (0..target_w) |x| {
                const destination = y * target_w + x;
                inline for (0..3) |channel| {
                    var sum: i64 = RESAMPLE_ROUNDING_BIAS;
                    for (weights, 0..) |weight, source_offset| {
                        const source = ((bound.start + source_offset) * target_w + x) * 3 + channel;
                        sum += @as(i64, horizontal[source]) * @as(i64, weight);
                    }
                    dst[channel * target_plane + destination] = normalizeQwenPixel(clipFixedResample(sum));
                }
            }
        }
    } else {
        for (0..target_h) |y| {
            for (0..target_w) |x| {
                const source = (y * target_w + x) * 3;
                const destination = y * target_w + x;
                inline for (0..3) |channel| {
                    dst[channel * target_plane + destination] = normalizeQwenPixel(horizontal[source + channel]);
                }
            }
        }
    }
}

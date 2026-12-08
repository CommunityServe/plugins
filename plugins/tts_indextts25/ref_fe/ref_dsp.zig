//! The IndexTTS-2.5 reference-audio front end on mlx-c: the SeamlessM4T featurizer, Kaldi fbank, HiFi-GAN log-mel
//! and torchaudio's sinc resampler. Each stage keeps the op order, dtype and constants of its reference in
//! `windextts_mlx/frontend.py` and `windextts_mlx/ops.py` (baicai-1145/WIndexTTS, Apache-2.0; `tables/NOTICE` has
//! the commit). The featurizer computes in float64 on the CPU stream as its reference does (Metal has no f64),
//! except for MLX's float32 rfft. The other three stages compute in float32 on the caller's stream.
//!
//! `init` builds a stage's constants, arrays the stage owns until `deinit`. `run` computes in the caller's `Scope`
//! and returns arrays that scope owns (it frees them), except `Resampler.run` between equal rates, which returns
//! the caller's own handle. `run` refuses an input of the wrong rank, dtype or length by name. It logs a line
//! with the shape, then returns `error.<Name>`. An MLX op that fails returns `error.MlxError`, as everywhere in
//! the kit.
//!
//! The filterbank tables ship as raw little-endian files in `tables/` (`tables/gen.py` writes them from the
//! checkout) and are embedded, never recomputed. A table the reference snapshots (the cached featurizer window)
//! or builds with another library (librosa's Slaney filterbank) is only equal to itself. The float32 windows and
//! mel banks are built with MLX ops on the GPU stream the reference builds them on, because the CPU's cos and pow
//! differ from the GPU's in the last bit.

const std = @import("std");
const builtin = @import("builtin");
const log = @import("mlx_serve").log;
const mlx = @import("mlx_serve").mlx;
const mlx_scope = @import("mlx_serve").mlx_scope;

const Array = mlx.mlx_array;
const Scope = mlx_scope.Scope;

comptime {
    if (builtin.cpu.arch.endian() != .little) @compileError("ref_dsp's tables are little-endian (tables/NOTICE)");
}

// `frontend.py`: SeamlessM4TFeaturizer.
const frame_length: c_int = 400;
const hop_length: c_int = 160;
const fft_length: c_int = 512;
const n_mels: c_int = 80;
const stride: c_int = 2;
const preemphasis: f64 = 0.97;
/// The featurizer's floor as its reference writes it (not quite 2^-23), in float64.
const mel_floor: f64 = 1.192092955078125e-07;
const norm_eps: f64 = 1e-7;
// `frontend.py`: KaldiFbank at 16 kHz, 25 ms frames every 10 ms; `ops.kaldi_mel_banks` with a 20 Hz low edge.
const kaldi_shift: c_int = 160;
const kaldi_low_hz: f64 = 20.0;
const sample_rate: u32 = 16000;
/// 2^-23, Kaldi's log floor.
const kaldi_eps: f32 = 1.1920928955078125e-07;
// `frontend.py`: MelSpectrogram, HiFi-GAN at 22 050 Hz.
const n_fft: c_int = 1024;
const mel_hop: c_int = 256;
const hifigan_floor: f32 = 1e-5;
const spec_eps: f32 = 1e-9;
// `ops.sinc_kernel`: torchaudio sinc_interp_hann.
const lowpass_filter_width: u32 = 6;
const rolloff: f64 = 0.99;
/// Taps a resample kernel may hold: the reduced new rate times `2 * width + orig`. Every whole-kilohertz rate from
/// 8 000 to 384 000 Hz, the WAV decoder's range, fits at both front-end rates; the largest is 3 471 552 taps
/// (383 000 Hz to the mel rate, 13 MiB). A rate nearly coprime with 16 000 or 22 050 Hz does not fit, and
/// `kernelSize` refuses it by name instead of building a kernel of gigabytes. 2^22 is 16 MiB of f32 for one
/// kernel, 32 MiB for the two the front end keeps, inside the 39 MiB `config.ref_fe_transient_bytes` leaves over
/// its measured worst peak.
pub const max_kernel_taps: u64 = 1 << 22;

/// `seamless_frontend.npz` `mel_filters`, `[257, 80]` float64.
const mel_filters_table: *const [257 * 80 * @sizeOf(f64)]u8 = @embedFile("tables/mel_filters.f64");
/// `seamless_frontend.npz` `window`, `[400]` float64: the symmetric Povey window the reference's cache builder
/// snapshotted (`windextts/frontend/audio_utils.py`). `SeamlessM4TFeaturizer.__init__` reads it whenever the file
/// carries it, which it does; its `_povey` fallback is periodic and never runs.
const window_table: *const [400 * @sizeOf(f64)]u8 = @embedFile("tables/window.f64");
/// `mel_basis_hifigan.npz` `basis`, `[80, 513]` float32.
const mel_basis_table: *const [80 * 513 * @sizeOf(f32)]u8 = @embedFile("tables/mel_basis.f32");

/// The libm the reference's host math runs on (CPython's `math.log`, this numpy's `sin` and `cos`).
const libm = struct {
    extern "c" fn sin(x: f64) f64;
    extern "c" fn cos(x: f64) f64;
    extern "c" fn log(x: f64) f64;
};

/// Any mlx-c op `f(*out, args..., stream)`, its output kept by `sc`.
fn call(sc: *Scope, comptime f: anytype, args: anytype) !Array {
    var o = mlx.mlx_array_new();
    return sc.res(@call(.auto, f, .{&o} ++ args ++ .{sc.s}), &o);
}

/// Evaluates a constant that MLX ops built (`poveyWindow`, `kaldiMelBanks`, `hann`), so it is resident before the
/// first forward.
fn resident(a: Array) !Array {
    errdefer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_array_eval(a));
    return a;
}

/// An array over host `bytes` (little-endian, C order); the caller owns it.
fn constant(bytes: []const u8, shape: []const c_int, dt: mlx.mlx_dtype) !Array {
    const a = mlx.mlx_array_new_data(bytes.ptr, shape.ptr, @intCast(shape.len), dt);
    if (a.ctx == null) {
        log.err("[ref-dsp] a {any} constant of shape {any} failed to build\n", .{ dt, shape });
        return error.MlxConstantFailed;
    }
    return a;
}

/// The reference's Python float beside a float64 operand, kept by `sc`. It is a 0-d float64 array, the shape the
/// Python binding gives a scalar, so the op runs in float64 with the exact value. `mlx_array_new_data` copies
/// `value` as it builds the array, so its address may be a local's.
fn scalar64(sc: *Scope, comptime v: f64) !Array {
    const value: f64 = v;
    const shape = [_]c_int{};
    return sc.keep(mlx.mlx_array_new_data(&value, &shape, 0, .float64));
}

/// `mx.arange(n)` in float32.
fn arangeF32(sc: *Scope, n: c_int) !Array {
    return call(sc, mlx.mlx_arange, .{ @as(f64, 0), @as(f64, @floatFromInt(n)), @as(f64, 1), mlx.mlx_dtype.float32 });
}

/// `ops.frames`: `x` `[B, T] -> [B, F, win]`, frame f holding `x[f * hop .. f * hop + win]`. This is the
/// reference's `take` over an int32 index table.
fn frames(sc: *Scope, x: Array, n_frames: c_int, win: c_int, hop: c_int) !Array {
    const starts = try call(sc, mlx.mlx_expand_dims, .{ try sc.arange(0, n_frames, 1), @as(c_int, 1) });
    const hop_scalar = try sc.keep(mlx.mlx_array_new_int(hop));
    const offsets = try call(sc, mlx.mlx_add, .{ try call(sc, mlx.mlx_multiply, .{ starts, hop_scalar }), try sc.arange(0, win, 1) });
    return sc.takeAxis(x, offsets, 1);
}

/// The frame front both spectral stages share (`frontend.py`, after torchaudio's `get_strided`): each frame less
/// its own mean, then `pre[0] = fr[0]`, `pre[i] = fr[i] - pre * fr[i - 1]`. `pre` is 0.97 in the operand's dtype.
fn preemphasize(sc: *Scope, fr: Array, win: c_int, pre: Array) !Array {
    const axis: c_int = @intCast(mlx.getShape(fr).len - 1);
    const centered = try sc.sub(fr, try call(sc, mlx.mlx_mean_axis, .{ fr, axis, true }));
    const first = try sc.slice(centered, @intCast(axis), 0, 1);
    const rest = try sc.slice(centered, @intCast(axis), 1, win);
    const prev = try sc.slice(centered, @intCast(axis), 0, win - 1);
    return sc.concat(&.{ first, try sc.sub(rest, try sc.mul(prev, pre)) }, axis);
}

/// `mx.fft.rfft(x, n, axis=-1)`.
fn rfft(sc: *Scope, x: Array, n: c_int) !Array {
    return call(sc, mlx.mlx_fft_rfft, .{ x, n, @as(c_int, -1), mlx.MLX_FFT_NORM_BACKWARD });
}

/// `c.real ** 2 + c.imag ** 2`. The reference's `** 2` is MLX's `power`, which is not `square` bit for bit. The
/// exponent is a scalar in the spectrum's dtype, as the reference's Python `2` is.
fn powerSpectrum(sc: *Scope, spectrum: Array, square: Array) !Array {
    const real = try call(sc, mlx.mlx_power, .{ try call(sc, mlx.mlx_real, .{spectrum}), square });
    const imag = try call(sc, mlx.mlx_power, .{ try call(sc, mlx.mlx_imag, .{spectrum}), square });
    return sc.add(real, imag);
}

/// `mx.log(mx.clip(spec @ basis.T, floor, None))`. A `clip` with no maximum is `maximum`.
fn logMel(sc: *Scope, spec: Array, basis: Array, floor: Array) !Array {
    const mel = try sc.matmul(spec, try sc.transpose(basis, &.{ 1, 0 }));
    return call(sc, mlx.mlx_log, .{try call(sc, mlx.mlx_maximum, .{ mel, floor })});
}

/// `ops.kaldi_povey_window(n)`: `torch.hann_window(n, periodic=False) ** 0.85`, float32, in the reference's op
/// order: `2 * math.pi * k / (n - 1)`, each scalar an operand's-dtype float.
fn poveyWindow(sc: *Scope, n: c_int) !Array {
    const angle = try sc.div(try sc.mulS(try arangeF32(sc, n), 2 * std.math.pi), try sc.scalar(@floatFromInt(n - 1)));
    const raised = try sc.sub(try sc.scalar(0.5), try sc.mulS(try sc.cos(angle), 0.5));
    return call(sc, mlx.mlx_power, .{ raised, try sc.scalar(0.85) });
}

/// `frontend._hann(n)`: torch's default `hann_window` (periodic), float32.
fn hann(sc: *Scope, n: c_int) !Array {
    const angle = try sc.div(try sc.mulS(try arangeF32(sc, n), 2 * std.math.pi), try sc.scalar(@floatFromInt(n)));
    return sc.sub(try sc.scalar(0.5), try sc.mulS(try sc.cos(angle), 0.5));
}

/// `1127 ln(1 + f / 700)`, torchaudio's mel scale.
fn melScale(hz: f64) f64 {
    return 1127.0 * libm.log(1.0 + hz / 700.0);
}

/// `ops.kaldi_mel_banks(num_bins, padded_len, sr, low_freq=20, high_freq=0)`: `[num_bins, nfft + 1]` float32,
/// the Nyquist column zero. The bin edges are float32 ops in the reference's order; the `nfft` bin frequencies
/// are `1127 ln(1 + f / 700)` in float64 on the host, rounded once.
fn kaldiMelBanks(sc: *Scope) !Array {
    const nfft: usize = @intCast(@divTrunc(fft_length, 2));
    const low = melScale(kaldi_low_hz);
    const high = melScale(0.5 * @as(f64, @floatFromInt(sample_rate)));
    const delta = (high - low) / @as(f64, @floatFromInt(n_mels + 1));

    const bins = try arangeF32(sc, n_mels);
    const low_s = try sc.scalar(@floatCast(low));
    const delta_s = try sc.scalar(@floatCast(delta));
    const left = try sc.add(low_s, try sc.mul(bins, delta_s));
    const center = try sc.add(low_s, try sc.mul(try sc.addS(bins, 1.0), delta_s));
    const right = try sc.add(low_s, try sc.mul(try sc.addS(bins, 2.0), delta_s));

    const bin_width = @as(f64, @floatFromInt(sample_rate)) / @as(f64, @floatFromInt(fft_length));
    var frequencies: [nfft]f32 = undefined;
    for (&frequencies, 0..) |*v, i| v.* = @floatCast(melScale(bin_width * @as(f64, @floatFromInt(i))));
    const row_shape = [_]c_int{ 1, @intCast(nfft) };
    const mel = try sc.keep(try constant(std.mem.asBytes(&frequencies), &row_shape, .float32));

    const left_col = try call(sc, mlx.mlx_expand_dims, .{ left, @as(c_int, 1) });
    const up = try sc.div(try sc.sub(mel, left_col), try call(sc, mlx.mlx_expand_dims, .{ try sc.sub(center, left), @as(c_int, 1) }));
    const right_col = try call(sc, mlx.mlx_expand_dims, .{ right, @as(c_int, 1) });
    const down = try sc.div(try sc.sub(right_col, mel), try call(sc, mlx.mlx_expand_dims, .{ try sc.sub(right, center), @as(c_int, 1) }));
    const banks = try call(sc, mlx.mlx_maximum, .{ try sc.scalar(0), try call(sc, mlx.mlx_minimum, .{ up, down }) });
    return sc.padAxis(banks, 1, 0, 1);
}

/// `ops.reflect_pad`: torch's reflect padding on the last axis. A short input is first topped up with zeros on
/// the right (`extra = max(0, max(pl, pr) - T + 1)`) so the reflection has room.
fn reflectPad(sc: *Scope, x: Array, pad_left: c_int, pad_right: c_int) !Array {
    var padded = x;
    var t = mlx.getShape(x)[1];
    const extra = @max(0, @max(pad_left, pad_right) - t + 1);
    if (extra > 0) {
        padded = try sc.padAxis(x, 1, 0, extra);
        t += extra;
    }
    const idx = try sc.concat(&.{
        try sc.arange(pad_left, 0, -1),
        try sc.arange(0, t, 1),
        try sc.arange(t - 2, t - pad_right - 2, -1),
    }, 0);
    return sc.takeAxis(padded, idx, -1);
}

/// `ops.sinc_kernel` in numpy's float64, cast once to float32. `t` is each tap's phase in lowpass widths, clipped
/// to ±6. The tap is sinc(πt) times a cosine-squared window, scaled by `base / orig`.
fn sincKernel(out: []f32, orig: u32, new: u32, width: u64, base: f64) void {
    const orig_f: f64 = @floatFromInt(orig);
    const new_f: f64 = @floatFromInt(new);
    const width_f: f64 = @floatFromInt(width);
    const lowpass: f64 = @floatFromInt(lowpass_filter_width);
    const taps = 2 * width + orig;
    const scale = base / orig_f;
    for (0..new) |j| {
        const phase = -@as(f64, @floatFromInt(j)) / new_f;
        for (0..taps) |i| {
            const offset = (@as(f64, @floatFromInt(i)) - width_f) / orig_f;
            var t = (phase + offset) * base;
            t = @min(@max(t, -lowpass), lowpass);
            const cosine = libm.cos(t * std.math.pi / lowpass / 2.0);
            const angle = t * std.math.pi;
            const sinc = if (angle == 0) 1.0 else libm.sin(angle) / angle;
            out[j * taps + i] = @floatCast(sinc * (cosine * cosine) * scale);
        }
    }
}

/// `x`'s sample count when `x` is `[B, N]` float32 with `N >= min_samples`. Anything else is refused under
/// `stage`'s name, with a log line showing its shape and dtype, and the answer is null. The featurizer needs two
/// frames (its variance over the frames has ddof 1, undefined on one, which the reference lets through as NaN),
/// the fbank one whole frame (below it `ops.frames` counts zero frames or fewer, which is no spectrum), the
/// log-mel and resampler one sample.
fn inputSamples(stage: []const u8, x: Array, min_samples: c_int) ?c_int {
    const sh = mlx.getShape(x);
    if (sh.len != 2 or mlx.mlx_array_dtype(x) != .float32 or sh[1] < min_samples) {
        log.err("[ref-dsp] {s}: input is {any} {any}, want {{B, N}} float32 with N >= {d}, refusing\n", .{ stage, sh, mlx.mlx_array_dtype(x), min_samples });
        return null;
    }
    return sh[1];
}

/// `SeamlessM4TFeaturizer` (`frontend.py`): 16 kHz `[B, N]` float32 to `out` `[B, T/2, 160]` float32 and `mask`
/// `[B, T/2]` int32, T = 1 + (N - 400) / 160 frames, two at least (N >= 560). The steps are frames of 400 every
/// 160, each less its mean, preemphasis, the cached Povey window, rfft 512, power times the `[257, 80]` mel table,
/// log floored, then each mel bin normalized over the frames (mean and sample variance, eps 1e-7). An odd frame
/// count gets a 1.0 frame (masked 0), and pairs of frames stack into 160 channels. All but the mask computes in
/// float64 on the CPU stream. MLX's rfft is complex64, so the power is float32, and the float64 mel table brings
/// the matmul back to float64. `run` leaves `out` for the caller's eval, as the reference's
/// `Frontend.ref_features` does. The graph is built on the CPU stream, so its float64 nodes run there whichever
/// stream evaluates it.
pub const Featurizer = struct {
    mel_filters: Array, // [257, 80] float64
    window: Array, // [400] float64

    pub const Out = struct { out: Array, mask: Array };

    pub fn init() !Featurizer {
        var self = Featurizer{ .mel_filters = try constant(mel_filters_table, &.{ 257, 80 }, .float64), .window = .{ .ctx = null } };
        errdefer _ = mlx.mlx_array_free(self.mel_filters);
        self.window = try constant(window_table, &.{frame_length}, .float64);
        return self;
    }

    pub fn deinit(self: *Featurizer) void {
        _ = mlx.mlx_array_free(self.window);
        _ = mlx.mlx_array_free(self.mel_filters);
        self.* = .{ .mel_filters = .{ .ctx = null }, .window = .{ .ctx = null } };
    }

    pub fn run(self: *const Featurizer, sc: *Scope, x: Array) !Out {
        const n = inputSamples("featurizer", x, frame_length + hop_length) orelse return error.BadFeaturizerInput;
        const sh = mlx.getShape(x);

        const cpu_stream = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cpu_stream);
        var cpu = Scope.init(sc.a, cpu_stream);
        defer cpu.deinit();

        const n_frames = @divTrunc(n - frame_length, hop_length) + 1;
        const scaled = try cpu.mul(try cpu.astype(x, .float64), try scalar64(&cpu, 32768.0));
        const pre = try preemphasize(&cpu, try frames(&cpu, scaled, n_frames, frame_length, hop_length), frame_length, try scalar64(&cpu, preemphasis));
        const spectrum = try rfft(&cpu, try cpu.mul(pre, self.window), fft_length);
        const power = try powerSpectrum(&cpu, spectrum, try cpu.scalar(2.0));
        const floored = try call(&cpu, mlx.mlx_maximum, .{ try cpu.matmul(power, self.mel_filters), try scalar64(&cpu, mel_floor) });
        var mel = try call(&cpu, mlx.mlx_log, .{floored});
        const mean = try call(&cpu, mlx.mlx_mean_axis, .{ mel, @as(c_int, 1), true });
        const variance = try call(&cpu, mlx.mlx_var_axis, .{ mel, @as(c_int, 1), true, @as(c_int, 1) });
        const norm = try call(&cpu, mlx.mlx_sqrt, .{try cpu.add(variance, try scalar64(&cpu, norm_eps))});
        mel = try cpu.div(try cpu.sub(mel, mean), norm);

        const rem = @mod(mlx.getShape(mel)[1], stride);
        if (rem != 0) {
            const pad_shape = [_]c_int{ sh[0], stride - rem, n_mels };
            const ones = try call(&cpu, mlx.mlx_full, .{ &pad_shape, pad_shape.len, try scalar64(&cpu, 1.0), mlx.mlx_dtype.float64 });
            mel = try cpu.concat(&.{ mel, ones }, 1);
        }
        const out_shape = [_]c_int{ sh[0], @divTrunc(mlx.getShape(mel)[1], stride), n_mels * stride };
        const out = try cpu.astype(try cpu.reshape(mel, &out_shape), .float32);

        const mask_shape = [_]c_int{ sh[0], out_shape[1] };
        var mask = try call(sc, mlx.mlx_ones, .{ &mask_shape, mask_shape.len, mlx.mlx_dtype.int32 });
        if (rem != 0) {
            const zero_shape = [_]c_int{ sh[0], 1 };
            const zeros = try call(sc, mlx.mlx_zeros, .{ &zero_shape, zero_shape.len, mlx.mlx_dtype.int32 });
            mask = try sc.sliceUpdate(mask, zeros, &.{ 0, mask_shape[1] - 1 }, &.{ sh[0], mask_shape[1] });
        }
        const kept = cpu.out(out);
        return .{ .out = try sc.keep(kept), .mask = mask };
    }
};

/// `KaldiFbank` (`frontend.py`): torchaudio's `compliance.kaldi.fbank` with 80 bins at 16 kHz, 25 ms frames every
/// 10 ms, on the caller's stream in float32. It maps `[B, N] -> [B, m, 80]`, m = 1 + (N - 400) / 160 frames with
/// snip edges. The steps are each frame less its mean, preemphasis, the Povey window, 112 zeros to 512, rfft,
/// power times the `[80, 257]` Kaldi mel banks (20 Hz to Nyquist), and log floored at 2^-23.
pub const Fbank = struct {
    window: Array, // [400] float32
    banks: Array, // [80, 257] float32
    eps: Array, // float32

    pub fn init(alloc: std.mem.Allocator) !Fbank {
        const s = mlx.mlx_default_gpu_stream_new();
        defer _ = mlx.mlx_stream_free(s);
        var sc = Scope.init(alloc, s);
        defer sc.deinit();
        const window = try resident(sc.out(try poveyWindow(&sc, frame_length)));
        errdefer _ = mlx.mlx_array_free(window);
        const banks = try resident(sc.out(try kaldiMelBanks(&sc)));
        return .{ .window = window, .banks = banks, .eps = mlx.mlx_array_new_float(kaldi_eps) };
    }

    pub fn deinit(self: *Fbank) void {
        _ = mlx.mlx_array_free(self.eps);
        _ = mlx.mlx_array_free(self.banks);
        _ = mlx.mlx_array_free(self.window);
        self.* = .{ .window = .{ .ctx = null }, .banks = .{ .ctx = null }, .eps = .{ .ctx = null } };
    }

    pub fn run(self: *const Fbank, sc: *Scope, x: Array) !Array {
        const n = inputSamples("fbank", x, frame_length) orelse return error.BadFbankInput;
        const n_frames = @divTrunc(n - frame_length, kaldi_shift) + 1;
        const pre = try preemphasize(sc, try frames(sc, x, n_frames, frame_length, kaldi_shift), frame_length, try sc.scalar(@floatCast(preemphasis)));
        const windowed = try sc.padAxis(try sc.mul(pre, self.window), 2, 0, fft_length - frame_length);
        return logMel(sc, try powerSpectrum(sc, try rfft(sc, windowed, fft_length), try sc.scalar(2.0)), self.banks, self.eps);
    }
};

/// `MelSpectrogram` (`frontend.py`): HiFi-GAN's log-mel at 22 050 Hz on the caller's stream in float32. It maps
/// `[B, N] -> [B, 80, F]`. The input is reflect-padded by (1024 - 256) / 2 on each side. F = 1 + (N - 256) / 256
/// frames of the periodic Hann 1024 every 256. Then come sqrt(power + 1e-9) times the `[80, 513]` basis, log
/// floored at 1e-5, and the transpose.
pub const Mel = struct {
    basis: Array, // [80, 513] float32
    hann: Array, // [1024] float32

    pub fn init(alloc: std.mem.Allocator) !Mel {
        const basis = try constant(mel_basis_table, &.{ n_mels, @divTrunc(n_fft, 2) + 1 }, .float32);
        errdefer _ = mlx.mlx_array_free(basis);
        const s = mlx.mlx_default_gpu_stream_new();
        defer _ = mlx.mlx_stream_free(s);
        var sc = Scope.init(alloc, s);
        defer sc.deinit();
        const window = try resident(sc.out(try hann(&sc, n_fft)));
        return .{ .basis = basis, .hann = window };
    }

    pub fn deinit(self: *Mel) void {
        _ = mlx.mlx_array_free(self.hann);
        _ = mlx.mlx_array_free(self.basis);
        self.* = .{ .basis = .{ .ctx = null }, .hann = .{ .ctx = null } };
    }

    pub fn run(self: *const Mel, sc: *Scope, x: Array) !Array {
        if (inputSamples("mel", x, 1) == null) return error.BadMelInput;
        const padded = try reflectPad(sc, x, @divTrunc(n_fft - mel_hop, 2), @divTrunc(n_fft - mel_hop, 2));
        const n_frames = @divTrunc(mlx.getShape(padded)[1] - n_fft, mel_hop) + 1;
        // `ops.stft_power`: `c.real * c.real + c.imag * c.imag`, a multiply here where the other two use `power`.
        const spectrum = try rfft(sc, try sc.mul(try frames(sc, padded, n_frames, n_fft, mel_hop), self.hann), n_fft);
        const real = try call(sc, mlx.mlx_real, .{spectrum});
        const imag = try call(sc, mlx.mlx_imag, .{spectrum});
        const power = try sc.add(try sc.mul(real, real), try sc.mul(imag, imag));
        const spec = try call(sc, mlx.mlx_sqrt, .{try sc.addS(power, spec_eps)});
        return sc.transpose(try logMel(sc, spec, self.basis, try sc.scalar(hifigan_floor)), &.{ 0, 2, 1 });
    }
};

/// What `Resampler.init` builds from: the two rates reduced by their gcd, the low-pass width, the rolloff-folded
/// base the kernel is scaled by, and `taps`, the kernel's element count (`new × (2 × width + orig)`).
pub const KernelSize = struct { orig: u32, new: u32, width: u32, base: f64, taps: u64 };

/// The kernel that resamples `orig_hz` to `new_hz`, or `ResampleKernelTooLarge` (logged; the request layer's named
/// refusal) when it would hold more than `max_kernel_taps`. Pure: no allocation, no MLX.
pub fn kernelSize(orig_hz: u32, new_hz: u32) !KernelSize {
    const g = std.math.gcd(orig_hz, new_hz);
    const orig = orig_hz / g;
    const new = new_hz / g;
    const base = @as(f64, @floatFromInt(@min(orig, new))) * rolloff;
    const width: u64 = @intFromFloat(@ceil(@as(f64, @floatFromInt(@as(u64, lowpass_filter_width) * orig)) / base));
    const taps = 2 * width + orig;
    const n = @as(u64, new) * taps;
    if (n > max_kernel_taps) {
        log.err("[ref-dsp] resample: {d} Hz to {d} Hz needs a kernel of {d} taps, over the {d} tap limit, refusing\n", .{ orig_hz, new_hz, n, max_kernel_taps });
        return error.ResampleKernelTooLarge;
    }
    return .{ .orig = orig, .new = new, .width = @intCast(width), .base = base, .taps = n };
}

/// `Resample` (`frontend.py`) over `ops.sinc_kernel` and `ops.sinc_resample`: torchaudio's
/// `transforms.Resample` (sinc_interp_hann, lowpass width 6, rolloff 0.99). The kernel is built once from the two
/// rates reduced by their gcd; `[B, N]` becomes `[B, ceil(N * new / orig)]` on the caller's stream in float32.
pub const Resampler = struct {
    orig_hz: u32,
    new_hz: u32,
    orig: u32, // the rates reduced by their gcd
    new: u32,
    width: u32,
    kernel: Array, // [new, 1, 2 * width + orig] float32

    pub fn init(alloc: std.mem.Allocator, orig_hz: u32, new_hz: u32) !Resampler {
        if (orig_hz == 0 or new_hz == 0) {
            log.err("[ref-dsp] resample: {d} Hz to {d} Hz, a rate of 0 Hz refused\n", .{ orig_hz, new_hz });
            return error.BadSampleRate;
        }
        const k = try kernelSize(orig_hz, new_hz);
        const host = try alloc.alloc(f32, @intCast(k.taps));
        defer alloc.free(host);
        sincKernel(host, k.orig, k.new, k.width, k.base);
        const shape = [_]c_int{ @intCast(k.new), 1, @intCast(2 * @as(u64, k.width) + k.orig) };
        const kernel = try constant(std.mem.sliceAsBytes(host), &shape, .float32);
        return .{ .orig_hz = orig_hz, .new_hz = new_hz, .orig = k.orig, .new = k.new, .width = k.width, .kernel = kernel };
    }

    pub fn deinit(self: *Resampler) void {
        _ = mlx.mlx_array_free(self.kernel);
        self.* = .{ .orig_hz = 0, .new_hz = 0, .orig = 0, .new = 0, .width = 0, .kernel = .{ .ctx = null } };
    }

    /// `x` itself between equal rates, as the reference returns it.
    pub fn run(self: *const Resampler, sc: *Scope, x: Array) !Array {
        const n = inputSamples("resample", x, 1) orelse return error.BadResampleInput;
        if (self.orig_hz == self.new_hz) return x;
        const padded = try sc.padAxis(x, 1, @intCast(self.width), @intCast(self.width + self.orig));
        const column = try call(sc, mlx.mlx_expand_dims, .{ padded, @as(c_int, 2) });
        const weight = try sc.transpose(self.kernel, &.{ 0, 2, 1 });
        const y = try sc.conv1d(column, weight, @intCast(self.orig), 0, 1);
        const y_shape = mlx.getShape(y);
        const flat = try sc.reshape(y, &.{ y_shape[0], y_shape[1] * y_shape[2] });
        const out_len = (@as(u64, self.new) * @as(u64, @intCast(n)) + self.orig - 1) / self.orig;
        return sc.slice(flat, 1, 0, @intCast(out_len));
    }
};

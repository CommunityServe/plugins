//! SheetSage2 / MERT-v2-FullSong audio preparation, 128-bin log-mel frontend, and sliding window plan
//! (`audio_sheetsage2.py`, `modeling_mert2.py:MERT2MelFrontend`, `pipeline_sheetsage2.py:sliding_window_plan`).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const wav = kit.wav;
const Graph = ops.Graph;
const Array = ops.Array;

pub const SAMPLE_RATE: u32 = 24_000;
pub const N_FFT: usize = 2048;
pub const WIN_LENGTH: usize = 2048;
pub const HOP_LENGTH: usize = 240;
pub const N_MELS: usize = 128;
pub const N_STFT: usize = N_FFT / 2 + 1; // 1025
pub const MIN_SAMPLES: usize = 1025;
pub const WINDOW_SECONDS: f64 = 300.0;
pub const WINDOW_SAMPLES: usize = 300 * SAMPLE_RATE; // 7_200_000

pub const Window = struct {
    start: f64,
    end: f64,
    accept_start: f64,
    accept_end: f64,
    prefix_end: f64,
    generation_stop: ?f64,
};

/// Whole-song sliding window schedule (`sliding_window_plan`, default 300s / 200s overlap / 100s lookahead).
pub fn slidingWindowPlan(a: std.mem.Allocator, duration: f64, window_sec: f64, overlap_sec: f64, lookahead_sec: f64) ![]Window {
    if (!(duration > 0 and window_sec > 0 and lookahead_sec >= 0 and lookahead_sec <= overlap_sec and overlap_sec < window_sec)) {
        return error.BadWindowPlan;
    }
    const hop = window_sec - overlap_sec;
    var out: std.ArrayList(Window) = .empty;
    errdefer out.deinit(a);
    var start: f64 = 0.0;
    var accepted: f64 = 0.0;
    while (true) {
        const last = start + window_sec >= duration - 1e-6;
        const accept_end = if (last) duration else start + window_sec - lookahead_sec;
        try out.append(a, .{
            .start = start,
            .end = @min(duration, start + window_sec),
            .accept_start = accepted,
            .accept_end = accept_end,
            .prefix_end = accepted,
            .generation_stop = if (last) null else window_sec - lookahead_sec,
        });
        if (last) return out.toOwnedSlice(a);
        accepted = accept_end;
        start = @min(start + hop, duration - window_sec);
    }
}

/// Decodes a WAV buffer, mixes to mono (`mean(dim=0)`), and resamples to 24 kHz using a Hann-windowed sinc filter.
pub fn decodeWavTo24kMono(a: std.mem.Allocator, wav_bytes: []const u8) !struct { pcm: []f32, duration: f64 } {
    const dec = try wav.decode(a, wav_bytes);
    defer a.free(dec.pcm);
    if (dec.sample_rate == 0 or dec.channels == 0) return error.EmptyAudio;
    const n_frames = dec.pcm.len / dec.channels;
    if (n_frames == 0) return error.EmptyAudio;
    const src_dur = @as(f64, @floatFromInt(n_frames)) / @as(f64, @floatFromInt(dec.sample_rate));
    if (src_dur > 600.0) return error.AudioTooLong;
    if (src_dur * @as(f64, SAMPLE_RATE) < @as(f64, MIN_SAMPLES)) return error.AudioTooShort;
    const mono = try a.alloc(f32, n_frames);
    defer a.free(mono);
    const inv_ch: f32 = 1.0 / @as(f32, @floatFromInt(dec.channels));
    for (0..n_frames) |i| {
        var sum: f32 = 0.0;
        for (0..dec.channels) |c| sum += dec.pcm[i * dec.channels + c];
        mono[i] = sum * inv_ch;
    }
    const pcm_24k = if (dec.sample_rate == SAMPLE_RATE)
        try a.dupe(f32, mono)
    else
        try resampleSinc(a, mono, dec.sample_rate, SAMPLE_RATE);
    errdefer a.free(pcm_24k);
    if (pcm_24k.len < MIN_SAMPLES) return error.AudioTooShort;
    const dur = @as(f64, @floatFromInt(pcm_24k.len)) / @as(f64, SAMPLE_RATE);
    return .{ .pcm = pcm_24k, .duration = dur };
}

/// Band-limited Hann-windowed sinc resampler (6-lobe filter, prevents aliasing above 12 kHz).
pub fn resampleSinc(a: std.mem.Allocator, src: []const f32, src_rate: u32, dst_rate: u32) ![]f32 {
    if (src.len == 0 or src_rate == 0 or dst_rate == 0) return error.EmptyAudio;
    const ratio = @as(f64, @floatFromInt(dst_rate)) / @as(f64, @floatFromInt(src_rate));
    const dst_len: usize = @max(1, @as(usize, @intFromFloat(@round(@as(f64, @floatFromInt(src.len)) * ratio))));
    const out = try a.alloc(f32, dst_len);
    const cutoff = @min(1.0, ratio);
    const half_width: f64 = 6.0 / cutoff;
    const pi = std.math.pi;

    for (0..dst_len) |i| {
        const center = @as(f64, @floatFromInt(i)) / ratio;
        const lo_f = @ceil(center - half_width);
        const hi_f = @floor(center + half_width);
        const lo: isize = @max(0, @as(isize, @intFromFloat(lo_f)));
        const hi: isize = @min(@as(isize, @intCast(src.len - 1)), @as(isize, @intFromFloat(hi_f)));
        var acc: f64 = 0.0;
        var wsum: f64 = 0.0;
        var j = lo;
        while (j <= hi) : (j += 1) {
            const dx = center - @as(f64, @floatFromInt(j));
            const u = dx / half_width;
            const win = 0.5 * (1.0 + @cos(pi * u));
            const x = pi * cutoff * dx;
            const sinc = if (@abs(x) < 1e-9) 1.0 else @sin(x) / x;
            const w = win * sinc * cutoff;
            acc += @as(f64, src[@intCast(j)]) * w;
            wsum += w;
        }
        out[i] = if (wsum > 1e-12) @floatCast(acc / wsum) else 0.0;
    }
    return out;
}

/// Slices `[start, start + window_sec)` from 24 kHz mono PCM, right-zero-padding to exact window length.
pub fn sliceWindow(a: std.mem.Allocator, pcm: []const f32, start_sec: f64, window_sec: f64) ![]f32 {
    const offset: usize = @intFromFloat(@round(start_sec * @as(f64, SAMPLE_RATE)));
    const count: usize = @intFromFloat(@round(window_sec * @as(f64, SAMPLE_RATE)));
    const out = try a.alloc(f32, count);
    @memset(out, 0.0);
    if (offset < pcm.len) {
        const avail = @min(count, pcm.len - offset);
        @memcpy(out[0..avail], pcm[offset .. offset + avail]);
    }
    return out;
}

/// Builds the `[N_STFT, N_MELS]` f32 HTK mel filterbank matching `torchaudio.transforms.MelScale(128, 24000, 1025)`.
pub fn buildMelFilterbank(a: std.mem.Allocator, n_stft: usize, n_mels: usize, sr: u32) ![]f32 {
    const fb = try a.alloc(f32, n_stft * n_mels);
    @memset(fb, 0.0);
    const f_max: f64 = @as(f64, @floatFromInt(sr)) * 0.5;
    const mel_max = 2595.0 * std.math.log10(1.0 + f_max / 700.0);

    const pts = try a.alloc(f64, n_mels + 2);
    defer a.free(pts);
    for (0..n_mels + 2) |i| {
        const m = mel_max * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n_mels + 1));
        pts[i] = 700.0 * (std.math.pow(f64, 10.0, m / 2595.0) - 1.0);
    }

    for (0..n_stft) |k| {
        const freq = f_max * @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(n_stft - 1));
        for (0..n_mels) |m| {
            const left = pts[m];
            const center = pts[m + 1];
            const right = pts[m + 2];
            const down = (freq - left) / @max(center - left, 1e-12);
            const up = (right - freq) / @max(right - center, 1e-12);
            const val = @max(0.0, @min(down, up));
            fb[k * n_mels + m] = @floatCast(val);
        }
    }
    return fb;
}

/// `MERT2MelFrontend.forward`: `[samples]` f32 24 kHz mono -> `[1, frames, 128]` f32 normalized log-mel.
pub fn computeLogMel(
    a: std.mem.Allocator,
    s: mlx.mlx_stream,
    waveform: []const f32,
    mel_mean: Array,
    mel_std: Array,
    mel_fb: Array,
) !Array {
    // Center reflect-padding of N_FFT / 2 = 1024 on both sides (PyTorch `torch.stft(..., center=True)`).
    const pad: usize = N_FFT / 2;
    const padded_len = waveform.len + 2 * pad;
    const n_frames = (padded_len - N_FFT) / HOP_LENGTH + 1;
    // MERT2MelFrontend drops the last frame (`mel[..., :-1]`).
    const out_frames = if (n_frames > 1) n_frames - 1 else n_frames;

    // Build periodic Hann window (`torch.hann_window(2048)`).
    var hann: [WIN_LENGTH]f32 = undefined;
    for (0..WIN_LENGTH) |i| {
        hann[i] = @floatCast(0.5 * (1.0 - @cos(2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(WIN_LENGTH)))));
    }

    // Frame and window in chunks to keep transient memory bounded on 300 s songs (30,000 frames).
    const CHUNK: usize = 2048;
    const mel_host = try a.alloc(f32, out_frames * N_MELS);
    defer a.free(mel_host);
    const frame_buf = try a.alloc(f32, CHUNK * N_FFT);
    defer a.free(frame_buf);

    var f0: usize = 0;
    while (f0 < out_frames) : (f0 += CHUNK) {
        const cnt = @min(CHUNK, out_frames - f0);
        for (0..cnt) |fi| {
            const origin: isize = @as(isize, @intCast((f0 + fi) * HOP_LENGTH)) - @as(isize, @intCast(pad));
            const dst = frame_buf[fi * N_FFT .. (fi + 1) * N_FFT];
            for (0..N_FFT) |k| {
                var idx = origin + @as(isize, @intCast(k));
                if (idx < 0) idx = -idx;
                const max_i: isize = @intCast(waveform.len - 1);
                if (idx > max_i) idx = 2 * max_i - idx;
                idx = std.math.clamp(idx, 0, max_i);
                dst[k] = waveform[@intCast(idx)] * hann[k];
            }
        }
        var g = Graph.init(a, s);
        defer g.deinit();
        const frames = try g.fromSlice(f32, frame_buf[0 .. cnt * N_FFT], &.{ @intCast(cnt), N_FFT });
        const spec_c = try g.call(mlx.mlx_fft_rfft, .{ frames, @as(c_int, N_FFT), @as(c_int, -1), mlx.MLX_FFT_NORM_BACKWARD });
        const re = try g.call(mlx.mlx_real, .{spec_c});
        const im = try g.call(mlx.mlx_imag, .{spec_c});
        const power = try g.add(try g.mul(re, re), try g.mul(im, im)); // [cnt, 1025]
        const mel = try g.matmul(power, mel_fb); // [cnt, 128]
        // AmplitudeToDB(stype="power"): 10 * log10(max(x, 1e-10))
        const clamped = try g.maximum(mel, try g.scalar(1e-10, .float32));
        const db = try g.mulScalar(try g.log(clamped), 10.0 / @as(f32, @floatCast(@log(10.0))));
        const std_clamped = try g.maximum(mel_std, try g.scalar(1e-5, .float32));
        const norm = try g.div(try g.sub(db, mel_mean), std_clamped);
        try ops.evalMany(&.{norm});
        const ptr = mlx.mlx_array_data_float32(norm) orelse return error.NoData;
        @memcpy(mel_host[f0 * N_MELS .. (f0 + cnt) * N_MELS], ptr[0 .. cnt * N_MELS]);
    }
    return mlx.mlx_array_new_data(mel_host.ptr, &[_]c_int{ 1, @intCast(out_frames), N_MELS }, 3, .float32);
}

// ── tests ──

const testing = std.testing;

test "acemusic sheetsage audio: slidingWindowPlan covers short and long songs cleanly" {
    const short = try slidingWindowPlan(testing.allocator, 180.0, 300.0, 200.0, 100.0);
    defer testing.allocator.free(short);
    try testing.expectEqual(@as(usize, 1), short.len);
    try testing.expectEqual(@as(f64, 0.0), short[0].start);
    try testing.expectEqual(@as(f64, 180.0), short[0].accept_end);
    try testing.expect(short[0].generation_stop == null);

    const long = try slidingWindowPlan(testing.allocator, 450.0, 300.0, 200.0, 100.0);
    defer testing.allocator.free(long);
    try testing.expectEqual(@as(usize, 3), long.len);
    try testing.expectEqual(@as(f64, 200.0), long[0].accept_end);
    try testing.expectEqual(@as(?f64, 200.0), long[0].generation_stop);
    try testing.expectEqual(@as(f64, 150.0), long[2].start);
    try testing.expectEqual(@as(f64, 450.0), long[2].accept_end);
    try testing.expect(long[2].generation_stop == null);
}

test "acemusic sheetsage audio: sinc resampler preserves a 440 Hz tone from 48 kHz to 24 kHz" {
    const n48: usize = 4800; // 0.1 s
    const src = try testing.allocator.alloc(f32, n48);
    defer testing.allocator.free(src);
    for (src, 0..) |*v, i| v.* = @floatCast(@sin(2.0 * std.math.pi * 440.0 * @as(f64, @floatFromInt(i)) / 48000.0));
    const dst = try resampleSinc(testing.allocator, src, 48000, 24000);
    defer testing.allocator.free(dst);
    try testing.expectEqual(@as(usize, 2400), dst.len);
    // Interior samples match exact 440 Hz sine at 24 kHz.
    var max_err: f32 = 0.0;
    for (100..2300) |i| {
        const want: f32 = @floatCast(@sin(2.0 * std.math.pi * 440.0 * @as(f64, @floatFromInt(i)) / 24000.0));
        max_err = @max(max_err, @abs(dst[i] - want));
    }
    try testing.expect(max_err < 1e-3);
}

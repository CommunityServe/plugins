//! A WAV decodes with the kit's decoder, which takes 16- and 24-bit PCM and 32-bit float. The channels mix down
//! to mono by their mean, as upstream `_load_audio` does (`windextts_mlx/inference.py`). The result keeps its
//! first 15 s at the file's own rate. The front end resamples to 16 kHz and to 22 050 Hz after the cut, so the
//! resampling never covers audio past the 15 s that are kept. Under 0.5 s is refused. The featurizer needs two
//! frames and the log-mel needs one.

const std = @import("std");
const wav = @import("mlx_serve").wav;
const npz = @import("npz.zig");

/// The longest reference the front end reads. It is w2v-bert-2.0's cap, and the converter cuts to it.
pub const max_seconds: u32 = 15;

pub const Form = enum { wav, npz };

/// The form of a reference field's decoded bytes, told by their first bytes. Null is neither.
pub fn form(bytes: []const u8) ?Form {
    if (bytes.len >= 4) {
        if (std.mem.eql(u8, bytes[0..4], "RIFF")) return .wav;
        if (npz.looksLikeNpz(bytes)) return .npz;
    }
    return null;
}

/// A decoded WAV reference: mono f32 in [-1, 1], at most `max_seconds` at the file's own `rate`.
pub const Audio = struct { pcm: []f32, rate: u32 };

pub const DecodeError = error{ RefNotWav, RefNoFrames, RefTooShort, RefUnsupportedWavFormat, OutOfMemory };

/// Decodes `wav_bytes` to `Audio`. It takes the channels' mean, then the first `max_seconds` at the native rate.
pub fn decode(alloc: std.mem.Allocator, wav_bytes: []const u8) DecodeError!Audio {
    const d = wav.decode(alloc, wav_bytes) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.BadWav => error.RefNotWav,
        error.NoDataChunk => error.RefNoFrames,
        error.UnsupportedWavFormat => error.RefUnsupportedWavFormat,
    };
    errdefer alloc.free(d.pcm);
    const channels: usize = d.channels;
    const frames = d.pcm.len / channels;
    if (channels > 1) {
        for (0..frames) |i| {
            var sum: f32 = 0;
            for (0..channels) |c| sum += d.pcm[i * channels + c];
            d.pcm[i] = sum / @as(f32, @floatFromInt(channels));
        }
    }
    if (frames == 0) return error.RefNoFrames;
    const keep = @min(frames, @as(usize, max_seconds) * d.sample_rate);
    if (keep * 2 < d.sample_rate) return error.RefTooShort;
    const pcm = try alloc.realloc(d.pcm, keep);
    return .{ .pcm = pcm, .rate = d.sample_rate };
}

const no_frontend_weights = " is raw audio; this pack has no frontend weights (w2v_bert.safetensors, campplus.safetensors, stats.npz): send a speaker cache (.npz) or add them to the pack";

/// The message `step` answers when the reference field `field` fails with `err`. It is a 400 by name. The
/// result is null when `err` is not one of the named reference refusals, and then the job fails instead.
pub fn refusal(comptime field: []const u8, err: anyerror) ?[]const u8 {
    const f = "'" ++ field ++ "'";
    return switch (err) {
        error.NoFrontendWeights => f ++ no_frontend_weights,
        error.RefTooShort => f ++ " is too short: at least 0.5 s of speech",
        error.RefNoFrames => f ++ " is a WAV with no frames",
        error.RefNotWav => f ++ " is not a decodable WAV: not a RIFF/WAVE file, 0 channels, or a rate outside 8 000 to 384 000 Hz",
        error.RefUnsupportedWavFormat => f ++ " is a WAV in a format this plugin does not decode: 16-bit and 24-bit PCM and 32-bit float only",
        error.ResampleKernelTooLarge => f ++ " is at a sample rate whose resampler kernel is past this plugin's limit: send a speaker cache (.npz) instead",
        else => null,
    };
}

const testing = std.testing;

fn put16(out: []u8, at: usize, v: u16) void {
    std.mem.writeInt(u16, out[at..][0..2], v, .little);
}

fn put32(out: []u8, at: usize, v: u32) void {
    std.mem.writeInt(u32, out[at..][0..4], v, .little);
}

fn wavPcm16(a: std.mem.Allocator, channels: u16, rate: u32, samples: []const i16) ![]u8 {
    const data_bytes: u32 = @intCast(samples.len * 2);
    const out = try a.alloc(u8, 44 + samples.len * 2);
    @memcpy(out[0..4], "RIFF");
    put32(out, 4, 36 + data_bytes);
    @memcpy(out[8..12], "WAVE");
    @memcpy(out[12..16], "fmt ");
    put32(out, 16, 16);
    put16(out, 20, 1);
    put16(out, 22, channels);
    put32(out, 24, rate);
    put32(out, 28, rate * 2 * channels);
    put16(out, 32, 2 * channels);
    put16(out, 34, 16);
    @memcpy(out[36..40], "data");
    put32(out, 40, data_bytes);
    for (samples, 0..) |s, i| put16(out, 44 + i * 2, @bitCast(s));
    return out;
}

fn ramp(frames: usize) ![]i16 {
    const out = try testing.allocator.alloc(i16, frames);
    for (out, 0..) |*s, i| s.* = @intCast(i % 20000);
    return out;
}

fn wavRamp(a: std.mem.Allocator, rate: u32, frames: usize) ![]u8 {
    const samples = try ramp(frames);
    defer testing.allocator.free(samples);
    return wavPcm16(a, 1, rate, samples);
}

fn interleave(a: std.mem.Allocator, values: []const i16, frames: usize) ![]i16 {
    const out = try a.alloc(i16, values.len * frames);
    for (0..frames) |i| {
        for (values, 0..) |v, c| out[i * values.len + c] = v;
    }
    return out;
}

test "ref_fe: form: RIFF is a WAV, a zip is a speaker cache, the rest is neither" {
    try testing.expectEqual(Form.wav, form("RIFF\x00\x00\x00\x00WAVEfmt "));
    try testing.expectEqual(Form.wav, form("RIFF"));
    var zip: [64]u8 = @splat(0);
    @memcpy(zip[0..4], "PK\x03\x04");
    try testing.expectEqual(Form.npz, form(&zip));
    try testing.expect(form("RIF") == null);
    try testing.expect(form("") == null);
    try testing.expect(form("ID3\x04\x00\x00\x00\x00\x00") == null);
    try testing.expect(form("OggS\x00\x02") == null);
}

test "ref_fe: decode: the first 15 s at the file's own rate" {
    const a = testing.allocator;
    const long = try wavRamp(a, 16000, 20 * 16000);
    defer a.free(long);
    const audio = try decode(a, long);
    defer a.free(audio.pcm);
    try testing.expectEqual(@as(usize, 15 * 16000), audio.pcm.len);
    try testing.expectEqual(@as(u32, 16000), audio.rate);
    try testing.expectEqual(@as(f32, 0), audio.pcm[0]);
    try testing.expectEqual(@as(f32, 19999) / 32768.0, audio.pcm[audio.pcm.len - 1]);

    const hi = try wavRamp(a, 44100, 44100);
    defer a.free(hi);
    const short = try decode(a, hi);
    defer a.free(short.pcm);
    try testing.expectEqual(@as(usize, 44100), short.pcm.len);
    try testing.expectEqual(@as(u32, 44100), short.rate);
}

test "ref_fe: decode: channels mean to mono, exactly as the converter's load_audio does" {
    const a = testing.allocator;
    const stereo_samples = try interleave(a, &.{ 16384, -16384 }, 11025);
    defer a.free(stereo_samples);
    const stereo = try wavPcm16(a, 2, 22050, stereo_samples);
    defer a.free(stereo);
    const audio = try decode(a, stereo);
    defer a.free(audio.pcm);
    try testing.expectEqual(@as(usize, 11025), audio.pcm.len);
    try testing.expectEqual(@as(u32, 22050), audio.rate);
    try testing.expectEqualSlices(f32, &.{ 0, 0, 0 }, audio.pcm[0..3]);

    const quad_samples = try interleave(a, &.{ 16384, 8192, 4096, 1024 }, 8000);
    defer a.free(quad_samples);
    const quad = try wavPcm16(a, 4, 16000, quad_samples);
    defer a.free(quad);
    const mono = try decode(a, quad);
    defer a.free(mono.pcm);
    try testing.expectEqual(@as(usize, 8000), mono.pcm.len);
    try testing.expectEqual((@as(f32, 16384) + 8192 + 4096 + 1024) / 4.0 / 32768.0, mono.pcm[0]);
    try testing.expectEqual(mono.pcm[0], mono.pcm[7999]);
}

test "ref_fe: decode: half a second is the floor, one frame less is refused by name" {
    const a = testing.allocator;
    const half = try wavRamp(a, 16000, 8000);
    defer a.free(half);
    const audio = try decode(a, half);
    defer a.free(audio.pcm);
    try testing.expectEqual(@as(usize, 8000), audio.pcm.len);

    const under = try wavRamp(a, 16000, 7999);
    defer a.free(under);
    try testing.expectError(error.RefTooShort, decode(a, under));

    const at_22 = try wavRamp(a, 22050, 11025);
    defer a.free(at_22);
    const keep = try decode(a, at_22);
    defer a.free(keep.pcm);
    const at_22_under = try wavRamp(a, 22050, 11024);
    defer a.free(at_22_under);
    try testing.expectError(error.RefTooShort, decode(a, at_22_under));
}

test "ref_fe: decode: what is not a decodable WAV is refused by its own name" {
    const a = testing.allocator;
    try testing.expectError(error.RefNotWav, decode(a, "RIFF\x00\x00\x00\x00WAVEjunk"));
    try testing.expectError(error.RefNotWav, decode(a, "RIFX\x24\x00\x00\x00WAVEfmt " ++ @as([28]u8, @splat(0))));

    const eight = try a.alloc(u8, 44 + 16000);
    defer a.free(eight);
    const hdr = try wavPcm16(a, 1, 16000, &.{});
    defer a.free(hdr);
    @memcpy(eight[0..44], hdr[0..44]);
    put16(eight, 34, 8);
    put32(eight, 28, 16000);
    put16(eight, 32, 1);
    put32(eight, 40, 16000);
    try testing.expectError(error.RefUnsupportedWavFormat, decode(a, eight));

    var no_data: [44]u8 = undefined;
    @memcpy(no_data[0..36], hdr[0..36]);
    @memcpy(no_data[36..44], "LIST\x00\x00\x00\x00");
    try testing.expectError(error.RefNoFrames, decode(a, &no_data));
    try testing.expectError(error.RefNoFrames, decode(a, hdr));

    const zero_ch = try wavRamp(a, 16000, 1600);
    defer a.free(zero_ch);
    put16(zero_ch, 22, 0);
    try testing.expectError(error.RefNotWav, decode(a, zero_ch));
    const slow = try wavRamp(a, 16000, 1600);
    defer a.free(slow);
    put32(slow, 24, 4000);
    try testing.expectError(error.RefNotWav, decode(a, slow));
}

test "ref_fe: resample: every whole-kilohertz rate the decoder admits fits the kernel bound; a prime rate is refused" {
    const dsp = @import("ref_fe/ref_dsp.zig");
    var worst: u64 = 0;
    var hz: u32 = 8000;
    while (hz <= 384000) : (hz += 1000) {
        for ([_]u32{ 16000, 22050 }) |to| worst = @max(worst, (try dsp.kernelSize(hz, to)).taps);
    }
    try testing.expect(worst <= dsp.max_kernel_taps);
    try testing.expectEqual(@as(u64, 3_471_552), worst); // 383 000 Hz to the mel rate

    try testing.expectError(error.ResampleKernelTooLarge, dsp.kernelSize(44101, 22050));
    try testing.expectError(error.ResampleKernelTooLarge, dsp.kernelSize(383999, 16000));
}

test "ref_fe: refusal: each named error is a 400 by its field, the rest is not a reference refusal" {
    try testing.expectEqualStrings(
        "'ref_audio' is raw audio; this pack has no frontend weights (w2v_bert.safetensors, campplus.safetensors, stats.npz): send a speaker cache (.npz) or add them to the pack",
        refusal("ref_audio", error.NoFrontendWeights).?,
    );
    try testing.expectEqualStrings("'ref_audio' is too short: at least 0.5 s of speech", refusal("ref_audio", error.RefTooShort).?);
    try testing.expectEqualStrings(
        "'emotion_ref_audio' is raw audio; this pack has no frontend weights (w2v_bert.safetensors, campplus.safetensors, stats.npz): send a speaker cache (.npz) or add them to the pack",
        refusal("emotion_ref_audio", error.NoFrontendWeights).?,
    );
    for ([_]anyerror{ error.RefNoFrames, error.RefNotWav, error.RefUnsupportedWavFormat, error.ResampleKernelTooLarge }) |err| {
        const msg = refusal("ref_audio", err).?;
        try testing.expect(std.mem.startsWith(u8, msg, "'ref_audio' is "));
        try testing.expect(std.mem.startsWith(u8, refusal("emotion_ref_audio", err).?, "'emotion_ref_audio' is "));
    }
    try testing.expect(refusal("ref_audio", error.MlxFailure) == null);
    try testing.expect(refusal("ref_audio", error.OutOfMemory) == null);
}

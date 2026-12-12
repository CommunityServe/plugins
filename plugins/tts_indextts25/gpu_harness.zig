//! The `gpu-harness` binary runs the engine on a GPU: the reference-audio front end against the reference
//! converter, synthesis, the Qwen emotion model and the front end's memory bill. `usage` prints each command's
//! arguments. The binary links MLX, so it is never part of `zig build test`; `build.zig` gives each mode its
//! step. All paths are absolute. Two leak gates each fail the run with exit code 1. First, every Zig allocation
//! goes through `std.testing`'s allocator instance (a Debug build reports each leak). Second, MLX's active GPU
//! memory is back at its baseline once the engine is freed.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const log = @import("mlx_serve").log;
const system = @import("mlx_serve").system;
const wav = @import("mlx_serve").wav;

const engine_mod = @import("engine.zig");
const npz = @import("npz.zig");
const fixture = @import("fixture.zig");
const ref_audio = @import("ref_audio.zig");
const ref_fe = @import("ref_fe.zig");
const qwen3 = @import("qwen3.zig");
const qwen_emo = @import("qwen_emo.zig");
const frontend_mod = @import("frontend.zig");

/// The parity bar per tensor (the `sushi_ds41` precedent, `plugins/sushi_ds41/src/sushi/dsv41/dsv41_stream.zig`).
const cos_min: f64 = 0.9999;
const ref_max_seconds: u32 = ref_audio.max_seconds;
const wav_max_bytes: usize = 256 << 20;
const npz_max_bytes: usize = 64 << 20;

const rates = [_]u32{ 8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000, 128000, 176400, 192000, 200000, 256000, 320000, 352800, 384000 };

const Wav = struct { path: []const u8, sha: [64]u8 };

pub fn main(init: std.process.Init) !u8 {
    std.testing.allocator_instance = .init(std.heap.page_allocator, .{ .canary = 0xc3a701ba, .check_write_after_free = true, .stack_trace_frames = 40 });
    defer if (std.testing.allocator_instance.deinit() != 0) {
        std.debug.print("gpu-harness: a host allocation leaked\n", .{});
        std.process.exit(1);
    };
    const alloc = std.testing.allocator_instance.allocator();
    const io = init.io;
    mlx.installErrorHandler();
    log.enableStderr();
    capBufferPool();

    var args = init.minimal.args.iterate();
    _ = args.skip();
    const cmd = args.next() orelse return usage();
    var pos: std.ArrayList([]const u8) = .empty;
    defer pos.deinit(alloc);
    while (args.next()) |a| try pos.append(alloc, a);

    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const baseline = activeMemory(s);

    var code: u8 = 0;
    if (std.mem.eql(u8, cmd, "parity") and pos.items.len == 3) {
        const eng = try load(alloc, io, s, pos.items[2]);
        defer eng.deinit();
        code = if (try parity(alloc, io, eng, pos.items[0], pos.items[1])) 0 else 1;
    } else if (std.mem.eql(u8, cmd, "cache") and pos.items.len >= 3 and pos.items.len <= 4) {
        const eng = try load(alloc, io, s, pos.items[0]);
        defer eng.deinit();
        code = if (try cache(alloc, io, eng, pos.items[1], pos.items[2], if (pos.items.len == 4) pos.items[3] else null)) 0 else 1;
    } else if (std.mem.eql(u8, cmd, "bill") and pos.items.len == 1) {
        const eng = try load(alloc, io, s, pos.items[0]);
        defer eng.deinit();
        try bill(alloc, io, s, eng);
    } else if (std.mem.eql(u8, cmd, "synth") and pos.items.len >= 3) {
        const eng = try load(alloc, io, s, pos.items[0]);
        defer eng.deinit();
        code = if (try synth(alloc, io, s, eng, pos.items[1], pos.items[2], pos.items[3..])) 0 else 1;
    } else if (std.mem.eql(u8, cmd, "emo") and pos.items.len == 2) {
        const model_dir = try std.fs.path.join(alloc, &.{ pos.items[0], "qwen_emotion" });
        defer alloc.free(model_dir);
        var model = try qwen3.Model.load(io, alloc, model_dir);
        defer model.deinit();
        code = try emo(alloc, io, s, &model, pos.items[1]);
    } else return usage();

    const after = activeMemory(s);
    if (after > baseline) {
        std.debug.print("gpu-harness: {d} bytes of GPU memory stayed allocated (baseline {d})\n", .{ after - baseline, baseline });
        code = 1;
    }
    return code;
}

fn usage() u8 {
    std.debug.print(
        "usage: gpu-harness parity <parity_dir> <wav_dir> <pack_dir>\n" ++
            "       gpu-harness cache <pack_dir> <wav> <out.npz> [expect.npz]\n" ++
            "       gpu-harness synth <pack_dir> <ref.npz|ref.wav> <out.wav> [key=value ...]\n" ++
            "       gpu-harness emo <pack_dir> <oracle.json>\n" ++
            "       gpu-harness bill <pack_dir>\n",
        .{},
    );
    return 2;
}

fn load(alloc: std.mem.Allocator, io: std.Io, s: mlx.mlx_stream, pack_dir: []const u8) !*engine_mod.Engine {
    const t0 = now(io);
    const eng = try engine_mod.Engine.load(io, alloc, s, pack_dir);
    std.debug.print("gpu-harness: {s} loaded in {d} ms, {d} MiB resident on the GPU\n", .{ pack_dir, msSince(t0, io), activeMemory(s) >> 20 });
    return eng;
}

fn now(io: std.Io) i96 {
    return std.Io.Clock.awake.now(io).nanoseconds;
}

fn msSince(t0: i96, io: std.Io) u64 {
    return @intCast(@divTrunc(now(io) - t0, std.time.ns_per_ms));
}

fn parity(alloc: std.mem.Allocator, io: std.Io, eng: *engine_mod.Engine, parity_dir: []const u8, wav_dir: []const u8) !bool {
    var wavs: std.ArrayList(Wav) = .empty;
    defer {
        for (wavs.items) |w| alloc.free(w.path);
        wavs.deinit(alloc);
    }
    try indexWavs(alloc, io, wav_dir, &wavs);
    try indexWavs(alloc, io, parity_dir, &wavs);

    var names: std.ArrayList([]const u8) = .empty;
    defer {
        for (names.items) |n| alloc.free(n);
        names.deinit(alloc);
    }
    {
        var dir = try std.Io.Dir.openDirAbsolute(io, parity_dir, .{ .iterate = true });
        defer dir.close(io);
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (entry.kind == .file and std.mem.endsWith(u8, entry.name, ".npz")) try names.append(alloc, try alloc.dupe(u8, entry.name));
        }
    }
    if (names.items.len == 0) {
        std.debug.print("parity: no *.npz in {s}\n", .{parity_dir});
        return false;
    }
    std.mem.sort([]const u8, names.items, {}, lessThan);

    var ok = true;
    var checked: usize = 0;
    for (names.items) |name| {
        const path = try std.fs.path.join(alloc, &.{ parity_dir, name });
        defer alloc.free(path);
        const bytes = try read(alloc, io, path, npz_max_bytes);
        defer alloc.free(bytes);
        // A converter cache names its source audio; a file without that is not one.
        const text = npz.metadataText(alloc, bytes) catch continue;
        defer alloc.free(text);
        var meta = std.json.parseFromSlice(std.json.Value, alloc, text, .{}) catch continue;
        defer meta.deinit();
        const sha_value = meta.value.object.get("source_audio_sha256") orelse continue;
        if (sha_value != .string) continue;
        const sha_hex = sha_value.string;
        checked += 1;

        var oracle = npz.parse(alloc, bytes, eng.revision, @intCast(eng.cfg.length_channels)) catch |err| {
            std.debug.print("parity: {s}: the oracle does not parse against this pack's revision: {s}\n", .{ name, @errorName(err) });
            ok = false;
            continue;
        };
        defer oracle.deinit(alloc);

        const found = for (wavs.items) |w| {
            if (std.mem.eql(u8, &w.sha, sha_hex)) break w;
        } else null;
        const source = found orelse {
            std.debug.print("parity: {s}: no WAV with sha256 {s} in {s} or {s}\n", .{ name, sha_hex, wav_dir, parity_dir });
            ok = false;
            continue;
        };
        const wav_bytes = read(alloc, io, source.path, wav_max_bytes) catch |err| {
            std.debug.print("parity: {s}: {s} unreadable: {s}\n", .{ name, source.path, @errorName(err) });
            ok = false;
            continue;
        };
        defer alloc.free(wav_bytes);

        std.debug.print("parity: {s} <- {s} ({d} bytes)\n", .{ name, source.path, wav_bytes.len });
        const t0 = now(io);
        var got = try eng.cacheFromWav(alloc, wav_bytes, &spec, .full, "ref_audio");
        defer got.deinit(alloc);
        std.debug.print("  built in {d} ms: T {d}, Tm {d} (oracle T {d}, Tm {d})\n", .{ msSince(t0, io), got.T, got.mel_T, oracle.T, oracle.mel_T });
        if (!try compare(&got, &oracle)) ok = false;

        // An emotion reference reads `spk_cond_emb` alone, and that pass must yield the tensor the whole cache holds.
        var only = try eng.cacheFromWav(alloc, wav_bytes, &spec, .speaker, "ref_audio");
        defer only.deinit(alloc);
        const same = only.T == got.T and std.mem.eql(u8, std.mem.sliceAsBytes(only.spk_cond_emb), std.mem.sliceAsBytes(got.spk_cond_emb));
        std.debug.print("  speaker-only pass: {s}\n", .{if (same) "spk_cond_emb identical" else "DIFFERS from the full pass"});
        ok = ok and same;
    }
    if (checked == 0) {
        std.debug.print("parity: no converter cache (a metadata source_audio_sha256) in {s}\n", .{parity_dir});
        return false;
    }

    // A cancel that fires between the stages stops the pass. The leak gates then look at what is left.
    const probe = struct {
        var calls: usize = 0;
        fn hit(_: ?*anyopaque) bool {
            calls += 1;
            return calls >= 2;
        }
    };
    probe.calls = 0;
    var cancelling = spec;
    cancelling.cancel = &probe.hit;
    const bytes = try synthWav(alloc, 16000);
    defer alloc.free(bytes);
    if (eng.cacheFromWav(alloc, bytes, &cancelling, .full, "ref_audio")) |built| {
        var stray = built;
        stray.deinit(alloc);
        std.debug.print("parity: a cancel between the stages did not stop the pass\n", .{});
        ok = false;
    } else |err| {
        const fine = err == error.Cancelled;
        std.debug.print("  cancel between the stages: {s}\n", .{if (fine) "Cancelled" else @errorName(err)});
        ok = ok and fine;
    }
    return ok;
}

fn lessThan(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

/// Every `*.wav` under `dir_path` with the sha256 of its bytes.
fn indexWavs(alloc: std.mem.Allocator, io: std.Io, dir_path: []const u8, out: *std.ArrayList(Wav)) !void {
    var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{ .iterate = true });
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, ".wav")) continue;
        const path = try std.fs.path.join(alloc, &.{ dir_path, entry.name });
        const bytes = read(alloc, io, path, wav_max_bytes) catch {
            alloc.free(path);
            continue;
        };
        defer alloc.free(bytes);
        try out.append(alloc, .{ .path = path, .sha = std.fmt.bytesToHex(sha256(bytes), .lower) });
    }
}

const Diff = struct { n: usize, equal: usize, max_abs: f64, cos: f64 };

/// `a` against `b` sample by sample; null when their lengths differ.
fn compareSlices(a: []const f32, b: []const f32) ?Diff {
    if (a.len != b.len) return null;
    var d = Diff{ .n = a.len, .equal = 0, .max_abs = 0, .cos = 0 };
    var dot: f64 = 0;
    var aa: f64 = 0;
    var bb: f64 = 0;
    for (a, b) |x, y| {
        if (@as(u32, @bitCast(x)) == @as(u32, @bitCast(y))) d.equal += 1;
        const xf: f64 = x;
        const yf: f64 = y;
        d.max_abs = @max(d.max_abs, @abs(xf - yf));
        dot += xf * yf;
        aa += xf * xf;
        bb += yf * yf;
    }
    d.cos = if (aa > 0 and bb > 0) dot / @sqrt(aa * bb) else 1;
    return d;
}

/// The cache's four tensors, `got` against `want`; false when one misses the bar or a shape differs.
fn compare(got: *const npz.SpeakerCache, want: *const npz.SpeakerCache) !bool {
    const Row = struct { name: []const u8, got: []const f32, want: []const f32 };
    const rows = [_]Row{
        .{ .name = "spk_cond_emb", .got = got.spk_cond_emb, .want = want.spk_cond_emb },
        .{ .name = "ref_mel", .got = got.ref_mel, .want = want.ref_mel },
        .{ .name = "style", .got = got.style, .want = want.style },
        .{ .name = "prompt_condition", .got = got.prompt_condition, .want = want.prompt_condition },
    };
    var ok = true;
    for (rows) |r| {
        const d = compareSlices(r.got, r.want) orelse {
            std.debug.print("  {s:<17} SHAPE MISMATCH: {d} samples built, {d} expected\n", .{ r.name, r.got.len, r.want.len });
            ok = false;
            continue;
        };
        const pass = d.cos >= cos_min;
        ok = ok and pass;
        std.debug.print("  {s:<17} {d:>9} samples  bitwise {d:6.2}%  max|d| {e:.3}  cos {d:.6}  {s}\n", .{
            r.name,
            d.n,
            100 * @as(f64, @floatFromInt(d.equal)) / @as(f64, @floatFromInt(@max(d.n, 1))),
            d.max_abs,
            d.cos,
            if (pass) "PASS" else "FAIL",
        });
    }
    return ok;
}

fn cache(alloc: std.mem.Allocator, io: std.Io, eng: *engine_mod.Engine, wav_path: []const u8, out_path: []const u8, expect_path: ?[]const u8) !bool {
    const bytes = try read(alloc, io, wav_path, wav_max_bytes);
    defer alloc.free(bytes);
    const sha = std.fmt.bytesToHex(sha256(bytes), .lower);
    const form = ref_audio.form(bytes);
    const t0 = now(io);
    const width: usize = @intCast(eng.cfg.length_channels);
    var built = try eng.cacheFromWav(alloc, bytes, &spec, .full, "ref_audio");
    defer built.deinit(alloc);
    std.debug.print("fe-cache: {s} ({s}) -> T {d}, Tm {d}, in {d} ms; sha256 {s}\n", .{ wav_path, if (form == .wav) "WAV" else "not a WAV", built.T, built.mel_T, msSince(t0, io), sha });

    const zip = try writeCache(alloc, &built, eng.revision, width, &sha);
    defer alloc.free(zip);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = zip });
    std.debug.print("  wrote {s} ({d} bytes)\n", .{ out_path, zip.len });

    var readback = try npz.parse(alloc, zip, eng.revision, width);
    defer readback.deinit(alloc);
    const same = readback.T == built.T and readback.mel_T == built.mel_T and
        std.mem.eql(u8, std.mem.sliceAsBytes(readback.spk_cond_emb), std.mem.sliceAsBytes(built.spk_cond_emb)) and
        std.mem.eql(u8, std.mem.sliceAsBytes(readback.ref_mel), std.mem.sliceAsBytes(built.ref_mel)) and
        std.mem.eql(u8, std.mem.sliceAsBytes(readback.style), std.mem.sliceAsBytes(built.style)) and
        std.mem.eql(u8, std.mem.sliceAsBytes(readback.prompt_condition), std.mem.sliceAsBytes(built.prompt_condition));
    std.debug.print("  read back: {s}\n", .{if (same) "identical" else "DIFFERS"});
    var ok = same;

    if (expect_path) |p| {
        const expect_bytes = try read(alloc, io, p, npz_max_bytes);
        defer alloc.free(expect_bytes);
        var expect = try npz.parse(alloc, expect_bytes, eng.revision, width);
        defer expect.deinit(alloc);
        std.debug.print("  against {s}:\n", .{p});
        ok = (try compare(&built, &expect)) and ok;
    }
    return ok;
}

fn sha256(bytes: []const u8) [32]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return digest;
}

/// `built` as the `.npz` the reference's `save_speaker_cache` writes: the four tensors, and the metadata whose
/// tensor table `npz.parse` cross-checks against them.
fn writeCache(alloc: std.mem.Allocator, built: *const npz.SpeakerCache, revision: []const u8, conditioning_width: usize, sha: []const u8) ![]u8 {
    const meta = try std.fmt.allocPrint(alloc, "{{\"cache_schema_version\":1,\"model_family\":\"IndexTTS\",\"model_version\":\"2.5\"," ++
        "\"model_revision\":\"{s}\"," ++
        "\"preprocessing\":{{\"reference\":\"tts_indextts25 ref_fe.zig, in-process (WIndexTTS windextts_mlx, op for op)\"," ++
        "\"max_seconds\":{d}.0,\"resample\":\"sinc_interp_hann, lowpass_filter_width 6, rolloff 0.99\"," ++
        "\"spk_cond_emb\":\"facebook/w2v-bert-2.0 layer 17 on SeamlessM4T featurizer (16 kHz), (x - mean) / sqrt(var)\"," ++
        "\"style\":\"funasr/campplus on Kaldi fbank (80 bins, 16 kHz), per-frame mean removed\"," ++
        "\"ref_mel\":\"22050 Hz, n_fft 1024, hop 256, 80 bands, log(clamp(mel, 1e-5))\"," ++
        "\"prompt_condition\":\"length_regulator(spk_cond_emb, ylens = ref_mel frames)\",\"device\":\"gpu\"}}," ++
        "\"source_audio_sha256\":\"{s}\"," ++
        "\"tensors\":{{\"spk_cond_emb\":{{\"shape\":[1,{d},1024],\"dtype\":\"float32\"}}," ++
        "\"ref_mel\":{{\"shape\":[1,80,{d}],\"dtype\":\"float32\"}}," ++
        "\"style\":{{\"shape\":[1,192],\"dtype\":\"float32\"}}," ++
        "\"prompt_condition\":{{\"shape\":[1,{d},{d}],\"dtype\":\"float32\"}}}}}}", .{ revision, ref_max_seconds, sha, built.T, built.mel_T, built.mel_T, conditioning_width });
    defer alloc.free(meta);
    const entries = [_]fixture.Npy{
        .{ .name = "spk_cond_emb.npy", .bytes = try fixture.npyF32(alloc, built.spk_cond_emb, &.{ 1, built.T, 1024 }) },
        .{ .name = "ref_mel.npy", .bytes = try fixture.npyF32(alloc, built.ref_mel, &.{ 1, 80, built.mel_T }) },
        .{ .name = "style.npy", .bytes = try fixture.npyF32(alloc, built.style, &.{ 1, 192 }) },
        .{ .name = "prompt_condition.npy", .bytes = try fixture.npyF32(alloc, built.prompt_condition, &.{ 1, built.mel_T, conditioning_width }) },
        .{ .name = "metadata_json.npy", .bytes = try fixture.npyUnicode(alloc, meta) },
    };
    defer for (entries) |e| alloc.free(e.bytes);
    return fixture.zipStore(alloc, &entries);
}

const default_text = "今天天氣真好，我們一起去散步吧。";

/// One request through the engine, as the server runs it, and the WAV it answers. It prints what the run measured:
/// the segments, the audio seconds, the wall time, the waveform's peak and rms, MLX's peak memory over the run
/// (the resident state included) and the buffer pool it leaves (capped as the server caps it, `capBufferPool`).
/// A refusal or a failure prints its name and exits non-zero.
fn synth(alloc: std.mem.Allocator, io: std.Io, s: mlx.mlx_stream, eng: *engine_mod.Engine, ref_path: []const u8, out_path: []const u8, opts: []const []const u8) !bool {
    var req = engine_mod.Request{ .text = default_text, .reference = .{ .npz = "" } };
    var emotion_ref_path: ?[]const u8 = null;
    var auto_emotion = false;
    var use_emo_text = false;
    var emo_text: ?[]const u8 = null;
    var emotion: ?[]const u8 = null;
    var repeat: usize = 1;
    for (opts) |kv| {
        const eq = std.mem.indexOfScalar(u8, kv, '=') orelse {
            std.debug.print("synth: '{s}' is not key=value\n", .{kv});
            return false;
        };
        const k, const v = .{ kv[0..eq], kv[eq + 1 ..] };
        if (std.mem.eql(u8, k, "text")) {
            req.text = v;
        } else if (std.mem.eql(u8, k, "emotion_ref")) {
            emotion_ref_path = v;
        } else if (std.mem.eql(u8, k, "auto_emotion")) {
            auto_emotion = parseBoolean(v) orelse return badBoolean(k, v);
        } else if (std.mem.eql(u8, k, "use_emo_text")) {
            use_emo_text = parseBoolean(v) orelse return badBoolean(k, v);
        } else if (std.mem.eql(u8, k, "emo_text")) {
            emo_text = v;
        } else if (std.mem.eql(u8, k, "emotion")) {
            emotion = v;
        } else if (std.mem.eql(u8, k, "repeat")) {
            repeat = std.fmt.parseInt(usize, v, 10) catch return badNumber(k, v);
            if (repeat == 0) return badNumber(k, v);
        } else if (std.mem.eql(u8, k, "language")) {
            req.language = std.meta.stringToEnum(engine_mod.Lang, v) orelse {
                std.debug.print("synth: language '{s}' is not auto, zh or en\n", .{v});
                return false;
            };
        } else if (std.mem.eql(u8, k, "seed")) {
            req.seed = std.fmt.parseInt(u64, v, 10) catch return badNumber(k, v);
        } else if (std.mem.eql(u8, k, "emo_alpha")) {
            req.emo_alpha = std.fmt.parseFloat(f32, v) catch return badNumber(k, v);
        } else if (std.mem.eql(u8, k, "duration_factor")) {
            req.duration_factor = std.fmt.parseFloat(f64, v) catch return badNumber(k, v);
        } else if (std.mem.eql(u8, k, "interval_silence")) {
            req.interval_silence = std.fmt.parseInt(u32, v, 10) catch return badNumber(k, v);
        } else if (std.mem.eql(u8, k, "max_text_tokens_per_segment")) {
            req.max_text_tokens_per_segment = std.fmt.parseInt(u32, v, 10) catch return badNumber(k, v);
        } else {
            std.debug.print("synth: unknown option '{s}'\n", .{k});
            return false;
        }
    }

    if (emo_text) |text| {
        if (frontend_mod.isBlank(text)) {
            std.debug.print("synth: refused: 'emo_text' is empty or whitespace only\n", .{});
            return false;
        }
    }
    if (use_emo_text and emo_text == null) {
        std.debug.print("synth: refused: 'use_emo_text' needs a non-empty 'emo_text'\n", .{});
        return false;
    }
    const emotion_auto = emotion != null and std.ascii.eqlIgnoreCase(emotion.?, "auto-qwen");
    const qwen_key: ?[]const u8 = if (auto_emotion)
        "auto_emotion"
    else if (use_emo_text)
        "use_emo_text"
    else if (emo_text != null)
        "emo_text"
    else if (emotion_auto)
        "emotion"
    else
        null;
    const manual = emotion != null and !emotion_auto;
    if (qwen_key != null and manual) {
        std.debug.print("synth: refused: '{s}' and 'emotion' are exclusive emotion sources\n", .{qwen_key.?});
        return false;
    }
    if (emotion_ref_path != null and (qwen_key != null or manual)) {
        const first = if (manual) "emotion" else qwen_key.?;
        std.debug.print("synth: refused: '{s}' and 'emotion_ref_audio' are exclusive emotion sources\n", .{first});
        return false;
    }
    if (qwen_key != null) {
        req.emotion = .{ .qwen_text = emo_text orelse req.text };
    } else if (emotion) |value| {
        req.emotion = .{ .weights = parseEmotionVector(value) catch {
            std.debug.print("synth: emotion must be auto-qwen or 8 comma-separated numbers\n", .{});
            return false;
        } };
    }

    // The references take the form the request layer hands over. A WAV's cache is built first, and this
    // function keeps ownership of it.
    const ref_bytes = try read(alloc, io, ref_path, wav_max_bytes);
    defer alloc.free(ref_bytes);
    var ref_cache: ?npz.SpeakerCache = null;
    defer if (ref_cache) |*c| c.deinit(alloc);
    if (ref_audio.form(ref_bytes) == .wav) ref_cache = try eng.cacheFromWav(alloc, ref_bytes, &spec, .full, "ref_audio");
    req.reference = if (ref_cache) |*c| .{ .cache = c } else .{ .npz = ref_bytes };
    var emo_bytes: ?[]u8 = null;
    defer if (emo_bytes) |b| alloc.free(b);
    var emo_cache: ?npz.SpeakerCache = null;
    defer if (emo_cache) |*c| c.deinit(alloc);
    if (emotion_ref_path) |p| {
        emo_bytes = try read(alloc, io, p, wav_max_bytes);
        if (ref_audio.form(emo_bytes.?) == .wav) emo_cache = try eng.cacheFromWav(alloc, emo_bytes.?, &spec, .speaker, "emotion_ref_audio");
        req.emotion = .{ .reference = if (emo_cache) |*c| .{ .cache = c } else .{ .npz = emo_bytes.? } };
    }

    const Sink = struct {
        alloc: std.mem.Allocator,
        pcm: std.ArrayList(f32) = .empty,
        segments: u32 = 0,

        fn emit(user: *anyopaque, chunk: []const f32) void {
            const self: *@This() = @ptrCast(@alignCast(user));
            self.pcm.appendSlice(self.alloc, chunk) catch |err| {
                std.debug.print("synth: the sink could not grow: {s}\n", .{@errorName(err)});
                std.process.exit(1);
            };
        }

        fn progress(user: *anyopaque, done: u32, total: u32) void {
            const self: *@This() = @ptrCast(@alignCast(user));
            self.segments = total;
            _ = done;
        }
    };
    var sink = Sink{ .alloc = alloc };
    defer sink.pcm.deinit(alloc);
    const st = engine_mod.StreamSpec{ .emit = &Sink.emit, .emit_user = &sink, .progress = &Sink.progress, .progress_user = &sink };

    for (0..repeat) |run| {
        sink.pcm.clearRetainingCapacity();
        sink.segments = 0;
        _ = mlx.mlx_reset_peak_memory();
        const t0 = now(io);
        eng.synthesizeStream(alloc, req, st) catch |err| return synthRefusal(err);
        const ms = msSince(t0, io);
        _ = mlx.mlx_synchronize(s);
        var peak_bytes: usize = 0;
        _ = mlx.mlx_get_peak_memory(&peak_bytes);
        var pool_bytes: usize = 0;
        _ = mlx.mlx_get_cache_memory(&pool_bytes);

        var peak: f32 = 0;
        var energy: f64 = 0;
        for (sink.pcm.items) |x| {
            peak = @max(peak, @abs(x));
            energy += @as(f64, x) * x;
        }
        const n: f64 = @floatFromInt(sink.pcm.items.len);
        const rate = eng.sampleRate();
        const bytes = try wav.encodePcm16Mono(alloc, sink.pcm.items, rate);
        defer alloc.free(bytes);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = bytes });
        std.debug.print(
            "synth: run {d}/{d}: {d} segment(s), {d} samples = {d:.3} s at {d} Hz, in {d} ms; peak {d:.4}, rms {d:.4}; MLX peak {d} MiB, buffer pool {d} MiB; wrote {s}\n",
            .{ run + 1, repeat, sink.segments, sink.pcm.items.len, n / @as(f64, @floatFromInt(rate)), rate, ms, peak, @sqrt(energy / @max(n, 1)), peak_bytes >> 20, pool_bytes >> 20, out_path },
        );
        if (eng.last_qwen_step_ms) |step_ms| {
            std.debug.print("synth: Qwen step {d} ms (load excluded)\n", .{step_ms});
            if (eng.last_qwen_load_ms) |load_ms|
                std.debug.print("synth: Qwen load {d} ms; first Qwen call {d} ms including load\n", .{ load_ms, load_ms + step_ms });
        }
        const blend: ?[8]f32 = switch (req.emotion) {
            .weights => |w| w,
            else => null,
        };
        if (eng.last_qwen_weights orelse blend) |weights| printEmotionWeights(weights);
    }
    return true;
}

fn synthRefusal(err: anyerror) bool {
    switch (err) {
        error.NoQwenEmotionModel => std.debug.print("synth: refused: " ++ qwen_emo.no_model_message ++ "\n", .{}),
        error.EmoPromptTooLong => std.debug.print("synth: refused: " ++ qwen_emo.prompt_too_long_fmt ++ "\n", .{ qwen_emo.max_prompt_tokens, qwen_emo.max_prompt_tokens }),
        else => std.debug.print("synth: refused or failed: {s}\n", .{@errorName(err)}),
    }
    return false;
}

fn parseEmotionVector(text: []const u8) ![8]f32 {
    var weights: [8]f32 = undefined;
    var parts = std.mem.splitScalar(u8, text, ',');
    for (&weights) |*weight| {
        const part = parts.next() orelse return error.InvalidEmotion;
        weight.* = std.fmt.parseFloat(f32, std.mem.trim(u8, part, " \t\r\n")) catch return error.InvalidEmotion;
    }
    if (parts.next() != null) return error.InvalidEmotion;
    return weights;
}

fn printEmotionWeights(weights: [8]f32) void {
    std.debug.print("synth: applied emotion weights in happy, angry, sad, afraid, disgusted, melancholic, surprised, calm order: emotion=", .{});
    for (weights, 0..) |weight, i| std.debug.print("{s}{d:.4}", .{ if (i == 0) "" else ",", weight });
    std.debug.print("\n", .{});
}

fn parseBoolean(text: []const u8) ?bool {
    if (std.mem.eql(u8, text, "true")) return true;
    if (std.mem.eql(u8, text, "false")) return false;
    return null;
}

fn badBoolean(name: []const u8, text: []const u8) bool {
    std.debug.print("synth: {s}='{s}' is not true or false\n", .{ name, text });
    return false;
}

fn badNumber(name: []const u8, text: []const u8) bool {
    std.debug.print("synth: {s}='{s}' is not a number\n", .{ name, text });
    return false;
}

const EmoRow = struct {
    text: []const u8,
    prompt: []const u8,
    prompt_ids: []const u32,
    raw: []const u8,
    final_weights: [8]f32,
};

fn peakMemory() usize {
    var bytes: usize = 0;
    _ = mlx.mlx_get_peak_memory(&bytes);
    return bytes;
}

fn emo(alloc: std.mem.Allocator, io: std.Io, s: mlx.mlx_stream, model: *qwen3.Model, oracle_path: []const u8) !u8 {
    const bytes = try read(alloc, io, oracle_path, 16 << 20);
    defer alloc.free(bytes);
    const parsed = try std.json.parseFromSlice([]EmoRow, alloc, bytes, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();

    var raw: std.ArrayList(u8) = .empty;
    defer raw.deinit(alloc);
    var ids_mismatches: usize = 0;
    var raw_mismatches: usize = 0;
    var weights_mismatches: usize = 0;
    var longest: u64 = 0;
    var normal_peak: usize = 0;
    for (parsed.value, 0..) |row, i| {
        const ids = try model.encode(alloc, row.prompt);
        defer alloc.free(ids);
        const ids_ok = std.mem.eql(u32, ids, row.prompt_ids);
        if (!ids_ok) ids_mismatches += 1;

        raw.clearRetainingCapacity();
        _ = mlx.mlx_reset_peak_memory();
        const t0 = now(io);
        try model.generate(alloc, s, row.prompt_ids, &raw);
        const ms = msSince(t0, io);
        _ = mlx.mlx_synchronize(s);
        normal_peak = @max(normal_peak, peakMemory());
        longest = @max(longest, ms);
        const raw_ok = std.mem.eql(u8, raw.items, row.raw);
        if (!raw_ok) raw_mismatches += 1;
        const weights = qwen_emo.parse(raw.items, row.text);
        const weights_ok = std.mem.eql(f32, &weights, &row.final_weights);
        if (!weights_ok) weights_mismatches += 1;
        const generated_ids = try model.encode(alloc, raw.items);
        defer alloc.free(generated_ids);
        std.debug.print("emo row {d}: ids {s} raw {s} weights {s} {d} tokens {d} ms\n", .{
            i, if (ids_ok) "ok" else "MISMATCH", if (raw_ok) "ok" else "MISMATCH", if (weights_ok) "ok" else "MISMATCH", generated_ids.len, ms,
        });
        if (!raw_ok) {
            std.debug.print("emo row {d} text: {s}\nemo row {d} expected raw: {s}\nemo row {d} actual raw: {s}\n", .{
                i, row.text, i, row.raw, i, raw.items,
            });
        }
        if (!weights_ok) {
            std.debug.print("emo row {d} expected weights: {any}\nemo row {d} actual weights: {any}\n", .{
                i, row.final_weights, i, weights,
            });
        }
    }
    std.debug.print("emo: {d} rows, ids mismatches {d}, raw mismatches {d}, weights mismatches {d}, longest {d} ms, MLX peak {d} MiB\n", .{
        parsed.value.len, ids_mismatches, raw_mismatches, weights_mismatches, longest, normal_peak >> 20,
    });

    const long_ids = try alloc.alloc(u32, qwen_emo.max_prompt_tokens);
    defer alloc.free(long_ids);
    @memset(long_ids, 9707); // "hello": an ordinary token, repeated to the exact request limit.
    raw.clearRetainingCapacity();
    _ = mlx.mlx_reset_peak_memory();
    const t0 = now(io);
    try model.generate(alloc, s, long_ids, &raw);
    const long_ms = msSince(t0, io);
    _ = mlx.mlx_synchronize(s);
    std.debug.print("emo long prompt (1024 tokens): {d} ms, MLX peak {d} MiB\n", .{ long_ms, peakMemory() >> 20 });
    return if (ids_mismatches == 0 and raw_mismatches == 0 and weights_mismatches == 0) 0 else 1;
}

const Pass = struct { base: usize, peak: usize, transient: usize, ms: u64 };

fn bill(alloc: std.mem.Allocator, io: std.Io, s: mlx.mlx_stream, eng: *engine_mod.Engine) !void {
    var prev: usize = 0;
    _ = mlx.mlx_set_cache_limit(&prev, 0); // freed buffers return at once, so the peak is the live peak
    const rss0 = maxRss();

    const resident0 = activeMemory(s);
    const warm = try synthWav(alloc, 16000);
    defer alloc.free(warm);
    const first = try measure(alloc, io, s, eng, warm, .full);
    const resident = activeMemory(s);
    std.debug.print("fe-bill: engine {d} MiB resident; first WAV reference (16 kHz): peak {d} MiB, {d} MiB above the {d} MiB resident after it, {d} ms\n", .{
        resident0 >> 20, first.peak >> 20, (first.peak -| resident) >> 20, resident >> 20, first.ms,
    });

    var worst: usize = 0;
    var first_base: usize = 0;
    var last_base: usize = 0;
    std.debug.print("fe-bill: {d} s reference, transient memory above the resident state, in MiB\n", .{ref_max_seconds});
    std.debug.print("  {s:>8}  {s:>12}  {s:>18}\n", .{ "rate", "whole cache", "spk_cond_emb only" });
    for (rates) |rate| {
        const bytes = try synthWav(alloc, rate);
        defer alloc.free(bytes);
        const full = try measure(alloc, io, s, eng, bytes, .full);
        const only = try measure(alloc, io, s, eng, bytes, .speaker);
        if (first_base == 0) first_base = full.base;
        last_base = only.base;
        worst = @max(worst, full.transient, only.transient);
        std.debug.print("  {d:>8}  {d:>12}  {d:>18}   ({d} ms, {d} ms)\n", .{ rate, full.transient >> 20, only.transient >> 20, full.ms, only.ms });
    }
    std.debug.print("fe-bill: worst transient {d} MiB ({d} bytes); resident before the first pass {d} MiB, before the last {d} MiB; first-use overhead {d} MiB; host max RSS {d} MiB -> {d} MiB\n", .{
        worst >> 20, worst, first_base >> 20, last_base >> 20, (first.peak -| resident) >> 20, rss0 >> 20, maxRss() >> 20,
    });
}

/// One pass over `wav_bytes`: MLX's peak memory above what was resident before it.
fn measure(alloc: std.mem.Allocator, io: std.Io, s: mlx.mlx_stream, eng: *engine_mod.Engine, wav_bytes: []const u8, need: ref_fe.Need) !Pass {
    const base = activeMemory(s);
    _ = mlx.mlx_reset_peak_memory();
    const t0 = now(io);
    var built = try eng.cacheFromWav(alloc, wav_bytes, &spec, need, "ref_audio");
    built.deinit(alloc);
    const ms = msSince(t0, io);
    _ = mlx.mlx_synchronize(s);
    var peak: usize = 0;
    _ = mlx.mlx_get_peak_memory(&peak);
    return .{ .base = base, .peak = peak, .transient = peak -| base, .ms = ms };
}

/// A 15 s two-tone reference at `rate`, as the PCM16 WAV a request would carry.
fn synthWav(alloc: std.mem.Allocator, rate: u32) ![]u8 {
    const pcm = try alloc.alloc(f32, @as(usize, ref_max_seconds) * rate);
    defer alloc.free(pcm);
    for (pcm, 0..) |*x, i| {
        const t = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(rate));
        x.* = @floatCast(0.5 * @sin(2 * std.math.pi * 440.0 * t) + 0.3 * @sin(2 * std.math.pi * 3100.0 * t));
    }
    return wav.encodePcm16Mono(alloc, pcm, rate);
}

fn noEmit(_: *anyopaque, _: []const f32) void {}

fn noCancel(_: ?*anyopaque) bool {
    return false;
}

const emit_user: u8 = 0;

/// The request's stream controls with neither a sink nor a cancel. The front end never emits.
const spec = engine_mod.StreamSpec{
    .emit = &noEmit,
    .emit_user = @constCast(&emit_user),
    .cancel = &noCancel,
    .cancel_user = null,
};

fn read(alloc: std.mem.Allocator, io: std.Io, path: []const u8, limit: usize) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(limit));
}

/// MLX's live GPU bytes once the stream is idle and its freed buffers are returned.
fn activeMemory(s: mlx.mlx_stream) usize {
    _ = mlx.mlx_synchronize(s);
    _ = mlx.mlx_clear_cache();
    var bytes: usize = 0;
    _ = mlx.mlx_get_active_memory(&bytes);
    return bytes;
}

/// The process's peak resident set so far, in bytes (darwin reports `ru_maxrss` in bytes).
fn maxRss() u64 {
    const r = std.posix.getrusage(0); // RUSAGE_SELF
    return @intCast(@max(r.maxrss, 0));
}

/// The server's cap on MLX's buffer pool, as mlx-serve's `mlx/state.zig` applies it once in `main` (the kit
/// does not export that file): RAM/16, 2 to 8 GiB.
fn capBufferPool() void {
    const GB: u64 = 1 << 30;
    const cap: u64 = @max(2 * GB, @min(8 * GB, system.getTotalMemBytes() / 16));
    var prev: usize = 0;
    _ = mlx.mlx_set_cache_limit(&prev, @intCast(cap));
}

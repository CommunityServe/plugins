//! IndexTTS-2.5's geometry, claims, caps and bills, MLX-free. The geometry comes from an `indextts25` pack's
//! `config.json`. The published pack ships no `model_type`, and its `model_manifest.json` marker claims it. A pack
//! whose config.json names `model_type: "indextts25"` is claimed by type. The bills cover the `/v1/audio/speech`
//! route with the GPT, codec, s2mel and BigVGAN stacks resident, and with the optional reference-audio front end
//! that three more pack files make available. The output is PCM16 mono WAV at 22 050 Hz.

const std = @import("std");
const abi = @import("mlx_serve").abi.media;
const sdk = @import("mlx_serve").sdk;
const bill = @import("vendored/bill.zig");
const fields = @import("vendored/config_fields.zig");
const pack_claims = @import("vendored/pack_claims.zig");
const keys = @import("request_keys.zig");

pub const plugin = @import("mlx_serve").sdk.plugin.Plugin{
    .name = "tts_indextts25",
    .kind = .media,
    .claims = &model_types,
    .gate_models = &.{"vanch007/mlx-indextts2-2.5-8bit"},
};

/// The `model_type` that a pack's config.json may use to name this family. A host's model list classifies a pack
/// by it, so a pack that carries it shows as served. `vanch007/mlx-indextts2-2.5-8bit` ships none, and its marker
/// claims it.
pub const model_types = [_][]const u8{"indextts25"};

/// Claims a pack by its `model_manifest.json` when the manifest names the IndexTTS family, version "2.5" and a
/// GPT packed at a bit width `gpt.loadQLinear` solves. The claim is by type when the pack's config.json also
/// names one of `model_types`, and by that marker alone otherwise. Anything else is `no`: a manifest of another
/// family or version, or an fp16 pack with `quantization: null`, whose GPT this loader cannot read whatever
/// `model_type` the pack carries.
pub fn claims(model_type: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Claim {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const v = pack_claims.readJson(arena.allocator(), dir, "model_manifest.json") orelse return .no;
    const family = pack_claims.path(v, &.{"model_family"}) orelse return .no;
    const version = pack_claims.path(v, &.{"model_version"}) orelse return .no;
    const component = pack_claims.path(v, &.{ "quantization", "component" }) orelse return .no;
    const bits = pack_claims.path(v, &.{ "quantization", "bits" }) orelse return .no;
    const ok = family == .string and std.mem.eql(u8, family.string, "IndexTTS") and
        version == .string and std.mem.eql(u8, version.string, "2.5") and
        component == .string and std.mem.eql(u8, component.string, "gpt") and
        bits == .integer and gptBitsLoaded(bits.integer);
    if (!ok) return .no;
    for (model_types) |t| if (std.mem.eql(u8, model_type.slice(), t)) return .by_type;
    return .by_marker;
}

/// The bit widths `gpt.loadQLinear` solves. A GPT tensor packed at `bits` is `[out, in*bits/32]` u32 words.
pub const gpt_bit_widths = [_]usize{ 2, 3, 4, 8 };

/// Whether the loader reads a GPT packed at `bits` bits, which is true for each of `gpt_bit_widths`.
pub fn gptBitsLoaded(bits: anytype) bool {
    inline for (gpt_bit_widths) |b| {
        if (bits == b) return true;
    }
    return false;
}

/// A partial pull can miss the AR stack. The pack is invisible until `gpt.safetensors` is present.
pub const required_file = "gpt.safetensors";

/// The reference-audio front end's files, which a pack dir may omit. `w2v_bert.safetensors` and
/// `campplus.safetensors` hold facebook/w2v-bert-2.0 and funasr/campplus as MLX float16, taken from
/// Avdpro/MLX-IndexTTS-2.5, and `stats.npz` is the w2v-bert-2.0 one. With all three a `ref_audio` may be a WAV.
/// Without them only a speaker cache in .npz form serves.
pub const frontend_files = [3][]const u8{ "w2v_bert.safetensors", "campplus.safetensors", "stats.npz" };

/// Whether `model_dir` holds every frontend file.
pub fn hasFrontendFiles(io: std.Io, model_dir: []const u8) bool {
    var dir = std.Io.Dir.openDirAbsolute(io, model_dir, .{}) catch return false;
    defer dir.close(io);
    for (frontend_files) |name| _ = dir.statFile(io, name, .{}) catch return false;
    return true;
}

/// The three files the pack's optional Qwen text-to-emotion model needs.
pub const qwen_emotion_files = [3][]const u8{ "config.json", "model.safetensors", "tokenizer.json" };

/// Whether `<model_dir>/qwen_emotion` holds a complete classifier.
pub fn hasQwenEmotionFiles(io: std.Io, model_dir: []const u8) bool {
    var root = std.Io.Dir.openDirAbsolute(io, model_dir, .{}) catch return false;
    defer root.close(io);
    var dir = root.openDir(io, "qwen_emotion", .{}) catch return false;
    defer dir.close(io);
    for (qwen_emotion_files) |name| _ = dir.statFile(io, name, .{}) catch return false;
    return true;
}

/// The pack tensors the resident engine never reads, dropped as the weights load. They are the codec's
/// synthesis-dead encoder half, whose decoder twin holds every tensor the request path reads, and the two
/// frontend files' tensors, which the front end loads on its own the first time a WAV reference needs them.
pub fn skipSynthesisDead(key: []const u8) bool {
    for (dead_key_prefixes) |p| if (std.mem.startsWith(u8, key, p)) return true;
    return false;
}

const dead_key_prefixes = [_][]const u8{ "encoder.", "down.", "encoder_layers.", "feature_projection.", "xvector.", "head." };

/// The request-level language gate, v1. It takes zh, en or auto only, and refuses the pack's other
/// supported_languages rows by name.
pub const Lang = enum(u8) { auto, zh, en };

/// The pack's geometry and ids, read from `config.json`. The defaults are the published IndexTTS-2.5 values at
/// 22 050 Hz. An omitted field keeps its default. A present field must parse and must lie inside the shapes the
/// engine implements.
pub const Config = struct {
    // GPT AR stack (config.json "gpt"). The mel vocabulary is the codec's codebook
    // plus the start and stop tokens: codes [0, start) speak, start opens, stop ends.
    dim: u32 = 1280,
    heads: u32 = 20,
    layers: u32 = 24,
    text_vocab: u32 = 60509,
    /// mel_head rows: `codebook_size + 2`, 8194 in the published pack.
    mel_codes: u32 = 8194,
    start_text: u32 = 0,
    stop_text: u32 = 1,
    start_mel: u32 = 8192,
    stop_mel: u32 = 8193,
    /// The pack's runaway ceiling for one segment, 25 codes/s ≈ 72 s. A request's `max_mel_tokens` defaults
    /// under it at 1500 and is clamped here.
    max_mel_tokens: u32 = 1815,
    max_text_tokens: u32 = 600,

    // Codec decode half (config.json "semantic_codec"): codebook gather, Vocos, ×2, up.
    codebook_size: u32 = 8192,
    codebook_dim: u32 = 8,
    codec_hidden: u32 = 1024,
    vocos_dim: u32 = 384,
    vocos_intermediate: u32 = 2048,
    vocos_layers: u32 = 12,
    /// Semantic codes per second, 25. One AR code is 2 codec latent frames on the decode path.
    codec_frame_rate: f64 = 25,

    // s2mel (config.json "s2mel"): length regulator + DiT-CFM + WaveNet final layer.
    s2mel_hidden: u32 = 512,
    s2mel_depth: u32 = 13,
    s2mel_heads: u32 = 8,
    wavenet_layers: u32 = 8,
    wavenet_hidden: u32 = 512,
    wavenet_kernel: u32 = 5,
    wavenet_dilation: u32 = 1,
    length_in: u32 = 1024,
    length_channels: u32 = 512,
    style_dim: u32 = 192,

    // Mel and audio (config.json "s2mel.preprocess_params"), the output side's truth. The pack's `dataset`
    // section still names the retired 24 kHz v2 values. The vocoder emits 22 050 Hz over an 80-band, hop-256 mel.
    mel_bands: u32 = 80,
    mel_hop: u32 = 256,
    mel_n_fft: u32 = 1024,
    mel_win: u32 = 1024,
    sample_rate: u32 = 22050,

    // Emotion categories in fixed order (config.json "emo_num"): happy, angry, sad, afraid, disgusted,
    // melancholic, surprised, calm. `emoRows` is their sum, 73, with one row each in feat1.pt's spk_matrix and
    // feat2.pt's emo_matrix.
    emo_num: [8]u32 = .{ 3, 17, 2, 8, 4, 5, 10, 24 },

    /// Rows of `lang_embedding.weight`, 107 in the published pack. The tensors govern, and a fixture states its own.
    lang_table_rows: u32 = 107,
    /// The pack format this contract reads: "2.5".
    pack_version: f64 = 2.5,

    pub inline fn emoRows(self: *const Config) usize {
        var n: usize = 0;
        for (self.emo_num) |k| n += k;
        return n;
    }

    /// Returns true when the pack's layout is the one the engine implements. A pack that disagrees is refused by
    /// name. The mel ids are pinned to the codec's codebook, because a wider codebook would sample rows the mel
    /// head cannot name. The mel geometry pins the whole chain from s2mel through BigVGAN to WAV at 80 bands, hop
    /// 256 and 22 050 Hz, and also the 1024-point FFT and window that a WAV reference's mel is computed with.
    pub fn supportedLayout(self: *const Config) bool {
        return self.pack_version == 2.5 and
            self.mel_codes == self.start_mel + 2 and
            self.stop_mel == self.start_mel + 1 and
            self.codebook_size + 2 == self.mel_codes and
            self.codebook_dim == 8 and
            self.mel_bands == 80 and self.mel_hop == 256 and self.sample_rate == 22050 and
            self.mel_n_fft == 1024 and self.mel_win == 1024 and
            @rem(self.dim, self.heads) == 0 and
            @rem(self.s2mel_hidden, self.s2mel_heads) == 0;
    }
};

pub const ParseError = error{BadPackConfig} || error{UnsupportedIndexttsGeometry};

/// Reads the geometry from `config.json`. A value outside the layout the engine implements is refused by name,
/// never computed wrong.
pub fn parseConfig(allocator: std.mem.Allocator, json_text: []const u8) ParseError!Config {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_text, .{}) catch return error.BadPackConfig;
    defer parsed.deinit();
    return parseFromValue(parsed.value);
}

fn parseFromValue(value: std.json.Value) ParseError!Config {
    var cfg = Config{};
    if (value != .object) return error.BadPackConfig;
    const o = value.object;

    try fields.fill(Config, .{
        .{ "version", "pack_version" },
        .{ "lang_table_rows", "lang_table_rows" },
    }, o, &cfg);

    const gpt = try fields.section(o, "gpt");
    try fields.fill(Config, .{
        .{ "model_dim", "dim" },
        .{ "heads", "heads" },
        .{ "layers", "layers" },
        .{ "number_text_tokens", "text_vocab" },
        .{ "number_mel_codes", "mel_codes" },
        .{ "stop_text_token", "stop_text" },
        .{ "start_mel_token", "start_mel" },
        .{ "stop_mel_token", "stop_mel" },
        .{ "max_mel_tokens", "max_mel_tokens" },
        .{ "max_text_tokens", "max_text_tokens" },
    }, gpt, &cfg);
    // start_text_token is 0 in the published pack, where the vocabulary starts at 0, and fields.fill takes
    // positive values only. So this id parses on its own.
    if (gpt.get("start_text_token")) |v| {
        if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return error.BadPackConfig;
        cfg.start_text = @intCast(v.integer);
    }

    const codec = try fields.section(o, "semantic_codec");
    try fields.fill(Config, .{
        .{ "codebook_size", "codebook_size" },
        .{ "codebook_dim", "codebook_dim" },
        .{ "hidden_size", "codec_hidden" },
        .{ "vocos_dim", "vocos_dim" },
        .{ "vocos_intermediate_dim", "vocos_intermediate" },
        .{ "vocos_num_layers", "vocos_layers" },
        .{ "frame_rate", "codec_frame_rate" },
    }, codec, &cfg);

    const s2 = try fields.section(o, "s2mel");
    const dit = try fields.section(s2, "DiT");
    try fields.fill(Config, .{
        .{ "hidden_dim", "s2mel_hidden" },
        .{ "depth", "s2mel_depth" },
        .{ "num_heads", "s2mel_heads" },
        .{ "in_channels", "mel_bands" },
    }, dit, &cfg);
    const wn = try fields.section(s2, "wavenet");
    try fields.fill(Config, .{
        .{ "num_layers", "wavenet_layers" },
        .{ "hidden_dim", "wavenet_hidden" },
        .{ "kernel_size", "wavenet_kernel" },
        .{ "dilation_rate", "wavenet_dilation" },
    }, wn, &cfg);
    const lr = try fields.section(s2, "length_regulator");
    try fields.fill(Config, .{
        .{ "in_channels", "length_in" },
        .{ "channels", "length_channels" },
    }, lr, &cfg);
    const style = try fields.section(s2, "style_encoder");
    try fields.fill(Config, .{.{ "dim", "style_dim" }}, style, &cfg);
    const pre = try fields.section(s2, "preprocess_params");
    if (pre.get("sr")) |v| {
        cfg.sample_rate = switch (v) {
            .integer => |x| if (x > 0) @intCast(x) else return error.BadPackConfig,
            else => return error.BadPackConfig,
        };
    }
    const spect = try fields.section(pre, "spect_params");
    try fields.fill(Config, .{
        .{ "n_mels", "mel_bands" },
        .{ "hop_length", "mel_hop" },
        .{ "n_fft", "mel_n_fft" },
        .{ "win_length", "mel_win" },
    }, spect, &cfg);

    if (!melEdgesSupported(spect)) return error.UnsupportedIndexttsGeometry;

    if (o.get("emo_num")) |en| {
        if (en != .array or en.array.items.len != 8) return error.BadPackConfig;
        for (en.array.items, 0..) |v, i| {
            if (v != .integer or v.integer <= 0) return error.BadPackConfig;
            cfg.emo_num[i] = @intCast(v.integer);
        }
    }

    if (!cfg.supportedLayout()) return error.UnsupportedIndexttsGeometry;
    return cfg;
}

/// Returns true when the `spect_params` band edges are fmin 0 and no fmax. `ref_fe/ref_dsp.zig` computes the WAV
/// reference's mel with those. The published pack writes `fmax` as the string "None", which `_init_mel_config` in
/// `generate_v2.py` reads as Python's None. An absent, null or "None" `fmax` is no upper edge. Anything else is a
/// layout this plugin does not implement.
fn melEdgesSupported(spect: std.json.ObjectMap) bool {
    if (spect.get("fmin")) |v| {
        const zero = switch (v) {
            .integer => |i| i == 0,
            .float => |f| f == 0.0,
            else => false,
        };
        if (!zero) return false;
    }
    if (spect.get("fmax")) |v| {
        const none = v == .null or (v == .string and std.mem.eql(u8, v.string, "None"));
        if (!none) return false;
    }
    return true;
}

/// Reads `config.json` alone, which is what `billRequest` reads. A missing file gives the published defaults.
pub fn readRootConfig(io: std.Io, alloc: std.mem.Allocator, model_dir: []const u8) !Config {
    const path = try std.fmt.allocPrint(alloc, "{s}/config.json", .{model_dir});
    defer alloc.free(path);
    const f = std.Io.Dir.openFileAbsolute(io, path, .{}) catch return Config{};
    defer f.close(io);
    var rb: [4096]u8 = undefined;
    var rs = f.reader(io, &rb);
    const txt = try rs.interface.allocRemaining(alloc, .limited(4 << 20));
    defer alloc.free(txt);
    return parseConfig(alloc, txt);
}

/// The manifest facts read from `model_dir/model_manifest.json`.
pub const Manifest = struct {
    /// The pack's source revision. A speaker cache built from another revision is refused by name.
    source_revision: []const u8 = "",
    /// `tokenizer.filename` and `tokenizer.vocab_size`, as `build_v25_manifest` in `model_manifest.py` writes
    /// them. Null means the published defaults.
    tokenizer_name: ?[]const u8 = null,
    tokenizer_vocab: ?usize = null,
};

/// Reads `model_dir/model_manifest.json`. A missing file returns `error.FileNotFound`, and an unparseable one
/// returns `error.BadPackConfig`.
pub fn readManifest(io: std.Io, alloc: std.mem.Allocator, model_dir: []const u8) !Manifest {
    return readManifestFields(io, alloc, model_dir, true);
}

/// `source_revision` as `readManifest` reads it, for a caller that does not need the tokenizer facts.
pub fn readSourceRevision(io: std.Io, alloc: std.mem.Allocator, model_dir: []const u8) ![]const u8 {
    return (try readManifestFields(io, alloc, model_dir, false)).source_revision;
}

fn readManifestFields(io: std.Io, alloc: std.mem.Allocator, model_dir: []const u8, comptime with_tokenizer: bool) !Manifest {
    const path = try std.fmt.allocPrint(alloc, "{s}/model_manifest.json", .{model_dir});
    defer alloc.free(path);
    const f = try std.Io.Dir.openFileAbsolute(io, path, .{});
    defer f.close(io);
    var rb: [8192]u8 = undefined;
    var rs = f.reader(io, &rb);
    const txt = try rs.interface.allocRemaining(alloc, .limited(1 << 20));
    defer alloc.free(txt);
    var parsed = std.json.parseFromSlice(std.json.Value, alloc, txt, .{}) catch return error.BadPackConfig;
    defer parsed.deinit();
    const v = parsed.value;
    var m = Manifest{};
    if (pack_claims.path(v, &.{"source_revision"})) |r| {
        if (r == .string) m.source_revision = try alloc.dupe(u8, r.string);
    }
    if (with_tokenizer) {
        if (pack_claims.path(v, &.{ "tokenizer", "filename" })) |name| {
            if (name == .string) m.tokenizer_name = try alloc.dupe(u8, name.string);
        }
        if (pack_claims.path(v, &.{ "tokenizer", "vocab_size" })) |vs| {
            if (vs == .integer and vs.integer > 0 and vs.integer <= std.math.maxInt(u32)) m.tokenizer_vocab = @intCast(vs.integer);
        }
    }
    return m;
}

fn readDirConfig(dir: *const abi.PackDir) !Config {
    var buf: [1 << 20]u8 = undefined;
    var len: usize = 0;
    const v = dir.read(dir.ctx, abi.Str.of("config.json"), &buf, buf.len, &len);
    if (v.code != .ok) return error.BadPackConfig;
    const gpa = std.heap.c_allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, buf[0..len], .{});
    defer parsed.deinit();
    return parseFromValue(parsed.value);
}

/// The longest reference a speaker cache can carry, which is w2v-bert-2.0's 15 s cap in mel frames at 22 050 Hz
/// over hop 256. The bill's worst case assumes it.
pub const ref_max_mel_frames: u64 = 1292;

/// What a WAV reference costs above an `.npz` one. It is the front end's transient peak over a 15 s reference,
/// with the DSP and neural passes together, plus the resampler kernels that stay after the pass. The numbers
/// were measured on an M1 Max with `mlx_get_peak_memory` at cache limit 0, by `zig build fe-bill`. The peak is
/// 705 MiB at 16 kHz and rises to 728 MiB at 384 kHz, which is 764 003 889 bytes. That is the worst of eighteen
/// rates from 8 kHz. The first WAV reference's load peaks 698 MiB above what stays resident. The largest kernel
/// at 384 kHz is 1.6 MiB. The two kernels the front end keeps are at most 16 MiB each, see `max_kernel_taps` in
/// `ref_fe/ref_dsp.zig`, so 728 + 32 rounds up to 768 MiB.
pub const ref_fe_transient_bytes: u64 = 768 << 20;

/// The Qwen classifier's transient above its 604 MiB of resident weights. It was measured in ReleaseFast on an
/// M1 Max with `zig build emo`. The MLX peak was 630 MiB for 74/75-token prompts, and 888 MiB for 1024 prompt
/// tokens and 128 generated tokens. The 320 MiB term is an upper bound on that transient. `billLoad` already
/// counts the weights.
pub const qwen_emotion_transient_bytes: u64 = 320 << 20;

/// The conditioning encoders' transient above the resident weights. It occurs once per request and once more
/// for an emotion reference, as the speaker embedding and the emotion vector of `emo_vec.zig` are computed over
/// the reference's conditioning rows. It was measured in ReleaseFast on an M1 Max with `zig build synth`, as
/// MLX's peak over the evaluation with every weight resident. The peak was 185 MiB at 199 rows, a 4.0 s
/// reference, 495 MiB at 643 rows, 12.9 s, and 571 MiB at 749 rows, 15 s. A line through those points starts
/// at 45 MiB and adds 0.7 MiB a row. A 12.9 s speaker reference beside a 15 s emotion reference reached 922 MiB.
/// A reference keeps at most 15 s, about 750 rows, so 64 MiB plus 800 KiB a row bound the transient.
pub const conditioning_transient_bytes: u64 = (64 << 20) + 750 * (800 << 10);

/// The largest `duration_factor` a request may name. The mel length and the bill below grow with it, and 8 is the
/// ceiling this plugin was sized for. `plugin.zig` refuses any value outside (0, 8] by name before any work.
pub const duration_factor_max: f64 = 8.0;

/// The most Euler steps a request may name. Upstream sets no ceiling. Past a few dozen, the steps only cost time.
pub const diffusion_steps_max: u32 = 1000;

/// The longest silence a request may leave between two segments, in milliseconds. Upstream sets no ceiling. Each
/// segment boundary adds one silence to the output buffer.
pub const interval_silence_max_ms: u32 = 10_000;

/// The mel frames one segment may draw. They come from the length regulator's target,
/// `2 · codes · 1.72 · duration_factor`. The DiT's and the vocoder's activations grow with the segment, so
/// `plugin.zig` refuses a longer one by name with `MelTooLong` and never attempts it. 4096 frames are 47 s. In
/// the measured runs, which had 19 to 84 text tokens, a segment drew 17.5 to 19.7 frames a text token. So a
/// segment of the default 120 text tokens draws about 2300 frames at `duration_factor` 1.
pub const max_generated_frames: u64 = 4096;

const wav_b64_prefix = "UklGR";

/// What a request holds above the resident weights, one segment at a time. The terms are:
///   - The GPT's prefill over a whole segment, which is one block's intermediates because the blocks are
///     evaluated one at a time, and the KV cache over its whole run, with K and V per layer as f32[dim] per
///     sequence row.
///   - The conditioning prefix rows, the codec decode's latent chain, the CFM's f32 ODE state and the BigVGAN
///     waveform.
///   - The larger of two stage transients, the DiT's activations with four blocks per eval and the vocoder's.
///     The stages run one after the other, each with its own graph.
///   - The conditioning encoders' transient, once for each reference the request conditions on.
///   - A WAV reference's front end.
///   - The output buffer. Every segment's waveform and the silence between them collect on the host until the
///     WAV is encoded.
/// The frame budget comes from the body's `max_mel_tokens` and `duration_factor`, cut at
/// `max_generated_frames`. The engine refuses a request past the pack's ceiling at step time, and the bill uses
/// the same cut, so admission does not under-count.
pub fn billRequest(dir: *const abi.PackDir, m: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
    _ = m;
    // Config reads go through the host's PackDir interface. The engine reads the same file directly at load,
    // because MLX code may not import the host.
    const cfg = readDirConfig(dir) catch Config{};
    const raw = body.slice();
    const hints = parseBodyHints(raw, cfg.max_mel_tokens) orelse BodyHints{
        .max_mel_tokens = cfg.max_mel_tokens,
        .text_len = cfg.max_text_tokens,
        .duration_factor = 1.0,
        .emotion_ref = true,
        // This covers a body past the hint parse's 256 KiB or one that does not parse. A WAV reference cannot
        // hide, because a JSON string opens on the base64 of "RIFF", and the whole body is an upper bound of
        // that base64.
        .wav_ref_b64 = if (std.mem.indexOf(u8, raw, "\"" ++ wav_b64_prefix) != null) raw.len else 0,
    };
    const codes: u64 = @min(@as(u64, hints.max_mel_tokens), cfg.max_mel_tokens);
    const latent: u64 = 2 * codes;
    const drawn: u64 = @intFromFloat(@ceil(2.0 * @as(f64, @floatFromInt(codes)) * 1.72 * hints.duration_factor));
    const L: u64 = @min(drawn, max_generated_frames);
    const mel_len: u64 = ref_max_mel_frames + L;
    const seq: u64 = 3 + @min(@as(u64, hints.text_len), cfg.max_text_tokens) + 2 + codes;
    const dim: u64 = cfg.dim;
    const cond_bytes = 3 * dim * 4;
    const kv_bytes = @as(u64, cfg.layers) * 2 * dim * seq * 4;
    const codec_bytes = (codes + latent) * @as(u64, cfg.codec_hidden) * 4;
    const cfm_bytes = 3 * 80 * mel_len * 4;
    const wave_bytes = mel_len * @as(u64, cfg.mel_hop) * 4;
    const row_bytes = cond_bytes + kv_bytes + codec_bytes + cfm_bytes + wave_bytes;
    // The GPT's prefill over a whole segment, with fused layer norms and attention and so no score tensor. This
    // is a block's intermediates over the prompt, and `forwardBlocks` in `gpt.zig` evaluates one block at a
    // time. A segment is at most the pack's text budget beside its specials. It was measured on an M1 Max with
    // `zig build synth`, as MLX's peak at the prefill's end less its live set there: 50 MiB at 26 rows, 56 MiB
    // at 112 rows, 127 MiB at about 380 rows and 143 MiB at about 450.
    const prompt: u64 = @min(seq, 6 + @as(u64, cfg.max_text_tokens));
    const prefill_bytes: u64 = (96 << 20) + prompt * (256 << 10);
    // The DiT's activations over the prompt and the segment, with T = mel_len. `eval_every` in `s2mel.zig`
    // evaluates four blocks per eval, with fused attention and so no score tensor. It was measured on an M1 Max
    // with `zig build synth`, as MLX's peak over the stage less its live set before: 724 MiB at T = 1331,
    // 1328 MiB at 2449, 1643 MiB at 3044 and 2004 MiB at 5132.
    const cfm_dit_bytes: u64 = (512 << 20) + mel_len * (400 << 10);
    // The vocoder's term is linear in the drawn frames. Its anti-aliased activations run as two Metal kernels
    // on a Metal stream in `bigvgan.zig`. Measured the same way, it was 1641 MiB at 1207 frames, 1823 MiB at
    // 1341, 3648 MiB at 2683 and 5470 MiB at 4024, which is 1.36 MiB a frame.
    const vocoder_bytes: u64 = (128 << 20) + L * 15 * (1 << 20) / 10;
    // A WAV reference runs the front end, so it pays the measured transient peak and the host memory its bytes
    // hold while the decoded PCM is live. That memory is the parsed body's copy of the base64, 1x, the decoded
    // bytes, at most 3/4 of it, and the PCM. The kit's decoder materializes the whole file as f32 before the
    // 15 s cut, so the PCM is at most twice the decoded bytes.
    const ref_bytes: u64 = if (hints.wav_ref_b64 > 0) ref_fe_transient_bytes + hints.wav_ref_b64 * 13 / 4 else 0;
    // The output buffer holds every segment's f32 waveform and the silence after it on the host until the WAV
    // is encoded. The segment count is the pack's whole text budget divided by the body's per-segment budget.
    // That is an upper bound however the text splits, because the frontend may lengthen the text, so its bytes
    // are no bound on its tokens. The list's spare capacity and the PCM16 copy take the bytes to two and a half
    // times.
    const segments = @max(1, (@as(u64, cfg.max_text_tokens) + hints.max_text_tokens_per_segment - 1) / hints.max_text_tokens_per_segment);
    const silence_samples: u64 = (segments - 1) * hints.interval_silence_ms * @as(u64, cfg.sample_rate) / 1000;
    const out_bytes = (segments * wave_bytes + silence_samples * 4) * 5 / 2;
    const conditioning_bytes: u64 = conditioning_transient_bytes * @as(u64, if (hints.emotion_ref) 2 else 1);
    const qwen_bytes: u64 = if (hints.qwen_emotion) qwen_emotion_transient_bytes else 0;
    const slack_bytes: u64 = row_bytes / 4 + (128 << 20);
    return row_bytes + prefill_bytes + @max(cfm_dit_bytes, vocoder_bytes) + conditioning_bytes + ref_bytes + out_bytes + qwen_bytes + slack_bytes;
}

const BodyHints = struct {
    max_mel_tokens: u64,
    text_len: u64,
    duration_factor: f64,
    wav_ref_b64: u64 = 0,
    max_text_tokens_per_segment: u64 = 120,
    interval_silence_ms: u64 = 0,
    qwen_emotion: bool = false,
    emotion_ref: bool = false,
};

/// A cheap read of the body's `max_mel_tokens`, text length and `duration_factor`. Returns null if the JSON does
/// not parse. The engine then refuses the request by name inside `step`, and the bill defaults to the worst-case
/// frame budget.
fn parseBodyHints(body: []const u8, default_max: u32) ?BodyHints {
    if (body.len == 0) return null;
    var fba_buf: [256 << 10]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&fba_buf);
    const v = std.json.parseFromSliceLeaky(std.json.Value, fba.allocator(), body, .{}) catch return null;
    if (v != .object) return null;
    const o = v.object;
    const text = o.get("text") orelse o.get("input") orelse return null;
    if (text != .string) return null;
    var max_mel: u64 = default_max;
    if (o.get("max_mel_tokens")) |f| {
        if (f == .integer and f.integer > 0) max_mel = @min(default_max, @as(u64, @intCast(f.integer)));
    }
    var per_segment: u64 = 120;
    if (o.get("max_text_tokens_per_segment")) |f| {
        if (f == .integer and f.integer > 0) per_segment = @intCast(f.integer);
    }
    var silence_ms: u64 = 0;
    if (o.get("interval_silence")) |f| {
        // A request past `interval_silence_max_ms` is refused by name before any work, so that silence bills as none.
        if (f == .integer and f.integer > 0 and f.integer <= interval_silence_max_ms) silence_ms = @intCast(f.integer);
    }
    var duration_factor: f64 = 1.0;
    var wav_ref_b64: u64 = 0;
    for ([_][]const u8{ "ref_audio", "emotion_ref_audio" }) |k| {
        if (o.get(k)) |f| {
            if (f == .string and std.mem.startsWith(u8, f.string, wav_b64_prefix)) wav_ref_b64 += f.string.len;
        }
    }
    var emotion_ref = false;
    if (o.get("emotion_ref_audio")) |f| emotion_ref = f != .null;
    if (o.get("duration_factor")) |f| {
        if (f == .integer) duration_factor = @floatFromInt(f.integer);
        if (f == .float) duration_factor = f.float;
    }
    // `plugin.zig` refuses a `duration_factor` outside (0, duration_factor_max] by name before any work, so it
    // bills as the default. The factor is read raw because a negative or huge one makes the mel length a float
    // that no integer holds.
    if (!(duration_factor > 0.0 and duration_factor <= duration_factor_max)) duration_factor = 1.0;
    return .{ .max_mel_tokens = max_mel, .text_len = text.string.len, .duration_factor = duration_factor, .wav_ref_b64 = wav_ref_b64, .max_text_tokens_per_segment = per_segment, .interval_silence_ms = silence_ms, .qwen_emotion = keys.qwenTrigger(o) != null, .emotion_ref = emotion_ref };
}

pub fn caps(dir: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    _ = dir;
    out.* = .{ .routes = .{ .speech = true } };
}

pub fn billLoad(dir: *const abi.PackDir, m: *const abi.Machine) callconv(.c) u64 {
    _ = m;
    return bill.safetensorsIn(dir, "");
}

const testing = std.testing;

const real_pack =
    \\{"dataset":{"bpe_model":"multilingual_zh_ja_yue_char_del.tiktoken","mel":{"hop_length":256,"mel_fmin":0,
    \\ "n_fft":1024,"n_mels":100,"normalize":false,"sample_rate":24000,"win_length":1024},"sample_rate":24000,
    \\ "squeeze":false,"tokenizer_type":"tiktoken"},
    \\ "emo_matrix":"feat2.pt","emo_num":[3,17,2,8,4,5,10,24],
    \\ "gpt":{"condition_type":"conformer_perceiver","heads":20,"layers":24,"max_mel_tokens":1815,
    \\  "max_text_tokens":600,"mel_length_compression":1024,"model_dim":1280,"number_mel_codes":8194,
    \\  "number_text_tokens":60509,"start_mel_token":8192,"start_text_token":0,"stop_mel_token":8193,
    \\  "stop_text_token":1,"train_solo_embeddings":false,"use_mel_codes_as_input":true},
    \\ "s2mel":{"DiT":{"depth":13,"hidden_dim":512,"in_channels":80,"num_heads":8,
    \\   "final_layer_type":"wavenet","long_skip_connection":true,"uvit_skip_connection":true},
    \\  "length_regulator":{"channels":512,"in_channels":1024,"sampling_ratios":[1,1,1,1]},
    \\  "preprocess_params":{"spect_params":{"fmax":"None","fmin":0,"hop_length":256,"n_fft":1024,
    \\   "n_mels":80,"win_length":1024},"sr":22050},
    \\  "style_encoder":{"dim":192},
    \\  "wavenet":{"dilation_rate":1,"hidden_dim":512,"kernel_size":5,"num_layers":8}},
    \\ "semantic_codec":{"codebook_dim":8,"codebook_size":8192,"frame_rate":25,"hidden_size":1024,
    \\  "vocos_dim":384,"vocos_intermediate_dim":2048,"vocos_num_layers":12},
    \\ "supported_languages":["zh","en","ja","es","ar"],"version":2.5,
    \\ "vocoder":{"name":"bigvgan_generator.pt","type":"bigvgan"}}
;

test "parseConfig: the published pack's config.json reads as-is" {
    const cfg = try parseConfig(testing.allocator, real_pack);
    try testing.expectEqual(@as(u32, 1280), cfg.dim);
    try testing.expectEqual(@as(u32, 20), cfg.heads);
    try testing.expectEqual(@as(u32, 24), cfg.layers);
    try testing.expectEqual(@as(u32, 60509), cfg.text_vocab);
    try testing.expectEqual(@as(u32, 8194), cfg.mel_codes);
    try testing.expectEqual(@as(u32, 8192), cfg.start_mel);
    try testing.expectEqual(@as(u32, 8193), cfg.stop_mel);
    try testing.expectEqual(@as(u32, 1815), cfg.max_mel_tokens);
    try testing.expectEqual(@as(u32, 8192), cfg.codebook_size);
    try testing.expectEqual(@as(u32, 8), cfg.codebook_dim);
    try testing.expectEqual(@as(u32, 12), cfg.vocos_layers);
    try testing.expectEqual(@as(u32, 13), cfg.s2mel_depth);
    try testing.expectEqual(@as(u32, 512), cfg.s2mel_hidden);
    try testing.expectEqual(@as(u32, 8), cfg.wavenet_layers);
    try testing.expectEqual(@as(u32, 192), cfg.style_dim);
    try testing.expectEqual(@as(u32, 80), cfg.mel_bands);
    try testing.expectEqual(@as(u32, 256), cfg.mel_hop);
    // The output rate comes from s2mel.preprocess_params, not the retired dataset section.
    try testing.expectEqual(@as(u32, 22050), cfg.sample_rate);
    try testing.expectEqual(@as(usize, 73), cfg.emoRows());
    try testing.expect(cfg.supportedLayout());
}

test "parseConfig: a fixture pack states only what it shrinks" {
    const cfg = try parseConfig(testing.allocator,
        \\{"gpt":{"model_dim":64,"heads":2,"layers":2,"number_text_tokens":300,
        \\  "max_mel_tokens":12,"max_text_tokens":64},
        \\ "semantic_codec":{"vocos_dim":64,"vocos_intermediate_dim":256,"vocos_num_layers":2},
        \\ "s2mel":{"DiT":{"hidden_dim":32,"depth":1,"num_heads":2},
        \\  "wavenet":{"num_layers":2,"hidden_dim":32},
        \\  "length_regulator":{"channels":32},
        \\  "preprocess_params":{"sr":22050,"spect_params":{"n_mels":80,"hop_length":256}}}}
    );
    try testing.expectEqual(@as(u32, 2), cfg.layers);
    try testing.expectEqual(@as(u32, 64), cfg.dim);
    try testing.expectEqual(@as(u32, 12), cfg.max_mel_tokens);
    try testing.expectEqual(@as(u32, 32), cfg.s2mel_hidden);
    try testing.expect(cfg.supportedLayout());
}

test "parseConfig: a layout the engine does not implement is refused by name" {
    // The mel ids must name the codebook: a head that wide cannot gather that codebook.
    try testing.expectError(error.UnsupportedIndexttsGeometry, parseConfig(testing.allocator,
        \\{"gpt":{"number_mel_codes":4096,"start_mel_token":8192,"stop_mel_token":8193},
        \\ "semantic_codec":{"codebook_size":8192,"codebook_dim":8}}
    ));
    // The codec's codebook is 8-wide, because the factorized RVQ decode gathers 8 floats a code.
    try testing.expectError(error.UnsupportedIndexttsGeometry, parseConfig(testing.allocator,
        \\{"semantic_codec":{"codebook_size":8192,"codebook_dim":4}}
    ));
    // The mel chain pins 80 bands over hop 256 at 22 050 Hz.
    try testing.expectError(error.UnsupportedIndexttsGeometry, parseConfig(testing.allocator,
        \\{"s2mel":{"preprocess_params":{"sr":24000,"spect_params":{"n_mels":80,"hop_length":256}}}}
    ));
    try testing.expectError(error.UnsupportedIndexttsGeometry, parseConfig(testing.allocator,
        \\{"s2mel":{"preprocess_params":{"sr":22050,"spect_params":{"n_mels":100,"hop_length":256}}}}
    ));
    for ([_][]const u8{
        "{\"s2mel\":{\"preprocess_params\":{\"spect_params\":{\"n_fft\":2048}}}}",
        "{\"s2mel\":{\"preprocess_params\":{\"spect_params\":{\"win_length\":512}}}}",
        "{\"s2mel\":{\"preprocess_params\":{\"spect_params\":{\"fmin\":20}}}}",
        "{\"s2mel\":{\"preprocess_params\":{\"spect_params\":{\"fmax\":7600}}}}",
    }) |json| {
        try testing.expectError(error.UnsupportedIndexttsGeometry, parseConfig(testing.allocator, json));
    }
    // "No upper edge" parses in both spellings: the published string "None" from the first test's config, and
    // JSON null.
    try testing.expect((try parseConfig(testing.allocator,
        \\{"s2mel":{"preprocess_params":{"spect_params":{"fmax":null,"fmin":0}}}}
    )).supportedLayout());
    // A pack version other than 2.5 would be decoded wrong, so it is refused.
    try testing.expectError(error.UnsupportedIndexttsGeometry, parseConfig(testing.allocator,
        \\{"version":3.0}
    ));
    try testing.expectError(error.UnsupportedIndexttsGeometry, parseConfig(testing.allocator,
        \\{"gpt":{"model_dim":1281,"heads":20}}
    ));
    // An emo_num of the wrong length is a bad JSON shape, not a geometry.
    try testing.expectError(error.BadPackConfig, parseConfig(testing.allocator,
        \\{"emo_num":[3,17]}
    ));
}

test "claims: the manifest marker claims an IndexTTS-2.5 pack whose GPT is packed as the loader reads it, by type when it names indextts25; nothing else" {
    const claim = struct {
        /// A 2.5 IndexTTS manifest whose `quantization` is `q`, in a pack whose config.json `model_type` is `model_type`.
        fn of(q: []const u8, model_type: abi.Str) abi.Claim {
            var buf: [160]u8 = undefined;
            const manifest = std.fmt.bufPrint(&buf, "{{\"model_family\":\"IndexTTS\",\"model_version\":\"2.5\",\"quantization\":{s}}}", .{q}) catch unreachable;
            const ours: @import("mlx_serve").sdk.fixture.MemDir = .{ .files = &.{
                .{ .name = "model_manifest.json", .bytes = manifest },
            } };
            const dir = ours.packDir();
            return claims(model_type, &dir);
        }
    }.of;
    const none: abi.Str = .{};
    const named: abi.Str = abi.Str.of("indextts25");
    // A GPT in groups of 64 at every width of `gpt_bit_widths` claims the pack. The published pack is the 8-bit
    // one with no `model_type`, and config.json naming the family adds the by-type claim, so a host's model
    // list shows it as served.
    for (gpt_bit_widths) |bits| {
        var q: [64]u8 = undefined;
        const quant = try std.fmt.bufPrint(&q, "{{\"bits\":{d},\"component\":\"gpt\",\"group_size\":64}}", .{bits});
        try testing.expectEqual(abi.Claim.by_marker, claim(quant, none));
        try testing.expectEqual(abi.Claim.by_type, claim(quant, named));
    }
    // A pack whose marker is ours and whose config.json names another model_type keeps the marker claim, so the
    // plugin that owns that name takes the pack.
    try testing.expectEqual(abi.Claim.by_marker, claim("{\"bits\":8,\"component\":\"gpt\",\"group_size\":64}", abi.Str.of("another_tts")));
    // The converter writes `quantization: null` for an fp16 pack, which has no packed tensors. If the plugin
    // claimed such a pack, its load would fail on the first one, whatever name its config.json carries. The same
    // holds for a bit width or a component the loader does not read.
    try testing.expectEqual(abi.Claim.no, claim("null", none));
    try testing.expectEqual(abi.Claim.no, claim("null", named));
    try testing.expectEqual(abi.Claim.no, claim("{\"bits\":16,\"component\":\"gpt\",\"group_size\":64}", named));
    try testing.expectEqual(abi.Claim.no, claim("{\"bits\":8,\"component\":\"codec\",\"group_size\":64}", named));
    const stranger: @import("mlx_serve").sdk.fixture.MemDir = .{ .files = &.{
        .{ .name = "model_manifest.json", .bytes = "{\"model_family\":\"IndexTTS\",\"model_version\":\"3.0\"}" },
    } };
    const sdir = stranger.packDir();
    try testing.expectEqual(abi.Claim.no, claims(none, &sdir));
    try testing.expectEqual(abi.Claim.no, claims(named, &sdir));
    const empty: @import("mlx_serve").sdk.fixture.MemDir = .{ .files = &.{} };
    const edir = empty.packDir();
    try testing.expectEqual(abi.Claim.no, claims(none, &edir));
    try testing.expectEqual(abi.Claim.no, claims(named, &edir));
}

fn noDir() abi.PackDir {
    const V = abi.Verdict{};
    return .{
        .ctx = null,
        .exists = struct {
            fn f(_: ?*anyopaque, _: abi.Str) callconv(.c) bool {
                return false;
            }
        }.f,
        .read = struct {
            fn f(_: ?*anyopaque, _: abi.Str, _: [*]u8, _: usize, _: *usize) callconv(.c) abi.Verdict {
                return V;
            }
        }.f,
        .safetensors_header = struct {
            fn f(_: ?*anyopaque, _: abi.Str, _: [*]u8, _: usize, _: *usize) callconv(.c) abi.Verdict {
                return V;
            }
        }.f,
        .list = struct {
            fn f(_: ?*anyopaque, _: abi.Str, _: [*]u8, _: usize, _: *usize) callconv(.c) abi.Verdict {
                return V;
            }
        }.f,
        .file_bytes = struct {
            fn f(_: ?*anyopaque, _: abi.Str) callconv(.c) u64 {
                return 0;
            }
        }.f,
    };
}

test "billRequest: a tiny request bills its own run; the worst case stays bounded" {
    const mib = 1 << 20;
    const dir = noDir();
    const tiny = billRequest(&dir, &.{}, abi.Str.of("{\"input\":\"hi\",\"max_mel_tokens\":9}"));
    try testing.expect(tiny > 0);
    const worst = billRequest(&dir, &.{}, abi.Str.of("{\"input\":\"x\",\"max_mel_tokens\":1815}"));
    // The worst case is 1815 codes beside a 15 s reference, cut at `max_generated_frames`. The vocoder's
    // activations at 4096 frames are 128 MiB and 1.5 MiB a frame, 6.3 GiB. The DiT's at 5388 frames are
    // 512 MiB and 400 KiB a frame, 2.6 GiB. The two never overlap, so the bill takes the larger, with the
    // prefill, the KV cache, the conditioning and the output buffer. The total is between 7 and 9 GiB. The
    // measured peaks under it are 5470 MiB of vocoder transient at 4024 frames and 571 MiB of conditioning at
    // 749 rows.
    // A tiny request of 9 codes and 31 frames bills the DiT's 1.0 GiB, the conditioning's 650 MiB and the
    // prefill's 100 MiB, between 1.5 and 2.5 GiB.
    try testing.expect(worst > tiny);
    try testing.expect(worst < 9 * 1024 * mib);
    try testing.expect(worst > 7 * 1024 * mib);
    try testing.expect(tiny < 5 * 512 * mib);
    try testing.expect(tiny > 3 * 512 * mib);
    try testing.expect(billRequest(&dir, &.{}, abi.Str.of("{oops")) >= worst);
    try testing.expectEqual(worst, billRequest(&dir, &.{}, abi.Str.of("{\"input\":\"x\",\"max_mel_tokens\":1815}")));
    inline for (.{ "-1", "0", "9", "1e308", "1e999", "\"2\"", "null" }) |df| {
        const body = "{\"input\":\"x\",\"max_mel_tokens\":1815,\"duration_factor\":" ++ df ++ "}";
        try testing.expectEqual(worst, billRequest(&dir, &.{}, abi.Str.of(body)));
    }
    // Inside (0, 8] the factor stretches the segment until the cap. At the cap it no longer changes the bill,
    // because a longer segment is refused by name.
    const short = "{\"input\":\"x\",\"max_mel_tokens\":100";
    try testing.expect(billRequest(&dir, &.{}, abi.Str.of(short ++ ",\"duration_factor\":1}")) < billRequest(&dir, &.{}, abi.Str.of(short ++ ",\"duration_factor\":2}")));
    try testing.expectEqual(worst, billRequest(&dir, &.{}, abi.Str.of("{\"input\":\"x\",\"max_mel_tokens\":1815,\"duration_factor\":8}")));
    try testing.expect(billRequest(&dir, &.{}, abi.Str.of(short ++ ",\"duration_factor\":8}")) < worst);
    // The output buffer bills more with more segments or with silence between them. A silence past the ceiling is
    // refused by name before any work and bills as none.
    try testing.expect(billRequest(&dir, &.{}, abi.Str.of("{\"input\":\"x\",\"max_text_tokens_per_segment\":1}")) > worst);
    try testing.expect(billRequest(&dir, &.{}, abi.Str.of("{\"input\":\"x\",\"interval_silence\":200}")) > worst);
    try testing.expectEqual(worst, billRequest(&dir, &.{}, abi.Str.of("{\"input\":\"x\",\"interval_silence\":10001}")));
    // An emotion reference runs the conditioning encoders over a second reference's rows. A JSON null is no
    // reference.
    const plain100 = billRequest(&dir, &.{}, abi.Str.of("{\"input\":\"x\",\"max_mel_tokens\":100}"));
    try testing.expectEqual(plain100 + conditioning_transient_bytes, billRequest(&dir, &.{}, abi.Str.of("{\"input\":\"x\",\"max_mel_tokens\":100,\"emotion_ref_audio\":\"UEsDBA==\"}")));
    try testing.expectEqual(plain100, billRequest(&dir, &.{}, abi.Str.of("{\"input\":\"x\",\"max_mel_tokens\":100,\"emotion_ref_audio\":null}")));
}

test "qwen emotion: each request trigger pays its measured transient, and no trigger pays nothing" {
    const dir = noDir();
    const plain = billRequest(&dir, &.{}, abi.Str.of("{\"input\":\"hi\"}"));
    const triggers = [_][]const u8{
        "{\"input\":\"hi\",\"auto_emotion\":true}",
        "{\"input\":\"hi\",\"use_emo_text\":true,\"emo_text\":\"other\"}",
        "{\"input\":\"hi\",\"emo_text\":\"other\"}",
        "{\"input\":\"hi\",\"emotion\":\"auto-qwen\"}",
        "{\"input\":\"hi\",\"emotion\":\"AUTO-QWEN\"}",
    };
    for (triggers) |body| {
        try testing.expectEqual(plain + (320 << 20), billRequest(&dir, &.{}, abi.Str.of(body)));
    }
    const inactive = [_][]const u8{
        "{\"input\":\"hi\",\"auto_emotion\":false}",
        "{\"input\":\"hi\",\"use_emo_text\":false}",
        "{\"input\":\"hi\",\"emotion\":\"happy\"}",
    };
    for (inactive) |body| try testing.expectEqual(plain, billRequest(&dir, &.{}, abi.Str.of(body)));
}

test "ref_fe: skipSynthesisDead: the codec's dead half and the front end's two files never load twice" {
    const dead = [_][]const u8{
        "encoder.embed.conv.weight",                       "down.0.conv.weight",
        "feature_projection.layer_norm.weight",            "feature_projection.projection.weight",
        "encoder_layers.0.ffn1.intermediate_dense.weight", "encoder_layers.16.final_layer_norm.bias",
        "xvector.tdnn.linear.weight",                      "xvector.block3.tdnnd16.cam_layer.linear2.bias",
        "head.conv1.weight",                               "head.layer2.1.shortcut.0.weight",
    };
    for (dead) |k| try testing.expect(skipSynthesisDead(k));
    // Every tensor the engine reads stays loaded. The dot after each prefix keeps these keys out of the dead set.
    const live = [_][]const u8{
        "decoder.model.0.conv.weight",                "quantizer.rq.layers.0.weight",
        "gpt.h.0.attn.c_attn.weight",                 "gpt.h.0.attn.c_attn.scales",
        "mel_head.weight",                            "text_head.weight",
        "emo_conditioning_encoder.embed.conv.weight", "emo_conditioning_encoder.encoders.0.conv_module.depthwise_conv.weight",
        "spk_emb_proj.weight",                        "cfm.estimator.length_regulator.content_in_proj.weight",
        "length_regulator.content_in_proj.weight",    "length_regulator.model.0.weight",
        "cfm.estimator.cond_x_merge_linear.weight",
        "conv_pre.conv.weight",                       "ups.0.conv.weight",
    };
    for (live) |k| try testing.expect(!skipSynthesisDead(k));
}

test "ref_fe: hasFrontendFiles: all three files make a pack take WAV references, nothing less does" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    try testing.expect(!hasFrontendFiles(testing.io, dir));
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "w2v_bert.safetensors", .data = "" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "campplus.safetensors", .data = "" });
    try testing.expect(!hasFrontendFiles(testing.io, dir));
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "stats.npz", .data = "" });
    try testing.expect(hasFrontendFiles(testing.io, dir));
    try testing.expect(!hasFrontendFiles(testing.io, "/no/such/pack/dir"));
}

test "ref_fe: billRequest: a WAV reference pays the front end's transient peak and its PCM; a cache does not" {
    const dir = noDir();
    const cache = billRequest(&dir, &.{}, abi.Str.of("{\"input\":\"hi\",\"ref_audio\":\"UEsDBA==\"}"));
    try testing.expectEqual(cache, billRequest(&dir, &.{}, abi.Str.of("{\"input\":\"hi\"}")));
    // 12 base64 characters bill as the parsed copy, 12 bytes, at most 9 decoded bytes and at most 18 as f32,
    // which is 13/4 of the base64.
    const wav = billRequest(&dir, &.{}, abi.Str.of("{\"input\":\"hi\",\"ref_audio\":\"UklGRwAAAA==\"}"));
    try testing.expectEqual(cache + ref_fe_transient_bytes + 39, wav);
    // Both fields as WAV bill each its own bytes, the front end's peak once and the conditioning's transient twice.
    const both = billRequest(&dir, &.{}, abi.Str.of("{\"input\":\"hi\",\"ref_audio\":\"UklGRwAAAA==\",\"emotion_ref_audio\":\"UklGRwAAAA==\"}"));
    try testing.expectEqual(cache + ref_fe_transient_bytes + 78 + conditioning_transient_bytes, both);

    // Past the hint parse's 256 KiB the WAV is still billed. The whole body stands in for its base64, on top of
    // the worst-case frame budget that an unparsed body always gets.
    var big: [300 << 10]u8 = @splat('A');
    big[0] = '{';
    big[big.len - 1] = '}';
    const big_cache = billRequest(&dir, &.{}, abi.Str.of(&big));
    try testing.expect(std.mem.indexOf(u8, &big, "\"UklGR") == null);
    const opener = "{\"input\":\"hi\",\"ref_audio\":\"UklGR";
    @memcpy(big[0..opener.len], opener);
    big[big.len - 2] = '"';
    try testing.expectEqual(big_cache + ref_fe_transient_bytes + big.len * 13 / 4, billRequest(&dir, &.{}, abi.Str.of(&big)));
}

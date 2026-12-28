const std = @import("std");
const abi = @import("mlx_serve").abi.media;
const sdk = @import("mlx_serve").sdk;
const fields = @import("vendored/config_fields.zig");
const pack_claims = @import("vendored/pack_claims.zig");
const log = @import("mlx_serve").log;

pub const plugin = @import("mlx_serve").sdk.plugin.Plugin{
    .name = "breeze_tts",
    .kind = .media,
    .claims = &model_types,
    .gate_models = &.{
        "mlx-community/Breeze-TTS-2-mlx-bf16",
        "mlx-community/Breeze-TTS-2-mlx",
        "mlx-community/Breeze-TTS-2-mlx-8bit",
        "mlx-community/Breeze-TTS-2-mlx-4bit",
        "Shoof/Gust-Breeze-TTS-2-MLX-Realtime",
    },
};

pub const model_types = [_][]const u8{"breeze_tts"};

pub const claims = sdk.mediaClaimsByType(&model_types);

/// The Mimi codec lives in `audio_tokenizer/`. A partial pull can miss the subdir.
pub const required_file = "audio_tokenizer/model.safetensors";

const SENT: u32 = std.math.maxInt(u32);

/// The pack's weight quantization scheme (`config.json` `quantization.mode`).
pub const QuantMode = enum { none, affine, mxfp4, mxfp8, nvfp4 };

/// The number of codebooks a frame carries, 1 semantic and 15 acoustic. The engine's frame loop implements
/// this width.
pub const frame_codebooks: u32 = 16;

/// The frame ceiling of a request for a pack whose `generation_config.json` states no positive
/// `max_new_tokens`. 1500 frames take 120 s at 12.5 frames a second and leave 548 of the published
/// 2048 positions for the prompt.
pub const published_max_frames: u32 = 1500;

/// The pack's geometry and ids, read from `config.json`. The defaults are the published Breeze-TTS-2
/// values. An omitted field keeps its default, except `codebook_size`, which the pack must state. A
/// present field must parse and must lie inside the shapes that the engine implements.
pub const Config = struct {
    audio_token_id: u32 = 262144,
    audio_eos_prompt_id: u32 = 262145,
    /// Base id of the speaker slots [S0]..[S9].
    speaker_base: u32 = 262146,
    ins_bos_id: u32 = 262156,
    ins_eos_id: u32 = 262157,
    bos_token_id: u32 = 2,
    eoi_token_id: u32 = 256000,
    te_vocab: u32 = 262158,

    num_codebooks: u32 = 16,
    audio_vocab_size: u32 = 2051,
    codebook_pad_token_id: u32 = 2050,
    /// The pack must state it, in `codec_config.codebook_size` or in the root `codebook_size`.
    codebook_size: u32 = 2048,

    te_hidden: u32 = 1152,
    te_heads: u32 = 4,
    te_kv: u32 = 1,
    te_head_dim: u32 = 256,
    te_inter: u32 = 6912,
    te_layers: u32 = 26,
    te_window: u32 = 512,
    /// Indices of the `full_attention` entries in the `layer_types` list (published pack: 5/11/17/23)
    te_full_layers: [16]u32 = .{ 5, 11, 17, 23, SENT, SENT, SENT, SENT, SENT, SENT, SENT, SENT, SENT, SENT, SENT, SENT },
    te_theta_full: f64 = 1_000_000,
    te_theta_slide: f64 = 10_000,
    /// The TE's full-attention rope divides the positions by this factor.
    /// A pack that omits it gets 1.0, which leaves the positions as they are. The published pack states 8.0.
    te_factor_full: f64 = 1.0,
    te_rms_eps: f32 = 1e-6,

    b_hidden: u32 = 2048,
    b_heads: u32 = 16,
    b_kv: u32 = 8,
    b_head_dim: u32 = 128,
    b_inter: u32 = 6144,
    b_layers: u32 = 28,
    b_theta: f64 = 1_000_000,
    b_rms_eps: f32 = 1e-6,

    d_hidden: u32 = 1024,
    d_heads: u32 = 8,
    d_kv: u32 = 2,
    d_head_dim: u32 = 128,
    d_inter: u32 = 8192,
    d_layers: u32 = 12,
    d_theta: f64 = 500_000,
    d_rms_eps: f32 = 1e-5,
    d_num_codebooks: u32 = 16,

    max_seq: u32 = 2048,
    /// The frame ceiling of a request, the pack's `generation_config.json` `max_new_tokens` when it
    /// states a positive one and else `published_max_frames`.
    max_frames: u32 = published_max_frames,

    quant_bits: u32 = 0,
    quant_group: u32 = 0,
    quant_mode: QuantMode = .none,

    pub inline fn cbVocab(self: *const Config) u32 {
        return self.audio_vocab_size;
    }

    /// Whether the engine keeps this pack's backbone and depth-decoder linears packed as stored, which MLX's
    /// quantized matmul reads directly.
    pub fn nativeLinears(self: *const Config) bool {
        return self.quant_mode == .mxfp4 and self.quant_bits == 4 and self.quant_group == 32;
    }

    /// The row of the LM head that ends a frame stream.
    pub inline fn lmEosRow(self: *const Config) u32 {
        return self.audio_vocab_size;
    }

    pub inline fn lmHeadRows(self: *const Config) u32 {
        return self.lmEosRow() + 1;
    }
};

/// Read the geometry from `config.json`. A value outside the layout that the engine implements is refused
/// by name.
pub fn parseConfig(allocator: std.mem.Allocator, json_text: []const u8) (error{BadPackConfig} || error{UnsupportedBreezeGeometry})!Config {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_text, .{}) catch return error.BadPackConfig;
    defer parsed.deinit();
    return parseFromValue(parsed.value);
}

const llama3_factor: f64 = 32.0;
const depth_rope_positions: i64 = 16;
const root_rope_positions: i64 = 1024;

/// The engine ropes both qwen stacks with plain theta. It accepts a pack's published `llama3`
/// `rope_scaling` as declared. Any other `rope_scaling` is a rotation the engine does not implement, and
/// the pack is refused by name.
fn checkRopeScaling(v: ?std.json.Value, comptime published_ompe: i64) (error{BadPackConfig} || error{UnsupportedBreezeGeometry})!void {
    const s = v orelse return;
    if (s == .null) return;
    if (s != .object) return error.BadPackConfig;
    const o = s.object;
    const rt = o.get("rope_type") orelse return error.UnsupportedBreezeGeometry;
    if (!(rt == .string and std.mem.eql(u8, rt.string, "llama3"))) return error.UnsupportedBreezeGeometry;
    const f = jsonF64(o.get("factor") orelse return error.UnsupportedBreezeGeometry) orelse return error.UnsupportedBreezeGeometry;
    if (f != llama3_factor) return error.UnsupportedBreezeGeometry;
    const ompe = o.get("original_max_position_embeddings") orelse return error.UnsupportedBreezeGeometry;
    if (ompe != .integer or ompe.integer != published_ompe) return error.UnsupportedBreezeGeometry;
}

fn jsonF64(v: std.json.Value) ?f64 {
    return switch (v) {
        .integer => |x| @floatFromInt(x),
        .float => |x| x,
        else => null,
    };
}

/// The published pack's root `codebook_size` is `null`, so a `null` states nothing.
fn statedCodebookSize(o: std.json.ObjectMap) error{BadPackConfig}!u32 {
    const cc: std.json.ObjectMap = if (o.get("codec_config")) |v| (if (v == .object) v.object else .empty) else .empty;
    const from_codec = try statedInt("codec_config.codebook_size", cc.get("codebook_size"));
    const from_root = try statedInt("codebook_size", o.get("codebook_size"));
    return from_root orelse from_codec orelse {
        log.err("[breeze] config.json states neither 'codec_config.codebook_size' nor 'codebook_size' as a positive integer; the pack is refused\n", .{});
        return error.BadPackConfig;
    };
}

fn statedInt(comptime name: []const u8, v: ?std.json.Value) error{BadPackConfig}!?u32 {
    const x = v orelse return null;
    if (x == .null) return null;
    if (x == .integer and x.integer > 0 and x.integer <= std.math.maxInt(u32)) return @intCast(x.integer);
    log.err("[breeze] config.json's '{s}' is not a positive integer; the pack is refused\n", .{name});
    return error.BadPackConfig;
}

fn parseFromValue(value: std.json.Value) (error{BadPackConfig} || error{UnsupportedBreezeGeometry})!Config {
    var cfg = Config{};
    if (value != .object) return error.BadPackConfig;
    const o = value.object;

    try fields.fill(Config, .{
        .{ "audio_token_id", "audio_token_id" },
        .{ "audio_eos_token_id", "audio_eos_prompt_id" },
        .{ "audio_vocab_size", "audio_vocab_size" },
        .{ "codebook_pad_token_id", "codebook_pad_token_id" },
        .{ "num_codebooks", "num_codebooks" },
        .{ "text_vocab_size", "te_vocab" },
        .{ "max_position_embeddings", "max_seq" },
        .{ "bos_token_id", "bos_token_id" },
    }, o, &cfg);
    cfg.codebook_size = try statedCodebookSize(o);

    const te = try fields.section(o, "text_encoder_config");
    if (te.get("eoi_token_index")) |v| {
        if (v == .integer and v.integer >= 0) cfg.eoi_token_id = @intCast(v.integer);
    }
    try fields.fill(Config, .{
        .{ "hidden_size", "te_hidden" },
        .{ "num_attention_heads", "te_heads" },
        .{ "num_key_value_heads", "te_kv" },
        .{ "head_dim", "te_head_dim" },
        .{ "intermediate_size", "te_inter" },
        .{ "num_hidden_layers", "te_layers" },
        .{ "sliding_window", "te_window" },
        .{ "rms_norm_eps", "te_rms_eps" },
    }, te, &cfg);
    if (te.get("layer_types")) |lt| if (lt == .array) {
        // The engine ropes full layers with the full theta and sliding layers with the window theta: a third
        // name would rope wrong, so only the two it implements load, and the ladder must describe every layer.
        if (lt.array.items.len != @as(usize, cfg.te_layers)) return error.BadPackConfig;
        var n: usize = 0;
        for (lt.array.items, 0..) |v, i| {
            if (v != .string) return error.BadPackConfig;
            if (std.mem.eql(u8, v.string, "full_attention")) {
                if (n == cfg.te_full_layers.len - 1) return error.UnsupportedBreezeGeometry;
                cfg.te_full_layers[n] = @intCast(i);
                n += 1;
            } else if (!std.mem.eql(u8, v.string, "sliding_attention")) return error.UnsupportedBreezeGeometry;
        }
        cfg.te_full_layers[n] = SENT;
        @memset(cfg.te_full_layers[n + 1 ..], SENT);
    } else return error.BadPackConfig;
    if (te.get("rope_parameters")) |rp| if (rp == .object) {
        if (rp.object.get("full_attention")) |fa| if (fa == .object) {
            try fields.fill(Config, .{
                .{ "rope_theta", "te_theta_full" },
                .{ "factor", "te_factor_full" },
            }, fa.object, &cfg);
        };
        if (rp.object.get("sliding_attention")) |sa| if (sa == .object) {
            try fields.fill(Config, .{.{ "rope_theta", "te_theta_slide" }}, sa.object, &cfg);
        };
    };

    const bb = try fields.section(o, "backbone_config");
    try fields.fill(Config, .{
        .{ "hidden_size", "b_hidden" },
        .{ "num_attention_heads", "b_heads" },
        .{ "num_key_value_heads", "b_kv" },
        .{ "head_dim", "b_head_dim" },
        .{ "intermediate_size", "b_inter" },
        .{ "num_hidden_layers", "b_layers" },
        .{ "rope_theta", "b_theta" },
        .{ "rms_norm_eps", "b_rms_eps" },
    }, bb, &cfg);

    const dd = try fields.section(o, "depth_decoder_config");
    try fields.fill(Config, .{
        .{ "hidden_size", "d_hidden" },
        .{ "num_attention_heads", "d_heads" },
        .{ "num_key_value_heads", "d_kv" },
        .{ "head_dim", "d_head_dim" },
        .{ "intermediate_size", "d_inter" },
        .{ "num_hidden_layers", "d_layers" },
        .{ "rope_theta", "d_theta" },
        .{ "rms_norm_eps", "d_rms_eps" },
        .{ "num_codebooks", "d_num_codebooks" },
    }, dd, &cfg);

    if (o.get("text_encoder_special_tokens_config")) |st| if (st == .object) {
        if (st.object.get("token_ids")) |ti| if (ti == .object) {
            if (ti.object.get("<ins_bos>")) |v| {
                if (v == .integer and v.integer >= 0) cfg.ins_bos_id = @intCast(v.integer);
            }
            if (ti.object.get("<ins_eos>")) |v| {
                if (v == .integer and v.integer >= 0) cfg.ins_eos_id = @intCast(v.integer);
            }
            if (ti.object.get("[S0]")) |v| {
                if (v == .integer and v.integer >= 0) cfg.speaker_base = @intCast(v.integer);
            }
        };
    };

    try checkRopeScaling(dd.get("rope_scaling"), depth_rope_positions);
    try checkRopeScaling(o.get("rope_scaling"), root_rope_positions);
    if (te.get("rope_parameters")) |rp| if (rp == .object) {
        if (rp.object.get("full_attention")) |fa| if (fa == .object) {
            if (fa.object.get("rope_type")) |t| {
                if (!(t == .string and (std.mem.eql(u8, t.string, "linear") or std.mem.eql(u8, t.string, "default"))))
                    return error.UnsupportedBreezeGeometry;
            }
        } else return error.UnsupportedBreezeGeometry;
        if (rp.object.get("sliding_attention")) |sa| if (sa == .object) {
            if (sa.object.get("rope_type")) |t| {
                if (!(t == .string and std.mem.eql(u8, t.string, "default")))
                    return error.UnsupportedBreezeGeometry;
            }
        };
    };

    if (cfg.num_codebooks != frame_codebooks) return error.UnsupportedBreezeGeometry;
    if (@rem(cfg.d_hidden, cfg.d_head_dim) != 0 or @rem(cfg.te_heads, cfg.te_kv) != 0 or
        @rem(cfg.b_heads, cfg.b_kv) != 0 or @rem(cfg.d_heads, cfg.d_kv) != 0 or
        cfg.codebook_size + 2 > cfg.audio_vocab_size) return error.BadPackConfig;

    if (o.get("quantization")) |qv| if (qv == .object) {
        const q = qv.object;
        try fields.fill(Config, .{
            .{ "bits", "quant_bits" },
            .{ "group_size", "quant_group" },
        }, q, &cfg);
        if (q.get("mode")) |m| {
            if (m != .string) return error.BadPackConfig;
            cfg.quant_mode = std.meta.stringToEnum(QuantMode, m.string) orelse return error.UnsupportedBreezeGeometry;
        }
        if (cfg.quant_bits == 0 or cfg.quant_group == 0) return error.BadPackConfig;
    };
    return cfg;
}

/// Read `model_dir/config.json` and `model_dir/generation_config.json` with the engine's own file read. A
/// missing `config.json` gives the published geometry and a broken one is refused by name. A missing or
/// broken `generation_config.json` leaves the frame ceiling as it is.
pub fn readPackConfig(io: std.Io, alloc: std.mem.Allocator, model_dir: []const u8) !Config {
    var cfg = try readRootConfig(io, alloc, model_dir);
    const gp = std.fmt.allocPrint(alloc, "{s}/generation_config.json", .{model_dir}) catch return cfg;
    defer alloc.free(gp);
    if (std.Io.Dir.openFileAbsolute(io, gp, .{})) |f| {
        defer f.close(io);
        var gbuf: [4096]u8 = undefined;
        var grs = f.reader(io, &gbuf);
        const gtxt = grs.interface.allocRemaining(alloc, .limited(1 << 16)) catch return cfg;
        defer alloc.free(gtxt);
        var gparsed = std.json.parseFromSlice(std.json.Value, alloc, gtxt, .{}) catch return cfg;
        defer gparsed.deinit();
        applyMaxNewTokens(&cfg, gparsed.value);
    } else |_| {}
    return cfg;
}

/// Read `config.json` alone. A missing file gives the published defaults.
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

fn readDirConfig(dir: *const abi.PackDir) !Config {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    var cfg = try parseFromValue(pack_claims.readJson(arena.allocator(), dir, "config.json") orelse return error.BadPackConfig);
    if (pack_claims.readJson(arena.allocator(), dir, "generation_config.json")) |g| applyMaxNewTokens(&cfg, g);
    return cfg;
}

/// A `generation_config.json`'s `max_new_tokens` becomes the frame ceiling when it is a positive integer.
/// Anything else in the file leaves the ceiling as it is.
fn applyMaxNewTokens(cfg: *Config, generation: std.json.Value) void {
    if (generation != .object) return;
    fields.fill(Config, .{.{ "max_new_tokens", "max_frames" }}, generation.object, cfg) catch {};
}

/// What a request holds above the resident weights. The engine's stream rows are one f32 row of the
/// backbone's width for each window position, and the text encoder's condition rows are at most one f32
/// row of its own width for each. The backbone's KV cache holds K and V in bf16 for each layer and window
/// position. The codec decode holds the front's rows for each frame of the frame budget, the utterance's
/// samples, and what one wave decode holds, whatever the length of the speech.
pub fn billRequest(dir: *const abi.PackDir, m: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
    _ = m;
    const cfg = readDirConfig(dir) catch Config{};
    const hints = parseBodyHints(body.slice(), cfg.max_frames) orelse
        BodyHints{ .max_frames = cfg.max_frames, .text_len = cfg.max_seq };
    const hf: u64 = hints.max_frames;
    const ht: u64 = hints.text_len;
    const seq: u64 = @min(@as(u64, cfg.max_seq), ht + hf);
    const frames: u64 = @min(@as(u64, cfg.max_frames), hf);
    // The codec's front gives 1024 f32 a frame, and the utterance is 1920 f32 samples a frame.
    const codec_latent_bytes: u64 = 1024 * @sizeOf(f32);
    const samples_per_frame: u64 = 1920;
    // The margin is for the TE cond buffer, evalHost staging and allocator slack.
    const margin_divisor: u64 = 4;
    const slack_bytes: u64 = 128 << 20;
    const kv_mult: u64 = if (hints.cfg) 2 else 1;
    const stream_bytes = seq * cfg.b_hidden * @sizeOf(f32) * kv_mult;
    const cond_bytes = seq * @as(u64, cfg.te_hidden) * @sizeOf(f32);
    const kv_bytes = seq * cfg.b_layers * 2 * @as(u64, cfg.b_kv) * cfg.b_head_dim * 2 * kv_mult;
    const codec_bytes = wave_decode_bytes + frames * (codec_latent_bytes + samples_per_frame * @sizeOf(f32));
    const row_bytes = stream_bytes + cond_bytes + kv_bytes + codec_bytes;
    return row_bytes + (row_bytes / margin_divisor) + slack_bytes;
}

/// Frames a wave decode emits at most. The codec's wave stack runs on a slice of the frames, so what a
/// request holds does not grow with the length of its speech.
pub const decode_slice_frames: usize = 32;

/// Frames a wave decode reads before the frames it emits. The stack is causal. Its left context is 3 frames
/// in the first upsample block, 1.5 in the second, 1.5 at the decoder's input conv, 2.69, 0.52, 0.13 and
/// 0.04 in its four blocks and 0.003 at its output conv: 9.38 frames after the transformer.
pub const decode_context_frames: usize = 16;

/// What one wave decode holds above the front's rows: its activations, at most 3,040 MiB live for a
/// decode of `decode_slice_frames + decode_context_frames` frames on an M1 Max (MLX 0.33.0), and the
/// buffer cache under its limit, which stayed under 690 MiB.
pub const wave_decode_bytes: u64 = 3_968 << 20;

/// The buffer cache's limit while a wave decode runs. Without it the decode leaves up to 7.8 GiB of freed
/// buffers in the cache.
pub const decode_cache_limit_bytes: usize = 512 << 20;

const BodyHints = struct { max_frames: u64, text_len: u64, cfg: bool = false };

fn parseBodyHints(body: []const u8, default_max: u32) ?BodyHints {
    if (body.len == 0) return null;
    var fba_buf: [256 << 10]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&fba_buf);
    const v = std.json.parseFromSliceLeaky(std.json.Value, fba.allocator(), body, .{}) catch return null;
    if (v != .object) return null;
    const o = v.object;
    const text = o.get("text") orelse o.get("input") orelse return null;
    if (text != .string) return null;
    var max_frames: u64 = default_max;
    if (o.get("max_frames")) |f| {
        if (f == .integer and f.integer > 0) max_frames = @min(default_max, @as(u64, @intCast(f.integer)));
    }
    const ins = o.get("instruction") orelse o.get("instructions");
    const has_ins = if (ins) |iv| (iv == .string and iv.string.len > 0) else false;
    const cfg_scale: f64 = if (o.get("cfg_scale")) |cv| (jsonF64(cv) orelse 1.0) else 1.0;
    return .{ .max_frames = max_frames, .text_len = text.string.len, .cfg = has_ins and cfg_scale != 1.0 };
}

pub fn caps(dir: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    _ = dir;
    out.* = .{ .routes = .{ .speech = true } };
}

fn f32Table(key: []const u8) bool {
    const keys = [_][]const u8{
        "lm_head.weight",
        "depth_decoder.codebooks_head.weight",
        "depth_decoder.model.inputs_embeds_projector.weight",
        "depth_decoder.model.embed_tokens.weight",
        "text_encoder.embed_tokens.weight",
    };
    for (keys) |k| if (std.mem.eql(u8, key, k)) return true;
    return false;
}

fn frameLinear(key: []const u8) bool {
    const stacks = [_][]const u8{ "backbone_model.layers.", "depth_decoder.model.layers." };
    const names = [_][]const u8{
        "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
        "self_attn.o_proj.weight", "mlp.gate_proj.weight",    "mlp.up_proj.weight",
        "mlp.down_proj.weight",
    };
    for (stacks) |stack| {
        if (!std.mem.startsWith(u8, key, stack)) continue;
        for (names) |name| if (std.mem.endsWith(u8, key, name)) return true;
    }
    return false;
}

fn storedBytes(v: std.json.Value) ?u64 {
    if (v != .object) return null;
    const off = v.object.get("data_offsets") orelse return null;
    if (off != .array or off.array.items.len != 2) return null;
    const a = off.array.items[0];
    const b = off.array.items[1];
    if (a != .integer or b != .integer) return null;
    return @intCast(@max(b.integer - a.integer, 0));
}

const Stored = struct {
    bits: u32,
    native: bool,
};

fn residentFromHeader(a: std.mem.Allocator, header: []const u8, st: Stored) ?u64 {
    const h = std.json.parseFromSliceLeaky(std.json.Value, a, header, .{}) catch return null;
    if (h != .object) return null;
    var total: u64 = 8 + header.len;
    var it = h.object.iterator();
    while (it.next()) |e| {
        const key = e.key_ptr.*;
        const v = e.value_ptr.*;
        if (std.mem.eql(u8, key, "__metadata__")) continue;
        if (heldWithWeight(a, h.object, key, st) catch return null) continue;
        const span = storedBytes(v) orelse return null;
        if (std.mem.endsWith(u8, key, ".weight")) {
            total += weightBytes(a, h.object, key, v, span, st) orelse return null;
        } else {
            total += span;
        }
    }
    return total;
}

/// Whether the engine holds this `.scales` or `.biases` tensor inside its `.weight`. A linear that stays
/// packed as stored keeps the two tensors as they are, and each gets a term of its own.
fn heldWithWeight(a: std.mem.Allocator, h: std.json.ObjectMap, key: []const u8, st: Stored) error{OutOfMemory}!bool {
    if (!std.mem.endsWith(u8, key, ".scales") and !std.mem.endsWith(u8, key, ".biases")) return false;
    const wkey = try std.fmt.allocPrint(a, "{s}.weight", .{key[0 .. key.len - 7]});
    return h.get(wkey) != null and !(st.native and frameLinear(wkey));
}

/// What the engine holds of a `.weight` of `span` stored bytes: a table as f32, a quantized linear as the
/// engine loads it, a dense frame linear of a pack that requantizes as affine 8-bit, and the rest as stored.
fn weightBytes(a: std.mem.Allocator, h: std.json.ObjectMap, key: []const u8, v: std.json.Value, span: u64, st: Stored) ?u64 {
    if (f32Table(key)) return f32TableBytes(v);
    const frame = frameLinear(key);
    const skey = std.fmt.allocPrint(a, "{s}.scales", .{key[0 .. key.len - 7]}) catch return null;
    if (h.get(skey) != null and st.bits > 0) return decodedBytes(span, frame, st);
    if (st.bits > 0 and !st.native and frame) return affine8Bytes(span / 2);
    return span;
}

/// What the engine holds of a linear the pack stores in `st.bits` bits a value: its stored bytes when the
/// pack's linears stay packed; else the affine 8-bit copy of its values when the frame loop uses it, and
/// its dequantized bfloat16 otherwise.
fn decodedBytes(span: u64, frame: bool, st: Stored) u64 {
    if (st.native and frame) return span;
    const values = span * 8 / st.bits;
    return if (frame) affine8Bytes(values) else values * 2;
}

fn f32TableBytes(v: std.json.Value) ?u64 {
    const elems = tensorElems(v) orelse return null;
    return elems * @sizeOf(f32);
}

/// The bytes of the affine 8-bit copy of `values`: a byte a value, plus a bfloat16 scale and bias per 64 inputs.
fn affine8Bytes(values: u64) u64 {
    return values * 17 / 16;
}

fn tensorElems(v: std.json.Value) ?u64 {
    if (v != .object) return null;
    const sh = v.object.get("shape") orelse return null;
    if (sh != .array) return null;
    var n: u64 = 1;
    for (sh.array.items) |d| {
        if (d != .integer or d.integer < 0) return null;
        n *= @intCast(d.integer);
    }
    return n;
}

const header_cap = 64 << 20;

fn shardResident(dir: *const abi.PackDir, rel: []const u8, st: Stored) ?u64 {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const hdr = arena.allocator().alloc(u8, header_cap) catch return null;
    var len: usize = 0;
    if (!dir.safetensors_header(dir.ctx, abi.Str.of(rel), hdr.ptr, hdr.len, &len).isOk()) return null;
    return residentFromHeader(arena.allocator(), hdr[0..len], st);
}

fn folderResident(dir: *const abi.PackDir, rel: []const u8, scale: u64, st: Stored) u64 {
    var list_buf: [64 << 10]u8 = undefined;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    var it = dir.entries(rel, &list_buf) orelse return 0;
    var total: u64 = 0;
    while (it.next()) |name| {
        if (!std.mem.endsWith(u8, name, ".safetensors")) continue;
        const path = (if (rel.len == 0)
            std.fmt.bufPrint(&path_buf, "{s}", .{name})
        else
            std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ rel, name })) catch continue;
        total += shardResident(dir, path, st) orelse dir.fileBytes(path) * scale;
    }
    return total;
}

fn resident(dir: *const abi.PackDir, cfg: *const Config) u64 {
    const scale: u64 = if (cfg.quant_bits > 0 and cfg.quant_bits < 16) 16 / cfg.quant_bits else 1;
    const st = Stored{ .bits = cfg.quant_bits, .native = cfg.nativeLinears() };
    var list_buf: [64 << 10]u8 = undefined;
    var total = folderResident(dir, "", scale, st);
    var it = dir.entries("", &list_buf) orelse return total;
    while (it.next()) |name| {
        if (!std.mem.endsWith(u8, name, "/")) continue;
        total += folderResident(dir, name[0 .. name.len - 1], scale, st);
    }
    return total;
}

/// An upper bound on what the engine holds after its load. It has three terms. The first is the shards
/// as the engine keeps them (`resident`). The second is the scratch every engine holds, which is the
/// sampler's `scratch`, `order` and `hist_seen`, one row per LM vocab row, and the depth input projector
/// as f32. The third is the largest copy that a layer's weight stacking makes before it frees the parts.
pub fn billLoad(dir: *const abi.PackDir, m: *const abi.Machine) callconv(.c) u64 {
    _ = m;
    const cfg = readDirConfig(dir) catch Config{};
    const scratch: u64 = @as(u64, cfg.lmHeadRows()) * (@sizeOf(f32) + @sizeOf(usize) + @sizeOf(bool)) +
        @as(u64, cfg.b_hidden) * cfg.d_hidden * @sizeOf(f32);
    const stacked: u64 = @max(
        @as(u64, cfg.b_hidden) * (@as(u64, cfg.b_kv) * cfg.b_head_dim + cfg.b_inter),
        @as(u64, cfg.d_hidden) * (@as(u64, cfg.d_kv) * cfg.d_head_dim + cfg.d_inter),
    ) * 4;
    return resident(dir, &cfg) + scratch + stacked;
}

const testing = std.testing;

const real_pack =
    \\{"model_type":"breeze","bos_token_id":2,"audio_token_id":262144,"audio_eos_token_id":262145,
    \\ "audio_vocab_size":2051,"codebook_pad_token_id":2050,"num_codebooks":16,"codebook_size":null,
    \\ "text_vocab_size":262158,"max_position_embeddings":2048,
    \\ "text_encoder_config":{"hidden_size":1152,"num_attention_heads":4,"num_key_value_heads":1,
    \\   "head_dim":256,"intermediate_size":6912,"num_hidden_layers":26,"sliding_window":512,
    \\   "rms_norm_eps":1e-05,
    \\   "rope_parameters":{"full_attention":{"rope_theta":1000000,"factor":8.0},
    \\     "sliding_attention":{"rope_theta":10000}}},
    \\ "backbone_config":{"hidden_size":2048,"num_attention_heads":16,"num_key_value_heads":8,
    \\   "head_dim":128,"intermediate_size":6144,"num_hidden_layers":28,"rope_theta":1000000,
    \\   "rms_norm_eps":1e-06},
    \\ "depth_decoder_config":{"hidden_size":1024,"num_attention_heads":8,"num_key_value_heads":2,
    \\   "head_dim":128,"intermediate_size":8192,"num_hidden_layers":12,"rope_theta":500000,
    \\   "rms_norm_eps":1e-05,"num_codebooks":16,
    \\   "rope_scaling":{"rope_type":"llama3","factor":32.0,"original_max_position_embeddings":16,
    \\     "low_freq_factor":0.001953125,"high_freq_factor":0.0078125}},
    \\ "text_encoder_special_tokens_config":{"token_ids":{"<ins_bos>":262156,"<ins_eos>":262157,"[S0]":262146}},
    \\ "codec_config":{"codebook_size":2048}}
;

test "parseConfig: the published pack's config.json reads as-is" {
    const cfg = try parseConfig(testing.allocator, real_pack);
    try testing.expectEqual(@as(u32, 28), cfg.b_layers);
    try testing.expectEqual(@as(u32, 26), cfg.te_layers);
    try testing.expectEqual(@as(u32, 12), cfg.d_layers);
    try testing.expectEqual(@as(u32, 2048), cfg.b_hidden);
    try testing.expectEqual(@as(u32, 1152), cfg.te_hidden);
    try testing.expectEqual(@as(f64, 500000), cfg.d_theta);
    try testing.expectEqual(@as(u32, 262156), cfg.ins_bos_id);
    try testing.expectEqual(@as(u32, 262146), cfg.speaker_base);
    try testing.expectEqual(@as(u32, 2051), cfg.cbVocab());
    try testing.expectEqual(@as(u32, 2052), cfg.lmHeadRows());
    try testing.expectEqual(@as(u32, 2051), cfg.lmEosRow());
    try testing.expectEqual(@as(u32, 2048), cfg.codebook_size);
    try testing.expect(cfg.num_codebooks == 16);
}

fn toyJson(comptime te_tail: []const u8, comptime dd_tail: []const u8, comptime root_tail: []const u8) []const u8 {
    const te =
        \\{"model_type":"breeze","audio_vocab_size":35,"num_codebooks":16,"codebook_size":33,"text_encoder_config":{"hidden_size":64,"num_attention_heads":4,
        \\ "num_key_value_heads":1,"head_dim":16,"intermediate_size":128,"num_hidden_layers":1,"sliding_window":8,"rms_norm_eps":1e-05
    ;
    const bb =
        \\,"backbone_config":{"hidden_size":128,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"intermediate_size":256,
        \\ "num_hidden_layers":1,"rope_theta":10000,"rms_norm_eps":1e-06}
    ;
    const dd =
        \\,"depth_decoder_config":{"hidden_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,
        \\ "intermediate_size":128,"num_hidden_layers":1,"rope_theta":10000,"rms_norm_eps":1e-05
    ;
    return te ++ te_tail ++ bb ++ dd ++ dd_tail ++ "}" ++ root_tail;
}

fn teRope(comptime fa: []const u8) []const u8 {
    return ",\n   \"rope_parameters\":{\"full_attention\":" ++ fa ++ ",\"sliding_attention\":{\"rope_theta\":10000}}}";
}

test "parseConfig: a fixture pack states only what it shrinks" {
    const root_tail =
        \\,"text_vocab_size":200,"max_position_embeddings":64,
        \\ "eoi_token_index":100}
    ;
    const cfg = try parseConfig(testing.allocator, toyJson(teRope("{\"rope_theta\":1000000,\"factor\":8.0}"), ",\"num_codebooks\":16", root_tail));
    try testing.expectEqual(@as(u32, 1), cfg.b_layers);
    try testing.expectEqual(@as(u32, 128), cfg.b_hidden);
    try testing.expectEqual(@as(u32, 35), cfg.cbVocab());
    try testing.expectEqual(@as(u32, 36), cfg.lmHeadRows());
    try testing.expectEqual(@as(u32, 33), cfg.codebook_size);
}

test "parseConfig: an unsupported codebook count is refused by name" {
    try testing.expectError(error.UnsupportedBreezeGeometry, parseConfig(testing.allocator,
        \\{"model_type":"breeze","num_codebooks":8,"audio_vocab_size":2051,"codebook_size":2049}
    ));
    try testing.expectError(error.BadPackConfig, parseConfig(testing.allocator,
        \\{"model_type":"breeze","num_codebooks":16,"audio_vocab_size":1027,"codebook_size":2048}
    ));
}

test "parseConfig: layer_types names every text-encoder layer, by one of the two names the engine ropes" {
    const root_tail =
        \\,"text_vocab_size":200,"max_position_embeddings":64}
    ;
    const rope = comptime teRope("{\"rope_theta\":1000000,\"factor\":8.0}");
    const dd = ",\"num_codebooks\":16";
    try testing.expectError(error.UnsupportedBreezeGeometry, parseConfig(testing.allocator,
        toyJson(",\"layer_types\":[\"chunked_attention\"]" ++ rope, dd, root_tail)));
    try testing.expectError(error.BadPackConfig, parseConfig(testing.allocator, toyJson(",\"layer_types\":[]" ++ rope, dd, root_tail)));
    const sliding = try parseConfig(testing.allocator, toyJson(",\"layer_types\":[\"sliding_attention\"]" ++ rope, dd, root_tail));
    try testing.expectEqual(SENT, sliding.te_full_layers[0]);
    const full = try parseConfig(testing.allocator, toyJson(",\"layer_types\":[\"full_attention\"]" ++ rope, dd, root_tail));
    try testing.expectEqual(@as(u32, 0), full.te_full_layers[0]);
    try testing.expectEqual(SENT, full.te_full_layers[1]);
}

fn toyVocab(comptime vocab: []const u8, comptime codebook: []const u8) []const u8 {
    const root_tail =
        \\,"text_vocab_size":200,"max_position_embeddings":64}
    ;
    const toy = toyJson(teRope("{\"rope_theta\":1000000,\"factor\":8.0}"), ",\"num_codebooks\":16", root_tail);
    return replaceOnce(replaceOnce(toy, "\"audio_vocab_size\":35", "\"audio_vocab_size\":" ++ vocab), "\"codebook_size\":33", "\"codebook_size\":" ++ codebook);
}

test "parseConfig: the vocab leaves the codebook room for the pad row before the eos row" {
    _ = try parseConfig(testing.allocator, comptime toyVocab("35", "33"));
    try testing.expectError(error.BadPackConfig, parseConfig(testing.allocator, comptime toyVocab("34", "33")));
    try testing.expectError(error.BadPackConfig, parseConfig(testing.allocator, comptime toyVocab("2", "1")));
}

fn replaceOnce(comptime text: []const u8, comptime needle: []const u8, comptime with: []const u8) []const u8 {
    @setEvalBranchQuota(20 * text.len + 1000);
    const at = std.mem.indexOf(u8, text, needle).?;
    return text[0..at] ++ with ++ text[at + needle.len ..];
}

test "parseConfig: codebook_size comes from the root or else from codec_config, and a pack that states neither is refused by name" {
    const root_key = "\"codebook_size\":null,";
    const codec_tail = "\"codec_config\":{\"codebook_size\":2048}";
    const codec_stated_alone = comptime replaceOnce(real_pack, root_key, "");
    const root_stated_alone = comptime replaceOnce(replaceOnce(real_pack, root_key, "\"codebook_size\":2048,"), codec_tail, "\"codec_config\":{\"codebook_size\":null}");
    try testing.expectEqual(@as(u32, 2048), (try parseConfig(testing.allocator, codec_stated_alone)).codebook_size);
    try testing.expectEqual(@as(u32, 2048), (try parseConfig(testing.allocator, root_stated_alone)).codebook_size);
    try testing.expectError(error.BadPackConfig, parseConfig(testing.allocator,
        \\{"model_type":"breeze"}
    ));
    try testing.expectError(error.BadPackConfig, parseConfig(testing.allocator,
        \\{"model_type":"breeze","codebook_size":"2048"}
    ));
}

test "parseConfig: bos_token_id is read from the root" {
    const cfg = try parseConfig(testing.allocator, toyJson("}", "", ",\"bos_token_id\":7}"));
    try testing.expectEqual(@as(u32, 7), cfg.bos_token_id);
}

const published_generation =
    \\{"bos_token_id":2,"eos_token_id":[1],"max_new_tokens":750,"pad_token_id":0}
;

test "readPackConfig and readDirConfig: max_new_tokens caps the frames on both paths, an absent file keeps the published cap" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = real_pack });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const config_file: sdk.fixture.File = .{ .name = "config.json", .bytes = real_pack };
    const generation_file: sdk.fixture.File = .{ .name = "generation_config.json", .bytes = published_generation };
    const uncapped: sdk.fixture.MemDir = .{ .files = &.{config_file} };
    try testing.expectEqual(published_max_frames, (try readPackConfig(io, testing.allocator, path)).max_frames);
    try testing.expectEqual(published_max_frames, (try readDirConfig(&uncapped.packDir())).max_frames);

    try tmp.dir.writeFile(io, .{ .sub_path = "generation_config.json", .data = published_generation });
    const capped: sdk.fixture.MemDir = .{ .files = &.{ config_file, generation_file } };
    const file_cap = (try readPackConfig(io, testing.allocator, path)).max_frames;
    const dir_cap = (try readDirConfig(&capped.packDir())).max_frames;
    try testing.expectEqual(@as(u32, 750), file_cap);
    try testing.expectEqual(file_cap, dir_cap);
}

test "billRequest: a request past the pack's max_new_tokens bills at that cap" {
    const pack: sdk.fixture.MemDir = .{ .files = &.{
        .{ .name = "config.json", .bytes = real_pack },
        .{ .name = "generation_config.json", .bytes = published_generation },
    } };
    const dir = pack.packDir();
    const at_cap = billRequest(&dir, &.{}, abi.Str.of("{\"text\":\"x\",\"max_frames\":1500}"));
    try testing.expectEqual(@as(u64, 5_465_874_048), at_cap);
    try testing.expectEqual(at_cap, billRequest(&dir, &.{}, abi.Str.of("{\"text\":\"x\",\"max_frames\":750}")));
}

test "parseConfig: the published inert rope_scaling arms load, and any other is refused by name" {
    const base = comptime toyJson("}", "", "}");
    const withRoot = struct {
        fn f(comptime tail: []const u8) []const u8 {
            return base[0 .. base.len - 1] ++ tail;
        }
    }.f;
    _ = try parseConfig(testing.allocator, base);
    _ = try parseConfig(testing.allocator, withRoot(
        \\,"rope_scaling":null}
    ));
    const depth_arm =
        \\,"rope_scaling":{"rope_type":"llama3","factor":32.0,"original_max_position_embeddings":16}
    ;
    _ = try parseConfig(testing.allocator, toyJson("}", depth_arm, "}"));
    try testing.expectError(error.UnsupportedBreezeGeometry, parseConfig(testing.allocator, withRoot(
        \\,"rope_scaling":{"rope_type":"yarn","factor":2.0,"original_max_position_embeddings":4096}}
    )));
    try testing.expectError(error.UnsupportedBreezeGeometry, parseConfig(testing.allocator, withRoot(
        \\,"rope_scaling":{"rope_type":"linear","factor":4.0}}
    )));
    try testing.expectError(error.UnsupportedBreezeGeometry, parseConfig(testing.allocator, withRoot(
        \\,"rope_scaling":{"rope_type":"llama3","factor":8.0,"original_max_position_embeddings":16}}
    )));
    _ = try parseConfig(testing.allocator, withRoot(
        \\,"rope_scaling":{"rope_type":"llama3","factor":32.0,"original_max_position_embeddings":1024}}
    ));
    try testing.expectError(error.UnsupportedBreezeGeometry, parseConfig(testing.allocator, withRoot(
        \\,"rope_scaling":{"rope_type":"llama3","factor":32.0,"original_max_position_embeddings":16}}
    )));
    const te_json = struct {
        fn f(comptime factor: []const u8) []const u8 {
            return toyJson(teRope("{\"rope_theta\":1000000,\"factor\":" ++ factor ++ "}"), "", "}");
        }
    }.f;
    try testing.expectEqual(@as(f64, 8.0), (try parseConfig(testing.allocator, te_json("8.0"))).te_factor_full);
    try testing.expectEqual(@as(f64, 4.0), (try parseConfig(testing.allocator, te_json("4.0"))).te_factor_full);
    try testing.expectEqual(@as(f64, 1.0), (try parseConfig(testing.allocator, base)).te_factor_full);
    const te_typed = struct {
        fn f(comptime rope_type: []const u8) []const u8 {
            return toyJson(teRope("{\"rope_theta\":1000000,\"rope_type\":\"" ++ rope_type ++ "\",\"factor\":8.0}"), "", "}");
        }
    }.f;
    _ = try parseConfig(testing.allocator, te_typed("linear"));
    _ = try parseConfig(testing.allocator, te_typed("default"));
    try testing.expectError(error.UnsupportedBreezeGeometry, parseConfig(testing.allocator, te_typed("yarn")));
    try testing.expectError(error.UnsupportedBreezeGeometry, parseConfig(testing.allocator, te_typed("llama3")));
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

test "billRequest: a tiny request bills one wave decode; the worst case stays under 6 GiB" {
    const mib = 1 << 20;
    const dir = noDir();
    const tiny = billRequest(&dir, &.{}, abi.Str.of("{\"text\":\"hi\",\"max_frames\":9}"));
    try testing.expect(tiny > 0);
    const worst = billRequest(&dir, &.{}, abi.Str.of("{\"text\":\"x\",\"max_frames\":1500}"));
    try testing.expect(worst > tiny);
    try testing.expect(worst < 6 * 1024 * mib);
    try testing.expect(tiny < 5_300 * mib);
    try testing.expect(billRequest(&dir, &.{}, abi.Str.of("{oops")) >= worst);
}

test "billRequest: CFG with instruction bills dual KV and stream buffers" {
    const dir = noDir();
    const base = billRequest(&dir, &.{}, abi.Str.of("{\"text\":\"hello\",\"instruction\":\"warm\",\"max_frames\":200}"));
    const cfg1 = billRequest(&dir, &.{}, abi.Str.of("{\"text\":\"hello\",\"instruction\":\"warm\",\"cfg_scale\":1.0,\"max_frames\":200}"));
    const cfg_no_ins = billRequest(&dir, &.{}, abi.Str.of("{\"text\":\"hello\",\"cfg_scale\":2.0,\"max_frames\":200}"));
    const cfg_active = billRequest(&dir, &.{}, abi.Str.of("{\"text\":\"hello\",\"instruction\":\"warm\",\"cfg_scale\":2.0,\"max_frames\":200}"));
    try testing.expectEqual(base, cfg1);
    try testing.expectEqual(base, cfg_no_ins);
    try testing.expect(cfg_active > base);
}

test "billLoad: the scratch every engine holds when the pack lists no shard" {
    const dir = noDir();
    try testing.expectEqual(@as(u64, 2052 * 13 + 1024 * 2048 * 4 + 2048 * (8 * 128 + 6144) * 4), billLoad(&dir, &.{}));
}

const ShardDir = struct {
    var header: []const u8 = "";
    var codec_bytes: u64 = 0;

    fn list(_: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
        const names: []const u8 = if (rel.len == 0) "model.safetensors\x00codec/\x00" else if (std.mem.eql(u8, rel.slice(), "codec")) "x.safetensors\x00" else "";
        if (names.len > cap) return abi.Verdict.refuse(.too_large, "test cap");
        @memcpy(buf[0..names.len], names);
        len.* = names.len;
        return .{};
    }
    fn safetensorsHeader(_: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
        if (!std.mem.eql(u8, rel.slice(), "model.safetensors")) return abi.Verdict.refuse(.failed, "no header");
        if (header.len > cap) return abi.Verdict.refuse(.too_large, "test cap");
        @memcpy(buf[0..header.len], header);
        len.* = header.len;
        return .{};
    }
    fn fileBytes(_: ?*anyopaque, rel: abi.Str) callconv(.c) u64 {
        return if (std.mem.eql(u8, rel.slice(), "codec/x.safetensors")) codec_bytes else 0;
    }

    fn packDir() abi.PackDir {
        const base = noDir();
        return .{ .ctx = base.ctx, .exists = base.exists, .read = base.read, .safetensors_header = safetensorsHeader, .list = list, .file_bytes = fileBytes };
    }
};

const shard_header = "{\"q.weight\":{\"dtype\":\"U32\",\"shape\":[8,4],\"data_offsets\":[0,128]}," ++
    "\"q.scales\":{\"dtype\":\"BF16\",\"shape\":[8,1],\"data_offsets\":[128,144]}," ++
    "\"q.biases\":{\"dtype\":\"BF16\",\"shape\":[8,1],\"data_offsets\":[144,160]}," ++
    "\"backbone_model.layers.0.mlp.gate_proj.weight\":{\"dtype\":\"U32\",\"shape\":[2,16],\"data_offsets\":[160,288]}," ++
    "\"backbone_model.layers.0.mlp.gate_proj.scales\":{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[288,292]}," ++
    "\"backbone_model.layers.0.mlp.gate_proj.biases\":{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[292,296]}," ++
    "\"lm_head.weight\":{\"dtype\":\"BF16\",\"shape\":[4,8],\"data_offsets\":[296,360]}," ++
    "\"norm.weight\":{\"dtype\":\"BF16\",\"shape\":[8],\"data_offsets\":[360,376]}," ++
    "\"depth_decoder.model.layers.3.self_attn.o_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[2,16],\"data_offsets\":[376,440]}}";

fn shardPack() abi.PackDir {
    ShardDir.header = shard_header;
    ShardDir.codec_bytes = 1000;
    return ShardDir.packDir();
}

fn headerAndTables() u64 {
    return 8 + shard_header.len + 32 * 4 + 16;
}

test "resident: an 8-bit pack holds a weight outside the frame stacks as bfloat16 and every frame linear as affine 8-bit" {
    const dir = shardPack();
    try testing.expectEqual(headerAndTables() + 256 + 136 + 34 + 2000, resident(&dir, &.{ .quant_bits = 8 }));
}

test "resident: a 4-bit pack holds the same weights at twice the values" {
    const dir = shardPack();
    try testing.expectEqual(headerAndTables() + 512 + 272 + 34 + 4000, resident(&dir, &.{ .quant_bits = 4 }));
}

test "resident: a native mxfp4 pack keeps its frame linears as stored, their scales and biases beside them" {
    const dir = shardPack();
    try testing.expectEqual(headerAndTables() + 512 + 136 + 64 + 4000, resident(&dir, &.{ .quant_bits = 4, .quant_group = 32, .quant_mode = .mxfp4 }));
}

test "Config.nativeLinears: affine at 4 bits, mxfp4 at 8 bits and mxfp4 in groups of 64 do not keep a pack's linears packed" {
    try testing.expect(!Config.nativeLinears(&.{ .quant_bits = 4, .quant_group = 32, .quant_mode = .affine }));
    try testing.expect(!Config.nativeLinears(&.{ .quant_bits = 8, .quant_group = 32, .quant_mode = .mxfp4 }));
    try testing.expect(!Config.nativeLinears(&.{ .quant_bits = 4, .quant_group = 64, .quant_mode = .mxfp4 }));
}

test "billLoad: a pack that states no quantization holds its tensors as stored and an unreadable shard at its file size, beside the scratch and the largest stacked copy" {
    const dir = shardPack();
    try testing.expectEqual(headerAndTables() + 128 + 128 + 64 + 1000 + 2052 * 13 + 1024 * 2048 * 4 + 2048 * (8 * 128 + 6144) * 4, billLoad(&dir, &.{}));
}

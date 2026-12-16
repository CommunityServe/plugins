//! SheetSage2 + MERT-v2-FullSong audio-to-ABC transcriber on the media table (`modality = .decision`,
//! `POST /v1/decisions`): takes base64-encoded WAV audio and emits `{"abc":"..."}` two-voice (or `melody_only`) ABC
//! notation ready for ACE-Music symbolic covers or downstream notation tools.
//!
//! Model weights by M-A-P (CC BY-NC 4.0): huggingface.co/m-a-p/SheetSage2 and huggingface.co/m-a-p/MERT-v2-FullSong.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.media;
const mlx = kit.mlx;
const log = kit.log;
pub const config = @import("config.zig");
const audio_mod = @import("src/audio.zig");
const mert2_mod = @import("src/mert2.zig");
const decoder_mod = @import("src/decoder.zig");
const tok = @import("src/tokenizer.zig");
const grammar = @import("src/grammar.zig");
const notation = @import("src/notation.zig");
const transcribe_mod = @import("src/transcribe.zig");

pub const version = "0.1.0";

pub const plugin = kit.sdk.Plugin{
    .name = "sheetsage2",
    .kind = .media,
    .claims = &config.model_types,
};

pub const table = abi.MediaTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .required_file = abi.Str.of(config.required_file),
    .modality = config.modality,
    .caps = &config.caps,
    .bill_load = &config.billLoad,
    .bill_request = &config.billRequest,
    .load = &load,
    .unload = &unload,
    .step = &step,
    .encode = &encode,
};

const gpa = std.heap.c_allocator;
const Verdict = abi.Verdict;

const Engine = struct {
    tr: *transcribe_mod.Engine,
    stream: mlx.mlx_stream,
    owns_stream: bool,
    result: []u8 = &.{},
};

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const io = std.Io.Threaded.global_single_threaded.io();
    const model_dir = ctx.model_dir.slice();

    var cfg_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cfg_path = std.fmt.bufPrint(&cfg_path_buf, "{s}/config.json", .{model_dir}) catch {
        out.* = Verdict.refuse(.failed, "sheetsage2: model path too long");
        return null;
    };
    const cfg_bytes = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(4 * 1024 * 1024)) catch {
        out.* = Verdict.refuse(.failed, "sheetsage2: cannot read config.json");
        return null;
    };
    defer gpa.free(cfg_bytes);

    const mcfg = config.ModelConfig.parse(gpa, cfg_bytes) catch {
        log.err("[sheetsage2] invalid config.json in {s}\n", .{model_dir});
        out.* = Verdict.refuse(.unsupported, "sheetsage2: invalid config.json");
        return null;
    };

    const mert_cfg: mert2_mod.Config = .{
        .hidden_size = mcfg.enc_hidden_size,
        .intermediate_size = mcfg.enc_intermediate_size,
        .num_hidden_layers = mcfg.enc_num_hidden_layers,
        .num_attention_heads = mcfg.enc_num_attention_heads,
        .conv_depthwise_kernel_size = mcfg.conv_depthwise_kernel_size,
        .layer_norm_eps = mcfg.layer_norm_eps,
        .subsampling_layer_norm_eps = mcfg.subsampling_layer_norm_eps,
        .rotary_embedding_base = mcfg.rotary_embedding_base,
        .subsampling_channels = mcfg.subsampling_channels,
        .subsampling_depths = mcfg.subsampling_depths,
        .decoder_hidden_size = mcfg.hidden_size,
        .lora_alpha = mcfg.lora_alpha,
        .lora_rank = mcfg.lora_rank,
    };
    const dec_cfg: decoder_mod.Config = .{
        .vocab_size = mcfg.vocab_size,
        .hidden_size = mcfg.hidden_size,
        .intermediate_size = mcfg.intermediate_size,
        .decoder_layers = mcfg.decoder_layers,
        .num_attention_heads = mcfg.num_attention_heads,
        .max_output_seq_len = mcfg.max_output_seq_len,
    };

    const owns = ctx.stream.ctx == null;
    const s: mlx.mlx_stream = if (owns) mlx.mlx_default_gpu_stream_new() else .{ .ctx = ctx.stream.ctx };
    const tr = transcribe_mod.Engine.load(io, gpa, model_dir, mert_cfg, dec_cfg, s) catch |err| {
        if (owns) _ = mlx.mlx_stream_free(s);
        log.err("[sheetsage2] load failed: {s}\n", .{@errorName(err)});
        out.* = switch (err) {
            error.Mert2Missing => Verdict.refuse(.failed, "sheetsage2: missing m-a-p/MERT-v2-FullSong beside SheetSage2 (or in mert2/)"),
            else => Verdict.refuse(.failed, "sheetsage2: pack failed to load"),
        };
        return null;
    };
    const e = gpa.create(Engine) catch {
        tr.deinit();
        if (owns) _ = mlx.mlx_stream_free(s);
        out.* = Verdict.refuse(.failed, "sheetsage2: out of memory");
        return null;
    };
    e.* = .{ .tr = tr, .stream = s, .owns_stream = owns };
    return e;
}

fn unload(ep: *anyopaque) callconv(.c) void {
    const e: *Engine = @ptrCast(@alignCast(ep));
    gpa.free(e.result);
    e.tr.deinit();
    if (e.owns_stream) _ = mlx.mlx_stream_free(e.stream);
    gpa.destroy(e);
}

const ProgressCtx = struct {
    p: *const abi.Progress,

    fn tick(ctx: ?*anyopaque, done: u32, total: u32) anyerror!void {
        const self: *ProgressCtx = @ptrCast(@alignCast(ctx.?));
        self.p.report(self.p.ctx, .of("transcribe"), done, total);
        if (self.p.boundary(self.p.ctx)) return error.Cancelled;
    }
};

fn step(ep: *anyopaque, req: *const abi.Request, progress: *const abi.Progress) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const body = switch (config.Body.parse(arena, req.body.slice())) {
        .ok => |b| b,
        .bad => |why| return req.refuseFmt(.unsupported, "sheetsage2: invalid request", "{s}", .{why}),
    };

    const decoded_len = std.base64.standard.Decoder.calcSizeForSlice(body.audio) catch
        return Verdict.refuse(.unsupported, "'audio' is not valid base64");
    if (decoded_len == 0) return Verdict.refuse(.unsupported, "empty 'audio'");
    if (decoded_len > config.MAX_AUDIO_BYTES)
        return Verdict.refuse(.unsupported, "'audio' exceeds the 64 MiB WAV limit");

    const wav_bytes = gpa.alloc(u8, decoded_len) catch return Verdict.refuse(.busy, "sheetsage2: out of memory");
    defer gpa.free(wav_bytes);
    std.base64.standard.Decoder.decode(wav_bytes, body.audio) catch
        return Verdict.refuse(.unsupported, "'audio' is not valid base64");

    const decoded_audio = audio_mod.decodeWavTo24kMono(gpa, wav_bytes) catch |err| return switch (err) {
        error.AudioTooLong => Verdict.refuse(.unsupported, "'audio' exceeds the 600 s maximum duration"),
        error.AudioTooShort => Verdict.refuse(.unsupported, "'audio' is too short (minimum ~0.05 s at 24 kHz)"),
        else => blk: {
            log.err("[sheetsage2] WAV decode failed: {s}\n", .{@errorName(err)});
            break :blk Verdict.refuse(.unsupported, "'audio' must be a valid WAV file (16/24-bit PCM or 32-bit float)");
        },
    };
    defer gpa.free(decoded_audio.pcm);

    var pctx: ProgressCtx = .{ .p = progress };
    const abc = e.tr.transcribe(gpa, decoded_audio.pcm, body.melody_only, .{ .ctx = &pctx, .step = ProgressCtx.tick }) catch |err| return switch (err) {
        error.Cancelled => Verdict.refuse(.failed, "sheetsage2: client left"),
        else => blk: {
            log.err("[sheetsage2] transcription failed: {s}\n", .{@errorName(err)});
            break :blk Verdict.refuse(.failed, "sheetsage2: transcription failed");
        },
    };
    defer gpa.free(abc);

    const json = formatAbcJson(gpa, abc) catch return Verdict.refuse(.busy, "sheetsage2: out of memory");
    gpa.free(e.result);
    e.result = json;
    return .ok;
}

fn encode(ep: *anyopaque, out: *abi.Str) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    if (e.result.len == 0) return Verdict.refuse(.failed, "sheetsage2: no finished job to encode");
    out.* = .of(e.result);
    return .ok;
}

fn formatAbcJson(a: std.mem.Allocator, abc: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "{\"abc\":\"");
    for (abc) |ch| switch (ch) {
        '"' => try out.appendSlice(a, "\\\""),
        '\\' => try out.appendSlice(a, "\\\\"),
        '\n' => try out.appendSlice(a, "\\n"),
        '\r' => try out.appendSlice(a, "\\r"),
        '\t' => try out.appendSlice(a, "\\t"),
        0x00...0x08, 0x0b, 0x0c, 0x0e...0x1f => {
            var buf: [6]u8 = undefined;
            try out.appendSlice(a, try std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{ch}));
        },
        else => try out.append(a, ch),
    };
    try out.appendSlice(a, "\"}");
    return out.toOwnedSlice(a);
}

// ── tiny conformance fixture ──

const T = kit.sdk.tensors.Tensors;

fn addLn(t: *T, comptime p: []const u8, args: anytype, dim: u64) !void {
    try t.fill(p ++ ".weight", args, &.{dim}, .BF16, 1.0);
    try t.fill(p ++ ".bias", args, &.{dim}, .BF16, 0.0);
}

fn addLin(t: *T, comptime p: []const u8, args: anytype, out: u64, in: u64) !void {
    try t.rand(p ++ ".weight", args, &.{ out, in }, .BF16, 0.05);
    try t.fill(p ++ ".bias", args, &.{out}, .BF16, 0.0);
}

/// A tiny random SheetSage2 + MERT-v2-FullSong pack for `mlx-serve plugin check`:
/// 1 Conformer layer at width 16, 1 BART decoder layer at width 16, full 31,678-token grammar vocab,
/// and a 0.2 s 24 kHz sine WAV in the request body.
pub fn conformanceFixture(a: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    const enc_h: u64 = 16;
    const enc_inter: u64 = 32;
    const dec_h: u64 = 16;
    const dec_inter: u64 = 32;
    const vocab: u64 = tok.VOCAB_SIZE;
    const max_seq: u64 = 32;
    const rank: u64 = 4;

    var mw = T.init(a, 101);
    try mw.fill("feature_extractor.mel_mean", .{}, &.{audio_mod.N_MELS}, .F32, 0.0);
    try mw.fill("feature_extractor.mel_std", .{}, &.{audio_mod.N_MELS}, .F32, 1.0);
    const sub_in = [3]u64{ audio_mod.N_MELS, enc_h, enc_h };
    const sub_k = [3]u64{ 1, 2, 2 };
    inline for (0..3) |bi| {
        try addLn(&mw, "subsampling_module.{d}.resampling_layer.0", .{bi}, sub_in[bi]);
        try mw.rand("subsampling_module.{d}.resampling_layer.2.weight", .{bi}, &.{ enc_h, sub_in[bi], sub_k[bi] }, .BF16, 0.05);
        try mw.fill("subsampling_module.{d}.resampling_layer.2.bias", .{bi}, &.{enc_h}, .BF16, 0.0);
        try mw.rand("subsampling_module.{d}.convnext_layers.0.depthwise_block.1.weight", .{bi}, &.{ enc_h, 1, 7 }, .BF16, 0.05);
        try mw.fill("subsampling_module.{d}.convnext_layers.0.depthwise_block.1.bias", .{bi}, &.{enc_h}, .BF16, 0.0);
        try addLn(&mw, "subsampling_module.{d}.convnext_layers.0.pointwise_block.0", .{bi}, enc_h);
        try addLin(&mw, "subsampling_module.{d}.convnext_layers.0.pointwise_block.1", .{bi}, enc_h * 4, enc_h);
        try mw.fill("subsampling_module.{d}.convnext_layers.0.pointwise_block.3.weight", .{bi}, &.{ 1, 1, enc_h * 4 }, .BF16, 1.0);
        try mw.fill("subsampling_module.{d}.convnext_layers.0.pointwise_block.3.bias", .{bi}, &.{ 1, 1, enc_h * 4 }, .BF16, 0.0);
        try addLin(&mw, "subsampling_module.{d}.convnext_layers.0.pointwise_block.4", .{bi}, enc_h, enc_h * 4);
    }
    try addLn(&mw, "layers.0.ffn1_layer_norm", .{}, enc_h);
    try addLin(&mw, "layers.0.ffn1.w_1", .{}, enc_inter, enc_h);
    try addLin(&mw, "layers.0.ffn1.w_2", .{}, enc_h, enc_inter);
    try addLn(&mw, "layers.0.attn_layer_norm", .{}, enc_h);
    inline for (.{ "query_proj", "key_proj", "value_proj", "out_proj" }) |p| {
        try addLin(&mw, "layers.0.attn." ++ p, .{}, enc_h, enc_h);
    }
    try addLn(&mw, "layers.0.conv_module.layer_norm", .{}, enc_h);
    try mw.rand("layers.0.conv_module.conv_block.1.weight", .{}, &.{ enc_h * 2, enc_h, 1 }, .BF16, 0.05);
    try mw.rand("layers.0.conv_module.conv_block.3.weight", .{}, &.{ enc_h, 1, 3 }, .BF16, 0.05);
    try addLn(&mw, "layers.0.conv_module.conv_block.4.1", .{}, enc_h);
    try mw.rand("layers.0.conv_module.conv_block.6.weight", .{}, &.{ enc_h, enc_h, 1 }, .BF16, 0.05);
    try addLn(&mw, "layers.0.ffn2_layer_norm", .{}, enc_h);
    try addLin(&mw, "layers.0.ffn2.w_1", .{}, enc_inter, enc_h);
    try addLin(&mw, "layers.0.ffn2.w_2", .{}, enc_h, enc_inter);
    try addLn(&mw, "layers.0.final_layer_norm", .{}, enc_h);

    var sw = T.init(a, 102);
    inline for (.{ "query_proj", "key_proj", "value_proj", "out_proj" }) |p| {
        try sw.rand("adapter.layers.0.attn." ++ p ++ ".lora_A.weight", .{}, &.{ rank, enc_h }, .BF16, 0.05);
        try sw.rand("adapter.layers.0.attn." ++ p ++ ".lora_B.weight", .{}, &.{ enc_h, rank }, .BF16, 0.05);
    }
    try sw.fill("layer_weight", .{}, &.{2}, .F32, 0.0);
    try addLin(&sw, "encoder_projection", .{}, dec_h, enc_h);
    // Bias tied embeddings + positional embeddings so the tiny pass-through decoder emits two distinct beats
    // (0.00 s on event 0, 0.10 s on event 1+) through the full grammar and ABC notation pipeline.
    {
        const rows = try a.alloc(f32, vocab * dec_h);
        defer a.free(rows);
        @memset(rows, 0);
        rows[(tok.TIME_START + 0) * dec_h + 0] = 9.0;
        rows[(tok.TIME_START + 0) * dec_h + 1] = -4.0;
        rows[(tok.TIME_START + 10) * dec_h + 0] = 9.0;
        rows[(tok.TIME_START + 10) * dec_h + 1] = 4.0;
        rows[(tok.METER_START + 20) * dec_h + 0] = 8.5;
        rows[tok.EIGHTH_POS_START * dec_h + 0] = 8.0;
        rows[tok.KEY_START * dec_h + 0] = 7.5;
        rows[(tok.SUBBEAT_SHIFT_START + 4) * dec_h + 0] = 6.0;
        rows[tok.EOS_TOKEN * dec_h + 0] = -5.0;
        try sw.values("token_embedding.weight", .{}, &.{ vocab, dec_h }, .BF16, rows);
    }
    {
        const pos = try a.alloc(f32, (max_seq + 4) * dec_h);
        defer a.free(pos);
        @memset(pos, 0);
        for (0..max_seq + 4) |p| {
            // Position index includes BART's +2 offset and the 8-token FULL_PROMPT_PREFIX (first event at p=10..14).
            pos[p * dec_h + 0] = 100.0;
            if (p < 15) {
                pos[p * dec_h + 1] = -100.0;
            } else {
                pos[p * dec_h + 1] = 100.0;
                pos[p * dec_h + 2] = -100.0;
                pos[p * dec_h + 3] = -100.0;
            }
        }
        try sw.values("decoder.embed_positions.weight", .{}, &.{ max_seq + 4, dec_h }, .BF16, pos);
    }
    try addLn(&sw, "decoder.layernorm_embedding", .{}, dec_h);
    inline for (.{ "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj" }) |p| {
        try addLin(&sw, "decoder.layers.0." ++ p, .{}, dec_h, dec_h);
    }
    try sw.fill("decoder.layers.0.self_attn.out_proj.weight", .{}, &.{ dec_h, dec_h }, .BF16, 0.0);
    try sw.fill("decoder.layers.0.self_attn.out_proj.bias", .{}, &.{dec_h}, .BF16, 0.0);
    try addLn(&sw, "decoder.layers.0.self_attn_layer_norm", .{}, dec_h);
    inline for (.{ "encoder_attn.q_proj", "encoder_attn.k_proj", "encoder_attn.v_proj" }) |p| {
        try addLin(&sw, "decoder.layers.0." ++ p, .{}, dec_h, dec_h);
    }
    try sw.fill("decoder.layers.0.encoder_attn.out_proj.weight", .{}, &.{ dec_h, dec_h }, .BF16, 0.0);
    try sw.fill("decoder.layers.0.encoder_attn.out_proj.bias", .{}, &.{dec_h}, .BF16, 0.0);
    try addLn(&sw, "decoder.layers.0.encoder_attn_layer_norm", .{}, dec_h);
    try addLin(&sw, "decoder.layers.0.fc1", .{}, dec_inter, dec_h);
    try sw.fill("decoder.layers.0.fc2.weight", .{}, &.{ dec_h, dec_inter }, .BF16, 0.0);
    try sw.fill("decoder.layers.0.fc2.bias", .{}, &.{dec_h}, .BF16, 0.0);
    try addLn(&sw, "decoder.layers.0.final_layer_norm", .{}, dec_h);

    // 0.2 s 24 kHz sine WAV, base64-encoded for the conformance request body.
    const n_samples = audio_mod.SAMPLE_RATE / 5;
    const pcm = try a.alloc(f32, n_samples);
    defer a.free(pcm);
    for (pcm, 0..) |*s, i| {
        const t = @as(f32, @floatFromInt(i)) / @as(f32, audio_mod.SAMPLE_RATE);
        s.* = 0.25 * @sin(2.0 * std.math.pi * 440.0 * t);
    }
    const wav_bytes = try kit.wav.encodePcm16Mono(a, pcm, audio_mod.SAMPLE_RATE);
    defer a.free(wav_bytes);
    const b64 = try a.alloc(u8, std.base64.standard.Encoder.calcSize(wav_bytes.len));
    _ = std.base64.standard.Encoder.encode(b64, wav_bytes);
    const body = try std.fmt.allocPrint(a, "{{\"audio\":\"{s}\",\"melody_only\":true}}", .{b64});

    const ss_cfg =
        \\{"model_type":"sheetsage2","vocab_size":31678,"hidden_size":16,"intermediate_size":32,
        \\"decoder_layers":1,"num_attention_heads":2,"max_output_seq_len":32,"lora_alpha":8.0,"lora_rank":4,
        \\"backbone_config":{"hidden_size":16,"intermediate_size":32,"num_hidden_layers":1,"num_attention_heads":2,
        \\"conv_depthwise_kernel_size":3,"subsampling_channels":[16,16,16],"subsampling_depths":[1,1,1]}}
    ;
    return .{
        .files = try a.dupe(kit.sdk.fixture.File, &.{
            .{ .name = "config.json", .bytes = ss_cfg },
            .{ .name = "model.safetensors", .bytes = try sw.bytes() },
            .{ .name = "mert2/config.json", .bytes = "{\"model_type\":\"mert2\"}" },
            .{ .name = "mert2/model.safetensors", .bytes = try mw.bytes() },
        }),
        .body = body,
    };
}

// ── tests ──

const testing = std.testing;

test "sheetsage2 plugin: formatAbcJson escapes quotes, backslashes and newlines" {
    const got = try formatAbcJson(testing.allocator, "X:1\nK:C\n\"C\"C4|\\\n");
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("{\"abc\":\"X:1\\nK:C\\n\\\"C\\\"C4|\\\\\\n\"}", got);
}

test {
    _ = config;
    _ = audio_mod;
    _ = tok;
    _ = grammar;
    _ = notation;
    _ = transcribe_mod;
}

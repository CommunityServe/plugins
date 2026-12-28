//! Breeze-TTS-2 on the media table. `/v1/audio/speech` turns text into speech with instruction-based
//! voice design (`instruction`), speaker slots (`voice`, "S0".."S9"), and zero-shot cloning from a
//! base64 reference WAV (`ref_audio`) and its transcript (`ref_text`). The result is a 24 kHz mono WAV.

const std = @import("std");
const abi = @import("mlx_serve").abi.media;
const sdk = @import("mlx_serve").sdk;
const job = @import("vendored/job.zig");
const log = @import("mlx_serve").log;
const wav = @import("mlx_serve").wav;
const mlx = @import("mlx_serve").mlx;
const engine = @import("engine.zig");
pub const config = @import("config.zig");
// build.zig names the tests that `mlx-free-test` runs, and nine of the ten live in engine.zig. Zig
// collects a file's tests only when the plugin root references the file's namespace.
comptime {
    _ = engine;
}

pub const plugin = config.plugin;

pub const table = abi.MediaTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .required_file = abi.Str.of(config.required_file),
    .modality = .audio,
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

fn bad(comptime why: []const u8) Verdict {
    return Verdict.refuse(.unsupported, why);
}

const Engine = struct {
    eng: *engine.Engine,
    out: []const u8 = &.{},
};

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.mlx_stream{ .ctx = ctx.stream.ctx };
    const eng = engine.Engine.load(io, gpa, s, ctx.model_dir.slice()) catch |err| {
        out.* = job.failure(err, "breeze_tts load");
        return null;
    };
    const e = gpa.create(Engine) catch {
        eng.deinit();
        out.* = job.failure(error.OutOfMemory, "breeze_tts load");
        return null;
    };
    e.* = .{ .eng = eng };
    return e;
}

fn unload(e: *anyopaque) callconv(.c) void {
    const eng: *Engine = @ptrCast(@alignCast(e));
    eng.eng.deinit();
    gpa.free(eng.out);
    gpa.destroy(eng);
}

const progress_even: u32 = 12;

/// A step of the job the host can watch. The plugin reports a stage with a finished count and a total,
/// where a total of 0 means it does not know the total ahead of time. At each boundary it asks whether
/// the client is still there; the host gives chat its turn inside that call, so the plugin asks once
/// per step and never adds a second yield of its own.
const Progress = struct {
    ctx: *anyopaque,
    cb: *const fn (ctx: *anyopaque, stage: []const u8, step: u32, total: u32) void,
    cancelled_cb: ?*const fn (ctx: *anyopaque) bool = null,

    fn emit(self: Progress, stage: []const u8, done: u32, total: u32) void {
        self.cb(self.ctx, stage, done, total);
    }
    fn boundary(self: Progress) bool {
        const f = self.cancelled_cb orelse return false;
        return f(self.ctx);
    }
};

/// Wrap the table's progress pointer. The host owns the pointer for the whole step, so this keeps it
/// as the context and copies nothing.
fn progressOf(p: *const abi.Progress) Progress {
    return .{ .ctx = @constCast(p), .cb = report, .cancelled_cb = boundary };
}

fn report(ctx: *anyopaque, stage: []const u8, done: u32, total: u32) void {
    const p: *const abi.Progress = @ptrCast(@alignCast(ctx));
    p.report(p.ctx, abi.Str.of(stage), done, total);
}

fn boundary(ctx: *anyopaque) bool {
    const p: *const abi.Progress = @ptrCast(@alignCast(ctx));
    return p.boundary(p.ctx);
}

const Sink = struct {
    buf: std.ArrayList(f32) = .empty,
    p: Progress,
    spp: usize,
    frames_started: u32 = 0,
    last: ?u32 = null,
    failed: bool = false,

    fn emit(self: *Sink, pcm: []const f32) void {
        self.buf.appendSlice(gpa, pcm) catch {
            self.failed = true;
        };
    }

    fn boundary(self: *Sink) bool {
        const done = self.frames_started;
        self.frames_started += 1;
        if (done % progress_even == 0) self.report(done);
        return self.p.boundary();
    }

    fn finish(self: *Sink) void {
        self.report(@intCast(self.buf.items.len / self.spp));
    }

    fn report(self: *Sink, done: u32) void {
        if (self.last) |l| if (l == done) return;
        self.last = done;
        self.p.emit("breeze", done, 0);
    }
};

fn sinkEmit(user: *anyopaque, pcm: []const f32) void {
    const sink: *Sink = @ptrCast(@alignCast(user));
    sink.emit(pcm);
}

fn sinkCancel(user: *anyopaque) bool {
    const sink: *Sink = @ptrCast(@alignCast(user));
    return sink.boundary();
}

/// These request keys must not be refused here. The host consumes some of them for any speech route, for
/// routing, SSE, output format and rate. This plugin reads the rest itself. `step` refuses any other key
/// by name.
const consumed_keys = [_][]const u8{
    "model",        "stream",    "response_format", "speed",
    "input",        "text",      "voice",           "instruction",
    "instructions", "ref_audio", "ref_text",        "seed",
    "max_frames",   "cfg_scale", "temperature",     "top_k",
    "top_p",        "repetition_penalty",
};

fn optFloat(body: *const job.Body, key: []const u8) error{NotNumber}!?f32 {
    const v = body.get(key) orelse return null;
    const f: f64 = switch (v) {
        .null => return null,
        .integer => |i| @floatFromInt(i),
        .float => |fl| fl,
        else => return error.NotNumber,
    };
    if (!std.math.isFinite(f)) return error.NotNumber;
    return @floatCast(f);
}

fn step(e: *anyopaque, req: *const abi.Request, progress: *const abi.Progress) callconv(.c) Verdict {
    const eng: *Engine = @ptrCast(@alignCast(e));
    var body = job.Body.parse(gpa, req.body.slice()) orelse return bad("invalid JSON body");
    defer body.deinit();

    var it = body.parsed.value.object.iterator();
    while (it.next()) |kv| {
        const k = kv.key_ptr.*;
        var known = false;
        for (consumed_keys) |c| known = known or std.mem.eql(u8, k, c);
        if (!known) return req.refuseFmt(
            .unsupported,
            "breeze_tts does not know this field",
            "'{s}' is not supported by breeze_tts",
            .{k},
        );
    }

    if (body.str("response_format")) |rf| if (!std.mem.eql(u8, rf, "wav"))
        return bad("this plugin answers WAV: 'response_format' must be \"wav\"");
    if (body.float("speed")) |sp| if (sp != 1.0)
        return bad("this model speaks at one speed: 'speed' must be 1");
    const text = body.str("input") orelse body.str("text") orelse
        return bad("this route needs text in 'input'");
    if (text.len == 0) return bad("'input' is empty");

    const voice = body.str("voice");
    if (voice) |v| {
        if (!engine.voiceSlotValid(v)) return req.refuseFmt(
            .unsupported,
            "'voice' must be a speaker slot",
            "'voice' must be \"S0\"..\"S9\", not '{s}'",
            .{v},
        );
    }
    // OpenAI's speech field is "instructions" and Breeze's own is "instruction". Either field supplies the
    // instruction.
    const instruction = body.str("instruction") orelse body.str("instructions");

    const ref_audio = body.str("ref_audio");
    var ref_decoded: ?wav.Decoded = null;
    defer if (ref_decoded) |d| gpa.free(d.pcm);
    if (ref_audio) |b64| {
        const ref_bytes = job.base64Decode(gpa, b64) catch
            return bad("'ref_audio' is not valid base64");
        defer gpa.free(ref_bytes);
        ref_decoded = wav.decode(gpa, ref_bytes) catch
            return bad("'ref_audio' is not a decodable WAV");
        const ref_text = body.str("ref_text") orelse
            return bad("'ref_audio' needs its transcript in 'ref_text'");
        if (ref_text.len == 0) return bad("'ref_text' is empty");
    }

    const seed = body.whole("seed") catch
        return bad("'seed' must be a whole number");
    const max_frames = body.whole("max_frames") catch
        return bad("'max_frames' must be a whole number");
    if (max_frames) |m| if (m == 0) return bad("'max_frames' must be at least 1");

    const cfg_scale = (optFloat(&body, "cfg_scale") catch
        return bad("'cfg_scale' must be a finite number")) orelse 1.0;
    if (cfg_scale < 0.0 or cfg_scale > 10.0) return bad("'cfg_scale' must be between 0 and 10");

    const temperature = (optFloat(&body, "temperature") catch
        return bad("'temperature' must be a finite number")) orelse 0.9;
    if (temperature < 0.0 or temperature > 2.0) return bad("'temperature' must be between 0 and 2");

    const top_k_raw = body.whole("top_k") catch
        return bad("'top_k' must be a whole number");
    const top_k: u32 = if (top_k_raw) |k| @intCast(@min(k, @as(u64, std.math.maxInt(u32)))) else 50;

    const top_p = (optFloat(&body, "top_p") catch
        return bad("'top_p' must be a finite number")) orelse 1.0;
    if (top_p <= 0.0 or top_p > 1.0) return bad("'top_p' must be in (0, 1]");

    const repetition_penalty = (optFloat(&body, "repetition_penalty") catch
        return bad("'repetition_penalty' must be a finite number")) orelse 1.1;
    if (repetition_penalty <= 0.0 or repetition_penalty > 5.0) return bad("'repetition_penalty' must be in (0, 5]");

    var sink = Sink{
        .p = progressOf(progress),
        .spp = eng.eng.codec.samplesPerFrame(),
    };
    defer sink.buf.deinit(gpa);

    const er = engine.Request{
        .text = text,
        .voice = voice,
        .instruction = instruction,
        .ref_audio = ref_decoded,
        .ref_text = if (ref_audio != null) body.str("ref_text") else null,
        .max_frames = if (max_frames) |m| @intCast(@min(m, @as(u64, std.math.maxInt(u32)))) else null,
        .seed = seed,
        .cfg_scale = cfg_scale,
        .temperature = temperature,
        .top_k = top_k,
        .top_p = top_p,
        .repetition_penalty = repetition_penalty,
    };
    const st = engine.StreamSpec{
        .emit = &sinkEmit,
        .emit_user = &sink,
        .chunk_frames = 0,
        .cancel = &sinkCancel,
        .cancel_user = &sink,
    };
    eng.eng.synthesizeStream(gpa, er, st) catch |err| return switch (err) {
        error.Cancelled => job.client_left,
        error.EmptyText => bad("'input' has nothing speakable"),
        error.CloneMissingRefText => bad("'ref_audio' needs its transcript in 'ref_text'"),
        error.UnknownVoice => bad("'voice' must be \"S0\"..\"S9\""),
        error.UnsupportedRefRate => bad("'ref_audio' must be mono PCM at 16 or 24 kHz"),
        error.PromptTooLongForFrameBudget => bad("the prompt needs more frames than the budget allows; raise 'max_frames'"),
        error.TokenBeyondTeVocab => bad("the prompt holds a token the text encoder cannot represent"),
        else => {
            log.err("[breeze] synthesis failed: {s}\n", .{@errorName(err)});
            return job.failure(err, "breeze_tts synthesis");
        },
    };

    if (sink.failed) return job.failure(error.OutOfMemory, "breeze_tts output buffer");
    if (sink.buf.items.len == 0) return job.failure(error.NoFramesEmitted, "breeze_tts synthesis");
    sink.finish();

    const bytes = wav.encodePcm16Mono(gpa, sink.buf.items, eng.eng.sampleRate()) catch
        return job.failure(error.OutOfMemory, "breeze_tts wav");
    gpa.free(eng.out);
    eng.out = bytes;
    return .ok;
}

fn encode(e: *anyopaque, out: *abi.Str) callconv(.c) Verdict {
    const eng: *Engine = @ptrCast(@alignCast(e));
    if (eng.out.len == 0) return Verdict.refuse(.failed, "no result: run a job first");
    out.* = abi.Str.of(eng.out);
    return .ok;
}

const fx_te_vocab: u64 = 256;
const fx_te_layers: u64 = 4;
const fx_te_heads: u64 = 2;
const fx_te_head_dim: u64 = 32;
const fx_bh: u64 = 64;
const fx_b_layers: u64 = 2;
const fx_b_heads: u64 = 2;
const fx_b_kv: u64 = 1;
const fx_b_head_dim: u64 = 32;
const fx_dh: u64 = 32;
const fx_d_layers: u64 = 2;
const fx_d_heads: u64 = 2;
const fx_d_head_dim: u64 = 16;
const fx_cb_vocab: u64 = 2051;
const fx_codebooks: u64 = 16;

fn eosRowThatLosesAtFrame0(eos_row: []f32, frame0_hidden: []const f32) void {
    @memset(eos_row, 0);
    for (frame0_hidden, 0..) |x, i| eos_row[i] = -x;
    eos_row[6] += 5.0;
}

/// A generated toy Breeze-TTS-2 with random weights. A seeded run is reproducible.
pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    const T = sdk.tensors.Tensors;
    const th: u64 = fx_te_heads * fx_te_head_dim;
    const inter: u64 = 32;

    var t = T.init(a, 7);
    try t.rand("text_encoder.embed_tokens.weight", .{}, &.{ fx_te_vocab, th }, .BF16, 0.02);
    try t.fill("text_encoder.norm.weight", .{}, &.{th}, .BF16, 1);
    inline for (.{
        .{ "self_attn.q_proj.weight", fx_te_heads * fx_te_head_dim, th, @as(f32, 0.02) },
        .{ "self_attn.k_proj.weight", fx_te_head_dim, th, @as(f32, 0.02) },
        .{ "self_attn.v_proj.weight", fx_te_head_dim, th, @as(f32, 0.02) },
        .{ "self_attn.o_proj.weight", th, fx_te_heads * fx_te_head_dim, @as(f32, 0.02) },
        .{ "mlp.gate_proj.weight", inter, th, @as(f32, 0.05) },
        .{ "mlp.up_proj.weight", inter, th, @as(f32, 0.05) },
        .{ "mlp.down_proj.weight", th, inter, @as(f32, 0.05) },
    }) |w| for (0..fx_te_layers) |i|
        try t.rand("{s}" ++ w[0], .{te_layer(a, i)}, &.{ w[1], w[2] }, .BF16, w[3]);
    for (0..fx_te_layers) |i| {
        const p = te_layer(a, i);
        try t.fill("{s}self_attn.q_norm.weight", .{p}, &.{fx_te_head_dim}, .BF16, 0);
        try t.fill("{s}self_attn.k_norm.weight", .{p}, &.{fx_te_head_dim}, .BF16, 0);
        inline for (.{ "pre_self_attn", "post_self_attn", "pre_feedforward", "post_feedforward" }) |ln|
            try t.fill("{s}" ++ ln ++ "_layernorm.weight", .{p}, &.{th}, .BF16, 1);
    }
    try t.rand("text_encoder_proj.weight", .{}, &.{ th, fx_bh }, .BF16, 0.05);
    inline for (.{
        .{ "self_attn.q_proj.weight", fx_bh, fx_bh, @as(f32, 0.02) },
        .{ "self_attn.k_proj.weight", fx_b_head_dim, fx_bh, @as(f32, 0.02) },
        .{ "self_attn.v_proj.weight", fx_b_head_dim, fx_bh, @as(f32, 0.02) },
        .{ "self_attn.o_proj.weight", fx_bh, fx_bh, @as(f32, 0.02) },
        .{ "mlp.gate_proj.weight", inter, fx_bh, @as(f32, 0.05) },
        .{ "mlp.up_proj.weight", inter, fx_bh, @as(f32, 0.05) },
        .{ "mlp.down_proj.weight", fx_bh, inter, @as(f32, 0.05) },
    }) |w| for (0..fx_b_layers) |i|
        try t.rand("{s}" ++ w[0], .{bb_layer(a, i)}, &.{ w[1], w[2] }, .BF16, w[3]);
    for (0..fx_b_layers) |i| {
        const p = bb_layer(a, i);
        try t.fill("{s}self_attn.q_norm.weight", .{p}, &.{fx_b_head_dim}, .BF16, 0);
        try t.fill("{s}self_attn.k_norm.weight", .{p}, &.{fx_b_head_dim}, .BF16, 0);
        try t.fill("{s}input_layernorm.weight", .{p}, &.{fx_bh}, .BF16, 1);
        try t.fill("{s}post_attention_layernorm.weight", .{p}, &.{fx_bh}, .BF16, 1);
    }
    try t.fill("backbone_model.norm.weight", .{}, &.{fx_bh}, .BF16, 1);
    try t.rand("depth_decoder.model.embed_tokens.weight", .{}, &.{ fx_codebooks * fx_cb_vocab, fx_bh }, .BF16, 0.3);
    try t.rand("depth_decoder.model.inputs_embeds_projector.weight", .{}, &.{ fx_dh, fx_bh }, .BF16, 0.05);
    try t.fill("depth_decoder.model.norm.weight", .{}, &.{fx_dh}, .BF16, 1);
    inline for (.{
        .{ "self_attn.q_proj.weight", fx_dh, fx_dh, @as(f32, 0.02) },
        .{ "self_attn.k_proj.weight", fx_d_heads * fx_d_head_dim / 2, fx_dh, @as(f32, 0.02) },
        .{ "self_attn.v_proj.weight", fx_d_heads * fx_d_head_dim / 2, fx_dh, @as(f32, 0.02) },
        .{ "self_attn.o_proj.weight", fx_dh, fx_dh, @as(f32, 0.02) },
        .{ "mlp.gate_proj.weight", inter, fx_dh, @as(f32, 0.05) },
        .{ "mlp.up_proj.weight", inter, fx_dh, @as(f32, 0.05) },
        .{ "mlp.down_proj.weight", fx_dh, inter, @as(f32, 0.05) },
    }) |w| for (0..fx_d_layers) |i|
        try t.rand("{s}" ++ w[0], .{dd_layer(a, i)}, &.{ w[1], w[2] }, .BF16, w[3]);
    for (0..fx_d_layers) |i| {
        const p = dd_layer(a, i);
        try t.fill("{s}input_layernorm.weight", .{p}, &.{fx_dh}, .BF16, 1);
        try t.fill("{s}post_attention_layernorm.weight", .{p}, &.{fx_dh}, .BF16, 1);
    }
    try t.rand("depth_decoder.codebooks_head.weight", .{}, &.{ fx_codebooks - 1, fx_dh, fx_cb_vocab }, .BF16, 0.02);
    {
        const v = try a.alloc(f32, (fx_cb_vocab + 1) * fx_bh);
        var prng = std.Random.DefaultPrng.init(99);
        for (v) |*x| x.* = prng.random().floatNorm(f32) * 0.02;
        const fixture_frame0_hidden = [_]f32{
            -1.2265625, -1.0859375, -0.23730469, -1.6015625, -2.46875, -0.02368164, -0.78125, -1.15625,
        };
        eosRowThatLosesAtFrame0(v[fx_cb_vocab * fx_bh ..][0..fx_bh], &fixture_frame0_hidden);
        try t.values("lm_head.weight", .{}, &.{ fx_cb_vocab + 1, fx_bh }, .BF16, v);
    }

    var c = T.init(a, 8);
    const lat: u64 = 1024;
    const cbd: u64 = 512;
    const rd: u64 = 256;
    const ph: u64 = 512;
    const dd: u64 = 1536;
    inline for (.{ "rvq_first", "rvq_rest" }, .{ 1, fx_codebooks - 1 }) |q, n| {
        for (0..@intCast(n)) |i| {
            try c.rand("decoder.quantizer." ++ q ++ ".vq.layers.{d}._codebook.embedding_sum", .{i}, &.{ 2048, rd }, .F32, 1);
            try c.fill("decoder.quantizer." ++ q ++ ".vq.layers.{d}._codebook.cluster_usage", .{i}, &.{2048}, .F32, 1);
        }
        try c.rand("decoder.quantizer." ++ q ++ ".output_proj.weight", .{}, &.{ cbd, rd, 1 }, .F32, 0.3);
    }
    try c.rand("decoder.pre_conv.conv.weight", .{}, &.{ lat, cbd, 3 }, .F32, 0.2);
    try c.rand("decoder.pre_conv.conv.bias", .{}, &.{lat}, .F32, 0.1);
    try c.rand("decoder.pre_transformer.input_proj.weight", .{}, &.{ ph, lat }, .F32, 0.2);
    try c.rand("decoder.pre_transformer.input_proj.bias", .{}, &.{ph}, .F32, 0.1);
    try c.rand("decoder.pre_transformer.output_proj.weight", .{}, &.{ lat, ph }, .F32, 0.2);
    try c.rand("decoder.pre_transformer.output_proj.bias", .{}, &.{lat}, .F32, 0.1);
    try c.fill("decoder.pre_transformer.norm.weight", .{}, &.{ph}, .F32, 1);
    for (0..8) |i| {
        const p = "decoder.pre_transformer.layers.{d}.";
        try c.fill(p ++ "input_layernorm.weight", .{i}, &.{ph}, .F32, 1);
        try c.fill(p ++ "post_attention_layernorm.weight", .{i}, &.{ph}, .F32, 1);
        inline for (.{ "q", "k", "v" }) |n| try c.rand(p ++ "self_attn." ++ n ++ "_proj.weight", .{i}, &.{ 1024, ph }, .F32, 0.2);
        try c.rand(p ++ "self_attn.o_proj.weight", .{i}, &.{ ph, 1024 }, .F32, 0.2);
        try c.fill(p ++ "self_attn_layer_scale.scale", .{i}, &.{ph}, .F32, 0.01);
        try c.fill(p ++ "mlp_layer_scale.scale", .{i}, &.{ph}, .F32, 0.01);
        try c.rand(p ++ "mlp.gate_proj.weight", .{i}, &.{ 1024, ph }, .F32, 0.2);
        try c.rand(p ++ "mlp.up_proj.weight", .{i}, &.{ 1024, ph }, .F32, 0.2);
        try c.rand(p ++ "mlp.down_proj.weight", .{i}, &.{ ph, 1024 }, .F32, 0.2);
    }
    for (0..2) |i| {
        try c.rand("decoder.upsample.{d}.0.conv.weight", .{i}, &.{ lat, lat, 2 }, .F32, 0.2);
        try c.rand("decoder.upsample.{d}.0.conv.bias", .{i}, &.{lat}, .F32, 0.1);
        try c.rand("decoder.upsample.{d}.1.dwconv.conv.weight", .{i}, &.{ lat, 1, 7 }, .F32, 0.2);
        try c.rand("decoder.upsample.{d}.1.dwconv.conv.bias", .{i}, &.{lat}, .F32, 0.1);
        try c.fill("decoder.upsample.{d}.1.norm.weight", .{i}, &.{lat}, .F32, 1);
        try c.fill("decoder.upsample.{d}.1.norm.bias", .{i}, &.{lat}, .F32, 0);
        try c.rand("decoder.upsample.{d}.1.pwconv1.weight", .{i}, &.{ 4 * lat, lat }, .F32, 0.2);
        try c.rand("decoder.upsample.{d}.1.pwconv1.bias", .{i}, &.{4 * lat}, .F32, 0.1);
        try c.rand("decoder.upsample.{d}.1.pwconv2.weight", .{i}, &.{ lat, 4 * lat }, .F32, 0.2);
        try c.rand("decoder.upsample.{d}.1.pwconv2.bias", .{i}, &.{lat}, .F32, 0.1);
        try c.fill("decoder.upsample.{d}.1.gamma", .{i}, &.{lat}, .F32, 0.1);
    }
    try c.rand("decoder.decoder.0.conv.weight", .{}, &.{ dd, lat, 7 }, .F32, 0.2);
    try c.rand("decoder.decoder.0.conv.bias", .{}, &.{dd}, .F32, 0.1);
    const rates = [_]u64{ 8, 5, 4, 3 };
    for (rates, 1..) |r, bi| {
        const in: u64 = dd >> @intCast(bi - 1);
        const out: u64 = dd >> @intCast(bi);
        try snake(&c, "decoder.decoder.{d}.block.0", .{bi}, in);
        try c.rand("decoder.decoder.{d}.block.1.conv.weight", .{bi}, &.{ in, out, 2 * r }, .F32, 0.2);
        try c.rand("decoder.decoder.{d}.block.1.conv.bias", .{bi}, &.{out}, .F32, 0.1);
        for (2..5) |u| {
            try snake(&c, "decoder.decoder.{d}.block.{d}.act1", .{ bi, u }, out);
            try c.rand("decoder.decoder.{d}.block.{d}.conv1.conv.weight", .{ bi, u }, &.{ out, out, 7 }, .F32, 0.2);
            try c.rand("decoder.decoder.{d}.block.{d}.conv1.conv.bias", .{ bi, u }, &.{out}, .F32, 0.1);
            try snake(&c, "decoder.decoder.{d}.block.{d}.act2", .{ bi, u }, out);
            try c.rand("decoder.decoder.{d}.block.{d}.conv2.conv.weight", .{ bi, u }, &.{ out, out, 1 }, .F32, 0.2);
            try c.rand("decoder.decoder.{d}.block.{d}.conv2.conv.bias", .{ bi, u }, &.{out}, .F32, 0.1);
        }
    }
    try snake(&c, "decoder.decoder.5", .{}, dd >> 4);
    try c.rand("decoder.decoder.6.conv.weight", .{}, &.{ 1, dd >> 4, 7 }, .F32, 0.2);
    try c.rand("decoder.decoder.6.conv.bias", .{}, &.{1}, .F32, 0.1);

    const toy_config = std.fmt.comptimePrint(
        \\{{"model_type":"breeze_tts","audio_token_id":262144,"audio_eos_token_id":262145,
        \\ "audio_vocab_size":{d},"codebook_pad_token_id":{d},"codebook_size":{d},"num_codebooks":{d},
        \\ "text_vocab_size":{d},"max_position_embeddings":512,
        \\ "text_encoder_config":{{"hidden_size":{d},"num_attention_heads":{d},"num_key_value_heads":1,
        \\  "head_dim":{d},"intermediate_size":32,"num_hidden_layers":{d},"sliding_window":512,
        \\  "rms_norm_eps":1e-6,"eoi_token_index":255,
        \\  "layer_types":["sliding_attention","full_attention","sliding_attention","sliding_attention"]}},
        \\ "backbone_config":{{"hidden_size":{d},"num_attention_heads":{d},"num_key_value_heads":{d},
        \\  "head_dim":{d},"intermediate_size":32,"num_hidden_layers":{d},"rms_norm_eps":1e-6}},
        \\ "depth_decoder_config":{{"hidden_size":{d},"num_attention_heads":{d},"num_key_value_heads":1,
        \\  "head_dim":{d},"intermediate_size":32,"num_hidden_layers":{d},"rms_norm_eps":1e-5,
        \\  "num_codebooks":{d}}}}}
    , .{ fx_cb_vocab, fx_cb_vocab - 1, fx_cb_vocab - 2, fx_codebooks, fx_te_vocab, fx_te_heads * fx_te_head_dim, fx_te_heads, fx_te_head_dim, fx_te_layers, fx_bh, fx_b_heads, fx_b_kv, fx_b_head_dim, fx_b_layers, fx_dh, fx_d_heads, fx_d_head_dim, fx_d_layers, fx_codebooks });

    return .{
        .files = try a.dupe(sdk.fixture.File, &.{
            .{ .name = "config.json", .bytes = toy_config },
            .{ .name = "tokenizer.json", .bytes = try sdk.byte_tokenizer.json(a, &.{}) },
            .{ .name = "model.safetensors", .bytes = try t.bytes() },
            .{ .name = "audio_tokenizer/model.safetensors", .bytes = try c.bytes() },
            .{ .name = "audio_tokenizer/config.json", .bytes =
            \\{"model_type":"mimi"}
            },
        }),
        .body = "{\"input\":\"hi\"}",
    };
}

fn te_layer(a: std.mem.Allocator, i: usize) []const u8 {
    return std.fmt.allocPrint(a, "text_encoder.layers.{d}.", .{i}) catch @panic("oom");
}
fn bb_layer(a: std.mem.Allocator, i: usize) []const u8 {
    return std.fmt.allocPrint(a, "backbone_model.layers.{d}.", .{i}) catch @panic("oom");
}
fn dd_layer(a: std.mem.Allocator, i: usize) []const u8 {
    return std.fmt.allocPrint(a, "depth_decoder.model.layers.{d}.", .{i}) catch @panic("oom");
}

fn snake(c: *sdk.tensors.Tensors, comptime fmt: []const u8, args: anytype, ch: u64) !void {
    try c.rand(fmt ++ ".alpha", args, &.{ch}, .F32, 0.1);
    try c.rand(fmt ++ ".beta", args, &.{ch}, .F32, 0.1);
}

const testing = std.testing;
const MediaPack = @import("vendored/media_pack.zig").MediaPack(@This());

test "breeze_tts plugin: a fixture job is a deterministic WAV; misuse is refused by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    log.enableStderr();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    const run1 = try pack.run(pack.fx.body);
    if (run1 == .refused) std.debug.print("breeze fixture job refused: {s}\n", .{run1.refused.why.slice()});
    const first = try arena.allocator().dupe(u8, run1.ok);
    try testing.expectEqualStrings("RIFF", first[0..4]);
    try testing.expect(first.len > 44);
    const cap_bytes: u64 = 44 + 2 * (6 * 1920);
    try testing.expect(first.len < cap_bytes);
    try testing.expectEqualSlices(u8, first, (try pack.run(pack.fx.body)).ok);
    try testing.expectEqualStrings("this route needs text in 'input'", (try pack.run("{}")).refused.why.slice());
    try testing.expectEqualStrings("breeze_tts does not know this field", (try pack.run("{\"input\":\"hi\",\"max_new_tokens\":5}")).refused.why.slice());
    const tuned = try pack.run("{\"input\":\"hi\",\"cfg_scale\":2.0,\"temperature\":0.7,\"top_k\":40,\"top_p\":0.9,\"repetition_penalty\":1.15}");
    try testing.expectEqualStrings("RIFF", tuned.ok[0..4]);
    try testing.expectEqualStrings("'cfg_scale' must be between 0 and 10", (try pack.run("{\"input\":\"hi\",\"cfg_scale\":-1}")).refused.why.slice());
    try testing.expectEqualStrings("'temperature' must be between 0 and 2", (try pack.run("{\"input\":\"hi\",\"temperature\":2.5}")).refused.why.slice());
    try testing.expectEqualStrings("'top_k' must be a whole number", (try pack.run("{\"input\":\"hi\",\"top_k\":-1}")).refused.why.slice());
    try testing.expectEqualStrings("'top_p' must be in (0, 1]", (try pack.run("{\"input\":\"hi\",\"top_p\":0}")).refused.why.slice());
    try testing.expectEqualStrings("'repetition_penalty' must be in (0, 5]", (try pack.run("{\"input\":\"hi\",\"repetition_penalty\":0}")).refused.why.slice());
}

test "breeze_tts plugin: progress counts finished frames and leaves the total unknown" {
    const Seen = struct {
        n: usize = 0,
        stage_ok: bool = true,
        steps: [4]u32 = undefined,
        totals: [4]u32 = undefined,
        fn report(ctx: *anyopaque, stage: []const u8, done: u32, total: u32) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.stage_ok = self.stage_ok and std.mem.eql(u8, stage, "breeze");
            self.steps[self.n] = done;
            self.totals[self.n] = total;
            self.n += 1;
        }
    };
    var seen = Seen{};
    var sink = Sink{ .p = .{ .ctx = &seen, .cb = Seen.report }, .spp = 4 };
    defer sink.buf.deinit(std.heap.c_allocator);
    for (0..25) |_| _ = sink.boundary();
    const pcm: [100]f32 = @splat(0);
    sink.emit(&pcm);
    sink.finish();
    try testing.expect(seen.stage_ok);
    try testing.expectEqualSlices(u32, &.{ 0, 12, 24, 25 }, seen.steps[0..seen.n]);
    try testing.expectEqualSlices(u32, &.{ 0, 0, 0, 0 }, seen.totals[0..seen.n]);
    sink.finish();
    try testing.expectEqual(@as(usize, 4), seen.n);
    try testing.expectEqual(@as(usize, 100), sink.buf.items.len);
}

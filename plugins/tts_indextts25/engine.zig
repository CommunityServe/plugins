const std = @import("std");
const log = @import("mlx_serve").log;
const mlx = @import("mlx_serve").mlx;
const mlx_scope = @import("mlx_serve").mlx_scope;
const model_mod = @import("mlx_serve").weights.load;

const common = @import("common.zig");
const config = @import("config.zig");
const npz = @import("npz.zig");
const frontend_mod = @import("frontend.zig");
const gpt_mod = @import("gpt.zig");
const emo_vec_mod = @import("emo_vec.zig");
const codec_dec_mod = @import("codec_dec.zig");
const s2mel_mod = @import("s2mel.zig");
const bigvgan_mod = @import("bigvgan.zig");
const ref_fe_mod = @import("ref_fe.zig");
const ref_audio_mod = @import("ref_audio.zig");
const qwen3 = @import("qwen3.zig");
const qwen_emo = @import("qwen_emo.zig");

const Weights = model_mod.Weights;
const S = mlx.mlx_stream;
const Array = mlx.mlx_array;

pub const Lang = config.Lang;

/// Post-run silence compression, at the reference's values. The silence token is 52, and runs of 30 tokens
/// shrink to 10.
pub const silence_token: u32 = 52;
pub const silence_keep_from: u32 = 30;
pub const silence_keep_to: u32 = 10;

/// A reference audio, in the form a request carries it.
pub const Reference = union(enum) {
    /// The bytes of an `.npz` speaker cache, which the caller keeps. Synthesis parses them and frees the cache it
    /// parsed.
    npz: []const u8,
    /// A cache the caller built from a WAV, as `Engine.cacheFromWav` does, and keeps. Synthesis reads it and frees
    /// nothing.
    cache: *const npz.SpeakerCache,
};

/// The emotion source of a request. The request layer refuses a body that names two.
pub const EmotionSource = union(enum) {
    none,
    /// A second reference audio. Synthesis reads its `spk_cond_emb` alone.
    reference: Reference,
    /// The explicit-name blend. The request layer has already validated it against the 8 category names.
    weights: emo_vec_mod.EmoWeights,
    /// Text for the pack's Qwen emotion classifier. The caller owns it until synthesis returns.
    qwen_text: []const u8,
};

/// A parsed request. `reference` is required.
pub const Request = struct {
    text: []const u8,
    reference: Reference,
    emotion: EmotionSource = .none,
    language: Lang = .auto,
    emo_alpha: f32 = 0.6,
    use_random: bool = false,
    temperature: f32 = 0.8,
    top_p: f32 = 0.8,
    top_k: u32 = 30,
    repetition_penalty: f32 = 10.0,
    diffusion_steps: u32 = 16,
    cfg_rate: f32 = 0.7,
    duration_factor: f64 = 1.0,
    max_mel_tokens: u32 = 1500,
    max_text_tokens_per_segment: u32 = 120,
    /// Milliseconds of silence between segments. At 0, the upstream API's default, a 50 ms linear crossfade
    /// joins the segments instead. The upstream CLI passes 200.
    interval_silence: u32 = 0,
    text_normalization: bool = true,
    seed: ?u64 = null,
};

/// A reference as synthesis holds it. The slices belong to the caller, or to this synthesis when `owned` is set.
const RequestCache = struct {
    cache: npz.SpeakerCache,
    owned: bool,

    fn deinit(self: *RequestCache, a: std.mem.Allocator) void {
        if (self.owned) self.cache.deinit(a);
    }
};

/// Resolves one reference against the loaded pack. An `.npz` is parsed and owned by the result. A cache that came
/// with the request is borrowed. The emotion role answers a refused cache under the emotion reference's name.
fn resolveReference(
    a: std.mem.Allocator,
    source: Reference,
    revision: []const u8,
    conditioning_width: usize,
    comptime role: enum { speaker, emotion },
) !RequestCache {
    switch (source) {
        .npz => |bytes| {
            const cache = npz.parse(a, bytes, revision, conditioning_width) catch |err| return switch (role) {
                .speaker => err,
                .emotion => switch (err) {
                    error.BadSpeakerCache => error.BadEmotionCache,
                    error.SpeakerCacheRevision => error.EmotionCacheRevision,
                    else => err,
                },
            };
            return .{ .cache = cache, .owned = true };
        },
        .cache => |cache| return .{ .cache = cache.*, .owned = false },
    }
}

/// Streaming controls. `emit` receives f32 PCM as it becomes final. A whole segment goes out with the interval
/// silence after it, the last segment without it. With a crossfade, a segment goes out without its last 50 ms.
/// Those samples leave with the next segment, and the last segment leaves with its end. `progress` folds the
/// host's per-segment report ("indextts", done, total). `cancel` is the boundary polled per GPT step, per Euler
/// step and per segment.
pub const StreamSpec = struct {
    pub const Emit = *const fn (user: *anyopaque, pcm: []const f32) void;
    emit: Emit,
    emit_user: *anyopaque,
    progress: ?*const fn (user: *anyopaque, done: u32, total: u32) void = null,
    progress_user: ?*anyopaque = null,
    cancel: ?*const fn (ctx: ?*anyopaque) bool = null,
    cancel_user: ?*anyopaque = null,
};

/// The upstream's default `GenerateOptions.segment_overlap` (runtime.py), the crossfade's length in ms.
const segment_overlap_ms: u32 = 50;

/// The reference's `crossfade_segments` (generate.py) as a stream. Upstream joins finished segments with a
/// linear crossfade of `overlap` samples once both sides are at least that long, and concatenates them
/// otherwise. `tail` holds what cannot go out yet. It is the last `overlap` samples of everything folded in so
/// far, or all of it while that is shorter than the overlap. The tail makes the mix at a boundary use the same
/// samples upstream mixes there.
const Crossfade = struct {
    overlap: usize,
    tail: std.ArrayList(f32) = .empty,
    mix: []f32,

    fn init(allocator: std.mem.Allocator, overlap: usize) !Crossfade {
        return .{ .overlap = overlap, .mix = try allocator.alloc(f32, overlap) };
    }

    fn deinit(self: *Crossfade, allocator: std.mem.Allocator) void {
        self.tail.deinit(allocator);
        allocator.free(self.mix);
    }

    fn push(self: *Crossfade, allocator: std.mem.Allocator, seg: []const f32, emit: StreamSpec.Emit, user: *anyopaque) !void {
        if (seg.len == 0 or self.overlap == 0) {
            if (seg.len > 0) emit(user, seg);
            return;
        }
        if (self.tail.items.len < self.overlap or seg.len < self.overlap) {
            return self.pushConcatenated(allocator, seg, emit, user);
        }
        const n = self.overlap;
        // `mx.linspace(1, 0, n)` and `mx.linspace(0, 1, n)`: fade out over the tail, in over the head.
        const step: f32 = @floatCast(1.0 / @as(f64, @floatFromInt(n - 1)));
        for (self.mix, self.tail.items, seg[0..n], 0..) |*m, prev, cur, i| {
            const t = @as(f32, @floatFromInt(i)) * step;
            m.* = prev * (1.0 - t) + cur * t;
        }
        const rest = seg[n..];
        if (rest.len >= n) {
            emit(user, self.mix);
            emit(user, rest[0 .. rest.len - n]);
            @memcpy(self.tail.items, rest[rest.len - n ..]);
        } else {
            if (rest.len > 0) emit(user, self.mix[0..rest.len]);
            self.tail.shrinkRetainingCapacity(n - rest.len);
            @memcpy(self.tail.items, self.mix[rest.len..]);
            try self.tail.appendSlice(allocator, rest);
        }
    }

    /// Joins a segment by concatenation, which is what upstream does when the tail or the segment is shorter than
    /// the overlap. Samples go out as far as the last `overlap` allow, and `tail` holds the rest.
    fn pushConcatenated(self: *Crossfade, allocator: std.mem.Allocator, seg: []const f32, emit: StreamSpec.Emit, user: *anyopaque) !void {
        const n = self.overlap;
        const held = self.tail.items.len + seg.len;
        if (held <= n) {
            try self.tail.appendSlice(allocator, seg);
            return;
        }
        const release = held - n;
        if (release < self.tail.items.len) {
            emit(user, self.tail.items[0..release]);
            const kept = self.tail.items.len - release;
            std.mem.copyForwards(f32, self.tail.items[0..kept], self.tail.items[release..]);
            self.tail.shrinkRetainingCapacity(kept);
            try self.tail.appendSlice(allocator, seg);
        } else {
            emit(user, self.tail.items);
            const from_seg = release - self.tail.items.len;
            emit(user, seg[0..from_seg]);
            self.tail.clearRetainingCapacity();
            try self.tail.appendSlice(allocator, seg[from_seg..]);
        }
    }

    fn flush(self: *Crossfade, emit: StreamSpec.Emit, user: *anyopaque) void {
        if (self.tail.items.len > 0) emit(user, self.tail.items);
        self.tail.clearRetainingCapacity();
    }
};

pub const Engine = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    cfg: config.Config,
    /// The pack's `source_revision`. A speaker cache built from another revision is refused by name.
    revision: []const u8,
    /// The pack directory. It is kept for the front end's lazy load.
    model_dir: []const u8,
    /// The reference-audio front end for a WAV reference. The first request that needs it loads it.
    ref_fe: ?ref_fe_mod.RefFrontend = null,
    /// The text-to-emotion classifier. The first Qwen request loads it, and it stays loaded.
    qwen: ?qwen3.Model = null,
    has_qwen_emotion: bool,
    /// The last Qwen call's observable result and timings, for `gpu_harness.zig`. `last_qwen_step_ms` excludes
    /// the load.
    last_qwen_weights: ?emo_vec_mod.EmoWeights = null,
    last_qwen_step_ms: ?u64 = null,
    last_qwen_load_ms: ?u64 = null,
    /// The host's inference stream, as `load` received it. The engine never starts a GPU thread of its own.
    stream: S = .{},
    gpt: gpt_mod.Gpt,
    emo: emo_vec_mod.EmoVec,
    codec: codec_dec_mod.CodecDec,
    s2mel: s2mel_mod.S2Mel,
    bigvgan: bigvgan_mod.BigVGAN,
    frontend: frontend_mod.Frontend,
    logits_work: []f32,
    order: []usize,
    top: []f32,

    /// Loads the pack from `model_dir` on the host's stream `s`, the inference thread's only MLX stream.
    /// Weights load with `keep_f16`. The pack is fp16, and the kit's default f16-to-bf16 narrow would corrupt
    /// the quantized GPT's group scales.
    pub fn load(io: std.Io, allocator: std.mem.Allocator, s: S, model_dir: []const u8) !*Engine {
        if (model_dir.len == 0 or !std.fs.path.isAbsolute(model_dir)) return error.InvalidModelDir;

        const cfg = config.readRootConfig(io, allocator, model_dir) catch |e| return fail("{s} config.json refused", .{model_dir}, e);
        const revision = config.readSourceRevision(io, allocator, model_dir) catch |e| return fail("{s} model_manifest.json refused", .{model_dir}, e);

        var w = try model_mod.loadWeightsOpt(io, allocator, model_dir, .{
            .keep_f16 = true,
            .skip = &config.skipSynthesisDead,
        });
        defer w.deinit();

        const self = try allocator.create(Engine);
        errdefer allocator.destroy(self);
        self.* = .{
            .alloc = allocator,
            .io = io,
            .cfg = cfg,
            .revision = revision,
            .model_dir = try allocator.dupe(u8, model_dir),
            .has_qwen_emotion = config.hasQwenEmotionFiles(io, model_dir),
            .stream = s,
            .gpt = undefined,
            .emo = undefined,
            .codec = undefined,
            .s2mel = undefined,
            .bigvgan = undefined,
            .frontend = undefined,
            .logits_work = try allocator.alloc(f32, cfg.mel_codes),
            .order = try allocator.alloc(usize, cfg.mel_codes),
            .top = try allocator.alloc(f32, cfg.mel_codes),
        };
        errdefer {
            allocator.free(self.model_dir);
            allocator.free(self.logits_work);
            allocator.free(self.order);
            allocator.free(self.top);
        }
        self.gpt = try gpt_mod.Gpt.load(allocator, &w, &self.cfg);
        errdefer self.gpt.deinit();
        self.emo = try emo_vec_mod.EmoVec.load(io, allocator, &w, model_dir, &self.cfg);
        errdefer self.emo.deinit();
        self.codec = try codec_dec_mod.CodecDec.load(allocator, &w, &self.cfg);
        errdefer self.codec.deinit();
        self.s2mel = try s2mel_mod.S2Mel.load(allocator, &w, s, &self.cfg);
        errdefer self.s2mel.deinit();
        self.bigvgan = try bigvgan_mod.BigVGAN.load(allocator, &w, s, &self.cfg);
        errdefer self.bigvgan.deinit();
        self.frontend = try frontend_mod.Frontend.load(io, allocator, model_dir, &self.cfg);
        return self;
    }

    pub fn deinit(self: *Engine) void {
        const a = self.alloc;
        self.gpt.deinit();
        self.emo.deinit();
        self.codec.deinit();
        self.s2mel.deinit();
        self.bigvgan.deinit();
        self.frontend.deinit();
        if (self.ref_fe) |*fe| fe.deinit();
        if (self.qwen) |*model| model.deinit();
        a.free(self.revision);
        a.free(self.model_dir);
        a.free(self.logits_work);
        a.free(self.top);
        a.free(self.order);
        a.destroy(self);
    }

    pub fn sampleRate(self: *const Engine) u32 {
        return self.cfg.sample_rate;
    }

    fn refFrontend(self: *Engine) !*ref_fe_mod.RefFrontend {
        if (self.ref_fe == null) {
            if (!config.hasFrontendFiles(self.io, self.model_dir)) return error.NoFrontendWeights;
            self.ref_fe = try ref_fe_mod.RefFrontend.load(self.io, self.alloc, self.model_dir, self.stream);
        }
        return &self.ref_fe.?;
    }

    /// The host runs a media table's jobs on its one inference thread, and that thread is the only MLX caller
    /// (mlx-serve `docs/plugin-media.md`, `docs/reference.md`). `qwen` therefore needs no lock.
    fn qwenModel(self: *Engine) !*qwen3.Model {
        if (!self.has_qwen_emotion) return error.NoQwenEmotionModel;
        if (self.qwen == null) {
            const dir = std.fs.path.join(self.alloc, &.{ self.model_dir, "qwen_emotion" }) catch |err|
                return fail("qwen emotion load failed", .{}, err);
            defer self.alloc.free(dir);
            const started = std.Io.Clock.awake.now(self.io).nanoseconds;
            self.qwen = qwen3.Model.load(self.io, self.alloc, dir) catch |err|
                return fail("qwen emotion load failed", .{}, err);
            self.last_qwen_load_ms = @intCast(@divTrunc(std.Io.Clock.awake.now(self.io).nanoseconds - started, std.time.ns_per_ms));
        }
        return &self.qwen.?;
    }

    fn classifyQwen(self: *Engine, allocator: std.mem.Allocator, model: *qwen3.Model, text: []const u8) !emo_vec_mod.EmoWeights {
        const prompt = try qwen_emo.renderPrompt(allocator, text);
        defer allocator.free(prompt);
        const ids = model.encode(allocator, prompt) catch |err| return fail("qwen emotion encode failed", .{}, err);
        defer allocator.free(ids);
        if (ids.len > qwen_emo.max_prompt_tokens) return error.EmoPromptTooLong;
        var raw: std.ArrayList(u8) = .empty;
        defer raw.deinit(allocator);
        model.generate(allocator, self.stream, ids, &raw) catch |err| return fail("qwen emotion generate failed", .{}, err);
        return qwen_emo.parse(raw.items, text);
    }

    /// Builds the speaker cache an `.npz` carries from the WAV reference `wav_bytes`, in-process. The work
    /// takes seconds on the GPU. The call polls the cancel boundary before the work, after it and between its
    /// stages. `field` is the request field the bytes came from, and its named refusals answer by that name.
    /// `need` picks the whole cache or `spk_cond_emb` alone. The result belongs to `allocator`, as a parsed
    /// cache does.
    pub fn cacheFromWav(
        self: *Engine,
        allocator: std.mem.Allocator,
        wav_bytes: []const u8,
        spec: *const StreamSpec,
        need: ref_fe_mod.Need,
        comptime field: []const u8,
    ) !npz.SpeakerCache {
        if (cancelled(spec)) return error.Cancelled;
        const audio = ref_audio_mod.decode(allocator, wav_bytes) catch |err|
            return failRef("reference audio decode failed", field, err);
        defer allocator.free(audio.pcm);
        const fe = self.refFrontend() catch |err| return failRef("reference frontend load failed", field, err);
        if (cancelled(spec)) return error.Cancelled;
        const cache = fe.cacheFromWav(allocator, audio, &self.s2mel, need, .{ .probe = spec.cancel, .ctx = spec.cancel_user }, self.stream) catch |err|
            return failRef("reference audio features failed", field, err);
        if (cancelled(spec)) {
            var c = cache;
            c.deinit(allocator);
            return error.Cancelled;
        }
        return cache;
    }

    /// Streaming synthesis, one segment at a time. The CFM needs a segment's whole code sequence. See StreamSpec.
    pub fn synthesizeStream(self: *Engine, allocator: std.mem.Allocator, req: Request, spec: StreamSpec) !void {
        const st = &spec;
        if (req.text.len == 0) return error.EmptyText;
        const s = self.stream;
        self.last_qwen_weights = null;
        self.last_qwen_step_ms = null;
        self.last_qwen_load_ms = null;

        const width: usize = @intCast(self.cfg.length_channels);
        var speaker = try resolveReference(allocator, req.reference, self.revision, width, .speaker);
        defer speaker.deinit(allocator);
        const cache: *const npz.SpeakerCache = &speaker.cache;

        // Qwen's result takes the explicit blend's path, so `emo_alpha` scales a Qwen blend and a named blend the
        // same way (generate_v25.py `_emotion_vector`).
        var emotion_reference: ?RequestCache = null;
        defer if (emotion_reference) |*r| r.deinit(allocator);
        var weights: ?emo_vec_mod.EmoWeights = null;
        switch (req.emotion) {
            .none => {},
            .reference => |source| emotion_reference = try resolveReference(allocator, source, self.revision, width, .emotion),
            .weights => |w| weights = w,
            .qwen_text => |text| {
                const model = try self.qwenModel();
                const started = std.Io.Clock.awake.now(self.io).nanoseconds;
                const classified = try self.classifyQwen(allocator, model, text);
                self.last_qwen_step_ms = @intCast(@divTrunc(std.Io.Clock.awake.now(self.io).nanoseconds - started, std.time.ns_per_ms));
                self.last_qwen_weights = classified;
                weights = classified;
            },
        }

        const seed = req.seed orelse 42;
        var rng = gpt_mod.Rng.init(seed);

        var scope = mlx_scope.Scope.init(allocator, s);
        defer scope.deinit();

        const style = try scope.fromF32(cache.style, &.{ 1, @intCast(self.cfg.style_dim) });
        const spk_raw = self.emo.speakerEmbedding(style, s) catch |err| return fail("conditioning speakerEmbedding failed", .{}, err);
        const spk = try scope.keep(spk_raw);
        const emo_raw = self.emo.emotionVector(
            style,
            try scope.fromF32(cache.spk_cond_emb, &.{ 1, @intCast(cache.T), 1024 }),
            if (emotion_reference) |*r| try scope.fromF32(r.cache.spk_cond_emb, &.{ 1, @intCast(r.cache.T), 1024 }) else null,
            if (weights) |*w| w else null,
            req.emo_alpha,
            req.use_random,
            seed,
            s,
        ) catch |err| return fail("conditioning emotionVector failed", .{}, err);
        const emo = try scope.keep(emo_raw);
        const cond = try scope.keep(try self.emo.condPrefix(spk, emo, s));

        var kv = try self.gpt.initKv(allocator);
        defer kv.deinit();

        const segments = try self.frontend.segment(
            allocator,
            req.text,
            req.language,
            req.max_text_tokens_per_segment,
            req.text_normalization,
        );
        defer {
            for (segments) |seg| allocator.free(seg.ids);
            allocator.free(segments);
        }
        const total: u32 = @intCast(segments.len);

        const silence: []f32 = try allocator.alloc(f32, @as(usize, req.interval_silence) * self.cfg.sample_rate / 1000);
        defer allocator.free(silence);
        @memset(silence, 0);
        var join: ?Crossfade = if (req.interval_silence == 0 and total > 1)
            try Crossfade.init(allocator, @as(usize, segment_overlap_ms) * self.cfg.sample_rate / 1000)
        else
            null;
        defer if (join) |*cf| cf.deinit(allocator);

        for (segments, 0..) |seg, si| {
            if (cancelled(st)) return error.Cancelled;
            const generated = try self.generateCodes(allocator, &req, seg, cond, &kv, &rng, st);
            defer allocator.free(generated);
            const wave = try self.decodeSegment(allocator, &scope, &req, cache, style, generated, seed, si, st);
            const joined: ?*Crossfade = if (join) |*cf| cf else null;
            try self.emitSegment(allocator, wave, st, joined, silence, si + 1 == segments.len);
            if (st.progress) |pr| pr(st.progress_user orelse st.emit_user, @intCast(si + 1), total);
        }
        if (join) |*cf| cf.flush(st.emit, st.emit_user);
    }

    /// One segment's mel tokens from the GPT: the prefill, then sampling to the stop token or the request's cap.
    /// The tokens come back before silence compression, and the caller frees them. `spec` is polled before every
    /// sampled token.
    fn generateCodes(
        self: *Engine,
        a: std.mem.Allocator,
        req: *const Request,
        seg: frontend_mod.Segment,
        cond: Array,
        kv: *gpt_mod.KvCache,
        rng: *gpt_mod.Rng,
        spec: *const StreamSpec,
    ) ![]u32 {
        const s = self.stream;
        const p = self.gpt.prepareInputs(seg.ids, seg.lang_id, cond, s) catch |err| return fail("gpt prepareInputs failed", .{}, err);
        var logits = self.gpt.prefill(p, kv, s) catch |err| return fail("gpt prefill failed", .{}, err);
        var generated: std.ArrayList(u32) = .empty;
        errdefer generated.deinit(a);
        const cap: usize = @min(req.max_mel_tokens, self.cfg.max_mel_tokens);
        while (generated.items.len < cap) {
            if (cancelled(spec)) return error.Cancelled;
            const tok: u32 = @intCast(try gpt_mod.sampleToken(
                rng,
                logits,
                generated.items,
                .{
                    .temperature = req.temperature,
                    .top_k = req.top_k,
                    .top_p = req.top_p,
                    .repetition_penalty = req.repetition_penalty,
                },
                self.logits_work,
                self.order,
                self.top,
            ));
            if (tok == self.cfg.stop_mel) {
                break;
            }
            try generated.append(a, tok);
            logits = self.gpt.step(tok, kv, s) catch |err| return fail("gpt step failed at generated {d}", .{generated.items.len}, err);
        }
        return generated.toOwnedSlice(a);
    }

    /// One segment's waveform from its mel tokens: the silence runs compressed, then the codec, the CFM and
    /// BigVGAN. Every array it builds stays in `scope` until the caller frees the scope, and the waveform is the
    /// last of them.
    fn decodeSegment(
        self: *Engine,
        a: std.mem.Allocator,
        scope: *mlx_scope.Scope,
        req: *const Request,
        cache: *const npz.SpeakerCache,
        style: Array,
        generated: []const u32,
        request_seed: u64,
        segment_index: usize,
        spec: *const StreamSpec,
    ) !Array {
        const s = self.stream;
        const codes = try gpt_mod.compressSilence(a, generated, silence_token, silence_keep_from, silence_keep_to);
        defer a.free(codes);
        const codes_i32 = try a.alloc(i32, codes.len);
        defer a.free(codes_i32);
        for (codes, 0..) |c, i| codes_i32[i] = @intCast(c);
        const codes_arr = try scope.fromI32(codes_i32, &.{ 1, @intCast(codes.len) });
        const latent_decoded = self.codec.decode(codes_arr, s) catch |err| return fail("codec decode failed", .{}, err);
        const latent = try scope.keep(latent_decoded);
        const prompt_condition = try scope.fromF32(cache.prompt_condition, &.{ 1, @intCast(cache.mel_T), @intCast(self.cfg.length_channels) });
        const mu_raw = self.s2mel.project(latent, prompt_condition, req.duration_factor, s) catch |err| return fail("s2mel project failed", .{}, err);
        const mu = try scope.keep(mu_raw);
        // The reference's solve_euler (models/s2mel/cfm.py) builds prompt_x = concat([ref_mel, zeros]), and
        // the DiT's cond_x_merge_linear (models/s2mel/dit.py) consumes it. Without the prompt mel this would
        // be the CFG-null branch.
        const ref_mel = try scope.fromF32(cache.ref_mel, &.{ 1, @intCast(self.cfg.mel_bands), @intCast(cache.mel_T) });
        const mel_sampled = self.s2mel.samplePrompted(
            mu,
            ref_mel,
            style,
            cache.mel_T,
            req.diffusion_steps,
            req.cfg_rate,
            request_seed ^ @as(u64, segment_index),
            &probeCancelled,
            @ptrCast(@constCast(spec)),
            s,
        ) catch |err| return fail("s2mel CFM failed", .{}, err);
        const mel_full = try scope.keep(mel_sampled);
        // Slice the prompt frames off, as the reference does (generate_v25.py `_synthesize_segment`). The
        // CFM's first Tm frames re-draw the reference.
        var mel_handle = mlx.mlx_array_new();
        {
            const frames = mlx.getShape(mel_full);
            const start = [_]c_int{ 0, 0, @intCast(cache.mel_T) };
            const stop = [_]c_int{ 1, @intCast(self.cfg.mel_bands), @intCast(frames[frames.len - 1]) };
            const stride = [_]c_int{ 1, 1, 1 };
            try mlx.check(mlx.mlx_slice(&mel_handle, mel_full, &start, 3, &stop, 3, &stride, 3, s));
        }
        const mel = try scope.keep(mel_handle);
        const wave_decoded = self.bigvgan.decode(mel, s) catch |err| return fail("bigvgan decode failed", .{}, err);
        return scope.keep(wave_decoded);
    }

    /// One segment's samples as the stream emits them: read back from the GPU and clamped, then joined to what
    /// went before. A crossfade folds them in. Otherwise the interval silence follows every segment but the last.
    fn emitSegment(
        self: *Engine,
        a: std.mem.Allocator,
        wave: Array,
        spec: *const StreamSpec,
        join: ?*Crossfade,
        silence: []const f32,
        is_last: bool,
    ) !void {
        var seg_pcm: std.ArrayList(f32) = .empty;
        defer seg_pcm.deinit(a);
        {
            var f32arr: Array = .{};
            defer _ = mlx.mlx_array_free(f32arr);
            try mlx.check(mlx.mlx_astype(&f32arr, wave, .float32, self.stream));
            try mlx.check(mlx.mlx_array_eval(f32arr));
            const ptr = mlx.mlx_array_data_float32(f32arr) orelse return error.MlxFailure;
            const shape = mlx.getShape(wave);
            const n: usize = @intCast(shape[shape.len - 1]);
            const samples = ptr[0..n];
            // The reference divides by a peak above 1.0 first (generate_v25.py `_synthesize_segment`).
            // BigVGAN.decode already clips to ±1, so the level is the model's.
            try seg_pcm.ensureUnusedCapacity(a, samples.len);
            for (samples) |x| seg_pcm.appendAssumeCapacity(std.math.clamp(x, -0.99, 0.99));
        }
        if (join) |cf| {
            try cf.push(a, seg_pcm.items, spec.emit, spec.emit_user);
        } else {
            if (!is_last) try seg_pcm.appendSlice(a, silence);
            spec.emit(spec.emit_user, seg_pcm.items);
        }
    }
};

/// `crossfade_segments` transcribed from generate.py. The whole result is rebuilt at each boundary.
fn referenceJoin(a: std.mem.Allocator, segs: []const []const f32, overlap: usize) ![]f32 {
    var result: std.ArrayList(f32) = .empty;
    errdefer result.deinit(a);
    const n = overlap;
    const step: f32 = @floatCast(1.0 / @as(f64, @floatFromInt(n - 1)));
    for (segs) |seg| {
        if (result.items.len < n or seg.len < n) {
            try result.appendSlice(a, seg);
            continue;
        }
        var out: std.ArrayList(f32) = .empty;
        errdefer out.deinit(a);
        try out.appendSlice(a, result.items[0 .. result.items.len - n]);
        const prev = result.items[result.items.len - n ..];
        for (0..n) |i| {
            const t = @as(f32, @floatFromInt(i)) * step;
            try out.append(a, prev[i] * (1.0 - t) + seg[i] * t);
        }
        try out.appendSlice(a, seg[n..]);
        result.deinit(a);
        result = out;
    }
    return result.toOwnedSlice(a);
}

test "crossfade: segments fold the way the reference's crossfade_segments joins them" {
    const Collector = struct {
        out: std.ArrayList(f32) = .empty,
        fn emit(user: *anyopaque, pcm: []const f32) void {
            const self: *@This() = @ptrCast(@alignCast(user));
            self.out.appendSlice(testing.allocator, pcm) catch @panic("out of memory");
        }
    };
    const a = testing.allocator;
    const patterns = [_]struct { name: []const u8, lens: []const usize }{
        .{ .name = "two long segments", .lens = &.{ 2000, 2000 } },
        .{ .name = "three long segments", .lens = &.{ 2000, 2000, 2000 } },
        .{ .name = "a short segment after a long one", .lens = &.{ 1102, 50, 3000 } },
        .{ .name = "short segments that together stay under the overlap, then a long one", .lens = &.{ 3, 2, 9, 4, 1102 } },
        .{ .name = "exact-overlap segments, an empty one, a 7-sample one, then a long one", .lens = &.{ 1102, 1102, 0, 1102, 7, 2500 } },
        .{ .name = "a first segment shorter than the overlap, then a long one", .lens = &.{ 400, 1200 } },
        .{ .name = "segments exactly one overlap long", .lens = &.{ 1102, 1102 } },
    };
    for (patterns, 0..) |pattern, p| {
        const lens = pattern.lens;
        var storage: [8][3200]f32 = undefined;
        var segs: [8][]const f32 = undefined;
        for (lens, 0..) |len, k| {
            for (0..len) |i| storage[k][i] = @as(f32, @floatFromInt(k + 1 + 10 * p)) + @as(f32, @floatFromInt(i)) / 4000.0;
            segs[k] = storage[k][0..len];
        }
        const want = try referenceJoin(a, segs[0..lens.len], 1102);
        defer a.free(want);
        var cf = try Crossfade.init(a, 1102);
        defer cf.deinit(a);
        var col: Collector = .{};
        defer col.out.deinit(a);
        for (segs[0..lens.len]) |seg| try cf.push(a, seg, Collector.emit, &col);
        cf.flush(Collector.emit, &col);
        testing.expectEqualSlices(f32, want, col.out.items) catch |err| {
            std.debug.print("crossfade pattern: {s}\n", .{pattern.name});
            return err;
        };
    }
    var passthrough = try Crossfade.init(a, 0);
    defer passthrough.deinit(a);
    var col: Collector = .{};
    defer col.out.deinit(a);
    try passthrough.push(a, &.{ 1, 2, 3 }, Collector.emit, &col);
    try passthrough.push(a, &.{}, Collector.emit, &col);
    passthrough.flush(Collector.emit, &col);
    try testing.expectEqualSlices(f32, &.{ 1, 2, 3 }, col.out.items);
}

fn cancelled(st: *const StreamSpec) bool {
    const c = st.cancel orelse return false;
    return c(st.cancel_user);
}

fn failRef(comptime what: []const u8, comptime field: []const u8, err: anyerror) anyerror {
    if (err == error.Cancelled) return err;
    if (ref_audio_mod.refusal(field, err) != null) return err;
    return fail(what, .{}, err);
}

fn probeCancelled(ctx: ?*anyopaque) bool {
    const st: *const StreamSpec = @ptrCast(@alignCast(ctx orelse return false));
    return cancelled(st);
}

const fail = common.fail;

const testing = std.testing;

test "engine: the request surface's defaults are the published sampler" {
    const req = Request{ .text = "hi", .reference = .{ .npz = "" } };
    try testing.expect(req.emotion == .none);
    try testing.expectEqual(@as(f32, 0.8), req.temperature);
    try testing.expectEqual(@as(u32, 30), req.top_k);
    try testing.expectEqual(@as(f32, 0.8), req.top_p);
    try testing.expectEqual(@as(f32, 10.0), req.repetition_penalty);
    try testing.expectEqual(@as(u32, 16), req.diffusion_steps);
    try testing.expectEqual(@as(f32, 0.7), req.cfg_rate);
    try testing.expectEqual(@as(u32, 1500), req.max_mel_tokens);
    try testing.expectEqual(@as(u32, 120), req.max_text_tokens_per_segment);
    try testing.expectEqual(@as(u32, 0), req.interval_silence);
    try testing.expectEqual(@as(f32, 0.6), req.emo_alpha);
    try testing.expectEqual(Lang.auto, req.language);
    try testing.expect(req.text_normalization);
}

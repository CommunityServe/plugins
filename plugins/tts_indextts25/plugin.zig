const std = @import("std");
const abi = @import("mlx_serve").abi.media;
const job = @import("vendored/job.zig");
const log = @import("mlx_serve").log;
const mlx = @import("mlx_serve").mlx;
const wav = @import("mlx_serve").wav;
const engine = @import("engine.zig");
const emo_vec_mod = @import("emo_vec.zig");
const keys = @import("request_keys.zig");
const qwen_emo = @import("qwen_emo.zig");
const frontend_mod = @import("frontend.zig");
const npz_mod = @import("npz.zig");
const ref_audio_mod = @import("ref_audio.zig");
const fixture = @import("fixture.zig");
pub const config = @import("config.zig");

/// Shown at install and in Settings.
pub const version = "0.1.0";

// The tests `mlx-free-test` runs are in the files below, which build.zig names. A file's tests are collected
// only when the plugin root references the file's namespace.
comptime {
    _ = engine;
    _ = emo_vec_mod;
    _ = keys;
    _ = npz_mod;
    _ = ref_audio_mod;
    _ = fixture;
    _ = frontend_mod;
    _ = @import("gpt.zig");
    _ = @import("codec_dec.zig");
    _ = @import("s2mel.zig");
    _ = @import("bigvgan.zig");
    _ = @import("common.zig");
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

/// The tiny pack the conformance suite runs. fixture.zig generates it MLX-free.
pub const conformanceFixture = fixture.conformanceFixture;

const gpa = std.heap.c_allocator;
const Verdict = abi.Verdict;

fn bad(comptime why: []const u8) Verdict {
    return Verdict.refuse(.unsupported, why);
}

const Engine = struct {
    eng: *engine.Engine,
    out: []const u8 = &.{},

    fn setOut(self: *Engine, bytes: []const u8) void {
        gpa.free(self.out);
        self.out = bytes;
    }
};

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.mlx_stream{ .ctx = ctx.stream.ctx };
    const eng = engine.Engine.load(io, gpa, s, ctx.model_dir.slice()) catch |err| {
        log.err("[indextts] engine load failed: {s}\n", .{@errorName(err)});
        out.* = job.failure(err, "indextts25 load");
        return null;
    };
    const e = gpa.create(Engine) catch {
        eng.deinit();
        out.* = job.failure(error.OutOfMemory, "indextts25 load");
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

/// The host's callbacks into a running job. `emit` reports a step's progress. `boundary` runs between steps, where
/// the host gives chat its turn and then answers whether the client left. Adapted from mlx-serve's
/// `src/sdk/media/job.zig` and `progress.zig` (Apache-2.0), which the release kit does not export.
const Progress = struct {
    ctx: *anyopaque,
    cb: *const fn (ctx: *anyopaque, stage: []const u8, step: u32, total: u32) void,
    cancelled_cb: ?*const fn (ctx: *anyopaque) bool = null,

    fn emit(self: Progress, stage: []const u8, done: u32, total: u32) void {
        self.cb(self.ctx, stage, done, total);
    }

    /// The step's one yield: the host serves chat for its share, then tells us whether the client left.
    fn boundary(self: Progress) bool {
        const f = self.cancelled_cb orelse return false;
        return f(self.ctx);
    }
};

/// The table's `Progress` as the sink the engine polls. The engine never asks for previews.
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
    total: u32 = 1,
    failed: bool = false,

    fn emit(self: *Sink, pcm: []const f32) void {
        self.buf.appendSlice(gpa, pcm) catch {
            self.failed = true;
        };
    }

    fn progress(self: *Sink, done: u32, total: u32) void {
        self.total = total;
        self.p.emit("indextts", done, total);
    }

    fn atBoundary(self: *Sink) bool {
        return self.p.boundary();
    }
};

fn sinkEmit(user: *anyopaque, pcm: []const f32) void {
    const sink: *Sink = @ptrCast(@alignCast(user));
    sink.emit(pcm);
}

fn sinkProgress(user: *anyopaque, done: u32, total: u32) void {
    const sink: *Sink = @ptrCast(@alignCast(user));
    sink.progress(done, total);
}

fn sinkCancel(user: ?*anyopaque) bool {
    const sink: *Sink = @ptrCast(@alignCast(user orelse return false));
    return sink.atBoundary();
}

fn step(e: *anyopaque, req: *const abi.Request, progress: *const abi.Progress) callconv(.c) Verdict {
    const eng: *Engine = @ptrCast(@alignCast(e));
    var body = job.Body.parse(gpa, req.body.slice()) orelse return bad("invalid JSON body");
    defer body.deinit();

    var er: engine.Request = undefined;
    if (readRequest(&body, req, &er)) |refusal| return refusal;

    // The reference is required. It is a speaker cache (.npz) or a WAV, both base64, and `readRequest` saw that
    // it is a string. A WAV's cache is computed below, once every cheap check has passed.
    const ref_bytes = job.base64Decode(gpa, body.str("ref_audio").?) catch
        return bad("'ref_audio' is not valid base64");
    defer gpa.free(ref_bytes);
    const ref_form = ref_audio_mod.form(ref_bytes) orelse
        return bad("'ref_audio' is not an IndexTTS-2.5 speaker cache (.npz) or a WAV");

    const emo_ref_b64 = body.str("emotion_ref_audio");
    var emo_ref_bytes: []u8 = &.{};
    defer if (emo_ref_bytes.len > 0) gpa.free(emo_ref_bytes);
    var emo_form: ?ref_audio_mod.Form = null;
    if (emo_ref_b64) |b64| {
        emo_ref_bytes = job.base64Decode(gpa, b64) catch
            return bad("'emotion_ref_audio' is not valid base64");
        emo_form = ref_audio_mod.form(emo_ref_bytes) orelse
            return bad("'emotion_ref_audio' must be an IndexTTS-2.5 speaker cache (.npz) or a WAV");
    }

    var sink = Sink{ .p = progressOf(progress) };
    defer sink.buf.deinit(gpa);

    const st = engine.StreamSpec{
        .emit = &sinkEmit,
        .emit_user = &sink,
        .progress = &sinkProgress,
        .progress_user = &sink,
        .cancel = &sinkCancel,
        .cancel_user = &sink,
    };

    var ref_cache: ?npz_mod.SpeakerCache = null;
    defer if (ref_cache) |*c| c.deinit(gpa);
    if (ref_form == .wav)
        ref_cache = eng.eng.cacheFromWav(gpa, ref_bytes, &st, .full, "ref_audio") catch |err| return refFailed(err, "ref_audio");
    var emo_cache: ?npz_mod.SpeakerCache = null;
    defer if (emo_cache) |*c| c.deinit(gpa);
    if (emo_form == .wav)
        emo_cache = eng.eng.cacheFromWav(gpa, emo_ref_bytes, &st, .speaker, "emotion_ref_audio") catch |err| return refFailed(err, "emotion_ref_audio");

    er.reference = if (ref_cache) |*c| .{ .cache = c } else .{ .npz = ref_bytes };
    if (emo_ref_b64 != null)
        er.emotion = .{ .reference = if (emo_cache) |*c| .{ .cache = c } else .{ .npz = emo_ref_bytes } };

    _ = eng.eng.synthesizeStream(gpa, er, st) catch |err| return synthesisFailed(err, req);

    if (sink.failed) return job.failure(error.OutOfMemory, "indextts25 output buffer");
    if (sink.buf.items.len == 0) return job.failure(error.NoFramesEmitted, "indextts25 synthesis");

    const bytes = wav.encodePcm16Mono(gpa, sink.buf.items, eng.eng.sampleRate()) catch
        return job.failure(error.OutOfMemory, "indextts25 wav");
    eng.setOut(bytes);
    sink.p.emit("indextts", sink.total, sink.total);
    return .ok;
}

/// The body's float fields. Present, each must be a JSON number. The kit's `Body.float` answers null for a
/// string, a boolean, null, an array or an object, so `"0.5"` would otherwise read as the field's default.
const float_keys = [_][]const u8{ "speed", "emo_alpha", "temperature", "top_p", "repetition_penalty", "cfg_rate", "duration_factor" };

/// The body's string fields. Present, each must be a JSON string. The kit's `Body.str` answers null for another
/// type, which would read as the field's default.
const string_keys = [_][]const u8{ "input", "text", "ref_audio", "emotion_ref_audio", "language", "response_format", "emo_text" };

fn readRequest(body: *const job.Body, req: *const abi.Request, out: *engine.Request) ?Verdict {
    var it = body.parsed.value.object.iterator();
    while (it.next()) |kv| {
        const k = kv.key_ptr.*;
        if (keys.knownKey(k)) continue;
        if (keys.keyPointer(k)) |pointer| return req.refuseFmt(
            .unsupported,
            "indextts25 does not know this field",
            "'{s}' is not supported by indextts25 ({s})",
            .{ k, pointer },
        );
        return req.refuseFmt(
            .unsupported,
            "indextts25 does not know this field",
            "'{s}' is not supported by indextts25",
            .{k},
        );
    }

    inline for (float_keys) |k| {
        if (body.get(k)) |v| {
            switch (v) {
                .integer, .float => {},
                // A number past the 64-bit range, such as 1e999. It is a number, but not one this plugin can read.
                .number_string => return bad("'" ++ k ++ "' is out of range: beyond a 64-bit number"),
                else => return bad("'" ++ k ++ "' must be a number"),
            }
        }
    }

    inline for (string_keys) |k| {
        if (body.get(k)) |v| {
            if (v != .string) return bad("'" ++ k ++ "' must be a string");
        }
    }

    inline for ([_][]const u8{ "auto_emotion", "use_emo_text" }) |k| {
        if (body.get(k)) |v| {
            if (v != .bool) return bad("'" ++ k ++ "' must be true or false");
        }
    }

    const text = body.str("input") orelse body.str("text") orelse
        return bad("this route needs text in 'input'");
    if (text.len == 0) return bad("'input' is empty");
    if (frontend_mod.isBlank(text)) return bad("'input' is whitespace only");

    if (body.str("ref_audio") == null)
        return bad("'ref_audio' is required: an IndexTTS-2.5 speaker cache (.npz) or a WAV, as base64");

    const qwen_key = keys.qwenTrigger(body.parsed.value.object);
    var qwen_emo_text: ?[]const u8 = null;
    if (body.get("emo_text")) |v| {
        if (frontend_mod.isBlank(v.string)) return bad("'emo_text' is empty or whitespace only");
        qwen_emo_text = v.string;
    }
    if (body.flag("use_emo_text") and qwen_emo_text == null)
        return bad("'use_emo_text' needs a non-empty 'emo_text'");
    if (qwen_key != null and qwen_emo_text == null) qwen_emo_text = text;

    const emotion = body.get("emotion");
    const manual_emotion = emotion != null and
        !(emotion.? == .string and std.ascii.eqlIgnoreCase(emotion.?.string, "auto-qwen"));
    if (body.str("emotion_ref_audio") != null and (manual_emotion or qwen_key != null)) {
        const first = if (manual_emotion) "emotion" else qwen_key.?;
        return req.refuseFmt(
            .unsupported,
            "emotion sources are exclusive",
            "'{s}' and 'emotion_ref_audio' are exclusive emotion sources",
            .{first},
        );
    }
    if (manual_emotion and qwen_key != null) return req.refuseFmt(
        .unsupported,
        "emotion sources are exclusive",
        "'{s}' and 'emotion' are exclusive emotion sources",
        .{qwen_key.?},
    );

    var source: engine.EmotionSource = .none;
    if (qwen_key != null) source = .{ .qwen_text = qwen_emo_text.? };

    const speed = body.float("speed") orelse 1.0;
    if (speed != 1.0) return bad("'speed' must be 1.0 in v1 (time-stretch is not supported)");
    if (body.str("response_format")) |rf| if (!std.mem.eql(u8, rf, "wav"))
        return bad("this plugin answers WAV: 'response_format' must be \"wav\"");

    const lang_str = body.str("language") orelse "auto";
    const lang: engine.Lang = blk: {
        if (std.mem.eql(u8, lang_str, "zh")) break :blk .zh;
        if (std.mem.eql(u8, lang_str, "en")) break :blk .en;
        if (std.mem.eql(u8, lang_str, "auto")) break :blk .auto;
        return req.refuseFmt(
            .unsupported,
            "'language' is not supported in v1",
            "'language' must be \"zh\", \"en\" or \"auto\" in v1, not '{s}'",
            .{lang_str},
        );
    };

    if (body.get("emotion")) |ev| switch (ev) {
        .string => |s| {
            if (!std.ascii.eqlIgnoreCase(s, "auto-qwen")) {
                var name = s;
                var weight: f32 = 1.0;
                if (s.len >= 3 and s[0] == '{' and s[s.len - 1] == '}') {
                    const inner = s[1 .. s.len - 1];
                    const colon = std.mem.lastIndexOfScalar(u8, inner, ':') orelse
                        return badEmotion(req, s);
                    name = inner[0..colon];
                    weight = std.fmt.parseFloat(f32, inner[colon + 1 ..]) catch
                        return badEmotion(req, s);
                }
                var w = std.mem.zeroes(emo_vec_mod.EmoWeights);
                var found = false;
                for (emo_vec_mod.category_names, 0..) |n, i| {
                    if (std.ascii.eqlIgnoreCase(name, n)) {
                        w[i] = weight;
                        found = true;
                    }
                }
                if (!found) return badEmotion(req, s);
                source = .{ .weights = w };
            }
        },
        .array => |arr| {
            if (arr.items.len != emo_vec_mod.category_names.len) return badEmotion(req, "");
            var w: emo_vec_mod.EmoWeights = undefined;
            for (arr.items, 0..) |v, i| {
                const f: f64 = switch (v) {
                    .integer => |x| @floatFromInt(x),
                    .float => |x| x,
                    else => return badEmotion(req, ""),
                };
                w[i] = @floatCast(f);
            }
            source = .{ .weights = w };
        },
        else => return bad("'emotion' must be a name, \"{name:weight}\" or an 8-number vector"),
    };

    const seed = body.whole("seed") catch
        return bad("'seed' must be a whole number");
    const top_k = body.whole("top_k") catch
        return bad("'top_k' must be a whole number");
    const diffusion_steps = body.whole("diffusion_steps") catch
        return bad("'diffusion_steps' must be a whole number");
    const max_mel_tokens = body.whole("max_mel_tokens") catch
        return bad("'max_mel_tokens' must be a whole number");
    const max_text_tokens = body.whole("max_text_tokens_per_segment") catch
        return bad("'max_text_tokens_per_segment' must be a whole number");
    const interval_silence = body.whole("interval_silence") catch
        return bad("'interval_silence' must be a whole number");
    // Upstream's floors (`generate_v25.py` `IndexTTSv25.stream`). A zero limit is an empty run, not a short one.
    if (max_mel_tokens) |m| if (m == 0) return bad("'max_mel_tokens' must be at least 1");
    if (max_text_tokens) |t| if (t == 0) return bad("'max_text_tokens_per_segment' must be at least 1");
    if (diffusion_steps) |d| {
        if (d == 0) return bad("'diffusion_steps' must be at least 1");
        if (d > config.diffusion_steps_max) return req.refuseFmt(
            .unsupported,
            "'diffusion_steps' is out of range",
            "'diffusion_steps' must be at most {d}",
            .{config.diffusion_steps_max},
        );
    }
    if (interval_silence) |i| {
        if (i > config.interval_silence_max_ms) return req.refuseFmt(
            .unsupported,
            "'interval_silence' is out of range",
            "'interval_silence' must be at most {d}",
            .{config.interval_silence_max_ms},
        );
    }
    // A `duration_factor` of 0 or less gives no length. Upstream refuses it too (`generate_v25.py`
    // `IndexTTSv25.stream`).
    const duration_factor = body.float("duration_factor") orelse 1.0;
    if (!(duration_factor > 0.0 and duration_factor <= config.duration_factor_max))
        return req.refuseFmt(
            .unsupported,
            "'duration_factor' is out of range",
            "'duration_factor' must be greater than 0 and at most {d}",
            .{config.duration_factor_max},
        );
    if (body.get("text_normalization")) |v| {
        if (v != .bool) return bad("'text_normalization' must be true or false");
    }
    if (body.get("use_random")) |v| {
        if (v != .bool) return bad("'use_random' must be true or false");
    }

    out.* = engine.Request{
        .text = text,
        .reference = .{ .npz = "" }, // `step` replaces this with the decoded reference.
        .language = lang,
        .emotion = source,
        .emo_alpha = @floatCast(body.float("emo_alpha") orelse 0.6),
        .use_random = body.flag("use_random"),
        .temperature = @floatCast(body.float("temperature") orelse 0.8),
        .top_p = @floatCast(body.float("top_p") orelse 0.8),
        .top_k = if (top_k) |k| @intCast(@min(k, std.math.maxInt(u32))) else 30,
        .repetition_penalty = @floatCast(body.float("repetition_penalty") orelse 10.0),
        .diffusion_steps = if (diffusion_steps) |d| @intCast(d) else 16,
        .cfg_rate = @floatCast(body.float("cfg_rate") orelse 0.7),
        .duration_factor = duration_factor,
        .max_mel_tokens = if (max_mel_tokens) |m| @intCast(@min(m, std.math.maxInt(u32))) else 1500,
        .max_text_tokens_per_segment = if (max_text_tokens) |t| @intCast(@min(t, std.math.maxInt(u32))) else 120,
        .interval_silence = if (interval_silence) |i| @intCast(i) else 0,
        .text_normalization = if (body.get("text_normalization")) |v| v == .bool and v.bool else true,
        .seed = seed,
    };
    return null;
}

fn synthesisFailed(err: anyerror, req: *const abi.Request) Verdict {
    return switch (err) {
        error.Cancelled => job.client_left,
        error.EmptyText => bad("'input' has nothing speakable"),
        error.BadSpeakerCache => bad("'ref_audio' is not a decodable IndexTTS-2.5 speaker cache"),
        error.SpeakerCacheRevision => req.refuseFmt(
            .unsupported,
            "'ref_audio' was built for another pack revision",
            "'ref_audio' was built for another revision of this pack; rebuild the cache from the loaded model",
            .{},
        ),
        error.BadEmotionCache => bad("'emotion_ref_audio' is not a decodable IndexTTS-2.5 speaker cache"),
        error.NoQwenEmotionModel => bad(qwen_emo.no_model_message),
        error.EmoPromptTooLong => req.refuseFmt(
            .unsupported,
            "'emo_text' or 'input' is too long for the Qwen emotion model",
            qwen_emo.prompt_too_long_fmt,
            .{ qwen_emo.max_prompt_tokens, qwen_emo.max_prompt_tokens },
        ),
        error.EmotionCacheRevision => req.refuseFmt(
            .unsupported,
            "'emotion_ref_audio' was built for another pack revision",
            "'emotion_ref_audio' was built for another revision of this pack; rebuild the cache from the loaded model",
            .{},
        ),
        error.UnsupportedLanguage => bad("'language' \"auto\" needs Chinese or English in 'input'; set 'language' to \"zh\" or \"en\""),
        error.MelTooLong => req.refuseFmt(
            .unsupported,
            "'duration_factor' draws more mel than one segment may",
            "'duration_factor' would draw more than {d} frames of mel for one segment; lower 'duration_factor', or split the text with a smaller 'max_text_tokens_per_segment'",
            .{config.max_generated_frames},
        ),
        else => {
            log.err("[indextts] synthesis failed: {s}\n", .{@errorName(err)});
            return job.failure(err, "indextts25 synthesis");
        },
    };
}

fn badEmotion(req: *const abi.Request, got: []const u8) Verdict {
    return req.refuseFmt(
        .unsupported,
        "'emotion' is not a name this pack knows",
        "'emotion' must be a name (happy, angry, sad, afraid, disgusted, melancholic, surprised, calm), \"{{name:weight}}\" or an 8-number vector, not '{s}'",
        .{got},
    );
}

fn encode(e: *anyopaque, out: *abi.Str) callconv(.c) Verdict {
    const eng: *Engine = @ptrCast(@alignCast(e));
    if (eng.out.len == 0) return Verdict.refuse(.failed, "no result: run a job first");
    out.* = abi.Str.of(eng.out);
    return .ok;
}

fn refFailed(err: anyerror, comptime field: []const u8) Verdict {
    if (err == error.Cancelled) return job.client_left;
    if (ref_audio_mod.refusal(field, err)) |why| {
        log.err("[indextts] {s}\n", .{why});
        return Verdict.named(.unsupported, why);
    }
    return job.failure(err, "indextts25 " ++ field);
}

const testing = std.testing;

const Answer = struct {
    buf: [512]u8 = @splat(0),
    len: usize = 0,

    fn text(self: *const Answer, v: Verdict) []const u8 {
        return if (self.len > 0) self.buf[0..self.len] else v.why.slice();
    }
};

fn read(input: []const u8, members: []const u8, a: *Answer, out: *engine.Request) ?Verdict {
    var json_buf: [512]u8 = undefined;
    const json = std.fmt.bufPrint(&json_buf, "{{\"input\":{s},\"ref_audio\":\"UEsDBA==\"{s}{s}}}", .{
        input,
        if (members.len > 0) "," else "",
        members,
    }) catch unreachable;
    var body = job.Body.parse(testing.allocator, json) orelse @panic("the test's JSON does not parse");
    defer body.deinit();
    const req: abi.Request = .{ .body = .{}, .message = .{ .ptr = &a.buf, .cap = a.buf.len, .len = &a.len } };
    return readRequest(&body, &req, out);
}

test "engine: readRequest: a float field that is not a JSON number is refused by name, never defaulted" {
    var a: Answer = .{};
    var out: engine.Request = undefined;
    for (float_keys) |k| {
        for ([_][]const u8{ "\"2.0\"", "true", "null", "[1]", "{\"v\":1}" }) |v| {
            a.len = 0;
            var members: [96]u8 = undefined;
            var want: [64]u8 = undefined;
            const refusal = read("\"hi\"", try std.fmt.bufPrint(&members, "\"{s}\":{s}", .{ k, v }), &a, &out) orelse
                return error.NotRefused;
            try testing.expect(refusal.code == .unsupported);
            try testing.expectEqualStrings(try std.fmt.bufPrint(&want, "'{s}' must be a number", .{k}), a.text(refusal));
        }
    }
    a.len = 0;
    const huge = read("\"hi\"", "\"temperature\":1e999", &a, &out) orelse return error.NotRefused;
    try testing.expectEqualStrings("'temperature' is out of range: beyond a 64-bit number", a.text(huge));
}

test "engine: readRequest: a string field that is not a JSON string is refused by name, never defaulted" {
    var a: Answer = .{};
    var out: engine.Request = undefined;
    const cases = [_]struct { json: []const u8, want: []const u8 }{
        .{ .json = "{\"input\":\"hi\",\"ref_audio\":\"UEsDBA==\",\"language\":5}", .want = "'language' must be a string" },
        .{ .json = "{\"input\":\"hi\",\"ref_audio\":\"UEsDBA==\",\"emotion_ref_audio\":[1]}", .want = "'emotion_ref_audio' must be a string" },
        .{ .json = "{\"input\":\"hi\",\"ref_audio\":\"UEsDBA==\",\"response_format\":true}", .want = "'response_format' must be a string" },
        .{ .json = "{\"input\":\"hi\",\"ref_audio\":\"UEsDBA==\",\"text\":7}", .want = "'text' must be a string" },
        .{ .json = "{\"input\":7,\"ref_audio\":\"UEsDBA==\"}", .want = "'input' must be a string" },
        .{ .json = "{\"input\":\"hi\",\"ref_audio\":7}", .want = "'ref_audio' must be a string" },
    };
    for (cases) |c| {
        a.len = 0;
        var body = job.Body.parse(testing.allocator, c.json) orelse @panic("the test's JSON does not parse");
        defer body.deinit();
        const req: abi.Request = .{ .body = .{}, .message = .{ .ptr = &a.buf, .cap = a.buf.len, .len = &a.len } };
        const refusal = readRequest(&body, &req, &out) orelse return error.NotRefused;
        try testing.expectEqualStrings(c.want, a.text(refusal));
    }
}

test "engine: readRequest: the limits upstream floors and duration_factor's ceiling are refused by name" {
    var a: Answer = .{};
    var out: engine.Request = undefined;
    for ([_][]const u8{ "0", "-1", "8.5" }) |df| {
        a.len = 0;
        var members: [96]u8 = undefined;
        const refusal = read("\"hi\"", try std.fmt.bufPrint(&members, "\"duration_factor\":{s}", .{df}), &a, &out) orelse
            return error.NotRefused;
        try testing.expect(refusal.code == .unsupported);
        try testing.expectEqualStrings("'duration_factor' must be greater than 0 and at most 8", a.text(refusal));
    }
    for ([_][]const u8{ "max_mel_tokens", "diffusion_steps", "max_text_tokens_per_segment" }) |k| {
        a.len = 0;
        var members: [96]u8 = undefined;
        var want: [64]u8 = undefined;
        const refusal = read("\"hi\"", try std.fmt.bufPrint(&members, "\"{s}\":0", .{k}), &a, &out) orelse
            return error.NotRefused;
        try testing.expect(refusal.code == .unsupported);
        try testing.expectEqualStrings(try std.fmt.bufPrint(&want, "'{s}' must be at least 1", .{k}), a.text(refusal));
    }
    const edges = "\"duration_factor\":8,\"max_mel_tokens\":1,\"diffusion_steps\":1,\"max_text_tokens_per_segment\":1";
    try testing.expect(read("\"hi\"", edges, &a, &out) == null);
    try testing.expectEqual(@as(f64, 8), out.duration_factor);

    a.len = 0;
    const steps = read("\"hi\"", "\"diffusion_steps\":1001", &a, &out) orelse return error.NotRefused;
    try testing.expectEqualStrings("'diffusion_steps' must be at most 1000", a.text(steps));
    a.len = 0;
    const silence = read("\"hi\"", "\"interval_silence\":10001", &a, &out) orelse return error.NotRefused;
    try testing.expectEqualStrings("'interval_silence' must be at most 10000", a.text(silence));
    try testing.expect(read("\"hi\"", "\"diffusion_steps\":1000,\"interval_silence\":10000", &a, &out) == null);
}

test "engine: readRequest: a field left out takes upstream's API default" {
    var a: Answer = .{};
    var out: engine.Request = undefined;
    try testing.expect(read("\"hi\"", "", &a, &out) == null);
    try testing.expectEqual(@as(u32, 0), out.interval_silence);
    try testing.expectEqual(@as(f64, 1.0), out.duration_factor);
    try testing.expect(out.emotion == .none);
    try testing.expect(read("\"hi\"", "\"interval_silence\":200,\"duration_factor\":1.5", &a, &out) == null);
    try testing.expectEqual(@as(u32, 200), out.interval_silence);
    try testing.expectEqual(@as(f64, 1.5), out.duration_factor);
}

test "engine: readRequest: whitespace-only 'input' is refused like an empty one, under any language" {
    var a: Answer = .{};
    var out: engine.Request = undefined;
    for ([_][]const u8{ "\" \"", "\"\\t\\n\"", "\"\\u3000\"", "\" \\u00a0\\u2028\"", "\"\\u001c\"" }) |ws| {
        a.len = 0;
        const refusal = read(ws, "\"language\":\"zh\"", &a, &out) orelse return error.NotRefused;
        try testing.expect(refusal.code == .unsupported);
        try testing.expectEqualStrings("'input' is whitespace only", a.text(refusal));
    }
    a.len = 0;
    const empty = read("\"\"", "\"language\":\"en\"", &a, &out) orelse return error.NotRefused;
    try testing.expectEqualStrings("'input' is empty", a.text(empty));
    try testing.expect(read("\" \\u3000hi \"", "\"language\":\"zh\"", &a, &out) == null);
}

test "engine: readRequest: each Qwen trigger selects the text to classify" {
    const cases = [_]struct { members: []const u8, want: []const u8 }{
        .{ .members = "\"auto_emotion\":true", .want = "speak this" },
        .{ .members = "\"use_emo_text\":true,\"emo_text\":\"classify this\"", .want = "classify this" },
        .{ .members = "\"emo_text\":\"classify this\"", .want = "classify this" },
        .{ .members = "\"emotion\":\"auto-qwen\"", .want = "speak this" },
        .{ .members = "\"emotion\":\"AUTO-QWEN\"", .want = "speak this" },
        .{ .members = "\"auto_emotion\":true,\"emo_text\":\"classify this\"", .want = "classify this" },
    };
    for (cases) |c| {
        var a: Answer = .{};
        var out: engine.Request = undefined;
        var json_buf: [512]u8 = undefined;
        const json = try std.fmt.bufPrint(&json_buf, "{{\"input\":\"speak this\",\"ref_audio\":\"UEsDBA==\",{s}}}", .{c.members});
        var body = job.Body.parse(testing.allocator, json) orelse @panic("the test's JSON does not parse");
        defer body.deinit();
        const req: abi.Request = .{ .body = .{}, .message = .{ .ptr = &a.buf, .cap = a.buf.len, .len = &a.len } };
        try testing.expect(readRequest(&body, &req, &out) == null);
        switch (out.emotion) {
            .qwen_text => |text| try testing.expectEqualStrings(c.want, text),
            else => return error.TestUnexpectedResult,
        }
    }
    var a: Answer = .{};
    var out: engine.Request = undefined;
    const quiet = [_]struct { members: []const u8, want: std.meta.Tag(engine.EmotionSource) }{
        .{ .members = "", .want = .none },
        .{ .members = "\"auto_emotion\":false,\"use_emo_text\":false", .want = .none },
        .{ .members = "\"emotion\":\"happy\"", .want = .weights },
    };
    for (quiet) |c| {
        try testing.expect(read("\"speak this\"", c.members, &a, &out) == null);
        try testing.expectEqual(c.want, std.meta.activeTag(out.emotion));
    }
}

test "engine: readRequest: invalid Qwen fields are refused by name" {
    var a: Answer = .{};
    var out: engine.Request = undefined;
    const cases = [_]struct { members: []const u8, want: []const u8 }{
        .{ .members = "\"emo_text\":\"\"", .want = "'emo_text' is empty or whitespace only" },
        .{ .members = "\"emo_text\":\" \\u3000\"", .want = "'emo_text' is empty or whitespace only" },
        .{ .members = "\"use_emo_text\":true", .want = "'use_emo_text' needs a non-empty 'emo_text'" },
        .{ .members = "\"auto_emotion\":\"true\"", .want = "'auto_emotion' must be true or false" },
        .{ .members = "\"auto_emotion\":1", .want = "'auto_emotion' must be true or false" },
        .{ .members = "\"use_emo_text\":\"false\"", .want = "'use_emo_text' must be true or false" },
        .{ .members = "\"use_emo_text\":null", .want = "'use_emo_text' must be true or false" },
        .{ .members = "\"emo_text\":true", .want = "'emo_text' must be a string" },
        .{ .members = "\"emo_text\":7", .want = "'emo_text' must be a string" },
    };
    for (cases) |c| {
        a.len = 0;
        const refusal = read("\"hi\"", c.members, &a, &out) orelse return error.NotRefused;
        try testing.expect(refusal.code == .unsupported);
        try testing.expectEqualStrings(c.want, a.text(refusal));
    }
}

test "engine: readRequest: emotion reference, manual emotion and Qwen are exclusive" {
    var a: Answer = .{};
    var out: engine.Request = undefined;
    const cases = [_]struct { members: []const u8, first: []const u8, second: []const u8 }{
        .{ .members = "\"emotion_ref_audio\":\"UEsDBA==\",\"emotion\":\"happy\"", .first = "emotion", .second = "emotion_ref_audio" },
        .{ .members = "\"emotion_ref_audio\":\"UEsDBA==\",\"auto_emotion\":true", .first = "auto_emotion", .second = "emotion_ref_audio" },
        .{ .members = "\"auto_emotion\":true,\"emotion\":\"happy\"", .first = "auto_emotion", .second = "emotion" },
        .{ .members = "\"emo_text\":\"other\",\"emotion\":\"happy\"", .first = "emo_text", .second = "emotion" },
    };
    for (cases) |c| {
        a.len = 0;
        const refusal = read("\"hi\"", c.members, &a, &out) orelse return error.NotRefused;
        var want: [160]u8 = undefined;
        try testing.expectEqualStrings(
            try std.fmt.bufPrint(&want, "'{s}' and '{s}' are exclusive emotion sources", .{ c.first, c.second }),
            a.text(refusal),
        );
    }
}

test "engine: Qwen synthesis refusals name their field and limit" {
    var a: Answer = .{};
    const req: abi.Request = .{ .body = .{}, .message = .{ .ptr = &a.buf, .cap = a.buf.len, .len = &a.len } };
    const missing = synthesisFailed(error.NoQwenEmotionModel, &req);
    try testing.expect(missing.code == .unsupported);
    try testing.expect(std.mem.indexOf(u8, a.text(missing), "qwen_emotion") != null);
    a.len = 0;
    const long = synthesisFailed(error.EmoPromptTooLong, &req);
    try testing.expect(long.code == .unsupported);
    try testing.expect(std.mem.indexOf(u8, a.text(long), "'emo_text'") != null);
    try testing.expect(std.mem.indexOf(u8, a.text(long), "1024") != null);
}

test "engine: a synthesis error the client can fix names its field" {
    var a: Answer = .{};
    const req: abi.Request = .{ .body = .{}, .message = .{ .ptr = &a.buf, .cap = a.buf.len, .len = &a.len } };
    const lang = synthesisFailed(error.UnsupportedLanguage, &req);
    try testing.expect(lang.code == .unsupported);
    try testing.expectEqualStrings(
        "'language' \"auto\" needs Chinese or English in 'input'; set 'language' to \"zh\" or \"en\"",
        a.text(lang),
    );
    const bad_cache = synthesisFailed(error.BadEmotionCache, &req);
    try testing.expect(bad_cache.code == .unsupported);
    try testing.expectEqualStrings("'emotion_ref_audio' is not a decodable IndexTTS-2.5 speaker cache", a.text(bad_cache));
    a.len = 0;
    const other_revision = synthesisFailed(error.EmotionCacheRevision, &req);
    try testing.expect(other_revision.code == .unsupported);
    try testing.expectEqualStrings(
        "'emotion_ref_audio' was built for another revision of this pack; rebuild the cache from the loaded model",
        a.text(other_revision),
    );
}

test "engine: step: a refused request is answered before the engine is touched" {
    var host: Engine = .{ .eng = undefined };
    var a: Answer = .{};
    const quiet = struct {
        fn report(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
        fn boundary(_: ?*anyopaque) callconv(.c) bool {
            return false;
        }
    };
    const req: abi.Request = .{
        .body = .of("{\"input\":\"hi\",\"ref_audio\":\"UEsDBA==\",\"temperature\":\"0.5\"}"),
        .message = .{ .ptr = &a.buf, .cap = a.buf.len, .len = &a.len },
    };
    const progress: abi.Progress = .{ .ctx = null, .report = quiet.report, .boundary = quiet.boundary };
    const refusal = step(@ptrCast(&host), &req, &progress);
    try testing.expect(refusal.code == .unsupported);
    try testing.expectEqualStrings("'temperature' must be a number", a.text(refusal));
}

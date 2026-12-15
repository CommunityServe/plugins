//! EMA Lightning on the media table: Turkish `/v1/audio/speech` in the model's one voice, no cloning. A job is the
//! body's text through the frontend and the chunker, each piece spoken in one pass; the result is a 48 kHz mono WAV.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.media;
const sdk = kit.sdk;
const job = @import("body.zig");
const wav = kit.wav;
const ema = @import("ema.zig");
pub const config = @import("config.zig");

pub const plugin = config.plugin;

/// Shown at install and in Settings.
pub const version = "0.1.2";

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

/// OpenAI's `input` limit for `/v1/audio/speech`.
pub const max_input = 4096;

const Engine = struct {
    m: *ema.Model,
    wav: []u8 = &.{},
};

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const io = std.Io.Threaded.global_single_threaded.io();
    const m = ema.Model.load(io, gpa, ctx.model_dir.slice(), .{ .ctx = ctx.stream.ctx }) catch {
        out.* = Verdict.refuse(.failed, "ema: the pack does not load");
        return null;
    };
    const e = gpa.create(Engine) catch {
        m.deinit();
        out.* = Verdict.refuse(.failed, "ema: out of memory");
        return null;
    };
    e.* = .{ .m = m };
    return e;
}

fn unload(ep: *anyopaque) callconv(.c) void {
    const e: *Engine = @ptrCast(@alignCast(ep));
    e.m.deinit();
    gpa.free(e.wav);
    gpa.destroy(e);
}

/// A speech request, validated before any forward. The model has one voice and no cloning controls: a voice other
/// than "default", `ref_audio`, `warm_only` and a `response_format` other than "wav" are refused by name, never ignored.
const Speech = struct {
    text: []const u8,
    speed: f32 = 1.0,
    seed: u64 = 0,

    fn parse(b: *const job.Body) union(enum) { ok: Speech, bad: Verdict } {
        if (b.flag("warm_only")) return .{ .bad = bad("this model does not support voice cloning; nothing to warm") };
        if (b.str("ref_audio")) |r| if (r.len > 0) return .{ .bad = bad("this model does not support voice cloning; it speaks in its one voice") };
        if (b.str("voice")) |v| if (v.len > 0 and !std.mem.eql(u8, v, "default")) return .{ .bad = bad("unknown voice") };
        if (b.get("voice")) |v| if (v != .string and v != .null) return .{ .bad = bad("unknown voice") };
        if (b.get("response_format")) |f| if (f != .string or !std.mem.eql(u8, f.string, "wav"))
            return .{ .bad = bad("this model returns WAV only: omit 'response_format' or send \"wav\"") };
        const text = b.str("input") orelse b.str("text") orelse return .{ .bad = bad("missing 'input'") };
        if (text.len == 0) return .{ .bad = bad("empty 'input'") };
        if ((std.unicode.utf8CountCodepoints(text) catch text.len) > max_input) return .{ .bad = bad("'input' is longer than 4096 characters") };
        var s: Speech = .{ .text = text };
        if (b.get("speed") != null) {
            const speed = b.float("speed") orelse return .{ .bad = bad("'speed' must be a number from 0.25 to 4") };
            if (!(speed >= 0.25 and speed <= 4.0)) return .{ .bad = bad("'speed' must be a number from 0.25 to 4") };
            s.speed = @floatCast(speed);
        }
        s.seed = (b.whole("seed") catch return .{ .bad = bad("'seed' must be a non-negative integer") }) orelse 0;
        return .{ .ok = s };
    }
};

fn bad(comptime why: []const u8) Verdict {
    return Verdict.refuse(.unsupported, why);
}

fn step(ep: *anyopaque, req: *const abi.Request, progress: *const abi.Progress) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    var body = job.Body.parse(gpa, req.body.slice()) orelse return bad("invalid JSON body");
    defer body.deinit();
    const sp = switch (Speech.parse(&body)) {
        .ok => |s| s,
        .bad => |v| {
            if (std.mem.eql(u8, v.why.slice(), "unknown voice")) return req.refuseFmt(.unsupported, "unknown voice", "unknown voice '{s}'; EMA Lightning has one voice: omit 'voice' or send \"default\"", .{body.str("voice") orelse "?"});
            return v;
        },
    };
    const wav_bytes = speak(e.m, sp, progress) catch |err| return switch (err) {
        error.EmaEmptyInput => bad("'input' has no speakable text"),
        error.ClientLeft => job.client_left,
        else => job.failure(err, "synthesis failed"),
    };
    gpa.free(e.wav);
    e.wav = wav_bytes;
    return .ok;
}

/// Every piece in turn, a progress report and a yield before each, then the WAV.
fn speak(m: *ema.Model, sp: Speech, progress: *const abi.Progress) ![]u8 {
    const pieces = try m.plan(gpa, sp.text, sp.speed);
    defer ema.freePieces(gpa, pieces);
    if (pieces.len == 0) return error.EmaEmptyInput;
    var audio: std.ArrayList(f32) = .empty;
    defer audio.deinit(gpa);
    for (pieces, 0..) |pc, i| {
        progress.report(progress.ctx, .{}, @intCast(i), @intCast(pieces.len));
        if (progress.boundary(progress.ctx)) return error.ClientLeft;
        const a = try m.speakPiece(pc.text, sp.speed, ema.pieceSeed(sp.seed, i), .{});
        defer gpa.free(a);
        try audio.appendSlice(gpa, a);
        try audio.appendNTimes(gpa, 0, m.pauseSamples(pc.pause));
    }
    if (job.latched()) |_| return error.MlxFailure;
    return wav.encodePcm16Mono(gpa, audio.items, m.cfg.decoder.sample_rate);
}

fn encode(ep: *anyopaque, out: *abi.Str) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    if (e.wav.len == 0) return Verdict.refuse(.failed, "ema: no finished job to encode");
    out.* = .of(e.wav);
    return .ok;
}

/// A tiny random EMA Lightning in the converter's layout (`ema.tiny_config`): d 16, one ConvNeXt block, one DiT
/// block, a two-stage decoder (rates 2 x 2) with one resblock kernel.
pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    const d = 16;
    const ff = 42;
    const lat = 4;
    const dh = 8; // dur_hidden
    var t = Tensors.init(a, 11);
    try t.rand("text.emb.weight", .{}, &.{ 49, d }, .F32, 0.3);
    try t.rand("text.conv.0.dw.weight", .{}, &.{ d, 1, 7 }, .F32, 0.2);
    try t.rand("text.conv.0.dw.bias", .{}, &.{d}, .F32, 0.1);
    try norm(&t, "text.conv.0.norm", d);
    try lin(&t, "text.conv.0.pw1", 2 * d, d, true);
    try lin(&t, "text.conv.0.pw2", d, 2 * d, true);
    try t.fill("text.conv.0.gamma", .{}, &.{d}, .F32, 1);
    try norm(&t, "text.norm", d);
    try t.rand("chardur.net.0.weight", .{}, &.{ dh, d, 3 }, .F32, 0.2);
    try t.rand("chardur.net.0.bias", .{}, &.{dh}, .F32, 0.1);
    try norm(&t, "chardur.net.2", dh);
    try t.rand("chardur.net.4.weight", .{}, &.{ dh, dh, 3 }, .F32, 0.2);
    try t.rand("chardur.net.4.bias", .{}, &.{dh}, .F32, 0.1);
    try norm(&t, "chardur.net.6", dh);
    try lin(&t, "chardur.out", 1, dh, true);
    inline for (.{ "q", "k", "v", "o" }) |n| try lin(&t, "aligner." ++ n, d, d, false);
    try t.rand("aligner.frame_q", .{}, &.{ 1, 1, d }, .F32, 0.3);
    try t.fill("aligner.log_sigma", .{}, &.{2}, .F32, 0);
    try t.fill("aligner.bias_w", .{}, &.{2}, .F32, 0.5);
    try t.fill("aligner.log_temp", .{}, &.{}, .F32, 0);
    try lin(&t, "in_proj", d, lat, true);
    try lin(&t, "t_embed.mlp.0", d, 256, true);
    try lin(&t, "t_embed.mlp.2", d, d, true);
    try lin(&t, "ada_shared.1", 6 * d, d, true);
    try t.rand("blocks.0.ada_offset", .{}, &.{ 6, d }, .F32, 0.1);
    try lin(&t, "blocks.0.attn.qkv", 3 * d, d, false);
    try lin(&t, "blocks.0.attn.proj", d, d, false);
    try lin(&t, "blocks.0.ff.w1", ff, d, false);
    try lin(&t, "blocks.0.ff.w3", ff, d, false);
    try lin(&t, "blocks.0.ff.w2", d, ff, false);
    try lin(&t, "ada_out.1", 2 * d, d, true);
    try lin(&t, "out_proj", lat, d, true);

    var v = Tensors.init(a, 12);
    try conv(&v, "pre", 8, lat, 7);
    try v.rand("ups.0.weight", .{}, &.{ 8, 4, 4 }, .F32, 0.2);
    try v.rand("ups.0.bias", .{}, &.{4}, .F32, 0.1);
    try v.rand("ups.1.weight", .{}, &.{ 4, 2, 4 }, .F32, 0.2);
    try v.rand("ups.1.bias", .{}, &.{2}, .F32, 0.1);
    inline for (.{ .{ "blocks.0", 4 }, .{ "blocks.1", 2 } }) |b| inline for (.{ "convs1", "convs2" }) |cs| inline for (.{ "0", "1" }) |j|
        try conv(&v, b[0] ++ "." ++ cs ++ "." ++ j, b[1], b[1], 3);
    try conv(&v, "post", 1, 2, 7);

    return .{
        .files = try a.dupe(sdk.fixture.File, &.{
            .{ .name = "config.json", .bytes = ema.tiny_config },
            .{ .name = "model.safetensors", .bytes = try t.bytes() },
            .{ .name = "decoder.safetensors", .bytes = try v.bytes() },
        }),
        .body = "{\"input\":\"Merhaba, bugün hava çok güzel.\",\"seed\":3}",
    };
}

const Tensors = sdk.tensors.Tensors;

fn lin(t: *Tensors, comptime p: []const u8, out: u64, in: u64, bias: bool) !void {
    try t.rand(p ++ ".weight", .{}, &.{ out, in }, .F32, 0.2);
    if (bias) try t.rand(p ++ ".bias", .{}, &.{out}, .F32, 0.1);
}

fn conv(t: *Tensors, comptime p: []const u8, out: u64, in: u64, k: u64) !void {
    try t.rand(p ++ ".weight", .{}, &.{ out, in, k }, .F32, 0.2);
    try t.rand(p ++ ".bias", .{}, &.{out}, .F32, 0.1);
}

fn norm(t: *Tensors, comptime p: []const u8, n: u64) !void {
    try t.fill(p ++ ".weight", .{}, &.{n}, .F32, 1);
    try t.fill(p ++ ".bias", .{}, &.{n}, .F32, 0);
}

// ── tests ──

const testing = std.testing;

test "ema plugin: a request is validated before any forward, by name" {
    inline for (.{
        .{ "{\"warm_only\":true}", "this model does not support voice cloning; nothing to warm" },
        .{ "{\"input\":\"selam\",\"ref_audio\":\"UklG\"}", "this model does not support voice cloning; it speaks in its one voice" },
        .{ "{\"input\":\"selam\",\"voice\":\"af_heart\"}", "unknown voice" },
        .{ "{\"input\":\"selam\",\"voice\":7}", "unknown voice" },
        .{ "{}", "missing 'input'" },
        .{ "{\"input\":\"\"}", "empty 'input'" },
        .{ "{\"input\":\"selam\",\"speed\":0.2}", "'speed' must be a number from 0.25 to 4" },
        .{ "{\"input\":\"selam\",\"speed\":4.5}", "'speed' must be a number from 0.25 to 4" },
        .{ "{\"input\":\"selam\",\"speed\":\"fast\"}", "'speed' must be a number from 0.25 to 4" },
        .{ "{\"input\":\"selam\",\"seed\":-1}", "'seed' must be a non-negative integer" },
        .{ "{\"input\":\"selam\",\"seed\":1.5}", "'seed' must be a non-negative integer" },
        .{ "{\"input\":\"selam\",\"response_format\":\"mp3\"}", "this model returns WAV only: omit 'response_format' or send \"wav\"" },
        .{ "{\"input\":\"selam\",\"response_format\":7}", "this model returns WAV only: omit 'response_format' or send \"wav\"" },
    }) |c| {
        var b = job.Body.parse(testing.allocator, c[0]).?;
        defer b.deinit();
        try testing.expectEqualStrings(c[1], Speech.parse(&b).bad.why.slice());
    }
    var long: [max_input + 1]u8 = @splat('a');
    const body = try std.fmt.allocPrint(testing.allocator, "{{\"input\":\"{s}\"}}", .{&long});
    defer testing.allocator.free(body);
    var lb = job.Body.parse(testing.allocator, body).?;
    defer lb.deinit();
    try testing.expectEqualStrings("'input' is longer than 4096 characters", Speech.parse(&lb).bad.why.slice());

    inline for (.{ "", ",\"voice\":\"\"", ",\"voice\":\"default\"", ",\"voice\":null", ",\"response_format\":\"wav\"" }) |voice| {
        var b = job.Body.parse(testing.allocator, "{\"text\":\"selam\",\"speed\":0.25,\"seed\":5" ++ voice ++ "}").?;
        defer b.deinit();
        const s = Speech.parse(&b).ok;
        try testing.expect(s.speed == 0.25 and s.seed == 5);
        try testing.expectEqualStrings("selam", s.text);
    }
}

test "ema plugin: a seeded job on the tiny pack is a deterministic 48 kHz mono WAV" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    const first = try arena.allocator().dupe(u8, (try pack.run(pack.fx.body)).ok);
    try testing.expectEqualStrings("RIFF", first[0..4]);
    try testing.expectEqual(@as(u32, 48000), std.mem.readInt(u32, first[24..28], .little));
    try testing.expectEqual(@as(u16, 1), std.mem.readInt(u16, first[22..24], .little));
    try testing.expect(first.len > 44);
    try testing.expectEqualSlices(u8, first, (try pack.run(pack.fx.body)).ok);
    const other = (try pack.run("{\"input\":\"Merhaba, bugün hava çok güzel.\",\"seed\":4}")).ok;
    try testing.expect(!std.mem.eql(u8, first, other));
    try testing.expectEqualStrings("unknown voice", (try pack.run("{\"input\":\"selam\",\"voice\":\"zz\"}")).refused.why.slice());
    try testing.expectEqualStrings("'input' has no speakable text", (try pack.run("{\"input\":\"... ?!\"}")).refused.why.slice());
}

const MediaPack = @import("media_pack.zig").MediaPack(@This());

test {
    _ = config;
    _ = ema;
    _ = @import("normalize.zig");
}

//! The conformance fixture, MLX-free: a toy IndexTTS-2.5 with seeded random weights, the pack
//! files the conformance suite gates on, and the request body it runs. This file only generates
//! bytes and never imports MLX.

const std = @import("std");
const sdk = @import("mlx_serve").sdk;
const config = @import("config.zig");
const npz_mod = @import("npz.zig");

// The published IndexTTS-2.5 fixes the `published_*` values; the `fx_*` ones are the toy's.

const fx_dim: u64 = 64;
const fx_heads: u64 = 2;
const fx_layers: u64 = 2;
pub const fx_text_vocab: u64 = 300;
const published_mel_codes: u64 = 8194; // codebook + start + stop
const published_start_mel: u64 = 8192;
const fx_max_mel: u64 = 12; // bounds the AR loop, because the toy weights cannot pin a stop row
const fx_max_text: u64 = 64;
const fx_lang_rows: u64 = 107;
const published_style: u64 = 192;
const fx_emo_latent: u64 = 32;
const fx_emo_enc: u64 = 64;
const published_codebook: u64 = 8192;
const published_cb_dim: u64 = 8;
const published_codec_hidden: u64 = 1024;
const fx_vocos_dim: u64 = 64;
const fx_vocos_inter: u64 = 256;
const fx_vocos_layers: u64 = 2;
const fx_s2mel_hidden: u64 = 32;
const fx_s2mel_depth: u64 = 1;
const fx_s2mel_heads: u64 = 2;
const fx_s2mel_ff: u64 = 96;
const fx_wn_layers: u64 = 2;
const fx_wn_hidden: u64 = 32;
const fx_wn_kernel: u64 = 5;
pub const fx_length_ch: u64 = 32;
const published_mel_bands: u64 = 80;
const published_hop: u64 = 256;
const published_sr: u64 = 22050;
const fx_bg_in: u64 = 128;
const published_bg_rates = [6]u64{ 4, 4, 2, 2, 2, 2 };
const fx_spk_T: usize = 4;
const fx_mel_T: usize = 8;

/// The fixture's speaker cache: a store-only zip of the five npy entries, exactly the
/// forms `npz.parse` reads (f32 little-endian C-order arrays, the metadata as a 0-d
/// `<U…` array). Its revision matches the fixture manifest's `source_revision`.
pub fn speakerCacheFixture(a: std.mem.Allocator) ![]u8 {
    const spk_cond = try a.alloc(f32, fx_spk_T * 1024);
    defer a.free(spk_cond);
    var prng = std.Random.DefaultPrng.init(11);
    for (spk_cond) |*x| x.* = prng.random().floatNorm(f32) * 0.1;
    const ref_mel = try a.alloc(f32, published_mel_bands * fx_mel_T);
    defer a.free(ref_mel);
    for (ref_mel) |*x| x.* = prng.random().floatNorm(f32) * 0.1;
    const style = try a.alloc(f32, published_style);
    defer a.free(style);
    for (style) |*x| x.* = prng.random().floatNorm(f32) * 0.1;
    const prompt = try a.alloc(f32, fx_mel_T * fx_length_ch);
    defer a.free(prompt);
    for (prompt) |*x| x.* = prng.random().floatNorm(f32) * 0.1;
    const meta = metadata_json;

    var entries: std.ArrayList(Npy) = .empty;
    defer entries.deinit(a);
    try entries.append(a, .{ .name = "spk_cond_emb.npy", .bytes = try npyF32(a, spk_cond, &.{ 1, fx_spk_T, 1024 }) });
    try entries.append(a, .{ .name = "ref_mel.npy", .bytes = try npyF32(a, ref_mel, &.{ 1, published_mel_bands, fx_mel_T }) });
    try entries.append(a, .{ .name = "style.npy", .bytes = try npyF32(a, style, &.{ 1, published_style }) });
    try entries.append(a, .{ .name = "prompt_condition.npy", .bytes = try npyF32(a, prompt, &.{ 1, fx_mel_T, fx_length_ch }) });
    try entries.append(a, .{ .name = "metadata_json.npy", .bytes = try npyUnicode(a, meta) });
    defer for (entries.items) |e| a.free(e.bytes);
    return zipStore(a, entries.items);
}

/// One `.npy` entry of a stored zip: its name in the archive and the whole file (header and payload).
pub const Npy = struct { name: []const u8, bytes: []const u8 };

/// The metadata JSON of every fixture cache, in the form the reference's `save_speaker_cache` writes
/// (speaker_cache_v25.py): `json.dumps` with sorted keys. `tensors` records the four entries' shapes and dtype.
pub const metadata_json =
    \\{"cache_schema_version": 1, "model_family": "IndexTTS", "model_revision": "fixture", "model_version": "2.5",
    \\ "preprocessing": {}, "source_audio_sha256": null,
    \\ "tensors": {"prompt_condition": {"dtype": "float32", "shape": [1, 8, 32]},
    \\  "ref_mel": {"dtype": "float32", "shape": [1, 80, 8]},
    \\  "spk_cond_emb": {"dtype": "float32", "shape": [1, 4, 1024]},
    \\  "style": {"dtype": "float32", "shape": [1, 192]}}}
;

pub fn npyHeader(a: std.mem.Allocator, descr: []const u8, shape: []const u64) ![]u8 {
    var dict: std.ArrayList(u8) = .empty;
    defer dict.deinit(a);
    try dict.print(a, "{{'descr': '{s}', 'fortran_order': False, 'shape': (", .{descr});
    for (shape, 0..) |d, i| try dict.print(a, "{s}{d}", .{ if (i == 0) "" else ", ", d });
    try dict.appendSlice(a, "), }");
    // numpy's rule: data begins at 10 + header_len, and that offset aligns to 64, so the
    // header length is 54 (mod 64).
    const D = dict.items.len;
    const pad = (54 + 64 - @rem(D, 64)) % 64;
    try dict.appendNTimes(a, ' ', pad);
    const hdr_len = D + pad;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "\x93NUMPY\x01\x00");
    try out.appendSlice(a, &[2]u8{ @intCast(hdr_len & 0xff), @intCast((hdr_len >> 8) & 0xff) });
    try out.appendSlice(a, dict.items);
    return out.toOwnedSlice(a);
}

/// A float32 `.npy` (C order, little-endian), as `np.savez` would store it.
pub fn npyF32(a: std.mem.Allocator, data: []const f32, shape: []const u64) ![]u8 {
    const hdr = try npyHeader(a, "<f4", shape);
    defer a.free(hdr);
    const out = try a.alloc(u8, hdr.len + data.len * 4);
    @memcpy(out[0..hdr.len], hdr);
    for (data, 0..) |v, i| std.mem.writeInt(u32, out[hdr.len + i * 4 ..][0..4], @bitCast(v), .little);
    return out;
}

/// A 0-d `<U…` `.npy` holding `text` (the cache's metadata entry).
pub fn npyUnicode(a: std.mem.Allocator, text: []const u8) ![]u8 {
    var buf: [64]u8 = undefined;
    const descr = try std.fmt.bufPrint(&buf, "<U{d}", .{text.len});
    const hdr = try npyHeader(a, descr, &.{});
    defer a.free(hdr);
    const out = try a.alloc(u8, hdr.len + text.len * 4);
    @memcpy(out[0..hdr.len], hdr);
    for (text, 0..) |c, i| std.mem.writeInt(u32, out[hdr.len + i * 4 ..][0..4], c, .little);
    return out;
}

fn crc32(data: []const u8) u32 {
    return std.hash.Crc32.hash(data);
}

fn put16(list: *std.ArrayList(u8), a: std.mem.Allocator, v: u16) !void {
    try list.appendSlice(a, &[2]u8{ @intCast(v & 0xff), @intCast((v >> 8) & 0xff) });
}
fn put32(list: *std.ArrayList(u8), a: std.mem.Allocator, v: u32) !void {
    try list.appendSlice(a, &[4]u8{
        @intCast(v & 0xff),
        @intCast((v >> 8) & 0xff),
        @intCast((v >> 16) & 0xff),
        @intCast((v >> 24) & 0xff),
    });
}

/// A store-only (uncompressed) zip: what np.savez writes, minus the deflate.
pub fn zipStore(a: std.mem.Allocator, entries: []const Npy) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    const offsets = try a.alloc(u32, entries.len);
    defer a.free(offsets);
    for (entries, 0..) |e, i| {
        offsets[i] = @intCast(out.items.len);
        const crc = crc32(e.bytes);
        try out.appendSlice(a, "PK\x03\x04");
        try put16(&out, a, 20); // version needed
        try put16(&out, a, 0); // flags
        try put16(&out, a, 0); // method: store
        try put16(&out, a, 0); // mtime
        try put16(&out, a, 0); // mdate
        try put32(&out, a, crc);
        try put32(&out, a, @intCast(e.bytes.len)); // csize
        try put32(&out, a, @intCast(e.bytes.len)); // usize
        try put16(&out, a, @intCast(e.name.len));
        try put16(&out, a, 0); // extra len
        try out.appendSlice(a, e.name);
        try out.appendSlice(a, e.bytes);
    }
    const cd_at: u32 = @intCast(out.items.len);
    for (entries, 0..) |e, i| {
        try out.appendSlice(a, "PK\x01\x02");
        try put16(&out, a, 20); // version made by
        try put16(&out, a, 20); // version needed
        try put16(&out, a, 0); // flags
        try put16(&out, a, 0); // method
        try put16(&out, a, 0); // mtime
        try put16(&out, a, 0); // mdate
        try put32(&out, a, crc32(e.bytes));
        try put32(&out, a, @intCast(e.bytes.len));
        try put32(&out, a, @intCast(e.bytes.len));
        try put16(&out, a, @intCast(e.name.len));
        try put16(&out, a, 0); // extra
        try put16(&out, a, 0); // comment
        try put16(&out, a, 0); // disk
        try put16(&out, a, 0); // internal attrs
        try put32(&out, a, 0); // external attrs
        try put32(&out, a, offsets[i]);
        try out.appendSlice(a, e.name);
    }
    const cd_len: u32 = @intCast(out.items.len - cd_at);
    try out.appendSlice(a, "PK\x05\x06");
    try put16(&out, a, 0);
    try put16(&out, a, 0);
    try put16(&out, a, @intCast(entries.len));
    try put16(&out, a, @intCast(entries.len));
    try put32(&out, a, cd_len);
    try put32(&out, a, cd_at);
    try put16(&out, a, 0);
    return out.toOwnedSlice(a);
}

/// The fixture's tokenizer: byte-identity ranks 1..255 (line "<b64 byte> <rank>") plus one
/// merge ("hi" = "aGk=" at 256), the .tiktoken format the frontend reads. ids ≥ 257 are the
/// specials the frontend appends (fx_text_vocab 300 leaves room for them).
pub const fixture_tiktoken = blk: {
    @setEvalBranchQuota(100_000);
    const alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    var text: []const u8 = "";
    for (1..256) |b| {
        // base64 of one byte: 6 bits + 2 low bits shifted up, then two paddings.
        const line = [_]u8{ alphabet[b >> 2], alphabet[(b & 0x03) << 4], '=', '=', ' ' } ++
            std.fmt.comptimePrint("{d}\n", .{b});
        text = text ++ line;
    }
    text = text ++ "aGk= 256\n";
    break :blk text;
};

const T = sdk.tensors.Tensors;
const Dt = sdk.tensors.Dtype;

/// One weight+bias pair: `rand(name.weight, scale)`, then `fill(name.bias, 0)`.
fn lin(t: *T, comptime name: []const u8, args: anytype, w: []const u64, b: []const u64, dt: Dt, scale: f32) !void {
    try t.rand(name ++ ".weight", args, w, dt, scale);
    try t.fill(name ++ ".bias", args, b, dt, 0);
}

/// One norm pair: `fill(name.weight, 1)`, then `fill(name.bias, 0)`.
fn nrm(t: *T, comptime name: []const u8, args: anytype, sh: []const u64, dt: Dt) !void {
    try t.fill(name ++ ".weight", args, sh, dt, 1);
    try t.fill(name ++ ".bias", args, sh, dt, 0);
}

/// One 8-bit affine quantized linear: the packed `.weight`, then `.scales` and `.biases` (normal draws
/// × 0.1) over the 64-wide groups `g`, then the zero `.bias` of `g`'s output width.
fn qlin(t: *T, comptime name: []const u8, args: anytype, w: []const u64, g: []const u64) !void {
    try t.words(name ++ ".weight", args, w);
    try t.rand(name ++ ".scales", args, g, .BF16, 0.1);
    try t.rand(name ++ ".biases", args, g, .BF16, 0.1);
    try t.fill(name ++ ".bias", args, g[0..1], .BF16, 0);
}

/// A generated toy IndexTTS-2.5 with random weights, staged as the pack the conformance
/// suite runs: its body is one tiny request ("hi" + the toy speaker cache), and everything
/// a seeded run produces is reproducible.
pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    var g = T.init(a, 7);
    try g.rand("lang_embedding.weight", .{}, &.{ fx_lang_rows, fx_dim }, .BF16, 0.02);
    try g.rand("text_embedding.weight", .{}, &.{ fx_text_vocab, fx_dim }, .BF16, 0.02);
    try g.rand("text_pos_embedding.emb.weight", .{}, &.{ fx_max_text + 2, fx_dim }, .BF16, 0.02);
    try g.rand("mel_embedding.weight", .{}, &.{ published_mel_codes, fx_dim }, .BF16, 0.02);
    try g.rand("mel_pos_embedding.emb.weight", .{}, &.{ fx_max_mel + 3, fx_dim }, .BF16, 0.02);
    try lin(&g, "mel_head", .{}, &.{ published_mel_codes, fx_dim }, &.{published_mel_codes}, .BF16, 0.02);
    try lin(&g, "text_head", .{}, &.{ fx_text_vocab, fx_dim }, &.{fx_text_vocab}, .BF16, 0.02);
    inline for (.{ "gpt.ln_f", "final_norm" }) |n| {
        try nrm(&g, n, .{}, &.{fx_dim}, .BF16);
    }
    try lin(&g, "spk_emb_proj", .{}, &.{ fx_dim, published_style }, &.{fx_dim}, .BF16, 0.05);
    try lin(&g, "emo_layer", .{}, &.{ fx_dim, fx_dim }, &.{fx_dim}, .BF16, 0.05);
    try lin(&g, "emovec_layer", .{}, &.{ fx_dim, fx_emo_latent }, &.{fx_dim}, .BF16, 0.05);
    try lin(&g, "emo_conditioning_encoder.embed.conv", .{}, &.{ fx_emo_enc, 3, 3, 1 }, &.{fx_emo_enc}, .BF16, 0.05);
    // Real flatten math over the runtime (1,T,1024) input: k3 s2 pad0 leaves (1024−3)/2+1 = 511
    // feature columns, so the Linear is [enc, enc·511] (published: [512, 261632]).
    try lin(&g, "emo_conditioning_encoder.embed.out", .{}, &.{ fx_emo_enc, fx_emo_enc * ((1024 - 3) / 2 + 1) }, &.{fx_emo_enc}, .BF16, 0.05);
    try nrm(&g, "emo_conditioning_encoder.after_norm", .{}, &.{fx_emo_enc}, .BF16);
    for (0..4) |i| {
        const p = "emo_conditioning_encoder.encoders.{d}.";
        try nrm(&g, p ++ "norm_mha", .{i}, &.{fx_emo_enc}, .BF16);
        try nrm(&g, p ++ "norm_ff", .{i}, &.{fx_emo_enc}, .BF16);
        try lin(&g, p ++ "self_attn.linear_q", .{i}, &.{ fx_emo_enc, fx_emo_enc }, &.{fx_emo_enc}, .BF16, 0.05);
        try lin(&g, p ++ "self_attn.linear_k", .{i}, &.{ fx_emo_enc, fx_emo_enc }, &.{fx_emo_enc}, .BF16, 0.05);
        try lin(&g, p ++ "self_attn.linear_v", .{i}, &.{ fx_emo_enc, fx_emo_enc }, &.{fx_emo_enc}, .BF16, 0.05);
        try lin(&g, p ++ "self_attn.linear_out", .{i}, &.{ fx_emo_enc, fx_emo_enc }, &.{fx_emo_enc}, .BF16, 0.05);
        try g.rand(p ++ "self_attn.linear_pos.weight", .{i}, &.{ fx_emo_enc, fx_emo_enc }, .BF16, 0.05);
        try g.rand(p ++ "self_attn.pos_bias_u", .{i}, &.{ fx_heads, fx_emo_enc / fx_heads }, .BF16, 0.05);
        try g.rand(p ++ "self_attn.pos_bias_v", .{i}, &.{ fx_heads, fx_emo_enc / fx_heads }, .BF16, 0.05);
        try lin(&g, p ++ "conv_module.depthwise_conv", .{i}, &.{ fx_emo_enc, 15, 1 }, &.{fx_emo_enc}, .BF16, 0.05);
        try nrm(&g, p ++ "conv_module.norm", .{i}, &.{fx_emo_enc}, .BF16);
        try lin(&g, p ++ "conv_module.pointwise_conv1", .{i}, &.{ 2 * fx_emo_enc, 1, fx_emo_enc }, &.{2 * fx_emo_enc}, .BF16, 0.05);
        try lin(&g, p ++ "conv_module.pointwise_conv2", .{i}, &.{ fx_emo_enc, 1, fx_emo_enc }, &.{fx_emo_enc}, .BF16, 0.05);
        try lin(&g, p ++ "norm_conv", .{i}, &.{fx_emo_enc}, &.{fx_emo_enc}, .BF16, 1);
        try lin(&g, p ++ "feed_forward.w_1", .{i}, &.{ 2 * fx_emo_enc, fx_emo_enc }, &.{2 * fx_emo_enc}, .BF16, 0.05);
        try lin(&g, p ++ "feed_forward.w_2", .{i}, &.{ fx_emo_enc, 2 * fx_emo_enc }, &.{fx_emo_enc}, .BF16, 0.05);
        try nrm(&g, p ++ "norm_final", .{i}, &.{fx_emo_enc}, .BF16);
    }
    try g.rand("emo_perceiver_encoder.latents", .{}, &.{ 1, fx_emo_latent }, .BF16, 0.05);
    try g.fill("emo_perceiver_encoder.norm.weight", .{}, &.{fx_emo_latent}, .BF16, 1);
    try lin(&g, "emo_perceiver_encoder.proj_context", .{}, &.{ fx_emo_latent, fx_emo_enc }, &.{fx_emo_latent}, .BF16, 0.05);
    for (0..2) |i| {
        const p = "emo_perceiver_encoder.layers.{d}.0.";
        try g.rand(p ++ "linear_q.weight", .{i}, &.{ fx_emo_latent / 4, fx_emo_latent }, .BF16, 0.05);
        try g.rand(p ++ "linear_k.weight", .{i}, &.{ fx_emo_latent / 4, fx_emo_latent }, .BF16, 0.05);
        try g.rand(p ++ "linear_v.weight", .{i}, &.{ fx_emo_latent / 4, fx_emo_latent }, .BF16, 0.05);
        try g.rand(p ++ "linear_out.weight", .{i}, &.{ fx_emo_latent, fx_emo_latent / 4 }, .BF16, 0.05);
        const f = "emo_perceiver_encoder.layers.{d}.1.";
        try lin(&g, f ++ "w_1", .{i}, &.{ 2 * fx_emo_latent, fx_emo_latent }, &.{2 * fx_emo_latent}, .BF16, 0.05);
        // GEGLU-consistent pair (perceiver.py:57-58): w_1 is the double width, w_2 the
        // half (published: [2730,1024]/[1024,1365]; toy: geglu = pdim = 32).
        try lin(&g, f ++ "w_2", .{i}, &.{ fx_emo_latent, fx_emo_latent }, &.{fx_emo_latent}, .BF16, 0.05);
    }
    // The 8-bit affine triplets, exactly the pack's layout: `.weight` U32 (four 8-bit codes packed
    // per word), `.scales` + `.biases` BF16 [out, in/64], and the unquantized `.bias` BF16.
    for (0..fx_layers) |i| {
        const p = "gpt.h.{d}.";
        try qlin(&g, p ++ "attn.c_attn", .{i}, &.{ 3 * fx_dim, fx_dim / 4 }, &.{ 3 * fx_dim, fx_dim / 64 });
        try qlin(&g, p ++ "attn.c_proj", .{i}, &.{ fx_dim, fx_dim / 4 }, &.{ fx_dim, fx_dim / 64 });
        const inter: u64 = 4 * fx_dim; // the toy MLP keeps the published 4× ratio (real: 5120/1280)
        try qlin(&g, p ++ "mlp.c_fc", .{i}, &.{ inter, fx_dim / 4 }, &.{ inter, fx_dim / 64 });
        try qlin(&g, p ++ "mlp.c_proj", .{i}, &.{ fx_dim, inter / 4 }, &.{ fx_dim, inter / 64 });
        inline for (.{ "ln_1", "ln_2" }) |n| {
            try nrm(&g, p ++ n, .{i}, &.{fx_dim}, .BF16);
        }
    }

    var c = T.init(a, 8);
    try c.rand("quantizer.quantizers.0.codebook.weight", .{}, &.{ published_codebook, published_cb_dim }, .F16, 0.3);
    try lin(&c, "quantizer.quantizers.0.in_project", .{}, &.{ published_cb_dim, 1, published_codec_hidden }, &.{published_cb_dim}, .F16, 0.05);
    try lin(&c, "quantizer.quantizers.0.out_project", .{}, &.{ published_codec_hidden, 1, published_cb_dim }, &.{published_codec_hidden}, .F16, 0.3);
    try lin(&c, "decoder.0.embed", .{}, &.{ fx_vocos_dim, 7, published_codec_hidden }, &.{fx_vocos_dim}, .F16, 0.2);
    try nrm(&c, "decoder.0.norm", .{}, &.{fx_vocos_dim}, .F16);
    for (0..fx_vocos_layers) |i| {
        const p = "decoder.0.convnext.{d}.";
        try lin(&c, p ++ "dwconv", .{i}, &.{ fx_vocos_dim, 7, 1 }, &.{fx_vocos_dim}, .F16, 0.2);
        try nrm(&c, p ++ "norm", .{i}, &.{fx_vocos_dim}, .F16);
        try lin(&c, p ++ "pwconv1", .{i}, &.{ fx_vocos_inter, fx_vocos_dim }, &.{fx_vocos_inter}, .F16, 0.2);
        try lin(&c, p ++ "pwconv2", .{i}, &.{ fx_vocos_dim, fx_vocos_inter }, &.{fx_vocos_dim}, .F16, 0.2);
        try c.fill(p ++ "gamma", .{i}, &.{fx_vocos_dim}, .F16, 0.1);
    }
    try nrm(&c, "decoder.0.final_layer_norm", .{}, &.{fx_vocos_dim}, .F16);
    try lin(&c, "decoder.1", .{}, &.{ published_codec_hidden, fx_vocos_dim }, &.{published_codec_hidden}, .F16, 0.2);
    try lin(&c, "up", .{}, &.{ published_codec_hidden, 3, published_codec_hidden }, &.{published_codec_hidden}, .F16, 0.2);

    var m = T.init(a, 9);
    try lin(&m, "length_regulator.content_in_proj", .{}, &.{ fx_length_ch, published_codec_hidden }, &.{fx_length_ch}, .BF16, 0.05);
    try m.rand("length_regulator.embedding.weight", .{}, &.{ 2048, fx_length_ch }, .BF16, 0.05);
    try m.rand("length_regulator.mask_token", .{}, &.{ 1, fx_length_ch }, .BF16, 0.05);
    for (0..9) |i| {
        try lin(&m, "length_regulator.model.{d}", .{i}, &.{ fx_length_ch, 3, fx_length_ch }, &.{fx_length_ch}, .BF16, 0.1);
    }
    try lin(&m, "cfm.estimator.x_embedder", .{}, &.{ fx_s2mel_hidden, published_mel_bands }, &.{fx_s2mel_hidden}, .BF16, 0.1);
    try lin(&m, "cfm.estimator.cond_projection", .{}, &.{ fx_s2mel_hidden, fx_length_ch }, &.{fx_s2mel_hidden}, .BF16, 0.1);
    // x + cond + prompt + style concat (the published 512+80+80+192 = 864 width, toy widths).
    const merge_in: u64 = fx_s2mel_hidden + published_mel_bands + published_mel_bands + published_style;
    try lin(&m, "cfm.estimator.cond_x_merge_linear", .{}, &.{ fx_s2mel_hidden, merge_in }, &.{fx_s2mel_hidden}, .BF16, 0.05);
    inline for (.{ "t_embedder", "t_embedder2" }) |tn| {
        try m.fill(tn ++ ".freqs", .{}, &.{128}, .BF16, 0.1);
        try lin(&m, tn ++ ".linear1", .{}, &.{ fx_s2mel_hidden, 256 }, &.{fx_s2mel_hidden}, .BF16, 0.1);
        try lin(&m, tn ++ ".linear2", .{}, &.{ fx_s2mel_hidden, fx_s2mel_hidden }, &.{fx_s2mel_hidden}, .BF16, 0.1);
    }
    for (0..fx_s2mel_depth) |i| {
        const p = "cfm.estimator.transformer.layers.{d}.";
        try m.rand(p ++ "attention.wqkv.weight", .{i}, &.{ 3 * fx_s2mel_hidden, fx_s2mel_hidden }, .BF16, 0.1);
        try m.rand(p ++ "attention.wo.weight", .{i}, &.{ fx_s2mel_hidden, fx_s2mel_hidden }, .BF16, 0.1);
        try m.fill(p ++ "attention_norm.norm.weight", .{i}, &.{fx_s2mel_hidden}, .BF16, 1);
        try lin(&m, p ++ "attention_norm.project_layer", .{i}, &.{ 2 * fx_s2mel_hidden, fx_s2mel_hidden }, &.{2 * fx_s2mel_hidden}, .BF16, 0.1);
        try m.rand(p ++ "feed_forward.w1.weight", .{i}, &.{ fx_s2mel_ff, fx_s2mel_hidden }, .BF16, 0.1);
        try m.rand(p ++ "feed_forward.w2.weight", .{i}, &.{ fx_s2mel_hidden, fx_s2mel_ff }, .BF16, 0.1);
        // SwiGLU's third projection. The published pack carries w3 per layer.
        try m.rand(p ++ "feed_forward.w3.weight", .{i}, &.{ fx_s2mel_ff, fx_s2mel_hidden }, .BF16, 0.1);
        try m.fill(p ++ "ffn_norm.norm.weight", .{i}, &.{fx_s2mel_hidden}, .BF16, 1);
        try lin(&m, p ++ "ffn_norm.project_layer", .{i}, &.{ 2 * fx_s2mel_hidden, fx_s2mel_hidden }, &.{2 * fx_s2mel_hidden}, .BF16, 0.1);
        try lin(&m, p ++ "skip_in_linear", .{i}, &.{ fx_s2mel_hidden, 2 * fx_s2mel_hidden }, &.{fx_s2mel_hidden}, .BF16, 0.1);
    }
    try m.fill("cfm.estimator.transformer.norm.norm.weight", .{}, &.{fx_s2mel_hidden}, .BF16, 1);
    try lin(&m, "cfm.estimator.transformer.norm.project_layer", .{}, &.{ 2 * fx_s2mel_hidden, fx_s2mel_hidden }, &.{2 * fx_s2mel_hidden}, .BF16, 0.1);
    try lin(&m, "cfm.estimator.skip_linear", .{}, &.{ fx_s2mel_hidden, fx_s2mel_hidden + published_mel_bands }, &.{fx_s2mel_hidden}, .BF16, 0.1);
    try lin(&m, "cfm.estimator.res_projection", .{}, &.{ fx_s2mel_hidden, fx_s2mel_hidden }, &.{fx_s2mel_hidden}, .BF16, 0.1);
    try lin(&m, "cfm.estimator.final_layer.adaLN_modulation.layers.1", .{}, &.{ 2 * fx_s2mel_hidden, fx_s2mel_hidden }, &.{2 * fx_s2mel_hidden}, .BF16, 0.1);
    try lin(&m, "cfm.estimator.final_layer.linear", .{}, &.{ fx_s2mel_hidden, fx_s2mel_hidden }, &.{fx_s2mel_hidden}, .BF16, 0.1);
    const wn_out: u64 = 2 * fx_wn_hidden; // the gated tanh times sigmoid pair doubles the width
    try lin(&m, "cfm.estimator.wavenet.cond_layer.conv", .{}, &.{ fx_wn_layers * wn_out, 1, fx_s2mel_hidden }, &.{fx_wn_layers * wn_out}, .BF16, 0.1);
    for (0..fx_wn_layers) |i| {
        try lin(&m, "cfm.estimator.wavenet.in_layers.{d}.conv", .{i}, &.{ wn_out, fx_wn_kernel, fx_s2mel_hidden }, &.{wn_out}, .BF16, 0.1);
        try lin(&m, "cfm.estimator.wavenet.res_skip_layers.{d}.conv", .{i}, &.{ wn_out, 1, fx_s2mel_hidden }, &.{wn_out}, .BF16, 0.1);
    }
    try lin(&m, "cfm.estimator.conv1", .{}, &.{ fx_s2mel_hidden, fx_s2mel_hidden }, &.{fx_s2mel_hidden}, .BF16, 0.1);
    try lin(&m, "cfm.estimator.conv2", .{}, &.{ published_mel_bands, 1, fx_s2mel_hidden }, &.{published_mel_bands}, .BF16, 0.1);

    var v = T.init(a, 10);
    try lin(&v, "conv_pre", .{}, &.{ fx_bg_in, 7, published_mel_bands }, &.{fx_bg_in}, .F16, 0.2);
    var ch: u64 = fx_bg_in;
    for (published_bg_rates, 0..) |rate, i| {
        const out_ch = ch / 2;
        const k: u64 = 2 * rate;
        try lin(&v, "ups.{d}", .{i}, &.{ out_ch, k, ch }, &.{out_ch}, .F16, 0.2);
        try lin(&v, "resblocks.{d}.convs1.0", .{i}, &.{ out_ch, 3, out_ch }, &.{out_ch}, .F16, 0.2);
        try lin(&v, "resblocks.{d}.convs2.0", .{i}, &.{ out_ch, 3, out_ch }, &.{out_ch}, .F16, 0.2);
        inline for (.{ "0", "1" }) |ai| {
            try v.rand("resblocks.{d}.activations." ++ ai ++ ".act.alpha", .{i}, &.{out_ch}, .F16, 0.1);
            try v.rand("resblocks.{d}.activations." ++ ai ++ ".act.beta", .{i}, &.{out_ch}, .F16, 0.1);
        }
        ch = out_ch;
    }
    try v.rand("activation_post.act.alpha", .{}, &.{ch}, .F16, 0.1);
    try v.rand("activation_post.act.beta", .{}, &.{ch}, .F16, 0.1);
    try lin(&v, "conv_post", .{}, &.{ 1, 7, ch }, &.{1}, .F16, 0.2);

    const cache_zip = try speakerCacheFixture(a);
    const cache_b64 = std.base64.standard.Encoder.encode(
        try a.alloc(u8, std.base64.standard.Encoder.calcSize(cache_zip.len)),
        cache_zip,
    );
    const body = try std.fmt.allocPrint(a, "{{\"input\":\"hi\",\"ref_audio\":\"{s}\"}}", .{cache_b64});

    const toy_config = try std.fmt.allocPrint(a,
        \\{{"emo_num":[3,17,2,8,4,5,10,24],
        \\ "gpt":{{"heads":{d},"layers":{d},"max_mel_tokens":{d},"max_text_tokens":{d},
        \\  "model_dim":{d},"number_mel_codes":{d},"number_text_tokens":{d},
        \\  "start_mel_token":{d},"start_text_token":0,"stop_mel_token":{d},"stop_text_token":1}},
        \\ "semantic_codec":{{"codebook_dim":{d},"codebook_size":{d},"frame_rate":25,"hidden_size":{d},
        \\  "vocos_dim":{d},"vocos_intermediate_dim":{d},"vocos_num_layers":{d}}},
        \\ "s2mel":{{"DiT":{{"depth":{d},"hidden_dim":{d},"in_channels":{d},"num_heads":{d}}},
        \\  "length_regulator":{{"channels":{d},"in_channels":{d}}},
        \\  "preprocess_params":{{"spect_params":{{"hop_length":{d},"n_fft":1024,"n_mels":{d},"win_length":1024}},"sr":{d}}},
        \\  "style_encoder":{{"dim":{d}}},
        \\  "wavenet":{{"dilation_rate":1,"hidden_dim":{d},"kernel_size":5,"num_layers":{d}}}}},
        \\ "version":2.5,"vocoder":{{"type":"bigvgan"}}}}
    , .{
        fx_heads,                fx_layers,           fx_max_mel,          fx_max_text,
        fx_dim,                  published_mel_codes, fx_text_vocab,       published_start_mel,
        published_start_mel + 1, published_cb_dim,    published_codebook,  published_codec_hidden,
        fx_vocos_dim,            fx_vocos_inter,      fx_vocos_layers,     fx_s2mel_depth,
        fx_s2mel_hidden,         published_mel_bands, fx_s2mel_heads,      fx_length_ch,
        published_codec_hidden,  published_hop,       published_mel_bands, published_sr,
        published_style,         fx_wn_hidden,        fx_wn_layers,
    });

    return .{
        .files = try a.dupe(sdk.fixture.File, &.{
            .{ .name = "config.json", .bytes = toy_config },
            .{ .name = "model_manifest.json", .bytes =
            \\{"model_family":"IndexTTS","model_version":"2.5",
            \\ "quantization":{"bits":8,"component":"gpt","group_size":64},
            \\ "source_revision":"fixture",
            \\ "tokenizer":{"filename":"multilingual_zh_ja_yue_char_del.tiktoken","type":"tiktoken","vocab_size":300}}
            },
            .{ .name = "gpt.safetensors", .bytes = try g.bytes() },
            .{ .name = "codec.safetensors", .bytes = try c.bytes() },
            .{ .name = "s2mel.safetensors", .bytes = try m.bytes() },
            .{ .name = "bigvgan.safetensors", .bytes = try v.bytes() },
            .{ .name = "multilingual_zh_ja_yue_char_del.tiktoken", .bytes = fixture_tiktoken },
        }),
        .body = body,
    };
}

const testing = std.testing;

test "fixture: the pack the suite runs is complete, claimed and its body carries a cache" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const fx = try conformanceFixture(a);

    const mem: sdk.fixture.MemDir = .{ .files = fx.files };
    const dir = mem.packDir();
    try testing.expectEqual(@import("mlx_serve").abi.media.Claim.by_marker, config.claims(.{}, &dir));
    try testing.expect(fx.file(config.required_file) != null);
    try testing.expect(fx.file("model_manifest.json") != null);

    const cfg = try config.parseConfig(a, fx.file("config.json").?);
    try testing.expect(cfg.supportedLayout());
    try testing.expectEqual(published_mel_codes, cfg.mel_codes);
    try testing.expectEqual(published_sr, cfg.sample_rate);

    const parsed = try std.json.parseFromSlice(std.json.Value, a, fx.body, .{});
    defer parsed.deinit();
    const b64 = parsed.value.object.get("ref_audio").?.string;
    const dec = std.base64.standard.Decoder;
    const cache = try a.alloc(u8, try dec.calcSizeForSlice(b64));
    try dec.decode(cache, b64);
    try testing.expect(npz_mod.looksLikeNpz(cache));
    try testing.expect(std.mem.indexOf(u8, cache, "metadata_json.npy") != null);

    const eocd = cache[cache.len - 22 ..];
    try testing.expect(std.mem.eql(u8, eocd[0..4], "PK\x05\x06"));
    const n = std.mem.readInt(u16, eocd[10..12], .little);
    const cd_at = std.mem.readInt(u32, eocd[16..20], .little);
    try testing.expectEqual(@as(u16, 5), n);
    var metadata: ?std.json.Value = null;
    var headers: std.StringHashMapUnmanaged([]const u8) = .empty;
    var at = cd_at;
    for (0..n) |_| {
        try testing.expect(std.mem.eql(u8, cache[at..][0..4], "PK\x01\x02"));
        const bytes_len = std.mem.readInt(u32, cache[at + 24 ..][0..4], .little);
        const name_len = std.mem.readInt(u16, cache[at + 28 ..][0..2], .little);
        const local_at = std.mem.readInt(u32, cache[at + 42 ..][0..4], .little);
        const name = cache[at + 46 ..][0..name_len];
        const local_name_len = std.mem.readInt(u16, cache[local_at + 26 ..][0..2], .little);
        const npy = cache[local_at + 30 + local_name_len ..][0..bytes_len];
        try testing.expect(std.mem.startsWith(u8, npy, "\x93NUMPY\x01\x00"));
        const hdr_len = std.mem.readInt(u16, npy[8..10], .little);
        const header = npy[10 .. 10 + hdr_len];
        const data = npy[10 + hdr_len ..];
        if (std.mem.eql(u8, name, "metadata_json.npy")) {
            const text = try a.alloc(u8, data.len / 4);
            for (text, 0..) |*c, i| c.* = @truncate(std.mem.readInt(u32, data[i * 4 ..][0..4], .little));
            metadata = (try std.json.parseFromSlice(std.json.Value, a, text, .{})).value;
        } else {
            try headers.put(a, name[0 .. name.len - ".npy".len], header);
            var elems: usize = 1;
            for (try headerShape(a, header)) |d| elems *= @intCast(d);
            try testing.expectEqual(elems * 4, data.len);
        }
        at += 46 + name_len;
    }

    // The metadata's tensor table against the entries beside it, each read from its own header.
    const o = (metadata orelse return error.TestUnexpectedResult).object;
    try testing.expectEqual(@as(i64, 1), (o.get("cache_schema_version") orelse return error.TestUnexpectedResult).integer);
    try testing.expectEqualStrings("fixture", (o.get("model_revision") orelse return error.TestUnexpectedResult).string);
    const tensors = o.get("tensors") orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(usize, 4), tensors.object.count());
    var it = headers.iterator();
    while (it.next()) |kv| {
        const recorded = (tensors.object.get(kv.key_ptr.*) orelse return error.TestUnexpectedResult).object;
        const shape = (recorded.get("shape") orelse return error.TestUnexpectedResult).array.items;
        const want = try headerShape(a, kv.value_ptr.*);
        try testing.expectEqual(want.len, shape.len);
        for (want, shape) |w, g| try testing.expectEqual(@as(i64, @intCast(w)), g.integer);
        try testing.expect(std.mem.indexOf(u8, kv.value_ptr.*, "'descr': '<f4'") != null);
        try testing.expectEqualStrings("float32", (recorded.get("dtype") orelse return error.TestUnexpectedResult).string);
    }
}

/// The shape an `.npy` header records, read from the header's `'shape': (…)` text.
fn headerShape(a: std.mem.Allocator, header: []const u8) ![]u64 {
    const open = std.mem.indexOf(u8, header, "'shape': (") orelse return error.TestUnexpectedResult;
    const close = std.mem.indexOfScalarPos(u8, header, open, ')') orelse return error.TestUnexpectedResult;
    var dims: std.ArrayList(u64) = .empty;
    var it = std.mem.splitScalar(u8, header[open + "'shape': (".len .. close], ',');
    while (it.next()) |part| {
        const text = std.mem.trim(u8, part, " ");
        if (text.len > 0) try dims.append(a, try std.fmt.parseInt(u64, text, 10));
    }
    return dims.toOwnedSlice(a);
}

test "fixture: the speaker cache decodes as the npy forms npz.parse reads" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cache = try speakerCacheFixture(a);
    try testing.expect(std.mem.startsWith(u8, cache, "PK\x03\x04"));
    for ([_][]const u8{ "spk_cond_emb.npy", "ref_mel.npy", "style.npy", "prompt_condition.npy", "metadata_json.npy" }) |name|
        try testing.expect(std.mem.indexOf(u8, cache, name) != null);
    try testing.expect(std.mem.indexOf(u8, cache, "\x93NUMPY") != null);
    try testing.expectEqual(@as(u32, 0x04034b50), std.mem.readInt(u32, cache[0..4], .little));
}

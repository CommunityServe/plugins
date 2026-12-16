//! Ideogram 4.6 dev's claims, caps and bills: MLX-free. The pack is configless at the root;
//! `model_index.json` names `Ideogram46Pipeline`.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.media;

pub const plugin = kit.sdk.Plugin{
    .name = "ideogram46",
    .kind = .media,
    .claims = &model_types,
};

pub const modality: abi.Modality = .image;

pub const model_types = [_][]const u8{"ideogram46"};

pub const required_file = "";

/// The Flux2 VAE downsamples /16 (4 down blocks of /2).
pub const VAE_DOWNSAMPLE: u32 = 16;
pub const MAX_PROMPT_TOKENS: u64 = 2048;
pub const max_dim = 2048;
/// The turbo preset runs 12 steps; the pipeline ignores a requested step count.
pub const STEPS: u32 = 12;

pub fn claims(model_type: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Claim {
    const mt = model_type.slice();
    if (std.mem.eql(u8, mt, "ideogram46")) return .by_type;
    if (mt.len == 0) {
        var buf: [4096]u8 = undefined;
        var len: usize = 0;
        if (dir.read(dir.ctx, abi.Str.of("model_index.json"), &buf, buf.len, &len).code == .ok and
            std.mem.indexOf(u8, buf[0..len], "Ideogram46Pipeline") != null) return .by_marker;
    }
    return .no;
}

/// Text to image only; the pipeline's reference-image edit path is not ported yet.
pub fn caps(dir: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    _ = dir;
    out.* = .{
        .img2img = false,
        .edit = false,
        .edit_raw_bytes = false,
        .guidance = false,
        .default_guidance = 1.0,
        .max_dim = max_dim,
        .edit_ref_cap = 0,
        .lora_arch = .of(""),
    };
}

// ── bills ──

/// What a text-to-image request holds above the weights: denoise latents plus the prompt features.
const GEN_TOKEN_BYTES: u64 = 640 << 10;
const GEN_BASE_BYTES: u64 = 1 << 30;

pub fn genTransientBytes(width: u32, height: u32) u64 {
    const latents: u64 = @as(u64, width / VAE_DOWNSAMPLE) * (height / VAE_DOWNSAMPLE);
    return GEN_BASE_BYTES + (latents + MAX_PROMPT_TOKENS) * GEN_TOKEN_BYTES;
}

pub const GEN_TRANSIENT_BYTES: u64 = genTransientBytes(1024, 1024);

pub fn billLoad() callconv(.c) u64 {
    // fp8 transformer dequantized to bf16 (~18.6 GB) + Qwen3-VL encoder bf16 (~16 GB)
    // + Flux2 VAE + working set; measured RSS after load 46.1 GB on a 512 GB Mac.
    return 48 << 30;
}

pub fn billRequest() callconv(.c) u64 {
    return GEN_TRANSIENT_BYTES;
}

test "claims by model type and refuses other families" {
    try std.testing.expectEqual(abi.Claim.by_type, claims(abi.Str.of("ideogram46"), undefined));
    try std.testing.expectEqual(abi.Claim.no, claims(abi.Str.of("qwen_image21"), undefined));
}

test "caps are text-to-image only with the 2048 px cap" {
    var out: abi.MediaCaps = undefined;
    caps(undefined, &out);
    try std.testing.expect(!out.img2img and !out.edit and !out.edit_raw_bytes);
    try std.testing.expect(!out.guidance);
    try std.testing.expectEqual(@as(u32, 2048), out.max_dim);
    try std.testing.expectEqual(@as(u32, 0), out.edit_ref_cap);
}

test "bills bound the measured load and scale with resolution" {
    try std.testing.expect(billLoad() >= 40 << 30);
    try std.testing.expectEqual(genTransientBytes(1024, 1024), billRequest());
    try std.testing.expect(genTransientBytes(512, 512) < genTransientBytes(1024, 1024));
}

test "tokenizer and caption helpers" {
    _ = @import("tokenizer.zig");
}
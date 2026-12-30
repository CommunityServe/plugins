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
/// Byte bound before tokenizing (any valid 2048-token prompt fits comfortably).
pub const MAX_PROMPT_BYTES: usize = 16384;
pub const max_dim = 2048;
/// The turbo preset runs 12 steps; the pipeline ignores a requested step count.
pub const STEPS: u32 = 12;

pub fn claims(model_type: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Claim {
    const mt = model_type.slice();
    if (std.mem.eql(u8, mt, "ideogram46")) return .by_type;
    if (mt.len == 0) {
        var buf: [16384]u8 = undefined;
        var len: usize = 0;
        if (dir.read(dir.ctx, abi.Str.of("model_index.json"), &buf, buf.len, &len).code != .ok) return .no;
        const parsed = std.json.parseFromSlice(std.json.Value, std.heap.c_allocator, buf[0..@min(len, buf.len)], .{}) catch return .no;
        defer parsed.deinit();
        if (parsed.value != .object) return .no;
        const cls = parsed.value.object.get("_class_name") orelse return .no;
        if (cls != .string) return .no;
        if (std.mem.eql(u8, cls.string, "Ideogram46Pipeline")) return .by_marker;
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
    // Qwen3-VL encoder bf16 (~16 GB) + DiT block linears int8 affine (~5 GB) + other
    // DiT weights bf16 + Flux2 VAE + working set; measured peak RSS 30.2 GB on a 512 GB Mac.
    return 36 << 30;
}

fn requestDim(v: ?std.json.Value) u32 {
    const val = v orelse return 1024;
    return switch (val) {
        .integer => |i| if (i > 0 and i <= max_dim) @intCast(i) else max_dim,
        else => max_dim,
    };
}

/// Bills the requested dimensions, falling back to the 2048 px cap for missing/invalid sizes.
pub fn billRequestBytes(body: []const u8) u64 {
    const parsed = std.json.parseFromSlice(std.json.Value, std.heap.c_allocator, body, .{}) catch
        return genTransientBytes(max_dim, max_dim);
    defer parsed.deinit();
    if (parsed.value != .object) return genTransientBytes(max_dim, max_dim);
    const obj = parsed.value.object;
    const w = requestDim(obj.get("width"));
    const h = requestDim(obj.get("height"));
    return genTransientBytes(w, h);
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
    try std.testing.expect(billLoad() >= 30 << 30);
    try std.testing.expectEqual(genTransientBytes(1024, 1024), GEN_TRANSIENT_BYTES);
    try std.testing.expectEqual(genTransientBytes(1024, 1024), billRequestBytes("{}"));
    try std.testing.expectEqual(genTransientBytes(1024, 1024), billRequestBytes("{\"width\":1024,\"height\":1024}"));
    try std.testing.expectEqual(genTransientBytes(512, 512), billRequestBytes("{\"prompt\":\"x\",\"width\":512,\"height\":512}"));
    try std.testing.expectEqual(genTransientBytes(max_dim, max_dim), billRequestBytes("{\"width\":2048,\"height\":2048}"));
    try std.testing.expectEqual(genTransientBytes(max_dim, 1024), billRequestBytes("{\"width\":-16}"));
    try std.testing.expectEqual(genTransientBytes(max_dim, max_dim), billRequestBytes("not json"));
    try std.testing.expect(genTransientBytes(512, 512) < genTransientBytes(1024, 1024));
}

test "tokenizer and caption helpers" {
    _ = @import("tokenizer.zig");
}
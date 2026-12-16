//! EMA Lightning's claims, caps and bills, MLX-free (discovery and admission run them with no device): an
//! `ema_lightning` config.json, the speech route, both weight files resident.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.media;

pub const plugin = kit.sdk.Plugin{
    .name = "ema",
    .kind = .media,
    .claims = &model_types,
};

pub const modality: abi.Modality = .audio;
/// No completeness marker: a pack is its config.json and two safetensors files, written by the converter at once.
pub const required_file = "";

pub const model_types = [_][]const u8{"ema_lightning"};

pub const claims = kit.sdk.mediaClaimsByType(&model_types);

pub fn caps(dir: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    _ = dir;
    out.* = .{ .routes = .{ .speech = true } };
}

/// The acoustic model and the decoder stay resident; a request's activations are a few MB.
pub fn billLoad(dir: *const abi.PackDir, m: *const abi.Machine) callconv(.c) u64 {
    _ = m;
    return dir.fileBytes("model.safetensors") + dir.fileBytes("decoder.safetensors");
}

pub fn billRequest(dir: *const abi.PackDir, m: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
    _ = .{ dir, m, body };
    return 0;
}

// ── tests ──

const testing = std.testing;

/// A pack whose only facts are two file sizes.
const FakePack = struct {
    fn exists(_: ?*anyopaque, _: abi.Str) callconv(.c) bool {
        return false;
    }
    fn read(_: ?*anyopaque, _: abi.Str, _: [*]u8, _: usize, _: *usize) callconv(.c) abi.Verdict {
        return abi.Verdict.refuse(.failed, "no files");
    }
    fn bytes(_: ?*anyopaque, rel: abi.Str) callconv(.c) u64 {
        if (std.mem.eql(u8, rel.slice(), "model.safetensors")) return 22_240_080;
        if (std.mem.eql(u8, rel.slice(), "decoder.safetensors")) return 11_993_644;
        return 0;
    }
    const dir: abi.PackDir = .{ .ctx = null, .exists = exists, .read = read, .safetensors_header = read, .list = read, .file_bytes = bytes };
};

test "ema config: claims ema_lightning by type and nothing else" {
    try testing.expectEqual(abi.Claim.by_type, claims(abi.Str.of("ema_lightning"), &FakePack.dir));
    try testing.expectEqual(abi.Claim.no, claims(abi.Str.of("kokoro"), &FakePack.dir));
    try testing.expectEqual(abi.Claim.no, claims(abi.Str.of(""), &FakePack.dir));
}

test "ema config: one speech route, audio, no completeness marker" {
    var c: abi.MediaCaps = .{};
    caps(&FakePack.dir, &c);
    try testing.expect(c.routes.speech);
    try testing.expect(!c.routes.sound and !c.routes.music);
    try testing.expectEqual(abi.Modality.audio, modality);
    try testing.expectEqualStrings("", required_file);
    try testing.expectEqualStrings("ema", plugin.name);
}

test "ema config: the load bill is both weight files, a request adds nothing measurable" {
    try testing.expectEqual(@as(u64, 22_240_080 + 11_993_644), billLoad(&FakePack.dir, &.{}));
    try testing.expectEqual(@as(u64, 0), billRequest(&FakePack.dir, &.{}, abi.Str.of("{\"input\":\"merhaba\"}")));
}

//! What the pack's files may say, checked before the plugin trusts them. std-only: `config.zig` and `support.zig` call
//! these, and the tests below run without the kit.
//!
//! A pack's `config.json` and safetensors headers are untrusted. A dimension that overflows a `c_int` or a `u32` product
//! wraps in ReleaseFast and slips past a divisibility check, so every size has an upper bound far above any Ergo and the
//! bounds are checked before any arithmetic on them.

const std = @import("std");

/// Upper bounds on `config.json`'s sizes. Amazon-FMR/Ergo (55B): 64 heads, 8 KV heads, head_dim 128, hidden 8192,
/// intermediates 32768 / 4096 / 8192, 256 experts, vocab 262144. Each bound is a power of two well past those, and
/// small enough that the products the loader forms (heads * head_dim, 3 * that, rows * 4 bytes) stay inside `u32`
/// and `c_int`.
pub const max_vocab: u32 = 1 << 22;
pub const max_hidden: u32 = 1 << 16;
pub const max_heads: u32 = 1 << 10;
pub const max_head_dim: u32 = 512;
pub const max_intermediate: u32 = 1 << 20;
pub const max_experts: u32 = 4096;
pub const max_window: u32 = 1 << 24;
pub const max_positions: u32 = 1 << 30;

/// Whether `heads * head_dim` and `(heads + 2 * kv_heads) * head_dim` fit a `c_int` for the bounds above.
pub fn attentionDimsFit(heads: u32, kv_heads: u32, head_dim: u32) bool {
    comptime std.debug.assert((@as(u64, max_heads) + 2 * @as(u64, max_heads)) * max_head_dim <= std.math.maxInt(c_int));
    return heads > 0 and heads <= max_heads and kv_heads > 0 and kv_heads <= max_heads and head_dim > 0 and head_dim <= max_head_dim;
}

/// `f` as an `f32` that is finite, or null: `1e308` is a finite `f64` and `+inf` as an `f32`.
pub fn finiteF32(f: f64) ?f32 {
    if (!std.math.isFinite(f)) return null;
    const x: f32 = @floatCast(f);
    return if (std.math.isFinite(x)) x else null;
}

/// `inv_freq[k] = f32(1.0 / f32(pow(rope_base, 2k / head_dim)))` widened to f64, correctly rounded like
/// `modeling_ergo.py`'s float32 `inv_freq`.
pub fn invFreq(head_dim: u32, rope_base: f64, k: usize) f64 {
    const exp: f64 = @as(f64, @floatFromInt(2 * k)) / @as(f64, @floatFromInt(head_dim));
    const p32: f32 = @floatCast(std.math.pow(f64, rope_base, exp));
    const inv32: f32 = 1.0 / p32;
    return @as(f64, inv32);
}

/// Every `invFreq` of a `head_dim` is finite and positive: a tiny `rope_theta` underflows `pow` in f32 to 0 and `1 / 0`
/// is `inf`, a huge one overflows it to `inf` and `1 / inf` is 0, and `cos(position * inf)` is `nan`.
pub fn invFreqsUsable(head_dim: u32, rope_base: f64) bool {
    for (0..head_dim / 2) |k| {
        const inv = invFreq(head_dim, rope_base, k);
        if (!std.math.isFinite(inv) or inv <= 0) return false;
    }
    return true;
}

pub const QuantKind = enum { none, mxfp4, exl3 };

pub const QuantError = error{
    /// `quantization_config` is present and not an object, or has no string `quant_method`.
    MalformedQuantConfig,
    /// A `quant_method` other than `mxfp4` and `exl3`.
    OtherQuantMethod,
    ExlMissingCodebook,
    ExlOtherCodebook,
    ExlMissingLayout,
    ExlOtherLayout,
};

/// The quantization `config.json`'s `quantization_config` names. Absent or `null`: none. Anything else must be an
/// object with a string `quant_method` of `mxfp4` or `exl3` (`mul1` and `ergoq-1`): a block of another shape is a
/// refusal, never a silent fall back to an unquantized pack.
pub fn quantKind(root: std.json.ObjectMap) QuantError!QuantKind {
    const v = root.get("quantization_config") orelse return .none;
    if (v == .null) return .none;
    if (v != .object) return error.MalformedQuantConfig;
    const qm = v.object.get("quant_method") orelse return error.MalformedQuantConfig;
    if (qm != .string) return error.MalformedQuantConfig;
    if (std.mem.eql(u8, qm.string, "mxfp4")) return .mxfp4;
    if (!std.mem.eql(u8, qm.string, "exl3")) return error.OtherQuantMethod;
    const cb = v.object.get("codebook") orelse return error.ExlMissingCodebook;
    if (cb != .string) return error.ExlMissingCodebook;
    if (!std.mem.eql(u8, cb.string, "mul1")) return error.ExlOtherCodebook;
    const lay = v.object.get("layout") orelse return error.ExlMissingLayout;
    if (lay != .string) return error.ExlMissingLayout;
    if (!std.mem.eql(u8, lay.string, "ergoq-1")) return error.ExlOtherLayout;
    return .exl3;
}

/// A boolean field: absent or `null` is `default`; anything but a boolean is `error.InvalidBool`.
pub fn boolField(obj: std.json.ObjectMap, name: []const u8, default: bool) error{InvalidBool}!bool {
    const v = obj.get(name) orelse return default;
    return switch (v) {
        .null => default,
        .bool => |b| b,
        else => error.InvalidBool,
    };
}

pub const QuantGeom = struct { bits: u32, group_size: u32 };

/// The bits and group size of a quantized dense `[out, in]` weight from the shapes of its packed words, scales and
/// biases: every division is checked, and only the geometries MLX's quantized matmul serves are accepted.
pub fn quantGeometry(wsh: []const c_int, ssh: []const c_int, bsh: ?[]const c_int, in_dim: u32, out_dim: u32) !QuantGeom {
    if (in_dim == 0 or out_dim == 0 or in_dim > max_intermediate or out_dim > max_intermediate) return error.InvalidQuantShape;
    if (wsh.len != 2 or ssh.len != 2) return error.InvalidQuantShape;
    if (wsh[0] != @as(c_int, @intCast(out_dim)) or ssh[0] != @as(c_int, @intCast(out_dim))) return error.InvalidQuantShape;
    if (wsh[1] <= 0 or ssh[1] <= 0) return error.InvalidQuantShape;
    if (bsh) |b| if (!std.mem.eql(c_int, b, ssh)) return error.InvalidQuantShape;
    const groups: u32 = @intCast(ssh[1]);
    if (in_dim % groups != 0) return error.InvalidQuantShape;
    const group_size = in_dim / groups;
    if (group_size != 32 and group_size != 64 and group_size != 128) return error.InvalidQuantShape;
    const packed_bits = @as(u64, @intCast(wsh[1])) * 32;
    if (packed_bits % in_dim != 0) return error.InvalidQuantShape;
    const bits = packed_bits / in_dim;
    switch (bits) {
        2, 3, 4, 5, 6, 8 => {},
        else => return error.InvalidQuantShape,
    }
    return .{ .bits = @intCast(bits), .group_size = group_size };
}

/// A floating dtype: the raw Metal kernels read these tensors as BF16, F16 or F32, so any other dtype would be read as
/// garbage. `dt` is the kit's dtype enum; only its tag names matter here.
pub fn expectFloatDtype(dt: anytype) error{InvalidTensorDtype}!void {
    switch (dt) {
        .bfloat16, .float16, .float32 => {},
        else => return error.InvalidTensorDtype,
    }
}

/// `sh` is exactly `want` and `dt` is floating: the kernels index by the model's dimensions, so a tensor of another
/// shape would be read out of bounds.
pub fn expectFloat(sh: []const c_int, dt: anytype, want: []const c_int) error{ InvalidTensorShape, InvalidTensorDtype }!void {
    if (!std.mem.eql(c_int, sh, want)) return error.InvalidTensorShape;
    try expectFloatDtype(dt);
}

/// A token id the embedding can look up and the `i32` id tensor can hold.
pub fn tokenToI32(tok: u32, vocab: u32) error{InvalidTokenId}!i32 {
    if (tok >= vocab or tok > std.math.maxInt(i32)) return error.InvalidTokenId;
    return @intCast(tok);
}

/// A forward's row count fits a `c_int`.
pub fn rowsFit(rows: usize) bool {
    return rows <= std.math.maxInt(c_int);
}

/// `sh` is exactly `[1, rows, hidden]`: the layers read `rows * hidden` values of the embeddings.
pub fn isRowsHidden(sh: []const c_int, rows: usize, hidden: c_int) bool {
    return sh.len == 3 and sh[0] == 1 and sh[1] >= 0 and @as(usize, @intCast(sh[1])) == rows and sh[2] == hidden;
}

/// An environment variable's value as a `u64`: null when it is empty, an error when it is anything but a plain
/// non-negative integer that fits. A typo must refuse the load, not switch the setting off.
pub fn parseEnvU64(raw: []const u8) error{InvalidEnvValue}!?u64 {
    const s = std.mem.trim(u8, raw, " \t\r\n");
    if (s.len == 0) return null;
    return std.fmt.parseInt(u64, s, 10) catch error.InvalidEnvValue;
}

/// `ERGO_DRAFT_EMBED_BITS`: the draft embedding's quantization, 4 or 8 bits.
pub fn draftEmbedBits(raw: ?u64) !c_int {
    const v = raw orelse return 4;
    return switch (v) {
        4 => 4,
        8 => 8,
        else => error.InvalidDraftEmbedBits,
    };
}

/// `ERGO_CACHE_LIMIT_MB` in bytes, refused when it does not fit.
pub fn cacheLimitBytes(mb: u64) !usize {
    const bytes = std.math.mul(u64, mb, 1024 * 1024) catch return error.InvalidCacheLimit;
    return std.math.cast(usize, bytes) orelse error.InvalidCacheLimit;
}

// ── tests ──

const testing = std.testing;

fn rootOf(a: std.mem.Allocator, js: []const u8) !std.json.ObjectMap {
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, js, .{});
    return v.object;
}

test "untrusted: the attention sizes' products stay inside c_int" {
    try testing.expect(attentionDimsFit(64, 8, 128));
    try testing.expect(!attentionDimsFit(0, 8, 128));
    try testing.expect(!attentionDimsFit(64, 0, 128));
    try testing.expect(!attentionDimsFit(64, 8, 0));
    // 67108864 heads * 64 wrapped u32 to 0 and passed `% 128`
    try testing.expect(!attentionDimsFit(67108864, 67108864, 64));
    try testing.expect(!attentionDimsFit(max_heads + 1, 8, 128));
    try testing.expect(!attentionDimsFit(64, 8, max_head_dim + 1));
    try testing.expect(attentionDimsFit(max_heads, max_heads, max_head_dim));
}

test "untrusted: an f64 that is finite but infinite as f32 is refused" {
    try testing.expectEqual(@as(?f32, 1e-12), finiteF32(1e-12));
    try testing.expectEqual(@as(?f32, null), finiteF32(1e308));
    try testing.expectEqual(@as(?f32, null), finiteF32(-1e308));
    try testing.expectEqual(@as(?f32, null), finiteF32(std.math.inf(f64)));
    try testing.expectEqual(@as(?f32, null), finiteF32(std.math.nan(f64)));
}

test "untrusted: quantization_config is refused unless it names a served quantization" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try testing.expectEqual(QuantKind.none, try quantKind(try rootOf(a, "{}")));
    try testing.expectEqual(QuantKind.none, try quantKind(try rootOf(a, "{\"quantization_config\":null}")));
    try testing.expectEqual(QuantKind.mxfp4, try quantKind(try rootOf(a, "{\"quantization_config\":{\"quant_method\":\"mxfp4\"}}")));
    try testing.expectEqual(QuantKind.exl3, try quantKind(try rootOf(a, "{\"quantization_config\":{\"quant_method\":\"exl3\",\"codebook\":\"mul1\",\"layout\":\"ergoq-1\"}}")));
    // not an object
    try testing.expectError(error.MalformedQuantConfig, quantKind(try rootOf(a, "{\"quantization_config\":\"awq\"}")));
    try testing.expectError(error.MalformedQuantConfig, quantKind(try rootOf(a, "{\"quantization_config\":[]}")));
    try testing.expectError(error.MalformedQuantConfig, quantKind(try rootOf(a, "{\"quantization_config\":false}")));
    // an object without a string quant_method
    try testing.expectError(error.MalformedQuantConfig, quantKind(try rootOf(a, "{\"quantization_config\":{\"bits\":4,\"group_size\":64}}")));
    try testing.expectError(error.MalformedQuantConfig, quantKind(try rootOf(a, "{\"quantization_config\":{\"quant_method\":4}}")));
    try testing.expectError(error.OtherQuantMethod, quantKind(try rootOf(a, "{\"quantization_config\":{\"quant_method\":\"awq\"}}")));
    // exl3 needs its codebook and layout as strings
    try testing.expectError(error.ExlMissingCodebook, quantKind(try rootOf(a, "{\"quantization_config\":{\"quant_method\":\"exl3\"}}")));
    try testing.expectError(error.ExlMissingCodebook, quantKind(try rootOf(a, "{\"quantization_config\":{\"quant_method\":\"exl3\",\"codebook\":1}}")));
    try testing.expectError(error.ExlOtherCodebook, quantKind(try rootOf(a, "{\"quantization_config\":{\"quant_method\":\"exl3\",\"codebook\":\"mcg\",\"layout\":\"ergoq-1\"}}")));
    try testing.expectError(error.ExlMissingLayout, quantKind(try rootOf(a, "{\"quantization_config\":{\"quant_method\":\"exl3\",\"codebook\":\"mul1\"}}")));
    try testing.expectError(error.ExlOtherLayout, quantKind(try rootOf(a, "{\"quantization_config\":{\"quant_method\":\"exl3\",\"codebook\":\"mul1\",\"layout\":\"v2\"}}")));
}

test "untrusted: a boolean field of another type is an error, not its default" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const root = try rootOf(a, "{\"t\":true,\"f\":false,\"n\":null,\"s\":\"false\",\"i\":0}");
    try testing.expectEqual(true, try boolField(root, "t", false));
    try testing.expectEqual(false, try boolField(root, "f", true));
    try testing.expectEqual(true, try boolField(root, "n", true));
    try testing.expectEqual(true, try boolField(root, "missing", true));
    try testing.expectError(error.InvalidBool, boolField(root, "s", false));
    try testing.expectError(error.InvalidBool, boolField(root, "i", false));
}

test "untrusted: a quantized dense weight's geometry is checked before it is divided" {
    // 4-bit, group 64, [out 16, in 128]: 128 weights * 4 bits = 16 words; 2 groups
    const g = try quantGeometry(&.{ 16, 16 }, &.{ 16, 2 }, &.{ 16, 2 }, 128, 16);
    try testing.expectEqual(@as(u32, 4), g.bits);
    try testing.expectEqual(@as(u32, 64), g.group_size);
    // scales [out, 3] for in_dim 64: @divExact(64, 3) panicked
    try testing.expectError(error.InvalidQuantShape, quantGeometry(&.{ 16, 8 }, &.{ 16, 3 }, null, 64, 16));
    // scales with a zero or negative column count
    try testing.expectError(error.InvalidQuantShape, quantGeometry(&.{ 16, 8 }, &.{ 16, 0 }, null, 64, 16));
    try testing.expectError(error.InvalidQuantShape, quantGeometry(&.{ 16, 8 }, &.{ 16, -2 }, null, 64, 16));
    // words with a column count whose bits are not an integer or not served
    try testing.expectError(error.InvalidQuantShape, quantGeometry(&.{ 16, 7 }, &.{ 16, 2 }, null, 128, 16));
    try testing.expectError(error.InvalidQuantShape, quantGeometry(&.{ 16, 0 }, &.{ 16, 2 }, null, 128, 16));
    try testing.expectError(error.InvalidQuantShape, quantGeometry(&.{ 16, 1 << 30 }, &.{ 16, 2 }, null, 128, 16));
    // rows other than out_dim, a 3-D weight, biases that do not match the scales
    try testing.expectError(error.InvalidQuantShape, quantGeometry(&.{ 15, 16 }, &.{ 16, 2 }, null, 128, 16));
    try testing.expectError(error.InvalidQuantShape, quantGeometry(&.{ 16, 16 }, &.{ 15, 2 }, null, 128, 16));
    try testing.expectError(error.InvalidQuantShape, quantGeometry(&.{ 1, 16, 16 }, &.{ 16, 2 }, null, 128, 16));
    try testing.expectError(error.InvalidQuantShape, quantGeometry(&.{ 16, 16 }, &.{ 16, 2 }, &.{ 16, 3 }, 128, 16));
    // a group size MLX does not serve
    try testing.expectError(error.InvalidQuantShape, quantGeometry(&.{ 16, 16 }, &.{ 16, 8 }, null, 128, 16));
}

test "untrusted: the draft embedding's bits and the cache limit are bounded" {
    try testing.expectEqual(@as(c_int, 4), try draftEmbedBits(null));
    try testing.expectEqual(@as(c_int, 8), try draftEmbedBits(8));
    try testing.expectError(error.InvalidDraftEmbedBits, draftEmbedBits(0));
    try testing.expectError(error.InvalidDraftEmbedBits, draftEmbedBits(3));
    try testing.expectError(error.InvalidDraftEmbedBits, draftEmbedBits(1 << 40));
    try testing.expectEqual(@as(usize, 256 * 1024 * 1024), try cacheLimitBytes(256));
    try testing.expectError(error.InvalidCacheLimit, cacheLimitBytes(std.math.maxInt(u64)));
    try testing.expectError(error.InvalidCacheLimit, cacheLimitBytes(1 << 50));
}

test "untrusted: an environment u64 that is set but invalid, negative or too large is an error, not unset" {
    try testing.expectEqual(@as(?u64, null), try parseEnvU64(""));
    try testing.expectEqual(@as(?u64, null), try parseEnvU64(" \t\n"));
    try testing.expectEqual(@as(?u64, 256), try parseEnvU64("256"));
    try testing.expectEqual(@as(?u64, 4), try parseEnvU64(" 4\n"));
    try testing.expectEqual(@as(?u64, std.math.maxInt(u64)), try parseEnvU64("18446744073709551615"));
    try testing.expectError(error.InvalidEnvValue, parseEnvU64("18446744073709551616"));
    try testing.expectError(error.InvalidEnvValue, parseEnvU64("-4"));
    try testing.expectError(error.InvalidEnvValue, parseEnvU64("abc"));
    try testing.expectError(error.InvalidEnvValue, parseEnvU64("4MB"));
    try testing.expectError(error.InvalidEnvValue, parseEnvU64("0x10"));
    try testing.expectError(error.InvalidEnvValue, parseEnvU64("1e3"));
    try testing.expectError(error.InvalidCacheLimit, cacheLimitBytes((try parseEnvU64("18446744073709551615")).?));
}

test "untrusted: a rope_theta whose inverse frequencies leave f32 is not usable" {
    try testing.expect(invFreqsUsable(128, 1_000_000.0));
    try testing.expect(invFreqsUsable(128, 10_000.0));
    try testing.expect(invFreqsUsable(16, 1.0));
    // pow underflows f32 to 0 and 1 / 0 is inf
    try testing.expect(!std.math.isFinite(invFreq(128, 1e-100, 63)));
    try testing.expect(!invFreqsUsable(128, 1e-100));
    try testing.expect(!invFreqsUsable(16, 1e-100));
    // pow overflows f32 to inf and 1 / inf is 0
    try testing.expect(!invFreqsUsable(128, 1e300));
    try testing.expectEqual(@as(f64, 1.0), invFreq(128, 1_000_000.0, 0));
}

test "untrusted: a token past the vocabulary or the i32 range, an oversized row count or a wrong embeds shape is refused" {
    try testing.expectEqual(@as(i32, 0), try tokenToI32(0, 64));
    try testing.expectEqual(@as(i32, 63), try tokenToI32(63, 64));
    try testing.expectError(error.InvalidTokenId, tokenToI32(64, 64));
    try testing.expectError(error.InvalidTokenId, tokenToI32(0x80000000, std.math.maxInt(u32)));
    try testing.expectError(error.InvalidTokenId, tokenToI32(std.math.maxInt(u32), std.math.maxInt(u32)));
    try testing.expectEqual(@as(i32, std.math.maxInt(i32)), try tokenToI32(std.math.maxInt(i32), std.math.maxInt(u32)));

    try testing.expect(rowsFit(1));
    try testing.expect(rowsFit(std.math.maxInt(c_int)));
    try testing.expect(!rowsFit(@as(usize, std.math.maxInt(c_int)) + 1));
    try testing.expect(!rowsFit(std.math.maxInt(u32)));

    try testing.expect(isRowsHidden(&.{ 1, 9, 64 }, 9, 64));
    try testing.expect(!isRowsHidden(&.{ 1, 1, 64 }, 9, 64));
    try testing.expect(!isRowsHidden(&.{ 1, 9, 32 }, 9, 64));
    try testing.expect(!isRowsHidden(&.{ 2, 9, 64 }, 9, 64));
    try testing.expect(!isRowsHidden(&.{ 9, 64 }, 9, 64));
    try testing.expect(!isRowsHidden(&.{ 1, 1, 9, 64 }, 9, 64));
    try testing.expect(!isRowsHidden(&.{ 1, 9, 64, 1 }, 9, 64));
    try testing.expect(!isRowsHidden(&.{ 1, -1, 64 }, 9, 64));
    try testing.expect(!isRowsHidden(&.{}, 9, 64));
}

test "untrusted: a residual scale is exactly [hidden] and floating" {
    const Dtype = enum { bfloat16, float16, float32, uint8, uint16, int16 };
    const hidden: c_int = 64;
    try expectFloat(&.{hidden}, Dtype.bfloat16, &.{hidden});
    try expectFloat(&.{hidden}, Dtype.float16, &.{hidden});
    try expectFloat(&.{hidden}, Dtype.float32, &.{hidden});
    // as many elements as hidden, in another shape
    try testing.expectError(error.InvalidTensorShape, expectFloat(&.{ hidden, 1 }, Dtype.float32, &.{hidden}));
    try testing.expectError(error.InvalidTensorShape, expectFloat(&.{ hidden, 1, 1 }, Dtype.float32, &.{hidden}));
    try testing.expectError(error.InvalidTensorShape, expectFloat(&.{ 1, 1, 1, hidden }, Dtype.float32, &.{hidden}));
    try testing.expectError(error.InvalidTensorShape, expectFloat(&.{ 1, hidden }, Dtype.float32, &.{hidden}));
    try testing.expectError(error.InvalidTensorShape, expectFloat(&.{hidden + 1}, Dtype.float32, &.{hidden}));
    try testing.expectError(error.InvalidTensorShape, expectFloat(&.{}, Dtype.float32, &.{hidden}));
    // the right shape, not a float
    try testing.expectError(error.InvalidTensorDtype, expectFloat(&.{hidden}, Dtype.uint8, &.{hidden}));
    try testing.expectError(error.InvalidTensorDtype, expectFloat(&.{hidden}, Dtype.uint16, &.{hidden}));
    try testing.expectError(error.InvalidTensorDtype, expectFloatDtype(Dtype.int16));
    try expectFloatDtype(Dtype.bfloat16);
}

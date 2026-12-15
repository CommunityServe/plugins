//! HINT4XL Engram table rows (L4G16M8-B256F, no rotation): one 256-value Engram row in one 148-byte record, written
//! by scripts/dsv41_nvfp4_pack.py --engram-hint4xl. The row format of qwen4_hint8's n-gram table (ple_table.zig
//! `hint4xl_g16m8_b128f`, TurboNAX tools/quantize/quantize_ple_ngram.py --format hint4xl) at 256 values:
//!   bytes   0..127  codes: value k in byte k / 2, even k in the low nibble
//!   bytes 128..143  selectors, one u8 a group: byte 128 + g is the table row of values 16g..16g+15
//!   bytes 144..147  scale s, f32 little-endian
//!   value k = bf16_rne(f32(s) * f32(TABLE[selector of k / 16][code k]))
//! TABLE is TurboNAX's 256-row HINT4_LUT_G16_M8 (g16-m8-v1, the HINT4XL experts' table), taken from the pinned
//! TurboNAX module, not copied. TurboNAX ships the table and its GPU kernels but no host row decoder; the decode below
//! is qwen4_hint8's (`decodeGroup`), at 16 groups.

const std = @import("std");
const tnx = @import("turbonax");

pub const width: usize = 256;
pub const groups: usize = width / 16;
pub const row_bytes: usize = width / 2 + groups + 4;
pub const lut = &tnx.hint4l.moe.HINT4_LUT_G16_M8;
/// sha256 of the table's bytes (TurboNAX tools/quantize/hint_spec.py LUT_TABLE_SHA256, g16-m8-v1).
pub const lut_sha256 = "5cce5a5b38e18face23b78ce6d3c4cdc6789b6e736924a7b72293bfc9fdccafc";

/// The format and table a pack states for its rows (the shard's `__metadata__`, dsv41_nvfp4_pack.py H4XL_META).
pub const format = "L4G16M8-B256F";

/// A table shard's metadata checked against what `decodeRow` and the GPU decode read: this format, this table (by
/// its sha256) and no rotation. Each mismatch refused by name; a shard that states none is refused too.
pub fn checkMeta(meta: ?std.json.Value) !void {
    const m = meta orelse return error.EngramHint4xlMetaMissing;
    if (m != .object) return error.EngramHint4xlMetaMissing;
    const want = [_]struct { []const u8, []const u8, anyerror }{
        .{ "engram_embed_format", format, error.EngramHint4xlFormat },
        .{ "engram_embed_lut_sha256", lut_sha256, error.EngramHint4xlLut },
        .{ "engram_embed_rotation", "none", error.EngramHint4xlRotation },
    };
    for (want) |w| {
        const v = m.object.get(w[0]) orelse return error.EngramHint4xlMetaMissing;
        if (v != .string or !std.mem.eql(u8, v.string, w[1])) return w[2];
    }
}

/// The GPU's decode of the same rows, for the Engram kernels' `#if H4XL` loads (decode/engram_kv.zig): TurboNAX's
/// Metal table and its G16-M8 group decode (`decode_hint4_g16_m8_f32_16`), then the row's scale and one bf16
/// rounding, as `decodeRow`. The values come out as bfloat, so every kernel reads the rounded values. Rows sit 148
/// bytes apart (4-aligned only), so the codes are read as 32-bit words.
pub const metal_header = tnx.hint4l.moe.LUT_HEADER ++ "\n" ++ std.fmt.comptimePrint(
    \\// HINT4XL (L4G16M8-B256F): values p .. p + 15 (p a multiple of 16) of the {d}-byte row at `rec` into `v`.
    \\inline void dsv41_h4xl_16(const device uchar* rec, int p, thread bfloat* v) {{
    \\  const device uint* cw = (const device uint*)(rec + p / 2);
    \\  float4 q[4];
    \\  decode_hint4_g16_m8_f32_16(uint2(cw[0], cw[1]), rec[{d} + p / 16], q[0], q[1], q[2], q[3]);
    \\  const float s = *(const device float*)(rec + {d});
    \\  for (int i = 0; i < 4; ++i)
    \\    for (int j = 0; j < 4; ++j) v[4 * i + j] = bfloat(s * q[i][j]);
    \\}}
    \\
, .{ row_bytes, width / 2, row_bytes - 4 });

/// IEEE f32 -> bf16 bits, round to nearest even (TurboNAX formats/common.py bf16_round).
pub inline fn bf16Rne(v: f32) u16 {
    const u: u32 = @bitCast(v);
    return @intCast((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

/// One stored row into `dst`: each value as f32 (a bf16 value, exact in f32).
pub fn decodeRow(src: *const [row_bytes]u8, dst: *[width]f32) void {
    const scale: f32 = @bitCast(std.mem.readInt(u32, src[row_bytes - 4 ..][0..4], .little));
    for (0..groups) |g| {
        const row = &lut[src[width / 2 + g]];
        var vals: [16]f32 = undefined;
        for (row, &vals) |l, *v| v.* = @bitCast(@as(u32, bf16Rne(scale * @as(f32, @floatFromInt(l)))) << 16);
        for (0..8) |b| {
            const c = src[g * 8 + b];
            dst[g * 16 + 2 * b] = vals[c & 15];
            dst[g * 16 + 2 * b + 1] = vals[c >> 4];
        }
    }
}

/// `n` stored rows of `src` into `dst` (`n * width` f32), `chunk` rows at a time, each chunk by `run(ctx, i)` where the
/// caller's pool runs it (`decodeChunk`).
pub const Rows = struct {
    src: []const u8,
    dst: []f32,
    n: usize,
    pub const chunk: usize = 256;

    pub fn chunks(self: *const Rows) usize {
        return (self.n + chunk - 1) / chunk;
    }

    pub fn decodeChunk(ctx: *const anyopaque, i: usize) void {
        const self: *const Rows = @ptrCast(@alignCast(ctx));
        const lo = i * chunk;
        for (lo..@min(self.n, lo + chunk)) |r| decodeRow(self.src[r * row_bytes ..][0..row_bytes], self.dst[r * width ..][0..width]);
    }
};

// ── tests ──

const testing = std.testing;

test "nvfp4_ds41 engram hint4xl: the table is TurboNAX's g16-m8-v1 (256 rows of 16)" {
    var d: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.asBytes(lut), &d, .{});
    try testing.expectEqualStrings(lut_sha256, &std.fmt.bytesToHex(d, .lower));
    try testing.expectEqual(@as(usize, 148), row_bytes);
}

/// A row whose group g reads table row `sel(g)`, code k of each group being k, at scale `s`.
fn rowOf(s: f32, sel: *const [groups]u8) [row_bytes]u8 {
    var r: [row_bytes]u8 = undefined;
    for (0..groups) |g| for (0..8) |b| {
        r[g * 8 + b] = @intCast((2 * b) | ((2 * b + 1) << 4));
    };
    @memcpy(r[width / 2 ..][0..groups], sel);
    std.mem.writeInt(u32, r[row_bytes - 4 ..][0..4], @bitCast(s), .little);
    return r;
}

test "nvfp4_ds41 engram hint4xl: each group reads its own selector's table row, codes low nibble first, scale from the last 4 bytes" {
    var sel: [groups]u8 = undefined;
    for (&sel, 0..) |*x, g| x.* = @intCast((g * 17 + 3) % 256); // 16 distinct rows, the last group's included
    sel[groups - 1] = 255;
    var out: [width]f32 = undefined;
    var r = rowOf(1.0, &sel);
    decodeRow(&r, &out);
    for (0..groups) |g| for (0..16) |k| try testing.expectEqual(@as(f32, @floatFromInt(lut[sel[g]][k])), out[g * 16 + k]);
    // Scale 2^-3: every level times 2^-3, exact.
    r = rowOf(0.125, &sel);
    decodeRow(&r, &out);
    for (0..groups) |g| for (0..16) |k| try testing.expectEqual(@as(f32, @floatFromInt(lut[sel[g]][k])) * 0.125, out[g * 16 + k]);
    // Swapping a code byte's nibbles swaps the pair.
    r[0] = 0x10;
    decodeRow(&r, &out);
    try testing.expectEqual(@as(f32, @floatFromInt(lut[sel[0]][0])) * 0.125, out[0]);
    try testing.expectEqual(@as(f32, @floatFromInt(lut[sel[0]][1])) * 0.125, out[1]);
}

test "nvfp4_ds41 engram hint4xl: each value is s x level rounded to bf16, ties to even" {
    // A level that is a power of two, so s x level hits each rounding case exactly.
    var at: ?struct { row: u8, code: u4, l: f32 } = null;
    outer: for (lut, 0..) |row, ri| for (row, 0..) |l, ci| {
        const a = @abs(@as(i32, l));
        if (a >= 2 and a & (a - 1) == 0) {
            at = .{ .row = @intCast(ri), .code = @intCast(ci), .l = @floatFromInt(l) };
            break :outer;
        }
    };
    const p = at orelse return error.NoPowerOfTwoLevel;
    const sign: f32 = if (p.l < 0) -1 else 1;
    const cases = [_]struct { prod: f32, want: f32 }{
        .{ .prod = 1.0 + 0x1p-8, .want = 1.0 }, // halfway, 1.0's last bit even: down
        .{ .prod = 1.0 + 3 * 0x1p-8, .want = 1.0 + 0x1p-6 }, // halfway, 1+2^-7's last bit odd: up
        .{ .prod = 1.0 + 0x1p-8 + 0x1p-20, .want = 1.0 + 0x1p-7 }, // just past halfway: up
        .{ .prod = 1.0 + 0x1p-8 - 0x1p-20, .want = 1.0 }, // just under: down
    };
    for (cases) |cs| {
        const sel: [groups]u8 = @splat(p.row);
        const r = rowOf(cs.prod / @abs(p.l), &sel);
        var out: [width]f32 = undefined;
        decodeRow(&r, &out);
        try testing.expectEqual(sign * cs.want, out[p.code]);
        try testing.expectEqual(sign * cs.want, out[(groups - 1) * 16 + p.code]);
    }
}

test "nvfp4_ds41 engram hint4xl: rows decoded chunk by chunk equal rows decoded one at a time" {
    const n = Rows.chunk * 2 + 37;
    const src = try testing.allocator.alloc(u8, n * row_bytes);
    defer testing.allocator.free(src);
    var prng = std.Random.DefaultPrng.init(7);
    prng.random().bytes(src);
    for (0..n) |r| std.mem.writeInt(u32, src[r * row_bytes + row_bytes - 4 ..][0..4], @bitCast(@as(f32, 0.01) * @as(f32, @floatFromInt(r + 1))), .little);
    const a = try testing.allocator.alloc(f32, n * width);
    defer testing.allocator.free(a);
    const rows: Rows = .{ .src = src, .dst = a, .n = n };
    for (0..rows.chunks()) |i| Rows.decodeChunk(&rows, i);
    var one: [width]f32 = undefined;
    for (0..n) |r| {
        decodeRow(src[r * row_bytes ..][0..row_bytes], &one);
        try testing.expectEqualSlices(f32, &one, a[r * width ..][0..width]);
    }
}

test "nvfp4_ds41 engram hint4xl: a shard's metadata opens only when it states this format, this table and no rotation; each mismatch and a missing field refused by name" {
    const a = testing.allocator;
    const good =
        \\{"engram_embed_quant": "HINT4XL", "engram_embed_format": "L4G16M8-B256F", "engram_embed_lut": "g16-m8-v1",
        \\ "engram_embed_lut_sha256": "5cce5a5b38e18face23b78ce6d3c4cdc6789b6e736924a7b72293bfc9fdccafc", "engram_embed_rotation": "none"}
    ;
    const cases = [_]struct { []const u8, ?anyerror }{
        .{ good, null },
        .{ "{\"engram_embed_format\": \"L4G16-B256F\", \"engram_embed_lut_sha256\": \"" ++ lut_sha256 ++ "\", \"engram_embed_rotation\": \"none\"}", error.EngramHint4xlFormat },
        // The g16-m8 table with its last byte changed (TurboNAX's other tables hash otherwise too).
        .{ "{\"engram_embed_format\": \"L4G16M8-B256F\", \"engram_embed_lut_sha256\": \"" ++ lut_sha256[0..63] ++ "d\", \"engram_embed_rotation\": \"none\"}", error.EngramHint4xlLut },
        .{ "{\"engram_embed_format\": \"L4G16M8-B256F\", \"engram_embed_lut_sha256\": \"" ++ lut_sha256 ++ "\", \"engram_embed_rotation\": \"fwht256\"}", error.EngramHint4xlRotation },
        .{ "{\"engram_embed_format\": \"L4G16M8-B256F\", \"engram_embed_rotation\": \"none\"}", error.EngramHint4xlMetaMissing },
        .{ "{\"engram_embed_format\": 4, \"engram_embed_lut_sha256\": \"" ++ lut_sha256 ++ "\", \"engram_embed_rotation\": \"none\"}", error.EngramHint4xlFormat },
        .{ "[]", error.EngramHint4xlMetaMissing },
    };
    for (cases) |c| {
        const v = try std.json.parseFromSlice(std.json.Value, a, c[0], .{});
        defer v.deinit();
        if (c[1]) |want| try testing.expectError(want, checkMeta(v.value)) else try checkMeta(v.value);
    }
    try testing.expectError(error.EngramHint4xlMetaMissing, checkMeta(null));
}

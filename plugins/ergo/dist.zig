//! Ergo's distribution hooks, MLX-free: which checkpoint tensors a pipeline rank keeps, what a rank's weights bill, and
//! how the layers split across hosts.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const config = @import("config.zig");

/// Filters checkpoint tensors for pipeline-parallel spans and drops EXL3 `.mul1` marker scalars.
pub fn keepKey(p: *const abi.Parsed, key_str: abi.Str) callconv(.c) bool {
    const c = config.of(p);
    const key = key_str.slice();
    if (c.is_exl3 and std.mem.endsWith(u8, key, ".mul1")) return false;
    if (!c.has_span) return true;
    if (std.mem.startsWith(u8, key, "layers.")) {
        const rest = key["layers.".len..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return false;
        const layer_idx = std.fmt.parseInt(u32, rest[0..dot], 10) catch return false;
        return layer_idx >= c.span_start and layer_idx < c.span_end;
    }
    if (!c.isFirstRank()) return false;
    return std.mem.eql(u8, key, "tok_embeddings.weight") or
        std.mem.eql(u8, key, "norm.weight") or
        std.mem.eql(u8, key, "output.weight") or
        (c.is_exl3 and std.mem.startsWith(u8, key, "output."));
}

/// Bills rank 0's extra LM head memory (FP32 head on MXFP4, or Q4 affine draft head on EXL3) and scales layer bytes across spans.
pub fn residentBytes(p: *const abi.Parsed, _: abi.Str, _: abi.Str, shards: u64, out: *u64) callconv(.c) abi.Verdict {
    const c = config.of(p);
    const vh: u64 = @as(u64, c.vocab_size) * @as(u64, c.hidden_size);
    const head_extra: u64 = if (c.is_exl3) (vh * 9) / 16 else vh * 2;
    if (!c.has_span) {
        out.* = shards +| head_extra;
        return .ok;
    }
    const embed_head_disk: u64 = if (c.is_exl3) vh * 4 + (vh * 3) / 4 else vh * 6;
    const layers_disk: u64 = if (shards > embed_head_disk) shards - embed_head_disk else shards;
    const local_layers: u64 = @intCast(@as(u128, layers_disk) * c.localLayers() / c.total_layers);
    out.* = if (c.isFirstRank())
        local_layers +| (if (shards > embed_head_disk) embed_head_disk else 0) +| head_extra
    else
        local_layers;
    return .ok;
}

pub fn distPlan(p: *const abi.Parsed, hosts: u32, out: [*]abi.LayerSpan, cap: u32) callconv(.c) u32 {
    const c = config.of(p);
    const total = c.total_layers;
    if (hosts == 0 or hosts > total or hosts > cap) return 0;
    const base = total / hosts;
    const rem = total % hosts;
    var cursor: u32 = 0;
    for (0..hosts) |i| {
        const count: u32 = base + @as(u32, if (i < rem) 1 else 0);
        out[i] = .{ .first = cursor, .count = count };
        cursor += count;
    }
    return hosts;
}

// ── MLX-free unit tests ──

const testing = std.testing;
const fixture = kit.sdk.fixture;

fn parsedWith(span: ?abi.LayerSpan, js: []const u8, p: *abi.Parsed) !void {
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = js }} };
    const dir = mem.packDir();
    if (span) |sp| {
        try testing.expect(config.parse(&dir, abi.Str.of(js), .{}, &sp, true, p).isOk());
    } else {
        try testing.expect(config.parse(&dir, abi.Str.of(js), .{}, null, true, p).isOk());
    }
}

const mxfp4_cfg = config.ergo_55b;
const exl3_cfg =
    \\{"model_type":"ergo","vocab_size":512,"hidden_size":256,"num_hidden_layers":8,"num_dense_blocks":1,
    \\ "first_dense_intermediate_size":512,"moe_intermediate_size":256,"shared_intermediate_size":256,
    \\ "num_attention_heads":4,"num_key_value_heads":4,"head_dim":64,"local_attention_window":4,
    \\ "global_attention_every_n_layers":4,"num_experts":8,"num_experts_per_tok":2,
    \\ "quantization_config":{"quant_method":"exl3","codebook":"mul1","layout":"ergoq-1"}}
;

fn keep(p: *const abi.Parsed, key: []const u8) bool {
    return keepKey(p, abi.Str.of(key));
}

test "ergo dist: keepKey without a span keeps every tensor, and EXL3 drops its mul1 markers" {
    var p: abi.Parsed = .{};
    try parsedWith(null, mxfp4_cfg, &p);
    defer config.freeParsed(&p);
    try testing.expect(keep(&p, "layers.63.attention.wqkv.weight"));
    try testing.expect(keep(&p, "tok_embeddings.weight"));
    try testing.expect(keep(&p, "layers.0.feed_forward.up_proj.mul1"));

    var e: abi.Parsed = .{};
    try parsedWith(null, exl3_cfg, &e);
    defer config.freeParsed(&e);
    try testing.expect(!keep(&e, "layers.0.attention.wqkv.mul1"));
    try testing.expect(keep(&e, "layers.0.attention.wqkv.trellis"));
}

test "ergo dist: keepKey on a span keeps its layers, and only the first rank keeps the embedding, norm and head" {
    var mid: abi.Parsed = .{};
    try parsedWith(.{ .first = 20, .count = 22 }, mxfp4_cfg, &mid);
    defer config.freeParsed(&mid);
    try testing.expect(keep(&mid, "layers.20.attention.wqkv.weight"));
    try testing.expect(keep(&mid, "layers.41.ffn_norm.weight"));
    try testing.expect(!keep(&mid, "layers.19.attention.wqkv.weight"));
    try testing.expect(!keep(&mid, "layers.42.attention.wqkv.weight"));
    try testing.expect(!keep(&mid, "layers.x.attention.wqkv.weight"));
    try testing.expect(!keep(&mid, "layers.20"));
    try testing.expect(!keep(&mid, "tok_embeddings.weight"));
    try testing.expect(!keep(&mid, "norm.weight"));
    try testing.expect(!keep(&mid, "output.weight"));

    var first: abi.Parsed = .{};
    try parsedWith(.{ .first = 0, .count = 20 }, mxfp4_cfg, &first);
    defer config.freeParsed(&first);
    try testing.expect(keep(&first, "tok_embeddings.weight"));
    try testing.expect(keep(&first, "norm.weight"));
    try testing.expect(keep(&first, "output.weight"));
    try testing.expect(!keep(&first, "output.trellis"));
    try testing.expect(!keep(&first, "something.else"));
    try testing.expect(keep(&first, "layers.19.ffn_norm.weight"));
    try testing.expect(!keep(&first, "layers.20.ffn_norm.weight"));

    var e: abi.Parsed = .{};
    try parsedWith(.{ .first = 0, .count = 4 }, exl3_cfg, &e);
    defer config.freeParsed(&e);
    try testing.expect(keep(&e, "output.trellis"));
    try testing.expect(keep(&e, "output.suh"));
    try testing.expect(!keep(&e, "layers.2.attention.wqkv.mul1"));
    var e2: abi.Parsed = .{};
    try parsedWith(.{ .first = 4, .count = 4 }, exl3_cfg, &e2);
    defer config.freeParsed(&e2);
    try testing.expect(!keep(&e2, "output.trellis"));
}

fn resident(p: *const abi.Parsed, shards: u64) !u64 {
    var out: u64 = 0;
    try testing.expect(residentBytes(p, .{}, .{}, shards, &out).isOk());
    return out;
}

test "ergo dist: residentBytes bills the head beside an unspanned pack, and a span its share of the layers" {
    const vh: u64 = 262144 * 8192;
    var whole: abi.Parsed = .{};
    try parsedWith(null, mxfp4_cfg, &whole);
    defer config.freeParsed(&whole);
    // the FP32 head: 2 * vocab * hidden bytes beside the shards
    try testing.expectEqual(@as(u64, 1000) + vh * 2, try resident(&whole, 1000));

    const disk = vh * 6;
    const layers_disk: u64 = 64_000;
    var first: abi.Parsed = .{};
    try parsedWith(.{ .first = 0, .count = 32 }, mxfp4_cfg, &first);
    defer config.freeParsed(&first);
    // first rank: half the layers, the embedding and head on disk, and the FP32 head
    try testing.expectEqual(@as(u64, 32_000) + disk + vh * 2, try resident(&first, layers_disk + disk));
    var rest: abi.Parsed = .{};
    try parsedWith(.{ .first = 32, .count = 32 }, mxfp4_cfg, &rest);
    defer config.freeParsed(&rest);
    try testing.expectEqual(@as(u64, 32_000), try resident(&rest, layers_disk + disk));
    // shards smaller than the embedding and head: all of it is layers
    try testing.expectEqual(@as(u64, 500) + vh * 2, try resident(&first, 1000));

    var e: abi.Parsed = .{};
    try parsedWith(null, exl3_cfg, &e);
    defer config.freeParsed(&e);
    try testing.expectEqual(@as(u64, 7) + (512 * 256 * 9) / 16, try resident(&e, 7));
    // a spanned EXL3 first rank: half the layers, the embedding and head on disk (4.75 bytes per weight), the Q4 draft head
    const e_vh: u64 = 512 * 256;
    const e_disk = e_vh * 4 + (e_vh * 3) / 4;
    var e_first: abi.Parsed = .{};
    try parsedWith(.{ .first = 0, .count = 4 }, exl3_cfg, &e_first);
    defer config.freeParsed(&e_first);
    try testing.expectEqual(@as(u64, 4000) + e_disk + (e_vh * 9) / 16, try resident(&e_first, 8000 + e_disk));
    // the sum saturates
    try testing.expectEqual(@as(u64, std.math.maxInt(u64)), try resident(&whole, std.math.maxInt(u64)));
}

test "ergo dist: distPlan splits the layers into contiguous spans, the remainder on the first hosts" {
    var p: abi.Parsed = .{};
    try parsedWith(null, mxfp4_cfg, &p);
    defer config.freeParsed(&p);
    var out: [8]abi.LayerSpan = undefined;
    try testing.expectEqual(@as(u32, 3), distPlan(&p, 3, &out, out.len));
    try testing.expectEqual(abi.LayerSpan{ .first = 0, .count = 22 }, out[0]);
    try testing.expectEqual(abi.LayerSpan{ .first = 22, .count = 21 }, out[1]);
    try testing.expectEqual(abi.LayerSpan{ .first = 43, .count = 21 }, out[2]);
    try testing.expectEqual(@as(u32, 1), distPlan(&p, 1, &out, out.len));
    try testing.expectEqual(abi.LayerSpan{ .first = 0, .count = 64 }, out[0]);
    try testing.expectEqual(@as(u32, 0), distPlan(&p, 0, &out, out.len));
    try testing.expectEqual(@as(u32, 0), distPlan(&p, 65, &out, 128));
    try testing.expectEqual(@as(u32, 0), distPlan(&p, 4, &out, 3));
    try testing.expectEqual(@as(u32, 4), distPlan(&p, 4, &out, 4));
}

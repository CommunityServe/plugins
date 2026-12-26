//! DeepSeek-V4.1's memory bill: its compressed caches per token, the keys a prefill query reads, and the prompt
//! pass's working set (`dsv41_mod.prefillBytes`).
//! copied_from: mlx-serve src/plugins/deepseek_v41/bill.zig at 60ae12c3 (trimmed).

const std = @import("std");
const abi = @import("mlx_serve").abi.plugin;
const cfg_mod = @import("config.zig");
const dsv41_mod = @import("deepseek_v41.zig");

const PREFILL_RUNTIME_FLOOR_BYTES = @import("mlx_serve").bill.prefill.PREFILL_RUNTIME_FLOOR_BYTES;

/// The ranks of every load: the plugin refuses any other tensor group.
const ranks = 2;

/// A prompt pass's working set (`dsv41_mod.prefillBytes`) on one rank of the pack `whole` describes. A step may hold a
/// whole prompt, which the plugin reads in chunks of its own.
pub fn prefillAt(whole: *const cfg_mod.Config, seq: u64, chunk: u64) u64 {
    const c = dsv41_mod.rankConfig(whole, ranks);
    return dsv41_mod.prefillBytes(&c, kvPerToken(&c), seq, @min(chunk, dsv41_mod.prompt_chunk), PREFILL_RUNTIME_FLOOR_BYTES);
}

/// The plugin cuts a prompt itself (`dsv41_mod.chunkEnd`), whatever the launch asks for. Without these the host bills a
/// prompt it hands over whole as one chunk, by the in-tree model's formula.
pub const passes: abi.PassHooks = .{ .widest = &widest, .chunk = &chunkRows };

fn widest(p: *const abi.Parsed, budget: u64, context: u64, explicit: u32, ladder: u32) callconv(.c) u32 {
    _ = .{ p, budget, context, explicit, ladder };
    return dsv41_mod.prompt_chunk;
}

fn chunkRows(p: *const abi.Parsed, rows: u64, pinned: u32) callconv(.c) u32 {
    _ = .{ p, pinned };
    return @intCast(@min(rows, dsv41_mod.prompt_chunk));
}

/// The table's `bill`: only the KV sources' compressed latents and index keys grow per token (bf16); the windows
/// are a fixed ring per slot inside the module's state.
pub fn bill(p: *const abi.Parsed, shape: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    _ = shape;
    out.* = .{ .kv_per_token = kvPerToken(cfg_mod.of(p)), .prefill_attn_keys = &attnKeys, .prefill_bytes = &prefillBytes };
}

pub fn kvPerToken(c: *const cfg_mod.Config) u64 {
    var sum: u64 = 0;
    for (0..c.num_hidden_layers) |l| {
        const r: u64 = c.dsv4_compress_ratios[l];
        if (r == 0 or (c.dsv41_kv_sources >> @intCast(l)) & 1 == 0) continue;
        sum += c.head_dim / r;
        if ((c.dsv41_index_sources >> @intCast(l)) & 1 != 0) sum += c.dsv4_index_head_dim / r;
    }
    return sum * 2;
}

/// Every layer reads its window plus the indexer's top-k compressed entries, plus the sink.
fn attnKeys(p: *const abi.Parsed, seq: u64) callconv(.c) u64 {
    const c = cfg_mod.of(p);
    return @min(seq, @as(u64, c.sliding_window) + c.dsv4_index_topk + 1);
}

fn prefillBytes(p: *const abi.Parsed, seq: u64, chunk: u32, kv_bits: u8, warm: u64) callconv(.c) u64 {
    _ = kv_bits;
    _ = warm;
    return prefillAt(cfg_mod.of(p), seq, chunk);
}

/// The release's text model as a whole pack's config.json gives it.
const whole_pack =
    \\{"model_type": "deepseek_v41", "text_config": {"model_type": "deepseek_v41_text", "vocab_size": 129280, "hidden_size": 5120,
    \\  "moe_intermediate_size": 2304, "num_hidden_layers": 40, "num_attention_heads": 64, "num_key_value_heads": 1, "head_dim": 512,
    \\  "qk_rope_head_dim": 64, "q_lora_rank": 1280, "o_lora_rank": 1024, "o_groups": 8, "n_routed_experts": 384, "num_experts_per_tok": 6,
    \\  "sliding_window": 128, "compress_ratios": [0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    \\  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0], "kv_source_layer_ids": [2, 8, 14, 20],
    \\  "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36], "index_n_heads": 32, "index_head_dim": 128, "index_topk": 512,
    \\  "candidate_source_layer_id": 20, "candidate_topk_blocks": 2048, "candidate_block_size": 8, "hc_mult": 4,
    \\  "num_nextn_predict_layers": 3, "dspark_block_size": 5, "dspark_target_layer_ids": [37, 38, 39]}}
;

test "dsv41_tp bill: the host's bill of a whole pack is one rank's, a prompt it hands over whole by the plugin's chunks" {
    const t = std.testing;
    const table = &@import("../../plugin.zig").table;
    // The host asks a model for its prompt bill only where the table has pass hooks.
    const hooks = table.passHooks() orelse return error.NoPassHooks;
    const mem: @import("mlx_serve").sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = whole_pack }} };
    var p: abi.Parsed = .{};
    try t.expect(table.parse(&mem.packDir(), .of(whole_pack), .{}, null, true, &p).isOk());
    defer cfg_mod.freeParsed(&p);
    var b: abi.Bill = .{};
    table.bill(&p, &.{ .context = 306_049 }, &b);
    // Three sources pool pairs and one keeps every row, latents and index keys in 16 bits. Both ranks hold them whole.
    try t.expectEqual((3 * (256 + 64) + 512 + 128) * 2, b.kv_per_token);
    const chunk = hooks.widest(&p, 1, 1 << 20, 2048, 8192);
    try t.expectEqual(dsv41_mod.prompt_chunk, chunk);
    try t.expectEqual(9000, hooks.chunk(&p, 9000, chunk));
    try t.expectEqual(chunk, hooks.chunk(&p, 306_049, chunk));
    const bytes = b.prefill_bytes.?;
    try t.expect(bytes(&p, 306_049, chunk / 2, 16, 0) < bytes(&p, 306_049, chunk, 16, 0));
    try t.expectEqual(bytes(&p, 306_049, chunk, 16, 0), bytes(&p, 306_049, 306_049, 16, 0));
    var half = cfg_mod.of(&p).*;
    half.num_attention_heads = 32;
    half.moe_intermediate_size = 1152;
    half.dsv4_o_groups = 4;
    try t.expectEqual(dsv41_mod.prefillBytes(&half, b.kv_per_token, 306_049, chunk, PREFILL_RUNTIME_FLOOR_BYTES), bytes(&p, 306_049, chunk, 16, 0));
}

//! A tiny GLM-5.3-Flash FP8 pack under the release's names, MLX-free: sixteen layers, every fourth one sparse attention and
//! the others KDA, the first three with dense SwiGLUs and the rest with three routed experts and the shared one, then the
//! draft layer. Every FP8 width is a multiple of 128, and every one
//! the ranks split a multiple of 256. Its choices do not hang on a rounding, so a split forward can be held to the whole
//! one's row by row: the router's bias decides the experts, and a pool more or less in 256 hardly moves an attention.

const std = @import("std");
const sdk = @import("mlx_serve").sdk;
const marker = @import("../config.zig").marker;
const Tensors = sdk.tensors.Tensors;

pub const hidden = 128;
pub const vocab = 256;
const heads = 2;
const dense = 256;
const experts = 3;
pub const layers = 16;
const expert = 256;

pub const config_json =
    \\{"model_type":"glm5_next","text_config":{"model_type":"glm5_next_text","vocab_size":256,"hidden_size":128,
    \\ "num_hidden_layers":16,"num_nextn_predict_layers":1,"num_attention_heads":2,"rms_norm_eps":1e-5,"max_position_embeddings":16384,
    \\ "qk_nope_head_dim":128,"v_head_dim":128,"qk_rope_head_dim":0,"q_lora_rank":128,"kv_lora_rank":128,
    \\ "index_n_heads":2,"index_head_dim":128,"index_kpool":4,"index_topk":1024,"intermediate_size":256,
    \\ "n_routed_experts":3,"num_experts_per_tok":2,"first_k_dense_replace":3,"moe_intermediate_size":256,
    \\ "n_shared_experts":1,"routed_scaling_factor":2.5,"n_group":1,"topk_group":1,"norm_topk_prob":true,
    \\ "swiglu_limit":10.0,"linear_attn_config":{"num_heads":2,"head_dim":128,"short_conv_kernel_size":4},
    \\ "hc_mult":4,"hc_sinkhorn_iters":20,"hc_eps":1e-6,"eos_token_id":[1]},"tie_word_embeddings":false,
    \\ "quantization_config":{"quant_method":"fp8","fmt":"e4m3","activation_scheme":"dynamic",
    \\ "weight_block_size":[128,128]}}
;

/// `<name>.weight` as E4M3 codes of middling exponents and one scale a block, for entries of up to about +-1/8.
fn fp8(t: *Tensors, comptime name: []const u8, args: anytype, out: u64, in: u64) !void {
    const codes = try t.a.alloc(u8, @intCast(out * in));
    const r = t.prng.random();
    for (codes) |*c| c.* = (r.int(u8) & 128) | (32 + r.uintLessThan(u8, 32));
    try t.put(name ++ ".weight", args, .U8, &.{ out, in }, codes);
    const scales = try t.a.alloc(f32, @intCast(out / 128 * (in / 128)));
    // Far apart, so a scale read for another block shows in the logits.
    for (scales) |*s| s.* = 0.012 * @exp2(3 * r.float(f32));
    try t.values(name ++ ".weight_scale_inv", args, &.{ out / 128, in / 128 }, .F32, scales);
}

fn swiglu(t: *Tensors, comptime name: []const u8, args: anytype, wide: u64) !void {
    try fp8(t, name ++ ".gate_proj", args, wide, hidden);
    try fp8(t, name ++ ".up_proj", args, wide, hidden);
    try fp8(t, name ++ ".down_proj", args, hidden, wide);
}

fn kda(t: *Tensors, comptime at: []const u8, i: usize) !void {
    const wide = heads * 128;
    inline for (.{ "q", "k", "v" }) |p| {
        try t.rand(at ++ p ++ "_proj.weight", .{i}, &.{ wide, hidden }, .BF16, 0.04);
        try t.rand(at ++ p ++ "_conv1d.weight", .{i}, &.{ wide, 1, 4 }, .BF16, 0.5);
    }
    inline for (.{ "f", "g" }) |p| {
        try t.rand(at ++ p ++ "_a_proj.weight", .{i}, &.{ 128, hidden }, .BF16, 0.04);
        try t.rand(at ++ p ++ "_b_proj.weight", .{i}, &.{ wide, 128 }, .BF16, 0.04);
    }
    try t.rand(at ++ "b_proj.weight", .{i}, &.{ heads, hidden }, .BF16, 0.04);
    try t.rand(at ++ "A_log", .{i}, &.{heads}, .F32, 0.3);
    try t.rand(at ++ "dt_bias", .{i}, &.{wide}, .F32, 0.3);
    try t.fill(at ++ "o_norm.weight", .{i}, &.{128}, .BF16, 1);
    try t.rand(at ++ "o_proj.weight", .{i}, &.{ hidden, wide }, .BF16, 0.01);
}

fn sparse(t: *Tensors, comptime at: []const u8, i: usize) !void {
    const wide = heads * 128;
    try fp8(t, at ++ "q_a_proj", .{i}, 128, hidden);
    try fp8(t, at ++ "kv_a_proj_with_mqa", .{i}, 128, hidden);
    try t.fill(at ++ "q_a_layernorm.weight", .{i}, &.{128}, .BF16, 1);
    try t.fill(at ++ "kv_a_layernorm.weight", .{i}, &.{128}, .BF16, 1);
    try fp8(t, at ++ "q_b_proj", .{i}, wide, 128);
    try t.rand(at ++ "kv_b_proj.weight", .{i}, &.{ 2 * wide, 128 }, .BF16, 0.04);
    try fp8(t, at ++ "o_proj", .{i}, hidden, wide);
    try t.rand(at ++ "indexer.wq_b.weight", .{i}, &.{ wide, 128 }, .BF16, 0.04);
    try t.rand(at ++ "indexer.wk.weight", .{i}, &.{ 128, hidden }, .BF16, 0.04);
    try t.fill(at ++ "indexer.k_norm.weight", .{i}, &.{128}, .BF16, 1);
    try t.fill(at ++ "indexer.k_norm.bias", .{i}, &.{128}, .BF16, 0);
    try t.rand(at ++ "indexer.weights_proj.weight", .{i}, &.{ heads, hidden }, .BF16, 0.04);
    try t.rand(at ++ "indexer.index_kpool_compress_gate", .{i}, &.{ 128, hidden }, .BF16, 0.04);
    try t.rand(at ++ "indexer.index_kpool_compress_ape", .{i}, &.{ 4, 128 }, .BF16, 0.3);
}

/// The pack's files, marked for a pair (an arena allocator is expected).
pub fn files(a: std.mem.Allocator) ![]const sdk.fixture.File {
    var t = Tensors.init(a, 7);
    const root = "model.language_model.";
    try t.rand("lm_head.weight", .{}, &.{ vocab, hidden }, .BF16, 0.04);
    try t.rand(root ++ "embed_tokens.weight", .{}, &.{ vocab, hidden }, .BF16, 0.3);
    try t.fill(root ++ "norm.weight", .{}, &.{hidden}, .BF16, 1);
    for (0..layers + 1) |i| {
        const at = root ++ "layers.{d}.";
        inline for (.{ "input_layernorm", "post_attention_layernorm" }) |n| try t.fill(at ++ n ++ ".weight", .{i}, &.{hidden}, .BF16, 1);
        if (i < layers) inline for (.{ "hc_attn_", "hc_ffn_" }) |n| {
            try t.rand(at ++ n ++ "fn", .{i}, &.{ 24, 4 * hidden }, .BF16, 0.04);
            try t.rand(at ++ n ++ "base", .{i}, &.{24}, .F32, 0.3);
            try t.fill(at ++ n ++ "scale", .{i}, &.{3}, .F32, 0.5);
        };
        if (i % 4 == 3 or i == layers) try sparse(&t, at ++ "self_attn.", i) else try kda(&t, at ++ "self_attn.", i);
        if (i < 3) {
            try swiglu(&t, at ++ "mlp", .{i}, dense);
        } else {
            try t.rand(at ++ "mlp.gate.weight", .{i}, &.{ experts, hidden }, .BF16, 0.04);
            // Further apart than any two scores: the same two experts whatever the rounding, the third one's run empty.
            try t.values(at ++ "mlp.gate.e_score_correction_bias", .{i}, &.{experts}, .F32, &.{ 2, 0, 4 });
            for (0..experts) |e| try swiglu(&t, at ++ "mlp.experts.{d}", .{ i, e }, expert);
            try swiglu(&t, at ++ "mlp.shared_experts", .{i}, expert);
        }
    }
    inline for (.{ "enorm", "hnorm", "shared_head.norm" }) |n| try t.fill(root ++ "layers.16." ++ n ++ ".weight", .{}, &.{hidden}, .BF16, 1);
    try t.rand(root ++ "layers.16.eh_proj.weight", .{}, &.{ hidden, 2 * hidden }, .BF16, 0.04);
    // The release's vision tower and a layer past the draft layer, which a text load leaves unread.
    try t.fill(root ++ "layers.17.enorm.weight", .{}, &.{hidden}, .BF16, 1);
    try t.fill("model.visual.post_layernorm.weight", .{}, &.{hidden}, .BF16, 1);
    return a.dupe(sdk.fixture.File, &.{
        .{ .name = "config.json", .bytes = config_json },
        .{ .name = marker, .bytes = "{}\n" },
        .{ .name = "model.safetensors", .bytes = try t.bytes() },
    });
}

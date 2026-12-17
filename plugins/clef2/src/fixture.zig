//! copied_from: src/plugins/qwen4_exp/fixture.zig@d6aeb8e6
//! copied_from: src/plugins/clef/plugin.zig@e64c777a
const std = @import("std");
const sdk = @import("mlx_serve").sdk;
const Tensors = sdk.tensors.Tensors;
pub const vocab = 128;
const hidden = 64;
const layers = 4;
const heads = 4;
const kv_heads = 2;
const head_dim = 32;
const hk = 2;
const hv = 4;
const dk = 32;
const dv = 32;
const experts = 4;
const inter = 32;
const shared = 32;

const hc = 4;
const lowrank = 16;
const ple_dim = 64;
const idx_heads = 2;
const idx_dim = 16;

pub const config_json = std.fmt.comptimePrint(
    \\{{"model_type":"qwen4_moe","language_model_only":true,"tie_word_embeddings":false,
    \\ "text_config":{{"dtype":"bfloat16","model_type":"qwen4_moe_text","vocab_size":{d},"hidden_size":{d},"num_hidden_layers":{d},
    \\ "full_attention_interval":2,"num_attention_heads":{d},"num_key_value_heads":{d},"head_dim":{d},
    \\ "hc_count":{d},"hc_lowrank":{d},"linear_num_key_heads":{d},"linear_num_value_heads":{d},
    \\ "linear_key_head_dim":{d},"linear_value_head_dim":{d},"linear_conv_kernel_dim":4,"num_experts":{d},
    \\ "num_experts_per_tok":2,"moe_intermediate_size":{d},"shared_expert_intermediate_size":{d},
    \\ "ple_layer_ids":[3],"ple_embed_dim":{d},"ple_conv_kernel_size":4,"ngram_size":3,"heads_per_ngram":2,
    \\ "ngram_vocab_size_base":100,"make_ngram_vocab_size_divisible_by":8,"seed":1234,"split_ngram_parts":2,
    \\ "indexer_n_heads":{d},"indexer_kv_heads":1,"indexer_head_dim":{d},"indexer_budget":8,"indexer_compress_ratio":4,
    \\ "rms_norm_eps":1e-6,"hidden_act":"silu","output_gate_type":"sigmoid","partial_rotary_factor":0.25,
    \\ "rope_parameters":{{"rope_theta":10000.0,"rope_type":"default","partial_rotary_factor":0.25}},
    \\ "max_position_embeddings":4096,"bos_token_id":1,"eos_token_id":1}}}}
, .{ vocab, hidden, layers, heads, kv_heads, head_dim, hc, lowrank, hk, hv, dk, dv, experts, inter, shared, ple_dim, idx_heads, idx_dim });

const Pack = struct {
    t: Tensors,
    fn proj(p: *Pack, comptime base: []const u8, args: anytype, lead: []const u64, out: u64, in: u64, scale: f32) !void {
        var shape: [3]u64 = undefined;
        @memcpy(shape[0..lead.len], lead);
        shape[lead.len] = out;
        shape[lead.len + 1] = in;
        try p.t.rand(base ++ ".weight", args, shape[0 .. lead.len + 2], .BF16, scale);
    }

    fn hcBlock(p: *Pack, comptime base: []const u8, args: anytype, inject: bool) !void {
        try p.t.fill(base ++ ".hc_norm.weight", args, &.{hc * hidden}, .BF16, 1.0);
        try p.t.rand(base ++ ".input_mix_weight_down.weight", args, &.{ lowrank, hc * hidden }, .BF16, 0.05);
        try p.t.rand(base ++ ".input_mix_weight_up.weight", args, &.{ hc * hidden, lowrank }, .BF16, 0.05);
        if (inject) try p.t.rand(base ++ ".block_inject_weight.weight", args, &.{ hc, hc * hidden }, .BF16, 0.05);
    }
};

/// One layer under `L` (`{d}` = `li`): GDN or QSA attention, its two hyper-connection blocks, the routed + shared
/// MoE, and the PLE on the layer that carries it.
fn writeLayer(p: *Pack, comptime L: []const u8, li: usize, full: bool, with_ple: bool) !void {
    try p.hcBlock(L ++ ".attn_hyper_connection", .{li}, true);
    try p.hcBlock(L ++ ".mlp_hyper_connection", .{li}, true);
    if (!full) {
        const conv = 2 * hk * dk + hv * dv;
        try p.t.rand(L ++ ".linear_attn.A_log", .{li}, &.{hv}, .BF16, 0.5);
        try p.t.rand(L ++ ".linear_attn.dt_bias", .{li}, &.{hv}, .BF16, 0.5);
        try p.t.rand(L ++ ".linear_attn.conv1d.weight", .{li}, &.{ conv, 4, 1 }, .BF16, 0.3);
        try p.t.fill(L ++ ".linear_attn.norm.weight", .{li}, &.{dv}, .BF16, 1.0);
        try p.proj(L ++ ".linear_attn.in_proj_qkv", .{li}, &.{}, conv, hidden, 0.1);
        try p.proj(L ++ ".linear_attn.in_proj_z", .{li}, &.{}, hv * dv, hidden, 0.1);
        try p.proj(L ++ ".linear_attn.in_proj_a", .{li}, &.{}, hv, hidden, 0.1);
        try p.proj(L ++ ".linear_attn.in_proj_b", .{li}, &.{}, hv, hidden, 0.1);
        try p.proj(L ++ ".linear_attn.out_proj", .{li}, &.{}, hidden, hv * dv, 0.1);
    } else {
        try p.proj(L ++ ".self_attn.q_proj", .{li}, &.{}, heads * head_dim * 2, hidden, 0.1);
        try p.proj(L ++ ".self_attn.k_proj", .{li}, &.{}, kv_heads * head_dim, hidden, 0.1);
        try p.proj(L ++ ".self_attn.v_proj", .{li}, &.{}, kv_heads * head_dim, hidden, 0.1);
        try p.proj(L ++ ".self_attn.o_proj", .{li}, &.{}, hidden, heads * head_dim, 0.1);
        try p.t.fill(L ++ ".self_attn.q_norm.weight", .{li}, &.{head_dim}, .BF16, 1.0);
        try p.t.fill(L ++ ".self_attn.k_norm.weight", .{li}, &.{head_dim}, .BF16, 1.0);
        try p.proj(L ++ ".self_attn.indexer.index_qk_proj", .{li}, &.{}, (idx_heads + 1) * idx_dim, hidden, 0.1);
        try p.t.fill(L ++ ".self_attn.indexer.q_layernorm.weight", .{li}, &.{idx_dim}, .BF16, 1.0);
        try p.t.fill(L ++ ".self_attn.indexer.k_layernorm.weight", .{li}, &.{idx_dim}, .BF16, 1.0);
    }
    try p.t.rand(L ++ ".mlp.gate.weight", .{li}, &.{ experts, hidden }, .BF16, 0.1);
    try p.t.rand(L ++ ".mlp.shared_expert_gate.weight", .{li}, &.{ 1, hidden }, .BF16, 0.1);
    try p.proj(L ++ ".mlp.shared_expert.gate_proj", .{li}, &.{}, shared, hidden, 0.1);
    try p.proj(L ++ ".mlp.shared_expert.up_proj", .{li}, &.{}, shared, hidden, 0.1);
    try p.proj(L ++ ".mlp.shared_expert.down_proj", .{li}, &.{}, hidden, shared, 0.1);
    try p.proj(L ++ ".mlp.switch_mlp.gate_proj", .{li}, &.{experts}, inter, hidden, 0.1);
    try p.proj(L ++ ".mlp.switch_mlp.up_proj", .{li}, &.{experts}, inter, hidden, 0.1);
    try p.proj(L ++ ".mlp.switch_mlp.down_proj", .{li}, &.{experts}, hidden, inter, 0.1);
    if (with_ple) {
        try p.t.rand(L ++ ".ple.conv1d.weight", .{li}, &.{ hc * hidden, 4, 1 }, .BF16, 0.3);
        try p.proj(L ++ ".ple.key_proj", .{li}, &.{}, hc * hidden, ple_dim, 0.1);
        try p.proj(L ++ ".ple.value_proj", .{li}, &.{}, hidden, ple_dim, 0.1);
        inline for (.{ "norm_key", "norm_query", "norm_conv" }) |n| try p.t.fill(L ++ ".ple." ++ n ++ ".weight", .{li}, &.{hc * hidden}, .BF16, 1.0);
    }
}

pub fn make(a: std.mem.Allocator) !sdk.fixture.Fixture {
    var p = Pack{ .t = Tensors.init(a, 7) };
    try p.proj("language_model.model.embed_tokens", .{}, &.{}, vocab, hidden, 0.5);
    try p.proj("language_model.lm_head", .{}, &.{}, vocab, hidden, 0.1);
    try p.hcBlock("language_model.model.hyper_connection_mixer", .{}, false);
    for (0..layers) |li| try writeLayer(&p, "language_model.model.layers.{d}", li, li % 2 == 1, li == 2);
    var ranks: std.ArrayList(u8) = .empty;
    for (0..vocab) |id| {
        var buf: [4]u8 = undefined;
        const key = std.base64.standard.Encoder.encode(&buf, &.{@intCast(id)});
        try ranks.print(a, "{s} {d}\n", .{ key, id });
    }
    const trunk = [_]sdk.fixture.File{
        .{ .name = "config.json", .bytes = config_json },
        .{ .name = "model.safetensors", .bytes = try p.t.bytes() },
        .{ .name = "ngram_table.bin", .bytes = try ngramTable(a, 7) },
        .{ .name = "tiktoken.model", .bytes = ranks.items },
        .{ .name = "tokenizer_config.json", .bytes = "{\"pretokenize_regex\":\".\"}" },
    };
    const w = 32;
    const ff = 64;
    var h = sdk.tensors.Tensors.init(a, 92);
    const Norm = struct {
        fn add(x: *sdk.tensors.Tensors, comptime base: []const u8, args: anytype, n: u64) !void {
            try x.fill(base ++ ".weight", args, &.{n}, .F32, 1);
            try x.fill(base ++ ".bias", args, &.{n}, .F32, 0);
        }
        fn lin(x: *sdk.tensors.Tensors, comptime base: []const u8, args: anytype, in: u64, out: u64, bias: bool) !void {
            try x.rand(base ++ ".weight", args, &.{ out, in }, .F32, 0.2);
            if (bias) try x.rand(base ++ ".bias", args, &.{out}, .F32, 0.1);
        }
        fn attn(x: *sdk.tensors.Tensors, comptime base: []const u8, args: anytype, n: u64) !void {
            try x.rand(base ++ ".in_proj_weight", args, &.{ 3 * n, n }, .F32, 0.2);
            try x.rand(base ++ ".in_proj_bias", args, &.{3 * n}, .F32, 0.1);
            try x.rand(base ++ ".out_proj.weight", args, &.{ n, n }, .F32, 0.2);
            try x.rand(base ++ ".out_proj.bias", args, &.{n}, .F32, 0.1);
        }
    };
    try Norm.add(&h, "hidden_norm", .{}, hidden);
    inline for (.{ "memory_projection", "question_projection", "option_question_projection", "global_projection", "option_context_projection", "option_lexical_projection" }) |n|
        try Norm.lin(&h, n, .{}, hidden, w, false);
    try h.rand("type_embedding.weight", .{}, &.{ 3, w }, .F32, 0.2);
    inline for (.{ "option_summary_norm", "field_norm", "option_norm" }) |n| try Norm.add(&h, n, .{}, w);
    try Norm.lin(&h, "residual_scorer.0", .{}, 4 * w, w, true);
    try Norm.lin(&h, "residual_scorer.3", .{}, w, 1, true);
    inline for (.{ "prior_logit_scale", "joint_logit_scale", "residual_gate" }) |n| try h.fill(n, .{}, &.{}, .F32, 1);
    inline for (.{ "query_norm", "memory_norm", "feedforward_norm" }) |n| try Norm.add(&h, "evidence_layers.0." ++ n, .{}, w);
    try Norm.attn(&h, "evidence_layers.0.attention", .{}, w);
    try Norm.lin(&h, "evidence_layers.0.feedforward.0", .{}, w, ff, true);
    try Norm.lin(&h, "evidence_layers.0.feedforward.3", .{}, ff, w, true);
    inline for (.{ "norm1", "norm2", "norm3" }) |n| try Norm.add(&h, "layers.0." ++ n, .{}, w);
    inline for (.{ "self_attn", "multihead_attn" }) |n| try Norm.attn(&h, "layers.0." ++ n, .{}, w);
    try Norm.lin(&h, "layers.0.linear1", .{}, w, ff, true);
    try Norm.lin(&h, "layers.0.linear2", .{}, ff, w, true);
    return .{
        .files = try std.mem.concat(a, sdk.fixture.File, &.{
            &trunk,
            &.{
                .{ .name = "joint_head.safetensors", .bytes = try h.bytes() },
                .{ .name = "joint_head_config.json", .bytes = std.fmt.comptimePrint(
                    \\{{"hidden_size":{d},"width":32,"routing_layers":1,"layers":1,"heads":2,"feedforward":64}}
                , .{hidden}) },
            },
        }),
        .body =
        \\{"state":"the order arrived broken","questions":{"refund":{"type":"noul","instructions":"refund?"},"tone":{"type":"choice","instructions":"tone","criteria":{"calm":"","angry":""}}}}
        ,
    };
}

fn ngramTable(a: std.mem.Allocator, seed: u64) ![]u8 {
    // Four prime vocabularies above 99, padded to a multiple of eight.
    const rows = 424;
    const dim = ple_dim / 4;
    const data_len = rows * dim * 2;
    const header = try std.fmt.allocPrint(a, "{{\"__metadata__\":{{\"format\":\"mlx-serve-ngram\",\"bits\":\"16\",\"group_size\":\"32\"}},\"weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}", .{ rows, dim, data_len });
    const out = try a.alloc(u8, 8 + header.len + data_len);
    std.mem.writeInt(u64, out[0..8], header.len, .little);
    @memcpy(out[8..][0..header.len], header);
    var prng = std.Random.DefaultPrng.init(seed +% 99);
    const data = out[8 + header.len ..];
    for (0..rows * dim) |i| {
        const v: f32 = prng.random().floatNorm(f32) * 0.5;
        std.mem.writeInt(u16, data[i * 2 ..][0..2], @truncate(@as(u32, @bitCast(v)) >> 16), .little);
    }
    return out;
}

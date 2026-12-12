//! ERNIE 5.5 Flash Preview (`model_type: ernie5_5_moe`) claims and parse: MLX-free (discovery runs them with no
//! device). Every field is bounds-checked before use (config JSON is untrusted) and every switch this plugin does
//! not implement is refused by name, mirroring the reference port's IMPLEMENTED_SWITCHES table.

const std = @import("std");
const builtin = @import("builtin");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;

pub const model_types = [_][]const u8{"ernie5_5_moe"};

pub const claims = kit.sdk.claimsByType(&model_types);

/// What the forward, the bill and the loader read. The per-layer attention kind comes from `compress_ratios`:
/// `> 0` = HCA (sliding window + pooled compressor), `<= 0` = DSA (MLA + lightning indexer).
pub const Config = struct {
    vocab_size: u32,
    hidden_size: u32,
    intermediate_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    head_dim: u32,
    rms_norm_eps: f32,
    rope_theta: f32,
    compress_rope_theta: f32,
    max_position_embeddings: u64,
    rope_factor: f32,
    rope_original_max: u32,
    rope_beta_fast: f32,
    rope_beta_slow: f32,
    /// The resolved rope_scaling kind ("yarn"/"deepseek_yarn") when YaRN is enabled, null otherwise.
    yarn_kind: ?[]const u8,

    q_lora_rank: u32,
    o_groups: u32,
    o_lora_rank: u32,
    sliding_window: u32,
    compress_ratios: []const i32,

    hc_mult: u32,
    hc_sinkhorn_iters: u32,
    hc_eps: f32,

    moe_intermediate_size: u32,
    moe_latent_size: u32,
    n_routed_experts: u32,
    n_shared_experts: u32,
    num_experts_per_tok: u32,
    first_k_dense_replace: u32,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,

    activation_situ_beta: f32,
    activation_situ_linear_beta: f32,

    mla_num_heads: u32,
    mla_kv_lora_rank: u32,
    mla_qk_nope_head_dim: u32,
    mla_qk_rope_head_dim: u32,
    mla_v_head_dim: u32,
    index_n_heads: u32,
    index_head_dim: u32,
    index_topk: u32,

    tie_word_embeddings: bool,
    uses_multimax: bool,

    /// The DSpark draft head (empty / 0 = the pack carries none).
    dspark_target_layer_ids: []const u32,
    dspark_block_size: u32,
    dspark_markov_rank: u32,
    dspark_noise_token_id: u32,

    pub fn isDsa(self: *const Config, layer: u32) bool {
        return layer < self.compress_ratios.len and self.compress_ratios[layer] <= 0;
    }
};

fn satMul(a: u64, b: u64) u64 {
    return if (a != 0 and b > std.math.maxInt(u64) / a) std.math.maxInt(u64) else a * b;
}
fn satAdd(a: u64, b: u64) u64 {
    return if (b > std.math.maxInt(u64) - a) std.math.maxInt(u64) else a + b;
}
/// MXFP8 resident bytes for `params` weights (1 byte each plus E8M0 scales).
fn mxfp8(p: u64) u64 {
    return satAdd(p, p / 32);
}
/// MXFP4 resident bytes for `params` weights (half a byte each plus scales).
fn mxfp4(p: u64) u64 {
    return satAdd(p / 2, p / 16);
}
fn hcaBytes(c: *const Config) u64 {
    const hd: u64 = c.head_dim;
    const heads: u64 = c.num_attention_heads;
    var b: u64 = 0;
    // wq_a, wq_b, wkv, wo_b, o_gate (MXFP8) + the compressor pair.
    b = satAdd(b, mxfp8(satMul(c.hidden_size, c.q_lora_rank)));
    b = satAdd(b, mxfp8(satMul(satMul(c.q_lora_rank, heads), hd)));
    b = satAdd(b, mxfp8(satMul(c.hidden_size, hd)));
    b = satAdd(b, mxfp8(satMul(c.hidden_size, c.o_lora_rank)));
    b = satAdd(b, mxfp8(satMul(satMul(c.q_lora_rank, heads), hd)));
    b = satAdd(b, mxfp8(satMul(satMul(2, c.hidden_size), hd)));
    // wo_a is dequantized to a resident BF16 bank at load.
    b = satAdd(b, satMul(satMul(satMul(c.o_lora_rank, heads), hd), 2));
    // Norms, sink, VHA, compressor position embedding (BF16).
    b = satAdd(b, satMul(satAdd(satAdd(c.q_lora_rank, hd), satMul(heads, hd)), 2));
    return b;
}
fn dsaBytes(c: *const Config) u64 {
    const qhd: u64 = @as(u64, c.mla_qk_nope_head_dim) + c.mla_qk_rope_head_dim;
    const heads: u64 = c.mla_num_heads;
    var b: u64 = 0;
    b = satAdd(b, mxfp8(satMul(c.hidden_size, c.q_lora_rank)));
    b = satAdd(b, mxfp8(satMul(satMul(c.q_lora_rank, heads), qhd)));
    b = satAdd(b, mxfp8(satMul(c.hidden_size, @as(u64, c.mla_kv_lora_rank) + c.mla_qk_rope_head_dim)));
    b = satAdd(b, mxfp8(satMul(satMul(c.q_lora_rank, heads), c.mla_v_head_dim)));
    b = satAdd(b, mxfp8(satMul(satMul(c.hidden_size, heads), c.mla_v_head_dim)));
    // embed_q / unembed_out dequantize to resident BF16 banks.
    b = satAdd(b, satMul(satMul(satMul(heads, c.mla_kv_lora_rank), c.mla_qk_nope_head_dim), 2));
    b = satAdd(b, satMul(satMul(satMul(heads, c.mla_v_head_dim), c.mla_kv_lora_rank), 2));
    // Lightning indexer.
    b = satAdd(b, mxfp8(satMul(satMul(c.q_lora_rank, c.index_n_heads), c.index_head_dim)));
    b = satAdd(b, mxfp8(satMul(c.hidden_size, c.index_head_dim)));
    b = satAdd(b, mxfp8(satMul(c.hidden_size, c.index_n_heads)));
    b = satAdd(b, satMul(satAdd(c.q_lora_rank, c.mla_kv_lora_rank), 2));
    return b;
}
fn moeBytes(c: *const Config) u64 {
    var b: u64 = 0;
    // Router (BF16) and the latent projections (MXFP8).
    b = satAdd(b, satMul(satMul(2, c.n_routed_experts), @as(u64, c.hidden_size) * 2));
    b = satAdd(b, mxfp8(satMul(satMul(2, c.hidden_size), c.moe_latent_size)));
    // Routed experts at MXFP4: gate + up + down.
    b = satAdd(b, mxfp4(satMul(satMul(satMul(3, c.n_routed_experts), c.moe_latent_size), c.moe_intermediate_size)));
    // The shared expert (dense MLP at MXFP8 in the measured pack).
    b = satAdd(b, mxfp8(satMul(satMul(3, c.hidden_size), c.intermediate_size)));
    b = satAdd(b, satMul(c.moe_latent_size, 2));
    return b;
}
fn hcBytes(c: *const Config) u64 {
    const mix: u64 = satMul(2 + @as(u64, c.hc_mult), c.hc_mult);
    // fn (BF16) + base/scale per hyper-connection block; two blocks per layer.
    return satMul(2, satAdd(satMul(satMul(mix, c.hidden_size), 2), satMul(mix, 2)));
}

/// An upper-bound estimate of the pack's resident bytes from the config dims alone (mxfp8 at
/// 1 B/weight + scales, routed experts at MXFP4, dequantized banks at BF16), plus the dense
/// embedding/head and the cached F32 transposed head. Scales with the pack; the reference
/// 43-layer pack measures ~146 GB against this estimate's bound.
pub fn estimatedLoadBytes(c: *const Config) u64 {
    var b: u64 = 0;
    b = satAdd(b, satMul(satMul(2, c.vocab_size), @as(u64, c.hidden_size) * 2)); // embed + lm_head (BF16)
    b = satAdd(b, satMul(satMul(c.vocab_size, c.hidden_size), 2)); // cached BF16 transposed head
    b = satAdd(b, satMul(c.hidden_size, 2)); // final norm
    b = satAdd(b, hcBytes(c)); // hc head, roughly one block
    const layers = @min(c.num_hidden_layers, @as(u32, @intCast(c.compress_ratios.len)));
    for (0..layers) |i| {
        const li: u32 = @intCast(i);
        b = satAdd(b, hcBytes(c));
        b = satAdd(b, satMul(satMul(2, c.hidden_size), 2)); // attn + ffn norms (BF16)
        b = satAdd(b, if (c.isDsa(li)) dsaBytes(c) else hcaBytes(c));
        if (li < c.first_k_dense_replace) {
            b = satAdd(b, mxfp8(satMul(satMul(3, c.hidden_size), c.intermediate_size)));
        } else {
            b = satAdd(b, moeBytes(c));
        }
    }
    if (c.dspark_block_size > 0) {
        // Three draft stages (HCA + latent MoE each) plus the feature projection and Markov head.
        const stage = satAdd(hcaBytes(c), moeBytes(c));
        b = satAdd(b, satMul(3, stage));
        b = satAdd(b, mxfp8(satMul(satMul(@as(u64, @intCast(c.dspark_target_layer_ids.len * c.hc_mult)), c.hidden_size), c.hidden_size)));
        b = satAdd(b, mxfp8(satMul(c.vocab_size, c.dspark_markov_rank)));
        // (the BF16 head cache is counted once above, shared by trunk and drafter)
    }
    return b;
}

const Raw = struct {
    model_type: ?[]const u8 = null,
    vocab_size: u32 = 0,
    hidden_size: u32 = 0,
    intermediate_size: u32 = 0,
    num_hidden_layers: u32 = 0,
    num_attention_heads: u32 = 0,
    head_dim: u32 = 0,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 0,
    compress_rope_theta: f32 = 0,
    max_position_embeddings: u64 = 0,
    rope_scaling: ?struct {
        factor: f32 = 1,
        original_max_position_embeddings: u32 = 0,
        beta_fast: f32 = 32,
        beta_slow: f32 = 1,
        type: ?[]const u8 = null,
        rope_type: ?[]const u8 = null,
    } = null,

    q_lora_rank: u32 = 0,
    o_groups: u32 = 0,
    o_lora_rank: u32 = 0,
    sliding_window: u32 = 0,
    compress_ratios: ?[]const i32 = null,

    hc_mult: u32 = 0,
    hc_sinkhorn_iters: u32 = 0,
    hc_eps: f32 = 1e-6,

    moe_intermediate_size: u32 = 0,
    moe_latent_size: u32 = 0,
    n_routed_experts: u32 = 0,
    n_shared_experts: u32 = 0,
    num_experts_per_tok: u32 = 0,
    first_k_dense_replace: u32 = 0,
    norm_topk_prob: bool = true,
    routed_scaling_factor: f32 = 1,

    activation_situ_beta: f32 = 4,
    activation_situ_linear_beta: f32 = 25,

    hybrid_mla_num_attention_heads: u32 = 0,
    hybrid_mla_kv_lora_rank: u32 = 0,
    hybrid_mla_qk_nope_head_dim: u32 = 0,
    hybrid_mla_qk_rope_head_dim: u32 = 0,
    hybrid_mla_v_head_dim: u32 = 0,
    index_n_heads: u32 = 0,
    index_head_dim: u32 = 0,
    index_topk: u32 = 0,

    tie_word_embeddings: bool = false,
    multimax: ?[]const u8 = null,
    dspark_target_layer_ids: []const u32 = &.{},
    dspark_block_size: u32 = 0,
    dspark_markov_rank: u32 = 0,
    dspark_noise_token_id: u32 = 0,
    eos_token_id: ?u32 = null,
    bos_token_id: ?u32 = null,

    // Switches the reference port implements exactly one way. Any other value is refused, not mis-run.
    hidden_act: ?[]const u8 = null,
    scoring_func: ?[]const u8 = null,
    use_gated_attn: ?bool = null,
    gated_attn_use_q_lora: ?bool = null,
    gated_attn_act: ?[]const u8 = null,
    use_vha_attention: ?bool = null,
    enable_hyper_connections: ?bool = null,
    use_qk_norm: ?bool = null,
    qk_norm_type: ?[]const u8 = null,
    add_full_attention_sink_bias: ?bool = null,
    attention_bias: ?bool = null,
    use_bias: ?bool = null,
    use_attn_merger: ?bool = null,
    use_mla: ?bool = null,
    csa_dense_mode: ?bool = null,
    experimental_attention_variant: ?[]const u8 = null,
    hybrid_mla_attention: ?[]const u8 = null,
    mqa_split_kv_b_proj: ?bool = null,
    num_key_value_heads: ?u32 = null,
    rope_type: ?[]const u8 = null,
    rotary_percent: ?f32 = null,
    gated_linear_unit: ?bool = null,
    latent_moe_use_norm: ?bool = null,
    moe_shared_expert_gate: ?bool = null,
    moe_layer_freq: ?u32 = null,
    moe_group_experts: ?bool = null,
    topk_method: ?[]const u8 = null,
    n_group: ?u32 = null,
    topk_group: ?u32 = null,
    moe_split_feature_routing: ?bool = null,
    routed_scaling_factor_learnable: ?bool = null,
    enable_flashindexer: ?bool = null,
    rope_interleave: ?bool = null,
};

const gpa = std.heap.c_allocator;

fn eq(a: ?[]const u8, b: []const u8) bool {
    return a != null and std.mem.eql(u8, a.?, b);
}

/// The reference port's IMPLEMENTED_SWITCHES: a key present with another value is refused by name.
fn refuseSwitches(r: *const Raw) ?[]const u8 {
    if (r.hidden_act != null and !eq(r.hidden_act, "situ")) return "hidden_act";
    if (r.scoring_func != null and !eq(r.scoring_func, "sigmoid")) return "scoring_func";
    if (r.use_gated_attn != null and r.use_gated_attn.? != true) return "use_gated_attn";
    if (r.gated_attn_use_q_lora != null and r.gated_attn_use_q_lora.? != true) return "gated_attn_use_q_lora";
    if (r.gated_attn_act != null and !eq(r.gated_attn_act, "sigmoid")) return "gated_attn_act";
    if (r.use_vha_attention != null and r.use_vha_attention.? != true) return "use_vha_attention";
    if (r.enable_hyper_connections != null and r.enable_hyper_connections.? != true) return "enable_hyper_connections";
    if (r.use_qk_norm != null and r.use_qk_norm.? != true) return "use_qk_norm";
    if (r.qk_norm_type != null and !eq(r.qk_norm_type, "per_head")) return "qk_norm_type";
    if (r.add_full_attention_sink_bias != null and r.add_full_attention_sink_bias.? != true) return "add_full_attention_sink_bias";
    if (r.attention_bias != null and r.attention_bias.? != false) return "attention_bias";
    if (r.use_bias != null and r.use_bias.? != false) return "use_bias";
    if (r.use_attn_merger != null and r.use_attn_merger.? != true) return "use_attn_merger";
    if (r.use_mla != null and r.use_mla.? != false) return "use_mla";
    if (r.csa_dense_mode != null and r.csa_dense_mode.? != true) return "csa_dense_mode";
    if (r.experimental_attention_variant != null and !eq(r.experimental_attention_variant, "dsv4_hybrid")) return "experimental_attention_variant";
    if (r.hybrid_mla_attention != null and !eq(r.hybrid_mla_attention, "mqa_dsa")) return "hybrid_mla_attention";
    if (r.mqa_split_kv_b_proj != null and r.mqa_split_kv_b_proj.? != true) return "mqa_split_kv_b_proj";
    if (r.num_key_value_heads != null and r.num_key_value_heads.? != 1) return "num_key_value_heads";
    if (r.rope_type != null and !eq(r.rope_type, "rope")) return "rope_type";
    if (r.rotary_percent != null and r.rotary_percent.? != 1.0) return "rotary_percent";
    if (r.gated_linear_unit != null and r.gated_linear_unit.? != true) return "gated_linear_unit";
    if (r.latent_moe_use_norm != null and r.latent_moe_use_norm.? != true) return "latent_moe_use_norm";
    if (r.moe_shared_expert_gate != null and r.moe_shared_expert_gate.? != false) return "moe_shared_expert_gate";
    if (r.moe_layer_freq != null and r.moe_layer_freq.? != 1) return "moe_layer_freq";
    if (r.moe_group_experts != null and r.moe_group_experts.? != false) return "moe_group_experts";
    if (r.topk_method != null and !eq(r.topk_method, "noaux_tc")) return "topk_method";
    if (r.n_group != null and r.n_group.? != 1) return "n_group";
    if (r.topk_group != null and r.topk_group.? != 1) return "topk_group";
    if (r.moe_split_feature_routing != null and r.moe_split_feature_routing.? != true) return "moe_split_feature_routing";
    if (r.routed_scaling_factor_learnable != null and r.routed_scaling_factor_learnable.? != true) return "routed_scaling_factor_learnable";
    if (r.enable_flashindexer != null and r.enable_flashindexer.? != false) return "enable_flashindexer";
    return null;
}

pub fn parse(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
    _ = settings_json;
    if (span != null) return abi.Verdict.refuse(.unsupported, "ernie55: no layer split");
    const parsed = std.json.parseFromSlice(Raw, gpa, config_json.slice(), .{ .ignore_unknown_fields = true }) catch
        return abi.Verdict.refuse(.failed, "ernie55: config.json does not parse");
    defer parsed.deinit();
    const r = parsed.value;

    if (!eq(r.model_type, "ernie5_5_moe")) return abi.Verdict.refuse(.unsupported, "ernie55: model_type is not ernie5_5_moe");
    if (refuseSwitches(&r)) |name| {
        if (!builtin.is_test) std.log.err("ernie55: config switch {s} is not the value this plugin implements", .{name});
        return abi.Verdict.refuse(.unsupported, "ernie55: unsupported config switch");
    }
    const ratios = r.compress_ratios orelse return abi.Verdict.refuse(.failed, "ernie55: no compress_ratios");
    const hd = r.head_dim;
    if (r.vocab_size == 0 or r.vocab_size > 1 << 20 or r.hidden_size == 0 or r.hidden_size > 1 << 14 or
        r.intermediate_size == 0 or r.intermediate_size > 1 << 16 or r.num_hidden_layers == 0 or r.num_hidden_layers > 128 or
        r.num_attention_heads == 0 or r.num_attention_heads > 256 or hd == 0 or hd > 1024 or
        ratios.len < r.num_hidden_layers or r.q_lora_rank == 0 or r.q_lora_rank > 4096 or r.o_groups == 0 or r.o_lora_rank == 0 or
        r.sliding_window == 0 or r.sliding_window > 1 << 20 or r.hc_mult == 0 or r.hc_mult > 16 or r.hc_sinkhorn_iters == 0 or
        r.hybrid_mla_kv_lora_rank > 4096 or r.hybrid_mla_qk_nope_head_dim == 0 or r.hybrid_mla_qk_nope_head_dim > 1024 or
        r.hybrid_mla_qk_rope_head_dim == 0 or r.hybrid_mla_qk_rope_head_dim > 1024 or r.hybrid_mla_v_head_dim == 0 or r.hybrid_mla_v_head_dim > 1024 or
        r.index_head_dim > 1024 or r.index_topk > 1 << 20 or r.first_k_dense_replace > r.num_hidden_layers or
        (r.n_shared_experts != 0 and r.n_shared_experts != 1) or r.tie_word_embeddings or
        r.n_routed_experts == 0 or r.n_routed_experts > 4096 or r.num_experts_per_tok == 0 or
        r.num_experts_per_tok > r.n_routed_experts or r.moe_latent_size == 0 or r.moe_intermediate_size == 0 or
        r.hybrid_mla_num_attention_heads == 0 or r.hybrid_mla_kv_lora_rank == 0 or r.index_n_heads == 0 or
        r.index_head_dim == 0 or r.index_topk == 0 or !(r.rms_norm_eps > 0) or !(r.rope_theta > 0) or
        !(r.compress_rope_theta > 0) or r.max_position_embeddings == 0)
        return abi.Verdict.refuse(.failed, "ernie55: config.json dimensions out of range");

    {
        var hca_ratio: i32 = 0;
        for (ratios[0..r.num_hidden_layers]) |ratio| {
            if (ratio > 0) {
                if (hca_ratio == 0) hca_ratio = ratio else if (ratio != hca_ratio)
                    return abi.Verdict.refuse(.failed, "ernie55: compress_ratios are not uniform across HCA layers");
            }
        }
    }
    if (r.dspark_block_size > 32 or r.dspark_markov_rank > 1 << 14 or
        r.dspark_target_layer_ids.len > 16 or r.dspark_noise_token_id >= r.vocab_size)
        return abi.Verdict.refuse(.failed, "ernie55: dspark dimensions out of range");
    for (r.dspark_target_layer_ids) |t| if (t >= r.num_hidden_layers)
        return abi.Verdict.refuse(.failed, "ernie55: dspark target layer out of range");

    var caps: abi.Caps = .{ .batches_decode = true, .owns_decode_state = true, .slot_state = true, .spec_rollback = true, .moe = true, .long_ctx = true, .prefix_cache = false };
    if (@hasField(abi.Caps, "batches_prefill")) caps.batches_prefill = true;
    var p: abi.Parsed = .{ .caps = caps };
    p.shell = .{
        .vocab_size = r.vocab_size,
        .hidden_size = r.hidden_size,
        .intermediate_size = r.intermediate_size,
        .num_hidden_layers = r.num_hidden_layers,
        .num_attention_heads = r.num_attention_heads,
        .num_key_value_heads = 1,
        .head_dim = hd,
        .num_experts_per_tok = r.num_experts_per_tok,
        .moe_intermediate_size = r.moe_intermediate_size,
        .max_position_embeddings = r.max_position_embeddings,
        .context_cap = r.max_position_embeddings,
        .act_dtype = .bf16,
        .model_type = abi.Str.of(model_types[0]),
        .bos = if (r.bos_token_id) |b| @intCast(b) else -1,
    };
    if (r.eos_token_id) |e| {
        p.shell.eos[0] = e;
        p.shell.eos_count = 1;
    }
    if (!stub) kit.generation.apply(dir, &p.shell);

    const cfg = gpa.create(Config) catch return abi.Verdict.refuse(.failed, "ernie55: out of memory");
    errdefer gpa.destroy(cfg);
    const ratios_copy = gpa.dupe(i32, ratios) catch {
        gpa.destroy(cfg);
        return abi.Verdict.refuse(.failed, "ernie55: out of memory");
    };
    const targets_copy = gpa.dupe(u32, r.dspark_target_layer_ids) catch {
        gpa.free(ratios_copy);
        gpa.destroy(cfg);
        return abi.Verdict.refuse(.failed, "ernie55: out of memory");
    };
    const rs = r.rope_scaling;
    // The reference enables YaRN only for rope_scaling.type == "yarn" (or "deepseek_yarn");
    // a factor without the type key is plain rope.
    const scaling_kind = if (rs) |x| (x.type orelse x.rope_type) else null;
    const yarn_kind: ?[]const u8 = if (scaling_kind) |k| blk: {
        if (std.mem.eql(u8, k, "yarn") or std.mem.eql(u8, k, "deepseek_yarn")) break :blk k;
        if (std.mem.eql(u8, k, "default")) break :blk null;
        return abi.Verdict.refuse(.failed, "ernie55: unsupported rope_scaling type");
    } else null;
    const yarn_on = yarn_kind != null;
    cfg.* = .{
        .vocab_size = r.vocab_size,
        .hidden_size = r.hidden_size,
        .intermediate_size = r.intermediate_size,
        .num_hidden_layers = r.num_hidden_layers,
        .num_attention_heads = r.num_attention_heads,
        .head_dim = hd,
        .rms_norm_eps = r.rms_norm_eps,
        .rope_theta = r.rope_theta,
        .compress_rope_theta = r.compress_rope_theta,
        .max_position_embeddings = r.max_position_embeddings,
        .rope_factor = if (yarn_on) rs.?.factor else 1,
        .rope_original_max = if (yarn_on) rs.?.original_max_position_embeddings else 0,
        .rope_beta_fast = if (yarn_on) rs.?.beta_fast else 32,
        .rope_beta_slow = if (yarn_on) rs.?.beta_slow else 1,
        .yarn_kind = yarn_kind,
        .q_lora_rank = r.q_lora_rank,
        .o_groups = r.o_groups,
        .o_lora_rank = r.o_lora_rank,
        .sliding_window = r.sliding_window,
        .compress_ratios = ratios_copy,
        .hc_mult = r.hc_mult,
        .hc_sinkhorn_iters = r.hc_sinkhorn_iters,
        .hc_eps = r.hc_eps,
        .moe_intermediate_size = r.moe_intermediate_size,
        .moe_latent_size = r.moe_latent_size,
        .n_routed_experts = r.n_routed_experts,
        .n_shared_experts = r.n_shared_experts,
        .num_experts_per_tok = r.num_experts_per_tok,
        .first_k_dense_replace = r.first_k_dense_replace,
        .norm_topk_prob = r.norm_topk_prob,
        .routed_scaling_factor = r.routed_scaling_factor,
        .activation_situ_beta = r.activation_situ_beta,
        .activation_situ_linear_beta = r.activation_situ_linear_beta,
        .mla_num_heads = r.hybrid_mla_num_attention_heads,
        .mla_kv_lora_rank = r.hybrid_mla_kv_lora_rank,
        .mla_qk_nope_head_dim = r.hybrid_mla_qk_nope_head_dim,
        .mla_qk_rope_head_dim = r.hybrid_mla_qk_rope_head_dim,
        .mla_v_head_dim = r.hybrid_mla_v_head_dim,
        .index_n_heads = r.index_n_heads,
        .index_head_dim = r.index_head_dim,
        .index_topk = r.index_topk,
        .tie_word_embeddings = r.tie_word_embeddings,
        .uses_multimax = r.multimax != null and std.mem.eql(u8, r.multimax.?, "lm_head"),
        .dspark_target_layer_ids = targets_copy,
        .dspark_block_size = r.dspark_block_size,
        .dspark_markov_rank = r.dspark_markov_rank,
        .dspark_noise_token_id = r.dspark_noise_token_id,
    };
    if (r.dspark_block_size > 0 and r.dspark_target_layer_ids.len > 0) {
        // The checkpoint's DSpark head: 3 chained draft stages, a block of `dspark_block_size`.
        p.spec = .{
            .native_stages = 3,
            .native_block = r.dspark_block_size,
            .mtp_layout = .in_checkpoint,
            .mtp_default_depth = @intCast(@min(r.dspark_block_size, 255)),
            .head_module_owned = true,
            .policy = .{ .drafter_ok = true },
        };
    }
    p.private = cfg;
    out.* = p;
    return .ok;
}

pub fn freeParsed(p: *abi.Parsed) callconv(.c) void {
    if (p.private) |c| {
        const cfg: *Config = @ptrCast(@alignCast(c));
        gpa.free(cfg.compress_ratios);
        gpa.free(cfg.dspark_target_layer_ids);
        gpa.destroy(cfg);
    }
    p.private = null;
}

pub fn of(p: *const abi.Parsed) *const Config {
    return @ptrCast(@alignCast(p.private.?));
}

// ── tests ──

const testing = std.testing;
const fixture = kit.sdk.fixture;

const minimal =
    \\{"model_type":"ernie5_5_moe","vocab_size":64,"hidden_size":32,"intermediate_size":64,
    \\"num_hidden_layers":2,"num_attention_heads":4,"head_dim":16,"q_lora_rank":16,"o_groups":2,"o_lora_rank":8,
    \\"sliding_window":8,"compress_ratios":[128,-2],"hc_mult":4,"hc_sinkhorn_iters":2,
    \\"moe_intermediate_size":16,"moe_latent_size":8,"n_routed_experts":8,"n_shared_experts":1,
    \\"num_experts_per_tok":2,"hybrid_mla_num_attention_heads":4,"hybrid_mla_kv_lora_rank":8,
    \\"hybrid_mla_qk_nope_head_dim":8,"hybrid_mla_qk_rope_head_dim":8,"hybrid_mla_v_head_dim":16,
    \\"index_n_heads":4,"index_head_dim":8,"index_topk":4,
    \\"rope_theta":10000,"compress_rope_theta":10000,"max_position_embeddings":1024,"eos_token_id":2}
;

fn parseJson(json: []const u8, stub: bool, out: *abi.Parsed) abi.Verdict {
    const files = [_]fixture.File{
        .{ .name = "config.json", .bytes = json },
        .{ .name = "generation_config.json", .bytes = "{\"temperature\":0.6}" },
    };
    const mem: fixture.MemDir = .{ .files = &files };
    return parse(&mem.packDir(), abi.Str.of(json), .{}, null, stub, out);
}

test "ernie55 config: the real shape parses; per-layer kinds come from compress_ratios" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(minimal, false, &p).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    try testing.expectEqual(@as(u32, 2), c.num_hidden_layers);
    try testing.expect(!c.isDsa(0));
    try testing.expect(c.isDsa(1));
    try testing.expectEqual(@as(f32, 0.6), p.shell.gen.temperature);
    try testing.expectEqual(@as(u32, 2), p.shell.eos[0]);
    try testing.expect(p.caps.owns_decode_state and p.caps.moe);
}

test {
    _ = @import("policy.zig");
}

test "ernie55 config: rope_scaling gates YaRN on the type key" {
    const base =
        "{\"model_type\":\"ernie5_5_moe\",\"vocab_size\":64,\"hidden_size\":32,\"intermediate_size\":64,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"head_dim\":16,\"q_lora_rank\":16,\"o_groups\":2,\"o_lora_rank\":8,\"sliding_window\":8,\"compress_ratios\":[128,-2],\"hc_mult\":4,\"hc_sinkhorn_iters\":2,\"moe_intermediate_size\":16,\"moe_latent_size\":8,\"n_routed_experts\":8,\"n_shared_experts\":1,\"num_experts_per_tok\":2,\"hybrid_mla_num_attention_heads\":4,\"hybrid_mla_kv_lora_rank\":8,\"hybrid_mla_qk_nope_head_dim\":8,\"hybrid_mla_qk_rope_head_dim\":8,\"hybrid_mla_v_head_dim\":16,\"index_n_heads\":4,\"index_head_dim\":8,\"index_topk\":4,\"rope_theta\":10000,\"compress_rope_theta\":10000,\"max_position_embeddings\":1024,\"eos_token_id\":2}"
    ;
    const with_ys = base[0..base.len - 1] ++ ",\"rope_scaling\":{\"factor\":16,\"original_max_position_embeddings\":65536,\"beta_fast\":32,\"beta_slow\":1,\"type\":\"yarn\"}}";
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(with_ys, true, &p).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    try testing.expectEqualStrings("yarn", c.yarn_kind.?);
    try testing.expectEqual(@as(f32, 16), c.rope_factor);
    try testing.expectEqual(@as(u32, 65536), c.rope_original_max);
    // factor without the type key is plain rope
    const no_type = base[0..base.len - 1] ++ ",\"rope_scaling\":{\"factor\":16,\"original_max_position_embeddings\":65536,\"beta_fast\":32,\"beta_slow\":1}}";
    var p2: abi.Parsed = .{};
    try testing.expect(parseJson(no_type, true, &p2).isOk());
    defer freeParsed(&p2);
    const c2 = of(&p2);
    try testing.expect(c2.yarn_kind == null);
    try testing.expectEqual(@as(f32, 1), c2.rope_factor);
    try testing.expectEqual(@as(u32, 0), c2.rope_original_max);
    // an unsupported type is refused
    const bad = base[0..base.len - 1] ++ ",\"rope_scaling\":{\"factor\":16,\"original_max_position_embeddings\":65536,\"type\":\"linear\"}}";
    var p3: abi.Parsed = .{};
    try testing.expect(!parseJson(bad, true, &p3).isOk());
    try testing.expect(p3.private == null);
}

test "ernie55 config: malformed shapes are refused (ratios, tied embeddings, dspark targets)" {
    const bad_ratios =
        \\{"model_type":"ernie5_5_moe","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"head_dim":16,"q_lora_rank":16,"o_groups":2,"o_lora_rank":8,"sliding_window":8,"compress_ratios":[128,64],"hc_mult":4,"hc_sinkhorn_iters":2,"moe_intermediate_size":16,"moe_latent_size":8,"n_routed_experts":8,"num_experts_per_tok":2,"hybrid_mla_num_attention_heads":4,"hybrid_mla_kv_lora_rank":8,"hybrid_mla_qk_nope_head_dim":8,"hybrid_mla_qk_rope_head_dim":8,"hybrid_mla_v_head_dim":16,"index_n_heads":4,"index_head_dim":8,"index_topk":4,"rope_theta":10000,"compress_rope_theta":10000,"max_position_embeddings":1024,"eos_token_id":2}
    ;
    const short_ratios =
        \\{"model_type":"ernie5_5_moe","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"head_dim":16,"q_lora_rank":16,"o_groups":2,"o_lora_rank":8,"sliding_window":8,"compress_ratios":[128],"hc_mult":4,"hc_sinkhorn_iters":2,"moe_intermediate_size":16,"moe_latent_size":8,"n_routed_experts":8,"num_experts_per_tok":2,"hybrid_mla_num_attention_heads":4,"hybrid_mla_kv_lora_rank":8,"hybrid_mla_qk_nope_head_dim":8,"hybrid_mla_qk_rope_head_dim":8,"hybrid_mla_v_head_dim":16,"index_n_heads":4,"index_head_dim":8,"index_topk":4,"rope_theta":10000,"compress_rope_theta":10000,"max_position_embeddings":1024,"eos_token_id":2}
    ;
    const tied =
        \\{"model_type":"ernie5_5_moe","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"head_dim":16,"q_lora_rank":16,"o_groups":2,"o_lora_rank":8,"sliding_window":8,"compress_ratios":[128,-2],"hc_mult":4,"hc_sinkhorn_iters":2,"moe_intermediate_size":16,"moe_latent_size":8,"n_routed_experts":8,"num_experts_per_tok":2,"hybrid_mla_num_attention_heads":4,"hybrid_mla_kv_lora_rank":8,"hybrid_mla_qk_nope_head_dim":8,"hybrid_mla_qk_rope_head_dim":8,"hybrid_mla_v_head_dim":16,"index_n_heads":4,"index_head_dim":8,"index_topk":4,"rope_theta":10000,"compress_rope_theta":10000,"max_position_embeddings":1024,"eos_token_id":2,"tie_word_embeddings":true}
    ;
    const bad_tap =
        \\{"model_type":"ernie5_5_moe","vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":4,"head_dim":16,"q_lora_rank":16,"o_groups":2,"o_lora_rank":8,"sliding_window":8,"compress_ratios":[128,-2],"hc_mult":4,"hc_sinkhorn_iters":2,"moe_intermediate_size":16,"moe_latent_size":8,"n_routed_experts":8,"num_experts_per_tok":2,"hybrid_mla_num_attention_heads":4,"hybrid_mla_kv_lora_rank":8,"hybrid_mla_qk_nope_head_dim":8,"hybrid_mla_qk_rope_head_dim":8,"hybrid_mla_v_head_dim":16,"index_n_heads":4,"index_head_dim":8,"index_topk":4,"rope_theta":10000,"compress_rope_theta":10000,"max_position_embeddings":1024,"eos_token_id":2,"dspark_block_size":3,"dspark_target_layer_ids":[5]}
    ;
    const cases = [_][]const u8{ bad_ratios, short_ratios, tied, bad_tap };
    for (cases) |json| {
        var p: abi.Parsed = .{};
        try testing.expect(!parseJson(json, true, &p).isOk());
        try testing.expect(p.private == null);
    }
}

test "ernie55 config: the load-bytes estimate is positive and grows with the layer count" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(minimal, true, &p).isOk());
    defer freeParsed(&p);
    const small = estimatedLoadBytes(of(&p));
    try testing.expect(small > 0 and small < 1 << 62);
    var big = of(&p).*;
    big.num_hidden_layers = 6;
    big.compress_ratios = &.{ 128, 128, 128, -2, 128, 128 };
    try testing.expect(estimatedLoadBytes(&big) > small);
}

test "ernie55 config: an unimplemented switch is refused by name, leaving nothing to free" {
    var p: abi.Parsed = .{};
    const json =
        \\{"model_type":"ernie5_5_moe","vocab_size":64,"hidden_size":32,"intermediate_size":64,
        \\"num_hidden_layers":1,"num_attention_heads":4,"head_dim":16,"q_lora_rank":16,"o_groups":2,"o_lora_rank":8,
        \\"sliding_window":8,"compress_ratios":[128],"hc_mult":4,"hc_sinkhorn_iters":2,
        \\"moe_intermediate_size":16,"moe_latent_size":8,"n_routed_experts":8,"num_experts_per_tok":2,
        \\"hybrid_mla_num_attention_heads":4,"hybrid_mla_kv_lora_rank":8,"hybrid_mla_qk_nope_head_dim":8,
        \\"hybrid_mla_qk_rope_head_dim":8,"hybrid_mla_v_head_dim":16,"index_n_heads":4,"index_head_dim":8,
        \\"index_topk":4,"rope_theta":10000,"compress_rope_theta":10000,"max_position_embeddings":1024,
        \\"use_mla":true}
    ;
    try testing.expect(!parseJson(json, true, &p).isOk());
    try testing.expect(p.private == null);
}

//! glm53_tp's claim and parse (MLX-free): GLM-5.3-Flash's FP8 release carrying the sidecar `mlx-serve-glm53_tp.json`,
//! served on a two-Mac tensor pair. Every other pack stays with the server's own `glm5_next`: this plugin claims by
//! marker only, and a marker outranks a `model_type` match.
//!
//! The shell names the pack `glm5_next_tp`, never `glm5_next`: the host keys its own GLM's bills and loads on that type.
//! copied_from: mlx-serve src/plugins/glm5_next/config.zig at 70727897 (trimmed).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const family = kit.bases.kda_hybrid.config;

/// The sidecar a pair's pack copies carry.
pub const marker = "mlx-serve-glm53_tp.json";
/// The engine-facing type of a pack this plugin serves.
pub const model_type = "glm5_next_tp";
pub const model_types = [_][]const u8{ "glm5_next", "glm5_next_text" };

pub const Config = family.Config;
pub const of = family.of;
pub const freeParsed = family.freeParsed;
const ParseError = family.ParseError;
const field = family.field;
const value = family.value;
const u32v = family.u32v;
const f32v = family.f32v;

/// A marked GLM pack is this plugin's whatever its weights: `parse` then refuses a layout it cannot read by name, where
/// an unclaimed one would load on another path without a word.
pub fn claims(t: abi.Str, config_json: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Claim {
    _ = config_json;
    for (model_types) |m| {
        if (std.mem.eql(u8, t.slice(), m)) return if (dir.has(marker)) .by_marker else .no;
    }
    return .no;
}

const layout_why = "glm53_tp: serves the FP8 release only (quantization_config: quant_method fp8, fmt e4m3, activation_scheme dynamic, weight_block_size [128, 128]). Remove mlx-serve-glm53_tp.json from this pack to serve it without the plugin";

/// Whether config.json names the one weight layout the kernels read.
fn isRelease(root: std.json.ObjectMap) bool {
    if (field(root, "quantization") != null or field(root, "expert_streaming") != null) return false;
    const v = field(root, "quantization_config") orelse return false;
    if (v != .object) return false;
    inline for (.{ .{ "quant_method", "fp8" }, .{ "fmt", "e4m3" }, .{ "activation_scheme", "dynamic" } }) |want| {
        const got = field(v.object, want[0]) orelse return false;
        if (got != .string or !std.mem.eql(u8, got.string, want[1])) return false;
    }
    const block = field(v.object, "weight_block_size") orelse return false;
    if (block != .array or block.array.items.len != 2) return false;
    for (block.array.items) |d| if (d != .integer or d.integer != 128) return false;
    return true;
}

/// The family arm of the server's parse for a text pack.
fn readGlm(c: *Config, o: family.Objects) ParseError!void {
    const root = o.root;
    const cfg = o.cfg;
    c.model_type = "glm5_next";
    c.weight_prefix = if (field(root, "text_config") != null) "language_model.model" else "model";
    c.has_vision = false;
    c.has_sliding_window = false;
    c.rope_scaling_factor = 1.0;
    c.rope_local_base_freq = c.rope_theta;
    c.moe_sigmoid_router = true;
    if (field(cfg, "n_routed_experts")) |v| c.num_experts = try u32v(v);
    if (field(cfg, "norm_topk_prob")) |v| if (v != .bool or !v.bool) return error.Unsupported;
    if (field(cfg, "routed_scaling_factor")) |v| c.router_scaling_factor = try f32v(v);
    inline for (.{ "n_group", "topk_group" }) |key| if (field(cfg, key)) |v| if (try u32v(v) != 1) return error.Unsupported;
    if (field(cfg, "n_shared_experts")) |v| if (v == .integer) {
        c.shared_expert_intermediate_size = std.math.mul(u32, try u32v(v), c.moe_intermediate_size) catch return error.InvalidConfigField;
    };
    if (field(cfg, "swiglu_limit")) |v| c.swiglu_limit = try f32v(v);
    c.swiglu_clamp = true;

    if (field(cfg, "qk_rope_head_dim")) |v| if (v == .integer and v.integer != 0) return error.Unsupported;
    if (field(cfg, "q_lora_rank")) |v| c.dsa_q_lora_rank = try u32v(v);
    if (field(cfg, "kv_lora_rank")) |v| c.dsa_kv_lora_rank = try u32v(v);
    if (field(cfg, "qk_nope_head_dim")) |v| c.dsa_head_dim = try u32v(v);
    if (field(cfg, "v_head_dim")) |v| if (try u32v(v) != c.dsa_head_dim) return error.Unsupported;
    c.head_dim = c.dsa_head_dim;
    c.num_key_value_heads = c.num_attention_heads;
    if (field(cfg, "index_topk")) |v| c.dsa_index_topk = try u32v(v);
    if (field(cfg, "index_kpool")) |v| c.dsa_index_kpool = try u32v(v);
    if (field(cfg, "index_n_heads")) |v| c.dsa_index_heads = try u32v(v);
    if (field(cfg, "index_head_dim")) |v| c.dsa_index_head_dim = try u32v(v);
    inline for (.{ "index_kpool_compress", "index_kpool_always_select_tail", "mla_use_nope" }) |key|
        if (field(cfg, key)) |v| if (v == .bool and !v.bool) return error.Unsupported;
    if (c.dsa_index_kpool == 0 or c.dsa_index_topk % c.dsa_index_kpool != 0) return error.Unsupported;
    if (field(cfg, "indexer_types")) |v| for ((try value(.array, v)).items) |t| {
        if (!std.mem.eql(u8, try value(.string, t), "full")) return error.Unsupported;
    };

    c.full_attention_interval = 4;
    if (field(cfg, "layer_types")) |v| for ((try value(.array, v)).items, 0..) |t, i| {
        const name = try value(.string, t);
        const sparse = std.mem.eql(u8, name, "deepseek_sparse_attention") or std.mem.eql(u8, name, "full_attention");
        if (sparse == c.isLinearLayer(@intCast(i))) return error.Unsupported;
    };
    if (field(cfg, "mlp_layer_types")) |v| {
        c.first_k_dense_replace = 0;
        for ((try value(.array, v)).items, 0..) |t, i| if (std.mem.eql(u8, try value(.string, t), "dense")) {
            if (c.first_k_dense_replace != i) return error.Unsupported;
            c.first_k_dense_replace += 1;
        };
    } else if (field(cfg, "first_k_dense_replace")) |v| c.first_k_dense_replace = try u32v(v);

    c.linear_num_key_heads = c.num_attention_heads;
    c.linear_key_head_dim = 128;
    if (field(cfg, "linear_attn_config")) |lac_v| {
        const lac = try value(.object, lac_v);
        if (field(lac, "num_heads")) |v| c.linear_num_key_heads = try u32v(v);
        if (field(lac, "head_dim")) |v| c.linear_key_head_dim = try u32v(v);
        if (field(lac, "short_conv_kernel_size")) |v| c.linear_conv_kernel_dim = try u32v(v);
        if (field(lac, "gate_lower_bound")) |v| c.kda_gate_lower_bound = try f32v(v);
    }
    if (c.kda_gate_lower_bound == 0.0) c.kda_gate_lower_bound = -5.0;
    c.linear_num_value_heads = c.linear_num_key_heads;
    c.linear_value_head_dim = c.linear_key_head_dim;
    c.kda_vector_gate = true;
    c.kda_sigmoid_out_gate = true;

    if (field(cfg, "num_nextn_predict_layers")) |v| c.nextn_layers = try u32v(v);

    c.dsv4_hc_mult = 4;
    if (field(cfg, "hc_mult")) |v| c.dsv4_hc_mult = try u32v(v);
    if (c.dsv4_hc_mult != 4) return error.Unsupported;
    c.dsv4_hc_sinkhorn_iters = 20;
    if (field(cfg, "hc_sinkhorn_iters")) |v| c.dsv4_hc_sinkhorn_iters = try u32v(v);
    if (field(cfg, "hc_eps")) |v| c.dsv4_hc_eps = try f32v(v);
    // The release lists its stop ids under `text_config`; the shared reader looks at the root.
    if (c.num_eos_tokens == 0) if (field(cfg, "eos_token_id")) |v| {
        const ids: []const std.json.Value = if (v == .array) v.array.items else &.{v};
        if (ids.len > c.eos_token_ids.len) return error.Unsupported;
        for (ids, c.eos_token_ids[0..ids.len]) |id, *slot| slot.* = try u32v(id);
        c.num_eos_tokens = @intCast(ids.len);
    };
}

/// The most tokens the draft layer guesses in a round.
pub const max_drafts = 3;

/// Whether the pack drafts: it carries the layer, and the trunk has the four sparse attention layers whose slots keep
/// that layer's history (`src/glm/draft.zig`).
pub fn drafts(c: *const Config) bool {
    return c.nextn_layers > 0 and c.attnLayerCount() >= 4;
}

/// Whether the server's tensor groups keep a prompt whose end the last pass takes along. One that does not keeps no prompt
/// at all of a model that asks for it, so there the end goes in a pass of its own.
const folds_prompt_tail = @hasDecl(abi, "tensor_folds_prompt_tail");

/// What a pair serves: text, without streamed experts, the live requests decoding together. Each rank's host keeps that rank's
/// part of a prompt's state, KV rows and recurrent states alike, and restores it on both; each rank drafts with its own
/// half of the draft layer.
fn facts(c: *const Config, p: *abi.Parsed) void {
    p.caps = .{
        .batches_decode = true,
        .tensor_batched = true,
        // Each slot's rows stay in its own cache.
        .batch_pads_kv = false,
        .moe = c.num_experts > 0,
        .prefix_cache = true,
        .prompt_last_row = true,
        // The rows behind the state the host keeps would read most experts a second time on their own.
        .folds_prompt_tail = folds_prompt_tail,
        .tensor_drafts = drafts(c),
    };
    if (drafts(c)) p.spec = .{ .native_stages = 1, .native_block = 1 + max_drafts };
    p.shell.model_type = .of(model_type);
    p.shell.state_dtype = .f32;
    p.chat.thinking_default = .on;
    p.chat.effort_vocab = .glm5;
    p.cache.ssm_state = .{ .entries = c.num_hidden_layers, .dtype = .f32 };
    p.weights.prefix = .of(c.weight_prefix);
}

pub fn parse(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
    _ = settings_json;
    var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
    defer arena.deinit();
    if (std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), config_json.slice(), .{})) |doc| {
        if (doc == .object and !isRelease(doc.object)) return .refuse(.unsupported, layout_why);
    } else |_| {} // `parseWith` names a config.json that does not parse.
    return family.parseWith("glm53_tp", &model_types, readGlm, facts, dir, config_json, span, stub, out);
}

// ── tests ──

const testing = std.testing;
const fixture = @import("src/fixture.zig");

fn parseJson(json: []const u8, out: *abi.Parsed) abi.Verdict {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{ .{ .name = "config.json", .bytes = json }, .{ .name = marker, .bytes = "{}" } } };
    return parse(&mem.packDir(), .of(json), .{}, null, false, out);
}

test "glm53_tp: claims a GLM-5.3-Flash pack by its marker only" {
    const cfg = fixture.config_json;
    const marked: kit.sdk.fixture.MemDir = .{ .files = &.{ .{ .name = "config.json", .bytes = cfg }, .{ .name = marker, .bytes = "{}" } } };
    const plain: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = cfg }} };
    for (model_types) |t| {
        try testing.expectEqual(abi.Claim.by_marker, claims(.of(t), .of(cfg), &marked.packDir()));
        try testing.expectEqual(abi.Claim.no, claims(.of(t), .of(cfg), &plain.packDir()));
    }
    try testing.expectEqual(abi.Claim.no, claims(.of("bailing_hybrid"), .of(cfg), &marked.packDir()));
}

test "glm53_tp: the shell names glm5_next_tp, one slot at a time, with a prefix cache" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(fixture.config_json, &p).isOk());
    defer freeParsed(&p);
    try testing.expectEqualStrings(model_type, p.shell.model_type.slice());
    try testing.expect(p.caps.batches_decode and p.caps.tensor_batched and p.caps.prefix_cache and p.caps.folds_prompt_tail == folds_prompt_tail and !p.caps.images and !p.caps.verify_truncates);
    try testing.expectEqual(16, p.cache.ssm_state.entries);
    try testing.expect(p.caps.tensor_drafts and p.spec.native_block == 4);
    try testing.expectEqualSlices(u32, &.{1}, p.shell.eos[0..p.shell.eos_count]);
    const c = of(&p);
    try testing.expect(c.isGlm5() and c.num_experts == 3 and c.first_k_dense_replace == 3 and c.attnLayerCount() == 4);
}

test "glm53_tp: a marked pack of any other weight layout is refused by name" {
    for ([_][2][]const u8{
        .{ "\"quant_method\":\"fp8\"", "\"quant_method\":\"modelopt\"" },
        .{ "\"fmt\":\"e4m3\"", "\"fmt\":\"e5m2\"" },
        .{ "\"activation_scheme\":\"dynamic\"", "\"activation_scheme\":\"static\"" },
        .{ "[128,128]", "[64,128]" },
        .{ "\"quantization_config\":{", "\"quantization\":{\"bits\":4,\"group_size\":64},\"quantization_config\":{" },
        .{ "\"quantization_config\":{", "\"unread\":{" },
    }) |swap| {
        const json = try std.mem.replaceOwned(u8, testing.allocator, fixture.config_json, swap[0], swap[1]);
        defer testing.allocator.free(json);
        try testing.expect(!std.mem.eql(u8, json, fixture.config_json));
        var p: abi.Parsed = .{};
        const v = parseJson(json, &p);
        try testing.expectEqual(abi.Verdict.Code.unsupported, v.code);
        try testing.expectEqualStrings(layout_why, v.why.slice());
    }
}

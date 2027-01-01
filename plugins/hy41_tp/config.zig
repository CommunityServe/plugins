//! hy41_tp's claim and parse (MLX-free): the text model of a Hy4.1-flash pack that carries the file `mlx-serve-hy41_tp.json`. It claims by that
//! marker only, which outranks a match of the `model_type`, so every other `hy_v4_flash` pack stays with the hy4f plugin.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const sliding_ring = kit.config.sliding_ring;
const Drafter = @import("src/drafter.zig").Facts;

const gpa = std.heap.c_allocator;

pub const model_types = [_][]const u8{"hy_v4_flash"};
/// The file `tools/finish.py` puts into the packs it completes.
pub const marker = "mlx-serve-hy41_tp.json";

/// A marked pack is this plugin's whatever its weights: `parse` then refuses by name what it cannot read.
pub fn claims(t: abi.Str, _: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Claim {
    return if (std.mem.eql(u8, t.slice(), model_types[0]) and dir.has(marker)) .by_marker else .no;
}

const Rope = struct { rope_theta: f32, rope_type: enum { default } };

/// `text_config` under its own key names: a missing key without a default here refuses the pack, and so does a word its enum lacks.
pub const Config = struct {
    vocab_size: u32,
    hidden_size: u32,
    num_hidden_layers: u32,
    intermediate_size: u32,
    max_position_embeddings: u32,
    rms_norm_eps: f32,
    hidden_act: enum { silu },
    attention_bias: bool = false,
    tie_word_embeddings: bool = false,
    eos_token_id: u32,

    num_attention_heads: u32,
    swa_num_attention_heads: u32,
    q_lora_rank: u32,
    kv_lora_rank: u32,
    qk_nope_head_dim: u32,
    qk_rope_head_dim: u32,
    v_head_dim: u32,
    swa_qk_nope_head_dim: u32,
    swa_qk_rope_head_dim: u32,
    swa_v_head_dim: u32,
    layer_types: []const enum { deepseek_sparse_attention, sliding_attention },
    sliding_window: u32,
    rope_parameters: struct { sliding_attention: Rope, deepseek_sparse_attention: Rope },

    index_topk: u32,
    index_n_heads: u32,
    index_head_dim: u32,
    compressed_indexer_compress_ratio: u32,

    mlp_layer_types: []const enum { dense, sparse },
    moe_intermediate_size: u32,
    routed_expert_hidden_size: u32,
    n_routed_experts: u32,
    n_shared_experts: u32,
    num_experts_per_tok: u32,
    routed_scaling_factor: f32,
    norm_topk_prob: bool,
    n_group: u32,
    topk_group: u32,
    swiglu_limit: f32,

    hc_mult: u32,
    hc_magnitude: f32,
    hc_eps: f32,

    /// Counted from one, as the layers' names in `engram_layer_head_vocab_sizes` are.
    engram_layer_ids: []const u32,
    engram_max_ngram_size: u32,
    engram_n_head_per_ngram: u32,
    engram_n_embed_per_ngram: u32,
    engram_pad_id: u32,
    engram_seed: u32,
    engram_layer_head_vocab_sizes: std.json.ArrayHashMap([]const []const u32),

    pub fn indexed(c: *const Config, layer: usize) bool {
        return c.layer_types[layer] == .deepseek_sparse_attention;
    }

    pub fn heads(c: *const Config, layer: usize) u32 {
        return if (c.indexed(layer)) c.num_attention_heads else c.swa_num_attention_heads;
    }

    pub fn theta(c: *const Config, layer: usize) f32 {
        const r = &c.rope_parameters;
        return if (c.indexed(layer)) r.deepseek_sparse_attention.rope_theta else r.sliding_attention.rope_theta;
    }

    /// The layer whose cache the n-grams take the last tokens from.
    pub fn firstWindow(c: *const Config) ?u32 {
        for (0..c.num_hidden_layers) |i| if (!c.indexed(i)) return @intCast(i);
        return null;
    }

    /// The indexed layer whose index rows the window layer `layer` keeps beside its own: each keeps the first ones no other has taken.
    pub fn guest(c: *const Config, layer: usize) ?usize {
        if (c.indexed(layer)) return null;
        var waiting: usize = 0;
        var taken: usize = 0;
        for (0..layer) |i| {
            if (c.indexed(i)) waiting += 1 else if (waiting > 0) {
                waiting -= 1;
                taken += 1;
            }
        }
        if (waiting == 0) return null;
        for (0..layer) |i| if (c.indexed(i)) {
            if (taken == 0) return i;
            taken -= 1;
        };
        unreachable;
    }

    /// The layer in whose cache a forward reads the last index rows of the indexed layer `layer`. A buffer that a forward reads and appends to
    /// before the read has ended is copied whole, and a window's is small whatever the context. The last layers have no window behind them, but
    /// their append comes late enough.
    pub fn keeper(c: *const Config, layer: usize) usize {
        for (layer + 1..c.num_hidden_layers) |i| if (c.guest(i) == layer) return i;
        return layer;
    }

    /// The hash heads of one Engram table, and the numbers each looks up.
    pub fn hashHeads(c: *const Config) u32 {
        return (c.engram_max_ngram_size - 1) * c.engram_n_head_per_ngram;
    }
    pub fn hashWidth(c: *const Config) u32 {
        return c.engram_n_embed_per_ngram / c.engram_n_head_per_ngram;
    }

    /// The rows of each hash head's part of Engram layer `id`'s table, by n-gram length; null when the config does not list them all.
    pub fn hashSizes(c: *const Config, id: u32) ?[]const []const u32 {
        var name: [10]u8 = undefined;
        const sizes = c.engram_layer_head_vocab_sizes.map.get(std.fmt.bufPrint(&name, "{d}", .{id}) catch unreachable) orelse return null;
        if (sizes.len != c.engram_max_ngram_size - 1) return null;
        for (sizes) |order| if (order.len != c.engram_n_head_per_ngram) return null;
        return sizes;
    }

    /// The rows of the first rank's hash heads in the table before layer `layer`, counted from zero.
    fn firstHeads(c: *const Config, layer: u32) u64 {
        var sum: u64 = 0;
        for (c.hashSizes(layer + 1).?[0]) |n| sum += n;
        return sum;
    }

    /// The rows of Engram layer `id`'s table.
    pub fn tableRows(c: *const Config, id: u32) u64 {
        var sum: u64 = 0;
        for (c.hashSizes(id).?) |order| for (order) |n| {
            sum += n;
        };
        return sum;
    }

    fn served(c: *const Config) bool {
        const sizes = [_]u32{ c.vocab_size, c.hidden_size, c.num_hidden_layers, c.intermediate_size, c.num_attention_heads, c.swa_num_attention_heads, c.q_lora_rank, c.kv_lora_rank, c.qk_nope_head_dim, c.qk_rope_head_dim, c.v_head_dim, c.sliding_window, c.index_topk, c.index_n_heads, c.compressed_indexer_compress_ratio, c.moe_intermediate_size, c.routed_expert_hidden_size, c.num_experts_per_tok, c.hc_mult, c.engram_n_head_per_ngram, c.engram_n_embed_per_ngram };
        for (sizes) |n| if (n == 0 or n > 1 << 20) return false;
        if (c.engram_max_ngram_size != 3 or c.engram_n_embed_per_ngram % c.engram_n_head_per_ngram != 0 or c.engram_pad_id >= c.vocab_size) return false;
        for (c.engram_layer_ids) |id| {
            if (id == 0 or id > c.num_hidden_layers or c.hashSizes(id) == null or c.tableRows(id) > std.math.maxInt(i32)) return false;
        }
        return c.layer_types.len == c.num_hidden_layers and c.mlp_layer_types.len == c.num_hidden_layers and c.firstWindow() != null and
            c.swa_qk_nope_head_dim == c.qk_nope_head_dim and c.swa_qk_rope_head_dim == c.qk_rope_head_dim and c.swa_v_head_dim == c.v_head_dim and
            c.qk_rope_head_dim % 2 == 0 and c.index_head_dim >= c.qk_rope_head_dim and c.compressed_indexer_compress_ratio == pool and c.index_topk % pool == 0 and
            c.num_experts_per_tok < c.n_routed_experts and c.n_shared_experts == 1 and c.norm_topk_prob and c.n_group == 1 and c.topk_group == 1 and
            !c.attention_bias and !c.tie_word_embeddings;
    }
};

const Root = struct {
    text_config: Config,
    image_token_id: u32,
    video_token_id: u32,
    quantization_config: ?struct {} = null,
    hy41_pack: ?struct { kind: []const u8 = "affine" } = null,
};

/// The drafter's keys, beside `text_config`.
const DraftKeys = struct {
    dfly_num_hidden_layers: u32,
    dfly_target_kv_layers: []const u32,
    dfly_target_index_layer: []const u32,
    dfly_target_index_topk: u32,
    dfly_mask_token_id: u32,
    dfly_block_size: u32,
    dfly_logit_correction_num_slots: u32,
    dfly_rms_norm_eps: f32,
    dfly_mtp_fusion: enum { fuse012 },
    dfly_mlp_type: enum { dense },
    dfly_context_local_window: ?u32,
    dfly_sample_from_anchor: bool,
    dfly_attn_causal: bool,
    dfly_attn_post_proj_norm: bool,
    dfly_enable_logit_correction: bool,
    dfly_enable_confidence_head: bool,
    dfly_confidence_head_with_lc: bool,
    dfly_has_own_lm_head: bool,
    dfly_enable_hidden_correction: bool,
    dfly_enable_ihc: bool,

    /// Null: a form of the drafter this plugin does not serve.
    fn facts(k: *const DraftKeys, c: *const Config) ?Drafter {
        const layers = k.dfly_target_kv_layers;
        if (layers.len == 0 or layers.len != k.dfly_num_hidden_layers or !std.mem.eql(u32, layers, k.dfly_target_index_layer)) return null;
        for (layers, 0..) |l, i| if (l >= c.num_hidden_layers or !c.indexed(l) or (i > 0 and l <= layers[i - 1])) return null;
        // The kernels take blocks of 8 rows.
        if (k.dfly_block_size < 2 or k.dfly_block_size > 8 or k.dfly_logit_correction_num_slots != k.dfly_block_size - 1) return null;
        if (k.dfly_mask_token_id >= c.vocab_size or k.dfly_target_index_topk != c.index_topk or k.dfly_rms_norm_eps != c.rms_norm_eps) return null;
        for ([_]bool{ k.dfly_sample_from_anchor, k.dfly_attn_causal, k.dfly_attn_post_proj_norm, k.dfly_enable_logit_correction, k.dfly_enable_confidence_head, k.dfly_confidence_head_with_lc }) |on| if (!on) return null;
        if (k.dfly_has_own_lm_head or k.dfly_enable_hidden_correction or k.dfly_enable_ihc or k.dfly_context_local_window != null) return null;
        return .{ .targets = layers, .mask_id = k.dfly_mask_token_id, .block = k.dfly_block_size };
    }
};

/// What a pack's weights are. `affine`: codes with scales and biases, or floats, as each tensor says. `lossless`: every number as in the release, the
/// experts in 12 bits (`src/fast/packed12.zig`). `hy41_pack.kind` in config.json names it; a pack that names none is `affine`.
pub const Kind = enum { affine, lossless };

/// The host reads a refusal's text whenever it likes, so it stays here.
var unknown_kind: [120]u8 = undefined;

const Document = struct {
    json: std.json.Parsed(Root),
    kind: Kind = .affine,
    /// The pack's drafter, whether this load uses it or not.
    drafter: ?Drafter,
};

/// Whether the host runs a plugin's draft rounds on both ranks of a pair. On another one the plugin loads no drafter.
const host_drafts = "tensor_drafts";

fn refuse(comptime why: []const u8) abi.Verdict {
    return .refuse(.unsupported, "hy41_tp: " ++ why);
}

pub fn parse(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
    if (span != null) return refuse("no layer split");
    const doc = gpa.create(Document) catch return .refuse(.failed, "hy41_tp: out of memory");
    // The host frees `config_json` after this call.
    doc.* = .{ .drafter = null, .json = std.json.parseFromSlice(Root, gpa, config_json.slice(), as_named) catch {
        gpa.destroy(doc);
        return refuse("config.json lacks a key of the Hy4.1-flash release, or gives one a value this plugin does not know");
    } };
    const c = &doc.json.value.text_config;
    out.* = .{ .private = doc };
    if (doc.json.value.quantization_config != null) {
        freeParsed(out);
        return refuse("reads its own weight layout only (README), not one named by a quantization_config, as the release's INT4 pack and EXL3 packs are");
    }
    if (doc.json.value.hy41_pack) |x| doc.kind = std.meta.stringToEnum(Kind, x.kind) orelse {
        defer freeParsed(out);
        const text = "hy41_tp: this version does not know packs of the kind \"{s}\", only affine and lossless ones";
        return .named(.unsupported, std.fmt.bufPrint(&unknown_kind, text, .{x.kind[0..@min(x.kind.len, 32)]}) catch unreachable);
    };
    if (!c.served()) {
        freeParsed(out);
        return refuse("a model shape this plugin does not serve");
    }
    out.caps = .{
        .moe = true,
        .prompt_last_row = true,
        // A pass of one row costs more than that row in the pass before it.
        .folds_prompt_tail = true,
        .batches_decode = true,
        .tensor_batched = true,
        // Each user's rows stay in a cache of their own.
        .batch_pads_kv = false,
    };
    out.shell = .{
        .vocab_size = c.vocab_size,
        .hidden_size = c.hidden_size,
        .intermediate_size = c.intermediate_size,
        .num_hidden_layers = c.num_hidden_layers,
        .num_attention_heads = c.swa_num_attention_heads,
        .num_key_value_heads = 1,
        .head_dim = c.qk_nope_head_dim + c.qk_rope_head_dim,
        .num_experts_per_tok = c.num_experts_per_tok,
        .moe_intermediate_size = c.moe_intermediate_size,
        .max_position_embeddings = c.max_position_embeddings,
        .context_cap = c.max_position_embeddings,
        .model_type = .of(model_types[0]),
    };
    kit.generation.addEos(&out.shell, c.eos_token_id);
    out.cache.sliding_ring = sliding_ring.rows(c.sliding_window);
    if (std.json.parseFromSliceLeaky(DraftKeys, doc.json.arena.allocator(), config_json.slice(), as_named)) |keys| {
        doc.drafter = keys.facts(c);
    } else |_| {}
    if (@hasField(abi.Caps, host_drafts)) if (draftsAllowed(settings_json.slice()) and draftOn(out)) {
        @field(out.caps, host_drafts) = true;
    };
    if (!stub) kit.generation.apply(dir, &out.shell);
    return .ok;
}

const as_named: std.json.ParseOptions = .{ .ignore_unknown_fields = true, .allocate = .alloc_always };

/// Whether a model's settings leave its drafter on; `--no-mtp` writes them too.
fn draftsAllowed(settings_json: []const u8) bool {
    const settings = std.json.parseFromSlice(struct { mtp: ?std.json.Value = null }, gpa, settings_json, .{ .ignore_unknown_fields = true }) catch return true;
    defer settings.deinit();
    const v = settings.value.mtp orelse return true;
    return v != .bool or v.bool;
}

/// Asks the host for the draft rounds of the pack's drafter, if it has one this plugin serves. The load brings it then.
pub fn draftOn(p: *abi.Parsed) bool {
    const f = document(p).drafter orelse return false;
    p.caps.slot_state = true;
    p.spec.native_stages = @intCast(f.targets.len);
    // With the committed token before the drafts.
    p.spec.native_block = f.block;
    return true;
}

/// The drafter this load brings.
pub fn drafter(p: *const abi.Parsed) ?*const Drafter {
    return if (p.spec.native_stages > 0) &document(p).drafter.? else null;
}

/// What the load's log says of it.
pub fn draftState(p: *const abi.Parsed) []const u8 {
    if (drafter(p) != null) return "on";
    if (document(p).drafter == null) return "off, the pack has none that this plugin knows";
    return if (@hasField(abi.Caps, host_drafts)) "off by the settings" else "off, this server runs none on a pair";
}

pub fn freeParsed(p: *abi.Parsed) callconv(.c) void {
    if (p.private) |ptr| {
        const doc: *Document = @ptrCast(@alignCast(ptr));
        doc.json.deinit();
        gpa.destroy(doc);
    }
    p.private = null;
}

fn document(p: *const abi.Parsed) *const Document {
    return @ptrCast(@alignCast(p.private.?));
}

pub fn of(p: *const abi.Parsed) *const Config {
    return &document(p).json.value.text_config;
}

pub fn kind(p: *const abi.Parsed) Kind {
    return document(p).kind;
}

/// The tokens Engram adds nothing at: padding, and the places of images and videos.
pub fn silent(p: *const abi.Parsed) [3]u32 {
    const root = &document(p).json.value;
    return .{ root.text_config.engram_pad_id, root.image_token_id, root.video_token_id };
}

/// Tokens a key of the index stands for: the kernels know no other number.
pub const pool = 4;

const draft_layers = "model.dfly_layers.";

/// Whether this load reads the pack's tensor `name`: not the image tower's, and the drafter's only if it drafts.
pub fn reads(p: *const abi.Parsed, name: []const u8) bool {
    if (std.mem.startsWith(u8, name, draft_layers)) return drafter(p) != null;
    for ([_][]const u8{ "model.layers.", "model.embed_tokens.", "model.hc_head.", "model.norm.", "lm_head." }) |at| if (std.mem.startsWith(u8, name, at)) return true;
    return false;
}

/// Whether the forward needs the tensor `name` in F32, whatever type the pack has it in: the router, and the norms and sinks that kernels
/// apply.
pub fn wide(name: []const u8) bool {
    if (std.mem.eql(u8, name, "model.norm.weight")) return true;
    const own = partName(target_layers, name) orelse partName(draft_layers, name) orelse return false;
    // The release has the drafter's sinks in BF16, the target's in F32.
    const all = [_][]const u8{ "input_layernorm", "self_attn.learnable_sink_param", "self_attn.kv_a_layernorm", "self_attn.compressed_indexer.token_key_norm", "self_attn.post_proj_norm", "post_attention_layernorm", "mlp.gate", "mlp.post_fc2_norm", "mlp.combine_output_norm" };
    for (all) |x| if (std.mem.eql(u8, own, x)) return true;
    return false;
}

const target_layers = "model.layers.";

/// The tensor `name` of one of the `layers` without the layer and without what a matrix's parts end in.
fn partName(layers: []const u8, name: []const u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, name, layers)) return null;
    const at = std.mem.indexOfScalarPos(u8, name, layers.len, '.') orelse return null;
    return stemOf(name[at + 1 ..]);
}

/// The five parts of an expert bank in a pack without loss.
const lossless_ends = [_][]const u8{ ".sign_mant", ".exps", ".base", ".places", ".escapes" };

fn stemOf(name: []const u8) []const u8 {
    for ([_][]const u8{ ".weight", ".scales", ".biases" } ++ lossless_ends) |end| if (std.mem.endsWith(u8, name, end)) return name[0 .. name.len - end.len];
    return name;
}

/// How the ranks of a pair share a tensor, rank 0 holding the first part: half of its rows, columns or numbers; `gate_up`, half of the gate
/// rows and half of the up rows behind them; `heads`, an Engram table's rows by hash heads, each rank those of one n-gram length.
pub const Cut = enum { rows, cols, vec, gate_up, heads };

/// Null: each rank holds the pack's tensor `name` whole. Of the drafter it holds all but the last matrix, whose rows are the vocabulary.
pub fn cutOf(name: []const u8) ?Cut {
    for ([_][]const u8{ "lm_head", draft_layers ++ "logit_correction.out_proj" }) |x| if (std.mem.eql(u8, stemOf(name), x)) return .rows;
    const own = partName(target_layers, name) orelse return null;
    const rules = [_]struct { []const u8, Cut }{
        .{ "self_attn.q_b_proj", .rows },
        .{ "self_attn.kv_b_proj", .rows },
        .{ "self_attn.linear_gate", .rows },
        .{ "self_attn.learnable_sink_param", .vec },
        .{ "self_attn.o_proj", .cols },
        .{ "mlp.gate_proj", .rows },
        .{ "mlp.up_proj", .rows },
        .{ "mlp.down_proj", .cols },
        .{ "mlp.shared_experts.gate_proj", .rows },
        .{ "mlp.shared_experts.up_proj", .rows },
        .{ "mlp.shared_experts.down_proj", .cols },
        .{ "mlp.experts.gate_up_proj", .gate_up },
        .{ "mlp.experts.down_proj", .cols },
        .{ "engram_layer.multi_head_embedding.embedding", .heads },
    };
    for (rules) |r| if (std.mem.eql(u8, own, r[0])) return r[1];
    return null;
}

/// A rank's part of a whole tensor: seen as `[outer, len, inner]`, the slices `from` to `to` of `len`. The part has `shape`.
pub const Part = struct { outer: u64, len: u64, inner: u64, from: u64, to: u64, shape: [3]u64 };

/// What rank `rank` of a pair holds of the whole tensor `name` of `whole`, or null for all of it.
pub fn partOf(c: *const Config, name: []const u8, whole: []const u64, rank: u32) error{ WeightLayout, LosslessPackNotCutForTwoRanks }!?Part {
    const cut = cutOf(name) orelse return null;
    // A bank's list hangs on the part it was made for: `tools/cut.py` cuts first.
    for (lossless_ends[2..]) |end| if (std.mem.endsWith(u8, name, end)) return error.LosslessPackNotCutForTwoRanks;
    if (whole.len == 0 or whole.len > 3) return error.WeightLayout;
    const axis = switch (cut) {
        .rows, .gate_up => whole.len -| 2,
        .cols => whole.len - 1,
        .vec, .heads => 0,
    };
    var p: Part = .{ .outer = 1, .len = whole[axis], .inner = 1, .from = 0, .to = undefined, .shape = undefined };
    for (whole[0..axis]) |n| p.outer *= n;
    for (whole[axis + 1 ..]) |n| p.inner *= n;
    if (cut == .gate_up) {
        p.outer *= 2;
        p.len = std.math.divExact(u64, p.len, 2) catch return error.WeightLayout;
    }
    const first = if (cut == .heads) c.firstHeads(try layerOf(name)) else std.math.divExact(u64, p.len, 2) catch return error.WeightLayout;
    if (first > p.len) return error.WeightLayout;
    if (rank == 0) p.to = first else {
        p.from = first;
        p.to = p.len;
    }
    @memcpy(p.shape[0..whole.len], whole);
    p.shape[axis] = (p.to - p.from) * if (cut == .gate_up) @as(u64, 2) else 1;
    return p;
}

fn layerOf(name: []const u8) !u32 {
    var words = std.mem.splitScalar(u8, name[target_layers.len..], '.');
    return std.fmt.parseInt(u32, words.first(), 10) catch error.WeightLayout;
}

/// Weights are packed in affine groups of this many inputs.
pub const group = 64;

/// Whether two ranks can share the model: whole heads, and whole groups in each half's inputs.
pub fn splits(c: *const Config) bool {
    if (c.num_attention_heads % 2 != 0 or c.swa_num_attention_heads % 2 != 0 or c.vocab_size % 2 != 0) return false;
    for ([_]u32{ c.num_attention_heads * c.v_head_dim, c.swa_num_attention_heads * c.v_head_dim, c.intermediate_size, c.moe_intermediate_size }) |n| if (n % (2 * group) != 0) return false;
    return true;
}

/// The numbers a token id takes in the cache, each below `id_base`, so a BF16 row holds them exactly.
pub const id_digits = 3;
pub const id_base = 128;
comptime {
    std.debug.assert(id_base * id_base * id_base > 1 << 20);
}

/// The cache of a layer, all of which is cut back with its rows. Keys: the latent row, then the rotated key all heads share. Values: on an
/// indexed layer the index row (`src/indexer.zig`), on a window layer the token's id, which the n-grams of the next two tokens need, and
/// behind it its `guest`'s index row.
pub fn entry(c: *const Config, layer: usize) abi.LayerCache {
    const indexed = c.indexed(layer);
    return .{
        .kind = if (indexed) .full else .sliding,
        .window = if (indexed) 0 else c.sliding_window,
        .kv_heads = 1,
        .k_dim = c.kv_lora_rank + c.qk_rope_head_dim,
        .v_dim = if (indexed) c.index_head_dim else id_digits + if (c.guest(layer) != null) c.index_head_dim else 0,
    };
}

pub fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    if (span != null) return 0;
    const n = @min(of(p).num_hidden_layers, cap);
    for (out[0..n], 0..) |*o, i| o.* = entry(of(p), i);
    return n;
}

// ── tests ──

const testing = std.testing;
const fixture = @import("src/fixture.zig");

fn parseJson(json: []const u8, out: *abi.Parsed) abi.Verdict {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{} };
    return parse(&mem.packDir(), .of(json), .{}, null, true, out);
}

test "hy41_tp: an indexed layer caches every row with an index row, a window layer its newest rows with the token ids and an earlier layer's index rows" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(fixture.config_json, &p).isOk());
    defer freeParsed(&p);
    var got: [8]abi.LayerCache = undefined;
    try testing.expectEqual(6, layout(&p, null, &got, got.len));
    // The layer whose index rows it keeps, then the one that keeps its own.
    for ([_]?usize{ null, null, 0, 1, null, null }, [_]usize{ 2, 3, 0, 0, 0, 5 }, got[0..6], 0..) |guest, keeper, e, i| {
        const indexed = of(&p).indexed(i);
        try testing.expectEqual(i < 2 or i == 5, indexed);
        try testing.expectEqual(if (indexed) abi.LayerKind.full else .sliding, e.kind);
        try testing.expectEqual(@as(u32, if (indexed) 0 else 24), e.window);
        try testing.expectEqual(64 + 8, e.k_dim);
        try testing.expectEqual(@as(u32, if (indexed) 16 else if (guest != null) 3 + 16 else 3), e.v_dim);
        try testing.expectEqual(guest, of(&p).guest(i));
        if (indexed) try testing.expectEqual(keeper, of(&p).keeper(i));
    }
    try testing.expectEqual(2, of(&p).firstWindow());
    try testing.expectEqual(24 + 2048, p.cache.sliding_ring);
    try testing.expectEqual([3]u32{ 248, 249, 245 }, silent(&p));
}

test "hy41_tp: a pair shares heads, inner widths, hash heads and the vocabulary; all that picks rows or experts is whole" {
    const at = "model.layers.7.";
    for ([_]struct { []const u8, ?Cut }{
        .{ "lm_head.weight", .rows },
        .{ "lm_head.scales", .rows },
        .{ at ++ "self_attn.q_b_proj.weight", .rows },
        .{ at ++ "self_attn.kv_b_proj.biases", .rows },
        .{ at ++ "self_attn.linear_gate.weight", .rows },
        .{ at ++ "self_attn.learnable_sink_param", .vec },
        .{ at ++ "self_attn.o_proj.scales", .cols },
        .{ at ++ "mlp.down_proj.weight", .cols },
        .{ at ++ "mlp.shared_experts.up_proj.weight", .rows },
        .{ at ++ "mlp.experts.gate_up_proj", .gate_up },
        .{ at ++ "mlp.experts.gate_up_proj.scales", .gate_up },
        .{ at ++ "mlp.experts.down_proj.weight", .cols },
        .{ at ++ "mlp.experts.gate_up_proj.exps", .gate_up },
        .{ at ++ "mlp.experts.down_proj.places", .cols },
        .{ at ++ "engram_layer.multi_head_embedding.embedding.weight", .heads },
        .{ at ++ "engram_layer.multi_head_embedding.embedding.scales", .heads },
        .{ at ++ "engram_layer.value_proj.weight", null },
        .{ at ++ "mlp.routed_expert_down_proj.weight", null },
        .{ at ++ "mlp.routed_expert_up_proj.weight", null },
        .{ at ++ "mlp.gate.weight", null },
        .{ at ++ "self_attn.q_a_proj.weight", null },
        .{ at ++ "self_attn.compressed_indexer.query_projection.weight", null },
        .{ at ++ "hc_attn_layer.hc_pre.hc_fn", null },
        .{ "model.embed_tokens.weight", null },
        .{ "model.dfly_layers.0.mlp.down_proj.weight", null },
        .{ "model.dfly_layers.logit_correction.gate_proj.weight", null },
        .{ "model.dfly_layers.logit_correction.out_proj.scales", .rows },
    }) |k| {
        errdefer std.debug.print("{s}\n", .{k[0]});
        try testing.expectEqual(k[1], cutOf(k[0]));
    }
}

test "hy41_tp: a rank's part of the experts' joined matrix is half of its gate and half of its up rows, of a table one n-gram length" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(fixture.config_json, &p).isOk());
    defer freeParsed(&p);
    const gate_up = (try partOf(of(&p), "model.layers.1.mlp.experts.gate_up_proj", &.{ 8, 256, 64 }, 1)).?;
    try testing.expectEqual(Part{ .outer = 16, .len = 128, .inner = 64, .from = 64, .to = 128, .shape = .{ 8, 128, 64 } }, gate_up);
    const table = (try partOf(of(&p), "model.layers.1.engram_layer.multi_head_embedding.embedding.weight", &.{ 928, 16 }, 1)).?;
    try testing.expectEqual([2]u64{ 101 + 103 + 107 + 109, 928 }, .{ table.from, table.to });
}

test "hy41_tp: claims a Hy4.1-flash pack by its marker only" {
    const cfg: kit.sdk.fixture.File = .{ .name = "config.json", .bytes = fixture.config_json };
    const marked: kit.sdk.fixture.MemDir = .{ .files = &.{ cfg, .{ .name = marker, .bytes = "{}" } } };
    const plain: kit.sdk.fixture.MemDir = .{ .files = &.{cfg} };
    try testing.expectEqual(abi.Claim.by_marker, claims(.of(model_types[0]), .of(fixture.config_json), &marked.packDir()));
    try testing.expectEqual(abi.Claim.no, claims(.of(model_types[0]), .of(fixture.config_json), &plain.packDir()));
    try testing.expectEqual(abi.Claim.no, claims(.of("hunyuan_v1_dense"), .of(fixture.config_json), &marked.packDir()));
}

test "hy41_tp: another weight layout, a missing key, an unknown word and a shape not served are refused by name" {
    const a = testing.allocator;
    const cases = [_]struct { old: []const u8, new: []const u8, why: []const u8 }{
        .{ .old = "\"text_config\"", .new = "\"quantization_config\":{\"quant_method\":\"compressed-tensors\"},\"text_config\"", .why = "quantization_config" },
        .{ .old = "\"swiglu_limit\"", .new = "\"unread\"", .why = "config.json" },
        .{ .old = "\"text_config\"", .new = "\"hy41_pack\":{\"kind\":\"nibbles\"},\"text_config\"", .why = "\"nibbles\"" },
        .{ .old = "\"rope_type\":\"default\"", .new = "\"rope_type\":\"yarn\"", .why = "config.json" },
        .{ .old = "\"engram_layer_ids\":[2,5]", .new = "\"engram_layer_ids\":[2,4]", .why = "shape" },
        .{ .old = "\"n_group\":1", .new = "\"n_group\":2", .why = "shape" },
    };
    for (cases) |k| {
        const json = try std.mem.replaceOwned(u8, a, fixture.config_json, k.old, k.new);
        defer a.free(json);
        try testing.expect(!std.mem.eql(u8, json, fixture.config_json));
        var p: abi.Parsed = .{};
        const v = parseJson(json, &p);
        try testing.expectEqual(abi.Verdict.Code.unsupported, v.code);
        try testing.expect(std.mem.indexOf(u8, v.why.slice(), k.why) != null);
    }
}

test "hy41_tp lossless: a pack's kind stands in its config.json, and one that names none is affine" {
    for ([_][]const u8{ "", "\"hy41_pack\":{\"expert_bits\":4,\"ranks\":2},", "\"hy41_pack\":{\"kind\":\"affine\"},", "\"hy41_pack\":{\"kind\":\"lossless\",\"expert_bits\":12}," }, [_]Kind{ .affine, .affine, .affine, .lossless }) |key, want| {
        const json = try std.mem.concat(testing.allocator, u8, &.{ "{", key, fixture.config_json[1..] });
        defer testing.allocator.free(json);
        var p: abi.Parsed = .{};
        try testing.expect(parseJson(json, &p).isOk());
        defer freeParsed(&p);
        try testing.expectEqual(want, kind(&p));
    }
}

test "hy41_tp: a load drafts by the drafter's own keys, and without it when they name another form" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(fixture.config_json, &p).isOk());
    defer freeParsed(&p);
    try testing.expectEqual(@hasField(abi.Caps, host_drafts), drafter(&p) != null);
    try testing.expect(draftOn(&p) and p.caps.slot_state);
    try testing.expectEqual([2]u32{ 2, 8 }, .{ p.spec.native_stages, p.spec.native_block });
    const d = drafter(&p).?;
    try testing.expectEqualSlices(u32, &.{ 1, 5 }, d.targets);
    try testing.expectEqual([2]u32{ 245, 8 }, .{ d.mask_id, d.block });
    for ([_][2][]const u8{
        .{ "\"dfly_target_kv_layers\":[1,5]", "\"dfly_target_kv_layers\":[1,4]" },
        .{ "\"dfly_num_hidden_layers\":2", "\"dfly_num_hidden_layers\":3" },
        .{ "\"fuse012\"", "\"fuse0\"" },
        .{ "\"dfly_enable_ihc\":false", "\"dfly_enable_ihc\":true" },
        .{ "\"dfly_attn_causal\":true", "\"dfly_attn_causal\":false" },
        .{ "\"dfly_context_local_window\":null", "\"dfly_context_local_window\":64" },
        .{ "\"dfly_mask_token_id\"", "\"unread\"" },
    }) |k| {
        const json = try std.mem.replaceOwned(u8, testing.allocator, fixture.config_json, k[0], k[1]);
        defer testing.allocator.free(json);
        try testing.expect(!std.mem.eql(u8, json, fixture.config_json));
        var other: abi.Parsed = .{};
        try testing.expect(parseJson(json, &other).isOk());
        defer freeParsed(&other);
        try testing.expect(!draftOn(&other) and drafter(&other) == null and !other.caps.slot_state);
    }
    for ([_][]const u8{ "", "{}", "{\"mtp\":true}", "{\"mtp\":false}" }, [_]bool{ true, true, true, false }) |json, on| try testing.expectEqual(on, draftsAllowed(json));
}

test "hy41_tp: two ranks need whole groups in each half" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(fixture.config_json, &p).isOk());
    defer freeParsed(&p);
    var c = of(&p).*;
    try testing.expect(splits(&c));
    c.moe_intermediate_size = 192;
    try testing.expect(!splits(&c));
}

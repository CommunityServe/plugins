//! glm54_tp's claim and parse (MLX-free): GLM-5.4 (`glm_loop`) as MLX's affine conversions store it.
//!
//! GLM-5.4 is a looped model: `prelude` layers, then `loop` layers run `cycles` times over the same weights, then `coda`
//! layers. Each run of a layer is a visit, and each visit has its own cache entry (78 layers are 106 visits). A pack
//! with `draft_shard` also has the release's draft layer, which guesses tokens for the trunk to check (`src/draft.zig`).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const sliding_ring = kit.config.sliding_ring;

pub const model_types = [_][]const u8{ "glm_loop", "glm_loop_text" };
pub const claims = kit.sdk.claimsByType(&model_types);

pub const max_layers = 128;
/// A tensor rank's worker reads the cache layout into 128 entries.
pub const max_visits = 128;
pub const max_cycles = 4;
/// The shard of the draft layer (`tools/draft_layer.py`), stored as the layer after the trunk's last. A pack without it
/// is served without drafts.
pub const draft_shard = "model-draft.safetensors";
/// A block drafter (`tools/block_drafter.py`) and its own config.json. A pack with both drafts with it, and then leaves
/// the draft layer out.
pub const block_shard = "model-dflash.safetensors";
pub const block_config = "model-dflash.json";
/// The expert banks' scales in Q4_K blocks (`tools/block_scales.py`), read in place of their affine scales.
pub const scales_shard = "model-q4k.safetensors";
/// The most guesses a round checks. A round's rows are then few enough for the forward's combined launches.
pub const max_drafts = 7;
/// The draft layer guesses a token at a time, and a sixth guess has not been worth its row.
const layer_drafts = 5;

/// A drafter of a few layers that guesses a block of tokens at once from the trunk's rows (`src/block.zig`).
pub const Block = struct {
    pub const max_taps = 8;
    pub const max_layers = 8;

    /// The visits after which the trunk's rows are its input, counted from 1.
    taps: [max_taps]u32,
    tap_count: u32,
    /// Tokens in a block: the committed one, then the guesses.
    rows: u32,
    /// The token that stands for a guess in the input.
    blank: u32,
    layers: u32,
    heads: u32,
    kv_heads: u32,
    head: u32,
    dense: u32,
    eps: f32,
    theta: f32,
    /// A row reads the tokens less than this many before its own.
    window: u32,
    /// Values that share a kernel in its convolutions.
    group: u32,
    /// Ids it weighs for each guess, and the width it compares two ids in.
    top: u32,
    rank: u32,

    /// Values a token adds to each layer's entry, for keys and again for values.
    pub fn rowWidth(b: *const Block) u32 {
        return b.kv_heads * b.head;
    }
};

pub const Config = struct {
    vocab: u32,
    hidden: u32,
    dense: u32,
    expert: u32,
    shared: u32,
    layers: u32,
    first_routed: u32,
    heads: u32,
    nope: u32,
    rope: u32,
    v_head: u32,
    q_lora: u32,
    latent: u32,
    experts: u32,
    picked: u32,
    routed_scale: f32,
    index_heads: u32,
    index_dim: u32,
    index_topk: u32,
    prelude: u32,
    loop: u32,
    coda: u32,
    cycles: u32,
    window: u32,
    eps: f32,
    theta: f32,
    /// The layers that select tokens; every other one reads the last selection made before it.
    selects: [max_layers]bool,
    /// Whether the pack has the draft layer, which is then layer `layers` and selects its own tokens.
    drafts: bool = false,
    /// The experts' scales are in Q4_K blocks (`tools/block_scales.py`).
    blocks: bool = false,
    /// The pack's block drafter. `drafts` is then false.
    block: ?Block = null,

    /// The most guesses a round checks.
    pub fn guesses(c: *const Config) u32 {
        return if (c.block) |b| b.rows - 1 else if (c.drafts) layer_drafts else 0;
    }

    pub fn visits(c: *const Config) u32 {
        return c.layers + (c.cycles - 1) * c.loop;
    }

    /// The cache entries: one a visit, then the draft layer's rows and the trunk's outputs it reads, or one for each layer
    /// of the block drafter.
    pub fn entries(c: *const Config) u32 {
        return c.visits() + if (c.block) |b| b.layers else if (c.drafts) @as(u32, 2) else 0;
    }

    pub fn blockEntry(c: *const Config, layer: usize) u32 {
        return c.visits() + @as(u32, @intCast(layer));
    }

    pub fn draftEntry(c: *const Config) u32 {
        return c.visits();
    }

    pub fn outputEntry(c: *const Config) u32 {
        return c.visits() + 1;
    }

    pub const Visit = struct {
        layer: u32,
        /// Zero outside the loop and on its first pass.
        cycle: u32,
    };

    /// Visit `i` in the order they run, which is also the order of the cache entries.
    pub fn visit(c: *const Config, i: u32) Visit {
        if (i < c.prelude) return .{ .layer = i, .cycle = 0 };
        const in = i - c.prelude;
        if (in < c.cycles * c.loop) return .{ .layer = c.prelude + in % c.loop, .cycle = in / c.loop };
        return .{ .layer = i - (c.cycles - 1) * c.loop, .cycle = 0 };
    }

    /// Whether this visit makes a selection and keeps the keys for it. A repeated layer reads its first pass's.
    pub fn picks(c: *const Config, v: Visit) bool {
        return v.cycle == 0 and c.selects[v.layer];
    }

    /// The values a token adds to the entries that keep every row; a repeated visit keeps a window of rows only.
    pub fn rowWidth(c: *const Config) u64 {
        var n: u64 = 0;
        for (0..c.visits()) |i| {
            const v = c.visit(@intCast(i));
            if (v.cycle == 0) n += c.latent + c.rope + if (c.picks(v)) c.index_dim else 0;
        }
        return n + if (c.drafts) c.latent + c.rope + c.index_dim else 0;
    }
};

const Rope = struct { rope_type: []const u8 = "default", rope_theta: f64 = 0, partial_rotary_factor: f64 = 1, mrope_section: []const u32 = &.{} };

const Raw = struct {
    vocab_size: u32 = 0,
    hidden_size: u32 = 0,
    intermediate_size: u32 = 0,
    moe_intermediate_size: u32 = 0,
    n_shared_experts: u32 = 1,
    num_hidden_layers: u32 = 0,
    num_nextn_predict_layers: u32 = 0,
    first_k_dense_replace: u32 = 3,
    mlp_layer_types: ?[]const []const u8 = null,
    num_attention_heads: u32 = 0,
    num_key_value_heads: ?u32 = null,
    qk_nope_head_dim: u32 = 0,
    qk_rope_head_dim: u32 = 0,
    v_head_dim: u32 = 0,
    q_lora_rank: u32 = 0,
    kv_lora_rank: u32 = 0,
    n_routed_experts: u32 = 0,
    num_experts_per_tok: u32 = 0,
    routed_scaling_factor: f32 = 2.5,
    moe_router_dtype: []const u8 = "float32",
    norm_topk_prob: bool = true,
    n_group: u32 = 1,
    topk_group: u32 = 1,
    scoring_func: []const u8 = "sigmoid",
    topk_method: []const u8 = "noaux_tc",
    hidden_act: []const u8 = "silu",
    attention_bias: bool = false,
    tie_word_embeddings: bool = false,
    swiglu_limit: ?f32 = null,
    index_n_heads: u32 = 0,
    index_head_dim: u32 = 0,
    index_topk: u32 = 0,
    indexer_types: []const []const u8 = &.{},
    loop_prelude_layers: u32 = 0,
    loop_layers: u32 = 0,
    loop_cycles: u32 = 0,
    loop_coda_layers: u32 = 0,
    loop_swa_window: u32 = 0,
    rms_norm_eps: f32 = 1e-5,
    rope_interleave: bool = true,
    indexer_rope_interleave: bool = true,
    rope_parameters: Rope = .{},
    max_position_embeddings: u64 = 0,
};

const gpa = std.heap.c_allocator;
const Verdict = abi.Verdict;

fn refuse(comptime why: []const u8) Verdict {
    return Verdict.refuse(.unsupported, "glm54_tp: " ++ why);
}

fn between(x: anytype, lo: @TypeOf(x), hi: @TypeOf(x)) bool {
    return x >= lo and x <= hi;
}

const RawBlock = struct {
    aux_hidden_state_layer_ids: []const u32 = &.{},
    block_size: u32 = 0,
    conv_group_size: u32 = 0,
    conv_kernel_size: u32 = 0,
    draft_vocab_size: u32 = 0,
    mask_token_id: u32 = 0,
    sample_from_anchor: bool = false,
    selector_rank: u32 = 0,
    selector_top_k: u32 = 0,
    sliding_window_non_causal: bool = false,
    speculators_model_type: []const u8 = "",
    transformer_layer_config: struct {
        attention_bias: bool = false,
        head_dim: u32 = 0,
        hidden_act: []const u8 = "",
        hidden_size: u32 = 0,
        intermediate_size: u32 = 0,
        layer_types: []const []const u8 = &.{},
        num_attention_heads: u32 = 0,
        num_hidden_layers: u32 = 0,
        num_key_value_heads: u32 = 0,
        rms_norm_eps: f32 = 0,
        rope_parameters: Rope = .{},
        sliding_window: u32 = 0,
    } = .{},
};

/// The block drafter `json` describes; null when it is not one `src/block.zig` runs beside the trunk `c`.
fn blockOf(a: std.mem.Allocator, json: []const u8, c: *const Config) ?Block {
    const r = std.json.parseFromSliceLeaky(RawBlock, a, json, .{ .ignore_unknown_fields = true }) catch return null;
    const t = r.transformer_layer_config;
    if (!std.mem.eql(u8, r.speculators_model_type, "dflash2") or !std.mem.eql(u8, t.hidden_act, "silu") or t.attention_bias or
        r.sample_from_anchor or !r.sliding_window_non_causal or r.conv_kernel_size != 2 or r.draft_vocab_size != c.vocab or t.hidden_size != c.hidden)
        return null;
    for (t.layer_types) |x| if (!std.mem.eql(u8, x, "sliding_attention")) return null;
    if (!between(r.block_size, 2, 1 + max_drafts) or !between(t.num_hidden_layers, 1, Block.max_layers) or t.layer_types.len != t.num_hidden_layers or
        !between(r.aux_hidden_state_layer_ids.len, 1, Block.max_taps) or !between(t.num_attention_heads, 1, 1024) or
        !between(t.num_key_value_heads, 1, t.num_attention_heads) or t.num_attention_heads % t.num_key_value_heads != 0 or
        !between(t.head_dim, 2, 1024) or t.head_dim % 2 != 0 or !between(t.intermediate_size, 1, 1 << 17) or !between(t.sliding_window, r.block_size + 1, 1 << 16) or
        !between(r.conv_group_size, 1, c.hidden) or c.hidden % r.conv_group_size != 0 or !between(r.selector_top_k, 2, c.vocab - 1) or
        !between(r.selector_rank, 1, 1 << 14) or r.mask_token_id >= c.vocab or !(t.rms_norm_eps > 0 and t.rms_norm_eps < 1))
        return null;
    const rp = t.rope_parameters;
    if (!std.mem.eql(u8, rp.rope_type, "default") or !between(rp.rope_theta, 1, 1e12)) return null;
    var b: Block = .{
        .taps = @splat(0),
        .tap_count = @intCast(r.aux_hidden_state_layer_ids.len),
        .rows = r.block_size,
        .blank = r.mask_token_id,
        .layers = t.num_hidden_layers,
        .heads = t.num_attention_heads,
        .kv_heads = t.num_key_value_heads,
        .head = t.head_dim,
        .dense = t.intermediate_size,
        .eps = t.rms_norm_eps,
        .theta = @floatCast(rp.rope_theta),
        .window = t.sliding_window,
        .group = r.conv_group_size,
        .top = r.selector_top_k,
        .rank = r.selector_rank,
    };
    var last: u32 = 0;
    for (r.aux_hidden_state_layer_ids, b.taps[0..b.tap_count]) |x, *y| {
        if (x <= last or x > c.visits()) return null;
        last = x;
        y.* = x;
    }
    return b;
}

fn isAffine(q: std.json.Value) bool {
    if (q != .object) return false;
    const mode = q.object.get("mode") orelse return true;
    return mode == .string and std.mem.eql(u8, mode.string, "affine");
}

/// Field `k`; a null in the JSON counts as missing.
fn field(m: std.json.ObjectMap, k: []const u8) ?std.json.Value {
    const v = m.get(k) orelse return null;
    return if (v == .null) null else v;
}

/// Null when the weights are plain or affine-quantized: the loader reads each tensor's own bits and group.
fn quantRefusal(root: std.json.ObjectMap) ?Verdict {
    const q = field(root, "quantization") orelse
        return if (field(root, "quantization_config") == null) null else refuse("reads MLX's affine conversions of GLM-5.4 only (config.json `quantization`), not the release's FP8 weights");
    if (!isAffine(q)) return refuse("a quantization mode other than affine");
    var it = q.object.iterator();
    while (it.next()) |kv| if (kv.value_ptr.* == .object and !isAffine(kv.value_ptr.*)) return refuse("a layer quantized in a mode other than affine");
    return null;
}

pub fn parse(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) Verdict {
    _ = settings_json;
    if (span != null) return refuse("no layer split");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, a, config_json.slice(), .{}) catch return Verdict.refuse(.failed, "glm54_tp: config.json does not parse");
    if (doc != .object) return Verdict.refuse(.failed, "glm54_tp: config.json is not an object");
    if (quantRefusal(doc.object)) |v| return v;
    const text = field(doc.object, "text_config") orelse doc;
    if (text != .object) return Verdict.refuse(.failed, "glm54_tp: text_config is not an object");
    const r = std.json.parseFromValueLeaky(Raw, a, text, .{ .ignore_unknown_fields = true }) catch
        return Verdict.refuse(.failed, "glm54_tp: a config.json field has the wrong type or range");

    if (!between(r.vocab_size, 2, 1 << 20) or !between(r.hidden_size, 1, 1 << 15) or !between(r.intermediate_size, 1, 1 << 17) or
        !between(r.moe_intermediate_size, 1, 1 << 16) or !between(r.n_shared_experts, 1, 8) or !between(r.num_hidden_layers, 1, max_layers) or
        !between(r.num_attention_heads, 1, 256) or !between(r.qk_nope_head_dim, 1, 1024) or !between(r.qk_rope_head_dim, 2, 1024) or
        !between(r.v_head_dim, 1, 1024) or !between(r.q_lora_rank, 1, 1 << 14) or !between(r.kv_lora_rank, 1, 1 << 14) or
        !between(r.n_routed_experts, 1, 4096) or !between(r.num_experts_per_tok, 1, r.n_routed_experts) or
        !between(r.index_n_heads, 1, 256) or !between(r.index_head_dim, 1, 1024) or !between(r.index_topk, 1, 1 << 20) or
        !between(r.loop_swa_window, 1, 1 << 16) or !between(r.max_position_embeddings, 1, 1 << 24) or
        !(r.rms_norm_eps > 0 and r.rms_norm_eps < 1) or !std.math.isFinite(r.routed_scaling_factor))
        return Verdict.refuse(.failed, "glm54_tp: config.json dimensions out of range");
    if (r.num_key_value_heads) |n| if (n != r.num_attention_heads) return refuse("num_key_value_heads other than num_attention_heads");
    if (!std.mem.eql(u8, r.scoring_func, "sigmoid") or !std.mem.eql(u8, r.topk_method, "noaux_tc") or !r.norm_topk_prob or r.n_group != 1 or r.topk_group != 1 or !std.mem.eql(u8, r.moe_router_dtype, "float32"))
        return refuse("an expert router other than ungrouped sigmoid scores in F32, normalized over the picked experts");
    if (!std.mem.eql(u8, r.hidden_act, "silu") or r.attention_bias or r.tie_word_embeddings) return refuse("an activation, attention bias or tied head GLM-5.4 does not have");
    if (r.swiglu_limit) |x| if (x > 0) return refuse("a clamped SwiGLU");
    const rp = r.rope_parameters;
    if (!std.mem.eql(u8, rp.rope_type, "default") or rp.partial_rotary_factor != 1 or !between(rp.rope_theta, 1, 1e12) or !r.rope_interleave or !r.indexer_rope_interleave)
        return refuse("a rope other than the default one over adjacent pairs");
    // Text gives the three axes one position, so the sections only have to cover the rope.
    if (rp.mrope_section.len != 0) {
        var pairs: u64 = 0;
        for (rp.mrope_section) |n| pairs += if (n == 0) 1 << 32 else n;
        if (rp.mrope_section.len != 3 or pairs * 2 != r.qk_rope_head_dim) return refuse("mrope sections that do not cover the rope");
    }
    if (r.qk_rope_head_dim % 2 != 0 or r.index_head_dim < r.qk_rope_head_dim or !std.math.isPowerOfTwo(r.index_head_dim))
        return refuse("an indexer head narrower than the rope, or not a power of two wide");
    if (!between(r.loop_cycles, 1, max_cycles) or r.loop_layers == 0) return refuse("a loop of no layers or of too many cycles");
    if (@as(u64, r.loop_prelude_layers) + r.loop_layers + r.loop_coda_layers != r.num_hidden_layers) return refuse("loop regions that do not add up to the layers");
    if (r.num_hidden_layers + (r.loop_cycles - 1) * r.loop_layers + 2 > max_visits) return refuse("too many visits");

    var c: Config = .{
        .vocab = r.vocab_size,
        .hidden = r.hidden_size,
        .dense = r.intermediate_size,
        .expert = r.moe_intermediate_size,
        .shared = r.moe_intermediate_size * r.n_shared_experts,
        .layers = r.num_hidden_layers,
        .first_routed = @min(r.first_k_dense_replace, r.num_hidden_layers),
        .heads = r.num_attention_heads,
        .nope = r.qk_nope_head_dim,
        .rope = r.qk_rope_head_dim,
        .v_head = r.v_head_dim,
        .q_lora = r.q_lora_rank,
        .latent = r.kv_lora_rank,
        .experts = r.n_routed_experts,
        .picked = r.num_experts_per_tok,
        .routed_scale = r.routed_scaling_factor,
        .index_heads = r.index_n_heads,
        .index_dim = r.index_head_dim,
        .index_topk = r.index_topk,
        .prelude = r.loop_prelude_layers,
        .loop = r.loop_layers,
        .coda = r.loop_coda_layers,
        .cycles = r.loop_cycles,
        .window = r.loop_swa_window,
        .eps = r.rms_norm_eps,
        .theta = @floatCast(rp.rope_theta),
        .selects = @splat(false),
    };
    // A pack may list its draft layer after the trunk's.
    if (r.indexer_types.len < r.num_hidden_layers) return refuse("indexer_types does not name every layer");
    for (r.indexer_types[0..r.num_hidden_layers], c.selects[0..r.num_hidden_layers]) |t, *full| {
        full.* = std.mem.eql(u8, t, "full");
        if (!full.* and !std.mem.eql(u8, t, "shared")) return refuse("an indexer type other than full and shared");
    }
    if (!c.selects[0]) return refuse("a first layer without an indexer of its own");
    c.blocks = dir.has(scales_shard);
    if (dir.has(block_shard)) {
        const json = a.alloc(u8, 1 << 16) catch return Verdict.refuse(.failed, "glm54_tp: out of memory");
        var why: Verdict = .ok;
        const text_ = dir.readFile(block_config, json, &why) orelse return why;
        c.block = blockOf(a, text_, &c) orelse return refuse("a block drafter other than a DFlash 2 made for this model");
        if (c.entries() > max_visits) return refuse("too many visits");
    }
    c.drafts = c.block == null and r.num_nextn_predict_layers == 1 and c.layers < max_layers and c.layers >= c.first_routed and c.hidden % 2 == 0 and dir.has(draft_shard);
    if (c.drafts) c.selects[c.layers] = true;
    if (r.mlp_layer_types) |types| {
        if (types.len < r.num_hidden_layers) return refuse("mlp_layer_types does not name every layer");
        for (types[0..r.num_hidden_layers], 0..) |t, i| {
            if (!std.mem.eql(u8, t, if (i < c.first_routed) "dense" else "sparse")) return refuse("dense layers other than the first first_k_dense_replace");
        }
    }

    var p: abi.Parsed = .{
        .caps = .{
            // A prompt is read at its last row at most: 8,192 rows' logits are 2.4 GB, half of them sent by the other rank.
            .prompt_last_row = true,
            .batches_decode = true,
            .tensor_batched = true,
            // Each slot's rows stay in its own cache.
            .batch_pads_kv = false,
            .moe = true,
            .prefix_cache = true,
            .tensor_drafts = c.guesses() > 0,
        },
    };
    if (c.guesses() > 0) p.spec = .{ .native_stages = 1, .native_block = 1 + c.guesses() };
    p.shell = .{
        .vocab_size = c.vocab,
        .hidden_size = c.hidden,
        .intermediate_size = c.dense,
        // The host sizes its caches by this.
        .num_hidden_layers = c.entries(),
        .num_attention_heads = c.heads,
        .num_key_value_heads = 1,
        .head_dim = c.latent + c.rope,
        .num_experts_per_tok = c.picked,
        .moe_intermediate_size = c.expert,
        .max_position_embeddings = r.max_position_embeddings,
        .context_cap = r.max_position_embeddings,
        .act_dtype = .bf16,
        .model_type = .of("glm_loop"),
    };
    if (!readEos(field(doc.object, "eos_token_id") orelse field(text.object, "eos_token_id"), &p.shell)) return refuse("eos_token_id is not a few token ids");
    p.chat.thinking_default = .on;
    p.chat.effort_vocab = .glm5;
    p.cache.sliding_ring = sliding_ring.rows(@max(c.window, if (c.block) |b| b.window else 0));
    if (!stub) kit.generation.apply(dir, &p.shell);
    const own = gpa.create(Config) catch return Verdict.refuse(.failed, "glm54_tp: out of memory");
    own.* = c;
    p.private = own;
    out.* = p;
    return .ok;
}

fn readEos(v: ?std.json.Value, s: *abi.Shell) bool {
    const one = v orelse return true;
    const ids: []const std.json.Value = if (one == .array) one.array.items else &.{one};
    if (ids.len > s.eos.len) return false;
    for (ids, s.eos[0..ids.len]) |id, *slot| {
        if (id != .integer) return false;
        slot.* = std.math.cast(u32, id.integer) orelse return false;
        if (slot.* >= s.vocab_size) return false;
    }
    s.eos_count = @intCast(ids.len);
    return true;
}

pub fn freeParsed(p: *abi.Parsed) callconv(.c) void {
    if (p.private) |c| gpa.destroy(@as(*Config, @ptrCast(@alignCast(c))));
    p.private = null;
}

pub fn of(p: *const abi.Parsed) *const Config {
    return @ptrCast(@alignCast(p.private.?));
}

/// One entry a visit: a compressed row and its rope key, with the indexer's key where the visit selects. A repeated
/// visit reads its own rows through the loop's window only, so its entry keeps no more than that.
pub fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    if (span != null) return 0;
    const c = of(p);
    const n = @min(c.entries(), cap);
    for (out[0..n], 0..) |*l, i| {
        if (i >= c.visits()) {
            if (c.block) |b| {
                l.* = .{ .kind = .sliding, .window = b.window, .kv_heads = 1, .k_dim = b.rowWidth(), .v_dim = b.rowWidth() };
                continue;
            }
            // The draft layer keeps every row; of the trunk's outputs, two halves a row, only the last ones are read.
            l.* = if (i == c.draftEntry())
                .{ .kind = .full, .kv_heads = 1, .k_dim = c.latent + c.rope, .v_dim = c.index_dim }
            else
                .{ .kind = .sliding, .window = c.window, .kv_heads = 1, .k_dim = c.hidden / 2, .v_dim = c.hidden / 2 };
            continue;
        }
        const v = c.visit(@intCast(i));
        const picks = c.picks(v);
        l.* = .{
            .kind = if (v.cycle == 0) .full else .sliding,
            .window = if (v.cycle == 0) 0 else c.window,
            .kv_heads = 1,
            .k_dim = if (picks) c.latent + c.rope else c.latent,
            .v_dim = if (picks) c.index_dim else c.rope,
        };
    }
    return n;
}

// ── tests ──

const testing = std.testing;
pub const tiny_json = @embedFile("src/fixtures/config.json");

fn parseJson(json: []const u8, out: *abi.Parsed) Verdict {
    return parseBeside(json, &.{}, out);
}

fn parseBeside(json: []const u8, comptime others: []const kit.sdk.fixture.File, out: *abi.Parsed) Verdict {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &([_]kit.sdk.fixture.File{.{ .name = "config.json", .bytes = json }} ++ others[0..others.len].*) };
    return parse(&mem.packDir(), .of(json), .{}, null, true, out);
}

test "glm54_tp config: the loop's layers are visited twice, and only first visits keep every row" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(tiny_json, &p).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    // Two prelude layers, three looped twice, two coda layers.
    try testing.expectEqual(@as(u32, 10), c.visits());
    const layers = [_]u32{ 0, 1, 2, 3, 4, 2, 3, 4, 5, 6 };
    const cycles = [_]u32{ 0, 0, 0, 0, 0, 1, 1, 1, 0, 0 };
    var lay: [max_visits]abi.LayerCache = undefined;
    try testing.expectEqual(@as(u32, 10), layout(&p, null, &lay, lay.len));
    var width: u64 = 0;
    for (layers, cycles, lay[0..10], 0..) |l, k, e, i| {
        try testing.expectEqual(Config.Visit{ .layer = l, .cycle = k }, c.visit(@intCast(i)));
        try testing.expectEqual(if (k == 0) abi.LayerKind.full else .sliding, e.kind);
        try testing.expectEqual(if (k == 0) @as(u32, 0) else 4, e.window);
        if (k == 0) width += e.k_dim + e.v_dim;
    }
    try testing.expectEqual(width, c.rowWidth());
    try testing.expectEqual(@as(u32, 32), lay[3].v_dim); // selects
    try testing.expectEqual(@as(u32, 16), lay[6].v_dim); // the same layer again
}

test "glm54_tp config: a pack with the draft layer's shard drafts, and keeps two more entries for it" {
    const json = try std.mem.replaceOwned(u8, testing.allocator, tiny_json, "\"num_nextn_predict_layers\": 0", "\"num_nextn_predict_layers\": 1");
    defer testing.allocator.free(json);
    try testing.expect(!std.mem.eql(u8, json, tiny_json));
    var plain: abi.Parsed = .{};
    try testing.expect(parseJson(json, &plain).isOk());
    defer freeParsed(&plain);
    try testing.expect(!plain.caps.tensor_drafts and plain.spec.native_stages == 0 and plain.shell.num_hidden_layers == 10);
    var p: abi.Parsed = .{};
    try testing.expect(parseBeside(json, &.{.{ .name = draft_shard, .bytes = "" }}, &p).isOk());
    defer freeParsed(&p);
    try testing.expect(p.caps.tensor_drafts and p.spec.native_stages == 1 and p.spec.native_block == 1 + layer_drafts);
    const c = of(&p);
    try testing.expectEqual(@as(u32, 12), p.shell.num_hidden_layers);
    try testing.expectEqual(of(&plain).rowWidth() + c.latent + c.rope + c.index_dim, c.rowWidth());
    var lay: [max_visits]abi.LayerCache = undefined;
    try testing.expectEqual(@as(u32, 12), layout(&p, null, &lay, lay.len));
    try testing.expectEqual(abi.LayerKind.full, lay[c.draftEntry()].kind);
    try testing.expectEqual(abi.LayerKind.sliding, lay[c.outputEntry()].kind);
    try testing.expectEqual(c.hidden, lay[c.outputEntry()].k_dim + lay[c.outputEntry()].v_dim);
}

const tiny_block = @embedFile("src/fixtures/block.json");

test "glm54_tp config: a block drafter goes before the draft layer, and keeps an entry a layer" {
    const json = try std.mem.replaceOwned(u8, testing.allocator, tiny_json, "\"num_nextn_predict_layers\": 0", "\"num_nextn_predict_layers\": 1");
    defer testing.allocator.free(json);
    var p: abi.Parsed = .{};
    try testing.expect(parseBeside(json, &.{
        .{ .name = draft_shard, .bytes = "" },
        .{ .name = block_shard, .bytes = "" },
        .{ .name = block_config, .bytes = tiny_block },
    }, &p).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    const b = c.block.?;
    try testing.expect(!c.drafts and p.caps.tensor_drafts and p.spec.native_block == 4);
    try testing.expectEqual(@as(u32, 12), p.shell.num_hidden_layers);
    // The longer of the two windows decides what the server keeps of every window.
    try testing.expectEqual(sliding_ring.rows(12), p.cache.sliding_ring);
    var lay: [max_visits]abi.LayerCache = undefined;
    try testing.expectEqual(@as(u32, 12), layout(&p, null, &lay, lay.len));
    for (0..b.layers) |i| {
        const e = lay[c.blockEntry(i)];
        try testing.expect(e.kind == .sliding and e.window == 12 and e.kv_heads == 1 and e.k_dim == 32 and e.v_dim == 32);
    }
}

test "glm54_tp config: a block drafter this forward would run wrongly is refused" {
    const Case = struct { from: []const u8, to: []const u8 };
    inline for ([_]Case{
        .{ .from = "\"dflash2\"", .to = "\"dflash\"" },
        .{ .from = "\"block_size\": 4", .to = "\"block_size\": 9" },
        .{ .from = "\"block_size\": 4", .to = "\"block_size\": 1" },
        .{ .from = "\"conv_kernel_size\": 2", .to = "\"conv_kernel_size\": 3" },
        .{ .from = "\"conv_group_size\": 16", .to = "\"conv_group_size\": 24" },
        .{ .from = "\"draft_vocab_size\": 320", .to = "\"draft_vocab_size\": 300" },
        .{ .from = "\"mask_token_id\": 300", .to = "\"mask_token_id\": 320" },
        .{ .from = "\"sample_from_anchor\": false", .to = "\"sample_from_anchor\": true" },
        .{ .from = "\"sliding_window_non_causal\": true", .to = "\"sliding_window_non_causal\": false" },
        .{ .from = "\"hidden_size\": 128", .to = "\"hidden_size\": 64" },
        .{ .from = "\"num_hidden_layers\": 2", .to = "\"num_hidden_layers\": 3" },
        .{ .from = "\"num_key_value_heads\": 2", .to = "\"num_key_value_heads\": 3" },
        .{ .from = "\"hidden_act\": \"silu\"", .to = "\"hidden_act\": \"gelu\"" },
        .{ .from = "\"sliding_window\": 12", .to = "\"sliding_window\": 0" },
        .{ .from = "\"rope_type\": \"default\"", .to = "\"rope_type\": \"yarn\"" },
        .{ .from = "  10\n", .to = "  11\n" }, // a visit the trunk does not have
        .{ .from = "  8,\n", .to = "  5,\n" }, // the same visit twice
    }) |x| {
        const about = comptime blk: {
            @setEvalBranchQuota(100_000);
            const at = std.mem.indexOf(u8, tiny_block, x.from).?;
            break :blk tiny_block[0..at] ++ x.to ++ tiny_block[at + x.from.len ..];
        };
        var p: abi.Parsed = .{};
        const v = parseBeside(tiny_json, &.{ .{ .name = block_shard, .bytes = "" }, .{ .name = block_config, .bytes = about } }, &p);
        errdefer std.debug.print("{s}: {s}\n", .{ x.to, v.why.slice() });
        try testing.expect(!v.isOk() and p.private == null and std.mem.indexOf(u8, v.why.slice(), "block drafter") != null);
    }
    // A shard without its config.json.
    var p: abi.Parsed = .{};
    try testing.expect(!parseBeside(tiny_json, &.{.{ .name = block_shard, .bytes = "" }}, &p).isOk() and p.private == null);
}

test "glm54_tp config: the released shape is 106 visits and 93 KB of kept rows a token" {
    var c: Config = undefined;
    c.layers = 78;
    c.prelude = 26;
    c.loop = 28;
    c.coda = 24;
    c.cycles = 2;
    c.latent = 512;
    c.rope = 64;
    c.index_dim = 128;
    c.selects = @splat(false);
    c.drafts = false;
    c.block = null;
    for (0..21) |i| c.selects[i * 3] = true;
    try testing.expectEqual(@as(u32, 106), c.visits());
    try testing.expectEqual(Config.Visit{ .layer = 53, .cycle = 0 }, c.visit(53));
    try testing.expectEqual(Config.Visit{ .layer = 26, .cycle = 1 }, c.visit(54));
    try testing.expectEqual(Config.Visit{ .layer = 77, .cycle = 0 }, c.visit(105));
    try testing.expectEqual(@as(u64, 78 * 576 + 21 * 128), c.rowWidth());
}

test "glm54_tp config: a pack this forward would read wrongly is refused by name" {
    const Case = struct { from: []const u8, to: []const u8, why: []const u8 };
    for ([_]Case{
        .{ .from = "\"loop_coda_layers\": 2", .to = "\"loop_coda_layers\": 3", .why = "add up" },
        .{ .from = "\"scoring_func\": \"sigmoid\"", .to = "\"scoring_func\": \"softmax\"", .why = "router" },
        .{ .from = "\"rope_type\": \"default\"", .to = "\"rope_type\": \"yarn\"", .why = "rope" },
        .{ .from = "\"mode\": \"affine\"", .to = "\"mode\": \"mxfp4\"", .why = "affine" },
        .{ .from = "\"quantization\"", .to = "\"quantization_config\"", .why = "FP8" },
        .{ .from = "\"index_head_dim\": 32", .to = "\"index_head_dim\": 8", .why = "narrower" },
        .{ .from = "\"index_head_dim\": 32", .to = "\"index_head_dim\": 48", .why = "power of two" },
        .{ .from = "\"moe_router_dtype\": \"float32\"", .to = "\"moe_router_dtype\": \"bfloat16\"", .why = "router" },
        .{ .from = "\"hidden_size\": 128", .to = "\"hidden_size\": 0", .why = "out of range" },
        .{ .from = "\"loop_swa_window\": 4", .to = "\"loop_swa_window\": -4", .why = "wrong type or range" },
        .{ .from = "\"num_hidden_layers\": 7", .to = "\"num_hidden_layers\": 4000000000", .why = "out of range" },
    }) |x| {
        const json = try std.mem.replaceOwned(u8, testing.allocator, tiny_json, x.from, x.to);
        defer testing.allocator.free(json);
        try testing.expect(!std.mem.eql(u8, json, tiny_json));
        var p: abi.Parsed = .{};
        const v = parseJson(json, &p);
        errdefer std.debug.print("{s}: {s}\n", .{ x.to, v.why.slice() });
        try testing.expect(!v.isOk() and p.private == null);
        try testing.expect(std.mem.indexOf(u8, v.why.slice(), x.why) != null);
    }
}

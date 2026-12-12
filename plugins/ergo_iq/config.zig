//! Amazon Ergo's claims and parse. MLX-free (discovery runs it with no device): this
//! file and everything it imports may not reach `src/mlx/`, `src/engines/`, `src/host/`
//! or `src/kernels/` — the build checks the import closure.
//!
//! Ergo is a 1.106 T-parameter MoE: 64 layers, 256 routed experts over 63 of them
//! (layer 0 is dense), top-8 routing, plus an always-on shared expert. Three things
//! here are Ergo's own and have no analogue in the Qwen/DeepSeek plugins:
//!
//!   * HYBRID ATTENTION. `global_attention_every_n_layers: 4` with
//!     `local_attention_window: 512` gives 16 full-attention layers and 48 sliding
//!     ones, interleaved 3 sliding : 1 full. The derived `layer_types` below is what
//!     the cache layout reads. NOTE the trap this walked into during development:
//!     transformers' `sdpa_attention_forward` never reads `sliding_window`, so a
//!     reference forward that trusts the mask helpers gets `None` and silently runs
//!     full attention over the whole sequence. Whatever computes the window here has
//!     to actually apply it.
//!
//!   * LEARNED RESIDUAL BLENDS. `post_attention_residual.scale` and
//!     `post_ffn_residual.scale` are per-hidden-dimension gates, not norms:
//!     `sigmoid(w)*branch + sqrt(1+sigmoid(w))*exp(-0.5*softplus(w))*residual`.
//!     Hyper-connection shaped; `qwen4_exp`'s hcRead/hcWrite is the nearest machinery.
//!
//!   * NO DELTA-ENCODED NORMS. `ErgoRMSNorm` is `F.rms_norm(h, shape, weight, eps)` —
//!     a direct multiply — and the weight is declared f32 and applied in f32 before
//!     rounding to the activation dtype. The `+1` folding the house applies to
//!     Qwen3.8/Qwen4Exp must NOT be applied here; doing it would be silent noise.
//!     Every norm in the checkpoint is F32 and stays F32 in the pack.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const sdk = kit.sdk;

pub const model_types = [_][]const u8{"ergo"};

pub const plugin = sdk.plugin.Plugin{
    .name = "ergo_iq",
    .kind = .model,
    .claims = &model_types,
};

/// Claim only MLX iQ-converted packs, by marker: the converter writes
/// `ergo-quant.json` beside the shards. The upstream `ergo` plugin claims
/// every Ergo pack by type for the MXFP4/EXL3 formats; a marker claim
/// outranks it for exactly the packs this plugin can load (standard MLX
/// affine triples), and never fires on theirs.
pub fn claims(model_type: abi.Str, config_json: abi.Str, dir: *const abi.PackDir) callconv(.c) kit.abi.common.Claim {
    _ = config_json;
    if (!std.mem.eql(u8, model_type.slice(), model_types[0])) return .no;
    return if (dir.has("ergo-quant.json")) .by_marker else .no;
}

/// Ergo's own fields, read by its bill and its load.
pub const Config = struct {
    vocab_size: u32,
    hidden_size: u32,
    num_hidden_layers: u32,
    rms_norm_eps: f32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    num_experts: u32,
    num_experts_per_tok: u32,
    moe_intermediate_size: u32,
    shared_intermediate_size: u32,
    first_dense_intermediate_size: u32,
    num_dense_blocks: u32,
    global_attention_every_n_layers: u32,
    local_attention_window: u32,
    moe_routed_scaling_factor: f32,
    /// The sliding layers' rope base. The full layers are NoPE and ignore it.
    rope_theta: f32,
    /// Per layer: true where attention is global (full), false where it slides.
    layer_is_global: []bool,
    /// Per layer: true where the FFN is the dense block (layer 0 only here).
    layer_is_dense: []bool,
    /// Per layer: true where attention has rotary position. ONLY the sliding layers
    /// do — `ErgoConfig.convert_rope_params_to_dict` maps `full_attention` to `None`
    /// ("Flat checkpoint parameters describe sliding attention. Full attention uses no
    /// position embeddings"), so the 16 global layers are NoPE. Roping them is the
    /// mistake every other decoder plugin would make by default.
    layer_has_rope: []bool,
    /// The sliding layers' rope rotates ADJACENT PAIRS (`x[..., ::2]` / `x[..., 1::2]`),
    /// which is mlx's `traditional=true`, not the NeoX split-halves `DecoderAttention`
    /// hardcodes. Carried as a field so the forward cannot pick the wrong convention by
    /// reaching for the shared block.
    rope_interleaved: bool = true,
};

/// config.json as written, every field bounds-checked before use (config JSON is untrusted).
const Raw = struct {
    vocab_size: u32 = 0,
    hidden_size: u32 = 0,
    num_hidden_layers: u32 = 0,
    num_attention_heads: u32 = 0,
    num_key_value_heads: u32 = 0,
    head_dim: u32 = 0,
    rms_norm_eps: f32 = 0,
    rope_theta: f64 = 0,
    max_position_embeddings: u64 = 0,
    num_experts: u32 = 0,
    num_experts_per_tok: u32 = 0,
    moe_intermediate_size: u32 = 0,
    shared_intermediate_size: u32 = 0,
    first_dense_intermediate_size: u32 = 0,
    num_dense_blocks: u32 = 0,
    global_attention_every_n_layers: u32 = 0,
    local_attention_window: u32 = 0,
    moe_routed_scaling_factor: f64 = 0,
    moe_expert_output_rms_norm: bool = false,
    moe_routing_method: []const u8 = "",
    tie_word_embeddings: bool = true,
    bos_token_id: ?u32 = null,
    eos_token_id: ?u32 = null,
    pad_token_id: ?u32 = null,
};

const GenerationConfig = struct {
    temperature: ?f32 = null,
    top_p: ?f32 = null,
    top_k: ?i32 = null,
};

const gpa = std.heap.c_allocator;

pub fn parse(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
    _ = settings_json;
    _ = span;
    const raw = std.json.parseFromSlice(Raw, gpa, config_json.slice(), .{ .ignore_unknown_fields = true }) catch
        return abi.Verdict.refuse(.failed, "ergo: config.json does not parse");
    defer raw.deinit();
    const r = raw.value;

    // Dimensions. 262144 = 2^18 vocab and 8192 hidden are the shipped values; the
    // ceilings leave room for a sibling without accepting a nonsense one.
    if (r.vocab_size == 0 or r.vocab_size > 1 << 21 or
        r.hidden_size == 0 or r.hidden_size > 1 << 15 or
        r.num_hidden_layers == 0 or r.num_hidden_layers > 256 or
        !(r.rms_norm_eps > 0) or !(r.rms_norm_eps < 1e-2))
        return abi.Verdict.refuse(.failed, "ergo: config.json dimensions out of range");

    if (r.num_attention_heads == 0 or r.num_key_value_heads == 0 or
        r.num_attention_heads % r.num_key_value_heads != 0 or r.head_dim == 0 or
        r.head_dim > 1 << 12)
        return abi.Verdict.refuse(.failed, "ergo: config.json attention geometry out of range");

    // MoE. top-8 of 256 with a 4096 intermediate is the shipped shape.
    if (r.num_experts == 0 or r.num_experts > 1 << 12 or
        r.num_experts_per_tok == 0 or r.num_experts_per_tok > r.num_experts or
        r.moe_intermediate_size == 0 or r.moe_intermediate_size > 1 << 17 or
        r.shared_intermediate_size == 0)
        return abi.Verdict.refuse(.failed, "ergo: config.json MoE geometry out of range");

    // The quantized pack groups along the input dim at 64, so every width the engine
    // has to solve from packed geometry must be a multiple of it.
    if (r.moe_intermediate_size % 64 != 0 or r.shared_intermediate_size % 64 != 0 or
        r.first_dense_intermediate_size % 64 != 0)
        return abi.Verdict.refuse(.failed, "ergo: an intermediate size is not a multiple of 64");

    if (r.global_attention_every_n_layers == 0 or r.global_attention_every_n_layers > r.num_hidden_layers or
        r.local_attention_window == 0 or r.local_attention_window > r.max_position_embeddings)
        return abi.Verdict.refuse(.failed, "ergo: config.json hybrid-attention geometry out of range");

    if (r.num_dense_blocks > r.num_hidden_layers)
        return abi.Verdict.refuse(.failed, "ergo: num_dense_blocks exceeds num_hidden_layers");

    // Only sigmoid top-k routing is implemented; `deepseek` is the only load-balance
    // strategy the router bias in the checkpoint was trained under. Refuse by name
    // rather than silently serving a different router.
    if (r.moe_routing_method.len > 0 and !std.mem.eql(u8, r.moe_routing_method, "sigmoid_topk"))
        return abi.Verdict.refuse(.unsupported, "ergo: moe_routing_method is not sigmoid_topk");
    if (!(r.moe_routed_scaling_factor > 0) or !(r.moe_routed_scaling_factor < 64))
        return abi.Verdict.refuse(.failed, "ergo: moe_routed_scaling_factor out of range");
    // The sliding layers' rope base; the full layers are NoPE. A missing or degenerate
    // base would silently rope at 1.0 (no rotation), so refuse it.
    if (!(r.rope_theta > 1) or !(r.rope_theta < 1e9))
        return abi.Verdict.refuse(.failed, "ergo: rope_theta out of range");

    var p: abi.Parsed = .{
        .caps = .{
            // The batched tick is written (per-slot rope + appendRows KV reads in
            // attentionBatched); the base decl must agree — conformance runs
            // `batched_rows` whenever the caps declare it.
            .batches_decode = true,
            .moe = true,
            // The DSpark sidecar (`Ergo-dspark`, taps at target layers
            // 1/16/31/46/61) drafts against this target; the forward already
            // fills `capture_layers` every layer via run.capture.
            .dflash_capture = true,
            .prompt_last_row = true,
            // 1M positions of context: the engine's generic cap is shorter.
            .long_ctx = true,
        },
    };
    p.shell = .{
        .vocab_size = r.vocab_size,
        .hidden_size = r.hidden_size,
        .intermediate_size = r.moe_intermediate_size,
        .num_hidden_layers = r.num_hidden_layers,
        .num_attention_heads = r.num_attention_heads,
        .num_key_value_heads = r.num_key_value_heads,
        .head_dim = r.head_dim,
        .num_experts_per_tok = r.num_experts_per_tok,
        .moe_intermediate_size = r.moe_intermediate_size,
        .max_position_embeddings = r.max_position_embeddings,
        .context_cap = r.max_position_embeddings,
        .act_dtype = .bf16,
        .model_type = abi.Str.of(model_types[0]),
    };
    // The checkpoint carries bos 2 / eos 1 / pad 0. `mergeEosTokens` makes the eos
    // additive with generation_config.json's, so both belong here.
    if (r.bos_token_id) |b| p.shell.bos = @intCast(b);
    if (r.eos_token_id) |e| {
        p.shell.eos[0] = e;
        p.shell.eos_count = 1;
    }

    if (!stub) {
        var buf: [4096]u8 = undefined;
        var why: abi.Verdict = .{};
        if (dir.readFile("generation_config.json", &buf, &why)) |bytes| {
            const g = std.json.parseFromSlice(GenerationConfig, gpa, bytes, .{ .ignore_unknown_fields = true }) catch
                return abi.Verdict.refuse(.failed, "ergo: generation_config.json does not parse");
            defer g.deinit();
            if (g.value.temperature) |t| p.shell.gen.temperature = t;
            if (g.value.top_p) |v| p.shell.gen.top_p = v;
            if (g.value.top_k) |k| p.shell.gen.top_k = k;
        }
    }

    const cfg = gpa.create(Config) catch return abi.Verdict.refuse(.failed, "ergo: out of memory");
    errdefer gpa.destroy(cfg);
    const n = r.num_hidden_layers;
    const is_global = gpa.alloc(bool, n) catch return abi.Verdict.refuse(.failed, "ergo: out of memory");
    errdefer gpa.free(is_global);
    const is_dense = gpa.alloc(bool, n) catch return abi.Verdict.refuse(.failed, "ergo: out of memory");
    errdefer gpa.free(is_dense);
    const has_rope = gpa.alloc(bool, n) catch return abi.Verdict.refuse(.failed, "ergo: out of memory");
    errdefer gpa.free(has_rope);
    // transformers derives exactly this: layer 3, 7, 11, ... are full attention
    // (`global_attention_every_n_layers: 4`), and the first `num_dense_blocks` layers
    // carry the dense FFN. Deriving it here keeps the cache layout and the forward
    // reading one source of truth instead of re-deriving it twice.
    for (0..n) |i| {
        is_global[i] = (i + 1) % r.global_attention_every_n_layers == 0;
        is_dense[i] = i < r.num_dense_blocks;
        // The inverse of `layer_is_global`: only the sliding layers carry rotary
        // position. `full_attention` maps to `None` in Ergo's rope_parameters, so the
        // 16 global layers are NoPE (AGENTS.md trap 7).
        has_rope[i] = !is_global[i];
    }
    cfg.* = .{
        .vocab_size = r.vocab_size,
        .hidden_size = r.hidden_size,
        .num_hidden_layers = n,
        .rms_norm_eps = r.rms_norm_eps,
        .num_attention_heads = r.num_attention_heads,
        .num_key_value_heads = r.num_key_value_heads,
        .head_dim = r.head_dim,
        .num_experts = r.num_experts,
        .num_experts_per_tok = r.num_experts_per_tok,
        .moe_intermediate_size = r.moe_intermediate_size,
        .shared_intermediate_size = r.shared_intermediate_size,
        .first_dense_intermediate_size = r.first_dense_intermediate_size,
        .num_dense_blocks = r.num_dense_blocks,
        .global_attention_every_n_layers = r.global_attention_every_n_layers,
        .local_attention_window = r.local_attention_window,
        .moe_routed_scaling_factor = @floatCast(r.moe_routed_scaling_factor),
        .rope_theta = @floatCast(r.rope_theta),
        .layer_is_global = is_global,
        .layer_is_dense = is_dense,
        .layer_has_rope = has_rope,
        .rope_interleaved = true,
    };
    p.private = cfg;
    out.* = p;
    return .ok;
}

pub fn freeParsed(p: *abi.Parsed) callconv(.c) void {
    if (p.private) |c| {
        const cfg: *Config = @ptrCast(@alignCast(c));
        gpa.free(cfg.layer_is_global);
        gpa.free(cfg.layer_is_dense);
        gpa.free(cfg.layer_has_rope);
        gpa.destroy(cfg);
    }
    p.private = null;
}

pub fn of(p: *const abi.Parsed) *const Config {
    return @ptrCast(@alignCast(p.private.?));
}

// ── tests ──

const testing = std.testing;
const fixture = sdk.fixture;

/// The shipped config, trimmed to what the parse reads.
const ERGO_CONFIG =
    \\{"model_type":"ergo","architectures":["ErgoForCausalLM"],"vocab_size":262144,
    \\ "hidden_size":8192,"intermediate_size":4096,"moe_intermediate_size":4096,
    \\ "shared_intermediate_size":8192,"first_dense_intermediate_size":32768,
    \\ "num_dense_blocks":1,"num_hidden_layers":64,"num_attention_heads":64,
    \\ "num_key_value_heads":8,"head_dim":128,"rms_norm_eps":1e-12,"rope_theta":1000000.0,
    \\ "max_position_embeddings":1048576,"num_experts":256,"num_experts_per_tok":8,
    \\ "global_attention_every_n_layers":4,"local_attention_window":512,
    \\ "moe_routed_scaling_factor":2.8284271247461903,"moe_routing_method":"sigmoid_topk",
    \\ "moe_expert_output_rms_norm":true,"tie_word_embeddings":false,
    \\ "bos_token_id":2,"eos_token_id":1,"pad_token_id":0}
;

fn parseFiles(files: []const fixture.File, stub: bool, out: *abi.Parsed) abi.Verdict {
    const mem: fixture.MemDir = .{ .files = files };
    const dir = mem.packDir();
    return parse(&dir, abi.Str.of(files[0].bytes), .{}, null, stub, out);
}

test "ergo config: the shipped config parses, and the hybrid/dense layout is derived" {
    var p: abi.Parsed = .{};
    try testing.expect(parseFiles(&.{.{ .name = "config.json", .bytes = ERGO_CONFIG }}, true, &p).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    try testing.expectEqual(@as(u32, 262144), c.vocab_size);
    try testing.expectEqual(@as(u32, 64), c.num_hidden_layers);
    try testing.expectEqual(@as(u32, 256), c.num_experts);
    try testing.expectEqual(@as(u32, 8), c.num_experts_per_tok);
    try testing.expect(p.caps.moe);
    try testing.expect(p.caps.long_ctx);
    try testing.expectEqual(@as(u64, 1048576), p.shell.context_cap);
    try testing.expectEqual(@as(i64, 2), p.shell.bos);
    try testing.expectEqual(@as(u32, 1), p.shell.eos[0]);

    // 16 global of 64, at indices 3, 7, ... 63 — matching transformers' layer_types.
    var n_global: u32 = 0;
    for (c.layer_is_global, 0..) |g, i| {
        if (g) n_global += 1;
        try testing.expectEqual(g, (i + 1) % 4 == 0);
    }
    try testing.expectEqual(@as(u32, 16), n_global);

    // Rope is the INVERSE of global: the 16 full layers are NoPE, the 48 sliding ones
    // carry it (AGENTS.md trap 7). Getting this backwards ropes a rotation the model
    // never saw into a sixth of the layers, silently.
    var n_rope: u32 = 0;
    for (c.layer_has_rope, c.layer_is_global) |hp, g| {
        try testing.expectEqual(hp, !g);
        if (hp) n_rope += 1;
    }
    try testing.expectEqual(@as(u32, 48), n_rope);
    try testing.expect(c.rope_interleaved);
    try testing.expect(c.layer_is_dense[0]);
    try testing.expect(!c.layer_is_dense[1]);
    var n_dense: u32 = 0;
    for (c.layer_is_dense) |d| n_dense += @intFromBool(d);
    try testing.expectEqual(@as(u32, 1), n_dense);
}

test "ergo config: out-of-range geometry and a non-sigmoid router are refused by name" {
    // dimensions
    inline for (.{
        "{\"vocab_size\":0,\"hidden_size\":8192}",
        "{\"vocab_size\":262144,\"hidden_size\":99999999}",
        "{\"num_hidden_layers\":0}",
        "{\"rms_norm_eps\":0}",
        "{\"rms_norm_eps\":0.5}",
    }) |json| {
        var p: abi.Parsed = .{};
        const v = parseFiles(&.{.{ .name = "config.json", .bytes = json }}, true, &p);
        try testing.expect(!v.isOk() and v.why.len > 0 and p.private == null);
    }
    // attention: GQA must divide, head_dim bounded
    inline for (.{
        "{\"num_attention_heads\":0,\"num_key_value_heads\":8,\"head_dim\":128}",
        "{\"num_attention_heads\":64,\"num_key_value_heads\":7,\"head_dim\":128}",
        "{\"num_attention_heads\":64,\"num_key_value_heads\":8,\"head_dim\":0}",
    }) |json| {
        var p: abi.Parsed = .{};
        const v = parseFiles(&.{.{ .name = "config.json", .bytes = json }}, true, &p);
        try testing.expect(!v.isOk() and p.private == null);
    }
    // moe: top-k past the expert count, and a width the quantizer cannot group
    inline for (.{
        "{\"num_experts\":256,\"num_experts_per_tok\":0}",
        "{\"num_experts\":256,\"num_experts_per_tok\":257}",
        "{\"moe_intermediate_size\":4098}",
        "{\"shared_intermediate_size\":8191}",
    }) |json| {
        var p: abi.Parsed = .{};
        const v = parseFiles(&.{.{ .name = "config.json", .bytes = json }}, true, &p);
        try testing.expect(!v.isOk() and p.private == null);
    }
    // hybrid attention geometry
    inline for (.{
        "{\"global_attention_every_n_layers\":0}",
        "{\"global_attention_every_n_layers\":65}",
        "{\"local_attention_window\":0}",
    }) |json| {
        var p: abi.Parsed = .{};
        const v = parseFiles(&.{.{ .name = "config.json", .bytes = json }}, true, &p);
        try testing.expect(!v.isOk() and p.private == null);
    }
    // a router this plugin does not implement is `unsupported`, not a silent swap
    {
        var p: abi.Parsed = .{};
        const v = parseFiles(&.{.{ .name = "config.json", .bytes = "{\"moe_routing_method\":\"softmax\"}" }}, true, &p);
        try testing.expect(!v.isOk());
    }
    // broken JSON
    inline for (.{ "{\"vocab_size\":262144", "[]" }) |json| {
        var p: abi.Parsed = .{};
        const v = parseFiles(&.{.{ .name = "config.json", .bytes = json }}, true, &p);
        try testing.expect(!v.isOk() and v.why.len > 0 and p.private == null);
    }
}

test "ergo config: the stub parse reads config.json only; the full parse adds generation_config.json" {
    const files = [_]fixture.File{
        .{ .name = "config.json", .bytes = ERGO_CONFIG },
        .{ .name = "generation_config.json", .bytes = "{\"temperature\":1.0,\"top_p\":0.99}" },
    };
    var stub: abi.Parsed = .{};
    try testing.expect(parseFiles(&files, true, &stub).isOk());
    defer freeParsed(&stub);
    try testing.expect(std.math.isNan(stub.shell.gen.temperature));
    var full: abi.Parsed = .{};
    try testing.expect(parseFiles(&files, false, &full).isOk());
    defer freeParsed(&full);
    try testing.expectEqual(@as(f32, 1.0), full.shell.gen.temperature);
    try testing.expectEqual(@as(f32, 0.99), full.shell.gen.top_p);
}

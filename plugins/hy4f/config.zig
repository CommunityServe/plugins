//! hy4f's claim, parse, cache layout and bill, MLX-free: Tencent Hy4-flash (`model_type` `hy_v4_flash`), text only.
//! `text_config` is read as exllamav3's `HyV4FlashConfig` reads it (`architecture/hy_v4_flash.py`, our parity oracle);
//! a variant the forward does not model is refused `unsupported` by name.
//! copied_from: CommunityServe/plugins plugins/inkling2/config.zig (`field`, `int`, `float`, `boolIs`, the
//! parse's shell and eos block, `freeParsed`, `of`); edits: Hy4's fields, layer types from `layer_types` /
//! `swa_pattern`, the latent cache layout, the bill.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const bill_kit = @import("src/bill_kit.zig");
const engram_table = @import("src/engram/table.zig");

pub const model_types = [_][]const u8{"hy_v4_flash"};
pub const claims = kit.sdk.claimsByType(&model_types);

pub const max_layers = 128;
/// The streams the hyper-connections keep (`hc_mult`); the forward is written for 4.
pub const hc_streams = 4;

/// The EXL3 codebooks of the packs the fused finishes read (exllamav3's `quantization_config.codebook`): mcg
/// (OpensourceWTF/Hy4-flash-exl3's packs) and mul1 (turboderp/Hy4-flash-exl3's), the codebooks turboexl3_hy4f serves
pub const Codebook = enum { mcg, mul1 };

pub const Config = struct {
    vocab_size: u32,
    hidden_size: u32,
    num_hidden_layers: u32,
    rms_norm_eps: f32,
    /// Indexed (`deepseek_sparse_attention`) layers; the rest slide.
    indexed: [max_layers]bool = @splat(false),
    /// Dense SwiGLU MLP layers (`mlp_layer_types` "dense"); the rest are MoE.
    dense_mlp: [max_layers]bool = @splat(false),
    /// Layers an Engram memory precedes (zero-based: `engram_layer_ids` are one-based).
    engram: [max_layers]bool = @splat(false),
    fast_head: bool = false,
    bf16_kvb: bool = false,
    dfly_batch_head: bool = false,
    draft_bits: u32 = 0,
    draft_head_bits: u32 = 0,
    /// Query heads of an indexed and of a sliding layer.
    heads: u32,
    swa_heads: u32,
    q_lora_rank: u32,
    kv_lora_rank: u32,
    qk_nope: u32,
    qk_rope: u32,
    v_head: u32,
    /// Keys a sliding query reads, its own included (HF `sliding_window`).
    sliding_window: u32,
    theta_indexed: f32,
    theta_sliding: f32,
    // The compressed indexer.
    idx_heads: u32,
    idx_head_dim: u32,
    idx_ratio: u32,
    idx_group_topk: u32,
    // Hyper-connections.
    hc_eps: f32,
    hc_magnitude: f32,
    // MLP / MoE.
    intermediate_size: u32,
    moe_intermediate_size: u32,
    /// The routed experts' width between `routed_expert_down_proj` and `routed_expert_up_proj`.
    routed_hidden: u32,
    num_experts: u32,
    top_k: u32,
    routed_scale: f32,
    /// The routed experts' SwiGLU limit (exllamav3: `min(silu(g), L) * clamp(u, -L, L)`); 0 = none.
    swiglu_limit: f32,
    bos: i64 = -1,
    pad: u32 = 0,
    /// The Engram lookup's flattened width ((max_ngram - 1) x n_embed_per_ngram; 1536 on Hy4).
    engram_width: u32 = 0,
    /// The pack's DFly drafter, served where its config names one (`Options.dfly`); null = no drafter (the engine's
    /// PLD runs).
    dfly: ?Dfly = null,
    /// The pack's EXL3 codebook (`exl3Codebook`: an exllamav3 `quantization_config`'s `codebook`); null for a pack
    /// without one (a dense pack). The load hands it to the fused finishes (gate_fused.zig `useCodebook`): every
    /// turboexl3 call of theirs decodes with it, the codebook turboexl3_hy4f's linears hold.
    codebook: ?Codebook = null,
    /// A Hy4.1 pack requires native affine expert banks at every routed layer.
    requires_affine_experts: bool = false,
    /// The SSD row codec. Projection kernels depend on weight dtype, independent of the codec.
    engram_int8: bool = false,
    /// The options the parse took (`parseWith`); `configFor` derives a load's from them.
    opts: Options = .{},
    /// HY4F_PF_RESIDENT_WHAT (a memory-for-compute trade, exact; read at parse, `residentWhatOf`): every layer's
    /// linear_gate and o_proj W_hat decoded once at the load and kept (turboexl3's resident trunk, `dense.residentArm` in
    /// this plugin's turboexl3: the per-call dequantize's bytes, so every output's), billed in the resident bytes
    /// (`whatResidentBytes`). On by default on a machine of `resident_what_min_ram` physical RAM or more (David,
    /// 2026-12-01: a machine rule, keyed on hw.memsize, never on the prompt), off below; =1 forces it on, =0 off.
    pf_resident_what: bool = false,
    /// The pack's activation dtype (`bill_kit.actDtype`: the config's `torch_dtype` or `dtype`, bf16 when it names
    /// none): `Shell.act_dtype`, and the element size of a KV width that follows it (`kvStore`).
    act_dtype: abi.DType = .bf16,
    /// The indexer's pooled group keys kept in the cache, one `.ssm` state per indexed layer (`model.cachedGroupKeys`);
    /// off, every forward pools them afresh.
    idx_cache: bool = false,
    /// The prompt pass's cadence, buffer reuse, router and selection depth (`Switches`).
    sw: Switches = .{},
    /// The variant `Model.sparse_sk`'s prompt kernel runs in (`sparse_sk.Occ`, `model.Model.sk_occ`; exact: the base
    /// kernel's words).
    sk_occ: SkOcc = .{},
    /// At a prompt's rows an attention layer's gate, a turboexl3_hy4f EXL3 linear, runs MLX's sigmoid and its product
    /// with o in its own finish, o_proj reading that product (`gate_fused.run`); the chain's words.
    gate_fused: bool = false,
    /// At a prompt's rows the shared expert's and the dense MLP's SwiGLU, its gate and up turboexl3_hy4f EXL3 linears,
    /// runs in up's finish, the down linear reading h (`swiglu_fused.run`); the chain's words.
    swiglu_fused: bool = false,
    /// The drafter's bf16 or fp16 linears (as stored) on the plugin's small-M GEMV (`src/small_gemv.zig`) in place of
    /// MLX's matmul (the sum reordered, the output MLX's class in that dtype); off, MLX's.
    dfly_gemv: bool = false,
    /// At a prompt's rows an attention layer's q_b, a turboexl3_hy4f EXL3 linear, runs MLX's rope of each head's rope
    /// dims in its own finish, q in f32 (`qb_rope.run`); the chain's words.
    qb_rope_fused: bool = false,
    /// Each Engram layer's key and value projections kept bf16 as stored (one joined weight, no f32 copies) and its
    /// update at 1 ..= 6 rows in three launches (`engram/fused.zig`: the sums reordered, the elementwise steps MLX's);
    /// prompt rows widen the weight in the call and run MLX's op chain as with the option off.
    engram_gemv: bool = false,
    /// The Engram's table rows of a prompt's next chunk read into its LRU while this chunk runs (`engram_hook.Ahead`,
    /// `store.Store.readAhead`; the prompt from `CacheHooks.resume_prompt`), so a chunk's own read-ahead finds them
    /// there; the same rows, the same values. Off, each chunk reads its rows when it starts.
    engram_ahead: bool = false,
    /// (With `Model.kvb_pf`) a prompt chunk's absorb and un-absorb on kv_b take `kvb_mix`'s tile kernel where its tiling
    /// serves; `kvb_nax`'s words.
    kvb_tile: bool = false,
    /// (With `kvb_tile`; exact: the tile kernel's words) the un-absorb's tile launches in the kernel's 32-bit offset
    /// variant (`kvb_mix.Switches.tile_occ`, kernels/kvb_tile.metal's OCC 1): its staged A elements and B
    /// fragments addressed by 32-bit element offsets in place of 64-bit strides. The absorb's query launch keeps the
    /// base tile kernel.
    kvb_occ: bool = false,
    /// `HY4F_PF_KVB_HALF=1` (NOT EXACT, off by default; `pfFlag`; with `kvb_tile`): the prompt chunks' kv_b tile launches
    /// (the absorb's query and the un-absorb) on fp16 operands, f32 accumulation (`kvb_mix.Switches.half`,
    /// kernels/kvb_tile.metal's HM 1).
    pf_kvb_half: bool = false,
    /// (With `Model.verify_idx` and `Model.pf_host`, where MLX's f32 matmuls run its NAX GEMMs; exact) a decode or
    /// verify forward's indexer logits in the score GEMM's launch with the heads' sum as its epilogue
    /// (`idx_sel.s2Logits`), then the top-k writing the clamped slots and their validity (`idx_sel.topkCv`), in place
    /// of the score matmul, `idx_sel.headSum`, the top-k, `maximum` and `greater_equal`.
    idx_s2: bool = false,
    /// (Where MLX's f32 matmuls run its NAX GEMMs; exact) a verify forward's (2 to 8 rows) indexer q projection from the
    /// stored bf16 or fp16 weight (`idx_sel.qProj`, the weight kept beside its f32 copy, which the prompt's and one-row
    /// forwards still read) in place of MLX's matmul on the f32 copy.
    idx_qbf16: bool = false,
    /// (With `idx_cache`, where MLX's f32 matmuls run its NAX GEMMs; exact) where a group completes, the kept group
    /// keys' re-pool (`model.groupKeysAt`'s ops) and the concat with the kept prefix in one launch
    /// (`idx_sel.poolKeys`).
    idx_poolf: bool = false,
    /// (With `idx_cache`; exact) the kept group keys as a buffer in the cache's state, the re-pooled groups written into
    /// it in place (MLX's slice update takes the buffer over), no prefix copy (`model.cachedGroupKeysInPlace`);
    /// `idx_s2`'s score launch reads the buffer whole.
    idx_pooli: bool = false,
    /// Each Engram layer's update at prompt rows (7 and more) on the prologue and epilogue kernels around MLX's own two
    /// matmuls (`engram/fused.zig` `prompt`: each sum MLX's in MLX's order, each elementwise step MLX's), on the joined
    /// weight under `engram_gemv`, else on the f32 copies; off, MLX's op chain.
    engram_pf: bool = false,
    /// Each MoE layer's router fp16 as stored (transposed once, no f32 copy), its logits in MLX's kernel for the shape
    /// reading the fp16 (`router_nax.zig`); the composed router's logits bit for bit.
    router_nax: bool = false,
    /// With the fused finishes, each fused finish at a prompt's rows runs in one launch with its linear's product
    /// (turboexl3's pg2 at its Hy4 tiles, `t3.hy4f_pg2.serve` in this plugin's turboexl3: z never in device memory)
    /// where pg2 has the shape's tile and MLX runs its regular kernel, the same launches as without it elsewhere; the
    /// chain's words.
    pg2_arms: bool = false,
    /// At a prompt's rows the shared expert's down, a turboexl3_hy4f EXL3 linear, runs the add of the routed experts'
    /// up and the MLP post-norm in its finish (`norm_fused.rms`); the chain's words.
    addnorm_fused: bool = false,
    /// (With `qb_rope_fused`) at a prompt's rows q_a, a turboexl3_hy4f EXL3 linear, runs the q norm and q_b's prepare
    /// in its finish (`norm_fused.qnorm`), q_b's rope finish reading the prepared rows in pg2's launch; only where pg2
    /// takes q_b's shape; the chain's words.
    qnorm_fused: bool = false,
    /// At a prompt's rows kv_a, a turboexl3_hy4f EXL3 linear, runs the kv norm and k_pe's rope in its finish
    /// (`norm_fused.kvnorm`); the chain's words.
    kvnorm_fused: bool = false,
    /// (With `swiglu_fused`) at a prompt's rows the shared expert's SwiGLU finish writes the down linear's prepared rows
    /// (`norm_fused.downPrep`; `downPrepAt`: not layer 0's dense MLP, where pg2 on the plain rows is faster), the down
    /// (an EXL3 linear) reading them; the chain's words.
    down_prep_fused: bool = false,
    /// (With `gate_fused`) at a prompt's rows the gate's finish writes o_proj's prepared rows (`norm_fused.gatePrep`:
    /// turboexl3's linearGateMulPrep), o_proj (an EXL3 linear) reading them by `linear`'s prefill tail with pg2 and
    /// split K at its tiles (`norm_fused.prepared`); the chain's words.
    gate_prep_fused: bool = false,

    pub fn engramCount(c: *const Config) u32 {
        var n: u32 = 0;
        for (c.engram[0..c.num_hidden_layers]) |e| n += @intFromBool(e);
        return n;
    }

    pub fn headsOf(c: *const Config, layer: u32) u32 {
        return if (c.indexed[layer]) c.heads else c.swa_heads;
    }
    pub fn thetaOf(c: *const Config, layer: u32) f32 {
        return if (c.indexed[layer]) c.theta_indexed else c.theta_sliding;
    }
    pub fn qkHead(c: *const Config) u32 {
        return c.qk_nope + c.qk_rope;
    }
    /// Keys up to which an indexed query reads every earlier key (`compressed_indexer_candidate_topk`).
    pub fn candidate(c: *const Config) u32 {
        return c.idx_group_topk * c.idx_ratio;
    }
    pub fn indexedCount(c: *const Config) u32 {
        var n: u32 = 0;
        for (c.indexed[0..c.num_hidden_layers]) |f| n += @intFromBool(f);
        return n;
    }
    /// The rows a sliding layer's ring keeps: its window plus the engine's slack for a prompt chunk.
    pub fn ring(c: *const Config) u32 {
        return c.sliding_window + 2048;
    }
    /// An indexed layer's cache row: the kv_a-normed latent and the roped key (`k`), the indexer's normed token key (`v`).
    pub fn indexedK(c: *const Config) u32 {
        return c.kv_lora_rank + c.qk_rope;
    }
    pub fn indexedV(c: *const Config) u32 {
        return c.idx_head_dim;
    }
    /// A sliding layer's cache row: the latent (`k`) and the roped key (`v`); the same 576 values as an indexed
    /// layer's `k`, split so neither side is empty.
    pub fn slidingK(c: *const Config) u32 {
        return c.kv_lora_rank;
    }
    pub fn slidingV(c: *const Config) u32 {
        return c.qk_rope;
    }
};

// ── the forward's options ──

/// The prompt pass's settings (`Config.sw`). Each level gives the same values as its 0 (src/pf_test.zig).
pub const Switches = struct {
    /// (`model.promptEnd`) 0 evaluates each prompt layer's output and waits for it; 1 hands every prompt layer's output
    /// to the GPU without the host's wait (as glm53f's prompt cadence does), at the cut points 0 has.
    cadence: u8 = 0,
    /// (`src/pf_reuse.zig`) 0 leaves MLX's cache limit alone; 3 raises it, by `reuseCap`, through one run of every
    /// layer from layer 0 of a prompt forward of 2048 rows or more, so a layer takes back the buffers the layers before
    /// it freed; the run is carried across a prompt's consecutive prompt forwards and ended at its last chunk (the
    /// prompt's length from `CacheHooks.resume_prompt`; without it no run carries).
    reuse: u8 = 0,
    /// (`model.routeKit`) the MoE router on the kit's fused kernel (`moeRouterTopK`, one launch) in place of the
    /// composed f32 chain (`model.route`): the same experts in the same slot order and the same weights, bit for bit
    /// (MLX's GPU argpartition is its merge sort; src/router_kit_test.zig).
    router_kit: bool = false,
    /// (`model.selectRows` under `Model.pf_host`; 1 to `max_sel_depth`) after handing selection piece `i` to the GPU
    /// the host waits for piece `i - sel_depth`, so up to `sel_depth` pieces run while it builds the next. 1 waits on
    /// the piece before. The same kernels in the same order on one stream. The working set carries the pieces in flight
    /// (`selectionBytes`).
    sel_depth: u8 = 1,
};

/// The prompt cadence's depth (`Switches.cadence` 1, `model.promptEnd`): before it commits a layer the host waits for
/// the layer `prompt_inflight` + 1 layers back, so at most `prompt_inflight` + 1 layers' work is on the GPU at once, and
/// the working set prices that many layers (`forwardBytes`). Chosen by measurement: the smallest depth whose prompt
/// speed holds against the unbounded cadence.
pub const prompt_inflight: u32 = 1;

/// The deepest `Switches.sel_depth`: MLX waits for a command buffer once more than 10 are in flight
/// (transforms.cpp `MAX_ACTIVE_TASKS`), and a selection piece commits up to two.
pub const max_sel_depth: u8 = 8;

/// Every option of the forward, as the parse and the load set it (`options`). `served` is what the plugin runs. The
/// default (every option off) is the composed MLX op chain that each fused path is proved against: the tests start
/// from it and turn on the options they prove. Each field's effect is documented where it lands (`Config`, `Switches`,
/// `Dfly`, `model.Model`, `engram.store.Options`).
pub const Options = struct {
    idx_cache: bool = false,
    sw: Switches = .{},
    sk_occ: SkOcc = .{},
    gate_fused: bool = false,
    swiglu_fused: bool = false,
    qb_rope_fused: bool = false,
    addnorm_fused: bool = false,
    qnorm_fused: bool = false,
    kvnorm_fused: bool = false,
    down_prep_fused: bool = false,
    gate_prep_fused: bool = false,
    pg2_arms: bool = false,
    router_nax: bool = false,
    kvb_tile: bool = false,
    kvb_occ: bool = false,
    idx_s2: bool = false,
    idx_qbf16: bool = false,
    idx_poolf: bool = false,
    idx_pooli: bool = false,
    engram_gemv: bool = false,
    engram_ahead: bool = false,
    engram_pf: bool = false,
    /// `engram.store.Options.adopt` (with `engram_ahead`).
    engram_adopt: bool = false,
    /// The pack's drafter, where its config names one.
    dfly: bool = false,
    dfly_gemv: bool = false,
    dfly_sparse: bool = false,
    dfly_lean: bool = false,
    dfly_kvb16: bool = false,
    dfly_rows: bool = false,
    // `model.Model`'s, set by the load.
    hc_fused: bool = false,
    hc_onepass: bool = false,
    attn_sparse: bool = false,
    sparse_sk: bool = false,
    pf_host: bool = false,
    idx_kernels: bool = false,
    verify_attn: bool = false,
    verify_idx: bool = false,
    verify_gemm: bool = false,
    kvb_mix: bool = false,
    kvb_pf: bool = false,
    // The lossy decode profile (opt-in; never in `served`): `Dfly.typical`. The plugin's parse reads it from the
    // environment (`lossyFromEnv`).
    dfly_typical: f32 = 0,

    /// The configuration the plugin serves.
    pub const served: Options = .{
        .idx_cache = true,
        .sw = .{ .cadence = 1, .reuse = 3, .router_kit = true, .sel_depth = 2 },
        .sk_occ = SkOcc.served,
        .gate_fused = true,
        .swiglu_fused = true,
        .qb_rope_fused = true,
        .addnorm_fused = true,
        .qnorm_fused = true,
        .kvnorm_fused = true,
        .down_prep_fused = true,
        .gate_prep_fused = true,
        .pg2_arms = true,
        .router_nax = true,
        .kvb_tile = true,
        .kvb_occ = true,
        .idx_s2 = true,
        .idx_qbf16 = true,
        .idx_poolf = true,
        .idx_pooli = true,
        .engram_gemv = true,
        .engram_ahead = true,
        .engram_pf = true,
        .engram_adopt = true,
        .dfly = true,
        .dfly_gemv = true,
        .dfly_sparse = true,
        .dfly_lean = true,
        .dfly_kvb16 = true,
        .dfly_rows = true,
        .hc_fused = true,
        .hc_onepass = true,
        .attn_sparse = true,
        .sparse_sk = true,
        .pf_host = true,
        .idx_kernels = true,
        .verify_attn = true,
        .verify_idx = true,
        .verify_gemm = true,
        .kvb_mix = true,
        .kvb_pf = true,
    };
};

/// The options the next parse and load take: `Options.served` in the plugin; in a test binary every option off, which
/// each test changes for the paths it proves (and puts back).
pub var options: Options = if (@import("builtin").is_test) .{} else Options.served;

/// Why `o` cannot load, or null: an option that builds on another needs it.
pub fn optionsConflict(o: *const Options) ?[]const u8 {
    if (o.qnorm_fused and !o.qb_rope_fused) return "hy4f: the fused q norm needs the fused q_b rope (q_b's rope finish keeps pg2's launch from the prepared rows)";
    if (o.down_prep_fused and !o.swiglu_fused) return "hy4f: the fused down prepare needs the fused SwiGLU (the SwiGLU finish writes the down linear's prepared rows)";
    if (o.gate_prep_fused and !o.gate_fused) return "hy4f: the fused o_proj prepare needs the fused gate (the gate's finish writes o_proj's prepared rows)";
    if (o.kvb_tile and !o.kvb_pf) return "hy4f: kv_b's tile kernel needs kv_b's prompt-chunk kernels";
    if (o.kvb_occ and !o.kvb_tile) return "hy4f: kv_b's 32-bit offset tile variant needs kv_b's tile kernel";
    if (o.sw.sel_depth < 1 or o.sw.sel_depth > max_sel_depth) return "hy4f: the selection depth is outside 1 to 8";
    if (o.sw.cadence > 1 or (o.sw.reuse != 0 and o.sw.reuse != 3)) return "hy4f: a prompt pass level outside its range";
    if (!std.math.isFinite(o.dfly_typical) or o.dfly_typical < 0) return "hy4f: the typical acceptance delta is not a finite number of 0 or more";
    return null;
}

/// `o`'s parse-level options into `c` (not the kept group keys, which shape the cache layout, nor the drafter's, which
/// its parse reads).
pub fn applyOptions(c: *Config, o: Options) void {
    c.sw = o.sw;
    c.gate_fused = o.gate_fused;
    c.swiglu_fused = o.swiglu_fused;
    c.dfly_gemv = o.dfly_gemv;
    c.qb_rope_fused = o.qb_rope_fused;
    c.engram_gemv = o.engram_gemv;
    c.engram_ahead = o.engram_ahead;
    c.engram_pf = o.engram_pf;
    c.router_nax = o.router_nax;
    c.pg2_arms = o.pg2_arms;
    c.addnorm_fused = o.addnorm_fused;
    c.qnorm_fused = o.qnorm_fused;
    c.kvnorm_fused = o.kvnorm_fused;
    c.down_prep_fused = o.down_prep_fused;
    c.gate_prep_fused = o.gate_prep_fused;
    c.sk_occ = o.sk_occ;
    c.kvb_tile = o.kvb_tile;
    c.kvb_occ = o.kvb_occ;
    c.idx_s2 = o.idx_s2;
    c.idx_qbf16 = o.idx_qbf16;
    c.idx_poolf = o.idx_poolf;
    c.idx_pooli = o.idx_pooli;
}

/// The kind of the stream a load runs on, as the host states it (`LoadCtx.stream_kind`). The load reads it; the bill and
/// the resident bytes get no stream on the stock ABI, so they price the GPU kind the engine serves on.
pub const StreamKind = abi.StreamKind;

/// The options a load on a `kind` stream runs: `o` on the GPU. Off it every fused path declines to the composed MLX
/// ops, since each launches Metal kernels; the kept group keys (which shape the cache layout the parse declared, and
/// run on MLX's ops) and the drafter stay.
pub fn effective(o: Options, kind: StreamKind) Options {
    return switch (kind) {
        .gpu => o,
        .cpu => .{ .idx_cache = o.idx_cache, .dfly = o.dfly, .dfly_typical = o.dfly_typical },
    };
}

/// `c` as a load on a `kind` stream runs it: its options `effective` for the stream. The load builds from it and the
/// bill (`residentFor`) counts it, so the two agree.
pub fn configFor(c: Config, kind: StreamKind) Config {
    const e = effective(c.opts, kind);
    var r = c;
    applyOptions(&r, e);
    if (r.dfly) |*d| {
        d.sparse = e.dfly_sparse;
        d.lean = e.dfly_lean;
        d.kvb16 = e.dfly_kvb16;
        d.rows = e.dfly_rows;
        d.typical = e.dfly_typical;
    }
    r.opts = e;
    return r;
}

/// A lossy on/off option (`HY4F_PF_KVB_HALF`; NOT EXACT, off by default): unset, empty or `0` off, `1` on; any other value
/// error.Hy4fPfFlag (the load is refused by name).
pub fn pfFlag(v: ?[]const u8) !bool {
    const s = v orelse return false;
    if (s.len == 0 or std.mem.eql(u8, s, "0")) return false;
    if (std.mem.eql(u8, s, "1")) return true;
    return error.Hy4fPfFlag;
}

test "hy4f pf flag: HY4F_PF_KVB_HALF reads 1 (unset, empty and 0: off); anything else refuses by name" {
    try std.testing.expect(!try pfFlag(null));
    for ([_][]const u8{ "", "0" }) |v| try std.testing.expect(!try pfFlag(v));
    try std.testing.expect(try pfFlag("1"));
    for ([_][]const u8{ "2", "01", "on", "true", " 1", "1 " }) |v| try std.testing.expectError(error.Hy4fPfFlag, pfFlag(v));
}

/// The resident bytes of a load of `c` on a `kind` stream, each buffer at MLX's allocation size: the stored tensors the
/// load reads (`s.all`, the walk: `storedOf`) less those it frees for its own copies, the copies it makes
/// (`derivedHeld`), the drafter's (`dflyHeld`); then the Engram's LRU (`lru` where the pack has Engram layers, in host
/// RAM).
pub fn residentFor(c: *const Config, kind: StreamKind, s: *const Stored, lru: u64) u64 {
    const r = configFor(c.*, kind);
    const k = derivedHeld(&r, s);
    const d = dflyHeld(&r, s);
    const engram_lru: u64 = if (r.engramCount() > 0) lru else 0;
    const what: u64 = if (r.pf_resident_what and kind == .gpu) whatResidentBytes(&r) else 0;
    const head: u64 = if (c.fast_head) alloc(@as(u64, c.vocab_size) * c.hidden_size * 2) else 0;
    const extra: u64 = if (c.dfly) |dc| blk: {
        // Conservative bounds including MLX allocation rounding and the dense load-time overlap.
        const body = if (c.draft_bits > 0) dc.file_bytes + 128 * 16384 else 0;
        const vocab = if (c.draft_head_bits > 0) alloc(@as(u64, c.vocab_size) * c.hidden_size * 2) + 3 * 16384 else 0;
        break :blk body + vocab;
    } else 0;
    return (s.all.a_stored + k.plus + d.plus + engram_lru + what + head + extra) -| (k.minus + d.minus);
}

/// The physical RAM `pf_resident_what`'s default keys on: 96 GiB (a 96 GB Mac's hw.memsize).
pub const resident_what_min_ram: u64 = 96 << 30;

/// HY4F_PF_RESIDENT_WHAT's value on a machine of `ram` bytes of physical RAM: `1` on, `0` off; unset or empty the
/// machine rule (on at `resident_what_min_ram` or more); anything else is refused.
pub fn residentWhatOf(env: ?[]const u8, ram: u64) error{BadResidentWhat}!bool {
    const v = env orelse "";
    if (v.len == 0) return ram >= resident_what_min_ram;
    if (std.mem.eql(u8, v, "0")) return false;
    if (std.mem.eql(u8, v, "1")) return true;
    return error.BadResidentWhat;
}

/// The machine's physical RAM in bytes (hw.memsize, the kit's `system` reading of total RAM on Darwin); 0 elsewhere or
/// on a failed query (so the default stays off).
pub fn physicalRam() u64 {
    if (comptime !@import("builtin").os.tag.isDarwin()) return 0;
    var v: u64 = 0;
    var len: usize = @sizeOf(u64);
    if (std.c.sysctlbyname("hw.memsize", @ptrCast(&v), &len, null, 0) != 0) return 0;
    return v;
}

/// The kept W_hat of `pf_resident_what`: each layer's linear_gate (hidden -> H v) and o_proj (H v -> hidden) as f16
/// [in, out], one MLX buffer each.
pub fn whatResidentBytes(c: *const Config) u64 {
    var n: u64 = 0;
    for (0..c.num_hidden_layers) |l| {
        const w: u64 = @as(u64, c.hidden_size) * c.headsOf(@intCast(l)) * c.v_head * 2;
        n += 2 * alloc(w);
    }
    return n;
}

// ── the DFly2 drafter ──

pub const max_dfly_layers = 8;
pub const dfly_file = "dfly.safetensors";
/// A sharded pack's index (`dfly_file` beside it is outside it: `Dfly.own_file`).
const index_file = "model.safetensors.index.json";
/// Drafts a round proposes: the verify is the bonus token and these (vLLM's `num_speculative_tokens`).
pub const dfly_drafts = 5;
/// The draft block's rows and the verify's width: the bonus token, then `dfly_drafts` mask tokens.
pub const dfly_block = dfly_drafts + 1;
pub const dfly21_drafts = 7;
pub const max_dfly_block = dfly21_drafts + 1;

pub const LogitCorrection = struct {
    intermediate_size: u32,
    rank: u32,
};

/// The drafter as vLLM's `HYV4FlashDFlySpeculatorConfig` derives it (`hy_v4/dfly_config.py` `_derive_dfly_config`):
/// `layers` plain (non-HC) MLA layers of the target's indexed geometry with a dense SwiGLU MLP, each attending to target
/// layer `kv_layers[i]`'s latent cache at target layer `index_layers[i]`'s selection for the source row.
pub const Dfly = struct {
    adaptive: bool = false,
    layers: u32,
    mask_id: u32,
    kv_layers: [max_dfly_layers]u32 = @splat(0),
    index_layers: [max_dfly_layers]u32 = @splat(0),
    /// The dense MLP's width (the header's `mlp.gate_proj` rows, or `dfly_intermediate_size`).
    mlp: u32,
    /// `hidden_correction`'s width (`dfly_hidden_correction_intermediate_size`, default the hidden size).
    hc_inter: u32,
    /// DFly2.1 uses fuse012, samples from the anchor, and predicts confidence from the scaled correction.
    logit_correction: ?LogitCorrection = null,
    /// `dfly.safetensors`' bytes (0 for a fixture whose drafter rides its shards).
    file_bytes: u64 = 0,
    /// Maximum proposals per round. The verify forwards these and the bonus token.
    drafts: u32 = dfly_drafts,
    /// Each draft layer's attention reads only the source row's selected history rows (at most `candidate()`) and the
    /// block's own, never every history key under a mask.
    sparse: bool = false,
    /// (Exact) the drafter's fewest launches: the projections that read one input fused into one matmul each (q_a |
    /// kv_a | linear_gate; mlp gate | up; hidden_correction gate | up), kv_b's halves widened to f32 once at the load,
    /// the input cast to bf16 once. The load keeps the fused copies and the f32 halves in place of the parts they come
    /// from: the same resident bytes as off (`dflyHeld`).
    lean: bool = false,
    /// (Exact) the drafter's kv_b matmuls on its halves as stored (bf16, or fp16 in the turboderp repack) in MLX's NAX
    /// GEMM with the weight tiles widened in registers (`kvb_mix.matmulStored`, where MLX's f32 matmuls run that GEMM:
    /// TF32 on), in place of the f32 copies; with `lean` the load keeps the stored halves and not the f32 ones
    /// (`dflyHeld`). Elsewhere the
    /// forward widens them a call, as without `lean`.
    kvb16: bool = false,
    /// (Exact) each draft layer's selected history rows in one launch (`src/dfly_rows.zig`) in place of MLX's
    /// ArgPartition (its full merge sort); the same words.
    rows: bool = false,
    /// LOSSY (`Options.dfly_typical`; the lossy decode profile, opt-in): a round's typical acceptance at this delta. A
    /// draft the verify row's argmax disagrees with is kept when its probability there exceeds min(1, delta x
    /// exp(-H)), p and H the row's softmax at temperature 1 under the suppress mask (mlx-serve's `--mtp-typical` rule,
    /// `sdk/spec/mtp_acceptance.zig` `typicalThreshold`, on a greedy request's own row); the bonus token stays the
    /// argmax after the last kept draft. 0 = the exact greedy accept.
    typical: f32 = 0,
    /// `dfly.safetensors` sits beside an index (which names the shards only): the walk reads it as an extra
    /// file (`storedOf`). Without an index the walk reads every `.safetensors`, this one too.
    own_file: bool = false,

    /// DFly2 samples after the anchor. DFly2.1 starts sampling on the anchor and needs seven query rows.
    pub fn queryRows(d: Dfly) u32 {
        return if (d.logit_correction == null) dfly_block else dfly21_drafts;
    }
};

/// A `dfly_*` key at the config's root (the pack's) or in `text_config`.
fn dflyField(root: Obj, t: Obj, k: []const u8) ?std.json.Value {
    return field(root, k) orelse field(t, k);
}

fn layerList(v: ?std.json.Value, n: u32, out: *[max_dfly_layers]u32) bool {
    const x = v orelse return false;
    switch (x) {
        .integer => {
            const i = int(x) orelse return false;
            for (out[0..n]) |*o| o.* = i;
        },
        .array => |a| {
            if (a.items.len != n) return false;
            for (a.items, out[0..n]) |item, *o| o.* = int(item) orelse return false;
        },
        else => return false,
    }
    return true;
}

const DflyParse = union(enum) { ok: Dfly, refused: abi.Verdict };

/// The drafter's facts from `dfly_*` (vLLM's checks: `_derive_dfly_config`, `adapt_draft_model_config`, and the Flash
/// policy `hy_v4_flash/dfly_config.py`: every target layer indexed, one distinct KV layer each). A pack's
/// `dfly.safetensors` header is checked against them (`checkDflyHeader`).
fn parseDfly(root: Obj, t: Obj, c: *const Config, dir: *const abi.PackDir, o: *const Options) DflyParse {
    const R = struct {
        fn no(comptime why: []const u8) DflyParse {
            return .{ .refused = unsupported("the drafter: " ++ why) };
        }
    };
    const n = int(dflyField(root, t, "dfly_num_hidden_layers")) orelse return R.no("config.json has no dfly_num_hidden_layers");
    if (n == 0 or n > max_dfly_layers) return R.no("dfly_num_hidden_layers out of range");
    var d: Dfly = .{
        .layers = n,
        .mask_id = int(dflyField(root, t, "dfly_mask_token_id")) orelse return R.no("no dfly_mask_token_id"),
        .mlp = 0,
        .hc_inter = c.hidden_size,
        .sparse = o.dfly_sparse,
        .lean = o.dfly_lean,
        .kvb16 = o.dfly_kvb16,
        .rows = o.dfly_rows,
    };
    if (d.mask_id >= c.vocab_size) return R.no("dfly_mask_token_id is outside the vocabulary");
    if ((int(dflyField(root, t, "dfly_target_index_topk")) orelse return R.no("no dfly_target_index_topk")) != c.candidate())
        return R.no("a dfly_target_index_topk other than the target's selection (group_topk x compress_ratio)");
    if (dflyField(root, t, "dfly_context_local_window")) |w| if ((int(w) orelse return R.no("dfly_context_local_window")) != 0)
        return R.no("a dfly_context_local_window (not modelled)");
    if (dflyField(root, t, "dfly_mtp_fusion")) |v| {
        if (v != .string) return R.no("dfly_mtp_fusion must be a string");
        if (std.mem.eql(u8, v.string, "fuse012")) {
            if (int(dflyField(root, t, "dfly_block_size")) != max_dfly_block or
                int(dflyField(root, t, "dfly_logit_correction_rank")) != 128 or
                int(dflyField(root, t, "dfly_logit_correction_num_slots")) != dfly21_drafts)
                return R.no("DFly2.1 requires an eight-position block and rank-128 logit correction for seven slots");
            inline for (.{ "dfly_sample_from_anchor", "dfly_enable_logit_correction", "dfly_enable_confidence_head", "dfly_confidence_head_with_lc" }) |name| {
                const flag = dflyField(root, t, name) orelse return R.no("missing " ++ name);
                if (flag != .bool or !flag.bool) return R.no(name ++ " must be true for DFly2.1");
            }
            const inter = int(dflyField(root, t, "dfly_logit_correction_intermediate_size")) orelse c.hidden_size;
            if (inter == 0 or inter > @as(u64, c.hidden_size) * 4) return R.no("dfly_logit_correction_intermediate_size is out of range");
            if (!dir.has(dfly_file)) return R.no("DFly2.1 requires a separate dfly.safetensors sidecar");
            d.logit_correction = .{ .intermediate_size = inter, .rank = 128 };
            d.drafts = dfly21_drafts;
        } else if (!std.mem.eql(u8, v.string, "slot0")) return R.no("unsupported dfly_mtp_fusion");
    }
    if (dflyField(root, t, "dfly_mlp_type")) |v| if (v != .string or !std.mem.eql(u8, v.string, "dense")) return R.no("a dfly_mlp_type other than dense");
    inline for (.{ .{ "dfly_enable_ihc", false }, .{ "dfly_attn_causal", true }, .{ "dfly_attn_post_proj_norm", true }, .{ "dfly_has_own_lm_head", false } }) |b| {
        if (dflyField(root, t, b[0])) |v| if (v != .bool or v.bool != b[1]) return R.no("a " ++ b[0] ++ " the drafter does not model");
    }
    if (dflyField(root, t, "dfly_enable_hidden_correction")) |v| {
        if (v != .bool or v.bool != (d.logit_correction == null)) return R.no("dfly_enable_hidden_correction disagrees with dfly_mtp_fusion");
    }
    if (dflyField(root, t, "dfly_use_mtp_fuse012")) |v| {
        if (v != .bool or v.bool != (d.logit_correction != null)) return R.no("dfly_use_mtp_fuse012 disagrees with dfly_mtp_fusion");
    }
    if (d.logit_correction == null) {
        inline for (.{ "dfly_sample_from_anchor", "dfly_enable_logit_correction" }) |name| {
            if (dflyField(root, t, name)) |v| if (v != .bool or v.bool) return R.no(name ++ " requires DFly2.1");
        }
        if (dflyField(root, t, "dfly_block_size")) |v| if (int(v) != dfly_block) return R.no("DFly2 requires a six-position block");
    }
    if (dflyField(root, t, "dfly_rms_norm_eps")) |v| {
        if (float(v) != c.rms_norm_eps) return R.no("dfly_rms_norm_eps differs from the target's");
    }
    if (dflyField(root, t, "dfly_hidden_correction_intermediate_size")) |v| d.hc_inter = int(v) orelse return R.no("dfly_hidden_correction_intermediate_size");
    if (dflyField(root, t, "dfly_intermediate_size")) |v| d.mlp = int(v) orelse return R.no("dfly_intermediate_size");
    if (!layerList(dflyField(root, t, "dfly_target_kv_layers"), n, &d.kv_layers)) return R.no("dfly_target_kv_layers needs one target layer per draft layer");
    if (!layerList(dflyField(root, t, "dfly_target_index_layer"), n, &d.index_layers)) return R.no("dfly_target_index_layer needs one target layer per draft layer");
    for (d.kv_layers[0..n], d.index_layers[0..n], 0..) |kl, il, i| {
        if (kl < 1 or kl >= c.num_hidden_layers or il < 1 or il >= c.num_hidden_layers) return R.no("a dfly target layer out of range");
        if (!c.indexed[kl] or !c.indexed[il]) return R.no("a dfly target layer that slides (Flash requires indexed layers)");
        for (d.kv_layers[0..i]) |prev| if (prev == kl) return R.no("dfly_target_kv_layers are not distinct");
    }
    if (dir.has(dfly_file)) {
        d.file_bytes = dir.fileBytes(dfly_file);
        d.own_file = dir.has(index_file);
        const buf = gpa.alloc(u8, 1 << 20) catch return .{ .refused = abi.Verdict.refuse(.failed, "hy4f: out of memory") };
        defer gpa.free(buf);
        var len: usize = 0;
        const v = dir.safetensors_header(dir.ctx, abi.Str.of(dfly_file), buf.ptr, buf.len, &len);
        if (!v.isOk()) return R.no("dfly.safetensors' header does not read");
        if (checkDflyHeader(c, &d, buf[0..len])) |why| {
            kit.log.err("hy4f: the drafter: dfly.safetensors: {s}\n", .{why});
            return R.no("dfly.safetensors does not hold the drafter the config names");
        }
    } else if (d.mlp == 0) return R.no("the pack has no dfly.safetensors");
    return .{ .ok = d };
}

/// One drafter tensor: its name after `model.dfly_layers.` and its shape (`[out, in]` as stored).
pub const DflyTensor = struct { name: []const u8, shape: [2]u64, rank: u8 = 2 };

/// Every tensor the drafter reads, as `dfly.safetensors` names them; `confidence_head.*` is the only other (vLLM ignores
/// it: `dfly.py` `_ignored_prefixes`). The caller frees the names (`a`).
pub fn dflyTensors(a: std.mem.Allocator, c: *const Config, d: *const Dfly) ![]DflyTensor {
    const h: u64 = c.hidden_size;
    const nh: u64 = c.heads;
    const ql: u64 = c.q_lora_rank;
    const lat: u64 = c.kv_lora_rank;
    const qk: u64 = c.qkHead();
    var out: std.ArrayList(DflyTensor) = .empty;
    const V = struct {
        fn one(x: u64) DflyTensor {
            return .{ .name = "", .shape = .{ x, 0 }, .rank = 1 };
        }
        fn two(o: u64, i: u64) DflyTensor {
            return .{ .name = "", .shape = .{ o, i } };
        }
    };
    const per = [_]struct { []const u8, DflyTensor }{
        .{ "input_layernorm.weight", V.one(h) },
        .{ "post_attention_layernorm.weight", V.one(h) },
        .{ "mlp.gate_proj.weight", V.two(d.mlp, h) },
        .{ "mlp.up_proj.weight", V.two(d.mlp, h) },
        .{ "mlp.down_proj.weight", V.two(h, d.mlp) },
        .{ "self_attn.q_a_proj.weight", V.two(ql, h) },
        .{ "self_attn.q_a_layernorm.weight", V.one(ql) },
        .{ "self_attn.q_b_proj.weight", V.two(nh * qk, ql) },
        .{ "self_attn.kv_a_proj_with_mqa.weight", V.two(lat + c.qk_rope, h) },
        .{ "self_attn.kv_a_layernorm.weight", V.one(lat) },
        .{ "self_attn.kv_b_proj.weight", V.two(nh * (c.qk_nope + c.v_head), lat) },
        .{ "self_attn.linear_gate.weight", V.two(nh * c.v_head, h) },
        .{ "self_attn.o_proj.weight", V.two(h, nh * c.v_head) },
        .{ "self_attn.post_proj_norm.weight", V.one(h) },
        .{ "self_attn.learnable_sink_param", V.one(nh) },
    };
    for (0..d.layers) |l| for (per) |p| {
        var x = p[1];
        x.name = try std.fmt.allocPrint(a, "{d}.{s}", .{ l, p[0] });
        try out.append(a, x);
    };
    const Named = struct { []const u8, DflyTensor };
    const glob = [_]Named{
        .{ "mtp_fusion.enorm.weight", V.one(h) },
        .{ "mtp_fusion.hnorm.weight", V.one(h) },
        .{ "mtp_fusion.eh_proj.weight", V.two(h, 2 * h) },
        .{ "mtp_fusion.gate", V.one(h) },
        .{ "final_norm.weight", V.one(h) },
    };
    const hidden = [_]Named{
        .{ "hidden_correction.hidden_norm.weight", V.one(h) },
        .{ "hidden_correction.embed_norm.weight", V.one(h) },
        .{ "hidden_correction.gate_proj.weight", V.two(d.hc_inter, 2 * h) },
        .{ "hidden_correction.up_proj.weight", V.two(d.hc_inter, 2 * h) },
        .{ "hidden_correction.down_proj.weight", V.two(h, d.hc_inter) },
    };
    const correction: []const Named = if (d.logit_correction) |lc| &.{
        .{ "mtp_fusion.gate1", V.one(h) },
        .{ "mtp_fusion.gate2", V.one(h) },
        .{ "logit_correction.hidden_norm.weight", V.one(h) },
        .{ "logit_correction.embed_norm.weight", V.one(h) },
        .{ "logit_correction.gate_proj.weight", V.two(lc.intermediate_size, 2 * h) },
        .{ "logit_correction.up_proj.weight", V.two(lc.intermediate_size, 2 * h) },
        .{ "logit_correction.down_proj.weight", V.two(lc.rank, lc.intermediate_size) },
        .{ "logit_correction.out_proj.weight", V.two(c.vocab_size, lc.rank) },
        .{ "logit_correction.slot_scale", V.one(dfly21_drafts) },
        .{ "confidence_head.proj.weight", V.two(1, h + lc.rank) },
        .{ "confidence_head.proj.bias", V.one(1) },
    } else &hidden;
    for ([_][]const Named{ &glob, correction }) |group| {
        for (group) |p| {
            var x = p[1];
            x.name = try a.dupe(u8, p[0]);
            try out.append(a, x);
        }
    }
    return out.toOwnedSlice(a);
}

pub const dfly_prefix = "model.dfly_layers.";

/// `dfly.safetensors`' header against the drafter the config names: the MLP's width from layer 0's `gate_proj` (it
/// must agree with `dfly_intermediate_size` when that is set), then every tensor `dflyTensors` lists present with its
/// shape in bf16/f16/f32. DFly2 accepts its unused confidence metadata. Null when it holds; else why not.
pub fn checkDflyHeader(c: *const Config, d: *Dfly, json: []const u8) ?[]const u8 {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, a, json, .{}) catch return "the header is not JSON";
    if (doc != .object) return "the header is not an object";
    const hdr = doc.object;
    const g0 = field(hdr, dfly_prefix ++ "0.mlp.gate_proj.weight") orelse return "no layer 0 mlp.gate_proj";
    if (g0 != .object) return "layer 0 mlp.gate_proj";
    const sh0 = field(g0.object, "shape") orelse return "layer 0 mlp.gate_proj has no shape";
    if (sh0 != .array or sh0.array.items.len != 2) return "layer 0 mlp.gate_proj is not a matrix";
    const width = int(sh0.array.items[0]) orelse return "layer 0 mlp.gate_proj";
    if (width == 0 or width > 1 << 20) return "layer 0 mlp.gate_proj width out of range";
    if (d.mlp != 0 and d.mlp != width) return "dfly_intermediate_size disagrees with the weights";
    d.mlp = width;
    const want = dflyTensors(a, c, d) catch return "out of memory";
    var seen: usize = 0;
    var it = hdr.iterator();
    while (it.next()) |e| {
        const k = e.key_ptr.*;
        if (std.mem.eql(u8, k, "__metadata__")) continue;
        if (!std.mem.startsWith(u8, k, dfly_prefix)) return "a tensor outside model.dfly_layers.";
        const local = k[dfly_prefix.len..];
        if (d.logit_correction == null and std.mem.startsWith(u8, local, "confidence_head.")) continue;
        const w = for (want) |x| {
            if (std.mem.eql(u8, x.name, local)) break x;
        } else return "a tensor the drafter does not read (or a layer past dfly_num_hidden_layers)";
        if (e.value_ptr.* != .object) return "a tensor entry is not an object";
        const dt = field(e.value_ptr.object, "dtype") orelse return "a tensor has no dtype";
        if (dt != .string or !(std.mem.eql(u8, dt.string, "BF16") or std.mem.eql(u8, dt.string, "F16") or std.mem.eql(u8, dt.string, "F32"))) return "a tensor is not bf16, f16 or f32";
        const sh = field(e.value_ptr.object, "shape") orelse return "a tensor has no shape";
        if (sh != .array or sh.array.items.len != w.rank) return "a tensor's rank differs";
        for (sh.array.items, 0..) |dim, i| if ((int(dim) orelse return "a tensor's shape") != w.shape[i]) return "a tensor's shape differs";
        seen += 1;
    }
    if (seen != want.len) return "a tensor the drafter reads is missing";
    return null;
}

const gpa = std.heap.c_allocator;

fn unsupported(comptime why: []const u8) abi.Verdict {
    return abi.Verdict.refuse(.unsupported, "hy4f: " ++ why);
}

const Obj = std.json.ObjectMap;

fn field(o: Obj, k: []const u8) ?std.json.Value {
    const v = o.get(k) orelse return null;
    return if (v == .null) null else v;
}

fn int(v: ?std.json.Value) ?u32 {
    const x = v orelse return null;
    return switch (x) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        else => null,
    };
}

fn float(v: ?std.json.Value) ?f32 {
    const x = v orelse return null;
    const f: f64 = switch (x) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => return null,
    };
    return if (std.math.isFinite(f)) @floatCast(f) else null;
}

/// A boolean key the forward fixes: absent keeps it, another value is refused.
fn boolIs(o: Obj, k: []const u8, want: bool) bool {
    const v = field(o, k) orelse return true;
    return v == .bool and v.bool == want;
}

/// A string key the forward fixes: absent keeps it, another value is refused.
fn strIs(o: Obj, k: []const u8, want: []const u8) bool {
    const v = field(o, k) orelse return true;
    return v == .string and std.mem.eql(u8, v.string, want);
}

/// The codebook of `root`'s exllamav3 `quantization_config` (`quant_method` exl3): mcg or mul1; null without an exllamav3
/// one; error.Hy4CodebookUnsupported for an exllamav3 block naming no codebook or another.
fn exl3Codebook(root: Obj) error{Hy4CodebookUnsupported}!?Codebook {
    const q = field(root, "quantization_config") orelse return null;
    if (q != .object or !strIs(q.object, "quant_method", "exl3") or field(q.object, "quant_method") == null) return null;
    const cb = field(q.object, "codebook") orelse return error.Hy4CodebookUnsupported;
    if (cb != .string) return error.Hy4CodebookUnsupported;
    for ([_]Codebook{ .mcg, .mul1 }) |k| if (std.mem.eql(u8, cb.string, @tagName(k))) return k;
    return error.Hy4CodebookUnsupported;
}

/// `rope_parameters[t].rope_theta` (default type only), else `dflt`; null for another rope type.
fn theta(t: Obj, layer_type: []const u8, dflt: f32) ?f32 {
    const rp = field(t, "rope_parameters") orelse return dflt;
    if (rp != .object) return null;
    const d = field(rp.object, layer_type) orelse return dflt;
    if (d != .object) return null;
    if (!strIs(d.object, "rope_type", "default")) return null;
    return float(field(d.object, "rope_theta")) orelse dflt;
}

/// `options` with the lossy decode profile's switch from the process's environment (`lossyFromEnv`).
pub fn parse(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
    var o = options;
    if (lossyFromEnv(&o)) |why| return abi.Verdict.named(.failed, why);
    return parseWith(dir, config_json, settings_json, span, stub, o, out);
}

/// The lossy decode profile (opt-in, off unless set; never the served default): `HY4F_LOSSY_TYPICAL=<delta>`
/// (`Options.dfly_typical`, the rounds' typical acceptance). The reason a value does not parse, or null.
pub fn lossyFromEnv(o: *Options) ?[]const u8 {
    if (std.c.getenv("HY4F_LOSSY_TYPICAL")) |v| {
        o.dfly_typical = std.fmt.parseFloat(f32, std.mem.span(v)) catch return "hy4f: HY4F_LOSSY_TYPICAL is not a number";
        if (!std.math.isFinite(o.dfly_typical) or !(o.dfly_typical > 0)) return "hy4f: HY4F_LOSSY_TYPICAL is not a delta above 0";
    }
    return null;
}

/// `parse` with the options given (the tests set them).
pub fn parseWith(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, o: Options, out: *abi.Parsed) abi.Verdict {
    _ = settings_json;
    if (span != null) return unsupported("a layer span (the cluster split)");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), config_json.slice(), .{}) catch
        return abi.Verdict.refuse(.failed, "hy4f: config.json does not parse");
    if (doc != .object) return abi.Verdict.refuse(.failed, "hy4f: config.json is not an object");
    const root = doc.object;
    const mt = field(root, "model_type") orelse return unsupported("no model_type");
    if (mt != .string or !std.mem.eql(u8, mt.string, model_types[0])) return unsupported("another model_type");
    const tc = field(root, "text_config") orelse return unsupported("no text_config");
    if (tc != .object) return unsupported("text_config is not an object");
    const t = tc.object;

    var c: Config = .{
        .act_dtype = bill_kit.actDtype(root, t),
        .vocab_size = int(field(t, "vocab_size")) orelse return unsupported("vocab_size"),
        .hidden_size = int(field(t, "hidden_size")) orelse return unsupported("hidden_size"),
        .num_hidden_layers = int(field(t, "num_hidden_layers")) orelse return unsupported("num_hidden_layers"),
        .rms_norm_eps = float(field(t, "rms_norm_eps")) orelse return unsupported("rms_norm_eps"),
        .heads = int(field(t, "num_attention_heads")) orelse return unsupported("num_attention_heads"),
        .swa_heads = int(field(t, "swa_num_attention_heads")) orelse return unsupported("swa_num_attention_heads"),
        .q_lora_rank = int(field(t, "q_lora_rank")) orelse return unsupported("q_lora_rank"),
        .kv_lora_rank = int(field(t, "kv_lora_rank")) orelse return unsupported("kv_lora_rank"),
        .qk_nope = int(field(t, "qk_nope_head_dim")) orelse return unsupported("qk_nope_head_dim"),
        .qk_rope = int(field(t, "qk_rope_head_dim")) orelse return unsupported("qk_rope_head_dim"),
        .v_head = int(field(t, "v_head_dim")) orelse return unsupported("v_head_dim"),
        .sliding_window = int(field(t, "sliding_window")) orelse return unsupported("sliding_window"),
        .theta_indexed = theta(t, "deepseek_sparse_attention", 1e7) orelse return unsupported("a rope type other than default"),
        .theta_sliding = theta(t, "sliding_attention", 1e4) orelse return unsupported("a rope type other than default"),
        .idx_heads = int(field(t, "compressed_indexer_num_attention_heads")) orelse return unsupported("compressed_indexer_num_attention_heads"),
        .idx_head_dim = int(field(t, "compressed_indexer_head_dim")) orelse return unsupported("compressed_indexer_head_dim"),
        .idx_ratio = int(field(t, "compressed_indexer_compress_ratio")) orelse return unsupported("compressed_indexer_compress_ratio"),
        .idx_group_topk = int(field(t, "compressed_indexer_group_topk")) orelse return unsupported("compressed_indexer_group_topk"),
        .hc_eps = float(field(t, "hc_eps")) orelse return unsupported("hc_eps"),
        .hc_magnitude = float(field(t, "hc_magnitude")) orelse return unsupported("hc_magnitude"),
        .intermediate_size = int(field(t, "intermediate_size")) orelse return unsupported("intermediate_size"),
        .moe_intermediate_size = int(field(t, "moe_intermediate_size")) orelse return unsupported("moe_intermediate_size"),
        .routed_hidden = 0,
        .num_experts = int(field(t, "n_routed_experts")) orelse return unsupported("n_routed_experts"),
        .top_k = int(field(t, "num_experts_per_tok")) orelse return unsupported("num_experts_per_tok"),
        .routed_scale = float(field(t, "routed_scaling_factor")) orelse return unsupported("routed_scaling_factor"),
        .swiglu_limit = float(field(t, "swiglu_limit")) orelse 0,
        .pad = int(field(t, "pad_token_id")) orelse 0,
    };
    c.routed_hidden = if (field(t, "routed_expert_hidden_size")) |v| int(v) orelse return unsupported("routed_expert_hidden_size") else c.hidden_size;
    c.fast_head = envFlag("HY4F_FAST_HEAD");
    c.dfly_batch_head = envFlag("HY4F_DFLY_BATCH_HEAD");
    c.codebook = exl3Codebook(root) catch return unsupported("an exllamav3 quantization_config whose codebook is not mcg or mul1");

    // The forward's fixed choices (exllamav3's HyV4FlashConfig asserts the same).
    inline for (.{ .{ "use_mla", true }, .{ "gated_mla", true }, .{ "learnable_sink", true }, .{ "sandwich_norm", true }, .{ "enable_ihc", true }, .{ "use_compressed_indexer", true }, .{ "compressed_indexer_skip_fine_select", true }, .{ "moe_router_use_sigmoid", true }, .{ "moe_router_enable_expert_bias", true }, .{ "norm_topk_prob", true }, .{ "attention_bias", false }, .{ "tie_word_embeddings", false } }) |b| {
        if (!boolIs(t, b[0], b[1])) return unsupported("a " ++ b[0] ++ " the forward does not model");
    }
    inline for (.{ .{ "gating_type", "elementwise" }, .{ "hidden_act", "silu" }, .{ "compressed_indexer_key_pooling", "gated" } }) |b| {
        if (!strIs(t, b[0], b[1])) return unsupported("a " ++ b[0] ++ " the forward does not model");
    }
    inline for (.{ .{ "n_group", 1 }, .{ "topk_group", 1 }, .{ "n_shared_experts", 1 }, .{ "hc_mult", hc_streams } }) |f| {
        if (field(t, f[0])) |v| if ((int(v) orelse return unsupported(f[0])) != f[1]) return unsupported("a " ++ f[0] ++ " the forward does not model");
    }
    inline for (.{ .{ "swa_qk_nope_head_dim", c.qk_nope }, .{ "swa_qk_rope_head_dim", c.qk_rope }, .{ "swa_v_head_dim", c.v_head } }) |f| {
        if (field(t, f[0])) |v| if ((int(v) orelse return unsupported(f[0])) != f[1]) return unsupported("a sliding head geometry other than the indexed one");
    }
    // Validate the operands before candidate(), qkHead() and MLX's signed dimension casts.
    if (c.qk_nope > 65536 or c.qk_rope > 65536 or c.v_head > 65536 or
        c.q_lora_rank > 65536 or c.kv_lora_rank > 65536 or c.idx_head_dim > 65536 or c.idx_heads > 4096 or
        @as(u64, c.idx_ratio) * c.idx_group_topk > std.math.maxInt(c_int) or
        c.intermediate_size > 1 << 20 or c.moe_intermediate_size > 1 << 20 or c.routed_hidden > 1 << 20)
        return unsupported("attention, indexer or MLP dimensions out of range");
    if (field(t, "compressed_indexer_candidate_topk")) |v| if ((int(v) orelse return unsupported("compressed_indexer_candidate_topk")) != c.candidate())
        return unsupported("a compressed_indexer_candidate_topk other than group_topk x compress_ratio");
    if (field(t, "qk_head_dim")) |v| if ((int(v) orelse return unsupported("qk_head_dim")) != c.qkHead()) return unsupported("qk_head_dim is not nope + rope");

    if (c.vocab_size == 0 or c.vocab_size > 1 << 22 or c.hidden_size == 0 or c.hidden_size > 1 << 16 or
        c.num_hidden_layers == 0 or c.num_hidden_layers > max_layers or c.heads == 0 or c.swa_heads == 0 or
        c.heads > 256 or c.swa_heads > 256 or c.q_lora_rank == 0 or c.kv_lora_rank == 0 or c.qk_nope == 0 or
        c.qk_rope == 0 or c.qk_rope % 2 != 0 or c.v_head == 0 or c.sliding_window == 0 or c.sliding_window > 1 << 20 or
        c.idx_heads == 0 or c.idx_head_dim < c.qk_rope or c.idx_ratio == 0 or c.idx_group_topk < 2 or
        c.intermediate_size == 0 or c.moe_intermediate_size == 0 or c.routed_hidden == 0 or c.num_experts == 0 or
        c.num_experts > 4096 or c.top_k == 0 or c.top_k > c.num_experts or !(c.routed_scale > 0) or c.swiglu_limit < 0 or
        !(c.rms_norm_eps > 0) or !(c.hc_eps >= 0) or !(c.hc_magnitude > 0) or !(c.theta_indexed > 0) or !(c.theta_sliding > 0))
        return unsupported("dimensions out of range");

    const n = c.num_hidden_layers;
    const lt = field(t, "layer_types") orelse return unsupported("no layer_types");
    if (lt != .array or lt.array.items.len < n) return unsupported("layer_types");
    for (lt.array.items[0..n], 0..) |item, i| {
        if (item != .string) return unsupported("layer_types");
        if (std.mem.eql(u8, item.string, "deepseek_sparse_attention") or std.mem.eql(u8, item.string, "indexed_attention")) {
            c.indexed[i] = true;
        } else if (!std.mem.eql(u8, item.string, "sliding_attention")) return unsupported("a layer type other than deepseek_sparse_attention and sliding_attention");
    }
    if (field(t, "swa_pattern")) |sp| {
        if (sp != .array or sp.array.items.len < n) return unsupported("swa_pattern");
        for (sp.array.items[0..n], 0..) |item, i| {
            const v = int(item) orelse return unsupported("swa_pattern");
            if ((v == 0) != c.indexed[i]) return unsupported("swa_pattern disagrees with layer_types");
        }
    }
    const mlt = field(t, "mlp_layer_types") orelse return unsupported("no mlp_layer_types");
    if (mlt != .array or mlt.array.items.len < n) return unsupported("mlp_layer_types");
    for (mlt.array.items[0..n], 0..) |item, i| {
        if (item != .string) return unsupported("mlp_layer_types");
        if (std.mem.eql(u8, item.string, "dense")) {
            c.dense_mlp[i] = true;
        } else if (!std.mem.eql(u8, item.string, "sparse")) return unsupported("an mlp layer type other than dense and sparse");
    }
    if (field(t, "engram_layer_ids")) |ev| {
        if (ev != .array) return unsupported("engram_layer_ids");
        for (ev.array.items) |item| {
            const id = int(item) orelse return unsupported("engram_layer_ids");
            if (id == 0) return unsupported("engram_layer_ids are one-based");
            if (id - 1 < n) c.engram[id - 1] = true;
        }
        const ng = int(field(t, "engram_max_ngram_size")) orelse 3;
        const per = int(field(t, "engram_n_embed_per_ngram")) orelse 768;
        if (ng < 2 or per == 0) return unsupported("engram sizes");
        c.engram_width = (ng - 1) * per;
    }

    // A prompt read at its last row asks for that row alone; the head runs on the chunk's last `head_tail_rows` rows,
    // so that row keeps its `.all_rows` bytes (`Caps.prompt_last_row`), as inkling2's head does.
    var p: abi.Parsed = .{ .caps = .{ .moe = true, .prompt_last_row = true } };
    const s = &p.shell;
    s.* = .{
        .vocab_size = c.vocab_size,
        .hidden_size = c.hidden_size,
        .intermediate_size = c.moe_intermediate_size,
        .num_hidden_layers = n,
        .num_attention_heads = c.heads,
        .num_key_value_heads = 1,
        .head_dim = c.qkHead(),
        .num_experts_per_tok = c.top_k,
        .moe_intermediate_size = c.moe_intermediate_size,
        .act_dtype = c.act_dtype,
        .state_dtype = .f32,
        .model_type = abi.Str.of(model_types[0]),
    };
    if (int(field(t, "max_position_embeddings"))) |m| {
        s.max_position_embeddings = m;
        s.context_cap = m;
    }
    if (field(t, "bos_token_id")) |v| {
        const b = int(v) orelse return unsupported("bos_token_id");
        s.bos = b;
        c.bos = b;
    }
    const eos_v = field(t, "eos_token_id") orelse field(root, "eos_token_id");
    if (eos_v) |v| {
        switch (v) {
            .integer => {
                s.eos[0] = int(v) orelse return unsupported("eos_token_id");
                s.eos_count = 1;
            },
            .array => |a| for (a.items) |e| {
                if (s.eos_count == abi.max_eos) break;
                s.eos[s.eos_count] = int(e) orelse return unsupported("eos_token_id");
                s.eos_count += 1;
            },
            else => return unsupported("eos_token_id"),
        }
    }
    if (field(root, "hy4f_engram_codec")) |codec| {
        if (codec != .string or !std.mem.eql(u8, codec.string, engram_table.int8_format))
            return unsupported("an unknown hy4f_engram_codec");
        if (!boolIs(t, "engram_fp8_embedding", false)) return unsupported("rowwise INT8 Engram with engram_fp8_embedding");
        c.engram_int8 = true;
    }
    if (optionsConflict(&o)) |why| return abi.Verdict.named(.failed, why);
    applyOptions(&c, o);
    c.opts = o;
    // the machine rule reads the box's RAM in the plugin; a test binary (every option off, as `options`) reads none, so
    // only HY4F_PF_RESIDENT_WHAT=1 turns it on there
    const ram: u64 = if (@import("builtin").is_test) 0 else physicalRam();
    const rw = residentWhatOf(if (std.c.getenv("HY4F_PF_RESIDENT_WHAT")) |v| std.mem.span(v) else null, ram) catch
        return abi.Verdict.refuse(.failed, "hy4f: HY4F_PF_RESIDENT_WHAT takes 1 or 0 (unset: on at 96 GiB of RAM or more)");
    // an EXL3 pack's alone (its linear_gate and o_proj are turboexl3_hy4f trellises); a dense pack keeps no W_hat
    c.pf_resident_what = rw and c.codebook != null;
    p.cache.sliding_ring = c.ring();
    c.idx_cache = o.idx_cache;
    // The Engram's id history rides layer 0's recurrent entry (`engram_hook.history_layer`); the indexer's kept group
    // keys ride each indexed layer's (`.ssm`).
    if (c.engramCount() > 0 or c.idx_cache) p.cache.ssm_state = .{ .entries = n, .dtype = .f32 };
    if (!stub) kit.generation.apply(dir, s);
    var target_only = false;
    if (dflyField(root, t, "dfly_mtp_fusion")) |fusion| {
        if (fusion == .string and std.mem.eql(u8, fusion.string, "fuse012")) {
            if (field(root, "hy4f_target_only")) |flag| {
                if (flag != .bool) return unsupported("hy4f_target_only must be a boolean");
                target_only = flag.bool;
            }
            const q = field(root, "quantization") orelse return unsupported("Hy4.1 inference requires affine weights");
            if (c.codebook != null or q != .object or !strIs(q.object, "mode", "affine") or
                field(q.object, "mode") == null or int(field(q.object, "group_size")) != 64 or int(field(q.object, "bits")) != 4)
                return unsupported("Hy4.1 inference requires 4-bit group-64 affine expert banks");
            if (!c.engram_int8)
                return unsupported("Hy4.1 inference requires rowwise INT8 Engram");
            if (!target_only and !dir.has(dfly_file))
                return unsupported("Hy4.1 inference requires dfly.safetensors or hy4f_target_only=true");
            c.requires_affine_experts = true;
        }
    }
    // Opt-in at the pack level. Keep other models and explicit environment overrides unchanged.
    const tuned = c.requires_affine_experts and field(root, "hy4f_draft_profile") != null and strIs(root, "hy4f_draft_profile", "adaptive-int8");
    if (tuned) {
        if (std.c.getenv("HY4F_FAST_HEAD") == null) c.fast_head = true;
        if (std.c.getenv("HY4F_DFLY_BATCH_HEAD") == null) c.dfly_batch_head = true;
    }
    // The drafter, where the config names one: its facts, and the engine's native rounds (`SpecFacts.native_stages`
    // arms them; block = the verify).
    if (o.dfly and !target_only and (c.requires_affine_experts or dflyField(root, t, "dfly_num_hidden_layers") != null)) {
        switch (parseDfly(root, t, &c, dir, &o)) {
            .ok => |d| c.dfly = d,
            .refused => |v| return v,
        }
        // One policy for the calibrated affine pack. The checkpoint supplies the maximum,
        // and each greedy round can shrink it for host budget, confidence or acceptance.
        const adaptive = tuned and c.dfly.?.logit_correction != null and c.dfly_batch_head and o.dfly_typical == 0;
        c.dfly.?.adaptive = adaptive;
        const limit = c.dfly.?.drafts;
        const drafts = if (std.c.getenv("HY4F_DFLY_DEPTH")) |raw| proposedDepth(std.mem.span(raw), limit) catch
            return abi.Verdict.refuse(.failed, "hy4f: HY4F_DFLY_DEPTH must be within the checkpoint's proposal count") else if (tuned and !adaptive) @min(3, limit) else limit;
        c.dfly.?.drafts = drafts;
        p.spec = .{ .native_stages = c.dfly.?.layers, .native_block = drafts + 1 };
    }

    c.bf16_kvb = if (std.c.getenv("HY4F_BF16_KVB")) |value|
        std.mem.eql(u8, std.mem.span(value), "1")
    else
        c.requires_affine_experts;
    if (c.dfly != null and c.dfly.?.logit_correction != null) {
        if (tuned) {
            c.draft_bits = 8;
            if (c.fast_head) c.draft_head_bits = 8;
        }
        if (std.c.getenv("HY4F_DRAFT_BITS")) |v| c.draft_bits = draftBits(std.mem.span(v)) catch return unsupported("HY4F_DRAFT_BITS must be 0, 4 or 8");
        if (std.c.getenv("HY4F_DRAFT_HEAD_BITS")) |v| c.draft_head_bits = draftBits(std.mem.span(v)) catch return unsupported("HY4F_DRAFT_HEAD_BITS must be 0, 4 or 8");
    }
    if (c.draft_head_bits > 0 and !c.fast_head) return unsupported("HY4F_DRAFT_HEAD_BITS requires HY4F_FAST_HEAD=1");
    const cfg_out = gpa.create(Config) catch return abi.Verdict.refuse(.failed, "hy4f: out of memory");
    cfg_out.* = c;
    p.private = cfg_out;
    out.* = p;
    return .ok;
}

fn draftBits(value: []const u8) !u32 {
    if (std.mem.eql(u8, value, "4")) return 4;
    if (std.mem.eql(u8, value, "8")) return 8;
    if (std.mem.eql(u8, value, "0")) return 0;
    return error.InvalidDraftBits;
}

fn envFlag(comptime name: [:0]const u8) bool {
    const value = std.c.getenv(name) orelse return false;
    return std.mem.eql(u8, std.mem.span(value), "1");
}

fn proposedDepth(raw: []const u8, max: u32) !u32 {
    const depth = try std.fmt.parseInt(u32, raw, 10);
    if (depth == 0 or depth > max) return error.InvalidProposalDepth;
    return depth;
}

test "hy4f config: proposal-depth override stays within checkpoint geometry" {
    try std.testing.expectEqual(@as(u32, 2), try proposedDepth("2", 7));
    try std.testing.expectError(error.InvalidProposalDepth, proposedDepth("0", 7));
    try std.testing.expectError(error.InvalidProposalDepth, proposedDepth("8", 7));
}

/// One entry per layer, the latent form (never expanded per head): an indexed layer keeps every key as one `[576]`
/// row (latent + roped key) and the indexer's `[128]` token key; a sliding layer keeps its window (a ring) of the
/// same 576 values as latent `k` and roped `v`. The keys are roped by the forward (`nope`: the engine ropes nothing).
pub fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    if (span != null) return 0;
    const c = of(p);
    const n = @min(c.num_hidden_layers, cap);
    for (out[0..n], c.indexed[0..n]) |*o, ix| o.* = .{
        .kind = if (ix) .full else .sliding,
        .nope = true,
        .window = if (ix) 0 else c.sliding_window,
        .kv_heads = 1,
        .k_dim = if (ix) c.indexedK() else c.slidingK(),
        .v_dim = if (ix) c.indexedV() else c.slidingV(),
    };
    return n;
}

pub fn freeParsed(p: *abi.Parsed) callconv(.c) void {
    if (p.private) |ptr| gpa.destroy(@as(*Config, @ptrCast(@alignCast(ptr))));
    p.private = null;
}

pub fn of(p: *const abi.Parsed) *const Config {
    return @ptrCast(@alignCast(p.private.?));
}

// ── the bill ──
//
// hy4f's Bill is the stock engine's (`abi.Bill`): per-token KV, the slot's fixed rings and the prompt forward's working
// set, each priced for `c` as a GPU load runs it (`configFor` at `.gpu`). The engine sizes a request from them
// with its own arithmetic. The byte rules (MLX's allocation size, a layer's row bytes, the group keys' block rule) are
// `src/bill_kit.zig`'s.

/// The KV store at a given width for the pack's activation dtype.
pub fn kvStore(c: *const Config, kv_bits: u8) bill_kit.KvStore {
    return .atShapeBits(kv_bits, c.act_dtype);
}

/// `Bill.kv_per_token`: the bytes one token adds to the slot's KV buffers, each indexed layer's layout row (`layout`:
/// the latent and the roped key, `indexedK`, and the indexer's token key, `indexedV`) at `store`
/// (`bill_kit.kvLayerRowBytes`). The indexer's kept group keys are the slot's state (`stateBytes`), not a KV row.
pub fn kvPerToken(c: *const Config, store: bill_kit.KvStore) u64 {
    return c.indexedCount() * bill_kit.kvLayerRowBytes(1, c.indexedK(), c.indexedV(), store);
}

/// `Bill.fixed_slot_bytes`: the bytes one ring row adds over the sliding layers, each layer's layout row (the latent and
/// the roped key, `slidingK`, `slidingV`) at `store`. The engine counts the rings' rows.
pub fn ringRowBytes(c: *const Config, store: bill_kit.KvStore) u64 {
    return (c.num_hidden_layers - c.indexedCount()) * bill_kit.kvLayerRowBytes(1, c.slidingK(), c.slidingV(), store);
}

/// The kept group keys' buffer grows by its block rule (`bill_kit.blockStoreRows`, which `model.growGroupKeys` reads).
const blockStoreRows = bill_kit.blockStoreRows;

/// MLX's allocation size of one buffer of `n` bytes (`bill_kit.mlxAllocBytes`): every byte count this bill gives for one
/// buffer goes through it, one call a buffer; the rates (`kv_per_token`) do not.
const alloc = bill_kit.mlxAllocBytes;

/// One indexed layer's kept group keys at position `p` (`Config.idx_cache`), f32 `[rows, idx_head_dim]`: none at or
/// below the threshold, where the forward drops them; under `idx_pooli` the buffer's rows at the groups of `p` (the
/// block rule, `blockStoreRows`, which the step before each forward grows it to:
/// `model.growGroupKeys`), else the groups alone.
pub fn groupKeysBytes(c: *const Config, p: u64) u64 {
    if (!c.idx_cache or p <= c.candidate()) return 0;
    const groups = p / c.idx_ratio;
    const rows = if (c.idx_pooli) blockStoreRows(groups) else groups;
    return alloc(rows * c.idx_head_dim * 4);
}

/// The Engram's id history (`engram_hook.setHistory`): f32 `[1, 3]` in layer 0's `.conv` state.
pub const engram_history_bytes: u64 = 3 * 4;

/// The drafter's source row of the slot at position `p` (`round.keepTail`, `dfly.Dfly.setTail`): its hidden f32
/// `[1, H]` and, past the threshold, each draft layer's selection bool `[1, p]`; 0 without the drafter.
pub fn dflyTailBytes(c: *const Config, p: u64) u64 {
    const d = c.dfly orelse return 0;
    if (p == 0) return 0;
    return alloc(@as(u64, c.hidden_size) * 4) + (if (p > c.candidate()) @as(u64, d.layers) * alloc(p) else 0);
}

/// One copy of the slot's state at position `p`, each buffer at MLX's allocation size: the indexed layers' kept group
/// keys, the Engram's id history and the drafter's source row.
pub fn stateBytes(c: *const Config, p: u64) u64 {
    const history: u64 = if (c.engramCount() > 0 and p > 0) alloc(engram_history_bytes) else 0;
    return c.indexedCount() * groupKeysBytes(c, p) + history + dflyTailBytes(c, p);
}

/// How the load's forward runs where a runtime fact decides it, read from the predicates the forward reads (plugin.zig
/// `serveOf`), so the bill and the forward take one decision.
pub const Serve = struct {
    /// The prompt attention kernel (`sparse_sk.available` and `sparse_sk.fits`) at an indexed and at a sliding layer.
    sk_indexed: bool = false,
    sk_sliding: bool = false,
    /// The kept group keys' re-pool in one launch (`idx_sel.poolServesHere` at the indexer's geometry, under
    /// `Config.idx_poolf`); else `model.groupKeysAt`'s op chain runs.
    pool_kernel: bool = false,
    /// Prompt forwards of fewer rows raise no cache limit (`pf_reuse.min_rows`).
    reuse_min_rows: u64 = 2048,
};

/// The prompt chunk hy4f was tuned and digested at: the published build's served width on a 128 GiB M5 Max (a
/// 17,492-token prompt runs 3,584 x 4 and 3,125). The stock engine picks its own chunk; `--prefill-chunk 3584` keeps the
/// published boundaries, and so the published text.
pub const prompt_chunk_max: u32 = 3584;

/// Follow the dense activation type for Hy4.1. Keep the original Hy4-flash and reference paths in f32.
pub fn kvDtype(c: *const Config) abi.DType {
    if (!c.requires_affine_experts) return .f32;
    return switch (c.act_dtype) {
        .bf16, .f16 => c.act_dtype,
        else => .f32,
    };
}

pub fn denseRows(c: *const Config) bill_kit.KvStore {
    return .atShapeBits(0, kvDtype(c));
}

/// The kept group keys' share of one token, over the indexed layers: one f32 key of `idx_head_dim` per `idx_ratio`
/// tokens (rounded up a layer), under `idx_cache`; 0 without it.
pub fn groupKeysPerToken(c: *const Config) u64 {
    if (!c.idx_cache) return 0;
    return c.indexedCount() * ((@as(u64, c.idx_head_dim) * 4 + c.idx_ratio - 1) / c.idx_ratio);
}

/// hy4f's Bill for `c` as a GPU load runs it (`configFor` at `.gpu`), on the stock engine's terms: the KV of
/// one token (`kv_per_token`: each indexed layer's dense row, scaled once by the host), the FP32 pooled keys
/// (`state_per_token`), the sliding rings a slot holds at any length (`fixed_slot_bytes`: a ring of `Config.ring` rows
/// on each sliding layer, at the same precision), and the prompt forward's working set (`prefill`: plugin.zig's hook over `promptBytes`).
/// The forward forms no score sheet (`prefill_score_width` 0). It asks for no prefill option and prices no request:
/// the engine sizes each request from these terms with its own arithmetic.
pub fn billFor(c: *const Config, prefill: @FieldType(abi.Bill, "prefill_bytes")) abi.Bill {
    return .{
        .kv_per_token = kvPerToken(c, denseRows(c)),
        .state_per_token = groupKeysPerToken(c),
        .fixed_slot_bytes = ringRowBytes(c, denseRows(c)) * c.ring(),
        .prefill_score_width = 0,
        .prefill_bytes = prefill,
    };
}

// ── the working set ──

/// The bytes of one attention piece's `[heads, rows, keys]` f32 scores: the forward cuts a chunk's query rows to it.
pub const attn_piece_bytes: u64 = 256 << 20;

/// Query rows of one attention piece at `keys` keys (the sink's column included), `heads` query heads.
pub fn pieceRows(heads: u64, keys: u64, budget: u64) u64 {
    return std.math.clamp(budget / @max(heads * keys * 4, 1), 1, 1 << 16);
}

/// Query rows of one gathered piece (`model.attendSparse`) at `w` slots of `d` gathered values and `heads` heads: the
/// gathered rows and about six score-sized copies within `budget`.
pub fn gatherRows(heads: u64, w: u64, d: u64, budget: u64) u64 {
    return std.math.clamp(budget / @max(w * 4 * (d + 6 * heads), 1), 1, 1 << 16);
}

/// The sparse path's query block on the sliding band and the causal prefix (`model.Model.sparse_rows`).
pub const sparse_rows: u64 = 256;

/// Forwards of more rows than this take the prompt routes (`model.nax_min_rows`); this many or fewer are a decode
/// step or a verify window.
pub const prompt_min_rows: u64 = 8;

// Every term below counts each buffer of a forward at MLX's allocation size (`alloc`), one call a buffer: `n x X` is
// n buffers of X bytes.

/// The streams a forward carries across its layers: a layer's input and output `[rows, 4, H]` f32.
pub fn streamsBytes(c: *const Config, rows: u64) u64 {
    return 2 * alloc(rows * hc_streams * @as(u64, c.hidden_size) * 4);
}

/// One layer's transient outside attention and the experts, at `rows` rows: the streams `[rows, 4, H]` f32 (4
/// buffers: the input, the flat stack, the update, the result), `[rows, H]` f32 arrays (12: the collapse, norms, gate,
/// outputs), the q/gate projections `[rows, heads x 256]` f32 (3), the dense MLP's `[rows, intermediate]` (3), and
/// the router's `[rows, E]` f32 (4).
pub fn layerTransient(c: *const Config, rows: u64) u64 {
    const h: u64 = c.hidden_size;
    const qw: u64 = @as(u64, @max(c.heads, c.swa_heads)) * @max(c.qkHead(), c.v_head);
    return 4 * alloc(rows * hc_streams * h * 4) + 12 * alloc(rows * h * 4) + 3 * alloc(rows * qw * 4) +
        3 * alloc(rows * c.intermediate_size * 4) + 4 * alloc(rows * c.num_experts * 4);
}

/// One routed-experts call at `rows` rows: the latent input and the sum `[rows, routed_hidden]` f32, `P = rows x
/// top_k` pairs' gate, up and activation `[P, moe_inter]` f32, their outputs `[P, routed_hidden]` f32.
pub fn moeCallBytes(c: *const Config, rows: u64) u64 {
    const pairs = rows * c.top_k;
    return 2 * alloc(rows * c.routed_hidden * 4) + 3 * alloc(pairs * c.moe_intermediate_size * 4) + alloc(pairs * c.routed_hidden * 4);
}

/// The head at `rows` rows: the hidden (2 buffers) and the logits `[rows, vocab]` f32 (4).
pub fn headBytes(c: *const Config, rows: u64) u64 {
    return 2 * alloc(rows * @as(u64, c.hidden_size) * 4) + 4 * alloc(rows * @as(u64, c.vocab_size) * 4);
}

/// An attention call's query side at `rows` rows: the absorbed query and the latent output `[heads, rows, kv_lora +
/// rope]` f32 (2 buffers each: the pieces' outputs and their join, or the prompt kernel's output) and, without
/// `kvb_mix`, kv_b's f32 head-split weights `[heads, nope + v, kv_lora]`.
fn attnQuery(c: *const Config, heads: u64, rows: u64) u64 {
    const kvb: u64 = if (c.opts.kvb_mix) 0 else alloc(heads * (c.qk_nope + c.v_head) * @as(u64, c.kv_lora_rank) * 4);
    return 4 * alloc(heads * rows * (c.kv_lora_rank + c.qk_rope) * 4) + kvb;
}

/// The composed core's pieces (`model.attendPieces`) at `rows` queries against `keys` keys, per piece of `pieceRows`
/// rows: `[heads, p, keys]` f32, 6 buffers (the scores, the masked scores, the sink's concat, the softmax, its slice,
/// the mask's broadcast), and `[p, keys]` 4 (the masks, i32 and bool).
fn attnPieces(heads: u64, rows: u64, keys: u64) u64 {
    const p = @min(rows, pieceRows(heads, keys, attn_piece_bytes));
    return 6 * alloc(heads * p * keys * 4) + 4 * alloc(p * keys * 4);
}

/// `model.foldedCore` (`model.attendSparse` without a selection: an indexed layer below the threshold, a sliding
/// layer's band) at `rows` queries over `keys` keys, `window` the keys a query reads at most (null: every earlier one):
/// per block of rows, the scores `[1, heads x n, L + 1]` f32 (6 buffers) and the masks `[n, L]` (i32, bool and the
/// heads' broadcast).
fn foldedBytes(heads: u64, rows: u64, keys: u64, window: ?u64) u64 {
    const span = if (window) |w| sparse_rows + w else keys;
    const n: u64 = @min(rows, @min(sparse_rows, pieceRows(heads, span + 1, attn_piece_bytes)));
    const l = if (window) |w| @min(keys, w - 1 + n) else keys;
    return 6 * alloc(heads * n * (l + 1) * 4) + alloc(n * l * 4) + alloc(n * l) + alloc(heads * n * l);
}

/// `model.gatherCore` over each query's `w` selected rows (`model.attendSparse`'s gathered route: decode and verify
/// rows, or a prompt where the kernel does not run) at `rows` queries, per piece of `gatherRows` rows: the rows
/// `[n, w, kv_lora + rope]` f32, the scores `[n, heads, w + 1]` f32 (6 buffers) and the slots' validity.
fn gatherBytes(c: *const Config, heads: u64, rows: u64, w: u64) u64 {
    const d: u64 = c.kv_lora_rank + c.qk_rope;
    const n = @min(rows, gatherRows(heads, w, d + c.kv_lora_rank, attn_piece_bytes));
    return alloc(n * w * d * 4) + 6 * alloc(n * heads * (w + 1) * 4) + alloc(n * w);
}

/// A query's selected slots at `groups` complete groups (`idx_sel.outWidth` of `idx_sel.selK`): the top groups' tokens
/// and its own group's.
pub fn pickWidth(c: *const Config, groups: u64) u64 {
    return (@min(@as(u64, c.idx_group_topk) - 1, groups) + 1) * c.idx_ratio;
}

/// One composed selection piece's transient at `rows` queries against `keys` keys: the per-head scores
/// `[rows, idx_heads, G]` f32 (2 buffers), the logits and selection `[rows, G]` (4) and the token mask `[rows, keys]`
/// (2). An upper bound of both composed routes' pieces (`model.selectGather`'s and, smaller, `model.selectMask`'s).
pub fn indexerPiece(c: *const Config, rows: u64, keys: u64) u64 {
    const groups = keys / c.idx_ratio + 1;
    return 2 * alloc(rows * c.idx_heads * groups * 4) + 4 * alloc(rows * groups * 4) + 2 * alloc(rows * keys * 4);
}

/// The selection at `rows` queries whose keys end at `seq`, past the threshold (`model.selectRows`). Under
/// `Model.pf_host` each piece of `pieceRows` rows holds the heads' scores `[idx_heads, n, G]` f32, their sum `[n, G]` and
/// its picks `[n, W]` (the top-k's slots and their clamp, int32, and their validity), with up to `Switches.sel_depth`
/// pieces on the GPU beside the one the host builds; every row's picks are kept and joined (slots and validity, 2
/// buffers each) and made the kernel's slot list. Without it, one composed piece at a time (`indexerPiece`).
pub fn selectionBytes(c: *const Config, rows: u64, seq: u64) u64 {
    const keys = seq + 1;
    const p = @min(rows, pieceRows(c.heads, keys, attn_piece_bytes));
    if (!c.opts.pf_host) return indexerPiece(c, p, keys);
    const groups = seq / c.idx_ratio;
    const w = pickWidth(c, groups);
    const piece = alloc(p * groups * 4 * c.idx_heads) + alloc(p * groups * 4) + 2 * alloc(p * w * 4) + alloc(p * w);
    const live = @min((rows + p - 1) / p, @as(u64, @max(c.sw.sel_depth, 1)) + 1);
    return live * piece + 2 * alloc(rows * w * 4) + 2 * alloc(rows * w) + alloc(rows * w * 4);
}

/// The group keys' pooling at `seq` keys on an indexed layer past the threshold. A new buffer (the first forward past
/// it, the buffer grown, a restored state) pools every group: `idx_sel.poolFresh`'s one launch, `[G, idx_dim]` f32,
/// under `idx_poolf` where it serves (`sv.pool_kernel`), else `model.groupKeysAt`'s op chain (6 buffers of the
/// `[keys, idx_dim]` token keys, and the keys), beside the buffer or keys it replaces. Without `idx_cache` every forward
/// pools them afresh.
fn repoolBytes(c: *const Config, sv: Serve, seq: u64) u64 {
    const hd4: u64 = @as(u64, c.idx_head_dim) * 4;
    const groups = seq / c.idx_ratio;
    const chain = 6 * alloc(seq * hd4) + alloc(groups * hd4);
    if (!c.idx_cache) return chain;
    const fresh = if (c.idx_poolf and sv.pool_kernel) alloc(groups * hd4) else chain;
    const old = if (c.idx_pooli) groupKeysBytes(c, seq) else alloc(groups * hd4);
    return fresh + old;
}

/// An indexed layer's attention at `rows` queries whose keys end at `seq`, on the route the load's options and `sv`
/// pick (`model.attention`): the query side, then below the threshold the core over every key, past it the selection,
/// the group keys' pooling and the core over the selected rows (at a prompt where the kernel runs, its output alone, in
/// the query side; else the gathered pieces; the composed pieces without `attn_sparse`).
fn indexedSet(c: *const Config, sv: Serve, rows: u64, seq: u64) u64 {
    const heads: u64 = c.heads;
    const keys = seq + 1;
    const sk = rows > prompt_min_rows and sv.sk_indexed;
    const q = attnQuery(c, heads, rows);
    if (seq <= c.candidate()) {
        if (!c.opts.attn_sparse) return q + attnPieces(heads, rows, keys);
        return q + (if (sk) 0 else foldedBytes(heads, rows, seq, null));
    }
    const ix = selectionBytes(c, rows, seq) + repoolBytes(c, sv, seq);
    if (!c.opts.attn_sparse) return q + ix + attnPieces(heads, rows, keys);
    const core = if (sk) 0 else gatherBytes(c, heads, rows, pickWidth(c, seq / c.idx_ratio));
    return q + ix + core;
}

/// A sliding layer's attention at `rows` queries whose keys end at `seq` (`model.attention`): the query side, the ring
/// view's latent and roped key joined into one key row `[view, kv_lora + rope]` f32, and the core over the band (at a
/// prompt where the kernel runs, its output alone, in the query side; else the folded blocks; the composed pieces
/// without `attn_sparse`).
fn slidingSet(c: *const Config, sv: Serve, rows: u64, seq: u64) u64 {
    const heads: u64 = c.swa_heads;
    const w: u64 = c.sliding_window;
    const view = @min(seq, w - 1 + rows);
    const q = attnQuery(c, heads, rows) + alloc(view * (c.kv_lora_rank + c.qk_rope) * 4);
    if (!c.opts.attn_sparse) return q + attnPieces(heads, rows, view + 1);
    return q + (if (rows > prompt_min_rows and sv.sk_sliding) 0 else foldedBytes(heads, rows, view, w));
}

/// An Engram layer's update at `rows` rows (`engram/layer.zig` `applyRows`, `engram/fused.zig` `prompt`): under
/// `engram_gemv` the joined weight's key and value projections widened to f32 in the call (without it the f32 copies are
/// resident), the prologue's inputs (`fused.rowsOf`: the forward's distinct table rows as read, at most one a token row
/// and head, `engram_row_bytes` each, their hash heads u8, the slots u32 and the mask f32), the embedding `[rows, E]`
/// f32 (2 buffers) and `[rows, 4, H]` f32 arrays (8: the streams' f32 view, the key, the query and its norm, their
/// product, the delta, the output and its cast). 0 without an Engram.
fn engramSet(c: *const Config, rows: u64) u64 {
    if (c.engramCount() == 0) return 0;
    const h: u64 = c.hidden_size;
    const e: u64 = c.engram_width;
    const widened: u64 = if (c.engram_gemv) alloc(hc_streams * h * e * 4) + alloc(h * e * 4) else 0;
    const heads: u64 = e / engram_row_dim;
    const staged = alloc(rows * heads * engram_row_bytes) + alloc(rows * heads) + alloc(rows * heads * 4) + alloc(rows * 4);
    return widened + staged + 2 * alloc(rows * e * 4) + 8 * alloc(rows * hc_streams * h * 4);
}

/// The Engram table's row width and a row's bytes (exllamav3 `exl3_ngram_trellis` K 8: `engram/trellis.zig`, whose
/// test holds them equal).
pub const engram_row_dim: u64 = 96;
pub const engram_row_bytes: u64 = 98;

/// One layer's working set at `rows` rows whose keys end at `seq`: its transients outside attention and the experts
/// (`layerTransient`), the wider of an indexed and a sliding layer's attention, one routed call and an Engram layer's
/// update.
pub fn layerSet(c: *const Config, sv: Serve, rows: u64, seq: u64) u64 {
    return layerTransient(c, rows) + @max(indexedSet(c, sv, rows, seq), slidingSet(c, sv, rows, seq)) + moeCallBytes(c, rows) + engramSet(c, rows);
}

/// The same bounded pipeline covers multi-row forwards and affine Hy4.1 single-token decode.
pub fn pipelineDecode(c: *const Config) bool {
    return c.requires_affine_experts and c.sw.cadence == 1;
}

/// Layers whose work can overlap on the GPU, including the current layer.
pub fn layersInFlight(c: *const Config, rows: u64) u64 {
    return if ((c.sw.cadence == 1 and rows > 1) or pipelineDecode(c)) prompt_inflight + 1 else 1;
}

/// One forward of `rows` rows whose keys end at `seq`: the streams it carries (and under the prompt cadence the outputs
/// of the layers it holds for its depth wait, `model.promptEnd`), the working sets of the layers in flight
/// (`layersInFlight`, each the widest layer's) and the head on its last rows (`head_tail_rows` of a prompt chunk;
/// every row of a decode step or a verify window).
pub fn forwardBytes(c: *const Config, sv: Serve, rows: u64, seq: u64) u64 {
    const n = layersInFlight(c, rows);
    const held_outs = (n - 1) * alloc(rows * hc_streams * @as(u64, c.hidden_size) * 4);
    return streamsBytes(c, rows) + held_outs + n * layerSet(c, sv, rows, seq) + headBytes(c, @min(rows, head_tail_rows));
}

/// One draft round's transient after `seq` context tokens (0 without the drafter), every draft layer's terms live at
/// once (the draft is one graph): each layer's attention over the history (`dfly.attention`: under `Dfly.sparse` the
/// source row's at most `candidate()` selected rows gathered and joined to the block's, their positions sorted out of
/// the selection, and `model.foldedCore`'s scores; else every history row joined to the block's, `model.attendPieces`'
/// scores and the history mask) and the block's own rows; then the verify forward of `dfly_block` rows and the heads of
/// the drafts.
pub fn dflyRoundBytes(c: *const Config, sv: Serve, seq: u64) u64 {
    const d = c.dfly orelse return 0;
    const b: u64 = d.queryRows();
    const drafts: u64 = if (d.logit_correction == null) dfly_drafts else dfly21_drafts;
    const verify = drafts + 1;
    const row: u64 = (c.kv_lora_rank + c.qk_rope) * 4;
    const heads: u64 = c.heads;
    const own = 3 * alloc(b * d.mlp * 4) + 2 * alloc(b * heads * (c.qkHead() + c.v_head) * 4) + 8 * alloc(b * c.hidden_size * 4);
    const per = if (d.sparse and seq > c.candidate()) sparse: {
        const w = @min(@as(u64, c.candidate()), seq);
        const keys = w + b;
        // MLX's argpartition over the selection (`dfly.sortedRows`; `Dfly.rows` compacts it in one launch)
        const sort: u64 = if (d.rows) 0 else 3 * alloc(seq * 4);
        break :sparse alloc(w * row) + alloc(keys * row) + sort + alloc(w * 4) + alloc(w) + 6 * alloc(heads * b * (keys + 1) * 4) + 2 * alloc(b * keys);
    } else dense: {
        const keys = seq + b;
        break :dense alloc(keys * row) + 6 * alloc(heads * b * keys * 4) + alloc(b * keys * 4);
    };
    const correction = if (d.logit_correction) |lc|
        drafts * (3 * alloc(@as(u64, lc.intermediate_size) * 4) + 3 * alloc(@as(u64, lc.rank) * 4) +
            4 * alloc(@as(u64, c.hidden_size) * 4) + 2 * alloc(@as(u64, c.vocab_size) * 4))
    else
        0;
    return d.layers * (per + own) + correction + forwardBytes(c, sv, verify, seq + verify) + headBytes(c, verify + drafts);
}

/// Layer 0's dense MLP set that no MoE layer reuses (`reuseCap`'s addend): the gate, up and activation
/// `[rows, intermediate]` f32; 0 without a dense layer.
pub fn denseSet(c: *const Config, rows: u64) u64 {
    for (c.dense_mlp[0..c.num_hidden_layers]) |d| {
        if (d) return rows * c.intermediate_size * 4 * 3;
    }
    return 0;
}

/// `Switches.reuse` 3's raise of MLX's cache limit for a prompt forward of `rows` rows from `pos` (`pf_reuse.begin`):
/// what MLX's cache may hold above its base limit through the run, so the working set counts it (`promptBytes`). Its
/// value is the limit the run was tuned at, kept byte for byte: the composed op chain's one-layer bound at these rows
/// and keys (the pieces, the query side with kv_b's f32 weights, two copies of the cache view, the selection and the
/// group keys' op chain), one routed call and layer 0's dense MLP set, over the shapes' bytes. It is a limit, not a
/// count of buffers, so it takes no allocation size, and its formulas are its own (not the working set's, which round).
pub fn reuseCap(c: *const Config, rows: u64, pos: u64) u64 {
    const T = struct {
        fn pieces(heads: u64, r: u64, keys: u64) u64 {
            const p = @min(r, pieceRows(heads, keys, attn_piece_bytes));
            return heads * p * keys * 4 * 6 + p * keys * 4 * 4;
        }
        fn core(cc: *const Config, heads: u64, r: u64, keys: u64) u64 {
            const lat: u64 = cc.kv_lora_rank;
            return pieces(heads, r, keys) + heads * r * (lat + cc.qk_rope) * 4 * 4 + heads * (cc.qk_nope + cc.v_head) * lat * 4 +
                2 * keys * (lat + cc.qk_rope + cc.idx_head_dim) * 4;
        }
        fn piece(cc: *const Config, r: u64, keys: u64) u64 {
            const groups = keys / cc.idx_ratio + 1;
            return 2 * r * cc.idx_heads * groups * 4 + 4 * r * groups * 4 + 2 * r * keys * 4;
        }
        fn layer(cc: *const Config, r: u64) u64 {
            const h: u64 = cc.hidden_size;
            const qw: u64 = @as(u64, @max(cc.heads, cc.swa_heads)) * @max(cc.qkHead(), cc.v_head);
            return r * hc_streams * h * 4 * 4 + r * h * 4 * 12 + r * qw * 4 * 3 + r * cc.intermediate_size * 4 * 3 + r * cc.num_experts * 4 * 4;
        }
        fn moe(cc: *const Config, r: u64) u64 {
            return r * cc.routed_hidden * 4 * 2 + r * cc.top_k * (3 * @as(u64, cc.moe_intermediate_size) + cc.routed_hidden) * 4;
        }
    };
    const seq = pos + rows;
    const ix_keys = seq + 1;
    var ix = T.core(c, c.heads, rows, ix_keys);
    if (seq > c.candidate()) {
        const p = @min(rows, pieceRows(c.heads, ix_keys, attn_piece_bytes));
        ix += 6 * ix_keys * c.idx_head_dim * 4 + @as(u64, @max(c.sw.sel_depth, 1)) * T.piece(c, p, ix_keys);
    }
    const sl_keys = @min(seq, c.sliding_window - 1 + rows) + 1;
    const sliding = T.core(c, c.swa_heads, rows, sl_keys);
    return T.layer(c, rows) + @max(ix, sliding) + T.moe(c, rows) + denseSet(c, rows);
}

/// `Bill.prefill_bytes`: the working set of one prompt forward of `chunk` rows whose keys end at `seq`, with no KV,
/// ring, state, floor or margin (the engine's own terms): `forwardBytes` and the cache
/// limit the forward raises (`reuseCap`, where `pf_reuse.begin` raises it).
pub fn promptBytes(c: *const Config, sv: Serve, seq: u64, chunk: u64) u64 {
    const rows = @max(@min(seq, chunk), 1);
    const raise = if (c.sw.reuse == 3 and rows >= sv.reuse_min_rows) reuseCap(c, rows, seq - rows) else 0;
    return forwardBytes(c, sv, rows, seq) + raise;
}

/// The working set of one decode step or verify window of `rows` rows whose keys end at `seq`: the forward
/// (`forwardBytes`; no reuse raise, which a decode forward puts back) or the drafter's round, where it is wider
/// (`dflyRoundBytes`). The stock engine bills no decode term; src/ws_attr_test.zig holds the forward to it.
pub fn decodeBytes(c: *const Config, sv: Serve, seq: u64, rows: u64) u64 {
    return @max(forwardBytes(c, sv, @max(rows, 1), seq), dflyRoundBytes(c, sv, seq));
}

/// The layout `Model.sparse_sk`'s prompt kernel is compiled in (src/kernels/sparse_sk.metal's UNROLL and OFF32
/// templates): how the compiler is asked to lay out the kernel's work, never what it computes. `.{}` is the base
/// kernel (the QK k-loop 4 deep, 64-bit row pointers), the words the served layout is proved against (src/sk_test.zig);
/// `served` is the plugin's.
pub const SkOcc = struct {
    /// the QK k-loop unrolled this deep (2 or 4)
    unroll: u8 = 4,
    /// the q, key and value rows as 32-bit element offsets from their buffers in place of 64-bit pointers
    off32: bool = false,

    pub const served: SkOcc = .{ .unroll = 2, .off32 = true };

    pub fn base(o: SkOcc) bool {
        return o.unroll == 4 and !o.off32;
    }

    /// The layout's name (the logs'): u<unroll>, then _off32 where set.
    pub fn name(o: SkOcc, buf: []u8) []const u8 {
        return std.fmt.bufPrint(buf, "u{d}{s}", .{ o.unroll, if (o.off32) "_off32" else "" }) catch "?";
    }
};

/// The rows a last-row prompt's head runs on (`Caps.prompt_last_row`): its chunk's last 64, past turboexl3's 32-row
/// register path, so the head's linear takes the chunk's own path (inkling2's `head_tail_rows`).
pub const head_tail_rows: u64 = 64;

// ── the resident bytes ──
//
// The bytes a load holds in MLX active memory, buffer by buffer at MLX's allocation size (`alloc`): the stored tensors
// it keeps a reference to (the engine's map of the shards' tensors goes once the load has read it, so a tensor the load
// replaced by a copy is not held) and each copy it makes. The stored tensors come from a walk of the pack's safetensors
// headers (`bill_kit.TensorVisitor` over `bill_kit.PackVisitor`: each kept tensor's name, stored dtype, element count
// and bytes at MLX's allocation size; `storedOf`).

/// One class of the pack's tensors as stored: their bytes and elements, each tensor's buffer as stored and as an f32
/// copy at MLX's allocation size (`a_stored`, `a_f32`), and kv_b's per-head halves (`a_split`: each half its own
/// buffer, as stored and as f32).
pub const Tensors = struct {
    bytes: u64 = 0,
    elems: u64 = 0,
    n: u64 = 0,
    a_stored: u64 = 0,
    a_f32: u64 = 0,
    a_split: u64 = 0,
    a_split_f32: u64 = 0,

    pub fn add(t: *Tensors, x: Tensor) void {
        t.bytes += x.bytes;
        t.elems += x.elems;
        t.n += 1;
        t.a_stored += x.held;
        t.a_f32 += alloc(x.elems * 4);
    }

    /// `add`, and the tensor's two halves at `first` of `whole` of its elements (kv_b's k and v rows per head).
    pub fn addSplit(t: *Tensors, x: Tensor, first: u64, whole: u64) void {
        t.add(x);
        const e0 = x.elems / whole * first;
        const e1 = x.elems - e0;
        const elem = if (x.elems == 0) 0 else x.bytes / x.elems;
        t.a_split += alloc(e0 * elem) + alloc(e1 * elem);
        t.a_split_f32 += alloc(e0 * 4) + alloc(e1 * 4);
    }

    /// `groups` buffers that each join an equal share of these tensors (a concat a layer), at `elem` bytes a value
    /// (0: as stored).
    pub fn joined(t: Tensors, groups: u64, elem: u64) u64 {
        if (groups == 0 or t.n == 0) return 0;
        const bytes = if (elem == 0) t.bytes else t.elems * elem;
        return groups * alloc(bytes / groups);
    }
};

/// One stored tensor as the walk yields it (`bill_kit.StoredTensor`): its bytes as stored (its elements at its
/// dtype's size, `dtypeBytes`), its elements, its dtype and the bytes its buffer holds (`held`, MLX's allocation size).
pub const Tensor = struct { bytes: u64, elems: u64, dtype: []const u8, held: u64 };

/// The pack's tensors by what the load does with them (`load.zig`).
pub const Stored = struct {
    /// Every tensor the engine loads and the load reads (not the Engram's token maps, which it reads to the host, nor
    /// the drafter's), as stored: the base the classes below add copies to and take freed tensors from.
    all: Tensors = .{},
    /// The MoE routers `[E, hidden]`: an f32 `[hidden, E]` copy (`load.f32TOf`) or, under `router_nax` with every one
    /// fp16 (`router_f16`), an fp16 transpose; the stored ones freed.
    router: Tensors = .{},
    router_f16: bool = true,
    /// The indexer's query projection (an f32 copy; under `idx_qbf16` the stored one kept too) and its head-weight,
    /// token-key, key-value and key-gate projections (f32 copies; the stored ones freed).
    idx_q: Tensors = .{},
    idx_f32t: Tensors = .{},
    /// Every hyper-connection site's mix `hc_fn`: an f32 `[in, out]` copy and, under `hc_fused`, its rows f32 as well
    /// (the stored rows where they are f32).
    hc_fn: Tensors = .{},
    /// Each layer's kv_b, kept, and its per-head k and v copies as stored (`a_split`), beside it.
    kvb: Tensors = .{},
    /// Tensors the load reads as f32 (`load.f32Copy`): the norms, biases and sinks, the indexer's ape, the
    /// hyper-connections' base and scale; an f32 one kept, another widened and freed.
    widened: Tensors = .{},
    /// The Engram's tensors, all freed for the load's own (`engram/layer.zig`), a buffer a layer each: under
    /// `engram_gemv` with every projection bf16 (`engram_w_bf16`) the key and value projections joined as stored and
    /// their biases joined f32, else the key projections joined f32, the value projection f32, the key biases joined f32,
    /// the value bias f32; and the head norms, key norms, query norms and scales joined f32, the gamma f32.
    engram_kw: Tensors = .{},
    engram_vw: Tensors = .{},
    engram_kb: Tensors = .{},
    engram_vb: Tensors = .{},
    engram_hn: Tensors = .{},
    engram_nk: Tensors = .{},
    engram_nq: Tensors = .{},
    engram_sc: Tensors = .{},
    engram_gm: Tensors = .{},
    engram_w_bf16: bool = true,
    /// A dense pack's projections where no quant plugin claims one (`load.Loader.linear`: a transposed copy as stored,
    /// beside it) and its routed experts by projection (`load.stackExperts`: each expert's f32 form, and an f32
    /// `[E, out, in]` stack a layer).
    linears: Tensors = .{},
    ex_gate: Tensors = .{},
    ex_up: Tensors = .{},
    ex_down: Tensors = .{},
    /// A drafter that rides the shards (a fixture's).
    dfly: DflyStored = .{},
};

/// The drafter's tensors as stored (`dfly.load`): every tensor it reads (`all`), its kv_b (without `lean` kept, its
/// per-head copies beside it; with it, the copies alone: as stored under `kvb16`, else f32), the projections the lean
/// load joins a layer each (q_a | kv_a | linear_gate, the MLP's gate | up) and once (hidden_correction's gate | up),
/// and the tensors it reads as f32 (norms, sinks, the fusion gate).
pub const DflyStored = struct {
    all: Tensors = .{},
    kvb: Tensors = .{},
    qkg: Tensors = .{},
    mlp_gu: Tensors = .{},
    hc_gu: Tensors = .{},
    widened: Tensors = .{},
};

/// Whether the load keeps the pack's tensor `key`: the text model only, never an Engram table (the Engram reads its
/// rows from the SSD).
pub fn keeps(key: []const u8) bool {
    if (isEngramTableKey(key)) return false;
    return std.mem.startsWith(u8, key, "model.") or std.mem.startsWith(u8, key, "lm_head.");
}

/// Whether `key` is one of the Engram's table tensors, which it reads from the SSD (`engram.isTableKey`).
pub fn isEngramTableKey(key: []const u8) bool {
    return std.mem.indexOf(u8, key, ".engram_layer.multi_head_embedding.embedding.") != null;
}

/// The bytes the load holds beside its base (`Stored.all`): its copies (`plus`) and the stored tensors it frees
/// (`minus`), each buffer at MLX's allocation size.
pub const Held = struct { plus: u64 = 0, minus: u64 = 0 };

/// An f32 copy of each of `t`'s tensors in place of it: nothing for an f32 tensor the load keeps as is.
fn widen(h: *Held, t: Tensors) void {
    h.plus += t.a_f32;
    h.minus += t.a_stored;
}

/// What a load of `r` (a config as its load runs it) holds of `s` beside the stored tensors (`load.zig`).
pub fn derivedHeld(r: *const Config, s: *const Stored) Held {
    var h: Held = .{};
    if (!(r.router_nax and s.router_f16)) widen(&h, s.router);
    widen(&h, s.idx_q);
    if (r.idx_qbf16) h.minus -= s.idx_q.a_stored;
    widen(&h, s.idx_f32t);
    widen(&h, s.hc_fn);
    if (r.opts.hc_fused) h.plus += s.hc_fn.a_f32;
    h.plus += s.kvb.a_split;
    widen(&h, s.widened);
    const n: u64 = r.engramCount();
    inline for (.{ "engram_kw", "engram_vw", "engram_kb", "engram_vb", "engram_hn", "engram_nk", "engram_nq", "engram_sc", "engram_gm" }) |f| h.minus += @field(s, f).a_stored;
    if (n > 0) {
        if (r.engram_gemv and s.engram_w_bf16) {
            var w = s.engram_kw;
            w.bytes += s.engram_vw.bytes;
            w.n += s.engram_vw.n;
            var b = s.engram_kb;
            b.elems += s.engram_vb.elems;
            b.n += s.engram_vb.n;
            h.plus += w.joined(n, 0) + b.joined(n, 4);
        } else h.plus += s.engram_kw.joined(n, 4) + s.engram_vw.joined(n, 4) + s.engram_kb.joined(n, 4) + s.engram_vb.joined(n, 4);
        h.plus += s.engram_hn.joined(n, 4) + s.engram_nk.joined(n, 4) + s.engram_nq.joined(n, 4) + s.engram_sc.joined(n, 4) + s.engram_gm.joined(n, 4);
        // each layer's table head biases, f16 `[heads, 96]` (`engram.layer.LayerWeights.bias`: read from
        // ngram_embedding.safetensors, outside the shards' walk): heads x 96 = the lookup's width
        h.plus += n * alloc(@as(u64, r.engram_width) * 2);
    }
    h.plus += s.linears.a_stored;
    var moe_layers: u64 = 0;
    for (r.dense_mlp[0..r.num_hidden_layers]) |d| moe_layers += @intFromBool(!d);
    inline for (.{ "ex_gate", "ex_up", "ex_down" }) |f| {
        widen(&h, @field(s, f));
        h.plus += @field(s, f).joined(moe_layers, 4);
    }
    return h;
}

/// What the drafter holds (none without it): every tensor it reads (`Stored.dfly`: a pack's `dfly.safetensors`, its
/// map freed after the load, or the shards'), less what its load frees for its own copies: its f32 forms, its kv_b's
/// per-head copies and, under `lean`, its joined projections.
pub fn dflyHeld(r: *const Config, s: *const Stored) Held {
    const d = r.dfly orelse return .{};
    const ds = s.dfly;
    var h: Held = .{ .plus = ds.all.a_stored };
    widen(&h, ds.widened);
    if (d.lean) {
        h.plus += if (d.kvb16) ds.kvb.a_split else ds.kvb.a_split_f32;
        h.minus += ds.kvb.a_stored + ds.qkg.a_stored + ds.mlp_gu.a_stored + ds.hc_gu.a_stored;
        h.plus += ds.qkg.joined(d.layers, 0) + ds.mlp_gu.joined(d.layers, 0) + ds.hc_gu.joined(1, 0);
    } else h.plus += ds.kvb.a_split;
    return h;
}

fn ends(k: []const u8, suffixes: []const []const u8) bool {
    for (suffixes) |s| if (std.mem.endsWith(u8, k, s)) return true;
    return false;
}

/// The projections `load.Loader.linear` reads: a dense pack's `.weight` (a quant plugin claims a pack's own form).
const linear_suffixes = [_][]const u8{
    ".q_a_proj.weight",                 ".q_b_proj.weight",                 ".kv_a_proj_with_mqa.weight",
    ".linear_gate.weight",              ".o_proj.weight",                   ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",              ".mlp.down_proj.weight",            ".routed_expert_down_proj.weight",
    ".routed_expert_up_proj.weight",    ".shared_experts.gate_proj.weight", ".shared_experts.up_proj.weight",
    ".shared_experts.down_proj.weight",
};

/// The tensors `load.zig` reads as f32 (`f32Of`) outside the indexer and the hyper-connections.
const widened_suffixes = [_][]const u8{
    "input_layernorm.weight",     "post_attention_layernorm.weight", "q_a_layernorm.weight", "kv_a_layernorm.weight",
    "post_proj_norm.weight",      "learnable_sink_param",            "post_fc2_norm.weight", "e_score_correction_bias",
    "combine_output_norm.weight",
};

/// The drafter's tensors `dfly.load` reads as f32 (its `f32Of`), by their names after `dfly_prefix`.
const dfly_widened_suffixes = [_][]const u8{
    "input_layernorm.weight",      "post_attention_layernorm.weight",      "q_a_layernorm.weight",                "kv_a_layernorm.weight",
    "post_proj_norm.weight",       "learnable_sink_param",                 "mtp_fusion.enorm.weight",             "mtp_fusion.hnorm.weight",
    "mtp_fusion.gate",             "hidden_correction.hidden_norm.weight", "hidden_correction.embed_norm.weight", "final_norm.weight",
    "mtp_fusion.gate1",            "mtp_fusion.gate2",                     "logit_correction.hidden_norm.weight", "logit_correction.embed_norm.weight",
    "logit_correction.slot_scale", "confidence_head.proj.bias",
};

/// The drafter's tensor `local` (its name after `dfly_prefix`) into `ds`. The DFly2 loader ignores its confidence head.
fn classifyDfly(ds: *DflyStored, c: *const Config, local: []const u8, t: Tensor) bool {
    if (std.mem.startsWith(u8, local, "confidence_head.") and
        (c.dfly == null or c.dfly.?.logit_correction == null)) return false;
    ds.all.add(t);
    if (std.mem.endsWith(u8, local, ".self_attn.kv_b_proj.weight")) {
        ds.kvb.addSplit(t, c.qk_nope, c.qk_nope + c.v_head);
    } else if (ends(local, &.{ ".self_attn.q_a_proj.weight", ".self_attn.kv_a_proj_with_mqa.weight", ".self_attn.linear_gate.weight" })) {
        ds.qkg.add(t);
    } else if (ends(local, &.{ ".mlp.gate_proj.weight", ".mlp.up_proj.weight" })) {
        ds.mlp_gu.add(t);
    } else if (ends(local, &.{ "hidden_correction.gate_proj.weight", "hidden_correction.up_proj.weight", "logit_correction.gate_proj.weight", "logit_correction.up_proj.weight" })) {
        ds.hc_gu.add(t);
    } else if (ends(local, &dfly_widened_suffixes)) ds.widened.add(t);
    return true;
}

/// The pack's tensor `k` into `s` by what the load does with it (`Stored`; `c`'s geometry: kv_b's halves); a tensor in
/// no class is kept as stored (the embedding, a quant plugin's tensors), one the load does not keep is skipped. The
/// per-dtype decisions are the load's: a router kept fp16 only when stored F16, the Engram's projections joined as
/// stored only when all are BF16.
pub fn classify(s: *Stored, c: *const Config, k: []const u8, t: Tensor) void {
    const has = struct {
        fn in(x: []const u8, part: []const u8) bool {
            return std.mem.indexOf(u8, x, part) != null;
        }
    }.in;
    if (!keeps(k)) return;
    if (std.mem.startsWith(u8, k, dfly_prefix)) {
        _ = classifyDfly(&s.dfly, c, k[dfly_prefix.len..], t);
        return;
    }
    // the Engram's token maps: read to the host
    if (has(k, ".engram_layer.") and std.mem.endsWith(u8, k, ".lookup_table")) return;
    s.all.add(t);
    if (has(k, ".engram_layer.")) {
        const weight = std.mem.endsWith(u8, k, ".weight");
        if (has(k, ".key_projs.")) {
            if (weight) s.engram_kw.add(t) else s.engram_kb.add(t);
        } else if (has(k, ".value_proj.")) {
            if (weight) s.engram_vw.add(t) else s.engram_vb.add(t);
        } else if (has(k, ".lookup_per_head_norms.")) {
            s.engram_hn.add(t);
        } else if (has(k, ".norm_key.")) {
            s.engram_nk.add(t);
        } else if (has(k, ".norm_query.")) {
            s.engram_nq.add(t);
        } else if (has(k, ".unified_per_hc_scales.")) {
            s.engram_sc.add(t);
        } else if (std.mem.endsWith(u8, k, ".unified_pre_gamma")) {
            s.engram_gm.add(t);
        }
        if (weight and (has(k, ".key_projs.") or has(k, ".value_proj.")) and !std.mem.eql(u8, t.dtype, "BF16")) s.engram_w_bf16 = false;
    } else if (std.mem.endsWith(u8, k, ".mlp.gate.weight")) {
        s.router.add(t);
        if (!std.mem.eql(u8, t.dtype, "F16")) s.router_f16 = false;
    } else if (has(k, ".compressed_indexer.")) {
        if (std.mem.endsWith(u8, k, ".query_projection.weight")) {
            s.idx_q.add(t);
        } else if (ends(k, &.{ ".head_weight_projection.weight", ".token_key_projection.weight", ".key_value_projection.weight", ".key_gate_projection.weight" })) {
            s.idx_f32t.add(t);
        } else if (ends(k, &.{ ".token_key_norm.weight", ".intra_group_ape", ".key_norm.weight" })) {
            s.widened.add(t);
        }
    } else if (std.mem.endsWith(u8, k, "_fn")) {
        s.hc_fn.add(t);
    } else if (ends(k, &.{ "_base", "_scale" })) {
        s.widened.add(t);
    } else if (std.mem.endsWith(u8, k, ".self_attn.kv_b_proj.weight")) {
        if (std.mem.eql(u8, t.dtype, "U32")) {
            // The loader keeps the dequantized matrix and its two contiguous BF16 halves.
            // Headers do not distinguish 4 and 8 bits here. Eight values per word bounds both.
            const bytes = t.elems * 8 * 2;
            const key = bytes / (c.qk_nope + c.v_head) * c.qk_nope;
            s.kvb.a_split += alloc(bytes) + alloc(key) + alloc(bytes - key);
        } else s.kvb.addSplit(t, c.qk_nope, c.qk_nope + c.v_head);
    } else if (has(k, ".mlp.experts.") and std.mem.endsWith(u8, k, ".weight")) {
        // The native affine bank is already stacked and stays packed in the loader.
        if (!std.mem.eql(u8, t.dtype, "U32")) {
            if (std.mem.endsWith(u8, k, ".gate_proj.weight")) s.ex_gate.add(t) else if (std.mem.endsWith(u8, k, ".up_proj.weight")) s.ex_up.add(t) else s.ex_down.add(t);
        }
    } else if (ends(k, &linear_suffixes) or std.mem.eql(u8, k, "lm_head.weight")) {
        // The affine kernels consume the stored orientation directly.
        if (!std.mem.eql(u8, t.dtype, "U32")) s.linears.add(t);
    } else if (ends(k, &widened_suffixes) or std.mem.eql(u8, k, "model.norm.weight")) {
        s.widened.add(t);
    }
}

/// A safetensors dtype's element bytes; null for one it does not name.
pub fn dtypeBytes(dt: []const u8) ?u64 {
    const sizes = [_]struct { []const u8, u64 }{
        .{ "BOOL", 1 }, .{ "U8", 1 },  .{ "I8", 1 },  .{ "F8_E4M3", 1 }, .{ "F8_E5M2", 1 }, .{ "F16", 2 },
        .{ "BF16", 2 }, .{ "I16", 2 }, .{ "U16", 2 }, .{ "F32", 4 },     .{ "I32", 4 },     .{ "U32", 4 },
        .{ "F64", 8 },  .{ "I64", 8 }, .{ "U64", 8 },
    };
    for (sizes) |x| if (std.mem.eql(u8, x[0], dt)) return x[1];
    return null;
}

pub const StoredOf = union(enum) { ok: Stored, refused: abi.Verdict };

/// `Stored` from the walk of the pack (`tensors`: the shards its index names and, for a drafter in its own
/// file beside an index, `dfly.safetensors`, `Dfly.own_file`) at `c`'s geometry. Refused where the walk is (a file it
/// cannot read, by name) or a tensor's dtype is one `dtypeBytes` does not name.
pub fn storedOf(c: *const Config, tensors: *const bill_kit.TensorVisitor) StoredOf {
    const Walk = struct {
        c: *const Config,
        s: Stored = .{},
        unknown: bool = false,
        fn each(user: ?*anyopaque, t: *const bill_kit.StoredTensor) bool {
            const w: *@This() = @ptrCast(@alignCast(user.?));
            const dt = t.dtype.slice();
            const elem = dtypeBytes(dt) orelse {
                w.unknown = true;
                return false;
            };
            classify(&w.s, w.c, t.name.slice(), .{ .bytes = t.elements * elem, .elems = t.elements, .dtype = dt, .held = t.bytes });
            return true;
        }
    };
    var w: Walk = .{ .c = c };
    const extra = [_][]const u8{dfly_file};
    const own = if (c.dfly) |d| d.own_file else false;
    const ex: []const []const u8 = if (own) &extra else &.{};
    const v = tensors.visit(tensors.ctx, ex, &w, &Walk.each);
    if (!v.isOk()) return .{ .refused = v };
    if (w.unknown) return .{ .refused = unsupported("the resident bytes: a stored tensor of a dtype safetensors does not name") };
    return .{ .ok = w.s };
}

/// Whether the linears' rows are f32 (`Model.act`): an f32 pack's (its embedding f32); a bf16 pack's are bf16.
pub fn linearsF32(embed_f32: bool) bool {
    return embed_f32;
}

// ── tests ──

const testing = std.testing;
const fixture = kit.sdk.fixture;
/// Original Hy4-flash store for the reference fixtures.
const f32_rows = bill_kit.KvStore.atShapeBits(32, .bf16);

/// The plugin's `keep_key` (`keeps`), for the walk in these tests.
fn keepC(_: *const abi.Parsed, key: abi.Str) callconv(.c) bool {
    return keeps(key.slice());
}

/// `walkPack`'s result: the walk's `Stored`, or its refusal's text (copied into the caller's buffer).
const Walked = struct { stored: ?Stored = null, why: []const u8 = "" };

/// `files` written to a temporary directory and walked by the plugin's tensor visitor (`bill_kit.PackVisitor`: the
/// headers only, so a file may be its header alone) for `p`'s config.
fn walkPack(files: []const fixture.File, p: *const abi.Parsed, why: []u8) !Walked {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    for (files) |f| try tmp.dir.writeFile(io, .{ .sub_path = f.name, .data = f.bytes });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var pv: bill_kit.PackVisitor = .{ .io = io, .gpa = testing.allocator, .model_dir = path, .keep = .{ .p = p, .key = &keepC } };
    const v = pv.visitor();
    return switch (storedOf(of(p), &v)) {
        .ok => |x| .{ .stored = x },
        .refused => |r| blk: {
            const n = @min(why.len, r.why.slice().len);
            @memcpy(why[0..n], r.why.slice()[0..n]);
            break :blk .{ .why = why[0..n] };
        },
    };
}

/// `walkPack`'s `Stored`, failing the test where the walk is refused.
fn mustWalk(files: []const fixture.File, p: *const abi.Parsed) !Stored {
    var why: [320]u8 = undefined;
    const w = try walkPack(files, p, &why);
    return w.stored orelse {
        std.debug.print("hy4f config: the walk refused: {s}\n", .{w.why});
        return error.WalkRefused;
    };
}

/// A safetensors file that is `json`, its header, alone.
fn headerOnly(a: std.mem.Allocator, json: []const u8) ![]u8 {
    const bytes = try a.alloc(u8, 8 + json.len);
    std.mem.writeInt(u64, bytes[0..8], json.len, .little);
    @memcpy(bytes[8..], json);
    return bytes;
}

/// The published packs' tensors the load turns into copies, at `c`'s geometry and their published dtypes, one a layer
/// (the routers fp16; the indexer's query, head-weight and token-key projections bf16, its key-value and key-gate
/// projections and ape f32; every hyper-connection mix f32; kv_b fp16; the Engram's projections and biases bf16), as a
/// shard's header and its index; with `dfly`, that `dfly.safetensors` header beside them. The tensors kept as stored
/// (the quant plugin's, the embedding, the norms) are left out: these tests read the copies.
fn publishedFiles(a: std.mem.Allocator, c: *const Config, dfly: ?[]const u8) ![]fixture.File {
    return publishedFilesAt(a, c, dfly, "BF16");
}

/// `publishedFiles` with the indexer's query, head-weight and token-key projections stored `idx` ("BF16" in our packs;
/// "F16" in the turboderp repack, which decodes the query projection to fp16 and keeps turboderp's fp16 head-weight and
/// token-key projections where the round trip to bf16 is not exact).
fn publishedFilesAt(a: std.mem.Allocator, c: *const Config, dfly: ?[]const u8, idx: []const u8) ![]fixture.File {
    const shard = "model-00001-of-00001.safetensors";
    var entries: std.ArrayList([]const u8) = .empty;
    var names: std.ArrayList([]const u8) = .empty;
    var at: u64 = 0;
    const T = struct { name: []const u8, dt: []const u8, elem: u64, n: u64 };
    var list: std.ArrayList(T) = .empty;
    const h: u64 = c.hidden_size;
    const hd: u64 = c.idx_head_dim;
    const hc: u64 = hc_streams;
    for (0..c.num_hidden_layers) |l| {
        const P = try std.fmt.allocPrint(a, "model.layers.{d}.", .{l});
        if (!c.dense_mlp[l]) try list.append(a, .{ .name = try std.mem.concat(a, u8, &.{ P, "mlp.gate.weight" }), .dt = "F16", .elem = 2, .n = @as(u64, c.num_experts) * h });
        if (c.indexed[l]) {
            const X = try std.mem.concat(a, u8, &.{ P, "self_attn.compressed_indexer." });
            for ([_]T{
                .{ .name = "query_projection.weight", .dt = idx, .elem = 2, .n = @as(u64, c.idx_heads) * hd * c.q_lora_rank },
                .{ .name = "head_weight_projection.weight", .dt = idx, .elem = 2, .n = @as(u64, c.idx_heads) * h },
                .{ .name = "token_key_projection.weight", .dt = idx, .elem = 2, .n = hd * h },
                .{ .name = "key_value_projection.weight", .dt = "F32", .elem = 4, .n = hd * hd },
                .{ .name = "key_gate_projection.weight", .dt = "F32", .elem = 4, .n = hd * hd },
                .{ .name = "intra_group_ape", .dt = "F32", .elem = 4, .n = @as(u64, c.idx_ratio) * hd },
            }) |t| try list.append(a, .{ .name = try std.mem.concat(a, u8, &.{ X, t.name }), .dt = t.dt, .elem = t.elem, .n = t.n });
        }
        for ([_][]const u8{ "attn_hc_fn", "ffn_hc_fn" }) |f| try list.append(a, .{ .name = try std.mem.concat(a, u8, &.{ P, f }), .dt = "F32", .elem = 4, .n = 2 * hc * hc * h });
        try list.append(a, .{ .name = try std.mem.concat(a, u8, &.{ P, "self_attn.kv_b_proj.weight" }), .dt = "F16", .elem = 2, .n = @as(u64, c.headsOf(@intCast(l))) * (c.qk_nope + c.v_head) * c.kv_lora_rank });
        if (c.engram[l]) {
            const E = try std.mem.concat(a, u8, &.{ P, "engram_layer." });
            const e: u64 = c.engram_width;
            for (0..hc) |i| {
                try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}key_projs.{d}.weight", .{ E, i }), .dt = "BF16", .elem = 2, .n = h * e });
                try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}key_projs.{d}.bias", .{ E, i }), .dt = "BF16", .elem = 2, .n = h });
            }
            try list.append(a, .{ .name = try std.mem.concat(a, u8, &.{ E, "value_proj.weight" }), .dt = "BF16", .elem = 2, .n = h * e });
            try list.append(a, .{ .name = try std.mem.concat(a, u8, &.{ E, "value_proj.bias" }), .dt = "BF16", .elem = 2, .n = h });
        }
    }
    try list.append(a, .{ .name = "model.hc_head_fn", .dt = "F32", .elem = 4, .n = hc * hc * h });
    for (list.items) |t| {
        try entries.append(a, try std.fmt.allocPrint(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ t.name, t.dt, t.n, at, at + t.n * t.elem }));
        try names.append(a, try std.fmt.allocPrint(a, "\"{s}\":\"{s}\"", .{ t.name, shard }));
        at += t.n * t.elem;
    }
    var files: std.ArrayList(fixture.File) = .empty;
    try files.append(a, .{ .name = shard, .bytes = try headerOnly(a, try std.mem.concat(a, u8, &.{ "{", try std.mem.join(a, ",", entries.items), "}" })) });
    try files.append(a, .{ .name = index_file, .bytes = try std.mem.concat(a, u8, &.{ "{\"weight_map\":{", try std.mem.join(a, ",", names.items), "}}" }) });
    if (dfly) |d| try files.append(a, .{ .name = dfly_file, .bytes = try headerOnly(a, d) });
    return files.items;
}

/// The walk of `publishedFiles` at `p`'s geometry.
fn publishedStored(p: *const abi.Parsed, dfly: ?[]const u8) !Stored {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    return mustWalk(try publishedFiles(arena.allocator(), of(p), dfly), p);
}

/// What the load holds beside its stored tensors: `derivedHeld`'s copies less what it frees.
fn derivedBytes(c: *const Config, s: *const Stored) u64 {
    const h = derivedHeld(c, s);
    return h.plus -| h.minus;
}

fn parseJson(json: []const u8, out: *abi.Parsed) abi.Verdict {
    return parseJsonWith(json, options, out);
}

fn parseJsonWith(json: []const u8, o: Options, out: *abi.Parsed) abi.Verdict {
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    const dir = mem.packDir();
    return parseWith(&dir, abi.Str.of(json), .{}, null, true, o, out);
}

/// OpensourceWTF/Hy4-flash-exl3's config.json (branch 2.25bpw) as published.
pub const pack_config = @embedFile("src/testdata/pack_config_2.25bpw.json");

const pack_indexed = [_]u32{ 0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41 };

test "hy4f config: the 2.25bpw pack's geometry, 12 indexed layers, one dense layer, Engram before layers 1/11/21/31" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(pack_config, &p).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    try testing.expectEqual(@as(u32, 42), c.num_hidden_layers);
    try testing.expectEqual(@as(u32, 3072), c.hidden_size);
    try testing.expectEqual(@as(u32, 120832), c.vocab_size);
    try testing.expectEqual(@as(f32, 1e-5), c.rms_norm_eps);
    try testing.expectEqual(@as(u32, 32), c.heads);
    try testing.expectEqual(@as(u32, 64), c.swa_heads);
    try testing.expectEqual(@as(u32, 1024), c.q_lora_rank);
    try testing.expectEqual(@as(u32, 512), c.kv_lora_rank);
    try testing.expectEqual(@as(u32, 192), c.qk_nope);
    try testing.expectEqual(@as(u32, 64), c.qk_rope);
    try testing.expectEqual(@as(u32, 256), c.v_head);
    try testing.expectEqual(@as(u32, 512), c.sliding_window);
    try testing.expectEqual(@as(f32, 1e7), c.theta_indexed);
    try testing.expectEqual(@as(f32, 1e4), c.theta_sliding);
    try testing.expectEqual(@as(u32, 16), c.idx_heads);
    try testing.expectEqual(@as(u32, 128), c.idx_head_dim);
    try testing.expectEqual(@as(u32, 4), c.idx_ratio);
    try testing.expectEqual(@as(u32, 512), c.idx_group_topk);
    try testing.expectEqual(@as(u32, 2048), c.candidate());
    try testing.expectEqual(@as(f32, 1e-6), c.hc_eps);
    try testing.expectEqual(@as(f32, 2.0), c.hc_magnitude);
    try testing.expectEqual(@as(u32, 13824), c.intermediate_size);
    try testing.expectEqual(@as(u32, 1536), c.moe_intermediate_size);
    try testing.expectEqual(@as(u32, 1536), c.routed_hidden);
    try testing.expectEqual(@as(u32, 512), c.num_experts);
    try testing.expectEqual(@as(u32, 16), c.top_k);
    try testing.expectEqual(@as(f32, 3.998), c.routed_scale);
    try testing.expectEqual(@as(f32, 10), c.swiglu_limit);
    try testing.expectEqual(@as(u32, 120002), c.pad);
    var ix: [max_layers]bool = @splat(false);
    for (pack_indexed) |l| ix[l] = true;
    try testing.expectEqualSlices(bool, ix[0..42], c.indexed[0..42]);
    try testing.expectEqual(@as(u32, 12), c.indexedCount());
    for (0..42) |l| try testing.expectEqual(l == 0, c.dense_mlp[l]);
    for (0..42) |l| try testing.expectEqual(l == 1 or l == 11 or l == 21 or l == 31, c.engram[l]);
    try testing.expectEqual(@as(u32, 120025), p.shell.eos[0]);
    try testing.expectEqual(@as(u32, 1), p.shell.eos_count);
    try testing.expectEqual(@as(i64, 120000), p.shell.bos);
    try testing.expect(p.caps.moe and p.caps.prompt_last_row and !p.caps.streamed_weights);
    // the Engram's id history: one recurrent entry per layer (layer 0's carries it); its projections in the bill
    try testing.expectEqual(@as(u32, 42), p.cache.ssm_state.entries);
    try testing.expectEqual(@as(u32, 1536), c.engram_width);
    const eg: u64 = 4 * 5 * (1536 * 3072 + 3072) * 4;
    const st = try publishedStored(&p, null);
    try testing.expect(derivedBytes(c, &st) > eg and derivedBytes(c, &st) < eg + (2 << 30));
    try testing.expectEqual(@as(?Codebook, .mcg), c.codebook);
}

test "hy4f config: the pack's codebook: mcg (the 2.25bpw pack) and mul1 (turboderp's sc_2.00bpw quantization_config) read, none without an exllamav3 quantization_config, another or none named refused" {
    const a = testing.allocator;
    const key = "\"quantization_config\": ";
    const at = std.mem.indexOf(u8, pack_config, key) orelse return error.TestUnexpectedResult;
    // the block's end: its closing brace (it holds the calibration object)
    var end = at + key.len;
    var depth: usize = 0;
    while (end < pack_config.len) : (end += 1) {
        if (pack_config[end] == '{') depth += 1;
        if (pack_config[end] == '}') {
            depth -= 1;
            if (depth == 0) break;
        }
    }
    end += 1;
    const Case = struct { block: []const u8, want: ?Codebook, ok: bool = true };
    for ([_]Case{
        .{ .block = pack_config[at + key.len .. end], .want = .mcg },
        .{ .block = "{\"quant_method\": \"exl3\", \"version\": \"1.6.7\", \"bits\": 2.14, \"head_bits\": 4, \"calibration\": {\"rows\": 384, \"cols\": 4096}, \"out_scales\": \"auto\", \"codebook\": \"mul1\", \"vision_bits\": 6, \"mtp_bits\": 2}", .want = .mul1 },
        .{ .block = "{\"quant_method\": \"fp8\", \"codebook\": \"mul1\"}", .want = null },
        .{ .block = "null", .want = null },
        .{ .block = "{\"quant_method\": \"exl3\", \"codebook\": \"mul2\"}", .want = null, .ok = false },
        .{ .block = "{\"quant_method\": \"exl3\"}", .want = null, .ok = false },
    }) |cs| {
        const json = try std.mem.concat(a, u8, &.{ pack_config[0 .. at + key.len], cs.block, pack_config[end..] });
        defer a.free(json);
        var p: abi.Parsed = .{};
        const v = parseJson(json, &p);
        try testing.expectEqual(cs.ok, v.isOk());
        if (!cs.ok) {
            try testing.expect(std.mem.indexOf(u8, v.why.slice(), "codebook") != null);
            continue;
        }
        defer freeParsed(&p);
        try testing.expectEqual(cs.want, of(&p).codebook);
    }
}

// The resident bytes against what the load holds at the 2.08 pack's shapes and stored dtypes (`publishedFiles`, walked
// by the engine's visitor; this config's geometry: the same model). The engine's map of the shards' tensors goes once the load has read it, so
// each f32T site's f32 `[in, out]` copy (`load.f32TOf`) stands in place of the stored tensor: it adds its f32 bytes and
// frees the stored ones (an f32 site adds nothing), except the indexer's query under `idx_qbf16`, whose stored bf16 the
// load keeps. kv_b's per-head copies (fp16 as stored) sit beside it. The Engram's projections and biases (bf16): f32
// copies in their place, or under `engram_gemv` one joined bf16 weight in place of the projections. Under `router_nax`
// each fp16 router's fp16 transpose takes its place; under `hc_fused` each mix also keeps its stored f32 rows.
test "hy4f config: f32t: the derived bytes are the load's copies less the stored tensors it frees, at the 2.08bpw pack's shapes and dtypes, with every option off and as served" {
    // count, stored [out, in], stored element bytes
    const Site = struct { what: []const u8, n: u64, out: u64, in: u64, elem: u64 };
    const router: Site = .{ .what = "router (fp16)", .n = 41, .out = 512, .in = 3072, .elem = 2 };
    const q: Site = .{ .what = "indexer q (bf16)", .n = 12, .out = 2048, .in = 1024, .elem = 2 };
    const rest = [_]Site{
        .{ .what = "indexer hw (bf16)", .n = 12, .out = 16, .in = 3072, .elem = 2 },
        .{ .what = "indexer tk (bf16)", .n = 12, .out = 128, .in = 3072, .elem = 2 },
        .{ .what = "indexer kv (f32)", .n = 12, .out = 128, .in = 128, .elem = 4 },
        .{ .what = "indexer kg (f32)", .n = 12, .out = 128, .in = 128, .elem = 4 },
    };
    const hc = [_]Site{
        .{ .what = "hc site fn (f32)", .n = 84, .out = 8, .in = 12288, .elem = 4 },
        .{ .what = "hc head fn (f32)", .n = 1, .out = 4, .in = 12288, .elem = 4 },
    };
    const S = struct {
        fn elems(x: Site) u64 {
            return x.n * x.out * x.in;
        }
        /// An f32 copy in place of the stored tensor.
        fn net(x: Site) u64 {
            return elems(x) * (4 - x.elem);
        }
    };
    var rest_net: u64 = 0;
    for (rest) |x| rest_net += S.net(x);
    var hc_elems: u64 = 0;
    for (hc) |x| hc_elems += S.elems(x);
    // kv_b: 12 indexed layers of 32 heads and 30 sliding of 64, (nope 192 + v 256) x lat 512 each, fp16
    const kvb: u64 = (12 * 32 + 30 * 64) * (192 + 256) * 512 * 2;
    // the Engram: 4 layers of 5 projections [3072, 1536] and their biases [3072], bf16; each layer's table head biases
    // f16 [16, 96]
    const ew: u64 = 4 * 5 * 1536 * 3072;
    const eb: u64 = 4 * 5 * 3072;
    const hb: u64 = 4 * alloc(16 * 96 * 2);
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(pack_config, &p).isOk());
    defer freeParsed(&p);
    const st = try publishedStored(&p, null);
    try testing.expect(st.router_f16 and st.engram_w_bf16);
    const off = derivedBytes(of(&p), &st);
    const want_off = S.net(router) + S.net(q) + rest_net + kvb + ew * 2 + eb * 2 + hb;
    var served = Options.served;
    served.dfly = false;
    var ps: abi.Parsed = .{};
    try testing.expect(parseJsonWith(pack_config, served, &ps).isOk());
    defer freeParsed(&ps);
    const gpu = configFor(of(&ps).*, .gpu);
    const on = derivedBytes(&gpu, &st);
    // the joined biases a layer (`engram_gemv`): 5 x 3,072 f32, 61,440 B held at 65,536 (MLX's allocation size)
    const jb: u64 = 4 * alloc(5 * 3072 * 4);
    try testing.expectEqual(@as(u64, 4 * 65_536), jb);
    const want_on = S.elems(q) * 4 + rest_net + hc_elems * 4 + kvb + jb - eb * 2 + hb;
    std.debug.print("hy4f config: f32t: every option off {d} B (router {d}, indexer q {d}, the rest {d}, kv_b {d}, Engram {d}); served {d} B (hc rows {d})\n", .{ off, S.net(router), S.net(q), rest_net, kvb, ew * 2 + eb * 2, on, hc_elems * 4 });
    try testing.expectEqual(@as(u64, 128_974_848), S.net(router));
    try testing.expectEqual(want_off, off);
    try testing.expectEqual(want_on, on);
}

test "hy4f config: the served options are the plugin's default and load as one consistent set; the tests start from every option off" {
    try testing.expect(optionsConflict(&Options.served) == null);
    try testing.expect(optionsConflict(&Options{}) == null);
    try testing.expectEqualDeep(Options{}, options);
    // the pack's config names the drafter: without a dfly.safetensors beside it the parse refuses (the drafter's tests
    // below read one)
    var nd: abi.Parsed = .{};
    try testing.expectEqual(abi.Verdict.Code.unsupported, parseJsonWith(pack_config, Options.served, &nd).code);
    var served = Options.served;
    served.dfly = false;
    var p: abi.Parsed = .{};
    try testing.expect(parseJsonWith(pack_config, served, &p).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    try testing.expect(c.idx_cache and c.gate_fused and c.swiglu_fused and c.qb_rope_fused and c.addnorm_fused and c.qnorm_fused and c.kvnorm_fused);
    try testing.expect(c.down_prep_fused and c.gate_prep_fused and c.pg2_arms and c.router_nax and c.kvb_tile and c.kvb_occ);
    try testing.expect(c.idx_s2 and c.idx_qbf16 and c.idx_poolf and c.idx_pooli and c.engram_gemv and c.engram_ahead and c.engram_pf);
    try testing.expect(c.dfly_gemv);
    try testing.expectEqualDeep(Switches{ .cadence = 1, .reuse = 3, .router_kit = true, .sel_depth = 2 }, c.sw);
    try testing.expectEqualDeep(SkOcc{ .unroll = 2, .off32 = true }, c.sk_occ);
    // an option without the one it builds on is refused by name
    var o = served;
    o.swiglu_fused = false;
    var q: abi.Parsed = .{};
    const v = parseJsonWith(pack_config, o, &q);
    try testing.expectEqual(abi.Verdict.Code.failed, v.code);
    try testing.expect(std.mem.indexOf(u8, v.why.slice(), "SwiGLU") != null);
    try testing.expect(q.private == null);
}

test "hy4f config: the kept group keys are the slot's state, not KV: none at or below the threshold, then the buffer's rows; the state entries declared without Engram" {
    const proof = @import("src/reference.zig").proof_config_json;
    var off: abi.Parsed = .{};
    try testing.expect(parseJson(proof, &off).isOk());
    defer freeParsed(&off);
    try testing.expect(!of(&off).idx_cache);
    try testing.expectEqual(@as(u32, 0), off.cache.ssm_state.entries);
    try testing.expectEqual(@as(u64, 0), stateBytes(of(&off), 30));
    const o: Options = .{ .idx_cache = true, .idx_pooli = true };
    var on: abi.Parsed = .{};
    try testing.expect(parseJsonWith(proof, o, &on).isOk());
    defer freeParsed(&on);
    const c = of(&on);
    try testing.expect(c.idx_cache and c.idx_pooli);
    try testing.expectEqual(@as(u32, 4), on.cache.ssm_state.entries);
    try testing.expectEqual(kvPerToken(of(&off), f32_rows), kvPerToken(c, f32_rows));
    // the proof's indexer: 8 dims at ratio 4 past 12 keys, on 2 layers: at 30 tokens 7 groups in a buffer of 1,024 rows,
    // at 2,400 tokens 600 groups in 2,048 (600 + 512 rounded up to 1,024), f32
    try testing.expectEqual(@as(u64, 0), stateBytes(c, 12));
    try testing.expectEqual(@as(u64, 2 * 1024 * 8 * 4), stateBytes(c, 30));
    try testing.expectEqual(@as(u64, 2 * 2048 * 8 * 4), stateBytes(c, 2400));
    // the pack: 12 layers of 128 dims; at 256K tokens 65,536 groups in 66,560 rows, and the Engram's id history
    var pk: abi.Parsed = .{};
    try testing.expect(parseJsonWith(pack_config, o, &pk).isOk());
    defer freeParsed(&pk);
    try testing.expectEqual(@as(u64, 12 * 704 * 4), kvPerToken(of(&pk), f32_rows));
    try testing.expectEqual(@as(u64, 12 * 66_560 * 128 * 4 + engram_history_bytes), stateBytes(of(&pk), 262_144));
}

test "hy4f config: the fp16 router's transpose stands in place of the stored fp16 (no bytes); off, its f32 copy adds 2 B a weight on the pack's 41 MoE layers" {
    var off: abi.Parsed = .{};
    try testing.expect(parseJson(pack_config, &off).isOk());
    defer freeParsed(&off);
    var p: abi.Parsed = .{};
    try testing.expect(parseJsonWith(pack_config, .{ .router_nax = true }, &p).isOk());
    defer freeParsed(&p);
    try testing.expect(of(&p).router_nax);
    const st = try publishedStored(&p, null);
    try testing.expectEqual(derivedBytes(of(&off), &st) - 41 * 3072 * 512 * 2, derivedBytes(of(&p), &st));
}

test "hy4f config: the cache layout keeps the latent form, an indexed layer's 576 + 128 and a sliding ring of 512 + 64" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(pack_config, &p).isOk());
    defer freeParsed(&p);
    var lc: [max_layers]abi.LayerCache = undefined;
    try testing.expectEqual(@as(u32, 42), layout(&p, null, &lc, max_layers));
    for (lc[0..42], 0..) |l, i| {
        const ixd = std.mem.indexOfScalar(u32, &pack_indexed, @intCast(i)) != null;
        try testing.expectEqual(if (ixd) abi.LayerKind.full else .sliding, l.kind);
        try testing.expect(l.nope and l.kv_heads == 1 and l.kv_source == -1);
        try testing.expectEqual(@as(u32, if (ixd) 0 else 512), l.window);
        try testing.expectEqual(@as(u32, if (ixd) 576 else 512), l.k_dim);
        try testing.expectEqual(@as(u32, if (ixd) 128 else 64), l.v_dim);
    }
    try testing.expect(p.cache.sliding_ring >= 512);
    // 12 x (576 + 128) values a token; a ring row of (512 + 64) values on each of 30 sliding layers; f32.
    const c = of(&p);
    try testing.expectEqual(@as(u64, 12 * 704 * 4), kvPerToken(c, f32_rows));
    try testing.expectEqual(@as(u64, 30 * 576 * 4), ringRowBytes(c, f32_rows));
    // the pack says bfloat16: its Shell and the store at the activation width follow it; hy4f's rows
    // are f32 (the width it declares) whatever the pack's dtype
    try testing.expectEqual(abi.DType.bf16, p.shell.act_dtype);
    try testing.expectEqual(@as(u64, 12 * 704 * 2), kvPerToken(c, kvStore(c, 0)));
    try testing.expectEqual(kvPerToken(c, f32_rows), kvPerToken(c, kvStore(c, 32)));
}

// The Bill's rates at the conformance fixture's geometry (`reference.proofConfig`: 2 indexed and 2 sliding layers, an
// indexer of 8 dims at ratio 4 past 12 keys) as the plugin serves it, against the bytes the forward's buffers hold: the
// rows the forward appends (`model.attention`: each layer's layout row, f32), the rings', and the kept group keys'
// buffer as the step before each forward grows it (`model.growGroupKeys`: to `bill_kit.blockStoreRows` rows of
// the forward's groups whenever it holds fewer) over a prompt in chunks of each width, then verify windows: the state
// copy at every position is the bytes the buffer holds there.
test "hy4f config: price: the Bill's rates at the fixture's geometry are the bytes its forward holds, term by term" {
    const proof = @import("src/reference.zig").proof_config_json;
    var served = Options.served;
    served.dfly = false;
    var p: abi.Parsed = .{};
    try testing.expect(parseJsonWith(proof, served, &p).isOk());
    defer freeParsed(&p);
    const c = configFor(of(&p).*, .gpu);
    var lc: [max_layers]abi.LayerCache = undefined;
    const n = layout(&p, null, &lc, max_layers);
    var full_row: u64 = 0;
    var ring_row: u64 = 0;
    for (lc[0..n]) |l| {
        const row = bill_kit.kvLayerRowBytes(l.kv_heads, l.k_dim, l.v_dim, f32_rows);
        if (l.kind == .full) full_row += row else ring_row += row;
    }
    // the proof pack is f32 and says so (`torch_dtype`)
    try testing.expectEqual(abi.DType.f32, p.shell.act_dtype);
    try testing.expectEqual(abi.DType.f32, c.act_dtype);
    const b = billFor(&c, null);
    try testing.expectEqual(full_row, kvPerToken(&c, f32_rows));
    try testing.expectEqual(ring_row, ringRowBytes(&c, f32_rows));
    try testing.expectEqual(@as(u64, 2 * (16 + 4 + 8) * 4), full_row);
    try testing.expectEqual(@as(u64, 2 * (16 + 4) * 4), ring_row);
    // the stock engine's terms: a token's rows and the kept group keys' share (2 indexed layers, one f32 key of 8
    // values per 4 tokens), a slot's full rings
    try testing.expectEqual(full_row, b.kv_per_token);
    try testing.expectEqual(ring_row * c.ring(), b.fixed_slot_bytes);
    try testing.expectEqual(if (c.idx_cache) @as(u64, 2 * 8) else 0, b.state_per_token);
    try testing.expectEqual(@as(u32, 0), b.prefill_score_width);
    try testing.expectEqual(abi.BillFlags{}, b.flags);
    for ([_]u64{ 1, 3, 6, 7, 64, 512, 4096 }) |chunk| {
        var cap: u64 = 0;
        var pos: u64 = 0;
        while (pos < 6000) {
            const end = pos + @as(u64, if (pos < 5000) chunk else 6);
            if (end > c.candidate()) {
                const groups = end / c.idx_ratio;
                cap = @max(cap, blockStoreRows(groups));
            } else cap = 0;
            const held = c.indexedCount() * alloc(cap * c.idx_head_dim * 4);
            try testing.expectEqual(held, stateBytes(&c, end));
            pos = end;
        }
    }
    // the keys alone (without the in-place buffer): the bill is the held bytes at every position
    var keys_only = c;
    keys_only.idx_pooli = false;
    for ([_]u64{ 12, 13, 30, 4097, 6000 }) |end| {
        // each layer's keys one buffer at MLX's allocation size (6,000 tokens: 1,500 groups, 48,000 B held at 49,152)
        const held: u64 = if (end > 12) 2 * alloc((end / 4) * 8 * 4) else 0;
        try testing.expectEqual(held, stateBytes(&keys_only, end));
    }
}

// At the pack's geometry as served (the kernels' route where they run, `Serve`): the working set of one forward holds no
// KV (a 128K longer prompt adds far less than its 4.1 GiB of rows), is below the composed chain's a CPU load runs, prices
// a verify window's draft round on the source row's selected rows (the dense round a CPU load runs: GiBs), and adds the
// reuse raise at a prompt chunk of 2,048 rows or more.
test "hy4f config: price: the working sets are the served forward's: no KV, the sparse draft round in the decode set, the reuse raise at a wide prompt chunk" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var p: abi.Parsed = .{};
    try testing.expect((try dflyParseWith(a, pack_config, dfly_header, Options.served, &p)).isOk());
    defer freeParsed(&p);
    const c = configFor(of(&p).*, .gpu);
    const cpu = configFor(of(&p).*, .cpu);
    // the served pack's routes: the prompt kernel and the re-pool launch (128-dim keys) serve
    const sv: Serve = .{ .sk_indexed = true, .sk_sliding = true, .pool_kernel = true };
    const gib: u64 = 1 << 30;
    for ([_][2]u64{ .{ 16384, 4096 }, .{ 131072, 512 }, .{ 262144, 512 }, .{ 262144, 6 } }) |x| {
        const W = struct {
            fn of(cc: *const Config, s: Serve, seq: u64, rows: u64) u64 {
                return if (rows <= prompt_min_rows) decodeBytes(cc, s, seq, rows) else promptBytes(cc, s, seq, rows);
            }
        };
        const ws = W.of(&c, sv, x[0], x[1]);
        const kernels_off = W.of(&c, .{}, x[0], x[1]);
        const composed = W.of(&cpu, .{}, x[0], x[1]);
        const raise = if (x[1] <= prompt_min_rows) 0 else ws - forwardBytes(&c, sv, @min(x[0], x[1]), x[0]);
        std.debug.print("hy4f config: price: working set at {d} keys, {d} rows: served {d} MiB (the reuse raise {d} MiB), without the prompt kernel {d} MiB, a CPU load's {d} MiB\n", .{ x[0], x[1], ws >> 20, raise >> 20, kernels_off >> 20, composed >> 20 });
        try testing.expect(ws <= kernels_off);
    }
    try testing.expect(promptBytes(&c, sv, 262144, 512) < promptBytes(&cpu, .{}, 262144, 512));
    try testing.expect(promptBytes(&c, sv, 262144, 512) - promptBytes(&c, sv, 131072, 512) < kvPerToken(&c, f32_rows) * 131072 / 8);
    // a verify window: the sparse round under 1 GiB; a CPU load's dense round over 8 GiB at 256K
    const round = dflyRoundBytes(&c, sv, 262144);
    try testing.expect(round < gib and dflyRoundBytes(&cpu, .{}, 262144) > 8 * gib);
    try testing.expectEqual(@max(forwardBytes(&c, sv, 6, 262144), round), decodeBytes(&c, sv, 262144, 6));
    // a short prompt chunk is a prompt forward: no draft round
    try testing.expectEqual(forwardBytes(&c, sv, 6, 262144), promptBytes(&c, sv, 262144, 6));
    // the reuse raise at a 4,096-row chunk of a 16K prompt, none below `reuse_min_rows`
    try testing.expectEqual(@as(u8, 3), c.sw.reuse);
    try testing.expectEqual(forwardBytes(&c, sv, 4096, 16384) + reuseCap(&c, 4096, 12288), promptBytes(&c, sv, 16384, 4096));
    try testing.expectEqual(forwardBytes(&c, sv, 4096, 16384), promptBytes(&c, .{ .sk_indexed = true, .sk_sliding = true, .pool_kernel = true, .reuse_min_rows = 4097 }, 16384, 4096));
}

// Selection depth d under `pf_host`: up to d pieces on the GPU beside the one the host builds. At a 17,492-token
// prompt in 512-row chunks a piece is 119 rows against 17,493 keys (4,373 groups, 2,048 slots a query), each buffer at
// MLX's allocation size: the heads' scores (33,304,768 B, held 33,308,672), their sum (2,081,548, held 2,097,152), the
// slots and their clamp (974,848 each, held 983,040) and their validity (243,712, held 245,760): 37,617,664 B; and 5
// pieces.
test "hy4f config: price: the selection depth's pieces exactly" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJsonWith(pack_config, .{ .pf_host = true }, &p).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    try testing.expect(c.opts.pf_host);
    const seq: u64 = 17_492;
    try testing.expectEqual(@as(u64, 119), pieceRows(c.heads, seq + 1, attn_piece_bytes));
    try testing.expectEqual(@as(u64, 2048), pickWidth(c, seq / c.idx_ratio));
    const piece: u64 = 37_617_664;
    var cd = c.*;
    for ([_]u8{ 1, 2, 4, 8 }) |d| {
        cd.sw.sel_depth = d;
        const live: u64 = @min(@as(u64, d) + 1, 5);
        try testing.expectEqual(selectionBytes(c, 512, seq) + (live - 2) * piece, selectionBytes(&cd, 512, seq));
    }
    // without the host's pieces: one composed piece
    var composed = c.*;
    composed.opts.pf_host = false;
    try testing.expectEqual(indexerPiece(c, 119, seq + 1), selectionBytes(&composed, 512, seq));
}

// `Switches.reuse` 3's raise stays the limit its runs were tuned at (the composed chain's one-layer bound before the
// bill priced the served forward): the same bytes at the pack's geometry, so the cache a run holds is as before.
test "hy4f config: price: the reuse raise is the limit the run was tuned at, byte for byte" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(pack_config, &p).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    try testing.expectEqual(@as(u64, 8_427_044_928), reuseCap(c, 3584, 0));
    try testing.expectEqual(@as(u64, 8_432_648_192), reuseCap(c, 3584, 13908));
    try testing.expectEqual(@as(u64, 17_087_666_160), reuseCap(c, 8192, 0));
    try testing.expectEqual(@as(u64, 17_096_704_000), reuseCap(c, 8192, 8192));
    var d2 = c.*;
    d2.sw.sel_depth = 2;
    try testing.expectEqual(@as(u64, 5_537_247_216), reuseCap(&d2, 2048, 0));
}

// The resident bytes of the conformance fixture's pack (dense, f32: no quant plugin claims a projection) from the
// walk of its safetensors header (`bill_kit.PackVisitor`): the tensors' bytes in the file, each projection's
// transposed copy beside it, the routed experts' f32 stacks, kv_b's per-head copies, the hyper-connections' f32 rows
// beside their transposed copies (`hc_fused`) and the indexer query's f32 copy beside the stored one (`idx_qbf16`). Every
// other f32 tensor the load reads stays as stored.
test "hy4f config: price: the resident bytes of the fixture's pack from the walk: the load's copies beside the tensors it keeps" {
    const reference = @import("src/reference.zig");
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg = reference.proofConfig();
    const w = try reference.randomWeights(a, &cfg, 7);
    const st = try fixture.safetensors(a, try reference.packTensors(a, &cfg, &w));
    const mem: fixture.MemDir = .{ .files = &.{
        .{ .name = "config.json", .bytes = reference.proof_config_json },
        .{ .name = "model.safetensors", .bytes = st },
    } };
    const dir = mem.packDir();
    var served = Options.served;
    served.dfly = false;
    var p: abi.Parsed = .{};
    try testing.expect(parseWith(&dir, abi.Str.of(reference.proof_config_json), .{}, null, false, served, &p).isOk());
    defer freeParsed(&p);
    const s = try mustWalk(mem.files, &p);
    try testing.expect(!s.router_f16);
    // the geometry's projections (kv_a with its pad rows) and lm_head, f32
    const c = &cfg;
    const h: u64 = c.hidden_size;
    var lin: u64 = @as(u64, c.vocab_size) * h;
    var kvb: u64 = 0;
    var moe_layers: u64 = 0;
    for (0..c.num_hidden_layers) |li| {
        const l: u32 = @intCast(li);
        const heads: u64 = c.headsOf(l);
        lin += c.q_lora_rank * h + heads * c.qkHead() * c.q_lora_rank + (c.kv_lora_rank + c.qk_rope + reference.kv_a_pad) * h + 2 * heads * c.v_head * h;
        kvb += heads * (c.qk_nope + c.v_head) * c.kv_lora_rank;
        if (c.dense_mlp[l]) {
            lin += 3 * @as(u64, c.intermediate_size) * h;
        } else {
            lin += 2 * @as(u64, c.routed_hidden) * h + 3 * @as(u64, c.moe_intermediate_size) * h;
            moe_layers += 1;
        }
    }
    const experts: u64 = moe_layers * c.num_experts * 3 * c.moe_intermediate_size * c.routed_hidden;
    try testing.expectEqual(lin * 4, s.linears.bytes);
    try testing.expectEqual(kvb * 4, s.kvb.bytes);
    try testing.expectEqual(experts, s.ex_gate.elems + s.ex_up.elems + s.ex_down.elems);
    try testing.expectEqual(experts * 4, s.ex_gate.bytes + s.ex_up.bytes + s.ex_down.bytes);
    // the tensors' bytes in the shard, past its header
    const data: u64 = st.len - 8 - std.mem.readInt(u64, st[0..8], .little);
    // Every buffer at MLX's allocation size: three are past one page, the embedding and lm_head [260, 32] f32 (33,280 B,
    // 49,152 held) and lm_head's transposed copy; every other one is its own length.
    const page_rounding: u64 = 3 * (alloc(@as(u64, c.vocab_size) * h * 4) - @as(u64, c.vocab_size) * h * 4);
    try testing.expectEqual(@as(u64, 3 * 15_872), page_rounding);
    const want = data + lin * 4 + experts * 4 + kvb * 4 + s.hc_fn.elems * 4 + s.idx_q.elems * 4 + page_rounding;
    // what the conformance load of this pack holds in MLX active memory (`mlx-serve plugin check`)
    try testing.expectEqual(@as(u64, 445_124), want);
    try testing.expectEqual(want, residentFor(of(&p), .gpu, &s, 256 << 20));
    std.debug.print("hy4f config: price: the fixture pack's resident bytes {d} B (tensors {d}, projections {d}, experts {d}, kv_b {d}, page rounding {d})\n", .{ want, data, lin * 4, experts * 4, kvb * 4, page_rounding });
}

test "hy4f config: price: native affine expert banks and linear projections stay packed" {
    const c = @import("src/reference.zig").proofConfig();
    const packed_weight: Tensor = .{ .bytes = 4096, .elems = 1024, .dtype = "U32", .held = 4096 };
    const group_param: Tensor = .{ .bytes = 256, .elems = 128, .dtype = "BF16", .held = 256 };
    var s: Stored = .{};
    const base = residentFor(&c, .gpu, &s, 0);
    for ([_][]const u8{ "model.layers.1.mlp.experts.gate_proj", "lm_head" }) |name| {
        var key: [96]u8 = undefined;
        classify(&s, &c, try std.fmt.bufPrint(&key, "{s}.weight", .{name}), packed_weight);
        classify(&s, &c, try std.fmt.bufPrint(&key, "{s}.scales", .{name}), group_param);
        classify(&s, &c, try std.fmt.bufPrint(&key, "{s}.biases", .{name}), group_param);
    }
    try testing.expectEqual(base + 2 * (packed_weight.held + 2 * group_param.held), residentFor(&c, .gpu, &s, 0));
}

// The walk refuses by name a file the pack names and does not hold (a drafter's own file beside the index),
// and the resident bytes refuse a stored dtype safetensors does not name rather than size it.
test "hy4f config: price: the resident bytes refuse a walk that is refused, by its file, and a stored dtype they cannot size" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var why: [320]u8 = undefined;
    var p: abi.Parsed = .{};
    try testing.expect((try dflyParse(a, pack_config, dfly_header, true, &p)).isOk());
    defer freeParsed(&p);
    try testing.expect(of(&p).dfly.?.own_file);
    const missing = try walkPack(try publishedFiles(a, of(&p), null), &p, &why);
    try testing.expect(missing.stored == null);
    try testing.expect(std.mem.indexOf(u8, missing.why, dfly_file) != null);
    var q: abi.Parsed = .{};
    try testing.expect(parseJson(pack_config, &q).isOk());
    defer freeParsed(&q);
    const files = try publishedFiles(a, of(&q), null);
    try testing.expect((try walkPack(files, &q, &why)).stored != null);
    // the shard's fp16 routers renamed to a dtype of the same length (the header's length unchanged)
    const bad = try a.dupe(fixture.File, files);
    bad[0].bytes = try std.mem.replaceOwned(u8, a, files[0].bytes, "\"F16\"", "\"Q4X\"");
    const unknown = try walkPack(bad, &q, &why);
    try testing.expect(unknown.stored == null);
    try testing.expect(std.mem.indexOf(u8, unknown.why, "dtype") != null);
}

fn swappedConfig(a: std.mem.Allocator, from: []const u8, to: []const u8) ![]const u8 {
    const i = std.mem.indexOf(u8, pack_config, from) orelse return error.NoSuchText;
    return std.mem.concat(a, u8, &.{ pack_config[0..i], to, pack_config[i + from.len ..] });
}

test "hy4f config: a variant the forward does not model is refused unsupported" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_][2][]const u8{
        .{ "\"gating_type\": \"elementwise\"", "\"gating_type\": \"headwise\"" },
        .{ "\"n_shared_experts\": 1", "\"n_shared_experts\": 2" },
        .{ "\"hc_mult\": 4", "\"hc_mult\": 8" },
        .{ "\"compressed_indexer_key_pooling\": \"gated\"", "\"compressed_indexer_key_pooling\": \"max\"" },
        .{ "\"swa_v_head_dim\": 256", "\"swa_v_head_dim\": 128" },
        .{ "\"learnable_sink\": true", "\"learnable_sink\": false" },
        .{ "\"rope_type\": \"default\"", "\"rope_type\": \"yarn\"" },
        .{ "\"hidden_act\": \"silu\"", "\"hidden_act\": \"gelu\"" },
    };
    for (cases) |cs| {
        var p: abi.Parsed = .{};
        const v = parseJson(try swappedConfig(a, cs[0], cs[1]), &p);
        try testing.expectEqual(abi.Verdict.Code.unsupported, v.code);
        try testing.expect(p.private == null);
    }
}

test "hy4f config: claims model_type hy_v4_flash by type, refuses broken JSON and another type" {
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = pack_config }} };
    const dir = mem.packDir();
    try testing.expect(claims(abi.Str.of("hy_v4_flash"), abi.Str.of(pack_config), &dir) != .no);
    try testing.expect(claims(abi.Str.of("hy_v3"), abi.Str.of("{}"), &dir) == .no);
    var p: abi.Parsed = .{};
    try testing.expectEqual(abi.Verdict.Code.failed, parseJson("{", &p).code);
    try testing.expectEqual(abi.Verdict.Code.unsupported, parseJson("{\"model_type\":\"hy_v3\"}", &p).code);
    try testing.expect(p.private == null);
}

/// The real 2.25bpw pack's `dfly.safetensors` header (87 tensors, bf16).
const dfly_header = @embedFile("src/testdata/dfly_header_2.25bpw.json");

/// A pack dir holding `config`, an index and a `dfly.safetensors` that is `header` alone (the parse reads headers only),
/// as the published packs lay the drafter out: beside the index, outside it.
fn dflyParse(a: std.mem.Allocator, cfg: []const u8, header: ?[]const u8, on: bool, out: *abi.Parsed) !abi.Verdict {
    var o = options;
    o.dfly = on;
    return dflyParseWith(a, cfg, header, o, out);
}

/// `dflyParse` with the options given.
fn dflyParseWith(a: std.mem.Allocator, cfg: []const u8, header: ?[]const u8, o: Options, out: *abi.Parsed) !abi.Verdict {
    var files: std.ArrayList(fixture.File) = .empty;
    try files.append(a, .{ .name = "config.json", .bytes = cfg });
    try files.append(a, .{ .name = index_file, .bytes = "{\"weight_map\":{}}" });
    if (header) |h| try files.append(a, .{ .name = dfly_file, .bytes = try headerOnly(a, h) });
    const mem: fixture.MemDir = .{ .files = files.items };
    const dir = mem.packDir();
    return parseWith(&dir, abi.Str.of(cfg), .{}, null, true, o, out);
}

// A load off the GPU runs the composed options (`configFor`), and the resident bytes count that load: for the published
// pack config with its drafter, the CPU load's are those of a parse with only the kept group keys and the drafter.
test "hy4f config: the resident bytes off the GPU are the composed load's: the router's and the Engram's f32 copies, the drafter's kv_b copies" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const lru: u64 = 256 << 20;
    var p: abi.Parsed = .{};
    try testing.expect((try dflyParseWith(a, pack_config, dfly_header, Options.served, &p)).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    var q: abi.Parsed = .{};
    try testing.expect((try dflyParseWith(a, pack_config, dfly_header, .{ .idx_cache = true, .dfly = true }, &q)).isOk());
    defer freeParsed(&q);
    const cpu = configFor(c.*, .cpu);
    try testing.expect(!cpu.router_nax and !cpu.gate_fused and cpu.idx_cache);
    try testing.expect(!cpu.dfly.?.lean and !cpu.dfly.?.kvb16 and !cpu.dfly.?.sparse and !cpu.dfly.?.rows);
    try testing.expectEqualDeep(Options{ .idx_cache = true, .dfly = true }, cpu.opts);
    try testing.expect(c.dfly.?.own_file);
    const s = try publishedStored(&p, dfly_header);
    try testing.expectEqual(residentFor(of(&q), .gpu, &s, lru), residentFor(c, .cpu, &s, lru));
    try testing.expectEqual(derivedBytes(of(&q), &s), derivedBytes(&cpu, &s));
    // the GPU's served load against it: the routers' fp16 transposes, the lean drafter's kv_b copies in place of its
    // kv_b and the Engram's joined weight in place of the projections add nothing; the indexer query's stored bf16
    // (`idx_qbf16`) and the hyper-connections' f32 rows (`hc_fused`) are held beside the rest
    const d = c.dfly.?;
    const router: u64 = 41 * @as(u64, c.hidden_size) * c.num_experts * 2;
    const kvb: u64 = @as(u64, d.layers) * c.heads * (c.qk_nope + c.v_head) * c.kv_lora_rank * 2;
    try testing.expectEqual(kvb, s.dfly.kvb.bytes);
    // the Engram's projections: f32 copies off the GPU, the joined bf16 weight on it; its biases joined f32 a layer on
    // the GPU (5 x 3,072 f32, at MLX's allocation size 65,536 B), off it the key biases joined and the value bias apart
    const engram = (s.engram_kw.elems + s.engram_vw.elems) * 4 - (s.engram_kw.bytes + s.engram_vw.bytes);
    const biases = 4 * alloc(5 * 3072 * 4) - (s.engram_kb.joined(4, 4) + s.engram_vb.joined(4, 4));
    try testing.expectEqual(@as(u64, 4 * 65_536 - 4 * (49_152 + 12_288)), biases);
    try testing.expectEqual(residentFor(c, .cpu, &s, lru) + s.idx_q.a_stored + s.hc_fn.a_f32 + biases, residentFor(c, .gpu, &s, lru) + router + kvb + engram);
}

fn swapped(a: std.mem.Allocator, text: []const u8, from: []const u8, to: []const u8) ![]const u8 {
    const i = std.mem.indexOf(u8, text, from) orelse return error.NoSuchText;
    return std.mem.concat(a, u8, &.{ text[0..i], to, text[i + from.len ..] });
}

test "hy4f config: the drafter is read from the pack against its dfly.safetensors header; off serves none" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var p: abi.Parsed = .{};
    try testing.expect((try dflyParse(a, pack_config, dfly_header, true, &p)).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    const d = c.dfly.?;
    try testing.expectEqual(@as(u32, 5), d.layers);
    try testing.expectEqual(@as(u32, 120009), d.mask_id);
    try testing.expectEqualSlices(u32, &.{ 25, 29, 33, 37, 41 }, d.kv_layers[0..5]);
    try testing.expectEqualSlices(u32, &.{ 25, 29, 33, 37, 41 }, d.index_layers[0..5]);
    try testing.expectEqual(@as(u32, 9216), d.mlp);
    try testing.expectEqual(@as(u32, 3072), d.hc_inter);
    try testing.expectEqual(@as(u64, dfly_header.len + 8), d.file_bytes);
    // the engine's native rounds: 5 stages, a verify of the bonus token and 5 drafts
    try testing.expectEqual(@as(u32, 5), p.spec.native_stages);
    try testing.expectEqual(@as(u32, 6), p.spec.native_block);
    // the header's 87 tensors: every one but confidence_head's two is read, each once
    const want = try dflyTensors(a, c, &d);
    try testing.expectEqual(@as(usize, 85), want.len);
    try testing.expectEqual(@as(usize, 2), std.mem.count(u8, dfly_header, "confidence_head."));
    for (want) |w| try testing.expectEqual(@as(usize, 1), std.mem.count(u8, dfly_header, try std.mem.concat(a, u8, &.{ "\"", dfly_prefix, w.name, "\"" })));
    // what the load holds of the file: every tensor it reads (all but the confidence head) and, without the lean
    // load, kv_b's per-head copies beside them; its norms, sinks and fusion gate widened to f32
    const s = try publishedStored(&p, dfly_header);
    const ds = s.dfly;
    try testing.expectEqual(@as(u64, 1_691_372_866 - 6_146), ds.all.bytes);
    try testing.expectEqual(@as(u64, 85), ds.all.n);
    try testing.expectEqual(@as(u64, 5 * 32 * 448 * 512 * 2), ds.kvb.bytes);
    // each kv_b half its own buffer, whole pages here (5 layers x (32 x 192 + 32 x 256) x 512 x 2 B)
    try testing.expectEqual(ds.kvb.bytes, ds.kvb.a_split);
    const held = dflyHeld(c, &s);
    try testing.expectEqual(ds.all.a_stored + ds.kvb.a_split + ds.widened.a_f32, held.plus);
    try testing.expectEqual(ds.widened.a_stored, held.minus);
    // the round's terms reach the working set
    try testing.expect(dflyRoundBytes(c, .{}, 17500) > 5 * 32 * 6 * 17500 * 4 * 6);
    // off: no drafter, no stages
    var q: abi.Parsed = .{};
    try testing.expect((try dflyParse(a, pack_config, dfly_header, false, &q)).isOk());
    defer freeParsed(&q);
    try testing.expect(of(&q).dfly == null);
    try testing.expectEqual(@as(u32, 0), q.spec.native_stages);
    try testing.expectEqual(@as(u64, 0), dflyRoundBytes(of(&q), .{}, 17500));
}

/// A `dfly.safetensors` header for `c`'s drafter (`dflyTensors`, offsets consecutive) with every matrix stored `mat`, the
/// sinks and the fusion gate `sink`, every other vector BF16, and the confidence head (`mat`): our packs' dtypes at
/// ("BF16", "BF16"), the turboderp repack's at ("F16", "F32").
fn dflyHeaderAt(a: std.mem.Allocator, c: *const Config, d: *const Dfly, mat: []const u8, sink: []const u8) ![]const u8 {
    var parts: std.ArrayList([]const u8) = .empty;
    try parts.append(a, "\"__metadata__\":{\"format\":\"pt\"}");
    var at: u64 = 0;
    const T = struct { name: []const u8, dt: []const u8, shape: []const u64 };
    var list: std.ArrayList(T) = .empty;
    for (try dflyTensors(a, c, d)) |w| {
        const is_sink = std.mem.endsWith(u8, w.name, "sink_param") or std.mem.eql(u8, w.name, "mtp_fusion.gate");
        const dt = if (w.rank == 2) mat else if (is_sink) sink else "BF16";
        try list.append(a, .{ .name = w.name, .dt = dt, .shape = try a.dupe(u64, w.shape[0..w.rank]) });
    }
    try list.append(a, .{ .name = "confidence_head.proj.weight", .dt = mat, .shape = try a.dupe(u64, &.{ 1, c.hidden_size }) });
    try list.append(a, .{ .name = "confidence_head.proj.bias", .dt = mat, .shape = try a.dupe(u64, &.{1}) });
    for (list.items) |t| {
        var n: u64 = 1;
        for (t.shape) |x| n *= x;
        const bytes = n * (dtypeBytes(t.dt) orelse return error.NoSuchDtype);
        const shape = if (t.shape.len == 1) try std.fmt.allocPrint(a, "{d}", .{t.shape[0]}) else try std.fmt.allocPrint(a, "{d},{d}", .{ t.shape[0], t.shape[1] });
        try parts.append(a, try std.fmt.allocPrint(a, "\"{s}{s}\":{{\"dtype\":\"{s}\",\"shape\":[{s}],\"data_offsets\":[{d},{d}]}}", .{ dfly_prefix, t.name, t.dt, shape, at, at + bytes }));
        at += bytes;
    }
    return std.mem.concat(a, u8, &.{ "{", try std.mem.join(a, ",", parts.items), "}" });
}

// The bill at the turboderp repack's stored dtypes (td-port/MAP.md: the indexer's query, head-weight and token-key
// projections fp16; the drafter's matrices fp16, its sinks and fusion gate f32; the embedding fp16, kept as stored, not in
// these files): the walk of those headers gives the resident bytes of our packs' dtypes (bf16 there, every
// drafter tensor bf16), on the GPU and off it, with the served options and with every option off but the drafter.
// Why they are equal: an fp16 tensor holds a bf16 one's bytes, and an f32 tensor the load reads as f32 (`f32Of`) is
// held once in place of the bf16 one's f32 copy. The walk saw the dtypes (the drafter's sinks' stored bytes doubled).
test "hy4f config: the resident bytes at the turboderp repack's stored dtypes (fp16 indexer projections and drafter matrices, f32 sinks and fusion gate) are those at our packs' dtypes" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const lru: u64 = 256 << 20;
    for ([_]Options{ Options.served, .{ .dfly = true } }) |o| {
        var p: abi.Parsed = .{};
        try testing.expect((try dflyParseWith(a, pack_config, dfly_header, o, &p)).isOk());
        defer freeParsed(&p);
        const c = of(&p);
        const d = c.dfly.?;
        var hdr: [2][]const u8 = undefined;
        var st: [2]Stored = undefined;
        for ([_][2][]const u8{ .{ "BF16", "BF16" }, .{ "F16", "F32" } }, 0..) |dts, i| {
            hdr[i] = try dflyHeaderAt(a, c, &d, dts[0], dts[1]);
            // the parse takes the generated header as the published one
            var q: abi.Parsed = .{};
            try testing.expect((try dflyParseWith(a, pack_config, hdr[i], o, &q)).isOk());
            freeParsed(&q);
            st[i] = try mustWalk(try publishedFilesAt(a, c, hdr[i], if (i == 0) "BF16" else "F16"), &p);
        }
        try testing.expect(st[1].dfly.widened.bytes > st[0].dfly.widened.bytes);
        try testing.expectEqual(st[0].dfly.all.elems, st[1].dfly.all.elems);
        for ([_]StreamKind{ .gpu, .cpu }) |kind| {
            const ours = residentFor(c, kind, &st[0], lru);
            const td = residentFor(c, kind, &st[1], lru);
            std.debug.print("hy4f config: td dtypes: {s} options, {s}: resident {d} B at our dtypes, {d} B at the repack's\n", .{ if (o.dfly_gemv) "served" else "drafter-only", @tagName(kind), ours, td });
            try testing.expectEqual(ours, td);
        }
    }
}

test "hy4f config: the parse refuses a drafter the config or the header does not match, by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg_cases = [_][2][]const u8{
        .{ "\"dfly_target_index_topk\": 2048", "\"dfly_target_index_topk\": 1024" },
        .{ "\"dfly_mtp_fusion\": \"slot0\"", "\"dfly_mtp_fusion\": \"all\"" },
        .{ "\"dfly_context_local_window\": null", "\"dfly_context_local_window\": 64" },
        .{ "\"dfly_enable_hidden_correction\": true", "\"dfly_enable_hidden_correction\": false" },
        .{ "\"dfly_mask_token_id\": 120009", "\"dfly_mask_token_id\": 120832" },
        // a sliding target layer, a repeated KV layer, too few layers
        .{ "\"dfly_target_kv_layers\": [\n        25,", "\"dfly_target_kv_layers\": [\n        26," },
        .{ "\"dfly_target_kv_layers\": [\n        25,\n        29,", "\"dfly_target_kv_layers\": [\n        25,\n        25," },
        .{ "\"dfly_num_hidden_layers\": 5", "\"dfly_num_hidden_layers\": 4" },
    };
    for (cfg_cases) |cs| {
        var p: abi.Parsed = .{};
        try testing.expectEqual(abi.Verdict.Code.unsupported, (try dflyParse(a, try swapped(a, pack_config, cs[0], cs[1]), dfly_header, true, &p)).code);
        try testing.expect(p.private == null);
    }
    const q_b = "\"model.dfly_layers.0.self_attn.q_b_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[8192,1024]";
    const hdr_cases = [_][2][]const u8{
        .{ q_b, "\"model.dfly_layers.0.self_attn.q_b_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[8192,1023]" },
        .{ q_b, "\"model.dfly_layers.0.self_attn.q_b_proj.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[8192,1024]" },
        .{ q_b, "\"model.dfly_layers.0.self_attn.q_b_proj.weight_x\":{\"dtype\":\"BF16\",\"shape\":[8192,1024]" },
        .{ "\"model.dfly_layers.4.mlp.down_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[3072,9216]", "\"model.dfly_layers.4.mlp.down_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[3072,9215]" },
    };
    for (hdr_cases) |cs| {
        var p: abi.Parsed = .{};
        try testing.expectEqual(abi.Verdict.Code.unsupported, (try dflyParse(a, pack_config, try swapped(a, dfly_header, cs[0], cs[1]), true, &p)).code);
    }
    // a pack without the file
    var p: abi.Parsed = .{};
    try testing.expectEqual(abi.Verdict.Code.unsupported, (try dflyParse(a, pack_config, null, true, &p)).code);
}

test "hy4f config: HY4F_PF_RESIDENT_WHAT: unset or empty is the machine rule (on at 96 GiB of RAM or more, off below), 1 on, 0 off, anything else refuses" {
    const gib: u64 = 1 << 30;
    for ([_]u64{ 0, 16 * gib, 64 * gib, 96 * gib - 1 }) |ram| {
        try testing.expect(!try residentWhatOf(null, ram));
        try testing.expect(!try residentWhatOf("", ram));
        try testing.expect(try residentWhatOf("1", ram));
    }
    for ([_]u64{ 96 * gib, 128 * gib, 512 * gib }) |ram| {
        try testing.expect(try residentWhatOf(null, ram));
        try testing.expect(try residentWhatOf("", ram));
        try testing.expect(!try residentWhatOf("0", ram));
    }
    for ([_][]const u8{ "2", "on", "1 " }) |bad| try testing.expectError(error.BadResidentWhat, residentWhatOf(bad, 128 * gib));
}

test "hy4f config: DFly2.1 accepts the published eight-position sidecar and validates its confidence width" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const changed = try swapped(a, pack_config, "\"slot0\"", "\"fuse012\"");
    const affine = try swapped(a, changed, "\"quant_method\": \"exl3\"", "\"quant_method\": \"affine\"");
    const int8 = try swapped(a, affine, "\"engram_fp8_embedding\": true", "\"engram_fp8_embedding\": false");
    const plain = try swapped(a, int8, "\"dfly_enable_hidden_correction\": true", "\"dfly_enable_hidden_correction\": false");
    const open = std.mem.indexOfScalar(u8, plain, '{').?;
    const prepared = try std.mem.concat(a, u8, &.{
        \\{"quantization":{"mode":"affine","group_size":64,"bits":4},"hy4f_engram_codec":"hy4f_rowwise_i8",
        \\ "dfly_block_size":8,"dfly_sample_from_anchor":true,"dfly_enable_logit_correction":true,
        \\ "dfly_logit_correction_rank":128,"dfly_logit_correction_intermediate_size":3072,"dfly_logit_correction_num_slots":7,
        \\ "dfly_enable_confidence_head":true,"dfly_confidence_head_with_lc":true,"dfly_has_own_lm_head":false,
        ,
        plain[open + 1 ..],
    });
    // Tencent/Hy4.1-flash e08355106a4203e212bc512c809912a28d2509ff, model-00132-of-00132.safetensors.
    const header = @embedFile("src/testdata/dfly_header_hy41.json");
    var p: abi.Parsed = .{};
    try testing.expect((try dflyParse(a, prepared, header, true, &p)).isOk());
    defer freeParsed(&p);
    try testing.expect(of(&p).requires_affine_experts);
    try testing.expectEqual(@as(u32, 5), p.spec.native_stages);
    try testing.expectEqual(@as(u32, 8), p.spec.native_block);
    var copy = of(&p).*;
    copy.draft_bits = 0;
    copy.draft_head_bits = 0;
    const stored: Stored = .{};
    const base = residentFor(&copy, .gpu, &stored, 0);
    copy.draft_bits = 8;
    const body = residentFor(&copy, .gpu, &stored, 0);
    try testing.expect(body >= base + copy.dfly.?.file_bytes);
    copy.draft_head_bits = 4;
    try testing.expect(residentFor(&copy, .gpu, &stored, 0) >= body + @as(u64, copy.vocab_size) * copy.hidden_size * 2);

    try testing.expect(!of(&p).dfly.?.adaptive);
    const tuned = try swapped(a, prepared, "{", "{\"hy4f_draft_profile\":\"adaptive-int8\",");
    var active: abi.Parsed = .{};
    try testing.expect((try dflyParse(a, tuned, header, true, &active)).isOk());
    defer freeParsed(&active);
    try testing.expect(of(&active).dfly.?.adaptive);
    try testing.expectEqual(@as(u32, 8), of(&active).draft_bits);
    try testing.expectEqual(@as(u32, 8), of(&active).draft_head_bits);

    var refused: abi.Parsed = .{};
    try testing.expectEqual(.unsupported, (try dflyParse(a, prepared, null, true, &refused)).code);
    for ([_][2][]const u8{
        .{ "\"group_size\":64", "\"group_size\":128" },
        .{ "\"bits\":4", "\"bits\":8" },
        .{ "\"mode\":\"affine\",", "" },
        .{ "hy4f_rowwise_i8", "unknown_codec" },
        .{ "\"hy4f_engram_codec\":\"hy4f_rowwise_i8\",", "" },
    }) |edit| {
        const bad = try swapped(a, prepared, edit[0], edit[1]);
        try testing.expectEqual(.unsupported, (try dflyParse(a, bad, header, true, &refused)).code);
    }
    const invalid = try swapped(a, header, "\"shape\":[1,3200]", "\"shape\":[1,3072]");
    try testing.expectEqual(.unsupported, (try dflyParse(a, prepared, invalid, true, &refused)).code);
}

test "hy4f config: explicitly disabled speculation permits only the prepared Hy4.1 affine text pack" {
    const a = testing.allocator;
    const changed = try std.mem.replaceOwned(u8, a, pack_config, "\"slot0\"", "\"fuse012\"");
    defer a.free(changed);
    const cfg = try std.mem.replaceOwned(u8, a, changed, "\"quant_method\": \"exl3\"", "\"quant_method\": \"affine\"");
    defer a.free(cfg);
    const int8 = try std.mem.replaceOwned(u8, a, cfg, "\"engram_fp8_embedding\": true", "\"engram_fp8_embedding\": false");
    defer a.free(int8);
    const open = std.mem.indexOfScalar(u8, int8, '{').?;
    const prepared = try std.mem.concat(a, u8, &.{
        "{\"quantization\":{\"mode\":\"affine\",\"group_size\":64,\"bits\":4},",
        "\"hy4f_engram_codec\":\"hy4f_rowwise_i8\",\"hy4f_target_only\":true,",
        int8[open + 1 ..],
    });
    defer a.free(prepared);
    const dir = (fixture.MemDir{ .files = &.{} }).packDir();
    var p: abi.Parsed = .{};
    try testing.expect(!parseWith(&dir, abi.Str.of(cfg), .{}, null, true, Options.served, &p).isOk());
    try testing.expect(parseWith(&dir, abi.Str.of(prepared), .{}, null, true, Options.served, &p).isOk());
    defer freeParsed(&p);
    try testing.expect(of(&p).requires_affine_experts);
    try testing.expect(of(&p).dfly == null);
    const runtime = configFor(of(&p).*, .gpu);
    try testing.expect(runtime.engram_gemv and runtime.engram_pf);
    try testing.expectEqual(@as(u32, 0), p.spec.native_stages);
}

test "hy4f config: affine one-row decode bills both pipelined layers only on the async path" {
    var p: abi.Parsed = .{};
    try std.testing.expect(parseJsonWith(pack_config, .{ .sw = .{ .cadence = 1 } }, &p).isOk());
    defer freeParsed(&p);
    var c = of(&p).*;
    try std.testing.expectEqual(@as(u64, 1), layersInFlight(&c, 1));
    c.requires_affine_experts = true;
    try std.testing.expectEqual(@as(u64, prompt_inflight + 1), layersInFlight(&c, 1));
    c.sw.cadence = 0;
    try std.testing.expectEqual(@as(u64, 1), layersInFlight(&c, 1));
}

test "hy4f config: packed kv_b budgets both dequantization and the split BF16 views" {
    const c = @import("src/reference.zig").proofConfig();
    const words: Tensor = .{ .bytes = 4096, .elems = 1024, .dtype = "U32", .held = 4096 };
    var s: Stored = .{};
    const base = residentFor(&c, .gpu, &s, 0);
    classify(&s, &c, "model.layers.1.self_attn.kv_b_proj.weight", words);
    // At four bits per weight each packed word expands to eight BF16 elements.
    try testing.expect(residentFor(&c, .gpu, &s, 0) >= base + words.held + 2 * alloc(words.elems * 8 * 2));
}

test "hy4f config: refuse overflowing index and attention geometry before deriving products" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    for ([_][2][]const u8{
        .{ "\"compressed_indexer_group_topk\": 512", "\"compressed_indexer_group_topk\": 4294967295" },
        .{ "\"qk_nope_head_dim\": 192", "\"qk_nope_head_dim\": 4294967295" },
    }) |pair| {
        var parsed: abi.Parsed = .{};
        const bad = try swapped(arena.allocator(), pack_config, pair[0], pair[1]);
        try testing.expectEqual(.unsupported, parseJson(bad, &parsed).code);
    }
}

test "hy4f config: only supported draft-only affine precisions" {
    for ([_][]const u8{ "", "-1", "3", "16", "8x", "04", " 8" }) |bad| try testing.expectError(error.InvalidDraftBits, draftBits(bad));
    try testing.expectEqual(@as(u32, 0), try draftBits("0"));
    try testing.expectEqual(@as(u32, 4), try draftBits("4"));
    try testing.expectEqual(@as(u32, 8), try draftBits("8"));
}

/// Request-local first-proposal acceptance, independent of how many later slots were attempted.
/// The confidence product is a heuristic for the whole prefix surviving. It never accepts tokens.
pub const Adaptive = struct {
    first: f32 = 0.75,
    widths: [max_dfly_block]u64 = @splat(0),
    streak: u32 = 0,

    // Pay for longer draft blocks only after several useful prefix checks.
    pub fn proposalCap(self: Adaptive, limit: u32) u32 {
        const depth: u32 = if (self.streak >= 2 and self.first >= 0.80) dfly21_drafts else if (self.first < 0.48) 2 else 3;
        return @min(limit, depth);
    }

    // Confidence controls work only. The target must still verify every retained proposal.
    pub fn choose(self: Adaptive, confidence: []const f32) u32 {
        if (confidence.len == 0) return 0;
        const penalty = (0.75 - self.first) * 0.28;
        if (confidence[0] < 0.53 + penalty) return 0;
        var prefix = confidence[0];
        var count: u32 = 1;
        const cutoffs = [_]f32{ 0.62, 0.69, 0.77, 0.81, 0.84, 0.88 };
        while (count < @min(confidence.len, dfly21_drafts)) : (count += 1) {
            prefix *= confidence[count];
            if (prefix < cutoffs[count - 1] + penalty) break;
        }
        return count;
    }

    pub fn observe(self: *Adaptive, verified: u32, accepted: u32) void {
        self.widths[verified] += 1;
        self.streak = if (accepted >= 2) self.streak +| 1 else 0;
        if (verified == 0) return;
        const hit: f32 = if (accepted > 0) 1 else 0;
        self.first += (hit - self.first) * 0.125;
    }
};

test "hy4f config: adaptive verification observes only confirmed prefixes and respects every cap" {
    var state: Adaptive = .{};
    try testing.expectEqual(@as(u32, 0), state.choose(&.{}));
    try testing.expectEqual(@as(u32, 1), state.choose(&.{0.99}));
    try testing.expectEqual(@as(u32, 2), state.choose(&.{ 0.99, 0.99 }));
    try testing.expectEqual(@as(u32, 1), state.choose(&.{ 0.95, 0.1, 1 }));
    try testing.expectEqual(@as(u32, 2), state.choose(&.{ 0.95, 0.9, 0.5 }));
    try testing.expectEqual(@as(u32, 4), state.choose(&.{ 0.99, 0.99, 0.99, 1 }));
    var high = state;
    for (0..24) |_| {
        high.observe(3, 3);
        state.observe(1, 0);
    }
    const borderline = [_]f32{ 0.95, 0.8, 0.88 };
    try testing.expect(high.choose(&borderline) > state.choose(&borderline));
    const before = state.first;
    state.observe(0, 0);
    try testing.expectEqual(before, state.first);
    try testing.expectEqual(@as(u32, 3), state.choose(&.{ 1, 1, 1 }));
    // Low confidence can skip all drafts. The target still verifies the anchor.
    try testing.expectEqual(@as(u32, 0), high.choose(&.{ 0, 1, 1 }));
}

test "hy4f config: wide proposal cap, low-confidence skip and recovery" {
    var state: Adaptive = .{};
    try testing.expectEqual(@as(u32, 0), state.choose(&.{}));
    try testing.expectEqual(@as(u32, 0), state.choose(&.{ 0.17, 1, 1 }));
    try testing.expectEqual(@as(u32, 1), state.choose(&.{ 0.9, 0.1, 1 }));
    try testing.expectEqual(@as(u32, 3), state.proposalCap(7));
    state.observe(3, 3);
    state.observe(3, 2);
    try testing.expectEqual(@as(u32, 7), state.proposalCap(7));
    const hi: [dfly21_drafts]f32 = @splat(1);
    for (0..dfly21_drafts + 1) |n| {
        try testing.expectEqual(n, state.proposalCap(@intCast(n)));
        try testing.expectEqual(n, state.choose(hi[0..n]));
    }
    state.observe(7, 0);
    try testing.expectEqual(@as(u64, 1), state.widths[7]);
    try testing.expectEqual(@as(u32, 3), state.proposalCap(7));
    for (0..12) |_| state.observe(1, 0);
    try testing.expectEqual(@as(u32, 2), state.proposalCap(7));
    try testing.expectEqual(@as(u32, 0), state.proposalCap(0));
}

test "hy4f config: Hy4.1 dense cache follows the activation width while pooled keys remain f32" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJsonWith(pack_config, .{ .idx_cache = true }, &p).isOk());
    defer freeParsed(&p);
    var c = configFor(of(&p).*, .gpu);
    const old = billFor(&c, null);
    try testing.expectEqual(@as(u64, 35328), old.kv_per_token + old.state_per_token);
    c.requires_affine_experts = true;
    for ([_]abi.DType{ .bf16, .f16, .f32 }) |dt| {
        c.act_dtype = dt;
        const n: u64 = if (dt == .f32) 4 else 2;
        const b = billFor(&c, null);
        try testing.expectEqual(12 * 704 * n + 1536, b.kv_per_token + b.state_per_token);
        try testing.expectEqual(30 * 576 * n * 2560, b.fixed_slot_bytes);
        try testing.expectEqual(@as(u64, 1536), b.state_per_token);
        if (dt == .bf16) {
            for ([_]u8{ 4, 8, 16 }, [_]u64{ 6288, 10512, 18432 }) |bits, expected| {
                // MLX-Serve scales the dense term once. Pooled FP32 keys never shrink.
                const kv = if (bits == 16) b.kv_per_token else b.kv_per_token * (2 * @as(u64, bits) + 1) / 32;
                try testing.expectEqual(expected, kv + b.state_per_token);
                try testing.expectEqual(kv, kvPerToken(&c, kvStore(&c, bits)));
            }
        }
    }
}

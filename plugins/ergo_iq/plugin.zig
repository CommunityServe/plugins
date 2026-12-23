//! Amazon Ergo 1.1T MoE: a custom forward over `run_mod.tableForward`.
//!
//! No shipped base carries Ergo (see AGENTS.md): the Decoder/Hybrid seam is stateless
//! and Ergo's residual gate needs a per-layer weight, and `blocks.moe.Moe` hardcodes
//! SwiGLU where Ergo's experts are `relu2` with a per-expert output RMS norm. So the
//! forward is its own, composing the SDK's tested primitives.
//!
//! Two things no other decoder plugin does, both from AGENTS.md's traps:
//!   * the 16 full-attention layers are NoPE — no rope at all;
//!   * the 48 sliding layers' rope rotates ADJACENT PAIRS (mlx `traditional=true`),
//!     which `DecoderAttention` hardcodes to false.
//!
//! STATUS: first cut, structurally verified against transformers 5.26's
//! `modeling_ergo.py` (the reference in venv): layer order, the residual-gate formula
//! (`sigmoid(w)*branch + sqrt(1+sigmoid(w))*exp(-0.5*softplus(w))*residual`, exact),
//! the router chain (hy3RoutingChain is an exact match, bf16 rounding included — the
//! reference ends with `.to(dtype).float()`), relu2 experts with a per-expert RMS norm
//! (weightless rms, then × weight[expert]) before the top-k weighting, the always-on
//! shared expert with its own norm, interleaved rope on the 48 sliding layers, NoPE on
//! the 16 full ones, and `global_attention_scale` being None in the real config (so
//! the reference's qk_scale path is dead code here — no q/k scaling).
//!
//! Precision, matched to the reference where it is cheap: the residual stream
//! is f32 end-to-end, the gates mix in f32 (their coefficients are precomputed
//! at load), and the router matmul is f32 (table cast once at load). Remaining
//! deviation: norm weights load bf16 (`need` casts), where the reference keeps
//! them f32 — the parity fixture still matches exactly, so this is a rounding
//! footnote, not a structural one.
//!
//! Conformance green (test-llm, 0 failed): prefill, decode and verify serve finite
//! `[rows, vocab]` logits on the dense fixture, and the quantized fixture
//! tracks the dense reference through the quantized load path. Batched
//! decode is declared (`batches_decode`): concurrent slots share one merged
//! forward (`batched_rows` mode; projections run once over all rows,
//! attention segmented per slot). Batched prefill (`forward_group`) is not
//! declared, so concurrent prompts still prefill slot by slot.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const sdk = kit.sdk;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const run_mod = kit.bases.run;
const kv = @import("kv.zig");
const sliding = @import("band.zig");
const linear = struct {
    pub const Linear = kit.bases.kda_hybrid.trunk.Linear;
};
const routing = kit.blocks.moe.routing;
const gatherExpertMm = kit.blocks.moe.experts.gatherExpertMm;
const gather_qmv = kit.blocks.moe.gather_qmv;
const reluSquaredOp = kit.blocks.mlp.activations.reluSquaredOp;
const slot_reads = @import("slot_reads.zig");
const batched_attn = kit.blocks.attention.batched;
const DenseKVView = kit.blocks.attention.kv_view.DenseKVView;
const quant_abi = kit.abi.quant;

/// The run context and shared state types, reached by introspection of
/// `Run.ctx` (the kit does not export bases/block.zig directly).
const RunCtx = @typeInfo(@TypeOf(run_mod.Run.ctx)).@"fn".return_type.?;
const RunShared = @typeInfo(@FieldType(RunCtx, "shared")).pointer.child;
const block = struct {
    pub const Ctx = RunCtx;
    pub const Shared = RunShared;
};

/// The pack's tensors as the engine loaded them (`LoadCtx.weights`): a borrowed
/// source whose `get` returns null for an absent name. Same shape the in-tree
/// plugin's store had, over the ABI source.
const Store = struct {
    src: *const quant_abi.Source,
    fn get(self: *const Store, name: []const u8) ?Array {
        const a = self.src.tensor(name);
        return if (a.ctx == null) null else .{ .ctx = a.ctx };
    }
};

/// The quant geometry this plugin solves from packed shapes (affine packs only):
/// bits from the packed width, group size from the scales width. Deliberately
/// narrower than the SDK's solver, which also reads config-declared modes.
const quant = struct {
    pub const QuantMode = @FieldType(linear.Linear, "mode");
    pub const QuantParams = struct { bits: u32, group_size: u32, mode: QuantMode };
    pub fn solve(w: Array, sc: Array, in_dim: u32) ?QuantParams {
        const ws = ops.shape(w);
        const ss = ops.shape(sc);
        if (ws.len == 0 or ss.len == 0) return null;
        const cols: u32 = @intCast(ws[ws.len - 1]);
        const scols: u32 = @intCast(ss[ss.len - 1]);
        if (scols == 0 or in_dim % scols != 0) return null;
        const gs = in_dim / scols;
        const num = cols * 32;
        if (in_dim == 0 or num % in_dim != 0) return null;
        const bits = num / in_dim;
        if (bits != 2 and bits != 3 and bits != 4 and bits != 8) return null;
        return .{ .bits = bits, .group_size = gs, .mode = .affine };
    }
};
pub const config = @import("config.zig");

pub const plugin = config.plugin;

const Array = ops.Array;
const Graph = ops.Graph;
const Ctx = block.Ctx;
const Verdict = abi.Verdict;
const gpa = std.heap.c_allocator;

/// The base `run_mod.tableForward` is generic over: a `forward` and a `batches_decode`.
/// Ergo declares the batched tick: projections and the MoE gather already run
/// batched over `[slots, rows]`, and attention takes its batched arm
/// (per-slot rope offsets and KV appends) whenever `slots > 1`.
pub const Ergo = struct {
    pub const batches_decode = true;
    /// Prefill's last-row head reads only the last rows (the run's tail path
    /// keeps the all-rows bits at >=32 rows): the 262144-wide head over a
    /// 4096-row chunk is ~4% of prefill FLOPs for logits nobody reads.
    pub const prompt_last_row = true;
    pub const Weights = ErgoWeights;

    pub fn forward(w: *const ErgoWeights, shared: *const block.Shared, g: *Graph, ids: Array, run: run_mod.Run) !run_mod.Out {
        return ergoForward(w, shared, g, ids, run);
    }
};

pub const table = abi.ModelTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &bill,
    .load = &load,
    .unload = &unload,
    .forward = &forward,
    .cache = &.{ .layout = &layout },
    .weights = &.{},
    .spec = &.{ .trunk_weight = &specTrunkWeight },
};

/// A trunk weight as a drafter reads it: borrowed arrays, the weight's own
/// geometry and layout tag (dense=0, affine=1, nvfp4=2, mxfp4=3, mxfp8=4).
fn trunkWeight(l: *const linear.Linear, out: *quant_abi.Weight) void {
    const tag: u8 = if (l.s.ctx == null) 0 else blk: {
        const t = @tagName(l.mode);
        break :blk if (std.mem.eql(u8, t, "nvfp4")) @as(u8, 2) else if (std.mem.eql(u8, t, "mxfp4")) @as(u8, 3) else if (std.mem.eql(u8, t, "mxfp8")) @as(u8, 4) else @as(u8, 1);
    };
    out.* = .{ .w = .{ .ctx = l.w.ctx }, .scales = .{ .ctx = l.s.ctx }, .biases = .{ .ctx = l.b.ctx }, .bits = @intCast(l.bits), .group_size = l.group_size, .layout = tag };
}

/// The trunk tensors a bound drafter reads: the (dequantized dense) embedding
/// table and the quantized head, each in its loaded geometry.
fn specTrunkWeight(mp: *anyopaque, which: abi.TrunkWeight, out: *quant_abi.Weight) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    trunkWeight(switch (which) {
        .embed => &m.base.weights.embed,
        .head => &m.base.weights.head,
    }, out);
    return .ok;
}

// ── weights ──

/// One layer. Norms and gates are `[hidden]` f32 arrays; projections are dense
/// `Linear`s for the first cut. `is_dense` selects the layer-0 dense FFN over MoE.
pub const Layer = struct {
    input_norm: Array = .{},
    wqkv: linear.Linear = .{},
    wo: linear.Linear = .{},
    q_norm: Array = .{},
    k_norm: Array = .{},
    post_attn_norm: Array = .{},
    attn_gate: Array = .{},
    /// `sigmoid(w)` and `sqrt(1+sigmoid(w))*exp(-0.5*softplus(w))` for the
    /// attention gate, precomputed in f32 at load: they are constants, and
    /// recomputing ~10 elementwise ops per gate per token (128 gates) is
    /// pure launch overhead at decode width.
    attn_gate_bg: Array = .{},
    attn_gate_rg: Array = .{},
    pre_ffn_norm: Array = .{},
    post_ffn_norm: Array = .{},
    ffn_gate: Array = .{},
    ffn_gate_bg: Array = .{},
    ffn_gate_rg: Array = .{},
    is_dense: bool = false,
    /// true = full attention (NoPE, full KV); false = sliding (rope, windowed KV).
    is_global: bool = false,
    // dense FFN (layer 0)
    dense_up: linear.Linear = .{},
    dense_down: linear.Linear = .{},
    // MoE
    router: linear.Linear = .{},
    router_bias: Array = .{},
    up_bank: Bank = .{},
    down_bank: Bank = .{},
    expert_norm: Array = .{},
    shared_up: linear.Linear = .{},
    shared_down: linear.Linear = .{},
    shared_norm: Array = .{},
};

/// A routed expert bank. Dense (the fixture): `[E, in, out]` (gather_mm's
/// pre-transposed layout). Quantized (the real pack): `[E, out, in_packed]` +
/// bf16 scales/biases, solved from the packed geometry at load.
pub const Bank = struct {
    w: Array = .{},
    s: Array = .{},
    b: Array = .{},
    bits: u32 = 0,
    group_size: u32 = 0,
    mode: quant.QuantMode = .affine,
};

/// The geometry the forward reads per layer, copied out of the config at load so the
/// forward never re-derives it.
pub const Geo = struct {
    heads: c_int = 0,
    kv_heads: c_int = 0,
    head_dim: c_int = 0,
    scale: f32 = 0,
    rope_base: f32 = 0,
    window: u32 = 0,
    num_experts: c_int = 0,
    top_k: c_int = 0,
    routed_scaling: f32 = 0,
    eps: f32 = 0,
};

pub const ErgoWeights = struct {
    embed: linear.Linear = .{},
    layers: []Layer = &.{},
    final_norm: Array = .{},
    head: linear.Linear = .{},
    geo: Geo = .{},

    fn deinit(self: *ErgoWeights) void {
        gpa.free(self.layers);
    }
};

// ── bill / layout ──

/// 16 global layers keep full KV; the 48 sliding layers keep a 512-row ring, a fixed
/// per-slot cost rather than a per-token one.
fn bill(p: *const abi.Parsed, shape: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    _ = shape;
    const c = config.of(p);
    var n_global: u64 = 0;
    for (c.layer_is_global) |gl| {
        if (gl) n_global += 1;
    }
    const kv_elem: u64 = 2 * c.num_key_value_heads * c.head_dim; // k and v
    out.* = .{
        .kv_per_token = n_global * kv_elem * 2, // bf16
        .fixed_slot_bytes = (c.num_hidden_layers - n_global) * c.local_attention_window * kv_elem * 2,
    };
}

fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    const c = config.of(p);
    const first: u32 = if (span) |s| s.first else 0;
    const n = @min(if (span) |s| s.count else c.num_hidden_layers, cap);
    for (out[0..n], first..) |*l, li| {
        l.* = if (c.layer_is_global[li])
            .{ .kind = .full, .kv_heads = c.num_key_value_heads, .k_dim = c.head_dim, .v_dim = c.head_dim }
        else
            .{ .kind = .sliding, .window = c.local_attention_window, .kv_heads = c.num_key_value_heads, .k_dim = c.head_dim, .v_dim = c.head_dim };
    }
    return n;
}

// ── load ──

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    return loadModel(ctx) catch |e| {
        out.* = .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
        return null;
    };
}

fn unload(mp: *anyopaque) callconv(.c) void {
    const m: *Model = @ptrCast(@alignCast(mp));
    m.base.weights.deinit();
    gpa.destroy(m);
}

pub const Model = struct {
    base: run_mod.Model(Ergo),
    cfg: config.Config,

    fn release(m: *Model) void {
        m.base.weights.deinit();
    }
};

fn loadModel(ctx: *const abi.LoadCtx) !*Model {
    const c = config.of(ctx.parsed);
    const m = try gpa.create(Model);
    errdefer gpa.destroy(m);
    m.* = .{
        .base = .{ .weights = undefined, .shared = block.Shared.init(c.rms_norm_eps, c.rms_norm_eps), .a = gpa, .s = .{ .ctx = ctx.stream.ctx } },
        .cfg = c.*,
    };
    errdefer m.release();

    const src = ctx.weights orelse return error.NoWeightSource;
    const store: Store = .{ .src = src };
    m.base.weights = try readPack(&m.base.weights, store, c, .{ .ctx = ctx.stream.ctx });
    return m;
}

/// Read a DENSE pack by bare name. The real (affine-quantized, streamed) pack needs
/// the quant format and the expert streamer; this is the fixture path. Weights are
/// cast to the bf16 activation dtype here — the fixture writer emits f32.
fn readPack(dst: *ErgoWeights, store: Store, c: *const config.Config, s: ops.Stream) !ErgoWeights {
    var w = ErgoWeights{};
    errdefer w.deinit();
    const H = c.hidden_size;
    // in_dim per tensor class, for the packed-geometry solve: hidden contracts the
    // attention/shared-up/router/lm_head/embed/up-bank; moe_inter the down bank;
    // shared_inter the shared down.
    const SI = c.shared_intermediate_size;
    const MI = c.moe_intermediate_size;
    const layers = try gpa.alloc(Layer, c.num_hidden_layers);
    @memset(layers, .{});

    // embed + head + final norm. The embedding is gather-read, so a quantized pack's
    // 3-bit table dequantizes to dense bf16 here (embedRows' plain take is unchanged);
    // the head is a quantized Linear (qmm handles its [vocab, hidden] orientation).
    w.embed = .{ .w = try readEmbedDense(s, &store, "tok_embeddings", H) };
    w.head = try readProj(s, &store, "output", H);
    w.final_norm = try needAs(s, &store, "norm.weight", .float32);

    var nb: [160]u8 = undefined;
    for (layers, 0..) |*L, i| {
        L.is_dense = c.layer_is_dense[i];
        L.is_global = c.layer_is_global[i];
        // Norm weights load f32, as the reference keeps them; the hidden-size
        // norms read the f32 residual stream, and q/k norms cast back below.
        L.input_norm = try needAs(s, &store, try nm(&nb, "layers.{d}.attention_norm.weight", .{i}), .float32);
        L.wqkv = try readProj(s, &store, try nm(&nb, "layers.{d}.attention.wqkv", .{i}), H);
        L.wo = try readProj(s, &store, try nm(&nb, "layers.{d}.attention.wo", .{i}), H);
        L.q_norm = try needAs(s, &store, try nm(&nb, "layers.{d}.attention.q_norm.weight", .{i}), .float32);
        L.k_norm = try needAs(s, &store, try nm(&nb, "layers.{d}.attention.k_norm.weight", .{i}), .float32);
        L.post_attn_norm = try needAs(s, &store, try nm(&nb, "layers.{d}.post_attention_norm.weight", .{i}), .float32);
        L.attn_gate = try need(s, &store, try nm(&nb, "layers.{d}.post_attention_residual.scale", .{i}));
        const ag = try gateCoeffs(s, L.attn_gate);
        L.attn_gate_bg = ag.bg;
        L.attn_gate_rg = ag.rg;
        L.pre_ffn_norm = try needAs(s, &store, try nm(&nb, "layers.{d}.ffn_norm.weight", .{i}), .float32);
        L.post_ffn_norm = try needAs(s, &store, try nm(&nb, "layers.{d}.post_ffn_norm.weight", .{i}), .float32);
        L.ffn_gate = try need(s, &store, try nm(&nb, "layers.{d}.post_ffn_residual.scale", .{i}));
        const fg = try gateCoeffs(s, L.ffn_gate);
        L.ffn_gate_bg = fg.bg;
        L.ffn_gate_rg = fg.rg;
        if (L.is_dense) {
            // The dense block's MLP is affine-quantized in the real pack like every
            // other projection: up contracts hidden, down the dense intermediate.
            L.dense_up = try readProj(s, &store, try nm(&nb, "layers.{d}.feed_forward.up", .{i}), H);
            L.dense_down = try readProj(s, &store, try nm(&nb, "layers.{d}.feed_forward.down", .{i}), c.first_dense_intermediate_size);
        } else {
            // f32 at load (the reference's router matmul is f32): casting the
            // [hidden, experts] table per token would touch ~12 MB/layer/token.
            L.router = .{ .w = try needAs(s, &store, try nm(&nb, "layers.{d}.feed_forward.gate_kernel", .{i}), .float32) };
            L.router_bias = try need(s, &store, try nm(&nb, "layers.{d}.feed_forward.router_bias", .{i}));
            L.up_bank = try readBank(s, &store, try nm(&nb, "layers.{d}.feed_forward.up_proj", .{i}), H);
            L.down_bank = try readBank(s, &store, try nm(&nb, "layers.{d}.feed_forward.down_proj", .{i}), MI);
            L.expert_norm = try need(s, &store, try nm(&nb, "layers.{d}.feed_forward.expert_output_norm.scale", .{i}));
            L.shared_up = try readProj(s, &store, try nm(&nb, "layers.{d}.feed_forward.shared_up_proj", .{i}), H);
            L.shared_down = try readProj(s, &store, try nm(&nb, "layers.{d}.feed_forward.shared_down_proj", .{i}), SI);
            L.shared_norm = try needAs(s, &store, try nm(&nb, "layers.{d}.feed_forward.shared_expert_output_norm.scale", .{i}), .float32);
        }
    }
    w.layers = layers;
    w.geo = .{
        .heads = @intCast(c.num_attention_heads),
        .kv_heads = @intCast(c.num_key_value_heads),
        .head_dim = @intCast(c.head_dim),
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim))),
        .rope_base = @floatCast(c.rope_theta),
        .window = c.local_attention_window,
        .num_experts = @intCast(c.num_experts),
        .top_k = @intCast(c.num_experts_per_tok),
        .routed_scaling = c.moe_routed_scaling_factor,
        .eps = c.rms_norm_eps,
    };
    _ = dst;
    return w;
}

fn nm(buf: []u8, comptime fmt: []const u8, args: anytype) ![]const u8 {
    return std.fmt.bufPrint(buf, fmt, args);
}

/// A tensor by bare name, cast to the bf16 activation dtype. The fixture writer emits
/// f32; the real pack's projections arrive bf16/quantized through the quant format.
/// First cut casts everything, norms included — Ergo applies its norms in f32, and
/// keeping them f32 through a `needF32` arm is a known follow-up, not a silent gap.
fn need(s: ops.Stream, store: *const Store, name: []const u8) !Array {
    return needAs(s, store, name, .bfloat16);
}

/// The dense expert gather (`mlx_gather_mm`) is float32-only in this mlxc build —
/// "[GatherMM::eval] Currently only supports float32" — so the banks load f32 and
/// `expertMmLocal` casts the activation across the gather. The quantized path (the
/// real pack) runs bf16 activations through `gather_qmm` and needs no cast.
fn needAs(s: ops.Stream, store: *const Store, name: []const u8, dt: mlx.mlx_dtype) !Array {
    const a = store.get(name) orelse return error.MissingWeight;
    var h = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(h);
    try mlx.check(mlx.mlx_astype(&h, a, dt, s));
    try mlx.check(mlx.mlx_array_eval(h));
    return .{ .ctx = h.ctx };
}

const GateCoeffs = struct { bg: Array, rg: Array };

/// `(sigmoid(w), sqrt(1+sigmoid(w))*exp(-0.5*softplus(w)))` in f32, computed once
/// at load with the forward's own formulas. Owns its two outputs.
fn gateCoeffs(s: ops.Stream, w: Array) !GateCoeffs {
    var wf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wf);
    try mlx.check(mlx.mlx_astype(&wf, w, .float32, s));
    var bg = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(bg);
    try mlx.check(mlx.mlx_sigmoid(&bg, wf, s));
    var e = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(e);
    try mlx.check(mlx.mlx_exp(&e, wf, s));
    const one = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(one);
    var sp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sp);
    try mlx.check(mlx.mlx_add(&sp, one, e, s));
    try mlx.check(mlx.mlx_log(&sp, sp, s));
    var rg1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rg1);
    try mlx.check(mlx.mlx_add(&rg1, one, bg, s));
    try mlx.check(mlx.mlx_sqrt(&rg1, rg1, s));
    const neg_half = mlx.mlx_array_new_float(-0.5);
    defer _ = mlx.mlx_array_free(neg_half);
    var rg2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rg2);
    try mlx.check(mlx.mlx_multiply(&rg2, sp, neg_half, s));
    try mlx.check(mlx.mlx_exp(&rg2, rg2, s));
    var rg = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(rg);
    try mlx.check(mlx.mlx_multiply(&rg, rg1, rg2, s));
    try mlx.check(mlx.mlx_array_eval(bg));
    try mlx.check(mlx.mlx_array_eval(rg));
    return .{ .bg = .{ .ctx = bg.ctx }, .rg = .{ .ctx = rg.ctx } };
}

/// A quantized weight's three parts plus the bits/group solved from its packed
/// geometry. `base` is the tensor stem; the pack stores `base.weight` (U32 packed),
/// `base.scales` and `base.biases` (both bf16) when it is affine-quantized.
const QuantTriple = struct { w: Array, sc: Array, bi: Array, qp: quant.QuantParams };

/// Read `base`'s quantized triple and solve bits/group from the packed geometry at
/// `in_dim` (the contraction dim: hidden for most, moe_inter for the down bank,
/// shared_inter for the shared down). Null when `base.scales` is absent — a dense
/// tensor (the fixture, or a pass-through like gate_kernel). The weight is read as
/// U32 (never dtype-cast: it is packed nibbles), the sides as bf16.
fn readQuantTriple(s: ops.Stream, store: *const Store, base: []const u8, in_dim: u32) !?QuantTriple {
    var b: [3][224]u8 = .{ undefined, undefined, undefined };
    const wname = std.fmt.bufPrint(&b[0], "{s}.weight", .{base}) catch return error.NameTooLong;
    const scname = std.fmt.bufPrint(&b[1], "{s}.scales", .{base}) catch return error.NameTooLong;
    const biname = std.fmt.bufPrint(&b[2], "{s}.biases", .{base}) catch return error.NameTooLong;
    if (store.get(scname) == null) return null;
    const w = try needAs(s, store, wname, .uint32);
    const sc = try needAs(s, store, scname, .bfloat16);
    const bi = try needAs(s, store, biname, .bfloat16);
    const qp = quant.solve(w, sc, in_dim) orelse return error.BadQuantGeometry;
    return QuantTriple{ .w = w, .sc = sc, .bi = bi, .qp = qp };
}

/// A projection that is affine-quantized in the real pack (wqkv, wo, the shared
/// expert, the lm_head) or dense in the fixture. `base` is the stem; the dense
/// fallback reads `base.weight` cast to bf16.
fn readProj(s: ops.Stream, store: *const Store, base: []const u8, in_dim: u32) !linear.Linear {
    if (try readQuantTriple(s, store, base, in_dim)) |q| {
        return .{ .w = q.w, .s = q.sc, .b = q.bi, .bits = q.qp.bits, .group_size = q.qp.group_size, .mode = q.qp.mode };
    }
    var b: [224]u8 = undefined;
    const wname = std.fmt.bufPrint(&b, "{s}.weight", .{base}) catch return error.NameTooLong;
    return .{ .w = try needAs(s, store, wname, .bfloat16) };
}

/// A routed expert bank. Dense (the fixture) loads f32 — `mlx_gather_mm` is
/// float32-only in this mlxc build; quantized (the real pack) keeps the U32 bank +
/// bf16 sides and `gatherExpertMm` runs it through `gather_qmm` on bf16 activations.
fn readBank(s: ops.Stream, store: *const Store, base: []const u8, in_dim: u32) !Bank {
    if (try readQuantTriple(s, store, base, in_dim)) |q| {
        return .{ .w = q.w, .s = q.sc, .b = q.bi, .bits = q.qp.bits, .group_size = q.qp.group_size, .mode = q.qp.mode };
    }
    var b: [224]u8 = undefined;
    const wname = std.fmt.bufPrint(&b, "{s}.weight", .{base}) catch return error.NameTooLong;
    return .{ .w = try needAs(s, store, wname, .float32) };
}

/// The embedding is gather-read, and `embedRows` does a plain `take`, so a packed
/// embedding would gather nibbles, not vectors. Dequantize it to dense bf16 at load
/// (one-time; ~4.3 GB) so the gather is unchanged. Dense in the fixture, affine
/// 3-bit/g128 in the real pack.
fn readEmbedDense(s: ops.Stream, store: *const Store, base: []const u8, in_dim: u32) !Array {
    if (try readQuantTriple(s, store, base, in_dim)) |q| {
        defer _ = mlx.mlx_array_free(.{ .ctx = q.w.ctx });
        defer _ = mlx.mlx_array_free(.{ .ctx = q.sc.ctx });
        defer _ = mlx.mlx_array_free(.{ .ctx = q.bi.ctx });
        var dense = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(dense);
        try mlx.check(mlx.mlx_dequantize(&dense, q.w, q.sc, q.bi,
            mlx.mlx_optional_int.some(@intCast(q.qp.group_size)),
            mlx.mlx_optional_int.some(@intCast(q.qp.bits)),
            "affine", .{ .ctx = null }, .{ .value = .bfloat16, .has_value = true }, s));
        try mlx.check(mlx.mlx_array_eval(dense));
        return .{ .ctx = dense.ctx };
    }
    var b: [224]u8 = undefined;
    const wname = std.fmt.bufPrint(&b, "{s}.weight", .{base}) catch return error.NameTooLong;
    return needAs(s, store, wname, .bfloat16);
}

// ── forward ──

fn ergoForward(w: *const ErgoWeights, shared: *const block.Shared, g: *Graph, ids: Array, run: run_mod.Run) !run_mod.Out {
    var c = run.ctx(g, shared);
    // The reference keeps the residual stream in f32 end-to-end (embeddings f32,
    // the gates mix in f32) and only the BRANCHES run in the checkpoint dtype:
    // `h = norm(x).astype(branch_dtype)`, then the branch, then
    // `post_norm(branch.astype(f32))` into a f32 gate. Keeping h bf16 here
    // rounded every layer's residual to 8 mantissa bits, which compounds over 64.
    var h = try g.astype(try run.input(g, try embedRows(g, &w.embed, ids), ids), .float32);
    const eps = shared.eps;

    for (w.layers, 0..) |*L, i| {
        var lg = g.scope();
        defer lg.deinit();
        c.g = &lg;
        c.layer = @intCast(i);

        const residual = h;
        const normed = try lg.astype(try lg.rmsNorm(h, L.input_norm, eps), .bfloat16);
        const attn = try attention(L, &c, normed, w.geo);
        const attn_normed = try lg.rmsNorm(try lg.astype(attn, .float32), L.post_attn_norm, eps);
        h = try residualGate(&lg, L.attn_gate_bg, L.attn_gate_rg, attn_normed, residual);

        const residual2 = h;
        const normed2 = try lg.astype(try lg.rmsNorm(h, L.pre_ffn_norm, eps), .bfloat16);
        const ffn = if (L.is_dense) try denseFfn(L, &lg, normed2) else try moeFfn(L, &c, normed2, w.geo);
        const ffn_normed = try lg.rmsNorm(try lg.astype(ffn, .float32), L.post_ffn_norm, eps);
        h = try residualGate(&lg, L.ffn_gate_bg, L.ffn_gate_rg, ffn_normed, residual2);

        // Move h into the parent graph; the layer scope's deinit frees its own refs
        // (the decoder's pattern, decoder.zig:95 — no drop: `old` is the scope's, not
        // the parent's, and Graph.drop asserts the array is this graph's).
        c.g = g;
        h = try g.keep(h);
        try run.capture(g, @intCast(i), h);
    }

    const final = try g.astype(try g.rmsNorm(h, w.final_norm, eps), .bfloat16);
    return run.finish(g, &c, final, HeadBlock, &w.head);
}

const HeadBlock = struct {
    pub const Weights = linear.Linear;
    pub fn forward(hw: *const linear.Linear, c: *Ctx, x: Array) !Array {
        return hw.forward(c.g, x);
    }
};

fn embedRows(g: *Graph, tbl: *const linear.Linear, ids: Array) !Array {
    const sh = ops.shape(ids);
    const flat = try g.reshape(ids, &.{ sh[0] * sh[1] });
    const taken = try g.take(tbl.w, flat, 0);
    const hidden: c_int = @intCast(ops.shape(tbl.w)[1]);
    return g.keep(try g.reshape(try g.astype(taken, .bfloat16), &.{ sh[0], sh[1], hidden }));
}

/// `bg*branch + rg*residual` with the coefficients precomputed at load
/// (`bg = sigmoid(w)`, `rg = sqrt(1+bg)*exp(-0.5*softplus(w))`, both f32).
/// The reference's gates mix in f32 and the residual stream never leaves f32;
/// rounding here is what the bf16 residual stream used to do every layer.
fn residualGate(g: *Graph, bg: Array, rg: Array, branch: Array, residual: Array) !Array {
    const out = try g.add(try g.mul(bg, try g.astype(branch, .float32)), try g.mul(rg, try g.astype(residual, .float32)));
    return g.keep(out);
}

/// mlx `traditional` rope: rotates ADJACENT PAIRS (x[2i], x[2i+1]), Ergo's
/// `rotate_half`. `DecoderAttention` hardcodes the NeoX split-halves form and cannot
/// be told otherwise, so this calls the FFI directly (bailing_hybrid/mla.zig precedent).
fn ropeInterleaved(g: *Graph, x: Array, dims: c_int, base: f32, offset: c_int) !Array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_fast_rope(&out, x, dims, true, mlx.mlx_optional_float.some(base), 1.0, offset, Array{}, g.s));
    // adopt, not keep: `out` is a raw FFI handle nobody owns yet. keep would add a
    // second handle and orphan this one's reference (a leak per call).
    return g.adopt(.{ .ctx = out.ctx });
}

const perm0213 = [_]c_int{ 0, 2, 1, 3 };

fn attention(L: *const Layer, c: *Ctx, x: Array, geo: Geo) !Array {
    if (c.slots > 1) return attentionBatched(L, c, x, geo);
    const g = c.g;
    const s = c.rows;
    const offset: c_int = @intCast(c.offset());
    const total_heads = geo.heads + 2 * geo.kv_heads;

    const qkv = try L.wqkv.forward(g, x); // [1, S, total_heads*head_dim]
    const q_r = try g.reshape(qkv, &.{ 1, s, total_heads, geo.head_dim });
    const q0 = try g.sliceAxis(q_r, 2, 0, geo.heads);
    const k0 = try g.sliceAxis(q_r, 2, geo.heads, geo.heads + geo.kv_heads);
    const v0 = try g.sliceAxis(q_r, 2, geo.heads + geo.kv_heads, total_heads);

    // per-head q/k norm over head_dim, BEFORE rope (ErgoRMSNorm: f32 weight,
    // f32 compute, input dtype out — the cast back keeps sdpa in bf16)
    const qn = try g.astype(try g.rmsNorm(q0, L.q_norm, geo.eps), .bfloat16);
    const kn = try g.astype(try g.rmsNorm(k0, L.k_norm, geo.eps), .bfloat16);

    var q_t = try g.transpose(qn, &perm0213); // [1, heads, S, head_dim]
    var k_t = try g.transpose(kn, &perm0213);
    const v_t = try g.transpose(v0, &perm0213);

    // The 16 full layers are NoPE; only the 48 sliding layers rotate, interleaved.
    if (!L.is_global) {
        q_t = try ropeInterleaved(g, q_t, geo.head_dim, geo.rope_base, offset);
        k_t = try ropeInterleaved(g, k_t, geo.head_dim, geo.rope_base, offset);
    }

    var view: abi.KvView = if (L.is_global)
        try kv.append(c, k_t, v_t, 0)
    else
        try kv.append(c, k_t, v_t, geo.window);
    defer kv.release(c, &view);
    const dv = kv.dense(view);
    const kv_len: c_int = @intCast(ops.shape(dv.k)[2]);

    // Prefill is causal; a sliding layer whose view exceeds the window narrows it to
    // the band (bandOnce already includes causality). A decode step's view is already
    // <= the window, so no mask.
    var mask: ops.Mask = .none;
    if (c.wide()) {
        mask = .causal;
        if (!L.is_global and kv_len > geo.window)
            mask = .{ .array = try sliding.bandOnce(c, s, kv_len, @intCast(geo.window)) };
    }
    const out = try g.sdpa(q_t, dv.k, dv.v, geo.scale, mask);
    const flat = try g.mergeHeads(out); // [1, S, heads*head_dim]
    return L.wo.forward(g, flat);
}

/// Interleaved rope where every (slot, row) sits at its own position: angles
/// `pos[slot] + row` from one matmul, pairs rotated as `(even, odd)` lanes.
/// Row count comes from the tensor, not `c.rows`: batched callers may pack
/// several rows per slot under a `rows = 1` step.
fn ropeBatched(g: *Graph, x: Array, c: *Ctx, geo: Geo) !Array {
    const n = c.slots;
    const hd2: c_int = @divExact(geo.head_dim, 2);
    if (hd2 > 256) return error.HeadDimTooWide;
    const sh = ops.shape(x); // [n, heads, s, hd]
    const s = sh[2];
    // Angles in f64 on the host, rounded once to f32 (the upstream Ergo
    // plugin's approach): at 1M positions an f32 pos*freq product loses
    // ~0.06 rad, which a batched long-context read would feel.
    const total: usize = @intCast(@as(c_int, @intCast(c.positions.len)) * s);
    if (total > slot_reads.MAX_SLOTS * 64) return error.TooManyRows;
    const cs = try gpa.alloc(f32, total * @as(usize, @intCast(hd2)));
    defer gpa.free(cs);
    const sn = try gpa.alloc(f32, total * @as(usize, @intCast(hd2)));
    defer gpa.free(sn);
    var freq_buf: [256]f64 = undefined;
    for (0..@as(usize, @intCast(hd2))) |i| {
        freq_buf[i] = std.math.pow(f64, 1.0 / @as(f64, geo.rope_base), 2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(geo.head_dim)));
    }
    for (c.positions, 0..) |p, i| {
        for (0..@as(usize, @intCast(s))) |j| {
            const pos: f64 = @floatFromInt(p + @as(u32, @intCast(j)));
            const at = (i * @as(usize, @intCast(s)) + j) * @as(usize, @intCast(hd2));
            for (0..@as(usize, @intCast(hd2))) |k| {
                const a = pos * freq_buf[k];
                cs[at + k] = @floatCast(@cos(a));
                sn[at + k] = @floatCast(@sin(a));
            }
        }
    }
    const cos = try g.fromSlice(f32, cs, &.{ n, 1, s, hd2 });
    const sin = try g.fromSlice(f32, sn, &.{ n, 1, s, hd2 });
    const xr = try g.reshape(x, &.{ sh[0], sh[1], sh[2], hd2, 2 });
    const even = try g.reshape(try g.take(xr, try g.fromSlice(i32, &.{0}, &.{1}), -1), &.{ sh[0], sh[1], sh[2], hd2 });
    const odd = try g.reshape(try g.take(xr, try g.fromSlice(i32, &.{1}, &.{1}), -1), &.{ sh[0], sh[1], sh[2], hd2 });
    const re = try g.sub(try g.mul(even, cos), try g.mul(odd, sin));
    const ro = try g.add(try g.mul(even, sin), try g.mul(odd, cos));
    const joined = try g.concat(&.{ try g.expandDims(re, -1), try g.expandDims(ro, -1) }, -1);
    return g.reshape(joined, &.{ sh[0], sh[1], sh[2], geo.head_dim });
}

/// Batched-slots attention: projections at width `slots`, rope at each slot's
/// own position, keys appended per slot, then a per-slot or stacked read over
/// every slot's cache (the spark2_5 pattern).
fn attentionBatched(L: *const Layer, c: *Ctx, x: Array, geo: Geo) !Array {
    const g = c.g;
    const n = c.slots;
    const s = ops.shape(x)[1];
    if (n > slot_reads.MAX_SLOTS) return error.TooManySlots;
    const total_heads = geo.heads + 2 * geo.kv_heads;

    const qkv = try L.wqkv.forward(g, x);
    const q_r = try g.reshape(qkv, &.{ n, s, total_heads, geo.head_dim });
    const q0 = try g.sliceAxis(q_r, 2, 0, geo.heads);
    const k0 = try g.sliceAxis(q_r, 2, geo.heads, geo.heads + geo.kv_heads);
    const v0 = try g.sliceAxis(q_r, 2, geo.heads + geo.kv_heads, total_heads);

    const qn = try g.astype(try g.rmsNorm(q0, L.q_norm, geo.eps), .bfloat16);
    const kn = try g.astype(try g.rmsNorm(k0, L.k_norm, geo.eps), .bfloat16);

    var q_t = try g.transpose(qn, &perm0213);
    var k_t = try g.transpose(kn, &perm0213);
    const v_t = try g.transpose(v0, &perm0213);

    if (!L.is_global) {
        q_t = try ropeBatched(g, q_t, c, geo);
        k_t = try ropeBatched(g, k_t, c, geo);
    }

    try kv.appendRows(c, k_t, v_t, if (L.is_global) 0 else geo.window);

    var views: [slot_reads.MAX_SLOTS]abi.KvView = undefined;
    var dense: [slot_reads.MAX_SLOTS]DenseKVView = undefined;
    var packed_reads: [slot_reads.MAX_SLOTS]bool = undefined;
    var got: usize = 0;
    defer for (views[0..got]) |*v| kv.release(c, v);
    for (c.caches, 0..) |h, i| {
        views[i] = try kv.view(c, h, c.layer);
        got = i + 1;
        dense[i] = kv.dense(views[i]);
        packed_reads[i] = views[i].packed_reads;
    }
    const attn = if (batched_attn.batchedAttnPerSlot(dense[0..got]))
        try slot_reads.perSlot(g, q_t, dense[0..got], packed_reads[0..got], s, geo.scale)
    else
        try slot_reads.stacked(g, q_t, dense[0..got], s, geo.scale);
    const flat = try g.mergeHeads(attn);
    return L.wo.forward(g, flat);
}

fn denseFfn(L: *const Layer, g: *Graph, x: Array) !Array {
    const up = try L.dense_up.forward(g, x);
    var t = g.scope();
    defer t.deinit();
    const act = try g.keep(try t.adopt(try reluSquaredOp(up, t.s)));
    return L.dense_down.forward(g, act);
}

fn expertMmLocal(g: *Graph, x: Array, bank: *const Bank, rhs: Array, sorted: bool) !Array {
    // The dense gather is float32-only in this mlxc build; the quantized path
    // (sc.ctx != null, the real pack) runs bf16 activations through gather_qmm.
    // `sorted` only reaches the quantized arm (the dense kernel is forced
    // unsorted inside gatherExpertMm), where it selects the NAX sorted kernel.
    const dense = bank.s.ctx == null;
    const xf = if (dense) try g.astype(x, .float32) else x;
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try gatherExpertMm(&y, xf, bank.w, bank.s, bank.b, Array{}, rhs, bank.bits, bank.group_size, bank.mode, sorted, g.s);
    const gathered = try g.adopt(.{ .ctx = y.ctx });
    return if (dense) try g.astype(gathered, .bfloat16) else gathered;
}

fn squeezeAll(g: *Graph, x: Array) !Array {
    // `call` already owns its output (the SDK's own fallback does exactly this);
    // adopting it again would put the same handle in the list twice and deinit
    // would free it twice — `counted` is a no-op outside test builds.
    return g.call(mlx.mlx_squeeze, .{x});
}

/// Ergo's routed + shared expert. `relu2` (not SwiGLU — there is no gate_proj), a
/// per-expert output RMS norm applied per routed expert before the top-k weighting,
/// and the always-on shared expert added after. Mirrors the SDK MoE block's unfused
/// fallback gather, which is the arm a custom activation has to use.
fn moeFfn(L: *const Layer, c: *Ctx, x: Array, geo: Geo) !Array {
    const g = c.g;
    const xs = ops.shape(x);
    const B = xs[0];
    const S = xs[1];
    const D = xs[xs.len - 1];
    const N = B * S;
    const K = geo.top_k;
    const hidden: c_int = D;

    // router: sigmoid -> +bias -> topk -> gather unbiased -> renorm -> xscale
    // The reference computes the logits in f32 (`x.astype(f32) @ W.astype(f32).T`)
    // even though the branch runs in the checkpoint dtype.
    const x2 = try g.astype(try g.reshape(x, &.{ N, D }), .float32);
    const logits = try g.matmul(x2, L.router.w); // f32 table, cast once at load
    const r = try routing.hy3RoutingChain(logits, L.router_bias, K, true, geo.routed_scaling, g.s);
    const inds = try g.adopt(r.inds); // [N, K]
    const scores = try g.adopt(r.norm_scores); // [N, K]
    const inds3 = try g.reshape(inds, &.{ B, S, K });
    const scores3 = try g.reshape(scores, &.{ B, S, K });

    // Routed experts, three arms (the SDK Moe block's dispatch, adapted to
    // relu2 + the per-expert norm below): fused in-place gather_qmv at decode
    // and verify widths (relu2 inside the kernel), the sorted gather_qmm at
    // prefill widths (measured 2.9-4.6x the unsorted gather at S=512..2048:
    // the sorted flag selects the NAX kernel and streams each expert's rows
    // once), and the plain unsorted gather as the fallback the dense fixture
    // and any declined kernel take.
    const down = blk: {
        const t = B * S;
        if (L.up_bank.s.ctx != null and L.down_bank.s.ctx != null) {
            // The fused kernel wins at verify widths but measured SLOWER than
            // stock gather_qmm at t=1 on the real pack (16.0 vs 17.9 tok/s
            // decode, A/B on iQ458), so decode keeps the unsorted gather.
            if (t >= 2 and t <= 8) {
                if (try fusedRouted(g, x, L, inds, B, S, K, D, hidden)) |y| break :blk y;
            } else if (t > 8) {
                if (try sortedRouted(g, x, L, inds, B, S, K, D, hidden)) |y| break :blk y;
            }
        }
        const x5 = try g.reshape(x, &.{ B, S, 1, 1, D });
        const up = try squeezeAll(g, try expertMmLocal(g, x5, &L.up_bank, inds3, false)); // [B,S,K,inter]
        var ta = g.scope();
        defer ta.deinit();
        const act = try g.keep(try ta.adopt(try reluSquaredOp(up, ta.s)));
        const act5 = try g.expandDims(act, -2); // [B,S,K,1,inter]
        break :blk try squeezeAll(g, try expertMmLocal(g, act5, &L.down_bank, inds3, false)); // [B,S,K,hidden]
    };

    // per-expert output RMS norm (no weight in the norm itself), then x weight[expert]
    const ms = try g.mean(try g.square(down), -1, true); // [B,S,K,1]
    const denom = try g.rsqrt(try g.addScalar(ms, geo.eps));
    const normalized = try g.mul(down, denom);
    const ew = try g.take(L.expert_norm, try g.reshape(inds3, &.{ N * K }), 0); // [N*K, hidden]
    const weighted = try g.mul(normalized, try g.reshape(ew, &.{ B, S, K, hidden }));
    const routed = try g.sum(try g.mul(weighted, try g.expandDims(scores3, -1)), -2, false); // [B,S,hidden]

    // shared expert: always added, then its own norm
    const sup = try L.shared_up.forward(g, x);
    var ts = g.scope();
    defer ts.deinit();
    const sact = try g.keep(try ts.adopt(try reluSquaredOp(sup, ts.s)));
    const sdown = try L.shared_down.forward(g, sact);
    const snormed = try g.astype(try g.rmsNorm(sdown, L.shared_norm, geo.eps), .bfloat16);

    return g.keep(try g.add(routed, snormed));
}

fn intScalar(g: *Graph, v: c_int) !Array {
    return g.adopt(mlx.mlx_array_new_int(v));
}

/// Decode/verify widths (t <= 8 rows): `down(relu2(up(x)))` over every
/// (token, expert) pair through the in-place gather_qmv kernels — relu2 fused
/// into the up gather — or null when a bank is outside the kernel's geometry,
/// leaving the caller its unsorted fallback. Result `[B, S, K, hidden]`.
fn fusedRouted(g: *Graph, x: Array, L: *const Layer, inds: Array, B: c_int, S: c_int, K: c_int, D: c_int, hidden: c_int) !?Array {
    const t = B * S;
    const pairs = t * K;
    const inds_flat = try g.reshape(inds, &.{pairs});
    const inds_u32 = try g.astype(inds_flat, .uint32);
    const x_flat = try g.reshape(x, &.{ t, D });
    const x_in = if (t == 1)
        try g.reshape(x_flat, &.{D})
    else
        try g.reshape(try g.broadcast(try g.reshape(x_flat, &.{ t, 1, D }), &.{ t, K, D }), &.{ pairs, D });
    const act = (try gather_qmv.gatherQmvAct(g.s, x_in, L.up_bank.w, L.up_bank.s, L.up_bank.b, inds_u32, L.up_bank.bits, L.up_bank.group_size, L.up_bank.mode, t > 1, true)) orelse return null;
    const y = (try gather_qmv.gatherQmv(g.s, act, L.down_bank.w, L.down_bank.s, L.down_bank.b, inds_u32, L.down_bank.bits, L.down_bank.group_size, L.down_bank.mode, true)) orelse return null;
    return try g.reshape(try g.adopt(y), &.{ B, S, K, hidden });
}

/// Prefill widths: one stable argsort of the routed pairs so each expert's
/// rows are contiguous, both gathers with `sorted_indices` (the NAX kernel),
/// then unsorted back into router order. Result `[B, S, K, hidden]`.
fn sortedRouted(g: *Graph, x: Array, L: *const Layer, inds: Array, B: c_int, S: c_int, K: c_int, D: c_int, hidden: c_int) !?Array {
    var sc = g.scope();
    defer sc.deinit();
    const sg = &sc;
    const t = B * S;
    const pairs = t * K;
    const flat = try sg.reshape(inds, &.{pairs});
    const order = try sg.argsort(flat, 0);
    const inv = try sg.argsort(order, 0);
    const sorted_inds = try sg.take(flat, order, 0);
    const lhs = try sg.call(mlx.mlx_floor_divide, .{ order, try intScalar(sg, K) });
    const x_flat = try sg.reshape(x, &.{ t, D });
    const x_rep = try sg.reshape(try sg.take(x_flat, lhs, 0), &.{ pairs, 1, D });
    const up = try expertMmLocal(sg, x_rep, &L.up_bank, sorted_inds, true); // [pairs,1,inter]
    const act = try sg.keep(try sg.adopt(try reluSquaredOp(up, sg.s)));
    const y = try expertMmLocal(sg, act, &L.down_bank, sorted_inds, true); // [pairs,1,hidden]
    return try g.keep(try sg.reshape(try sg.take(y, inv, 0), &.{ B, S, K, hidden }));
}

// ── forward entry ──

fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    return run_mod.tableForward(Ergo, &m.base, f, out);
}

// ── conformance fixture ──

/// A tiny dense Ergo: 4 layers, `global_attention_every_n_layers: 2` and
/// `num_dense_blocks: 1`, so it exercises all four combinations — dense/sparse FFN
/// crossed with full/sliding attention — in one pack. Weights are seeded random f32
/// (the fixture writer's dtype); `readPack` casts them to bf16. DENSE only: the real
/// pack is affine-quantized with streamed experts, a separate load path.
pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    const fx = sdk.fixture;
    const V = 64; // vocab
    const H = 64; // hidden
    const HD = 16; // head_dim
    const HEADS = 4;
    const KV = 2;
    const E = 8; // experts
    const MI = 64; // moe_intermediate — a multiple of 64: the quantized pack groups
    const SI = 64; //   the routed banks' input dim at 64, and config.parse refuses
    const DI = 64; //   anything else (first_dense_intermediate likewise)
    const WQKV = (HEADS + 2 * KV) * HD; // 128

    var tensors: std.ArrayList(fx.Tensor) = .empty;
    var seed: u64 = 7;
    const Put = struct {
        a: std.mem.Allocator,
        list: *std.ArrayList(fx.Tensor),
        seed: *u64,
        fn rand(p: @This(), name: []const u8, shape: []const u64, scale: f32) !void {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            p.seed.* += 1;
            try p.list.append(p.a, .{ .name = name, .shape = shape, .data = try fx.randomF32(p.a, p.seed.*, n, scale) });
        }
        fn at(p: @This(), comptime fmt: []const u8, args: anytype) ![]const u8 {
            return std.fmt.allocPrint(p.a, fmt, args);
        }
    };
    const p: Put = .{ .a = a, .list = &tensors, .seed = &seed };

    try p.rand("tok_embeddings.weight", &.{ V, H }, 0.1);
    try p.rand("output.weight", &.{ V, H }, 0.1);
    try p.rand("norm.weight", &.{H}, 0.1);

    for (0..4) |i| {
        const pre = try p.at("layers.{d}", .{i});
        try p.rand(try p.at("{s}.attention_norm.weight", .{pre}), &.{H}, 0.1);
        try p.rand(try p.at("{s}.attention.wqkv.weight", .{pre}), &.{ H, WQKV }, 0.1);
        try p.rand(try p.at("{s}.attention.wo.weight", .{pre}), &.{ HEADS * HD, H }, 0.1);
        try p.rand(try p.at("{s}.attention.q_norm.weight", .{pre}), &.{HD}, 0.1);
        try p.rand(try p.at("{s}.attention.k_norm.weight", .{pre}), &.{HD}, 0.1);
        try p.rand(try p.at("{s}.post_attention_norm.weight", .{pre}), &.{H}, 0.1);
        try p.rand(try p.at("{s}.post_attention_residual.scale", .{pre}), &.{H}, 0.1);
        try p.rand(try p.at("{s}.ffn_norm.weight", .{pre}), &.{H}, 0.1);
        try p.rand(try p.at("{s}.post_ffn_norm.weight", .{pre}), &.{H}, 0.1);
        try p.rand(try p.at("{s}.post_ffn_residual.scale", .{pre}), &.{H}, 0.1);
        if (i == 0) {
            try p.rand(try p.at("{s}.feed_forward.up.weight", .{pre}), &.{ H, DI }, 0.1);
            try p.rand(try p.at("{s}.feed_forward.down.weight", .{pre}), &.{ DI, H }, 0.1);
        } else {
            try p.rand(try p.at("{s}.feed_forward.gate_kernel", .{pre}), &.{ H, E }, 0.1);
            try p.rand(try p.at("{s}.feed_forward.router_bias", .{pre}), &.{E}, 0.1);
            // dense gather layout: [E, in, out]
            try p.rand(try p.at("{s}.feed_forward.up_proj.weight", .{pre}), &.{ E, H, MI }, 0.1);
            try p.rand(try p.at("{s}.feed_forward.down_proj.weight", .{pre}), &.{ E, MI, H }, 0.1);
            try p.rand(try p.at("{s}.feed_forward.expert_output_norm.scale", .{pre}), &.{ E, H }, 0.1);
            try p.rand(try p.at("{s}.feed_forward.shared_up_proj.weight", .{pre}), &.{ H, SI }, 0.1);
            try p.rand(try p.at("{s}.feed_forward.shared_down_proj.weight", .{pre}), &.{ SI, H }, 0.1);
            try p.rand(try p.at("{s}.feed_forward.shared_expert_output_norm.scale", .{pre}), &.{H}, 0.1);
        }
    }

    const cfg =
        \\{"model_type":"ergo","architectures":["ErgoForCausalLM"],"vocab_size":64,
        \\"hidden_size":64,"intermediate_size":64,"moe_intermediate_size":64,
        \\"shared_intermediate_size":64,"first_dense_intermediate_size":64,
        \\"num_dense_blocks":1,"num_hidden_layers":4,"num_attention_heads":4,
        \\"num_key_value_heads":2,"head_dim":16,"rms_norm_eps":1e-06,"rope_theta":10000.0,
        \\"max_position_embeddings":128,"num_experts":8,"num_experts_per_tok":2,
        \\"global_attention_every_n_layers":2,"local_attention_window":4,
        \\"moe_routed_scaling_factor":2.8284271247461903,"moe_routing_method":"sigmoid_topk",
        \\"moe_expert_output_rms_norm":true,"tie_word_embeddings":false,
        \\"bos_token_id":2,"eos_token_id":1,"pad_token_id":0}
    ;
    // The marker file is part of the fixture pack: our claim is by marker
    // (ergo-quant.json), so the fixture must carry one to be claimed at all.
    return .{ .files = try a.dupe(fx.File, &.{
        .{ .name = "config.json", .bytes = cfg },
        .{ .name = "model.safetensors", .bytes = try fx.safetensors(a, tensors.items) },
        .{ .name = "ergo-quant.json", .bytes = "{}" },
    }) };
}

test {
    _ = config;
}
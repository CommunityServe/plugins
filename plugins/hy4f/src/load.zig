//! hy4f's load: the pack's tensors as the engine loaded them (`LoadCtx.weights`), the EXL3 projections and the
//! resident routed experts through the quant plugin that claims the pack (`kit.outside_model`, turboexl3_hy4f), a dense
//! `.weight` where no table claims a projection (the fixture; in a pack: kv_b, the indexer, the router).
//! copied_from: CommunityServe/plugins plugins/inkling2/src/load.zig (`Loaded`, `Loader`, `stackExperts`,
//! `evalStore`); edits: Hy4's tensors, no streamed bank, no drafter.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const quant_abi = kit.abi.quant;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const moe = kit.bases.blocks.moe;
const outside_model = kit.outside_model;
const config = @import("../config.zig");
const model = @import("model.zig");
const engram = @import("engram_hook.zig");
const idx_sel = @import("idx_sel.zig");
const hc_mod = @import("hc.zig");
const dfly = @import("dfly.zig");
const round = @import("round.zig");
const kvb_mix = @import("kvb_mix.zig");
const gate_fused = @import("gate_fused.zig");
const swiglu_fused = @import("swiglu_fused.zig");
const qb_rope = @import("qb_rope.zig");
const norm_fused = @import("norm_fused.zig");
const vattn = @import("vattn.zig");
const router_nax = @import("router_nax.zig");
const t3 = @import("turboexl3");

const Array = ops.Array;
const Graph = ops.Graph;
const Linear = model.Linear;
const gpa = std.heap.c_allocator;

/// The loaded model and everything it owns.
pub const Loaded = struct {
    m: model.Model,
    caps: abi.Caps,
    /// Every array the load derived (transposes, f32 copies, stacks), freed at unload.
    store: Graph,
    quant: outside_model.Load,
    /// The pack's Engram (`engram_hook.open`); null when the pack has none.
    engram: ?*engram.engram.Engram = null,
    /// The pack's DFly2 drafter (`Config.dfly`); null when it is not served.
    dfly: ?*dfly.Dfly = null,
    /// `Config.engram_ahead`: the prompt being prefilled (`engram_hook.Ahead`).
    ahead: engram.Ahead = .{},
    /// A sampled round's open verify (`NativeDrafter.verify` until `finish`; `round.Pending`).
    pending: round.Pending = .{},

    pub fn deinit(self: *Loaded) void {
        // HY4F_PF_RESIDENT_WHAT: the kept W_hat dropped with the load
        if (self.m.cfg.pf_resident_what) t3.dense.residentRelease();
        self.pending.clear();
        self.ahead.clear();
        if (self.dfly) |d| d.deinit();
        if (self.engram) |e| e.close();
        self.quant.deinit();
        gpa.free(self.m.layers);
        self.store.deinit();
        gpa.destroy(self);
    }
};

const Loader = struct {
    src: *const quant_abi.Source,
    g: *Graph,
    quant: *outside_model.Load,
    /// `Model.hc_fused`: each site's stored `hc_fn` kept as well (`Hc.fn_rows`), its shape checked.
    fused: bool,
    hidden: c_int,
    buf: [256]u8 = undefined,

    fn name(l: *Loader, comptime fmt: []const u8, args: anytype) ![]const u8 {
        return std.fmt.bufPrint(&l.buf, fmt, args);
    }
    /// The pack's tensor `n`, borrowed; refused by name when absent.
    fn need(l: *Loader, n: []const u8) !Array {
        const t = l.src.tensor(n);
        if (t.ctx == null) {
            kit.log.err("hy4f: the pack has no tensor {s}\n", .{n});
            return error.MissingWeight;
        }
        return .{ .ctx = t.ctx };
    }
    fn f32Of(l: *Loader, n: []const u8) !Array {
        return f32Copy(l.g, try l.need(n));
    }
    /// `[out, in]` as f32 `[in, out]` (`f32TOf`: the store holds the copy alone).
    fn f32T(l: *Loader, n: []const u8) !Array {
        return f32TOf(l.g, try l.need(n));
    }
    fn affine(l: *Loader, base: []const u8, weight: Array, in_dim: u32, experts: ?u32, out_dim: ?u32) !Linear {
        const group_size = 64;
        const shape = ops.shape(weight);
        const rank: usize = if (experts == null) 2 else 3;
        if (shape.len != rank or in_dim == 0 or in_dim % group_size != 0)
            return error.Hy4AffineGeometry;
        if (experts) |n| if (shape[0] != n) return error.Hy4AffineGeometry;
        if (out_dim) |n| if (shape[rank - 2] != n) return error.Hy4AffineGeometry;
        if (shape[rank - 1] <= 0) return error.Hy4AffineGeometry;
        const packed_bits = @as(u64, @intCast(shape[rank - 1])) * 32;
        if (packed_bits % in_dim != 0) return error.Hy4AffineGeometry;
        const bits = packed_bits / in_dim;
        if (bits != 4 and bits != 8) return error.Hy4AffineBits;

        var buf: [272]u8 = undefined;
        const scales = try l.need(try std.fmt.bufPrint(&buf, "{s}.scales", .{base}));
        const biases = try l.need(try std.fmt.bufPrint(&buf, "{s}.biases", .{base}));
        switch (ops.dtype(scales)) {
            .bfloat16, .float16, .float32 => {},
            else => return error.Hy4AffineScaleDtype,
        }
        if (ops.dtype(biases) != ops.dtype(scales)) return error.Hy4AffineScaleDtype;
        const groups = ops.shape(scales);
        if (groups.len != rank or groups[rank - 1] != in_dim / group_size or
            !std.mem.eql(c_int, groups[0 .. rank - 1], shape[0 .. rank - 1]) or
            !std.mem.eql(c_int, groups, ops.shape(biases))) return error.Hy4AffineGeometry;
        return .{
            .w = try l.g.keep(weight),
            .s = try l.g.keep(scales),
            .b = try l.g.keep(biases),
            .bits = @intCast(bits),
            .group_size = group_size,
        };
    }

    fn affineBank(l: *Loader, base: []const u8, in_dim: u32, experts: u32, out_dim: u32) !?moe.Bank {
        var buf: [272]u8 = undefined;
        const w = l.src.tensor(try std.fmt.bufPrint(&buf, "{s}.weight", .{base}));
        if (w.ctx == null) return null;
        const weight: Array = .{ .ctx = w.ctx };
        if (ops.dtype(weight) != .uint32) return error.Hy4AffineBankDtype;
        const q = try l.affine(base, weight, in_dim, experts, out_dim);
        if (q.bits != 4) return error.Hy4AffineBankBits;
        return .{ .w = q.w, .s = q.s, .b = q.b, .qp = .{ .bits = q.bits, .group_size = q.group_size } };
    }

    /// A registered external format, a native affine projection, or a dense projection.
    fn linear(l: *Loader, base: []const u8, in_dim: u32) !Linear {
        if (try l.quant.linear(base, in_dim)) |q| return q;
        var nb: [272]u8 = undefined;
        const w = try l.need(try std.fmt.bufPrint(&nb, "{s}.weight", .{base}));
        if (ops.dtype(w) == .uint32) return l.affine(base, w, in_dim, null, null);
        return .{ .w = try l.g.contiguous(try l.g.transpose(w, &.{ 1, 0 })) };
    }
    /// A hyper-connection site's `<p>_fn`, `<p>_base`, `<p>_scale` (`head`: `hc_head`'s).
    fn hc(l: *Loader, p: []const u8, head: bool) !model.Hc {
        var pb: [200]u8 = undefined;
        const pre = try std.fmt.bufPrint(&pb, "{s}", .{p});
        var out: model.Hc = .{
            .fn_t = try l.f32T(try l.name("{s}_fn", .{pre})),
            .base = try l.f32Of(try l.name("{s}_base", .{pre})),
            .scale = try l.f32Of(try l.name("{s}_scale", .{pre})),
        };
        if (l.fused) {
            out.fn_rows = try l.f32Of(try l.name("{s}_fn", .{pre}));
            if (!hc_mod.fnShapeOk(ops.shape(out.fn_rows), l.hidden, head)) {
                kit.log.err("hy4f: {s}_fn is not Hy4's [{d}, 4 x {d}] (the fused hyper-connections)\n", .{ pre, if (head) hc_mod.head_mix else hc_mod.site_mix, l.hidden });
                return error.Hy4HcShape;
            }
        }
        return out;
    }
};

/// The pack's tensor `t` as f32 in `g`: a reference on it when stored f32, else its widening (a new array).
pub fn f32Copy(g: *Graph, t: Array) !Array {
    return if (ops.dtype(t) == .float32) g.keep(t) else g.astype(t, .float32);
}

fn fastHead(g: *Graph, source: Array) !?Array {
    var t = g.scope();
    defer t.deinit();
    const w = try t.contiguous(source);
    if (ops.dtype(w) == .bfloat16) return try g.keep(w);
    if (ops.dtype(w) != .float32) return null;
    try ops.eval(w);
    const n = mlx.mlx_array_size(w);
    const data = mlx.mlx_array_data_float32(w) orelse return error.Hy4fHeadWeightUnreadable;
    for (data[0..n]) |x| {
        if (@as(u32, @bitCast(x)) & 0xffff != 0) return null;
    }
    return try g.astype(w, .bfloat16);
}

/// The pack's `[out, in]` tensor `t` as a row-contiguous f32 `[in, out]`, the one array `g` keeps (the router, the
/// indexer's q, hw, tk, kv and kg, every hyper-connection's mix). The widening (`f32Copy`) and the transpose are built in
/// a child graph that ends here, so once `g` is evaluated the copy is all that stays resident: not the widened
/// `[out, in]` beside it (a tensor stored fp16 or bf16) nor a reference on the stored tensor. The same ops in the same
/// order as when `g` held them all: the same values.
pub fn f32TOf(g: *Graph, t: Array) !Array {
    var s = g.scope();
    defer s.deinit();
    return g.keep(try s.contiguous(try s.transpose(try f32Copy(&s, t), &.{ 1, 0 })));
}

/// HY4F_PF_RESIDENT_WHAT (`Config.pf_resident_what`, exact, a memory-for-compute trade; on by default at 96 GiB of RAM
/// or more): every layer's linear_gate and o_proj trellis admitted to this plugin's turboexl3 resident table
/// (`dense.residentArm`), and each W_hat decoded now by the per-call dequantize launch and kept (`Dense.dequantize` on
/// the armed table), so the load holds them and every prompt call's dequantize is a reference to the kept bytes. A W_hat
/// that cannot be kept leaves its linear on the per-call path (turboexl3 says so once).
fn residentWhat(m: *const model.Model, s: ops.Stream) !void {
    const cb = gate_fused.dec orelse return error.Hy4CodebookUnread;
    var ts: [2 * config.max_layers]mlx.mlx_array = undefined;
    var bs: [2 * config.max_layers]u64 = undefined;
    var ps: [2 * config.max_layers]t3.Proj = undefined;
    var n: usize = 0;
    for (m.layers) |*ly| for ([_]*const gate_fused.Linear{ &ly.attn.gate, &ly.attn.o }) |lin| {
        const p = gate_fused.trellisOf(lin) orelse return error.Hy4ResidentWhatNotExl3;
        ts[n] = p.trellis;
        bs[n] = t3.dense.residentBytesOf(mlx.getShape(p.trellis));
        ps[n] = p;
        n += 1;
    };
    try t3.dense.residentArm(ts[0..n], bs[0..n]);
    const ms: mlx.mlx_stream = .{ .ctx = s.ctx };
    for (ps[0..n]) |p| {
        const in_dim: u32 = @intCast(mlx.getShape(p.trellis)[0] * 16);
        const d = try t3.denseOf(p, in_dim, .bfloat16, cb);
        const w = try d.dequantize(ms, p.trellis);
        _ = mlx.mlx_array_free(w);
    }
    const st = t3.dense.residentStats();
    const why: []const u8 = if (std.c.getenv("HY4F_PF_RESIDENT_WHAT")) |v| (if (std.mem.span(v).len > 0) "HY4F_PF_RESIDENT_WHAT=1" else "on by default") else "on by default";
    kit.log.info("hy4f: resident W_hat engaged ({s}; {d} GiB of RAM, the rule's 96): {d} of {d} linear_gate and o_proj W_hat kept, {d} B (decoded once at the load; the per-call bytes)\n", .{ why, config.physicalRam() >> 30, st.kept, st.modules, st.held });
}

pub fn load(ctx: *const abi.LoadCtx) !*Loaded {
    const src = ctx.weights orelse return error.UnsupportedWeightSource;
    const s: ops.Stream = if (ctx.stream.ctx) |p| .{ .ctx = p } else mlx.gpuStream();
    // The parse's options as a load on the stream kind the host states runs them (`config.configFor`: on `.cpu` every
    // fused path declines to the composed MLX ops). A host older than `LoadCtx.stream_kind` does not say.
    const kind = ctx.streamKind() orelse {
        kit.log.err("hy4f: the host hands no stream kind (LoadCtx.stream_kind): update mlx-serve; the load is refused\n", .{});
        return error.Hy4fHostWithoutStreamKind;
    };
    var c = config.configFor(config.of(ctx.parsed).*, kind);
    // HY4F_PF_KVB_HALF (NOT EXACT, off by default; config.pfFlag): kv_b's prompt tile launches on fp16 operands
    c.pf_kvb_half = config.pfFlag(if (std.c.getenv("HY4F_PF_KVB_HALF")) |v| std.mem.span(v) else null) catch |e| {
        kit.log.err("hy4f: {s}: HY4F_PF_KVB_HALF takes 1 (unset or 0: off); the load is refused\n", .{@errorName(e)});
        return e;
    };
    if (c.pf_kvb_half and !c.kvb_tile) {
        kit.log.err("hy4f: HY4F_PF_KVB_HALF needs kv_b's tile kernel (Config.kvb_tile); the load is refused\n", .{});
        return error.Hy4fPfKvbHalfNeedsTile;
    }
    if (c.pf_kvb_half) kit.log.info("hy4f: HY4F_PF_KVB_HALF=1: a prompt chunk's kv_b tile launches on fp16 operands, f32 accumulation (NOT EXACT)\n", .{});
    const o = c.opts;
    const ld = try gpa.create(Loaded);
    errdefer gpa.destroy(ld);
    ld.caps = ctx.parsed.caps;
    ld.engram = null;
    ld.dfly = null;
    ld.ahead = .{};
    ld.pending = .{};
    ld.store = Graph.init(gpa, s);
    errdefer ld.store.deinit();
    ld.quant = try outside_model.Load.open(gpa, ctx, src.*, s);
    errdefer ld.quant.deinit();
    defer ld.quant.close();
    if (c.requires_affine_experts and ld.quant.format != null) return error.Hy41NativeAffineRequired;
    if (c.requires_affine_experts) {
        if (c.dfly) |d| {
            kit.log.info("hy4f: Hy4.1 affine text inference with DFly2.1 (up to {d} proposals, up to {d} query rows)\n", .{ d.drafts, if (c.dfly_batch_head) d.drafts else d.queryRows() });
            if (c.dfly_batch_head) kit.log.info("hy4f: batched DFly2.1 vocabulary projection enabled\n", .{});
        } else kit.log.info("hy4f: Hy4.1 affine text inference with native speculation disabled\n", .{});
    }
    const layers = try gpa.alloc(model.Layer, c.num_hidden_layers);
    errdefer gpa.free(layers);
    const fused = o.hc_fused;
    var l: Loader = .{ .src = src, .g = &ld.store, .quant = &ld.quant, .fused = fused, .hidden = @intCast(c.hidden_size) };
    const g = &ld.store;
    const hs = c.hidden_size;
    const nope: c_int = @intCast(c.qk_nope);
    const vh: c_int = @intCast(c.v_head);
    const lat: c_int = @intCast(c.kv_lora_rank);

    const sparse = o.attn_sparse;
    const embed = try l.need("model.embed_tokens.weight");
    const embed_quant: ?Linear = if (ops.dtype(embed) == .uint32)
        try l.affine("model.embed_tokens", embed, hs, null, c.vocab_size)
    else
        null;
    const act: ops.Dtype = if (config.linearsF32(ops.dtype(embed) == .float32)) .float32 else .bfloat16;
    // The fused finishes (gate_fused.zig, swiglu_fused.zig, qb_rope.zig, norm_fused.zig): this plugin's turboexl3 bound
    // to the server's launcher before any forward.
    if (c.gate_fused or c.swiglu_fused or c.qb_rope_fused or c.addnorm_fused or c.qnorm_fused or c.kvnorm_fused or c.down_prep_fused or c.gate_prep_fused) gate_fused.bind(ctx.host);
    // pg2 at its Hy4 tiles in this plugin's turboexl3 (its only prompt-row calls are the fused finishes'), set before
    // any forward; off, pg2 off there. With the fused o_proj prepare, o_proj runs here from the gate's prepared rows,
    // split K on.
    if (c.pg2_arms) t3.hy4f_pg2.serve(c.gate_prep_fused) else t3.hy4f_pg2.unserve();
    // The pack's codebook (`Config.codebook`) for every fused finish's turboexl3 call (gate_fused.zig `projOf`), set
    // once here, at each load (the process's one loaded pack).
    gate_fused.useCodebook(c.codebook);
    ld.m = .{
        .cfg = c,
        .s = s,
        .act = act,
        .embed = try g.keep(embed),
        .embed_quant = embed_quant,
        .hc_head = try l.hc("model.hc_head.hc_head", true),
        .norm = try l.f32Of("model.norm.weight"),
        .head = try l.linear("lm_head", hs),
        .layers = layers,
        .idx_kernels = o.idx_kernels,
        .hc_fused = fused,
        .attn_sparse = sparse,
        .sparse_sk = o.sparse_sk,
        .sk_occ = c.sk_occ,
        .pf_host = o.pf_host,
        .kvb_mix = o.kvb_mix,
        .kvb_pf = o.kvb_pf,
        .hc_onepass = fused and o.hc_onepass,
        .verify_attn = o.verify_attn,
        .verify_idx = o.verify_idx,
        .verify_gemm = o.verify_gemm,
    };
    if (c.fast_head and act == .bfloat16 and ld.m.head.ext == null and ld.m.head.s.ctx == null and mlx.streamIsGpu(s)) {
        if (try fastHead(g, try l.need("lm_head.weight"))) |weight| {
            ld.m.fast_head = weight;
            kit.log.info("hy4f: BF16 vocabulary projection enabled with F32 accumulation and output\n", .{});
        } else kit.log.info("hy4f: vocabulary projection has no exact BF16 representation\n", .{});
    }
    if (sparse and ld.m.sparse_sk and !@import("sparse_sk.zig").available()) kit.log.info("hy4f: the prompt attention kernel needs the tensor units and MLX's TF32 setting on: the f32 MLX route runs\n", .{});
    const unbuilt: moe.Bank = .{ .w = .{ .ctx = null }, .qp = .{ .bits = 4, .group_size = 64 } };
    // `Config.router_nax`: the MoE layers and those whose router kept the f32 copy (not fp16, or not 16-byte aligned)
    var nax_layers: u32 = 0;
    var nax_kept: u32 = 0;
    // `Config.idx_qbf16`: the indexed layers' query projections by stored dtype (`idx_sel.qStoredTakes`)
    var q_bf16: u32 = 0;
    var q_f16: u32 = 0;
    var q_other: ?ops.Dtype = null;
    var q_n: u32 = 0;
    for (layers, 0..) |*ly, li| {
        const i: u32 = @intCast(li);
        const P = "model.layers.{d}.";
        const heads = c.headsOf(i);
        const nh: c_int = @intCast(heads);
        // kv_b `[H x (nope + v), lat]`: per head its nope k rows, then its v rows.
        const kvb_weight = try l.need(try l.name(P ++ "self_attn.kv_b_proj.weight", .{i}));
        const kvb_dense = if (ops.dtype(kvb_weight) == .uint32) blk: {
            const q = try l.affine(try l.name(P ++ "self_attn.kv_b_proj", .{i}), kvb_weight, c.kv_lora_rank, null, @intCast(nh * (nope + vh)));
            // The latent-attention kernels consume dense K and V views, never packed U32 words.
            break :blk try g.call(mlx.mlx_dequantize, .{
                q.w,                                         q.s,      q.b,     mlx.mlx_optional_int.some(@intCast(q.group_size)),
                mlx.mlx_optional_int.some(@intCast(q.bits)), "affine", Array{}, mlx.mlx_optional_dtype{ .value = .bfloat16, .has_value = true },
            });
        } else kvb_weight;
        const kvb = try g.reshape(kvb_dense, &.{ nh, nope + vh, lat });
        var attn: model.Attn = .{
            .q_a = try l.linear(try l.name(P ++ "self_attn.q_a_proj", .{i}), hs),
            .q_a_norm = try l.f32Of(try l.name(P ++ "self_attn.q_a_layernorm.weight", .{i})),
            .q_b = try l.linear(try l.name(P ++ "self_attn.q_b_proj", .{i}), c.q_lora_rank),
            .kv_a = try l.linear(try l.name(P ++ "self_attn.kv_a_proj_with_mqa", .{i}), hs),
            .kv_a_norm = try l.f32Of(try l.name(P ++ "self_attn.kv_a_layernorm.weight", .{i})),
            .wk = try g.contiguous(try g.reshape(try g.sliceAxis(kvb, 1, 0, nope), &.{ 1, nh, nope, lat })),
            .wv_t = try g.contiguous(try g.reshape(try g.transpose(try g.sliceAxis(kvb, 1, nope, nope + vh), &.{ 0, 2, 1 }), &.{ 1, nh, lat, vh })),
            .gate = try l.linear(try l.name(P ++ "self_attn.linear_gate", .{i}), hs),
            .o = try l.linear(try l.name(P ++ "self_attn.o_proj", .{i}), heads * c.v_head),
            .post_norm = try l.f32Of(try l.name(P ++ "self_attn.post_proj_norm.weight", .{i})),
            .sinks = try g.reshape(try l.f32Of(try l.name(P ++ "self_attn.learnable_sink_param", .{i})), &.{ 1, nh, 1, 1 }),
        };
        if (c.indexed[i]) {
            const X = P ++ "self_attn.compressed_indexer.";
            attn.indexer = .{
                .q = try l.f32T(try l.name(X ++ "query_projection.weight", .{i})),
                .hw = try l.f32T(try l.name(X ++ "head_weight_projection.weight", .{i})),
                .tk = try l.f32T(try l.name(X ++ "token_key_projection.weight", .{i})),
                .tk_norm = try l.f32Of(try l.name(X ++ "token_key_norm.weight", .{i})),
                .kv = try l.f32T(try l.name(X ++ "key_value_projection.weight", .{i})),
                .kg = try l.f32T(try l.name(X ++ "key_gate_projection.weight", .{i})),
                .ape = try l.f32Of(try l.name(X ++ "intra_group_ape", .{i})),
                .key_norm = try l.f32Of(try l.name(X ++ "key_norm.weight", .{i})),
                .q16 = if (c.idx_qbf16) try l.g.keep(try l.need(try l.name(X ++ "query_projection.weight", .{i}))) else .{},
            };
            if (c.idx_qbf16) {
                q_n += 1;
                switch (ops.dtype(attn.indexer.?.q16)) {
                    .bfloat16 => q_bf16 += 1,
                    .float16 => q_f16 += 1,
                    else => |t| q_other = t,
                }
            }
        }
        const mlp: model.Mlp = if (c.dense_mlp[i]) .{ .dense = .{
            .gate = try l.linear(try l.name(P ++ "mlp.gate_proj", .{i}), hs),
            .up = try l.linear(try l.name(P ++ "mlp.up_proj", .{i}), hs),
            .down = try l.linear(try l.name(P ++ "mlp.down_proj", .{i}), c.intermediate_size),
            .post_norm = try l.f32Of(try l.name(P ++ "mlp.post_fc2_norm.weight", .{i})),
        } } else blk: {
            const rname = try l.name(P ++ "mlp.gate.weight", .{i});
            const router = if (c.router_nax) nax: {
                nax_layers += 1;
                if (try router_nax.loadWeight(g, try l.need(rname))) |w| break :nax w;
                nax_kept += 1;
                break :nax try l.f32T(rname);
            } else try l.f32T(rname);
            var e: model.Moe = .{
                .router = router,
                .bias = try l.f32Of(try l.name(P ++ "mlp.gate.e_score_correction_bias", .{i})),
                .down_r = try l.linear(try l.name(P ++ "mlp.routed_expert_down_proj", .{i}), hs),
                .up_r = try l.linear(try l.name(P ++ "mlp.routed_expert_up_proj", .{i}), c.routed_hidden),
                .experts = .{
                    .router = .{},
                    .route = .{ .softmax = {} },
                    .gate = unbuilt,
                    .up = unbuilt,
                    .down = unbuilt,
                    .top_k = @intCast(c.top_k),
                    .experts = @intCast(c.num_experts),
                    // exllamav3's routed clamp, after the SiLU: the quant plugin's swiglu reads it (`limit_out`)
                    .clamp = if (c.swiglu_limit > 0) null else 0,
                    .limit_out = c.swiglu_limit,
                },
                .sh_gate = try l.linear(try l.name(P ++ "mlp.shared_experts.gate_proj", .{i}), hs),
                .sh_up = try l.linear(try l.name(P ++ "mlp.shared_experts.up_proj", .{i}), hs),
                .sh_down = try l.linear(try l.name(P ++ "mlp.shared_experts.down_proj", .{i}), c.moe_intermediate_size),
                .post_norm = try l.f32Of(try l.name(P ++ "mlp.combine_output_norm.weight", .{i})),
            };
            if (try ld.quant.experts(try l.name(P ++ "mlp.experts", .{i}), c.routed_hidden, c.moe_intermediate_size)) |fb| {
                e.experts.format_banks = fb;
            } else if (try l.affineBank(try l.name(P ++ "mlp.experts.gate_proj", .{i}), c.routed_hidden, c.num_experts, c.moe_intermediate_size)) |gate| {
                e.experts.gate = gate;
                e.experts.up = (try l.affineBank(try l.name(P ++ "mlp.experts.up_proj", .{i}), c.routed_hidden, c.num_experts, c.moe_intermediate_size)) orelse return error.MissingWeight;
                e.experts.down = (try l.affineBank(try l.name(P ++ "mlp.experts.down_proj", .{i}), c.moe_intermediate_size, c.num_experts, c.routed_hidden)) orelse return error.MissingWeight;
            } else {
                if (c.requires_affine_experts) return error.Hy41MissingAffineExpertBank;
                e.dense = .{
                    .gate = try stackExperts(&l, i, "gate_proj", c.num_experts),
                    .up = try stackExperts(&l, i, "up_proj", c.num_experts),
                    .down = try stackExperts(&l, i, "down_proj", c.num_experts),
                };
            }
            break :blk .{ .moe = e };
        };
        ly.* = .{
            .indexed = c.indexed[i],
            .heads = heads,
            .theta = c.thetaOf(i),
            .attn_hc = try l.hc(try l.name(P ++ "hc_attn_layer.hc_pre.hc", .{i}), false),
            .mlp_hc = try l.hc(try l.name(P ++ "hc_mlp_layer.hc_pre.hc", .{i}), false),
            .in_norm = try l.f32Of(try l.name(P ++ "input_layernorm.weight", .{i})),
            .post_attn_norm = try l.f32Of(try l.name(P ++ "post_attention_layernorm.weight", .{i})),
            .attn = attn,
            .mlp = mlp,
        };
    }
    // An EXL3 head from turboexl3_hy4f on a config without a codebook: the fused finishes could not decode its linears
    // (`projOf` null), so the load is refused by name rather than run them all on the chain unseen.
    if (gate_fused.trellisOf(&ld.m.head) != null and c.codebook == null) {
        kit.log.err("hy4f: turboexl3_hy4f loaded the pack's EXL3 linears, but its config names no exllamav3 codebook\n", .{});
        return error.Hy4CodebookUnread;
    }
    if (c.codebook) |cb| if (gate_fused.trellisOf(&ld.m.head) != null) kit.log.info("hy4f: EXL3 codebook {s}: the fused finishes decode with it\n", .{@tagName(cb)});
    if (c.idx_qbf16) {
        if (!(mlx.streamIsGpu(s) and idx_sel.s2Device()))
            kit.log.info("hy4f: idx_qbf16: this device runs no NAX GEMM with TF32 (or no Metal): the indexer query projections keep MLX's matmul on the f32 copy\n", .{})
        else if (q_other) |t|
            kit.log.warn("hy4f: idx_qbf16: {d} of {d} indexer query projections stored {s} keep MLX's matmul on the f32 copy at every row count (the kernel takes bf16 and fp16 as stored); {d} bf16, {d} fp16 on it at verify rows\n", .{ q_n - q_bf16 - q_f16, q_n, @tagName(t), q_bf16, q_f16 })
        else
            kit.log.info("hy4f: idx_qbf16: all {d} indexer query projections kept as stored for the verify rows ({d} bf16, {d} fp16)\n", .{ q_n, q_bf16, q_f16 });
    }
    if (c.router_nax) kit.log.info("hy4f: {d} of {d} MoE routers fp16 as stored (no f32 copy), their logits in MLX's kernels reading the fp16, bit for bit; {d} kept the f32 copy (not fp16 or not 16-byte aligned)\n", .{ nax_layers - nax_kept, nax_layers, nax_kept });
    try evalStore(g);
    try ld.quant.eval();
    if (c.pf_resident_what) try residentWhat(&ld.m, s);
    // The drafter (`Config.dfly`): a fixture's tensors ride its shards, a pack's are `dfly.safetensors`.
    if (c.dfly) |dc| {
        ld.dfly = if (src.tensor(config.dfly_prefix ++ "final_norm.weight").ctx != null) try dfly.load(&ld.m, src) else try dfly.loadFile(&ld.m, ctx.model_dir.slice());
        kit.log.info("hy4f: DFly drafter loaded: {d} layers on target KV layers {any}, selections of {any}, MLP {d}\n", .{ dc.layers, dc.kv_layers[0..dc.layers], dc.index_layers[0..dc.layers], dc.mlp });
    }
    errdefer if (ld.dfly) |d| d.deinit();
    ld.engram = try engram.open(ctx, s, .{ .gemv = c.engram_gemv, .pf = c.engram_pf }, c.engram_ahead, o.engram_adopt);
    return ld;
}

/// `<layer>.mlp.experts.E.<proj>.weight` for every E, stacked `[E, out, in]` f32 (a dense pack's experts).
fn stackExperts(l: *Loader, layer: u32, comptime proj_name: []const u8, n: u32) !Array {
    const parts = try gpa.alloc(Array, n);
    defer gpa.free(parts);
    for (parts, 0..) |*pt, e| pt.* = try l.g.expandDims(try l.f32Of(try l.name("model.layers.{d}.mlp.experts.{d}." ++ proj_name ++ ".weight", .{ layer, e })), 0);
    return l.g.concat(parts, 0);
}

/// Every array `g` owns evaluated in one eval (the load's store, whole).
pub fn evalStore(g: *Graph) !void {
    const v = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(v);
    for (g.owned.buf[0..g.owned.n]) |x| _ = mlx.mlx_vector_array_append_value(v, x);
    for (g.owned.heap.items) |x| _ = mlx.mlx_vector_array_append_value(v, x);
    try mlx.check(mlx.mlx_eval(v));
}

//! Mistral 5 / NemoChonk (`mistral_large5`, Nano 95B-A7B & Flash 422B-A24B) on one Mac or a tensor group, as an outside plugin:
//! Wide Residual streams (S=3) + GDP Linear Attention (`M`) + NoPE DSA Sparse MQA (`*`) + Dense Clamped-ReLU² FFN (`-`)
//! + Shortcut Latent MoE (`E`). Loads raw Mistral consolidated checkpoints (`params.json` + packed OCP MXFP4 experts)
//! and adapted HF/MLX packs (`config.json`).
//! copied_from: mlx-serve src/plugins/nemochonk/plugin.zig at 18091d328, imports rewired to the plugin kit, tests left out.

const std = @import("std");
const abi = @import("mlx_serve").abi.plugin;
const quant_abi = @import("mlx_serve").abi.quant;
const sdk = @import("mlx_serve").sdk;
const mlx = @import("mlx_serve").mlx;
const Scope = @import("mlx_serve").mlx_scope.Scope;
const qmatmulBits = @import("mlx_serve").blocks.linear.qmatmul.qmatmulBits;
const gatherQuantizedRows = @import("mlx_serve").blocks.embedding.gatherQuantizedRows;
const spliceVisionRows = @import("mlx_serve").vision.splice.spliceVisionRows;
const wide = @import("src/wide_residual.zig");
const levers = @import("src/levers.zig");
const packed_row = @import("src/packed_row.zig");
const weights_mod = @import("src/weights.zig");
const gdp = @import("src/gdp.zig");
const halves = @import("src/halves.zig");
const dsa = @import("src/dsa.zig");
const moe = @import("src/moe.zig");
const Rank = @import("src/tp.zig").Rank;
pub const vision = @import("src/vision.zig");
pub const mtp = @import("src/mtp.zig");
const draft = @import("src/draft.zig");
const rank_bytes = @import("src/rank_bytes.zig");
const own_pool = @import("src/own_pool.zig");
pub const kernels = @import("src/kernels.zig");
pub const config = @import("config.zig");

pub const plugin = config.plugin;
/// The library reports it, and the Macs of a pair compare it.
pub const version = "0.2.11";

pub const table = abi.ModelTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &config.bill,
    .load = &load,
    .unload = &unload,
    .forward = &forward,
    .cache = &.{ .layout = &config.layout },
    .passes = &config.passes,
    .media = &.{ .tower = &vision.tower, .prepare = &vision.prepare, .placeholder_rows = &vision.placeholderRows },
    .weights = &.{ .keep_key = &weights_mod.keepKey, .resident_bytes = &rank_bytes.residentBytes },
    .spec = &.{ .native_drafter = &draft.hooks },
    .release_slot = &draft.releaseSlot,
    .dist = &dist,
};

const dist: abi.DistHooks = blk: {
    var d: abi.DistHooks = .{
        .plan = &planByEngine,
        .serve = &servePipeline,
        .supports_tensor = &config.supportsTensor,
        .supports_pipeline = &supportsPipeline,
    };
    if (rank_bytes.host_asks) d.rank_bytes = rank_bytes.hook;
    break :blk d;
};

fn planByEngine(_: *const abi.Parsed, _: u32, _: [*]abi.LayerSpan, _: u32) callconv(.c) u32 {
    return 0;
}

fn supportsPipeline(_: *const abi.Parsed, _: u32) callconv(.c) bool {
    return false;
}

fn servePipeline(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) Verdict {
    return Verdict.refuse(.unsupported, "nemochonk: pipeline unsupported");
}

const gpa = std.heap.c_allocator;
const Verdict = abi.Verdict;
const Array = mlx.mlx_array;
const ProfileHook = @import("src/profile.zig").Hook;

pub const Model = struct {
    cfg: config.Config,
    caps: abi.Caps,
    s: mlx.mlx_stream,
    w: weights_mod.TrunkWeights,
    rank: Rank = .{},
    /// Pre-transposed `[H, V]` dense head view when `lm_head` is dense.
    lm_head_t: Array = .{},
    vision: ?vision.VisionTower = null,
    mtp: ?mtp.MtpHead = null,
    /// The head's side of every request; null without a head.
    drafter: ?*draft.Drafter = null,
    /// This rank's build and switches. Null in tests whose ranks run one after the other.
    words: ?levers.Words = null,
    /// The pool cap to put back, null when this model did not lower it.
    pool_before: ?usize = null,

    /// Compares every rank's build and switches where a request starts. Not at load, and not once: a rank may load again
    /// while the others keep their model, and only the request's positions are alike on all of them.
    fn agree(self: *const Model, positions: []const u32) Verdict {
        const mine = self.words orelse return .ok;
        if (!self.rank.active() or std.mem.indexOfScalar(u32, positions, 0) == null) return .ok;
        const same = self.rank.sameWords(self.s, mine) catch |e| return .named(.failed, @errorName(e));
        return if (same) .ok else .refuse(.failed, "nemochonk_tp: every Mac needs the same chip, build of this plugin, NEMOCHONK_TP_FAST and NEMOCHONK_TP_EXPERT_VOTE");
    }

    pub fn deinit(self: *Model) void {
        if (self.drafter) |d| d.destroy();
        if (self.mtp) |*h| h.deinit();
        if (self.vision) |*v| v.deinit();
        if (self.lm_head_t.ctx != null) _ = mlx.mlx_array_free(self.lm_head_t);
        self.w.deinit();
    }
};

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    return loadModel(ctx) catch |e| {
        out.* = .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
        return null;
    };
}

pub fn loadModel(ctx: *const abi.LoadCtx) !*Model {
    var cfg = config.of(ctx.parsed).*;
    levers.load();
    if (!@hasField(abi.PassHooks, "keeps_pool")) @import("mlx_serve").log.warn("nemochonk_tp: built for a server without keeps_pool (each pass of a prompt makes its buffers anew)\n", .{});
    const s: mlx.mlx_stream = .{ .ctx = ctx.stream.ctx };
    const rank = try Rank.fromLoadCtx(ctx);
    if (rank.active() and !config.supportsTensor(ctx.parsed, rank.group.world_size)) return error.DistShardUneven;
    var tw = try weights_mod.loadTrunk(ctx, &cfg, rank);
    errdefer tw.deinit();
    if (rank.active()) {
        if (cfg.gdpLayerCount() != 0) cfg.gdp_num_heads = try rank.part(cfg.gdp_num_heads);
        if (cfg.dsaLayerCount() != 0) cfg.num_attention_heads = try rank.part(cfg.num_attention_heads);
    }

    // Prepare transposed dense LM head view when not taking the fused BF16->FP32 GPU kernel path
    // (avoids allocating a 3.22 GB FP32 copy of `[262144, 3072]` BF16 weights on Nano 95B GPU loads).
    const use_fused_bf16_head = tw.lm_head.s.ctx == null and cfg.unemb_logits_in_fp32 and
        mlx.streamIsGpu(s) and mlx.mlx_array_dtype(tw.lm_head.w) == .bfloat16;
    const lm_head_t: Array = if (tw.lm_head.s.ctx == null and !use_fused_bf16_head) blk: {
        var ht = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(ht);
        try mlx.check(mlx.mlx_transpose_axes(&ht, tw.lm_head.w, &[_]c_int{ 1, 0 }, 2, s));
        if (cfg.unemb_logits_in_fp32 and mlx.mlx_array_dtype(ht) != .float32) {
            var hf = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(hf);
            try mlx.check(mlx.mlx_astype(&hf, ht, .float32, s));
            try mlx.check(mlx.mlx_array_eval(hf));
            _ = mlx.mlx_array_free(ht);
            break :blk hf;
        }
        try mlx.check(mlx.mlx_array_eval(ht));
        break :blk ht;
    } else .{};
    errdefer if (lm_head_t.ctx != null) {
        _ = mlx.mlx_array_free(lm_head_t);
    };
    if (cfg.unemb_logits_in_fp32) try f32HeadScales(&tw, s);
    if (rank.active()) try tw.materialize(lm_head_t);

    // Rank zero encodes for the group; the host brings every rank the rows.
    var vt = if (rank.worker()) null else try vision.VisionTower.load(ctx, &cfg);
    errdefer if (vt) |*v| v.deinit();

    var mh = try mtp.MtpHead.load(ctx, config.of(ctx.parsed), &cfg, rank);
    errdefer if (mh) |*h| h.deinit();
    if (rank.active()) if (mh) |*h| try h.materialize();
    if (weights_mod.Packer.init()) |found| {
        var packer = found;
        try packer.trunk(&tw);
        if (mh) |*h| try h.pack(&packer);
        packer.report();
    }
    try weights_mod.quantizeDense(&tw, levers.active.int8, s);

    const m = try gpa.create(Model);
    errdefer gpa.destroy(m);
    m.* = .{ .cfg = cfg, .caps = ctx.parsed.caps, .s = s, .w = tw, .rank = rank, .lm_head_t = lm_head_t, .vision = vt, .mtp = mh, .words = levers.active.words() };
    if (mh != null) m.drafter = try draft.Drafter.create(m);
    if (rank.active()) m.pool_before = own_pool.lower();
    return m;
}

fn unload(mp: *anyopaque) callconv(.c) void {
    const m: *Model = @ptrCast(@alignCast(mp));
    const before = m.pool_before;
    m.deinit();
    gpa.destroy(m);
    own_pool.restore(before);
}

pub fn embedIds(sc: *Scope, m: *const Model, ids: Array) !Array {
    if (m.w.embed.s.ctx != null) {
        const y = try gatherQuantizedRows(sc.s, m.w.embed.w, m.w.embed.s, m.w.embed.b, ids, m.w.embed.group_size, m.w.embed.bits, m.w.embed.mode, .{}, .{ .value = m.w.act_dtype, .has_value = true });
        return sc.keep(y);
    }
    return sc.take(m.w.embed.w, ids);
}

/// An affine head's scales and biases in f32: MLX's quantized matmul rounds through their dtype, so bf16 ones
/// cannot give the f32 logits `unemb_logits_in_fp32` asks for, whatever the activation dtype.
pub fn f32HeadScales(tw: *weights_mod.TrunkWeights, s: mlx.mlx_stream) !void {
    if (!tw.lm_head_tied) try f32Scales(&tw.lm_head, s);
}

fn f32Scales(l: *weights_mod.Linear, s: mlx.mlx_stream) !void {
    if (l.s.ctx == null or mlx.mlx_array_dtype(l.s) == .uint8) return;
    inline for (.{ &l.s, &l.b }) |p| if (p.ctx != null) {
        var f = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(f);
        try mlx.check(mlx.mlx_astype(&f, p.*, .float32, s));
        try mlx.check(mlx.mlx_array_eval(f));
        _ = mlx.mlx_array_free(p.*);
        p.* = f;
    };
}

pub fn projectLmHead(sc: *Scope, m: *const Model, hidden_2d: Array) !Array {
    return projectHead(sc, m, hidden_2d, null);
}

fn projectHead(sc: *Scope, m: *const Model, hidden_2d: Array, profile: ProfileHook) !Array {
    if (m.w.lm_head.s.ctx != null) {
        if (profile) |p| p.kernels.head = .quantized;
        const y = try qmatmulBits(hidden_2d, m.w.lm_head.w, m.w.lm_head.s, m.w.lm_head.b, m.w.lm_head.bits, m.w.lm_head.group_size, m.w.lm_head.mode, sc.s);
        const kept = try sc.keep(y);
        return if (m.cfg.unemb_logits_in_fp32 and mlx.mlx_array_dtype(kept) != .float32) sc.astype(kept, .float32) else kept;
    }
    if (m.lm_head_t.ctx == null) {
        if (try packed_row.forward(sc, &m.w.lm_head.pack, hidden_2d, .float32)) |logits| return logits;
        if (levers.active.head == .tiles) if (try packed_row.stored(sc, hidden_2d, m.w.lm_head.w, .float32)) |logits| {
            if (profile) |p| p.kernels.head = .bf16_f32_tiles;
            return logits;
        };
        return kernels.lmHeadBf16F32Profile(sc, hidden_2d, m.w.lm_head.w, profile);
    }
    if (profile) |p| p.kernels.head = .matmul;
    const w_dt = mlx.mlx_array_dtype(m.lm_head_t);
    const h_in = if (mlx.mlx_array_dtype(hidden_2d) == w_dt) hidden_2d else try sc.astype(hidden_2d, w_dt);
    return sc.matmul(h_in, m.lm_head_t);
}

/// Optional per-block intermediate capture for parity tests.
pub const DebugTrace = struct {
    mixer_outs: []Array = &.{},
    ffn_outs: []Array = &.{},
    streams: []Array = &.{},
};

/// The reads before block `bi`: its mixer's, and the shortcut of its experts. Past the last block, the trunk's output.
pub fn readsBefore(m: *const Model, bi: usize) wide.Reads {
    if (bi == m.w.blocks.len) return .{ .{ .ro = &m.w.final_read, .norm = m.w.final_norm }, null };
    const blk = &m.w.blocks[bi];
    return .{ .{ .ro = &blk.attn_conn.readout, .norm = blk.attn_norm }, switch (blk.ffn) {
        .moe => |*w| .{ .ro = &w.shortcut_read, .norm = w.shortcut_norm },
        else => null,
    } };
}

/// The reads after the mixer of block `bi` wrote.
pub fn readsWithin(m: *const Model, bi: usize) wide.Reads {
    const blk = &m.w.blocks[bi];
    return if (blk.ffn == .none) readsBefore(m, bi + 1) else .{ .{ .ro = &blk.ffn_conn.readout, .norm = blk.ffn_norm }, null };
}

/// Share projections across slots, keeping recurrence and attention history private.
pub fn forwardRows(
    sc: *Scope,
    m: *const Model,
    ids: Array,
    ops: *const abi.CacheOps,
    caches: []const abi.Handle,
    positions: []const u32,
    eval_every: u32,
    media: Array,
    media_offset: u32,
    capture_verify: bool,
    trace: ?*DebugTrace,
    profile: ProfileHook,
) !Array {
    const cfg = &m.cfg;
    var emb = try embedIds(sc, m, ids); // [B, T, H]
    if (media.ctx != null) {
        const img_id: u32 = if (cfg.vision) |v| v.image_token_id else return error.MissingVisionConfig;
        const media_3d = blk: {
            const msh = mlx.getShape(media);
            if (msh.len == 2) break :blk try sc.reshape(media, &.{ 1, msh[0], msh[1] });
            break :blk media;
        };
        const spliced = try spliceVisionRows(sc.out(emb), ids, media_3d, img_id, 0, 0, media_offset, sc.s);
        emb = try sc.keep(spliced);
    }
    const rows = mlx.getShape(emb)[1];
    const plain = m.rank.active() and profile == null;
    if (plain and caches.len == 1 and !capture_verify and trace == null and levers.active.halved(rows))
        return halves.forward(sc, m, emb, ops, caches[0], positions[0], eval_every);
    const overlap = plain and levers.active.overlap;
    var streams: wide.Streams = .{ .r = try wide.initStreams(sc, emb, cfg.num_residual_streams, cfg.residual_in_fp32) };
    const eps = cfg.rms_norm_eps;

    var stack_parts: [64]Array = undefined;
    var stack_topk: [64]?Array = undefined;
    const parts = if (caches.len <= stack_parts.len) stack_parts[0..caches.len] else try sc.a.alloc(Array, caches.len);
    defer if (caches.len > stack_parts.len) sc.a.free(parts);
    const topk = if (caches.len <= stack_topk.len) stack_topk[0..caches.len] else try sc.a.alloc(?Array, caches.len);
    defer if (caches.len > stack_topk.len) sc.a.free(topk);
    @memset(topk, null);
    defer for (topk) |idx| {
        if (idx) |st| _ = mlx.mlx_array_free(st);
    };

    for (m.w.blocks, 0..) |*blk, bi| {
        const spec = cfg.blocks[bi];
        const li: u32 = @intCast(bi);

        // 1. Pre-mixer read(s) from R (CRITICAL: Shortcut MoE reads pre-mixer R!).
        const mixer_in = try streams.read(sc, readsBefore(m, bi), 0, eps);
        const shortcut_in: ?Array = if (blk.ffn == .moe) try streams.read(sc, readsBefore(m, bi), 1, eps) else null;

        if (profile) |p| try p.end(.wide, .{ mixer_in, shortcut_in });

        // 2. Mixer (GDP or DSA Sparse MQA).
        var rank = m.rank;
        rank.eager = overlap and blk.ffn == .moe;
        const mixer_out = switch (blk.mixer) {
            .gdp => |*gw| try gdp.forward(sc, cfg, gw, mixer_in, ops, caches, li, capture_verify, parts, rank, profile),
            .dsa => |*dw| try dsa.forward(sc, cfg, spec, dw, mixer_in, ops, caches, li, positions, topk, parts, rank, profile),
        };
        if (trace) |tr| if (bi < tr.mixer_outs.len) {
            tr.mixer_outs[bi] = sc.out(mixer_out);
        };

        if (profile) |p| try p.end(if (blk.mixer == .gdp) .gdp_wo else .dsa_wo, mixer_out);
        // The routed experts read the stream from before the mixer, so they can run while its sum is on the link.
        const early: ?moe.Routed = switch (blk.ffn) {
            .moe => |*mw| if (overlap) try moe.routedUnderSum(sc, cfg, mw, shortcut_in.?, m.rank) else null,
            else => null,
        };

        // 3. Mixer residual write.
        try streams.add(sc, mixer_out, &blk.attn_conn);
        if (profile) |p| try p.end(.wide, streams.r);

        // 4. Optional FFN (Dense or Shortcut Latent MoE).
        switch (blk.ffn) {
            .none => {},
            .dense => |*df| {
                const ffn_in = try streams.read(sc, readsWithin(m, bi), 0, eps);
                if (profile) |p| try p.end(.wide, ffn_in);
                const ffn_out = try moe.forwardDense(sc, df, ffn_in, cfg.activation_tanh_clamp_scale, m.rank, profile);
                if (profile) |p| try p.end(.dense_w2, ffn_out);
                if (trace) |tr| if (bi < tr.ffn_outs.len) {
                    tr.ffn_outs[bi] = sc.out(ffn_out);
                };
                try streams.add(sc, ffn_out, &blk.ffn_conn);
                if (profile) |p| try p.end(.wide, streams.r);
            },
            .moe => |*mw| {
                const ffn_in = try streams.read(sc, readsWithin(m, bi), 0, eps);
                if (profile) |p| try p.end(.wide, ffn_in);
                const ffn_out = try moe.forwardMoeRank(sc, cfg, mw, shortcut_in.?, ffn_in, m.rank, early, profile);
                if (profile) |p| try p.end(.moe_up, ffn_out);
                if (trace) |tr| if (bi < tr.ffn_outs.len) {
                    tr.ffn_outs[bi] = sc.out(ffn_out);
                };
                try streams.add(sc, ffn_out, &blk.ffn_conn);
                if (profile) |p| try p.end(.wide, streams.r);
            },
        }
        if (trace) |tr| if (bi < tr.streams.len) {
            tr.streams[bi] = sc.out(streams.r);
        };

        if (eval_every > 0 and ((bi + 1) % eval_every == 0 or bi + 1 == m.w.blocks.len)) {
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            _ = mlx.mlx_vector_array_append_value(vec, streams.r);
            for (caches) |cache| for (0..bi + 1) |k| {
                const c = ops.state(cache, @intCast(k), .conv);
                if (c.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, .{ .ctx = c.ctx });
                const ss = ops.state(cache, @intCast(k), .ssm);
                if (ss.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, .{ .ctx = ss.ctx });
            };
            try mlx.check(mlx.mlx_eval(vec));
            // Evaluated handles keep their buffers pinned, so the boundary must release them: a
            // chunk's activations stay one block's working set, not the whole model's.
            sc.releaseExcept(&.{streams.r});
        }
    }

    const hidden = try streams.read(sc, readsBefore(m, m.w.blocks.len), 0, eps);
    if (profile) |p| try p.end(.wide, hidden);
    return hidden;
}

fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (m.rank.active()) {
        // Several requests' draft rows come as `.batched_rows`.
        if (f.caches.len > 1 and f.mode == .verify) return Verdict.refuse(.unsupported, "nemochonk tensor: grouped verify unsupported");
    }
    if (!abi.declaresMode(m.caps, f.mode)) return Verdict.refuse(.unsupported, "nemochonk: forward mode not declared");
    if (f.capture_layers.len > 0) return Verdict.refuse(.unsupported, "nemochonk: no layer capture");
    const ops = f.cache_ops orelse return Verdict.refuse(.failed, "nemochonk: cache_ops required");
    const slots = f.caches.len;
    if (slots == 0 or f.rows == 0 or f.positions.len != slots) return Verdict.refuse(.failed, "nemochonk: invalid slot geometry");
    if (slots > 1 and f.media.ctx != null) return Verdict.refuse(.unsupported, "nemochonk: batched media unsupported");
    if (f.ids.ctx == null) {
        const toks = f.tokens.slice();
        if (toks.len != f.rows * slots) return Verdict.refuse(.failed, "nemochonk: tokens are not rows x slots");
        for (toks) |tid| if (tid >= m.cfg.vocab_size) return Verdict.refuse(.failed, "nemochonk: token id past vocabulary");
    }
    const alike = m.agree(f.positions.slice());
    if (!alike.isOk()) return alike;
    runForward(m, f, ops, out, null) catch |e| {
        if (out.logits.ctx != null) {
            _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
            out.logits = .{};
        }
        if (out.hidden.ctx != null) {
            _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
            out.hidden = .{};
        }
        return .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
    };
    return .ok;
}

pub fn runForward(m: *const Model, f: *const abi.Forward, ops: *const abi.CacheOps, out: *abi.ForwardOut, profile: ProfileHook) !void {
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    const rows: c_int = @intCast(f.rows);
    const hidden_dim: c_int = @intCast(m.cfg.hidden_size);
    const slots = f.caches.len;

    const shape = [_]c_int{ @intCast(slots), rows };
    const ids_in = if (f.ids.ctx != null) blk: {
        const dev: Array = .{ .ctx = f.ids.ctx };
        break :blk if (std.mem.eql(c_int, mlx.getShape(dev), &shape)) dev else try sc.reshape(dev, &shape);
    } else try sc.keep(mlx.mlx_array_new_data(f.tokens.slice().ptr, &shape, 2, .uint32));
    // forwardRows' eval boundaries release this scope's items, so the ids hold an
    // out-of-scope handle, freed here.
    const ids = sc.out(ids_in);
    defer _ = mlx.mlx_array_free(ids);
    const media: Array = if (slots == 1) .{ .ctx = f.media.ctx } else .{};
    // The engine sends grouped verification as a multi-row batched forward.
    const capture = f.mode == .verify or (f.mode == .batched_rows and rows > 1);
    const hidden = try forwardRows(&sc, m, ids, ops, f.caches.slice(), f.positions.slice(), f.eval_every, media, f.media_offset, capture, null, profile);
    // Rows somebody may reject never enter the head's history.
    if (m.drafter) |d| if (!capture) try d.follow(&sc, m, f, ids, hidden);
    if (f.logits != .none) {
        const selected = if (f.logits == .last_row and rows > 1) try sc.slice(hidden, 1, rows - 1, rows) else hidden;
        const local = try projectHead(&sc, m, try sc.reshape(selected, &.{ -1, hidden_dim }), profile);
        out.logits = .{ .ctx = sc.out(try m.rank.gather(&sc, local)).ctx };
    }
    if (f.want_hidden or (m.rank.worker() and f.logits == .none)) out.hidden = .{ .ctx = sc.out(hidden).ctx };
}

/// Tiny synthetic consolidated NemoChonk pack for the plugin conformance suite:
/// `hybrid_layer_pattern = "M-*E"` (2 blocks: GDP + Dense, DSA(full) + Shortcut Latent MoE with dense experts).
pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    return fixtureReps(a, 1);
}

/// The conformance pack's pattern repeated `reps` times: a deep stack makes the blocks a forward
/// pins between its eval boundaries dominate that forward's peak.
pub fn fixtureReps(a: std.mem.Allocator, reps: u32) !sdk.fixture.Fixture {
    return fixtureWith(a, reps, .{});
}

pub const FixtureOptions = struct {
    dtype: sdk.tensors.Dtype = .F32,
    hidden: u32 = 64,
    tied: bool = false,
    intermediate: u32 = 128,
    moe_intermediate: u32 = 32,
    latent: u32 = 32,
    mxfp4_experts: bool = false,
    shared: bool = true,
    heads: u32 = 2,
    head_dim: u32 = 32,
    gdp_heads: u32 = 2,
    gdp_qk_dim: u32 = 32,
    gdp_v_dim: u32 = 16,
    topk: u32 = 4,
    exact_sums: bool = false,
    reps: u32 = 1,
    /// Every repetition past the first reads the first's top-k indices, as Flash's shared layers do.
    share_indexer: bool = false,
    index_heads: u32 = 2,
    index_dim: u32 = 32,
    /// A consolidated MTP head (`fixture_mtp_config`, `addFixtureMtp`).
    mtp: bool = false,
};

pub fn fixtureWith(a: std.mem.Allocator, reps: u32, opts: FixtureOptions) !sdk.fixture.Fixture {
    const t = try fixtureTensorsReps(a, reps, opts);
    return .{ .files = try a.dupe(sdk.fixture.File, &.{
        .{ .name = "config.json", .bytes = try fixtureConfigWith(a, reps, opts) },
        .{ .name = "model.safetensors", .bytes = try t.bytes() },
        .{ .name = config.marker, .bytes = "{}" },
    }) };
}

/// The conformance pack's tensors, in Mistral's consolidated layout.
pub fn fixtureTensors(a: std.mem.Allocator) !sdk.tensors.Tensors {
    return fixtureTensorsReps(a, 1, .{});
}

pub fn fixtureTensorsReps(a: std.mem.Allocator, reps: u32, opts: FixtureOptions) !sdk.tensors.Tensors {
    const dt = opts.dtype;
    const V = 64;
    const H = opts.hidden;
    const INTER = opts.intermediate;
    const N_HEADS = opts.heads;
    const HD = opts.head_dim;
    const GDP_H = opts.gdp_heads;
    const GDP_DK = opts.gdp_qk_dim;
    const GDP_DV = opts.gdp_v_dim;
    const KHH = 3;
    const CONV_W = 4;
    const IDX_H = opts.index_heads;
    const IDX_D = opts.index_dim;
    const E = 4;
    const MOE_INTER = opts.moe_intermediate;
    const LATENT = opts.latent;
    const S = 3;

    var t = sdk.tensors.Tensors.init(a, 41);
    try t.rand("tok_embeddings.weight", .{}, &.{ V, H }, dt, 0.4);
    if (!opts.tied) try t.rand("output.weight", .{}, &.{ V, H }, dt, 0.2);
    try t.fill("norm.weight", .{}, &.{H}, dt, 1.0);
    try t.fill("wide_residual_readout.read_logit", .{}, &.{S}, dt, 0.0);

    for (0..reps) |r| {
        // Per repetition: sublayer +0 = M (GDP), +1 = - (Dense FFN), +2 = * (DSA full) with
        // +3 = E (Shortcut Latent MoE) co-located under layers.(+2.*).
        const li_gdp: u32 = @intCast(4 * r);
        const li_ffn = li_gdp + 1;
        const li_dsa = li_gdp + 2;
        try t.fill("layers.{d}.attention_norm.weight", .{li_gdp}, &.{H}, dt, 1.0);
        try t.fill("layers.{d}.attention_connection.reader.read_logit", .{li_gdp}, &.{S}, dt, 0.0);
        try t.fill("layers.{d}.attention_connection.writer.write_logit", .{li_gdp}, &.{S}, dt, 0.0);
        try t.fill("layers.{d}.attention_connection.writer.discount.retention_logit", .{li_gdp}, &.{S}, dt, 1.0);
        try t.rand("layers.{d}.attention.wq.weight", .{li_gdp}, &.{ GDP_H * GDP_DK, H }, dt, 0.1);
        try t.rand("layers.{d}.attention.wk.weight", .{li_gdp}, &.{ GDP_H * KHH * GDP_DK, H }, dt, 0.1);
        try t.rand("layers.{d}.attention.wv.weight", .{li_gdp}, &.{ GDP_H * KHH * GDP_DV, H }, dt, 0.1);
        try t.rand("layers.{d}.attention.wo_gate.weight", .{li_gdp}, &.{ GDP_H * GDP_DV, H }, dt, 0.1);
        try t.rand("layers.{d}.attention.wo.weight", .{li_gdp}, &.{ H, GDP_H * GDP_DV }, dt, 0.1);
        try t.rand("layers.{d}.attention.w_decay.weight", .{li_gdp}, &.{ GDP_H, H }, dt, 0.1);
        try t.rand("layers.{d}.attention.w_beta.weight", .{li_gdp}, &.{ GDP_H * KHH, H }, dt, 0.1);
        try t.rand("layers.{d}.attention.q_conv1d.weight", .{li_gdp}, &.{ GDP_H * GDP_DK, CONV_W }, dt, 0.2);
        try t.rand("layers.{d}.attention.k_conv1d.weight", .{li_gdp}, &.{ GDP_H * KHH * GDP_DK, CONV_W }, dt, 0.2);
        try t.rand("layers.{d}.attention.v_conv1d.weight", .{li_gdp}, &.{ GDP_H * KHH * GDP_DV, CONV_W }, dt, 0.2);
        try t.fill("layers.{d}.attention.decay.A_log", .{li_gdp}, &.{GDP_H}, dt, -1.0);
        try t.fill("layers.{d}.attention.decay.dt_bias", .{li_gdp}, &.{GDP_H}, dt, 0.5);
        try t.fill("layers.{d}.attention.o_norm.weight", .{li_gdp}, &.{GDP_H * GDP_DV}, dt, 1.0);

        try t.fill("layers.{d}.ffn_norm.weight", .{li_ffn}, &.{H}, dt, 1.0);
        try t.fill("layers.{d}.ffn_connection.reader.read_logit", .{li_ffn}, &.{S}, dt, 0.0);
        try t.fill("layers.{d}.ffn_connection.writer.write_logit", .{li_ffn}, &.{S}, dt, 0.0);
        try t.fill("layers.{d}.ffn_connection.writer.discount.retention_logit", .{li_ffn}, &.{S}, dt, 1.0);
        try t.rand("layers.{d}.ffn.ffn.w1.weight", .{li_ffn}, &.{ INTER, H }, dt, 0.1);
        try t.rand("layers.{d}.ffn.ffn.w2.weight", .{li_ffn}, &.{ H, INTER }, dt, 0.1);

        try t.fill("layers.{d}.attention_norm.weight", .{li_dsa}, &.{H}, dt, 1.0);
        try t.fill("layers.{d}.attention_connection.reader.read_logit", .{li_dsa}, &.{S}, dt, 0.0);
        try t.fill("layers.{d}.attention_connection.writer.write_logit", .{li_dsa}, &.{S}, dt, 0.0);
        try t.fill("layers.{d}.attention_connection.writer.discount.retention_logit", .{li_dsa}, &.{S}, dt, 1.0);
        try t.rand("layers.{d}.attention.wq.weight", .{li_dsa}, &.{ N_HEADS * HD, H }, dt, 0.1);
        try t.rand("layers.{d}.attention.wk.weight", .{li_dsa}, &.{ HD, H }, dt, 0.1);
        try t.rand("layers.{d}.attention.wv.weight", .{li_dsa}, &.{ HD, H }, dt, 0.1);
        try t.rand("layers.{d}.attention.wo.weight", .{li_dsa}, &.{ H, N_HEADS * HD }, dt, 0.1);
        try t.fill("layers.{d}.attention.indexer.q_input_norm.weight", .{li_dsa}, &.{H}, dt, 1.0);
        try t.fill("layers.{d}.attention.indexer.q_input_norm.bias", .{li_dsa}, &.{H}, dt, 0.0);
        try t.rand("layers.{d}.attention.indexer.wq_b.weight", .{li_dsa}, &.{ IDX_H * IDX_D, H }, dt, 0.1);
        try t.rand("layers.{d}.attention.indexer.wk.weight", .{li_dsa}, &.{ IDX_D, H }, dt, 0.1);
        try t.fill("layers.{d}.attention.indexer.k_norm.weight", .{li_dsa}, &.{IDX_D}, dt, 1.0);
        try t.fill("layers.{d}.attention.indexer.k_norm.bias", .{li_dsa}, &.{IDX_D}, dt, 0.0);
        try t.rand("layers.{d}.attention.indexer.weights_proj.weight", .{li_dsa}, &.{ IDX_H, H }, dt, 0.1);

        try t.fill("layers.{d}.ffn_norm.weight", .{li_dsa}, &.{H}, dt, 1.0);
        try t.fill("layers.{d}.ffn_connection.reader.read_logit", .{li_dsa}, &.{S}, dt, 0.0);
        try t.fill("layers.{d}.ffn_connection.writer.write_logit", .{li_dsa}, &.{S}, dt, 0.0);
        try t.fill("layers.{d}.ffn_connection.writer.discount.retention_logit", .{li_dsa}, &.{S}, dt, 1.0);
        try t.fill("layers.{d}.shortcut_moe_pre_norm.weight", .{li_dsa}, &.{H}, dt, 1.0);
        try t.fill("layers.{d}.shortcut_moe_reader.read_logit", .{li_dsa}, &.{S}, dt, 0.0);
        try t.rand("layers.{d}.gate.weight", .{li_dsa}, &.{ E, H }, dt, 0.2);
        try t.fill("layers.{d}.router_biases", .{li_dsa}, &.{E}, dt, 0.0);
        try t.rand("layers.{d}.routed_expert_down_proj.weight", .{li_dsa}, &.{ LATENT, H }, dt, 0.1);
        try t.fill("layers.{d}.routed_expert_norm.weight", .{li_dsa}, &.{LATENT}, dt, 1.0);
        try t.rand("layers.{d}.routed_expert_up_proj.weight", .{li_dsa}, &.{ H, LATENT }, dt, 0.1);
        if (opts.shared) {
            try t.rand("layers.{d}.shared_experts.w1.weight", .{li_dsa}, &.{ MOE_INTER, H }, dt, 0.1);
            try t.rand("layers.{d}.shared_experts.w2.weight", .{li_dsa}, &.{ H, MOE_INTER }, dt, 0.1);
        }
        for (0..E) |e| {
            if (opts.mxfp4_experts) {
                for ([_]u32{ MOE_INTER, LATENT }, [_]u32{ LATENT, MOE_INTER }, 1..) |out, in, j| {
                    const data = try a.alloc(u8, out * in / 2);
                    t.prng.random().bytes(data);
                    const scales = try a.alloc(u8, out * in / 32);
                    @memset(scales, 122); // E8M0 2^-5
                    try t.put("layers.{d}.experts.{d}.w{d}.weight", .{ li_dsa, e, j }, .U8, &.{ out, in / 2 }, data);
                    try t.put("layers.{d}.experts.{d}.w{d}.weight_scale", .{ li_dsa, e, j }, .U8, &.{ out, in / 32 }, scales);
                }
                continue;
            }
            try t.rand("layers.{d}.experts.{d}.w1.weight", .{ li_dsa, e }, &.{ MOE_INTER, LATENT }, dt, 0.1);
            try t.rand("layers.{d}.experts.{d}.w2.weight", .{ li_dsa, e }, &.{ LATENT, MOE_INTER }, dt, 0.1);
        }
    }

    if (opts.mtp) try addFixtureMtp(&t, opts);
    // Narrowing a projection can change its dot-product order, even for the vocabulary head.
    // Keep one term per row in every split or fused projection, with the same lane map across experts.
    if (opts.exact_sums and opts.dtype == .F32) for (t.list.items) |*e| {
        if (e.shape.len != 2 or std.mem.endsWith(u8, e.name, "conv1d.weight")) continue;
        if (std.mem.indexOf(u8, e.name, ".attention.") == null and !std.mem.endsWith(u8, e.name, ".w1.weight") and
            !std.mem.endsWith(u8, e.name, ".w2.weight") and !std.mem.eql(u8, e.name, "output.weight")) continue;
        const cols = e.shape[1];
        const values = try a.alloc(f32, e.shape[0] * cols);
        @memset(values, 0);
        for (0..e.shape[0]) |i| {
            const j = i * cols + (i * 13 + 7) % cols;
            values[j] = std.mem.bytesAsSlice(f32, e.bytes)[j];
        }
        e.bytes = std.mem.sliceAsBytes(values);
    };
    return t;
}

/// The fixture config with `hybrid_layer_pattern = "M-*E"` and its indexer sharing repeated
/// `reps` times (`n_layers = 4 * reps`).
pub fn fixtureConfig(a: std.mem.Allocator, reps: u32) ![]const u8 {
    return fixtureConfigWith(a, reps, .{});
}

pub const fixture_mtp_config =
    \\{"mtp":{"n_layers":1,"depth":3,"norm_strategy":"megatron","is_moe":true,"shortcut_moe":true,"nope":"nope",
    \\"dsa":{"topk":4,"n_heads":2,"head_dim":32,"norm_eps":1e-6,"sharing":null}},
;

/// The MTP layer's tensors, consolidated name -> mlx-lm name (experts aside).
pub const fixture_mtp_names = .{
    .{ "attention_norm.weight", "input_layernorm.weight" },
    .{ "attention.wq.weight", "self_attn.q_proj.weight" },
    .{ "attention.wk.weight", "self_attn.k_proj.weight" },
    .{ "attention.wv.weight", "self_attn.v_proj.weight" },
    .{ "attention.wo.weight", "self_attn.o_proj.weight" },
    .{ "attention.indexer.q_input_norm.weight", "self_attn.indexer.q_input_norm.weight" },
    .{ "attention.indexer.q_input_norm.bias", "self_attn.indexer.q_input_norm.bias" },
    .{ "attention.indexer.k_norm.weight", "self_attn.indexer.k_norm.weight" },
    .{ "attention.indexer.k_norm.bias", "self_attn.indexer.k_norm.bias" },
    .{ "attention.indexer.wq_b.weight", "self_attn.indexer.wq_b.weight" },
    .{ "attention.indexer.wk.weight", "self_attn.indexer.wk.weight" },
    .{ "attention.indexer.weights_proj.weight", "self_attn.indexer.weights_proj.weight" },
    .{ "ffn_norm.weight", "post_attention_layernorm.weight" },
    .{ "shortcut_moe_pre_norm.weight", "shortcut_pre_norm.weight" },
    .{ "gate.weight", "mlp.gate.weight" },
    .{ "router_biases", "mlp.router_biases" },
    .{ "routed_expert_down_proj.weight", "mlp.routed_expert_down_proj.weight" },
    .{ "routed_expert_norm.weight", "mlp.routed_expert_norm.weight" },
    .{ "routed_expert_up_proj.weight", "mlp.routed_expert_up_proj.weight" },
    .{ "shared_experts.w1.weight", "mlp.shared_experts.w1.weight" },
    .{ "shared_experts.w2.weight", "mlp.shared_experts.w2.weight" },
};

/// A consolidated MTP head: its layer reuses block 2's weights, its projection and norms are its own.
pub fn addFixtureMtp(t: *sdk.tensors.Tensors, opts: FixtureOptions) !void {
    const H = opts.hidden;
    try t.rand("mtp_linear.weight", .{}, &.{ H, 2 * H }, .F32, 0.1);
    try t.rand("mtp_norm_e.weight", .{}, &.{H}, .F32, 0.3);
    try t.rand("mtp_norm_h.weight", .{}, &.{H}, .F32, 0.3);
    try t.rand("mtp_norm.weight", .{}, &.{H}, .F32, 0.3);
    inline for (fixture_mtp_names) |n| if (opts.shared or !std.mem.startsWith(u8, n[0], "shared_"))
        try t.alias("mtp_layers.0." ++ n[0], .{}, "layers.2." ++ n[0]);
    for (0..4) |e| inline for (.{ "w1", "w2" }) |p| inline for (.{ "weight", "weight_scale" }) |leaf| {
        var src_buf: [64]u8 = undefined;
        const src = try std.fmt.bufPrint(&src_buf, "layers.2.experts.{d}." ++ p ++ "." ++ leaf, .{e});
        if (opts.mxfp4_experts or comptime std.mem.eql(u8, leaf, "weight")) try t.alias("mtp_layers.0.experts.{d}." ++ p ++ "." ++ leaf, .{e}, src);
    };
}

fn fixtureConfigWith(a: std.mem.Allocator, reps: u32, opts: FixtureOptions) ![]const u8 {
    if (opts.mtp) {
        var trunk = opts;
        trunk.mtp = false;
        return std.mem.concat(a, u8, &.{ fixture_mtp_config, (try fixtureConfigWith(a, reps, trunk))[1..] });
    }
    var pattern: std.ArrayList(u8) = .empty;
    defer pattern.deinit(a);
    var sharing: std.ArrayList(u8) = .empty;
    defer sharing.deinit(a);
    for (0..reps) |r| {
        try pattern.appendSlice(a, "M-*E");
        if (r != 0) try sharing.append(a, ',');
        try sharing.appendSlice(a, if (r != 0 and opts.share_indexer) "off,off,shared,off" else "off,off,full,off");
    }
    return std.fmt.allocPrint(a,
        \\{{"model_type":"mistral_large5","dim":{d},"hidden_dim":{d},"n_layers":{d},"vocab_size":64,
        \\"n_heads":{d},"n_kv_heads":1,"head_dim":{d},"norm_eps":1e-5,"max_position_embeddings":4096,
        \\"tied_embeddings":{},"nope":"nope","layer_naming_convention":"megatron","ffn_type":"squared_relu",
        \\"squared_relu_tanh_clamp_scale":16.0,"unemb_logits_in_fp32":true,"hybrid_layer_pattern":"{s}",
        \\"gdp":{{"n_qk_heads":{d},"n_v_heads":{d},"qk_head_dim":{d},"v_head_dim":{d},"conv_kernel_size":4,"num_householder":3,"output_gate":"mamba2","decay":{{"activation":"softplus","lower_bound":null}}}},
        \\"dsa":{{"topk":{d},"n_heads":{d},"head_dim":{d},"norm_eps":1e-6,"sharing":"{s}"}},
        \\"moe":{{"num_experts":4,"num_experts_per_tok":2,"expert_hidden_dim":{d},"expert_latent_dim":{d},"num_shared_experts":{d},"routed_scale":3.16,"renorm_strategy":"NORMALIZED_SIGMOID","use_load_balancing_bias":true,"router_bias_space":"score","shortcut_moe_pos1":true,"expert_latent_rms_norm":true}},
        \\"residual":{{"wide_residual":{{"num_residuals":3,"retention":{{"max_forget":0.1}}}}}}}}
    , .{ opts.hidden, opts.intermediate, 4 * reps, opts.heads, opts.head_dim, opts.tied, pattern.items, opts.gdp_heads, opts.gdp_heads, opts.gdp_qk_dim, opts.gdp_v_dim, opts.topk, opts.index_heads, opts.index_dim, sharing.items, opts.moe_intermediate, opts.latent, @intFromBool(opts.shared) });
}

// ── tests ──

test {
    _ = config;
    _ = weights_mod;
    _ = kernels;
    _ = levers;
    _ = @import("src/prompt_kernels.zig");
    _ = @import("src/decode_rows.zig");
    _ = Rank;
    _ = draft;
    _ = @import("src/draft_test.zig");
    _ = @import("src/contract.zig");
    _ = @import("src/gdp_test.zig");
    _ = @import("src/proof_test.zig");
    _ = own_pool;
}

test "nemochonk_tp: the library, the package and plugin.json name one version" {
    const said = try std.json.parseFromSlice(struct { version: []const u8 }, std.testing.allocator, @embedFile("plugin.json"), .{ .ignore_unknown_fields = true });
    defer said.deinit();
    try std.testing.expectEqualStrings(said.value.version, version);
    try std.testing.expect(std.mem.indexOf(u8, @embedFile("build.zig.zon"), "    .version = \"" ++ version ++ "\",") != null);
}

test "nemochonk_tp passes what `mlx-serve plugin check` runs" {
    try @import("mlx_serve").testing.conformance.expectPlugin(@This());
}

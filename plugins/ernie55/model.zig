//! ERNIE 5.5 Flash Preview as one MLX model: the 43-layer trunk (mHC around every attention and FFN), the
//! multimax head, and the loader that maps the pack's tensor names onto these modules.

const std = @import("std");
const c = @import("mlx_c");
const ops = @import("ops.zig");
const hc = @import("hc.zig");
const rope_mod = @import("rope.zig");
const weights = @import("weights.zig");
const attn = @import("attn.zig");
const dsa = @import("dsa.zig");
const moe = @import("moe.zig");
const state = @import("state.zig");
const dspark_mod = @import("dspark.zig");
const config_mod = @import("config.zig");
const A = c.mlx_array;

const gpa = std.heap.c_allocator;

/// The engine's widest batch group (`MAX_BATCH_ROWS`): a batched forward's slot count is at most this.
pub const max_group: usize = 32;

/// A batched forward's shape: `n` slots, slot-major rows (slot k's rows follow slot k-1's).
pub const Batch = struct {
    /// Rows per slot when `counts` is empty.
    rows: c_int,
    /// Per-slot row counts (a ragged group, e.g. a joint prefill); empty = `rows` for every slot.
    counts: []const u32 = &.{},
    /// Each slot's absolute start position (one per slot).
    offsets: []const u32,
    /// Each slot's incremental state (one per slot; null keeps none).
    states: []?*state.State,

    /// Slot `k`'s row count.
    pub fn count(self: *const Batch, k: usize) c_int {
        return if (self.counts.len > k) @intCast(self.counts[k]) else self.rows;
    }
    /// Where slot `k`'s rows start in the concatenated row axis.
    pub fn start(self: *const Batch, k: usize) c_int {
        var s: c_int = 0;
        for (0..k) |i| s += self.count(i);
        return s;
    }
    /// Every slot's rows together.
    pub fn total(self: *const Batch) c_int {
        var s: c_int = 0;
        for (0..self.offsets.len) |i| s += self.count(i);
        return s;
    }
};

pub const Layer = struct {
    is_dsa: bool,
    /// The trunk RMSNorm eps for this model's layers.
    eps: f32,
    attn_norm: A,
    ffn_norm: A,
    attn_hc: hc.HyperConnection,
    ffn_hc: hc.HyperConnection,
    attention: union(enum) { hca: attn.Hca, dsa: dsa.Dsa },
    ffn: union(enum) { dense: moe.DenseMlp, latent: moe.LatentMoe },

    pub fn forward(
        self: *const Layer,
        g: *ops.Graph,
        h0: A,
        offset: c_int,
        hca_mask: ?A,
        dsa_mask: ?A,
        hca_st: ?*state.HcaState,
        dsa_st: ?*state.DsaState,
    ) !A {
        const ap = try self.attn_hc.pre(g, h0);
        const an = try g.fastRmsNorm(ap.collapsed, self.attn_norm, self.eps);
        const ao = switch (self.attention) {
            .hca => |*a| try a.forward(g, an, offset, hca_mask, hca_st),
            .dsa => |*a| try a.forward(g, an, offset, dsa_mask, dsa_st),
        };
        const h1 = try self.attn_hc.expand(g, ao, h0, ap.post, ap.comb);
        const fp = try self.ffn_hc.pre(g, h1);
        const fn_ = try g.fastRmsNorm(fp.collapsed, self.ffn_norm, self.eps);
        const fo = switch (self.ffn) {
            .dense => |*f| try f.call(g, fn_),
            .latent => |*f| try f.forward(g, fn_),
        };
        return self.ffn_hc.expand(g, fo, h1, fp.post, fp.comb);
    }

    /// The batched forward: only attention is segmented per slot (over that slot's own state at
    /// its own offset); every projection, hyper-connection and the FFN run once over all rows.
    /// `hca_masks` / `dsa_masks` are per slot, for a block forwarding several rows.
    pub fn forwardBatch(self: *const Layer, g: *ops.Graph, h0: A, b: Batch, li: usize, hca_masks: []?A, dsa_masks: []?A) !A {
        const ap = try self.attn_hc.pre(g, h0);
        const an = try g.fastRmsNorm(ap.collapsed, self.attn_norm, self.eps);
        const n = b.offsets.len;
        var ao: A = undefined;
        switch (self.attention) {
            .hca => |*a| {
                // The projections run once over every lane's rows; only the stateful core is per slot.
                const lat = try a.latent(g, an);
                var raws: [max_group]A = undefined;
                for (b.offsets, 0..) |off, k| {
                    const start = b.start(k);
                    const st = b.states[k];
                    const hca_st: ?*state.HcaState = if (st) |s| &s.layers[li].hca else null;
                    const hca_m: ?A = if (hca_masks.len > k) hca_masks[k] else null;
                    raws[k] = try a.forwardAttention(g, try lat.rows(g, start, b.count(k)), @intCast(off), hca_m, hca_st);
                }
                var raw = raws[0];
                for (raws[1..n]) |part| raw = try g.concatenateAxis(&.{ raw, part }, 2);
                const mixed = try a.outMix(g, raw);
                // The inverse RoPE is the output path's one per-slot step (it follows each offset).
                const ms = ops.shape(mixed);
                var roped_parts: [max_group]A = undefined;
                for (b.offsets, 0..) |off, k| {
                    const start = b.start(k);
                    const mixed_k = try g.slice(mixed, &.{ 0, 0, start, 0 }, &.{ ms[0], ms[1], start + b.count(k), ms[3] }, &.{ 1, 1, 1, 1 });
                    roped_parts[k] = try a.outRope(g, mixed_k, @intCast(off));
                }
                var roped = roped_parts[0];
                for (roped_parts[1..n]) |part| roped = try g.concatenateAxis(&.{ roped, part }, 2);
                ao = try a.outProj(g, roped, lat.qr);
            },
            .dsa => |*a| {
                const lat = try a.latent(g, an);
                var raws: [max_group]A = undefined;
                for (b.offsets, 0..) |off, k| {
                    const start = b.start(k);
                    const st = b.states[k];
                    const dsa_st: ?*state.DsaState = if (st) |s| &s.layers[li].dsa else null;
                    const dsa_m: ?A = if (dsa_masks.len > k) dsa_masks[k] else null;
                    raws[k] = try a.forwardAttention(g, try lat.rows(g, start, b.count(k)), @intCast(off), dsa_m, dsa_st);
                }
                var raw = raws[0];
                for (raws[1..n]) |part| raw = try g.concatenateAxis(&.{ raw, part }, 2);
                ao = try a.output(g, raw, lat.gate);
            },
        }
        const h1 = try self.attn_hc.expand(g, ao, h0, ap.post, ap.comb);
        const fp = try self.ffn_hc.pre(g, h1);
        const fn_ = try g.fastRmsNorm(fp.collapsed, self.ffn_norm, self.eps);
        const fo = switch (self.ffn) {
            .dense => |*f| try f.call(g, fn_),
            .latent => |*f| try f.forward(g, fn_),
        };
        return self.ffn_hc.expand(g, fo, h1, fp.post, fp.comb);
    }
};

pub const Model = struct {
    cfg: config_mod.Config,
    stream: c.mlx_stream,
    embed: A,
    norm: A,
    hc_head: hc.Head,
    lm_head: A,
    /// `lm_head` transposed once at load, in BF16: the trunk head runs at half the F32
    /// traffic with exact top-k rescoring (`headLogits`), and the DSpark draft head reads the
    /// same cache (drafts are trunk-verified, so BF16 there is free).
    lm_head_t16: A,
    multimax_ranges: A,
    multimax_ts: A,
    uses_multimax: bool,
    /// The HCA layers' shared shape, for the one per-forward attention mask.
    hca_window: c_int,
    hca_ratio: c_int,
    layers: []Layer,
    /// Trunk layers whose hc-stream mean feeds the draft head, and the head itself.
    tap_layers: []const u32,
    dspark: ?dspark_mod.Dspark,

    pub fn forward(self: *const Model, g: *ops.Graph, ids: A, offset: c_int) !A {
        return self.run(g, ids, offset, null, null, true, null, null);
    }

    /// Stops after layer `stop` (its stream output), for parity against a reference dump. With `st` the
    /// attention layers append to and read from the incremental state: a prompt capture and a one-row
    /// decode step are the same code at different lengths.
    pub fn run(self: *const Model, g: *ops.Graph, ids: A, offset: c_int, stop: ?u32, st: ?*state.State, head: bool, hidden_out: ?*A, taps_out: ?*A) !A {
        var h = try g.takeAxis(self.embed, ids, 0);
        const hs = ops.shape(h);
        const b: c_int = hs[0];
        const l: c_int = hs[1];
        const hid: c_int = hs[2];
        const hcm: c_int = @intCast(self.cfg.hc_mult);
        h = try g.expandDims(h, 2);
        h = try g.op(c.mlx_broadcast_to, .{ h, &[_]c_int{ b, l, hcm, hid }, 4 });
        h = try g.op(c.mlx_contiguous, .{ h, true });
        var hca_mask: ?A = null;
        var dsa_mask: ?A = null;
        if (l > 1) {
            dsa_mask = try dsa.causalMask(g, l, offset);
            if (self.hca_ratio > 0) {
                const local_len = @min(offset, self.hca_window - 1) + l;
                const pool_n: c_int = @divTrunc(offset + l, self.hca_ratio);
                hca_mask = try g.additiveMask(try attn.Hca.buildMask(&self.firstHca(), g, l, local_len, pool_n, offset), c.MLX_BFLOAT16);
            }
        }
        var tap_vals: [16]A = undefined;
        for (self.layers, 0..) |*layer, i| {
            const hca_st: ?*state.HcaState = if (st) |s| &s.layers[i].hca else null;
            const dsa_st: ?*state.DsaState = if (st) |s| &s.layers[i].dsa else null;
            h = try layer.forward(g, h, offset, hca_mask, dsa_mask, hca_st, dsa_st);
            if (taps_out != null) {
                for (self.tap_layers, 0..) |tl, ti| {
                    if (tl == i) tap_vals[ti] = try g.meanAxis(h, 2, false);
                }
            }
            if (stop) |s| {
                if (i == s) return h;
            }
        }
        if (taps_out) |tp| {
            var taps: A = tap_vals[0];
            for (tap_vals[1..self.tap_layers.len]) |t| taps = try g.concatenateAxis(&.{ taps, t }, 2);
            tp.* = taps;
        }
        if (!head) return h;
        h = try hc.Head.call(g, &self.hc_head, h);
        h = try g.fastRmsNorm(h, self.norm, self.cfg.rms_norm_eps);
        if (hidden_out) |hp| hp.* = h;
        var logits = try self.headLogits(g, h);
        if (self.uses_multimax) logits = try g.multimax(logits, self.multimax_ranges, self.multimax_ts);
        return logits;
    }

    /// The batched trunk: `ids` is `[n, rows]` slot-major and `b` names each slot's offset and
    /// state. Every projection, hyper-connection, FFN and the head run once over all rows; only
    /// attention is segmented per slot, over that slot's own state at its own offset.
    pub fn runBatch(self: *const Model, g: *ops.Graph, ids: A, b: Batch, head: bool, hidden_out: ?*A, taps_out: ?*A) !A {
        var h = try g.takeAxis(self.embed, ids, 0); // [n, rows, hid]
        const hs = ops.shape(h);
        const hid: c_int = hs[2];
        const total: c_int = b.total();
        h = try g.reshape(h, &.{ 1, total, hid });
        const hcm: c_int = @intCast(self.cfg.hc_mult);
        h = try g.expandDims(h, 2);
        h = try g.op(c.mlx_broadcast_to, .{ h, &[_]c_int{ 1, total, hcm, hid }, 4 });
        h = try g.op(c.mlx_contiguous, .{ h, true });
        // Per-slot masks when a slot forwards several rows (a verify block): each slot's rows
        // are consecutive at its own offset.
        const n: usize = b.offsets.len;
        var hca_masks: []?A = &.{};
        var dsa_masks: []?A = &.{};
        defer gpa.free(hca_masks);
        defer gpa.free(dsa_masks);
        var wide = false;
        for (0..n) |k| wide = wide or b.count(k) > 1;
        if (wide) {
            hca_masks = try gpa.alloc(?A, n);
            dsa_masks = try gpa.alloc(?A, n);
            const fh = self.firstHca();
            for (b.offsets, 0..) |off, k| {
                const off_c: c_int = @intCast(off);
                const nrows = b.count(k);
                // One row reads every cached key: no mask, as a solo step.
                dsa_masks[k] = if (nrows > 1) try dsa.causalMask(g, nrows, off_c) else null;
                hca_masks[k] = null;
                if (nrows > 1 and self.hca_ratio > 0) {
                    const local_len = @min(off_c, self.hca_window - 1) + nrows;
                    const pool_n: c_int = @divTrunc(off_c + nrows, self.hca_ratio);
                    hca_masks[k] = try g.additiveMask(try attn.Hca.buildMask(&fh, g, nrows, local_len, pool_n, off_c), c.MLX_BFLOAT16);
                }
            }
        }
        var tap_vals: [16]A = undefined;
        for (self.layers, 0..) |*layer, i| {
            h = try layer.forwardBatch(g, h, b, i, hca_masks, dsa_masks);
            if (taps_out != null) {
                for (self.tap_layers, 0..) |tl, ti| {
                    if (tl == i) tap_vals[ti] = try g.meanAxis(h, 2, false);
                }
            }
        }
        if (taps_out) |tp| {
            var taps: A = tap_vals[0];
            for (tap_vals[1..self.tap_layers.len]) |t| taps = try g.concatenateAxis(&.{ taps, t }, 2);
            tp.* = taps;
        }
        if (!head) return h;
        h = try hc.Head.call(g, &self.hc_head, h);
        h = try g.fastRmsNorm(h, self.norm, self.cfg.rms_norm_eps);
        if (hidden_out) |hp| hp.* = h;
        var logits = try self.headLogits(g, h);
        if (self.uses_multimax) logits = try g.multimax(logits, self.multimax_ranges, self.multimax_ts);
        return logits;
    }

    /// Head logits at BF16 traffic with exact top-k rescoring: the [hidden, vocab] read runs
    /// in BF16 (half the bytes of the F32 cache), then each row's top-64 candidates are
    /// recomputed in F32 from the original head rows and scattered back. Greedy argmax is
    /// exact whenever the winner is in the BF16 top-64; sampled draws see BF16-level noise
    /// outside the candidates. Measured: +3.8% decode for plain BF16 (which flipped tokens
    /// on prose); the rescore costs ~0.5% of that to restore the exact winners.
    fn headLogits(self: *const Model, g: *ops.Graph, h: A) !A {
        const hs = ops.shape(h);
        const rows: c_int = hs[0] * hs[1];
        const vocab: c_int = ops.shape(self.lm_head)[0];
        const logits = try g.astype(try g.matmul(try g.astype(h, c.MLX_BFLOAT16), self.lm_head_t16), c.MLX_FLOAT32);
        if (rows == 0 or vocab == 0) return logits;
        const topk: c_int = @min(64, vocab);
        const neg = try g.negative(logits);
        const part = try g.argpartitionAxis(neg, topk - 1, -1);
        const idx = try g.slice(part, &.{ 0, 0, 0 }, &.{ hs[0], hs[1], topk }, &.{ 1, 1, 1 }); // [1, rows, topk]
        const idx_flat = try g.reshape(idx, &.{ rows * topk });
        const w = try g.reshape(try g.astype(try g.takeAxis(self.lm_head, idx_flat, 0), c.MLX_FLOAT32), &.{ rows, topk, hs[2] });
        const hf = try g.reshape(try g.astype(h, c.MLX_FLOAT32), &.{ rows, hs[2] });
        const exact = try g.einsum("lh,lkh->lk", &.{ hf, w }); // [rows, topk]
        const exact3 = try g.reshape(exact, &.{ hs[0], hs[1], topk });
        return g.putAlongAxis(logits, idx, exact3, -1);
    }

    /// The first HCA layer, whose shape the shared masks follow.
    fn firstHca(self: *const Model) attn.Hca {
        for (self.layers) |*layer| {
            switch (layer.attention) {
                .hca => |a| return a,
                else => {},
            }
        }
        return undefined;
    }
};

fn take(src: anytype, name: []const u8) A {
    const t = src.tensor(name);
    var r = c.mlx_array_new();
    if (t.ctx == null) return r;
    if (c.mlx_array_set(&r, .{ .ctx = t.ctx }) != 0) return c.mlx_array_new();
    return r;
}

fn need(a: A, what: []const u8) !A {
    if (a.ctx == null) {
        std.log.err("ernie55: missing weight {s}", .{what});
        return error.MissingWeight;
    }
    return a;
}

pub fn load(cfg: config_mod.Config, src: anytype, stream: c.mlx_stream) !Model {
    // A graph for load-time dequantization of the small per-head banks.
    var dg = ops.Graph.init(stream);
    defer dg.deinit();
    var buf: [256]u8 = undefined;
    // Always built: with plain rope cfg zeroes factor/orig_max and rope.zig's correction is
    // the identity at orig_max == 0 (the external-freqs path matches the toy oracle bit-close;
    // MLX's internal-base fast_rope path diverges past the parity gate).
    const yarn: ?rope_mod.Yarn = .{ .factor = cfg.rope_factor, .orig_max = cfg.rope_original_max, .beta_fast = cfg.rope_beta_fast, .beta_slow = cfg.rope_beta_slow };

    var m: Model = .{
        .cfg = cfg,
        .stream = stream,
        .embed = try need(take(src, "model.embed_tokens.weight"), "embed_tokens"),
        .norm = try need(take(src, "model.norm.weight"), "norm"),
        .hc_head = .{
            .hc_mult = cfg.hc_mult,
            .norm_eps = cfg.rms_norm_eps,
            .hc_eps = cfg.hc_eps,
            .fn_ = try need(take(src, "model.hc_head.fn"), "hc_head.fn"),
            .base = try need(take(src, "model.hc_head.base"), "hc_head.base"),
            .scale = try need(take(src, "model.hc_head.scale"), "hc_head.scale"),
        },
        .lm_head = try need(take(src, "lm_head.weight"), "lm_head"),
        .lm_head_t16 = .{ .ctx = null },
        .multimax_ranges = take(src, "multimax_ranges"),
        .multimax_ts = take(src, "multimax_ts"),
        .uses_multimax = cfg.uses_multimax,
        .hca_window = @intCast(cfg.sliding_window),
        .hca_ratio = firstRatio(cfg),
        .layers = undefined,
        .tap_layers = &.{},
        .dspark = null,
    };
    {
        const axes = [_]c_int{ 1, 0 };
        const t = try dg.op(c.mlx_transpose_axes, .{ m.lm_head, &axes, 2 });
        m.lm_head_t16 = retain(try dg.astype(t, c.MLX_BFLOAT16));
        dg.force(m.lm_head_t16);
    }
    m.layers = try gpa.alloc(Layer, cfg.num_hidden_layers);
    for (m.layers, 0..) |*layer, i| {
        const l: u32 = @intCast(i);
        const is_dsa = cfg.isDsa(l);
        layer.is_dsa = is_dsa;
        layer.eps = cfg.rms_norm_eps;
        layer.attn_norm = try need(take(src, try p(&buf, "model.layers.{d}.attn_norm.weight", .{i})), "attn_norm");
        layer.ffn_norm = try need(take(src, try p(&buf, "model.layers.{d}.ffn_norm.weight", .{i})), "ffn_norm");
        layer.attn_hc = try loadHc(src, &buf, "model.", i, "attn_hc", cfg);
        layer.ffn_hc = try loadHc(src, &buf, "model.", i, "ffn_hc", cfg);
        layer.attention = if (is_dsa) .{ .dsa = try loadDsa(src, &buf, i, cfg, yarn, stream, &dg) } else .{ .hca = try loadHca(src, &buf, "model.", i, cfg, yarn, stream, &dg, true) };
        layer.ffn = if (i < cfg.first_k_dense_replace)
            .{ .dense = try loadDense(src, &buf, "model.", i, "ffn", cfg) }
        else
            .{ .latent = try loadMoe(src, &buf, "model.", i, cfg) };
    }
    m.tap_layers = try gpa.dupe(u32, cfg.dspark_target_layer_ids);
    m.dspark = try loadDspark(src, &buf, cfg, yarn, stream, &dg, m.multimax_ranges, m.multimax_ts);
    // The config's slices belong to the parsed config, freed after load; the trunk baked its choices in.
    m.cfg.compress_ratios = &.{};
    m.cfg.dspark_target_layer_ids = &.{};
    return m;
}

fn p(buf: []u8, comptime fmt: []const u8, args: anytype) ![]const u8 {
    return std.fmt.bufPrint(buf, fmt, args);
}

/// The compressor ratio shared by the HCA layers (0 = the pack has none).
fn firstRatio(cfg: config_mod.Config) c_int {
    for (cfg.compress_ratios[0..cfg.num_hidden_layers]) |r| if (r > 0) return @intCast(r);
    return 0;
}

fn loadHc(src: anytype, buf: []u8, root: []const u8, i: usize, comptime part: []const u8, cfg: config_mod.Config) !hc.HyperConnection {
    var pb: [128]u8 = undefined;
    const pfx = try std.fmt.bufPrint(&pb, "{s}layers.{d}.{s}", .{ root, i, part });
    return .{
        .hc_mult = cfg.hc_mult,
        .iters = cfg.hc_sinkhorn_iters,
        .eps = cfg.hc_eps,
        .norm_eps = cfg.rms_norm_eps,
        .fn_ = try need(take(src, try p(buf, "{s}.fn", .{pfx})), part),
        .base = try need(take(src, try p(buf, "{s}.base", .{pfx})), part),
        .scale = try need(take(src, try p(buf, "{s}.scale", .{pfx})), part),
    };
}

fn loadHca(src: anytype, buf: []u8, root: []const u8, i: usize, cfg: config_mod.Config, yarn: ?rope_mod.Yarn, stream: c.mlx_stream, dg: *ops.Graph, comptime with_compressor: bool) !attn.Hca {
    const hd = cfg.head_dim;
    var pb: [128]u8 = undefined;
    const ap = try std.fmt.bufPrint(&pb, "{s}layers.{d}.attn", .{ root, i });
    const nm = struct {
        fn f(b: []u8, pre: []const u8, suffix: []const u8) ![]const u8 {
            return std.fmt.bufPrint(b, "{s}.{s}", .{ pre, suffix });
        }
    }.f;
    const wa = weights.fromSource(src, try nm(buf, ap, "wo_a.weight"), buf2());
    var h: attn.Hca = .{
        .compress_ratio = @intCast(cfg.compress_ratios[i]),
        .n_heads = cfg.num_attention_heads,
        .head_dim = hd,
        .o_groups = cfg.o_groups,
        .o_lora_rank = cfg.o_lora_rank,
        .eps = cfg.rms_norm_eps,
        .window = cfg.sliding_window,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))),
        .wq_a = weights.fromSource(src, try nm(buf, ap, "wq_a.weight"), buf2()),
        .q_norm = try need(take(src, try nm(buf, ap, "q_norm.weight")), "q_norm"),
        .wq_b = weights.fromSource(src, try nm(buf, ap, "wq_b.weight"), buf2()),
        .wkv = weights.fromSource(src, try nm(buf, ap, "wkv.weight"), buf2()),
        .kv_norm = try need(take(src, try nm(buf, ap, "kv_norm.weight")), "kv_norm"),
        .wo_a = try weights.denseMulti(.{ .w = wa.w, .scales = wa.scales, .biases = wa.biases, .bits = wa.bits, .group = wa.group, .mode = wa.mode, .groups = cfg.o_groups }, dg),
        .wo_b = weights.fromSource(src, try nm(buf, ap, "wo_b.weight"), buf2()),
        .o_gate = weights.fromSource(src, try nm(buf, ap, "o_gate.weight"), buf2()),
        .attn_sink = try need(take(src, try nm(buf, ap, "attn_sink")), "attn_sink"),
        .vha_u = try need(take(src, try nm(buf, ap, "vha.U")), "vha.U"),
        .vha_v = try need(take(src, try nm(buf, ap, "vha.V")), "vha.V"),
        .rope = try rope_mod.Rope.init(cfg.compress_rope_theta, cfg.mla_qk_rope_head_dim, hd, true, yarn, 1, stream),
    };
    if (with_compressor) {
        h.compressor = .{
            .compress_ratio = @intCast(cfg.compress_ratios[i]),
            .head_dim = hd,
            .wkv = weights.fromSource(src, try nm(buf, ap, "compressor.wkv.weight"), buf2()),
            .wgate = weights.fromSource(src, try nm(buf, ap, "compressor.wgate.weight"), buf2()),
            .ape = try need(take(src, try nm(buf, ap, "compressor.ape")), "compressor.ape"),
            .norm = try need(take(src, try nm(buf, ap, "compressor.norm.weight")), "compressor.norm"),
            .norm_eps = cfg.rms_norm_eps,
            .rope = try rope_mod.Rope.init(cfg.compress_rope_theta, cfg.mla_qk_rope_head_dim, hd, true, yarn, @intCast(cfg.compress_ratios[i]), stream),
        };
    }
    return h;
}

fn loadDsa(src: anytype, buf: []u8, i: usize, cfg: config_mod.Config, _: ?rope_mod.Yarn, stream: c.mlx_stream, dg: *ops.Graph) !dsa.Dsa {
    const eq = weights.fromSource(src, try p(buf, "model.layers.{d}.attn.embed_q.weight", .{i}), buf2());
    const uo = weights.fromSource(src, try p(buf, "model.layers.{d}.attn.unembed_out.weight", .{i}), buf2());
    return .{
        .n_heads = cfg.mla_num_heads,
        .q_lora_rank = cfg.q_lora_rank,
        .kv_lora_rank = cfg.mla_kv_lora_rank,
        .qk_nope_head_dim = cfg.mla_qk_nope_head_dim,
        .qk_rope_head_dim = cfg.mla_qk_rope_head_dim,
        .v_head_dim = cfg.mla_v_head_dim,
        .eps = cfg.rms_norm_eps,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.mla_qk_nope_head_dim + cfg.mla_qk_rope_head_dim))),
        .window = cfg.sliding_window,
        .index_topk = cfg.index_topk,
        .q_a_proj = weights.fromSource(src, try p(buf, "model.layers.{d}.attn.q_a_proj.weight", .{i}), buf2()),
        .q_a_layernorm = try need(take(src, try p(buf, "model.layers.{d}.attn.q_a_layernorm.weight", .{i})), "q_a_layernorm"),
        .q_b_proj = weights.fromSource(src, try p(buf, "model.layers.{d}.attn.q_b_proj.weight", .{i}), buf2()),
        .kv_a_proj_with_mqa = weights.fromSource(src, try p(buf, "model.layers.{d}.attn.kv_a_proj_with_mqa.weight", .{i}), buf2()),
        .kv_a_layernorm = try need(take(src, try p(buf, "model.layers.{d}.attn.kv_a_layernorm.weight", .{i})), "kv_a_layernorm"),
        .embed_q = try weights.denseMulti(.{ .w = eq.w, .scales = eq.scales, .biases = eq.biases, .bits = eq.bits, .group = eq.group, .mode = eq.mode, .groups = cfg.mla_num_heads }, dg),
        .unembed_out = try weights.denseMulti(.{ .w = uo.w, .scales = uo.scales, .biases = uo.biases, .bits = uo.bits, .group = uo.group, .mode = uo.mode, .groups = cfg.mla_num_heads }, dg),
        .o_proj = weights.fromSource(src, try p(buf, "model.layers.{d}.attn.o_proj.weight", .{i}), buf2()),
        .o_gate = weights.fromSource(src, try p(buf, "model.layers.{d}.attn.o_gate.weight", .{i}), buf2()),
        .attn_sink = try need(take(src, try p(buf, "model.layers.{d}.attn.attn_sink", .{i})), "attn_sink"),
        .vha_u = try need(take(src, try p(buf, "model.layers.{d}.attn.vha.U", .{i})), "vha.U"),
        .vha_v = try need(take(src, try p(buf, "model.layers.{d}.attn.vha.V", .{i})), "vha.V"),
        .rope = try rope_mod.Rope.init(cfg.rope_theta, cfg.mla_qk_rope_head_dim, cfg.mla_qk_rope_head_dim, true, null, 1, stream),
        .indexer = .{
            .n_heads = cfg.index_n_heads,
            .head_dim = cfg.index_head_dim,
            .eps = cfg.rms_norm_eps,
            .weights_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.index_head_dim))) / @sqrt(@as(f32, @floatFromInt(cfg.index_n_heads))),
            .wq_b = weights.fromSource(src, try p(buf, "model.layers.{d}.attn.indexer.wq_b.weight", .{i}), buf2()),
            .wk = weights.fromSource(src, try p(buf, "model.layers.{d}.attn.indexer.wk.weight", .{i}), buf2()),
            .weights_proj = weights.fromSource(src, try p(buf, "model.layers.{d}.attn.indexer.weights_proj.weight", .{i}), buf2()),
            .k_norm_w = try need(take(src, try p(buf, "model.layers.{d}.attn.indexer.k_norm.weight", .{i})), "indexer.k_norm"),
            .k_norm_b = try need(take(src, try p(buf, "model.layers.{d}.attn.indexer.k_norm.bias", .{i})), "indexer.k_norm.bias"),
            // The indexer's RoPE is plain, NeoX style, over the first rope dims of its wider head.
            .rope = try rope_mod.Rope.init(cfg.rope_theta, cfg.mla_qk_rope_head_dim, cfg.mla_qk_rope_head_dim, false, null, 1, stream),
        },
    };
}

fn loadDense(src: anytype, buf: []u8, root: []const u8, i: usize, comptime part: []const u8, cfg: config_mod.Config) !moe.DenseMlp {
    var pb: [128]u8 = undefined;
    const pfx = try std.fmt.bufPrint(&pb, "{s}layers.{d}.{s}", .{ root, i, part });
    return .{
        .gate = weights.fromSource(src, try p(buf, "{s}.gate_proj.weight", .{pfx}), buf2()),
        .up = weights.fromSource(src, try p(buf, "{s}.up_proj.weight", .{pfx}), buf2()),
        .down = weights.fromSource(src, try p(buf, "{s}.down_proj.weight", .{pfx}), buf2()),
        .beta = cfg.activation_situ_beta,
        .linear_beta = cfg.activation_situ_linear_beta,
    };
}

fn loadMoe(src: anytype, buf: []u8, root: []const u8, i: usize, cfg: config_mod.Config) !moe.LatentMoe {
    var pb: [128]u8 = undefined;
    const pfx = try std.fmt.bufPrint(&pb, "{s}layers.{d}.ffn", .{ root, i });
    const eg = weights.fromSource(src, try p(buf, "{s}.switch_mlp.gate_proj.weight", .{pfx}), buf2());
    const eu = weights.fromSource(src, try p(buf, "{s}.switch_mlp.up_proj.weight", .{pfx}), buf2());
    const ed = weights.fromSource(src, try p(buf, "{s}.switch_mlp.down_proj.weight", .{pfx}), buf2());
    return .{
        .top_k = cfg.num_experts_per_tok,
        .norm_topk = cfg.norm_topk_prob,
        .n_experts = cfg.n_routed_experts,
        .eps = cfg.rms_norm_eps,
        .gate_w = try need(take(src, try p(buf, "{s}.gate.weight", .{pfx})), "ffn.gate"),
        .scale_param = try need(take(src, try p(buf, "{s}.gate.routed_scaling_factor_param", .{pfx})), "ffn.gate.scale"),
        .bias = try need(take(src, try p(buf, "{s}.e_score_correction_bias", .{pfx})), "ffn.bias"),
        .fc1 = weights.fromSource(src, try p(buf, "{s}.fc1_latent_proj.weight", .{pfx}), buf2()),
        .latent_norm = try need(take(src, try p(buf, "{s}.latent_norm.weight", .{pfx})), "latent_norm"),
        .fc2 = weights.fromSource(src, try p(buf, "{s}.fc2_latent_proj.weight", .{pfx}), buf2()),
        .experts = .{
            .gate = eg.w, .gate_scales = eg.scales, .gate_biases = eg.biases,
            .up = eu.w,   .up_scales = eu.scales,   .up_biases = eu.biases,
            .down = ed.w, .down_scales = ed.scales, .down_biases = ed.biases,
            .quantized = eg.mode != .dense,
            .mode = eg.mode,
            .bits = eg.bits,
            .group = eg.group,
            .beta = cfg.activation_situ_beta,
            .linear_beta = cfg.activation_situ_linear_beta,
        },
        .shared = try loadDense(src, buf, root, i, "ffn.shared_experts", cfg),
    };
}

fn retain(a: A) A {
    var r = c.mlx_array_new();
    _ = c.mlx_array_set(&r, a);
    return r;
}

/// The DSpark draft head, when the pack carries one (`dspark.layers.0` present).
fn loadDspark(src: anytype, buf: []u8, cfg: config_mod.Config, yarn: ?rope_mod.Yarn, stream: c.mlx_stream, dg: *ops.Graph, mm_ranges: A, mm_ts: A) !?dspark_mod.Dspark {
    const first = take(src, "dspark.layers.0.attn_norm.weight");
    if (first.ctx == null) return null;
    const layers = try gpa.alloc(dspark_mod.Stage, dspark_mod.stages);
    for (layers, 0..) |*st, si| {
        st.* = .{
            .attn_norm = if (si == 0) first else try need(take(src, try p(buf, "dspark.layers.{d}.attn_norm.weight", .{si})), "dspark attn_norm"),
            .ffn_norm = try need(take(src, try p(buf, "dspark.layers.{d}.ffn_norm.weight", .{si})), "dspark ffn_norm"),
            .attn_hc = try loadHc(src, buf, "dspark.", si, "attn_hc", cfg),
            .ffn_hc = try loadHc(src, buf, "dspark.", si, "ffn_hc", cfg),
            .attn = try loadHca(src, buf, "dspark.", si, cfg, yarn, stream, dg, false),
            .ffn = try loadMoe(src, buf, "dspark.", si, cfg),
        };
    }
    return .{
        .layers = layers,
        .feature_projection = weights.fromSource(src, "dspark.feature_projection.weight", buf2()),
        .feature_norm = try need(take(src, "dspark.feature_norm.weight"), "dspark feature_norm"),
        .hc_head = .{
            .hc_mult = cfg.hc_mult,
            .norm_eps = cfg.rms_norm_eps,
            .hc_eps = cfg.hc_eps,
            .fn_ = try need(take(src, "dspark.hc_head.fn"), "dspark hc_head.fn"),
            .base = try need(take(src, "dspark.hc_head.base"), "dspark hc_head.base"),
            .scale = try need(take(src, "dspark.hc_head.scale"), "dspark hc_head.scale"),
        },
        .norm = try need(take(src, "dspark.norm.weight"), "dspark norm"),
        .markov_w1 = try need(take(src, "dspark.markov_w1.weight"), "dspark markov_w1"),
        .markov_w2 = weights.fromSource(src, "dspark.markov_w2.weight", buf2()),
        .block_size = cfg.dspark_block_size,
        .noise = cfg.dspark_noise_token_id,
        .hc_mult = cfg.hc_mult,
        .eps = cfg.rms_norm_eps,
        .window = cfg.sliding_window,
        .uses_multimax = cfg.uses_multimax,
        .multimax_ranges = retain(mm_ranges),
        .multimax_ts = retain(mm_ts),
    };
}

/// A scratch name buffer for nested calls (each `fromSource` only formats into it once).
fn buf2() *[256]u8 {
    const S = struct {
        var b: [256]u8 = undefined;
    };
    return &S.b;
}

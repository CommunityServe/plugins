//! The numerics mirror `mlx_indextts` op for op. From `conformer.py`: Conv2dSubsampling2 with stride 2 and
//! pad 0, flattened to enc·((W−3)/2+1); RelPositionalEncoding scales x by √enc and NEVER adds pe to x;
//! RelPositionMultiHeadAttention adds pos_bias_u/v before the transpose and applies NO rel_shift;
//! ConvolutionModule runs GLU, then depthwise (k15, pad k/2, groups=enc), then LN, then SiLU, then pointwise;
//! normalize_before is on. The layer has no macaron, and the pack ships none. The pre-LN order is MHA, then
//! conv, then FF, then norm_final, with after_norm last. From `perceiver.py`: proj_context, kv over
//! [latents; context], GEGLU with exact erf GELU, RMSNorm eps 1e-8. `get_emovec` (gpt_v2.py) applies
//! emovec_layer FIRST and then emo_layer. LayerNorms run the reference's non-fused formula, with biased
//! variance and eps 1e-5.

const std = @import("std");
const config = @import("config.zig");
const mlx = @import("mlx_serve").mlx;
const mlx_scope = @import("mlx_serve").mlx_scope;
const log = @import("mlx_serve").log;
const weights_mod = @import("mlx_serve").weights.load;
const common = @import("common.zig");

const Array = mlx.mlx_array;
const S = mlx.mlx_stream;
const Scope = mlx_scope.Scope;
const Weights = weights_mod.Weights;
const none = common.none;

const LN_EPS: f32 = 1e-5; // mlx.nn.LayerNorm default
const RMS_EPS: f32 = 1e-8; // perceiver.py RMSNorm default

/// One weight per emotion category, in cfg.emo_num order. 0 is absent, and 1.2 is the ceiling.
pub const EmoWeights = [8]f32;

/// The categories in cfg.emo_num order. They are the names `emotion` accepts and the slots they fill in the
/// vector. The request layer validates `emotion` against these.
pub const category_names = [8][]const u8{
    "happy", "angry", "sad", "afraid", "disgusted", "melancholic", "surprised", "calm",
};

fn refuseShape(key_buf: []const u8, comptime what: []const u8) error{UnsupportedIndexttsGeometry} {
    log.err("[indextts] {s}: {s}\n", .{ key_buf, what });
    return error.UnsupportedIndexttsGeometry;
}

/// An owned copy of the pack tensor `key_buf`, whose shape equals `want`. A null entry matches any width.
fn own(o: *common.Owned, w: *const Weights, key_buf: []const u8, want: []const ?usize) !Array {
    const arr = w.get(key_buf) orelse return common.missing(key_buf);
    const shp = mlx.getShape(arr);
    if (shp.len != want.len) return refuseShape(key_buf, "rank mismatch");
    for (shp, want) |got, expected| {
        if (expected) |width| {
            if (@as(usize, @intCast(got)) != width) {
                log.err("[indextts] {s}: shape {any} != {any}\n", .{ key_buf, shp, want });
                return error.UnsupportedIndexttsGeometry;
            }
        }
    }
    return o.copy(arr);
}

fn own2(o: *common.Owned, w: *const Weights, key_buf: []const u8) !Array {
    const arr = w.get(key_buf) orelse return common.missing(key_buf);
    if (mlx.getShape(arr).len != 2) return refuseShape(key_buf, "expected a matrix");
    return o.copy(arr);
}

fn rowsOf(a: Array) usize {
    return @intCast(mlx.getShape(a)[0]);
}

fn colsOf(a: Array) usize {
    return @intCast(mlx.getShape(a)[1]);
}

const ConformerLayer = struct {
    norm_mha_w: Array,
    norm_mha_b: Array,
    norm_conv_w: Array,
    norm_conv_b: Array,
    norm_ff_w: Array,
    norm_ff_b: Array,
    norm_final_w: Array,
    norm_final_b: Array,
    q_w: Array,
    q_b: Array,
    k_w: Array,
    k_b: Array,
    v_w: Array,
    v_b: Array,
    o_w: Array,
    o_b: Array,
    pos_w: Array, // no bias (conformer.py `linear_pos`)
    pbu: Array,
    pbv: Array,
    pw1_w: Array,
    pw1_b: Array,
    dw_w: Array,
    dw_b: Array,
    cnorm_w: Array,
    cnorm_b: Array,
    pw2_w: Array,
    pw2_b: Array,
    ff1_w: Array,
    ff1_b: Array,
    ff2_w: Array,
    ff2_b: Array,
};

const PerceiverLayer = struct {
    q_w: Array, // [inner, pdim], no bias
    k_w: Array,
    v_w: Array,
    o_w: Array,
    w1_w: Array,
    w1_b: Array,
    w2_w: Array,
    w2_b: Array,
};

fn loadConformerLayer(o: *common.Owned, w: *const Weights, li: usize, enc: usize, kernel: usize) !ConformerLayer {
    var kb: [96]u8 = undefined;
    var l: ConformerLayer = undefined;
    const base = "emo_conditioning_encoder.encoders.{d}.";
    const attn = "emo_conditioning_encoder.encoders.{d}.self_attn.";
    const conv = "emo_conditioning_encoder.encoders.{d}.conv_module.";
    const ffp = "emo_conditioning_encoder.encoders.{d}.feed_forward.";

    l.norm_mha_w = try own(o, w, try std.fmt.bufPrint(&kb, base ++ "norm_mha.weight", .{li}), &.{enc});
    l.norm_mha_b = try own(o, w, try std.fmt.bufPrint(&kb, base ++ "norm_mha.bias", .{li}), &.{enc});
    l.norm_conv_w = try own(o, w, try std.fmt.bufPrint(&kb, base ++ "norm_conv.weight", .{li}), &.{enc});
    l.norm_conv_b = try own(o, w, try std.fmt.bufPrint(&kb, base ++ "norm_conv.bias", .{li}), &.{enc});
    l.norm_ff_w = try own(o, w, try std.fmt.bufPrint(&kb, base ++ "norm_ff.weight", .{li}), &.{enc});
    l.norm_ff_b = try own(o, w, try std.fmt.bufPrint(&kb, base ++ "norm_ff.bias", .{li}), &.{enc});
    l.norm_final_w = try own(o, w, try std.fmt.bufPrint(&kb, base ++ "norm_final.weight", .{li}), &.{enc});
    l.norm_final_b = try own(o, w, try std.fmt.bufPrint(&kb, base ++ "norm_final.bias", .{li}), &.{enc});

    l.q_w = try own(o, w, try std.fmt.bufPrint(&kb, attn ++ "linear_q.weight", .{li}), &.{ enc, enc });
    l.q_b = try own(o, w, try std.fmt.bufPrint(&kb, attn ++ "linear_q.bias", .{li}), &.{enc});
    l.k_w = try own(o, w, try std.fmt.bufPrint(&kb, attn ++ "linear_k.weight", .{li}), &.{ enc, enc });
    l.k_b = try own(o, w, try std.fmt.bufPrint(&kb, attn ++ "linear_k.bias", .{li}), &.{enc});
    l.v_w = try own(o, w, try std.fmt.bufPrint(&kb, attn ++ "linear_v.weight", .{li}), &.{ enc, enc });
    l.v_b = try own(o, w, try std.fmt.bufPrint(&kb, attn ++ "linear_v.bias", .{li}), &.{enc});
    l.o_w = try own(o, w, try std.fmt.bufPrint(&kb, attn ++ "linear_out.weight", .{li}), &.{ enc, enc });
    l.o_b = try own(o, w, try std.fmt.bufPrint(&kb, attn ++ "linear_out.bias", .{li}), &.{enc});
    l.pos_w = try own(o, w, try std.fmt.bufPrint(&kb, attn ++ "linear_pos.weight", .{li}), &.{ enc, enc });
    l.pbu = try own2(o, w, try std.fmt.bufPrint(&kb, attn ++ "pos_bias_u", .{li}));
    l.pbv = try own2(o, w, try std.fmt.bufPrint(&kb, attn ++ "pos_bias_v", .{li}));

    l.pw1_w = try own(o, w, try std.fmt.bufPrint(&kb, conv ++ "pointwise_conv1.weight", .{li}), &.{ 2 * enc, 1, enc });
    l.pw1_b = try own(o, w, try std.fmt.bufPrint(&kb, conv ++ "pointwise_conv1.bias", .{li}), &.{2 * enc});
    l.dw_w = try own(o, w, try std.fmt.bufPrint(&kb, conv ++ "depthwise_conv.weight", .{li}), &.{ enc, kernel, 1 });
    l.dw_b = try own(o, w, try std.fmt.bufPrint(&kb, conv ++ "depthwise_conv.bias", .{li}), &.{enc});
    l.cnorm_w = try own(o, w, try std.fmt.bufPrint(&kb, conv ++ "norm.weight", .{li}), &.{enc});
    l.cnorm_b = try own(o, w, try std.fmt.bufPrint(&kb, conv ++ "norm.bias", .{li}), &.{enc});
    l.pw2_w = try own(o, w, try std.fmt.bufPrint(&kb, conv ++ "pointwise_conv2.weight", .{li}), &.{ enc, 1, enc });
    l.pw2_b = try own(o, w, try std.fmt.bufPrint(&kb, conv ++ "pointwise_conv2.bias", .{li}), &.{enc});

    // The reference takes the feed-forward width from the config field `linear_units`, apart from
    // `output_size` (conformer.py `ConformerEncoder.__init__`). The published IndexTTS-2.5 config sets it to
    // twice the encoder width, 1024 for 512, and this port pins that ratio.
    l.ff1_w = try own(o, w, try std.fmt.bufPrint(&kb, ffp ++ "w_1.weight", .{li}), &.{ 2 * enc, enc });
    l.ff1_b = try own(o, w, try std.fmt.bufPrint(&kb, ffp ++ "w_1.bias", .{li}), &.{2 * enc});
    l.ff2_w = try own(o, w, try std.fmt.bufPrint(&kb, ffp ++ "w_2.weight", .{li}), &.{ enc, 2 * enc });
    l.ff2_b = try own(o, w, try std.fmt.bufPrint(&kb, ffp ++ "w_2.bias", .{li}), &.{enc});
    return l;
}

fn loadPerceiverLayer(o: *common.Owned, w: *const Weights, li: usize, pdim: usize, inner: usize, geglu: usize) !PerceiverLayer {
    var kb: [80]u8 = undefined;
    var l: PerceiverLayer = undefined;
    const attn = "emo_perceiver_encoder.layers.{d}.0.";
    const ffp = "emo_perceiver_encoder.layers.{d}.1.";
    l.q_w = try own(o, w, try std.fmt.bufPrint(&kb, attn ++ "linear_q.weight", .{li}), &.{ inner, pdim });
    l.k_w = try own(o, w, try std.fmt.bufPrint(&kb, attn ++ "linear_k.weight", .{li}), &.{ inner, pdim });
    l.v_w = try own(o, w, try std.fmt.bufPrint(&kb, attn ++ "linear_v.weight", .{li}), &.{ inner, pdim });
    l.o_w = try own(o, w, try std.fmt.bufPrint(&kb, attn ++ "linear_out.weight", .{li}), &.{ pdim, inner });
    l.w1_w = try own(o, w, try std.fmt.bufPrint(&kb, ffp ++ "w_1.weight", .{li}), &.{ 2 * geglu, pdim });
    l.w1_b = try own(o, w, try std.fmt.bufPrint(&kb, ffp ++ "w_1.bias", .{li}), &.{2 * geglu});
    l.w2_w = try own(o, w, try std.fmt.bufPrint(&kb, ffp ++ "w_2.weight", .{li}), &.{ pdim, geglu });
    l.w2_b = try own(o, w, try std.fmt.bufPrint(&kb, ffp ++ "w_2.bias", .{li}), &.{pdim});
    return l;
}

fn probeCount(w: *const Weights, comptime probe_fmt: []const u8, buf: []u8) usize {
    var n: usize = 0;
    while (n < 64) : (n += 1) {
        const key = std.fmt.bufPrint(buf, probe_fmt, .{n}) catch return n;
        if (w.get(key) == null) return n;
    }
    return n;
}

/// Clamps one requested weight to the reference's [0, 1.2] ceiling.
pub fn clampEmoWeight(w: f32) f32 {
    return std.math.clamp(w, 0.0, 1.2);
}

/// Clamps emo_alpha to the reference's [0, 1] blend range (generate_v25.py `_emotion_vector`).
pub fn clampEmoAlpha(a: f32) f32 {
    return std.math.clamp(a, 0.0, 1.0);
}

/// generate_v25.py `_emotion_vector` computes `base + alpha * (ref - base)` with `alpha` already clamped. This
/// port computes it in f32 whatever the activation dtype, and returns it in `base`'s dtype.
fn blendEmotion(sc: *Scope, base: Array, emo_ref: Array, alpha: f32) !Array {
    const b = try sc.astype(base, .float32);
    const r = try sc.astype(emo_ref, .float32);
    const out = try sc.add(b, try sc.mulS(try sc.sub(r, b), alpha));
    return sc.astype(out, mlx.mlx_array_dtype(base));
}

/// Returns the argmax of cosine_similarity(style, row) over the first `n` rows of `rows`, which is
/// `F.cosine_similarity(style, spk_cat, dim=1)` followed by argmax. The first maximum wins, as in torch.
pub fn cosineArgmax(style: []const f32, rows: []const f32, n: usize, cols: usize) usize {
    var best: usize = 0;
    var best_sim: f32 = -std.math.inf(f32);
    var s_norm: f32 = 0;
    for (style[0..cols]) |v| s_norm += v * v;
    s_norm = @sqrt(s_norm);
    for (0..n) |r| {
        const row = rows[r * cols ..][0..cols];
        var dot: f32 = 0;
        var r_norm: f32 = 0;
        for (0..cols) |c| {
            dot += style[c] * row[c];
            r_norm += row[c] * row[c];
        }
        r_norm = @sqrt(r_norm);
        const denom = @max(s_norm * r_norm, 1e-8); // torch cosine_similarity eps
        const sim = dot / denom;
        if (sim > best_sim) {
            best_sim = sim;
            best = r;
        }
    }
    return best;
}

/// Writes the weighted row sum Σ w_i · emo_matrix[selected_i] into `out`, which is `cols` wide.
pub fn blendRows(
    emo: []const f32,
    cols: usize,
    cat_offsets: []const usize,
    selected: []const usize,
    weights: []const f32,
    out: []f32,
) void {
    @memset(out, 0);
    for (selected, 0..) |row, cat| {
        const src = emo[(cat_offsets[cat] + row) * cols ..][0..cols];
        for (0..cols) |c| out[c] += weights[cat] * src[c];
    }
}

pub const EmoVec = struct {
    cfg: *const config.Config,
    alloc: std.mem.Allocator,
    o: common.Owned,
    /// The activation dtype, taken from the projection weights. The published pack is f16 and the fixture is bf16.
    dt: mlx.mlx_dtype = undefined,
    spk_w: Array = none,
    spk_b: Array = none,
    emo_w: Array = none,
    emo_b: Array = none,
    emovec_w: Array = none,
    emovec_b: Array = none,
    conv_w: Array = none,
    conv_b: Array = none,
    out_w: Array = none,
    out_b: Array = none,
    anorm_w: Array = none,
    anorm_b: Array = none,
    encoders: []ConformerLayer = &.{},
    perc_latents: Array = none,
    proj_w: Array = none,
    proj_b: Array = none,
    perc_norm: Array = none,
    perc_layers: []PerceiverLayer = &.{},
    enc: usize = 0,
    kernel: usize = 0,
    f_cols: usize = 0,
    emo_heads: usize = 0,
    emo_hd: usize = 0,
    pdim: usize = 0,
    n_latents: usize = 0,
    perc_inner: usize = 0,
    perc_hd: usize = 0,
    geglu: usize = 0,
    /// feat1.pt's spk_matrix rows, as host f32. Absent .pt files leave these null, and the explicit-name path
    /// refuses by name at request time.
    spk_matrix: ?[]f32 = null,
    emo_matrix: ?[]f32 = null,
    matrix_rows: usize = 0,

    pub fn load(io: std.Io, alloc: std.mem.Allocator, w: *const Weights, model_dir: []const u8, cfg: *const config.Config) !EmoVec {
        var self = EmoVec{ .cfg = cfg, .alloc = alloc, .o = .{ .tag = "emo", .alloc = alloc } };
        errdefer self.release();
        const o = &self.o;

        const dim: usize = cfg.dim;
        const style_dim: usize = cfg.style_dim;

        self.spk_w = try own(o, w, "spk_emb_proj.weight", &.{ dim, style_dim });
        self.spk_b = try own(o, w, "spk_emb_proj.bias", &.{dim});
        self.emo_w = try own(o, w, "emo_layer.weight", &.{ dim, dim });
        self.emo_b = try own(o, w, "emo_layer.bias", &.{dim});

        self.emovec_w = try own2(o, w, "emovec_layer.weight");
        self.emovec_b = try own(o, w, "emovec_layer.bias", &.{dim});
        if (rowsOf(self.emovec_w) != dim or colsOf(self.emovec_w) == 0) return refuseShape("emovec_layer.weight", "bad perceiver width");
        self.pdim = colsOf(self.emovec_w);

        self.conv_w = try own(o, w, "emo_conditioning_encoder.embed.conv.weight", &.{ null, 3, 3, 1 });
        const cw = mlx.getShape(self.conv_w);
        if (cw[0] == 0) return refuseShape("emo_conditioning_encoder.embed.conv.weight", "empty encoder width");
        self.enc = @intCast(cw[0]);
        if (self.enc % 2 != 0) return refuseShape("emo_conditioning_encoder.embed.conv.weight", "encoder width must be even");
        self.conv_b = try own(o, w, "emo_conditioning_encoder.embed.conv.bias", &.{self.enc});
        self.out_w = try own2(o, w, "emo_conditioning_encoder.embed.out.weight");
        if (rowsOf(self.out_w) != self.enc or colsOf(self.out_w) == 0 or colsOf(self.out_w) % self.enc != 0) {
            return refuseShape("emo_conditioning_encoder.embed.out.weight", "flatten width must be enc·f_cols");
        }
        self.f_cols = colsOf(self.out_w) / self.enc;
        self.out_b = try own(o, w, "emo_conditioning_encoder.embed.out.bias", &.{self.enc});
        self.anorm_w = try own(o, w, "emo_conditioning_encoder.after_norm.weight", &.{self.enc});
        self.anorm_b = try own(o, w, "emo_conditioning_encoder.after_norm.bias", &.{self.enc});

        var kbuf: [96]u8 = undefined;
        const n_encoders = probeCount(w, "emo_conditioning_encoder.encoders.{d}.norm_final.weight", &kbuf);
        if (n_encoders == 0) return refuseShape(kbuf[0..8], "no encoder layers");
        const dw_key = try std.fmt.bufPrint(&kbuf, "emo_conditioning_encoder.encoders.0.conv_module.depthwise_conv.weight", .{});
        self.kernel = blk: {
            const t = w.get(dw_key) orelse return common.missing(dw_key);
            const shp = mlx.getShape(t);
            if (shp.len != 3 or shp[2] != 1 or shp[0] != self.enc) return refuseShape(dw_key, "bad depthwise shape");
            const k: usize = @intCast(shp[1]);
            if (k == 0 or k % 2 != 1) return refuseShape(dw_key, "depthwise kernel must be odd");
            break :blk k;
        };

        self.encoders = try alloc.alloc(ConformerLayer, n_encoders);
        for (0..n_encoders) |li| {
            self.encoders[li] = try loadConformerLayer(o, w, li, self.enc, self.kernel);
            const hs = mlx.getShape(self.encoders[li].pbu);
            if (hs.len != 2 or hs[0] == 0 or hs[1] == 0 or
                @as(usize, @intCast(hs[0])) * @as(usize, @intCast(hs[1])) != self.enc)
            {
                return refuseShape(kbuf[0..8], "pos_bias must tile the encoder width");
            }
            if (self.emo_heads == 0) {
                self.emo_heads = @intCast(hs[0]);
                self.emo_hd = @intCast(hs[1]);
            } else if (@as(usize, @intCast(hs[0])) != self.emo_heads or @as(usize, @intCast(hs[1])) != self.emo_hd) {
                return refuseShape(kbuf[0..8], "head layout varies across layers");
            }
        }

        // The GEGLU half width is w_2's columns, 1365 in the published pack. w_1 is exactly double it
        // (perceiver.py `PerceiverFeedForward.__init__`).
        self.perc_latents = try own(o, w, "emo_perceiver_encoder.latents", &.{ null, self.pdim });
        self.n_latents = rowsOf(self.perc_latents);
        // The emo perceiver carries exactly one latent. gpt_v2.py `UnifiedVoiceV2.__init__` passes n_latents=1
        // to `PerceiverResampler`, and `get_emo_conditioning` squeezes axis 1. Anything else is refused, never
        // mis-shaped.
        if (self.n_latents != 1) return refuseShape("emo_perceiver_encoder.latents", "the emo perceiver pins one latent");
        self.proj_w = try own(o, w, "emo_perceiver_encoder.proj_context.weight", &.{ self.pdim, self.enc });
        self.proj_b = try own(o, w, "emo_perceiver_encoder.proj_context.bias", &.{self.pdim});
        self.perc_norm = try own(o, w, "emo_perceiver_encoder.norm.weight", &.{self.pdim});

        const n_pl = probeCount(w, "emo_perceiver_encoder.layers.{d}.0.linear_q.weight", &kbuf);
        if (n_pl == 0) return refuseShape(kbuf[0..8], "no perceiver layers");
        const q_key = try std.fmt.bufPrint(&kbuf, "emo_perceiver_encoder.layers.0.0.linear_q.weight", .{});
        self.perc_inner = blk: {
            const t = w.get(q_key) orelse return common.missing(q_key);
            const shp = mlx.getShape(t);
            if (shp.len != 2 or shp[1] != self.pdim) return refuseShape(q_key, "bad perceiver attention width");
            const inner: usize = @intCast(shp[0]);
            if (inner == 0 or inner % self.emo_heads != 0) return refuseShape(q_key, "inner width must tile the head count");
            break :blk inner;
        };
        self.perc_hd = self.perc_inner / self.emo_heads;
        const w2_key = try std.fmt.bufPrint(&kbuf, "emo_perceiver_encoder.layers.0.1.w_2.weight", .{});
        self.geglu = blk: {
            const t = w.get(w2_key) orelse return common.missing(w2_key);
            const shp = mlx.getShape(t);
            if (shp.len != 2 or shp[0] != self.pdim or shp[1] == 0) return refuseShape(w2_key, "bad GEGLU width");
            break :blk @intCast(shp[1]);
        };

        self.perc_layers = try alloc.alloc(PerceiverLayer, n_pl);
        for (0..n_pl) |li| {
            self.perc_layers[li] = try loadPerceiverLayer(o, w, li, self.pdim, self.perc_inner, self.geglu);
        }

        self.matrix_rows = cfg.emoRows();
        self.spk_matrix = loadPtMatrix(io, alloc, model_dir, "feat1.pt", self.matrix_rows * style_dim) catch |e| switch (e) {
            error.FileNotFound => null,
            else => return e,
        };
        self.emo_matrix = loadPtMatrix(io, alloc, model_dir, "feat2.pt", self.matrix_rows * dim) catch |e| switch (e) {
            error.FileNotFound => null,
            else => return e,
        };

        self.dt = mlx.mlx_array_dtype(self.spk_w);
        return self;
    }

    fn release(self: *EmoVec) void {
        self.o.deinit();
        if (self.encoders.len > 0) self.alloc.free(self.encoders);
        if (self.perc_layers.len > 0) self.alloc.free(self.perc_layers);
        if (self.spk_matrix) |m| self.alloc.free(m);
        if (self.emo_matrix) |m| self.alloc.free(m);
        self.* = .{ .cfg = self.cfg, .alloc = self.alloc, .o = self.o };
    }

    pub fn deinit(self: *EmoVec) void {
        self.release();
        self.* = undefined;
    }

    /// Returns the speaker row, the cache's style (1,192) through `spk_emb_proj`, as (1,1,1280) in the
    /// activation dtype.
    pub fn speakerEmbedding(self: *EmoVec, style: Array, s: S) !Array {
        const shp = mlx.getShape(style);
        const cols: usize = colsOf(self.spk_w);
        if (shp.len != 2 or @as(usize, @intCast(shp[1])) != cols) return error.UnsupportedIndexttsGeometry;

        var sc = Scope.init(self.alloc, s);
        defer sc.deinit();
        const x = try sc.astype(style, self.dt);
        var h = try sc.matmul(x, try sc.transpose(self.spk_w, &.{ 1, 0 }));
        h = try sc.add(h, self.spk_b);
        const out = try sc.reshape(h, &.{ 1, 1, @intCast(self.cfg.dim) });
        return sc.out(out);
    }

    /// Returns the emotion row (1,1280) in the activation dtype, as `_emotion_vector` does (generate_v25.py).
    ///   • `style`, the cache's style row (1,192) as float32, picks each category's row by cosine when
    ///     `use_random` is false and `weights` is set.
    ///   • `weights` set: the explicit-name blend of the feat matrices, over the reference-derived vector
    ///     (conformer + perceiver) of `spk_cond_emb`, as `matrix + (1 - weight_sum) * base`. The blend sums the
    ///     rows by weight × emo_alpha, and `seed` seeds the row choice when `use_random` spreads a category.
    ///   • otherwise: that vector alone. With an emotion reference's `emo_ref_emb`, the speaker's vector is
    ///     blended toward that reference's own, as `base + alpha * (ref - base)` with alpha the clamped
    ///     `emo_alpha` (generate_v25.py `_emotion_vector`).
    pub fn emotionVector(
        self: *EmoVec,
        style: Array,
        spk_cond_emb: Array,
        emo_ref_emb: ?Array,
        weights: ?*const EmoWeights,
        emo_alpha: f32,
        use_random: bool,
        seed: u64,
        s: S,
    ) !Array {
        var sc = Scope.init(self.alloc, s);
        defer sc.deinit();

        if (weights) |wts| {
            const emo_mat = self.emo_matrix orelse return error.EmotionMatrixMissing;
            const spk_mat = self.spk_matrix orelse return error.EmotionMatrixMissing;
            const dim = self.cfg.dim;
            const style_dim = self.cfg.style_dim;
            const rows = self.matrix_rows;

            // generate_v25.py `_emotion_vector` clamps alpha to [0, 1] BEFORE the weight scaling. The
            // per-category weights are then clamped to [0, 1.2] and scaled by alpha.
            const alpha = clampEmoAlpha(emo_alpha);
            var wv: [8]f32 = undefined;
            var weight_sum: f32 = 0;
            for (wts, 0..) |raw, i| {
                wv[i] = clampEmoWeight(raw) * alpha;
                weight_sum += wv[i];
            }

            // The category offsets come from cfg.emo_num, the torch.split boundaries.
            var offsets: [8]usize = undefined;
            var acc: usize = 0;
            for (self.cfg.emo_num, 0..) |n, i| {
                offsets[i] = acc;
                acc += n;
            }
            if (acc != rows) return error.UnsupportedIndexttsGeometry;
            if (rows * style_dim != spk_mat.len or rows * dim != emo_mat.len) {
                return error.UnsupportedIndexttsGeometry;
            }

            var selected: [8]usize = undefined;
            if (use_random) {
                var rng = Rng.init(seed);
                for (self.cfg.emo_num, 0..) |n, i| {
                    selected[i] = rng.random().intRangeLessThan(usize, 0, n);
                }
            } else {
                const style_ptr = mlx.mlx_array_data_float32(style) orelse return error.MlxFailure;
                const style_row = style_ptr[0..style_dim];
                for (self.cfg.emo_num, 0..) |n, i| {
                    selected[i] = cosineArgmax(style_row, spk_mat[offsets[i] * style_dim ..], n, style_dim);
                }
            }

            const vec: []f32 = try self.alloc.alloc(f32, dim);
            defer self.alloc.free(vec);
            blendRows(emo_mat, dim, &offsets, &selected, &wv, vec);

            const base = try self.referenceVector(&sc, spk_cond_emb);
            const base_scaled = try sc.mulS(base, 1.0 - weight_sum);
            const mv = try sc.fromF32(vec, &.{ 1, @intCast(dim) });
            const mv_dt = try sc.astype(mv, self.dt);
            const out = try sc.add(mv_dt, base_scaled);
            return sc.out(out);
        }

        const base = try self.referenceVector(&sc, spk_cond_emb);
        const ref_emb = emo_ref_emb orelse return sc.out(base);
        const ref_vec = try self.referenceVector(&sc, ref_emb);
        return sc.out(try blendEmotion(&sc, base, ref_vec, clampEmoAlpha(emo_alpha)));
    }

    /// get_emovec (gpt_v2.py): the conditioning encoder, then the perceiver, then a squeeze, then emovec_layer,
    /// then emo_layer, all in the pack's activation dtype.
    fn referenceVector(self: *EmoVec, sc: *Scope, spk_cond_emb: Array) !Array {
        var x = try self.conformerEncode(sc, spk_cond_emb);
        x = try self.perceiver(sc, x);
        const shp = mlx.getShape(x);
        x = try sc.reshape(x, &.{ shp[0], shp[2] });
        x = try sc.lin(x, self.emovec_w, self.emovec_b);
        x = try sc.lin(x, self.emo_w, self.emo_b);
        return x;
    }

    /// Stage 2's prefix, [spk+emo, 0, 0] as (1,3,dim) in the activation dtype on `s`. The caller's scope owns it.
    pub fn condPrefix(self: *EmoVec, spk: Array, emo: Array, s: S) !Array {
        const dim: c_int = @intCast(self.cfg.dim);
        var sc = Scope.init(self.alloc, s);
        defer sc.deinit();
        const first = try sc.add(spk, emo);
        const zeros = try sc.zeros(&.{ 1, 2, dim }, self.dt);
        const out = try sc.concat(&.{ first, zeros }, 1);
        return sc.out(out);
    }

    fn conformerEncode(self: *EmoVec, sc: *Scope, input: Array) !Array {
        const shp = mlx.getShape(input);
        if (shp.len != 3 or shp[0] != 1) return error.UnsupportedIndexttsGeometry;
        const t_len: usize = @intCast(shp[1]);
        const w_in: usize = @intCast(shp[2]);
        const t_out = subFrames(t_len);
        const w_out = subFrames(w_in);
        if (t_out == 0 or w_out != self.f_cols) return error.UnsupportedIndexttsGeometry;

        // Departure from the reference. The reference feeds f32 in and lets each op promote. This code makes one
        // cast at the entry, so everything below runs in the pack's activation dtype.
        var x = try sc.astype(input, self.dt);
        x = try sc.reshape(x, &.{ 1, @intCast(t_len), @intCast(w_in), 1 });
        x = try sc.conv2d(x, self.conv_w, 2, 0);
        x = try sc.add(x, self.conv_b);
        x = try sc.relu(x);
        x = try sc.transpose(x, &.{ 0, 1, 3, 2 });
        x = try sc.reshape(x, &.{ 1, @intCast(t_out), @intCast(self.f_cols * self.enc) });
        x = try sc.lin(x, self.out_w, self.out_b);

        x = try sc.mulS(x, @sqrt(@as(f32, @floatFromInt(self.enc))));
        const pe = try self.buildPe(sc, t_out);

        // The reference masks the attention scores with `arange(T) < x_lens` (conformer.py
        // `RelPositionMultiHeadAttention.__call__`). The only caller passes whole caches with no padded frames,
        // so that mask is all-true and this port applies none.

        for (self.encoders) |*l| {
            x = try self.conformerLayer(sc, x, pe, l);
        }
        return common.layerNorm(sc, x, self.anorm_w, self.anorm_b, LN_EPS);
    }

    fn conformerLayer(self: *EmoVec, sc: *Scope, x0: Array, pe: Array, l: *const ConformerLayer) !Array {
        const resid0 = x0;
        const h0 = try common.layerNorm(sc, x0, l.norm_mha_w, l.norm_mha_b, LN_EPS);
        const att = try self.relPosMHA(sc, h0, pe, l);
        var x = try sc.add(resid0, att);

        const resid1 = x;
        const h1 = try common.layerNorm(sc, x, l.norm_conv_w, l.norm_conv_b, LN_EPS);
        const conv = try self.convModule(sc, h1, l);
        x = try sc.add(resid1, conv);

        const resid2 = x;
        const h2 = try common.layerNorm(sc, x, l.norm_ff_w, l.norm_ff_b, LN_EPS);
        var f = try sc.lin(h2, l.ff1_w, l.ff1_b);
        f = try sc.silu(f);
        f = try sc.lin(f, l.ff2_w, l.ff2_b);
        x = try sc.add(resid2, f);

        return common.layerNorm(sc, x, l.norm_final_w, l.norm_final_b, LN_EPS);
    }

    fn relPosMHA(self: *EmoVec, sc: *Scope, x: Array, pe: Array, l: *const ConformerLayer) !Array {
        const heads: c_int = @intCast(self.emo_heads);
        const hd: c_int = @intCast(self.emo_hd);
        const enc_c: c_int = @intCast(self.enc);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.emo_hd)));
        const t_len: c_int = @intCast(mlx.getShape(x)[1]);

        const q3 = try sc.lin(x, l.q_w, l.q_b);
        const k3 = try sc.lin(x, l.k_w, l.k_b);
        const v3 = try sc.lin(x, l.v_w, l.v_b);
        const p3 = try sc.lin(pe, l.pos_w, null);

        const q4 = try sc.reshape(q3, &.{ 1, t_len, heads, hd });
        const k4 = try sc.transpose(try sc.reshape(k3, &.{ 1, t_len, heads, hd }), &.{ 0, 2, 1, 3 });
        const v4 = try sc.transpose(try sc.reshape(v3, &.{ 1, t_len, heads, hd }), &.{ 0, 2, 1, 3 });
        const p4 = try sc.transpose(try sc.reshape(p3, &.{ 1, t_len, heads, hd }), &.{ 0, 2, 1, 3 });

        const q_u = try sc.transpose(try sc.add(q4, l.pbu), &.{ 0, 2, 1, 3 });
        const q_v = try sc.transpose(try sc.add(q4, l.pbv), &.{ 0, 2, 1, 3 });

        const matrix_ac = try sc.matmul(q_u, try sc.transpose(k4, &.{ 0, 1, 3, 2 }));
        const matrix_bd = try sc.matmul(q_v, try sc.transpose(p4, &.{ 0, 1, 3, 2 }));
        const scores = try sc.mulS(try sc.add(matrix_ac, matrix_bd), scale);
        const attn = try sc.softmax(scores, -1);

        var out = try sc.matmul(attn, v4);
        out = try sc.transpose(out, &.{ 0, 2, 1, 3 });
        out = try sc.reshape(out, &.{ 1, t_len, enc_c });
        return sc.lin(out, l.o_w, l.o_b);
    }

    fn convModule(self: *EmoVec, sc: *Scope, x: Array, l: *const ConformerLayer) !Array {
        const enc_c: c_int = @intCast(self.enc);
        var h = try sc.conv1d(x, l.pw1_w, 1, 0, 1);
        h = try sc.add(h, l.pw1_b);
        const x1 = try sc.slice(h, 2, 0, enc_c);
        const x2 = try sc.slice(h, 2, enc_c, 2 * enc_c);
        h = try sc.mul(x1, try sc.sigmoid(x2));
        const pad: c_int = @intCast(self.kernel / 2);
        h = try common.conv1dGroups(sc, h, l.dw_w, 1, pad, @intCast(self.enc));
        h = try sc.add(h, l.dw_b);
        h = try common.layerNorm(sc, h, l.cnorm_w, l.cnorm_b, LN_EPS);
        h = try sc.silu(h);
        h = try sc.conv1d(h, l.pw2_w, 1, 0, 1);
        return sc.add(h, l.pw2_b);
    }

    /// Sinusoidal pe computed in f32, then cast (conformer.py `RelPositionalEncoding._compute_pe`):
    /// pe[:, 0::2] = sin(pos·div), pe[:, 1::2] = cos(pos·div), div = exp(arange(0,enc,2)·−ln(10000)/enc).
    fn buildPe(self: *EmoVec, sc: *Scope, t_out: usize) !Array {
        const enc: usize = self.enc;
        const t: c_int = @intCast(t_out);
        const half: c_int = @intCast(enc / 2);
        const idx = try sc.astype(try sc.arange(0, @intCast(enc), 2), .float32);
        const div = try sc.exp(try sc.mulS(idx, -@log(@as(f32, 10000.0)) / @as(f32, @floatFromInt(enc))));
        const div2 = try sc.reshape(div, &.{ 1, half });
        const pos = try sc.astype(try sc.arange(0, t, 1), .float32);
        const pos2 = try sc.reshape(pos, &.{ t, 1 });
        const angles = try sc.mul(pos2, div2);
        const sinp = try sc.reshape(try sc.sin(angles), &.{ t, half, 1 });
        const cosp = try sc.reshape(try sc.cos(angles), &.{ t, half, 1 });
        const cat = try sc.concat(&.{ sinp, cosp }, 2);
        const pe = try sc.reshape(cat, &.{ 1, t, @intCast(enc) });
        return sc.astype(pe, self.dt);
    }

    fn perceiver(self: *EmoVec, sc: *Scope, context: Array) !Array {
        const ctx = try sc.lin(context, self.proj_w, self.proj_b);
        // The stored latents are [n_latents, pdim]. The reference broadcasts them to [B, n_latents, pdim]
        // before the first attention (perceiver.py `PerceiverResampler.__call__`). B=1 here.
        var latents = try sc.reshape(self.perc_latents, &.{ 1, @intCast(self.n_latents), @intCast(self.pdim) });
        for (self.perc_layers) |*l| {
            latents = try sc.add(latents, try self.perceiverAttn(sc, latents, ctx, l));
            latents = try sc.add(latents, try self.perceiverFF(sc, latents, l));
        }
        return sc.rms(latents, self.perc_norm, RMS_EPS);
    }

    /// Latents attend to [latents; context] (perceiver.py `PerceiverAttention.__call__` concatenates the latents FIRST).
    fn perceiverAttn(self: *EmoVec, sc: *Scope, x: Array, context: Array, l: *const PerceiverLayer) !Array {
        const heads: c_int = @intCast(self.emo_heads);
        const hd: c_int = @intCast(self.perc_hd);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.perc_hd)));
        const nl: c_int = @intCast(mlx.getShape(x)[1]);
        const kv_len: c_int = nl + @as(c_int, @intCast(mlx.getShape(context)[1]));

        const kv_in = try sc.concat(&.{ x, context }, 1);
        const q3 = try sc.matmul(x, try sc.transpose(l.q_w, &.{ 1, 0 }));
        const k3 = try sc.matmul(kv_in, try sc.transpose(l.k_w, &.{ 1, 0 }));
        const v3 = try sc.matmul(kv_in, try sc.transpose(l.v_w, &.{ 1, 0 }));

        const q4 = try sc.transpose(try sc.reshape(q3, &.{ 1, nl, heads, hd }), &.{ 0, 2, 1, 3 });
        const k4 = try sc.transpose(try sc.reshape(k3, &.{ 1, kv_len, heads, hd }), &.{ 0, 2, 1, 3 });
        const v4 = try sc.transpose(try sc.reshape(v3, &.{ 1, kv_len, heads, hd }), &.{ 0, 2, 1, 3 });

        var scores = try sc.matmul(q4, try sc.transpose(k4, &.{ 0, 1, 3, 2 }));
        scores = try sc.mulS(scores, scale);
        const attn = try sc.softmax(scores, -1);
        var out = try sc.matmul(attn, v4);
        out = try sc.transpose(out, &.{ 0, 2, 1, 3 });
        out = try sc.reshape(out, &.{ 1, nl, @as(c_int, @intCast(self.perc_inner)) });
        return sc.matmul(out, try sc.transpose(l.o_w, &.{ 1, 0 }));
    }

    /// GEGLU FF. It runs w_1, then x·GELU_erf(gate), then w_2 (perceiver.py GEGLU, exact GELU).
    fn perceiverFF(self: *EmoVec, sc: *Scope, x: Array, l: *const PerceiverLayer) !Array {
        const geglu_c: c_int = @intCast(self.geglu);
        var h = try sc.lin(x, l.w1_w, l.w1_b);
        const x1 = try sc.slice(h, 2, 0, geglu_c);
        const gate = try sc.slice(h, 2, geglu_c, 2 * geglu_c);
        h = try sc.mul(x1, try sc.geluErf(gate));
        return sc.lin(h, l.w2_w, l.w2_b);
    }
};

const Rng = std.Random.DefaultPrng;

fn subFrames(len: usize) usize {
    if (len < 3) return 0;
    return (len - 3) / 2 + 1;
}

/// Parses one torch-saved tensor out of a `.pt` zip's bytes. torch.save stores the payload uncompressed under
/// a `data/` member as raw little-endian f32 (one storage for a bare tensor). The pickle member only names
/// dtype/shape, which the requested element count pins. A size disagreement is refused, never half-read.
/// Sizes come from the central directory. torch writes ZIP64 locals whose size fields are zero (feat1.pt is
/// the proof), and pads entries to 64-byte alignment with zeros.
fn parsePtMatrix(alloc: std.mem.Allocator, bytes: []const u8, expect_elems: usize) ![]f32 {
    if (bytes.len < 4 or !std.mem.eql(u8, bytes[0..4], "PK\x03\x04")) return error.BadEmotionMatrix;
    const expect_bytes = expect_elems * 4;
    var best: ?[]const u8 = null;
    var cdir: usize = 0;
    while (std.mem.indexOfPos(u8, bytes, cdir, "PK\x01\x02")) |cd| {
        cdir = cd + 4;
        const usize_ = std.mem.readInt(u32, bytes[cd + 24 ..][0..4], .little);
        const name_len = std.mem.readInt(u16, bytes[cd + 28 ..][0..2], .little);
        const lfh_at = std.mem.readInt(u32, bytes[cd + 42 ..][0..4], .little);
        const member_name = bytes[cd + 46 ..][0..name_len];
        if (usize_ == 0) continue;
        if (best != null and usize_ <= best.?.len) continue;
        // The payload sits after the entry's LOCAL header. Take the local name/extra lengths, not the central
        // ones, because torch varies the extra field between them.
        if (lfh_at + 30 > bytes.len or !std.mem.eql(u8, bytes[lfh_at..][0..4], "PK\x03\x04")) continue;
        const data_at = lfh_at + 30 +
            @as(usize, std.mem.readInt(u16, bytes[lfh_at + 26 ..][0..2], .little)) +
            @as(usize, std.mem.readInt(u16, bytes[lfh_at + 28 ..][0..2], .little));
        if (data_at + usize_ > bytes.len) continue;
        const member = bytes[data_at..][0..usize_];
        if (std.mem.indexOf(u8, member_name, "data/") != null and (best == null or member.len > best.?.len)) {
            best = member;
        }
    }
    const member = best orelse return error.BadEmotionMatrix;
    if (member.len != expect_bytes) return error.BadEmotionMatrix;
    const out = try alloc.alloc(f32, expect_elems);
    errdefer alloc.free(out);
    for (out, 0..) |*v, i| {
        v.* = @bitCast(std.mem.readInt(u32, member[i * 4 ..][0..4], .little));
    }
    return out;
}

fn loadPtMatrix(io: std.Io, alloc: std.mem.Allocator, model_dir: []const u8, name: []const u8, expect_elems: usize) ![]f32 {
    const path = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ model_dir, name });
    defer alloc.free(path);
    const f = std.Io.Dir.openFileAbsolute(io, path, .{}) catch |e| switch (e) {
        error.FileNotFound => return error.FileNotFound,
        else => return e,
    };
    defer f.close(io);
    var rb: [4096]u8 = undefined;
    var rs = f.reader(io, &rb);
    const bytes = try rs.interface.allocRemaining(alloc, .limited(64 << 20));
    defer alloc.free(bytes);
    return parsePtMatrix(alloc, bytes, expect_elems);
}

const fixture = @import("fixture.zig");
const testing = std.testing;

test "clampEmoWeight: the [0, 1.2] ceiling matches normalize_emotion_input" {
    try testing.expectEqual(@as(f32, 0.0), clampEmoWeight(-0.5));
    try testing.expectEqual(@as(f32, 1.2), clampEmoWeight(5.0));
    try testing.expectEqual(@as(f32, 0.7), clampEmoWeight(0.7));
}

test "clampEmoAlpha: emo_alpha is clamped to [0, 1] before scaling (generate_v25.py:349)" {
    try testing.expectEqual(@as(f32, 0.0), clampEmoAlpha(-2.0));
    try testing.expectEqual(@as(f32, 1.0), clampEmoAlpha(1.5));
    try testing.expectEqual(@as(f32, 0.6), clampEmoAlpha(0.6));
}

test "cosineArgmax: picks the row most aligned with the style, first max wins" {
    const rows = [_]f32{ 1, 0, 0, 1, 0.9, 0.1 };
    const style = [_]f32{ 0.9, 0.1 };
    try testing.expectEqual(@as(usize, 2), cosineArgmax(&style, &rows, 3, 2));
    const zero = [_]f32{ 0, 0 };
    try testing.expectEqual(@as(usize, 0), cosineArgmax(&zero, &rows, 3, 2));
}

test "blendRows: weighted sum over selected rows per category" {
    const emo = [_]f32{ 1, 0, 0, 1, 2, 2 };
    const offsets = [_]usize{ 0, 2 };
    const selected = [_]usize{ 1, 0 };
    const weights = [_]f32{ 0.5, 0.25 };
    var out: [2]f32 = undefined;
    blendRows(&emo, 2, &offsets, &selected, &weights, &out);
    try testing.expectEqual(@as(f32, 0.5), out[0]);
    try testing.expectEqual(@as(f32, 1.0), out[1]);
}

test "parsePtMatrix: reads the largest data member of a torch-style zip, refuses size drift" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const payload = [_]f32{ 1.5, -2.5, 3.25, 0.125 };
    const entries = [_]fixture.Npy{
        .{ .name = "archive/data.pkl", .bytes = "pickle junk here" },
        .{ .name = "archive/data/0", .bytes = std.mem.sliceAsBytes(&payload) },
        .{ .name = "archive/version", .bytes = "3" },
    };
    const zip = try fixture.zipStore(alloc, &entries);

    const got = try parsePtMatrix(alloc, zip, 4);
    try testing.expectEqualSlices(f32, &payload, got);
    try testing.expectError(error.BadEmotionMatrix, parsePtMatrix(alloc, zip, 3));
    try testing.expectError(error.BadEmotionMatrix, parsePtMatrix(alloc, "not a zip", 4));
}

test "subFrames: stride-2 k3 conv frame math is floor((len−3)/2)+1" {
    try testing.expectEqual(@as(usize, 0), subFrames(0));
    try testing.expectEqual(@as(usize, 0), subFrames(2));
    try testing.expectEqual(@as(usize, 1), subFrames(3));
    try testing.expectEqual(@as(usize, 1), subFrames(4));
    try testing.expectEqual(@as(usize, 511), subFrames(1024));
}

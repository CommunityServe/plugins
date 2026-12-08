//! W2V-BERT 2.0's conformer front, the speaker conditioning of an IndexTTS-2.5 reference clip. It is the feature
//! projection and encoder layers 0..=16 of `windextts_mlx/models/w2v2_bert.py` (baicai-1145/WIndexTTS,
//! Apache-2.0), op for op on mlx-c but for the convolution module's order. That file zeroes the padding frames
//! before its layer norm and `ConvModule` after it (the transformers order).
//! `indextts_fe.py::Frontend.extract_spk_cond` casts the SeamlessM4T featurizer's `[B, T, 160]` frames to the
//! weights' dtype, runs up to `W2V_LAYER` (17; the seam's `hidden_states[17]` counts the feature projection as 0,
//! so encoder layers 0..=16) and reads the result as the cache's `spk_cond_emb`.
//!
//! Dtype follows the reference, not a choice of this port. The f32 attention mask (`mx.where` of two Python
//! scalars is f32) is added to f16 attention scores, so layer 0's attention returns f32 and every tensor after it
//! is f32 with f16 weights. mlx promotes on its own, so it is enough to give its ops the operands the reference
//! gives them. A Python scalar is weakly typed there and takes the dtype of the array it is combined with.
//! `Scope.scalarLike` builds that scalar here. `Scope.addS` and `Scope.mulS` make an f32 scalar instead, which
//! would widen an f16 operand, so they are not used.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const Scope = @import("mlx_serve").mlx_scope.Scope;
const log = @import("mlx_serve").log;
const Weights = @import("mlx_serve").weights.load.Weights;
const util = @import("nn_util.zig");

const A = mlx.mlx_array;
const expand = util.expand;
const isFloat = util.isFloat;
const fmtShape = util.fmtShape;
/// The weight handles this model owns: the feature projection's four, then 32 per encoder layer.
const Handles = util.Owned(tensor_count);

/// The widths `Wav2Vec2BertConformer` is built with: `hs=1024, layers=24, heads=16, is_=4096, k=31, inp=160,
/// left=64, right=8, eps=1e-5`.
pub const hidden: c_int = 1024;
const inner: c_int = 4096;
const heads: c_int = 16;
const head_dim: c_int = @divExact(hidden, heads);
const kernel: c_int = 31;
const input_dim: c_int = 160;
const left_buckets: c_int = 64;
const right_buckets: c_int = 8;
const eps: f32 = 1e-5;
/// The encoder layers the seam runs. `Wav2Vec2BertConformer.__call__` returns once `return_layer == i + 1`, and
/// `W2V_LAYER` of `indextts_fe.py` is 17 (the seam's `hidden_states[17]` counts the feature projection as 0).
pub const layers = 17;
const tensors_per_layer = 32;
const tensor_count = 4 + layers * tensors_per_layer;

/// `nn.Linear`: weight `[out, in]`, bias `[out]`; `__call__` is `mx.addmm(bias, x, weight.T)`.
pub const Linear = struct {
    w: A,
    b: A,

    pub fn forward(self: *const Linear, sc: *Scope, x: A) !A {
        const w_t = try sc.transpose(self.w, &.{ 1, 0 });
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_addmm(&o, self.b, x, w_t, 1, 1, sc.s), &o);
    }
};

/// `nn.LayerNorm(hs, eps)`: `mx.fast.layer_norm(x, weight, bias, eps)`.
pub const LayerNorm = struct {
    w: A,
    b: A,

    pub fn forward(self: *const LayerNorm, sc: *Scope, x: A) !A {
        return sc.layerNorm(x, self.w, self.b, eps);
    }
};

/// `Wav2Vec2BertFeedForward.__call__`: `output_dense(sigmoid(z) * z)` with `z = intermediate_dense(x)`.
pub const FeedForward = struct {
    intermediate: Linear,
    output: Linear,

    pub fn forward(self: *const FeedForward, sc: *Scope, x: A) !A {
        const z = try self.intermediate.forward(sc, x);
        return self.output.forward(sc, try sc.mul(try sc.sigmoid(z), z));
    }
};

/// `Wav2Vec2BertSelfAttention.__call__`: 16 heads with the bucketed relative-position bias of `distance_embedding`
/// (`relative_key`), an optional additive mask over the keys, then `linear_out`.
pub const SelfAttention = struct {
    /// `[left + right + 1, head_dim]`
    distance_embedding: A,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,

    pub fn forward(self: *const SelfAttention, sc: *Scope, h: A, attention_mask: A) !A {
        const sh = mlx.getShape(h);
        // q, k, v = l(h).reshape(B, T, H, d).transpose(0, 2, 1, 3)
        const q = try sc.heads(try self.q.forward(sc, h), heads, head_dim);
        const k = try sc.heads(try self.k.forward(sc, h), heads, head_dim);
        const v = try sc.heads(try self.v.forward(sc, h), heads, head_dim);
        // d ** 0.5
        const scale = try sc.scalarLike(q, @sqrt(@as(f32, @floatFromInt(head_dim))));
        var s = try sc.div(try sc.matmul(q, try sc.transpose(k, &.{ 0, 1, 3, 2 })), scale);
        // dist = clip(arange(T)[None] - arange(T)[:, None], -left, right): query l against key r is r - l.
        const index = try sc.arange(0, sh[1], 1);
        const dist = try clip(sc, try sc.sub(try expand(sc, index, 0), try expand(sc, index, 1)), -left_buckets, right_buckets);
        const bucket = try sc.add(dist, try sc.keep(mlx.mlx_array_new_int(left_buckets)));
        // de = distance_embedding(dist + left).astype(q.dtype)
        const de = try sc.astype(try sc.take(self.distance_embedding, bucket), mlx.mlx_array_dtype(q));
        s = try sc.add(s, try sc.div(try positionTerm(sc, q, de), scale));
        s = try sc.add(s, attention_mask);
        const o = try sc.matmul(try sc.softmax(s, -1), v);
        // linear_out(o.transpose(0, 2, 1, 3).reshape(B, T, -1))
        return self.out.forward(sc, try sc.merge(o));
    }
};

/// `Wav2Vec2BertConvolutionModule.forward`: layer norm, padding frames zeroed (the transformers order: the norm
/// first, then `masked_fill`, so the convolution gets exact zeros there), a pointwise GLU, a causal depthwise
/// convolution (k = 31) with its layer norm and a swish, and the second pointwise convolution.
pub const ConvModule = struct {
    layer_norm: LayerNorm,
    /// `[2 * hidden, 1, hidden]`
    pointwise_conv1: A,
    /// `[hidden, kernel, 1]`, `groups = hidden`
    depthwise_conv: A,
    depthwise_layer_norm: LayerNorm,
    /// `[hidden, 1, hidden]`
    pointwise_conv2: A,

    pub fn forward(self: *const ConvModule, sc: *Scope, x_in: A, conv_mask: A) !A {
        var x = try self.layer_norm.forward(sc, x_in);
        x = try whereZero(sc, try expand(sc, conv_mask, 2), x);
        x = try glu(sc, try conv1d(sc, x, self.pointwise_conv1, 1));
        x = try padCausal(sc, x, kernel - 1);
        const d = try self.depthwise_layer_norm.forward(sc, try conv1d(sc, x, self.depthwise_conv, hidden));
        return conv1d(sc, try sc.mul(try sc.sigmoid(d), d), self.pointwise_conv2, 1);
    }
};

/// `Wav2Vec2BertEncoderLayer.__call__`, the macaron order of the batch-norm-free conformer as written: half-residual
/// feed-forward, relative-position attention, convolution module, half-residual feed-forward, then the final layer norm.
pub const EncoderLayer = struct {
    ffn1: FeedForward,
    ffn2: FeedForward,
    ffn1_layer_norm: LayerNorm,
    self_attn_layer_norm: LayerNorm,
    ffn2_layer_norm: LayerNorm,
    final_layer_norm: LayerNorm,
    self_attn: SelfAttention,
    conv_module: ConvModule,

    pub fn forward(self: *const EncoderLayer, sc: *Scope, x_in: A, attention_mask: A, conv_mask: A) !A {
        var x = try sc.add(x_in, try sc.mulLike(try self.ffn1.forward(sc, try self.ffn1_layer_norm.forward(sc, x_in)), 0.5));
        x = try sc.add(x, try self.self_attn.forward(sc, try self.self_attn_layer_norm.forward(sc, x), attention_mask));
        x = try sc.add(x, try self.conv_module.forward(sc, x, conv_mask));
        const y = try sc.mulLike(try self.ffn2.forward(sc, try self.ffn2_layer_norm.forward(sc, x)), 0.5);
        return self.final_layer_norm.forward(sc, try sc.add(x, y));
    }
};

pub const W2VBert = struct {
    /// `feature_projection.layer_norm`
    fp_layer_norm: LayerNorm,
    /// `feature_projection.projection`
    fp_projection: Linear,
    /// `encoder_layers.0` .. `encoder_layers.16`
    enc: [layers]EncoderLayer,
    owned: Handles,

    /// The weights the first 17 layers declare, as `load_into` selects them (the file's `encoder_layers.17..23` are
    /// never read).
    pub fn load(w: *const Weights) !W2VBert {
        var owned = Handles{};
        errdefer owned.deinit();
        const fp = [_]c_int{input_dim};
        const fp_layer_norm = LayerNorm{
            .w = try owned.take(w, .{ "feature_projection", "layer_norm", "weight" }, &fp),
            .b = try owned.take(w, .{ "feature_projection", "layer_norm", "bias" }, &fp),
        };
        const fp_projection = try loadLinear(&owned, w, .{ "feature_projection", "projection" }, .{ hidden, input_dim });
        var enc: [layers]EncoderLayer = undefined;
        for (&enc, 0..) |*layer, i| layer.* = try loadLayer(&owned, w, i);
        try owned.evalAll();
        return .{ .fp_layer_norm = fp_layer_norm, .fp_projection = fp_projection, .enc = enc, .owned = owned };
    }

    /// The model is fixed-size; the handles in `owned` are the only thing to release.
    pub fn deinit(self: *W2VBert, _: std.mem.Allocator) void {
        self.owned.deinit();
    }

    /// `Wav2Vec2BertConformer.__call__(input_features, attention_mask, return_layer=17)`: `feat` `[B, T, 160]` as
    /// float (cast to the weights' float16 first), `mask` `[B, T]` int32 (1 = a frame, 0 = padding), the layer-17
    /// hidden states `[B, T, 1024]` as float32, kept in `sc`. Each encoder layer runs in a scope of its own and is
    /// evaluated before its temporaries go, as the reference's per-layer `mx.eval(h)` does.
    pub fn run(self: *const W2VBert, sc: *Scope, feat: A, mask: A) !A {
        const fs = mlx.getShape(feat);
        const fdt = mlx.mlx_array_dtype(feat);
        var b1: [64]u8 = undefined;
        if (fs.len != 3 or fs[1] < 1 or fs[2] != input_dim or !isFloat(fdt)) {
            log.err("[indextts] w2v_bert features are {s} {s}, expected float [B, T, 160] with T >= 1\n", .{ @tagName(fdt), fmtShape(&b1, fs) });
            return error.BadW2vFeatures;
        }
        const ms = mlx.getShape(mask);
        const mdt = mlx.mlx_array_dtype(mask);
        if (ms.len != 2 or ms[0] != fs[0] or ms[1] != fs[1] or mdt != .int32) {
            log.err("[indextts] w2v_bert mask is {s} {s}, expected int32 [B, T] with the features' B and T\n", .{ @tagName(mdt), fmtShape(&b1, ms) });
            return error.BadW2vMask;
        }
        var h: A = undefined;
        {
            var sub = Scope.init(sc.a, sc.s);
            defer sub.deinit();
            const x = try sub.astype(feat, .float16);
            const y = try self.fp_projection.forward(&sub, try self.fp_layer_norm.forward(&sub, x));
            h = sub.out(try whereZero(&sub, try expand(&sub, mask, 2), y));
        }
        errdefer _ = mlx.mlx_array_free(h);
        const attn_mask = try attentionMask(sc, mask, fs[0], fs[1]);
        for (&self.enc) |*layer| {
            var sub = Scope.init(sc.a, sc.s);
            defer sub.deinit();
            const y = sub.out(try layer.forward(&sub, h, attn_mask, mask));
            errdefer _ = mlx.mlx_array_free(y);
            try mlx.check(mlx.mlx_array_eval(y));
            _ = mlx.mlx_array_free(h);
            h = y;
        }
        const out = try sc.astype(h, .float32);
        _ = mlx.mlx_array_free(h);
        return out;
    }
};

fn loadLinear(o: *Handles, w: *const Weights, path: anytype, dims: [2]c_int) !Linear {
    return .{
        .w = try o.take(w, .{ path, "weight" }, &dims),
        .b = try o.take(w, .{ path, "bias" }, &.{dims[0]}),
    };
}

fn loadNorm(o: *Handles, w: *const Weights, path: anytype) !LayerNorm {
    const dims = [_]c_int{hidden};
    return .{
        .w = try o.take(w, .{ path, "weight" }, &dims),
        .b = try o.take(w, .{ path, "bias" }, &dims),
    };
}

/// `Wav2Vec2BertEncoderLayer(hs, is_, heads, k, left, right, eps)`, layer `i`.
fn loadLayer(o: *Handles, w: *const Weights, i: usize) !EncoderLayer {
    const two_hidden = [_]c_int{ 2 * hidden, 1, hidden };
    const hidden_1 = [_]c_int{ hidden, 1, hidden };
    const depthwise = [_]c_int{ hidden, kernel, 1 };
    const bucket = [_]c_int{ left_buckets + right_buckets + 1, head_dim };
    const square = [2]c_int{ hidden, hidden };
    return .{
        .ffn1 = .{
            .intermediate = try loadLinear(o, w, .{ "encoder_layers", i, "ffn1", "intermediate_dense" }, .{ inner, hidden }),
            .output = try loadLinear(o, w, .{ "encoder_layers", i, "ffn1", "output_dense" }, .{ hidden, inner }),
        },
        .ffn2 = .{
            .intermediate = try loadLinear(o, w, .{ "encoder_layers", i, "ffn2", "intermediate_dense" }, .{ inner, hidden }),
            .output = try loadLinear(o, w, .{ "encoder_layers", i, "ffn2", "output_dense" }, .{ hidden, inner }),
        },
        .ffn1_layer_norm = try loadNorm(o, w, .{ "encoder_layers", i, "ffn1_layer_norm" }),
        .self_attn_layer_norm = try loadNorm(o, w, .{ "encoder_layers", i, "self_attn_layer_norm" }),
        .ffn2_layer_norm = try loadNorm(o, w, .{ "encoder_layers", i, "ffn2_layer_norm" }),
        .final_layer_norm = try loadNorm(o, w, .{ "encoder_layers", i, "final_layer_norm" }),
        .self_attn = .{
            .distance_embedding = try o.take(w, .{ "encoder_layers", i, "self_attn", "distance_embedding", "weight" }, &bucket),
            .q = try loadLinear(o, w, .{ "encoder_layers", i, "self_attn", "linear_q" }, square),
            .k = try loadLinear(o, w, .{ "encoder_layers", i, "self_attn", "linear_k" }, square),
            .v = try loadLinear(o, w, .{ "encoder_layers", i, "self_attn", "linear_v" }, square),
            .out = try loadLinear(o, w, .{ "encoder_layers", i, "self_attn", "linear_out" }, square),
        },
        .conv_module = .{
            .layer_norm = try loadNorm(o, w, .{ "encoder_layers", i, "conv_module", "layer_norm" }),
            .pointwise_conv1 = try o.take(w, .{ "encoder_layers", i, "conv_module", "pointwise_conv1", "weight" }, &two_hidden),
            .depthwise_conv = try o.take(w, .{ "encoder_layers", i, "conv_module", "depthwise_conv", "weight" }, &depthwise),
            .depthwise_layer_norm = try loadNorm(o, w, .{ "encoder_layers", i, "conv_module", "depthwise_layer_norm" }),
            .pointwise_conv2 = try o.take(w, .{ "encoder_layers", i, "conv_module", "pointwise_conv2", "weight" }, &hidden_1),
        },
    };
}

/// `mx.where(mask[..., None], x, 0.0)`. The scalar takes `x`'s dtype, as the Python literal does.
pub fn whereZero(sc: *Scope, cond: A, x: A) !A {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_where(&o, cond, x, try sc.scalarLike(x, 0), sc.s), &o);
}

/// The additive `attention_mask` of `Wav2Vec2BertConformer.__call__`: `mask[:, None, None, :]` as 0 for the keys to
/// attend and `mx.finfo(float16).min` for the padding, broadcast to `[B, 1, T, T]`. Both `mx.where` branches are
/// Python floats, so the mask is f32, whatever `h` it is added to.
pub fn attentionMask(sc: *Scope, mask: A, b: c_int, t: c_int) !A {
    const keys = try expand(sc, try expand(sc, mask, 1), 1);
    var o = mlx.mlx_array_new();
    const m = try sc.res(mlx.mlx_where(&o, keys, try sc.scalar(0.0), try sc.scalar(-65504.0), sc.s), &o);
    return sc.broadcast(m, &.{ b, 1, t, t });
}

/// `mx.einsum("bhld,lrd->bhlr", q, de)`: the distance embedding's term of every (query, key) score.
fn positionTerm(sc: *Scope, q: A, de: A) !A {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_vector_array_append_value(vec, q));
    try mlx.check(mlx.mlx_vector_array_append_value(vec, de));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_einsum(&o, "bhld,lrd->bhlr", vec, sc.s), &o);
}

/// `mx.clip(x, lo, hi)` on int32, the bounds int32 scalars as the Python ints are.
fn clip(sc: *Scope, x: A, lo: c_int, hi: c_int) !A {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_clip(&o, x, try sc.keep(mlx.mlx_array_new_int(lo)), try sc.keep(mlx.mlx_array_new_int(hi)), sc.s), &o);
}

/// `_glu(x)` on `[B, T, 2h]` (`F.glu`, dim -1): `a * sigmoid(b)` over the two halves of the last axis.
fn glu(sc: *Scope, x: A) !A {
    const half = @divExact(mlx.getShape(x)[2], 2);
    const a = try sc.slice(x, 2, 0, half);
    return sc.mul(a, try sc.sigmoid(try sc.slice(x, 2, half, 2 * half)));
}

/// `nn.Conv1d` at stride 1 and no padding, with its `groups` (`pointwise_conv*` are 1, `depthwise_conv` is `hidden`).
fn conv1d(sc: *Scope, x: A, w: A, groups: c_int) !A {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_conv1d(&o, x, w, 1, 0, 1, groups, sc.s), &o);
}

/// `mx.pad(x, [(0, 0), (count, 0), (0, 0)])`: `count` zero frames before the first, the causal left-pad.
fn padCausal(sc: *Scope, x: A, count: c_int) !A {
    const axes = [_]c_int{1};
    const low = [_]c_int{count};
    const high = [_]c_int{0};
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_pad(&o, x, &axes, 1, &low, 1, &high, 1, try sc.scalarLike(x, 0), "constant", sc.s), &o);
}

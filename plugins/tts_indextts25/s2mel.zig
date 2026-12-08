//! S2Mel covers stages 6 and 7. The length regulator turns the codec latent into the target-frame conditioning,
//! then the DiT-CFM Euler sampler draws the 80-band mel.
//!
//! Port of `s2mel.py`, `cfm.py` (inference + solve_euler), `dit.py` (TimestepEmbedder,
//! AdaptiveLayerNorm, interleaved-pair RoPE, U-ViT skips, SwiGLU), `length_regulator.py` (sequential
//! InterpolateRegulator) and `wavenet.py` (WN gated tanh·sigmoid, SConv1d dilations). The reference's
//! `zero_prompt_speech_token`, `style_as_token` and `time_as_token` are false, so none is ported.

const std = @import("std");
const log = @import("mlx_serve").log;
const mlx = @import("mlx_serve").mlx;
const mlx_scope = @import("mlx_serve").mlx_scope;
const config = @import("config.zig");
const weights_mod = @import("mlx_serve").weights.load;
const common = @import("common.zig");
const ops = @import("mlx_serve").mlx_ops;
const rope = @import("mlx_serve").blocks.dit.rope;

const Array = mlx.mlx_array;
const S = mlx.mlx_stream;
const Scope = mlx_scope.Scope;
const Weights = weights_mod.Weights;
const Lin = common.Lin;
const expandDims = common.expandDims;
const key = common.key;
const freeArr = common.freeArr;
const none = common.none;

/// generate_v25.py:458's fixed interp factor.
const interp_mul: f64 = 1.72;
/// TimestepEmbedder: frequency_embedding_size 256 (half 128), scale 1000, max_period 10000.
const t_freq_half: c_int = 128;
/// DiT RMSNorm eps (dit.py norm_eps).
const rms_eps: f32 = 1e-5;
/// FinalLayer's non-affine LayerNorm eps (dit.py FinalLayer._layer_norm).
const final_ln_eps: f32 = 1e-6;
/// InterpolateRegulator GroupNorm eps.
const gn_eps: f32 = 1e-5;

/// DiT blocks, or WaveNet layers, built between two `mx.eval`s.
const eval_every: usize = 4;

const AdaLN = struct {
    norm_w: Array = none,
    proj: Lin = .{},
};

const TEmb = struct {
    l1: Lin = .{},
    l2: Lin = .{},
    freqs: Array = none,
};

const DiTLayer = struct {
    wqkv: Array = none,
    wo: Array = none,
    attn: AdaLN = .{},
    ffn: AdaLN = .{},
    w1: Array = none,
    w2: Array = none,
    w3: Array = none,
    skip_in: Lin = .{},
};

/// One scanned length-regulator entry: a conv (3-D weight) or a GroupNorm affine (1-D weight).
const LrEntry = union(enum) {
    conv: Lin,
    gn: Lin,
};

const WnLayer = struct {
    in_w: Array = none,
    in_b: Array = none,
    rs_w: Array = none,
    rs_b: Array = none,
    rs_out: u32 = 0,
};

/// A pack tensor retained as f32. The float32 conversion is evaluated before return. Norm affines and the
/// embedder freqs multiply f32 activations.
fn ownF32Resident(o: *common.Owned, w: *const Weights, key_str: []const u8, s: S) !Array {
    const out = try o.ownF32(w, key_str, s);
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

/// The timestep embedders are `cfm.estimator.t_embedder*` on real packs; the conformance fixture writes them
/// bare. Try the prefix first, then the bare name.
fn tKey(w: *const Weights, comptime key_str: []const u8) []const u8 {
    const prefixed = "cfm.estimator." ++ key_str;
    return if (w.get(prefixed) != null) prefixed else key_str;
}

/// `ownF32Resident`, then the shape gate by name. The float32 conversion is evaluated before return.
fn ownF32ShapedResident(o: *common.Owned, w: *const Weights, key_str: []const u8, want: []const u64, s: S) !Array {
    const out = try ownF32Resident(o, w, key_str, s);
    try o.check(out, key_str, want);
    return out;
}

/// The reference's target length: max(1, int(codes · 1.72 · duration_factor)); python int() truncates. The
/// factor stays a double because 250 frames at 0.7 are exactly 301 and a float32 0.7 gives 300.
pub fn targetLength(latent_len: usize, duration_factor: f64) usize {
    const raw = @min(@as(f64, @floatFromInt(latent_len)) * interp_mul * duration_factor, 1e15);
    if (!(raw >= 1.0)) return 1; // a non-finite factor as well
    return @intFromFloat(raw);
}

/// An array stacked from host f32 scalars, one per row: the two CFG timesteps, or one without CFG.
fn stackScalars(sc: *Scope, vals: []const f32) !Array {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (vals) |v| {
        const a = mlx.mlx_array_new_float(v);
        _ = mlx.mlx_vector_array_append_value(vec, a);
        _ = mlx.mlx_array_free(a);
    }
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_stack_axis(&o, vec, 0, sc.s), &o);
}

/// `mx.eval([a, b])`. Both materialize before the layer scope that holds their inputs frees them.
fn evalPair(a: Array, b: Array) !void {
    var items = [_]Array{ a, b };
    const v = mlx.mlx_vector_array_new_data(&items, items.len);
    defer _ = mlx.mlx_vector_array_free(v);
    try mlx.check(mlx.mlx_eval(v));
}

pub const S2Mel = struct {
    cfg: *const config.Config,
    alloc: std.mem.Allocator,
    o: common.Owned,

    lr_proj: Lin = .{},
    lr: []LrEntry = &.{},
    cond_projection: Lin = .{},
    merge: Lin = .{},
    t_emb1: TEmb = .{},
    t_emb2: TEmb = .{},
    rope_freqs: Array = none, // (hd/2,) f32, recomputed host-side at load
    rope_freqs_host: []f32 = &.{},
    layers: []DiTLayer = &.{},
    final_norm: AdaLN = .{},
    skip_linear: Lin = .{},
    res_projection: Lin = .{},
    conv1: Lin = .{},
    conv2_w: Array = none,
    conv2_b: Array = none,
    final_adaln: Lin = .{},
    final_out: Lin = .{},
    ln_ones: Array = none,
    ln_zeros: Array = none,
    wn_cond_w: Array = none,
    wn_cond_b: Array = none,
    wn_layers: []WnLayer = &.{},

    fn release(self: *S2Mel) void {
        self.o.deinit();
        if (self.rope_freqs_host.len > 0) self.alloc.free(self.rope_freqs_host);
        if (self.lr.len > 0) self.alloc.free(self.lr);
        if (self.layers.len > 0) self.alloc.free(self.layers);
        if (self.wn_layers.len > 0) self.alloc.free(self.wn_layers);
        self.* = .{ .cfg = self.cfg, .alloc = self.alloc, .o = self.o };
    }

    /// Loads length_regulator.*, cfm.estimator.* (DiT `depth` blocks, RoPE hd64, U-ViT skips, WaveNet
    /// `wavenet_layers`×k5) from the pack's `s2mel.safetensors` view.
    pub fn load(alloc: std.mem.Allocator, w: *const Weights, s: S, cfg: *const config.Config) !S2Mel {
        var self = S2Mel{ .cfg = cfg, .alloc = alloc, .o = .{ .tag = "s2mel", .alloc = alloc } };
        errdefer self.release();
        const o = &self.o;

        const hid: u64 = cfg.s2mel_hidden;
        const wn: u64 = cfg.wavenet_hidden;
        const mel_b: u64 = cfg.mel_bands;
        const sty: u64 = cfg.style_dim;
        const lr_ch: u64 = cfg.length_channels;
        // The published config carries no ff width. dit.py sizes the SwiGLU pair at 8/3 × hidden, truncated,
        // then rounded up to a multiple of 256. The result is 3× hidden at the published 512. Any other width
        // fails the shape gate by name.
        const ff: u64 = 3 * @as(u64, cfg.s2mel_hidden);
        if (cfg.s2mel_depth > 16) {
            log.err("[indextts] s2mel: depth {d} exceeds the U-ViT skip stack, refusing\n", .{cfg.s2mel_depth});
            return error.UnsupportedIndexttsGeometry;
        }

        var kb: [96]u8 = undefined;

        self.lr_proj = try o.lin(w, "length_regulator.content_in_proj", &.{ lr_ch, cfg.length_in }, &.{lr_ch});

        // The reference module list is [conv, GN, Mish]·k + a final conv, and the Mish slots carry no tensors.
        // The published pack's indices are 0,1,3,4,6,7,9,10,12.
        var last_lr: ?u32 = null;
        var lr_i: u32 = 0;
        while (lr_i < 64) : (lr_i += 1) {
            if (w.get(key(&kb, "length_regulator.model.{d}.weight", .{lr_i})) != null) last_lr = lr_i;
        }
        const end: u32 = last_lr orelse {
            log.err("[indextts] s2mel: no length_regulator.model entries, refusing\n", .{});
            return error.UnsupportedIndexttsGeometry;
        };
        var n_lr: u32 = 0;
        lr_i = 0;
        while (lr_i <= end) : (lr_i += 1) {
            if (w.get(key(&kb, "length_regulator.model.{d}.weight", .{lr_i})) != null) {
                n_lr += 1;
            } else if (lr_i % 3 != 2) {
                log.err("[indextts] s2mel: length_regulator.model.{d} missing off the Mish rhythm, refusing\n", .{lr_i});
                return error.UnsupportedIndexttsGeometry;
            }
        }
        if (n_lr < 2) {
            log.err("[indextts] s2mel: {d} length_regulator.model entries, refusing\n", .{n_lr});
            return error.UnsupportedIndexttsGeometry;
        }
        self.lr = try alloc.alloc(LrEntry, n_lr);
        var pos: u32 = 0;
        lr_i = 0;
        while (lr_i <= end) : (lr_i += 1) {
            const wk = key(&kb, "length_regulator.model.{d}.weight", .{lr_i});
            const wv = w.get(wk) orelse continue;
            const sh = mlx.getShape(wv);
            const base = wk[0 .. wk.len - ".weight".len];
            if (sh.len == 3) {
                self.lr[pos] = .{ .conv = try o.lin(w, base, &.{ lr_ch, @as(u64, @intCast(sh[1])), lr_ch }, &.{lr_ch}) };
            } else if (sh.len == 1) {
                self.lr[pos] = .{ .gn = try o.lin(w, base, &.{lr_ch}, &.{lr_ch}) };
            } else return o.refuseShape(wk, sh);
            pos += 1;
        }
        inline for (.{ 0, n_lr - 1 }) |edge| {
            switch (self.lr[edge]) {
                .conv => {},
                .gn => {
                    log.err("[indextts] s2mel: length_regulator list edge {d} is a GroupNorm, not a conv, refusing\n", .{edge});
                    return error.UnsupportedIndexttsGeometry;
                },
            }
        }

        self.cond_projection = try o.lin(w, "cfm.estimator.cond_projection", &.{ hid, lr_ch }, &.{hid});
        self.merge = try o.lin(w, "cfm.estimator.cond_x_merge_linear", &.{ hid, hid + 2 * mel_b + sty }, &.{hid});

        self.t_emb1.l1 = .{
            .w = try o.ownShaped(w, tKey(w, "t_embedder.linear1.weight"), &.{ hid, 256 }),
            .b = try o.ownShaped(w, tKey(w, "t_embedder.linear1.bias"), &.{hid}),
        };
        self.t_emb1.l2 = .{
            .w = try o.ownShaped(w, tKey(w, "t_embedder.linear2.weight"), &.{ hid, hid }),
            .b = try o.ownShaped(w, tKey(w, "t_embedder.linear2.bias"), &.{hid}),
        };
        self.t_emb1.freqs = try ownF32ShapedResident(o, w, tKey(w, "t_embedder.freqs"), &.{128}, s);
        self.t_emb2.l1 = .{
            .w = try o.ownShaped(w, tKey(w, "t_embedder2.linear1.weight"), &.{ hid, 256 }),
            .b = try o.ownShaped(w, tKey(w, "t_embedder2.linear1.bias"), &.{hid}),
        };
        self.t_emb2.l2 = .{
            .w = try o.ownShaped(w, tKey(w, "t_embedder2.linear2.weight"), &.{ hid, hid }),
            .b = try o.ownShaped(w, tKey(w, "t_embedder2.linear2.bias"), &.{hid}),
        };
        self.t_emb2.freqs = try ownF32ShapedResident(o, w, tKey(w, "t_embedder2.freqs"), &.{128}, s);

        var n_layers: u32 = 0;
        while (n_layers < 64) : (n_layers += 1) {
            if (w.get(key(&kb, "cfm.estimator.transformer.layers.{d}.attention.wqkv.weight", .{n_layers})) == null) break;
        }
        if (n_layers != cfg.s2mel_depth) {
            log.err("[indextts] s2mel: {d} DiT layers, config states {d}, refusing\n", .{ n_layers, cfg.s2mel_depth });
            return error.UnsupportedIndexttsGeometry;
        }
        self.layers = try alloc.alloc(DiTLayer, n_layers);
        for (0..n_layers) |i| {
            const l = &self.layers[i];
            const p = "cfm.estimator.transformer.layers.{d}.";
            l.wqkv = try o.ownShaped(w, key(&kb, p ++ "attention.wqkv.weight", .{i}), &.{ 3 * hid, hid });
            l.wo = try o.ownShaped(w, key(&kb, p ++ "attention.wo.weight", .{i}), &.{ hid, hid });
            inline for (.{ "attention_norm", "ffn_norm" }) |norm| {
                const a: *AdaLN = if (comptime std.mem.eql(u8, norm, "attention_norm")) &l.attn else &l.ffn;
                a.norm_w = try ownF32ShapedResident(o, w, key(&kb, p ++ norm ++ ".norm.weight", .{i}), &.{hid}, s);
                a.proj = try o.lin(w, key(&kb, p ++ norm ++ ".project_layer", .{i}), &.{ 2 * hid, hid }, &.{2 * hid});
            }
            l.w1 = try o.ownShaped(w, key(&kb, p ++ "feed_forward.w1.weight", .{i}), &.{ ff, hid });
            l.w2 = try o.ownShaped(w, key(&kb, p ++ "feed_forward.w2.weight", .{i}), &.{ hid, ff });
            l.w3 = try o.ownShaped(w, key(&kb, p ++ "feed_forward.w3.weight", .{i}), &.{ ff, hid });
            l.skip_in = try o.lin(w, key(&kb, p ++ "skip_in_linear", .{i}), &.{ hid, 2 * hid }, &.{hid});
        }
        const norm_wk = "cfm.estimator.transformer.norm.norm.weight";
        self.final_norm.norm_w = try ownF32Resident(o, w, norm_wk, s);
        self.final_norm.proj = try o.lin(w, "cfm.estimator.transformer.norm.project_layer", &.{ 2 * hid, hid }, &.{2 * hid});
        try o.check(self.final_norm.norm_w, norm_wk, &.{hid});

        self.skip_linear = try o.lin(w, "cfm.estimator.skip_linear", &.{ hid, hid + mel_b }, &.{hid});
        self.res_projection = try o.lin(w, "cfm.estimator.res_projection", &.{ wn, hid }, &.{wn});
        self.conv1 = try o.lin(w, "cfm.estimator.conv1", &.{ wn, hid }, &.{wn});
        self.conv2_w = try o.ownShaped(w, "cfm.estimator.conv2.weight", &.{ mel_b, 1, wn });
        self.conv2_b = try o.ownShaped(w, "cfm.estimator.conv2.bias", &.{mel_b});
        self.final_adaln = try o.lin(w, "cfm.estimator.final_layer.adaLN_modulation.layers.1", &.{ 2 * wn, wn }, &.{2 * wn});
        self.final_out = try o.lin(w, "cfm.estimator.final_layer.linear", &.{ wn, wn }, &.{wn});
        {
            var o1 = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_ones(&o1, &.{@intCast(wn)}, 1, .float32, s));
            try o.take(o1);
            self.ln_ones = o1;
            var o0 = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_zeros(&o0, &.{@intCast(wn)}, 1, .float32, s));
            try o.take(o0);
            self.ln_zeros = o0;
        }

        var n_wn: u32 = 0;
        while (n_wn < 64) : (n_wn += 1) {
            if (w.get(key(&kb, "cfm.estimator.wavenet.in_layers.{d}.conv.weight", .{n_wn})) == null) break;
        }
        if (n_wn != cfg.wavenet_layers) {
            log.err("[indextts] s2mel: {d} WaveNet layers, config states {d}, refusing\n", .{ n_wn, cfg.wavenet_layers });
            return error.UnsupportedIndexttsGeometry;
        }
        self.wn_cond_w = try o.ownShaped(w, "cfm.estimator.wavenet.cond_layer.conv.weight", &.{ 2 * wn * n_wn, 1, hid });
        self.wn_cond_b = try o.ownShaped(w, "cfm.estimator.wavenet.cond_layer.conv.bias", &.{2 * wn * n_wn});
        self.wn_layers = try alloc.alloc(WnLayer, n_wn);
        for (0..n_wn) |i| {
            const l = &self.wn_layers[i];
            // The res_skip width comes from the tensor. The reference (wavenet.py WN.__call__) splits a layer's
            // res_skip output into res and skip below the last layer and takes the last one whole. This port
            // reads which case a layer is in off its weight's width, 2·wn or wn.
            const wn_key = key(&kb, "cfm.estimator.wavenet.res_skip_layers.{d}.conv.weight", .{i});
            const rsw = w.get(wn_key) orelse {
                log.err("[indextts] s2mel: MISSING WEIGHT {s}\n", .{wn_key});
                return error.MissingIndexttsWeight;
            };
            const rsh = mlx.getShape(rsw);
            if (rsh.len != 3 or (rsh[0] != @as(c_int, @intCast(2 * wn)) and rsh[0] != @as(c_int, @intCast(wn)))) {
                return o.refuseShape(wn_key, rsh);
            }
            l.rs_out = @intCast(rsh[0]);
            l.in_w = try o.ownShaped(w, key(&kb, "cfm.estimator.wavenet.in_layers.{d}.conv.weight", .{i}), &.{ 2 * wn, cfg.wavenet_kernel, wn });
            l.in_b = try o.ownShaped(w, key(&kb, "cfm.estimator.wavenet.in_layers.{d}.conv.bias", .{i}), &.{2 * wn});
            l.rs_w = try o.ownShaped(w, key(&kb, "cfm.estimator.wavenet.res_skip_layers.{d}.conv.weight", .{i}), &.{ l.rs_out, 1, wn });
            l.rs_b = try o.ownShaped(w, key(&kb, "cfm.estimator.wavenet.res_skip_layers.{d}.conv.bias", .{i}), &.{l.rs_out});
        }

        // RoPE freqs (dit.py RotaryPositionEmbedding._precompute_freqs_cis): 1/10000^(2i/hd).
        const hd: usize = cfg.s2mel_hidden / cfg.s2mel_heads;
        if (hd < 2 or hd % 2 != 0) {
            log.err("[indextts] s2mel: head dim {d} unusable for RoPE, refusing\n", .{hd});
            return error.UnsupportedIndexttsGeometry;
        }
        self.rope_freqs_host = try alloc.alloc(f32, hd / 2);
        for (0..hd / 2) |i| {
            const exponent = -@as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(hd));
            self.rope_freqs_host[i] = @floatCast(std.math.pow(f64, 10000, exponent));
        }
        const rsh = [_]c_int{@intCast(hd / 2)};
        self.rope_freqs = mlx.mlx_array_new_data(self.rope_freqs_host.ptr, &rsh, 1, .float32);
        if (self.rope_freqs.ctx == null) return error.MlxFailure;
        try o.take(self.rope_freqs);
        return self;
    }

    pub fn deinit(self: *S2Mel) void {
        self.release();
        self.* = undefined;
    }

    /// InterpolateRegulator GroupNorm (groups 1) over an NCL tensor. The tensor and its affine stay f16, and
    /// the statistics are taken in f32, which departs from the reference. The reference's `x.mean`/`x.var` are
    /// f16 sums over C·L values. On a long segment the sum overflows to inf, the normalized block becomes 0,
    /// and the regulator returns its bias at every frame. The CFM produces a faint stationary noise from that.
    /// Where the reference stays finite, the two agree to the rounding of the mean and the variance.
    fn groupNorm(sc: *Scope, g_w: Array, g_b: Array, x: Array) !Array {
        const sh = mlx.getShape(x);
        const r = try sc.reshape(x, &.{ sh[0], 1, sh[1] * sh[2] });
        const wide = try sc.astype(r, .float32);
        var mo = mlx.mlx_array_new();
        const mean = try sc.res(mlx.mlx_mean_axis(&mo, wide, 2, true, sc.s), &mo);
        var vo = mlx.mlx_array_new();
        const variance = try sc.res(mlx.mlx_var_axis(&vo, wide, 2, true, 0, sc.s), &vo);
        const eps = try sc.scalarLike(variance, gn_eps);
        const denom = try common.sqrt(sc, try sc.add(variance, eps));
        const xn = try sc.reshape(try sc.astype(try sc.div(try sc.sub(wide, mean), denom), mlx.mlx_array_dtype(x)), &.{ sh[0], sh[1], sh[2] });
        const w3 = try expandDims(sc, try expandDims(sc, g_w, 0), 2); // (1,C,1)
        const b3 = try expandDims(sc, try expandDims(sc, g_b, 0), 2);
        return sc.add(try sc.mul(xn, w3), b3);
    }

    /// Mish, length_regulator.py:183: x · tanh(log(1 + exp(x))).
    fn mish(sc: *Scope, x: Array) !Array {
        const le = try ln(sc, try sc.add(try sc.exp(x), try sc.scalarLike(x, 1)));
        return sc.mul(x, try sc.tanh(le));
    }

    /// Elementwise min/max helpers (Scope lacks them; length_regulator.py clips the gather ids).
    fn minimum(sc: *Scope, x: Array, y: Array) !Array {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_minimum(&o, x, y, sc.s), &o);
    }

    fn maximum(sc: *Scope, x: Array, y: Array) !Array {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_maximum(&o, x, y, sc.s), &o);
    }

    fn ln(sc: *Scope, x: Array) !Array {
        var o = mlx.mlx_array_new();
        return sc.res(mlx.mlx_log(&o, x, sc.s), &o);
    }

    /// np.pad(mode="reflect") on the time axis of an NLC tensor, built from device-side mirror slices. wavenet.py
    /// `_pad1d` defaults to this mode. The reference notes that this MLX has no reflect pad mode, so this port
    /// trusts no mode string. Left reads x[p..1] reversed, and right reads x[T-2..T-1-p] reversed.
    fn reflectPad1d(sc: *Scope, x_nlc: Array, p: i32) !Array {
        if (p <= 0) return x_nlc;
        const t_len = mlx.getShape(x_nlc)[1];
        const lo = try sc.keep(mlx.mlx_array_new_int(p));
        const hi = try sc.keep(mlx.mlx_array_new_int(@intCast(t_len - 2)));
        const rr = try sc.arange(0, p, 1);
        const left_ids = try sc.sub(lo, rr);
        const right_ids = try sc.sub(hi, rr);
        const left = try sc.takeAxis(x_nlc, left_ids, 1);
        const right = try sc.takeAxis(x_nlc, right_ids, 1);
        return sc.concat(&.{ left, x_nlc, right }, 1);
    }

    /// Stage 6: cond plus prompt gives mu (1, Tm+L, 512) f32. `latent` is codec_dec.decode's output.
    /// `prompt_condition` (1,Tm,512) is the speaker cache's. `duration_factor` scales the target length
    /// (request default 1.0).
    pub fn project(self: *S2Mel, latent: Array, prompt_condition: Array, duration_factor: f64, s: S) !Array {
        const sh = mlx.getShape(latent);
        if (sh.len != 3 or sh[0] != 1 or sh[1] <= 0 or sh[2] != @as(c_int, @intCast(self.cfg.length_in))) {
            log.err("[indextts] s2mel project: latent shape {any} vs length_in {d}\n", .{ sh, self.cfg.length_in });
            return error.UnsupportedIndexttsGeometry;
        }
        {
            const psh = mlx.getShape(prompt_condition);
            if (psh.len != 3 or psh[0] != 1 or psh[2] != @as(c_int, @intCast(self.cfg.length_channels))) {
                log.err("[indextts] s2mel project: prompt shape {any} vs length_channels {d}\n", .{ psh, self.cfg.length_channels });
                return error.UnsupportedIndexttsGeometry;
            }
        }
        const lat_len: usize = @intCast(sh[1]);
        var sc = Scope.init(self.alloc, s);
        defer sc.deinit();

        const x = try sc.lin(latent, self.lr_proj.w, self.lr_proj.b);
        const target = targetLength(lat_len, duration_factor);
        if (target > config.max_generated_frames) return error.MelTooLong;

        // Nearest-neighbor upsample (length_regulator.py:208-228), computed on the device as the reference does:
        // indices = clip(arange(L) · L_lat/L as int32, 0, L_lat-1), gathered on the time axis.
        var ao = mlx.mlx_array_new();
        const ar = try sc.res(mlx.mlx_arange(&ao, 0, @floatFromInt(target), 1, .float32, sc.s), &ao);
        const scale = try sc.scalar(@floatCast(@as(f64, @floatFromInt(lat_len)) / @as(f64, @floatFromInt(target))));
        const ids_i = try sc.astype(try sc.mul(ar, scale), .int32);
        const lo_raw = mlx.mlx_array_new_int(0);
        const lo = try sc.keep(lo_raw);
        const hi_raw = mlx.mlx_array_new_int(@intCast(lat_len - 1));
        const hi = try sc.keep(hi_raw);
        const ids = try minimum(&sc, try maximum(&sc, ids_i, lo), hi);

        var ncl = try sc.transpose(x, &.{ 0, 2, 1 });
        ncl = try sc.takeAxis(ncl, ids, 2);
        for (self.lr) |*e| {
            switch (e.*) {
                .conv => |c| {
                    const kernel: u32 = @intCast(mlx.getShape(c.w)[1]);
                    ncl = try sc.transpose(ncl, &.{ 0, 2, 1 });
                    var y = try sc.conv1d(ncl, c.w, 1, @intCast((kernel - 1) / 2), 1);
                    y = try sc.add(y, c.b);
                    ncl = try sc.transpose(y, &.{ 0, 2, 1 });
                },
                .gn => |g| {
                    ncl = try groupNorm(&sc, g.w, g.b, ncl);
                    ncl = try mish(&sc, ncl);
                },
            }
        }
        // out = out * mask with an f32 mask (all-ones at the single length). This is the reference's promotion
        // point, and cond is f32 from here (length_regulator.py:128-131).
        var cond = try sc.transpose(ncl, &.{ 0, 2, 1 });
        cond = try sc.astype(cond, .float32);
        const mu = try sc.concat(&.{ prompt_condition, cond }, 1);
        return sc.out(mu);
    }

    /// The regulator's other call, the one a speaker cache's `prompt_condition` records
    /// (`indextts_fe.py::Frontend.prompt_condition` calls `InterpolateRegulator.__call__(spk, ylens=[frames])`).
    /// `spk` is `[1, T, length_in]` f32, the normalized w2v-bert-2.0 states of a WAV reference. It becomes
    /// `[1, frames, 512]` f32, a handle the caller frees. This port follows the reference's op order, so the
    /// cache built here equals the converter's. The nearest take runs on `[B, T, C]` before any transpose.
    /// The norm multiplies by `rsqrt` where `project` divides by `sqrt`. The regulator is deterministic. It
    /// draws no noise, so no seed enters. `frames` is the reference mel's frame count.
    pub fn promptCondition(self: *const S2Mel, spk: Array, frames: usize, s: S) !Array {
        const sh = mlx.getShape(spk);
        if (sh.len != 3 or sh[0] != 1 or sh[1] < 1 or sh[2] != @as(c_int, @intCast(self.cfg.length_in)) or frames < 1) {
            log.err("[indextts] s2mel promptCondition: spk shape {any} for {d} frames vs length_in {d}\n", .{ sh, frames, self.cfg.length_in });
            return error.UnsupportedIndexttsGeometry;
        }
        var sc = Scope.init(self.alloc, s);
        defer sc.deinit();
        const t: usize = @intCast(sh[1]);

        const x = try sc.lin(spk, self.lr_proj.w, self.lr_proj.b); // (1,T,512) f32. The f32 input promotes f16 weights

        // interpolate_nearest (ops.py:62-71) on the time axis of the NLC tensor:
        // idx = floor(arange(size, f32) * float32(T / size)).astype(int32).
        var ao = mlx.mlx_array_new();
        const ar = try sc.res(mlx.mlx_arange(&ao, 0, @floatFromInt(frames), 1, .float32, sc.s), &ao);
        const scale = try sc.scalar(@floatCast(@as(f64, @floatFromInt(t)) / @as(f64, @floatFromInt(frames))));
        var fo = mlx.mlx_array_new();
        const floor = try sc.res(mlx.mlx_floor(&fo, try sc.mul(ar, scale), sc.s), &fo);
        var h = try sc.takeAxis(x, try sc.astype(floor, .int32), 1);

        for (self.lr) |*e| switch (e.*) {
            .conv => |c| {
                const kernel: usize = @intCast(mlx.getShape(c.w)[1]);
                const y = try sc.conv1d(h, c.w, 1, @intCast((kernel - 1) / 2), 1);
                h = try sc.add(y, c.b);
            },
            .gn => |g| {
                h = try groupNormNlc(&sc, g.w, g.b, h);
                h = try mish(&sc, h);
            },
        };
        // `x * mask` with an all-ones f32 mask (ylens is the one full length) leaves every value as it is.
        return sc.out(h);
    }

    /// nn.GroupNorm(1, C) as the MLX reference computes it on an NLC tensor (`_group_norm`, pytorch_compatible
    /// False): reshape to `[B, T*C, 1]`, take the mean and variance over axis 1, apply
    /// `(x - mean) * rsqrt(var + eps)`, reshape back, then `weight * x + bias`.
    fn groupNormNlc(sc: *Scope, g_w: Array, g_b: Array, x: Array) !Array {
        const sh = mlx.getShape(x);
        const r = try sc.reshape(x, &.{ sh[0], sh[1] * sh[2], 1 });
        var mo = mlx.mlx_array_new();
        const mean = try sc.res(mlx.mlx_mean_axis(&mo, r, 1, true, sc.s), &mo);
        var vo = mlx.mlx_array_new();
        const variance = try sc.res(mlx.mlx_var_axis(&vo, r, 1, true, 0, sc.s), &vo);
        var ro = mlx.mlx_array_new();
        const inv = try sc.res(mlx.mlx_rsqrt(&ro, try sc.add(variance, try sc.scalarLike(variance, gn_eps)), sc.s), &ro);
        const xn = try sc.reshape(try sc.mul(try sc.sub(r, mean), inv), &.{ sh[0], sh[1], sh[2] });
        return sc.add(try sc.mul(g_w, xn), g_b);
    }

    /// TimestepEmbedder.__call__ (dit.py): [cos, sin] of 1000·t·freqs, then MLP(silu).
    fn tEmbed(sc: *Scope, te: *const TEmb, t: Array) !Array {
        const b = mlx.getShape(t)[0];
        const f = try sc.broadcast(te.freqs, &.{ b, t_freq_half });
        const args = try sc.mul(try sc.mul(try expandDims(sc, t, 1), try sc.scalarLike(t, 1000)), f);
        const e = try sc.concat(&.{ try sc.cos(args), try sc.sin(args) }, 1);
        var h = try sc.lin(e, te.l1.w, te.l1.b);
        h = try sc.silu(h);
        return sc.lin(h, te.l2.w, te.l2.b);
    }

    /// AdaptiveLayerNorm (dit.py:201-227): weight · RMSNorm(x) + bias, weights from project_layer(c).
    fn adaNorm(sc: *Scope, a: *const AdaLN, x: Array, c: Array, d: c_int) !Array {
        const p0 = try sc.lin(c, a.proj.w, a.proj.b);
        // The reference modulates with p[:, None, :] so the (B,1,d) weights broadcast over T.
        const p = try expandDims(sc, p0, 1);
        const wgt = try sc.slice(p, 2, 0, d);
        const bia = try sc.slice(p, 2, d, 2 * d);
        const n = try sc.rms(x, a.norm_w, rms_eps);
        return sc.add(try sc.mul(wgt, n), bia);
    }

    /// apply_rotary_emb (dit.py) on interleaved pairs, run through the kit's `ropePairs`: reshape (…, D/2, 2),
    /// rotate, re-interleave. seq is at dim 2 here (the reference keeps it at dim 1), so the (T,half) tables
    /// broadcast to (B,1,T,half) first. x is f32 (the DiT stream promotes), so the rotation computes in f32
    /// and returns f32.
    fn ropeApply(sc: *Scope, x: Array, cos: Array, sin: Array) !Array {
        const sh = mlx.getShape(x);
        const half = @divTrunc(sh[3], 2);
        const cb = try sc.broadcast(try expandDims(sc, cos, 0), &.{ sh[0], 1, sh[2], half });
        const sb = try sc.broadcast(try expandDims(sc, sin, 0), &.{ sh[0], 1, sh[2], half });
        var g = ops.Graph.init(sc.a, sc.s);
        defer g.deinit();
        return sc.keep(sc.out(try rope.ropePairs(&g, x, cb, sb, .float32)));
    }

    /// RoPE tables for positions 0..T-1 (the reference indexes its precomputed table at input_pos).
    fn ropeTables(self: *S2Mel, sc: *Scope, t_len: c_int) !struct { cos: Array, sin: Array } {
        var po = mlx.mlx_array_new();
        const pos = try sc.res(mlx.mlx_arange(&po, 0, @floatFromInt(t_len), 1, .float32, sc.s), &po);
        const half: c_int = @intCast(self.rope_freqs_host.len);
        const ang = try sc.mul(try expandDims(sc, pos, 1), try sc.broadcast(self.rope_freqs, &.{ t_len, half }));
        return .{ .cos = try sc.cos(ang), .sin = try sc.sin(ang) };
    }

    /// Attention.__call__ (dit.py): fused wqkv, RoPE'd q/k, full attention (the mask is all-visible at
    /// x_lens == T), wo. The fused kernel gets f32 q/k/v and computes in f32, like the reference's q @ k^T
    /// (apply_rotary_emb makes its q and k f32, because its tables are f32).
    fn attention(sc: *Scope, lyr: *const DiTLayer, x: Array, cos: Array, sin: Array, h: c_int, hd: c_int) !Array {
        const kv = h * hd;
        const qkv = try sc.lin(x, lyr.wqkv, null);
        const q = try sc.heads(try sc.slice(qkv, 2, 0, kv), h, hd);
        const k = try sc.heads(try sc.slice(qkv, 2, kv, 2 * kv), h, hd);
        const v = try sc.heads(try sc.slice(qkv, 2, 2 * kv, 3 * kv), h, hd);
        const qr = try ropeApply(sc, q, cos, sin);
        const kr = try ropeApply(sc, k, cos, sin);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const qf = try sc.astype(qr, .float32);
        const kf = try sc.astype(kr, .float32);
        const vf = try sc.astype(v, .float32);
        const y = try sc.sdpaMode(qf, kf, vf, scale, "");
        // y stays f32 like the reference's residual stream (attn @ v promotes).
        return sc.lin(try sc.merge(y), lyr.wo, null);
    }

    /// WN.__call__ (wavenet.py): per layer a dilated k5 in-conv, the sliced cond chunk, the fused tanh·sigmoid
    /// gate, then a k1 res+skip conv. The x_mask multiplications are all-ones and drop out.
    fn waveNet(self: *S2Mel, sc: *Scope, x: Array, g: Array) !Array {
        const wn: c_int = @intCast(self.cfg.wavenet_hidden);
        const kernel: u32 = self.cfg.wavenet_kernel;
        var gall = try sc.transpose(g, &.{ 0, 2, 1 });
        gall = try sc.conv1d(gall, self.wn_cond_w, 1, 0, 1);
        gall = try sc.add(gall, self.wn_cond_b);
        gall = try sc.transpose(gall, &.{ 0, 2, 1 });

        var hh = x;
        var out: ?Array = null;
        var dil: u32 = 1;
        for (self.wn_layers, 0..) |*wl, i| {
            const pair: struct { res: Array, sum: Array } = blk: {
                var ls = Scope.init(sc.a, sc.s);
                defer ls.deinit();
                var xi = try ls.transpose(hh, &.{ 0, 2, 1 });
                xi = try reflectPad1d(&ls, xi, @intCast((kernel * dil - dil) / 2));
                xi = try ls.conv1d(xi, wl.in_w, 1, 0, @intCast(dil));
                xi = try ls.add(xi, wl.in_b);
                xi = try ls.transpose(xi, &.{ 0, 2, 1 });
                const gl = try ls.slice(gall, 1, @intCast(i * 2 * @as(usize, @intCast(wn))), @intCast((i + 1) * 2 * @as(usize, @intCast(wn))));
                const in_act = try ls.add(xi, gl);
                const t_act = try ls.tanh(try ls.slice(in_act, 1, 0, wn));
                const s_act = try ls.sigmoid(try ls.slice(in_act, 1, wn, 2 * wn));
                const acts = try ls.transpose(try ls.mul(t_act, s_act), &.{ 0, 2, 1 });
                var rs = try ls.add(try ls.conv1d(acts, wl.rs_w, 1, 0, 1), wl.rs_b);
                rs = try ls.transpose(rs, &.{ 0, 2, 1 });
                if (wl.rs_out == @as(u32, @intCast(2 * wn))) {
                    // res+skip halves (the reference's i < n_layers-1 branch).
                    const res = try ls.add(hh, try ls.slice(rs, 1, 0, wn));
                    const sk = try ls.slice(rs, 1, wn, 2 * wn);
                    const sum = if (out) |oo| try ls.add(oo, sk) else sk;
                    break :blk .{ .res = ls.out(res), .sum = ls.out(sum) };
                }
                // The whole conv output is the skip (the reference's last-layer branch).
                const sum = if (out) |oo| try ls.add(oo, rs) else rs;
                break :blk .{ .res = hh, .sum = ls.out(sum) };
            };
            if (wl.rs_out == @as(u32, @intCast(2 * wn))) {
                hh = try sc.keep(pair.res);
                out = try sc.keep(pair.sum);
                if ((i + 1) % eval_every == 0) try evalPair(pair.res, pair.sum);
            } else {
                out = try sc.keep(pair.sum);
                try mlx.check(mlx.mlx_array_eval(pair.sum));
            }
            dil *= self.cfg.wavenet_dilation;
        }
        return out.?;
    }

    /// FinalLayer.__call__ (dit.py): non-affine LN, ×(1+scale) + shift, linear.
    fn finalLayer(self: *S2Mel, sc: *Scope, x: Array, t1: Array) !Array {
        const wn: c_int = @intCast(self.cfg.wavenet_hidden);
        const modulation = try sc.lin(try sc.silu(t1), self.final_adaln.w, self.final_adaln.b);
        const shift = try sc.slice(modulation, 1, 0, wn);
        const scale = try sc.slice(modulation, 1, wn, 2 * wn);
        const nx = try sc.layerNorm(x, self.ln_ones, self.ln_zeros, final_ln_eps);
        const xsh = mlx.getShape(x);
        const s3 = try sc.broadcast(try expandDims(sc, try sc.addS(scale, 1.0), 1), &.{ xsh[0], xsh[1], wn });
        const h3 = try sc.broadcast(try expandDims(sc, shift, 1), &.{ xsh[0], xsh[1], wn });
        const y = try sc.add(try sc.mul(nx, s3), h3);
        return sc.lin(y, self.final_out.w, self.final_out.b);
    }

    /// One DiT.__call__ (dit.py): merge, then 13 U-ViT blocks, then final norm, then the long skip, then the
    /// WaveNet tail. `x`/`prompt_x` (B,80,T) NCL f32; `mu` (B,T,512); `style` (B,192); `t` (B,).
    fn estimator(self: *S2Mel, sc: *Scope, x: Array, prompt_x: Array, style: Array, mu: Array, t: Array) !Array {
        const xsh = mlx.getShape(x);
        const b = xsh[0];
        const t_len = xsh[2];
        const h: c_int = @intCast(self.cfg.s2mel_heads);
        const d: c_int = @intCast(self.cfg.s2mel_hidden);
        const hd = @divTrunc(d, h);

        const t1 = try tEmbed(sc, &self.t_emb1, t); // (B,hidden) f32
        const cond = try sc.lin(mu, self.cond_projection.w, self.cond_projection.b);

        const x_t = try sc.transpose(x, &.{ 0, 2, 1 });
        const px_t = try sc.transpose(prompt_x, &.{ 0, 2, 1 });
        var xin = try sc.concat(&.{ x_t, px_t, cond }, 2);
        const style_b = try sc.broadcast(try expandDims(sc, style, 1), &.{ b, t_len, @as(c_int, @intCast(self.cfg.style_dim)) });
        xin = try sc.concat(&.{ xin, style_b }, 2);
        xin = try sc.lin(xin, self.merge.w, self.merge.b);

        const tables = try self.ropeTables(sc, t_len);

        var skips: [8]Array = undefined;
        var nsk: usize = 0;
        var hh = xin;
        for (self.layers, 0..) |*lyr, li| {
            const hout = blk: {
                var ls = Scope.init(sc.a, sc.s);
                defer ls.deinit();
                var hres = hh;
                // U-ViT: layers below the middle emit, layers above receive (last in, first out).
                if (li > self.layers.len / 2 and nsk > 0) {
                    nsk -= 1;
                    const cat = try ls.concat(&.{ hres, skips[nsk] }, 2);
                    hres = try ls.lin(cat, lyr.skip_in.w, lyr.skip_in.b);
                }
                const an = try adaNorm(&ls, &lyr.attn, hres, t1, d);
                const att = try attention(&ls, lyr, an, tables.cos, tables.sin, h, hd);
                const hn = try ls.add(hres, att);
                const fnn = try adaNorm(&ls, &lyr.ffn, hn, t1, d);
                const g1 = try ls.silu(try ls.lin(fnn, lyr.w1, null));
                const g3 = try ls.lin(fnn, lyr.w3, null);
                const ff = try ls.lin(try ls.mul(g1, g3), lyr.w2, null);
                break :blk ls.out(try ls.add(hn, ff));
            };
            hh = try sc.keep(hout);
            if ((li + 1) % eval_every == 0 or li + 1 == self.layers.len) try mlx.check(mlx.mlx_array_eval(hout));
            if (li < self.layers.len / 2) {
                skips[nsk] = hh;
                nsk += 1;
            }
        }
        hh = try adaNorm(sc, &self.final_norm, hh, t1, d);

        const cat2 = try sc.concat(&.{ hh, x_t }, 2);
        const res = try sc.lin(cat2, self.skip_linear.w, self.skip_linear.b);

        var xo = try sc.lin(res, self.conv1.w, self.conv1.b);
        xo = try sc.transpose(xo, &.{ 0, 2, 1 });
        const t2 = try tEmbed(sc, &self.t_emb2, t);
        xo = try self.waveNet(sc, xo, try expandDims(sc, t2, 2));
        xo = try sc.transpose(xo, &.{ 0, 2, 1 });
        xo = try sc.add(xo, try sc.lin(res, self.res_projection.w, self.res_projection.b));
        xo = try self.finalLayer(sc, xo, t1);
        xo = try sc.add(try sc.conv1d(xo, self.conv2_w, 1, 0, 1), self.conv2_b);
        return sc.transpose(xo, &.{ 0, 2, 1 });
    }

    /// Stage 7: CFM Euler gives mel (1,80,Tm+L) f32 on `s`. `steps` iterations of (1 + cfg_rate) stacked
    /// forwards; `seed` keys the initial z (mlx_random_normal); `prompt_mel` (1,80,Tm) is the cache's
    /// reference mel, which the DiT's cond_x_merge consumes as prompt features (cfm.py solve_euler).
    /// `prompt_frames` is the prompt region length Tm (the caller's cache.mel_T). z over [:Tm] is re-zeroed
    /// every Euler step, and the caller slices the prompt off the result. `cancel` (the engine's boundary)
    /// is polled between Euler steps. A true result aborts with error.Cancelled.
    pub fn samplePrompted(
        self: *S2Mel,
        mu: Array,
        prompt_mel: Array,
        style: Array,
        prompt_frames: usize,
        steps: u32,
        cfg_rate: f32,
        seed: u64,
        cancel: ?*const fn (ctx: ?*anyopaque) bool,
        cancel_user: ?*anyopaque,
        s: S,
    ) !Array {
        const msh = mlx.getShape(mu);
        if (msh.len != 3 or msh[0] != 1 or msh[1] <= 0 or msh[2] != @as(c_int, @intCast(self.cfg.length_channels))) {
            return error.UnsupportedIndexttsGeometry;
        }
        const bands: c_int = @intCast(self.cfg.mel_bands);
        const total: usize = @intCast(msh[1]);
        if (steps == 0 or prompt_frames == 0 or prompt_frames >= total) {
            return error.UnsupportedIndexttsGeometry;
        }
        {
            const psh = mlx.getShape(prompt_mel);
            if (psh.len != 3 or psh[0] != 1 or psh[1] != bands or @as(usize, @intCast(psh[2])) != prompt_frames) {
                return error.UnsupportedIndexttsGeometry;
            }
            const ssh = mlx.getShape(style);
            if (ssh.len != 2 or ssh[1] != @as(c_int, @intCast(self.cfg.style_dim))) {
                return error.UnsupportedIndexttsGeometry;
            }
        }
        const lat = total - prompt_frames;

        var sc = Scope.init(self.alloc, s);
        defer sc.deinit();

        // z = seeded N(0,1)·temperature (cfm.py solve_euler; temperature is 1.0 from generate_v25.py:473).
        var rng_key = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_key(&rng_key, seed));
        _ = try sc.keep(rng_key);
        var z = mlx.mlx_array_new();
        const zsh = [_]c_int{ 1, bands, @intCast(total) };
        try mlx.check(mlx.mlx_random_normal(&z, &zsh, 3, .float32, 0, 1, rng_key, s));
        _ = try sc.keep(z);

        // prompt_x: the true mel over the prompt frames, zeros beyond (cfm.py solve_euler).
        const latent_zeros = try sc.zeros(&.{ 1, bands, @intCast(lat) }, .float32);
        const px = try sc.concat(&.{ prompt_mel, latent_zeros }, 2);
        // Zero the prompt region of the initial state (cfm.py solve_euler).
        const x0: Array = blk: {
            const tail = try sc.slice(z, 2, @intCast(prompt_frames), @intCast(total));
            const zs = try sc.zeros(&.{ 1, bands, @intCast(prompt_frames) }, .float32);
            break :blk try sc.concat(&.{ zs, tail }, 2);
        };

        // The CFG null inputs do not change across Euler steps, so this port stacks them once (cfm.py solve_euler).
        const spx: Array = if (cfg_rate > 0) blk: {
            const zn = try sc.zeros(&.{ 1, bands, @intCast(total) }, .float32);
            break :blk try sc.concat(&.{ px, zn }, 0);
        } else px;
        const sst: Array = if (cfg_rate > 0) blk: {
            const zn = try sc.zeros(&.{ 1, @intCast(self.cfg.style_dim) }, .float32);
            break :blk try sc.concat(&.{ style, zn }, 0);
        } else style;
        const smu: Array = if (cfg_rate > 0) blk: {
            const zn = try sc.zeros(&.{ 1, @intCast(total), @intCast(self.cfg.length_channels) }, .float32);
            break :blk try sc.concat(&.{ mu, zn }, 0);
        } else mu;

        // The Euler state escapes each step's scope. The previous handle frees when the next one replaces it.
        var xh = sc.out(x0);
        errdefer freeArr(xh);

        // t_span = linspace(0, 1, steps+1) (cfm.py solve_euler); dt from consecutive f32 differences.
        const t_span = try self.alloc.alloc(f32, steps + 1);
        defer self.alloc.free(t_span);
        for (0..steps + 1) |i| {
            t_span[i] = @floatCast(@as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(steps)));
        }
        var idx: u32 = 1;
        while (idx <= steps) : (idx += 1) {
            if (cancel) |c| {
                if (c(cancel_user)) return error.Cancelled;
            }
            var st = Scope.init(self.alloc, s);
            defer st.deinit();
            const dt = t_span[idx] - t_span[idx - 1];

            var dphi: Array = undefined;
            if (cfg_rate > 0) {
                const xs = try st.concat(&.{ xh, xh }, 0);
                const ts = try stackScalars(&st, &.{ t_span[idx - 1], t_span[idx - 1] });
                const both = self.estimator(&st, xs, spx, sst, smu, ts) catch |err| {
                    log.err("[indextts] s2mel estimator failed at step {d}: {s}\n", .{ idx, @errorName(err) });
                    return err;
                };
                const d1 = try st.slice(both, 0, 0, 1);
                const dc = try st.slice(both, 0, 1, 2);
                dphi = try st.sub(try st.mulS(d1, 1.0 + cfg_rate), try st.mulS(dc, cfg_rate));
            } else {
                const ts = try stackScalars(&st, &.{t_span[idx - 1]});
                dphi = try self.estimator(&st, xh, spx, sst, smu, ts);
            }

            const xnew = try st.add(xh, try st.mulS(dphi, dt));
            // Keep the prompt region zero at every step (cfm.py solve_euler).
            var xn: Array = xnew;
            {
                const tail = try st.slice(xnew, 2, @intCast(prompt_frames), @intCast(total));
                const zs = try st.zeros(&.{ 1, bands, @intCast(prompt_frames) }, .float32);
                xn = try st.concat(&.{ zs, tail }, 2);
            }
            var nh = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&nh, xn));
            // mx.eval(x) per step (cfm.py solve_euler). It bounds the lazy graph and gates the cancel poll.
            try mlx.check(mlx.mlx_array_eval(nh));
            freeArr(xh);
            xh = nh;
        }
        return xh;
    }
};

const testing = std.testing;

test "s2mel: the target length truncates like the reference's int()" {
    // generate_v25.py:458: max(1, int(latent · 1.72 · duration_factor)).
    try testing.expectEqual(@as(usize, 17), targetLength(10, 1.0));
    try testing.expectEqual(@as(usize, 1), targetLength(1, 1.0));
    try testing.expectEqual(@as(usize, 1), targetLength(2, 0.5));
    try testing.expectEqual(@as(usize, 86), targetLength(50, 1.0));
    try testing.expectEqual(@as(usize, 1), targetLength(10, 0.0));
    try testing.expectEqual(@as(usize, 301), targetLength(250, 0.7));
    try testing.expectEqual(@as(usize, 1), targetLength(10, -1.0));
    try testing.expectEqual(@as(usize, 344), targetLength(100, 2.0));
}

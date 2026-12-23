//! Native MLX port of MERT-v2-FullSong + SheetSage2 LoRA encoder (`modeling_mert2.py`, `modeling_sheetsage2.py`).
//! Merges SheetSage2's rank-64 attention LoRA adapters into MERT2's 24 Conformer blocks in float32, casts weights to
//! bfloat16, and encodes 24 kHz mono audio into `[1, frames, 512]` BART cross-attention memory.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const resident = kit.weights.resident;
const audio_mod = @import("audio.zig");
const Graph = ops.Graph;
const Array = ops.Array;

pub const Config = struct {
    hidden_size: u32 = 1024,
    intermediate_size: u32 = 4096,
    num_hidden_layers: u32 = 24,
    num_attention_heads: u32 = 16,
    conv_depthwise_kernel_size: u32 = 31,
    layer_norm_eps: f32 = 1e-5,
    subsampling_layer_norm_eps: f32 = 1e-6,
    rotary_embedding_base: f32 = 10000.0,
    subsampling_channels: [3]u32 = .{ 128, 512, 1024 },
    subsampling_depths: [3]u32 = .{ 3, 4, 5 },
    decoder_hidden_size: u32 = 512,
    lora_alpha: f32 = 128.0,
    lora_rank: f32 = 64.0,
};

const Linear = struct {
    w: Array, // [out, in] bf16
    b: ?Array = null, // [out] bf16

    fn forward(self: Linear, g: *Graph, x: Array) !Array {
        const y = try g.matmul(x, try g.transpose(self.w, &.{ 1, 0 }));
        return if (self.b) |b| g.add(y, b) else y;
    }
};

const LayerNorm = struct {
    w: Array,
    b: Array,
    eps: f32,

    fn forward(self: LayerNorm, g: *Graph, x: Array) !Array {
        return g.layerNorm(x, self.w, self.b, self.eps);
    }
};

const Conv1d = struct {
    w: Array, // MLX layout [out, kernel, in/groups] bf16
    b: ?Array = null,
    stride: c_int,
    padding: c_int,
    groups: c_int,

    fn forward(self: Conv1d, g: *Graph, x: Array) !Array {
        const y = try g.conv1d(x, self.w, self.stride, self.padding, 1, self.groups);
        return if (self.b) |b| g.add(y, b) else y;
    }
};

const ConvNextLayer = struct {
    dw: Conv1d,
    ln: LayerNorm,
    pw1: Linear,
    grn_w: Array, // [1, 1, 4*dim]
    grn_b: Array, // [1, 1, 4*dim]
    pw2: Linear,

    fn forward(self: ConvNextLayer, g: *Graph, x: Array) !Array {
        var h = try self.dw.forward(g, x);
        h = try self.ln.forward(g, h);
        h = try gelu(g, try self.pw1.forward(g, h));
        // GlobalResponseNorm along sequence dim 1: ||h||_2 / (mean_c(||h||_2) + 1e-6).
        const hf = try g.astype(h, .float32);
        const sq = try g.mul(hf, hf);
        const mag = try g.sqrt(try g.addScalar(try g.sum(sq, 1, true), 1e-12));
        const mean = try g.addScalar(try g.mean(mag, -1, true), 1e-6);
        const norm = try g.astype(try g.div(mag, mean), .bfloat16);
        h = try g.add(try g.add(try g.mul(self.grn_w, try g.mul(h, norm)), self.grn_b), h);
        h = try self.pw2.forward(g, h);
        return g.add(x, h);
    }
};

const ConvNextBlock = struct {
    has_resample: bool,
    resample_ln: LayerNorm = undefined,
    resample_conv: Conv1d = undefined,
    layers: []ConvNextLayer,
};

const ConformerBlock = struct {
    ffn1_ln: LayerNorm,
    ffn1_w1: Linear,
    ffn1_w2: Linear,
    attn_ln: LayerNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    conv_ln: LayerNorm,
    conv_pw1: Conv1d,
    conv_dw: Conv1d,
    conv_mid_ln: LayerNorm,
    conv_pw2: Conv1d,
    ffn2_ln: LayerNorm,
    ffn2_w1: Linear,
    ffn2_w2: Linear,
    final_ln: LayerNorm,
};

pub fn gelu(g: *Graph, x: Array) !Array {
    // Exact erf GELU matching PyTorch nn.GELU() / F.gelu().
    const xf = try g.astype(x, .float32);
    const inv_sqrt2: f32 = 0.7071067811865475;
    const e = try g.erf(try g.mulScalar(xf, inv_sqrt2));
    const y = try g.mul(try g.mulScalar(xf, 0.5), try g.addScalar(e, 1.0));
    return g.astype(y, ops.dtype(x));
}

pub const Mert2 = struct {
    a: std.mem.Allocator,
    s: mlx.mlx_stream,
    cfg: Config,
    owned: std.ArrayList(Array) = .empty,
    mel_mean: Array,
    mel_std: Array,
    mel_fb: Array,
    subsampling: [3]ConvNextBlock,
    layers: []ConformerBlock,
    layer_weights: []f32, // softmaxed [num_hidden_layers + 1]
    enc_proj: Linear,

    pub fn load(a: std.mem.Allocator, mert_dir: []const u8, ss_dir: []const u8, cfg: Config, s: mlx.mlx_stream) !*Mert2 {
        var mw = try resident.loadWeightsFile(a, mert_dir, "model.safetensors");
        defer mw.deinit();
        var sw = try resident.loadWeightsFile(a, ss_dir, "model.safetensors");
        defer sw.deinit();
        return loadFromWeights(a, &mw, &sw, cfg, s);
    }

    pub fn loadFromWeights(a: std.mem.Allocator, mw: *resident.Weights, sw: *resident.Weights, cfg: Config, s: mlx.mlx_stream) !*Mert2 {
        const self = try a.create(Mert2);
        errdefer a.destroy(self);
        self.* = undefined;
        self.a = a;
        self.s = s;
        self.cfg = cfg;
        self.owned = .empty;
        errdefer self.freeOwned();

        self.mel_mean = try self.takeF32(mw, "feature_extractor.mel_mean");
        self.mel_std = try self.takeF32(mw, "feature_extractor.mel_std");
        const fb_host = try audio_mod.buildMelFilterbank(a, audio_mod.N_STFT, audio_mod.N_MELS, audio_mod.SAMPLE_RATE);
        defer a.free(fb_host);
        self.mel_fb = try self.keep(mlx.mlx_array_new_data(fb_host.ptr, &[_]c_int{ audio_mod.N_STFT, audio_mod.N_MELS }, 2, .float32));

        // 3-stage ConvNeXt subsampling.
        const ch = [4]u32{ audio_mod.N_MELS, cfg.subsampling_channels[0], cfg.subsampling_channels[1], cfg.subsampling_channels[2] };
        const strides = [3]c_int{ 1, 2, 2 };
        var built_sub: usize = 0;
        errdefer for (0..built_sub) |bi| a.free(self.subsampling[bi].layers);
        for (0..3) |bi| {
            self.subsampling[bi] = .{
                .has_resample = ch[bi] != ch[bi + 1] or strides[bi] > 1,
                .layers = try a.alloc(ConvNextLayer, cfg.subsampling_depths[bi]),
            };
            built_sub = bi + 1;
            const blk = &self.subsampling[bi];
            if (blk.has_resample) {
                blk.resample_ln = try self.takeLnFmt(mw, "subsampling_module.{d}.resampling_layer.0", .{bi}, cfg.subsampling_layer_norm_eps);
                blk.resample_conv = try self.takeConvFmt(mw, "subsampling_module.{d}.resampling_layer.2", .{bi}, strides[bi], 0, 1, true);
            }
            for (0..cfg.subsampling_depths[bi]) |li| {
                blk.layers[li] = .{
                    .dw = try self.takeConvFmt(mw, "subsampling_module.{d}.convnext_layers.{d}.depthwise_block.1", .{ bi, li }, 1, 3, @intCast(ch[bi + 1]), true),
                    .ln = try self.takeLnFmt(mw, "subsampling_module.{d}.convnext_layers.{d}.pointwise_block.0", .{ bi, li }, cfg.subsampling_layer_norm_eps),
                    .pw1 = try self.takeLinFmt(mw, "subsampling_module.{d}.convnext_layers.{d}.pointwise_block.1", .{ bi, li }, true),
                    .grn_w = try self.takeBf16Fmt(mw, "subsampling_module.{d}.convnext_layers.{d}.pointwise_block.3.weight", .{ bi, li }),
                    .grn_b = try self.takeBf16Fmt(mw, "subsampling_module.{d}.convnext_layers.{d}.pointwise_block.3.bias", .{ bi, li }),
                    .pw2 = try self.takeLinFmt(mw, "subsampling_module.{d}.convnext_layers.{d}.pointwise_block.4", .{ bi, li }, true),
                };
            }
        }

        // 24 Conformer blocks with f32 LoRA adapter merge on Q/K/V/O.
        const lora_scale = cfg.lora_alpha / cfg.lora_rank;
        self.layers = try a.alloc(ConformerBlock, cfg.num_hidden_layers);
        errdefer a.free(self.layers);
        const pad_dw: c_int = @intCast((cfg.conv_depthwise_kernel_size - 1) / 2);
        for (0..cfg.num_hidden_layers) |li| {
            self.layers[li] = .{
                .ffn1_ln = try self.takeLnFmt(mw, "layers.{d}.ffn1_layer_norm", .{li}, cfg.layer_norm_eps),
                .ffn1_w1 = try self.takeLinFmt(mw, "layers.{d}.ffn1.w_1", .{li}, true),
                .ffn1_w2 = try self.takeLinFmt(mw, "layers.{d}.ffn1.w_2", .{li}, true),
                .attn_ln = try self.takeLnFmt(mw, "layers.{d}.attn_layer_norm", .{li}, cfg.layer_norm_eps),
                .q_proj = try self.takeMergedProj(mw, sw, li, "query_proj", lora_scale),
                .k_proj = try self.takeMergedProj(mw, sw, li, "key_proj", lora_scale),
                .v_proj = try self.takeMergedProj(mw, sw, li, "value_proj", lora_scale),
                .o_proj = try self.takeMergedProj(mw, sw, li, "out_proj", lora_scale),
                .conv_ln = try self.takeLnFmt(mw, "layers.{d}.conv_module.layer_norm", .{li}, cfg.layer_norm_eps),
                .conv_pw1 = try self.takeConvFmt(mw, "layers.{d}.conv_module.conv_block.1", .{li}, 1, 0, 1, false),
                .conv_dw = try self.takeConvFmt(mw, "layers.{d}.conv_module.conv_block.3", .{li}, 1, pad_dw, @intCast(cfg.hidden_size), false),
                .conv_mid_ln = try self.takeLnFmt(mw, "layers.{d}.conv_module.conv_block.4.1", .{li}, cfg.layer_norm_eps),
                .conv_pw2 = try self.takeConvFmt(mw, "layers.{d}.conv_module.conv_block.6", .{li}, 1, 0, 1, false),
                .ffn2_ln = try self.takeLnFmt(mw, "layers.{d}.ffn2_layer_norm", .{li}, cfg.layer_norm_eps),
                .ffn2_w1 = try self.takeLinFmt(mw, "layers.{d}.ffn2.w_1", .{li}, true),
                .ffn2_w2 = try self.takeLinFmt(mw, "layers.{d}.ffn2.w_2", .{li}, true),
                .final_ln = try self.takeLnFmt(mw, "layers.{d}.final_layer_norm", .{li}, cfg.layer_norm_eps),
            };
        }

        // Layer-mixing softmax weights + 1024 -> 512 projection from SheetSage2.
        const lw_arr = try self.takeF32(sw, "layer_weight");
        try ops.evalMany(&.{lw_arr});
        const lw_raw = mlx.mlx_array_data_float32(lw_arr) orelse return error.NoData;
        const n_lw = cfg.num_hidden_layers + 1;
        self.layer_weights = try a.alloc(f32, n_lw);
        errdefer a.free(self.layer_weights);
        var max_v: f32 = -std.math.inf(f32);
        for (0..n_lw) |i| max_v = @max(max_v, lw_raw[i]);
        var sum_v: f32 = 0.0;
        for (0..n_lw) |i| {
            self.layer_weights[i] = @exp(lw_raw[i] - max_v);
            sum_v += self.layer_weights[i];
        }
        for (0..n_lw) |i| self.layer_weights[i] /= sum_v;

        self.enc_proj = try self.takeLin(sw, "encoder_projection", true);
        return self;
    }

    pub fn deinit(self: *Mert2) void {
        self.a.free(self.layer_weights);
        self.a.free(self.layers);
        for (&self.subsampling) |*b| self.a.free(b.layers);
        self.freeOwned();
        self.a.destroy(self);
    }

    fn freeOwned(self: *Mert2) void {
        for (self.owned.items) |x| _ = mlx.mlx_array_free(x);
        self.owned.deinit(self.a);
    }

    fn keep(self: *Mert2, x: Array) !Array {
        errdefer _ = mlx.mlx_array_free(x);
        try self.owned.append(self.a, x);
        return x;
    }

    fn takeF32(self: *Mert2, w: *resident.Weights, name: []const u8) !Array {
        const raw = w.get(name) orelse return error.MissingWeight;
        var g = Graph.init(self.a, self.s);
        defer g.deinit();
        const cast = try g.astype(raw, .float32);
        try ops.evalMany(&.{cast});
        return self.keep(g.escape(cast));
    }

    fn takeBf16(self: *Mert2, w: *resident.Weights, name: []const u8) !Array {
        const raw = w.get(name) orelse return error.MissingWeight;
        var g = Graph.init(self.a, self.s);
        defer g.deinit();
        const cast = try g.astype(raw, .bfloat16);
        try ops.evalMany(&.{cast});
        return self.keep(g.escape(cast));
    }

    fn takeBf16Fmt(self: *Mert2, w: *resident.Weights, comptime fmt: []const u8, args: anytype) !Array {
        var buf: [192]u8 = undefined;
        return self.takeBf16(w, try std.fmt.bufPrint(&buf, fmt, args));
    }

    fn takeLin(self: *Mert2, w: *resident.Weights, prefix: []const u8, has_bias: bool) !Linear {
        var wbuf: [192]u8 = undefined;
        var bbuf: [192]u8 = undefined;
        return .{
            .w = try self.takeBf16(w, try std.fmt.bufPrint(&wbuf, "{s}.weight", .{prefix})),
            .b = if (has_bias) try self.takeBf16(w, try std.fmt.bufPrint(&bbuf, "{s}.bias", .{prefix})) else null,
        };
    }

    fn takeLinFmt(self: *Mert2, w: *resident.Weights, comptime fmt: []const u8, args: anytype, has_bias: bool) !Linear {
        var buf: [192]u8 = undefined;
        return self.takeLin(w, try std.fmt.bufPrint(&buf, fmt, args), has_bias);
    }

    fn takeLnFmt(self: *Mert2, w: *resident.Weights, comptime fmt: []const u8, args: anytype, eps: f32) !LayerNorm {
        var pbuf: [192]u8 = undefined;
        var wbuf: [192]u8 = undefined;
        var bbuf: [192]u8 = undefined;
        const p = try std.fmt.bufPrint(&pbuf, fmt, args);
        return .{
            .w = try self.takeBf16(w, try std.fmt.bufPrint(&wbuf, "{s}.weight", .{p})),
            .b = try self.takeBf16(w, try std.fmt.bufPrint(&bbuf, "{s}.bias", .{p})),
            .eps = eps,
        };
    }

    fn takeConvFmt(self: *Mert2, w: *resident.Weights, comptime fmt: []const u8, args: anytype, stride: c_int, padding: c_int, groups: c_int, has_bias: bool) !Conv1d {
        var pbuf: [192]u8 = undefined;
        var wbuf: [192]u8 = undefined;
        var bbuf: [192]u8 = undefined;
        const p = try std.fmt.bufPrint(&pbuf, fmt, args);
        // PyTorch Conv1d weights are [out, in/g, k]; MLX expects [out, k, in/g].
        const raw = w.get(try std.fmt.bufPrint(&wbuf, "{s}.weight", .{p})) orelse return error.MissingWeight;
        var g = Graph.init(self.a, self.s);
        defer g.deinit();
        const trans = try g.astype(try g.transpose(raw, &.{ 0, 2, 1 }), .bfloat16);
        try ops.evalMany(&.{trans});
        return .{
            .w = try self.keep(g.escape(trans)),
            .b = if (has_bias) try self.takeBf16(w, try std.fmt.bufPrint(&bbuf, "{s}.bias", .{p})) else null,
            .stride = stride,
            .padding = padding,
            .groups = groups,
        };
    }

    fn takeMergedProj(self: *Mert2, mw: *resident.Weights, sw: *resident.Weights, li: usize, name: []const u8, scale: f32) !Linear {
        var pbuf: [192]u8 = undefined;
        var abuf: [192]u8 = undefined;
        var bbuf: [192]u8 = undefined;
        var bias_buf: [192]u8 = undefined;
        const base = mw.get(try std.fmt.bufPrint(&pbuf, "layers.{d}.attn.{s}.weight", .{ li, name })) orelse return error.MissingWeight;
        const bias = try self.takeBf16(mw, try std.fmt.bufPrint(&bias_buf, "layers.{d}.attn.{s}.bias", .{ li, name }));
        const lora_a = sw.get(try std.fmt.bufPrint(&abuf, "adapter.layers.{d}.attn.{s}.lora_A.weight", .{ li, name }));
        const lora_b = sw.get(try std.fmt.bufPrint(&bbuf, "adapter.layers.{d}.attn.{s}.lora_B.weight", .{ li, name }));

        var g = Graph.init(self.a, self.s);
        defer g.deinit();
        var merged = try g.astype(base, .float32);
        if (lora_a != null and lora_b != null) {
            const delta = try g.mulScalar(try g.matmul(try g.astype(lora_b.?, .float32), try g.astype(lora_a.?, .float32)), scale);
            merged = try g.add(merged, delta);
        }
        const final_w = try g.astype(merged, .bfloat16);
        try ops.evalMany(&.{final_w});
        return .{ .w = try self.keep(g.escape(final_w)), .b = bias };
    }

    /// Encodes a 24 kHz mono window waveform into `[1, frames, 512]` bf16 encoder memory (caller owns returned Array).
    pub fn encode(self: *const Mert2, waveform: []const f32) !Array {
        const mel = try audio_mod.computeLogMel(self.a, self.s, waveform, self.mel_mean, self.mel_std, self.mel_fb);
        defer _ = mlx.mlx_array_free(mel);

        var hidden: Array = blk: {
            var g = Graph.init(self.a, self.s);
            defer g.deinit();
            const h0 = try g.astype(mel, .bfloat16);
            try ops.evalMany(&.{h0});
            break :blk g.escape(h0);
        };
        errdefer _ = mlx.mlx_array_free(hidden);

        // 3 ConvNeXt subsampling blocks (per-layer scope keeps peak memory low).
        for (self.subsampling) |blk| {
            if (blk.has_resample) {
                var g = Graph.init(self.a, self.s);
                defer g.deinit();
                const r = try blk.resample_conv.forward(&g, try blk.resample_ln.forward(&g, hidden));
                try ops.evalMany(&.{r});
                _ = mlx.mlx_array_free(hidden);
                hidden = g.escape(r);
            }
            for (blk.layers) |cl| {
                var g = Graph.init(self.a, self.s);
                defer g.deinit();
                const next = try cl.forward(&g, hidden);
                try ops.evalMany(&.{next});
                _ = mlx.mlx_array_free(hidden);
                hidden = g.escape(next);
            }
        }

        // Layer-weighted sum starts with input_hidden * weights[0].
        var mixed: Array = blk: {
            var g = Graph.init(self.a, self.s);
            defer g.deinit();
            const m0 = try g.mulScalar(hidden, self.layer_weights[0]);
            try ops.evalMany(&.{m0});
            break :blk g.escape(m0);
        };
        errdefer _ = mlx.mlx_array_free(mixed);

        const heads: c_int = @intCast(self.cfg.num_attention_heads);
        const hd: c_int = @intCast(self.cfg.hidden_size / self.cfg.num_attention_heads);
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

        // 24 Conformer blocks.
        for (self.layers, 0..) |blk, li| {
            var g = Graph.init(self.a, self.s);
            defer g.deinit();
            const t_len = ops.shape(hidden)[1];
            const width = ops.shape(hidden)[2];

            // 1. Half-step FFN1
            const f1 = try blk.ffn1_w2.forward(&g, try gelu(&g, try blk.ffn1_w1.forward(&g, try blk.ffn1_ln.forward(&g, hidden))));
            var h = try g.add(hidden, try g.mulScalar(f1, 0.5));

            // 2. Bidirectional RoPE Multi-Head Self-Attention
            const an = try blk.attn_ln.forward(&g, h);
            const q = try g.rope(try g.transpose(try g.reshape(try blk.q_proj.forward(&g, an), &.{ 1, t_len, heads, hd }), &.{ 0, 2, 1, 3 }), hd, self.cfg.rotary_embedding_base, 0);
            const k = try g.rope(try g.transpose(try g.reshape(try blk.k_proj.forward(&g, an), &.{ 1, t_len, heads, hd }), &.{ 0, 2, 1, 3 }), hd, self.cfg.rotary_embedding_base, 0);
            const v = try g.transpose(try g.reshape(try blk.v_proj.forward(&g, an), &.{ 1, t_len, heads, hd }), &.{ 0, 2, 1, 3 });
            const attn = try g.reshape(try g.transpose(try g.sdpa(q, k, v, attn_scale, .none), &.{ 0, 2, 1, 3 }), &.{ 1, t_len, width });
            h = try g.add(h, try blk.o_proj.forward(&g, attn));

            // 3. Conformer ConvolutionModule: LN -> PWConv(2W) -> GLU -> DWConv(k=31) -> LN -> GELU -> PWConv(W)
            var c = try blk.conv_pw1.forward(&g, try blk.conv_ln.forward(&g, h));
            const c_a = try g.sliceAxis(c, 2, 0, width);
            const c_b = try g.sliceAxis(c, 2, width, width * 2);
            c = try g.mul(c_a, try g.sigmoid(c_b));
            c = try blk.conv_dw.forward(&g, c);
            c = try gelu(&g, try blk.conv_mid_ln.forward(&g, c));
            c = try blk.conv_pw2.forward(&g, c);
            h = try g.add(h, c);

            // 4. Half-step FFN2 + Final LayerNorm
            const f2 = try blk.ffn2_w2.forward(&g, try gelu(&g, try blk.ffn2_w1.forward(&g, try blk.ffn2_ln.forward(&g, h))));
            h = try blk.final_ln.forward(&g, try g.add(h, try g.mulScalar(f2, 0.5)));

            const next_mixed = try g.add(mixed, try g.mulScalar(h, self.layer_weights[li + 1]));
            try ops.evalMany(&.{ h, next_mixed });
            _ = mlx.mlx_array_free(hidden);
            _ = mlx.mlx_array_free(mixed);
            hidden = g.escape(h);
            mixed = g.escape(next_mixed);
        }

        // Project 1024 -> 512.
        var g = Graph.init(self.a, self.s);
        defer g.deinit();
        const mem = try self.enc_proj.forward(&g, mixed);
        try ops.evalMany(&.{mem});
        _ = mlx.mlx_array_free(hidden);
        _ = mlx.mlx_array_free(mixed);
        return g.escape(mem);
    }
};

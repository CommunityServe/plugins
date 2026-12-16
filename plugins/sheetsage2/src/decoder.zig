//! Native MLX 6-layer BART autoregressive decoder for SheetSage2 (`modeling_sheetsage2.py`).
//! Computes static cross-attention K/V projections once per 300 s window and caches causal self-attention K/V
//! across steps, projecting logits through the tied `token_embedding.weight` (`vocab_size = 31678`).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const resident = kit.weights.resident;
const mert2 = @import("mert2.zig");
const tok = @import("tokenizer.zig");
const Graph = ops.Graph;
const Array = ops.Array;

pub const Config = struct {
    vocab_size: u32 = tok.VOCAB_SIZE,
    hidden_size: u32 = 512,
    intermediate_size: u32 = 2048,
    decoder_layers: u32 = 6,
    num_attention_heads: u32 = 8,
    max_output_seq_len: u32 = 5120,
    /// HuggingFace BartLearnedPositionalEmbedding shifts position indices by 2.
    pos_offset: c_int = 2,
};

const Linear = struct {
    w: Array,
    b: Array,

    fn forward(self: Linear, g: *Graph, x: Array) !Array {
        return g.add(try g.matmul(x, try g.transpose(self.w, &.{ 1, 0 })), self.b);
    }
};

const LayerNorm = struct {
    w: Array,
    b: Array,

    fn forward(self: LayerNorm, g: *Graph, x: Array) !Array {
        return g.layerNorm(x, self.w, self.b, 1e-5);
    }
};

const DecoderLayer = struct {
    self_q: Linear,
    self_k: Linear,
    self_v: Linear,
    self_o: Linear,
    self_ln: LayerNorm,
    cross_q: Linear,
    cross_k: Linear,
    cross_v: Linear,
    cross_o: Linear,
    cross_ln: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    final_ln: LayerNorm,
};

pub const BartDecoder = struct {
    a: std.mem.Allocator,
    s: mlx.mlx_stream,
    cfg: Config,
    owned: std.ArrayList(Array) = .empty,
    embed_tokens: Array, // [vocab, 512] bf16 (tied with output_projection)
    embed_positions: Array, // [max_pos + 2, 512] bf16
    layernorm_embedding: LayerNorm,
    layers: []DecoderLayer,

    pub fn load(a: std.mem.Allocator, ss_dir: []const u8, cfg: Config, s: mlx.mlx_stream) !*BartDecoder {
        var sw = try resident.loadWeightsFile(a, ss_dir, "model.safetensors");
        defer sw.deinit();
        return loadFromWeights(a, &sw, cfg, s);
    }

    pub fn loadFromWeights(a: std.mem.Allocator, sw: *resident.Weights, cfg: Config, s: mlx.mlx_stream) !*BartDecoder {
        const self = try a.create(BartDecoder);
        errdefer a.destroy(self);
        self.* = undefined;
        self.a = a;
        self.s = s;
        self.cfg = cfg;
        self.owned = .empty;
        errdefer self.freeOwned();

        self.embed_tokens = try self.takeBf16(sw, "token_embedding.weight");
        self.embed_positions = try self.takeBf16(sw, "decoder.embed_positions.weight");
        self.layernorm_embedding = try self.takeLn(sw, "decoder.layernorm_embedding");

        self.layers = try a.alloc(DecoderLayer, cfg.decoder_layers);
        errdefer a.free(self.layers);
        for (0..cfg.decoder_layers) |li| {
            self.layers[li] = .{
                .self_q = try self.takeLinFmt(sw, "decoder.layers.{d}.self_attn.q_proj", .{li}),
                .self_k = try self.takeLinFmt(sw, "decoder.layers.{d}.self_attn.k_proj", .{li}),
                .self_v = try self.takeLinFmt(sw, "decoder.layers.{d}.self_attn.v_proj", .{li}),
                .self_o = try self.takeLinFmt(sw, "decoder.layers.{d}.self_attn.out_proj", .{li}),
                .self_ln = try self.takeLnFmt(sw, "decoder.layers.{d}.self_attn_layer_norm", .{li}),
                .cross_q = try self.takeLinFmt(sw, "decoder.layers.{d}.encoder_attn.q_proj", .{li}),
                .cross_k = try self.takeLinFmt(sw, "decoder.layers.{d}.encoder_attn.k_proj", .{li}),
                .cross_v = try self.takeLinFmt(sw, "decoder.layers.{d}.encoder_attn.v_proj", .{li}),
                .cross_o = try self.takeLinFmt(sw, "decoder.layers.{d}.encoder_attn.out_proj", .{li}),
                .cross_ln = try self.takeLnFmt(sw, "decoder.layers.{d}.encoder_attn_layer_norm", .{li}),
                .fc1 = try self.takeLinFmt(sw, "decoder.layers.{d}.fc1", .{li}),
                .fc2 = try self.takeLinFmt(sw, "decoder.layers.{d}.fc2", .{li}),
                .final_ln = try self.takeLnFmt(sw, "decoder.layers.{d}.final_layer_norm", .{li}),
            };
        }
        return self;
    }

    pub fn deinit(self: *BartDecoder) void {
        self.a.free(self.layers);
        self.freeOwned();
        self.a.destroy(self);
    }

    fn freeOwned(self: *BartDecoder) void {
        for (self.owned.items) |x| _ = mlx.mlx_array_free(x);
        self.owned.deinit(self.a);
    }

    fn keep(self: *BartDecoder, x: Array) !Array {
        errdefer _ = mlx.mlx_array_free(x);
        try self.owned.append(self.a, x);
        return x;
    }

    fn takeBf16(self: *BartDecoder, w: *resident.Weights, name: []const u8) !Array {
        const raw = w.get(name) orelse return error.MissingWeight;
        var g = Graph.init(self.a, self.s);
        defer g.deinit();
        const cast = try g.astype(raw, .bfloat16);
        try ops.evalMany(&.{cast});
        return self.keep(g.escape(cast));
    }

    fn takeLin(self: *BartDecoder, w: *resident.Weights, prefix: []const u8) !Linear {
        var wbuf: [192]u8 = undefined;
        var bbuf: [192]u8 = undefined;
        return .{
            .w = try self.takeBf16(w, try std.fmt.bufPrint(&wbuf, "{s}.weight", .{prefix})),
            .b = try self.takeBf16(w, try std.fmt.bufPrint(&bbuf, "{s}.bias", .{prefix})),
        };
    }

    fn takeLinFmt(self: *BartDecoder, w: *resident.Weights, comptime fmt: []const u8, args: anytype) !Linear {
        var buf: [192]u8 = undefined;
        return self.takeLin(w, try std.fmt.bufPrint(&buf, fmt, args));
    }

    fn takeLn(self: *BartDecoder, w: *resident.Weights, prefix: []const u8) !LayerNorm {
        var wbuf: [192]u8 = undefined;
        var bbuf: [192]u8 = undefined;
        return .{
            .w = try self.takeBf16(w, try std.fmt.bufPrint(&wbuf, "{s}.weight", .{prefix})),
            .b = try self.takeBf16(w, try std.fmt.bufPrint(&bbuf, "{s}.bias", .{prefix})),
        };
    }

    fn takeLnFmt(self: *BartDecoder, w: *resident.Weights, comptime fmt: []const u8, args: anytype) !LayerNorm {
        var buf: [192]u8 = undefined;
        return self.takeLn(w, try std.fmt.bufPrint(&buf, fmt, args));
    }

    /// Per-window KV cache (static cross-attention K/V + growing causal self-attention K/V).
    pub const Session = struct {
        a: std.mem.Allocator,
        cross_k: []Array,
        cross_v: []Array,
        self_k: []?Array,
        self_v: []?Array,
        pos: c_int = 0,

        pub fn deinit(self: *Session) void {
            for (self.cross_k) |x| _ = mlx.mlx_array_free(x);
            for (self.cross_v) |x| _ = mlx.mlx_array_free(x);
            for (self.self_k) |opt| if (opt) |x| {
                _ = mlx.mlx_array_free(x);
            };
            for (self.self_v) |opt| if (opt) |x| {
                _ = mlx.mlx_array_free(x);
            };
            self.a.free(self.cross_k);
            self.a.free(self.cross_v);
            self.a.free(self.self_k);
            self.a.free(self.self_v);
        }
    };

    /// Precomputes cross-attention K/V for every decoder layer from `[1, enc_len, 512]` encoder memory.
    pub fn startSession(self: *const BartDecoder, memory: Array) !Session {
        const n = self.layers.len;
        const heads: c_int = @intCast(self.cfg.num_attention_heads);
        const hd: c_int = @intCast(self.cfg.hidden_size / self.cfg.num_attention_heads);
        const enc_len = ops.shape(memory)[1];

        const ck = try self.a.alloc(Array, n);
        errdefer self.a.free(ck);
        const cv = try self.a.alloc(Array, n);
        errdefer self.a.free(cv);
        const sk = try self.a.alloc(?Array, n);
        errdefer self.a.free(sk);
        const sv = try self.a.alloc(?Array, n);
        errdefer self.a.free(sv);
        @memset(sk, null);
        @memset(sv, null);

        var built: usize = 0;
        errdefer for (0..built) |i| {
            _ = mlx.mlx_array_free(ck[i]);
            _ = mlx.mlx_array_free(cv[i]);
        };

        for (self.layers, 0..) |l, i| {
            var g = Graph.init(self.a, self.s);
            defer g.deinit();
            const k = try g.transpose(try g.reshape(try l.cross_k.forward(&g, memory), &.{ 1, enc_len, heads, hd }), &.{ 0, 2, 1, 3 });
            const v = try g.transpose(try g.reshape(try l.cross_v.forward(&g, memory), &.{ 1, enc_len, heads, hd }), &.{ 0, 2, 1, 3 });
            try ops.evalMany(&.{ k, v });
            ck[i] = g.escape(k);
            cv[i] = g.escape(v);
            built += 1;
        }
        return .{ .a = self.a, .cross_k = ck, .cross_v = cv, .self_k = sk, .self_v = sv };
    }

    /// Feeds `tokens` (prefill or single decode token) and writes the last row's f32 logits into `out_logits[0..vocab]`.
    pub fn step(self: *const BartDecoder, sess: *Session, tokens: []const u32, out_logits: []f32) !void {
        const heads: c_int = @intCast(self.cfg.num_attention_heads);
        const hd: c_int = @intCast(self.cfg.hidden_size / self.cfg.num_attention_heads);
        const width: c_int = @intCast(self.cfg.hidden_size);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const seq_len: c_int = @intCast(tokens.len);

        var g = Graph.init(self.a, self.s);
        defer g.deinit();

        const tok_arr = try g.fromSlice(u32, tokens, &.{seq_len});
        const tok_emb = try g.take(self.embed_tokens, tok_arr, 0);
        const pos_emb = try g.sliceAxis(self.embed_positions, 0, sess.pos + self.cfg.pos_offset, sess.pos + self.cfg.pos_offset + seq_len);
        var h = try self.layernorm_embedding.forward(&g, try g.expandDims(try g.add(tok_emb, pos_emb), 0));

        const new_k = try self.a.alloc(Array, self.layers.len);
        defer self.a.free(new_k);
        const new_v = try self.a.alloc(Array, self.layers.len);
        defer self.a.free(new_v);

        for (self.layers, 0..) |l, i| {
            // 1. Causal Self-Attention (Post-LN BART)
            const sq = try g.transpose(try g.reshape(try l.self_q.forward(&g, h), &.{ 1, seq_len, heads, hd }), &.{ 0, 2, 1, 3 });
            var sk = try g.transpose(try g.reshape(try l.self_k.forward(&g, h), &.{ 1, seq_len, heads, hd }), &.{ 0, 2, 1, 3 });
            var sv = try g.transpose(try g.reshape(try l.self_v.forward(&g, h), &.{ 1, seq_len, heads, hd }), &.{ 0, 2, 1, 3 });
            if (sess.self_k[i]) |pk| sk = try g.concat(&.{ pk, sk }, 2);
            if (sess.self_v[i]) |pv| sv = try g.concat(&.{ pv, sv }, 2);
            new_k[i] = sk;
            new_v[i] = sv;

            const self_attn = try g.reshape(
                try g.transpose(try g.sdpa(sq, sk, sv, scale, if (seq_len > 1) .causal else .none), &.{ 0, 2, 1, 3 }),
                &.{ 1, seq_len, width },
            );
            h = try l.self_ln.forward(&g, try g.add(h, try l.self_o.forward(&g, self_attn)));

            // 2. Encoder Cross-Attention (Post-LN BART)
            const cq = try g.transpose(try g.reshape(try l.cross_q.forward(&g, h), &.{ 1, seq_len, heads, hd }), &.{ 0, 2, 1, 3 });
            const cross_attn = try g.reshape(
                try g.transpose(try g.sdpa(cq, sess.cross_k[i], sess.cross_v[i], scale, .none), &.{ 0, 2, 1, 3 }),
                &.{ 1, seq_len, width },
            );
            h = try l.cross_ln.forward(&g, try g.add(h, try l.cross_o.forward(&g, cross_attn)));

            // 3. FFN (Post-LN BART)
            const ff = try l.fc2.forward(&g, try mert2.gelu(&g, try l.fc1.forward(&g, h)));
            h = try l.final_ln.forward(&g, try g.add(h, ff));
        }

        // Project only the last row through tied token_embedding.weight -> f32 logits [vocab].
        const last_h = try g.reshape(try g.sliceAxis(h, 1, seq_len - 1, seq_len), &.{ 1, width });
        const logits = try g.astype(try g.reshape(try g.matmul(last_h, try g.transpose(self.embed_tokens, &.{ 1, 0 })), &.{-1}), .float32);

        // Evaluate logits + updated caches together in one GPU submission.
        var eval_list: std.ArrayList(Array) = .empty;
        defer eval_list.deinit(self.a);
        try eval_list.ensureTotalCapacity(self.a, 1 + 2 * self.layers.len);
        eval_list.appendAssumeCapacity(logits);
        for (0..self.layers.len) |i| {
            eval_list.appendAssumeCapacity(new_k[i]);
            eval_list.appendAssumeCapacity(new_v[i]);
        }
        try ops.evalMany(eval_list.items);

        for (0..self.layers.len) |i| {
            if (sess.self_k[i]) |old| _ = mlx.mlx_array_free(old);
            if (sess.self_v[i]) |old| _ = mlx.mlx_array_free(old);
            sess.self_k[i] = g.escape(new_k[i]);
            sess.self_v[i] = g.escape(new_v[i]);
        }
        sess.pos += seq_len;

        const ptr = mlx.mlx_array_data_float32(logits) orelse return error.NoData;
        @memcpy(out_logits[0..self.cfg.vocab_size], ptr[0..self.cfg.vocab_size]);
    }
};

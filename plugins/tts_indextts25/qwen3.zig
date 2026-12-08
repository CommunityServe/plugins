//! Qwen3-0.6B text-to-emotion inference. This is an original Zig port of the Qwen3 op sequence in
//! `windextts_mlx/models/qwen3.py` (`Qwen3Attention`, `Qwen3DecoderLayer`, `Qwen3ForCausalLM`; WIndexTTS),
//! with the pack's mlx-lm quantized layout. All projections, including the tied embedding head, stay in their
//! 8-bit group-64 representation. Generation follows mlx-lm. It prefills all but the last prompt token, then
//! decodes that token alone. The split changes the bf16 accumulation order. The change shows when the
//! next-token argmax is a near tie.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const log = @import("mlx_serve").log;
const weights_mod = @import("mlx_serve").weights.load;
const tokenizer_mod = @import("mlx_serve").tokenizer;
const Tokenizer = @import("mlx_serve").tokenizer.Tokenizer;
const embedding = @import("mlx_serve").blocks.embedding;
const common = @import("common.zig");
const qwen_emo = @import("qwen_emo.zig");

const Array = mlx.mlx_array;
const S = mlx.mlx_stream;
const Scope = @import("mlx_serve").mlx_scope.Scope;
const Weights = weights_mod.Weights;

const layer_count = 28;
const hidden_size = 1024;
const q_heads = 16;
const kv_heads = 8;
const head_dim = 128;
const intermediate_size = 3072;
const vocab_size = 151936;
const norm_eps: f32 = 1e-6;
const rope_theta: f32 = 1e6;
const group_size = 64;
const bits = 8;

const RawConfig = struct {
    model_type: []const u8 = "",
    hidden_act: []const u8 = "",
    hidden_size: usize = 0,
    intermediate_size: usize = 0,
    num_attention_heads: usize = 0,
    num_hidden_layers: usize = 0,
    num_key_value_heads: usize = 0,
    head_dim: usize = 0,
    vocab_size: usize = 0,
    rms_norm_eps: f32 = 0,
    rope_theta: f64 = 0,
    tie_word_embeddings: bool = false,
    attention_bias: bool = true,
    quantization: Quantization = .{},

    const Quantization = struct {
        group_size: usize = 0,
        bits: usize = 0,
        mode: []const u8 = "",
    };
};

fn unsupported(comptime fmt: []const u8, args: anytype) error{UnsupportedIndexttsGeometry} {
    log.err("[indextts] qwen3: " ++ fmt ++ "\n", args);
    return error.UnsupportedIndexttsGeometry;
}

fn checkConfig(io: std.Io, allocator: std.mem.Allocator, dir: []const u8) !void {
    const path = try std.fs.path.join(allocator, &.{ dir, "config.json" });
    defer allocator.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(1 << 20));
    defer allocator.free(bytes);
    const parsed = std.json.parseFromSlice(RawConfig, allocator, bytes, .{ .ignore_unknown_fields = true }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return unsupported("config.json does not parse: {s}", .{@errorName(err)}),
    };
    defer parsed.deinit();
    const c = parsed.value;
    if (!std.mem.eql(u8, c.model_type, "qwen3") or
        !std.mem.eql(u8, c.hidden_act, "silu") or
        c.hidden_size != hidden_size or c.intermediate_size != intermediate_size or
        c.num_attention_heads != q_heads or c.num_hidden_layers != layer_count or
        c.num_key_value_heads != kv_heads or c.head_dim != head_dim or c.vocab_size != vocab_size or
        c.rms_norm_eps != norm_eps or c.rope_theta != rope_theta or
        !c.tie_word_embeddings or c.attention_bias or
        c.quantization.group_size != group_size or c.quantization.bits != bits or
        !std.mem.eql(u8, c.quantization.mode, "affine"))
    {
        return unsupported("config.json is not the supported Qwen3-0.6B 8-bit affine geometry", .{});
    }
}

/// One bias-free affine quantized linear. The packed weight is [out, in / 4]. It has one scale and one
/// quantization bias per 64 input elements.
const QLinear = struct {
    w: Array,
    scales: Array,
    biases: Array,

    fn load(o: *common.Owned, w: *const Weights, base: []const u8, in_dim: usize, out_dim: usize, dt: ?mlx.mlx_dtype) !QLinear {
        var buf: [192]u8 = undefined;
        const kw = common.key(&buf, "{s}.weight", .{base});
        const weight = try o.ownShaped(w, kw, &.{ out_dim, in_dim / 4 });
        if (mlx.mlx_array_dtype(weight) != .uint32) return unsupported("{s} is not packed uint32", .{kw});
        const ks = common.key(&buf, "{s}.scales", .{base});
        const scales = try o.ownShaped(w, ks, &.{ out_dim, in_dim / group_size });
        const kb = common.key(&buf, "{s}.biases", .{base});
        const biases = try o.ownShaped(w, kb, &.{ out_dim, in_dim / group_size });
        if (mlx.mlx_array_dtype(scales) != mlx.mlx_array_dtype(biases) or
            (dt != null and mlx.mlx_array_dtype(scales) != dt.?))
        {
            return unsupported("{s}: quantization scales and biases have inconsistent dtypes", .{base});
        }
        const k_bias = common.key(&buf, "{s}.bias", .{base});
        if (w.get(k_bias) != null) return unsupported("{s} has a bias; this Qwen3 layout has none", .{k_bias});
        return .{ .w = weight, .scales = scales, .biases = biases };
    }

    fn project(self: *const QLinear, sc: *Scope, x: Array) !Array {
        const xc = if (mlx.mlx_array_dtype(x) == mlx.mlx_array_dtype(self.scales)) x else try sc.astype(x, mlx.mlx_array_dtype(self.scales));
        return sc.qmm(xc, self.w, self.scales, self.biases, group_size, bits);
    }
};

const Layer = struct {
    input_norm: Array,
    post_norm: Array,
    q_norm: Array,
    k_norm: Array,
    q: QLinear,
    k: QLinear,
    v: QLinear,
    o: QLinear,
    gate: QLinear,
    up: QLinear,
    down: QLinear,
};

fn ownNorm(o: *common.Owned, w: *const Weights, key: []const u8, width: usize, dt: mlx.mlx_dtype) !Array {
    const out = try o.ownShaped(w, key, &.{width});
    if (mlx.mlx_array_dtype(out) != dt) return unsupported("{s}: norm dtype differs from the activation dtype", .{key});
    return out;
}

fn loadLayer(o: *common.Owned, w: *const Weights, li: usize, dt: mlx.mlx_dtype) !Layer {
    var buf: [160]u8 = undefined;
    var layer: Layer = undefined;
    layer.input_norm = try ownNorm(o, w, common.key(&buf, "model.layers.{d}.input_layernorm.weight", .{li}), hidden_size, dt);
    layer.post_norm = try ownNorm(o, w, common.key(&buf, "model.layers.{d}.post_attention_layernorm.weight", .{li}), hidden_size, dt);
    layer.q_norm = try ownNorm(o, w, common.key(&buf, "model.layers.{d}.self_attn.q_norm.weight", .{li}), head_dim, dt);
    layer.k_norm = try ownNorm(o, w, common.key(&buf, "model.layers.{d}.self_attn.k_norm.weight", .{li}), head_dim, dt);
    layer.q = try QLinear.load(o, w, common.key(&buf, "model.layers.{d}.self_attn.q_proj", .{li}), hidden_size, q_heads * head_dim, dt);
    layer.k = try QLinear.load(o, w, common.key(&buf, "model.layers.{d}.self_attn.k_proj", .{li}), hidden_size, kv_heads * head_dim, dt);
    layer.v = try QLinear.load(o, w, common.key(&buf, "model.layers.{d}.self_attn.v_proj", .{li}), hidden_size, kv_heads * head_dim, dt);
    layer.o = try QLinear.load(o, w, common.key(&buf, "model.layers.{d}.self_attn.o_proj", .{li}), q_heads * head_dim, hidden_size, dt);
    layer.gate = try QLinear.load(o, w, common.key(&buf, "model.layers.{d}.mlp.gate_proj", .{li}), hidden_size, intermediate_size, dt);
    layer.up = try QLinear.load(o, w, common.key(&buf, "model.layers.{d}.mlp.up_proj", .{li}), hidden_size, intermediate_size, dt);
    layer.down = try QLinear.load(o, w, common.key(&buf, "model.layers.{d}.mlp.down_proj", .{li}), intermediate_size, hidden_size, dt);
    return layer;
}

const KV = struct {
    k: Array = common.none,
    v: Array = common.none,
};

const Cache = struct {
    allocator: std.mem.Allocator,
    entries: []KV,
    len: usize = 0,

    fn init(allocator: std.mem.Allocator) !Cache {
        const entries = try allocator.alloc(KV, layer_count);
        @memset(entries, .{});
        return .{ .allocator = allocator, .entries = entries };
    }

    fn deinit(self: *Cache) void {
        for (self.entries) |entry| {
            common.freeArr(entry.k);
            common.freeArr(entry.v);
        }
        self.allocator.free(self.entries);
        self.* = undefined;
    }
};

fn cacheAppend(sc: *Scope, slot: *Array, piece: Array) !Array {
    const full = if (slot.ctx == null) piece else try sc.concat(&.{ slot.*, piece }, 2);
    const retained = sc.out(full);
    common.freeArr(slot.*);
    slot.* = retained;
    return full;
}

pub const Model = struct {
    allocator: std.mem.Allocator,
    owned: common.Owned,
    tok: Tokenizer,
    layers: []Layer = &.{},
    embed: QLinear = undefined,
    norm: Array = common.none,
    dt: mlx.mlx_dtype = undefined,

    /// `dir` holds `config.json`, `model.safetensors`, `tokenizer.json`.
    pub fn load(io: std.Io, allocator: std.mem.Allocator, dir: []const u8) !Model {
        try checkConfig(io, allocator, dir);
        const weight_path = try std.fs.path.join(allocator, &.{ dir, "model.safetensors" });
        defer allocator.free(weight_path);
        var weights = try weights_mod.loadWeightsSingleFile(allocator, weight_path);
        defer weights.deinit();

        var self = Model{
            .allocator = allocator,
            .owned = .{ .tag = "qwen3", .alloc = allocator },
            .tok = try tokenizer_mod.loadTokenizer(io, allocator, dir),
        };
        errdefer self.deinit();
        self.embed = try QLinear.load(&self.owned, &weights, "model.embed_tokens", hidden_size, vocab_size, null);
        self.dt = mlx.mlx_array_dtype(self.embed.scales);
        if (self.dt != .bfloat16 and self.dt != .float16) return unsupported("activation dtype {s} is not bf16 or f16", .{@tagName(self.dt)});
        self.norm = try ownNorm(&self.owned, &weights, "model.norm.weight", hidden_size, self.dt);
        self.layers = try allocator.alloc(Layer, layer_count);
        for (self.layers, 0..) |*layer, li| layer.* = try loadLayer(&self.owned, &weights, li, self.dt);
        return self;
    }

    pub fn deinit(self: *Model) void {
        self.tok.deinit();
        self.owned.deinit();
        if (self.layers.len > 0) self.allocator.free(self.layers);
        self.* = undefined;
    }

    /// Returns the token ids of `prompt`. The caller frees them.
    pub fn encode(self: *const Model, allocator: std.mem.Allocator, prompt: []const u8) ![]u32 {
        return self.tok.encode(allocator, prompt);
    }

    fn block(sc: *Scope, layer: *const Layer, li: usize, x: Array, cache: *Cache) !Array {
        const len: c_int = @intCast(mlx.getShape(x)[1]);
        const offset: c_int = @intCast(cache.len);
        const xn = try sc.rms(x, layer.input_norm, norm_eps);
        const q = try layer.q.project(sc, xn);
        const k = try layer.k.project(sc, xn);
        const v = try layer.v.project(sc, xn);
        const q4 = try sc.reshape(q, &.{ 1, len, q_heads, head_dim });
        const k4 = try sc.reshape(k, &.{ 1, len, kv_heads, head_dim });
        const v4 = try sc.reshape(v, &.{ 1, len, kv_heads, head_dim });
        const qt = try sc.transpose(try sc.rms(q4, layer.q_norm, norm_eps), &.{ 0, 2, 1, 3 });
        const kt = try sc.transpose(try sc.rms(k4, layer.k_norm, norm_eps), &.{ 0, 2, 1, 3 });
        const vt = try sc.transpose(v4, &.{ 0, 2, 1, 3 });
        const qr = try sc.ropeAt(qt, head_dim, rope_theta, offset);
        const kr = try sc.ropeAt(kt, head_dim, rope_theta, offset);
        const k_full = try cacheAppend(sc, &cache.entries[li].k, kr);
        const v_full = try cacheAppend(sc, &cache.entries[li].v, vt);
        const scale: f32 = 1.0 / @sqrt(@as(f32, head_dim));
        const attended = try sc.sdpaMode(qr, k_full, v_full, scale, if (len > 1) "causal" else "");
        const attn_out = try layer.o.project(sc, try sc.merge(attended));
        const h = try sc.add(x, attn_out);
        const p = try sc.rms(h, layer.post_norm, norm_eps);
        const gate = try layer.gate.project(sc, p);
        const up = try layer.up.project(sc, p);
        const activated = try sc.mul(try sc.silu(gate), up);
        return sc.add(h, try layer.down.project(sc, activated));
    }

    fn forward(self: *const Model, allocator: std.mem.Allocator, s: S, ids: []const u32, cache: *Cache) !u32 {
        if (ids.len == 0) return unsupported("an empty prompt cannot be prefilled", .{});
        var sc = Scope.init(allocator, s);
        defer sc.deinit();
        const len: c_int = @intCast(ids.len);
        const id_arr = try sc.keep(mlx.mlx_array_new_data(@constCast(ids.ptr), &.{ 1, len }, 2, .uint32));
        var x = try sc.keep(try embedding.gatherQuantizedRows(
            s,
            self.embed.w,
            self.embed.scales,
            self.embed.biases,
            id_arr,
            group_size,
            bits,
            .affine,
            common.none,
            .{ .value = self.dt, .has_value = true },
        ));
        // One layer per scope. A prefill evaluates each layer before the next is built, so one layer's
        // intermediates are alive at a time. A decode step runs as one graph, which the argmax below evaluates.
        const per_layer = ids.len > 1;
        for (self.layers, 0..) |*layer, li| {
            var layer_scope = Scope.init(allocator, s);
            defer layer_scope.deinit();
            const next = layer_scope.out(try block(&layer_scope, layer, li, x, cache));
            x = try sc.keep(next);
            if (per_layer) try mlx.check(mlx.mlx_array_eval(next));
        }
        const last = try sc.slice(x, 1, len - 1, len);
        const normed = try sc.rms(last, self.norm, norm_eps);
        const logits = try self.embed.project(&sc, normed);
        var next = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(next);
        try mlx.check(mlx.mlx_argmax_axis(&next, logits, -1, false, s));
        try mlx.check(mlx.mlx_array_eval(next));
        const data = mlx.mlx_array_data_uint32(next) orelse return error.MlxError;
        cache.len += ids.len;
        return data[0];
    }

    /// Greedy decode of at most `qwen_emo.max_new_tokens`, stopping before `qwen_emo.eos_id`. Appends the
    /// generated tokens' text to `out`. The prompt is never truncated. Its length is the caller's check.
    pub fn generate(self: *Model, allocator: std.mem.Allocator, s: mlx.mlx_stream, prompt_ids: []const u32, out: *std.ArrayList(u8)) !void {
        var cache = try Cache.init(allocator);
        defer cache.deinit();
        var generated: std.ArrayList(u32) = .empty;
        defer generated.deinit(allocator);
        var next = if (prompt_ids.len > 1) blk: {
            _ = try self.forward(allocator, s, prompt_ids[0 .. prompt_ids.len - 1], &cache);
            break :blk try self.forward(allocator, s, prompt_ids[prompt_ids.len - 1 ..], &cache);
        } else try self.forward(allocator, s, prompt_ids, &cache);
        while (next != qwen_emo.eos_id and generated.items.len < qwen_emo.max_new_tokens) {
            try generated.append(allocator, next);
            if (generated.items.len == qwen_emo.max_new_tokens) break;
            next = try self.forward(allocator, s, &.{next}, &cache);
        }
        const text = try self.tok.decode(allocator, generated.items, false);
        defer allocator.free(text);
        try out.appendSlice(allocator, text);
    }
};

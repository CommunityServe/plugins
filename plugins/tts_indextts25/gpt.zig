//! The GPT AR stack, with the sampler and loop internals for stages 2–4. The stack is pre-LN GPT2 blocks with a
//! fused c_attn, gelu_approx and a KV concat cache, fixed mel positions read through
//! `mel_pos_embedding.get_fixed_embedding(generated)`, and the mel head. The sampler runs on the host. The
//! embeddings, heads and conditioning lines are f16 and must load with `keep_f16`. The kit's default f16-to-bf16
//! narrow would drop 3 mantissa bits of every group scale.
//!
//! The numerics mirror `mlx_indextts` op for op:
//!   • `prepare_inputs` in `gpt_v25.py` left-pads to C+T+2 and numbers the text positions from 0.
//!   • `generation_attention_mask` in `gpt_v25.py` adds a causal triu term and a padding term, both additive −1e9
//!     in f32 and finite on purpose. A pad row's softmax row is fully masked. With −inf there its weights would be
//!     NaN, and that 0×NaN would then make every later query NaN through the masked K/V. −1e9 keeps the weights
//!     tiny but real, like the reference.
//!   • `GPT2Attention.__call__`, `GPT2MLP.__call__` and `GPT2Block.__call__` in `gpt2.py` give the block forward:
//!     pre-LN, the fused c_attn split, the KV concat and gelu_approx. The layer norms and the attention are MLX's
//!     fused kernels, and their sums are in f32.
//!   • The tail of `generate_step` in `gpt_v25.py` runs ln_f, then final_norm, then mel_head on the last row.
//!   • `LearnedPositionEmbedding.get_fixed_embedding` in `attention.py` reads row len(generated), and row 0 for the
//!     prefill's start row.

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
const SCALE_2_OVER_SQRT_PI: f32 = 0.7978845608028654; // gelu_approx tanh form

pub const SampleOpts = struct {
    temperature: f32,
    top_k: u32,
    top_p: f32,
    repetition_penalty: f32,
};

pub const Rng = std.Random.DefaultPrng;

/// The per-layer KV concat cache that the AR loop grows. K and V are f16 device arrays of shape
/// [1, heads, len, head_dim], and `len` is the consumed sequence length. The cache owns the allocator it was
/// built with. `prefill` and `step` grow it through `kv.alloc`, and `deinit` frees everything it holds.
pub const KvCache = struct {
    alloc: std.mem.Allocator,
    k: []Array,
    v: []Array,
    len: usize = 0,

    pub fn deinit(self: *KvCache) void {
        for (self.k) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        }
        for (self.v) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        }
        self.alloc.free(self.k);
        self.alloc.free(self.v);
        self.* = .{ .alloc = undefined, .k = &.{}, .v = &.{} };
    }
};

/// Stage 3's output, ready for `prefill`. It holds the left-padded input embeddings [1, 3+T_t+2, dim] in f16 and
/// the additive pad mask, which is 0 at the pad rows.
pub const Prepared = struct {
    emb: Array,
    pad_mask: ?Array,

    /// Single-use. `prefill` frees both handles exactly once. Arrays pass by value with one reference, so this
    /// free is the only one.
    fn freeArrays(self: *const Prepared) void {
        if (self.emb.ctx != null) _ = mlx.mlx_array_free(self.emb);
        if (self.pad_mask) |m| {
            if (m.ctx != null) _ = mlx.mlx_array_free(m);
        }
    }
};

/// One affine-quantized linear (`ops.qmm`, transpose_w=true): `w` is the packed
/// U32 [out, in*bits/32], `scales`/`biases` f16 [out, in/group], `bias` f16 [out].
const QLinear = struct {
    w: Array,
    scales: Array,
    biases: Array,
    bias: Array,
    bits: u32,
    group_size: u32,
};

const Block = struct {
    ln1_w: Array,
    ln1_b: Array,
    ln2_w: Array,
    ln2_b: Array,
    attn_in: QLinear,
    attn_out: QLinear,
    fc: QLinear,
    proj: QLinear,
};

fn loadQLinear(o: *common.Owned, w: *const Weights, comptime prefix_fmt: []const u8, li: usize, in_dim: usize) !QLinear {
    var kb: [96]u8 = undefined;
    var vb: [112]u8 = undefined;
    const base = try std.fmt.bufPrint(&kb, prefix_fmt, .{li});

    const kw = try std.fmt.bufPrint(&vb, "{s}.weight", .{base});
    const warr = w.get(kw) orelse return common.missing(kw);
    const ks = try std.fmt.bufPrint(&vb, "{s}.scales", .{base});
    const sarr = w.get(ks) orelse return common.missing(ks);
    const kbb = try std.fmt.bufPrint(&vb, "{s}.biases", .{base});
    const barr = w.get(kbb) orelse return common.missing(kbb);
    const kbias = try std.fmt.bufPrint(&vb, "{s}.bias", .{base});
    const bias = w.get(kbias) orelse return common.missing(kbias);

    const shp = mlx.getShape(warr);
    const sshp = mlx.getShape(sarr);
    const out_dim: usize = @intCast(shp[0]);
    const words: usize = @intCast(shp[1]);
    const scales_cols: usize = @intCast(sshp[1]);
    const bias_cols: usize = @intCast(mlx.getShape(bias)[mlx.getShape(bias).len - 1]);
    if (shp.len != 2 or sshp.len != 2 or sshp[0] != shp[0] or bias_cols != out_dim) {
        log.err("[indextts] {s}: packed shape {any}/scales {any} disagrees\n", .{ kw, shp, sshp });
        return error.UnsupportedIndexttsGeometry;
    }
    // A division rounds a non-multiple down to a width that looks supported, so the scan matches the product.
    var solved: ?usize = null;
    for (config.gpt_bit_widths) |b| {
        if (words * 32 == in_dim * b) solved = b;
    }
    const bits = solved orelse {
        log.err("[indextts] {s}: {d} words over in_dim {d} solves no supported bit width\n", .{ kw, words, in_dim });
        return error.UnsupportedIndexttsGeometry;
    };
    if (in_dim % scales_cols != 0) {
        log.err("[indextts] {s}: in_dim {d} not divisible by {d} scale groups\n", .{ kw, in_dim, scales_cols });
        return error.UnsupportedIndexttsGeometry;
    }
    const group: usize = in_dim / scales_cols;
    if (group == 0 or (group & (group - 1)) != 0 or group > 128 or !config.gptBitsLoaded(bits)) {
        log.err("[indextts] {s}: unsolvable quant geometry (bits {d}, group {d})\n", .{ kw, bits, group });
        return error.UnsupportedIndexttsGeometry;
    }

    return .{
        .w = try o.copy(warr),
        .scales = try o.copy(sarr),
        .biases = try o.copy(barr),
        .bias = try o.copy(bias),
        .bits = @intCast(bits),
        .group_size = @intCast(group),
    };
}

/// An owned copy of a pack tensor, shape-checked against `want` by name.
fn own(o: *common.Owned, w: *const Weights, key_buf: []const u8, want: []const usize) !Array {
    const arr = w.get(key_buf) orelse return common.missing(key_buf);
    const shp = mlx.getShape(arr);
    if (shp.len != want.len) {
        log.err("[indextts] {s}: rank {d} != {d}\n", .{ key_buf, shp.len, want.len });
        return error.UnsupportedIndexttsGeometry;
    }
    for (shp, want) |got, expected| {
        if (@as(usize, @intCast(got)) != expected) {
            log.err("[indextts] {s}: shape {any} != {any}\n", .{ key_buf, shp, want });
            return error.UnsupportedIndexttsGeometry;
        }
    }
    return o.copy(arr);
}

/// The text table is Python's `Embedding(number_text_tokens + 1, dim)`. A table with exactly `vocab` or
/// `vocab + 1` rows loads, and any other row count is refused by name.
fn ownTextTable(o: *common.Owned, w: *const Weights, key_buf: []const u8, vocab: usize, dim: usize) !Array {
    const arr = w.get(key_buf) orelse return common.missing(key_buf);
    const shp = mlx.getShape(arr);
    const rows: usize = if (shp.len == 2) @intCast(shp[0]) else 0;
    const cols: usize = if (shp.len == 2) @intCast(shp[1]) else 0;
    if (shp.len != 2 or cols != dim or (rows != vocab and rows != vocab + 1)) {
        log.err("[indextts] {s}: shape {any} != [{d}|{d}, {d}]\n", .{ key_buf, shp, vocab, vocab + 1, dim });
        return error.UnsupportedIndexttsGeometry;
    }
    return o.copy(arr);
}

fn loadBlock(o: *common.Owned, w: *const Weights, li: usize, dim: usize) !Block {
    var kb: [64]u8 = undefined;
    var b: Block = undefined;

    b.ln1_w = try own(o, w, try std.fmt.bufPrint(&kb, "gpt.h.{d}.ln_1.weight", .{li}), &.{dim});
    b.ln1_b = try own(o, w, try std.fmt.bufPrint(&kb, "gpt.h.{d}.ln_1.bias", .{li}), &.{dim});
    b.ln2_w = try own(o, w, try std.fmt.bufPrint(&kb, "gpt.h.{d}.ln_2.weight", .{li}), &.{dim});
    b.ln2_b = try own(o, w, try std.fmt.bufPrint(&kb, "gpt.h.{d}.ln_2.bias", .{li}), &.{dim});
    b.attn_in = try loadQLinear(o, w, "gpt.h.{d}.attn.c_attn", li, dim);
    b.attn_out = try loadQLinear(o, w, "gpt.h.{d}.attn.c_proj", li, dim);
    b.fc = try loadQLinear(o, w, "gpt.h.{d}.mlp.c_fc", li, dim);
    const inter: usize = @intCast(mlx.getShape(b.fc.w)[0]);
    b.proj = try loadQLinear(o, w, "gpt.h.{d}.mlp.c_proj", li, inter);
    return b;
}

/// The pure host math behind `prepare_inputs` in `gpt_v25.py`. It strips every start/stop id, adds one canonical
/// pair and pads on the left so that the window is `cond_rows + original_text_len + 2`. `buf` needs `ids.len + 2`
/// slots and receives the canonical ids.
pub const PrepGeometry = struct {
    canonical_len: usize,
    pad: usize,
};

pub fn prepGeometry(buf: []u32, ids: []const u32, start_text: u32, stop_text: u32) error{OutOfMemory}!PrepGeometry {
    if (buf.len < ids.len + 2) return error.OutOfMemory;
    var n: usize = 0;
    for (ids) |t| {
        if (t != start_text and t != stop_text) {
            buf[n] = t;
            n += 1;
        }
    }
    var i = n;
    while (i > 0) : (i -= 1) buf[i] = buf[i - 1];
    buf[0] = start_text;
    buf[n + 1] = stop_text;
    const canonical_len = n + 2;
    return .{ .canonical_len = canonical_len, .pad = ids.len + 2 - canonical_len };
}

/// The fixed mel position that `get_fixed_embedding` reads this step. The prefill consumed `ar_base` rows, and its
/// last one carried row 0, so after k appended codes the row is k.
pub fn fixedRow(kv_len: usize, ar_base: usize) usize {
    return kv_len - ar_base + 1;
}

fn scFull(sc: *Scope, shape: []const c_int, val: Array, dt: mlx.mlx_dtype) !Array {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_full(&o, shape.ptr, shape.len, val, dt, sc.s), &o);
}

fn scTriu(sc: *Scope, x: Array, k: c_int) !Array {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_triu(&o, x, k, sc.s), &o);
}

fn scGreater(sc: *Scope, a: Array, b: Array) !Array {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_greater(&o, a, b, sc.s), &o);
}

pub const Gpt = struct {
    cfg: *const config.Config,
    alloc: std.mem.Allocator,
    o: common.Owned,
    /// The activation dtype, taken from the embedding tables. The published pack has f16 and the fixture bf16.
    dt: mlx.mlx_dtype = undefined,
    text_emb: Array = none,
    text_pos: Array = none,
    lang_emb: Array = none,
    mel_emb: Array = none,
    mel_pos: Array = none,
    head_w: Array = none,
    head_b: Array = none,
    final_norm_w: Array = none,
    final_norm_b: Array = none,
    ln_f_w: Array = none,
    ln_f_b: Array = none,
    blocks: []Block = &.{},
    /// Host f32 logits, engine-readable until the next `prefill`/`step`.
    logits_buf: []f32 = &.{},
    /// `kv.len` right after the last prefill. It is the base of the fixed-row counter.
    ar_base: usize = 0,
    /// The current window's left-pad width, set by `prepareInputs`.
    pad_count: usize = 0,

    /// Loads the embeddings, heads, per-block linears and conditioning lines from the pack's `gpt.safetensors`
    /// view. Quantized triplets stay packed. A missing tensor is refused by name with
    /// error.MissingIndexttsWeight, and a shape that disagrees with `cfg` is refused by name with
    /// error.UnsupportedIndexttsGeometry.
    pub fn load(alloc: std.mem.Allocator, w: *const Weights, cfg: *const config.Config) !Gpt {
        var self = Gpt{ .cfg = cfg, .alloc = alloc, .o = .{ .tag = "gpt", .alloc = alloc } };
        errdefer self.release();
        const o = &self.o;

        const dim: usize = cfg.dim;
        const heads: usize = cfg.heads;
        if (heads == 0 or @rem(dim, heads) != 0) return error.UnsupportedIndexttsGeometry;

        self.text_emb = try ownTextTable(o, w, "text_embedding.weight", cfg.text_vocab, dim);
        self.text_pos = try own(o, w, "text_pos_embedding.emb.weight", &.{ cfg.max_text_tokens + 2, dim });
        self.lang_emb = try own(o, w, "lang_embedding.weight", &.{ cfg.lang_table_rows, dim });
        self.mel_emb = try own(o, w, "mel_embedding.weight", &.{ cfg.mel_codes, dim });
        self.mel_pos = try own(o, w, "mel_pos_embedding.emb.weight", &.{ cfg.max_mel_tokens + 3, dim });
        self.head_w = try own(o, w, "mel_head.weight", &.{ cfg.mel_codes, dim });
        self.head_b = try own(o, w, "mel_head.bias", &.{cfg.mel_codes});
        self.final_norm_w = try own(o, w, "final_norm.weight", &.{dim});
        self.final_norm_b = try own(o, w, "final_norm.bias", &.{dim});
        self.ln_f_w = try own(o, w, "gpt.ln_f.weight", &.{dim});
        self.ln_f_b = try own(o, w, "gpt.ln_f.bias", &.{dim});

        self.dt = mlx.mlx_array_dtype(self.text_emb);
        self.blocks = try alloc.alloc(Block, cfg.layers);
        for (0..cfg.layers) |li| {
            self.blocks[li] = try loadBlock(o, w, li, dim);
            // The MLP's plain bias carries the activation dtype, f16 in the published pack and bf16 in the
            // fixture. The packed `.weight` itself is U32 and never compares against it.
            if (mlx.mlx_array_dtype(self.blocks[li].fc.bias) != self.dt) return error.UnsupportedIndexttsGeometry;
        }

        self.logits_buf = try alloc.alloc(f32, cfg.mel_codes);
        return self;
    }

    fn release(self: *Gpt) void {
        self.o.deinit();
        if (self.blocks.len > 0) self.alloc.free(self.blocks);
        if (self.logits_buf.len > 0) self.alloc.free(self.logits_buf);
        self.* = .{ .cfg = self.cfg, .alloc = self.alloc, .o = self.o };
    }

    pub fn deinit(self: *Gpt) void {
        self.release();
        self.* = undefined;
    }

    pub fn initKv(self: *const Gpt, alloc: std.mem.Allocator) !KvCache {
        _ = self;
        const k = try alloc.alloc(Array, 0);
        const v = try alloc.alloc(Array, 0);
        return .{ .alloc = alloc, .k = k, .v = v, .len = 0 };
    }

    /// Stage 3. The conditioning prefix (1,3,dim), the segment's text ids and the language row become input
    /// embeddings, left-padded to a fixed C+T+2 window with a pad mask. `cond` is the (1,3,dim) f16 prefix from
    /// emo_vec.condPrefix.
    pub fn prepareInputs(self: *Gpt, ids: []const u32, lang_id: u32, cond: Array, s: S) !Prepared {
        const cfg = self.cfg;
        const cshp = mlx.getShape(cond);
        if (cshp.len != 3 or cshp[0] != 1 or @as(usize, @intCast(cshp[2])) != cfg.dim) {
            return error.UnsupportedIndexttsGeometry;
        }
        const cond_rows: usize = @intCast(cshp[1]);
        if (lang_id >= cfg.lang_table_rows) return error.LangRowOutOfRange;
        const text_rows: usize = @intCast(mlx.getShape(self.text_emb)[0]);

        var buf: []u32 = try self.alloc.alloc(u32, ids.len + 2);
        defer self.alloc.free(buf);
        const geo = try prepGeometry(buf, ids, cfg.start_text, cfg.stop_text);
        for (buf[0..geo.canonical_len]) |t| {
            if (t >= text_rows) return error.TokenIdOutOfRange;
        }
        const lang_i32: i32 = @intCast(lang_id);

        const tcl: c_int = @intCast(geo.canonical_len);
        const pad: c_int = @intCast(geo.pad);
        var sc = Scope.init(self.alloc, s);
        defer sc.deinit();

        // text_embedding(canonical) + text_pos.emb(arange(Tc)) + lang_embedding[lang]
        // This is `prepare_inputs` in `gpt_v25.py`. The positions start at 0 regardless of the left padding.
        const ids_arr = try sc.keep(mlx.mlx_array_new_data(buf.ptr, &.{ 1, tcl }, 2, .int32));
        const text = try sc.take(self.text_emb, ids_arr);
        const pos = try sc.reshape(try sc.arange(0, tcl, 1), &.{ 1, tcl });
        const pos_emb = try sc.take(self.text_pos, pos);
        const lang_ids = try sc.keep(mlx.mlx_array_new_data(@ptrCast(&lang_i32), &.{1}, 1, .int32));
        const lang_row = try sc.take(self.lang_emb, lang_ids);
        var text_emb = try sc.add(text, pos_emb);
        text_emb = try sc.add(text_emb, lang_row);

        var pieces: [3]Array = undefined;
        var npieces: usize = 0;
        if (geo.pad > 0) {
            pieces[npieces] = try sc.zeros(&.{ 1, pad, @intCast(cfg.dim) }, self.dt);
            npieces += 1;
        }
        pieces[npieces] = cond;
        npieces += 1;
        pieces[npieces] = text_emb;
        npieces += 1;
        const emb = try sc.concat(pieces[0..npieces], 1);

        const total: usize = geo.pad + cond_rows + geo.canonical_len;
        const mask_host = try self.alloc.alloc(i32, total);
        defer self.alloc.free(mask_host);
        for (mask_host[0..total]) |*m| m.* = 1;
        @memset(mask_host[0..geo.pad], 0);
        const mask = try sc.fromI32(mask_host, &.{ 1, @intCast(total) });

        self.pad_count = geo.pad;
        return .{ .emb = sc.out(emb), .pad_mask = sc.out(mask) };
    }

    /// The prefill pass. It runs every block over `p.emb`, fills `kv` and returns the last position's mel-head
    /// logits as host f32 [cfg.mel_codes]. The engine may read that buffer until the next call.
    pub fn prefill(self: *Gpt, p: Prepared, kv: *KvCache, s: S) ![]f32 {
        defer p.freeArrays();
        var sc = Scope.init(self.alloc, s);
        defer sc.deinit();

        try self.resetKv(kv);

        // The start-of-mel row is mel_embedding(start) + get_fixed_embedding(0), as `_generate_semantic_codes` in
        // `generate_v25.py` builds it. It is appended after the padded window.
        const start_i32: i32 = @intCast(self.cfg.start_mel);
        const start_ids = try sc.keep(mlx.mlx_array_new_data(@ptrCast(&start_i32), &.{ 1, 1 }, 2, .int32));
        const mel0 = try sc.take(self.mel_emb, start_ids);
        const row_ids = try sc.keep(mlx.mlx_array_new_data(@ptrCast(&i32_zero), &.{1}, 1, .int32));
        const pos0 = try sc.reshape(try sc.take(self.mel_pos, row_ids), &.{ 1, 1, @intCast(self.cfg.dim) });
        const mel_start = try sc.add(mel0, pos0);
        // The mel-start column is always an unpadded position, because `_generate_semantic_codes` in
        // `generate_v25.py` appends ones after the mask. The pad mask goes in front of it unchanged.
        const pm = p.pad_mask orelse try common.ones(&sc, &.{ 1, @intCast(mlx.getShape(p.emb)[1]) }, .int32);
        const one_mask = try common.ones(&sc, &.{ 1, 1 }, .int32);
        const mask = try sc.concat(&.{ pm, one_mask }, 1);

        const emb = try sc.concat(&.{ p.emb, mel_start }, 1);
        const key_len: usize = @intCast(mlx.getShape(emb)[1]);
        const full_mask = try self.generationAttentionMask(&sc, mask, key_len, key_len);

        var x = try self.forwardBlocks(&sc, emb, full_mask, kv, true);
        x = try self.headLastRow(&sc, x);
        try self.readLogits(&sc, x);
        self.ar_base = key_len;
        kv.len = key_len;
        return self.logits_buf;
    }

    /// One AR step. mel_embedding(tok) plus the fixed-position embedding at `kv.len` runs the blocks, ln_f and
    /// mel_head. The step appends to `kv` and returns host f32 logits [cfg.mel_codes]. `error.Cancelled` never
    /// originates here. The engine polls its boundary around the step.
    pub fn step(self: *Gpt, tok: u32, kv: *KvCache, s: S) ![]f32 {
        if (tok >= self.cfg.mel_codes) return error.TokenIdOutOfRange;
        const mel_rows: usize = @intCast(mlx.getShape(self.mel_pos)[0]);
        const row = fixedRow(kv.len, self.ar_base);
        if (row == 0 or row >= mel_rows) return error.MelPositionOutOfRange;

        var sc = Scope.init(self.alloc, s);
        defer sc.deinit();

        const tok_i32: i32 = @intCast(tok);
        const row_i32: i32 = @intCast(row);
        const tok_ids = try sc.keep(mlx.mlx_array_new_data(@ptrCast(&tok_i32), &.{ 1, 1 }, 2, .int32));
        const emb0 = try sc.take(self.mel_emb, tok_ids);
        const row_ids = try sc.keep(mlx.mlx_array_new_data(@ptrCast(&row_i32), &.{1}, 1, .int32));
        const pos = try sc.reshape(try sc.take(self.mel_pos, row_ids), &.{ 1, 1, @intCast(self.cfg.dim) });
        const x0 = try sc.add(emb0, pos);

        // The causal term is all-zero here, because every cached key predates the query. So only the padding term
        // is added, as in `generation_attention_mask` in `gpt_v25.py` with q=1.
        const key_len = kv.len + 1;
        const kl: c_int = @intCast(key_len);
        const pad_i32: i32 = @intCast(self.pad_count);
        const pos_axis = try sc.reshape(try sc.arange(0, kl, 1), &.{ 1, 1, 1, kl });
        const pad_v = try sc.keep(mlx.mlx_array_new_data(@ptrCast(&pad_i32), &.{1}, 1, .int32));
        const is_pad = try sc.less(pos_axis, pad_v);
        const neg = try scFull(&sc, &.{ 1, 1, 1, kl }, try sc.scalar(-1e9), .float32);
        const zero = try scFull(&sc, &.{ 1, 1, 1, kl }, try sc.scalar(0), .float32);
        const pad_mask = try common.where(&sc, is_pad, neg, zero);

        var x = try self.forwardBlocks(&sc, x0, pad_mask, kv, false);
        x = try self.headLastRow(&sc, x);
        try self.readLogits(&sc, x);
        kv.len = key_len;
        return self.logits_buf;
    }

    fn resetKv(self: *Gpt, kv: *KvCache) !void {
        for (kv.k) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        }
        for (kv.v) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        }
        kv.k = try kv.alloc.realloc(kv.k, self.cfg.layers);
        kv.v = try kv.alloc.realloc(kv.v, self.cfg.layers);
        for (kv.k) |*a| a.* = .{};
        for (kv.v) |*a| a.* = .{};
        kv.len = 0;
    }

    /// Runs the pre-LN blocks over `x`, 24 in the published pack, and appends K/V per layer. `mask` is additive
    /// f32, the reference's causal+padding sum, broadcastable against [1,H,q,k]. Each block gets its own scope.
    /// `per_layer` evaluates each block before the next is built. The prefill sets it because its prompt is the
    /// whole segment, and all 24 blocks at once held 10 MiB per text token.
    fn forwardBlocks(self: *Gpt, sc: *Scope, x0: Array, mask: Array, kv: *KvCache, per_layer: bool) !Array {
        var x = x0;
        for (self.blocks, 0..) |*b, li| {
            const xn = blk: {
                var ls = Scope.init(sc.a, sc.s);
                defer ls.deinit();
                break :blk ls.out(try self.block(&ls, x, mask, kv, b, li));
            };
            x = try sc.keep(xn);
            if (per_layer) try mlx.check(mlx.mlx_array_eval(xn));
        }
        return x;
    }

    fn block(self: *Gpt, sc: *Scope, x0: Array, mask: Array, kv: *KvCache, b: *const Block, li: usize) !Array {
        const dim: c_int = @intCast(self.cfg.dim);
        const heads: c_int = @intCast(self.cfg.heads);
        const hd: c_int = @divTrunc(dim, heads);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

        var x = x0;
        const resid = x;
        const h = try sc.layerNorm(x, b.ln1_w, b.ln1_b, LN_EPS);
        const qkv = try qmmLin(sc, h, &b.attn_in);
        const q = try sc.slice(qkv, 2, 0, dim);
        const k = try sc.slice(qkv, 2, dim, 2 * dim);
        const v = try sc.slice(qkv, 2, 2 * dim, 3 * dim);

        const k_full = try self.cacheAppend(sc, kv, li, k, true);
        const v_full = try self.cacheAppend(sc, kv, li, v, false);

        const q_h = try sc.heads(q, heads, hd);
        const k_h = try sc.heads(k_full, heads, hd);
        const v_h = try sc.heads(v_full, heads, hd);
        // The fused attention kernel runs in f32, so q, k and v are cast to float32 first. In the reference,
        // `mx.matmul` promotes float16 inputs to a float32 result because one operand is float32. The scores reach
        // about 3.6e5 here. A float16 matmul result overflows to inf, and a softmax over inf gives NaN. libmlx
        // does not promote for a C caller that passes two float16 arrays.
        const q32 = try sc.astype(q_h, .float32);
        const k32 = try sc.astype(k_h, .float32);
        const v32 = try sc.astype(v_h, .float32);
        const attn_o = try sc.sdpaMasked(q32, k32, v32, scale, mask);
        const out = try sc.merge(attn_o);
        const attn_out = try qmmLin(sc, out, &b.attn_out);
        x = try sc.add(resid, attn_out);
        const resid2 = x;
        const h2 = try sc.layerNorm(x, b.ln2_w, b.ln2_b, LN_EPS);
        const f1 = try qmmLin(sc, h2, &b.fc);
        const g = try geluApprox(sc, f1);
        const f2 = try qmmLin(sc, g, &b.proj);
        x = try sc.add(resid2, f2);
        return x;
    }

    /// Grows layer `li`'s cache by `piece` on axis 1. The old handle is freed and the new one is retained for
    /// the cache, while the scope holds its own reference to `full`.
    fn cacheAppend(self: *Gpt, sc: *Scope, kv: *KvCache, li: usize, piece: Array, is_k: bool) !Array {
        _ = self;
        const slot = if (is_k) &kv.k[li] else &kv.v[li];
        var full: Array = undefined;
        if (slot.ctx != null) {
            full = try sc.concat(&.{ slot.*, piece }, 1);
            _ = mlx.mlx_array_free(slot.*);
        } else {
            full = piece;
        }
        slot.* = sc.out(full);
        return full;
    }

    /// The tail of `generate_step` in `gpt_v25.py`, on the last row only: ln_f, then final_norm. Both are per-row
    /// ops, so slicing before the norms is bit-identical to the reference's full-sequence ln_f.
    fn headLastRow(self: *Gpt, sc: *Scope, x: Array) !Array {
        const l: c_int = @intCast(mlx.getShape(x)[1]);
        const last = try sc.slice(x, 1, l - 1, l);
        var h = try sc.layerNorm(last, self.ln_f_w, self.ln_f_b, LN_EPS);
        h = try sc.layerNorm(h, self.final_norm_w, self.final_norm_b, LN_EPS);
        return h;
    }

    fn readLogits(self: *Gpt, sc: *Scope, h: Array) !void {
        var logits = try sc.matmul(h, try sc.transpose(self.head_w, &.{ 1, 0 }));
        logits = try sc.add(logits, self.head_b);
        const f32logits = try sc.astype(logits, .float32);
        try mlx.check(mlx.mlx_array_eval(f32logits));
        const ptr = mlx.mlx_array_data_float32(f32logits) orelse return error.MlxFailure;
        @memcpy(self.logits_buf, ptr[0..self.cfg.mel_codes]);
    }

    /// Transcribes `generation_attention_mask` in `gpt_v25.py` op for op. The causal term is triu(ones(q,k), k=1)
    /// with −1e9 where the triangle is set. The padding term is `padding = mask>0 ? 0 : −1e9`. The result is
    /// causal + padding.
    fn generationAttentionMask(self: *Gpt, sc: *Scope, padding_mask: Array, query_len: usize, key_len: usize) !Array {
        _ = self;
        const q: c_int = @intCast(query_len);
        const k: c_int = @intCast(key_len);
        const ones = try common.ones(sc, &.{ q, k }, .float32);
        const tri = try scTriu(sc, ones, 1);
        const zero = try sc.scalar(0);
        const masked_val = try sc.scalar(-1e9);
        const bool_cond = try scGreater(sc, tri, zero);
        const causal = try sc.reshape(try common.where(sc, bool_cond, masked_val, zero), &.{ 1, 1, q, k });

        const pad_zero = try scFull(sc, &.{ 1, 1, 1, k }, zero, .float32);
        const pad_neg = try scFull(sc, &.{ 1, 1, 1, k }, masked_val, .float32);
        const int_zero = try sc.keep(mlx.mlx_array_new_data(@ptrCast(&i32_zero), &.{1}, 1, .int32));
        const is_pad = try scGreater(sc, padding_mask, int_zero);
        const padding = try common.where(sc, is_pad, pad_zero, pad_neg);
        return sc.add(causal, padding);
    }
};

const i32_zero: i32 = 0;

/// nn.gelu_approx: 0.5·x·(1 + tanh(√(2/π)·(x + 0.044715x³))), per-op like eager MLX.
fn geluApprox(sc: *Scope, x: Array) !Array {
    const x2 = try sc.mul(x, x);
    const x3 = try sc.mul(x2, x);
    const inner = try sc.add(x, try sc.mulS(x3, 0.044715));
    const t = try sc.tanh(try sc.mulS(inner, SCALE_2_OVER_SQRT_PI));
    return sc.mulS(try sc.mul(x, try sc.addS(t, 1.0)), 0.5);
}

/// Returns x @ w^T (+ b) through `ops.qmm`. x is cast to the scales' dtype first, which is what
/// mlx.nn.QuantizedLinear.forward does when the activations are in another dtype.
fn qmmLin(sc: *Scope, x: Array, q: *const QLinear) !Array {
    var xc = x;
    if (mlx.mlx_array_dtype(x) != mlx.mlx_array_dtype(q.scales)) {
        xc = try sc.astype(x, mlx.mlx_array_dtype(q.scales));
    }
    const y = try sc.qmm(xc, q.w, q.scales, q.biases, q.group_size, q.bits);
    return sc.add(y, q.bias);
}

/// Samples on the host from f32 logits, in numpy order like breeze's `sampleToken`. `repetition_penalty` applies
/// over the `generated` ids before the temperature cut, then come top-k and top-p. `scratch` holds at least
/// logits.len f32, `order` at least logits.len entries and `top` at least min(top_k, logits.len) f32, and all three
/// are scratch the engine reuses. Returns the sampled id. The engine compares it to `cfg.stop_mel`, and the
/// sampler never stops by itself.
///
/// Transcribed from gpt_v2._apply_repetition_penalty + _sample. The repetition penalty applies once per unique
/// generated id and follows the sign rule, positive ÷ penalty and negative × penalty. temperature==0 returns the
/// argmax. top-k keeps every value equal to the k-th largest. top-p removes rank r when the cumulative
/// probability before it exceeds top_p. The draw is categorical over softmax, with the 1e-10 log floor the
/// reference adds.
pub fn sampleToken(
    rng: *Rng,
    logits: []const f32,
    generated: []const u32,
    opts: SampleOpts,
    scratch: []f32,
    order: []usize,
    top: []f32,
) !usize {
    const n = logits.len;
    if (scratch.len < n or order.len < n or generated.len > order.len) return error.SamplerScratchTooSmall;
    @memcpy(scratch[0..n], logits);

    if (opts.repetition_penalty != 1.0 and generated.len > 0) {
        for (generated, 0..) |t, i| order[i] = t;
        std.mem.sort(usize, order[0..generated.len], {}, std.sort.asc(usize));
        var prev: ?usize = null;
        for (order[0..generated.len]) |t| {
            if (prev != null and prev.? == t) continue;
            prev = t;
            if (t >= n) continue;
            scratch[t] = if (scratch[t] > 0) scratch[t] / opts.repetition_penalty else scratch[t] * opts.repetition_penalty;
        }
    }

    if (opts.temperature == 0) {
        var best: usize = 0;
        var bv: f32 = -std.math.inf(f32);
        for (scratch[0..n], 0..) |v, i| {
            if (v > bv) {
                bv = v;
                best = i;
            }
        }
        return best;
    }
    for (scratch[0..n]) |*v| v.* /= opts.temperature;

    // Top-k takes the k-th largest value as its threshold and removes only the entries that are strictly smaller,
    // so ties beyond k survive as they do under mx.topk's threshold. top[0..k] holds the k largest values so far,
    // in ascending order.
    var floor = -std.math.inf(f32);
    var keep_all = true;
    if (opts.top_k > 0 and opts.top_k < n) {
        const k: usize = @intCast(opts.top_k);
        if (top.len < k) return error.SamplerScratchTooSmall;
        var m: usize = 0;
        for (scratch[0..n]) |v| {
            if (m < k) {
                var j = m;
                while (j > 0 and top[j - 1] > v) : (j -= 1) top[j] = top[j - 1];
                top[j] = v;
                m += 1;
            } else if (v > top[0]) {
                var j: usize = 1;
                while (j < k and top[j] < v) : (j += 1) top[j - 1] = top[j];
                top[j - 1] = v;
            }
        }
        floor = top[0];
        keep_all = false;
    }

    // Softmax for the top-p cut and the draw, accumulated in f64, and −inf becomes 0. Entries below the floor are
    // the removed ones. The survivors' indices collect in order[0..ns].
    var maxv: f32 = -std.math.inf(f32);
    for (scratch[0..n]) |v| {
        if (v >= floor and v > maxv) maxv = v;
    }
    var sum: f64 = 0;
    var ns: usize = 0;
    for (scratch[0..n], 0..) |*v, i| {
        if (v.* < floor or (std.math.isInf(v.*) and v.* < 0)) {
            v.* = 0;
            continue;
        }
        order[ns] = i;
        ns += 1;
        const e: f64 = @exp(@as(f64, @floatCast(v.*)) - @as(f64, @floatCast(maxv)));
        v.* = @floatCast(e);
        sum += e;
    }
    if (sum <= 0) return 0;

    if (opts.top_p < 1.0) {
        if (keep_all) {
            for (order[0..n], 0..) |*o, i| o.* = i;
            ns = n;
        }
        std.mem.sort(usize, order[0..ns], scratch, descByValue);
        var acc: f64 = 0;
        for (order[0..ns]) |idx| {
            // Remove rank r if and only if the cumulative probability before r exceeds top_p. This is the
            // reference's shifted `cumulative_probs > top_p`, and rank 0 is never removed.
            if (acc > opts.top_p) scratch[idx] = 0;
            acc += @as(f64, @floatCast(scratch[idx])) / sum;
        }
    }

    // mx.random.categorical(log(probs + 1e-10)): weights are probs + the 1e-10 floor.
    var acc: f64 = 0;
    for (scratch[0..n]) |*v| {
        v.* = @floatCast(@as(f64, @floatCast(v.*)) / sum + 1e-10);
        acc += @floatCast(v.*);
    }
    const r = rng.random().float(f64) * acc;
    var run: f64 = 0;
    for (scratch[0..n], 0..) |v, i| {
        run += @floatCast(v);
        if (r < run) return i;
    }
    return n - 1;
}

fn descByValue(sc: []const f32, a: usize, b: usize) bool {
    if (sc[a] == sc[b]) return a < b;
    return sc[a] > sc[b];
}

/// Post-run silence compression over the generated codes, transcribed from `compress_silence` in `generate.py`.
/// The whole sequence must hold more than `keep_from` silent codes before any shrinking happens. Then every run
/// of `silence_token` shrinks to at most `keep_to`, so the CFM stage does not waste frames on held silence. The
/// reference's values are token 52, 30 down to 10.
pub fn compressSilence(alloc: std.mem.Allocator, codes: []const u32, silence_token: u32, keep_from: u32, keep_to: u32) ![]u32 {
    var count: usize = 0;
    for (codes) |c| {
        if (c == silence_token) count += 1;
    }
    if (count <= keep_from) return alloc.dupe(u32, codes);

    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(alloc);
    var consecutive: u32 = 0;
    for (codes) |code| {
        if (code != silence_token) {
            consecutive = 0;
        } else if (consecutive < keep_to) {
            consecutive += 1;
        } else {
            continue;
        }
        try out.append(alloc, code);
    }
    return out.toOwnedSlice(alloc);
}

const testing = std.testing;

test "prepGeometry: frontend ids (stop appended) pad exactly one row" {
    // [5,6,7, stop] becomes the canonical [start,5,6,7,stop]. The window C+5+2 carries pad 1.
    var buf: [6]u32 = undefined;
    const g = try prepGeometry(&buf, &.{ 5, 6, 7, 1 }, 0, 1);
    try testing.expectEqual(@as(usize, 5), g.canonical_len);
    try testing.expectEqual(@as(usize, 1), g.pad);
    try testing.expectEqualSlices(u32, &.{ 0, 5, 6, 7, 1 }, buf[0..5]);
}

test "prepGeometry: stray start/stop ids are stripped, not re-padded" {
    // The reference drops every start/stop id before it adds the canonical pair, but the window budget counts the
    // original row length, as `prepare_inputs` in `gpt_v25.py` does. Here that is 5 ids + 2 − 4.
    var buf: [8]u32 = undefined;
    const g = try prepGeometry(&buf, &.{ 5, 0, 6, 1, 1 }, 0, 1);
    try testing.expectEqual(@as(usize, 4), g.canonical_len);
    try testing.expectEqual(@as(usize, 3), g.pad);
    try testing.expectEqualSlices(u32, &.{ 0, 5, 6, 1 }, buf[0..4]);
}

test "prepGeometry: bare ids keep pad 0" {
    var buf: [4]u32 = undefined;
    const g = try prepGeometry(&buf, &.{ 9, 9 }, 0, 1);
    try testing.expectEqual(@as(usize, 4), g.canonical_len);
    try testing.expectEqual(@as(usize, 0), g.pad);
}

test "fixedRow: the mel position counter starts at 1 after prefill" {
    // The prefill consumed 9 rows, pad1 + cond3 + text4 + mel1. The first stepped code reads
    // get_fixed_embedding(1) and the next reads 2, which is len(generated) exactly.
    try testing.expectEqual(@as(usize, 1), fixedRow(9, 9));
    try testing.expectEqual(@as(usize, 2), fixedRow(10, 9));
    try testing.expectEqual(@as(usize, 7), fixedRow(15, 9));
}

test "compressSilence: runs of 30 stay untouched when the total does not exceed 30" {
    const a = testing.allocator;
    const thirty = try a.alloc(u32, 31);
    defer a.free(thirty);
    @memset(thirty, 52);
    thirty[0] = 7;
    const kept = try compressSilence(a, thirty, 52, 30, 10);
    defer a.free(kept);
    try testing.expectEqual(@as(usize, 31), kept.len);
    try testing.expectEqual(@as(u32, 7), kept[0]);
    try testing.expectEqual(@as(u32, 52), kept[1]);
}

test "compressSilence: 31 in a row shrink to keep" {
    const a = testing.allocator;
    const codes = try a.alloc(u32, 31);
    defer a.free(codes);
    @memset(codes, 52);
    const shrunk = try compressSilence(a, codes, 52, 30, 10);
    defer a.free(shrunk);
    try testing.expectEqual(@as(usize, 10), shrunk.len);
}

test "compressSilence: scattered silence under the threshold is kept" {
    const a = testing.allocator;
    const codes = [_]u32{ 52, 5, 52, 52, 6, 52 };
    const out = try compressSilence(a, &codes, 52, 30, 10);
    defer a.free(out);
    try testing.expectEqualSlices(u32, &codes, out);
}

/// Test-only sampler that sorts all n entries twice in full. It is the oracle the test below draws against, and it
/// shares `descByValue`.
fn sortedSampleToken(rng: *Rng, logits: []const f32, generated: []const u32, opts: SampleOpts, scratch: []f32, order: []usize) !usize {
    const n = logits.len;
    if (scratch.len < n or order.len < n or generated.len > order.len) return error.SamplerScratchTooSmall;
    @memcpy(scratch[0..n], logits);
    if (opts.repetition_penalty != 1.0 and generated.len > 0) {
        for (generated, 0..) |t, i| order[i] = t;
        std.mem.sort(usize, order[0..generated.len], {}, std.sort.asc(usize));
        var prev: ?usize = null;
        for (order[0..generated.len]) |t| {
            if (prev != null and prev.? == t) continue;
            prev = t;
            if (t >= n) continue;
            scratch[t] = if (scratch[t] > 0) scratch[t] / opts.repetition_penalty else scratch[t] * opts.repetition_penalty;
        }
    }
    if (opts.temperature == 0) {
        var best: usize = 0;
        var bv: f32 = -std.math.inf(f32);
        for (scratch[0..n], 0..) |v, i| {
            if (v > bv) {
                bv = v;
                best = i;
            }
        }
        return best;
    }
    for (scratch[0..n]) |*v| v.* /= opts.temperature;
    if (opts.top_k > 0 and opts.top_k < n) {
        const k: usize = @min(@as(usize, opts.top_k), n);
        for (order[0..n], 0..) |*o, i| o.* = i;
        std.mem.sort(usize, order[0..n], scratch, descByValue);
        const thr = scratch[order[k - 1]];
        var i = k;
        while (i < n) : (i += 1) {
            if (scratch[order[i]] < thr) scratch[order[i]] = -std.math.inf(f32);
        }
    }
    var maxv: f32 = -std.math.inf(f32);
    for (scratch[0..n]) |v| maxv = @max(maxv, v);
    var sum: f64 = 0;
    for (scratch[0..n]) |*v| {
        if (std.math.isInf(v.*) and v.* < 0) {
            v.* = 0;
            continue;
        }
        const e: f64 = @exp(@as(f64, @floatCast(v.*)) - @as(f64, @floatCast(maxv)));
        v.* = @floatCast(e);
        sum += e;
    }
    if (sum <= 0) return 0;
    if (opts.top_p < 1.0) {
        for (order[0..n], 0..) |*o, i| o.* = i;
        std.mem.sort(usize, order[0..n], scratch, descByValue);
        var acc: f64 = 0;
        for (order[0..n]) |idx| {
            if (acc > opts.top_p) scratch[idx] = 0;
            acc += @as(f64, @floatCast(scratch[idx])) / sum;
        }
    }
    var acc: f64 = 0;
    for (scratch[0..n]) |*v| {
        v.* = @floatCast(@as(f64, @floatCast(v.*)) / sum + 1e-10);
        acc += @floatCast(v.*);
    }
    const r = rng.random().float(f64) * acc;
    var run: f64 = 0;
    for (scratch[0..n], 0..) |v, i| {
        run += @floatCast(v);
        if (r < run) return i;
    }
    return n - 1;
}

test "sampleToken: the selection cut draws what two full sorts do" {
    // Random shapes exercise every branch where the two implementations could differ: ties on a coarse grid,
    // −inf entries, top_k at 0, 1, n−1, n and past n, top_p under 1, and seen ids past the vocabulary.
    var prng = std.Random.DefaultPrng.init(20261207);
    const rand = prng.random();
    var logits: [200]f32 = undefined;
    var generated: [64]u32 = undefined;
    var scratch: [200]f32 = undefined;
    var scratch2: [200]f32 = undefined;
    var order: [200]usize = undefined;
    var order2: [200]usize = undefined;
    var top: [200]f32 = undefined;
    var draws: usize = 0;
    for (0..4000) |_| {
        const n = 1 + rand.uintLessThan(usize, logits.len);
        for (logits[0..n]) |*v| {
            v.* = if (rand.boolean()) @round(rand.floatNorm(f32) * 2) / 2 else rand.floatNorm(f32) * 30;
            if (rand.uintLessThan(u8, 20) == 0) v.* = -std.math.inf(f32);
        }
        const g = rand.uintLessThan(usize, generated.len + 1);
        for (generated[0..g]) |*t| t.* = @intCast(rand.uintLessThan(usize, n + 4));
        const opts = SampleOpts{
            .temperature = switch (rand.uintLessThan(u8, 8)) {
                0 => 0,
                1 => 0.1,
                2 => 2.5,
                else => rand.float(f32) * 1.5 + 0.05,
            },
            .top_k = switch (rand.uintLessThan(u8, 8)) {
                0 => 0,
                1 => 1,
                2 => @intCast(n - 1),
                3 => @intCast(n),
                4 => @intCast(n + 7),
                else => @intCast(1 + rand.uintLessThan(usize, n)),
            },
            .top_p = if (rand.uintLessThan(u8, 3) == 0) 1.0 else rand.float(f32),
            .repetition_penalty = if (rand.uintLessThan(u8, 3) == 0) 1.0 else rand.float(f32) * 9 + 1.01,
        };
        const seed = rand.int(u64);
        var r1 = Rng.init(seed);
        var r2 = Rng.init(seed);
        const got = try sampleToken(&r1, logits[0..n], generated[0..g], opts, &scratch, &order, &top);
        const want = try sortedSampleToken(&r2, logits[0..n], generated[0..g], opts, &scratch2, &order2);
        draws += @intFromBool(opts.temperature != 0);
        try testing.expectEqual(want, got);
    }
    // More than 3000 draws had a nonzero temperature and reached the top-k and top-p cuts.
    try testing.expect(draws > 3000);
}

test "sampleToken: temperature 0 is argmax, first max wins" {
    var r = Rng.init(1);
    var scratch: [8]f32 = undefined;
    var order: [8]usize = undefined;
    var top: [8]f32 = undefined;
    const logits = [_]f32{ 0, 3, 3, 1, 0, 0, 0, 0 };
    const pick = try sampleToken(&r, &logits, &.{}, .{ .temperature = 0, .top_k = 0, .top_p = 1.0, .repetition_penalty = 1.0 }, &scratch, &order, &top);
    try testing.expectEqual(@as(usize, 1), pick);
}

test "sampleToken: repetition penalty divides positives, multiplies negatives, once per id" {
    var scratch: [8]f32 = undefined;
    var order: [8]usize = undefined;
    var top: [8]f32 = undefined;
    var r = Rng.init(2);
    // Ids 2 and 4 were seen, id 2 twice. It must be penalized once.
    const logits = [_]f32{ 0, 0, 4.0, 0, -2.0, 0, 0, 0 };
    const pick = try sampleToken(&r, &logits, &.{ 2, 4, 2 }, .{ .temperature = 0, .top_k = 0, .top_p = 1.0, .repetition_penalty = 2.0 }, &scratch, &order, &top);
    // 4.0/2 = 2.0 is above −2×2 = −4, so the argmax is id 2.
    try testing.expectEqual(@as(usize, 2), pick);
    try testing.expectEqual(@as(f32, 2.0), scratch[2]);
    try testing.expectEqual(@as(f32, -4.0), scratch[4]);
}

test "sampleToken: top-k threshold keeps ties beyond k" {
    var r = Rng.init(3);
    var scratch: [6]f32 = undefined;
    var order: [6]usize = undefined;
    var top: [6]f32 = undefined;
    // k=2 over the values [5,5,5,0,0,0] gives the threshold 5, so all three 5s survive because only entries below
    // the threshold are removed. The draw never returns ids 3..5, which keep only the 1e-10 floor.
    const logits = [_]f32{ 5, 5, 5, 0, 0, 0 };
    const opts = SampleOpts{ .temperature = 1.0, .top_k = 2, .top_p = 1.0, .repetition_penalty = 1.0 };
    for (0..64) |_| {
        const pick = try sampleToken(&r, &logits, &.{}, opts, &scratch, &order, &top);
        try testing.expect(pick < 3);
    }
}

test "sampleToken: top-p never removes the top ranks and cuts the tail" {
    var r = Rng.init(4);
    var scratch: [4]f32 = undefined;
    var order: [4]usize = undefined;
    var top: [4]f32 = undefined;
    // The softmax is about [0.83, 0.11, 0.04, 0.02]. top_p 0.9 keeps ranks 0 and 1 because the cumulative
    // probability before rank 1 is 0.83, which is at most 0.9. It removes rank 2 because the probability before
    // rank 2 is 0.94, above 0.9, and removes rank 3. The returned scratch holds the final draw weights. The kept
    // ranks keep their real mass, and the removed ranks hold only the 1e-10 floor.
    const logits = [_]f32{ 5.0, 3.0, 2.0, 1.0 };
    _ = try sampleToken(&r, &logits, &.{}, .{ .temperature = 1.0, .top_k = 0, .top_p = 0.9, .repetition_penalty = 1.0 }, &scratch, &order, &top);
    try testing.expect(scratch[0] > 0.01 and scratch[1] > 0.01);
    try testing.expect(scratch[2] < 1e-6 and scratch[3] < 1e-6);
    try testing.expect(scratch[0] > scratch[1]);
}

test "sampleToken: same seed, same draw; published knobs stay in range" {
    var scratch: [8194]f32 = undefined;
    var order: [8194]usize = undefined;
    var top: [8194]f32 = undefined;
    var s2: [8194]f32 = undefined;
    var o2: [8194]usize = undefined;
    var rng_a = Rng.init(7);
    var rng_b = Rng.init(7);
    var rng_c = Rng.init(9);
    var prng = std.Random.DefaultPrng.init(1234);
    const logits: [8194]f32 = blk: {
        var l: [8194]f32 = undefined;
        for (&l) |*v| v.* = prng.random().floatNorm(f32);
        break :blk l;
    };
    const opts = SampleOpts{ .temperature = 0.8, .top_k = 30, .top_p = 0.8, .repetition_penalty = 10.0 };
    const a = try sampleToken(&rng_a, &logits, &.{}, opts, &scratch, &order, &top);
    const b = try sampleToken(&rng_b, &logits, &.{}, opts, &s2, &o2, &top);
    const c = try sampleToken(&rng_c, &logits, &.{}, opts, &s2, &o2, &top);
    try testing.expectEqual(a, b);
    try testing.expect(a < 8194 and c < 8194);
}

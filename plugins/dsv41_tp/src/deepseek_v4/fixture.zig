//! The DeepSeek plugins' tiny random packs, MLX-free: safetensors bytes in the pack's own dtypes (bf16 norms, f32
//! hyper-connections, affine-packed linears and expert banks, an int64 hash-routing table) and their config.json.
//! copied_from: mlx-serve src/plugins/deepseek_v4/fixture.zig at 60ae12c3 (trimmed).

const std = @import("std");
const sdk = @import("mlx_serve").sdk;

const File = sdk.fixture.File;

/// Tensors being written: names, dtypes and bytes in an arena; seeded values.
pub const Pack = struct {
    a: std.mem.Allocator,
    rnd: std.Random.DefaultPrng,
    list: std.ArrayList(Tensor) = .empty,

    const Tensor = struct { name: []const u8, dtype: []const u8, shape: []const u64, bytes: []const u8 };

    pub fn init(a: std.mem.Allocator, seed: u64) Pack {
        return .{ .a = a, .rnd = .init(seed) };
    }

    pub fn put(p: *Pack, name: []const u8, dtype: []const u8, shape: []const u64, data: []const u8) !void {
        try p.list.append(p.a, .{ .name = try p.a.dupe(u8, name), .dtype = dtype, .shape = try p.a.dupe(u64, shape), .bytes = data });
    }

    fn count(shape: []const u64) usize {
        var n: usize = 1;
        for (shape) |d| n *= @intCast(d);
        return n;
    }

    fn uniform(p: *Pack, lo: f32, hi: f32) f32 {
        return lo + (hi - lo) * p.rnd.random().float(f32);
    }

    fn bf16Bits(v: f32) u16 {
        const b: u32 = @bitCast(v);
        return @intCast((b + 0x7fff + ((b >> 16) & 1)) >> 16);
    }

    /// Uniform values in `offset ± scale`, as f32 or bf16.
    pub fn dense(p: *Pack, name: []const u8, shape: []const u64, scale: f32, offset: f32, bf16: bool) !void {
        const n = count(shape);
        if (bf16) {
            const v = try p.a.alloc(u16, n);
            for (v) |*x| x.* = bf16Bits(offset + p.uniform(-scale, scale));
            return p.put(name, "BF16", shape, std.mem.sliceAsBytes(v));
        }
        const v = try p.a.alloc(f32, n);
        for (v) |*x| x.* = offset + p.uniform(-scale, scale);
        try p.put(name, "F32", shape, std.mem.sliceAsBytes(v));
    }

    /// A norm weight near one, bf16.
    pub fn norm(p: *Pack, name: []const u8, n: u64) !void {
        try p.dense(name, &.{n}, 0.1, 1.0, true);
    }

    /// `<base>.weight` `[lead..., in]`, affine `bits`-packed in groups of `gs`, with bf16 scales and biases: random
    /// codes over `±sqrt(3 / in)`.
    pub fn affine(p: *Pack, base: []const u8, lead: []const u64, in: u64, bits: u32, gs: u64) !void {
        var buf: [160]u8 = undefined;
        const rows = count(lead);
        var shape: [4]u64 = undefined;
        @memcpy(shape[0..lead.len], lead);
        const words = try p.a.alloc(u32, rows * in * bits / 32);
        for (words) |*w| w.* = p.rnd.random().int(u32);
        shape[lead.len] = in * bits / 32;
        try p.put(try std.fmt.bufPrint(&buf, "{s}.weight", .{base}), "U32", shape[0 .. lead.len + 1], std.mem.sliceAsBytes(words));
        const amp: f32 = @sqrt(3.0 / @as(f32, @floatFromInt(in)));
        const levels: f32 = @floatFromInt((@as(u32, 1) << @intCast(bits)) - 1);
        const groups = rows * in / gs;
        const sc = try p.a.alloc(u16, groups);
        const bi = try p.a.alloc(u16, groups);
        for (sc, bi) |*s, *b| {
            s.* = bf16Bits(2 * amp / levels * p.uniform(0.6, 1.4));
            b.* = bf16Bits(-amp * p.uniform(0.6, 1.4));
        }
        shape[lead.len] = in / gs;
        try p.put(try std.fmt.bufPrint(&buf, "{s}.scales", .{base}), "BF16", shape[0 .. lead.len + 1], std.mem.sliceAsBytes(sc));
        try p.put(try std.fmt.bufPrint(&buf, "{s}.biases", .{base}), "BF16", shape[0 .. lead.len + 1], std.mem.sliceAsBytes(bi));
    }

    /// `affine` whose rows all dequantize to zero but `up`'s (every element `bias`) and `down`'s (`-bias`): logits 0
    /// except those two, one of which leads whatever the hidden (a model whose drafts can agree with its trunk).
    pub fn peaked(p: *Pack, base: []const u8, rows: u64, in: u64, bits: u32, gs: u64, up: u64, down: u64, bias: f32) !void {
        var buf: [160]u8 = undefined;
        const words = try p.a.alloc(u32, rows * in * bits / 32);
        @memset(words, 0);
        try p.put(try std.fmt.bufPrint(&buf, "{s}.weight", .{base}), "U32", &.{ rows, in * bits / 32 }, std.mem.sliceAsBytes(words));
        const per = in / gs;
        const sc = try p.a.alloc(u16, rows * per);
        const bi = try p.a.alloc(u16, rows * per);
        @memset(sc, 0);
        @memset(bi, 0);
        @memset(bi[up * per ..][0..per], bf16Bits(bias));
        @memset(bi[down * per ..][0..per], bf16Bits(-bias));
        try p.put(try std.fmt.bufPrint(&buf, "{s}.scales", .{base}), "BF16", &.{ rows, per }, std.mem.sliceAsBytes(sc));
        try p.put(try std.fmt.bufPrint(&buf, "{s}.biases", .{base}), "BF16", &.{ rows, per }, std.mem.sliceAsBytes(bi));
    }

    /// `peaked` as BF16 numbers.
    fn peakedWhole(p: *Pack, name: []const u8, rows: u64, in: u64, up: u64, down: u64, bias: f32) !void {
        const v = try p.a.alloc(u16, rows * in);
        @memset(v, 0);
        @memset(v[up * in ..][0..in], bf16Bits(bias));
        @memset(v[down * in ..][0..in], bf16Bits(-bias));
        try p.put(name, "BF16", &.{ rows, in }, std.mem.sliceAsBytes(v));
    }

    /// `<base>.weight` `[lead..., in]` as MXFP8: e4m3 codes four to a u32 word (exponents in a narrow band, never NaN)
    /// with one e8m0 scale per 32 inputs (`<base>.scales`, U8), values about `±sqrt(3 / in)`.
    pub fn mxfp8(p: *Pack, base: []const u8, lead: []const u64, in: u64) !void {
        var buf: [160]u8 = undefined;
        const rows = count(lead);
        var shape: [4]u64 = undefined;
        @memcpy(shape[0..lead.len], lead);
        const codes = try p.a.alloc(u8, rows * in);
        for (codes) |*c| c.* = (@as(u8, p.rnd.random().int(u1)) << 7) | (@as(u8, p.rnd.random().intRangeAtMost(u8, 6, 8)) << 3) | p.rnd.random().int(u3);
        shape[lead.len] = in / 4;
        try p.put(try std.fmt.bufPrint(&buf, "{s}.weight", .{base}), "U32", shape[0 .. lead.len + 1], codes);
        const amp: f32 = @sqrt(3.0 / @as(f32, @floatFromInt(in)));
        const sc = try p.a.alloc(u8, rows * in / 32);
        for (sc) |*e| e.* = @intCast(127 + @as(i32, @intFromFloat(@round(@log2(amp)))) + p.rnd.random().intRangeAtMost(i32, -1, 0));
        shape[lead.len] = in / 32;
        try p.put(try std.fmt.bufPrint(&buf, "{s}.scales", .{base}), "U8", shape[0 .. lead.len + 1], sc);
    }

    /// `<base>.weight` `[lead..., in]` as MXFP4: random e2m1 codes eight to a u32 word with one e8m0 scale per 32 inputs
    /// (`<base>.scales`, U8), values about `±sqrt(3 / in)`.
    pub fn mxfp4(p: *Pack, base: []const u8, lead: []const u64, in: u64) !void {
        var buf: [160]u8 = undefined;
        const rows = count(lead);
        var shape: [4]u64 = undefined;
        @memcpy(shape[0..lead.len], lead);
        const codes = try p.a.alloc(u8, rows * in / 2);
        p.rnd.random().bytes(codes);
        shape[lead.len] = in / 8;
        try p.put(try std.fmt.bufPrint(&buf, "{s}.weight", .{base}), "U32", shape[0 .. lead.len + 1], codes);
        const sc = try p.a.alloc(u8, rows * in / 32);
        const amp: f32 = @sqrt(3.0 / @as(f32, @floatFromInt(in)));
        for (sc) |*e| e.* = @intCast(125 + @as(i32, @intFromFloat(@round(@log2(amp)))) + p.rnd.random().intRangeAtMost(i32, 0, 1));
        shape[lead.len] = in / 32;
        try p.put(try std.fmt.bufPrint(&buf, "{s}.scales", .{base}), "U8", shape[0 .. lead.len + 1], sc);
    }

    /// Integers in `[0, max)`, int64.
    pub fn ints(p: *Pack, name: []const u8, shape: []const u64, max: u64) !void {
        const v = try p.a.alloc(i64, count(shape));
        for (v) |*x| x.* = @intCast(p.rnd.random().uintLessThan(u64, max));
        try p.put(name, "I64", shape, std.mem.sliceAsBytes(v));
    }

    /// The safetensors file: 8-byte header length, JSON header, data.
    pub fn bytes(p: *const Pack) ![]u8 {
        var hdr: std.ArrayList(u8) = .empty;
        try hdr.append(p.a, '{');
        var off: u64 = 0;
        for (p.list.items, 0..) |t, i| {
            try hdr.print(p.a, "{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ if (i == 0) "" else ",", t.name, t.dtype });
            for (t.shape, 0..) |d, k| try hdr.print(p.a, "{s}{d}", .{ if (k == 0) "" else ",", d });
            try hdr.print(p.a, "],\"data_offsets\":[{d},{d}]}}", .{ off, off + t.bytes.len });
            off += t.bytes.len;
        }
        try hdr.append(p.a, '}');
        while (hdr.items.len % 8 != 0) try hdr.append(p.a, ' ');
        const out = try p.a.alloc(u8, @intCast(8 + hdr.items.len + off));
        std.mem.writeInt(u64, out[0..8], hdr.items.len, .little);
        @memcpy(out[8..][0..hdr.items.len], hdr.items);
        var at: usize = 8 + hdr.items.len;
        for (p.list.items) |t| {
            @memcpy(out[at..][0..t.bytes.len], t.bytes);
            at += t.bytes.len;
        }
        return out;
    }
};

// ── DeepSeek-V4: the oracle's miniature (tests/dsv4_mlx_ref.py); DSpark stages on request ──

const D = 64;
const H = 4;
const HD = 96;
const OL = 16;
const IH = 2;
const IHD = 32;
const E = 8;
const K = 2;
const ratios = [_]u8{ 0, 4, 16, 4 };

pub fn hc(p: *Pack, pfx: []const u8, dim: u64) !void {
    var buf: [160]u8 = undefined;
    const mix = (2 + 4) * 4;
    for ([_][]const u8{ "attn", "ffn" }) |tag| {
        try p.dense(try std.fmt.bufPrint(&buf, "{s}.hc_{s}_fn", .{ pfx, tag }), &.{ mix, 4 * dim }, 0.02, 0, false);
        try p.dense(try std.fmt.bufPrint(&buf, "{s}.hc_{s}_base", .{ pfx, tag }), &.{mix}, 0.1, 0, false);
        try p.dense(try std.fmt.bufPrint(&buf, "{s}.hc_{s}_scale", .{ pfx, tag }), &.{3}, 0.2, 0.6, false);
    }
}

fn compressor(p: *Pack, pfx: []const u8, comptime sub: []const u8, width: u64, head: u64, ratio: u64) !void {
    var buf: [160]u8 = undefined;
    try p.dense(try std.fmt.bufPrint(&buf, "{s}." ++ sub ++ ".wkv.weight", .{pfx}), &.{ width, D }, 0.05, 0, true);
    try p.dense(try std.fmt.bufPrint(&buf, "{s}." ++ sub ++ ".wgate.weight", .{pfx}), &.{ width, D }, 0.05, 0, true);
    try p.dense(try std.fmt.bufPrint(&buf, "{s}." ++ sub ++ ".ape", .{pfx}), &.{ ratio, width }, 0.1, 0, false);
    try p.norm(try std.fmt.bufPrint(&buf, "{s}." ++ sub ++ ".norm.weight", .{pfx}), head);
}

/// The DSpark release's descriptor on the miniature: two stages drafting blocks of three from the last two layers.
const ds_targets = [_]u8{ 6, 7 };
const ds_rank = 16;

// ── DeepSeek-V4.1: tests/dump_dsv41_fixtures.py's pipe layout, without Engram; DSpark stages on request ──

pub const v41_config =
    \\{"architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41", "bos_token_id": 256, "eos_token_id": 257, "pad_token_id": 263,
    \\ "quantization": {"group_size": 64, "bits": 8},
    \\ "text_config": {"model_type": "deepseek_v41_text", "vocab_size": 320, "hidden_size": 128,
    \\  "moe_intermediate_size": 128, "num_hidden_layers": 8, "num_attention_heads": 4, "num_key_value_heads": 1,
    \\  "head_dim": 64, "qk_rope_head_dim": 16, "q_lora_rank": 64, "o_lora_rank": 64, "o_groups": 2, "swiglu_limit": 1.0,
    \\  "rms_norm_eps": 1e-20, "max_position_embeddings": 4096, "rope_theta": 10000.0,
    \\  "rope_scaling": {"rope_type": "yarn", "factor": 4, "beta_fast": 32, "beta_slow": 1, "original_max_position_embeddings": 64},
    \\  "n_routed_experts": 8, "n_shared_experts": 1, "num_experts_per_tok": 3, "scoring_func": "sqrtsoftplus",
    \\  "topk_method": "noaux_tc", "norm_topk_prob": true, "routed_scaling_factor": 1.5, "sliding_window": 8,
    \\  "compress_ratios": [0, 0, 2, 2, 2, 1, 1, 1], "compress_rope_theta": 40000.0, "kv_source_layer_ids": [2, 5],
    \\  "index_source_layer_ids": [2, 5, 7], "index_n_heads": 8, "index_head_dim": 32, "index_topk": 4,
    \\  "candidate_source_layer_id": 5, "candidate_topk_blocks": 3, "candidate_block_size": 2, "hc_mult": 4,
    \\  "hc_sinkhorn_iters": 20, "hc_eps": 1e-6}}
;

pub fn v41Weights(a: std.mem.Allocator, seed: u64) ![]u8 {
    return v41WeightsWith(a, seed, 0);
}

const v41_d = 128;
const v41_vocab = 320;

/// `v41_config` of a pack with two DSpark stages.
pub const v41_dspark_config = dsparkConfig(v41_config, "0, 0, 2, 2, 2, 1, 1, 1", "6, 7", 8, 3);

/// `config` with two stages' ratios and descriptor added.
fn dsparkConfig(comptime config: []const u8, comptime compress: []const u8, comptime targets: []const u8, comptime experts: u32, comptime top_k: u32) []const u8 {
    const was = "\"compress_ratios\": [" ++ compress ++ "]";
    const i = std.mem.indexOf(u8, config, was).?;
    return config[0..i] ++ "\"compress_ratios\": [" ++ compress ++ ", 0, 0], \"num_nextn_predict_layers\": 2, \"dspark_block_size\": 3, " ++
        std.fmt.comptimePrint("\"dspark_noise_token_id\": 95, \"dspark_target_layer_ids\": [{s}], \"dspark_markov_rank\": {d}, \"dspark_n_routed_experts\": {d}, \"dspark_num_experts_per_tok\": {d}", .{ targets, ds_rank, experts, top_k }) ++
        config[i + was.len ..];
}

/// The V4.1 pipe layout with `stages` DSpark stages: stage layers and the drafter's head.
pub fn v41WeightsWith(a: std.mem.Allocator, seed: u64, stages: usize) ![]u8 {
    return v41Pack(a, seed, v41_vocab, stages, false);
}

/// The Markov rank of a pack whose drafter heads are quantized: a whole group.
const quant_rank = 64;

fn v41Pack(a: std.mem.Allocator, seed: u64, vocab: u64, stages: usize, quant_heads: bool) ![]u8 {
    var p = Pack.init(a, seed);
    try v41Tensors(&p, vocab, stages, quant_heads);
    return p.bytes();
}

fn v41Tensors(p: *Pack, vocab: u64, stages: usize, quant_heads: bool) !void {
    const r41 = [_]u8{ 0, 0, 2, 2, 2, 1, 1, 1 };
    const kv_sources = [_]usize{ 2, 5 };
    const index_sources = [_]usize{ 2, 5, 7 };
    var buf: [160]u8 = undefined;
    try p.affine("embed", &.{vocab}, v41_d, 8, 64);
    // With stages the head is peaked (token 5 or 7): drafts that can agree with the trunk, so rounds accept.
    if (stages > 0) try p.peaked("head", vocab, v41_d, 8, 64, 5, 7, 1.0) else try p.affine("head", &.{vocab}, v41_d, 8, 64);
    try p.norm("norm.weight", v41_d);
    for (r41, 0..) |ratio, li| {
        var pfx_buf: [32]u8 = undefined;
        const kv = std.mem.indexOfScalar(usize, &kv_sources, li) != null;
        const ix = std.mem.indexOfScalar(usize, &index_sources, li) != null;
        try v41Layer(p, try std.fmt.bufPrint(&pfx_buf, "layers.{d}", .{li}), ratio, kv, ix);
    }
    if (stages > 0) {
        for (0..stages) |st| {
            var pfx_buf: [32]u8 = undefined;
            try v41Layer(p, try std.fmt.bufPrint(&pfx_buf, "mtp.{d}", .{st}), 0, false, false);
        }
        const last = stages - 1;
        try p.affine("mtp.0.main_proj", &.{v41_d}, v41_d * ds_targets.len, 8, 64);
        try p.norm("mtp.0.main_norm.weight", v41_d);
        try p.norm(try std.fmt.bufPrint(&buf, "mtp.{d}.norm.weight", .{last}), v41_d);
        if (quant_heads) {
            try p.affine(try std.fmt.bufPrint(&buf, "mtp.{d}.markov_head.embed", .{last}), &.{vocab}, quant_rank, 8, 64);
            try p.affine(try std.fmt.bufPrint(&buf, "mtp.{d}.markov_head.head", .{last}), &.{vocab}, quant_rank, 8, 64);
            try p.affine(try std.fmt.bufPrint(&buf, "mtp.{d}.confidence_head.proj", .{last}), &.{1}, v41_d + quant_rank, 8, 64);
            return;
        }
        try p.dense(try std.fmt.bufPrint(&buf, "mtp.{d}.markov_head.embed.weight", .{last}), &.{ vocab, ds_rank }, 0.01, 0, true);
        try p.dense(try std.fmt.bufPrint(&buf, "mtp.{d}.markov_head.head.weight", .{last}), &.{ vocab, ds_rank }, 0.01, 0, true);
        try p.dense(try std.fmt.bufPrint(&buf, "mtp.{d}.confidence_head.proj.weight", .{last}), &.{ 1, v41_d + ds_rank }, 0.1, 0, true);
    }
}

/// One V4.1 layer at `pfx` (`layers.N`, or `mtp.N` for a DSpark stage): `ratio` its compression, `kv` / `ix` whether
/// it is a KV / indexer source.
fn v41Layer(p: *Pack, pfx: []const u8, ratio: u8, kv: bool, ix: bool) !void {
    const d = v41_d;
    const hd = 64;
    const ql = 64;
    const h = 4;
    const og = 2;
    // A rank's half of `wo_b`'s input is one whole quant group of 64.
    const ol = 64;
    const inter = 128;
    const e = 8;
    const ih = 8;
    const ihd = 32;
    var buf: [160]u8 = undefined;
    const at = struct {
        fn f(b: []u8, pf: []const u8, name: []const u8) ![]const u8 {
            return std.fmt.bufPrint(b, "{s}.{s}", .{ pf, name });
        }
    }.f;
    try hc(p, pfx, d);
    try p.norm(try at(&buf, pfx, "attn_norm.weight"), d);
    try p.norm(try at(&buf, pfx, "ffn_norm.weight"), d);
    try p.affine(try at(&buf, pfx, "attn.wq_a"), &.{ql}, d, 8, 64);
    try p.norm(try at(&buf, pfx, "attn.q_norm.weight"), ql);
    try p.affine(try at(&buf, pfx, "attn.wq_b"), &.{h * hd}, ql, 8, 64);
    try p.affine(try at(&buf, pfx, "attn.wkv"), &.{hd}, d, 8, 64);
    try p.norm(try at(&buf, pfx, "attn.kv_norm.weight"), hd);
    try p.dense(try at(&buf, pfx, "attn.wo_a.weight"), &.{ og * ol, h * hd / og }, 0.1, 0, true);
    try p.affine(try at(&buf, pfx, "attn.wo_b"), &.{d}, og * ol, 8, 64);
    try p.dense(try at(&buf, pfx, "attn.attn_sink"), &.{h}, 0.5, 0, false);
    if (kv) {
        try p.dense(try at(&buf, pfx, "attn.compressor.wkv.weight"), &.{ hd, d }, 0.09, 0, true);
        if (ratio > 1) try p.dense(try at(&buf, pfx, "attn.compressor.wgate.weight"), &.{ hd, d }, 0.09, 0, true);
        try p.norm(try at(&buf, pfx, "attn.compressor.norm.weight"), hd);
    }
    if (ix) {
        try p.affine(try at(&buf, pfx, "attn.indexer.wq_b"), &.{ih * ihd}, ql, 8, 64);
        try p.dense(try at(&buf, pfx, "attn.indexer.weights_proj.weight"), &.{ ih, d }, 0.09, 0, true);
        if (kv) {
            try p.dense(try at(&buf, pfx, "attn.indexer.wk.weight"), &.{ ihd, hd }, 0.12, 0, true);
            try p.norm(try at(&buf, pfx, "attn.indexer.k_norm.weight"), ihd);
        }
    }
    try p.dense(try at(&buf, pfx, "ffn.gate.weight"), &.{ e, d }, 0.09, 0, true);
    try p.dense(try at(&buf, pfx, "ffn.gate.bias"), &.{e}, 0.3, 0, false);
    try p.affine(try at(&buf, pfx, "ffn.shared_experts.w1"), &.{inter}, d, 8, 64);
    try p.affine(try at(&buf, pfx, "ffn.shared_experts.w3"), &.{inter}, d, 8, 64);
    try p.affine(try at(&buf, pfx, "ffn.shared_experts.w2"), &.{d}, inter, 8, 64);
    try p.affine(try at(&buf, pfx, "ffn.experts.gate_proj"), &.{ e, inter }, d, 4, 64);
    try p.affine(try at(&buf, pfx, "ffn.experts.up_proj"), &.{ e, inter }, d, 4, 64);
    try p.affine(try at(&buf, pfx, "ffn.experts.down_proj"), &.{ e, d }, inter, 4, 64);
}

// ── the release's formats: mxfp8 projections, mxfp4 experts and the widths the fused decode kernels are written for, at the
// smallest depth that has every kind of layer. The miniature above takes none of those kernels.

pub const v41_release_config =
    \\{"architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41", "bos_token_id": 256, "eos_token_id": 257, "pad_token_id": 263,
    \\ "quantization": {"group_size": 32, "bits": 8},
    \\ "text_config": {"model_type": "deepseek_v41_text", "vocab_size": 320, "hidden_size": 1024,
    \\  "moe_intermediate_size": 2048, "num_hidden_layers": 5, "num_attention_heads": 32, "num_key_value_heads": 1,
    \\  "head_dim": 512, "qk_rope_head_dim": 64, "q_lora_rank": 1280, "o_lora_rank": 256, "o_groups": 4, "swiglu_limit": 1.0,
    \\  "rms_norm_eps": 1e-6, "max_position_embeddings": 4096, "rope_theta": 10000.0,
    \\  "rope_scaling": {"rope_type": "yarn", "factor": 4, "beta_fast": 32, "beta_slow": 1, "original_max_position_embeddings": 64},
    \\  "n_routed_experts": 4, "n_shared_experts": 1, "num_experts_per_tok": 2, "scoring_func": "sqrtsoftplus",
    \\  "topk_method": "noaux_tc", "norm_topk_prob": true, "routed_scaling_factor": 1.5, "sliding_window": 8,
    \\  "compress_ratios": [0, 2, 2, 1, 1], "compress_rope_theta": 40000.0, "kv_source_layer_ids": [1, 3],
    \\  "index_source_layer_ids": [1, 3, 4], "index_n_heads": 32, "index_head_dim": 128, "index_topk": 4,
    \\  "candidate_source_layer_id": 3, "candidate_topk_blocks": 2, "candidate_block_size": 8, "hc_mult": 4,
    \\  "hc_sinkhorn_iters": 20, "hc_eps": 1e-6}}
;

/// How many experts a release-format pack has, how wide they are, and its vocabulary. `lora`: wo_a's outputs a group. `lists`: the release's window of
/// 128 rows and lists of 512 picks.
const Experts = struct { n: u32 = 4, wide: u32 = 2048, vocab: u32 = v41_vocab, lora: u32 = 256, lists: bool = false };
/// The router takes eight experts a threadgroup, and half of 2,304 is the release's half of an expert, whose down launch takes eight
/// columns a threadgroup: what a lone row's router and `down` need.
const release_experts: Experts = .{ .n = 8, .wide = 2304 };
/// And a rank's half of the head long enough for the head in 4 bits.
const release_head: Experts = .{ .n = 8, .wide = 2304, .vocab = 2048 };

fn releaseConfig(comptime x: Experts) []const u8 {
    comptime {
        @setEvalBranchQuota(200_000);
        var t: []const u8 = v41_release_config;
        t = swapped(t, "\"vocab_size\": 320", std.fmt.comptimePrint("\"vocab_size\": {d}", .{x.vocab}));
        t = swapped(t, "\"moe_intermediate_size\": 2048", std.fmt.comptimePrint("\"moe_intermediate_size\": {d}", .{x.wide}));
        t = swapped(t, "\"n_routed_experts\": 4", std.fmt.comptimePrint("\"n_routed_experts\": {d}", .{x.n}));
        t = swapped(t, "\"o_lora_rank\": 256", std.fmt.comptimePrint("\"o_lora_rank\": {d}", .{x.lora}));
        if (x.lists) for ([_][2][]const u8{ .{ "\"sliding_window\": 8", "\"sliding_window\": 128" }, .{ "\"index_topk\": 4", "\"index_topk\": 512" }, .{ "\"candidate_topk_blocks\": 2", "\"candidate_topk_blocks\": 64" } }) |c| {
            t = swapped(t, c[0], c[1]);
        };
        return t;
    }
}

fn swapped(comptime t: []const u8, comptime a: []const u8, comptime b: []const u8) []const u8 {
    const i = std.mem.indexOf(u8, t, a).?;
    return t[0..i] ++ b ++ t[i + a.len ..];
}

fn v41ReleaseLayer(p: *Pack, pfx: []const u8, ratio: u8, kv: bool, ix: bool, x: Experts) !void {
    const d = 1024;
    const hd = 512;
    const ql = 1280;
    const h = 32;
    const og = 4;
    const ol = x.lora;
    const inter = x.wide;
    const e = x.n;
    var buf: [160]u8 = undefined;
    const at = struct {
        fn f(b: []u8, pf: []const u8, name: []const u8) ![]const u8 {
            return std.fmt.bufPrint(b, "{s}.{s}", .{ pf, name });
        }
    }.f;
    try hc(p, pfx, d);
    inline for (.{ .{ "attn_norm", d }, .{ "ffn_norm", d }, .{ "attn.q_norm", ql }, .{ "attn.kv_norm", hd } }) |n| try p.norm(try at(&buf, pfx, n[0] ++ ".weight"), n[1]);
    inline for (.{ .{ "wq_a", ql, d }, .{ "wq_b", h * hd, ql }, .{ "wkv", hd, d }, .{ "wo_a", og * ol, h * hd / og }, .{ "wo_b", d, og * ol } }) |l| try p.mxfp8(try at(&buf, pfx, "attn." ++ l[0]), &.{l[1]}, l[2]);
    try p.dense(try at(&buf, pfx, "attn.attn_sink"), &.{h}, 0.5, 0, false);
    if (kv) {
        try p.dense(try at(&buf, pfx, "attn.compressor.wkv.weight"), &.{ hd, d }, 0.03, 0, true);
        if (ratio > 1) try p.dense(try at(&buf, pfx, "attn.compressor.wgate.weight"), &.{ hd, d }, 0.03, 0, true);
        try p.norm(try at(&buf, pfx, "attn.compressor.norm.weight"), hd);
    }
    if (ix) {
        try p.mxfp8(try at(&buf, pfx, "attn.indexer.wq_b"), &.{32 * 128}, ql);
        try p.dense(try at(&buf, pfx, "attn.indexer.weights_proj.weight"), &.{ 32, d }, 0.03, 0, true);
        if (kv) {
            try p.dense(try at(&buf, pfx, "attn.indexer.wk.weight"), &.{ 128, hd }, 0.04, 0, true);
            try p.norm(try at(&buf, pfx, "attn.indexer.k_norm.weight"), 128);
        }
    }
    try p.dense(try at(&buf, pfx, "ffn.gate.weight"), &.{ e, d }, 0.03, 0, true);
    try p.dense(try at(&buf, pfx, "ffn.gate.bias"), &.{e}, 0.3, 0, false);
    inline for (.{ .{ "w1", inter, d }, .{ "w3", inter, d }, .{ "w2", d, inter } }) |l| try p.mxfp8(try at(&buf, pfx, "ffn.shared_experts." ++ l[0]), &.{l[1]}, l[2]);
    inline for (.{ .{ "gate_proj", inter, d }, .{ "up_proj", inter, d }, .{ "down_proj", d, inter } }) |l| try p.mxfp4(try at(&buf, pfx, "ffn.experts." ++ l[0]), &.{ e, l[1] }, l[2]);
}

/// A pack in the release's formats (`v41_release_config`), about 200 MB: for the tests, not for a server.
pub fn v41ReleaseFiles(a: std.mem.Allocator, seed: u64) ![]const File {
    return v41ReleasePack(a, seed, v41_release_config, 0, false, false, false, .{});
}

const release_dspark_config = releaseDsparkConfig(.{});

fn releaseDsparkConfig(comptime x: Experts) []const u8 {
    return dsparkConfig(releaseConfig(x), "0, 2, 2, 1, 1", "3, 4", x.n, 2);
}

/// `v41ReleaseFiles` with two DSpark stages, under the release's names.
pub fn v41ReleaseDsparkFiles(a: std.mem.Allocator, seed: u64) ![]const File {
    return v41ReleasePack(a, seed, release_dspark_config, 2, true, false, false, .{});
}

/// `v41ReleaseDsparkFiles` with Engram tables at layers 1 and 4: four heads over 2- and 3-grams, and the release's mxfp8
/// projection of 256 columns.
pub fn v41ReleaseEngramFiles(a: std.mem.Allocator, seed: u64) ![]const File {
    return releaseEngramFiles(a, seed, false, .{});
}

/// `v41ReleaseEngramFiles` with the release's BF16 embedding and head, and with experts enough and of a width that a lone row's steps take every
/// launch they take in the release.
pub fn v41ReleaseWholeFiles(a: std.mem.Allocator, seed: u64) ![]const File {
    return releaseEngramFiles(a, seed, true, release_experts);
}

/// `v41ReleaseWholeFiles` with 2,048 tokens, whose scores are drawn: a rank's half of such a head is held in 4 bits too.
pub fn v41ReleaseHeadFiles(a: std.mem.Allocator, seed: u64) ![]const File {
    return releaseEngramFiles(a, seed, true, release_head);
}

/// The release's wo_a, window and lists: what a lone row's wo_a in tiles and a list's empty splits need.
const release_lists: Experts = .{ .n = release_experts.n, .wide = release_experts.wide, .lora = 1024, .lists = true };

/// `v41ReleaseWholeFiles` with `release_lists`.
pub fn v41ReleaseListFiles(a: std.mem.Allocator, seed: u64) ![]const File {
    return releaseEngramFiles(a, seed, true, release_lists);
}

/// `v41ReleaseDsparkFiles` whose rows pick 8 keys and keep 128 before blocks are cut: prompts of some tens of tokens have more keys than picks, and
/// caches of 64 rows grow before blocks are cut.
pub fn v41ReleasePickFiles(a: std.mem.Allocator, seed: u64) ![]const File {
    const config = comptime blk: {
        @setEvalBranchQuota(200_000);
        const t = swapped(release_dspark_config, "\"index_topk\": 4", "\"index_topk\": 8");
        break :blk swapped(t, "\"candidate_topk_blocks\": 2", "\"candidate_topk_blocks\": 16");
    };
    return v41ReleasePack(a, seed, config, 2, true, false, false, .{});
}

/// `v41ReleaseFiles` with `release_lists`.
pub fn v41ReleaseListTrunkFiles(a: std.mem.Allocator, seed: u64) ![]const File {
    return v41ReleasePack(a, seed, comptime releaseConfig(release_lists), 0, false, false, false, release_lists);
}

fn releaseEngramFiles(a: std.mem.Allocator, seed: u64, dense: bool, comptime x: Experts) ![]const File {
    const config = comptime releaseDsparkConfig(x);
    const keys = ", \"engram_layer_ids\": [1, 4], \"engram_num_embeddings\": [928, 1278], \"engram_max_ngram_size\": 3, \"engram_vocab_size\": 101, " ++
        "\"engram_n_heads\": 4, \"engram_head_dim\": 32, \"engram_pad_token_id\": 263, \"engram_compressed_vocab_size\": 320}}";
    return v41ReleasePack(a, seed, comptime config[0 .. config.len - 2] ++ keys, 2, x.vocab == v41_vocab, true, dense, x);
}

fn v41ReleasePack(a: std.mem.Allocator, seed: u64, config: []const u8, stages: usize, peaked: bool, tables: bool, dense: bool, x: Experts) ![]const File {
    var p = Pack.init(a, seed);
    if (dense) try p.dense("embed.weight", &.{ x.vocab, 1024 }, 0.05, 0, true) else try p.affine("embed", &.{x.vocab}, 1024, 8, 64);
    if (dense and peaked) try p.peakedWhole("head.weight", x.vocab, 1024, 5, 7, 1.0) //
    else if (dense) try p.dense("head.weight", &.{ x.vocab, 1024 }, @sqrt(3.0 / 1024.0), 0, true) //
    else if (peaked) try p.peaked("head", x.vocab, 1024, 8, 64, 5, 7, 1.0) //
    else try p.affine("head", &.{x.vocab}, 1024, 8, 64);
    try p.norm("norm.weight", 1024);
    for ([_]u8{ 0, 2, 2, 1, 1 }, 0..) |ratio, li| {
        var pfx_buf: [32]u8 = undefined;
        try v41ReleaseLayer(&p, try std.fmt.bufPrint(&pfx_buf, "layers.{d}", .{li}), ratio, li == 1 or li == 3, li == 1 or li == 3 or li == 4, x);
    }
    for (0..stages) |st| {
        var buf: [32]u8 = undefined;
        try v41ReleaseLayer(&p, try std.fmt.bufPrint(&buf, "mtp.{d}", .{st}), 0, false, false, x);
    }
    if (stages > 0) {
        try p.mxfp8("mtp.0.main_proj", &.{1024}, 1024 * ds_targets.len);
        try p.norm("mtp.0.main_norm.weight", 1024);
        try p.norm("mtp.1.norm.weight", 1024);
        try p.dense("mtp.1.markov_head.markov_w1.weight", &.{ x.vocab, ds_rank }, 0.01, 0, true);
        try p.dense("mtp.1.markov_head.markov_w2.weight", &.{ x.vocab, ds_rank }, 0.01, 0, true);
        try p.dense("mtp.1.confidence_head.proj.weight", &.{ 1, 1024 + ds_rank }, 0.1, 0, true);
    }
    var out: std.ArrayList(File) = .empty;
    try out.append(a, .{ .name = "config.json", .bytes = config });
    if (tables) {
        for ([_]u32{ 1, 4 }, [_]u64{ 928, 1278 }) |li, rows| {
            var buf: [64]u8 = undefined;
            try p.norm(try std.fmt.bufPrint(&buf, "layers.{d}.engram.k_weight", .{li}), 1024);
            try p.dense(try std.fmt.bufPrint(&buf, "layers.{d}.engram.q_weight", .{li}), &.{ 4, 1024 }, 0.1, 1, true);
            try p.mxfp8(try std.fmt.bufPrint(&buf, "layers.{d}.engram.wkv", .{li}), &.{5 * 1024}, 8 * 32);
            try out.append(a, .{ .name = try std.fmt.allocPrint(a, "engram/layer{d}.bin", .{li}), .bytes = try tableRows(&p, rows) });
        }
        try out.appendSlice(a, &.{
            .{ .name = "engram/engram-manifest.json", .bytes =
            \\{"layers":[{"layer_id":1,"file":"layer1.bin","rows":928,"record_bytes":33,"quant":{"bits":8,"group_size":32,"mode":"mxfp8","head_dim":32}},
            \\{"layer_id":4,"file":"layer4.bin","rows":1278,"record_bytes":33,"quant":{"bits":8,"group_size":32,"mode":"mxfp8","head_dim":32}}]}
            },
            .{ .name = "engram-token-map.u32", .bytes = try sameTokens(a, x.vocab) },
        });
    }
    try out.append(a, .{ .name = "model.safetensors", .bytes = try p.bytes() });
    return out.items;
}

/// `rows` records of an Engram table: 32 random mxfp8 codes and a scale of one.
fn tableRows(p: *Pack, rows: u64) ![]u8 {
    const table = try p.a.alloc(u8, rows * 33);
    for (0..rows) |r| {
        for (table[r * 33 ..][0..32]) |*c| c.* = (@as(u8, p.rnd.random().int(u1)) << 7) | (@as(u8, p.rnd.random().intRangeAtMost(u8, 6, 8)) << 3) | p.rnd.random().int(u3);
        table[r * 33 + 32] = 127;
    }
    return table;
}

/// An Engram token map of `n` ids: each of the first `v41_vocab` to itself, the others over them again.
fn sameTokens(a: std.mem.Allocator, n: usize) ![]const u8 {
    const map = try a.alloc(u32, n);
    for (map, 0..) |*v, i| v.* = std.mem.nativeToLittle(u32, @intCast(i % v41_vocab));
    return std.mem.sliceAsBytes(map);
}

/// The byte vocabulary's special tokens, so a server can tokenize and chat over the pack.
const v41_specials = [_]sdk.byte_tokenizer.Special{
    .{ .id = 256, .content = "<｜begin▁of▁sentence｜>" },
    .{ .id = 257, .content = "<｜end▁of▁sentence｜>" },
    .{ .id = 258, .content = "<｜System｜>" },
    .{ .id = 259, .content = "<｜User｜>" },
    .{ .id = 260, .content = "<｜Assistant｜>" },
    .{ .id = 261, .content = "<think>" },
    .{ .id = 262, .content = "</think>" },
    .{ .id = 263, .content = "<｜pad▁of▁sentence｜>" },
};

/// The index a release pack carries, naming every tensor of `weights` in `shard`.
fn indexOf(a: std.mem.Allocator, shard: []const u8, weights: []const u8) ![]const u8 {
    const header = weights[8..][0..@intCast(std.mem.readInt(u64, weights[0..8], .little))];
    const tensors = try std.json.parseFromSliceLeaky(std.json.Value, a, header, .{});
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "{\"metadata\":{},\"weight_map\":{");
    for (tensors.object.keys(), 0..) |name, i| try out.print(a, "{s}\"{s}\":\"{s}\"", .{ if (i == 0) "" else ",", name, shard });
    try out.appendSlice(a, "}}\n");
    return out.items;
}

pub fn v41Files(a: std.mem.Allocator, seed: u64) ![]const File {
    const shard = "model.safetensors";
    const weights = try v41Weights(a, seed);
    return a.dupe(File, &.{
        .{ .name = "config.json", .bytes = v41_config },
        .{ .name = "tokenizer.json", .bytes = try sdk.byte_tokenizer.json(a, &v41_specials) },
        .{ .name = "tokenizer_config.json", .bytes = "{\"bos_token\":\"<｜begin▁of▁sentence｜>\",\"eos_token\":\"<｜end▁of▁sentence｜>\"}" },
        .{ .name = shard, .bytes = weights },
        .{ .name = "model.safetensors.index.json", .bytes = try indexOf(a, shard, weights) },
    });
}

/// `v41Files` with two DSpark stages.
pub fn v41DsparkFiles(a: std.mem.Allocator, seed: u64) ![]const File {
    return a.dupe(File, &.{
        .{ .name = "config.json", .bytes = v41_dspark_config },
        .{ .name = "model.safetensors", .bytes = try v41WeightsWith(a, seed, 2) },
    });
}

/// `v41Files` with Engram tables at layers 1 and 3, in the repack's layout: two heads over 2- and 3-grams, whose prime
/// buckets from 101 up make 420 and 508 rows of 32 codes and a scale.
pub fn v41EngramFiles(a: std.mem.Allocator, seed: u64) ![]const File {
    return v41EngramPack(a, seed, v41_config, 0);
}

/// `v41EngramFiles` with two DSpark stages.
pub fn v41EngramDsparkFiles(a: std.mem.Allocator, seed: u64) ![]const File {
    return v41EngramPack(a, seed, v41_dspark_config, 2);
}

fn v41EngramPack(a: std.mem.Allocator, seed: u64, base: []const u8, stages: usize) ![]const File {
    const keys = ", \"engram_layer_ids\": [1, 3], \"engram_num_embeddings\": [420, 508], \"engram_max_ngram_size\": 3, \"engram_vocab_size\": 101, " ++
        "\"engram_n_heads\": 2, \"engram_head_dim\": 32, \"engram_pad_token_id\": 263, \"engram_compressed_vocab_size\": 320}}";
    const config = try std.mem.concat(a, u8, &.{ base[0 .. base.len - 2], keys });
    var p = Pack.init(a, seed);
    try v41Tensors(&p, v41_vocab, stages, false);
    var out: std.ArrayList(File) = .empty;
    try out.append(a, .{ .name = "config.json", .bytes = config });
    for ([_]u32{ 1, 3 }, [_]u64{ 420, 508 }) |li, rows| {
        var buf: [64]u8 = undefined;
        try p.norm(try std.fmt.bufPrint(&buf, "layers.{d}.engram.k_weight", .{li}), v41_d);
        try p.dense(try std.fmt.bufPrint(&buf, "layers.{d}.engram.q_weight", .{li}), &.{ 4, v41_d }, 0.1, 1, true);
        try p.dense(try std.fmt.bufPrint(&buf, "layers.{d}.engram.wkv.weight", .{li}), &.{ 5 * v41_d, 4 * 32 }, 0.15, 0, true);
        try out.append(a, .{ .name = try std.fmt.allocPrint(a, "engram/layer{d}.bin", .{li}), .bytes = try tableRows(&p, rows) });
    }
    const manifest =
        \\{"layers":[{"layer_id":1,"file":"layer1.bin","rows":420,"record_bytes":33,"quant":{"bits":8,"group_size":32,"mode":"mxfp8","head_dim":32}},
        \\{"layer_id":3,"file":"layer3.bin","rows":508,"record_bytes":33,"quant":{"bits":8,"group_size":32,"mode":"mxfp8","head_dim":32}}]}
    ;
    try out.appendSlice(a, &.{
        .{ .name = "engram/engram-manifest.json", .bytes = manifest },
        .{ .name = "engram-token-map.u32", .bytes = try sameTokens(a, v41_vocab) },
        .{ .name = "model.safetensors", .bytes = try p.bytes() },
    });
    return out.items;
}

/// The image token of a `withPictures` pack.
pub const v41_image_token = 300;

/// `v41DsparkFiles` that takes pictures.
pub fn v41ImageFiles(a: std.mem.Allocator, seed: u64) ![]const File {
    return withPictures(a, seed, try v41DsparkFiles(a, seed));
}

/// `v41EngramDsparkFiles` that takes pictures.
pub fn v41EngramImageFiles(a: std.mem.Allocator, seed: u64) ![]const File {
    return withPictures(a, seed, try v41EngramDsparkFiles(a, seed));
}

/// A pack without an index (`files`, its config first) with a second shard: every router's image bias and a tower of one
/// block, with a split copy beside its fused `wqkv` as a repack ships.
fn withPictures(a: std.mem.Allocator, seed: u64, files: []const File) ![]const File {
    const keys = std.fmt.comptimePrint(", \"image_token_id\": {d}, ", .{v41_image_token}) ++
        "\"vision_config\": {\"hidden_size\": 32, \"num_hidden_layers\": 1, \"num_attention_heads\": 2, \"intermediate_size\": 48, " ++
        "\"patch_size\": 14, \"rope_theta\": 10000.0, \"downsample_ratio\": 3, \"max_image_tokens\": 64, \"min_pixels\": 1}}";
    const out = try a.alloc(File, files.len + 1);
    @memcpy(out[0..files.len], files);
    out[0].bytes = try std.mem.concat(a, u8, &.{ files[0].bytes[0 .. files[0].bytes.len - 1], keys });
    var p = Pack.init(a, seed + 1);
    var buf: [64]u8 = undefined;
    for (0..8) |li| try p.dense(try std.fmt.bufPrint(&buf, "layers.{d}.ffn.gate.bias_vl", .{li}), &.{8}, 2, 0, false);
    const hidden = 32;
    try p.dense("vision.patch_embed.proj.weight", &.{ hidden, 3 * 14 * 14 }, 0.05, 0, true);
    for ([_][]const u8{ "norm1", "norm2" }) |n| try p.norm(try std.fmt.bufPrint(&buf, "vision.blocks.0.{s}.weight", .{n}), hidden);
    try p.dense("vision.blocks.0.attn.wqkv.weight", &.{ 3 * hidden, hidden }, 0.2, 0, true);
    try p.dense("vision.blocks.0.attn.q_proj.weight", &.{ hidden, hidden }, 0.2, 0, true);
    try p.dense("vision.blocks.0.attn.wo.weight", &.{ hidden, hidden }, 0.2, 0, true);
    try p.dense("vision.blocks.0.ffn.w1.weight", &.{ 2 * 48, hidden }, 0.2, 0, true);
    try p.dense("vision.blocks.0.ffn.w2.weight", &.{ hidden, 48 }, 0.2, 0, true);
    try p.norm("vision.norm.weight", hidden);
    try p.dense("aligner.w1.weight", &.{ v41_d, 9 * hidden }, 0.1, 0, true);
    try p.dense("aligner.w2.weight", &.{ v41_d, v41_d }, 0.1, 0, true);
    for ([_][]const u8{ "image_start", "image_end", "image_newline" }) |n| try p.dense(n, &.{v41_d}, 0.1, 0, true);
    out[files.len] = .{ .name = "pictures.safetensors", .bytes = try p.bytes() };
    return out;
}

// ── tests ──

test "deepseek fixture: the safetensors header names every tensor at its byte range" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var p = Pack.init(arena.allocator(), 1);
    try p.affine("w", &.{2}, 64, 8, 32);
    try p.ints("t", &.{3}, 4);
    const b = try p.bytes();
    const n = std.mem.readInt(u64, b[0..8], .little);
    const hdr = b[8..][0..n];
    try std.testing.expect(std.mem.indexOf(u8, hdr, "\"w.weight\":{\"dtype\":\"U32\",\"shape\":[2,16],\"data_offsets\":[0,128]}") != null);
    try std.testing.expect(std.mem.indexOf(u8, hdr, "\"t\":{\"dtype\":\"I64\",\"shape\":[3]") != null);
    try std.testing.expectEqual(@as(usize, 8 + n + 128 + 8 + 8 + 24), b.len);
}

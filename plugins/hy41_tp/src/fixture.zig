//! A tiny Hy4.1-flash pack under the release's tensor names, MLX-free: six layers, eight experts, two Engram tables, a drafter. Each value is a formula of
//! its tensor's name, so `reference.safetensors` could be made from the same weights by another program.

const std = @import("std");
const kit = @import("mlx_serve");
const fx = kit.sdk.fixture;
const tokenizer = kit.sdk.byte_tokenizer;
const shard = kit.weights.shard;
const config = @import("../config.zig");
const Drafter = @import("drafter.zig").Facts;

pub const layers = 6;

const draft_json =
    \\ "dfly_mask_token_id":245,"dfly_block_size":8,"dfly_logit_correction_num_slots":7,"dfly_rms_norm_eps":1e-5,"dfly_mtp_fusion":"fuse012",
    \\ "dfly_mlp_type":"dense","dfly_context_local_window":null,"dfly_sample_from_anchor":true,"dfly_attn_causal":true,"dfly_attn_post_proj_norm":true,
    \\ "dfly_enable_logit_correction":true,"dfly_enable_confidence_head":true,"dfly_confidence_head_with_lc":true,"dfly_has_own_lm_head":false,
    \\ "dfly_enable_hidden_correction":false,"dfly_enable_ihc":false}
;

pub const config_json =
    \\{"model_type":"hy_v4_flash","image_token_id":249,"video_token_id":245,"text_config":{"vocab_size":256,"hidden_size":64,
    \\ "num_hidden_layers":6,"intermediate_size":128,"max_position_embeddings":4096,"rms_norm_eps":1e-5,"hidden_act":"silu","eos_token_id":247,
    \\ "num_attention_heads":4,"swa_num_attention_heads":8,"q_lora_rank":64,"kv_lora_rank":64,"qk_nope_head_dim":24,"qk_rope_head_dim":8,
    \\ "v_head_dim":32,"swa_qk_nope_head_dim":24,"swa_qk_rope_head_dim":8,"swa_v_head_dim":32,"sliding_window":24,
    \\ "layer_types":["deepseek_sparse_attention","deepseek_sparse_attention","sliding_attention","sliding_attention","sliding_attention","deepseek_sparse_attention"],
    \\ "rope_parameters":{"sliding_attention":{"rope_theta":10000,"rope_type":"default"},"deepseek_sparse_attention":{"rope_theta":10000000,"rope_type":"default"}},
    \\ "index_topk":32,"index_n_heads":8,"index_head_dim":16,"compressed_indexer_compress_ratio":4,
    \\ "mlp_layer_types":["dense","sparse","sparse","sparse","sparse","sparse"],"moe_intermediate_size":128,"routed_expert_hidden_size":64,
    \\ "n_routed_experts":8,"n_shared_experts":1,"num_experts_per_tok":3,"routed_scaling_factor":3.998,"norm_topk_prob":true,"n_group":1,
    \\ "topk_group":1,"swiglu_limit":1.5,"hc_mult":4,"hc_magnitude":2.0,"hc_eps":1e-6,
    \\ "engram_layer_ids":[2,5],"engram_max_ngram_size":3,"engram_n_head_per_ngram":4,"engram_n_embed_per_ngram":64,"engram_pad_id":248,"engram_seed":0,
    \\ "engram_layer_head_vocab_sizes":{"2":[[101,103,107,109],[113,127,131,137]],"5":[[139,149,151,157],[163,167,173,179]]}},
    \\ "dfly_num_hidden_layers":2,"dfly_target_kv_layers":[1,5],"dfly_target_index_layer":[1,5],"dfly_target_index_topk":32,
++ draft_json;

/// Three layers of the release's widths, with fewer experts and words: the kernels take no others.
pub const wide_json =
    \\{"model_type":"hy_v4_flash","image_token_id":249,"video_token_id":245,"text_config":{"vocab_size":256,"hidden_size":3072,
    \\ "num_hidden_layers":3,"intermediate_size":1536,"max_position_embeddings":4096,"rms_norm_eps":1e-5,"hidden_act":"silu","eos_token_id":247,
    \\ "num_attention_heads":32,"swa_num_attention_heads":64,"q_lora_rank":1024,"kv_lora_rank":512,"qk_nope_head_dim":192,"qk_rope_head_dim":64,
    \\ "v_head_dim":256,"swa_qk_nope_head_dim":192,"swa_qk_rope_head_dim":64,"swa_v_head_dim":256,"sliding_window":512,
    \\ "layer_types":["deepseek_sparse_attention","sliding_attention","deepseek_sparse_attention"],
    \\ "rope_parameters":{"sliding_attention":{"rope_theta":10000,"rope_type":"default"},"deepseek_sparse_attention":{"rope_theta":10000000,"rope_type":"default"}},
    \\ "index_topk":2048,"index_n_heads":16,"index_head_dim":128,"compressed_indexer_compress_ratio":4,
    \\ "mlp_layer_types":["dense","sparse","sparse"],"moe_intermediate_size":1536,"routed_expert_hidden_size":1536,
    \\ "n_routed_experts":17,"n_shared_experts":1,"num_experts_per_tok":16,"routed_scaling_factor":3.998,"norm_topk_prob":true,"n_group":1,
    \\ "topk_group":1,"swiglu_limit":10,"hc_mult":4,"hc_magnitude":2.0,"hc_eps":1e-6,
    \\ "engram_layer_ids":[2],"engram_max_ngram_size":3,"engram_n_head_per_ngram":4,"engram_n_embed_per_ngram":64,"engram_pad_id":248,"engram_seed":0,
    \\ "engram_layer_head_vocab_sizes":{"2":[[101,103,107,109],[113,127,131,137]]}},
    \\ "dfly_num_hidden_layers":1,"dfly_target_kv_layers":[2],"dfly_target_index_layer":[2],"dfly_target_index_topk":2048,
++ draft_json;

/// `wide_json` with the heads that one machine of a pair holds: some kernels take no more.
const half_json = half: {
    @setEvalBranchQuota(20_000);
    const both = "\"num_attention_heads\":32,\"swa_num_attention_heads\":64";
    const at = std.mem.indexOf(u8, wide_json, both).?;
    break :half wide_json[0..at] ++ "\"num_attention_heads\":16,\"swa_num_attention_heads\":32" ++ wide_json[at + both.len ..];
};

/// `wide_json` with the release's 512 experts, each a twelfth as wide: the launch that joins router and pick takes no fewer.
const many_json = many: {
    @setEvalBranchQuota(40_000);
    var out: []const u8 = wide_json;
    for ([_][2][]const u8{
        .{ "\"moe_intermediate_size\":1536,\"routed_expert_hidden_size\":1536", "\"moe_intermediate_size\":128,\"routed_expert_hidden_size\":128" },
        .{ "\"n_routed_experts\":17", "\"n_routed_experts\":512" },
    }) |e| {
        const at = std.mem.indexOf(u8, out, e[0]).?;
        out = out[0..at] ++ e[1] ++ out[at + e[0].len ..];
    }
    break :many out;
};

pub const Format = struct {
    /// The experts' affine codes have this many bits; every other matrix the release tool packs has eight. Null: floats.
    bits: ?u5 = null,
    /// Stores the numbers the codes stand for in place of the codes.
    decoded: bool = false,
    /// Every tensor in the type the release has it in; F32 otherwise.
    released: bool = false,
    /// The load brings the drafter.
    drafts: bool = false,
    /// Every number as BF16 has it, so that the pack holds the same ones whether `released` or not. `wide` ones always do.
    rounded: bool = false,
    /// The release's widths, codes drawn at random (`wide_json`); needs `bits`.
    wide: bool = false,
    /// The scales and biases of the head's codes in F32, as another tool may write them.
    long_scales: bool = false,
    /// With `wide`: half of the heads, as each machine of a pair has them. A link halves them once more.
    half: bool = false,
    /// With `wide`: 512 small experts in place of 17 of the release's width.
    many: bool = false,
    /// A pack without loss: the experts' numbers in 12 bits, every other matrix BF16. Goes with `released` and `rounded`.
    lossless: bool = false,
    /// With `wide`: each matrix has codes of its own. Otherwise two of one shape hold the same, and a layer that reads another's shows nowhere.
    own: bool = false,
};

/// BF16 numbers in 12 bits as `tools/cut.py` writes them (`fast/packed12.zig`).
pub const Code = struct { sign_mant: []u8, exps: []u8, places: []u32, escapes: []u16 };

pub fn encode(a: std.mem.Allocator, x: []const u16, base: u8) !Code {
    const out: Code = .{ .sign_mant = try a.alloc(u8, x.len), .exps = try a.alloc(u8, x.len / 2), .places = undefined, .escapes = undefined };
    @memset(out.exps, 0);
    var places: std.ArrayList(u32) = .empty;
    var escapes: std.ArrayList(u16) = .empty;
    for (x, 0..) |v, i| {
        out.sign_mant[i] = @intCast((v >> 8 & 0x80) | (v & 0x7f));
        const exponent: u8 = @intCast(v >> 7 & 0xff);
        const inside = exponent >= base and exponent - base < 15;
        if (!inside) {
            try places.append(a, @intCast(i));
            try escapes.append(a, v);
        }
        const code = if (inside) exponent - base else 15;
        out.exps[i / 2] |= if (i % 2 == 0) code else code << 4;
    }
    try places.append(a, @intCast(x.len));
    try escapes.append(a, 0);
    return .{ .sign_mant = out.sign_mant, .exps = out.exps, .places = places.items, .escapes = escapes.items };
}

const lookup = 250;

/// A tensor's draws: SplitMix64 seeded by its name's FNV-1a hash, the top 24 bits, in [-1, 1).
const Draws = struct {
    r: std.Random.SplitMix64,

    fn of(parts: []const []const u8) Draws {
        var h: std.hash.Fnv1a_64 = .init();
        for (parts) |p| h.update(p);
        return .{ .r = .init(h.final() +% 7) };
    }
    fn next(d: *Draws) f32 {
        return @as(f32, @floatFromInt(d.r.next() >> 40)) / (1 << 23) - 1;
    }
};

/// What a tensor's draws are multiplied by: the first word its name holds.
fn scaleOf(name: []const u8) f32 {
    const words = [_]struct { []const u8, f32 }{
        .{ "embed_tokens", 1 },
        .{ "lm_head", 0.5 },
        .{ "learnable_sink_param", 2 },
        .{ "hc_fn", 0.2 },
        .{ "hc_head_fn", 0.2 },
        .{ "hc_base", 1 },
        .{ "hc_head_base", 1 },
        .{ "mlp.gate.weight", 0.5 },
        .{ "e_score_correction_bias", 0.3 },
        .{ "unified_", 0.5 },
        .{ "intra_group_ape", 0.5 },
        .{ "key_gate_projection", 0.5 },
        .{ ".bias", 0.2 },
    };
    for (words) |w| if (std.mem.indexOf(u8, name, w[0]) != null) return w[1];
    return 0.25;
}

/// The numbers of tensor `name`.
pub fn fill(name: []const u8, out: []f32) void {
    var d: Draws = .of(&.{name});
    const near_one = std.mem.endsWith(u8, name, "_scale") or (std.mem.indexOf(u8, name, "norm") != null and std.mem.endsWith(u8, name, ".weight"));
    const scale = scaleOf(name);
    for (out) |*x| x.* = if (near_one) 1 + d.next() / 4 else d.next() * scale;
}

fn bf16(x: f32) f32 {
    const b: u32 = @bitCast(x);
    return @bitCast((b + 0x7fff + ((b >> 16) & 1)) & 0xffff0000);
}

/// The E4M3 code nearest to `x`, |x| <= 448, a tie to the even one.
fn fp8(x: f32) u8 {
    const size = @abs(x);
    const e: i32 = if (size < 0x1p-6) -6 else std.math.ilogb(size);
    const steps = std.math.ldexp(size, 3 - e);
    var n: u32 = @intFromFloat(@floor(steps));
    const rest = steps - @floor(steps);
    if (rest > 0.5 or (rest == 0.5 and n % 2 == 1)) n += 1;
    return @intCast(@as(u32, @intCast(e + 7)) * 8 + n - 8 + if (x < 0) @as(u32, 128) else 0);
}

const Pack = struct {
    t: kit.sdk.tensors.Tensors,
    a: std.mem.Allocator,
    cfg: *const config.Config,
    format: Format,
    part: ?shard.Shard,
    cut: std.ArrayList(u8) = .empty,

    /// Stores tensor `name`, or this rank's part of it.
    fn put(p: *Pack, name: []const u8, dtype: anytype, shape: []const u64, bytes: []const u8) !void {
        const share = p.part orelse return p.t.put("{s}", .{name}, dtype, shape, bytes);
        const own = try config.partOf(p.cfg, name, shape, share.rank) orelse return p.t.put("{s}", .{name}, dtype, shape, bytes);
        const step: usize = @intCast(bytes.len / (own.outer * own.len));
        var out: std.ArrayList(u8) = .empty;
        for (0..@intCast(own.outer)) |i| {
            const at = i * @as(usize, @intCast(own.len)) * step;
            try out.appendSlice(p.a, bytes[at + @as(usize, @intCast(own.from)) * step .. at + @as(usize, @intCast(own.to)) * step]);
        }
        try p.cut.print(p.a, "{s}{s}", .{ if (p.cut.items.len == 0) "" else ",", name });
        return p.t.put("{s}", .{name}, dtype, own.shape[0..shape.len], out.items);
    }

    /// Stores the numbers `x`, in BF16 where the release does.
    fn numbers(p: *Pack, name: []const u8, shape: []const u64, x: []const f32) !void {
        const wide = [_][]const u8{ "hc_", "learnable_sink", "e_score", "key_gate", "key_value", ".key_norm", "intra_group" };
        const keep = for (wide) |w| {
            if (std.mem.indexOf(u8, name, w) != null) break true;
        } else false;
        // The drafter's and the Engram tables' are all BF16 there, also `unified_per_hc_scales`.
        const narrow = std.mem.indexOf(u8, name, "dfly") != null or std.mem.indexOf(u8, name, "engram_layer") != null;
        if (!p.format.released or (keep and !narrow)) return p.put(name, .F32, shape, std.mem.sliceAsBytes(x));
        return p.halves(name, shape, x);
    }

    fn halves(p: *Pack, name: []const u8, shape: []const u64, x: []const f32) !void {
        const out = try p.a.alloc(u16, x.len);
        for (out, x) |*o, v| o.* = @intCast(@as(u32, @bitCast(bf16(v))) >> 16);
        return p.put(name, .BF16, shape, std.mem.sliceAsBytes(out));
    }

    /// An expert bank of a pack without loss: cut for the rank first, then coded, with a window that leaves some numbers out.
    fn lossless(p: *Pack, name: []const u8, whole: []const u64, x: []const f32) !void {
        const all = try p.a.alloc(u16, x.len);
        for (all, x) |*o, v| o.* = @intCast(@as(u32, @bitCast(bf16(v))) >> 16);
        var shape: [3]u64 = whole[0..3].*;
        var mine: std.ArrayList(u16) = .empty;
        if (p.part) |share| {
            const own = (try config.partOf(p.cfg, name, whole, share.rank)).?;
            const step: usize = @intCast(own.inner);
            for (0..@intCast(own.outer)) |i| {
                const at = i * @as(usize, @intCast(own.len)) * step;
                try mine.appendSlice(p.a, all[at + @as(usize, @intCast(own.from)) * step .. at + @as(usize, @intCast(own.to)) * step]);
            }
            shape = own.shape;
            for ([_][]const u8{ "base", "sign_mant", "exps", "places", "escapes" }) |end| try p.cut.print(p.a, "{s}{s}.{s}", .{ if (p.cut.items.len == 0) "" else ",", name, end });
        } else try mine.appendSlice(p.a, all);
        const base: i32 = 114;
        const code = try encode(p.a, mine.items, base);
        try p.t.put("{s}.base", .{name}, .I32, &.{1}, std.mem.asBytes(&base));
        try p.t.put("{s}.sign_mant", .{name}, .U8, &shape, code.sign_mant);
        try p.t.put("{s}.exps", .{name}, .U8, &.{ shape[0], shape[1], shape[2] / 2 }, code.exps);
        try p.t.put("{s}.places", .{name}, .U32, &.{code.places.len}, std.mem.sliceAsBytes(code.places));
        try p.t.put("{s}.escapes", .{name}, .BF16, &.{code.escapes.len}, std.mem.sliceAsBytes(code.escapes));
    }

    fn sides(p: *Pack, name: []const u8, shape: []const u64, x: []const f32) !void {
        if (p.format.long_scales and std.mem.startsWith(u8, name, "lm_head.")) return p.put(name, .F32, shape, std.mem.sliceAsBytes(x));
        return p.halves(name, shape, x);
    }

    fn values(p: *Pack, name: []const u8, shape: []const u64) ![]f32 {
        var n: u64 = 1;
        for (shape) |d| n *= d;
        const out = try p.a.alloc(f32, @intCast(n));
        fill(name, out);
        if (p.format.wide or p.format.rounded) for (out) |*x| {
            x.* = bf16(x.*);
        };
        return out;
    }

    fn float(p: *Pack, comptime fmt: []const u8, args: anytype, shape: []const u64) !void {
        const name = try std.fmt.allocPrint(p.a, fmt, args);
        try p.numbers(name, shape, try p.values(name, shape));
    }

    /// A matrix the release tool packs.
    fn matrix(p: *Pack, comptime fmt: []const u8, args: anytype, shape: []const u64) !void {
        const name = try std.fmt.allocPrint(p.a, fmt, args);
        const bits: u5 = if (std.mem.indexOf(u8, name, ".experts.") == null) 8 else p.format.bits orelse 0;
        if (p.format.lossless) {
            const x = try p.values(name, shape);
            // Rows of length one at the release's widths, about, as the drawn codes below.
            if (p.format.wide) for (x) |*v| {
                v.* = bf16(v.* * 7 / @sqrt(@as(f32, @floatFromInt(shape[shape.len - 1]))));
            };
            return if (std.mem.indexOf(u8, name, ".experts.") == null) p.halves(name, shape, x) else p.lossless(name, shape, x);
        }
        if (p.format.wide) {
            var count: u64 = 1;
            for (shape) |n| count *= n;
            const words = try p.a.alloc(u32, @intCast(count * bits / 32));
            var r: std.Random.SplitMix64 = .init(if (p.format.own) std.hash.Fnv1a_64.hash(name) else count);
            for (words) |*w| w.* = @truncate(r.next() >> 20);
            const scales = try p.a.alloc(f32, @intCast(count / config.group));
            const biases = try p.a.alloc(f32, scales.len);
            // Rows of length one, about.
            const top: f32 = @floatFromInt((@as(u32, 1) << bits) - 1);
            const step = 3.46 / (top * @sqrt(@as(f32, @floatFromInt(shape[shape.len - 1]))));
            @memset(scales, bf16(step));
            @memset(biases, bf16(-step * top / 2));
            return p.coded(name, bits, shape, words, scales, biases);
        }
        const x = try p.values(name, shape);
        if (p.format.bits == null) return p.numbers(name, shape, x);
        const groups = x.len / config.group;
        const scales = try p.a.alloc(f32, groups);
        const biases = try p.a.alloc(f32, groups);
        const words = try p.a.alloc(u32, x.len * bits / 32);
        @memset(words, 0);
        const top: f32 = @floatFromInt((@as(u32, 1) << bits) - 1);
        for (scales, biases, 0..) |*s, *b, g| {
            const row = x[g * config.group ..][0..config.group];
            b.* = bf16(std.mem.min(f32, row));
            s.* = bf16((std.mem.max(f32, row) - b.*) / top);
            for (row, g * config.group..) |*v, i| {
                const code: u32 = @intFromFloat(@round(std.math.clamp((v.* - b.*) / s.*, 0, top)));
                v.* = b.* + s.* * @as(f32, @floatFromInt(code));
                const bit = i * bits;
                words[bit / 32] |= code << @intCast(bit % 32);
                if (bit % 32 + bits > 32) words[bit / 32 + 1] |= code >> @intCast(32 - bit % 32);
            }
        }
        if (p.format.decoded) return p.put(name, .F32, shape, std.mem.sliceAsBytes(x));
        return p.coded(name, bits, shape, words, scales, biases);
    }

    fn coded(p: *Pack, name: []const u8, bits: u5, shape: []const u64, words: []const u32, scales: []const f32, biases: []const f32) !void {
        const outer = shape[0 .. shape.len - 1];
        const in = shape[shape.len - 1];
        const stem = if (std.mem.endsWith(u8, name, ".weight")) name[0 .. name.len - ".weight".len] else name;
        try p.put(try std.fmt.allocPrint(p.a, "{s}.weight", .{stem}), .U32, try std.mem.concat(p.a, u64, &.{ outer, &.{in * bits / 32} }), std.mem.sliceAsBytes(words));
        const side = try std.mem.concat(p.a, u64, &.{ outer, &.{in / config.group} });
        try p.sides(try std.fmt.allocPrint(p.a, "{s}.scales", .{stem}), side, scales);
        try p.sides(try std.fmt.allocPrint(p.a, "{s}.biases", .{stem}), side, biases);
    }

    fn swiglu(p: *Pack, comptime at: []const u8, args: anytype, inner: u64) !void {
        try p.matrix(at ++ "gate_proj.weight", args, &.{ inner, p.cfg.hidden_size });
        try p.matrix(at ++ "up_proj.weight", args, &.{ inner, p.cfg.hidden_size });
        try p.matrix(at ++ "down_proj.weight", args, &.{ p.cfg.hidden_size, inner });
    }

    /// An Engram table: each row's largest number is code 448, and all of it is worked out in BF16 as the reference does.
    fn table(p: *Pack, layer: usize, rows: u64) !void {
        const stem = try std.fmt.allocPrint(p.a, "model.layers.{d}.engram_layer.multi_head_embedding.embedding", .{layer});
        var d: Draws = .of(&.{ stem, ".weight" });
        var sizes: Draws = .of(&.{ stem, ".weight_rows" });
        const codes = try p.a.alloc([16]u8, @intCast(rows));
        const scales = try p.a.alloc(u16, @intCast(rows));
        for (codes, scales) |*row, *s| {
            const size = @as(f32, 0.02) * (1 + sizes.next());
            var x: [16]f32 = undefined;
            var most: f32 = 1e-12;
            for (&x) |*v| {
                v.* = bf16(d.next() * size);
                most = @max(most, @abs(v.*));
            }
            const scale = bf16(most / 448);
            s.* = @intCast(@as(u32, @bitCast(scale)) >> 16);
            for (row, x) |*c, v| c.* = fp8(std.math.clamp(bf16(v / scale), -448, 448));
        }
        try p.put(try std.fmt.allocPrint(p.a, "{s}.weight", .{stem}), .U8, &.{ rows, 16 }, std.mem.sliceAsBytes(codes));
        try p.put(try std.fmt.allocPrint(p.a, "{s}.scales", .{stem}), .BF16, &.{ rows, 1 }, std.mem.sliceAsBytes(scales));
    }

    fn engram(p: *Pack, layer: usize) !void {
        const c = p.cfg;
        const wide = c.hidden_size;
        const at = "model.layers.{d}.engram_layer.";
        try p.table(layer, c.tableRows(@intCast(layer + 1)));
        const map = try p.a.alloc(i32, lookup);
        for (map, 0..) |*x, i| x.* = @intCast(i % 193);
        try p.put(try std.fmt.allocPrint(p.a, at ++ "lookup_table", .{layer}), .I32, &.{lookup}, std.mem.sliceAsBytes(map));
        for (0..c.hashHeads()) |h| try p.float(at ++ "lookup_per_head_norms.{d}.weight", .{ layer, h }, &.{c.hashWidth()});
        const found: u64 = c.hashHeads() * c.hashWidth();
        try p.matrix(at ++ "value_proj.weight", .{layer}, &.{ wide, found });
        try p.float(at ++ "value_proj.bias", .{layer}, &.{wide});
        for (0..c.hc_mult) |s| {
            try p.matrix(at ++ "key_projs.{d}.weight", .{ layer, s }, &.{ wide, found });
            try p.float(at ++ "key_projs.{d}.bias", .{ layer, s }, &.{wide});
            try p.float(at ++ "norm_key.{d}.weight", .{ layer, s }, &.{wide});
            try p.float(at ++ "norm_query.{d}.weight", .{ layer, s }, &.{wide});
            try p.float(at ++ "unified_per_hc_scales.{d}", .{ layer, s }, &.{wide});
        }
        try p.float(at ++ "unified_pre_gamma", .{layer}, &.{wide});
    }

    /// The attention of a layer with as many heads as the target's `like`.
    fn attention(p: *Pack, comptime at: []const u8, layer: usize, like: usize) !void {
        const c = p.cfg;
        const wide = c.hidden_size;
        const heads: u64 = c.heads(like);
        try p.matrix(at ++ "q_a_proj.weight", .{layer}, &.{ c.q_lora_rank, wide });
        try p.float(at ++ "q_a_layernorm.weight", .{layer}, &.{c.q_lora_rank});
        try p.matrix(at ++ "q_b_proj.weight", .{layer}, &.{ heads * (c.qk_nope_head_dim + c.qk_rope_head_dim), c.q_lora_rank });
        try p.matrix(at ++ "kv_a_proj_with_mqa.weight", .{layer}, &.{ c.kv_lora_rank + c.qk_rope_head_dim, wide });
        try p.float(at ++ "kv_a_layernorm.weight", .{layer}, &.{c.kv_lora_rank});
        try p.matrix(at ++ "kv_b_proj.weight", .{layer}, &.{ heads * (c.qk_nope_head_dim + c.v_head_dim), c.kv_lora_rank });
        try p.matrix(at ++ "linear_gate.weight", .{layer}, &.{ heads * c.v_head_dim, wide });
        try p.float(at ++ "learnable_sink_param", .{layer}, &.{heads});
        try p.matrix(at ++ "o_proj.weight", .{layer}, &.{ wide, heads * c.v_head_dim });
        try p.float(at ++ "post_proj_norm.weight", .{layer}, &.{wide});
    }

    fn indexer(p: *Pack, layer: usize) !void {
        const c = p.cfg;
        const wide = c.hidden_size;
        const index = "model.layers.{d}.self_attn.compressed_indexer.";
        const key = c.index_head_dim;
        try p.float(index ++ "query_projection.weight", .{layer}, &.{ c.index_n_heads * key, c.q_lora_rank });
        try p.float(index ++ "token_key_projection.weight", .{layer}, &.{ key, wide });
        try p.float(index ++ "token_key_norm.weight", .{layer}, &.{key});
        try p.float(index ++ "key_value_projection.weight", .{layer}, &.{ key, key });
        try p.float(index ++ "key_gate_projection.weight", .{layer}, &.{ key, key });
        try p.float(index ++ "intra_group_ape", .{layer}, &.{ config.pool, key });
        try p.float(index ++ "key_norm.weight", .{layer}, &.{key});
        try p.float(index ++ "head_weight_projection.weight", .{layer}, &.{ c.index_n_heads, wide });
    }

    fn drafter(p: *Pack, d: *const Drafter) !void {
        const wide = p.cfg.hidden_size;
        const at = "model.dfly_layers.";
        const each = at ++ "{d}.";
        for (d.targets, 0..) |layer, i| {
            try p.float(each ++ "input_layernorm.weight", .{i}, &.{wide});
            try p.attention(each ++ "self_attn.", i, layer);
            try p.float(each ++ "post_attention_layernorm.weight", .{i}, &.{wide});
            try p.swiglu(each ++ "mlp.", .{i}, p.cfg.intermediate_size);
        }
        inline for (.{ "final_norm.weight", "mtp_fusion.enorm.weight", "mtp_fusion.hnorm.weight", "mtp_fusion.gate", "mtp_fusion.gate1", "mtp_fusion.gate2", "logit_correction.hidden_norm.weight", "logit_correction.embed_norm.weight" }) |name| try p.float(at ++ name, .{}, &.{wide});
        const low: u64 = if (p.format.wide) 128 else 64;
        try p.matrix(at ++ "mtp_fusion.eh_proj.weight", .{}, &.{ wide, 2 * wide });
        try p.matrix(at ++ "logit_correction.gate_proj.weight", .{}, &.{ wide, 2 * wide });
        try p.matrix(at ++ "logit_correction.up_proj.weight", .{}, &.{ wide, 2 * wide });
        try p.matrix(at ++ "logit_correction.down_proj.weight", .{}, &.{ low, wide });
        try p.matrix(at ++ "logit_correction.out_proj.weight", .{}, &.{ p.cfg.vocab_size, low });
        try p.float(at ++ "logit_correction.slot_scale", .{}, &.{d.block - 1});
        try p.float(at ++ "confidence_head.proj.weight", .{}, &.{ 1, wide + low });
        try p.float(at ++ "confidence_head.proj.bias", .{}, &.{1});
    }

    fn file(p: *Pack) ![]const u8 {
        const plain = try p.t.bytes();
        const part = p.part orelse return plain;
        const marks = try std.fmt.allocPrint(p.a, "\"__metadata__\":{{\"{s}\":\"{d}/{d}\",\"{s}\":\"{s}\"}},", .{ shard.TensorCut.part_key, part.rank, part.size, shard.TensorCut.cut_key, p.cut.items });
        var size: [8]u8 = undefined;
        std.mem.writeInt(u64, &size, std.mem.readInt(u64, plain[0..8], .little) + marks.len, .little);
        return std.mem.concat(p.a, u8, &.{ &size, "{", marks, plain[9..] });
    }
};

/// The pack, or the part of it one rank of a pair holds.
pub fn files(a: std.mem.Allocator, format: Format, part: ?shard.Shard) ![]const fx.File {
    const none: fx.MemDir = .{ .files = &.{} };
    const json = if (!format.wide) config_json else if (format.many) many_json else if (format.half) half_json else wide_json;
    var parsed: kit.abi.plugin.Parsed = .{};
    if (!config.parse(&none.packDir(), .of(json), .{}, null, true, &parsed).isOk()) return error.FixtureConfig;
    defer config.freeParsed(&parsed);
    const c = config.of(&parsed);
    const wide = c.hidden_size;
    var p: Pack = .{ .t = .init(a, 0), .a = a, .cfg = c, .format = format, .part = part };
    try p.float("model.embed_tokens.weight", .{}, &.{ c.vocab_size, wide });
    try p.float("model.norm.weight", .{}, &.{wide});
    try p.matrix("lm_head.weight", .{}, &.{ c.vocab_size, wide });
    try p.float("model.hc_head.hc_head_fn", .{}, &.{ c.hc_mult, c.hc_mult * wide });
    try p.float("model.hc_head.hc_head_base", .{}, &.{c.hc_mult});
    try p.float("model.hc_head.hc_head_scale", .{}, &.{1});
    for (0..c.num_hidden_layers) |i| {
        const at = "model.layers.{d}.";
        inline for (.{ "attn", "mlp" }) |half| {
            try p.float(at ++ "hc_" ++ half ++ "_layer.hc_pre.hc_fn", .{i}, &.{ 2 * c.hc_mult, c.hc_mult * wide });
            try p.float(at ++ "hc_" ++ half ++ "_layer.hc_pre.hc_base", .{i}, &.{2 * c.hc_mult});
            try p.float(at ++ "hc_" ++ half ++ "_layer.hc_pre.hc_scale", .{i}, &.{2});
        }
        try p.float(at ++ "input_layernorm.weight", .{i}, &.{wide});
        try p.float(at ++ "post_attention_layernorm.weight", .{i}, &.{wide});
        try p.attention(at ++ "self_attn.", i, i);
        if (c.indexed(i)) try p.indexer(i);
        if (std.mem.indexOfScalar(u32, c.engram_layer_ids, @intCast(i + 1)) != null) try p.engram(i);
        if (c.mlp_layer_types[i] == .dense) {
            try p.swiglu(at ++ "mlp.", .{i}, c.intermediate_size);
            try p.float(at ++ "mlp.post_fc2_norm.weight", .{i}, &.{wide});
            continue;
        }
        const n = c.n_routed_experts;
        const k = c.routed_expert_hidden_size;
        const inner = c.moe_intermediate_size;
        try p.float(at ++ "mlp.gate.weight", .{i}, &.{ n, wide });
        try p.float(at ++ "mlp.gate.e_score_correction_bias", .{i}, &.{n});
        try p.matrix(at ++ "mlp.routed_expert_down_proj.weight", .{i}, &.{ k, wide });
        try p.matrix(at ++ "mlp.routed_expert_up_proj.weight", .{i}, &.{ wide, k });
        try p.matrix(at ++ "mlp.experts.gate_up_proj", .{i}, &.{ n, 2 * inner, k });
        try p.matrix(at ++ "mlp.experts.down_proj", .{i}, &.{ n, k, inner });
        try p.swiglu(at ++ "mlp.shared_experts.", .{i}, inner);
        try p.float(at ++ "mlp.combine_output_norm.weight", .{i}, &.{wide});
    }
    if (!config.draftOn(&parsed)) return error.FixtureConfig;
    try p.drafter(config.drafter(&parsed).?);
    const kind = "{\"hy41_pack\":{\"kind\":\"lossless\",\"expert_bits\":12},";
    return a.dupe(fx.File, &.{
        .{ .name = "config.json", .bytes = if (format.lossless) try std.mem.concat(a, u8, &.{ kind, json[1..] }) else json },
        .{ .name = config.marker, .bytes = "{}\n" },
        .{ .name = "tokenizer.json", .bytes = try tokenizer.json(a, &.{}) },
        .{ .name = "tokenizer_config.json", .bytes =
        \\{"chat_template":"{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"}
        },
        .{ .name = "model.safetensors", .bytes = try p.file() },
    });
}

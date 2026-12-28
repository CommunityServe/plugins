//! The pack as one rank holds it, and the arrays the forward binds.
//!
//! A rank keeps half of every attention head group, dense layer, expert and vocabulary row. Everything the ranks must
//! agree on (norms, the low-rank projections, routers, indexers, the loop's gates) stays whole on each.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const Weights = kit.weights.resident.Weights;
const Config = @import("../config.zig").Config;
const Block = @import("../config.zig").Block;
const q4k = @import("q4k.zig");
const Graph = kit.mlx_ops.Graph;

const Array = mlx.mlx_array;
const log = std.log;

pub const Shard = struct { rank: u32 = 0, size: u32 = 1 };

/// A projection as stored: `[..., out, in]`, affine-quantized when `s` is set. A bank of experts may have its scales in
/// Q4_K blocks, `h`, in place of `s` and `b`.
pub const Linear = struct {
    w: Array = .{},
    s: Array = .{},
    b: Array = .{},
    h: Array = .{},
    bits: c_int = 0,
    group: c_int = 0,

    /// `x` `[..., in]` to `[..., out]`; with `back`, `x` `[..., out]` to `[..., in]`.
    fn product(l: *const Linear, g: *Graph, x: Array, back: bool) !Array {
        std.debug.assert(l.h.ctx == null);
        if (l.s.ctx == null) return g.matmul(x, if (back) l.w else try g.call(mlx.mlx_swapaxes, .{ l.w, -1, -2 }));
        return g.call(mlx.mlx_quantized_matmul, .{ x, l.w, l.s, l.b, !back, mlx.mlx_optional_int.some(l.group), mlx.mlx_optional_int.some(l.bits), "affine" });
    }

    pub fn forward(l: *const Linear, g: *Graph, x: Array) !Array {
        return l.product(g, x, false);
    }

    pub fn backward(l: *const Linear, g: *Graph, x: Array) !Array {
        return l.product(g, x, true);
    }

    /// `x` `[..., 1, in]` through the bank's matrices `picks` `[..., k]`.
    pub fn gather(l: *const Linear, g: *Graph, x: Array, picks: Array) !Array {
        if (l.h.ctx != null) {
            // MLX's product needs the scales spelled out: those of the picked matrices alone.
            const ids = try g.reshape(picks, &.{-1});
            const few = try (Linear{ .w = try g.take(l.w, ids, 0), .h = try g.take(l.h, ids, 0), .bits = l.bits, .group = l.group }).spelled(g, x);
            const n = mlx.mlx_array_size(ids);
            return few.gather(g, x, try g.reshape(try g.arange(0, @floatFromInt(n), 1, .uint32), mlx.getShape(picks)));
        }
        if (l.s.ctx == null) return g.call(mlx.mlx_gather_mm, .{ x, try g.call(mlx.mlx_swapaxes, .{ l.w, -1, -2 }), Array{}, picks, false });
        return g.call(mlx.mlx_gather_qmm, .{ x, l.w, l.s, l.b, Array{}, picks, true, mlx.mlx_optional_int.some(l.group), mlx.mlx_optional_int.some(l.bits), "affine", Array{}, false });
    }

    /// The bank with affine scales, as exact as `x` can use them.
    fn spelled(l: Linear, g: *Graph, x: Array) !Linear {
        const s, const b = try q4k.expand(g, l.h, kit.mlx_ops.dtype(x));
        return .{ .w = l.w, .s = s, .b = b, .bits = l.bits, .group = l.group };
    }

    pub fn blocks(l: *const Linear) q4k.Bank {
        return .{ .w = l.w, .h = l.h };
    }

    /// Row `map[i]` of `x` `[rows, 1, in]` through the bank's matrix `ids[i]`, `[picks, 1, out]`. `ids` is in order, so a
    /// matrix is read once for all its rows; unsorted, MLX reads it again for each.
    pub fn gatherSorted(l: *const Linear, g: *Graph, x: Array, map: ?Array, ids: Array) !Array {
        if (l.h.ctx != null) return try q4k.sorted(g, x, map, l.blocks(), null, ids) orelse (try l.spelled(g, x)).gatherSorted(g, x, map, ids);
        if (l.s.ctx != null) {
            const nax = kit.mlx_device.naxAvailable();
            const bits: u32 = @intCast(l.bits);
            const group: u32 = @intCast(l.group);
            const quick = kit.blocks.moe.gather_qmm_nax;
            const y = if (map) |m|
                try quick.sortedGatherMappedPrompt(x, m, l.w, l.s, l.b, ids, bits, group, false, nax, g.s)
            else
                try quick.sortedGatherPrompt(x, l.w, l.s, l.b, ids, bits, group, false, nax, g.s);
            if (y) |z| return g.adopt(z);
        }
        const rows = if (map) |m| try g.take(x, m, 0) else x;
        if (l.s.ctx == null) return g.call(mlx.mlx_gather_mm, .{ rows, try g.call(mlx.mlx_swapaxes, .{ l.w, -1, -2 }), Array{}, ids, true });
        return g.call(mlx.mlx_gather_qmm, .{ rows, l.w, l.s, l.b, Array{}, ids, true, mlx.mlx_optional_int.some(l.group), mlx.mlx_optional_int.some(l.bits), "affine", Array{}, true });
    }
};

/// `parts`, which read the same input, as one projection whose outputs follow each other. Null when they are not
/// stored alike.
fn joined(g: *Graph, parts: []const *const Linear) !?Linear {
    const first = parts[0];
    const like = [_][]const u8{ "w", "s", "b" };
    var y: Linear = .{ .bits = first.bits, .group = first.group };
    for (parts) |p| {
        if (p.bits != y.bits or p.group != y.group) return null;
        inline for (like) |f| {
            const a = @field(p, f);
            const b = @field(first, f);
            if ((a.ctx == null) != (b.ctx == null)) return null;
            if (a.ctx != null and mlx.mlx_array_dtype(a) != mlx.mlx_array_dtype(b)) return null;
        }
    }
    errdefer freeAll(&y);
    inline for (like) |f| if (@field(first, f).ctx != null) {
        var all: [3]Array = undefined;
        for (parts, all[0..parts.len]) |p, *x| x.* = @field(p, f);
        @field(y, f) = g.escape(try g.concat(all[0..parts.len], 0));
        try mlx.check(mlx.mlx_array_eval(@field(y, f)));
    };
    return y;
}

pub const Mlp = struct { gate: Linear = .{}, up: Linear = .{}, down: Linear = .{} };

pub const Indexer = struct { q: Linear = .{}, k: Linear = .{}, k_norm: Array = .{}, k_bias: Array = .{}, weights: Linear = .{} };

pub const Layer = struct {
    norm: Array = .{},
    q_a: Linear = .{},
    q_norm: Array = .{},
    q_b: Linear = .{},
    kv_a: Linear = .{},
    kv_norm: Array = .{},
    /// `q_a`, `kv_a` and a selecting layer's index key as one projection, when they are stored alike; those three are
    /// then empty.
    low: Linear = .{},
    /// Per head: the latent's expansion to keys `[heads, nope, latent]` and values `[heads, v_head, latent]`.
    k: Linear = .{},
    v: Linear = .{},
    o: Linear = .{},
    indexer: Indexer = .{},
    mlp_norm: Array = .{},
    /// The dense layer, or a routed layer's shared expert.
    mlp: Mlp = .{},
    router: Linear = .{},
    router_bias: Array = .{},
    experts: Mlp = .{},
};

pub const Gate = struct { w: Linear = .{}, bias: Array = .{} };

/// What the draft layer has beside a trunk layer's tensors: norms of the token and of the trunk's output it is paired
/// with, the projection of the two, and the norm of its own output.
pub const Draft = struct { token_norm: Array = .{}, output_norm: Array = .{}, pair: Linear = .{}, norm: Array = .{} };

/// A convolution over a block's rows: `[2, 2, hidden]` (before and after its sublayer; a row and the one before it), and
/// what a row's own values add to that.
pub const Conv = struct { base: Array = .{}, own: Linear = .{} };

pub const BlockLayer = struct {
    norm: Array = .{},
    q: Linear = .{},
    k: Linear = .{},
    v: Linear = .{},
    o: Linear = .{},
    q_norm: Array = .{},
    k_norm: Array = .{},
    conv: Conv = .{},
    mlp_norm: Array = .{},
    mlp: Mlp = .{},
    mlp_conv: Conv = .{},
};

/// The block drafter, whole on each rank.
pub const BlockDrafter = struct {
    /// The trunk's rows after each of its visits, side by side, to one row.
    context: Linear = .{},
    context_norm: Array = .{},
    layers: [Block.max_layers]BlockLayer = @splat(.{}),
    norm: Array = .{},
    /// How well an id follows another: `[vocab, rank]` of the one before and of the one after, and a row's own part.
    before: Array = .{},
    after: Array = .{},
    row: Linear = .{},
};

pub const Bound = struct {
    embed: Linear = .{},
    norm: Array = .{},
    head: Linear = .{},
    gates: [@import("../config.zig").max_cycles]Gate = @splat(.{}),
    /// The trunk's, then the draft layer where the pack has it.
    layers: []Layer = &.{},
    draft: Draft = .{},
    block: BlockDrafter = .{},

    /// Joins each layer's projections of the attention's input.
    pub fn join(b: *Bound, a: std.mem.Allocator, s: mlx.mlx_stream) !void {
        for (b.layers) |*l| {
            var g = Graph.init(a, s);
            defer g.deinit();
            const parts = [_]*Linear{ &l.q_a, &l.kv_a, &l.indexer.k };
            const n: usize = if (l.indexer.k.w.ctx != null) 3 else 2;
            l.low = try joined(&g, parts[0..n]) orelse continue;
            for (parts[0..n]) |p| freeAll(p);
        }
    }

    pub fn deinit(b: *Bound, a: std.mem.Allocator) void {
        freeAll(&b.embed);
        freeAll(&b.norm);
        freeAll(&b.head);
        freeAll(&b.gates);
        freeAll(&b.draft);
        freeAll(&b.block);
        for (b.layers) |*l| freeAll(l);
        a.free(b.layers);
        b.* = .{};
    }
};

/// Frees every array in `x`, a struct or array of them.
pub fn freeAll(x: anytype) void {
    const T = @typeInfo(@TypeOf(x)).pointer.child;
    if (T == Array) {
        if (x.ctx != null) _ = mlx.mlx_array_free(x.*);
        x.* = .{};
    } else switch (@typeInfo(T)) {
        .@"struct" => |s| inline for (s.field_names) |f| freeAll(&@field(x, f)),
        .array => for (x) |*e| freeAll(e),
        else => {},
    }
}

const Cut = enum {
    /// One matrix a head: whole heads.
    heads,
    /// Output rows.
    rows,
    /// Input columns.
    cols,

    fn axis(c: Cut, dims: usize) usize {
        return switch (c) {
            .heads => 0,
            .rows => dims - 2,
            .cols => dims - 1,
        };
    }
};

fn endsWithAny(name: []const u8, tails: []const []const u8) bool {
    for (tails) |t| if (std.mem.endsWith(u8, name, t)) return true;
    return false;
}

/// What the names of the block drafter's tensors begin with.
const block_prefix = "dflash.";

/// How the ranks share the tensor `name`; null when each holds it whole.
pub fn cutOf(name: []const u8) ?Cut {
    if (std.mem.startsWith(u8, name, block_prefix)) return null;
    const dot = std.mem.lastIndexOfScalar(u8, name, '.') orelse return null;
    const leaf = name[dot + 1 ..];
    if (!std.mem.eql(u8, leaf, "weight") and !std.mem.eql(u8, leaf, "scales") and !std.mem.eql(u8, leaf, "biases") and !std.mem.eql(u8, leaf, "q4k")) return null;
    const stem = name[0..dot];
    if (std.mem.endsWith(u8, stem, "lm_head")) return .rows;
    if (endsWithAny(stem, &.{ ".self_attn.k_proj", ".self_attn.v_proj" })) return .heads;
    if (endsWithAny(stem, &.{ ".self_attn.q_b_proj", ".gate_proj", ".up_proj" })) return .rows;
    return if (endsWithAny(stem, &.{ ".self_attn.o_proj", ".down_proj" })) .cols else null;
}

/// Whether `ranks` ranks can share the model: whole heads, and every width they share in equal parts. A quantized
/// tensor cut across its groups must also fall on a group's edge, which `cut` checks against the tensor.
pub fn splits(c: *const Config, ranks: u32) bool {
    for ([_]u32{ c.heads, c.vocab, c.dense, c.expert, c.shared }) |n| if (n % ranks != 0) return false;
    return true;
}

/// The layer a tensor belongs to; null for one outside the layers.
fn layerOf(name: []const u8) ?u32 {
    const at = std.mem.indexOf(u8, name, "layers.") orelse return null;
    const rest = name[at + "layers.".len ..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    return std.fmt.parseUnsigned(u32, rest[0..dot], 10) catch null;
}

/// Whether a text load reads `name`: not the image tower, and the layer after the trunk only for a load that drafts.
pub fn keeps(ctx: *const anyopaque, name: []const u8) bool {
    const c: *const Config = @ptrCast(@alignCast(ctx));
    if (std.mem.startsWith(u8, name, block_prefix)) return c.block != null;
    if (std.mem.endsWith(u8, name, ".q4k")) return c.blocks;
    // The blocks say what these two do. They are the trunk's; the draft layer has its own experts, in affine groups.
    if (c.blocks and (layerOf(name) orelse c.layers) < c.layers and std.mem.indexOf(u8, name, ".switch_mlp.") != null and
        endsWithAny(name, &.{ ".scales", ".biases" })) return false;
    if (std.mem.indexOf(u8, name, "vision") != null or std.mem.indexOf(u8, name, "visual") != null) return false;
    return (layerOf(name) orelse return true) < c.layers + @intFromBool(c.drafts);
}

/// The pack in `dir` as rank `sh` holds it, evaluated: a tensor still to be read behind a collective could deadlock.
/// The pack is whole, or already cut for this rank with the marks `mlx-serve dist-cut` leaves (`tools/from_gguf.py`).
pub fn rankWeights(io: std.Io, a: std.mem.Allocator, dir: []const u8, c: *const Config, sh: Shard) !Weights {
    var w = try kit.weights.load.loadWeightsOpt(io, a, dir, .{ .nocache = true, .shard_experts = sh.size > 1, .keep_key = .{ .ctx = c, .keep = &keeps } });
    errdefer w.deinit();
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var cuts: usize = 0;
    var it = w.map.iterator();
    while (it.next()) |kv| {
        if (w.tensor_parts.get(kv.key_ptr.*)) |part| {
            if (part.rank != sh.rank or part.size != sh.size) {
                log.warn("glm54_tp: this pack is the part of rank {d} of {d}; this Mac is rank {d} of {d}", .{ part.rank, part.size, sh.rank, sh.size });
                return error.DistTensorPartMismatch;
            }
        } else if (sh.size > 1) if (cutOf(kv.key_ptr.*)) |how| {
            const x = kv.value_ptr.*;
            const shape = mlx.getShape(x);
            if (shape.len < 2) return error.GlmWeightGeometry;
            const ax = how.axis(shape.len);
            const n: c_int = @intCast(sh.size);
            if (@rem(shape[ax], n) != 0) {
                log.err("glm54_tp: {d} ranks cannot share {s} evenly ({d} wide)", .{ sh.size, kv.key_ptr.*, shape[ax] });
                return error.DistShardUneven;
            }
            const part = @divExact(shape[ax], n);
            const lo = part * @as(c_int, @intCast(sh.rank));
            const own = try kit.bases.tp.sliceAxisMaterialized(x, ax, lo, lo + part, s);
            _ = mlx.mlx_array_free(x);
            kv.value_ptr.* = own;
            // The whole tensors would otherwise stay in MLX's pool, one of every shape.
            cuts += 1;
            if (cuts % 64 == 0) try mlx.check(mlx.mlx_clear_cache());
            continue;
        };
        try mlx.check(mlx.mlx_array_eval(kv.value_ptr.*));
    }
    return w;
}

const Binder = struct {
    w: *const Weights,
    /// What the conversion puts before the text model's names.
    prefix: []const u8,

    fn find(t: Binder, name: []const u8) ?Array {
        var buf: [256]u8 = undefined;
        return t.w.get(std.fmt.bufPrint(&buf, "{s}{s}", .{ t.prefix, name }) catch return null);
    }

    /// A new reference on `<base>.<leaf>`, which must have the shape `want`.
    fn plain(t: Binder, base: []const u8, leaf: []const u8, want: []const c_int) !Array {
        var buf: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ base, leaf });
        const x = t.find(name) orelse {
            log.err("glm54_tp: MISSING WEIGHT: {s}{s}", .{ t.prefix, name });
            return error.MissingWeight;
        };
        if (!std.mem.eql(c_int, mlx.getShape(x), want)) {
            log.err("glm54_tp: {s}{s} is {any}, not {any}", .{ t.prefix, name, mlx.getShape(x), want });
            return error.GlmWeightGeometry;
        }
        var r = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&r, x));
        return r;
    }

    /// The projection `base` of shape `want` `[..., out, in]`, plain or quantized at whatever bits and group its own
    /// tensors have.
    fn linear(t: Binder, base: []const u8, want: []const u32) !Linear {
        var shape: [3]c_int = undefined;
        for (want, shape[0..want.len]) |n, *d| d.* = @intCast(n);
        const sh = shape[0..want.len];
        const in = sh[sh.len - 1];
        var buf: [256]u8 = undefined;
        // Only the experts' launches read these.
        if (sh.len == 3 and t.find(try std.fmt.bufPrint(&buf, "{s}.q4k", .{base})) != null) {
            if (@rem(in, q4k.block) != 0) {
                log.err("glm54_tp: {s}{s} is cut across a block of scales", .{ t.prefix, base });
                return error.GlmWeightGeometry;
            }
            var l: Linear = .{ .bits = 4, .group = q4k.group };
            errdefer freeAll(&l);
            sh[sh.len - 1] = @divExact(in, 8);
            l.w = try t.plain(base, "weight", sh);
            sh[sh.len - 1] = @divExact(in, q4k.block / 4);
            l.h = try t.plain(base, "q4k", sh);
            if (mlx.mlx_array_dtype(l.w) != .uint32 or mlx.mlx_array_dtype(l.h) != .uint32) return error.GlmWeightGeometry;
            return l;
        }
        const scales = t.find(try std.fmt.bufPrint(&buf, "{s}.scales", .{base})) orelse return .{ .w = try t.plain(base, "weight", sh) };
        const stored = t.find(try std.fmt.bufPrint(&buf, "{s}.weight", .{base})) orelse return error.MissingWeight;
        const kinds = mlx.mlx_array_dtype(stored) == .uint32 and mlx.getShape(stored).len == sh.len and mlx.getShape(scales).len == sh.len;
        const groups = if (kinds) mlx.getShape(scales)[sh.len - 1] else 0;
        const words = if (kinds) mlx.getShape(stored)[sh.len - 1] else 0;
        if (groups <= 0 or words <= 0 or words > in or @rem(in, groups) != 0 or @rem(words * 32, in) != 0 or
            std.mem.indexOfScalar(c_int, &.{ 2, 3, 4, 5, 6, 8 }, @divExact(words * 32, in)) == null)
        {
            log.err("glm54_tp: {s}{s} is cut across a quantization group, or is not {d} wide", .{ t.prefix, base, in });
            return error.GlmWeightGeometry;
        }
        var l: Linear = .{ .bits = @divExact(words * 32, in), .group = @divExact(in, groups) };
        errdefer freeAll(&l);
        sh[sh.len - 1] = words;
        l.w = try t.plain(base, "weight", sh);
        sh[sh.len - 1] = groups;
        l.s = try t.plain(base, "scales", sh);
        l.b = try t.plain(base, "biases", sh);
        return l;
    }

    fn mlp(t: Binder, out: *Mlp, base: []const u8, bank: []const u32, hidden: u32, width: u32) !void {
        var buf: [256]u8 = undefined;
        var shape: [3]u32 = undefined;
        @memcpy(shape[0..bank.len], bank);
        const dims = shape[bank.len..][0..2];
        dims.* = .{ width, hidden };
        const sh = shape[0 .. bank.len + 2];
        out.gate = try t.linear(try std.fmt.bufPrint(&buf, "{s}.gate_proj", .{base}), sh);
        out.up = try t.linear(try std.fmt.bufPrint(&buf, "{s}.up_proj", .{base}), sh);
        dims.* = .{ hidden, width };
        out.down = try t.linear(try std.fmt.bufPrint(&buf, "{s}.down_proj", .{base}), sh);
        if ((out.gate.h.ctx != null) != (out.up.h.ctx != null) or (out.gate.h.ctx != null) != (out.down.h.ctx != null)) {
            log.err("glm54_tp: {s}{s} has blocks of scales for some of its three banks only", .{ t.prefix, base });
            return error.GlmWeightGeometry;
        }
    }
};

/// Binds the block drafter `c` describes. What was bound before an error is in `out`.
pub fn bindBlock(w: *const Weights, out: *BlockDrafter, c: *const Config) !void {
    const d = &(c.block orelse return);
    const t: Binder = .{ .w = w, .prefix = block_prefix };
    const h = c.hidden;
    const H: c_int = @intCast(h);
    const head: c_int = @intCast(d.head);
    const wide = d.heads * d.head;
    const few = d.rowWidth();
    out.context = try t.linear("fc", &.{ h, d.tap_count * h });
    out.context_norm = try t.plain("hidden_norm", "weight", &.{H});
    out.norm = try t.plain("norm", "weight", &.{H});
    const ids = [_]c_int{ @intCast(c.vocab), @intCast(d.rank) };
    out.before = try t.plain("candidate_selector", "predecessor_codebook", &ids);
    out.after = try t.plain("candidate_selector", "successor_codebook", &ids);
    out.row = try t.linear("candidate_selector.hidden_projection", &.{ d.rank, h });
    for (out.layers[0..d.layers], 0..) |*l, i| {
        var buf: [96]u8 = undefined;
        const at = struct {
            fn name(b: *[96]u8, layer: usize, tail: []const u8) ![]const u8 {
                return std.fmt.bufPrint(b, "layers.{d}.{s}", .{ layer, tail });
            }
        }.name;
        l.norm = try t.plain(try at(&buf, i, "input_layernorm"), "weight", &.{H});
        l.mlp_norm = try t.plain(try at(&buf, i, "post_attention_layernorm"), "weight", &.{H});
        l.q = try t.linear(try at(&buf, i, "self_attn.q_proj"), &.{ wide, h });
        l.k = try t.linear(try at(&buf, i, "self_attn.k_proj"), &.{ few, h });
        l.v = try t.linear(try at(&buf, i, "self_attn.v_proj"), &.{ few, h });
        l.o = try t.linear(try at(&buf, i, "self_attn.o_proj"), &.{ h, wide });
        l.q_norm = try t.plain(try at(&buf, i, "self_attn.q_norm"), "weight", &.{head});
        l.k_norm = try t.plain(try at(&buf, i, "self_attn.k_norm"), "weight", &.{head});
        try t.mlp(&l.mlp, try at(&buf, i, "mlp"), &.{}, h, d.dense);
        for ([_]*Conv{ &l.conv, &l.mlp_conv }, [_][]const u8{ "attention_conv", "mlp_conv" }) |v, name| {
            var tail: [48]u8 = undefined;
            v.base = try t.plain(try at(&buf, i, name), "base_kernel", &.{ 2, 2, H });
            v.own = try t.linear(try at(&buf, i, try std.fmt.bufPrint(&tail, "{s}.kernel_projection", .{name})), &.{ 4 * (h / d.group), h });
        }
    }
}

/// Binds what `rankWeights` read for one of `ranks` ranks, each tensor at the shape config.json gives it.
pub fn bind(a: std.mem.Allocator, w: *const Weights, c: *const Config, ranks: u32) !Bound {
    var b: Bound = .{};
    errdefer b.deinit(a);
    const t: Binder = .{ .w = w, .prefix = if (w.get("language_model.model.embed_tokens.weight") != null) "language_model." else "" };
    const h = c.hidden;
    const H: c_int = @intCast(h);
    const heads = c.heads / ranks;
    b.embed = try t.linear("model.embed_tokens", &.{ c.vocab, h });
    b.norm = try t.plain("model.norm", "weight", &.{H});
    b.head = try t.linear("lm_head", &.{ c.vocab / ranks, h });
    for (b.gates[0..c.cycles], 0..) |*gate, i| {
        var buf: [64]u8 = undefined;
        const base = try std.fmt.bufPrint(&buf, "model.loop_damp_gates.{d}", .{i});
        gate.w = try t.linear(base, &.{ 1, h });
        gate.bias = try t.plain(base, "bias", &.{1});
    }
    try bindBlock(w, &b.block, c);
    b.layers = try a.alloc(Layer, c.layers + @intFromBool(c.drafts));
    @memset(b.layers, .{});
    for (b.layers, 0..) |*l, i| {
        var names: [16][96]u8 = undefined;
        var used: usize = 0;
        const at = struct {
            fn name(bufs: *[16][96]u8, n: *usize, layer: usize, tail: []const u8) ![]const u8 {
                defer n.* += 1;
                return std.fmt.bufPrint(&bufs[n.*], "model.layers.{d}.{s}", .{ layer, tail });
            }
        }.name;
        l.norm = try t.plain(try at(&names, &used, i, "input_layernorm"), "weight", &.{H});
        l.mlp_norm = try t.plain(try at(&names, &used, i, "post_attention_layernorm"), "weight", &.{H});
        l.q_a = try t.linear(try at(&names, &used, i, "self_attn.q_a_proj"), &.{ c.q_lora, h });
        l.q_norm = try t.plain(try at(&names, &used, i, "self_attn.q_a_layernorm"), "weight", &.{@intCast(c.q_lora)});
        l.q_b = try t.linear(try at(&names, &used, i, "self_attn.q_b_proj"), &.{ heads * (c.nope + c.rope), c.q_lora });
        l.kv_a = try t.linear(try at(&names, &used, i, "self_attn.kv_a_proj_with_mqa"), &.{ c.latent + c.rope, h });
        l.kv_norm = try t.plain(try at(&names, &used, i, "self_attn.kv_a_layernorm"), "weight", &.{@intCast(c.latent)});
        l.k = try t.linear(try at(&names, &used, i, "self_attn.k_proj"), &.{ heads, c.nope, c.latent });
        l.v = try t.linear(try at(&names, &used, i, "self_attn.v_proj"), &.{ heads, c.v_head, c.latent });
        l.o = try t.linear(try at(&names, &used, i, "self_attn.o_proj"), &.{ h, heads * c.v_head });
        if (c.selects[i]) {
            used = 0;
            const x = &l.indexer;
            x.q = try t.linear(try at(&names, &used, i, "self_attn.indexer.wq_b"), &.{ c.index_heads * c.index_dim, c.q_lora });
            x.k = try t.linear(try at(&names, &used, i, "self_attn.indexer.wk"), &.{ c.index_dim, h });
            const norm = try at(&names, &used, i, "self_attn.indexer.k_norm");
            x.k_norm = try t.plain(norm, "weight", &.{@intCast(c.index_dim)});
            x.k_bias = try t.plain(norm, "bias", &.{@intCast(c.index_dim)});
            x.weights = try t.linear(try at(&names, &used, i, "self_attn.indexer.weights_proj"), &.{ c.index_heads, h });
        }
        used = 0;
        if (i < c.first_routed) {
            try t.mlp(&l.mlp, try at(&names, &used, i, "mlp"), &.{}, h, c.dense / ranks);
            continue;
        }
        try t.mlp(&l.mlp, try at(&names, &used, i, "mlp.shared_experts"), &.{}, h, c.shared / ranks);
        try t.mlp(&l.experts, try at(&names, &used, i, "mlp.switch_mlp"), &.{c.experts}, h, c.expert / ranks);
        const gate = try at(&names, &used, i, "mlp.gate");
        l.router = try t.linear(gate, &.{ c.experts, h });
        l.router_bias = try t.plain(gate, "e_score_correction_bias", &.{@intCast(c.experts)});
        if (i < c.layers) continue;
        used = 0;
        b.draft.token_norm = try t.plain(try at(&names, &used, i, "enorm"), "weight", &.{H});
        b.draft.output_norm = try t.plain(try at(&names, &used, i, "hnorm"), "weight", &.{H});
        b.draft.pair = try t.linear(try at(&names, &used, i, "eh_proj"), &.{ h, 2 * h });
        b.draft.norm = try t.plain(try at(&names, &used, i, "shared_head.norm"), "weight", &.{H});
    }
    return b;
}

/// An entry of a safetensors header's `__metadata__`.
fn mark(header: std.json.Value, key: []const u8) ?[]const u8 {
    const meta = header.object.get("__metadata__") orelse return null;
    if (meta != .object) return null;
    const v = meta.object.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

/// The bytes one of `ranks` ranks holds of the pack in `dir`, from its headers alone.
pub fn residentBytes(io: std.Io, gpa: std.mem.Allocator, dir: []const u8, c: *const Config, ranks: u32) !u64 {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var total: u64 = 0;
    // The loader reads the shards the pack's index names, when it has one.
    var named = kit.weights.resident.indexShardSet(io, d);
    defer if (named) |*set| kit.weights.resident.freeShardSet(set);
    var files = d.iterate();
    while (try files.next(io)) |entry| {
        if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        if (named) |set| if (!set.contains(entry.name)) continue;
        var f = try d.openFile(io, entry.name, .{});
        defer f.close(io);
        var buf: [8192]u8 = undefined;
        var r = f.reader(io, &buf);
        const len = try r.interface.takeInt(u64, .little);
        if (len > 100_000_000) return error.InvalidSafetensors;
        const doc = try std.json.parseFromSliceLeaky(std.json.Value, a, try r.interface.readAllocAll(a, @intCast(len)), .{});
        if (doc != .object) return error.InvalidSafetensors;
        // What the file names as cut is one rank's part already.
        const TensorCut = kit.weights.shard.TensorCut;
        const marks = [_]?[]const u8{ mark(doc, TensorCut.part_key), mark(doc, TensorCut.cut_key) };
        const cut = try TensorCut.parse(a, marks[0], marks[1]);
        if (cut.part) |part| if (part.size != ranks) return error.DistTensorPartMismatch;
        var it = doc.object.iterator();
        while (it.next()) |kv| {
            if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__") or !keeps(c, kv.key_ptr.*)) continue;
            if (kv.value_ptr.* != .object) return error.InvalidSafetensors;
            const at = kv.value_ptr.object.get("data_offsets") orelse return error.InvalidSafetensors;
            if (at != .array or at.array.items.len != 2) return error.InvalidSafetensors;
            const lo, const hi = .{ at.array.items[0], at.array.items[1] };
            if (lo != .integer or hi != .integer or lo.integer < 0 or hi.integer < lo.integer) return error.InvalidSafetensors;
            const bytes: u64 = @intCast(hi.integer - lo.integer);
            total += if (cutOf(kv.key_ptr.*) != null and !cut.names.contains(kv.key_ptr.*)) bytes / ranks else bytes;
        }
    }
    return total;
}

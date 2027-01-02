//! A rank's weights bound into the kit's KDA-hybrid trunk (`trunk.Model`), whose embedding, head, norms and KDA layers
//! this plugin runs. The kit's own `trunk.load` and `Model.deinit` are not called: both can open and close an expert
//! stream, which would tie this plugin to a read pool it never uses.
//! copied_from: mlx-serve src/sdk/bases/kda_hybrid/trunk.zig at 70727897 (trimmed).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const Weights = kit.weights.resident.Weights;
const trunk = kit.bases.kda_hybrid.trunk;
const Bank = kit.bases.blocks.moe.Bank;
const Config = @import("../config.zig").Config;
const fp8 = @import("fp8/fp8_dynamic.zig");
const Draft = @import("glm/draft.zig").Draft;

const Array = mlx.mlx_array;
const Linear = trunk.Linear;
const gpa = std.heap.c_allocator;

/// Takes tensors out of the map by name. What a layer keeps goes to the model (`own`); the rest goes with the graph, so
/// no source outlives the layer made from it.
const Loader = struct {
    w: *Weights,
    c: *const Config,
    owned: *std.ArrayList(Array),
    g: Graph,
    /// The map's names before `layers.`.
    root: []const u8,
    /// Takes each routed layer's router as stored, `[experts, H]`.
    routers: []Array,

    fn own(l: *Loader, x: Array) !Array {
        try l.owned.ensureUnusedCapacity(gpa, 1);
        const kept = l.g.escape(x);
        l.owned.appendAssumeCapacity(kept);
        return kept;
    }

    fn take(l: *Loader, comptime name: []const u8, args: anytype) !Array {
        var buf: [256]u8 = undefined;
        const key = try std.fmt.bufPrint(&buf, name, args);
        const kv = l.w.map.fetchRemove(key) orelse {
            kit.log.err("MISSING WEIGHT: {s}\n", .{key});
            return error.MissingWeight;
        };
        l.w.allocator.free(kv.key);
        return l.g.adopt(kv.value);
    }

    /// `name` as stored, kept.
    fn tensor(l: *Loader, comptime name: []const u8, args: anytype) !Array {
        return l.own(try l.take(name, args));
    }

    /// An F32 copy of `x`.
    fn f32Of(l: *Loader, x: Array) !Array {
        return l.own(try l.g.contiguous(try l.g.astype(x, .float32)));
    }

    fn turned(l: *Loader, x: Array) !Array {
        return l.g.transpose(x, &.{ 1, 0 });
    }

    /// A BF16 projection stored `[out, in]`, as the `[in, out]` view a plain matmul reads.
    fn dense(l: *Loader, comptime name: []const u8, args: anytype) !Linear {
        return .{ .w = try l.own(try l.turned(try l.take(name ++ ".weight", args))) };
    }

    /// FP8 codes with their grid, dense or a bank. One off the 128 x 128 grid is refused before a kernel meets it.
    fn scaled(l: *Loader, comptime name: []const u8, args: anytype) !fp8.Weight {
        const x: fp8.Weight = .{ .codes = try l.tensor(name ++ ".weight", args), .grid = try l.tensor(name ++ ".weight_scale_inv", args) };
        if (!fp8.claims(x.codes, x.grid)) return error.InvalidFp8Grid;
        return x;
    }

    fn linear(l: *Loader, comptime name: []const u8, args: anytype) !Linear {
        const x = try l.scaled(name, args);
        return .{ .w = x.codes, .s = x.grid };
    }

    fn bank(l: *Loader, comptime name: []const u8, args: anytype) !Bank {
        const x = try l.scaled(name, args);
        return .{ .w = x.codes, .s = x.grid, .qp = .{ .bits = 8, .group_size = 128, .mode = .affine } };
    }

    fn mhc(l: *Loader, i: usize, comptime which: []const u8) !trunk.Mhc {
        const at = "{s}.layers.{d}.hc_" ++ which ++ "_";
        return .{
            .fn_rows = try l.f32Of(try l.take(at ++ "fn", .{ l.root, i })),
            .base = try l.f32Of(try l.take(at ++ "base", .{ l.root, i })),
            .scale = try l.f32Of(try l.take(at ++ "scale", .{ l.root, i })),
        };
    }

    fn kda(l: *Loader, i: usize) !trunk.Kda {
        const at = "{s}.layers.{d}.self_attn.";
        const g = &l.g;
        var proj: [3]Array = undefined;
        var conv: [3]Array = undefined;
        inline for (.{ "q", "k", "v" }, 0..) |p, n| {
            proj[n] = try l.take(at ++ p ++ "_proj.weight", .{ l.root, i });
            conv[n] = try l.take(at ++ p ++ "_conv1d.weight", .{ l.root, i });
        }
        const heads: c_int = @intCast(l.c.linear_num_value_heads);
        const width: c_int = @intCast(l.c.linear_key_head_dim);
        // One decay a head, read per key channel by the composed gate and per head by the fused one.
        const decay = try l.take(at ++ "A_log", .{ l.root, i });
        const channels = try g.broadcast(try g.reshape(decay, &.{ heads, 1 }), &.{ heads, width });
        const bias = try l.tensor(at ++ "dt_bias", .{ l.root, i });
        return .{
            .qkv = .{ .w = try l.own(try l.turned(try g.concat(&proj, 0))) },
            // The release stores the depthwise conv `[C, 1, K]`; MLX's conv1d reads `[C, K, 1]`.
            .conv_w = try l.own(try g.contiguous(try g.transpose(try g.concat(&conv, 0), &.{ 0, 2, 1 }))),
            .A_log = try l.own(try g.contiguous(try g.reshape(channels, &.{heads * width}))),
            .a_log_h = try l.f32Of(decay),
            .dt_bias = bias,
            .dt_f32 = try l.f32Of(bias),
            .norm_w = try l.tensor(at ++ "o_norm.weight", .{ l.root, i }),
            .z = try l.dense(at ++ "g_a_proj", .{ l.root, i }),
            .z2 = try l.dense(at ++ "g_b_proj", .{ l.root, i }),
            .a = try l.dense(at ++ "f_a_proj", .{ l.root, i }),
            .a2 = try l.dense(at ++ "f_b_proj", .{ l.root, i }),
            .b = try l.dense(at ++ "b_proj", .{ l.root, i }),
            .out = try l.dense(at ++ "o_proj", .{ l.root, i }),
        };
    }

    fn dsa(l: *Loader, i: usize) !trunk.Dsa {
        const at = "{s}.layers.{d}.self_attn.";
        const args = .{ l.root, i };
        return .{
            .q_a = try l.linear(at ++ "q_a_proj", args),
            .kv_a = try l.linear(at ++ "kv_a_proj_with_mqa", args),
            .q_a_norm = try l.tensor(at ++ "q_a_layernorm.weight", args),
            .kv_a_norm = try l.tensor(at ++ "kv_a_layernorm.weight", args),
            .q_b = try l.linear(at ++ "q_b_proj", args),
            .embed_q = .{ .w = try l.tensor(at ++ "embed_q.weight", args) },
            .unembed = .{ .w = try l.tensor(at ++ "unembed_out.weight", args) },
            .o = try l.linear(at ++ "o_proj", args),
            .idx_wq_b = try l.dense(at ++ "indexer.wq_b", args),
            .idx_wk = try l.dense(at ++ "indexer.wk", args),
            .idx_k_norm_w = try l.tensor(at ++ "indexer.k_norm.weight", args),
            .idx_k_norm_b = try l.tensor(at ++ "indexer.k_norm.bias", args),
            .idx_wproj = try l.dense(at ++ "indexer.weights_proj", args),
            .idx_gate_t = try l.f32Of(try l.turned(try l.take(at ++ "indexer.index_kpool_compress_gate", args))),
            .idx_ape = try l.f32Of(try l.take(at ++ "indexer.index_kpool_compress_ape", args)),
        };
    }

    fn routed(l: *Loader, i: usize) !@FieldType(@FieldType(trunk.Layer, "mlp"), "moe") {
        const at = "{s}.layers.{d}.mlp.";
        const args = .{ l.root, i };
        l.routers[i] = try l.tensor(at ++ "gate.weight", args);
        return .{
            // The router runs in F32 (`moe_router_dtype`).
            .router = .{ .w = try l.f32Of(try l.turned(l.routers[i])) },
            .route = .{ .sigmoid_bias = .{
                .expert_bias = try l.f32Of(try l.take(at ++ "gate.e_score_correction_bias", args)),
                .norm = true,
                .scale = l.c.router_scaling_factor,
            } },
            .gate = try l.bank(at ++ "experts.gate_proj", args),
            .up = try l.bank(at ++ "experts.up_proj", args),
            .down = try l.bank(at ++ "experts.down_proj", args),
            .shared = .{
                .gate = try l.linear(at ++ "shared_experts.gate_proj", args),
                .up = try l.linear(at ++ "shared_experts.up_proj", args),
                .down = try l.linear(at ++ "shared_experts.down_proj", args),
            },
            .top_k = @intCast(l.c.num_experts_per_tok),
            .experts = @intCast(l.c.num_experts),
        };
    }

    /// Trunk layer `i`, or the draft layer past them: sparse attention on a plain residual stream.
    fn layer(l: *Loader, i: usize) !trunk.Layer {
        const args = .{ l.root, i };
        const drafts = i == l.c.num_hidden_layers;
        return .{
            .input_norm = try l.tensor("{s}.layers.{d}.input_layernorm.weight", args),
            .post_norm = try l.tensor("{s}.layers.{d}.post_attention_layernorm.weight", args),
            .attn_hc = if (drafts) null else try l.mhc(i, "attn"),
            .ffn_hc = if (drafts) null else try l.mhc(i, "ffn"),
            .mixer = if (!drafts and l.c.isLinearLayer(@intCast(i))) .{ .kda = try l.kda(i) } else .{ .dsa = try l.dsa(i) },
            .mlp = if (i >= l.c.first_k_dense_replace) .{ .moe = try l.routed(i) } else .{ .dense = .{
                .gate = try l.linear("{s}.layers.{d}.mlp.gate_proj", args),
                .up = try l.linear("{s}.layers.{d}.mlp.up_proj", args),
                .down = try l.linear("{s}.layers.{d}.mlp.down_proj", args),
            } },
        };
    }

    /// The draft layer, with its own 4-bit copy of the vocabulary rows `head`.
    fn draft(l: *Loader, head: Array) !Draft {
        const at = "{s}.layers.{d}.";
        const i = l.c.num_hidden_layers;
        const args = .{ l.root, i };
        const g = &l.g;
        var parts = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(parts);
        try mlx.check(mlx.mlx_quantize(&parts, head, .some(Draft.group), .some(Draft.bits), "affine", .{}, g.s));
        var small: [3]Array = undefined;
        for (&small, 0..) |*a, n| a.* = try l.own(try g.call(mlx.mlx_vector_array_get, .{ parts, n }));
        return .{
            .enorm = try l.tensor(at ++ "enorm.weight", args),
            .hnorm = try l.tensor(at ++ "hnorm.weight", args),
            .norm = try l.tensor(at ++ "shared_head.norm.weight", args),
            .eh_proj = try l.dense(at ++ "eh_proj", args),
            .layer = try l.layer(i),
            .head = small,
        };
    }

    /// Reads what the model took since `from`, then lets the sources go.
    fn settle(l: *Loader, from: usize) !void {
        const made = l.owned.items[from..];
        const vec = mlx.mlx_vector_array_new_data(made.ptr, made.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_eval(vec));
        const s = l.g.s;
        l.g.deinit();
        l.g = .init(gpa, s);
    }
};

/// The trunk over `w` (`load.rankWeights`' map, whose tensors it takes) at a rank's config `c`, which must outlive it. The
/// model owns what it leaves in `routers`, one slot a layer, and in `draft`, which a load that drafts passes.
pub fn bind(c: *const Config, w: *Weights, routers: []Array, draft: ?*Draft, s: mlx.mlx_stream) !*trunk.Model {
    const table = ".embed_tokens.weight";
    var it = w.map.keyIterator();
    const embed = while (it.next()) |k| {
        if (std.mem.endsWith(u8, k.*, table)) break k.*;
    } else {
        kit.log.err("MISSING WEIGHT: embed_tokens.weight\n", .{});
        return error.MissingWeight;
    };
    const root = try gpa.dupe(u8, embed[0 .. embed.len - table.len]);
    defer gpa.free(root);

    const m = try gpa.create(trunk.Model);
    m.* = .{ .c = c, .s = s, .caps = .{}, .embed = .{}, .head = .{}, .final_norm = .{} };
    errdefer free(m);
    var l: Loader = .{ .w = w, .c = c, .owned = &m.owned, .g = .init(gpa, s), .root = root, .routers = routers };
    defer l.g.deinit();
    m.embed = .{ .w = try l.tensor("{s}" ++ table, .{root}) };
    m.final_norm = try l.tensor("{s}.norm.weight", .{root});
    m.head = .{ .w = try l.tensor("lm_head.weight", .{}) };
    try l.settle(0);
    m.layers = try gpa.alloc(trunk.Layer, c.num_hidden_layers);
    for (m.layers, 0..) |*layer, i| {
        const from = m.owned.items.len;
        layer.* = try l.layer(i);
        try l.settle(from);
    }
    if (draft) |d| {
        const from = m.owned.items.len;
        d.* = try l.draft(m.head.w);
        try l.settle(from);
    }
    return m;
}

/// Frees a trunk `bind` made, with the constants its KDA layers built on first use.
pub fn free(m: *trunk.Model) void {
    for ([_]Array{ m.kda.q_scale, m.kda.k_scale, m.kda.ones, m.kda.eps }) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    for (m.owned.items) |a| _ = mlx.mlx_array_free(a);
    m.owned.deinit(gpa);
    gpa.free(m.layers);
    gpa.destroy(m);
}

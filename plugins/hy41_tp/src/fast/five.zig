//! A layer's first two products, q_a's and kv_a's, beside the launch that makes their input, for one row.
//!
//! `hc.enter` gives `x = x_norm xinv sum_i p_i (h_i + g_i yinv y_norm y)`, with `p`, `yinv` and `xinv` numbers. So a product of `x` is
//! `xinv (sum_i p_i W(x_norm h_i) + yinv sum_i p_i g_i W(x_norm y_norm y))`: five rows, all there when the link's sum lands. `enter` launches the
//! products of the five beside its own launch, which gives the numbers too, or in it where that waits for the sum itself; `query` and `cacheRow`
//! begin with the sum. `x` stays for the layer's other readers. Rounds otherwise than the products of `x`: that is rounded to BF16, the five rows
//! are not.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const hc = @import("hc.zig");
const attn = @import("attn.zig");

const Array = l.Array;
const Graph = l.Graph;

/// How the products are cut: the outputs of a simdgroup, and the simdgroups of a threadgroup. Any that divide 576 and 1,024 give the same words.
pub const Cut = struct { outputs: c_int, simdgroups: c_int };
pub const cut: Cut = .{ .outputs = 2, .simdgroups = 4 };

/// What a layer reads before its attention, and the weights of the four launches.
pub const Call = struct {
    x: hc.Streams,
    site: *const hc.Site,
    q_a: l.Packed,
    /// BF16.
    q_norm: Array,
    q_b: l.Packed,
    kv_a: l.Packed,
    kv_norm: Array,
    angles: Array,
    eps: hc.Eps,
};

pub const First = struct {
    a: hc.Entered,
    /// F32 `[5, outputs]`.
    q: Array,
    kv: Array,
    /// F32 `[8]`: `p`, `yinv sum_i p_i g_i`, `xinv`, `yinv`, 0.
    coeff: Array,
};

/// The three steps. A test without a GPU puts MLX's operations in their place, or an `enter` that declines.
pub const Steps = struct {
    /// Null where the layer is not served: then none of it is launched.
    enter: *const fn (*Graph, *const Call) anyerror!?First,
    /// q_b's product of the normed query, BF16 `[1, H * 256]`.
    query: *const fn (*Graph, *const Call, *const First) anyerror!Array,
    /// The row the KV keeps, BF16 `[1, 576]`.
    cacheRow: *const fn (*Graph, *const Call, *const First) anyerror!Array,
};
pub const kernels: Steps = .{ .enter = &enter, .query = &query, .cacheRow = &cacheRow };
pub var steps: Steps = kernels;

pub const Refusal = enum { no_gpu, no_matrix_unit, rows, streams, formats };

/// Asks for all four launches at once: a layer begins so whole or not at all.
pub fn refusal(s: kit.mlx_ops.Stream, c: *const Call) ?Refusal {
    const sh = kit.mlx_ops.shape(c.x.h);
    if (sh.len != 3 or sh[0] != 1) return .rows;
    if (hc.refusal(s, c.x, c.site)) |why| if (why != .no_gpu) return .streams;
    const d = sh[2];
    const k = attn.normedWidth(c.q_norm, c.q_b) orelse return .formats;
    if (kit.mlx_ops.shape(c.site.mixes)[0] != 2 * hc.mult or !c.q_a.supports(k, d) or !c.kv_a.supports(attn.row_width, d)) return .formats;
    // The launch that waits reads both projections with one loader.
    if (c.x.waits and (c.q_a.scales.ctx == null) != (c.kv_a.scales.ctx == null)) return .formats;
    if (c.x.waits and (@rem(k, hc.product_outputs) != 0 or @rem(attn.row_width, hc.product_outputs) != 0)) return .formats;
    if (!l.is(c.kv_norm, .float32, &.{attn.latent}) or !l.is(c.angles, .float32, &.{ 1, attn.rotary })) return .formats;
    if (!kit.mlx.metalKernelsAvailable() or !kit.mlx.streamIsGpu(s)) return .no_gpu;
    // `attn.normedProduct` takes the row only there, and the rest of the attention.
    return if (l.ready(s)) null else .no_matrix_unit;
}

const product_spec = l.Kernel{
    .name = "hy41tp_five",
    .inputs = &.{ "stream_in", "y", "y_norm", "x_norm", "w", "s", "b" },
    .outputs = &.{"out"},
    .body = @embedFile("kernels/five.metal"),
};
pub var product_kernel = product_spec;
var product_bf = l.Projection.init(product_spec, 4);

/// The matrix `w` `[n, D]` times the five rows, F32 `[5, n]`.
pub fn product(g: *Graph, x: hc.Streams, x_norm: Array, w: l.Packed, by: Cut) !Array {
    const n = kit.mlx_ops.shape(w.w)[0];
    std.debug.assert(@rem(n, by.outputs * by.simdgroups) == 0);
    const out = try product_bf.run(g, &product_kernel, &.{ x.h, x.y, x.norm, x_norm, w.w, w.scales, w.biases }, .{ .grid = .{ @divExact(n, by.outputs) * 32, 1, 1 }, .group = 32 * by.simdgroups }, &.{
        .{ "N", n }, .{ "D", kit.mlx_ops.shape(x_norm)[0] }, .{ "OUTS", by.outputs }, .{ "SGS", by.simdgroups },
    }, 1, .{.{ &.{ 5, n }, .float32 }});
    return out[0];
}

fn enter(g: *Graph, c: *const Call) !?First {
    if (refusal(g.s, c) != null) return null;
    if (c.x.waits) {
        const a, const coeff, const rows = try hc.enterWithProducts(g, c.x, c.site, c.eps, c.q_a, c.kv_a);
        return .{ .a = a, .coeff = coeff, .q = rows[0], .kv = rows[1] };
    }
    const a, const coeff = try hc.enterFive(g, c.x, c.site, c.eps);
    return .{ .a = a, .coeff = coeff, .q = try product(g, c.x, c.site.norm, c.q_a, cut), .kv = try product(g, c.x, c.site.norm, c.kv_a, cut) };
}

const join = @embedFile("kernels/five_join.metal");
const exact = "#pragma METAL fp contract(off)\n";

const query_inputs = [_][*:0]const u8{ "pieces", "coeff", "norm", "w", "s", "b", "eps" };
// The sum is F32, so nothing is rounded between it and the product.
const query_text = exact ++ join ++ l.edited(l.edited(@embedFile("kernels/q_norm_b.metal"), exact, ""), "float(bfloat(float(norm[k + i]) * float(bfloat(float(x[k + i]) * inv))))", "float(norm[k + i]) * (x[k + i] * inv)");

const query_spec = l.Kernel{
    .name = "hy41tp_five_q_norm_b",
    .inputs = &query_inputs,
    .outputs = &.{"out"},
    .body = query_text,
};
pub var query_kernel = query_spec;
var query_bf = l.Projection.init(query_spec, 3);

/// The same launch by groups of 256 threads: a simdgroup makes one of the norm's sums, not all of them, and a quarter of the groups read the five
/// pieces. Same words.
const query_wide_spec = l.Kernel{
    .name = "hy41tp_five_q_norm_b_wide",
    .inputs = &query_inputs,
    .outputs = &.{"out"},
    .body = body: {
        @setEvalBranchQuota(100_000);
        const at = std.mem.indexOf(u8, query_text, "const float inv =").?;
        break :body exact ++ @embedFile("kernels/five_wide.metal") ++ l.edited(query_text[at..], "const int row = (int(threadgroup_position_in_grid.x) * 2 + int(simdgroup_index_in_threadgroup)) * 4;\n", "");
    },
};
pub var query_wide_kernel = query_wide_spec;
var query_wide_bf = l.Projection.init(query_wide_spec, 3);

/// Off where a load could not make `query_wide_kernel`: then `query_kernel` serves.
pub var query_wide_ready = true;

fn wide(n: c_int, k: c_int) bool {
    return k == 1024 and @rem(n, 32) == 0;
}

/// The loader can also warm makeRow with plain BF16 weights.
pub const makes_bf16 = true;

/// Has Metal compile `query_wide_kernel`, on a layer's own matrix: one first launched in a reply would stop it. How many it made.
pub fn makeRow(g: *Graph, q_norm: Array, q_b: l.Packed) !usize {
    const k = attn.normedWidth(q_norm, q_b) orelse return 0;
    const n = kit.mlx_ops.shape(q_b.w)[0];
    if (!wide(n, k)) return 0;
    try kit.mlx_ops.eval(try queryBy(g, &.{ try g.zeros(&.{ 5, k }, .float32), try g.zeros(&.{8}, .float32), q_norm, q_b.w, q_b.scales, q_b.biases, try g.fromSlice(f32, &.{1e-6}, &.{1}) }, n, k, true));
    return 1;
}

fn query(g: *Graph, c: *const Call, f: *const First) !Array {
    const n = kit.mlx_ops.shape(c.q_b.w)[0];
    const k = kit.mlx_ops.shape(f.q)[1];
    return queryBy(g, &.{ f.q, f.coeff, c.q_norm, c.q_b.w, c.q_b.scales, c.q_b.biases, try g.fromSlice(f32, &.{c.eps.norm}, &.{1}) }, n, k, query_wide_ready and wide(n, k));
}

fn queryBy(g: *Graph, args: *const [query_inputs.len]Array, n: c_int, k: c_int, widely: bool) !Array {
    const outs = .{.{ &.{ 1, n }, .bfloat16 }};
    if (widely) return (try query_wide_bf.run(g, &query_wide_kernel, args, .{ .grid = .{ n * 8, 1, 1 }, .group = 256 }, &.{ .{ "K", k }, .{ "N", k } }, 1, outs))[0];
    return (try query_bf.run(g, &query_kernel, args, .{ .grid = .{ n * 8, 1, 1 }, .group = 64 }, &.{ .{ "K", k }, .{ "N", k }, .{ "JOINERS", 64 } }, 1, outs))[0];
}

pub var cache_kernel: l.Kernel = .{
    .name = "hy41tp_five_kv_row",
    .inputs = &.{ "pieces", "coeff", "w", "rot", "eps" },
    .outputs = &.{"out"},
    .body = join ++ l.edited(@embedFile("kernels/kv_row_one.metal"), "float2(((const device bfloat2*)x)[tid])", "((const threadgroup float2*)x)[tid]"),
};

fn cacheRow(g: *Graph, c: *const Call, f: *const First) !Array {
    const out = try l.launch(g, &cache_kernel, &.{ f.kv, f.coeff, c.kv_norm, c.angles, try g.fromSlice(f32, &.{c.eps.norm}, &.{1}) }, .{ .grid = .{ 256, 1, 1 }, .group = 256 }, &.{ .{ "N", attn.row_width }, .{ "JOINERS", 256 } }, 1, .{.{ &.{ 1, attn.row_width }, .bfloat16 }});
    return out[0];
}

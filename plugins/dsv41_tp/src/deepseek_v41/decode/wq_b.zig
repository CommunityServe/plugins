//! q_norm, then wq_b (and the indexer's) with the rope tails, the window row and the attention split.
//! copied_from: mlx-serve src/plugins/deepseek_v41/decode/wq_b.zig at 60ae12c3 (trimmed).

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const kernelSource = @import("../../kernel_text.zig").source;
const system = @import("mlx_serve").system;
const dsv41 = @import("../deepseek_v41.zig");
const decode = @import("decode.zig");
const narrow = @import("../narrow.zig");

const A = mlx.mlx_array;

pub const SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_wq_b.metal");
pub const HEADER = dsv41.FP8_HEADER ++ kernelSource("plugins/deepseek_v41/kernels/dec_wq_b_header.metal");
pub const INS = [_][*:0]const u8{ "qa", "qn", "w_q", "s_q", "w_i", "s_i", "kv", "kvn", "periods", "periods_i", "pos", "z", "eps" };
pub const OUTS = [_][*:0]const u8{ "q", "q_idx", "kv_row", "pre", "post", "comb" };

/// The query latent's width and the kv row's.
const K = 1280;
const KV = 512;

pub fn build() !mlx.mlx_fast_metal_kernel {
    return dsv41.buildKernel("dsv41tp_dec_wq_b", &INS, &OUTS, SOURCE, HEADER);
}

pub const Out = struct { q: A, q_idx: ?A, kv_row: A, sa: dsv41.Split };

/// Simdgroups a threadgroup holds, and the threadgroups that walk the units: two a GPU core (one where the GPU's
/// cores are unknown).
const SGS = 8;

pub fn groups() usize {
    const cores = system.gpuCoreCount();
    return if (cores > 0) 2 * cores else 160;
}

/// The threadgroups of a step of `rows`: twice as many, of half the outputs each, for a row alone and where `narrow.query` says so.
fn stepGroups(lone: bool, rows: usize) usize {
    return if ((lone and rows == 1) or narrow.query(rows)) 2 * groups() else groups();
}

test "dsv41_tp wq_b: only a row alone, and two and three with the setting on, are dealt to twice the threadgroups" {
    const t = std.testing;
    try t.expectEqual(2 * groups(), stepGroups(true, 1));
    try t.expectEqual(groups(), stepGroups(false, 1));
    for (2..9) |rows| try t.expectEqual(groups(), stepGroups(true, rows));
    defer narrow.set(false);
    narrow.set(true);
    for (1..9) |rows| try t.expectEqual(if (rows == 2 or rows == 3) 2 * groups() else groups(), stepGroups(false, rows));
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn dim(x: A, axis: usize) usize {
    return @intCast(mlx.getShape(x)[axis]);
}

fn mxfp8Rows(l: dsv41.Lin, n: usize) bool {
    if (l.qp.mode != .mxfp8 or l.qp.bits != 8 or l.qp.group_size != 32) return false;
    if (mlx.mlx_array_dtype(l.w) != .uint32 or mlx.mlx_array_dtype(l.s) != .uint8) return false;
    const ws = mlx.getShape(l.w);
    const ss = mlx.getShape(l.s);
    return ws.len == 2 and ss.len == 2 and ws[0] == n and ss[0] == n and ws[1] * 4 == K and ss[1] * 32 == K;
}

/// Rows at positions `pos` (int32 `[rows]`, `rowsAt` for one state's run; a batch's states each at their own): `qa`
/// and `kv` `[rows, K]`, `[rows, 512]` bf16 (the `q_kv` GEMV's), `z` `[rows, 24]` f32 (this stage's hc mixes). Null where the shape or the
/// weights' format is not served.
pub fn run(sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, kern: mlx.mlx_fast_metal_kernel, ly: *const dsv41.Layer, qa: A, kv: A, z: A, pos: A) !?Out {
    return launch(sc, m, kern, ly, qa, kv, z, pos, stepGroups(sc.lone, dim(qa, 0)));
}

/// The positions p0 .. p0 + rows of one state's rows, from the host (no launch).
pub fn rowsAt(sc: *dsv41.Scope, p0: usize, rows: usize) !A {
    var v: [decode.max_rows]i32 = undefined;
    for (v[0..rows], 0..) |*o, r| o.* = @intCast(p0 + r);
    return sc.ints(v[0..rows], &.{ci(rows)});
}

/// `run` with `g` threadgroups walking the units.
pub fn launch(sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, kern: mlx.mlx_fast_metal_kernel, ly: *const dsv41.Layer, qa: A, kv: A, z: A, pos: A, g: usize) !?Out {
    const c = &m.cfg;
    if (m.act != .bfloat16) return null;
    const rows = dim(qa, 0);
    const heads = c.num_attention_heads;
    const hd = c.head_dim;
    const hc = c.dsv4_hc_mult;
    if (rows < 1 or dim(qa, 1) != K or hd != KV or c.dsv4_rope_head_dim != 64 or hc != 4) return null;
    if (mlx.getShape(pos).len != 1 or dim(pos, 0) != rows or mlx.mlx_array_dtype(pos) != .int32) return null;
    if (c.dsv4_q_lora_rank != K or !mxfp8Rows(ly.wq_b, heads * hd)) return null;
    const idx_n = if (ly.idx != null) c.dsv4_index_n_heads * c.dsv4_index_head_dim else 0;
    if (ly.idx) |iw| if (c.dsv4_index_head_dim != 128 or idx_n % 32 != 0 or !mxfp8Rows(iw.wq_b, idx_n)) return null;
    const tile = decode.Projection.init(rows, g, SGS * 32);
    if (heads * hd % (SGS * 2) != 0 or g < tile.rows + 1) return null;
    const iw_q = if (ly.idx) |iw| iw.wq_b else ly.wq_b;

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const act = mlx.mlx_array_dtype(qa);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rows), ci(heads), ci(hd) }, 3, act));
    if (ly.idx != null)
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rows), ci(c.dsv4_index_n_heads), ci(c.dsv4_index_head_dim) }, 3, .float32))
    else
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{1}, 1, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rows), KV }, 2, act));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rows), ci(hc) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rows), ci(hc) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rows), ci(hc), ci(hc) }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tile.grid[0], tile.grid[1], tile.grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(SGS * 32), 1, 1));
    inline for (.{
        .{ "R", tile.rows },
        .{ "SGS", SGS },
        .{ "G", g },
        .{ "NQ", heads * hd },
        .{ "NI", idx_n },
        .{ "HC", hc },
        .{ "ITERS", c.dsv4_hc_sinkhorn_iters },
        .{ "RD", c.dsv4_rope_head_dim },
    }) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "TILED", tile.tiled));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", act));
    const eps = try dsv41.hcEps(sc, m);
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ qa, ly.q_norm, ly.wq_b.w, ly.wq_b.s, iw_q.w, iw_q.s, kv, ly.kv_norm, ly.rope(m).fwd, m.rope_yarn.fwd, pos, z, eps }, INS.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var o: [OUTS.len]A = undefined;
    for (&o, 0..) |*a, k| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(a, ov, k));
        _ = try sc.keep(a.*);
    }
    return .{ .q = o[0], .q_idx = if (ly.idx != null) o[1] else null, .kv_row = o[2], .sa = .{ .pre = o[3], .post = o[4], .comb = o[5] } };
}

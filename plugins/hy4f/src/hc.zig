//! Hy4-flash's 4-stream hyper-connections (iHC) as Metal kernels: the fused path (`Model.hc_fused`). GLM-5-Next's mHC
//! kernels adapted to Hy4's form: 8 mixes a site (4 at `hc_head`); pre = sigmoid(mix * scale0 + base) + hc_eps; post =
//! hc_magnitude * sigmoid(mix * scale1 + base) + hc_eps; the comb is the identity (no Sinkhorn); f32 streams.
//! - More than `pre_max_rows` rows (a prompt chunk): `mixes` (the simdgroup-matrix kernel from `mixes_min_rows` rows,
//!   the runner's own op chain below), `collapse` (gates and the pre-weighted collapse, one launch), then after the
//!   sublayer and its post norm `expand` (one launch).
//! - Up to `pre_max_rows` rows (decode, a verify window): `pre`, the one launch between two sublayers; it rebuilds the
//!   stream from the previous sublayer's `Deferred` (h + post * y), makes the mixes and gates, collapses and applies the
//!   sublayer's input norm. `materialize` writes a `Deferred`'s stream where the forward needs it whole (an Engram
//!   layer, a dump).
//! Numerics: f32 throughout (the mixes on f32 simdgroup matrices or MLX's matmul, never TF32 in the kernels), each
//! kernel reducing in its own order: the result is the composed path's up to f32 rounding, not byte-identical.
//! copied_from: mlx-serve src/plugins/glm5_next/glm5_next.zig@c60de411: `mixes` (53-114), `collapse` (118-163),
//! `Deferred` / `Pre` / `hcRowsServes` / `hcKernel` / `hcPre` (195-368), `expand` (370-412). Edits: Graph-owned arrays
//! (`launch`); 8 mixes (MIX a template argument) and `hc_head`'s 4 (`head`); Hy4's gates in place of the Sinkhorn
//! (no comb output, no comb input to `expand` or the deferred stream); f32 streams (bf16/f16 only in GLM); the normed
//! output in the projections' dtype; the four constants in one `eps` input; the op chain below `mixes_min_rows` is
//! the runner's `hcMix`'s; the CUDA op fallbacks (`collapseOps`, `expandOps`) out (the plugin is Metal-only); the
//! planted faults (`fault`) for the tests.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const kernelSource = @import("kernels.zig").source;
const Hc = @import("model.zig").Hc;

const Array = ops.Array;
const Graph = ops.Graph;
const Dtype = ops.Dtype;
pub const Kernel = mlx.mlx_fast_metal_kernel;

pub const HC: c_int = 4;
/// A site's mixes: 4 pre, then 4 post.
pub const site_mix: c_int = 2 * HC;
/// `hc_head`'s: pre only.
pub const head_mix: c_int = HC;

/// The planted defects the GPU tests must catch: the kernels built with a mix count other than the site's (the post
/// gates then read the wrong mixes), hc_eps left out, a comb other than the identity (the uniform one), an Engram
/// layer handed the stale stream (the pending expand dropped). Never set outside the tests.
pub const Fault = enum { none, mix_count, no_eps, comb, stale_engram };
pub var fault: Fault = .none;

/// Whether a stored `hc_fn` `[mixes, 4 x hidden]` is Hy4's (8 mixes a site, 4 at the head): the fused path refuses
/// any other at load (GLM's 24-mix layout among them).
pub fn fnShapeOk(sh: []const c_int, hidden: c_int, head: bool) bool {
    return sh.len == 2 and sh[0] == (if (head) head_mix else site_mix) and sh[1] == HC * hidden;
}

/// The constants the kernels read, in the order of their `eps` input.
pub const Eps = struct { hc_rms: f32, norm: f32, hc: f32, magnitude: f32 };

fn epsArray(g: *Graph, e: Eps) !Array {
    const v = [4]f32{ e.hc_rms, e.norm, if (fault == .no_eps) 0 else e.hc, e.magnitude };
    return g.fromSlice(f32, &v, &.{4});
}

fn mixCount(head: bool) c_int {
    if (head) return head_mix;
    return if (fault == .mix_count) site_mix - 2 else site_mix;
}

fn comb() c_int {
    return @intFromBool(fault == .comb);
}

pub const Out = struct { shape: []const c_int, dt: Dtype };
pub const DtArg = struct { [*:0]const u8, Dtype };
pub const IntArg = struct { [*:0]const u8, c_int };

/// The Metal kernel in `slot`, compiled on first use (its inputs row-contiguous); the plugin's other kernels
/// (`small_gemv`) share it.
pub fn kernel(slot: *?Kernel, name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, src: [:0]const u8, header: [:0]const u8) !Kernel {
    if (slot.*) |k| return k;
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, src, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = k;
    return k;
}

/// One kernel launch; its outputs land in `res`, owned by `g`.
pub fn launch(g: *Graph, k: Kernel, ins: []const Array, outs: []const Out, grid: [3]c_int, tg: [3]c_int, dts: []const DtArg, ints: []const IntArg, res: []Array) !void {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for (outs) |o| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, o.shape.ptr, o.shape.len, o.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid[0], grid[1], grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg[0], tg[1], tg[2]));
    for (dts) |d| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, d[0], d[1]));
    for (ints) |d| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, d[0], d[1]));
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, g.s));
    for (res, 0..) |*r, i| {
        var a = mlx.mlx_array_new();
        mlx.check(mlx.mlx_vector_array_get(&a, ov, i)) catch |e| {
            _ = mlx.mlx_array_free(a);
            return e;
        };
        r.* = try g.adopt(a);
    }
}

const HEADER = kernelSource("hc_header.metal");
const HEAD_DEFINE = "#define HY4_HC_HEAD\n";

// ── prompt rows ──

/// `rms_norm(flatten(stream)) @ fn^T` per row straight from the f32 stream: 8 rows per threadgroup on simdgroup
/// matrices, SG simdgroups splitting K = HC * D, the RMS scale applied after the dot products.
const MIXES_SOURCE = kernelSource("mixes.metal");
const MIXES_SG: c_int = 8;
/// From this many rows a site's mixes run on the kernel (GLM's threshold: below it MLX's GEMV spreads `fn` better than
/// one threadgroup per 8 rows); the tests lower it.
pub var mixes_min_rows: c_int = 512;
var mixes_kernel: ?Kernel = null;

/// The runner's own mixes (`model.hcMix`'s op chain): `(flat @ fn_t) * rsqrt(mean(flat^2) + eps)`, f32 `[1, S, MIX]`.
fn mixesOps(g: *Graph, stream: Array, fn_t: Array, eps: f32) !Array {
    const sh = ops.shape(stream);
    const flat = try g.reshape(stream, &.{ sh[0], sh[1], HC * sh[3] });
    const r = try g.rsqrt(try g.addScalar(try g.mean(try g.square(flat), -1, true), eps));
    return g.mul(try g.matmul(flat, fn_t), r);
}

/// A site's (or the head's) mixes over the f32 stream `[1, S, HC, D]`, f32 `[1, S, MIX]`.
pub fn mixes(g: *Graph, stream: Array, hc: *const Hc, e: Eps, head: bool) !Array {
    const sh = ops.shape(stream);
    if (head or sh[0] * sh[1] < mixes_min_rows) return mixesOps(g, stream, hc.fn_t, e.hc_rms);
    if (sh.len != 4 or sh[2] != HC or ops.dtype(stream) != .float32 or @rem(HC * sh[3], 8 * MIXES_SG) != 0) return error.Hy4HcShape;
    const rows = sh[0] * sh[1];
    const k = try kernel(&mixes_kernel, "hy4_hc_mixes", &.{ "stream", "fn", "params", "eps" }, &.{"mixes"}, MIXES_SOURCE, "#include <metal_simdgroup_matrix>\n");
    const params = try g.adopt(mlx.mlx_array_new_int(rows));
    var out: [1]Array = undefined;
    try launch(g, k, &.{ stream, hc.fn_rows, params, try epsArray(g, e) }, &.{.{ .shape = &.{ sh[0], sh[1], site_mix }, .dt = .float32 }}, .{ @divTrunc(rows + 7, 8) * 32 * MIXES_SG, 1, 1 }, .{ 32 * MIXES_SG, 1, 1 }, &.{.{ "T", .float32 }}, &.{ .{ "HC", HC }, .{ "D", sh[3] }, .{ "SG", MIXES_SG }, .{ "MIX", site_mix } }, &out);
    return out[0];
}

const COLLAPSE_SOURCE = kernelSource("collapse.metal");
const COLLAPSE_HEAD_SOURCE = HEAD_DEFINE ++ COLLAPSE_SOURCE;
var collapse_kernel: ?Kernel = null;
var collapse_head_kernel: ?Kernel = null;

/// A collapse: the sublayer input `y` f32 `[1, S, D]` (before its norm) and the site's post gates f32 `[1, S, HC]`
/// (none at the head).
pub const Collapsed = struct { y: Array, post: Array = .{ .ctx = null } };

/// The gates from `mix` (`mixes`) and the pre-weighted collapse of the stream `[1, S, HC, D]`, one launch.
pub fn collapse(g: *Graph, stream: Array, mix: Array, hc: *const Hc, e: Eps, head: bool) !Collapsed {
    const sh = ops.shape(stream);
    if (sh.len != 4 or sh[2] != HC or @rem(sh[3], 4) != 0 or ops.dtype(stream) != .float32) return error.Hy4HcShape;
    const rows = sh[0] * sh[1];
    const ints = [_]IntArg{ .{ "HC", HC }, .{ "D", sh[3] }, .{ "MIX", mixCount(head) } };
    const dts = [_]DtArg{ .{ "T", .float32 }, .{ "U", .float32 } };
    const ins = [_]Array{ stream, mix, hc.scale, hc.base, try epsArray(g, e) };
    const y_sh = [_]c_int{ sh[0], sh[1], sh[3] };
    const post_sh = [_]c_int{ sh[0], sh[1], HC };
    const y_out: Out = .{ .shape = &y_sh, .dt = .float32 };
    if (head) {
        const k = try kernel(&collapse_head_kernel, "hy4_hc_head_collapse", &.{ "x_in", "mixes", "scale", "base", "eps" }, &.{"collapsed"}, COLLAPSE_HEAD_SOURCE, HEADER);
        var out: [1]Array = undefined;
        try launch(g, k, &ins, &.{y_out}, .{ rows * 256, 1, 1 }, .{ 256, 1, 1 }, &dts, &ints, &out);
        return .{ .y = out[0] };
    }
    const k = try kernel(&collapse_kernel, "hy4_hc_collapse", &.{ "x_in", "mixes", "scale", "base", "eps" }, &.{ "collapsed", "post" }, COLLAPSE_SOURCE, HEADER);
    var out: [2]Array = undefined;
    try launch(g, k, &ins, &.{ y_out, .{ .shape = &post_sh, .dt = .float32 } },.{ rows * 256, 1, 1 }, .{ 256, 1, 1 }, &dts, &ints, &out);
    return .{ .y = out[0], .post = out[1] };
}

const EXPAND_SOURCE = kernelSource("expand.metal");
var expand_kernel: ?Kernel = null;

/// The residual `stream_i + post_i * y` in f32 (`y` f32 `[1, S, D]`, the sublayer's output after its post norm): the
/// new stream `[1, S, HC, D]`.
pub fn expand(g: *Graph, stream: Array, post: Array, y: Array) !Array {
    const sh = ops.shape(stream);
    if (sh.len != 4 or sh[2] != HC or @rem(sh[3], 4) != 0 or ops.dtype(stream) != .float32 or ops.dtype(y) != .float32) return error.Hy4HcShape;
    const k = try kernel(&expand_kernel, "hy4_hc_expand", &.{ "x", "res", "post" }, &.{"out"}, EXPAND_SOURCE, "");
    var out: [1]Array = undefined;
    const d4 = @divTrunc(sh[3], 4);
    try launch(g, k, &.{ y, stream, post }, &.{.{ .shape = sh, .dt = .float32 }}, .{ d4, sh[0] * sh[1], 1 }, .{ @min(256, d4), 1, 1 }, &.{.{ "T", .float32 }}, &.{ .{ "HC", HC }, .{ "D", sh[3] }, .{ "COMB", comb() } }, &out);
    return out[0];
}

// ── up to `pre_max_rows` rows ──

// One token, after oMLX `decode_kernels.py` `hc_pre_fused` (Apache-2.0, see NOTICE): the only dispatch between two
// sublayers. HC_PRE_NT threadgroups each take a K-slice of all the mixes; the last to arrive on its row's word of the
// dispatch's zeroed counter reduces them, collapses and norms, then writes the post gates. The sublayer's expand is
// left to the next `pre`, which rebuilds each stream element from (y, post, h) as `expand` does.
const HC_PRE_TPG: c_int = 1024;
const HC_PRE_NT: c_int = 16;
/// Rows one `pre` dispatch takes (a verify window): one counter word each.
pub const pre_max_rows: c_int = 16;
/// Threads per threadgroup the GPU grants this kernel: Metal caps it per compiled kernel by register use, so the
/// first eval probes and halves.
var hc_pre_tpg: c_int = HC_PRE_TPG;
/// Per kernel: direct, deferred, head direct, head deferred.
var hc_pre_probed = [4]bool{ false, false, false, false };
const HC_PRE_BODY = kernelSource("hc_pre_body.metal");
const HC_DEFER_HVAL = "#define HVAL(k) hy4_hc_hval<T, HC, D, COMB>((k), y + row * D, post_in + row * HC, h_in + row * HC * D)\n";
const HC_PRE_SOURCE = kernelSource("hc_pre_direct_defines.metal") ++ HC_PRE_BODY;
// The rebuilt stream crosses threadgroups as 32-bit atomics (one f32 element each).
const HC_PRE_DEFER_SOURCE = HC_DEFER_HVAL ++ kernelSource("hc_pre_defer_defines.metal") ++ HC_PRE_BODY;
const HC_MATERIALIZE_SOURCE = HC_DEFER_HVAL ++ kernelSource("hc_materialize.metal");
var hc_pre_kernels = [4]?Kernel{ null, null, null, null };
var hc_materialize_kernel: ?Kernel = null;

/// A sublayer's expand not applied yet: the stream is `h + post * y`.
pub const Deferred = struct {
    /// f32 `[1, R, D]`: the sublayer's output after its post norm.
    y: Array,
    /// f32 `[1, R, HC]`: the sublayer's post gates.
    post: Array,
    /// f32 `[1, R, HC, D]`: the sublayer's input stream.
    h: Array,
};

/// The `[1, R, HC, D]` stream a `Deferred` stands for, as `expand` writes it.
pub fn materialize(g: *Graph, d: Deferred) !Array {
    const dd = ops.shape(d.y)[2];
    const rows = ops.shape(d.y)[1];
    const k = try kernel(&hc_materialize_kernel, "hy4_hc_materialize", &.{ "y", "post_in", "h_in" }, &.{"h"}, HC_MATERIALIZE_SOURCE, HEADER);
    var out: [1]Array = undefined;
    try launch(g, k, &.{ d.y, d.post, d.h }, &.{.{ .shape = &.{ 1, rows, HC, dd }, .dt = .float32 }}, .{ HC * dd, rows, 1 }, .{ @min(256, HC * dd), 1, 1 }, &.{.{ "T", .float32 }}, &.{ .{ "HC", HC }, .{ "D", dd }, .{ "COMB", comb() } }, &out);
    return out[0];
}

pub const Pre = struct {
    /// `[1, R, D]` the sublayer's normed input, in the dtype `pre` was asked for.
    normed: Array,
    /// f32 `[1, R, HC]` (none at the head).
    post: Array = .{ .ctx = null },
    /// f32 `[1, R, HC, D]`: the stream rebuilt from a `Deferred`, else the input stream.
    h: Array,
};

/// Whether `pre` serves an f32 stream `[1, R, HC, d]`.
pub fn rowsServe(s: ops.Stream, sh: []const c_int, dt: Dtype) bool {
    return mlx.streamIsGpu(s) and rowsShapeOk(sh, dt);
}

pub fn rowsShapeOk(sh: []const c_int, dt: Dtype) bool {
    return sh.len == 4 and sh[0] == 1 and sh[1] >= 1 and sh[1] <= pre_max_rows and sh[2] == HC and @rem(sh[3], 8) == 0 and
        @rem(HC * sh[3], HC_PRE_NT) == 0 and dt == .float32;
}

/// The normed sublayer input (by `nw`, in `out_dt`) and the gates of R rows, from their stream `x` `[1, R, HC, D]` or
/// from the previous sublayer's `Deferred` (then `Pre.h` is the rebuilt stream). `head`: `hc_head`, pre only, `nw` the
/// final norm. Callers check `rowsServe` first.
pub fn pre(g: *Graph, x: ?Array, deferred: ?Deferred, hc: *const Hc, nw: Array, out_dt: Dtype, e: Eps, head: bool) !Pre {
    const d = ops.shape(nw)[0];
    // Rows ride the grid's y: each has its own K-slices, counter word and gates.
    const rows: c_int = if (x) |xa| ops.shape(xa)[1] else ops.shape(deferred.?.y)[1];
    if (rows < 1 or rows > pre_max_rows) return error.Hy4HcShape;
    const mix = mixCount(head);
    const which: usize = @as(usize, @intFromBool(deferred != null)) + 2 * @as(usize, @intFromBool(head));
    const k = switch (which) {
        0 => try kernel(&hc_pre_kernels[0], "hy4_hc_pre", &.{ "x", "fn", "scale", "base", "nw", "eps", "counter" }, &.{ "normed", "post", "parts" }, HC_PRE_SOURCE, HEADER),
        1 => try kernel(&hc_pre_kernels[1], "hy4_hc_pre_defer", &.{ "y", "post_in", "h_in", "fn", "scale", "base", "nw", "eps", "counter" }, &.{ "normed", "post", "parts", "h" }, HC_PRE_DEFER_SOURCE, HEADER),
        2 => try kernel(&hc_pre_kernels[2], "hy4_hc_head_pre", &.{ "x", "fn", "scale", "base", "nw", "eps", "counter" }, &.{ "normed", "parts" }, HEAD_DEFINE ++ HC_PRE_SOURCE, HEADER),
        else => try kernel(&hc_pre_kernels[3], "hy4_hc_head_pre_defer", &.{ "y", "post_in", "h_in", "fn", "scale", "base", "nw", "eps", "counter" }, &.{ "normed", "parts", "h" }, HEAD_DEFINE ++ HC_PRE_DEFER_SOURCE, HEADER),
    };
    // Each dispatch its own counter, zeroed on the host (no dispatch): MLX never sees the kernel write it, so one
    // shared by two dispatches with no data path between them would mix their arrivals. One word per row; 8 or more
    // words also keep the input out of the read-only constant address space.
    const zero_words: [pre_max_rows]u32 = @splat(0);
    const counter = try g.fromSlice(u32, &zero_words, &.{pre_max_rows});
    const eps = try epsArray(g, e);
    var ins_buf: [9]Array = undefined;
    const ins: []const Array = if (deferred) |df| blk: {
        ins_buf = .{ df.y, df.post, df.h, hc.fn_rows, hc.scale, hc.base, nw, eps, counter };
        break :blk ins_buf[0..9];
    } else blk: {
        ins_buf[0..7].* = .{ x.?, hc.fn_rows, hc.scale, hc.base, nw, eps, counter };
        break :blk ins_buf[0..7];
    };
    const normed_sh = [_]c_int{ 1, rows, d };
    const post_sh = [_]c_int{ 1, rows, HC };
    const parts_sh = [_]c_int{ rows * HC_PRE_NT, mix + 1 };
    const h_sh = [_]c_int{ 1, rows, HC, d };
    while (true) {
        const tpg = hc_pre_tpg;
        var outs_buf: [4]Out = undefined;
        var n: usize = 0;
        outs_buf[n] = .{ .shape = &normed_sh, .dt = out_dt };
        n += 1;
        if (!head) {
            outs_buf[n] = .{ .shape = &post_sh, .dt = .float32 };
            n += 1;
        }
        outs_buf[n] = .{ .shape = &parts_sh, .dt = .float32 };
        n += 1;
        if (deferred != null) {
            outs_buf[n] = .{ .shape = &h_sh, .dt = .float32 };
            n += 1;
        }
        var res: [4]Array = undefined;
        try launch(g, k, ins, outs_buf[0..n], .{ tpg * HC_PRE_NT, rows, 1 }, .{ tpg, 1, 1 }, &.{ .{ "T", .float32 }, .{ "O", out_dt } }, &.{ .{ "HC", HC }, .{ "D", d }, .{ "NT", HC_PRE_NT }, .{ "TPG", tpg }, .{ "MIX", mix }, .{ "COMB", comb() } }, res[0..n]);
        var out: Pre = .{ .normed = res[0], .h = if (deferred != null) res[n - 1] else x.? };
        if (!head) out.post = res[1];
        const probed = &hc_pre_probed[which];
        if (probed.*) return out;
        // First launch: where Metal caps this kernel's threadgroup below `tpg`, halve and relaunch.
        mlx.check(mlx.mlx_array_eval(out.normed)) catch |err| {
            if (err != error.MlxError or tpg <= 256 or !mlx.takeErrorIf("Thread group size")) return err;
            hc_pre_tpg = @divTrunc(tpg, 2);
            kit.log.info("[hy4f] hc pre: {d} threads per threadgroup on this GPU\n", .{hc_pre_tpg});
            continue;
        };
        probed.* = true;
        return out;
    }
}

// ── one dispatch a site (`Model.hc_onepass`) ──

/// The rows a threadgroup tiles (the mixes' simdgroup-matrix rows); a prompt's simdgroups (mixes.metal's) and a
/// window's (more K-slices for the one threadgroup).
pub const onepass_tile: c_int = 8;
const ONEPASS_SG_PROMPT: c_int = 8;
const ONEPASS_SG_WINDOW: c_int = 16;
/// The widest window `onepass` takes in one threadgroup (a verify of 5 drafts and the bonus row); wider windows up to
/// `pre_max_rows` keep `pre`, prompt rows past it take the tiles.
pub const onepass_window_max: c_int = 6;
const ONEPASS_SOURCE = kernelSource("hc_onepass.metal");
const ONEPASS_DEFER = "#define HY4_ONEPASS_DEFER\n";
var onepass_kernels = [2]?Kernel{ null, null };
/// Launches since the process started (the proofs read them).
pub var onepass_runs: u64 = 0;

/// Whether `onepass` serves an f32 stream `[1, R, HC, d]`: a window of 1..`onepass_window_max` rows or a prompt of
/// more than `pre_max_rows`, at a width whose K-slices are whole tiles.
pub fn onepassServes(s: ops.Stream, sh: []const c_int, dt: Dtype) bool {
    if (!mlx.streamIsGpu(s) or sh.len != 4 or sh[0] != 1 or sh[2] != HC or dt != .float32) return false;
    const rows = sh[1];
    if (!((rows >= 1 and rows <= onepass_window_max) or rows > pre_max_rows)) return false;
    const sgs: c_int = if (rows <= onepass_window_max) ONEPASS_SG_WINDOW else ONEPASS_SG_PROMPT;
    return @rem(sh[3], 4) == 0 and @rem(HC * sh[3], 8 * sgs) == 0;
}

/// Whether the forward takes `onepass` (`Model.hc_onepass`): only where its words are the separate kernels' (`mixes`,
/// `collapse`, `expand`), prompt rows whose mixes run on their kernel (`mixes_min_rows` and up, past `pre_max_rows`).
/// Shorter prompts (MLX's matmul mixes) and the windows (`pre`) keep the separate path; the kernel serves windows
/// (`onepassServes`) but the forward does not send them.
pub fn onepassExact(s: ops.Stream, sh: []const c_int, dt: Dtype) bool {
    return sh.len == 4 and sh[1] > pre_max_rows and sh[0] * sh[1] >= mixes_min_rows and onepassServes(s, sh, dt);
}

/// A site's normed sublayer input (by `nw`, in `out_dt`) and post gates from its stream `x` `[1, R, HC, D]` or from the
/// previous sublayer's `Deferred` (then `Pre.h` is the rebuilt stream, written here), in one dispatch
/// (kernels/hc_onepass.metal): the expand, the mixes, the gates, the collapse and the input norm. Prompt rows: the
/// stream, mixes, gates and collapse are `expand`'s, `mixes`' (its kernel) and `collapse`'s words, the norm in MLX's
/// RMSNorm order. Callers check `onepassServes` first.
pub fn onepass(g: *Graph, x: ?Array, deferred: ?Deferred, hc: *const Hc, nw: Array, out_dt: Dtype, e: Eps) !Pre {
    const d = ops.shape(nw)[0];
    const rows: c_int = if (x) |xa| ops.shape(xa)[1] else ops.shape(deferred.?.y)[1];
    const window = rows <= onepass_window_max;
    if (rows < 1 or (!window and rows <= pre_max_rows)) return error.Hy4HcShape;
    const r: c_int = if (window) rows else onepass_tile;
    const sgs: c_int = if (window) ONEPASS_SG_WINDOW else ONEPASS_SG_PROMPT;
    if (@rem(d, 4) != 0 or @rem(HC * d, 8 * sgs) != 0) return error.Hy4HcShape;
    const k = if (deferred != null)
        try kernel(&onepass_kernels[1], "hy4_hc_onepass_defer", &.{ "y", "post_in", "h_in", "fn", "scale", "base", "nw", "eps", "params" }, &.{ "normed", "post", "h" }, ONEPASS_DEFER ++ ONEPASS_SOURCE, HEADER ++ "#include <metal_simdgroup_matrix>\n")
    else
        try kernel(&onepass_kernels[0], "hy4_hc_onepass", &.{ "x", "fn", "scale", "base", "nw", "eps", "params" }, &.{ "normed", "post" }, ONEPASS_SOURCE, HEADER ++ "#include <metal_simdgroup_matrix>\n");
    const params = try g.adopt(mlx.mlx_array_new_int(rows));
    const eps = try epsArray(g, e);
    var ins_buf: [9]Array = undefined;
    const ins: []const Array = if (deferred) |df| blk: {
        ins_buf = .{ df.y, df.post, df.h, hc.fn_rows, hc.scale, hc.base, nw, eps, params };
        break :blk ins_buf[0..9];
    } else blk: {
        ins_buf[0..7].* = .{ x.?, hc.fn_rows, hc.scale, hc.base, nw, eps, params };
        break :blk ins_buf[0..7];
    };
    const normed_sh = [_]c_int{ 1, rows, d };
    const post_sh = [_]c_int{ 1, rows, HC };
    const h_sh = [_]c_int{ 1, rows, HC, d };
    const outs_buf: [3]Out = .{ .{ .shape = &normed_sh, .dt = out_dt }, .{ .shape = &post_sh, .dt = .float32 }, .{ .shape = &h_sh, .dt = .float32 } };
    const n: usize = if (deferred != null) 3 else 2;
    var res: [3]Array = undefined;
    const tgs = @divTrunc(rows + onepass_tile - 1, onepass_tile);
    try launch(g, k, ins, outs_buf[0..n], .{ tgs * 32 * sgs, 1, 1 }, .{ 32 * sgs, 1, 1 }, &.{.{ "O", out_dt }}, &.{ .{ "HC", HC }, .{ "D", d }, .{ "SG", sgs }, .{ "MIX", site_mix }, .{ "R", r }, .{ "COMB", comb() } }, res[0..n]);
    onepass_runs += 1;
    return .{ .normed = res[0], .post = res[1], .h = if (deferred != null) res[2] else x.? };
}

// ── model-free checks ──

test "hy4f config hc: Hy4's mix counts pass and GLM's 24-mix layout is refused" {
    const t = std.testing;
    try t.expect(fnShapeOk(&.{ 8, 4 * 3072 }, 3072, false));
    try t.expect(fnShapeOk(&.{ 4, 4 * 3072 }, 3072, true));
    try t.expect(!fnShapeOk(&.{ 24, 4 * 3072 }, 3072, false)); // GLM-5's (2 + HC) * HC
    try t.expect(!fnShapeOk(&.{ 8, 4 * 3072 }, 3072, true));
    try t.expect(!fnShapeOk(&.{ 4, 4 * 3072 }, 3072, false));
    try t.expect(!fnShapeOk(&.{ 8, 3072 }, 3072, false));
}

test "hy4f config hc: the one-launch path takes 1 to 16 f32 rows of Hy4's width and the proofs' and nothing else" {
    const t = std.testing;
    for (1..17) |r| try t.expect(rowsShapeOk(&.{ 1, @intCast(r), 4, 3072 }, .float32));
    try t.expect(rowsShapeOk(&.{ 1, 3, 4, 32 }, .float32));
    try t.expect(!rowsShapeOk(&.{ 1, 17, 4, 3072 }, .float32));
    try t.expect(!rowsShapeOk(&.{ 1, 1, 4, 3072 }, .bfloat16));
    try t.expect(!rowsShapeOk(&.{ 2, 1, 4, 3072 }, .float32));
    try t.expect(!rowsShapeOk(&.{ 1, 1, 8, 3072 }, .float32));
    try t.expect(!rowsShapeOk(&.{ 1, 1, 4, 3076 }, .float32));
}

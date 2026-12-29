//! The attention input's collapse and norm, then q_kv, weights_proj, the compressor rows and the hc mixes.
//! One or two rows are the single-launch kernel (`dec_in_proj.metal`, `FUSE`: every threadgroup collapses the stream itself);
//! 3 or more rows run `dec_in_proj_stage.metal` first, so the stream is read once instead of once a threadgroup.
//! copied_from: mlx-serve src/plugins/deepseek_v41/decode/in_proj.zig at 60ae12c3 (trimmed).

const std = @import("std");
const kernelSource = @import("../../kernel_text.zig").source;
const device = @import("mlx_serve").mlx_device;
const mlx = @import("mlx_serve").mlx;
const mxfp8_qmv = @import("mlx_serve").blocks.qmm.mxfp8_qmv;
const kc = @import("mlx_serve").testing.kernel_contract;
const decode = @import("decode.zig");
const v41 = @import("../deepseek_v41.zig");

const A = mlx.mlx_array;

const MAIN_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_in_proj.metal");
pub const STAGE_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_in_proj_stage.metal");
/// bf16 pairs from a word, and the mxfp8 e4m3 pair decode.
pub const HEADER = mxfp8_qmv.HEADER ++ kernelSource("plugins/deepseek_v41/kernels/dec_in_proj_header.metal");
const MAIN_INS = [_][*:0]const u8{ "x", "cpre", "attn_w", "eps", "hin", "fn_w", "scale", "base", "wq", "wsc", "wp", "cw" };
const MAIN_OUTS = [_][*:0]const u8{ "h", "qa", "kv", "iw", "comp", "z" };
pub const STAGE_INS = [_][*:0]const u8{ "x", "cpre", "w", "eps" };
pub const STAGE_OUTS = [_][*:0]const u8{"h"};

/// The first Apple GPU family (M3) that runs its 640-thread groups at every row count: M1 and M2 cap a pipeline's
/// threads by its registers, and R = 6 with bf16 rows compiles for fewer.
const first_gen = 15;
/// The most rows whose stream every threadgroup re-reads and collapses: past two the re-reads cost more than the stage launch.
const fuse_rows = 2;
/// Output rows a threadgroup: q_kv's mxfp8 rows, and the bf16 rows of weights_proj and the compressor.
const rt = 4;
/// The stream's copies, and the hc mixes the layer makes (`(2 + hc) * hc`).
const hc = 4;
const n_mix = (2 + hc) * hc;

pub const Kernels = struct {
    main: mlx.mlx_fast_metal_kernel,
    stage: mlx.mlx_fast_metal_kernel,

    pub fn build() !Kernels {
        const main = try v41.buildKernel("dsv41tp_dec_in_proj", &MAIN_INS, &MAIN_OUTS, MAIN_SOURCE, HEADER);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(main);
        return .{ .main = main, .stage = try v41.buildKernel("dsv41tp_dec_in_proj_stage", &STAGE_INS, &STAGE_OUTS, STAGE_SOURCE, HEADER) };
    }

    pub fn deinit(k: Kernels) void {
        _ = mlx.mlx_fast_metal_kernel_free(k.main);
        _ = mlx.mlx_fast_metal_kernel_free(k.stage);
    }
};

/// What a launch computes: the rows, the hidden width, and which of the layer's projections ride along.
pub const Plan = struct {
    rows: usize,
    dim: usize,
    /// q_kv's rows (wq_a then wkv) and how many are wq_a's.
    nq: usize,
    qa: usize,
    /// weights_proj's rows, the compressor's rows (0: none), and whether the compressor pools in f32 (ratio 2).
    nw: usize = 0,
    nc: usize = 0,
    comp_f32: bool = false,
    /// The hc mixes: made with the rest, left to a launch of their own (`mixes`), or alone.
    mix: enum { with, without, only } = .with,
    /// Every threadgroup collapses the stream itself (up to `fuse_rows` rows); else `dec_in_proj_stage.metal` makes h first.
    fuse: bool = true,

    fn compDtype(p: Plan) mlx.mlx_dtype {
        return if (p.comp_f32) .float32 else .bfloat16;
    }

    fn threads(p: Plan) usize {
        return p.dim / 8;
    }

    /// q_kv, weights_proj and compressor threadgroups, then one per hc mix.
    fn groups(p: Plan) usize {
        return (p.nq + p.nw + p.nc) / rt + @as(usize, if (p.mix == .without) 0 else n_mix);
    }
};

/// Every array a launch reads (`wp`, `cw`: null where the layer has no such rows).
pub const Args = struct { x: A, cpre: A, attn_w: A, eps: A, fn_w: A, scale: A, base: A, wq: A, wsc: A, wp: ?A = null, cw: ?A = null };

pub const Out = struct {
    /// rms(collapse(x, cpre), attn_norm) `[R, D]`.
    h: A,
    /// q_kv's output split at wq_a's rows: `[R, 1280]` and `[R, 512]`.
    qa: A,
    kv: A,
    /// weights_proj `[R, 32]` bf16 and the compressor `[R, 2 * 512]` f32 (ratio 2) or `[R, 512]` bf16 (ratio 1), where the layer has them.
    iw: ?A,
    comp: ?A,
    /// This stage's mixes `[R, 24]` f32, the input of the hc split; one word nobody wrote where `Plan.mix` leaves them out.
    z: A,
};

fn dims(a: A) []const c_int {
    return mlx.getShape(a);
}

fn is(a: A, dt: mlx.mlx_dtype, shape: []const usize) bool {
    if (mlx.mlx_array_dtype(a) != dt) return false;
    const sh = dims(a);
    if (sh.len != shape.len) return false;
    for (sh, shape) |s, w| if (s < 0 or @as(usize, @intCast(s)) != w) return false;
    return true;
}

/// A dense bf16 `[rows, D]` linear's rows, or null.
fn bf16Rows(l: *const v41.Lin, d: usize) ?usize {
    if (l.s.ctx != null or mlx.mlx_array_dtype(l.w) != .bfloat16) return null;
    const sh = dims(l.w);
    if (sh.len != 2 or sh[1] != d or sh[0] <= 0 or @mod(sh[0], rt) != 0) return null;
    return @intCast(sh[0]);
}

/// The launch `ly` takes for the stream `x` `[R, hc, D]`, or null where the kernel does not serve it: another dtype,
/// width or row count, a q_kv, weights_proj or compressor in another format, a layer without q_kv.
pub fn plan(m: *const v41.Dsv41Model, ly: *const v41.Layer, x: A) ?Plan {
    const sh = dims(x);
    if (sh.len != 3 or mlx.mlx_array_dtype(x) != .bfloat16 or sh[0] < 1) return null;
    if (sh[1] != hc or sh[2] != m.cfg.hidden_size) return null;
    return planRows(m, ly, @intCast(sh[0]));
}

/// `plan` for `rows` rows of a bf16 stream of the model's width: what the layer's formats and the config allow.
pub fn planRows(m: *const v41.Dsv41Model, ly: *const v41.Layer, rows: usize) ?Plan {
    if (device.deviceGeneration().gen < first_gen) return null;
    const c = &m.cfg;
    const d: usize = c.hidden_size;
    if (rows < 1 or c.dsv4_hc_mult != hc or d % 256 != 0 or d > 8192) return null;
    const q = ly.q_kv orelse return null;
    if (q.qp.mode != .mxfp8 or q.qp.bits != 8 or q.qp.group_size != 32 or q.b.ctx != null) return null;
    const nq: usize = c.dsv4_q_lora_rank + c.head_dim;
    if (nq % rt != 0 or !is(q.w, .uint32, &.{ nq, d / 4 }) or !is(q.s, .uint8, &.{ nq, d / 32 })) return null;
    const f = ly.hc_attn;
    if (!is(f.fn_w, .float32, &.{ n_mix, hc * d }) or !is(f.scale, .float32, &.{n_mix}) or !is(f.base, .float32, &.{n_mix}) or !is(ly.attn_norm, .bfloat16, &.{d})) return null;
    var p: Plan = .{ .rows = rows, .dim = d, .nq = nq, .qa = c.dsv4_q_lora_rank, .fuse = rows <= fuse_rows };
    if (ly.idx) |*iw| p.nw = bf16Rows(&iw.weights_proj, d) orelse return null;
    if (ly.comp) |*cw| {
        p.nc = bf16Rows(&cw.wkv, d) orelse return null;
        p.comp_f32 = ly.ratio > 1;
    }
    return p;
}

/// `plan`'s arrays from the layer.
pub fn argsOf(ly: *const v41.Layer, x: A, cpre: A, eps: A) Args {
    const q = ly.q_kv.?;
    return .{
        .x = x,
        .cpre = cpre,
        .attn_w = ly.attn_norm,
        .eps = eps,
        .fn_w = ly.hc_attn.fn_w,
        .scale = ly.hc_attn.scale,
        .base = ly.hc_attn.base,
        .wq = q.w,
        .wsc = q.s,
        .wp = if (ly.idx) |iw| iw.weights_proj.w else null,
        .cw = if (ly.comp) |cw| cw.wkv.w else null,
    };
}

/// The attention input of `ly` for `x` `[R, hc, D]` and the previous mix `cpre`, or null (see `plan`). Without `mix` the mixes are left to `mixes`.
pub fn run(sc: *v41.Scope, k: *const Kernels, m: *const v41.Dsv41Model, ly: *const v41.Layer, x: A, cpre: A, mix: bool) !?Out {
    var p = plan(m, ly, x) orelse return null;
    if (!mix) p.mix = .without;
    return try launch(sc, k, p, argsOf(ly, x, cpre, try v41.hcEps(sc, m)));
}

fn keep(sc: *v41.Scope, a: A) !A {
    sc.items.append(sc.a, a) catch |e| {
        _ = mlx.mlx_array_free(a);
        return e;
    };
    return a;
}

fn output(sc: *v41.Scope, ov: mlx.mlx_vector_array, i: usize) !A {
    var o = mlx.mlx_array_new();
    mlx.check(mlx.mlx_vector_array_get(&o, ov, i)) catch |e| {
        _ = mlx.mlx_array_free(o);
        return e;
    };
    return keep(sc, o);
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

/// The main kernel's dispatch: its grid, its six outputs (one that a plan lacks is one element) and its template args.
fn launchGeometry(p: Plan) kc.metal.Geometry {
    const tile = decode.Projection.init(p.rows, p.groups(), p.threads());
    var g: kc.metal.Geometry = .{ .grid = tile.grid, .tg = .{ ci(p.threads()), 1, 1 } };
    const r = ci(p.rows);
    if (p.fuse) g.out(&.{ r, ci(p.dim) }, .bfloat16) else g.out(&.{1}, .bfloat16);
    g.out(&.{ r, @max(ci(p.qa), 1) }, .bfloat16);
    g.out(&.{ r, @max(ci(p.nq - p.qa), 1) }, .bfloat16);
    g.out(&.{ r, @max(ci(p.nw), 1) }, .bfloat16);
    g.out(&.{ r, @max(ci(p.nc), 1) }, p.compDtype());
    if (p.mix == .without) g.out(&.{1}, .float32) else g.out(&.{ r, n_mix }, .float32);
    inline for (.{ .{ "R", tile.rows }, .{ "RT", rt }, .{ "NQ", p.nq }, .{ "QA", p.qa }, .{ "NW", p.nw }, .{ "NC", p.nc }, .{ "D", p.dim } }) |t| g.int(t[0], t[1]);
    g.flag("FUSE", p.fuse);
    g.flag("TILED", tile.tiled);
    g.dtype("CT", p.compDtype());
    // The outputs the plan does not make are never written.
    g.unread = @as(u8, if (p.fuse) 0 else 1) | @as(u8, if (p.nw == 0) 8 else 0) | @as(u8, if (p.nc == 0) 16 else 0) | @as(u8, if (p.nq == 0) 6 else 0) | @as(u8, if (p.mix == .without) 32 else 0);
    return g;
}

/// The stage kernel's dispatch: a threadgroup a row.
fn stageGeometry(p: Plan) kc.metal.Geometry {
    var g: kc.metal.Geometry = .{ .grid = .{ ci(p.rows * p.threads()), 1, 1 }, .tg = .{ ci(p.threads()), 1, 1 } };
    g.out(&.{ ci(p.rows), ci(p.dim) }, .bfloat16);
    g.int("D", p.dim);
    return g;
}

fn configure(g: kc.metal.Geometry) !mlx.mlx_fast_metal_kernel_config {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for (g.outs[0..g.n_outs]) |o| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &o.shape, o.ndim, o.dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, g.grid[0], g.grid[1], g.grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, g.tg[0], g.tg[1], g.tg[2]));
    for (g.targs[0..g.n_targs]) |t| try mlx.check(switch (t.v) {
        .int => |v| mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t.name, v),
        .flag => |v| mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, t.name, v),
        .dtype => |v| mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, t.name, v),
    });
    return cfg;
}

/// Runs `kernel` on `ins` at `g`; the outputs, in the kernel's order, are kept by `sc`.
fn dispatch(sc: *v41.Scope, kernel: mlx.mlx_fast_metal_kernel, g: kc.metal.Geometry, ins: []const A, outs: []A) !void {
    const cfg = try configure(g);
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kernel, iv, cfg, sc.s));
    for (outs, 0..) |*o, i| o.* = try output(sc, ov, i);
}

/// The stage kernel: the normed collapse `[R, D]` of the stream, for the plans that do not collapse it in the main kernel.
fn stage(sc: *v41.Scope, k: *const Kernels, p: Plan, a: Args) !A {
    var o: [1]A = undefined;
    try dispatch(sc, k.stage, stageGeometry(p), &.{ a.x, a.cpre, a.attn_w, a.eps }, &o);
    return o[0];
}

/// The main kernel: `hin` the staged normed collapse (null where the plan collapses the stream itself).
fn project(sc: *v41.Scope, k: *const Kernels, p: Plan, a: Args, hin: ?A) !Out {
    std.debug.assert((hin == null) == p.fuse);
    var o: [6]A = undefined;
    // An input the launch does not read is the stream (bf16, like the rows it stands in for).
    try dispatch(sc, k.main, launchGeometry(p), &.{ a.x, a.cpre, a.attn_w, a.eps, hin orelse a.x, a.fn_w, a.scale, a.base, a.wq, a.wsc, a.wp orelse a.x, a.cw orelse a.x }, &o);
    return .{ .h = hin orelse o[0], .qa = o[1], .kv = o[2], .iw = if (p.nw > 0) o[3] else null, .comp = if (p.nc > 0) o[4] else null, .z = o[5] };
}

/// The mixes `[R, 24]` of `ly` for the stream `x` in a launch of their own: `run`'s text and threadgroups for them, so its words.
pub fn mixes(sc: *v41.Scope, k: *const Kernels, m: *const v41.Dsv41Model, ly: *const v41.Layer, x: A, cpre: A) !A {
    const all = plan(m, ly, x) orelse return error.Dsv41MixesDeclined;
    const p: Plan = .{ .rows = all.rows, .dim = all.dim, .nq = 0, .qa = 0, .mix = .only, .fuse = false };
    const a = argsOf(ly, x, cpre, try v41.hcEps(sc, m));
    var o: [6]A = undefined;
    try dispatch(sc, k.main, launchGeometry(p), &.{ x, cpre, a.attn_w, a.eps, x, a.fn_w, a.scale, a.base, a.wq, a.wsc, x, x }, &o);
    return o[5];
}

/// The launch itself: for `a`'s arrays, as `p` says.
pub fn launch(sc: *v41.Scope, k: *const Kernels, p: Plan, a: Args) !Out {
    return project(sc, k, p, a, if (p.fuse) null else try stage(sc, k, p, a));
}

test "dsv41_tp lone row: the first launch without its mixes and the mixes alone deal the same threadgroups" {
    const t = std.testing;
    var p: Plan = .{ .rows = 1, .dim = 5120, .nq = 1792, .qa = 1280 };
    const all = launchGeometry(p);
    p.mix = .without;
    const most = launchGeometry(p);
    const alone = launchGeometry(.{ .rows = 1, .dim = 5120, .nq = 0, .qa = 0, .mix = .only, .fuse = false });
    try t.expectEqual(472 * 640, all.grid[0]);
    try t.expectEqual(all.grid[0], most.grid[0] + alone.grid[0]);
    try t.expectEqual(24 * 640, alone.grid[0]);
    try t.expectEqual(@as(u8, 32), most.unread & 32);
    try t.expectEqual(@as(u8, 31), alone.unread);
}

test "projection grid keeps six rows of scratch and covers every grouped verify row" {
    const t = std.testing;
    for ([_]usize{ 1, 2, 6, 7, 12, 16, 64, 68, 256 }) |rows| {
        const p: Plan = .{ .rows = rows, .dim = 5120, .nq = 1792, .qa = 1280, .nw = 32, .nc = 1024, .comp_f32 = true, .fuse = rows <= fuse_rows };
        const g = launchGeometry(p);
        try t.expectEqual(ci(@min(rows, 6)), g.targs[0].v.int);
        if (rows <= 6) {
            try t.expectEqual(ci(p.groups() * p.threads()), g.grid[0]);
            try t.expectEqual(1, g.grid[1]);
        } else {
            try t.expectEqual(ci(((rows + 5) / 6) * p.threads()), g.grid[0]);
            try t.expectEqual(ci(p.groups()), g.grid[1]);
        }
        for (g.outs[1..g.n_outs]) |o| try t.expectEqual(ci(rows), o.shape[0]);
        if (!p.fuse) try t.expectEqual(ci(rows * p.threads()), stageGeometry(p).grid[0]);
    }
}

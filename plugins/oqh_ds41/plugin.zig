//! oqh_ds41: DeepSeek-V4.1-Flash oQh trellis v2 packs, as a quant plugin. mlx-serve's own deepseek_v41 serves
//! the pack; this plugin loads the trellis linears (`<base>.tq_words/.tq_rscale/.tq_isign/.tq_osign`) and the
//! routed expert stacks (`ffn.experts.gate_up_proj/down_proj`) and runs them through the trellis EXPAND +
//! UNROTATE kernels (vendored from oMLX, see NOTICE) into bf16 weights, cached for dense linears.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.quant;
const mlx = kit.mlx;
pub const config = @import("config.zig");

/// Shown at install and in Settings.
pub const version = "0.1.0";

pub const plugin = kit.sdk.Plugin{ .name = "oqh_ds41", .kind = .quant };

pub const table = abi.QuantTable{
    .name = abi.Str.of(plugin.name),
    .claims = &config.claims,
    .validate = &config.validate,
    .bill = &config.bill,
    .open = &open,
    .close = &close,
    .load_tensor = &loadTensor,
    .load_bank = &loadBank,
    .release = &release,
    .matmul = &matmul,
    .moe = &moe,
    .swiglu = &swiglu,
};

const Verdict = abi.Verdict;
const A = mlx.mlx_array;
const gpa = std.heap.c_allocator;

const missing = Verdict.refuse(.failed, "MissingWeight");
const incomplete = Verdict.refuse(.unsupported, "oqh_ds41: incomplete trellis tensor set (tq_words/tq_rscale/tq_isign/tq_osign)");
const bad_shape = Verdict.refuse(.unsupported, "oqh_ds41: trellis tensor shapes do not match the linear (words [N, K*W/256], rows and K multiples of 128)");

fn failed(e: anyerror) Verdict {
    return Verdict.named(.failed, @errorName(e));
}

fn arr(a: abi.Array) A {
    return .{ .ctx = a.ctx };
}
fn wrap(a: A) abi.Array {
    return .{ .ctx = a.ctx };
}
fn newArr() A {
    return mlx.mlx_array_new();
}
fn freeArr(a: A) void {
    if (a.ctx != null) _ = mlx.mlx_array_free(a);
}
fn chk(rc: c_int) !void {
    try mlx.check(rc);
}
fn share(a: A) !A {
    var h = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(h);
    try chk(mlx.mlx_array_set(&h, a));
    return h;
}
fn shapeOf(a: A) []const c_int {
    return mlx.getShape(a);
}
fn numelOf(a: A) usize {
    var n: usize = 1;
    for (shapeOf(a)) |d| n *= @intCast(d);
    return if (shapeOf(a).len == 0) 0 else n;
}
fn tensor(ctx: *const abi.LoadCtx, name: []const u8) A {
    return arr(ctx.source.tensor(name));
}
fn scalarF32(v: f32) A {
    return mlx.mlx_array_new_data(&[_]f32{v}, &[_]c_int{1}, 1, .float32);
}
fn astypeTo(a: A, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !A {
    var out = newArr();
    errdefer freeArr(out);
    try chk(mlx.mlx_astype(&out, a, dt, s));
    return out;
}
fn reshapeTo(a: A, sh: []const c_int, s: mlx.mlx_stream) !A {
    var out = newArr();
    errdefer freeArr(out);
    try chk(mlx.mlx_reshape(&out, a, sh.ptr, sh.len, s));
    return out;
}
fn sliceRange(a: A, axis: usize, lo: c_int, hi: c_int, s: mlx.mlx_stream) !A {
    const sh = shapeOf(a);
    var starts: [8]c_int = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var stops: [8]c_int = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var strides: [8]c_int = .{ 1, 1, 1, 1, 1, 1, 1, 1 };
    for (sh, 0..) |d, i| {
        stops[i] = d;
        if (i == axis) {
            starts[i] = lo;
            stops[i] = hi;
        }
    }
    var out = newArr();
    errdefer freeArr(out);
    try chk(mlx.mlx_slice(&out, a, &starts, sh.len, &stops, sh.len, &strides, sh.len, s));
    return out;
}
fn contiguous(a: A, s: mlx.mlx_stream) !A {
    var out = newArr();
    errdefer freeArr(out);
    try chk(mlx.mlx_contiguous(&out, a, false, s));
    return out;
}
fn takeAxis0(a: A, ids: A, s: mlx.mlx_stream) !A {
    var out = newArr();
    errdefer freeArr(out);
    try chk(mlx.mlx_take_axis(&out, a, ids, 0, s));
    return out;
}
fn transpose2d(a: A, s: mlx.mlx_stream) !A {
    var out = newArr();
    errdefer freeArr(out);
    try chk(mlx.mlx_transpose_axes(&out, a, &.{ 1, 0 }, 2, s));
    return out;
}
fn matmul2(a: A, b: A, s: mlx.mlx_stream) !A {
    var out = newArr();
    errdefer freeArr(out);
    try chk(mlx.mlx_matmul(&out, a, b, s));
    return out;
}
fn mul2(a: A, b: A, s: mlx.mlx_stream) !A {
    var out = newArr();
    errdefer freeArr(out);
    try chk(mlx.mlx_multiply(&out, a, b, s));
    return out;
}

/// Trellis code types by words per 16x16 tile (oMLX codes.SPEC).
const Code = enum(u32) { t2 = 16, t2p5 = 20, t3 = 24, t3p5 = 28, t4 = 32, t5 = 40, t6 = 48 };

fn codeOf(w: u32) ?Code {
    return switch (w) {
        16 => .t2,
        20 => .t2p5,
        24 => .t3,
        28 => .t3p5,
        32 => .t4,
        40 => .t5,
        48 => .t6,
        else => null,
    };
}
fn codeIdx(code: Code) usize {
    return switch (code) {
        .t2 => 0,
        .t2p5 => 1,
        .t3 => 2,
        .t3p5 => 3,
        .t4 => 4,
        .t5 => 5,
        .t6 => 6,
    };
}

/// The input rotation block: the stored isign's last axis when 2-D+, else the largest power of two dividing K, capped at 256.
fn rotIn(isign: A, k: usize) u32 {
    const sh = shapeOf(isign);
    if (sh.len >= 2) return @intCast(sh[sh.len - 1] * 32);
    const low: usize = k & (~k +% 1);
    return @intCast(@min(low, 256));
}

// ── kernels (vendored trellis EXPAND/UNROTATE, see NOTICE) ──

const Const = struct { [*:0]const u8, c_int };
const ConstD = struct { [*:0]const u8, mlx.mlx_dtype };

fn makeKernel(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, source: [:0]const u8, header: [:0]const u8) !mlx.mlx_fast_metal_kernel {
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

fn applyK(k: mlx.mlx_fast_metal_kernel, inputs: []const A, out_shape: []const c_int, dtype: mlx.mlx_dtype, grid: [3]c_int, group: [3]c_int, consts: []const Const, dconsts: []const ConstD, init0: bool, s: mlx.mlx_stream) !A {
    const kcfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(kcfg);
    try chk(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, out_shape.ptr, out_shape.len, dtype));
    for (consts) |c| try chk(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, c[0], c[1]));
    for (dconsts) |c| try chk(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, c[0], c[1]));
    if (init0) try chk(mlx.mlx_fast_metal_kernel_config_set_init_value(kcfg, 0));
    try chk(mlx.mlx_fast_metal_kernel_config_set_grid(kcfg, grid[0], grid[1], grid[2]));
    try chk(mlx.mlx_fast_metal_kernel_config_set_thread_group(kcfg, group[0], group[1], group[2]));
    const in_vec = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try chk(mlx.mlx_fast_metal_kernel_apply(&out_vec, k, in_vec, kcfg, s));
    if (mlx.mlx_vector_array_size(out_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try chk(mlx.mlx_vector_array_get(&out, out_vec, 0));
    return out;
}

var expand_kernels: [7]?mlx.mlx_fast_metal_kernel = .{ null, null, null, null, null, null, null };
var unrotate_kernel: ?mlx.mlx_fast_metal_kernel = null;
var unrotate_small_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn expandKernel(code: Code) !mlx.mlx_fast_metal_kernel {
    if (expand_kernels[codeIdx(code)]) |k| return k;
    const ins = [_][*:0]const u8{ "w", "rs", "osign" };
    const outs = [_][*:0]const u8{"y"};
    const k = try switch (code) {
        .t2 => makeKernel("oqh_expand_t2", &ins, &outs, @embedFile("src/expand_t2.metal"), @embedFile("src/expand_header_t2.metal")),
        .t2p5 => makeKernel("oqh_expand_t2p5", &ins, &outs, @embedFile("src/expand_t2p5.metal"), @embedFile("src/expand_header_t2p5.metal")),
        .t3 => makeKernel("oqh_expand_t3", &ins, &outs, @embedFile("src/expand_t3.metal"), @embedFile("src/expand_header_t3.metal")),
        .t3p5 => makeKernel("oqh_expand_t3p5", &ins, &outs, @embedFile("src/expand_t3p5.metal"), @embedFile("src/expand_header_t3p5.metal")),
        .t4 => makeKernel("oqh_expand_t4", &ins, &outs, @embedFile("src/expand_t4.metal"), @embedFile("src/expand_header_t4.metal")),
        .t5 => makeKernel("oqh_expand_t5", &ins, &outs, @embedFile("src/expand_t5.metal"), @embedFile("src/expand_header_t5.metal")),
        .t6 => makeKernel("oqh_expand_t6", &ins, &outs, @embedFile("src/expand_t6.metal"), @embedFile("src/expand_header_t6.metal")),
    };
    expand_kernels[codeIdx(code)] = k;
    return k;
}

fn unrotateKernel(small: bool) !mlx.mlx_fast_metal_kernel {
    if (small) {
        if (unrotate_small_kernel) |k| return k;
    } else if (unrotate_kernel) |k| return k;
    const ins = [_][*:0]const u8{ "x", "isign" };
    const outs = [_][*:0]const u8{"y"};
    const k = try makeKernel(
        if (small) "oqh_unrotate_small" else "oqh_unrotate",
        &ins,
        &outs,
        if (small) @embedFile("src/unrotate_small.metal") else @embedFile("src/unrotate.metal"),
        @embedFile("src/helpers.metal"),
    );
    if (small) unrotate_small_kernel = k else unrotate_kernel = k;
    return k;
}

/// One trellis matrix decoded to bf16 [n, k] in the original basis (oMLX DensePrefill.weight()).
/// `words` is contiguous [n, k*W/256]; `rscale` f32 [n] raw (the 1/sqrt(128) output-rotation fold is applied here).
fn expandWeight(code: Code, words: A, rscale: A, osign: A, isign: A, k: usize, rot: u32, s: mlx.mlx_stream) !A {
    const ws = shapeOf(words);
    if (ws.len != 2) return error.BadShape;
    const n: usize = @intCast(ws[0]);
    if (n % 128 != 0 or k % 128 != 0) return error.BadShape;
    const fold = scalarF32(1.0 / @sqrt(@as(f32, 128.0)));
    defer freeArr(fold);
    const prs = try mul2(rscale, fold, s);
    defer freeArr(prs);
    const w = @intFromEnum(code);
    const ek = try expandKernel(code);
    const t = try applyK(ek, &.{ words, prs, osign }, &.{ @intCast(n), @intCast(k) }, .float16, .{ 128, @intCast(n / 128), @intCast(k / 64) }, .{ 128, 1, 1 }, &.{ .{ "K", @intCast(k) }, .{ "W", @intCast(w) }, .{ "REM", @intCast(k / 16 % 32) } }, &.{}, false, s);
    defer freeArr(t);
    const uk = try unrotateKernel(rot < 512);
    return applyK(uk, &.{ t, isign }, &.{ @intCast(n), @intCast(k) }, .bfloat16, .{ @intCast(n * (rot / 16)), @intCast(k / rot), 1 }, .{ @intCast(rot / 16), 1, 1 }, &.{ .{ "K", @intCast(k) }, .{ "ROT", @intCast(rot) } }, &.{}, false, s);
}

// ── decode GEMV + MoE decode kernels (vendored oMLX, see NOTICE) ──

const ktab = @import("src/kernel_table.zig");

var gemv_kernels: [224]mlx.mlx_fast_metal_kernel = undefined;
var gemv_dual_kernels: [8]mlx.mlx_fast_metal_kernel = undefined;
var moe_gu_kernels: [14]mlx.mlx_fast_metal_kernel = undefined;
var moe_dn_kernels: [14]mlx.mlx_fast_metal_kernel = undefined;

fn kernelName(buf: []u8, comptime fmt: []const u8, args: anytype) [*:0]const u8 {
    const s = std.fmt.bufPrint(buf, fmt, args) catch unreachable;
    buf[s.len] = 0;
    return buf[0..s.len : 0].ptr;
}

fn gemvKernel(code: Code, each: u32, small: bool) !mlx.mlx_fast_metal_kernel {
    const idx = codeIdx(code) * 32 + @as(usize, each - 1) * 2 + @intFromBool(small);
    if (gemv_kernels[idx].ctx != null) return gemv_kernels[idx];
    var buf: [64]u8 = undefined;
    const ins = [_][*:0]const u8{ "w", "x", "signs", "rs" };
    const outs = [_][*:0]const u8{"y"};
    const k = try makeKernel(kernelName(&buf, "oqh_gemv_{s}_m{d}{s}", .{ @tagName(code), each, if (small) "_s" else "" }), &ins, &outs, ktab.gemv_src[idx], ktab.gemv_hdr[codeIdx(code) * 16 + @as(usize, each - 1)]);
    gemv_kernels[idx] = k;
    return k;
}

/// Sibling GEMV (t6, non-small): two dense matrices over one input in one launch.
/// Each block runs the original single-matrix arithmetic and addressing.
fn gemvDualKernel(each: u32) !mlx.mlx_fast_metal_kernel {
    const idx = @as(usize, each - 1);
    if (gemv_dual_kernels[idx].ctx != null) return gemv_dual_kernels[idx];
    var buf: [64]u8 = undefined;
    const ins = [_][*:0]const u8{ "w", "w2", "x", "signs", "signs2", "rs", "rs2" };
    const outs = [_][*:0]const u8{"y"};
    const k = try makeKernel(kernelName(&buf, "oqh_gemv_dual_t6_m{d}", .{each}), &ins, &outs, ktab.gemv_dual_src[idx], ktab.gemv_hdr[codeIdx(.t6) * 16 + idx]);
    gemv_dual_kernels[idx] = k;
    return k;
}

fn moeGuKernel(code: Code, small: bool) !mlx.mlx_fast_metal_kernel {
    const idx = codeIdx(code) * 2 + @intFromBool(small);
    if (moe_gu_kernels[idx].ctx != null) return moe_gu_kernels[idx];
    var buf: [64]u8 = undefined;
    const ins = [_][*:0]const u8{ "w", "rs", "os", "wsh", "isg", "x", "idx", "gw", "mrows" };
    const outs = [_][*:0]const u8{"y"};
    const k = try makeKernel(kernelName(&buf, "oqh_moe_gu_{s}{s}", .{ @tagName(code), if (small) "_s" else "" }), &ins, &outs, ktab.moe_gu_src[idx], ktab.moe_hdr[codeIdx(code)]);
    moe_gu_kernels[idx] = k;
    return k;
}

fn moeDnKernel(code: Code, small: bool) !mlx.mlx_fast_metal_kernel {
    const idx = codeIdx(code) * 2 + @intFromBool(small);
    if (moe_dn_kernels[idx].ctx != null) return moe_dn_kernels[idx];
    var buf: [64]u8 = undefined;
    const ins = [_][*:0]const u8{ "w", "rs", "os", "isx", "wsh", "h", "idx", "scores", "mrows", "res" };
    const outs = [_][*:0]const u8{"y"};
    const k = try makeKernel(kernelName(&buf, "oqh_moe_dn_{s}{s}", .{ @tagName(code), if (small) "_s" else "" }), &ins, &outs, ktab.moe_dn_src[idx], ktab.moe_hdr[codeIdx(code)]);
    moe_dn_kernels[idx] = k;
    return k;
}

// ── MoE prefill kernels (vendored oMLX PLAN/ROTATE/GEMM_SIMD/ACT_ROTATE/COMBINE) ──

var moe_gemm_kernels: [7]mlx.mlx_fast_metal_kernel = undefined;
var plan_kern: mlx.mlx_fast_metal_kernel = undefined;
var rotate_kern: mlx.mlx_fast_metal_kernel = undefined;
var rotate_small_kern: mlx.mlx_fast_metal_kernel = undefined;
var act_kern: mlx.mlx_fast_metal_kernel = undefined;
var combine_kern: mlx.mlx_fast_metal_kernel = undefined;

fn moeGemmKernel(code: Code) !mlx.mlx_fast_metal_kernel {
    if (moe_gemm_kernels[codeIdx(code)].ctx != null) return moe_gemm_kernels[codeIdx(code)];
    var buf: [48]u8 = undefined;
    const ins = [_][*:0]const u8{ "w", "wsh", "x", "xsum", "rs", "rssh", "os", "ossh", "cf", "tiles", "order", "scores", "sgl" };
    const outs = [_][*:0]const u8{"y"};
    const src = switch (code) {
        .t2 => @embedFile("src/moe_gemm_adapt_t2.metal"),
        .t2p5 => @embedFile("src/moe_gemm_adapt_t2p5.metal"),
        .t3 => @embedFile("src/moe_gemm_adapt_t3.metal"),
        .t3p5 => @embedFile("src/moe_gemm_adapt_t3p5.metal"),
        .t4 => @embedFile("src/moe_gemm_adapt_t4.metal"),
        .t5 => @embedFile("src/moe_gemm_adapt_t5.metal"),
        .t6 => @embedFile("src/moe_gemm_adapt_t6.metal"),
    };
    const hdr = switch (code) {
        .t2 => @embedFile("src/moe_gemm_header_t2.metal"),
        .t2p5 => @embedFile("src/moe_gemm_header_t2p5.metal"),
        .t3 => @embedFile("src/moe_gemm_header_t3.metal"),
        .t3p5 => @embedFile("src/moe_gemm_header_t3p5.metal"),
        .t4 => @embedFile("src/moe_gemm_header_t4.metal"),
        .t5 => @embedFile("src/moe_gemm_header_t5.metal"),
        .t6 => @embedFile("src/moe_gemm_header_t6.metal"),
    };
    const k = try makeKernel(kernelName(&buf, "oqh_moe_gemm_ad_{s}", .{@tagName(code)}), &ins, &outs, src, hdr);
    moe_gemm_kernels[codeIdx(code)] = k;
    return k;
}

fn moePlanKernel() !mlx.mlx_fast_metal_kernel {
    if (plan_kern.ctx != null) return plan_kern;
    const ins = [_][*:0]const u8{ "order", "flat", "sizes" };
    const outs = [_][*:0]const u8{ "tiles", "inv" };
    plan_kern = try makeKernel("oqh_moe_plan", &ins, &outs, @embedFile("src/moe_plan.metal"), @embedFile("src/moe_act_header.metal"));
    return plan_kern;
}

fn moeRotateKernel(small: bool) !mlx.mlx_fast_metal_kernel {
    if (small) {
        if (rotate_small_kern.ctx != null) return rotate_small_kern;
    } else if (rotate_kern.ctx != null) return rotate_kern;
    const ins = [_][*:0]const u8{ "x", "isign" };
    const outs = [_][*:0]const u8{ "y", "xsumo" };
    const k = try makeKernel(
        if (small) "oqh_moe_rotate_s" else "oqh_moe_rotate",
        &ins,
        &outs,
        if (small) @embedFile("src/moe_rotate_small.metal") else @embedFile("src/moe_rotate.metal"),
        @embedFile("src/moe_rotate_header.metal"),
    );
    if (small) rotate_small_kern = k else rotate_kern = k;
    return k;
}

fn moeActKernel() !mlx.mlx_fast_metal_kernel {
    if (act_kern.ctx != null) return act_kern;
    const ins = [_][*:0]const u8{ "gu", "order", "flat", "isx" };
    const outs = [_][*:0]const u8{ "y", "xsumo" };
    act_kern = try makeKernel("oqh_moe_act_small", &ins, &outs, @embedFile("src/moe_act_small.metal"), @embedFile("src/moe_act_header.metal"));
    return act_kern;
}

fn moeCombineKernel() !mlx.mlx_fast_metal_kernel {
    if (combine_kern.ctx != null) return combine_kern;
    const ins = [_][*:0]const u8{ "res", "c", "inv" };
    const outs = [_][*:0]const u8{"y"};
    combine_kern = try makeKernel("oqh_moe_combine", &ins, &outs, @embedFile("src/moe_combine.metal"), @embedFile("src/moe_act_header.metal"));
    return combine_kern;
}

/// Two-output launch (PLAN tiles/inv, ROTATE xr/xs, ACT_ROTATE hr/hs).
fn applyK2(k: mlx.mlx_fast_metal_kernel, inputs: []const A, shape1: []const c_int, dtype1: mlx.mlx_dtype, shape2: []const c_int, dtype2: mlx.mlx_dtype, grid: [3]c_int, group: [3]c_int, consts: []const Const, s: mlx.mlx_stream) ![2]A {
    const kcfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(kcfg);
    try chk(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, shape1.ptr, shape1.len, dtype1));
    try chk(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, shape2.ptr, shape2.len, dtype2));
    for (consts) |c| try chk(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, c[0], c[1]));
    try chk(mlx.mlx_fast_metal_kernel_config_set_grid(kcfg, grid[0], grid[1], grid[2]));
    try chk(mlx.mlx_fast_metal_kernel_config_set_thread_group(kcfg, group[0], group[1], group[2]));
    const in_vec = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try chk(mlx.mlx_fast_metal_kernel_apply(&out_vec, k, in_vec, kcfg, s));
    if (mlx.mlx_vector_array_size(out_vec) != 2) return error.MetalKernelBadOutputCount;
    var o1 = mlx.mlx_array_new();
    var o2 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o1);
    errdefer _ = mlx.mlx_array_free(o2);
    try chk(mlx.mlx_vector_array_get(&o1, out_vec, 0));
    try chk(mlx.mlx_vector_array_get(&o2, out_vec, 1));
    return .{ o1, o2 };
}

fn centreOf(code: Code) f32 {
    // codes.CENTRE as threadgroup_centre(code, halves=True) for the SIMD GEMM (no +256: that offset is EXPAND's).
    return switch (code) {
        .t2, .t2p5, .t3 => 32347.0 / 256.0,
        .t3p5 => 21.0,
        .t4 => 28.5,
        .t5 => 114.5,
        .t6 => 112.5,
    };
}

fn viewAs(a: A, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !A {
    var out = newArr();
    errdefer freeArr(out);
    try chk(mlx.mlx_view(&out, a, dt, s));
    return out;
}

// ── weight slots ──
// w = tq_words, scales = tq_rscale, biases = tq_isign, side = tq_osign; bits = words per tile (code), block = rot_in.
// Bank flags: 0 gate, 1 up (both over the fused gate_up stack), 2 down. State: per-weight caches/prep (one struct).

const Pair = struct {
    w: A, // sibling tq_words (shared)
    scales: A, // sibling tq_rscale
    isign: A, // sibling tq_isign
    osign: A, // sibling tq_osign
    signs: A = .{ .ctx = null }, // sibling GEMV signs (lazy)
    rs_dec: A = .{ .ctx = null }, // sibling GEMV folded scales (lazy)
    n: usize = 0,
    k: usize = 0,
    block: u32 = 0,
    is_first: bool = false, // this weight is the primary (wq_a) half
};

const State = struct {
    w_nk: A = .{ .ctx = null }, // dense expanded bf16 [N, K] contiguous (matmul takes its transpose view)
    signs: A = .{ .ctx = null }, // dense GEMV: concat(isign, osign) flat u32
    rs_dec: A = .{ .ctx = null }, // dense GEMV: rscale folded by decode scales
    prep_rs: A = .{ .ctx = null }, // bank decode prep: scaled flat rscale
    prep_prs: A = .{ .ctx = null }, // bank prefill prep: rscale / sqrt(128), [E, N]
    prep_osd: A = .{ .ctx = null }, // bank decode prep: flat osign
    prep_isx: A = .{ .ctx = null }, // bank decode prep: flat isign (gu shared / dn per-expert)
    prep_gw: A = .{ .ctx = null }, // bank decode prep: zeros(1) bf16 (gu only)
    prep_dummy: A = .{ .ctx = null }, // bank decode prep: one-expert words view (wsh placeholder)
    pair: ?Pair = null, // attention wq_a/wkv sibling for one dual GEMV launch
};

/// The wq_a -> wkv handoff from a dual GEMV launch (primary returns y1, the
/// immediate same-input secondary call takes the cached y2). Retained handles
/// keep pointer identity meaningful until consumed or invalidated.
const Pending = struct {
    x: A = .{ .ctx = null },
    out: A = .{ .ctx = null },
    rows: usize = 0,
    n: usize = 0,
    valid: bool = false,
};
threadlocal var pending: Pending = .{};

fn pendingClear() void {
    if (pending.x.ctx != null) freeArr(pending.x);
    if (pending.out.ctx != null) freeArr(pending.out);
    pending.x = .{ .ctx = null };
    pending.out = .{ .ctx = null };
    pending.valid = false;
}

fn stateOf(w: *const abi.Weight) ?*State {
    const st = w.state orelse return null;
    return @ptrCast(@alignCast(st));
}

fn open(ctx: *abi.LoadCtx) callconv(.c) Verdict {
    const v = config.versionOf(ctx.block_json.slice()) orelse return Verdict.refuse(.unsupported, "oqh_ds41: not an oqh_trellis_ds41 block");
    if (v != config.format_version) return Verdict.refuse(.unsupported, "oqh_ds41: block format_version is not 2");
    if (config.oqhVersion(ctx.config_json.slice()) != config.format_version) return Verdict.refuse(.unsupported, "oqh_ds41: the pack is not oQh format version 2 (omlx_oqh.version)");
    return .ok;
}
fn close(_: *abi.LoadCtx) callconv(.c) void {}

const Set = struct { words: A, rscale: A, isign: A, osign: A };

/// The trellis set at `base` in the pack (`language_model.`-prefixed names first, then bare); null when no tq_words.
fn trellisSet(ctx: *const abi.LoadCtx, base: []const u8) ?struct { pack: [320]u8, len: usize, set: Set } {
    var buf: [2][320]u8 = undefined;
    var lens: [2]usize = .{ 0, 0 };
    lens[0] = (std.fmt.bufPrint(&buf[0], "language_model.{s}", .{base}) catch return null).len;
    lens[1] = (std.fmt.bufPrint(&buf[1], "{s}", .{base}) catch return null).len;
    for (0..2) |i| {
        const stem = buf[i][0..lens[i]];
        var nb: [360]u8 = undefined;
        const wname = std.fmt.bufPrint(&nb, "{s}.tq_words", .{stem}) catch continue;
        const words = tensor(ctx, wname);
        if (words.ctx == null) continue;
        const rname = std.fmt.bufPrint(&nb, "{s}.tq_rscale", .{stem}) catch continue;
        const rscale = tensor(ctx, rname);
        const iname = std.fmt.bufPrint(&nb, "{s}.tq_isign", .{stem}) catch continue;
        const isign = tensor(ctx, iname);
        const oname = std.fmt.bufPrint(&nb, "{s}.tq_osign", .{stem}) catch continue;
        const osign = tensor(ctx, oname);
        return .{ .pack = buf[i], .len = lens[i], .set = .{ .words = words, .rscale = rscale, .isign = isign, .osign = osign } };
    }
    return null;
}

fn fillWeight(set: Set, n: usize, k: usize, rot: u32, code: Code, flags: u8, state: ?*anyopaque, out: *abi.Weight) !void {
    _ = n;
    _ = k;
    const w = try share(set.words);
    errdefer freeArr(w);
    const rs = try share(set.rscale);
    errdefer freeArr(rs);
    const is = try share(set.isign);
    errdefer freeArr(is);
    const os = try share(set.osign);
    errdefer freeArr(os);
    out.* = .{
        .w = wrap(w),
        .scales = wrap(rs),
        .biases = wrap(is),
        .side = wrap(os),
        .bits = @intCast(@intFromEnum(code)),
        .block = rot,
        .flags = flags,
        .state = state,
    };
}

/// Pair an outside attention wq_a with its layer's wkv (same trellis geometry)
/// so decode/verify rows <= 8 can run both projections in one dual GEMV.
fn attachPair(ctx: *const abi.LoadCtx, base: []const u8, st: *State, k: usize, rot: u32, code: Code) void {
    const first = std.mem.endsWith(u8, base, ".attn.wq_a");
    if (!first and !std.mem.endsWith(u8, base, ".attn.wkv")) return;
    const stem_len = base.len - if (first) ".attn.wq_a".len else ".attn.wkv".len;
    var nb: [360]u8 = undefined;
    const sib_base = std.fmt.bufPrint(&nb, "{s}.attn.{s}", .{ base[0..stem_len], if (first) "wkv" else "wq_a" }) catch return;
    const found = trellisSet(ctx, sib_base) orelse return;
    const set = found.set;
    if (set.rscale.ctx == null or set.isign.ctx == null or set.osign.ctx == null) return;
    const ws2 = shapeOf(set.words);
    if (ws2.len != 2) return;
    const n2: usize = @intCast(ws2[0]);
    const k2 = numelOf(set.isign) * 32;
    if (k2 != k or n2 % 128 != 0 or k2 % 128 != 0) return;
    const wpt2 = @as(usize, @intCast(ws2[1])) * 256;
    if (wpt2 % k2 != 0) return;
    const code2 = codeOf(@intCast(wpt2 / k2)) orelse return;
    const rot2 = rotIn(set.isign, k2);
    if (code2 != code or rot2 != rot) return;
    const w = share(set.words) catch return;
    const rs = share(set.rscale) catch {
        freeArr(w);
        return;
    };
    const is = share(set.isign) catch {
        freeArr(w);
        freeArr(rs);
        return;
    };
    const os = share(set.osign) catch {
        freeArr(w);
        freeArr(rs);
        freeArr(is);
        return;
    };
    st.pair = .{ .w = w, .scales = rs, .isign = is, .osign = os, .n = n2, .k = k2, .block = rot2, .is_first = first };
}

fn loadTensor(ctx: *const abi.LoadCtx, name: abi.Str, in_dim: u32, out: *abi.Weight) callconv(.c) Verdict {
    const base = name.slice();
    const found = trellisSet(ctx, base) orelse return missing;
    const set = found.set;
    if (set.rscale.ctx == null or set.isign.ctx == null or set.osign.ctx == null) return incomplete;
    const ws = shapeOf(set.words);
    if (ws.len != 2) return bad_shape;
    const n: usize = @intCast(ws[0]);
    const k = numelOf(set.isign) * 32;
    if (k == 0 or n % 128 != 0 or k % 128 != 0) return bad_shape;
    if (in_dim != 0 and in_dim != k) return bad_shape;
    const wpt_num = @as(usize, @intCast(ws[1])) * 256;
    if (wpt_num % k != 0) return bad_shape;
    const code = codeOf(@intCast(wpt_num / k)) orelse return Verdict.refuse(.unsupported, "oqh_ds41: unknown trellis code (words per tile)");
    const state = gpa.create(State) catch return Verdict.refuse(.failed, "oqh_ds41: out of memory");
    state.* = .{};
    errdefer gpa.destroy(state);
    const rot = rotIn(set.isign, k);
    fillWeight(set, n, k, rot, code, 0, state, out) catch return Verdict.refuse(.failed, "oqh_ds41: could not share the weight arrays");
    attachPair(ctx, base, state, k, rot, code);
    return .ok;
}

fn loadBank(ctx: *const abi.LoadCtx, name: abi.Str, in_dim: u32, out: *abi.Weight) callconv(.c) Verdict {
    const base = name.slice();
    var flags: u8 = 0;
    var proj: []const u8 = "";
    var stem_len: usize = 0;
    if (std.mem.endsWith(u8, base, ".ffn.experts.w1")) {
        flags = 0;
        proj = "gate_up_proj";
        stem_len = base.len - ".w1".len;
    } else if (std.mem.endsWith(u8, base, ".ffn.experts.w3")) {
        flags = 1;
        proj = "gate_up_proj";
        stem_len = base.len - ".w3".len;
    } else if (std.mem.endsWith(u8, base, ".ffn.experts.w2")) {
        flags = 2;
        proj = "down_proj";
        stem_len = base.len - ".w2".len;
    } else return missing;
    var stem_buf: [320]u8 = undefined;
    const stem = std.fmt.bufPrint(&stem_buf, "{s}.{s}", .{ base[0..stem_len], proj }) catch return Verdict.refuse(.failed, "oqh_ds41: a name too long");
    const found = trellisSet(ctx, stem) orelse return missing;
    const set = found.set;
    if (set.rscale.ctx == null or set.isign.ctx == null or set.osign.ctx == null) return incomplete;
    const ws = shapeOf(set.words);
    if (ws.len != 3) return bad_shape;
    const n: usize = @intCast(ws[1]);
    const k: usize = in_dim;
    if (k == 0 or n % 128 != 0 or k % 128 != 0) return bad_shape;
    const wpt_num = @as(usize, @intCast(ws[2])) * 256;
    if (wpt_num % k != 0) return bad_shape;
    const code = codeOf(@intCast(wpt_num / k)) orelse return Verdict.refuse(.unsupported, "oqh_ds41: unknown trellis code (words per tile)");
    const state = gpa.create(State) catch return Verdict.refuse(.failed, "oqh_ds41: out of memory");
    state.* = .{};
    errdefer gpa.destroy(state);
    fillWeight(set, n, k, rotIn(set.isign, k), code, flags, state, out) catch return Verdict.refuse(.failed, "oqh_ds41: could not share the weight arrays");
    return .ok;
}

fn release(w: *abi.Weight) callconv(.c) void {
    for ([_]abi.Array{ w.w, w.scales, w.biases, w.side }) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(arr(a));
    }
    if (stateOf(w)) |st| {
        freeArr(st.w_nk);
        freeArr(st.signs);
        freeArr(st.rs_dec);
        freeArr(st.prep_rs);
        freeArr(st.prep_prs);
        freeArr(st.prep_osd);
        freeArr(st.prep_isx);
        freeArr(st.prep_gw);
        freeArr(st.prep_dummy);
        if (st.pair) |*pr| {
            freeArr(pr.w);
            freeArr(pr.scales);
            freeArr(pr.isign);
            freeArr(pr.osign);
            freeArr(pr.signs);
            freeArr(pr.rs_dec);
        }
        gpa.destroy(st);
    }
    w.* = .{};
}

/// The dense weight expanded once (bf16 [N, K] contiguous, as oMLX's DensePrefill.weight()).
/// Matmul takes its [K, N] transpose view: MLX's transposed-B kernel is 1.4-1.5x faster at
/// prefill row counts than the contiguous [K, N] copy the plugin used to cache, and bit-exact.
fn denseWeight(w: *const abi.Weight, s: mlx.mlx_stream) !A {
    const cache = stateOf(w) orelse return error.NoCache;
    if (cache.w_nk.ctx != null) return cache.w_nk;
    const code = codeOf(w.bits) orelse return error.BadCode;
    const isign = arr(w.biases);
    const k = numelOf(isign) * 32;
    cache.w_nk = try expandWeight(code, arr(w.w), arr(w.scales), arr(w.side), isign, k, w.block, s);
    return cache.w_nk;
}

fn matmul(w: *const abi.Weight, x: abi.Array, s: abi.Stream, out: *abi.Array) callconv(.c) Verdict {
    const y = matmulImpl(w, arr(x), .{ .ctx = s.ctx }) catch |e| return failed(e);
    out.* = wrap(y);
    return .ok;
}

/// GEMV prep arrays (oMLX DenseDecode): concatenated signs and decode-folded row scales.
fn prepSignsRs(isign: A, osign: A, scales: A, block: u32, s: mlx.mlx_stream) !struct { signs: A, rs: A } {
    const i_flat = try reshapeTo(isign, &.{@intCast(numelOf(isign))}, s);
    defer freeArr(i_flat);
    const o_flat = try reshapeTo(osign, &.{@intCast(numelOf(osign))}, s);
    defer freeArr(o_flat);
    const vec = mlx.mlx_vector_array_new_data(&.{ i_flat, o_flat }, 2);
    defer _ = mlx.mlx_vector_array_free(vec);
    var signs = newArr();
    errdefer freeArr(signs);
    try chk(mlx.mlx_concatenate_axis(&signs, vec, 0, s));
    const rot_f: f32 = @floatFromInt(block);
    const fold = scalarF32(1.0 / @sqrt(rot_f * 128.0));
    defer freeArr(fold);
    const rs = mul2(scales, fold, s) catch |e| return e;
    return .{ .signs = signs, .rs = rs };
}

/// GEMV prep cached on the weight.
fn gemvPrep(w: *const abi.Weight, s: mlx.mlx_stream) !*State {
    const st = stateOf(w) orelse return error.NoCache;
    if (st.signs.ctx != null) return st;
    const p = try prepSignsRs(arr(w.biases), arr(w.side), arr(w.scales), w.block, s);
    st.signs = p.signs;
    st.rs_dec = p.rs;
    return st;
}

fn pairPrep(pr: *Pair, s: mlx.mlx_stream) !void {
    if (pr.signs.ctx != null) return;
    const p = try prepSignsRs(pr.isign, pr.osign, pr.scales, pr.block, s);
    pr.signs = p.signs;
    pr.rs_dec = p.rs;
}

fn matmulImpl(w: *const abi.Weight, x: A, s: mlx.mlx_stream) !A {
    const xs = shapeOf(x);
    if (xs.len < 1) return error.BadShape;
    const xd = mlx.mlx_array_dtype(x);
    const code = codeOf(w.bits) orelse return error.BadCode;
    const ws = shapeOf(arr(w.w));
    if (ws.len != 2) return error.BadShape;
    const n: usize = @intCast(ws[0]);
    const k: usize = numelOf(arr(w.biases)) * 32;
    if (@as(usize, @intCast(xs[xs.len - 1])) != k) return error.BadShape;
    var rows: usize = 1;
    for (xs[0 .. xs.len - 1]) |d| rows *= @intCast(d);
    const rot: u32 = w.block;
    if (pending.valid and pending.x.ctx != x.ctx) pendingClear();
    // Sibling attention projections (wq_a + wkv): decode/verify rows <= 8 run
    // one dual GEMV launch; the primary caches the secondary slice for the
    // immediate same-input call the layer's projectRows makes next.
    if (stateOf(w)) |st| if (st.pair) |*pr| {
        if (!pr.is_first and xs.len == 2 and xd == .bfloat16 and rows >= 1 and rows <= 8 and
            pending.valid and pending.x.ctx == x.ctx and pending.rows == rows and pending.n == n)
        {
            freeArr(pending.x);
            pending.x = .{ .ctx = null };
            const y = pending.out;
            pending.out = .{ .ctx = null };
            pending.valid = false;
            return y;
        }
        const kr_dual: usize = if (k % 512 != 0) k else @min(if (k >= 8192) @as(usize, 2048) else @as(usize, 1024), rot);
        const dual_ok = pr.is_first and xs.len == 2 and xd == .bfloat16 and rows >= 1 and rows <= 8 and
            code == .t6 and pr.k == k and pr.block == rot and rot >= 512 and k % 512 == 0 and
            n % 128 == 0 and pr.n % 128 == 0 and (n + pr.n) % 128 == 0 and rows * kr_dual <= 10240;
        if (dual_ok) {
            if (pending.valid) pendingClear();
            _ = try gemvPrep(w, s);
            try pairPrep(pr, s);
            const kern = try gemvDualKernel(@intCast(rows));
            const xb = try astypeTo(x, .bfloat16, s);
            defer freeArr(xb);
            const xc = try contiguous(xb, s);
            defer freeArr(xc);
            const n1: usize = n;
            const n2: usize = pr.n;
            const ntot = n1 + n2;
            const nblk = ntot / 128;
            const nsplit = k / kr_dual;
            const floats: usize = if (nsplit > 1) (((nblk + 3) / 4) * 4 + nblk * nsplit * rows * 128) else 0;
            const full = try applyK(kern, &.{ arr(w.w), pr.w, xc, st.signs, pr.signs, st.rs_dec, pr.rs_dec }, &.{@intCast(rows * ntot + 2 * floats)}, .bfloat16, .{ @intCast(nblk * nsplit * 256), 1, 1 }, .{ 256, 1, 1 }, &.{
                .{ "N", @intCast(ntot) }, .{ "K", @intCast(k) }, .{ "KR", @intCast(kr_dual) }, .{ "ROT", @intCast(rot) },
                .{ "REM", @intCast(k / 16 % 32) }, .{ "W", @intCast(@intFromEnum(code)) }, .{ "MT", @intCast(rows) },
                .{ "RT", @intCast(rows) }, .{ "PASSES", 1 }, .{ "N0", @intCast(ntot) }, .{ "N1", @intCast(n1) }, .{ "N2", @intCast(n2) },
            }, &.{}, floats > 0, s);
            defer freeArr(full);
            const flat = try sliceRange(full, 0, 0, @intCast(rows * ntot), s);
            defer freeArr(flat);
            const gu = try reshapeTo(flat, &.{ @intCast(rows), @intCast(ntot) }, s);
            defer freeArr(gu);
            const y1 = try sliceRange(gu, 1, 0, @intCast(n1), s);
            errdefer freeArr(y1);
            const y2 = try sliceRange(gu, 1, @intCast(n1), @intCast(ntot), s);
            errdefer freeArr(y2);
            pending.x = try share(x);
            pending.out = y2;
            pending.rows = rows;
            pending.n = n2;
            pending.valid = true;
            return y1;
        }
    };
    const gemv_ok = rows >= 1 and rows <= 16 and n % 128 == 0 and k % 128 == 0 and rot >= 128 and (rot & (rot - 1)) == 0 and (k % 512 != 0 or rot >= 512) and (k % 512 == 0 or k <= 2560);
    if (gemv_ok) {
        const st = try gemvPrep(w, s);
        const xb = try astypeTo(x, .bfloat16, s);
        defer freeArr(xb);
        const xc = try contiguous(xb, s);
        defer freeArr(xc);
        const kr: usize = if (k % 512 != 0) k else @min(if (k >= 8192) @as(usize, 2048) else 1024, rot);
        const nblk = n / 128;
        const nsplit = k / kr;
        // Single-pass inside the proven threadgroup-memory envelope (rows*KR bound), multi-pass above.
        const single = rows <= 8 and rows * kr <= 10240;
        const count = if (single) @as(usize, 1) else (rows + 3) / 4;
        const each = if (single) rows else (rows + count - 1) / count;
        const floats: usize = if (nsplit > 1) count * (((nblk + 3) / 4) * 4 + nblk * nsplit * each * 128) else 0;
        const kern = try gemvKernel(code, @intCast(each), rot < 512);
        const full = try applyK(kern, &.{ arr(w.w), xc, st.signs, st.rs_dec }, &.{@intCast(rows * n + 2 * floats)}, .bfloat16, .{ @intCast(count * nblk * nsplit * 256), 1, 1 }, .{ 256, 1, 1 }, &.{
            .{ "N", @intCast(n) }, .{ "K", @intCast(k) }, .{ "KR", @intCast(kr) }, .{ "ROT", @intCast(rot) },
            .{ "REM", @intCast(k / 16 % 32) }, .{ "W", @intCast(@intFromEnum(code)) }, .{ "MT", @intCast(each) },
            .{ "RT", @intCast(rows) }, .{ "PASSES", @intCast(count) }, .{ "N0", @intCast(n) }, .{ "N1", 0 }, .{ "N2", 0 },
        }, &.{}, floats > 0, s);
        defer freeArr(full);
        const flat = try sliceRange(full, 0, 0, @intCast(rows * n), s);
        defer freeArr(flat);
        var sh: [9]c_int = .{ 0, 0, 0, 0, 0, 0, 0, 0, 0 };
        for (xs[0 .. xs.len - 1], 0..) |d, i| sh[i] = d;
        sh[xs.len - 1] = @intCast(n);
        const y = try reshapeTo(flat, sh[0 .. xs.len], s);
        if (xd == .bfloat16) return y;
        defer freeArr(y);
        return astypeTo(y, xd, s);
    }
    const xb = try astypeTo(x, .bfloat16, s);
    defer freeArr(xb);
    const wnk = try denseWeight(w, s);
    const wt = try transpose2d(wnk, s);
    defer freeArr(wt);
    const y = try matmul2(xb, wt, s);
    if (xd == .bfloat16) return y;
    defer freeArr(y);
    return astypeTo(y, xd, s);
}

fn moe(_: *const abi.Weight, _: abi.Array, _: abi.Array, _: abi.Array, _: bool, _: abi.Stream, _: *abi.Array) callconv(.c) Verdict {
    return Verdict.refuse(.unsupported, "oqh_ds41: routed experts run through swiglu");
}

// ── routed experts (grouped expand) ──

fn expertSlice(words: A, rscale: A, osign: A, e: usize, rows: usize, s: mlx.mlx_stream) !struct { w: A, rs: A, os: A } {
    const raw = try sliceRange(words, 0, @intCast(e), @intCast(e + 1), s);
    defer freeArr(raw);
    const r2 = try reshapeTo(raw, &.{ @intCast(rows), @intCast(shapeOf(words)[2]) }, s);
    defer freeArr(r2);
    const w = try contiguous(r2, s);
    errdefer freeArr(w);
    const rs_raw = try sliceRange(rscale, 0, @intCast(e), @intCast(e + 1), s);
    defer freeArr(rs_raw);
    const rs = try reshapeTo(rs_raw, &.{@intCast(rows)}, s);
    errdefer freeArr(rs);
    const os_raw = try sliceRange(osign, 0, @intCast(e), @intCast(e + 1), s);
    defer freeArr(os_raw);
    const os = try reshapeTo(os_raw, &.{@intCast(rows / 32)}, s);
    return .{ .w = w, .rs = rs, .os = os };
}

fn expertIsign(isign: A, e: usize, k: usize, s: mlx.mlx_stream) !A {
    const total = numelOf(isign);
    if (total == k / 32) {
        if (shapeOf(isign).len == 1) return share(isign);
        return reshapeTo(isign, &.{@intCast(k / 32)}, s);
    }
    const raw = try sliceRange(isign, 0, @intCast(e), @intCast(e + 1), s);
    defer freeArr(raw);
    return reshapeTo(raw, &.{@intCast(k / 32)}, s);
}

fn clampedAct(gate: A, up: A, limit: i32, s: mlx.mlx_stream) !A {
    const gf = try astypeTo(gate, .float32, s);
    defer freeArr(gf);
    const uf = try astypeTo(up, .float32, s);
    defer freeArr(uf);
    var g = gf;
    var owned_g: A = .{ .ctx = null };
    var owned_u: A = .{ .ctx = null };
    defer freeArr(owned_g);
    defer freeArr(owned_u);
    var u = uf;
    if (limit > 0) {
        const hi = scalarF32(@floatFromInt(limit));
        defer freeArr(hi);
        const lo = scalarF32(-@as(f32, @floatFromInt(limit)));
        defer freeArr(lo);
        var gm = newArr();
        errdefer freeArr(gm);
        try chk(mlx.mlx_minimum(&gm, gf, hi, s));
        owned_g = gm;
        g = gm;
        var uc = newArr();
        errdefer freeArr(uc);
        try chk(mlx.mlx_clip(&uc, uf, lo, hi, s));
        owned_u = uc;
        u = uc;
    }
    var sig = newArr();
    errdefer freeArr(sig);
    try chk(mlx.mlx_sigmoid(&sig, g, s));
    defer freeArr(sig);
    const act = try mul2(g, sig, s);
    defer freeArr(act);
    return mul2(act, u, s);
}

/// MoE decode prep (oMLX MoEBlock with no shared expert): scaled flat rscale, flat signs, dummy words view.
fn bankPrep(w: *const abi.Weight, with_gw: bool, s: mlx.mlx_stream) !*State {
    const st = stateOf(w) orelse return error.NoState;
    if (st.prep_rs.ctx != null) return st;
    const words = arr(w.w);
    const ws = shapeOf(words);
    if (ws.len != 3) return error.BadShape;
    const per_expert: usize = @as(usize, @intCast(ws[1])) * @as(usize, @intCast(ws[2]));
    const rot_f: f32 = @floatFromInt(w.block);
    const fold = scalarF32(1.0 / @sqrt(rot_f * 128.0));
    defer freeArr(fold);
    const rs_flat = try reshapeTo(arr(w.scales), &.{@intCast(numelOf(arr(w.scales)))}, s);
    defer freeArr(rs_flat);
    const rs = try mul2(rs_flat, fold, s);
    errdefer freeArr(rs);
    const fold_pre = scalarF32(1.0 / @sqrt(@as(f32, 128.0)));
    defer freeArr(fold_pre);
    const prs = try mul2(arr(w.scales), fold_pre, s);
    errdefer freeArr(prs);
    const osd = try reshapeTo(arr(w.side), &.{@intCast(numelOf(arr(w.side)))}, s);
    errdefer freeArr(osd);
    const isx = try reshapeTo(arr(w.biases), &.{@intCast(numelOf(arr(w.biases)))}, s);
    errdefer freeArr(isx);
    const first = try sliceRange(words, 0, 0, 1, s);
    defer freeArr(first);
    const dummy = try reshapeTo(first, &.{ 1, @intCast(per_expert) }, s);
    errdefer freeArr(dummy);
    var gw: A = .{ .ctx = null };
    if (with_gw) {
        var z = newArr();
        errdefer freeArr(z);
        try chk(mlx.mlx_zeros(&z, &.{1}, 1, .bfloat16, s));
        gw = z;
    }
    st.prep_rs = rs;
    st.prep_prs = prs;
    st.prep_osd = osd;
    st.prep_isx = isx;
    st.prep_dummy = dummy;
    st.prep_gw = gw;
    return st;
}

/// Routed experts through the fused decode kernels (oMLX MoEBlock.decode, gu + dn_sum): no host route data.
fn swigluDecode(gate: *const abi.Weight, down: *const abi.Weight, x: A, inds: A, scores: A, s: mlx.mlx_stream) !A {
    const xs = shapeOf(x);
    const rows: usize = @as(usize, @intCast(xs[0])) * @as(usize, @intCast(xs[1]));
    const topk: usize = @intCast(shapeOf(inds)[2]);
    const hidden: usize = @intCast(xs[2]);
    const xd = mlx.mlx_array_dtype(x);
    const gws = shapeOf(arr(gate.w));
    const n_exp: usize = @intCast(gws[0]);
    const inter: usize = @intCast(@divTrunc(gws[1], 2));
    const gu_code = codeOf(gate.bits) orelse return error.BadCode;
    const dn_code = codeOf(down.bits) orelse return error.BadCode;
    const rot_gu: u32 = gate.block;
    const rot_dn: u32 = down.block;
    const kr_gu: usize = if (hidden % 512 != 0) hidden else @min(@as(usize, 1024), rot_gu);
    const kr_dn: usize = if (inter % 512 != 0) inter else @min(@as(usize, 2048), rot_dn);
    const nsplit_dn = inter / kr_dn;
    if (nsplit_dn != 1) return error.UnsupportedShape;

    const gp = try bankPrep(gate, true, s);
    const dp = try bankPrep(down, false, s);

    const x2_raw = try reshapeTo(x, &.{ @intCast(rows), @intCast(hidden) }, s);
    defer freeArr(x2_raw);
    const x2_b = try astypeTo(x2_raw, .bfloat16, s);
    defer freeArr(x2_b);
    const x2 = try contiguous(x2_b, s);
    defer freeArr(x2);
    const i_raw = try reshapeTo(inds, &.{ @intCast(rows), @intCast(topk) }, s);
    defer freeArr(i_raw);
    const i_b = if (mlx.mlx_array_dtype(i_raw) == .uint32) try share(i_raw) else try astypeTo(i_raw, .uint32, s);
    defer freeArr(i_b);
    const inds2 = try contiguous(i_b, s);
    defer freeArr(inds2);
    const s_raw = try reshapeTo(scores, &.{ @intCast(rows), @intCast(topk) }, s);
    defer freeArr(s_raw);
    const s_b = try astypeTo(s_raw, .bfloat16, s);
    defer freeArr(s_b);
    const scores2 = try contiguous(s_b, s);
    defer freeArr(scores2);

    const mrows = mlx.mlx_array_new_data(&[_]i32{@intCast(rows)}, &[_]c_int{1}, 1, .int32);
    defer freeArr(mrows);

    const w_gu = @intFromEnum(gu_code);
    const gu_kern = try moeGuKernel(gu_code, rot_gu < 512);
    const parts = try applyK(gu_kern, &.{ arr(gate.w), gp.prep_rs, gp.prep_osd, gp.prep_dummy, gp.prep_isx, x2, inds2, gp.prep_gw, mrows }, &.{@intCast(rows * topk * (hidden / kr_gu) * 2 * inter)}, .float32, .{ @intCast((rows * topk * (2 * inter / 128) * (hidden / kr_gu)) * 256), 1, 1 }, .{ 256, 1, 1 }, &.{
        .{ "K", @intCast(hidden) }, .{ "KR", @intCast(kr_gu) }, .{ "ROT", @intCast(rot_gu) },
        .{ "REM", @intCast(hidden / 16 % 32) }, .{ "N", @intCast(2 * inter) }, .{ "W", @intCast(w_gu) },
        .{ "WS", @intCast(w_gu) }, .{ "NSEL", @intCast(topk) }, .{ "HAS_SH", 0 },
        .{ "TOPK", @intCast(topk) }, .{ "NE", @intCast(n_exp) },
    }, &.{}, false, s);
    defer freeArr(parts);

    const w_dn = @intFromEnum(dn_code);
    const dn_kern = try moeDnKernel(dn_code, rot_dn < 512);
    const floats: usize = ((rows * hidden / 128) + 3) / 4 * 4 + rows * topk * nsplit_dn * hidden;
    const extra: usize = (4 * floats + (2 * hidden) - 1) / (2 * hidden);
    const full = try applyK(dn_kern, &.{ arr(down.w), dp.prep_rs, dp.prep_osd, dp.prep_isx, dp.prep_dummy, parts, inds2, scores2, mrows, x2 }, &.{ @intCast(rows + extra), @intCast(hidden) }, .bfloat16, .{ @intCast(rows * topk * (hidden / 128) * nsplit_dn * 256), 1, 1 }, .{ 256, 1, 1 }, &.{
        .{ "K", @intCast(inter) }, .{ "KR", @intCast(kr_dn) }, .{ "ROT", @intCast(rot_dn) },
        .{ "REM", @intCast(inter / 16 % 32) }, .{ "N", @intCast(hidden) }, .{ "W", @intCast(w_dn) },
        .{ "WS", @intCast(w_dn) }, .{ "NSEL", @intCast(topk) }, .{ "HAS_SH", 0 },
        .{ "TOPK", @intCast(topk) }, .{ "NE", @intCast(n_exp) }, .{ "NSPG", @intCast(hidden / kr_gu) },
        .{ "HAS_RES", 0 },
    }, &.{.{ "OT", .bfloat16 }}, true, s);
    defer freeArr(full);
    const rows_arr = try sliceRange(full, 0, 0, @intCast(rows), s);
    defer freeArr(rows_arr);
    const y = try reshapeTo(rows_arr, &.{ xs[0], xs[1], xs[2] }, s);
    if (xd == .bfloat16) return y;
    defer freeArr(y);
    return astypeTo(y, xd, s);
}

/// Routed experts through the fused prefill GEMM (oMLX MoEBlock.prefill): GPU-side plan/rotate/gemm/act/combine.
fn swigluPrefill(gate: *const abi.Weight, down: *const abi.Weight, x: A, inds: A, scores: A, s: mlx.mlx_stream) !A {
    const xs = shapeOf(x);
    const rows: usize = @as(usize, @intCast(xs[0])) * @as(usize, @intCast(xs[1]));
    const topk: usize = @intCast(shapeOf(inds)[2]);
    const hidden: usize = @intCast(xs[2]);
    const xd = mlx.mlx_array_dtype(x);
    const gws = shapeOf(arr(gate.w));
    const n_exp: usize = @intCast(gws[0]);
    const inter: usize = @intCast(@divTrunc(gws[1], 2));
    const gu_code = codeOf(gate.bits) orelse return error.BadCode;
    const dn_code = codeOf(down.bits) orelse return error.BadCode;
    const rot_gu: u32 = gate.block;
    const rot_dn: u32 = down.block;
    if (rot_dn >= 512) return error.UnsupportedShape; // ACT_ROTATE_SMALL path only (DS41 rot_dn = 256)

    const gp = try bankPrep(gate, true, s);
    const dp = try bankPrep(down, false, s);

    const x2_raw = try reshapeTo(x, &.{ @intCast(rows), @intCast(hidden) }, s);
    defer freeArr(x2_raw);
    const x2_b = try astypeTo(x2_raw, .bfloat16, s);
    defer freeArr(x2_b);
    const x2 = try contiguous(x2_b, s);
    defer freeArr(x2);
    const i_raw = try reshapeTo(inds, &.{ @intCast(rows), @intCast(topk) }, s);
    defer freeArr(i_raw);
    const i_b = if (mlx.mlx_array_dtype(i_raw) == .uint32) try share(i_raw) else try astypeTo(i_raw, .uint32, s);
    defer freeArr(i_b);
    const inds2 = try contiguous(i_b, s);
    defer freeArr(inds2);
    const s_raw = try reshapeTo(scores, &.{ @intCast(rows), @intCast(topk) }, s);
    defer freeArr(s_raw);
    const s_b = try astypeTo(s_raw, .bfloat16, s);
    defer freeArr(s_b);
    const s2 = try contiguous(s_b, s);
    defer freeArr(s2);

    const p = rows * topk;
    const bm: usize = 16;
    const tmax = (p + bm - 1) / bm + n_exp + 1;
    const flat = try reshapeTo(inds2, &.{@intCast(p)}, s);
    defer freeArr(flat);
    var order_raw = newArr();
    errdefer freeArr(order_raw);
    try chk(mlx.mlx_argsort_axis(&order_raw, flat, 0, s));
    defer freeArr(order_raw);
    const order = try astypeTo(order_raw, .uint32, s);
    defer freeArr(order);
    const sizes = mlx.mlx_array_new_data(&[_]i32{ @intCast(p), @intCast(tmax) }, &[_]c_int{2}, 1, .int32);
    defer freeArr(sizes);
    const plan_out = try applyK2(try moePlanKernel(), &.{ order, flat, sizes }, &.{@intCast(tmax * 4)}, .uint32, &.{@intCast(p)}, .uint32, .{ 1024, 1, 1 }, .{ 1024, 1, 1 }, &.{ .{ "NE", @intCast(n_exp) }, .{ "BM", @intCast(bm) } }, s);
    const tiles = plan_out[0];
    defer freeArr(tiles);
    const inv = plan_out[1];
    defer freeArr(inv);

    const x_view = try viewAs(x2, .uint16, s);
    defer freeArr(x_view);
    const rot_out = try applyK2(try moeRotateKernel(rot_gu < 512), &.{ x_view, gp.prep_isx }, &.{ @intCast(rows), @intCast(hidden) }, .float16, &.{@intCast(rows * (hidden / @min(rot_gu, 512)))}, .float32, .{ @intCast(rows * (rot_gu / 16)), @intCast(hidden / rot_gu), 1 }, .{ @intCast(rot_gu / 16), 1, 1 }, &.{ .{ "K", @intCast(hidden) }, .{ "ROT", @intCast(rot_gu) } }, s);
    const xr = rot_out[0];
    defer freeArr(xr);
    const xsum = rot_out[1];
    defer freeArr(xsum);

    const cf_gu = centreOf(gu_code);
    const cf = mlx.mlx_array_new_data(&[_]f32{ cf_gu, cf_gu }, &[_]c_int{2}, 1, .float32);
    defer freeArr(cf);
    const gemm_gu = try moeGemmKernel(gu_code);
    const gu_out = try applyK(gemm_gu, &.{ arr(gate.w), gp.prep_dummy, xr, xsum, gp.prep_prs, gp.prep_prs, gp.prep_osd, gp.prep_osd, cf, tiles, order, s2, cf }, &.{ @intCast(p), @intCast(2 * inter) }, .uint16, .{ @intCast(2 * inter), @intCast(tmax), 1 }, .{ 128, 1, 1 }, &.{
        .{ "N", @intCast(2 * inter) }, .{ "K", @intCast(hidden) }, .{ "DN", 0 },
        .{ "REM", @intCast(hidden / 16 % 32) }, .{ "XG", @intCast(@min(rot_gu, 512)) },
        .{ "W", @intCast(@intFromEnum(gu_code)) }, .{ "WS", @intCast(@intFromEnum(gu_code)) },
        .{ "NE", @intCast(n_exp) }, .{ "HAS_SH", 0 }, .{ "TOPK1", @intCast(topk) }, .{ "BMT", @intCast(bm) },
    }, &.{}, false, s);
    defer freeArr(gu_out);

    const gu_bf = try viewAs(gu_out, .bfloat16, s);
    defer freeArr(gu_bf);
    const pad: usize = 128;
    const act_out = try applyK2(try moeActKernel(), &.{ gu_bf, order, flat, dp.prep_isx }, &.{ @intCast(p + pad), @intCast(inter) }, .float16, &.{@intCast((p + pad) * (inter / @min(rot_dn, 512)))}, .float32, .{ @intCast(p * (rot_dn / 16)), @intCast(inter / rot_dn), 1 }, .{ @intCast(rot_dn / 16), 1, 1 }, &.{ .{ "K", @intCast(inter) }, .{ "ROT", @intCast(rot_dn) }, .{ "NE", @intCast(n_exp) }, .{ "HAS_SH", 0 } }, s);
    const hr = act_out[0];
    defer freeArr(hr);
    const hs = act_out[1];
    defer freeArr(hs);

    const cf_dn = centreOf(dn_code);
    const cfd = mlx.mlx_array_new_data(&[_]f32{ cf_dn, cf_dn }, &[_]c_int{2}, 1, .float32);
    defer freeArr(cfd);
    const gemm_dn = try moeGemmKernel(dn_code);
    const contrib = try applyK(gemm_dn, &.{ arr(down.w), dp.prep_dummy, hr, hs, dp.prep_prs, dp.prep_prs, dp.prep_osd, dp.prep_osd, cfd, tiles, order, s2, cfd }, &.{ @intCast(p), @intCast(hidden) }, .uint16, .{ @intCast(hidden), @intCast(tmax), 1 }, .{ 128, 1, 1 }, &.{
        .{ "N", @intCast(hidden) }, .{ "K", @intCast(inter) }, .{ "DN", 1 },
        .{ "REM", @intCast(inter / 16 % 32) }, .{ "XG", @intCast(@min(rot_dn, 512)) },
        .{ "W", @intCast(@intFromEnum(dn_code)) }, .{ "WS", @intCast(@intFromEnum(dn_code)) },
        .{ "NE", @intCast(n_exp) }, .{ "HAS_SH", 0 }, .{ "TOPK1", @intCast(topk) }, .{ "BMT", @intCast(bm) },
    }, &.{}, false, s);
    defer freeArr(contrib);

    var res = newArr();
    errdefer freeArr(res);
    try chk(mlx.mlx_zeros(&res, &.{ @intCast(rows), @intCast(hidden) }, 2, .bfloat16, s));
    defer freeArr(res);
    const c_bf = try viewAs(contrib, .bfloat16, s);
    defer freeArr(c_bf);
    const y2 = try applyK(try moeCombineKernel(), &.{ res, c_bf, inv }, &.{ @intCast(rows), @intCast(hidden) }, .bfloat16, .{ @intCast(rows * hidden / 4), 1, 1 }, .{ 256, 1, 1 }, &.{ .{ "N", @intCast(hidden) }, .{ "TOPK1", @intCast(topk) } }, &.{}, false, s);
    defer freeArr(y2);
    const y = try reshapeTo(y2, &.{ xs[0], xs[1], xs[2] }, s);
    if (xd == .bfloat16) return y;
    defer freeArr(y);
    return astypeTo(y, xd, s);
}

/// Dense shared expert SwiGLU: gate x, up x (sibling GEMV in one launch when the
/// t6 decode envelope fits), clamped f32 activation, then down. The same arrays
/// and arithmetic as the trunk's three plugin matmuls plus clampedSwiGLU.
fn denseSwigluImpl(gate: *const abi.Weight, up: *const abi.Weight, down: *const abi.Weight, x: A, limit: i32, s: mlx.mlx_stream) !A {
    const gw = shapeOf(arr(gate.w));
    const uw = shapeOf(arr(up.w));
    const dw = shapeOf(arr(down.w));
    if (gw.len != 2 or uw.len != 2 or dw.len != 2) return error.BadShape;
    const gate_code = codeOf(gate.bits) orelse return error.BadCode;
    const up_code = codeOf(up.bits) orelse return error.BadCode;
    _ = codeOf(down.bits) orelse return error.BadCode;
    const inter: usize = @intCast(gw[0]);
    const hidden: usize = @intCast(dw[0]);
    const k: usize = numelOf(arr(gate.biases)) * 32;
    if (@as(usize, @intCast(uw[0])) != inter or numelOf(arr(up.biases)) * 32 != k) return error.BadShape;
    if (numelOf(arr(down.biases)) * 32 != inter) return error.BadShape;
    if (inter == 0 or hidden == 0 or k == 0) return error.BadShape;
    const xs = shapeOf(x);
    if (xs.len < 1 or xs.len > 9) return error.BadShape;
    if (@as(usize, @intCast(xs[xs.len - 1])) != k) return error.BadShape;
    var rows: usize = 1;
    for (xs[0 .. xs.len - 1]) |d| rows *= @intCast(d);
    if (rows == 0) return error.BadShape;

    const rot: u32 = gate.block;
    const kr: usize = if (k % 512 != 0) k else @min(if (k >= 8192) @as(usize, 2048) else @as(usize, 1024), rot);
    const dual_ok = rows <= 8 and gate_code == .t6 and up_code == .t6 and gate.block == up.block and rot >= 512 and k % 512 == 0 and inter % 128 == 0 and rows * kr <= 10240;
    var owned_g: A = .{ .ctx = null };
    var owned_u: A = .{ .ctx = null };
    defer freeArr(owned_g);
    defer freeArr(owned_u);
    if (dual_ok) {
        const stg = try gemvPrep(gate, s);
        const stu = try gemvPrep(up, s);
        const xb = try astypeTo(x, .bfloat16, s);
        defer freeArr(xb);
        const xc = try contiguous(xb, s);
        defer freeArr(xc);
        const n = 2 * inter;
        const nblk = n / 128;
        const nsplit = k / kr;
        const floats: usize = if (nsplit > 1) (((nblk + 3) / 4) * 4 + nblk * nsplit * rows * 128) else 0;
        const kern = try gemvDualKernel(@intCast(rows));
        const full = try applyK(kern, &.{ arr(gate.w), arr(up.w), xc, stg.signs, stu.signs, stg.rs_dec, stu.rs_dec }, &.{@intCast(rows * n + 2 * floats)}, .bfloat16, .{ @intCast(nblk * nsplit * 256), 1, 1 }, .{ 256, 1, 1 }, &.{
            .{ "N", @intCast(n) }, .{ "K", @intCast(k) }, .{ "KR", @intCast(kr) }, .{ "ROT", @intCast(rot) },
            .{ "REM", @intCast(k / 16 % 32) }, .{ "W", @intCast(@intFromEnum(gate_code)) }, .{ "MT", @intCast(rows) },
            .{ "RT", @intCast(rows) }, .{ "PASSES", 1 }, .{ "N0", @intCast(n) }, .{ "N1", @intCast(inter) }, .{ "N2", @intCast(inter) },
        }, &.{}, floats > 0, s);
        defer freeArr(full);
        const flat = try sliceRange(full, 0, 0, @intCast(rows * n), s);
        defer freeArr(flat);
        const gu = try reshapeTo(flat, &.{ @intCast(rows), @intCast(n) }, s);
        defer freeArr(gu);
        owned_g = try sliceRange(gu, 1, 0, @intCast(inter), s);
        owned_u = try sliceRange(gu, 1, @intCast(inter), @intCast(n), s);
    } else {
        owned_g = try matmulImpl(gate, x, s);
        owned_u = try matmulImpl(up, x, s);
    }
    const act = try clampedAct(owned_g, owned_u, limit, s);
    defer freeArr(act);
    const act_b = try astypeTo(act, .bfloat16, s);
    defer freeArr(act_b);
    const y = try matmulImpl(down, act_b, s);
    defer freeArr(y);
    var sh: [9]c_int = .{ 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    for (xs[0 .. xs.len - 1], 0..) |d, i| sh[i] = d;
    sh[xs.len - 1] = @intCast(hidden);
    return reshapeTo(y, sh[0..xs.len], s);
}

fn swiglu(gate: *const abi.Weight, up: *const abi.Weight, down: *const abi.Weight, x: abi.Array, inds: abi.Array, scores: abi.Array, opts: *const abi.Swiglu, s: abi.Stream, out: *abi.Array) callconv(.c) Verdict {
    if (inds.ctx == null and scores.ctx == null) {
        if (shapeOf(arr(gate.w)).len != 2) return Verdict.refuse(.unsupported, "oqh_ds41: dense swiglu expects dense weights");
        if (shapeOf(arr(gate.biases)).len == 0) return Verdict.refuse(.unsupported, "oqh_ds41: dense swiglu has no isign");
        const y = denseSwigluImpl(gate, up, down, arr(x), opts.limit, .{ .ctx = s.ctx }) catch |e| return failed(e);
        out.* = wrap(y);
        return .ok;
    }
    if (gate.flags != 0 or up.flags != 1 or down.flags != 2) {
        // The dense shared expert: decline so the trunk composes its three matmuls.
        return Verdict.refuse(.unsupported, "oqh_ds41: swiglu takes routed expert banks only");
    }
    const xa = arr(x);
    const xs = shapeOf(xa);
    const rows: usize = if (xs.len >= 2) @as(usize, @intCast(xs[0])) * @as(usize, @intCast(xs[1])) else 0;
    const inter: usize = @intCast(@divTrunc(shapeOf(arr(gate.w))[1], 2));
    const kr_dn: usize = if (inter % 512 != 0) inter else @min(@as(usize, 2048), down.block);
    if (rows >= 1 and rows <= 64 and opts.limit == 10 and kr_dn != 0 and inter / kr_dn == 1 and codeOf(gate.bits) != null and codeOf(down.bits) != null) {
        const y = swigluDecode(gate, down, xa, arr(inds), arr(scores), .{ .ctx = s.ctx }) catch |e| return failed(e);
        out.* = wrap(y);
        return .ok;
    }
    if (rows > 64 and opts.limit == 10 and down.block < 512 and codeOf(gate.bits) != null and codeOf(down.bits) != null) {
        const y = swigluPrefill(gate, down, xa, arr(inds), arr(scores), .{ .ctx = s.ctx }) catch |e| return failed(e);
        out.* = wrap(y);
        return .ok;
    }
    const y = swigluImpl(gate, down, xa, arr(inds), arr(scores), opts.limit, .{ .ctx = s.ctx }) catch |e| return failed(e);
    out.* = wrap(y);
    return .ok;
}

fn swigluImpl(gate: *const abi.Weight, down: *const abi.Weight, x: A, inds: A, scores: A, limit: i32, s: mlx.mlx_stream) !A {
    const gwords = arr(gate.w);
    const gws = shapeOf(gwords);
    if (gws.len != 3 or @mod(gws[1], 2) != 0) return error.BadShape;
    const n_exp: usize = @intCast(gws[0]);
    const inter: usize = @intCast(@divTrunc(gws[1], 2));
    const hidden: usize = @intCast(shapeOf(arr(down.w))[1]);
    const xs = shapeOf(x);
    if (xs.len != 3) return error.BadShape;
    const rows: usize = @as(usize, @intCast(xs[0])) * @as(usize, @intCast(xs[1]));
    const topk: usize = @intCast(shapeOf(inds)[2]);
    const xd = mlx.mlx_array_dtype(x);
    if (rows == 0 or topk == 0) {
        var z = newArr();
        errdefer freeArr(z);
        const sh = [_]c_int{ xs[0], xs[1], xs[2] };
        try chk(mlx.mlx_zeros(&z, &sh, 3, xd, s));
        return z;
    }
    // Host route copy, counting-sorted by expert.
    try chk(mlx.mlx_array_eval(inds));
    const idt = mlx.mlx_array_dtype(inds);
    const slots = rows * topk;
    const ids = try gpa.alloc(u32, slots);
    defer gpa.free(ids);
    if (idt == .uint32) {
        const p = mlx.mlx_array_data_uint32(inds) orelse return error.BadRoute;
        @memcpy(ids, p[0..slots]);
    } else if (idt == .int32) {
        const p = mlx.mlx_array_data_int32(inds) orelse return error.BadRoute;
        for (p[0..slots], ids) |v, *d| d.* = @bitCast(v);
    } else return error.BadRoute;
    const order = try gpa.alloc(u32, slots);
    defer gpa.free(order);
    const inv = try gpa.alloc(u32, slots);
    defer gpa.free(inv);
    const counts = try gpa.alloc(usize, n_exp);
    defer gpa.free(counts);
    @memset(counts, 0);
    for (ids) |e| {
        if (e >= n_exp) return error.BadRoute;
        counts[e] += 1;
    }
    var starts = try gpa.alloc(usize, n_exp);
    defer gpa.free(starts);
    var acc: usize = 0;
    for (counts, 0..) |c, e| {
        starts[e] = acc;
        acc += c;
    }
    const cursor = try gpa.dupe(usize, starts);
    defer gpa.free(cursor);
    for (ids, 0..) |e, slot| {
        order[cursor[e]] = @intCast(slot);
        cursor[e] += 1;
    }
    for (order, 0..) |slot, pos| inv[slot] = @intCast(pos);

    const stream: mlx.mlx_stream = s;
    const x2 = try reshapeTo(x, &.{ @intCast(rows), @intCast(xs[2]) }, stream);
    defer freeArr(x2);
    const xb = try astypeTo(x2, .bfloat16, stream);
    defer freeArr(xb);
    const row_of = try gpa.alloc(u32, slots);
    defer gpa.free(row_of);
    for (order, 0..) |slot, pos| row_of[pos] = slot / @as(u32, @intCast(topk));
    const row_ids = mlx.mlx_array_new_data(row_of.ptr, &.{@intCast(slots)}, 1, .uint32);
    defer freeArr(row_ids);
    const x_sorted = try takeAxis0(xb, row_ids, stream);
    defer freeArr(x_sorted);

    const sc_flat_f32 = blk: {
        const f = try reshapeTo(scores, &.{@intCast(slots)}, stream);
        defer freeArr(f);
        break :blk try astypeTo(f, .float32, stream);
    };
    defer freeArr(sc_flat_f32);
    const ord_ids = mlx.mlx_array_new_data(order.ptr, &.{@intCast(slots)}, 1, .uint32);
    defer freeArr(ord_ids);
    const sc_sorted = try takeAxis0(sc_flat_f32, ord_ids, stream);
    defer freeArr(sc_sorted);

    var parts = std.ArrayList(A).empty;
    defer parts.deinit(gpa);
    defer for (parts.items) |p| freeArr(p);

    const gu_code = codeOf(gate.bits) orelse return error.BadCode;
    const dn_code = codeOf(down.bits) orelse return error.BadCode;
    const gu_isign = arr(gate.biases);
    const dn_isign = arr(down.biases);

    for (0..n_exp) |e| {
        const lo = starts[e];
        const hi = lo + counts[e];
        if (hi == lo) continue;
        const len: usize = hi - lo;
        const gu = try expertSlice(gwords, arr(gate.scales), arr(gate.side), e, 2 * inter, stream);
        defer freeArr(gu.w);
        defer freeArr(gu.rs);
        defer freeArr(gu.os);
        const gu_is = try expertIsign(gu_isign, e, hidden, stream);
        defer freeArr(gu_is);
        const w_gu = try expandWeight(gu_code, gu.w, gu.rs, gu.os, gu_is, hidden, gate.block, stream);
        defer freeArr(w_gu);
        const w_gu_t = try transpose2d(w_gu, stream);
        defer freeArr(w_gu_t);
        const xrows_raw = try sliceRange(x_sorted, 0, @intCast(lo), @intCast(hi), stream);
        defer freeArr(xrows_raw);
        const xrows = try contiguous(xrows_raw, stream);
        defer freeArr(xrows);
        const gu_out = try matmul2(xrows, w_gu_t, stream);
        defer freeArr(gu_out);
        const g_raw = try sliceRange(gu_out, 1, 0, @intCast(inter), stream);
        defer freeArr(g_raw);
        const g = try contiguous(g_raw, stream);
        defer freeArr(g);
        const u_raw = try sliceRange(gu_out, 1, @intCast(inter), @intCast(2 * inter), stream);
        defer freeArr(u_raw);
        const u = try contiguous(u_raw, stream);
        defer freeArr(u);
        const act = try clampedAct(g, u, limit, stream);
        defer freeArr(act);
        const act_b = try astypeTo(act, .bfloat16, stream);
        defer freeArr(act_b);

        const dn = try expertSlice(arr(down.w), arr(down.scales), arr(down.side), e, hidden, stream);
        defer freeArr(dn.w);
        defer freeArr(dn.rs);
        defer freeArr(dn.os);
        const dn_is = try expertIsign(dn_isign, e, inter, stream);
        defer freeArr(dn_is);
        const w_dn = try expandWeight(dn_code, dn.w, dn.rs, dn.os, dn_is, inter, down.block, stream);
        defer freeArr(w_dn);
        const w_dn_t = try transpose2d(w_dn, stream);
        defer freeArr(w_dn_t);
        const y_b = try matmul2(act_b, w_dn_t, stream);
        defer freeArr(y_b);
        const y_f = try astypeTo(y_b, .float32, stream);
        defer freeArr(y_f);
        const sc_raw = try sliceRange(sc_sorted, 0, @intCast(lo), @intCast(hi), stream);
        defer freeArr(sc_raw);
        const sc_col_raw = try reshapeTo(sc_raw, &.{ @intCast(len), 1 }, stream);
        defer freeArr(sc_col_raw);
        const sc_col = try contiguous(sc_col_raw, stream);
        defer freeArr(sc_col);
        const y = blk2: {
            var prod = newArr();
            errdefer freeArr(prod);
            try chk(mlx.mlx_multiply(&prod, y_f, sc_col, stream));
            break :blk2 prod;
        };
        try parts.append(gpa, y);
    }

    const cat_vec = mlx.mlx_vector_array_new_data(parts.items.ptr, parts.items.len);
    defer _ = mlx.mlx_vector_array_free(cat_vec);
    var sorted_out = newArr();
    errdefer freeArr(sorted_out);
    try chk(mlx.mlx_concatenate_axis(&sorted_out, cat_vec, 0, stream));
    defer freeArr(sorted_out);
    const inv_ids = mlx.mlx_array_new_data(inv.ptr, &.{@intCast(slots)}, 1, .uint32);
    defer freeArr(inv_ids);
    const y_slots = try takeAxis0(sorted_out, inv_ids, stream);
    defer freeArr(y_slots);
    const y3 = try reshapeTo(y_slots, &.{ @intCast(rows), @intCast(topk), @intCast(hidden) }, stream);
    defer freeArr(y3);
    var summed = newArr();
    errdefer freeArr(summed);
    try chk(mlx.mlx_sum_axis(&summed, y3, 1, false, stream));
    defer freeArr(summed);
    const y2 = try reshapeTo(summed, &.{ xs[0], xs[1], xs[2] }, stream);
    if (xd == .float32) return y2;
    defer freeArr(y2);
    return astypeTo(y2, xd, stream);
}

pub fn conformanceFixture(a: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    _ = a;
    return .{
        .files = &.{.{ .name = "config.json", .bytes = "{\"model_type\":\"deepseek_v41\",\"omlx_oqh\":{\"version\":2,\"tensors\":{}}}" }},
        .block = "{\"quant_method\":\"oqh_trellis_ds41\",\"format_version\":2}",
    };
}

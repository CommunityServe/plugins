//! MLX's fused NAX GEMM (steel/gemm/kernels/steel_gemm_fused_nax.h `gemm`, MLX 0.32.3) at nt as one custom kernel:
//! y f32 [M, N] = a [M, K] b [N, K]^T over the operands' stored float types (each element static_cast to the MMA's type
//! as it loads, the values astype makes), the accumulators rounded to `out_r` and widened. At every tile `admitted` takes
//! (whole 16-row fragments, N pairs of 16 columns, BK whole SK 32 steps), each output's k order is MLX's, so the words
//! are MLX's regular kernel's (`mlxRegular`: where MLX itself runs it rather than its split K). `blocked` sums each BK
//! block apart and adds the blocks (KBLK). Moved unchanged from mlx-serve's deepseek_v41/prompt/gate_gemm.zig.
//!
//! Imports from the consumer's `sdk`: `mlx` and `nax_host.steel` (MLX's steel NAX headers: defines, type_traits,
//! integral_constant, nax).

const std = @import("std");
const sdk = @import("../sdk.zig");
const mlx = sdk.mlx;
const steel = sdk.nax_host.steel;

const A = mlx.mlx_array;

pub const Tile = struct { bm: u16, bn: u16, bk: u16, wm: u8, wn: u8, swz: u8 };

/// hgf3u's pick (w-hgf3u-20261103-1359): the widening launch at this tile.
pub const tile: Tile = .{ .bm = 64, .bn = 128, .bk = 256, .wm = 2, .wn = 4, .swz = 1 };

/// Exact by construction: each simdgroup's tile whole 16-row fragments and N pairs (SN a multiple of 32: the MMA's
/// 16 x 32 pairs as MLX's), BK whole SK 32 steps, within 1,024 threads.
pub fn admitted(t: Tile) bool {
    if (t.wm == 0 or t.wn == 0 or t.bm % t.wm != 0 or t.bn % t.wn != 0) return false;
    const sm = t.bm / t.wm;
    const sn = t.bn / t.wn;
    return sm % 16 == 0 and sn % 32 == 0 and t.bk % 32 == 0 and t.bk > 0 and @as(u32, t.wm) * t.wn * 32 <= 1024 and t.swz <= 4;
}

comptime {
    if (!admitted(tile)) @compileError("mlx_gemm: the tile is not exact by construction");
}

/// Whether MLX runs [m, k] x [k, n] on its regular fused NAX kernel, not its split K (turboexl3's `pgemm.mlxRegular`).
pub fn mlxRegular(m: u32, n: u32, k: u32) bool {
    const mx = @max(m, n);
    return !(k >= 3 * mx or (mx <= 1024 and k > 2 * mx));
}

fn kept(line: []const u8) bool {
    return !std.mem.startsWith(u8, line, "#pragma once") and !std.mem.startsWith(u8, line, "#include \"mlx/");
}

/// turboexl3's steel.zig `inlined`: `texts` in order, one line at a time, without the include guards and MLX's own
/// includes.
fn inlined(comptime texts: []const []const u8) []const u8 {
    comptime {
        @setEvalBranchQuota(20_000_000);
        var n: usize = 0;
        for (texts) |text| {
            var it = std.mem.splitScalar(u8, text, '\n');
            while (it.next()) |line| {
                if (kept(line)) n += line.len + 1;
            }
        }
        var out: [n]u8 = undefined;
        var at: usize = 0;
        for (texts) |text| {
            var it = std.mem.splitScalar(u8, text, '\n');
            while (it.next()) |line| {
                if (!kept(line)) continue;
                @memcpy(out[at..][0..line.len], line);
                out[at + line.len] = '\n';
                at += line.len + 1;
            }
        }
        const final = out;
        return &final;
    }
}

fn sentinel(comptime s: []const u8) [:0]const u8 {
    comptime {
        var buf: [s.len:0]u8 = undefined;
        @memcpy(buf[0..s.len], s);
        const final = buf;
        return &final;
    }
}

/// pg2's arrangement: MLX's steel NAX headers (the kit's), the loop, then MLX's kernel attribute on the generated
/// definition (`[[kernel]]` becomes `[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]]`); the body's last line
/// undefines the macro, so the explicit instantiation MLX appends keeps its plain `[[kernel]]`.
pub const header: [:0]const u8 = sentinel(inlined(&.{ steel.defines, steel.type_traits, steel.integral_constant, steel.nax }) ++ "using namespace mlx::steel;\n" ++ @embedFile("mlx_gemm_loop.metal") ++ "\n#define kernel kernel, max_total_threads_per_threadgroup(WM * WN * 32)\n");
pub const body: [:0]const u8 = sentinel(@embedFile("mlx_gemm_nt.metal") ++ "\n#undef kernel\n");

var kern: ?mlx.mlx_fast_metal_kernel = null;

fn kernel() !mlx.mlx_fast_metal_kernel {
    if (kern) |k| return k;
    const ins = [_][*:0]const u8{ "a", "b" };
    const outs = [_][*:0]const u8{"y"};
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("tnx_mlx_gemm_nt", iv, ov, body.ptr, header.ptr, true, false);
    if (k.ctx == null) return error.TurboNaxKernelRefused;
    kern = k;
    return k;
}

/// A type the launch reads and widens to float exactly as astype does (`static_cast<float>`).
fn floatType(dt: mlx.mlx_dtype) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

/// `a` [M, K] and `b` [N, K] (2-D, K equal, each in a float type of its own): (M, N, K); null otherwise.
pub fn shapeOf(a: A, b: A) ?[3]u32 {
    if (!floatType(mlx.mlx_array_dtype(a)) or !floatType(mlx.mlx_array_dtype(b))) return null;
    const as_ = mlx.getShape(a);
    const bs = mlx.getShape(b);
    if (as_.len != 2 or bs.len != 2 or as_[1] != bs[1] or as_[0] < 1 or bs[0] < 1 or as_[1] < 1) return null;
    return .{ @intCast(as_[0]), @intCast(bs[0]), @intCast(as_[1]) };
}

/// The launch at tile `t`: y f32 [M, N] = a [M, K] b [N, K]^T, the MMA in `mma`, the accumulators rounded to `out_r` and
/// widened, MLX's grid (tiles_n << swz by ceil(tiles_m >> swz) threadgroups) in MLX's threadgroup shape (32, WN, WM);
/// lazy, the caller owns y.
pub fn launch(s: mlx.mlx_stream, a: A, b: A, mma: mlx.mlx_dtype, out_r: mlx.mlx_dtype, t: Tile, mnk: [3]u32, blocked: bool) !A {
    if (sdk.zeroMlxEnabled()) {
        // Bypass `mlx_steel_sources` completely under Zero-MLX: 100% hand-written Quicksilver Metal 4 NAX.
        // Honor `mma == .float32` when both operands share a lower float dtype (qsGemmNtWiden uses shared dtype's MMA).
        var a_in = a;
        var b_in = b;
        var a_cast = mlx.mlx_array_new();
        defer if (a_cast.ctx != null) {
            _ = mlx.mlx_array_free(a_cast);
        };
        var b_cast = mlx.mlx_array_new();
        defer if (b_cast.ctx != null) {
            _ = mlx.mlx_array_free(b_cast);
        };
        const dt_a = mlx.mlx_array_dtype(a);
        const dt_b = mlx.mlx_array_dtype(b);
        if (mma == .float32 and dt_a == dt_b and dt_a != .float32) {
            try mlx.check(mlx.mlx_astype(&a_cast, a, .float32, s));
            try mlx.check(mlx.mlx_astype(&b_cast, b, .float32, s));
            a_in = a_cast;
            b_in = b_cast;
        }
        var y = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y);
        try mlx.check(sdk.qsGemmNtWiden(&y, a_in, b_in, if (blocked) t.bk else 0, s));
        if (out_r != .float32) {
            var rounded = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rounded);
            try mlx.check(mlx.mlx_astype(&rounded, y, out_r, s));
            var widened = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(widened);
            try mlx.check(mlx.mlx_astype(&widened, rounded, .float32, s));
            _ = mlx.mlx_array_free(y);
            return widened;
        }
        return y;
    }
    const m, const n, const kd = mnk;
    const swz: u32 = @as(u32, 1) << @intCast(t.swz);
    const tiles_m = (m + t.bm - 1) / t.bm;
    const tiles_n = (n + t.bn - 1) / t.bn;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const ys = [_]c_int{ @intCast(m), @intCast(n) };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &ys, ys.len, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @intCast(tiles_n * swz * 32), @intCast(((tiles_m + swz - 1) / swz) * t.wn), @intCast(t.wm)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, @intCast(t.wn), @intCast(t.wm)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", mma));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TA", mlx.mlx_array_dtype(a)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TB", mlx.mlx_array_dtype(b)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OUT_R", out_r));
    const ints = [_]struct { [*:0]const u8, u32 }{
        .{ "BM", t.bm },                         .{ "BN", t.bn },                         .{ "BK", t.bk },
        .{ "WM", t.wm },                         .{ "WN", t.wn },                         .{ "SWZ", t.swz },
        .{ "AM", @intFromBool(m % t.bm == 0) }, .{ "AN", @intFromBool(n % t.bn == 0) }, .{ "AK", @intFromBool(kd % t.bk == 0) },
        .{ "KBLK", @intFromBool(blocked) },
    };
    for (ints) |p| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, p[0], @intCast(p[1])));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ a, b }, 2);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try kernel(), iv, cfg, s));
    var y = mlx.mlx_array_new();
    mlx.check(mlx.mlx_vector_array_get(&y, ov, 0)) catch |e| {
        _ = mlx.mlx_array_free(y);
        return e;
    };
    return y;
}

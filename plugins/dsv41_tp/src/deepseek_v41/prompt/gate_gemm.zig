//! The wide router's logits as one launch of MLX's fused NAX GEMM body at this machine's tile.
//!
//! The model's `gateLogits` past the decode width is `matmul(astype(x, f32), transpose(astype(gate_w, f32)))`: two casts
//! and MLX's NAX matmul. This runs the chain as one launch: MLX's fused NAX GEMM kernel (steel_gemm_fused_nax.h `gemm`,
//! MLX 0.32.3: kernels/gate_gemm_nt.metal) and its gemm_loop (kernels/gate_gemm_loop.metal: verbatim but A's and B's memory
//! types), reading x and gate_w as stored and widening each element as it loads. Every output's k order is MLX's whatever
//! the tile, so the words are the chain's. A call is taken only where MLX runs its regular kernel on the NAX path;
//! elsewhere (fewer rows, its split K, other shapes or types) the chain runs.
//! copied_from: mlx-serve src/plugins/deepseek_v41/prompt/gate_gemm.zig at 60ae12c3 (trimmed).

const std = @import("std");
const kernelSource = @import("../../kernel_text.zig").source;
const mlx = @import("mlx_serve").mlx;
const steel = @import("mlx_steel_sources");

const A = mlx.mlx_array;

const dense = @import("dense_tiles.zig");
pub const Tile = dense.Tile;

/// The widening launch's tile.
pub const tile: Tile = .{ .bm = 64, .bn = 128, .bk = 256, .wm = 2, .wn = 4, .swz = 1 };

/// Logs a schedule's first launch.
pub fn note(comptime name: []const u8, m: usize, n: usize, k: usize) void {
    const once = struct {
        const of = name;
        var logged = false;
    };
    if (once.logged) return;
    once.logged = true;
    @import("mlx_serve").log.info("[dsv41] {s} engaged for M={d} N={d} K={d}\n", .{ once.of, m, n, k });
}

/// Exact by construction: each simdgroup's tile whole 16-row fragments and N pairs (SN a multiple of 32: the MMA's
/// 16 x 32 pairs as MLX's), BK whole SK 32 steps, within 1,024 threads.
pub fn admitted(t: Tile) bool {
    if (t.wm == 0 or t.wn == 0 or t.bm % t.wm != 0 or t.bn % t.wn != 0) return false;
    const sm = t.bm / t.wm;
    const sn = t.bn / t.wn;
    return sm % 16 == 0 and sn % 32 == 0 and t.bk % 32 == 0 and t.bk > 0 and @as(u32, t.wm) * t.wn * 32 <= 1024 and t.swz <= 4;
}

comptime {
    if (!admitted(tile)) @compileError("invalid router tile");
    if (!admitted(dense.wq_b) or dense.wq_b.bm / dense.wq_b.wm != 32 or dense.wq_b.bn / dense.wq_b.wn != 32) @compileError("invalid wq_b tile");
}

pub const mlxRegular = dense.mlxRegular;

fn kept(line: []const u8) bool {
    return !std.mem.startsWith(u8, line, "#pragma once") and !std.mem.startsWith(u8, line, "#include \"mlx/");
}

/// `texts` in order, one line at a time, without the include guards and MLX's own
/// includes.
pub fn inlined(comptime texts: []const []const u8) []const u8 {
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

pub fn sentinel(comptime s: []const u8) [:0]const u8 {
    comptime {
        var buf: [s.len:0]u8 = undefined;
        @memcpy(buf[0..s.len], s);
        const final = buf;
        return &final;
    }
}

/// MLX's steel NAX headers (the kit's), the loop, then MLX's kernel attribute on the generated
/// definition (`[[kernel]]` becomes `[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]]`); the body's last line
/// undefines the macro, so the explicit instantiation MLX appends keeps its plain `[[kernel]]`.
pub const header: [:0]const u8 = sentinel(inlined(&.{ steel.defines, steel.type_traits, steel.integral_constant, steel.nax }) ++ "using namespace mlx::steel;\n" ++ kernelSource("plugins/deepseek_v41/kernels/gate_gemm_loop.metal") ++ "\n#define kernel kernel, max_total_threads_per_threadgroup(WM * WN * 32)\n");
pub const dense_header: [:0]const u8 = sentinel("#define DSV41_DENSE_BF16 1\n" ++ header);
pub const body: [:0]const u8 = sentinel(kernelSource("plugins/deepseek_v41/kernels/gate_gemm_nt.metal") ++ "\n#undef kernel\n");
/// The dense launch's body with the prompt MoE's combine after its store
/// (kernels/combine_epi.metal), over `a`, `b`, the routed rows `dn` and their order `inv` (template `TOPK`).
pub const combine_body: [:0]const u8 = sentinel(kernelSource("plugins/deepseek_v41/kernels/gate_gemm_nt.metal") ++ kernelSource("plugins/deepseek_v41/kernels/combine_epi.metal") ++ "\n#undef kernel\n");
pub const combine_ins = [_][*:0]const u8{ "a", "b", "dn", "inv" };

/// The router's bf16 rows and f16 weights go to the unit in their own types
/// (gate_gemm_loop.metal `DSV41_ROUTER_MEM16`, memory-fed 32-deep calls).
pub const gate16_header: [:0]const u8 = sentinel("#define DSV41_ROUTER_MEM16 1\n" ++ header);

const Kind = enum { gate, dense, combine, sums };
var kernels: [4]?mlx.mlx_fast_metal_kernel = @splat(null);

fn kernel(kind: Kind) !mlx.mlx_fast_metal_kernel {
    const slot = &kernels[@backingInt(kind)];
    if (slot.*) |k| return k;
    const ins: []const [*:0]const u8 = if (kind == .combine) &combine_ins else &.{ "a", "b" };
    const outs = [_][*:0]const u8{"y"};
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const name: [*:0]const u8 = switch (kind) {
        .gate => "dsv41tp_gate16_gemm",
        .dense => "dsv41tp_dense_gemm",
        .combine => "dsv41tp_combine_epi_gemm",
        .sums => "dsv41tp_sums_gemm",
    };
    const hdr: [*:0]const u8 = switch (kind) {
        .gate => gate16_header.ptr,
        .dense, .combine => dense_header.ptr,
        .sums => header.ptr,
    };
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, if (kind == .combine) combine_body.ptr else body.ptr, hdr, true, false);
    if (k.ctx == null) return error.GateGemmKernel;
    slot.* = k;
    return k;
}

/// A type the launch reads and widens to float exactly as astype does (`static_cast<float>`).
fn floatType(dt: mlx.mlx_dtype) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

/// `a` [M, K] and `b` [N, K] (2-D, K equal, each in a float type of its own): (M, N, K); null otherwise.
fn shapeOf(a: A, b: A) ?[3]u32 {
    if (!floatType(mlx.mlx_array_dtype(a)) or !floatType(mlx.mlx_array_dtype(b))) return null;
    const as_ = mlx.getShape(a);
    const bs = mlx.getShape(b);
    if (as_.len != 2 or bs.len != 2 or as_[1] != bs[1] or as_[0] < 1 or bs[0] < 1 or as_[1] < 1) return null;
    return .{ @intCast(as_[0]), @intCast(bs[0]), @intCast(as_[1]) };
}

/// `a` [M, K] by `b` [N, K], both bf16, as MLX's regular NAX GEMM. Each simdgroup accumulates its 32 x 32 tile in f32.
pub fn launch(s: mlx.mlx_stream, a: A, b: A, t: Tile, mnk: [3]u32) !A {
    return launchWith(s, try kernel(.dense), &.{ a, b }, .bfloat16, .bfloat16, t, mnk, null);
}

/// The same product with its f32 sums as they are, `[M, N]`: MLX's regular launch before it rounds them to bf16.
pub fn launchSums(s: mlx.mlx_stream, a: A, b: A, mnk: [3]u32) !A {
    return launchWith(s, try kernel(.sums), &.{ a, b }, .bfloat16, .float32, combineTile(mnk[0], mnk[1]), mnk, null);
}

/// The bf16 launch of `a` [M, K] by `b` [N, K] whose store then adds, to each output,
/// the `topk` routed rows of `dn` [M topk, N] that `inv` [M topk] names, as moe_combine.metal adds them to the shared
/// expert's output (kernels/combine_epi.metal): `[M, N]` bf16, the combine's words.
pub fn launchCombine(s: mlx.mlx_stream, a: A, b: A, dn: A, inv: A, t: Tile, mnk: [3]u32, topk: u32) !A {
    return launchWith(s, try kernel(.combine), &.{ a, b, dn, inv }, .bfloat16, .bfloat16, t, mnk, topk);
}

/// The combine launch's tile: MLX's own pick on the Ultra (`steel_matmul_regular_axpby_nax`: 64 x 128 rows by
/// columns, 128 x 64 where N > M, K step 512). Words do not depend on it.
pub fn combineTile(m: usize, n: usize) Tile {
    return if (n > m) .{ .bm = 128, .bn = 64, .bk = 512, .wm = 4, .wn = 2, .swz = 2 } else .{ .bm = 64, .bn = 128, .bk = 512, .wm = 2, .wn = 4, .swz = 0 };
}

fn launchWith(s: mlx.mlx_stream, kern: mlx.mlx_fast_metal_kernel, ins: []const A, mma: mlx.mlx_dtype, out: mlx.mlx_dtype, t: Tile, mnk: [3]u32, topk: ?u32) !A {
    const m, const n, const kd = mnk;
    const swz: u32 = @as(u32, 1) << @intCast(t.swz);
    const tiles_m = (m + t.bm - 1) / t.bm;
    const tiles_n = (n + t.bn - 1) / t.bn;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const ys = [_]c_int{ @intCast(m), @intCast(n) };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &ys, ys.len, out));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @intCast(tiles_n * swz * 32), @intCast(((tiles_m + swz - 1) / swz) * t.wn), @intCast(t.wm)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, @intCast(t.wn), @intCast(t.wm)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", mma));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TA", mlx.mlx_array_dtype(ins[0])));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TB", mlx.mlx_array_dtype(ins[1])));
    if (out == .float32) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OUT_R", .float32));
    const ints = [_]struct { [*:0]const u8, u32 }{
        .{ "BM", t.bm },                        .{ "BN", t.bn },                        .{ "BK", t.bk },
        .{ "WM", t.wm },                        .{ "WN", t.wn },                        .{ "SWZ", t.swz },
        .{ "AM", @intFromBool(m % t.bm == 0) }, .{ "AN", @intFromBool(n % t.bn == 0) }, .{ "AK", @intFromBool(kd % t.bk == 0) },
    };
    for (ints) |p| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, p[0], @intCast(p[1])));
    if (topk) |kk| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOPK", @intCast(kk)));
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var y = mlx.mlx_array_new();
    mlx.check(mlx.mlx_vector_array_get(&y, ov, 0)) catch |e| {
        _ = mlx.mlx_array_free(y);
        return e;
    };
    return y;
}

/// The router's f32 logits [rows, E] for x [rows, K] by gate_w [E, K] (each in its stored float type: x bf16 and gate_w
/// f16 on the pack) as the launch (lazy, the caller owns them); null where it declines (fewer rows than MLX's
/// regular kernel takes, other shapes or types: the chain).
pub fn router(s: mlx.mlx_stream, x: A, w: A) !?A {
    return routerForRows(s, x, w, null);
}

/// A row partition changes only M. Run the same f32 accumulation as
/// the unsliced regular launch even if MLX would split K at local M.
/// Where the original split K, the caller must gather before routing.
pub fn routerForRows(s: mlx.mlx_stream, x: A, w: A, rows: ?u32) !?A {
    const mnk = shapeOf(x, w) orelse return null;
    if (!mlxRegular(rows orelse mnk[0], mnk[1], mnk[2])) return null;
    return try launchWith(s, try kernel(.gate), &.{ x, w }, .float32, .float32, tile, mnk, null);
}

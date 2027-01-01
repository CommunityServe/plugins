//! The launches at the end of a lone row's step, each in place of a chain of MLX's: the last collapse with the final norm, the rank's
//! best token, the token of all ranks' bests, and the drafter's main row off its target layers' streams. The same words as the chains.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const dsv41 = @import("../deepseek_v41.zig");
const in_proj = @import("in_proj.zig");

const A = mlx.mlx_array;
const Scope = dsv41.Scope;
const none = A{ .ctx = null };

/// `rms_norm`'s order of adding the simdgroups' sums, where the attention input's stage adds them one by one.
pub const LAST_SOURCE = dsv41.patched(in_proj.STAGE_SOURCE,
    \\float tot = 0.0f;
    \\for (int g = 0; g < NSG; ++g) tot += ps[g];
, "const float tot = simd_sum(lane < uint(NSG) ? ps[lane] : 0.0f);");

/// The first of the highest scores and its column, both f32. A thread reads four neighbours at a time.
pub const BEST_SOURCE =
    \\constexpr uint NT = 1024;
    \\const uint t = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\threadgroup float tops[32];
    \\threadgroup uint ats[32];
    \\float top = -INFINITY;
    \\uint at = 4 * t;
    \\for (uint n = 4 * t; n < uint(N); n += 4 * NT) for (uint i = n; i < metal::min(n + 4, uint(N)); ++i) {
    \\  float v = float(logits[i]);
    \\  if (MASKED && blocked[LO + i] != 0) v = -INFINITY;
    \\  if (v > top) { top = v; at = i; }
    \\}
    \\float high = simd_max(top);
    \\uint first = simd_min(top == high ? at : 0xffffffffu);
    \\if (lane == 0) { tops[sg] = high; ats[sg] = first; }
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0) {
    \\  const uint groups = simdgroups_per_threadgroup;
    \\  top = lane < groups ? tops[lane] : -INFINITY;
    \\  at = lane < groups ? ats[lane] : 0xffffffffu;
    \\  high = simd_max(top);
    \\  first = simd_min(top == high ? at : 0xffffffffu);
    \\  if (lane == 0) { best[0] = high; best[1] = float(first); }
    \\}
;

/// The ranks' bests in rank order: the first rank of the highest score, its column as the vocabulary's id.
pub const TOKEN_SOURCE =
    \\int rank = 0;
    \\for (int r = 1; r < SIZE; ++r) if (bests[2 * r] > bests[2 * rank]) rank = r;
    \\id[0] = int(bests[2 * rank + 1]) + rank * ROWS;
;

/// Each stream's mean over its copies, side by side.
pub const MAIN_SOURCE =
    \\const uint t = thread_position_in_grid.x, k = t / uint(D / 8), at = 8 * (t % uint(D / 8));
    \\const device T* x = k == 0 ? x0 : k == 1 ? x1 : x2;
    \\for (uint i = at; i < at + 8; ++i) {
    \\  float s = 0.0f;
    \\  for (uint j = 0; j < uint(HC); ++j) s += float(x[j * D + i]);
    \\  mains[k * D + i] = T(s * (1.0f / HC));
    \\}
;

/// The drafter's target layers one launch takes.
pub const targets = 3;

pub const BEST_INS = [_][*:0]const u8{ "logits", "blocked" };
pub const TOKEN_INS = [_][*:0]const u8{"bests"};
pub const MAIN_INS = [_][*:0]const u8{ "x0", "x1", "x2" };

pub const Kernels = struct {
    last: mlx.mlx_fast_metal_kernel,
    best: mlx.mlx_fast_metal_kernel,
    token: mlx.mlx_fast_metal_kernel,
    main: mlx.mlx_fast_metal_kernel,

    pub fn build() !Kernels {
        return .{
            .last = try dsv41.buildKernel("dsv41tp_dec_last", &in_proj.STAGE_INS, &in_proj.STAGE_OUTS, LAST_SOURCE, in_proj.HEADER),
            .best = try dsv41.buildKernel("dsv41tp_dec_best", &BEST_INS, &.{"best"}, BEST_SOURCE, ""),
            .token = try dsv41.buildKernel("dsv41tp_dec_token", &TOKEN_INS, &.{"id"}, TOKEN_SOURCE, ""),
            .main = try dsv41.buildKernel("dsv41tp_dec_main", &MAIN_INS, &.{"mains"}, MAIN_SOURCE, ""),
        };
    }

    pub fn deinit(k: Kernels) void {
        for ([_]mlx.mlx_fast_metal_kernel{ k.last, k.best, k.token, k.main }) |h| _ = mlx.mlx_fast_metal_kernel_free(h);
    }
};

fn ci(v: usize) c_int {
    return @intCast(v);
}

pub fn is(x: A, dt: mlx.mlx_dtype, shape: []const usize) bool {
    if (mlx.mlx_array_dtype(x) != dt) return false;
    const have = mlx.getShape(x);
    if (have.len != shape.len) return false;
    for (have, shape) |h, w| if (h != ci(w)) return false;
    return true;
}

/// Whether `mask` says of each column of `part` whether it is blocked.
pub fn covers(mask: A, part: *const dsv41.HeadPart) bool {
    return mlx.mlx_array_dtype(mask) == .bool_ and mlx.getShape(mask).len == 1 and mlx.getShape(mask)[0] >= ci(part.hi);
}

pub const Out = struct { shape: [2]usize, dims: usize = 2, dt: mlx.mlx_dtype };

pub fn launch(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, ins: []const A, out: Out, threads: usize, group: usize, ints: anytype) !A {
    return (try launches(1, sc, kern, ins, .{out}, threads, group, ints))[0];
}

/// `launch` of a kernel with `n` outputs.
pub fn launches(comptime n: usize, sc: *Scope, kern: mlx.mlx_fast_metal_kernel, ins: []const A, outs: [n]Out, threads: usize, group: usize, ints: anytype) ![n]A {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for (outs) |out| {
        const shape = [_]c_int{ ci(out.shape[0]), ci(out.shape[1]) };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, out.dims, out.dt));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(threads), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(group), 1, 1));
    inline for (ints) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var ys: [n]A = undefined;
    for (&ys, 0..) |*o, i| {
        var y = mlx.mlx_array_new();
        o.* = try sc.res(mlx.mlx_vector_array_get(&y, ov, i), &y);
    }
    return ys;
}

/// The normed collapse `[1, D]` of the stream `x` `[1, 4, D]` with the mix `pre` `[1, 4]`. Null: not served.
pub fn last(sc: *Scope, m: *const dsv41.Dsv41Model, kern: mlx.mlx_fast_metal_kernel, x: A, pre: A) !?A {
    const d = m.cfg.hidden_size;
    // MLX adds by simdgroups only above 4096 values; one threadgroup holds D / 8 threads.
    if (d <= 4096 or d > 8192 or d % 256 != 0) return null;
    if (!is(x, .bfloat16, &.{ 1, 4, d }) or !is(pre, .float32, &.{ 1, 4 }) or !is(m.norm, .bfloat16, &.{d})) return null;
    return try launch(sc, kern, &.{ x, pre, m.norm, try dsv41.hcEps(sc, m) }, .{ .shape = .{ 1, d }, .dt = .bfloat16 }, d / 8, d / 8, .{.{ "D", d }});
}

/// `dspark.localBest` of one row of `logits` `[1, part.rows]`, bf16 or f32. Null: not served.
pub fn best(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, part: *const dsv41.HeadPart, logits: A, mask: A) !?A {
    const n = part.hi - part.lo;
    if (n < 1024 or !(is(logits, .bfloat16, &.{ 1, part.rows }) or is(logits, .float32, &.{ 1, part.rows }))) return null;
    const masked = mask.ctx != null;
    if (masked and !covers(mask, part)) return null;
    // Without a mask the kernel does not read its second input.
    return try launch(sc, kern, &.{ logits, if (masked) mask else logits }, .{ .shape = .{ 1, 2 }, .dt = .float32 }, 1024, 1024, .{ .{ "N", n }, .{ "LO", part.lo }, .{ "MASKED", @as(usize, @intFromBool(masked)) } });
}

/// `dspark.rankBest` of one row's gathered bests `[size, 2]`. Null: not served.
pub fn token(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, part: *const dsv41.HeadPart, bests: A) !?A {
    if (part.size < 2 or !is(bests, .float32, &.{ part.size, 2 })) return null;
    return try launch(sc, kern, &.{bests}, .{ .shape = .{ 1, 0 }, .dims = 1, .dt = .int32 }, 1, 1, .{ .{ "SIZE", part.size }, .{ "ROWS", part.rows } });
}

/// Whether `mainRows` serves this model's lone rows.
pub fn servesMain(m: *const dsv41.Dsv41Model, count: usize) bool {
    return count == targets and m.act == .bfloat16 and m.cfg.hidden_size % 256 == 0;
}

/// `dspark.mainRow` of each stream `[1, 4, D]`, joined: `[1, 3 * D]`.
pub fn mainRows(sc: *Scope, m: *const dsv41.Dsv41Model, kern: mlx.mlx_fast_metal_kernel, xs: []const A) !A {
    const d = m.cfg.hidden_size;
    for (xs) |x| if (!is(x, .bfloat16, &.{ 1, m.cfg.dsv4_hc_mult, d })) return error.MainRowShape;
    return launch(sc, kern, xs, .{ .shape = .{ 1, targets * d }, .dt = .bfloat16 }, targets * d / 8, 32, .{ .{ "D", d }, .{ "HC", m.cfg.dsv4_hc_mult } });
}

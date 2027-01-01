//! `Model.sparse_sk` (`Options.sparse_sk`): the sparse attention route's (`Model.attn_sparse`) prompt attention core on
//! one kernel per layer kind (`kernels/sparse_sk.metal`), at the composed f32 route's precision: each query reads only
//! the cached rows it may see, by row (never gathered), with an online exp2 softmax in f32 that starts at the head's
//! sink; the scores and PV on the tensor units with f32 q, keys, values and P in exactly the form MLX's own f32 matmul
//! takes there under its TF32 default (matmul2d with relaxed precision on float operands, f32 accumulate). Where MLX
//! would not run its f32 matmuls that way (no tensor units, or `MLX_ENABLE_TF32=0`) the kernel is not used.
//! The modes (`Mode`): an indexed layer past the threshold reads the indexer's rows (`idx`, 2048 slots at Hy4's
//! shapes), a sliding layer its window (512 slots, the rows computed in the kernel), an indexed layer below the
//! threshold every row up to its own (the causal prefix, the threshold's 2048 slots).
//! copied_from: CommunityServe/plugins plugins/glm53f/src/dsa_nax.zig
//! `sparse`; edits: f32 queries, dense cache inputs, q and keys as 576-wide rows (no slicing of the cache or the query),
//! the mode and slot count as template constants, the window's and the prefix's rows computed in the kernel, the
//! TF32 gate, its own kernel name.

const std = @import("std");
const kit = @import("mlx_serve");
const config = @import("../config.zig");
const mlx = kit.mlx;
const ops = kit.mlx_ops;

const Array = ops.Array;
const Graph = ops.Graph;

const HEADER = @embedFile("kernels/sparse_sink_nax_header.metal");
const SOURCE = @embedFile("kernels/sparse_sk.metal");

/// The kernel's row width: the latent's 512 and the roped 64.
pub const row: c_int = 576;
/// The latent output's width.
pub const lat: c_int = 512;

/// Which rows a query's slots read.
pub const Mode = enum(c_int) {
    /// slot `j` of query `i` reads `idx[i][j]` (-1: none)
    index = 0,
    /// slot `j` of the query at view row `r` reads row `r - (W - 1) + j`
    window = 1,
    /// slot `j` reads row `j`
    causal = 2,
};

var kernel: ?mlx.mlx_fast_metal_kernel = null;
var engaged: [3]bool = @splat(false);
/// The kernel's launches since the process started (tests read them).
pub var launches: u64 = 0;

/// The kernel's layouts (config.zig `SkOcc`: its UNROLL and OFF32 templates): `.{}` the base kernel, `Occ.served` the
/// plugin's.
pub const Occ = config.SkOcc;

/// A defect planted in the served layout by its red checks (the kernel's FAULT; tests only): the QK's last k step left
/// out, or (`Occ.off32`) the values read 4 columns over.
pub const OccFault = enum(c_int) { none = 0, qk_step = 1, pv_cols = 2 };

/// Whether the kernel runs here: the tensor units, and MLX's f32 matmuls on them (TF32 on, MLX's default).
pub fn available() bool {
    return !mlx.noGpuBackend() and kit.blocks.linear.verify_qmm_nax.verifyQmmNaxAvailable() and tf32();
}

/// `MLX_ENABLE_TF32` as MLX reads it (mlx/utils.h `env::enable_tf32`: `config::get("MLX_ENABLE_TF32", 1)`, the
/// variable through `atoi`): unset is on.
pub fn tf32() bool {
    const v = std.c.getenv("MLX_ENABLE_TF32") orelse return true;
    return atoi(std.mem.span(v)) != 0;
}

/// C's `atoi`: leading blanks, a sign, then digits; anything else ends it.
fn atoi(s: []const u8) i64 {
    var i: usize = 0;
    while (i < s.len and (s[i] == ' ' or (s[i] >= '\t' and s[i] <= '\r'))) i += 1;
    var neg = false;
    if (i < s.len and (s[i] == '+' or s[i] == '-')) {
        neg = s[i] == '-';
        i += 1;
    }
    var n: i64 = 0;
    while (i < s.len and s[i] >= '0' and s[i] <= '9') : (i += 1) n = n *% 10 +% (s[i] - '0');
    return if (neg) -n else n;
}

/// Whether the prompt kernel serves an attention layer of `heads` query heads over a `latent`-wide latent in `width`-wide
/// key rows: the one predicate the forward (`model.attendSparse`) and the bill (plugin.zig `serveOf`) read, so the
/// working set the bill prices is the route the forward takes. It reads no memory: the geometry (`fits`), the device
/// and MLX's TF32 setting (`available`).
pub fn serves(heads: c_int, latent: c_int, width: c_int) bool {
    return fits(heads, latent, width) and available();
}

/// Whether the kernel takes this geometry: heads a multiple of 32 (two groups of 16 a threadgroup), a 512-wide latent
/// beside a 64-wide roped part.
pub fn fits(heads: c_int, latent: c_int, width: c_int) bool {
    return @rem(heads, 32) == 0 and latent == lat and width == row;
}

pub fn cacheType(dt: ops.Dtype) bool {
    return dt == .float32 or dt == .bfloat16 or dt == .float16;
}

/// The latent output `[1, H, L, 512]` f32 of queries at the LAST `L` rows of the `K` viewed: `q` `[1, H, L, 576]`
/// (the absorbed nope part, then the roped part), `keys` `[1, 1, K, 576]` (the latent, then the roped key).
/// The query is f32 and the cache is f32, bf16 or f16; `idx` int32 `[L, slots]` for `.index` (-1, a row past `K` or past the query: unused), null otherwise; `slots`
/// the slots of a query (the window for `.window`, at least `K` for `.causal`); `sinks` f32 `[H]`; scores over
/// `scale`. Null off the GPU or outside the shape.
pub fn attend(g: *Graph, q: Array, keys: Array, mode: Mode, idx: ?Array, slots: c_int, sinks: Array, scale: f32) !?Array {
    return attendOcc(g, q, keys, mode, idx, slots, sinks, scale, .{}, .none);
}

/// `attend` in layout `occ` (`.{}` the base kernel or `Occ.served`; null for any other), `fault` planted (`.none`
/// outside the red checks; the base kernel takes none, `.pv_cols` only `off32`). `off32` also refuses (null) where an
/// offset could pass 2^32 elements.
pub fn attendOcc(g: *Graph, q: Array, keys: Array, mode: Mode, idx: ?Array, slots: c_int, sinks: Array, scale: f32, occ: Occ, fault: OccFault) !?Array {
    if (!occ.base() and !std.meta.eql(occ, Occ.served)) return null;
    if (occ.base() and fault != .none) return null;
    if (fault == .pv_cols and !occ.off32) return null;
    const s = g.s;
    if (!mlx.streamIsGpu(s)) return null;
    const qs = ops.shape(q);
    const ks = ops.shape(keys);
    if (qs.len != 4 or ks.len != 4 or qs[0] != 1 or ks[0] != 1 or ks[1] != 1 or qs[3] != row or ks[3] != row) return null;
    if (ops.dtype(q) != .float32 or !cacheType(ops.dtype(keys)) or ops.dtype(sinks) != .float32) return null;
    const h = qs[1];
    const l = qs[2];
    const k = ks[2];
    if (@rem(h, 32) != 0 or l < 1 or k < l or slots < 1) return null;
    if (ops.shape(sinks).len != 1 or ops.shape(sinks)[0] != h) return null;
    switch (mode) {
        .index => {
            const ix = idx orelse return null;
            const is = ops.shape(ix);
            if (ops.dtype(ix) != .int32 or is.len != 2 or is[0] != l or is[1] != slots) return null;
        },
        .window => if (idx != null) return null,
        .causal => if (idx != null or k > slots) return null,
    }
    if (occ.off32) {
        const lim: i64 = 1 << 32;
        if (@as(i64, h) * l * row >= lim or (@as(i64, k) + 1) * row >= lim) return null;
    }
    const kern = kernel orelse blk: {
        const ins = [_][*:0]const u8{ "q", "kv", "idx", "params", "scale", "sinks" };
        const outs = [_][*:0]const u8{"out"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const kn = mlx.mlx_fast_metal_kernel_new("hy4f_sparse_sk", iv, ov, SOURCE, HEADER, true, false);
        if (kn.ctx == null) return error.MetalKernelCompileFailed;
        kernel = kn;
        break :blk kn;
    };
    const pdata = [3]i32{ l, k, k - l };
    const sv = [1]f32{scale};
    const none = [1]i32{-1};
    const inputs = [_]Array{
        try g.reshape(q, &.{ h, l, row }),
        try g.reshape(keys, &.{ k, row }),
        idx orelse try g.fromSlice(i32, &none, &.{1}),
        try g.fromSlice(i32, &pdata, &.{3}),
        try g.fromSlice(f32, &sv, &.{1}),
        sinks,
    };
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ h, l, lat }, 3, .float32));
    // one threadgroup per (query, 32 heads): 8 simdgroups, two head groups of 16 x four key (QK) or dim (PV) quarters
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, l * 256, @divExact(h, 32), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "KV_T", ops.dtype(keys)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "MODE", @intFromEnum(mode)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "W", slots));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "UNROLL", occ.unroll));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "OFF32", @intFromBool(occ.off32)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "FAULT", @intFromEnum(fault)));
    const iv = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var o3 = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&o3, ov, 0));
    const out = try g.adopt(o3);
    const mi: usize = @intCast(@intFromEnum(mode));
    launches += 1;
    if (!engaged[mi]) {
        engaged[mi] = true;
        kit.log.info("hy4f: the {s} prompt attention core on its kernel (f32, TF32 tensor units) engaged\n", .{@tagName(mode)});
    }
    return try g.reshape(out, &.{ 1, h, l, lat });
}

//! The attention's split partials merged (the sink in the denominator, the inverse rope on each head's tail) and run
//! through the grouped wo_a in one dispatch.
//!
//! A threadgroup owns a tile of one wo_a group's outputs and ONE of the group's heads: it merges that head's splits
//! into threadgroup memory, streams its rows' 512 mxfp8 weights against every row's head and publishes the partial
//! sums; the last of a tile's heads to arrive adds them in head order, so the bytes never depend on arrival order,
//! and writes `oa`. The merged heads stay f32 into the sums where the chain rounds them to bf16 first.
//! copied_from: mlx-serve src/plugins/deepseek_v41/decode/wo_a.zig at 60ae12c3 (trimmed).

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const kernelSource = @import("../../kernel_text.zig").source;
const mxfp8_qmv = @import("mlx_serve").blocks.qmm.mxfp8_qmv;
const dsv41 = @import("../deepseek_v41.zig");
const decode = @import("decode.zig");

const A = mlx.mlx_array;
const Scope = dsv41.Scope;

pub const SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_wo_a.metal");
/// The e4m3 pair decode the SDK's mxfp8 GEMV uses, a word's four values, and the matrix units' tile op.
pub const HEADER = mxfp8_qmv.HEADER ++ kernelSource("plugins/deepseek_v41/kernels/dec_wo_a_header.metal") ++ kernelSource("plugins/deepseek_v41/kernels/dec_nax_header.metal");
pub const INS = [_][*:0]const u8{ "pacc", "pm", "pl", "sink", "meta", "periods", "w", "scales", "counter" };
pub const OUTS = [_][*:0]const u8{ "out", "parts" };

pub const Positions = enum { consecutive, independent };

/// The kernel with the way it reads positions, which decides the rows it takes (`plan`).
pub const Kernel = struct {
    handle: mlx.mlx_fast_metal_kernel,
    positions: Positions,

    pub fn deinit(k: Kernel) void {
        _ = mlx.mlx_fast_metal_kernel_free(k.handle);
    }
};

pub fn build() !Kernel {
    return .{ .handle = try dsv41.buildKernel("dsv41tp_dec_wo_a", &INS, &OUTS, SOURCE, HEADER), .positions = .consecutive };
}

/// Eight independent heads use 16 KiB of threadgroup memory. Keep them in f32 on the lone row's vector arm.
pub const lone_rows = 8;
pub const grid_rows = 128;

/// `SOURCE` over rows that each have a position of their own: `meta` holds one a row, not the first row's. Up to
/// `lone_rows` of them each get the words of their own one-row launch.
const ROWS_SOURCE = dsv41.patched(
    dsv41.patched(SOURCE, "float(meta[0] + m);\n      const float t0 = pos * (1.0f / periods[p - ", "float(meta[m]);\n      const float t0 = pos * (1.0f / periods[p - "),
    "float(meta[0] + m);\n      const float t0 = pos * (1.0f / periods[p]), ",
    "float(meta[start + m]);\n      const float t0 = pos * (1.0f / periods[p]), ",
);

pub fn buildRows() !Kernel {
    return .{ .handle = try dsv41.buildKernel("dsv41tp_dec_wo_a_rows", &INS, &OUTS, ROWS_SOURCE, HEADER), .positions = .independent };
}

/// The head's width: 32 lanes of 16 channels.
const HD = 512;
/// The most words an arrival counter has: a word per tile of every group.
const counter_words = 1024;
/// The fewest: MLX binds an input of under 8 elements as a constant, which the kernel could not count in.
const counter_min = 8;

fn ci(v: usize) c_int {
    return @intCast(v);
}

/// Simdgroups of a threadgroup and the weight rows each streams: a threadgroup owns NSG * NR outputs. The matrix units
/// take 32 rows a simdgroup, from `nax_rows` consecutive rows on (below, the vector units' one pass over the weights is
/// the cheaper); they exist on M5 and newer.
const NSG = 8;
const NR = 8;
const NAX_NSG = 4;
const NAX_NR = 32;
const nax_rows = 4;

/// How one launch deals its outputs: `nsg` simdgroups a threadgroup and `np` weight passes of `nsg * NR` outputs each on
/// the vector units' arm, the head merged once for all of them. Every deal gives the same words (a row and
/// head's partial is the same sums; the heads are added in head order).
pub const Deal = struct { nsg: u8 = NSG, np: u8 = 1 };
/// A lone step's deal, taken where it cuts the outputs.
const lone: Deal = .{ .nsg = 8, .np = 4 };

/// One dispatch from the shapes: the grid, the threadgroup, the outputs and the template ints; null where the kernel
/// declines (rows past a verify block, a head that is not 512 wide, tiles that do not cut the outputs).
pub const Plan = struct {
    grid: [3]c_int,
    tg: [3]c_int,
    out: [2]c_int,
    parts: [3]c_int,
    /// Threadgroups a (group, head): the counter's words a group.
    tiles: c_int,
    ints: [12]Int,

    pub const Int = struct { name: [*:0]const u8, v: c_int };
};

pub fn plan(rows: c_int, heads: c_int, splits: c_int, dim: c_int, groups: c_int, out_rank: c_int, rd: usize, positions: Positions, deal: Deal) ?Plan {
    const cap: c_int = if (positions == .independent) grid_rows else decode.max_rows;
    const nax = positions == .consecutive and rows >= nax_rows;
    const nsg: c_int = if (nax) NAX_NSG else deal.nsg;
    const nr: c_int = if (nax) NAX_NR else NR;
    const np: c_int = if (nax) 1 else deal.np;
    const nt = nsg * nr * np;
    if (nsg < 1 or nsg > 32 or np < 1) return null;
    if (rows < 1 or rows > cap or splits < 1 or splits > 8 or dim != HD or groups < 1 or @mod(heads, groups) != 0) return null;
    if (out_rank < nt or @mod(out_rank, nt) != 0) return null;
    const chunks = @divTrunc(rows + lone_rows - 1, lone_rows);
    const tiles = @divExact(out_rank, nt) * chunks;
    if (groups * tiles > counter_words) return null;
    const tg = nsg * 32;
    return .{
        .grid = .{ tiles * tg, heads, 1 },
        .tg = .{ tg, 1, 1 },
        .out = .{ rows, groups * out_rank },
        .parts = .{ @divExact(heads, groups), rows, groups * out_rank },
        .tiles = tiles,
        .ints = .{
            .{ .name = "R", .v = @min(rows, lone_rows) }, .{ .name = "S", .v = splits },
            .{ .name = "H", .v = heads },                 .{ .name = "D", .v = dim },
            .{ .name = "RD", .v = ci(rd) },               .{ .name = "HPG", .v = @divExact(heads, groups) },
            .{ .name = "OL", .v = out_rank },             .{ .name = "OW", .v = groups * out_rank },
            .{ .name = "NSG", .v = nsg },                 .{ .name = "NR", .v = nr },
            .{ .name = "NAX", .v = @intFromBool(nax) },   .{ .name = "NP", .v = np },
        },
    };
}

/// `oa` [R, groups * o_lora] in `act` from the split partials (`pacc` [R, H, S, D] f32, `pm` and `pl` [R, H, S]),
/// the sink [H], `meta` (int32, [0] the first row's position; for `buildRows`' kernel one a row), the inverse rope periods and wo_a's mxfp8 words
/// `w` [groups, o_lora, K / 4] and scales [groups, o_lora, K / 32]. Null where the shapes or formats are not the kernel's.
///
/// Each launch counts in a zeroed array of its own. The kernel writes it, but MLX takes it for an input and orders launches
/// by their outputs only, so two launches on one counter can run at once, each counting the other's threadgroups and adding
/// its partial sums before all are there.
pub fn launch(sc: *Scope, kern: Kernel, rd: usize, odt: mlx.mlx_dtype, ins: [8]A, deal: Deal) !?A {
    const ps = mlx.getShape(ins[0]);
    const ws = mlx.getShape(ins[6]);
    if (ps.len != 4 or ws.len != 3) return null;
    const dts = [_]mlx.mlx_dtype{ .float32, .float32, .float32, .float32, .int32, .float32, .uint32, .uint8 };
    for (ins, dts) |x, dt| if (mlx.mlx_array_dtype(x) != dt) return null;
    const p = plan(ps[0], ps[1], ps[2], ps[3], ws[0], ws[1], rd, kern.positions, deal) orelse return null;
    if (kern.positions == .independent and mlx.mlx_array_size(ins[4]) != ps[0]) return null;
    if (mlx.mlx_array_size(ins[3]) != ps[1] or mlx.mlx_array_size(ins[5]) != rd / 2 or ws[2] * 4 != p.ints[5].v * ps[3]) return null;
    const c = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &p.out, 2, odt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &p.parts, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, p.grid[0], p.grid[1], p.grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, p.tg[0], p.tg[1], p.tg[2]));
    for (p.ints) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, t.name, t.v));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OT", odt));
    var all: [9]A = undefined;
    @memcpy(all[0..8], &ins);
    all[8] = try sc.keep(mlx.mlx_array_new_data(&std.mem.zeroes([counter_words]u32), &[_]c_int{@max(counter_min, ws[0] * p.tiles)}, 1, .uint32));
    const iv = mlx.mlx_vector_array_new_data(&all, 9);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern.handle, iv, c, sc.s));
    var o = mlx.mlx_array_new();
    return try sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

/// The layer's `attnOutRoped` input from the splits: `oa` [R, 8192] in the model's activation dtype, what wo_b reads.
/// Null (the caller's chain runs) off the GPU, where wo_a is not the release's 8-bit mxfp8 of group 32, or past the rows,
/// splits or head width `plan` declines.
pub fn apply(sc: *Scope, m: *const dsv41.Dsv41Model, ly: *const dsv41.Layer, kern: Kernel, inv: A, meta: A, pacc: A, pm: A, pl: A) !?A {
    const wo = &ly.wo_a;
    if (wo.s.ctx == null or wo.qp.mode != .mxfp8 or wo.qp.bits != 8 or wo.qp.group_size != 32) return null;
    const ins: [8]A = .{ pacc, pm, pl, ly.sink, meta, inv, wo.w, wo.s };
    if (try launch(sc, kern, m.cfg.dsv4_rope_head_dim, m.act, ins, lone)) |y| return y;
    return launch(sc, kern, m.cfg.dsv4_rope_head_dim, m.act, ins, .{});
}

test "wo_a: up to eight independent rows use the lone row's vector plan" {
    const t = std.testing;
    try t.expectEqual(8, lone_rows);
    for (1..9) |n| {
        const p = plan(ci(n), 16, 8, 512, 2, 256, 64, .independent, lone) orelse return error.DeclinedRows;
        try t.expectEqual(ci(n), p.out[0]);
        try t.expectEqual(ci(n), p.parts[1]);
        try t.expectEqual(0, p.ints[10].v); // NAX
        try t.expectEqual(4, p.ints[11].v); // NP
        const old = plan(ci(n), 16, 8, 512, 2, 256, 64, .consecutive, lone);
        if (n <= decode.max_rows) {
            try t.expectEqual(@as(c_int, @intFromBool(n >= 4)), old.?.ints[10].v);
        } else try t.expect(old == null);
    }
    for (9..grid_rows + 1) |n| {
        const p = plan(ci(n), 16, 8, 512, 2, 256, 64, .independent, lone) orelse return error.DeclinedRows;
        try t.expectEqual(ci((n + 7) / 8), p.tiles);
        try t.expectEqual(8, p.ints[0].v);
        try t.expectEqual(ci(n), p.parts[1]);
        try t.expectEqual(p.tiles * p.tg[0], p.grid[0]);
    }
    try t.expect(plan(grid_rows + 1, 16, 8, 512, 2, 256, 64, .independent, lone) == null);
}

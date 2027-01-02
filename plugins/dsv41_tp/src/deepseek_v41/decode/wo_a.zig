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
const wide_proj = @import("wide_proj.zig");
const twinLaunch = @import("moe_fp4.zig").twinLaunch;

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
    /// `TILES_SOURCE`, on `tilesPlan`.
    tiled: bool = false,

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

/// `SOURCE`'s vector arm for one row, dealt out as 160 threadgroups of eight simdgroups with four outputs each: five tiles a
/// head, of seven or six passes, the eight heads of a tile side by side, a cache line a counter. A simdgroup's sums stay in
/// its lanes until the last pass and are stored together. The sums and their order are `SOURCE`'s.
pub const TILES_SOURCE = blk: {
    const vector = dsv41.replaced(SOURCE, "if constexpr (NAX)", "  const device uint4* w4 =", "{\n");
    const held = dsv41.replaced(
        dsv41.patched(vector, "  // NP weight passes", "  float owned = 0.0f;\n  // NP weight passes"),
        "          if (lane == uint(r * R + m)",
        "\n        }",
        "          if (lane == uint(ps * NR + r)) owned = v;",
    );
    const stored = dsv41.patched(held, "\n}\n// Partials cross",
        \\
        \\  if (lane < uint(passes * NR)) {
        \\    const uint col = row0 + (lane / NR) * (NSG * NR) + lane % NR;
        \\    metal::atomic_store_explicit((device metal::atomic_float*)parts + hh * OW + col, owned, metal::memory_order_relaxed);
        \\  }
        \\}
        \\// Partials cross
    );
    const dealt = dsv41.replaced(stored, "const int h = int(threadgroup_position", "threadgroup float4 xs", kernelSource("plugins/deepseek_v41/kernels/dec_wo_a_tiles.metal") ++ "\n");
    const passes = dsv41.patched(dealt, "ps < NP", "ps < passes");
    const counted = dsv41.patched(passes, "(g * TILES + tile) * chunks + chunk", "(g * 5 + tile) * 32");
    break :blk dsv41.patched(counted, "tile * NT + it % NT", "offset + it % NT");
};

pub fn buildTiles() !Kernel {
    return .{ .handle = try dsv41.buildKernel("dsv41tp_dec_wo_a_tiles", &INS, &OUTS, TILES_SOURCE, HEADER), .positions = .consecutive, .tiled = true };
}

/// `TILES_SOURCE` with the splits' rows and scores asked for in front of the first weights, not behind them, and merged by all 256 threads.
/// The operations and their order are `TILES_SOURCE`'s, so are the words. A split whose sum is no number makes its head none in either.
pub const FIRST_SOURCE = dsv41.patched(
    dsv41.replaced(TILES_SOURCE, "  for (int it = tid; it < R * D4; it += NTHR) {\n", "  threadgroup_barrier(metal::mem_flags::mem_threadgroup);\n\n  // Past three rows", kernelSource("plugins/deepseek_v41/kernels/dec_wo_a_first_merge.metal")),
    "  const device uint4* w4 = (const device uint4*)w",
    kernelSource("plugins/deepseek_v41/kernels/dec_wo_a_first_ask.metal") ++ "  const device uint4* w4 = (const device uint4*)w",
);

pub fn buildFirst() !Kernel {
    return .{ .handle = try dsv41.buildKernel("dsv41tp_dec_wo_a_first", &INS, &OUTS, FIRST_SOURCE, HEADER), .positions = .consecutive, .tiled = true };
}

pub const HEADS_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_wo_a_heads.metal");
/// The rows `Few` serves: at 2 to 8 each was faster on an M5 Ultra (-1.8 to -9.0 us a launch, 30 December 2026).
const few_least = 2;
const few_most = 8;
/// The parts of K, a simdgroup each.
const few_split = 8;

/// Launches for one user's few rows: the merged heads in a launch of their own, then `wo_a`'s codes on the matrix units, read from a copy in blocks of
/// 32 x 32 (`codeBlocks`). The heads are rounded to bf16 at every row count, where `SOURCE` does it from `nax_rows` on, and the sums run in another order.
pub const Few = struct {
    heads: mlx.mlx_fast_metal_kernel,
    product: mlx.mlx_fast_metal_kernel,

    pub fn build() !Few {
        const heads = try dsv41.buildKernel("dsv41tp_dec_wo_a_heads", INS[0..6], &.{"out"}, HEADS_SOURCE, "");
        errdefer _ = mlx.mlx_fast_metal_kernel_free(heads);
        return .{ .heads = heads, .product = try dsv41.buildKernel("dsv41tp_dec_wo_a_blocks", &.{ "x", "w", "scales" }, &.{"y"}, wide_proj.CODES_BLOCKS_SOURCE, wide_proj.CODES_BLOCKS_HEADER) };
    }

    pub fn deinit(f: Few) void {
        for ([_]mlx.mlx_fast_metal_kernel{ f.heads, f.product }) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
    }
};

/// The row counts served by the projection from codes in blocks.
pub fn servesFew(rows: usize) bool {
    return rows >= few_least and rows <= few_most;
}

/// The mxfp8 codes `w` `[groups, n, K / 4]` with each 32 x 32 of them in one piece.
pub fn codeBlocks(sc: *Scope, w: A) !A {
    const s = mlx.getShape(w);
    const codes = try sc.reshape(try sc.view(w, .uint8), &.{ s[0] * s[1], 4 * s[2] });
    return sc.reshape(try sc.view(try wide_proj.blocksOf(sc, codes), .uint32), s);
}

/// Whether `codeBlocks` and `Few` serve the weight.
pub fn inBlocks(l: *const dsv41.Lin) bool {
    if (l.s.ctx == null or l.qp.mode != .mxfp8 or l.qp.bits != 8 or l.qp.group_size != 32) return false;
    const s = mlx.getShape(l.w);
    return s.len == 3 and @rem(s[0] * s[1], 32) == 0 and @rem(s[1], 32) == 0 and @rem(4 * s[2], 128 * few_split) == 0;
}

var few_logged = false;

fn runFew(sc: *Scope, m: *const dsv41.Dsv41Model, l: *const dsv41.Lin, each: bool, ins: [8]A) !?A {
    const few = m.dec.wo_a_few orelse return null;
    const ps = mlx.getShape(ins[0]);
    if (ps.len != 4 or !servesFew(@intCast(ps[0])) or l.blocks.ctx == null or m.act != .bfloat16 or !typed(ins) or !inBlocks(l)) return null;
    const ws = mlx.getShape(l.w);
    const rows: usize, const heads: usize, const splits: usize = .{ @intCast(ps[0]), @intCast(ps[1]), @intCast(ps[2]) };
    const groups: usize, const n: usize, const k: usize = .{ @intCast(ws[0]), @intCast(ws[1]), @intCast(4 * ws[2]) };
    const rd = m.cfg.dsv4_rope_head_dim;
    if (ps[3] != HD or splits < 1 or splits > 8 or heads % groups != 0 or heads / groups * HD != k) return null;
    if (mlx.mlx_array_size(ins[3]) != heads or mlx.mlx_array_size(ins[5]) != rd / 2 or (each and mlx.mlx_array_size(ins[4]) != rows)) return null;
    const x = try twinLaunch(sc, few.heads, ins[0..6], &.{ ci(groups), ci(rows), ci(k) }, .float16, .{ heads * (HD / 2), rows }, HD / 2, &.{
        .{ "H", heads }, .{ "S", splits }, .{ "D", HD }, .{ "RD", rd }, .{ "HPG", heads / groups }, .{ "EACH", @intFromBool(each) },
    }, false);
    const y = try twinLaunch(sc, few.product, &.{ x, l.blocks, l.s }, &.{ ci(rows), ci(groups * n) }, .bfloat16, .{ groups * (n / 32) * 32 * few_split, 1 }, 32 * few_split, &.{
        .{ "K", k }, .{ "N", n }, .{ "SPLIT", few_split },
    }, true);
    if (!few_logged) @import("mlx_serve").log.info("[dsv41-lone] wo_a of {d} rows from its codes in blocks\n", .{rows});
    few_logged = true;
    return y;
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

const tiles_head = 5;
const tiles_nr = 4;
const tiles_np = 7;
/// A tile's first output and its passes, as dec_wo_a_tiles.metal has them.
fn tileOf(tile: usize) struct { at: usize, passes: usize } {
    return .{ .at = (tile * (tiles_np - 1) + @min(tile, 2)) * NSG * tiles_nr, .passes = if (tile < 2) tiles_np else tiles_np - 1 };
}

/// `TILES_SOURCE`'s launch: `plan`'s for a lone row with another deal. Null where five such tiles are not the outputs.
fn tilesPlan(rows: c_int, heads: c_int, splits: c_int, dim: c_int, groups: c_int, out_rank: c_int, rd: usize) ?Plan {
    if (rows != 1 or out_rank != tileOf(tiles_head).at) return null;
    var p = plan(rows, heads, splits, dim, groups, out_rank, rd, .consecutive, lone) orelse return null;
    p.tiles = tiles_head * 32; // words, a tile's counter 32 from the next
    if (groups * p.tiles > counter_words) return null;
    p.grid = .{ heads * tiles_head * p.tg[0], 1, 1 };
    for (&p.ints) |*t| {
        if (std.mem.eql(u8, std.mem.span(t.name), "NR")) t.v = tiles_nr;
        if (std.mem.eql(u8, std.mem.span(t.name), "NP")) t.v = tiles_np;
    }
    return p;
}

fn typed(ins: [8]A) bool {
    const dts = [_]mlx.mlx_dtype{ .float32, .float32, .float32, .float32, .int32, .float32, .uint32, .uint8 };
    for (ins, dts) |x, dt| if (mlx.mlx_array_dtype(x) != dt) return false;
    return true;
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
    if (!typed(ins)) return null;
    const p = (if (kern.tiled) tilesPlan(ps[0], ps[1], ps[2], ps[3], ws[0], ws[1], rd) else plan(ps[0], ps[1], ps[2], ps[3], ws[0], ws[1], rd, kern.positions, deal)) orelse return null;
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
    const ins = inputs(ly, inv, meta, pacc, pm, pl) orelse return null;
    if (try runFew(sc, m, &ly.wo_a, kern.positions == .independent, ins)) |y| return y;
    if (sc.lone and m.dec.made.first) if (try launch(sc, m.dec.wo_a_first, m.cfg.dsv4_rope_head_dim, m.act, ins, lone)) |y| {
        dsv41.lone_lists.firsts += 1;
        return y;
    };
    if (sc.lone) if (try launch(sc, m.dec.wo_a_tiles, m.cfg.dsv4_rope_head_dim, m.act, ins, lone)) |y| return y;
    if (try launch(sc, kern, m.cfg.dsv4_rope_head_dim, m.act, ins, lone)) |y| return y;
    return launch(sc, kern, m.cfg.dsv4_rope_head_dim, m.act, ins, .{});
}

fn inputs(ly: *const dsv41.Layer, inv: A, meta: A, pacc: A, pm: A, pl: A) ?[8]A {
    const wo = &ly.wo_a;
    if (wo.s.ctx == null or wo.qp.mode != .mxfp8 or wo.qp.bits != 8 or wo.qp.group_size != 32) return null;
    return .{ pacc, pm, pl, ly.sink, meta, inv, wo.w, wo.s };
}

/// A lone row's launch of `kern`, one of the texts in tiles, over `splits` empty splits. Null where a step's is not served.
pub fn blank(sc: *Scope, m: *const dsv41.Dsv41Model, ly: *const dsv41.Layer, kern: Kernel, inv: A, splits: usize) !?A {
    const S = ci(splits);
    const H = ci(mlx.mlx_array_size(ly.sink));
    const ins = inputs(ly, inv, try sc.ints(&@as([6]i32, @splat(0)), &.{6}), try sc.zeros(&.{ 1, H, S, HD }, .float32), try sc.zeros(&.{ 1, H, S }, .float32), try sc.zeros(&.{ 1, H, S }, .float32)) orelse return null;
    return launch(sc, kern, m.cfg.dsv4_rope_head_dim, m.act, ins, lone);
}

test "wo_a: the tiles hold every output of a head once, and their launch is the one that was timed" {
    const t = std.testing;
    var held: [1024]u8 = @splat(0);
    for (0..tiles_head) |tile| {
        const d = tileOf(tile);
        for (0..d.passes) |ps| for (0..NSG) |sg| for (0..tiles_nr) |r| {
            held[d.at + sg * tiles_nr + ps * NSG * tiles_nr + r] += 1;
        };
    }
    for (held) |n| try t.expectEqual(1, n);
    const p = tilesPlan(1, 32, 8, 512, 4, 1024, 64).?;
    try t.expectEqual([3]c_int{ 160 * 256, 1, 1 }, p.grid);
    try t.expectEqual([3]c_int{ 256, 1, 1 }, p.tg);
    try t.expectEqual(20 * 32, 4 * p.tiles);
    try t.expectEqual([3]c_int{ 8, 1, 4096 }, p.parts);
    try t.expectEqual(null, tilesPlan(2, 32, 8, 512, 4, 1024, 64));
    try t.expectEqual(null, tilesPlan(1, 32, 8, 512, 4, 512, 64));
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

test "dsv41_tp wo_a: codes in blocks serve 2 to 8 rows" {
    for (0..12) |rows| try std.testing.expectEqual(rows >= 2 and rows <= 8, servesFew(rows));
}

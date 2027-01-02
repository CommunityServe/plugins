//! A wide round's output projections with the MXFP8 codes fed straight to the matrix unit, where MLX's
//! product unpacks every weight first. Only the order of the sums differs. The same loop over bf16 weights
//! serves the router and the query projections.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const kernelSource = @import("../../kernel_text.zig").source;
const dsv41 = @import("../deepseek_v41.zig");
const decode = @import("decode.zig");
const nax = @import("moe_nax.zig");
const round_forms = @import("../round_forms.zig");
const testing = std.testing;
const trunk = @import("../trunk.zig");

const A = mlx.mlx_array;

/// The rows it takes. MLX's product serves fewer.
pub const least = 33;
pub const most = nax.max_rows;

const HEADER = kernelSource("plugins/deepseek_v41/kernels/dec_wide_proj_header.metal");
const SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_wide_proj.metal");

/// The rows from which the router takes the matrix units. At 64 the launch it replaces is faster.
pub const least_router = 96;
/// The rows from which the query projections do: the fewest they were timed at.
pub const least_query = 40;

/// `text` with every pair of `swaps` replaced.
fn swapped(comptime text: [:0]const u8, comptime swaps: []const [2][]const u8) [:0]const u8 {
    comptime {
        var t = text;
        for (swaps) |s| t = dsv41.patched(t, s[0], s[1]);
        return t;
    }
}

// Q/KV of a small group's 17 to 32 rows: tiles of 16 columns. The 32 input rows and the eight parts of K
// stay, and with them every sum; the columns, scale vectors and partials of a group are halved. A lane owns four
// columns and four rows. Each replacement is counted, so a change to the common product cannot
// leave the body and its header out of step.
fn columns16(comptime source: [:0]const u8, comptime changes: []const struct { []const u8, []const u8, usize }) [:0]const u8 {
    comptime {
        @setEvalBranchQuota(2_000_000);
        var text = source;
        for (changes) |change| {
            const old, const new, const count = change;
            const size = text.len - old.len * count + new.len * count;
            if (std.mem.count(u8, text, old) != count) @compileError("changed Q/KV tile source: " ++ old);
            var buf: [size:0]u8 = undefined;
            _ = std.mem.replace(u8, text, old, new, &buf);
            buf[size] = 0;
            const result = buf;
            text = &result;
        }
        return text;
    }
}

const SHORT_HEADER = columns16(HEADER, &.{
    .{ "M, 32, 32, false", "M, 16, 32, false", 1 },
    .{ "ext(32, 32)", "ext(32, 16)", 1 },
    .{ "bs = b.template slice<32, 32>", "bs = b.template slice<32, 16>", 1 },
    .{ "i < M;", "i < M / 2;", 2 },
});

const SHORT_SOURCE = columns16(SOURCE, &.{
    .{ "    if (live > 16) dec_wide_dot<32>", "    dec_wide_dot<32>", 1 },
    .{ "    else dec_wide_dot<16>(xp + k0, wp + k0, K, live, c);\n", "", 1 },
    .{ "1024", "512", 3 },
    .{ "lane * 32 + i", "lane * 16 + i", 2 },
    .{ "[32] = {}", "[16] = {}", 2 },
    .{ "i < 32;", "i < 16;", 4 },
    .{ "uint(N) / 32", "uint(N) / 16", 2 },
    .{ "n0 = cols % (uint(N) / 16) * 32", "n0 = cols % (uint(N) / 16) * 16", 1 },
    .{ "sp[8]", "sp[4]", 1 },
    .{ "e[8]", "e[4]", 1 },
    .{ "s[8]", "s[4]", 1 },
    .{ "j < 8;", "j < 4;", 3 },
    .{ "(i / 8) % 2 * 4 + i % 4", "i % 4", 1 },
    .{ "(i / 8) % 2 * 16 + fn", "fn", 1 },
    .{ "(i / 16 * 2 + (i % 8) / 4)", "(i / 4)", 1 },
});

/// The loop over bf16 weights: no codes, no scales.
const DENSE_HEADER = swapped(HEADER, &.{
    .{ "inline void dec_wide_dot(const device half* x, const device uchar* w,", "inline void dec_wide_dot(const device bfloat* x, const device bfloat* w," },
    .{ "tensor<device half, ext, tensor_inline> a((device half*)x", "tensor<device bfloat, ext, tensor_inline> a((device bfloat*)x" },
    .{ "tensor<device metal::metal_fp8_e4m3_format, ext, tensor_inline> b((device uchar*)w", "tensor<device bfloat, ext, tensor_inline> b((device bfloat*)w" },
});
const DENSE_SOURCE = swapped(SOURCE, &.{
    .{ "const device half* xp = x +", "const device bfloat* xp = x +" },
    .{ "const device uchar* wp = (const device uchar*)w + first * K;", "const device bfloat* wp = w + first * K;" },
    .{ "  // four scales each\n", "\n" },
    .{ "const device uchar4* sp[8];\n#pragma unroll\nfor (uint j = 0; j < 8; ++j) sp[j] = (const device uchar4*)(scales + (first + j / 4 * 16 + fn + j % 4) * (K / 32));\n", "" },
    .{ "  uchar4 e[8];\n#pragma unroll\n  for (uint j = 0; j < 8; ++j) e[j] = sp[j][q];\n", "" },
    .{ "    float s[8];\n#pragma unroll\n    for (uint j = 0; j < 8; ++j) s[j] = as_type<float>(e[j][b] == 0 ? 0x400000u : uint(e[j][b]) << 23);\n", "" },
    .{ "acc[i] += c[i] * s[(i / 8) % 2 * 4 + i % 4];", "acc[i] += c[i];" },
});

/// `DENSE_SOURCE` whose adding part keeps its own sums: eight parts then take 28 KB of group memory, not all 32. The same additions.
const SLIM_SOURCE = swapped(DENSE_SOURCE, &.{
    .{ "side[SPLIT > 1 ? SPLIT * 1024 : 1]", "side[SPLIT > 1 ? (SPLIT - 1) * 1024 : 1]" },
    .{ "for (uint i = 0; i < 32; ++i) side[part * 1024 + lane * 32 + i] = acc[i];", "for (uint i = 0; i < 32; ++i) if (part != 0) side[(part - 1) * 1024 + lane * 32 + i] = acc[i];" },
    .{ "side[p * 1024 + lane * 32 + i]", "side[(p - 1) * 1024 + lane * 32 + i]" },
});

/// `DENSE_SOURCE` that also ropes the last RD numbers of every HD, as rope_tail.metal does behind it: a pair lies in one lane, in i and i + 1.
/// The fuses are written out as the compiler sets them there, so the words are the same.
const roped_end = [_][2][]const u8{.{
    "#pragma unroll\nfor (uint i = 0; i < 32; ++i) {\n  const uint r = fm",
    \\if (n0 % HD >= HD - RD) {
    \\#pragma unroll
    \\  for (uint i = 0; i < 32; i += 2) {
    \\    const uint r = fm + 8 * (i / 16 * 2 + (i % 8) / 4);
    \\    if (r < live) {
    \\      const float x1 = float(T(acc[i])), x2 = float(T(acc[i + 1]));
    \\      const float theta = float(off[r0 + r]) * (1.0f / periods[(n0 % HD - (HD - RD) + (i / 8) % 2 * 16 + fn + i % 4) / 2]);
    \\      const float cs = metal::fast::cos(theta), sn = metal::fast::sin(theta);
    \\      acc[i] = fma(x1, cs, -(x2 * sn));
    \\      acc[i + 1] = fma(x1, sn, x2 * cs);
    \\    }
    \\  }
    \\}
    \\#pragma unroll
    \\for (uint i = 0; i < 32; ++i) {
    \\  const uint r = fm
}};
const ROPED_SOURCE = swapped(DENSE_SOURCE, &roped_end);
/// The same over the FP8 codes: half the bytes, a block's scale on its sums.
const CODES_ROPED_SOURCE = swapped(SOURCE, &roped_end);

/// The same over a weight whose blocks of 32 x 32 each lie in one piece (`blocksOf`): the operations and the words are the same.
const BLOCKS_HEADER = swapped(DENSE_HEADER, &block_strides);
const block_strides = [_][2][]const u8{
    .{ "  // The last live row", "  const metal::array<int, 2> blocks{1, 32};\n  // The last live row" },
    .{ ", ext(32, 32), strides)", ", ext(32, 32), blocks)" },
};
const in_blocks = [_][2][]const u8{
    .{ "dec_wide_dot<32>(xp + k0, wp + k0, K,", "dec_wide_dot<32>(xp + k0, wp + k0 * 32, K," },
    .{ "dec_wide_dot<16>(xp + k0, wp + k0, K,", "dec_wide_dot<16>(xp + k0, wp + k0 * 32, K," },
};

/// `SOURCE` over codes in blocks, the groups' columns side by side in a row: `wo_a` of one user's few rows (wo_a.zig).
pub const CODES_BLOCKS_HEADER = swapped(HEADER, &block_strides);
pub const CODES_BLOCKS_SOURCE = swapped(SOURCE, &(in_blocks ++ [_][2][]const u8{.{ "y[(size_t(g) * R + r0 + r) * N + n0", "y[(size_t(r0 + r) * x_shape[0] + g) * N + n0" }}));

/// `SOURCE` whose groups' columns lie side by side in a row and leave as half: the bf16 words, in what the next launch reads.
const JOINED_SOURCE = swapped(SOURCE, &.{.{
    "y[(size_t(g) * R + r0 + r) * N + n0 + (i / 8) % 2 * 16 + fn + i % 4] = T(acc[i]);",
    "y[(size_t(r0 + r) * x_shape[0] + g) * N + n0 + (i / 8) % 2 * 16 + fn + i % 4] = half(float(bfloat(acc[i])));",
}});

fn ci(v: usize) c_int {
    return @intCast(v);
}

/// Parts of K, a simdgroup each: short parts let a small launch's groups finish together, more rows need fewer.
fn splitOf(k: usize, rows: usize) usize {
    return if (k < 2048) 1 else if (k < 4096 or rows > 96) 2 else 4;
}

/// The dense weight `w` `[n, k]` with the 32 x 32 numbers that the matrix unit reads at a time in one piece, n and k whole blocks.
pub fn blocksOf(sc: *dsv41.Scope, w: A) !A {
    const s = mlx.getShape(w);
    const cut = try sc.transpose(try sc.reshape(w, &.{ @divExact(s[0], 32), 32, @divExact(s[1], 32), 32 }), &.{ 0, 2, 1, 3 });
    return sc.reshape(cut, &.{ s[0], s[1] });
}

/// Wide rounds specialize products with a long K. The router and the compressor, with few groups, wait for one simdgroup's
/// chain of matrix calls and fall into eight parts. The query and window projection, whose groups fill the GPU, reads its weight in blocks.
fn longForm(k: usize, rows: usize) bool {
    return k >= 4096 and k % 1024 == 0 and rows <= 128 and round_forms.wide();
}

/// `splitOf` of a kept bf16 weight: four parts of a long K stay faster up to 128 rows.
fn keptSplit(k: usize, rows: usize) usize {
    if (k >= 4096 and rows > 96 and rows <= 128 and round_forms.on(.keep4)) return 4;
    return splitOf(k, rows);
}

pub const Kernel = struct {
    codes: mlx.mlx_fast_metal_kernel,
    codes_joined: mlx.mlx_fast_metal_kernel,
    /// `codes` in tiles of 16 columns, the same words.
    codes16: mlx.mlx_fast_metal_kernel,
    dense: mlx.mlx_fast_metal_kernel,
    dense_slim: mlx.mlx_fast_metal_kernel,
    dense_roped: mlx.mlx_fast_metal_kernel,
    blocks: mlx.mlx_fast_metal_kernel,
    blocks_roped: mlx.mlx_fast_metal_kernel,
    codes_roped: mlx.mlx_fast_metal_kernel,
    // The exact layout test compares the kept weight's two layouts with the same product.
    reference_kept: if (@import("builtin").is_test) bool else void = if (@import("builtin").is_test) false else {},

    pub fn build() !Kernel {
        const codes = try dsv41.buildKernel("dsv41tp_dec_wide_proj", &.{ "x", "w", "scales" }, &.{"y"}, SOURCE, HEADER);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(codes);
        const joined = try dsv41.buildKernel("dsv41tp_dec_wide_joined", &.{ "x", "w", "scales" }, &.{"y"}, JOINED_SOURCE, HEADER);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(joined);
        const dense = try dsv41.buildKernel("dsv41tp_dec_wide_dense", &.{ "x", "w" }, &.{"y"}, DENSE_SOURCE, DENSE_HEADER);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(dense);
        const dense_roped = try dsv41.buildKernel("dsv41tp_dec_wide_roped", &.{ "x", "w", "periods", "off" }, &.{"y"}, ROPED_SOURCE, DENSE_HEADER);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(dense_roped);
        const blocks = try dsv41.buildKernel("dsv41tp_dec_wide_blocks", &.{ "x", "w" }, &.{"y"}, comptime swapped(DENSE_SOURCE, &in_blocks), BLOCKS_HEADER);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(blocks);
        const blocks_roped = try dsv41.buildKernel("dsv41tp_dec_wide_blocks_roped", &.{ "x", "w", "periods", "off" }, &.{"y"}, comptime swapped(ROPED_SOURCE, &in_blocks), BLOCKS_HEADER);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(blocks_roped);
        const slim = try dsv41.buildKernel("dsv41tp_dec_wide_slim", &.{ "x", "w" }, &.{"y"}, SLIM_SOURCE, DENSE_HEADER);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(slim);
        const codes_roped = try dsv41.buildKernel("dsv41tp_dec_wide_codes_roped", &.{ "x", "w", "scales", "periods", "off" }, &.{"y"}, CODES_ROPED_SOURCE, HEADER);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(codes_roped);
        const codes16 = try dsv41.buildKernel("dsv41tp_dec_query16", &.{ "x", "w", "scales" }, &.{"y"}, SHORT_SOURCE, SHORT_HEADER);
        return .{ .codes = codes, .codes16 = codes16, .codes_joined = joined, .dense = dense, .dense_slim = slim, .dense_roped = dense_roped, .blocks = blocks, .blocks_roped = blocks_roped, .codes_roped = codes_roped };
    }

    pub fn deinit(self: Kernel) void {
        for ([_]mlx.mlx_fast_metal_kernel{ self.codes, self.codes16, self.codes_joined, self.dense, self.dense_roped, self.blocks, self.blocks_roped, self.dense_slim, self.codes_roped }) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
    }

    /// The kernel of a bf16 weight with K in `split` parts.
    fn bf16(self: Kernel, split: usize) mlx.mlx_fast_metal_kernel {
        return if (split == 8) self.dense_slim else self.dense;
    }

    /// The parts of K of the router and the compressor.
    fn longSplit(x: A) usize {
        const s = mlx.getShape(x);
        return if (s.len == 2 and longForm(@intCast(s[1]), @intCast(s[0]))) 8 else 4;
    }

    /// The router's f32 logits of the bf16 rows `x` over the bf16 weight `w`, or null where the launch does not serve them.
    pub fn router(self: Kernel, sc: *dsv41.Scope, w: A, x: A) !?A {
        const s = mlx.getShape(x);
        if (s.len == 2 and s[1] == 5120 and trunk.routerInEight(@intCast(s[0])) and std.mem.eql(c_int, mlx.getShape(w), &.{ 384, 5120 })) {
            // Rows that `longForm` leaves to four parts; the compressor stays there.
            return denseRows(self.dense_slim, sc, w, x, 56, 8, .float32);
        }
        const split = longSplit(x);
        return denseRows(self.bf16(split), sc, w, x, least_router, split, .float32);
    }

    /// The compressor's f32 rows, as `router`'s; null below the fewest rows it was timed at.
    pub fn compressor(self: Kernel, sc: *dsv41.Scope, w: A, x: A) !?A {
        const split = longSplit(x);
        return denseRows(self.bf16(split), sc, w, x, least_query, split, .float32);
    }

    /// `l` over the bf16 rows `x` by the copy of its weight a load keeps, or null without one or where the launch does not serve them.
    pub fn kept(self: Kernel, sc: *dsv41.Scope, l: *const dsv41.Lin, x: A) !?A {
        if (l.kept.ctx == null) return null;
        const s = mlx.getShape(x);
        if (s.len != 2) return null;
        const p = shapeOf(l.kept, x, least_query, keptSplit(@intCast(s[1]), @intCast(s[0]))) orelse return null;
        const new = inBlocks(l, p.k, p.rows);
        return denseRows(if (new) self.blocks else self.dense, sc, if (new) l.blocks else l.kept, x, least_query, p.split, .bfloat16);
    }

    fn denseRows(kern: mlx.mlx_fast_metal_kernel, sc: *dsv41.Scope, w: A, x: A, from: usize, split: usize, out: mlx.mlx_dtype) !?A {
        const p = shapeOf(w, x, from, split) orelse return null;
        const h = try sc.reshape(x, &.{ 1, ci(p.rows), ci(p.k) });
        return try launch(kern, sc, &.{ h, w }, 2, out, p);
    }

    /// Whether a launch of `rows` rows reads the copy in blocks: each of the two weights that may have one has a form of its own.
    fn inBlocks(l: *const dsv41.Lin, k: usize, rows: usize) bool {
        return l.blocks.ctx != null and if (k >= 4096) longForm(k, rows) else round_forms.on(.heads_blocks);
    }

    /// What `denseRows` serves.
    fn shapeOf(w: A, x: A, from: usize, split: usize) ?Shape {
        const s = mlx.getShape(x);
        const t = mlx.getShape(w);
        if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .bfloat16 or s.len != 2 or t.len != 2 or s[1] != t[1]) return null;
        const p: Shape = .{ .groups = 1, .rows = @intCast(s[0]), .k = @intCast(s[1]), .n = @intCast(t[0]), .split = split };
        return if (p.rows < from or p.rows > most or p.k % (128 * split) != 0 or p.n % 32 != 0) null else p;
    }

    /// Positions `[rows]`, periods of `last / 2` pairs: the last `last` numbers of every `head` are roped.
    pub const Rope = struct { pos: A, periods: A, head: usize, last: usize };

    /// `kept` and the rope behind it in one launch, the same words; null where `kept` declines or the weight falls into parts.
    pub fn roped(self: Kernel, sc: *dsv41.Scope, l: *const dsv41.Lin, x: A, r: Rope) !?A {
        if (l.kept.ctx == null) return null;
        var p = shapeOf(l.kept, x, least_query, 1) orelse return null;
        if (splitOf(p.k, p.rows) != 1 or r.last == 0 or r.last > r.head or r.last % 32 != 0 or r.head % 32 != 0 or p.n % r.head != 0) return null;
        p.head = r.head;
        p.last = r.last;
        if (round_forms.wide() and (!@import("builtin").is_test or !self.reference_kept)) if (codesShape(l, mlx.getShape(x))) |c| if (c.split == 1) {
            const half = try sc.astype(try sc.reshape(x, &.{ 1, ci(p.rows), ci(p.k) }), .float16);
            return try launch(self.codes_roped, sc, &.{ half, l.w, l.s, r.periods, r.pos }, 2, .bfloat16, p);
        };
        const h = try sc.reshape(x, &.{ 1, ci(p.rows), ci(p.k) });
        const new = inBlocks(l, p.k, p.rows);
        return try launch(if (new) self.blocks_roped else self.dense_roped, sc, &.{ h, if (new) l.blocks else l.kept, r.periods, r.pos }, 2, .bfloat16, p);
    }

    /// `l` over `x` `[rows, k]` or `[groups, rows, k]` in bf16, or null where the launch does not serve them.
    pub fn apply(self: Kernel, sc: *dsv41.Scope, l: *const dsv41.Lin, x: A) !?A {
        const s = mlx.getShape(x);
        if (mlx.mlx_array_dtype(x) != .bfloat16) return null;
        const p = codesShape(l, s) orelse return null;
        const h = try sc.astype(try sc.reshape(x, &.{ ci(p.groups), ci(p.rows), ci(p.k) }), .float16);
        return try launch(self.codes, sc, &.{ h, l.w, l.s }, s.len, .bfloat16, p);
    }

    /// The numbers `both` reads a row and group of `a`, or null where it does not serve `rows` rows of `a` and then `b`.
    pub fn bothServes(a: *const dsv41.Lin, b: *const dsv41.Lin, rows: usize) ?usize {
        const w = mlx.getShape(a.w);
        if (w.len != 3) return null;
        const k = 4 * w[2];
        const p = codesShape(a, &.{ w[0], ci(rows), k }) orelse return null;
        _ = codesShape(b, &.{ ci(rows), ci(p.groups * p.n) }) orelse return null;
        return p.k;
    }

    /// `b` over `a` over the half rows `x` `[groups, rows, k]` (`bothServes`): `apply` twice, without the copies between the two.
    pub fn both(self: Kernel, sc: *dsv41.Scope, a: *const dsv41.Lin, b: *const dsv41.Lin, x: A) !A {
        const p = codesShape(a, mlx.getShape(x)) orelse return error.WideDeclined;
        const n = p.groups * p.n;
        const q = codesShape(b, &.{ ci(p.rows), ci(n) }) orelse return error.WideDeclined;
        const y = try launch(self.codes_joined, sc, &.{ x, a.w, a.s }, 2, .float16, p);
        return launch(self.codes, sc, &.{ try sc.reshape(y, &.{ 1, ci(p.rows), ci(n) }), b.w, b.s }, 2, .bfloat16, q);
    }

    /// One tile of a grouped step. A blocked kernel writes all groups side by side,
    /// the ordinary kernel writes one ungrouped product. Keep apply's width limit intact.
    /// `cols`: the columns of the kernel's tile, 32 or `codes16`'s.
    pub fn few(sc: *dsv41.Scope, kernel: mlx.mlx_fast_metal_kernel, l: *const dsv41.Lin, x: A, split: usize, blocked: bool, cols: usize) !?A {
        if (mlx.mlx_array_dtype(x) != .bfloat16 or (split != 2 and split != 8)) return null;
        const s = mlx.getShape(x);
        if (s.len != (if (blocked) @as(usize, 3) else 2)) return null;
        var p = codesFrom(l, s, 5) orelse return null;
        if (p.rows >= least or p.k % (128 * split) != 0) return null;
        const w = if (blocked) l.blocks else l.w;
        if (w.ctx == null or !std.mem.eql(c_int, mlx.getShape(w), mlx.getShape(l.w))) return null;
        // The narrow text holds the 32-row tile alone.
        if (cols == 16 and p.rows <= 16) return null;
        p.cols = cols;
        p.split = split;
        const h = try sc.astype(try sc.reshape(x, &.{ ci(p.groups), ci(p.rows), ci(p.k) }), .float16);
        return try launch(kernel, sc, &.{ h, w, l.s }, 2, .bfloat16, p);
    }

    /// What `l` over rows of shape `s` takes, or null where the launch does not serve it.
    fn codesShape(l: *const dsv41.Lin, s: []const c_int) ?Shape {
        return codesFrom(l, s, least);
    }

    fn codesFrom(l: *const dsv41.Lin, s: []const c_int, from: usize) ?Shape {
        const w = mlx.getShape(l.w);
        if (l.s.ctx == null or l.b.ctx != null or l.qp.mode != .mxfp8 or l.qp.bits != 8 or l.qp.group_size != 32) return null;
        if (s.len != w.len or (s.len != 2 and s.len != 3)) return null;
        const rows: usize = @intCast(s[s.len - 2]);
        const k: usize = @intCast(s[s.len - 1]);
        const n: usize = @intCast(w[w.len - 2]);
        const groups: usize = if (s.len == 3) @intCast(s[0]) else 1;
        if (rows < from or rows > most or k % 128 != 0 or n % 32 != 0 or w[w.len - 1] != ci(k / 4)) return null;
        if (s.len == 3 and w[0] != s[0]) return null;
        return .{ .groups = groups, .rows = rows, .k = k, .n = n, .split = splitOf(k, rows) };
    }

    const Shape = struct { groups: usize, rows: usize, k: usize, n: usize, split: usize, cols: usize = 32, head: usize = 0, last: usize = 0 };

    /// `axes`: 3 with the groups in front, 2 with their columns side by side.
    fn launch(kern: mlx.mlx_fast_metal_kernel, sc: *dsv41.Scope, ins: []const A, axes: usize, out: mlx.mlx_dtype, p: Shape) !A {
        const shape = if (axes == 3) [_]c_int{ ci(p.groups), ci(p.rows), ci(p.n) } else [_]c_int{ ci(p.rows), ci(p.groups * p.n), 0 };
        if (@import("builtin").is_test) if (decode.stand_in) |make| return sc.keep(try make(ins, "wide product", shape[0..axes], out, sc.s));
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, axes, out));
        const threads = 32 * p.split;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(p.groups * (p.n / p.cols) * ((p.rows + 31) / 32) * threads), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(threads), 1, 1));
        for ([_]struct { [*:0]const u8, usize }{ .{ "K", p.k }, .{ "N", p.n }, .{ "SPLIT", p.split } }) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
        if (p.head > 0) for ([_]struct { [*:0]const u8, usize }{ .{ "HD", p.head }, .{ "RD", p.last } }) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out));
        const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
        var y = mlx.mlx_array_new();
        return sc.res(mlx.mlx_vector_array_get(&y, ov, 0), &y);
    }
};

/// For tests: synthetic MXFP8 weights without NaN codes, evaluated.
pub fn weights(sc: *dsv41.Scope, groups: usize, n: usize, k: usize) !dsv41.Lin {
    const w = [_]c_int{ ci(groups), ci(n), ci(k / 4) };
    const s = [_]c_int{ ci(groups), ci(n), ci(k / 32) };
    const from: usize = @intFromBool(groups == 1);
    const l: dsv41.Lin = .{
        .w = try sc.keep(try nax.maskBits(sc, w[from..], 3, try sc.u(0xBFBFBFBF))),
        .s = try nax.scaleBytes(sc, s[from..], 4),
        .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 },
    };
    try dsv41.evalAll(&.{ l.w, l.s });
    return l;
}

pub fn inputs(sc: *dsv41.Scope, groups: usize, rows: usize, k: usize) !A {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 5));
    var x = mlx.mlx_array_new();
    const shape = [_]c_int{ ci(groups), ci(rows), ci(k) };
    const from: usize = @intFromBool(groups == 1);
    try mlx.check(mlx.mlx_random_normal(&x, shape[from..].ptr, shape.len - from, .bfloat16, 0, 0.5, key, sc.s));
    const h = try sc.keep(x);
    try dsv41.evalAll(&.{h});
    return h;
}

/// MLX's product, whatever the rows.
fn product(sc: *dsv41.Scope, l: *const dsv41.Lin, x: A) !A {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_quantized_matmul(&o, x, l.w, l.s, l.b, true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), l.qp.mode.cstr(), sc.s), &o);
}

const Case = struct { groups: usize = 1, n: usize, k: usize };

fn checkWords(sc: *dsv41.Scope, a: A, b: A) !void {
    try testing.expectEqualSlices(c_int, mlx.getShape(a), mlx.getShape(b));
    var eq = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_equal(&eq, try sc.view(a, .uint16), try sc.view(b, .uint16), false, sc.s));
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_eval(eq));
    var same = false;
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    try testing.expect(same);
}

test "wide proj: declines what it does not serve" {
    var sc = dsv41.Scope.init(testing.allocator, mlx.mlx_default_cpu_stream_new());
    defer sc.deinit();
    const none: Kernel = .{ .codes = undefined, .codes16 = undefined, .codes_joined = undefined, .dense = undefined, .dense_roped = undefined, .blocks = undefined, .blocks_roped = undefined, .dense_slim = undefined, .codes_roped = undefined };
    const w = try sc.ones(&.{ 32, 32 }, .uint32);
    const l: dsv41.Lin = .{ .w = w, .s = w, .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 } };
    for ([_][]const c_int{ &.{ 32, 128 }, &.{ most + 1, 128 }, &.{ 64, 64 }, &.{ 2, 64, 128 } }) |shape| try testing.expectEqual(null, try none.apply(&sc, &l, try sc.ones(shape, .bfloat16)));
    try testing.expectEqual(null, try none.apply(&sc, &l, try sc.ones(&.{ 64, 128 }, .float32)));
    try testing.expectEqual(null, try none.apply(&sc, &.{ .w = w }, try sc.ones(&.{ 64, 128 }, .bfloat16)));
    var other = l;
    other.qp.bits = 4;
    try testing.expectEqual(null, try none.apply(&sc, &other, try sc.ones(&.{ 64, 128 }, .bfloat16)));
    try testing.expectEqual(null, try none.kept(&sc, &l, try sc.ones(&.{ 256, 128 }, .bfloat16)));
    var copied = l;
    copied.kept = try sc.ones(&.{ 32, 128 }, .bfloat16);
    try testing.expectEqual(null, try none.kept(&sc, &copied, try sc.ones(&.{ least_query - 1, 128 }, .bfloat16)));
    // Without a copy, too few rows, a head that is no whole tile, or a weight in parts.
    const turn: Kernel.Rope = .{ .pos = w, .periods = w, .head = 32, .last = 32 };
    try testing.expectEqual(null, try none.roped(&sc, &l, try sc.ones(&.{ 64, 128 }, .bfloat16), turn));
    try testing.expectEqual(null, try none.roped(&sc, &copied, try sc.ones(&.{ least_query - 1, 128 }, .bfloat16), turn));
    for ([_][2]usize{ .{ 48, 32 }, .{ 32, 16 }, .{ 32, 0 }, .{ 32, 64 }, .{ 64, 32 } }) |c| try testing.expectEqual(null, try none.roped(&sc, &copied, try sc.ones(&.{ 64, 128 }, .bfloat16), .{ .pos = w, .periods = w, .head = c[0], .last = c[1] }));
    copied.kept = try sc.ones(&.{ 32, 4096 }, .bfloat16);
    try testing.expectEqual(null, try none.roped(&sc, &copied, try sc.ones(&.{ 64, 4096 }, .bfloat16), turn));
    const gate = try sc.ones(&.{ 384, 512 }, .bfloat16);
    for ([_][]const c_int{ &.{ least_router - 1, 512 }, &.{ most + 1, 512 }, &.{ 256, 1024 } }) |shape| try testing.expectEqual(null, try none.router(&sc, gate, try sc.ones(shape, .bfloat16)));
    try testing.expectEqual(null, try none.router(&sc, gate, try sc.ones(&.{ 256, 512 }, .float32)));
    try testing.expectEqual(null, try none.router(&sc, try sc.ones(&.{ 384, 512 }, .float32), try sc.ones(&.{ 256, 512 }, .bfloat16)));
    // K has to fall into four whole parts, the columns into whole tiles.
    try testing.expectEqual(null, try none.router(&sc, try sc.ones(&.{ 384, 640 }, .bfloat16), try sc.ones(&.{ 256, 640 }, .bfloat16)));
    try testing.expectEqual(null, try none.router(&sc, try sc.ones(&.{ 40, 512 }, .bfloat16), try sc.ones(&.{ 256, 512 }, .bfloat16)));
}

test "wide proj: the bf16 loop decodes nothing and reads no scale" {
    for ([_][]const u8{ "scales", "uchar", "half*", "fp8" }) |word| for ([_][]const u8{ DENSE_SOURCE, DENSE_HEADER }) |text| {
        const body = if (std.mem.indexOf(u8, text, "inline void")) |at| text[at..] else text[std.mem.indexOf(u8, text, "const uint lane").?..];
        try testing.expect(std.mem.indexOf(u8, body, word) == null);
    };
}

test "wide proj: eight parts keep seven sums of a group, 28 KB, and the part that adds reads each of them" {
    try testing.expectEqual(1, std.mem.count(u8, SLIM_SOURCE, "side[SPLIT > 1 ? (SPLIT - 1) * 1024 : 1]"));
    try testing.expectEqual(1, std.mem.count(u8, SLIM_SOURCE, "if (part != 0) side[(part - 1) * 1024 + lane * 32 + i] = acc[i];"));
    try testing.expectEqual(1, std.mem.count(u8, SLIM_SOURCE, "for (uint p = 1; p < uint(SPLIT); ++p) acc[i] += side[(p - 1) * 1024 + lane * 32 + i];"));
    try testing.expectEqual(3, std.mem.count(u8, SLIM_SOURCE, "side["));
}

test "wide proj: eight parts of the router and the query weight in blocks only in wide rounds, of a long K up to 128 rows" {
    defer round_forms.use(round_forms.all);
    var sc = dsv41.Scope.init(testing.allocator, mlx.mlx_default_cpu_stream_new());
    defer sc.deinit();
    for ([_]bool{ false, true }) |new| {
        const saved = if (new) round_forms.enter(28) else null;
        defer if (saved) |prev| round_forms.leave(prev);
        for (least_query..most + 1) |rows| {
            try testing.expectEqual(1, keptSplit(1280, rows));
            try testing.expectEqual(@as(usize, if (rows <= 128) 4 else 2), keptSplit(5120, rows));
            // The query heads' copy has a form of its own, on here.
            const w = try sc.f(0);
            const both: dsv41.Lin = .{ .w = w, .kept = w, .blocks = w };
            const one: dsv41.Lin = .{ .w = w, .kept = w };
            try testing.expectEqual(new and rows <= 128, Kernel.inBlocks(&both, 5120, rows));
            try testing.expect(Kernel.inBlocks(&both, 1280, rows) and !Kernel.inBlocks(&one, 5120, rows) and !Kernel.inBlocks(&one, 1280, rows));
            try testing.expectEqual(@as(usize, if (rows > 96) 2 else 4), splitOf(4096, rows));
        }
        for ([_]c_int{ 96, 128, 129 }) |rows| {
            const x = try sc.ones(&.{ rows, 5120 }, .bfloat16);
            try testing.expectEqual(@as(usize, if (new and rows <= 128) 8 else 4), Kernel.longSplit(x));
            try testing.expectEqual(4, Kernel.longSplit(try sc.ones(&.{ rows, 4608 }, .bfloat16)));
        }
    }
}

test "wide proj: only keep4 keeps four parts, of a long K from 97 to 128 rows" {
    defer round_forms.use(round_forms.all);
    for ([_]bool{ false, true }) |new| {
        round_forms.set(if (new) &.{.keep4} else &.{});
        for (least_query..most + 1) |rows| {
            try testing.expectEqual(1, keptSplit(1280, rows));
            try testing.expectEqual(if (new and rows > 96 and rows <= 128) 4 else splitOf(5120, rows), keptSplit(5120, rows));
        }
    }
}

test "wide proj: matches MLX's product to rounding" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !@import("mlx_serve").mlx_device.naxAvailable()) return error.SkipZigTest;
    const k = try Kernel.build();
    defer k.deinit();
    // One part, two parts and groups.
    for ([_]Case{ .{ .n = 256, .k = 1280 }, .{ .n = 64, .k = 2176 }, .{ .groups = 4, .n = 64, .k = 4096 } }) |p| try check(testing.allocator, k, p);
}

fn check(gpa: std.mem.Allocator, k: Kernel, p: Case) !void {
    var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    const l = try weights(&sc, p.groups, p.n, p.k);
    for ([_]usize{ 33, 48, 49, 64, 85, 96, 113, 128, 160, 192, 193, 256, 320, 384 }) |rows| {
        const x = try inputs(&sc, p.groups, rows, p.k);
        const want = try product(&sc, &l, x);
        const got = try k.apply(&sc, &l, x) orelse return error.WideDeclined;
        try testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
        const e = try nax.compare(&sc, want, got, p.groups * rows, p.n);
        try testing.expect(e.control > 0.5);
        try testing.expect(e.worst < 0.01);
    }
}

test "wide proj: a kept bf16 weight matches MLX's product over its codes to rounding, at every width" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !@import("mlx_serve").mlx_device.naxAvailable()) return error.SkipZigTest;
    defer round_forms.use(round_forms.all);
    const k = try Kernel.build();
    defer k.deinit();
    // The latent and window projection, also in four parts and from its copy in blocks, and the query heads.
    for ([_]Case{ .{ .n = 1792, .k = 5120 }, .{ .n = 1792, .k = 5120 }, .{ .n = 1792, .k = 5120 }, .{ .n = 512, .k = 1280 } }, 0..) |p, i| {
        const forms: []const round_forms.Form = if (i == 1 or i == 2) &.{.keep4} else &.{};
        var held = dsv41.Scope.init(testing.allocator, mlx.gpuStream());
        defer held.deinit();
        var l = try weights(&held, 1, p.n, p.k);
        l.kept = try l.dense(&held, .bfloat16);
        try dsv41.evalAll(&.{l.kept});
        if (i == 2) {
            l.blocks = try blocksOf(&held, l.kept);
            try dsv41.evalAll(&.{l.blocks});
        }
        for (least_query..most + 1) |rows| {
            var sc = dsv41.Scope.init(testing.allocator, mlx.gpuStream());
            defer sc.deinit();
            const x = try inputs(&sc, 1, rows, p.k);
            const want = try product(&sc, &l, x);
            round_forms.set(forms);
            const got = blk: {
                const saved = if (i == 2) round_forms.enter(28) else null;
                defer if (saved) |prev| round_forms.leave(prev);
                break :blk try k.kept(&sc, &l, x) orelse return error.KeptDeclined;
            };
            if (i == 2) {
                // The copy moves no word of the launch over the ordinary weight.
                try checkWords(&sc, try k.kept(&sc, &l, x) orelse return error.KeptDeclined, got);
            }
            try testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
            const e = try nax.compare(&sc, want, got, rows, p.n);
            try testing.expect(e.control > 0.5);
            try testing.expect(e.worst < 0.01);
        }
    }
}

test "wide proj: the router's logits and the compressor's rows match an f32 product to rounding, at every width" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !@import("mlx_serve").mlx_device.naxAvailable()) return error.SkipZigTest;
    defer round_forms.use(round_forms.all);
    const k = try Kernel.build();
    defer k.deinit();
    var held = dsv41.Scope.init(testing.allocator, mlx.gpuStream());
    defer held.deinit();
    const w = try inputs(&held, 1, 384, 5120);
    for ([_]bool{ false, true }) |eight| for (least_query..if (eight) 128 + 1 else most + 1) |rows| {
        const saved = if (eight) round_forms.enter(28) else null;
        defer if (saved) |prev| round_forms.leave(prev);
        var sc = dsv41.Scope.init(testing.allocator, mlx.gpuStream());
        defer sc.deinit();
        const x = try sc.op1(mlx.mlx_negative, try inputs(&sc, 1, rows, 5120));
        const want = try sc.matmul(try sc.astype(x, .float32), try sc.t2(try sc.astype(w, .float32)));
        for ([_]?A{ if (rows < least_router) null else try k.router(&sc, w, x) orelse return error.RouterDeclined, try k.compressor(&sc, w, x) orelse return error.CompressorDeclined }) |y| {
            const got = y orelse continue;
            try testing.expectEqual(.float32, mlx.mlx_array_dtype(got));
            try testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
            const e = try nax.compare(&sc, want, got, rows, 384);
            try testing.expect(e.control > 0.5);
            try testing.expect(e.worst < 0.001);
        }
    };
}

test "wide proj: a round's router in eight parts, logits to rounding and six ordered picks" {
    const previous = round_forms.enter(28);
    defer round_forms.leave(previous);
    const metal = mlx.metalKernelsAvailable() and !mlx.virtualGpu() and @import("mlx_serve").mlx_device.naxAvailable();
    const s = if (metal) mlx.gpuStream() else mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var m: dsv41.Dsv41Model = undefined;
    m.batch = .{ .wide_proj = if (metal) try Kernel.build() else std.mem.zeroes(Kernel) };
    defer if (metal) m.batch.wide_proj.?.deinit();
    if (metal) {
        m.gate_kernel = try dsv41.buildKernel("dsv41tp_gate", &.{ "x", "w" }, &.{"logits"}, dsv41.GATE_SOURCE, "");
        m.route_kernel = try dsv41.buildKernel("dsv41tp_route", &.{ "logits", "bias", "scal" }, &.{ "idx", "wts" }, dsv41.ROUTE_SOURCE, "");
    }
    defer if (metal) {
        _ = mlx.mlx_fast_metal_kernel_free(m.gate_kernel);
        _ = mlx.mlx_fast_metal_kernel_free(m.route_kernel);
    };
    m.cfg.router_scaling_factor = 1.5;
    m.cfg.moe_route_norm = true;
    const old = decode.stand_in;
    defer decode.stand_in = old;
    decode.stand_in = if (metal) null else &struct {
        fn stand(ins: []const A, _: []const u8, shape: []const c_int, dt: mlx.mlx_dtype, stream: mlx.mlx_stream) !A {
            try testing.expectEqual(.float32, dt);
            try testing.expectEqualSlices(c_int, &.{ 1, shape[0], 5120 }, mlx.getShape(ins[0]));
            try testing.expectEqualSlices(c_int, &.{ 384, 5120 }, mlx.getShape(ins[1]));
            try testing.expectEqual(384, shape[1]);
            var sc = dsv41.Scope.init(testing.allocator, stream);
            defer sc.deinit();
            return sc.out(try sc.zeros(shape, dt));
        }
    }.stand;
    var held = dsv41.Scope.init(testing.allocator, s);
    defer held.deinit();
    var ly: dsv41.Layer = undefined;
    ly.top_k = 6;
    ly.gate_w = if (metal) try held.astype(try held.mul(try inputs(&held, 1, 384, 5120), try held.f(0.03125)), .bfloat16) else try held.zeros(&.{ 384, 5120 }, .bfloat16);
    ly.gate_bias = try held.zeros(&.{ 1, 384 }, .float32);
    for ([_]usize{ 55, 56, 64, 80, 81, 82, 88, 95, 96, 128, 129, 193, 384, 385 }) |r| {
        var sc = dsv41.Scope.init(testing.allocator, s);
        defer sc.deinit();
        const x = if (metal) try sc.op1(mlx.mlx_negative, try inputs(&sc, 1, r, 5120)) else try sc.zeros(&.{ ci(r), 5120 }, .bfloat16);
        const k = m.batch.wide_proj.?;
        const ref = if (metal) try dsv41.gateRows(&sc, &m, &ly, x) else A{ .ctx = null };
        const saved = trunk.enter(28, r, false);
        defer trunk.leave(saved);
        const ran = r >= 56 and r <= 95;
        try testing.expectEqual(null, try k.router(&sc, ly.gate_w, try sc.astype(x, .float32)));
        const got = try k.router(&sc, ly.gate_w, x);
        try testing.expectEqual(ran or (r >= least_router and r <= most), got != null);
        if (!metal or !ran) continue;
        const want = try sc.matmul(try sc.astype(x, .float32), try sc.t2(try sc.astype(ly.gate_w, .float32)));
        const err = try nax.compare(&sc, want, got.?, r, 384);
        try testing.expect(err.worst < 0.0001 and err.control > 0.5);
        const before = try dsv41.routeFrom(&sc, &m, &ly, ref);
        const after = try dsv41.routeFrom(&sc, &m, &ly, got.?);
        try checkWords(&sc, before.idx, after.idx);
        try testing.expect((try nax.compare(&sc, before.wts, after.wts, r, 6)).worst < 0.0001);
    }
}

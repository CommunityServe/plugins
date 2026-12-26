//! A wide prompt layer's attention gather (the model's `attnGather`) on two changes that move only which threads compute
//! a word, never how it is computed.
//!
//! pv runs at 64 output columns a threadgroup instead of attn_pv.metal's 128. `derivePv64` makes that text at load from the
//! one the plugin compiles: the tile constant, the staging registers, and the fetch and the store at 32 bytes a thread.
//! Every output word is the same contraction: the same 32 keys a step in the same order on the same tensor op, accumulated
//! in f32, then the same epilogue.
//!
//! The tensor-op launches go three-dimensional, as MLX's own NAX GEMMs do: threadgroup (32, 1, 4) over (x / 4, rows, 4)
//! threads, not (128, 1, 1) over (x, rows, 1). The threadgroups' positions and each thread's 1D index are the same, and a
//! thread's simdgroup is z. sm keeps its launch.
//! copied_from: mlx-serve src/plugins/deepseek_v41/prompt/attn_core.zig at 60ae12c3 (trimmed).

const std = @import("std");
const kernelSource = @import("../../kernel_text.zig").source;

pub const Error = error{
    /// A statement `derivePv64` rewrites is not in the stock attn_pv text exactly once.
    AttnCorePvStatement,
};

pub const Launch = struct { grid: [3]c_int, tg: [3]c_int };

/// `tgs` threadgroups a row of four simdgroups each, one behind the other in z.
pub fn launchTgs(tgs: usize, rows: usize) Launch {
    return .{ .grid = .{ @intCast(32 * tgs), @intCast(rows), 4 }, .tg = .{ 32, 1, 4 } };
}

/// One statement `derivePv64` replaces and its DT-64 form.
pub const Sub = struct { old: []const u8, new: []const u8 };
/// The stock attn_pv statements at DT 64: the tile constant; the staging registers (2 uint4: 16 of a key's columns a
/// thread, the four `part`s of the 32 keys' `kk` covering 64); the fetch and the store at 16 columns a `part`.
pub const pv64_subs = [_]Sub{
    .{ .old = "constexpr int DT = 128;\n", .new = "constexpr int DT = 64;\n" },
    .{
        .old = "const int kk = int(lid >> 2);\nconst int part = int(lid & 3);\nuint4 reg[4];\n",
        .new = "const int kk = int(lid >> 2);\nconst int part = int(lid & 3);\nuint4 reg[2];\n",
    },
    .{
        .old = "  const device uint4* src = (const device uint4*)(vrow + dt * DT + part * 32);\n#pragma clang loop unroll(full)\n  for (int i = 0; i < 4; i++) reg[i] = live ? src[i] : uint4(0);\n",
        .new = "  const device uint4* src = (const device uint4*)(vrow + dt * DT + part * 16);\n#pragma clang loop unroll(full)\n  for (int i = 0; i < 2; i++) reg[i] = live ? src[i] : uint4(0);\n",
    },
    .{
        .old = "  threadgroup uint4* dst = (threadgroup uint4*)(Vs[buf] + kk * DT + part * 32);\n#pragma clang loop unroll(full)\n  for (int i = 0; i < 4; i++) dst[i] = reg[i];\n",
        .new = "  threadgroup uint4* dst = (threadgroup uint4*)(Vs[buf] + kk * DT + part * 16);\n#pragma clang loop unroll(full)\n  for (int i = 0; i < 2; i++) dst[i] = reg[i];\n",
    },
};

/// pv's DT-64 text from the stock one (the caller frees it): every `pv64_subs` statement replaced, the rest unchanged.
/// A statement missing, or there more than once, refuses by name (the load: the model builds pv at load).
pub fn derivePv64(a: std.mem.Allocator, stock: []const u8) (Error || error{OutOfMemory})![:0]u8 {
    return rewrite(a, stock, &pv64_subs);
}

/// The fragment kernels (kernels/attn_qk_frag.metal, attn_pv_frag.metal), for a rank of 32 heads: nothing is staged
/// in threadgroup memory and no step waits on a barrier. A lane loads its elements of the tensor op's right operand
/// (the keys, or the keys as values) straight from the rows they lie in, and the unit reads the left operand (the
/// queries, the probabilities) itself; the op is 32 x 32 x 32. Each output word is attn_qk_t's / attn_pv's
/// contraction: the same operands in the same order along the contracted axis into one f32 accumulator, then (pv) the
/// stock epilogue. A threadgroup is four simdgroups over 128 keys (scores) or 128 columns (heads).
pub const frag_heads = 32;
pub const frag_tile = 128;
pub const qk_frag_source = kernelSource("plugins/deepseek_v41/kernels/attn_qk_frag.metal");
pub const pv_frag_source = kernelSource("plugins/deepseek_v41/kernels/attn_pv_frag.metal");
pub const qk_frag4_source = "#define DSV41_FRAG4 1\n" ++ qk_frag_source;
pub const pv_frag4_source = "#define DSV41_FRAG4 1\n" ++ pv_frag_source;

/// Whether a span of `heads` heads of `d` channels over `keys` keys takes them. The grouped store rotates full groups of
/// four adjacent channels.
pub fn fragServes(heads: usize, d: usize, keys: usize, groups: usize, rope: usize) bool {
    return heads == frag_heads and keys % frag_tile == 0 and d == 512 and groups == 4 and rope <= d and rope % 4 == 0;
}

/// `stock` with every statement of `subs` replaced (the caller frees it). A statement missing, or there more than
/// once, refuses by name.
pub fn rewrite(a: std.mem.Allocator, stock: []const u8, subs: []const Sub) (Error || error{OutOfMemory})![:0]u8 {
    for (subs) |sb| if (std.mem.count(u8, stock, sb.old) != 1) return error.AttnCorePvStatement;
    var body = try a.dupe(u8, stock);
    for (subs) |sb| {
        const next = std.mem.replaceOwned(u8, a, body, sb.old, sb.new) catch |e| {
            a.free(body);
            return e;
        };
        a.free(body);
        body = next;
    }
    defer a.free(body);
    return a.dupeSentinel(u8, body, 0);
}

const testing = std.testing;

// ── tests ──

const stock_pv = kernelSource("plugins/deepseek_v41/kernels/attn_pv.metal");

test "attn_core pv64: the stock text at DT 64, every other statement unchanged" {
    const t = try derivePv64(testing.allocator, stock_pv);
    defer testing.allocator.free(t);
    try testing.expectEqual(@as(u8, 0), t.ptr[t.len]);
    for (pv64_subs) |sb| {
        try testing.expectEqual(@as(usize, 0), std.mem.count(u8, t, sb.old));
        try testing.expectEqual(@as(usize, 1), std.mem.count(u8, t, sb.new));
    }
    // the four statements put back give the stock text, byte for byte
    var back = try testing.allocator.dupe(u8, t);
    defer testing.allocator.free(back);
    for (pv64_subs) |sb| {
        const next = try std.mem.replaceOwned(u8, testing.allocator, back, sb.new, sb.old);
        testing.allocator.free(back);
        back = next;
    }
    try testing.expectEqualStrings(stock_pv, back);
    // what the rewrite rests on: 32 keys a step (kk, lid >> 2 of 128 threads), the stock op's shape from DT, a
    // simdgroup's columns and the tile's from DT in the epilogue and the plain store
    for ([_][]const u8{
        "constexpr int KS = 32;\n",
        "    HS, DT / NP, KS, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n",
        "const int n0 = NP > 1 ? int(sg) / (4 / NP) * (DT / NP) : 0;\n",
        "    const int d = dt * DT + n0 + int(ix[0]);\n",
        "  auto oo = O.template slice<DT / NP, HS>(dt * DT + n0, h0);\n",
        "threadgroup T Vs[2][KS * DT];\n",
    }) |w| try testing.expectEqual(@as(usize, 1), std.mem.count(u8, t, w));
    // a text without one of the statements is refused
    try testing.expectError(error.AttnCorePvStatement, derivePv64(testing.allocator, "constexpr int DT = 128;\n"));
    try testing.expectError(error.AttnCorePvStatement, derivePv64(testing.allocator, t));
}

test "attn_core frag4: only a 32-head rank's 512-channel shape with complete groups of four takes the fragment kernels" {
    try testing.expect(fragServes(32, 512, 1024, 4, 64));
    try testing.expect(!fragServes(64, 512, 1024, 4, 64));
    try testing.expect(!fragServes(32, 256, 1024, 4, 64));
    try testing.expect(!fragServes(32, 512, 1024 + 64, 4, 64));
    try testing.expect(!fragServes(32, 512, 1024, 8, 64));
    try testing.expect(!fragServes(32, 512, 1024, 4, 62));
}

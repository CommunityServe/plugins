//! The products of a wide round with its small matrices (q_a, kv_a, the experts' latent rows, the shared expert's gate and up) on the matrix units, from
//! BF16 numbers kept beside the codes: MLX makes those of the codes at each call, and cuts the inputs of so few outputs over several launches with
//! a sum behind them. Here a threadgroup holds the parts. `router_wide`'s text, the weights in blocks of 32 outputs by 32 inputs, so that a call of
//! the unit reads 2 KiB in a row. Another rounding than `lane_qmm`'s, that of MLX's product.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const router = @import("router_wide.zig");
const mlx = kit.mlx;
const Array = l.Array;
const shape = kit.mlx_ops.shape;

/// The rows it was timed at.
pub const least = 65;
pub const most = l.lane_rows;
/// Parts of K, a simdgroup each: `SPLIT` in the text.
const split = 4;
const side = 32;

/// The products made, and the matrices held.
pub var ran: usize = 0;
pub var held: usize = 0;

fn fits(n: u64, k: u64) bool {
    return n > 0 and k > 0 and n % side == 0 and k % (128 * split) == 0;
}

/// The bytes of the BF16 numbers that a load keeps beside the `codes` bytes of the pack's 8-bit tensor `name`.
pub fn billed(name: []const u8, codes: u64, k: u64) u64 {
    if (!std.mem.startsWith(u8, name, "model.layers.")) return 0;
    for ([_][]const u8{ ".q_a_proj.weight", ".kv_a_proj_with_mqa.weight", ".routed_expert_down_proj.weight", ".shared_experts.gate_proj.weight", ".shared_experts.up_proj.weight" }) |end| {
        if (!std.mem.endsWith(u8, name, end)) continue;
        // The shared gate and up are joined before the loader checks the number of outputs.
        const joined = std.mem.startsWith(u8, end, ".shared_experts.");
        if (k == 0 or codes % k != 0 or !fits(codes / k * @as(u64, if (joined) 2 else 1), k)) return 0;
        return 2 * codes;
    }
    return 0;
}

pub fn takes(rows: usize) bool {
    return rows >= least and rows <= most;
}

/// The prefetch and the product read the same layout. Only the measured
/// matrices start at 41 rows. The others still need 65.
pub fn reads(rows: usize, w: Array) bool {
    if (takes(rows)) return true;
    if (rows < 41 or rows >= least) return false;
    const sh = shape(w);
    return sh.len == 2 and sh[1] == 3072 and (sh[0] == 576 or sh[0] == 1024 or sh[0] == 1536);
}

/// Tests compare a round with the same weights in their original packed layout.
pub var refuse = false;

pub var kernel: l.Kernel = .{
    .name = "hy41tp_small_wide",
    .inputs = &.{ "x", "w" },
    .outputs = &.{"y"},
    .body = l.edited(l.edited(router.kernel_body,
        \\    if (live > 16) router_dot<32>(xp + k0, wp + k0, K, live, c);
        \\    else router_dot<16>(xp + k0, wp + k0, K, live, c);
    ,
        \\    if (live > 16) router_dot<32>(xp + k0, wp + 32 * k0, K, live, c);
        \\    else router_dot<16>(xp + k0, wp + 32 * k0, K, live, c);
    ), "n0 + (i / 8) % 2 * 16 + fn + i % 4] = acc[i];", "n0 + (i / 8) % 2 * 16 + fn + i % 4] = bfloat(acc[i]);"),
    .header = l.edited(l.edited(router.kernel_header, "b((device bfloat*)w, ext(32, 32), strides);", "b((device bfloat*)w, ext(32, 32), blocks);"), "  // The last live row", "  const metal::array<int, 2> blocks{1, 32};\n  // The last live row"),
};

/// The numbers of the 8-bit matrix `p` `[n, k]` in BF16.
pub fn numbers(g: *l.Graph, p: l.Packed) !Array {
    const n, const words = shape(p.w)[0..2].*;
    const codes = try g.astype(try g.reshape(try g.call(mlx.mlx_view, .{ p.w, .uint8 }), &.{ n, @divExact(words, 16), 64 }), .float32);
    const scales = try g.expandDims(try g.astype(p.scales, .float32), 2);
    const biases = try g.expandDims(try g.astype(p.biases, .float32), 2);
    return g.reshape(try g.astype(try g.add(try g.mul(codes, scales), biases), .bfloat16), &.{ n, 4 * words });
}

/// The numbers of the 8-bit matrix `p` `[n, k]` in BF16 and in blocks: `[n, k]` again, n / 32 rows of k / 32 blocks. Null where no kernel takes them.
pub fn blocks(g: *l.Graph, p: l.Packed) !?Array {
    const sh = shape(p.w);
    if (sh.len != 2) return null;
    const n = sh[0];
    const k = 4 * sh[1];
    if (!fits(@intCast(n), @intCast(k)) or !p.has(&.{n}, k, 8)) return null;
    const cut = try g.transpose(try g.reshape(try numbers(g, p), &.{ @divExact(n, side), side, @divExact(k, side), side }), &.{ 0, 2, 1, 3 });
    return try g.contiguous(try g.reshape(cut, &.{ n, k }));
}

/// `x` BF16 `[R, k]` times the matrix whose `blocks` are `w`, BF16. Null where it does not serve the call.
pub fn product(g: *l.Graph, w: Array, x: Array) !?Array {
    const n, const k = shape(w)[0..2].*;
    const r = shape(x)[0];
    if (@import("builtin").is_test and refuse) return null;
    if (!reads(@intCast(r), w) or !l.is(x, .bfloat16, &.{ r, k }) or !l.is(w, .bfloat16, &.{ n, k }) or !l.ready(g.s)) return null;
    const threads = 32 * split;
    const groups = @divExact(n, side) * @divTrunc(r + 31, 32);
    const out = try l.launch(g, &kernel, &.{ x, w }, .{ .grid = .{ groups * threads, 1, 1 }, .group = threads }, &.{ .{ "K", k }, .{ "N", n } }, 1, .{.{ &.{ r, n }, .bfloat16 }});
    ran += 1;
    return out[0];
}

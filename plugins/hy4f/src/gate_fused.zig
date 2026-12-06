//! The fused gate (`Config.gate_fused`; exact): an attention layer's output gate at a prompt's rows in one finish, on
//! this plugin's own turboexl3 (`t3.linearGateMulAt`, models/hy4f/gate.zig). The chain it replaces (model.zig
//! `attention`): o's transpose copy to [1, S, H v], the gate's linear in `act`, its f32 copy, MLX's sigmoid, the f32
//! multiply and the cast to `act` before o_proj. The fused call runs the gate's inner product by turboexl3 `linear`'s
//! own launches at these rows (the quant plugin's `matmul` is `t3.linear` at the pack's codebook), then a finish that writes
//! `act`(o * sigmoid(gate)) with o read where it lies: the rows [1, S, H, v] kv_b's kernel wrote (`Model.kvb_pf`,
//! `kvb_mix.matmulRows`: o is their transposed view, which the launch would copy back to [1, H, S, v]), else o's own
//! [1, H, S, v]; o_proj reads the product as it is: every word the chain's, at either `act`. Decode rows (<= 16), a gate
//! that is not a turboexl3_hy4f EXL3 linear, an o that is not f32 and a call turboexl3 declines run the chain.
//! The weights stay the quant plugin's: its table holds the trellis, suh and svh as the weight's `w`, `scales` and
//! `biases` (`projOf`), read where they lie. Why the model plugin and not the quant plugin: the quant ABI's table has
//! one projection a `matmul` and no operand for o, so a fused call through it would need a core change.
//! copied_from: CommunityServe/plugins plugins/hy4f/src/exl3.zig (`claimant`, `isTrellis`, `projOf`, `bind`'s
//! host binding, the decline count and the engaged line); edits: the gate's call, no groups.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const log = kit.log;
const t3 = @import("turboexl3");
const tkit = @import("turboexl3_kit");
const config = @import("../config.zig");

const Array = ops.Array;
const Graph = ops.Graph;
/// The SDK's projection (model.zig's `Linear`).
pub const Linear = @FieldType(kit.bases.blocks.moe.Moe.Weights, "router");

/// The quant plugin whose weights hold exllamav3's trellis, suh and svh.
pub const claimant = "turboexl3_hy4f";

/// Fused calls since load, and calls that ran the chain (decode rows, or turboexl3 declined).
pub var calls: u64 = 0;
pub var declined: u64 = 0;
/// Calls handed o in its heads layout (no rows from kv_b's kernel: its switches off, or rows it does not take); the
/// rest read o's rows where they lie.
pub var heads_calls: u64 = 0;
var said = false;

/// At load, with the switch on: this copy of turboexl3's kernels from the server's cache through its launcher (a load
/// without a host table, the tests', keeps mlx-c's own).
pub fn bind(host_raw: ?*const anyopaque) void {
    if (host_raw != null) if (kit.host.Host.of(host_raw)) |h| tkit.bind(h.t) else |_| {};
}

/// The pack's EXL3 codebook as turboexl3 decodes it (`Config.codebook`), set at load (`useCodebook`) before any forward:
/// the codebook of every turboexl3_hy4f linear (that plugin reads it from the same quantization_config and refuses a
/// linear whose marker disagrees), so every fused finish decodes with it. Null (a pack without one): `projOf` gives no
/// projection and every fused path runs the chain.
pub var dec: ?t3.format.Decode = null;

/// At load: the pack's codebook, `dec`
pub fn useCodebook(cb: ?config.Codebook) void {
    dec = if (cb) |c| switch (c) {
        .mcg => t3.format.Decode.mcg,
        .mul1 => t3.format.Decode.mul1,
    } else null;
}

/// A turboexl3_hy4f EXL3 linear as a fused finish hands it to turboexl3: its trellis, suh and svh and the pack's codebook
pub const Exl3 = struct { p: t3.Proj, dec: t3.format.Decode };

/// A weight is an EXL3 trellis: integer 16-bit [in/16, out/16, n], beside its suh and svh (f16).
pub fn isTrellis(w: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array) bool {
    if (w.ctx == null or suh.ctx == null or svh.ctx == null) return false;
    const dt = mlx.mlx_array_dtype(w);
    if (dt != .int16 and dt != .uint16) return false;
    if (mlx.mlx_array_ndim(w) != 3) return false;
    return mlx.mlx_array_dtype(suh) == .float16 and mlx.mlx_array_dtype(svh) == .float16;
}

/// `l`'s trellis, suh and svh where turboexl3_hy4f loaded it as an EXL3 linear without a bias; null for any other
/// projection.
pub fn trellisOf(l: *const Linear) ?t3.Proj {
    const e = l.ext orelse return null;
    if (l.bias.ctx != null or !std.mem.eql(u8, e.t.name.slice(), claimant)) return null;
    const w: mlx.mlx_array = .{ .ctx = e.w.w.ctx };
    const suh: mlx.mlx_array = .{ .ctx = e.w.scales.ctx };
    const svh: mlx.mlx_array = .{ .ctx = e.w.biases.ctx };
    if (!isTrellis(w, suh, svh)) return null;
    return .{ .trellis = w, .suh = suh, .svh = svh };
}

/// `trellisOf(l)` with the pack's codebook (`dec`), what every fused finish's turboexl3 call takes; null for any other
/// projection, or before the load set the codebook.
pub fn projOf(l: *const Linear) ?Exl3 {
    const d = dec orelse return null;
    return .{ .p = trellisOf(l) orelse return null, .dec = d };
}

/// o_proj's input `act`(o * sigmoid(gate(x))) `[1, S, H v]`, owned by `g`, for x `[1, S, hidden]` (in `act`) and o f32
/// `[1, H, S, v]`, read from `o_rows` `[1, S, H, v]` where given (o's rows as kv_b's kernel wrote them; o their
/// transposed view); null where the chain runs (nothing launched).
pub fn run(g: *Graph, gate: *const Linear, x: Array, o: Array, o_rows: ?Array, act: ops.Dtype) !?Array {
    const e3 = projOf(gate) orelse return null;
    const src = o_rows orelse o;
    if (ops.dtype(src) != .float32) return null;
    const layout: t3.GateOLayout = if (o_rows != null) .flat else .heads;
    const y = t3.linearGateMulAt(g.s, x, e3.p, src, layout, e3.dec, act) catch |e| {
        if (e == error.Exl3EngineNotImplemented) {
            declined += 1;
            return null;
        }
        return e;
    };
    const out = try g.adopt(y);
    calls += 1;
    if (o_rows == null) heads_calls += 1;
    if (!said) {
        said = true;
        log.info("[hy4f] gate_fused engaged: the gate's finish at {d} rows, {d} wide\n", .{ ops.shape(x)[1], ops.shape(out)[2] });
    }
    return out;
}

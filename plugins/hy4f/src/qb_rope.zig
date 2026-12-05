//! The fused q_b rope (`Config.qb_rope_fused`; exact): an attention layer's q_b with its prompt rope in one finish, on
//! this plugin's own turboexl3 (`t3.linearQRope`, models/hy4f/qrope.zig). The chain it replaces at a
//! prompt's rows (model.zig `attention`): q_b's linear in `act`, its f32 copy, the transpose to [1, H, S, qk] and
//! MLX's `fast::rope` (traditional pairs, the layer's theta, scale 1, offset `pos`) of each head's last `qk_rope` dims,
//! a copy. The fused call runs q_b's inner product by turboexl3 `linear`'s own launches at these rows (the quant plugin's
//! `matmul` is `t3.linear` at the pack's codebook), then a finish that writes q in f32 [1, S, H qk] with each head's rope dims roped:
//! q_nope is the chain's view of it and q_pe a view of the words the rope writes, every word the chain's, at either
//! `act`. Decode rows (<= 16), a q_b that is not a turboexl3_hy4f EXL3 linear and a call turboexl3 declines run the
//! chain.
//! The weights stay the quant plugin's, read where they lie (gate_fused.zig's `projOf`).

const kit = @import("mlx_serve");
const ops = kit.mlx_ops;
const log = kit.log;
const t3 = @import("turboexl3");
const gate_fused = @import("gate_fused.zig");

const Array = ops.Array;
const Graph = ops.Graph;
const Linear = gate_fused.Linear;

/// Fused calls since load, and calls that ran the chain because turboexl3 declined (decode rows).
pub var calls: u64 = 0;
pub var declined: u64 = 0;
var said = false;

/// q f32 `[1, S, H qk]` with each head's last `rope` dims roped at the rows' positions from `pos`, owned by `g`, for
/// x `[1, S, q_lora]` (q_b's input, in `act`) and the layer's `theta`; null where the chain runs (nothing launched).
pub fn run(g: *Graph, q_b: *const Linear, x: Array, theta: f32, pos: u32, head_dim: u32, rope: u32) !?Array {
    const pb = gate_fused.projOf(q_b) orelse return null;
    return taken(g, t3.linearQRope(g.s, x, pb.p, theta, @intCast(pos), head_dim, rope, pb.dec), ops.shape(x)[1]);
}

/// `run` from q_b's prepared rows xp f16 [S, q_lora] at `act` (the fused q norm's, norm_fused.zig `qnorm`): q f32
/// [S, H qk], the same words; null where the chain runs (nothing launched).
pub fn runPrepared(g: *Graph, q_b: *const Linear, xp: Array, act: ops.Dtype, theta: f32, pos: u32, head_dim: u32, rope: u32) !?Array {
    const pb = gate_fused.projOf(q_b) orelse return null;
    return taken(g, t3.linearQRopePrepared(g.s, xp, act, pb.p, theta, @intCast(pos), head_dim, rope, pb.dec), ops.shape(xp)[0]);
}

/// A call's q owned by `g` and counted, its first logged; null (declined) where turboexl3 refused its rows
fn taken(g: *Graph, r: anyerror!Array, rows: c_int) !?Array {
    const y = r catch |e| {
        if (e == error.Exl3EngineNotImplemented) {
            declined += 1;
            return null;
        }
        return e;
    };
    const out = try g.adopt(y);
    calls += 1;
    if (!said) {
        said = true;
        const sh = ops.shape(out);
        log.info("[hy4f] qb_rope_fused engaged: q_b's finish at {d} rows, {d} wide\n", .{ rows, sh[sh.len - 1] });
    }
    return out;
}

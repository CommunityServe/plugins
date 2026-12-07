//! The fused SwiGLU (`Config.swiglu_fused`; exact): the shared expert's and the dense MLP's SwiGLU at a prompt's rows in
//! the up linear's finish, on this plugin's own turboexl3 (`t3.linearSwigluMul`, models/hy4f/swiglu.zig).
//! The chain it replaces (model.zig `mlp`, `swigluOut` at limit 0): the gate's and up's linears in `act`, their f32
//! copies, MLX's sigmoid, the two f32 multiplies and the cast to `act` before the down linear. The gate's linear runs as
//! in the chain (its y in `act`); the fused call runs up's inner product by turboexl3 `linear`'s own launches at these
//! rows (the quant plugin's `matmul` is `t3.linear` at the pack's codebook), then a finish that writes `act`((g * sigmoid(g)) * u) from
//! the gate's y and up's value, which the down linear reads as it is: every word the chain's, at either `act`. Decode
//! rows (<= 16), a gate or up that is not a turboexl3_hy4f EXL3 linear without a bias and a call turboexl3 declines run
//! the chain, on the same gate y.
//! The routed experts' clamped SwiGLU is not this: it runs inside the quant plugin's routed call.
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

/// The down linear's input `act`((g * sigmoid(g)) * up(x)), owned by `g`, for x `[1, S, hidden]` (in `act`) and the
/// gate's y `gate_y` (its `forward` of x, in `act`); null where the chain runs (nothing launched).
pub fn run(g: *Graph, gate: *const Linear, up: *const Linear, x: Array, gate_y: Array, act: ops.Dtype) !?Array {
    if (gate_fused.projOf(gate) == null) return null;
    const pu = gate_fused.projOf(up) orelse return null;
    const h = t3.linearSwigluMul(g.s, x, pu.p, gate_y, pu.dec, act) catch |e| {
        if (e == error.Exl3EngineNotImplemented) {
            declined += 1;
            return null;
        }
        return e;
    };
    const out = try g.adopt(h);
    calls += 1;
    if (!said) {
        said = true;
        log.info("[hy4f] swiglu_fused engaged: up's finish at {d} rows, {d} wide\n", .{ ops.shape(x)[1], ops.shape(out)[2] });
    }
    return out;
}

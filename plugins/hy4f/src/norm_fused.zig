//! The fused norm finishes (each option default off, exact): a linear's prompt finish with the RMSNorm after it, or with
//! the next linear's prepare, on this plugin's own turboexl3 (models/hy4f/rms.zig). The chains they replace (model.zig)
//! and the calls:
//!   `addnorm_fused`    the shared expert's down, the f32 copies, the add of the routed experts' up and the MLP
//!                      post-norm: `rms` with the add
//!   `qnorm_fused`      q_a, its f32 copy, the q norm, the cast and q_b's prepare: `qnorm` (`t3.linearRmsPrep`), q_b
//!                      then from the prepared rows (`prepared`, or qb_rope.zig's `runPrepared`); q_resid in f32 on the
//!                      indexed layers alone
//!   `kvnorm_fused`     kv_a, its f32 copy, the latent's slice and the kv norm, the rope part's slice and its rope:
//!                      `kvnorm` (`t3.linearKv`)
//!   `down_prep_fused`  (with `swiglu_fused`) the SwiGLU finish's h and the down linear's prepare: `downPrep`
//!                      (`t3.linearSwigluPrep`), the down then from the prepared rows (`prepared`, or `rms` from them)
//!                      at the shared expert alone (model.zig `downPrepAt`: pg2's launch serves layer 0's dense MLP)
//!   `gate_prep_fused`  (with `gate_fused`) the gate finish's product and o_proj's prepare: `gatePrep`
//!                      (`t3.linearGateMulPrep`), o_proj then from the prepared rows (`prepared`: pg2 and split K at
//!                      o_proj's shapes)
//! With pg2 on this plugin's turboexl3 (`Config.pg2_arms`) the q norm runs only where q_b keeps pg2's launch from its
//! prepared rows (`t3.hy4f_qrope.preparedPg2`; elsewhere q_b's rope finish on pg2 serves and the q norm runs the
//! chain), and the prepared rows continue by `linear`'s own prefill tail with pg2 (`t3.linearOnPrepared`).
//! Each runs the linear's inner product by turboexl3 `linear`'s own launches at these rows (the quant plugin's `matmul` is
//! `t3.linear` at the pack's codebook, `gate_fused.dec`) and one finish launch; every word the chain's, at either `act`. Decode rows (<= 16), a linear that
//! is not a turboexl3_hy4f EXL3 linear without a bias and a call turboexl3 declines run the chain.
//! The weights stay the quant plugin's, read where they lie (gate_fused.zig's `projOf`).

const std = @import("std");
const kit = @import("mlx_serve");
const ops = kit.mlx_ops;
const log = kit.log;
const t3 = @import("turboexl3");
const gate_fused = @import("gate_fused.zig");

const Array = ops.Array;
const Graph = ops.Graph;
const Linear = gate_fused.Linear;

/// What a down or o_proj finish reads its inner product from: x in `act`, or rows prepared for it (`t3.RmsSrc`)
pub const Src = t3.RmsSrc;

/// One option's fused calls since load, and the calls that ran the chain because turboexl3 declined (decode rows)
pub const Count = struct { name: []const u8, calls: u64 = 0, declined: u64 = 0, said: bool = false };

pub var addnorm: Count = .{ .name = "addnorm_fused" };
pub var qnorm_count: Count = .{ .name = "qnorm_fused" };
pub var kvnorm_count: Count = .{ .name = "kvnorm_fused" };
pub var down_prep: Count = .{ .name = "down_prep_fused" };
/// The fused down prepare's calls at layer 0's dense MLP that `downPrepAt` turned away (model.zig: the shared expert
/// alone)
pub var down_prep_dense_skipped: u64 = 0;
pub var gate_prep: Count = .{ .name = "gate_prep_fused" };

/// turboexl3's refusal of a call: Exl3EngineNotImplemented counted and null (the caller runs the chain), any other error
/// returned
fn decline(comptime T: type, c: *Count, e: anyerror) anyerror!?T {
    if (e != error.Exl3EngineNotImplemented) return e;
    c.declined += 1;
    return null;
}

/// A fused call counted, and its switch's first one logged
fn engaged(c: *Count, rows: usize, width: c_int) void {
    c.calls += 1;
    if (c.said) return;
    c.said = true;
    log.info("[hy4f] {s} engaged at {d} rows, {d} wide\n", .{ c.name, rows, width });
}

/// The rows of x [..., in] (`ops.shape`'s leading dims)
fn rowsOf(x: Array) usize {
    const sh = ops.shape(x);
    var n: usize = 1;
    for (sh[0 .. sh.len - 1]) |d| n *= @intCast(d);
    return n;
}

/// f32 [1, S, out] = rms_norm(f32(add) + f32(`lin`(src)), w, eps), owned by `g`, with `add` [1, S, out] the other
/// branch's y as its linear gives it: src x [1, S, in] in `act`, or rows prepared for `lin` at `act`. Counted on `c`;
/// null where the chain runs (nothing launched).
pub fn rms(g: *Graph, c: *Count, lin: *const Linear, src: Src, act: ops.Dtype, add: Array, w: Array, eps: f32) !?Array {
    const pl = gate_fused.projOf(lin) orelse return null;
    const a = switch (src) {
        .x, .xp => |v| v,
    };
    const y = t3.linearRms(g.s, src, act, pl.p, add, w, eps, pl.dec) catch |e| return decline(Array, c, e);
    const out = try g.adopt(y);
    const sh = ops.shape(out);
    engaged(c, rowsOf(a), sh[sh.len - 1]);
    return try g.reshape(out, &.{ 1, -1, sh[sh.len - 1] });
}

/// `qnorm`'s output, owned by `g`: q_b's prepared rows xp f16 [S, q_lora] and, where asked, q_resid f32 [1, S, q_lora]
pub const Q = struct { xp: Array, q: ?Array };

/// The fused q norm: q_b's prepared rows of astype(rms_norm(f32(q_a(x)), w, eps), act) and q_resid itself where
/// `want_q`, for x [1, S, hidden] in `act`; null where the chain runs (nothing launched; q_b must be an EXL3 linear too).
pub fn qnorm(g: *Graph, q_a: *const Linear, x: Array, w: Array, eps: f32, q_b: *const Linear, act: ops.Dtype, want_q: bool) !?Q {
    const pa = gate_fused.projOf(q_a) orelse return null;
    const pb = gate_fused.projOf(q_b) orelse return null;
    // only where q_b keeps pg2's launch from the prepared rows (else the chain, and q_b's rope finish on pg2)
    if (!(try t3.hy4f_qrope.preparedPg2(pb.p, rowsOf(x), act, pb.dec))) return decline(Q, &qnorm_count, error.Exl3EngineNotImplemented);
    const r = t3.linearRmsPrep(g.s, .{ .x = x }, act, pa.p, w, eps, pb.p, act, want_q, pa.dec) catch |e| return decline(Q, &qnorm_count, e);
    const xp = try g.adopt(r.xp);
    const q = if (r.q) |v| try g.adopt(v) else null;
    engaged(&qnorm_count, rowsOf(x), ops.shape(xp)[1]);
    return .{ .xp = xp, .q = q };
}

/// `lin`'s f32 output [1, S, out], owned by `g`, from rows prepared for it (a prepared finish's: xp f16 [S, in] at `act`):
/// turboexl3 `linear`'s own prefill tail from there (`t3.linearOnPrepared`: pg2's launch and split K where this plugin's
/// pg2 tables the shape), `linear`'s words. The producer checked that `lin` reads them, so a refusal here is an error.
pub fn prepared(g: *Graph, lin: *const Linear, xp: Array, act: ops.Dtype) !Array {
    const pl = gate_fused.projOf(lin) orelse return error.PreparedNotExl3;
    const y = try g.adopt(try t3.linearOnPrepared(g.s, xp, pl.p, pl.dec, act));
    const sh = ops.shape(y);
    const yf = if (ops.dtype(y) == .float32) y else try g.astype(y, .float32);
    return g.reshape(yf, &.{ 1, -1, sh[sh.len - 1] });
}

/// `kvnorm`'s output, owned by `g`: c_kv f32 [1, S, lat] and k_pe f32 [1, S, rope]
pub const Kv = struct { c_kv: Array, k_pe: Array };

/// The fused kv norm: c_kv = rms_norm(f32(kv_a(x))[..., :lat], w, eps) and k_pe = MLX's traditional rope of
/// f32(kv_a(x))[..., lat : lat + rope] at the rows' positions from `pos` (base `theta`, scale 1), for x [1, S, hidden] in
/// `act`; null where the chain runs (nothing launched).
pub fn kvnorm(g: *Graph, kv_a: *const Linear, x: Array, w: Array, eps: f32, lat: u32, rope: u32, theta: f32, pos: u32, act: ops.Dtype) !?Kv {
    const pk = gate_fused.projOf(kv_a) orelse return null;
    const r = t3.linearKv(g.s, .{ .x = x }, act, pk.p, w, eps, lat, rope, theta, @intCast(pos), pk.dec) catch |e| return decline(Kv, &kvnorm_count, e);
    const c_kv = try g.adopt(r.c_kv);
    const k_pe = try g.adopt(r.k_pe);
    engaged(&kvnorm_count, rowsOf(x), @intCast(lat + rope));
    return .{ .c_kv = c_kv, .k_pe = k_pe };
}

/// The fused down prepare: the down linear's prepared rows xp f16 [S, I] of the SwiGLU finish's h (swiglu_fused.zig's:
/// `act`((g * sigmoid(g)) * up(x)), g the gate's y `gate_y`), owned by `g`, for x [1, S, hidden] in `act`; null where the
/// chain runs (nothing launched; the gate, up and down EXL3 linears).
pub fn downPrep(g: *Graph, gate: *const Linear, up: *const Linear, down: *const Linear, x: Array, gate_y: Array, act: ops.Dtype) !?Array {
    if (gate_fused.projOf(gate) == null) return null;
    const pu = gate_fused.projOf(up) orelse return null;
    const pd = gate_fused.projOf(down) orelse return null;
    const xp = t3.linearSwigluPrep(g.s, x, pu.p, gate_y, pd.p, pu.dec, act) catch |e| return decline(Array, &down_prep, e);
    const out = try g.adopt(xp);
    engaged(&down_prep, rowsOf(x), ops.shape(out)[1]);
    return out;
}

/// The fused o_proj prepare: o_proj's prepared rows xp f16 [S, H v] of the gate finish's product (gate_fused.zig's
/// `run`: `act`(o * sigmoid(gate(x)))), owned by `g`, for x [1, S, hidden] (in `act`) and o as `run` takes it; o_proj
/// continues from them (`prepared`). Null where the chain runs (nothing launched; the gate and o_proj EXL3 linears).
pub fn gatePrep(g: *Graph, gate: *const Linear, x: Array, o: Array, o_rows: ?Array, o_lin: *const Linear, act: ops.Dtype) !?Array {
    const pg = gate_fused.projOf(gate) orelse return null;
    const po = gate_fused.projOf(o_lin) orelse return null;
    const src = o_rows orelse o;
    if (ops.dtype(src) != .float32) return null;
    const layout: t3.GateOLayout = if (o_rows != null) .flat else .heads;
    const xp = t3.linearGateMulPrep(g.s, x, pg.p, src, layout, po.p, pg.dec, act) catch |e| return decline(Array, &gate_prep, e);
    const out = try g.adopt(xp);
    engaged(&gate_prep, rowsOf(x), ops.shape(out)[1]);
    return out;
}

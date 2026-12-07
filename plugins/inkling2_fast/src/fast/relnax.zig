//! The `attn_read` site: a prompt's relative attention read on the tensor units (`relative_attention_nax.metal`,
//! Stéphane Busso's, in TurboNAX), its bias made in f32 inside the read. Order class against mlx-serve's exact read
//! (`relattn_nax.metal`): the same math in another order. Ported from mlx-serve's inkling2 `relativeNaxStates`
//! (kernels.zig at d163e053f).

const std = @import("std");
const kit = @import("mlx_serve");
const nax = @import("turbonax").inkling2;
const launch = @import("launch.zig");

const ops = kit.mlx_ops;
const abi = @import("../vendor/accel_abi.zig");
const Graph = ops.Graph;
const Array = ops.Array;

const ins = &[_][*:0]const u8{ "q", "k", "v", "rel", "sinks", "key_start", "sizes", "scale", "relp" };
pub var kernel: launch.Kernel = .{ .name = "msv_inkling2_relnax", .ins = ins, .outs = &.{"out"}, .source = nax.relnax, .header = nax.relnax_header, .contiguous = false };

/// Whether the read takes `a`: bf16 q, k, v, states and projection, head dim 128, 16 relative dims, at least 2 rows,
/// the projection padded as the kernel reads it.
pub fn takes(a: *const abi.AttnRead) bool {
    const q: Array = .{ .ctx = a.q.ctx };
    const k: Array = .{ .ctx = a.k.ctx };
    const v: Array = .{ .ctx = a.v.ctx };
    const st: Array = .{ .ctx = a.states.ctx };
    const relp: Array = .{ .ctx = a.relp.ctx };
    if (q.ctx == null or k.ctx == null or v.ctx == null or st.ctx == null or relp.ctx == null or a.sinks.ctx == null) return false;
    for ([_]Array{ q, k, v, st, relp }) |x| if (ops.dtype(x) != .bfloat16) return false;
    const qs = ops.shape(q);
    const ss = ops.shape(st);
    if (qs.len != 4 or ss.len != 4) return false;
    return qs[3] == 128 and ss[3] == 16 and a.rows >= 2 and a.pad_before == nax.relp_before;
}

/// `a`'s read, `[1, S, H, 128]` bf16, owned by `g`.
pub fn read(g: *Graph, a: *const abi.AttnRead) !Array {
    const relp = launch.arr(a.relp);
    const s = a.rows;
    const keys = a.keys;
    const o = try launch.launchGrid(g, &kernel, &.{
        launch.arr(a.q),
        launch.arr(a.k),
        launch.arr(a.v),
        try g.contiguous(launch.arr(a.states)),
        try g.contiguous(launch.arr(a.sinks)),
        try g.zeros(&.{1}, .int32),
        try g.fromSlice(i32, &.{ s, keys }, &.{2}),
        try g.scalar(a.scale, .float32),
        relp,
    }, 1, .{.{ .shape = &.{ 1, s, a.heads, 128 }, .dtype = .bfloat16 }}, .{ @divTrunc(s + 63, 64) * 128, a.heads, 1 }, .{ 128, 1, 1 }, &.{
        .{ "T", .{ .dtype = .bfloat16 } },             .{ "D", .{ .int = 128 } },
        .{ "HQ", .{ .int = a.heads } },                .{ "HKV", .{ .int = a.kv_heads } },
        .{ "R", .{ .int = a.r } },                     .{ "WINDOW", .{ .int = a.window } },
        .{ "ALIGN_Q", .{ .flag = @rem(s, 64) == 0 } }, .{ "ALIGN_K", .{ .flag = @rem(keys, 32) == 0 } },
        .{ "RP", .{ .int = ops.shape(relp)[1] } },     .{ "PADL", .{ .int = a.pad_before } },
    });
    return o[0];
}

//! PF_INT8's routed experts (level 2, lossy): each layer's gate_up and down banks as int8 in groups along K (gate_up
//! 128, down 64), built at attach from the banks inkling2 lends, and the `experts` site: the MLP input rows quantized
//! in 128-groups (`i8_rows_entry.metal` + `i8_rows.metal`: the codes the old mid and norm twins wrote from the same
//! rows), the gate_up on the cooperative grouped int8 GEMM with the soft-capped SwiGLU and its 64-group quantize in
//! the epilogue, then the down. Ported from mlx-serve's `experts_i8.zig` (`run`, `runOn`, `loadCopies`),
//! `sdk/blocks/dit/w8a8_grouped.zig` (`convert`, `refusal`) and inkling2's `kernels.tileScan` (d163e053f); the kernels
//! are TurboNAX's (`turbonax.inkling2`).

const std = @import("std");
const kit = @import("mlx_serve");
const nax = @import("turbonax").inkling2;
const config = @import("options.zig");
const launch = @import("launch.zig");

const mlx = kit.mlx;
const ops = kit.mlx_ops;
const abi = @import("../vendor/accel_abi.zig");
const Graph = ops.Graph;
const Array = ops.Array;
const Dtype = ops.Dtype;
const Kernel = launch.Kernel;
const gpa = std.heap.c_allocator;

const gu_group: c_int = nax.gu_group;
const dn_group: c_int = nax.dn_group;
const ins = &nax.gqmm_inputs;

pub var gate_up_kernel: Kernel = .{ .name = "msv_inkling2_i8_gate_up", .ins = ins, .outs = &.{ "YQ", "YS" }, .source = nax.gqmm ++ nax.act, .header = nax.mpp_header };
pub var down_kernel: Kernel = .{ .name = "msv_inkling2_i8_down", .ins = ins, .outs = &.{"Y"}, .source = nax.gqmm ++ nax.gqmm_store, .header = nax.mpp_header };
pub var gate_up_coop_kernel: Kernel = .{ .name = "msv_inkling2_i8_gate_up_coop", .ins = ins, .outs = &.{ "YQ", "YS" }, .source = nax.gqmm_coop ++ nax.act_coop, .header = nax.mpp_header };
pub var down_coop_kernel: Kernel = .{ .name = "msv_inkling2_i8_down_coop", .ins = ins, .outs = &.{"Y"}, .source = nax.gqmm_coop ++ nax.gqmm_coop_store, .header = nax.mpp_header };
pub var rows_kernel: Kernel = .{ .name = "msv_inkling2_i8_rows", .ins = &.{"X"}, .outs = &.{ "XQ", "XS" }, .source = nax.rows_entry ++ nax.rows_rule };
pub var tile_scan_kernel: Kernel = .{ .name = "msv_inkling2_tile_scan", .ins = &.{ "idx", "params" }, .outs = &.{ "tiles", "tile_count" }, .source = nax.tile_scan };

/// An expert bank as int8: `q` `[E, N, K]` and `s` `[E, N, K / group]` f32, a group's amax over 127.
pub const Bank = struct { q: Array = .{ .ctx = null }, s: Array = .{ .ctx = null } };
pub const Pair = struct { gate_up: Bank, down: Bank };

/// Every layer's banks (null: the layer keeps the packed path).
pub const Copies = struct {
    layers: []?Pair = &.{},
    bytes: u64 = 0,

    pub fn get(c: *const Copies, layer: u32) ?*const Pair {
        if (layer >= c.layers.len) return null;
        if (c.layers[layer]) |*p| return p;
        return null;
    }

    pub fn deinit(c: *Copies) void {
        for (c.layers) |p| if (p) |x| for ([_]Array{ x.gate_up.q, x.gate_up.s, x.down.q, x.down.s }) |a| {
            _ = mlx.mlx_array_free(a);
        };
        if (c.layers.len > 0) gpa.free(c.layers);
        c.* = .{};
    }
};

/// Experts a load converts at a time: the transient is their f32 values.
const slice_experts: c_int = 16;

fn modeName(m: abi.Mode) ?[*:0]const u8 {
    return switch (m) {
        .affine => "affine",
        .mxfp4 => "mxfp4",
        .nvfp4 => "nvfp4",
        .mxfp8 => "mxfp8",
        else => null,
    };
}

/// Why `bank` gets no int8 copy, or null: MLX's dequantize reads a quantized bank in u32 words, a dense float bank
/// converts as it is.
pub fn refusal(bank: abi.Weight) ?[]const u8 {
    const w = launch.arr(bank.w);
    if (w.ctx == null) return "no bank";
    const dt = ops.dtype(w);
    if (bank.scales.ctx == null) return if (dt == .bfloat16 or dt == .float16 or dt == .float32) null else "a dense bank of a non-float dtype";
    if (modeName(bank.mode) == null) return "a bank of a layout MLX does not dequantize";
    return if (dt == .uint32) null else "a quantized bank not in u32 words";
}

/// `bank` (`[E, N, .]` over `k` inputs) as int8 in groups of `group` along K: q = round(w * 127 / amax) and s = amax /
/// 127 (0 for a zero group), w the dequantized value in f32, without a per-expert global scale (the epilogue applies
/// it). Built `slice_experts` at a time, each evaluated. The caller owns both arrays.
pub fn convert(st: mlx.mlx_stream, bank: abi.Weight, k: c_int, group: c_int) !Bank {
    const w = launch.arr(bank.w);
    const e = ops.shape(w)[0];
    const n = ops.shape(w)[1];
    const kg = @divExact(k, group);
    var g = Graph.init(gpa, st);
    defer g.deinit();
    var qs: [64]Array = undefined;
    var ss: [64]Array = undefined;
    var parts: usize = 0;
    var e0: c_int = 0;
    while (e0 < e) : (e0 += slice_experts) {
        if (parts == qs.len) return error.Inkling2Int8TooManyExperts;
        const e1 = @min(e, e0 + slice_experts);
        var sg = Graph.init(gpa, st);
        defer sg.deinit();
        const ws = try sg.sliceAxis(w, 0, e0, e1);
        const v = if (bank.scales.ctx == null) try sg.astype(ws, .float32) else try sg.call(mlx.mlx_dequantize, .{
            ws,
            try sg.sliceAxis(launch.arr(bank.scales), 0, e0, e1),
            if (bank.biases.ctx != null) try sg.sliceAxis(launch.arr(bank.biases), 0, e0, e1) else Array{ .ctx = null },
            mlx.mlx_optional_int.some(@intCast(bank.group_size)),
            mlx.mlx_optional_int.some(@intCast(bank.bits)),
            modeName(bank.mode).?,
            Array{ .ctx = null },
            mlx.mlx_optional_dtype{ .value = .float32, .has_value = true },
        });
        const r = try sg.reshape(v, &.{ e1 - e0, n, kg, group });
        const amax = try sg.max(try sg.abs(r), 3, true);
        const zero = try sg.scalar(0, .float32);
        const inv = try sg.where(try sg.greater(amax, zero), try sg.div(try sg.scalar(127, .float32), amax), zero);
        const rounded = try sg.call(mlx.mlx_round, .{ try sg.mul(r, inv), 0 });
        const q = try sg.astype(try sg.call(mlx.mlx_clip, .{ rounded, try sg.scalar(-127, .float32), try sg.scalar(127, .float32) }), .int8);
        const qk = try sg.reshape(q, &.{ e1 - e0, n, k });
        const sk = try sg.reshape(try sg.div(amax, try sg.scalar(127, .float32)), &.{ e1 - e0, n, kg });
        try ops.evalMany(&.{ qk, sk });
        qs[parts] = try g.keep(qk);
        ss[parts] = try g.keep(sk);
        parts += 1;
    }
    const q_all = if (parts == 1) qs[0] else try g.concat(qs[0..parts], 0);
    const s_all = if (parts == 1) ss[0] else try g.concat(ss[0..parts], 0);
    try ops.evalMany(&.{ q_all, s_all });
    return .{ .q = g.escape(q_all), .s = g.escape(s_all) };
}

/// At attach: every layer's two banks of `shapes` that `lend` gives and the tiles take, into `c`. A layer whose banks
/// are refused keeps the packed path. Fails where it built more than the bill holds.
pub fn build(c: *Copies, st: mlx.mlx_stream, shapes: []const abi.Shape, ctx: *abi.LoadCtx) !u32 {
    const lend = ctx.lend orelse return error.Inkling2Int8NoLender;
    var top: u32 = 0;
    for (shapes) |s| top = @max(top, s.layer + 1);
    c.layers = try gpa.alloc(?Pair, top);
    @memset(c.layers, null);
    var billed: u64 = 0;
    var done: u32 = 0;
    for (shapes) |s| {
        if (s.slot != @intFromEnum(config.Slot.gate_up) or s.experts == 0) continue;
        const dn = for (shapes) |d| {
            if (d.layer == s.layer and d.slot == @intFromEnum(config.Slot.down) and d.experts == s.experts) break d;
        } else continue;
        // gate_up [E, 2I, H] over H; down [E, H, I] over I.
        if (!nax.takes(s.k, s.n, @intCast(gu_group)) or !nax.takes(dn.k, dn.n, @intCast(dn_group))) continue;
        billed += config.bankBytes(s.experts, s.n, s.k, @intCast(gu_group)) + config.bankBytes(dn.experts, dn.n, dn.k, @intCast(dn_group));
        var gu: abi.Weight = .{};
        var dw: abi.Weight = .{};
        if (!lend(ctx.lend_ctx, s.layer, s.slot, &gu).isOk() or !lend(ctx.lend_ctx, dn.layer, dn.slot, &dw).isOk()) continue;
        if (refusal(gu) orelse refusal(dw)) |_| continue;
        const a = try convert(st, gu, @intCast(s.k), gu_group);
        const b = convert(st, dw, @intCast(dn.k), dn_group) catch |e| {
            _ = mlx.mlx_array_free(a.q);
            _ = mlx.mlx_array_free(a.s);
            return e;
        };
        c.layers[s.layer] = .{ .gate_up = a, .down = b };
        for ([_]Array{ a.q, b.q }) |x| c.bytes += mlx.mlx_array_size(x);
        for ([_]Array{ a.s, b.s }) |x| c.bytes += 4 * mlx.mlx_array_size(x);
        done += 1;
    }
    if (c.bytes > billed) return error.Inkling2Int8OverBill;
    return done;
}

/// Sorted expert tile descriptors (`tile_scan.metal`), shared across a layer's gate_up and down.
pub const Tiles = struct { tiles: Array, count: Array, max_tiles: c_int };

/// Cuts sorted expert indices `sel` `[M]` u32 into `(row_start, expert, rows, 0)` tiles of at most `bm` rows.
pub fn tileScan(g: *Graph, sel: Array, num_experts: c_int, bm: c_int) !Tiles {
    const m = ops.shape(sel)[0];
    const max_tiles = @divTrunc(m + bm - 1, bm) + @min(num_experts, m);
    const params = try g.fromSlice(i32, &.{ m, num_experts, max_tiles }, &.{3});
    const o = try launch.launch(g, &tile_scan_kernel, &.{ sel, params }, 2, .{
        .{ .shape = &.{max_tiles * 4}, .dtype = .uint32 },
        .{ .shape = &.{1}, .dtype = .uint32 },
    }, 256, 256, &.{ .{ "BM", .{ .int = bm } }, .{ "MAXE", .{ .int = 2048 } } });
    return .{ .tiles = o[0], .count = o[1], .max_tiles = max_tiles };
}

/// The rows `x` (`[..., D]`, as stored) as int8 in groups of 128: { XQ `[S, D]` int8, XS `[S, D / 128]` f32 }.
pub fn quantRows(g: *Graph, x: Array) ![2]Array {
    const sh = ops.shape(x);
    const d = sh[sh.len - 1];
    const s: c_int = @intCast(mlx.mlx_array_size(x) / @as(usize, @intCast(d)));
    const tg: c_int = if (@rem(d, 256) == 0) 256 else 128;
    return launch.launchGrid(g, &rows_kernel, &.{x}, 2, .{
        .{ .shape = &.{ s, d }, .dtype = .int8 },
        .{ .shape = &.{ s, @divExact(d, gu_group) }, .dtype = .float32 },
    }, .{ tg, s, 1 }, .{ tg, 1, 1 }, &.{ .{ "T", .{ .dtype = ops.dtype(x) } }, .{ "D", .{ .int = d } }, .{ "TG", .{ .int = tg } } });
}

/// The GEMMs a call runs: the cooperative pair (served) or the grouped pair (the same bits; the tests' reference).
pub const Form = enum { coop, grouped };

/// A prompt chunk's experts on int8 from the quantized rows `xq`, `xs` read through `token` (each sorted pair's
/// row), the gate_up's soft-capped SwiGLU under `caps` in its epilogue, then the down: { the gate_up's int8 act, its
/// scales, the down's rows `[N, 1, hidden]` in `dt` in the order of `sel` }.
pub fn runOn(g: *Graph, p: *const Pair, xq: Array, xs: Array, token: Array, sel: Array, caps: Array, scale: Array, dt: Dtype, form: Form) ![3]Array {
    const gsh = ops.shape(p.gate_up.q);
    const banks = gsh[0];
    const hidden = gsh[2];
    const inter = @divExact(gsh[1], 2);
    const n = ops.shape(sel)[0];
    const ks: [2]*Kernel = switch (form) {
        .coop => .{ &gate_up_coop_kernel, &down_coop_kernel },
        .grouped => .{ &gate_up_kernel, &down_kernel },
    };
    const tiles = try tileScan(g, sel, banks, nax.tile_m);
    const map = try g.contiguous(try g.astype(token, .uint32));
    const per = if (scale.ctx != null) try g.reshape(try g.astype(scale, .float32), &.{banks}) else try g.ones(&.{banks}, .float32);
    const aux = try g.contiguous(try g.concat(&.{ try g.astype(caps, .float32), per }, 0));
    const act = try launch.launchGrid(g, ks[0], &.{ xq, xs, p.gate_up.q, p.gate_up.s, tiles.tiles, tiles.count, map, aux }, 2, .{
        .{ .shape = &.{ n, inter }, .dtype = .int8 },
        .{ .shape = &.{ n, @divExact(inter, dn_group) }, .dtype = .float32 },
    }, .{ 32 * @divExact(2 * inter, nax.tile_n), 8 * tiles.max_tiles, 1 }, .{ 32, 8, 1 }, &.{
        .{ "K", .{ .int = hidden } }, .{ "N", .{ .int = 2 * inter } }, .{ "FG", .{ .int = gu_group } }, .{ "MAP", .{ .int = 1 } },
    });
    // The down reads its rows in place: RMAP and AUX are unread, any small array binds them.
    const dn = try launch.launchGrid(g, ks[1], &.{ act[0], act[1], p.down.q, p.down.s, tiles.tiles, tiles.count, tiles.count, caps }, 1, .{
        .{ .shape = &.{ n, 1, hidden }, .dtype = dt },
    }, .{ 32 * @divExact(hidden, nax.tile_n), 8 * tiles.max_tiles, 1 }, .{ 32, 8, 1 }, &.{
        .{ "T", .{ .dtype = dt } }, .{ "K", .{ .int = inter } }, .{ "N", .{ .int = hidden } }, .{ "FG", .{ .int = dn_group } }, .{ "MAP", .{ .int = 0 } },
    });
    return .{ act[0], act[1], dn[0] };
}

/// The site: `a`'s down rows, or null (declined: no copies for the layer, another dtype, a step's rows).
pub fn run(g: *Graph, c: *const Copies, a: *const abi.Experts) !?Array {
    const p = c.get(a.layer) orelse return null;
    const x = launch.arr(a.x);
    if (x.ctx == null or a.token.ctx == null or a.sel.ctx == null or a.caps.ctx == null) return null;
    const dt = ops.dtype(x);
    const sh = ops.shape(x);
    if (dt != .bfloat16 and dt != .float16) return null;
    if (sh[sh.len - 1] != ops.shape(p.gate_up.q)[2]) return null;
    if (mlx.mlx_array_size(x) / @as(usize, @intCast(sh[sh.len - 1])) <= 64) return null;
    const q = try quantRows(g, x);
    return (try runOn(g, p, q[0], q[1], launch.arr(a.token), launch.arr(a.sel), launch.arr(a.caps), launch.arr(a.expert_scale), dt, .coop))[2];
}

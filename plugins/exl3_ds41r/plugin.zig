//! exl3_ds41r: DeepSeek-V4.1-Flash's exllamav3 (EXL3) packs, as a quant plugin. mlx-serve's own deepseek_v41
//! serves the pack; this plugin loads the trellis linears and the DSpark stages' expert banks the pack stores and runs
//! them on turboexl3's Metal kernels, and streams the routed experts from the pack's `experts.bin` (`open_bank`: the
//! expert streamer and its EXL3 lane in src/, module `mlx_stream`).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.quant;
const mlx = kit.mlx;
const t3 = @import("turboexl3");
const tkit = @import("turboexl3_kit");
const woaj = @import("src/woa_join.zig");
const shared_swiglu = @import("src/shared_swiglu.zig");
pub const config = @import("config.zig");

/// Shown at install and in Settings.
pub const version = "0.2.0";

pub const plugin = kit.sdk.Plugin{ .name = "exl3_ds41r", .kind = .quant };

pub const table = abi.QuantTable{
    .name = abi.Str.of(plugin.name),
    .claims = &config.claims,
    .validate = &config.validate,
    .bill = &config.bill,
    .open = &open,
    .close = &close,
    .load_tensor = &loadTensor,
    .load_bank = &loadBank,
    .release = &release,
    .matmul = &matmul,
    .moe = &moe,
    .swiglu = &swiglu,
    .bank_rows = &bankRows,
    .open_bank = &openBank,
};

const Verdict = abi.Verdict;
const A = mlx.mlx_array;
const gpa = std.heap.c_allocator;
/// The one codebook `validate` admits.
const dec: t3.format.Decode = .mul1;

/// Prefill-path experiments (env, read once at open): forced NAX tiles, grouped-segment chunk
/// size (0 = whole segment), and the dequantized-expert cache budget in MiB (0 = off).
var fused_on: bool = true;

const missing = Verdict.refuse(.failed, "MissingWeight");

fn open(ctx: *abi.LoadCtx) callconv(.c) Verdict {
    const h = kit.host.Host.of(ctx.host) catch |e| return Verdict.named(.unsupported, @errorName(e));
    _ = config.codebookOf(ctx.block_json.slice()) orelse return Verdict.refuse(.unsupported, "exl3_ds41r: not an exllamav3 mul1 block");
    // Kernels from the server's cache, launched through its launcher; MLX's matrix units only where its NAX gate holds.
    tkit.bind(h.t);
    const nax = tkit.nax.available();
    if (std.c.getenv("MLX_SERVE_EXL3_DS41_FUSED")) |v| fused_on = std.mem.span(v)[0] != '0';
    // A streaming pack (experts.bin) is refused here, before its trunk loads: this build is resident-only.
    if (ctx.dir) |d| if (d.fileBytes("experts.bin") > 0) return no_bank;
    // The banked decode: up to four row-slots of one expert a weight decode, the M = 3 member path, the t4 GEMVs.
    var cf = t3.config.get().*;
    cf.nax = nax;
    cf.banked_group = 4;
    cf.banked_m3 = true;
    cf.banked_variant_gu = t3.groupVariantOf("t4") orelse return Verdict.refuse(.failed, "exl3_ds41r: turboexl3 has no t4 GEMV variant");
    cf.banked_variant_dn = cf.banked_variant_gu;
    t3.configure(cf) catch |e| return Verdict.named(.failed, @errorName(e));
    woaj.build(gpa) catch |e| return Verdict.named(.failed, @errorName(e));
    // Prompt rows' matmul and finish as one launch at the tiles turboexl3 tables (pg2: the same words), compiled now.
    if (nax) {
        t3.pgemm.mode.get().* = .on;
        const s: mlx.mlx_stream = .{ .ctx = ctx.stream.ctx };
        t3.pgemm.warm(s, .bfloat16, null) catch |e| return Verdict.named(.failed, @errorName(e));
        t3.pgemm.warm(s, .float32, .{ 5120, 512 }) catch |e| return Verdict.named(.failed, @errorName(e));
    }
    return .ok;
}

fn close(_: *abi.LoadCtx) callconv(.c) void {}

/// `<base>.trellis` (I16 [in/16, out/16, n]) beside `<base>.suh` (f16 [in]) and `<base>.svh` (f16 [out]), as exllamav3
/// stores a linear; a grouped one (`wo_a`) as its slices `<base>.slice.<g>`, stacked (`grouped` set).
fn loadTensor(ctx: *const abi.LoadCtx, name: abi.Str, in_dim: u32, out: *abi.Weight) callconv(.c) Verdict {
    const p = (partsOf(ctx, name.slice()) catch return Verdict.refuse(.failed, "exl3_ds41r: a name too long")) orelse return loadGroups(ctx, name.slice(), in_dim, out);
    if (!shaped(p, in_dim)) return not_shaped;
    out.* = .{ .w = share(p[0]), .scales = share(p[1]), .biases = share(p[2]) };
    return .ok;
}

const not_shaped = Verdict.refuse(.unsupported, "exl3_ds41r: not an EXL3 linear of the expected input width (trellis [in/16, out/16, n], suh f16 [in], svh f16 [out])");

/// `p` (trellis, suh, svh) as exllamav3 stores a linear of `in_dim` inputs (0: any).
fn shaped(p: [3]A, in_dim: u32) bool {
    const t = mlx.getShape(p[0]);
    const u = mlx.getShape(p[1]);
    const v = mlx.getShape(p[2]);
    if (t.len != 3 or u.len != 1 or v.len != 1 or u[0] != t[0] * 16 or v[0] != t[1] * 16) return false;
    if (in_dim != 0 and u[0] != in_dim) return false;
    return mlx.mlx_array_dtype(p[1]) == .float16 and mlx.mlx_array_dtype(p[2]) == .float16;
}

/// `Weight.flags`: a grouped linear (its x is [rows, groups, in]).
const grouped: u32 = 1;

fn loadGroups(ctx: *const abi.LoadCtx, base: []const u8, in_dim: u32, out: *abi.Weight) Verdict {
    var buf: [192]u8 = undefined;
    const prefix = std.fmt.bufPrint(&buf, "{s}.slice", .{base}) catch return Verdict.refuse(.failed, "exl3_ds41r: a name too long");
    const v = stackParts(ctx, prefix, "", in_dim, false, out);
    if (!v.isOk()) return v;
    out.flags = grouped;
    // The joined run's kernels compiled at the first grouped linear's load, for the trunk's bf16 rows.
    if (!woa_warmed) woaj.warm(.{ .ctx = ctx.stream.ctx }, projOf(out), .bfloat16) catch |e| {
        release(out);
        return Verdict.named(.failed, @errorName(e));
    };
    woa_warmed = true;
    return .ok;
}

var woa_warmed = false;

/// The routed experts `<prefix>.<proj>` as one bank: the pack's per-expert linears `<prefix>.<e>.<proj>` stacked on a
/// new first axis, the trellis read as u16 (the same bits).
fn loadBank(ctx: *const abi.LoadCtx, name: abi.Str, in_dim: u32, out: *abi.Weight) callconv(.c) Verdict {
    const full = name.slice();
    const dot = std.mem.lastIndexOfScalar(u8, full, '.') orelse return missing;
    const v = stackParts(ctx, full[0..dot], full[dot..], in_dim, true, out);
    if (!v.isOk()) return v;
    // Every expert the layer's router scores (`<layer>.ffn.gate.weight` [experts, hidden]): an expert missing from the
    // pack would end the stack early, and a route past its end reads another tensor's bytes.
    const routed = routerRows(ctx, full[0..dot]);
    if (routed == null or routed.? != mlx.getShape(arr(out.w))[0]) {
        release(out);
        return Verdict.refuse(.unsupported, "exl3_ds41r: the bank holds another count of experts than its router scores");
    }
    return .ok;
}

/// The experts the router beside `<layer>.ffn.experts` scores; null without one.
fn routerRows(ctx: *const abi.LoadCtx, experts: []const u8) ?c_int {
    if (!std.mem.endsWith(u8, experts, ".experts")) return null;
    var buf: [192]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, "{s}.gate.weight", .{experts[0 .. experts.len - ".experts".len]}) catch return null;
    const g: A = .{ .ctx = ctx.source.tensor(name).ctx };
    if (g.ctx == null) return null;
    const sh = mlx.getShape(g);
    return if (sh.len == 2) sh[0] else null;
}

/// The linears `<prefix>.<i><suffix>` for i = 0.. stacked on a new first axis, the trellis viewed as u16 on `u16`.
fn stackParts(ctx: *const abi.LoadCtx, prefix: []const u8, suffix: []const u8, in_dim: u32, u16_view: bool, out: *abi.Weight) Verdict {
    var parts: [3]std.ArrayList(A) = .{ .empty, .empty, .empty };
    defer for (&parts) |*l| l.deinit(gpa);
    var e: usize = 0;
    while (true) : (e += 1) {
        var buf: [192]u8 = undefined;
        const each = std.fmt.bufPrint(&buf, "{s}.{d}{s}", .{ prefix, e, suffix }) catch return Verdict.refuse(.failed, "exl3_ds41r: a name too long");
        const p = (partsOf(ctx, each) catch return Verdict.refuse(.failed, "exl3_ds41r: a name too long")) orelse break;
        if (!shaped(p, in_dim)) return not_shaped;
        for (&parts, p) |*l, a| l.append(gpa, a) catch return oom;
    }
    if (e == 0) return missing;
    var stacked: [3]A = @splat(.{ .ctx = null });
    for (&stacked, &parts) |*s, *l| s.* = stack(ctx, l.items) catch |err| {
        for (stacked) |x| {
            if (x.ctx != null) _ = mlx.mlx_array_free(x);
        }
        return Verdict.named(.failed, @errorName(err));
    };
    if (u16_view) {
        var trellis = mlx.mlx_array_new();
        const viewed = mlx.mlx_view(&trellis, stacked[0], .uint16, .{ .ctx = ctx.stream.ctx }) == 0 and mlx.mlx_array_eval(trellis) == 0;
        _ = mlx.mlx_array_free(stacked[0]);
        stacked[0] = trellis;
        if (!viewed) {
            for (stacked) |x| _ = mlx.mlx_array_free(x);
            return Verdict.refuse(.failed, "exl3_ds41r: the bank's trellis does not view as u16");
        }
    }
    out.* = .{ .w = .{ .ctx = stacked[0].ctx }, .scales = .{ .ctx = stacked[1].ctx }, .biases = .{ .ctx = stacked[2].ctx } };
    return .ok;
}

const oom = Verdict.refuse(.failed, "exl3_ds41r: out of memory");

/// `base`'s trellis, suh and svh as the source holds them (borrowed); null when the pack has no such linear.
fn partsOf(ctx: *const abi.LoadCtx, base: []const u8) !?[3]A {
    var out: [3]A = undefined;
    for (&out, [_][]const u8{ "trellis", "suh", "svh" }) |*a, part| {
        var buf: [192]u8 = undefined;
        a.* = .{ .ctx = ctx.source.tensor(try std.fmt.bufPrint(&buf, "{s}.{s}", .{ base, part })).ctx };
        if (a.ctx == null) return null;
    }
    return out;
}

/// `xs` stacked on a new first axis and evaluated (each evaluated first: a stack waiting on hundreds of queued disk
/// reads times out).
fn stack(ctx: *const abi.LoadCtx, xs: []const A) !A {
    for (xs) |x| try mlx.check(mlx.mlx_array_eval(x));
    const vec = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_stack_axis(&o, vec, 0, .{ .ctx = ctx.stream.ctx }));
    try mlx.check(mlx.mlx_array_eval(o));
    return o;
}

/// A new handle on `a`.
fn share(a: A) abi.Array {
    var h = mlx.mlx_array_new();
    _ = mlx.mlx_array_set(&h, a);
    return .{ .ctx = h.ctx };
}

/// A grouped linear's decoded weights, kept across one layer's runs (`woaj.run`); dropped for another weight's, at a
/// decode call, or with the weight.
var hats: woaj.Hats = .{};
var hats_of: ?*anyopaque = null;

fn dropHats() void {
    hats.deinit();
    hats = .{};
    hats_of = null;
}

fn release(w: *abi.Weight) callconv(.c) void {
    if (hats_of != null and hats_of == w.w.ctx) dropHats();
    for ([_]abi.Array{ w.w, w.scales, w.biases, w.side }) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(.{ .ctx = a.ctx });
    };
    w.* = .{};
}

fn arr(a: abi.Array) A {
    return .{ .ctx = a.ctx };
}

fn matmul(w: *const abi.Weight, x: abi.Array, s: abi.Stream, out: *abi.Array) callconv(.c) Verdict {
    const st: mlx.mlx_stream = .{ .ctx = s.ctx };
    const y = (if (w.flags & grouped != 0) groupedMatmul(w, arr(x), st) else t3.linear(st, arr(x), arr(w.w), arr(w.scales), arr(w.biases), dec)) catch |e| {
        return Verdict.named(.failed, @errorName(e));
    };
    out.* = .{ .ctx = y.ctx };
    return .ok;
}

/// x [rows, groups, in] through each group's linear: a prompt run on one prepare and one finish launch with the
/// layer's decoded weights kept (`woaj.run`), else turboexl3's grouped linear.
fn groupedMatmul(w: *const abi.Weight, x: A, s: mlx.mlx_stream) !A {
    if (mlx.getShape(x)[0] > t3.kernels.DECODE_ROWS_MAX) {
        if (hats_of != w.w.ctx) {
            dropHats();
            hats_of = w.w.ctx;
        }
        if (try woaj.run(s, x, projOf(w), &hats)) |y| return y;
    } else if (hats_of != null) dropHats();
    return t3.linearGrouped(s, x, projOf(w), dec);
}

fn moe(_: *const abi.Weight, _: abi.Array, _: abi.Array, _: abi.Array, _: bool, _: abi.Stream, _: *abi.Array) callconv(.c) Verdict {
    return Verdict.refuse(.unsupported, "exl3_ds41r: routed experts run through swiglu");
}

fn swiglu(gate: *const abi.Weight, up: *const abi.Weight, down: *const abi.Weight, x: abi.Array, inds: abi.Array, scores: abi.Array, opts: *const abi.Swiglu, s: abi.Stream, out: *abi.Array) callconv(.c) Verdict {
    const bank: t3.Bank = .{ .gate = projOf(gate), .up = projOf(up), .down = projOf(down) };
    const st: mlx.mlx_stream = .{ .ctx = s.ctx };
    // No routes: a dense MLP (the shared expert), in one launch where turboexl3 takes the rows.
    if (inds.ctx == null) {
        const y = (shared_swiglu.fused(st, arr(x), bank.gate, bank.up, bank.down, @floatFromInt(opts.limit), mlx.mlx_array_dtype(arr(x))) catch |e| return Verdict.named(.failed, @errorName(e))) orelse
            return Verdict.refuse(.unsupported, "exl3_ds41r: the dense SwiGLU at these rows runs the caller's chain");
        out.* = .{ .ctx = y.ctx };
        return .ok;
    }
    {
        const xsh0 = mlx.getShape(arr(x));
        var rows_total: usize = 1;
        for (xsh0[0 .. xsh0.len - 1]) |d| rows_total *= @intCast(d);
        if (rows_total > t3.kernels.DECODE_ROWS_MAX and rows_total <= 1024) {
            const y = moeChunked(st, arr(x), arr(inds), arr(scores), bank, opts.limit, opts.verify_rows) catch |e| return Verdict.named(.failed, @errorName(e));
            out.* = .{ .ctx = y.ctx };
            return .ok;
        }
    }
    const y = (if (opts.limit > 0)
        t3.moeClamped(st, arr(x), bank, arr(inds), arr(scores), dec, opts.limit)
    else
        t3.moe(st, arr(x), bank, arr(inds), arr(scores), dec, opts.verify_rows)) catch |e| blk: {
        // Routed prefill rows on a non-NAX GPU: turboexl3 refuses them by design (its prefill
        // chain is built on MLX's matrix units). Group the rows by expert and run each expert's
        // linears through t3.linear, whose dense path dequantizes and uses MLX matmul there.
        if (e != error.Exl3EngineNotImplemented) return Verdict.named(.failed, @errorName(e));
        break :blk (if (fused_on) moeFused(st, arr(x), arr(inds), arr(scores), bank, @floatFromInt(opts.limit)) else moeGrouped(st, arr(x), arr(inds), arr(scores), bank, @floatFromInt(opts.limit))) catch |e2| return Verdict.named(.failed, @errorName(e2));
    };
    out.* = .{ .ctx = y.ctx };
    return .ok;
}


fn chk(ret: c_int, step: [:0]const u8) !void {
    mlx.check(ret) catch {
        std.debug.print("exl3_ds41r grouped fallback failed at {s}\n", .{step});
        return error.MlxError;
    };
}

fn newArr() A {
    return mlx.mlx_array_new();
}

fn freeArr(a: A) void {
    _ = mlx.mlx_array_free(a);
}

/// One expert's projection sliced out of a stacked bank ([E, ...] -> [...]).
fn expertProj(p: t3.Proj, s: mlx.mlx_stream, e: c_int) !t3.Proj {
    return .{
        .trellis = try sliceExpert(p.trellis, s, e),
        .suh = try sliceExpert(p.suh, s, e),
        .svh = try sliceExpert(p.svh, s, e),
    };
}

fn sliceExpert(a: A, s: mlx.mlx_stream, e: c_int) !A {
    const sh = mlx.getShape(a);
    var sliced = newArr();
    errdefer freeArr(sliced);
    var start = [_]c_int{ 0, 0, 0, 0 };
    var stop = [_]c_int{ 0, 0, 0, 0 };
    const strides = [_]c_int{ 1, 1, 1, 1 };
    for (sh, 0..) |d, i| {
        stop[i] = d;
    }
    start[0] = e;
    stop[0] = e + 1;
    try chk(mlx.mlx_slice(&sliced, a, start[0..sh.len].ptr, @intCast(sh.len), stop[0..sh.len].ptr, @intCast(sh.len), strides[0..sh.len].ptr, @intCast(sh.len), s), "slice-expert");
    var out = newArr();
    errdefer freeArr(out);
    try mlx.check(mlx.mlx_reshape(&out, sliced, sh[1..].ptr, @intCast(sh.len - 1), s));
    freeArr(sliced);
    return out;
}

fn sliceRows(a: A, s: mlx.mlx_stream, lo: c_int, hi: c_int, width: c_int) !A {
    var out = newArr();
    errdefer freeArr(out);
    try mlx.check(mlx.mlx_slice(&out, a, &.{ lo, 0 }, 2, &.{ hi, width }, 2, &.{ 1, 1 }, 2, s));
    return out;
}

fn scalarLike(v: f32, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !A {
    const a = mlx.mlx_array_new_data(&v, &.{1}, 1, .float32);
    errdefer freeArr(a);
    var out = newArr();
    errdefer freeArr(out);
    try mlx.check(mlx.mlx_astype(&out, a, dt, s));
    freeArr(a);
    return out;
}

/// Routed prefill without NAX: sort the slots by expert, run each expert's rows through
/// t3.linear (gate/up/down), the clamped SwiGLU in MLX ops, score-weight, then unsort and
/// sum over k. y has x's shape and dtype.

/// Medium prompts through the decode form in token chunks of at most DECODE_ROWS_MAX rows:
/// each chunk's experts read once by the banked GEMVs, no dequantize-to-dense and no per-expert
/// linear launches (the grouped path's small-prompt overhead).
fn moeChunked(s: mlx.mlx_stream, x: A, inds: A, scores: A, bank: t3.Bank, limit: i32, verify_rows: bool) !A {
    const xsh = mlx.getShape(x);
    const nd = xsh.len;
    const D = xsh[nd - 1];
    var rows: c_int = 1;
    for (xsh[0 .. nd - 1]) |d| rows *= d;
    const ish = mlx.getShape(inds);
    const K = ish[ish.len - 1];
    var x2 = newArr();
    defer freeArr(x2);
    try chk(mlx.mlx_reshape(&x2, x, &.{ rows, D }, 2, s), "chunk-reshape-x");
    var inds2 = newArr();
    defer freeArr(inds2);
    try chk(mlx.mlx_reshape(&inds2, inds, &.{ rows, K }, 2, s), "chunk-reshape-inds");
    var scores2 = newArr();
    defer freeArr(scores2);
    try chk(mlx.mlx_reshape(&scores2, scores, &.{ rows, K }, 2, s), "chunk-reshape-scores");

    var parts: std.ArrayList(A) = .empty;
    defer {
        for (parts.items) |a| freeArr(a);
        parts.deinit(gpa);
    }
    var lo: c_int = 0;
    while (lo < rows) {
        const hi = @min(lo + @as(c_int, @intCast(t3.kernels.DECODE_ROWS_MAX)), rows);
        const xs = try sliceRows(x2, s, lo, hi, D);
        defer freeArr(xs);
        var xc = newArr();
        defer freeArr(xc);
        try chk(mlx.mlx_reshape(&xc, xs, &.{ 1, hi - lo, D }, 3, s), "chunk-x3");
        const ic = try sliceRows(inds2, s, lo, hi, K);
        defer freeArr(ic);
        var ic3 = newArr();
        defer freeArr(ic3);
        try chk(mlx.mlx_reshape(&ic3, ic, &.{ 1, hi - lo, K }, 3, s), "chunk-i3");
        const sc = try sliceRows(scores2, s, lo, hi, K);
        defer freeArr(sc);
        var sc3 = newArr();
        defer freeArr(sc3);
        try chk(mlx.mlx_reshape(&sc3, sc, &.{ 1, hi - lo, K }, 3, s), "chunk-s3");
        const yc = if (limit > 0)
            try t3.moeClamped(s, xc, bank, ic3, sc3, dec, limit)
        else
            try t3.moe(s, xc, bank, ic3, sc3, dec, verify_rows);
        defer freeArr(yc);
        var y2 = newArr();
        errdefer freeArr(y2);
        try chk(mlx.mlx_reshape(&y2, yc, &.{ hi - lo, D }, 2, s), "chunk-y2");
        try parts.append(gpa, y2);
        lo = hi;
    }
    var joined = newArr();
    defer freeArr(joined);
    if (parts.items.len == 1) {
        try chk(mlx.mlx_copy(&joined, parts.items[0], s), "chunk-copy");
    } else {
        const vec = mlx.mlx_vector_array_new_data(parts.items.ptr, parts.items.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        try chk(mlx.mlx_concatenate_axis(&joined, vec, 0, s), "chunk-concat");
    }
    var out = newArr();
    errdefer freeArr(out);
    try chk(mlx.mlx_reshape(&out, joined, xsh.ptr, @intCast(xsh.len), s), "chunk-out");
    return out;
}

fn linearExpert(s: mlx.mlx_stream, bank_proj: t3.Proj, e: c_int, xs: A, in_dim: u32) !A {
    _ = in_dim;
    const p = try expertProj(bank_proj, s, e);
    defer freeArr(p.trellis);
    defer freeArr(p.suh);
    defer freeArr(p.svh);
    return t3.linear(s, xs, p.trellis, p.suh, p.svh, dec);
}


fn unsortSum(s: mlx.mlx_stream, y_sorted: A, order_ids: []const i32, rows: c_int, K: c_int, D: c_int, xsh: []const c_int, xdt: mlx.mlx_dtype) !A {
    var inv = try gpa.alloc(i32, order_ids.len);
    defer gpa.free(inv);
    for (0..order_ids.len) |pos| inv[@intCast(order_ids[pos])] = @intCast(pos);
    const inv_arr = mlx.mlx_array_new_data(inv.ptr, &.{@intCast(order_ids.len)}, 1, .int32);
    defer freeArr(inv_arr);
    var y_slots = newArr();
    defer freeArr(y_slots);
    try chk(mlx.mlx_take_axis(&y_slots, y_sorted, inv_arr, 0, s), "unsort-take");
    var y3 = newArr();
    defer freeArr(y3);
    try chk(mlx.mlx_reshape(&y3, y_slots, &.{ rows, K, D }, 3, s), "unsort-reshape");
    var summed = newArr();
    defer freeArr(summed);
    try chk(mlx.mlx_sum_axis(&summed, y3, 1, false, s), "unsort-sum");
    var out = newArr();
    errdefer freeArr(out);
    try chk(mlx.mlx_astype(&out, summed, xdt, s), "unsort-astype");
    var reshaped = newArr();
    errdefer freeArr(reshaped);
    try chk(mlx.mlx_reshape(&reshaped, out, xsh.ptr, @intCast(xsh.len), s), "unsort-out");
    freeArr(out);
    return reshaped;
}

/// Prepared rows for a banked projection: one rotation of the sorted rows, scaled per slot by
/// that slot expert's suh (gathered from the stacked bank), in f16 for the gathered matmul.
fn prepBatched(s: mlx.mlx_stream, d: anytype, x_sorted: A, suh_bank: A, sorted_ids: A, rows: usize, in_dim: u32) !A {
    const one_f32 = mlx.mlx_array_new_data(&[_]f32{1}, &[_]c_int{1}, 1, .float32);
    defer freeArr(one_f32);
    var ones = newArr();
    defer freeArr(ones);
    try chk(mlx.mlx_full(&ones, &.{@intCast(in_dim)}, 1, one_f32, .float16, s), "bank-ones");
    const xp_rot = try d.prepare(s, x_sorted, ones, rows);
    defer freeArr(xp_rot);
    var suh_rows = newArr();
    defer freeArr(suh_rows);
    try chk(mlx.mlx_take_axis(&suh_rows, suh_bank, sorted_ids, 0, s), "bank-suh-take");
    var xp = newArr();
    errdefer freeArr(xp);
    try chk(mlx.mlx_multiply(&xp, xp_rot, suh_rows, s), "bank-prep-mul");
    return xp;
}

/// The batched finish both banked paths share: per-slot svh rows multiplied in, cast to x's dtype.
fn finishBatched(s: mlx.mlx_stream, z: A, svh_bank: A, sorted_ids: A, xd: mlx.mlx_dtype) !A {
    var svh_rows = newArr();
    defer freeArr(svh_rows);
    try chk(mlx.mlx_take_axis(&svh_rows, svh_bank, sorted_ids, 0, s), "finish-svh-take");
    var y = newArr();
    defer freeArr(y);
    try chk(mlx.mlx_multiply(&y, z, svh_rows, s), "finish-mul");
    var out = newArr();
    errdefer freeArr(out);
    try chk(mlx.mlx_astype(&out, y, xd, s), "finish-cast");
    return out;
}

/// One projection through the fused kernel: batched prepare, one launch per expert segment,
/// batched finish. `segs` carries each expert's [lo, hi) in the sorted slot order.

const FUSED_SOURCE = @embedFile("src/fused_gemm.metal");
const FUSED_HEADER =
    \\static inline uint eng_word32(const device ushort* t, ulong hw) {
    \\  return uint(t[hw]) | (uint(t[hw + 1]) << 16);
    \\}
    \\static inline float eng_mul1(uint cw) {
    \\  uint mixed = cw * 0x83DCD12Du;
    \\  uint sum = (mixed & 0xFFu) + ((mixed >> 8) & 0xFFu) + ((mixed >> 16) & 0xFFu) + ((mixed >> 24) & 0xFFu);
    \\  half h = as_type<half>(ushort(0x6400u + sum));
    \\  float v = fma(float(h), float(as_type<half>(ushort(0x1EEEu))), float(as_type<half>(ushort(0xC931u))));
    \\  return float(half(v));
    \\}
;

var fused_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn getFusedKernel() !mlx.mlx_fast_metal_kernel {
    if (fused_kernel) |k| return k;
    const in_names = [_][*:0]const u8{ "xp", "trellis", "params" };
    const out_names = [_][*:0]const u8{"z"};
    const ins = mlx.mlx_vector_string_new_data(&in_names, in_names.len);
    defer _ = mlx.mlx_vector_string_free(ins);
    const outs = mlx.mlx_vector_string_new_data(&out_names, out_names.len);
    defer _ = mlx.mlx_vector_string_free(outs);
    const k = mlx.mlx_fast_metal_kernel_new("exl3_ds41r_fused_gemm", ins, outs, FUSED_SOURCE, FUSED_HEADER, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    fused_kernel = k;
    return k;
}

fn fusedProj(s: mlx.mlx_stream, proj: t3.Proj, x_sorted: A, sorted_ids: A, sorted_cpu: []const i32, counts: []const u32, in_dim: u32, xd: mlx.mlx_dtype, n_exp: usize) !A {
    _ = sorted_cpu;
    const p0 = try expertProj(proj, s, 0);
    defer freeArr(p0.trellis);
    defer freeArr(p0.suh);
    defer freeArr(p0.svh);
    const d = try t3.denseOf(p0, in_dim, xd, dec);
    const rows: usize = @intCast(mlx.getShape(x_sorted)[0]);
    const out_dim: usize = @intCast(mlx.getShape(proj.svh)[1]);
    const nhw: usize = @intCast(mlx.getShape(proj.trellis)[3]);
    const xp = try prepBatched(s, d, x_sorted, proj.suh, sorted_ids, rows, in_dim);
    defer freeArr(xp);
    var z = newArr();
    defer freeArr(z);
    try chk(mlx.mlx_zeros(&z, &.{ @as(c_int, @intCast(rows)), @as(c_int, @intCast(out_dim)) }, 2, .float16, s), "fused-zeros");
    var lo: c_int = 0;
    for (0..n_exp) |e| {
        const c = counts[e];
        if (c == 0) continue;
        const hi: c_int = lo + @as(c_int, @intCast(c));
        const pv = [_]i64{ c, @intCast(in_dim), @intCast(out_dim), @intCast(nhw), @intCast(e), @intCast(lo) };
        const params_arr = mlx.mlx_array_new_data(&pv, &[_]c_int{6}, 1, .int64);
        defer freeArr(params_arr);
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const shape = [_]c_int{ @as(c_int, @intCast(rows)), @as(c_int, @intCast(out_dim)) };
        try chk(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, 2, .float16), "fused-cfg-out");
        try chk(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @intCast(out_dim / 32), @intCast((c + 31) / 32), 1), "fused-cfg-grid");
        try chk(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 16, 16, 1), "fused-cfg-tg");
        const ins = mlx.mlx_vector_array_new_data(&.{ xp, proj.trellis, params_arr }, 3);
        defer _ = mlx.mlx_vector_array_free(ins);
        var outs = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(outs);
        try chk(mlx.mlx_fast_metal_kernel_apply(&outs, try getFusedKernel(), ins, cfg, s), "fused-apply");
        lo = hi;
    }
    var zview = newArr();
    errdefer freeArr(zview);
    try chk(mlx.mlx_copy(&zview, z, s), "fused-zcopy");
    _ = &zview;
    return finishBatched(s, z, proj.svh, sorted_ids, xd);
}

/// Routed prefill through the fused trellis GEMM: sorted slots, batched prepare, one fused
/// launch per expert segment per projection, batched finish. Exact EXL3 numerics, no W round trip.
fn moeFused(s: mlx.mlx_stream, x: A, inds: A, scores: A, bank: t3.Bank, limit: f32) !A {
    const xsh = mlx.getShape(x);
    const nd = xsh.len;
    const D = xsh[nd - 1];
    var rows: c_int = 1;
    for (xsh[0 .. nd - 1]) |d| rows *= d;
    const ish = mlx.getShape(inds);
    const K = ish[ish.len - 1];
    const S: usize = @intCast(rows * K);
    const n_exp: usize = @intCast(mlx.getShape(bank.gate.trellis)[0]);
    const xdt = mlx.mlx_array_dtype(x);

    var x2 = newArr();
    defer freeArr(x2);
    try chk(mlx.mlx_reshape(&x2, x, &.{ rows, D }, 2, s), "fused-reshape-x");
    var inds_f = newArr();
    defer freeArr(inds_f);
    try chk(mlx.mlx_reshape(&inds_f, inds, &.{@intCast(S)}, 1, s), "fused-reshape-inds");
    var scores_f = newArr();
    defer freeArr(scores_f);
    try chk(mlx.mlx_reshape(&scores_f, scores, &.{@intCast(S)}, 1, s), "fused-reshape-scores");
    var scores32 = newArr();
    defer freeArr(scores32);
    try chk(mlx.mlx_astype(&scores32, scores_f, .float32, s), "fused-astype-scores");
    var order = newArr();
    defer freeArr(order);
    try chk(mlx.mlx_argsort_axis(&order, inds_f, 0, s), "fused-argsort");
    var sorted = newArr();
    defer freeArr(sorted);
    try chk(mlx.mlx_take_axis(&sorted, inds_f, order, 0, s), "fused-take-sorted");
    try chk(mlx.mlx_array_eval(sorted), "fused-eval-sorted");
    try chk(mlx.mlx_array_eval(order), "fused-eval-order");
    const order_ids = mlx.mlx_array_data_int32(order).?[0..S];
    const sorted_ids_cpu = blk: {
        const out = try gpa.alloc(i32, S);
        switch (mlx.mlx_array_dtype(sorted)) {
            .int32 => @memcpy(out, mlx.mlx_array_data_int32(sorted).?[0..S]),
            .uint32 => {
                const p = mlx.mlx_array_data_uint32(sorted).?;
                for (out, p) |*o, v| o.* = @intCast(v);
            },
            else => return error.UnsupportedIndsDtype,
        }
        break :blk out;
    };
    defer gpa.free(sorted_ids_cpu);
    var counts = std.mem.zeroes([512]u32);
    if (n_exp > counts.len) return error.TooManyExperts;
    for (sorted_ids_cpu) |e| {
        if (e < 0 or @as(usize, @intCast(e)) >= n_exp) return error.ExpertOutOfRange;
        counts[@intCast(e)] += 1;
    }

    var sorted32 = newArr();
    defer freeArr(sorted32);
    try chk(mlx.mlx_astype(&sorted32, sorted, .int32, s), "fused-sorted32");

    const token_idx = try gpa.alloc(i32, S);
    defer gpa.free(token_idx);
    for (token_idx, order_ids) |*t, o| t.* = @divTrunc(o, K);
    const token_arr = mlx.mlx_array_new_data(token_idx.ptr, &.{@intCast(S)}, 1, .int32);
    defer freeArr(token_arr);
    var x_sorted = newArr();
    defer freeArr(x_sorted);
    try chk(mlx.mlx_take_axis(&x_sorted, x2, token_arr, 0, s), "fused-take-x");
    var scores_sorted = newArr();
    defer freeArr(scores_sorted);
    try chk(mlx.mlx_take_axis(&scores_sorted, scores32, order, 0, s), "fused-take-scores");

    const inter: u32 = @intCast(mlx.getShape(bank.gate.svh)[1]);
    const zg = try fusedProj(s, bank.gate, x_sorted, sorted32, sorted_ids_cpu, counts[0..n_exp], @intCast(D), xdt, n_exp);
    defer freeArr(zg);
    const zu = try fusedProj(s, bank.up, x_sorted, sorted32, sorted_ids_cpu, counts[0..n_exp], @intCast(D), xdt, n_exp);
    defer freeArr(zu);
    var gf = newArr();
    defer freeArr(gf);
    try chk(mlx.mlx_astype(&gf, zg, .float32, s), "fused-gf");
    var uf = newArr();
    defer freeArr(uf);
    try chk(mlx.mlx_astype(&uf, zu, .float32, s), "fused-uf");
    var h = newArr();
    defer freeArr(h);
    {
        var g = gf;
        var u = uf;
        var gc: A = .{ .ctx = null };
        var uc: A = .{ .ctx = null };
        var lim_arr: A = .{ .ctx = null };
        var nlim_arr: A = .{ .ctx = null };
        defer if (gc.ctx != null) freeArr(gc);
        defer if (uc.ctx != null) freeArr(uc);
        defer if (lim_arr.ctx != null) freeArr(lim_arr);
        defer if (nlim_arr.ctx != null) freeArr(nlim_arr);
        if (limit > 0) {
            lim_arr = try scalarLike(limit, .float32, s);
            nlim_arr = try scalarLike(-limit, .float32, s);
            gc = newArr();
            try mlx.check(mlx.mlx_minimum(&gc, gf, lim_arr, s));
            g = gc;
            uc = newArr();
            try mlx.check(mlx.mlx_clip(&uc, uf, nlim_arr, lim_arr, s));
            u = uc;
        }
        var sig = newArr();
        defer freeArr(sig);
        try mlx.check(mlx.mlx_sigmoid(&sig, g, s));
        var silu = newArr();
        defer freeArr(silu);
        try mlx.check(mlx.mlx_multiply(&silu, g, sig, s));
        try chk(mlx.mlx_multiply(&h, silu, u, s), "fused-swiglu");
    }
    const zd = try fusedProj(s, bank.down, h, sorted32, sorted_ids_cpu, counts[0..n_exp], inter, .float32, n_exp);
    defer freeArr(zd);
    var contrib = newArr();
    defer freeArr(contrib);
    {
        var sc2 = newArr();
        defer freeArr(sc2);
        try chk(mlx.mlx_reshape(&sc2, scores_sorted, &.{ @intCast(S), 1 }, 2, s), "fused-sc2");
        try chk(mlx.mlx_multiply(&contrib, zd, sc2, s), "fused-score");
    }
    return unsortSum(s, contrib, order_ids, rows, K, D, xsh, xdt);
}

fn moeGrouped(s: mlx.mlx_stream, x: A, inds: A, scores: A, bank: t3.Bank, limit: f32) !A {
    const xsh = mlx.getShape(x);
    const nd = xsh.len;
    const D = xsh[nd - 1];
    var rows: c_int = 1;
    for (xsh[0 .. nd - 1]) |d| rows *= d;
    const ish = mlx.getShape(inds);
    const K = ish[ish.len - 1];
    const S: usize = @intCast(rows * K);
    const n_exp: usize = @intCast(mlx.getShape(bank.gate.trellis)[0]);

    var x2 = newArr();
    defer freeArr(x2);
    try chk(mlx.mlx_reshape(&x2, x, &.{ rows, D }, 2, s), "reshape-x");
    var inds_f = newArr();
    defer freeArr(inds_f);
    try chk(mlx.mlx_reshape(&inds_f, inds, &.{@intCast(S)}, 1, s), "reshape-inds");
    var scores_f = newArr();
    defer freeArr(scores_f);
    try chk(mlx.mlx_reshape(&scores_f, scores, &.{@intCast(S)}, 1, s), "reshape-scores");
    var scores32 = newArr();
    defer freeArr(scores32);
    try chk(mlx.mlx_astype(&scores32, scores_f, .float32, s), "astype-scores");

    var order = newArr();
    defer freeArr(order);
    try chk(mlx.mlx_argsort_axis(&order, inds_f, 0, s), "argsort");
    var sorted = newArr();
    defer freeArr(sorted);
    try chk(mlx.mlx_take_axis(&sorted, inds_f, order, 0, s), "take-sorted");
    try chk(mlx.mlx_array_eval(sorted), "eval-sorted");
    try chk(mlx.mlx_array_eval(order), "eval-order");

    const sorted_ids = switch (mlx.mlx_array_dtype(sorted)) {
        .int32 => blk: {
            const p = mlx.mlx_array_data_int32(sorted).?;
            break :blk p[0..S];
        },
        .uint32 => blk: {
            const p = mlx.mlx_array_data_uint32(sorted).?;
            const tmp = try gpa.alloc(i32, S);
            defer gpa.free(tmp);
            for (tmp, p) |*t, v| t.* = @intCast(v);
            const owned = try gpa.dupe(i32, tmp);
            break :blk owned[0..S];
        },
        else => return error.UnsupportedIndsDtype,
    };
    const order_ids = mlx.mlx_array_data_int32(order).?[0..S];

    var counts = std.mem.zeroes([512]u32);
    if (n_exp > counts.len) return error.TooManyExperts;
    for (sorted_ids) |e| {
        if (e < 0 or @as(usize, @intCast(e)) >= n_exp) return error.ExpertOutOfRange;
        counts[@intCast(e)] += 1;
    }

    const token_idx = try gpa.alloc(i32, S);
    defer gpa.free(token_idx);
    for (token_idx, order_ids) |*t, o| t.* = @divTrunc(o, K);
    const token_arr = mlx.mlx_array_new_data(token_idx.ptr, &.{@intCast(S)}, 1, .int32);
    defer freeArr(token_arr);
    var x_sorted = newArr();
    defer freeArr(x_sorted);
    try chk(mlx.mlx_take_axis(&x_sorted, x2, token_arr, 0, s), "take-x");
    var scores_sorted = newArr();
    defer freeArr(scores_sorted);
    try chk(mlx.mlx_take_axis(&scores_sorted, scores32, order, 0, s), "take-scores");

    var parts: std.ArrayList(A) = .empty;
    defer {
        for (parts.items) |a| freeArr(a);
        parts.deinit(gpa);
    }
    var lo: c_int = 0;
    for (0..n_exp) |e| {
        const c = counts[e];
        if (c == 0) continue;
        const hi: c_int = lo + @as(c_int, @intCast(c));
        {
            const xs = try sliceRows(x_sorted, s, lo, hi, D);
            defer freeArr(xs);
            const g_raw = try linearExpert(s, bank.gate, @intCast(e), xs, @intCast(D));
            defer freeArr(g_raw);
            const u_raw = try linearExpert(s, bank.up, @intCast(e), xs, @intCast(D));
            defer freeArr(u_raw);
            var g = g_raw;
            var u = u_raw;
            var g_clamped: A = .{ .ctx = null };
            var u_clamped: A = .{ .ctx = null };
            var lim_arr: A = .{ .ctx = null };
            var nlim_arr: A = .{ .ctx = null };
            defer if (g_clamped.ctx != null) freeArr(g_clamped);
            defer if (u_clamped.ctx != null) freeArr(u_clamped);
            defer if (lim_arr.ctx != null) freeArr(lim_arr);
            defer if (nlim_arr.ctx != null) freeArr(nlim_arr);
            if (limit > 0) {
                const dt = mlx.mlx_array_dtype(g_raw);
                lim_arr = try scalarLike(limit, dt, s);
                nlim_arr = try scalarLike(-limit, dt, s);
                g_clamped = newArr();
                try mlx.check(mlx.mlx_minimum(&g_clamped, g_raw, lim_arr, s));
                g = g_clamped;
                u_clamped = newArr();
                try mlx.check(mlx.mlx_clip(&u_clamped, u_raw, nlim_arr, lim_arr, s));
                u = u_clamped;
            }
            var sig = newArr();
            defer freeArr(sig);
            try mlx.check(mlx.mlx_sigmoid(&sig, g, s));
            var silu = newArr();
            defer freeArr(silu);
            try mlx.check(mlx.mlx_multiply(&silu, g, sig, s));
            var h = newArr();
            defer freeArr(h);
            try mlx.check(mlx.mlx_multiply(&h, silu, u, s));
            const d0 = try linearExpert(s, bank.down, @intCast(e), h, @intCast(mlx.getShape(h)[1]));
            defer freeArr(d0);
            var d32 = newArr();
            defer freeArr(d32);
            try mlx.check(mlx.mlx_astype(&d32, d0, .float32, s));
            var sc = newArr();
            defer freeArr(sc);
            try mlx.check(mlx.mlx_slice(&sc, scores_sorted, &.{lo}, 1, &.{hi}, 1, &.{1}, 1, s));
            var sc2 = newArr();
            defer freeArr(sc2);
            try mlx.check(mlx.mlx_reshape(&sc2, sc, &.{ hi - lo, 1 }, 2, s));
            var contrib = newArr();
            errdefer freeArr(contrib);
            try mlx.check(mlx.mlx_multiply(&contrib, d32, sc2, s));
            try parts.append(gpa, contrib);
        }
        lo = hi;
    }

    var y_sorted = newArr();
    defer freeArr(y_sorted);
    if (parts.items.len == 1) {
        try mlx.check(mlx.mlx_copy(&y_sorted, parts.items[0], s));
    } else {
        const vec = mlx.mlx_vector_array_new_data(parts.items.ptr, parts.items.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_concatenate_axis(&y_sorted, vec, 0, s));
    }

    return unsortSum(s, y_sorted, order_ids, rows, K, D, xsh, mlx.mlx_array_dtype(x));
}

fn projOf(w: *const abi.Weight) t3.Proj {
    return .{ .trellis = arr(w.w), .suh = arr(w.scales), .svh = arr(w.biases) };
}

// ── the streamed bank: not in this resident build ──

const no_bank = Verdict.refuse(.unsupported, "exl3_ds41r: resident build serves no streamed experts.bank (experts.bin) pack");

fn bankRows(_: *const abi.LoadCtx, _: *const abi.BankGeometry, _: abi.BankBudget, _: *abi.BankRows) callconv(.c) Verdict {
    return no_bank;
}

fn openBank(_: *const abi.LoadCtx, _: *const abi.BankGeometry, _: abi.BankBudget, _: *abi.Bank) callconv(.c) Verdict {
    return no_bank;
}

pub fn conformanceFixture(a: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    _ = a;
    return .{ .files = &.{.{ .name = "config.json", .bytes = "{\"model_type\":\"deepseek_v41\"}" }}, .block = "{\"quant_method\":\"exl3\",\"codebook\":\"mul1\"}" };
}

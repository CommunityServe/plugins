//! turboexl3_hy4f: Hy4-flash's exllamav3 (EXL3) packs, as a quant plugin: OpensourceWTF/Hy4-flash-exl3's (mcg codebook)
//! and turboderp/Hy4-flash-exl3's (mul1). The model plugin `hy4f` runs the forward (iHC, attention, the indexer, Engram,
//! the router, the shared expert, the head's norm); this plugin loads the pack's trellis linears and runs them on
//! turboexl3's Metal kernels (`load_tensor`, `matmul`), and runs the routed experts, resident, with exllamav3's clamped
//! SwiGLU (`load_bank`, `swiglu`: min(silu(g), L) * clamp(u, -L, L), turboexl3's `silu_out`). No expert streams. The
//! pack's codebook (`quantization_config.codebook`) is read once at `open`; every linear must carry its marker, and every
//! call decodes with it.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.quant;
const t3 = @import("turboexl3");
const tkit = @import("turboexl3_kit");
const log = @import("src/host/log.zig");
const pf_int8 = @import("src/pf_int8.zig");
pub const config = @import("config.zig");

const mlx = kit.mlx;

/// Shown at install and in Settings.
pub const version = "0.1.0";

pub const plugin = kit.sdk.Plugin{ .name = "turboexl3_hy4f", .kind = .quant, .options = &.{
    .{ .name = pf_int8.PfInt8.name, .kind = .number, .default = "0", .help = "NOT EXACT: 0 off (the exact prefill); 1 the routed experts at prompt rows on int8, a scale each activation 128-block; 2 the same at one scale a row. Trunk linears, decode and verify rows stay exact." },
} };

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
    // `swiglu` reads `Swiglu.limit_out` (the clamp after the SiLU, Hy4's routed form).
    .swiglu_limit_out = true,
    // `matmul` at up to DECODE_ROWS_MAX rows runs turboexl3's decode GEMV, whose every row has its one-row call's bytes
    // (turboexl3's DEC-ONE byte tests). Past it the prompt GEMM.
    .exact_rows = t3.kernels.DECODE_ROWS_MAX,
};

const Verdict = abi.Verdict;
const A = mlx.mlx_array;
const gpa = std.heap.c_allocator;
/// The pack's codebook (`config.checkPack` at `open`; the process's one loaded pack): the marker every linear must carry
/// and the decode of every call. Null before `open`: no linear loads.
pub var codebook: ?config.Codebook = null;

/// turboexl3's decode of `cb` (the 16-bit window: exllamav3's packs)
pub fn decOf(cb: config.Codebook) t3.format.Decode {
    return switch (cb) {
        .mcg => .mcg,
        .mul1 => .mul1,
    };
}
const missing = Verdict.refuse(.failed, "MissingWeight");
const oom = Verdict.refuse(.failed, "turboexl3_hy4f: out of memory");
const too_long = Verdict.refuse(.failed, "turboexl3_hy4f: a name too long");
/// turboexl3's prompt kernels run on MLX's matrix units (NAX): an M5-class GPU.
const no_nax = Verdict.refuse(.unsupported, "turboexl3_hy4f: an M5-class GPU (NAX) is needed (turboexl3's prompt kernels run on its matrix units)");

/// The pack's routed clamp (`text_config.swiglu_limit`), read at `open` (the process's one loaded pack); `swiglu` runs
/// only a call whose post-SiLU limit is this one.
pub var routed_limit: ?u32 = null;

fn open(ctx: *abi.LoadCtx) callconv(.c) Verdict {
    const h = kit.host.Host.of(ctx.host) catch |e| return Verdict.named(.unsupported, @errorName(e));
    // The pack again (validate's process may not be this one): the codebook, the geometry, the clamp.
    const pk = config.checkPack(ctx.block_json.slice(), ctx.config_json.slice()) catch |e| return Verdict.named(.unsupported, @errorName(e));
    const c = pk.hy4;
    codebook = pk.codebook;
    routed_limit = c.swiglu_limit;
    rates = .{};
    frac_logged = false;
    // Kernels from the server's cache, launched through its launcher; MLX's matrix units only where its NAX gate holds.
    tkit.bind(h.t);
    log.use(h);
    if (!tkit.nax.available()) return no_nax;
    // turboexl3's configuration for Hy4-flash, set before the first call (each engine reads it when it is made): form
    // 9 at 4 output tiles a GEMV threadgroup from two rows; the dense chain at 2 output tiles from 5 rows; the routed
    // GEMVs' 32-bit tile index; the dense chain's lean chunks on the matrix units (reorder-class); the routed prompt
    // GEMMs' 32-bit row and word offsets; and pg2's tabled tiles at the trunk shapes, split K in registers where MLX
    // splits it. Every one but the matrix-unit chunks gives the same bytes as the engine's defaults. The routed MUL1
    // decode's subnormal byte sums (turboexl3 `Config.decode_t1s`, on by default: the same bytes) stay on unless
    // TURBOEXL3_HY4F_DEC_T1S=0 (a diagnosis: route 3's texts); any other value is refused.
    var cfg = t3.config.get().*;
    cfg.decode_bt9 = 4;
    cfg.chain_bt = 2;
    cfg.decode_iop = true;
    cfg.dense_mma = true;
    cfg.pf_occ = 1;
    cfg.decode_t1s = config.t1sOf(if (std.c.getenv("TURBOEXL3_HY4F_DEC_T1S")) |p| std.mem.span(p) else null) catch return bad_t1s;
    // The routed prompt GEMMs' MUL1 byte sums from their subnormal pair sums (turboexl3 `Config.pf_t1s`; the same bytes):
    // 2 by default (t 2^-24); TURBOEXL3_HY4F_PF_T1S=0 turns it off (a diagnosis), 1 is t 2^-10; any other value is refused.
    cfg.pf_t1s = config.pfT1sOf(if (std.c.getenv("TURBOEXL3_HY4F_PF_T1S")) |p| std.mem.span(p) else null) catch return bad_pf_t1s;
    // TURBOEXL3_HY4F_PF_INT8 (src/pf_int8.zig; NOT EXACT, off by default): turboexl3's int8 GEMMs for the routed experts
    // at prompt rows, set before the first prompt (a prefill engine reads them when it is made); MUL1 at the 509.5 center
    const int8 = pf_int8.PfInt8.read(&processEnv) catch |e| {
        log.err(pf_int8.refused, .{@errorName(e)});
        return Verdict.named(.unsupported, @errorName(e));
    };
    const mul1 = pk.codebook == .mul1;
    cfg.pf_int8 = if (int8) |p| p.routed() else 0;
    cfg.pf_int8_c2 = if (int8 != null) pf_int8.centerOf(mul1) else cfg.pf_int8_c2;
    t3.configure(cfg) catch |e| return Verdict.named(.failed, @errorName(e));
    if (int8) |p| {
        if (!int8_said) log.info(pf_int8.line, .{ p.level, p.words(), @tagName(pk.codebook), pf_int8.rebuildWords(mul1) });
        int8_said = true;
    }
    t3.hy4f_pg2.serve(true);
    if (cfg.decode_t1s and pk.codebook == .mul1)
        log.info("[turboexl3_hy4f] routed MUL1 decode engaged: the routed decode GEMVs' byte sums as subnormal halves (turboexl3 Config.decode_t1s, EXL3_T1V 16; the same bytes; TURBOEXL3_HY4F_DEC_T1S=0 turns it off)\n", .{})
    else if (!cfg.decode_t1s)
        log.info("[turboexl3_hy4f] routed MUL1 decode off (TURBOEXL3_HY4F_DEC_T1S=0): route 3's texts\n", .{});
    // (int8's GEMMs take the routed prompt GEMMs' place where TURBOEXL3_HY4F_PF_INT8 is on: turboexl3 drops t1s there)
    if (cfg.pf_t1s != 0 and pk.codebook == .mul1 and cfg.pf_int8 == 0)
        log.info("[turboexl3_hy4f] routed prompt GEMM t1s engaged: the MUL1 byte sums from their subnormal pair sums (turboexl3 Config.pf_t1s {d}; the same bytes; TURBOEXL3_HY4F_PF_T1S=0 turns it off)\n", .{cfg.pf_t1s})
    else if (cfg.pf_t1s == 0)
        log.info("[turboexl3_hy4f] routed prompt GEMM t1s off (TURBOEXL3_HY4F_PF_T1S=0): the earlier kernels\n", .{});
    log.info("[turboexl3_hy4f] codebook {s}; resident routed experts: {d} x {d} -> {d}, top-{d}, SwiGLU clamped after the SiLU at {d}\n", .{ @tagName(pk.codebook), c.experts, c.routed_hidden, c.inter, c.top_k, c.swiglu_limit });
    return .ok;
}

const bad_t1s = Verdict.refuse(.failed, "turboexl3_hy4f: TURBOEXL3_HY4F_DEC_T1S is neither 0 nor 1");
const bad_pf_t1s = Verdict.refuse(.failed, "turboexl3_hy4f: TURBOEXL3_HY4F_PF_T1S is not 0, 1 or 2");

/// TURBOEXL3_HY4F_PF_INT8's load line, once a process
var int8_said = false;

/// An option's value as the process holds it (std.c.getenv), the reader src/pf_int8.zig takes
fn processEnv(name: [:0]const u8) ?[]const u8 {
    return if (std.c.getenv(name)) |v| std.mem.span(v) else null;
}

fn close(_: *abi.LoadCtx) callconv(.c) void {}

/// `<base>.trellis` (I16 [in/16, out/16, 16 K]) beside `<base>.suh` (f16 [in]), `<base>.svh` (f16 [out]) and the pack
/// codebook's marker (`<base>.mcg` or `<base>.mul1`, I32), as exllamav3 stores a linear: every trunk linear (self_attn q_a, q_b,
/// kv_a_proj_with_mqa, linear_gate, o_proj; layer 0's mlp gate/up/down; mlp routed_expert_down_proj and
/// routed_expert_up_proj; mlp shared_experts gate/up/down) and the head `lm_head`. Stored widths, unchanged:
/// kv_a_proj_with_mqa's output is 640 wide (exllamav3 pads 576 to a multiple of 128; the first 576 are the projection,
/// `trim_padded_out`), so its `matmul` gives 640 columns and the model keeps [..., 0..576]. A name without the three
/// arrays is `MissingWeight` (the model then reads a dense one); one whose marker is not the pack's is refused by name
/// (`markerVerdict`).
fn loadTensor(ctx: *const abi.LoadCtx, name: abi.Str, in_dim: u32, out: *abi.Weight) callconv(.c) Verdict {
    const p = (partsOf(ctx, name.slice()) catch return too_long) orelse return missing;
    if (!shaped(p, in_dim)) return not_shaped;
    if (markerVerdict(ctx, name.slice())) |v| return v;
    out.* = .{ .w = share(p[0]), .scales = share(p[1]), .biases = share(p[2]) };
    return .ok;
}

const not_shaped = Verdict.refuse(.unsupported, "turboexl3_hy4f: not an EXL3 linear of the expected input width (trellis [in/16, out/16, n], suh f16 [in], svh f16 [out])");
const no_marker = Verdict.refuse(.unsupported, "turboexl3_hy4f: Exl3CodebookUnsupported (a linear without a codebook marker this plugin serves)");
const marker_mismatch = Verdict.refuse(.unsupported, "turboexl3_hy4f: Exl3CodebookMarkerMismatch (a linear's codebook marker is not the config's quantization_config.codebook)");
const before_open = Verdict.refuse(.failed, "turboexl3_hy4f: Exl3CodebookUnread (a linear loaded before open read the pack's codebook)");
const rates_differ = Verdict.refuse(.unsupported, "turboexl3_hy4f: Hy4LayerRatesDiffer (the layer's gate, up and down projections are not at one rate turboexl3 admits: one even trellis width n from 16 to 128)");

/// `p` (trellis, suh, svh) as exllamav3 stores a linear of `in_dim` inputs (0: any).
fn shaped(p: [3]A, in_dim: u32) bool {
    const t = mlx.getShape(p[0]);
    const u = mlx.getShape(p[1]);
    const v = mlx.getShape(p[2]);
    if (t.len != 3 or u.len != 1 or v.len != 1 or u[0] != t[0] * 16 or v[0] != t[1] * 16) return false;
    if (in_dim != 0 and u[0] != in_dim) return false;
    return mlx.mlx_array_dtype(p[1]) == .float16 and mlx.mlx_array_dtype(p[2]) == .float16;
}

/// Whether the source holds `<base>.<cb>` (exllamav3's marker of codebook `cb`: `<base>.mcg`, `<base>.mul1`).
fn hasMarker(ctx: *const abi.LoadCtx, base: []const u8, cb: config.Codebook) bool {
    var buf: [192]u8 = undefined;
    const n = std.fmt.bufPrint(&buf, "{s}.{s}", .{ base, @tagName(cb) }) catch return false;
    return ctx.source.tensor(n).ctx != null;
}

/// `base`'s codebook marker against the pack's (`codebook`, read at `open`): null where the linear carries the pack's
/// marker alone; refused by name where it carries another served codebook's (`Exl3CodebookMarkerMismatch`, both
/// markers included) or none (`Exl3CodebookUnsupported`), or before `open`.
fn markerVerdict(ctx: *const abi.LoadCtx, base: []const u8) ?Verdict {
    const cb = codebook orelse return before_open;
    for ([_]config.Codebook{ .mcg, .mul1 }) |o| if (o != cb and hasMarker(ctx, base, o)) return marker_mismatch;
    return if (hasMarker(ctx, base, cb)) null else no_marker;
}

/// Each layer's routed rate as its first `load_bank` found it (by the experts' prefix), so the layer's other two
/// projections are held to it: the stack lets the source drop each expert's arrays, so a later call cannot read them.
const Rates = struct {
    keys: [config.max_layers]u64 = undefined,
    ns: [config.max_layers]u32 = undefined,
    len: usize = 0,

    /// Whether `n` is the layer's rate (recorded on the layer's first call); false on a full table.
    fn hold(r: *Rates, prefix: []const u8, n: u32) bool {
        const key = std.hash.Wyhash.hash(0, prefix);
        for (r.keys[0..r.len], r.ns[0..r.len]) |k, held| if (k == key) return held == n;
        if (r.len == r.keys.len) return false;
        r.keys[r.len] = key;
        r.ns[r.len] = n;
        r.len += 1;
        return true;
    }
};
var rates: Rates = .{};
/// Whether this load logged its fractional routed rate (one line a load)
var frac_logged = false;

/// The routed experts `<prefix>.<proj>` (the model asks `model.layers.L.mlp.experts.{gate,up,down}_proj` through
/// `outside_model.Load.experts`) as one resident bank: the pack's per-expert linears `<prefix>.<e>.<proj>`, e = 0 until
/// the first missing one, stacked on a new first axis, the trellis viewed as u16 (the same bits). Every expert must carry
/// the pack's codebook marker, the count must be the experts the layer's router scores (`<layer>.mlp.gate.weight` [E, hidden]), and
/// the layer's three projections must share one rate n that turboexl3 admits (it runs a bank at one rate; at a fractional
/// K such as 2.5 the routed prompt GEMMs run without turboexl3's integer-rate reader, logged once a load). Each expert's arrays are
/// dropped from the source once stacked, so the experts are resident once.
fn loadBank(ctx: *const abi.LoadCtx, name: abi.Str, in_dim: u32, out: *abi.Weight) callconv(.c) Verdict {
    const full = name.slice();
    const dot = std.mem.lastIndexOfScalar(u8, full, '.') orelse return missing;
    const prefix = full[0..dot];
    const suffix = full[dot..];
    var count: usize = 0;
    var n0: u32 = 0;
    while (true) : (count += 1) {
        var buf: [192]u8 = undefined;
        const each = std.fmt.bufPrint(&buf, "{s}.{d}{s}", .{ prefix, count, suffix }) catch return too_long;
        const p = (partsOf(ctx, each) catch return too_long) orelse break;
        if (!shaped(p, in_dim)) return not_shaped;
        if (markerVerdict(ctx, each)) |v| return v;
        const n: u32 = @intCast(mlx.getShape(p[0])[2]);
        if (count == 0) n0 = n;
        if (n != n0) return rates_differ;
    }
    if (count == 0) return missing;
    if (config.layerRate(.{ n0, n0, n0 }) == null or !rates.hold(prefix, n0)) return rates_differ;
    if (n0 % 16 != 0 and !frac_logged) {
        frac_logged = true;
        log.info("[turboexl3_hy4f] routed rate K{d}.{d:0>2} (trellis n {d}, fractional): the routed prompt GEMMs without turboexl3's integer-rate codeword reader (it needs whole bits per weight; the general reader decodes the same codewords; '[turboexl3] prefill engaged' shows intr=false)\n", .{ n0 / 16, (n0 % 16) * 100 / 16, n0 });
    }
    const routed = routerRows(ctx, prefix);
    if (routed == null or routed.? != count) return Verdict.refuse(.unsupported, "turboexl3_hy4f: the bank holds another count of experts than its router scores");
    return stackParts(ctx, prefix, suffix, count, out);
}

/// The experts the router beside `<layer>.mlp.experts` scores (`<layer>.mlp.gate.weight` [experts, hidden]); null
/// without one.
fn routerRows(ctx: *const abi.LoadCtx, experts: []const u8) ?usize {
    if (!std.mem.endsWith(u8, experts, ".experts")) return null;
    var buf: [192]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, "{s}.gate.weight", .{experts[0 .. experts.len - ".experts".len]}) catch return null;
    const g: A = .{ .ctx = ctx.source.tensor(name).ctx };
    if (g.ctx == null) return null;
    const sh = mlx.getShape(g);
    return if (sh.len == 2 and sh[0] > 0) @intCast(sh[0]) else null;
}

/// The linears `<prefix>.<i><suffix>` for i below `count` stacked on a new first axis, the trellis viewed as u16; each
/// expert's arrays then dropped from the source.
fn stackParts(ctx: *const abi.LoadCtx, prefix: []const u8, suffix: []const u8, count: usize, out: *abi.Weight) Verdict {
    var parts: [3]std.ArrayList(A) = .{ .empty, .empty, .empty };
    defer for (&parts) |*l| l.deinit(gpa);
    for (0..count) |e| {
        var buf: [192]u8 = undefined;
        const each = std.fmt.bufPrint(&buf, "{s}.{d}{s}", .{ prefix, e, suffix }) catch return too_long;
        const p = (partsOf(ctx, each) catch return too_long) orelse return missing;
        for (&parts, p) |*l, a| l.append(gpa, a) catch return oom;
    }
    var stacked: [3]A = @splat(.{ .ctx = null });
    for (&stacked, &parts) |*s, *l| s.* = stack(ctx, l.items) catch |err| {
        for (stacked) |x| {
            if (x.ctx != null) _ = mlx.mlx_array_free(x);
        }
        return Verdict.named(.failed, @errorName(err));
    };
    var trellis = mlx.mlx_array_new();
    const viewed = mlx.mlx_view(&trellis, stacked[0], .uint16, .{ .ctx = ctx.stream.ctx }) == 0 and mlx.mlx_array_eval(trellis) == 0;
    _ = mlx.mlx_array_free(stacked[0]);
    stacked[0] = trellis;
    if (!viewed) {
        for (stacked) |x| _ = mlx.mlx_array_free(x);
        return Verdict.refuse(.failed, "turboexl3_hy4f: the bank's trellis does not view as u16");
    }
    // The stack holds its own copy: the source's per-expert arrays go (a source without `release` keeps them).
    for (&parts) |*l| for (l.items) |a| {
        _ = ctx.source.releaseTensor(.{ .ctx = a.ctx });
    };
    out.* = .{ .w = .{ .ctx = stacked[0].ctx }, .scales = .{ .ctx = stacked[1].ctx }, .biases = .{ .ctx = stacked[2].ctx } };
    return .ok;
}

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

fn release(w: *abi.Weight) callconv(.c) void {
    for ([_]abi.Array{ w.w, w.scales, w.biases, w.side }) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(.{ .ctx = a.ctx });
    };
    w.* = .{};
}

fn arr(a: abi.Array) A {
    return .{ .ctx = a.ctx };
}

fn projOf(w: *const abi.Weight) t3.Proj {
    return .{ .trellis = arr(w.w), .suh = arr(w.scales), .svh = arr(w.biases) };
}

/// Every trunk linear and the head: turboexl3's `linear` (the decode GEMV at decode rows, the prompt GEMM past them),
/// y [..., out] in x's dtype at the stored output width.
fn matmul(w: *const abi.Weight, x: abi.Array, s: abi.Stream, out: *abi.Array) callconv(.c) Verdict {
    const st: mlx.mlx_stream = .{ .ctx = s.ctx };
    const cb = codebook orelse return before_open;
    const y = t3.linear(st, arr(x), arr(w.w), arr(w.scales), arr(w.biases), decOf(cb)) catch |e| return Verdict.named(.failed, @errorName(e));
    out.* = .{ .ctx = y.ctx };
    return .ok;
}

fn moe(_: *const abi.Weight, _: abi.Array, _: abi.Array, _: abi.Array, _: bool, _: abi.Stream, _: *abi.Array) callconv(.c) Verdict {
    return Verdict.refuse(.unsupported, "turboexl3_hy4f: routed experts run through swiglu");
}

/// Resident routed experts on turboexl3's `moeSwiglu` at `silu_out`: x [B, S, routed_hidden] (the latent rows from
/// routed_expert_down_proj), `inds` [B, S, top_k] the routed experts, `scores` [B, S, top_k] their weights as the model's
/// router gives them (normalized and scaled by routed_scaling_factor: the plugin multiplies each expert's output by its
/// weight and sums); y [B, S, routed_hidden] in x's dtype. The call must clamp after the SiLU at the pack's
/// `swiglu_limit` (`Swiglu.limit_out`); a clamp before the SiLU (`Swiglu.limit`, the HF reference's form) or another
/// limit is refused by name, as is a dense call (no `inds`: the model runs its own chain).
fn swiglu(gate: *const abi.Weight, up: *const abi.Weight, down: *const abi.Weight, x: abi.Array, inds: abi.Array, scores: abi.Array, opts: *const abi.Swiglu, s: abi.Stream, out: *abi.Array) callconv(.c) Verdict {
    if (inds.ctx == null) return Verdict.refuse(.unsupported, "turboexl3_hy4f: a dense SwiGLU runs the caller's chain");
    if (opts.limit != 0) return Verdict.refuse(.unsupported, "turboexl3_hy4f: Hy4RoutedClampForm (Hy4's routed SwiGLU clamps after the SiLU: Swiglu.limit_out, not Swiglu.limit)");
    const lim = routed_limit orelse return Verdict.refuse(.failed, "turboexl3_hy4f: Hy4SwigluLimit (swiglu before open read the pack's swiglu_limit)");
    const cb = codebook orelse return before_open;
    if (limitOut(opts) != @as(f32, @floatFromInt(lim))) return Verdict.refuse(.unsupported, "turboexl3_hy4f: Hy4RoutedClamp (the call's post-SiLU limit is not the pack's swiglu_limit)");
    const bank: t3.Bank = .{ .gate = projOf(gate), .up = projOf(up), .down = projOf(down) };
    const st: mlx.mlx_stream = .{ .ctx = s.ctx };
    const y = t3.moeSwiglu(st, arr(x), bank, arr(inds), arr(scores), decOf(cb), lim, .silu_out) catch |e| return Verdict.named(.failed, @errorName(e));
    out.* = .{ .ctx = y.ctx };
    return .ok;
}

/// `opts.limit_out` where the caller's struct reaches it.
fn limitOut(opts: *const abi.Swiglu) f32 {
    return if (opts.size >= @offsetOf(abi.Swiglu, "limit_out") + @sizeOf(f32)) opts.limit_out else 0;
}

/// The kit's conformance run: turboderp's sc_2.00bpw pack's config (mul1), cut to the fields this plugin reads, claimed
/// and validated (the mcg packs' are the MLX-free tests' and the GPU tests').
pub fn conformanceFixture(a: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    _ = a;
    return .{
        .files = &.{.{ .name = "config.json", .bytes = config.fixture_config_mul1 }},
        .block = config.fixture_block_mul1,
    };
}

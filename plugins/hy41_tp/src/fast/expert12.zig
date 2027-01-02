//! The experts' products from a pack without loss, 12 bits a number: 1 to 8 rows by vectors, more by the round's plan, a prompt's by its sorted tiles.
//! `joined` is what the model calls; where it declines, `experts.unpackedSum` has MLX make the BF16 numbers: the same words but for rounding, many times slower.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const experts = @import("experts.zig");
const packed12 = @import("packed12.zig");
const mm = kit.blocks.moe.gather_qmm_nax;
const Array = l.Array;
const Graph = l.Graph;
const shape = kit.mlx_ops.shape;
const topk = experts.topk;

/// A bank `[experts, rows, k]` in blocks of 32 rows by 64 inputs, its outliers listed by rows of the matrix.
pub const Bank = packed12.Bank;
pub const Banks = packed12.Banks;

/// Calls since the load by the launch they took: a test and the log show that each width ran its own.
pub var launched: struct { few: usize = 0, plan: usize = 0, stream: usize = 0, sorted: usize = 0 } = .{};
/// False once Metal refused one of the texts at the load: every call until the next load then goes to `experts.unpackedSum`.
pub var usable = true;

/// A load begins. What the one before found out about its texts and ran is not this one's.
pub fn load() void {
    usable = true;
    launched = .{};
}

const Dims = struct { r: c_int, k: c_int, n: c_int, experts: c_int };

fn dims(b: *const Banks, x: Array) ?Dims {
    return if (shape(x).len == 2) dimsAt(b, shape(x)[0]) else null;
}

fn dimsAt(b: *const Banks, rows: c_int) ?Dims {
    const up = shape(b.gate_up.sign_mant);
    const down = shape(b.down.sign_mant);
    if (up.len != 4 or down.len != 4) return null;
    const d: Dims = .{ .r = rows, .k = up[2] * 64, .n = down[2] * 64, .experts = up[0] };
    return if (up[1] * 32 == 2 * d.n and down[1] * 32 == d.k and down[0] == d.experts and up[3] == 2048 and down[3] == 2048) d else null;
}

fn holds(b: *const Bank, experts_rows: c_int) bool {
    const sh = shape(b.sign_mant);
    const n = shape(b.cols)[0];
    return kit.mlx_ops.dtype(b.sign_mant) == .uint8 and l.is(b.exps, .uint8, &.{ sh[0], sh[1], sh[2], 1024 }) and l.is(b.offsets, .uint32, &.{experts_rows + 1}) and
        l.is(b.cols, .uint32, &.{n}) and l.is(b.escapes, .bfloat16, &.{n}) and b.base >= 0 and b.base <= 239;
}

pub const Way = experts.Way;

/// By the rows alone, as `experts.wayOf` chooses for 4 bits: a few rows as vectors (of one request up to 4, of several up to 8), a prompt past
/// the plan by its sorted picks, in the stream's frame where `streams` takes both products. Vectors need inputs in whole waves of 256 and a whole
/// limit; without them the plan takes the few rows too. 5 rows of one request, which 4 bits take as vectors, stay with the plan: at 12 bits a
/// second read of an expert costs three times the bytes, and nobody has timed it.
fn wayOf(d: Dims, apart: bool, limit: f32) Way {
    if (experts.pastPlan(d.r, d.experts)) return if (inStream(d, d.r * topk, limit)) .stream else .sorted;
    const most: c_int = if (apart) experts.vector_requests else experts.vector_rows;
    const whole = limit >= 1 and limit == @floor(limit);
    return if (d.r <= most and whole and fewGrid(d.k, d.n, d.r * topk) != null and fewGrid(d.n, d.k, d.r * topk) != null) .few else .plan;
}

/// The launch of `rows` rows, for the load's log; `apart` as in `joined`. Null where `refusal` would name a reason of the banks'.
pub fn wayAt(b: *const Banks, rows: c_int, apart: bool, limit: f32) ?Way {
    const d = dimsAt(b, rows) orelse return null;
    return if (misfit(b, d) == null) wayOf(d, apart, limit) else null;
}

fn inStream(d: Dims, slots: c_int, limit: f32) bool {
    return streams(slots, d.experts, d.k, d.n, limit) and streams(slots, d.experts, d.n, d.k, limit);
}

/// Why a call is left to `experts.unpackedSum`, in `experts.refusal`'s words. `x` BF16 `[R, k]` latent rows, `ids` U32 and `weights` F32 `[R, 16]`.
pub fn refusal(s: kit.mlx_ops.Stream, b: *const Banks, x: Array, ids: Array, weights: Array) ?experts.Refusal {
    const d = dims(b, x) orelse return .formats;
    if (misfit(b, d)) |why| return why;
    if (!l.is(x, .bfloat16, &.{ d.r, d.k }) or !l.is(ids, .uint32, &.{ d.r, topk }) or !l.is(weights, .float32, &.{ d.r, topk })) return .formats;
    return if (l.ready(s)) null else .no_matrix_unit;
}

/// What of the banks alone does not serve `d.r` rows.
fn misfit(b: *const Banks, d: Dims) ?experts.Refusal {
    if (d.r < 1 or d.r > experts.max_rows) return .rows;
    const fits = d.experts > topk and d.experts <= experts.max_experts and holds(&b.gate_up, d.experts * 2 * d.n) and holds(&b.down, d.experts * d.k);
    if (!fits or !usable) return .formats;
    if (!experts.pastPlan(d.r, d.experts) and !experts.planFits(d.r, d.experts)) return .formats;
    return null;
}

/// `apart`: each row is another request's. `limit`: the gate's and up's clamp.
pub const Call = struct { apart: bool = false, limit: f32 };

/// What `close` multiplies, BF16 `[R, k + n]`, as `experts.joined` gives it for 4 bits: the routed sum of each row's 16 experts over the latent
/// rows `x`, and the shared expert's inner numbers from its product `beside`. Null where `refusal` names a reason, or the kit's sort declines.
pub fn joined(g: *Graph, b: *const Banks, x: Array, beside: Array, to: experts.Route, call: Call) !?Array {
    const p = (try partsOf(g, b, x, to, call)) orelse return null;
    const d = dims(b, x).?;
    return try experts.summed(g, .{ d.k, d.n }, p, to.weights, beside, p.place orelse to.ids);
}

/// `experts.joinedEach` for a prompt's rows from these banks.
pub fn joinedEach(comptime n: usize, g: *Graph, b: *const Banks, x: Array, besides: [n]Array, to: experts.Route, call: Call) !?[n]Array {
    const d = dims(b, x) orelse return null;
    if (!experts.pastPlan(d.r, d.experts)) return null;
    return try experts.summedEach(n, g, .{ d.k, d.n }, (try partsOf(g, b, x, to, call)) orelse return null, besides, to);
}

fn partsOf(g: *Graph, b: *const Banks, x: Array, to: experts.Route, call: Call) !?experts.Parts {
    if (refusal(g.s, b, x, to.ids, to.weights) != null) return null;
    const d = dims(b, x).?;
    const slots = d.r * topk;
    const limit = call.limit;
    const way = wayOf(d, call.apart, limit);
    // Once for each kind of launch: the log shows which widths ran on the kernels.
    const first = switch (way) {
        .few => launched.few,
        .plan => launched.plan,
        .stream => launched.stream,
        .sorted => launched.sorted,
    } == 0;
    if (first) kit.log.info("hy41_tp: experts at 12 bits: first launch {t}, {d} rows\n", .{ way, d.r });
    switch (way) {
        .stream, .sorted => {
            const place, const by, const row = (try experts.sortOf(g, to.ids, d.r, d.experts)) orelse return null;
            const act = try prompt(g, way, try g.reshape(x, &.{ d.r, 1, d.k }), &b.gate_up, by, row, d.n, limit);
            const parts = try prompt(g, way, act, &b.down, by, null, d.k, limit);
            if (way == .stream) launched.stream += 1 else launched.sorted += 1;
            return .{ .parts = parts, .place = place };
        },
        .few => {
            const act = (try fewGateUp(g, x, &b.gate_up, to.ids, d.n, @intFromFloat(limit))).?;
            const parts = (try fewDown(g, try g.reshape(act, &.{ slots, d.n }), &b.down, try g.reshape(to.ids, &.{slots}), d.k)).?;
            launched.few += 1;
            return .{ .parts = parts };
        },
        .plan => {
            const parts = try passes(g, x, &b.gate_up, &b.down, to.ids, try plan(g, to.ids, d.experts), d.n, limit);
            launched.plan += 1;
            return .{ .parts = parts };
        },
    }
}

/// The forms of banks whose texts the load has made: a text holds a bank's widths and its `base` as constants.
pub const Forms = struct {
    seen: [16][4]c_int = undefined,
    n: usize = 0,

    fn isNew(f: *Forms, form: [4]c_int) bool {
        for (f.seen[0..f.n]) |s| if (std.mem.eql(c_int, &s, &form)) return false;
        if (f.n < f.seen.len) {
            f.seen[f.n] = form;
            f.n += 1;
        }
        return true;
    }
};

/// Has Metal compile the launches of `b`'s form, each with one row of zeros and the stream in both forms of its loader, so that no reply
/// waits for it. How many texts it made.
pub fn make(g: *Graph, b: *const Banks, limit: f32, forms: *Forms) !usize {
    const d = dims(b, try g.zeros(&.{ 1, shape(b.gate_up.sign_mant)[2] * 64 }, .bfloat16)) orelse return 0;
    if (!forms.isNew(.{ d.k, d.n, b.gate_up.base, b.down.base })) return 0;
    var tmp = g.scope();
    defer tmp.deinit();
    const x = try tmp.zeros(&.{ 1, d.k }, .bfloat16);
    const each = try tmp.arange(0, @floatFromInt(topk), 1, .uint32);
    const ids = try tmp.reshape(each, &.{ 1, topk });
    var made: usize = 0;
    if (wayOf(d, false, limit) == .few) {
        const act = (try fewGateUp(&tmp, x, &b.gate_up, ids, d.n, @intFromFloat(limit))).?;
        try kit.mlx_ops.eval((try fewDown(&tmp, try tmp.reshape(act, &.{ topk, d.n }), &b.down, each, d.k)).?);
        made += 2;
    }
    if (experts.planFits(1, d.experts)) {
        try kit.mlx_ops.eval(try passes(&tmp, x, &b.gate_up, &b.down, ids, try plan(&tmp, ids, d.experts), d.n, limit));
        made += 2;
    }
    const latent = try tmp.reshape(x, &.{ 1, 1, d.k });
    const row = try tmp.zeros(&.{topk}, .uint32);
    if (inStream(d, 12 * d.experts, limit)) for ([_]bool{ false, true }) |lanes| {
        const act = try streamedBy(&tmp, latent, &b.gate_up, each, row, d.n, limit, lanes);
        try kit.mlx_ops.eval(try streamedBy(&tmp, act, &b.down, each, null, d.k, limit, lanes));
        made += 2;
    };
    const act = try sorted(&tmp, latent, &b.gate_up, each, row, d.n, limit);
    try kit.mlx_ops.eval(try sorted(&tmp, act, &b.down, each, null, d.k, limit));
    return made + 2;
}

var few_kernel: l.Kernel = .{
    .name = "hy41tp_expert12_few",
    .inputs = &.{ "x", "sign_mant", "exps", "offsets", "cols", "escapes", "inds", "sigtab" },
    .outputs = &.{"y"},
    .body = @embedFile("kernels/expert12_few.metal"),
};

const tile_text = @embedFile("kernels/expert12_tile.metal");
var tile_kernel: l.Kernel = .{
    .name = "hy41tp_expert12_tile",
    .inputs = &.{ "x", "sign_mant", "exps", "offsets", "cols", "escapes", "ids", "lim", "plan" },
    .outputs = &.{"out"},
    .body = tile_text,
    .header = kit.blocks.qmm.lane_qmm.HEADER,
};

/// Gate and up of a round: `tile_kernel`'s pass with the gate tile and the up tile on a SIMD group each.
var split_kernel: l.Kernel = .{
    .name = "hy41tp_expert12_split",
    .inputs = &.{ "x", "sign_mant", "exps", "offsets", "cols", "escapes", "ids", "lim", "plan" },
    .outputs = &.{"out"},
    .body = @embedFile("kernels/expert12_split.metal"),
    .header = kit.blocks.qmm.lane_qmm.HEADER,
};

const plan_pass =
    \\  const uint s0 = plan[1 + v], all = plan[2 + v] - s0;
    \\  const device uint* slots = plan + 2 + S + s0;
    \\  const uint eid = ids[slots[0]];
    \\  const auto slot_of = [&](uint j) { return slots[j]; };
    \\  const auto row_of = [&](uint slot) { return GATED ? slot / TOPK : slot; };
;
/// A tile of `gather_qmm_nax.scanTiles`: its first sorted slot, its expert, its slots. The slots lie in a row, and `rmap` names a slot's row of `x`.
const sorted_pass =
    \\  const uint4 tile = ((const device uint4*)tiles)[v];
    \\  const uint all = tile.z, eid = tile.y;
    \\  const auto slot_of = [&](uint j) { return tile.x + j; };
    \\  const auto row_of = [&](uint slot) { return GATED ? rmap[slot] : slot; };
;
/// The same text over a prompt's sorted tiles.
var sorted_kernel: l.Kernel = .{
    .name = "hy41tp_expert12_sorted",
    .inputs = &.{ "x", "sign_mant", "exps", "offsets", "cols", "escapes", "tiles", "tile_count", "lim", "rmap" },
    .outputs = &.{"out"},
    .body = l.edited(l.edited(tile_text, "const uint S = ids_shape[0] * TOPK, passes = plan[0];  // PASSES", "const uint passes = tile_count[0];  // PASSES"), plan_pass, sorted_pass),
    .header = kit.blocks.qmm.lane_qmm.HEADER,
};
/// Slots of an expert that share an unpacked tile in a prompt's pass: four SIMD groups a threadgroup.
const sorted_rows = 64;
/// Threadgroups of a prompt's launch, each takes every 320th item: four a core of an M5 Ultra. Not timed yet.
const sorted_groups = 320;

const stream = @import("expert_blocks.zig");
/// The lines of `expert_stream.metal` that make its loader of 4-bit codes, and this pack's loader in their place.
const stream_codes =
    \\Q gate{scales, biases}, up{scales, biases};
    \\gate.advance(row0 * (K / 64));
    \\const size_t row1 = GATED ? row0 + N : row0;
    \\up.advance(row1 * (K / 64));
    \\const device uchar* codes = (const device uchar*)w;
    \\TileLoader<Q, G, GATED> loader(codes + row0 * (K / 2), codes + row1 * (K / 2), K, gate, up, loads ? thread_at : 0);
;
const stream_pack =
    \\const size_t row1 = GATED ? row0 + N : row0;
    \\Loader12<G, GATED, BASE, LANES> loader(sign_mant, exps, offsets, cols, escapes, row0, row1, K, loads ? thread_at : 0);
;
const stream_header = "#define HY_TB 1\n" ++ stream.header ++ kit.mlx_kernels.source("kernels/moe/gather_qmm_nax_mapped_header.metal") ++ @embedFile("kernels/expert_feed.metal") ++
    @embedFile("kernels/expert12_loader.metal");
/// `expert_stream.metal`'s frame over this pack: a tile of 96 slots by 64 outputs a group and one unpacked weight tile of 128 inputs in
/// threadgroup memory, which the matrix unit reads itself while the loader threads fetch the next step's bytes. Both launches of a layer against
/// `sorted_kernel`, cold on an M5 Ultra (30 Dec): 4,074 us for 6,850 at 2,048 rows, 3,118 for 4,668 at 1,024, 2,558 for 3,565 at 512.
var stream_kernel: l.Kernel = .{
    .name = "hy41tp_expert12_stream",
    .inputs = &.{ "x", "sign_mant", "exps", "offsets", "cols", "escapes", "tiles", "tile_count", "sigtab", "rmap" },
    .outputs = &.{"y"},
    .header = stream_header,
    .body = l.edited(@embedFile("kernels/expert_stream.metal"), stream_codes, stream_pack),
};

/// 1 to 8 rows of 16 slots, a SIMD group an output: `expert_blocks.fewGrid`'s grid for gate and up.
fn fewGrid(k: c_int, n: c_int, slots: c_int) ?l.Grid {
    if (slots < topk or slots > 8 * topk or @rem(slots, topk) != 0 or @rem(k, 256) != 0 or @rem(n, 32) != 0) return null;
    return .{ .grid = .{ 32, n, slots }, .group = 32, .tall = if (slots == topk) 4 else if (slots == 2 * topk) 8 else 16 };
}

fn few(g: *Graph, x: Array, b: *const Bank, ids: Array, at: l.Grid, k: c_int, n: c_int, gated: bool, limit: c_int, out: []const c_int) !Array {
    const table = try kit.blocks.mlp.fused_activations.swigluSigTable(g.s, .bfloat16, std.heap.c_allocator);
    return (try l.launch(g, &few_kernel, &.{ x, b.sign_mant, b.exps, b.offsets, b.cols, b.escapes, ids, table }, at, &.{
        .{ "INNER", k }, .{ "OUTER", n }, .{ "TOPK", topk }, .{ "GATED", @intFromBool(gated) }, .{ "LIMIT", limit }, .{ "BASE", b.base },
    }, 1, .{.{ out, .bfloat16 }}))[0];
}

/// Gate and up of the rows `x` BF16 `[r, k]` for the picks `ids` U32 `[r, 16]`, clamped and through SiLU: `[r, 16, n]`. `b`'s rows are an
/// expert's `n` gate rows, then its `n` up rows. Null where the vectors do not serve.
pub fn fewGateUp(g: *Graph, x: Array, b: *const Bank, ids: Array, n: c_int, limit: c_int) !?Array {
    const r, const k = shape(x)[0..2].*;
    const at = fewGrid(k, n, r * topk) orelse return null;
    return try few(g, x, b, ids, at, k, n, true, limit, &.{ r, topk, n });
}

/// Each slot's row `x` BF16 `[m, k]` times the `n` rows of its expert `ids` U32 `[m]`: `[m, n]`.
pub fn fewDown(g: *Graph, x: Array, b: *const Bank, ids: Array, n: c_int) !?Array {
    const m, const k = shape(x)[0..2].*;
    const at = fewGrid(k, n, m) orelse return null;
    return try few(g, x, b, ids, at, k, n, false, 0, &.{ m, n });
}

/// Slots of an expert in a pass of a round's plan: one SIMD group's rows. With 12 bits a second pass over an expert costs its bytes again:
/// M5 Ultra, 30 Dec, cold, 512 experts of 1,536 by 768, `experts.span`'s passes of 8 took gate and up from 1,522 to 1,757 us at 116 rows and
/// from 1,863 to 2,312 at 192, down from 592 to 614 and from 683 to 787. Longer passes, on a tile shared by SIMD groups or with a second call
/// of the unit on it, were slower than these at every width to 384 rows, where passes of 16 read 668 tiles for 458 experts.
const pass_slots = 16;

/// Threadgroups of a round's launch of `r` rows; each takes every so-many-th item of the plan. M5 Ultra, 30 Dec 23:26, cold, these texts, us a
/// launch of gate and up with 1,280 / 2,560 / 3,840 / 5,120 / 7,680 groups: 8 rows 306 / 321 / 328 / 329 / 332, 16 rows 527 / 505 / 513 / 515 /
/// 516, 32 rows 776 / 744 / 696 / 703 / 707, 64 rows 1,126 / 1,009 / 979 / 953 / 977, 116 rows 1,431 / 1,268 / 1,216 / 1,188 / 1,166, 384 rows
/// from 2,560 on 1,865 / 1,793 / 1,732 / 1,672; 12, 24, 192 and 256 rows agree. Down at 116 rows with 1,920 / 2,560 / 3,840: 647 / 602 / 648.
/// A width between two measured ones takes the nearer one's count.
fn groupsOf(r: c_int, gated: bool) c_int {
    if (!gated) return 2560;
    return if (r <= 8) 1280 else if (r <= 20) 2560 else if (r <= 48) 3840 else if (r <= 90) 5120 else 7680;
}

/// The plan `product` reads: the picks `ids` U32 `[r, 16]` of `bank` experts in passes of `pass_slots`.
pub fn plan(g: *Graph, ids: Array, bank: c_int) !Array {
    return experts.planOf(g, ids, shape(ids)[0], bank, pass_slots);
}

/// One product by the plan `by` (`plan` of `ids` U32 `[r, 16]`; one with shorter passes gives the same words, later): `x` is `[r, k]` where
/// `gated`, else a row for each slot. Gate and up run split, a SIMD group a tile: at 116 rows 1,287 us against 1,523 with both tiles in one
/// SIMD group and as many threadgroups.
pub fn product(g: *Graph, x: Array, b: *const Bank, ids: Array, by: Array, n: c_int, gated: bool, limit: f32) !Array {
    return byPlan(g, if (gated) &split_kernel else &tile_kernel, if (gated) 2 else 1, x, b, ids, by, n, gated, limit);
}

/// `kernel` over a round's plan in threadgroups of `simd` SIMD groups.
fn byPlan(g: *Graph, kernel: *l.Kernel, simd: c_int, x: Array, b: *const Bank, ids: Array, by: Array, n: c_int, gated: bool, limit: f32) !Array {
    const lim = try g.fromSlice(f32, &.{limit}, &.{1});
    return (try l.launch(g, kernel, &.{ x, b.sign_mant, b.exps, b.offsets, b.cols, b.escapes, ids, lim, by }, .{
        .grid = .{ groupsOf(shape(ids)[0], gated) * simd * 32, 1, 1 },
        .group = simd * 32,
    }, &.{ .{ "K", shape(x)[1] }, .{ "N", n }, .{ "TOPK", topk }, .{ "GATED", @intFromBool(gated) }, .{ "BASE", b.base }, .{ "SGS", 1 } }, 1, .{.{ &.{ shape(ids)[0] * topk, n }, .bfloat16 }}))[0];
}

/// One product over a prompt's slots sorted by expert, as `expert_blocks.sorted` takes them: `ids` U32 `[m]` ascending; `x` BF16 `[.., k]`, of
/// which `row` U32 `[m]` names each slot's row (gate and up), or a row a sorted slot (down, `row` null). `[m, 1, n]` in the sorted order.
pub fn sorted(g: *Graph, x: Array, b: *const Bank, ids: Array, row: ?Array, n: c_int, limit: f32) !Array {
    const m = shape(ids)[0];
    const sh = shape(x);
    const k = sh[sh.len - 1];
    const tiles: c_int = if (row != null) 2 else 1;
    const made = try mm.scanTiles(ids, m, @divExact(shape(b.offsets)[0] - 1, tiles * n), sorted_rows, g.s);
    defer made.deinit();
    const lim = try g.fromSlice(f32, &.{limit}, &.{1});
    return (try l.launch(g, &sorted_kernel, &.{ x, b.sign_mant, b.exps, b.offsets, b.cols, b.escapes, made.tiles, made.count, lim, row orelse ids }, .{
        .grid = .{ sorted_groups * sorted_rows * 2, 1, 1 },
        .group = sorted_rows * 2,
    }, &.{ .{ "K", k }, .{ "N", n }, .{ "TOPK", topk }, .{ "GATED", @intFromBool(row != null) }, .{ "BASE", b.base }, .{ "SGS", sorted_rows / 16 } }, 1, .{.{ &.{ m, 1, n }, .bfloat16 }}))[0];
}

/// Slots of a tile of `streamed`, as the 4-bit stream's.
const stream_rows = 96;

/// The widest chunk (8192) can absorb strictly fewer than TAIL_MERGE_MAX rows. For 512 experts
/// that is at most 139248 slots. scanTiles sizes its descriptor list by slots (1963 uint4s here).
/// Its fixed MAXE counts experts. The old ceiling of 128 slots per expert was a timing boundary.
const longest_pass = experts.max_rows - 1;

/// At least 12 slots per expert, whole steps of 128 inputs, whole tiles of 64 outputs and a whole
/// limit. Only the release's 512-expert banks have been checked beyond the original range.
pub fn streams(m: c_int, e: c_int, k: c_int, n: c_int, limit: f32) bool {
    const each = @divTrunc(m, e);
    const wide = e == 512 and m <= longest_pass * topk;
    return each >= 12 and (each <= 128 or wide) and @rem(k, 128) == 0 and @rem(n, 64) == 0 and limit >= 1 and limit == @floor(limit);
}

/// `sorted` in `expert_stream.metal`'s frame, where `streams` says so: the same arguments, the same `[m, 1, n]`. The words are those of
/// that frame over the same rows as plain BF16. The down product has `sorted`'s words; gate and up take the frame's activation, the SiLU
/// table of the 4-bit launches at these widths, where `sorted` has its own.
pub fn streamed(g: *Graph, x: Array, b: *const Bank, ids: Array, row: ?Array, n: c_int, limit: f32) !Array {
    const width = if (row != null) 2 * n else n;
    return streamedBy(g, x, b, ids, row, n, limit, lanesAt(shape(ids)[0], @divExact(shape(b.offsets)[0] - 1, width)));
}

/// Which of the loader's two forms unpacks: two numbers a 32-bit lane from 24 slots an expert (768 rows over 512 experts), where it is the
/// quicker one; below it the form of the sorted tiles. The same words.
fn lanesAt(m: c_int, e: c_int) bool {
    return @divTrunc(m, e) >= 24;
}

/// `streamed` with the loader's form named: each form is a text of its own, so a warm-up launches both.
pub fn streamedBy(g: *Graph, x: Array, b: *const Bank, ids: Array, row: ?Array, n: c_int, limit: f32, lanes: bool) !Array {
    const m = shape(ids)[0];
    const sh = shape(x);
    const k = sh[sh.len - 1];
    const width = if (row != null) 2 * n else n;
    const made = try mm.scanTiles(ids, m, @divExact(shape(b.offsets)[0] - 1, width), stream_rows, g.s);
    defer made.deinit();
    const table = try kit.blocks.mlp.fused_activations.swigluSigTable(g.s, .bfloat16, std.heap.c_allocator);
    // The kit's grid of 32 tiles a line: a group of threads for each tile and each 64 of the outputs.
    const deep = @divExact(stream_rows, 32);
    const at: l.Grid = .{ .grid = .{ 32 * 32, @divTrunc(made.max_tiles + 31, 32) * @divExact(width, 64) * 2, deep }, .group = 32, .tall = 2, .deep = deep };
    // The down pass has its rows sorted already and does not read `rmap`.
    const ints = [_]l.Int{ .{ "K", k }, .{ "N", n }, .{ "GATED", @intFromBool(row != null) }, .{ "LIMIT", @intFromFloat(limit) }, .{ "BM", stream_rows }, .{ "GX", 32 }, .{ "BASE", b.base }, .{ "LANES", @intFromBool(lanes) } };
    const args = [_]Array{ x, b.sign_mant, b.exps, b.offsets, b.cols, b.escapes, made.tiles, made.count, table, row orelse ids };
    return (try l.launch(g, &stream_kernel, &args, at, &ints, 1, .{.{ &.{ m, 1, n }, .bfloat16 }}))[0];
}

/// One product of a prompt by the launch that `wayOf` chose.
fn prompt(g: *Graph, way: Way, x: Array, b: *const Bank, ids: Array, row: ?Array, n: c_int, limit: f32) !Array {
    return if (way == .stream) streamed(g, x, b, ids, row, n, limit) else sorted(g, x, b, ids, row, n, limit);
}

/// Both products over the latent rows `x` BF16 `[r, k]` by the plan `by` (`plan`): each slot's part, `[r * 16, k]`, as `experts.passes` gives it.
pub fn passes(g: *Graph, x: Array, gate_up: *const Bank, down: *const Bank, ids: Array, by: Array, n: c_int, limit: f32) !Array {
    return product(g, try product(g, x, gate_up, ids, by, n, true, limit), down, ids, by, shape(x)[1], false, limit);
}

// ── tests ──

const t = std.testing;
const tk = @import("testkit.zig");
const mlx = kit.mlx;
const spec = kit.testing.kernel_contract.spec;

/// A made-up bank on the host: its numbers, and the same numbers as the kernels read them.
const Made = struct {
    rows: usize,
    k: usize,
    numbers: []u16,
    sign_mant: []u8,
    exps: []u8,
    offsets: []u32,
    cols: []u32,
    escapes: []u16,

    const base = 109;
    /// Zeros, a number below the window and one above it, the smallest number.
    const strange = [_]u16{ 0, 0x8000, 60 << 7 | 0x33, (base + 15) << 7 | 0x8055, 1, 108 << 7 | 0x807f };

    /// `count` experts of `rows` by `k`. Outliers: each row's first and last number where `row % 5 == 0`, both sides of a block's edge,
    /// 70 in a run (more than a SIMD group has lanes), and one in about 700 anywhere.
    fn init(host: *tk.Host, count: usize, rows: usize, k: usize) !Made {
        const m: Made = .{
            .rows = rows,
            .k = k,
            .numbers = try host.alloc(u16, count * rows * k),
            .sign_mant = try host.alloc(u8, count * rows * k),
            .exps = try host.alloc(u8, count * rows * k / 2),
            .offsets = try host.alloc(u32, count * rows + 1),
            .cols = undefined,
            .escapes = undefined,
        };
        const r = host.prng.random();
        for (m.numbers, 0..) |*v, i| {
            const bits = r.int(u32);
            v.* = @intCast((bits & 0x807f) | (base + (bits >> 16) % 15) << 7);
            const row = i / k % rows;
            const col = i % k;
            const planted = (row % 5 == 0 and (col == 0 or col == k - 1)) or (row % 32 == 31 and (col == 63 or col == 64)) or (row == 7 and col >= 100 and col < 170);
            if (planted or (bits >> 8 & 0xff == 0 and (bits >> 20) % 3 == 0)) v.* = strange[(bits >> 24) % strange.len];
        }
        @memset(m.exps, 0);
        var list: std.ArrayList(u32) = .empty;
        var whole: std.ArrayList(u16) = .empty;
        const a = host.arena.allocator();
        for (m.numbers, 0..) |v, i| {
            const row = i / k;
            const col = i % k;
            if (col == 0) m.offsets[row] = @intCast(list.items.len);
            const exponent: i32 = v >> 7 & 0xff;
            const out = exponent < base or exponent > base + 14;
            const code: u8 = if (out) 15 else @intCast(exponent - base);
            // Block (row / 32, col / 64) of the expert, in it row by row.
            const block = (row / 32) * (k / 64) + col / 64;
            const in_block = (row % 32) * 64 + col % 64;
            m.sign_mant[block * 2048 + in_block] = @intCast((v >> 8 & 0x80) | (v & 0x7f));
            m.exps[block * 1024 + in_block / 2] |= code << @intCast(4 * (in_block % 2));
            if (out) {
                try list.append(a, @intCast(col));
                try whole.append(a, v);
            }
        }
        m.offsets[count * rows] = @intCast(list.items.len);
        try list.append(a, 0);
        try whole.append(a, 0);
        var made = m;
        made.cols = list.items;
        made.escapes = whole.items;
        return made;
    }

    fn at(m: *const Made, row: usize, col: usize) f64 {
        return spec.fromBf16(m.numbers[row * m.k + col]);
    }

    fn dot(m: *const Made, row: usize, x: []const f64) f64 {
        var sum: f64 = 0;
        for (x, 0..) |v, j| sum += v * m.at(row, j);
        return sum;
    }

    fn bank(m: *const Made, g: *Graph) !Bank {
        const blocks: c_int = @intCast(m.numbers.len / 2048);
        return .{
            .sign_mant = try g.adopt(mlx.mlx_array_new_data(m.sign_mant.ptr, &[2]c_int{ blocks, 2048 }, 2, .uint8)),
            .exps = try g.adopt(mlx.mlx_array_new_data(m.exps.ptr, &[2]c_int{ blocks, 1024 }, 2, .uint8)),
            .offsets = try g.fromSlice(u32, m.offsets, &.{@intCast(m.offsets.len)}),
            .cols = try g.fromSlice(u32, m.cols, &.{@intCast(m.cols.len)}),
            .escapes = try g.adopt(mlx.mlx_array_new_data(m.escapes.ptr, &[1]c_int{@intCast(m.escapes.len)}, 1, .bfloat16)),
            .base = base,
        };
    }
};

const bank_size = 20;
const inner = 512;
const outer = 256;
const clamp_at = 10;

fn silu(v: f64) f64 {
    return v / (1 + @exp(-v));
}

/// How many of `got`'s words are not the BF16 number nearest to `want`'s.
fn misses(got: []const u16, want: []const f64) usize {
    var count: usize = 0;
    for (got, want) |u, w| count += @intFromBool(u != spec.toBf16(@floatCast(w)));
    return count;
}

fn picks(host: *tk.Host, rows: usize) ![]u32 {
    const ids = try host.alloc(u32, rows * topk);
    var order: [bank_size]u32 = undefined;
    for (&order, 0..) |*o, i| o.* = @intCast(i);
    for (0..rows) |r| {
        host.prng.random().shuffle(u32, &order);
        @memcpy(ids[r * topk ..][0..topk], order[0..topk]);
    }
    return ids;
}

/// For tests: a bank of zeros, none of them made.
pub fn blank(g: *Graph, count: c_int, rows: c_int, inputs: c_int) !Bank {
    const blocks = [_]c_int{ count, @divExact(rows, 32), @divExact(inputs, 64) };
    return .{
        .sign_mant = try g.zeros(&(blocks ++ [_]c_int{2048}), .uint8),
        .exps = try g.zeros(&(blocks ++ [_]c_int{1024}), .uint8),
        .offsets = try g.zeros(&.{count * rows + 1}, .uint32),
        .cols = try g.zeros(&.{1}, .uint32),
        .escapes = try g.zeros(&.{1}, .bfloat16),
        .base = Made.base,
    };
}

test "hy41_tp lossless: every width has a launch of its own, and where there is no GPU that alone is missing" {
    var g = Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    defer usable = true;
    // The release on a pair and on one machine, and 512 narrow experts whose inputs are no whole wave of 256. Nothing is computed.
    for ([_][3]c_int{ .{ 512, 1536, 768 }, .{ 17, 1536, 1536 }, .{ 512, 128, 128 } }) |size| {
        const count, const wide, const inner_n = size;
        const b: Banks = .{ .gate_up = try blank(&g, count, 2 * inner_n, wide), .down = try blank(&g, count, wide, inner_n) };
        const vectors = @rem(wide, 256) == 0 and @rem(inner_n, 256) == 0;
        const missing: ?experts.Refusal = if (l.ready(g.s)) null else .no_matrix_unit;
        for ([_]struct { c_int, bool, Way }{
            .{ 1, true, .few },                .{ 4, false, .few },                   .{ 5, false, .plan },      .{ 8, true, .few },        .{ 8, false, .plan },      .{ 9, true, .plan },
            .{ 192, false, .plan },            .{ 384, false, .plan },                .{ 385, false, .stream },  .{ 900, false, .stream },  .{ 2048, false, .stream }, .{ 4096, false, .stream },
            .{ 4127, false, .stream },         .{ 4128, false, .stream },             .{ 4200, false, .stream }, .{ 4528, false, .stream }, .{ 4607, false, .stream }, .{ 8192, false, .stream },
            .{ longest_pass, false, .stream }, .{ experts.max_rows, false, .sorted },
        }) |call| {
            const r, const apart, const asked = call;
            // Over 17 experts a prompt gives each more slots than the stream takes.
            const way: Way = if (asked == .stream and count == 17) .sorted else asked;
            const x = try g.zeros(&.{ r, wide }, .bfloat16);
            const ids = try g.zeros(&.{ r, topk }, .uint32);
            const by = try g.zeros(&.{ r, topk }, .float32);
            errdefer std.debug.print("{d} experts of {d} by {d}, {d} rows\n", .{ count, wide, inner_n, r });
            try t.expectEqual(missing, refusal(g.s, &b, x, ids, by));
            try t.expectEqual(if (way == .few and !vectors) Way.plan else way, wayOf(dims(&b, x).?, apart, 10));
            // A limit that is no whole number leaves the vectors and the stream out.
            if (way == .few) try t.expectEqual(Way.plan, wayOf(dims(&b, x).?, apart, 9.5));
            if (way == .stream) try t.expectEqual(Way.sorted, wayOf(dims(&b, x).?, apart, 9.5));
            // Rows of another width, floats, picks of another type: not ours.
            try t.expectEqual(experts.Refusal.formats, refusal(g.s, &b, try g.zeros(&.{ r, wide + 64 }, .bfloat16), ids, by).?);
            try t.expectEqual(experts.Refusal.formats, refusal(g.s, &b, try g.zeros(&.{ r, wide }, .float32), ids, by).?);
            try t.expectEqual(experts.Refusal.formats, refusal(g.s, &b, x, try g.zeros(&.{ r, topk }, .int32), by).?);
        }
        const most = experts.max_rows + 1;
        try t.expectEqual(experts.Refusal.rows, refusal(g.s, &b, try g.zeros(&.{ most, wide }, .bfloat16), try g.zeros(&.{ most, topk }, .uint32), try g.zeros(&.{ most, topk }, .float32)).?);
        // A load whose texts Metal refused leaves every call to MLX.
        usable = false;
        try t.expectEqual(experts.Refusal.formats, refusal(g.s, &b, try g.zeros(&.{ 1, wide }, .bfloat16), try g.zeros(&.{ 1, topk }, .uint32), try g.zeros(&.{ 1, topk }, .float32)).?);
        usable = true;
        // Banks that do not belong together, and a base whose code 15 would be no finite exponent.
        var other = b;
        other.down = try blank(&g, count, wide, inner_n + 64);
        try t.expect(dims(&other, try g.zeros(&.{ 1, wide }, .bfloat16)) == null);
        other = b;
        other.gate_up.base = 240;
        try t.expectEqual(experts.Refusal.formats, refusal(g.s, &other, try g.zeros(&.{ 1, wide }, .bfloat16), try g.zeros(&.{ 1, topk }, .uint32), try g.zeros(&.{ 1, topk }, .float32)).?);
    }
}

test "hy41_tp lossless: a made-up bank lists every number that has no code, row by row" {
    var host = tk.Host.init(12);
    defer host.deinit();
    const m = try Made.init(&host, 3, 64, 256);
    var listed: usize = 0;
    for (m.numbers, 0..) |v, i| {
        const row = i / m.k;
        const exponent: i32 = v >> 7 & 0xff;
        if (exponent >= Made.base and exponent <= Made.base + 14) continue;
        try t.expect(listed >= m.offsets[row] and listed < m.offsets[row + 1]);
        try t.expectEqual(i % m.k, m.cols[listed]);
        try t.expectEqual(v, m.escapes[listed]);
        listed += 1;
    }
    try t.expectEqual(listed, m.offsets[3 * 64]);
    // The run of 70 in row 7 is there, and rows without any.
    try t.expect(m.offsets[8] - m.offsets[7] >= 70);
    var none: usize = 0;
    for (m.offsets[0 .. 3 * 64], m.offsets[1..]) |from, to| none += @intFromBool(from == to);
    try t.expect(none > 0);
}

test "hy41_tp gpu lossless: 1 to 8 rows from 12 bits give the BF16 numbers' products, outliers and all" {
    try tk.needNax();
    var host = tk.Host.init(12);
    defer host.deinit();
    const gate_up = try Made.init(&host, bank_size, 2 * outer, inner);
    const down = try Made.init(&host, bank_size, inner, outer);
    for ([_]usize{ 1, 3, 8 }) |rows| {
        var g = Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const r: c_int = @intCast(rows);
        const ids = try picks(&host, rows);
        const x = try host.normal(rows * inner, 1);
        const act = try host.normal(rows * topk * outer, 1);
        const gu = try gate_up.bank(&g);
        const dn = try down.bank(&g);
        const ids_array = try g.fromSlice(u32, ids, &.{ r, topk });
        const slots = try g.fromSlice(u32, ids, &.{r * topk});
        const got_act = try tk.words(&g, (try fewGateUp(&g, try tk.bf16Array(&g, x, &.{ r, inner }), &gu, ids_array, outer, clamp_at)) orelse return error.Declined);
        const got = try tk.words(&g, (try fewDown(&g, try tk.bf16Array(&g, act, &.{ r * topk, outer }), &dn, slots, inner)) orelse return error.Declined);

        const want_act = try host.alloc(f64, got_act.len);
        const want = try host.alloc(f64, got.len);
        const wide = try host.alloc(f64, inner);
        for (ids, 0..) |e, slot| {
            for (wide, x[slot / topk * inner ..][0..inner]) |*o, v| o.* = v;
            for (want_act[slot * outer ..][0..outer], 0..) |*o, i|
                o.* = silu(@min(gate_up.dot(e * 2 * outer + i, wide), clamp_at)) * std.math.clamp(gate_up.dot(e * 2 * outer + outer + i, wide), -clamp_at, clamp_at);
            for (wide[0..outer], act[slot * outer ..][0..outer]) |*o, v| o.* = v;
            for (want[slot * inner ..][0..inner], 0..) |*o, i| o.* = down.dot(e * inner + i, wide[0..outer]);
        }
        // Gate and up round to BF16 before the activation. The down product is the sum itself: nearly every word is the nearest BF16 number.
        try t.expect(tk.distance(got_act, want_act) < 0.01);
        try t.expect(tk.distance(got, want) < 0.002);
        try t.expect(misses(got, want) * 100 < got.len);

        // Without the lines behind the loop a row with outliers is wrong.
        const own = few_kernel;
        defer few_kernel = own;
        few_kernel = try host.faulty(&own, "j < end; j += 32", "j < 0; j += 32");
        const bad = try tk.words(&g, (try fewDown(&g, try tk.bf16Array(&g, act, &.{ r * topk, outer }), &dn, slots, inner)) orelse return error.Declined);
        try t.expect(misses(bad, want) * 100 > bad.len);
    }
}

test "hy41_tp gpu lossless: the round's plan from 12 bits gives the BF16 numbers' products, outliers and all" {
    try tk.needNax();
    var host = tk.Host.init(13);
    defer host.deinit();
    const gate_up = try Made.init(&host, bank_size, 2 * outer, inner);
    const down = try Made.init(&host, bank_size, inner, outer);
    for ([_]usize{ 2, 17, 40 }) |rows| {
        var g = Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const r: c_int = @intCast(rows);
        const ids = try picks(&host, rows);
        const x = try host.normal(rows * inner, 1);
        const act = try host.normal(rows * topk * outer, 1);
        const gu = try gate_up.bank(&g);
        const dn = try down.bank(&g);
        const ids_array = try g.fromSlice(u32, ids, &.{ r, topk });
        const by = try plan(&g, ids_array, bank_size);
        const x_array = try tk.bf16Array(&g, x, &.{ r, inner });
        const act_array = try tk.bf16Array(&g, act, &.{ r * topk, outer });
        const got_act = try tk.words(&g, try product(&g, x_array, &gu, ids_array, by, outer, true, clamp_at));
        const got = try tk.words(&g, try product(&g, act_array, &dn, ids_array, by, inner, false, clamp_at));
        const both = try tk.words(&g, try passes(&g, x_array, &gu, &dn, ids_array, by, outer, clamp_at));
        // Gate and up split over two SIMD groups are the words of both tiles in one, and no word hangs on how long the plan's passes are.
        try t.expectEqualSlices(u16, got_act, try tk.words(&g, try byPlan(&g, &tile_kernel, 1, x_array, &gu, ids_array, by, outer, true, clamp_at)));
        const short = try experts.plan(&g, ids_array, r, bank_size);
        try t.expectEqualSlices(u16, got_act, try tk.words(&g, try product(&g, x_array, &gu, ids_array, short, outer, true, clamp_at)));
        try t.expectEqualSlices(u16, got, try tk.words(&g, try product(&g, act_array, &dn, ids_array, short, inner, false, clamp_at)));

        const want_act = try host.alloc(f64, got_act.len);
        const want = try host.alloc(f64, got.len);
        const want_both = try host.alloc(f64, got.len);
        const wide = try host.alloc(f64, inner);
        for (ids, 0..) |e, slot| {
            for (wide, x[slot / topk * inner ..][0..inner]) |*o, v| o.* = v;
            for (want_act[slot * outer ..][0..outer], 0..) |*o, i|
                o.* = silu(@min(gate_up.dot(e * 2 * outer + i, wide), clamp_at)) * std.math.clamp(gate_up.dot(e * 2 * outer + outer + i, wide), -clamp_at, clamp_at);
            for (wide[0..outer], act[slot * outer ..][0..outer]) |*o, v| o.* = v;
            for (want[slot * inner ..][0..inner], 0..) |*o, i| o.* = down.dot(e * inner + i, wide[0..outer]);
            for (wide[0..outer], got_act[slot * outer ..][0..outer]) |*o, v| o.* = spec.fromBf16(v);
            for (want_both[slot * inner ..][0..inner], 0..) |*o, i| o.* = down.dot(e * inner + i, wide[0..outer]);
        }
        try t.expect(tk.distance(got_act, want_act) < 0.002);
        try t.expect(tk.distance(got, want) < 0.002);
        try t.expect(misses(got, want) * 100 < got.len);
        // The second product reads the first one's BF16 words.
        try t.expect(misses(both, want_both) * 100 < both.len);

        // Without the cursor a row with outliers is wrong.
        const own = tile_kernel;
        defer tile_kernel = own;
        tile_kernel = try host.faulty(&own, "while (at[t] < end[t] && ", "while (at[t] > end[t] && ");
        const bad = try tk.words(&g, try product(&g, act_array, &dn, ids_array, by, inner, false, clamp_at));
        try t.expect(misses(bad, want) * 100 > bad.len);
        // Gate and up: without the cursor, and with the gate's sums where the up sums cross, the words are wrong.
        const whole = split_kernel;
        defer split_kernel = whole;
        // A name of its own: two texts under one name could be taken for the same kernel.
        var crossed = whole;
        crossed.name = "hy41tp_expert12_split_crossed";
        for ([_]l.Kernel{ try host.faulty(&whole, "while (at < end && ", "while (at > end && "), try host.faulty(&crossed, "if (sg == 1) for", "if (sg == 0) for") }) |fault| {
            split_kernel = fault;
            const off = try tk.words(&g, try product(&g, x_array, &gu, ids_array, by, outer, true, clamp_at));
            try t.expect(!std.mem.eql(u16, off, got_act));
        }
    }
}

test "hy41_tp gpu lossless: a prompt's sorted tiles from 12 bits give the BF16 numbers' products, outliers and all" {
    try tk.needNax();
    var host = tk.Host.init(14);
    defer host.deinit();
    const gate_up = try Made.init(&host, bank_size, 2 * outer, inner);
    const down = try Made.init(&host, bank_size, inner, outer);
    // 80 slots an expert: a tile of 64 and one of 16, which three of the four SIMD groups sit out.
    const rows = 100;
    var g = Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const ids = try picks(&host, rows);
    const by_expert = try host.alloc(u32, ids.len);
    const from_row = try host.alloc(u32, ids.len);
    var count: usize = 0;
    for (0..bank_size) |e| for (ids, 0..) |id, slot| if (id == e) {
        by_expert[count] = id;
        from_row[count] = @intCast(slot / topk);
        count += 1;
    };
    const x = try host.normal(rows * inner, 1);
    const act = try host.normal(ids.len * outer, 1);
    const gu = try gate_up.bank(&g);
    const dn = try down.bank(&g);
    const m: c_int = @intCast(ids.len);
    const sorted_ids = try g.fromSlice(u32, by_expert, &.{m});
    const act_array = try tk.bf16Array(&g, act, &.{ m, 1, outer });
    const got_act = try tk.words(&g, try sorted(&g, try tk.bf16Array(&g, x, &.{ rows, 1, inner }), &gu, sorted_ids, try g.fromSlice(u32, from_row, &.{m}), outer, clamp_at));
    const got = try tk.words(&g, try sorted(&g, act_array, &dn, sorted_ids, null, inner, clamp_at));

    const want_act = try host.alloc(f64, got_act.len);
    const want = try host.alloc(f64, got.len);
    const wide = try host.alloc(f64, inner);
    for (by_expert, from_row, 0..) |e, row, slot| {
        for (wide, x[row * inner ..][0..inner]) |*o, v| o.* = v;
        for (want_act[slot * outer ..][0..outer], 0..) |*o, i|
            o.* = silu(@min(gate_up.dot(e * 2 * outer + i, wide), clamp_at)) * std.math.clamp(gate_up.dot(e * 2 * outer + outer + i, wide), -clamp_at, clamp_at);
        for (wide[0..outer], act[slot * outer ..][0..outer]) |*o, v| o.* = v;
        for (want[slot * inner ..][0..inner], 0..) |*o, i| o.* = down.dot(e * inner + i, wide[0..outer]);
    }
    try t.expect(tk.distance(got_act, want_act) < 0.002);
    try t.expect(tk.distance(got, want) < 0.002);
    try t.expect(misses(got, want) * 100 < got.len);

    // Without the cursor's write a row with outliers is wrong.
    const own = sorted_kernel;
    defer sorted_kernel = own;
    sorted_kernel = try host.faulty(&own, "if (col / 4 / PART == int(sg)) to[col]", "if (col / 4 / PART > 64) to[col]");
    const bad = try tk.words(&g, try sorted(&g, act_array, &dn, sorted_ids, null, inner, clamp_at));
    try t.expect(misses(bad, want) * 100 > bad.len);
}

test "hy41_tp lossless: a prompt through the last merged tail takes the stream's frame, with a whole limit" {
    try t.expectEqual(8703, longest_pass);
    for ([_]struct { c_int, bool }{
        .{ 383, false }, .{ 385, true },  .{ 895, true },   .{ 2048, true }, .{ 4096, true },
        .{ 4127, true }, .{ 4128, true }, .{ 4200, true },  .{ 4528, true }, .{ 4607, true },
        .{ 8192, true }, .{ 8703, true }, .{ 8704, false },
    }) |c| {
        try t.expectEqual(c[1], streams(16 * c[0], 512, 1536, 768, 10));
        try t.expectEqual(c[1], streams(16 * c[0], 512, 768, 1536, 10));
    }
    // A wide call still needs the two products to fit, and a whole limit.
    try t.expect(!streams(topk * longest_pass, 512, 1536, 768, 9.5));
    try t.expect(!streams(topk * longest_pass, 512, 1600, 768, 10));
    try t.expect(!streams(topk * longest_pass, 512, 1536, 760, 10));
    try t.expect(!streams(topk * 4200, 256, 1536, 768, 10));
    try t.expect(!streams(16 * 2048, 512, 1536, 768, 9.5) and !streams(16 * 2048, 512, 1536, 768, 0) and !streams(16 * 2048, 512, 1600, 768, 10) and !streams(16 * 2048, 512, 1536, 760, 10));
}

test "hy41_tp gpu lossless: a prompt's tiles in the stream's frame from 12 bits give the BF16 numbers' products, outliers and all" {
    try tk.needNax();
    var host = tk.Host.init(15);
    defer host.deinit();
    const gate_up = try Made.init(&host, bank_size, 2 * outer, inner);
    const down = try Made.init(&host, bank_size, inner, outer);
    // About 120 slots an expert: a tile of 96 and a short one, whose last rows no thread multiplies.
    const rows = 150;
    try t.expect(streams(rows * topk, bank_size, inner, outer, clamp_at) and streams(rows * topk, bank_size, outer, inner, clamp_at));
    var g = Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const ids = try picks(&host, rows);
    const by_expert = try host.alloc(u32, ids.len);
    const from_row = try host.alloc(u32, ids.len);
    var count: usize = 0;
    for (0..bank_size) |e| for (ids, 0..) |id, slot| if (id == e) {
        by_expert[count] = id;
        from_row[count] = @intCast(slot / topk);
        count += 1;
    };
    const x = try host.normal(rows * inner, 1);
    const act = try host.normal(ids.len * outer, 1);
    const gu = try gate_up.bank(&g);
    const dn = try down.bank(&g);
    const m: c_int = @intCast(ids.len);
    const sorted_ids = try g.fromSlice(u32, by_expert, &.{m});
    const act_array = try tk.bf16Array(&g, act, &.{ m, 1, outer });
    const x_array = try tk.bf16Array(&g, x, &.{ rows, 1, inner });
    const rmap = try g.fromSlice(u32, from_row, &.{m});
    // 120 slots an expert take the loader's lanes; the other form is asked for by name below.
    try t.expect(lanesAt(m, bank_size) and !lanesAt(16 * 640, 512) and lanesAt(16 * 768, 512));
    const got_act = try tk.words(&g, try prompt(&g, .stream, x_array, &gu, sorted_ids, rmap, outer, clamp_at));
    const got = try tk.words(&g, try prompt(&g, .stream, act_array, &dn, sorted_ids, null, inner, clamp_at));

    const want_act = try host.alloc(f64, got_act.len);
    const want = try host.alloc(f64, got.len);
    const wide = try host.alloc(f64, inner);
    for (by_expert, from_row, 0..) |e, row, slot| {
        for (wide, x[row * inner ..][0..inner]) |*o, v| o.* = v;
        for (want_act[slot * outer ..][0..outer], 0..) |*o, i|
            o.* = silu(@min(gate_up.dot(e * 2 * outer + i, wide), clamp_at)) * std.math.clamp(gate_up.dot(e * 2 * outer + outer + i, wide), -clamp_at, clamp_at);
        for (wide[0..outer], act[slot * outer ..][0..outer]) |*o, v| o.* = v;
        for (want[slot * inner ..][0..inner], 0..) |*o, i| o.* = down.dot(e * inner + i, wide[0..outer]);
    }
    // Gate and up round to BF16 before the table's activation. The down product is the sum itself.
    try t.expect(tk.distance(got_act, want_act) < 0.01);
    try t.expect(tk.distance(got, want) < 0.002);
    try t.expect(misses(got, want) * 100 < got.len);
    // The down product has the words of the sorted tiles, each one: the same sums in the same order.
    try t.expectEqualSlices(u16, try tk.words(&g, try sorted(&g, act_array, &dn, sorted_ids, null, inner, clamp_at)), got);
    // The loader's other form gives the same words in both products.
    try t.expectEqualSlices(u16, got_act, try tk.words(&g, try streamedBy(&g, x_array, &gu, sorted_ids, rmap, outer, clamp_at, false)));
    try t.expectEqualSlices(u16, got, try tk.words(&g, try streamedBy(&g, act_array, &dn, sorted_ids, null, inner, clamp_at, false)));

    // Without the list's write a row with outliers is wrong.
    const own = stream_kernel;
    defer stream_kernel = own;
    stream_kernel.handle = null;
    stream_kernel.name = "hy41tp_expert12_stream_fault";
    const write = "if (j >= 0) dst[j] = escapes[at];";
    try t.expectEqual(1, std.mem.count(u8, own.header, write));
    const cut = std.mem.indexOf(u8, own.header, write).?;
    stream_kernel.header = try std.fmt.allocPrintSentinel(host.arena.allocator(), "{s}if (j >= 4096) dst[j] = escapes[at];{s}", .{ own.header[0..cut], own.header[cut + write.len ..] }, 0);
    for ([_]bool{ true, false }) |lanes| {
        const bad = try tk.words(&g, try streamedBy(&g, act_array, &dn, sorted_ids, null, inner, clamp_at, lanes));
        try t.expect(misses(bad, want) * 100 > bad.len);
    }
}

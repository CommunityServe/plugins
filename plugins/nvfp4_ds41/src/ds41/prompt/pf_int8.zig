//! `NVFP4_DS41_PF_INT8` (default 0), NOT LOSSLESS: a resident wide prompt pass's dense trunk projections on int8
//! tensor ops.
//!   Level 3: `wq_b` and `wo_b`, on w8a8's GEMM (`sdk/blocks/dit/w8a8.zig`). The input and the weight are rotated along
//!            K by the same signed 256-point Hadamard transform, one block at a time (exact in real arithmetic; it
//!            spreads outliers). Each side gets one f32 scale a row over int8 values, and the int32 sums are scaled once.
//!   Level 4: level 3, and the shared expert's gate/up and down and the fused wq_a+wkv, on the same GEMM.
//!   Level 5: level 4's five sites on conforming HINT8-RF, `I8-H256-RF` (TurboNAX docs/formats/hint8.md):
//!            each weight made at load from its MXFP8 rows by the standard's exact retrofit (H256 rotation, one f32
//!            scale a row over all of K, plain rounding; TurboNAX `convertLinear`, `hint8Of`), or read as stored from a
//!            pack that holds those bytes (src/hint8_marker.zig, `Stored`); the activations by the standard's quantizer
//!            in their producers' epilogues (hint8_epi.zig; wo_b's by a separate `quantizeI8` pass), on TurboNAX's
//!            `gemmI8` (the exact int32 sum over K, one multiply by each side's scale). `precision=lossy` picks it, and a
//!            pack that stores it serves it by default with its bf16 head (`levelOf`, `head8Of`).
//! A single-Mac (M5 Ultra 512 GB) feature.
//!
//! One owner decides which linears run int8 and how: `Plan.of`, a pure function of the level, the wide layers and the
//! load's facts. The bill (`residentBytes`, `transientBytes`) and the builder (`trunkLoad`) both call it. The builder makes the plan's weights once at load into the model's `Table` ((layer, slot) entries, freed
//! with the model). A forward call takes int8 only by finding its entry there; a missing entry is the exact path.
//! Nothing makes a weight after load. The plan's layers are the CED encoder's (`cedSplit`): the decoder layers run
//! exact even on a wide call (`CED=0`, every row's logits, a perplexity window). A pair, a tensor split, streamed
//! weights, no NAX or a CPU stream leave the plan inert, with a load line naming the reason. The mxfp8 weights stay
//! for decode and the narrow calls.

const std = @import("std");
const env = @import("../../env.zig");
const lev = @import("../levers.zig");
const log = @import("mlx_serve").log;
const mlx = @import("mlx_serve").mlx;
const device = @import("mlx_serve").mlx_device;
const dsv41 = @import("../deepseek_v41.zig");
const w8a8 = @import("mlx_serve").blocks.dit.w8a8;
const tnx = @import("turbonax");
const Config = @import("../config.zig").Config;
const marker = @import("../../hint8_marker.zig");
const resident = @import("mlx_serve").weights.resident;
const weights_load = @import("mlx_serve").weights.load;

const A = mlx.mlx_array;

/// The switch's value as the environment and the precision set it (no pack's default: `levelOf`).
pub fn level() u32 {
    return lev.int(.PF_INT8, u32, 0);
}

/// The level a load of config `c` runs, read by the bill and once by the load (`Table.plan`); call sites read the
/// table. A pack that stores level 5's trunk (`dsv41_hint8_trunk`, src/hint8_marker.zig) runs level 5 unless the
/// environment chooses the level (`PF_INT8` itself, `NVFP4_DS41_PRECISION` or the prefill stack's switch: `lev.chosen`).
pub fn levelOf(c: anytype) u32 {
    return markerLevel(c) orelse level();
}

/// The level the pack's marker chooses for a load of config `c`: level 5 where the pack stores its trunk and the
/// environment chooses no level (`lev.chosen`); null where the pack chooses nothing. The load's settings line names it.
pub fn markerLevel(c: anytype) ?u32 {
    if (storesHint8(c) and !lev.chosen(.PF_INT8)) return HINT8_LEVEL;
    return null;
}

/// Whether the load of config `c` requantizes the LM head to 8 bits (`HEAD8`, the load's `head_8bit`). A pack that stores
/// level 5's trunk serves the composition its KLD passed, level 5 and the pack's bf16 head, unless the environment
/// chooses (`HEAD8` itself, `NVFP4_DS41_PRECISION` or the decode stack's switch: `lev.chosen`); every other pack the
/// lever's default (`dsv41.head8Wanted`).
pub fn head8Of(c: anytype) bool {
    if (storesHint8(c) and !lev.chosen(.HEAD8)) return false;
    return dsv41.head8Wanted();
}

/// Whether config `c` is a pack that stores level 5's trunk.
pub fn storesHint8(c: anytype) bool {
    const T = @TypeOf(c.*);
    if (comptime !@hasField(T, "dsv41_hint8_trunk")) return false;
    return c.dsv41_hint8_trunk;
}

/// The level whose sites run on conforming HINT8-RF: level 4's five.
pub const HINT8_LEVEL: u32 = 5;

/// Level 5's format name. Every trunk K is a multiple of 256, so the rotation is H256.
pub const FORMAT_NAME = marker.format;

/// TurboNAX's `I8-H<h>-RF` format at reduction depth `k` (null: no HINT8 form at `k`).
pub fn formatAt(k: usize) ?tnx.w8a8_block_f64.Format {
    return tnx.hint8_convert.linearFormat(k, .row);
}

/// The linears a level can take, one table column each.
pub const Slot = enum(u3) { wq_b, wo_b, q_kv, shared_gu, shared_down };
pub const N_SLOTS = std.enums.values(Slot).len;

/// The slots' names, in the engagement lines.
pub fn slotName(s: Slot) []const u8 {
    return marker.sites[@intFromEnum(s)];
}

comptime {
    // The marker's sites and keys are the slots', in order (src/hint8_marker.zig).
    if (marker.sites.len != N_SLOTS or marker.slot_keys.len != N_SLOTS) @compileError("hint8_marker: one site and one key a slot");
    for (std.enums.values(Slot), marker.slot_keys) |s, k| if (!std.mem.eql(u8, @tagName(s), k)) @compileError("hint8_marker: slot_keys are Slot's tag names, in order");
}

/// What a load knows about where it runs. The bill sees the config and the device only (`factsOf`), so a pair or a
/// tensor split bills the plan's bytes and builds none: an overbill, never an underbill.
pub const Facts = struct {
    streamed: bool = false,
    pair: bool = false,
    tp: bool = false,
    nax: bool = true,
    gpu: bool = true,
    zero_mlx: bool = false,
};

/// Which linears run int8 and on what: the level's slots in layers `[0, layers)`; `layers` 0 (with `inert` naming
/// why, or the level off) builds and bills nothing. Levels 3 and 4 run the kit's w8a8, level 5 HINT8-RF (`hint8`).
pub const Plan = struct {
    level: u32 = 0,
    layers: usize = 0,
    inert: ?[]const u8 = null,

    /// The one decision. `wide`: the layers whose prompt calls are wide by design, the CED encoder's (`cedSplit`), or
    /// every layer where the config has no split.
    pub fn of(lv: u32, wide: usize, f: Facts) Plan {
        if (lv != 3 and lv != 4 and lv != HINT8_LEVEL) return .{};
        const why: ?[]const u8 = if (f.zero_mlx and lv != HINT8_LEVEL) "NVFP4_DS41_ZERO_MLX=1 does not support PF_INT8=3 or 4 (raw dit.w8a8); use NVFP4_DS41_PF_INT8=5 or 0" else if (f.pair) "single-Mac only (a two-Mac pair runs the exact path)" else if (f.tp) "a tensor split runs the exact path" else if (f.streamed) "streamed weights run the exact path" else if (!f.nax) "it needs NAX (the M5 matrix units)" else if (!f.gpu) "it needs a GPU stream" else null;
        return .{ .level = lv, .layers = if (why == null) wide else 0, .inert = why };
    }

    /// Whether the plan's weights are HINT8-RF (level 5) rather than the kit's w8a8.
    pub fn hint8(p: Plan) bool {
        return p.level == HINT8_LEVEL;
    }

    pub fn on(p: Plan) bool {
        return p.layers > 0;
    }

    pub fn takes(p: Plan, s: Slot) bool {
        if (!p.on()) return false;
        return switch (s) {
            .wq_b, .wo_b => true,
            .q_kv, .shared_gu, .shared_down => p.level == 4 or p.level == HINT8_LEVEL,
        };
    }

    /// The plan's int8 weights at the config's shapes: a byte a weight and an f32 scale a row (the kit's w8a8 and
    /// HINT8-RF alike).
    pub fn residentBytes(p: Plan, c: anytype) u64 {
        if (!p.on()) return 0;
        var b: u64 = 0;
        inline for (comptime std.enums.values(Slot)) |s| {
            if (p.takes(s)) {
                const nk = shape(c, s);
                b += weightBytes(nk[0], nk[1]);
            }
        }
        return p.layers * b;
    }

    /// The plan's per-row working set in a wide pass of `rows` rows (0 for a call no wider than `span`): each linear it
    /// takes adds its int8 input (K bytes a row and an f32 scale) and its bf16 output (2 N bytes a row) beside the
    /// exact path's arrays, which the pass's reserve does not hold (measured at 1M: +7.57 GB of MLX peak against the
    /// 2.57 GB of resident weights, at 38,656-row passes).
    pub fn transientBytes(p: Plan, c: anytype, rows: u64, span: u64) u64 {
        if (!p.on() or rows <= span) return 0;
        var per_row: u64 = 0;
        inline for (comptime std.enums.values(Slot)) |s| {
            if (p.takes(s)) {
                const nk = shape(c, s);
                per_row += nk[1] + 4 + 2 * nk[0];
            }
        }
        // Level 5: the next wide layer's wq_a+wkv codes, which the tail's hc epilogue writes and holds across the layer
        // boundary (hc_v2 `put`) beside this layer's.
        if (p.hint8()) per_row += shape(c, .q_kv)[1] + 4;
        return rows * per_row;
    }
};

/// Bytes of one `[n, k]` int8 weight with an f32 scale a row.
fn weightBytes(n: u64, k: u64) u64 {
    return n * (k + 4);
}

/// (N, K) of slot `s` at the config's shapes.
fn shape(c: anytype, s: Slot) [2]u64 {
    const h: u64 = c.hidden_size;
    const ql: u64 = c.dsv4_q_lora_rank;
    const qn: u64 = @as(u64, c.num_attention_heads) * c.head_dim;
    const on: u64 = @as(u64, c.dsv4_o_groups) * c.dsv4_o_lora_rank;
    const si: u64 = c.moe_intermediate_size;
    return switch (s) {
        .wq_b => .{ qn, ql },
        .wo_b => .{ h, on },
        .q_kv => .{ ql + c.head_dim, h },
        .shared_gu => .{ 2 * si, h },
        .shared_down => .{ h, si },
    };
}

/// The facts the bill can see: the config's streamed bank and the device. A pair or a tensor split is not in them.
pub fn factsOf(c: anytype) Facts {
    const T = @TypeOf(c.*);
    var f: Facts = .{ .nax = device.naxAvailable(), .zero_mlx = @import("mlx_serve").zeroMlxEnabled() };
    if (comptime @hasField(T, "dsv41_streamed")) f.streamed = c.dsv41_streamed;
    if (comptime @hasField(T, "plugin")) if (c.plugin) |b| {
        f.streamed = f.streamed or b.parsed.caps.streamed_weights;
    };
    return f;
}

/// The layers the plan covers for plugin config `c`: the CED encoder's, or every layer without a split.
pub fn wideLayers(c: *const Config) usize {
    return dsv41.cedSplit(c) orelse c.num_hidden_layers;
}

/// The resident bill of the level's int8 weights (`plugin.residentBytes`), from the same plan the load builds.
pub fn residentBytes(c: *const Config) u64 {
    return Plan.of(levelOf(c), wideLayers(c), factsOf(c)).residentBytes(c);
}

/// The level's per-row working set in a wide pass (`dsv41.prefillBytes`), from the same plan; 0 where it is inert.
pub fn transientBytes(c: anytype, rows: u64, span: u64) u64 {
    return Plan.of(levelOf(c), 1, factsOf(c)).transientBytes(c, rows, span);
}

/// The fewest rows an int8 call takes: a wide pass's (the replay's 128 rows and decode stay on the mxfp8 weight).
pub const TRUNK_ROWS: usize = 1024;

/// Int8 weights alive in this process (every table's; a test's proof that nothing is built after load or left after
/// a model goes).
pub var live: std.atomic.Value(u32) = .init(0);
var trunk_logged: std.atomic.Value(bool) = .init(false);
/// Int8 calls served (a test's proof it engaged).
pub var trunk_calls: std.atomic.Value(u32) = .init(0);
/// The GEMM test's planted bug: the input's rows a row late.
pub var trunk_plant = false;
/// The bill test's planted bug: the builder takes one layer past the plan.
pub var plan_plant = false;

/// An activation's HINT8-RF codes `q` int8 `[L, K]` and row scales `s` f32 `[L]`, as a producer's epilogue wrote them
/// (hint8_epi.zig); handles the producer's scope owns.
pub const Codes = struct { q: A, s: A };

/// Level 5 calls served from a producer's codes, and from a separate `quantizeI8` pass.
pub var ready_calls: std.atomic.Value(u32) = .init(0);
pub var pass_calls: std.atomic.Value(u32) = .init(0);
/// Level 5 calls by the pass at a site a producer's epilogue serves (`byEpilogue`): off the served route.
pub var stray_pass_calls: std.atomic.Value(u32) = .init(0);

/// Whether slot `s`'s input comes from its producer's epilogue on the served route (hc_v2_fin for wq_a+wkv and shared
/// gate+up, rms_rows for wq_b, the shared SwiGLU for shared down); wo_b's producer (wo_a, MLX's matmul) writes no
/// codes until it is rewritten, so wo_b takes the separate pass.
pub fn byEpilogue(s: Slot) bool {
    return s != .wo_b;
}
var pass_logged: [N_SLOTS]std.atomic.Value(bool) = @splat(.init(false));

/// The codes a producer offers the next int8 call of slot `s`, for the activation handle `x` it made (compared by
/// handle: the producer's scope keeps `x` alive while the offer stands, so no other array can share it).
const Offer = struct { x: ?*anyopaque = null, c: Codes = undefined };
threadlocal var offers: [N_SLOTS]Offer = @splat(.{});

/// A producer offers `c` (null: nothing) as slot `s`'s codes for its output `x`; the caller withdraws the offer
/// (`withdraw`) before its scope frees them.
pub fn offer(s: Slot, x: A, c: ?Codes) void {
    offers[@intFromEnum(s)] = if (c) |v| .{ .x = x.ctx, .c = v } else .{};
}

pub fn withdraw(s: Slot) void {
    offers[@intFromEnum(s)] = .{};
}

fn offered(s: Slot, x: A) ?Codes {
    const o = offers[@intFromEnum(s)];
    return if (o.x != null and o.x == x.ctx) o.c else null;
}

/// Whether the producer of slot `s`'s input in layer `ly` should write codes: the model's table holds a HINT8-RF weight
/// there, the table is not held (`Table.held`: no call takes it, so no producer writes codes) and the call is wide
/// (`rows` at least `TRUNK_ROWS`).
pub fn wants(m: *const dsv41.Dsv41Model, ly: *const dsv41.Layer, s: Slot, rows: usize) bool {
    if (rows < TRUNK_ROWS or m.trunk8.w.len == 0 or m.trunk8.held or !m.trunk8.plan.hint8()) return false;
    const li = layerIndex(m, ly) orelse return false;
    const w = m.trunk8.get(li, s) orelse return false;
    return w.* == .hint8;
}

/// A conforming HINT8-RF weight `[n, k]`: codes `q` int8 `[n, k]` and f32 scales `s` `[n]`, TurboNAX's layouts.
pub const Hint8 = struct {
    q: A,
    s: A,
    n: c_int,
    k: c_int,

    pub fn deinit(h: *Hint8) void {
        _ = mlx.mlx_array_free(h.q);
        _ = mlx.mlx_array_free(h.s);
    }
};

/// One table entry: the kit's w8a8 weight (levels 3 and 4) or a HINT8-RF weight (level 5).
pub const Weight = union(enum) {
    kit: w8a8.Weight,
    hint8: Hint8,

    pub fn deinit(w: *Weight) void {
        switch (w.*) {
            .kit => |*k| k.deinit(),
            .hint8 => |*h| h.deinit(),
        }
    }

    pub fn bytes(w: *const Weight) u64 {
        return switch (w.*) {
            .kit => |k| weightBytes(@intCast(k.n), @intCast(k.k)),
            .hint8 => |h| weightBytes(@intCast(h.n), @intCast(h.k)),
        };
    }
};

/// A model's int8 weights, `[layer][slot]`, made once at load from its plan (`trunkLoad`); freed with the model.
pub const Table = struct {
    plan: Plan = .{},
    w: []?Weight = &.{},
    /// The weights stay built and billed, and no call takes them: every call runs the exact path (`trunk`). A runtime
    /// switch for an in-process A/B of one load, the KLD test's native arm (`src/kld_test.zig`); a served load never
    /// sets it. What is built stays the plan's alone.
    held: bool = false,

    pub fn get(t: *const Table, li: usize, s: Slot) ?*const Weight {
        const i = li * N_SLOTS + @intFromEnum(s);
        if (i >= t.w.len) return null;
        return if (t.w[i]) |*w| w else null;
    }

    pub fn count(t: *const Table) usize {
        var n: usize = 0;
        for (t.w) |w| n += @intFromBool(w != null);
        return n;
    }

    /// The HINT8-RF weights whose input a producer's epilogue writes (`byEpilogue`): each wide pass takes each of
    /// them from codes (`ready_calls`).
    pub fn epilogueCount(t: *const Table) usize {
        var n: usize = 0;
        for (t.w, 0..) |w, i| if (w) |x| {
            n += @intFromBool(x == .hint8 and byEpilogue(@enumFromInt(i % N_SLOTS)));
        };
        return n;
    }

    pub fn bytes(t: *const Table) u64 {
        var b: u64 = 0;
        for (t.w) |*w| if (w.*) |*x| {
            b += x.bytes();
        };
        return b;
    }

    pub fn deinit(t: *Table, gpa: std.mem.Allocator) void {
        for (t.w) |*w| if (w.*) |*x| {
            x.deinit();
            _ = live.fetchSub(1, .monotonic);
        };
        if (t.w.len > 0) gpa.free(t.w);
        t.* = .{};
    }
};

/// The load's facts for model `m`.
fn loadFacts(m: *const dsv41.Dsv41Model) Facts {
    return .{
        .streamed = m.cfg.dsv41_streamed or m.streamed_experts or m.streamed != null,
        .pair = m.pair != null,
        .tp = m.tp != null,
        .nax = device.naxAvailable(),
        .gpu = mlx.streamIsGpu(m.s),
        .zero_mlx = @import("mlx_serve").zeroMlxEnabled(),
    };
}

/// The linear of slot `s` in layer `ly`, where the layer has it.
pub fn slotLin(ly: *const dsv41.Layer, s: Slot) ?*const dsv41.Lin {
    return switch (s) {
        .wq_b => &ly.wq_b,
        .wo_b => &ly.wo_b,
        .q_kv => if (ly.q_kv) |*v| v else null,
        .shared_gu => if (ly.shared_gu) |*v| v else null,
        .shared_down => &ly.shared[2],
    };
}

/// Whether linear `l` can run int8: an mxfp8 weight with no biases, resident.
fn serves(l: *const dsv41.Lin) bool {
    return l.ext == null and l.s.ctx != null and l.b.ctx == null and l.qp.mode == .mxfp8;
}

/// The kit's int8 weight of linear `l` (levels 3 and 4) from its exact bf16 values (null where it cannot run int8).
/// The caller owns it.
pub fn weightOf(sc: *dsv41.Scope, l: *const dsv41.Lin) !?w8a8.Weight {
    if (@import("mlx_serve").zeroMlxEnabled()) {
        log.err("[dsv41] NVFP4_DS41_PF_INT8=3/4 (raw dit.w8a8) is unsupported under NVFP4_DS41_ZERO_MLX=1; use NVFP4_DS41_PF_INT8=5 or 0\n", .{});
        return error.Dsv41Int8UnsupportedZeroMlx;
    }
    if (!serves(l)) return null;
    var wt = try w8a8.Weight.fromDense(try l.dense(sc, .bfloat16), sc.s);
    errdefer wt.deinit();
    try dsv41.evalAll(&.{ wt.wq, wt.ws });
    return wt;
}

/// The HINT8-RF weight of linear `l` (level 5), made from its MXFP8 rows by the standard's retrofit (x = 2^(e - 127)
/// e4m3(b), exact, subnormals kept), H256 rotation and quantizer, a scale a row (TurboNAX `convertLinear`); null where
/// it cannot run int8. The caller owns it.
pub fn hint8Of(sc: *dsv41.Scope, l: *const dsv41.Lin) !?Hint8 {
    const nk = hint8Shape(l) orelse return null;
    var qw = try tnx.hint8_convert.convertLinear(l.w, l.s, null, 32, true, .row, sc.s);
    errdefer qw.deinit();
    try dsv41.evalAll(&.{ qw.q, qw.s });
    return .{ .q = qw.q, .s = qw.s, .n = nk[0], .k = nk[1] };
}

/// (N, K) of linear `l`'s HINT8-RF weight, where level 5 takes it: a resident mxfp8 weight of group 32 whose K has a
/// HINT8 form. `hint8Of` makes that weight; `Stored.take` reads it from a pack.
fn hint8Shape(l: *const dsv41.Lin) ?[2]c_int {
    if (!serves(l) or l.qp.group_size != 32) return null;
    const sh = mlx.getShape(l.w);
    if (sh.len != 2) return null;
    const k: usize = @as(usize, @intCast(sh[1])) * 4;
    if (formatAt(k) == null) return null;
    return .{ sh[0], @intCast(k) };
}

/// A pack's stored level-5 trunk (src/hint8_marker.zig): the side shard's tensors, read by the kit's weight reader in
/// place of the load's convert. The parse held the shard's header to the marker; the load holds its tensors to the
/// plan: a marker of other layers, a missing shard, a missing, extra or misshapen tensor, or stored bytes this build's
/// convert does not make (`check`) refuse the load by name.
pub const Stored = struct {
    /// The shard's tensors, each handle here until `take` hands it to the table.
    w: resident.Weights,

    pub const Error = error{ Dsv41Hint8StoredNoDir, Dsv41Hint8StoredLayers, Dsv41Hint8StoredOpen, Dsv41Hint8StoredTensor, Dsv41Hint8StoredNotThisConvert };

    fn refuse(comptime e: Error, comptime fmt: []const u8, args: anytype) Error {
        log.err("[dsv41] NVFP4_DS41_PF_INT8=5: the pack's stored HINT8 trunk (" ++ marker.file ++ "): " ++ fmt ++ "\n", args);
        return e;
    }

    /// The side shard of the pack in `dir`, whose marker names `marked` wide layers, for `plan`'s layers.
    pub fn open(gpa: std.mem.Allocator, dir: ?[]const u8, marked: u32, plan: Plan) !Stored {
        const d = dir orelse return refuse(error.Dsv41Hint8StoredNoDir, "the load names no pack directory", .{});
        if (marked != plan.layers) return refuse(error.Dsv41Hint8StoredLayers, "the marker names {d} wide layers, the plan {d}", .{ marked, plan.layers });
        const path = try std.fmt.allocPrintSentinel(gpa, "{s}/" ++ marker.file, .{d}, 0);
        defer gpa.free(path);
        const io = std.Io.Threaded.global_single_threaded.io();
        std.Io.Dir.accessAbsolute(io, path, .{}) catch return refuse(error.Dsv41Hint8StoredOpen, "{s} is missing", .{path});
        var st: Stored = .{ .w = resident.Weights.init(gpa) };
        errdefer st.w.deinit();
        const s = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(s);
        weights_load.loadSafetensorsFile(gpa, &st.w, path.ptr, s, .{ .nocache = true }) catch |e| {
            log.err("[dsv41] NVFP4_DS41_PF_INT8=5: the pack's stored HINT8 trunk ({s}) does not load: {t}\n", .{ path, e });
            return error.Dsv41Hint8StoredOpen;
        };
        return st;
    }

    /// Layer `li`'s slot `s` weight for linear `l`: its stored codes and scales, of `hint8Shape(l)`'s shape (null where
    /// level 5 does not take `l`; the shard must not hold it then, which `finish` checks).
    pub fn take(st: *Stored, li: usize, s: Slot, l: *const dsv41.Lin) !?Hint8 {
        const nk = hint8Shape(l) orelse return null;
        var kb: [2][96]u8 = undefined;
        const kq = try marker.key(&kb[0], li, @intFromEnum(s), "weight");
        const ks = try marker.key(&kb[1], li, @intFromEnum(s), "scales");
        const q = st.takeTensor(kq) orelse return refuse(error.Dsv41Hint8StoredTensor, "{s} is missing", .{kq});
        errdefer _ = mlx.mlx_array_free(q);
        const sv = st.takeTensor(ks) orelse return refuse(error.Dsv41Hint8StoredTensor, "{s} is missing", .{ks});
        errdefer _ = mlx.mlx_array_free(sv);
        const qs = mlx.getShape(q);
        const ss = mlx.getShape(sv);
        if (mlx.mlx_array_dtype(q) != .int8 or qs.len != 2 or qs[0] != nk[0] or qs[1] != nk[1])
            return refuse(error.Dsv41Hint8StoredTensor, "{s} is not int8 [{d}, {d}]", .{ kq, nk[0], nk[1] });
        if (mlx.mlx_array_dtype(sv) != .float32 or ss.len != 1 or ss[0] != nk[0])
            return refuse(error.Dsv41Hint8StoredTensor, "{s} is not float32 [{d}]", .{ ks, nk[0] });
        try dsv41.evalAll(&.{ q, sv });
        return .{ .q = q, .s = sv, .n = nk[0], .k = nk[1] };
    }

    /// After every take: no tensor left over (a shard holding a weight the plan does not take is another pack's).
    pub fn finish(st: *Stored) Error!void {
        var it = st.w.map.keyIterator();
        if (it.next()) |k| return refuse(error.Dsv41Hint8StoredTensor, "{s} is a tensor level 5 does not take ({d} left over)", .{ k.*, st.w.map.count() });
    }

    /// The table's first stored weight made again by this build's convert (`hint8Of`): the same bits, or the pack's
    /// bytes are not this build's.
    pub fn check(gpa: std.mem.Allocator, m: *const dsv41.Dsv41Model, t: *const Table) !void {
        for (t.w, 0..) |w, i| if (w) |x| if (x == .hint8) {
            const l = slotLin(&m.layers[i / N_SLOTS], @enumFromInt(i % N_SLOTS)).?;
            var sc = dsv41.Scope.init(gpa, m.s);
            defer sc.deinit();
            var h = (try hint8Of(&sc, l)).?;
            defer h.deinit();
            if (!try sameBits(&sc, h.q, x.hint8.q, .int8) or !try sameBits(&sc, h.s, x.hint8.s, .uint32))
                return refuse(error.Dsv41Hint8StoredNotThisConvert, "layer {d} {s}: the stored bytes differ from this build's convert ({s})", .{ i / N_SLOTS, slotName(@enumFromInt(i % N_SLOTS)), marker.convert });
            return;
        };
    }

    /// Tensor `k`, out of the map: the caller owns it.
    fn takeTensor(st: *Stored, k: []const u8) ?A {
        const kv = st.w.map.fetchRemove(k) orelse return null;
        st.w.allocator.free(kv.key);
        return kv.value;
    }

    pub fn deinit(st: *Stored) void {
        st.w.deinit();
    }
};

/// Every element of `a` and `b` bit for bit (viewed as `as`).
fn sameBits(sc: *dsv41.Scope, a: A, b: A, as: mlx.mlx_dtype) !bool {
    if (!std.mem.eql(c_int, mlx.getShape(a), mlx.getShape(b))) return false;
    var o = mlx.mlx_array_new();
    const eq = try sc.res(mlx.mlx_array_equal(&o, try sc.view(a, as), try sc.view(b, as), false, sc.s), &o);
    try mlx.check(mlx.mlx_array_eval(eq));
    var same = false;
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    return same;
}

/// At load: the plan's int8 weights into `m.trunk8`, so no prompt makes one: made from the MXFP8 rows, or at level 5 on
/// a pack that stores them (`dsv41_hint8_trunk`), read from the pack in `pack_dir` (`Stored`). Fails where it built
/// more than the bill holds (`residentBytes`), which only a planted builder can.
pub fn trunkLoad(gpa: std.mem.Allocator, m: *dsv41.Dsv41Model, pack_dir: ?[]const u8) !void {
    const plan = Plan.of(levelOf(&m.cfg), wideLayers(&m.cfg), loadFacts(m));
    if (plan.level == 0) return;
    if (plan.inert) |why| {
        m.trunk8 = .{ .plan = plan };
        return log.info("[dsv41] NVFP4_DS41_PF_INT8={d} inert: {s}\n", .{ plan.level, why });
    }
    const io = std.Io.Threaded.global_single_threaded.io();
    const t0 = std.Io.Timestamp.now(io, .boot);
    var stored: ?Stored = if (plan.hint8() and storesHint8(&m.cfg)) try Stored.open(gpa, pack_dir, m.cfg.dsv41_hint8_layers, plan) else null;
    defer if (stored) |*st| st.deinit();
    const layers = @min(plan.layers + @intFromBool(plan_plant), m.n_layers);
    var t: Table = .{ .plan = plan, .w = try gpa.alloc(?Weight, layers * N_SLOTS) };
    @memset(t.w, null);
    errdefer t.deinit(gpa);
    for (m.layers[0..layers], 0..) |*ly, li| inline for (comptime std.enums.values(Slot)) |s| {
        if (plan.takes(s)) if (slotLin(ly, s)) |l| {
            var sc = dsv41.Scope.init(gpa, m.s);
            defer sc.deinit();
            const w: ?Weight = if (plan.hint8())
                (if (if (stored) |*st| try st.take(li, s, l) else try hint8Of(&sc, l)) |h| .{ .hint8 = h } else null)
            else if (try weightOf(&sc, l)) |k| .{ .kit = k } else null;
            if (w) |x| {
                t.w[li * N_SLOTS + @intFromEnum(s)] = x;
                _ = live.fetchAdd(1, .monotonic);
            }
        };
    };
    if (stored) |*st| {
        try st.finish();
        try Stored.check(gpa, m, &t);
    }
    const billed = residentBytes(&m.cfg);
    if (t.bytes() > billed) {
        log.err("[dsv41] NVFP4_DS41_PF_INT8={d}: built {d} bytes of int8 weights, past the {d} the bill holds\n", .{ plan.level, t.bytes(), billed });
        return error.Dsv41Int8OverBill;
    }
    const ms = @as(f64, @floatFromInt(t0.untilNow(io, .boot).nanoseconds)) / 1e6;
    const ced: []const u8 = if (dsv41.cedEnabled()) "" else "; CED off: the decoder layers' wide calls run exact (not measured)";
    const by: []const u8 = if (storesHint8(&m.cfg) and !lev.chosen(.PF_INT8)) " by the pack's hint8_trunk marker (NVFP4_DS41_PF_INT8 or NVFP4_DS41_PRECISION chooses another)" else "";
    if (stored != null) {
        log.info("[dsv41] NVFP4_DS41_PF_INT8={d}{s} (HINT8 trunk, not lossless): {d} " ++ FORMAT_NAME ++ " weights read from the pack's " ++ marker.file ++ " ({d} wide layers, {d:.0} ms; no convert at load, one weight converted again: the same bytes); sites wq_a+wkv, wq_b, wo_b, shared gate+up, shared down; GEMM turbonax gemmI8, activations in the producers' epilogues (hc_v2_fin, rms_rows, the shared SwiGLU; turbonax rq.metal), wo_b's and any other producer path's by a separate quantizeI8 pass{s}\n", .{ plan.level, by, t.count(), plan.layers, ms, ced });
    } else if (plan.hint8()) {
        log.info("[dsv41] NVFP4_DS41_PF_INT8={d} (HINT8 trunk, not lossless): {d} " ++ FORMAT_NAME ++ " weights made at load from the MXFP8 rows ({d} wide layers, {d:.0} ms); sites wq_a+wkv, wq_b, wo_b, shared gate+up, shared down; weights turbonax convertLinear (MXFP8 retrofit, H256, plain rounding), GEMM turbonax gemmI8, activations in the producers' epilogues (hc_v2_fin, rms_rows, the shared SwiGLU; turbonax rq.metal), wo_b's and any other producer path's by a separate quantizeI8 pass{s}\n", .{ plan.level, t.count(), plan.layers, ms, ced });
    } else log.info("[dsv41] NVFP4_DS41_PF_INT8={d}: {d} int8 trunk weights made at load ({d} wide layers, {d:.0} ms){s}\n", .{ plan.level, t.count(), plan.layers, ms, ced });
    m.trunk8 = t;
}

/// `ly`'s index in `m.layers` when it is a trunk layer (the DSpark stage layers and a test's loose layer are not).
fn layerIndex(m: *const dsv41.Dsv41Model, ly: *const dsv41.Layer) ?usize {
    const base = @intFromPtr(m.layers.ptr);
    const p = @intFromPtr(ly);
    if (p < base or (p - base) % @sizeOf(dsv41.Layer) != 0) return null;
    const li = (p - base) / @sizeOf(dsv41.Layer);
    return if (li < m.n_layers) li else null;
}

/// Slot `s` of layer `ly` applied to `x` `[L, K]` on its int8 weight where the model's table holds one and the call
/// is a wide pass's; null (the caller's exact path) elsewhere. `name` for the engagement line.
pub fn trunk(sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, ly: *const dsv41.Layer, s: Slot, x: A, name: []const u8) !?A {
    if (m.trunk8.w.len == 0 or m.trunk8.held) return null;
    const li = layerIndex(m, ly) orelse return null;
    const w = m.trunk8.get(li, s) orelse return null;
    return switch (w.*) {
        .kit => |*k| apply(sc, m.trunk8.plan.level, k, x, m.act, name),
        .hint8 => |*h| if (offered(s, x)) |c| applyReady(sc, h, x, c, m.act, name) else blk: {
            const y = try applyHint8(sc, h, x, m.act, name);
            // wo_b's producer (wo_a, MLX's matmul) writes no codes until it is rewritten; any other site that takes the
            // pass is off the served route: counted, and said once.
            if (y != null and byEpilogue(s)) {
                _ = stray_pass_calls.fetchAdd(1, .monotonic);
                if (!pass_logged[@intFromEnum(s)].swap(true, .monotonic)) log.info("[dsv41] NVFP4_DS41_PF_INT8=5: {s} took a separate quantizeI8 pass (its producer offered no codes)\n", .{name});
            }
            break :blk y;
        },
    };
}

/// Slot `s` of layer `ly` applied directly to pre-quantized HINT8-RF codes `c` (`[L, K]` int8 + `[L]` f32) without
/// materializing a bf16 input buffer. Null where the table does not hold a HINT8-RF weight or shape does not fit.
pub fn trunkReady(sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, ly: *const dsv41.Layer, s: Slot, c: Codes, name: []const u8) !?A {
    if (m.trunk8.w.len == 0 or m.trunk8.held) return null;
    const li = layerIndex(m, ly) orelse return null;
    const w = m.trunk8.get(li, s) orelse return null;
    const h = switch (w.*) {
        .hint8 => |*hv| hv,
        .kit => return null,
    };
    const qs = mlx.getShape(c.q);
    if (qs.len != 2 or @as(usize, @intCast(qs[0])) < TRUNK_ROWS or qs[1] != h.k or mlx.getShape(c.s)[0] != qs[0]) return null;
    const L: usize = @intCast(qs[0]);
    const q = try planted(sc, c.q);
    const sv = if (!trunk_plant) c.s else try sc.concat(&.{ try sc.slice(c.s, 0, 1, L), try sc.slice(c.s, 0, 0, 1) }, 0);
    const y = try sc.keep(try tnx.gemmI8(q, sv, h.q, h.s, m.act, sc.s));
    engagedOnce(name, L);
    _ = ready_calls.fetchAdd(1, .monotonic);
    _ = trunk_calls.fetchAdd(1, .monotonic);
    return y;
}

/// HINT8-RF weight `w` applied to `x` `[L, K]` on TurboNAX's `gemmI8` over the codes `c` its producer wrote, where the
/// call is wide (`wideCall`) and `c` is `x`'s shape; null elsewhere. The tests' entry.
pub fn applyReady(sc: *dsv41.Scope, w: *const Hint8, x: A, c: Codes, out_dt: mlx.mlx_dtype, name: []const u8) !?A {
    if (!wideCall(x, w.k)) return null;
    const sh = mlx.getShape(x);
    const qs = mlx.getShape(c.q);
    if (qs.len != 2 or qs[0] != sh[0] or qs[1] != sh[1] or mlx.getShape(c.s)[0] != sh[0]) return null;
    const L: usize = @intCast(sh[0]);
    const q = try planted(sc, c.q);
    const s = if (!trunk_plant) c.s else try sc.concat(&.{ try sc.slice(c.s, 0, 1, L), try sc.slice(c.s, 0, 0, 1) }, 0);
    const y = try sc.keep(try tnx.gemmI8(q, s, w.q, w.s, out_dt, sc.s));
    engagedOnce(name, L);
    _ = ready_calls.fetchAdd(1, .monotonic);
    _ = trunk_calls.fetchAdd(1, .monotonic);
    return y;
}

fn engagedOnce(name: []const u8, L: usize) void {
    if (!trunk_logged.swap(true, .monotonic)) log.info(lev.line(.PF_INT8) ++ " (level {d}, HINT8, not lossless): trunk wq_a+wkv, wq_b, wo_b, shared gate+up, shared down on " ++ FORMAT_NAME ++ " (turbonax gemmI8); activations: wq_a+wkv and shared gate+up in hc_v2_fin's epilogue, wq_b in rms_rows' epilogue, shared down in the shared SwiGLU's row epilogue (turbonax rq.metal), wo_b by a separate quantizeI8 pass until wo_a's producer is rewritten, any other producer path a separate pass; first {s} over {d} rows\n", .{ HINT8_LEVEL, name, L });
}

/// Whether `x` is a wide call a `k`-deep int8 weight takes: `[L, k]` bf16, `TRUNK_ROWS` rows or more, `k` a multiple
/// of 256.
fn wideCall(x: A, k: c_int) bool {
    const sh = mlx.getShape(x);
    return sh.len == 2 and @as(usize, @intCast(sh[0])) >= TRUNK_ROWS and @rem(sh[1], 256) == 0 and mlx.mlx_array_dtype(x) == .bfloat16 and k == sh[1];
}

/// `x` as the GEMM reads it: itself, or under the planted bug its rows a row late.
fn planted(sc: *dsv41.Scope, x: A) !A {
    if (!trunk_plant) return x;
    const L: usize = @intCast(mlx.getShape(x)[0]);
    return sc.concat(&.{ try sc.slice(x, 0, 1, L), try sc.slice(x, 0, 0, 1) }, 0);
}

/// Weight `w` applied to `x` `[L, K]` on w8a8's int8 GEMM where the call is wide (`wideCall`); null elsewhere. The
/// tests' entry.
pub fn apply(sc: *dsv41.Scope, lv: u32, w: *const w8a8.Weight, x: A, out_dt: mlx.mlx_dtype, name: []const u8) !?A {
    if (@import("mlx_serve").zeroMlxEnabled()) {
        log.err("[dsv41] NVFP4_DS41_PF_INT8={d} (raw dit.w8a8) is unsupported under NVFP4_DS41_ZERO_MLX=1; use NVFP4_DS41_PF_INT8=5 or 0\n", .{lv});
        return error.Dsv41Int8UnsupportedZeroMlx;
    }
    if (!wideCall(x, w.k)) return null;
    const L: usize = @intCast(mlx.getShape(x)[0]);
    var x8 = try w8a8.quantize(try planted(sc, x), sc.s);
    defer x8.deinit();
    const y = try sc.keep(try w8a8.gemm(x8, w, out_dt, false, sc.s));
    if (!trunk_logged.swap(true, .monotonic)) log.info(lev.line(.PF_INT8) ++ " (level {d}, not lossless): trunk {s} on int8 (w8a8: rotated, a scale a row), first {s} over {d} rows\n", .{ lv, if (lv == 4) @as([]const u8, "wq_b, wo_b, the shared expert and wq_a+wkv") else "wq_b and wo_b", name, L });
    _ = trunk_calls.fetchAdd(1, .monotonic);
    return y;
}

/// `x` `[L, K]` (bf16 or f32) by the HINT8 standard's activation quantizer, RF: the H256 rotation, then
/// s = max(a / 127, 1e-20) over the whole rotated row and q = clamp(rint(v x (1 / s))) by the standard's divisions,
/// a scale a row `[L]` (TurboNAX `quantizeI8`, a pass of its own). The caller frees it.
pub fn quantizeAct(sc: *dsv41.Scope, x: A) !tnx.QuantI8 {
    const k: usize = @intCast(mlx.getShape(x)[1]);
    return tnx.quantizeI8(x, formatAt(k) orelse return error.Dsv41Hint8NoForm, .x, sc.s);
}

/// HINT8-RF weight `w` applied to `x` `[L, K]` on TurboNAX's `gemmI8` where the call is wide (`wideCall`); null
/// elsewhere. The tests' entry.
pub fn applyHint8(sc: *dsv41.Scope, w: *const Hint8, x: A, out_dt: mlx.mlx_dtype, name: []const u8) !?A {
    if (!wideCall(x, w.k)) return null;
    const L: usize = @intCast(mlx.getShape(x)[0]);
    var xq = try quantizeAct(sc, try planted(sc, x));
    defer xq.deinit();
    const y = try sc.keep(try tnx.gemmI8(xq.q, xq.s, w.q, w.s, out_dt, sc.s));
    engagedOnce(name, L);
    _ = pass_calls.fetchAdd(1, .monotonic);
    _ = trunk_calls.fetchAdd(1, .monotonic);
    return y;
}

// ── tests (pure: no GPU) ──

const TestCfg = struct {
    hidden_size: u32 = 5120,
    dsv4_q_lora_rank: u32 = 1280,
    num_attention_heads: u32 = 64,
    head_dim: u32 = 512,
    dsv4_o_groups: u32 = 8,
    dsv4_o_lora_rank: u32 = 1024,
    moe_intermediate_size: u32 = 2304,
};

test "dsv41 pf int8 plan: one decision for the bill and the builder; levels 3 and 4 take their slots in the wide layers; a pair (single-Mac only), a tensor split, streamed weights, no NAX and a CPU stream are inert and bill nothing" {
    const t = std.testing;
    const c = TestCfg{};
    try t.expect(!Plan.of(0, 20, .{}).on());
    try t.expect(!Plan.of(2, 20, .{}).on());
    try t.expect(!Plan.of(6, 20, .{}).on());
    const p3 = Plan.of(3, 20, .{});
    const p4 = Plan.of(4, 20, .{});
    try t.expect(p3.takes(.wq_b) and p3.takes(.wo_b) and !p3.takes(.q_kv) and !p3.takes(.shared_gu) and !p3.takes(.shared_down));
    try t.expect(p4.takes(.q_kv) and p4.takes(.shared_gu) and p4.takes(.shared_down));
    try t.expect(!p3.hint8() and !p4.hint8());
    // The release's 20 encoder layers: 1.68 GB and 2.57 GB; 85,256 and 120,852 bytes a row.
    try t.expectEqual(@as(u64, 1_680_752_640), p3.residentBytes(&c));
    try t.expectEqual(@as(u64, 2_572_963_840), p4.residentBytes(&c));
    try t.expectEqual(@as(u64, 38_656 * 85_256), p3.transientBytes(&c, 38_656, 256));
    try t.expectEqual(@as(u64, 38_656 * 120_852), p4.transientBytes(&c, 38_656, 256));
    try t.expectEqual(@as(u64, 0), p4.transientBytes(&c, 256, 256));
    for ([_]Facts{ .{ .pair = true }, .{ .tp = true }, .{ .streamed = true }, .{ .nax = false }, .{ .gpu = false } }) |f| {
        const p = Plan.of(4, 20, f);
        try t.expect(!p.on() and p.inert != null);
        try t.expectEqual(@as(u64, 0), p.residentBytes(&c));
        try t.expectEqual(@as(u64, 0), p.transientBytes(&c, 38_656, 256));
    }
    try t.expect(std.mem.indexOf(u8, Plan.of(4, 20, .{ .pair = true }).inert.?, "single-Mac only") != null);
}

test "dsv41 pf int8 plan: level 5 takes level 4's five slots on HINT8-RF, bills level 4's weights and its working set plus the held next-layer codes; a pair, a tensor split, streamed weights, no NAX and a CPU stream are inert and bill nothing" {
    const t = std.testing;
    const c = TestCfg{};
    const p = Plan.of(HINT8_LEVEL, 20, .{});
    try t.expect(p.on() and p.inert == null and p.hint8());
    try t.expectEqual(@as(usize, 20), p.layers);
    inline for (comptime std.enums.values(Slot)) |s| try t.expect(p.takes(s));
    // The bill, by hand at the release's shapes: N x K codes and an f32 a row.
    //   q_kv [1792, 5120], wq_b [32768, 1280], wo_b [5120, 8192], shared gate+up [4608, 5120], shared down [5120, 2304]
    const nk = [_][2]u64{ .{ 1792, 5120 }, .{ 32768, 1280 }, .{ 5120, 8192 }, .{ 4608, 5120 }, .{ 5120, 2304 } };
    var codes: u64 = 0;
    var rows: u64 = 0;
    var act_k: u64 = 0;
    var out_n: u64 = 0;
    for (nk) |x| {
        codes += x[0] * x[1];
        rows += x[0];
        act_k += x[1];
        out_n += x[0];
    }
    try t.expectEqual(20 * (codes + 4 * rows), p.residentBytes(&c));
    try t.expectEqual(@as(u64, 2_572_963_840), p.residentBytes(&c));
    // Each site's codes, scale and bf16 output, and the next layer's wq_a+wkv codes held across the boundary.
    try t.expectEqual(@as(u64, 38_656) * (act_k + 4 * 5 + 2 * out_n + 5120 + 4), p.transientBytes(&c, 38_656, 256));
    try t.expectEqual(@as(u64, 0), p.transientBytes(&c, 1000, 1024));
    for ([_]Facts{ .{ .pair = true }, .{ .tp = true }, .{ .streamed = true }, .{ .nax = false }, .{ .gpu = false } }) |f| {
        const q = Plan.of(HINT8_LEVEL, 20, f);
        try t.expect(!q.on() and q.inert != null);
        try t.expectEqual(@as(u64, 0), q.residentBytes(&c));
        try t.expectEqual(@as(u64, 0), q.transientBytes(&c, 38_656, 256));
    }
}

//! ds41_hint8's phase profiler, ported from mlx-serve's branch diag-dsv41-phase (0ed778ae4, the in-tree runner's
//! src/plugins/deepseek_v41/phase_prof.zig): the same rows and summaries; its call sites in the copied runner are hand
//! edits kept in scripts/ds41_edits.patch, the state is this plugin's.
//!
//! `MLX_SERVE_DIAG=dsv41-phase=<dir>` (diag, off by default): the module's GPU time per forward phase, for prefill a
//! chunk at a time and for decode a DSpark round (draft, verify, accept, rollback) or a plain step at a time.
//!
//! Each call site is `if (pp.on()) pp.mark(.phase, &.{outputs})`: at a mark the phase's outputs are evaluated and waited
//! for, and the time since the last mark goes to the phase, split into `gpu` (the wait at the mark: encode, GPU and
//! sync) and `build` (the rest: graph building and host work, including any wait the code itself does in between). A
//! unit (a chunk, a round, a step, a batch) starts after a synchronize and ends with one, so the phases of a unit sum to
//! its wall time, and the time between units is the unit's `gap`. With the diag off `on()` is the one latched flag: no
//! mark, eval or allocation runs, and the served graph is the same op for op.
//!
//! The marks serialize what the served path overlaps (the async layer hand-offs, SPEC_SYNC's next draft queued behind
//! the verify): absolute times are slower than served, the split is what it measures. Under SPEC_SYNC a round's
//! `draft_*` rows are the NEXT round's draft, which the round builds after its accept. Compiled regions and the draft
//! stages are timed whole (`quietBegin`): a mark inside them is a no-op.
//!
//! `ops` counts the mlx-c calls made while the phase's graph was built (`mlx.op_count`, this unit's copy): every MLX op
//! and custom kernel is one, views and reshapes are too, so it bounds the phase's kernel dispatches from above.
//!
//! Output (`=<dir>`): `<dir>/dsv41-phase-<pid>-<t>.tsv`, rows appended at each unit's end (`U` the unit, `P` its phases),
//! and `<dir>/dsv41-phase-<pid>-<t>-req<N>.tsv`, request N's summary (`K` per unit kind, `S` per kind and phase),
//! rewritten at each unit's end. The bare token logs each request's summary only. Column names: the `#cols` lines.

const std = @import("std");
const env = @import("env.zig");
const mlx = @import("mlx_serve").mlx;
const log = @import("mlx_serve").log;
const crt = @import("mlx_serve").util.crt;

const A = mlx.mlx_array;

pub const Phase = enum(u8) {
    embed,
    engram,
    hc_attn,
    qkv_proj,
    kv_write,
    compressor,
    indexer,
    attn_core,
    wo_a,
    wo_b,
    hc_ffn,
    router,
    moe_sort,
    moe_up_gate,
    moe_down,
    moe_combine,
    shared_expert,
    moe_other,
    dec_in_proj,
    dec_wq_b,
    dec_ffn_in_a,
    dec_ffn_in_b,
    dec_moe_up,
    dec_moe_down,
    region_attn_out,
    region_ffn,
    block_other,
    batch_layer,
    head,
    dspark_commit,
    accept,
    accept_host,
    rollback,
    engram_ahead,
    draft_embed,
    draft_stage0,
    draft_stage1,
    draft_stage2,
    draft_stage3,
    draft_head,
    draft_markov,
    draft_read,
    draft_batched,
    unmarked,
};

pub const n_phases = std.enums.values(Phase).len;

/// What each phase's time holds (a fused launch names every stage it runs).
pub const covers = std.enums.EnumArray(Phase, []const u8).init(.{
    .embed = "token embedding rows (+ image splice), the chunk's Engram hash and read start (host)",
    .engram = "Engram lookup (prefetch take or GPU ids, kv cache plan), its wkv and gate",
    .hc_attn = "attention-side hc mixes, Sinkhorn split, collapse and attn_norm (PF_HC_V2: the fold the layer before made)",
    .qkv_proj = "wq_a, q_norm, wq_b, wkv, kv_norm and the rope (prompt: the whole chunk at once)",
    .kv_write = "the rows' kv into the window ring",
    .compressor = "compressor projection, pooling, the compressed and index-key cache appends",
    .indexer = "indexer queries and head weights, index scores, top-k picks and candidate blocks",
    .attn_core = "sparse attention core over the window and the picked compressed rows",
    .wo_a = "inverse rope and grouping of the heads, the grouped wo_a (decode: the splits' merge + wo_a)",
    .wo_b = "wo_b over the joined wo_a rows",
    .hc_ffn = "FFN-side hc expand of the attention output, mixes, collapse and ffn_norm",
    .router = "gate logits, top-k and routing weights",
    .moe_sort = "routed (row, expert) pairs sorted/packed by expert: the gather permutation",
    .moe_up_gate = "routed gate+up gathers with the SwiGLU and routing weight (MOE_PAIR_FP4: one paired launch)",
    .moe_down = "routed down projection",
    .moe_combine = "unsort + k-sum + shared add + hc expand (PF_HC_V2: + the next layer's attention hc mix and norm)",
    .shared_expert = "shared expert gate/up, SwiGLU and down",
    .moe_other = "an MoE path not split further (streamed bank, moe_tail, moeExpand, ext experts)",
    .dec_in_proj = "decode k1 in_proj: hc_attn + attn_norm + wq_a/wkv + indexer weights_proj + compressor proj + hc mixes",
    .dec_wq_b = "decode k2 wq_b: q_norm + wq_b (+ indexer wq_b) + rope + window row (FUSE_WQB_RING: its ring write) + attention split",
    .dec_ffn_in_a = "decode ffn_in launch 1: wo_b + the hc expand and collapse partials",
    .dec_ffn_in_b = "decode ffn_in launch 2: FFN hc mixes, Sinkhorn, ffn_norm, router top-k",
    .dec_moe_up = "decode fused MoE launch 1: routed gate/up + SwiGLU + shared gate/up (+ NVFP4 down scale on the weights)",
    .dec_moe_down = "decode fused MoE launch 2: routed down + shared down + combine + hc expand",
    .region_attn_out = "compiled region: wo_a + wo_b (a block the fused kernels declined)",
    .region_ffn = "compiled region: hc_ffn + router + routed MoE + shared + hc expand",
    .block_other = "the rest of a block outside the split paths (the f32/legacy block, an ablation's expand)",
    .batch_layer = "extendBatched: one layer over every state's rows, not split",
    .head = "final hc collapse, norm and the head matmul (verify: every row)",
    .dspark_commit = "DSpark main rows: main_proj + norm + each stage's wkv into the stage windows",
    .accept = "the verify's accept on the GPU: masked argmax, accepted count, next token",
    .accept_host = "the engine's accept between the verify and the finish (sampled rounds)",
    .rollback = "verify rollback of the rejected rows and the kept rows' commit",
    .engram_ahead = "the next verify's Engram kv made ahead (SPEC_ENGRAM_AHEAD)",
    .draft_embed = "draft block embedding",
    .draft_stage0 = "drafter stage 0 forward (all its kernels)",
    .draft_stage1 = "drafter stage 1 forward (all its kernels)",
    .draft_stage2 = "drafter stage 2 forward (all its kernels)",
    .draft_stage3 = "drafter stage 3+ forward (all its kernels)",
    .draft_head = "draft collapse, norm and head logits",
    .draft_markov = "Markov chain and confidence head",
    .draft_read = "draft readback to the host",
    .draft_batched = "dsparkDraftBatched: a group round's whole draft, not split",
    .unmarked = "the last mark to the unit's end, its final synchronize included",
});

pub const Kind = enum(u8) { chunk, step, round, batch };
const n_kinds = std.enums.values(Kind).len;

/// Layers and routed experts the unique-expert count covers (DeepSeek-V4.1: 40 trunk layers plus the DSpark stages, and
/// 384 experts).
const MAX_LAYERS = 64;
const MAX_E = 512;
const EW = MAX_E / 64;

const Acc = struct {
    calls: [n_phases]u32 = @splat(0),
    wall: [n_phases]u64 = @splat(0),
    gpu: [n_phases]u64 = @splat(0),
    ops: [n_phases]u64 = @splat(0),

    fn addFrom(self: *Acc, o: *const Acc) void {
        for (0..n_phases) |i| {
            self.calls[i] += o.calls[i];
            self.wall[i] += o.wall[i];
            self.gpu[i] += o.gpu[i];
            self.ops[i] += o.ops[i];
        }
    }
};

const KindTot = struct {
    units: u64 = 0,
    rows: u64 = 0,
    wall: u64 = 0,
    gap: u64 = 0,
    gpu: u64 = 0,
    ops: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    exp_units: u64 = 0,
    exp_layers: u64 = 0,
    exp_distinct: u64 = 0,
    exp_pairs: u64 = 0,
    acc: Acc = .{},
};

const State = struct {
    armed: bool = false,
    /// `=<dir>`: the rows file (-1: log only) and the files' path prefix.
    fd: c_int = -1,
    base: [320]u8 = undefined,
    base_len: usize = 0,
    n_layers: usize = 0,
    n_experts: usize = 0,
    // The open unit.
    open: bool = false,
    kind: Kind = .chunk,
    rows: usize = 0,
    pos: usize = 0,
    t_begin: u64 = 0,
    t_mark: u64 = 0,
    gap: u64 = 0,
    first_of_req: bool = false,
    ops_mark: u64 = 0,
    ops_tag: usize = 0,
    quiet: u32 = 0,
    marks: u32 = 0,
    drafted: u32 = 0,
    accepted: u32 = 0,
    unit: Acc = .{},
    bits: [MAX_LAYERS][EW]u64 = @splat(@splat(0)),
    pairs: [MAX_LAYERS]u32 = @splat(0),
    // The request.
    req: u64 = 0,
    seq: u64 = 0,
    any: bool = false,
    last_kind: Kind = .chunk,
    t_end: u64 = 0,
    tot: [n_kinds]KindTot = @splat(.{}),
    /// The synchronizations this profiler made (a unit's begin and end): none while it is off.
    syncs: u64 = 0,
};

/// This plugin's process state.
pub var plugin_state: State = .{};
inline fn ps() *State {
    return &plugin_state;
}

/// The one flag every call site reads: latched at load (`arm`).
pub inline fn on() bool {
    return ps().armed;
}

fn now() u64 {
    const io = std.Io.Threaded.global_single_threaded.io();
    return @intCast(std.Io.Timestamp.now(io, .awake).toNanoseconds());
}

fn opsNow(st: *State) u64 {
    const tag = @intFromPtr(&mlx.op_count);
    const v = mlx.op_count.load(.monotonic);
    if (tag != st.ops_tag) {
        // Another unit's copy of the counter: its count does not continue this one's.
        st.ops_tag = tag;
        st.ops_mark = v;
    }
    return v;
}

/// At load: `MLX_SERVE_DIAG=dsv41-phase=<dir>` arms the rows and summaries in `<dir>`, the bare token the log summary
/// alone; `=0` or unset leaves it off. `layers` and `n_exp` size the unique-expert count.
pub fn arm(layers: usize, n_exp: usize) void {
    const st = ps();
    st.* = .{};
    const setting = env.span(.DSV41_PHASE) orelse return;
    if (setting.len == 0 or std.mem.eql(u8, setting, "0")) return;
    st.n_layers = @min(layers, MAX_LAYERS);
    st.n_experts = if (n_exp <= MAX_E) n_exp else 0;
    st.armed = true;
    if (std.mem.eql(u8, setting, "1")) {
        log.warn("[dsv41-phase] on (log only): every phase synchronizes, so the server runs slower; each request's summary goes to the log\n", .{});
        return;
    }
    if (setting.len >= env.diag_value_max) {
        log.warn("[dsv41-phase] on (log only): the directory is as long as a diag value may be, so it may be cut; give a shorter one\n", .{});
        return;
    }
    var zb: [300]u8 = undefined;
    const dz = std.fmt.bufPrintSentinel(&zb, "{s}", .{setting}, 0) catch return;
    crt.mkdir(dz.ptr);
    const pid: i64 = @intCast(std.c.getpid());
    const t: i64 = @intCast(@divTrunc(std.Io.Timestamp.now(std.Io.Threaded.global_single_threaded.io(), .real).toMilliseconds(), 1000));
    const base = std.fmt.bufPrint(&st.base, "{s}/dsv41-phase-{d}-{d}", .{ setting, pid, t }) catch return;
    st.base_len = base.len;
    var pb: [340]u8 = undefined;
    const path = std.fmt.bufPrintSentinel(&pb, "{s}.tsv", .{base}, 0) catch return;
    st.fd = crt.openWrite(path.ptr, true);
    if (st.fd < 0) {
        log.warn("[dsv41-phase] on (log only): cannot open {s}\n", .{path});
        return;
    }
    var hb: [8192]u8 = undefined;
    var w: std.Io.Writer = .fixed(&hb);
    w.print("#dsv41-phase v1\tpid={d}\tlayers={d}\texperts={d}\n", .{ pid, layers, n_exp }) catch {};
    w.writeAll("#cols U\treq\tunit\tkind\trows\tpos\twall_us\tgap_us\tgpu_us\tbuild_us\tops\tmarks\tdrafted\taccepted\texp_layers\texp_distinct\texp_pairs\texp_per_layer\n") catch {};
    w.writeAll("#cols P\treq\tunit\tphase\tcalls\twall_us\tgpu_us\tbuild_us\tops\n") catch {};
    _ = crt.write(st.fd, w.buffered());
    w = .fixed(&hb);
    for (std.enums.values(Phase)) |p| w.print("#phase\t{s}\t{s}\n", .{ @tagName(p), covers.get(p) }) catch {};
    _ = crt.write(st.fd, w.buffered());
    log.warn("[dsv41-phase] on: every phase synchronizes, so the server runs slower; rows to {s}, request summaries beside it\n", .{path});
}

/// Opens a unit of `kind` unless one is open (true: this call opened it and closes it with `end`). The GPU is
/// synchronized first, so the unit starts with nothing in flight.
pub fn begin(kind: Kind, rows: usize, pos: usize, s: mlx.mlx_stream) bool {
    const st = ps();
    if (!st.armed or st.open) return false;
    _ = mlx.mlx_synchronize(s);
    st.syncs += 1;
    const t = now();
    // A prompt chunk after anything but a chunk starts the next request.
    const new_req = !st.any or (kind == .chunk and st.last_kind != .chunk);
    if (new_req) {
        if (st.any) finishRequest(st);
        st.req += 1;
        st.tot = @splat(.{});
    }
    st.any = true;
    st.open = true;
    st.kind = kind;
    st.rows = rows;
    st.pos = pos;
    st.first_of_req = new_req;
    st.gap = if (st.t_end > 0 and t > st.t_end) t - st.t_end else 0;
    st.t_begin = t;
    st.t_mark = t;
    st.ops_mark = opsNow(st);
    st.marks = 0;
    st.drafted = 0;
    st.accepted = 0;
    st.unit = .{};
    for (st.bits[0..st.n_layers]) |*b| b.* = @splat(0);
    @memset(st.pairs[0..st.n_layers], 0);
    return true;
}

/// A DSpark round's start (its draft): a round left open by an error closes first.
pub fn beginRound(pos: usize, s: mlx.mlx_stream) void {
    const st = ps();
    if (!st.armed) return;
    if (st.open) end(s);
    _ = begin(.round, 0, pos, s);
}

/// The open round's end: `drafted` drafts verified (rows = drafted + 1), `accepted` kept.
pub fn endRound(drafted: usize, accepted: usize, s: mlx.mlx_stream) void {
    const st = ps();
    if (!st.armed or !st.open or st.kind != .round) return;
    st.drafted = @intCast(drafted);
    st.accepted = @intCast(accepted);
    st.rows = drafted + 1;
    end(s);
}

/// Inner marks off (a compiled region, whose body may be traced; a draft stage, timed whole) until `quietEnd`.
pub fn quietBegin() void {
    ps().quiet += 1;
}
pub fn quietEnd() void {
    const st = ps();
    st.quiet -|= 1;
}

/// The time since the last mark to `ph`: `xs` (none skipped) evaluated and waited for, that wait its `gpu` part.
pub fn mark(ph: Phase, xs: []const A) void {
    const st = ps();
    if (!st.open or st.quiet > 0) return;
    const ops = opsNow(st);
    const t0 = now();
    evalList(xs);
    const t1 = now();
    const i = @intFromEnum(ph);
    st.unit.calls[i] += 1;
    st.unit.wall[i] += t1 - st.t_mark;
    st.unit.gpu[i] += t1 - t0;
    st.unit.ops[i] += ops -% st.ops_mark;
    st.marks += 1;
    st.t_mark = t1;
    st.ops_mark = opsNow(st);
}

fn evalList(xs: []const A) void {
    var buf: [32]A = undefined;
    var n: usize = 0;
    for (xs) |x| if (x.ctx != null and n < buf.len) {
        buf[n] = x;
        n += 1;
    };
    if (n == 0) return;
    const v = mlx.mlx_vector_array_new_data(&buf, n);
    defer _ = mlx.mlx_vector_array_free(v);
    mlx.check(mlx.mlx_eval(v)) catch {};
    // Quicksilver's `mlx_eval` is async (zero host wait), so synchronize under Zero-MLX to get
    // apples-to-apples per-phase GPU times matching Stock MLX's synchronous `mlx_eval`.
    if (@import("mlx_serve").zeroMlxEnabled()) {
        _ = mlx.mlx_synchronize(.{ .ctx = null });
    }
}

/// Trunk layer `li`'s routed expert ids `idx` (`[rows, k]`, any integer dtype) into the open unit's distinct count.
/// Read on the host after the mark that evaluated them; the read's time goes to the next phase's build.
pub fn experts(li: usize, idx: A, s: mlx.mlx_stream) void {
    const st = ps();
    if (!st.open or st.quiet > 0 or li >= st.n_layers or st.n_experts == 0 or idx.ctx == null) return;
    var h = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h);
    mlx.check(mlx.mlx_astype(&h, idx, .uint32, s)) catch return;
    mlx.check(mlx.mlx_array_eval(h)) catch return;
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    mlx.check(mlx.mlx_contiguous(&c, h, false, s)) catch return;
    mlx.check(mlx.mlx_array_eval(c)) catch return;
    const n = mlx.mlx_array_size(c);
    const d = mlx.mlx_array_data_uint32(c) orelse return;
    for (d[0..n]) |e| if (e < st.n_experts) {
        st.bits[li][e / 64] |= @as(u64, 1) << @intCast(e % 64);
    };
    st.pairs[li] += @intCast(n);
}

/// Closes the open unit: the GPU synchronized, the time since the last mark to `unmarked`, the unit's rows written and
/// its request's summary rewritten.
pub fn end(s: mlx.mlx_stream) void {
    const st = ps();
    if (!st.open) return;
    const ops = opsNow(st);
    const t0 = now();
    _ = mlx.mlx_synchronize(s);
    st.syncs += 1;
    const t1 = now();
    const u = @intFromEnum(Phase.unmarked);
    st.unit.calls[u] += 1;
    st.unit.wall[u] += t1 - st.t_mark;
    st.unit.gpu[u] += t1 - t0;
    st.unit.ops[u] += ops -% st.ops_mark;
    st.open = false;
    st.quiet = 0;
    st.seq += 1;
    st.t_end = t1;
    st.last_kind = st.kind;
    const wall = t1 - st.t_begin;
    var gpu: u64 = 0;
    var ops_all: u64 = 0;
    for (0..n_phases) |i| {
        gpu += st.unit.gpu[i];
        ops_all += st.unit.ops[i];
    }
    var el: u64 = 0;
    var ed: u64 = 0;
    var ep: u64 = 0;
    for (st.bits[0..st.n_layers], st.pairs[0..st.n_layers]) |b, p| if (p > 0) {
        el += 1;
        ep += p;
        for (b) |w| ed += @popCount(w);
    };
    const kt = &st.tot[@intFromEnum(st.kind)];
    kt.units += 1;
    kt.rows += st.rows;
    kt.wall += wall;
    if (!st.first_of_req) kt.gap += st.gap;
    kt.gpu += gpu;
    kt.ops += ops_all;
    kt.drafted += st.drafted;
    kt.accepted += st.accepted;
    if (el > 0) kt.exp_units += 1;
    kt.exp_layers += el;
    kt.exp_distinct += ed;
    kt.exp_pairs += ep;
    kt.acc.addFrom(&st.unit);
    if (st.fd < 0) return;
    writeUnit(st, wall, gpu, ops_all, el, ed, ep);
    writeSummary(st);
}

fn us(ns: u64) u64 {
    return ns / 1000;
}

fn writeUnit(st: *State, wall: u64, gpu: u64, ops: u64, el: u64, ed: u64, ep: u64) void {
    var buf: [16384]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    w.print("U\t{d}\t{d}\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t", .{
        st.req,      st.seq,      @tagName(st.kind), st.rows,      st.pos, us(wall), us(st.gap), us(gpu), us(wall -| gpu), ops, st.marks,
        st.drafted, st.accepted, el,                ed,           ep,
    }) catch {};
    var first = true;
    for (st.bits[0..st.n_layers], st.pairs[0..st.n_layers]) |b, p| if (p > 0) {
        var d: u64 = 0;
        for (b) |x| d += @popCount(x);
        w.print("{s}{d}", .{ if (first) "" else ",", d }) catch {};
        first = false;
    };
    if (first) w.writeAll("-") catch {};
    w.writeAll("\n") catch {};
    for (0..n_phases) |i| if (st.unit.calls[i] > 0) {
        w.print("P\t{d}\t{d}\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\n", .{ st.req, st.seq, @tagName(@as(Phase, @enumFromInt(i))), st.unit.calls[i], us(st.unit.wall[i]), us(st.unit.gpu[i]), us(st.unit.wall[i] -| st.unit.gpu[i]), st.unit.ops[i] }) catch {};
    };
    _ = crt.write(st.fd, w.buffered());
}

fn summaryInto(st: *const State, w: *std.Io.Writer) void {
    w.print("#dsv41-phase summary v1\treq={d}\n", .{st.req}) catch {};
    w.writeAll("#cols K\treq\tkind\tunits\trows\twall_us\tgap_us\tgpu_us\tbuild_us\tops\tdrafted\taccepted\texp_units\texp_distinct_per_layer\texp_pairs_per_layer\n") catch {};
    w.writeAll("#cols S\treq\tkind\tphase\tcalls\twall_us\tgpu_us\tbuild_us\tops\tpct_wall\tus_per_unit\n") catch {};
    for (&st.tot, 0..) |*kt, ki| if (kt.units > 0) {
        const kind: Kind = @enumFromInt(ki);
        const el: f64 = @floatFromInt(@max(kt.exp_layers, 1));
        w.print("K\t{d}\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.1}\t{d:.1}\n", .{
            st.req,          @tagName(kind), kt.units,       kt.rows,    us(kt.wall), us(kt.gap), us(kt.gpu), us(kt.wall -| kt.gpu), kt.ops, kt.drafted, kt.accepted, kt.exp_units,
            @as(f64, @floatFromInt(kt.exp_distinct)) / el, @as(f64, @floatFromInt(kt.exp_pairs)) / el,
        }) catch {};
        const wall: f64 = @floatFromInt(@max(kt.wall, 1));
        const units: f64 = @floatFromInt(kt.units);
        for (0..n_phases) |i| if (kt.acc.calls[i] > 0) {
            w.print("S\t{d}\t{s}\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.2}\t{d:.1}\n", .{
                st.req,                                      @tagName(kind),          @tagName(@as(Phase, @enumFromInt(i))), kt.acc.calls[i], us(kt.acc.wall[i]), us(kt.acc.gpu[i]), us(kt.acc.wall[i] -| kt.acc.gpu[i]), kt.acc.ops[i],
                @as(f64, @floatFromInt(kt.acc.wall[i])) * 100 / wall, @as(f64, @floatFromInt(kt.acc.wall[i])) / 1000 / units,
            }) catch {};
        };
    };
}

fn writeSummary(st: *State) void {
    var buf: [32768]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    summaryInto(st, &w);
    const base = st.base[0..st.base_len];
    var tb: [360]u8 = undefined;
    var pb: [360]u8 = undefined;
    const tmp = std.fmt.bufPrintSentinel(&tb, "{s}-req{d}.tsv.part", .{ base, st.req }, 0) catch return;
    const path = std.fmt.bufPrintSentinel(&pb, "{s}-req{d}.tsv", .{ base, st.req }, 0) catch return;
    const fd = crt.openWrite(tmp.ptr, true);
    if (fd < 0) return;
    _ = crt.write(fd, w.buffered());
    crt.close(fd);
    _ = crt.rename(tmp.ptr, path.ptr);
}

/// The request's totals to the log (and with no directory, its whole summary).
fn finishRequest(st: *State) void {
    for (&st.tot, 0..) |*kt, ki| if (kt.units > 0) {
        log.info("[dsv41-phase] req={d} {s}: units={d} rows={d} wall={d:.1}ms gpu={d:.1}ms build={d:.1}ms gap={d:.1}ms drafted={d} accepted={d}\n", .{
            st.req,                                         @tagName(@as(Kind, @enumFromInt(ki))),       kt.units,                                       kt.rows,
            @as(f64, @floatFromInt(kt.wall)) / 1e6,         @as(f64, @floatFromInt(kt.gpu)) / 1e6,       @as(f64, @floatFromInt(kt.wall -| kt.gpu)) / 1e6, @as(f64, @floatFromInt(kt.gap)) / 1e6,
            kt.drafted,                                     kt.accepted,
        });
    };
    if (st.fd >= 0) return;
    var buf: [32768]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    summaryInto(st, &w);
    log.info("{s}", .{w.buffered()});
}

/// At unload: the open unit closed, the last request's totals logged, the rows file closed.
pub fn finish(s: mlx.mlx_stream) void {
    const st = ps();
    if (!st.armed) return;
    end(s);
    if (st.any) finishRequest(st);
    if (st.fd >= 0) crt.close(st.fd);
    st.* = .{};
}

test "dsv41 phase prof: off records nothing; a unit's phases sum to its wall and its experts count once" {
    const st = ps();
    const saved = st.*;
    defer st.* = saved;
    st.* = .{};
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    // Off: nothing opens, nothing is marked.
    try std.testing.expect(!on());
    try std.testing.expect(!begin(.step, 1, 0, s));
    mark(.embed, &.{});
    try std.testing.expectEqual(@as(u32, 0), st.unit.calls[@intFromEnum(Phase.embed)]);
    // Armed (log only): a step, two marks, quiet suppressed, then its end.
    st.armed = true;
    st.n_layers = 2;
    st.n_experts = 8;
    try std.testing.expect(begin(.step, 1, 5, s));
    try std.testing.expect(!begin(.chunk, 9, 0, s));
    const x = mlx.mlx_array_new_data(&[_]f32{ 1, 2 }, &[_]c_int{2}, 1, .float32);
    defer _ = mlx.mlx_array_free(x);
    mark(.embed, &.{x});
    quietBegin();
    mark(.head, &.{x});
    quietEnd();
    mark(.head, &.{x});
    const ids = mlx.mlx_array_new_data(&[_]i32{ 3, 5, 3, 7 }, &[_]c_int{ 2, 2 }, 2, .int32);
    defer _ = mlx.mlx_array_free(ids);
    experts(1, ids, s);
    experts(1, ids, s);
    experts(5, ids, s); // past the trunk: not counted
    const t_begin = st.t_begin;
    end(s);
    const kt = st.tot[@intFromEnum(Kind.step)];
    try std.testing.expectEqual(@as(u64, 1), kt.units);
    try std.testing.expectEqual(@as(u32, 1), kt.acc.calls[@intFromEnum(Phase.embed)]);
    try std.testing.expectEqual(@as(u32, 1), kt.acc.calls[@intFromEnum(Phase.head)]);
    var sum: u64 = 0;
    for (kt.acc.wall) |v| sum += v;
    try std.testing.expectEqual(st.t_end - t_begin, sum);
    try std.testing.expectEqual(@as(u64, 1), kt.exp_layers);
    try std.testing.expectEqual(@as(u64, 3), kt.exp_distinct);
    try std.testing.expectEqual(@as(u64, 8), kt.exp_pairs);
    try std.testing.expect(!st.open);
    st.* = .{};
}

/// Elements whose bits differ (f32 of the outputs' values; the reference must be finite).
fn bitsDiffer(got: A, want: A) !usize {
    const dsv41 = @import("ds41/deepseek_v41.zig");
    const g = try dsv41.hostF32(got);
    defer std.testing.allocator.free(g);
    const w = try dsv41.hostF32(want);
    defer std.testing.allocator.free(w);
    if (g.len != w.len) return error.ShapeMismatch;
    var n: usize = 0;
    for (g, w) |x, y| {
        if (!std.math.isFinite(y)) return error.NonFinite;
        if (@as(u32, @bitCast(x)) != @as(u32, @bitCast(y))) n += 1;
    }
    return n;
}

test "dsv41 phase prof: on fixture decode steps the diag off makes no file and no sync; on, it writes a row a step and every phase it marks, and the streams keep their bits" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const t = std.testing;
    const dsv41 = @import("ds41/deepseek_v41.zig");
    const fixture = @import("ds41/decode/fixture.zig");
    const gpa = t.allocator;
    const io = t.io;
    const saved = plugin_state;
    defer plugin_state = saved;
    var td = t.tmpDir(.{ .iterate = true });
    defer td.cleanup();
    var pbuf: [400]u8 = undefined;
    const dir = pbuf[0..try td.dir.realPath(io, &pbuf)];
    var dbuf: [440]u8 = undefined;
    const diag = try std.fmt.bufPrintSentinel(&dbuf, "dsv41-phase={s}", .{dir}, 0);
    const steps = [_]usize{ 1, 3, 6 };
    // Two models from one seed: A with the diag off, B with it on; the same inputs to both.
    const opts: fixture.Opts = .{ .lo = 20, .hi = 22, .experts = 16, .ctx = 300, .seed = 5, .experts_nvfp4 = true, .expert_scales = .all, .fused = true };
    const a = try fixture.Fixture.init(gpa, opts);
    defer a.deinit();
    const b = try fixture.Fixture.init(gpa, opts);
    defer b.deinit();
    var xs: [steps.len]A = undefined;
    var pres: [steps.len]A = undefined;
    for (steps, 0..) |R, i| {
        xs[i] = try a.stream(R);
        pres[i] = try a.cpre(R);
    }
    defer for (xs, pres) |x, p| {
        _ = mlx.mlx_array_free(x);
        _ = mlx.mlx_array_free(p);
    };
    var outs: [2][steps.len][2]A = undefined;
    var made: [2]usize = .{ 0, 0 };
    defer for (outs, made) |o, n| for (o[0..n]) |pair| for (pair) |v| {
        _ = mlx.mlx_array_free(v);
    };
    for ([_]bool{ false, true }, [_]*fixture.Fixture{ a, b }, 0..) |armed, fx, k| {
        const d = env.override(.MLX_SERVE_DIAG, if (armed) diag.ptr else null);
        defer d.restore();
        arm(fx.m.n_layers, fx.m.cfg.num_experts);
        try t.expectEqual(armed, on());
        var p0: usize = opts.ctx;
        for (steps, 0..) |R, i| {
            const opened = begin(.step, R, p0, fx.m.s);
            try t.expectEqual(armed, opened);
            outs[k][i] = try dsv41.workerStep(fx.m, gpa, xs[i], pres[i], p0, false, false);
            made[k] = i + 1;
            if (opened) end(fx.m.s);
            p0 += R;
        }
        const st = ps();
        if (!armed) {
            // Off: no unit opened, no synchronize, no mark, no file.
            try t.expectEqual(@as(u64, 0), st.syncs);
            try t.expectEqual(@as(u64, 0), st.seq);
            var it = td.dir.iterate();
            try t.expect((try it.next(io)) == null);
        } else {
            try t.expectEqual(@as(u64, 2 * steps.len), st.syncs);
            try t.expectEqual(@as(u64, steps.len), st.tot[@intFromEnum(Kind.step)].units);
        }
        finish(fx.m.s);
    }
    // The marks only evaluate: B's streams and mixes are A's, bit for bit.
    var bad: usize = 0;
    for (0..steps.len) |i| for (0..2) |j| {
        bad += try bitsDiffer(outs[1][i][j], outs[0][i][j]);
    };
    try t.expectEqual(@as(usize, 0), bad);
    // The rows file: its header, a U row a step, and P rows for marked phases (not only the closing `unmarked`).
    var it = td.dir.iterate();
    var rows_file: ?[]u8 = null;
    defer if (rows_file) |f| gpa.free(f);
    var n_files: usize = 0;
    while (try it.next(io)) |e| {
        n_files += 1;
        if (std.mem.endsWith(u8, e.name, ".tsv") and std.mem.indexOf(u8, e.name, "-req") == null)
            rows_file = try td.dir.readFileAlloc(io, e.name, gpa, .limited(1 << 22));
    }
    try t.expectEqual(@as(usize, 2), n_files); // the rows and request 1's summary
    const text = rows_file orelse return error.NoRowsFile;
    try t.expect(std.mem.startsWith(u8, text, "#dsv41-phase v1\t"));
    var units: usize = 0;
    var marked: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |l| {
        if (std.mem.startsWith(u8, l, "U\t")) units += 1;
        if (std.mem.startsWith(u8, l, "P\t") and std.mem.indexOf(u8, l, "\tunmarked\t") == null) marked += 1;
    }
    try t.expectEqual(steps.len, units);
    try t.expect(marked >= steps.len);
}

test "ds41_hint8 phase prof: only the dsv41-phase diag token arms it; unset, =0 and other tokens leave it off with no unit and no sync" {
    const t = std.testing;
    const saved = plugin_state;
    defer plugin_state = saved;
    const Case = struct { diag: ?[*:0]const u8, on: bool };
    for ([_]Case{
        .{ .diag = null, .on = false },
        .{ .diag = "dsv41-phase=0", .on = false },
        .{ .diag = "dsv41-tap-dir=/nonexistent,step-trace", .on = false },
        .{ .diag = "dsv41-phases", .on = false },
        .{ .diag = "step-trace,dsv41-phase", .on = true }, // the bare token: the log summary alone, no file
    }) |c| {
        const d = env.override(.MLX_SERVE_DIAG, c.diag);
        defer d.restore();
        arm(43, 384);
        try t.expectEqual(c.on, on());
        try t.expect(plugin_state.fd < 0);
        if (!c.on) {
            // Off, a unit never opens, so nothing synchronizes (the stream is never touched).
            try t.expect(!begin(.chunk, 16, 0, .{ .ctx = null }));
            try t.expectEqual(@as(u64, 0), plugin_state.syncs);
        }
        plugin_state = .{};
    }
}

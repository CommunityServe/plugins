//! dsv41_tp: DeepSeek-V4.1 served on a two-Mac tensor pair through the server's generic tensor route. Each Mac holds
//! half of every expert and attention head and runs the whole forward on the same ids; the ranks meet only in the
//! collectives the host lends (`LoadCtx.distOps`). The model is the server's own, copied (`src/deepseek_v41`, see
//! `NOTICE`); this file is its table for the pair. A load anywhere but on a two-rank tensor group is refused by
//! name, so a marked pack on one Mac fails its load rather than running on another path.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const device = kit.mlx_device;
const dsv41 = @import("src/deepseek_v41/deepseek_v41.zig");
const engram = @import("src/deepseek_v41/engram.zig");
const expert_vote = @import("src/deepseek_v41/expert_vote.zig");
const int8_head = @import("src/deepseek_v41/decode/int8_head.zig");
const head16 = @import("src/deepseek_v41/decode/head16.zig");
const head4 = @import("src/deepseek_v41/decode/head4.zig");
const batch = @import("src/deepseek_v41/batch.zig");
const prefix_cache = @import("src/deepseek_v41/prefix.zig");
const dspark = @import("src/deepseek_v41/dspark.zig");
const round = @import("src/deepseek_v41/round.zig");
const trial = @import("src/deepseek_v41/trial.zig");
const pass_trace = @import("src/deepseek_v41/pass_trace.zig");
const table_back = @import("src/deepseek_v41/table_back.zig");
const round_gaps = @import("src/deepseek_v41/round_gaps.zig");
const row_steps = @import("src/deepseek_v41/row_steps.zig");
const early_work = @import("src/deepseek_v41/start.zig");
const last_rows = @import("src/deepseek_v41/prompt/last_rows.zig");
const ride_rounds = @import("src/deepseek_v41/prompt/ride_rounds.zig");
const prompt_forms = @import("src/deepseek_v41/prompt/forms.zig");
const tables = @import("src/deepseek_v41/tables.zig");
const gap = @import("src/deepseek_v41/gap.zig");
const round_forms = @import("src/deepseek_v41/round_forms.zig");
const trunk = @import("src/deepseek_v41/trunk.zig");
const inside = @import("src/deepseek_v41/inside.zig");
const late_rows = @import("src/deepseek_v41/late_rows.zig");
const drawn = @import("src/deepseek_v41/drawn.zig");
const sampled = @import("src/deepseek_v41/sampled.zig");
const ablation = @import("src/deepseek_v41/ablation.zig");
const bill_mod = @import("src/deepseek_v41/bill.zig");
const images = @import("src/deepseek_v41/images.zig");
const media = @import("src/deepseek_v41/media.zig");
const shard = @import("src/shard.zig");
const adapters = @import("src/lora.zig");
const fixture = @import("src/deepseek_v4/fixture.zig");
pub const config = @import("config.zig");

/// Shown at install and in Settings.
pub const version = "0.7.3";

pub const plugin = kit.sdk.Plugin{
    .name = "dsv41_tp",
    .kind = .model,
    .claims = &config.model_types,
};

pub const table = register(abi.ModelTable{
    .name = abi.Str.of(plugin.name),
    .claims = &config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &bill_mod.bill,
    .passes = &bill_mod.passes,
    .load = &load,
    .unload = &unload,
    .forward = &forward,
    .release_slot = &releaseSlot,
    .cache = &.{ .layout = &layout, .state_bytes = &stateBytes, .aux = &prefix_cache.Hooks(Model).table },
    .weights = &.{ .keep_key = &keepNone, .resident_bytes = &residentBytes },
    .media = &media.Hooks(Model).table,
    .spec = if (config.host_drafts) &.{ .native_drafter = &drafter_table } else null,
    .dist = &.{ .plan = &distPlan, .serve = &distServe, .supports_tensor = &supportsTensor, .supports_pipeline = &noPipeline },
});

const pass_admission = @hasDecl(ride_rounds.Company, "betweenOf") and @hasField(abi.ModelTable, "admits_between");

fn register(base: abi.ModelTable) abi.ModelTable {
    if (comptime !ride_rounds.available) return base;
    var t = base;
    t.forward_company = &forwardCompany;
    if (comptime pass_admission) t.admits_between = true;
    return t;
}

const Verdict = abi.Verdict;
const A = mlx.mlx_array;
const gpa = std.heap.c_allocator;

const Model = struct {
    trace_prompts: bool = false,
    cfg: config.Config,
    weights: kit.weights.resident.Weights,
    mdl: *dsv41.Dsv41Model,
    s: mlx.mlx_stream,
    /// Each live request's decode state, keyed by the same slot id on both ranks.
    /// A prompt or a restore creates it and `releaseSlot` frees it.
    slots: std.AutoHashMapUnmanaged(u32, *dsv41.State) = .empty,
    /// Split verifies awaiting rank zero's counts, in the order it sent them. A solo verify uses entry zero.
    open: [round.max_slots]Round = undefined,
    n_open: usize = 0,
    /// A hosted round with no prompt rows of its own.
    between: bool = false,
    look: row_steps.Look = .{},
    ahead: Ahead = .{},
    first: First = .{},
    together: Together = .{},
    /// The pack's directory, where the vision tower is read for a picture (`media.zig`).
    dir: [:0]const u8 = "",
    /// MLX's limits of a command buffer, moved for a group's rounds (tables.zig).
    split: kit.host.BufferSplit = .{},
    pool: table_back.Pool = .{},

    /// A replacement verify or a release abandons the whole outstanding group. No row was committed.
    fn discard(m: *Model) void {
        for (m.open[0..m.n_open]) |*r| r.st.discard(m.mdl);
        m.n_open = 0;
    }

    /// Lets the layers begun ahead go: something else runs.
    fn letGo(m: *Model) void {
        m.first.clear();
        m.together.clear();
    }

    /// `slot`'s state, fresh: a forward at position 0 starts its request over.
    pub fn start(m: *Model, slot: u32) !*dsv41.State {
        m.drop(slot);
        const st = try gpa.create(dsv41.State);
        errdefer gpa.destroy(st);
        st.* = try dsv41.initState(m.mdl, gpa);
        errdefer st.deinit();
        try m.slots.put(gpa, slot, st);
        return st;
    }

    /// `slot`'s state where it holds exactly the `pos` tokens before a forward there, all committed; null for any other.
    pub fn at(m: *const Model, slot: u32, pos: usize) ?*dsv41.State {
        const st = m.slots.get(slot) orelse return null;
        return if (st.n == pos and st.verify == null) st else null;
    }

    /// `slot`'s step broke off.
    fn fail(m: *Model, slot: u32) void {
        if (m.slots.get(slot)) |st| st.spoil();
        m.drop(slot);
    }

    pub fn drop(m: *Model, slot: u32) void {
        if (m.first.slot == slot) m.first.clear();
        if (m.ahead.sent and m.ahead.lanes[0].slot == slot) m.ahead.clear();
        if (m.together.holds(slot)) m.together.clear();
        const e = m.slots.fetchRemove(slot) orelse return;
        if (e.value.verify != null) m.discard();
        e.value.tally.end(slot);
        gap.end(slot);
        if (m.mdl.head_part.upper != null) e.value.scored.end(gpa, slot, e.value.tally.step.ran);
        e.value.deinit();
        gpa.destroy(e.value);
    }

    /// The rows of `rows` at `ids`' image positions, the caller's to free.
    pub fn pictures(m: *const Model, ids: []const u32, rows: A) !images.Rows {
        return .init(gpa, rows, m.mdl.imageRows(ids), m.cfg.hidden_size, m.mdl.act, m.s);
    }
};

/// Drafts submitted before their round. Both ranks hold the same ones and take the same: all of it
/// comes from the round both just closed and the plan both got. A draft for a context that has changed only fails to verify.
const Ahead = struct {
    lanes: [round.max_slots]struct { slot: u32, pos: usize, first: u32 } = undefined,
    n: usize = 0,
    width: usize = 0,
    picked: A = .{ .ctx = null },
    proposals: drawn.Store = .{},
    /// A group can also have only one continuing lane.
    solo: bool = false,
    /// The token and place the GPU drafted from, where it went ahead of the host.
    free: dspark.Free = .{},
    /// `free`'s drafts wait for their round.
    sent: bool = false,

    fn place(a: *const Ahead, slot: u32, pos: usize, first: u32, width: usize) ?usize {
        if (width != a.width) return null;
        for (a.lanes[0..a.n], 0..) |l, i| if (l.slot == slot and l.pos == pos and l.first == first) return i;
        return null;
    }

    pub fn clear(a: *Ahead) void {
        dsv41.hold(&a.picked, .{ .ctx = null });
        a.proposals.clear();
        a.free.clear();
        if (a.sent) gap.counts().drafts.thrown += 1;
        a.sent = false;
        a.solo = false;
        a.n = 0;
    }

    /// The round took the drafts, and has read them.
    fn took(a: *Ahead) !void {
        if (!a.sent) return;
        const c = &gap.counts().drafts;
        c.taken += 1;
        a.sent = false;
        c.wrong += @intFromBool(!try a.free.is(a.lanes[0].first, a.lanes[0].pos));
    }
};

/// The first layers of a plain step submitted before it (`start`), for the request at `pos` whose next token is `id`. Whatever else
/// runs next lets them go.
const First = struct {
    slot: u32 = 0,
    pos: usize = 0,
    id: u32 = 0,
    there: bool = false,
    begun: dsv41.Begun = .{},

    pub fn match(o: *const First, slot: u32, pos: usize, id: u32) ?*const dsv41.Begun {
        return if (o.there and o.slot == slot and o.pos == pos and o.id == id) &o.begun else null;
    }

    pub fn clear(o: *First) void {
        o.begun.clear();
        o.there = false;
    }
};

test "dsv41_tp start: an early layer 0 serves only the request, position and token it was submitted for" {
    const o: First = .{ .slot = 1, .pos = 5, .id = 7, .there = true };
    try testing.expect(o.match(1, 5, 7) == &o.begun);
    for ([_][3]u32{ .{ 2, 5, 7 }, .{ 1, 6, 7 }, .{ 1, 5, 8 } }) |k| try testing.expect(o.match(k[0], k[1], k[2]) == null);
    const none: First = .{ .slot = 1, .pos = 5, .id = 7 };
    try testing.expect(none.match(1, 5, 7) == null);
}

/// `First` for a group's plain step: the same requests in the same order, each at its place and with its token.
const Together = struct {
    slots: [batch.max_states]u32 = undefined,
    pos: [batch.max_states]usize = undefined,
    ids: [batch.max_states]u32 = undefined,
    n: usize = 0,
    there: bool = false,
    begun: batch.Begun = .{},
    /// So many steps begin nothing: what was begun has been thrown away `lost` times in a row, as a prompt read between the steps or
    /// draft rounds of others beside them do. Once, as when a request joins, costs no step. Both ranks run the same steps, so they
    /// count alike.
    rest: u32 = 0,
    lost: u3 = 0,
    /// Taken in a row. Eight show that nothing comes between the steps now.
    row: u8 = 0,

    pub fn match(o: *const Together, slots: []const u32, pos: []const usize, ids: []const u32) ?*const batch.Begun {
        const n = slots.len;
        if (!o.there or n != o.n or !std.mem.eql(u32, slots, o.slots[0..n]) or !std.mem.eql(usize, pos, o.pos[0..n]) or !std.mem.eql(u32, ids, o.ids[0..n])) return null;
        return &o.begun;
    }

    fn holds(o: *const Together, slot: u32) bool {
        return o.there and std.mem.indexOfScalar(u32, o.slots[0..o.n], slot) != null;
    }

    /// Whether this step begins the next one.
    fn begins(o: *Together) bool {
        if (o.rest == 0) return true;
        o.rest -= 1;
        return false;
    }

    /// A step took the layers.
    fn took(o: *Together) void {
        o.there = false;
        o.row +|= 1;
        if (o.row >= 8) o.lost = 0;
        o.rest = 0;
        o.begun.clear();
    }

    pub fn clear(o: *Together) void {
        if (o.there) {
            o.row = 0;
            o.lost = @min(o.lost + 1, 4);
            o.rest = (@as(u32, 1) << o.lost) - 2;
        }
        o.there = false;
        o.begun.clear();
    }
};

test "dsv41_tp together: early layers serve only the same requests, places, tokens and order" {
    var o: Together = .{ .n = 2, .there = true };
    o.slots[0..2].* = .{ 1, 2 };
    o.pos[0..2].* = .{ 5, 9 };
    o.ids[0..2].* = .{ 7, 8 };
    try testing.expect(o.match(&.{ 1, 2 }, &.{ 5, 9 }, &.{ 7, 8 }) == &o.begun);
    try testing.expect(o.match(&.{ 2, 1 }, &.{ 9, 5 }, &.{ 8, 7 }) == null);
    try testing.expect(o.match(&.{ 1, 3 }, &.{ 5, 9 }, &.{ 7, 8 }) == null);
    try testing.expect(o.match(&.{ 1, 2 }, &.{ 5, 10 }, &.{ 7, 8 }) == null);
    try testing.expect(o.match(&.{ 1, 2 }, &.{ 5, 9 }, &.{ 7, 9 }) == null);
    try testing.expect(o.match(&.{1}, &.{5}, &.{7}) == null);
    try testing.expect(o.match(&.{ 1, 2, 3 }, &.{ 5, 9, 1 }, &.{ 7, 8, 1 }) == null);
    try testing.expect(o.holds(2) and !o.holds(3));
}

test "dsv41_tp together: what is always thrown away is begun ever more seldom, and each time again once it is taken" {
    var o: Together = .{};
    var begun: [64]bool = undefined;
    for (&begun) |*b| {
        b.* = o.begins();
        o.there = b.*;
        o.clear();
    }
    var n: usize = 0;
    for (begun) |b| n += @intFromBool(b);
    try testing.expectEqualSlices(bool, &.{ true, true, false, false, true, false, false }, begun[0..7]);
    try testing.expectEqual(7, n);
    while (!o.begins()) {}
    for (0..8) |_| {
        o.there = true;
        o.took();
    }
    try testing.expect(o.begins() and o.lost == 0);
}

test "dsv41_tp together: layers that every draft round throws away are begun more seldom, also when the steps between took some" {
    // `plainTogether`'s and `openRounds`' use of `Together`: 60 times some plain steps, then a draft round.
    for ([_]usize{ 1, 2, 3 }) |plain| {
        var o: Together = .{};
        var thrown: usize = 0;
        for (0..60) |_| {
            for (0..plain) |_| {
                const fits = o.there;
                if (!fits) o.clear();
                const begins = fits or o.begins();
                if (fits) o.took();
                o.there = begins;
            }
            thrown += @intFromBool(o.there);
            o.clear();
        }
        errdefer std.debug.print("together: {d} plain steps between two draft rounds, thrown {d} of 60\n", .{ plain, thrown });
        try testing.expect(thrown <= 15);
    }
}

/// The host's collectives for this load: the copied model's sum and gather hooks reach them here.
var dist: abi.DistOps = undefined;

fn collective(comptime which: enum { sum, gather }) *const fn (A) anyerror!A {
    return &struct {
        fn call(x: A) anyerror!A {
            const f = if (which == .sum) dist.all_sum else dist.all_gather;
            var out: abi.Array = .{};
            const v = f(dist.ctx, .{ .ctx = x.ctx }, &out);
            if (!v.isOk()) {
                std.log.err("dsv41_tp: the tensor {t} failed: {s}", .{ which, v.why.slice() });
                return error.Dsv41TpCollective;
            }
            return .{ .ctx = out.ctx };
        }
    }.call;
}

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const d = ctx.distOps() orelse {
        out.* = Verdict.refuse(.unsupported, "dsv41_tp: serves a two-Mac tensor pair only (--dist tensor); this load has no tensor group. Remove mlx-serve-dsv41_tp.json from the pack to serve it on one Mac");
        return null;
    };
    if (d.world_size != 2 or d.rank > 1) {
        out.* = Verdict.refuse(.unsupported, "dsv41_tp: serves a two-Mac tensor pair only; this tensor group is not two ranks");
        return null;
    }
    dist = d.*;
    const s: mlx.mlx_stream = .{ .ctx = ctx.stream.ctx };
    expert_vote.Setting.logUnusable();
    round_forms.use(round_forms.all);
    const armed = kit.weights.lora.launchFor(ctx.model_dir.slice()).any();
    const refused = agreeToLoad(readiness(ctx, s, d.rank), drafting(ctx), armed, out) catch |e| blk: {
        std.log.err("dsv41_tp: the ranks' load check failed: {t}", .{e});
        out.* = Verdict.named(.failed, @errorName(e));
        break :blk null;
    };
    if (refused) |r| std.log.warn("dsv41_tp: rank {d} refused the load: {s}", .{ r, out.why.slice() });
    if (!out.isOk()) return null;
    var adapter = if (armed) prepareAdapter(ctx, out) catch |err| {
        if (out.isOk()) out.* = Verdict.named(.failed, @errorName(err));
        return null;
    } else null;
    defer if (adapter) |*ad| ad.deinit();
    if (!out.isOk()) return null;
    bill_mod.admit(config.of(ctx.parsed).dsv41_admitted_copies, ctx.settings_json.slice());
    const m = loadWithAdapter(ctx, s, d.rank, if (adapter) |*ad| ad else null) catch |e| {
        std.log.err("dsv41_tp: load failed: {t}", .{e});
        out.* = switch (@as(anyerror, e)) {
            error.OutOfMemory => Verdict.refuse(.failed, "dsv41_tp: out of memory"),
            else => Verdict.named(.failed, @errorName(e)),
        };
        // The other rank asks behind its own load, and would wait for an answer.
        var unread: Verdict = .ok;
        _ = agreeOnFloors(.lost, false, false, &unread) catch {};
        return null;
    };
    shareFloors(m, out) catch |e| {
        std.log.err("dsv41_tp: the ranks' check behind the load failed: {t}", .{e});
        out.* = Verdict.named(.failed, @errorName(e));
    };
    if (out.isOk()) {
        if (early_work.without.len > 0) std.log.warn("dsv41_tp: built for a server without {s}", .{early_work.without});
        return m;
    }
    std.log.warn("dsv41_tp: the load is refused: {s}", .{out.why.slice()});
    unload(m);
    return null;
}

/// What a rank says behind its load: how far its half of the head serves one user's token, or that the load failed. Known only then: the head's second
/// copy depends on the memory that the weights left.
const Floors = enum(i32) {
    lost,
    no_room,
    unserved,
    /// It has the copy, but cannot share its floor (`HeadPart.shares`).
    no_kernels,
    shared,

    fn of(m: *const dsv41.Dsv41Model) Floors {
        const part = &m.head_part;
        if (part.upper != null) return if (head4.canShare() and m.dec.made.pair) .shared else .no_kernels;
        return if (part.without == .no_room) .no_room else .unserved;
    }

    /// What both ranks can do where the lesser one can do this.
    fn both(f: Floors) enum { neither, copy, shared } {
        return switch (f) {
            .lost, .no_room, .unserved => .neither,
            .no_kernels => .copy,
            .shared => .shared,
        };
    }

    fn why(f: Floors) []const u8 {
        return switch (f) {
            .lost => "its load failed",
            .no_room => "has no room for the head's second copy in 4 bits, so neither Mac uses one: every token comes from the whole head",
            .unserved => "cannot make the head's second copy in 4 bits or its kernels, so neither Mac uses one: every token comes from the whole head",
            .no_kernels => "cannot tell the other what its half of the head reaches, its server's MLX has no kernels for it or Metal did not make them: neither Mac does",
            .shared => "",
        };
    }
};

/// Both ranks' `Floors`, and a refusal where a load failed. A floor is a gather more in a step, so both ranks have to share or neither: the lesser of the
/// two words holds for both, and where they differ in what they allow, the log of each says which rank it was and why. `rank`: that one.
fn agreeOnFloors(mine: Floors, can_fuse: bool, can_mix: bool, out: *Verdict) !struct { to: Floors, rank: ?usize = null, fused: bool = false, mix: bool = false } {
    var row: [check_words]i32 = @splat(0);
    row[0] = check_magic;
    row[check_words - 3] = @intFromBool(can_mix);
    // Both ranks must have run and checked the fused chain and settlement.
    row[check_words - 2] = @intFromBool(can_fuse);
    row[check_words - 1] = @backingInt(mine);
    var all: [2 * check_words]i32 = undefined;
    try gatherWords(&row, &all);
    var said: [2]Floors = undefined;
    for (&said, [_][]const i32{ all[0..check_words], all[check_words..] }) |*o, peer|
        o.* = if (peer[0] == check_magic) std.enums.fromInt(Floors, peer[check_words - 1]) orelse return error.Dsv41TpLoadCheck else .lost;
    if (said[0] == .lost or said[1] == .lost) {
        out.* = Verdict.refuse(.failed, "dsv41_tp: the load failed on one of the Macs (its log says why)");
        return .{ .to = .lost };
    }
    const fused = all[check_words - 2] == 1 and all[2 * check_words - 2] == 1;
    const mix = all[check_words - 3] == 1 and all[2 * check_words - 3] == 1;
    const less: usize = @intFromBool(@backingInt(said[1]) < @backingInt(said[0]));
    if (said[0].both() == said[1].both()) return .{ .to = said[less], .fused = fused, .mix = mix };
    std.log.warn("dsv41_tp: one user's token: rank {d} {s}", .{ less, said[less].why() });
    return .{ .to = said[less], .fused = fused, .mix = mix, .rank = less };
}

/// Behind the load: the ranks use of the head's short way (`dspark.shortHead`) what both can.
fn shareFloors(m: *Model, out: *Verdict) !void {
    return shareAs(m, .of(m.mdl), out);
}

fn shareAs(m: *Model, mine: Floors, out: *Verdict) !void {
    const part = &m.mdl.head_part;
    const agreed = try agreeOnFloors(mine, m.mdl.batch.draw_fused != null, m.mdl.batch.wide_hc, out);
    m.mdl.batch.pair_mix = agreed.mix;
    if (!agreed.fused) {
        if (m.mdl.batch.draw_fused) |*f| f.deinit();
        m.mdl.batch.draw_fused = null;
    }
    if (drawn.on()) kit.log.info("dsv41_tp: kernels that draw drafts in few launches: {s}\n", .{if (agreed.fused) "on" else "off, MLX's graph on both Macs"});
    part.shares = agreed.to == .shared;
    if (agreed.to.both() == .neither) dsv41.dropUpper(m.mdl);
    // The load made the texts of what this rank can by itself.
    if (out.isOk() and agreed.to.both() != mine.both()) try dsv41.warmPick(m.mdl, part.shares);
    if (!out.isOk() or part.upper == null or agreed.rank != null) return;
    const what = "dsv41_tp: one user's token, each Mac's half of the head tells the other what its best column reaches: ";
    // Off costs speed, so it is not among the lines that a load always has.
    if (part.shares) kit.log.info(what ++ "on\n", .{}) else std.log.warn(what ++ "off, the servers' MLX has no kernels for it or Metal did not make them", .{});
}

/// What a rank finds before it reads any weight. Each refusal names itself the same way on both ranks.
const Readiness = enum(i32) {
    ok,
    no_gpu,
    no_nax,
    wrong_part,
    bad_table,

    fn why(r: Readiness) []const u8 {
        return switch (r) {
            .ok => "",
            .no_gpu => "dsv41_tp: its kernels need a physical Apple GPU on both Macs",
            .no_nax => "dsv41_tp: its prompt path runs on the GPU matrix units (Apple M5 or later) of both Macs; serve the pack without mlx-serve-dsv41_tp.json on this pair",
            .wrong_part => "dsv41_tp: a rank's Engram tables are cut for another rank (EngramCutPartMismatch)",
            .bad_table => "dsv41_tp: a rank's Engram tables are missing or damaged (its log names the table)",
        };
    }
};

fn readiness(ctx: *const abi.LoadCtx, s: mlx.mlx_stream, rank: u32) Readiness {
    if (!mlx.metalKernelsAvailable() or !mlx.streamIsGpu(s) or mlx.virtualGpu()) return .no_gpu;
    if (!device.naxAvailable()) return .no_nax;
    return tablesReady(config.of(ctx.parsed), ctx.model_dir.slice(), rank);
}

/// Every Engram table's header against the config and this rank.
fn tablesReady(c: *const config.Config, dir: []const u8, rank: u32) Readiness {
    for (c.dsv41_engram_layers[0..c.dsv41_n_engram_layers], 0..) |layer, k| {
        var t = engram.Table.openFor(gpa, dir, layer, c.dsv41_engram_rows[k], c.dsv41_engram_head_dim, .{ .rank = rank, .size = 2 }) catch |e| {
            std.log.warn("dsv41_tp: rank {d}'s Engram table of layer {d}: {t}", .{ rank, layer, e });
            return if (e == error.EngramCutPartMismatch) .wrong_part else .bad_table;
        };
        t.close();
    }
    return .ok;
}

/// The words of a rank's load check: as many as a control message of the host's, so a worker that failed before its load
/// (whose failure message is then what this gather receives) reads as a refusal here.
const check_words = 8;
const check_magic: i32 = 0x44533431;

const LoadOptions = packed struct(u32) {
    drafts: bool,
    ride: u2,
    trial_mode: u2,
    lora: bool,
    group: u8,
    _: u18 = 0,

    const names = .{
        .{ "ride", "DSV41TP_RIDE_ROUNDS" },
        .{ "trial_mode", "MLXTP_TRIAL" },
    };
};

/// Whether this load drafts: the pack parsed with a drafter and this launch did not turn it off.
fn drafting(ctx: *const abi.LoadCtx) bool {
    return config.drafts(ctx.parsed) and config.draftsAllowed(ctx.settings_json.slice());
}

/// What this Mac's kernels follow from: its GPU, by which MLX also cuts its products, then macOS 27's launches and TF32.
/// Both ranks run the indexer, the compressor, the router and the norms whole, so where these differ the ranks round the
/// same rows differently, and no error says so.
fn kernelWords() [2]i32 {
    const d = device.device();
    const gpu = (d.gen & 0xff) << 24 | @as(u32, d.dies) << 16 | (d.gpu_cores & 0xffff);
    // The control message must stay as long as it is. Only the low bits hold kernel flags.
    const flags = @as(i32, @as(u2, @truncate(head16.read()))) << 2 | @as(i32, @intFromBool(int8_head.available())) << 1 | @intFromBool(device.tf32Matmul());
    return .{ @bitCast(gpu), flags };
}

/// Both ranks gather each other's readiness before either reads a weight, and refuse together by the first rank's name
/// that is not ready: alone, one rank would load for minutes and then wait on a peer that refused. Returns that rank.
fn agreeToLoad(mine: Readiness, drafts: bool, armed: bool, out: *Verdict) !?usize {
    const kernels = kernelWords();
    // A setting no build knows is gathered too: refused alone, it would leave the other rank waiting.
    early_work.unasked = .{};
    gap.reset();
    const options: LoadOptions = .{
        .drafts = drafts,
        .ride = @truncate(ride_rounds.read()),
        .trial_mode = trial.read(),
        .lora = armed,
        .group = round.read(),
    };
    const row = [check_words]i32{ check_magic, @bitCast(plan_word), @bitCast(options), expert_vote.Setting.requested().word(), kernels[0], kernels[1], @bitCast(source_low), @backingInt(mine) };
    var all: [2 * check_words]i32 = undefined;
    try gatherWords(&row, &all);
    for ([_][]const i32{ all[0..check_words], all[check_words..] }, 0..) |peer, i| {
        if (peer[0] != check_magic) {
            out.* = Verdict.refuse(.failed, "dsv41_tp: the other rank failed before its load (its log says why): the same pack and this plugin must be on both Macs");
            return null;
        }
        if (peer[1] != row[1] or peer[6] != row[6]) {
            out.* = Verdict.named(.unsupported, if (peer[6] == row[6] and peer[1] ^ row[1] == 1)
                "dsv41_tp: only one Mac has ModelTable.forward_company support, build both plugins with the same server kit"
            else
                "dsv41_tp: the two Macs run different builds of this plugin");
            return null;
        }
        const other: LoadOptions = @bitCast(peer[2]);
        inline for (LoadOptions.names) |x| {
            const here = @field(options, x[0]);
            if (here > 1 or @field(other, x[0]) != here) {
                const expected = if (comptime std.mem.eql(u8, x[0], "trial_mode")) " must be unset on both Macs or 1 on both" else " must be 0 or 1, the same on both Macs";
                out.* = Verdict.refuse(.unsupported, "dsv41_tp: " ++ x[1] ++ expected);
                return null;
            }
        }
        if (options.group == round.unknown_width or other.group != options.group) {
            out.* = Verdict.refuse(.unsupported, std.fmt.comptimePrint("dsv41_tp: DSV41TP_GROUP must be {d} to {d}, the same on both Macs", .{ round.usual_slots, round.max_slots }));
            return null;
        }
        if (other.lora != options.lora) {
            out.* = Verdict.refuse(.unsupported, "dsv41_tp: give the same --lora on both Macs");
            return null;
        }
        if (peer[2] != row[2]) {
            out.* = Verdict.refuse(.unsupported, "dsv41_tp: one Mac loads the pack's drafter and the other does not: give the model the same mtp setting on both");
            return null;
        }
        if (peer[3] != row[3]) {
            out.* = Verdict.refuse(.unsupported, "dsv41_tp: DSV41TP_EXPERT_VOTE must match on both Macs");
            return null;
        }
        const rounded: u2 = @truncate(@as(u32, @bitCast(peer[5])) >> 2);
        if (rounded != @as(u2, @truncate(@as(u32, @bitCast(row[5])) >> 2)) or rounded > 1) {
            out.* = Verdict.refuse(.unsupported, "dsv41_tp: " ++ head16.env ++ " must be 0 or 1, the same on both Macs");
            return null;
        }
        const r = std.enums.fromInt(Readiness, peer[check_words - 1]) orelse return error.Dsv41TpLoadCheck;
        if (r == .ok) continue;
        out.* = .{ .code = .unsupported, .why = .of(r.why()) };
        return i;
    }
    if (all[4] != all[check_words + 4]) {
        out.* = Verdict.refuse(.unsupported, "dsv41_tp: the two Macs have different GPUs and would round the same rows differently: pair Macs with the same chip and GPU cores");
    } else if (all[5] != all[check_words + 5]) {
        out.* = Verdict.refuse(.unsupported, "dsv41_tp: the two Macs would run different kernels: put both on macOS 27 or later, or both on an older one, with the same MLX_ENABLE_TF32");
    }
    return null;
}

/// `row` of both ranks, in rank order.
fn checkTrial(words: trial.Words) !void {
    var got: [2 * words.len]i32 = undefined;
    try gatherWords(&words, &got);
    if (!std.mem.eql(i32, got[0..words.len], got[words.len..])) return error.Dsv41TpRanksDisagree;
}

fn gatherWords(row: []const i32, all: []i32) !void {
    const x = mlx.mlx_array_new_data(row.ptr, &[_]c_int{ 1, @intCast(row.len) }, 2, .int32);
    defer _ = mlx.mlx_array_free(x);
    const g = try collective(.gather)(x);
    defer _ = mlx.mlx_array_free(g);
    try mlx.check(mlx.mlx_array_eval(g));
    if (mlx.mlx_array_size(g) != all.len) return error.Dsv41TpHeaderShape;
    @memcpy(all, (mlx.mlx_array_data_int32(g) orelse return error.NoData)[0..all.len]);
}

/// The first gather commits both ranks to this one, even if a local adapter
/// cannot be opened. No rank goes on to read model weights alone.
fn prepareAdapter(ctx: *const abi.LoadCtx, out: *Verdict) !?adapters.Adapter {
    var adapter = adapters.Adapter.open(std.Io.Threaded.global_single_threaded.io(), gpa, ctx.model_dir.slice(), config.of(ctx.parsed), out) catch |err| blk: {
        if (out.isOk()) out.* = Verdict.named(.unsupported, @errorName(err));
        std.log.warn("dsv41_tp: --lora refused: {s}", .{out.why.slice()});
        break :blk null;
    };
    errdefer if (adapter) |*ad| ad.deinit();
    try agreeAdapter(if (adapter) |ad| ad.loaded.digest else null, out);
    return adapter;
}

fn agreeAdapter(digest: ?u64, out: *Verdict) !void {
    const words: [2]i32 = @bitCast(digest orelse @as(u64, 0));
    const row = [_]i32{ @intFromBool(digest != null), words[0], words[1] };
    var all: [2 * row.len]i32 = undefined;
    try gatherWords(&row, &all);
    if (!out.isOk()) return;
    if (all[0] != 1 or all[row.len] != 1) {
        out.* = Verdict.refuse(.unsupported, "dsv41_tp: one Mac refused --lora, check its adapter and log");
    } else if (!std.mem.eql(i32, all[0..row.len], all[row.len..])) {
        out.* = Verdict.refuse(.unsupported, "dsv41_tp: different --lora weights, config or scale on the two Macs");
    }
}

fn loadWithAdapter(ctx: *const abi.LoadCtx, s: mlx.mlx_stream, rank: u32, adapter: ?*const adapters.Adapter) !*Model {
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = ctx.model_dir.slice();
    const m = try gpa.create(Model);
    errdefer gpa.destroy(m);
    const pool = table_back.Pool.limit();
    errdefer pool.restore();
    const sh: kit.weights.shard.Shard = .{ .rank = rank, .size = 2, .stages = true };
    m.* = .{ .pool = pool, .cfg = config.of(ctx.parsed).*, .s = s, .weights = try adapters.loadPack(io, gpa, dir, drafting(ctx), sh, adapter), .mdl = undefined };
    errdefer m.weights.deinit();
    m.dir = try gpa.dupeSentinel(u8, dir, 0);
    errdefer gpa.free(m.dir);
    m.trace_prompts = rank == 0 and pass_trace.wanted();
    m.split = .of(ctx.host, tables.mb);
    dsv41.clusterHooks().tp_sum = collective(.sum);
    dsv41.clusterHooks().tp_gather = collective(.gather);
    errdefer dsv41.clusterHooks().* = .{};
    m.mdl = try dsv41.init(gpa, &m.cfg, &m.weights, s, .{ .act = dsv41.load_act, .tp = sh, .pack_dir = dir, .drafts = drafting(ctx) });
    errdefer m.mdl.deinit();
    if (adapter) |ad| try ad.publish(dir);
    kit.log.info("dsv41_tp: one row's launches that ring and wait for the link themselves: {s}\n", .{if (inside.counts() != null) "on; one that waits for about 2.7 s gives up and both servers end, but for the first 2,000 waits, the layers in front of a table the host waits for, and steps of several rows" else "off, this server's MLX has none"});
    return m;
}

fn unload(mp: *anyopaque) callconv(.c) void {
    const m: *Model = @ptrCast(@alignCast(mp));
    m.ahead.clear();
    m.letGo();
    m.split.follow(false);
    gap.end(null);
    engram.Prefetch.quiet();
    var it = m.slots.valueIterator();
    while (it.next()) |st| {
        st.*.deinit();
        gpa.destroy(st.*);
    }
    m.slots.deinit(gpa);
    m.mdl.deinit();
    m.weights.deinit();
    dsv41.clusterHooks().* = .{};
    gpa.free(m.dir);
    m.pool.restore();
    gpa.destroy(m);
}

/// One forward, the same on both ranks: the host hands each rank the same mode, slots, ids, positions and logits mode. One
/// slot's rows run alone (a prompt comes whole, `Caps.whole_prompt_prefill`), several slots' next tokens as one step.
fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    return forwardOne(mp, f, null, out);
}

fn forwardCompany(mp: *anyopaque, f: *const abi.Forward, company: *const ride_rounds.Company, out: *abi.ForwardOut) callconv(.c) Verdict {
    return forwardOne(mp, f, if (f.mode == .prefill and f.media.ctx == null) company else null, out);
}

fn forwardOne(mp: *anyopaque, f: *const abi.Forward, company: ?*const ride_rounds.Company, out: *abi.ForwardOut) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    var head: pass_trace.Head = undefined;
    const probe = head.begin(m.trace_prompts and f.mode == .prefill, if (f.cache_ops) |ops| pass_trace.from(ops) else null);
    const ids = f.tokens.slice();
    const served = unserved(f, if (f.media.ctx != null) m.mdl.imageRows(ids) else 0, m.cfg.hidden_size);
    if (!served.isOk()) return served;
    const ablates = ablationServed(m, f);
    if (!ablates.isOk()) return ablates;
    for (ids) |t| if (t >= m.cfg.vocab_size) return Verdict.refuse(.failed, "dsv41_tp: token id past the vocabulary");
    if (early_work.on() and m.mdl.dspark != null and early_work.unasked.step(f, dist.rank))
        std.log.warn("dsv41_tp: {d} steps of one row came as forwards, and this server has not asked for plain_rounds yet: if it does not know it, no plain step begins early", .{early_work.Unasked.enough});
    const slots: []const u32 = if (f.slots.len > 0) f.slots.slice() else &.{0};
    const positions: []const u32 = if (f.positions.len > 0) f.positions.slice() else &.{0};
    // Another request's too, so another user's prompt costs a plain step the layers begun for it. Kept, they would stand in front of the prompt's launches
    // while they wait for the link, a wait that has an end (`fence_inside`). Nobody has shown that they cannot reach it.
    m.letGo();
    const fresh = f.mode != .batched_rows and positions[0] == 0;
    // Before picture processing, cache-boundary cuts, riders or the first whole-chunk vote.
    const reading = trial.listens() and f.mode != .batched_rows and (fresh or ids.len > 1);
    const outer = if (reading and m.between) trial.Saved.take() else null;
    defer if (outer) |*o| o.restore();
    if (reading) trial.begins(ids, positions[0], checkTrial) catch |e| return Verdict.named(.failed, @errorName(e));
    defer if (reading) trial.finish();
    if (!fresh) for (slots, positions) |slot, pos| if (m.at(slot, pos) == null) return Verdict.refuse(.failed, "dsv41_tp: the position does not follow the slot's state");
    var pics: images.Rows = if (f.media.ctx == null) .{} else m.pictures(ids, .{ .ctx = f.media.ctx }) catch |e| return Verdict.named(.failed, @errorName(e));
    defer pics.deinit(gpa);
    // A long tail of a prompt whose start is held asks too: its first chunk's rows are read as a fresh one's are.
    const whole = if (fresh or (f.mode != .batched_rows and ids.len > dsv41.LEAD_MIN)) blk: {
        const held = m.at(slots[0], positions[0]);
        const hist: []const u32 = if (fresh) &.{} else held.?.hist.items;
        const body = if (held) |st| st.prefix.body(positions[0], ids) else ids.len - 1;
        const chunked = body + riders(m, f.logits, positions[0], ids, body);
        break :blk checkRanksAgree(ids, pics.keys, f.logits, dsv41.firstWhole(m.mdl, hist, positions[0], ids[0..chunked])) catch |e| {
            std.log.err("dsv41_tp: the ranks do not hold the same prompt: {t}", .{e});
            return Verdict.named(.failed, @errorName(e));
        };
    } else false;
    const progress = if (f.size >= @offsetOf(abi.Forward, "progress") + @sizeOf(?*u64)) f.progress else null;
    const logits = (if (f.mode == .batched_rows) runBatch(m, slots, ids, f.logits) else runArmed(m, f, slots[0], ids, positions[0], whole, progress, pics, company, probe)) catch |e| {
        // Some layers hold the step's rows and some do not: a retry at the same position must not find these states.
        for (slots) |slot| m.fail(slot);
        if (e != error.Cancelled) std.log.err("dsv41_tp: the forward failed: {t}", .{e});
        return Verdict.named(.failed, @errorName(e));
    };
    out.logits = .{ .ctx = logits.ctx };
    if (probe) |h| h.finish(f.rows, positions[0]);
    return .ok;
}

/// `.ok` where `f`'s ablations are ones this plugin runs and continue the rows their slots hold. Both ranks get the same
/// tables, so both refuse or neither does, before any collective.
fn ablationServed(m: *const Model, f: *const abi.Forward) Verdict {
    ablation.check(f, m.cfg.hidden_size, m.mdl.n_layers) catch |e| return .{ .code = .unsupported, .why = .of(switch (e) {
        error.AblationSites => "dsv41_tp: only a layered ablation profile whose one site is attn",
        error.AblationKey => "dsv41_tp: an ablation needs the host's key",
        else => "dsv41_tp: the ablation table does not fit the model",
    }) };
    for (f.slots.slice(), f.positions.slice(), 0..) |slot, pos, k| {
        const st = m.at(slot, pos) orelse continue;
        if (!ablation.continues(st, f, k)) return Verdict.refuse(.failed, "dsv41_tp: the slot's rows were computed under another ablation");
    }
    return .ok;
}

/// `.ok` where this route serves `f`, else the refusal that names what it does not. `image_rows`: the picture positions in
/// its ids, each of which needs a row of `hidden` in its media.
fn unserved(f: *const abi.Forward, image_rows: usize, hidden: usize) Verdict {
    const no = struct {
        fn no(comptime why: []const u8) Verdict {
            return Verdict.refuse(.unsupported, "dsv41_tp: " ++ why);
        }
    }.no;
    if (f.mode == .verify) return no("no speculative decoding by the engine's own drafters");
    if (f.capture_layers.len > 0) return no("no layer capture");
    if (f.embeds.ctx != null) return no("token ids only, no embeddings");
    if (f.media.ctx != null) {
        if (image_rows == 0) return no("media with no picture position in its ids");
        if (!f.prefill or f.mode == .batched_rows) return no("pictures in a prompt step only");
        if (f.media_offset != 0 or mlx.mlx_array_size(.{ .ctx = f.media.ctx }) != image_rows * hidden) return no("a prompt step brings the rows of its own picture positions");
    }
    if (f.rows == 0 or f.ids.ctx != null) return no("the tensor route hands the ids on the host");
    if (f.mode != .batched_rows) {
        if (f.slots.len > 1 or f.positions.len > 1) return no("several slots' rows only as a batched decode step");
        return if (f.tokens.len != f.rows) no("the tensor route hands the ids on the host") else .ok;
    }
    if (f.rows != 1) return no("a batched step takes one token a slot (no batched verify or prompt)");
    if (f.slots.len == 0 or f.tokens.len != f.slots.len or f.positions.len != f.slots.len) return no("a batched step takes a token and a position a slot");
    const slots = f.slots.slice();
    for (slots, 0..) |s, k| if (std.mem.indexOfScalar(u32, slots[0..k], s) != null) return no("a slot twice in one batched step");
    return .ok;
}

/// Every slot's next token, the logits `[slots, vocab]` in the host's order. Past `Kernels.stepSlots` slots the steps run one
/// after another, cut alike on both ranks.
fn runBatch(m: *Model, slots: []const u32, ids: []const u32, want: abi.Logits) !A {
    var sc = dsv41.Scope.init(gpa, m.s);
    defer sc.deinit();
    var parts: std.ArrayList(A) = .empty;
    defer parts.deinit(gpa);
    var lo: usize = 0;
    while (lo < slots.len) {
        const hi = @min(slots.len, lo + m.mdl.batch.stepSlots());
        var states: [round.max_slots]*dsv41.State = undefined;
        for (slots[lo..hi], states[0 .. hi - lo]) |slot, *st| st.* = m.slots.get(slot).?;
        // A lone slot's step is the one-slot step.
        const y = if (hi - lo == 1) try dsv41.extendLast(m.mdl, gpa, states[0], ids[lo..hi], .{}) else try batch.step(m.mdl, gpa, states[0 .. hi - lo], ids[lo..hi]);
        try parts.append(gpa, try sc.keep(y));
        lo = hi;
    }
    return handOut(m, sc.out(try sc.concat(parts.items, 0)), want);
}

/// `logits` (freed here) as the host takes them, `[rows, vocab]`; evaluated and dropped where it asks for none.
fn handOut(m: *const Model, logits: A, want: abi.Logits) !A {
    defer _ = mlx.mlx_array_free(logits);
    if (want == .none) {
        // Both ranks finish the step's collectives here: the host evaluates nothing it was not handed.
        try mlx.check(mlx.mlx_array_eval(logits));
        return .{ .ctx = null };
    }
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_reshape(&o, logits, &[_]c_int{ -1, @intCast(m.mdl.vocab) }, 2, m.s));
    return o;
}

pub const native_drafter: abi.NativeDrafter = .{
    .step = &draftStep,
    .verify = &draftVerify,
    .finish = &draftFinish,
    .active = &draftsHere,
    .verify_group = &draftVerifyGroup,
    .finish_group = &draftFinishGroup,
    .group_width = &groupWidth,
    .step_group = &draftStepGroup,
};

/// `native_drafter`, and with a kit that has the field, that a round without drafts is this model's plain step.
const drafter_table: abi.NativeDrafter = blk: {
    var t = native_drafter;
    if (early_work.hooked) t.plain_rounds = &plainRounds;
    if (early_work.samples) t.plain_sampled = &plainSampled;
    if (early_work.groups) t.plain_group = &plainGroup;
    break :blk t;
};

fn plainRounds(_: *anyopaque) callconv(.c) bool {
    early_work.unasked.asked = true;
    return early_work.on();
}

fn plainSampled(_: *anyopaque) callconv(.c) bool {
    return early_work.samples;
}

/// The most requests whose plain steps come as one round. The server prices them for each number of requests by four plain steps, which costs more
/// than it saves where many come and go and drafts pay.
const most_together = 4;

fn plainGroup(_: *anyopaque) callconv(.c) u32 {
    return if (early_work.together()) most_together else 0;
}

fn groupWidth(mp: *anyopaque) callconv(.c) u32 {
    const m: *Model = @ptrCast(@alignCast(mp));
    return @intCast(m.mdl.batch.group_slots);
}

/// Whether this load drafts: the stages are in the pack and the launch left them on.
fn draftsHere(mp: *anyopaque) callconv(.c) bool {
    const m: *Model = @ptrCast(@alignCast(mp));
    return m.mdl.dspark != null;
}

/// One request's draft round: the committed token and the drafts after it, verified.
const Round = struct {
    slot: u32,
    st: *dsv41.State,
    /// The rows' ids, the committed token first.
    ids: [1 + round.max_drafts]u32,
    block: round.Block = .{},
    /// The stages made the block. The host supplied a copy otherwise.
    drafted: bool = false,
    drawing: bool = false,

    fn calibration(r: *const Round) *kit.spec.rounds.Calibration {
        return if (r.drawing) &r.st.draw_calib else &r.st.calib;
    }
};

/// The first slot supplies the group's mask. Compare handles only within
/// this call, on each rank. An unrelated mask needs its own target rows.
fn drawBlocker(f: *const abi.Forward, mask: A) ?round_gaps.Old {
    if (f.draft_ids.len > 0) return .copy;
    if (f.accept_cap == 0) return .cap;
    if (f.suppress_mask.ctx != mask.ctx) return .mask;
    const law = lawOf(f);
    if (law.temperature <= 0) return .greedy;
    if (law.filtered()) return .filter;
    return null;
}

/// `.ok` where a round can start at `f`'s slot, else the refusal that names why not. Nothing has moved.
fn roundServed(m: *Model, f: *const abi.Forward) Verdict {
    const no = struct {
        fn no(comptime why: []const u8) Verdict {
            return Verdict.refuse(.unsupported, "dsv41_tp: " ++ why);
        }
    }.no;
    if (m.mdl.dspark == null) return no("this load has no drafter");
    if (f.rows != 1 or f.slots.len != 1 or f.tokens.len != 1 or f.positions.len != 1) return no("a draft round takes one request and its one committed token");
    if (f.tokens.slice()[0] >= m.cfg.vocab_size) return Verdict.refuse(.failed, "dsv41_tp: token id past the vocabulary");
    const copy = f.draft_ids.slice();
    for (copy[0..round.allowed(copy, f.accept_cap, f.stop_ids.slice())]) |id| {
        if (id >= m.cfg.vocab_size) return Verdict.refuse(.failed, "dsv41_tp: copied draft id past the vocabulary");
    }
    if (m.at(f.slots.slice()[0], f.positions.slice()[0]) == null) return Verdict.refuse(.failed, "dsv41_tp: the position does not follow the slot's state");
    return ablationServed(m, f);
}

/// How many tokens the stages draft for each of `slots` requests.
fn draftWidth(m: *const Model, slots: usize) usize {
    return round.draftWidth(m.mdl.dspark.?.block, slots, m.mdl.batch.round_rows, dsv41.tp_moe_cap);
}

/// The host can mix copies, stage drafts and plain tokens in one verify. Compact just the stage
/// inputs, then put every block back in host order for the single trunk pass. Returns how many requests the stages drafted for in here.
fn openRounds(m: *Model, fs: []const abi.Forward, rounds: []Round, results: []A, greedy_mask: ?A, work: *drawn.Work) !usize {
    const draw = greedy_mask != null and drawn.on();
    var plan: drawn.Plan = .{ .store = &work.late };
    var sources: [round.max_slots]?drawn.Source = @splat(null);
    if (draw) std.mem.swap(drawn.Store, &m.ahead.proposals, &work.early);
    var all: [round.max_slots]*dsv41.State = undefined;
    var states: [round.max_slots]*dsv41.State = undefined;
    var first: [round.max_slots]u32 = undefined;
    var drafts: [round.max_slots]?*round.Block = undefined;
    var ready: [round.max_slots]?*round.Block = @splat(null);
    var count: usize = 0;
    const limit = m.mdl.batch.round_rows;
    const width = draftWidth(m, fs.len);
    var early: usize = 0;
    for (fs, rounds, all[0..fs.len], sources[0..fs.len]) |*f, *r, *known, *source| {
        const slot = f.slots.slice()[0];
        const st = m.at(slot, f.positions.slice()[0]).?;
        known.* = st;
        r.* = .{ .slot = slot, .st = st, .ids = undefined };
        r.ids[0] = f.tokens.slice()[0];
        if (f.draft_ids.len > 0) {
            r.block.n = round.allowed(f.draft_ids.slice(), f.accept_cap, f.stop_ids.slice());
            @memcpy(r.block.ids[0..r.block.n], f.draft_ids.slice()[0..r.block.n]);
        } else if (f.accept_cap > 0) {
            r.drafted = true;
            const request = if (draw and f.suppress_mask.ctx == greedy_mask.?.ctx) drawn.Request.init(st, lawOf(f), f.stop_ids.slice()) else null;
            if (m.ahead.place(slot, st.n, r.ids[0], width)) |i| {
                if (request) |req| source.* = work.early.find(i, req);
                work.verify.gpu = fs.len == 1 and source.* != null and m.ahead.solo and st.late.items.len == 0 and
                    m.first.begun.late == null and m.together.begun.late == null and gap.on().freed and dspark.canFree(m.mdl, st, st.n);
                ready[i] = &r.block;
                early += 1;
                continue;
            }
            states[count] = st;
            first[count] = r.ids[0];
            if (request) |req| {
                source.* = .{ .store = plan.store, .i = plan.store.n };
                plan.add(count, req);
            }
            drafts[count] = &r.block;
            count += 1;
        }
    }
    round_gaps.mark(.placed);
    if (early > 0) {
        try dspark.read(m.ahead.picked, ready[0..m.ahead.n], width);
        try m.ahead.took();
    }
    round_gaps.mark(.picks);
    m.ahead.clear();
    m.letGo();
    try dspark.catchUp(m.mdl, gpa, all[0..fs.len]);
    try dspark.draftWith(m.mdl, gpa, states[0..count], first[0..count], drafts[0..count], width, plan.active());
    var blocks: [round.max_slots]batch.Block = undefined;
    var rows = fs.len;
    // Every draft a request may verify, before the rules cut it.
    var offered: [round.max_slots]u32 = undefined;
    for (fs, rounds, offered[0..fs.len], sources[0..fs.len]) |*f, *r, *all_of, src| {
        r.drawing = src != null;
        if (r.drafted) {
            const n = round.allowed(r.block.ids[0..r.block.n], f.accept_cap, f.stop_ids.slice());
            if (n != width) work.verify.gpu = false;
            all_of.* = n;
            r.block.n = round.worth(&r.block, n, r.calibration(), f.round_ms.slice());
        } else all_of.* = r.block.n;
        rows += r.block.n;
    }
    // Long copies can push even a three-token stage past the limit.
    // Split verifies retain the full width requested by the sampling host, up to what one pass holds.
    const most = if (greedy_mask != null) limit else batch.split_rows;
    const sure = if (greedy_mask != null) @min(round.sure_rows, most) else most;
    if (rows > sure) {
        var offers: [round.max_slots]round.Offer = undefined;
        for (rounds, offers[0..fs.len]) |*r, *o| {
            o.* = .from(&r.block, if (r.drafted) r.calibration() else null, &r.st.copies);
        }
        round.fit(offers[0..fs.len], most, sure, if (greedy_mask != null) round.learnedLevel(fs.len, &m.mdl.batch.price) else null);
        for (rounds, offers[0..fs.len]) |*r, o| r.block.n = o.keep;
    }
    if (greedy_mask != null and row_steps.serves(fs.len)) endOnStep(m, rounds, offered[0..fs.len], most);
    // Freeze every width before consulting a sampled id. The confidence
    // chain cannot depend on this proposal or on any later one.
    var at: usize = 0;
    for (fs, rounds, blocks[0..fs.len], sources[0..fs.len]) |*f, *r, *block, src| {
        var law = if (greedy_mask != null) lawOf(f) else sampled.Law{};
        if (src) |from| r.block.n = try work.verify.offer(from, at, r.block.ids[0..r.block.n], &law);
        @memcpy(r.ids[1..][0..r.block.n], r.block.ids[0..r.block.n]);
        block.* = .{ .st = r.st, .ids = r.ids[0 .. 1 + r.block.n], .law = law };
        at += block.ids.len;
    }
    if (greedy_mask != null and round_gaps.on()) {
        round_gaps.load = .{ .slots = fs.len, .rows = at, .reused = early, .late = count };
        for (rounds, fs) |*r, *f| {
            if (r.drawing) {
                round_gaps.load.offered += r.block.n;
            } else {
                round_gaps.load.fallback(drawBlocker(f, greedy_mask.?) orelse if (draw) .missed else .greedy);
            }
            round_gaps.load.copied += @intFromBool(!r.drafted and r.block.n > 0);
        }
        round_gaps.mark(.chosen);
    }
    var mask = greedy_mask;
    if (draw) for (fs[1..]) |*f| {
        if (f.suppress_mask.ctx == greedy_mask.?.ctx) continue;
        var sc = dsv41.Scope.init(gpa, m.s);
        defer sc.deinit();
        mask = try work.masks(&sc, fs, blocks[0..fs.len], m.mdl.vocab);
        break;
    };
    if (work.verify.count != 0) {
        work.verify.fused = m.mdl.batch.fusedDraw(fs.len);
        m.mdl.batch.proposals = &work.verify;
    }
    defer m.mdl.batch.proposals = null;
    try batch.verify(m.mdl, gpa, blocks[0..fs.len], results, mask);
    return count;
}

/// Moves the end of a round of many requests to a step of its price where that buys more tokens a ms (`round.toStep`). Both ranks decide alike: the
/// confidences, the counts and the price are the same words on both.
fn endOnStep(m: *Model, rounds: []Round, offered: []const u32, limit: usize) void {
    const price = &m.mdl.batch.price;
    var buf: [round.max_slots]round.Offer = undefined;
    const offers = buf[0..rounds.len];
    var own = rounds.len;
    for (rounds, offers, offered) |*r, *o, n| {
        const rule = r.block.n;
        own += rule;
        r.block.n = n;
        o.* = .from(&r.block, if (r.drafted) r.calibration() else null, &r.st.copies);
        r.block.n = rule;
    }
    const known = round.toStep(offers, own, limit, price) != null;
    if (round_gaps.on()) {
        m.look.n = rounds.len;
        for (rounds, offers, m.look.lanes[0..rounds.len]) |*r, *o, *lane| lane.* = .{
            .slot = r.slot,
            .rule = r.block.n,
            .new = if (known) o.keep else r.block.n,
            .ids = r.block.ids,
            .chance = o.chance,
        };
    }
    if (known) for (rounds, offers) |*r, o| {
        r.block.n = o.keep;
    };
}

/// Commits the round's token and its first `accepted` drafts; the rest leave no trace.
fn closeRound(m: *Model, r: *const Round, accepted: u32) !void {
    std.debug.assert(accepted <= r.block.n);
    try r.st.settle(m.mdl, 1 + accepted);
    if (!r.drafted and r.block.n != 0) r.st.copies.observe(kit.spec.rounds.CopyStats.STRONG, r.block.n, accepted);
    if (r.drafted) for (r.block.sure[0..@min(r.block.n, accepted + 1)], 0..) |c, k| r.calibration().observe(c, k < accepted);
}

/// A pass broke off with some layers advanced. Drop every participating state.
fn roundLost(m: *Model, rounds: []const Round, e: anyerror) Verdict {
    m.n_open = 0;
    m.ahead.clear();
    m.letGo();
    for (rounds) |*r| m.fail(r.slot);
    kit.log.err("dsv41_tp: the draft round failed: {t}\n", .{e});
    return Verdict.named(.failed, @errorName(e));
}

/// A greedy request's round, or a sampled one's plain step, whole (`NativeDrafter.step`). Every rank runs it and ends on the same tokens: the drafts, how
/// many are verified and the trunk's picks all come from gathered words and the host's own.
fn draftStep(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    const served = roundServed(m, f);
    if (!served.isOk()) return served;
    if (m.n_open != 0) return Verdict.refuse(.failed, "dsv41_tp: a verify is still open");
    if (early_work.on() and f.accept_cap == 0 and f.draft_ids.len == 0) {
        m.open[0] = .{ .slot = f.slots.slice()[0], .st = undefined, .ids = undefined };
        plainRound(m, f, out) catch |e| return roundLost(m, m.open[0..1], e);
        return .ok;
    }
    if (early_work.samplerOf(f) != null) return Verdict.refuse(.unsupported, "dsv41_tp: only a plain step calls a sampler");
    const one: *[1]abi.ForwardOut = @ptrCast(out);
    stepRounds(m, &.{f.*}, one) catch |e| return roundLost(m, m.open[0..1], e);
    return .ok;
}

/// A plain step as a round without drafts: the forward `extendLast` runs, its pick on both ranks, one wait. The first
/// layers of the step after it go out behind the head, from the pick on the GPU.
fn plainRound(m: *Model, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    const slot = f.slots.slice()[0];
    const id = f.tokens.slice()[0];
    const st = m.at(slot, f.positions.slice()[0]).?;
    m.ahead.clear();
    m.together.clear();
    // Both ranks' word on the late rows this step's layers read.
    var told: [late_rows.most]A = @splat(.{ .ctx = null });
    defer for (&told) |*x| dsv41.hold(x, .{ .ctx = null });
    const layers = dsv41.aheadLayers(m.mdl);
    const reads = m.mdl.engrams.len > 0 and m.mdl.engrams[0].layer < layers;
    var twin: A = .{ .ctx = null };
    defer dsv41.hold(&twin, .{ .ctx = null });
    const sampler = early_work.samplerOf(f);
    if (st.tally.step.ran == 0) st.tally.crossed.begin(2 * m.mdl.n_layers + @intFromBool(m.mdl.head_part.shares and sampler == null));
    var before: ?dsv41.Before = null;
    defer if (before) |*b| b.deinit(gpa);
    const pick = blk: {
        defer m.first.clear();
        const begun = m.first.match(slot, st.n, id);
        if (begun) |b| if (b.late != null) {
            before = try .of(gpa, st);
        };
        const pick = try dsv41.stepPick(m.mdl, gpa, st, id, &.{ .begun = begun, .mask = .{ .ctx = f.suppress_mask.ctx }, .twin = if (reads) &twin else null, .sampler = sampler });
        st.tally.step.ran += 1;
        st.tally.step.taken += @intFromBool(begun != null);
        if (begun) |b| if (b.late) |l| for (&told, &l.rows) |*x, *r| dsv41.hold(x, r.told);
        break :blk pick;
    };
    defer _ = mlx.mlx_array_free(pick);
    const begins = dsv41.canBegin(m.mdl, st);
    if (begins) {
        const late = if (reads) blk: {
            const own = twin;
            twin = .{ .ctx = null };
            var shapes: [late_rows.most]late_rows.Shape = undefined;
            break :blk try late_rows.Late.open(gpa, dsv41.lateShapes(m.mdl, 1, &shapes), dsv41.lateSource(m.mdl, st), own);
        } else null;
        m.first.begun.late = late;
        if (late) |l| if (early_work.eager_link) l.settle(&.{try picked(pick)});
        // An error here ends the round though its token is known: the other rank may have begun already, and its link calls would meet this rank's next ones.
        try dsv41.beginStep(m.mdl, gpa, st, pick, layers, &m.first.begun);
        st.tally.step.begun += 1;
        st.tally.layers += @intCast(layers);
        if (early_work.host_waits) try dsv41.evalAll(&.{m.first.begun.x});
    }
    var next = try picked(pick);
    // The GPU and both links wait for this row. Mostly MLX's thread has begun its read by now.
    if (m.first.begun.late) |l| l.settle(&.{next});
    const said = try late_rows.Late.said(&told);
    const again = !std.meta.eql(said, @splat(.there));
    if (again) next = try stepAgain(m, st, id, f, &before.?, said);
    if (begins and !again) {
        m.first = .{ .slot = slot, .pos = st.n, .id = next, .there = true, .begun = m.first.begun };
        if (std.mem.indexOfScalar(u32, f.stop_ids.slice(), next) != null) m.first.clear();
    }
    out.round = .{ .n = 1, .accepted = 0, .next_token = next, .rows = 1, .position = st.n };
    out.round.tokens[0] = id;
}

/// The plain step that just ran, once more: a rank had no late row for it. Both ranks come here, by the same word. The layers begun
/// behind it stand on a wrong token and go. The host waits for this run's rows, however long the drive takes, and nothing is begun
/// behind it, so a drive that stays slow costs time only. A read that fails here too ends the round as in any other step.
fn stepAgain(m: *Model, st: *dsv41.State, id: u32, f: *const abi.Forward, before: *const dsv41.Before, said: [2]late_rows.Status) !u32 {
    m.first.clear();
    before.back(st);
    const t0 = round_gaps.now();
    const pick = try dsv41.stepPick(m.mdl, gpa, st, id, &.{ .begun = null, .mask = .{ .ctx = f.suppress_mask.ctx }, .sampler = early_work.samplerOf(f) });
    defer _ = mlx.mlx_array_free(pick);
    const next = try picked(pick);
    st.tally.again += 1;
    std.log.warn("dsv41_tp: Engram rows for a plain step, rank 0: {s}, rank 1: {s}; the step ran again with reads the host waits for, in {d} ms", .{ rowsWord(said[0]), rowsWord(said[1]), @divTrunc(round_gaps.now() - t0, std.time.ns_per_ms) });
    return next;
}

fn rowsWord(s: late_rows.Status) []const u8 {
    return switch (s) {
        .there => "there",
        .slow => std.fmt.comptimePrint("not there after {d} ms", .{late_rows.Late.most_ns / std.time.ns_per_ms}),
        else => "not read",
    };
}

fn picked(pick: A) !u32 {
    try dsv41.evalAll(&.{pick});
    return @intCast((mlx.mlx_array_data_int32(pick) orelse return error.NoData)[0]);
}

fn lawOf(f: *const abi.Forward) sampled.Law {
    if (f.size < @offsetOf(abi.Forward, "min_p") + @sizeOf(f32)) return .{};
    return .{ .temperature = f.draft_temperature, .top_p = f.top_p, .top_k = f.top_k, .min_p = f.min_p, .seed = f.draft_seed };
}

fn lawServed(f: *const abi.Forward) bool {
    if (f.size < @offsetOf(abi.Forward, "min_p") + @sizeOf(f32)) return false;
    const law = lawOf(f);
    return std.meta.eql(law, .{}) or (law.temperature > 0 and law.serves());
}

/// The host sends the same sampling fields to both ranks. A mixed sampled group can carry one mask per slot.
/// A slot whose law the fused round does not draw sends the whole group back to verify_group before we start any collective.
fn draftStepGroup(mp: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    // Alone only a sampled request comes here: a greedy one has `step`.
    if (n == 0 or n > m.mdl.batch.group_slots or (n == 1 and fs[0].draft_temperature == 0)) return Verdict.refuse(.unsupported, "dsv41_tp: invalid group width");
    if (m.mdl.tp.size != 2 or m.mdl.tp.rank > 1) return Verdict.refuse(.unsupported, "dsv41_tp: greedy groups require a tensor pair");
    const mask: A = .{ .ctx = fs[0].suppress_mask.ctx };
    var mixed = false;
    for (fs[0..n], 0..) |*f, i| {
        if (!lawServed(f)) return Verdict.refuse(.unsupported, "dsv41_tp: sampled groups need a split verify");
        const a: A = .{ .ctx = f.suppress_mask.ctx };
        if (i != 0 and a.ctx == mask.ctx) continue;
        if (i != 0) mixed = true;
        if (a.ctx != null and (mlx.mlx_array_dtype(a) != .bool_ or !std.mem.eql(c_int, mlx.getShape(a), &.{@intCast(m.mdl.vocab)})))
            return Verdict.refuse(.failed, "dsv41_tp: expected a boolean suppress mask over the vocabulary");
    }
    if (mixed) {
        const eligible = for (fs[0..n]) |*f| {
            if (drawBlocker(f, mask) == null) break true;
        } else false;
        if (!eligible or !drawn.on()) return Verdict.refuse(.unsupported, "dsv41_tp: greedy slots must share a suppress mask");
    }
    if (m.n_open != 0) return Verdict.refuse(.failed, "dsv41_tp: a verify is still open");
    const served = groupServed(m, fs[0..n]);
    if (!served.isOk()) return served;
    // A round inside a prompt keeps the pass's buffer limits on both ranks.
    m.split.follow(m.mdl.chunk == null and tables.serves(n));
    defer m.split.follow(false);
    if (plainOnly(fs[0..n])) {
        for (fs[0..n], m.open[0..n]) |*f, *r| r.* = .{ .slot = f.slots.slice()[0], .st = undefined, .ids = undefined };
        plainTogether(m, fs[0..n], outs[0..n]) catch |e| return roundLost(m, m.open[0..n], e);
        return .ok;
    }
    stepRounds(m, fs[0..n], outs[0..n]) catch |e| return roundLost(m, m.open[0..n], e);
    return .ok;
}

/// Whether the round asks for no draft of anyone: the host's plain group (`NativeDrafter.plain_group`), or greedy drafters at the end of
/// their budgets, whose picks are the same. Drafters that sample without the host's sampler draw by their own law, in a round.
fn plainOnly(fs: []const abi.Forward) bool {
    if (fs.len < 2 or fs.len > batch.max_states or !early_work.together()) return false;
    const has_sampler = early_work.samplerOf(&fs[0]) != null;
    for (fs) |*f| if (f.accept_cap != 0 or f.draft_ids.len != 0 or (!has_sampler and f.draft_temperature > 0)) return false;
    return true;
}

/// `plainRound` for several requests: the step `runBatch` runs, its picks on both ranks, one wait. The first layers of the step after
/// it go out behind the head for the requests that go on.
fn plainTogether(m: *Model, fs: []const abi.Forward, outs: []abi.ForwardOut) !void {
    const n = fs.len;
    // What the stages drafted ahead for others stays, as beside a batched forward.
    m.first.clear();
    var states: [batch.max_states]*dsv41.State = undefined;
    var slots: [batch.max_states]u32 = undefined;
    var pos: [batch.max_states]usize = undefined;
    var ids: [batch.max_states]u32 = undefined;
    // The rows of the requests that go on.
    var on: [batch.max_states]u32 = undefined;
    var staying: [batch.max_states]*dsv41.State = undefined;
    var k: usize = 0;
    const o = &m.together;
    var begins = true;
    for (fs, 0..) |*f, i| {
        slots[i] = f.slots.slice()[0];
        ids[i] = f.tokens.slice()[0];
        states[i] = m.at(slots[i], f.positions.slice()[0]).?;
        pos[i] = states[i].n;
        if (early_work.endsHere(f)) continue;
        begins = begins and dsv41.canBegin(m.mdl, states[i]);
        on[k] = @intCast(i);
        staying[k] = states[i];
        k += 1;
    }
    const begun = o.match(slots[0..n], pos[0..n], ids[0..n]);
    if (begun == null) o.clear();
    // One request goes on alone, in steps of its own.
    begins = begins and k > 1 and (begun != null or o.begins());
    var told: [late_rows.most]A = @splat(.{ .ctx = null });
    defer for (&told) |*x| dsv41.hold(x, .{ .ctx = null });
    const layers = dsv41.aheadLayers(m.mdl);
    const reads = begins and m.mdl.engrams.len > 0 and m.mdl.engrams[0].layer < layers;
    var next: A = .{ .ctx = null };
    defer dsv41.hold(&next, .{ .ctx = null });
    var twin: A = .{ .ctx = null };
    defer dsv41.hold(&twin, .{ .ctx = null });
    var before: [batch.max_states]dsv41.Before = undefined;
    var kept: usize = 0;
    defer for (before[0..kept]) |*b| b.deinit(gpa);
    var plain: batch.Plain = .{ .mask = .{ .ctx = fs[0].suppress_mask.ctx }, .sampler = early_work.samplerOf(&fs[0]) };
    const picks = blk: {
        defer if (begun != null) o.took();
        const late = if (begun) |b| b.late else null;
        if (late != null) for (states[0..n]) |st| {
            before[kept] = try .of(gpa, st);
            kept += 1;
        };
        plain.begun = begun;
        if (begins) {
            plain.on = on[0..k];
            plain.next = &next;
            if (reads) plain.twin = &twin;
        }
        const picks = try batch.stepPicks(m.mdl, gpa, states[0..n], ids[0..n], &plain);
        for (states[0..n]) |st| {
            st.tally.group.ran += 1;
            st.tally.group.taken += @intFromBool(begun != null);
        }
        if (late) |l| for (&told, &l.rows) |*x, *r| dsv41.hold(x, r.told);
        break :blk picks;
    };
    defer _ = mlx.mlx_array_free(picks);
    if (begins) {
        errdefer o.begun.clear();
        if (reads) {
            const own = twin;
            twin = .{ .ctx = null };
            var shapes: [late_rows.most]late_rows.Shape = undefined;
            o.begun.late = try .open(gpa, dsv41.lateShapes(m.mdl, k, &shapes), dsv41.lateSourceOf(m.mdl, staying[0..k]), own);
        }
        if (o.begun.late) |l| if (early_work.eager_link) {
            var first: [batch.max_states]u32 = undefined;
            try pickedAll(next, first[0..k]);
            l.settle(first[0..k]);
        };
        try batch.begin(m.mdl, gpa, staying[0..k], next, layers, &o.begun);
        for (staying[0..k]) |st| st.tally.group.begun += 1;
        if (early_work.host_waits) try dsv41.evalAll(&.{o.begun.x});
    }
    var got: [batch.max_states]u32 = undefined;
    try pickedAll(picks, got[0..n]);
    for (on[0..k], 0..) |i, j| {
        o.slots[j] = slots[i];
        o.pos[j] = states[i].n;
        o.ids[j] = got[i];
    }
    // The GPU and both links wait for these rows.
    if (o.begun.late) |l| l.settle(o.ids[0..k]);
    const said = try late_rows.Late.said(&told);
    if (!std.meta.eql(said, @splat(.there))) {
        // As in `stepAgain`: the layers begun stand on wrong tokens.
        o.begun.clear();
        for (before[0..n], states[0..n]) |*b, st| b.back(st);
        const again = try batch.stepPicks(m.mdl, gpa, states[0..n], ids[0..n], &.{ .mask = plain.mask, .sampler = plain.sampler });
        defer _ = mlx.mlx_array_free(again);
        try pickedAll(again, got[0..n]);
        for (states[0..n]) |st| st.tally.again += 1;
        std.log.warn("dsv41_tp: Engram rows for a plain step of {d} requests, rank 0: {s}, rank 1: {s}; the step ran again with reads the host waits for", .{ n, rowsWord(said[0]), rowsWord(said[1]) });
    } else if (begins) {
        o.n = k;
        o.there = true;
        // The host sends no step of a request that stopped, so the next group is another.
        for (on[0..k], o.ids[0..k]) |i, id| if (std.mem.indexOfScalar(u32, fs[i].stop_ids.slice(), id) != null) {
            o.took();
            break;
        };
    }
    for (outs, states[0..n], ids[0..n], got[0..n]) |*out, st, id, next_id| {
        out.round = .{ .n = 1, .accepted = 0, .next_token = next_id, .rows = 1, .position = st.n };
        out.round.tokens[0] = id;
    }
}

fn pickedAll(picks: A, out: []u32) !void {
    try dsv41.evalAll(&.{picks});
    for (out, (mlx.mlx_array_data_int32(picks) orelse return error.NoData)[0..out.len]) |*o, id| o.* = @intCast(id);
}

/// Evaluate all winner IDs together, then settle each slot to its own prefix in host order.
fn stepRounds(m: *Model, fs: []const abi.Forward, outs: []abi.ForwardOut) !void {
    const hosted = m.between or m.mdl.chunk != null;
    if (!hosted) trial.round(fs.len);
    const was_small = round_forms.enter(fs.len);
    defer round_forms.leave(was_small);
    const rounds = m.open[0..fs.len];
    var picks: [round.max_slots]A = undefined;
    const ids = picks[0..fs.len];
    round_gaps.begin();
    // A round timed with a prompt chunk would overprice its rows.
    const many = !hosted and row_steps.serves(fs.len);
    const t0 = if (many) round_gaps.now() else 0;
    var work: drawn.Work = .{};
    defer work.clear();
    const late = try openRounds(m, fs, rounds, ids, .{ .ctx = fs[0].suppress_mask.ctx }, &work);
    defer for (ids) |id| {
        _ = mlx.mlx_array_free(id);
    };
    // Only a drawn block awaiting host settlement lacks its final picks.
    // A filter can still leave a row open. Discard that start below.
    const gpu = work.verify.gpu;
    const sent = fs.len == 1 and (gpu or !rounds[0].drawing) and
        try draftFreed(m, &rounds[0], ids[0], &fs[0]);
    if (rounds.len > 1 and round_forms.on(.step0) and m.mdl.batch.kv_row != null) {
        var states: [round.max_slots]*dsv41.State = undefined;
        for (rounds, states[0..rounds.len]) |*r, *st| st.* = r.st;
        try dspark.commitBeforeRead(m.mdl, gpa, states[0..rounds.len], ids);
    }
    try dsv41.evalAll(ids);
    round_gaps.mark(.trunk);
    var accepted: [round.max_slots]u32 = undefined;
    var words: [batch.max_rows]i32 = undefined;
    var rows: usize = 0;
    for (rounds, ids) |*r, id| {
        const n = 1 + r.block.n;
        @memcpy(words[rows..][0..n], (mlx.mlx_array_data_int32(id) orelse return error.NoData)[0..n]);
        rows += n;
    }
    // The first row whose draw the GPU left to the host. The GPU's count ended there at the latest.
    const open = for (words[0..rows], 0..) |w, i| {
        if (w < 0) break i;
    } else rows;
    if (m.mdl.batch.draws.sampled) try m.mdl.batch.draws.settle(gpa, m.mdl, words[0..rows]);
    const refused = if (!gpu and work.verify.count != 0) blk: {
        var sc = dsv41.Scope.init(gpa, m.s);
        defer sc.deinit();
        break :blk try work.verify.settle(&sc, &m.mdl.head_part, words[0..rows], dsv41.clusterHooks().tp_gather orelse return error.DsvTpNotJoined);
    } else 0;
    var at: usize = 0;
    for (rounds, outs, accepted[0..fs.len]) |*r, *out, *keep| {
        const n = 1 + r.block.n;
        const best = words[at..][0..n];
        at += n;
        keep.* = round.kept(best, r.ids[1..n]);
        out.round = .{ .n = 1 + keep.*, .accepted = keep.*, .next_token = @intCast(best[keep.*]), .rows = n };
        @memcpy(out.round.tokens[0..out.round.n], r.ids[0..out.round.n]);
    }
    // The ABI returns only committed tokens. The solo test also needs the first refused proposal.
    if (@import("builtin").is_test and fs.len == 1) Driven.last_block = rounds[0].block;
    try closeRounds(m, rounds, accepted[0..fs.len], outs);
    round_gaps.mark(.settled);
    if (sent and open > accepted[0]) takeFreed(m, &fs[0], &rounds[0], &outs[0]) else {
        m.ahead.clear();
        try draftAhead(m, fs, rounds, outs);
    }
    round_gaps.mark(.drafted);
    if (many) {
        const ns = round_gaps.now() - t0;
        if (m.look.n == fs.len) {
            var nexts: [round.max_slots]u32 = undefined;
            var places: [round.max_slots]usize = undefined;
            for (rounds, outs, nexts[0..fs.len], places[0..fs.len]) |*r, *out, *next, *at_n| {
                next.* = out.round.next_token;
                at_n.* = r.st.n;
            }
            _ = m.look.end(m.mdl.tp.rank, accepted[0..fs.len], nexts[0..fs.len], places[0..fs.len], &m.mdl.batch.price, ns);
        }
        // A round that waited for a new request's drafts is no price of its rows.
        if (late == 0) m.mdl.batch.price.ran(fs.len, rows, ns);
    }
    if (round_gaps.counting()) {
        round_gaps.load.early = @intFromBool(sent);
        round_gaps.load.refused = if (gpu) @intFromBool(accepted[0] < rounds[0].block.n) else refused;
        for (rounds, accepted[0..fs.len]) |*r, n| {
            round_gaps.load.tokens += 1 + n;
            if (r.drawing) round_gaps.load.kept += n;
        }
        round_gaps.end(m.mdl.tp.rank, hosted);
    }
}

/// The drafts of a lone request's next round go out behind its trunk, whose picks are `best`: both ranks work the accept count out on
/// the GPU, and no host reads anything in between. Whether they went.
fn draftFreed(m: *Model, r: *const Round, best: A, f: *const abi.Forward) !bool {
    // A round that read none of its drafts: a plain step comes next, as in `draftAhead`. Behind a copy the host mostly copies again.
    if (!r.drafted or r.block.n == 0 or !dspark.canFree(m.mdl, r.st, r.st.verify.?.n0)) return false;
    gap.counts().drafts.could += 1;
    if (!gap.on().freed) return false;
    const a = &m.ahead;
    var sc = dsv41.Scope.init(gpa, m.s);
    defer sc.deinit();
    const n0 = r.st.verify.?.n0;
    var free = try dspark.freeAfter(&sc, best, r.ids[1..][0..r.block.n], n0);
    // Preserve MLX's negative indexing on discarded starts (-1 takes the
    // last embedding), including for Metal kernels that index by unsigned id.
    if (m.mdl.batch.draws.sampled) free.id = try sc.op2(mlx.mlx_remainder, free.id, try sc.i(@intCast(m.mdl.vocab)));
    const width = draftWidth(m, 1);
    var plan: drawn.Plan = .{ .store = &a.proposals };
    // Recover q immediately after a miss, even though this block was greedy.
    if (drawn.on()) if (drawn.Request.init(r.st, lawOf(f), f.stop_ids.slice())) |req| {
        plan.add(0, req);
        plan.store.keys[0].start = n0 + 1;
        try plan.fromFree(&sc, free.pos, 1 + r.block.n, width);
    };
    a.picked = try dspark.submitFree(m.mdl, gpa, r.st, free, width, plan.active());
    dsv41.hold(&a.free.id, free.id);
    dsv41.hold(&a.free.pos, free.pos);
    a.width = width;
    a.lanes[0] = .{ .slot = r.slot, .pos = 0, .first = 0 };
    a.sent = true;
    gap.counts().drafts.begun += 1;
    return true;
}

/// The GPU's token and place are the round's. Where that token ends the request, its drafts go.
fn takeFreed(m: *Model, f: *const abi.Forward, r: *const Round, out: *const abi.ForwardOut) void {
    const next = out.round.next_token;
    if (std.mem.indexOfScalar(u32, f.stop_ids.slice(), next) != null) return m.ahead.clear();
    if (m.ahead.proposals.n != 0) m.ahead.proposals.keys[0].start = r.st.n;
    m.ahead.solo = true;
    m.ahead.lanes[0] = .{ .slot = r.slot, .pos = r.st.n, .first = next };
    m.ahead.n = 1;
}

/// Submits the drafts the next round needs if every request goes on. One whose next token ends it is left out, and so is a
/// solo request the host copied for: it mostly copies again. So is a solo request whose drafter believed in none of its
/// drafts: a plain step comes next.
fn draftAhead(m: *Model, fs: []const abi.Forward, rounds: []const Round, outs: []const abi.ForwardOut) !void {
    if (rounds.len == 1 and (!rounds[0].drafted or rounds[0].block.n == 0)) return;
    const a = &m.ahead;
    var plan: drawn.Plan = .{ .store = &a.proposals };
    a.solo = rounds.len == 1;
    var states: [round.max_slots]*dsv41.State = undefined;
    var first: [round.max_slots]u32 = undefined;
    for (fs, rounds, outs) |*f, *r, *out| {
        const next = out.round.next_token;
        if (std.mem.indexOfScalar(u32, f.stop_ids.slice(), next) != null) continue;
        // A copy in this round may return to the stage head in the next.
        // Its greedy lane already runs here, so prepare both together.
        if (drawn.on() and f.accept_cap > 0 and f.suppress_mask.ctx == fs[0].suppress_mask.ctx) {
            if (drawn.Request.init(r.st, lawOf(f), f.stop_ids.slice())) |req| plan.add(a.n, req);
        }
        states[a.n] = r.st;
        first[a.n] = next;
        a.lanes[a.n] = .{ .slot = r.slot, .pos = r.st.n, .first = next };
        a.n += 1;
    }
    if (a.n == 0) return;
    a.width = draftWidth(m, a.n);
    a.picked = try dspark.submit(m.mdl, gpa, states[0..a.n], first[0..a.n], a.width, plan.active());
}

/// Where the server samples, one request uses the same split round. The drafts are point masses, so the host needs no draft_probs.
fn draftVerify(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    return draftVerifyGroup(mp, @ptrCast(f), @ptrCast(out), 1);
}

fn draftFinish(mp: *anyopaque, accepted: u32, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (m.n_open != 1) return Verdict.refuse(.failed, "dsv41_tp: no solo verify is open");
    return draftFinishGroup(mp, &.{m.open[0].slot}, &.{accepted}, @ptrCast(out), 1);
}

/// Validate the entire input before either rank starts a collective.
fn groupServed(m: *Model, fs: []const abi.Forward) Verdict {
    for (fs, 0..) |*f, i| {
        if (f.mode != .verify) return Verdict.refuse(.unsupported, "dsv41_tp: expected a verify input");
        const served = roundServed(m, f);
        if (!served.isOk()) return served;
        for (fs[0..i]) |*prev| if (prev.slots.slice()[0] == f.slots.slice()[0])
            return Verdict.refuse(.failed, "dsv41_tp: duplicate slot in a verify group");
    }
    return .ok;
}

fn draftVerifyGroup(mp: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (n == 0 or n > m.mdl.batch.group_slots) return Verdict.refuse(.unsupported, "dsv41_tp: invalid verify group width");
    m.discard();
    const served = groupServed(m, fs[0..n]);
    if (!served.isOk()) return served;
    const was_small = round_forms.enter(n);
    defer round_forms.leave(was_small);
    const rounds = m.open[0..n];
    var logits: [round.max_slots]A = undefined;
    var work: drawn.Work = .{};
    _ = openRounds(m, fs[0..n], rounds, logits[0..n], null, &work) catch |e| return roundLost(m, rounds, e);
    m.n_open = n;
    for (rounds, logits[0..n], outs[0..n]) |*r, x, *out| {
        const rows = 1 + r.block.n;
        out.logits = .{ .ctx = x.ctx };
        out.round = .{ .n = rows, .rows = rows, .position = r.st.verify.?.n0 };
        @memcpy(out.round.tokens[0..rows], r.ids[0..rows]);
    }
    // The host samples, decides each prefix and broadcasts its verdict.
    return .ok;
}

/// Rank zero sends the count of accepted drafts after each slot's committed token. Check every
/// count and the original order before settling even the first slot.
fn draftFinishGroup(mp: *anyopaque, slots: [*]const u32, accepted: [*]const u32, outs: [*]abi.ForwardOut, n: u32) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (n == 0 or n != m.n_open) return Verdict.refuse(.failed, "dsv41_tp: no matching verify group");
    const rounds = m.open[0..n];
    for (rounds, slots[0..n], accepted[0..n]) |*r, slot, keep| {
        if (slot != r.slot or keep > r.block.n) return Verdict.refuse(.failed, "dsv41_tp: slot or accepted count does not match the verify");
    }
    m.n_open = 0;
    closeRounds(m, rounds, accepted[0..n], outs[0..n]) catch |e| return roundLost(m, rounds, e);
    return .ok;
}

fn closeRounds(m: *Model, rounds: []const Round, accepted: []const u32, outs: []abi.ForwardOut) !void {
    if (rounds.len > 1) {
        var states: [round.max_slots]*dsv41.State = undefined;
        for (rounds, states[0..rounds.len]) |*r, *st| st.* = r.st;
        try dspark.commitGroup(m.mdl, gpa, states[0..rounds.len], accepted);
    }
    for (rounds, accepted, outs) |*r, keep, *out| {
        try closeRound(m, r, keep);
        out.round.position = r.st.n;
    }
}

// The callback changes the order of collectives even with identical environment settings.
const source_id = @import("dsv41_build").source_id;
const source_low: u32 = @truncate(source_id);
const plan_word = planFor(ride_rounds.available);

fn planFor(comptime company: bool) u32 {
    const shape = version ++ std.fmt.comptimePrint(" chunk={d} step={d} group={d} forward_company per_pass={any} between={any}", .{ dsv41.prompt_chunk, batch.max_states, round.max_slots, @hasDecl(ride_rounds.Company, "perPass"), pass_admission });
    const build = shape ++ std.fmt.comptimePrint(" clean {s} hooks={any}/{any}/{any}", .{ @tagName(@import("builtin").mode), early_work.hooked, early_work.samples, early_work.groups });
    const word: u32 = @truncate(std.hash.Wyhash.hash(source_id, build));
    return (word & ~@as(u32, 1)) | @as(u32, @intFromBool(company));
}

/// A prompt's first forward, before anything is built: both ranks' rows, logits mode and ids gathered and compared. The
/// host hands both ranks the same forward and nothing else tells a rank what the other runs, so a difference fails the
/// forward by name instead of hanging a collective. `pics`: the keys of the step's picture rows. Returns whether both
/// ranks would run its first chunk whole (`whole`).
fn checkRanksAgree(ids: []const u32, pics: []const u64, want: abi.Logits, whole: bool) !bool {
    var chain: images.Chain = .{};
    chain.add(pics);
    const h = chain.mix(std.hash.Wyhash.hash(1, std.mem.sliceAsBytes(ids)));
    const words = [_]i32{ @intCast(ids.len), @backingInt(want), @bitCast(@as(u32, @truncate(h))), @bitCast(@as(u32, @truncate(h >> 32))), @intFromBool(whole) };
    var got: [2 * words.len]i32 = undefined;
    try gatherWords(&words, &got);
    const same = words.len - 1;
    if (!std.mem.eql(i32, got[0..same], got[words.len..][0..same])) return error.Dsv41TpRanksDisagree;
    return got[same] != 0 and got[words.len + same] != 0;
}

/// `run` under `f`'s ablation, which the slot's state takes first.
fn runArmed(m: *Model, f: *const abi.Forward, slot: u32, ids: []const u32, pos: usize, whole: bool, progress: ?*u64, pics: images.Rows, company: ?*const ride_rounds.Company, probe: ?*pass_trace.Head) !A {
    const st = m.at(slot, pos) orelse if (pos == 0) try m.start(slot) else return error.Dsv41TpPosition;
    try ablation.arm(m.mdl, st, f, 0);
    const previous = st.pass_marks;
    st.pass_marks = probe;
    defer st.pass_marks = previous;
    return run(m, slot, ids, pos, f.logits, whole, progress, pics, company);
}

/// How many of a prompt step's rows behind the `prefix` that runs in chunks ride in the last one (last_rows.zig): all or none.
fn riders(m: *const Model, want: abi.Logits, pos: usize, ids: []const u32, prefix: usize) usize {
    if (!last_rows.on() or want == .all_rows) return 0;
    // An image token without its picture is text in a step of its own.
    if (m.mdl.imageRows(ids[prefix..]) > 0) return 0;
    return if (dsv41.lastRide(m.mdl, pos, prefix, ids.len)) ids.len - prefix else 0;
}

/// The host can re-enter for other slots, so only hold the prompt state, never a pointer into the slots map.
const LastChunk = struct {
    mdl: *dsv41.Dsv41Model,
    st: *dsv41.State,
    ids: []const u32,
    cut: ?usize,
    logits: ?A = null,

    fn go(ctx: *anyopaque) anyerror!void {
        const c: *LastChunk = @ptrCast(@alignCast(ctx));
        try c.extend(.{});
    }

    fn extend(c: *LastChunk, pics: images.Rows) !void {
        if (c.cut) |at| {
            try c.st.cutAt(c.mdl, at);
            c.logits = try dsv41.extendLast(c.mdl, gpa, c.st, c.ids, pics);
        } else try dsv41.extendPrompt(c.mdl, gpa, c.st, c.ids, 1, pics);
    }

    fn inCompany(c: *LastChunk, company: *const ride_rounds.Company, behind: bool, draft_picks: A) !void {
        errdefer if (c.logits) |x| {
            _ = mlx.mlx_array_free(x);
        };
        if (behind or draft_picks.ctx != null) {
            // A short continuation may have skipped the prompt gather. Finish the drafts' exchanges
            // and any earlier chunks before handing over the link, keeping the picks for the round.
            var ev: std.ArrayList(A) = .empty;
            defer ev.deinit(gpa);
            if (draft_picks.ctx != null) try ev.append(gpa, draft_picks);
            if (behind) for (c.st.layers) |*ls| try dsv41.appendLayerState(gpa, &ev, ls);
            try dsv41.evalAll(ev.items);
        }
        var chunk: ride_rounds.Chunk = .{ .ctx = c, .run = &go };
        c.mdl.chunk = &chunk;
        {
            defer c.mdl.chunk = null;
            if (!company.round(company.ctx).isOk()) return error.Dsv41CompanyLost;
        }
        try chunk.finish();
    }
};

/// Only the last pass can share its launches with the writers. Earlier passes can yield to other slots.
fn companyFor(m: *const Model, st: *const dsv41.State, company: ?*const ride_rounds.Company, last_size: ?usize) ?*const ride_rounds.Company {
    const c = company orelse return null;
    if (st.ablation != null or m.n_open != 0 or m.mdl.chunk != null or m.between) return null;
    if (last_size) |n| return if (ride_rounds.asks(c.decoding, n)) c else null;
    if (comptime !@hasDecl(ride_rounds.Company, "perPass")) return null;
    if (!c.perPass()) return null;
    if (comptime pass_admission) if (c.betweenOf() != null) return c;
    return if (c.decoding != 0 and ride_rounds.on()) c else null;
}

fn betweenPasses(m: *Model, c: *const ride_rounds.Company, timing: bool) !i64 {
    // The pass has submitted all outputs, including any decoder replay. Its exchanges and the
    // writers' drafts use the link on this thread's CPU stream. Drain it on both handovers.
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    try mlx.check(mlx.mlx_synchronize(cpu));
    // Between passes there is no chunk pointer to tell a nested batch
    // that these are hosted writers.
    const outer = trunk.enter(0, 0, true);
    defer trunk.leave(outer);
    m.between = true;
    defer m.between = false;
    defer m.letGo();
    if (comptime pass_admission) if (c.betweenOf()) |visit| {
        // Finish the chunk before the host prices a guest. The caller holds only per-slot state.
        try mlx.check(mlx.mlx_synchronize(m.s));
        const start = if (timing) round_gaps.now() else 0;
        const v = visit(c.ctx, c.decoding != 0 and ride_rounds.on());
        if (m.n_open != 0) return error.Dsv41CompanyLost;
        const stopped = !v.isOk() and std.mem.eql(u8, v.why.slice(), "Cancelled");
        if (!v.isOk() and !stopped) return error.Dsv41CompanyLost;
        try mlx.check(mlx.mlx_synchronize(cpu));
        if (stopped) return error.Cancelled;
        return if (timing) round_gaps.now() - start else 0;
    };
    if (!c.round(c.ctx).isOk() or m.n_open != 0) return error.Dsv41CompanyLost;
    try mlx.check(mlx.mlx_synchronize(cpu));
    return 0;
}

/// One slot's rows at `pos`. A fresh prompt normally runs to the capture point in chunks, then the remaining ids
/// as a step of their own. When those ids ride, take the snapshot inside the extended final chunk. `whole`: as
/// `dsv41.armPrompt`'s. `pics`: the rows of the ids' picture positions.
fn run(m: *Model, slot: u32, ids: []const u32, pos: usize, want: abi.Logits, whole: bool, progress: ?*u64, pics: images.Rows, company: ?*const ride_rounds.Company) !A {
    const mdl = m.mdl;
    const st = m.at(slot, pos) orelse if (pos == 0) try m.start(slot) else return error.Dsv41TpPosition;
    const pending = st.prefix.prompt;
    if (pending.len != 0 and (pos >= pending.len or !std.mem.eql(u32, pending[pos..], ids)))
        return error.Dsv41TpPromptMismatch;
    var sc = dsv41.Scope.init(gpa, m.s);
    defer sc.deinit();
    const timing = trial.listens() and ids.len > 1;
    if (timing) table_back.promptEnter();
    defer if (timing) table_back.promptLeave();
    var t0 = if (timing) round_gaps.now() else 0;
    const before = ride_rounds.ran[0];
    var calls: usize = 0;
    var at: usize = 0;
    var left = pics;
    var joined: ?A = null;
    if ((pos == 0 or pending.len != 0) and want != .all_rows) {
        const prefix = st.prefix.body(pos, ids);
        const rode = riders(m, want, pos, ids, prefix);
        const chunked = prefix + rode;
        defer if (rode > 0) st.dropCut();
        errdefer if (joined) |x| {
            _ = mlx.mlx_array_free(x);
        };
        try dsv41.armPrompt(mdl, st, if (pending.len != 0) pending[0..@min(pending.len, pos + chunked + 1)] else ids, pos + chunked, whole);
        while (at < chunked) {
            const end = dsv41.chunkEnd(mdl, pos + at, pos + chunked) - pos;
            const chunk, left = try left.split(&sc, if (left.keys.len > 0) mdl.imageRows(ids[at..end]) else 0);
            const host = if (pics.keys.len == 0) companyFor(m, st, company, if (end == chunked) end - at else null) else null;
            if (end == chunked) {
                var last: LastChunk = .{ .mdl = mdl, .st = st, .ids = ids[at..end], .cut = if (rode > 0) pos + prefix else null };
                if (host) |c| {
                    try last.inCompany(c, at != 0, m.ahead.picked);
                } else try last.extend(chunk);
                joined = last.logits;
            } else try dsv41.extendPrompt(mdl, gpa, st, ids[at..end], prefix + 1 - end, chunk);
            at = end;
            if (progress) |p| @atomicStore(u64, p, at, .monotonic);
            if (at < chunked) if (host) |c| {
                t0 += try betweenPasses(m, c, timing);
                calls += 1;
            };
        }
        // A body of one token runs as a plain step does. What is saved of the prompt has its windows written.
        try dspark.catchUp(mdl, gpa, &.{st});
        try st.prefix.finish(m, m.s, st);
        if (rode > 0) last_rows.note(rode);
    } else if (pending.len != 0) st.prefix.deinit();
    const logits = joined orelse try (if (want == .all_rows) dsv41.extendAll(mdl, gpa, st, ids, left) else dsv41.extendLast(mdl, gpa, st, ids[at..], left));
    if (progress) |p| @atomicStore(u64, p, ids.len, .monotonic);
    if (timing) {
        // Count the wait the host would otherwise do immediately afterwards.
        errdefer _ = mlx.mlx_array_free(logits);
        try mlx.check(mlx.mlx_array_eval(logits));
        const obs = trial.observed;
        const ms = 1e-6;
        // Each table's reads since the last line: their time, the rows out of memory and the rows read from the file.
        const r1 = table_back.taken(0);
        const r2 = table_back.taken(1);
        kit.log.info("[trial] prompt: {d} rows behind {d}, {d} rode, mask 0x{x}, {d:.1} ms, waited {d:.1} and {d:.1} ms for its table rows, took 0x{x}, {d} rows ahead, {d} rounds inside, read {d:.1} ms ({d} rows from memory, {d} by file) and {d:.1} ms ({d}, {d}), {d} calls between passes\n", .{
            ids.len,                                     pos,                                         obs.rode, trial.mask(),                        @as(f64, @floatFromInt(round_gaps.now() - t0)) * ms,
            @as(f64, @floatFromInt(obs.waited[0])) * ms, @as(f64, @floatFromInt(obs.waited[1])) * ms, obs.took, obs.lead,                            ride_rounds.ran[0] -% before,
            @as(f64, @floatFromInt(r1.ns)) * ms,         r1.held,                                     r1.filed, @as(f64, @floatFromInt(r2.ns)) * ms, r2.held,
            r2.filed,                                    calls,
        });
    }
    return handOut(m, logits, want);
}

/// The host is done with `slot`'s request (its end or its cancellation), on every rank.
fn releaseSlot(mp: *anyopaque, slot: u32) callconv(.c) void {
    const m: *Model = @ptrCast(@alignCast(mp));
    m.drop(slot);
}

/// A KV source grows its compressed rows; a compressed layer that is not one reads the last source at or above it;
/// a ratio-0 layer keeps its window. All of it lives in the module's per-slot states, never in the engine's cache.
fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    _ = span;
    const c = config.of(p);
    const n = @min(c.num_hidden_layers, cap);
    var source: i16 = -1;
    for (out[0..n], 0..) |*l, li| {
        const ratio = c.dsv4_compress_ratios[li];
        const own = (c.dsv41_kv_sources >> @intCast(li)) & 1 != 0;
        if (own) source = @intCast(li);
        l.* = if (ratio == 0)
            .{ .kind = .sliding, .window = c.sliding_window, .kv_heads = 1, .k_dim = c.head_dim }
        else
            .{ .kind = .full, .kv_source = if (own) -1 else source, .kv_heads = 1, .k_dim = c.head_dim / ratio };
    }
    return n;
}

fn stateBytes(mp: *anyopaque) callconv(.c) u64 {
    const m: *Model = @ptrCast(@alignCast(mp));
    var bytes: u64 = 0;
    var it = m.slots.valueIterator();
    while (it.next()) |st| bytes += @sizeOf(dsv41.State) + dsv41.stateBytes(st.*, .once);
    return bytes;
}

/// The plugin reads its own weights (`dsv41.loadPack`) and cuts its half itself, so the engine keeps none.
fn keepNone(_: *const abi.Parsed, _: abi.Str) callconv(.c) bool {
    return false;
}

fn residentBytes(p: *const abi.Parsed, model_dir: abi.Str, settings_json: abi.Str, shards: u64, out: *u64) callconv(.c) Verdict {
    const drafts = config.drafts(p) and config.draftsAllowed(settings_json.slice());
    const c = config.of(p);
    const base = dsv41.residentDiskBytes(gpa, model_dir.slice(), c, shards, drafts) catch |e| return Verdict.named(.failed, @errorName(e));
    out.* = bill_mod.withCopies(@constCast(c), drafts, settings_json.slice(), base);
    return .ok;
}

fn distPlan(_: *const abi.Parsed, _: u32, _: [*]abi.LayerSpan, _: u32) callconv(.c) u32 {
    return 0;
}

fn distServe(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) Verdict {
    return Verdict.refuse(.unsupported, "dsv41_tp: a tensor pair only, never a layer split");
}

/// Two ranks, each holding half of every head, output group and expert width in whole quant groups.
fn supportsTensor(p: *const abi.Parsed, hosts: u32) callconv(.c) bool {
    const c = config.of(p);
    const group = @max(c.quant_group_size, 1);
    const out_rows = c.dsv4_o_groups * c.dsv4_o_lora_rank; // `wo_b`'s input, cut like the experts' down rows
    return hosts == 2 and c.num_attention_heads % 2 == 0 and c.dsv4_o_groups % 2 == 0 and
        out_rows % (2 * group) == 0 and c.moe_intermediate_size % (2 * group) == 0;
}

fn noPipeline(_: *const abi.Parsed, _: u32) callconv(.c) bool {
    return false;
}

/// The oracle's tiny V4.1 pack, marked for a pair. The suite's load has no tensor group, so the load refuses it as
/// unsupported, by name.
pub fn conformanceFixture(a: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    const files = try fixture.v41Files(a, 7);
    const marked = try a.alloc(kit.sdk.fixture.File, files.len + 1);
    @memcpy(marked[0..files.len], files);
    marked[files.len] = .{ .name = config.marker, .bytes = "{}\n" };
    return .{ .files = marked };
}

// ── tests ──

const testing = std.testing;
const pair_test = @import("src/pair_test.zig");
const batch_test = @import("src/batch_test.zig");
const draft_test = @import("src/draft_test.zig");
const lone_test = @import("src/lone_test.zig");
const rows_test = @import("src/rows_test.zig");
const gap_test = @import("src/gap_test.zig");
const head4_test = @import("src/head4_test.zig");
const ahead_test = @import("src/ahead_test.zig");
const together_test = @import("src/together_test.zig");
const group_test = @import("src/group_test.zig");
const law_test = @import("src/law_test.zig");
const wide_test = @import("src/wide_test.zig");
const inside_test = if (inside.known) @import("src/inside_test.zig") else struct {};

fn noCollective(_: ?*anyopaque, _: abi.Array, _: *abi.Array) callconv(.c) Verdict {
    return Verdict.refuse(.failed, "no collective in a test");
}

test "dsv41_tp: a load off a two-rank tensor group is refused by name, before anything loads" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const fx = try conformanceFixture(arena.allocator());
    const mem: kit.sdk.fixture.MemDir = .{ .files = fx.files };
    const dir = mem.packDir();
    try testing.expectEqual(abi.Claim.by_marker, config.claims(.of("deepseek_v41"), .of(fixture.v41_config), &dir));
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&dir, .of(fixture.v41_config), .{}, null, false, &p).isOk());
    defer config.freeParsed(&p);
    var ctx: abi.LoadCtx = .{ .model_dir = .of("/nonexistent"), .dir = &dir, .parsed = &p };
    var v: Verdict = .ok;
    try testing.expect(load(&ctx, &v) == null);
    try testing.expectEqual(Verdict.Code.unsupported, v.code);
    try testing.expect(std.mem.indexOf(u8, v.why.slice(), "two-Mac tensor pair") != null);
    const three: abi.DistOps = .{ .rank = 0, .world_size = 3, .all_sum = &noCollective, .all_gather = &noCollective };
    ctx.dist = &three;
    v = .ok;
    try testing.expect(load(&ctx, &v) == null);
    try testing.expectEqual(Verdict.Code.unsupported, v.code);
    try testing.expect(std.mem.indexOf(u8, v.why.slice(), "not two ranks") != null);
}

test "dsv41_tp: a pack splits across exactly two ranks and never by layers" {
    var p: abi.Parsed = .{};
    const files = [_]kit.sdk.fixture.File{ .{ .name = "config.json", .bytes = fixture.v41_config }, .{ .name = config.marker, .bytes = "{}" } };
    const mem: kit.sdk.fixture.MemDir = .{ .files = &files };
    try testing.expect(config.parse(&mem.packDir(), .of(fixture.v41_config), .{}, null, true, &p).isOk());
    defer config.freeParsed(&p);
    const d = table.dist.?;
    try testing.expect(d.supportsTensor(&p, 2));
    try testing.expect(!d.supportsTensor(&p, 3) and !d.supportsTensor(&p, 4));
    try testing.expect(!d.supportsPipeline(&p, 2));
    // An output projection whose input is one quant group has no half.
    @constCast(config.of(&p)).dsv4_o_lora_rank = 32;
    try testing.expect(!d.supportsTensor(&p, 2));
}

test "dsv41_tp: the library, the package and plugin.json name one version" {
    // The ranks of a pair compare the library's.
    const Said = struct { version: []const u8 };
    const said = try std.json.parseFromSlice(Said, std.testing.allocator, @embedFile("plugin.json"), .{ .ignore_unknown_fields = true });
    defer said.deinit();
    try std.testing.expectEqualStrings(said.value.version, version);
    try std.testing.expect(std.mem.indexOf(u8, @embedFile("build.zig.zon"), "    .version = \"" ++ version ++ "\",") != null);
}

test "dsv41_tp: the host takes this plugin's manifest" {
    const m = kit.dylib.Manifest(@This(), "pin").value;
    try testing.expect(kit.abi.dylib.negotiate(&m, "pin").isOk());
}

test "dsv41_tp: both ranks cut the fixture pack in whole quant groups" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const fx = try conformanceFixture(arena.allocator());
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    for (fx.files) |f| try td.dir.writeFile(testing.io, .{ .sub_path = f.name, .data = f.bytes });
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path[0..try td.dir.realPath(testing.io, &path)];
    for ([_]u32{ 0, 1 }) |rank| {
        var w = try dsv41.loadPack(testing.io, testing.allocator, dir, false);
        defer w.deinit();
        try shard.shardExperts(&w, .{ .rank = rank, .size = 2 });
        for ([_][]const u8{ "weight", "scales" }, [_]c_int{ 16, 1 }) |part, wide| {
            var buf: [64]u8 = undefined;
            const a = w.get(try std.fmt.bufPrint(&buf, "layers.0.attn.wo_b.{s}", .{part})).?;
            try testing.expectEqual(wide, mlx.getShape(a)[1]);
        }
    }
}

test "dsv41_tp: each rank keeps its half of a cut tensor and all of a whole one" {
    const vals = [_]f32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    for ([_]u32{ 0, 1 }) |rank| {
        var w = kit.weights.resident.Weights.init(testing.allocator);
        defer w.deinit();
        try w.put("layers.0.attn.wq_b.weight", mlx.mlx_array_new_data(&vals, &[_]c_int{ 4, 2 }, 2, .float32));
        try w.put("layers.0.ffn.experts.w2.weight", mlx.mlx_array_new_data(&vals, &[_]c_int{ 1, 2, 4 }, 3, .float32));
        try w.put("layers.0.ffn.gate.weight", mlx.mlx_array_new_data(&vals, &[_]c_int{ 2, 4 }, 2, .float32));
        try shard.shardExperts(&w, .{ .rank = rank, .size = 2 });
        const want = [_][3][]const f32{
            .{ &.{ 0, 1, 2, 3 }, &.{ 0, 1, 4, 5 }, &vals },
            .{ &.{ 4, 5, 6, 7 }, &.{ 2, 3, 6, 7 }, &vals },
        };
        for ([_][]const u8{ "layers.0.attn.wq_b.weight", "layers.0.ffn.experts.w2.weight", "layers.0.ffn.gate.weight" }, want[rank]) |name, exp| {
            const a = w.get(name).?;
            try mlx.check(mlx.mlx_array_eval(a));
            try testing.expectEqualSlices(f32, exp, (mlx.mlx_array_data_float32(a) orelse return error.NoData)[0..exp.len]);
        }
    }
}

/// A gather that stacks this rank's row over the other's, whose last word is `skew` more.
fn fakeGather(comptime skew: i32) *const fn (?*anyopaque, abi.Array, *abi.Array) callconv(.c) Verdict {
    return fakeGatherAt(0, skew);
}

/// The same, the word `back` from the end changed.
fn fakeGatherAt(comptime back: usize, comptime skew: i32) *const fn (?*anyopaque, abi.Array, *abi.Array) callconv(.c) Verdict {
    return &struct {
        fn call(_: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) Verdict {
            const a: A = .{ .ctx = x.ctx };
            const s = mlx.mlx_default_cpu_stream_new();
            defer _ = mlx.mlx_stream_free(s);
            var other = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(other);
            const n: usize = mlx.mlx_array_size(a);
            var add: [check_words]i32 = @splat(0);
            add[n - 1 - back] = skew;
            const bump = mlx.mlx_array_new_data(&add, &[_]c_int{ 1, @intCast(n) }, 2, .int32);
            defer _ = mlx.mlx_array_free(bump);
            if (mlx.mlx_add(&other, a, bump, s) != 0) return Verdict.refuse(.failed, "add");
            const both = mlx.mlx_vector_array_new_data(&[_]A{ a, other }, 2);
            defer _ = mlx.mlx_vector_array_free(both);
            var o = mlx.mlx_array_new();
            if (mlx.mlx_concatenate_axis(&o, both, 0, s) != 0) return Verdict.refuse(.failed, "concat");
            out.* = .{ .ctx = o.ctx };
            return .ok;
        }
    }.call;
}

/// The host's weight load for this plugin on a tensor pair: the options the server passes, which the kit does not export,
/// over the kit's own loader.
fn hostLoad(dir: []const u8, parsed: *const abi.Parsed) !kit.weights.resident.Weights {
    const load_weights = kit.weights.load;
    const Keep = struct {
        parsed: *const abi.Parsed,

        fn call(ctx: *const anyopaque, key: []const u8) bool {
            const k: *const @This() = @ptrCast(@alignCast(ctx));
            return table.weights.keep_key.?(k.parsed, abi.Str.of(key));
        }
    };
    const keep: Keep = .{ .parsed = parsed };
    return load_weights.loadWeightsOpt(testing.io, testing.allocator, dir, .{ .keep_key = .{ .ctx = &keep, .keep = &Keep.call }, .nocache = true });
}

test "dsv41_tp: the host's weight load accepts a pack this plugin keeps nothing of" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const fx = try conformanceFixture(a);
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    for (fx.files) |f| try td.dir.writeFile(testing.io, .{ .sub_path = f.name, .data = f.bytes });
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path[0..try td.dir.realPath(testing.io, &path)];
    const mem: kit.sdk.fixture.MemDir = .{ .files = fx.files };
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&mem.packDir(), .of(fixture.v41_config), .{}, null, false, &p).isOk());
    defer config.freeParsed(&p);
    var w = try hostLoad(dir, &p);
    defer w.deinit();
    try testing.expectEqual(0, w.count());
}

test "dsv41_tp read trial: unset leaves release settings, cache and control-looking prompts alone" {
    defer _ = trial.begin(null);
    defer round_forms.use(round_forms.all);
    const ctrl = [_]u32{ 1, 90817, 7321, 0, 0, 1, 0x8001 };
    _ = trial.begin("1");
    dist = .{ .rank = 0, .world_size = 2, .all_sum = &noCollective, .all_gather = fakeGather(0) };
    try trial.begins(&ctrl, 0, checkTrial);
    try testing.expect(trial.enabled(.dummy, false));
    // Reload with no variable. Even the literal control takes no extra collective.
    try testing.expectEqual(0, trial.begin(null));
    dist.all_gather = &noCollective;
    round_forms.use(round_forms.all);
    try trial.begins(&ctrl, 0, checkTrial);
    trial.round(32);
    try testing.expect(!trial.listens() and trial.mask() == 0 and trial.keeps(6400) and trial.salt() == 0);
    try testing.expect(!trial.enabled(.dummy, false));
    for (std.enums.values(round_forms.Form)) |form| try testing.expectEqual(round_forms.bit(form) & round_forms.all != 0, round_forms.on(form));
}

test "dsv41_tp read trial: compare before switching, including a restored prompt and repeated masks" {
    defer _ = trial.begin(null);
    defer round_forms.use(round_forms.all);
    try testing.expectEqual(3, trial.begin("0"));
    try testing.expect(!trial.listens());
    _ = trial.begin("1");
    dist = .{ .rank = 0, .world_size = 2, .all_sum = &noCollective, .all_gather = fakeGatherAt(7, 1) };
    const ctrl = [_]u32{ 1, 90817, 7321, 0, 500, 3, 0x8001, 1, 1, 111 };
    try testing.expectError(error.Dsv41TpRanksDisagree, trial.begins(&ctrl, 0, checkTrial));
    try testing.expectEqual(0, trial.mask());
    dist.all_gather = fakeGather(0);
    try trial.begins(&ctrl, 0, checkTrial);
    const read = [_]u32{ 3, 4, 5 };
    try trial.begins(&read, 0, checkTrial);
    try testing.expect(trial.keeps(500) and !trial.keeps(501) and trial.salt() == 0);
    try testing.expect(trial.enabled(.dummy, false));
    try testing.expectEqual(0, trial.observed.took);
    try trial.begins(&.{5}, 3, checkTrial);
    trial.round(32);
    try testing.expectEqual(0x8001, trial.mask());
    try trial.begins(&read, 500, checkTrial);
    try testing.expectEqual(1, trial.mask());
    try testing.expectEqual(0, trial.observed.took);
    try testing.expect(!trial.enabled(.dummy, true));
    {
        const small = round_forms.enter(4);
        defer round_forms.leave(small);
        try testing.expect(!round_forms.on(.nib));
        try testing.expect(!round_forms.wide());
    }
    {
        const wide = round_forms.enter(28);
        defer round_forms.leave(wide);
        try testing.expect(round_forms.wide());
    }
    dist.all_gather = fakeGatherAt(5, -1);
    try testing.expectError(error.Dsv41TpRanksDisagree, trial.begins(&read, 500, checkTrial));
    try testing.expectEqual(1, trial.block());
    dist.all_gather = fakeGather(0);
    try trial.begins(&read, 500, checkTrial);
    try testing.expectEqual(2, trial.block());
    try trial.begins(&read, 0, checkTrial);
    try testing.expectEqual(0x8001, trial.mask());
}

test "dsv41_tp read trial: only grouped standalone rounds advance blocks, malformed controls keep the schedule" {
    defer _ = trial.begin(null);
    _ = trial.begin("1");
    dist = .{ .rank = 0, .world_size = 2, .all_sum = &noCollective, .all_gather = fakeGather(0) };
    try trial.begins(&.{ 1, 90817, 7321, 2, 73, 2, 1, 0x8001 }, 0, checkTrial);
    for ([_]u32{ 0, 2, 3, 4, 9, 17, 25, 32, 33, 64, 65, 99, 128, 129, 257, 513, 1025, 2049, 4097, 8193, 16385, 0x8000, 0x20001, 0x10001 }) |bad| try trial.begins(&.{ 1, 90817, 7321, 1, 222, 2, 1, bad }, 0, checkTrial);
    for ([_]u32{ 0, 2, 513 }) |n| try trial.begins(&.{ 1, 90817, 7321, 1, 222, n, 1 }, 0, checkTrial);
    try trial.begins(&.{ 1, 90817, 7321, 1, 222, 1, 1 }, 1, checkTrial);
    try testing.expectEqual(73, trial.salt());
    for ([_]u16{ 1, 1, 0x8001, 0x8001, 1 }, 0..) |which, i| {
        trial.round(32);
        trial.round(1);
        try trial.begins(&.{ 100, 101 }, 12, checkTrial);
        try testing.expectEqual(i / 2, trial.block());
        try testing.expectEqual(which, trial.mask());
        try testing.expectEqual(which == 0x8001, trial.enabled(.dummy, false));
        try testing.expectEqual(0, trial.observed.took);
    }
}

test "dsv41_tp read trial: where each prompt has its own mask, one longer than the kept length is handed to no cache" {
    const h = table.cache.aux.?;
    defer _ = trial.begin(null);
    dist = .{ .rank = 0, .world_size = 2, .all_sum = &noCollective, .all_gather = fakeGather(0) };
    var p: abi.Parsed = .{};
    try parsedFixture(&p);
    defer config.freeParsed(&p);
    var mdl: dsv41.Dsv41Model = undefined;
    var m = bareModel(&mdl, config.of(&p));
    defer _ = mlx.mlx_stream_free(m.s);
    defer m.slots.deinit(gpa);
    defer releaseSlot(&m, 1);
    const ids = [_]u32{ 1, 2, 3, 4, 5 };
    const st = try m.start(1);
    for (ids[0..3]) |id| try prefixTestStep(&m, st, id);
    _ = trial.begin("1");
    for ([_]struct { u32, u32, bool }{ .{ 0, 3, true }, .{ 0, 2, false }, .{ 1, 2, true } }) |c| {
        try trial.begins(&.{ 1, trial.magic[0], trial.magic[1], c[0], c[1], 1, 1 }, 0, checkTrial);
        try testing.expect(h.begin_prompt(&m, 1, .of(ids[0..4]), .{}, 3, true).isOk());
        var snap: abi.Handle = null;
        try testing.expect(h.snapshot(&m, 1, &snap).isOk());
        try testing.expectEqual(c[2], snap != null);
        h.free(&m, snap);
        try testing.expect(st.prefix.ready == null);
    }
}

test "dsv41_tp: one rank's refusal refuses the load on both, by name, before a weight is read" {
    defer ride_rounds.set(true);
    var out: Verdict = .ok;
    dist = .{ .rank = 0, .world_size = 2, .all_sum = &noCollective, .all_gather = fakeGather(0) };
    try testing.expectEqual(null, try agreeToLoad(.ok, false, false, &out));
    try testing.expect(out.isOk());
    // A worker that refused before loading the plugin answers with a host control message.
    try testing.expectEqual(8, check_words);
    // Identical settings cannot make a callback safe with a kit that never registers it.
    try testing.expectEqual(1, planFor(false) ^ planFor(true));
    try testing.expectEqual(planFor(ride_rounds.available), plan_word);
    if (comptime ride_rounds.available) try testing.expect(table.forwardCompanyOf() == &forwardCompany);
    dist.all_gather = fakeGatherAt(check_words - 2, if (ride_rounds.available) -1 else 1);
    try testing.expectEqual(null, try agreeToLoad(.ok, false, false, &out));
    try testing.expectEqual(Verdict.Code.unsupported, out.code);
    try testing.expect(std.mem.indexOf(u8, out.why.slice(), "forward_company") != null);
    out = .ok;
    // This rank is ready, the other's tables are cut for another rank.
    dist.all_gather = fakeGather(@backingInt(Readiness.wrong_part));
    try testing.expectEqual(1, try agreeToLoad(.ok, false, false, &out));
    try testing.expectEqual(Verdict.Code.unsupported, out.code);
    try testing.expect(std.mem.indexOf(u8, out.why.slice(), "EngramCutPartMismatch") != null);
    // Both are ready, and only the other loads the drafter.
    out = .ok;
    dist.all_gather = fakeGatherAt(check_words - 3, 1);
    try testing.expectEqual(null, try agreeToLoad(.ok, false, false, &out));
    try testing.expectEqual(Verdict.Code.unsupported, out.code);
    try testing.expect(std.mem.indexOf(u8, out.why.slice(), "mtp setting") != null);
    // The other asks for groups of 33.
    out = .ok;
    dist.all_gather = fakeGatherAt(check_words - 3, 1 << @bitOffsetOf(LoadOptions, "group"));
    try testing.expectEqual(null, try agreeToLoad(.ok, false, false, &out));
    try testing.expectEqual(Verdict.Code.unsupported, out.code);
    try testing.expect(std.mem.indexOf(u8, out.why.slice(), "DSV41TP_GROUP") != null);
    // A changed source or build plan must be diagnosed even when all settings match.
    inline for (.{ 1, 6 }) |word| {
        out = .ok;
        dist.all_gather = fakeGatherAt(check_words - 1 - word, 2);
        try testing.expectEqual(null, try agreeToLoad(.ok, false, false, &out));
        try testing.expectEqual(Verdict.Code.unsupported, out.code);
        try testing.expect(std.mem.indexOf(u8, out.why.slice(), "different builds of this plugin") != null);
    }
    inline for (LoadOptions.names) |x| {
        out = .ok;
        dist.all_gather = fakeGatherAt(check_words - 3, 1 << @bitOffsetOf(LoadOptions, x[0]));
        try testing.expectEqual(null, try agreeToLoad(.ok, false, false, &out));
        try testing.expectEqual(Verdict.Code.unsupported, out.code);
        try testing.expect(std.mem.indexOf(u8, out.why.slice(), x[1]) != null);
    }
    try testing.expectEqual(early_work.hooked, plainRounds(&out));
    out = .ok;
    dist.all_gather = fakeGatherAt(check_words - 4, 1);
    try testing.expectEqual(null, try agreeToLoad(.ok, false, false, &out));
    try testing.expectEqual(Verdict.Code.unsupported, out.code);
    try testing.expect(std.mem.indexOf(u8, out.why.slice(), "DSV41TP_EXPERT_VOTE") != null);
    // The other rank takes its tokens from the rounded head, or says something that no load takes.
    inline for (.{ 1 << 2, 3 << 2 }) |theirs| {
        out = .ok;
        dist.all_gather = fakeGatherAt(check_words - 6, theirs);
        try testing.expectEqual(null, try agreeToLoad(.ok, false, false, &out));
        try testing.expectEqual(Verdict.Code.unsupported, out.code);
        try testing.expect(std.mem.indexOf(u8, out.why.slice(), "DSV41TP_HEAD_8BIT must be 0 or 1, the same on both Macs") != null);
    }
    // Here it is this rank that refuses; its row is the first of the two.
    out = .ok;
    dist.all_gather = fakeGather(0);
    try testing.expectEqual(0, try agreeToLoad(.no_nax, false, false, &out));
    try testing.expect(std.mem.indexOf(u8, out.why.slice(), "M5 or later") != null);
}

test "dsv41_tp rows: stream, router and picks of 2 to 6 rows in one launch, on the words of each row's own" {
    try rows_test.router(Driven, fixture.v41ReleaseFiles);
}

test "dsv41_tp rows: the query's product on the words of each row's own" {
    try rows_test.query(Driven, fixture.v41ReleaseFiles);
}

test "dsv41_tp rows: the output product on vectors has the lone row's words and stays as near to float64 as MLX's" {
    try rows_test.output(Driven, fixture.v41ReleaseFiles);
}

test "dsv41_tp prompt tail: its router and output product, in a pass of its own and inside a longer one, against float64" {
    try rows_test.tails(Driven, fixture.v41ReleaseFiles);
}

test "dsv41_tp rows: experts read once at 3, 4 and 6 rows and down in small groups at 5 to 8 give the words of the other launches" {
    try rows_test.experts(Driven, fixture.v41ReleaseFiles);
}

test "dsv41_tp rows: narrow experts with packed scales match the separate byte-scale products" {
    try rows_test.packedExperts(Driven, fixture.v41ReleaseFiles);
}

test "dsv41_tp rows: a lone drafter's stages on the trunk's narrow launches stay near the separate products" {
    try rows_test.stageExperts(Driven, fixture.v41ReleaseFiles);
}

test "dsv41_tp rows: one user's first output product from codes in blocks stays near today's at 2 to 8 rows" {
    try rows_test.fewOutput(Driven, fixture.v41ReleaseFiles);
}

test "dsv41_tp rows: several users' projections on the words of each row's lone step" {
    try rows_test.users(Driven, fixture.v41ReleaseFiles);
}

test "dsv41_tp rows: one user's verify of 2 to 8 rows, and a fault in each launch shows where it serves" {
    try rows_test.verifies(Driven, fixture.v41ReleaseDsparkFiles);
}

test "dsv41_tp rows: plain steps of 2 to 9 users, with requests that join, end and step alone" {
    try rows_test.steps(Driven, fixture.v41ReleaseFiles);
}

test "dsv41_tp rows: draft rounds of 2 to 4 users keep each request's bytes in any company" {
    try rows_test.rounds(Driven, fixture.v41ReleaseDsparkFiles);
}

test "dsv41_tp rows, gaps: drafts begun before the host reads leave tokens and state, behind any prompt and whatever comes between" {
    try gap_test.contexts(Driven, fixture.v41DsparkFiles, false);
}

test "dsv41_tp rows, gaps: the same on the release kernels" {
    try gap_test.contexts(Driven, fixture.v41ReleaseDsparkFiles, true);
}

test "dsv41_tp rows, gaps: both ranks of a pair with Engram tables run the same rounds and link calls" {
    try gap_test.ranks(Driven, fixture.v41EngramDsparkFiles, false);
}

test "dsv41_tp rows, gaps: both ranks of a pair on the release kernels run the same rounds and link calls" {
    try gap_test.ranks(Driven, fixture.v41ReleaseDsparkFiles, true);
}

test "dsv41_tp drawn: both ranks must support the fused kernels" {
    dist = .{ .rank = 0, .world_size = 2, .all_sum = &noCollective, .all_gather = fakeGather(0) };
    var out: Verdict = .ok;
    try testing.expect((try agreeOnFloors(.shared, true, false, &out)).fused);
    dist.all_gather = fakeGatherAt(1, -1);
    try testing.expect(!(try agreeOnFloors(.shared, true, false, &out)).fused);
    dist.all_gather = fakeGatherAt(1, 1);
    try testing.expect(!(try agreeOnFloors(.shared, false, false, &out)).fused);
}

test "dsv41_tp mix_wait: both ranks must support the fused norm" {
    dist = .{ .rank = 0, .world_size = 2, .all_sum = &noCollective, .all_gather = fakeGather(0) };
    var out: Verdict = .ok;
    try testing.expect((try agreeOnFloors(.shared, false, true, &out)).mix);
    dist.all_gather = fakeGatherAt(2, -1);
    try testing.expect(!(try agreeOnFloors(.shared, true, true, &out)).mix);
    dist.all_gather = fakeGatherAt(2, 1);
    try testing.expect(!(try agreeOnFloors(.shared, true, false, &out)).mix);
}

test "dsv41_tp: of two heads the lesser one's way holds for both ranks, whichever it is, and a load that failed on one is refused on both" {
    dist = .{ .rank = 0, .world_size = 2, .all_sum = &noCollective, .all_gather = undefined };
    const Said = struct { mine: Floors, gather: *const fn (?*anyopaque, abi.Array, *abi.Array) callconv(.c) Verdict, to: Floors = .lost, rank: ?usize = null };
    for ([_]Said{
        .{ .mine = .shared, .gather = fakeGather(0), .to = .shared },
        .{ .mine = .no_kernels, .gather = fakeGather(0), .to = .no_kernels },
        .{ .mine = .no_room, .gather = fakeGather(0), .to = .no_room },
        // The other one is the lesser, then this one.
        .{ .mine = .shared, .gather = fakeGather(-1), .to = .no_kernels, .rank = 1 },
        .{ .mine = .no_kernels, .gather = fakeGather(1), .to = .no_kernels, .rank = 0 },
        .{ .mine = .shared, .gather = fakeGather(-3), .to = .no_room, .rank = 1 },
        .{ .mine = .no_room, .gather = fakeGather(3), .to = .no_room, .rank = 0 },
        .{ .mine = .no_kernels, .gather = fakeGather(-1), .to = .unserved, .rank = 1 },
        .{ .mine = .unserved, .gather = fakeGather(2), .to = .unserved, .rank = 0 },
        // Neither has a copy, for reasons of their own: nothing changes on either.
        .{ .mine = .no_room, .gather = fakeGather(1), .to = .no_room },
        .{ .mine = .shared, .gather = fakeGather(-4) },
        .{ .mine = .lost, .gather = fakeGather(4) },
        // A control message of the host in place of the other rank's words.
        .{ .mine = .shared, .gather = fakeGatherAt(check_words - 1, 1) },
    }) |x| {
        dist.all_gather = x.gather;
        var out: Verdict = .ok;
        const got = try agreeOnFloors(x.mine, false, false, &out);
        try testing.expectEqual(x.to, got.to);
        try testing.expectEqual(x.rank, got.rank);
        try testing.expectEqual(x.to != .lost, out.isOk());
        if (x.to == .lost) try testing.expect(std.mem.indexOf(u8, out.why.slice(), "failed on one of the Macs") != null);
    }
    dist.all_gather = fakeGather(9);
    var out: Verdict = .ok;
    try testing.expectError(error.Dsv41TpLoadCheck, agreeOnFloors(.shared, false, false, &out));
}

test "dsv41_tp lone row, head: a pair where one rank has no copy of the head, or cannot share it, serves with what both can" {
    if (comptime !inside.known) return error.SkipZigTest;
    try ahead_test.unlikeHeads(Driven, fixture.v41ReleaseHeadFiles);
}

/// A gather whose other rank sends this one's row with the kernel words at `ctx`.
fn gatherKernels(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) Verdict {
    const a: A = .{ .ctx = x.ctx };
    if (mlx.mlx_array_eval(a) != 0) return Verdict.refuse(.failed, "eval");
    const mine = mlx.mlx_array_data_int32(a) orelse return Verdict.refuse(.failed, "data");
    var both: [2 * check_words]i32 = undefined;
    for (&both, 0..) |*w, i| w.* = mine[i % check_words];
    both[check_words + 4 ..][0..2].* = @as(*const [2]i32, @ptrCast(@alignCast(ctx.?))).*;
    out.* = .{ .ctx = mlx.mlx_array_new_data(&both, &[_]c_int{ 2, check_words }, 2, .int32).ctx };
    return .ok;
}

test "dsv41_tp: two Macs that would pick different kernels refuse the load by name" {
    defer ride_rounds.set(true);
    const mine: device.Device = .{ .gen = 17, .dies = 2, .nax = true, .os = .{ 27, 0 }, .gpu_cores = 80 };
    var cases: [6]struct { other: device.Device, why: []const u8 } = @splat(.{ .other = mine, .why = "" });
    cases[1].other.os = .{ 27, 3 };
    cases[2].other.os = .{ 26, 4 };
    cases[2].why = "macOS 27";
    cases[3].other.gpu_cores = 60;
    cases[4].other.dies = 1;
    cases[5].other.gen = 18;
    for (cases[3..]) |*c| c.why = "different GPUs";
    defer device.device_override = null;
    for (cases) |c| {
        device.device_override = c.other;
        var theirs = kernelWords();
        device.device_override = mine;
        dist = .{ .ctx = &theirs, .rank = 0, .world_size = 2, .all_sum = &noCollective, .all_gather = &gatherKernels };
        var out: Verdict = .ok;
        try testing.expectEqual(null, try agreeToLoad(.ok, false, false, &out));
        try testing.expectEqual(c.why.len == 0, out.isOk());
        try testing.expect(std.mem.indexOf(u8, out.why.slice(), c.why) != null);
    }
}

test "dsv41_tp start: the server's own steps of one row count as not asked for, prompts and steps of more do not, and its question ends the count" {
    if (!early_work.hooked or !mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var rig: batch_test.Rig(Driven) = undefined;
    try rig.open(fixture.v41DsparkFiles, 0, true);
    defer rig.close();
    defer early_work.unasked = .{};
    early_work.unasked = .{};
    const own = &early_work.unasked;
    for ([_]u32{ 1, 2 }) |slot| _ = try rig.call(.prefill, &.{slot}, &.{0}, &.{ 5, 6, 7 });
    try testing.expectEqual(0, own.steps);
    _ = try rig.call(.decode, &.{1}, &.{3}, &.{8});
    _ = try rig.call(.batched_rows, &.{1}, &.{4}, &.{9});
    try testing.expectEqual(2, own.steps);
    _ = try rig.call(.batched_rows, &.{ 1, 2 }, &.{ 5, 3 }, &.{ 9, 9 });
    try testing.expectEqual(2, own.steps);
    _ = try rig.call(.decode, &.{1}, &.{6}, &.{8});
    try testing.expectEqual(3, own.steps);
    try testing.expect(plainRounds(rig.m));
    _ = try rig.call(.decode, &.{1}, &.{7}, &.{8});
    try testing.expectEqual(3, own.steps);
}

test "dsv41_tp: both ranks of a pair end prompts, steps and batched steps on the same logits" {
    try pair_test.run(Driven, fixture.v41Files);
}

test "dsv41_tp: the same with Engram tables, whose rows a batched step reads and exchanges as one" {
    try pair_test.run(Driven, fixture.v41EngramFiles);
}

/// What the tests in `src/` drive of this file.
const Driven = struct {
    pub threadlocal var last_block: round.Block = .{};
    pub const Model = plugin_file.Model;
    pub const config = plugin_file.config;
    pub const table = plugin_file.table;
    pub const drafter = plugin_file.native_drafter;
    pub const early = early_work;
    pub fn load(ctx: *const abi.LoadCtx, s: mlx.mlx_stream, rank: u32) !*plugin_file.Model {
        var out: Verdict = .ok;
        var adapter = try adapters.Adapter.open(testing.io, testing.allocator, ctx.model_dir.slice(), plugin_file.config.of(ctx.parsed), &out);
        defer if (adapter) |*ad| ad.deinit();
        return loadWithAdapter(ctx, s, rank, if (adapter) |*ad| ad else null);
    }
    pub const Floors = plugin_file.Floors;
    pub const share = shareFloors;
    pub const shareAs = plugin_file.shareAs;
    pub const start = plugin_file.Model.start;
    pub const unload = plugin_file.unload;
    pub const dist = &plugin_file.dist;
    pub const together = runBatch;
    /// A plain step whose failure is the test's own, so it is not logged.
    pub const plain = plainRound;

    pub fn agree(ids: []const u32, pics: []const u64, want: abi.Logits) !void {
        _ = try checkRanksAgree(ids, pics, want, false);
    }
    /// A text step. Like the plugin's own `forward`, it lets an early layer 0 go.
    pub fn forward(m: *plugin_file.Model, slot: u32, ids: []const u32, pos: usize, want: abi.Logits, progress: ?*u64) !A {
        m.letGo();
        return run(m, slot, ids, pos, want, false, progress, .{}, null);
    }
    pub fn hosting(m: *plugin_file.Model, slot: u32, ids: []const u32, pos: usize, company: ?*const ride_rounds.Company) !A {
        m.letGo();
        return run(m, slot, ids, pos, .last_row, false, null, .{}, company);
    }
    /// A prompt step with `media` at its picture positions, the last row's logits.
    pub fn seen(m: *plugin_file.Model, slot: u32, ids: []const u32, pos: usize, media_rows: A) !A {
        var pics = try m.pictures(ids, media_rows);
        defer pics.deinit(gpa);
        return run(m, slot, ids, pos, .last_row, false, null, pics, null);
    }
};
const plugin_file = @This();

test "dsv41_tp drafts: a round repeats from a fresh state, and the drafts it refuses leave no trace" {
    try draft_test.run(Driven, fixture.v41DsparkFiles, 0);
}

test "dsv41_tp drafts: the same on the fused decode kernels, in the release's weight formats" {
    try draft_test.run(Driven, fixture.v41ReleaseDsparkFiles, 0);
}

test "dsv41_tp drafts: requests draft after plain batched steps as if their windows had been kept" {
    try draft_test.pauses(Driven, fixture.v41DsparkFiles);
    try draft_test.pauses(Driven, fixture.v41ReleaseDsparkFiles);
    try draft_test.aloneLater(Driven, fixture.v41ReleaseDsparkFiles);
}

test "dsv41_tp drafts: both ranks of a pair with Engram tables run the same rounds, whatever drafts they refuse" {
    try pair_test.drafts(Driven, fixture.v41EngramDsparkFiles);
}

test "dsv41_tp drafts: a round of one row leaves the state of a plain step" {
    try pair_test.oneRow(Driven, fixture.v41EngramDsparkFiles);
}

test "dsv41_tp ablation: both ranks of a pair ablate every path a request's rows take" {
    try pair_test.ablations(Driven, fixture.v41EngramDsparkFiles);
}

test "dsv41_tp drawn pair: mixed rounds, changing membership and reuse" {
    try pair_test.cpuFixture(Driven, .mixed);
}

test "dsv41_tp drawn solo: settle before drafting ahead, resume after a filter and honor caps and stops" {
    try pair_test.cpuFixture(Driven, .solo);
}

test "dsv41_tp drawn chat: registered step_group offers drafts under the shared suppress mask" {
    try pair_test.cpuFixture(Driven, .chat);
}

test "dsv41_tp drawn replies: 1,500 rounds through step_group keep the model's own probabilities, the same words on both ranks" {
    try law_test.replies(Driven, .usual);
}

test "dsv41_tp wide group drawn: as many writers as a group takes keep the model's own probabilities, the same words on both ranks" {
    try law_test.replies(Driven, .wide);
}

test "dsv41_tp drawn solo GPU: same replies as host settlement across two live ranks" {
    try law_test.replies(Driven, .solo);
}

test "dsv41_tp ride merge: 16 writers times 3 on the Engram trunk with all forms, then five ordinary writers" {
    try pair_test.rideMerge(Driven, fixture.v41EngramDsparkFiles);
}

test "dsv41_tp ride merge: the measure lets rounding pass and stops a prompt with another last token" {
    // Of ten seeds the one with the part that lay furthest off.
    try pair_test.rideMergeRounded(Driven, fixture.v41EngramDsparkFiles, 2);
}

test "dsv41_tp last rows: a pair's prompts with them in the pass before leave the states and logits of a pass of their own" {
    try pair_test.lastRows(Driven, fixture.v41EngramDsparkFiles, "fixtures/last_rows_engram.bin");
}

test "dsv41_tp last rows: the same on the release kernels" {
    try pair_test.lastRows(Driven, fixture.v41ReleaseDsparkFiles, "fixtures/last_rows_release.bin");
}

test "dsv41_tp last rows: in exact arithmetic they leave what a pass of their own leaves" {
    try pair_test.lastRowsExact(Driven, fixture.v41EngramDsparkFiles, "fixtures/last_rows_engram.bin", false);
}

test "dsv41_tp last rows: the same in exact arithmetic on the release's pack" {
    try pair_test.lastRowsExact(Driven, fixture.v41ReleaseDsparkFiles, "fixtures/last_rows_release.bin", true);
}

test "dsv41_tp last rows: the measure lets rounding pass and stops a replay that is too short" {
    try pair_test.lastRowsRounded(Driven, fixture.v41EngramDsparkFiles, "fixtures/last_rows_engram.bin", 1);
}

test "dsv41_tp ride rounds: a round inside a prompt's last chunk leaves every request where its own pass does" {
    try pair_test.rideRounds(Driven, fixture.v41EngramDsparkFiles, "fixtures/ride_rounds_engram.bin");
}

test "dsv41_tp ride rounds: the same on the release kernels" {
    try pair_test.rideRounds(Driven, fixture.v41ReleaseDsparkFiles, "fixtures/ride_rounds_release.bin");
}

test "dsv41_tp ride rounds: the measure lets rounding pass" {
    try pair_test.rideRoundsRounded(Driven, fixture.v41EngramDsparkFiles, "fixtures/ride_rounds_engram.bin", 1);
}

test "dsv41_tp ride rounds: in exact arithmetic a round inside leaves what the passes apart leave" {
    try pair_test.rideRoundsExact(Driven, fixture.v41EngramDsparkFiles, "fixtures/ride_rounds_engram.bin", false);
}

test "dsv41_tp ride rounds: the same in exact arithmetic on the release's pack" {
    try pair_test.rideRoundsExact(Driven, fixture.v41ReleaseDsparkFiles, "fixtures/ride_rounds_release.bin", true);
}

test "dsv41_tp group: CPU ranks agree on mixed drafts and rewind each slot to its own prefix" {
    try pair_test.cpuGroups(Driven);
}

test "dsv41_tp wide group: both ranks give requests in one group of over 32 the words they have in smaller ones, in exact arithmetic" {
    try wide_test.exact(Driven, fixture.v41EngramDsparkFiles);
}

test "dsv41_tp wide group: the same on the chip, on the release kernels" {
    try wide_test.chip(Driven, fixture.v41ReleaseDsparkFiles);
}

test "dsv41_tp row steps: a model loaded again has no price of a round" {
    try pair_test.loadsAgain(Driven, fixture.v41DsparkFiles);
}

test "dsv41_tp group: both ranks repeat verified IDs, logits and rewinds with Engram" {
    try pair_test.groups(Driven, fixture.v41EngramDsparkFiles);
}

test "dsv41_tp group: a request's mixed-width rounds keep their bytes in any company, on the release kernels" {
    try batch_test.groups(Driven, fixture.v41ReleaseDsparkFiles);
}

test "dsv41_tp drafts: a rewind leaves the state the kept rows alone leave" {
    var p: abi.Parsed = .{};
    try parsedFixture(&p);
    defer config.freeParsed(&p);
    var mdl: dsv41.Dsv41Model = undefined;
    const m = bareModel(&mdl, config.of(&p));
    defer _ = mlx.mlx_stream_free(m.s);
    try draft_test.rewinds(&mdl);
}

test "dsv41_tp start: layer 0 can run ahead behind a prompt of any length" {
    var p: abi.Parsed = .{};
    try parsedFixture(&p);
    defer config.freeParsed(&p);
    var mdl: dsv41.Dsv41Model = undefined;
    const m = bareModel(&mdl, config.of(&p));
    defer _ = mlx.mlx_stream_free(m.s);
    mdl.engrams = &.{};
    var st = try dsv41.initState(&mdl, gpa);
    defer st.deinit();
    const ids: [40]u32 = @splat(3);
    for ([_]usize{ 5, 40 }) |n| {
        // As a restored prompt's tail, which reads no table here.
        st.n = 1;
        try dsv41.armPrompt(&mdl, &st, ids[0..n], n - 1, false);
        try testing.expectEqual(n > dsv41.region_rows, st.armed != null);
        st.n += n;
        try testing.expect(dsv41.canBegin(&mdl, &st));
    }
}

test "dsv41_tp ahead: layers begun and let go leave the state as it was, taken they leave the step's, for a lone row" {
    var p: abi.Parsed = .{};
    try parsedFixture(&p);
    defer config.freeParsed(&p);
    var mdl: dsv41.Dsv41Model = undefined;
    const m = bareModel(&mdl, config.of(&p));
    defer _ = mlx.mlx_stream_free(m.s);
    try ahead_test.states(&mdl);
}

// A pack without a drafter runs no round, so it begins nothing.
test "dsv41_tp ahead: a pair's steps with 2 and 4 layers begun give the tokens and state of layer 0 alone, for a lone row" {
    try ahead_test.steps(Driven, fixture.v41DsparkFiles, 4, ahead_test.few, &.{ 2, 4 });
}

test "dsv41_tp ahead: a pair's steps with 2 and 4 layers begun give the tokens and state of layer 0 alone: with Engram tables, for a lone row" {
    try ahead_test.steps(Driven, fixture.v41EngramDsparkFiles, 3, ahead_test.few, &.{ 2, 4 });
}

test "dsv41_tp ahead: a pair whose begun layers are thrown away at a wrong token, another request, a stop and a draft round, for a lone row" {
    try ahead_test.steps(Driven, fixture.v41EngramDsparkFiles, 3, ahead_test.each, &.{4});
}

test "dsv41_tp ahead: a pair runs a step again where late rows are not there in time on either rank or both, for a lone row" {
    try ahead_test.stuck(Driven, fixture.v41EngramDsparkFiles);
}

test "dsv41_tp sampled: a pair's steps with the host's sampler say and leave what forwards and the same draws do, also where a step runs again, for a lone row" {
    try ahead_test.drawn(Driven, fixture.v41EngramDsparkFiles, 3);
}

test "dsv41_tp sampled: the same on the release kernels and a head that shares its floors, for a lone row" {
    if (comptime !inside.known) return error.SkipZigTest;
    try ahead_test.drawn(Driven, fixture.v41ReleaseHeadFiles, 3);
}

test "dsv41_tp sampled: the same on a link that runs with the GPU and a host held until the begun layers have run, for a lone row" {
    try ahead_test.drawnHeld(Driven, fixture.v41EngramDsparkFiles);
    try ahead_test.drawnHeld(Driven, fixture.v41ReleaseWholeFiles);
}

test "dsv41_tp together: several users' plain steps of a pair say and leave what batched forwards do, greedy and drawn, with layers begun, a join, a leave, a stop and drafts beside them" {
    try together_test.settled(Driven, fixture.v41EngramDsparkFiles, 3);
}

test "dsv41_tp together: the same for 2 to 32 users on a link that runs with the GPU, with late rows that do not come, and faults show" {
    try together_test.lazy(Driven, fixture.v41EngramDsparkFiles, 3);
    try together_test.lazy(Driven, fixture.v41DsparkFiles, 4);
}

test "dsv41_tp together: the same for 2 to 32 users on the release kernels" {
    try together_test.lazy(Driven, fixture.v41ReleaseWholeFiles, 3);
}

test "dsv41_tp together: a step's trunk and its begun layers both run the launches of few rows, where those serve" {
    try together_test.forms(Driven, fixture.v41ReleaseWholeFiles);
}

test "dsv41_tp group index: many users' index work by kind leaves the words and states it leaves user by user" {
    try group_test.words(Driven, fixture.v41ReleasePickFiles);
}

test "dsv41_tp round forms: whole rounds with the forms that keep the words leave the logits and states of rounds without them" {
    try group_test.forms(Driven, fixture.v41ReleasePickFiles);
}

test "dsv41_tp round order: a pair's rounds with their launches side by side, and with the heads in front of the wait, leave the same logits and states" {
    try group_test.order(Driven, fixture.v41ReleasePickFiles);
}

test "dsv41_tp group index: the same in many users' plain steps and the layers begun early" {
    try together_test.byKind(Driven, fixture.v41ReleasePickFiles);
}

test "dsv41_tp tables: a group's rounds raise the limit of a command buffer and put it back" {
    try together_test.bufferLimit(Driven, fixture.v41ReleasePickFiles);
}

test "dsv41_tp together: group support advertises the four-user limit" {
    if (!early_work.groups) return error.SkipZigTest;
    try testing.expectEqual(@as(u32, 4), drafter_table.plain_group.?(undefined));
}

test "dsv41_tp start: plain sampling is advertised when the server supports it" {
    if (!early_work.samples) return error.SkipZigTest;
    try testing.expect(drafter_table.plain_sampled.?(undefined));
}

// The release packs' drafter reads layer 3, so no more than 3 are begun.
test "dsv41_tp ahead: the same on the release kernels, with the Engram halves, late windows and sparse hand-overs: with Engram tables, for a lone row" {
    try ahead_test.steps(Driven, fixture.v41ReleaseEngramFiles, 3, ahead_test.few, &.{4});
}

test "dsv41_tp ahead: the same on the release kernels, with the Engram halves, late windows and sparse hand-overs: with a drafter, for a lone row" {
    try ahead_test.steps(Driven, fixture.v41ReleaseDsparkFiles, 3, ahead_test.few, &.{ 2, 4 });
}

test "dsv41_tp ahead: the same on a link that runs with the GPU, also with a host that is held until the begun layers have run, for a lone row" {
    try ahead_test.lazy(Driven, fixture.v41EngramDsparkFiles, 3, true);
    try ahead_test.lazy(Driven, fixture.v41DsparkFiles, 4, false);
    try ahead_test.lazy(Driven, fixture.v41ReleaseWholeFiles, 3, false);
}

test "dsv41_tp batch: a row beside 1 to 34 others keeps its bytes in any company" {
    try batch_test.run(Driven, fixture.v41Files, 0);
}

test "dsv41_tp batch: the same on the fused decode kernels, in the release's weight formats" {
    try batch_test.run(Driven, fixture.v41ReleaseFiles, 1);
}

test "dsv41_tp prompt end: a piece of few rows on a step's launches of the experts, any other on the prompt's" {
    try batch_test.promptEnd(Driven, fixture.v41ReleaseFiles);
}

/// A model with everything a slot's state is made from and nothing a forward launches, so it needs no GPU.
fn bareModel(mdl: *dsv41.Dsv41Model, c: *const config.Config) Model {
    mdl.dspark = null;
    mdl.cfg = c.*;
    mdl.n_layers = c.num_hidden_layers;
    mdl.act = .bfloat16;
    mdl.s = mlx.mlx_default_cpu_stream_new();
    return .{ .cfg = c.*, .weights = undefined, .mdl = mdl, .s = mdl.s };
}

fn parsedFixture(p: *abi.Parsed) !void {
    const files = [_]kit.sdk.fixture.File{ .{ .name = "config.json", .bytes = fixture.v41_config }, .{ .name = config.marker, .bytes = "{}" } };
    const mem: kit.sdk.fixture.MemDir = .{ .files = &files };
    try testing.expect(config.parse(&mem.packDir(), .of(fixture.v41_config), .{}, null, true, p).isOk());
}

test "dsv41_tp slots: 1, 2, 4 and 16 requests each hold their own state, and an ended one frees only its own" {
    var p: abi.Parsed = .{};
    try parsedFixture(&p);
    defer config.freeParsed(&p);
    var mdl: dsv41.Dsv41Model = undefined;
    var m = bareModel(&mdl, config.of(&p));
    defer _ = mlx.mlx_stream_free(m.s);
    defer m.slots.deinit(gpa);
    const width: c_int = @intCast(m.cfg.head_dim);
    var one: u64 = 0;
    for ([_]u32{ 1, 2, 4, 16 }) |n| {
        for (1..n + 1) |slot| {
            const st = try m.start(@intCast(slot));
            // Its own value in the window row of its own position.
            var row = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(row);
            const v = mlx.mlx_array_new_float(@floatFromInt(slot));
            defer _ = mlx.mlx_array_free(v);
            try mlx.check(mlx.mlx_full(&row, &[_]c_int{ 1, width }, 2, v, .float32, m.s));
            try st.layers[0].win.write(row, slot, m.s);
            st.n = slot + 1;
            if (one == 0) one = stateBytes(&m);
        }
        try testing.expectEqual(n * one, stateBytes(&m));
        // The middle one ends; the rest hold what they wrote, where they wrote it.
        const gone = n / 2 + 1;
        releaseSlot(&m, gone);
        releaseSlot(&m, gone);
        try testing.expectEqual((n - 1) * one, stateBytes(&m));
        for (1..n + 1) |slot| {
            const st = m.at(@intCast(slot), slot + 1);
            try testing.expectEqual(slot != gone, st != null);
            try testing.expect(m.at(@intCast(slot), slot) == null);
            if (st) |x| try expectWindow(x, slot, @floatFromInt(slot), m.s);
        }
        // Its id again is a fresh request, with nothing of the one before.
        const again = try m.start(gone);
        try testing.expectEqual(0, again.n);
        try expectWindow(again, gone, 0, m.s);
        // So is a prompt on an id still live (the host's warmup slot).
        const ones = mlx.mlx_array_new_float(1);
        defer _ = mlx.mlx_array_free(ones);
        var row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(row);
        try mlx.check(mlx.mlx_full(&row, &[_]c_int{ 1, width }, 2, ones, .float32, m.s));
        try again.layers[0].win.write(row, 0, m.s);
        const over = try m.start(gone);
        try testing.expectEqual(n, m.slots.count());
        try expectWindow(over, 0, 0, m.s);
        for (1..n + 1) |slot| releaseSlot(&m, @intCast(slot));
        try testing.expectEqual(0, stateBytes(&m));
    }
}

/// Every window row of `st`'s first layer is zero but `pos`'s, which is `want` throughout.
fn expectWindow(st: *const dsv41.State, pos: usize, want: f32, s: mlx.mlx_stream) !void {
    const win = st.layers[0].win;
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, win.buf, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const data = (mlx.mlx_array_data_float32(f) orelse return error.NoData)[0 .. win.cap * win.width];
    for (data, 0..) |v, i| try testing.expectEqual(if (i / win.width == pos % win.cap) want else 0, v);
}

test "dsv41_tp slots: what a batched step does not serve is refused by name, with every state left as it was" {
    var p: abi.Parsed = .{};
    try parsedFixture(&p);
    defer config.freeParsed(&p);
    var mdl: dsv41.Dsv41Model = undefined;
    var m = bareModel(&mdl, config.of(&p));
    defer _ = mlx.mlx_stream_free(m.s);
    defer m.slots.deinit(gpa);
    for ([_]u32{ 5, 6 }) |slot| (try m.start(slot)).n = slot;
    defer for ([_]u32{ 5, 6 }) |slot| releaseSlot(&m, slot);
    const ok: abi.Forward = .{ .mode = .batched_rows, .rows = 1, .tokens = .of(&.{ 1, 2 }), .slots = .of(&.{ 5, 6 }), .positions = .of(&.{ 5, 6 }) };
    const no_table: abi.Ablation = .{};
    var cases: [11]struct { f: abi.Forward, why: []const u8 } = @splat(.{ .f = ok, .why = "" });
    cases[0].f.mode = .verify;
    cases[0].why = "speculative";
    cases[1].f.ablation = &no_table;
    cases[1].why = "ablation";
    cases[2].f.capture_layers = .of(&.{1});
    cases[2].why = "capture";
    cases[3].f.rows = 2;
    cases[3].f.tokens = .of(&.{ 1, 2, 3, 4 });
    cases[3].why = "one token a slot";
    cases[4].f.slots = .of(&.{ 5, 5 });
    cases[4].why = "twice";
    cases[5].f.positions = .of(&.{5});
    cases[5].why = "a position a slot";
    cases[6].f.mode = .decode;
    cases[6].why = "batched decode step";
    cases[7].f.positions = .of(&.{ 5, 7 });
    cases[7].why = "does not follow";
    cases[8].f.slots = .of(&.{ 5, 9 });
    cases[8].why = "does not follow";
    cases[9].f.tokens = .of(&.{ 1, 4096 });
    cases[9].why = "vocabulary";
    // A batch never starts a request, whatever the position says.
    cases[10].f.slots = .of(&.{ 5, 9 });
    cases[10].f.positions = .of(&.{ 5, 0 });
    cases[10].why = "does not follow";
    for (cases) |c| {
        var out: abi.ForwardOut = .{};
        const v = forward(&m, &c.f, &out);
        try testing.expect(!v.isOk() and out.logits.ctx == null);
        if (std.mem.indexOf(u8, v.why.slice(), c.why) == null) {
            std.debug.print("wanted \"{s}\", got \"{s}\"\n", .{ c.why, v.why.slice() });
            return error.WrongRefusal;
        }
        try testing.expect(m.slots.count() == 2 and m.at(5, 5) != null and m.at(6, 6) != null);
    }
}

test "dsv41_tp: a prompt's first forward fails by name when the ranks hold different ids" {
    const ids = [_]u32{ 3, 1, 4, 1, 5 };
    dist = .{ .rank = 0, .world_size = 2, .all_sum = &noCollective, .all_gather = fakeGather(0) };
    try testing.expect(!try checkRanksAgree(&ids, &.{}, .last_row, false));
    dist.all_gather = fakeGatherAt(1, 1);
    try testing.expectError(error.Dsv41TpRanksDisagree, checkRanksAgree(&ids, &.{}, .last_row, false));
}

test "dsv41_tp: a first chunk runs whole where both ranks would" {
    const ids = [_]u32{ 3, 1, 4, 1, 5 };
    dist = .{ .rank = 0, .world_size = 2, .all_sum = &noCollective, .all_gather = fakeGather(0) };
    try testing.expect(try checkRanksAgree(&ids, &.{}, .last_row, true));
    dist.all_gather = fakeGather(-1);
    try testing.expect(!try checkRanksAgree(&ids, &.{}, .last_row, true));
    dist.all_gather = fakeGather(1);
    try testing.expect(!try checkRanksAgree(&ids, &.{}, .last_row, false));
}

test {
    _ = config;
    _ = batch;
    _ = dspark;
    _ = ablation;
    _ = @import("src/deepseek_v41/decode/qmv_twin.zig");
    _ = @import("src/deepseek_v41/decode/moe_nax.zig");
    _ = @import("src/deepseek_v41/decode/wide_proj.zig");
    _ = @import("src/deepseek_v41/decode/int8_head.zig");
    _ = @import("src/deepseek_v41/decode/head16.zig");
    _ = @import("src/deepseek_v41/expert_vote.zig");
    _ = trial;
    _ = @import("src/deepseek_v41/round_gaps.zig");
    _ = @import("src/deepseek_v41/trunk.zig");
    _ = row_steps;
    _ = round_forms;
    _ = @import("src/deepseek_v41/group_index.zig");
    _ = early_work;
    _ = @import("src/deepseek_v41/narrow.zig");
    _ = gap;
    _ = late_rows;
    _ = @import("src/deepseek_v41/host_watch.zig");
    _ = sampled;
    _ = @import("src/deepseek_v41/draw_fused.zig");
    _ = @import("src/deepseek_v41/drawn_test.zig");
    _ = @import("src/deepseek_v41/vision.zig");
    _ = @import("src/deepseek_v41/engram.zig");
    _ = @import("src/deepseek_v41/engram_wide.zig");
    _ = @import("src/deepseek_v41/engram_parts.zig");
    _ = table_back;
    _ = inside;
    _ = inside_test;
    _ = @import("src/deepseek_v41/late_array.zig");
    _ = @import("src/deepseek_v41/decode/attn.zig");
    _ = @import("src/deepseek_v41/decode/in_proj.zig");
    _ = @import("src/deepseek_v41/decode/moe_fp4.zig");
    _ = @import("src/deepseek_v41/decode/wo_a.zig");
    _ = @import("src/deepseek_v41/decode/wq_b.zig");
    _ = @import("src/deepseek_v41/prompt/idx_group.zig");
    _ = @import("src/deepseek_v41/prompt/idx_int8.zig");
    _ = @import("src/deepseek_v41/prompt/attn_core.zig");
    _ = @import("src/deepseek_v41/prompt/comp_split.zig");
    _ = @import("src/deepseek_v41/prompt/engram_direct.zig");
    _ = @import("src/deepseek_v41/prompt/hc_mix_g.zig");
    _ = @import("src/deepseek_v41/prompt/woa_piece.zig");
    _ = @import("src/deepseek_v41/prompt/seq_split.zig");
    _ = @import("src/deepseek_v41/prompt/chunk_plan.zig");
    _ = @import("src/deepseek_v41/prompt/few_rows.zig");
    _ = @import("src/deepseek_v41/prompt/held_rows.zig");
    _ = @import("src/deepseek_v41/prompt/one_buffer.zig");
    _ = last_rows;
    _ = prompt_forms;
    _ = @import("src/deepseek_v41/prompt/whole_tail.zig");
    _ = @import("src/gather_qmm_nax.zig");
    _ = tables;
    _ = @import("src/wide_tail.zig");
    _ = @import("src/deepseek_v41/prompt/dense_tiles.zig");
    _ = @import("src/deepseek_v41/prompt/woa_bands.zig");
}

test "dsv41_tp lone row, steps: a pair's plain steps with the splits out of the link's way and the short start end on the logits of wider launches" {
    try pair_test.loneSteps(Driven, fixture.v41ReleaseWholeFiles);
}

test "dsv41_tp lone row, steps: layers begun ahead, taken and thrown away, give the tokens and state of wider launches" {
    try ahead_test.steps(Driven, fixture.v41ReleaseWholeFiles, 3, ahead_test.each, &.{4});
}

test "dsv41_tp lone row, steps: restored prompts go on with the words of a cold run" {
    pair_test.forgetLone();
    try pair_test.prefixes(Driven, fixture.v41ReleaseWholeFiles);
    for (pair_test.loneRan()[0..3]) |n| try testing.expect(n > 0);
}

test "dsv41_tp lone row: layer 0's stream and mix out of the embedding in its copies have the words of the small launches" {
    var p: abi.Parsed = .{};
    try parsedFixture(&p);
    defer config.freeParsed(&p);
    var mdl: dsv41.Dsv41Model = undefined;
    const m = bareModel(&mdl, config.of(&p));
    defer _ = mlx.mlx_stream_free(m.s);
    try ahead_test.entry(&mdl);
}

test "dsv41_tp lone row: a row goes into the window ring by one launch with the words of MLX's two" {
    try lone_test.rings(Driven, fixture.v41ReleaseFiles);
}

test "dsv41_tp lone row: the router gives the words of the router that more rows take, equal keys and keys that are no number too" {
    try lone_test.router(Driven, fixture.v41ReleaseFiles);
}

test "dsv41_tp mix_wait: both sums, streams, norms and splits have the same words at every wide group width" {
    var b: lone_test.Bench(Driven) = undefined;
    try b.open(fixture.v41ReleaseFiles);
    defer b.close();
    try batch.checkMixWait(&b);
}

test "dsv41_tp lone row: the first launch without its mixes and the mixes beside give the words of the launch that more rows take" {
    try lone_test.mixes(Driven, fixture.v41ReleaseFiles);
}

test "dsv41_tp lone row: a step's last launches give the words of the chains that other steps take" {
    try lone_test.ends(Driven, fixture.v41ReleaseFiles);
}

test "dsv41_tp lone row: wo_b on the kit's kernel stays within its rounding" {
    try lone_test.output(Driven, fixture.v41ReleaseFiles);
}

test "dsv41_tp lone row, head: the token's score and column without the head's whole product are those with it, also of equal, blocked, hidden and infinite ones" {
    try head4_test.short(Driven, fixture.v41ReleaseFiles, false);
    try head4_test.short(Driven, fixture.v41ReleaseFiles, true);
}

test "dsv41_tp head: a load scores from the pack's own rows, and with DSV41TP_HEAD_8BIT from the 8-bit codes of the same rows" {
    try pair_test.headOfPack(Driven, fixture.v41ReleaseHeadFiles);
}

test "dsv41_tp head: the pack's own weights in f32 at every width lie nearer to sums in f64 than MLX's product" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    try head16.exact(testing.allocator);
}

test "dsv41_tp lone row, head: a text of the pick that the load cannot compile leaves the next slower way, with the same token" {
    try head4_test.unmade(Driven, fixture.v41ReleaseFiles);
}

test "dsv41_tp lone row, head: planted faults in its launches show" {
    try head4_test.shortFaults(Driven, fixture.v41ReleaseFiles, false);
    try head4_test.shortFaults(Driven, fixture.v41ReleaseFiles, true);
}

test "dsv41_tp lone row, head: a pair whose halves share their floors gives the whole head's token whenever the other's floor comes, and scores fewer columns" {
    if (comptime !inside.known) return error.SkipZigTest;
    try head4_test.shared(Driven, fixture.v41ReleaseFiles, false);
    try head4_test.shared(Driven, fixture.v41ReleaseFiles, true);
}

test "dsv41_tp lone row, head: a floor of the last step, one too high, one of a rank without a leader and another column's bound show" {
    if (comptime !inside.known) return error.SkipZigTest;
    try head4_test.sharedFaults(Driven, fixture.v41ReleaseFiles, false);
    try head4_test.sharedFaults(Driven, fixture.v41ReleaseFiles, true);
}

test "dsv41_tp lone row, head: a pair's steps share their floors once each, also with layers thrown away and when run again, and rounds and other users do not" {
    if (comptime !inside.known) return error.SkipZigTest;
    try ahead_test.floors(Driven, fixture.v41ReleaseHeadFiles, 3);
}

test "dsv41_tp lone row, head: every column of a rank's half lies within the bound, and two faults break it" {
    try head4_test.shortBound(Driven, fixture.v41ReleaseFiles, false);
    try head4_test.shortBound(Driven, fixture.v41ReleaseFiles, true);
}

test "dsv41_tp lone row, inside: wo_b in groups of 32 outputs gives the words of the kit's groups of four" {
    if (comptime !inside.known) return error.SkipZigTest;
    try lone_test.ringOutput(Driven, fixture.v41ReleaseFiles);
}

test "dsv41_tp lone row, inside: a ring by too few of a launch's groups shows" {
    if (comptime !inside.known) return error.SkipZigTest;
    try inside_test.faults(Driven, fixture.v41ReleaseFiles, .short_count);
}

test "dsv41_tp lone row: wq_b on twice the threadgroups gives the words of the launch that more rows take" {
    try lone_test.query(Driven, fixture.v41ReleaseFiles);
}

test "dsv41_tp lone row: wo_a in tiles gives the words of the launch that more rows take" {
    try lone_test.tiles(Driven, fixture.v41ReleaseFiles);
}

test "dsv41_tp lone row: wo_a that asks for the splits first gives the words of the tiles, with equal scores, empty splits and sums that are no number too" {
    try lone_test.asks(Driven, fixture.v41ReleaseListTrunkFiles);
}

test "dsv41_tp lone row: a list's splits without a key can be left out, before and behind a full window" {
    try lone_test.lists(Driven, fixture.v41ReleaseListTrunkFiles);
}

test "dsv41_tp lone row: a list with a place for every key holds them in order whatever their scores, no number too" {
    try lone_test.fullLists(Driven, fixture.v41ReleaseListTrunkFiles);
}

test "dsv41_tp lone row, steps: splits asked for first and those without a key left out keep tokens and state, every layer counted" {
    try ahead_test.splits(Driven, fixture.v41ReleaseListFiles, 3);
}

test "dsv41_tp lone row: a text that the load cannot compile leaves the one before it in place" {
    try lone_test.unmade(Driven, fixture.v41ReleaseListTrunkFiles);
}

test "dsv41_tp lone row: down with shared activations gives the words of the launch that more rows take" {
    try lone_test.twins(Driven, fixture.v41ReleaseFiles);
}

test "dsv41_tp lone row: the Engram projection cut by outputs gives the whole product's words" {
    try lone_test.cuts();
}

test "dsv41_tp lone row: a pair that halves the Engram projections ends on the logits of one that does not" {
    try pair_test.engramSteps(Driven, fixture.v41ReleaseEngramFiles);
}

test "dsv41_tp lone row: the Engram halves on a CPU pair give the whole product and one order of link calls" {
    try pair_test.engramLink();
}

test "dsv41_tp lone row, inside: the ringing and waiting kernels give the plain ones' words across the CPU" {
    if (comptime !inside.known) return error.SkipZigTest;
    try inside_test.chains(Driven, fixture.v41ReleaseFiles);
}

test "dsv41_tp lone row, inside: a value rung before it is written shows" {
    if (comptime !inside.known) return error.SkipZigTest;
    try inside_test.faults(Driven, fixture.v41ReleaseFiles, .rung_first);
}

test "dsv41_tp lone row, inside: values that go out through the caches show" {
    if (comptime !inside.known) return error.SkipZigTest;
    try inside_test.faults(Driven, fixture.v41ReleaseFiles, .cached);
}

test "dsv41_tp lone row, inside: a sum read through the caches changes words, or the log says that this chip does not show it" {
    if (comptime !inside.known) return error.SkipZigTest;
    try inside_test.faults(Driven, fixture.v41ReleaseFiles, .read_cached);
}

test "dsv41_tp lone row, inside: a sum read before the wait shows" {
    if (comptime !inside.known) return error.SkipZigTest;
    try inside_test.faults(Driven, fixture.v41ReleaseFiles, .read_first);
}

test "dsv41_tp lone row, inside: steps begun ahead, thrown away and behind refused drafts keep tokens and state, and every sum crosses so" {
    if (comptime !inside.known) return error.SkipZigTest;
    try ahead_test.inside(Driven, fixture.v41ReleaseHeadFiles, 3);
}

test "dsv41_tp lone row, inside: a pair whose sums cross the CPU ends on the logits of MLX's launches" {
    if (comptime !inside.known) return error.SkipZigTest;
    try pair_test.crossing(Driven, fixture.v41ReleaseHeadFiles);
}

test "dsv41_tp lone row, inside: soak, off unless DSV41TP_SOAK_S names its seconds" {
    if (comptime !inside.known) return error.SkipZigTest;
    try inside_test.soak(Driven, fixture.v41ReleaseFiles);
}

test "dsv41_tp prefix: module-owned text cache is available to the tensor host" {
    const hooks = table.cache.aux orelse return error.MissingPrefixCache;
    var p: abi.Parsed = .{};
    try parsedFixture(&p);
    defer config.freeParsed(&p);
    var mdl: dsv41.Dsv41Model = undefined;
    var m = bareModel(&mdl, config.of(&p));
    defer _ = mlx.mlx_stream_free(m.s);
    try testing.expect(p.caps.prefix_cache and hooks.enabled(&m));
    var peak: u64 = 123;
    try testing.expectEqual(Verdict.Code.unsupported, hooks.import_plan(&m, .{}, &peak).code);
}

fn prefixTestStep(m: *Model, st: *dsv41.State, id: u32) !void {
    const n = st.n;
    try draft_test.step(m.mdl, st, n, id);
    var sc = dsv41.Scope.init(gpa, m.s);
    defer sc.deinit();
    for (st.ds, 0..) |*r, k| {
        const value = try sc.f(@floatFromInt(id * 3 + k));
        try r.write(try sc.broadcast(value, &.{ 1, @intCast(r.width) }), n, m.s);
    }
}

test "dsv41_tp prefix: both pool parities survive wrap, row growth, donor release and repeated restores" {
    const h = table.cache.aux.?;
    var p: abi.Parsed = .{};
    try parsedFixture(&p);
    defer config.freeParsed(&p);
    var mdl: dsv41.Dsv41Model = undefined;
    var m = bareModel(&mdl, config.of(&p));
    defer _ = mlx.mlx_stream_free(m.s);
    var stages: [2]dsv41.Layer = undefined;
    mdl.dspark = .{ .stages = &stages, .targets = &.{}, .block = 3, .heads = undefined };
    defer m.slots.deinit(gpa);
    var tokens: [154]u32 = undefined;
    for (&tokens, 0..) |*v, i| v.* = @intCast((i * 13 + 5) % 97);
    for ([_]usize{ 61, 62 }) |n| {
        const prompt = tokens[0 .. n + 1];
        try testing.expect(h.begin_prompt(&m, 1, .of(prompt), .{}, 0, true).isOk());
        const st = m.at(1, 0).?;
        for (tokens[0..n]) |id| try prefixTestStep(&m, st, id);
        st.calib.observe(0.9, false);
        st.draw_calib.observe(0.6, true);
        st.draw_seed = 123;
        const draw_calib = st.draw_calib;
        st.copies.observe(17, 7, 4);
        const calib = st.calib;
        const copies = st.copies;
        const expected = try draft_test.digest(&mdl, st);
        try st.prefix.finish(&m, m.s, st);
        for (tokens[n..]) |id| try prefixTestStep(&m, st, id);
        const grown = try draft_test.digest(&mdl, st);
        const held = stateBytes(&m);
        var snap: abi.Handle = null;
        try testing.expect(h.snapshot(&m, 1, &snap).isOk() and snap != null);
        defer h.free(&m, snap);
        const bill = h.bytes(&m, snap);
        try testing.expect(bill > @sizeOf(dsv41.State));
        // The live request answers for the rows both hold.
        const own = prefix_cache.Hooks(Model).heldBytes(&m, snap);
        try testing.expectEqual(dsv41.shares_rows, own < bill);
        try testing.expectEqual(held - own, stateBytes(&m));
        var again: abi.Handle = snap;
        try testing.expect(h.snapshot(&m, 1, &again).isOk() and again == null);
        releaseSlot(&m, 1);
        try testing.expectEqual(0, stateBytes(&m));

        var info: abi.AuxSnapshotInfo = .{};
        try testing.expect(h.describe(&m, snap, &info).isOk());
        try testing.expectEqual(n, info.n);
        try testing.expectEqualSlices(u32, tokens[0..n], info.ids.slice());
        var key: u64 = 0;
        try testing.expect(h.prefix_key(&m, .of(tokens[0..n]), .{}, &key).isOk());
        try testing.expectEqual(key, info.prefix_key);
        var sliced: abi.Handle = snap;
        try testing.expectEqual(Verdict.Code.unsupported, h.slice(&m, snap, n - 1, &sliced).code);
        try testing.expect(sliced == null);
        try testing.expect(h.slice(&m, snap, n, &sliced).isOk());
        defer h.free(&m, sliced);
        // Alone, a state's rows move into a buffer no longer than they need.
        try testing.expect(h.bytes(&m, snap) <= bill);
        try testing.expectEqual(h.bytes(&m, snap), h.bytes(&m, sliced));
        // Four concurrent consumers can advance and release in any order.
        for ([_]abi.Handle{ snap, sliced, snap, snap }, 2..) |source, k|
            try testing.expect(h.restore_at(&m, @intCast(k), source, n).isOk());
        for ([_]u32{ 4, 2, 5, 3 }) |slot| {
            const restored = m.at(slot, n).?;
            try testing.expectEqualDeep(calib, restored.calib);
            try testing.expectEqualDeep(draw_calib, restored.draw_calib);
            try testing.expectEqual(null, restored.draw_seed);
            try testing.expectEqualDeep(copies, restored.copies);
            try testing.expectEqual(expected, try draft_test.digest(&mdl, restored));
            try testing.expect(h.begin_prompt(&m, slot, .of(prompt), .{}, n, false).isOk());
            for (tokens[n..]) |id| try prefixTestStep(&m, restored, id);
            try testing.expectEqual(grown, try draft_test.digest(&mdl, restored));
            releaseSlot(&m, slot);
        }
    }
}

/// Requests that go on from each other's kept states, and what MLX holds for them.
const Chat = struct {
    m: *Model,
    base: usize,
    /// Every row of the test's longest text once, in all layers that keep them.
    row: u64 = 0,
    kept: [4]abi.Handle = @splat(null),
    const h = table.cache.aux.?;

    /// Runs `text` but its last token on `slot`, from `kept[from]`, and keeps the state at `to`. Without `to` the server
    /// asks for none, as for a question beside the chat.
    fn turn(c: *Chat, slot: u32, from: ?usize, text: []const u32, to: ?usize) !*dsv41.State {
        var info: abi.AuxSnapshotInfo = .{ .n = 0 };
        if (from) |k| {
            try testing.expect(h.describe(c.m, c.kept[k], &info).isOk() and h.restore_at(c.m, slot, c.kept[k], info.n).isOk());
        }
        try testing.expect(h.begin_prompt(c.m, slot, .of(text), .{}, info.n, to != null).isOk());
        const st = c.m.at(slot, @intCast(info.n)).?;
        for (text[st.n .. text.len - 1], 0..) |id, i| {
            try prefixTestStep(c.m, st, id);
            if (i % 40 == 39) _ = try draft_test.digest(c.m.mdl, st);
        }
        try st.prefix.finish(c.m, c.m.s, st);
        var kept: abi.Handle = null;
        try testing.expect(h.snapshot(c.m, slot, &kept).isOk());
        try testing.expectEqual(to != null, kept != null);
        if (to) |k| c.kept[k] = kept;
        _ = try draft_test.digest(c.m.mdl, st);
        return st;
    }

    fn active() usize {
        var n: usize = 0;
        _ = mlx.mlx_get_active_memory(&n);
        return n;
    }

    /// What the states are billed: the live ones, and the kept ones as the server asks for them.
    fn billed(c: *const Chat) u64 {
        var sum = stateBytes(c.m);
        for (c.kept) |k| sum += prefix_cache.Hooks(Model).heldBytes(c.m, k);
        return sum;
    }

    /// The rows are what MLX holds, `rows` of them; the windows and open groups of every state are small beside them.
    fn expectRows(c: *const Chat, rows: usize) !void {
        if (!dsv41.shares_rows) return;
        // Metal rounds each buffer up to a page of 16 KB, which nobody is billed for. One copy of the rows is seven times this.
        const pages: usize = if (mlx.metalKernelsAvailable()) 4 * 16384 else 0;
        for (0..200) |_| {
            _ = mlx.mlx_synchronize(c.m.s);
            if (active() - c.base <= c.billed() + pages) break;
            kit.util.crt.sleepMs(1);
        }
        errdefer std.debug.print("chat: {d} rows, {d} bytes held, {d} billed\n", .{ rows, active() - c.base, c.billed() });
        try testing.expect(active() - c.base <= c.billed() + pages);
        try testing.expect(active() - c.base >= rows * c.row);
        // The buffers grow by a quarter.
        try testing.expect(c.billed() <= rows * c.row * 5 / 4 + 600_000);
    }
};

test "dsv41_tp prefix: a chat's states hold its rows once, a question beside it leaves no copy, and the last one gives them back" {
    var p: abi.Parsed = .{};
    try parsedFixture(&p);
    defer config.freeParsed(&p);
    var mdl: dsv41.Dsv41Model = undefined;
    var m = bareModel(&mdl, config.of(&p));
    defer _ = mlx.mlx_stream_free(m.s);
    var stages: [2]dsv41.Layer = undefined;
    mdl.dspark = .{ .stages = &stages, .targets = &.{}, .block = 3, .heads = undefined };
    defer m.slots.deinit(gpa);
    var cache: usize = 0;
    // A buffer from MLX's cache can be a little larger than asked for.
    _ = mlx.mlx_set_cache_limit(&cache, 0);
    defer _ = mlx.mlx_set_cache_limit(&cache, cache);
    _ = mlx.mlx_clear_cache();
    var chat: Chat = .{ .m = &m, .base = Chat.active() };
    for (0..m.cfg.num_hidden_layers) |li| {
        if (mdl.isKvSource(li)) chat.row += 2 * m.cfg.head_dim / m.cfg.dsv4_compress_ratios[li];
        if (mdl.isOwner(li)) chat.row += 2 * m.cfg.dsv4_index_head_dim / m.cfg.dsv4_compress_ratios[li];
    }
    const h = Chat.h;
    var text: [2001]u32 = undefined;
    for (&text, 0..) |*v, i| v.* = @intCast((i * 13 + 5) % 97);

    // A prompt, its answer, and the next turn behind the answer, whose request is still alive.
    _ = try chat.turn(1, null, text[0..1601], 0);
    const answered = try chat.turn(1, 0, text[0..1801], 1);
    const answer = try draft_test.digest(&mdl, answered);
    releaseSlot(&m, 1);
    const going = try chat.turn(2, 1, &text, 2);
    try chat.expectRows(2000);
    const whole = try draft_test.digest(&mdl, going);

    // Beside the prompt, a request of 60 tokens more: it reads from the same start, and nothing of it stays.
    var other = text;
    for (other[1600..]) |*id| id.* = 7;
    const beside = try chat.turn(3, 0, other[0..1661], null);
    try chat.expectRows(2000 + 1660);
    try testing.expect(try draft_test.digest(&mdl, beside) != answer);
    releaseSlot(&m, 3);
    try chat.expectRows(2000);
    // Another chat from the same start is kept.
    const fork = try chat.turn(3, 0, other[0..1801], 3);
    try chat.expectRows(2000 + 1800);
    const forked = try draft_test.digest(&mdl, fork);
    releaseSlot(&m, 3);

    // Every state still gives what it was, after all that was written in the rows it shares.
    for ([_]struct { usize, usize, u64 }{ .{ 1, 1800, answer }, .{ 2, 2000, whole }, .{ 3, 1800, forked } }) |x| {
        try testing.expect(h.restore_at(&m, 4, chat.kept[x[0]], x[1]).isOk());
        try testing.expectEqual(x[2], try draft_test.digest(&mdl, m.at(4, x[1]).?));
        releaseSlot(&m, 4);
    }
    releaseSlot(&m, 2);
    // The rows go with the last holder, and a short state left alone does not keep a long buffer.
    for ([_]struct { usize, usize }{ .{ 2, 1800 + 1800 }, .{ 3, 1800 }, .{ 1, 1600 } }) |x| {
        h.free(&m, chat.kept[x[0]]);
        chat.kept[x[0]] = null;
        try testing.expectEqual(0, stateBytes(&m));
        try chat.expectRows(x[1]);
    }
    h.free(&m, chat.kept[0]);
    chat.kept[0] = null;
    try testing.expectEqual(0, chat.billed());
    try testing.expectEqual(chat.base, Chat.active());
}

test "rows-once review: a question asked while its chat rests leaves no more behind than one asked during a turn, its answer saved or not" {
    var p: abi.Parsed = .{};
    try parsedFixture(&p);
    defer config.freeParsed(&p);
    var mdl: dsv41.Dsv41Model = undefined;
    var m = bareModel(&mdl, config.of(&p));
    defer _ = mlx.mlx_stream_free(m.s);
    var stages: [2]dsv41.Layer = undefined;
    mdl.dspark = .{ .stages = &stages, .targets = &.{}, .block = 3, .heads = undefined };
    defer m.slots.deinit(gpa);
    var cache: usize = 0;
    _ = mlx.mlx_set_cache_limit(&cache, 0);
    defer _ = mlx.mlx_set_cache_limit(&cache, cache);
    _ = mlx.mlx_clear_cache();
    var text: [2001]u32 = undefined;
    for (&text, 0..) |*v, i| v.* = @intCast((i * 13 + 5) % 97);
    var other = text;
    for (other[1600..]) |*id| id.* = 7;
    var held: [3]usize = undefined;
    for (&held, [_]bool{ false, true, true }, [_]bool{ true, true, false }) |*to, rests, answered| {
        var chat: Chat = .{ .m = &m, .base = Chat.active() };
        defer for (chat.kept) |k| Chat.h.free(&m, k);
        _ = try chat.turn(1, null, text[0..1601], 0);
        if (answered) _ = try chat.turn(1, 0, text[0..1801], 1);
        releaseSlot(&m, 1);
        const from: usize = @intFromBool(answered);
        // The chat's next turn runs while the question is asked, or comes behind it: the agent waited for its tool.
        if (!rests) _ = try chat.turn(2, from, &text, 2);
        _ = try chat.turn(3, 0, other[0..1661], null);
        releaseSlot(&m, 3);
        if (rests) _ = try chat.turn(2, from, &text, 2);
        releaseSlot(&m, 2);
        for (0..20) |_| {
            _ = mlx.mlx_synchronize(m.s);
            kit.util.crt.sleepMs(1);
        }
        to.* = Chat.active() - chat.base;
        std.debug.print("rests {}, answer saved {}: {d} bytes held, {d} billed\n", .{ rests, answered, to.*, chat.billed() });
    }
    try testing.expect(held[1] <= held[0] + held[0] / 10);
    try testing.expect(held[2] <= held[0] + held[0] / 10);
}

test "rows-once review: a chat's short turn is kept, also behind a question asked while the chat rested" {
    var p: abi.Parsed = .{};
    try parsedFixture(&p);
    defer config.freeParsed(&p);
    var mdl: dsv41.Dsv41Model = undefined;
    var m = bareModel(&mdl, config.of(&p));
    defer _ = mlx.mlx_stream_free(m.s);
    var stages: [2]dsv41.Layer = undefined;
    mdl.dspark = .{ .stages = &stages, .targets = &.{}, .block = 3, .heads = undefined };
    defer m.slots.deinit(gpa);
    var cache: usize = 0;
    _ = mlx.mlx_set_cache_limit(&cache, 0);
    defer _ = mlx.mlx_set_cache_limit(&cache, cache);
    _ = mlx.mlx_clear_cache();
    var chat: Chat = .{ .m = &m, .base = Chat.active() };
    for (0..m.cfg.num_hidden_layers) |li| {
        if (mdl.isKvSource(li)) chat.row += 2 * m.cfg.head_dim / m.cfg.dsv4_compress_ratios[li];
        if (mdl.isOwner(li)) chat.row += 2 * m.cfg.dsv4_index_head_dim / m.cfg.dsv4_compress_ratios[li];
    }
    defer for (chat.kept) |k| Chat.h.free(&m, k);
    var text: [2001]u32 = undefined;
    for (&text, 0..) |*v, i| v.* = @intCast((i * 13 + 5) % 97);
    var other = text;
    for (other[1600..]) |*id| id.* = 7;
    _ = try chat.turn(1, null, text[0..1601], 0);
    releaseSlot(&m, 1);
    _ = try chat.turn(3, 0, other[0..1661], null);
    releaseSlot(&m, 3);
    // A tool's short answer: the chat's own next prompt.
    _ = try chat.turn(2, 0, text[0..1661], 2);
    releaseSlot(&m, 2);
    try testing.expect(chat.kept[2] != null);
    try chat.expectRows(1660);
}

test "rv dsv41_tp prefix: a saved prompt keeps its rows whatever other requests of the chat do" {
    var p: abi.Parsed = .{};
    try parsedFixture(&p);
    defer config.freeParsed(&p);
    var mdl: dsv41.Dsv41Model = undefined;
    var m = bareModel(&mdl, config.of(&p));
    defer _ = mlx.mlx_stream_free(m.s);
    var stages: [2]dsv41.Layer = undefined;
    mdl.dspark = .{ .stages = &stages, .targets = &.{}, .block = 3, .heads = undefined };
    defer m.slots.deinit(gpa);
    const h = Chat.h;
    var chat: Chat = .{ .m = &m, .base = 0 };
    defer h.free(&m, chat.kept[0]);
    var texts: [3][1801]u32 = undefined;
    for (&texts, 0..) |*text, k| for (text, 0..) |*v, i| {
        v.* = @intCast(if (i < 1600) (i * 13 + 5) % 97 else 7 + k);
    };
    const prompt = try draft_test.digest(&mdl, try chat.turn(1, null, texts[0][0..1601], 0));
    // The first request still answers when a second one goes on from the prompt and is saved.
    _ = try chat.turn(1, 0, &texts[0], null);
    _ = try chat.turn(2, 0, &texts[1], 1);
    releaseSlot(&m, 2);
    // No request goes on from the middle of that state.
    var part: abi.Handle = null;
    try testing.expect(!h.slice(&m, chat.kept[1], 800, &part).isOk() and part == null);
    // A third one from the prompt; the saved state is evicted, and the first request ends.
    _ = try chat.turn(3, 0, &texts[2], null);
    h.free(&m, chat.kept[1]);
    releaseSlot(&m, 1);
    try testing.expect(h.restore_at(&m, 4, chat.kept[0], 1600).isOk());
    try testing.expectEqual(prompt, try draft_test.digest(&mdl, m.at(4, 1600).?));
    releaseSlot(&m, 4);
    releaseSlot(&m, 3);
}

test "dsv41_tp prefix: what a chat keeps is not restored once a step broke off in its rows, and is as it was where it has its own" {
    var p: abi.Parsed = .{};
    try parsedFixture(&p);
    defer config.freeParsed(&p);
    var mdl: dsv41.Dsv41Model = undefined;
    var m = bareModel(&mdl, config.of(&p));
    defer _ = mlx.mlx_stream_free(m.s);
    var stages: [2]dsv41.Layer = undefined;
    mdl.dspark = .{ .stages = &stages, .targets = &.{}, .block = 3, .heads = undefined };
    defer m.slots.deinit(gpa);
    var chat: Chat = .{ .m = &m, .base = 0 };
    var text: [80]u32 = undefined;
    for (&text, 0..) |*v, i| v.* = @intCast(i);
    const was = try draft_test.digest(&mdl, try chat.turn(1, null, &text, 0));
    var other = text;
    other[0] = 9;
    _ = try chat.turn(2, null, &other, 1);
    defer for (chat.kept) |k| Chat.h.free(&m, k);
    m.fail(1);
    try testing.expectEqual(1, m.slots.count());
    releaseSlot(&m, 2);
    try testing.expectEqual(!dsv41.shares_rows, Chat.h.restore_at(&m, 3, chat.kept[0], 79).isOk());
    if (!dsv41.shares_rows) {
        try testing.expectEqual(was, try draft_test.digest(&mdl, m.at(3, 79).?));
        releaseSlot(&m, 3);
    }
    try testing.expect(Chat.h.restore_at(&m, 3, chat.kept[1], 79).isOk());
    releaseSlot(&m, 3);
}

test "dsv41_tp prefix: validate before replacing a live slot, advance a matching boundary and clear cold retries" {
    const h = table.cache.aux.?;
    var p: abi.Parsed = .{};
    try parsedFixture(&p);
    defer config.freeParsed(&p);
    var mdl: dsv41.Dsv41Model = undefined;
    var m = bareModel(&mdl, config.of(&p));
    defer _ = mlx.mlx_stream_free(m.s);
    defer m.slots.deinit(gpa);
    defer for ([_]u32{ 1, 2, 3 }) |slot| releaseSlot(&m, slot);
    const ids = [_]u32{ 1, 2, 3, 4, 5, 6, 7 };
    const st = try m.start(1);
    for (ids[0..3]) |id| try prefixTestStep(&m, st, id);
    // The host can arm at the current position, as at decode-end.
    try testing.expect(h.begin_prompt(&m, 1, .of(ids[0..4]), .{}, 3, true).isOk());
    var snap: abi.Handle = null;
    try testing.expect(h.snapshot(&m, 1, &snap).isOk() and snap != null);
    defer h.free(&m, snap);
    const other = try m.start(2);
    try prefixTestStep(&m, other, 11);
    try testing.expect(!h.restore_at(&m, 2, snap, 2).isOk());
    try testing.expect(m.at(2, 1) == other);
    var foreign = m;
    try testing.expect(!h.restore_at(&foreign, 2, snap, 3).isOk());
    try testing.expect(h.restore_at(&m, 2, snap, 3).isOk());
    try testing.expect(!h.begin_prompt(&m, 2, .of(&.{ 2, 2, 3, 4 }), .{}, 3, true).isOk());
    try testing.expect(!h.begin_prompt(&m, 2, .of(&ids), .{}, 1, true).isOk());
    // A longer prompt goes on from the shorter boundary.
    try testing.expect(h.begin_prompt(&m, 2, .of(&ids), .{}, 3, true).isOk());
    const extended = m.at(2, 3).?;
    try testing.expectEqualSlices(u32, &ids, extended.prefix.prompt);
    for (ids[3..6]) |id| try prefixTestStep(&m, extended, id);
    try extended.prefix.finish(&m, m.s, extended);
    try testing.expect(h.handoff(&m, 2, 3).isOk());
    try testing.expect(m.at(2, 6) == null and m.at(3, 6) == extended);
    var next: abi.Handle = null;
    try testing.expect(h.snapshot(&m, 3, &next).isOk() and next != null);
    defer h.free(&m, next);
    var info: abi.AuxSnapshotInfo = .{};
    try testing.expect(h.describe(&m, next, &info).isOk());
    try testing.expectEqualSlices(u32, ids[0..6], info.ids.slice());
    try testing.expect(h.restore_at(&m, 2, next, 6).isOk());
    try testing.expect(h.begin_prompt(&m, 2, .of(&ids), .{}, 0, false).isOk());
    try testing.expect(!m.slots.contains(2));
    try testing.expect(h.begin_prompt(&m, 2, .of(&ids), .{}, 0, true).isOk());
    var incomplete: abi.Handle = snap;
    try testing.expect(h.snapshot(&m, 2, &incomplete).isOk() and incomplete == null);
}

test "dsv41_tp images: both ranks place a picture's rows on every prompt path, and as its rows would be text" {
    try pair_test.pictures(Driven, fixture.v41ImageFiles, false);
}

test "dsv41_tp images: the same with Engram tables, resumed from a prefix and after another picture" {
    try pair_test.pictures(Driven, fixture.v41EngramImageFiles, true);
}

test "dsv41_tp prefix: real Engram and DSpark ranks replay exact and extended boundaries" {
    try pair_test.prefixes(Driven, fixture.v41EngramDsparkFiles);
}

test "dsv41_tp prefix: in exact arithmetic a restored prompt leaves what a cold one leaves whose last rows ride" {
    try pair_test.prefixesExact(Driven, fixture.v41EngramDsparkFiles);
}

test "dsv41_tp row pieces: a pass whose rows run in two pieces leaves what it leaves in one, from the first size to the last, with Engram tables and a round inside" {
    try pair_test.rowPieces(Driven, fixture.v41EngramDsparkFiles, .exact, &.{
        .{ .len = 1792, .apart = true },                  .{ .len = 1809, .apart = true, .inside = true }, .{ .len = 2048, .apart = true },
        .{ .len = 3839, .apart = true, .inside = true }, .{ .len = 3840, .inside = true },
    });
}

test "dsv41_tp row pieces: the same where every next layer starts on the first sum" {
    try pair_test.rowPieces(Driven, fixture.v41DsparkFiles, .exact, &.{ .{ .len = 2100, .inside = true }, .{ .len = 2908, .apart = true } });
}

test "dsv41_tp row pieces: behind a kept chat" {
    try pair_test.rowPieces(Driven, fixture.v41EngramDsparkFiles, .exact, &.{ .{ .len = 1809, .from = 301, .apart = true }, .{ .len = 2908, .from = 1003, .apart = true, .inside = true } });
    try pair_test.rowPieces(Driven, fixture.v41DsparkFiles, .exact, &.{.{ .len = 2100, .from = 1003, .apart = true }});
}

test "dsv41_tp row pieces: a request with an ablation keeps its rows in one piece" {
    try pair_test.rowPieces(Driven, fixture.v41DsparkFiles, .exact, &.{.{ .len = 1809, .apart = true, .ablated = true }});
}

test "dsv41_tp row pieces: the same with the chip's bf16 activations, its combine launch and a last span of one row" {
    try pair_test.rowPieces(Driven, fixture.v41EngramDsparkFiles, .halves, &.{ .{ .len = 2305, .apart = true }, .{ .len = 3001, .inside = true } });
}

test "dsv41_tp row pieces: on the chip no word moves from the first size on" {
    try pair_test.rowPieces(Driven, fixture.v41ReleaseDsparkFiles, .metal, &.{
        .{ .len = 1792, .inside = true }, .{ .len = 1809, .apart = true, .inside = true }, .{ .len = 2048, .apart = true },
        .{ .len = 2305, .inside = true }, .{ .len = 3000, .apart = true },                 .{ .len = 3839, .apart = true, .inside = true },
        .{ .len = 3000, .from = 1003, .apart = true },
    });
}

test "dsv41_tp row pieces: the same with pictures in the prompt" {
    try pair_test.rowPiecesSeen(Driven, fixture.v41EngramImageFiles, fixture.v41_image_token, &.{ 2000, 3700 });
}

test "prompt exchange: NAX release pair logits and state" {
    try pair_test.promptExchange(Driven, fixture.v41ReleaseFiles);
}

test "prompt exchange: logits and state of a short pass the Macs share, in five random texts, and two planted faults" {
    try pair_test.sharedRows(Driven, fixture.v41ReleaseFiles);
}

test "dsv41_tp last rows: the state cut out behind them is the one kept before them, and both go on alike" {
    const h = table.cache.aux.?;
    var p: abi.Parsed = .{};
    try parsedFixture(&p);
    defer config.freeParsed(&p);
    var mdl: dsv41.Dsv41Model = undefined;
    var m = bareModel(&mdl, config.of(&p));
    defer _ = mlx.mlx_stream_free(m.s);
    var stages: [2]dsv41.Layer = undefined;
    mdl.dspark = .{ .stages = &stages, .targets = &.{}, .block = 3, .heads = undefined };
    defer m.slots.deinit(gpa);
    var tokens: [320]u32 = undefined;
    for (&tokens, 0..) |*v, i| v.* = @intCast((i * 13 + 5) % 97);
    const slack = dsv41.RING_SLACK;
    for ([_]usize{ 1, 61, 62, 287 }) |at| for ([_]usize{ 1, 4, slack, slack + 1 }) |behind| {
        const text = tokens[0 .. at + behind];
        var kept: [2]abi.Handle = @splat(null);
        defer for (kept) |k| h.free(&m, k);
        var ends: [2]u64 = undefined;
        for (&kept, &ends, 0..) |*k, *end, rides| {
            const slot: u32 = @intCast(1 + rides);
            try testing.expect(prefix_cache.Hooks(Model).beginPromptAt(&m, slot, .of(text), .{}, 0, at).isOk());
            const st = m.at(slot, 0).?;
            if (rides == 1) try st.cutAt(&mdl, at);
            for (text, 0..) |id, i| {
                if (rides == 0 and i == at) try st.prefix.finish(&m, m.s, st);
                if (st.cut) |*c| for (0..mdl.n_layers) |li| {
                    const comp = st.layers[li].comp orelse continue;
                    var sc = dsv41.Scope.init(gpa, m.s);
                    defer sc.deinit();
                    // What `draft_test.step` pools.
                    const value = try sc.f(@floatFromInt(@as(usize, id) * 64 + li));
                    try c.mark(&sc, li, m.cfg.dsv4_compress_ratios[li], try sc.broadcast(value, &.{ 1, @intCast(2 * comp.width) }), i);
                };
                try prefixTestStep(&m, st, id);
            }
            if (rides == 1) try st.prefix.finish(&m, m.s, st);
            st.dropCut();
            try testing.expect(h.snapshot(&m, slot, k).isOk() and k.* != null);
            var info: abi.AuxSnapshotInfo = .{};
            try testing.expect(h.describe(&m, k.*, &info).isOk());
            try testing.expectEqualSlices(u32, text[0..at], info.ids.slice());
            end.* = try draft_test.digest(&mdl, st);
        }
        try testing.expectEqual(ends[0], ends[1]);
        // The requests above still hold the rows, then nobody else does.
        for ([_]bool{ true, false }) |shared| {
            if (!shared) for ([_]u32{ 1, 2 }) |slot| releaseSlot(&m, slot);
            var found: [2][2]u64 = undefined;
            for (kept, &found, 5..) |k, *f, slot| {
                try testing.expect(h.restore_at(&m, @intCast(slot), k, at).isOk());
                const st = m.at(@intCast(slot), at).?;
                f[0] = try draft_test.digest(&mdl, st);
                for (0..9) |i| try prefixTestStep(&m, st, @intCast(70 + i));
                f[1] = try draft_test.digest(&mdl, st);
                releaseSlot(&m, @intCast(slot));
            }
            // One row more than the rings' slack writes over the window's first.
            const whole = behind <= slack or at + behind <= m.cfg.sliding_window + slack;
            try testing.expectEqual(whole, found[0][0] == found[1][0]);
            try testing.expect(!whole or found[0][1] == found[1][1]);
        }
    };
}

test "dsv41_tp pass head: marks and a trial control keep restored logits, state and every link call" {
    try pair_test.passHead(Driven, fixture.v41EngramDsparkFiles);
}

test "dsv41_tp writers between passes: both ranks keep every logit and each slot's state" {
    try pair_test.passWriters(Driven, fixture.v41EngramDsparkFiles);
}

test "dsv41_tp admission between passes: nested prompts and writers keep their logits, states and saved prefixes" {
    try pair_test.passGuests(Driven, fixture.v41EngramDsparkFiles);
}

test "dsv41_tp LoRA: whole and pre-cut packs on both ranks match an independently folded pack, including scale and ties" {
    try @import("src/lora_test.zig").compare();
}

test "dsv41_tp LoRA: both ranks require the same launch, digest and scale, even when only one could open the file" {
    var out: Verdict = .ok;
    dist = .{ .rank = 0, .world_size = 2, .all_sum = &noCollective, .all_gather = fakeGatherAt(check_words - 3, 1 << @bitOffsetOf(LoadOptions, "lora")) };
    _ = try agreeToLoad(.ok, false, false, &out);
    try testing.expect(std.mem.indexOf(u8, out.why.slice(), "--lora") != null);
    out = .ok;
    dist.all_gather = fakeGather(0);
    try agreeAdapter(0x1234_5678_89ab_cdef, &out);
    try testing.expect(out.isOk());
    inline for (0..3) |back| {
        out = .ok;
        dist.all_gather = fakeGatherAt(back, if (back == 2) -1 else 1);
        try agreeAdapter(0x1234_5678_89ab_cdef, &out);
        try testing.expect(std.mem.indexOf(u8, out.why.slice(), "--lora") != null);
    }
}

test "dsv41_tp LoRA: the registered load folds a marked fixture on both ranks and publishes only a folded adapter" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    try @import("src/lora_test.zig").registered(Driven, .{ .rank = 0, .world_size = 2, .all_sum = &noCollective, .all_gather = fakeGather(0) });
}

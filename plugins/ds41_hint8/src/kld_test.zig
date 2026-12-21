//! The in-process KLD of a lossy configuration against native lossless, on one load of the real pack (`DSV41_KLD`).
//!
//! One process loads the pack through the plugin's own load (src/load.zig: its parse and load, as the server loads
//! it, with the arm's levers set for the load), and runs every window twice on the served all-rows route (`run`'s
//! `.all_rows` arm: a fresh state, then `extendAllResumable`): the native arm, every lever at its lossless value, then
//! the candidate arm. Per row it takes the full-vocabulary f32 KL(native || candidate) and whether the two argmaxes
//! agree. `served=` first compares the load's composition with the server's line for the same pack
//! (`DSV41_KLD_SERVED_LOG`, src/composition.zig), field by field.
//!
//! The arms switch inside the one model, at run time (`DSV41_KLD_ARM`):
//!   `pf_int8=<level>`: `DS41_HINT8_PF_INT8` at that level. Its int8 weights are made once at load by its one owner
//!     (`pf_int8.Plan.of`, `trunkLoad`); the native arm holds the table (`Table.held`), so its calls run exact. Levels 3
//!     and 4 are the kit's w8a8; level 5 (HINT8-RF on TurboNAX) runs on the served epilogue route: the producers'
//!     epilogues write wq_a+wkv's, wq_b's and the shared expert's codes (`pf_int8.byEpilogue`), wo_b takes a separate
//!     quantizeI8 pass. A level whose plan builds nothing is refused by name.
//!   `f32attn`: the f32 attention chain (`attnWideF32`) in place of the wide attention core, the gather off.
//!   `engram=<pack dir>`: the Engram tables of another pack (`dsv41_nvfp4_pack.py --engram-mxfp4`'s MXFP4 sibling of
//!     the loaded fp8 pack), opened beside the model's own and swapped in for the candidate's passes only
//!     (`swapTables`). The tables are the only difference, so both arms run the loaded pack's route (the fp8 pack's ssd
//!     path); the candidate's rows come from its own tables. Engaged: the candidate's tables in place in every
//!     candidate pass, never in a native one.
//!   `served=<lossless pack dir>`: the loaded pack's served composition against the lossless pack's route, with no
//!     lever's variable set (a variable that chooses PF_INT8, HEAD8, the Engram residency or the weight path is
//!     refused). The load is the served one: a pack that stores level 5's trunk (`hint8_trunk`) at level 5 with its bf16
//!     head (`pf_int8.levelOf`, `head8Of`), its HINT4XL Engram tables held, and the fusions `fuse.settle` chose. The
//!     candidate runs all of it; the native arm holds the int8 table, swaps in the lossless pack's fp8 tables (opened
//!     beside the held ones, read from the drive) and runs no fusion, the lossless pack's ssd route, so its logits
//!     equal a run on the lossless pack's own load (compare the native digests). Engaged: every int8 weight, level 5's
//!     epilogue route, and every Engram layer on the pack's HINT4XL table in every candidate pass, none in a native one.
//! Each window's native logits are hashed (sha256 of the f32 `[L, V]`), so a run's native arm can be shown equal to
//! another run's.
//! Engagement is measured, not assumed (`Meter`): the native arm must run no lossy lever (`PF_INT8`, `ATTN_F16`: every
//! LOSSY row of levers.zig, held to that set at compile time), and the candidate must run its own lever in every window
//! (`check`). The load keeps the pack's bf16 head (`DS41_HINT8_HEAD8=0`) for the native arm; with `DSV41_KLD_CAND_HEAD8=1`
//! the candidate takes HEAD8's 8-bit requantization of it (`dsv41.quantizedLin`, made once at load), the served
//! default's head; the head that ran is counted in each arm (`dsv41.head_calls`).
//!
//! The windows file (`DSV41_KLD_WINDOWS`): u32 count, then per window a u32 length and that many u32 ids (`readWindows`).
//! `DSV41_KLD_TEXT` with `DSV41_KLD_WINDOWS_OUT` writes one from a text, tokenized by mlx-serve's own tokenizer (the
//! file `/tokenize` calls), as one stream cut into `n_ctx` windows of `n_ctx - 1` ids (`windowsOf`).

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const device = @import("mlx_serve").mlx_device;
const tokenizer = @import("mlx_serve").tokenizer;
const env = @import("env.zig");
const dsv41 = @import("ds41/deepseek_v41.zig");
const lev = @import("ds41/levers.zig");
const pfint8 = @import("ds41/prompt/pf_int8.zig");
const hepi = @import("ds41/prompt/hint8_epi.zig");
const flash_attn = @import("ds41/prompt/flash_attn.zig");
const load = @import("load.zig");
const comp = @import("composition.zig");
const fixture = @import("ds41/decode/fixture.zig");
const engram = @import("ds41/engram.zig");
const fusion = @import("ds41/fuse.zig");

const A = mlx.mlx_array;
const testing = std.testing;

// ── the windows file ──

pub const WindowsError = error{ KldWindowsEmpty, KldWindowsTruncated, KldWindowsTrailing, KldWindowEmpty, OutOfMemory };

/// The windows of a windows file: `ids[k]` is window k's ids (slices of one allocation; `deinit` frees them).
pub const Windows = struct {
    all: []u32,
    ids: [][]const u32,

    pub fn deinit(w: *Windows, gpa: std.mem.Allocator) void {
        gpa.free(w.all);
        gpa.free(w.ids);
        w.* = undefined;
    }

    pub fn rows(w: *const Windows) usize {
        var n: usize = 0;
        for (w.ids) |x| n += x.len;
        return n;
    }
};

/// `raw` read as a windows file. Refused by name: no window (a file shorter than its count, or a count of 0), a window
/// of no ids, a length or ids past the file's end, and bytes after the last window.
pub fn readWindows(gpa: std.mem.Allocator, raw: []const u8) WindowsError!Windows {
    if (raw.len < 4) return error.KldWindowsEmpty;
    const n = std.mem.readInt(u32, raw[0..4], .little);
    if (n == 0) return error.KldWindowsEmpty;
    // First pass: every length and the bounds, before anything is allocated from them.
    var off: usize = 4;
    var total: usize = 0;
    for (0..n) |_| {
        if (raw.len - off < 4) return error.KldWindowsTruncated;
        const len = std.mem.readInt(u32, raw[off..][0..4], .little);
        off += 4;
        if (len == 0) return error.KldWindowEmpty;
        if ((raw.len - off) / 4 < len) return error.KldWindowsTruncated;
        off += 4 * @as(usize, len);
        total += len;
    }
    if (off != raw.len) return error.KldWindowsTrailing;
    const all = try gpa.alloc(u32, total);
    errdefer gpa.free(all);
    const ids = try gpa.alloc([]const u32, n);
    off = 4;
    var at: usize = 0;
    for (ids) |*w| {
        const len: usize = std.mem.readInt(u32, raw[off..][0..4], .little);
        off += 4;
        for (all[at..][0..len], 0..) |*t, i| t.* = std.mem.readInt(u32, raw[off + 4 * i ..][0..4], .little);
        w.* = all[at..][0..len];
        off += 4 * len;
        at += len;
    }
    return .{ .all = all, .ids = ids };
}

/// The windows file of one token stream: `stream.len / n_ctx` windows, window k the ids
/// `[n_ctx k, n_ctx k + n_ctx - 1)`, so its `n_ctx - 1` rows predict ids that are all in the stream (the old route's
/// rows 0..n_ctx-2 of an `n_ctx`-id window). A stream shorter than one window is refused. Caller frees.
pub fn windowsOf(gpa: std.mem.Allocator, stream: []const u32, n_ctx: usize) ![]u8 {
    if (n_ctx < 2) return error.KldWindowsContext;
    const n = stream.len / n_ctx;
    if (n == 0) return error.KldTextShort;
    const len = n_ctx - 1;
    const out = try gpa.alloc(u8, 4 + n * 4 * (1 + len));
    std.mem.writeInt(u32, out[0..4], @intCast(n), .little);
    var off: usize = 4;
    for (0..n) |k| {
        std.mem.writeInt(u32, out[off..][0..4], @intCast(len), .little);
        off += 4;
        for (stream[k * n_ctx ..][0..len]) |t| {
            std.mem.writeInt(u32, out[off..][0..4], t, .little);
            off += 4;
        }
    }
    return out;
}

/// The text the old route tokenized: its harness read the file in Python's text mode, whose universal newlines turn
/// `\r\n` and a lone `\r` into `\n` before `/tokenize` saw it. Caller frees.
pub fn readAsText(gpa: std.mem.Allocator, raw: []const u8) ![]u8 {
    const out = try gpa.alloc(u8, raw.len);
    var n: usize = 0;
    var i: usize = 0;
    while (i < raw.len) : (i += 1) {
        if (raw[i] == '\r') {
            out[n] = '\n';
            if (i + 1 < raw.len and raw[i + 1] == '\n') i += 1;
        } else out[n] = raw[i];
        n += 1;
    }
    return gpa.realloc(out, n);
}

// ── the arms ──

/// The candidate arm (`DSV41_KLD_ARM`).
pub const Arm = union(enum) {
    /// `DS41_HINT8_PF_INT8` at this level, its table made at load and taken only in the candidate's passes.
    pf_int8: u32,
    /// The f32 attention chain in place of the wide core (the gather off).
    f32attn,
    /// The Engram tables of the pack at this dir in place of the loaded pack's, in the candidate's passes.
    engram: []const u8,
    /// The loaded pack's served composition; the native arm on the lossless pack at this dir's route.
    served: []const u8,

    pub fn parse(s: []const u8) error{KldArmUnknown}!Arm {
        const t = std.mem.trim(u8, s, " ");
        if (std.mem.eql(u8, t, "f32attn")) return .f32attn;
        const e = "engram=";
        if (std.mem.startsWith(u8, t, e)) {
            if (t.len == e.len) return error.KldArmUnknown;
            return .{ .engram = t[e.len..] };
        }
        const sv = "served=";
        if (std.mem.startsWith(u8, t, sv)) {
            if (t.len == sv.len) return error.KldArmUnknown;
            return .{ .served = t[sv.len..] };
        }
        const p = "pf_int8=";
        if (std.mem.startsWith(u8, t, p)) {
            const lv = std.fmt.parseInt(u32, t[p.len..], 10) catch return error.KldArmUnknown;
            if (lv == 0) return error.KldArmUnknown;
            return .{ .pf_int8 = lv };
        }
        return error.KldArmUnknown;
    }

    pub fn format(a: Arm, w: *std.Io.Writer) std.Io.Writer.Error!void {
        switch (a) {
            .pf_int8 => |lv| try w.print("pf_int8={d}", .{lv}),
            .f32attn => try w.writeAll("f32attn"),
            .engram => |d| try w.print("engram={s}", .{d}),
            .served => |d| try w.print("served={s}", .{d}),
        }
    }
};

pub const Side = enum { native, candidate };

/// The lossy levers' engaged calls, and the attention cores', over a span of time (`since`).
pub const Meter = struct {
    /// `PF_INT8`'s int8 GEMM calls (`pf_int8.trunk_calls`).
    int8: u64 = 0,
    /// `ATTN_F16`'s f16 core calls.
    f16: u64 = 0,
    f32: u64 = 0,
    flash: u64 = 0,
    gather: u64 = 0,
    /// Level 5's route: int8 calls from a producer's codes (`pf_int8.ready_calls`), calls by the separate pass at a
    /// site an epilogue serves (`pf_int8.stray_pass_calls`), and rows an epilogue wrote codes for
    /// (`hint8_epi.rows_written`).
    ready: u64 = 0,
    stray: u64 = 0,
    epi_rows: u64 = 0,
    /// Head calls by the head's form (`dsv41.head_calls`): dense (the pack's bf16) and requantized (HEAD8).
    head_dense: u64 = 0,
    head_q: u64 = 0,
    /// Engram layers whose table was the candidate's during the pass (`engram=`, `served=`; `runArm` sets it).
    engram_cand: u64 = 0,
    /// Engram layers whose table in place during the pass held HINT4XL rows (`Table.hint4xl`; `runArm` sets it).
    engram_h4xl: u64 = 0,

    pub fn now() Meter {
        return .{
            .head_dense = dsv41.head_calls[0].load(.monotonic),
            .head_q = dsv41.head_calls[1].load(.monotonic),
            .ready = pfint8.ready_calls.load(.monotonic),
            .stray = pfint8.stray_pass_calls.load(.monotonic),
            .epi_rows = hepi.rows_written.load(.monotonic),
            .int8 = pfint8.trunk_calls.load(.monotonic),
            .f16 = dsv41.core_calls[@intFromEnum(dsv41.Core.f16)].load(.monotonic),
            .f32 = dsv41.core_calls[@intFromEnum(dsv41.Core.f32)].load(.monotonic),
            .flash = dsv41.core_calls[@intFromEnum(dsv41.Core.flash)].load(.monotonic),
            .gather = dsv41.core_calls[@intFromEnum(dsv41.Core.gather)].load(.monotonic),
        };
    }

    pub fn since(after: Meter, before: Meter) Meter {
        return .{ .head_dense = after.head_dense - before.head_dense, .head_q = after.head_q - before.head_q, .ready = after.ready -% before.ready, .stray = after.stray -% before.stray, .epi_rows = after.epi_rows - before.epi_rows, .int8 = after.int8 -% before.int8, .f16 = after.f16 - before.f16, .f32 = after.f32 - before.f32, .flash = after.flash - before.flash, .gather = after.gather - before.gather, .engram_cand = before.engram_cand, .engram_h4xl = before.engram_h4xl };
    }
};

// Every LOSSY lever is metered: a new one fails the build here until `Meter` counts it and `check` refuses it in the
// native arm.
comptime {
    @setEvalBranchQuota(100_000);
    for (lev.rows) |r| if (r.class == .lossy and !std.mem.eql(u8, r.name, "PF_INT8") and !std.mem.eql(u8, r.name, "ATTN_F16"))
        @compileError("kld_test: the LOSSY lever " ++ r.name ++ " has no meter: count it in Meter and refuse it in check");
}

pub const Verdict = error{ KldNativeLossy, KldCandidateNotEngaged, KldCandidateOffRoute, KldCandidateOtherLossy, KldCandidateHeadNot8, KldCandidateTablesNotHint4xl };

/// What a window's candidate must have run: every one of the `built` int8 weights (for `engram=`, the Engram layer
/// count: every layer's table the candidate's), the `by_epilogue` of them from producer codes (`Table.epilogueCount`),
/// the 8-bit head where `head8` (`DSV41_KLD_CAND_HEAD8`), and for `served=` the `tables` Engram layers each on its
/// HINT4XL table.
pub const Want = struct { built: usize = 0, by_epilogue: usize = 0, head8: bool = false, tables: usize = 0 };

/// One window's verdict on its two meters. The native arm ran no lossy lever, no producer wrote codes, and no pass
/// read a candidate's or a HINT4XL Engram table; the candidate ran its own lever, every one of the `built` int8 weights
/// at least once for `pf_int8` and `served=` (a wide pass takes each), and no other lossy one. At level 5 it ran the
/// served route too: each of the `by_epilogue` weights an epilogue serves (`Table.epilogueCount`) took its producer's
/// codes, and none of their calls took the separate pass. The native arm ran the pack's dense head; the candidate ran
/// the 8-bit head alone where `want.head8`, else no 8-bit head. `served=` is the served load's composition at once:
/// level 5's weights on the served route, the pack's head, and every Engram layer on the pack's HINT4XL table.
pub fn check(arm: Arm, want: Want, native: Meter, cand: Meter) Verdict!void {
    const built = want.built;
    const by_epilogue = want.by_epilogue;
    if (native.int8 != 0 or native.f16 != 0 or native.epi_rows != 0 or native.head_q != 0 or native.engram_cand != 0 or native.engram_h4xl != 0) return error.KldNativeLossy;
    if (want.head8) {
        if (cand.head_q == 0 or cand.head_dense != 0) return error.KldCandidateHeadNot8;
    } else if (cand.head_q != 0) return error.KldCandidateOtherLossy;
    switch (arm) {
        .pf_int8 => {
            if (cand.int8 == 0 or cand.int8 < built) return error.KldCandidateNotEngaged;
            if (cand.stray != 0 or cand.ready < by_epilogue) return error.KldCandidateOffRoute;
            if (cand.f16 != 0 or cand.engram_cand != 0) return error.KldCandidateOtherLossy;
        },
        .f32attn => {
            if (cand.f32 == 0) return error.KldCandidateNotEngaged;
            if (cand.int8 != 0 or cand.f16 != 0 or cand.epi_rows != 0 or cand.engram_cand != 0) return error.KldCandidateOtherLossy;
        },
        .engram => {
            if (built == 0 or cand.engram_cand != built) return error.KldCandidateNotEngaged;
            if (cand.int8 != 0 or cand.f16 != 0 or cand.epi_rows != 0) return error.KldCandidateOtherLossy;
        },
        .served => {
            if (built == 0 or cand.int8 < built) return error.KldCandidateNotEngaged;
            if (cand.stray != 0 or cand.ready < by_epilogue) return error.KldCandidateOffRoute;
            if (want.tables == 0 or cand.engram_cand != want.tables or cand.engram_h4xl != want.tables) return error.KldCandidateTablesNotHint4xl;
            if (cand.f16 != 0) return error.KldCandidateOtherLossy;
        },
    }
}

/// A test's planted bugs: the arm switch leaves the int8 table held in the candidate, or takes it in the native arm.
pub var plant_candidate_off = false;
pub var plant_native_on = false;

/// The model's served attention core and its head, kept at load, so each arm sets its own from them: `head` the pack's
/// (null: leave the model's), `head8` its 8-bit requantization the candidate takes (`DSV41_KLD_CAND_HEAD8`).
pub const Saved = struct {
    gather: ?dsv41.GatherAttn,
    head: ?dsv41.Lin = null,
    head8: ?dsv41.Lin = null,
    /// `engram=`: the loaded pack's tables and the candidate pack's; `served=`: the lossless pack's and the loaded
    /// pack's. One a layer (empty for the other arms).
    native_tables: []const engram.Table = &.{},
    cand_tables: []const engram.Table = &.{},
    /// `served=`: the fusions the served load chose (`fuse.settle`), the candidate's; the native arm runs none, as the
    /// lossless pack's ssd path does. Null for the other arms (both arms keep the load's).
    served_fuse: ?fusion.Fuse = null,
};

/// `engrams`' tables set to `tables` (one a layer, in order; empty: left as they are), in place, where the forward
/// reads them. Returns how many of them are `cand`'s (by descriptor).
pub fn swapTables(engrams: []dsv41.EngramLayer, tables: []const engram.Table, cand: []const engram.Table) usize {
    var n: usize = 0;
    for (engrams, 0..) |*e, k| {
        if (k < tables.len) e.table = tables[k];
        if (k < cand.len and e.table.fd == cand[k].fd) n += 1;
    }
    return n;
}

/// How many of `engrams`' tables in place hold HINT4XL rows.
pub fn hint4xlCount(engrams: []const dsv41.EngramLayer) usize {
    var n: usize = 0;
    for (engrams) |*e| n += @intFromBool(e.table.hint4xl);
    return n;
}

fn setFuse(m: *dsv41.Dsv41Model, f: fusion.Fuse) void {
    m.fuse = f;
    fusion.ps().mxfp8_qmm = f.mxfp8_qmm;
}

/// `side`'s Engram tables put in place in `engrams`: the native ones, and for the candidate of `engram=` and `served=`
/// the candidate's. Returns how many of the tables in place are the candidate's.
pub fn armTables(engrams: []dsv41.EngramLayer, saved: Saved, arm: Arm, side: Side) usize {
    _ = swapTables(engrams, saved.native_tables, saved.cand_tables);
    if (side == .candidate and (arm == .engram or arm == .served)) _ = swapTables(engrams, saved.cand_tables, saved.cand_tables);
    return swapTables(engrams, &.{}, saved.cand_tables);
}

/// `side`'s fusions under `served=`: the served load's for the candidate, none for the native arm (the lossless pack's
/// ssd route); null for the other arms (both keep the load's).
pub fn armFuse(saved: Saved, side: Side) ?fusion.Fuse {
    const f = saved.served_fuse orelse return null;
    return if (side == .candidate) f else .{};
}

/// Sets `side`'s switches on `m` (the native arm: the table held, the served attention core, the native Engram
/// tables, and for `served=` no fusion).
pub fn setArm(m: *dsv41.Dsv41Model, saved: Saved, arm: Arm, side: Side) void {
    m.attn_gather = saved.gather;
    m.trunk8.held = !plant_native_on;
    if (saved.head) |h| m.head = h;
    _ = armTables(m.engrams, saved, arm, side);
    if (armFuse(saved, side)) |f| setFuse(m, f);
    if (side == .native) return;
    if (saved.head8) |h| m.head = h;
    switch (arm) {
        .pf_int8, .served => m.trunk8.held = plant_candidate_off,
        .f32attn => m.attn_gather = null,
        .engram => {},
    }
}

/// One arm's forward over `ids` on the model's own state, as the served all-rows route runs a prompt (`run`'s
/// `.all_rows` arm: a fresh state, then `extendAllResumable`): its `[L, V]` f32 logits (caller frees) and its meter.
pub fn runArm(m: *dsv41.Dsv41Model, gpa: std.mem.Allocator, saved: Saved, arm: Arm, side: Side, ids: []const u32) !struct { logits: A, meter: Meter } {
    setArm(m, saved, arm, side);
    var before = Meter.now();
    before.engram_cand = swapTables(m.engrams, &.{}, saved.cand_tables);
    before.engram_h4xl = hint4xlCount(m.engrams);
    try dsv41.reset(m, gpa);
    const out = try dsv41.extendAllResumable(m, gpa, ids);
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    return .{ .logits = out, .meter = Meter.now().since(before) };
}

/// sha256 of `a`'s f32 values in row-major order: one arm's logits, to show two runs' native arms equal.
pub fn logitsDigest(s: mlx.mlx_stream, a: A) ![32]u8 {
    if (mlx.mlx_array_dtype(a) != .float32) return error.KldLogitsNotF32;
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, a, false, s));
    try mlx.check(mlx.mlx_array_eval(c));
    const p = mlx.mlx_array_data_float32(c) orelse return error.KldNoData;
    var d: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(p[0..mlx.mlx_array_size(c)]), &d, .{});
    return d;
}

/// Per row of two arms' `[L, V]` logits: KL(p || q) over the full vocabulary in f32, and argmax agreement (1 or 0).
pub fn rowKl(gpa: std.mem.Allocator, s: mlx.mlx_stream, p: A, q: A) !struct { kl: []f32, same: []f32 } {
    var sc = dsv41.Scope.init(gpa, s);
    defer sc.deinit();
    var lp: [2]A = undefined;
    var am: [2]A = undefined;
    for ([_]A{ p, q }, &lp, &am) |a, *o, *x| {
        var lse = mlx.mlx_array_new();
        o.* = try sc.sub(a, try sc.res(mlx.mlx_logsumexp_axis(&lse, a, -1, true, sc.s), &lse));
        var r = mlx.mlx_array_new();
        x.* = try sc.res(mlx.mlx_argmax_axis(&r, a, -1, false, sc.s), &r);
    }
    const kl = try dsv41.hostF32(try sc.sum(try sc.mul(try sc.op1(mlx.mlx_exp, lp[0]), try sc.sub(lp[0], lp[1])), -1, false));
    errdefer testing.allocator.free(kl);
    const same = try dsv41.hostF32(try sc.astype(try sc.op2(mlx.mlx_equal, am[0], am[1]), .float32));
    return .{ .kl = kl, .same = same };
}

/// One window's figures.
pub const Window = struct {
    rows: usize = 0,
    kl_sum: f64 = 0,
    kl_max: f64 = 0,
    same: usize = 0,
    nonfinite: usize = 0,
    native: Meter = .{},
    cand: Meter = .{},
};

pub fn windowOf(kl: []const f32, same: []const f32) Window {
    var w: Window = .{ .rows = kl.len };
    for (kl, same) |v, a| {
        if (!std.math.isFinite(v)) {
            w.nonfinite += 1;
            continue;
        }
        w.kl_sum += v;
        w.kl_max = @max(w.kl_max, v);
        w.same += @intFromFloat(a);
    }
    return w;
}

/// The rows of the `n` largest values of `kl` (a NaN never), largest first, a tie to the lower row; at most every
/// non-NaN row (caller frees).
pub fn topRows(gpa: std.mem.Allocator, kl: []const f32, n: usize) ![]usize {
    var m: usize = 0;
    for (kl) |v| m += @intFromBool(!std.math.isNan(v));
    const idx = try gpa.alloc(usize, m);
    errdefer gpa.free(idx);
    var at: usize = 0;
    for (kl, 0..) |v, i| if (!std.math.isNan(v)) {
        idx[at] = i;
        at += 1;
    };
    const By = struct {
        fn before(k: []const f32, a: usize, b: usize) bool {
            return k[a] > k[b] or (k[a] == k[b] and a < b);
        }
    };
    std.sort.pdq(usize, idx, kl, By.before);
    return gpa.realloc(idx, @min(n, m));
}

/// One row of logits read as a distribution (f64 log-sum-exp): its argmax and that id's probability, and the
/// probability of `target` (null: none).
pub const Probe = struct { argmax: u32, p_argmax: f64, p_target: ?f64 };

pub fn probe(row: []const f32, target: ?u32) Probe {
    var best: usize = 0;
    for (row, 0..) |v, i| if (v > row[best]) {
        best = i;
    };
    const mx: f64 = row[best];
    var s: f64 = 0;
    for (row) |v| s += @exp(@as(f64, v) - mx);
    const lse = mx + @log(s);
    return .{
        .argmax = @intCast(best),
        .p_argmax = @exp(mx - lse),
        .p_target = if (target) |t| (if (t < row.len) @exp(@as(f64, row[t]) - lse) else null) else null,
    };
}

/// `DSV41_KLD_TOPROWS=N`: window `wi`'s `N` rows of largest KLD, each with its ids (decoded where `tok` is given),
/// its KLD, both arms' argmax and the target's probability. The absolute position is `(first + wi) * stride + row`.
fn printTopRows(gpa: std.mem.Allocator, s: mlx.mlx_stream, tok: ?*const tokenizer.Tokenizer, n: usize, wi: usize, first: usize, stride: usize, ids: []const u32, kl: []const f32, logits: [2]A) !void {
    const rows = try topRows(gpa, kl, n);
    defer gpa.free(rows);
    if (rows.len == 0) return;
    var sc = dsv41.Scope.init(gpa, s);
    defer sc.deinit();
    const at = try gpa.alloc(i32, rows.len);
    defer gpa.free(at);
    for (rows, at) |r, *o| o.* = @intCast(r);
    const pick = try sc.ints(at, &.{@intCast(rows.len)});
    const host0 = try dsv41.hostF32(try sc.take(logits[0], pick, 0));
    defer testing.allocator.free(host0);
    const host1 = try dsv41.hostF32(try sc.take(logits[1], pick, 0));
    defer testing.allocator.free(host1);
    const V = host0.len / rows.len;
    for (rows, 0..) |r, k| {
        // Row r's logits predict the id after it; the window's last row predicts one past the window.
        const target: ?u32 = if (r + 1 < ids.len) ids[r + 1] else null;
        const pn = probe(host0[k * V ..][0..V], target);
        const pc = probe(host1[k * V ..][0..V], target);
        var t_in: []u8 = &.{};
        var t_out: []u8 = &.{};
        defer if (tok != null) {
            std.heap.smp_allocator.free(t_in);
            std.heap.smp_allocator.free(t_out);
        };
        if (tok) |t| {
            t_in = try t.decode(std.heap.smp_allocator, ids[r .. r + 1], false);
            t_out = if (target) |x| try t.decode(std.heap.smp_allocator, &.{x}, false) else try std.heap.smp_allocator.alloc(u8, 0);
        }
        std.debug.print("[dsv41-kld] top window {d} (text window {d}) row {d} pos {d}: in {d} \"{f}\" -> target {?d} \"{f}\", KLD {d:.4}; native argmax {d} p {d:.4}, candidate argmax {d} p {d:.4}; target p native {?d:.4} candidate {?d:.4}\n", .{ wi, first + wi, r, (first + wi) * stride + r, ids[r], std.zig.fmtString(t_in), target, std.zig.fmtString(t_out), kl[r], pn.argmax, pn.p_argmax, pc.argmax, pc.p_argmax, pn.p_target, pc.p_target });
    }
}

fn skipNoNax() bool {
    return !mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable();
}

fn getenv(name: [*:0]const u8) ?[]const u8 {
    return if (std.c.getenv(name)) |v| std.mem.span(v) else null;
}

// ── the served composition ──

/// The composition a server logged for the pack (`DSV41_KLD_SERVED_LOG`: the log of one server load of the same pack
/// on a plugin build that prints the same record), read as data: its one composition line (`composition.fromLog`).
/// No log, no line or two lines fail by name.
fn servedComposition(gpa: std.mem.Allocator, io: std.Io) !comp.Composition {
    const path = getenv("DSV41_KLD_SERVED_LOG") orelse {
        std.debug.print("[dsv41-kld] FAIL: served= needs the server's log for this pack (DSV41_KLD_SERVED_LOG)\n", .{});
        return error.KldServedCompositionMissing;
    };
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 30)) catch |e| {
        std.debug.print("[dsv41-kld] FAIL: the server's log {s} does not read: {t}\n", .{ path, e });
        return error.KldServedCompositionMissing;
    };
    defer gpa.free(text);
    const c = comp.fromLog(text) catch |e| {
        std.debug.print("[dsv41-kld] FAIL: the server's log {s} holds no one composition line: {t}\n", .{ path, e });
        return error.KldServedCompositionMissing;
    };
    std.debug.print("[dsv41-kld] the server's composition ({s}): {f}\n", .{ path, c });
    return c;
}

/// `served=`'s first check, right after the load: the load's composition is the server's, field by field; each field
/// that differs is printed by name.
pub fn expectServed(server: comp.Composition, got: comp.Composition) error{KldServedComposition}!void {
    if (comp.differs(server, got).count() == 0) {
        std.debug.print("[dsv41-kld] served composition: the load's is the server's: {f}\n", .{got});
        return;
    }
    std.debug.print("[dsv41-kld] FAIL: the load's composition is not the server's\n  server: {f}\n  load:   {f}\n", .{ server, got });
    comp.printDiff(server, got, .{ "server", "load" });
    return error.KldServedComposition;
}

/// A planted lever and the record fields it must move: `HEAD8=1` the head alone; `FLASH_ATTN=0` flash attention off,
/// and its trim with it (configure turns trim off with the mode).
const Plant = struct { lever: load.Lever, fields: []const comp.Field };

fn plantOf(name: []const u8) ?Plant {
    if (std.mem.eql(u8, name, "HEAD8")) return .{ .lever = load.Lever.of(.HEAD8, "1"), .fields = &.{.head} };
    if (std.mem.eql(u8, name, "FLASH_ATTN")) return .{ .lever = load.Lever.of(.FLASH_ATTN, "0"), .fields = &.{ .flash, .trim } };
    return null;
}

test "dsv41 kld served: a planted lever in the arm (DS41_HINT8_HEAD8=1, or DS41_HINT8_FLASH_ATTN=0) fails the served composition check by name on its own fields alone; a second load while one is open is refused (DSV41_KLD_PLANT)" {
    // DSV41_KLD_PLANT = the pack dir, DSV41_KLD_PLANT_LEVER = HEAD8 or FLASH_ATTN, DSV41_KLD_SERVED_LOG = a server's log
    // for the pack (`servedComposition`).
    const dir = getenv("DSV41_KLD_PLANT") orelse return error.SkipZigTest;
    const which = getenv("DSV41_KLD_PLANT_LEVER") orelse return error.KldPlantNoLever;
    const plant = plantOf(which) orelse return error.KldPlantUnknownLever;
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const server = try servedComposition(gpa, io);
    const levers = [_]load.Lever{plant.lever};
    const ld = try load.open(io, gpa, dir, .{ .levers = &levers });
    defer ld.close();
    const got = ld.composition();
    try testing.expectError(error.KldServedComposition, expectServed(server, got));
    const d = comp.differs(server, got);
    try testing.expectEqual(plant.fields.len, d.count());
    for (plant.fields) |f| try testing.expect(d.contains(f));
    try testing.expectError(error.Dsv41SecondLiveLoad, load.open(io, gpa, dir, .{}));
}


// ── the real pack ──

test "dsv41 kld: a lossy arm's next-token distributions against native lossless, on the served load and route (DSV41_KLD)" {
    // DSV41_KLD = the pack dir, DSV41_KLD_WINDOWS = the windows file, DSV41_KLD_ARM = the candidate, DSV41_KLD_TSV = the
    // per-window values' file (optional).
    // DSV41_KLD_CAND_HEAD8=1: the candidate takes the 8-bit head (HEAD8's requantization of the pack's, made once at
    // load), the native arm the pack's bf16 head: the served default's head on the candidate side.
    // DSV41_KLD_TOPROWS = N prints each window's N rows of largest KLD; DSV41_KLD_FIRST (default 0) and DSV41_KLD_STRIDE
    // (default 8192) place the file's window k at text position (FIRST + k) * STRIDE.
    const dir = getenv("DSV41_KLD") orelse return error.SkipZigTest;
    const path = getenv("DSV41_KLD_WINDOWS") orelse return error.KldNoWindows;
    const arm = try Arm.parse(getenv("DSV41_KLD_ARM") orelse return error.KldNoArm);
    const gpa = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(256 << 20));
    defer gpa.free(raw);
    var wins = try readWindows(gpa, raw);
    defer wins.deinit(gpa);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(raw, &digest, .{});

    // Native is every lever at its lossless value: no precision, no lossy lever named in the environment. The arm sets
    // its own lever; HEAD8 is 0 in both arms. `served=` sets nothing: its load is the served one, so no variable may
    // choose a lever the pack's marker or the load decides.
    lev.refresh();
    if (lev.precision() != .lossless or lev.lossyKey() != null) {
        std.debug.print("[dsv41-kld] REFUSED: DS41_HINT8_PRECISION or a LOSSY lever is set; the native arm is every lever at its lossless value\n", .{});
        return error.KldNativeNotLossless;
    }
    const served = arm == .served;
    if (served and (lev.chosen(.PF_INT8) or lev.chosen(.HEAD8) or lev.chosen(.ENGRAM_RESIDENT) or lev.chosen(.WEIGHT_PATH))) {
        std.debug.print("[dsv41-kld] REFUSED: served= takes the served load; unset DS41_HINT8_PF_INT8, _HEAD8, _ENGRAM_RESIDENT and _WEIGHT_PATH\n", .{});
        return error.KldServedLeverSet;
    }
    // `served=`: the server's composition line for this pack (DSV41_KLD_SERVED_LOG), read before the load; with no
    // line the test fails, it never skips.
    const served_want: ?comp.Composition = if (served) try servedComposition(gpa, io) else null;
    // The pack through the plugin's own load (src/load.zig), as the server loads it. The arm's levers: none for
    // `served=`; for the other arms HEAD8=0 and PF_INT8 at the arm's level (unset but for `pf_int8=`).
    var lv_buf: [12]u8 = undefined;
    const pf_value: ?[:0]const u8 = switch (arm) {
        .pf_int8 => |lv| try std.fmt.bufPrintSentinel(&lv_buf, "{d}", .{lv}, 0),
        .f32attn, .engram, .served => null,
    };
    const arm_levers = [_]load.Lever{ load.Lever.of(.HEAD8, "0"), load.Lever.of(.PF_INT8, pf_value) };
    const ld = try load.open(io, gpa, dir, .{ .levers = if (served) &.{} else &arm_levers });
    defer ld.close();
    const m = ld.model();
    // First, before anything runs: the served arm's composition is the server's, field by field.
    if (served_want) |want| try expectServed(want, ld.composition());

    // The load, checked: the bf16 head and the lossless attention (no f16 core) always. The other arms: the Engram
    // tables on the drive, the ssd weight path (no fusion), the 1214-MX pack's. `served=`: the served composition, level
    // 5, every Engram table HINT4XL and held, the fusions `fuse.settle` chose for it.
    var held: usize = 0;
    for (m.engrams) |*e| held += @intFromBool(e.table.isHeld());
    const h4xl = hint4xlCount(m.engrams);
    std.debug.print("[dsv41-kld] load: {d} layers, {f}; flash {t}, attn_f16 {}, DSpark {d} stages\n", .{ m.n_layers, ld.composition(), flash_attn.ps().mode, m.attn_f16, m.n_mtp });
    if (m.head.s.ctx != null) return error.KldHeadNotDense;
    if (m.attn_f16) return error.KldNativeLossy;
    if (served) {
        if (m.trunk8.plan.level != pfint8.HINT8_LEVEL or !m.trunk8.plan.on()) return error.KldServedNotLevel5;
        if (m.engrams.len == 0 or held != m.engrams.len or h4xl != m.engrams.len) return error.KldServedTablesNotHint4xlHeld;
        if (!std.meta.eql(m.fuse, fusion.Fuse.wanted())) return error.KldNotTheServedPath;
    } else if (held != 0 or m.fuse.down_scale or m.fuse.mxfp8_qmm) return error.KldNotTheServedPath;
    // `engram=`: the loaded pack's tables kept, and the candidate pack's opened beside them. `served=`: the lossless
    // pack's opened beside the loaded ones, the native arm's. Closed here, after the loaded ones are back in place.
    var native_tables: []engram.Table = &.{};
    var cand_tables: []engram.Table = &.{};
    var other: []engram.Table = &.{};
    var loaded: []engram.Table = &.{};
    var opened: usize = 0;
    defer {
        for (other[0..opened]) |*t| t.close();
        gpa.free(cand_tables);
        gpa.free(native_tables);
    }
    const built = if (arm == .engram) m.engrams.len else m.trunk8.count();
    const by_epilogue = m.trunk8.epilogueCount();
    switch (arm) {
        .pf_int8 => |lv| {
            if (!m.trunk8.plan.on()) {
                std.debug.print("[dsv41-kld] REFUSED: pf_int8={d} builds no int8 trunk on this load ({s})\n", .{ lv, m.trunk8.plan.inert orelse "the plan takes no layer at this level" });
                return error.KldArmBuildsNothing;
            }
            std.debug.print("[dsv41-kld] pf_int8={d}: {d} int8 weights made at load over {d} wide layers, taken only in the candidate's passes; {d} of them from their producers' epilogues (the served route)\n", .{ lv, built, m.trunk8.plan.layers, by_epilogue });
        },
        .f32attn => if (m.attn_gather == null) return error.KldNoGather,
        .engram, .served => |odir| {
            if (m.engrams.len == 0) return error.KldNoEngram;
            native_tables = try gpa.alloc(engram.Table, m.engrams.len);
            cand_tables = try gpa.alloc(engram.Table, m.engrams.len);
            // The other pack's tables are the candidate's for `engram=`, the native arm's for `served=`.
            other = if (served) native_tables else cand_tables;
            loaded = if (served) cand_tables else native_tables;
            for (loaded, m.engrams) |*t, *e| t.* = e.table;
            for (other, m.engrams, 0..) |*t, *e, k| {
                t.* = try engram.Table.open(gpa, odir, k, e.layer, m.cfg.dsv41_engram_rows[k], m.cfg.dsv41_engram_head_dim);
                opened += 1;
                t.openCodes();
                std.debug.print("[dsv41-kld] engram layer {d}: native table {t} ({d} bits{s}), candidate table {t} ({d} bits{s}), {d} rows; {s} from {s}\n", .{ e.layer, native_tables[k].mode, native_tables[k].bits, if (native_tables[k].hint4xl) ", HINT4XL" else "", cand_tables[k].mode, cand_tables[k].bits, if (cand_tables[k].hint4xl) ", HINT4XL" else "", t.rows, if (served) "native" else "candidate", odir });
                if (t.mode == e.table.mode and t.bits == e.table.bits and t.hint4xl == e.table.hint4xl) return error.KldEngramSameFormat;
                if (served and t.hint4xl) return error.KldServedNativeTableHint4xl;
            }
            if (served) std.debug.print("[dsv41-kld] served={s}: level {d}, {d} int8 weights over {d} wide layers ({d} from their producers' epilogues), the bf16 head, {d} HINT4XL Engram tables held, fusions down_scale={} mxfp8_qmm={}; the native arm: the table held, the lossless pack's tables, no fusion\n", .{ odir, m.trunk8.plan.level, built, m.trunk8.plan.layers, by_epilogue, h4xl, m.fuse.down_scale, m.fuse.mxfp8_qmm });
        },
    }
    const cand_head8 = if (getenv("DSV41_KLD_CAND_HEAD8")) |v| v.len > 0 and v[0] != '0' else false;
    if (served and cand_head8) return error.KldServedHeadSet;
    const saved: Saved = .{ .gather = m.attn_gather, .head = m.head, .head8 = if (cand_head8) try dsv41.quantizedLin(m, m.head, 8, 64) else null, .native_tables = native_tables, .cand_tables = cand_tables, .served_fuse = if (served) m.fuse else null };
    // The loaded pack's tables and the load's fusions back in place before the other pack's tables close.
    defer {
        setArm(m, saved, arm, .native);
        _ = swapTables(m.engrams, loaded, &.{});
        if (saved.served_fuse) |f| setFuse(m, f);
    }
    const want: Want = .{ .built = built, .by_epilogue = by_epilogue, .head8 = cand_head8, .tables = if (served) m.engrams.len else 0 };
    const top_n = if (getenv("DSV41_KLD_TOPROWS")) |v| try std.fmt.parseInt(usize, v, 10) else 0;
    const first = if (getenv("DSV41_KLD_FIRST")) |v| try std.fmt.parseInt(usize, v, 10) else 0;
    const stride = if (getenv("DSV41_KLD_STRIDE")) |v| try std.fmt.parseInt(usize, v, 10) else 8192;
    var tok: ?tokenizer.Tokenizer = if (top_n > 0) try tokenizer.loadTokenizerAny(io, std.heap.smp_allocator, dir) else null;
    defer if (tok) |*t| t.deinit();

    std.debug.print("[dsv41-kld] native: DS41_HINT8_PRECISION lossless, every lever at its lossless value, the bf16 head; candidate: {f}{s}; windows {s} sha256 {s}: {d} windows, {d} rows\n", .{ arm, if (cand_head8) "+head8 (the 8-bit head, HEAD8's requantization)" else "", path, &std.fmt.bytesToHex(digest, .lower), wins.ids.len, wins.rows() });

    var tsv: std.Io.Writer.Allocating = .init(gpa);
    defer tsv.deinit();
    try tsv.writer.writeAll("window\trows\tkl_sum\tkl_mean\tkl_max\ttop1_same\tnative_int8\tnative_f16\tcand_int8\tcand_f16\tcand_f32\tnative_epi_rows\tcand_ready\tcand_stray\tcand_epi_rows\tnative_head_dense\tnative_head_q\tcand_head_dense\tcand_head_q\tcand_engram\tnative_h4xl\tcand_h4xl\n");
    var tot: Window = .{};
    for (wins.ids, 0..) |ids, wi| {
        var logits: [2]A = .{ .{ .ctx = null }, .{ .ctx = null } };
        defer for (logits) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        var meters: [2]Meter = undefined;
        for ([_]Side{ .native, .candidate }, &logits, &meters) |side, *o, *mt| {
            const r = try runArm(m, gpa, saved, arm, side, ids);
            o.* = r.logits;
            mt.* = r.meter;
            _ = mlx.mlx_clear_cache();
        }
        const nd = try logitsDigest(m.s, logits[0]);
        std.debug.print("[dsv41-kld] window {d}: native logits sha256 {s}\n", .{ wi, &std.fmt.bytesToHex(nd, .lower) });
        const rk = try rowKl(gpa, m.s, logits[0], logits[1]);
        defer testing.allocator.free(rk.kl);
        defer testing.allocator.free(rk.same);
        if (top_n > 0) try printTopRows(gpa, m.s, if (tok) |*t| t else null, top_n, wi, first, stride, ids, rk.kl, logits);
        var win = windowOf(rk.kl, rk.same);
        win.native = meters[0];
        win.cand = meters[1];
        const n: f64 = @floatFromInt(win.rows);
        std.debug.print("[dsv41-kld] window {d}: {d} rows, mean KLD {d:.6}, max {d:.4}, top-1 {d:.3}%, engaged native int8 {d} f16 {d} | candidate int8 {d} f16 {d} f32 {d} (flash native {d} candidate {d}); route: native epilogue rows {d} | candidate from codes {d}, stray passes {d}, epilogue rows {d}; head native dense {d} 8-bit {d} | candidate dense {d} 8-bit {d}; Engram candidate tables {d}, HINT4XL native {d} | candidate {d}\n", .{ wi, win.rows, win.kl_sum / n, win.kl_max, 100.0 * @as(f64, @floatFromInt(win.same)) / n, win.native.int8, win.native.f16, win.cand.int8, win.cand.f16, win.cand.f32, win.native.flash, win.cand.flash, win.native.epi_rows, win.cand.ready, win.cand.stray, win.cand.epi_rows, win.native.head_dense, win.native.head_q, win.cand.head_dense, win.cand.head_q, win.cand.engram_cand, win.native.engram_h4xl, win.cand.engram_h4xl });
        try tsv.writer.print("{d}\t{d}\t{d:.9}\t{d:.9}\t{d:.6}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d}\n", .{ wi, win.rows, win.kl_sum, win.kl_sum / n, win.kl_max, win.same, win.native.int8, win.native.f16, win.cand.int8, win.cand.f16, win.cand.f32, win.native.epi_rows, win.cand.ready, win.cand.stray, win.cand.epi_rows, win.native.head_dense, win.native.head_q, win.cand.head_dense, win.cand.head_q, win.cand.engram_cand, win.native.engram_h4xl, win.cand.engram_h4xl });
        check(arm, want, win.native, win.cand) catch |e| {
            std.debug.print("[dsv41-kld] FAIL window {d}: {t} ({d} int8 weights built, {d} by epilogue, {d} Engram tables wanted HINT4XL)\n", .{ wi, e, built, by_epilogue, want.tables });
            return e;
        };
        if (win.nonfinite != 0) {
            std.debug.print("[dsv41-kld] FAIL window {d}: {d} rows with a non-finite KLD\n", .{ wi, win.nonfinite });
            return error.KldNonFinite;
        }
        tot.rows += win.rows;
        tot.kl_sum += win.kl_sum;
        tot.kl_max = @max(tot.kl_max, win.kl_max);
        tot.same += win.same;
    }
    if (getenv("DSV41_KLD_TSV")) |out| try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out, .data = tsv.written() });
    const rows: f64 = @floatFromInt(tot.rows);
    std.debug.print("[dsv41-kld] total {f} vs native: {d} windows, {d} rows, mean KLD {d:.6}, max {d:.4}, top-1 agreement {d:.3}%\n", .{ arm, wins.ids.len, tot.rows, tot.kl_sum / rows, tot.kl_max, 100.0 * @as(f64, @floatFromInt(tot.same)) / rows });
}

test "dsv41 kld windows: a text tokenized by mlx-serve's tokenizer, cut into windows (DSV41_KLD_TEXT)" {
    // DSV41_KLD_TEXT = the text, DSV41_KLD_TOKENIZER = the pack dir its tokenizer is read from, DSV41_KLD_WINDOWS_OUT =
    // the windows file written, DSV41_KLD_N_CTX = the window (default 8192).
    const text_path = getenv("DSV41_KLD_TEXT") orelse return error.SkipZigTest;
    const tok_dir = getenv("DSV41_KLD_TOKENIZER") orelse return error.KldNoTokenizer;
    const out = getenv("DSV41_KLD_WINDOWS_OUT") orelse return error.KldNoWindowsOut;
    const n_ctx = if (getenv("DSV41_KLD_N_CTX")) |v| try std.fmt.parseInt(usize, v, 10) else 8192;
    const a = std.heap.smp_allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, text_path, a, .limited(256 << 20));
    defer a.free(raw);
    const text = try readAsText(a, raw);
    defer a.free(text);
    var tok = try tokenizer.loadTokenizerAny(io, a, tok_dir);
    defer tok.deinit();
    const ids = try tok.encode(a, text);
    defer a.free(ids);
    const file = try windowsOf(a, ids, n_ctx);
    defer a.free(file);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out, .data = file });
    var d_text: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(raw, &d_text, .{});
    var d_ids: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(ids), &d_ids, .{});
    var d_file: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(file, &d_file, .{});
    std.debug.print("[dsv41-kld] text {s} sha256 {s}: {d} bytes, {d} after Python's universal newlines; {d} tokens (stream u32 LE sha256 {s}); {d} windows of {d} ids -> {s} sha256 {s}\n", .{ text_path, &std.fmt.bytesToHex(d_text, .lower), raw.len, text.len, ids.len, &std.fmt.bytesToHex(d_ids, .lower), ids.len / n_ctx, n_ctx - 1, out, &std.fmt.bytesToHex(d_file, .lower) });
}

// ── tests (pure) ──

/// `words` little-endian in `buf`, the bytes written.
fn le(buf: []u8, words: []const u32) []u8 {
    for (words, 0..) |x, i| std.mem.writeInt(u32, buf[4 * i ..][0..4], x, .little);
    return buf[0 .. 4 * words.len];
}

test "dsv41 kld windows: the reader takes a well-formed file and refuses an empty file, no window, an empty window, a truncated length or ids, and trailing bytes" {
    const gpa = testing.allocator;
    var b: [64]u8 = undefined;
    {
        var w = try readWindows(gpa, le(&b, &.{ 2, 3, 7, 8, 9, 1, 5 }));
        defer w.deinit(gpa);
        try testing.expectEqual(@as(usize, 2), w.ids.len);
        try testing.expectEqualSlices(u32, &.{ 7, 8, 9 }, w.ids[0]);
        try testing.expectEqualSlices(u32, &.{5}, w.ids[1]);
        try testing.expectEqual(@as(usize, 4), w.rows());
    }
    try testing.expectError(error.KldWindowsEmpty, readWindows(gpa, ""));
    try testing.expectError(error.KldWindowsEmpty, readWindows(gpa, "\x01\x00\x00"));
    try testing.expectError(error.KldWindowsEmpty, readWindows(gpa, le(&b, &.{0})));
    try testing.expectError(error.KldWindowEmpty, readWindows(gpa, le(&b, &.{ 1, 0 })));
    // The count says two windows; the file holds one.
    try testing.expectError(error.KldWindowsTruncated, readWindows(gpa, le(&b, &.{ 2, 1, 5 })));
    // A length cut short.
    try testing.expectError(error.KldWindowsTruncated, readWindows(gpa, le(&b, &.{ 2, 1, 5, 9 })[0 .. 12 + 2]));
    // Ids cut short, by a word and by a byte.
    try testing.expectError(error.KldWindowsTruncated, readWindows(gpa, le(&b, &.{ 1, 3, 7, 8 })));
    try testing.expectError(error.KldWindowsTruncated, readWindows(gpa, le(&b, &.{ 1, 3, 7, 8, 9 })[0..19]));
    // A length past what a 4-byte id count can hold in the file.
    try testing.expectError(error.KldWindowsTruncated, readWindows(gpa, le(&b, &.{ 1, 0xffff_ffff, 7 })));
    try testing.expectError(error.KldWindowsTrailing, readWindows(gpa, le(&b, &.{ 1, 1, 5, 6 })));
    try testing.expectError(error.KldWindowsTrailing, readWindows(gpa, le(&b, &.{ 1, 1, 5, 0 })[0..13]));
}

test "dsv41 kld windows: one stream cut into n_ctx windows of n_ctx - 1 ids, the tail dropped; a stream shorter than one window is refused; the reader reads it back" {
    const gpa = testing.allocator;
    var b: [64]u8 = undefined;
    var s: [11]u32 = undefined;
    for (&s, 0..) |*t, i| t.* = @intCast(100 + i);
    const f = try windowsOf(gpa, &s, 4);
    defer gpa.free(f);
    try testing.expectEqualSlices(u8, le(&b, &.{ 2, 3, 100, 101, 102, 3, 104, 105, 106 }), f);
    var w = try readWindows(gpa, f);
    defer w.deinit(gpa);
    try testing.expectEqualSlices(u32, s[4..7], w.ids[1]);
    // Exactly one window, and one id short of it.
    const one = try windowsOf(gpa, s[0..4], 4);
    defer gpa.free(one);
    try testing.expectEqualSlices(u8, le(&b, &.{ 1, 3, 100, 101, 102 }), one);
    try testing.expectError(error.KldTextShort, windowsOf(gpa, s[0..3], 4));
    try testing.expectError(error.KldTextShort, windowsOf(gpa, &.{}, 4));
    try testing.expectError(error.KldWindowsContext, windowsOf(gpa, &s, 1));
}

test "dsv41 kld windows: the text reads as Python's text mode reads it (CR LF and a lone CR are a newline)" {
    const gpa = testing.allocator;
    for ([_][2][]const u8{ .{ "a\r\nb", "a\nb" }, .{ "a\rb", "a\nb" }, .{ "a\r\r\nb", "a\n\nb" }, .{ "\r", "\n" }, .{ "ab\r\n", "ab\n" }, .{ "a\n\rb", "a\n\nb" }, .{ "", "" }, .{ "plain", "plain" } }) |c| {
        const got = try readAsText(gpa, c[0]);
        defer gpa.free(got);
        try testing.expectEqualStrings(c[1], got);
    }
}

test "dsv41 kld arm: pf_int8=<level> and f32attn parse; anything else is refused by name" {
    try testing.expectEqual(Arm{ .pf_int8 = 4 }, try Arm.parse("pf_int8=4"));
    try testing.expectEqual(Arm{ .pf_int8 = 3 }, try Arm.parse(" pf_int8=3 "));
    // A later level parses; its load decides whether it builds anything.
    try testing.expectEqual(Arm{ .pf_int8 = 5 }, try Arm.parse("pf_int8=5"));
    try testing.expectEqual(@as(Arm, .f32attn), try Arm.parse("f32attn"));
    for ([_][]const u8{ "", "pf_int8=", "pf_int8=0", "pf_int8=x", "pf_int8=-1", "PF_INT8=4", "lossy", "f32" }) |s|
        try testing.expectError(error.KldArmUnknown, Arm.parse(s));
}

test "dsv41 kld engagement: a window fails when the native arm ran a lossy lever or wrote codes, when the candidate's lever did not engage or missed a built weight, when level 5 left the served route, and when the candidate ran another lossy lever" {
    const p4: Arm = .{ .pf_int8 = 4 };
    try check(p4, .{ .built = 100 }, .{ .flash = 40 }, .{ .int8 = 100, .flash = 40 });
    try check(p4, .{ .built = 100 }, .{}, .{ .int8 = 140 });
    try testing.expectError(error.KldNativeLossy, check(p4, .{ .built = 100 }, .{ .int8 = 1 }, .{ .int8 = 100 }));
    try testing.expectError(error.KldNativeLossy, check(p4, .{ .built = 100 }, .{ .f16 = 1 }, .{ .int8 = 100 }));
    try testing.expectError(error.KldCandidateNotEngaged, check(p4, .{ .built = 100 }, .{}, .{}));
    try testing.expectError(error.KldCandidateNotEngaged, check(p4, .{ .built = 100 }, .{}, .{ .int8 = 99 }));
    try testing.expectError(error.KldCandidateNotEngaged, check(p4, .{}, .{}, .{}));
    try testing.expectError(error.KldCandidateOtherLossy, check(p4, .{ .built = 100 }, .{}, .{ .int8 = 100, .f16 = 1 }));
    try check(.f32attn, .{}, .{ .flash = 40 }, .{ .f32 = 40 });
    try testing.expectError(error.KldCandidateNotEngaged, check(.f32attn, .{}, .{}, .{ .flash = 40 }));
    try testing.expectError(error.KldCandidateOtherLossy, check(.f32attn, .{}, .{}, .{ .f32 = 40, .int8 = 1 }));
    try testing.expectError(error.KldCandidateOtherLossy, check(.f32attn, .{}, .{}, .{ .f32 = 40, .epi_rows = 1 }));
    // Level 5, the served route: 100 weights built, 80 of them by epilogue.
    const p5: Arm = .{ .pf_int8 = 5 };
    try check(p5, .{ .built = 100, .by_epilogue = 80 }, .{}, .{ .int8 = 100, .ready = 80, .epi_rows = 8191 });
    try testing.expectError(error.KldNativeLossy, check(p5, .{ .built = 100, .by_epilogue = 80 }, .{ .epi_rows = 1 }, .{ .int8 = 100, .ready = 80 }));
    try testing.expectError(error.KldCandidateOffRoute, check(p5, .{ .built = 100, .by_epilogue = 80 }, .{}, .{ .int8 = 100, .ready = 80, .stray = 1 }));
    try testing.expectError(error.KldCandidateOffRoute, check(p5, .{ .built = 100, .by_epilogue = 80 }, .{}, .{ .int8 = 100, .ready = 79 }));
    try testing.expectError(error.KldCandidateNotEngaged, check(p5, .{ .built = 100, .by_epilogue = 80 }, .{}, .{ .int8 = 99, .ready = 80 }));
    // The head: the native arm's is the pack's dense one; the candidate's the 8-bit one alone where asked, else never.
    const h8: Want = .{ .built = 100, .by_epilogue = 80, .head8 = true };
    try check(p5, h8, .{ .head_dense = 1 }, .{ .int8 = 100, .ready = 80, .head_q = 1 });
    try testing.expectError(error.KldCandidateHeadNot8, check(p5, h8, .{ .head_dense = 1 }, .{ .int8 = 100, .ready = 80, .head_dense = 1 }));
    try testing.expectError(error.KldCandidateHeadNot8, check(p5, h8, .{ .head_dense = 1 }, .{ .int8 = 100, .ready = 80, .head_q = 1, .head_dense = 1 }));
    try testing.expectError(error.KldNativeLossy, check(p5, h8, .{ .head_q = 1 }, .{ .int8 = 100, .ready = 80, .head_q = 1 }));
    try testing.expectError(error.KldCandidateOtherLossy, check(p5, .{ .built = 100, .by_epilogue = 80 }, .{}, .{ .int8 = 100, .ready = 80, .head_q = 1 }));
}


test "dsv41 kld arm: engram=<dir> parses with its dir; an empty dir is refused" {
    const a = try Arm.parse("engram=/models/DeepSeek-V4.1-Flash-1214-MX4");
    try testing.expectEqualStrings("/models/DeepSeek-V4.1-Flash-1214-MX4", a.engram);
    try testing.expectError(error.KldArmUnknown, Arm.parse("engram="));
    try testing.expectError(error.KldArmUnknown, Arm.parse("engram"));
}

fn fakeTable(fd: c_int, mode: @FieldType(engram.Table, "mode"), bits: u32) engram.Table {
    return .{ .fd = fd, .rows = 4, .head_dim = 64, .mode = mode, .bits = bits, .group_size = 32, .w_off = 0, .w_stride = 0, .wlen = 0, .s_off = 0, .s_stride = 0, .slen = 0 };
}

test "dsv41 kld engram arm: the swap puts the candidate's tables in every layer and the native ones back; the count sees which are in place" {
    const native = [_]engram.Table{ fakeTable(10, .mxfp8, 8), fakeTable(11, .mxfp8, 8) };
    const cand = [_]engram.Table{ fakeTable(20, .mxfp4, 4), fakeTable(21, .mxfp4, 4) };
    var layers = [_]dsv41.EngramLayer{
        .{ .layer = 1, .wkv = undefined, .qk = .{ .ctx = null }, .table = native[0] },
        .{ .layer = 14, .wkv = undefined, .qk = .{ .ctx = null }, .table = native[1] },
    };
    // The other arms pass no tables: nothing moves, nothing counts.
    try testing.expectEqual(@as(usize, 0), swapTables(&layers, &.{}, &.{}));
    try testing.expectEqual(@as(c_int, 10), layers[0].table.fd);
    try testing.expectEqual(@as(usize, 2), swapTables(&layers, &cand, &cand));
    try testing.expectEqual(@as(c_int, 20), layers[0].table.fd);
    try testing.expectEqual(@as(c_int, 21), layers[1].table.fd);
    try testing.expectEqual(@as(u32, 4), layers[1].table.bits);
    try testing.expectEqual(@as(usize, 2), swapTables(&layers, &.{}, &cand));
    try testing.expectEqual(@as(usize, 0), swapTables(&layers, &native, &cand));
    try testing.expectEqual(@as(c_int, 10), layers[0].table.fd);
    try testing.expectEqual(@as(c_int, 11), layers[1].table.fd);
    // One layer left on the native table counts one, not two.
    layers[1].table = cand[1];
    try testing.expectEqual(@as(usize, 1), swapTables(&layers, &.{}, &cand));
}

test "dsv41 kld engagement: the engram arm fails when a native pass read a candidate table, when a candidate pass missed a layer's, and when it ran a lossy lever" {
    const e: Arm = .{ .engram = "/x" };
    try check(e, .{ .built = 2 }, .{ .flash = 40 }, .{ .flash = 40, .engram_cand = 2 });
    try testing.expectError(error.KldNativeLossy, check(e, .{ .built = 2 }, .{ .engram_cand = 1 }, .{ .engram_cand = 2 }));
    try testing.expectError(error.KldCandidateNotEngaged, check(e, .{ .built = 2 }, .{}, .{ .engram_cand = 1 }));
    try testing.expectError(error.KldCandidateNotEngaged, check(e, .{ .built = 2 }, .{}, .{}));
    try testing.expectError(error.KldCandidateNotEngaged, check(e, .{ .built = 0 }, .{}, .{}));
    try testing.expectError(error.KldCandidateOtherLossy, check(e, .{ .built = 2 }, .{}, .{ .engram_cand = 2, .int8 = 1 }));
    try testing.expectError(error.KldCandidateOtherLossy, check(e, .{ .built = 2 }, .{}, .{ .engram_cand = 2, .f16 = 1 }));
    // The other arms never read a candidate table.
    try testing.expectError(error.KldCandidateOtherLossy, check(.f32attn, .{}, .{}, .{ .f32 = 40, .engram_cand = 1 }));
    try testing.expectError(error.KldCandidateOtherLossy, check(.{ .pf_int8 = 4 }, .{ .built = 100 }, .{}, .{ .int8 = 100, .engram_cand = 1 }));
}

test "dsv41 kld arm: served=<dir> parses with its dir; an empty dir is refused" {
    const a = try Arm.parse("served=/models/DeepSeek-V4.1-Flash-1214-MX");
    try testing.expectEqualStrings("/models/DeepSeek-V4.1-Flash-1214-MX", a.served);
    try testing.expectError(error.KldArmUnknown, Arm.parse("served="));
    try testing.expectError(error.KldArmUnknown, Arm.parse("served"));
}

fn h4xlTable(fd: c_int) engram.Table {
    var t = fakeTable(fd, .gguf, 4);
    t.hint4xl = true;
    return t;
}

test "dsv41 kld served arm: the native pass reads the lossless pack's tables and no fusion, the candidate the loaded HINT4XL tables and the load's fusions; the meter counts both" {
    const lossless = [_]engram.Table{ fakeTable(10, .mxfp8, 8), fakeTable(11, .mxfp8, 8) };
    const loaded = [_]engram.Table{ h4xlTable(20), h4xlTable(21) };
    var layers = [_]dsv41.EngramLayer{
        .{ .layer = 1, .wkv = undefined, .qk = .{ .ctx = null }, .table = loaded[0] },
        .{ .layer = 14, .wkv = undefined, .qk = .{ .ctx = null }, .table = loaded[1] },
    };
    const f: fusion.Fuse = .{ .down_scale = true, .mxfp8_qmm = true };
    const saved: Saved = .{ .gather = null, .native_tables = &lossless, .cand_tables = &loaded, .served_fuse = f };
    const arm: Arm = .{ .served = "/x" };
    try testing.expectEqual(@as(usize, 0), armTables(&layers, saved, arm, .native));
    try testing.expectEqual(@as(c_int, 10), layers[0].table.fd);
    try testing.expectEqual(@as(usize, 0), hint4xlCount(&layers));
    try testing.expectEqual(fusion.Fuse{}, armFuse(saved, .native).?);
    try testing.expectEqual(@as(usize, 2), armTables(&layers, saved, arm, .candidate));
    try testing.expectEqual(@as(c_int, 21), layers[1].table.fd);
    try testing.expectEqual(@as(usize, 2), hint4xlCount(&layers));
    try testing.expectEqual(f, armFuse(saved, .candidate).?);
    // Back to native: every lossless table in place again.
    try testing.expectEqual(@as(usize, 0), armTables(&layers, saved, arm, .native));
    try testing.expectEqual(@as(usize, 0), hint4xlCount(&layers));
    // The other arms keep the load's fusions in both passes, and pf_int8 moves no table.
    const plain: Saved = .{ .gather = null };
    try testing.expectEqual(@as(?fusion.Fuse, null), armFuse(plain, .candidate));
    try testing.expectEqual(@as(usize, 0), armTables(&layers, plain, .{ .pf_int8 = 5 }, .candidate));
    try testing.expectEqual(@as(c_int, 10), layers[0].table.fd);
}

test "dsv41 kld engagement: the served arm fails when the native pass read a HINT4XL table, when a candidate pass missed a layer's table or read one that is not HINT4XL, when it left level 5's route, and when it ran the 8-bit head" {
    const s: Arm = .{ .served = "/x" };
    const want: Want = .{ .built = 100, .by_epilogue = 80, .tables = 2 };
    const good: Meter = .{ .int8 = 100, .ready = 80, .epi_rows = 8191, .head_dense = 1, .engram_cand = 2, .engram_h4xl = 2 };
    try check(s, want, .{ .head_dense = 1 }, good);
    var c = good;
    try testing.expectError(error.KldNativeLossy, check(s, want, .{ .engram_h4xl = 1 }, good));
    try testing.expectError(error.KldNativeLossy, check(s, want, .{ .engram_cand = 1 }, good));
    c.engram_cand = 1;
    try testing.expectError(error.KldCandidateTablesNotHint4xl, check(s, want, .{}, c));
    c = good;
    c.engram_h4xl = 1;
    try testing.expectError(error.KldCandidateTablesNotHint4xl, check(s, want, .{}, c));
    c = good;
    try testing.expectError(error.KldCandidateTablesNotHint4xl, check(s, .{ .built = 100, .by_epilogue = 80 }, .{}, c));
    c.int8 = 99;
    try testing.expectError(error.KldCandidateNotEngaged, check(s, want, .{}, c));
    try testing.expectError(error.KldCandidateNotEngaged, check(s, .{ .tables = 2 }, .{}, good));
    c = good;
    c.stray = 1;
    try testing.expectError(error.KldCandidateOffRoute, check(s, want, .{}, c));
    c = good;
    c.ready = 79;
    try testing.expectError(error.KldCandidateOffRoute, check(s, want, .{}, c));
    c = good;
    c.head_q = 1;
    try testing.expectError(error.KldCandidateOtherLossy, check(s, want, .{}, c));
    c = good;
    c.f16 = 1;
    try testing.expectError(error.KldCandidateOtherLossy, check(s, want, .{}, c));
}


test "dsv41 kld top rows: N = 0 picks none; N past the rows picks every row, largest first; a tie goes to the lower row; a NaN row is never picked" {
    const gpa = testing.allocator;
    const kl = [_]f32{ 0.5, 2.0, 0.5, std.math.nan(f32), 9.0, 2.0, 0.0 };
    const none_ = try topRows(gpa, &kl, 0);
    defer gpa.free(none_);
    try testing.expectEqual(@as(usize, 0), none_.len);
    const three = try topRows(gpa, &kl, 3);
    defer gpa.free(three);
    try testing.expectEqualSlices(usize, &.{ 4, 1, 5 }, three);
    const all = try topRows(gpa, &kl, 100);
    defer gpa.free(all);
    try testing.expectEqualSlices(usize, &.{ 4, 1, 5, 0, 2, 6 }, all);
    // A tie at the cut keeps the lower row.
    const cut = try topRows(gpa, &kl, 4);
    defer gpa.free(cut);
    try testing.expectEqualSlices(usize, &.{ 4, 1, 5, 0 }, cut);
    const empty = try topRows(gpa, &.{}, 5);
    defer gpa.free(empty);
    try testing.expectEqual(@as(usize, 0), empty.len);
}

test "dsv41 kld top rows: a row's argmax and the target's probability, from its logits in f64" {
    const row = [_]f32{ 0, @log(@as(f32, 3)), 0, @log(@as(f32, 4)) };
    const p = probe(&row, 1);
    try testing.expectEqual(@as(u32, 3), p.argmax);
    try testing.expectApproxEqAbs(@as(f64, 0.4444444), p.p_argmax, 1e-6);
    try testing.expectApproxEqAbs(@as(f64, 0.3333333), p.p_target.?, 1e-6);
    try testing.expectEqual(@as(?f64, null), probe(&row, null).p_target);
    try testing.expectEqual(@as(?f64, null), probe(&row, 4).p_target);
}

// ── the arms on the release-shape fixture (GPU, NAX) ──

fn fixtureIds(n: usize, vocab: usize) ![]u32 {
    const p = try testing.allocator.alloc(u32, n);
    for (p, 0..) |*t, i| t.* = @intCast((i * 7919 + 104729 + 11) % vocab);
    return p;
}

/// One level's arms on the release-shape fixture (3 wide layers, 5 sites each): a 1,200-row pass on the served route
/// takes every int8 weight in the candidate and none in the native arm, the logits differ and the native arm repeats
/// word for word; the switch planted off (candidate) or on (native) fails the check. At level 5 the candidate takes
/// the 12 weights an epilogue serves from their producers' codes with no stray pass, the native arm's producers write
/// no codes, and the epilogues planted off (every site by the separate pass) fail the check as off the route. With
/// `head8` the candidate takes the 8-bit head and the native arm the bf16 one; the candidate planted on the bf16 head, or
/// the native arm on the 8-bit one, fails the check.
fn fixtureArms(lv: u32, head8: bool) !void {
    const gpa = testing.allocator;
    var lv_buf: [12]u8 = undefined;
    const ov = env.override(.DS41_HINT8_PF_INT8, (try std.fmt.bufPrintSentinel(&lv_buf, "{d}", .{lv}, 0)).ptr);
    defer ov.restore();
    const fx = try fixture.Fixture.initFull(gpa, 8, 1024, 11);
    defer fx.deinit();
    const m = fx.m;
    const built = m.trunk8.count();
    const by_epilogue = m.trunk8.epilogueCount();
    try testing.expectEqual(@as(usize, 15), built);
    try testing.expectEqual(@as(usize, if (lv == pfint8.HINT8_LEVEL) 12 else 0), by_epilogue);
    const ids = try fixtureIds(1200, m.vocab);
    defer gpa.free(ids);
    const arm: Arm = .{ .pf_int8 = lv };
    const saved: Saved = .{ .gather = m.attn_gather, .head = m.head, .head8 = if (head8) try dsv41.quantizedLin(m, m.head, 8, 64) else null };
    defer setArm(m, saved, arm, .native);
    const want: Want = .{ .built = built, .by_epilogue = by_epilogue, .head8 = head8 };

    const native = try runArm(m, gpa, saved, arm, .native, ids);
    defer _ = mlx.mlx_array_free(native.logits);
    const cand = try runArm(m, gpa, saved, arm, .candidate, ids);
    defer _ = mlx.mlx_array_free(cand.logits);
    const again = try runArm(m, gpa, saved, arm, .native, ids);
    defer _ = mlx.mlx_array_free(again.logits);
    std.debug.print("[dsv41-kld] fixture level {d}: native int8 {d} f16 {d} epilogue rows {d}, candidate int8 {d} f16 {d} from codes {d} stray passes {d} epilogue rows {d}, {d} weights built ({d} by epilogue)\n", .{ lv, native.meter.int8, native.meter.f16, native.meter.epi_rows, cand.meter.int8, cand.meter.f16, cand.meter.ready, cand.meter.stray, cand.meter.epi_rows, built, by_epilogue });
    try testing.expectEqual(@as(u64, 0), native.meter.int8);
    try testing.expectEqual(@as(u64, 0), native.meter.epi_rows);
    // The head: the native arm the bf16 one, the candidate the 8-bit one where asked.
    try testing.expect(native.meter.head_dense > 0 and native.meter.head_q == 0);
    if (head8) try testing.expect(cand.meter.head_q > 0 and cand.meter.head_dense == 0) else try testing.expect(cand.meter.head_q == 0);
    try testing.expect(cand.meter.int8 >= built);
    if (lv == pfint8.HINT8_LEVEL) {
        try testing.expectEqual(@as(u64, by_epilogue), cand.meter.ready);
        try testing.expectEqual(@as(u64, 0), cand.meter.stray);
        try testing.expect(cand.meter.epi_rows > 0);
    }
    try check(arm, want, native.meter, cand.meter);
    // The candidate's numbers are its own; the native arm after it is the native arm's again.
    const a = try dsv41.hostF32(native.logits);
    defer testing.allocator.free(a);
    const b = try dsv41.hostF32(cand.logits);
    defer testing.allocator.free(b);
    const c = try dsv41.hostF32(again.logits);
    defer testing.allocator.free(c);
    try testing.expect(!std.mem.eql(f32, a, b));
    try testing.expectEqualSlices(f32, a, c);
    const rk = try rowKl(gpa, m.s, native.logits, cand.logits);
    defer testing.allocator.free(rk.kl);
    defer testing.allocator.free(rk.same);
    const win = windowOf(rk.kl, rk.same);
    try testing.expectEqual(@as(usize, 1200), win.rows);
    try testing.expectEqual(@as(usize, 0), win.nonfinite);
    try testing.expect(win.kl_sum > 0);

    // Planted: the candidate's table left held; the native arm's taken.
    {
        plant_candidate_off = true;
        defer plant_candidate_off = false;
        const r = try runArm(m, gpa, saved, arm, .candidate, ids);
        defer _ = mlx.mlx_array_free(r.logits);
        try testing.expectError(error.KldCandidateNotEngaged, check(arm, want, native.meter, r.meter));
    }
    {
        plant_native_on = true;
        defer plant_native_on = false;
        const r = try runArm(m, gpa, saved, arm, .native, ids);
        defer _ = mlx.mlx_array_free(r.logits);
        try testing.expectError(error.KldNativeLossy, check(arm, want, r.meter, cand.meter));
    }
    // Planted at level 5: the producers' epilogues off, so every site takes the separate pass.
    if (lv == pfint8.HINT8_LEVEL) {
        hepi.off = true;
        defer hepi.off = false;
        const r = try runArm(m, gpa, saved, arm, .candidate, ids);
        defer _ = mlx.mlx_array_free(r.logits);
        try testing.expect(r.meter.int8 >= built);
        try testing.expectError(error.KldCandidateOffRoute, check(arm, want, native.meter, r.meter));
    }
    // Planted with the 8-bit head: the candidate left on the bf16 head; the native arm given the 8-bit one.
    if (head8) {
        const dense: Saved = .{ .gather = m.attn_gather, .head = saved.head };
        const r = try runArm(m, gpa, dense, arm, .candidate, ids);
        defer _ = mlx.mlx_array_free(r.logits);
        try testing.expectError(error.KldCandidateHeadNot8, check(arm, want, native.meter, r.meter));
        const q: Saved = .{ .gather = m.attn_gather, .head = saved.head8 };
        const n8 = try runArm(m, gpa, q, arm, .native, ids);
        defer _ = mlx.mlx_array_free(n8.logits);
        try testing.expectError(error.KldNativeLossy, check(arm, want, n8.meter, cand.meter));
    }
}

test "dsv41 kld arms: at level 4 on the release-shape fixture, a 1,200-row pass on the served route takes every int8 weight in the candidate and none in the native arm, and the logits differ; the switch planted off fails the check, as does the native arm planted on" {
    if (skipNoNax()) return error.SkipZigTest;
    try fixtureArms(4, false);
}

test "dsv41 kld arms: at level 5 (HINT8-RF) on the release-shape fixture, the candidate takes wq_a+wkv, wq_b and the shared expert from their producers' codes and wo_b by the pass, the native arm takes none and writes no codes; the switches planted fail the check, as do the epilogues planted off" {
    if (skipNoNax()) return error.SkipZigTest;
    try fixtureArms(pfint8.HINT8_LEVEL, false);
}

test "dsv41 kld arms: at level 5 with the 8-bit head (DSV41_KLD_CAND_HEAD8) on the release-shape fixture, the candidate takes the 8-bit head and the native arm the bf16 one; either head planted on the other side fails the check" {
    if (skipNoNax()) return error.SkipZigTest;
    try fixtureArms(pfint8.HINT8_LEVEL, true);
}

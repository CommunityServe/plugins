//! DeepSeek-V4.1's prompt passes (`NVFP4_DS41_PF_PASS_SIZE`) behind the engine's `abi.PassHooks`, as mlx-serve PR 1256's
//! engine planned them for its in-tree runner (`admission/prefill_chunk.zig` `dsv41PassRowsUnder`,
//! `ModelConfig.passPrefillChunk`): at load the widest whole-span pass whose working set (the plugin's own prompt bill,
//! `bill.prefillAt`) fits the share the engine sizes a chunk against, up to the context, under `NVFP4_DS41_PF_PASS_CEIL`'s
//! working-set cap; per request the prompt cut into near-equal passes no wider (`dsv41.passRows`). The engine bills each
//! pass with the same bill. The pinned width also sizes `NVFP4_DS41_PF_KEEP_WIDE`'s reserve, armed on the inference
//! thread at the first prompt pass (`armOnce`), after the load named its buffers.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const log = kit.log;
const cfg_mod = @import("ds41/config.zig");
const dsv41 = @import("ds41/deepseek_v41.zig");
const bill = @import("ds41/bill.zig");
const keep_wide = @import("ds41/prompt/keep_wide.zig");

const Config = cfg_mod.Config;

pub const hooks = abi.PassHooks{ .widest = &widest, .chunk = &chunk };

/// `PassHooks.widest`: 0 where the plan does not serve the load (`dsv41.passPlanned`: the switch off, a streamed bank).
fn widest(p: *const abi.Parsed, budget: u64, context: u64, explicit: u32, ladder: u32) callconv(.c) u32 {
    const c = cfg_mod.of(p);
    if (!dsv41.passPlanned(c)) return 0;
    const rows = rowsUnder(c, budget, dsv41.passKneeBytes(), context, explicit, ladder);
    const wide = rowsUnder(c, budget, 0, context, explicit, ladder);
    const at = billAt(c, rows);
    keep_wide.ps().rows = rows;
    keep_wide.ps().bill = at;
    const why: []const u8 = if (explicit > 0) "--prefill-chunk" else if (rows < wide) "memory-sized, under NVFP4_DS41_PF_PASS_CEIL's working-set cap" else "memory-sized";
    log.info("[prefill] DeepSeek-V4.1 passes of up to {d} rows, cut near-equal (NVFP4_DS41_PF_PASS_SIZE; {s}, bill {d} MB of {d} MB)\n", .{ rows, why, at >> 20, budget >> 20 });
    return rows;
}

/// `PassHooks.chunk`: the pinned pass `pinned` (the request's admitted width) cut near-equal over `rows`; 0 (the
/// engine's cut, its tail merge included) under the old 8192-row cap (`dsv41.PASS_MIN_ROWS`) or with the plan off.
fn chunk(p: *const abi.Parsed, rows: u64, pinned: u32) callconv(.c) u32 {
    return chunkOf(cfg_mod.of(p), rows, pinned);
}

pub fn chunkOf(c: *const Config, rows: u64, pinned: u32) u32 {
    if (pinned < dsv41.PASS_MIN_ROWS or !dsv41.passPlanned(c)) return 0;
    return @intCast(dsv41.passRows(@intCast(rows), pinned));
}

/// A prompt pass of `rows` rows' working set: the bill the engine admits it at (`prefillTransientReserve` at the pass).
pub fn billAt(c: *const Config, rows: u64) u64 {
    return bill.prefillAt(c, rows, rows);
}

/// The widest pass under the share `budget` (#1256's `dsv41PassRowsUnder`): the explicit `--prefill-chunk`; else the
/// widest whole-span width, up to `context`, whose bill fits `budget`; `ladder`, the engine's pin, where not even the old
/// 8192-row cap fits. Never past `dsv41.passRowsLimit` (a pass's widest tensor indexable in 32 bits), the explicit width
/// included. `knee` (bytes of the same bill; 0 none): a memory-sized width whose bill passes it narrows to the widest
/// that fits it, never under the 8192-row floor. The explicit width and the ladder's pin are never capped.
pub fn rowsUnder(c: *const Config, budget: u64, knee: u64, context: u64, explicit: u32, ladder: u32) u32 {
    const span: u64 = dsv41.SPAN;
    const limit: u64 = dsv41.passRowsLimit(c);
    if (explicit > 0) return @intCast(@min(explicit, limit));
    const floor: u64 = 8192 / span;
    if (billAt(c, floor * span) > budget) return ladder;
    const hi: u64 = @max(@min(context, limit) / span, floor);
    const fit = widestSpans(c, budget, floor, hi);
    if (knee == 0 or billAt(c, fit * span) <= knee) return @intCast(fit * span);
    return @intCast(widestSpans(c, knee, floor, fit) * span);
}

/// The widest pass in `[lo_spans, hi_spans]` spans whose bill fits `budget`; `lo_spans` where none past it does. The
/// bill grows with the width.
fn widestSpans(c: *const Config, budget: u64, lo_spans: u64, hi_spans: u64) u64 {
    const span: u64 = dsv41.SPAN;
    if (billAt(c, hi_spans * span) <= budget) return hi_spans;
    var lo = lo_spans;
    var hi = hi_spans;
    while (hi - lo > 1) {
        const mid = lo + (hi - lo) / 2;
        if (billAt(c, mid * span) <= budget) lo = mid else hi = mid;
    }
    return lo;
}

/// At a prompt pass, on the inference thread: `NVFP4_DS41_PF_KEEP_WIDE`'s reserve at the pinned width (`widest`), once
/// a load (`keep_wide.pinned` decides and names the outcome; the load's `keep_wide.prepare` named the buffers).
pub fn armOnce() void {
    const s = keep_wide.ps();
    if (s.rows == 0 or s.decided) return;
    keep_wide.pinned(s.rows, s.bill);
}

// ── tests (mlx-serve PR 1256's engine/plugin/deepseek_test.zig pass-plan tests, over the plugin's own bill) ──

const testing = std.testing;
const env = @import("env.zig");
const world = @import("testing/world.zig");
const fixture = kit.sdk.fixture;

const iq3 = @embedFile("../fixtures/model-configs/deepseek_v41-iq-mlx-3.0bpw.json");

/// The release architecture's parse (the iq3 pack's config.json: DeepSeek-V4.1-Flash's shapes).
fn releaseParsed(out: *abi.Parsed) !void {
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = iq3 }} };
    const dir = mem.packDir();
    if (!cfg_mod.parse(&dir, abi.Str.of(iq3), .{}, null, true, out).isOk()) return error.TestUnexpectedResult;
}

test "dsv41 passes (prompt bill, gpu-test): the plan pins the widest whole-span pass the share bills (PF_IDX_PASS's queries included), up to the context, the explicit width over it, and the ladder's pin where not even 8192 rows fit" {
    var p: abi.Parsed = .{};
    try releaseParsed(&p);
    defer cfg_mod.freeParsed(&p);
    const c = cfg_mod.of(&p);
    const span = dsv41.SPAN;
    const was = env.override(.NVFP4_DS41_PF_PASS_SIZE, "1");
    defer was.restore();
    const was_idx = env.override(.NVFP4_DS41_PF_IDX_PASS, "1");
    defer was_idx.restore();
    const gb: u64 = 1 << 30;
    // The share bounds it on a long context: the widest whole span that fits, the next one past the cap.
    const cap: u64 = 25 * gb;
    const wide = rowsUnder(c, cap, 0, 1 << 20, 0, 8192);
    try testing.expect(wide > 8192 and wide % span == 0);
    try testing.expect(billAt(c, wide) <= cap);
    try testing.expect(billAt(c, wide + span) > cap);
    // Under the pass plan one MoE call takes every row, and the bill says so.
    env.set(.NVFP4_DS41_PF_PASS_SIZE, "0");
    const off = billAt(c, wide);
    env.set(.NVFP4_DS41_PF_PASS_SIZE, "1");
    try testing.expect(billAt(c, wide) > off);
    // PF_IDX_PASS's whole-pass index queries are billed too.
    env.set(.NVFP4_DS41_PF_IDX_PASS, "0");
    const no_idx = billAt(c, wide);
    env.set(.NVFP4_DS41_PF_IDX_PASS, "1");
    try testing.expect(billAt(c, wide) > no_idx);
    // A wider share never pins a narrower pass; the context bounds it.
    try testing.expect(rowsUnder(c, 2 * cap, 0, 1 << 20, 0, 8192) >= wide);
    try testing.expectEqual(@as(u32, 32768), rowsUnder(c, 400 * gb, 0, 32768, 0, 8192));
    // The explicit width, and the ladder's pin on a box whose share takes no 8192-row pass.
    try testing.expectEqual(@as(u32, 12000), rowsUnder(c, cap, 0, 1 << 20, 12000, 8192));
    try testing.expectEqual(@as(u32, 2048), rowsUnder(c, gb / 4, 0, 1 << 20, 0, 2048));
    // However wide the share or the flag, a pass's query heads stay indexable in 32 bits.
    try testing.expectEqual(@as(u64, 65_280), dsv41.passRowsLimit(c));
    try testing.expectEqual(@as(u32, 65_280), rowsUnder(c, 4096 * gb, 0, 1 << 20, 0, 8192));
    try testing.expectEqual(@as(u32, 65_280), rowsUnder(c, cap, 0, 1 << 20, 1 << 20, 8192));
}

test "dsv41 passes (prompt bill, gpu-test): the hooks plan nothing with the switch off, and the chunk keeps the engine's cut under the old 8192-row cap" {
    var p: abi.Parsed = .{};
    try releaseParsed(&p);
    defer cfg_mod.freeParsed(&p);
    const gb: u64 = 1 << 30;
    {
        const was = env.override(.NVFP4_DS41_PF_PASS_SIZE, "0");
        defer was.restore();
        try testing.expectEqual(@as(u32, 0), widest(&p, 25 * gb, 1 << 20, 0, 8192));
        try testing.expectEqual(@as(u32, 0), chunk(&p, 100_000, 39_680));
    }
    const was = env.override(.NVFP4_DS41_PF_PASS_SIZE, "1");
    defer was.restore();
    const rows_was = keep_wide.ps().rows;
    const bill_was = keep_wide.ps().bill;
    defer {
        keep_wide.ps().rows = rows_was;
        keep_wide.ps().bill = bill_was;
    }
    const rows = widest(&p, 25 * gb, 1 << 20, 0, 8192);
    try testing.expect(rows > 8192);
    // The reserve's width and bill are the pinned pass's, armed later on the inference thread.
    try testing.expectEqual(@as(usize, rows), keep_wide.ps().rows);
    try testing.expectEqual(billAt(cfg_mod.of(&p), rows), keep_wide.ps().bill);
    try testing.expectEqual(@as(u32, 0), chunk(&p, 100_000, 8191));
    try testing.expectEqual(@as(u32, @intCast(dsv41.passRows(100_000, rows))), chunk(&p, 100_000, rows));
}

/// One release share for PF_PASS_CEIL's test: the context, the share and the rows the plan pins under the cap, as
/// e0ea875c and 75d33cb3 pinned them on the M5 Ultra 512 GiB (39,680 rows over the memory-sized width).
const KneeCase = struct { ctx: u32, cap: u64, rows: u32 };

/// The release config's widest pass for every case under the working-set cap `knee`, and for every share from 8 to
/// 64 GiB at 1M rows of context: the memory-sized width, or `knee_rows` where that is narrower.
fn kneePlanHolds(c: *const Config, cases: []const KneeCase, knee: u64, knee_rows: u32) bool {
    var held = true;
    for (cases) |cs| held = held and rowsUnder(c, cs.cap, knee, cs.ctx, 0, 8192) == cs.rows;
    var cap: u64 = 8 << 30;
    while (cap <= 64 << 30) : (cap += 256 << 20) {
        const wide = rowsUnder(c, cap, 0, 1 << 20, 0, 8192);
        held = held and rowsUnder(c, cap, knee, 1 << 20, 0, 8192) == @min(wide, knee_rows);
    }
    return held;
}

test "dsv41 passes (prompt bill, gpu-test): PF_PASS_CEIL caps a memory-sized pass's working set at PASS_KNEE_BYTES (the bill of 39,680 rows): 128K, 256K and 512K prompts run in 4, 7 and 14 passes, a smaller share keeps its memory-sized width, a larger one stops at the cap, the explicit width is never capped; a cap 1,024 rows high fails" {
    var p: abi.Parsed = .{};
    try releaseParsed(&p);
    defer cfg_mod.freeParsed(&p);
    const c = cfg_mod.of(&p);
    const was = env.override(.NVFP4_DS41_PF_PASS_SIZE, "1");
    defer was.restore();
    const was_idx = env.override(.NVFP4_DS41_PF_IDX_PASS, "1");
    defer was_idx.restore();
    const was_int8 = env.override(.NVFP4_DS41_PF_INT8, "0");
    defer was_int8.restore();
    const gib: u64 = 1 << 30;
    const mb: u64 = 1 << 20;
    const knee = dsv41.PASS_KNEE_BYTES;
    const knee_rows: u32 = 39_680;
    // On by default: unset takes the cap, =0 none.
    {
        const unset = env.override(.NVFP4_DS41_PF_PASS_CEIL, null);
        defer unset.restore();
        try testing.expectEqual(knee, dsv41.passKneeBytes());
    }
    {
        const zero = env.override(.NVFP4_DS41_PF_PASS_CEIL, "0");
        defer zero.restore();
        try testing.expectEqual(@as(u64, 0), dsv41.passKneeBytes());
    }
    for ([_]usize{ 131_072, 262_144, 524_288 }, [_]usize{ 32_768, 37_632, 37_632 }) |rows, want| {
        try testing.expectEqual(want, dsv41.passRows(rows, knee_rows));
        try testing.expectEqual(@as(usize, 43_776), dsv41.passRows(rows, 47_616));
    }
    // A smaller share keeps its memory-sized width, under the cap.
    const small = rowsUnder(c, 16 * gib, 0, 1 << 20, 0, 8192);
    try testing.expect(small > 8192 and billAt(c, small) <= knee);
    try testing.expectEqual(small, rowsUnder(c, 16 * gib, knee, 1 << 20, 0, 8192));
    // A larger share stops at the cap: the widest whole-span pass whose bill fits it.
    for ([_]u64{ 64 * gib, 4096 * gib }) |cap| {
        const big = rowsUnder(c, cap, knee, 1 << 20, 0, 8192);
        try testing.expect(big < rowsUnder(c, cap, 0, 1 << 20, 0, 8192) and big % dsv41.SPAN == 0);
        try testing.expect(billAt(c, big) <= knee and billAt(c, big + dsv41.SPAN) > knee);
        // The explicit width is never capped.
        try testing.expectEqual(@as(u32, 47_360), rowsUnder(c, cap, knee, 1 << 20, 47_360, 8192));
    }
    // Where the knee was measured (the matrix units), the cap is the bill of its 39,680 rows, and the release shares
    // pin what the row ceiling pinned there.
    if (!world.nax()) return;
    try testing.expect(billAt(c, knee_rows) <= knee and billAt(c, knee_rows + dsv41.SPAN) > knee);
    const cases = [_]KneeCase{
        .{ .ctx = 32_768, .cap = 21_099 * mb, .rows = 32_768 },
        .{ .ctx = 1 << 18, .cap = 25_869 * mb, .rows = 39_680 },
        .{ .ctx = 1 << 20, .cap = 21_728 * mb, .rows = 39_424 },
        .{ .ctx = 1 << 20, .cap = 25_869 * mb, .rows = 39_680 },
        .{ .ctx = 1 << 20, .cap = 30 * gib, .rows = 39_680 },
    };
    try testing.expect(kneePlanHolds(c, &cases, knee, knee_rows));
    // The 16K standard test is one pass.
    try testing.expectEqual(@as(usize, 17_638), dsv41.passRows(17_638, rowsUnder(c, 21_099 * mb, knee, 32_768, 0, 8192)));
    // The plant: a cap 1,024 rows high.
    try testing.expect(!kneePlanHolds(c, &cases, billAt(c, knee_rows + 1024), knee_rows));
}

test "dsv41 passes (prompt bill, gpu-test): the chunk cuts a prompt into the fewest near-equal passes no wider than the pinned one, whole spans where that keeps the count" {
    const was = env.override(.NVFP4_DS41_PF_PASS_SIZE, "1");
    defer was.restore();
    var p: abi.Parsed = .{};
    try releaseParsed(&p);
    defer cfg_mod.freeParsed(&p);
    const c = cfg_mod.of(&p);
    const pinned: u32 = 39_680;
    for ([_]u64{ 17_638, 39_680, 39_681, 100_000, 131_072, 1 << 20 }) |rows| {
        const w = chunkOf(c, rows, pinned);
        try testing.expect(w > 0 and w <= pinned);
        const n = (rows + w - 1) / w;
        // The fewest passes that fit, and no short tail: the last pass is at least half of one.
        try testing.expectEqual((rows + pinned - 1) / pinned, n);
        try testing.expect(rows - (n - 1) * w >= w / 2);
    }
    // A prompt no wider than the pinned pass is one pass.
    try testing.expectEqual(@as(u32, 17_638), chunkOf(c, 17_638, pinned));
}

//! The prompt working set against the bill (`config.promptBytes`) at the conformance fixture's geometry and options,
//! held bytes named by segment. The fixture pack (`reference.proofConfig`, seeded weights) loaded with the served options
//! (no drafter: the fixture has none), a 256-row prompt forward at position 0, its logits the last row's, as
//! `mlx-serve plugin check` runs it. The working set is MLX's peak above the start less the KV and state the forward
//! adds, counted two ways: at the buffers' own bytes and at MLX's allocation size (what active memory holds). At the
//! served cadence (1) the layers' work overlaps on the GPU up to the depth the forward bounds (`config.prompt_inflight`):
//! how much overlaps varies with timing, so the forward runs `repeats` times and the bar holds on the largest peak. At
//! prompt cadence 0 a probe before each layer and before the head splits the peak by segment (the embedding, each
//! layer, the head), each against its priced terms.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const gt = @import("gpu_tests.zig");
const model = @import("model.zig");
const config = @import("../config.zig");
const bill_kit = @import("bill_kit.zig");

const testing = std.testing;
const alloc = bill_kit.mlxAllocBytes;

const rows: u32 = 256;
const repeats = 8;

fn active() u64 {
    var n: usize = 0;
    _ = mlx.mlx_get_active_memory(&n);
    return n;
}

fn peak() u64 {
    var n: usize = 0;
    _ = mlx.mlx_get_peak_memory(&n);
    return n;
}

fn bytes(x: mlx.mlx_array) u64 {
    if (x.ctx == null) return 0;
    return @as(u64, mlx.mlx_array_size(x)) * mlx.mlx_array_itemsize(x);
}

/// The cache's KV and state bytes: each buffer's own bytes (`raw`) and at MLX's allocation size (`held`).
fn cacheBytes(d: *const gt.Dense, n: usize) struct { raw: u64, held: u64 } {
    var raw: u64 = 0;
    var held: u64 = 0;
    for (0..n) |l| for ([_]mlx.mlx_array{ d.k[l], d.v[l], d.conv[l], d.ssm[l] }) |x| {
        raw += bytes(x);
        held += alloc(bytes(x));
    };
    return .{ .raw = raw, .held = held };
}

/// Each segment's peak above its start, at cadence 0: [0] the embedding, [1 + l] layer l, [n + 1] the head.
var seg: [config.max_layers + 2]u64 = @splat(0);
var seg_start: u64 = 0;
var seg_at: u32 = 0;

fn probe(l: u32) void {
    _ = mlx.mlx_synchronize(mlx.gpuStream());
    seg[seg_at] = peak() -| seg_start;
    seg_at = l + 1;
    _ = mlx.mlx_reset_peak_memory();
    seg_start = active();
}

const Run = struct { ws_raw: u64, ws_held: u64, kv_raw: u64, kv_held: u64 };

/// One 256-row prompt forward at position 0 on a fresh cache, as the check measures it.
fn run(p: *gt.Proof, n_layers: usize) !Run {
    var cache: gt.Dense = .{};
    defer cache.deinit();
    const toks = try p.arena.allocator().alloc(u32, rows);
    for (toks, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % 256);
    _ = mlx.mlx_synchronize(mlx.gpuStream());
    _ = mlx.mlx_clear_cache();
    const before = active();
    _ = mlx.mlx_reset_peak_memory();
    seg_start = before;
    seg_at = 0;
    const handles = [_]abi.Handle{&cache};
    const positions = [_]u32{0};
    const f: abi.Forward = .{ .mode = .prefill, .rows = rows, .tokens = .of(toks), .positions = .of(&positions), .caches = .of(&handles), .cache_ops = &gt.DenseOps.table };
    var out: abi.ForwardOut = .{};
    if (!@import("../plugin.zig").table.forward(p.model, &f, &out).isOk()) return error.ForwardRefused;
    const logits: mlx.mlx_array = .{ .ctx = out.logits.ctx };
    defer _ = mlx.mlx_array_free(logits);
    try mlx.check(mlx.mlx_array_eval(logits));
    _ = mlx.mlx_synchronize(mlx.gpuStream());
    const top = peak();
    seg[seg_at] = top -| seg_start;
    const kv = cacheBytes(&cache, n_layers);
    const total = (if (model.layer_probe != null) 0 else top -| before);
    return .{ .ws_raw = total -| kv.raw, .ws_held = total -| kv.held, .kv_raw = kv.raw, .kv_held = kv.held };
}

test "hy4f gpu: wsattr: the prompt working set at the fixture's geometry is within the bill, the KV counted at MLX's allocation size; each segment against its terms" {
    if (gt.skip()) return error.SkipZigTest;
    gt.startPass();
    const held_opts = config.options;
    defer config.options = held_opts;
    config.options = config.Options.served;
    config.options.dfly = false;
    const p = try gt.Proof.init();
    defer p.deinit();
    const m = &gt.loaded(p).m;
    const c = m.cfg;
    const n = c.num_hidden_layers;
    const sv = @import("../plugin.zig").serveOf(&c);
    const bill = config.promptBytes(&c, sv, rows, rows);
    // the served cadence (1): the whole forward, its largest peak over `repeats` runs
    var w1: Run = .{ .ws_raw = 0, .ws_held = 0, .kv_raw = 0, .kv_held = 0 };
    var smallest: u64 = std.math.maxInt(u64);
    model.pf_evals = .{};
    for (0..repeats) |_| {
        const r = try run(p, n);
        smallest = @min(smallest, r.ws_held);
        if (r.ws_held >= w1.ws_held) w1 = r;
    }
    std.debug.print("hy4f gpu: wsattr cadence 1 (depth {d}, {d} layers priced in flight; {d} depth waits over {d} forwards): largest working set {d} B with the KV at its own bytes ({d}), {d} B with it at MLX's allocation size ({d}), smallest {d} B; the bill {d} B\n", .{ config.prompt_inflight, config.layersInFlight(&c, rows), model.pf_evals.depth_waits, repeats, w1.ws_raw, w1.kv_raw, w1.ws_held, w1.kv_held, smallest, bill });
    try testing.expect(model.pf_evals.depth_waits > 0);
    // cadence 0: the whole forward, then by segment
    m.cfg.sw.cadence = 0;
    defer m.cfg.sw.cadence = c.sw.cadence;
    const w0 = try run(p, n);
    std.debug.print("hy4f gpu: wsattr cadence 0: working set {d} B (KV at its own bytes), {d} B (at MLX's allocation size)\n", .{ w0.ws_raw, w0.ws_held });
    model.layer_probe = &probe;
    defer model.layer_probe = null;
    _ = try run(p, n);
    const lt = config.layerTransient(&c, rows);
    const moe = config.moeCallBytes(&c, rows);
    std.debug.print("hy4f gpu: wsattr segment embed: peak {d} B; the bill's streams {d} B\n", .{ seg[0], config.streamsBytes(&c, rows) });
    for (0..n) |l| std.debug.print("hy4f gpu: wsattr segment layer {d} ({s}, {s}): peak {d} B; the bill's layer set {d} B (transient {d}, routed call {d})\n", .{ l, if (c.indexed[l]) "indexed" else "sliding", if (c.dense_mlp[l]) "dense" else "MoE", seg[1 + l], config.layerSet(&c, sv, rows, rows), lt, moe });
    std.debug.print("hy4f gpu: wsattr segment head: peak {d} B; the bill's head {d} B\n", .{ seg[1 + n], config.headBytes(&c, @min(rows, config.head_tail_rows)) });
    try testing.expect(w1.ws_held <= bill);
    try testing.expect(w0.ws_held <= bill);
}

// ── the check's prompt schedule on a cache that appends into reserved capacity ──

/// A cache whose K and V buffers are reserved at `reserve_rows` rows at a layer's first append and written in place
/// (MLX's slice update), as the engine's cache appends into its reservation: an append adds no copy of the rows before
/// it. One at a time (its rows are module state); the states are `gt.Dense`'s.
const reserve_rows: c_int = 3584;
var res_rows: [config.max_layers]c_int = @splat(0);

fn resDense(h: abi.Handle) *gt.Dense {
    return @ptrCast(@alignCast(h.?));
}

fn resLen(h: abi.Handle, layer: u32) callconv(.c) u64 {
    _ = h;
    return @intCast(res_rows[layer]);
}

fn resWrite(buf: *mlx.mlx_array, x: abi.Array, at: c_int, s: abi.Stream) !void {
    const xs = mlx.getShape(.{ .ctx = x.ctx });
    if (buf.ctx == null) {
        const shape = [_]c_int{ xs[0], xs[1], reserve_rows, xs[3] };
        var z = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(&z, &shape, 4, mlx.mlx_array_dtype(.{ .ctx = x.ctx }), .{ .ctx = s.ctx }));
        try mlx.check(mlx.mlx_array_eval(z));
        buf.* = z;
    }
    var r = mlx.mlx_array_new();
    const start = [_]c_int{ 0, 0, at, 0 };
    const stop = [_]c_int{ xs[0], xs[1], at + xs[2], xs[3] };
    const strides = [_]c_int{ 1, 1, 1, 1 };
    try mlx.check(mlx.mlx_slice_update(&r, buf.*, .{ .ctx = x.ctx }, &start, 4, &stop, 4, &strides, 4, .{ .ctx = s.ctx }));
    _ = mlx.mlx_array_free(buf.*);
    buf.* = r;
}

fn resView(x: mlx.mlx_array, rows_now: c_int, keep: u32, s: abi.Stream) !abi.Array {
    const sh = mlx.getShape(x);
    const from: c_int = if (keep == 0 or keep >= rows_now) 0 else rows_now - @as(c_int, @intCast(keep));
    var r = mlx.mlx_array_new();
    const start = [_]c_int{ 0, 0, from, 0 };
    const stop = [_]c_int{ sh[0], sh[1], rows_now, sh[3] };
    const strides = [_]c_int{ 1, 1, 1, 1 };
    try mlx.check(mlx.mlx_slice(&r, x, &start, 4, &stop, 4, &strides, 4, .{ .ctx = s.ctx }));
    return .{ .ctx = r.ctx };
}

fn resAppend(h: abi.Handle, layer: u32, k: abi.Array, v: abi.Array, keep: u32, s: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
    const d = resDense(h);
    const at = res_rows[layer];
    const n = mlx.getShape(.{ .ctx = k.ctx })[2];
    if (at + n > reserve_rows) return abi.Verdict.refuse(.failed, "reserved: past the reservation");
    resWrite(&d.k[layer], k, at, s) catch return abi.Verdict.refuse(.failed, "reserved: append");
    resWrite(&d.v[layer], v, at, s) catch return abi.Verdict.refuse(.failed, "reserved: append");
    res_rows[layer] = at + n;
    out.* = .{ .owned = true, .k = resView(d.k[layer], at + n, keep, s) catch return abi.Verdict.refuse(.failed, "reserved: view"), .v = resView(d.v[layer], at + n, keep, s) catch return abi.Verdict.refuse(.failed, "reserved: view") };
    return .ok;
}

fn resAppendRing(h: abi.Handle, layer: u32, k: abi.Array, v: abi.Array, keep: u32, _: u32, _: u32, s: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
    return resAppend(h, layer, k, v, keep, s, out);
}

fn resViewAll(h: abi.Handle, layer: u32, s: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
    const d = resDense(h);
    out.* = .{ .owned = true, .k = resView(d.k[layer], res_rows[layer], 0, s) catch return abi.Verdict.refuse(.failed, "reserved: view"), .v = resView(d.v[layer], res_rows[layer], 0, s) catch return abi.Verdict.refuse(.failed, "reserved: view") };
    return .ok;
}

fn reservedOps() abi.CacheOps {
    var t = gt.DenseOps.table;
    t.len = &resLen;
    t.append = &resAppend;
    t.append_ring = &resAppendRing;
    t.view = &resViewAll;
    return t;
}

/// The write inputs of a forward of `n` rows at the fixture: what each layer's cache keeps alive after an evaluated
/// write, the write's K and V rows at the served store's width (f32 for hy4f), each buffer at MLX's allocation size.
/// hy4f's `prefill_bytes` leaves it out; the measurements here add it back.
fn writeInputs(c: *const config.Config, n: u64) u64 {
    const f32_rows = bill_kit.KvStore.atShapeBits(32, c.act_dtype);
    var sum: u64 = 0;
    for (c.indexed[0..c.num_hidden_layers]) |ix|
        sum += if (ix) bill_kit.kvLayerBytes(1, c.indexedK(), c.indexedV(), n, f32_rows) else bill_kit.kvLayerBytes(1, c.slidingK(), c.slidingV(), n, f32_rows);
    return sum;
}

const Chunk = struct { ws: u64, kept: u64 };

/// One prompt chunk of `toks` at `pos` on `cache`: its working set (MLX's peak above its start less the bytes the
/// cache's buffers grew by, at MLX's allocation size) and what stays alive past it beside the cache's buffers once the
/// forward's outputs are gone (`kept`: the write inputs the engine prices, `writeInputs`).
fn chunk(p: *gt.Proof, cache: *gt.Dense, table: *const abi.CacheOps, toks: []const u32, pos: u32, n: usize) !Chunk {
    const r: u32 = @intCast(toks.len);
    _ = mlx.mlx_synchronize(mlx.gpuStream());
    _ = mlx.mlx_clear_cache();
    const before = active();
    const held0 = cacheBytes(cache, n).held;
    _ = mlx.mlx_reset_peak_memory();
    seg_start = before;
    seg_at = 0;
    const handles = [_]abi.Handle{cache};
    const positions = [_]u32{pos};
    const f: abi.Forward = .{ .mode = if (r > 1) .prefill else .decode, .rows = r, .tokens = .of(toks), .positions = .of(&positions), .caches = .of(&handles), .cache_ops = table };
    var out: abi.ForwardOut = .{};
    if (!@import("../plugin.zig").table.forward(p.model, &f, &out).isOk()) return error.ForwardRefused;
    const logits: mlx.mlx_array = .{ .ctx = out.logits.ctx };
    try mlx.check(mlx.mlx_array_eval(logits));
    _ = mlx.mlx_synchronize(mlx.gpuStream());
    const top = peak();
    seg[seg_at] = top -| seg_start;
    const grew = cacheBytes(cache, n).held -| held0;
    _ = mlx.mlx_array_free(logits);
    _ = mlx.mlx_synchronize(mlx.gpuStream());
    _ = mlx.mlx_clear_cache();
    return .{ .ws = (top -| before) -| grew, .kept = (active() -| before) -| grew };
}

/// The check's prompt chunks at the fixture (`sliding_ring` + 1,024 = 3,078 rows in 256-row chunks, the last 6), each
/// forward's working set (MLX's peak above its start less the bytes the cache's buffers grew by, at MLX's allocation
/// size) against `prefill_bytes` at its rows, the largest over `schedule_repeats` runs of the schedule at the served
/// cadence.
const schedule_rows: u32 = 3078;
const schedule_repeats = 3;

test "hy4f gpu: wsattr chunks: the check's prompt chunks on a cache that appends into its reservation stay within prefill_bytes and the engine's write inputs, what stays alive within the write inputs, the 6-row last chunk by segment" {
    if (gt.skip()) return error.SkipZigTest;
    gt.startPass();
    const held_opts = config.options;
    defer config.options = held_opts;
    config.options = config.Options.served;
    config.options.dfly = false;
    const p = try gt.Proof.init();
    defer p.deinit();
    const m = &gt.loaded(p).m;
    const c = m.cfg;
    const n = c.num_hidden_layers;
    const sv = @import("../plugin.zig").serveOf(&c);
    const table = reservedOps();
    const chunks = (schedule_rows + rows - 1) / rows;
    var worst: [32]u64 = @splat(0);
    var kept: [32]u64 = @splat(0);
    const toks = try p.arena.allocator().alloc(u32, schedule_rows);
    for (toks, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % 256);
    for (0..schedule_repeats + 1) |rep| {
        // the last pass at cadence 0 with the probe: the 6-row chunk by segment
        const probe_pass = rep == schedule_repeats;
        if (probe_pass) {
            m.cfg.sw.cadence = 0;
        }
        defer m.cfg.sw.cadence = c.sw.cadence;
        var cache: gt.Dense = .{};
        defer cache.deinit();
        res_rows = @splat(0);
        var pos: u32 = 0;
        var ci: usize = 0;
        while (pos < schedule_rows) : (ci += 1) {
            const r: u32 = @min(rows, schedule_rows - pos);
            if (probe_pass and pos + r == schedule_rows) model.layer_probe = &probe;
            defer model.layer_probe = null;
            const got = try chunk(p, &cache, &table, toks[pos..][0..r], pos, n);
            pos += r;
            if (!probe_pass) {
                worst[ci] = @max(worst[ci], got.ws);
                kept[ci] = @max(kept[ci], got.kept);
            }
        }
        if (probe_pass) {
            std.debug.print("hy4f gpu: wsattr chunks: the 6-row chunk at 3,072 by segment at cadence 0: embed {d} B", .{seg[0]});
            for (0..n) |l| std.debug.print(", layer {d} {d} B", .{ l, seg[1 + l] });
            std.debug.print(", head {d} B; the bill's layer set {d} B, streams {d} B, head {d} B\n", .{ seg[1 + n], config.layerSet(&c, sv, 6, schedule_rows), config.streamsBytes(&c, 6), config.headBytes(&c, 6) });
        }
    }
    var over: usize = 0;
    var end: u64 = 0;
    for (0..chunks) |ci| {
        const r: u64 = @min(rows, schedule_rows - end);
        end += r;
        const bill = config.promptBytes(&c, sv, end, r);
        const wi = writeInputs(&c, r);
        if (worst[ci] > bill + wi or kept[ci] > wi or ci + 1 == chunks or ci == 0) std.debug.print("hy4f gpu: wsattr chunks: chunk {d} ({d} rows, keys to {d}): largest working set {d} B; the bill {d} B and the engine's write inputs {d} B; alive past the forward beside the cache {d} B\n", .{ ci, r, end, worst[ci], bill, wi, kept[ci] });
        over += @intFromBool(worst[ci] > bill + wi) + @intFromBool(kept[ci] > wi);
    }
    try testing.expectEqual(@as(usize, 0), over);
}

// ── decode, verify and the drafter round: their working sets and what an unsynchronized step leaves alive ──

/// One decode (1 row) or verify (`toks.len` rows, every row's logits) step of `toks` at `pos` on `cache`, the way the
/// engine runs a step (no synchronize after it): its working set (MLX's peak above its start less the cache's growth,
/// at MLX's allocation size) and what stays active right after its outputs are read and freed beyond what stays once
/// the stream is synchronized (`race`: what its completion handler still holds).
fn decodeStep(p: *gt.Proof, cache: *gt.Dense, table: *const abi.CacheOps, toks: []const u32, pos: u32, n: usize) !Step {
    const r: u32 = @intCast(toks.len);
    const handles = [_]abi.Handle{cache};
    const positions = [_]u32{pos};
    const f: abi.Forward = .{ .mode = if (r > 1) .verify else .decode, .logits = if (r > 1) .all_rows else .last_row, .rows = r, .tokens = .of(toks), .positions = .of(&positions), .caches = .of(&handles), .cache_ops = table };
    const Step1 = struct {
        p: *gt.Proof,
        f: *const abi.Forward,
        fn run(x: @This()) !void {
            var out: abi.ForwardOut = .{};
            if (!@import("../plugin.zig").table.forward(x.p.model, x.f, &out).isOk()) return error.ForwardRefused;
            const logits: mlx.mlx_array = .{ .ctx = out.logits.ctx };
            try mlx.check(mlx.mlx_array_eval(logits));
            _ = mlx.mlx_array_free(logits);
        }
    };
    return measured(cache, n, Step1{ .p = p, .f = &f });
}

const Step = struct { ws: u64, race: u64 };

/// An evaluated state buffer's data address, 0 for none.
fn stateAddr(x: mlx.mlx_array) usize {
    if (x.ctx == null) return 0;
    _ = mlx.mlx_array_eval(x);
    return if (mlx.mlx_array_data_float32(x)) |d| @intFromPtr(d) else 0;
}

/// `run` measured: MLX's peak above its start less the cache's growth (`ws`), and what its completion handlers still
/// hold right after it returns beyond what stays once the stream is synchronized (`race`); each segment's peak in `seg`
/// when the probe is set.
fn measured(cache: *gt.Dense, n: usize, body: anytype) !Step {
    _ = mlx.mlx_synchronize(mlx.gpuStream());
    _ = mlx.mlx_clear_cache();
    const before = active();
    const held0 = cacheBytes(cache, n).held;
    _ = mlx.mlx_reset_peak_memory();
    seg_start = before;
    seg_at = 0;
    try body.run();
    const top = peak();
    seg[seg_at] = top -| seg_start;
    _ = mlx.mlx_clear_cache();
    const grew = cacheBytes(cache, n).held -| held0;
    const now = active() -| before -| grew;
    _ = mlx.mlx_synchronize(mlx.gpuStream());
    _ = mlx.mlx_clear_cache();
    const settled = active() -| before -| grew;
    return .{ .ws = (top -| before) -| grew, .race = now -| settled };
}

const decode_steps = 8;
const decode_runs = 3;

fn printSegments(what: []const u8, n: usize, c: *const config.Config, sv: config.Serve, rows_: u64, seq: u64) void {
    std.debug.print("hy4f gpu: wsattr decode: {s} by segment at cadence 0: embed {d} B", .{ what, seg[0] });
    for (0..n) |l| std.debug.print(", layer {d} ({s}) {d} B", .{ l, if (c.indexed[l]) "indexed" else "sliding", seg[1 + l] });
    std.debug.print(", head {d} B; the bill's layer set {d} B (transient {d}, routed call {d}), streams {d} B, head {d} B\n", .{ seg[1 + n], config.layerSet(c, sv, rows_, seq), config.layerTransient(c, rows_), config.moeCallBytes(c, rows_), config.streamsBytes(c, rows_), config.headBytes(c, rows_) });
}

test "hy4f gpu: wsattr decode: decode steps and verify windows at the served cadence stay within decodeBytes, and so does what each leaves alive (worst of 3 runs), each by segment" {
    if (gt.skip()) return error.SkipZigTest;
    gt.startPass();
    const held_opts = config.options;
    defer config.options = held_opts;
    config.options = config.Options.served;
    config.options.dfly = false;
    const p = try gt.Proof.init();
    defer p.deinit();
    const m = &gt.loaded(p).m;
    const c = m.cfg;
    const n = c.num_hidden_layers;
    const sv = @import("../plugin.zig").serveOf(&c);
    const table = reservedOps();
    const total = rows + (decode_runs * decode_steps + 4) * (1 + 6);
    const toks = try p.arena.allocator().alloc(u32, total);
    for (toks, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % 256);
    var over: usize = 0;
    for ([_]u32{ 1, 6 }) |w| {
        var cache: gt.Dense = .{};
        defer cache.deinit();
        res_rows = @splat(0);
        // the prompt, synchronized at its end as the engine does
        _ = try chunk(p, &cache, &table, toks[0..rows], 0, n);
        var pos: u32 = rows;
        // steps by segment at cadence 0, each layer evaluated: up to the first that completes a group (its keys end on
        // a multiple of the indexer's ratio), which re-pools the last groups into the kept keys' buffer
        while (true) {
            m.cfg.sw.cadence = 0;
            defer m.cfg.sw.cadence = c.sw.cadence;
            model.layer_probe = &probe;
            defer model.layer_probe = null;
            const ix0 = for (c.indexed[0..n], 0..) |ix, l| {
                if (ix) break l;
            } else 0;
            const addr0 = stateAddr(cache.ssm[ix0]);
            const ups0 = model.pooli_updates;
            const pool0 = @import("idx_sel.zig").poolf_runs;
            _ = try decodeStep(p, &cache, &table, toks[pos..][0..w], pos, n);
            const completes = (pos + w) / c.idx_ratio > pos / c.idx_ratio;
            pos += w;
            var what: [160]u8 = undefined;
            printSegments(std.fmt.bufPrint(&what, "a {d}-row step to {d} ({s}; {d} in-place updates, layer {d}'s kept keys {s})", .{ w, pos, if (completes) "completes a group" else "completes none", model.pooli_updates - ups0, ix0, if (addr0 == 0) "not yet held" else if (stateAddr(cache.ssm[ix0]) == addr0) "kept their buffer" else "moved: copied" }) catch "a step", n, &c, sv, w, pos);
            // the bill's re-pool route (`Serve.pool_kernel`) is the one the forward ran
            if (completes) {
                const launched = @import("idx_sel.zig").poolf_runs > pool0;
                std.debug.print("hy4f gpu: wsattr decode: the re-pool: the bill prices the launch {any}; the forward launched it {any}\n", .{ sv.pool_kernel, launched });
                try testing.expectEqual(sv.pool_kernel, launched);
                break;
            }
        }
        var ws: u64 = 0;
        var race: u64 = 0;
        for (0..decode_runs) |_| for (0..decode_steps) |_| {
            const got = try decodeStep(p, &cache, &table, toks[pos..][0..w], pos, n);
            if (got.ws > config.decodeBytes(&c, sv, pos + w, w)) std.debug.print("hy4f gpu: wsattr decode: {d}-row step at {d}: working set {d} B over decode_bytes {d} B\n", .{ w, pos, got.ws, config.decodeBytes(&c, sv, pos + w, w) });
            pos += w;
            ws = @max(ws, got.ws);
            race = @max(race, got.race);
        };
        const bill = config.decodeBytes(&c, sv, pos, w);
        std.debug.print("hy4f gpu: wsattr decode: {d}-row steps at the served cadence (worst of {d} runs of {d}): working set {d} B, left alive without a synchronize {d} B; decode_bytes {d} B\n", .{ w, decode_runs, decode_steps, ws, race, bill });
        over += @intFromBool(ws > bill) + @intFromBool(race > bill);
    }
    try testing.expectEqual(@as(usize, 0), over);
}

const dg = @import("dfly_gpu_tests.zig");
const round_mod = @import("round.zig");

/// One drafter round from `t1` at `pos` on `cache` on a host that settles, then the settle (the rows past the round's
/// position dropped: `res_rows`).
fn roundStep(p: *dg.Proof, cache: *gt.Dense, table: *const abi.CacheOps, t1: u32, pos: u32, n: usize, res: *round_mod.Result) !Step {
    const handles = [_]abi.Handle{cache};
    const positions = [_]u32{pos};
    const tokens = [_]u32{t1};
    const f: abi.Forward = .{ .mode = .decode, .rows = 1, .tokens = .of(&tokens), .positions = .of(&positions), .caches = .of(&handles), .cache_ops = table, .accept_cap = config.dfly_drafts, .settles_round = true };
    const Round = struct {
        p: *dg.Proof,
        f: *const abi.Forward,
        res: *round_mod.Result,
        fn run(x: @This()) !void {
            try round_mod.round(x.p.ld(), x.f, .{}, x.res);
        }
    };
    const got = try measured(cache, n, Round{ .p = p, .f = &f, .res = res });
    for (res_rows[0..n]) |*r| r.* = @min(r.*, @as(c_int, @intCast(res.round.position)));
    return got;
}

test "hy4f gpu: wsattr round: the drafter round at the served options stays within decodeBytes, and so does what it leaves alive (worst of 3 runs), by segment; again with the drafter fp16 (the turboderp repack's dtypes)" {
    if (gt.skip()) return error.SkipZigTest;
    gt.startPass();
    const held_opts = config.options;
    defer config.options = held_opts;
    config.options = config.Options.served;
    const p = try dg.Proof.initFused(true);
    defer p.deinit();
    const m = &p.ld().m;
    const c = m.cfg;
    const n = c.num_hidden_layers;
    const sv = @import("../plugin.zig").serveOf(&c);
    const table = reservedOps();
    var cache: gt.Dense = .{};
    defer cache.deinit();
    res_rows = @splat(0);
    const prompt = @import("reference.zig").proof_tokens;
    {
        const handles = [_]abi.Handle{&cache};
        const positions = [_]u32{0};
        const f: abi.Forward = .{ .mode = .prefill, .rows = prompt.len, .tokens = .of(&prompt), .positions = .of(&positions), .caches = .of(&handles), .cache_ops = &table };
        var out: abi.ForwardOut = .{};
        if (!@import("../plugin.zig").table.forward(p.model, &f, &out).isOk()) return error.ForwardRefused;
        const logits: mlx.mlx_array = .{ .ctx = out.logits.ctx };
        try mlx.check(mlx.mlx_array_eval(logits));
        _ = mlx.mlx_array_free(logits);
        _ = mlx.mlx_synchronize(mlx.gpuStream());
    }
    var pos: u32 = prompt.len;
    var t1: u32 = 72;
    var res: round_mod.Result = .{};
    {
        m.cfg.sw.cadence = 0;
        defer m.cfg.sw.cadence = c.sw.cadence;
        model.layer_probe = &probe;
        defer model.layer_probe = null;
        _ = try roundStep(p, &cache, &table, t1, pos, n, &res);
        std.debug.print("hy4f gpu: wsattr round: a round by segment at cadence 0 (the verify's layers; the draft before them in the embed segment): embed {d} B", .{seg[0]});
        for (0..n) |l| std.debug.print(", layer {d} {d} B", .{ l, seg[1 + l] });
        std.debug.print(", head {d} B\n", .{seg[1 + n]});
        pos = @intCast(res.round.position);
        t1 = res.argmax[res.round.rows - 1];
    }
    var ws: u64 = 0;
    var race: u64 = 0;
    var steps: usize = 0;
    for (0..decode_runs) |_| for (0..decode_steps) |_| {
        res = .{};
        const got = try roundStep(p, &cache, &table, t1, pos, n, &res);
        pos = @intCast(res.round.position);
        t1 = res.argmax[res.round.rows - 1];
        ws = @max(ws, got.ws);
        race = @max(race, got.race);
        steps += 1;
    };
    const bill = config.decodeBytes(&c, sv, pos, config.dfly_block);
    std.debug.print("hy4f gpu: wsattr round: {d} rounds at the served cadence (worst of {d} runs): working set {d} B, left alive without a synchronize {d} B; decode_bytes {d} B (the round's {d} B)\n", .{ steps, decode_runs, ws, race, bill, config.dflyRoundBytes(&c, sv, pos) });
    try testing.expect(ws <= bill and race <= bill);
    // The drafter at the turboderp repack's dtypes: its projections and kv_b halves fp16 (the fixture's are f32), so the
    // served dfly_gemv runs every drafter linear on the small GEMV in fp16 and kvb16 takes the fp16 halves where MLX
    // runs its NAX GEMM (TF32 on); the same bar, worst of 3 runs.
    try dg.castDrafter(p.ld().dfly.?, .float16, true);
    const sg = @import("small_gemv.zig");
    const kvb_mix = @import("kvb_mix.zig");
    const g0 = sg.launches.load(.monotonic);
    const k0 = kvb_mix.nax_dfly16_runs;
    var ws16: u64 = 0;
    var race16: u64 = 0;
    var steps16: usize = 0;
    for (0..decode_runs) |_| for (0..decode_steps) |_| {
        res = .{};
        const got = try roundStep(p, &cache, &table, t1, pos, n, &res);
        pos = @intCast(res.round.position);
        t1 = res.argmax[res.round.rows - 1];
        ws16 = @max(ws16, got.ws);
        race16 = @max(race16, got.race);
        steps16 += 1;
    };
    const bill16 = config.decodeBytes(&c, sv, pos, config.dfly_block);
    const gemvs = sg.launches.load(.monotonic) - g0;
    const kvbs = kvb_mix.nax_dfly16_runs - k0;
    std.debug.print("hy4f gpu: wsattr round f16 drafter: {d} rounds at the served cadence (worst of {d} runs): working set {d} B, left alive without a synchronize {d} B; decode_bytes {d} B (the round's {d} B); {d} small-GEMV launches, {d} fp16 kv_b GEMMs\n", .{ steps16, decode_runs, ws16, race16, bill16, config.dflyRoundBytes(&c, sv, pos), gemvs, kvbs });
    try testing.expect(c.dfly_gemv and gemvs > 0);
    try testing.expectEqual(kit.mlx_device.tf32Matmul() and c.dfly.?.kvb16, kvbs > 0);
    try testing.expect(ws16 <= bill16 and race16 <= bill16);
}

//! The DFly2 drafter's options proved at Hy4-flash's geometry in bf16: the pack's drafter shapes (config.json and
//! `dfly.safetensors`' header, 5 layers) with synthetic weights, a 120,832 x 3,072 bf16 embedding and a dense bf16 head,
//! the five target KV layers' latent caches at 17,489 tokens (f32) and each source-row selection 2,048 rows. The lean
//! load (`Dfly.lean`), the one-launch row selection (`Dfly.rows`) and the bf16 kv_b GEMM (`Dfly.kvb16`) against the
//! drafts and logits without them, word for word, and the loads' resident bytes. Then at the turboderp repack's dtypes
//! (`td_dtypes`: the embedding, the projections and kv_b fp16, the sinks and the fusion gate f32, the norms bf16): the
//! fp16 kv_b GEMM against the lean draft word for word, its load's saving against the bill's (`config.dflyHeld`), and
//! `Config.dfly_gemv` on every fp16 linear against MLX's fp16 matmuls up to near ties.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const quant_abi = kit.abi.quant;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const config = @import("../config.zig");
const bill_kit = @import("bill_kit.zig");
const model = @import("model.zig");
const kvb_mix = @import("kvb_mix.zig");
const dfly = @import("dfly.zig");
const dfly_rows = @import("dfly_rows.zig");
const gt = @import("gpu_tests.zig");

const Array = ops.Array;
const Graph = ops.Graph;
const gpa = std.heap.c_allocator;

const ctx: u32 = 17489;
var no_layers: [0]model.Layer = .{};
const header = @embedFile("testdata/dfly_header_2.25bpw.json");

/// A deterministic array of `shape` in `dt`, values `off + amp x sin(0.618 i + phase)`, evaluated, escaped from `g`.
fn fill(g: *Graph, shape: []const c_int, amp: f32, off: f32, phase: f32, dt: ops.Dtype) !mlx.mlx_array {
    var n: c_int = 1;
    for (shape) |d| n *= d;
    const x = try g.arange(0, @floatFromInt(n), 1, .float32);
    const y = try g.addScalar(try g.mulScalar(try g.sin(try g.addScalar(try g.mulScalar(x, 0.6180339), phase)), amp), off);
    const r = try g.contiguous(try g.astype(try g.reshape(y, shape), dt));
    try ops.eval(r);
    return .{ .ctx = g.escape(r).ctx };
}


/// The dtypes a fixture stores: the embedding, every matrix (the projections and kv_b), the sinks and the fusion gate;
/// every other vector (the norms) bf16.
const Dtypes = struct { embed: ops.Dtype = .bfloat16, mat: ops.Dtype = .bfloat16, sink: ops.Dtype = .bfloat16 };
/// Our packs' dtypes.
const ours: Dtypes = .{};
/// The turboderp repack's (td-port/MAP.md): embed_tokens and the drafter's EXL3 projections decoded to fp16, kv_b fp16
/// as turboderp stores it, learnable_sink_param and mtp_fusion.gate f32, the norms bf16.
const td_dtypes: Dtypes = .{ .embed = .float16, .mat = .float16, .sink = .float32 };

const Fixture = struct {
    parsed: abi.Parsed = .{},
    arrays: gt.Arrays = .empty,
    m: model.Model = undefined,
    d: *dfly.Dfly = undefined,
    cache: gt.Dense = .{},
    keep: Graph = undefined,

    fn deinit(b: *Fixture) void {
        b.d.deinit();
        b.cache.deinit();
        var it = b.arrays.valueIterator();
        while (it.next()) |x| _ = mlx.mlx_array_free(x.*);
        b.arrays.deinit(gpa);
        b.keep.deinit();
        config.freeParsed(&b.parsed);
    }
};

/// The pack's drafter config (with its `dfly.safetensors` header), its synthetic drafter loaded with `lean` (the fused
/// weights) and `kvb16` (the lean load keeps kv_b's halves as stored), the caches and the source row.
fn setup(b: *Fixture, a: std.mem.Allocator, lean: bool, kvb16: bool, dt: Dtypes) !void {
    const s = mlx.gpuStream();
    const bytes = try a.alloc(u8, 8 + header.len);
    std.mem.writeInt(u64, bytes[0..8], header.len, .little);
    @memcpy(bytes[8..], header);
    const files = [_]kit.sdk.fixture.File{ .{ .name = "config.json", .bytes = config.pack_config }, .{ .name = config.dfly_file, .bytes = bytes } };
    const mem: kit.sdk.fixture.MemDir = .{ .files = &files };
    const dir = mem.packDir();
    var o = config.options;
    o.dfly = true;
    o.dfly_lean = lean;
    o.dfly_kvb16 = kvb16;
    if (!config.parseWith(&dir, abi.Str.of(config.pack_config), .{}, null, false, o, &b.parsed).isOk()) return error.ParseRefused;
    const c = config.of(&b.parsed).*;
    const dc = c.dfly.?;
    var g = Graph.init(gpa, s);
    defer g.deinit();
    b.keep = Graph.init(gpa, s);
    const hs: c_int = @intCast(c.hidden_size);
    const vocab: c_int = @intCast(c.vocab_size);
    const embed = try fill(&g, &.{ vocab, hs }, 0.05, 0, 0.1, dt.embed);
    const head = try fill(&g, &.{ hs, vocab }, 1.0 / @sqrt(@as(f32, @floatFromInt(hs))), 0, 0.2, .bfloat16);
    try b.arrays.put(gpa, "embed", embed);
    try b.arrays.put(gpa, "head", head);
    b.m = .{ .cfg = c, .s = s, .act = .bfloat16, .embed = .{ .ctx = embed.ctx }, .hc_head = .{ .fn_t = .{}, .base = .{}, .scale = .{} }, .norm = .{}, .head = .{ .w = .{ .ctx = head.ctx } }, .layers = &no_layers };
    const want = try config.dflyTensors(a, &c, &dc);
    for (want, 0..) |w, i| {
        const name = try std.mem.concat(a, u8, &.{ config.dfly_prefix, w.name });
        const ph: f32 = @floatFromInt(i);
        const x = if (w.rank == 1) blk: {
            const sh = [_]c_int{@intCast(w.shape[0])};
            const sink = std.mem.endsWith(u8, w.name, "sink_param");
            break :blk try fill(&g, &sh, if (sink) 0.5 else 0.1, if (sink) 0 else 1, ph, if (isSinkOrGate(w.name)) dt.sink else .bfloat16);
        } else blk: {
            const sh = [_]c_int{ @intCast(w.shape[0]), @intCast(w.shape[1]) };
            const mat = if (mixed_kv_a and std.mem.endsWith(u8, w.name, "kv_a_proj_with_mqa.weight")) .bfloat16 else dt.mat;
            break :blk try fill(&g, &sh, 1.5 / @sqrt(@as(f32, @floatFromInt(w.shape[1]))), 0, ph, mat);
        };
        try b.arrays.put(gpa, name, x);
    }
    const src: quant_abi.Source = .{ .ctx = &b.arrays, .get = gt.sourceGet };
    b.d = try dfly.load(&b.m, &src);
    // the target KV layers' caches at `ctx` tokens: latent + rope keys (f32), token keys
    const lat: c_int = @intCast(c.kv_lora_rank + c.qk_rope);
    const tkd: c_int = @intCast(c.idx_head_dim);
    var sel: [config.max_dfly_layers]Array = undefined;
    for (dc.kv_layers[0..dc.layers], 0..) |l, i| {
        b.cache.k[l] = try fill(&g, &.{ 1, 1, @intCast(ctx), lat }, 1, 0, @floatFromInt(i), .float32);
        b.cache.v[l] = try fill(&g, &.{ 1, 1, @intCast(ctx), tkd }, 1, 0, @floatFromInt(i + 7), .float32);
        // 2,048 selected rows: every 8th of the first 16,384
        const j = try g.arange(0, @floatFromInt(ctx), 1, .int32);
        const pick = try g.call(mlx.mlx_logical_and, .{ try g.equal(try g.call(mlx.mlx_remainder, .{ j, try g.scalar(8, .int32) }), try g.scalar(0, .int32)), try g.less(j, try g.scalar(16384, .int32)) });
        sel[i] = try b.keep.keep(try g.reshape(pick, &.{ 1, @intCast(ctx) }));
    }
    const hidden = try b.keep.keep(try g.reshape(try g.sin(try g.arange(0, @floatFromInt(hs), 1, .float32)), &.{ 1, hs }));
    try ops.evalMany(sel[0..dc.layers]);
    try ops.eval(hidden);
    b.d.setTail(0, ctx, hidden, sel[0..dc.layers]);
}


/// Tests only: the fixture's kv_a projections stored bf16 whatever `Dtypes.mat` says (the mixed-dtype refusal's).
var mixed_kv_a = false;

/// The drafter's tensors the turboderp repack stores f32 (`Dtypes.sink`): the sinks and the fusion gate.
fn isSinkOrGate(name: []const u8) bool {
    return std.mem.endsWith(u8, name, "sink_param") or std.mem.eql(u8, name, "mtp_fusion.gate");
}

const testing = std.testing;

/// One 5-draft draft's tokens and logits on the host (in `a`).
const Words = struct { tokens: [config.dfly_drafts]u32, logits: []f32 };

fn draftWords(b: *Fixture, a: std.mem.Allocator) !Words {
    var g = Graph.init(gpa, b.m.s);
    defer g.deinit();
    const dr = try dfly.draft(b.d, &b.m, &g, &gt.DenseOps.table, &b.cache, b.d.tailFor(0), 7, ctx, config.dfly_drafts);
    const lg = try g.contiguous(dr.logits);
    try ops.evalMany(&.{ dr.tokens, lg });
    var w: Words = .{ .tokens = undefined, .logits = try a.dupe(f32, (mlx.mlx_array_data_float32(lg) orelse return error.NoData)[0..mlx.mlx_array_size(lg)]) };
    @memcpy(&w.tokens, (mlx.mlx_array_data_uint32(dr.tokens) orelse return error.NoData)[0..config.dfly_drafts]);
    return w;
}

/// The logit words of `y` that differ from `x`'s, and the largest gap.
fn compare(x: []const f32, y: []const f32) struct { differ: usize, gap: f64 } {
    var n: usize = 0;
    var gm: f64 = 0;
    for (x, y) |p, q| {
        n += @intFromBool(@as(u32, @bitCast(p)) != @as(u32, @bitCast(q)));
        gm = @max(gm, @abs(@as(f64, p) - q));
    }
    return .{ .differ = n, .gap = gm };
}

/// The drafter's own source arrays freed (the embedding and the head stay), then MLX's active bytes with its cache
/// cleared: what the load keeps resident, beside the fixture's fixed arrays.
fn residentAfterLoad(b: *Fixture) !usize {
    var names: [256][]const u8 = undefined;
    var n: usize = 0;
    var it = b.arrays.iterator();
    while (it.next()) |e| {
        if (std.mem.eql(u8, e.key_ptr.*, "embed") or std.mem.eql(u8, e.key_ptr.*, "head")) continue;
        names[n] = e.key_ptr.*;
        n += 1;
    }
    for (names[0..n]) |k| _ = mlx.mlx_array_free(b.arrays.fetchRemove(k).?.value);
    _ = mlx.mlx_clear_cache();
    var x: usize = 0;
    try mlx.check(mlx.mlx_get_active_memory(&x));
    return x;
}

// Bar, at Hy4-flash's drafter geometry in bf16 (synthetic weights, 17,489 tokens, the drafter's sparse attention on as
// served; TF32 as the run sets it): every arm's 5 drafts and their 5 x 120,832 logits word for word the draft without
// the options: the one-launch rows on the plain load; on the lean load the lean path, its separate weights (the fused
// copies' row slices) with lean off, and lean with the rows. Engaged: the rows' launches ran, and each option's planted
// fault (the trues reversed; the gate's slice one column early) moves the logits. Memory: once the drafter's source
// arrays are freed, the lean load keeps no more resident bytes than the plain load (allocator rounding aside: 2 MiB).
test "hy4f gpu: dfly at Hy4 geometry: the lean load and the one-launch rows draft the plain draft's words in bf16, and the lean load keeps the plain load's resident bytes" {
    if (gt.skip()) return error.SkipZigTest;
    // the TF32 the run set (gpu-test-tf32: on), asserted against MLX's own matmul
    try gt.expectTf32State(gt.tf32Run(), "dfly at Hy4 geometry");
    mlx.installErrorHandler();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var base: Words = undefined;
    var plain_bytes: usize = 0;
    for ([_]bool{ false, true }) |lean_load| {
        var b: Fixture = .{};
        try setup(&b, a, lean_load, false, ours);
        defer b.deinit();
        const bytes = try residentAfterLoad(&b);
        b.d.cfg.sparse = true;
        b.d.cfg.lean = false;
        b.d.cfg.rows = false;
        const Arm = struct { name: []const u8, lean: bool, rows: bool, fault: dfly.Fault = .none };
        const arms: []const Arm = if (lean_load) &.{
            .{ .name = "lean", .lean = true, .rows = false },
            .{ .name = "lean load, lean off (row slices)", .lean = false, .rows = false },
            .{ .name = "lean+rows", .lean = true, .rows = true },
            .{ .name = "lean red (gate slice shifted)", .lean = true, .rows = false, .fault = .lean_gate_shift },
        } else &.{
            .{ .name = "off", .lean = false, .rows = false },
            .{ .name = "rows", .lean = false, .rows = true },
            .{ .name = "rows red (trues reversed)", .lean = false, .rows = true, .fault = .rows_reversed },
        };
        if (lean_load) {
            std.debug.print("hy4f dfly hy4 proof: resident lean={d} plain={d} (delta {d} bytes)\n", .{ bytes, plain_bytes, @as(i64, @intCast(bytes)) - @as(i64, @intCast(plain_bytes)) });
            try testing.expect(bytes <= plain_bytes + (2 << 20));
        } else plain_bytes = bytes;
        for (arms) |arm| {
            b.d.cfg.lean = arm.lean;
            b.d.cfg.rows = arm.rows;
            b.d.fault = arm.fault;
            defer b.d.fault = .none;
            const r0 = dfly_rows.runs;
            const got = try draftWords(&b, a);
            const runs = dfly_rows.runs - r0;
            if (!lean_load and !arm.rows) {
                base = got;
                std.debug.print("hy4f dfly hy4 proof: arm=off drafts={any} words={d}\n", .{ got.tokens, got.logits.len });
                continue;
            }
            const c = compare(base.logits, got.logits);
            std.debug.print("hy4f dfly hy4 proof: arm={s} differ={d}/{d} max_gap={e} drafts={any} rows_launches={d}\n", .{ arm.name, c.differ, got.logits.len, c.gap, got.tokens, runs });
            try testing.expectEqual(arm.rows, runs > 0);
            if (arm.fault == .none) {
                try testing.expectEqual(@as(usize, 0), c.differ);
                try testing.expectEqualSlices(u32, &base.tokens, &got.tokens);
            } else try testing.expect(c.gap > 0);
        }
    }
}

// The bf16 kv_b GEMM (`Dfly.kvb16`), at Hy4-flash's drafter geometry in bf16 (synthetic weights, 17,489 tokens, the
// drafter's sparse attention and lean load on as served): the 5 drafts' 5 x 120,832 logits with it word for word the
// lean draft's on the f32 halves, the bf16 kernel's launches taken (TF32 on: MLX's f32 matmuls run its NAX GEMM; off
// they decline, asserted, and the same words come from the halves widened a call); the load with it, then the option
// off (the halves widened a call), the same words. Red: the weight's head stride one row short moves them. Memory,
// measured: the active bytes once the drafter's source arrays are freed, the lean load against the lean load with the
// option (`hy4f dfly kvb16 resident` lines); the saving is the f32 halves less their bf16 split.
test "hy4f gpu: dfly kvb16: the bf16 kv_b GEMM drafts the lean draft's words at Hy4 geometry, its load keeps fewer resident bytes; red: the head stride" {
    if (gt.skip()) return error.SkipZigTest;
    try gt.expectTf32State(gt.tf32Run(), "dfly kvb16");
    mlx.installErrorHandler();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const taken = kit.mlx_device.tf32Matmul();
    var base: Words = undefined;
    var lean_bytes: usize = 0;
    for ([_]bool{ false, true }) |kvb16_load| {
        var b: Fixture = .{};
        try setup(&b, a, true, kvb16_load, ours);
        defer b.deinit();
        const bytes = try residentAfterLoad(&b);
        b.d.cfg.sparse = true;
        b.d.cfg.lean = true;
        b.d.cfg.rows = false;
        if (!kvb16_load) {
            lean_bytes = bytes;
            b.d.cfg.kvb16 = false;
            base = try draftWords(&b, a);
            std.debug.print("hy4f dfly kvb16 proof: arm=lean (served) drafts={any} words={d}\n", .{ base.tokens, base.logits.len });
            continue;
        }
        std.debug.print("hy4f dfly kvb16 resident: lean={d} lean+kvb16={d} saved={d} bytes ({d:.1} MB)\n", .{ lean_bytes, bytes, @as(i64, @intCast(lean_bytes)) - @as(i64, @intCast(bytes)), (@as(f64, @floatFromInt(lean_bytes)) - @as(f64, @floatFromInt(bytes))) / 1e6 });
        try testing.expect(bytes < lean_bytes);
        const Arm = struct { name: []const u8, on: bool, fault: kvb_mix.Fault = .none };
        for ([_]Arm{ .{ .name = "kvb16", .on = true }, .{ .name = "kvb16 load, option off (widened a call)", .on = false }, .{ .name = "kvb16 red (head stride)", .on = true, .fault = .head_stride } }) |arm| {
            b.d.cfg.kvb16 = arm.on;
            kvb_mix.fault = arm.fault;
            defer kvb_mix.fault = .none;
            const r0 = kvb_mix.nax_bf16_runs;
            const got = try draftWords(&b, a);
            const runs = kvb_mix.nax_bf16_runs - r0;
            const c = compare(base.logits, got.logits);
            std.debug.print("hy4f dfly kvb16 proof: arm={s} differ={d}/{d} max_gap={e} drafts={any} bf16_launches={d}\n", .{ arm.name, c.differ, got.logits.len, c.gap, got.tokens, runs });
            try testing.expectEqual(arm.on and taken, runs > 0);
            if (arm.fault == .none) {
                try testing.expectEqual(@as(usize, 0), c.differ);
                try testing.expectEqualSlices(u32, &base.tokens, &got.tokens);
            } else if (taken) try testing.expect(c.gap > 0);
        }
    }
}

/// The drafter's tensors (`config.dflyTensors`) stored in `dt`, walked into a `config.Stored` as the engine's walk
/// classifies a pack's (`config.classify`, each buffer at MLX's allocation size): what the bill reads.
fn storedAt(a: std.mem.Allocator, c: *const config.Config, dt: Dtypes) !config.Stored {
    var s: config.Stored = .{};
    for (try config.dflyTensors(a, c, &c.dfly.?)) |w| {
        const elems: u64 = if (w.rank == 1) w.shape[0] else w.shape[0] * w.shape[1];
        const d: ops.Dtype = if (w.rank == 2) dt.mat else if (isSinkOrGate(w.name)) dt.sink else .bfloat16;
        const eb: u64 = if (d == .float32) 4 else 2;
        const name: []const u8 = switch (d) {
            .float32 => "F32",
            .float16 => "F16",
            else => "BF16",
        };
        config.classify(&s, c, try std.mem.concat(a, u8, &.{ config.dfly_prefix, w.name }), .{ .bytes = elems * eb, .elems = elems, .dtype = name, .held = bill_kit.mlxAllocBytes(elems * eb) });
    }
    return s;
}

/// What `c`'s drafter holds of `s` beside nothing (`config.dflyHeld`: its copies less what it frees).
fn heldBytes(c: *const config.Config, s: *const config.Stored) i64 {
    const h = config.dflyHeld(c, s);
    return @as(i64, @intCast(h.plus)) - @as(i64, @intCast(h.minus));
}

// At the turboderp repack's dtypes (`td_dtypes`; synthetic weights, 17,489 tokens, the sparse attention and the lean load
// on as served; TF32 as the run sets it). Bar: (1) the fp16 kv_b GEMM (`Dfly.kvb16` on the stored fp16 halves,
// `kvb_mix.matmulStored`) drafts the lean draft's 5 drafts and 5 x 120,832 logits word for word, its fp16 launches taken
// with TF32 on (off: declined, asserted) and no bf16 launch; the option off on that load (the halves widened a call) the
// same words; red: the head stride one row short moves them. (2) Memory: the lean load's resident bytes less the
// lean + kvb16 load's (the f32 halves against the fp16 halves) equal the bill's (`config.dflyHeld` of a walk at these
// dtypes) within 2 MiB. (3) `Config.dfly_gemv` on that load: every drafter linear on the small GEMV in fp16 (1 + 5 a
// layer + 2 a draft step launches), the drafts token for token the MLX path's up to a step where they part, a parting
// step's MLX-path margin between the two tokens within twice that step's largest logit gap (the reordered sum can only
// flip a near tie).
test "hy4f gpu: dfly at Hy4 geometry, turboderp dtypes (f16): the fp16 kv_b GEMM drafts the lean draft's words and saves the billed bytes; dfly_gemv runs every fp16 linear, its drafts agree with MLX's up to near ties; red: the head stride" {
    if (gt.skip()) return error.SkipZigTest;
    try gt.expectTf32State(gt.tf32Run(), "dfly at Hy4 geometry, turboderp dtypes");
    mlx.installErrorHandler();
    const sg = @import("small_gemv.zig");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const taken = kit.mlx_device.tf32Matmul();
    var base: Words = undefined;
    var lean_bytes: usize = 0;
    var lean_held: i64 = 0;
    for ([_]bool{ false, true }) |kvb16_load| {
        var b: Fixture = .{};
        try setup(&b, a, true, kvb16_load, td_dtypes);
        defer b.deinit();
        try testing.expectEqual(ops.Dtype.float16, ops.dtype(b.d.layers[0].qkg));
        try testing.expectEqual(ops.Dtype.float16, ops.dtype(b.d.eh));
        try testing.expectEqual(ops.Dtype.float32, ops.dtype(b.d.fgate));
        const st = try storedAt(a, &b.m.cfg, td_dtypes);
        const held = heldBytes(&b.m.cfg, &st);
        const bytes = try residentAfterLoad(&b);
        b.d.cfg.sparse = true;
        b.d.cfg.lean = true;
        b.d.cfg.rows = false;
        b.m.cfg.dfly_gemv = false;
        if (!kvb16_load) {
            lean_bytes = bytes;
            lean_held = held;
            try testing.expectEqual(ops.Dtype.float32, ops.dtype(b.d.layers[0].wk));
            b.d.cfg.kvb16 = false;
            base = try draftWords(&b, a);
            std.debug.print("hy4f dfly td proof: arm=lean (fp16 projections, f32 halves) drafts={any} words={d}\n", .{ base.tokens, base.logits.len });
            continue;
        }
        try testing.expectEqual(ops.Dtype.float16, ops.dtype(b.d.layers[0].wk));
        const saved: i64 = @as(i64, @intCast(lean_bytes)) - @as(i64, @intCast(bytes));
        const billed: i64 = lean_held - held;
        std.debug.print("hy4f dfly td resident: lean={d} lean+kvb16={d} saved={d} B, billed saving {d} B (delta {d})\n", .{ lean_bytes, bytes, saved, billed, saved - billed });
        try testing.expect(billed > 0);
        try testing.expect(@abs(saved - billed) <= 2 << 20);
        const Arm = struct { name: []const u8, on: bool, fault: kvb_mix.Fault = .none };
        for ([_]Arm{ .{ .name = "kvb16 (fp16 halves)", .on = true }, .{ .name = "kvb16 load, option off (widened a call)", .on = false }, .{ .name = "kvb16 red (head stride)", .on = true, .fault = .head_stride } }) |arm| {
            b.d.cfg.kvb16 = arm.on;
            kvb_mix.fault = arm.fault;
            defer kvb_mix.fault = .none;
            const r0 = kvb_mix.nax_dfly16_runs;
            const rb = kvb_mix.nax_bf16_runs;
            const got = try draftWords(&b, a);
            const runs = kvb_mix.nax_dfly16_runs - r0;
            const c = compare(base.logits, got.logits);
            std.debug.print("hy4f dfly td proof: arm={s} differ={d}/{d} max_gap={e} drafts={any} fp16_launches={d}\n", .{ arm.name, c.differ, got.logits.len, c.gap, got.tokens, runs });
            try testing.expectEqual(arm.on and taken, runs > 0);
            try testing.expectEqual(rb, kvb_mix.nax_bf16_runs);
            if (arm.fault == .none) {
                try testing.expectEqual(@as(usize, 0), c.differ);
                try testing.expectEqualSlices(u32, &base.tokens, &got.tokens);
            } else if (taken) try testing.expect(c.gap > 0);
        }
        // dfly_gemv on the fp16 linears, kv_b's GEMM on
        b.d.cfg.kvb16 = true;
        const off = try draftWords(&b, a);
        b.m.cfg.dfly_gemv = true;
        defer b.m.cfg.dfly_gemv = false;
        const per_draft: u64 = 1 + 5 * @as(u64, b.d.cfg.layers) + 2 * config.dfly_drafts;
        const l0 = sg.launches.load(.monotonic);
        const on = try draftWords(&b, a);
        const launched = sg.launches.load(.monotonic) - l0;
        const v: usize = b.m.cfg.vocab_size;
        var agree: usize = 0;
        var gap: f64 = 0;
        for (0..config.dfly_drafts) |s| {
            const lo = off.logits[s * v ..][0..v];
            const ln = on.logits[s * v ..][0..v];
            var sgap: f64 = 0;
            for (lo, ln) |x, y| sgap = @max(sgap, @abs(@as(f64, x) - y));
            gap = @max(gap, sgap);
            if (on.tokens[s] == off.tokens[s]) {
                agree += 1;
                continue;
            }
            const margin = @as(f64, lo[off.tokens[s]]) - lo[on.tokens[s]];
            std.debug.print("hy4f dfly td gemv: step {d}: {d} (on) vs {d} (off), off margin {e}, step gap {e}\n", .{ s, on.tokens[s], off.tokens[s], margin, sgap });
            try testing.expect(margin <= 2 * sgap);
            break;
        }
        const cg = compare(off.logits, on.logits);
        std.debug.print("hy4f dfly td gemv: {d} launches a draft (want {d}); drafts agree {d}/{d} steps; logits differ {d}/{d}, max |on - off| {e}\n", .{ launched, per_draft, agree, config.dfly_drafts, cg.differ, on.logits.len, gap });
        try testing.expectEqual(per_draft, launched);
    }
}

// The lean load joins projections of one dtype: a drafter whose q_a, kv_a and linear_gate are stored in two dtypes (bf16
// and fp16, which MLX's concat would promote to an f32 join the bill does not price) is refused by name.
test "hy4f gpu: dfly at Hy4 geometry, mixed dtypes: the lean load refuses to join projections stored bf16 and fp16" {
    if (gt.skip()) return error.SkipZigTest;
    mlx.installErrorHandler();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var b: Fixture = .{};
    mixed_kv_a = true;
    defer mixed_kv_a = false;
    try testing.expectError(error.Hy4fDflyJoinDtypes, setup(&b, a, true, false, td_dtypes));
    // the load failed: no drafter to free, the fixture's arrays and parse
    var it = b.arrays.valueIterator();
    while (it.next()) |x| _ = mlx.mlx_array_free(x.*);
    b.arrays.deinit(gpa);
    b.keep.deinit();
    config.freeParsed(&b.parsed);
}

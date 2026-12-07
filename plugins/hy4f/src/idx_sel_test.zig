//! The indexer selection kernels' proofs (`idx_sel.zig`: `Model.idx_kernels`, `Model.pf_host`, `Config.idx_s2`,
//! `Config.idx_qbf16`, `Config.idx_poolf`, `Config.idx_pooli`) on the Metal device. The kernels' tokens
//! (`model.selectKernels`) are held to the option-off selection (`model.selectMask`: composed MLX ops, whose
//! argpartition is MLX's GPU merge sort):
//! 1. at Hy4's indexer geometry (the pack's config: 16 heads of 128, groups of 4, 511 kept besides the own group) over
//!    prompts, decode and verify windows of 2 to 16 rows, just past 2048 keys, at 17.5K and at 33K: the mask equal, and
//!    the index list naming the same tokens in its layout; how many window rows' selections the option-off scores
//!    change against float64's (counted);
//! 2. on planted logits full of ties (quantized values, mixed-sign zeros straddling the 511th place, every group equal,
//!    -inf scores), at 4.4K and 8.3K groups: the launch keeps what MLX's argpartition keeps and what a host oracle of
//!    the rule (ties to the lower group, -0.0 equal to 0.0) keeps;
//! 3. through the plugin's forward on the proof pack: the logits with the kernels on equal them off bit for bit across
//!    a whole prompt, chunks, decode and a rolled-back verify, with `Config.idx_cache` off and on.
//! 4. `Config.idx_s2` (idxs2): at Hy4's geometry for 1 to 8 rows the score launch gives the served logits' words and
//!    the option's picks the served clamped idx and valid bytes; through the plugin's forward at Hy4's attention
//!    geometry the option-on logits equal it off. Its red checks: the heads reversed, a K step dropped, an unused slot
//!    clamped to row 1.
//! 5. `Config.idx_qbf16` (idxqbf16): at Hy4's shapes for 2 to 8 rows the projection from the stored bf16 or fp16
//!    weight gives the served f32-copy matmul's words; through the forward the option-on logits equal it off. Red: the
//!    next row, a K step, (fp16) the weight widened as bf16.
//! 6. `Config.idx_poolf` (idxpoolf): at Hy4's geometry the one-launch re-pool gives `groupKeysAt` and the concat's
//!    words (verify re-pools, first pools, odd counts); through the forward the option-on logits equal it off. Red: the
//!    slot sum reversed, the rope late, the prefix row.
//! 7. `Config.idx_pooli` (idxpooli): idx_s2's score launch on the kept buffer read whole, and the forward with the
//!    kept keys written in place, give the words of the keys alone. Red: a wrong first row, the rope late.
//! Red checks: the own group dropped, a group at or past the own one kept, 512 kept instead of 511 (1, 3); ties to the
//! higher group, -0.0 below 0.0 (2). `gpu-test` runs these twice: TF32 off and on.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const config = @import("../config.zig");
const model = @import("model.zig");
const idx_sel = @import("idx_sel.zig");
const vattn = @import("vattn.zig");
const load = @import("load.zig");
const reference = @import("reference.zig");
const gt = @import("gpu_tests.zig");
const pf_test = @import("pf_test.zig");
const pf_reuse = @import("pf_reuse.zig");

const testing = std.testing;
const gpa = std.heap.c_allocator;
const Array = ops.Array;
const Graph = ops.Graph;
const Allocator = std.mem.Allocator;

/// TF32 as this process runs it: off unless the run set it.
fn tf32() ![]const u8 {
    try gt.tf32Default("idxsel");
    return if (gt.tf32Run()) "on" else "off";
}

fn stream() ops.Stream {
    return mlx.gpuStream();
}

fn fill(v: []f32, seed: u64, scale: f32) void {
    var r = std.Random.DefaultPrng.init(seed);
    for (v) |*x| x.* = scale * (r.random().float(f32) * 2 - 1);
}

fn packConfig() !config.Config {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = config.pack_config }} };
    const dir = mem.packDir();
    var p: abi.Parsed = .{};
    if (!config.parse(&dir, abi.Str.of(config.pack_config), .{}, null, true, &p).isOk()) return error.ParseRefused;
    defer config.freeParsed(&p);
    return config.of(&p).*;
}

fn readI32(a: Allocator, g: *Graph, x: Array) ![]i32 {
    const y = try g.contiguous(try g.astype(x, .int32));
    try ops.eval(y);
    return a.dupe(i32, (mlx.mlx_array_data_int32(y) orelse return error.NoData)[0..mlx.mlx_array_size(y)]);
}

fn readF32(a: Allocator, g: *Graph, x: Array) ![]f32 {
    const y = try g.contiguous(try g.astype(x, .float32));
    try ops.eval(y);
    return a.dupe(f32, (mlx.mlx_array_data_float32(y) orelse return error.NoData)[0..mlx.mlx_array_size(y)]);
}

/// A model value carrying only what the selection reads.
fn selModel(c: config.Config, kernels: bool, fault: idx_sel.Fault) model.Model {
    return .{ .cfg = c, .s = stream(), .act = .float32, .embed = .{}, .hc_head = undefined, .norm = .{}, .head = undefined, .layers = undefined, .idx_kernels = kernels, .idx_fault = fault };
}

/// The rows of `[n, t]` masks `x` and `y` (row `i` the query at `qpos0 + i`) that differ on the keys the row may read
/// causally (the attention ANDs the selection with `key <= query`; the option-off mask also marks later keys: its own
/// group's past the row, and groups past it that argpartition fills in where fewer than `group_topk - 1` are visible).
fn rowsDiffer(x: []const i32, y: []const i32, n: usize, t: usize, qpos0: usize) usize {
    var bad: usize = 0;
    for (0..n) |i| {
        const len = @min(t, qpos0 + i + 1);
        bad += @intFromBool(!std.mem.eql(i32, x[i * t ..][0..len], y[i * t ..][0..len]));
    }
    return bad;
}

/// The entries of `[n, t]` masks that differ on the keys each row may read causally (`rowsDiffer`).
fn entriesDiffer(x: []const i32, y: []const i32, n: usize, t: usize, qpos0: usize) usize {
    var bad: usize = 0;
    for (0..n) |i| for (0..@min(t, qpos0 + i + 1)) |j| {
        bad += @intFromBool(x[i * t + j] != y[i * t + j]);
    };
    return bad;
}

/// Whether the kernels' mask `m` (`[n, t]`) marks no key past its row.
fn noFutureKeys(m: []const i32, n: usize, t: usize, qpos0: usize) bool {
    for (0..n) |i| for (qpos0 + i + 1..t) |j| if (m[i * t + j] != 0) return false;
    return true;
}

/// Whether the index list `idx` (rows of `outWidth(sel_k, r)`) keeps its layout and names exactly the tokens of `mask`
/// (`[n, t]`): kept groups ascending, before the own group, `r` slots each or all -1; then the own group's tokens up to
/// the row. Returns the rows that do not.
fn idxRowsBad(a: Allocator, idx: []const i32, mask: []const i32, n: usize, t: usize, qpos0: usize, sel_k: usize, r: usize) !usize {
    const ow = (sel_k + 1) * r;
    const seen = try a.alloc(bool, t);
    defer a.free(seen);
    var bad: usize = 0;
    for (0..n) |i| {
        @memset(seen, false);
        const qpos = qpos0 + i;
        const own = qpos / r;
        const row = idx[i * ow ..][0..ow];
        var ok = true;
        var last: i64 = -1;
        for (0..sel_k) |s| {
            const first = row[s * r];
            if (first < 0) {
                for (row[s * r ..][0..r]) |v| ok = ok and v == -1;
                continue;
            }
            const gi: usize = @intCast(@divTrunc(first, @as(i32, @intCast(r))));
            ok = ok and @rem(first, @as(i32, @intCast(r))) == 0 and gi < own and @as(i64, @intCast(gi)) > last;
            last = @intCast(gi);
            for (0..r) |cc| {
                const want: i32 = @intCast(gi * r + cc);
                ok = ok and row[s * r + cc] == want and want < t;
                if (want < t) seen[@intCast(want)] = true;
            }
        }
        for (0..r) |cc| {
            const tok = own * r + cc;
            const want: i32 = if (tok <= qpos) @intCast(tok) else -1;
            ok = ok and row[sel_k * r + cc] == want;
            if (want >= 0) seen[tok] = true;
        }
        for (0..t) |j| ok = ok and seen[j] == (mask[i * t + j] != 0);
        bad += @intFromBool(!ok);
    }
    return bad;
}

/// The groups before `own` a row keeps by `vals` (one per group) under the rule: the `sel_k` largest, ties to the lower
/// group, -0.0 equal to 0.0 (all of them where fewer are visible), as bools over the groups.
fn hostKeep(comptime T: type, a: Allocator, vals: []const T, own: usize, sel_k: usize) ![]bool {
    const p = @min(own, vals.len);
    const keep = try a.alloc(bool, vals.len);
    @memset(keep, false);
    const order = try a.alloc(u32, p);
    defer a.free(order);
    for (order, 0..) |*o, i| o.* = @intCast(i);
    const Ctx = struct {
        v: []const T,
        fn lt(cx: @This(), x: u32, y: u32) bool {
            const kx = cx.v[x];
            const ky = cx.v[y];
            if (T == f32) {
                const ux = scoreKey(kx);
                const uy = scoreKey(ky);
                if (ux != uy) return ux > uy;
            } else if (kx != ky) return kx > ky;
            return x < y;
        }
    };
    std.mem.sort(u32, order, Ctx{ .v = vals }, Ctx.lt);
    for (order[0..@min(sel_k, p)]) |o| keep[o] = true;
    return keep;
}

/// Rows whose kept groups by `keep` (a row's `hostKeep`) differ from the groups `mask` (`[n, t]`) reads before the own.
fn groupRowsDiffer(mask: []const i32, keeps: []const []const bool, n: usize, t: usize, qpos0: usize, r: usize) usize {
    var bad: usize = 0;
    for (0..n) |i| {
        const own = (qpos0 + i) / r;
        var ok = true;
        for (0..@min(own, keeps[i].len)) |gi| ok = ok and keeps[i][gi] == (mask[i * t + gi * r] != 0);
        bad += @intFromBool(!ok);
    }
    return bad;
}

/// Hy4's indexer weights, one sequence's group keys (up to 8300 groups) and per-scenario inputs, all seeded.
const Geo = struct {
    c: config.Config,
    store: Graph,
    ix: model.Indexer,
    keys: []f32,
    const gmax: usize = 8300;

    fn init(a: Allocator) !Geo {
        const c = try packConfig();
        try testing.expectEqual(@as(u32, 16), c.idx_heads);
        try testing.expectEqual(@as(u32, 128), c.idx_head_dim);
        try testing.expectEqual(@as(u32, 4), c.idx_ratio);
        try testing.expectEqual(@as(u32, 512), c.idx_group_topk);
        var store = Graph.init(gpa, stream());
        const ql: usize = c.q_lora_rank;
        const hs: usize = c.hidden_size;
        const nq: usize = c.idx_heads * c.idx_head_dim;
        const wq = try a.alloc(f32, ql * nq);
        fill(wq, 21, 1.7 / @sqrt(@as(f32, @floatFromInt(ql))));
        const wh = try a.alloc(f32, hs * c.idx_heads);
        fill(wh, 22, 1.7 / @sqrt(@as(f32, @floatFromInt(hs))));
        const keys = try a.alloc(f32, gmax * c.idx_head_dim);
        fill(keys, 23, 1.7);
        const ix: model.Indexer = .{
            .q = try store.fromSlice(f32, wq, &.{ @intCast(ql), @intCast(nq) }),
            .hw = try store.fromSlice(f32, wh, &.{ @intCast(hs), @intCast(c.idx_heads) }),
            .tk = .{},
            .tk_norm = .{},
            .kv = .{},
            .kg = .{},
            .ape = .{},
            .key_norm = .{},
        };
        try ops.evalMany(&.{ ix.q, ix.hw });
        return .{ .c = c, .store = store, .ix = ix, .keys = keys };
    }

    const In = struct { x: Array, qr: Array, keys: Array };

    /// The attention input and q_a-normed query of rows `qpos0 .. qpos0 + n` and the complete groups' keys of `t`.
    fn inputs(geo: *Geo, a: Allocator, g: *Graph, qpos0: usize, n: usize, t: usize) !In {
        const hs: usize = geo.c.hidden_size;
        const ql: usize = geo.c.q_lora_rank;
        const x = try a.alloc(f32, n * hs);
        defer a.free(x);
        fill(x, 1000 + qpos0 * 31 + n, 1.7);
        const qr = try a.alloc(f32, n * ql);
        defer a.free(qr);
        fill(qr, 5000 + qpos0 * 31 + n, 1.7);
        const groups = t / geo.c.idx_ratio;
        const in: In = .{
            .x = try g.fromSlice(f32, x, &.{ @intCast(n), @intCast(hs) }),
            .qr = try g.fromSlice(f32, qr, &.{ @intCast(n), @intCast(ql) }),
            .keys = try g.fromSlice(f32, geo.keys[0 .. groups * geo.c.idx_head_dim], &.{ @intCast(groups), @intCast(geo.c.idx_head_dim) }),
        };
        try ops.evalMany(&.{ in.x, in.qr, in.keys });
        return in;
    }
};

const Scenario = struct { qpos0: usize, n: usize, t: usize, f64_check: bool = false };

test "hy4f gpu: idxsel: the kernels' tokens equal the option-off selection at Hy4's geometry over prompts, decode and verify windows of 2 to 16 rows, past 2048 keys, at 17.5K and 33K" {
    if (gt.skip()) return error.SkipZigTest;
    const mode = try tf32();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var geo = try Geo.init(a);
    defer geo.store.deinit();
    const c = &geo.c;
    const r: usize = c.idx_ratio;
    const sel_k: usize = c.idx_group_topk - 1;
    const m1 = selModel(geo.c, true, .none);

    var list: std.ArrayList(Scenario) = .empty;
    defer list.deinit(gpa);
    // prompts: one from 0 (rows that see fewer than 511 groups, and more), one from the threshold, a 17.5K tail chunk
    try list.appendSlice(gpa, &.{ .{ .qpos0 = 0, .n = 2100, .t = 2100 }, .{ .qpos0 = 2048, .n = 2048, .t = 4096 }, .{ .qpos0 = 16384, .n = 1105, .t = 17489 } });
    // decode: just past the threshold at each phase of the own group, 4K, 17.5K, 33K (MLX's multi-block sort)
    for ([_]usize{ 2048, 2049, 2050, 2051, 4095, 17488, 33000 }) |q| try list.append(gpa, .{ .qpos0 = q, .n = 1, .t = q + 1, .f64_check = true });
    // verify windows of 2 to 16 rows: at 17.5K, and from 2047 (its first row sees exactly 511 groups)
    for (2..17) |w| {
        const chk = w == 2 or w == 6 or w == 16;
        try list.append(gpa, .{ .qpos0 = 17489, .n = w, .t = 17489 + w, .f64_check = chk });
        try list.append(gpa, .{ .qpos0 = 2047, .n = w, .t = 2047 + w, .f64_check = chk });
    }

    var rows: usize = 0;
    var mask_bad: usize = 0;
    var idx_bad: usize = 0;
    var future: usize = 0;
    var f64_rows: usize = 0;
    var off_vs_f64: usize = 0;
    var off_err: f64 = 0;
    const runs0 = idx_sel.topk_runs;
    for (list.items) |sc| {
        var g = Graph.init(gpa, stream());
        defer g.deinit();
        const in = try geo.inputs(a, &g, sc.qpos0, sc.n, sc.t);
        const q0: c_int = @intCast(sc.qpos0);
        const t: c_int = @intCast(sc.t);
        const want = try readI32(a, &g, try model.selectMask(c, &g, &geo.ix, in.x, in.qr, in.keys, q0, t));
        const p1 = try model.selectKernels(&m1, &g, &geo.ix, in.x, in.qr, in.keys, q0, t, true);
        const got = try readI32(a, &g, p1.mask.?);
        const idx = try readI32(a, &g, p1.idx);
        rows += sc.n;
        mask_bad += entriesDiffer(want, got, sc.n, sc.t, sc.qpos0);
        future += @intFromBool(!noFutureKeys(got, sc.n, sc.t, sc.qpos0));
        idx_bad += try idxRowsBad(a, idx, got, sc.n, sc.t, sc.qpos0, sel_k, r);
        {
            if (sc.f64_check) {
                // float64 logits from the same f32 query, head weights (times the scale, in f32) and keys
                const iq = try model.indexerQuery(c, &g, &geo.ix, in.x, in.qr, q0);
                const q = try readF32(a, &g, iq.q);
                const hw = try readF32(a, &g, iq.hw);
                const lo = try readF32(a, &g, try model.indexerLogits(c, &g, iq, in.keys));
                const nh: usize = c.idx_heads;
                const hd: usize = c.idx_head_dim;
                const groups = sc.t / r;
                const keeps64 = try a.alloc([]const bool, sc.n);
                for (0..sc.n) |i| {
                    const l64 = try a.alloc(f64, groups);
                    var top: f64 = 0;
                    for (0..groups) |p| {
                        var acc: f64 = 0;
                        for (0..nh) |h| {
                            var dot: f64 = 0;
                            for (0..hd) |d| dot += @as(f64, q[(h * sc.n + i) * hd + d]) * geo.keys[p * hd + d];
                            const w: f64 = hw[i * nh + h] * model.idxScale(c);
                            acc += w * @max(dot, 0);
                        }
                        l64[p] = acc;
                        top = @max(top, @abs(acc));
                    }
                    for (0..groups) |p| off_err = @max(off_err, @abs(lo[i * groups + p] - l64[p]) / top);
                    keeps64[i] = try hostKeep(f64, a, l64, (sc.qpos0 + i) / r, sel_k);
                }
                f64_rows += sc.n;
                off_vs_f64 += groupRowsDiffer(want, keeps64, sc.n, sc.t, sc.qpos0, r);
            }
        }
    }
    std.debug.print("hy4f gpu: idxsel geometry (TF32 {s}): {d} scenarios, {d} rows: {d} mask entries (at or before the row) and {d} index-list rows differ from the option-off selection; {d} scenarios mark a key past a row; {d} top-k launches\n", .{ mode, list.items.len, rows, mask_bad, idx_bad, future, idx_sel.topk_runs - runs0 });
    std.debug.print("hy4f gpu: idxsel option-off scores (TF32 {s}) vs float64 logits ({d} rows): max rel error {e}; rows selecting other groups than float64's: {d}\n", .{ mode, f64_rows, off_err, off_vs_f64 });
    try testing.expectEqual(@as(usize, 0), mask_bad);
    try testing.expectEqual(@as(usize, 0), idx_bad);
    try testing.expectEqual(@as(usize, 0), future);
    try testing.expect(idx_sel.topk_runs - runs0 >= list.items.len);
}

test "hy4f gpu: idxsel: red checks at Hy4's geometry: the own group dropped, a group at or past the own kept, 512 kept instead of 511" {
    if (gt.skip()) return error.SkipZigTest;
    const mode = try tf32();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var geo = try Geo.init(a);
    defer geo.store.deinit();
    const c = &geo.c;
    const scs = [_]Scenario{ .{ .qpos0 = 17488, .n = 1, .t = 17489 }, .{ .qpos0 = 17489, .n = 5, .t = 17494 }, .{ .qpos0 = 2048, .n = 64, .t = 2112 } };
    const faults = [_]idx_sel.Fault{ .drop_own, .keep_later, .k_plus_one };
    var bad: [faults.len]usize = @splat(0);
    var total: usize = 0;
    for (scs) |sc| {
        var g = Graph.init(gpa, stream());
        defer g.deinit();
        const in = try geo.inputs(a, &g, sc.qpos0, sc.n, sc.t);
        const q0: c_int = @intCast(sc.qpos0);
        const t: c_int = @intCast(sc.t);
        const want = try readI32(a, &g, try model.selectMask(c, &g, &geo.ix, in.x, in.qr, in.keys, q0, t));
        total += sc.n;
        for (faults, 0..) |f, fi| {
            const m = selModel(geo.c, true, f);
            const got = try readI32(a, &g, (try model.selectKernels(&m, &g, &geo.ix, in.x, in.qr, in.keys, q0, t, true)).mask.?);
            bad[fi] += rowsDiffer(want, got, sc.n, sc.t, sc.qpos0);
        }
    }
    std.debug.print("hy4f gpu: idxsel red (TF32 {s}), rows of {d} that differ from the option-off selection: own group dropped {d}, a group at or past the own kept {d}, 512 kept {d}\n", .{ mode, total, bad[0], bad[1], bad[2] });
    for (bad) |b| try testing.expect(b > 0);
}

test "hy4f gpu: idxsel: planted ties: the top-k launch keeps what MLX's argpartition keeps (ties to the lower group, -0.0 equal to 0.0) at 4.4K and 8.3K groups; red: ties to the higher group, -0.0 below 0.0" {
    if (gt.skip()) return error.SkipZigTest;
    const mode = try tf32();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const c = try packConfig();
    const r: usize = c.idx_ratio;
    const sel_k: usize = c.idx_group_topk - 1;
    const faults = [_]idx_sel.Fault{ .none, .ties_high, .signed_zero };
    var bad: [faults.len]usize = @splat(0);
    var oracle_bad: usize = 0;
    var rows: usize = 0;
    var boundary_ties: usize = 0;
    for ([_]usize{ 4400, 8300 }) |groups| {
        const t = groups * r + 3;
        // rows whose own group is 510 .. 513 (fewer visible than kept, and more), and the last 16 rows (the own group
        // the incomplete one)
        for ([_]usize{ 2040, t - 16 }) |qpos0| {
            const n: usize = 16;
            const vals = try a.alloc(f32, n * groups);
            var rng = std.Random.DefaultPrng.init(groups * 7 + qpos0);
            const rd = rng.random();
            for (0..n) |i| {
                const row = vals[i * groups ..][0..groups];
                for (row) |*v| {
                    const u = rd.float(f32);
                    v.* = switch (i % 3) {
                        // 40 levels (about 110 groups a level), a zero with either sign, 1% -inf
                        0 => if (u < 0.01) -std.math.inf(f32) else @floor(rd.float(f32) * 40) / 8 - 2.5,
                        // 300 / 4400 positive, a third zeros, the rest negative: the 511th place among zeros
                        1 => if (u < 300.0 / @as(f32, @floatFromInt(groups))) 0.5 + rd.float(f32) else if (u < 0.4) 0 else -0.5 - rd.float(f32),
                        // every group equal
                        else => 1.0,
                    };
                    if (v.* == 0 and rd.boolean()) v.* = -0.0;
                }
            }
            var g = Graph.init(gpa, stream());
            defer g.deinit();
            const logits = try g.fromSlice(f32, vals, &.{ @intCast(n), @intCast(groups) });
            const q0: c_int = @intCast(qpos0);
            const tc: c_int = @intCast(t);
            const want = try readI32(a, &g, try maskFromLogits(&c, &g, logits, q0, tc));
            for (faults, 0..) |f, fi| {
                const p = try idx_sel.topk(&g, logits, q0, tc, @intCast(sel_k), @intCast(r), true, f);
                bad[fi] += rowsDiffer(want, try readI32(a, &g, p.mask.?), n, t, qpos0);
            }
            const keeps = try a.alloc([]const bool, n);
            for (0..n) |i| {
                const own = (qpos0 + i) / r;
                const row = vals[i * groups ..][0..groups];
                keeps[i] = try hostKeep(f32, a, row, own, sel_k);
                // the kept set's last key: how many groups before the own one share it
                if (own > sel_k) {
                    var last: u32 = std.math.maxInt(u32);
                    for (0..own) |gi| if (keeps[i][gi]) {
                        last = @min(last, scoreKey(row[gi]));
                    };
                    var eq: usize = 0;
                    for (row[0..own]) |v| eq += @intFromBool(scoreKey(v) == last);
                    boundary_ties += @intFromBool(eq > 1);
                }
            }
            oracle_bad += groupRowsDiffer(want, keeps, n, t, qpos0, r);
            rows += n;
        }
    }
    std.debug.print("hy4f gpu: idxsel ties (TF32 {s}): {d} rows ({d} with a tie at the 511th place): the launch differs from MLX's argpartition on {d}, the host rule on {d}; red: ties to the higher group {d}, -0.0 below 0.0 {d}\n", .{ mode, rows, boundary_ties, bad[0], oracle_bad, bad[1], bad[2] });
    try testing.expectEqual(@as(usize, 0), bad[0]);
    try testing.expectEqual(@as(usize, 0), oracle_bad);
    try testing.expect(boundary_ties > rows / 2);
    try testing.expect(bad[1] > 0);
    try testing.expect(bad[2] > 0);
}

/// The proof pack's logits over a schedule on fresh caches: a whole prompt, a 9 + 21 chunked prompt, token-by-token
/// decode, and a 5-row verify at 20 rolled back to 1 accepted, then decode to 30. All rows, concatenated.
fn schedule(p: *gt.Proof) ![]f32 {
    const toks = &reference.proof_tokens;
    var out: std.ArrayList(f32) = .empty;
    errdefer out.deinit(gpa);
    {
        var cache: gt.Dense = .{};
        defer cache.deinit();
        try out.appendSlice(gpa, try p.forward(&cache, toks, 0));
    }
    {
        var cache: gt.Dense = .{};
        defer cache.deinit();
        try out.appendSlice(gpa, try p.forward(&cache, toks[0..9], 0));
        try out.appendSlice(gpa, try p.forward(&cache, toks[9..], 9));
    }
    {
        var cache: gt.Dense = .{};
        defer cache.deinit();
        for (toks, 0..) |tk, i| try out.appendSlice(gpa, try p.forward(&cache, &.{tk}, @intCast(i)));
    }
    {
        var cache: gt.Dense = .{};
        defer cache.deinit();
        try out.appendSlice(gpa, try p.forward(&cache, toks[0..20], 0));
        try out.appendSlice(gpa, try p.forward(&cache, &.{ toks[20], 1, 2, 3, 4 }, 20));
        try cache.truncate(21, .{ .ctx = stream().ctx });
        for (21..toks.len) |i| try out.appendSlice(gpa, try p.forward(&cache, toks[i .. i + 1], @intCast(i)));
    }
    return out.toOwnedSlice(gpa);
}

fn bitsDiffer(x: []const f32, y: []const f32) usize {
    var n: usize = 0;
    for (x, y) |u, v| n += @intFromBool(@as(u32, @bitCast(u)) != @as(u32, @bitCast(v)));
    return n;
}

/// The largest gap between the first `rows` rows of `got` and the float64 reference's logits.
fn refGap(p: *const gt.Proof, got: []const f32, rows: usize) f64 {
    const v = p.want[0].len;
    var m: f64 = 0;
    for (0..rows) |i| for (0..v) |j| {
        m = @max(m, @abs(@as(f64, got[i * v + j]) - p.want[i][j]));
    };
    return m;
}

test "hy4f gpu: idxsel: the forward's logits with idx_kernels equal it off bit for bit across prompts, chunks, decode and a rolled-back verify (idx_cache off and on); red: the own group dropped" {
    if (gt.skip()) return error.SkipZigTest;
    const mode = try tf32();
    const p = try gt.Proof.init();
    defer p.deinit();
    const m = &gt.loaded(p).m;
    defer {
        m.idx_kernels = false;
        m.idx_fault = .none;
        m.cfg.idx_cache = false;
    }
    for ([_]bool{ false, true }) |cache_on| {
        m.cfg.idx_cache = cache_on;
        m.idx_kernels = false;
        const off = try schedule(p);
        defer gpa.free(off);
        const runs0 = idx_sel.topk_runs;
        m.idx_kernels = true;
        const one = try schedule(p);
        defer gpa.free(one);
        const runs1 = idx_sel.topk_runs;
        m.idx_fault = .drop_own;
        const red = try schedule(p);
        defer gpa.free(red);
        m.idx_fault = .none;
        const b1 = bitsDiffer(off, one);
        const br = bitsDiffer(off, red);
        std.debug.print("hy4f gpu: idxsel forward (TF32 {s}, idx_cache {s}): {d} logits; idx_kernels on: {d} differ from off ({d} top-k launches); red, own group dropped: {d} differ\n", .{ mode, if (cache_on) "on" else "off", off.len, b1, runs1 - runs0, br });
        try testing.expectEqual(@as(usize, 0), b1);
        try testing.expect(runs1 - runs0 > 20);
        try testing.expect(br > 0);
    }
}

// The prompt pass's options on the six-layer pack (`Config.idx_cache` and `Switches.reuse` 3, the fused
// hyper-connections off and on), alone and with `Switches.cadence` 1 and `Switches.router_kit`: idx_kernels gives the
// option-off logits bit for bit over the schedule (a whole prompt, chunks, decode, a rolled-back verify). Red: the own
// group dropped moves them.
test "hy4f gpu: idxsel with the prompt pass's options: idx_kernels with idx_cache and reuse 3, hc_fused off and on (alone, with cadence 1, with router_kit) equals it off bit for bit; red: the own group dropped" {
    if (gt.skip()) return error.SkipZigTest;
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    for ([_]bool{ false, true }) |fused| try promptPassCase(fused);
}

fn promptPassCase(fused: bool) !void {
    const mode = try tf32();
    const arm = if (fused) "hc_fused on" else "hc_fused off";
    const p = try gt.Proof.open(pf_test.six_json, fused);
    defer p.deinit();
    const m = &gt.loaded(p).m;
    try testing.expectEqual(fused, m.hc_fused);
    m.cfg.idx_cache = true;
    m.idx_pool_groups = 1;
    defer {
        m.idx_kernels = false;
        m.idx_fault = .none;
        m.cfg.idx_cache = false;
        m.cfg.sw = .{};
    }
    const Case = struct { sw: config.Switches };
    const cases = [_]Case{
        .{ .sw = .{ .reuse = 3 } },
        .{ .sw = .{ .reuse = 3, .cadence = 1 } },
        .{ .sw = .{ .reuse = 3, .router_kit = true } },
        .{ .sw = .{ .reuse = 3, .cadence = 1, .router_kit = true } },
    };
    const rows = reference.proof_tokens.len;
    for (cases, 0..) |cs, ci| {
        m.cfg.sw = cs.sw;
        m.idx_kernels = false;
        const off = try schedule(p);
        defer gpa.free(off);
        const runs0 = idx_sel.topk_runs;
        m.idx_kernels = true;
        model.pf_evals = .{};
        const on = try schedule(p);
        defer gpa.free(on);
        const runs = idx_sel.topk_runs - runs0;
        const ev = model.pf_evals;
        // reuse engaged: a 30-row prompt on a fresh cache opens the run from layer 0
        {
            var cache: gt.Dense = .{};
            defer cache.deinit();
            _ = try p.forward(&cache, &reference.proof_tokens, 0);
        }
        const st = pf_reuse.schedule.stats;
        const d = bitsDiffer(off, on);
        const gap = refGap(p, off, rows);
        std.debug.print("hy4f gpu: idxsel with the prompt pass's options, {s} (TF32 {s}): reuse {d} cadence {d} router_kit {any}: {d} of {d} logits differ with idx_kernels on ({d} top-k launches; commits {d}; pf reuse runs {d} holds {d}); off: whole prompt max |logit - reference| {e} (bar {e})\n", .{ arm, mode, cs.sw.reuse, cs.sw.cadence, cs.sw.router_kit, d, off.len, runs, ev.commits, st.runs, st.holds, gap, gt.tol });
        try testing.expectEqual(@as(usize, 0), d);
        try testing.expect(runs > 0);
        try testing.expectEqual(@as(u32, 1), st.runs);
        if (cs.sw.cadence != 0) try testing.expect(ev.commits > 0 and ev.waits == 0);
        if (std.mem.eql(u8, mode, "off")) try testing.expect(gap <= gt.tol);
        if (ci == 0) {
            m.idx_fault = .drop_own;
            const red = try schedule(p);
            defer gpa.free(red);
            m.idx_fault = .none;
            const br = bitsDiffer(off, red);
            std.debug.print("hy4f gpu: idxsel with the prompt pass's options, {s}, red (TF32 {s}): own group dropped: {d} of {d} logits differ\n", .{ arm, mode, br, off.len });
            try testing.expect(br > 0);
        }
    }
}

// Bar (pf_host): at Hy4's geometry, over the served prompt's selection pieces (the first chunk's, whose rows see
// fewer than 511 groups, and pieces at 7K, 15K and 17.5K keys, one whose rows x groups are not a multiple of 4), a
// decode token and a 6-row verify: the one-pass logits (`model.headSumLogits`) equal `model.indexerLogits`' bit for
// bit, and `selectTopk`'s rows name `model.selectGather`'s tokens at the same slots with the same validity.
// Red checks: the heads summed in the reverse order (MLX ops) differ from `indexerLogits` (the comparator sees an
// order); `selectTopk` without the own group (`sparse_fault = .no_own_group`) changes the validity.
// pfsel (sel_depth): `model.selectRows` over the served prompt's last chunk (3,125 rows from 14,336 against
// 17,461 keys: 27 pieces of up to 120 rows) at depths 2, 4 and 8 gives depth 1's `idx` and `valid` bit for bit; the host
// waits exactly `pieces - d` times a call; the probe of the pieces still on the GPU at each hand-over never exceeds d.
// Printed: the hand-overs at which an earlier piece was still running (the pieces overlap the host's build of the
// next). Red: the own group dropped at depth 4 changes the validity.
test "hy4f gpu: idxsel pf host pfsel: at Hy4's geometry the one-pass logits equal indexerLogits bit for bit and selectTopk's rows are selectGather's; selectRows at sel_depth 1, 2, 4 and 8 the same rows" {
    if (gt.skip()) return error.SkipZigTest;
    const mode = try tf32();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var geo = try Geo.init(a);
    defer geo.store.deinit();
    const c = &geo.c;
    var m = selModel(geo.c, false, .none);
    m.pf_host = true;
    const scs = [_]Scenario{
        .{ .qpos0 = 0, .n = 584, .t = 3584 },
        .{ .qpos0 = 3584 + 292 * 5, .n = 292, .t = 7168 },
        .{ .qpos0 = 11776 + 136 * 20, .n = 136, .t = 15360 },
        .{ .qpos0 = 16384 + 120 * 8, .n = 117, .t = 17461 },
        .{ .qpos0 = 17488, .n = 1, .t = 17489 },
        .{ .qpos0 = 17489, .n = 6, .t = 17495 },
    };
    const h0 = idx_sel.headsum_runs;
    var words: usize = 0;
    var logit_bad: usize = 0;
    var rev_bad: usize = 0;
    var slots: usize = 0;
    var valid_bad: usize = 0;
    var idx_bad: usize = 0;
    var red_valid: usize = 0;
    for (scs) |sc| {
        var g = Graph.init(gpa, stream());
        defer g.deinit();
        const in = try geo.inputs(a, &g, sc.qpos0, sc.n, sc.t);
        const q0: c_int = @intCast(sc.qpos0);
        const t: c_int = @intCast(sc.t);
        const iq = try model.indexerQuery(c, &g, &geo.ix, in.x, in.qr, q0);
        const want = try readF32(a, &g, try model.indexerLogits(c, &g, iq, in.keys));
        const got = try readF32(a, &g, (try model.headSumLogits(c, &g, iq, in.keys)) orelse return error.HeadSumDeclined);
        // the reverse-order sum, MLX's ops otherwise as indexerLogits'
        const nh: c_int = @intCast(c.idx_heads);
        const sc_ = try g.maximum(try g.matmul(iq.q, try g.transpose(in.keys, &.{ 1, 0 })), try g.scalar(0, .float32));
        const hw = try g.reshape(try g.transpose(try g.mulScalar(iq.hw, model.idxScale(c)), &.{ 1, 0 }), &.{ nh, @intCast(sc.n), 1 });
        var rev: [16]c_int = undefined;
        for (0..16) |i| rev[i] = @intCast(15 - i);
        const order = try g.fromSlice(i32, rev[0..@as(usize, @intCast(nh))], &.{nh});
        const reversed = try readF32(a, &g, try g.sum(try g.take(try g.mul(sc_, hw), order, 0), 0, false));
        words += want.len;
        logit_bad += try pf_test.bitDiff(want, got);
        rev_bad += try pf_test.bitDiff(want, reversed);
        const old = try model.selectGather(c, &g, &geo.ix, in.x, in.qr, in.keys, q0, t, false);
        const new = try selectTopk(&m, &g, &geo.ix, in.x, in.qr, in.keys, q0, t);
        const ov = try readI32(a, &g, old.valid);
        const nv = try readI32(a, &g, new.valid);
        const oi = try readI32(a, &g, old.idx);
        const ni = try readI32(a, &g, new.idx);
        if (ov.len != nv.len or oi.len != ni.len) return error.SelectionShape;
        slots += ov.len;
        for (ov, nv, oi, ni) |a0, b0, ai, bi| {
            valid_bad += @intFromBool(a0 != b0);
            idx_bad += @intFromBool(a0 != 0 and ai != bi);
        }
        m.sparse_fault = .no_own_group;
        const rv = try readI32(a, &g, (try selectTopk(&m, &g, &geo.ix, in.x, in.qr, in.keys, q0, t)).valid);
        m.sparse_fault = .none;
        for (nv, rv) |x, y| red_valid += @intFromBool(x != y);
    }
    std.debug.print("hy4f gpu: idxsel pf host (TF32 {s}): one-pass logits {d} of {d} words differ from indexerLogits (red, heads reversed: {d}); selectTopk vs selectGather over {d} slots: validity {d} differ, valid tokens {d} differ (red, own group dropped: {d}); {d} headsum launches\n", .{ mode, logit_bad, words, rev_bad, slots, valid_bad, idx_bad, red_valid, idx_sel.headsum_runs - h0 });
    try testing.expectEqual(@as(usize, 0), logit_bad);
    try testing.expectEqual(@as(usize, 0), valid_bad);
    try testing.expectEqual(@as(usize, 0), idx_bad);
    try testing.expect(rev_bad > 0);
    try testing.expect(red_valid > 0);
    try testing.expect(idx_sel.headsum_runs - h0 >= 2 * scs.len);
    try selDepths(a, &geo, &m, mode);
}

/// `selectRows` at each `sel_depth` over the served prompt's last chunk (the test above, pfsel).
fn selDepths(a: Allocator, geo: *Geo, m: *model.Model, mode: []const u8) !void {
    const pos: usize = 14336;
    const n: usize = 3125;
    const t: usize = pos + n;
    const nh: c_int = @intCast(geo.c.heads);
    const per: usize = @intCast(config.pieceRows(geo.c.heads, t + 1, config.attn_piece_bytes));
    const pieces = (n + per - 1) / per;
    try testing.expect(pieces > config.max_sel_depth);
    var keep = Graph.init(gpa, stream());
    defer keep.deinit();
    const in = try geo.inputs(a, &keep, pos, n, t);
    const sel: model.Sel = .{ .ix = &geo.ix, .x = in.x, .q_resid = in.qr, .keys = in.keys };
    defer m.cfg.sw.sel_depth = 1;
    const calls: u64 = 2;
    var want_i: []i32 = &.{};
    var want_v: []i32 = &.{};
    for ([_]u8{ 1, 2, 4, 8 }) |d| {
        m.cfg.sw.sel_depth = d;
        var got_i: []i32 = &.{};
        var got_v: []i32 = &.{};
        model.pf_host_stats.running_max = 0;
        const st0 = model.pf_host_stats;
        for (0..calls) |r| {
            var g = Graph.init(gpa, stream());
            defer g.deinit();
            const pk = try model.selectRows(m, &g, sel, nh, @intCast(pos), @intCast(t));
            try ops.evalMany(&.{ pk.idx, pk.valid });
            if (r == calls - 1) {
                got_i = try readI32(a, &g, pk.idx);
                got_v = try readI32(a, &g, pk.valid);
            }
        }
        const st = model.pf_host_stats;
        const np: u64 = pieces;
        const waits = st.waits - st0.waits;
        const commits = st.commits - st0.commits;
        const overlapped = st.overlapped - st0.overlapped;
        var diff: usize = 0;
        if (d == 1) {
            want_i = got_i;
            want_v = got_v;
        } else {
            if (got_i.len != want_i.len or got_v.len != want_v.len) return error.SelectionShape;
            for (want_i, got_i, want_v, got_v) |wi, gi, wv, gv| diff += @intFromBool(wi != gi or wv != gv);
        }
        std.debug.print("hy4f gpu: pfsel (TF32 {s}): depth {d}: {d} pieces of {d} rows; {d} of {d} slots differ from depth 1; waits {d} of {d} hand-overs; {d} hand-overs with an earlier piece still on the GPU (most at once {d})\n", .{ mode, d, pieces, per, diff, got_i.len, waits, commits, overlapped, st.running_max });
        try testing.expectEqual(@as(usize, 0), diff);
        try testing.expectEqual(calls * np, commits);
        try testing.expectEqual(calls * (np - d), waits);
        try testing.expect(st.running_max <= d);
    }
    // red: the own group dropped at depth 4 changes the validity
    m.cfg.sw.sel_depth = 4;
    m.sparse_fault = .no_own_group;
    defer m.sparse_fault = .none;
    var g = Graph.init(gpa, stream());
    defer g.deinit();
    const rv = try readI32(a, &g, (try model.selectRows(m, &g, sel, nh, @intCast(pos), @intCast(t))).valid);
    var red: usize = 0;
    for (want_v, rv) |x, y| red += @intFromBool(x != y);
    std.debug.print("hy4f gpu: pfsel (TF32 {s}): red, own group dropped at depth 4: {d} slots' validity differ\n", .{ mode, red });
    try testing.expect(red > 0);
}

// ── idx_s2 (idxs2): the score GEMM with the heads' sum in one launch, the top-k with the clamp and valid ──

/// The served path's logits for decode and verify rows (`model.verifyLogits`, the served reference): `vattn.qprep` of
/// the two projections, MLX's f32 matmul of the roped queries and the keys' transpose, `idx_sel.headSum`.
fn servedLogits(c: *const config.Config, g: *Graph, ix: *const model.Indexer, x: Array, qr: Array, keys: Array, qpos0: c_int) !struct { logits: Array, q: Array, w: Array } {
    const nh: c_int = @intCast(c.idx_heads);
    const n = ops.shape(x)[0];
    const qp = (try vattn.qprep(g, try g.matmul(qr, ix.q), try g.matmul(x, ix.hw), model.idxScale(c), qpos0, nh, @intCast(c.idx_head_dim), @intCast(c.qk_rope), c.theta_indexed, .none)) orelse return error.QprepDeclined;
    const scores = try g.matmul(qp.q, try g.transpose(keys, &.{ 1, 0 }));
    const lg = (try idx_sel.headSum(g, scores, try g.reshape(qp.w, &.{ nh, n, 1 }))) orelse return error.HeadSumDeclined;
    return .{ .logits = lg, .q = qp.q, .w = qp.w };
}

// Bar (idx_s2, TF32 on where MLX's f32 matmuls run its NAX GEMMs): at Hy4's indexer geometry (16 heads of 128,
// groups of 4, 511 kept) for decode and verify windows of 1 to 8 rows at a 17,492-token context (4,373 to
// 4,375 groups: not a whole number of the launch's 32-column tiles) and at 8,300 groups: `s2Logits` gives the
// served logits' words (`model.verifyLogits`: MLX's matmul, `idx_sel.headSum`), and `selectTopk` with the option
// gives the served `idx` (clamped) and `valid` bytes at every slot. Red checks, each must move words: the heads summed
// in reverse order and the last K step left out (the logits), an unused slot clamped to row 1 (the clamped idx, not
// its validity). With TF32 off the served score matmul is MLX's f32 simdgroup GEMM: the launch is not taken (asserted)
// and the option's picks are the served ones.
test "hy4f gpu: idxsel idxs2: idx_s2's logits and picks give the served words at Hy4's geometry, 1 to 8 rows, 4,373 to 8,300 groups; red: heads reversed, a K step dropped, the clamp" {
    if (gt.skip()) return error.SkipZigTest;
    const mode = try tf32();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var geo = try Geo.init(a);
    defer geo.store.deinit();
    const c = &geo.c;
    var m = selModel(geo.c, true, .none);
    m.pf_host = true;
    m.verify_idx = true;
    const taken = idx_sel.s2Device();
    const s0 = idx_sel.s2_runs;
    const k0 = idx_sel.topk_cv_runs;
    var words: usize = 0;
    var logit_bad: usize = 0;
    var slots: usize = 0;
    var pick_bad: usize = 0;
    var red_heads: usize = 0;
    var red_k: usize = 0;
    var red_clamp: usize = 0;
    var red_clamp_valid: usize = 0;
    for ([_]usize{ 17492, 17499, 33150 }) |t0| for (1..9) |n| {
        var g = Graph.init(gpa, stream());
        defer g.deinit();
        const t = t0 + n;
        const qpos0 = t - n;
        const in = try geo.inputs(a, &g, qpos0, n, t);
        const q0: c_int = @intCast(qpos0);
        const ti: c_int = @intCast(t);
        const sv = try servedLogits(c, &g, &geo.ix, in.x, in.qr, in.keys, q0);
        const want = try readF32(a, &g, sv.logits);
        if (taken) {
            const got = try readF32(a, &g, (try s2Logits(&g, sv.q, sv.w, in.keys, .none)) orelse return error.S2Declined);
            words += want.len;
            logit_bad += try pf_test.bitDiff(want, got);
            if (n == 6 or n == 1) {
                const rh = try readF32(a, &g, (try s2Logits(&g, sv.q, sv.w, in.keys, .head_order)).?);
                const rk = try readF32(a, &g, (try s2Logits(&g, sv.q, sv.w, in.keys, .k_step)).?);
                red_heads += try pf_test.bitDiff(want, rh);
                red_k += try pf_test.bitDiff(want, rk);
            }
        } else try testing.expect((try s2Logits(&g, sv.q, sv.w, in.keys, .none)) == null);
        // the picks: served (the option off) against the option on
        m.cfg.idx_s2 = false;
        const off = try selectTopk(&m, &g, &geo.ix, in.x, in.qr, in.keys, q0, ti);
        m.cfg.idx_s2 = true;
        const on = try selectTopk(&m, &g, &geo.ix, in.x, in.qr, in.keys, q0, ti);
        m.idx_fault = .clamp_one;
        const red = try selectTopk(&m, &g, &geo.ix, in.x, in.qr, in.keys, q0, ti);
        m.idx_fault = .none;
        m.cfg.idx_s2 = false;
        const oi = try readI32(a, &g, off.idx);
        const ov = try readI32(a, &g, off.valid);
        const ni = try readI32(a, &g, on.idx);
        const nv = try readI32(a, &g, on.valid);
        const ri = try readI32(a, &g, red.idx);
        const rv = try readI32(a, &g, red.valid);
        if (oi.len != ni.len or ov.len != nv.len or oi.len != ov.len) return error.SelectionShape;
        slots += oi.len;
        for (oi, ni, ov, nv) |x0, x1, v0, v1| pick_bad += @intFromBool(x0 != x1 or v0 != v1);
        if (taken) {
            for (oi, ri) |x0, x1| red_clamp += @intFromBool(x0 != x1);
            for (ov, rv) |v0, v1| red_clamp_valid += @intFromBool(v0 != v1);
        }
    };
    const runs = idx_sel.s2_runs - s0;
    const cv_runs = idx_sel.topk_cv_runs - k0;
    std.debug.print("hy4f gpu: idxsel idxs2 (TF32 {s}, launch taken {any}): logits {d} of {d} words differ from the served path (red: heads reversed {d}, K step dropped {d}); picks {d} of {d} slots differ (idx or valid) from the served picks (red, clamp to row 1: idx {d}, valid {d}); {d} score launches, {d} clamped top-k launches\n", .{ mode, taken, logit_bad, words, red_heads, red_k, pick_bad, slots, red_clamp, red_clamp_valid, runs, cv_runs });
    try testing.expectEqual(@as(usize, 0), logit_bad);
    try testing.expectEqual(@as(usize, 0), pick_bad);
    if (taken) {
        try testing.expect(red_heads > 0 and red_k > 0 and red_clamp > 0);
        try testing.expectEqual(@as(usize, 0), red_clamp_valid);
        try testing.expect(runs > 0 and cv_runs > 0);
    } else try testing.expect(runs == 0 and cv_runs == 0);
}

// Through the model (idx_s2): the six-layer pack at Hy4's attention geometry (the indexer's 16 heads of 128)
// with the served selection's options (attn_sparse, pf_host, verify_idx, idx_kernels,
// idx_cache): the forward's logits over a whole prompt, chunks, decode and a rolled-back 5-row verify with the
// option on equal them off word for word, the launch taken at the decode and verify rows past the indexer's threshold
// (TF32 on); red: the score GEMM's last K step left out moves them (an unused slot's row is never read: its weight is 0,
// so the clamp's own red check is the kernel-level one). TF32 off: not taken (asserted), the same logits.
test "hy4f gpu: idxsel idxs2: idx_s2 through the model gives the option-off logits word for word (six-layer pack at Hy4's attention geometry, the served selection options); red: a K step dropped" {
    if (gt.skip()) return error.SkipZigTest;
    const mode = try tf32();
    var ja = std.heap.ArenaAllocator.init(gpa);
    defer ja.deinit();
    const p = try gt.Proof.open(try gt.swapJson(ja.allocator(), pf_test.six_json, &gt.hy4_attention), true);
    defer p.deinit();
    const m = &gt.loaded(p).m;
    m.cfg.idx_cache = true;
    m.idx_pool_groups = 1;
    m.idx_kernels = true;
    m.attn_sparse = true;
    m.pf_host = true;
    m.verify_idx = true;
    defer {
        m.cfg.idx_s2 = false;
        m.s2_fault = .none;
    }
    m.cfg.idx_s2 = false;
    const off = try schedule(p);
    defer gpa.free(off);
    const s0 = idx_sel.s2_runs;
    m.cfg.idx_s2 = true;
    const on = try schedule(p);
    defer gpa.free(on);
    const runs = idx_sel.s2_runs - s0;
    m.s2_fault = .k_step;
    const red = try schedule(p);
    defer gpa.free(red);
    m.s2_fault = .none;
    const d = bitsDiffer(off, on);
    const dr = bitsDiffer(off, red);
    const taken = idx_sel.s2Device();
    std.debug.print("hy4f gpu: idxsel idxs2 forward (TF32 {s}): {d} of {d} logits differ with idx_s2 ({d} score launches); red, K step dropped: {d} differ\n", .{ mode, d, off.len, runs, dr });
    try testing.expectEqual(@as(usize, 0), d);
    if (taken) {
        try testing.expect(runs > 0 and dr > 0);
    } else try testing.expectEqual(@as(u64, 0), runs);
}

// ── idx_qbf16 (idxqbf16): the verify forward's q projection from the stored bf16 or fp16 weight ──

/// `idx_sel.qProj`'s launches on a weight stored as `dt` so far.
fn qRuns(dt: ops.Dtype) u64 {
    return if (dt == .float16) idx_sel.qf16_runs else idx_sel.qbf16_runs;
}

/// The projection bar at the weight's stored dtype `dt` (bf16: our packs; fp16: the turboderp repack's decoded
/// weight): `idx_sel.qProj` on the stored weight `[2048, 1024]` against the served projection, MLX's f32 matmul on the
/// load's f32 copy (`load.f32TOf` of that weight; exact for either dtype), at 1 to 8 rows. Red checks, each must move
/// words: each staged column from the next output row, the last K step left out, and (fp16) the weight widened as bf16.
fn qbf16Case(dt: ops.Dtype) !void {
    const mode = try tf32();
    var g = Graph.init(gpa, stream());
    defer g.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const ql: usize = 1024;
    const nq: usize = 2048;
    const wv = try a.alloc(f32, nq * ql);
    fill(wv, 31, 1.7 / 32.0);
    const stored = try g.astype(try g.fromSlice(f32, wv, &.{ @intCast(nq), @intCast(ql) }), dt);
    try ops.eval(stored);
    const copy = try load.f32TOf(&g, stored);
    try ops.eval(copy);
    const taken = idx_sel.s2Device();
    const r0 = qRuns(dt);
    const other0 = qRuns(if (dt == .float16) .bfloat16 else .float16);
    var words: usize = 0;
    var bad: usize = 0;
    var red_row: usize = 0;
    var red_k: usize = 0;
    var red_w: usize = 0;
    for (1..9) |n| {
        var t = g.scope();
        defer t.deinit();
        const xv = try a.alloc(f32, n * ql);
        fill(xv, 40 + n, 1.0);
        const x = try t.fromSlice(f32, xv, &.{ @intCast(n), @intCast(ql) });
        const want = try readF32(a, &t, try t.matmul(x, copy));
        const got = try idx_sel.qProj(&t, x, stored, .none);
        if (n == 1 or !taken) {
            try testing.expect(got == null);
            continue;
        }
        const gw = try readF32(a, &t, got orelse return error.QbfDeclined);
        words += want.len;
        bad += try pf_test.bitDiff(want, gw);
        red_row += try pf_test.bitDiff(want, try readF32(a, &t, (try idx_sel.qProj(&t, x, stored, .next_row)).?));
        red_k += try pf_test.bitDiff(want, try readF32(a, &t, (try idx_sel.qProj(&t, x, stored, .k_step)).?));
        if (dt == .float16) red_w += try pf_test.bitDiff(want, try readF32(a, &t, (try idx_sel.qProj(&t, x, stored, .bf16_widen)).?));
    }
    const runs = qRuns(dt) - r0;
    std.debug.print("hy4f gpu: idxsel idxqbf16 {s} (TF32 {s}, launch taken {any}): {d} of {d} words differ from MLX's matmul on the f32 copy (red: next row {d}, K step dropped {d}, fp16 widened as bf16 {d}); {d} launches\n", .{ @tagName(dt), mode, taken, bad, words, red_row, red_k, red_w, runs });
    try testing.expectEqual(@as(usize, 0), bad);
    // the other dtype's form never ran
    try testing.expectEqual(other0, qRuns(if (dt == .float16) .bfloat16 else .float16));
    if (taken) {
        try testing.expect(words > 0 and red_row > 0 and red_k > 0);
        if (dt == .float16) try testing.expect(red_w > 0);
    } else try testing.expectEqual(@as(u64, 0), runs);
}

// Bar (idx_qbf16, TF32 on where MLX's f32 matmuls run its NAX GEMMs): at Hy4's indexer shapes (q_lora 1024 to
// 16 x 128) for verify windows of 2 to 8 rows, `idx_sel.qProj` on the stored bf16 weight `[2048, 1024]` gives the words
// of the served projection (MLX's f32 matmul on the load's f32 copy, `load.f32TOf` of that weight). One row is MLX's f32
// gemv: declined (asserted), as with TF32 off. Red checks, each must move words: each staged column from the next output
// row, the last K step left out.
test "hy4f gpu: idxsel idxqbf16: idx_qbf16's projection from the stored bf16 weight gives the served f32-copy matmul's words at Hy4's shapes, 2 to 8 rows; red: the next row, a K step dropped" {
    if (gt.skip()) return error.SkipZigTest;
    try qbf16Case(.bfloat16);
}

// The same bar on the weight stored fp16 (the turboderp repack decodes its EXL3 query projection to fp16, EXL3's output
// dtype): its words the served f32-copy matmul's at 2 to 8 rows, one row declined; red as in bf16 and the fp16 weight
// widened as bf16.
test "hy4f gpu: idxsel idxqbf16 f16: idx_qbf16's projection from the stored fp16 weight gives the served f32-copy matmul's words at Hy4's shapes, 2 to 8 rows; red: the next row, a K step dropped, fp16 widened as bf16" {
    if (gt.skip()) return error.SkipZigTest;
    try qbf16Case(.float16);
}

/// Through the model at the weight's stored dtype `dt`: the six-layer pack at Hy4's attention geometry with q_lora 64,
/// its indexer q weights rounded to `dt` (both arms read the same values) and kept as stored, with the served selection's
/// options: the forward's logits with the option on equal them off word for word, the launch taken at the verify rows
/// (TF32 on); red: the next row moves them. TF32 off: not taken (asserted), the same logits.
fn qbf16Forward(dt: ops.Dtype) !void {
    const mode = try tf32();
    var ja = std.heap.ArenaAllocator.init(gpa);
    defer ja.deinit();
    const swaps = gt.hy4_attention ++ [_][2][]const u8{.{ "\"q_lora_rank\":16", "\"q_lora_rank\":64" }};
    const p = try gt.Proof.open(try gt.swapJson(ja.allocator(), pf_test.six_json, &swaps), true);
    defer p.deinit();
    const m = &gt.loaded(p).m;
    var keep = Graph.init(gpa, stream());
    defer keep.deinit();
    for (m.layers) |*ly| if (ly.attn.indexer) |*ix| {
        const r16 = try keep.astype(ix.q, dt);
        ix.q = try keep.contiguous(try keep.astype(r16, .float32));
        ix.q16 = try keep.contiguous(try keep.transpose(r16, &.{ 1, 0 }));
        try ops.evalMany(&.{ ix.q, ix.q16 });
    };
    m.cfg.idx_cache = true;
    m.idx_pool_groups = 1;
    m.idx_kernels = true;
    m.attn_sparse = true;
    m.pf_host = true;
    m.verify_idx = true;
    defer {
        m.cfg.idx_qbf16 = false;
        m.qbf16_fault = .none;
    }
    m.cfg.idx_qbf16 = false;
    const off = try schedule(p);
    defer gpa.free(off);
    const r0 = qRuns(dt);
    m.cfg.idx_qbf16 = true;
    const on = try schedule(p);
    defer gpa.free(on);
    const runs = qRuns(dt) - r0;
    m.qbf16_fault = .next_row;
    const red = try schedule(p);
    defer gpa.free(red);
    m.qbf16_fault = .none;
    const d = bitsDiffer(off, on);
    const dr = bitsDiffer(off, red);
    std.debug.print("hy4f gpu: idxsel idxqbf16 forward {s} (TF32 {s}): {d} of {d} logits differ with idx_qbf16 ({d} launches); red, next row: {d} differ\n", .{ @tagName(dt), mode, d, off.len, runs, dr });
    try testing.expectEqual(@as(usize, 0), d);
    if (idx_sel.s2Device()) {
        try testing.expect(runs > 0 and dr > 0);
    } else try testing.expectEqual(@as(u64, 0), runs);
}

// Through the model (idx_qbf16): `qbf16Forward` with the indexer q weights bf16 (the pack's dtype).
test "hy4f gpu: idxsel idxqbf16: idx_qbf16 through the model gives the option-off logits word for word (six-layer pack at Hy4's attention geometry, q_lora 64, the served selection options); red: the next row" {
    if (gt.skip()) return error.SkipZigTest;
    try qbf16Forward(.bfloat16);
}

// Through the model with the indexer q weights fp16 (the turboderp repack's): the same bar.
test "hy4f gpu: idxsel idxqbf16 f16: idx_qbf16 through the model on fp16 query weights gives the option-off logits word for word (six-layer pack at Hy4's attention geometry, q_lora 64, the served selection options); red: the next row" {
    if (gt.skip()) return error.SkipZigTest;
    try qbf16Forward(.float16);
}

// ── idx_poolf (idxpoolf): the kept group keys' re-pool and the prefix in one launch ──

// Bar (idx_poolf, TF32 on where MLX's f32 matmuls run its NAX GEMMs): at Hy4's indexer geometry (128-dim keys,
// groups of 4, the last 64 dims roped at theta_indexed, the pack's rms eps) with the projections, ape and key norm at
// their shapes: `idx_sel.poolKeys` gives the served state's words (`model.groupKeysAt` of the fresh groups' token keys,
// then the concat with the kept prefix) for the verify's re-pool (64 groups after 4,309 and after 8,236 kept), a
// first pool (no prefix: 1 and 64 groups), and odd counts (65 and 3 groups after a prefix). Red checks, each must move
// words: the softmax's slot sum reversed, the rope one group late, each prefix row from the next row. TF32 off: not
// taken (asserted).
test "hy4f gpu: idxsel idxpoolf: idx_poolf's re-pool gives the served kept keys' words at Hy4's geometry (64 fresh groups after 4,309 and 8,236 kept, first pools, odd counts); red: the slot sum reversed, the rope late, the prefix row" {
    if (gt.skip()) return error.SkipZigTest;
    const mode = try tf32();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const c = try packConfig();
    const hd: usize = c.idx_head_dim;
    const r: usize = c.idx_ratio;
    try testing.expectEqual(@as(usize, 128), hd);
    var store = Graph.init(gpa, stream());
    defer store.deinit();
    const mk = struct {
        fn f(al: Allocator, gs: *Graph, n: usize, k: usize, seed: u64, scale: f32, shift: f32) !Array {
            const v = try al.alloc(f32, n * k);
            fill(v, seed, scale);
            for (v) |*x| x.* += shift;
            return gs.fromSlice(f32, v, if (n == 1) &.{@intCast(k)} else &.{ @intCast(n), @intCast(k) });
        }
    }.f;
    var ix: model.Indexer = .{ .q = .{}, .hw = .{}, .tk = .{}, .tk_norm = .{}, .kv = try mk(a, &store, hd, hd, 51, 0.12, 0), .kg = try mk(a, &store, hd, hd, 52, 0.12, 0), .ape = try mk(a, &store, r, hd, 53, 0.5, 0), .key_norm = try mk(a, &store, 1, hd, 54, 0.2, 1) };
    try ops.evalMany(&.{ ix.kv, ix.kg, ix.ape, ix.key_norm });
    const taken = idx_sel.s2Device();
    const p0 = idx_sel.poolf_runs;
    const Case = struct { lo: usize, nf: usize };
    const cases = [_]Case{ .{ .lo = 4309, .nf = 64 }, .{ .lo = 8236, .nf = 64 }, .{ .lo = 0, .nf = 1 }, .{ .lo = 0, .nf = 64 }, .{ .lo = 4308, .nf = 65 }, .{ .lo = 37, .nf = 3 } };
    var words: usize = 0;
    var bad: usize = 0;
    var red = [3]usize{ 0, 0, 0 };
    for (cases, 0..) |cs, ci| {
        var g = Graph.init(gpa, stream());
        defer g.deinit();
        const tks = try mk(a, &g, (cs.lo + cs.nf) * r, hd, 60 + ci, 1.0, 0);
        const st = try mk(a, &g, cs.lo + cs.nf + 2, hd, 70 + ci, 1.0, 0);
        const rows = try g.sliceAxis(tks, 0, @intCast(cs.lo * r), @intCast((cs.lo + cs.nf) * r));
        const lo: c_int = @intCast(cs.lo);
        const fresh = try model.groupKeysAt(&c, &g, &ix, rows, lo);
        const want = try readF32(a, &g, if (cs.lo == 0) fresh else try g.concat(&.{ try g.sliceAxis(st, 0, 0, lo), fresh }, 0));
        const call = struct {
            fn f(gr: *Graph, cf: *const config.Config, ixx: *const model.Indexer, s: Array, l: c_int, rw: Array) !?Array {
                return idx_sel.poolKeys(gr, if (l > 0) s else null, l, rw, ixx.kv, ixx.kg, ixx.ape, ixx.key_norm, cf.rms_norm_eps, cf.theta_indexed, @intCast(cf.idx_ratio), @intCast(cf.qk_rope));
            }
        }.f;
        const got = try call(&g, &c, &ix, st, lo, rows);
        if (!taken) {
            try testing.expect(got == null);
            continue;
        }
        const gw = try readF32(a, &g, got orelse return error.PoolDeclined);
        if (gw.len != want.len) return error.PoolShape;
        words += want.len;
        bad += try pf_test.bitDiff(want, gw);
        defer idx_sel.pool_fault = .none;
        for ([_]idx_sel.PoolFault{ .sum_order, .rope_pos, .prefix_row }, 0..) |f, fi| {
            if (f == .prefix_row and cs.lo == 0) continue;
            idx_sel.pool_fault = f;
            red[fi] += try pf_test.bitDiff(want, try readF32(a, &g, (try call(&g, &c, &ix, st, lo, rows)).?));
            idx_sel.pool_fault = .none;
        }
    }
    const runs = idx_sel.poolf_runs - p0;
    std.debug.print("hy4f gpu: idxsel idxpoolf (TF32 {s}, launch taken {any}): {d} of {d} words differ from groupKeysAt and the concat (red: slot sum reversed {d}, rope late {d}, prefix row {d}); {d} launches\n", .{ mode, taken, bad, words, red[0], red[1], red[2], runs });
    try testing.expectEqual(@as(usize, 0), bad);
    if (taken) {
        try testing.expect(words > 0 and red[0] > 0 and red[1] > 0 and red[2] > 0);
    } else try testing.expectEqual(@as(u64, 0), runs);
}

// Through the model (idx_poolf): the six-layer pack at Hy4's attention geometry with the served selection's
// options (idx_cache, attn_sparse, pf_host, verify_idx, idx_kernels, a 1-group pool
// floor so the fixture's few groups re-pool): the forward's logits over a whole prompt, chunks, decode and a rolled-back
// verify with the option on equal them off word for word, the launch taken (TF32 on); red: the rope one group late
// moves them. TF32 off: not taken (asserted), the same logits.
test "hy4f gpu: idxsel idxpoolf: idx_poolf through the model gives the option-off logits word for word (six-layer pack at Hy4's attention geometry, the served selection options); red: the rope late" {
    if (gt.skip()) return error.SkipZigTest;
    const mode = try tf32();
    var ja = std.heap.ArenaAllocator.init(gpa);
    defer ja.deinit();
    const p = try gt.Proof.open(try gt.swapJson(ja.allocator(), pf_test.six_json, &gt.hy4_attention), true);
    defer p.deinit();
    const m = &gt.loaded(p).m;
    m.cfg.idx_cache = true;
    m.idx_pool_groups = 1;
    m.idx_kernels = true;
    m.attn_sparse = true;
    m.pf_host = true;
    m.verify_idx = true;
    defer {
        m.cfg.idx_poolf = false;
        idx_sel.pool_fault = .none;
    }
    m.cfg.idx_poolf = false;
    const off = try schedule(p);
    defer gpa.free(off);
    const r0 = idx_sel.poolf_runs;
    m.cfg.idx_poolf = true;
    const on = try schedule(p);
    defer gpa.free(on);
    const runs = idx_sel.poolf_runs - r0;
    idx_sel.pool_fault = .rope_pos;
    const red = try schedule(p);
    defer gpa.free(red);
    idx_sel.pool_fault = .none;
    const d = bitsDiffer(off, on);
    const dr = bitsDiffer(off, red);
    std.debug.print("hy4f gpu: idxsel idxpoolf forward (TF32 {s}): {d} of {d} logits differ with idx_poolf ({d} launches); red, rope late: {d} differ\n", .{ mode, d, off.len, runs, dr });
    try testing.expectEqual(@as(usize, 0), d);
    if (idx_sel.s2Device()) {
        try testing.expect(runs > 0 and dr > 0);
    } else try testing.expectEqual(@as(u64, 0), runs);
}

// The bundle through the model (idx_s2, idx_qbf16 and idx_poolf together, as the plugin serves them): the
// six-layer pack at Hy4's attention geometry with q_lora 64 and bf16 indexer q weights (both arms), the served
// selection's options: the forward's logits with all three on equal them all off word for word, each launch taken
// (TF32 on). TF32 off: none taken (asserted), the same logits.
test "hy4f gpu: idxsel idxs2 idxqbf16 idxpoolf: the three options together through the model give the options-off logits word for word" {
    if (gt.skip()) return error.SkipZigTest;
    const mode = try tf32();
    var ja = std.heap.ArenaAllocator.init(gpa);
    defer ja.deinit();
    const swaps = gt.hy4_attention ++ [_][2][]const u8{.{ "\"q_lora_rank\":16", "\"q_lora_rank\":64" }};
    const p = try gt.Proof.open(try gt.swapJson(ja.allocator(), pf_test.six_json, &swaps), true);
    defer p.deinit();
    const m = &gt.loaded(p).m;
    var keep = Graph.init(gpa, stream());
    defer keep.deinit();
    for (m.layers) |*ly| if (ly.attn.indexer) |*ix| {
        const r16 = try keep.astype(ix.q, .bfloat16);
        ix.q = try keep.contiguous(try keep.astype(r16, .float32));
        ix.q16 = try keep.contiguous(try keep.transpose(r16, &.{ 1, 0 }));
        try ops.evalMany(&.{ ix.q, ix.q16 });
    };
    m.cfg.idx_cache = true;
    m.idx_pool_groups = 1;
    m.idx_kernels = true;
    m.attn_sparse = true;
    m.pf_host = true;
    m.verify_idx = true;
    const set = struct {
        fn f(mm: *model.Model, on: bool) void {
            mm.cfg.idx_s2 = on;
            mm.cfg.idx_qbf16 = on;
            mm.cfg.idx_poolf = on;
        }
    }.f;
    defer set(m, false);
    set(m, false);
    const off = try schedule(p);
    defer gpa.free(off);
    const r0 = [3]u64{ idx_sel.s2_runs, idx_sel.qbf16_runs, idx_sel.poolf_runs };
    set(m, true);
    const on = try schedule(p);
    defer gpa.free(on);
    const runs = [3]u64{ idx_sel.s2_runs - r0[0], idx_sel.qbf16_runs - r0[1], idx_sel.poolf_runs - r0[2] };
    const d = bitsDiffer(off, on);
    std.debug.print("hy4f gpu: idxsel idxbundle forward (TF32 {s}): {d} of {d} logits differ with idx_s2, idx_qbf16 and idx_poolf on ({d}, {d}, {d} launches)\n", .{ mode, d, off.len, runs[0], runs[1], runs[2] });
    try testing.expectEqual(@as(usize, 0), d);
    if (idx_sel.s2Device()) {
        try testing.expect(runs[0] > 0 and runs[1] > 0 and runs[2] > 0);
    } else try testing.expect(runs[0] == 0 and runs[1] == 0 and runs[2] == 0);
}

// ── idx_pooli (idxpooli): idx_s2's score launch on the kept buffer read whole; the forward with the keys in place ──

// Bar: at Hy4's geometry (decode and verify windows of 1 to 8 rows past 4,373 groups), `model.selectTopkOn` with
// idx_s2 on the kept buffer (the keys then 512 rows of other values, the score launch told the G it reads) gives
// the clamped idx and valid bytes of `selectTopk` on the keys alone (the bundle's path), and the score launch on
// the buffer the logits' words on the keys alone. Red: a buffer whose first row is not the keys' moves the logits (the
// launch reads the buffer it is given). TF32 off: the score launch declines (the served path on the keys' first rows).
test "hy4f gpu: idxsel idxpooli: idx_s2 reading the kept buffer whole gives the picks and logits on the keys alone at Hy4's geometry, 1 to 8 rows; red: a wrong first row" {
    if (gt.skip()) return error.SkipZigTest;
    const mode = try tf32();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var geo = try Geo.init(a);
    defer geo.store.deinit();
    var m = selModel(geo.c, true, .none);
    m.pf_host = true;
    m.verify_idx = true;
    m.cfg.idx_s2 = true;
    var slots: usize = 0;
    var bad: usize = 0;
    var words: usize = 0;
    var logit_bad: usize = 0;
    var red: usize = 0;
    for (1..9) |n| {
        var g = Graph.init(gpa, stream());
        defer g.deinit();
        const t: usize = 17492 + n;
        const in = try geo.inputs(a, &g, t - n, n, t);
        const q0: c_int = @intCast(t - n);
        const ti: c_int = @intCast(t);
        const gn = ops.shape(in.keys)[0];
        const pad = try g.mulScalar(try g.sliceAxis(in.keys, 0, 0, 512), -3.0);
        const buf = try g.concat(&.{ in.keys, pad }, 0);
        try ops.eval(buf);
        const view = try g.sliceAxis(buf, 0, 0, gn);
        const want = try selectTopk(&m, &g, &geo.ix, in.x, in.qr, in.keys, q0, ti);
        const got = try model.selectTopkOn(&m, &g, &geo.ix, in.x, in.qr, view, buf, q0, ti);
        const wi = try readI32(a, &g, want.idx);
        const wv = try readI32(a, &g, want.valid);
        const gi = try readI32(a, &g, got.idx);
        const gv = try readI32(a, &g, got.valid);
        if (wi.len != gi.len or wv.len != gv.len) return error.SelectionShape;
        slots += wi.len;
        for (wi, gi, wv, gv) |x0, x1, v0, v1| bad += @intFromBool(x0 != x1 or v0 != v1);
        if (idx_sel.s2Device()) {
            const sv = try servedLogits(&geo.c, &g, &geo.ix, in.x, in.qr, in.keys, q0);
            const lw = try readF32(a, &g, (try s2Logits(&g, sv.q, sv.w, in.keys, .none)).?);
            const lb = try readF32(a, &g, (try idx_sel.s2LogitsOn(&g, sv.q, sv.w, buf, gn, .none)).?);
            words += lw.len;
            logit_bad += try pf_test.bitDiff(lw, lb);
            const wrong = try g.concat(&.{ try g.sliceAxis(pad, 0, 0, 1), try g.sliceAxis(buf, 0, 1, gn + 512) }, 0);
            red += try pf_test.bitDiff(lw, try readF32(a, &g, (try idx_sel.s2LogitsOn(&g, sv.q, sv.w, wrong, gn, .none)).?));
        }
    }
    std.debug.print("hy4f gpu: idxsel idxpooli s2 buffer (TF32 {s}): {d} of {d} slots differ (idx or valid) from the picks on the keys alone; logits {d} of {d} words differ; red, a wrong first row: {d} differ\n", .{ mode, bad, slots, logit_bad, words, red });
    try testing.expectEqual(@as(usize, 0), bad);
    try testing.expectEqual(@as(usize, 0), logit_bad);
    if (idx_sel.s2Device()) try testing.expect(red > 0);
}

// Through the model (idx_pooli): the six-layer pack at Hy4's attention geometry, q_lora 64, bf16 indexer q
// weights, the served selection's options and the bundle (idx_s2, idx_qbf16, idx_poolf): the
// forward's logits with the keys in place equal the bundle's word for word, the in-place updates taken (both TF32
// states: the update is MLX's, the fresh groups by idx_poolf's launch with TF32 on and MLX ops off); red: the fresh groups'
// rope one group late moves them (TF32 on).
test "hy4f gpu: idxsel idxpooli: idx_pooli through the model gives the bundle's logits word for word (six-layer pack at Hy4's attention geometry, the bundle on); red: the rope late" {
    if (gt.skip()) return error.SkipZigTest;
    const mode = try tf32();
    var ja = std.heap.ArenaAllocator.init(gpa);
    defer ja.deinit();
    const swaps = gt.hy4_attention ++ [_][2][]const u8{.{ "\"q_lora_rank\":16", "\"q_lora_rank\":64" }};
    const p = try gt.Proof.open(try gt.swapJson(ja.allocator(), pf_test.six_json, &swaps), true);
    defer p.deinit();
    const m = &gt.loaded(p).m;
    var keep = Graph.init(gpa, stream());
    defer keep.deinit();
    for (m.layers) |*ly| if (ly.attn.indexer) |*ix| {
        const r16 = try keep.astype(ix.q, .bfloat16);
        ix.q = try keep.contiguous(try keep.astype(r16, .float32));
        ix.q16 = try keep.contiguous(try keep.transpose(r16, &.{ 1, 0 }));
        try ops.evalMany(&.{ ix.q, ix.q16 });
    };
    m.cfg.idx_cache = true;
    m.idx_pool_groups = 1;
    m.idx_kernels = true;
    m.attn_sparse = true;
    m.pf_host = true;
    m.verify_idx = true;
    m.cfg.idx_s2 = true;
    m.cfg.idx_qbf16 = true;
    m.cfg.idx_poolf = true;
    defer {
        m.cfg.idx_pooli = false;
        m.cfg.idx_s2 = false;
        m.cfg.idx_qbf16 = false;
        m.cfg.idx_poolf = false;
        idx_sel.pool_fault = .none;
    }
    m.cfg.idx_pooli = false;
    const off = try schedule(p);
    defer gpa.free(off);
    const ups0 = model.pooli_updates;
    m.cfg.idx_pooli = true;
    const on = try schedule(p);
    defer gpa.free(on);
    const ups = model.pooli_updates - ups0;
    idx_sel.pool_fault = .rope_pos;
    const red = try schedule(p);
    defer gpa.free(red);
    idx_sel.pool_fault = .none;
    const d = bitsDiffer(off, on);
    const dr = bitsDiffer(off, red);
    std.debug.print("hy4f gpu: idxsel idxpooli forward (TF32 {s}): {d} of {d} logits differ with idx_pooli ({d} in-place updates); red, rope late: {d} differ\n", .{ mode, d, off.len, ups, dr });
    try testing.expectEqual(@as(usize, 0), d);
    try testing.expect(ups > 0);
    if (idx_sel.s2Device()) try testing.expect(dr > 0);
}

// ── host-side oracles and the served paths' entries on a plain key set ──

/// The tokens queries from `qpos0` may read on an indexed layer past the threshold by their `logits` `[n, G]`, as an
/// `[n, t]` bool mask (causality is the caller's): each query's own group, and the top `group_topk - 1` of the complete
/// groups before it (`_indexer_groups`).
fn maskFromLogits(c: *const config.Config, g: *Graph, logits: Array, qpos0: c_int, t: c_int) !Array {
    return model.maskFromTop(c, g, try model.topFromLogits(c, g, logits, qpos0), t, 0, t);
}

/// `model.selectTopkOn` on the keys alone (no kept buffer).
fn selectTopk(m: *const model.Model, g: *Graph, ix: *const model.Indexer, x: Array, q_resid: Array, keys: Array, qpos0: c_int, t: c_int) !model.Picks {
    return model.selectTopkOn(m, g, ix, x, q_resid, keys, null, qpos0, t);
}

/// `idx_sel.s2LogitsOn` over every row of `keys`.
fn s2Logits(g: *Graph, q: Array, w: Array, keys: Array, fault: idx_sel.S2Fault) !?Array {
    return idx_sel.s2LogitsOn(g, q, w, keys, null, fault);
}

/// MLX's GPU sort order of a score as an unsigned key (kernels/idx_topk_header.metal), for host-side oracles: the key
/// grows with the score, -0.0 equals 0.0, a NaN is below every number.
fn scoreKey(x: f32) u32 {
    if (std.math.isNan(x)) return 0;
    const u: u32 = @bitCast(if (x == 0) @as(f32, 0) else x);
    return if (u & 0x8000_0000 != 0) ~u else u | 0x8000_0000;
}

test "hy4f idxsel: the score key keeps MLX's sort order: it grows with the score, -0.0 equals 0.0, a NaN ranks below -inf" {
    const xs = [_]f32{ -std.math.inf(f32), -3.0e38, -1, -1e-40, 0, 1e-40, 0.5, 1, 3.0e38, std.math.inf(f32) };
    for (xs[0 .. xs.len - 1], xs[1..]) |a, b| try testing.expect(scoreKey(a) < scoreKey(b));
    try testing.expectEqual(scoreKey(0.0), scoreKey(-0.0));
    try testing.expect(scoreKey(std.math.nan(f32)) < scoreKey(-std.math.inf(f32)));
}

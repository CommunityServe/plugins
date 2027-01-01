//! The index scores' top-k picks and the candidate source's blocks.
//!
//! A row of up to `route_ept` scores a thread is one threadgroup's registers. A longer one is first reduced to its
//! candidate blocks (a block's value is its largest score): a pick lies among the K + 1 best blocks, so the picks come
//! from the keys of the KBLK best blocks. The candidate source keeps KB of them for the later index layers, whose
//! scores arrive gathered to them (`cand`); a row beyond one threadgroup's blocks is cut in chunks and merged.
//! A prompt launch's rows take the same routes for their picks (`selectWide`): the kernels run a threadgroup a row,
//! so the row count is the grid's height.
//! copied_from: mlx-serve src/plugins/deepseek_v41/decode/topk.zig at 60ae12c3 (trimmed).

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const kernelSource = @import("../../kernel_text.zig").source;
const dsv41 = @import("../deepseek_v41.zig");
const decode = @import("decode.zig");

const A = mlx.mlx_array;
const none: A = .{ .ctx = null };
const Scope = dsv41.Scope;
const testing = std.testing;

pub const HEADER = kernelSource("plugins/deepseek_v41/kernels/dec_topk_header.metal");
pub const PICK_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_topk.metal");
pub const BLOCKS_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_topk_blocks.metal");
pub const CHUNK_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_topk_chunk.metal");
pub const MERGE_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_topk_merge.metal");

const pick_ins = [_][*:0]const u8{ "scores", "meta", "cand" };
const scores_ins = [_][*:0]const u8{ "scores", "meta" };
const merge_ins = [_][*:0]const u8{ "scores", "meta", "ck", "cid" };
const pick_outs = [_][*:0]const u8{"picks"};
const blocks_outs = [_][*:0]const u8{ "picks", "cand" };
const chunk_outs = [_][*:0]const u8{ "ck", "cid" };

/// The most elements a threadgroup selects among: `dec_scan` counts ties and keys above in 16 bits each.
const max_elements: usize = 65535;
/// Registers per thread an instantiation holds: scores in a pick, blocks in a whole-row or chunk launch, pairs in a merge.
const max_ept: usize = 64;
/// Scores a thread holds before a plain row goes the way of its blocks.
const route_ept: usize = 16;
/// Blocks a thread holds in a whole-row launch: more when it makes the candidate blocks, whose chunks cost as much as
/// the row; the picks' alone are cheaper cut across threadgroups.
const whole_bpt_cand: usize = 16;
const whole_bpt_picks: usize = 4;
/// Blocks a chunk covers when it selects the KB best; the picks' route cuts a row in `max_chunks` chunks at most.
const chunk_blocks_cand: usize = 16384;
/// Chunks a row may have: the longest row is `max_chunks * chunk_blocks_cand * bs` scores, beyond it the caller's chain.
const max_chunks: usize = 8;
/// The most rows a prompt launch brings (`selectWide`): a chunk half's. A wider call keeps the caller's chain.
pub const wide_rows: usize = 16384;

/// The model's shapes: picks a row, keys a block, blocks the candidate source keeps.
pub const Geom = struct {
    k: usize = 512,
    bs: usize = 8,
    kb: usize = 2048,

    pub fn of(m: *const dsv41.Dsv41Model) Geom {
        return .{ .k = m.cfg.dsv4_index_topk, .bs = m.cfg.dsv41_candidate_block_size, .kb = m.cfg.dsv41_candidate_topk_blocks };
    }
};

pub const Kernels = struct {
    pick: mlx.mlx_fast_metal_kernel,
    blocks: mlx.mlx_fast_metal_kernel,
    chunk: mlx.mlx_fast_metal_kernel,
    merge: mlx.mlx_fast_metal_kernel,
    /// Threads a threadgroup: what the pipelines were granted (`probe`).
    tg: c_int = 1024,
    /// Stands in for the `cand` a direct pick never reads.
    absent: A,

    pub fn build() !Kernels {
        const b = dsv41.buildKernel;
        const single = try b("dsv41tp_dec_topk", &pick_ins, &pick_outs, PICK_SOURCE, HEADER);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(single);
        const whole = try b("dsv41tp_dec_topk_blocks", &scores_ins, &blocks_outs, BLOCKS_SOURCE, HEADER);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(whole);
        const chunk = try b("dsv41tp_dec_topk_chunk", &scores_ins, &chunk_outs, CHUNK_SOURCE, HEADER);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(chunk);
        const merge = try b("dsv41tp_dec_topk_merge", &merge_ins, &blocks_outs, MERGE_SOURCE, HEADER);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(merge);
        return .{ .pick = single, .blocks = whole, .chunk = chunk, .merge = merge, .absent = mlx.mlx_array_new_data(&[_]i32{0}, &[_]c_int{1}, 1, .int32) };
    }

    pub fn deinit(k: *Kernels) void {
        for ([_]mlx.mlx_fast_metal_kernel{ k.pick, k.blocks, k.chunk, k.merge }) |x| _ = mlx.mlx_fast_metal_kernel_free(x);
        _ = mlx.mlx_array_free(k.absent);
    }
};

/// One call: the scores `[R, n]` f32 of rows at positions p0.. (a row r sees the ids below (p0 + r + 1) / ratio), or with
/// `cand` (the candidate source's blocks `[R, kb]` i32) the `[R, kb * bs]` scores gathered to those blocks.
/// `made`: this is the candidate source, which also returns its blocks when it has more than `kb`.
pub const Args = struct { scores: A, cand: A = none, p0: usize, ratio: usize, made: bool = false };

/// `picks` `[R, k]` i32: ids ascending (ties to the lower id), -1 past a row's reach and as padding. `cand` `[R, kb]`
/// i32: the candidate blocks ascending, -1 padded; `none` unless made.
pub const Out = struct { picks: A, cand: A = none };

/// The longest row whose picks are taken straight from its scores.
pub fn registers(k: *const Kernels) usize {
    return route_ept * @as(usize, @intCast(k.tg));
}

fn pow2Ceil(x: usize) usize {
    return std.math.ceilPowerOfTwo(usize, @max(x, 1)) catch unreachable;
}

fn ceilDiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

const OutSpec = struct { shape: [3]c_int = .{ 0, 0, 0 }, ndim: usize = 0, dt: mlx.mlx_dtype = .int32 };
const Targ = struct { name: [*:0]const u8, v: union(enum) { int: c_int, flag: bool } };

/// One launch as the wrapper and the kernel contract both read it.
const Plan = struct {
    /// Threads in x and y; the threadgroup is `tg` wide.
    threads: [2]usize,
    tg: usize,
    outs: [2]OutSpec,
    n_outs: usize,
    targs: [6]Targ,
    n_targs: usize,
};

fn int(name: [*:0]const u8, v: usize) Targ {
    return .{ .name = name, .v = .{ .int = ci(v) } };
}

fn shape2(a: usize, b: usize, dt: mlx.mlx_dtype) OutSpec {
    return .{ .shape = .{ ci(a), ci(b), 0 }, .ndim = 2, .dt = dt };
}

fn shape3(a: usize, b: usize, c: usize, dt: mlx.mlx_dtype) OutSpec {
    return .{ .shape = .{ ci(a), ci(b), ci(c) }, .ndim = 3, .dt = dt };
}

/// A row in registers: `n` scores, or with `gather` the slots of the candidate blocks.
fn pickPlan(g: Geom, tg: usize, rows: usize, n: usize, gather: bool) ?Plan {
    const ept = pow2Ceil(ceilDiv(n, tg));
    if (ept > max_ept or n > max_elements) return null;
    return .{
        .threads = .{ tg, rows },
        .tg = tg,
        .outs = .{ shape2(rows, g.k, .int32), .{} },
        .n_outs = 1,
        .targs = .{ int("TG", tg), int("EPT", ept), int("K", g.k), int("BS", g.bs), int("KB", g.kb), .{ .name = "GATHER", .v = .{ .flag = gather } } },
        .n_targs = 6,
    };
}

/// The blocks a whole-row launch of `kbl` best blocks covers.
fn wholeBlocks(kbl: usize, tg: usize) usize {
    return (if (kbl >= 1024) whole_bpt_cand else whole_bpt_picks) * tg;
}

/// A row of up to `wholeBlocks`: the `kbl` best blocks and the picks in one threadgroup.
fn wholePlan(g: Geom, tg: usize, rows: usize, n: usize, kbl: usize) ?Plan {
    const nblk = ceilDiv(n, g.bs);
    if (nblk > wholeBlocks(kbl, tg)) return null;
    return .{
        .threads = .{ tg, rows },
        .tg = tg,
        .outs = .{ shape2(rows, g.k, .int32), shape2(rows, kbl, .int32) },
        .n_outs = 2,
        .targs = .{ int("TG", tg), int("K", g.k), int("KBLK", kbl), int("BS", g.bs), int("BPT", pow2Ceil(ceilDiv(nblk, tg))), .{ .name = "", .v = .{ .int = 0 } } },
        .n_targs = 5,
    };
}

const Long = struct { chunk: Plan, merge: Plan, chunks: usize, per_chunk: usize };

/// A longer row: a threadgroup a chunk of blocks selects its `kbl` best, one a row merges the chunks.
fn longPlans(g: Geom, tg: usize, rows: usize, n: usize, kbl: usize) ?Long {
    const nblk = ceilDiv(n, g.bs);
    const per = if (kbl >= 1024) chunk_blocks_cand else std.math.clamp(pow2Ceil(ceilDiv(nblk, max_chunks)), tg, chunk_blocks_cand);
    const chunks = ceilDiv(nblk, per);
    // The merge holds the chunks' pairs; 16 a thread compiles to a pipeline the offline limits measure at 64 threads (17: 512).
    const held = ceilDiv(pow2Ceil(chunks) * kbl, tg);
    const ept = if (held == 16 and kbl >= 1024) 17 else held;
    if (chunks > max_chunks or ept > max_ept or per % tg != 0 or chunks * kbl > max_elements) return null;
    const none_t: Targ = .{ .name = "", .v = .{ .int = 0 } };
    return .{
        .chunks = chunks,
        .per_chunk = per,
        .chunk = .{
            .threads = .{ chunks * tg, rows },
            .tg = tg,
            .outs = .{ shape3(rows, chunks, kbl, .uint32), shape3(rows, chunks, kbl, .int32) },
            .n_outs = 2,
            .targs = .{ int("TG", tg), int("K", g.k), int("KBLK", kbl), int("BS", g.bs), int("BPT", per / tg), none_t },
            .n_targs = 5,
        },
        .merge = .{
            .threads = .{ tg, rows },
            .tg = tg,
            .outs = .{ shape2(rows, g.k, .int32), shape2(rows, kbl, .int32) },
            .n_outs = 2,
            .targs = .{ int("TG", tg), int("K", g.k), int("KBLK", kbl), int("BS", g.bs), int("EPT", ept), none_t },
            .n_targs = 5,
        },
    };
}

/// The picks (and candidates) of a decode call; null where no instantiation covers the shape.
pub fn select(sc: *Scope, m: *const dsv41.Dsv41Model, k: *const Kernels, a: Args) !?Out {
    return selectG(sc, Geom.of(m), k, a);
}

pub fn selectG(sc: *Scope, g: Geom, k: *const Kernels, a: Args) !?Out {
    return selectRows(sc, g, k, a, decode.max_rows);
}

/// The picks `[R, k]` of a prompt launch's rows from their scores `[R, n]`, up to `wide_rows` rows: `select`'s picks
/// by its routes that make no candidate blocks, each reading a score once. Null where no instantiation covers `n`.
pub fn selectWide(sc: *Scope, m: *const dsv41.Dsv41Model, k: *const Kernels, scores: A, p0: usize, ratio: usize) !?A {
    return selectWideG(sc, Geom.of(m), k, scores, p0, ratio);
}

pub fn selectWideG(sc: *Scope, g: Geom, k: *const Kernels, scores: A, p0: usize, ratio: usize) !?A {
    const out = (try selectRows(sc, g, k, .{ .scores = scores, .p0 = p0, .ratio = ratio }, wide_rows)) orelse return null;
    return out.picks;
}

fn selectRows(sc: *Scope, g: Geom, k: *const Kernels, a: Args, max_rows: usize) !?Out {
    const b = try beginRows(sc, g, k, a, max_rows) orelse return null;
    return try b.finish(sc, k);
}

/// How a call's picks are made. The rows of a call share it.
const Route = union(enum) {
    /// In registers, from the scores or the candidates' scores.
    direct: Plan,
    /// The best blocks and the picks inside them, in one launch.
    whole: Plan,
    /// The best blocks a chunk at a time, then a merge that reads them.
    long: Long,

    /// Null where no instantiation covers `n` scores a row. `gather`: they are the scores of candidate blocks. `made`: the row is the
    /// candidate source's and has more than `g.kb` blocks.
    fn of(g: Geom, tg: usize, rows: usize, n: usize, gather: bool, made: bool) ?Route {
        if (gather or (!made and n <= route_ept * tg)) return .{ .direct = pickPlan(g, tg, rows, n, gather) orelse return null };
        const kbl = if (made) g.kb else g.k + 1;
        if (wholePlan(g, tg, rows, n, kbl)) |plan| return .{ .whole = plan };
        return .{ .long = longPlans(g, tg, rows, n, kbl) orelse return null };
    }
};

/// Whether `select` takes `rows` rows of `n` scores, read off the shape alone: `gather` with candidate blocks, `made` at their source.
pub fn serves(g: Geom, k: *const Kernels, rows: usize, n: usize, gather: bool, made: bool) bool {
    if (rows < 1 or rows > decode.max_rows or n < 1 or g.k == 0 or g.k > 1024 or g.bs == 0 or g.kb == 0) return false;
    if (gather and n != g.kb * g.bs) return false;
    return Route.of(g, @intCast(k.tg), rows, n, gather, made and ceilDiv(n, g.bs) > g.kb) != null;
}

/// A call whose first launch is made: all of it, but for a long row, whose merge `finish` adds.
pub const Begun = struct {
    out: Out,
    merge: ?struct { ins: [4]A, plan: Plan, made: bool } = null,

    /// The arrays the first launch makes: a caller with several calls lets each wait for all of them.
    pub fn first(b: *Begun) [2]*A {
        return if (b.merge) |*x| .{ &x.ins[2], &x.ins[3] } else .{ &b.out.picks, &b.out.cand };
    }

    pub fn finish(b: *const Begun, sc: *Scope, k: *const Kernels) !Out {
        const x = b.merge orelse return b.out;
        const out = try run(sc, k.merge, &x.ins, x.plan);
        return .{ .picks = out[0], .cand = if (x.made) out[1] else none };
    }
};

/// `select` up to its merge.
pub fn begin(sc: *Scope, m: *const dsv41.Dsv41Model, k: *const Kernels, a: Args) !?Begun {
    return beginRows(sc, Geom.of(m), k, a, decode.max_rows);
}

fn beginRows(sc: *Scope, g: Geom, k: *const Kernels, a: Args, max_rows: usize) !?Begun {
    if (mlx.mlx_array_dtype(a.scores) != .float32) return null;
    const sh = mlx.getShape(a.scores);
    if (sh.len != 2 or sh[0] < 1 or sh[0] > max_rows or sh[1] < 1 or g.k == 0 or g.k > 1024 or g.bs == 0 or g.kb == 0) return null;
    const rows: usize = @intCast(sh[0]);
    const n: usize = @intCast(sh[1]);
    const gather = a.cand.ctx != null;
    if (gather) {
        const csh = mlx.getShape(a.cand);
        if (csh.len != 2 or csh[0] != sh[0] or csh[1] != g.kb or n != g.kb * g.bs) return null;
    }
    const made = a.made and ceilDiv(n, g.bs) > g.kb;
    const route = Route.of(g, @intCast(k.tg), rows, n, gather, made) orelse return null;
    const meta = try keep(sc, mlx.mlx_array_new_data(&[_]i32{ @intCast(a.p0), @intCast(a.ratio) }, &[_]c_int{2}, 1, .int32));
    switch (route) {
        .direct => |plan| return .{ .out = .{ .picks = (try run(sc, k.pick, &.{ a.scores, meta, if (gather) a.cand else k.absent }, plan))[0] } },
        .whole => |plan| {
            const out = try run(sc, k.blocks, &.{ a.scores, meta }, plan);
            return .{ .out = .{ .picks = out[0], .cand = if (made) out[1] else none } };
        },
        .long => |long| {
            const pairs = try run(sc, k.chunk, &.{ a.scores, meta }, long.chunk);
            return .{ .out = undefined, .merge = .{ .ins = .{ a.scores, meta, pairs[0], pairs[1] }, .plan = long.merge, .made = made } };
        },
    }
}

/// `select`'s picks where every key is a pick: a call of `rows` rows at positions p0.. over `n` keys at `ratio`, no
/// candidate blocks, `n` at most `g.k`. The direct pick keeps min(k, n) = n keys whatever their scores, so row r holds
/// the ids it reaches, (p0 + r + 1) / ratio of them, ascending, then -1. Null where `select` would not take the call.
pub fn reachPicks(sc: *Scope, g: Geom, k: *const Kernels, rows: usize, n: usize, p0: usize, ratio: usize) !?A {
    if (rows < 1 or rows > decode.max_rows or n < 1 or n > g.k or g.k > 1024 or g.bs == 0 or g.kb == 0 or ratio == 0) return null;
    const tg: usize = @intCast(k.tg);
    if (ceilDiv(n, g.bs) > g.kb or n > route_ept * tg or pickPlan(g, tg, rows, n, false) == null) return null;
    var buf: [decode.max_rows * 1024]i32 = undefined;
    for (0..rows) |r| {
        const lens = (p0 + r + 1) / ratio;
        for (buf[r * g.k ..][0..g.k], 0..) |*o, s| o.* = if (s < lens and s < n) @intCast(s) else -1;
    }
    return try keep(sc, mlx.mlx_array_new_data(&buf, &[_]c_int{ ci(rows), ci(g.k) }, 2, .int32));
}

/// One launch of `kern` on `ins`, the outputs' arrays kept by the scope.
fn run(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, ins: []const A, plan: Plan) ![2]A {
    if (@import("builtin").is_test) if (decode.stand_in) |make| {
        var buf: [512]u8 = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        try w.print("{d} {d} {d}", .{ plan.threads[0], plan.threads[1], plan.tg });
        for (plan.targs[0..plan.n_targs]) |t| try w.print(" {s}={any}", .{ t.name, t.v });
        var made: [2]A = .{ none, none };
        for (made[0..plan.n_outs], plan.outs[0..plan.n_outs], 0..) |*o, spec, i| {
            try w.print(" out{d}", .{i});
            o.* = try keep(sc, try make(ins, w.buffered(), spec.shape[0..spec.ndim], spec.dt, sc.s));
        }
        return made;
    };
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for (plan.outs[0..plan.n_outs]) |o| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &o.shape, o.ndim, o.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(plan.threads[0]), ci(plan.threads[1]), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(plan.tg), 1, 1));
    for (plan.targs[0..plan.n_targs]) |t| try mlx.check(switch (t.v) {
        .int => |v| mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t.name, v),
        .flag => |v| mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, t.name, v),
    });
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var res: [2]A = .{ none, none };
    for (res[0..plan.n_outs], 0..) |*r, i| {
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&o, ov, i));
        r.* = try keep(sc, o);
    }
    return res;
}

fn keep(sc: *Scope, x: A) !A {
    sc.items.append(sc.a, x) catch |e| {
        _ = mlx.mlx_array_free(x);
        return e;
    };
    return x;
}

/// Halves `k.tg` until the widest instantiation of every pipeline launches on this GPU (M1/M2 grant fewer than 1024).
pub fn probe(gpa: std.mem.Allocator, k: *Kernels, s: mlx.mlx_stream) !void {
    while (true) {
        probeOnce(gpa, k, s) catch |e| {
            if (e != error.MlxError or k.tg <= 64 or !mlx.takeErrorIf("Thread group size")) return e;
            k.tg = @divExact(k.tg, 2);
            continue;
        };
        return;
    }
}

fn probeOnce(gpa: std.mem.Allocator, k: *const Kernels, s: mlx.mlx_stream) !void {
    var sc = Scope.init(gpa, s);
    defer sc.deinit();
    const g: Geom = .{};
    const tg: usize = @intCast(k.tg);
    // The widest row each pipeline serves: a direct pick, the whole-row launches, the chunks and the widest merge.
    for ([_]struct { n: usize, made: bool }{
        .{ .n = route_ept * tg, .made = false },
        .{ .n = wholeBlocks(g.k + 1, tg) * g.bs, .made = false },
        .{ .n = wholeBlocks(g.kb, tg) * g.bs, .made = true },
        .{ .n = max_chunks * chunk_blocks_cand * g.bs, .made = true },
        .{ .n = max_chunks * chunk_blocks_cand * g.bs, .made = false },
    }) |c| {
        const x = try zeros(&sc, &.{ 1, ci(c.n) }, .float32);
        const out = (try selectG(&sc, g, k, .{ .scores = x, .p0 = c.n - 1, .ratio = 1, .made = c.made })) orelse continue;
        try dsv41.evalAll(&.{out.picks});
    }
    const x = try zeros(&sc, &.{ 1, ci(g.kb * g.bs) }, .float32);
    const cand = try zeros(&sc, &.{ 1, ci(g.kb) }, .int32);
    if (try selectG(&sc, g, k, .{ .scores = x, .cand = cand, .p0 = g.kb * g.bs, .ratio = 1 })) |out| try dsv41.evalAll(&.{out.picks});
}

fn zeros(sc: *Scope, shape: []const c_int, dt: mlx.mlx_dtype) !A {
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&o, shape.ptr, shape.len, dt, sc.s));
    return keep(sc, o);
}

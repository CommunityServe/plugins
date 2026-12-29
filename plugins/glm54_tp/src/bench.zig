//! How long one Mac's part of a token takes, on a few layers of a real pack and without the wire. Runs only when
//! `GLM54_BENCH` names a pack folder (`tools/bench_pack.py` makes one): `gpu-test`'s program, started by hand.
//! Each sum is a copy on the CPU's stream, so the GPU hands over and waits as it does in a group.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const driver = kit.bases.trunk;
const Graph = kit.mlx_ops.Graph;
const root = @import("../plugin.zig");
const load = @import("load.zig");
const forward = @import("forward.zig");
const sparse = @import("sparse.zig");
const testing = std.testing;

const Array = mlx.mlx_array;

const Wireless = struct {
    cpu: mlx.mlx_stream,
    /// Hands each sum's part straight back: what is left is the GPU's own work.
    none: bool = false,

    fn ops(w: *Wireless) abi.DistOps {
        return .{ .ctx = w, .rank = 0, .world_size = 2, .all_sum = &sum, .all_gather = &gather };
    }

    fn copied(ctx: ?*anyopaque, x: abi.Array, times: usize, out: *abi.Array) !void {
        const w: *Wireless = @ptrCast(@alignCast(ctx.?));
        var g = Graph.init(testing.allocator, w.cpu);
        defer g.deinit();
        const own: Array = .{ .ctx = x.ctx };
        if (w.none and times == 1) {
            var same = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&same, own));
            out.* = .{ .ctx = same.ctx };
            return;
        }
        // Both halves of a gather, or a sum's own part. The tokens this gives are not the model's.
        const y = if (times == 2) try g.concat(&.{ own, own }, 0) else try g.addScalar(own, 0);
        out.* = .{ .ctx = g.escape(y).ctx };
    }

    fn sum(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        copied(ctx, x, 1, out) catch |e| return .named(.failed, @errorName(e));
        return .ok;
    }

    fn gather(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        copied(ctx, x, 2, out) catch |e| return .named(.failed, @errorName(e));
        return .ok;
    }
};

fn setting(name: [*:0]const u8, default: usize) usize {
    const v = std.c.getenv(name) orelse return default;
    return std.fmt.parseUnsigned(usize, std.mem.span(v), 10) catch default;
}

fn now() u64 {
    return std.c.mach_absolute_time();
}

// The selector's parts alone, on rows drawn at random and without a pack: `GLM54_BENCH_PICKER` names no model.
test "bench: the token selector's launches" {
    if (setting("GLM54_BENCH_PICKER", 0) == 0) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const times = 6;
    for ([_]c_int{ 5000, 12000, 20000, 60000, 150000, 300000 }) |held| {
        for ([_]c_int{ 1, 4, 8, 64, 512 }) |n| {
            if (n < setting("GLM54_BENCH_FROM", 0)) continue;
            var g = Graph.init(testing.allocator, s);
            defer g.deinit();
            const drawn = struct {
                fn go(b: *Graph, shape: []const c_int, to: mlx.mlx_dtype) !Array {
                    const x = try b.astype(try b.call(mlx.mlx_random_normal, .{ shape.ptr, shape.len, .float32, 0, 1, Array{} }), to);
                    try mlx.check(mlx.mlx_array_eval(x));
                    return x;
                }
            }.go;
            const q = try drawn(&g, &.{ n, 32, 128 }, .bfloat16);
            const w = try drawn(&g, &.{ n, 32 }, .float32);
            const keys = try drawn(&g, &.{ held, 128 }, .bfloat16);
            const counts = try g.arange(@floatFromInt(held - n + 1), @floatFromInt(held + 1), 1, .int32);
            const zero = try g.zeros(&.{n}, .int32);
            // Each launch waits for the one before it.
            var ms: [2]f64 = undefined;
            var ids: Array = undefined;
            const sheet = (try sparse.scores(&g, q, w, keys, held - n)).?;
            try mlx.check(mlx.mlx_array_eval(sheet));
            for (&ms, 0..) |*t, part| for (0..2) |_| {
                const from = now();
                var after = zero;
                for (0..times) |_| {
                    if (part == 0) {
                        const y = (try sparse.scores(&g, q, try g.add(w, try g.expandDims(try g.astype(after, .float32), 1)), keys, held - n)).?;
                        after = try g.astype(try g.mulScalar(try g.reshape(try g.sliceAxis(y, 1, 0, 1), &.{n}), 0), .int32);
                    } else {
                        ids = try sparse.top(&g, sheet, try g.add(counts, after), 2048);
                        after = try g.sub(try g.reshape(try g.sliceAxis(ids, 1, 0, 1), &.{n}), try g.reshape(try g.sliceAxis(ids, 1, 0, 1), &.{n}));
                    }
                }
                try mlx.check(mlx.mlx_array_eval(after));
                t.* = Clock.ms(now() - from) / times;
            };
            std.debug.print("held {d}, {d} rows: scores {d:.3} ms, picks {d:.3} ms\n", .{ held, n, ms[0], ms[1] });
        }
    }
}

// Sparse attention alone, on rows drawn at random and as many keys as the loop's second pass reads.
test "bench: sparse attention's launches" {
    if (setting("GLM54_BENCH_ATTEND", 0) == 0) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const times = 8;
    const held = 100000;
    for ([_]c_int{ 1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128 }) |n| {
        var g = Graph.init(testing.allocator, s);
        defer g.deinit();
        const drawn = struct {
            fn go(b: *Graph, shape: []const c_int) !Array {
                return b.astype(try b.call(mlx.mlx_random_normal, .{ shape.ptr, shape.len, .float32, 0, 1, Array{} }), .bfloat16);
            }
        }.go;
        const q = try drawn(&g, &.{ 32, n, 576 });
        const keys: sparse.Store = .{ .latent = try drawn(&g, &.{ held, 576 }), .rot = null };
        const ids = try g.astype(try g.mulScalar(try g.call(mlx.mlx_random_uniform, .{ try g.scalar(0, .float32), try g.scalar(held, .float32), &[_]c_int{ n, 2176 }, 2, .float32, Array{} }), 1), .int32);
        for ([_]Array{ q, keys.latent, ids }) |x| try mlx.check(mlx.mlx_array_eval(x));
        std.debug.print("held {d}, {d} rows:", .{ held, n });
        const usual = [3]c_int{ sparse.split_rows, sparse.split_span, sparse.split_heads };
        defer sparse.split_rows, sparse.split_span, sparse.split_heads = usual;
        // Tiles and heads a threadgroup; none is a row's keys whole.
        for ([_][2]c_int{ .{ 0, 32 }, .{ 1, 32 }, .{ 2, 32 }, .{ 4, 32 }, .{ 1, 16 }, .{ 2, 16 }, .{ 4, 16 } }) |how| {
            const span, sparse.split_heads = how;
            sparse.split_rows = if (span == 0) 0 else n;
            sparse.split_span = span;
            var best: f64 = 1e9;
            for (0..4) |_| {
                var h = Graph.init(testing.allocator, s);
                defer h.deinit();
                const from = now();
                // Each launch waits for the one before it.
                var x = q;
                for (0..times) |_| {
                    const y = try sparse.attend(&h, x, keys, null, ids, 0.05);
                    x = try h.add(q, try h.mulScalar(try h.sliceAxis(y, 2, 0, 1), 0));
                }
                try mlx.check(mlx.mlx_array_eval(x));
                best = @min(best, Clock.ms(now() - from) / times);
            }
            std.debug.print("  {d}x{d}: {d:.3}", .{ span, sparse.split_heads, best });
        }
        std.debug.print("\n", .{});
    }
}

test "bench: products alone" {
    if (setting("GLM54_BENCH_PRODUCTS", 0) == 0) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    // Rows, inner size, columns: the last two are the selector's own shape, in parts that fit.
    for ([_][3]c_int{ .{ 8192, 8192, 8192 }, .{ 8192, 1024, 8192 }, .{ 16384, 128, 16384 }, .{ 16384, 128, 32768 } }) |x| {
        var g = Graph.init(testing.allocator, s);
        defer g.deinit();
        const a = try g.astype(try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ x[0], x[1] }, 2, .float32, 0, 1, Array{} }), .bfloat16);
        const b = try g.astype(try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ x[1], x[2] }, 2, .float32, 0, 1, Array{} }), .bfloat16);
        for ([_]Array{ a, b }) |y| try mlx.check(mlx.mlx_array_eval(y));
        var best: f64 = 1e9;
        for (0..12) |_| {
            var h = Graph.init(testing.allocator, s);
            defer h.deinit();
            const from = now();
            try mlx.check(mlx.mlx_array_eval(try h.matmul(a, b)));
            best = @min(best, Clock.ms(now() - from));
        }
        const work = 2 * @as(f64, @floatFromInt(x[0])) * @as(f64, @floatFromInt(x[1])) * @as(f64, @floatFromInt(x[2]));
        std.debug.print("held {any}: {d:.2} ms, {d:.1} T/s\n", .{ x, best, work / best / 1e9 });
    }
}

test "bench: a written token's local time" {
    const dir = std.mem.span(std.c.getenv("GLM54_BENCH") orelse return error.SkipZigTest);
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var wire: Wireless = .{ .cpu = mlx.mlx_default_cpu_stream_new(), .none = setting("GLM54_BENCH_NOSUM", 0) == 1 };
    defer _ = mlx.mlx_stream_free(wire.cpu);
    const a = testing.allocator;
    var folder = try std.Io.Dir.cwd().openDir(testing.io, dir, .{});
    defer folder.close(testing.io);
    const json = try folder.readFileAlloc(testing.io, "config.json", a, .limited(1 << 22));
    defer a.free(json);
    const drafts = setting("GLM54_BENCH_DRAFTS", 0) == 1;
    var files: [3]kit.sdk.fixture.File = undefined;
    files[0] = .{ .name = "config.json", .bytes = json };
    var n_files: usize = 1;
    const blocks = if (folder.access(testing.io, root.config.scales_shard, .{})) |_| true else |_| false;
    for ([_][]const u8{ root.config.draft_shard, root.config.scales_shard }, [_]bool{ drafts, blocks }) |name, there| if (there) {
        files[n_files] = .{ .name = name, .bytes = "" };
        n_files += 1;
    };
    const mem: kit.sdk.fixture.MemDir = .{ .files = files[0..n_files] };
    const pd = mem.packDir();
    var t: driver.Trunk = .{ .table = &root.table, .s = s };
    try testing.expect(root.table.parse(&pd, .of(json), .{}, null, false, &t.parsed).isOk());
    t.model = try root.loadModel(&.{ .model_dir = .of(dir), .dir = &pd, .parsed = &t.parsed }, s, wire.ops());
    defer t.close(true);
    const c = root.config.of(&t.parsed);
    std.debug.print("compact scales: {}\n", .{c.blocks});

    const limits = &@as(*root.Model, @ptrCast(@alignCast(t.model))).m.limits;
    limits.sorted = @intCast(setting("GLM54_BENCH_SORTED", 72));
    limits.combined = setting("GLM54_BENCH_COMBINED", 1) == 1;
    limits.weighed = setting("GLM54_BENCH_WEIGHED", 1) == 1;
    limits.share = @intCast(setting("GLM54_BENCH_SHARE", 32768));
    sparse.split_rows = @intCast(setting("GLM54_BENCH_SPLIT", @intCast(sparse.split_rows)));
    sparse.split_span = @intCast(setting("GLM54_BENCH_SPAN", @intCast(sparse.split_span)));
    sparse.split_heads = @intCast(setting("GLM54_BENCH_HEADS", @intCast(sparse.split_heads)));
    limits.single = setting("GLM54_BENCH_SINGLE", 0) == 1;
    limits.few = @intCast(setting("GLM54_BENCH_FEW", 8));
    limits.fetch = @intCast(setting("GLM54_BENCH_FETCH", 9216));
    // A prompt's launches in smaller parts: how far each limit is halved.
    limits.attention >>= @intCast(setting("GLM54_BENCH_HALVE_A", 0));
    limits.index >>= @intCast(setting("GLM54_BENCH_HALVE_I", 0));
    limits.picked >>= @intCast(setting("GLM54_BENCH_HALVE_P", 0));
    limits.sparse = setting("GLM54_BENCH_SPARSE", 1) == 1;
    limits.sums = @as(usize, 1) << @intCast(setting("GLM54_BENCH_SUMS", 26));
    if (setting("GLM54_BENCH_PARTS", 0) == 1) return parts(@ptrCast(@alignCast(t.model)));
    if (std.c.getenv("GLM54_BENCH_EXPERTS")) |f| return experts(a, @ptrCast(@alignCast(t.model)), std.mem.span(f));
    if (setting("GLM54_BENCH_WIDE", 0) == 1) return byRows(@ptrCast(@alignCast(t.model)));

    var rng = std.Random.DefaultPrng.init(54);
    const steps = setting("GLM54_BENCH_STEPS", 60);
    const times = try a.alloc(u64, steps);
    defer a.free(times);
    if (setting("GLM54_BENCH_AGREE", 0) == 1) return agree(a, &@as(*root.Model, @ptrCast(@alignCast(t.model))).m);
    if (setting("GLM54_BENCH_SAME", 0) >= 1) return cuts(a, &t);
    if (setting("GLM54_BENCH_FORMS", 0) > 0) return forms(a, &t, setting("GLM54_BENCH_FORMS", 0));
    if (setting("GLM54_BENCH_LONG", 0) > 0) return long(a, &t, setting("GLM54_BENCH_LONG", 0));
    if (setting("GLM54_BENCH_PROMPT", 0) > 0) return prompts(a, &t, setting("GLM54_BENCH_PROMPT", 0));
    if (drafts) return rounds(a, &t, times);
    for ([_]usize{ 64, setting("GLM54_BENCH_HELD", 4096) }) |held| {
        const ids = try a.alloc(u32, held);
        defer a.free(ids);
        for (ids) |*i| i.* = rng.random().uintLessThan(u32, 150000);
        // One row is a plain token; more are a round's token and its drafts, all kept.
        for ([_]usize{ 1, 2, 3, 4, 6, 8 }) |rows| {
            if (rows > setting("GLM54_BENCH_ROWS", 1)) break;
            // Each width starts from the same tokens held.
            var cache = try driver.Cache.init(a, t.parsed.shell.num_hidden_layers);
            defer cache.deinit();
            var at: usize = 0;
            while (at < held) : (at += 2048) _ = try step(&t, &cache, ids[at..@min(held, at + 2048)]);
            var in: [8]u32 = undefined;
            for (0..steps + 8) |i| {
                for (in[0..rows]) |*x| x.* = rng.random().uintLessThan(u32, 150000);
                const took = try step(&t, &cache, in[0..rows]);
                if (i >= 8) times[i - 8] = took;
            }
            std.mem.sort(u64, times, {}, std.sort.asc(u64));
            const mid = Clock.ms(times[steps / 2]);
            std.debug.print("held {d}, {d} rows: {d:.3} ms a step over {d} visits, {d:.1} us a visit (fastest {d:.3}, 90% {d:.3})\n", .{ held, rows, mid, c.visits(), mid * 1000 / @as(f64, @floatFromInt(c.visits())), Clock.ms(times[0]), Clock.ms(times[steps * 9 / 10]) });
        }
    }
}

/// A token, a round and a prompt's pass after `held` tokens, whose rows are drawn, not read.
fn long(a: std.mem.Allocator, t: *driver.Trunk, held: usize) !void {
    const Ops = kit.testing.cache_ops.For(kit.testing.cache_ops.Entry);
    const m = &@as(*root.Model, @ptrCast(@alignCast(t.model))).m;
    var rng = std.Random.DefaultPrng.init(54);
    const pass = @min(setting("GLM54_BENCH_PASS", 512), 2048);
    var cache = try driver.Cache.init(a, t.parsed.shell.num_hidden_layers);
    defer cache.deinit();
    cache.slot = .{ .kv = &cache.kv, .ssm = cache.entries };
    var layers: [128]abi.LayerCache = undefined;
    const entries = root.config.layout(&t.parsed, null, &layers, layers.len);
    for (layers[0..entries], 0..) |l, i| {
        var g = Graph.init(a, t.s);
        defer g.deinit();
        const n: c_int = @intCast(held);
        const k = try g.astype(try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 1, 1, n, @intCast(l.k_dim) }, 4, .float32, 0, 1, Array{} }), .bfloat16);
        const v = try g.astype(try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 1, 1, n, @intCast(l.v_dim) }, 4, .float32, 0, 1, Array{} }), .bfloat16);
        const x, const y = try forward.file(&g, &.{ .ops = &Ops.ops, .cache = cache.slot.handle(), .at = 0, .rows = @intCast(held) }, @intCast(i), l.window, k, v);
        try mlx.check(mlx.mlx_array_eval(x));
        try mlx.check(mlx.mlx_array_eval(y));
    }
    cache.kv.step = held;
    try mlx.check(mlx.mlx_clear_cache());
    var ids: [2048]u32 = undefined;
    for ([_]usize{ 1, 8, pass }) |rows| {
        var times: [12]u64 = undefined;
        var peak: usize = 0;
        for (&times, 0..) |*took, i| {
            for (ids[0..rows]) |*x| x.* = rng.random().uintLessThan(u32, 150000);
            _ = mlx.mlx_reset_peak_memory();
            const x = mlx.mlx_array_new_data(&ids, &[_]c_int{ 1, @intCast(rows) }, 2, .uint32);
            defer _ = mlx.mlx_array_free(x);
            const from = now();
            cache.slot = .{ .kv = &cache.kv, .ssm = cache.entries };
            const h = try forward.hidden(m, .{ .ops = &Ops.ops, .cache = cache.slot.handle(), .at = @intCast(cache.kv.step), .rows = @intCast(rows) }, x, null);
            defer _ = mlx.mlx_array_free(h);
            try mlx.check(mlx.mlx_array_eval(h));
            took.* = now() - from;
            // The first call grows the buffers.
            if (i > 0) _ = mlx.mlx_get_peak_memory(&peak);
        }
        var active: usize = 0;
        _ = mlx.mlx_get_active_memory(&active);
        std.mem.sort(u64, times[1..], {}, std.sort.asc(u64));
        std.debug.print("held {d}, {d} rows: {d:.2} ms a call (fastest {d:.2}), {d} MB more in use at most\n", .{ cache.kv.step, rows, Clock.ms(times[6]), Clock.ms(times[1]), (peak -| active) >> 20 });
    }
}

/// How far a long prompt's last rows are from the same steps in F32, with the sparse launches and without them.
fn forms(a: std.mem.Allocator, t: *driver.Trunk, total: usize) !void {
    const Ops = kit.testing.cache_ops.For(kit.testing.cache_ops.Entry);
    const m = &@as(*root.Model, @ptrCast(@alignCast(t.model))).m;
    const pass = @min(setting("GLM54_BENCH_PASS", 512), 2048);
    const ids = try a.alloc(u32, total);
    defer a.free(ids);
    var rng = std.Random.DefaultPrng.init(5);
    for (ids) |*i| i.* = rng.random().uintLessThan(u32, 150000);
    var g = Graph.init(a, t.s);
    defer g.deinit();
    var want: ?Array = null;
    for ([_]struct { []const u8, bool, bool }{ .{ "in F32", true, false }, .{ "without", false, false }, .{ "with", false, true } }) |way| {
        m.limits.exact = way[1];
        m.limits.sparse = way[2];
        defer m.limits.exact = false;
        var cache = try driver.Cache.init(a, t.parsed.shell.num_hidden_layers);
        defer cache.deinit();
        var last: Array = undefined;
        while (cache.kv.step < total) {
            const at: usize = @intCast(cache.kv.step);
            const n = @min(pass, total - at);
            const x = mlx.mlx_array_new_data(ids[at..].ptr, &[_]c_int{ 1, @intCast(n) }, 2, .uint32);
            defer _ = mlx.mlx_array_free(x);
            cache.slot = .{ .kv = &cache.kv, .ssm = cache.entries };
            last = try g.adopt(try forward.hidden(m, .{ .ops = &Ops.ops, .cache = cache.slot.handle(), .at = @intCast(at), .rows = @intCast(n) }, x, null));
            try mlx.check(mlx.mlx_array_eval(last));
        }
        const got = try g.astype(last, .float32);
        try mlx.check(mlx.mlx_array_eval(got));
        const w = want orelse {
            want = got;
            continue;
        };
        const off = try g.sub(got, w);
        const share = try g.sqrt(try g.div(try g.sum(try g.mul(off, off), 2, false), try g.sum(try g.mul(w, w), 2, false)));
        var y: [2]f32 = undefined;
        for ([_]Array{ try g.call(mlx.mlx_mean, .{ share, false }), try g.call(mlx.mlx_max, .{ share, false }) }, &y) |v, *f| {
            try mlx.check(mlx.mlx_array_eval(v));
            try mlx.check(mlx.mlx_array_item_float32(f, v));
        }
        std.debug.print("held {d}, {s}: off by {d:.5} on average, {d:.5} at worst\n", .{ total, way[0], y[0], y[1] });
    }
}

/// How long each pass of a long prompt takes.
fn prompts(a: std.mem.Allocator, t: *driver.Trunk, total: usize) !void {
    var rng = std.Random.DefaultPrng.init(54);
    const pass = @min(setting("GLM54_BENCH_PASS", 1024), 4096);
    // The server allows 8,192 MB; a full model leaves less.
    var was: usize = 0;
    if (setting("GLM54_BENCH_POOL", 0) > 0) try mlx.check(mlx.mlx_set_cache_limit(&was, setting("GLM54_BENCH_POOL", 0) << 20));
    var room: [4096]u32 = undefined;
    const ids = room[0..pass];
    var cache = try driver.Cache.init(a, t.parsed.shell.num_hidden_layers);
    defer cache.deinit();
    var at: usize = 0;
    while (at < total) : (at += pass) {
        for (ids) |*i| i.* = rng.random().uintLessThan(u32, 150000);
        const took = Clock.ms(try step(t, &cache, ids));
        var used: usize = 0;
        _ = mlx.mlx_get_cache_memory(&used);
        var peak: usize = 0;
        _ = mlx.mlx_get_peak_memory(&peak);
        _ = mlx.mlx_reset_peak_memory();
        var active: usize = 0;
        _ = mlx.mlx_get_active_memory(&active);
        std.debug.print("held {d}: a pass {d:.1} ms, {d} MB kept by MLX, {d} MB more in use at most\n", .{ at, took, used >> 20, (peak - active) >> 20 });
    }
}

/// How far a text's outputs depend on how its rows were cut into calls: against a token a call, in groups as rounds
/// read them, in groups after refused rows, and all at once.
fn cuts(a: std.mem.Allocator, t: *driver.Trunk) !void {
    const Ops = kit.testing.cache_ops.For(kit.testing.cache_ops.Entry);
    const m = &@as(*root.Model, @ptrCast(@alignCast(t.model))).m;
    const more = 24;
    var rng = std.Random.DefaultPrng.init(5);
    for ([_]usize{ 1, 60, 200, 3000 }) |held| {
        const ids = try a.alloc(u32, held + more);
        defer a.free(ids);
        for (ids) |*i| i.* = rng.random().uintLessThan(u32, 150000);
        var want: Array = .{};
        defer _ = mlx.mlx_array_free(want);
        const exact = setting("GLM54_BENCH_SAME", 0) == 2;
        for ([_]struct { []const u8, usize, bool }{ .{ "in F32", 1, false }, .{ "one at a time", 1, false }, .{ "by 2", 2, false }, .{ "by 3", 3, false }, .{ "by 4", 4, false }, .{ "by 6", 6, false }, .{ "one, after 5 refused", 1, true }, .{ "by 4, after 5 refused", 4, true }, .{ "by 12", 12, false }, .{ "by 24", 24, false } }) |way| {
            // What the rows are held to: the same steps in F32, or one row at a time.
            m.limits.exact = std.mem.eql(u8, way[0], "in F32");
            if (m.limits.exact and !exact) continue;
            defer m.limits.exact = false;
            var cache = try driver.Cache.init(a, t.parsed.shell.num_hidden_layers);
            defer cache.deinit();
            var g = Graph.init(a, t.s);
            defer g.deinit();
            const Read = struct {
                fn go(model: *const forward.Model, c: *driver.Cache, xs: []const u32) !Array {
                    const x = mlx.mlx_array_new_data(xs.ptr, &[_]c_int{ 1, @intCast(xs.len) }, 2, .uint32);
                    defer _ = mlx.mlx_array_free(x);
                    c.slot = .{ .kv = &c.kv, .ssm = c.entries };
                    const h = try forward.hidden(model, .{ .ops = &Ops.ops, .cache = c.slot.handle(), .at = @intCast(c.kv.step), .rows = @intCast(xs.len) }, x, null);
                    try mlx.check(mlx.mlx_array_eval(h));
                    return h;
                }
            };
            _ = mlx.mlx_array_free(try Read.go(m, &cache, ids[0..held]));
            var parts_: [more]Array = undefined;
            var n: usize = 0;
            while (n * way[1] < more) : (n += 1) {
                if (way[2]) {
                    const back = cache.kv.step;
                    _ = mlx.mlx_array_free(try Read.go(m, &cache, &.{ 7, 9, 11, 13, 15 }));
                    try cache.kv.truncate(back, t.s);
                }
                parts_[n] = try g.adopt(try Read.go(m, &cache, ids[held + n * way[1] ..][0..way[1]]));
            }
            const got = try g.astype(try g.concat(parts_[0..n], 1), .float32);
            try mlx.check(mlx.mlx_array_eval(got));
            if (want.ctx == null) {
                want = g.escape(got);
                continue;
            }
            const off = try g.sub(got, want);
            const both = try g.contiguous(try g.concat(&.{ try g.sum(try g.mul(off, off), 2, false), try g.sum(try g.mul(want, want), 2, false) }, 0));
            try mlx.check(mlx.mlx_array_eval(both));
            const v = mlx.mlx_array_data_float32(both).?;
            var worst: f32 = 0;
            var mean: f32 = 0;
            for (v[0..more], v[more .. 2 * more]) |o, p| {
                worst = @max(worst, @sqrt(o / p));
                mean += @sqrt(o / p) / more;
            }
            std.debug.print("held {d}, {s}: off by {d:.4} on average, {d:.4} at worst\n", .{ held, way[0], mean, worst });
        }
    }
}

/// What drafting adds to a round: rounds of one to five guesses of the layer (random tokens, so nearly all are
/// refused), against forwards of as many rows without the layer.
fn rounds(a: std.mem.Allocator, t: *driver.Trunk, times: []u64) !void {
    const Ops = kit.testing.cache_ops.For(kit.testing.cache_ops.Entry);
    const model: *root.Model = @ptrCast(@alignCast(t.model));
    const entries = t.parsed.shell.num_hidden_layers;
    var rng = std.Random.DefaultPrng.init(54);
    for ([_]usize{ 64, setting("GLM54_BENCH_HELD", 4096) }) |held| {
        const ids = try a.alloc(u32, held);
        defer a.free(ids);
        for (ids) |*i| i.* = rng.random().uintLessThan(u32, 150000);
        var cache = try driver.Cache.init(a, entries);
        defer cache.deinit();
        var at: usize = 0;
        while (at < held) : (at += 2048) _ = try step(t, &cache, ids[at..@min(held, at + 2048)]);
        for (0..1 + root.config.max_drafts) |cap| {
            var mid: [2]f64 = undefined;
            var kept: usize = 0;
            for (&mid, 0..) |*o, whole| {
                var token = rng.random().uintLessThan(u32, 150000);
                for (0..times.len + 4) |i| {
                    const from = now();
                    cache.slot = .{ .kv = &cache.kv, .ssm = cache.entries };
                    const pos: u32 = @intCast(cache.kv.step);
                    var stays: usize = 1;
                    if (whole == 1) {
                        const f: abi.Forward = .{
                            .mode = .decode,
                            .rows = 1,
                            .tokens = .of(&[_]u32{token}),
                            .slots = .of(&[_]u32{1}),
                            .positions = .of(&[_]u32{pos}),
                            .caches = .of(&[_]abi.Handle{cache.slot.handle()}),
                            .cache_ops = &Ops.ops,
                            .accept_cap = @intCast(cap),
                            .settles_round = true,
                        };
                        var out: abi.ForwardOut = .{};
                        if (!root.table.spec.?.native_drafter.?.step(t.model, &f, &out).isOk()) return error.DraftFailed;
                        token = out.round.next_token;
                        stays = out.round.n;
                        kept += out.round.accepted;
                    } else {
                        const x = mlx.mlx_array_new_data(ids.ptr, &[_]c_int{ 1, @intCast(1 + cap) }, 2, .uint32);
                        defer _ = mlx.mlx_array_free(x);
                        const h = try forward.hidden(&model.m, .{ .ops = &Ops.ops, .cache = cache.slot.handle(), .at = pos, .rows = @intCast(1 + cap) }, x, null);
                        defer _ = mlx.mlx_array_free(h);
                        const y = try forward.logits(&model.m, h);
                        defer _ = mlx.mlx_array_free(y);
                        var g = Graph.init(a, t.s);
                        defer g.deinit();
                        try mlx.check(mlx.mlx_array_eval(try g.argmax(y, -1, false)));
                        // These rows are not in the entries of the drafts: none stays.
                        stays = 0;
                    }
                    try cache.kv.truncate(pos + stays, t.s);
                    if (i >= 4) times[i - 4] = now() - from;
                }
                std.mem.sort(u64, times, {}, std.sort.asc(u64));
                o.* = Clock.ms(times[times.len / 2]);
            }
            std.debug.print("held {d}, {d} guesses: a round {d:.3} ms, its rows alone {d:.3} ms, drafting {d:.3} ms ({d} kept)\n", .{ held, cap, mid[1], mid[0], mid[1] - mid[0], kept });
        }
    }
}

/// How far the combined launches are from the plain steps on the pack's own routed layers, for one to eight rows.
fn agree(a: std.mem.Allocator, m: *forward.Model) !void {
    var rng = std.Random.DefaultPrng.init(5);
    const wide = m.c.hidden;
    const values = try a.alloc(f32, 8 * wide);
    defer a.free(values);
    for (m.w.layers, 0..) |*l, i| {
        if (l.router.w.ctx == null) continue;
        for ([_]c_int{ 1, 2, 4, 8 }) |n| {
            var g = Graph.init(a, m.s);
            defer g.deinit();
            for (values) |*v| v.* = rng.random().floatNorm(f32);
            const raw = try g.adopt(mlx.mlx_array_new_data(values.ptr, &[_]c_int{ 1, n, @intCast(wide) }, 3, .float32));
            const x = try g.rmsNorm(try g.astype(raw, .bfloat16), l.mlp_norm, m.c.eps);
            const quick = try g.astype(try forward.combined(&g, m, l, x) orelse return error.NotCombined, .float32);
            m.limits.combined = false;
            defer m.limits.combined = true;
            const dist = m.dist;
            m.dist = null;
            defer m.dist = dist;
            const plain = try g.astype(try forward.mlp(&g, m, l, x), .float32);
            const off = try g.sub(quick, plain);
            const both = try g.concat(&.{ try g.sum(try g.mul(off, off), 2, false), try g.sum(try g.mul(plain, plain), 2, false) }, 0);
            const seen = try g.contiguous(both);
            try mlx.check(mlx.mlx_array_eval(seen));
            const v = mlx.mlx_array_data_float32(seen).?;
            var worst: f32 = 0;
            const rows: usize = @intCast(n);
            for (v[0..rows], v[rows .. 2 * rows]) |o, p| worst = @max(worst, @sqrt(o / p));
            std.debug.print("held: layer {d}, {d} rows: combined off by {d:.5} of its size at worst\n", .{ i, n, worst });
        }
    }
}

fn step(t: *driver.Trunk, cache: *driver.Cache, ids: []const u32) !u64 {
    const x = mlx.mlx_array_new_data(ids.ptr, &[_]c_int{ 1, @intCast(ids.len) }, 2, .uint32);
    defer _ = mlx.mlx_array_free(x);
    const from = now();
    const y = try t.forward(cache, x, .{ .hidden = false });
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_array_eval(y));
    return now() - from;
}

const Clock = struct {
    fn ms(x: u64) f64 {
        var tb: std.c.mach_timebase_info_data = undefined;
        _ = std.c.mach_timebase_info(&tb);
        return @as(f64, @floatFromInt(x)) * @as(f64, @floatFromInt(tb.numer)) / @as(f64, @floatFromInt(tb.denom)) / 1e6;
    }
};

/// Each part of a routed layer by itself: a chain of them, every one fed by the one before, without sums.
fn parts(model: *root.Model) !void {
    const m = &model.m;
    const routed_layers = m.w.layers[m.c.first_routed..];
    const l = &routed_layers[0];
    if (l.low.w.ctx == null) return error.ProjectionsNotJoined;
    const Part = struct { name: []const u8, bytes: f64, go: *const fn (*Graph, *const forward.Model, *const load.Layer, Array) anyerror!Array };
    const L = struct {
        fn bytes(x: *const load.Linear) f64 {
            var n: usize = 0;
            for ([_]Array{ x.w, x.s, x.b, x.h }) |y| if (y.ctx != null) {
                var of: usize = if (mlx.mlx_array_dtype(y) == .bfloat16) 2 else 4;
                for (mlx.getShape(y)) |d| of *= @intCast(d);
                n += of;
            };
            return @floatFromInt(n);
        }
        fn o(g: *Graph, _: *const forward.Model, y: *const load.Layer, x: Array) !Array {
            const n = mlx.getShape(x)[2];
            const wide = try g.concat(&.{ x, try g.sliceAxis(x, 2, 0, 8192 - n) }, 2);
            return y.o.forward(g, wide);
        }
        fn qb(g: *Graph, _: *const forward.Model, y: *const load.Layer, x: Array) !Array {
            return g.sliceAxis(try y.q_b.forward(g, try g.sliceAxis(x, 2, 0, 2048)), 2, 0, 6144);
        }
        fn routed(g: *Graph, mm: *const forward.Model, y: *const load.Layer, x: Array) !Array {
            return forward.mlp(g, mm, y, x);
        }
        fn shared(g: *Graph, _: *const forward.Model, y: *const load.Layer, x: Array) !Array {
            return forward.swiglu(g, &y.mlp, x);
        }
        fn experts(g: *Graph, _: *const forward.Model, y: *const load.Layer, x: Array) !Array {
            const ids = [_]u32{ 3, 40, 77, 101, 150, 190, 222, 251 };
            const picks = try g.adopt(mlx.mlx_array_new_data(&ids, &[_]c_int{ 1, 1, 8 }, 3, .uint32));
            return g.sum(try forward.unsorted(g, &y.experts, x, picks), 2, false);
        }
        fn route(g: *Graph, mm: *const forward.Model, y: *const load.Layer, x: Array) !Array {
            const picks, const share = try forward.route(g, mm, y, x);
            const n = try g.astype(try g.add(try g.sum(share, 2, false), try g.astype(try g.expandDims(try g.sum(picks, 2, true), 3), .float32)), .bfloat16);
            return g.add(x, try g.reshape(try g.sliceAxis(n, 2, 0, 1), &.{ 1, 1, 1 }));
        }
        fn widen(g: *Graph, x: Array, from: c_int) !Array {
            // Any `[1, 1, from]` to the chain's width, without a copy: a broadcast's first value added on.
            return g.reshape(try g.sliceAxis(try g.reshape(x, &.{ 1, 1, from }), 2, 0, 1), &.{ 1, 1, 1 });
        }
        fn low(g: *Graph, _: *const forward.Model, y: *const load.Layer, x: Array) !Array {
            const z = try y.low.forward(g, x);
            return g.add(x, try widen(g, z, mlx.getShape(z)[2]));
        }
        fn kback(g: *Graph, _: *const forward.Model, y: *const load.Layer, x: Array) !Array {
            return g.add(x, try widen(g, try y.k.backward(g, try g.reshape(x, &.{ 32, 1, 192 })), 32 * 512));
        }
        fn vout(g: *Graph, _: *const forward.Model, y: *const load.Layer, x: Array) !Array {
            const z = try g.reshape(try g.concat(&.{ x, x, x }, 2), &.{ 36, 1, 512 });
            return g.add(x, try widen(g, try y.v.forward(g, try g.sliceAxis(z, 0, 0, 32)), 32 * 256));
        }
        fn look(comptime held: c_int) *const fn (*Graph, *const forward.Model, *const load.Layer, Array) anyerror!Array {
            return struct {
                fn go(g: *Graph, _: *const forward.Model, _: *const load.Layer, x: Array) !Array {
                    const keys = try g.zeros(&.{ held, 576 }, .bfloat16);
                    const q = try g.reshape(try g.concat(&.{ x, x, x }, 2), &.{ 32, 576 });
                    const scores = try g.mulScalar(try g.matmul(q, try g.transpose(keys, &.{ 1, 0 })), 0.06);
                    return g.add(x, try widen(g, try g.matmul(try g.softmax(scores, 1, true), try g.sliceAxis(keys, 1, 0, 512)), 32 * 512));
                }
            }.go;
        }
        fn turn(g: *Graph, _: *const forward.Model, _: *const load.Layer, x: Array) !Array {
            const z = try g.reshape(try g.sliceAxis(x, 2, 0, 2048), &.{ 32, 1, 64 });
            return g.add(x, try widen(g, try g.call(mlx.mlx_fast_rope, .{ z, 64, true, mlx.mlx_optional_float.some(1e6), 1.0, @as(c_int, 77), Array{} }), 2048));
        }
        fn none(g: *Graph, _: *const forward.Model, _: *const load.Layer, x: Array) !Array {
            return g.add(x, try widen(g, x, 6144));
        }
        fn norm(g: *Graph, mm: *const forward.Model, y: *const load.Layer, x: Array) !Array {
            return g.rmsNorm(x, y.norm, mm.c.eps);
        }
    };
    const e = (L.bytes(&l.experts.gate) + L.bytes(&l.experts.up) + L.bytes(&l.experts.down)) * 8 / 256;
    const sh = L.bytes(&l.mlp.gate) + L.bytes(&l.mlp.up) + L.bytes(&l.mlp.down);
    const list = [_]Part{
        .{ .name = "norm", .bytes = 0, .go = &L.norm },
        .{ .name = "nothing but the add that ends the next six", .bytes = 0, .go = &L.none },
        .{ .name = "rope", .bytes = 0, .go = &L.turn },
        .{ .name = "q_a and kv_a", .bytes = L.bytes(&l.low), .go = &L.low },
        .{ .name = "k, backward", .bytes = L.bytes(&l.k), .go = &L.kback },
        .{ .name = "v", .bytes = L.bytes(&l.v), .go = &L.vout },
        .{ .name = "scores and values over 64 tokens", .bytes = 0, .go = L.look(64) },
        .{ .name = "scores and values over 2,176 tokens", .bytes = 2176 * 1152, .go = L.look(2176) },
        .{ .name = "attention output", .bytes = L.bytes(&l.o), .go = &L.o },
        .{ .name = "q_b", .bytes = L.bytes(&l.q_b), .go = &L.qb },
        .{ .name = "router and choice", .bytes = L.bytes(&l.router), .go = &L.route },
        .{ .name = "picked experts", .bytes = e, .go = &L.experts },
        .{ .name = "shared expert", .bytes = sh, .go = &L.shared },
        .{ .name = "routed layer whole", .bytes = e + sh + L.bytes(&l.router), .go = &L.routed },
    };
    const wire = m.dist;
    m.dist = null;
    defer m.dist = wire;
    const links = 100;
    for (list) |p| {
        var best: f64 = std.math.inf(f64);
        for (0..8) |_| {
            var g = Graph.init(testing.allocator, m.s);
            defer g.deinit();
            var x = try g.astype(try g.ones(&.{ 1, 1, @intCast(m.c.hidden) }, .float32), .bfloat16);
            for (0..links) |i| x = try g.rmsNorm(try p.go(&g, m, &routed_layers[i % routed_layers.len], x), .{}, 1e-5);
            const from = now();
            try mlx.check(mlx.mlx_array_eval(x));
            best = @min(best, Clock.ms(now() - from) * 1000 / links);
        }
        std.debug.print("held: {s}: {d:.1} us with its norm, reads {d:.1} MB ({d:.1} us at 1.2 TB/s)\n", .{ p.name, best, p.bytes / 1e6, p.bytes / 1.2e6 });
    }
}

/// What more rows cost each projection, with MLX's own product and with the kit's, which reads a weight once for all rows.
fn byRows(model: *root.Model) !void {
    const m = &model.m;
    const layers = m.w.layers[m.c.first_routed..];
    const quick = kit.blocks.linear.verify_qmm;
    // An expert at a time, read once for all its rows.
    if (setting("GLM54_BENCH_SORTED", 0) == 1) {
        m.limits.combined = false;
        m.limits.sorted = 1;
    }
    const wire = m.dist;
    m.dist = null;
    defer m.dist = wire;
    const Kind = enum { none, o, low, q_b, shared, choice, routed };
    const links = 60;
    var held = Graph.init(testing.allocator, m.s);
    defer held.deinit();
    var first: [7]Array = undefined;
    for (1..7) |n| {
        var values: [6 * 6144]f32 = undefined;
        var rng = std.Random.DefaultPrng.init(n);
        for (&values) |*v| v.* = rng.random().floatNorm(f32);
        // Rows alike pick the same experts.
        if (setting("GLM54_BENCH_ALIKE", 0) == 1) for (1..6) |i| @memcpy(values[i * 6144 ..][0..6144], values[0..6144]);
        first[n] = try held.astype(try held.adopt(mlx.mlx_array_new_data(&values, &[_]c_int{ 1, @intCast(n), 6144 }, 3, .float32)), .bfloat16);
        try mlx.check(mlx.mlx_array_eval(first[n]));
    }
    for ([_]Kind{ .none, .o, .low, .q_b, .shared, .choice, .routed }) |kind| for ([_]bool{ false, true }) |own| {
        if (own and (kind == .none or @intFromEnum(kind) >= @intFromEnum(Kind.shared))) continue;
        quick.vqmm_mixed_plain_test_force = own;
        defer quick.vqmm_mixed_plain_test_force = null;
        std.debug.print("held: {t}, {s}:", .{ kind, if (own) "read once" else "MLX" });
        for ([_]c_int{ 1, 2, 3, 4, 6 }) |n| {
            var best: f64 = std.math.inf(f64);
            for (0..8) |_| {
                var g = Graph.init(testing.allocator, m.s);
                defer g.deinit();
                var x = try g.keep(first[@intCast(n)]);
                for (0..links) |i| {
                    const l = &layers[i % layers.len];
                    const p: ?*const load.Linear = switch (kind) {
                        .o => &l.o,
                        .low => &l.low,
                        .q_b => &l.q_b,
                        else => null,
                    };
                    const y = if (p) |w| y: {
                        const in = @divExact(mlx.getShape(w.w)[1] * 32, w.bits);
                        const z = if (in > 6144) try g.concat(&.{ x, try g.sliceAxis(x, 2, 0, in - 6144) }, 2) else try g.sliceAxis(x, 2, 0, in);
                        const out = if (own and n > 1)
                            try g.adopt((try quick.verifyQmm(g.s, z, w.w, w.s, w.b, @intCast(w.bits), @intCast(w.group))) orelse return error.NotTaken)
                        else
                            try w.forward(&g, z);
                        const got = mlx.getShape(out)[2];
                        break :y if (got >= 6144) try g.sliceAxis(out, 2, 0, 6144) else try g.concat(&.{ out, try g.sliceAxis(x, 2, got, 6144) }, 2);
                    } else switch (kind) {
                        .routed => try forward.mlp(&g, m, l, x),
                        .shared => try forward.swiglu(&g, &l.mlp, x),
                        .choice => y: {
                            const picks, const share = try forward.route(&g, m, l, x);
                            const t = try g.add(try g.sum(share, 2, false), try g.astype(try g.expandDims(try g.sum(picks, 2, false), 2), .float32));
                            break :y try g.add(x, try g.astype(t, .bfloat16));
                        },
                        else => x,
                    };
                    x = try g.rmsNorm(y, .{}, 1e-5);
                }
                const from = now();
                try mlx.check(mlx.mlx_array_eval(x));
                best = @min(best, Clock.ms(now() - from) * 1000 / links);
            }
            std.debug.print(" {d:.1}", .{best});
        }
        std.debug.print(" us for 1, 2, 3, 4, 6 rows\n", .{});
    };
}

/// The expert step of a round on experts that real text picked (`tools/round_picks.py` writes them: visits and tokens as
/// U32, then the picks as bytes), without the router.
fn experts(a: std.mem.Allocator, model: *root.Model, file: []const u8) !void {
    const m = &model.m;
    const layers = m.w.layers[m.c.first_routed..];
    const q4k = @import("q4k.zig");
    const bytes = try std.Io.Dir.cwd().readFileAlloc(testing.io, file, a, .limited(1 << 28));
    defer a.free(bytes);
    const visits = std.mem.readInt(u32, bytes[0..4], .little);
    const tokens = std.mem.readInt(u32, bytes[4..8], .little);
    const ways = [_][]const u8{ "shared expert apart", "all in one" };
    const links = 72;
    const tries = 30;
    var rng = std.Random.DefaultPrng.init(54);
    const table = try kit.blocks.mlp.fused_activations.swigluSigTable(m.s, .bfloat16, std.heap.c_allocator);
    var held = Graph.init(a, m.s);
    defer held.deinit();
    std.debug.print("held: gate {any}, down {any}, shared {any} at {d} bits, {d} layers\n", .{ mlx.getShape(layers[0].experts.gate.w), mlx.getShape(layers[0].experts.down.w), mlx.getShape(layers[0].mlp.gate.w), layers[0].mlp.gate.bits, layers.len });
    for ([_]c_int{ 2, 3, 4, 6, 8 }) |n| {
        const rows: usize = @intCast(n);
        if (setting("GLM54_BENCH_N", rows) != rows) continue;
        const first = try held.astype(try held.call(mlx.mlx_random_normal, .{ &[_]c_int{ n, @intCast(m.c.hidden) }, 2, .float32, 0, 1, Array{} }), .bfloat16);
        const share = try held.astype(try held.call(mlx.mlx_random_uniform, .{ try held.scalar(0.1, .float32), try held.scalar(0.5, .float32), &[_]c_int{ n, 8 }, 2, .float32, Array{} }), .bfloat16);
        for ([_]Array{ first, share }) |x| try mlx.check(mlx.mlx_array_eval(x));
        var times: [ways.len][tries]u64 = undefined;
        var different: usize = 0;
        var off: [ways.len]f32 = @splat(0);
        for (0..tries) |i| {
            // The same picks each time: the fastest try is the one nothing else disturbed.
            rng = .init(54);
            var picks: [links]Array = undefined;
            for (&picks, 0..) |*p, v| {
                const from = 8 + 8 * ((v % visits) * tokens + rng.random().uintLessThan(usize, tokens - rows));
                var ids: [64]u32 = undefined;
                var seen: std.StaticBitSet(256) = .empty;
                for (ids[0 .. rows * 8], bytes[from..][0 .. rows * 8]) |*id, b| {
                    id.* = b;
                    seen.set(b);
                }
                different += seen.count();
                p.* = try held.adopt(mlx.mlx_array_new_data(&ids, &[_]c_int{ n, 8 }, 2, .uint32));
                try mlx.check(mlx.mlx_array_eval(p.*));
            }
            var one: Array = undefined;
            for (0..ways.len) |w| {
                var g = Graph.init(a, m.s);
                defer g.deinit();
                var x = first;
                for (0..links) |j| {
                    const l = &layers[j % layers.len];
                    const e = &l.experts;
                    const sh = &l.mlp;
                    const shared: q4k.Shared = .{ .gate = .{ .w = sh.gate.w, .s = sh.gate.s, .b = sh.gate.b }, .up = .{ .w = sh.up.w, .s = sh.up.s, .b = sh.up.b }, .down = .{ .w = sh.down.w, .s = sh.down.s, .b = sh.down.b }, .out = mlx.getShape(sh.gate.w)[0], .bits = sh.gate.bits, .group = sh.gate.group };
                    var y = (try q4k.once(&g, x, e.gate.blocks(), e.up.blocks(), e.down.blocks(), if (w == 1) shared else null, picks[j], share, table)) orelse return error.NotTaken;
                    if (w == 0) y = try g.add(y, try forward.swiglu(&g, sh, x));
                    if (i == 0 and j == 0) {
                        const got = try held.astype(y, .float32);
                        try mlx.check(mlx.mlx_array_eval(got));
                        if (w == 0) one = got;
                        const d = try g.sub(got, one);
                        const r = try g.contiguous(try g.max(try g.sqrt(try g.div(try g.sum(try g.mul(d, d), 1, false), try g.sum(try g.mul(one, one), 1, false))), 0, false));
                        try mlx.check(mlx.mlx_array_eval(r));
                        try mlx.check(mlx.mlx_array_item_float32(&off[w], r));
                    }
                    x = try g.rmsNorm(y, .{}, 1e-5);
                }
                const from = now();
                try mlx.check(mlx.mlx_array_eval(x));
                times[w][i] = now() - from;
            }
        }
        std.debug.print("held: {d} rows, {d:.1} experts of {d}:", .{ n, @as(f64, @floatFromInt(different)) / (links * tries), rows * 8 });
        for (ways, &times, off) |way, *t, o| {
            std.mem.sort(u64, t, {}, std.sort.asc(u64));
            std.debug.print(" | {s} {d:.0} ({d:.0}), off {d:.4}", .{ way, Clock.ms(t[tries / 2]) * 1000 / links, Clock.ms(t[0]) * 1000 / links, o });
        }
        std.debug.print("\n", .{});
    }
}

//! The block drafter's real weights on rows a real GLM-5.4 left while it read recorded answers: how many tokens a block
//! would have kept, and how long it takes. Runs only when `GLM54_BLOCK` names a folder with the model's config.json, the
//! drafter's shard and config, `embed` and `head` (`w`, `s`, `b`), `texts` (`ids_N` and where the answer begins, `from_N`)
//! and `rows_N` for each text, all safetensors.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const driver = kit.bases.trunk;
const config = @import("../config.zig");
const load = @import("load.zig");
const fwd = @import("forward.zig");
const block = @import("block.zig");
const testing = std.testing;

const Array = mlx.mlx_array;
const Weights = kit.weights.resident.Weights;
const Ops = kit.testing.cache_ops.For(kit.testing.cache_ops.Entry);

fn now() f64 {
    var base: std.c.mach_timebase_info_data = undefined;
    _ = std.c.mach_timebase_info(&base);
    return @as(f64, @floatFromInt(std.c.mach_absolute_time())) * @as(f64, @floatFromInt(base.numer)) / @as(f64, @floatFromInt(base.denom)) / 1e6;
}

fn number(name: [*:0]const u8, default: usize) usize {
    return std.fmt.parseUnsigned(usize, std.mem.span(std.c.getenv(name) orelse return default), 10) catch default;
}

fn median(xs: []f64) f64 {
    std.mem.sort(f64, xs, {}, std.sort.asc(f64));
    return if (xs.len == 0) 0 else xs[xs.len / 2];
}

test "bench: the block drafter on recorded rows" {
    const dir = std.mem.span(std.c.getenv("GLM54_BLOCK") orelse return error.SkipZigTest);
    const a = testing.allocator;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var folder = try std.Io.Dir.cwd().openDir(testing.io, dir, .{});
    defer folder.close(testing.io);
    const json = try folder.readFileAlloc(testing.io, "config.json", a, .limited(1 << 22));
    defer a.free(json);
    const about = try folder.readFileAlloc(testing.io, config.block_config, a, .limited(1 << 16));
    defer a.free(about);
    const files = [_]kit.sdk.fixture.File{ .{ .name = "config.json", .bytes = json }, .{ .name = config.block_shard, .bytes = "" }, .{ .name = config.block_config, .bytes = about } };
    const mem: kit.sdk.fixture.MemDir = .{ .files = &files };
    const pd = mem.packDir();
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&pd, .of(json), .{}, null, true, &p).isOk());
    defer config.freeParsed(&p);
    const c = config.of(&p);
    const b = &c.block.?;

    const read = kit.weights.resident.loadWeightsFile;
    var w = try read(a, dir, config.block_shard);
    defer w.deinit();
    var table = try read(a, dir, "embed.safetensors");
    defer table.deinit();
    var head = try read(a, dir, "head.safetensors");
    defer head.deinit();
    var texts = try read(a, dir, "texts.safetensors");
    defer texts.deinit();
    var m: fwd.Model = .{ .c = c, .s = s, .w = .{
        .embed = .{ .w = table.get("w").? },
        .head = .{ .w = head.get("w").?, .s = head.get("s").?, .b = head.get("b").?, .bits = 8, .group = 32 },
    } };
    defer load.freeAll(&m.w.block);
    try load.bindBlock(&w, &m.w.block, c);

    const every = number("GLM54_BLOCK_EVERY", 3);
    const most = c.guesses();
    var mean: f64 = 0;
    var texts_read: f64 = 0;
    var longest: usize = 0;
    var full: [2]f64 = @splat(0);
    for (0..number("GLM54_BLOCK_TEXTS", 64)) |k| {
        var name: [32]u8 = undefined;
        const all = texts.get(try std.fmt.bufPrint(&name, "ids_{d}", .{k})) orelse break;
        const from_ = texts.get(try std.fmt.bufPrint(&name, "from_{d}", .{k})).?;
        for ([_]Array{ all, from_ }) |x| try mlx.check(mlx.mlx_array_eval(x));
        const ids = mlx.mlx_array_data_uint32(all).?[0..mlx.mlx_array_size(all)];
        const from = mlx.mlx_array_data_uint32(from_).?[0];
        var rows = try read(a, dir, try std.fmt.bufPrint(&name, "rows_{d}.safetensors", .{k}));
        defer rows.deinit();
        var taps: [config.Block.max_taps]Array = undefined;
        for (b.taps[0..b.tap_count], taps[0..b.tap_count]) |visit, *x| {
            x.* = rows.get(try std.fmt.bufPrint(&name, "rows_{d:0>3}", .{visit})).?;
            try mlx.check(mlx.mlx_array_eval(x.*));
        }
        const n: usize = @intCast(mlx.getShape(taps[0])[1]);

        var cache = try driver.Cache.init(a, c.entries());
        defer cache.deinit();
        var guessing: std.ArrayList(f64) = .empty;
        defer guessing.deinit(a);
        var adding: std.ArrayList(f64) = .empty;
        defer adding.deinit(a);
        var kept: usize = 0;
        var at: usize = 0;
        while (at + 8 < n) {
            cache.slot = .{ .kv = &cache.kv, .ssm = cache.entries };
            var g = Graph.init(a, s);
            defer g.deinit();
            var st: fwd.Step = .{ .ops = &Ops.ops, .cache = cache.slot.handle(), .at = @intCast(at), .rows = 1 };
            if (at >= from) {
                const t0 = now();
                const h = try block.guess(&g, &m, &st, ids[at]);
                const said = try block.choose(&g, &m, h, try block.likely(&g, &m, h, null), ids[at], 0, 0, &.{});
                try mlx.check(mlx.mlx_array_eval(said.told));
                try guessing.append(a, now() - t0);
                const told = mlx.mlx_array_data_float32(said.told).?[0..most];
                for (told, ids[at + 1 ..][0..most]) |x, y| {
                    if (@as(u32, @intFromFloat(x)) != y) break;
                    kept += 1;
                }
            }
            const more = if (at == 0) from else @min(every, n - at);
            st.rows = @intCast(more);
            var part: [config.Block.max_taps]Array = undefined;
            for (taps[0..b.tap_count], part[0..b.tap_count]) |x, *y| y.* = try g.sliceAxis(x, 1, @intCast(at), @intCast(at + more));
            const t0 = now();
            var held: [2 * config.Block.max_layers]Array = undefined;
            try kit.mlx_ops.evalMany(try block.add(&g, &m, &st, part[0..b.tap_count], &held));
            if (at > 0) try adding.append(a, now() - t0);
            at += more;
        }
        if (k == 0 or n > longest) {
            // The same rows again and again, 512 at a time as a prompt is read, until the window is full.
            longest = n;
            const piece: usize = @min(512, n);
            var part: [config.Block.max_taps]Array = undefined;
            var g = Graph.init(a, s);
            defer g.deinit();
            for (taps[0..b.tap_count], part[0..b.tap_count]) |x, *y| y.* = try g.sliceAxis(x, 1, 0, @intCast(piece));
            var reading: std.ArrayList(f64) = .empty;
            defer reading.deinit(a);
            var far: std.ArrayList(f64) = .empty;
            defer far.deinit(a);
            var st: fwd.Step = .{ .ops = &Ops.ops, .cache = cache.slot.handle(), .at = @intCast(at), .rows = @intCast(piece) };
            while (reading.items.len < 16) : (st.at += @intCast(piece)) {
                cache.slot = .{ .kv = &cache.kv, .ssm = cache.entries };
                st.cache = cache.slot.handle();
                const t0 = now();
                var held: [2 * config.Block.max_layers]Array = undefined;
                try kit.mlx_ops.evalMany(try block.add(&g, &m, &st, part[0..b.tap_count], &held));
                try reading.append(a, now() - t0);
            }
            for (0..40) |_| {
                const t0 = now();
                const h = try block.guess(&g, &m, &st, ids[0]);
                const said = try block.choose(&g, &m, h, try block.likely(&g, &m, h, null), ids[0], 0, 0, &.{});
                try mlx.check(mlx.mlx_array_eval(said.told));
                try far.append(a, now() - t0);
            }
            full = .{ median(far.items), median(reading.items) * 1000 / @as(f64, @floatFromInt(piece)) };
        }
        const said = 1 + @as(f64, @floatFromInt(kept)) / @as(f64, @floatFromInt(guessing.items.len));
        mean += said;
        texts_read += 1;
        const blocks = guessing.items.len;
        std.debug.print("text {d}: {d:.2} tokens a block over {d} blocks; {d:.2} ms a block, {d:.2} ms to add {d} rows\n", .{ k, said, blocks, median(guessing.items), median(adding.items), every });
    }
    std.debug.print("mean {d:.3}; with a full window {d:.2} ms a block; {d:.2} ms to add 1,000 prompt rows\n", .{ mean / texts_read, full[0], full[1] });
}

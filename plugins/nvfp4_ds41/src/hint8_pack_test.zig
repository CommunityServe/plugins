//! A pack that stores level 5's HINT8-RF trunk (src/hint8_marker.zig, src/hint8_pack.zig, `pf_int8.Stored`), on the
//! release-shape fixture (GPU, NAX): the converter writes the shard from a level-5 load, and a load of the marked
//! fixture reads it with no environment set.
const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const device = @import("mlx_serve").mlx_device;
const env = @import("env.zig");
const dsv41 = @import("ds41/deepseek_v41.zig");
const lev = @import("ds41/levers.zig");
const pfint8 = @import("ds41/prompt/pf_int8.zig");
const fixture = @import("ds41/decode/fixture.zig");
const pack = @import("hint8_pack.zig");
const marker = @import("hint8_marker.zig");

const A = mlx.mlx_array;
const testing = std.testing;
const seed = 23;

fn skip() bool {
    return !mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable();
}

/// No level, no precision and no prefill stack switch set: a load's level is its pack's.
const Unset = struct {
    pf: env.Override(.NVFP4_DS41_PF_INT8),
    pr: env.Override(.NVFP4_DS41_PRECISION),
    st: env.Override(.NVFP4_DS41_STACK_PREFILL),

    fn init() Unset {
        const u: Unset = .{ .pf = env.override(.NVFP4_DS41_PF_INT8, null), .pr = env.override(.NVFP4_DS41_PRECISION, null), .st = env.override(.NVFP4_DS41_STACK_PREFILL, null) };
        lev.refresh();
        return u;
    }

    fn restore(u: *const Unset) void {
        u.st.restore();
        u.pr.restore();
        u.pf.restore();
        lev.refresh();
    }
};

/// A tmp dir's absolute path.
fn pathOf(td: *std.testing.TmpDir, buf: []u8) ![]const u8 {
    return buf[0..try td.dir.realPath(testing.io, buf)];
}

/// The fixture loaded at level 5 from its MXFP8 rows (the converter's source), and its table written as a shard.
fn source(gpa: std.mem.Allocator) !*fixture.Fixture {
    const lv = env.override(.NVFP4_DS41_PF_INT8, "5");
    defer lv.restore();
    return fixture.Fixture.initFull(gpa, 8, 1024, seed);
}

fn bits(sc: *dsv41.Scope, a: A, b: A, as: mlx.mlx_dtype) !bool {
    if (!std.mem.eql(c_int, mlx.getShape(a), mlx.getShape(b))) return false;
    var o = mlx.mlx_array_new();
    const eq = try sc.res(mlx.mlx_array_equal(&o, try sc.view(a, as), try sc.view(b, as), false, sc.s), &o);
    try mlx.check(mlx.mlx_array_eval(eq));
    var same = false;
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    return same;
}

/// Every row's logits of a 1,200-row prompt from a fresh state, and the level-5 calls served from codes.
fn forward(fx: *fixture.Fixture, p: []const u32) !struct { y: A, ready: u32 } {
    const r0 = pfint8.ready_calls.load(.monotonic);
    try dsv41.reset(fx.m, testing.allocator);
    const y = try dsv41.extendAllResumable(fx.m, testing.allocator, p);
    try mlx.check(mlx.mlx_array_eval(y));
    return .{ .y = y, .ready = pfint8.ready_calls.load(.monotonic) - r0 };
}

test "dsv41 hint8 pack: a marked pack serves level 5 with no environment, its stored trunk the convert's bytes and its logits the converted load's bit for bit; a native pack stays lossless; the bill counts the stored copies" {
    if (skip()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const src = try source(gpa);
    defer src.deinit();
    try testing.expect(src.m.trunk8.plan.hint8() and src.m.trunk8.count() == 15);
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    var pb: [1024]u8 = undefined;
    const dir = try pathOf(&td, &pb);
    try pack.writeShard(gpa, testing.io, src.m, dir);

    const u = Unset.init();
    defer u.restore();
    // The native fixture: no level, the lossless default.
    {
        const nat = try fixture.Fixture.initFull(gpa, 8, 1024, seed);
        defer nat.deinit();
        try testing.expectEqual(@as(u32, 0), nat.m.trunk8.plan.level);
        try testing.expectEqual(@as(u64, 0), pfint8.residentBytes(&nat.m.cfg));
    }
    // The marked fixture: level 5 by its pack, every weight the stored one and the convert's bytes.
    const st = try fixture.Fixture.initFullWith(gpa, 8, 1024, seed, .{ .dir = dir, .layers = @intCast(src.m.trunk8.plan.layers) });
    defer st.deinit();
    try testing.expectEqual(pfint8.HINT8_LEVEL, st.m.trunk8.plan.level);
    try testing.expectEqual(src.m.trunk8.count(), st.m.trunk8.count());
    var sc = dsv41.Scope.init(gpa, st.m.s);
    defer sc.deinit();
    var compared: usize = 0;
    for (src.m.trunk8.w, st.m.trunk8.w) |a, b| {
        try testing.expectEqual(a == null, b == null);
        const x = (a orelse continue).hint8;
        const y = b.?.hint8;
        try testing.expect(try bits(&sc, x.q, y.q, .int8));
        try testing.expect(try bits(&sc, x.s, y.s, .uint32));
        compared += 1;
    }
    try testing.expectEqual(@as(usize, 15), compared);
    // The bill: the stored copies at level 5's bytes, with no environment set.
    try testing.expectEqual(pfint8.Plan.of(pfint8.HINT8_LEVEL, pfint8.wideLayers(&st.m.cfg), pfint8.factsOf(&st.m.cfg)).residentBytes(&st.m.cfg), pfint8.residentBytes(&st.m.cfg));
    try testing.expect(pfint8.residentBytes(&st.m.cfg) > 0);
    try testing.expectEqual(st.m.trunk8.bytes(), pfint8.residentBytes(&st.m.cfg));
    // The forward: the stored load's logits are the converted load's, bit for bit, on the epilogue route.
    const p = try testing.allocator.alloc(u32, 1200);
    defer testing.allocator.free(p);
    for (p, 0..) |*t, i| t.* = @intCast((i * 7919 + 11) % 1024);
    const ya = blk: {
        const lv = env.override(.NVFP4_DS41_PF_INT8, "5");
        defer lv.restore();
        break :blk try forward(src, p);
    };
    defer _ = mlx.mlx_array_free(ya.y);
    const yb = try forward(st, p);
    defer _ = mlx.mlx_array_free(yb.y);
    std.debug.print("[dsv41-hint8-pack] fixture: 15 stored weights = the convert's bytes; forward 1,200 rows: converted {d} calls from codes, stored {d}; logits {s}\n", .{ ya.ready, yb.ready, if (try bits(&sc, ya.y, yb.y, .uint32)) "the same bits" else "DIFFER" });
    try testing.expectEqual(@as(u32, 12), yb.ready);
    try testing.expect(try bits(&sc, ya.y, yb.y, .uint32));
}

test "dsv41 hint8 pack: the environment's choice wins over a marked pack: PF_INT8=4 builds level 4 from the MXFP8 rows, precision lossless serves exact, precision lossy reads the stored trunk" {
    if (skip()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const src = try source(gpa);
    defer src.deinit();
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    var pb: [1024]u8 = undefined;
    const dir = try pathOf(&td, &pb);
    try pack.writeShard(gpa, testing.io, src.m, dir);
    const u = Unset.init();
    defer u.restore();
    const layers: u32 = @intCast(src.m.trunk8.plan.layers);
    {
        const o = env.override(.NVFP4_DS41_PF_INT8, "4");
        defer o.restore();
        const fx = try fixture.Fixture.initFullWith(gpa, 8, 1024, seed, .{ .dir = dir, .layers = layers });
        defer fx.deinit();
        try testing.expectEqual(@as(u32, 4), fx.m.trunk8.plan.level);
        try testing.expect(fx.m.trunk8.count() > 0 and fx.m.trunk8.w[0].? == .kit);
    }
    {
        const o = env.override(.NVFP4_DS41_PRECISION, "lossless");
        defer {
            o.restore();
            lev.refresh();
        }
        lev.refresh();
        const fx = try fixture.Fixture.initFullWith(gpa, 8, 1024, seed, .{ .dir = dir, .layers = layers });
        defer fx.deinit();
        try testing.expectEqual(@as(u32, 0), fx.m.trunk8.plan.level);
    }
    {
        const o = env.override(.NVFP4_DS41_PRECISION, "lossy");
        defer {
            o.restore();
            lev.refresh();
        }
        lev.refresh();
        const fx = try fixture.Fixture.initFullWith(gpa, 8, 1024, seed, .{ .dir = dir, .layers = layers });
        defer fx.deinit();
        try testing.expectEqual(pfint8.HINT8_LEVEL, fx.m.trunk8.plan.level);
        try testing.expectEqual(@as(usize, 15), fx.m.trunk8.count());
    }
}

test "dsv41 hint8 pack: the parse refuses by name a written shard whose form, sites, layer count or convert differs from the marker's, and takes the true one; the load refuses a missing, extra or foreign weight, a missing shard or a marker of other layers" {
    if (skip()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const src = try source(gpa);
    defer src.deinit();
    const layers: u32 = @intCast(src.m.trunk8.plan.layers);
    const u = Unset.init();
    defer u.restore();
    // The parse: the converter's shard, its header read as a pack's (kit MemDir), held to the marker.
    const MemDir = @import("mlx_serve").sdk.fixture.MemDir;
    const cfg = try marker.withMarker(gpa, "{\"model_type\":\"deepseek_v41\"}", layers);
    defer gpa.free(cfg);
    const P = struct { plant: pack.Plant, e: ?marker.Error };
    for ([_]P{
        .{ .plant = .{}, .e = null },
        .{ .plant = .{ .format = "I8-H256-B256F" }, .e = error.Hint8ShardFormat },
        .{ .plant = .{ .sites = "wq_b,wo_b" }, .e = error.Hint8ShardSites },
        .{ .plant = .{ .layers = layers + 1 }, .e = error.Hint8ShardLayers },
        .{ .plant = .{ .convert = "hint8-rf-retrofit/0" }, .e = error.Hint8ShardConvert },
    }) |c| {
        var td = testing.tmpDir(.{});
        defer td.cleanup();
        var pb: [1024]u8 = undefined;
        const dir = try pathOf(&td, &pb);
        try pack.writeShardPlanted(gpa, testing.io, src.m, dir, c.plant);
        const bytes = try td.dir.readFileAlloc(testing.io, marker.file, gpa, .limited(2 << 30));
        defer gpa.free(bytes);
        const md: MemDir = .{ .files = &.{.{ .name = marker.file, .bytes = bytes }} };
        const pd = md.packDir();
        if (c.e) |e| try testing.expectError(e, marker.read(cfg, &pd)) else try testing.expectEqual(layers, (try marker.read(cfg, &pd)).?.layers);
    }
    {
        const md: MemDir = .{ .files = &.{} };
        const pd = md.packDir();
        try testing.expectError(error.Hint8ShardMissing, marker.read(cfg, &pd));
    }
    // The load: the shard's tensors held to the plan and to this build's convert.
    const E = pfint8.Stored.Error;
    const L = struct { plant: pack.Plant, write: bool = true, layers: ?u32 = null, e: E };
    for ([_]L{
        .{ .plant = .{ .drop = 3 }, .e = error.Dsv41Hint8StoredTensor },
        .{ .plant = .{ .extra = true }, .e = error.Dsv41Hint8StoredTensor },
        .{ .plant = .{ .zero_first = true }, .e = error.Dsv41Hint8StoredNotThisConvert },
        .{ .plant = .{}, .write = false, .e = error.Dsv41Hint8StoredOpen },
        .{ .plant = .{}, .layers = layers + 1, .e = error.Dsv41Hint8StoredLayers },
    }) |c| {
        var td = testing.tmpDir(.{});
        defer td.cleanup();
        var pb: [1024]u8 = undefined;
        const dir = try pathOf(&td, &pb);
        if (c.write) try pack.writeShardPlanted(gpa, testing.io, src.m, dir, c.plant);
        const live = pfint8.live.load(.monotonic);
        try testing.expectError(c.e, fixture.Fixture.initFullWith(gpa, 8, 1024, seed, .{ .dir = dir, .layers = c.layers orelse layers }));
        // A refused load leaves no int8 weight behind.
        try testing.expectEqual(live, pfint8.live.load(.monotonic));
    }
}

test "dsv41 hint8 pack: the writer's own check reads its shard back before config.json: the first weight's codes zeroed are refused by name, the true shard passes" {
    if (skip()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const src = try source(gpa);
    defer src.deinit();
    for ([_]bool{ true, false }) |planted| {
        var td = testing.tmpDir(.{});
        defer td.cleanup();
        var pb: [1024]u8 = undefined;
        const dir = try pathOf(&td, &pb);
        if (planted) {
            try pack.writeShardPlanted(gpa, testing.io, src.m, dir, .{ .zero_first = true });
            try testing.expectError(error.Dsv41Hint8StoredNotThisConvert, pack.verifyShard(gpa, testing.io, src.m, dir));
        } else {
            try pack.writeShard(gpa, testing.io, src.m, dir);
            try pack.verifyShard(gpa, testing.io, src.m, dir);
        }
    }
}

//! The pack's image hooks: plan a decoded image as the release's processor does (`vision.preprocess`), encode it with
//! the tower (the whole span: start, rows with their newlines, end) and lay out its placeholder run, every span
//! position carrying `image_token_id`. The host calls them on rank zero alone and hands both ranks the rows with the
//! prompt's steps, so the other rank reads no tower.
//! copied_from: mlx-serve src/plugins/deepseek_v41/media.zig at 60ae12c3 (trimmed to the tower read per image).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const log = kit.log;
const weights_load = kit.weights.load;
const vision = @import("vision.zig");
const config = @import("config.zig");
const Verdict = abi.Verdict;
const gpa = std.heap.c_allocator;

/// The table over a plugin's loaded model: the pack's directory (`dir`), its whole config (`cfg`) and the stream (`s`).
pub fn Hooks(comptime Model: type) type {
    return struct {
        pub const table: abi.MediaHooks = .{ .tower = &tower, .prepare = &prepare, .placeholder_rows = &placeholderRows };

        fn tower(mp: *anyopaque, item: *const abi.MediaItem, out: *abi.Array) callconv(.c) Verdict {
            const m: *Model = @ptrCast(@alignCast(mp));
            const rows = encode(m.dir, &m.cfg, item, m.s) catch |e| {
                log.err("dsv41_tp: the vision tower read for this image failed ({s})\n", .{@errorName(e)});
                return Verdict.named(.failed, @errorName(e));
            };
            out.* = .{ .ctx = rows.ctx };
            return .ok;
        }
    };
}

/// The span an image of ViT grid `gh x gw` takes in the prompt.
pub fn spanRows(c: *const config.Config, gh: u32, gw: u32) usize {
    const ds = c.dv_downsample;
    return vision.spanTokens((gh + ds - 1) / ds, (gw + ds - 1) / ds);
}

pub fn prepare(p: *const abi.Parsed, in: *const abi.MediaInput, budget: u64, out: *abi.MediaItem) callconv(.c) Verdict {
    _ = budget; // the release's processor bounds the image by its own token budget
    if (in.kind != .image or in.frames != 1) return Verdict.refuse(.unsupported, "dsv41_tp: images only");
    const c = config.of(p);
    const px = vision.preprocess(gpa, in.rgb.slice(), in.height, in.width, c.vision_patch_size, c.dv_downsample, c.dv_max_image_tokens, c.dv_min_pixels, c.dv_max_wh_ratio) catch
        return Verdict.refuse(.failed, "dsv41_tp: the image's dimensions have no grid");
    // Host bytes (float32, a row per grid cell): the engine copies them into the array the tower reads, on the inference
    // thread, then frees them through `freeBytes`.
    out.* = .{
        .kind = .image,
        .rows = @intCast(spanRows(c, px.grid_h, px.grid_w)),
        .grid = .{ 1, px.grid_h, px.grid_w },
        .bytes = .of(px.bytes),
        .free = &freeBytes,
    };
    return .ok;
}

fn freeBytes(item: *abi.MediaItem) callconv(.c) void {
    gpa.free(@constCast(item.bytes.slice()));
    item.bytes = .{};
}

/// The image's span `[1, rows, hidden]` on a tower read from `dir` for it and freed before this returns: the tower is
/// 785 MB that rank zero would otherwise hold beside its half of the model.
fn encode(dir: []const u8, c: *const config.Config, item: *const abi.MediaItem, s: mlx.mlx_stream) !mlx.mlx_array {
    const rows = blk: {
        var w = try towerWeights(dir);
        defer w.deinit();
        var t = try vision.Dsv41Vision.init(gpa, c, &w, s);
        defer t.deinit();
        const rows = try t.forward(.{ .ctx = item.pixels.ctx }, item.grid[1], item.grid[2]);
        errdefer _ = mlx.mlx_array_free(rows);
        try mlx.check(mlx.mlx_array_eval(rows));
        break :blk rows;
    };
    // the tower's buffers back to the system
    _ = mlx.mlx_clear_cache();
    return rows;
}

fn towerWeights(dir: []const u8) !kit.weights.resident.Weights {
    const io = std.Io.Threaded.global_single_threaded.io();
    return weights_load.loadWeightsOpt(io, gpa, dir, .{ .vision = true, .dsv41 = true, .keep_f16 = true, .skip = &notVision });
}

fn notVision(key: []const u8) bool {
    const k = if (std.mem.startsWith(u8, key, weights_load.dsv41_text_prefix)) key[weights_load.dsv41_text_prefix.len..] else key;
    return !weights_load.dsv41VisionKey(k) or splitCopy(k);
}

/// The tower's split copies a repack ships beside the fused `attn.wqkv` and `mlp.w1` the tower reads (vision.zig).
fn splitCopy(k: []const u8) bool {
    if (!std.mem.startsWith(u8, k, "vision.blocks.")) return false;
    for ([_][]const u8{ ".attn.q_proj.", ".attn.k_proj.", ".attn.v_proj.", ".mlp.gate_proj.", ".mlp.up_proj." }) |part| {
        if (std.mem.indexOf(u8, k, part) != null) return true;
    }
    return false;
}

pub fn placeholderRows(p: *const abi.Parsed, item: *const abi.MediaItem, _: *const abi.TextTokens, out: [*]u32, cap: u32) callconv(.c) u32 {
    const n = @min(item.rows, cap);
    @memset(out[0..n], config.of(p).image_token_id);
    return n;
}

// ── tests ──

const testing = std.testing;
const fixture = @import("../deepseek_v4/fixture.zig");

test "dsv41_tp images: a picture's span comes from a tower read for it alone, between its three learned rows" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const files = try fixture.v41ImageFiles(arena.allocator(), 7);
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    for (files) |f| try td.dir.writeFile(testing.io, .{ .sub_path = f.name, .data = f.bytes });
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path[0..try td.dir.realPath(testing.io, &path)];
    const mem: kit.sdk.fixture.MemDir = .{ .files = files };
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&mem.packDir(), .of(files[0].bytes), .{}, false, &p).isOk());
    defer config.freeParsed(&p);
    // Nothing of the text model and no split copy is read with it.
    var w = try towerWeights(dir);
    defer w.deinit();
    try testing.expectEqual(13, w.count());
    try testing.expect(w.get("vision.blocks.0.attn.wqkv.weight") != null and w.get("vision.blocks.0.attn.q_proj.weight") == null);

    const Model = struct { dir: []const u8, cfg: config.Config, s: mlx.mlx_stream };
    const hooks = Hooks(Model).table;
    var m: Model = .{ .dir = dir, .cfg = config.of(&p).*, .s = mlx.mlx_default_cpu_stream_new() };
    defer _ = mlx.mlx_stream_free(m.s);
    var spans: [2]mlx.mlx_array = undefined;
    var rows: usize = 0;
    // 90 x 50 pixels take 4 x 7 patches, padded to 2 x 3 merged ones with a newline a row, a start and an end.
    for (&spans, [_]u8{ 7, 11 }) |*span, k| {
        var rgb: [90 * 50 * 3]u8 = undefined;
        for (&rgb, 0..) |*v, i| v.* = @truncate(i * k);
        const in: abi.MediaInput = .{ .kind = .image, .rgb = .of(&rgb), .width = 90, .height = 50, .frames = 1 };
        var item: abi.MediaItem = .{};
        try testing.expect(hooks.prepare(&p, &in, 0, &item).isOk());
        defer item.free.?(&item);
        const patches: c_int = @intCast(item.grid[1] * item.grid[2]);
        const pixels = mlx.mlx_array_new_data(item.bytes.slice().ptr, &[_]c_int{ patches, 3 * 14 * 14 }, 2, .float32);
        defer _ = mlx.mlx_array_free(pixels);
        item.pixels = .{ .ctx = pixels.ctx };
        var out: abi.Array = .{};
        try testing.expect(hooks.tower(&m, &item, &out).isOk());
        rows = item.rows;
        const got: mlx.mlx_array = .{ .ctx = out.ctx };
        defer _ = mlx.mlx_array_free(got);
        try testing.expectEqualSlices(c_int, &.{ 1, @intCast(rows), 128 }, mlx.getShape(got));
        span.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(span, got, .float32, m.s));
        try mlx.check(mlx.mlx_array_eval(span.*));
        var ids: [64]u32 = undefined;
        const none: abi.TextTokens = .{ .ctx = null, .encode = undefined };
        const n = hooks.placeholder_rows.?(&p, &item, &none, &ids, ids.len);
        try testing.expectEqual(rows, n);
        for (ids[0..n]) |id| try testing.expectEqual(fixture.v41_image_token, id);
    }
    defer for (spans) |x| {
        _ = mlx.mlx_array_free(x);
    };
    try testing.expectEqual(2 * (3 + 1) + 2, rows);
    const a = mlx.mlx_array_data_float32(spans[0]).?[0 .. rows * 128];
    const b = mlx.mlx_array_data_float32(spans[1]).?[0 .. rows * 128];
    for ([_][]const u8{ "image_start", "image_newline", "image_newline", "image_end" }, [_]usize{ 0, 4, 8, 9 }) |name, at| {
        var learned = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(learned);
        try mlx.check(mlx.mlx_astype(&learned, w.get(name).?, .float32, m.s));
        try mlx.check(mlx.mlx_array_eval(learned));
        try testing.expectEqualSlices(f32, mlx.mlx_array_data_float32(learned).?[0..128], a[at * 128 ..][0..128]);
    }
    for ([_]usize{ 1, 2, 3, 5, 6, 7 }) |at| try testing.expect(!std.mem.eql(f32, a[at * 128 ..][0..128], b[at * 128 ..][0..128]));
}

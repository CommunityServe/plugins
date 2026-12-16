//! copied_from: src/host/media/decode.zig@e64c777a
const std = @import("std");
const kit = @import("mlx_serve");
const qwen = kit.vision.qwen_vision;
const Allocator = std.mem.Allocator;

extern "c" fn stbi_info_from_memory([*]const u8, c_int, *c_int, *c_int, *c_int) c_int;
extern "c" fn WebPGetInfo([*]const u8, usize, *c_int, *c_int) c_int;
extern "c" fn stbi_load_from_memory([*]const u8, c_int, *c_int, *c_int, *c_int, c_int) ?[*]u8;
extern "c" fn stbi_image_free(?*anyopaque) void;
extern "c" fn WebPDecodeRGB([*]const u8, usize, *c_int, *c_int) ?[*]u8;
extern "c" fn WebPFree(?*anyopaque) void;

pub const ImageData = struct { pixels: []f32, grid_h: u32, grid_w: u32 };
pub const Config = struct {
    image_token_id: u32 = 0,
    video_token_id: u32 = 0,
    vision_start_token_id: u32 = 0,
    vision_end_token_id: u32 = 0,
    vision_config: ?struct {
        depth: u32,
        hidden_size: u32,
        num_heads: u32,
        num_position_embeddings: u32,
        out_hidden_size: u32,
        patch_size: u32,
        temporal_patch_size: u32,
        spatial_merge_size: u32,
    } = null,

    fn reserved(self: Config) [4]u32 {
        return .{ self.image_token_id, self.video_token_id, self.vision_start_token_id, self.vision_end_token_id };
    }

    pub fn validateIds(self: Config, vocab: u32, embed: []const c_int, head: []const c_int, hidden: u32) !void {
        for ([_][]const c_int{ embed, head }) |shape| {
            if (shape.len != 2 or shape[0] < vocab or shape[1] != hidden) return error.ClefVocabMismatch;
        }
        const ids = self.reserved();
        for (ids, 0..) |id, i| {
            if (id == 0 and self.vision_config == null) continue;
            if (id == 0 or id >= vocab or std.mem.indexOfScalar(u32, ids[0..i], id) != null) return error.ClefVocabMismatch;
        }
    }

    pub fn checkText(self: Config, ids: []const u32) !void {
        for (self.reserved()) |id| {
            if (id != 0 and std.mem.indexOfScalar(u32, ids, id) != null) return error.ClefReservedToken;
        }
    }

    pub fn geometry(self: Config, hidden: u32) !qwen.QwenVision.Geometry {
        const c = self.vision_config orelse return error.ClefNoVision;
        if (c.depth != 27 or c.hidden_size != 1152 or c.num_heads != 16 or c.num_position_embeddings != 2304 or
            c.out_hidden_size != hidden or c.patch_size != patch or c.temporal_patch_size != temporal or c.spatial_merge_size != merge) return error.ClefUnsupportedVision;
        return .{ .depth = c.depth, .hidden = c.hidden_size, .heads = c.num_heads, .head_dim = c.hidden_size / c.num_heads, .num_pos_emb = c.num_position_embeddings, .out_hidden = hidden, .patch = patch, .temporal_patch = temporal, .merge = merge };
    }
};

pub const patch = 16;
pub const temporal = 2;
pub const merge = 2;

pub fn keep(_: *const anyopaque, name: []const u8) bool {
    return std.mem.startsWith(u8, name, "model.visual.") or std.mem.startsWith(u8, name, "vision_tower.");
}

fn checkShape(shape: []const c_int, expected: []const c_int) !void {
    if (!std.mem.eql(c_int, shape, expected)) return error.ClefBadVisionWeight;
}

const Weights = kit.weights.load.Weights;
fn shapeOf(w: *const Weights, name: []const u8) ![]const c_int {
    const tensor = w.get(name) orelse return error.ClefBadVisionWeight;
    if (kit.mlx.mlx_array_dtype(tensor) != .bfloat16) return error.ClefBadVisionWeight;
    return kit.mlx.getShape(tensor);
}

fn pair(w: *const Weights, prefix: []const u8, comptime name: []const u8, shape: []const c_int) !void {
    var buf: [128]u8 = undefined;
    try checkShape(try shapeOf(w, try std.fmt.bufPrint(&buf, "{s}" ++ name ++ ".weight", .{prefix})), shape);
    try checkShape(try shapeOf(w, try std.fmt.bufPrint(&buf, "{s}" ++ name ++ ".bias", .{prefix})), shape[0..1]);
}

pub fn validateTower(w: *const Weights, g: qwen.QwenVision.Geometry) !void {
    const prefix = qwen.resolveVisionPrefix(w) orelse return error.ClefBadVisionWeight;
    const h: c_int = @intCast(g.hidden);
    const out: c_int = @intCast(g.out_hidden);
    const merged = h * merge * merge;
    // The MLX conversion stores the Conv3d filters channels-last.
    const channels_last = std.mem.eql(u8, prefix, "vision_tower.");
    try pair(w, prefix, "patch_embed.proj", if (channels_last) &.{ h, temporal, patch, patch, 3 } else &.{ h, 3, temporal, patch, patch });
    var buf: [64]u8 = undefined;
    try checkShape(try shapeOf(w, try std.fmt.bufPrint(&buf, "{s}pos_embed.weight", .{prefix})), &.{ @intCast(g.num_pos_emb), h });
    for (0..g.depth) |i| {
        const block = try std.fmt.bufPrint(&buf, "{s}blocks.{d}.", .{ prefix, i });
        try pair(w, block, "norm1", &.{h});
        try pair(w, block, "norm2", &.{h});
        try pair(w, block, "attn.qkv", &.{ 3 * h, h });
        try pair(w, block, "attn.proj", &.{ h, h });
        try pair(w, block, "mlp.linear_fc1", &.{ 4304, h });
        try pair(w, block, "mlp.linear_fc2", &.{ h, 4304 });
    }
    try pair(w, prefix, "merger.norm", &.{h});
    try pair(w, prefix, "merger.linear_fc1", &.{ merged, merged });
    try pair(w, prefix, "merger.linear_fc2", &.{ out, merged });
}

pub const Budget = struct {
    source_pixels: u64 = 0,
    tokens: usize = 0,
    bytes: u64 = 0,

    fn add(b: *Budget, height: u32, width: u32, limit: usize) !qwen.Resized {
        const area = @as(u64, height) * width;
        if (area == 0 or height > 16384 or width > 16384 or area > 16 << 20 or b.source_pixels + area > 32 << 20) return error.ClefImageTooLarge;
        const bounds = qwen.effectivePixelBounds(65536, 16777216);
        const r = qwen.smartResizeImage(height, width, patch * merge, bounds.min, bounds.max);
        const resized = @as(u64, r.h) * r.w;
        if (resized == 0 or resized > bounds.max) return error.ClefBadImages;
        const tokens = qwen.imageTokenCount(r, patch, merge) + 2;
        if (b.tokens + tokens > limit) return error.TooManyInputTokens;
        b.tokens += tokens;
        b.source_pixels += area;
        // The tower materializes scores, scaled scores and probabilities in f32 for 16 heads.
        const n = resized / (patch * patch);
        b.bytes += 3 * 16 * n * n * 4 + 32 * n * 1152 * 4 + area * 16 + resized * 64;
        return r;
    }

    pub fn checkRoom(b: Budget, room: u64) !void {
        if (b.bytes > room) return error.ClefVisionMemory;
    }
};

pub fn checkCancelled(progress: *const kit.abi.media.Progress) !void {
    if (progress.boundary(progress.ctx)) return error.Cancelled;
}

pub const Source = struct {
    data: []u8,
    width: u32,
    height: u32,
    resized: qwen.Resized,
    webp: bool,
};

const Plan = struct { sources: []const Source = &.{}, budget: Budget = .{} };

pub fn planImages(arena: Allocator, request: std.json.Value, limit: usize, progress: ?*const kit.abi.media.Progress) !Plan {
    const value = request.object.get("images") orelse return .{};
    if (value == .null) return .{};
    if (value != .array or value.array.items.len > 16) return error.ClefBadImages;
    const sources = try arena.alloc(Source, value.array.items.len);
    var budget: Budget = .{};
    for (value.array.items, sources) |item, *src| {
        if (progress) |p| try checkCancelled(p);
        if (item != .string) return error.ClefBadImages;
        src.* = try probe(arena, item.string, &budget, limit);
    }
    return .{ .sources = sources, .budget = budget };
}

fn probe(a: Allocator, input: []const u8, budget: *Budget, limit: usize) !Source {
    if (std.mem.startsWith(u8, input, "http:") or std.mem.startsWith(u8, input, "https:")) return error.ClefImageUrlUnsupported;
    const raw = if (std.mem.startsWith(u8, input, "data:")) blk: {
        const sep = std.mem.indexOf(u8, input, ";base64,") orelse return error.ClefBadImages;
        if (std.mem.eql(u8, input[0..sep], "data:image/x-mlx-pixels")) return error.ClefBadImages;
        break :blk input[sep + 8 ..];
    } else input;
    const decoder = std.base64.standard.Decoder;
    const len = decoder.calcSizeForSlice(raw) catch return error.ClefBadImages;
    if (len == 0 or len > std.math.maxInt(c_int)) return error.ClefBadImages;
    const data = try a.alloc(u8, len);
    errdefer a.free(data);
    decoder.decode(data, raw) catch return error.ClefBadImages;
    var w: c_int = 0;
    var h: c_int = 0;
    var channels: c_int = 0;
    const webp = stbi_info_from_memory(data.ptr, @intCast(len), &w, &h, &channels) == 0;
    if (webp and WebPGetInfo(data.ptr, len, &w, &h) == 0) return error.ClefBadImages;
    if (w <= 0 or h <= 0) return error.ClefBadImages;
    const r = try budget.add(@intCast(h), @intCast(w), limit);
    return .{ .data = data, .width = @intCast(w), .height = @intCast(h), .resized = r, .webp = webp };
}

pub fn decode(a: Allocator, src: Source) !ImageData {
    var w: c_int = 0;
    var h: c_int = 0;
    var channels: c_int = 0;
    // The release processor discards alpha without compositing.
    const rgb = (if (src.webp) WebPDecodeRGB(src.data.ptr, src.data.len, &w, &h) else stbi_load_from_memory(src.data.ptr, @intCast(src.data.len), &w, &h, &channels, 3)) orelse return error.ClefBadImages;
    defer if (src.webp) WebPFree(rgb) else stbi_image_free(rgb);
    const width = src.width;
    const height = src.height;
    if (w != width or h != height) return error.ClefBadImages;
    const r = src.resized;
    const chw = try a.alloc(f32, 3 * r.h * r.w);
    defer a.free(chw);
    try qwen.resizeRgbNormalizedChw(a, chw, rgb[0 .. @as(usize, height) * width * 3], height, width, r.h, r.w, .bicubic);
    const pixels = try a.alloc(f32, chw.len * temporal);
    qwen.buildPixelValues(pixels, chw, 3, r.h, r.w, patch, temporal, merge);
    return .{ .pixels = pixels, .grid_h = r.h / patch, .grid_w = r.w / patch };
}

const sample = Config{ .image_token_id = 4, .vision_start_token_id = 5, .vision_end_token_id = 6, .video_token_id = 7 };

test "clef2: every vision ID is distinct and fits vocabulary, embeddings and head" {
    const t = std.testing;
    try sample.validateIds(8, &.{ 8, 4 }, &.{ 8, 4 }, 4);
    inline for (.{ "image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id" }) |key| {
        var cfg = sample;
        @field(cfg, key) = 8;
        try t.expectError(error.ClefVocabMismatch, cfg.validateIds(8, &.{ 9, 4 }, &.{ 9, 4 }, 4));
    }
    try t.expectError(error.ClefVocabMismatch, sample.validateIds(8, &.{ 7, 4 }, &.{ 8, 4 }, 4));
    try t.expectError(error.ClefVocabMismatch, sample.validateIds(8, &.{ 8, 4 }, &.{ 7, 4 }, 4));
    var duplicate = sample;
    duplicate.vision_start_token_id = sample.image_token_id;
    try t.expectError(error.ClefVocabMismatch, duplicate.validateIds(8, &.{ 8, 4 }, &.{ 8, 4 }, 4));
}

test "clef2: user tokens cannot create a media span or splice" {
    try sample.checkText(&.{ 1, 0, 3 });
    for (4..8) |id| try std.testing.expectError(error.ClefReservedToken, sample.checkText(&.{ 1, @intCast(id) }));
}

test "clef2: the patch bias must match the tower width" {
    try checkShape(&.{1152}, &.{1152});
    try std.testing.expectError(error.ClefBadVisionWeight, checkShape(&.{1151}, &.{1152}));
}

test "clef2: probe bounds source pixels, aggregate and merged tokens" {
    var b: Budget = .{};
    try std.testing.expectError(error.ClefImageTooLarge, b.add(20000, 20000, 16384));
    try std.testing.expectError(error.TooManyInputTokens, b.add(4096, 4096, 2305));
    _ = try b.add(256, 256, 132);
    _ = try b.add(256, 256, 132);
    try std.testing.expectError(error.TooManyInputTokens, b.add(256, 256, 132));
    b = .{ .source_pixels = 32 * 1024 * 1024 };
    try std.testing.expectError(error.ClefImageTooLarge, b.add(256, 256, 16384));
}

test "clef2: image peak includes quadratic attention and refuses a tight working set" {
    var b: Budget = .{};
    _ = try b.add(1536, 1536, 16384);
    const scores = 16 * 9216 * 9216 * 4;
    try std.testing.expect(b.bytes > scores);
    try std.testing.expectError(error.ClefVisionMemory, b.checkRoom(scores));
    try b.checkRoom(b.bytes);
}

test "clef2: cancellation stops the next image before decoding" {
    const Cancel = struct {
        fn boundary(_: ?*anyopaque) callconv(.c) bool {
            return true;
        }
    };
    try std.testing.expectError(error.Cancelled, checkCancelled(&.{ .ctx = null, .boundary = Cancel.boundary, .report = undefined }));
}

test "clef2: keep only vision keys for the MLX and original towers" {
    try std.testing.expect(keep(&sample, "vision_tower.patch_embed.proj.weight"));
    try std.testing.expect(keep(&sample, "model.visual.blocks.0.attn.qkv.bias"));
    try std.testing.expect(!keep(&sample, "language_model.lm_head.weight"));
}

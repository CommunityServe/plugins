//! copied_from: src/plugins/clef/config.zig@e64c777a
const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.media;
const fixture = kit.sdk.fixture;
const ple = kit.weights.pack_index;
const bill = kit.bill.media;

pub const plugin = kit.sdk.Plugin{ .name = "clef2", .kind = .media, .claims = &.{"clef2"} };
pub const modality: abi.Modality = .decision;
pub const required_file = "joint_head.safetensors";

pub fn claims(model_type: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Claim {
    if (!std.mem.eql(u8, model_type.slice(), "qwen4_moe") or !dir.has("joint_head_config.json")) return .no;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const text = readText(arena.allocator(), dir) catch return .no;
    const dtype = text.get("dtype") orelse return .no;
    return if (dtype == .string and std.mem.eql(u8, dtype.string, "bfloat16")) .by_marker else .no;
}

pub fn checkDepth(a: std.mem.Allocator, bytes: []const u8) !void {
    var scanner = std.json.Scanner.initCompleteInput(a, bytes);
    defer scanner.deinit();
    while (try scanner.next() != .end_of_document) {
        if (scanner.stackHeight() > 128) return error.ClefConfigTooDeep;
    }
}

fn readText(a: std.mem.Allocator, dir: *const abi.PackDir) !std.json.ObjectMap {
    var why: abi.Verdict = .{};
    const size = dir.fileBytes("config.json");
    if (size == 0 or size > 1 << 20) return error.InvalidConfig;
    const bytes = dir.readFile("config.json", try a.alloc(u8, @intCast(size)), &why) orelse return error.InvalidConfig;
    const root = try std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{});
    if (root != .object) return error.InvalidConfig;
    const text = root.object.get("text_config") orelse root;
    if (text != .object) return error.InvalidConfig;
    for ([_][]const u8{ "quantization", "quantization_config", "expert_quant", "trunk_quant" }) |field| {
        if (root.object.contains(field) or text.object.contains(field)) return error.UnsupportedQuantization;
    }
    return text.object;
}

pub fn caps(dir: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    _ = dir;
    out.* = .{};
}

pub fn billLoad(dir: *const abi.PackDir, m: *const abi.Machine) callconv(.c) u64 {
    _ = m;
    // The bill has no error channel. Leave room for other reservations in the host's u64 sum.
    return indexedBill(dir) catch std.math.maxInt(u48);
}

fn hasTable(a: std.mem.Allocator, dir: *const abi.PackDir) bool {
    const text = readText(a, dir) catch return false;
    const ids = text.get("ple_layer_ids") orelse return false;
    const layers = text.get("num_hidden_layers") orelse return false;
    if (ids != .array or ids.array.items.len != 1 or layers != .integer) return false;
    const id = ids.array.items[0];
    return id == .integer and id.integer > 0 and id.integer <= layers.integer;
}

// The index can put table shards below the root. Only discount a mapped region in its shard of record.
pub fn indexedBill(dir: *const abi.PackDir) !u64 {
    const index = "model.safetensors.index.json";
    const head = "joint_head.safetensors";
    const head_bytes = dir.fileBytes(head);
    if (head_bytes == 0) return error.IncompleteEstimate;
    const n = dir.fileBytes(index);
    if (n == 0) {
        // The text fixture has a single unindexed backbone.
        var buf: [16384]u8 = undefined;
        var entries = dir.entries("", &buf) orelse return error.IncompleteEstimate;
        while (entries.next()) |name| {
            if (std.mem.eql(u8, name, index)) return error.IncompleteEstimate;
            if (std.mem.endsWith(u8, name, ".safetensors") and !std.mem.eql(u8, name, head) and
                !std.mem.eql(u8, name, "model.safetensors")) return error.IncompleteEstimate;
        }
        const backbone = dir.fileBytes("model.safetensors");
        if (backbone == 0) return error.IncompleteEstimate;
        return @max(try std.math.add(u64, backbone, head_bytes), bill.safetensorsIn(dir, ""));
    }
    if (n > 64 << 20) return error.IncompleteEstimate;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var why: abi.Verdict = .{};
    const bytes = dir.readFile(index, try a.alloc(u8, @intCast(n)), &why) orelse return error.NoIndex;
    const owners = try ple.weightMap(a, bytes);
    var shards: std.StringHashMapUnmanaged(bool) = .empty;
    var it = owners.iterator();
    while (it.next()) |e| {
        if (e.value_ptr.* != .string) return error.IncompleteEstimate;
        const name = e.value_ptr.string;
        if (!ple.validFileName(name)) return error.InvalidShardName;
        const shard = try shards.getOrPut(a, name);
        if (!shard.found_existing) shard.value_ptr.* = false;
        if (ple.embeddedTensorName(e.key_ptr.*)) shard.value_ptr.* = true;
    }
    _ = shards.remove(head);
    const buf: []u8 = if (ple.hasEmbeddedShards(owners)) try a.alloc(u8, 64 << 20) else &.{};
    const mapped = buf.len != 0 and hasTable(a, dir);
    var total: u64 = 0;
    var files = shards.iterator();
    while (files.next()) |shard| {
        const name = shard.key_ptr.*;
        const size = dir.fileBytes(name);
        if (size == 0) return error.IncompleteEstimate;
        const paged = if (mapped and shard.value_ptr.*)
            mappedBytes(dir, name, size, owners, buf) catch 0
        else
            0;
        total = try std.math.add(u64, total, size - paged);
    }
    if (total == 0) return error.NoIndex;
    return std.math.add(u64, total, head_bytes);
}

fn mappedBytes(dir: *const abi.PackDir, file: []const u8, size: u64, owners: std.json.ObjectMap, buf: []u8) !u64 {
    var len: usize = 0;
    if (!dir.safetensors_header(dir.ctx, .of(file), buf.ptr, buf.len, &len).isOk()) return error.InvalidHeader;
    const header = try std.json.parseFromSlice(std.json.Value, std.heap.page_allocator, buf[0..len], .{});
    defer header.deinit();
    if (header.value != .object) return error.InvalidHeader;
    var total: u64 = 0;
    for (header.value.object.keys()) |name| {
        if (!ple.embeddedTensorName(name)) continue;
        const owner = owners.get(name) orelse continue;
        if (owner != .string or !std.mem.eql(u8, owner.string, file)) continue;
        const region = try ple.embeddedRegion(header.value.object, name, @intCast(size), len + 8);
        total = try std.math.add(u64, total, region.end - region.start);
    }
    if (total > size -| (len + 8)) return error.InvalidHeader;
    return total;
}

test "clef2: the joint head marker only claims the BF16 Qwen4 MoE pack" {
    try std.testing.expectEqualStrings("clef2", plugin.name);
    var files = [_]fixture.File{
        .{ .name = "config.json", .bytes = "{\"model_type\":\"qwen4_moe\",\"text_config\":{\"dtype\":\"bfloat16\"}}" },
        .{ .name = "joint_head_config.json", .bytes = "{}" },
    };
    const mem: fixture.MemDir = .{ .files = &files };
    try std.testing.expectEqual(abi.Claim.by_marker, claims(.of("qwen4_moe"), &mem.packDir()));
    try std.testing.expectEqual(abi.Claim.no, claims(.of("qwen3_5"), &mem.packDir()));
    const plain: fixture.MemDir = .{ .files = files[0..1] };
    try std.testing.expectEqual(abi.Claim.no, claims(.of("qwen4_moe"), &plain.packDir()));
    for ([_][]const u8{ "{", "null", "{\"dtype\":\"bfloat16\",\"quantization\":{\"bits\":4}}", "{\"text_config\":{\"dtype\":\"float16\"}}" }) |bad| {
        files[0].bytes = bad;
        try std.testing.expectEqual(abi.Claim.no, claims(.of("qwen4_moe"), &mem.packDir()));
    }
}
const ple_config = fixture.File{ .name = "config.json", .bytes =
    \\{"model_type":"qwen4_moe","num_experts":4,"num_hidden_layers":4,"ple_layer_ids":[2],"ple_embed_dim":2,"ngram_size":2,
    \\ "heads_per_ngram":1,"ngram_vocab_size_base":2,"make_ngram_vocab_size_divisible_by":2,"split_ngram_parts":1}
};
const key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";

test "clef2: the n-gram table is paged even in a mixed shard with resident weights" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var t = kit.sdk.tensors.Tensors.init(arena.allocator(), 1);
    try t.fill(key, .{}, &.{ 2, 2 }, .BF16, 1);
    try t.fill("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight", .{}, &.{ 2, 2 }, .BF16, 1);
    try t.fill("lm_head.weight", .{}, &.{ 1, 1 }, .BF16, 1);
    const scale = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale";
    try t.fill(scale, .{}, &.{1}, .BF16, 1);
    const shard = try t.bytes();
    var files = [_]fixture.File{
        ple_config,
        .{ .name = "joint_head.safetensors", .bytes = "head" },
        .{ .name = "shard.safetensors", .bytes = shard },
        .{ .name = "model.safetensors.index.json", .bytes = "{\"weight_map\":{\"lm_head.weight\":\"shard.safetensors\",\"" ++ key ++ "\":\"shard.safetensors\"}}" },
    };
    const mem: fixture.MemDir = .{ .files = &files };
    try std.testing.expectEqual(shard.len + 4 - 8, billLoad(&mem.packDir(), &.{}));
    files[0].bytes = "{\"model_type\":\"qwen4_moe\",\"num_hidden_layers\":1,\"ple_layer_ids\":[2]}";
    try std.testing.expectEqual(shard.len + 4, billLoad(&mem.packDir(), &.{}));
    files[0] = ple_config;
    files[3].bytes = "{\"weight_map\":{\"lm_head.weight\":\"shard.safetensors\",\"" ++ scale ++ "\":\"shard.safetensors\"}}";
    try std.testing.expectEqual(shard.len + 4, billLoad(&mem.packDir(), &.{}));
}

test "clef2: an indexed table in a subfolder only discounts its own payload" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var t = kit.sdk.tensors.Tensors.init(arena.allocator(), 1);
    try t.fill(key, .{}, &.{ 2, 2 }, .BF16, 1);
    const shard = try t.bytes();
    var files = [_]fixture.File{
        ple_config,
        .{ .name = "joint_head.safetensors", .bytes = "head" },
        .{ .name = "model.safetensors", .bytes = "backbone" },
        .{ .name = "tables/part0/a.safetensors", .bytes = shard },
        .{ .name = "model.safetensors.index.json", .bytes = "{\"weight_map\":{\"w\":\"model.safetensors\",\"" ++ key ++ "\":\"tables/part0/a.safetensors\"}}" },
    };
    const mem: fixture.MemDir = .{ .files = &files };
    try std.testing.expectEqual(12 + shard.len - 8, billLoad(&mem.packDir(), &.{}));
    files[3].bytes = shard[0 .. shard.len - 1];
    try std.testing.expectEqual(12 + shard.len - 1, billLoad(&mem.packDir(), &.{}));
}

test "clef2: ignore unindexed shards and count the joint head once" {
    const mem: fixture.MemDir = .{ .files = &.{
        .{ .name = "model.safetensors", .bytes = "backbone" },
        .{ .name = "stale.safetensors", .bytes = "unused" },
        .{ .name = "joint_head.safetensors", .bytes = "head" },
        .{ .name = "model.safetensors.index.json", .bytes =
        \\{"weight_map":{"w":"model.safetensors","b":"model.safetensors","head":"joint_head.safetensors"}}
        },
    } };
    try std.testing.expectEqual(12, billLoad(&mem.packDir(), &.{}));
}

test {
    _ = @import("src/schema.zig");
    _ = @import("src/job.zig");
    _ = @import("src/vision.zig");
}

test "clef2: unavailable sizes never lower the admission bill" {
    var files = [_]fixture.File{
        .{ .name = "model.safetensors", .bytes = "backbone" },
        .{ .name = "joint_head.safetensors", .bytes = "head" },
        .{ .name = "model.safetensors.index.json", .bytes =
        \\{"weight_map":{"w":"model.safetensors","b":"missing.safetensors"}}
        },
    };
    const mem: fixture.MemDir = .{ .files = &files };
    try std.testing.expectError(error.IncompleteEstimate, indexedBill(&mem.packDir()));
    try std.testing.expect(billLoad(&mem.packDir(), &.{}) > 1 << 40);
    files[2].bytes = "{\"weight_map\":{\"w\":\"model.safetensors\"}}";
    files[1].bytes = "";
    try std.testing.expectError(error.IncompleteEstimate, indexedBill(&mem.packDir()));
    const single: fixture.MemDir = .{ .files = files[0..2] };
    try std.testing.expect(billLoad(&single.packDir(), &.{}) > 1 << 40);
    files[1].bytes = "head";
    try std.testing.expectEqual(12, billLoad(&single.packDir(), &.{}));
}

test "clef2: config depth is bounded before trunk serialization" {
    var a = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer a.deinit();
    const depth = 300;
    const raw = "{\"dtype\":\"bfloat16\",\"extra\":" ++ @as([depth]u8, @splat('[')) ++ "0" ++ @as([depth]u8, @splat(']')) ++ "}";
    const mem: fixture.MemDir = .{ .files = &.{
        .{ .name = "config.json", .bytes = raw },
        .{ .name = "joint_head_config.json", .bytes = "{}" },
    } };
    try std.testing.expectEqual(abi.Claim.by_marker, claims(.of("qwen4_moe"), &mem.packDir()));
    try std.testing.expectError(error.ClefConfigTooDeep, checkDepth(a.allocator(), raw));
}

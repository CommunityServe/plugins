//! A pack that stores `NVFP4_DS41_PF_INT8=5`'s HINT8-RF trunk: config.json's `hint8_trunk` marker and the side shard it
//! names. MLX-free (the claim's parse reads it); the converter (`src/hint8_pack.zig`) writes both and the load
//! (`pf_int8.trunkLoad`) reads the shard.
//!
//! The pack is a converted 1214 pack, every file of it, plus one side shard, `hint8/trunk.safetensors`: for each wide
//! layer of the CED encoder and each level-5 site, the I8 codes `<key>.weight` [N, K] and the F32 row scales
//! `<key>.scales` [N] that `pf_int8.hint8Of` makes at load from the MXFP8 rows, `<key>` =
//! `model.layers.<i>.hint8_trunk.<slot>`. The MXFP8 trunk stays: decode and every narrow call read it. The marker:
//!
//!     "hint8_trunk": {"format": "I8-H256-RF", "file": "hint8/trunk.safetensors",
//!                     "sites": ["wq_b", "wo_b", "wq_a+wkv", "shared gate+up", "shared down"],
//!                     "layers": 20, "convert": "<convert>"}
//!
//! The shard's `__metadata__` carries the same four facts (`format`, `sites` comma-joined, `layers`, `convert`). The
//! parse (`read`, MLX-free) holds the marker and the shard's header to this build's facts and to each other, and refuses
//! by name where they differ; a pack with the marker then serves level 5 and its bf16 head by default (`pf_int8.levelOf`,
//! `pf_int8.head8Of`). That trunk passed the KLD rule (at most 0.0010 more mean KLD than the f32-attention control, at
//! the 95% bound); the pack's n-gram tables are the source pack's, and HINT4XL tables are an accepted exception to it.
const std = @import("std");
const abi = @import("mlx_serve").abi.plugin;

/// The trunk's form (the HINT8 standard's RF form at H256: every trunk K is a multiple of 256).
pub const format = "I8-H256-RF";
/// The side shard, relative to the pack's directory (a subdirectory: the loader's scan of the pack's root, which the
/// index names, never sees it).
pub const file = "hint8/trunk.safetensors";
/// The convert the stored bytes come from. Its version moves whenever `pf_int8.hint8Of`'s bytes would; a load also
/// converts one stored weight again and refuses a pack whose bytes differ.
pub const convert = "hint8-rf-retrofit/1: TurboNAX hint8_convert.convertLinear (MXFP8 source, row layout), H256, plain rounding";
/// The level-5 sites, in `pf_int8.Slot`'s order: their names in the marker, and their keys' slot names.
pub const sites = [_][]const u8{ "wq_b", "wo_b", "wq_a+wkv", "shared gate+up", "shared down" };
pub const slot_keys = [_][]const u8{ "wq_b", "wo_b", "q_kv", "shared_gu", "shared_down" };
/// `sites`, comma-joined, as the shard's metadata holds them.
pub const sites_joined = "wq_b,wo_b,wq_a+wkv,shared gate+up,shared down";

comptime {
    var s: []const u8 = sites[0];
    for (sites[1..]) |x| s = s ++ "," ++ x;
    if (!std.mem.eql(u8, s, sites_joined)) @compileError("hint8_marker: sites_joined is sites, comma-joined");
}
/// The most layers a marker may name (the runner's own bound on a config's layers).
pub const max_layers = 64;

/// What a valid marker says beyond this build's own constants: how many wide layers the shard holds.
pub const Marker = struct { layers: u32 };

pub const Error = error{ Hint8MarkerNotObject, Hint8MarkerFormat, Hint8MarkerFile, Hint8MarkerSites, Hint8MarkerLayers, Hint8MarkerConvert, Hint8MarkerConfig, Hint8ShardMissing, Hint8ShardHeader, Hint8ShardFormat, Hint8ShardSites, Hint8ShardLayers, Hint8ShardConvert };

/// The reason a refused marker gives, by name.
pub fn why(e: Error) [:0]const u8 {
    return switch (e) {
        error.Hint8MarkerNotObject => "nvfp4_ds41: config.json's hint8_trunk is not an object",
        error.Hint8MarkerFormat => "nvfp4_ds41: config.json's hint8_trunk names another format than I8-H256-RF",
        error.Hint8MarkerFile => "nvfp4_ds41: config.json's hint8_trunk names another file than hint8/trunk.safetensors",
        error.Hint8MarkerSites => "nvfp4_ds41: config.json's hint8_trunk names other sites than level 5's (wq_b, wo_b, wq_a+wkv, shared gate+up, shared down)",
        error.Hint8MarkerLayers => "nvfp4_ds41: config.json's hint8_trunk layers is not a count from 1 to 64",
        error.Hint8MarkerConvert => "nvfp4_ds41: config.json's hint8_trunk names another convert version than this build's",
        error.Hint8MarkerConfig => "nvfp4_ds41: config.json does not parse",
        error.Hint8ShardMissing => "nvfp4_ds41: config.json's hint8_trunk names hint8/trunk.safetensors, which the pack lacks",
        error.Hint8ShardHeader => "nvfp4_ds41: hint8/trunk.safetensors has no readable header or no __metadata__",
        error.Hint8ShardFormat => "nvfp4_ds41: hint8/trunk.safetensors names another format than the marker's I8-H256-RF",
        error.Hint8ShardSites => "nvfp4_ds41: hint8/trunk.safetensors names other sites than the marker's",
        error.Hint8ShardLayers => "nvfp4_ds41: hint8/trunk.safetensors holds another count of wide layers than the marker names",
        error.Hint8ShardConvert => "nvfp4_ds41: hint8/trunk.safetensors names another convert version than the marker's",
    };
}

/// The marker of config.json's text: null where the pack stores no HINT8 trunk; a refusal where it names anything
/// this build does not read.
pub fn of(config_json: []const u8) Error!?Marker {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), config_json, .{}) catch return error.Hint8MarkerConfig;
    if (doc != .object) return error.Hint8MarkerConfig;
    const v = doc.object.get("hint8_trunk") orelse return null;
    if (v != .object) return error.Hint8MarkerNotObject;
    const o = v.object;
    if (!isString(o.get("format"), format)) return error.Hint8MarkerFormat;
    if (!isString(o.get("file"), file)) return error.Hint8MarkerFile;
    if (!isString(o.get("convert"), convert)) return error.Hint8MarkerConvert;
    const s = o.get("sites") orelse return error.Hint8MarkerSites;
    if (s != .array or s.array.items.len != sites.len) return error.Hint8MarkerSites;
    for (s.array.items, sites) |a, want| if (!isString(a, want)) return error.Hint8MarkerSites;
    const l = o.get("layers") orelse return error.Hint8MarkerLayers;
    if (l != .integer or l.integer < 1 or l.integer > max_layers) return error.Hint8MarkerLayers;
    return .{ .layers = @intCast(l.integer) };
}

/// The side shard's header (its safetensors JSON) held to this build's facts and the marker's `layers`.
pub fn checkShard(header: []const u8, layers: u32) Error!void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), header, .{}) catch return error.Hint8ShardHeader;
    if (doc != .object) return error.Hint8ShardHeader;
    const m = doc.object.get("__metadata__") orelse return error.Hint8ShardHeader;
    if (m != .object) return error.Hint8ShardHeader;
    if (!isString(m.object.get("format"), format)) return error.Hint8ShardFormat;
    if (!isString(m.object.get("sites"), sites_joined)) return error.Hint8ShardSites;
    if (!isString(m.object.get("convert"), convert)) return error.Hint8ShardConvert;
    var lb: [16]u8 = undefined;
    if (!isString(m.object.get("layers"), std.fmt.bufPrint(&lb, "{d}", .{layers}) catch unreachable)) return error.Hint8ShardLayers;
}

/// The parse's read of a pack: its marker (`of`), with its side shard present in `dir` and its header held to the
/// marker (`checkShard`); null where the pack stores no HINT8 trunk.
pub fn read(config_json: []const u8, dir: *const abi.PackDir) Error!?Marker {
    const k = (try of(config_json)) orelse return null;
    if (!dir.has(file)) return error.Hint8ShardMissing;
    const buf = std.heap.page_allocator.alloc(u8, 4 << 20) catch return error.Hint8ShardHeader;
    defer std.heap.page_allocator.free(buf);
    var len: usize = 0;
    if (!dir.safetensors_header(dir.ctx, abi.Str.of(file), buf.ptr, buf.len, &len).isOk()) return error.Hint8ShardHeader;
    try checkShard(buf[0..len], k.layers);
    return k;
}

/// Config `c`'s stored-trunk fields from a pack's marker (`read`).
pub fn applyTo(c: anytype, k: ?Marker) void {
    c.dsv41_hint8_trunk = k != null;
    c.dsv41_hint8_layers = if (k) |x| x.layers else 0;
}

fn isString(v: ?std.json.Value, want: []const u8) bool {
    const s = v orelse return false;
    return s == .string and std.mem.eql(u8, s.string, want);
}

/// The marker's JSON for a shard over `layers` wide layers (the converter adds it to config.json).
pub fn json(buf: []u8, layers: u32) ![]const u8 {
    var w: std.Io.Writer = .fixed(buf);
    try w.print("{{\"format\": \"{s}\", \"file\": \"{s}\", \"sites\": [", .{ format, file });
    for (sites, 0..) |s, i| try w.print("{s}\"{s}\"", .{ if (i == 0) "" else ", ", s });
    try w.print("], \"layers\": {d}, \"convert\": \"{s}\"}}", .{ layers, convert });
    return w.buffered();
}

/// config.json's text with the marker added as its last member (the rest of the text unchanged); a text that already
/// holds one is refused.
pub fn withMarker(gpa: std.mem.Allocator, config_json: []const u8, layers: u32) ![]u8 {
    if ((try of(config_json)) != null) return error.Hint8MarkerPresent;
    const end = std.mem.lastIndexOfScalar(u8, config_json, '}') orelse return error.Hint8MarkerConfig;
    var mb: [1024]u8 = undefined;
    const m = try json(&mb, layers);
    const head = std.mem.trimEnd(u8, config_json[0..end], " \t\r\n");
    return std.mem.concat(gpa, u8, &.{ head, ",\n  \"hint8_trunk\": ", m, "\n", config_json[end..] });
}

/// A stored tensor's key: `model.layers.<layer>.hint8_trunk.<slot>.<part>` (`part` "weight" or "scales").
pub fn key(buf: []u8, layer: usize, slot: usize, part: []const u8) ![:0]const u8 {
    return std.fmt.bufPrintSentinel(buf, "model.layers.{d}.hint8_trunk.{s}.{s}", .{ layer, slot_keys[slot], part }, 0);
}

test "nvfp4_ds41 claim: hint8_trunk marker: a config without it stores no HINT8 trunk; the converter's marker reads back" {
    const t = std.testing;
    try t.expectEqual(@as(?Marker, null), try of("{\"model_type\":\"deepseek_v41\"}"));
    const gpa = t.allocator;
    const cfg = try withMarker(gpa, "{\n  \"model_type\": \"deepseek_v41\",\n  \"num_hidden_layers\": 43\n}\n", 20);
    defer gpa.free(cfg);
    try t.expectEqual(@as(u32, 20), (try of(cfg)).?.layers);
    // The rest of the text is unchanged; a second marker is refused.
    try t.expect(std.mem.startsWith(u8, cfg, "{\n  \"model_type\": \"deepseek_v41\",\n  \"num_hidden_layers\": 43,\n  \"hint8_trunk\": {"));
    try t.expectError(error.Hint8MarkerPresent, withMarker(gpa, cfg, 20));
    var kb: [96]u8 = undefined;
    try t.expectEqualStrings("model.layers.19.hint8_trunk.q_kv.scales", try key(&kb, 19, 2, "scales"));
}

test "nvfp4_ds41 claim: hint8_trunk marker: another format, file, convert, site list or layer count is refused by name" {
    const t = std.testing;
    var mb: [1024]u8 = undefined;
    const good = try json(&mb, 20);
    var cb: [2048]u8 = undefined;
    const Case = struct { from: []const u8, to: []const u8, e: Error };
    const cases = [_]Case{
        .{ .from = "I8-H256-RF", .to = "I8-H256-B256F", .e = error.Hint8MarkerFormat },
        .{ .from = "hint8/trunk.safetensors", .to = "hint8/other.safetensors", .e = error.Hint8MarkerFile },
        .{ .from = "hint8-rf-retrofit/1", .to = "hint8-rf-retrofit/2", .e = error.Hint8MarkerConvert },
        .{ .from = "\"wo_b\", ", .to = "", .e = error.Hint8MarkerSites },
        .{ .from = "\"wq_b\", \"wo_b\"", .to = "\"wo_b\", \"wq_b\"", .e = error.Hint8MarkerSites },
        .{ .from = "\"layers\": 20", .to = "\"layers\": 0", .e = error.Hint8MarkerLayers },
        .{ .from = "\"layers\": 20", .to = "\"layers\": 65", .e = error.Hint8MarkerLayers },
        .{ .from = "\"layers\": 20", .to = "\"layers\": \"20\"", .e = error.Hint8MarkerLayers },
    };
    for (cases) |c| {
        const i = std.mem.indexOf(u8, good, c.from).?;
        const bad = try std.fmt.bufPrint(&cb, "{{\"model_type\":\"deepseek_v41\",\"hint8_trunk\":{s}{s}{s}}}", .{ good[0..i], c.to, good[i + c.from.len ..] });
        try t.expectError(c.e, of(bad));
    }
    try t.expectError(error.Hint8MarkerNotObject, of("{\"hint8_trunk\":true}"));
    try t.expectError(error.Hint8MarkerConfig, of("{\"hint8_trunk\":"));
}

/// A shard header's JSON with `meta`'s four facts (a test's shard).
pub fn headerJson(buf: []u8, fmt_: []const u8, sites_: []const u8, layers: []const u8, convert_: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "{{\"__metadata__\":{{\"format\":\"{s}\",\"sites\":\"{s}\",\"layers\":\"{s}\",\"convert\":\"{s}\"}},\"model.layers.0.hint8_trunk.wq_b.scales\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}}}", .{ fmt_, sites_, layers, convert_ });
}

/// A safetensors file of header `h` and four data bytes (a test's shard).
pub fn shardBytes(buf: []u8, h: []const u8) []const u8 {
    std.mem.writeInt(u64, buf[0..8], h.len, .little);
    @memcpy(buf[8..][0..h.len], h);
    @memset(buf[8 + h.len ..][0..4], 0);
    return buf[0 .. 8 + h.len + 4];
}

test "nvfp4_ds41 claim: hint8_trunk shard: its header's form, sites, layer count and convert must be the marker's; no metadata or no shard is refused by name" {
    const t = std.testing;
    var hb: [2048]u8 = undefined;
    try checkShard(try headerJson(&hb, format, sites_joined, "20", convert), 20);
    try t.expectError(error.Hint8ShardLayers, checkShard(try headerJson(&hb, format, sites_joined, "20", convert), 19));
    try t.expectError(error.Hint8ShardFormat, checkShard(try headerJson(&hb, "I8-H256-B256F", sites_joined, "20", convert), 20));
    try t.expectError(error.Hint8ShardSites, checkShard(try headerJson(&hb, format, "wq_b,wo_b", "20", convert), 20));
    try t.expectError(error.Hint8ShardConvert, checkShard(try headerJson(&hb, format, sites_joined, "20", "hint8-rf-retrofit/0"), 20));
    try t.expectError(error.Hint8ShardLayers, checkShard(try headerJson(&hb, format, sites_joined, "x", convert), 20));
    try t.expectError(error.Hint8ShardHeader, checkShard("{\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", 20));
    try t.expectError(error.Hint8ShardHeader, checkShard("not json", 20));
    // Through a pack's directory: the marker and the shard together.
    const MemDir = @import("mlx_serve").sdk.fixture.MemDir;
    const gpa = t.allocator;
    const cfg = try withMarker(gpa, "{\"model_type\":\"deepseek_v41\"}", 20);
    defer gpa.free(cfg);
    var sb: [4096]u8 = undefined;
    const good = shardBytes(&sb, try headerJson(&hb, format, sites_joined, "20", convert));
    const with: MemDir = .{ .files = &.{.{ .name = file, .bytes = good }} };
    const without: MemDir = .{ .files = &.{} };
    const wd = with.packDir();
    const nd = without.packDir();
    try t.expectEqual(@as(u32, 20), (try read(cfg, &wd)).?.layers);
    try t.expectError(error.Hint8ShardMissing, read(cfg, &nd));
    try t.expectEqual(@as(?Marker, null), try read("{\"model_type\":\"deepseek_v41\"}", &nd));
}

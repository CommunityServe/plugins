const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const generation = kit.generation;

pub const Object = std.json.ObjectMap;
pub const Value = std.json.Value;

pub fn field(o: Object, key: []const u8) ?Value {
    const v = o.get(key) orelse return null;
    return if (v == .null) null else v;
}

pub fn int(v: ?Value) ?u32 {
    const x = v orelse return null;
    if (x != .integer) return null;
    return std.math.cast(u32, x.integer);
}

pub fn float(v: ?Value) ?f64 {
    const x = v orelse return null;
    const f: f64 = switch (x) {
        .integer => |i| @floatFromInt(i),
        .float => |fv| fv,
        else => return null,
    };
    return if (std.math.isFinite(f)) f else null;
}

pub fn boolean(v: ?Value) ?bool {
    const x = v orelse return null;
    return if (x == .bool) x.bool else null;
}

pub fn string(v: ?Value) ?[]const u8 {
    const x = v orelse return null;
    return if (x == .string) x.string else null;
}

pub fn object(v: ?Value) ?Object {
    const x = v orelse return null;
    return if (x == .object) x.object else null;
}

pub fn intField(o: Object, key: []const u8) error{Invalid}!?u32 {
    const v = field(o, key) orelse return null;
    return int(v) orelse error.Invalid;
}

pub fn floatField(o: Object, key: []const u8) error{Invalid}!?f64 {
    const v = field(o, key) orelse return null;
    return float(v) orelse error.Invalid;
}

pub fn intIfInt(o: Object, key: []const u8) error{Invalid}!?u32 {
    const v = field(o, key) orelse return null;
    if (v != .integer) return null;
    return int(v) orelse error.Invalid;
}

pub fn eos(root: Object, s: *abi.Shell) error{Invalid}!void {
    const v = field(root, "eos_token_id") orelse return;
    switch (v) {
        .integer => generation.addEos(s, int(v) orelse return error.Invalid),
        .array => |arr| for (arr.items) |item| if (item == .integer) generation.addEos(s, int(item) orelse return error.Invalid),
        else => {},
    }
}

pub fn maxPositions(cfg: Object, root: Object) error{Invalid}!u32 {
    const m = (try intField(cfg, "max_position_embeddings")) orelse 0;
    if (m != 0) return m;
    return (try intIfInt(root, "max_position_embeddings")) orelse 0;
}

pub fn parseRoot(arena: std.mem.Allocator, config_json: []const u8) error{ Malformed, NotObject }!Object {
    const doc = std.json.parseFromSliceLeaky(Value, arena, config_json, .{}) catch return error.Malformed;
    if (doc != .object) return error.NotObject;
    return doc.object;
}

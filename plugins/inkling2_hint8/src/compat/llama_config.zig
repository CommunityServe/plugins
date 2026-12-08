const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const generation = kit.generation;
const json_read = @import("json.zig");

const gpa = std.heap.c_allocator;

pub const field = json_read.field;
pub const int = json_read.int;
pub const float = json_read.float;

pub fn set(o: std.json.ObjectMap, key: []const u8) bool {
    return switch (field(o, key) orelse return false) {
        .bool => |b| b,
        .integer => |i| i != 0,
        else => true,
    };
}

fn quantMode(name: []const u8) ?abi.QuantMode {
    inline for (.{ .affine, .nvfp4, .mxfp4, .mxfp8 }) |m| if (std.mem.eql(u8, name, @tagName(m))) return m;
    return null;
}

pub fn readShell(cfg: std.json.ObjectMap, root: std.json.ObjectMap, s: *abi.Shell) error{Unsupported}!void {
    var max_pos = int(field(cfg, "max_position_embeddings")) orelse 0;
    if (max_pos == 0) max_pos = int(field(root, "max_position_embeddings")) orelse 0;
    s.max_position_embeddings = max_pos;
    s.context_cap = max_pos;
    if (field(cfg, "bos_token_id")) |v| if (v == .integer and v.integer >= 0) {
        s.bos = int(v) orelse return error.Unsupported;
    };
    if (field(root, "eos_token_id")) |v| switch (v) {
        .integer => generation.addEos(s, int(v) orelse return error.Unsupported),
        .array => |arr| for (arr.items) |item| if (item == .integer) generation.addEos(s, int(item) orelse return error.Unsupported),
        else => {},
    };
}

pub fn readQuant(root: std.json.ObjectMap) error{Unsupported}!abi.Quant {
    const q = field(root, "quantization") orelse return .{};
    if (q != .object) return error.Unsupported;
    var out: abi.Quant = .{
        .bits = std.math.cast(u8, int(field(q.object, "bits")) orelse 0) orelse return error.Unsupported,
        .group_size = 64,
        .mode = .affine,
    };
    if (field(q.object, "group_size")) |g| out.group_size = int(g) orelse return error.Unsupported;
    if (field(q.object, "mode")) |m| if (m == .string) {
        out.mode = quantMode(m.string) orelse return error.Unsupported;
    };
    var it = q.object.iterator();
    while (it.next()) |kv| if (kv.value_ptr.* == .object) if (kv.value_ptr.object.get("mode")) |m| {
        if (m != .string or quantMode(m.string) == null) return error.Unsupported;
    };
    if (out.mode == .affine and out.bits != 0) switch (out.bits) {
        3, 4, 5, 6, 8 => {},
        2 => if (out.group_size == 128) return error.Unsupported,
        else => return error.Unsupported,
    };
    return if (out.bits == 0) .{} else out;
}

pub fn blockJson(q: abi.Quant) ![]u8 {
    if (q.bits == 0) return gpa.dupe(u8, "{}");
    return std.fmt.allocPrint(gpa, "{{\"bits\":{d},\"group_size\":{d},\"mode\":\"{t}\"}}", .{ q.bits, q.group_size, q.mode });
}

//! `zig build fixture -- <dir>`: writes the pack the pair check loads (`conformanceFixture`) into `<dir>`, so a real
//! server can load what the check loads in process.

const std = @import("std");
const plugin = @import("plugin");

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 2) std.process.fatal("usage: zig build fixture -- <dir>", .{});
    write(init.io, a, args[1]) catch |e| switch (e) {
        error.NotEmpty => std.process.fatal("{s} is not empty: give a new or an empty folder", .{args[1]}),
        else => return e,
    };
}

fn write(io: std.Io, a: std.mem.Allocator, path: []const u8) !void {
    var dir = try std.Io.Dir.cwd().createDirPathOpen(io, path, .{ .open_options = .{ .iterate = true } });
    defer dir.close(io);
    var it = dir.iterate();
    if (try it.next(io) != null) return error.NotEmpty;
    for ((try plugin.conformanceFixture(a)).files) |f| try dir.writeFile(io, .{ .sub_path = f.name, .data = f.bytes });
}

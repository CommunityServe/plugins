//! The streamer's log lines (the caller writes the newline) into the server's log, through the host table the plugin
//! keeps at its load (host.zig); none before it.

const host = @import("host.zig");

pub fn err(comptime fmt: []const u8, args: anytype) void {
    if (host.get()) |h| h.log(.err, fmt, args);
}

pub fn warn(comptime fmt: []const u8, args: anytype) void {
    if (host.get()) |h| h.log(.warn, fmt, args);
}

pub fn info(comptime fmt: []const u8, args: anytype) void {
    if (host.get()) |h| h.log(.info, fmt, args);
}

pub fn debug(comptime fmt: []const u8, args: anytype) void {
    if (host.get()) |h| h.log(.debug, fmt, args);
}

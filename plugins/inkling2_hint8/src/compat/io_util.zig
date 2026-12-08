const std = @import("std");

pub fn nowUsMonotonic(io: std.Io) i64 {
    return std.Io.Timestamp.now(io, .boot).toMicroseconds();
}

pub fn nowUs() i64 {
    return nowUsMonotonic(std.Io.Threaded.global_single_threaded.io());
}

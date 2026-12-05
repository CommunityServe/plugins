//! The plugin's own test-input variables: the two paths the live tests read, with the plugin's name in the
//! variable so it is unmistakably this plugin's. Unset, the test skips. A plugin owns no `src/env.zig` entry.

const std = @import("std");

pub const BREEZE_MODEL = "MLX_SERVE_BREEZE_MODEL";
pub const MIMI_ENCODE = "MLX_SERVE_MIMI_ENCODE";
pub const MIMI_WAV = "MLX_SERVE_MIMI_WAV";
pub const MIMI_ORACLE = "MLX_SERVE_MIMI_ORACLE";

/// A sentinel copy of an env name on the C heap: test inputs only, so the copy is never freed.
fn nameZ(name: []const u8) ?[*:0]const u8 {
    const buf = std.heap.c_allocator.alloc(u8, name.len + 1) catch return null;
    @memcpy(buf[0..name.len], name);
    buf[name.len] = 0;
    return @ptrCast(buf.ptr);
}

/// The environment value of `name`, or null when unset or empty.
pub fn span(name: []const u8) ?[]const u8 {
    const v = std.c.getenv(nameZ(name) orelse return null) orelse return null;
    const s = std.mem.span(v);
    if (s.len == 0) return null;
    return s;
}

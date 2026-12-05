//! The Metal texts the copied runner embeds, by the path mlx-serve names them by under its `src/` (`mlx/kernels.zig`
//! `source`): the runner's own (`plugins/inkling2/kernels/`, copied to `ink2/kernels/`) and the core texts it and the
//! copied gather read (`kernels/moe/`, `kernels/common/`, `kernels/norms/`, copied to `kernels/`), each copied by
//! scripts/sync_inkling2.py. A path outside them is a compile error that names it.

const std = @import("std");

fn local(comptime path: []const u8) []const u8 {
    const map = .{
        .{ "plugins/inkling2/kernels/", "ink2/kernels/" },
        .{ "kernels/moe/", "kernels/moe/" },
        .{ "kernels/common/", "kernels/common/" },
        .{ "kernels/norms/", "kernels/norms/" },
    };
    inline for (map) |m| {
        if (comptime std.mem.startsWith(u8, path, m[0])) return m[1] ++ path[m[0].len..];
    }
    @compileError("inkling2_fast: no copy of the kernel text " ++ path ++ " (scripts/sync_inkling2.py TEXTS)");
}

/// The file's bytes, comptime-known and typed like a string literal, so `++` and `std.fmt` compose them.
pub inline fn source(comptime path: []const u8) @TypeOf(@embedFile(comptime local(path))) {
    return @embedFile(comptime local(path));
}

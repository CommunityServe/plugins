//! The Metal texts the copied runner embeds, by the path mlx-serve names them by under its `src/` (`mlx/kernels.zig`
//! `source`): the runner's own (`plugins/deepseek_v41/kernels/`, copied to `ds41/kernels/`), glm5_next's
//! hyper-connection expand (`glm5/kernels/`), the two shared tensor-op headers and the fp4 / fp8 scale decode
//! (`kernels_common/`) and the mxfp8 reads (`kernels_qmm/`), each copied by scripts/sync_ds41.py. A path outside them is
//! a compile error that names it.

const std = @import("std");

fn local(comptime path: []const u8) []const u8 {
    const map = .{
        .{ "plugins/deepseek_v41/kernels/", "ds41/kernels/" },
        .{ "plugins/glm5_next/kernels/", "glm5/kernels/" },
        .{ "kernels/common/", "kernels_common/" },
        .{ "kernels/qmm/", "kernels_qmm/" },
    };
    inline for (map) |m| {
        if (comptime std.mem.startsWith(u8, path, m[0])) return m[1] ++ path[m[0].len..];
    }
    @compileError("nvfp4_ds41: no copy of the kernel text " ++ path ++ " (scripts/sync_ds41.py TEXTS)");
}

/// The file's bytes, comptime-known and typed like a string literal, so `++` and `std.fmt` compose them.
pub inline fn source(comptime path: []const u8) @TypeOf(@embedFile(comptime local(path))) {
    return @embedFile(comptime local(path));
}

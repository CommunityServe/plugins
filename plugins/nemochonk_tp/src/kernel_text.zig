//! Kernel text by the server's path: this plugin's own copy (`kernels/`) where it has one, else the kit's.
const std = @import("std");
const kit = @import("mlx_serve");

/// The file under `kernels/` that `path` names, or null for a kernel of the kit. The kit carries no model's kernels, so
/// every one of those is a copy here.
fn own(comptime path: []const u8) ?[]const u8 {
    @setEvalBranchQuota(4000);
    if (std.mem.startsWith(u8, path, "plugins/") or std.mem.startsWith(u8, path, "kernels/moe/gather_qmm_nax_mapped")) return std.fs.path.basename(path);
    return null;
}

pub inline fn source(comptime path: []const u8) @TypeOf(if (comptime own(path)) |f| @embedFile("kernels/" ++ f) else kit.mlx_kernels.source(path)) {
    return if (comptime own(path)) |f| @embedFile("kernels/" ++ f) else kit.mlx_kernels.source(path);
}

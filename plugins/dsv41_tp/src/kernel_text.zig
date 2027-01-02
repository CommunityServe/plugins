//! Kernel text for the copied model: a path under `plugins/` is this plugin's own copy (`src/<model>/kernels/`), any
//! other the kit's (`mlx_kernels.source`).

const kit = @import("mlx_serve");

fn local(comptime path: []const u8) bool {
    return comptime std.mem.startsWith(u8, path, "plugins/");
}

const std = @import("std");

pub inline fn source(comptime path: []const u8) @TypeOf(if (comptime local(path)) @embedFile(path["plugins/".len..]) else kit.mlx_kernels.source(path)) {
    return if (comptime local(path)) @embedFile(path["plugins/".len..]) else kit.mlx_kernels.source(path);
}

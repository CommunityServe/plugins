const std = @import("std");
const kit = @import("mlx_serve_kit");

pub fn build(b: *std.Build) void {
    const lib = kit.plugin(b, .{ .name = "clef2" });
    lib.root_module.addCSourceFile(.{ .file = b.path("src/stb_image_impl.c"), .flags = &.{ "-O2", "-fvisibility=hidden" } });
}

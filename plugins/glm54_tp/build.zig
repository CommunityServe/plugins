//! Builds glm54_tp with the mlx-serve plugin kit.
//! - `zig build`: the plugin library, zig-out/lib/libglm54_tp.dylib.
//! - `zig build test`: config.zig's MLX-free tests.
//! - `zig build gpu-test -Dmlx-lib=<dir>`: every test, linked to the server's MLX (the directory holding libmlx and
//!   libmlxc).

const std = @import("std");
const kit_build = @import("mlx_serve_kit");

pub fn build(b: *std.Build) void {
    const lib = kit_build.plugin(b, .{ .name = "glm54_tp" });
    const root = lib.root_module.import_table.get("plugin").?;
    const mlx_lib = b.option([]const u8, "mlx-lib", "The server's MLX lib directory, for gpu-test") orelse return;
    const m = b.createModule(.{
        .root_source_file = b.path("plugin.zig"),
        .target = root.resolved_target,
        .optimize = root.optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "mlx_serve", .module = root.import_table.get("mlx_serve").? }},
    });
    kit_build.testHost(b, m, mlx_lib);
    const only = b.option([]const u8, "only", "Run the tests whose name holds this") orelse "";
    const t = b.addTest(.{ .root_module = m, .filters = if (only.len > 0) &.{only} else &.{} });
    b.step("gpu-test-program", "Install the test program, to run by hand").dependOn(&b.addInstallArtifact(t, .{ .dest_sub_path = "glm54_tp-tests" }).step);
    b.step("gpu-test", "Run every test against the server's MLX").dependOn(&b.addRunArtifact(t).step);
}

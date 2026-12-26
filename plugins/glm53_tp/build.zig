//! Builds glm53_tp with the mlx-serve plugin kit (`.kit/kit` at the repository root: a staged kit at the server's
//! MLX pin, `zig build kit` in an mlx-serve checkout).
//! - `zig build -Doptimize=ReleaseFast`: the plugin library (.dylib on macOS, .so on Linux).
//! - `zig build test`: config.zig's MLX-free tests (the kit's step).
//! - `zig build gpu-test -Dmlx-lib=<dir>`: every test, linked to the server's MLX (the directory holding
//!   libmlx and libmlxc); the kernel tests and the pair check run on a Mac's GPU only.

const std = @import("std");
const kit_build = @import("mlx_serve_kit");

pub fn build(b: *std.Build) void {
    const lib = kit_build.plugin(b, .{ .name = "glm53_tp" });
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
    const t = b.addTest(.{ .root_module = m });
    b.step("gpu-test", "Run every test against the server's MLX").dependOn(&b.addRunArtifact(t).step);
}

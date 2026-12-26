//! Builds hy41_tp with the mlx-serve plugin kit (`.kit/kit` at the repository root: a staged kit at the server's
//! MLX pin, `zig build kit` in an mlx-serve checkout).
//! - `zig build -Doptimize=ReleaseFast`: the plugin library (.dylib on macOS, .so on Linux).
//! - `zig build test`: config.zig's MLX-free tests (the kit's step).
//! - `zig build gpu-test -Dmlx-lib=<dir>`: every test, linked to the server's MLX (the directory holding
//!   libmlx and libmlxc).
//! - `zig build timing -Dmlx-lib=<dir> -Doptimize=ReleaseFast -- [group]`: times the kernels alone (src/fast/timing.zig).

const std = @import("std");
const kit_build = @import("mlx_serve_kit");

pub fn build(b: *std.Build) void {
    const lib = kit_build.plugin(b, .{ .name = "hy41_tp" });
    const mlx_lib = b.option([]const u8, "mlx-lib", "The server's MLX lib directory, for gpu-test") orelse return;
    const filter = b.option([]const []const u8, "test-filter", "Only the gpu-test tests whose name holds this") orelse &.{};
    const root = lib.root_module.import_table.get("plugin").?;
    const m = b.createModule(.{
        .root_source_file = b.path("plugin.zig"),
        .target = root.resolved_target,
        .optimize = root.optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "mlx_serve", .module = root.import_table.get("mlx_serve").? }},
    });
    kit_build.testHost(b, m, mlx_lib);
    const t = b.addTest(.{ .root_module = m, .filters = filter });
    b.step("gpu-test", "Run every test against the server's MLX").dependOn(&b.addRunArtifact(t).step);

    const timing_root = b.createModule(.{
        .root_source_file = b.path("timing.zig"),
        .target = root.resolved_target,
        .optimize = root.optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "mlx_serve", .module = root.import_table.get("mlx_serve").? }},
    });
    kit_build.testHost(b, timing_root, mlx_lib);
    const timing = b.addRunArtifact(b.addExecutable(.{ .name = "timing", .root_module = timing_root }));
    timing.addPassthruArgs();
    b.step("timing", "Time the kernels alone, all or one group (-- [group])").dependOn(&timing.step);
}

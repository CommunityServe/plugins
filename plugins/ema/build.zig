//! Builds the EMA Lightning plugin with the mlx-serve plugin kit (linked or unpacked at `./kit`):
//! `zig build` writes zig-out/lib/libema.dylib; `zig build test` runs the MLX-free config tests;
//! `zig build test-mlx -Dmlx-lib=<dir>` runs every test against the libmlx/libmlxc in <dir> (an mlx-serve checkout's
//! `lib/mlx/lib`, or the MLX Serve app's `Contents/Frameworks`); `mlx-serve plugin check .` runs the conformance suite.

const std = @import("std");

pub fn build(b: *std.Build) void {
    const lib = @import("mlx_serve_kit").plugin(b, .{ .name = "ema" });

    const mlx_lib = b.option([]const u8, "mlx-lib", "Folder holding libmlx.dylib and libmlxc.dylib (the MLX the server runs), for test-mlx");
    const step = b.step("test-mlx", "Run every test, MLX ones included (needs -Dmlx-lib)");
    const dir = mlx_lib orelse {
        step.dependOn(&b.addFail("test-mlx needs -Dmlx-lib=<folder with libmlx.dylib and libmlxc.dylib>").step);
        return;
    };
    // The plugin's root module, with the kit's `mlx_serve` and `mlx_c` imports, as the dylib's entry sees it.
    const root = lib.root_module.import_table.get("plugin").?;
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = root.root_source_file,
        .target = root.resolved_target,
        .optimize = root.optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_serve", .module = root.import_table.get("mlx_serve").? },
            .{ .name = "mlx_c", .module = root.import_table.get("mlx_c").? },
        },
    }) });
    tests.root_module.addLibraryPath(.{ .cwd_relative = dir });
    tests.root_module.addRPath(.{ .cwd_relative = dir });
    tests.root_module.linkSystemLibrary("mlxc", .{});
    tests.root_module.linkSystemLibrary("mlx", .{});
    tests.root_module.linkSystemLibrary("c++", .{});
    step.dependOn(&b.addRunArtifact(tests).step);
}

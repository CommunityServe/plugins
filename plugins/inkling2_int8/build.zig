//! Builds inkling2_int8 with the mlx-serve plugin kit and TurboNAX (build.zig.zon, by URL and hash; `-Dturbonax=<dir>`
//! a local checkout instead) over the kit's root as its `sdk`.
//! - `zig build test`: config.zig's MLX-free tests (the kit's step).
//! - `zig build mlx-free-test` (plugin.json's `test_step`): those and the MLX-free tests rooted at the plugin.
//! - `zig build gpu-test -Dmlx-lib=<dir>`: the GPU tests (src/gpu_tests.zig) on the Metal device, against the server's
//!   own MLX (the directory holding its libmlx.dylib and libmlxc.dylib).

const std = @import("std");

pub fn build(b: *std.Build) void {
    const lib = @import("mlx_serve_kit").plugin(b, .{ .name = "inkling2_int8" });
    const root = lib.root_module.import_table.get("plugin").?;
    const kit = root.import_table.get("mlx_serve").?;
    const nax_root: std.Build.LazyPath = if (b.option([]const u8, "turbonax", "A TurboNAX checkout to build against in place of the pinned one")) |dir|
        .{ .cwd_relative = b.pathJoin(&.{ dir, "src/root.zig" }) }
    else if (b.lazyDependency("turbonax", .{})) |dep| dep.path("src/root.zig") else return;
    const nax = b.createModule(.{
        .root_source_file = nax_root,
        .target = root.resolved_target,
        .optimize = root.optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "sdk", .module = kit }},
    });
    root.addImport("turbonax", nax);

    const tests = b.addTest(.{ .name = "mlx-free-test", .root_module = root, .filters = &.{"inkling2_int8"} });
    tests.linker_allow_shlib_undefined = true;
    const mlx_free = b.step("mlx-free-test", "Run the MLX-free tests: the kit's and those rooted at the plugin");
    mlx_free.dependOn(&b.top_level_steps.get("test").?.step);
    mlx_free.dependOn(&b.addRunArtifact(tests).step);

    const run_step = b.step("gpu-test", "Run the GPU tests on the Metal device: -Dmlx-lib=<dir>");
    const build_step = b.step("gpu-test-build", "Compile the GPU tests without running them: -Dmlx-lib=<dir>");
    const mlx_lib = b.option([]const u8, "mlx-lib", "The directory holding the server's libmlx.dylib and libmlxc.dylib (gpu-test)") orelse {
        const fail = b.addFail("gpu-test needs -Dmlx-lib=<the directory holding the server's libmlx.dylib and libmlxc.dylib>");
        run_step.dependOn(&fail.step);
        build_step.dependOn(&fail.step);
        return;
    };
    const linked = b.createModule(.{
        .root_source_file = root.root_source_file,
        .target = root.resolved_target,
        .optimize = root.optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_serve", .module = kit },
            .{ .name = "mlx_c", .module = root.import_table.get("mlx_c").? },
            .{ .name = "turbonax", .module = nax },
        },
    });
    linked.addLibraryPath(.{ .cwd_relative = mlx_lib });
    linked.addRPath(.{ .cwd_relative = mlx_lib });
    linked.linkSystemLibrary("mlxc", .{});
    linked.linkSystemLibrary("mlx", .{});
    // The kit's device readings call IOKit and CoreFoundation, which the dylib reaches through the server's process.
    if (linked.resolved_target.?.result.os.tag == .macos) for ([_][]const u8{ "CoreFoundation", "IOKit" }) |f| linked.linkFramework(f, .{});
    const t = b.addTest(.{ .name = "gpu-test", .root_module = linked, .filters = &.{"gpu-i8:"} });
    run_step.dependOn(&b.addRunArtifact(t).step);
    build_step.dependOn(&b.addInstallArtifact(t, .{}).step);
}

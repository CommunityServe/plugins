//! Builds this plugin with the mlx-serve plugin kit: turboexl3 (build.zig.zon) over this plugin's `sdk` for it
//! (src/turboexl3_sdk.zig). `zig build test` runs config.zig's MLX-free tests (the kit's step) and src/pf_int8.zig's.
//! `zig build gpu-test -Dmlx-lib=<dir>` runs gpu_test.zig (the plugin's table over a synthetic pack, a Metal run) and
//! `zig build t3-test -Dmlx-lib=<dir>` turboexl3's own suite, both linked to the server's MLX.
//! Adapted from the turboexl3 plugin SDK wiring (turboexl3's README, Wiring), with a gpu-test step and no expert
//! stream.

const std = @import("std");

pub fn build(b: *std.Build) void {
    const kit_build = @import("mlx_serve_kit");
    const lib = kit_build.plugin(b, .{ .name = "turboexl3_hy4f" });
    const root = lib.root_module.import_table.get("plugin").?;
    const target = root.resolved_target.?;
    const optimize = root.optimize.?;
    const kit = root.import_table.get("mlx_serve").?;
    const steel = kit.import_table.get("mlx_steel_sources").?;
    const dep = b.dependency("turboexl3", .{ .target = target, .optimize = optimize });
    const sdk = b.createModule(.{
        .root_source_file = b.path("src/turboexl3_sdk.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{ .{ .name = "mlx_serve", .module = kit }, .{ .name = "mlx_steel_sources", .module = steel } },
    });
    const tkit = b.createModule(.{
        .root_source_file = dep.path("kit/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "sdk", .module = sdk }, .{ .name = "mlx_serve", .module = kit } },
    });
    sdk.addImport("turboexl3_kit", tkit);
    const t3 = b.createModule(.{
        .root_source_file = dep.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "sdk", .module = sdk }},
    });
    root.addImport("turboexl3", t3);
    root.addImport("turboexl3_kit", tkit);

    // TURBOEXL3_HY4F_PF_INT8's switch (src/pf_int8.zig), MLX-free: a root of its own in the kit's `test` step
    const pf = b.createModule(.{ .root_source_file = b.path("src/pf_int8.zig"), .target = target, .optimize = optimize });
    b.top_level_steps.get("test").?.step.dependOn(&b.addRunArtifact(b.addTest(.{ .name = "pf_int8", .root_module = pf })).step);

    const mlx_lib = b.option([]const u8, "mlx-lib", "The directory holding the server's libmlx.dylib and libmlxc.dylib (gpu-test, t3-test)");
    gpuTests(b, target, optimize, kit, t3, tkit, mlx_lib);
    t3Tests(b, dep, target, optimize, sdk, mlx_lib);
}

/// The server's MLX and the frameworks it needs, linked into a test module (gpu-test, t3-test).
fn linkMlx(m: *std.Build.Module, mlx_lib: []const u8) void {
    m.addLibraryPath(.{ .cwd_relative = mlx_lib });
    m.addRPath(.{ .cwd_relative = mlx_lib });
    m.linkSystemLibrary("mlxc", .{});
    m.linkSystemLibrary("mlx", .{});
    for ([_][]const u8{ "CoreFoundation", "IOKit", "Metal", "Foundation" }) |f| m.linkFramework(f, .{});
}

/// `zig build gpu-test -Dmlx-lib=<dir>`: gpu_test.zig, the plugin's `load_tensor`, `matmul`, `load_bank` and `swiglu`
/// over a synthetic EXL3 pack against turboexl3's host reference (a Metal run).
fn gpuTests(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, kit: *std.Build.Module, t3: *std.Build.Module, tkit: *std.Build.Module, mlx_lib: ?[]const u8) void {
    const step = b.step("gpu-test", "The plugin's table over a synthetic EXL3 pack against turboexl3's reference: -Dmlx-lib=<dir>");
    const lib_dir = mlx_lib orelse {
        step.dependOn(&b.addFail("gpu-test needs -Dmlx-lib=<the directory holding the server's libmlx.dylib and libmlxc.dylib>").step);
        return;
    };
    const m = b.createModule(.{
        .root_source_file = b.path("gpu_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "mlx_serve", .module = kit }, .{ .name = "turboexl3", .module = t3 }, .{ .name = "turboexl3_kit", .module = tkit } },
    });
    linkMlx(m, lib_dir);
    const run = b.addRunArtifact(b.addTest(.{ .name = "gpu-test", .root_module = m }));
    run.has_side_effects = true;
    step.dependOn(&run.step);
}

/// `zig build t3-test -Dmlx-lib=<dir>`: turboexl3's own suite over this plugin's `sdk` (its kernels launched through
/// mlx-c, no host table), linked to the server's MLX; run with TURBOEXL3_GPU=1 for its GPU tests (a Metal run).
fn t3Tests(b: *std.Build, dep: *std.Build.Dependency, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, sdk: *std.Build.Module, mlx_lib: ?[]const u8) void {
    const step = b.step("t3-test", "turboexl3's suite over this plugin's sdk: -Dmlx-lib=<dir>");
    const lib_dir = mlx_lib orelse {
        step.dependOn(&b.addFail("t3-test needs -Dmlx-lib=<the directory holding the server's libmlx.dylib and libmlxc.dylib>").step);
        return;
    };
    const host = b.createModule(.{ .root_source_file = b.path("tests/t3_host.zig"), .target = target, .optimize = optimize });
    const m = @import("turboexl3").testModule(b, dep, target, optimize, sdk, host);
    linkMlx(m, lib_dir);
    const filter = b.option([]const u8, "t3-filter", "Run only turboexl3's tests whose names hold this text (t3-test)");
    const run = b.addRunArtifact(b.addTest(.{ .name = "turboexl3-test", .root_module = m, .filters = if (filter) |f| b.dupeStrings(&.{f}) else &.{} }));
    run.has_side_effects = true;
    step.dependOn(&run.step);
}

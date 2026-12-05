//! Builds inkling2_fast with the mlx-serve plugin kit (a kit staged from an mlx-serve with the Inkling 2 hooks:
//! README, "Build and test") and TurboNAX (build.zig.zon, by URL and hash; `-Dturbonax=<dir>` a local checkout
//! instead) over the kit's root as its `sdk`.
//! - `zig build test`: config.zig's MLX-free tests (the kit's step).
//! - `zig build mlx-free-test` (plugin.json's `test_step`): those and the plugin's own MLX-free tests (claim, switches,
//!   bill, the format shim).
//! - `zig build gpu-test -Dmlx-lib=<dir>`: every test the copied runner carries (its kernel contract under the kit's
//!   gates, its kernels against their references) and the fast paths' GPU tests, on the Metal device against the
//!   server's own MLX (the directory holding its libmlx.dylib and libmlxc.dylib); `-Dgpu-filter=<text>` runs the tests
//!   whose names hold it; `gpu-test-build` only compiles them.
//! - `zig build check`: the dylib's root and the GPU tests analysed, nothing emitted.

const std = @import("std");
const kit_build = @import("mlx_serve_kit");

pub fn build(b: *std.Build) void {
    const lib = kit_build.plugin(b, .{ .name = "inkling2_fast" });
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

    const tests = b.addTest(.{ .name = "mlx-free-test", .root_module = root, .filters = &mlx_free_filters });
    tests.linker_allow_shlib_undefined = true;
    const mlx_free = b.step("mlx-free-test", "Run the MLX-free tests: the kit's and the plugin's own");
    mlx_free.dependOn(&b.top_level_steps.get("test").?.step);
    mlx_free.dependOn(&b.addRunArtifact(tests).step);

    const check = b.step("check", "Analyse the dylib's root and the GPU tests, emitting nothing");
    check.dependOn(&b.addLibrary(.{ .name = "inkling2_fast-check", .linkage = .dynamic, .root_module = lib.root_module }).step);
    check.dependOn(&b.addTest(.{ .name = "gpu-check", .root_module = gpuModule(b, root, kit, nax, null) }).step);

    const run_step = b.step("gpu-test", "Run the GPU tests on the Metal device: -Dmlx-lib=<dir>");
    const build_step = b.step("gpu-test-build", "Compile the GPU tests without running them: -Dmlx-lib=<dir>");
    const mlx_lib = b.option([]const u8, "mlx-lib", "The directory holding the server's libmlx.dylib and libmlxc.dylib (gpu-test)") orelse {
        const fail = b.addFail("gpu-test needs -Dmlx-lib=<the directory holding the server's libmlx.dylib and libmlxc.dylib>");
        run_step.dependOn(&fail.step);
        build_step.dependOn(&fail.step);
        return;
    };
    const filter = b.option([]const u8, "gpu-filter", "gpu-test: only the tests whose names hold this text");
    const t = b.addTest(.{ .name = "gpu-test", .root_module = gpuModule(b, root, kit, nax, mlx_lib), .filters = if (filter) |f| b.dupeStrings(&.{f}) else &.{} });
    run_step.dependOn(&b.addRunArtifact(t).step);
    build_step.dependOn(&b.addInstallArtifact(t, .{}).step);
}

/// The tests `mlx-free-test` runs, by name: the claim, the parse, the switches, the bill and the format shim. The
/// accelerator shim's test is not one of them: it takes the accelerator table's address, which links every fast path
/// and so needs the server's MLX (gpu-test runs it).
const mlx_free_filters = [_][]const u8{ "inkling2_fast:", "inkling2_fast claim", "inkling2_fast parse", "inkling2_fast shims" };

/// The GPU tests' own graph over plugin.zig (whose test block reaches every copied test and the fast paths'), linked to
/// the server's MLX at `mlx_lib` (null: analysed only).
fn gpuModule(b: *std.Build, root: *std.Build.Module, kit: *std.Build.Module, nax: *std.Build.Module, mlx_lib: ?[]const u8) *std.Build.Module {
    const mod = b.createModule(.{
        .root_source_file = b.path("plugin.zig"),
        .target = root.resolved_target,
        .optimize = root.optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_serve", .module = kit },
            .{ .name = "mlx_c", .module = root.import_table.get("mlx_c").? },
            .{ .name = "turbonax", .module = nax },
        },
    });
    if (mlx_lib) |dir| {
        mod.addLibraryPath(.{ .cwd_relative = dir });
        mod.addRPath(.{ .cwd_relative = dir });
        mod.linkSystemLibrary("mlxc", .{});
        mod.linkSystemLibrary("mlx", .{});
        // The kit's device and system readings call IOKit and CoreFoundation, which the dylib reaches through the
        // server's process; a test executable links them.
        if (mod.resolved_target.?.result.os.tag == .macos) for ([_][]const u8{ "CoreFoundation", "IOKit" }) |f| mod.linkFramework(f, .{});
    }
    return mod;
}

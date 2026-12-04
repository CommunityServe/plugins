//! Builds nvfp4_ds41 with the mlx-serve plugin kit (a kit staged from an mlx-serve with the copied runner's core
//! exports: README, "Build and test").
//! - `zig build test`: config.zig's MLX-free tests (the kit's step).
//! - `zig build mlx-free-test` (plugin.json's `test_step`): those and the copied runner's MLX-free tests (its levers).
//! - `zig build gpu-test -Dmlx-lib=<dir>`: every test the copied runner carries (its kernel contract, the decode and
//!   prompt fixtures against their references, the wide-pass tests), on the Metal device against the server's own MLX
//!   (the directory holding its libmlx.dylib and libmlxc.dylib); `-Dgpu-filter=<text>` runs the tests whose names hold
//!   it; `-Dslow-tests` the wide tests at the release's 384 experts; `gpu-test-build` only compiles them.
//! - `zig build check`: the dylib's root and the GPU tests analysed, nothing emitted.
//! The kit's expert stream (the copied runner reads a streamed bank through it) compiles its read pool in; its MLX
//! internals are this plugin's C symbols over the server's host table (src/host_shims.zig).

const std = @import("std");
const kit_build = @import("mlx_serve_kit");

pub fn build(b: *std.Build) void {
    const lib = kit_build.plugin(b, .{ .name = "nvfp4_ds41" });
    const root = lib.root_module.import_table.get("plugin").?;
    const slow = b.option(bool, "slow-tests", "The wide tests at the release's 384 experts (gpu-test)") orelse false;
    wire(b, root, slow, false);

    const tests = b.addTest(.{ .name = "mlx-free-test", .root_module = root, .filters = &mlx_free_filters });
    tests.linker_allow_shlib_undefined = true;
    const mlx_free = b.step("mlx-free-test", "Run the MLX-free tests: the kit's and the copied runner's levers");
    mlx_free.dependOn(&b.top_level_steps.get("test").?.step);
    mlx_free.dependOn(&b.addRunArtifact(tests).step);

    const check = b.step("check", "Analyse the dylib's root and the GPU tests, emitting nothing");
    check.dependOn(&b.addLibrary(.{ .name = "nvfp4_ds41-check", .linkage = .dynamic, .root_module = lib.root_module }).step);
    const gpu_mod = gpuModule(b, root, null, slow);
    check.dependOn(&b.addTest(.{ .name = "gpu-check", .root_module = gpu_mod }).step);
    gpuTests(b, root, slow);
}

/// The kit's expert stream's read pool, the build options the copied tests read and the kit's MLX steel headers (the
/// copied MLX-order GEMM, src/nax/mlx_gemm/, inlines them), over `m`.
fn wire(b: *std.Build, m: *std.Build.Module, slow: bool, gpu: bool) void {
    kit_build.streamSources(b, m, false);
    m.addImport("mlx_steel_sources", m.import_table.get("mlx_serve").?.import_table.get("mlx_steel_sources").?);
    const opts = b.addOptions();
    opts.addOption(bool, "slow_tests", slow);
    opts.addOption(bool, "gpu_tests", gpu);
    m.addOptions("build_options", opts);
}

/// The tests `mlx-free-test` runs, by name: this plugin's claim and the copied lever table's.
const mlx_free_filters = [_][]const u8{ "nvfp4_ds41", "deepseek_v41 levers" };

/// The GPU tests' own graph over plugin.zig (whose test block reaches every copied test), linked to the server's MLX at
/// `mlx_lib` (null: analysed only).
fn gpuModule(b: *std.Build, root: *std.Build.Module, mlx_lib: ?[]const u8, slow: bool) *std.Build.Module {
    const mod = b.createModule(.{
        .root_source_file = b.path("plugin.zig"),
        .target = root.resolved_target,
        .optimize = root.optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_serve", .module = root.import_table.get("mlx_serve").? },
            .{ .name = "mlx_c", .module = root.import_table.get("mlx_c").? },
        },
    });
    wire(b, mod, slow, true);
    if (mlx_lib) |dir| {
        mod.addLibraryPath(.{ .cwd_relative = dir });
        mod.addRPath(.{ .cwd_relative = dir });
        mod.linkSystemLibrary("mlxc", .{});
        mod.linkSystemLibrary("mlx", .{});
        // The server's `dsv41_row_qmv`, which a dylib binds to at load and a test executable compiles in.
        kit_build.rowQmvSource(b, mod);
        // The kit's device and system readings call IOKit and CoreFoundation, which the dylib reaches through the
        // server's process; a test executable links them.
        if (mod.resolved_target.?.result.os.tag == .macos) for ([_][]const u8{ "CoreFoundation", "IOKit" }) |f| mod.linkFramework(f, .{});
    }
    return mod;
}

fn gpuTests(b: *std.Build, root: *std.Build.Module, slow: bool) void {
    const run_step = b.step("gpu-test", "Run the copied runner's tests on the Metal device: -Dmlx-lib=<dir>");
    const build_step = b.step("gpu-test-build", "Compile the copied runner's tests without running them: -Dmlx-lib=<dir>");
    const mlx_lib = b.option([]const u8, "mlx-lib", "The directory holding the server's libmlx.dylib and libmlxc.dylib (gpu-test)") orelse {
        const fail = b.addFail("gpu-test needs -Dmlx-lib=<the directory holding the server's libmlx.dylib and libmlxc.dylib>");
        run_step.dependOn(&fail.step);
        build_step.dependOn(&fail.step);
        return;
    };
    const filter = b.option([]const u8, "gpu-filter", "gpu-test: only the tests whose names hold this text");
    const t = b.addTest(.{ .name = "gpu-test", .root_module = gpuModule(b, root, mlx_lib, slow), .filters = if (filter) |f| b.dupeStrings(&.{f}) else &.{} });
    run_step.dependOn(&b.addRunArtifact(t).step);
    build_step.dependOn(&b.addInstallArtifact(t, .{}).step);
}

//! Builds qwen4_hint8 against the public mlx-serve plugin kit and TurboNAX (`turbonax`).
//! - `zig build` / `zig build install`: ReleaseFast dylib (`zig-out/lib/libqwen4_hint8.dylib`).
//! - `zig build test`: config.zig's MLX-free tests.
//! - `zig build mlx-free-test`: config.zig and plugin-rooted MLX-free tests.
//! - `zig build gpu-test -Dmlx-lib=<dir>` / `gpu-test-build`: GPU parity & HINT8 tests against the server's MLX.
//!
//! Offline options:
//! - `-Dturbonax=<path>`: local TurboNAX checkout (zero network fetch; never touches `b.lazyDependency("turbonax", ...)`).
//!   Without it, TurboNAX comes from `build.zig.zon`, pinned by URL and hash.
//! - `-Dmlx-serve-kit=<path>`: staged kit folder overriding `../../.kit/kit`.

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const kit_opt = b.option([]const u8, "mlx-serve-kit", "Staged mlx-serve plugin kit directory (overrides ../../.kit/kit)");
    const kit_root: std.Build.LazyPath = if (kit_opt) |kp|
        .{ .cwd_relative = kp }
    else
        (b.lazyDependency("mlx_serve_kit", .{}) orelse return).path("");

    const steel = b.createModule(.{
        .root_source_file = kit_root.path(b, "lib/mlx_steel_sources.zig"),
        .target = target,
        .optimize = optimize,
    });
    const mlx_serve_raw = b.createModule(.{
        .root_source_file = kit_root.path(b, "src/kit.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "mlx_steel_sources", .module = steel }},
    });
    const tc = b.addTranslateC(.{
        .root_source_file = kit_root.path(b, "include/mlx/c/mlx.h"),
        .target = target,
        .optimize = optimize,
    });
    tc.addIncludePath(kit_root.path(b, "include"));
    const mlx_c = tc.createModule();

    const qs_opt = b.option([]const u8, "quicksilver", "Local Quicksilver checkout path (offline build, zero network fetch)");
    const qs_bridge_mod = buildQuicksilverBridge(b, qs_opt, mlx_serve_raw, mlx_c, target, optimize);

    // Single-seam wrapper over `mlx_serve_raw` routing custom Metal kernels
    // through Host.kernel/mlxlc and through Quicksilver direct Metal when enabled.
    const mlx_serve = b.createModule(.{
        .root_source_file = b.path("src/sdk_mlx_wrap.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_serve_raw", .module = mlx_serve_raw },
            .{ .name = "mlx_c", .module = mlx_c },
            .{ .name = "quicksilver_bridge", .module = qs_bridge_mod },
        },
    });

    const tnx_opt = b.option([]const u8, "turbonax", "Local TurboNAX checkout path (offline build, zero network fetch)");
    const turbonax_mod = resolveTurbonax(b, tnx_opt, mlx_serve, target, optimize) orelse return;

    const root = b.createModule(.{
        .root_source_file = b.path("plugin.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_serve", .module = mlx_serve },
            .{ .name = "mlx_c", .module = mlx_c },
            .{ .name = "turbonax", .module = turbonax_mod },
        },
    });

    const wf = b.addWriteFiles();
    _ = wf.addCopyFile(kit_root.path(b, "mlx.version"), "mlx.version");
    const entry = wf.add("dylib.zig",
        \\comptime {
        \\    @import("mlx_serve").dylib.exportManifest(@import("plugin"), @embedFile("mlx.version"));
        \\}
        \\
    );
    const lib = b.addLibrary(.{
        .name = "qwen4_hint8",
        .linkage = .dynamic,
        .root_module = b.createModule(.{
            .root_source_file = entry,
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "mlx_serve", .module = mlx_serve_raw },
                .{ .name = "plugin", .module = root },
            },
        }),
    });
    lib.linker_allow_shlib_undefined = true;
    b.installArtifact(lib);

    const cfg_test = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("config.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "mlx_serve", .module = mlx_serve },
                .{ .name = "mlx_c", .module = mlx_c },
                .{ .name = "turbonax", .module = turbonax_mod },
            },
        }),
    });
    const test_step = b.step("test", "Run config.zig MLX-free tests");
    test_step.dependOn(&b.addRunArtifact(cfg_test).step);

    const mlx_free_tests = b.addTest(.{
        .name = "mlx-free-test",
        .root_module = root,
        .filters = &mlx_free_filters,
    });
    mlx_free_tests.linker_allow_shlib_undefined = true;
    const mlx_free = b.step("mlx-free-test", "Run MLX-free unit tests");
    mlx_free.dependOn(test_step);
    mlx_free.dependOn(&b.addRunArtifact(mlx_free_tests).step);

    addGpuTests(b, target, optimize, mlx_serve, mlx_c, turbonax_mod);
}

/// Quicksilver bridge module: real `src/quicksilver_bridge.zig` when `-Dquicksilver=<path>` is
/// supplied; clean zero-overhead `src/quicksilver_bridge_noop.zig` fallback otherwise.
fn buildQuicksilverBridge(
    b: *std.Build,
    qs_opt: ?[]const u8,
    mlx_serve_raw: *std.Build.Module,
    mlx_c: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) *std.Build.Module {
    const qp = qs_opt orelse {
        return b.createModule(.{
            .root_source_file = b.path("src/quicksilver_bridge_noop.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "mlx_serve_raw", .module = mlx_serve_raw }},
        });
    };
    const qs_root: std.Build.LazyPath = .{ .cwd_relative = qp };
    const qs_mod = b.createModule(.{
        .root_source_file = qs_root.path(b, "src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    qs_mod.addIncludePath(qs_root.path(b, "src/c"));
    if (target.result.os.tag == .macos) {
        qs_mod.addCSourceFile(.{
            .file = qs_root.path(b, "src/c/qs_metal.m"),
            .flags = &.{ "-O2", "-fobjc-arc", "-Wall", "-Wextra" },
        });
        qs_mod.linkFramework("Metal", .{});
        qs_mod.linkFramework("Foundation", .{});
    }
    return b.createModule(.{
        .root_source_file = b.path("src/quicksilver_bridge.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_serve_raw", .module = mlx_serve_raw },
            .{ .name = "mlx_c", .module = mlx_c },
            .{ .name = "quicksilver", .module = qs_mod },
        },
    });
}

/// TurboNAX: `-Dturbonax=<path>` first, then the URL + hash pin in `build.zig.zon`.
fn resolveTurbonax(
    b: *std.Build,
    tnx_opt: ?[]const u8,
    mlx_serve: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) ?*std.Build.Module {
    const tnx_root: std.Build.LazyPath = if (tnx_opt) |tp|
        .{ .cwd_relative = tp }
    else
        (b.lazyDependency("turbonax", .{ .target = target, .optimize = optimize }) orelse return null).path("");

    return b.createModule(.{
        .root_source_file = tnx_root.path(b, "src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "sdk", .module = mlx_serve }},
    });
}

const mlx_free_filters = [_][]const u8{
    "qwen4_hint8:",
    "mtp:",
};

const gpu_filters = [_][]const u8{
    "gpu-q4h8:",
};

fn addGpuTests(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    mlx_serve: *std.Build.Module,
    mlx_c: *std.Build.Module,
    turbonax_mod: *std.Build.Module,
) void {
    const run_step = b.step("gpu-test", "Run HINT8 GPU tests against server MLX: -Dmlx-lib=<dir>");
    const build_step = b.step("gpu-test-build", "Compile HINT8 GPU tests: -Dmlx-lib=<dir>");
    const mlx_lib = b.option([]const u8, "mlx-lib", "Directory holding libmlx.dylib and libmlxc.dylib") orelse {
        const fail = b.addFail("gpu-test needs -Dmlx-lib=<directory holding libmlx.dylib and libmlxc.dylib>");
        run_step.dependOn(&fail.step);
        build_step.dependOn(&fail.step);
        return;
    };
    const mod = b.createModule(.{
        .root_source_file = b.path("plugin.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_serve", .module = mlx_serve },
            .{ .name = "mlx_c", .module = mlx_c },
            .{ .name = "turbonax", .module = turbonax_mod },
        },
    });
    mod.addLibraryPath(.{ .cwd_relative = mlx_lib });
    mod.addRPath(.{ .cwd_relative = mlx_lib });
    mod.linkSystemLibrary("mlxc", .{});
    mod.linkSystemLibrary("mlx", .{});
    if (mod.resolved_target.?.result.os.tag == .macos) {
        for ([_][]const u8{ "CoreFoundation", "IOKit" }) |f| mod.linkFramework(f, .{});
    }
    const gpu_filter_opt = b.option([]const u8, "gpu-filter", "Override gpu-test filter substring (default: gpu-q4h8:)");
    const active_filters: []const []const u8 = if (gpu_filter_opt) |f| blk: {
        const s = b.allocator.alloc([]const u8, 1) catch @panic("oom");
        s[0] = f;
        break :blk s;
    } else &gpu_filters;
    const t = b.addTest(.{
        .name = "gpu-test",
        .root_module = mod,
        .filters = active_filters,
    });
    run_step.dependOn(&b.addRunArtifact(t).step);
    build_step.dependOn(&b.addInstallArtifact(t, .{}).step);
}

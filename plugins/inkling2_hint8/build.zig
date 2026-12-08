//! Builds inkling2_hint8 against the public mlx-serve plugin kit and TurboNAX (`turbonax`).
//! - `zig build` / `zig build install`: ReleaseFast dylib (`zig-out/lib/libinkling2_hint8.dylib`).
//! - `zig build test`: config.zig's MLX-free tests.
//! - `zig build mlx-free-test` (plugin.json's `test_step`): config.zig and plugin-rooted MLX-free tests.
//! - `zig build mlx-free-test-build`: compiles the plugin-rooted MLX-free test binary without running it.
//! - `zig build check`: analyses the dylib root and GPU tests without emitting binaries.
//! - `zig build gpu-test -Dmlx-lib=<dir>` / `gpu-test-build`: GPU parity & HINT8 tests against the server's MLX (`-Dgpu-filter=a,b` accepts comma-separated substrings).
//! - `zig build longctx-gpu-test -Dmlx-lib=<dir>`: curated long-context GPU parity tests in a single build.
//! - `zig build -Doptimize=ReleaseFast -Dtest-optimize=Debug ...`: build ReleaseFast dylib + fast-compile tests together.
//! - `zig build pack-hint8 -Dmlx-lib=<dir>`: writes the hint8-rf pack of the release at `INKLING2_PACK` into
//!   `INKLING2_PACK_OUT` (a new folder outside the release; `INKLING2_PACK_SOURCE` names the source in the marker).
//!
//! Offline options:
//! - `-Dturbonax=<path>`: local TurboNAX checkout (zero network fetch; never touches `b.lazyDependency("turbonax", ...)`).
//! - `-Dmlx-serve-kit=<path>`: staged kit folder overriding `../../.kit/kit`.

const std = @import("std");

const Deps = struct {
    mlx_serve: *std.Build.Module,
    mlx_c: *std.Build.Module,
    kit_metal: *std.Build.Module,
    turbonax: *std.Build.Module,
};

fn createDeps(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    kit_root: std.Build.LazyPath,
    mlx_c: *std.Build.Module,
    kit_metal: *std.Build.Module,
    tnx_opt: ?[]const u8,
) ?Deps {
    const steel = b.createModule(.{
        .root_source_file = kit_root.path(b, "lib/mlx_steel_sources.zig"),
        .target = target,
        .optimize = optimize,
    });
    const mlx_serve = b.createModule(.{
        .root_source_file = kit_root.path(b, "src/kit.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "mlx_steel_sources", .module = steel }},
    });
    const turbonax_mod = resolveTurbonax(b, tnx_opt, mlx_serve, target, optimize) orelse return null;
    return .{
        .mlx_serve = mlx_serve,
        .mlx_c = mlx_c,
        .kit_metal = kit_metal,
        .turbonax = turbonax_mod,
    };
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const test_optimize = b.option(std.builtin.OptimizeMode, "test-optimize", "Optimization mode for test binaries (defaults to -Doptimize)") orelse optimize;

    const kit_opt = b.option([]const u8, "mlx-serve-kit", "Staged mlx-serve plugin kit directory (overrides ../../.kit/kit)");
    const kit_root: std.Build.LazyPath = if (kit_opt) |kp|
        .{ .cwd_relative = kp }
    else
        (b.lazyDependency("mlx_serve_kit", .{}) orelse return).path("");

    const tc = b.addTranslateC(.{
        .root_source_file = kit_root.path(b, "include/mlx/c/mlx.h"),
        .target = target,
        .optimize = optimize,
    });
    tc.addIncludePath(kit_root.path(b, "include"));
    const mlx_c = tc.createModule();

    const tnx_opt = b.option([]const u8, "turbonax", "Local TurboNAX checkout path (offline build, zero network fetch)");

    const id = b.addOptions();
    id.addOption([]const u8, "source_sha", b.option([]const u8, "source-sha", "The commit this build is from") orelse "unset");

    const km_wf = b.addWriteFiles();
    _ = km_wf.addCopyFile(kit_root.path(b, "src/kernels/attention/nax_tiles.metal"), "nax_tiles.metal");
    _ = km_wf.addCopyFile(kit_root.path(b, "src/kernels/attention/nax_attention.metal"), "nax_attention.metal");
    _ = km_wf.addCopyFile(kit_root.path(b, "src/kernels/norms/add_norm.fmt.metal"), "add_norm.fmt.metal");
    _ = km_wf.addCopyFile(kit_root.path(b, "src/kernels/common/mpp_tensor_ops.metal"), "mpp_tensor_ops.metal");
    _ = km_wf.addCopyFile(kit_root.path(b, "src/kernels/moe/gather_qmm_nax_mapped_header.metal"), "gather_qmm_nax_mapped_header.metal");
    const km_zig = km_wf.add("kit_metal.zig",
        \\pub const nax_tiles: [:0]const u8 = @embedFile("nax_tiles.metal");
        \\pub const nax_attention: [:0]const u8 = @embedFile("nax_attention.metal");
        \\pub const add_norm_fmt: [:0]const u8 = @embedFile("add_norm.fmt.metal");
        \\pub const mpp_tensor_ops: [:0]const u8 = @embedFile("mpp_tensor_ops.metal");
        \\pub const gqmm_mapped_header: [:0]const u8 = @embedFile("gather_qmm_nax_mapped_header.metal");
        \\
    );
    const kit_metal_mod = b.createModule(.{
        .root_source_file = km_zig,
        .target = target,
        .optimize = optimize,
    });

    const deps = createDeps(b, target, optimize, kit_root, mlx_c, kit_metal_mod, tnx_opt) orelse return;
    const test_deps: Deps = if (test_optimize == optimize)
        deps
    else
        createDeps(b, target, test_optimize, kit_root, mlx_c, kit_metal_mod, tnx_opt) orelse return;

    const root = createPluginModule(b, target, optimize, deps.mlx_serve, deps.mlx_c, deps.kit_metal, id, deps.turbonax);
    const test_root = if (test_optimize == optimize)
        root
    else
        createPluginModule(b, target, test_optimize, test_deps.mlx_serve, test_deps.mlx_c, test_deps.kit_metal, id, test_deps.turbonax);

    const wf = b.addWriteFiles();
    _ = wf.addCopyFile(kit_root.path(b, "mlx.version"), "mlx.version");
    const entry = wf.add("dylib.zig",
        \\comptime {
        \\    @import("mlx_serve").dylib.exportManifest(@import("plugin"), @embedFile("mlx.version"));
        \\}
        \\
    );
    const lib = b.addLibrary(.{
        .name = "inkling2_hint8",
        .linkage = .dynamic,
        .root_module = b.createModule(.{
            .root_source_file = entry,
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "mlx_serve", .module = deps.mlx_serve },
                .{ .name = "plugin", .module = root },
            },
        }),
    });
    lib.linker_allow_shlib_undefined = true;
    b.installArtifact(lib);

    const cfg_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("config.zig"),
            .target = target,
            .optimize = test_optimize,
            .imports = &.{
                .{ .name = "mlx_serve", .module = test_deps.mlx_serve },
                .{ .name = "mlx_c", .module = test_deps.mlx_c },
                // config.zig reads a hint8-rf marker by TurboNAX's reader (`turbonax.pack.rf`).
                .{ .name = "turbonax", .module = test_deps.turbonax },
            },
        }),
    });
    const test_step = b.step("test", "Run config.zig MLX-free tests");
    test_step.dependOn(&b.addRunArtifact(cfg_tests).step);

    const plugin_tests = b.addTest(.{
        .name = "mlx-free-test",
        .root_module = test_root,
        .filters = &mlx_free_filters,
    });
    plugin_tests.linker_allow_shlib_undefined = true;
    const mlx_free = b.step("mlx-free-test", "Run the MLX-free tests: config and plugin-rooted");
    mlx_free.dependOn(test_step);
    mlx_free.dependOn(&b.addRunArtifact(plugin_tests).step);

    b.step("mlx-free-test-build", "Compile the MLX-free tests rooted at the plugin without running them")
        .dependOn(&b.addInstallArtifact(plugin_tests, .{}).step);

    const check = b.step("check", "Analyse the dylib root and GPU tests, emitting nothing");
    check.dependOn(&b.addLibrary(.{
        .name = "inkling2_hint8-check",
        .linkage = .dynamic,
        .root_module = lib.root_module,
    }).step);

    const mlx_lib = b.option([]const u8, "mlx-lib", "Directory holding libmlx.dylib and libmlxc.dylib (gpu-test)");
    const gpu_mod = createPluginModule(b, target, test_optimize, test_deps.mlx_serve, test_deps.mlx_c, test_deps.kit_metal, id, test_deps.turbonax);
    check.dependOn(&b.addTest(.{
        .name = "gpu-check",
        .root_module = gpu_mod,
        .filters = &gpu_filters,
    }).step);
    gpuTests(b, target, test_optimize, test_deps.mlx_serve, test_deps.mlx_c, test_deps.kit_metal, id, test_deps.turbonax, mlx_lib);
}

fn resolveTurbonax(
    b: *std.Build,
    tnx_opt: ?[]const u8,
    mlx_serve: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) ?*std.Build.Module {
    const tnx_root: std.Build.LazyPath = if (tnx_opt) |tp|
        .{ .cwd_relative = tp }
    else if (mlx_serve.import_table.get("turbonax")) |kit_tnx|
        return kit_tnx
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

fn createPluginModule(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    mlx_serve: *std.Build.Module,
    mlx_c: *std.Build.Module,
    kit_metal: *std.Build.Module,
    id: *std.Build.Step.Options,
    nax: *std.Build.Module,
) *std.Build.Module {
    const mod = b.createModule(.{
        .root_source_file = b.path("plugin.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_serve", .module = mlx_serve },
            .{ .name = "mlx_c", .module = mlx_c },
            .{ .name = "kit_metal", .module = kit_metal },
        },
    });
    if (mlx_serve.import_table.get("mlx_steel_sources")) |steel| mod.addImport("mlx_steel_sources", steel);
    mod.addOptions("build_id", id);
    mod.addImport("turbonax", nax);
    return mod;
}

const mlx_free_filters = [_][]const u8{"mlx-free:"};

const gpu_filters = [_][]const u8{"gpu-h8:"};

const longctx_gpu_filters = [_][]const u8{
    "relsplit",
    "RELSPLIT_OPT",
    "splitJoin",
    "relnax",
    "relative_attention_nax",
    "prep_strided",
    "prep_vec4_q8",
    "prep_q8_global",
    "prep_q8_tau",
    "prep_verify_vec4",
    "pre_vec4",
    "skip_dead_writes",
    "pre and mid",
    "state_strided",
    "ring_write_donate",
    "draft attention kernel",
    "carried context ring",
};

const pack_filters = [_][]const u8{"pack-hint8:"};

fn splitGpuFilters(b: *std.Build, only: ?[]const u8) []const []const u8 {
    const raw = only orelse return &gpu_filters;
    var out: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, raw, ',');
    while (it.next()) |part| {
        const trimmed = std.mem.trim(u8, part, " \t");
        if (trimmed.len > 0) out.append(b.allocator, trimmed) catch @panic("OOM");
    }
    if (out.items.len == 0) return &gpu_filters;
    return out.toOwnedSlice(b.allocator) catch @panic("OOM");
}

fn gpuTests(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    mlx_serve: *std.Build.Module,
    mlx_c: *std.Build.Module,
    kit_metal: *std.Build.Module,
    id: *std.Build.Step.Options,
    nax: *std.Build.Module,
    mlx_opt: ?[]const u8,
) void {
    const run_step = b.step("gpu-test", "Run GPU tests on Metal: -Dmlx-lib=<dir>");
    const build_step = b.step("gpu-test-build", "Compile GPU tests without running them: -Dmlx-lib=<dir>");
    const longctx_step = b.step("longctx-gpu-test", "Run curated long-context GPU parity tests in one build: -Dmlx-lib=<dir>");
    // The hint8-rf pack writer: the release at INKLING2_PACK written to INKLING2_PACK_OUT (a box step, not a gate).
    const pack_step = b.step("pack-hint8", "Write the hint8-rf pack of INKLING2_PACK into INKLING2_PACK_OUT: -Dmlx-lib=<dir>");
    const mlx_lib = mlx_opt orelse {
        const fail = b.addFail("gpu-test needs -Dmlx-lib=<directory holding libmlx.dylib and libmlxc.dylib>");
        run_step.dependOn(&fail.step);
        build_step.dependOn(&fail.step);
        longctx_step.dependOn(&fail.step);
        pack_step.dependOn(&fail.step);
        return;
    };
    const linked = createPluginModule(b, target, optimize, mlx_serve, mlx_c, kit_metal, id, nax);
    linked.addLibraryPath(.{ .cwd_relative = mlx_lib });
    linked.addRPath(.{ .cwd_relative = mlx_lib });
    linked.linkSystemLibrary("mlxc", .{});
    linked.linkSystemLibrary("mlx", .{});
    if (linked.resolved_target.?.result.os.tag == .macos) {
        for ([_][]const u8{ "CoreFoundation", "IOKit" }) |f| linked.linkFramework(f, .{});
    }
    const only = b.option([]const u8, "gpu-filter", "Run only GPU tests matching comma-separated substrings");
    const t = b.addTest(.{
        .name = "gpu-test",
        .root_module = linked,
        .filters = splitGpuFilters(b, only),
    });
    run_step.dependOn(&b.addRunArtifact(t).step);
    build_step.dependOn(&b.addInstallArtifact(t, .{}).step);

    const lt = b.addTest(.{
        .name = "longctx-gpu-test",
        .root_module = linked,
        .filters = &longctx_gpu_filters,
    });
    longctx_step.dependOn(&b.addRunArtifact(lt).step);

    const pw = b.addTest(.{
        .name = "pack-hint8",
        .root_module = linked,
        .filters = &pack_filters,
    });
    pack_step.dependOn(&b.addRunArtifact(pw).step);
}

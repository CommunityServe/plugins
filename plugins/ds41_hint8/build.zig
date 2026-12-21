//! Builds ds41_hint8 with the mlx-serve plugin kit (a kit staged from an mlx-serve with the copied runner's core
//! exports: README, "Build and test").
//! - `zig build test`: config.zig's MLX-free tests (the kit's step).
//! - `zig build mlx-free-test` (plugin.json's `test_step`): those and the copied runner's MLX-free tests (its levers).
//! - `zig build gpu-test -Dmlx-lib=<dir>`: every test the copied runner carries (its kernel contract, the decode and
//!   prompt fixtures against their references, the wide-pass tests), on the Metal device against the server's own MLX
//!   (the directory holding its libmlx.dylib and libmlxc.dylib); `-Dgpu-filter=<text>` runs the tests whose names hold
//!   it; `-Dslow-tests` the wide tests at the release's 384 experts; `gpu-test-build` only compiles them.
//! - `zig build check`: the dylib's root and the GPU tests analysed, nothing emitted.
//! - `-Dquicksilver=true` (or `-Dquicksilver=<dir>`): link Quicksilver Metal 4 runtime (`DS41_HINT8_ZERO_MLX=1`,
//!   0% libmlx). `=true` fetches the pinned Quicksilver commit from `build.zig.zon`; `<dir>` builds offline against a
//!   local checkout. Without `-Dquicksilver` (or `-Dquicksilver=false`), Stock MLX `0.33.0` behavior is 100% unchanged.
//! - `-Dprecompile-metal` (optional, default true on macOS when `-Dquicksilver` is set): AOT precompile static
//!   Quicksilver Metal shaders into embedded `.metallib`.
//! The kit's expert stream (the copied runner reads a streamed bank through it) compiles its read pool in; the runner
//! and the stream reach MLX's internals through the process's host table (`Host.process()`): the server's in a served
//! load, the kit's `testHost` in gpu-test.
//! TurboNAX (build.zig.zon, by URL and hash; `-Dturbonax=<dir>` a local checkout instead) over `sdk` (`src/sdk_mlx_wrap.zig`):
//! `DS41_HINT8_PF_INT8=5`'s HINT8-RF trunk kernels and the HINT4XL Engram table's level table (`src/engram_hint4xl.zig`).

const std = @import("std");
const kit_build = @import("mlx_serve_kit");

pub fn build(b: *std.Build) void {
    const lib = kit_build.plugin(b, .{ .name = "ds41_hint8" });
    const root = lib.root_module.import_table.get("plugin").?;
    const target = root.resolved_target.?;
    const optimize = root.optimize.?;
    const slow = b.option(bool, "slow-tests", "The wide tests at the release's 384 experts (gpu-test)") orelse false;

    const mlx_serve_raw = root.import_table.get("mlx_serve").?;
    const mlx_c = root.import_table.get("mlx_c").?;
    const steel = mlx_serve_raw.import_table.get("mlx_steel_sources").?;

    const qs_opt = b.option([]const u8, "quicksilver", "Enable Quicksilver backend (true|false|<local-dir>; true uses pinned build.zig.zon)");
    const has_quicksilver: bool = if (qs_opt) |raw| !std.mem.eql(u8, raw, "false") and !std.mem.eql(u8, raw, "0") and raw.len > 0 else false;
    const precompile_metal = b.option(
        bool,
        "precompile-metal",
        "AOT precompile static Quicksilver Metal shaders into embedded .metallib (default: true on macOS when -Dquicksilver is enabled)",
    ) orelse (has_quicksilver and target.result.os.tag == .macos);
    const qs_options = b.addOptions();
    qs_options.addOption(bool, "has_quicksilver", has_quicksilver);
    const qs_opts_mod = qs_options.createModule();
    const qs_mod = buildQuicksilverModule(b, qs_opt, has_quicksilver, precompile_metal, target, optimize) orelse return;

    // Single-seam wrapper over `mlx_serve_raw` routing MLX, weights, blocks, and device queries
    // natively to Quicksilver Metal 4 when `DS41_HINT8_ZERO_MLX=1`, and verbatim to `mlx_serve_raw` otherwise.
    const sdk = b.createModule(.{
        .root_source_file = b.path("src/sdk_mlx_wrap.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_serve_raw", .module = mlx_serve_raw },
            .{ .name = "mlx_c", .module = mlx_c },
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "qs_options", .module = qs_opts_mod },
        },
    });
    root.addImport("mlx_serve", sdk);
    root.addImport("quicksilver", qs_mod);
    root.addImport("qs_options", qs_opts_mod);

    const nax_root: std.Build.LazyPath = if (b.option([]const u8, "turbonax", "A TurboNAX checkout to build against in place of the pinned one")) |dir|
        .{ .cwd_relative = b.pathJoin(&.{ dir, "src/root.zig" }) }
    else if (b.lazyDependency("turbonax", .{})) |dep| dep.path("src/root.zig") else return;
    const nax = b.createModule(.{
        .root_source_file = nax_root,
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "sdk", .module = sdk }},
    });
    root.addImport("turbonax", nax);
    wire(b, root, steel, slow);

    const tests = b.addTest(.{ .name = "mlx-free-test", .root_module = root, .filters = &mlx_free_filters });
    tests.linker_allow_shlib_undefined = true;
    const mlx_free = b.step("mlx-free-test", "Run the MLX-free tests: the kit's and the copied runner's levers");
    mlx_free.dependOn(&b.top_level_steps.get("test").?.step);
    mlx_free.dependOn(&b.addRunArtifact(tests).step);
    // The pack converter's own tests (CPU): the python3 first on PATH, with numpy (the table modes need it).
    const pack_tests = b.addSystemCommand(&.{ "python3", "-m", "unittest", "discover", "-s" });
    pack_tests.addDirectoryArg(b.path("scripts"));
    pack_tests.addArgs(&.{ "-p", "test_*.py" });
    mlx_free.dependOn(&pack_tests.step);

    const check = b.step("check", "Analyse the dylib's root and the GPU tests, emitting nothing");
    check.dependOn(&b.addLibrary(.{ .name = "ds41_hint8-check", .linkage = .dynamic, .root_module = lib.root_module }).step);
    const gpu_mod = gpuModule(b, root, steel, null, slow);
    check.dependOn(&b.addTest(.{ .name = "gpu-check", .root_module = gpu_mod }).step);
    gpuTests(b, root, steel, slow);
}

const qs_precompiled_metal_shaders = [_][]const u8{
    "src/metal/qs_ops.metal",
    "src/metal/qs_elem_ops.metal",
    "src/metal/qs_llm.metal",
    "src/metal/qs_nax_ops.metal",
    "src/metal/qs_mlx_nax_qmm.metal",
    "src/metal/qs_mlx_nax_sdpa.metal",
    "src/metal/qs_mlx_nax_gemm_thin.metal",
    "src/metal/qs_mxfp.metal",
};

fn attachPrecompiledMetallibs(
    b: *std.Build,
    mod: *std.Build.Module,
    qs_root: std.Build.LazyPath,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    precompile_metal: bool,
) void {
    if (precompile_metal and target.result.os.tag == .macos) {
        const cmd = b.addSystemCommand(&.{"bash"});
        cmd.setName("precompile-metallibs");
        cmd.addFileArg(qs_root.path(b, "scripts/precompile_metallibs.sh"));
        const out_dir = cmd.addOutputDirectoryArg2("precompiled_metallibs", .{});
        for (qs_precompiled_metal_shaders) |rel_path| {
            cmd.addFileArg(qs_root.path(b, rel_path));
        }
        const precompiled_mod = b.createModule(.{
            .root_source_file = out_dir.path(b, "precompiled_metallibs.zig"),
            .target = target,
            .optimize = optimize,
        });
        mod.addImport("precompiled_metallibs", precompiled_mod);
        return;
    }
    const wf = b.addWriteFiles();
    const stub = wf.add("precompiled_metallibs.zig",
        \\pub const Entry = struct {
        \\    name: []const u8,
        \\    source_sha256: [32]u8,
        \\    lang_ver: u32,
        \\    math_mode: c_int,
        \\    metallib: []const u8,
        \\};
        \\pub const entries: []const Entry = &.{};
        \\
    );
    const precompiled_mod = b.createModule(.{
        .root_source_file = stub,
        .target = target,
        .optimize = optimize,
    });
    mod.addImport("precompiled_metallibs", precompiled_mod);
}

fn buildQuicksilverModule(
    b: *std.Build,
    qs_opt: ?[]const u8,
    has_quicksilver: bool,
    precompile_metal: bool,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) ?*std.Build.Module {
    if (!has_quicksilver) {
        const wf_qs = b.addWriteFiles();
        const stub_src = wf_qs.add("quicksilver_stub.zig", "pub const has_quicksilver: bool = false;\n");
        return b.createModule(.{
            .root_source_file = stub_src,
            .target = target,
            .optimize = optimize,
        });
    }
    const raw = qs_opt.?;
    const qs_root: std.Build.LazyPath = if (std.mem.eql(u8, raw, "true") or std.mem.eql(u8, raw, "1")) blk: {
        const dep = b.lazyDependency("quicksilver", .{}) orelse return null;
        break :blk dep.path("");
    } else .{ .cwd_relative = raw };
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
    attachPrecompiledMetallibs(b, qs_mod, qs_root, target, optimize, precompile_metal);
    return qs_mod;
}

/// The kit's expert stream's read pool, the build options the copied tests read and the kit's MLX steel headers (the
/// copied MLX-order GEMM, src/nax/mlx_gemm/, inlines them on the non-Zero-MLX path), over `m`.
fn wire(b: *std.Build, m: *std.Build.Module, steel: *std.Build.Module, slow: bool) void {
    kit_build.streamSources(b, m, false);
    m.addImport("mlx_steel_sources", steel);
    const opts = b.addOptions();
    opts.addOption(bool, "slow_tests", slow);
    // The pack converter, which src/pack_test.zig runs on a tiny checkpoint.
    opts.addOptionPath("pack_script", b.path("scripts/dsv41_nvfp4_pack.py"));
    m.addOptions("build_options", opts);
}

/// The tests `mlx-free-test` runs, by name: this plugin's claim and the copied lever table's.
const mlx_free_filters = [_][]const u8{ "ds41_hint8", "deepseek_v41 levers" };

/// The GPU tests' own graph over plugin.zig (whose test block reaches every copied test), linked to the server's MLX at
/// `mlx_lib` (null: analysed only).
fn gpuModule(b: *std.Build, root: *std.Build.Module, steel: *std.Build.Module, mlx_lib: ?[]const u8, slow: bool) *std.Build.Module {
    const mod = b.createModule(.{
        .root_source_file = b.path("plugin.zig"),
        .target = root.resolved_target,
        .optimize = root.optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_serve", .module = root.import_table.get("mlx_serve").? },
            .{ .name = "mlx_c", .module = root.import_table.get("mlx_c").? },
            .{ .name = "turbonax", .module = root.import_table.get("turbonax").? },
            .{ .name = "quicksilver", .module = root.import_table.get("quicksilver").? },
            .{ .name = "qs_options", .module = root.import_table.get("qs_options").? },
        },
    });
    wire(b, mod, steel, slow);
    // A process that runs plugin code as the server does: its MLX and its Host table's shims.
    if (mlx_lib) |dir| kit_build.testHost(b, mod, dir);
    return mod;
}

fn gpuTests(b: *std.Build, root: *std.Build.Module, steel: *std.Build.Module, slow: bool) void {
    const run_step = b.step("gpu-test", "Run the copied runner's tests on the Metal device: -Dmlx-lib=<dir>");
    const build_step = b.step("gpu-test-build", "Compile the copied runner's tests without running them: -Dmlx-lib=<dir>");
    const mlx_lib = b.option([]const u8, "mlx-lib", "The directory holding the server's libmlx.dylib and libmlxc.dylib (gpu-test)") orelse {
        const fail = b.addFail("gpu-test needs -Dmlx-lib=<the directory holding the server's libmlx.dylib and libmlxc.dylib>");
        run_step.dependOn(&fail.step);
        build_step.dependOn(&fail.step);
        return;
    };
    const filter = b.option([]const u8, "gpu-filter", "gpu-test: only the tests whose names hold this text");
    const t = b.addTest(.{ .name = "gpu-test", .root_module = gpuModule(b, root, steel, mlx_lib, slow), .filters = if (filter) |f| b.dupeStrings(&.{f}) else &.{} });
    run_step.dependOn(&b.addRunArtifact(t).step);
    build_step.dependOn(&b.addInstallArtifact(t, .{}).step);
}

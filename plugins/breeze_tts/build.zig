//! Builds this plugin with the mlx-serve plugin kit: `zig build` writes zig-out/lib/libbreeze_tts.dylib, `zig build test`
//! runs its MLX-free tests; `mlx-serve plugin check` runs the conformance suite on the dylib.
//!
//! The kit's `test` step roots `config.zig`, which is where the claim, parse and bill tests live. The engine's tests
//! (`engine.zig`, `plugin.zig`) need the MLX bindings, so they root a module of their own with `linker_allow_shlib_undefined`,
//! the same way sushi_ds41 roots its GPU tests: the symbols resolve against the server's libmlxc. The two gated live
//! tests read `MLX_SERVE_BREEZE_MODEL` / `MLX_SERVE_MIMI_ENCODE` and skip when unset.

const std = @import("std");

pub fn build(b: *std.Build) void {
    const lib = @import("mlx_serve_kit").plugin(b, .{ .name = "breeze_tts" });
    const root = lib.root_module.import_table.get("plugin").?;

    // mlx-c resolves against the server's own libmlxc, so the runner needs the directory that holds it:
    // `zig build engine-test -Dmlx-lib=<dir>` (mlx-serve's `lib/mlx/lib`, or Homebrew's lib). Declared before the
    // return so `--help` lists it without the option.
    const mlx_lib = b.option([]const u8, "mlx-lib", "Directory holding the libmlxc.dylib the engine tests load") orelse return;
    const engine_tests = b.addTest(.{ .root_module = engineRoot(b, root), .filters = &.{"breeze_tts"} });
    engine_tests.linker_allow_shlib_undefined = true;
    // Link to the MLX the caller names (the server's own, so its pin), the way
    // sushi_ds41's gpu-test does: the search path and rpath ride the option, so
    // a nonstandard libmlxc resolves at link time, not only through DYLD.
    engine_tests.root_module.addLibraryPath(.{ .cwd_relative = mlx_lib });
    engine_tests.root_module.linkSystemLibrary("mlxc", .{ .use_pkg_config = .no });
    engine_tests.root_module.addRPath(.{ .cwd_relative = mlx_lib });
    const run = b.addRunArtifact(engine_tests);
    run.setEnvironmentVariable("DYLD_LIBRARY_PATH", mlx_lib);
    // The live tests name their pack and codec oracle; unset, they skip. A run step starts with a
    // clean environment, so forward the four this suite reads — and through the env map, which a
    // cached run re-checks, so setting a pack path re-runs the suite instead of replaying a
    // cached all-skipped one.
    const env_map = run.getEnvMap();
    inline for ([_][]const u8{ "MLX_SERVE_BREEZE_MODEL", "MLX_SERVE_MIMI_ENCODE", "MLX_SERVE_MIMI_WAV", "MLX_SERVE_MIMI_ORACLE" }) |k| {
        if (b.graph.environ_map.get(k)) |v| env_map.put(k, v) catch {};
    }
    b.step("engine-test", "Run the engine's tests (needs -Dmlx-lib; the two live ones skip without a pack)").dependOn(&run.step);
}

/// The plugin's root re-rooted at `engine.zig`, with the kit modules the root already carries.
fn engineRoot(b: *std.Build, root: *std.Build.Module) *std.Build.Module {
    var imports: std.ArrayList(std.Build.Module.Import) = .empty;
    for (root.import_table.keys(), root.import_table.values()) |name, module| {
        imports.append(b.allocator, .{ .name = name, .module = module }) catch @panic("out of memory");
    }
    return b.createModule(.{
        .root_source_file = b.path("engine.zig"),
        .target = root.resolved_target,
        .optimize = root.optimize,
        .link_libc = true,
        .imports = imports.items,
    });
}

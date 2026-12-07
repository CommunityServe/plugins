//! Builds the Amazon Ergo plugin with the mlx-serve plugin kit: `zig build` writes zig-out/lib/libergo.dylib,
//! `zig build test` runs its MLX-free config tests; `mlx-serve plugin check` runs the conformance suite on the dylib.

const std = @import("std");

pub fn build(b: *std.Build) void {
    const lib = @import("mlx_serve_kit").plugin(b, .{ .name = "ergo" });
    const root = lib.root_module.import_table.get("plugin").?;
    const mlx_serve = root.import_table.get("mlx_serve").?;
    const sushi = b.dependency("sushi_ds41", .{});
    const exl3_host = b.createModule(.{
        .root_source_file = b.path("exl3_host.zig"),
        .target = root.resolved_target,
        .optimize = root.optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "mlx_serve", .module = mlx_serve }},
    });
    const exl3 = b.createModule(.{
        .root_source_file = sushi.path("src/sushi/exl3/root.zig"),
        .target = root.resolved_target,
        .optimize = root.optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "mlx_host", .module = exl3_host }},
    });
    root.addImport("sushi_exl3", exl3);

    // The std-only files that read the pack's untrusted bytes (disk_embed.zig, untrusted.zig), MLX-free: roots of their
    // own in the kit's `test` step.
    const test_step = b.top_level_steps.get("test").?;
    for ([_][]const u8{ "disk_embed.zig", "untrusted.zig" }) |file| {
        const m = b.createModule(.{
            .root_source_file = b.path(file),
            .target = root.resolved_target,
            .optimize = root.optimize,
            .link_libc = true,
        });
        test_step.step.dependOn(&b.addRunArtifact(b.addTest(.{ .name = file, .root_module = m })).step);
    }

    // Optional Metal GPU parity tests, in a process that runs plugin code as the server does: the server's MLX and the
    // kit's `testHost` shims behind the `Host` table (never the plugin dylib): `zig build gpu-test -Dmlx-lib=<dir>`
    const mlx_lib = b.option([]const u8, "mlx-lib", "The directory holding the server's libmlx.dylib and libmlxc.dylib (gpu-test)") orelse return;
    const gpu = b.createModule(.{
        .root_source_file = b.path("ep_gpu_test.zig"),
        .target = root.resolved_target,
        .optimize = root.optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_serve", .module = mlx_serve },
            .{ .name = "sushi_exl3", .module = exl3 },
        },
    });
    @import("mlx_serve_kit").testHost(b, gpu, mlx_lib);
    const gpu_run = b.addRunArtifact(b.addTest(.{ .root_module = gpu }));
    b.step("gpu-test", "Run Ergo Metal GPU parity tests (EP2 vs SOLO, DSpark bs=9, batched B>1, NAX rows 9..16)").dependOn(&gpu_run.step);
}

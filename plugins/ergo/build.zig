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
}

//! Builds hy41_tp with the mlx-serve plugin kit (`.kit/kit` at the repository root: a staged kit at the server's
//! MLX pin, `zig build kit` in an mlx-serve checkout).
//! - `zig build -Doptimize=ReleaseFast`: the plugin library (.dylib on macOS, .so on Linux).
//! - `zig build test`: config.zig's MLX-free tests (the kit's step).
//! - `zig build gpu-test -Dmlx-lib=<dir>`: every test, linked to the server's MLX (the directory holding
//!   libmlx and libmlxc).
//! - `zig build timing -Dmlx-lib=<dir> -Doptimize=ReleaseFast -- [group]`: times the kernels alone (src/fast/timing.zig).

const std = @import("std");
const kit_build = @import("mlx_serve_kit");

pub fn build(b: *std.Build) void {
    const lib = kit_build.plugin(b, .{ .name = "hy41_tp" });
    const root = lib.root_module.import_table.get("plugin").?;
    const options = b.addOptions();
    options.addOption(u32, "identity", identity(b, root) catch @panic("cannot identify hy41_tp sources"));
    root.addOptions("hy41_build", options);
    const mlx_lib = b.option([]const u8, "mlx-lib", "The server's MLX lib directory, for gpu-test") orelse return;
    const filters = b.option([]const []const u8, "test-filter", "Only the gpu-test tests whose name holds this, or one of several with | between") orelse &.{};
    var filter: []const []const u8 = &.{};
    for (filters) |f| {
        var parts = std.mem.splitScalar(u8, f, '|');
        while (parts.next()) |x| filter = std.mem.concat(b.allocator, []const u8, &.{ filter, &.{x} }) catch @panic("OOM");
    }
    const m = b.createModule(.{
        .root_source_file = b.path("plugin.zig"),
        .target = root.resolved_target,
        .optimize = root.optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "mlx_serve", .module = root.import_table.get("mlx_serve").? }},
    });
    m.addOptions("hy41_build", options);
    kit_build.testHost(b, m, mlx_lib);
    const t = b.addTest(.{ .root_module = m, .filters = filter });
    b.step("gpu-test", "Run every test against the server's MLX").dependOn(&b.addRunArtifact(t).step);

    const timing_root = b.createModule(.{
        .root_source_file = b.path("timing.zig"),
        .target = root.resolved_target,
        .optimize = root.optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "mlx_serve", .module = root.import_table.get("mlx_serve").? }},
    });
    kit_build.testHost(b, timing_root, mlx_lib);
    const timing = b.addRunArtifact(b.addExecutable(.{ .name = "timing", .root_module = timing_root }));
    timing.addPassthruArgs();
    b.step("timing", "Time the kernels alone, all or one group (-- [group])").dependOn(&timing.step);
}

// A source identity independent of checkout path, mtimes and directory enumeration.
// Track the inputs in the configure cache too, so incremental builds agree with clean ones.
fn identity(b: *std.Build, root: *std.Build.Module) !u32 {
    const io = b.graph.io;
    var dir = try b.root.openDir(io, ".", .{});
    defer dir.close(io);
    var src = try dir.openDir(io, "src", .{ .iterate = true });
    defer src.close(io);
    b.dependOnDirectoryContents(b.path("src"));
    var files: std.ArrayList([]const u8) = .empty;
    try files.appendSlice(b.allocator, &.{ "build.zig", "build.zig.zon", "config.zig", "plugin.zig", "plugin.json" });
    var walker = try src.walk(b.allocator);
    defer walker.deinit();
    while (try walker.next(io)) |entry| {
        const path = b.fmt("src/{s}", .{entry.path});
        if (entry.kind == .directory) b.dependOnDirectoryContents(b.path(path));
        if (entry.kind == .file and (std.mem.endsWith(u8, path, ".zig") or std.mem.endsWith(u8, path, ".metal")))
            try files.append(b.allocator, path);
    }
    std.mem.sort([]const u8, files.items, {}, struct {
        fn less(_: void, a: []const u8, other: []const u8) bool {
            return std.mem.lessThan(u8, a, other);
        }
    }.less);
    var hash = std.hash.Wyhash.init(41);
    hash.update(@import("builtin").zig_version_string);
    hash.update(@tagName(root.optimize orelse .debug));
    for (files.items) |path| {
        b.dependOnFileContents(b.path(path));
        const data = try dir.readFileAlloc(io, path, b.allocator, .unlimited);
        defer b.allocator.free(data);
        hash.update(path);
        hash.update(data);
    }
    return @truncate(hash.final());
}

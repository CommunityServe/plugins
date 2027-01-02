//! Builds dsv41_tp with the mlx-serve plugin kit (`.kit/kit` at the repository root: a staged kit at the server's
//! MLX pin, `zig build kit` in an mlx-serve checkout).
//! - `zig build -Doptimize=ReleaseFast`: the plugin library (.dylib on macOS, .so on Linux).
//! - `zig build test`: config.zig's MLX-free tests (the kit's step).
//! - `zig build gpu-test -Dmlx-lib=<dir>`: every test, linked to the server's MLX (the directory holding
//!   libmlx and libmlxc); the kernel tests and the pair check run on a Mac's GPU only.
//! - `zig build fixture -- <dir>`: the pair check's tiny pack, marked for this plugin, written into an empty folder.

const std = @import("std");
const kit_build = @import("mlx_serve_kit");

// Trial builds often share a version. Give the load handshake a stable identity
// across checkout paths and directory order, including the embedded Metal text.
fn sourceId(b: *std.Build) !u64 {
    const io = b.graph.io;
    const root = try b.root.openDir(io, ".", .{});
    defer root.close(io);
    const src = try root.openDir(io, "src", .{ .iterate = true });
    defer src.close(io);
    var walk = try src.walk(b.allocator);
    defer walk.deinit();
    var names: std.ArrayList([]const u8) = .empty;
    try names.appendSlice(b.allocator, &.{ "build.zig", "build.zig.zon", "config.zig", "plugin.zig", "MLX_SERVE_REF" });
    b.dependOnDirectoryContents(b.path("src"));
    while (try walk.next(io)) |entry| {
        const name = b.fmt("src/{s}", .{entry.path});
        if (entry.kind == .directory) b.dependOnDirectoryContents(b.path(name)) else if (entry.kind == .file and
            (std.mem.endsWith(u8, name, ".zig") or std.mem.endsWith(u8, name, ".metal")))
            try names.append(b.allocator, name);
    }
    std.mem.sort([]const u8, names.items, {}, struct {
        fn before(_: void, a: []const u8, c: []const u8) bool {
            return std.mem.lessThan(u8, a, c);
        }
    }.before);
    var hash = std.hash.Wyhash.init(0);
    for (names.items) |name| {
        b.dependOnFileContents(b.path(name));
        const bytes = try root.readFileAlloc(io, name, b.allocator, .unlimited);
        defer b.allocator.free(bytes);
        hash.update(name);
        hash.update(std.mem.asBytes(&bytes.len));
        hash.update(bytes);
    }
    return hash.final();
}

pub fn build(b: *std.Build) void {
    const lib = kit_build.plugin(b, .{ .name = "dsv41_tp" });
    const root = lib.root_module.import_table.get("plugin").?;
    // The prompt's gate GEMM inlines MLX's steel headers, which the kit embeds for its own blocks.
    const steel = root.import_table.get("mlx_serve").?.import_table.get("mlx_steel_sources").?;
    root.addImport("mlx_steel_sources", steel);
    const identity = b.addOptions();
    identity.addOption(u64, "source_id", sourceId(b) catch |err| std.debug.panic("cannot identify dsv41_tp sources: {t}", .{err}));
    root.addOptions("dsv41_build", identity);
    const writer = b.addExecutable(.{ .name = "write-fixture", .root_module = b.createModule(.{
        .root_source_file = b.path("src/write_fixture.zig"),
        .target = b.graph.host,
        .imports = &.{.{ .name = "plugin", .module = root }},
    }) });
    const write = b.addRunArtifact(writer);
    write.has_side_effects = true;
    write.addPassthruArgs();
    b.step("fixture", "Write the pair check's pack into an empty folder (-- <dir>)").dependOn(&write.step);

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
        .imports = &.{
            .{ .name = "mlx_serve", .module = root.import_table.get("mlx_serve").? },
            .{ .name = "mlx_steel_sources", .module = steel },
            .{ .name = "mlx_c", .module = root.import_table.get("mlx_c").? },
        },
    });
    m.addOptions("dsv41_build", identity);
    kit_build.testHost(b, m, mlx_lib);
    const t = b.addTest(.{ .root_module = m, .filters = filter });
    const run = b.addRunArtifact(t);
    // Never from the cache: launches that race on the GPU can pass once.
    run.has_side_effects = true;
    b.step("gpu-test", "Run every test against the server's MLX").dependOn(&run.step);
}

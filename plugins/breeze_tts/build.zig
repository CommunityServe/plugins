//! Builds this plugin with the mlx-serve plugin kit. `zig build` writes zig-out/lib/libbreeze_tts.dylib.
//! `zig build test` runs config.zig's MLX-free tests. `zig build mlx-free-test` runs those and the
//! host-side tests rooted at the plugin. plugin.json names it as `test_step`, and scripts/build.sh runs it.
//! `zig build live-test` runs the tests that need the device or a pack. Their fixture variables decide which run.
//! Run `live-test` with `-Doptimize=ReleaseFast`, because its host loops are the engine's own.

const std = @import("std");

pub fn build(b: *std.Build) void {
    const lib = @import("mlx_serve_kit").plugin(b, .{ .name = "breeze_tts" });
    const root = lib.root_module.import_table.get("plugin").?;
    // The kit's test step roots config.zig, and config.zig cannot see engine.zig. So a test of the host
    // code runs rooted at the plugin, by name, with MLX left undefined because it never calls MLX.
    const tests = b.addTest(.{ .name = "mlx-free-test", .root_module = root, .filters = &mlx_free_filters });
    tests.linker_allow_shlib_undefined = true;
    const mlx_free = b.step("mlx-free-test", "Run the MLX-free tests: the kit's and those rooted at the plugin");
    mlx_free.dependOn(&b.top_level_steps.get("test").?.step);
    mlx_free.dependOn(&b.addRunArtifact(tests).step);

    // The live tests get the plugin root as their own module. Linking MLX into that module must not reach
    // the dylib, whose mlx-c stays undefined until the server loads it.
    const live_imports: []const std.Build.Module.Import = &.{
        .{ .name = "mlx_serve", .module = root.import_table.get("mlx_serve").? },
        .{ .name = "mlx_c", .module = root.import_table.get("mlx_c").? },
    };
    const live_root = b.createModule(.{
        .root_source_file = b.path("plugin.zig"),
        .target = root.resolved_target.?,
        .optimize = root.optimize,
        .link_libc = true,
        .imports = live_imports,
    });
    const live = b.addTest(.{ .name = "live-test", .root_module = live_root, .filters = &live_filters });
    const frameworks = b.option([]const u8, "mlx-frameworks", "The folder holding the MLX-Serve app's libmlxc.dylib and libmlx.dylib") orelse
        "/Applications/MLX-Serve.app/Contents/Frameworks";
    live_root.addLibraryPath(.{ .cwd_relative = frameworks });
    live_root.linkSystemLibrary("mlxc", .{});
    live_root.addRPath(.{ .cwd_relative = frameworks });
    for ([_][]const u8{ "Metal", "Foundation", "QuartzCore", "Accelerate", "IOKit" }) |fw| live_root.linkFramework(fw, .{});
    const run_live = b.addRunArtifact(live);
    run_live.has_side_effects = true; // the fixture variables are its inputs, and zig does not see them
    run_live.setCwd(b.path("."));
    const bin = b.step("live-test-bin", "Only build the live tests, to zig-out/bin/live-test (bench/parity.py runs it)");
    bin.dependOn(&b.addInstallArtifact(live, .{ .dest_dir = .{ .override = .{ .custom = "bin" } } }).step);
    b.step("live-test", "Run the tests that need the device or a pack (skip unless their fixture variables are set)")
        .dependOn(&run_live.step);
}

const mlx_free_filters = [_][]const u8{
    "voice slot validation",
    "estimateFrames clamp",
    "segmentCeiling counts every segment's frames",
    "splitSentences latin, cjk, hard split",
    "segmentFits window + cap",
    "sampler deterministic + temp0 argmax",
    "frameEmbed sums table rows",
    "KvBuffer capacity growth and bounds",
    "batched CFG left-pad geometry",
    "sampler history penalty: the caller's seen rows, cleared on every call",
    "applyCfg blends conditional and unconditional logits",
    "sampler top_p nucleus filtering",
    "projHost reads the weight in [out, in] order",
    "progress counts finished frames",
};

const live_filters = [_][]const u8{
    "breeze forward releases temporary device arrays",
    "KvBuffer step equals full forward and frees",
    "device sampler matches host argmax, top_k, top_p, and mask",
    "batched B=2 depth CFG matches serial B=1",
    "batched B=2 backbone CFG with unequal prompt lengths",
    "a depth step at its codebook's position equals the full span's last row",
    "a quantized pack's layer matches its dense twin in both layouts, and frees",
    "live synthesize",
    "mimi encoder parity vs oracle",
    "live parity record",
    "live parity vs oracle",
    "a ranged decode equals one decode of the whole table",
};

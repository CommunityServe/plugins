//! Builds the `sheetsage2` media plugin with the mlx-serve plugin kit.
//! `zig build` writes zig-out/lib/libsheetsage2.dylib.
//! `zig build test` runs config.zig's MLX-free tests; `zig build mlx-free-test` runs those plus the
//! tokenizer, grammar, notation, audio-resampler, and path-resolution tests rooted at plugin.zig.

const std = @import("std");

pub fn build(b: *std.Build) void {
    const lib = @import("mlx_serve_kit").plugin(b, .{ .name = "sheetsage2" });
    const root = lib.root_module.import_table.get("plugin").?;

    const tests = b.addTest(.{ .name = "mlx-free-test", .root_module = root });
    tests.linker_allow_shlib_undefined = true;
    const mlx_free = b.step("mlx-free-test", "Run all MLX-free tests (config, tokenizer, grammar, notation, audio, transcribe)");
    mlx_free.dependOn(&b.top_level_steps.get("test").?.step);
    mlx_free.dependOn(&b.addRunArtifact(tests).step);
}

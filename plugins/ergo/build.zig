//! Builds the Amazon Ergo plugin with the mlx-serve plugin kit: `zig build` writes zig-out/lib/libergo.dylib,
//! `zig build test` runs its MLX-free config tests; `mlx-serve plugin check` runs the conformance suite on the dylib.

pub fn build(b: *@import("std").Build) void {
    _ = @import("mlx_serve_kit").plugin(b, .{ .name = "ergo" });
}

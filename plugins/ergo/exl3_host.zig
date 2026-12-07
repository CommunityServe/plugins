//! Minimal `mlx_host` shim for the shared `sushi_exl3` module: re-exports the kit's `mlx` and `log` directly
//! (so `sushi_exl3.Proj` carries `kit.mlx.mlx_array` with zero type conversion and shares the host's MLX error latch),
//! plus `io_util.Stopwatch` used by `expert_exl3_kernels.zig`.

const std = @import("std");
const kit = @import("mlx_serve");

pub const mlx = kit.mlx;
pub const log = kit.log;

pub const io_util = struct {
    pub const Stopwatch = struct {
        io: std.Io,
        started_at: std.Io.Timestamp,

        pub fn init(io: std.Io) Stopwatch {
            return .{ .io = io, .started_at = std.Io.Timestamp.now(io, .boot) };
        }

        pub fn read(s: Stopwatch) u64 {
            return @intCast(s.started_at.untilNow(s.io, .boot).nanoseconds);
        }
    };
};

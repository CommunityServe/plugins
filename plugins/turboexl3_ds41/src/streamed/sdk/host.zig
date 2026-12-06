//! The server's host table as this plugin keeps it at its load (`use`, from `LoadCtx.host`): the one route by which the
//! plugin's code reaches the server's facilities (its log, its MLX shims: events, uninitialized buffers, the launch
//! cache, the command-buffer split). Null before the first load.

const kit = @import("mlx_serve");

var kept: ?kit.host.Host = null;

pub fn use(h: kit.host.Host) void {
    kept = h;
}

pub fn get() ?kit.host.Host {
    return kept;
}

pub fn gpu() ?*const kit.abi.host.HostGpu {
    return (kept orelse return null).gpu();
}

//! The copied runner's tests' view of the machine (mlx-serve's `sdk/testing/world.zig`, which the kit does not ship):
//! what the GPU offers (`nax`, `tf32`, `gpuGen`), read through the kit's `mlx_device`. mlx-serve's test world also puts
//! every registered variable, MLX's limits and a reference machine back before each test; here each test sets and
//! restores what it changes itself (`env.override`).

const kit = @import("mlx_serve");
const device = kit.mlx_device;

/// The GPU's NAX, as a test whose arms or skip depend on it reads it.
pub fn nax() bool {
    return device.naxAvailable();
}

/// Whether MLX rounds f32 matmuls to TF32 here.
pub fn tf32() bool {
    return device.tf32Matmul();
}

/// The GPU generation.
pub fn gpuGen() u32 {
    return device.deviceGeneration().gen;
}

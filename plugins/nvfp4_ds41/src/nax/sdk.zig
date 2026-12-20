//! What the copied NAX gathers and GEMMs (src/nax/) take from their consumer as `sdk` (TurboNAX's word for the module a
//! consumer hands it): the kit's `mlx`, `log` and `mlx_device`, and `nax_host`, this plugin's answers to what mlx-serve's
//! `src/sdk/nax_host.zig` answered at #1256: the fp4 / fp8 scale decode the gathers prefix (this plugin's copy,
//! src/fp/fp4.zig), the bf16 sigmoid table of the paired SwiGLU epilogue, MLX's steel NAX headers (the kit's
//! `mlx_steel_sources`, build.zig), the unfused SwiGLU references of the tests and the slow-tests switch.

const kit = @import("mlx_serve");

pub const mlx = kit.mlx;
pub const log = kit.log;
pub const mlx_device = kit.mlx_device;
pub const zeroMlxEnabled = kit.zeroMlxEnabled;
pub const zeroMlxLossyDefaultsAllowed = kit.zeroMlxLossyDefaultsAllowed;
pub const qsGemmNtWiden = kit.qsGemmNtWiden;

pub const nax_host = struct {
    pub const fp4_scale_header = @import("../fp/fp4.zig").SCALE_HEADER;
    pub const sigmoidTable = kit.blocks.hc.hc_prefill.sigmoidTable;
    pub const steel = @import("mlx_steel_sources");
    pub const clampedSwiGLU = kit.blocks.mlp.activations.clampedSwiGLU;
    pub const fusedSwiGLU = kit.blocks.mlp.fused_activations.fusedSwiGLU;
    pub const slow_tests = @import("build_options").slow_tests;
};

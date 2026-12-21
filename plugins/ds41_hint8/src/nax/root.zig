//! The NAX kernels this plugin carries that mlx-serve's main does not: the gathered MoE GEMMs with the staged schedule,
//! the routed and prompt gathers and NVFP4's per-expert scales (`gather`), the 32-column GEMM of PF_IDX_PASS's head
//! weights (`narrow`), and MLX's fused NAX GEMM at the router's tile (`mlx_gemm`). They are mlx-serve #1256's code
//! (`sdk/blocks/moe/gather_qmm_nax.zig` and its kernels, the in-tree runner's `idx_wproj` and `gate_gemm` texts), copied
//! byte for byte from the place #1256 last served them, TurboNAX at 9cebeb874b840e738ee452892f11c416c8ed2e49
//! (`src/gather/`, `src/narrow/`, `src/mlx_gemm/`, `src/w8a8/mpp_tensor_ops.metal`; MIT, NOTICE). One edit each: the
//! consumer module `sdk` is src/nax/sdk.zig. Nothing here is fetched at build time.
//!
//! Main's own NAX kernels (the kit's `blocks.moe.gather_qmm_nax`, `blocks.linear.verify_qmm_nax`, `blocks.dit.w8a8`)
//! stay the kit's; these are only the paths main lacks. Their Metal names collide with main's gathers
//! (`msv_gqmm_affine`, ...), which mlx-serve keeps apart by the digest each kernel's name carries (`mlx/kernels.zig`
//! `textName`).

pub const gather = @import("gather/gather.zig");
pub const gather_i8 = @import("gather/gather_i8_mxfp4.zig");
pub const narrow = @import("narrow/narrow.zig");
pub const mlx_gemm = @import("mlx_gemm/mlx_gemm.zig");

// The gathers' correctness tests (each skips without NAX), named here because Zig runs only the root module's tests.

test "staged NAX gate/up: DeepSeek-V4.1's one-pass and 8192-row calls take the seg 128 schedule, narrower calls the staged one" {
    try gather.suite.testStagedGateUpSchedule();
}

test "segmented NAX sorted gather: a failed canary keeps an earlier op's latch and drops its own" {
    try gather.suite.testCanaryLatch();
}

test "segmented NAX sorted gather planner selects measured shape classes" {
    try gather.suite.testPlanner();
}

test "segmented NAX sorted gather matches MLX on ragged expert runs" {
    try gather.suite.testRaggedRuns();
}

test "segmented NAX sorted gather matches stock across Flash Next and quantization shapes" {
    try gather.suite.testMatchesStock();
}

test "segmented NAX sorted gather matches stock bit for bit on FP4 banks (MXFP4 MiMo shapes, NVFP4 Flash Next shapes)" {
    try gather.suite.testMatchesStockFp4();
}

test "segmented NAX sorted gather row map and paired SwiGLU match composed projections" {
    try gather.suite.testRowMapAndPaired();
}

test "segmented NAX sorted gather: a gate/up bank fused along its rows gives the paired kernel's bits" {
    try gather.suite.testFusedGateUpBank();
}

test "segmented NAX paired SwiGLU with per-expert scales matches the split path (NVFP4 GLM-5.3 Pro and Flash Next shapes, MXFP4)" {
    try gather.suite.testPairedExpertScales();
}

test "segmented NAX gathers on every fp4 code: all 16 e2m1 codes, every e4m3 / e8m0 scale code (NaNs, subnormals, 2^-127..2^127), NaN rows, the clamp on NaN" {
    try gather.suite.testEveryFp4Code();
}

test "segmented NAX paired SwiGLU refuses scales it cannot bind" {
    try gather.suite.testPairedRefusesScales();
}

test "segmented NAX sorted gather: weighted paired SwiGLU matches unweighted times row_wt bit for bit" {
    try gather.suite.testWeightedPaired();
}

test "staged NAX sorted gather is the seg/db kernels' words at DeepSeek-V4.1's routed experts (NVFP4 and MXFP4, every staged tile, odd prompt rows)" {
    try gather.suite.testStagedMatchesSegDb();
}

test "staged NAX sorted gather: tiles cut taller than the kernel's tile (a planted plan mismatch) lose rows and differ" {
    try gather.suite.testStagedPlantedMismatch();
}

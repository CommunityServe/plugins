# ds41_hint8 switches

Rendered from src/ds41/levers.zig (its test holds each block to the table); copied from mlx-serve's
src/plugins/deepseek_v41/README.md by scripts/sync_ds41.py, the levers renamed `DS41_HINT8_<NAME>`.

<!-- levers:lossy -->
| Switch | Under lossless | Under lossy | What it does |
|---|---|---|---|
| ATTN_F16 | `0` | the switch's own default | f16 attention core: under precision=lossy on without NAX, off on NAX; off under lossless |
| PF_INT8 | `0` | `5` | A resident wide pass's trunk projections on int8 (3: wq_b, wo_b; 4: also the shared expert and wq_a+wkv, both on w8a8's rotated int8 GEMM; 5: level 4's sites on conforming HINT8-RF, TurboNAX) |
| typical acceptance (the engine's DSpark rule) | exact | typical at delta 0.3, eps 0.09 (`levers.lossy_typical`), unless `--mtp-typical`, `--mtp-tokenv3` or a model `mtp_acceptance` sets it | a sampled request's drafts kept iff p > min(eps, delta e^-H) |
<!-- /levers:lossy -->

<!-- levers:stacks -->
| Stack switch (`=0` turns it off) | Switches it sets to their `=0` path |
|---|---|
| `DS41_HINT8_STACK_PREFILL` | PROMPT_ASYNC_EVAL, PF_CED_HC, PF_ROPE_PAIRS, PF_RMS_ROWS, CED_LAZY, HC_EXPAND_NORM, PF_MOE_EPI, PF_GU_SEG, PF_KV_ROWS, PF_COMP_PASS, PF_CED_COMP, PF_DOWN_TOKORD, PF_DOWN_BK32, PF_FP4_GEMM, WOA_JOIN, PF_ROUTE_PACK, PF_ROUTER_BF16, PF_ENGRAM_PASS, MOE_TAIL, MOE_PAIR_FP4, PF_HC_V2, PF_IDX_NAX, PF_COMP_BF16, PF_IDX_PASS, FUSE_MXFP8_QMM, PF_INT8 |
| `DS41_HINT8_STACK_ATTENTION` | FLASH_TRIM, FLASH_ATTN, ATTN_F16 |
| `DS41_HINT8_STACK_DECODE` | IN_PROJ_MIXR, FFN_IN_SINK, FFN_IN_R5_COLS1, FUSE_WQB_RING, FP4_DEC_WORD, FP4_UP_SPLIT, FP8_FOLD, MOE_DOWN_ORDER, FUSE_DOWN_SCALE, MOE_FP4_NAX, ENGRAM_GPU_IDS, ENGRAM_KV_SLOTS, FP4_READS, ATTN_DEC, WOA_PLAIN, HEAD8 |
| `DS41_HINT8_STACK_SPEC` | SPEC_ENGRAM_AHEAD, DRAFT_POS_ONCE, DRAFT_FUSED, DRAFT_SAMPLE, DRAFT_QKV, SPEC_SYNC, DRAFT_VOCAB, DRAFT_VOCAB_PROMPT |
| `DS41_HINT8_STACK_MEMORY` | PF_KEEP_WIDE, ENGRAM_KV_CACHE, PF_PASS_SIZE, PF_PASS_CEIL |
<!-- /levers:stacks -->

<!-- levers:counts -->
Under `precision=lossless` (the default) the plugin has 56 default-on switches: 32 EXACT, 17 REORDER, 6 DRAFT-ONLY and `HEAD8`, the 8-bit LM head, the one accepted requantization (REQUANT). `precision=lossy` adds the LOSSY picks below. `src/plugins/deepseek_v41/levers.zig` holds every switch; this block and the tables marked `levers:` are rendered from it.
<!-- /levers:counts -->

<!-- levers:classes -->
| Class | Plugin switches (default-on) | Engine variables |
|---|---|---|
| EXACT | 32 | 0 |
| REORDER | 17 | `MLX_SERVE_DSV4_DSPARK` (the verify's multi-row kernels, by reasoning) |
| DRAFT-ONLY | 6 | `MLX_SERVE_DSPARK_POLICY2` (picks verify widths); `MLX_SERVE_DSPARK_POLICY2_MODELED` (picks verify widths) |
| TF32 | 0 | `MLX_ENABLE_TF32` (MLX's TF32 matmuls; on M5 at the defaults only the drafter's P·V) |
| REQUANT | 1 | 0 |
<!-- /levers:classes -->

<!-- levers:switches -->
| Switch | What it does | Class | Evidence |
|---|---|---|---|
| PROMPT_ASYNC_EVAL | Commits the last wide prompt layer without a wait | EXACT | test (word for word) |
| PF_CED_HC | CED compressor hc pre-norm once over the pass | EXACT | test (word for word) |
| PF_ROPE_PAIRS | Query-tail rope computes each angle once per pair | EXACT | test (word for word) |
| PF_RMS_ROWS | Query-latent rms reads its rows in place | EXACT | test (word for word) |
| CED_LAZY | Runs a CED replay once, for its first reader | EXACT | test (word for word) |
| IN_PROJ_MIXR | Verify in_proj hc mixes as one threadgroup per (mix, row) | EXACT | test (word for word; M3 or later) |
| HC_EXPAND_NORM | FFN-side hc expand and norm in one launch | REORDER | A/B text (its test allows 1% relative error, not counted as a bound) |
| PF_MOE_EPI | Counting-sort route pack in place of two argsorts | EXACT | test |
| PF_GU_SEG | 128 x 128 paired gate/up where the planner picks it | EXACT | test (word for word, to 8,192 rows, NVFP4 with per-expert scales; NAX) |
| PF_KV_ROWS | Window kv rows on one simdgroup per row | EXACT | test (word for word) |
| PF_COMP_PASS | Compressor pooling once over the pass, each span's index-key linear on its own groups | EXACT | test (word for word) |
| PF_CED_COMP | The CED compressor at the split layer: each span's projection as before, then its norm, index keys and rope over the pass in one compressPass | EXACT | test (word for word) |
| PF_DOWN_TOKORD | Staged down writes rows in token order | EXACT | test |
| PF_DOWN_BK32 | Staged down on the 64 x 64 tile, 32 deep a step, at 96 routed rows an expert and more | EXACT | test (word for word) |
| PF_FP4_GEMM | Staged matrix-unit gather for routed gate/up and down | EXACT | test |
| WOA_JOIN | Joins the spans' wo_a rows in one copy | EXACT | commit |
| PF_ROUTE_PACK | Router top-6 on a simdgroup per row; one-threadgroup scan | EXACT | test |
| PF_ROUTER_BF16 | Router logits on a bf16 MMA, only where MLX runs one sum (1,707 rows and more) | EXACT | test |
| PF_KEEP_WIDE | Prompt buffers from the MLX patch's reserve | EXACT (memory) | test |
| PF_ENGRAM_PASS | Engram wkv once per 16 spans | EXACT | test |
| MOE_TAIL | MoE combine and hc expand in one launch | EXACT | test |
| FLASH_TRIM | FLASH_ATTN with a raw-score block max and 8-byte stores | EXACT (to FLASH_ATTN) | test |
| FFN_IN_SINK | ffn_in mix tail in its own launch | EXACT | test (word for word) |
| SPEC_ENGRAM_AHEAD | Queues the next verify's Engram kv behind the draft | EXACT | test |
| FFN_IN_R5_COLS1 | 5-row ffn_in launch 1 with one column per simdgroup | EXACT | test (word for word) |
| DRAFT_POS_ONCE | Makes draft ring slots and positions once | EXACT | commit |
| FUSE_WQB_RING | The wq_b launch writes the window ring | EXACT | contract |
| ENGRAM_KV_CACHE | GPU cache of Engram slot partials, at most 4 GB | EXACT (to ENGRAM_KV_SLOTS) | test |
| FP4_DEC_WORD | Decodes e2m1 codes a word at a time | EXACT | test |
| FP4_UP_SPLIT | Shared gate and up rows on separate simdgroups | EXACT | test |
| FP8_FOLD | Folds 2^8 into the e8m0 scale in mxfp8 reads | EXACT (declines on rare codes) | test (word for word on finite codes), load scan |
| MOE_DOWN_ORDER | Verify down launch in column-block order | EXACT | test (bit for bit, R = 2 to 6) |
| FUSE_DOWN_SCALE | NVFP4 down scale inside the gate/up launch | EXACT | test (word for word) |
| CED | The chunked prompt path: the decoder layers run again over a chunk's last window rows only | REORDER (row count) | commit (its fixture test is bit for bit only at 16-row chunks) |
| MOE_FP4_NAX | Fused fp4 MoE decode kernels on the matrix units | REORDER (bounded) | test (within 1.25x of the `=0` path's rel-rms against f32, + 1e-4) |
| MOE_PAIR_FP4 | fp4 prompt gate/up (NVFP4 and MXFP4), the scales (NVFP4) and activation in one launch | REORDER (bounded) | test |
| PF_HC_V2 | Wide-layer hc in three passes, not five | REORDER (bounded) | test |
| PF_PASS_SIZE | Near-equal memory-sized prompt passes | REORDER (partition) | commit |
| PF_PASS_CEIL | A memory-sized prompt pass's working set capped at the bytes of the knee measured on the M5 Ultra 512 GiB (the bill of 39,680 rows; a narrower memory-sized pass is kept) | REORDER (partition) | test (the plan) and A/B text (the view at 1M +3.27%, 512K +0.84%; NVFP4 already plans under it) |
| PF_IDX_NAX | Indexer scores on the matrix units | REORDER (bounded) | test (within 2·γ(34) of `idx_tile`, the same top-half picks except near-ties; NAX) |
| PF_COMP_BF16 | Compressor projection on a bf16 MMA, K blocks summed apart | REORDER | test |
| PF_IDX_PASS | Indexer queries and head weights once over the pass, the head weights on a shape-cut kernel (16 partial sums) | REORDER | test (head weights no farther from float64 than MLX's GEMM per span; +0.8 GB peak, billed) |
| FLASH_ATTN | Every prompt-attention call on one flash kernel where it fits | REORDER | test |
| ENGRAM_GPU_IDS | Engram ids hashed on the GPU; fused wkv | REORDER (bounded) | test |
| ENGRAM_KV_SLOTS | Slot-blocked Engram wkv | REORDER | test |
| FP4_READS | Bit-placement fp4 reads; each 16-group summed apart | REORDER (bounded; declines on rare codes) | test (within 1.25x of the `=0` path's rel-rms against f32, + 1e-4) |
| ATTN_DEC | Decode attention on a shape-cut tile kernel | REORDER | test |
| WOA_PLAIN | Splits merged once; wo_a as a plain grouped GEMV | REORDER | test |
| FUSE_MXFP8_QMM | Prompt mxfp8 linears on MLX's quantized matmul | REORDER (bounded) | test (within 1.25x of the `=0` path's rel-rms against f32, + 1e-4) |
| DRAFT_FUSED | DSpark stages on the fused decode kernels | DRAFT-ONLY | test (within 1% relative rms of the op chain) |
| DRAFT_SAMPLE | Sampled drafts from q, kept at min(1, p / q) | DRAFT-ONLY | test (engine: `spec/dspark.zig`, "dspark sampled verdict") |
| DRAFT_QKV | Fuses a stage's wq_a and wkv at load | DRAFT-ONLY | test (within 1e-3 relative rms, no farther from the op chain) |
| SPEC_SYNC | Greedy accept on the GPU; next draft queued behind the verify | DRAFT-ONLY | A/B text (its test needs a pack) |
| DRAFT_VOCAB | Greedy drafts score only the pack's `draft-vocab.txt` ids (default: the pack's file, which the converter writes) | DRAFT-ONLY | test (and `deepseek_v4/served_test.zig`) |
| DRAFT_VOCAB_PROMPT | A request's prompt ids join the draft vocabulary | DRAFT-ONLY | test (`deepseek_v4/served_test.zig`) |
| HEAD8 | LM head requantized to 8-bit g64 | Requantized (KLD within one standard error) | KLD measurement |
<!-- /levers:switches -->

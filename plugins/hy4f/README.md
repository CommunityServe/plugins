# hy4f

Serves Tencent Hy4-flash and Hy4.1 Flash text packs (`model_type` `hy_v4_flash`). Hy4.1 Flash uses
[affine weights and INT8 SSD Engram](#hy41-flash-pack-layout) and runs with hy4f alone.

A Hy4-flash EXL3 pack
(OpensourceWTF/Hy4-flash-exl3, codebook mcg, or turboderp/Hy4-flash-exl3 sc_2.00bpw repacked, codebook mul1) runs its
projections and routed experts through the turboexl3_hy4f quant plugin, which must be installed beside it. The pack's
codebook (`quantization_config.codebook`) is read at the parse; the fused finishes decode with it. An exllamav3 pack
that names another codebook, or none, is refused.

    scripts/build.sh hy4f                               # from the repo root: the MLX-free tests, then ReleaseFast
    zig build gpu-test -Dmlx-lib=<dir>                  # in the plugin's folder, against the server's MLX (libmlx, libmlxc)
    zig build check                                     # the dylib and every GPU test analysed, nothing run

The multi-row NAX kernels need an M5-class GPU and TF32. Other devices use MLX operations for those
steps. The one-row BF16 attention kernel and the DFly2.1 depth control do not require NAX. Only the M5 Max
was tested for Hy4.1.

## Requirements

- mlx-serve 26.11.3 or later, with the native drafter hook (`SpecHooks.native_drafter`, a native round on the engine's
  cache that the host settles after the round, `Forward.settles_round`, and `NativeDrafter.every_round`; on a host
  without the settle the drafter stays off), and `LoadCtx.stream_kind` (the kind of the stream the load runs on; a host
  without it is refused by name). The plugin's bill is the stock engine's (`abi.Bill`): per-token KV, separate
  pooled state, the slot's sliding rings, and one prompt forward's working set. The resident bytes come from a
  walk of the pack's safetensors headers in the plugin (`src/bill_kit.zig`).
- Converted Hy4.1 packs use the host’s KV cache setting. The 16-bit choice is dense
  (`--kv-quant off`, BF16 on the tested pack). The 8-bit and 4-bit choices use
  `--kv-quant 8` and `--kv-quant 4` respectively. Both use affine groups of 64.
  Changing KV precision requires no weight conversion. Keep the original Hy4-flash on dense FP32.
  The separate symmetric 8-bit mode is outside the tested configurations.
- The Hy4-flash EXL3 numbers and digests used a 3,584-row prompt chunk. The engine picks its own chunk; pass
  `--prefill-chunk 3584` to keep the published chunk boundaries, and so the published text.
- turboexl3 (davidtai/turboexl3) at the line build.zig.zon names; turboexl3_hy4f pins the same line.

## What it runs

- The 4-stream hyper-connections, gated MLA with one learned sink per head on a latent KV cache, the compressed indexer
  past 2048 keys, the 512-key sliding layers, the latent 512-expert MoE and the Engram memories (read from the pack's
  tables on the SSD through a 256 MiB LRU).
- Hy4.1 Flash uses native MLX affine projections, 4-bit routed experts and rowwise INT8 Engram.
  Single-token decode can prepare the next layer while the GPU executes the current one. At most two
  layers are in flight. Decode, verification and tiled prompt attention read BF16 `kv_b` weights directly.
  The Engram kernels decode signed SSD rows before the same projection and stream update used for EXL3.
- The original Hy4-flash DFly2 drafter, where the pack carries one (`dfly.safetensors`), as the engine's native drafter: rounds of
  5 drafts, for greedy requests (`step`, the drafter's argmax accept) and sampled ones (`verify` and `finish`: the
  engine accepts the drafts, point masses, under the request's sampling). A pack without one runs the engine's PLD.
- Experimental DFly2.1 fuses the first three query rows and proposes up to seven tokens starting at the anchor.
  Each slot applies a rank-128 logit correction using the preceding token. Confidence can shorten the verified prefix.
  The native verifier checks the target logits and rolls back rejected rows.
- One configuration, `config.Options.served`: the fused paths for the prompt and decode (hyper-connections, sparse
  attention and its kernels, the indexer's kernels and kept group keys, kv_b as stored, the fused EXL3 finishes with
  pg2, the fp16 router, the Engram's kernels and read-ahead, the drafter's kernels). The options below change it.
  Each fused path is proved against the composed MLX op chain it replaces, in the GPU tests: bit for bit where the path
  keeps the words, within the float64 reference's bar where it reorders a sum.

## Hy4.1 Flash pack layout

Use a converted MLX text pack with `dfly_mtp_fusion: "fuse012"` and a `quantization` object containing
`mode: "affine"`, `bits: 4` and `group_size: 64`. Stack the gate, up and down matrices separately by expert.
A packed weight is U32 with matching `.scales` and `.biases` per group. Individual dense projections and the
embedding can use 4 or 8 bits. Direct GGUF loading and the original Tencent FP8 layout are unsupported.

Set `hy4f_engram_codec: "hy4f_rowwise_i8"` and `engram_fp8_embedding: false` in the root and text config,
respectively. Beside the shards, `ngram_embedding.safetensors` carries metadata `format=hy4f_rowwise_i8`,
`version=1`, `row_dim=96`. Each layer's `engram_layer.multi_head_embedding.embedding.i8_rows` is a U8
matrix with 98 bytes per row. A little-endian FP16 scale precedes 96 signed bytes. The reader verifies
`head_offsets`, `head_vocab_sizes` and `layer_multipliers` against the token map. If tokens were added later,
set `hy4f_engram_hash_vocab_size` to the original hash vocabulary size (92,620 on the tested pack).

For serial text, set `hy4f_target_only: true`. To enable DFly2.1, omit that flag, supply the matching BF16
`model.dfly_layers.*` tensors in `dfly.safetensors` beside the shards, and enable native MTP in the host.
Setting `hy4f_draft_profile` to `adaptive-int8` in the root config enables the BF16 fast head,
batched readout, 8-bit in-memory draft projections and adaptive verification of up to seven proposals.
Explicit HY4F environment settings take precedence. Use `--no-mtp` for serial decoding.
This text plugin ignores an optional `vision.safetensors` sidecar and does not accept image input.

## Hy4.1 KV memory

The server owns the cache and returns the active precision on each forward. Indexed attention and
DFly2.1 read selected latent rows from the affine buffers for sparse decode. Prefill and short views
can use the host’s dense view. The per-token index vectors follow the selected precision.
Pooled group keys and attention accumulation stay FP32. Quantization may change the generated text.

| KV setting | Indexed rows per token, including scales and biases | Pooled state per token | Total per token |
| --- | ---: | ---: | ---: |
| 16-bit BF16 | 16,896 B | 1,536 B | 18,432 B |
| 8-bit affine | 8,976 B | 1,536 B | 10,512 B |
| 4-bit affine | 4,752 B | 1,536 B | 6,288 B |

These rates apply to the tested 12 indexed layers. Sliding rings, allocation rounding, prefix copies
and temporary workspace add memory. The host scales the dense KV rate once and accounts for the
pooled state separately. Its fixed ring reservation remains conservative at quantized settings.

## Hy4.1 measurements

Each setting ran the same 32,768-token inputs in a fresh server process on a 128 GB M5 Max
with MLX-Serve 27.1.1. This used the local build’s shared text path, the BF16-derived fine-tune,
the adaptive-int8 draft profile, a 33,280-token context and a 1,536-token prefill chunk.
Rates pool Python and TypeScript by decode time and exclude the first token. Two more passes
per coding task give the repeat rate. Prefix reuse, shader compilation and concurrent build activity
can affect timings. Peak active memory is sampled across the run, including prefix reuse.

| Setting | Serial coding tok/s | DFly coding tok/s | DFly repeat tok/s | Accepted / checked | Peak active GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16-bit BF16 | 30.0 | 74.7 | 74.7 | 264/308 | 97.30 |
| 8-bit affine | 29.6 | 70.2 | 71.7 | 261/315 | 96.63 |
| 4-bit affine | 29.0 | 74.6 | 75.3 | 250/279 | 96.18 |

All three settings passed 80 coding assertions and four structured-answer checks each.
All 12 greedy responses at 8 bits matched the previous BF16 baseline. At 4 bits, both languages
produced different source text from BF16. Serial and DFly also chose different local names in Python.
These short tasks do not establish quality on arbitrary code or at longer contexts.

## Options

Each option is an environment variable of the server's process, read at load. A value that the table does not list
refuses the load and names the option, unless the table says otherwise. An option that changes the output prints a
line at load.

With no option set, the forward follows exllamav3's on the pack's weights with rounding differences: each EXL3
linear's input is rounded to bf16 (exllamav3 uses fp16), some f32 products use TF32, and some fused paths add in
another order.

| Option | Default | Values | What it does |
|---|---|---|---|
| `HY4F_PF_RESIDENT_WHAT` | unset or empty: on with 96 GiB of physical RAM or more (`hw.memsize`), off below | `1` on, `0` off | Exact. Every layer's `linear_gate` and `o_proj` W_hat is decoded once at load and kept in this plugin's turboexl3 resident table, so the prompt pass does not decode it again for each chunk. The same output bits. It costs 7.25 GB on turboderp's sc_2.00bpw, billed in the resident bytes. Off on a pack without an EXL3 codebook. Its load line starts `hy4f: resident W_hat engaged`. |
| `HY4F_PF_KVB_HALF` | unset, empty or `0`: off | `1` | Lossy. At prompt rows, kv_b's absorb and un-absorb (the tile kernel) take fp16 operands in place of TF32-rounded f32, with f32 sums (`Hy4fPfFlag`). Needs the tile kernel (on by default). |
| `HY4F_LOSSY_TYPICAL` | unset: off (the exact greedy accept) | a number above 0, for example `0.2` | Lossy. A greedy request's draft round also keeps a draft that its verify row's argmax disagrees with, when the draft's probability there is above min(1, delta x exp(-H)). p and H come from the row's softmax at temperature 1 with the suppress mask applied (mlx-serve's `--mtp-typical` rule). The bonus token stays the argmax. Sampled requests keep the exact rule. With no drafter it changes nothing and logs a warning. |
| `HY4F_FAST_HEAD` | on for `adaptive-int8`, otherwise off | `0` off, `1` on | Experimental. Use the Metal vocabulary projection at one to eight rows on BF16 activations. Checks that every head weight is exactly representable in BF16 and budgets a BF16 copy. Accumulation and logits are F32. Reduction order can change the logits. Other values leave it off. |
| `HY4F_BF16_KVB` | unset: on for affine Hy4.1 packs | `0` off, `1` on | Decode, verification and tiled prompt kernels read the BF16 halves of the latent-attention weight `kv_b` as stored, with F32 accumulation. Verification uses the existing NAX kernel where it serves the shape. Other values turn it off. |
| `HY4F_DFLY_BATCH_HEAD` | on for `adaptive-int8`, otherwise off | `0` off, `1` on | Experimental. DFly2.1 projects the base logits together and applies corrections in proposal order. It runs only the causal query rows needed for the requested depth. Other values leave it off. |
| `HY4F_DFLY_DEPTH` | checkpoint proposal count | an integer from 1 through the checkpoint proposal count | Experimental. Caps the proposals the engine asks for in a round. The checkpoint geometry and target acceptance rule still apply. |
| `HY4F_ENGRAM_WARM` | unset: on | `0` off; any other value keeps it on | The Engram store's keep-warm read (`src/engram/store.zig`): while forwards run, one table row is read into the store's own buffer whenever no read has ended for 20 ms, so the SSD does not idle between a decode's rounds. It moves no value that the forward reads. `0` is for a diagnosis. |
| `HY4F_DUMP` | unset: off | a folder | A diagnosis: writes the first forward's hidden states and logits for the layers `HY4F_DUMP_LAYERS` names to the folder, to compare two builds byte for byte. Unset, it costs one check a forward. |
| `HY4F_DUMP_EVERY` | unset: off | `1` | With `HY4F_DUMP`: every forward writes, each in its own folder. |
| `HY4F_DUMP_AT` | unset | a forward start position | Restrict `HY4F_DUMP` to this position. Set `HY4F_DUMP_EVERY=1` to select a nonzero position. |
| `HY4F_DUMP_LAYERS` | `0,1,2,5,11,21,31,41` | a comma list of layer numbers | With `HY4F_DUMP`: the layers written. |

The quant plugin turboexl3_hy4f has its own options; its README gives them in full:

| Option | Default | What it does |
|---|---|---|
| `TURBOEXL3_HY4F_PF_INT8` | unset, empty or `0`: off (exact) | Lossy. `1`: the routed experts' prompt GEMMs on int8, a scale for each 128-wide activation block. `2`: one scale for each row. |
| `TURBOEXL3_HY4F_PF_T1S` | `2` | The routed prompt GEMMs read MUL1 byte sums from their subnormal pair sums (`1` or `2`, the same bytes). `0` turns it off, for a diagnosis. |
| `TURBOEXL3_HY4F_DEC_T1S` | `1` | The routed MUL1 decode reads the byte sums as subnormal halves (the same bytes). `0` turns it off, for a diagnosis. |

The fast prefill profile (lossy, opt-in) sets `TURBOEXL3_HY4F_PF_INT8=1 HY4F_PF_KVB_HALF=1 HY4F_LOSSY_TYPICAL=0.2`.

## Tests

- `zig build mlx-free-test` (plugin.json's `test_step`): the parse, the cache layout, the bill and the header walk, the
  float64 reference's own checks and the Engram, indexer and kv_b host logic.
- `zig build gpu-test -Dmlx-lib=<dir>`: the forward against the float64 reference on the GPU, then each fused path
  against the composed chain with its planted-fault red checks, in several processes (TF32 off and on, the kept group
  keys on, the fused finishes on at load). `-Dgpu-filter=<text>` runs only the tests whose names hold the text.
- `zig build t3-test -Dmlx-lib=<dir>`: turboexl3's own suite over this plugin's SDK (`TURBOEXL3_GPU=1` runs its GPU
  tests).
- `HY4F_ENGRAM_FIXTURE=<file>` points the Engram decode tests (one host test, one GPU test) at a fixture file of
  exllamav3's CUDA decode. Unset, those two tests skip. It is a test variable, not a served option.

Tested on Apple M5 Max, 128 GB.

## Experimental draft precision

For converted Hy4.1 text packs on Metal with the fused DFly2.1 load, the server can quantize
proposal weights at load with MLX affine groups of 64. Both settings default to 0 (original weights)
unless the pack selects `adaptive-int8`, which uses 8 for the draft layers and 8 for the draft head
when the fast target head is enabled.
Each accepts 0, 4 or 8. These options leave the target and its acceptance rule unchanged.
Changes in proposed tokens can affect the length of a verified prefix and subsequent greedy output.

- `HY4F_DRAFT_BITS` covers each draft layer's Q/KV/gate, query, output and MLP projections.
  The original dense buffers for those projections are released after conversion. The bill allows
  for overlap at load. Fusion, kv_b, norms and logit correction keep their original precision.
- `HY4F_DRAFT_HEAD_BITS` creates a separate draft readout. It requires the fast target head and
  a compatible BF16 weight. The target continues to use the full vocabulary projection.

The greedy diagnostic line `hy4f-cost` gives mean microseconds per round spent proposing and checking.
The checking time includes plugin settlement. The line excludes the engine's work after the callback.

## DFly2.1 verification for the adaptive-int8 conversion

Greedy decoding starts with up to three proposals. Two consecutive rounds accepting at least two proposals
each allow up to seven when recent first-position acceptance is at least 80%. Below 48%, the cap drops
to two. The host budget, stop tokens and checkpoint geometry always constrain the round. Low cumulative
confidence can shorten the checked prefix to zero. The target still predicts the next token.

On the affine BF16 attention path the verifier computes each row’s kv_b projection in the same reduction
order as serial decode, in one Metal dispatch. Other rounding differences may still change the continuation.
The server reports the distribution of verified widths in `hy4f-adaptive`. Acceptance counts proposals
checked by the target. Sampled requests use the host’s sampling rule with a fixed maximum of seven,
without the greedy confidence policy. Disabling MTP gives serial decoding.

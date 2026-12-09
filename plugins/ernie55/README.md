# ernie55

ERNIE 5.5 Flash Preview (`model_type: ernie5_5_moe`) for mlx-serve, on the outside-plugin ABI.

Ported from the Apache-2.0 MLX reference in `Mihai-LeanZero/ERNIE-5.5-Flash-Preview-MLX-LeanZero`
(`ernie5_5_mlx/ernie5_5_moe.py`, itself a port of Baidu's vLLM-ERNIE plugin), validated layer by layer
against it on a toy checkpoint (max abs logit diff 1.3e-7) and step by step on its own cached run
(prompt chunks + decode, 1.2e-7).

## What it serves

- 43-layer trunk: 1 dense layer + 42 latent-MoE layers (512 routed experts, top-10, one shared expert).
- Hybrid attention from `compress_ratios`: HCA layers (128-token window + 128-token compressor pooling)
  and DSA layers (MLA + lightning indexer) every 7th layer.
- mHC hyper-connections around every attention and FFN, VHA head mix, sigmoid output gates,
  attention sinks, SiTU-GLU, multimax logits head.
- Pack tensors in MXFP4/MXFP8/BF16/F32, read through `mlx_quantized_matmul` and `mlx_gather_qmm`;
  the small per-head banks (`wo_a`, `embed_q`, `unembed_out`) are dequantized once at load.

## Decode state

The plugin owns its decode state (`Caps.owns_decode_state`): per layer it keeps the HCA sliding-window
keys, the compressor's pooled entries and unfinished window, and the DSA MLA latent/rope keys.
A prompt chunk fills the state, a decode step reads it, and the whole prompt is chunked internally
(1024 rows, shrinking with context) so a long prefill has a bounded graph. If the engine ever hands a
position the state is not at, the plugin replays the slot's history from 0 and recaptures it.

The DSA indexer is ported: past window + top-k (2176 tokens) each query reads only its indexer top-k
older keys plus its window. Decode always selects; prompt chunks switch to the gathered block form
past 16k context (below that the dense block is faster, since the attended width is not yet much
smaller than S), so a prompt between 2176 tokens and that threshold attends a superset of the
reference's set.

The two mHC steps and the MoE are traced into MLX-compiled closures (weights as inputs, so one
compiled function serves every layer): mHC for every input shape, the MoE for one-row steps,
keyed by weight layout. On the toy a decode step's graph fell from ~540 to ~245 ops.

## Speculative decode (DSpark MTP)

The pack's DSpark draft head (three decoder stages, a block forward over the draft context, the Markov
bias between slots) is served as a native drafter: each round drafts a block, verifies it through the
trunk, keeps the agreeing prefix and rewinds the state to it. A partially accepted round is truncated
in place (suffix cuts of the append-only state structures) instead of re-forwarding the accepted
prefix; a compressor window that completed inside the verify falls back to the re-forward.

The round is self-yielding: an accepted-per-round estimate, with a bar that rises with context, makes
the plugin decode plainly for a doubling stretch (8, 16, 32, 64 rounds) while drafts stop paying, and
resume drafting once one does. Measured on 9k prose: 5.5 tok/s before the yield, 13.4 after (12.3 plain).

## Prefix cache

A completed prompt pass is kept (bounded LRU, two entries, 512-32k tokens) with its state and draft
context, and a later request whose prompt extends it resumes after the shared prefix: the rows the
restored state already holds are verified lazily against the history as the prompt chunks arrive and
are dropped rather than re-forwarded. A template tail that is not stable across turns (the generation
prompt) is cut back to the agreed prefix. Measured on the 9k needle: a second turn went from 35 s of
prefill to 1.3 s (1.0 s on an exact repeat), with identical output.

## Speculative decode (PLD)

`Caps.spec_rollback`: a verify's rows run as one warm chunk, and the state before the round is
snapshotted (retained immutable arrays + counters) so the engine's re-forward of the accepted prefix
restores it exactly. Greedy output with PLD on equals PLD off; on echo-shaped text decode went
12.4 -> 15.5 tok/s (+25%). The engine currently keeps PLD off for module-owned state by policy
(`specInitWiring`); this checkout is patched locally to allow it for a rollback-capable module with
no MTP head, and to mark PLD's verify forward as provisional (`spec_verify`). Prose prompts can be
slower with PLD, since rejected drafts still cost a verify; the n-gram gate decides per request.

## Measured

On one M3 Ultra 512 GB, this pack (145 GB), greedy:

| Prompt | Prefill | Decode |
|---|---|---|
| 32 tokens | 67 tok/s | 13 tok/s plain, 29 with MTP |
| code echo, MTP | 151 tok/s | 16.5 tok/s |
| 9k tokens | 263 tok/s | 12.3 tok/s plain, 13.4 with MTP (yielding) |
| 36k tokens | 172 tok/s | 12.0 tok/s |

Decode used to replay the token history (3.4 tok/s at 32 tokens, quadratic after); the cache makes it
nearly flat with context.

## Batched slots

`Caps.slot_state` and `Caps.batches_decode`: each request gets its own slot (state, history, draft
context, counters) keyed by the engine's slot id, released when the request ends; several slots'
decode rows run through one trunk, so the weights are read once for the whole group. Only attention
is segmented per slot (over that slot's own state at its own position); every projection,
hyper-connection, MoE and the head run once over all rows. The attention's own projections are
split the same way: the matmuls over every lane's rows run once per tick (`Hca.latent` /
`Dsa.latent`), and only the position-dependent core (RoPE, cache, compressor, SDPA, indexer
selection) is per slot, with the output path reassembled across lanes around its inverse-RoPE
step. Three concurrent 120-token requests: 27.4 s serial -> 12.6 s batched (2.2x, 11.1 tok/s
each). With MTP on, the per-slot draft rounds serialize and the group gains nothing (10.8 s
sequential MTP vs 13.3 s concurrent), so batching pays in plain decode alone.

Batched prefill (`Caps.batches_prefill`, `ModelTable.forward_group`; added to the kit by
mlx-serve PR #1623, so this builds only against a kit that includes it): prompts that start together carry their one-chunk span through a single
trunk call, each slot keeping its own offset, masks and state. The plugin forwards plain rows
together (chunked like `run`) and falls back to the serial forward for a row that needs its own
bookkeeping (a pending snapshot, a prefix resume, a checkpointed prefix). Against a cold solo run,
5 of 6 grouped rows came back token-identical (the sixth a near-tie flip), and a 2400-token prompt
spanning several internal chunks matched exactly.

Grouped MTP rounds (`verify_group` + `finish_group`, `group_width` 8): the engine's round policy
drives the drafts (`every_round = false`), several slots' blocks are verified as one padded
batched trunk, and each slot keeps its own accepted prefix. Three concurrent 120-token requests:
10.6 s one at a time with MTP -> 7.1 s grouped (1.49x; 22-26 tok/s each). The engine times its
round ladder at load, which needs `--warmup-full`; without the ladder MTP stays off.

The plugin's rounds follow the engine's policy (`every_round = false`), which needs the round
ladder timed at load (`--warmup-full`). On this pack that timing runs past the 120 s warm-request
limit, so MTP stays off on a stock engine until the ladder fix of mlx-serve issue #1583 lands
(kept locally here).

Sampled requests draft too (`verify` + `finish`): the plugin draws its drafts from the Markov law
at the request's temperature (seeded by the engine) and returns that law per draft, so the
engine's accept is the exact Leviathan residual rather than point masses. The plugin commits the
kept rows. At a tiny temperature the sampled path is token-identical to the greedy one; on a
haiku prompt the law lifted acceptance from 3.80 to 4.33 kept drafts per round (36.9 -> 43.4
tok/s).

Not declared: `exact_concurrent` / `exact_resumed`. MLX's `quantized_matmul` and f32 matmul are not
bit-identical across row counts (kernel tiling changes the reduction order; the MoE's `gather_qmm`
is), so a greedy reply can flip on a near-tie token between solo and batched runs (and between a
resumed and a cold prefix). The batched trunk itself matches serial to ~2e-7 in the F32 toy parity.

## Not supported

- Draft trees, layer capture, vision.
- The DSpark draft head and `flashindexer` (the reference pack leaves them out too).

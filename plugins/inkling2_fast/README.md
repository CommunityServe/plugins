# inkling2_fast

Inkling 2 Mini (`inkling2_loop`) on the tuned runner of mlx-serve PR 1401, with PR 1396's long-context decode read,
as an outside plugin. mlx-serve keeps its own `inkling2` as main has it; this plugin carries all the Inkling 2 speed
work that left mlx-serve's core.

## What it serves

Every pack mlx-serve's in-tree `inkling2` serves (`model_type` `inkling2_loop`: the MLX packs, e.g.
`ddalcu/Inkling-2-Mini-MLX-8bit` with its DFlash2 drafter). Installing the plugin is the opt-in: it claims those packs
one rank above the in-tree runner's claim by type (`.by_marker` on the same `model_type`, `config.zig`), so it serves
all of them while it is installed and enabled, and the in-tree runner serves them again when it is not. It declines a
HINT8 pack (a top-level `hint8_quant` object in config.json): that pack is `inkling2_hint8`'s. Its default
text may differ from mlx-serve's in-tree runner: the order-class reads below are on.

The runner is a copy (`src/ink2/`, from the commit in `src/ink2/INKLING2_COMMIT`), made by
`scripts/sync-inkling2.sh <mlx-serve checkout> <rev>`; `--check` says whether a newer commit changes anything it
copies. Every edit to the copy is in `scripts/sync_inkling2.py`.

| Path | Class | Default | Switch |
|---|---|---|---|
| #1330's prompt paths (row norm, strided prep, async eval points, row-mapped gate_up with its SwiGLU epilogue), the DFlash2 fused draft launches, the first launches replayed at load | exact (bit for bit, NAX only) | on | `INKLING2_FAST_PIPELINES_AT_LOAD` (`0`: no replay) |
| The tensor-unit prompt read (`relnax`) | order | on | `INKLING2_FAST_RELNAX` |
| The tiled message gates (`gate_mm`) | order (more precise than the TF32 matmuls) | on | `INKLING2_FAST_GATE_MM` |
| The prompt's last chunk, backoff rows and last token as one forward | order | off (it flipped the text and lowered decode, 216.6 to 204.7 tok/s) | `INKLING2_FAST_PROMPT_TAIL` |
| The one-row global read from 131,072 keys (`relread`), one row's gate down projections in the step kernels (#1396) | order | on | none |
| PF_INT8: the trunk's projections (1), and the routed experts (2), on int8 | lossy | 0 | `MLX_SERVE_INKLING2_PF_INT8` (environment) |
| TRUNK_Q8: the dense trunk at 8-bit affine from load | lossy | off | `INKLING2_FAST_TRUNK_Q8` |
| MARKOV_Q8: the bundled drafter's Markov fold as int8 | lossy, drafts only | off | `INKLING2_FAST_MARKOV_Q8` |

"Order class" means the same math in another order: greedy text can differ from mlx-serve's in-tree runner. The
prompt paths and the order-class prompt reads run on M5-class Macs (NAX) only; elsewhere the runner takes its exact
path. `INKLING2_FAST_FUSED` and `INKLING2_FAST_TREE` are the runner's own kill switches (on). The switches are this
plugin's options (the app's Models > Plugins page). `MLX_SERVE_INKLING2_PF_INT8` keeps its mlx-serve name, so it is
set in the server's environment (an `MLX_` name cannot be an option); a value that is not 0, 1 or 2 is refused by
name. The int8 copies are billed (PF_INT8=1 0.70 GB, PF_INT8=2 26.18 GB more at the release's shapes); a load that
cannot fit them serves without them (mlx-serve declines them by name, `"accel":false`).

## Build and test

Needs an mlx-serve with the Inkling 2 hooks (branch `inkling2/core-hooks`): build against a kit staged from it
(`zig build kit` in the checkout) until a kit release carries them. TurboNAX is pinned by URL and hash (branch
`inkling2-accel`, commit 6fc68c32); `-Dturbonax=<TurboNAX checkout>` builds against a local checkout.

    MLX_SERVE_KIT=<staged kit> scripts/build.sh inkling2_fast
    scripts/install.sh inkling2_fast --home ~/tmp/h

- `zig build test` / `mlx-free-test`: the claim, the parse's prompt tail, the switches and their refusals, the bill at
  the release's shapes (mlx-serve's PF_INT8 bill to the byte), the format shim.
- `zig build gpu-test -Dmlx-lib=<dir>` on an M5: the copied runner's tests and its kernel contract under the kit's
  gates (`gpu-ink2:`), the int8 paths' GPU tests (`gpu-i8:`), and the accelerator shim's.

## Measured

Not yet measured as this plugin. The numbers this code gave inside mlx-serve, on a Mac Studio M5 Ultra (512 GB), the
8-bit pack with its DFlash2 drafter, the standard cell (three coding prompts of 21.8K to 23.1K tokens, 1,024 output
tokens), mean of 3, greedy:

| Build | Prefill tok/s | Decode tok/s |
|---|---|---|
| mlx-serve main `db773c8f0` | 6,689.8 | 194.68 |
| #1401 at `470c36872`, exact paths only | 7,303.8 | 195.64 |
| #1401 at `d163e053f` with `relnax` and `gate_mm` on | 14.6% over main | |
| PF_INT8=2 (against the defaults of `e84703834`) | 7,626.2 → 9,522.7 | 216.64 → 215.07 |

#1396's decode read: up to 8.7% decode at 256K (its own A/B). Each order-class or lossy arm changes the text, so
decode follows each run's own text. Not measured: this plugin as a dylib against #1401's in-core build, any Mac but
the M5 Ultra, TRUNK_Q8 and MARKOV_Q8.

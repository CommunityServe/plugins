# hy4f

Serves Tencent Hy4-flash (`model_type` `hy_v4_flash`) as a text model. The forward is this plugin's. An EXL3 pack
(OpensourceWTF/Hy4-flash-exl3, codebook mcg, or turboderp/Hy4-flash-exl3 sc_2.00bpw repacked, codebook mul1) runs its
projections and routed experts through the turboexl3_hy4f quant plugin, which must be installed beside it. The pack's
codebook (`quantization_config.codebook`) is read at the parse; the fused finishes decode with it. An exllamav3 pack
that names another codebook, or none, is refused.

    scripts/build.sh hy4f                               # from the repo root: the MLX-free tests, then ReleaseFast
    zig build gpu-test -Dmlx-lib=<dir>                  # in the plugin's folder, against the server's MLX (libmlx, libmlxc)
    zig build check                                     # the dylib and every GPU test analysed, nothing run

Apple GPUs with the tensor units (M5 class) run the fast paths. Elsewhere, and with `MLX_ENABLE_TF32=0`, those paths
decline and the composed MLX ops run.

## Requirements

- mlx-serve 26.11.3 or later, with the native drafter hook (`SpecHooks.native_drafter`, a native round on the engine's
  cache that the host settles after the round, `Forward.settles_round`, and `NativeDrafter.every_round`; on a host
  without the settle the drafter stays off), and `LoadCtx.stream_kind` (the kind of the stream the load runs on; a host
  without it is refused by name). The plugin's bill is the stock engine's (`abi.Bill`): per-token KV with the
  kept group keys' share, the slot's sliding rings, and one prompt forward's working set. The resident bytes come from a
  walk of the pack's safetensors headers in the plugin (`src/bill_kit.zig`).
- hy4f's KV rows are f32 at every `--kv-quant`: serve it without `--kv-quant`, which would bill the rows below what the
  forward holds.
- The published numbers and digests ran at a 3,584-row prompt chunk. hy4f cuts its own prompt passes at that width
  (`ModelTable.passes`, mlx-serve with #1438) wherever one pass fits the engine's prompt share at the served context,
  narrower in 512-row steps where it does not; a narrower `--prefill-chunk` is kept.
- turboexl3 (davidtai/turboexl3) at the line build.zig.zon names; turboexl3_hy4f pins the same line.

## What it runs

- The 4-stream hyper-connections, gated MLA with one learned sink per head on a latent KV cache, the compressed indexer
  past 2048 keys, the 512-key sliding layers, the latent 512-expert MoE and the Engram memories (read from the pack's
  tables on the SSD through a 256 MiB LRU).
- The pack's DFly2 drafter, where the pack carries one (`dfly.safetensors`), as the engine's native drafter: rounds of
  5 drafts, for greedy requests (`step`, the drafter's argmax accept) and sampled ones (`verify` and `finish`: the
  engine accepts the drafts, point masses, under the request's sampling). A pack without one runs the engine's PLD.
- One configuration, `config.Options.served`: the fused paths for the prompt and decode (hyper-connections, sparse
  attention and its kernels, the indexer's kernels and kept group keys, kv_b as stored, the fused EXL3 finishes with
  pg2, the fp16 router, the Engram's kernels and read-ahead, the drafter's kernels). The options below change it.
  Each fused path is proved against the composed MLX op chain it replaces, in the GPU tests: bit for bit where the path
  keeps the words, within the float64 reference's bar where it reorders a sum.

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
| `HY4F_ENGRAM_WARM` | unset: on | `0` off; any other value keeps it on | The Engram store's keep-warm read (`src/engram/store.zig`): while forwards run, one table row is read into the store's own buffer whenever no read has ended for 20 ms, so the SSD does not idle between a decode's rounds. It moves no value that the forward reads. `0` is for a diagnosis. |
| `HY4F_DUMP` | unset: off | a folder | A diagnosis: writes the first forward's hidden states and logits for the layers `HY4F_DUMP_LAYERS` names to the folder, to compare two builds byte for byte. Unset, it costs one check a forward. |
| `HY4F_DUMP_EVERY` | unset: off | `1` | With `HY4F_DUMP`: every forward writes, each in its own folder. |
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

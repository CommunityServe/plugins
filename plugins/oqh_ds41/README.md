# oqh_ds41

Resident oQh trellis v2 support for DeepSeek-V4.1-Flash packs on mlx-serve's built-in `deepseek_v41` model (e.g.
Jundot/DeepSeek-V4.1-Flash-1214-oQ2h-ngram-mtp).

The pack stores trunk linears, shared experts and routed experts as trellis codes
(`<base>.tq_words/.tq_rscale/.tq_isign/.tq_osign`). This plugin claims the pack by its `quantization_config` marker
and serves those weights through fused trellis kernels derived from oMLX (see NOTICE):

- Dense linears: fused trellis GEMV decode kernels (rows 1-16; paired `wq_a`+`wkv` and shared-expert `w1`+`w3`
  launches for rows <= 8), and EXPAND+UNROTATE into a cached bf16 `[N,K]` weight for prefill/matmul. The shared expert
  uses one fused clamped-SwiGLU path (`denseSwiglu`).
- Routed experts: fused trellis decode kernels for up to 64 rows, and an adaptive BM16/BM8 trellis GEMM prefill with
  K-tile prefetch above 64 rows.

The rest of the model (attention, DSpark/MTP stages, prefix cache, Engram) stays with mlx-serve's built-in
`deepseek_v41`; its native weights are loaded by the core. Vision is dropped when a quant plugin claims a pack
(text-only serve).

Needs mlx-serve >= 26.12.6 and a pack whose `omlx_oqh.version` is 2. Add the claim marker once without touching the
weight files:

    python3 scripts/patch_oq2h_pack.py --pack <pack dir>

Build/install from the repo root:

    scripts/build.sh oqh_ds41
    scripts/install.sh oqh_ds41 --home ~/tmp/h

Env knobs: none in the plugin. (mlx-serve's own DeepSeek-V4.1 knobs, such as DSpark, Engram or compiled-draft
settings, are core settings.)

## Measured

Apple M3 Ultra (80-core GPU), 512 GB, greedy, DSpark on, Engram tables resident as GPU buffers, pack
Jundot/DeepSeek-V4.1-Flash-1214-oQ2h-ngram-mtp, mlx-serve v26.12.6 built from source with this plugin:

| workload | tok/s |
|---|---|
| decode, 200 tokens, warm (same prompt) | 43.1-43.2 |
| prefill, unique prompt ~67 tokens | 183 |
| prefill, ~96 tokens | 232 |
| prefill, ~185 tokens | 318 |
| prefill, ~330 tokens | 375 |
| prefill, ~622 tokens | 685 |

Decode is DSpark-acceptance sensitive (earlier runs on the same build ranged ~38-67 tok/s by prompt). Prefill numbers
are uncached-release timings for unique prompts; longer benchmark prompts hit the prefix cache after the first run.
Not measured: M5/NAX kernels, concurrent/batched decode, image inputs, other packs, or KL/quality against the source
weights.

Numerical checks in the source project: the generated dense GEMV, dual GEMV, MoE decode and MoE prefill kernels match
the oMLX reference kernels bit-for-bit on synthetic and real-layer tensors, and greedy output is deterministic. The
pack has no native non-trellis fallback, so plugin-on vs `--no-plugins` cannot both serve it; `--no-plugins` refuses
the trellis weights by name.

## Regenerating kernels

`src/` contains Metal sources generated from an oMLX checkout (Apache-2.0; see NOTICE and LICENSE-APACHE-2.0). Do not
edit them by hand. With `OQH_OMLX` pointing at an oMLX checkout (`.../deepseekv4.1-1214/omlx`):

    OQH_OMLX=/path/to/omlx python3 scripts/gen_oqh_kernels.py
    OQH_OMLX=/path/to/omlx python3 scripts/gen_oqh_gemv.py
    OQH_OMLX=/path/to/omlx python3 scripts/gen_oqh_moe.py
    OQH_OMLX=/path/to/omlx python3 scripts/gen_oqh_prefill.py
    OQH_OMLX=/path/to/omlx python3 scripts/gen_oqh_table.py

The scripts keep the oMLX arithmetic and add only the local kernel variants listed in NOTICE.

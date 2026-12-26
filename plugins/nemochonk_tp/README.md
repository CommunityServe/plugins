# nemochonk_tp

NemoChonk Nano 95B-A7B and Flash 422B-A24B on two Macs, as an outside model plugin. Each Mac holds half of every head
group and expert and half of the output layer. Both run the same forward on the same ids and join their parts through
the collectives the host lends a `--dist tensor` load. The model code comes from mlx-serve (see `NOTICE`), with
draft rounds of its own.

The plugin claims a NemoChonk pack only when the pack folder holds `mlx-serve-nemochonk_tp.json` (an empty `{}` is
enough). Every other NemoChonk pack stays with the server's own plugin. A marked pack also loads on one Mac if it fits.

## What it serves

- Text, and images where the pack has the vision tower. Rank zero runs the tower and the host sends every rank the image
  rows of each prompt step.
- Live requests decode together, up to 16 in one step.
- Requests draft together with the pack's MTP head, sampled ones too. The trunk checks every draft, so a greedy reply is
  the reply plain steps give, up to the rounding of a shared step. The number of drafts follows the measured cost of a
  round and how often this request's drafts held. A request that starts with some 30 plain steps
  and no draft round costs the head nothing from then on; if it drafts later, the head starts empty.
- Copies the host finds in the prompt are checked in the same round as the drafts.
- Prompts run in passes of up to 4,096 rows. `--prefill-chunk` sets another width. A pass of 1,536 rows or more goes through in two halves,
  so that one half computes while the other's sums cross the link. A shorter one goes whole.
- The host's prompt cache. The head starts with an empty history after a restored prompt, so fewer of its drafts hold there.

Quantized (oQ) packs, pipeline mode, streamed experts and steering are not supported.

## Speed switches

Every speedup that keeps the weights' precision is on and has no switch. Two more trade quality for speed. They are off,
are set on the plugin's page in the app or in the environment, and must be the same on every Mac: the first request to a group that differs fails and says so.

| Variable | Effect |
|---|---|
| `NEMOCHONK_TP_FAST=1` | The dense weights in 8 bits, for generation and for prompts. Next tokens can change |
| `NEMOCHONK_TP_EXPERT_VOTE=3` | In a step of 9 to 32 rows each row keeps its 3 strongest experts and takes the others from experts the step already reads (1 to 9). `3,2` also keeps an expert only for more than 2 rows. A reply then depends on the requests it shares a step with |

One more speedup is the server's: with `MLX_SERVE_TP_STEP_OVERLAP=1` in the environment of the Mac that takes the requests, it
submits the next step without drafts while the last one still runs. The replies stay the same.

Some of the default speedups round in another order than the server's own plugin, so a greedy reply can differ from
it at a close call between two tokens.

## What it needs

- Macs with an M5 or later for full speed. Older Macs take slower kernels with the same results.
- Two Macs with the same chip, joined over Thunderbolt with RDMA. Groups of 4 or 8 load where the pack's head counts divide.
- The same server and the same build of this plugin on every Mac, and an mlx-serve with the features below.

| In the server or its kit | Without it |
|---|---|
| `Caps.tensor_batched`, `Caps.tensor_media` | Required |
| `kit.bases.tp`, `mlx_kernel_cache`, `quant.fp4`, `vision.splice` ([#2095](https://github.com/ddalcu/mlx-serve/pull/2095)) | Required |
| A plugin's own drafter on every rank (`Caps.tensor_drafts` with `Caps.tensor_batched`), not on mlx-serve main yet | One token a step, no drafts |
| `DistHooks.rank_bytes` ([#2109](https://github.com/ddalcu/mlx-serve/pull/2109)) | The server estimates a rank's memory from the size of the pack |
| `Caps.tensor_lazy_ids`, only in the fork below | `MLX_SERVE_TP_STEP_OVERLAP` has no effect |

## Speed

Flash on two M5 Ultra with 256 GB each (80 GPU cores), macOS 27.2.1, with `NEMOCHONK_TP_FAST=1` and `MLX_SERVE_TP_STEP_OVERLAP=1`, on fork
releases that have all of the above:

| | Tokens a second |
|---|---:|
| Decode, one user, greedy: three rename tasks in a long Python file, the answer without its reasoning (0.1.0, `mac-20261224`, one run each) | 237 to 268 |
| Decode, the reasoning of the same tasks | 94 to 100 |
| Decode, 16 requests at once, 8 of them sampled, short lists, all together with their prompts (0.2.0, [`mac-20261226`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261226), two waves) | 373 and 379 |
| Prefill, 99,804 tokens, 7 of them cached: the first token after 33.0 s (0.2.0, `mac-20261226`, one run) | 3,028 |

Not measured: Nano, the plugin without `NEMOCHONK_TP_FAST`, mlx-serve main, other chips.

## Start

Put the same pack, under the same folder name and with its marker file, into `~/models` on both Macs. `IP` is the first Mac's address on the Thunderbolt link,
`rdma_en3` the port that `ibv_devinfo` shows. First Mac:

```sh
mlx-serve --serve --model-dir ~/models --dist tensor --dist-model ~/models/PACK \
  --dist-coordinator IP:7100 --dist-device rdma_en3 --host 127.0.0.1 --port 11234 \
  --ctx-size 200000 --max-concurrent 16 --prefill-decode-share 0
```

Second Mac, once the first one is listening:

```sh
mlx-serve worker --coordinator IP:7100 --device rdma_en3 --model-dir ~/models
```

`--prefill-decode-share 0` lets a prompt that arrives beside running answers go in passes of 2,048 tokens, 1,024 without it. With 4 users the median wait for the
first token was 9 to 10 % shorter, measured with 0.1.0 and Flash on two M5 Ultra, one wave each. The cost: the longest pause of a running answer was 0.83 s with the flag (0.2.0)
and 0.53 s without it (0.1.0). Leave the flag out if steady output matters more. One user alone sees no difference.

## Install and test

This repository's shared kit (26.12.3) is older than the ABI this plugin needs, so `scripts/setup.sh` alone is not enough yet. Build the
server and its kit from one commit, and use a fresh checkout of this repository for the plugin. Load the plugin only into that server:
under the same interface version another one can number the plugin's abilities in another order and misread them without an error.
mlx-serve main and the fork release `mac-20261226` also call `rank_bytes` with its arguments in different orders. Neither server
notices: a library built for the other one can fail or crash it when the model loads.

```sh
# In an mlx-serve checkout with MLX staged, at the commit of the server that will load the plugin:
zig build kit -Doptimize=ReleaseFast
export MLX_SERVE_KIT="$(echo "$PWD"/zig-out/kit/mlx-serve-plugin-kit-*)"

# In a fresh checkout of this repository:
scripts/build.sh nemochonk_tp
scripts/check.sh nemochonk_tp
scripts/install.sh nemochonk_tp
```

`zig build gpu-test -Dmlx-lib=<mlx-serve>/lib/mlx/lib` in the plugin's folder runs every test: loader, refusals, two ranks in one process, draft rounds against plain steps, and each kernel
against a float64 reference. The kernel tests need a Mac's GPU and skip elsewhere. The reference comparisons with the
PyTorch model skip without their fixture files.

Install on every Mac, set `"enabled": true` in `~/.mlx-serve/plugins.json`, and put
`mlx-serve-nemochonk_tp.json` into the pack folder there.

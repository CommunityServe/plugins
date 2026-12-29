# hy41_tp

Tencent's Hy4.1-flash (`model_type` `hy_v4_flash`) for [mlx-serve](https://github.com/ddalcu/mlx-serve), split by tensor over
two Macs (`--dist tensor`). Text only. The release's own drafter, DFly2.1, is on by default.

The plugin claims a `hy_v4_flash` pack only when the pack holds the file `mlx-serve-hy41_tp.json`, which `tools/finish.py` writes (an empty `{}` is
enough). Every other pack of that type, EXL3 packs among them, stays with [`hy4f`](../hy4f), which runs them on one Mac.

## What it needs

- Two Macs joined over Thunderbolt 5 with RDMA, which needs macOS 26.2 or later. It ran on two M5 Ultra with 256 GB each. No other Mac was tried.
- Memory: a rank holds 80 GB of weights. Where every expert is stored with 4 bits it holds the experts a second time, laid out for the matrix unit:
  41.8 GB more, 121.7 GB together. It does so only where two contexts of 1,048,576 tokens and 20 GB of kept prompts still fit; the load says which in one line.
  Of the head it holds the upper four bits a second time by the same rule, 0.09 GB.
- Peak: two conversations of 998,368 tokens each, answered at the same time, took 156.7 GB on the first Mac and 156.6 GB on the second (0.3.3, context
  1,048,576, the fork release below). The least free memory was 34 % and 28 %, nothing was swapped out and no request was refused.
- Disk: the release is 441 GB, both packs together are 162 GB. Each Mac needs only its own pack, 81 GB.
- The same server and the same build of this plugin on both Macs, and an mlx-serve newer than 26.12.6:

| In the server or its kit | Without it |
|---|---|
| `Caps.tensor_batched`, `DistHooks.rank_bytes` ([#2109](https://github.com/ddalcu/mlx-serve/pull/2109)) | Required |
| A plugin's own drafter on every rank ([#2111](https://github.com/ddalcu/mlx-serve/pull/2111)) | No drafter |
| Tensor groups that cut a saved prompt inside its sliding window ([#2129](https://github.com/ddalcu/mlx-serve/pull/2129)) | Some next turns read more again, see [Saved prompts](#saved-prompts) |
| `NativeDrafter.plain_rounds`, not on main yet | One request's plain steps are slower, [see below](#one-requests-plain-steps) |
| `NativeDrafter.plain_sampled`, not on main yet | The same for a request with a temperature |
| `kit.blocks.fence_inside` in the kit, with the MLX patch `mlx-metal-fence-inside` in the server, not on main yet | MLX's own launches ring and wait for the link |
| `PassHooks.keeps_pool`, not on main | The server empties its buffer pool between two passes of a prompt |

## Saved prompts

The server keeps each prompt on both Macs, normally all of it but its last token, and not the answer. The next turn of a chat goes on from there:
it reads the last answer and the new message.

Before #2129 a tensor group could use a saved prompt of this model only whole, because the sliding layers keep a ring of the last rows. A request that
leaves the saved prompt before its end cannot use it: the last message was edited, or another chat begins with the same long text. The server then goes
on from the longest earlier prompt that is still saved and stands whole at the start of the new one. If there is none, it reads everything again.

A server that cuts inside the ring goes on from where the two prompts part, if that is within about the last 2,048 tokens of the saved one, or
anywhere in a prompt too short for the ring to have dropped rows. Further back it does as before.

## Make the two packs

The weights are not part of this plugin. You download them from Tencent, under
Tencent's licence (below). `tools/cut.py` needs Python 3 with NumPy, `tools/finish.py` only Python 3.

```sh
hf download tencent/Hy4.1-flash --revision e08355106a4203e212bc512c809912a28d2509ff --local-dir Hy4.1-flash
python3 tools/cut.py Hy4.1-flash packs --jobs 2 --keep-gb 200
python3 tools/finish.py Hy4.1-flash packs/rank0
python3 tools/finish.py Hy4.1-flash packs/rank1
```

- `cut.py` reads every shard back from the disk and compares it with the original. Start it again after a break: finished shards are skipped.
  It leaves 20 GB of the disk free (`--free-gb`) and waits when there is less.
- `--experts 5`, `6` or `8` stores the experts with more bits. Only 4 bits, the default, ran on Macs.
- Our packs were cut on Linux, with 2 jobs in 8 GB of memory. Nobody has run the two scripts on macOS yet.

Copy `packs/rank0` to the first Mac and `packs/rank1` to the second, under **the same folder name**, here `~/models/Hy4.1-flash-tp2`.
`shasum -a 256 -c SHA256SUMS` in that folder checks the copy. A pack made before 0.3.2 lacks the marker: put a file
`mlx-serve-hy41_tp.json` with `{}` in it beside `config.json` on both Macs. Do not edit `config.json`: the server pairs only Macs whose copies are the same.

## Install and start

This repository's shared kit (26.12.6) is older than the ABI this plugin needs, so `scripts/setup.sh` alone is not enough yet. Build the
server and its kit from one commit, and use a fresh checkout of this repository for the plugin. Load the plugin only into that server:
under the same interface version another one can number the plugin's abilities in another order and misread them without an error.
mlx-serve main and the fork's older releases also call `rank_bytes` with its arguments in different orders. Neither server
notices: a library built for the other one can crash it when the model loads.

```sh
# In an mlx-serve checkout with MLX staged, at the commit of the server that will load the plugin:
zig build kit -Doptimize=ReleaseFast
export MLX_SERVE_KIT="$(echo "$PWD"/zig-out/kit/mlx-serve-plugin-kit-*)"

# In a fresh checkout of this repository:
scripts/build.sh hy41_tp
scripts/check.sh hy41_tp
scripts/install.sh hy41_tp
```

Install on both Macs and set `"enabled": true` in `~/.mlx-serve/plugins.json`. RDMA has to be on (`rdma_ctl enable` in Recovery), and each Thunderbolt port needs
an IPv4 address. In the commands, replace `IP` with the first Mac's address on that link and `rdma_en3` with the port that `ibv_devinfo` shows; two cables
are written `rdma_en3+rdma_en4`, in the same order on both Macs.

First Mac (rank 0, the one that answers requests):

```sh
./mlx-serve --serve --model-dir ~/models --dist tensor --dist-model ~/models/Hy4.1-flash-tp2 \
  --dist-coordinator IP:7100 --dist-device rdma_en3 --host 127.0.0.1 --port 11234 \
  --ctx-size 131072 --max-concurrent 32 --prefix-cache-mem 10GB --prefill-decode-share 0
```

`--prefill-decode-share 0` lets a prompt that arrives beside running answers go in passes of 2,048 tokens, 1,024 without it. With 4 users the first token came
after 1,264 ms on average, 1,824 without it. The cost: a running answer paused for up to 528 ms, 346 without it, and was 20 % slower beside prompts. Leave the flag
out if steady output matters more. One user alone sees no difference. Measured with 0.2.0 on two M5 Ultra and our fork's server, one load each.

Second Mac (rank 1), once the first one is listening:

```sh
./mlx-serve worker --coordinator IP:7100 --device rdma_en3 --model-dir ~/models
```

The worker ends when the first Mac is not listening; start it again then. Load the model and ask:

```sh
curl http://127.0.0.1:11234/v1/load-model -H 'Content-Type: application/json' -d "{\"model\": \"$HOME/models/Hy4.1-flash-tp2\"}"
curl http://127.0.0.1:11234/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "Hy4.1-flash-tp2", "messages": [{"role": "user", "content": "What is the capital of Austria?"}]}'
```

Both logs say `hy41_tp: kernels on; drafter on`. `--no-mtp` on the first Mac turns the drafter off.

## Speed

Two M5 Ultra with 80 GPU cores and 256 GB each, joined over Thunderbolt. Tokens a second of all requests together.

### On our fork's server

Release [`mac-20261229`](https://github.com/thoro/mlx-serve/releases/tag/mac-20261229), with `JACCL_KEEP_AWAKE=10` set on both Macs. It keeps the link awake and is off by default; without it expect less. Replies of 400 tokens.

| Requests at once | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| New code, greedy | 204 | 258 | 391 | 565 | 814 | 1,247 |
| Prose, greedy | 120 | 162 | 260 | 369 | 508 | 770 |
| Prose, greedy, no drafts | 123 | – | – | – | 499 | – |

These count the time while all of them write.

| Prompt tokens | 500 | 8K | 32K | 128K |
|---|---:|---:|---:|---:|
| Seconds to the first token, one request | 0.154 | 1.52 | 5.98 | 25.1 |

### On the official server

ddalcu/mlx-serve `ed5aaa328`, this plugin built with its kit, against the same source on our server. **One load a server.** The rows for one request are means over 6 prompts, each other row is one measurement. 300 tokens a reply, `JACCL_KEEP_AWAKE` not set. The rows for 4 and 16 count from the first token of the first reply to the end of the last.

| Requests at once | Our server | Official server | Slower by |
|---|---:|---:|---:|
| 1, new code, greedy, drafts | 183.0 | 175.4 | 3.4 % |
| 1, new code, greedy, no drafts | 119.0 | 101.8 | 14.5 % |
| 1, prose, temperature 0.9, drafts | 111.4 | 99.8 | 10.4 % |
| 1, prose, temperature 0.9, no drafts | 115.6 | 101.0 | 12.6 % |
| 4, new code, greedy, drafts | 294.7 | 275.1 | 6.6 % |
| 4, prose, greedy, drafts | 245.6 | 232.1 | 5.5 % |
| 4, greedy, no drafts | 246.9 | 236.8 | 4.1 % |
| 16, new code, greedy, drafts | 645.4 | 566.4 | 12.2 % |
| 16, prose, greedy, drafts | 471.9 | 448.5 | 5.0 % |

Peak memory in these runs: 127.8 GB a Mac on both servers.

What it goes without on main:

- One request's next plain step does not begin before the host has read the token.
- Launches do not wait for the link themselves; MLX does it with launches of its own.
- The kit's 8-bit kernel for more than 16 rows is the older, slower one.

Main also reads a prompt's last token in a pass of its own, our server in the pass before it. The two round differently, so the same prompt can get
other words: none of 12 greedy replies without drafts was the same on both servers. That this one difference explains all 12 is read from the code, not measured.

Not measured: other chips.

## Limits

- **Text only.** A request with an image is refused with a 400.
- **Two ranks only.** The converter makes packs for two, and no other number was run.
- A greedy reply with drafts can differ from one without: where two tokens score almost the same, rounding decides.
- The packs are rounded (table below), so replies are not those of the original weights word for word.

## Licence

The code is under the MIT licence of this repository; `NOTICE` names the parts that come from others.

The weights are under the [Tencent Hy License, Version 1.0](https://huggingface.co/tencent/Hy4.1-flash/blob/main/LICENSE). `finish.py` puts that licence
and a note of the changes into each pack.

## How it works

The drafter guesses up to 7 tokens a round, for one request or for several together. A group of requests whose drafts do not pay goes 32 rounds
without the drafter, then tries again; each time that fails at once it waits twice as long, up to 128 rounds.

In a greedy draft round the two ranks exchange each row's likeliest token and its score, and so they do in a greedy plain step where the server knows
`plain_rounds`. Any other plain step and a sampled round exchange all logits of their rows, 242 KB a row from each rank: the server picks the token there and does not say how.

## Rounds and steps of a few rows

These need nothing newer from the server than drafts do:

- **Rounds of 1 to 4 requests.** The next round starts, and runs layer 0, before the host has read its drafts. A greedy request's next drafts start behind the
  round before: the GPU counts the drafts that stay. With a temperature the server draws and says which stay, so there they wait. A round of fewer than 8
  rows runs layer 0 with all 8 and rounds there as 8 rows do.
- **Rounds and plain steps of 2 to 8 rows in all** take the kernels a row alone has where they gave the same words. Every 8-bit product runs in
  one vector kernel, which gives each row the number it gets alone. MLX's kernels for few rows round otherwise.

## One request's plain steps

Where the server asks the drafter for plain steps (`plain_rounds`), the first four layers of the next step start on the GPU before the host has read the
token. With `plain_sampled` a request with a temperature gets the same. The replies stay the same, and only a request that runs alone gains.

Where the server's MLX lets a kernel look at the link itself, the launches that make a part of a sum tell the CPU so themselves, and those that read a sum
wait for it themselves. This needs `MLX_METAL_FAST_SYNCH=1` in the environment of both servers. Such a launch gives up after some seconds: the
server then ends its requests with an error and exits.

The log says at load when the library was built for a server without `plain_rounds`. It serves there, one user's steps are slower.

## How the pack stores its tensors

`config.json`, the tokenizer files and the tensor names are the release's. Three things differ in how tensors are stored:

| Tensors | Stored as |
|---|---|
| Matrices of attention, the dense layer, the shared expert, the latent projections, Engram's key and value projections, the head | MLX affine, 8 bits, groups of 64 |
| Experts | MLX affine, 4, 5, 6 or 8 bits, groups of 64 |
| The drafter's matrices (`model.dfly_layers`) | the same, but `kv_b_proj` with 8 bits |
| Engram tables (`...multi_head_embedding.embedding`) | `.weight`: one FP8 (E4M3) byte a number. `.scales`: one BF16 number a row. The model rounds its table this way itself, so nothing is lost |

An affine matrix is three tensors: `.weight` (U32 codes), `.scales` and `.biases` (BF16), also for the experts, whose names in the
release have no `.weight`. The number of bits is read from the shapes. A matrix may also stay a float under the release's name.
Embedding, norms, router, hyper-connections, sinks and the indexer stay as released. A marked pack with a `quantization_config` is refused.

A pack can hold one rank's part (`mlx-serve`'s tensor cut metadata). `cutOf` and `partOf` in `config.zig` say what that is: half of the
heads, inner widths and vocabulary, half of the gate and half of the up rows of each expert, and of the Engram tables the rows of the
hash heads for two tokens (rank 0) or for three (rank 1). Both ranks hold the drafter whole, but for `logit_correction.out_proj`, whose
rows are the vocabulary.

## Files

| File | Holds |
|---|---|
| `config.zig` | claim, config, cache layout, the cut for two ranks |
| `plugin.zig` | the table the server calls |
| `src/trunk.zig` | the forward over all layers, load |
| `src/start.zig` | the first layers of the next plain step, begun behind the one before |
| `src/gap.zig` | what a draft round starts before the host has read the one before, with counts |
| `src/forms.zig` | what a round or a step of a few rows does otherwise than the plainest way |
| `src/rows.zig` | whose token each row of a forward is, its place, its rotary angles |
| `src/weights.zig` | reads the pack, cut to one rank |
| `src/streams.zig` | the four residual streams |
| `src/attention.zig`, `src/indexer.zig` | latent attention, and which token groups an indexed layer reads |
| `src/experts.zig` | router, experts, shared expert, dense layer |
| `src/engram.zig` | n-gram hashes, tables and what they add to the streams |
| `src/drafter.zig` | the drafter's forward |
| `src/rounds.zig`, `src/budget.zig` | draft rounds as the server asks for them, and how many guesses the target reads |
| `src/bill.zig` | memory for the server's admission |
| `src/fast/` | Metal kernels. A call outside a kernel's shapes takes the plain path |
| `src/declined.zig` | logs why a call took the plain path |
| `tools/cut.py`, `tools/finish.py` | make the two packs from the release |
| `src/fixture.zig` | the packs the tests build: a tiny one, and one of the release's widths |

## Tests

`MLX_ENABLE_INT8_QMM=0 zig build gpu-test -Dmlx-lib=<dir>` in the plugin's folder runs every test against the server's MLX; the server sets that
variable itself. The kernel tests need a Mac's GPU and skip elsewhere.

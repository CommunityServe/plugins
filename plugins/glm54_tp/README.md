# `glm54_tp`

GLM-5.4 (`glm_loop`) for `mlx-serve`, whole on one Mac or split across two by tensor (`--dist tensor`).

GLM-5.4 runs 26 layers once, 28 layers twice over the same weights, and 24 layers once. This plugin calls each run of a
layer a visit: 78 layers are 106 visits, and each visit has its own cache entry.

## State

It serves GLM-5.4 at 4 bits on two 256 GB M5 Ultras joined by Thunderbolt RDMA. Text only.

| Two M5 Ultras, 4 bits, one run each | |
|---|---|
| Read a prompt of 12,049 or 39,266 tokens | 1,074 tok/s |
| Read a prompt of 136,459 tokens (a build before the last change) | 983 tok/s |
| Read 123,264 more, up to 259,739 (a build before the last change) | 846 tok/s |
| Read a prompt of 296,834 tokens | 912 tok/s |
| Write after a short prompt, four runs each: edit of a file, thinking, Python, essay, story | 72, 59, 46, 41, 35 tok/s |
| Write with 136,475 / 259,739 tokens held (a build before the last change) | 28 / 29 tok/s |
| Weights a Mac holds | 203 GiB |
| Cache a token takes on each Mac | 93 KB |

- Two long chats on earlier builds, of 280,546 and 301,935 tokens, hid a code in each part of the text, and the answers repeated
  every code right.
- A round of writing takes 86 ms with 136,475 tokens held and 91 ms with 259,739 (both before the last change).
- The reading speeds need `--prefill-chunk 8192` and `MLX_SERVE_TP_PREFILL_OVERLAP=1` on the host. Without the first a pass
  has up to 4,096 rows.
- The writing speeds use Red Hat's DFlash 2 drafter for GLM-5.4. Without drafts it writes about 22 tok/s after a short prompt.
- The forward matches the official `transformers` implementation on a tiny random model, whole and split in two. After 14,000
  tokens through 8 real layers in BF16, rows are 1.2% off the same steps in F32.
- Greedy text can part between runs and from text without drafts: BF16 rounds rows read together otherwise than rows alone.
  So can text after another pass width. On six questions the first token's scores differed by 0.23 to 1.33 (natural log)
  between passes of 2,048 and 8,192 rows, and in two of the six the first choice changed. We haven't
  studied why it is that much.
- Not measured: a whole model on one Mac (it needs 512 GB), M3 and M4 Macs, answer quality on a benchmark.

It needs an mlx-serve newer than 26.12.6: main from `1a536b0c` on, built with that server's kit.

### What makes it fast on M5

- The token selector and the attention over its picks run in fused launches on the matrix units (`src/sparse.zig`), which read
  the cached rows where they are. A pass of 512 rows over 11 visits takes 108 ms with 66,000 tokens held and 152 ms with
  306,000, against 380 (at 60,000) and 1,696 (at 300,000) in MLX's operations. Other GPUs take MLX's operations.
- The selector scores tokens with the layout of mlx-serve's DeepSeek-V4.1 kernel, and finds a row's best 2,048 in one
  reading of its scores where a sample's bound holds.
- For up to 64 rows, such as a round of writing, a row's keys are shared among threadgroups, 128 to 512 keys each, and their
  parts joined as one softmax. One threadgroup a row left most of the GPU idle. Over 8 rows with 100,000 tokens held the
  attention went from 0.281 to 0.073 ms, and 8 real layers with 300,000 held from 13.9 to 11.7 ms. The idea is TensorFold's.
- A round of writing reads each expert once. Eight rows pick 64 experts, and in real text about 40 are different. One small
  launch lists them on the GPU. Gate and up then read an expert once for up to four rows, down once for all, and the shared
  expert is part of the same two launches. The idea is TensorFold's.

  | One M5 Ultra, µs a layer visit, on picks of real text | 2 rows | 3 | 4 | 6 | 8 |
  |---|---|---|---|---|---|
  | Every pick read | 237 | 321 | 395 | 533 | 673 |
  | Each expert once | 193 | 253 | 311 | 429 | 547 |

  On the whole model a round of the same size takes 6% less time (4 to 8%), and eight kinds of text wrote at 42.9 tok/s
  instead of 40.1 (32 runs a build, old, new, new, old).
- A prompt's experts run sorted, on the kit's matrix-unit kernel, and one launch adds them up where they lie
  (`weighed.metal`). A token, or one and its drafts, takes combined launches.
- A prompt is read in wide passes, because a pass reads every expert of a layer once however many rows it has. From 6,144 rows
  a Mac computes the second half of a pass while the first half's sum is on the wire. From 32,768 tokens held the two Macs
  each score half of the rows and swap the picks.
- Only a prompt's last row gets logits.

  | Two M5 Ultras, one run each, tok/s | 12,049 tokens | 39,266 tokens |
  |---|---|---|
  | Before | 817 | 818 |
  | Experts added up in place, picks shared, 2,048 rows a pass | 893 | 889 |
  | 4,096 rows | 965 | 969 |
  | 8,192 rows | 1,015 | 1,009 |
  | 8,192 rows in halves | 1,043 | 1,039 |
  | Logits for the last row only | 1,074 | 1,074 |

- Two drafters: the model's own draft layer (`model-draft.safetensors`), or a DFlash 2 block drafter
  (`model-dflash.safetensors`), which guesses seven tokens at once. A pack with both uses the second.
- MLX multiplies F32 at reduced precision on M5 unless `MLX_ENABLE_TF32=0`. The tests need it set there.

`src/bench.zig` holds these measurements: `zig build gpu-test-program -Donly=bench`, then the program with `GLM54_BENCH` set to a
pack folder. `tools/bench_pack.py` makes one of a few layers out of links, so one Mac can time the kernels.

## Known limits

- A load with a quantized KV cache (`kv_quant`) is refused. A single request can still ask the host for one, and on two
  Macs only the first would apply it: do not set it per request.
- The two Macs must hold the same pack. The host compares file names and sizes, not contents.
- On two Macs mlx-serve main copies a kept prompt for the next turn, reads a long answer again, and cannot resume inside a
  kept prompt. Two server patches are proposed separately: ddalcu/mlx-serve#2151, and
  ddalcu/mlx-serve#2159 for the last of the three.
- In BF16 the logits differ from the reference by rounding: this forward multiplies in another order (compressed
  attention, experts summed in F32, no Hadamard turn in the selector).

## Packs

MLX affine conversions with mlx-vlm's tensor names. Bits and group size are read from each tensor, so a pack may mix
them. The release's own FP8 weights are refused by name.

## How two Macs share it

Each rank holds half of the attention heads, of every dense layer and expert, and of the vocabulary rows. Norms, the
low-rank projections, the routers, the token selectors and the loop's gates are whole on both. The ranks meet in one sum
after each attention, one after each MLP, and one gather of the logits: 213 meetings a token.

## The loop's cache

On its second pass a layer reads two things in one softmax: everything it read on the first pass, and the last
`loop_swa_window` rows of the second pass itself. So the second pass's cache entry keeps a window of rows only, and a
token costs 93 KB of cache instead of the 126 KB that keeping every row of all 106 visits would.

## Drafting

The draft layer reads pairs: a token beside the trunk's final-normed output one token before it. Two more cache entries
follow the visits' own: the layer's rows, and the trunk's last outputs, which the next pairs need. The host trims, saves
and restores them with the others. A guess after another keeps its row out of the cache, reads the tokens the first one
picked (`index_share_for_mtp_iteration`) and the guesses before it.

After a greedy round the layer reads the checked rows with the trunk's own picks at once, so the next round's first
guess is ready when the host asks. How many guesses are checked is weighed by the host's timings of a round and by how
often guesses of that confidence were kept. For a sampled request that choice never looks at the drawn guess itself, so
the host's acceptance rule still gives the model's own distribution.

`tools/draft_layer.py` makes the shard, a part for each Mac, from layer 78 of the release's FP8 weights (experts at 4
bits, the rest at 8), and lists it in a pack's index with `--add`. Without the shard the plugin decodes plainly.

### The block drafter

A DFlash 2 drafter has five small layers and reads the trunk's rows after visits 82, 88, 94, 100 and 106. The committed token
and seven blanks go through it together, so all guesses come from one pass. The trunk's own head gives 16 likely ids for each,
and a table of which id follows which picks one after another. Its keys and values of the trunk's rows are five more cache
entries with a window of 2,048 tokens. They are filled with every forward, so the host's cuts and restores need nothing else.

Each Mac runs the whole drafter: at 4 bits it is 1.2 GB (the draft layer is 3.1 GB) and guesses as well as at BF16. The
first Mac's ids and confidences are the ones both use. Each Mac sends its 16 likeliest ids, not its half of the vocabulary's
scores. The confidence in a guess is the chance that two draws at the request's temperature agree. On recorded answers that
is close to how often GLM keeps it, where the largest share promises twice as much for drawn guesses.

The server hands the drafter every round (`every_round`) and the plugin chooses the depth, from what its own rounds took. The
server times rounds with one id in every row, which share their experts: eight such rows took 104 ms, eight of a real text
118. It would also skip the drafter for a third of a story's tokens. So this drafter needs no timing after a load, and gets
no copies of the context from the server. For a greedy request the number of guesses to check is the one with
the most expected tokens a millisecond. For a sampled one, guesses are drawn at 0.7 of the request's temperature, which GLM
accepts most often, and weighed one after another, so that no guess has a say in whether it is checked.

`tools/block_drafter.py` makes the shard from the published weights. A pack with both drafters uses this one.

## Tests

- `zig build test`: config parsing and refusals, without MLX.
- `zig build gpu-test -Dmlx-lib=<dir of libmlx and libmlxc>`: the comparison with the official logits.
- `tools/make_tiny.py <dir> <seed>` writes the tiny pack and the official answers. It needs `torch`, `mlx` and a
  `transformers` with `glm_loop`. The block drafter's answers also need two published files, named at its top.
- `src/block_bench.zig` runs the block drafter's real weights on recorded rows.

## Packs made from a GGUF

`tools/from_gguf.py` rewrites llama.cpp's Q4_K_M of this model as a pack the plugin reads. Nothing is quantized again:
the 4-bit and 8-bit integers are repacked at group 32 and their scales rounded to BF16. Compared with the BF16 release
on samples of every kind of tensor, experts differ by about 7% of their size (9.6% for a plain MLX 4-bit pack of group
64), 8-bit tensors by about 0.6%, and norms, routers and gates not at all. A rank holds 223 GiB of it, against 197.5.

### Compact scales

Q4_K keeps 16 bytes of scales for a block of 256 weights, and MLX's affine form spells the same out in 32.
`tools/block_scales.py` writes the 16 bytes as `<bank>.q4k`, in one more file beside the pack (`model-q4k.safetensors`), and
`--add` lists it. The plugin then leaves the experts' own scales and offsets unread, and its kernels (`src/q4k.zig`) unpack
the blocks as they multiply. A rank holds 203.3 GiB instead of 224.4. On 8 real layers a step of one to eight rows takes the
same time within 1% and a prompt pass 2 to 4% less, and both are 1.2% off the same steps in F32. `--check` compares every
value with the pack's own; all 45 billion were equal. The draft layer keeps its own scales.

With `--ranks 2` it writes a part for each Mac, so neither needs the whole pack on disk. The parts carry the marks of
`mlx-serve dist-cut` (its own rule for what to cut knows DeepSeek's names only). A Mac refuses a part made for the
other.

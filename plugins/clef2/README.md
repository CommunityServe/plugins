# Cloudflare Clef-2

This media plugin serves [Clef-2](https://huggingface.co/Cloudflare/clef-2) on
`POST /v1/decisions`. It reads the tiktoken vocabulary, runs the server's registered Qwen4 MoE trunk,
and scores all fields with the pack's joint head in one pass. Images use the pack's Qwen3-VL tower.

## Supported packs

| Hugging Face model ID | Format | Weight files | Resident weight estimate | Labels matching BF16 | Correct with answer key |
|---|---|---:|---:|---:|---:|
| [`Cloudflare/clef-2`](https://huggingface.co/Cloudflare/clef-2) | BF16 | 113.87 GB | 72.90 GB | 624/624 (reference) | 305/336 |
| [`mlx-community/clef-2-4bit`](https://huggingface.co/mlx-community/clef-2-4bit) | MLX affine 4-bit | 32.35 GB | 20.83 GB | 579/624 (92.8%) | 300/336 |
| [`mlx-community/clef-2-8bit`](https://huggingface.co/mlx-community/clef-2-8bit) | MLX affine 8-bit | 60.10 GB | 38.34 GB | 611/624 (97.9%) | 308/336 |
| [`Xylolabs/clef-2-NVFP4`](https://huggingface.co/Xylolabs/clef-2-NVFP4) | ModelOpt NVFP4 (W4A16) | 47.09 GB | 26.61 GB | 604/624 (96.8%) | 307/336 |

Sizes are decimal GB for the indexed shards and separate joint head. The server subtracts the
memory-mapped n-gram data when estimating resident weights. Allow extra space for working memory
and the host page cache.

All four packs use BF16 activations, vision tower and joint classifier. The affine packs use groups
of 64, with 8-bit gates in the 4-bit pack. The plugin dequantizes only the LM-head rows needed for
the options. Xylolabs uses groups of 16 for routed experts, an FP8 n-gram table and a BF16 LM head.

The comparison used 208 synthetic requests (144 text and 64 image) on the same GB10 build.
Each asked a binary question (threshold 0.5), a choice (returned ID) and a score (most probable
level). Only the 336 inventory and chart questions had independent answers. All packs also matched
28/28 Cloudflare reference labels and 43/43 labels in 25 saved responses. Probabilities and scores
can change even when labels agree. Check your own thresholds before switching packs.

## GB10 measurements

| Pack | Prefill at 530 tokens (tok/s) | Prefill at 4,114 tokens (tok/s) | Decision latency at 530 / 4,114 tokens (ms) |
|---|---:|---:|---:|
| BF16 | 1,447 | 2,173 | 366 / 1,893 |
| Affine 4-bit | 1,263 | 2,023 | 420 / 2,034 |
| Affine 8-bit | 1,030 | 1,789 | 515 / 2,300 |
| NVFP4 | 2,264 | 3,449 | 234 / 1,193 |

The pack comparison and timings used plugin `a9e61b0` and server `32e6bc394` on one NVIDIA DGX
Spark (GB10, 128 GB unified memory, Linux CUDA), ReleaseFast with `--warmup-full`. Each timing is
the median of three single-client text requests after one warm-up at that length. Effective prefill
divides input tokens by end-to-end loopback HTTP time, including tokenization and classification.
Decisions emit no autoregressive tokens, so decode throughput does not apply. This run did not
measure image throughput or live Metal performance.

## Build and check

Use Zig 0.17.1 and build the server and kit from the **same checkout and staged MLX**.
The [`clef2-plugin-base-2`](https://github.com/thoro/mlx-serve/tree/clef2-plugin-base-2) branch
combines upstream main `cc30694fa` with the pending [Qwen4 trunk hook, #1803](https://github.com/ddalcu/mlx-serve/pull/1803)
at `4eff53ed9`. All four packs need that hook. The `thoro/mlx-serve-plugins` repository pins
`MLX_SERVE_REF` to [`69687073774dc7d5c3cfcada579b9a3ee5882581`](https://github.com/thoro/mlx-serve/commit/69687073774dc7d5c3cfcada579b9a3ee5882581).

Upstream has merged [Linux plugin support, #1780](https://github.com/ddalcu/mlx-serve/pull/1780).
On Linux, set `CUDA_HOME` to the CUDA toolkit directory. The NVFP4 loader fixes have also landed.
[#1820](https://github.com/ddalcu/mlx-serve/pull/1820) accepts the FP32 scale on the FP8 n-gram table.
[#1836](https://github.com/ddalcu/mlx-serve/pull/1836) and [#1844](https://github.com/ddalcu/mlx-serve/pull/1844)
preserve stacked dense experts under both Qwen4 MTP prefixes.

**CommunityServe** still pins `7fbc9abe` and kit version `26.12.3`, which lack the hook.
To try Clef-2, set `MLX_SERVE_KIT` to the kit built below and use a fresh plugins checkout.
CommunityServe checks its cache first and labels a supplied kit with the shared pin and version.

```sh
# In the server checkout, with its platform dependencies staged
zig build -j4 -Doptimize=ReleaseFast
zig build kit -j4 -Doptimize=ReleaseFast
export PATH="$PWD/zig-out/bin:$PATH"
export MLX_SERVE_KIT="$(echo "$PWD"/zig-out/kit/mlx-serve-plugin-kit-*/)"

# In a fresh plugins checkout
if [ "$(uname -s)" = Darwin ] && [ -x scripts/build.sh ]; then
    scripts/build.sh clef2
    cd plugins/clef2
else
    mkdir -p .kit
    ln -s "${MLX_SERVE_KIT%/}" .kit/kit
    cd plugins/clef2
    zig build test -j4
    zig build -j4 -Doptimize=ReleaseFast
fi
case "$(uname -s)" in
    Linux) lib=zig-out/lib/libclef2.so ;;
    Darwin) lib=zig-out/lib/libclef2.dylib ;;
esac
mlx-serve plugin check "$lib"
```

The check uses a tiny text fixture with a byte-level vocabulary, a paged n-gram table and a joint head.
Add `--model /path/to/Xylolabs/clef-2-NVFP4` (or another pack directory) to check its claim.
To exercise the fixture over HTTP, write it with `mlx-serve plugin fixture "$lib" /path/to/models/clef2`,
install the plugin, load the fixture as `clef2`, and run
`CLEF_HTTP_URL=http://127.0.0.1:8080 bash tests/test_fixture.sh`.

## Install and serve

Run `mlx-serve plugin install "$lib"`. Set `"enabled": true` in `~/.mlx-serve/plugins.json` and restart the
server. Reinstall after rebuilding. The library installs as `clef2` with receipt `clef2.json`. It claims
the supported `qwen4_moe` packs by their joint head marker. Check that `/v1/models` shows
`"plugin": "clef2"` for the pack. A built-in plugin wins an equal marker claim.
Clef-1 keeps the built-in `clef` backend.

Keep each pack's files together under its model ID in the server's model directory. The plugin
gathers n-grams on the host and declines extra W8A8 banks for this load only. A missing shard size
blocks loading. Each image adds its decoded buffers and tower work to the request estimate,
including three 16-head FP32 attention matrices over the patch grid.
Keep the pack available while the server is running.

Send this JSON to `POST /v1/decisions` on your server.

```json
{
  "model": "Xylolabs/clef-2-NVFP4",
  "state": {"message": "Please refund the damaged order."},
  "questions": {
    "refund": {"type": "noul", "instructions": "Does the customer want a refund?"},
    "route": {"type": "choice", "criteria": {"sales": "New order", "support": "Order problem"}},
    "urgency": {"type": "score", "criteria": ["Routine", "Urgent"]}
  }
}
```

`state` can be a string, object or array. A missing, null or empty-string `instructions` uses the field id.
`images` accepts up to 16 base64 images or data URLs. Remote URLs, video and `media_kwargs` are unsupported.
Each source is limited to 16,384 pixels per side, 16,777,216 pixels per image and 33,554,432 pixels per
request. The processor resizes to at most 2,359,296 pixels per image. Reserved vision tokens in user text
return HTTP 400.

### Input limit and truncation

The default budget is **16,384 tokens** or the server limit if lower. It covers the whole encoded
input, including the prompt, images, state and question schema. Set `max_length` per request to an
integer from 1 through the server limit (default 32,768, configured with
`MLX_SERVE_LAYA_MAX_INPUT_TOKENS` before model load). Invalid values return HTTP 400.

By default, Clef keeps the start of the state and drops as many tokens from the end as necessary.
Only a cut adds `usage.truncated_tokens` and logs one warning with counts and the limit.
For example, dropping 1,202 state tokens from a 17,586-token input gives this usage object.

```json
{"input_tokens": 16384, "output_tokens": 0, "truncated_tokens": 1202}
```

`usage.input_tokens` counts the tokens actually processed. To require the full input, set
`"truncate": false`. Overflow then returns HTTP 400. The prompt, images and schema must always
fit in full.

### Live check

Use a **dedicated server** for the entire live check. A decision can cold-load the pack at any time.

```sh
CLEF_DEDICATED_SERVER=1 CLEF_HTTP_URL=http://127.0.0.1:8080 bash tests/test_clef2_decisions.sh
```

It checks two text cases and a robot image against the reference labels, probabilities and token counts.
Set `CLEF_TEST_MODEL` to select a checkpoint from the table. The default is `Cloudflare/clef-2`.
Set `CLEF_API_KEY` for authentication. Set `CLEF_MANAGE_MODEL=1` to let
the script load an initially cold pack and unload it if idle.

# Cloudflare Clef-2

This media plugin serves the [original BF16 pack](https://huggingface.co/Cloudflare/clef-2) on
`POST /v1/decisions`. It reads the tiktoken vocabulary, runs the server's registered Qwen4 MoE trunk,
and scores all fields with the pack's joint head in one pass. Images use the pack's Qwen3-VL tower.

## GB10 measurements

On one NVIDIA DGX Spark (GB10, 128 GB unified memory, Linux CUDA), with the original BF16 pack,
ReleaseFast and `--warmup-full`, one client sent one text question per request over loopback HTTP.

| Input tokens | Effective prefill (tok/s) | Decision latency (ms) |
|---:|---:|---:|
| 530 | 631.5 | 839 |
| 4,114 | 613.8 | 6,703 |

Each value is the median of three requests after one warm-up at that length. Effective prefill divides
input tokens by end-to-end time, including tokenization, the joint head and HTTP. Decisions emit no
autoregressive tokens, so decode throughput does not apply. This run did not isolate trunk prefill,
measure image throughput or time the live pack on Metal.

## Build and check

Use Zig 0.17.1 and build the server and kit from the **same checkout and staged MLX**. Both need
the [Qwen4 trunk hook](https://github.com/ddalcu/mlx-serve/pull/1803). The CommunityServe `MLX_SERVE_REF` pin lacks this hook.
The tested hook produces kit 26.11.4. CommunityServe's `fetch-kit.sh` labels a supplied kit with its
own pin and `KIT_VERSION` (26.12.3). Use a fresh checkout and set `MLX_SERVE_KIT` to the hook build
as shown below. Linux also needs the
[Linux outside plugin changes](https://github.com/ddalcu/mlx-serve/pull/1780) and
`CUDA_HOME` set to the CUDA toolkit directory.

```sh
# In the server checkout, with its platform dependencies staged
zig build -Doptimize=ReleaseFast
zig build kit -Doptimize=ReleaseFast
export PATH="$PWD/zig-out/bin:$PATH"
export MLX_SERVE_KIT="$(echo "$PWD"/zig-out/kit/mlx-serve-plugin-kit-*/)"

# In a fresh plugins checkout. On macOS in CommunityServe, use scripts/build.sh clef2 instead.
mkdir -p .kit
ln -s "${MLX_SERVE_KIT%/}" .kit/kit
cd plugins/clef2
zig build test
zig build -Doptimize=ReleaseFast
lib=zig-out/lib/libclef2.dylib
if [ "$(uname -s)" = Linux ]; then lib=zig-out/lib/libclef2.so; fi
mlx-serve plugin check "$lib"
```

The check uses a tiny text fixture with a byte-level vocabulary, a paged n-gram table and a joint head.
Add `--model /path/to/Cloudflare/clef-2` to check the real pack's claim. To exercise the fixture over HTTP,
write it with `mlx-serve plugin fixture "$lib" /path/to/models/clef2`, install the plugin, load that fixture
as `clef2`, and run `CLEF_HTTP_URL=http://127.0.0.1:8080 bash tests/test_fixture.sh`.

## Install and serve

Run `mlx-serve plugin install "$lib"`. Set `"enabled": true` in `~/.mlx-serve/plugins.json` and restart the
server. Reinstall after rebuilding. The library installs as `clef2` with receipt `clef2.json`. It claims
BF16 `qwen4_moe` packs with a joint head. Clef-1 keeps the built-in `clef` backend.

Keep the original files together under `Cloudflare/clef-2` in the server's model directory. Load the pack
on a machine with room for roughly 73 GB of resident weights plus working memory and the host page cache.
The large n-gram table is mapped from its shards. The plugin gathers on the host and declines extra W8A8
banks for this load only. The admission estimate counts the indexed shards and joint head once, excluding
validated mapped payloads. A missing shard size blocks loading. Each image adds its decoded buffers and
tower work to the request estimate, including three 16-head FP32 attention matrices over the patch grid.
Keep the pack available while the server is running.

Send this JSON to `POST /v1/decisions` on your server.

```json
{
  "model": "Cloudflare/clef-2",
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
return HTTP 400. The input limit is 16,384 tokens or the server's lower limit. The plugin truncates the state to fit by
default. Set `truncate` to `false` to reject oversized input. The image and schema tokens must fit in full.

Use a **dedicated server** for the entire live check. A decision can cold-load the pack at any time.

```sh
CLEF_DEDICATED_SERVER=1 CLEF_HTTP_URL=http://127.0.0.1:8080 bash tests/test_clef2_decisions.sh
```

It checks two text cases and a robot image against the reference labels, probabilities and token counts.
Set `CLEF_API_KEY` for authentication. Set `CLEF_MANAGE_MODEL=1` to let
the script load an initially cold pack and unload it if idle.

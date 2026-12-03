# inkling2_int8

Inkling 2 Mini's faster prefill paths that are not mlx-serve's exact path, as an accelerator plugin. mlx-serve's own
`inkling2` serves the model and is bit-identical to its main branch at its defaults; it calls this plugin at its sites
on M5-class Macs (NAX) only. A site this plugin declines runs inkling2's exact code. The kernels are TurboNAX's
(`src/inkling2/`).

| Switch | Default | Class | What it serves |
|---|---|---|---|
| `INKLING2_INT8_RELNAX` | on | order | A prompt's attention read on the tensor units, its relative bias made in f32 inside the read (`attn_read`; Stéphane Busso's kernel) |
| `INKLING2_INT8_GATE_MM` | on | order (precision up) | A looped layer's message gates past 64 rows as one tiled f32 kernel, in place of two TF32 matmuls (`gates`) |
| `INKLING2_INT8_PROMPT_TAIL` | off | order | The prompt's last chunk, backoff rows and last token as one forward, the head over its last row (inkling2's own code, which this switch asks for) |
| `MLX_SERVE_INKLING2_PF_INT8` | 0 | lossy | 1: the trunk's attention and conv projections on w8a8's int8 GEMM (`project`); 2: those and the routed experts on an int8 copy of each bank (`experts`) |
| `INKLING2_INT8_TRUNK_Q8` | off | lossy | The dense trunk (attention and conv projections, embedding, head) at 8-bit affine, group 64, from load (`dense`) |
| `INKLING2_INT8_MARKOV_Q8` | off | lossy, drafts only | The bundled drafter's Markov fold as int8 a vocab row (`markov`); only packs without a DFlash2 drafter |

"Order class" means the same math in another order: greedy text can differ from mlx-serve's. The switches are this
plugin's options (the app's Models ▸ Plugins page), except `MLX_SERVE_INKLING2_PF_INT8`, which keeps the name it had in
mlx-serve (an `MLX_` name cannot be an option): set it in the server's environment. A value that is not 0, 1 or 2 is
refused by name. RELNAX, GATE_MM, PROMPT_TAIL and PF_INT8 change only a prompt's rows: decode, verify and batched
slots stay on mlx-serve's exact path. TRUNK_Q8 changes the trunk every forward reads, and MARKOV_Q8 the drafts.

The int8 copies are billed (PF_INT8=1 0.70 GB, PF_INT8=2 26.18 GB more at the release's shapes); a load that cannot
fit them declines the bill (`"accel":false`) and serves the order-class reads only. Off NAX the bill still counts
them: set PF_INT8 only on an M5.

    MLX_SERVE_KIT=<staged kit> scripts/build.sh inkling2_int8
    scripts/install.sh inkling2_int8 --home ~/tmp/h

Needs an mlx-serve with the accelerator plugin kind (`abi/accel.zig`, ddalcu/mlx-serve#1401): build against a kit
staged from that branch (`zig build kit` in the checkout) until a kit release carries it. TurboNAX is pinned by URL;
the hash is filled with `zig fetch --save=turbonax <url>` once branch `inkling2-accel` is pushed. Until then build with
`-Dturbonax=<TurboNAX checkout>`.

## Measured

Every number below was measured with this code inside mlx-serve (#1401 at e84703834, before it moved here), on a Mac
Studio M5 Ultra (512 GB), the 8-bit pack `Inkling-2-Mini-MLX-8bit` with its DFlash2 drafter, speculative decoding on;
the standard cell (three coding prompts of 21.8K to 23.1K tokens, 1,024 output tokens), mean of 3, greedy:

| Arm against the defaults | Prefill tok/s | Decode tok/s | Peak GB |
|---|---|---|---|
| PF_INT8=1 | 7,615.5 → 8,246.7 | 216.83 → 196.29 | 30.4 → 30.4 |
| PF_INT8=2 | 7,626.2 → 9,522.7 | 216.64 → 215.07 | 30.3 → 55.4 |
| PROMPT_TAIL | 7,648.4 → 7,837.0 | 216.63 → 204.67 | 30.3 → 30.3 |

Each arm changes the text, so decode follows each run's own text and does not compare. EvalPlus pass@1 (HumanEval,
HumanEval+, MBPP, MBPP+) at PF_INT8=2 with the prompt tail: 0.933, 0.902, 0.915, 0.746 (the defaults: 0.939, 0.915,
0.929, 0.759).

The in-core PF_INT8 quantized each projection's input inside the kernel that produced it. This plugin quantizes the
stored rows in a separate launch: the same codes (mlx-serve's tests held the two equal), but PF_INT8=1's prefill gain
above includes that fusion (+2.32% in its own A/B), which this plugin does not have.

Not measured: this plugin as a dylib (its bits against the in-core build are the box check below), the relnax and
gate_mm reads alone against mlx-serve's exact reads, TRUNK_Q8 and MARKOV_Q8, and any Mac but the M5 Ultra.

## Tests

- `zig build test` / `mlx-free-test`: the claim, the switches and their refusals, the bill at the release's shapes
  (mlx-serve's PF_INT8 bill to the byte), the decline.
- `zig build gpu-test -Dmlx-lib=<dir>` on an M5: the cooperative expert GEMMs write the grouped ones' bits (a planted
  bank code is caught); the standalone 128-group quantizer writes the rule mlx-serve's fused twins wrote; the
  tensor-unit read is the masked chain's within 5e-2.
- On the box: the release request served by mlx-serve with this plugin gives the bytes mlx-serve #1401 (d163e053f)
  gave with the same switches in core.

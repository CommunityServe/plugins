# `torchcast`

Typed decisions from **Torchcast Decision** packs on mlx-serve's `POST /v1/decisions` (and `/v1/systemone`):
`choice`, `noul` (yes/no, also `bool`) and `score` questions about a state, answered with calibrated probabilities.

The plugin holds no model code. The pack's trunk is mlx-serve's own `qwen3_5`, which the plugin gets through
`Host.model_claimant` and runs with `Forward.bidirectional`: the full-attention layers read the prompt both ways, as
the packs were trained, while the Gated DeltaNet layers stay causal. The prompt, the read-out from the letters A to Z,
the knock-out of choice lists over 26 options, the yes/no floor and the confidences are a port of the pack's own
`torchcast_decision/{render,model}.py` (Apache-2.0).

## Packs

- Torchcast Decision 4B v1.3 (`torchcast-ai/torchcast-decision-4b`, Apache-2.0), claimed by `decision_config.json`
  with `"prompt_format": "jev_render_v3"` and `"attention_mode": "noncausal_full_attention"`.
- The pack ships in Hugging Face layout, which mlx-serve does not load. Convert it, then copy `decision_config.json`
  beside the result:

      mlx_vlm convert --hf-path torchcast-decision-4b --mlx-path torchcast-decision-4b-MLX-8bit -q --q-bits 8

- StartLux-Decision packs are served by the `startlux` plugin.

## Request

`state` (text or any JSON) and `questions` (`{key: {type, instructions, criteria}}`); the answer is
`{"answers", "usage", "model"}`. As the reference: no "None of the above", a yes/no below 0.801 confidence is floored to
0.801 on its own side, one option is answered without the model and a long list knocked out only when `criteria` is an
object. Refused by name: images, prompts past 16,384 tokens (the reference cuts the state's middle), more than 208
options (the reference runs a second knock-out round).

## Needs

mlx-serve with `Host.model_claimant` and `Forward.bidirectional` (newer than 26.11.4). An older server refuses the load
by name.

## Measured

M4 Max, 128 GB. On ten German customer mails (35 labelled answers) the 8-bit and the bf16 conversion both got 34
right, about 0.77 s a mail (five questions, one forward each). For comparison on the same mails: StartLux-Decision
27B Instant 34 (4 to 7 s a mail), 9B Instant 33, Kev-4B 30. Not measured: prompts past 2,000 tokens.

## Checked

- `zig build test`: the prompt text, option lines, JSON state rendering, read-out, floor, knock-out and refusals,
  MLX-free; `fixtures/cases.json` (written by `tests/dump_fixtures.py`: Torchcast's own prompts and answers over letter
  logits from the StartLux-Decision reference's MLX forward, since Torchcast's torch path needs CUDA) replays to its
  answers to 1e-9 and its token counts exactly.
- `tests/oracle.py` against those fixtures over HTTP: token counts and every choice exact, probabilities within 0.019
  (bf16) and 0.017 (8-bit), over a 0.01 bar: temperature 0.9 sharpens the two engines' logit noise of at most 0.07.

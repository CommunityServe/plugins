#!/usr/bin/env python3
"""The parity oracle of `tts_breeze`, one build's code stream against another's, on fixed inputs.

`record` runs the plugin's `live parity record` test on a pack, and `compare` runs `live parity vs oracle`
against that recording. Each builds the live tests in place with the repository's pinned Zig. Per case a
recording holds the 16 codebook tokens of every frame, the logits of every sampler step and the WAV.
Free-running on the same seeds, every token must equal the oracle's, unless the recording is another pack's
(`--cross-pack`). In lockstep on the oracle's codes, the test reports the sampler-logit KL per codebook group
(`parity.txt`). Both modes then transcribe the WAVs and score them against the input text, with character error
rate for zh and word error rate for en.

The transcriber is a throwaway mlx-serve that serves `--asr-pack`, by default the local
Qwen3-ASR-0.6B-8bit. It follows the HOME and port rules of bench.py. It writes Simplified Chinese, so the input
text and the transcript both go through OpenCC s2t before scoring, when it is installed. The input text is never
converted to Simplified: the engine speaks it as written.

    python3 parity.py record --pack 8bit --oracle DIR
    python3 parity.py compare --pack 8bit --oracle DIR [--cross-pack] [--out DIR]

The case texts are bench.py's `CASES`, which are engine.zig's `parityCases`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import unicodedata
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench

HERE = Path(__file__).resolve().parent
ASR_PACK = bench.PACK_PARENT / "mlx-community/Qwen3-ASR-0.6B-8bit"
TEXTS = {case: (fields["input"], "en" if case.startswith("en") else "zh") for case, fields in bench.CASES.items()}


def live(env: dict[str, str]) -> int:
    plugin = HERE.parent
    zig = plugin.parents[1] / ".zig-toolchain" / "zig"
    subprocess.run([str(zig), "build", "live-test-bin", "-Doptimize=ReleaseFast"], cwd=plugin, check=True)
    return subprocess.run([str(plugin / "zig-out/bin/live-test")], cwd=plugin, env={**os.environ, **env}).returncode


def transcribe(port: int, model: str, wav: bytes) -> str:
    boundary = "----breeze-parity"
    head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
            f"Content-Type: audio/wav\r\n\r\n").encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/audio/transcriptions", data=head + wav + f"\r\n--{boundary}--\r\n".encode(),
        method="POST", headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["text"]


def traditional(text: str) -> str:
    try:
        import opencc
    except ImportError:
        return text
    return opencc.OpenCC("s2t").convert(text)


def units(text: str, lang: str) -> list[str]:
    if lang == "en":
        return re.findall(r"[a-z0-9']+", text.lower())
    return [c for c in traditional(text) if not c.isspace() and not unicodedata.category(c).startswith("P")]


def error_rate(ref: list[str], hyp: list[str]) -> float:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1] / len(ref) if ref else 1.0


def transcriptions(a: argparse.Namespace, wavs: list[Path]) -> dict[Path, str]:
    if a.no_asr or not wavs:
        return {}
    server_args = argparse.Namespace(home=a.home, port=a.port, pack=a.asr_pack, model=a.asr_pack.name)
    with bench.Server(server_args, None):
        return {wav: transcribe(a.port, a.asr_pack.name, wav.read_bytes()) for wav in wavs}


def score(wavs: list[Path], transcripts: dict[Path, str], label: str) -> None:
    for wav in wavs:
        text, lang = TEXTS[wav.stem]
        hyp = transcripts.get(wav)
        if hyp is None:
            print(f"  {wav.stem:<10} {label}: not transcribed")
            continue
        rate = error_rate(units(text, lang), units(hyp, lang))
        print(f"  {wav.stem:<10} {label}: {'CER' if lang == 'zh' else 'WER'} {rate:.3f}  {hyp}")


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("mode", choices=("record", "compare"))
    p.add_argument("--pack", default="8bit", help=f"one of {', '.join(bench.PACKS)} or a pack directory")
    p.add_argument("--oracle", type=Path, required=True,
                   help="record: where the recording goes; compare: the recording to compare with")
    p.add_argument("--out", type=Path, help="compare: where this build's WAVs and parity.txt go")
    p.add_argument("--asr-pack", type=Path, default=ASR_PACK)
    p.add_argument("--home", type=Path, default=bench.DEFAULT_HOME, help="throwaway HOME")
    p.add_argument("--port", type=int, default=11299)
    p.add_argument("--cross-pack", action="store_true",
                   help="compare: the recording is another pack's, so the free-running streams may part")
    p.add_argument("--no-asr", action="store_true", help="skip the transcripts")
    a = p.parse_args()
    a.home = a.home.expanduser().resolve()
    real_home = Path.home().resolve()
    if a.home == real_home or a.home in real_home.parents:
        sys.exit(f"--home {a.home} is the real HOME: the bench runs under a throwaway HOME")
    a.pack = Path(a.pack if Path(a.pack).is_dir() else bench.PACKS[a.pack]).resolve()
    a.asr_pack = a.asr_pack.expanduser().resolve()
    a.oracle = a.oracle.expanduser().resolve()
    a.out = (a.out.expanduser().resolve() if a.out else a.oracle / "new") if a.mode == "compare" else a.oracle
    return a


def main() -> None:
    a = parse()
    env = {"BREEZE_MODEL": str(a.pack), **({"BREEZE_PARITY_CROSS_PACK": "1"} if a.cross_pack else {})}
    if a.mode == "record":
        a.oracle.mkdir(parents=True, exist_ok=True)
        code = live({**env, "BREEZE_PARITY_RECORD": str(a.oracle)})
        sets = [("oracle", sorted(a.oracle.glob("*.wav")))]
    else:
        a.out.mkdir(parents=True, exist_ok=True)
        code = live({**env, "BREEZE_PARITY_ORACLE": str(a.oracle), "BREEZE_PARITY_OUT": str(a.out)})
        sets = [("oracle", sorted(a.oracle.glob("*.wav"))), ("this build", sorted(a.out.glob("*.wav")))]
        if (a.out / "parity.txt").exists():
            print(a.out.joinpath("parity.txt").read_text())
    transcripts = transcriptions(a, [wav for _, wavs in sets for wav in wavs])
    print(f"\ntranscripts against the input text ({a.asr_pack.name}):")
    for label, wavs in sets:
        score(wavs, transcripts, label)
    sys.exit(code)


if __name__ == "__main__":
    main()

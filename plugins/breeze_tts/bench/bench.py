#!/usr/bin/env python3
"""Speed of `breeze_tts`: ms per 80 ms audio frame and RTF, of one build (A) or of two (A against B).

The bench runs one throwaway mlx-serve at a time, under a HOME that is never the real one and on `--port`.
A and B are two builds of the plugin, or one build each of two plugins that serve the same pack. A block
installs one dylib and no other, starts the server with one pack, checks that the server lists that pack and
nothing else, warms it up and sends every case once. The first request
compiles kernels, and the first clone loads the reference encoder. A and B alternate block by block, so both
sides see the same machine noise. Two servers that each load a pack never run at once (CLAUDE.md rule 11).

The cases are zh and en, short and long, with speaker slot S0 and seed 42. `zh_clone` clones `ref_zh.wav` and
names its transcript. `--make-ref` writes that WAV with side A, as the engine's own reading of REF_TEXT. Each
run records wall, audio seconds, RTF, ms per frame, the time to the first response byte, the server's peak
physical footprint during the request, the load average, `bytes_resident` and the serving plugin, and errors.
Ms per frame is wall / frames, and a frame is 1920 samples = 80 ms at 24 kHz. `--wav-dir` keeps the first WAV
of every case from each side, as `<side>-<case>.wav`.

    python3 bench.py --a old.dylib --b new.dylib                  # 5 blocks per side: median and range
    python3 bench.py --a new.dylib --cases zh_short --blocks 1    # one side, a quick look
    python3 bench.py --make-ref --a old.dylib                     # writes ref_zh.wav with side A

Raw runs go to `--json`. The clone reference must come from one fixed build, so the bench keeps an existing
ref_zh.wav.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
MLX_SERVE = os.environ.get("MLX_SERVE_BIN", "/Applications/MLX-Serve.app/Contents/MacOS/mlx-serve")
DEFAULT_HOME = Path(tempfile.gettempdir()) / "breeze_tts-bench-home"
PACK_PARENT = Path.home() / ".mlx-serve" / "models"
PACKS = {
    "8bit": PACK_PARENT / "mlx-community/Breeze-TTS-2-mlx-8bit",
    "4bit": PACK_PARENT / "mlx-community/Breeze-TTS-2-mlx-4bit",
    "bf16": PACK_PARENT / "mlx-community/Breeze-TTS-2-mlx",
    "gust": PACK_PARENT / "Shoof/Gust-Breeze-TTS-2-MLX-Realtime",
}
FRAME_SECONDS = 0.08
REF_TEXT = "接下來的日子，願你所做的事情都順利，也願你有時間好好休息。"
ZH_SHORT = "今天天氣真好，我們一起去散步吧！"
CASES = {
    "zh_short": {"input": ZH_SHORT, "voice": "S0"},
    "zh_long": {"input": "接下來的日子，願你所做的事情都順利，也願你有時間好好休息。有空的時候就去散步、看看書，"
                         "生活不需要一直趕路。", "voice": "S0"},
    "en_short": {"input": "Hello world, this is Breeze speaking.", "voice": "S0"},
    "en_long": {"input": "The morning train was quiet, and the fields outside the window moved past in long, slow "
                         "waves. She read a few pages, then watched the rain begin.", "voice": "S0"},
    "zh_clone": {"input": ZH_SHORT, "ref_audio": "ref_zh.wav", "ref_text": REF_TEXT},
}
WARMUP = ("zh_short", "zh_clone")
LABELS = {
    "wall_s": "wall s", "audio_s": "audio s", "rtf": "RTF", "ms_per_frame": "ms/frame",
    "first_byte_s": "first byte s", "peak_mb": "peak MB",
}


def sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def load_average() -> str:
    return " ".join(f"{v:.2f}" for v in os.getloadavg())


def listener_pid(port: int) -> int | None:
    out = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"], capture_output=True, text=True)
    pids = out.stdout.split()
    return int(pids[0]) if pids else None


def footprint_mb(pid: int) -> int | None:
    out = subprocess.run(["footprint", str(pid)], capture_output=True, text=True).stdout
    m = re.search(r"Footprint:\s+([\d.]+)\s+(B|KB|MB|GB)", out)
    if not m:
        return None
    return int(float(m.group(1)) * {"B": 1 / 2**20, "KB": 1 / 1024, "MB": 1, "GB": 1024}[m.group(2)])


class FootprintPeak:
    def __init__(self, pid: int, interval: float = 0.1):
        self.pid, self.interval, self.peak, self.stop = pid, interval, 0, threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self.stop.is_set():
            mb = footprint_mb(self.pid)
            if mb is not None:
                self.peak = max(self.peak, mb)
            self.stop.wait(self.interval)

    def __enter__(self) -> FootprintPeak:
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop.set()
        self.thread.join()


class Server:
    def __init__(self, a: argparse.Namespace, dylib: Path | None):
        self.a, self.dylib, self.proc = a, dylib, None
        a.home.mkdir(parents=True, exist_ok=True)
        self.log = (a.home / "bench-server.log").open("ab")
        self.ready_s = 0.0

    def __enter__(self) -> Server:
        a = self.a
        env = {**os.environ, "HOME": str(a.home)}
        (a.home / ".mlx-serve").mkdir(parents=True, exist_ok=True)
        (a.home / ".mlx-serve/plugins.json").write_text('{\n  "disabled" : [\n\n  ],\n  "enabled" : true\n}\n')
        # Only the side about to start is installed: two plugins can claim one pack, and an install of one does
        # not remove the other.
        for installed in (a.home / ".mlx-serve/plugins").glob("*"):
            installed.unlink()
        if listener_pid(a.port):
            sys.exit(f"refusing to start: port {a.port} already has a listener (pass --port)")
        try:
            if self.dylib is not None:
                subprocess.run([MLX_SERVE, "plugin", "install", str(self.dylib), "--yes"], env=env, check=True,
                               stdout=self.log, stderr=subprocess.STDOUT)
            start = time.perf_counter()
            self.proc = subprocess.Popen(
                [MLX_SERVE, "--serve", "--model", str(a.pack), "--host", "127.0.0.1", "--port", str(a.port)],
                env=env, stdin=subprocess.DEVNULL, stdout=self.log, stderr=subprocess.STDOUT)
            while True:
                entry = self.model_entry()
                if entry is not None and (entry.get("loaded") is True or entry.get("state") == "ready"):
                    loaded = [e.get("id") for e in self.models()]
                    if loaded != [a.model]:
                        raise RuntimeError(f"the server lists {loaded}: the bench wants {a.model} alone")
                    self.ready_s = time.perf_counter() - start
                    return self
                if self.proc.poll() is not None or time.perf_counter() - start > 180:
                    raise RuntimeError(f"the server did not serve {a.model} on port {a.port}")
                time.sleep(0.25)
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *_: object) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.log.close()

    def models(self) -> list[dict]:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.a.port}/v1/models", timeout=2) as r:
                data = json.load(r)
        except (OSError, ValueError):
            return []
        entries = data.get("data", [])
        return entries if isinstance(entries, list) else []

    def model_entry(self) -> dict | None:
        return next((e for e in self.models() if e.get("id") == self.a.model), None)


def request_body(a: argparse.Namespace, case: str) -> dict:
    fields = {"model": a.model, "response_format": "wav", "seed": 42, **CASES[case]}
    if ref := fields.get("ref_audio"):
        fields["ref_audio"] = base64.b64encode((HERE / ref).read_bytes()).decode()
    return fields


def synthesize(port: int, pid: int, body: dict, timeout: float = 900) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/audio/speech", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    run: dict = {"error": None}
    data = b""
    t0 = time.perf_counter()
    with FootprintPeak(pid) as sampler:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                first = r.read(1)
                run["first_byte_s"] = time.perf_counter() - t0
                data = first + r.read()
        except urllib.error.HTTPError as e:
            run["error"] = f"HTTP {e.code}: {e.read()[:200]!r}"
        except OSError as e:
            run["error"] = f"{type(e).__name__}: {e}"
    run.update(wall_s=time.perf_counter() - t0, peak_mb=sampler.peak, wav=data)
    try:
        with wave.open(io.BytesIO(data)) as w:
            samples, rate = w.getnframes(), w.getframerate()
    except (wave.Error, EOFError) as e:
        run["error"] = run["error"] or f"not a WAV: {e}"
        return run
    frames = samples / (rate * FRAME_SECONDS)
    run.update(frames=frames, audio_s=samples / rate, rtf=run["wall_s"] / (samples / rate) if samples else 0.0,
               ms_per_frame=run["wall_s"] / frames * 1000 if frames else 0.0)
    if samples == 0:
        run["error"] = run["error"] or "empty WAV"
    return run


def med_rng(values: list[float]) -> str:
    return f"{statistics.median(values):.4g} [{min(values):.4g}-{max(values):.4g}]" if values else "-"


def report(a: argparse.Namespace, runs: list[dict], sides: dict[str, Path]) -> None:
    print(f"pack {a.pack.name}  blocks {a.blocks}  load avg {load_average()}")
    for side, path in sides.items():
        print(f"side {side}: {path}  sha256 {sha12(path)}")
    for side in sides:
        blocks = [r for r in runs if r["side"] == side and r["case"] == "warm"]
        served = [r for r in runs if r["side"] == side and r["case"] != "warm"]
        print(f"cold start {side}: model ready {med_rng([r['ready_s'] for r in blocks])} s, first request "
              f"{med_rng([r['wall_s'] for r in blocks if r['first']])} s, idle footprint after warm-up "
              f"{med_rng([r['idle_mb'] for r in blocks])} MB; served by "
              f"{next((r['plugin'] for r in served), None)}, bytes_resident "
              f"{med_rng([r['resident_mb'] for r in served if r.get('resident_mb')])} MB")
    for case in a.case_list:
        print(f"\n{case}")
        med = {}
        for side in sides:
            rs = [r for r in runs if r["side"] == side and r["case"] == case]
            ok = [r for r in rs if r["error"] is None]
            med[side] = statistics.median([r["ms_per_frame"] for r in ok]) if ok else float("nan")
            print(f"  {side}  runs {len(rs)}  errors {len(rs) - len(ok)}  frames {med_rng([r['frames'] for r in ok])}  "
                  + "  ".join(f"{label} {med_rng([r[m] for r in ok])}" for m, label in LABELS.items()))
            for r in rs:
                if r["error"]:
                    print(f"     error: {r['error']}")
        if len(sides) == 2:
            print(f"  B/A ms per frame: {med['B'] / med['A']:.3f}")


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--make-ref", action="store_true", help="write ref_zh.wav with side A and exit")
    p.add_argument("--a", type=Path, required=True, help="dylib of side A")
    p.add_argument("--b", type=Path, help="dylib of side B, when two builds are compared")
    p.add_argument("--pack", default="8bit", help=f"one of {', '.join(PACKS)} or a pack directory")
    p.add_argument("--home", type=Path, default=DEFAULT_HOME, help="throwaway HOME")
    p.add_argument("--port", type=int, default=11299)
    p.add_argument("--blocks", type=int, default=5, help="blocks per side (a block is one server start)")
    p.add_argument("--cases", default=",".join(CASES), help="comma list")
    p.add_argument("--json", type=Path, help="write the raw runs here")
    p.add_argument("--wav-dir", type=Path, help="keep each side's first WAV of every case here")
    a = p.parse_args()
    a.home = a.home.expanduser().resolve()
    real_home = Path.home().resolve()
    if a.home == real_home or a.home in real_home.parents:
        sys.exit(f"--home {a.home} is the real HOME: the bench runs under a throwaway HOME")
    a.pack = (a.pack if Path(a.pack).is_dir() else PACKS[a.pack])
    a.pack = Path(a.pack).resolve()
    a.model = a.pack.name
    a.case_list = [c for c in a.cases.split(",") if c]
    if unknown := [c for c in a.case_list if c not in CASES]:
        sys.exit(f"no such case: {unknown}")
    a.a = a.a.expanduser().resolve()
    a.b = a.b.expanduser().resolve() if a.b else None
    a.wav_dir = a.wav_dir.expanduser().resolve() if a.wav_dir else None
    return a


def main() -> None:
    a = parse()
    sides = {"A": a.a, **({"B": a.b} if a.b else {})}
    runs: list[dict] = []

    if a.make_ref:
        if (HERE / "ref_zh.wav").exists():
            sys.exit("ref_zh.wav exists: it must come from one fixed build (delete it to remake it)")
        with Server(a, a.a):
            pid = listener_pid(a.port)
            if (warm := synthesize(a.port, pid, request_body(a, "zh_short")))["error"]:
                sys.exit(warm["error"])
            out = synthesize(a.port, pid, {"model": a.model, "response_format": "wav", "seed": 42,
                                           "input": REF_TEXT, "voice": "S0"})
        if out["error"]:
            sys.exit(out["error"])
        (HERE / "ref_zh.wav").write_bytes(out.pop("wav"))
        print(f"ref_zh.wav: {out['audio_s']:.2f} s, from sha256 {sha12(a.a)}")
        return

    if a.wav_dir:
        a.wav_dir.mkdir(parents=True, exist_ok=True)
    kept: set[tuple[str, str]] = set()
    for block in range(a.blocks):
        order = list(sides) if block % 2 == 0 else list(sides)[::-1]
        for side in order:
            with Server(a, sides[side]) as srv:
                pid = listener_pid(a.port)
                for i, case in enumerate(WARMUP):
                    r = synthesize(a.port, pid, request_body(a, case))
                    r.pop("wav")
                    runs.append({"side": side, "block": block, "case": "warm", "first": i == 0,
                                 "ready_s": srv.ready_s, "load": load_average(), **r})
                idle = footprint_mb(pid)
                for r in runs:
                    r.setdefault("idle_mb", idle)
                entry = srv.model_entry() or {}
                resident = entry.get("bytes_resident")
                resident_mb = resident / 2**20 if resident else None
                plugin = entry.get("plugin")
                for case in a.case_list:
                    r = synthesize(a.port, pid, request_body(a, case))
                    wav = r.pop("wav")
                    if a.wav_dir and not r["error"] and (side, case) not in kept:
                        (a.wav_dir / f"{side}-{case}.wav").write_bytes(wav)
                        kept.add((side, case))
                    runs.append({"side": side, "block": block, "case": case, "first": False, "idle_mb": idle,
                                 "resident_mb": resident_mb, "plugin": plugin, "ready_s": srv.ready_s,
                                 "load": load_average(), **r})
                    print(f"[{side} block {block}] {case}: {r['wall_s']:.2f} s wall, "
                          f"{r['ms_per_frame']:.0f} ms/frame" + (f"  ERROR {r['error']}" if r["error"] else ""),
                          file=sys.stderr, flush=True)
    if a.json:
        a.json.write_text(json.dumps({
            "date": time.strftime("%Y-%m-%d %H:%M"), "machine": platform.platform(),
            "cpu": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True).stdout.strip(),
            "mlx_serve": subprocess.run([MLX_SERVE, "--version"], capture_output=True, text=True).stdout,
            "sides": {s: {"path": str(p), "sha256": sha12(p)} for s, p in sides.items()},
            "pack": str(a.pack), "cases": {c: CASES[c] for c in a.case_list}, "runs": runs}, ensure_ascii=False))
    report(a, runs, sides)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""End-to-end HTTP benchmark of `breeze_tts` against mlx-audio, on the same cases.

Side 1 is a running mlx-serve that serves the pack, measured over `/v1/audio/speech`. Side 2 is mlx-audio, once
per segment through its CLI and once warm in-process. Every case sends the same `ref_audio`, `ref_text`,
`cfg_scale`, `temperature`, `top_k`, `top_p`, `repetition_penalty` and `seed` to both sides, so the wall times
and the RMS/peak of the two WAVs are comparable. The first request to side 1 is the cold one: it compiles
kernels and loads the reference encoder.

    python3 bench/bench_tts.py all       # both sides
    python3 bench/bench_tts.py serve     # side 1 only
    python3 bench/bench_tts.py audio     # side 2 only

Environment:

    BREEZE_MODEL     the local pack directory, for both sides (required)
    BENCH_TTS_HOST   mlx-serve host, default 127.0.0.1
    BENCH_TTS_PORT   mlx-serve port, default 1336
    MLX_AUDIO_PY     python of an mlx-audio venv; side 2 skips without it
    BENCH_TTS_REF_WAV / BENCH_TTS_REF_TXT   the cloning reference; default bench/ref_en.wav and its transcript
    BENCH_TTS_OUT    where the WAVs go, default bench/bench_tts_out

Side 2 skips when `BREEZE_MODEL` or `MLX_AUDIO_PY` is missing, so side 1 runs anywhere.
"""

from __future__ import annotations

import array
import base64
import http.client
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import wave

HERE = os.path.dirname(os.path.abspath(__file__))

HOST = os.environ.get("BENCH_TTS_HOST", "127.0.0.1")
PORT = int(os.environ.get("BENCH_TTS_PORT", "1336"))
SERVE_MODEL = os.environ.get("BENCH_TTS_MODEL", "mlx-community/Breeze-TTS-2-mlx-bf16")
LOCAL_MODEL = os.environ.get("BREEZE_MODEL", "")
MLX_AUDIO_PY = os.environ.get("MLX_AUDIO_PY", "")
REF_WAV = os.environ.get("BENCH_TTS_REF_WAV", os.path.join(HERE, "ref_en.wav"))
REF_TXT = os.environ.get("BENCH_TTS_REF_TXT", os.path.splitext(REF_WAV)[0] + ".txt")
OUT_DIR = os.environ.get("BENCH_TTS_OUT", os.path.join(HERE, "bench_tts_out"))
os.makedirs(OUT_DIR, exist_ok=True)

with open(REF_WAV, "rb") as f:
    REF_B64 = base64.b64encode(f.read()).decode("ascii")
with open(REF_TXT, "r", encoding="utf-8") as f:
    REF_TEXT = f.read().strip()

CASES = [
    {
        "name": "short_cfg4",
        "text": "The time is fulfilled, and the kingdom of God has drawn near to these towns.",
        "instruction": "Play this as an intimate historical storytelling opening. Keep the emotion quiet reverence.",
        "cfg_scale": 4.0,
    },
    {
        "name": "medium_cfg4",
        "text": (
            "Six days before the Passover, Jesus came to Bethany, where Lazarus was, whom Jesus had "
            "raised from the dead. So they gave a dinner for him there. Martha served, and Lazarus "
            "was one of those reclining with him at table."
        ),
        "instruction": "Play this as a warm evening gathering in Bethany. The speaker is trying to draw the listener calmly into the scene. Keep the emotion quiet anticipation.",
        "cfg_scale": 4.0,
    },
    {
        "name": "short_cfg1",
        "text": "The time is fulfilled, and the kingdom of God has drawn near to these towns.",
        "instruction": "Play this as an intimate historical storytelling opening. Keep the emotion quiet reverence.",
        "cfg_scale": 1.0,
    },
]


def wav_metrics(raw: bytes) -> dict:
    with wave.open(io.BytesIO(raw), "rb") as wf:
        rate = wf.getframerate()
        n = wf.getnframes()
        samples = array.array("h")
        samples.frombytes(wf.readframes(n))
    dur = n / float(rate)
    rms = math.sqrt(sum(s * s for s in samples) / max(1, len(samples)))
    dbfs = 20.0 * math.log10(rms / 32767.0) if rms > 0 else -99.0
    peak = max((abs(s) for s in samples), default=0) / 32767.0
    return {"dur_s": round(dur, 2), "rate": rate, "rms_dbfs": round(dbfs, 1), "peak": round(peak, 3)}


def call_mlx_serve(case: dict, out_name: str | None = None, seed: int = 11) -> dict:
    payload = {
        "model": SERVE_MODEL,
        "input": case["text"],
        "instruction": case["instruction"],
        "ref_audio": REF_B64,
        "ref_text": REF_TEXT,
        "cfg_scale": case["cfg_scale"],
        "temperature": 0.9,
        "top_k": 50,
        "top_p": 1.0,
        "repetition_penalty": 1.1,
        "seed": seed,
        "response_format": "wav",
    }
    body = json.dumps(payload).encode("utf-8")
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(HOST, PORT, timeout=600)
    conn.request("POST", "/v1/audio/speech", body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    data = resp.read()
    dt = time.perf_counter() - t0
    conn.close()
    if resp.status != 200 or not data.startswith(b"RIFF"):
        raise RuntimeError(f"HTTP {resp.status}: {data[:200]!r}")
    if out_name:
        with open(os.path.join(OUT_DIR, out_name), "wb") as f:
            f.write(data)
    m = wav_metrics(data)
    m["wall_s"] = round(dt, 2)
    m["rtf"] = round(dt / m["dur_s"], 3) if m["dur_s"] > 0 else 0.0
    return m


def run_mlx_serve_suite():
    print(f"=== 1. mlx-serve (breeze_tts, {SERVE_MODEL}) ===", flush=True)
    m0 = call_mlx_serve(CASES[0])
    print(f"cold  {CASES[0]['name']:12s}: wall={m0['wall_s']:5.2f}s  audio={m0['dur_s']:4.2f}s  RTF={m0['rtf']:.3f}  RMS={m0['rms_dbfs']} dBFS  peak={m0['peak']}", flush=True)
    for case in CASES:
        m = call_mlx_serve(case, out_name=f"serve_{case['name']}.wav")
        print(f"warm  {case['name']:12s}: wall={m['wall_s']:5.2f}s  audio={m['dur_s']:4.2f}s  RTF={m['rtf']:.3f}  RMS={m['rms_dbfs']} dBFS  peak={m['peak']}", flush=True)


def run_mlx_audio_cli(case: dict):
    with tempfile.TemporaryDirectory() as td:
        cmd = [
            MLX_AUDIO_PY, "-m", "mlx_audio.tts.generate",
            "--model", LOCAL_MODEL,
            "--text", case["text"],
            "--instruct", case["instruction"],
            "--ref_audio", REF_WAV,
            "--ref_text", REF_TEXT,
            "--cfg_scale", str(case["cfg_scale"]),
            "--audio_format", "wav",
            "--output_path", td,
            "--file_prefix", "seg",
        ]
        t0 = time.perf_counter()
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        dt = time.perf_counter() - t0
        if res.returncode != 0:
            raise RuntimeError(f"CLI exit {res.returncode}: {res.stderr.strip()[:300]}")
        with open(os.path.join(td, "seg_000.wav"), "rb") as f:
            raw = f.read()
    m = wav_metrics(raw)
    m["wall_s"] = round(dt, 2)
    m["rtf"] = round(dt / m["dur_s"], 3) if m["dur_s"] > 0 else 0.0
    return m


def run_mlx_audio_suite():
    if not LOCAL_MODEL or not os.path.isdir(LOCAL_MODEL):
        print(f"\n[SKIP mlx-audio] BREEZE_MODEL does not name a pack directory ({LOCAL_MODEL!r}).", flush=True)
        return
    if not MLX_AUDIO_PY or not os.path.exists(MLX_AUDIO_PY):
        print(f"\n[SKIP mlx-audio] MLX_AUDIO_PY does not name a python ({MLX_AUDIO_PY!r}).", flush=True)
        return
    print("\n=== 2. mlx-audio CLI (per-segment subprocess — old template) ===", flush=True)
    for case in CASES[:2]:
        m = run_mlx_audio_cli(case)
        print(f"cli   {case['name']:12s}: wall={m['wall_s']:5.2f}s  audio={m['dur_s']:4.2f}s  RTF={m['rtf']:.3f}  RMS={m['rms_dbfs']} dBFS  peak={m['peak']}", flush=True)

    print("\n=== 3. mlx-audio in-process (warm model) ===", flush=True)
    worker = r'''
import json, math, os, sys, time, wave
import numpy as np
from mlx_audio.tts import load

model_path, ref_wav, ref_text, out_dir, cases_json = sys.argv[1:6]
cases = json.loads(cases_json)
t_load0 = time.perf_counter()
model = load(model_path)
t_load = time.perf_counter() - t_load0
print(f"load  model       : wall={t_load:5.2f}s", flush=True)

for idx, case in enumerate(cases):
    t0 = time.perf_counter()
    chunks = []
    sr = 24000
    for r in model.generate(
        text=case["text"],
        instruct=case["instruction"],
        ref_audio=ref_wav,
        ref_text=ref_text,
        cfg_scale=case["cfg_scale"],
        temperature=0.9,
        top_k=50,
        top_p=1.0,
        repetition_penalty=1.1,
        seed=11,
    ):
        arr = np.asarray(r.audio, dtype=np.float32).reshape(-1)
        chunks.append(arr)
        sr = getattr(r, "sample_rate", sr)
    dt = time.perf_counter() - t0
    audio = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)
    pcm = np.clip(audio, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16)
    with wave.open(os.path.join(out_dir, f"audio_{case['name']}.wav"), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    dur = len(audio) / float(sr)
    rms = float(np.sqrt(np.mean(audio ** 2))) if len(audio) else 0.0
    dbfs = 20.0 * math.log10(rms) if rms > 0 else -99.0
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    rtf = dt / dur if dur > 0 else 0.0
    tag = "warm" if idx > 0 else "first"
    print(f"{tag:5s} {case['name']:12s}: wall={dt:5.2f}s  audio={dur:4.2f}s  RTF={rtf:.3f}  RMS={dbfs:.1f} dBFS  peak={peak:.3f}", flush=True)
'''
    res = subprocess.run(
        [MLX_AUDIO_PY, "-c", worker, LOCAL_MODEL, REF_WAV, REF_TEXT, OUT_DIR, json.dumps(CASES)],
        capture_output=True, text=True, timeout=600,
    )
    if res.stdout:
        print(res.stdout.rstrip(), flush=True)
    if res.returncode != 0:
        print(f"[mlx-audio in-process error {res.returncode}]: {res.stderr.strip()[:400]}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "serve"):
        run_mlx_serve_suite()
    if mode in ("all", "audio"):
        run_mlx_audio_suite()
    print(f"\nWAVs saved to {OUT_DIR}/ for ear-checking.")
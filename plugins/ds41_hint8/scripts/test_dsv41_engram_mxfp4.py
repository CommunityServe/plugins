"""dsv41_nvfp4_pack.py --engram-mxfp4 (fp8 Engram tables as MXFP4) at its boundary values and on a tiny pack, run as
the CLI runs it. Needs numpy, as the mode does:
<python with numpy> -m unittest discover -s scripts -p 'test_*.py'

The expected codes come from this file's own reference (exact fractions, a brute-force nearest search), not from the
converter's tables."""
import importlib.util
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from unittest import mock

import numpy as np  # the mode and these tests need it: a python3 without numpy fails them

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "dsv41_nvfp4_pack.py")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


pack = load("pack", SCRIPT)
base = load("base_tests", os.path.join(HERE, "test_dsv41_nvfp4_pack.py"))

MAG = [Fraction(x) for x in ("0", "0.5", "1", "1.5", "2", "3", "4", "6")]


def ref_e4m3(b):
    sign = -1 if b & 0x80 else 1
    e, m = (b >> 3) & 15, b & 7
    assert not (e == 15 and m == 7)
    if e == 0:
        return sign * Fraction(m, 8) * Fraction(2) ** -6
    return sign * (1 + Fraction(m, 8)) * Fraction(2) ** (e - 7)


def enc(v):
    """The e4m3 byte of the exact value `v` (a str or number); -0.0 gives 0x80."""
    if isinstance(v, str) and v.startswith("-") and Fraction(v) == 0:
        return 0x80
    f = Fraction(v)
    for b in range(256):
        if (b & 0x7F) != 0x7F and ref_e4m3(b) == f and not (f == 0 and b == 0x80):
            return b
    raise ValueError(v)


def ref_group(codes, sbyte):
    """(scale byte, [32 codes]) for one group: scale = the smallest power of two 2^X with 6 * 2^X >= amax, held at
    2^-127; each value the nearest e2m1 magnitude of |v| / 2^X, ties to the even code; the source's sign bit kept."""
    vals = [ref_e4m3(c) * Fraction(2) ** (sbyte - 127) for c in codes]
    amax = max(abs(v) for v in vals)
    if amax == 0:
        x = -127
    else:
        x = next(k for k in range(-400, 400) if 6 * Fraction(2) ** k >= amax)
        x = max(x, -127)
        if x > 127:
            raise OverflowError
    out = []
    for c, v in zip(codes, vals):
        a = abs(v) / Fraction(2) ** x
        dist = [abs(a - m) for m in MAG]
        best = min(range(8), key=lambda i: (dist[i], i % 2))
        out.append(best | (8 if c & 0x80 else 0))
    return x + 127, out


def unpack(w):
    """[n, D/2] pairs -> [n, D] codes, low nibble first."""
    return np.stack([w & 15, w >> 4], -1).reshape(w.shape[0], -1)


def one(values, sbyte=127):
    """Converts one 32-group (`values` exact, padded with zeros) at fp8 scale byte `sbyte`: (scale byte, codes)."""
    codes = [enc(v) for v in values] + [0] * (32 - len(values))
    w, s, _ = pack.engram_mxfp4(np.array([codes], np.uint8), np.array([[sbyte]], np.uint8))
    return int(s[0, 0]), unpack(w)[0].tolist(), codes


class Rounding(unittest.TestCase):
    def test_ties_round_half_to_even(self):
        # amax 6 at fp8 scale 2^0: the MXFP4 scale is 2^0, so each value is its own e2m1 input.
        s, c, codes = one(["0.25", "0.75", "1.25", "1.75", "2.5", "3.5", "5", "6"])
        self.assertEqual(s, 127)
        self.assertEqual(c[:8], [0, 2, 2, 4, 4, 6, 6, 7])
        self.assertEqual((s, c), ref_group(codes, 127))

    def test_just_off_each_tie_rounds_to_the_nearer(self):
        s, c, _ = one(["0.28125", "0.6875", "1.375", "1.625", "2.75", "3.25", "5.5", "6"])
        self.assertEqual(s, 127)
        self.assertEqual(c[:8], [1, 1, 3, 3, 5, 5, 7, 7])

    def test_largest_magnitude_6_and_no_value_clips(self):
        self.assertEqual(one(["6"])[:2], (127, [7] + [0] * 31))
        # 7: the scale moves up to 2^1 (7/2 = 3.5, a tie, to 4) rather than clip 7 to 6 at 2^0 (the OCP rule).
        self.assertEqual(one(["7"])[:2], (128, [6] + [0] * 31))
        # e4m3's largest, 448: 2^ceil(log2(448/6)) = 2^7, 448/128 = 3.5 -> 4.
        self.assertEqual(one(["448"])[:2], (134, [6] + [0] * 31))

    def test_amax_on_a_power_of_two(self):
        for amax, scale, code in (("4", 127, 6), ("8", 128, 6), ("0.5", 124, 6), ("2", 126, 6), ("256", 133, 6)):
            s, c, codes = one([amax, "0.0625"])
            self.assertEqual((s, c[0]), (scale, code), amax)
            self.assertEqual((s, c), ref_group(codes, 127), amax)
        # amax on 6 x 2^k: exactly at the top of its scale.
        for amax, scale in (("3", 126), ("12", 128), ("0.375", 123)):
            self.assertEqual(one([amax])[:2], (scale, [7] + [0] * 31), amax)

    def test_signs_mirror(self):
        pos = one(["0.25", "0.75", "1.25", "2.5", "3.5", "5", "6", "0.5"])
        neg = one(["-0.25", "-0.75", "-1.25", "-2.5", "-3.5", "-5", "-6", "-0.5"])
        self.assertEqual(pos[0], neg[0])
        self.assertEqual(neg[1][:8], [x | 8 for x in pos[1][:8]])
        # A negative value that rounds to zero, and fp8 -0, keep their sign bit.
        s, c, codes = one(["6", "-0.125", "-0"])
        self.assertEqual(c[:3], [7, 8, 8])
        self.assertEqual((s, c), ref_group(codes, 127))


class ScaleEdges(unittest.TestCase):
    def test_all_zero_group_takes_scale_byte_0(self):
        self.assertEqual(one([])[:2], (0, [0] * 32))
        self.assertEqual(one(["-0", "0"])[:2], (0, [8] + [0] * 31))

    def test_subnormal_fp8(self):
        # 2^-9, e4m3's smallest: 2^ceil(log2(2^-9 / 6)) = 2^-11, 2^-9 / 2^-11 = 4.
        s, c, codes = one(["0.001953125"])
        self.assertEqual((s, c[0]), (116, 6))
        s, c, codes = one(["0.013671875", "0.001953125", "-0.005859375"])  # 7, 1, -3 x 2^-9
        self.assertEqual((s, c), ref_group(codes, 127))

    def test_largest_e8m0(self):
        # At fp8 scale 2^127 an amax of 6 still fits (2^127 is e8m0's largest)...
        self.assertEqual(one(["6", "1"], 254)[:2], (254, [7, 2] + [0] * 30))
        # ... 6.5 needs 2^128: stopped by name, never clipped or turned into NaN (0xFF).
        with self.assertRaises(SystemExit) as e:
            one(["6.5"], 254)
        self.assertIn("passes e8m0's largest", str(e.exception))

    def test_smallest_e8m0_holds_and_values_round_toward_zero(self):
        # fp8 scale 2^-127, amax 1: the rule asks 2^-129; it holds at 2^-127, where 1 and 0.5 are e2m1 codes.
        codes = [enc("1"), enc("0.5"), enc("0.125")] + [0] * 29
        w, s, held = pack.engram_mxfp4(np.array([codes], np.uint8), np.array([[0]], np.uint8))
        self.assertEqual((int(s[0, 0]), held), (0, 1))
        self.assertEqual(unpack(w)[0, :3].tolist(), [2, 1, 0])
        self.assertEqual((int(s[0, 0]), unpack(w)[0].tolist()), ref_group(codes, 0))

    def test_nan_scale_and_nan_code_stop_by_name(self):
        with self.assertRaises(SystemExit) as e:
            one(["1"], 255)
        self.assertIn("NaN scale", str(e.exception))
        for nan in (0x7F, 0xFF):
            with self.assertRaises(SystemExit) as e:
                pack.engram_mxfp4(np.array([[nan] + [0] * 31], np.uint8), np.array([[127]], np.uint8))
            self.assertIn("NaN code", str(e.exception))


class Layout(unittest.TestCase):
    def test_random_rows_match_the_reference_low_nibble_first(self):
        rng = np.random.default_rng(7)
        codes = rng.integers(0, 256, size=(64, 256), dtype=np.uint8)
        codes[(codes & 0x7F) == 0x7F] = 0x01
        # Some groups narrow (one magnitude band), some with zeros, scales across the e8m0 range.
        codes[::5, :32] &= 0x8F
        codes[::7, 32:64] = 0
        scales = rng.integers(0, 244, size=(64, 8), dtype=np.uint8)
        w, s, _ = pack.engram_mxfp4(codes, scales)
        self.assertEqual((w.shape, s.shape), ((64, 128), (64, 8)))
        got = unpack(w)
        for r in range(64):
            for g in range(8):
                want = ref_group(codes[r, 32 * g : 32 * g + 32].tolist(), int(scales[r, g]))
                self.assertEqual((int(s[r, g]), got[r, 32 * g : 32 * g + 32].tolist()), want, (r, g))


TEXT8 = {"engram_layer_ids": [1], "engram_num_embeddings": [8], "engram_head_dim": 64}


def fp8_table(rows, dim, seed):
    rng = np.random.default_rng(seed)
    c = rng.integers(0, 256, size=(rows, dim), dtype=np.uint8)
    c[(c & 0x7F) == 0x7F] = 0x38
    s = rng.integers(110, 140, size=(rows, dim // 32), dtype=np.uint8)
    return c, s


def mx_pack(td):
    """A tiny DeepSeek checkpoint converted by the default mode: (MX dir, the table's fp8 codes and scales)."""
    src, mx = os.path.join(td, "src"), os.path.join(td, "mx")
    c, s = fp8_table(8, 64, 3)
    shards = base.own_shards({"layers.1.engram.embed.weight": ("F8_E4M3", [8, 64], c.tobytes()),
                              "layers.1.engram.embed.scale": ("F8_E8M0", [8, 2], s.tobytes())})
    base.checkpoint(src, base.OWN_QC, shards)
    with open(os.path.join(src, "config.json")) as f:
        cfg = json.load(f)
    cfg["text_config"] = TEXT8
    with open(os.path.join(src, "config.json"), "w") as f:
        json.dump(cfg, f)
    r = subprocess.run([sys.executable, "-I", SCRIPT, src, mx], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return src, mx, c, s


def mxfp4_cli(mx, dst, *extra):
    return subprocess.run([sys.executable, "-I", SCRIPT, mx, dst, "--engram-mxfp4", *extra], capture_output=True, text=True)


SHARD = "model-00002-of-00002.safetensors"


class Pack(unittest.TestCase):
    def test_tables_become_nvidias_layout_and_the_rest_is_kept(self):
        with tempfile.TemporaryDirectory() as td:
            src, mx, c, s = mx_pack(td)
            dst = os.path.join(td, "mx4")
            r = mxfp4_cli(mx, dst)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("check: every table row equals a second quantization", r.stdout)
            n, h = pack.read_header(os.path.join(dst, SHARD))
            keys = [k for k in h if k != "__metadata__"]
            # NVIDIA's 1017 layout: the table first, U8 e2m1 pairs then F8_E8M0 per 32, data 8-byte aligned.
            self.assertEqual(keys[:2], ["layers.1.engram.embed.weight", "layers.1.engram.embed.scale"])
            self.assertEqual(h[keys[0]], {"dtype": "U8", "shape": [8, 32], "data_offsets": [0, 256]})
            self.assertEqual(h[keys[1]], {"dtype": "F8_E8M0", "shape": [8, 2], "data_offsets": [256, 272]})
            self.assertEqual(h["__metadata__"]["engram_embed_quant"], "MXFP4")
            self.assertEqual((8 + n) % 8, 0)
            with open(os.path.join(dst, SHARD), "rb") as f:
                f.seek(8 + n)
                w = np.frombuffer(f.read(256), np.uint8).reshape(8, 32)
                sc = np.frombuffer(f.read(16), np.uint8).reshape(8, 2)
            for row in range(8):
                for g in range(2):
                    want = ref_group(c[row, 32 * g : 32 * g + 32].tolist(), int(s[row, g]))
                    self.assertEqual((int(sc[row, g]), unpack(w)[row, 32 * g : 32 * g + 32].tolist()), want)
            # The shard's other tensors: the MX shard's bytes.
            mn, mh = pack.read_header(os.path.join(mx, SHARD))
            for k in keys[2:]:
                self.assertEqual(h[k]["dtype"], mh[k]["dtype"])
                self.assertTrue(pack.same_bytes(os.path.join(mx, SHARD), mn, mh[k], os.path.join(dst, SHARD), n, h[k]), k)
            # config.json: the source's own (no omlx_deepseek_v41), so the runner reads the tables as NVIDIA's.
            with open(os.path.join(src, "config.json")) as f, open(os.path.join(dst, "config.json")) as g:
                self.assertEqual(json.load(g), json.load(f))
            with open(os.path.join(mx, "model.safetensors.index.json")) as f, open(os.path.join(dst, "model.safetensors.index.json")) as g:
                mi, di = json.load(f), json.load(g)
            self.assertEqual(di["weight_map"], mi["weight_map"])
            self.assertEqual(di["metadata"]["total_size"], mi["metadata"]["total_size"] - 8 * 66 + 8 * 34)
            # Every other entry: the MX pack's link, or a copy of its file.
            self.assertEqual(os.readlink(os.path.join(dst, "tokenizer.json")), os.readlink(os.path.join(mx, "tokenizer.json")))
            for e in ("model-00001-of-00002.safetensors", "model-mxfp8-scales.safetensors", "draft-vocab.txt"):
                p = os.path.join(dst, e)
                self.assertEqual(os.path.islink(p), os.path.islink(os.path.join(mx, e)), e)
                if not os.path.islink(p):
                    with open(p, "rb") as f, open(os.path.join(mx, e), "rb") as g:
                        self.assertEqual(f.read(), g.read(), e)

    def test_bounded_pieces_and_chunks_give_the_same_pack(self):
        with tempfile.TemporaryDirectory() as td:
            _, mx, _, _ = mx_pack(td)
            a, b = os.path.join(td, "a"), os.path.join(td, "b")
            self.assertEqual(mxfp4_cli(mx, a).returncode, 0)
            sizes = []
            real_r, real_w = os.preadv, os.pwrite

            def spy_r(fd, bufs, at):
                sizes.append(sum(len(x) for x in bufs))
                return real_r(fd, bufs, at)

            def spy_w(fd, data, at):
                sizes.append(len(data))
                return real_w(fd, data, at)

            with mock.patch.object(pack.os, "preadv", spy_r), mock.patch.object(pack.os, "pwrite", spy_w):
                pack.convert_engram_mxfp4(mx, b, workers=1, chunk_rows=3, limit=7)
            pack.check_engram_mxfp4(mx, b, workers=1, chunk_rows=2, limit=7, sample=4)
            self.assertTrue(sizes and max(sizes) <= 7, max(sizes))
            with open(os.path.join(a, SHARD), "rb") as f, open(os.path.join(b, SHARD), "rb") as g:
                self.assertEqual(f.read(), g.read())

    def test_a_changed_table_byte_fails_the_check(self):
        with tempfile.TemporaryDirectory() as td:
            _, mx, _, _ = mx_pack(td)
            dst = os.path.join(td, "mx4")
            self.assertEqual(mxfp4_cli(mx, dst).returncode, 0)
            n, h = pack.read_header(os.path.join(dst, SHARD))
            with open(os.path.join(dst, SHARD), "r+b") as f:
                f.seek(8 + n + 5 * 32 + 3)
                b = f.read(1)[0]
                f.seek(8 + n + 5 * 32 + 3)
                f.write(bytes([b ^ 0x10]))
            r = mxfp4_cli(mx, dst, "--check")
            self.assertNotEqual(r.returncode, 0)
            self.assertTrue("differ" in r.stderr or "the rule gives" in r.stderr, r.stderr)

    def test_a_failed_table_check_leaves_no_marker(self):
        # One byte of each written chunk flipped (only when `write` is set, so the check reads what it would compare
        # against): the check fails, and the marker never reaches DST.
        real = pack._chunk_put

        def flip(job, arrs, held):
            if job[9]:
                a = np.array(arrs[0], copy=True)
                a.reshape(-1).view(np.uint8)[0] ^= 1
                arrs = [a] + list(arrs[1:])
            return real(job, arrs, held)

        with tempfile.TemporaryDirectory() as td:
            _, mx, _, _ = mx_pack(td)
            dst = os.path.join(td, "mx4")
            with mock.patch.object(pack, "_chunk_put", flip):
                with self.assertRaises(SystemExit):
                    pack.run_table_mode(mx, dst, pack.FORMATS["mxfp4"], workers=1)
            self.assertFalse(os.path.lexists(os.path.join(dst, pack.SIDE)))

    def test_refusals_by_name(self):
        with tempfile.TemporaryDirectory() as td:
            src, mx, _, _ = mx_pack(td)
            dst = os.path.join(td, "mx4")
            os.makedirs(dst)
            r = mxfp4_cli(mx, dst)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("exists", r.stderr)
            # The unconverted source has no fp8 table entry in config.json.
            r = mxfp4_cli(src, os.path.join(td, "x"))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("no omlx_deepseek_v41.engram_tables", r.stderr)
            self.assertFalse(os.path.lexists(os.path.join(td, "x")))


if __name__ == "__main__":
    unittest.main()

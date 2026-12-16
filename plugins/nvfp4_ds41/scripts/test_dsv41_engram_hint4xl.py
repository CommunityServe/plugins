"""dsv41_nvfp4_pack.py --engram-hint4xl (fp8 Engram tables as HINT4XL rows), run as the CLI runs it. Needs numpy, as
the mode does. With DSV41_TNX_QUANTIZE=<TurboNAX 563e843 tools/quantize> set, the rows are also checked against
TurboNAX's own quantizer (the one the format comparison used), value for value; DSV41_HINT4XL_FIXTURE_OUT=<dir> also
writes a converted tiny pack and its decoded rows for the runner's reader test (src/pack_test.zig)."""
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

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


def fp8_rows(n, seed, lo=110, hi=140):
    rng = np.random.default_rng(seed)
    c = rng.integers(0, 256, size=(n, 256), dtype=np.uint8)
    c[(c & 0x7F) == 0x7F] = 0x38
    s = rng.integers(lo, hi, size=(n, 8), dtype=np.uint8)
    return c, s


def gauss_rows(n, seed):
    """Engram-like fp8 rows: N(0, 0.01) values, each 32-group at the e8m0 scale that puts its largest under 448, every
    value the nearest e4m3 code."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.01, size=(n, 8, 32))
    amax = np.abs(x).max(-1)
    e = np.ceil(np.log2(amax / 448.0)).astype(np.int64)
    s = (e + 127).astype(np.uint8)
    vals = np.array([float(pack.e4m3_exact(b)) if (b & 0x7F) != 0x7F else np.nan for b in range(256)])
    order = np.argsort(np.nan_to_num(vals, nan=1e9))[:254]
    sv = vals[order]
    y = x / np.ldexp(1.0, e)[..., None]
    k = np.clip(np.searchsorted(sv, y), 1, len(sv) - 1)
    pick = np.where(np.abs(sv[k - 1] - y) <= np.abs(sv[k] - y), k - 1, k)
    return order[pick].astype(np.uint8).reshape(n, 256), s


def boundary_rows():
    """Rows at the quantizer's edges: one value alone, all values equal, alternating signs, fp8 subnormals only, a
    spike over small values, and the e8m0 scale low and high."""
    rows, scales = [], []
    one = np.zeros(256, np.uint8)
    one[37] = 0x38  # 1.0
    rows.append(one); scales.append([127] * 8)
    rows.append(np.full(256, 0x40, np.uint8)); scales.append([127] * 8)  # all 2.0
    alt = np.where(np.arange(256) % 2 == 0, 0x30, 0xB0).astype(np.uint8)  # +-0.5
    rows.append(alt); scales.append([127] * 8)
    rows.append((np.arange(256) % 7 + 1).astype(np.uint8)); scales.append([127] * 8)  # e4m3 subnormals 1..7 x 2^-9
    spike = np.full(256, 0x08, np.uint8)  # 2^-6
    spike[200] = 0x7E  # 448
    rows.append(spike); scales.append([127] * 8)
    c, _ = fp8_rows(2, 5)
    rows.extend(c); scales.extend([[20] * 8, [200] * 8])
    return np.stack(rows), np.array(scales, np.uint8)


def decoded(rows):
    return (pack.hint4xl_decode(rows).astype(np.uint32) << 16).view(np.float32)


class Format(unittest.TestCase):
    def test_table_is_g16_m8_v1(self):
        t = pack.h4xl_tables()
        self.assertEqual(hashlib.sha256(t["lut"].tobytes()).hexdigest(), pack.H4XL_LUT_SHA256)
        self.assertEqual(t["lut"].shape, (256, 16))

    def test_row_layout_codes_low_nibble_first_one_selector_byte_a_group_scale_last(self):
        lut = pack.h4xl_tables()["lut"]
        row = np.zeros((1, 148), np.uint8)
        row[0, :128] = [(2 * (b % 8)) | ((2 * (b % 8) + 1) << 4) for b in range(128)]
        sel = [(g * 17 + 3) % 256 for g in range(16)]
        row[0, 128:144] = sel
        row[0, 144:148] = np.frombuffer(np.float32(0.25).tobytes(), np.uint8)
        v = decoded(row)[0]
        for g in range(16):
            np.testing.assert_array_equal(v[16 * g:16 * g + 16], lut[sel[g]].astype(np.float32) * 0.25)

    def test_decode_rounds_each_value_to_bf16_ties_to_even(self):
        lut = pack.h4xl_tables()["lut"]
        r, c = next((r, c) for r in range(256) for c in range(16) if abs(int(lut[r, c])) in (2, 4, 8, 16, 32, 64))
        level = float(abs(int(lut[r, c])))
        sign = 1.0 if lut[r, c] > 0 else -1.0
        for prod, want in ((1 + 2 ** -8, 1.0), (1 + 3 * 2 ** -8, 1 + 2 ** -6), (1 + 2 ** -8 + 2 ** -20, 1 + 2 ** -7)):
            row = np.zeros((1, 148), np.uint8)
            row[0, 0] = c
            row[0, 128:144] = r
            row[0, 144:148] = np.frombuffer(np.float32(prod / level).tobytes(), np.uint8)
            self.assertEqual(float(decoded(row)[0, 0]), sign * want)

    def test_each_row_scale_is_the_least_squares_fit_of_its_levels(self):
        c, s = gauss_rows(64, 11)
        rows = pack.engram_hint4xl(c, s)
        lut = pack.h4xl_tables()["lut"]
        idx = np.empty((64, 256), np.intp)
        idx[:, 0::2] = rows[:, :128] & 15
        idx[:, 1::2] = rows[:, :128] >> 4
        q = lut[np.repeat(rows[:, 128:144].astype(np.intp), 16, axis=1), idx].astype(np.float32)
        b, q = pack.fp8_rows(c, s).reshape(64, 16, 16), q.reshape(64, 16, 16)
        h = np.ones((1, 16, 16), np.float32)
        want = np.maximum(np.sum(h * b * q, axis=(1, 2), dtype=np.float64) / np.maximum(np.sum(h * q * q, axis=(1, 2), dtype=np.float64), 1e-20), 1e-20).astype(np.float32)
        got = np.ascontiguousarray(rows[:, 144:148]).view("<f4").reshape(64)
        np.testing.assert_array_equal(got, want)

    def test_rows_are_within_the_comparisons_error(self):
        c, s = gauss_rows(512, 3)
        x = pack.fp8_rows(c, s).astype(np.float64)
        v = decoded(pack.engram_hint4xl(c, s)).astype(np.float64)
        rel = ((v - x) ** 2).sum(1) / (x * x).sum(1)
        self.assertLess(float(rel.max()), 0.02)
        # The comparison's raw SQNR on 1214's rows was 24.85 dB.
        self.assertGreater(10 * np.log10((x * x).sum() / ((v - x) ** 2).sum()), 20.0)

    def test_nan_code_and_nan_scale_stop_by_name(self):
        c, s = fp8_rows(2, 1)
        c[1, 3] = 0xFF
        with self.assertRaises(SystemExit) as e:
            pack.engram_hint4xl(c, s)
        self.assertIn("NaN code", str(e.exception))
        c, s = fp8_rows(2, 1)
        s[0, 0] = 255
        with self.assertRaises(SystemExit) as e:
            pack.engram_hint4xl(c, s)
        self.assertIn("NaN scale", str(e.exception))


class TurboNAXReference(unittest.TestCase):
    """The vendored quantizer against TurboNAX's (563e843 quantize_ple_ngram), selector, scale and value for value."""

    def test_rows_equal_turbonax_rtn(self):
        tnx = os.environ.get("DSV41_TNX_QUANTIZE")
        if not tnx:
            self.skipTest("DSV41_TNX_QUANTIZE (TurboNAX 563e843 tools/quantize) not set")
        sys.path.insert(0, tnx)
        try:
            import quantize_ple_ngram as qpn
            from formats.common import bf16_round
        finally:
            sys.path.remove(tnx)
        fmt = qpn.fmt_of("hint4xl")
        self.assertEqual(fmt.lut_sha256, pack.H4XL_LUT_SHA256)
        self.assertEqual(tuple(qpn.RTN_ALPHAS), pack.H4XL_RTN_ALPHAS)
        bc, bs = boundary_rows()
        rc, rs = gauss_rows(256, 7)
        uc, us = fp8_rows(64, 9)
        c, s = np.concatenate([bc, rc, uc]), np.concatenate([bs, rs, us])
        n = len(c)
        rows = pack.engram_hint4xl(c, s)
        b = pack.fp8_rows(c, s).reshape(n, 16, 16)
        q, m, sc = qpn._scale_search(b, np.ones((1, 16, 16), np.float32), qpn.RTN_ALPHAS, fmt)
        want = (bf16_round((sc.reshape(n, 1).astype(np.float32) * q.reshape(n, 256)).astype(np.float32)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        np.testing.assert_array_equal(rows[:, 128:144], m.astype(np.uint8))
        np.testing.assert_array_equal(np.ascontiguousarray(rows[:, 144:148]).view("<f4").reshape(n), sc.reshape(n))
        np.testing.assert_array_equal(pack.hint4xl_decode(rows), want)


class GPURounder(unittest.TestCase):
    """--gpu: TurboNAX's Metal rounder (gpu_lut.pack_lut_b256f_gpu) against the CPU rounder. Both minimise the same
    error with the same search; the GPU sums in f32 where the CPU sums in f64, so a row may land on another near-equal
    choice (a tie-break, a last-bit scale): every row's error must equal the CPU row's within 1e-3 relative."""

    def test_fp8_rows32_equals_fp8_rows_bit_for_bit(self):
        bc, bs = boundary_rows()
        gc, gs = gauss_rows(512, 21)
        uc, us = fp8_rows(128, 22, lo=0, hi=255)
        for c, s in ((bc, bs), (gc, gs), (uc, us)):
            a = pack.fp8_rows(c, s)
            b = pack.fp8_rows32(c, s)
            np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))

    def test_gpu_rows_match_the_cpu_rows_error_for_error(self):
        tnx = os.environ.get("DSV41_TNX_QUANTIZE")
        if not tnx:
            self.skipTest("DSV41_TNX_QUANTIZE (TurboNAX tools/quantize) not set")
        bc, bs = boundary_rows()
        gc, gs = gauss_rows(4096, 23)
        c, s = np.concatenate([bc[:5], gc]), np.concatenate([bs[:5], gs])
        pack.use_gpu(tnx)
        try:
            g = pack.engram_hint4xl_gpu(c, s)
        finally:
            pack._GPU = None
        cpu = pack.engram_hint4xl(c, s)
        x = pack.fp8_rows(c, s).astype(np.float64)
        eg = ((decoded(g).astype(np.float64) - x) ** 2).sum(1)
        ec = ((decoded(cpu).astype(np.float64) - x) ** 2).sum(1)
        same = (g == cpu).all(1)
        print(f"\n[gpu-vs-cpu] {int(same.sum())} of {len(c)} rows byte-identical; selectors differ in "
              f"{int((g[:, 128:144] != cpu[:, 128:144]).any(1).sum())}, scales in {int((g[:, 144:] != cpu[:, 144:]).any(1).sum())}, "
              f"codes in {int((g[:, :128] != cpu[:, :128]).any(1).sum())}; worst error ratio {float((eg / np.maximum(ec, 1e-300)).max()):.6f}")
        rel = np.abs(eg - ec) / np.maximum(ec, 1e-300)
        self.assertLessEqual(float(rel.max()), 1e-3)
        self.assertGreater(float(same.mean()), 0.5)


TEXT256 = {"engram_layer_ids": [1], "engram_num_embeddings": [8], "engram_head_dim": 256}
SHARD = "model-00002-of-00002.safetensors"


def mx_pack(td):
    src, mx = os.path.join(td, "src"), os.path.join(td, "mx")
    c, s = gauss_rows(8, 3)
    shards = base.own_shards({"layers.1.engram.embed.weight": ("F8_E4M3", [8, 256], c.tobytes()),
                              "layers.1.engram.embed.scale": ("F8_E8M0", [8, 8], s.tobytes())})
    base.checkpoint(src, base.OWN_QC, shards)
    with open(os.path.join(src, "config.json")) as f:
        cfg = json.load(f)
    cfg["text_config"] = TEXT256
    with open(os.path.join(src, "config.json"), "w") as f:
        json.dump(cfg, f)
    r = subprocess.run([sys.executable, "-I", SCRIPT, src, mx], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return src, mx, c, s


def cli(mx, dst, *extra):
    return subprocess.run([sys.executable, "-I", SCRIPT, mx, dst, "--engram-hint4xl", *extra], capture_output=True, text=True)


class Pack(unittest.TestCase):
    def test_tables_become_hint4xl_rows_and_the_rest_is_kept(self):
        with tempfile.TemporaryDirectory() as td:
            src, mx, c, s = mx_pack(td)
            dst = os.path.join(td, "h4")
            r = cli(mx, dst)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("check: every table row equals a second quantization", r.stdout)
            n, h = pack.read_header(os.path.join(dst, SHARD))
            keys = [k for k in h if k != "__metadata__"]
            self.assertEqual(keys[0], "layers.1.engram.embed.hint4xl")
            self.assertEqual(h[keys[0]], {"dtype": "U8", "shape": [8, 148], "data_offsets": [0, 1184]})
            self.assertNotIn("layers.1.engram.embed.weight", h)
            self.assertNotIn("layers.1.engram.embed.scale", h)
            self.assertEqual(h["__metadata__"]["engram_embed_quant"], "HINT4XL")
            self.assertEqual((8 + n) % 8, 0)
            with open(os.path.join(dst, SHARD), "rb") as f:
                f.seek(8 + n)
                rows = np.frombuffer(f.read(1184), np.uint8).reshape(8, 148)
            np.testing.assert_array_equal(rows, pack.engram_hint4xl(c, s))
            with open(os.path.join(dst, "model.safetensors.index.json")) as f, open(os.path.join(mx, "model.safetensors.index.json")) as g:
                di, mi = json.load(f), json.load(g)
            self.assertEqual(di["weight_map"]["layers.1.engram.embed.hint4xl"], SHARD)
            self.assertNotIn("layers.1.engram.embed.weight", di["weight_map"])
            self.assertNotIn("layers.1.engram.embed.scale", di["weight_map"])
            self.assertEqual(di["metadata"]["total_size"], mi["metadata"]["total_size"] - 8 * 264 + 8 * 148)
            with open(os.path.join(src, "config.json")) as f, open(os.path.join(dst, "config.json")) as g:
                self.assertEqual(json.load(g), json.load(f))
            out = os.environ.get("DSV41_HINT4XL_FIXTURE_OUT")
            if out:
                # The runner's reader test (src/pack_test.zig): this pack and its rows decoded here, f32 row-major.
                shutil.copytree(dst, os.path.join(out, "pack"), symlinks=True)
                decoded(rows).astype("<f4").tofile(os.path.join(out, "expected.f32"))

    def test_a_changed_row_fails_the_check(self):
        with tempfile.TemporaryDirectory() as td:
            _, mx, _, _ = mx_pack(td)
            dst = os.path.join(td, "h4")
            self.assertEqual(cli(mx, dst).returncode, 0)
            n, _ = pack.read_header(os.path.join(dst, SHARD))
            with open(os.path.join(dst, SHARD), "r+b") as f:
                f.seek(8 + n + 3 * 148 + 130)
                b = f.read(1)[0]
                f.seek(8 + n + 3 * 148 + 130)
                f.write(bytes([b ^ 1]))
            r = cli(mx, dst, "--check")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("differ", r.stderr)

    def test_the_check_requantizes_each_tables_first_and_last_chunk_and_every_nth(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as td:
            _, mx, _, _ = mx_pack(td)
            dst = os.path.join(td, "h4")
            self.assertEqual(cli(mx, dst).returncode, 0)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                pack.check_engram(mx, dst, pack.FORMATS["hint4xl"], workers=1, chunk_rows=2, recheck_every=3)
            self.assertIn("table rows (", out.getvalue())
            self.assertNotIn("every table row", out.getvalue())
            # 8 rows in chunks of 2: chunks 0 and 3 always, then every 3rd from the seeded start.
            start = __import__("random").Random(2468).randrange(3)
            want = sorted({0, 3} | set(range(start, 4, 3)))
            self.assertIn(f"{2 * len(want)} table rows ({len(want)} chunks", out.getvalue())

    def test_a_failed_table_check_leaves_no_marker(self):
        # One byte of each written chunk flipped (only when `write` is set, so the check reads what it would compare
        # against): the check fails, and the marker never reaches DST.
        from unittest import mock
        real = pack._chunk_put

        def flip(job, arrs, held):
            if job[9]:
                a = np.array(arrs[0], copy=True)
                a.reshape(-1).view(np.uint8)[0] ^= 1
                arrs = [a] + list(arrs[1:])
            return real(job, arrs, held)

        with tempfile.TemporaryDirectory() as td:
            _, mx, _, _ = mx_pack(td)
            dst = os.path.join(td, "h4")
            with mock.patch.object(pack, "_chunk_put", flip):
                with self.assertRaises(SystemExit):
                    pack.run_table_mode(mx, dst, pack.FORMATS["hint4xl"], workers=1)
            self.assertFalse(os.path.lexists(os.path.join(dst, pack.SIDE)))

    def test_a_source_without_its_marker_or_with_a_partial_one_stops_by_name(self):
        with tempfile.TemporaryDirectory() as td:
            _, mx, _, _ = mx_pack(td)
            side, part = os.path.join(mx, pack.SIDE), os.path.join(mx, pack.SIDE_PARTIAL)
            os.rename(side, os.path.join(td, "side"))
            with self.assertRaises(SystemExit) as e:
                pack.convert_engram(mx, os.path.join(td, "a"), pack.FORMATS["hint4xl"], workers=1)
            self.assertIn(pack.SIDE, str(e.exception))
            self.assertFalse(os.path.lexists(os.path.join(td, "a")))
            os.rename(os.path.join(td, "side"), side)
            shutil.copyfile(side, part)
            with self.assertRaises(SystemExit) as e:
                pack.convert_engram(mx, os.path.join(td, "b"), pack.FORMATS["hint4xl"], workers=1)
            self.assertIn(pack.SIDE_PARTIAL, str(e.exception))
            self.assertFalse(os.path.lexists(os.path.join(td, "b")))

    def test_a_dst_on_another_volume_stops_by_name_unless_full_copies_are_accepted(self):
        with tempfile.TemporaryDirectory() as td:
            _, mx, _, _ = mx_pack(td)
            dst = os.path.join(td, "h4")
            real = pack.volume_of
            # MX_DIR's files on another device than DST's folder (the test has one volume; the converter reads it here).
            pack.volume_of = lambda p: real(p) + (1 if os.path.realpath(p).startswith(os.path.realpath(mx) + os.sep) else 0)
            try:
                with self.assertRaises(SystemExit) as e:
                    pack.main([mx, dst, "--engram-hint4xl"])
                self.assertIn("not on the volume of", str(e.exception.code))
                self.assertFalse(os.path.lexists(dst))
                pack.main([mx, dst, "--engram-hint4xl", "--copy-across-volumes"])
                self.assertTrue(os.path.isfile(os.path.join(dst, pack.SIDE)))
            finally:
                pack.volume_of = real

    def test_a_table_that_is_not_256_wide_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            mxp = load("mx4_tests", os.path.join(HERE, "test_dsv41_engram_mxfp4.py"))
            _, mx, _, _ = mxp.mx_pack(td)  # head_dim 64
            r = cli(mx, os.path.join(td, "h4"))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("HINT4XL rows are 256 values", r.stderr)
            self.assertFalse(os.path.lexists(os.path.join(td, "h4")))


if __name__ == "__main__":
    unittest.main()

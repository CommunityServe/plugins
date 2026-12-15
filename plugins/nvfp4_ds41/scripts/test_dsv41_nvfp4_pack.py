"""dsv41_nvfp4_pack.py on tiny checkpoints, run as the CLI runs it (stdlib only, CPU):
python3 -m unittest discover -s scripts -p 'test_*.py'"""
import importlib.util
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dsv41_nvfp4_pack.py")
# DeepSeek's own config (deepseek-ai/DeepSeek-V4.1-Flash-1214's quantization_config) and NVIDIA's ModelOpt one.
OWN_QC = {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [32, 32], "scale_fmt": "ue8m0", "expert_dtype": "fp4"}
NV_QC = {"quant_method": "fp8", "expert_dtype": "fp4", "producer": {"name": "modelopt", "version": "dsv4-nvfp4-experts"}}
TEXT = {"engram_layer_ids": [1], "engram_num_embeddings": [4], "engram_head_dim": 64}


def pattern(n, seed):
    return bytes((i * 37 + seed) % 256 for i in range(n))


def write_shard(path, tensors):
    """`tensors` {name: (dtype, shape, bytes)} as one safetensors file."""
    hdr, body = {}, bytearray()
    for k, (dt, shape, data) in tensors.items():
        hdr[k] = {"dtype": dt, "shape": shape, "data_offsets": [len(body), len(body) + len(data)]}
        body += data
    raw = json.dumps(hdr, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw + body)


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def checkpoint(root, qc, shards):
    """A checkpoint in `root`: config.json, the shards {file: tensors}, the index, a tokenizer file."""
    os.makedirs(root)
    with open(os.path.join(root, "config.json"), "w") as f:
        json.dump({"model_type": "deepseek_v41", "quantization_config": qc, "text_config": TEXT}, f)
    wm = {}
    for name, tensors in shards.items():
        write_shard(os.path.join(root, name), tensors)
        wm.update({k: name for k in tensors})
    with open(os.path.join(root, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": wm}, f)
    with open(os.path.join(root, "tokenizer.json"), "w") as f:
        f.write("{}")


def fp8_linear(base, out, inn, seed):
    return {base + ".weight": ("F8_E4M3", [out, inn], pattern(out * inn, seed)),
            base + ".scale": ("F8_E8M0", [-(-out // 32), inn // 32], pattern(-(-out // 32) * (inn // 32), seed + 1))}


def own_engram(layer, seed):
    return {f"layers.{layer}.engram.embed.weight": ("F8_E4M3", [4, 64], pattern(256, seed)),
            f"layers.{layer}.engram.embed.scale": ("F8_E8M0", [4, 2], bytes(range(120, 128)))}


def own_shards(engram):
    """DeepSeek's own layout: an fp8 linear and an MXFP4 routed expert in shard 1, the Engram table (`engram`) and
    its fp8 wkv in shard 2."""
    s1 = {**fp8_linear("layers.0.attn.wq_a", 64, 64, 3),
          "layers.0.ffn.experts.0.w1.weight": ("I8", [64, 32], pattern(2048, 5)),
          "layers.0.ffn.experts.0.w1.scale": ("F8_E8M0", [64, 2], pattern(128, 7)),
          "layers.0.attn_norm.weight": ("BF16", [64], pattern(128, 9))}
    s2 = {**engram, **fp8_linear("layers.1.engram.wkv", 32, 64, 11)}
    return {"model-00001-of-00002.safetensors": s1, "model-00002-of-00002.safetensors": s2}


def convert(src, dst):
    return subprocess.run([sys.executable, "-I", SCRIPT, src, dst], capture_output=True, text=True)


class OwnCheckpoint(unittest.TestCase):
    def test_engram_tables_keep_fp8_and_config_names_them(self):
        with tempfile.TemporaryDirectory() as td:
            src, dst = os.path.join(td, "src"), os.path.join(td, "dst")
            checkpoint(src, OWN_QC, own_shards(own_engram(1, 13)))
            r = convert(src, dst)
            self.assertEqual(r.returncode, 0, r.stderr)
            shard = "model-00002-of-00002.safetensors"
            sh, dh = read_header(os.path.join(src, shard)), read_header(os.path.join(dst, shard))
            for k in ("layers.1.engram.embed.weight", "layers.1.engram.embed.scale"):
                self.assertEqual(dh[k], sh[k], k)
            cp = os.path.join(dst, "config.json")
            self.assertFalse(os.path.islink(cp))
            with open(os.path.join(src, "config.json")) as f:
                want = json.load(f)
            want["omlx_deepseek_v41"] = {"version": 1, "engram_tables": {"language_model.layers.1.engram.embed": {
                "weight_file": shard, "weight_key": "layers.1.engram.embed.weight", "scale_file": shard,
                "scale_key": "layers.1.engram.embed.scale", "bias_key": None, "bits": None, "group_size": None}}}
            with open(cp) as f:
                self.assertEqual(json.load(f), want)
            self.assertIn("check: 1 fp8 Engram tables kept", r.stdout)
            # No NVFP4 experts, so no globals side shard; the rest of the folder still links to the source.
            self.assertFalse(os.path.lexists(os.path.join(dst, "model-expert-scales.safetensors")))
            self.assertTrue(os.path.islink(os.path.join(dst, "tokenizer.json")))

    def test_a_table_split_over_two_shards_stops_by_name(self):
        with tempfile.TemporaryDirectory() as td:
            src, dst = os.path.join(td, "src"), os.path.join(td, "dst")
            shards = own_shards({})
            t = own_engram(1, 13)
            shards["model-00001-of-00002.safetensors"]["layers.1.engram.embed.scale"] = t["layers.1.engram.embed.scale"]
            shards["model-00002-of-00002.safetensors"]["layers.1.engram.embed.weight"] = t["layers.1.engram.embed.weight"]
            checkpoint(src, OWN_QC, shards)
            r = convert(src, dst)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("layers.1.engram.embed: weight and scale not both in", r.stderr)

    def test_a_config_layer_without_its_table_stops_by_name(self):
        with tempfile.TemporaryDirectory() as td:
            src, dst = os.path.join(td, "src"), os.path.join(td, "dst")
            checkpoint(src, OWN_QC, own_shards(own_engram(2, 13)))
            r = convert(src, dst)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("Engram tables for layers [2], config.json names [1]", r.stderr)


class ModelOptCheckpoint(unittest.TestCase):
    def test_engram_tables_relabel_and_config_links_as_before(self):
        with tempfile.TemporaryDirectory() as td:
            src, dst = os.path.join(td, "src"), os.path.join(td, "dst")
            e = "layers.0.ffn.experts.0.w1"
            s1 = {**fp8_linear("layers.0.attn.wq_a", 64, 64, 3),
                  e + ".weight": ("U8", [32, 32], pattern(1024, 5)),
                  e + ".weight_scale": ("F8_E4M3", [32, 4], bytes([0x38] * 128)),
                  e + ".weight_scale_2": ("F32", [], struct.pack("<f", 0.5)),
                  e + ".input_scale": ("F32", [], struct.pack("<f", 1.0))}
            # NVIDIA's mxfp4 Engram table: e2m1 pairs [rows, head_dim/2] beside an F8_E8M0 scale per 32.
            s2 = {"layers.1.engram.embed.weight": ("U8", [4, 32], pattern(128, 13)),
                  "layers.1.engram.embed.scale": ("F8_E8M0", [4, 2], bytes(range(120, 128)))}
            checkpoint(src, NV_QC, {"model-00001-of-00002.safetensors": s1, "model-00002-of-00002.safetensors": s2})
            r = convert(src, dst)
            self.assertEqual(r.returncode, 0, r.stderr)
            dh = read_header(os.path.join(dst, "model-00002-of-00002.safetensors"))
            self.assertEqual(dh["layers.1.engram.embed.weight"]["dtype"], "U8")
            self.assertEqual(dh["layers.1.engram.embed.scale"]["dtype"], "U8")
            self.assertEqual(os.readlink(os.path.join(dst, "config.json")), os.path.join(src, "config.json"))
            self.assertTrue(os.path.isfile(os.path.join(dst, "model-expert-scales.safetensors")))


def load_pack():
    spec = importlib.util.spec_from_file_location("pack", SCRIPT)
    pack = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pack)
    return pack


MARKER = "model-mxfp8-scales.safetensors"


class Marker(unittest.TestCase):
    """The plugin claims a pack by the side shard (`MARKER`): it appears only once the check passed."""

    def test_a_failed_check_leaves_no_marker_even_over_a_finished_pack(self):
        pack = load_pack()
        with tempfile.TemporaryDirectory() as td:
            src, dst = os.path.join(td, "src"), os.path.join(td, "dst")
            checkpoint(src, OWN_QC, own_shards(own_engram(1, 13)))
            r = convert(src, dst)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue(os.path.isfile(os.path.join(dst, MARKER)))

            def planted(*a, **k):
                raise SystemExit("planted: the check fails")

            pack.check = planted
            # A run into the finished pack whose check fails: the old marker is gone, the new one never took its name.
            with self.assertRaises(SystemExit):
                pack.main([src, dst])
            self.assertFalse(os.path.lexists(os.path.join(dst, MARKER)))
            # The same into a new DST.
            dst2 = os.path.join(td, "dst2")
            with self.assertRaises(SystemExit):
                pack.main([src, dst2])
            self.assertFalse(os.path.lexists(os.path.join(dst2, MARKER)))


class Cli(unittest.TestCase):
    def test_an_unknown_flag_stops_by_name(self):
        with tempfile.TemporaryDirectory() as td:
            src, dst = os.path.join(td, "src"), os.path.join(td, "dst")
            checkpoint(src, OWN_QC, own_shards(own_engram(1, 13)))
            r = subprocess.run([sys.executable, "-I", SCRIPT, src, dst, "--experts-nvfp4"], capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("--experts-nvfp4: not a flag of this converter", r.stderr)
            self.assertFalse(os.path.lexists(os.path.join(dst, MARKER)))

    def test_a_dst_on_another_volume_stops_by_name_unless_full_copies_are_accepted(self):
        pack = load_pack()
        with tempfile.TemporaryDirectory() as td:
            src, dst = os.path.join(td, "src"), os.path.join(td, "dst")
            checkpoint(src, OWN_QC, own_shards(own_engram(1, 13)))
            real = pack.volume_of
            # SRC's shards on another device than DST's folder (the test has one volume; the converter reads it here).
            pack.volume_of = lambda p: real(p) + (1 if os.path.realpath(p).startswith(os.path.realpath(src) + os.sep) else 0)
            with self.assertRaises(SystemExit) as e:
                pack.main([src, dst])
            self.assertIn("not on the volume of", str(e.exception.code))
            self.assertFalse(os.path.lexists(dst))
            pack.main([src, dst, "--copy-across-volumes"])
            self.assertTrue(os.path.isfile(os.path.join(dst, MARKER)))

    def test_a_dst_that_is_src_or_inside_it_stops_by_name_and_keeps_the_source(self):
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "src")
            checkpoint(src, OWN_QC, own_shards(own_engram(1, 13)))
            shard = os.path.join(src, "model-00002-of-00002.safetensors")
            before = open(shard, "rb").read()
            for dst in (src, os.path.join(src, "mx")):
                r = convert(src, dst)
                self.assertNotEqual(r.returncode, 0, dst)
                self.assertIn("or inside it; the converter writes DST entry by entry", r.stderr)
                self.assertEqual(open(shard, "rb").read(), before)
                self.assertFalse(os.path.lexists(os.path.join(src, MARKER)))

    def test_a_check_of_a_dst_holding_only_the_partial_marker_stops_by_name(self):
        with tempfile.TemporaryDirectory() as td:
            src, dst = os.path.join(td, "src"), os.path.join(td, "dst")
            checkpoint(src, OWN_QC, own_shards(own_engram(1, 13)))
            self.assertEqual(convert(src, dst).returncode, 0)
            os.rename(os.path.join(dst, MARKER), os.path.join(dst, MARKER + ".partial"))
            r = subprocess.run([sys.executable, "-I", SCRIPT, src, dst, "--check"], capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn(f"holds {MARKER}.partial and no {MARKER}: its conversion did not finish or its check failed", r.stderr)

    def test_engram_rows_that_are_not_a_list_stop_by_name(self):
        with tempfile.TemporaryDirectory() as td:
            src, dst = os.path.join(td, "src"), os.path.join(td, "dst")
            checkpoint(src, OWN_QC, own_shards(own_engram(1, 13)))
            cp = os.path.join(src, "config.json")
            with open(cp) as f:
                cfg = json.load(f)
            cfg["text_config"] = dict(TEXT, engram_num_embeddings=4)
            with open(cp, "w") as f:
                json.dump(cfg, f)
            r = convert(src, dst)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("config.json: engram_num_embeddings is not a list of non-negative integers: 4", r.stderr)
            cfg["text_config"] = dict(TEXT, engram_num_embeddings=[4, 4])
            with open(cp, "w") as f:
                json.dump(cfg, f)
            r = convert(src, dst)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("config.json: engram_num_embeddings has 2 entries for 1 Engram layers", r.stderr)


def converter_has_numpy():
    """Whether the interpreter the converter runs with (`sys.executable -I`, as `convert` calls it) imports numpy."""
    return subprocess.run([sys.executable, "-I", "-c", "import numpy"], capture_output=True).returncode == 0


@unittest.skipUnless(converter_has_numpy(), "--experts-mxfp4 needs numpy in the converter's interpreter")
class Mxfp4View(unittest.TestCase):
    def test_a_non_expert_shard_sorting_first_does_not_turn_the_check_to_nvfp4(self):
        """NVIDIA's MXFP4 view (--experts-mxfp4) where the shard that sorts first holds only an fp8 linear: the check
        reads its block grid, and the expert shard after it is still checked as mxfp4 (not as the NVFP4 view)."""
        with tempfile.TemporaryDirectory() as td:
            src, dst = os.path.join(td, "src"), os.path.join(td, "dst")
            e = "layers.0.ffn.experts.0.w1"
            s1 = fp8_linear("layers.0.attn.wq_a", 64, 64, 3)
            s2 = {e + ".weight": ("U8", [32, 32], pattern(1024, 5)),
                  e + ".weight_scale": ("F8_E4M3", [32, 4], bytes([0x38] * 128)),
                  e + ".weight_scale_2": ("F32", [], struct.pack("<f", 0.5)),
                  e + ".input_scale": ("F32", [], struct.pack("<f", 1.0))}
            checkpoint(src, NV_QC, {"model-00001-of-00002.safetensors": s1, "model-00002-of-00002.safetensors": s2})
            r = subprocess.run([sys.executable, "-I", SCRIPT, src, dst, "--experts-mxfp4"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("1 NVFP4 experts equal as mxfp4 value for value", r.stdout)
            self.assertTrue(os.path.isfile(os.path.join(dst, MARKER)))


class SameBytes(unittest.TestCase):
    """The check's sampled-tensor comparison reads in chunks (a sampled Engram table is 100 GB)."""

    def test_chunks_that_do_not_divide_the_tensor_find_a_change_in_the_last_byte(self):
        spec = importlib.util.spec_from_file_location("pack", SCRIPT)
        pack = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pack)
        with tempfile.TemporaryDirectory() as td:
            a, b = os.path.join(td, "a.safetensors"), os.path.join(td, "b.safetensors")
            data = pattern(1000, 3)
            write_shard(a, {"pad": ("U8", [24], bytes(24)), "t": ("U8", [1000], data)})
            write_shard(b, {"t": ("U8", [1000], data)})
            na, ha = pack.read_header(a)
            nb, hb = pack.read_header(b)
            for chunk in (7, 1000, 4096):
                self.assertTrue(pack.same_bytes(a, na, ha["t"], b, nb, hb["t"], chunk), chunk)
            write_shard(b, {"t": ("U8", [1000], data[:-1] + bytes([data[-1] ^ 1]))})
            nb, hb = pack.read_header(b)
            for chunk in (7, 1000, 4096):
                self.assertFalse(pack.same_bytes(a, na, ha["t"], b, nb, hb["t"], chunk), chunk)


if __name__ == "__main__":
    unittest.main()

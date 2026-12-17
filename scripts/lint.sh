#!/usr/bin/env bash
# Repo rules a script can check; CI runs it first. Exit 1 lists every violation.
# Usage: scripts/lint.sh                  every rule, over the tracked files
#        scripts/lint.sh --decls <dir>... the kit-declarations rule alone, over every .zig file under <dir> (a plugin's
#                                         generated source: its prepare script runs it)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python3 - "$ROOT" "$@" <<'P'
import json, pathlib, re, subprocess, sys
root = pathlib.Path(sys.argv[1])
bad = []

# A plugin's mlx-c, MLX and mlx-serve declarations come from its kit: mlx-c's through the kit's `mlx_c` module
# (translate-c of the kit's headers), so a kit whose mlx-c changes one fails the build instead of the load. Refused in
# plugin source: a hand-written extern of an mlx-c function, a hand copy (extern or packed struct) of an mlx_* type, and
# a @ptrCast or @bitCast into an mlx_c type. HALF_ACCESSORS are what translate-c cannot declare (float16_t, bfloat16_t).
HALF_ACCESSORS = {"mlx_array_data_float16", "mlx_array_data_bfloat16", "mlx_array_item_float16", "mlx_array_item_bfloat16"}
# Copies that predate the rule, known debt (each plugin's maintainers move them to the kit's mlx_c). A file here must
# still hold one; no file joins the list.
DECLS_DEBT = {
    "plugins/sushi_ds41/src/ane_shared.zig",
    "plugins/sushi_ds41/src/sushi/mlx.zig",
    "plugins/sushi_ds41/src/sushi/mlx_kernel_keys.zig",
    "plugins/qwen4_hint8/src/hint8_linear.zig",
    "plugins/qwen4_hint8/src/load.zig",
    "plugins/qwen4_hint8/src/ple.zig",
    "plugins/sushi_ds41/src/tp.zig",
    "plugins/turboexl3_ds41/src/streamed/sdk_ext/metal_launch.zig",
    "plugins/breeze_tts/vendored/mimi_codec.zig",
    "plugins/minimax_m3/overlay/mlx_serve/mlx/ffi.zig",
    "plugins/minimax_m3/overlay/mlx_serve/plugins/minimax_m3/q8_cache.zig",
    "plugins/turboexl3_glm53f/src/host_shims.zig",
    "plugins/turboexl3_glm53f/src/streamed/sdk_ext/metal_launch.zig",
    "plugins/turboexl3_ling/src/host_shims.zig",
}
EXTERN_FN = re.compile(r'\bextern\b(?:\s+"[^"]*")?\s+fn\s+(_?mlx_\w+)')
COPY = re.compile(r'\bconst\s+(_?mlx_\w+)\s*(?::\s*type\s*)?=\s*(?:extern|packed)\s+(?:struct|union)\b')
MLX_C = re.compile(r'\bconst\s+(\w+)\s*=\s*@import\("mlx_c"\)')
CAST_TO = (re.compile(r':\s*([^=;]*?)=\s*@(?:ptrCast|bitCast)\('), re.compile(r'@as\(\s*([^,]*?),\s*@(?:ptrCast|bitCast)\('))

def code(line):
    """`line` without its comment and with its string and char literals blanked."""
    out, i = [], 0
    while i < len(line):
        if line.startswith("//", i):
            break
        m = re.match(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', line[i:])
        if m:
            out.append('""'); i += len(m.group(0)); continue
        out.append(line[i]); i += 1
    return "".join(out)

def decls(name, text):
    """Each hand declaration in `text` the rule refuses, as `name:line: why`."""
    raw = text.split("\n")
    lines = ["" if l.lstrip().startswith("\\\\") else code(l) for l in raw]  # a multiline string's line is text
    aliases = {m.group(1) for l in raw for m in MLX_C.finditer(l)}
    c_type = re.compile(r'(?:\b(?:%s)|\b\w+\.c)\.(_?mlx_\w+)' % "|".join(sorted(aliases) or ["mlx_c"]))
    found = []
    for n, l in enumerate(lines, 1):
        for m in EXTERN_FN.finditer(l):
            if m.group(1) not in HALF_ACCESSORS:
                found.append(f"{name}:{n}: extern fn {m.group(1)} is mlx-c's: call it through the kit's mlx_c")
        for m in COPY.finditer(l):
            found.append(f"{name}:{n}: {m.group(1)} copies an mlx-c type: use the kit's mlx_c.{m.group(1)}")
        for rx in CAST_TO:
            for m in rx.finditer(l):
                t = c_type.search(m.group(1))
                if t:
                    found.append(f"{name}:{n}: a cast into mlx_c's {t.group(1)}: take the kit's type, or the callbacks' types from it")
    return found

if sys.argv[2:3] == ["--decls"]:
    for d in sys.argv[3:]:
        for f in sorted(pathlib.Path(d).rglob("*.zig")):
            bad += decls(str(f), f.read_text())
    if bad:
        print("\n".join(bad), file=sys.stderr); sys.exit(1)
    print("lint --decls: ok")
    sys.exit(0)
kit = (root / "KIT_VERSION").read_text().strip()
if not re.fullmatch(r"\d+\.\d+\.\d+", kit):
    bad.append(f"KIT_VERSION {kit!r} is not a release version")
tracked = subprocess.run(["git", "-C", str(root), "ls-files"], capture_output=True, text=True).stdout.split("\n")
for f in tracked:
    if f.endswith((".dylib", ".so", ".a", ".o")):
        bad.append(f"{f}: binaries are never committed, plugins are compiled from source")
for d in sorted((root / "plugins").glob("*/")):
    n = d.name
    for need in ("plugin.json", "README.md", "build.zig", "build.zig.zon", "plugin.zig", "config.zig"):
        if not (d / need).exists():
            bad.append(f"plugins/{n}: missing {need}")
    if not ((d / "LICENSE").exists() or (root / "LICENSE").exists()):
        bad.append(f"plugins/{n}: no license")
    pj = d / "plugin.json"
    if not pj.exists():
        continue
    try:
        p = json.loads(pj.read_text())
    except Exception as e:
        bad.append(f"plugins/{n}/plugin.json: {e}"); continue
    if p.get("name") != n:
        bad.append(f"plugins/{n}/plugin.json: name must equal the folder")
    if p.get("kind") not in ("model", "media", "quant"):
        bad.append(f"plugins/{n}/plugin.json: kind is model, media or quant")
    for k in ("title", "version", "summary", "models", "requires_mlx_serve", "fixture", "license", "maintainers"):
        if k not in p:
            bad.append(f"plugins/{n}/plugin.json: missing {k}")
    # The host reads the version from the dylib's manifest (`plugin.zig`), not plugin.json, so the two must agree.
    root_zig = d / "plugin.zig"
    if root_zig.exists():
        m = re.search(r'(?m)^\s*pub const version\b[^=]*=\s*"([^"]+)"\s*;', root_zig.read_text())
        if not m:
            bad.append(f"plugins/{n}/plugin.zig: missing non-empty pub const version matching plugin.json")
        elif m.group(1) != p.get("version"):
            bad.append(f"plugins/{n}/plugin.zig: version {m.group(1)!r} does not match plugin.json {p.get('version')!r}")
    if p.get("fixture") == "none" and not p.get("fixture_reason"):
        bad.append(f"plugins/{n}/plugin.json: fixture none needs a fixture_reason")
    title = p.get("title")
    if title is not None and not (isinstance(title, str) and 0 < len(title.strip()) <= 60):
        bad.append(f"plugins/{n}/plugin.json: title is the name people read, 1 to 60 characters")
    home = p.get("homepage")
    if home is not None and not re.fullmatch(r"https://[^\s/]+(/\S*)?", home):
        bad.append(f"plugins/{n}/plugin.json: homepage must be an https URL")
    icon = p.get("icon")
    if icon is not None:
        f = d / str(icon)
        if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*\.png", str(icon)) or not f.is_file():
            bad.append(f"plugins/{n}/plugin.json: icon must name a .png in the plugin folder")
        elif f.read_bytes()[:8] != b"\x89PNG\r\n\x1a\n" or f.stat().st_size > 256 * 1024:
            bad.append(f"plugins/{n}/{icon}: icon must be a PNG of at most 256 KB")
    if not re.fullmatch(r"[a-z0-9_]{1,64}", n):
        bad.append(f"plugins/{n}: folder name must be [a-z0-9_]")
    zon = d / "build.zig.zon"
    if zon.exists():
        z = zon.read_text()
        if f".name = .{n}," not in z:
            bad.append(f"plugins/{n}/build.zig.zon: .name must be .{n}")
        if '.path = "../../.kit/kit"' not in z:
            bad.append(f"plugins/{n}/build.zig.zon: the kit dependency must be .path = \"../../.kit/kit\"")
# A plugin reads a pack's safetensors through the kit's weight reader (kit.weights.load: loadWeightsSingleFile,
# readSafetensors), which reads past the page cache on macOS. MLX's own reader leaves every byte it copies in the
# page cache beside the MLX buffer that keeps it: up to twice the pack at the load's peak. Tests and fixtures may read
# cached. PENDING_KIT_READER lists the reads that move to the kit reader once MLX_SERVE_REF includes it (mlx-serve
# weights/load.zig readSafetensors); delete a line when its read moves, never add one.
FFI_DECLS = {"plugins/sushi_ds41/src/sushi/mlx.zig", "plugins/turboexl3_qwen38/overlay/mlx_serve/mlx/ffi.zig",
             "plugins/minimax_m3/overlay/mlx_serve/mlx/ffi.zig"}
PENDING_KIT_READER = {
    "plugins/looped_qwen38/mtp.zig": "the MTP head",
    "plugins/looped_qwen38/plugin.zig": "the loop adapter",
    "plugins/sushi_ds41/src/sushi/exl3/dsv41_real.zig": "DeepSeek EXL3 layer shards",
    "plugins/turboexl3_qwen38/src/direct/load.zig": "the pack, and its local copy of the uncached reader",
    "plugins/hy4f/src/dfly.zig": "the DFly2 drafter",
    "plugins/inkling2/src/drafter.zig": "the drafter",
}
read = re.compile(r"\bmlx_load_safetensors(?:_reader)?\s*\(")
def code_of(line):
    line = re.sub(r'"(?:[^"\\]|\\.)*"', '""', line)
    return line.split("//", 1)[0]
for f in tracked:
    if not (f.startswith("plugins/") and f.endswith(".zig")) or f in FFI_DECLS or f in PENDING_KIT_READER:
        continue
    if f.endswith("_test.zig") or "/fixtures/" in f:
        continue
    depth, in_test = 0, False
    for n, line in enumerate((root / f).read_text(errors="replace").split("\n"), 1):
        c = code_of(line)
        if depth == 0 and re.match(r"\s*test\b", c):
            in_test = True
        if not in_test and read.search(c) and not re.search(r"\bfn\s+mlx_load_safetensors", c):
            bad.append(f"{f}:{n}: a safetensors read outside the kit's weight reader: read it through kit.weights.load")
        depth += c.count("{") - c.count("}")
        if depth <= 0:
            depth, in_test = 0, False
for f in tracked:
    if not (f.startswith("plugins/") and f.endswith(".zig")):
        continue
    found = decls(f, (root / f).read_text())
    if f in DECLS_DEBT:
        if not found:
            bad.append(f"{f}: holds no hand mlx-c declaration now: take it off lint.sh's DECLS_DEBT")
        continue
    bad += found
for f in sorted(DECLS_DEBT - set(tracked)):
    bad.append(f"{f}: in lint.sh's DECLS_DEBT but not in the repository: take it off the list")
if bad:
    print("\n".join(bad), file=sys.stderr); sys.exit(1)
print("lint: ok")
P

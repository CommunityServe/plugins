#!/usr/bin/env python3
"""Copies mlx-serve's Inkling 2 runner (src/plugins/inkling2 at a commit) into this plugin and rewrites it to build
against the plugin kit. Every edit to the copy is made here, so a sync is repeatable:

    scripts/sync-inkling2.sh <mlx-serve checkout> <rev>          # copy and rewrite, write src/ink2/INKLING2_COMMIT
    scripts/sync-inkling2.sh --check <mlx-serve checkout> <rev>  # exit 0 when <rev> changes nothing the slice reads

The source is the branch `inkling2/cs-source` (davidtai/mlx-serve): ddalcu/mlx-serve#1401's runner with #1396's
decode read, merged with main. What it copies:
- src/plugins/inkling2/** -> src/ink2/ (same layout), less the in-tree harness tests that drive the engine (DROPPED)
  and the agent notes;
- from the other files the runner imports: inkling's relative-attention helpers (CUTS) -> src/vendor/; llama's config
  readers and pack reader, the SDK's base reader, the row-mapped NAX gather (#1401's, with its interleaved gate_up
  epilogue) and the accelerator interface the runner calls (#1401's abi/accel.zig, now this plugin's own seam) ->
  src/vendor/ (WHOLE, tests cut but the ones KEEP_TESTS names: the gather's Inkling 2 tests);
- the Metal texts they embed outside the runner's own kernels -> src/kernels/ (TEXTS);
- src/env.zig's accessors and the variables the copy reads -> src/env.zig (the runner's switches renamed, below).
The rewrites:
- an import of a core file becomes the kit's export of it (`KIT`); of src/env.zig, the plugin's src/env.zig; of
  mlx/kernels.zig's `source`, the plugin's src/kernel_text.zig (which embeds the copied texts);
- the files a plugin's dylib cannot reach resolve to this plugin's shims (SHIMS): the SDK's built-in quant formats
  (the host's, through `Host.format_claimant`), the bases' root (the kit's blocks) and the accelerator registry (this
  plugin's own accelerator, src/fast/);
- `MLX_SERVE_INKLING2_<X>` becomes `INKLING2_FAST_<X>`, so the switches are this plugin's options and never the
  in-tree runner's variables; the gather's kernel names become the plugin's own, so its text never meets the server's
  kernel of the same name;
- the runner's own `Shared` state (an `inkling2_` cell) becomes this plugin's plain state (src/shims/state.zig): a kit
  dylib binds every `Shared` to the server's cell of that name, and the server has none of the runner's;
- imports of the dropped tests are removed.
"""
import os, posixpath, re, subprocess, sys

PLUGIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK = 'src/plugins/inkling2/'
DST = 'src/ink2/'
DROPPED = {'proof_test.zig', 'served_test.zig', 'nax_proof_test.zig', 'repro_test.zig', 'test_loads.zig',
           'bill_test.zig', 'test_accel.zig', 'AGENTS.md', 'CLAUDE.md', 'README.md'}
# Whole files from elsewhere in mlx-serve, tests cut: source -> plugin path.
WHOLE = {
    'src/plugins/llama/config.zig': 'src/vendor/llama_config.zig',
    'src/plugins/llama/load.zig': 'src/vendor/llama_load.zig',
    'src/sdk/bases/reader.zig': 'src/vendor/bases_reader.zig',
    'src/sdk/blocks/moe/gather_qmm_nax.zig': 'src/vendor/gather_qmm_nax.zig',
    'src/abi/accel.zig': 'src/vendor/accel_abi.zig',
}
# The tests a WHOLE file keeps, by name: the gather's interleaved gate_up tests, which #1401 added for Inkling 2.
KEEP_TESTS = {
    'src/sdk/blocks/moe/gather_qmm_nax.zig': {
        'segmented NAX sorted gather: the interleaved soft-capped SwiGLU epilogue is the soft-capped SwiGLU of the mapped products',
        'segmented NAX sorted gather: a bank layout the mapped kernels do not decode is not taken',
        'segmented NAX sorted gather: the interleaved gate_up at a prompt chunk takes the paired plan, bit for bit',
    },
}
# Top-level declarations cut from a large file, with the header the cut needs.
CUTS = {
    'src/plugins/inkling/attention.zig': ('src/vendor/inkling_attention.zig',
        'const std = @import("std");\nconst mlx = @import("../../mlx/ffi.zig");\n',
        ['inklingRelBias', 'inklingCombineMask', 'inklingLogScaleTau']),
}
# Metal texts the copies embed outside the runner's kernels: source -> plugin path (kernel_text.zig maps them).
TEXTS = {
    'src/kernels/moe/gather_qmm_nax.metal': 'src/kernels/moe/gather_qmm_nax.metal',
    'src/kernels/moe/gather_qmm_nax_header.metal': 'src/kernels/moe/gather_qmm_nax_header.metal',
    'src/kernels/moe/gather_qmm_nax_scan.metal': 'src/kernels/moe/gather_qmm_nax_scan.metal',
    'src/kernels/moe/gather_qmm_nax_mapped.metal': 'src/kernels/moe/gather_qmm_nax_mapped.metal',
    'src/kernels/moe/gather_qmm_nax_mapped_header.metal': 'src/kernels/moe/gather_qmm_nax_mapped_header.metal',
    'src/kernels/common/mpp_tensor_ops.metal': 'src/kernels/common/mpp_tensor_ops.metal',
    'src/kernels/norms/add_norm.fmt.metal': 'src/kernels/norms/add_norm.fmt.metal',
}
# Core files a plugin's dylib cannot reach (they import the EXL3 module the kit does not ship, or the host's registry):
# this plugin's hand-written shims stand in, with the declarations the copies name.
SHIMS = {
    'src/sdk/quant/formats.zig': 'src/shims/formats.zig',
    'src/sdk/quant/native.zig': 'src/shims/native.zig',
    'src/sdk/quant/gguf/format.zig': 'src/shims/gguf_format.zig',
    'src/sdk/bases/bases.zig': 'src/shims/bases.zig',
    'src/sdk/accel/outside.zig': 'src/shims/accel_outside.zig',
}
# Edits beyond imports, (file, old, new): each must match, so a source that moved fails the sync by name.
EDITS = [
    # The pack's format comes from the host (`Host.format_claimant`): the shim's claimant takes the load's host.
    ('src/vendor/llama_load.zig', 'formats.claimant(block_json, "{}")', 'formats.claimant(ctx.host, block_json, "{}")'),
    ('src/vendor/bases_reader.zig', 'formats.claimant(block_json, "{}")', 'formats.claimant(ctx.host, block_json, "{}")'),
    # The repeatable chunk pin is not a hook this plugin's mlx-serve has (the pin for Inkling 2 is main's static one).
    (DST + 'config.zig', ', .repeatable_prefill = true', ''),
    (DST + 'config.zig', '// Bar: a repeatable request\'s prompt width is pinned from the machine and the pack, never from live memory.\n'
     'test "inkling2 config: a repeatable prompt reads no live memory for its width" {\n'
     '    var p: abi.Parsed = .{};\n    try testing.expect(parseJson(fixture_config, &p).isOk());\n    defer freeParsed(&p);\n'
     '    try testing.expect(p.caps.repeatable_prefill);\n}\n\n', ''),
    # The kit's kernel contract names the NAX skip only; the off-NAX twin skips under it there.
    (DST + 'contract.zig', 'error.OffNaxKernel', 'error.NaxOnly'),
    # The pipeline record lives beside the in-tree runner's, never in it.
    (DST + 'plugin.zig', '"{s}/.mlx-serve/inkling2"', '"{s}/.mlx-serve/inkling2_fast"'),
    (DST + 'plugin.zig', 'else `~/.mlx-serve/inkling2`', 'else `~/.mlx-serve/inkling2_fast`'),
]
KIT = {
    'src/abi/plugin.zig': 'abi.plugin', 'src/abi/quant.zig': 'abi.quant', 'src/abi/common.zig': 'abi.common',
    'src/abi/host.zig': 'abi.host',
    'src/mlx/ffi.zig': 'mlx', 'src/mlx/ops.zig': 'mlx_ops', 'src/mlx/array.zig': 'mlx_array',
    'src/mlx/device.zig': 'mlx_device',
    'src/sdk/util/log.zig': 'log', 'src/sdk/util/shared.zig': 'util.shared', 'src/sdk/util/io_util.zig': 'util.io_util',
    'src/sdk/root.zig': 'sdk', 'src/sdk/plugin.zig': 'sdk.plugin', 'src/sdk/testing/fixture.zig': 'sdk.fixture',
    'src/sdk/host.zig': 'host',
    'src/sdk/config/generation.zig': 'generation', 'src/sdk/config/json.zig': 'config.json',
    'src/sdk/config/quantization_config.zig': 'config.quantization_config',
    'src/sdk/config/rope_scaling.zig': 'config.rope_scaling', 'src/sdk/config/sliding_ring.zig': 'config.sliding_ring',
    'src/sdk/weights/resident.zig': 'weights.resident', 'src/sdk/weights/load.zig': 'weights.load',
    'src/sdk/weights/lora.zig': 'weights.lora',
    'src/sdk/quant/params.zig': 'quant.params', 'src/sdk/quant/layout.zig': 'quant.layout',
    'src/sdk/spec/rounds.zig': 'spec.rounds', 'src/sdk/vision/qwen_vision.zig': 'vision.qwen_vision',
    'src/sdk/bases/run.zig': 'bases.run', 'src/sdk/bases/block.zig': 'bases.block', 'src/sdk/bases/kv.zig': 'bases.kv',
    'src/sdk/testing/kernel_contract/root.zig': 'testing.kernel_contract', 'src/sdk/testing/parity.zig': 'testing.parity',
    'src/sdk/ane/offload.zig': 'ane.offload',
}
# `sdk/blocks/<group>/<name>.zig` is the kit's `blocks.<group>.<name>`; `sdk/bases/blocks/<name>.zig` its
# `bases.blocks.<name>`.
BLOCK = re.compile(r'^src/sdk/blocks/([a-z_0-9]+)/([a-z_0-9]+)\.zig$')
BASES_BLOCK = re.compile(r'^src/sdk/bases/blocks/([a-z_0-9]+)\.zig$')
IMPORT = re.compile(r'@import\("([^"]+\.zig)"\)(\.source\b)?')
RENAMES = [('MLX_SERVE_INKLING2_', 'INKLING2_FAST_'), ('"msv_gqmm_', '"msv_ink2f_gqmm_')]
SHARED = re.compile(r'@import\("mlx_serve"\)\.util\.shared\.Shared\(([^,]+),\s*"inkling2_(\w+)",\s*')
SHARED_TLS = re.compile(r'SharedThreadLocal\([^,]+,\s*"inkling2_')
DROP_LINE = re.compile(r'^\s*_ = @import\("(' + '|'.join(re.escape(d[:-4]) for d in sorted(DROPPED) if d.endswith('.zig')) + r')\.zig"\);\s*\n', re.M)

def git(repo, *a):
    return subprocess.run(['git', '-C', repo, *a], capture_output=True, check=True).stdout

def show(repo, rev, path):
    return git(repo, 'show', f'{rev}:{path}')

def ink_files(repo, rev):
    names = git(repo, 'ls-tree', '-r', '--name-only', rev, INK).decode().split()
    return [n for n in names if n[len(INK):] not in DROPPED]

def strip_tests(text, keep=()):
    out, skip = [], False
    for line in text.splitlines(keepends=True):
        m = re.match(r'^test\b(?: "(.*)")?.*\{\s*$', line)
        if not skip and m and m.group(1) not in keep:
            skip = True
            continue
        if skip:
            if line.rstrip('\n') == '}':
                skip = False
            continue
        out.append(line)
    return ''.join(out)

DECL = re.compile(r'^(?:pub )?(?:const|var|fn|inline fn) ([A-Za-z_][A-Za-z_0-9]*)\b')

def cut(text, names):
    lines = text.splitlines(keepends=True)
    out = []
    for want in names:
        for i, line in enumerate(lines):
            m = DECL.match(line)
            if m and m.group(1) == want:
                break
        else:
            sys.exit(f'sync-inkling2: {want} is gone from its file: redo the cut')
        start = i
        while start > 0 and lines[start - 1].lstrip().startswith('///'):
            start -= 1
        end = i
        if not line.rstrip().endswith(';'):
            end = i + 1
            while lines[end].rstrip('\n') not in ('}', '};'):
                end += 1
        out.append(''.join(lines[start:end + 1]) + '\n')
    return ''.join(out)

def kit_expr(core):
    if core in KIT:
        return '@import("mlx_serve").' + KIT[core]
    m = BLOCK.match(core)
    if m:
        return f'@import("mlx_serve").blocks.{m.group(1)}.{m.group(2)}'
    m = BASES_BLOCK.match(core)
    if m:
        return f'@import("mlx_serve").bases.blocks.{m.group(1)}'
    return None

# Where a copied or shimmed file lives here, for imports of it.
VENDORED = {**{k: v for k, v in WHOLE.items()}, **{k: v[0] for k, v in CUTS.items()}, **SHIMS, 'src/env.zig': 'src/env.zig'}

def rewrite(text, src_path, dst_path, misses):
    """`src_path`: the file's path in mlx-serve; `dst_path`: its path in this plugin (both from their roots)."""
    def sub(m):
        target = posixpath.normpath(posixpath.join(posixpath.dirname(src_path), m.group(1)))
        tail = m.group(2) or ''
        if target.startswith(INK):
            here = DST + target[len(INK):]
        elif target == 'src/mlx/kernels.zig' and tail:
            here = 'src/kernel_text.zig'
        elif target in VENDORED:
            here = VENDORED[target]
        else:
            e = kit_expr(target)
            if e is None:
                misses.add(f'{src_path}: {target}')
                return m.group(0)
            return e + tail
        rel = posixpath.relpath(here, posixpath.dirname(dst_path))
        return f'@import("{rel}"){tail}'
    text = IMPORT.sub(sub, text)
    return DROP_LINE.sub('', text)

def rename(text):
    for a, b in RENAMES:
        text = text.replace(a, b)
    return text

def private_state(text, dst):
    """The runner's own `Shared` cells as this plugin's plain state (`Var` in src/shims/state.zig)."""
    if SHARED_TLS.search(text):
        sys.exit(f'sync-inkling2: {dst} declares a SharedThreadLocal of its own: give src/shims/state.zig its form')
    rel = posixpath.relpath('src/shims/state.zig', posixpath.dirname(dst))
    return SHARED.sub(lambda m: f'@import("{rel}").Var({m.group(1)}, "inkling2_fast_{m.group(2)}", ', text)

ENV_VAR = re.compile(r'^\s*pub const ([A-Z][A-Z0-9_]*): Var = .*;\s*$')

def env_file(repo, rev, corpus):
    """src/env.zig's accessors with only the variables the copy names, the runner's switches renamed."""
    src = show(repo, rev, 'src/env.zig').decode()
    head, rest = src.split('pub const vars = struct {\n', 1)
    body, _tests = rest.split('\n};\n', 1)
    keep = []
    for line in body.splitlines():
        m = ENV_VAR.match(line)
        if not m:
            continue
        name = rename(m.group(1))
        if name.startswith('INKLING2_FAST_') or re.search(r'\b' + name + r'\b', corpus) or name == 'MLX_SERVE_DIAG':
            keep.append(rename(line).replace('.owner = "plugins/inkling2"', '.owner = "inkling2_fast"').replace('"~/.mlx-serve/inkling2"', '"~/.mlx-serve/inkling2_fast"'))
    head = head.replace('src/env.zig', "this plugin's src/env.zig")
    note = ('//! This plugin\'s copy of mlx-serve\'s src/env.zig (scripts/sync_inkling2.py): its accessors, and only the\n'
            '//! variables the copied runner reads. The runner\'s switches are `INKLING2_FAST_<NAME>` here (mlx-serve\'s\n'
            '//! in-tree runner reads `MLX_SERVE_INKLING2_<NAME>`), so they are this plugin\'s options.\n')
    return note + head + 'pub const vars = struct {\n' + '\n'.join(keep) + '\n};\n'

def slice_paths(repo, rev):
    return ink_files(repo, rev) + list(WHOLE) + list(CUTS) + list(TEXTS) + ['src/env.zig']

def write(path, data):
    full = os.path.join(PLUGIN, path)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, 'wb') as f:
        f.write(data)

def sync(repo, rev):
    sha = git(repo, 'rev-parse', rev).decode().strip()
    misses = set()
    corpus = []
    out = {}
    ink = ink_files(repo, sha)
    for n in ink:
        dst = DST + n[len(INK):]
        data = show(repo, sha, n)
        if n.endswith('.zig'):
            data = private_state(rename(rewrite(data.decode(), n, dst, misses)), dst).encode()
        elif n.endswith(('.txt', '.metal')):
            data = rename(data.decode()).encode()
        out[dst] = data
    for n, dst in WHOLE.items():
        text = strip_tests(show(repo, sha, n).decode(), KEEP_TESTS.get(n, ()))
        out[dst] = rename(rewrite(text, n, dst, misses)).encode()
    for n, (dst, header, names) in CUTS.items():
        t = f'//! Cut from mlx-serve {n} by scripts/sync_inkling2.py: only what the runner names.\n\n' + header + '\n' + cut(show(repo, sha, n).decode(), names)
        out[dst] = rename(rewrite(t, n, dst, misses)).encode()
    for path, old, new in EDITS:
        t = out[path].decode()
        if old not in t:
            sys.exit(f'sync-inkling2: the edit of {path} no longer applies ({old!r}): redo it')
        out[path] = t.replace(old, new).encode()
    for dst, data in out.items():
        corpus.append(data.decode(errors='replace'))
        write(dst, data)
    for n, dst in TEXTS.items():
        write(dst, show(repo, sha, n))
    write('src/env.zig', env_file(repo, sha, '\n'.join(corpus)).encode())
    write(DST + 'INKLING2_COMMIT', (sha + '\n').encode())
    if misses:
        sys.exit('sync-inkling2: imports with no kit export:\n  ' + '\n  '.join(sorted(misses)))
    print(f'sync-inkling2: {len(ink)} runner files at {sha[:9]}')

def check(repo, rev):
    pin = open(os.path.join(PLUGIN, DST + 'INKLING2_COMMIT')).read().strip()
    changed = git(repo, 'diff', '--name-only', pin, rev, '--', *slice_paths(repo, rev)).decode().split()
    if not changed:
        print(f'pin holds: {rev} changes nothing the slice reads since {pin[:9]}')
        return 0
    print(f'sync due: {rev} changes the slice since {pin[:9]}:')
    for c in changed:
        print('  ' + c)
    return 1

if __name__ == '__main__':
    a = sys.argv[1:]
    if a and a[0] == '--check':
        sys.exit(check(a[1], a[2]))
    if len(a) != 2:
        sys.exit(__doc__)
    sync(a[0], a[1])

#!/usr/bin/env python3
"""hy4f's memory census: every call site in the plugin's Zig source that reads live memory, the memory ceiling or
MLX's pool, sets the pool, or hands work to the GPU without the host's wait (`mlx_async_eval`), against the list in
memory_census.tsv (file, function, call, verdict, reason). It fails on a call site the list does not name and on a
listed one that is gone, so no new code reads memory to decide a size, or puts work in flight without a bound, without a
verdict. A site's function is the nearest `fn` or `test` that opens before it.

  python3 -I tests/memory_census.py [plugin-dir]
"""
import os, re, sys

CALLS = re.compile(r'\b(mlx_get_active_memory|mlx_get_cache_memory|mlx_get_peak_memory|mlx_reset_peak_memory'
                   r'|mlx_get_memory_limit|mlx_set_memory_limit|mlx_set_cache_limit|mlx_set_wired_limit'
                   r'|currentGpuMemoryCeiling|staticGpuMemoryCeiling|prefillHeadroomNow|maxRecommendedWorkingSet'
                   r'|memoryCeiling|gpuCeiling|getAvailableMemBytes|getGpuWorkingSetLimit|host_statistics64?|mlx_async_eval)\(')
OPEN = re.compile(r'^\s*(?:pub\s+)?(?:inline\s+)?fn\s+(\w+)\(|^\s*test\s+"([^"]*)"')
VERDICTS = {"report-only", "priced-raise", "test-measure", "bounded-commit"}


def sites(root):
    out = set()
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in (".zig-cache", "zig-out", ".kit"))
        for f in sorted(files):
            if not f.endswith(".zig"):
                continue
            p = os.path.join(d, f)
            rel = os.path.relpath(p, root)
            fn = "(top level)"
            for line in open(p, errors="replace"):
                code = line.split("//", 1)[0]
                m = OPEN.match(code)
                if m:
                    fn = m.group(1) or ("test " + m.group(2))
                for c in CALLS.finditer(code):
                    out.add((rel, fn, c.group(1)))
    return out


def census(path):
    listed, bad = set(), []
    for n, line in enumerate(open(path), 1):
        if not line.strip() or line.startswith("#"):
            continue
        cols = line.rstrip("\n").split("\t")
        if len(cols) != 5 or cols[3] not in VERDICTS or not cols[4].strip():
            bad.append(f"{path}:{n}: want file, function, call, verdict ({'/'.join(sorted(VERDICTS))}), reason")
            continue
        listed.add(tuple(cols[:3]))
    return listed, bad


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    found = sites(root)
    listed, bad = census(os.path.join(root, "memory_census.tsv"))
    for s in sorted(found - listed):
        bad.append("not in the census: %s %s %s" % s)
    for s in sorted(listed - found):
        bad.append("in the census, not in the source: %s %s %s" % s)
    for b in bad:
        print("hy4f memory census: " + b)
    print(f"hy4f memory census: {len(found)} call sites, {len(listed)} listed, {len(bad)} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

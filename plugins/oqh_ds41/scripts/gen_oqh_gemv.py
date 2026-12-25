"""Generate Phase B trellis GEMV kernel sources into the oqh_ds41 plugin src/.

Composes each kernel exactly as oMLX gemv._kernel does (parts=1, both rotation variants
(pack rot_in values are 256/512/1024/4096 by K)) from the local omlx checkout's module
strings (Apache-2.0; see plugin NOTICE). Files are NOT wired into plugin.zig
until the Phase A load test passes.

Usage: OQH_OMLX=/path/to/omlx python3 scripts/gen_oqh_gemv.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OMLX_ROOT = Path(os.environ.get("OQH_OMLX", ROOT / ".omlx")).resolve()
if not (OMLX_ROOT / "omlx" / "custom_kernels" / "trellis" / "codes.py").is_file():
    raise SystemExit(f"oMLX trellis package not found under {OMLX_ROOT}; set OQH_OMLX to the oMLX checkout root")
sys.path.insert(0, str(OMLX_ROOT))
from omlx.custom_kernels.trellis import codes, gemv  # noqa: E402

OUT = ROOT / "src"


def dual_source(source: str) -> str:
    """Sibling-matrix GEMV: two trellis matrices over one input, one launch.

    Template N is the stacked rows N1+N2; N1/N2 are the two matrices' row counts.
    Inputs add w2, signs2, rs2; every block (blk_all) belongs to matrix 1 or 2 and
    runs the original arithmetic and addressing for its own matrix."""
    s = source
    old = "    const int blk = tg / NSPLIT, split = tg % NSPLIT;"
    new = (
        "    const int blk_all = tg / NSPLIT, split = tg % NSPLIT;\n"
        "    const int nblk1 = N1 / ROWS;\n"
        "    const bool which2 = blk_all >= nblk1;\n"
        "    const int blk = which2 ? blk_all - nblk1 : blk_all;\n"
        "    const device uint4* wp = which2 ? (const device uint4*)w2 : (const device uint4*)w;\n"
        "    const device uint* sp = which2 ? signs2 : signs;\n"
        "    const device float* rp = which2 ? rs2 : rs;"
    )
    assert s.count(old) == 1
    s = s.replace(old, new, 1)
    old = "const device uint4* tbase = (const device uint4*)w +"
    assert s.count(old) == 1
    s = s.replace(old, "const device uint4* tbase = (const device uint4*)wp +", 1)
    old = "const uint sbits = signs[j0 >> 5]"
    assert s.count(old) == 1
    s = s.replace(old, "const uint sbits = sp[j0 >> 5]", 1)
    old = "const uint sbo = (signs[K / 32 + (row0 >> 5)] >> (row0 & 31)) & 15u;"
    assert s.count(old) == 1
    s = s.replace(old, "const uint sbo = (sp[K / 32 + (row0 >> 5)] >> (row0 & 31)) & 15u;", 1)
    old = "zz[q] = z[mt * 4 + q] * rs[row0 + q];"
    assert s.count(old) == 1
    s = s.replace(old, "zz[q] = z[mt * 4 + q] * rp[row0 + q];", 1)
    old = "device uint* o = (device uint*)(y + size_t(prow + mt) * N + row0);"
    assert s.count(old) == 1
    s = s.replace(old, "device uint* o = (device uint*)(y + size_t(prow + mt) * N + blk_all * ROWS + rb);", 1)
    assert s.count("(size_t(blk) * NSPLIT)") == 1
    s = s.replace("(size_t(blk) * NSPLIT)", "(size_t(blk_all) * NSPLIT)")
    assert s.count("atomic_fetch_add_explicit(ct + blk,") == 1
    s = s.replace("atomic_fetch_add_explicit(ct + blk,", "atomic_fetch_add_explicit(ct + blk_all,")
    return s



def _quad_d_named(code: str, ql: int, names: dict[str, str]) -> str:
    s = codes.quad_d(code, ql)
    for w, n in sorted(names.items(), key=lambda kv: -len(kv[0])):
        s = s.replace(w, n)
    return s


def group_fma_unrolled(code: str, rows: int) -> str:
    """Static 16-quad group_fma for multi-row SplitFamily kernels.

    Same arithmetic and accumulation order as codes.group_fma (which keeps the
    four-quad loop unrolled(disable) with rotating accumulators), but with the
    loop opened so the compiler CSEs the per-row half->float x conversions and
    schedules loads, decode and FMAs across the whole group. Bit-exact; on the
    M3 Ultra t6 dense GEMV timings this removes 10-35% of the multi-row cost.
    """
    s = codes.SPEC[code]
    assert s["kind"] == "step" and s["KS"] == 8 and (2 * s["F"]) % 4 == 0
    nf = 2 * s["F"]
    coarse = ["pv"] + [f"e[{nf - 4 + i}]" for i in range(4)]
    fine = ["c.x", "c.y", "c.z", "c.w"] + [f"e[{i}]" for i in range(nf - 4)]
    names = {}
    for i, w in enumerate(coarse):
        names[w] = f"w{i}"
    for i, w in enumerate(fine):
        names[w] = f"f{i}"
    out = [
        "__attribute__((always_inline)) inline void group_fma(uint pv, uint4 c, thread const uint* e, thread const half* xv, thread float* a) {"
    ]
    for w, n in names.items():
        out.append(f"  uint {n} = {w};")
    for t in range(rows):
        for f in range(4):
            out.append(f"  float q{t}_{f} = a[{t * 4 + f}];")
    for ql in range(16):
        f = ql >> 2
        cc = ql & 3
        d = _quad_d_named(code, ql, names)
        cv = (
            "const half2 lo = as_type<half2>(d & 0x00FF00FFu); "
            "const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu);"
        )
        fm = []
        for t in range(rows):
            a = f"q{t}_{f}"
            xb = t * 16 + 4 * cc
            fm.append(
                f"{a} = fma(float(xv[{xb}]), float(lo.x), {a}); "
                f"{a} = fma(float(xv[{xb + 1}]), float(hi.x), {a}); "
                f"{a} = fma(float(xv[{xb + 2}]), float(lo.y), {a}); "
                f"{a} = fma(float(xv[{xb + 3}]), float(hi.y), {a});"
            )
        out.append(f"  {{ {d} {cv} {' '.join(fm)} }}")
    for t in range(rows):
        for f in range(4):
            out.append(f"  a[{t * 4 + f}] = q{t}_{f};")
    out.append("}")
    return "\n".join(out)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    n = 0
    dual = 0
    for code in codes.SPEC:
        for rows in range(1, 17):
            if code == "t6" and 2 <= rows <= 8:
                header = codes.HELPERS + group_fma_unrolled(code, rows)
            else:
                header = codes.HELPERS + codes.group_fma(code, rows)
            (OUT / f"gemv_header_{code}_m{rows}.metal").write_text(header)
            n += 1
            for small in (True, False):
                source = (
                    gemv.SOURCE.replace("PREFETCH", gemv.PREFETCH)
                    .replace("ROTATE", gemv.ROTATE_SMALL if small else gemv.ROTATE)
                    .replace("MAIN", gemv.MAIN_1 if rows == 1 else gemv.MAIN_M)
                    .replace("CENTRE", codes.centre_literal(code))
                )
                tag = f"gemv_{code}_m{rows}" + ("_s" if small else "")
                (OUT / f"{tag}.metal").write_text(source)
                n += 1
                # Dual sibling kernels: t6 non-small, single-pass decode rows 1..8
                # (shared expert w1+w3; attention wq_a+wkv).
                if code == "t6" and not small and rows <= 8:
                    (OUT / f"gemv_dual_t6_m{rows}.metal").write_text(dual_source(source))
                    dual += 1
    print(f"wrote {n} files (+{dual} dual) to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

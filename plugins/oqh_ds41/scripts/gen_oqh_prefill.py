"""Generate Phase C MoE prefill kernel sources into the oqh_ds41 plugin src/.

Verbatim from the local oMLX checkout (Apache-2.0; see plugin NOTICE):
- GEMM_SIMD body + per-code headers: moe._gemm_kernel(code, code, nax=False)
- PLAN, PREFILL_COMBINE, ACT_ROTATE_SMALL: moe.py constants
- ROTATE/ROTATE_SMALL: gemm.py (rotate_kernel), HELPERS + act() headers: codes.py/moe.py
Activation ("silu", 10.0) baked into the act-rotate header (DS41 limit).

Usage: OQH_OMLX=/path/to/omlx python3 scripts/gen_oqh_prefill.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OMLX_ROOT = Path(os.environ.get("OQH_OMLX", ROOT / ".omlx")).resolve()
if not (OMLX_ROOT / "omlx" / "custom_kernels" / "trellis" / "codes.py").is_file():
    raise SystemExit(f"oMLX trellis package not found under {OMLX_ROOT}; set OQH_OMLX to the oMLX checkout root")
sys.path.insert(0, str(OMLX_ROOT))
from omlx.custom_kernels.trellis import codes, gemm, moe  # noqa: E402

OUT = ROOT / "src"
ACT = ("silu", 10.0)


def prefetch_gemm(src: str) -> str:
    """Prefetch the next K tile's weight words before the current tile's MMA.

    Same loads, decode, shared stores, barriers and MMA order; only the global
    weight loads for k+BK are issued before the current tile's MMA so their
    latency overlaps it. Bit-exact with the original loop.
    """
    start = src.index("    for (int k = 0; k < K; k += BK) {")
    end = src.index("\n    const float cen = cf[0];", start)
    old = src[start:end]
    mma_start = old.index("        #pragma unroll\n        for (int kk = 0; kk < BK; kk += 8) {")
    assert old.rstrip().endswith("}")
    mma = old[mma_start:old.rstrip().rfind("    }")]
    load_tmpl = """        {const int C = (%s) / 16 + dtc;
        const int gw = (REM > 0 && (C >> 5) == K / 512) ? REM : 32;
        const device uint4* tp = wb + size_t(R) * (K / 16) * W4 + (C >> 5) * (W4 * 32) + (C & 31);
        c = tp[dg * gw];
        pv = NB > 0 ? BWORDG(tp, dg == 0 ? 4 * NB - 1 : NB * dg - 1, gw) : tp[((dg + 3) & 3) * gw].w;
        #pragma unroll
        for (int i = 0; i < 8; ++i) e[i] = i < NB ? BWORDG(tp, NB * dg + i, gw) : 0u;
        if (APT == 8) av = *(const device uint4*)(xg + (%s));
        else { const uint2 a2 = *(const device uint2*)(xg + (%s)); av = uint4(a2.x, a2.y, 0u, 0u); }
        }
"""
    first_load = load_tmpl % ("0", "0", "0")
    nxt = load_tmpl % ("k + BK", "k + BK", "k + BK")
    nxt = nxt.replace("        {const int C", "        const int C", 1)
    nxt = nxt[:nxt.rfind("}")] + "\n"
    nxt = "".join(("    " + ln if ln.strip() else ln) for ln in nxt.splitlines(keepends=True))
    new = """    uint4 c;
    uint pv;
    uint e[8];
    uint4 av;
""" + first_load + """    for (int k = 0; k < K; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        group_store(dh, pv, c, e, Ws + (16 * dtr + 4 * dg + 2 * dh) * BKP + 16 * dtc);
        if (APT == 8) *(threadgroup uint4*)(As + ar * BKP + ac) = av;
        else *(threadgroup uint2*)(As + ar * BKP + ac) = uint2(av.x, av.y);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k + BK < K) {
""" + nxt + """        }
""" + mma + """    }"""
    return src[:start] + new + src[end:]


def adaptive_gemm(src: str) -> str:
    """BM=16 prefill GEMM with a specialized 8-row path for tiles with len <= 8.

    The plan still groups expert rows in 16-row tiles; tiles holding at most 8
    rows run a branch compiled with BM=8 (half the A load, MMA and epilogue of
    the 16-row kernel), bit-identical to the plain BM=16 kernel for the rows
    present. Both branches are fully static (no runtime skip inside the K loop).
    """
    # Split the original body into the common prelude and the BM-dependent body.
    body_start = src.index("    simdgroup_float8x8 Cf[RB][4];")
    pre = src[:body_start]
    body = src[body_start:]

    # Common prelude: hoist BM-independent declarations (including sb).
    pre = pre.replace("    constexpr int BM = BMT, BN = 128, BK = 32;\n", "    constexpr int BN = 128, BK = 32;\n", 1)
    pre = pre.replace("    constexpr int RB = BM / 8, APT = BM * BK / 128, ACT = BK / APT;\n", "", 1)
    pre = pre.replace("    threadgroup float xsr_t[BM];\n", "    threadgroup float xsr_t[16];\n", 1)
    old_slice = (
        "    const int ar = int(lid) / ACT, ac = (int(lid) % ACT) * APT;\n"
        "    const int prow = start + min(ar, len - 1);\n"
        "    const int xrow = DN ? prow : int(order[prow]) / TOPK1;\n"
        "    const device half* xg = (const device half*)x + size_t(xrow) * K + ac;\n"
    )
    assert old_slice in pre
    pre = pre.replace(old_slice, "", 1)
    # Move the output sign nibble before the branches (it does not depend on BM).
    sb_line = "    const uint sb = (osp[(y_col >> 5) + (slid >> 3)] >> ((4 * slid) & 31)) & 15u;\n"
    assert sb_line in body
    body = body.replace(sb_line, "", 1)
    pre += sb_line

    preamble = (
        "        const int ar = int(lid) / ACT, ac = (int(lid) % ACT) * APT;\n"
        "        const int prow = start + min(ar, len - 1);\n"
        "        const int xrow = DN ? prow : int(order[prow]) / TOPK1;\n"
        "        const device half* xg = (const device half*)x + size_t(xrow) * K + ac;\n"
    )
    b16 = "        constexpr int BM = 16, RB = 2, APT = BM * BK / 128, ACT = BK / APT;\n" + preamble + body
    b8 = "        constexpr int BM = 8, RB = 1, APT = BM * BK / 128, ACT = BK / APT;\n" + preamble + body
    # Skip padded epilogue rows before their shared-memory load and FWHT.
    old_epi = (
        "        const int row = int(sgid) * (BM / 4) + rr;\n"
        "        const float4 v = *(threadgroup float4*)(Cs + row * BN + 4 * slid);\n"
    )
    new_epi = (
        "        const int row = int(sgid) * (BM / 4) + rr;\n"
        "        if (row >= len) continue;\n"
        "        const float4 v = *(threadgroup float4*)(Cs + row * BN + 4 * slid);\n"
    )
    assert old_epi in b16 and old_epi in b8
    dup = "        fwht128_simd(z, slid);\n        if (row >= len) continue;\n"
    repl = "        fwht128_simd(z, slid);\n"
    assert dup in b16 and dup in b8
    b16 = b16.replace(old_epi, new_epi, 1).replace(dup, repl, 1)
    b8 = b8.replace(old_epi, new_epi, 1).replace(dup, repl, 1)
    # Indent the branch bodies one level.
    def indent(t: str) -> str:
        return "".join(("    " + ln if ln.strip() else ln) for ln in t.splitlines(keepends=True))
    return pre + "    if (len > 8) {\n" + indent(b16) + "    } else {\n" + indent(b8) + "    }\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = {
        "moe_plan.metal": moe.PLAN,
        "moe_act_small.metal": moe.ACT_ROTATE_SMALL,
        "moe_act_header.metal": codes.HELPERS + moe._activation(ACT),
        "moe_combine.metal": moe.PREFILL_COMBINE,
        "moe_rotate.metal": gemm.ROTATE,
        "moe_rotate_small.metal": gemm.ROTATE_SMALL,
        "moe_rotate_header.metal": codes.HELPERS,
    }
    for code in codes.SPEC:
        files[f"moe_gemm_{code}.metal"] = moe.GEMM_SIMD
        files[f"moe_gemm_adapt_{code}.metal"] = adaptive_gemm(prefetch_gemm(moe.GEMM_SIMD))
        files[f"moe_gemm_header_{code}.metal"] = (
            codes.HELPERS + codes.group_to_threadgroup(code, 40, halves=True)
        )
    for name, text in sorted(files.items()):
        (OUT / name).write_text(text)
    print(f"wrote {len(files)} files to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

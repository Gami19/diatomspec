"""Compare library systems with published band heads, band origins and lines.

    python tools/check_heads.py

Reference data (wavelengths in air):
  CO, CO+ : P. H. Krupenie, The Band Spectrum of Carbon Monoxide, NSRDS-NBS 5 (1966),
            Tables 4, 6, 13, 30 and 32 (read from the page images).
  H2      : Crosswhite (1972), as quoted by M. Angus, WDS'12 Proceedings, Table 1.
            (The printed Q3 value, 623,084, is a misprint and is left out.)
A head is the extreme wavelength of the computed band: the long-wavelength end for
bands shaded to the violet, the short-wavelength end for bands shaded to the red.
"""
from __future__ import annotations

import math
import pathlib
import sys
import warnings

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from diatomspec import systems                      # noqa: E402
from diatomspec.cli import compute_rows             # noqa: E402

# {system: (shading, {(v', v''): head in Angstrom})}
HEADS = {
    "CO_Angstrom": ("V", {
        (0, 0): 4510.86, (0, 1): 4835.24, (0, 2): 5198.22, (0, 3): 5610.15, (0, 4): 6079.94,
        (0, 5): 6620.34, (1, 0): 4123.55, (1, 1): 4392.93}),
    "CO_3rdPositive": ("V", {           # O3 heads
        (0, 0): 2833.08, (0, 1): 2977.38, (0, 2): 3134.35, (0, 3): 3305.66, (0, 4): 3493.31,
        (0, 5): 3699.54, (1, 2): 2930.76, (1, 3): 3079.90, (1, 4): 3242.14, (1, 5): 3419.17}),
    "COp_CometTail": ("R", {            # R21 heads
        (0, 0): 4879.44, (0, 1): 5461.42, (0, 2): 6189.27, (0, 3): 7125.55, (1, 0): 4539.62,
        (1, 1): 5039.19, (1, 2): 5652.60, (2, 0): 4248.92, (2, 1): 4683.51, (2, 3): 5856.51,
        (3, 0): 3997.45, (3, 1): 4378.93, (3, 2): 4836.58, (4, 0): 3777.87, (4, 1): 4117.28,
        (5, 0): 3584.33, (5, 1): 3888.55}),
    "COp_1stNegative": ("R", {
        (0, 0): 2189.85, (0, 1): 2299.80, (0, 2): 2419.48, (0, 3): 2550.32, (0, 4): 2693.87,
        (1, 0): 2112.38, (1, 1): 2214.46, (1, 2): 2325.17, (1, 3): 2445.82, (1, 4): 2577.78,
        (1, 5): 2722.32, (2, 1): 2137.77, (2, 3): 2352.56, (2, 4): 2474.21, (2, 5): 2607.16,
        (3, 2): 2164.34, (3, 4): 2381.52, (3, 5): 2504.47}),
}
# Branch forming the tabulated head, (F', F'', N'-N''), where weaker branches extend further
BRANCH = {"CO_3rdPositive": (2, 3, -2)}
# band origins (cm-1), Krupenie Table 4, values without parentheses
ORIGINS = {"CO_4thPositive": {
    (0, 0): 64748.8, (0, 1): 62601.8, (0, 2): 60484.7, (0, 3): 58393.2, (0, 4): 56329.4,
    (0, 5): 54291.8, (1, 0): 66231.3, (1, 1): 64087.6, (1, 3): 59881.6, (1, 4): 57818.3,
    (1, 5): 55780.6, (1, 6): 53768.5, (1, 7): 51782.4, (1, 8): 49823.4, (2, 0): 67674.8,
    (2, 1): 65533.1, (2, 2): 63416.1, (2, 3): 61325.2, (2, 5): 57224.2, (2, 6): 55212.9,
    (2, 7): 53227.7, (2, 8): 51268.2, (2, 9): 49334.5, (2, 10): 47427.3, (3, 0): 69087.8,
    (3, 1): 66944.3, (3, 2): 64828.1, (3, 4): 60674.5, (3, 5): 58636.3, (3, 7): 54640.3,
    (3, 8): 52680.6, (3, 9): 50747.2, (3, 10): 48839.7, (3, 11): 46959.2, (4, 0): 70469.5,
    (4, 1): 68323.4, (4, 3): 64116.5, (4, 4): 62055.3, (4, 6): 58002.9, (4, 9): 52125.2,
    (4, 10): 50218.2, (4, 11): 48335.4}}
# Q lines in nm
Q_LINES = {"H2_Fulcher": {(2, 2): {1: 622.48, 2: 623.03, 4: 624.92, 5: 626.25}}}


def _rows(key):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return compute_rows(systems.load_system(key))


def check(key: str) -> list[tuple[str, float, float]]:
    """[(label, reference, computed)]: heads and lines in nm, origins in cm-1."""
    mol, rows = _rows(key)
    out = []
    if key in HEADS:
        shade, table = HEADS[key]
        pick = max if shade == "V" else min
        b = BRANCH.get(key)
        for (vu, vl), ref in table.items():
            lam = [r["lambda_air_nm"] for r in rows if r["v_u"] == vu and r["v_l"] == vl
                   and (b is None or (r["F_u"], r["F_l"], round(r["N_u"] - r["N_l"])) == b)]
            out.append((f"{vu}-{vl}", ref / 10, pick(lam)))
    elif key in ORIGINS:
        cfg = systems.load_system(key)
        t = cfg["simulation"]["transitions"][0]
        up, lo = mol.states[t["upper"]], mol.states[t["lower"]]
        for (vu, vl), ref in ORIGINS[key].items():
            u, l = up.constants(vu), lo.constants(vl)
            # zero-line origin: includes -B Lambda^2
            nu = (u["T"] - u["B"] * up.Lambda ** 2) - (l["T"] - l["B"] * lo.Lambda ** 2)
            out.append((f"{vu}-{vl}", ref, nu))
    else:
        for (vu, vl), lines in Q_LINES[key].items():
            for N, ref in lines.items():
                q = [r for r in rows if r["v_u"] == vu and r["v_l"] == vl
                     and round(r["N_u"]) == N == round(r["N_l"])]
                w = sum(r["S_rot"] for r in q)
                out.append((f"{vu}-{vl} Q{N}", ref,
                            sum(r["lambda_air_nm"] * r["S_rot"] for r in q) / w))
    return out


def summary(key: str) -> tuple[int, float, float, str]:
    d = [c - r for _, r, c in check(key)]
    return len(d), math.sqrt(sum(x * x for x in d) / len(d)), max(map(abs, d)), \
        "cm-1" if key in ORIGINS else "nm"


def main():
    for key in [*HEADS, *ORIGINS, *Q_LINES]:
        n, rms, mx, unit = summary(key)
        print(f"\n{key}: {n} values, rms {rms:.3f}, max {mx:.3f} {unit}")
        for lab, ref, calc in check(key):
            print(f"  {lab:<8}{ref:>11.3f}{calc:>11.3f}{calc - ref:>9.3f}")


if __name__ == "__main__":
    main()

"""Compare method B (effective Hamiltonian) with method A (Duo).

Needs the Duo executable ($DUO_EXE or 'duo' on PATH).
Run from the repository root:  python examples/compare_methods.py
"""

import pathlib
import sys
import tomllib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diatomspec import cli  # noqa: E402

CASES = [("n2_sps.toml", [0], [0], (335.4, 337.3), 0.01, "N$_2$ SPS 0-0"),
         ("n2_fps.toml", [2], [0], (769.0, 775.8), 0.02, "N$_2$ FPS 2-0"),
         ("n2p_fns.toml", [0], [0], (388.0, 391.6), 0.01, "N$_2^+$ FNS 0-0")]

fig, axs = plt.subplots(len(CASES), 1, figsize=(10, 9))
for ax, (name, vu, vl, rng, fwhm, title) in zip(axs, CASES):
    with open(ROOT / "examples" / name, "rb") as fh:
        cfg = tomllib.load(fh)
    t = cfg["simulation"]["transitions"][0]
    t["v_upper"], t["v_lower"], t["Jmax"] = vu, vl, 50
    cfg["simulation"]["spectrum"].update(range=list(rng), fwhm=fwhm, step=fwhm / 10)
    res = {}
    for m in ("B", "A"):
        _, rows, (x, y, _) = cli.run(cfg, m)
        res[m] = (x, y)
    (xb, yb), (xa, ya) = res["B"], res["A"]
    ax.plot(xb, yb, lw=0.8, label="method B (effective Hamiltonian)")
    ax.plot(xa, ya, lw=0.8, ls="--", label="method A (Duo)")
    ax.plot(xa, ya - yb - 0.2, lw=0.6, color="gray", label="A - B (offset -0.2)")
    ax.set_title(f"{title}, FWHM {fwhm} nm")
    ax.set_xlabel("Wavelength in air (nm)")
    ax.legend(loc="upper left", fontsize=8)
    print(f"{name}: rms(A-B) = {np.sqrt(np.mean((ya - yb) ** 2)):.4f}")
fig.tight_layout()
out = ROOT / "docs" / "method_A_vs_B.png"
fig.savefig(out, dpi=130)
print(out)

"""Plot the N2 second positive system: overview + 0-0 band at two resolutions.

Run from the repository root:  python examples/plot_n2_sps.py
"""

import pathlib
import sys
import tomllib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diatomspec import cli, synthesize  # noqa: E402

with open(ROOT / "examples" / "n2_sps.toml", "rb") as fh:
    cfg = tomllib.load(fh)

mol, rows, (x, y, axis) = cli.run(cfg)
print(f"{len(rows)} lines")

fig, axs = plt.subplots(2, 1, figsize=(10, 7))
axs[0].plot(x, y, lw=0.7, color="C0")
axs[0].set_xlim(290, 410)
axs[0].set_xlabel("Wavelength in air (nm)")
axs[0].set_ylabel("Relative intensity")
axs[0].set_title(f"N$_2$ C$^3\\Pi_u$-B$^3\\Pi_g$  T$_{{rot}}$={cfg['simulation']['T_rot']:g} K, "
                 f"T$_{{vib}}$={cfg['simulation']['T_vib']:g} K, FWHM 0.10 nm")
for (vu, vl), lam in {(0, 0): 337.13, (0, 1): 357.69, (0, 2): 380.49, (1, 0): 315.93,
                      (0, 3): 405.94, (2, 0): 297.68}.items():
    axs[0].annotate(f"{vu}-{vl}", (lam, 1.02), ha="center", fontsize=8)
axs[0].set_ylim(0, 1.12)

sel = [r for r in rows if r["v_u"] == 0 and r["v_l"] == 0]
for fw, lab in ((0.10, "FWHM 0.10 nm"), (0.01, "FWHM 0.01 nm")):
    xx, yy = synthesize(sel, lo=333.0, hi=337.6, step=0.0005, fwhm=fw)
    axs[1].plot(xx, yy, lw=0.7, label=lab)
axs[1].axvline(337.13, color="gray", ls=":", lw=0.8)
axs[1].text(337.13, 1.02, "lit. head 337.13", fontsize=8, ha="right")
axs[1].set_xlabel("Wavelength in air (nm)")
axs[1].set_ylabel("Relative intensity")
axs[1].set_title("0-0 band")
axs[1].legend(loc="upper left")
fig.tight_layout()
out = ROOT / "docs" / "n2_sps.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=130)
print(out)

"""Overview of all built-in band systems -> docs/systems_overview.png"""
import pathlib
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from diatomspec import systems  # noqa: E402

out = pathlib.Path(__file__).resolve().parents[1] / "docs" / "systems_overview.png"
lst = systems.list_systems()
ncol = 4
nrow = -(-len(lst) // ncol)
fig, axs = plt.subplots(nrow, ncol, figsize=(16, 2.2 * nrow))
for ax, s in zip(axs.flat, lst):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = systems.simulate(s["key"])
    ax.plot(r["x"], r["y"], lw=0.6)
    ax.set_title(s["key"], fontsize=9)
    ax.set_yticks([])
    ax.tick_params(labelsize=7)
    ax.set_xlim(*s["range"])
for ax in list(axs.flat)[len(lst):]:
    ax.axis("off")
fig.suptitle("diatomspec built-in emission systems (method B, T_rot = 2000 K, 300 K for H2, T_vib = 4000 K; "
             "wavelength in air / nm, CO 4th positive in vacuum)", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.985))
fig.savefig(out, dpi=110)
fig.suptitle("")
fig.savefig(out.parents[1] / "report" / "fig" / "systems.pdf")
print(out)

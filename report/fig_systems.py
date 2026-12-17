"""Overview figure of the built-in band systems for the report -> fig/systems.pdf,
and the nu00 check table -> systems_table.tex."""
import pathlib
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from diatomspec import systems  # noqa: E402

plt.rcParams.update({"font.size": 6, "axes.linewidth": 0.4, "lines.linewidth": 0.4,
                     "xtick.major.width": 0.4, "ytick.major.width": 0.4,
                     "font.family": "DejaVu Sans"})
lst = systems.list_systems()
ncol = 5
nrow = -(-len(lst) // ncol)
fig, axs = plt.subplots(nrow, ncol, figsize=(7.0, 1.25 * nrow))
for ax, s in zip(axs.flat, lst):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = systems.simulate(s["key"])
    ax.plot(r["x"], r["y"], color="C0")
    ax.set_title(s["key"].replace("_", " "), fontsize=6, pad=2)
    ax.set_yticks([])
    ax.tick_params(labelsize=5, pad=1, length=2)
    ax.set_xlim(*s["range"])
for ax in list(axs.flat)[len(lst):]:
    ax.axis("off")
fig.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.3)
fig.savefig(HERE / "fig" / "systems.pdf")

rows = []
for s in lst:
    c = systems.load_system(s["key"])["system"]
    t, i = c.get("nu00_table"), c.get("nu00_from_Te")
    lo, hi = s["range"]
    rng = f"{lo:g}--{hi:g}"
    if t is None:
        chk = r"\multicolumn{2}{c}{詳細入力} "
    else:
        chk = f"{t:.2f} & {i - t:+.2f} "
    rows.append(f"{s['key'].replace('_', r'\_')} & {rng} & {chk}\\\\")
(HERE / "systems_table.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
print(len(rows))

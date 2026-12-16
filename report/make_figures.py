"""Figures for the diatomspec report (run with the env_duo interpreter; needs DUO_EXE)."""
import json, pathlib, sys, tomllib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from diatomspec import cli, duo                       # noqa: E402
from diatomspec.model import molecule_from_dict        # noqa: E402
from diatomspec.spectrum import BandSpec               # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 0.7,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "legend.frameon": False, "font.family": "DejaVu Sans"})
FIG = HERE / "fig"
stats = {}

def load(name):
    with open(REPO / "examples" / name, "rb") as fh:
        return tomllib.load(fh)

# Fig. 2: overview spectra of the three systems (method B)
fig, axs = plt.subplots(3, 1, figsize=(7.0, 5.2))
for ax, (name, rng, fwhm, title) in zip(axs, [
        ("n2_sps.toml", (290, 410), 0.1, r"N$_2$ C$^3\Pi_u$–B$^3\Pi_g$ (SPS)"),
        ("n2_fps.toml", (560, 1100), 0.3, r"N$_2$ B$^3\Pi_g$–A$^3\Sigma_u^+$ (FPS)"),
        ("n2p_fns.toml", (350, 480), 0.1, r"N$_2^+$ B$^2\Sigma_u^+$–X$^2\Sigma_g^+$ (FNS)")]):
    cfg = load(name)
    cfg["simulation"]["spectrum"].update(range=list(rng), fwhm=fwhm)
    _, rows, (x, y, _) = cli.run(cfg, "B")
    ax.plot(x, y, color="C0")
    ax.set_xlim(*rng); ax.set_ylim(0, 1.08)
    ax.text(0.01, 0.85, title + f"   FWHM {fwhm} nm", transform=ax.transAxes)
    ax.set_ylabel("Rel. int.")
    stats[name] = len(rows)
axs[-1].set_xlabel("Wavelength in air (nm)")
fig.tight_layout(h_pad=0.3)
fig.savefig(FIG / "spectra.pdf")

# Fig. 3: FPS 2-0 head region, B vs A (calibrated) vs A (refined)
cfg = load("n2_fps.toml")
t = cfg["simulation"]["transitions"][0]
t["v_upper"], t["v_lower"], t["Jmax"] = [2], [0], 50
cfg["simulation"]["spectrum"].update(range=[772.8, 775.8], fwhm=0.01, step=0.0005)
res = {}
for key, m, ref in (("B", "B", False), ("Acal", "A", False), ("Aref", "A", True)):
    cfg["duo"]["refine"] = ref
    _, rows, (x, y, _) = cli.run(cfg, m)
    res[key] = y
fig, ax = plt.subplots(figsize=(3.4, 2.6))
ax.plot(x, res["B"], color="k", label="Method B")
ax.plot(x, res["Acal"] + 1.1, color="C1", label="Method A (v=0 calibrated)")
ax.plot(x, res["Aref"] + 2.2, color="C2", label="Method A (refined)")
ax.plot(x, res["Acal"] - res["B"] - 0.6, color="C1", lw=0.5)
ax.plot(x, res["Aref"] - res["B"] - 1.3, color="C2", lw=0.5)
ax.set_yticks([]); ax.set_xlabel("Wavelength in air (nm)")
for yy, lab, col in ((0.75, "Method B", "k"), (1.85, "Method A (v=0 calibrated)", "C1"),
                     (2.95, "Method A (refined)", "C2")):
    ax.text(775.75, yy, lab, fontsize=6, color=col, ha="right")
ax.set_ylim(-1.9, 3.4)
ax.text(772.85, -0.45, "A(cal)−B", fontsize=6, color="C1")
ax.text(772.85, -1.15, "A(ref)−B", fontsize=6, color="C2")
fig.tight_layout(); fig.savefig(FIG / "fps20.pdf")
for k in ("Acal", "Aref"):
    lags = np.arange(-80, 81)
    c = [np.dot(np.roll(res[k], l), res["B"]) for l in lags]
    l = lags[int(np.argmax(c))]
    stats[f"fps20_shift_{k}"] = l * 0.0005 / 774.3 ** 2 * 1e7
    stats[f"fps20_rms_{k}"] = float(np.sqrt(np.mean((res[k] - res["B"]) ** 2)))

# Fig. 4: refinement residuals (FPS, B v=0-3, A v=0-2, J<=40)
mol = molecule_from_dict(load("n2_fps.toml"))
spec = BandSpec("B", "A", [0, 1, 2, 3], [0, 1, 2], Jmax=40)
r = duo.refine(mol, spec, atoms=["N-14", "N-14"], iterations=6)
# residuals before refinement: rerun with zero corrections through the same path
r0 = duo.refine(mol, spec, atoms=["N-14", "N-14"], iterations=0)
fig, axs = plt.subplots(1, 2, figsize=(3.4, 2.3), sharey=True)
for ax, rr, title in ((axs[0], r0, "before"), (axs[1], r, "after")):
    for n, col in (("B", "C3"), ("A", "C0")):
        pts = [(lab[2], val) for lab, val in rr["residuals"] if lab[0] == n]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=3, color=col,
                   label=n + (r"$^3\Pi_g$" if n == "B" else r"$^3\Sigma_u^+$"))
    ax.axhline(0, color="gray", lw=0.4)
    ax.set_title(f"{title}: rms {rr['rms_final']:.3f} cm$^{{-1}}$", fontsize=7)
    ax.set_xlabel("$J$")
axs[0].set_ylabel(r"Duo − method B (cm$^{-1}$)")
axs[0].legend(fontsize=6, loc="center right", handletextpad=0.1)
fig.tight_layout(); fig.savefig(FIG / "refine.pdf")
stats.update(refine_rms0=r0["rms_final"], refine_rms=r["rms_final"], refine_hist=r["history"],
             refine_ndata=r["n_data"], refine_npar=r["n_param"],
             refine_pec=r["pec_corr"], refine_bob=r["bobrot"])
json.dump(stats, open(HERE / "stats.json", "w"), indent=1)
print(json.dumps(stats, indent=1))

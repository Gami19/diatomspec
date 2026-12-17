"""Figures for the theory chapter: fig/hund_2pi.pdf, fig/n2_pot.pdf"""
import pathlib
import sys
import tomllib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from diatomspec.model import ElectronicState, molecule_from_dict  # noqa: E402
from diatomspec.hamiltonian import solve_level  # noqa: E402
from diatomspec.vibration import make_potential, dvr_states  # noqa: E402

plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "lines.linewidth": 0.8,
                     "font.family": "DejaVu Sans"})

# (1) 2Pi reduced term values (E - B[(J+1/2)^2-1]) / B for several Y = A/B
fig, ax = plt.subplots(figsize=(3.3, 2.4))
for Y, c in ((-7.5, "C0"), (2.0, "C1"), (40.0, "C2")):
    st = ElectronicState("X", 1, 0.5, levels={0: dict(T=0, B=1.0, A=Y)})
    sol = solve_level(st, 0, 40.5)
    for k in (0, 1):
        J = np.array(sorted(sol))
        E = np.array([sorted({round(l.energy, 9) for l in sol[j][1]})[k] if len(
            {round(l.energy, 9) for l in sol[j][1]}) > k else np.nan for j in J])
        ax.plot(J, (E - ((J + 0.5) ** 2 - 1)) / (J + 0.5), color=c,
                label=f"Y = {Y:g}" if k == 0 else None)
ax.axhline(1, color="k", lw=0.4, ls=":")
ax.axhline(-1, color="k", lw=0.4, ls=":")
ax.set_xlabel("J")
ax.set_ylabel(r"$(F - B[(J+\frac{1}{2})^2-1])\,/\,B(J+\frac{1}{2})$")
ax.legend(frameon=False)
ax.set_ylim(-4, 4)
fig.tight_layout(pad=0.3)
fig.savefig(HERE / "fig" / "hund_2pi.pdf")

# (2) N2 C and B potentials with vibrational wavefunctions
with open(HERE.parent / "examples" / "n2_sps.toml", "rb") as fh:
    mol = molecule_from_dict(tomllib.load(fh))
mu = mol.reduced_mass
fig, ax = plt.subplots(figsize=(3.3, 2.6))
grid = np.linspace(0.85, 2.2, 700)
for name, vmax, c in (("B", 9, "C0"), ("C", 4, "C3")):
    st = mol.states[name]
    pot = make_potential(st, mu, vmax)
    T0 = st.constants(0)["T"] - st.G(0)
    U = pot(grid)
    E, V = dvr_states(pot, mu, grid, vmax + 1)
    m = U < (E[-1] + 3000)
    ax.plot(grid[m], (U[m] + T0) / 1e3, color=c)
    for v in range(vmax + 1):
        scale = 600 / np.abs(V[:, v]).max()
        w = V[:, v] * scale
        ins = np.abs(V[:, v]) > 1e-3 * np.abs(V[:, v]).max()
        ax.plot(grid[ins], (E[v] + T0 + w[ins]) / 1e3, color=c, lw=0.4)
ax.set_xlabel("r / Å")
ax.set_ylabel(r"energy / $10^3$ cm$^{-1}$")
ax.text(1.42, 91, r"C$^3\Pi_u$", color="C3")
ax.text(1.6, 62, r"B$^3\Pi_g$", color="C0")
fig.tight_layout(pad=0.3)
fig.savefig(HERE / "fig" / "n2_pot.pdf")
print("ok")

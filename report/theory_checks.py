"""Numerical checks of the theoretical formulas quoted in the report (section 2-4).
Writes theory_checks.json."""
import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from diatomspec.model import ElectronicState  # noqa: E402
from diatomspec.hamiltonian import solve_level  # noqa: E402
from diatomspec.transitions import determine_eta, rotational_lines  # noqa: E402
from diatomspec.vibration import (rkr_turning_points, dvr_states, Potential,  # noqa: E402
                                  HBAR2_2)

out = {}


def levels(st, Jmax, v=0):
    return [l for _, lv in solve_level(st, v, Jmax).values() for l in lv]


# 1. 2Sigma+: F1 = BN(N+1) - D[N(N+1)]^2 + gN/2, F2 = ... - g(N+1)/2  (exact)
B, D, g = 1.9, 6.4e-6, 0.0073
st = ElectronicState("X", 0, 0.5, equilibrium={}, levels={0: dict(T=0, B=B, D=D, gamma=g)})
err = 0.0
for l in levels(st, 150.5):
    N = l.N
    x = N * (N + 1)
    ref = B * x - D * x * x + (g * N / 2 if l.J == N + 0.5 else -g * (N + 1) / 2)
    err = max(err, abs(l.energy - ref))
out["2Sigma"] = err

# 2. 3Sigma-: J=N level (F2) = BN(N+1) - D[N(N+1)]^2 + 2/3 lambda - gamma (exact)
lam, g3 = 1.98475, -0.0084254
st = ElectronicState("X", 0, 1.0, reflection="-", levels={0: dict(T=0, B=1.4377, D=4.84e-6,
                                                                  **{"lambda": lam}, gamma=g3)})
err = 0.0
sol = solve_level(st, 0, 100)
for J, (_, lv) in sol.items():
    if J < 1:
        continue
    # F2 is the level with N = J (unique level of its parity with N=J)
    cand = [l for l in lv if l.N == round(J) and l.F == 2]
    N = round(J)
    x = N * (N + 1)
    ref = 1.4377 * x - 4.84e-6 * x * x + 2 / 3 * lam - g3
    err = max(err, min(abs(l.energy - ref) for l in cand))
out["3Sigma_F2"] = err

# 3. 2Pi Hill-Van Vleck (D = 0)
A, B = -139.21, 18.55
st = ElectronicState("X", 1, 0.5, levels={0: dict(T=0, B=B, A=A)})
Y = A / B
err = 0.0
for l in levels(st, 200.5):
    J = l.J
    root = 0.5 * B * math.sqrt(4 * (J + 0.5) ** 2 + Y * (Y - 4))
    base = B * ((J + 0.5) ** 2 - 1)
    if J == 0.5:
        refs = [base + root] if A < 0 else [base - root]
        refs = [base - root, base + root]
    else:
        refs = [base - root, base + root]
    err = max(err, min(abs(l.energy - r) for r in refs))
out["2Pi_HVV"] = err

# 4. 2Pi1/2 Lambda doubling in the case (a) limit: |E_e - E_f| -> (p+2q)(J+1/2)
p, q = 0.02, 0.001
res = []
for A in (100.0, 1000.0, 10000.0):
    st = ElectronicState("X", 1, 0.5, levels={0: dict(T=0, B=1.0, A=A, p=p, q=q)})
    J = 5.5
    lv = solve_level(st, 0, J)[J][1]
    low = sorted(lv, key=lambda l: l.energy)[:2]          # Omega = 1/2 pair (A > 0)
    e = [l.energy for l in low if l.ef == "e"][0]
    f = [l.energy for l in low if l.ef == "f"][0]
    res.append(dict(A_over_B=A, e_minus_f=e - f, ref=(p + 2 * q) * (J + 0.5)))
out["LD_2Pi12"] = res

# 5. Honl-London factors 1Sigma-1Sigma and 1Pi-1Sigma (ratios at J'' = 10)
def hl(up, lo, Jl=10):
    lu = solve_level(up, 0, Jl + 2)
    ll = solve_level(lo, 0, Jl + 2)
    eta = determine_eta(up, lo)
    S = {}
    for ln in rotational_lines(up, lo, lu, ll, eta):
        if ln.lower.J == Jl:
            S[ln.branch] = S.get(ln.branch, 0.0) + ln.S_rot
    return S


sig = lambda n, r="+": ElectronicState(n, 0, 0.0, reflection=r, levels={0: dict(T=0, B=1.0)})
pi1 = ElectronicState("P", 1, 0.0, levels={0: dict(T=20000, B=1.0)})
s_ss = hl(ElectronicState("U", 0, 0.0, levels={0: dict(T=20000, B=1.0)}), sig("L"))
s_ps = hl(pi1, sig("L"))
out["HL_SS"] = dict(R=s_ss.get("R"), P=s_ss.get("P"), ref_R=11, ref_P=10)
out["HL_PS"] = dict(R=s_ps.get("R"), Q=s_ps.get("Q"), P=s_ps.get("P"),
                    ref_R=12 / 2, ref_Q=21 / 2, ref_P=9 / 2)

# 6. sum rule for 3Pi-3Pi: sum over lower levels of S from one upper level = 2J'+1
up = ElectronicState("C", 1, 1.0, levels={0: dict(T=29000, B=1.82, A=39.2)})
lo = ElectronicState("B", 1, 1.0, levels={0: dict(T=0, B=1.63, A=42.2)})
lu, ll = solve_level(up, 0, 30), solve_level(lo, 0, 31)
eta = determine_eta(up, lo)
tot = {}
for ln in rotational_lines(up, lo, lu, ll, eta, min_strength=0.0):
    k = (ln.upper.J, ln.upper.parity, ln.upper.idx)
    tot[k] = tot.get(k, 0.0) + ln.S_rot
dev = max(abs(s / (2 * k[0] + 1) - 1) for k, s in tot.items() if k[0] <= 29)
out["sumrule_3Pi"] = dev

# 7. Morse oscillator (N2 X-like): WKB width 2f vs exact Morse width; DVR vs exact G(v)
we, wexe, mu = 2358.57, 14.324, 7.00153721
De = we ** 2 / (4 * wexe)
a = math.sqrt(wexe * mu / HBAR2_2)
Be = 1.99824
re = math.sqrt(HBAR2_2 / (mu * Be))
st = ElectronicState("X", 0, 0.0, equilibrium=dict(we=we, wexe=wexe, Be=Be, alphae=0.017318))
vs, U, ri, ro = rkr_turning_points(st, mu, 20)
s = np.sqrt(U / De)
width_exact = np.log((1 + s) / (1 - s)) / a
out["RKR_width_relerr"] = float(np.max(np.abs((ro - ri) - width_exact) / width_exact))
morse = Potential(lambda r: De * (1 - np.exp(-a * (np.asarray(r) - re))) ** 2, re - 0.3, re + 1.0,
                  "morse")
grid = np.linspace(0.75, 2.6, 700)
E, V = dvr_states(morse, mu, grid, 21)
Gx = np.array([we * (v + .5) - wexe * (v + .5) ** 2 for v in range(21)])
out["DVR_morse_maxerr"] = float(np.max(np.abs(E - Gx)))

# 8. centrifugal distortion from second-order perturbation theory vs Kratzer 4B^3/w^2
E, V = dvr_states(morse, mu, grid, 60)
Br = HBAR2_2 / (mu * grid ** 2)
M = V.T @ (Br[:, None] * V)
D0 = sum(M[0, k] ** 2 / (E[k] - E[0]) for k in range(1, 60))
out["D0_pert"] = float(D0)
out["D_kratzer"] = 4 * Be ** 3 / we ** 2
out["B0_expect"] = float(M[0, 0])
out["B0_dunham"] = Be - 0.017318 * 0.5

# 9. Fortrat parabola head (1Sigma-1Sigma, B' = 1.8, B'' = 1.9)
up = ElectronicState("U", 0, 0.0, levels={0: dict(T=20000, B=1.8)})
lo = ElectronicState("L", 0, 0.0, levels={0: dict(T=0, B=1.9)})
lu, ll = solve_level(up, 0, 60), solve_level(lo, 0, 61)
nu = max(ln.wavenumber for ln in rotational_lines(up, lo, lu, ll, determine_eta(up, lo)))
out["head_numeric"] = nu - 20000
out["head_parabola"] = (1.8 + 1.9) ** 2 / (4 * (1.9 - 1.8))

# 10. OH X2Pi v=0 Lambda doubling with literature p, q (examples/oh_ax.toml)
import tomllib
from diatomspec.model import molecule_from_dict
with open(HERE.parent / "examples" / "oh_ax.toml", "rb") as fh:
    mol = molecule_from_dict(tomllib.load(fh))
sol = solve_level(mol.states["X"], 0, 3.5)
oh = []
for J, om in ((1.5, 1.5), (0.5, 0.5), (2.5, 1.5)):
    lv = [l for l in sol[J][1] if l.omega == om]
    e = [l for l in lv if l.ef == "e"][0]
    f = [l for l in lv if l.ef == "f"][0]
    oh.append(dict(J=J, Omega=om, e_minus_f_MHz=(e.energy - f.energy) * 29979.2458))
out["OH_LD"] = oh

(HERE / "theory_checks.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

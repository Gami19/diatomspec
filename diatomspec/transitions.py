"""Rotational line strengths between eigenlevels of two electronic states.

For upper level |u> = sum_i c_i |Lambda'_i Sigma'_i Omega'_i J'> and lower
level |l>, the rotational line strength (summed over M' and M'') is

    S = (2J'+1)(2J''+1) | sum_ij c_i c_j (-1)^(J'-Omega'_i)
                          (J' 1 J''; -Omega'_i q Omega''_j) mu_q |^2

with q = Lambda'_i - Lambda''_j, Delta Sigma = 0 and |mu_q| = 1 (the
electronic-vibrational part is applied separately). The relative sign eta of
mu for the -Lambda components is fixed by requiring the parity selection
rule (+ <-> -) to hold exactly; this is verified, not assumed.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .hamiltonian import parity_blocks, BasisState
from .model import ElectronicState
from .wigner import wigner_3j

BRANCH = {-1: "P", 0: "Q", 1: "R"}   # Delta J = J' - J''


def tdm_matrix(up: ElectronicState, lo: ElectronicState,
               bu: list[BasisState], bl: list[BasisState],
               Ju: float, Jl: float, eta: int) -> np.ndarray:
    M = np.zeros((len(bu), len(bl)))
    for i, (lu, su, ou) in enumerate(bu):
        for j, (ll, sl, ol) in enumerate(bl):
            if abs(su - sl) > 1e-9:
                continue
            q = lu - ll
            if abs(q) > 1 + 1e-9:
                continue
            positive = (lu + ll) > 0 or (lu == 0 and ll == 0)
            mu = 1.0 if positive else float(eta)
            w = wigner_3j(Ju, 1, Jl, -ou, q, ol)
            if w:
                M[i, j] = (-1) ** (round(Ju - ou) % 2) * w * mu
    return M * math.sqrt((2 * Ju + 1) * (2 * Jl + 1))


def allowed_electronic(up: ElectronicState, lo: ElectronicState) -> bool:
    if abs(up.S - lo.S) > 1e-9:
        return False
    if abs(up.Lambda - lo.Lambda) > 1:
        return False
    if up.Lambda == 0 and lo.Lambda == 0 and up.reflection != lo.reflection:
        return False
    if up.gu and lo.gu and up.gu == lo.gu:
        return False
    return True


def determine_eta(up: ElectronicState, lo: ElectronicState) -> int:
    """Choose eta = +/-1 so that same-parity transitions vanish."""
    from .hamiltonian import basis
    J = max(up.Lambda, lo.Lambda) + up.S + 3.0
    leak = {}
    for eta in (1, -1):
        total, ref = 0.0, 0.0
        for dJ in (-1, 0, 1):
            Jl = J - dJ
            bu, bl = basis(up, J), basis(lo, Jl)
            Pu, Pl = parity_blocks(up, J, bu), parity_blocks(lo, Jl, bl)
            M = tdm_matrix(up, lo, bu, bl, J, Jl, eta)
            for pu in (1, -1):
                for pl in (1, -1):
                    if Pu[pu].shape[1] == 0 or Pl[pl].shape[1] == 0:
                        continue
                    s = float(np.sum((Pu[pu].T @ M @ Pl[pl]) ** 2))
                    if pu == pl:
                        total += s
                    else:
                        ref += s
        leak[eta] = total / ref if ref else math.inf
    eta = min(leak, key=leak.get)
    if leak[eta] > 1e-10:
        raise RuntimeError(f"parity selection rule cannot be satisfied: {leak}")
    return eta


@dataclass
class Line:
    upper: object      # Level
    lower: object      # Level
    branch: str
    wavenumber: float  # cm^-1 (E_upper - E_lower)
    S_rot: float       # rotational (Honl-London-like) line strength


def rotational_lines(up: ElectronicState, lo: ElectronicState,
                     up_levels: dict, lo_levels: dict, eta: int,
                     min_strength: float = 1e-12) -> list[Line]:
    """All E1 lines between two solved vibrational levels.

    up_levels/lo_levels: output of hamiltonian.solve_level.
    """
    lines = []
    for Ju, (bu, lvu) in up_levels.items():
        for dJ in (-1, 0, 1):
            Jl = Ju - dJ
            if Jl not in lo_levels:
                continue
            if Ju == 0 and Jl == 0:
                continue
            bl, lvl = lo_levels[Jl]
            M = tdm_matrix(up, lo, bu, bl, Ju, Jl, eta)
            Cu = np.array([l.vec for l in lvu]).T
            Cl = np.array([l.vec for l in lvl]).T
            S = (Cu.T @ M @ Cl) ** 2
            for a, lu in enumerate(lvu):
                for b, ll in enumerate(lvl):
                    if S[a, b] < min_strength or lu.parity == ll.parity:
                        continue
                    lines.append(Line(lu, ll, BRANCH[dJ], lu.energy - ll.energy,
                                      float(S[a, b])))
    return lines


def branch_label(line: Line) -> str:
    """e.g. 'R12' using F labels (or energy indices when F is undefined)."""
    fu = line.upper.F if line.upper.F is not None else line.upper.idx
    fl = line.lower.F if line.lower.F is not None else line.lower.idx
    return f"{line.branch}{fu}{fl}"

"""Potential curves from spectroscopic constants and Franck--Condon factors.

* RKR turning points from G(v) and B(v) (first-order RKR).
* Morse potential from we, wexe, Be.
* Rotationless vibrational wavefunctions by sinc-DVR (Colbert & Miller 1992).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import warnings

import numpy as np
from scipy.interpolate import PchipInterpolator

from .model import ElectronicState

# hbar^2 / (2 * amu * Angstrom^2) in cm^-1  (B = HBAR2_2 / (mu r^2))
HBAR2_2 = 16.857629206


def r_e(state: ElectronicState, mu: float) -> float:
    return math.sqrt(HBAR2_2 / (mu * state.Be_pot()))


def rkr_turning_points(state: ElectronicState, mu: float, vmax: float,
                       dv: float = 0.25, nquad: int = 96):
    """Return arrays (v, U, r_in, r_out) for v from -0.49 up to vmax."""
    x, w = np.polynomial.legendre.leggauss(nquad)
    vs = np.concatenate([[-0.49, -0.47, -0.44, -0.4, -0.35, -0.28, -0.2, -0.1],
                         np.arange(0.0, vmax + 1e-9, dv)])
    G, B = state.G_pot, state.B_pot
    r_in, r_out, U = [], [], []
    for v in vs:
        smax = math.sqrt(v + 0.5)
        s = 0.5 * smax * (x + 1.0)
        ws = 0.5 * smax * w
        vp = v - s ** 2
        dG = G(v) - G(vp)
        if np.any(dG <= 0):
            raise ValueError(f"{state.name}: G(v) not increasing below v={v}")
        k = 2 * s / np.sqrt(dG)
        f = math.sqrt(HBAR2_2 / mu) * np.sum(ws * k)
        g = math.sqrt(mu / HBAR2_2) * np.sum(ws * k * B(vp))
        root = math.sqrt(f * f + f / g)
        r_in.append(root - f)
        r_out.append(root + f)
        U.append(G(v))
    return vs, np.array(U), np.array(r_in), np.array(r_out)


@dataclass
class Potential:
    """U(r) in cm^-1 above the minimum; r in Angstrom."""

    func: object
    r_min: float
    r_max: float
    kind: str

    def __call__(self, r):
        return self.func(r)


def rkr_potential(state: ElectronicState, mu: float, vmax: float) -> Potential:
    vs, U, ri, ro = rkr_turning_points(state, mu, vmax)
    re = r_e(state, mu)
    r = np.concatenate([ri[::-1], [re], ro])
    u = np.concatenate([U[::-1], [0.0], U])
    spline = PchipInterpolator(r, u, extrapolate=False)
    # inner wall: exponential through the two innermost points
    r1, r2, u1, u2 = ri[-1], ri[-2], U[-1], U[-2]
    b_in = math.log(u1 / u2) / (r2 - r1)
    # outer branch: Morse-like approach to a dissociation limit
    e = state.equilibrium
    D = e["we"] ** 2 / (4 * e["wexe"]) if e.get("wexe", 0) > 0 else 3 * U[-1]
    D = max(D, 1.5 * U[-1])
    slope = (U[-1] - U[-2]) / (ro[-1] - ro[-2])
    a_out = slope / (D - U[-1])
    r_lo, r_hi = ri[-1], ro[-1]

    def func(rr):
        rr = np.asarray(rr, dtype=float)
        out = np.empty_like(rr)
        inner, outer = rr < r_lo, rr > r_hi
        mid = ~(inner | outer)
        out[mid] = spline(rr[mid])
        out[inner] = u1 * np.exp(b_in * (r1 - rr[inner]))
        out[outer] = U[-1] + (D - U[-1]) * (1 - np.exp(-a_out * (rr[outer] - r_hi)))
        return out

    return Potential(func, r_lo, r_hi, "rkr")


def morse_potential(state: ElectronicState, mu: float) -> Potential:
    e = state.equilibrium
    De = e["we"] ** 2 / (4 * e["wexe"])
    a = math.sqrt(e["wexe"] * mu / HBAR2_2)
    re = r_e(state, mu)

    def func(rr):
        rr = np.asarray(rr, dtype=float)
        return De * (1 - np.exp(-a * (rr - re))) ** 2

    return Potential(func, re - 3 / a, re + 6 / a, "morse")


def make_potential(state: ElectronicState, mu: float, vmax: int, kind: str = "rkr"):
    if kind == "rkr":
        return rkr_potential(state, mu, vmax + 2)
    if kind == "morse":
        return morse_potential(state, mu)
    raise ValueError(f"unknown potential kind {kind!r}")


def dvr_states(pot: Potential, mu: float, grid: np.ndarray, nstates: int):
    """Sinc-DVR eigenvalues (cm^-1 above minimum) and grid eigenvectors.

    Columns of the returned vectors are normalised as sum(vec**2) = 1.
    """
    n = len(grid)
    dr = grid[1] - grid[0]
    i = np.arange(n)
    d = i[:, None] - i[None, :]
    with np.errstate(divide="ignore"):
        T = np.where(d == 0, math.pi ** 2 / 3, 2.0 / np.where(d == 0, 1, d) ** 2)
    T = T * (-1.0) ** np.abs(d) * HBAR2_2 / (mu * dr ** 2)
    H = T + np.diag(pot(grid))
    E, V = np.linalg.eigh(H)
    V = V[:, :nstates]
    # fix sign: positive at the inner lobe
    for k in range(V.shape[1]):
        j = int(np.argmax(np.abs(V[:, k]) > 1e-3 * np.abs(V[:, k]).max()))
        if V[j, k] < 0:
            V[:, k] *= -1
    return E[:nstates], V


@dataclass
class BandFactors:
    fcf: np.ndarray            # |<v'|v''>|^2, shape (nv', nv'')
    R2: np.ndarray             # |<v'|mu(r)|v''>|^2 (relative units)
    r_centroid: np.ndarray
    E_upper: np.ndarray        # DVR vibrational energies (check against G(v))
    E_lower: np.ndarray


def band_factors(upper: ElectronicState, lower: ElectronicState, mu: float,
                 vmax_upper: int, vmax_lower: int, kind: str = "rkr",
                 tdm_poly: list[float] | None = None, npts: int = 700) -> BandFactors:
    """FCFs and band strengths. tdm_poly: mu(r) = sum c_k (r - r_ref)^k with
    r_ref = mean of the two r_e (coefficients in Angstrom^-k)."""
    pu = make_potential(upper, mu, vmax_upper, kind)
    pl = make_potential(lower, mu, vmax_lower, kind)
    lo = min(pu.r_min, pl.r_min) - 0.35
    hi = max(pu.r_max, pl.r_max) + 0.7
    lo = max(lo, 0.3)
    grid = np.linspace(lo, hi, npts)
    Eu, Vu = dvr_states(pu, mu, grid, vmax_upper + 1)
    El, Vl = dvr_states(pl, mu, grid, vmax_lower + 1)
    ov = Vu.T @ Vl
    rref = 0.5 * (r_e(upper, mu) + r_e(lower, mu))
    rc = (Vu.T @ (grid[:, None] * Vl)) / np.where(np.abs(ov) > 1e-12, ov, np.nan)
    if tdm_poly:
        m = sum(c * (grid - rref) ** k for k, c in enumerate(tdm_poly))
        R = Vu.T @ (m[:, None] * Vl)
    else:
        R = ov
    for st, E in ((upper, Eu), (lower, El)):
        G = np.array([st.G_pot(v) for v in range(len(E))])
        err = np.abs(E - G).max()
        if err > max(2.0, 0.005 * st.equilibrium.get("we", 0.0)):
            warnings.warn(f"{st.name}: DVR levels differ from G(v) by up to {err:.2f} cm-1")
    return BandFactors(ov ** 2, R ** 2, rc, Eu, El)

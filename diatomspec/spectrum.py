"""Line lists, populations and synthetic spectra."""

from __future__ import annotations

from dataclasses import dataclass, field
import csv
import math

import numpy as np
from scipy.signal import fftconvolve
from scipy.special import voigt_profile

from .hamiltonian import solve_level
from .model import Molecule
from .transitions import (allowed_electronic, determine_eta, rotational_lines,
                          branch_label)
from .vibration import band_factors

C2 = 1.438776877  # second radiation constant hc/k, cm K


def vac_to_air(lam_nm):
    """Vacuum -> air wavelength (nm), IAU standard (Morton 2000)."""
    lam = np.asarray(lam_nm, dtype=float)
    s2 = (1e3 / lam) ** 2          # (1/um)^2
    n = 1 + 8.34254e-5 + 2.406147e-2 / (130 - s2) + 1.5998e-4 / (38.9 - s2)
    return lam / n


def air_to_vac(lam_nm, iterations: int = 3):
    lam_air = np.asarray(lam_nm, dtype=float)
    lam = lam_air.copy()
    for _ in range(iterations):
        lam = lam * lam_air / vac_to_air(lam)
    return lam


@dataclass
class BandSpec:
    upper: str
    lower: str
    v_upper: list[int]
    v_lower: list[int]
    Jmax: float = 60
    potential: str = "rkr"                  # "rkr" | "morse"
    tdm_poly: list[float] | None = None     # mu(r) polynomial (relative)
    band_strength: dict[str, float] = field(default_factory=dict)  # "v'-v''": R^2


def compute_lines(mol: Molecule, spec: BandSpec) -> list[dict]:
    up, lo = mol.states[spec.upper], mol.states[spec.lower]
    if not allowed_electronic(up, lo):
        raise ValueError(f"{spec.upper}-{spec.lower}: E1 forbidden (S, Lambda, g/u or +/-)")
    eta = determine_eta(up, lo)
    need_fc = any(f"{a}-{b}" not in spec.band_strength
                  for a in spec.v_upper for b in spec.v_lower)
    bf = None
    if need_fc:
        if mol.reduced_mass is None:
            raise ValueError("reduced mass needed to compute Franck-Condon factors")
        bf = band_factors(up, lo, mol.reduced_mass, max(spec.v_upper),
                          max(spec.v_lower), spec.potential, spec.tdm_poly)
    solved_lo = {v: solve_level(lo, v, spec.Jmax + 1) for v in spec.v_lower}
    rows = []
    for vu in spec.v_upper:
        lv_up = solve_level(up, vu, spec.Jmax)
        e0u = min(l.energy for _, lv in lv_up.values() for l in lv)
        for vl in spec.v_lower:
            key = f"{vu}-{vl}"
            if key in spec.band_strength:
                R2, fcf = float(spec.band_strength[key]), math.nan
            else:
                R2, fcf = float(bf.R2[vu, vl]), float(bf.fcf[vu, vl])
            for ln in rotational_lines(up, lo, lv_up, solved_lo[vl], eta):
                if ln.wavenumber <= 0:
                    continue
                u, l = ln.upper, ln.lower
                lam_vac = 1e7 / ln.wavenumber
                rows.append(dict(
                    upper=up.name, v_u=vu, J_u=u.J, p_u="+" if u.parity > 0 else "-",
                    ef_u=u.ef, F_u=u.F, idx_u=u.idx, Omega_u=u.omega, N_u=u.N,
                    E_u=u.energy, E_u_rot=u.energy - e0u,
                    lower=lo.name, v_l=vl, J_l=l.J, p_l="+" if l.parity > 0 else "-",
                    ef_l=l.ef, F_l=l.F, idx_l=l.idx, Omega_l=l.omega, N_l=l.N,
                    E_l=l.energy,
                    branch=ln.branch, label=branch_label(ln),
                    wavenumber=ln.wavenumber, lambda_vac_nm=lam_vac,
                    lambda_air_nm=float(vac_to_air(lam_vac)),
                    S_rot=ln.S_rot, fcf=fcf, R2=R2,
                    g_ns_u=mol.nuclear_weight(up, u.parity),
                    g_ns_l=mol.nuclear_weight(lo, l.parity),
                ))
    return rows


def add_intensities(rows: list[dict], mode: str = "emission", T_rot: float = 300.0,
                    T_vib: float | None = None, units: str = "energy",
                    vib_population: dict | None = None) -> None:
    """Relative intensities (in place).

    emission: I ~ g_ns exp(-E_rot'/kT_rot) N_v' nu^4 (energy) or nu^3 (photons)
              x S_rot x R^2.  N_v' = exp(-G'/kT_vib) or vib_population[v'].
    absorption: integrated cross section ~ g_ns exp(-E''/kT) nu S_rot R^2
              (1 - exp(-c2 nu / T)), one temperature T_rot.
    """
    T_vib = T_vib if T_vib is not None else T_rot
    if mode == "emission":
        e_vib0 = {}
        for r in rows:
            k = (r["upper"], r["v_u"])
            e_vib0[k] = min(e_vib0.get(k, math.inf), r["E_u"] - r["E_u_rot"])
        g0 = min(e_vib0.values()) if e_vib0 else 0.0
        p = 4 if units == "energy" else 3
        for r in rows:
            if vib_population is not None:
                nv = float(vib_population.get(r["v_u"], vib_population.get(str(r["v_u"]), 0.0)))
            else:
                nv = math.exp(-C2 * (e_vib0[(r["upper"], r["v_u"])] - g0) / T_vib)
            r["intensity"] = (r["g_ns_u"] * math.exp(-C2 * r["E_u_rot"] / T_rot) * nv
                              * r["wavenumber"] ** p * r["S_rot"] * r["R2"])
    elif mode == "absorption":
        e0 = min(r["E_l"] for r in rows) if rows else 0.0
        for r in rows:
            nu = r["wavenumber"]
            r["intensity"] = (r["g_ns_l"] * math.exp(-C2 * (r["E_l"] - e0) / T_rot)
                              * nu * (1 - math.exp(-C2 * nu / T_rot))
                              * r["S_rot"] * r["R2"])
    else:
        raise ValueError("mode must be 'emission' or 'absorption'")
    imax = max((r["intensity"] for r in rows), default=1.0) or 1.0
    for r in rows:
        r["intensity"] /= imax


def synthesize(rows: list[dict], axis: str = "wavelength_air", lo: float | None = None,
               hi: float | None = None, step: float = 0.002, profile: str = "gaussian",
               fwhm: float = 0.05, fwhm_lorentz: float = 0.0):
    """Convolve the stick spectrum with a line profile on a uniform grid.

    axis: 'wavelength_air' / 'wavelength_vac' (nm) or 'wavenumber' (cm^-1).
    fwhm, fwhm_lorentz in axis units. profile: gaussian | lorentzian | voigt.
    Returns (x, y) with max(y) = 1.
    """
    col = {"wavelength_air": "lambda_air_nm", "wavelength_vac": "lambda_vac_nm",
           "wavenumber": "wavenumber"}[axis]
    pos = np.array([r[col] for r in rows])
    inten = np.array([r["intensity"] for r in rows])
    return convolve_lines(pos, inten, lo, hi, step, profile, fwhm, fwhm_lorentz)


def convolve_lines(pos, inten, lo: float | None = None, hi: float | None = None,
                   step: float = 0.002, profile: str = "gaussian",
                   fwhm: float = 0.05, fwhm_lorentz: float = 0.0):
    """synthesize() for arrays of line positions and intensities."""
    lo = pos.min() - 5 * fwhm if lo is None else lo
    hi = pos.max() + 5 * fwhm if hi is None else hi
    x = np.arange(lo, hi + step / 2, step)
    stick = np.zeros_like(x)
    m = (pos >= lo) & (pos <= hi)
    f = (pos[m] - lo) / step
    i0 = np.floor(f).astype(int)
    w1 = f - i0
    np.add.at(stick, np.clip(i0, 0, len(x) - 1), inten[m] * (1 - w1))
    np.add.at(stick, np.clip(i0 + 1, 0, len(x) - 1), inten[m] * w1)
    half = max(fwhm, fwhm_lorentz) * (40 if profile != "gaussian" else 5)
    k = np.arange(-half, half + step / 2, step)
    sigma = fwhm / (2 * math.sqrt(2 * math.log(2)))
    if profile == "gaussian":
        ker = np.exp(-0.5 * (k / sigma) ** 2)
    elif profile == "lorentzian":
        g = fwhm / 2
        ker = g / (k ** 2 + g ** 2)
    elif profile == "voigt":
        ker = voigt_profile(k, sigma, fwhm_lorentz / 2)
    else:
        raise ValueError(f"unknown profile {profile!r}")
    y = fftconvolve(stick, ker / ker.sum(), mode="same")
    if y.max() > 0:
        y /= y.max()
    return x, y


LINE_COLUMNS = ["upper", "v_u", "J_u", "p_u", "ef_u", "F_u", "idx_u", "Omega_u", "N_u",
                "lower", "v_l", "J_l", "p_l", "ef_l", "F_l", "idx_l", "Omega_l", "N_l",
                "branch", "label", "wavenumber", "lambda_vac_nm", "lambda_air_nm",
                "E_u", "E_l", "S_rot", "fcf", "R2", "A_einstein", "g_ns_u", "intensity"]


def write_lines(rows: list[dict], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=LINE_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda r: r["wavenumber"]):
            w.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in r.items()})


def write_spectrum(x, y, path: str, axis: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([axis, "intensity"])
        for a, b in zip(x, y):
            w.writerow([f"{a:.5f}", f"{b:.6e}"])

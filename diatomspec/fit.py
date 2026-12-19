"""Fitting measured emission spectra, and deconvolution.

    >>> from diatomspec import fit
    >>> x, y = fit.read_spectrum("measured.csv")
    >>> r = fit.fit_systems(x, y, ["OH_AX", "N2_SPS"], fwhm=0.1, range=(306, 320))
    >>> print(r.report())

Command line:  python -m diatomspec.fit measured.csv --systems OH_AX N2_SPS --fwhm 0.1

Model:  y(x) = sum_k a_k M_k(x + shift; T_rot,k, T_vib,k, widths) + polynomial baseline.
Amplitudes a_k >= 0 and the baseline are linear and are solved exactly at every step
(variable projection); temperatures, widths and the wavelength correction are found by
scipy.optimize.least_squares. With vib="free" each v' has its own amplitude, so the
vibrational distribution need not be a Boltzmann one.

The measured intensities must already be corrected for the relative spectral response
of the instrument: the fit cannot detect or undo that error.
"""
from __future__ import annotations

import argparse
import copy
import csv
import glob
import pathlib
import re
import sys
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, lsq_linear

from .saturation import detect_saturation
from .spectrum import C2, air_to_vac, vac_to_air

T_BOUNDS = (30.0, 30000.0)
DETECTION = 25.0          # chi^2 gain below which a system is reported as not detected


# ---------------------------------------------------------------- data
def convert_axis(x, old: str, new: str):
    """Convert positions between air wavelength, vacuum wavelength and wavenumber."""
    x = np.asarray(x, dtype=float)
    if old == new:
        return x
    vac = {"wavelength_air": air_to_vac, "wavelength_vac": lambda q: q,
           "wavenumber": lambda q: 1e7 / q}[old](x)
    return {"wavelength_air": vac_to_air, "wavelength_vac": lambda q: q,
            "wavenumber": lambda q: 1e7 / q}[new](vac)


def read_spectrum(path) -> tuple[np.ndarray, np.ndarray]:
    """First two numeric columns of a text/CSV file; other lines are skipped.

    Files whose first column is a running channel number (0, 1, 2, ...) followed by
    wavelength and intensity are recognised. Streak camera matrices (first row "ns|nm"
    and wavelengths) give their spectrum averaged over time."""
    raw = pathlib.Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp932", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    from .streak import looks_like_streak, parse_streak
    if looks_like_streak(text):
        return parse_streak(text).spectrum()
    rows = []
    for line in text.splitlines():
        row = []
        for t in re.split(r"\s*[,;\t]\s*|\s+", line.strip()):
            try:
                row.append(float(t))
            except ValueError:
                break
        if len(row) >= 2 and np.isfinite(row[:3]).all():
            rows.append(row)
    data = rows
    three = [r for r in rows if len(r) >= 3]
    if len(three) > 10:                  # longest run of consecutive channel numbers
        cut = np.flatnonzero(np.diff([r[0] for r in three]) != 1) + 1
        run = max(np.split(np.arange(len(three)), cut), key=len)
        if len(run) > 0.9 * len(rows) and three[run[0]][0] in (0, 1):
            data = [three[i][1:3] for i in run]
    if len(data) < 2:
        raise ValueError("2列の数値データが見つかりません（1列目：波長，2列目：強度）")
    x, y = np.array(sorted(tuple(r[:2]) for r in data)).T
    return x, y


class LineArrays:
    """Line list as arrays; intensity() equals spectrum.add_intensities()."""

    def __init__(self, rows: list[dict]):
        self.rows = rows
        self.atom = bool(rows) and rows[0].get("kind") == "atom"   # T_rot = excitation T

        def col(k, t=float):
            return np.array([r[k] for r in rows], dtype=t)

        self.pos = {"wavelength_air": col("lambda_air_nm"),
                    "wavelength_vac": col("lambda_vac_nm"), "wavenumber": col("wavenumber")}
        self.nu = self.pos["wavenumber"]
        self.strength = col("S_rot") * col("R2")
        self.g_u, self.g_l = col("g_ns_u"), col("g_ns_l")
        self.E_u, self.E_rot, self.E_l = col("E_u"), col("E_u_rot"), col("E_l")
        self.E_vib = self.E_u - self.E_rot
        self.v_u = col("v_u", int)
        self.J_u, self.J_l = col("J_u"), col("J_l")
        self.label = np.array([r["label"] for r in rows], dtype=object)
        self.band = np.array([r.get("band") or f"{r['upper']}-{r['lower']} ({r['v_u']},{r['v_l']})"
                              for r in rows], dtype=object)

    def __len__(self):
        return len(self.rows)

    def rotational(self, T_rot, units="energy"):
        """Emission intensity for unit population of the lowest level of every v'."""
        return (self.g_u * np.exp(-C2 * self.E_rot / T_rot) * self.strength
                * self.nu ** (4 if units == "energy" else 3))

    def vib_boltzmann(self, T_vib):
        return np.exp(-C2 * (self.E_vib - self.E_vib.min()) / T_vib)

    def intensity(self, mode="emission", T_rot=300.0, T_vib=None, units="energy",
                  vib_population=None):
        if mode == "emission":
            if vib_population is not None:
                pop = {int(k): float(v) for k, v in vib_population.items()}
                nv = np.array([pop.get(int(v), 0.0) for v in self.v_u])
            else:
                nv = self.vib_boltzmann(T_vib or T_rot)
            y = self.rotational(T_rot, units) * nv
        else:
            y = (self.g_l * np.exp(-C2 * (self.E_l - self.E_l.min()) / T_rot) * self.nu
                 * (1 - np.exp(-C2 * self.nu / T_rot)) * self.strength)
        return y / (y.max() or 1.0)


# ---------------------------------------------------------------- model
class _Grid:
    """Fine uniform grid; sticks are broadened in Fourier space (exact, area preserving)."""

    def __init__(self, lo, hi, step):
        n = int(np.ceil((hi - lo) / step)) + 1
        self.x = lo + step * np.arange(n)
        self.n, self.step = n, step
        self.nfft = 2 ** int(np.ceil(np.log2(2 * n)))
        self.k = 2 * np.pi * np.fft.rfftfreq(self.nfft, step)

    def locate(self, pos):
        f = (pos - self.x[0]) / self.step
        i = np.floor(f).astype(int)
        keep = (i >= 0) & (i < self.n - 1)
        return keep, i[keep], (f - i)[keep]

    def sticks(self, loc, w):
        keep, i, f = loc
        w = w[keep]
        return (np.bincount(i, w * (1 - f), self.n) + np.bincount(i + 1, w * f, self.n))

    def broaden(self, stick, gauss, lorentz, split=True):
        # sharing a line between two grid points adds a variance of step^2/6 on average
        gauss = np.sqrt(max(gauss ** 2 - 8 * np.log(2) * self.step ** 2 / 6, 0.0)) \
            if split else gauss
        ft = np.exp(-(self.k * gauss) ** 2 / (16 * np.log(2)) - 0.5 * abs(self.k) * lorentz)
        return np.fft.irfft(np.fft.rfft(stick, self.nfft) * ft, self.nfft)[:self.n] / self.step


@dataclass
class Component:
    """One emission system in the fit. T_rot / T_vib are starting values."""
    name: str
    lines: LineArrays
    T_rot: float = 1000.0
    T_vib: float = 3000.0
    fit_T_rot: bool = True
    fit_T_vib: bool = True
    vib: str = "boltzmann"          # "boltzmann" | "free"
    units: str = "energy"


@dataclass
class ComponentResult:
    name: str
    T_rot: float
    T_rot_err: float                 # nan when held fixed
    T_vib: float                     # nan for vib="free"
    T_vib_err: float
    share: float                     # fraction of the fitted band emission in the range
    curve: np.ndarray                # on FitResult.x, without baseline; nan outside the range
    populations: dict = field(default_factory=dict)      # v': (N, error), max N = 1
    atom: bool = False               # T_rot is the excitation temperature; no T_vib


@dataclass
class FitResult:
    x: np.ndarray                    # measured positions as given
    y: np.ndarray
    used: np.ndarray                 # mask of fitted points
    model: np.ndarray                # nan outside the fitted range
    baseline: np.ndarray             # outside the fitted range: continued as a constant
    components: list[ComponentResult]
    fwhm: float
    fwhm_err: float
    fwhm_lorentz: float
    fwhm_lorentz_err: float
    shift: float
    shift_err: float
    r2: float
    rms: float                       # residual rms / maximum of the fitted band emission
    correlation: float               # error inflation applied for correlated residuals
    axis: str
    notes: list[str]
    shared_T_rot: bool = False

    @property
    def residual(self):
        return self.y - self.model

    def rows(self):
        """[(quantity, value, error)]"""
        out = []
        for c in self.components:
            if c.atom:
                out.append((f"{c.name} T_exc (K)", c.T_rot, c.T_rot_err))
                out.append((f"{c.name} share (%)", 100 * c.share, np.nan))
                continue
            out.append((f"{c.name} T_rot (K)", c.T_rot, c.T_rot_err))
            if c.populations:
                out += [(f"{c.name} N(v'={v})", n, e) for v, (n, e) in c.populations.items()]
            else:
                out.append((f"{c.name} T_vib (K)", c.T_vib, c.T_vib_err))
            out.append((f"{c.name} share (%)", 100 * c.share, np.nan))
        u = "cm-1" if self.axis == "wavenumber" else "nm"
        out.append((f"FWHM Gauss ({u})", self.fwhm, self.fwhm_err))
        if self.fwhm_lorentz > 0:
            out.append((f"FWHM Lorentz ({u})", self.fwhm_lorentz, self.fwhm_lorentz_err))
        out.append((f"shift added to x ({u})", self.shift, self.shift_err))
        return out

    def report(self) -> str:
        lines = []
        for name, v, e in self.rows():
            lines.append(f"{name:<34} {v:>12.5g}" + (f"  +- {e:.2g}" if np.isfinite(e) else ""))
        lines.append(f"R^2 = {self.r2:.5f}, residual rms = {100 * self.rms:.2f} % of the maximum, "
                     f"{int(self.used.sum())} points")
        return "\n".join(lines + [f"note: {n}" for n in self.notes])

    def write_csv(self, path):
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow([self.axis, "measured", "fit", "baseline", "residual", "used"]
                       + [c.name for c in self.components])
            for i in range(len(self.x)):
                cell = lambda v: f"{v:.7g}" if np.isfinite(v) else ""    # noqa: E731
                w.writerow([f"{self.x[i]:.6f}"] + [cell(v) for v in (
                    self.y[i], self.model[i], self.baseline[i], self.y[i] - self.model[i])]
                    + [int(self.used[i])] + [cell(c.curve[i]) for c in self.components])


def _correlation_factor(r):
    """sqrt of the integrated autocorrelation of the residual (1 for white noise)."""
    r = r - r.mean()
    n, v = len(r), float(r @ r)
    if n < 20 or v == 0:
        return 1.0
    s, limit = 1.0, 2 / np.sqrt(n)
    for k in range(1, n // 4):
        rho = float(r[:-k] @ r[k:]) / v
        if rho < limit:
            break
        s += 2 * rho
    return float(np.sqrt(s))


def fit_spectrum(x, y, components: list[Component], *, fwhm: float, fwhm_lorentz: float = 0.0,
                 range=None, exclude=(), axis: str = "wavelength_air", baseline: int = 0,
                 fit_fwhm: bool = True, fit_lorentz: bool = False, fit_shift: bool = True,
                 max_shift: float | None = None, share_T_rot: bool = False,
                 drop=None) -> FitResult:
    """Simultaneous fit of one or more emission systems.

    fwhm          starting value of the Gaussian instrument width (axis units); the fit
                  searches between 1/4 and 4 times this value
    fwhm_lorentz  starting value / fixed value of the Lorentzian width (0: none)
    range         (lo, hi) of the points to use;  exclude: list of (lo, hi) to leave out
    baseline      degree of the baseline polynomial (-1: none)
    max_shift     largest wavelength correction (default 3 x fwhm)
    drop          mask of points not to use, in the order of x (e.g. saturated pixels:
                  saturation.detect_saturation(x, y).mask)
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    drop = np.zeros(len(x), bool) if drop is None else np.asarray(drop, bool)[o]
    if not components:
        raise ValueError("発光系が選ばれていません")
    if not fwhm > 0:
        raise ValueError("FWHM は正の値にしてください")
    lo, hi = (x[0], x[-1]) if range is None else sorted(range)
    inside = (x >= lo) & (x <= hi)
    used = inside.copy()
    for a, b in exclude:
        used &= ~((x >= min(a, b)) & (x <= max(a, b)))
    n_drop = int(np.count_nonzero(used & drop))
    used &= ~drop
    fit_lorentz = fit_lorentz and fwhm_lorentz > 0
    max_shift = 3 * fwhm if max_shift is None else max_shift
    nb = baseline + 1
    xu, yu = x[used], y[used]
    if len(xu) < 10:
        raise ValueError("フィットに使える点が少なすぎます（範囲と実測データを確かめてください）")
    notes: list[str] = []
    if n_drop:
        notes.append(f"飽和の疑いがある {n_drop} 点を使っていません")

    margin = 20 * fwhm + max_shift + 20 * fwhm_lorentz
    grid = _Grid(xu[0] - margin, xu[-1] + margin, max(fwhm / 24, (hi - lo + 2 * margin) / 2 ** 20))
    locs, vlist, fit_tv = [], [], []
    for c in components:
        loc = grid.locate(c.lines.pos[axis])
        near = (c.lines.pos[axis] >= xu[0] - fwhm) & (c.lines.pos[axis] <= xu[-1] + fwhm)
        if not near.any():
            raise ValueError(f"{c.name}：この範囲に線がありません")
        # upper levels that contribute inside the range, judged at a high T_vib
        w = c.lines.rotational(c.T_rot, c.units) * c.lines.vib_boltzmann(10000.0) * near
        per_v = {int(v): float(w[c.lines.v_u == v].sum()) for v in np.unique(c.lines.v_u)}
        vs = [v for v, s in per_v.items() if s > 2e-3 * sum(per_v.values())]
        locs.append(loc)
        vlist.append(vs)
        ft = c.vib == "boltzmann" and c.fit_T_vib and not c.lines.atom
        if ft and len(vs) < 2:
            ft = False
            notes.append(f"{c.name}：範囲内に v′={vs[0]} のバンドしかないため，T_vib は求めず"
                         f" {c.T_vib:g} K に固定しました")
        fit_tv.append(ft)

    # ---- nonlinear parameters: ln T, ln width, shift/fwhm
    p0, lb, ub, names = [], [], [], []

    def add(name, v, a, b):
        names.append(name)
        p0.append(float(np.clip(v, a + 1e-9, b - 1e-9)))
        lb.append(a)
        ub.append(b)
        return len(p0) - 1

    lnT = np.log(T_BOUNDS)
    i_rot, i_vib = [], []
    shared = None                    # rotational temperature shared by the molecules
    for k, c in enumerate(components):
        if share_T_rot and not c.lines.atom and c.fit_T_rot and shared is not None:
            i_rot.append(shared)
        else:
            i_rot.append(add(f"{c.name} T_rot", np.log(c.T_rot), *lnT) if c.fit_T_rot else None)
            if share_T_rot and not c.lines.atom and shared is None:
                shared = i_rot[-1]
        i_vib.append(add(f"{c.name} T_vib", np.log(c.T_vib), *lnT) if fit_tv[k] else None)
    i_w = add("FWHM", np.log(fwhm), np.log(fwhm / 4), np.log(4 * fwhm)) if fit_fwhm else None
    i_l = (add("FWHM (Lorentz)", np.log(fwhm_lorentz), np.log(fwhm_lorentz / 100),
               np.log(fwhm_lorentz * 20)) if fit_lorentz else None)
    i_s = (add("shift", 0.0, -max_shift / fwhm, max_shift / fwhm)
           if fit_shift and max_shift > 0 else None)

    def unpack(p):
        T = [(np.exp(p[a]) if a is not None else c.T_rot,
              np.exp(p[b]) if b is not None else c.T_vib)
             for a, b, c in zip(i_rot, i_vib, components)]
        return (T, np.exp(p[i_w]) if i_w is not None else fwhm,
                np.exp(p[i_l]) if i_l is not None else fwhm_lorentz,
                p[i_s] * fwhm if i_s is not None else 0.0)

    # constant scale factors, so that the linear coefficients are of order one
    scale = []
    for c, loc in zip(components, locs):
        s = grid.sticks(loc, c.lines.rotational(c.T_rot, c.units))
        scale.append(1 / (grid.broaden(s, fwhm, fwhm_lorentz).max() or 1.0))
    ys = float(np.ptp(yu)) or 1.0
    t = (x - (xu[0] + xu[-1]) / 2) / ((xu[-1] - xu[0]) / 2)
    t = np.clip(t, -1, 1)               # a polynomial must not run away outside the range
    poly = np.column_stack([t ** d for d in np.arange(nb)]) if nb > 0 else np.zeros((len(x), 0))

    def basis(p, where):
        """Columns: band shapes (one per system, or per v' if free), then baseline."""
        T, g, l, s = unpack(p)
        xq = x[where] + s
        cols = []
        for c, loc, vs, sc, (tr, tv) in zip(components, locs, vlist, scale, T):
            w = c.lines.rotational(tr, c.units) * sc
            parts = ([w * c.lines.vib_boltzmann(tv)] if c.vib == "boltzmann"
                     else [w * (c.lines.v_u == v) for v in vs])
            for q in parts:
                cols.append(CubicSpline(grid.x, grid.broaden(grid.sticks(loc, q), g, l))(xq))
        return np.column_stack(cols + [poly[where]])

    n_band = sum(1 if c.vib == "boltzmann" else len(vs) for c, vs in zip(components, vlist))
    lo_c = np.r_[np.zeros(n_band), np.full(nb, -np.inf)]

    def solve(A):
        norm = np.linalg.norm(A, axis=0)
        norm[norm == 0] = 1
        c, *_ = np.linalg.lstsq(A / norm, yu / ys, rcond=None)
        if (c[:n_band] < 0).any():
            c = lsq_linear(A / norm, yu / ys, (lo_c, np.inf), method="bvls").x
        return c / norm

    def residual(p):
        A = basis(p, used)
        return A @ solve(A) - yu / ys

    # ---- starting point: coarse scan, one parameter at a time
    p = np.array(p0)
    if len(p):
        cost = lambda q: float(np.sum(residual(q) ** 2))
        best = cost(p)
        for _ in (0, 1):
            scans = []
            if i_s is not None:
                scans.append((i_s, np.arange(lb[i_s], ub[i_s], 0.4)))
            scans += [(i, np.log([300, 700, 1500, 3000, 6000]))
                      for i in dict.fromkeys(i for i in i_rot + i_vib if i is not None)]
            if i_w is not None:
                scans.append((i_w, np.log(fwhm * np.array([0.5, 0.7, 1.4, 2.0]))))
            for i, values in scans:
                for v in values:
                    q = p.copy()
                    q[i] = np.clip(v, lb[i] + 1e-9, ub[i] - 1e-9)
                    c = cost(q)
                    if c < best:
                        best, p = c, q
        sol = least_squares(residual, p, bounds=(lb, ub), diff_step=1e-5, x_scale="jac",
                            xtol=1e-9, ftol=1e-10, gtol=1e-12, max_nfev=200)
        p = sol.x
        if not sol.success:
            notes.append("収束しませんでした：結果は信頼できません")
        for i, n in enumerate(names):
            if min(p[i] - lb[i], ub[i] - p[i]) < 1e-3 * (ub[i] - lb[i]):
                notes.append(f"{n} が探索範囲の端に達しました：初期値か範囲を見直してください")

    # ---- result and errors (full Jacobian: nonlinear and linear parameters)
    A = basis(p, used)
    coef = solve(A)
    r = A @ coef - yu / ys
    J = []
    for i in np.arange(len(p)):
        h = 1e-4
        q1, q2 = p.copy(), p.copy()
        q1[i], q2[i] = q1[i] - h, q2[i] + h
        J.append((basis(q2, used) - basis(q1, used)) @ coef / (2 * h))
    free = np.r_[coef[:n_band] > 0, np.ones(nb, bool)]
    J = np.column_stack(J + [A[:, free]])
    n_par = J.shape[1]
    norm = np.linalg.norm(J, axis=0)
    norm[norm == 0] = np.inf
    corr = _correlation_factor(r)
    s2 = float(r @ r) / max(len(r) - n_par, 1) * corr ** 2
    cov = np.linalg.pinv((J / norm).T @ (J / norm), rcond=1e-13) / np.outer(norm, norm) * s2
    err = np.sqrt(np.clip(np.diag(cov), 0, None))
    err[np.isinf(norm)] = np.inf
    ep = err[:len(p)]
    ec = np.zeros(len(coef))
    ec[free] = err[len(p):]

    T, g, l, s = unpack(p)
    # The line grid covers only the fitted range: there is no model outside of it.
    curves = np.full((len(x), n_band), np.nan)
    curves[inside] = basis(p, inside)[:, :n_band] * ys * coef[:n_band]
    base = poly @ coef[n_band:] * ys
    weight = np.gradient(x)[inside]
    out, j = [], 0
    for k, (c, vs, (tr, tv)) in enumerate(zip(components, vlist, T)):
        m = 1 if c.vib == "boltzmann" else len(vs)
        cc = curves[:, j:j + m].sum(axis=1)
        pops = {}
        if c.vib == "free":
            top = coef[j:j + m].max() or 1.0
            pops = {v: (coef[j + q] / top, ec[j + q] / top) for q, v in enumerate(vs)}
        out.append(ComponentResult(
            c.name, tr, tr * ep[i_rot[k]] if i_rot[k] is not None else np.nan,
            tv if c.vib == "boltzmann" else np.nan,
            tv * ep[i_vib[k]] if i_vib[k] is not None else np.nan,
            float(cc[inside] @ weight), cc, pops, c.lines.atom))
        if not cc[inside].any():
            notes.append(f"{c.name}：強度が 0 になりました．この範囲では検出されていません")
        else:
            # loss of fit quality when this system is left out (others: linear refit)
            keep = np.r_[np.arange(j), np.arange(j + m, A.shape[1])]
            if len(keep):
                q = lsq_linear(A[:, keep], yu / ys, (lo_c[keep], np.inf)).x
                gain = float(np.sum((A[:, keep] @ q - yu / ys) ** 2)) - float(r @ r)
            else:
                gain = float(np.sum((yu / ys) ** 2))
            if gain < DETECTION * s2:
                notes.append(f"{c.name}：この系を除いてもフィットの質がほとんど変わりません．"
                             "検出されたとは言えません")
            tname = "励起温度" if c.lines.atom else "T_rot"
            if i_rot[k] is not None and not ep[i_rot[k]] < 0.3:
                notes.append(f"{c.name}：{tname} の誤差が大きく，決まっていません")
            if i_vib[k] is not None and not ep[i_vib[k]] < 0.3:
                notes.append(f"{c.name}：T_vib の誤差が大きく，決まっていません")
            w = c.lines.rotational(tr, c.units) * locs[k][0]
            if not c.lines.atom and w[c.lines.J_u >= c.lines.J_u.max() - 1].sum() > 2e-3 * w.sum():
                notes.append(f"{c.name}：J の上限（{c.lines.J_u.max():g}）が T_rot に対して不足しています．"
                             "上限を上げてください")
        j += m
    total = sum(c.share for c in out) or 1.0
    for c in out:
        c.share /= total
    if nb == 0:
        q = np.column_stack([A, np.ones(len(yu))])
        q = q @ lsq_linear(q, yu / ys, (np.r_[lo_c, -np.inf], np.inf)).x - yu / ys
        if float(q @ q) < 0.8 * float(r @ r):
            notes.insert(0, "実測データに背景（一定の底上げ）がありますが，ベースラインが「なし」です．"
                            "温度は信頼できません．ベースラインを「一定」か「1次」にしてください")
    if corr > 1.5:
        notes.append(f"残差に系統的なずれがあります（誤差を {corr:.1f} 倍に広げました）")
    model = curves.sum(axis=1) + base
    peak = float(curves.sum(axis=1)[used].max()) or 1.0
    res = yu - model[used]
    return FitResult(
        x=x, y=y, used=used, model=model, baseline=base, components=out,
        fwhm=float(g), fwhm_err=float(g * ep[i_w]) if i_w is not None else np.nan,
        fwhm_lorentz=float(l), fwhm_lorentz_err=float(l * ep[i_l]) if i_l is not None else np.nan,
        shift=float(s), shift_err=float(fwhm * ep[i_s]) if i_s is not None else np.nan,
        r2=1 - float(res @ res) / float(np.sum((yu - yu.mean()) ** 2)),
        rms=float(np.sqrt(np.mean(res ** 2))) / peak, correlation=corr, axis=axis,
        notes=notes, shared_T_rot=share_T_rot)


def system_component(key: str, cfg: dict | None = None, method: str | None = None,
                     **kw) -> Component:
    """Component from a library system (or a configuration); kw: Component fields."""
    from .cli import compute_rows
    from .systems import load_system
    cfg = copy.deepcopy(cfg) if cfg is not None else load_system(key)
    _, rows = compute_rows(cfg, method)
    if not rows:
        raise ValueError(f"{key}：線が1本も得られませんでした")
    kw.setdefault("units", cfg["simulation"].get("units", "energy"))
    return Component(key, LineArrays(rows), **kw)


def fit_systems(x, y, systems: list[str], *, T_rot=1000.0, T_vib=3000.0,
                vib: str = "boltzmann", Jmax=None, **kw) -> FitResult:
    """fit_spectrum() for library systems given by key."""
    from .systems import configure
    comps = [system_component(k, configure(k, Jmax=Jmax), T_rot=T_rot, T_vib=T_vib, vib=vib)
             for k in systems]
    return fit_spectrum(x, y, comps, **kw)


# ---------------------------------------------------------------- deconvolution
def noise_level(y) -> float:
    """Noise standard deviation from third differences (robust against smooth structure)."""
    d = np.diff(np.asarray(y, float), 3)
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(20))


def deconvolve(x, y, fwhm: float, fwhm_lorentz: float = 0.0, baseline=None,
               iterations: int = 200):
    """Richardson-Lucy deconvolution of the instrument function.

    Returns (grid, sharpened, iterations_used). The result is non-negative and conserves
    the area. It stops early once the re-blurred result agrees with the data within the
    noise, because further iterations only amplify noise into false narrow lines.
    For display and line identification: take temperatures from fit_spectrum().
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    x, i = np.unique(x, return_index=True)
    y = y[i]
    if not fwhm > 0:
        raise ValueError("FWHM は正の値にしてください")
    sigma = noise_level(y)
    base = np.percentile(y, 2) if baseline is None else np.asarray(baseline, float)
    if np.ndim(base):
        base = base[o][i]
    step = min(float(np.median(np.diff(x))), fwhm / 6)
    if (x[-1] - x[0]) / step > 2 ** 20:
        raise ValueError("範囲が FWHM に対して広すぎます")
    pad = int(np.ceil(5 * (fwhm + fwhm_lorentz) / step))
    core = _Grid(x[0], x[-1], step)
    data = np.clip(np.interp(core.x, x, y - base), 0, None)
    data = np.pad(data, pad, mode="edge")
    grid = _Grid(x[0] - pad * step, x[0] + (core.n - 1 + pad) * step + 1e-9 * step, step)
    grid.n = len(data)

    def blur(u):
        return np.clip(grid.broaden(u, fwhm, fwhm_lorentz, split=False) * step, 0, None)

    if data.max() <= 0:
        raise ValueError("正の強度がありません")
    tiny = 1e-12 * data.max()
    # clipping at zero and interpolation lower the noise slightly: compare to the raw sigma
    norm = blur(np.ones(len(data)))
    u, n = data + tiny, 0
    inner = slice(pad, len(data) - pad)
    for n in np.arange(1, iterations + 1):
        b = blur(u)
        if np.sqrt(np.mean((b - data)[inner] ** 2)) <= 1.05 * sigma:
            n -= 1
            break
        u = u * blur(data / (b + tiny)) / (norm + 1e-12)
    return core.x, u[inner], int(n)


# ---------------------------------------------------------------- command line
def main(argv=None):
    from .systems import list_systems
    ap = argparse.ArgumentParser(prog="python -m diatomspec.fit",
                                 description="Fit measured spectra with one or more band systems")
    ap.add_argument("files", nargs="+", help="two-column text/CSV files (wildcards allowed)")
    ap.add_argument("--systems", nargs="+", required=True, metavar="KEY",
                    help="e.g. OH_AX N2_SPS; keys: " + ", ".join(s["key"] for s in list_systems()))
    ap.add_argument("--fwhm", type=float, required=True, help="starting value of the Gaussian FWHM")
    ap.add_argument("--lorentz", type=float, default=0.0, help="Lorentzian FWHM (fitted)")
    ap.add_argument("--range", type=float, nargs=2, metavar=("LO", "HI"))
    ap.add_argument("--exclude", type=float, nargs=2, action="append", default=[],
                    metavar=("LO", "HI"), help="leave out a range; may be repeated")
    ap.add_argument("--axis", default="wavelength_air",
                    choices=["wavelength_air", "wavelength_vac", "wavenumber"])
    ap.add_argument("--T-rot", type=float, default=1000.0, help="starting value (K)")
    ap.add_argument("--T-vib", type=float, default=3000.0, help="starting value (K)")
    ap.add_argument("--baseline", type=int, default=0, help="polynomial degree, -1: none")
    ap.add_argument("--free-vib", action="store_true", help="independent population for each v'")
    ap.add_argument("--share-T-rot", action="store_true", help="one T_rot for all systems")
    ap.add_argument("--fix-fwhm", action="store_true")
    ap.add_argument("--Jmax", type=float)
    ap.add_argument("--saturation", default="auto",
                    help='"auto" (default), "off", or the saturation level in counts')
    ap.add_argument("--out", help="folder for the fitted curves (CSV) and summary.csv")
    a = ap.parse_args(argv)
    try:
        sat_level = None if a.saturation in ("auto", "off") else float(a.saturation)
    except ValueError:
        ap.error('--saturation: "auto", "off" or a number')
    if hasattr(sys.stdout, "reconfigure"):      # characters missing from the console code page
        sys.stdout.reconfigure(errors="replace")
    from .systems import configure
    files = [f for p in a.files for f in (sorted(glob.glob(p)) or [p])]
    comps = [system_component(k, configure(k, Jmax=a.Jmax), T_rot=a.T_rot, T_vib=a.T_vib,
                              vib="free" if a.free_vib else "boltzmann") for k in a.systems]
    summary, failed = [], 0
    for f in files:
        print(f"== {f}")
        try:
            xf, yf = read_spectrum(f)
            sat = None if a.saturation == "off" else detect_saturation(xf, yf, sat_level)
            if sat:
                print(sat.describe("cm-1" if a.axis == "wavenumber" else "nm"))
            r = fit_spectrum(xf, yf, comps, fwhm=a.fwhm, fwhm_lorentz=a.lorentz,
                             range=a.range, exclude=a.exclude, axis=a.axis, baseline=a.baseline,
                             fit_fwhm=not a.fix_fwhm, fit_lorentz=a.lorentz > 0,
                             share_T_rot=a.share_T_rot, drop=sat.mask if sat else None)
        except (OSError, ValueError) as exc:
            print(f"failed: {exc}")
            failed += 1
            continue
        print(r.report())
        summary.append((f, r))
        if a.out:
            out = pathlib.Path(a.out)
            out.mkdir(parents=True, exist_ok=True)
            r.write_csv(out / (pathlib.Path(f).stem + "_fit.csv"))
    if a.out and summary:
        names = list(dict.fromkeys(n for _, r in summary for n, _, _ in r.rows()))
        with open(pathlib.Path(a.out) / "summary.csv", "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["file"] + [q for n in names for q in (n, n + " error")]
                       + ["R2", "residual rms (%)", "notes"])
            for f, r in summary:
                d = {n: (v, e) for n, v, e in r.rows()}
                cells = [f"{q:.6g}" if np.isfinite(q) else "" for n in names
                         for q in d.get(n, (np.nan, np.nan))]
                w.writerow([f] + cells + [f"{r.r2:.6f}", f"{100 * r.rms:.3f}", " / ".join(r.notes)])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

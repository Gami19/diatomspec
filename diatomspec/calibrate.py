"""Calibration of a spectrometer: resolution, wavelength axis, relative sensitivity.

    >>> from diatomspec import calibrate as cal, fit
    >>> x, y = fit.read_spectrum("plasma.csv")
    >>> lamp = cal.fit_lamp(*fit.read_spectrum("mercury.csv"))          # line widths
    >>> c = cal.Calibration(fwhm=lamp.fwhm)
    >>> c.wavelength = cal.wavelength_from_bands(x, y, ["N2_SPS", "N2p_FNS"], fwhm=c.fwhm)
    >>> c.sensitivity = cal.sensitivity_from_bands(c.correct_x(x), y, ["N2_SPS"], fwhm=c.fwhm)
    >>> c.save("calibration.json");  x2, y2 = c.apply(x, y)

Command line:  python -m diatomspec.calibrate plasma.csv --systems N2_SPS N2p_FNS --lamp hg.csv

* fit_lamp: Gaussian fits of the Hg lines -> FWHM (and the error of the wavelength axis).
* wavelength_from_bands: the calculated spectrum is fitted in a narrow window at every
  strong band head; the position errors give a polynomial correction of the axis. (The peak
  of a blurred head is not at the head itself, so peak positions are not used directly.)
* sensitivity_from_bands: branching-ratio method. Bands from the same v' have intensity
  ratios fixed by their Einstein coefficients, whatever the plasma; the measured ratios
  therefore give the relative response at their wavelengths.

All wavelengths are air wavelengths in nm.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, lsq_linear

from .fit import _Grid, fit_spectrum, noise_level, read_spectrum, system_component
from .saturation import Saturation, detect_saturation

# Hg I, air wavelengths (nm): NIST Handbook of Basic Atomic Spectroscopic Data.
# 334.148 and 407.784 are not in that table (Sansonetti et al., Appl. Opt. 35, 74 (1996)).
# The second number is 0 for lines that overlap a weaker neighbour or have no table value
# of their own: they are used for the width of the instrument only if nothing else is there.
HG_LINES = {253.6517: 1, 296.7280: 1, 302.1498: 1, 312.5668: 1, 313.1548: 0, 313.1839: 0,
            334.1484: 1, 365.0153: 1, 365.4836: 1, 366.3279: 0, 404.6563: 1, 407.7837: 1,
            434.7494: 0, 435.8328: 1, 546.0735: 1, 576.9598: 1, 579.0663: 1}
range_ = range          # "range" is the name of a parameter below
A_ERROR = 0.05          # relative uncertainty assumed for a ratio of Einstein coefficients


# ---------------------------------------------------------------- calibration data
@dataclass
class Polynomial:
    """Correction p((x - center) / half) with its valid range and the points behind it."""
    coef: list                       # ascending powers
    center: float
    half: float
    lo: float                        # range covered by calibration points
    hi: float
    points: list = field(default_factory=list)      # dicts, for tables and plots
    rms: float = float("nan")
    notes: list = field(default_factory=list)
    bands: list = field(default_factory=list)       # sensitivity: every candidate band

    def __call__(self, x):
        """Beyond the outermost points the correction is continued as a constant."""
        t = (np.clip(x, self.lo, self.hi) - self.center) / self.half
        return np.polynomial.polynomial.polyval(t, self.coef)

    def linear(self, x):
        """Beyond the outermost points continued as a straight line with the slope at the
        edge (an axis that is off in scale stays off in scale outside the points)."""
        x = np.asarray(x, float)
        c = np.clip(x, self.lo, self.hi)
        d = np.polynomial.polynomial.polyder(self.coef) if len(self.coef) > 1 else [0.0]
        slope = np.polynomial.polynomial.polyval((c - self.center) / self.half, d) / self.half
        return self(x) + slope * (x - c)


@dataclass
class Calibration:
    """wavelength: nm to add to the axis;  sensitivity: ln of the relative response."""
    fwhm: float | None = None
    wavelength: Polynomial | None = None
    sensitivity: Polynomial | None = None
    source: str = ""
    lamp_lines: list = field(default_factory=list)  # Hg lines behind fwhm (nm), for the record

    def correct_x(self, x):
        x = np.asarray(x, float)
        return x + self.wavelength.linear(x) if self.wavelength else x

    def response(self, x):
        """Relative response at corrected wavelengths (maximum 1 in the valid range)."""
        x = np.asarray(x, float)
        return np.exp(self.sensitivity(x)) if self.sensitivity else np.ones(len(x))

    def apply(self, x, y, dark: float | None = None):
        """Corrected spectrum. The dark level is not light and must not be divided by the
        response; it is subtracted first (default: 5th percentile of y)."""
        x = self.correct_x(x)
        y = np.asarray(y, float)
        if self.sensitivity:
            y = (y - (np.percentile(y, 5) if dark is None else dark)) / self.response(x)
        return x, y

    def save(self, path):
        pathlib.Path(path).write_text(json.dumps(asdict(self), indent=1, ensure_ascii=False),
                                      encoding="utf-8")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict):
        try:
            poly = {k: Polynomial(**d[k]) if d.get(k) else None
                    for k in ("wavelength", "sensitivity")}
            return cls(fwhm=d.get("fwhm"), source=d.get("source", ""),
                       lamp_lines=[float(q) for q in d.get("lamp_lines") or []], **poly)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError(f"校正ファイルとして読めません：{exc}") from exc

    @classmethod
    def load(cls, path):
        try:
            d = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ValueError(f"校正ファイルとして読めません：{exc}") from exc
        return cls.from_dict(d)


def _poly_fit(x, y, err, degree, robust=True):
    """Weighted polynomial fit. Returns (Polynomial, residuals)."""
    x, y, err = (np.asarray(q, float) for q in (x, y, err))
    center, half = (x.min() + x.max()) / 2, max((x.max() - x.min()) / 2, 1e-9)
    A = np.polynomial.polynomial.polyvander((x - center) / half, degree)
    loss = dict(loss="soft_l1") if robust and len(x) > degree + 2 else {}
    c = least_squares(lambda q: (A @ q - y) / err, np.linalg.lstsq(A, y, rcond=None)[0],
                      **loss).x
    r = y - A @ c
    return Polynomial([float(q) for q in c], float(center), float(half), float(x.min()),
                      float(x.max()), rms=float(np.sqrt(np.mean(r ** 2)))), r


# ---------------------------------------------------------------- lamp
@dataclass
class LampLine:
    reference: float
    measured: float
    error: float
    fwhm: float
    fwhm_error: float
    height: float
    good: bool                       # used for the width and the wavelength axis
    auto: bool = True                # the automatic choice
    reason: str = ""                 # why the automatic choice leaves it out


LAMP_REASONS = {"overlap": "重なり", "saturated": "飽和", "misfit": "当てはめ不良"}


@dataclass
class LampResult:
    lines: list[LampLine]
    fwhm: float                      # median over the good lines
    spread: float                    # (max - min) / 2 of the good lines
    notes: list[str]
    step: float = float("nan")       # pixel spacing (nm)
    fit_notes: list = field(default_factory=list)
    saturation: Saturation | None = None
    scale: float = 1.0               # true = scale * x + offset, when the lines were matched
    offset: float = 0.0

    @property
    def used(self):
        return [l.reference for l in self.lines if l.good]

    def find(self, wavelength, tol: float = 0.05) -> LampLine:
        q = min(self.lines, key=lambda l: abs(l.reference - wavelength))
        if abs(q.reference - wavelength) > tol:
            raise ValueError(f"{wavelength:g} nm の水銀線は見つかっていません"
                             f"（見つかった線：{', '.join(f'{l.reference:.3f}' for l in self.lines)}）")
        return q

    def select(self, use=None, exclude=(), include=()):
        """Choose the lines for the width and the wavelength axis, then recompute.

        use      wavelengths (nm) of the lines to use; None: the automatic choice
        exclude  lines to leave out of that choice;  include: lines to add to it
        """
        chosen = ({self.find(w).reference for w in use} if use is not None
                  else {l.reference for l in self.lines if l.auto})
        chosen -= {self.find(w).reference for w in exclude}
        chosen |= {self.find(w).reference for w in include}
        if not chosen and (use is not None or exclude or include):
            raise ValueError("水銀線を少なくとも1本は選んでください")
        for l in self.lines:
            l.good = l.reference in chosen
        self._summarise()
        return self

    def _summarise(self):
        good = [l for l in self.lines if l.good] or self.lines
        w = np.array([l.fwhm for l in good])
        notes = list(self.fit_notes)
        if not any(l.good for l in self.lines):
            notes.append("自動で使える線がないため，見つかった線すべての幅を使いました")
        if w.min() < 3 * self.step:
            notes.append(f"線幅が {w.min() / self.step:.1f} 画素しかないため，画素の幅の分だけ広めに出ます")
        if np.ptp(w) > 0.2 * np.median(w):
            notes.append(f"線幅が波長で変わります（{w.min():.3f}～{w.max():.3f} nm）．"
                         "1つの値で代表させた誤差が残ります")
        bad = [l for l in self.lines if l.good and l.reason]
        if bad:
            notes.append("自動では外す線を使っています：" + "，".join(
                f"{l.reference:.3f} nm（{LAMP_REASONS[l.reason]}）" for l in bad))
        self.fwhm, self.spread, self.notes = float(np.median(w)), float(np.ptp(w) / 2), notes

    def wavelength(self, degree: int = 2) -> Polynomial:
        """Axis correction from the lamp lines (same grating position required)."""
        q = [l for l in self.lines if l.good]
        if len(q) < degree + 1:
            raise ValueError(f"{degree} 次の補正には水銀線が {degree + 1} 本以上必要です"
                             f"（使える線は {len(q)} 本）")
        p, r = _poly_fit([l.measured for l in q], [l.reference - l.measured for l in q],
                         [np.hypot(l.error, 0.003) for l in q], degree, robust=False)
        p.points = [dict(name="Hg", reference=l.reference, measured=l.measured,
                         offset=l.reference - l.measured, error=l.error, residual=float(e))
                    for l, e in zip(q, r)]
        if len(q) == degree + 1:
            p.notes.append("点数が次数ぎりぎりのため，補正の良し悪しは確かめられません")
        return p


def _match_lines(x, y, lines, max_scale=0.15, min_lines=3):
    """(scale, offset) with true = scale * x + offset that puts the most strong peaks on
    reference lines, or None. Used when the axis is too far off for a local search."""
    sigma = noise_level(y)
    floor = float(np.median(y))
    step = float(np.median(np.diff(x)))
    idx = [i for i in np.arange(2, len(y) - 2)
           if y[i] == y[i - 2:i + 3].max() and y[i] - floor > 15 * sigma]
    idx = sorted(idx, key=lambda i: -y[i])[:12]
    if len(idx) < min_lines:
        return None
    pk = []
    for i in idx:                                    # parabola through the top three points
        a, b, c = y[i - 1], y[i], y[i + 1]
        d = a - 2 * b + c
        pk.append(x[i] + (0.5 * (a - c) / d * step if d < 0 else 0.0))
    pk = np.array(pk)
    hgt = np.array([y[i] - floor for i in idx])
    hgt = hgt / hgt.sum()
    # only the strong, isolated lines: a weak neighbour would be matched as well as any
    refs = np.array(sorted(r for r in lines if lines[r]) or sorted(lines))
    tol = max(3 * step, 0.15)
    best = None
    for i in np.arange(len(pk)):
        for j in np.arange(len(pk)):
            if pk[j] <= pk[i]:
                continue
            for a in np.arange(len(refs)):
                for b in np.arange(a + 1, len(refs)):
                    s = (refs[b] - refs[a]) / (pk[j] - pk[i])
                    if abs(s - 1) > max_scale:
                        continue
                    c = refs[a] - s * pk[i]
                    d = np.abs((s * pk + c)[:, None] - refs[None, :]).min(axis=1)
                    hit = d < tol
                    # most of the light on reference lines, then the most lines
                    score = (round(float(hgt[hit].sum()), 2), int(hit.sum()), -abs(s - 1))
                    if best is None or score > best[0]:
                        best = (score, s, c)
    if best is None or best[0][1] < min_lines:
        return None
    # least squares over all matched peaks
    s, c = best[1], best[2]
    m = s * pk + c
    k = np.abs(m[:, None] - refs[None, :]).argmin(axis=1)
    ok = np.abs(m - refs[k]) < tol
    s, c = np.polyfit(pk[ok], refs[k][ok], 1)
    return float(s), float(c)


def fit_lamp(x, y, lines=None, search: float = 0.4, saturation="auto",
             match="auto") -> LampResult:
    """Fit a Gaussian to every reference line found within +-search nm.

    saturation  "auto": detect saturated lines; "off"; or the saturation level (counts)
    match       "auto": if fewer than two lines are found where they should be, match the
                pattern of strong peaks to the reference lines (axis off by up to 15 % in
                scale); True: always; False: never. The line widths are then in corrected
                nm, the measured positions stay on the axis of the data.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    sat = None if saturation == "off" else detect_saturation(
        x, y, None if saturation == "auto" else float(saturation))
    lines = HG_LINES if lines is None else lines
    r = _fit_lamp(x, y, lines, search, sat)
    if match is True or (match == "auto" and (r is None or sum(l.good for l in r.lines) < 2)):
        m = _match_lines(x, y, lines)
        if m is not None and (abs(m[0] - 1) > 1e-4 or abs(m[1] + (m[0] - 1) * x.mean()) > search / 4):
            s, c = m
            r2 = _fit_lamp(s * x + c, y, lines, search, sat)
            if r2 is not None and (r is None or sum(l.good for l in r2.lines)
                                   > sum(l.good for l in r.lines)):
                for l in r2.lines:                  # positions back on the axis of the data
                    l.measured, l.error = (l.measured - c) / s, l.error / s
                r2.scale, r2.offset, r2.step = s, c, r2.step / s
                r2.fit_notes.insert(0, f"波長軸の目盛りが合っていないため，強い線の並びから水銀線を"
                                       f"対応づけました（倍率 {s:.4f}，{x.mean():.1f} nm で "
                                       f"{s * x.mean() + c - x.mean():+.2f} nm）．線幅は補正後の nm です")
                r2._summarise()
                r = r2
    if r is None:
        raise ValueError("水銀の輝線が見つかりません（波長範囲とデータを確かめてください）")
    return r


def _fit_lamp(x, y, lines, search, sat):
    """Line fits on the axis x as it is; None if no line is found."""
    sigma = noise_level(y)
    step = float(np.median(np.diff(x)))
    found, notes = [], []
    refs = [r for r in sorted(lines) if x[0] + search < r < x[-1] - search]
    for r in refs:
        # the strongest local maximum that is closer to this line than to any other
        near = [i for i in np.flatnonzero(abs(x - r) < search)
                if min(refs, key=lambda q: abs(q - x[i])) == r
                and y[i] == y[max(i - 2, 0):i + 3].max()]
        if not near:
            continue
        i = max(near, key=lambda k: y[k])
        floor = float(np.median(y[abs(x - x[i]) < 5]))
        h = y[i] - floor
        if h < 15 * sigma:
            continue
        a, b = i, i                             # half-height points: first guess
        while a > 0 and y[a] - floor > h / 2:
            a -= 1
        while b < len(y) - 1 and y[b] - floor > h / 2:
            b += 1
        w0 = max(x[b] - x[a] - step, 1.5 * step)
        m = (x > x[i] - 0.9 * w0) & (x < x[i] + 0.9 * w0)       # core, away from neighbours
        if m.sum() < 5:
            notes.append(f"{r:.2f} nm：線幅が画素の間隔に対して狭すぎて，決められません")
            continue

        def model(p):
            return p[0] * np.exp(-4 * np.log(2) * ((x[m] - p[1]) / p[2]) ** 2)
        s = least_squares(lambda p: (model(p) - (y[m] - floor)) / h, [h, x[i], w0],
                          x_scale=[h, w0, w0])
        cov = np.linalg.pinv(s.jac.T @ s.jac) * 2 * s.cost / max(m.sum() - 3, 1)
        e = np.sqrt(np.diag(cov))
        reason = "" if lines[r] else "overlap"
        if abs(s.x[1] - x[i]) >= w0 / 2:
            reason = "misfit"
        if np.count_nonzero(y[m] >= 0.999 * y[i]) >= 3:
            notes.append(f"{r:.2f} nm：頂点が平らです．飽和しているようなので自動では使いません")
            reason = "saturated"
        elif sat is not None and sat.mask[m].any():
            reason = "saturated"
        found.append(LampLine(r, float(s.x[1]), float(e[1]), abs(float(s.x[2])), float(e[2]),
                              float(s.x[0]), not reason, not reason, reason))
    if not found:
        return None
    if sat is not None:
        notes.insert(0, sat.describe() + "（その線は自動では線幅に使いません）")
    out = LampResult(found, np.nan, np.nan, [], step, notes, sat)
    out._summarise()
    return out


# ---------------------------------------------------------------- bands
def _components(systems):
    """Molecular systems only: the calibrations use band heads and branching ratios of
    bands (atomic line lists have neither)."""
    comps = [system_component(s, vib="free") if isinstance(s, str) else s for s in systems]
    comps = [c for c in comps if not c.lines.atom]
    if not comps:
        raise ValueError("バンドを使う校正には分子の発光系が必要です（原子の線は使えません）")
    return comps


class _Bands:
    """Intensity profile of every band (v', v'') at given rotational temperatures."""

    def __init__(self, components, T_rot, fwhm, lo, hi):
        m = 20 * fwhm
        self.grid = _Grid(lo - m, hi + m, fwhm / 24)
        self.items = []
        for c, t in zip(components, T_rot):
            L = c.lines
            pos = L.pos["wavelength_air"]
            w = L.rotational(t, c.units)
            for vu in np.unique(L.v_u):
                for name in np.unique(L.band[L.v_u == vu]):
                    k = L.band == name
                    strong = k & (w > 0.02 * w[k].max())
                    if pos[strong].max() < lo or pos[strong].min() > hi:
                        continue
                    z = self.grid.broaden(
                        self.grid.sticks(self.grid.locate(pos), w * k), fwhm, 0.0)
                    self.items.append(dict(
                        system=c.name, v=int(vu), name=f"{c.name} {name.split()[-1]}",
                        z=z, f=CubicSpline(self.grid.x, z),
                        peak=float(self.grid.x[np.argmax(z)]),
                        mean=float(np.sum(pos[k] * w[k]) / np.sum(w[k]))))


def _global_fit(x, y, comps, fwhm, baseline):
    """(fit result, bands); every band gets "a" (scale of its profile) and "h" (height)."""
    if len(x) < 50:
        raise ValueError("校正に使う範囲のデータが少なすぎます")
    r = fit_spectrum(x, y, comps, fwhm=fwhm, baseline=baseline, max_shift=2 * fwhm)
    xm = x + r.shift                     # axis on which the model is right on average
    bands = _Bands(comps, [c.T_rot for c in r.components], r.fwhm, xm[0], xm[-1]).items
    for c in r.components:
        mine = [b for b in bands if b["system"] == c.name]
        pop = {v: n for v, (n, _) in c.populations.items()}
        total = sum((pop.get(b["v"], 0.0) * b["f"](xm) for b in mine), np.zeros(len(xm)))
        k = float(total @ c.curve) / (float(total @ total) or 1.0)
        for b in mine:
            b["a"] = k * pop.get(b["v"], 0.0)
            b["h"] = b["a"] * float(b["z"].max())
    return r, bands


def _in_range(x, y, range):
    x, y = np.asarray(x, float), np.asarray(y, float)
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    if range is not None:
        m = (x >= min(range)) & (x <= max(range))
        x, y = x[m], y[m]
    return x, y


def coarse_axis(x, y, systems, fwhm: float, max_scale: float = 0.1, max_shift: float = 3.0,
                T_rot: float = 400.0, T_vib: float = 3000.0):
    """Linear axis correction (Polynomial) that best correlates the data with a spectrum
    calculated at T_rot, T_vib; with the correlation of the best and of no correction.

    Searches scales within 1 +- max_scale (about the centre of the data) and shifts within
    +- max_shift nm, for axes too far off for the band-head windows.
    """
    x, y = _in_range(x, y, None)
    comps = _components(systems)
    span = x[-1] - x[0]
    xc, half = (x[0] + x[-1]) / 2, span / 2
    pad = half * max_scale + max_shift + 10 * fwhm
    grid = _Grid(x[0] - pad, x[-1] + pad, fwhm / 10)
    z = np.zeros(grid.n)
    for c in comps:
        L = c.lines
        w = L.intensity(T_rot=T_rot, T_vib=T_vib, units=c.units)
        part = grid.broaden(grid.sticks(grid.locate(L.pos["wavelength_air"]), w), fwhm, 0.0)
        z += part / (part.max() or 1.0)
    d = y - np.median(y)
    d /= np.linalg.norm(d) or 1.0

    def corr(s, o):
        m = np.interp(xc + s * (x - xc) + o, grid.x, z)
        m = m - m.mean()
        return float(m @ d) / (np.linalg.norm(m) or 1.0)
    best, s0, o0 = -2.0, 1.0, 0.0
    for ds, do, ns, no in ((fwhm / 4 / half, fwhm / 4, int(max_scale * half / (fwhm / 4)),
                            int(max_shift / (fwhm / 4))), (fwhm / 20 / half, fwhm / 20, 6, 6)):
        c0, d0 = s0, o0
        for s in c0 + ds * np.arange(-ns, ns + 1):
            for o in d0 + do * np.arange(-no, no + 1):
                q = corr(s, o)
                if q > best:
                    best, s0, o0 = q, s, o
    p = Polynomial([float(o0), float((s0 - 1) * half)], float(xc), float(half),
                   float(x[0]), float(x[-1]))
    p.notes.append(f"粗い合わせ：倍率 {s0:.4f}，中央 {xc:.1f} nm で {o0:+.2f} nm")
    return p, best, corr(1.0, 0.0)


def wavelength_from_bands(x, y, systems, fwhm: float, degree: int = 2, range=None,
                          baseline: int = 1, coarse: bool = True) -> Polynomial:
    """Axis correction (nm to add) from the heads of the bands of the given systems.

    coarse  first align the data with a calculated spectrum by scale and shift (axes
            off by several percent or more than about 2 FWHM); used only when it
            correlates clearly better than the axis as it is
    """
    x0, y = _in_range(x, y, range)
    comps = _components(systems)
    sigma = noise_level(y)
    corr, start_note = None, None
    if coarse:
        start, good, plain = coarse_axis(x0, y, comps, fwhm)
        if good > plain + 0.02:
            corr, start_note = start, start.notes[0]
    for _ in (0, 1, 2):                  # the corrected axis improves the model, and so on
        x = x0 + (corr(x0) if corr else 0.0)
        r, bands = _global_fit(x, y, comps, fwhm, baseline)
        w = r.fwhm
        xm = x + r.shift
        model, pts = r.model - r.baseline, []
        heads = [(b["h"], b) for b in bands if b["h"] > max(8 * sigma, 0.01 * model.max())
                 and xm[0] + 4 * w < b["peak"] < xm[-1] - 4 * w]
        heads.sort(key=lambda q: -q[0])
        kept = []
        for h, b in heads:               # of heads that overlap, the strongest represents all
            if all(abs(b["peak"] - k["peak"]) > 6 * w for _, k in kept):
                kept.append((h, b))
        full = CubicSpline(xm, model)
        for h, b in kept:
            m = (xm > b["peak"] - 4 * w) & (xm < b["peak"] + 4 * w)
            t = (xm[m] - b["peak"]) / (4 * w)

            def parts(p):
                z = full(np.clip(xm[m] + p, xm[0], xm[-1]))
                A = np.column_stack([z, np.ones(len(t)), t])
                c = np.linalg.lstsq(A, y[m], rcond=None)[0]
                return A, c
            scan = np.arange(-2 * w, 2 * w, w / 15)
            cost = [np.sum((np.dot(*parts(p)) - y[m]) ** 2) for p in scan]
            # variable 10 + p/w: the relative step of the derivative must not vanish at p = 0
            s = least_squares(lambda q: (np.dot(*parts(w * (q[0] - 10))) - y[m]) / h,
                              [10 + scan[int(np.argmin(cost))] / w], diff_step=1e-4)
            p = w * (float(s.x[0]) - 10)
            J = float(np.sum(s.jac ** 2)) / w ** 2
            if J <= 0 or parts(p)[1][0] <= 0 or abs(p) > 1.95 * w:
                continue
            e = float(np.sqrt(2 * s.cost / max(m.sum() - 4, 1) / J))
            head = b["peak"]
            pts.append(dict(name=b["name"], reference=head, error=e,
                            at=head - p - r.shift))
        if len(pts) < degree + 1:
            raise ValueError(f"{degree} 次の補正には，ノイズより十分強いバンドが {degree + 1} 本以上"
                             f"必要です（見つかったのは {len(pts)} 本）")
        # back to the uncorrected axis
        raw = np.interp([p["at"] for p in pts], x, x0)
        off = np.array([p["reference"] for p in pts]) - raw
        corr, res = _poly_fit(raw, off, [np.hypot(p["error"], 0.004) for p in pts], degree)
    order = np.argsort(raw)
    corr.points = [dict(name=pts[i]["name"], reference=pts[i]["reference"],
                        measured=float(raw[i]), offset=float(off[i]), error=pts[i]["error"],
                        residual=float(res[i])) for i in order]
    if start_note:
        corr.notes.insert(0, start_note)
        scale = 1 + start.coef[1] / start.half
        if degree == 0 and abs(scale - 1) > 0.005:
            corr.notes.append(f"波長軸の倍率が {scale:.3f} ずれています．補正の式を1次以上にしてください")
    if len(pts) == degree + 1:
        corr.notes.append("点数が次数ぎりぎりのため，補正の良し悪しは確かめられません")
    if corr.rms > 0.15 * w:
        corr.notes.append(f"補正後のばらつき（rms {corr.rms:.3f} nm）が線幅の割に大きめです．"
                          "別のバンドとの重なりや，選んでいない系がないか確かめてください")
    return corr


BAND_REASONS = {"weak": "弱すぎる", "overlap": "ほかのバンドと重なる",
                "outside": "頭がデータの範囲外", "excluded": "外すよう指定",
                "unselected": "選んでいない", "single": "同じ v′ のバンドがほかにない",
                "outlier": "外れ値"}
SELECT_MODES = ("auto", "strength")     # auto: also leave out outliers


def group_label(system, v):
    """Name of a v' progression, e.g. "N2_SPS v'=0"."""
    return f"{system} v'={v}"


def _selected(name, group, use, exclude):
    if use is not None:
        return name in use or group in use
    return name not in exclude and group not in exclude


def fit_response(bands, degree: int | None = None) -> Polynomial:
    """ln(relative response) from the selected bands of a sensitivity calibration.

    bands  dicts with name, system, v, group, wavelength, ln_ratio, error, selected
           (Polynomial.bands); bands without ln_ratio cannot be used
    The returned polynomial carries a copy of bands with "used" and "reason" brought
    up to date (a selected band alone in its v' progression gives no ratio).
    """
    bands = [dict(b) for b in bands]
    sel = [b for b in bands if b.get("selected") and b.get("ln_ratio") is not None]
    groups = {}
    for b in sel:
        groups.setdefault(b["group"], []).append(b)
    groups = {k: g for k, g in groups.items() if len(g) >= 2}
    for b in bands:
        has = b.get("ln_ratio") is not None
        b["used"] = bool(b.get("selected")) and has and b["group"] in groups
        if has:                          # weak, overlap, outside stay as they are
            b["reason"] = ("" if b["used"] else "single" if b.get("selected")
                           else b["reason"] if b.get("reason") in ("excluded", "unselected")
                           else "unselected")
    use = [b for b in bands if b["used"]]
    keys = list(groups)
    n_ratio = len(use) - len(keys)
    if n_ratio < 1:
        raise ValueError("同じ v′ から出るバンドが2本以上，十分な強さで，ほかのバンドと"
                         "重ならずに写っている必要があります")
    lam = np.array([b["wavelength"] for b in use])
    lnr = np.array([b["ln_ratio"] for b in use])
    s = np.array([b["error"] for b in use])
    center, half = (lam.min() + lam.max()) / 2, max((lam.max() - lam.min()) / 2, 1e-6)
    G = np.array([[float(b["group"] == k) for k in keys] for b in use])
    # automatic: the lowest degree that describes the ratios within 10 %
    tries = [min(degree, n_ratio)] if degree else range_(1, max(min(n_ratio - 2, 5), 1) + 1)
    for deg in tries:
        P = np.polynomial.polynomial.polyvander((lam - center) / half, deg)[:, 1:]
        A = np.hstack([P, G])
        robust = dict(loss="soft_l1") if n_ratio > deg + 2 else {}
        q = least_squares(lambda p: (A @ p - lnr) / s, np.linalg.lstsq(A, lnr, rcond=None)[0],
                          **robust).x
        residual = lnr - A @ q
        rms = float(np.sqrt(np.sum(residual ** 2) / max(n_ratio - deg, 1)))
        if rms < 0.1:
            break
    out = Polynomial([0.0] + [float(v) for v in q[:deg]], float(center), float(half),
                     float(lam.min()), float(lam.max()), rms=rms)
    out.coef[0] = -float(out(np.linspace(lam.min(), lam.max(), 500)).max())
    if degree and deg < degree:
        out.notes.append(f"独立なバンド強度比が {n_ratio} 個しかないため，"
                         f"次数を {degree} から {deg} に下げました")
    order = np.argsort(lam)
    out.points = [dict(name=use[j]["name"], group=use[j]["group"], reference=float(lam[j]),
                       response=float(np.exp(out(lam[j]) + residual[j])),
                       error=float(s[j]), residual=float(residual[j])) for j in order]
    res = {use[j]["name"]: float(residual[j]) for j in range_(len(use))}
    for b in bands:
        b["residual"] = res.get(b["name"])
        # deviation of the bands not used, from the curve and their own progression
        if b["residual"] is None and b.get("ln_ratio") is not None and b["group"] in groups:
            k = keys.index(b["group"])
            pred = float(out(b["wavelength"]) - out.coef[0] + q[deg + k])
            b["residual"] = float(b["ln_ratio"] - pred)
    out.bands = bands
    if n_ratio == deg:
        out.notes.append("強度比の数が次数ぎりぎりのため，補正の良し悪しは確かめられません")
    if out.rms > 0.1:
        out.notes.append(f"バンド強度比が校正曲線から平均 {100 * out.rms:.0f} % ずれています．"
                         "検出器の飽和，自己吸収，バンドの重なりがないか確かめてください")
    out.notes.append(f"有効なのは {lam.min():.0f}～{lam.max():.0f} nm だけです．外側は端の値のままです")
    out.notes.append("使った系列：" + "，".join(f"{k}（{len(groups[k])} 本）" for k in keys))
    return out


def _n_ratio(p):
    return len(p.points) - len({q["group"] for q in p.points})


def drop_outliers(bands, degree: int | None = None, factor: float = 0.5,
                  gain: float = 0.10) -> Polynomial:
    """fit_response() with outlying bands left out one at a time.

    Every used band is left out in turn (with its partner when its progression has only
    two bands: one ratio cannot say which band is wrong) and the curve is refit. The
    removal that lowers the scatter most is kept if the scatter falls below factor times
    its value and by more than gain, and more ratios than the degree remain. Repeated
    until nothing helps. Left-out bands get reason "outlier" and "outlier" = (scatter
    before, scatter after).
    """
    bands = [dict(b) for b in bands]
    best = fit_response(bands, degree)
    while True:
        used = [b for b in best.bands if b["used"]]
        size = {}
        for b in used:
            size[b["group"]] = size.get(b["group"], 0) + 1
        tried, choice = set(), None
        for b in used:
            drop = (frozenset(q["name"] for q in used if q["group"] == b["group"])
                    if size[b["group"]] == 2 else frozenset([b["name"]]))
            if drop in tried:
                continue
            tried.add(drop)
            trial = [dict(q, selected=q["selected"] and q["name"] not in drop)
                     for q in best.bands]
            try:
                p = fit_response(trial, degree)
            except ValueError:
                continue
            if _n_ratio(p) <= len(p.coef) - 1:          # nothing left to check the curve
                continue
            if choice is None or p.rms < choice[1].rms:
                choice = (drop, p)
        if choice is None or not (choice[1].rms < factor * best.rms
                                  and best.rms - choice[1].rms > gain):
            break
        drop, p = choice
        for q in p.bands:
            if q["name"] in drop:
                q["reason"] = "outlier"
                q["outlier"] = (best.rms, p.rms)
        names = sorted(drop)
        group = next(q["group"] for q in p.bands if q["name"] in drop)
        what = (f"{group}（{'，'.join(n.split()[-1] for n in names)}）" if len(names) > 1
                else names[0])
        p.notes = [n for n in p.notes if not n.startswith("外れ値")] + [
            n for n in best.notes if n.startswith("外れ値")]
        p.notes.append(f"外れ値として外しました：{what}．外すとばらつき "
                       f"{100 * best.rms:.0f} % → {100 * p.rms:.0f} %")
        best = p
    # outlier marks of earlier steps survive the refits
    marks = {b["name"]: b for b in bands if b.get("reason") == "outlier"}
    for q in best.bands:
        if q["name"] in marks and not q["used"]:
            q["reason"], q["outlier"] = "outlier", marks[q["name"]].get("outlier")
    return best


def sensitivity_from_bands(x, y, systems, fwhm: float, degree: int | None = None,
                           range=None, baseline: int = 1, exclude=(), use=None,
                           select: str = "auto") -> Polynomial:
    """ln(relative response) from band intensity ratios within each v' progression.

    x must already be corrected. The response refers to the intensity units of the
    calculation ("energy" by default). degree None: chosen automatically.
    exclude  band names ("N2_SPS (0,0)") or progressions ("N2_SPS v'=2") not to use
    use      if given, only these bands / progressions are used (exclude is ignored);
             bands that are weak or overlapped are then adjusted singly as well
    select   "auto": outlying bands are left out as well (drop_outliers); "strength":
             only the strength and overlap rules; ignored when use is given
    Every candidate band is listed in .bands, so that fit_response() can redo the curve
    for another selection without fitting the spectrum again.
    """
    exclude = set(exclude or ())
    use = None if use is None else set(use)
    x0, y0 = _in_range(x, y, range)
    comps = _components(systems)
    sigma = noise_level(y0)
    base = np.full(len(x0), np.percentile(y0, 5))
    out = None
    for step in (0, 1, 2, 3):            # corrected intensities improve the model, and so on
        S = np.exp(out(x0)) if out else np.ones(len(x0))
        y = (y0 - base) / S
        r, bands = _global_fit(x0, y, comps, fwhm, baseline)
        x = x0 + r.shift
        model = np.maximum(r.model - r.baseline, 0)
        base = base + r.baseline * S
        # bands that are strong enough and not hidden under others are adjusted singly
        free, fixed, info = [], np.zeros(len(x)), []
        for b in bands:
            c = b["a"] * b["f"](x)
            raw = float((c * S).max())
            own = float(c @ c) / (float(c @ model) or 1.0)
            group = group_label(b["system"], b["v"])
            inside = x[0] < b["peak"] < x[-1]
            reason = ("outside" if not inside
                      else "weak" if raw <= max(10 * sigma, 0.01 * (model * S).max())
                      else "overlap" if own <= 0.75 else "")
            chosen = _selected(b["name"], group, use, exclude)
            d = dict(name=b["name"], system=b["system"], v=int(b["v"]), group=group,
                     wavelength=float(b["mean"]), auto=not reason, selected=False,
                     ln_ratio=None, error=None,
                     reason=reason or ("" if chosen else
                                       "unselected" if use is not None else "excluded"))
            if inside and (not reason or (use is not None and chosen)):
                d["selected"] = chosen
                free.append((b, c, d))
            else:
                fixed += c
            info.append(d)
        if not free:
            raise ValueError("同じ v′ から出るバンドが2本以上，十分な強さで，ほかのバンドと"
                             "重ならずに写っている必要があります")
        t = np.linspace(-1, 1, len(x))
        B = np.column_stack([c for _, c, _ in free] + [t ** k * model.max()
                                                       for k in np.arange(max(baseline, 0) + 1)])
        nb = len(free)
        W = (S / S.max())[:, None]       # the noise was amplified by 1/S
        f = lsq_linear(B * W, (y - fixed) * W[:, 0],
                       (np.r_[np.full(nb, 1e-3), np.full(B.shape[1] - nb, -np.inf)], np.inf)).x
        res = (B @ f + fixed - y) * W[:, 0]
        cov = np.linalg.pinv((B * W).T @ (B * W)) * float(res @ res) / len(x)
        err = 3 * np.sqrt(np.diag(cov))[:nb] / f[:nb]      # residuals are correlated
        for k, (b, _, d) in enumerate(free):
            d["ln_ratio"] = float(np.log(f[k]) + (out(b["mean"]) if out else 0.0))
            d["error"] = float(np.hypot(err[k], A_ERROR))
        new = (drop_outliers(info, degree) if select == "auto" and use is None
               else fit_response(info, degree))
        # the curve of this round corrects the spectrum of the next one
        out = new
    order = sorted(range_(len(out.bands)), key=lambda i: (out.bands[i]["group"],
                                                          out.bands[i]["wavelength"]))
    out.bands = [out.bands[i] for i in order]
    return out


# ---------------------------------------------------------------- command line
def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m diatomspec.calibrate",
                                 description="Wavelength, resolution and sensitivity calibration")
    ap.add_argument("spectrum", nargs="?", help="measured plasma spectrum (CSV/text)")
    ap.add_argument("--lamp", help="Hg lamp spectrum: instrument width")
    ap.add_argument("--lamp-exclude", nargs="+", type=float, default=[], metavar="NM",
                    help="Hg lines to leave out, e.g. 365.02 404.66")
    ap.add_argument("--lamp-include", nargs="+", type=float, default=[], metavar="NM",
                    help="Hg lines to use although the automatic choice leaves them out")
    ap.add_argument("--systems", nargs="+", default=["N2_SPS"], metavar="KEY")
    ap.add_argument("--fwhm", type=float, help="starting value (nm) when no lamp is given")
    ap.add_argument("--range", type=float, nargs=2, metavar=("LO", "HI"))
    ap.add_argument("--axis-from", choices=["bands", "lamp", "none"], default="bands")
    ap.add_argument("--axis-degree", type=int, default=2)
    ap.add_argument("--sensitivity-degree", type=int, help="default: automatic; 0: no correction")
    ap.add_argument("--exclude-band", nargs="+", default=[], metavar="NAME",
                    help='bands or progressions not used for the sensitivity, e.g. '
                         '"N2_SPS (0,0)" if it is saturated, or "N2_SPS v\'=2"')
    ap.add_argument("--sensitivity-select", choices=SELECT_MODES, default="auto",
                    help="auto: also leave out bands that are outliers; strength: only bands "
                         "that are too weak or overlapped are left out")
    ap.add_argument("--sensitivity-use", nargs="+", metavar="NAME",
                    help='use only these bands or progressions for the sensitivity, e.g. '
                         '"N2_SPS v\'=0" "N2_SPS v\'=1" (weak or overlapped bands named here '
                         'are used as well)')
    ap.add_argument("--saturation", default="auto",
                    help='"auto" (default), "off", or the saturation level in counts')
    ap.add_argument("--save", default="calibration.json")
    ap.add_argument("--out", help="write the corrected spectrum to this CSV file")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if not a.spectrum and not a.lamp:
        ap.error("give a plasma spectrum and/or --lamp")
    try:
        cal, lamp = Calibration(fwhm=a.fwhm), None
        if a.lamp:
            lamp = fit_lamp(*read_spectrum(a.lamp), saturation=a.saturation)
            if a.lamp_exclude or a.lamp_include:
                lamp.select(exclude=a.lamp_exclude, include=a.lamp_include)
            cal.fwhm, cal.source = lamp.fwhm, pathlib.Path(a.lamp).name
            cal.lamp_lines = lamp.used
            print("Hg line    measured    offset     FWHM")
            for q in lamp.lines:
                print(f"{q.reference:9.4f} {q.measured:10.4f} {q.reference - q.measured:+9.4f} "
                      f"{q.fwhm:8.4f}{'' if q.good else '   (not used)'}"
                      f"{'   [' + q.reason + ']' if q.reason else ''}")
            print(f"FWHM = {lamp.fwhm:.4f} nm (+-{lamp.spread:.4f})",
                  *[f"note: {n}" for n in lamp.notes], sep="\n")
            if a.axis_from == "lamp":
                cal.wavelength = lamp.wavelength(a.axis_degree)
        if a.spectrum:
            x, y = read_spectrum(a.spectrum)
            sat = None if a.saturation == "off" else detect_saturation(
                x, y, None if a.saturation == "auto" else float(a.saturation))
            if sat:
                print(sat.describe())
                x, y = x[~sat.mask], y[~sat.mask]
            w = cal.fwhm or 0.1
            if a.axis_from == "bands":
                cal.wavelength = wavelength_from_bands(x, y, a.systems, w, a.axis_degree, a.range)
            if cal.wavelength:
                print("\nband / line              reference   offset   residual (nm)")
                for p in cal.wavelength.points:
                    print(f"{p['name']:<22} {p['reference']:10.3f} {p['offset']:+9.4f} "
                          f"{p['residual']:+9.4f}")
                print(*[f"note: {n}" for n in cal.wavelength.notes], sep="\n")
            if a.sensitivity_degree != 0:
                cal.sensitivity = sensitivity_from_bands(
                    cal.correct_x(x), y, a.systems, w, a.sensitivity_degree, a.range,
                    exclude=a.exclude_band, use=a.sensitivity_use,
                    select=a.sensitivity_select)
                resp = {p["name"]: p["response"] for p in cal.sensitivity.points}
                print("\nband               progression     wavelength  response  deviation")
                for b in cal.sensitivity.bands:
                    dev = f"{100 * b['residual']:+7.1f} %" if b.get("residual") is not None else ""
                    r = f"{resp[b['name']]:9.3f}" if b["name"] in resp else " " * 9
                    tag = "" if b["used"] else f"  (not used: {b['reason']})"
                    print(f"{b['name']:<18} {b['group']:<15} {b['wavelength']:10.2f} {r} "
                          f"{dev:>10}{tag}")
                print(*[f"note: {n}" for n in cal.sensitivity.notes], sep="\n")
            if a.out:
                np.savetxt(a.out, np.column_stack(cal.apply(x, y)), delimiter=",", fmt="%.6g")
        cal.save(a.save)
        print(f"\nsaved: {a.save}")
    except (OSError, ValueError) as exc:
        print(f"failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Which peak of a measured spectrum comes from which atom, molecule, band system or line.

    >>> from diatomspec import identify
    >>> r = identify.identify(x, y, ["N2_SPS", "N2p_FNS", "Ar_I", "O_I"], fwhm=0.3)
    >>> for p in r.peaks: print(p.pos, p.best())

Method
  1. Peaks of the measured spectrum: prominence above min_snr times the noise
     (third differences), positions refined by a parabola through the top three points.
  2. Every candidate (library key) gives a model spectrum at the instrument resolution:
     molecules at T_rot / T_vib, atoms at T_exc (or the NIST intensities).
  3. Non-negative least squares of the measurement on the candidate models plus a
     polynomial baseline, for a common shift of the wavelength axis searched within
     +-max_shift.  Candidates that do not lower the residual by more than the detection
     threshold (as in fit.py) are reported as not detected.
  4. Each peak gets the candidates that make up its intensity in that model (share),
     with the strongest line or band of each near the peak, and the distance from the
     peak of the candidate's own model.  A peak is
       "match"     position and intensity agree (model / measured height 0.5 - 2),
       "position"  a candidate has a line there, but the intensity does not agree
                   (levels not populated as the model assumes, self-absorption, a blend
                   with something else),
       "none"      not identified.
     Position alone is weak evidence for species with many lines: every such assignment
     carries the probability that a line lies there by chance, those above MAX_CHANCE
     are dropped, and a candidate that is not detected in step 3 must have more position
     matches than chance would give (Poisson, 1 %).

The result ranks candidates; it does not prove an assignment.  Confirm it with the
simultaneous fit (temperatures free) and look at the lines that should come with it.
"""
from __future__ import annotations

import argparse
import csv
import pathlib
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import lsq_linear
from scipy.signal import find_peaks as _find_peaks
from scipy.stats import poisson

from .cards import PREFIX, is_user
from .fit import DETECTION, fit_spectrum, noise_level, read_spectrum, system_component
from .spectrum import convolve_lines


INTENSITY_RANGE = (0.5, 2.0)   # model / measured height of a "match"
MAX_CHANCE = 0.2               # largest chance coincidence of a "position" assignment
STATUS = {"match": "位置・強度", "position": "位置のみ", "none": "未同定"}


def short_name(key: str) -> str:
    """'Ar_I' -> 'Ar I', 'N2p_FNS' -> 'N2+ FNS'."""
    if is_user(key):                               # a card: its name
        return key[len(PREFIX):].replace("_", " ")
    head, _, tail = key.partition("_")
    if len(head) > 1 and head.endswith("p"):
        head = head[:-1] + "+"
    return f"{head} {tail}".strip()


@dataclass
class Peak:
    pos: float
    height: float                 # above the local baseline (model baseline), as measured
    snr: float
    candidates: list = field(default_factory=list)   # [Assignment], largest share first
    explained: float = 0.0        # model height / measured height at the peak
    status: str = "none"          # "match", "position", "none" (see STATUS)

    def best(self):
        return self.candidates[0] if self.candidates else None

    @property
    def identified(self):
        """Position and intensity agree."""
        return self.status == "match"


@dataclass
class Assignment:
    key: str
    name: str
    share: float                  # fraction of the model intensity at the peak
    line_pos: float               # strongest line (atoms) or line of the band (molecules)
    label: str                    # line / band
    delta: float                  # peak - position of the candidate's model peak nearby
    atom: bool = False
    chance: float = np.nan        # probability of a line this close by chance


@dataclass
class Candidate:
    key: str
    name: str
    atom: bool
    amplitude: float              # in units of the maximum of the measurement
    gain: float                   # chi^2 gain over the noise (drop-one); > DETECTION: detected
    peaks: int = 0                # peaks it is the main part of (share >= 50 %)
    detected: bool = False
    positions: int = 0            # further peaks where only the position agrees
    T: tuple = (np.nan, np.nan)   # temperatures used (fitted when refined): rot/exc, vib


@dataclass
class Identification:
    peaks: list
    candidates: list              # [Candidate], detected first
    shift: float                  # added to the model positions (axis units)
    noise: float
    x: np.ndarray
    y: np.ndarray
    model: np.ndarray             # fitted model (measurement units)
    parts: dict                   # key: curve
    axis: str
    notes: list = field(default_factory=list)


def find_peaks(x, y, fwhm, min_snr=5.0, noise=None):
    """[(position, prominence, snr)] of the peaks of y (x ascending), and the noise of y.

    The peaks are found on y smoothed with a Gaussian of the instrument width (matched
    filter); the S/N is the prominence over the noise of the smoothed spectrum, so that
    single noisy points do not count as peaks."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    s = noise_level(y) if noise is None else noise
    s = s if s > 0 else (np.ptp(y) or 1.0) * 1e-3
    dx = float(np.median(np.diff(x)))
    sig = fwhm / (2 * np.sqrt(2 * np.log(2))) / dx          # in points
    if sig > 0.5:
        n = int(np.ceil(4 * sig))
        k = np.exp(-0.5 * (np.arange(-n, n + 1) / sig) ** 2)
        k /= k.sum()
        ysm = np.convolve(np.pad(y, n, mode="edge"), k, mode="valid")
        s_sm = s * float(np.sqrt(np.sum(k ** 2)))
    else:
        ysm, s_sm = y, s
    dist = max(1, int(round(0.5 * fwhm / dx)))
    idx, prop = _find_peaks(ysm, prominence=min_snr * s_sm, distance=dist)
    # the prominence is peak-to-valley (noise reaches about twice its amplitude):
    # also ask for the height above the local median (window of 30 widths)
    win = max(5, int(round(30 * fwhm / dx)) | 1)
    base = median_filter(ysm, size=min(win, len(ysm) // 2 * 2 - 1 or 1), mode="nearest")
    height = ysm[idx] - base[idx]
    prom_all = np.minimum(prop["prominences"], np.maximum(height, 0))
    keep = prom_all > min_snr * s_sm
    idx, proms = idx[keep], prom_all[keep]
    out = []
    for i, prom in zip(idx, proms):
        p = x[i]
        if 0 < i < len(x) - 1:                      # parabola through the top three points
            y0, y1, y2 = ysm[i - 1], ysm[i], ysm[i + 1]
            d = y0 - 2 * y1 + y2
            if d < 0:
                p = x[i] + 0.5 * (y0 - y2) / d * (x[i + 1] - x[i - 1]) / 2
        out.append((float(p), float(prom), float(prom / s_sm)))
    return out, s


def _model(comp, axis, lo, hi, fwhm, profile, T_rot, T_vib, step):
    L = comp.lines
    inten = L.intensity("emission", T_rot, T_vib, units=comp.units)
    pos = L.pos[axis]
    m = (pos >= lo - 5 * fwhm) & (pos <= hi + 5 * fwhm)
    if not m.any():
        return None
    gx, gy = convolve_lines(pos[m], inten[m], lo - 5 * fwhm, hi + 5 * fwhm, step, profile, fwhm)
    return gx, gy, pos[m], inten[m], np.flatnonzero(m)


def _line_places(model, atom, lo, hi):
    """Positions of the maxima of a model spectrum (what can be seen as a peak at the
    instrument resolution).  The threshold is low for atoms: with other populations a
    line can be much stronger than the model says."""
    gx, gy = model[:2]
    m = (gx >= lo) & (gx <= hi)
    if not m.any() or gy[m].max() <= 0:
        return np.zeros(0)
    i, _ = _find_peaks(gy, height=(1e-3 if atom else 1e-2) * gy[m].max())
    return gx[i]


def _chance(places, p, tol, window, lo, hi):
    """Probability that a random line lies within tol of p, from the local line density."""
    a, b = max(p - window, lo), min(p + window, hi)
    n = np.count_nonzero((places >= a) & (places <= b))
    return float(1 - np.exp(-2 * tol * n / (b - a)))


def _solve(y, cols, base):
    A = np.column_stack(cols + base) if cols else np.column_stack(base)
    n = len(cols)
    lb = np.r_[np.zeros(n), -np.inf * np.ones(len(base))]
    r = lsq_linear(A, y, bounds=(lb, np.inf * np.ones(A.shape[1])), method="bvls")
    res = y - A @ r.x
    return r.x, float(res @ res)


def identify(x, y, candidates, fwhm, *, axis="wavelength_air", profile="gaussian",
             T_rot=1000.0, T_vib=4000.0, T_exc=10000.0, min_snr=5.0, max_shift=None,
             baseline=1, refine=True, components=None, names=None) -> Identification:
    """Identify the peaks of (x, y) among candidate library keys (see the module doc).
    x on `axis`; fwhm (axis units) is the instrument width; max_shift (axis units,
    default 2 fwhm) is the largest common shift of the axis tried.  refine: fit the
    temperatures, width and shift of the detected candidates (fit.fit_spectrum) before
    the peaks are assigned.  components: {key: fit.Component} already computed."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    o = np.argsort(x)
    x, y = x[o], y[o]
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 10:
        raise ValueError("データの点が少なすぎます")
    if not candidates:
        raise ValueError("候補の原子・分子を選んでください")
    top = float(np.max(np.abs(y))) or 1.0
    ys = y / top
    lo, hi = float(x[0]), float(x[-1])
    max_shift = 2 * fwhm if max_shift is None else max_shift
    step = min(fwhm / 8, float(np.median(np.diff(x))))
    notes = []
    names = names or {}
    comps = dict(components or {})
    temps = {}
    for k in candidates:
        try:
            c = comps.get(k) or system_component(k)
        except (ValueError, KeyError) as exc:
            notes.append(f"{k}：計算できません（{exc}）")
            continue
        comps[k] = c
        temps[k] = (T_exc, T_exc) if c.lines.atom else (T_rot, T_vib)

    def make(k, width):
        return _model(comps[k], axis, lo, hi, width, profile, *temps[k], step)

    models = {}
    for k in temps:
        m = make(k, fwhm)
        if m is None:
            notes.append(f"{names.get(k, short_name(k))}：この範囲に線がありません")
        else:
            models[k] = m
    if not models:
        raise ValueError("どの候補にも，この範囲の線がありません")
    keys = list(models)
    t = (x - (lo + hi) / 2) / ((hi - lo) / 2 or 1.0)
    base = [t ** d for d in range(baseline + 1)]

    def columns(shift, ks):
        out = []
        for k in ks:
            gx, gy = models[k][:2]
            col = np.interp(x - shift, gx, gy, left=0.0, right=0.0)
            out.append(col / (col.max() or 1.0))
        return out

    # 1. common shift of the axis and amplitudes (non-negative least squares)
    shifts = np.linspace(-max_shift, max_shift, max(3, int(round(2 * max_shift / (fwhm / 4))) | 1)) \
        if max_shift > 0 else np.array([0.0])
    best = min(shifts, key=lambda q: _solve(ys, columns(q, keys), base)[1])
    if max_shift > 0:
        h = (shifts[1] - shifts[0]) if len(shifts) > 1 else fwhm / 4
        best = float(min(np.linspace(best - h, best + h, 9),
                         key=lambda q: _solve(ys, columns(q, keys), base)[1]))
        if abs(best) > 0.95 * max_shift:
            notes.append(f"波長軸のずれ {best:+.3g} が探した範囲の端です．波長軸を校正するか，"
                         "探す範囲を広げてください")
    noise = noise_level(ys)

    def amplitudes(ks, shift):
        cols = columns(shift, ks)
        coef, chi = _solve(ys, cols, base)
        s2 = max(chi / max(len(x) - len(coef), 1), noise ** 2, 1e-30)
        parts = {k: coef[i] * cols[i] for i, k in enumerate(ks)}
        bl = np.column_stack(base) @ coef[len(ks):]
        return parts, bl, s2, {k: float(coef[i]) for i, k in enumerate(ks)}

    parts, bl, s2, amp = amplitudes(keys, best)
    gain = {k: float(np.sum(parts[k] ** 2) / s2) for k in keys}
    det = [k for k in keys if gain[k] > DETECTION]
    width = fwhm

    # 2. temperatures, width and shift of the detected candidates
    def refit(ks):
        nonlocal best, width
        cs = []
        for k in ks:
            c = comps[k]
            c.T_rot, c.T_vib = temps[k]
            cs.append(c)
        fr = fit_spectrum(x - best, ys, cs, fwhm=width, axis=axis, baseline=baseline,
                          fit_shift=True, max_shift=max(fwhm, 0.5 * max_shift))
        best = best - fr.shift
        width = fr.fwhm
        for k, cr in zip(ks, fr.components):
            temps[k] = (cr.T_rot, cr.T_vib if np.isfinite(cr.T_vib) else cr.T_rot)
            models[k] = make(k, width)
        return fr

    for _ in range(2):
        if not (refine and det):
            break
        try:
            refit(det)
        except (ValueError, np.linalg.LinAlgError) as exc:
            notes.append(f"温度のフィットができませんでした（{exc}）．与えた温度のままです")
            break
        parts, bl, s2, amp = amplitudes(keys, best)
        gain = {k: float(np.sum(parts[k] ** 2) / s2) for k in keys}
        new = [k for k in keys if gain[k] > DETECTION]
        if new == det:
            break
        det = new

    # 3. peaks and their candidates
    tol = 0.5 * width
    places = {}
    for k in keys:
        atom = comps[k].lines.atom
        T = (max(temps[k][0], T_exc),) * 2 if atom else \
            (temps[k] if k in det else (T_rot, T_vib))
        m = _model(comps[k], axis, lo, hi, width, profile, *T, step)
        places[k] = _line_places(m, atom, lo - best, hi - best) + best

    def assignment(k, p, share, delta, chance=np.nan):
        _, _, pos, inten, rows = models[k]
        g = inten * np.exp(-4 * np.log(2) * ((pos + best - p) / width) ** 2)
        j = int(np.argmax(g))
        L, r = comps[k].lines, rows[j]
        label = f"{L.band[r]} {pos[j]:.3f}：{L.label[r]}" if L.atom else f"{L.band[r]}"
        return Assignment(k, names.get(k, short_name(k)), share, float(pos[j]), label,
                          delta, L.atom, chance)

    model = sum(parts.values()) + bl
    found, _ = find_peaks(x, ys, width, min_snr, noise)
    lead = {k: 0 for k in keys}
    peaks = []
    for p, prom, snr in found:
        h_meas = float(np.interp(p, x, ys) - np.interp(p, x, bl))
        contrib = {k: float(np.interp(p, x, parts[k])) for k in keys}
        total = sum(contrib.values())
        pk = Peak(p, h_meas * top, snr, explained=total / h_meas if h_meas > 0 else 0.0)
        for k, v in sorted(contrib.items(), key=lambda q: -q[1]):
            if total <= 0 or v < 0.05 * total:
                continue
            gx, gy = models[k][:2]
            w = (gx + best >= p - width) & (gx + best <= p + width)
            mp = float(gx[w][np.argmax(gy[w])] + best) if w.any() else p
            pk.candidates.append(assignment(k, p, v / total, p - mp))
        b = pk.best()
        if b and INTENSITY_RANGE[0] <= pk.explained <= INTENSITY_RANGE[1] and abs(b.delta) <= tol:
            pk.status = "match"
            if b.share >= 0.5:
                lead[b.key] += 1
        peaks.append(pk)
    det = [k for k in keys if gain[k] > DETECTION and lead[k] > 0]

    # peaks whose intensity does not agree: candidates with a line at the position
    rest = [q for q in peaks if q.status != "match"]
    hits = {}
    for k in keys:
        mu = 0.0
        hits[k] = []
        for q in rest:
            chance = _chance(places[k], q.pos, tol, 30 * width, lo, hi)
            mu += chance
            if not len(places[k]):
                continue
            d = q.pos - places[k][np.argmin(np.abs(places[k] - q.pos))]
            if abs(d) <= tol and chance <= MAX_CHANCE:
                hits[k].append((q, float(d), chance))
        n = len(hits[k])
        if k not in det and (n < 2 or poisson.sf(n - 1, mu) > 0.01):
            hits[k] = []
    count = {k: 0 for k in keys}
    for q in rest:
        old = {a.key: a.share for a in q.candidates}
        q.candidates = [assignment(k, q.pos, old.get(k, 0.0), d, ch)
                        for k in keys for h, d, ch in hits[k] if h is q]
        q.candidates.sort(key=lambda a: (a.key not in det, a.chance))
        if q.candidates:
            q.status = "position"
            count[q.candidates[0].key] += 1

    cands = []
    for k in keys:
        c = Candidate(k, names.get(k, short_name(k)), comps[k].lines.atom, amp.get(k, 0.0), gain[k],
                      lead[k], detected=k in det, positions=count[k])
        c.T = temps[k]
        cands.append(c)
    cands.sort(key=lambda c: (not c.detected, -c.positions if not c.detected else 0, -c.gain))
    weak = [c.name for c in cands if c.gain > DETECTION and not c.detected]
    if weak:
        notes.append("、".join(weak) + "：残差は少し下がりますが，主になるピークがないので"
                     "検出とはしません")
    npos = sum(q.status == "position" for q in peaks)
    if npos:
        notes.append(f"{npos} 本のピークは，線の位置は合いますが，強度がモデルと合いません（位置のみ）")
    und = sum(q.status == "none" for q in peaks)
    if und:
        notes.append(f"{und} 本のピークは，選んだ候補では説明できません（未同定）")
    if refine and det:
        notes.append(f"線幅 {width:.4g}（フィットで決めた値）")
    return Identification(peaks, cands, best, noise * top, x, y, model * top,
                          {k: v * top for k, v in parts.items()}, axis, notes)


# ---------------------------------------------------------------- output
def save_csv(r: Identification, path):
    path = pathlib.Path(path)
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow([f"# diatomspec peak identification; axis {r.axis}; shift added to the "
                    f"models {r.shift:+.4g}; noise {r.noise:.4g}"])
        w.writerow(["# candidates: " + "; ".join(
            f"{c.name} ({'detected' if c.detected else 'not detected'}, gain {c.gain:.3g}, "
            f"{c.peaks} peaks, {c.positions} by position only)" for c in r.candidates)])
        w.writerow(["peak", "height", "S/N", "status", "model / measured (%)", "rank", "candidate", "share (%)",
                    "line", "line / band", "peak - model", "chance (%)"])
        for p in r.peaks:
            if not p.candidates:
                w.writerow([f"{p.pos:.4f}", f"{p.height:.4g}", f"{p.snr:.1f}", p.status,
                            f"{100 * p.explained:.0f}", "", "(not identified)", "", "", "", "", ""])
            for n, a in enumerate(p.candidates, 1):
                w.writerow([f"{p.pos:.4f}", f"{p.height:.4g}", f"{p.snr:.1f}", p.status,
                            f"{100 * p.explained:.0f}", n, a.name, f"{100 * a.share:.0f}",
                            f"{a.line_pos:.4f}", a.label, f"{a.delta:+.4f}",
                            f"{100 * a.chance:.1f}" if np.isfinite(a.chance) else ""])
    return path


def main(argv=None):
    from .systems import list_systems
    ap = argparse.ArgumentParser(prog="python -m diatomspec.identify",
                                 description="実測スペクトルのピークを，候補の原子・分子の線・バンドに割り当てます")
    ap.add_argument("file", help="spectrum (x, y)")
    ap.add_argument("--candidates", nargs="+", required=True, metavar="KEY",
                    help="keys: " + ", ".join(s["key"] for s in list_systems()))
    ap.add_argument("--fwhm", type=float, required=True, help="instrument FWHM (nm)")
    ap.add_argument("--axis", default="wavelength_air")
    ap.add_argument("--T-rot", type=float, default=1000.0)
    ap.add_argument("--T-vib", type=float, default=4000.0)
    ap.add_argument("--T-exc", type=float, default=10000.0)
    ap.add_argument("--min-snr", type=float, default=5.0)
    ap.add_argument("--max-shift", type=float)
    ap.add_argument("--out", default="peaks.csv")
    a = ap.parse_args(argv)
    x, y = read_spectrum(a.file)
    r = identify(x, y, a.candidates, a.fwhm, axis=a.axis, T_rot=a.T_rot, T_vib=a.T_vib,
                 T_exc=a.T_exc, min_snr=a.min_snr, max_shift=a.max_shift)
    print(f"軸のずれ {r.shift:+.4g}")
    for c in r.candidates:
        print(f"{c.name}: {'検出' if c.detected else '検出されず'}（χ² の改善 {c.gain:.3g}，"
              f"主なピーク {c.peaks} 本，位置のみ {c.positions} 本）")
    for p in r.peaks:
        b = p.best()
        print(f"{p.pos:10.4f}  S/N {p.snr:6.1f}  " +
              (f"{STATUS[p.status]}  {b.name} {b.label}（計算/実測 {p.explained:.2f}）"
               if b else STATUS["none"]))
    for n in r.notes:
        print("注：", n)
    print("書き出し：", save_csv(r, a.out))


if __name__ == "__main__":
    main()

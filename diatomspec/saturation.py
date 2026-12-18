"""Detector saturation: find the points that must not be used.

A saturated pixel reads less than the light it received, so a fit or a calibration that
uses it is biased (too low a peak: too low a temperature, too wide a line). Three signs
are looked for in the raw counts, before any dark subtraction or sensitivity correction:

* adc      two or more points at the full scale of a 12- to 20-bit converter;
* ceiling  two or more separate peaks stop at the same height (within 0.5 %, well
           above the noise), the maximum of the spectrum, and each has a top flatter
           than its width allows (two points within 0.5 % for a sharp line): different
           lines are not that equal by chance;
* flat     the highest peak has more points within 1 % of its top than a peak of its
           width can have (at most floor(0.12 w) + 1 for a Gaussian of FWHM w pixels;
           for a band head the width is taken from its steep side).

The points above `fraction` of the saturation level (default 95 %, where detectors are
often no longer linear) and one pixel on either side are marked. The test is a
heuristic: an unsaturated spectrum can be flagged and a saturated one missed. A level
given by the user (the full scale of the detector) replaces the automatic test.

Streak camera images (detect_saturation_image) are judged on the raw pixels, not on a
mean spectrum, where one saturated pixel is averaged away: the level comes from the
whole image (pixels at the full scale of the converter, or several pixels clipped at the
same maximum), and a wavelength column is left out when any pixel of the chosen time
rows reaches `fraction` of it. Each time window is judged on its own rows.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

HOW = {"adc": "A/D 変換の上限", "ceiling": "複数のピークが同じ高さで頭打ち",
       "flat": "頂点が平ら", "given": "指定したレベル",
       "clipped": "複数の画素が同じ最大値で頭打ち"}
ADC_BITS = (12, 14, 15, 16, 18, 20)


@dataclass
class Saturation:
    level: float                     # counts at which the detector saturates
    mask: np.ndarray                 # points not to use
    how: str                         # key of HOW
    peaks: list = field(default_factory=list)       # x of the saturated maxima
    image: bool = False              # judged on the pixels of a streak image
    fraction: float = 0.95
    grow: int = 1

    @property
    def count(self) -> int:
        return int(self.mask.sum())

    def describe(self, unit: str = "nm") -> str:
        where = "，".join(f"{p:.2f}" for p in self.peaks[:6]) + ("…" if len(self.peaks) > 6 else "")
        what = "画像の画素で判定，" if self.image else ""
        return (f"飽和の疑い（{what}{HOW[self.how]}，{self.level:,.0f} カウント）："
                f"{where} {unit} 付近の {self.count} 点を使いません")

    def columns(self, data):
        """Mask over the wavelength columns for some rows of the image (2-D raw counts)."""
        return image_mask(data, self.level, self.fraction, self.grow)


def _maxima(y, half=2):
    """Indices of local maxima (largest within +-half points), strongest first."""
    n = len(y)
    idx = [i for i in range(n) if y[i] == y[max(i - half, 0):i + half + 1].max()]
    keep = []
    for i in sorted(idx, key=lambda k: -y[k]):          # plateaus give several indices
        if all(abs(i - k) > half for k in keep):
            keep.append(i)
    return keep


def _width_px(y, i, floor):
    """Width at half height of the peak at i, in points, from its steeper side: the
    shaded side of a band head is wide, the steep side is set by the instrument."""
    h = y[i] - floor
    a = b = i
    while a > 0 and y[a] - floor > h / 2:
        a -= 1
    while b < len(y) - 1 and y[b] - floor > h / 2:
        b += 1
    return max(2 * min(i - a, b - i) - 1, 1)


def _too_flat(ys, i, floor, noise, frac):
    """True if the peak at i has more points within frac of its top than a Gaussian of
    its width can have: the top t of a Gaussian of width w spans
    2 w sqrt(-ln(1 - t) / (4 ln 2)) points, so at most int(that) + 1 of them."""
    h = ys[i] - floor
    near = ys >= ys[i] - frac * h
    a = b = i
    while a > 0 and near[a - 1]:
        a -= 1
    while b < len(ys) - 1 and near[b + 1]:
        b += 1
    t = min(frac + 2 * noise / h, 0.5)
    span = 2 * _width_px(ys, i, floor) * np.sqrt(-np.log(1 - t) / (4 * np.log(2)))
    return b - a + 1 >= int(span) + 2


def detect_saturation(x, y, level: float | None = None, fraction: float = 0.95,
                      grow: int = 1) -> Saturation | None:
    """Points of (x, y) that are, or may be, saturated; None if there are none.

    x, y   raw spectrum (counts), any order of x
    level  saturation level in counts; None: automatic detection
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(y)
    if ok.sum() < 10:
        return None
    o = np.argsort(x, kind="stable")
    xs, ys = x[o], np.where(ok, y, -np.inf)[o]
    top = float(ys.max())
    if top <= 0:
        return None
    how = "given"
    if level is None:
        floor = float(np.percentile(ys[np.isfinite(ys)], 5))
        d2 = np.diff(ys[np.isfinite(ys)], 2)
        noise = 1.4826 * float(np.median(np.abs(d2))) / np.sqrt(6)
        peaks = _maxima(ys)
        tops = [i for i in peaks if ys[i] >= top - 0.005 * (top - floor)]
        # separate peaks: the signal falls well below the top between them
        tops = [i for i in tops if i == peaks[0] or ys[min(i, peaks[0]):max(i, peaks[0]) + 1].min()
                < top - 0.3 * (top - floor)]
        at_top = int(np.count_nonzero(ys >= top - 0.001 * (top - floor)))
        if at_top >= 2 and any(0.998 * (2 ** b - 1) <= top <= 2 ** b - 1
                               for b in ADC_BITS):
            how = "adc"
        elif len(tops) >= 2 and 0.005 * (top - floor) > 2 * noise and all(
                _too_flat(ys, i, floor, noise, 0.005) for i in tops):
            how = "ceiling"
        else:
            i = peaks[0]
            near = ys >= top - 0.01 * (top - floor)
            a = b = i
            while a > 0 and near[a - 1]:
                a -= 1
            while b < len(ys) - 1 and near[b + 1]:
                b += 1
            if b - a + 1 >= 3 and 0.01 * (top - floor) > 3 * noise \
                    and _too_flat(ys, i, floor, noise, 0.01):
                how = "flat"
            else:
                return None
        level = top
    m = ys >= fraction * level
    if not m.any():
        return None
    for _ in np.arange(grow):
        m = m | np.r_[m[1:], False] | np.r_[False, m[:-1]]
    mask = np.zeros(len(y), bool)
    mask[o] = m
    runs, i = [], 0
    while i < len(m):                                   # one position per run of points
        if m[i]:
            j = i
            while j + 1 < len(m) and m[j + 1]:
                j += 1
            k = i + int(np.argmax(ys[i:j + 1]))
            runs.append(float(xs[k]))
            i = j + 1
        else:
            i += 1
    return Saturation(float(level), mask, how, runs)


def image_mask(data, level: float, fraction: float = 0.95, grow: int = 1) -> np.ndarray:
    """Columns of an image (rows x columns of raw counts) where a pixel reaches
    fraction * level, widened by `grow` columns on either side."""
    data = np.atleast_2d(np.asarray(data, float))
    m = np.nanmax(np.where(np.isfinite(data), data, -np.inf), axis=0) >= fraction * level
    for _ in np.arange(grow):
        m = m | np.r_[m[1:], False] | np.r_[False, m[:-1]]
    return m


def detect_saturation_image(x, data, level: float | None = None, rows=None,
                            fraction: float = 0.95, grow: int = 1) -> Saturation | None:
    """Saturated wavelength columns of a streak image; None if there are none.

    x      wavelength of the columns
    data   raw counts, rows (time) x columns (wavelength)
    level  saturation level in counts; None: from the whole image, if it shows one
           (two or more pixels at the full scale of a 12- to 20-bit converter, or
           three or more pixels in different rows clipped at the same maximum)
    rows   boolean mask of the rows to judge (the time window); default all
    """
    x = np.asarray(x, float)
    data = np.asarray(data, float)
    if data.ndim != 2 or data.shape[1] != len(x) or not np.isfinite(data).any():
        return None
    how = "given"
    if level is None:
        top = float(np.nanmax(data))
        if top <= 0:
            return None
        hit = data >= top - max(1e-9 * top, 1e-12)
        n = int(np.count_nonzero(hit))
        if n >= 2 and any(0.998 * (2 ** b - 1) <= top <= 2 ** b - 1 for b in ADC_BITS):
            how = "adc"
        elif n >= 3 and top >= 100 and len(np.unique(np.nonzero(hit)[0])) >= 2:
            how = "clipped"
        else:
            return None
        level = top
    part = data if rows is None else data[np.asarray(rows, bool)]
    m = image_mask(part, level, fraction, grow) if len(part) else np.zeros(len(x), bool)
    if not m.any():
        return None
    peak = np.nanmax(part, axis=0)
    o = np.argsort(x, kind="stable")
    ms, ps, xs = m[o], peak[o], x[o]
    runs, i = [], 0
    while i < len(ms):                                  # one position per run of columns
        if ms[i]:
            j = i
            while j + 1 < len(ms) and ms[j + 1]:
                j += 1
            runs.append(float(xs[i + int(np.argmax(ps[i:j + 1]))]))
            i = j + 1
        else:
            i += 1
    return Saturation(float(level), m, how, runs, image=True, fraction=fraction, grow=grow)

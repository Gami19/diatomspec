"""Streak camera data: emission over time and wavelength.

The text export of a spectral streak camera (for example the ".dac" files of the
Hamamatsu HPD-TA software) is a matrix: the first row holds the wavelengths, with a
corner cell such as "ns|nm" naming the units of time and wavelength; every further row
starts with a time and holds the intensities at those wavelengths.

    >>> from diatomspec import streak
    >>> s = streak.read_streak("N2.dac")
    >>> x, y = s.spectrum(5.0, 6.0)               # mean spectrum from 5 to 6 ns
    >>> t, p = s.profile(379.0, 381.0)            # time profile of 379-381 nm
    >>> rows = streak.fit_series(s, ["N2_SPS"], s.windows(2, 16, 1.0), fwhm=0.77)

Command line:
    python -m diatomspec.streak N2.dac --systems N2_SPS N2p_FNS --fwhm 0.77 --window 1 \\
        --t-range 2 16 --calibration calibration.json --out results

The wavelength axis of the file is used as it is; correct it with a calibration
(python -m diatomspec.calibrate N2.dac --lamp mercury.dac ... also reads these files,
summed over time).
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import re
import sys
from dataclasses import dataclass

import numpy as np

_CORNER = re.compile(r"^\s*([^\s|]*)\s*\|\s*([^\s|]*)\s*$")


@dataclass
class Streak:
    wavelength: np.ndarray           # (n_w,) as in the file
    time: np.ndarray                 # (n_t,)
    data: np.ndarray                 # (n_t, n_w)
    time_unit: str = "ns"
    wavelength_unit: str = "nm"
    name: str = ""

    def _rows(self, t0, t1):
        t0 = self.time[0] if t0 is None else t0
        t1 = self.time[-1] if t1 is None else t1
        m = (self.time >= min(t0, t1)) & (self.time <= max(t0, t1))
        if not m.any():
            raise ValueError(f"{t0:g}～{t1:g} {self.time_unit} にデータがありません")
        return m

    def spectrum(self, t0=None, t1=None):
        """(wavelength, mean intensity of the rows from t0 to t1)."""
        m = self._rows(t0, t1)
        return self.wavelength.copy(), self.data[m].mean(axis=0)

    def profile(self, w0=None, w1=None):
        """(time, summed intensity of the columns from w0 to w1)."""
        w0 = self.wavelength.min() if w0 is None else w0
        w1 = self.wavelength.max() if w1 is None else w1
        m = (self.wavelength >= min(w0, w1)) & (self.wavelength <= max(w0, w1))
        if not m.any():
            raise ValueError(f"{w0:g}～{w1:g} nm にデータがありません")
        return self.time.copy(), self.data[:, m].sum(axis=1)

    def windows(self, t0, t1, width, step=None):
        """[(a, b)] time windows of the given width from t0 to t1."""
        if not width > 0:
            raise ValueError("時間の幅は正の値にしてください")
        step = width if step is None or step <= 0 else step
        out, a = [], float(t0)
        while a + width <= t1 + 1e-9 * abs(width):
            out.append((a, a + width))
            a += step
        if not out:
            raise ValueError("時間の範囲が時間の幅より短いです")
        return out


def looks_like_streak(text: str) -> bool:
    first = text.lstrip("﻿").split("\n", 1)[0]
    cells = first.split("\t")
    return len(cells) > 10 and bool(_CORNER.match(cells[0]))


def parse_streak(text: str, name: str = "") -> Streak:
    lines = [l for l in text.lstrip("﻿").splitlines() if l.strip()]
    head = lines[0].rstrip("\t").split("\t")
    m = _CORNER.match(head[0])
    if not m or len(head) < 11:
        raise ValueError("ストリークカメラのデータ（1行目が「ns|nm」と波長）ではありません")
    try:
        wl = np.array(head[1:], float)
        rows = [l.rstrip("\t").split("\t") for l in lines[1:]]
        rows = [r for r in rows if len(r) == len(head)]
        R = np.array(rows, float)
    except ValueError as exc:
        raise ValueError(f"ストリークカメラのデータを読めません：{exc}") from exc
    if R.ndim != 2 or len(R) < 2:
        raise ValueError("ストリークカメラのデータに時間の行がありません")
    t, Z = R[:, 0], R[:, 1:]
    o = np.argsort(wl)
    q = np.argsort(t, kind="stable")
    return Streak(wl[o], t[q], Z[q][:, o], m.group(1) or "?", m.group(2) or "nm", name)


def read_streak(path) -> Streak:
    raw = pathlib.Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp932", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    return parse_streak(text, pathlib.Path(path).name)


def is_streak_file(path) -> bool:
    try:
        with open(path, "rb") as fh:
            head = fh.read(4096).decode("latin-1")
    except OSError:
        return False
    return looks_like_streak(head)


# ---------------------------------------------------------------- series of fits
SERIES_KEYS = ("T_rot", "T_vib", "share")


def fit_series(streak: Streak, components, windows, *, calibration=None, saturation=None,
               progress=None, **options):
    """Fit the mean spectrum of every time window.

    components   keys of the library or fit.Component objects
    calibration  calibrate.Calibration applied to every spectrum (axis, response)
    saturation   saturation.Saturation or None; one judged on the image (.image) is
                 judged again on the rows of every window, otherwise its mask is used
    progress     called with (done, total) after every window
    options      keyword arguments of fit.fit_spectrum (fwhm, range, baseline, ...)

    Returns [(a, b, FitResult or None, message)].
    """
    from .fit import fit_spectrum, system_component
    comps = [system_component(c) if isinstance(c, str) else c for c in components]
    out = []
    for k, (a, b) in enumerate(windows):
        try:
            x, y = streak.spectrum(a, b)
            drop = (None if saturation is None
                    else saturation.columns(streak.data[streak._rows(a, b)]) if saturation.image
                    else saturation.mask)
            if calibration is not None:
                x, y = calibration.apply(x, y, dark=0.0)
            r = fit_spectrum(x, y, comps, drop=drop, **options)
            out.append((a, b, r, ""))
        except ValueError as exc:
            out.append((a, b, None, str(exc)))
        if progress is not None:
            progress(k + 1, len(windows))
    return out


def series_table(rows):
    """(header, table rows) of a series: time, then value and error of every quantity."""
    names = []
    for _, _, r, _ in rows:
        if r is not None:
            for n, _, _ in r.rows():
                if n not in names:
                    names.append(n)
    head = ["t_start", "t_end", "t_mid"] + [q for n in names for q in (n, n + " error")] \
        + ["R2", "residual rms (%)", "notes"]
    table = []
    for a, b, r, msg in rows:
        line = [a, b, (a + b) / 2]
        if r is None:
            line += [np.nan] * (2 * len(names) + 2) + [msg]
        else:
            d = {n: (v, e) for n, v, e in r.rows()}
            for n in names:
                line += list(d.get(n, (np.nan, np.nan)))
            line += [r.r2, 100 * r.rms, " / ".join(r.notes)]
        table.append(line)
    return head, table


def write_series(rows, path, time_unit="ns"):
    head, table = series_table(rows)
    head = [h.replace("t_", f"t ({time_unit}) ", 1) if h.startswith("t_") else h for h in head]
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        for line in table:
            w.writerow([f"{v:.6g}" if isinstance(v, (float, np.floating)) and np.isfinite(v)
                        else ("" if isinstance(v, (float, np.floating)) else v) for v in line])


# ---------------------------------------------------------------- command line
def main(argv=None):
    from .calibrate import Calibration
    from .saturation import detect_saturation_image
    from .systems import configure, list_systems
    from .fit import system_component
    ap = argparse.ArgumentParser(prog="python -m diatomspec.streak",
                                 description="Time-resolved fits of streak camera data")
    ap.add_argument("file", help="streak camera text export (first row: ns|nm and wavelengths)")
    ap.add_argument("--systems", nargs="+", required=True, metavar="KEY",
                    help="e.g. N2_SPS N2p_FNS; keys: " + ", ".join(s["key"] for s in list_systems()))
    ap.add_argument("--fwhm", type=float, required=True, help="starting value of the Gaussian FWHM (nm)")
    ap.add_argument("--window", type=float, required=True, help="width of a time window")
    ap.add_argument("--step", type=float, help="start of one window to the next (default: --window)")
    ap.add_argument("--t-range", type=float, nargs=2, metavar=("T0", "T1"))
    ap.add_argument("--range", type=float, nargs=2, metavar=("LO", "HI"), help="wavelengths to fit")
    ap.add_argument("--calibration", help="calibration file (wavelength axis, response)")
    ap.add_argument("--baseline", type=int, default=0)
    ap.add_argument("--T-rot", type=float, default=400.0)
    ap.add_argument("--T-vib", type=float, default=3000.0)
    ap.add_argument("--free-vib", action="store_true", help="independent population for each v'")
    ap.add_argument("--fix-fwhm", action="store_true")
    ap.add_argument("--saturation", default="auto", help='"auto", "off" or a level in counts')
    ap.add_argument("--out", help="folder for series.csv")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    try:
        s = read_streak(a.file)
        cal = Calibration.load(a.calibration) if a.calibration else None
        t0, t1 = a.t_range or (s.time[0], s.time[-1])
        windows = s.windows(t0, t1, a.window, a.step)
    except (OSError, ValueError) as exc:
        print(f"failed: {exc}", file=sys.stderr)
        return 1
    print(f"{s.name}: {len(s.time)} x {len(s.wavelength)}, {s.time[0]:g}-{s.time[-1]:g} {s.time_unit}, "
          f"{s.wavelength[0]:.2f}-{s.wavelength[-1]:.2f} nm; {len(windows)} windows")
    sat = None
    if a.saturation != "off":
        level = None if a.saturation == "auto" else float(a.saturation)
        sat = detect_saturation_image(s.wavelength, s.data, level)  # on the raw pixels
        if sat:
            print(sat.describe())
    comps = [system_component(k, configure(k), T_rot=a.T_rot, T_vib=a.T_vib,
                              vib="free" if a.free_vib else "boltzmann") for k in a.systems]
    rows = fit_series(s, comps, windows, calibration=cal, saturation=sat, fwhm=a.fwhm,
                      range=a.range, baseline=a.baseline, fit_fwhm=not a.fix_fwhm,
                      progress=lambda k, n: print(f"\r{k}/{n}", end="", flush=True))
    print()
    head, table = series_table(rows)
    show = [i for i, h in enumerate(head) if h.endswith("T_rot (K)") or h.endswith("T_vib (K)")]
    print(f"{'t_mid':>8}" + "".join(f"{head[i]:>26}" for i in show) + f"{'rms %':>8}")
    for line in table:
        print(f"{line[2]:8.3g}" + "".join(f"{line[i]:>18.0f} ± {line[i + 1]:<5.0f}" if np.isfinite(line[i])
                                          else f"{'':>26}" for i in show)
              + (f"{line[-2]:8.2f}" if np.isfinite(line[-2]) else "  " + str(line[-1])))
    if a.out:
        out = pathlib.Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        write_series(rows, out / "series.csv", s.time_unit)
        print(f"saved: {out / 'series.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

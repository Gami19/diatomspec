"""Reduced electric field E/N from the intensity ratio of N2+ FNS (0,0) to N2 SPS (0,2).

Model (quasi-steady state, local field approximation):

    R(E/N) = I_FNS(0,0) / I_SPS(0,2)
           = (nu_00 A_00 k_B0 tau_B) / (nu_02 A_02 k_C,eff tau_C0)          (energy units)

    1/tau_i  = 1/tau0_i + N (f_N2 kq_N2,i + f_O2 kq_O2,i)                   (quenching)
    k_C,eff  = k_C0 + N f_N2 k_C1 kv10 tau_C1 + N f_N2 k_C2 kv20 tau_C2
               + (N f_N2)^2 k_C2 kv21 tau_C2 kv10 tau_C1                      (vibrational
                                                                              relaxation in C)

k_B0 (e + N2 -> N2+(B, v'=0)) and k_C0..2 (e + N2 -> N2(C, v'=0..2)) are rate
coefficients from the electron Boltzmann solver (diatomspec.transport).  When the
cross sections give only the total of a state, it is shared among v' with the
Franck-Condon factors from the ground state N2 X(v=0), computed here from
spectroscopic constants.

Every constant has a value and a range.  R is monotonic in each constant, so the
lower and upper calibration curves come from choosing, for every constant, the end
of its range that lowers or raises R.

    >>> from diatomspec import transport, ratio_en
    >>> res = transport.solve(cs, {"N2": 0.8, "O2": 0.2}, transport.en_range(50, 2000, 30))
    >>> cal = ratio_en.calibration(res)                     # default constants, 101.325 kPa
    >>> cal.en_from_ratio(0.05)                              # (E/N, lower, upper) in Td

Time-resolved signals: the emission lags the excitation by the effective lifetime;
corrected_intensity() gives I + tau dI/dt (smoothed) to be used instead of I.
"""
from __future__ import annotations

import argparse
import copy
import csv
import pathlib
import re
import sys
from dataclasses import dataclass, field

import numpy as np
from scipy import constants as co

# band origins (air, nm) of the two bands, for the ratio of photon energies
LAMBDA_FNS00 = 391.44
LAMBDA_SPS02 = 380.49

# N2 X1Sigma_g+ (Huber & Herzberg 1979, via the NIST Chemistry WebBook)
N2_X = {"Te": 0.0, "we": 2358.57, "wexe": 14.324, "weye": -0.00226, "Be": 1.99824,
        "alphae": 0.017318, "De": 5.76e-6}


@dataclass
class Constant:
    key: str
    label: str
    unit: str
    value: float
    lo: float
    hi: float

    def at(self, end):
        return {"lo": self.lo, "hi": self.hi}.get(end, self.value)


def default_constants() -> list[Constant]:
    """Constants of the model: the middle of the range of reported values, with the
    range.  The values are a compilation of published measurements whose primary
    sources have not been checked here; check them before relying on the result."""
    C = Constant
    return [
        C("A00", "A 係数 FNS (0,0)", "1/s", 1.177e7, 1.140e7, 1.214e7),
        C("A02", "A 係数 SPS (0,2)", "1/s", 3.546e6, 3.532e6, 3.560e6),
        C("tau0_B0", "放射寿命 N2+(B, v'=0)", "ns", 63.0, 58.0, 68.0),
        C("tau0_C0", "放射寿命 N2(C, v'=0)", "ns", 39.5, 35.0, 44.0),
        C("tau0_C1", "放射寿命 N2(C, v'=1)", "ns", 37.1, 33.1, 41.1),
        C("tau0_C2", "放射寿命 N2(C, v'=2)", "ns", 36.1, 32.2, 40.0),
        C("kq_N2_B0", "消光 N2+(B,0) + N2", "m³/s", 8.2e-16, 6.6e-16, 9.8e-16),
        C("kq_O2_B0", "消光 N2+(B,0) + O2", "m³/s", 1.05e-15, 1.0e-15, 1.1e-15),
        C("kq_N2_C0", "消光 N2(C,0) + N2", "m³/s", 1.25e-17, 1.0e-17, 1.5e-17),
        C("kq_N2_C1", "消光 N2(C,1) + N2", "m³/s", 2.9e-17, 2.6e-17, 3.2e-17),
        C("kq_N2_C2", "消光 N2(C,2) + N2", "m³/s", 4.6e-17, 4.0e-17, 5.2e-17),
        C("kq_O2_C0", "消光 N2(C,0) + O2", "m³/s", 2.85e-16, 2.4e-16, 3.3e-16),
        C("kq_O2_C1", "消光 N2(C,1) + O2", "m³/s", 3.1e-16, 2.8e-16, 3.4e-16),
        C("kq_O2_C2", "消光 N2(C,2) + O2", "m³/s", 3.7e-16, 3.2e-16, 4.2e-16),
        C("kv20", "振動緩和 C(2→0) + N2", "m³/s", 5.28e-18, 4.85e-18, 5.71e-18),
        C("kv21", "振動緩和 C(2→1) + N2", "m³/s", 7.63e-18, 6.69e-18, 8.57e-18),
        C("kv10", "振動緩和 C(1→0) + N2", "m³/s", 1.19e-17, 1.06e-17, 1.32e-17),
    ]


# -------------------------------------------------------------------- Franck-Condon
_FCF = {}


def franck_condon():
    """(X->C for v'=0..4, X->B+ for v'=0..3) from N2 X(v=0), from the constants of
    diatomspec (RKR potentials).  Cached."""
    if "x" not in _FCF:
        import warnings
        from . import systems
        from .model import molecule_from_dict
        from .vibration import band_factors
        mx = molecule_from_dict({"molecule": {"name": "N2 X", "masses_amu": [14.0030740048] * 2,
                                              "homonuclear": True},
                                 "states": {"X": {"label": "X1Sigma_g+", "Lambda": 0, "S": 0,
                                                  "gu": "g", "equilibrium": N2_X}}})
        sps = molecule_from_dict(systems.load_system("N2_SPS"))
        fns = molecule_from_dict(systems.load_system("N2p_FNS"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            c = band_factors(sps.states["C"], mx.states["X"], mx.reduced_mass, 4, 0).fcf[:, 0]
            b = band_factors(fns.states["B"], mx.states["X"], mx.reduced_mass, 3, 0).fcf[:, 0]
        _FCF["x"] = (c, b)
    return _FCF["x"]


# -------------------------------------------------------------------- rate coefficients
@dataclass
class Source:
    """A rate coefficient: process `index` of a TransportResult times factor, or (rate
    given) computed from the EEDF with a cross section outside the Boltzmann equation."""
    index: int | None
    factor: float = 1.0
    note: str = ""
    rate: np.ndarray | None = None

    @property
    def found(self):
        return self.index is not None or self.rate is not None

    def of(self, res):
        return self.rate * self.factor if self.rate is not None else res.rates[:, self.index] * self.factor


def eedf_rate(res, table):
    """Rate coefficient (m^3/s) on res.en of a cross section table (eV, m^2) with the
    EEDFs of res: sqrt(2e/m) * integral of eps sigma(eps) F(eps).  Beyond the end of the
    table the last value is kept (as BOLSIG+ and BOLOS do)."""
    t = np.asarray(table, float)
    out = []
    for e, F in res.eedf:
        e, F = np.asarray(e, float), np.asarray(F, float)
        sg = np.interp(e, t[:, 0], t[:, 1], left=0.0, right=t[-1, 1])
        out.append(np.sqrt(2 * co.e / co.m_e) * np.trapezoid(e * sg * F, e))
    return np.array(out)


def _is_c(kind, target, product):
    return kind == "EXCITATION" and target == "N2" and bool(product) and \
        bool(re.search(r"C\s*3|C3PI|C\(?3", product, re.I)) and not re.search(r"B\s*3|E\s*3", product)


def _is_b(kind, target, product):
    return kind == "IONIZATION" and target == "N2" and bool(product) and \
        bool(re.search(r"B\s*2|B2SIG", product, re.I))


_V = re.compile(r"v\s*=?\s*(\d+)\s*\)?\s*$|,\s*v\s*=?\s*(\d+)", re.I)


def _v_of(product):
    m = _V.search(product or "")
    return int(m.group(1) or m.group(2)) if m else None


def find_sources(res, levels=None) -> dict:
    """Rate coefficients k_B0, k_C0, k_C1, k_C2.  In this order: a process for that
    vibrational level in `levels` (blocks of a CrossSectionSet or the set itself;
    rate from the EEDF, not in the Boltzmann equation), one among the collisions of res,
    or the total of the state among the collisions times its Franck-Condon factor.
    Missing ones are Source(None)."""
    fc_c, fc_b = franck_condon()
    out = {}
    cols = list(res.collisions)
    blocks = list(getattr(levels, "blocks", levels) or [])
    blocks = [b for b in blocks if getattr(b, "enabled", True)]
    for key, test, fc, n in (("C", _is_c, fc_c, 3), ("B", _is_b, fc_b, 1)):
        ext = {}
        for b in blocks:
            v = _v_of(b.product)
            if v is not None and test(b.kind, b.target, b.product) and v not in ext:
                ext[v] = b
        found = [i for i, c in enumerate(cols) if test(c.kind, c.target, c.product)]
        by_v = {_v_of(cols[i].product): i for i in found if _v_of(cols[i].product) is not None}
        total = [i for i in found if _v_of(cols[i].product) is None]
        for v in range(n):
            name = f"k_{key}{v}"
            if v in ext:
                b = ext[v]
                out[name] = Source(None, 1.0, f"{b.product}（{pathlib.Path(b.file).name}，"
                                   "EEDF から計算）", eedf_rate(res, b.data))
            elif v in by_v:
                out[name] = Source(by_v[v], 1.0, f"{cols[by_v[v]].product}")
            elif total:
                i = total[0]
                out[name] = Source(i, float(fc[v]),
                                   f"{cols[i].product} × フランク・コンドン因子 {fc[v]:.3f}")
            else:
                out[name] = Source(None, 0.0, "見つかりません")
    return out


# -------------------------------------------------------------------- the model
def number_density(pressure_pa, temperature_k):
    return pressure_pa / (co.k * temperature_k)


def ratio(res, constants=None, sources=None, pressure=101325.0, end=None, units="energy"):
    """R(E/N) on res.en for the constants at their value (end=None), or at the ends
    giving the lower (end="lower") or upper (end="upper") curve.  Also returns the
    effective lifetimes (s): R, tau_B0, tau_C0."""
    cs = {c.key: c for c in (constants or default_constants())}
    src = sources or find_sources(res)
    miss = [k for k, s in src.items() if not s.found]
    if miss:
        raise ValueError("速度係数の過程が見つかりません：" + "，".join(miss)
                         + "（N2 の C3Π 励起と N2+(B2Σ) を作る電離が必要です）")
    k = {name: s.of(res) for name, s in src.items()}
    mix = {g.upper(): v for g, v in res.mixture.items()}
    fn2, fo2 = mix.get("N2", 0.0), mix.get("O2", 0.0)
    if fn2 <= 0:
        raise ValueError("N2 を含まない混合気です")
    N = number_density(pressure, res.temperature)

    def evaluate(choice):
        v = {key: cs[key].at(choice.get(key)) for key in cs}
        q = lambda a, b: N * (fn2 * v[a] + fo2 * v[b])
        tB = 1 / (1 / (v["tau0_B0"] * 1e-9) + q("kq_N2_B0", "kq_O2_B0"))
        t0 = 1 / (1 / (v["tau0_C0"] * 1e-9) + q("kq_N2_C0", "kq_O2_C0"))
        t1 = 1 / (1 / (v["tau0_C1"] * 1e-9) + q("kq_N2_C1", "kq_O2_C1"))
        t2 = 1 / (1 / (v["tau0_C2"] * 1e-9) + q("kq_N2_C2", "kq_O2_C2"))
        nn = N * fn2
        kce = (k["k_C0"] + nn * k["k_C1"] * v["kv10"] * t1 + nn * k["k_C2"] * v["kv20"] * t2
               + nn ** 2 * k["k_C2"] * v["kv21"] * t2 * v["kv10"] * t1)
        nu = LAMBDA_SPS02 / LAMBDA_FNS00 if units == "energy" else 1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            R = nu * v["A00"] * k["k_B0"] * tB / (v["A02"] * kce * t0)
        return R, tB, t0

    if end is None:
        return evaluate({})
    mid = evaluate({})[0]
    choice = {}
    for key in cs:                      # which end of each range lowers R
        r_lo = evaluate({key: "lo"})[0]
        r_hi = evaluate({key: "hi"})[0]
        lower_is_lo = np.nanmedian(r_lo / mid) <= np.nanmedian(r_hi / mid)
        choice[key] = ("lo" if lower_is_lo else "hi") if end == "lower" else \
                      ("hi" if lower_is_lo else "lo")
    return evaluate(choice)


def fit_paris(en, R):
    """a, b of R = a exp(-b (E/N)^-0.5) (least squares in log R)."""
    en, R = np.asarray(en, float), np.asarray(R, float)
    m = np.isfinite(R) & (R > 0) & (en > 0)
    if m.sum() < 2:
        return np.nan, np.nan
    A = np.vstack([np.ones(m.sum()), -en[m] ** -0.5]).T
    (lna, b), *_ = np.linalg.lstsq(A, np.log(R[m]), rcond=None)
    return float(np.exp(lna)), float(b)


@dataclass
class Calibration:
    en: np.ndarray
    R: np.ndarray
    R_lower: np.ndarray
    R_upper: np.ndarray
    tau_B0: float                  # effective lifetimes (s)
    tau_C0: float
    mixture: dict
    temperature: float
    pressure: float
    units: str
    sources: dict = field(default_factory=dict)
    label: str = ""
    notes: list = field(default_factory=list)

    @property
    def paris(self):
        """{"mid"|"lower"|"upper": (a, b)}"""
        return {k: fit_paris(self.en, r) for k, r in
                (("mid", self.R), ("lower", self.R_lower), ("upper", self.R_upper))}

    def _invert(self, R, curve):
        en, c = np.asarray(self.en, float), np.asarray(curve, float)
        m = np.isfinite(c) & (c > 0)
        en, c = en[m], c[m]
        R = np.atleast_1d(np.asarray(R, float))
        out = np.full(R.shape, np.nan)
        if len(c) < 2:
            return out
        if np.any(np.diff(c) <= 0):    # use the increasing part only
            keep = np.concatenate([[True], np.maximum.accumulate(c)[1:] > np.maximum.accumulate(c)[:-1]])
            en, c = en[keep], c[keep]
        ok = (R >= c[0]) & (R <= c[-1]) & (R > 0)
        out[ok] = np.exp(np.interp(np.log(R[ok]), np.log(c), np.log(en)))
        return out

    def en_from_ratio(self, R):
        """(E/N, lower, upper) in Td for measured ratio(s); nan outside the curve.
        The lower E/N comes from the upper curve and the other way round."""
        mid = self._invert(R, self.R)
        lo = self._invert(R, self.R_upper)
        hi = self._invert(R, self.R_lower)
        if np.ndim(R) == 0:
            return float(mid[0]), float(lo[0]), float(hi[0])
        return mid, lo, hi

    def range_of_ratio(self):
        c = self.R[np.isfinite(self.R) & (self.R > 0)]
        return (float(c.min()), float(c.max())) if len(c) else (np.nan, np.nan)


def calibration(res, constants=None, sources=None, pressure=101325.0, units="energy",
                label=None, levels=None) -> Calibration:
    """Calibration curve (with its lower and upper curves) from a TransportResult.
    levels: cross sections of single vibrational levels (CrossSectionSet or blocks),
    used for the rate coefficients only (see find_sources)."""
    src = sources or find_sources(res, levels)
    R, tB, t0 = ratio(res, constants, src, pressure, None, units)
    lo = ratio(res, constants, src, pressure, "lower", units)[0]
    hi = ratio(res, constants, src, pressure, "upper", units)[0]
    notes = []
    if np.any(np.diff(R[np.isfinite(R)]) <= 0):
        notes.append("較正曲線が E/N に対して単調に増えていない部分があります．増えている部分だけで E/N を求めます．")
    if any(s.rate is not None for s in src.values()):
        notes.append("振動準位ごとの断面積は，計算した EEDF から速度係数を求めるのに使いました"
                     "（ボルツマン方程式には入れていません）．")
    if any(s.factor != 1.0 for s in src.values()):
        notes.append("振動準位ごとの断面積がないので，合計の断面積をフランク・コンドン因子で分けています．")
    others = [g for g in res.mixture if g.upper() not in ("N2", "O2")]
    if others:
        notes.append(f"{', '.join(others)} による消光は入れていません（N2 と O2 だけ）．")
    return Calibration(np.asarray(res.en, float), R, lo, hi, float(np.nanmedian(tB)),
                       float(np.nanmedian(t0)), dict(res.mixture), float(res.temperature),
                       float(pressure), units, src, label or res.label or "", notes)


# -------------------------------------------------------------------- time-resolved signals
def smooth(y, window):
    """Savitzky-Golay smoothing (2nd order) over `window` points (odd, >= 5); none if
    window < 5."""
    y = np.asarray(y, float)
    if window < 5 or len(y) < window:
        return y
    from scipy.signal import savgol_filter
    w = int(window) | 1
    return savgol_filter(y, w, 2, mode="interp")


def corrected_intensity(t, I, tau, window=0):
    """I_steady = I + tau dI/dt (t and tau in the same unit); dI/dt from the smoothed
    signal.  Returns (corrected, smoothed)."""
    t, I = np.asarray(t, float), np.asarray(I, float)
    s = smooth(I, window)
    return s + tau * np.gradient(s, t), s


def en_series(cal: Calibration, t, I_fns, I_sps, correct=True, window=0, time_unit="ns"):
    """E/N(t) (mid, lower, upper) and the ratio used, from two time series of band
    intensities.  correct: the lag of the emission is corrected with the effective
    lifetimes of the calibration (I + tau dI/dt for each band)."""
    scale = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "ns": 1e-9, "ps": 1e-12}[time_unit]
    if correct:
        f, _ = corrected_intensity(t, I_fns, cal.tau_B0 / scale, window)
        s, _ = corrected_intensity(t, I_sps, cal.tau_C0 / scale, window)
    else:
        f, s = smooth(I_fns, window), smooth(I_sps, window)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(s > 0, f / s, np.nan)
    mid, lo, hi = cal.en_from_ratio(r)
    return r, mid, lo, hi


# -------------------------------------------------------------------- measured spectra
def window_ratio(x, y, fns=(390.6, 391.6), sps=(379.6, 380.6), baseline=None):
    """Ratio of the integrals of y over two wavelength windows (nm) after subtracting
    a constant baseline (default: the 5th percentile of y)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    b = np.nanpercentile(y, 5) if baseline is None else baseline
    def area(lo, hi):
        m = (x >= lo) & (x <= hi)
        if m.sum() < 2:
            raise ValueError(f"{lo:g}～{hi:g} nm にデータがありません")
        return float(np.trapezoid(y[m] - b, x[m]))
    a, c = area(*fns), area(*sps)
    return a / c if c > 0 else np.nan, a, c


def streak_series(streak, fns=(390.6, 391.6), sps=(379.6, 380.6), convert=None):
    """t, I_FNS, I_SPS of a streak image: for every time row, the window integrals
    after subtracting the 5th percentile of the row.  convert(x, y) -> (x, y) maps a
    row to air wavelength with the calibration (default: as read)."""
    fs, ss = [], []
    for row in streak.data:
        x, y = (streak.wavelength, row) if convert is None else convert(streak.wavelength, row)
        _, a, c = window_ratio(x, y, fns, sps)
        fs.append(a)
        ss.append(c)
    return np.asarray(streak.time, float), np.array(fs), np.array(ss)


# -------------------------------------------------------------------- files
def _open(path):
    return open(path, "w", newline="", encoding="utf-8-sig")


def save_calibration_csv(cals, path):
    """E/N and the mid, lower and upper ratios of one or more calibrations."""
    cals = cals if isinstance(cals, (list, tuple)) else [cals]
    path = pathlib.Path(path)
    with _open(path) as fp:
        w = csv.writer(fp)
        w.writerow(["# diatomspec: calibration of E/N by FNS(0,0)/SPS(0,2) "
                    f"({cals[0].units} units, quasi-steady state)"])
        for c in cals:
            ab = c.paris
            w.writerow([f"# {c.label}: " + " ".join(f"{k}={v:.4g}" for k, v in c.mixture.items())
                        + f"; {c.temperature:g} K; {c.pressure / 1e3:g} kPa; tau_B0 = "
                        f"{c.tau_B0 * 1e12:.4g} ps; tau_C0 = {c.tau_C0 * 1e9:.4g} ns; "
                        + "; ".join(f"{k}: a={a:.5g} b={b:.5g}" for k, (a, b) in ab.items())])
        head = []
        for c in cals:
            n = f" [{c.label}]" if len(cals) > 1 else ""
            head += [f"E/N (Td){n}", f"R{n}", f"R lower{n}", f"R upper{n}"]
        w.writerow(head)
        for i in range(max(len(c.en) for c in cals)):
            row = []
            for c in cals:
                row += ([f"{c.en[i]:.6g}", f"{c.R[i]:.6e}", f"{c.R_lower[i]:.6e}", f"{c.R_upper[i]:.6e}"]
                        if i < len(c.en) else ["", "", "", ""])
            w.writerow(row)
    return path


def save_series_csv(path, t, r, mid, lo, hi, time_unit="ns"):
    path = pathlib.Path(path)
    with _open(path) as fp:
        w = csv.writer(fp)
        w.writerow([f"t ({time_unit})", "R used", "E/N (Td)", "E/N lower (Td)", "E/N upper (Td)"])
        for row in zip(t, r, mid, lo, hi):
            w.writerow([f"{v:.6g}" if np.isfinite(v) else "" for v in row])
    return path


def read_series(path, columns=None):
    """t, I_FNS, I_SPS from a CSV: by default the first three numeric columns; or
    columns = (t, fns, sps) as header names or 0-based numbers."""
    rows = []
    with open(path, encoding="utf-8-sig", errors="replace") as fp:
        for line in csv.reader(fp):
            if line and not line[0].lstrip().startswith("#"):
                rows.append(line)
    head = None
    if rows and any(re.search(r"[A-Za-z\u3040-\u9fff]", c) for c in rows[0]):
        head = [c.strip() for c in rows.pop(0)]

    def num(s):
        try:
            return float(s)
        except ValueError:
            return np.nan
    data = np.array([[num(c) for c in r] for r in rows if r], dtype=float)
    if columns is None:
        good = [j for j in range(data.shape[1]) if np.isfinite(data[:, j]).mean() > 0.5]
        if len(good) < 3:
            raise ValueError("時間，FNS の強度，SPS の強度の3列が必要です")
        columns = good[:3]
    idx = [head.index(c) if isinstance(c, str) else int(c) for c in columns]
    t, f, s = (data[:, j] for j in idx)
    m = np.isfinite(t) & np.isfinite(f) & np.isfinite(s)
    return t[m], f[m], s[m], head


# -------------------------------------------------------------------- command line
def main(argv=None):
    from . import transport
    ap = argparse.ArgumentParser(prog="python -m diatomspec.ratio_en",
                                 description="発光強度比 FNS(0,0)/SPS(0,2) による換算電界 E/N の推定")
    ap.add_argument("cross_sections", nargs="+", help="BOLSIG+ / LXCat 形式の断面積ファイル")
    ap.add_argument("--levels", nargs="+", default=[], metavar="FILE",
                    help="振動準位ごとの断面積（N2(C3,v=0..2)，N2+(B2,v=0)）．速度係数だけに使い，"
                         "ボルツマン方程式には入れません")
    ap.add_argument("--mix", nargs="+", default=["N2=0.8", "O2=0.2"], metavar="SPECIES=FRACTION")
    ap.add_argument("--en", nargs=2, type=float, default=(50.0, 3000.0), metavar=("LO", "HI"))
    ap.add_argument("--points", type=int, default=40)
    ap.add_argument("--temperature", type=float, default=300.0, help="ガス温度 (K)")
    ap.add_argument("--pressure", type=float, default=101.325, help="圧力 (kPa)")
    ap.add_argument("--photon", action="store_true",
                    help="強度を光子数で測った場合（既定はエネルギー）")
    ap.add_argument("--ratio", type=float, nargs="+", help="測った強度比 → E/N")
    ap.add_argument("--series", help="時間，FNS(0,0)，SPS(0,2) の強度の CSV → E/N(t)")
    ap.add_argument("--time-unit", default="ns")
    ap.add_argument("--no-correct", action="store_true", help="発光の遅れの補正をしない")
    ap.add_argument("--smooth", type=int, default=0, help="平滑化の点数（奇数，5 以上）")
    ap.add_argument("--out", default="calibration.csv")
    ap.add_argument("--series-out", default="en_series.csv")
    a = ap.parse_args(argv)
    cs = transport.read_cross_sections(*a.cross_sections)
    mix = {}
    for m in a.mix:
        k, _, v = m.partition("=")
        mix[k] = float(v or 1)
    res = transport.solve(cs, mix, transport.en_range(*a.en, a.points), a.temperature,
                          progress=lambda i, n: print(f"\r{i}/{n}", end="", file=sys.stderr))
    print(file=sys.stderr)
    levels = transport.read_cross_sections(*a.levels) if a.levels else None
    cal = calibration(res, pressure=a.pressure * 1e3, units="photon" if a.photon else "energy",
                      levels=levels)
    for name, s in cal.sources.items():
        print(f"{name}: {s.note}")
    print(f"実効寿命：N2+(B, v'=0) {cal.tau_B0 * 1e12:.4g} ps，N2(C, v'=0) {cal.tau_C0 * 1e9:.4g} ns")
    for k, (A, b) in cal.paris.items():
        print(f"R = a exp(-b (E/N)^-0.5)  {k}: a = {A:.5g}, b = {b:.5g}")
    for n in cal.notes:
        print("注：", n)
    print("書き出し：", save_calibration_csv(cal, a.out))
    if a.ratio:
        for r in a.ratio:
            en, lo, hi = cal.en_from_ratio(r)
            if np.isfinite(en):
                print(f"R = {r:g} → E/N = {en:.4g} Td（{lo:.4g}～{hi:.4g}）")
            else:
                lo_r, hi_r = cal.range_of_ratio()
                print(f"R = {r:g}：較正曲線の範囲（{lo_r:.3g}～{hi_r:.3g}）の外です．--en を広げてください．")
    if a.series:
        t, f, s, _ = read_series(a.series)
        r, mid, lo, hi = en_series(cal, t, f, s, not a.no_correct, a.smooth, a.time_unit)
        print("書き出し：", save_series_csv(a.series_out, t, r, mid, lo, hi, a.time_unit))


if __name__ == "__main__":
    main()

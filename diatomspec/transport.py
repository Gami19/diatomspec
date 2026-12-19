"""Electron transport and rate coefficients from the two-term Boltzmann equation.

The Boltzmann equation for the electrons in a gas is solved with BOLOS (the Python 3
port Py3bolos, bundled unchanged in ``diatomspec/_vendor/bolos`` under the GNU LGPL
v2; see the ORIGIN.md there).  The cross sections are read from a file in the
BOLSIG+ / LXCat format, which the user downloads from LXCat (www.lxcat.net) under
that database's terms; none are bundled.

    >>> from diatomspec import transport
    >>> cs = transport.read_cross_sections("Phelps_N2-O2.txt")
    >>> res = transport.solve(cs, {"N2": 0.8, "O2": 0.2}, transport.en_range(1, 1000, 30))
    >>> res.mean_energy, res.mobility_n, res.rates[:, 3]     # one value per E/N
    >>> transport.save_csv(res, "air.csv")                  # everything in one table
    >>> transport.save_rates_csv(res, "k.csv", [3, 5])     # chosen processes
    >>> transport.save_split(res, "air_csv")               # one file per item

Command line:
    python -m diatomspec.transport Phelps_N2-O2.txt --mix N2=0.8 O2=0.2 \\
        --en 1 1000 --points 30 --temperature 300 --out air.csv

Quantities (SI, as BOLSIG+ gives them): mean energy (eV), reduced mobility mu*N
(1/(m V s)), reduced diffusion D*N (1/(m s)), characteristic energy D/mu (eV),
drift velocity (m/s), rate coefficients per target molecule (m^3/s) and the reduced
Townsend coefficients alpha/N and eta/N (m^2).

Model (that of BOLOS): two-term expansion; the electron number may grow or decay
exponentially in time through ionization and attachment (like the temporal growth
model of BOLSIG+), but there is no spatial-growth (steady-state Townsend) model, no
electron-electron collisions and no superelastic collisions from excited states.
"""
from __future__ import annotations

import argparse
import copy
import csv
import logging
import pathlib
import re
import sys
from dataclasses import dataclass, field

import numpy as np
import scipy.constants as co

from .crosssections import CrossSectionSet, Issue, japanese_note
from ._vendor.bolos import grid as bgrid
from ._vendor.bolos import parser as bparser
from ._vendor.bolos import solver as bsolver

TOWNSEND = 1e-21                       # V m^2
KIND_JA = {"ELASTIC": "弾性", "EFFECTIVE": "運動量（有効）", "MOMENTUM": "運動量（有効）",
           "EXCITATION": "励起", "IONIZATION": "電離", "ATTACHMENT": "付着"}


def read_cross_sections(*paths) -> CrossSectionSet:
    """Read one or more cross-section files in the BOLSIG+ / LXCat format into one set.
    Problems in the files are kept in the set (cs.check() lists them); a file with no
    process at all raises ValueError."""
    cs = CrossSectionSet()
    for path in paths:
        issues = cs.add_file(path)
        if not any(b.file == pathlib.Path(path).name for b in cs.blocks):
            raise ValueError("\n".join(x.text() for x in issues if x.level == "error")
                             or f"{pathlib.Path(path).name} に断面積の過程がありません")
    return cs


def en_range(lo, hi, points, log=True) -> np.ndarray:
    """E/N values (Td) from lo to hi."""
    if points < 2 or lo == hi:
        return np.array([float(lo)])
    if log:
        if lo <= 0:
            raise ValueError("対数の間隔では E/N の下限は正の値にしてください")
        return np.geomspace(lo, hi, int(points))
    return np.linspace(lo, hi, int(points))


@dataclass
class Collision:
    """One process of the solution, with labels for tables and plots."""
    kind: str
    target: str
    product: str | None
    threshold: float | None

    @property
    def label(self) -> str:
        s = self.target + (f" → {self.product}" if self.product else "")
        th = f"，{self.threshold:g} eV" if self.threshold else ""
        return f"{s}（{KIND_JA.get(self.kind, self.kind)}{th}）"

    @property
    def short(self) -> str:
        s = self.target + (f"→{self.product}" if self.product else "")
        th = f" {self.threshold:g}eV" if self.threshold else ""
        return f"{s} {self.kind.lower()}{th}"


@dataclass
class TransportResult:
    en: np.ndarray                     # (n,) E/N in Td
    mixture: dict
    temperature: float
    collisions: list[Collision]
    mean_energy: np.ndarray
    mobility_n: np.ndarray
    diffusion_n: np.ndarray
    rates: np.ndarray                  # (n, n_collisions), m^3/s per target molecule
    alpha_n: np.ndarray
    eta_n: np.ndarray
    eedf: list = field(default_factory=list)       # [(energy eV, EEPF F eV^-3/2)] per E/N
    iterations: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    source: str = ""
    label: str = ""                    # name in the history
    param: tuple | None = None         # (what was varied, value) for a sweep

    def to_dict(self) -> dict:
        return {"en": self.en.tolist(), "mixture": self.mixture, "temperature": self.temperature,
                "collisions": [[c.kind, c.target, c.product, c.threshold] for c in self.collisions],
                "mean_energy": self.mean_energy.tolist(), "mobility_n": self.mobility_n.tolist(),
                "diffusion_n": self.diffusion_n.tolist(), "rates": self.rates.tolist(),
                "alpha_n": self.alpha_n.tolist(), "eta_n": self.eta_n.tolist(),
                "eedf": [[e.tolist(), f.tolist()] for e, f in self.eedf],
                "iterations": self.iterations, "notes": self.notes, "source": self.source,
                "label": self.label, "param": list(self.param) if self.param else None}

    @classmethod
    def from_dict(cls, d) -> "TransportResult":
        a = lambda k: np.asarray(d[k], float)
        rates = np.asarray(d["rates"], float).reshape(len(d["en"]), len(d["collisions"]))
        return cls(a("en"), dict(d["mixture"]), float(d["temperature"]),
                   [Collision(*c) for c in d["collisions"]], a("mean_energy"), a("mobility_n"),
                   a("diffusion_n"), rates, a("alpha_n"), a("eta_n"),
                   [(np.asarray(e, float), np.asarray(f, float)) for e, f in d.get("eedf", [])],
                   list(d.get("iterations", [])), list(d.get("notes", [])), d.get("source", ""),
                   d.get("label", ""), tuple(d["param"]) if d.get("param") else None)

    @property
    def char_energy(self):
        return self.diffusion_n / self.mobility_n

    @property
    def drift_velocity(self):
        return self.mobility_n * self.en * TOWNSEND

    @property
    def net_ionization(self):
        return self.alpha_n - self.eta_n

    def quantities(self):
        """(key, label, unit, values) of the scalar results."""
        return [("mean_energy", "平均エネルギー", "eV", self.mean_energy),
                ("mobility_n", "移動度 μN", "1/(m V s)", self.mobility_n),
                ("diffusion_n", "拡散係数 DN", "1/(m s)", self.diffusion_n),
                ("char_energy", "特性エネルギー D/μ", "eV", self.char_energy),
                ("drift_velocity", "ドリフト速度", "m/s", self.drift_velocity),
                ("alpha_n", "電離係数 α/N", "m²", self.alpha_n),
                ("eta_n", "付着係数 η/N", "m²", self.eta_n),
                ("net_ionization", "実効電離係数 (α−η)/N", "m²", self.net_ionization)]

    # (alpha - eta)/N below this (m^2) is numerical noise of the far EEDF tail
    NOISE_TOWNSEND = 1e-30

    def critical_en(self):
        """E/N (Td) where (alpha - eta)/N turns positive for good: the last upward
        sign change, above which it stays positive.  Sign changes where alpha/N and
        eta/N are both below NOISE_TOWNSEND (the far tail of the EEDF at low E/N,
        where the values are noise) are ignored.  None if there is none."""
        d = self.net_ionization
        big = np.maximum(np.abs(self.alpha_n), np.abs(self.eta_n)) >= self.NOISE_TOWNSEND
        ok = np.isfinite(d) & big
        idx = np.flatnonzero(ok)
        if len(idx) < 2:
            return None
        found = None
        for i0, i1 in zip(idx[:-1], idx[1:]):
            if d[i0] < 0 <= d[i1]:
                x0, x1 = np.log(self.en[i0]), np.log(self.en[i1])
                found = float(np.exp(x0 + (x1 - x0) * (-d[i0]) / (d[i1] - d[i0])))
            elif d[i0] >= 0 > d[i1]:
                found = None                  # negative again above: not this one
        return found


class _Notes(logging.Handler):
    """Warnings of BOLOS: those about the cross sections once, those about the EEDF
    only from the last grid of each E/N, then translated into Japanese."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.lines, self.stage, self.tail = [], [], []

    def emit(self, record):
        msg = record.getMessage()
        if msg.startswith("Target "):
            if msg not in self.lines:
                self.lines.append(msg)
        elif msg not in self.stage:
            self.stage.append(msg)

    def keep(self, en):
        for m in self.stage:
            if m.startswith("EEDF tail slopes"):
                self.tail.append((en, m))
            elif m not in self.lines:
                self.lines.append(m)
        self.stage = []

    def japanese(self) -> list[str]:
        """Notes in Japanese, the most serious first; the EEDF-tail notes of all E/N
        are summarised in one line (the one with the largest fraction of electrons)."""
        out = [japanese_note(m) for m in self.lines]
        if self.tail:
            frac = lambda m: float(re.search(r"fraction ([\d.eE+-]+)", m).group(1))
            en_max, worst = max(self.tail, key=lambda t: frac(t[1]))
            level, text = japanese_note(worst)
            ens = [t[0] for t in self.tail]
            where = (f"{en_max:.3g} Td：" if len(ens) == 1 else
                     f"{len(ens)} 点の E/N（{min(ens):.3g}～{max(ens):.3g} Td）で起きました．"
                     f"電子の割合が最も大きい {en_max:.3g} Td では，")
            out.append((level, where + text))
        order = {"error": 0, "warning": 1, "info": 2}
        out.sort(key=lambda t: order.get(t[0], 3))
        return [Issue(lv, tx).text() for lv, tx in out]


def solve(cs: CrossSectionSet, mixture: dict, en_td, temperature=300.0, cells=400,
          rtol=1e-5, maxn=300, emax_factor=15.0, progress=None, cancelled=None) -> TransportResult:
    """Solve the Boltzmann equation at each E/N (Td) for a gas mixture.

    mixture: {species: fraction}; the fractions are normalised.  Each E/N is solved
    first on a linear grid up to 60 eV, then on quadratic grids up to emax_factor
    times the mean energy, refined until the mean energy changes by less than 1 %.
    progress(i, n) is called after each E/N; cancelled() returning True stops.
    """
    en_td = np.atleast_1d(np.asarray(en_td, float))
    mix = {k: float(v) for k, v in mixture.items() if float(v) > 0}
    unknown = [k for k in mix if k not in cs.species]
    if unknown:
        raise ValueError(f"断面積ファイルにない粒子です：{', '.join(unknown)}"
                         f"（あるのは {', '.join(cs.species)}）")
    if not mix:
        raise ValueError("混合比が空です")
    errors = [x.text() for x in cs.check(mix) if x.level == "error"]
    if errors:
        raise ValueError("断面積に誤りがあるので計算できません．\n" + "\n".join(errors))
    total = sum(mix.values())
    mix = {k: v / total for k, v in mix.items()}

    notes = _Notes()
    log = logging.getLogger(bsolver.__name__.rsplit(".", 1)[0])
    log.addHandler(notes)
    old_level = log.level
    log.setLevel(logging.WARNING)
    try:
        g_lin = bgrid.LinearGrid(0.0, 60.0, int(cells))
        b = bsolver.BoltzmannSolver(g_lin)
        procs = b.load_collisions(copy.deepcopy(cs.processes))
        for name, t in b.target.items():
            t.density = mix.get(name, 0.0)
        procs = [p for p in procs if p.target is not None and p.target.density > 0]
        cols = [Collision(p.kind, p.target_name if hasattr(p, "target_name") else p.target.name,
                          p.product, p.threshold) for p in procs]
        n = len(en_td)
        out = {k: np.full(n, np.nan) for k in ("mean", "mu", "dn", "alpha", "eta")}
        rates = np.full((n, len(procs)), np.nan)
        eedf, iters, extra = [], [], []
        kT = temperature * co.k / co.eV
        guess = None
        for i, en in enumerate(en_td):
            if cancelled is not None and cancelled():
                extra.append("中止しました")
                en_td, rates = en_td[:i], rates[:i]
                out = {k: v[:i] for k, v in out.items()}
                break
            b.EN = en * TOWNSEND
            b.kT = kT
            try:
                b.grid = g_lin
                b.init()
                f = b.converge(b.maxwell(guess if guess else 2.0), maxn=maxn, rtol=max(rtol, 1e-4))
                count = 0
                for _ in range(4):
                    me = b.mean_energy(f)
                    old = b.grid
                    b.grid = bgrid.QuadraticGrid(0.0, max(emax_factor * me, 1.0), int(cells))
                    b.init()
                    f, k_it, err = b.converge(b.grid.interpolate(f, old), maxn=maxn, rtol=rtol,
                                              full=True)
                    count += k_it
                    if abs(b.mean_energy(f) - me) < 0.01 * me:
                        break
                notes.stage = []       # warnings about the final EEDF only
                me = b.mean_energy(f)
                mu = b.mobility(f)
                out["mean"][i], out["mu"][i], out["dn"][i] = me, mu, b.diffusion(f)
                rates[i] = [b.rate(f, p) for p in procs]
                vd = mu * en * TOWNSEND
                ion = sum(rates[i, j] * p.target.density for j, p in enumerate(procs)
                          if p.kind == "IONIZATION")
                att = sum(rates[i, j] * p.target.density for j, p in enumerate(procs)
                          if p.kind == "ATTACHMENT")
                out["alpha"][i], out["eta"][i] = ion / vd, att / vd
                eedf.append((np.array(b.cenergy), np.array(f)))
                iters.append(count)
                notes.keep(float(en))
                guess = 2.0 / 3.0 * me
            except Exception as e:     # ConvergenceError, singular matrix, ...
                notes.stage = []
                extra.append(f"{en:g} Td：解けませんでした（{type(e).__name__}: {e}）")
                eedf.append((np.array([]), np.array([])))
                iters.append(None)
            if progress is not None:
                progress(i + 1, n)
    finally:
        log.removeHandler(notes)
        log.setLevel(old_level)
    return TransportResult(en_td, mix, float(temperature), cols, out["mean"], out["mu"],
                           out["dn"], rates, out["alpha"], out["eta"], eedf, iters,
                           extra + notes.japanese(), cs.name)


def mixture_label(mix, temperature=None) -> str:
    s = " ".join(f"{k} {v * 100:.3g}%" for k, v in mix.items()) if len(mix) > 1 else next(iter(mix))
    return s + (f"，{temperature:g} K" if temperature is not None else "")


def normalise(mixture) -> dict:
    mix = {k: float(v) for k, v in mixture.items() if float(v) > 0}
    total = sum(mix.values())
    if total <= 0:
        raise ValueError("混合比が空です")
    return {k: v / total for k, v in mix.items()}


def sweep_conditions(mixture, temperature, what=None, values=(), species=None):
    """Conditions [(mixture, temperature, label, param)] for solve_many.

    what=None: the one condition given.  what="fraction": the fraction of species takes
    each of values (0-1); the other gases keep their ratios and share the rest
    (for example O2 from 0 to 0.2 in N2).  what="temperature": the gas temperature takes
    each of values (K)."""
    if what is None:
        mix = normalise(mixture)
        return [(mix, float(temperature), mixture_label(mix, temperature), None)]
    if what == "fraction":
        others = {k: float(v) for k, v in mixture.items() if k != species and float(v) > 0}
        rest = sum(others.values())
        if rest <= 0:
            raise ValueError(f"{species} のほかに，混合比が 0 でない粒子が必要です"
                             "（残りをその比で割り振ります）")
        out = []
        for v in values:
            if not 0 <= v <= 1:
                raise ValueError(f"混合比は 0～1 にしてください（{v:g}）")
            mix = {k: (1 - v) * w / rest for k, w in others.items()}
            if v > 0:
                mix = {species: v, **mix}
            out.append((mix, float(temperature), f"{species} {v * 100:.4g}%",
                        (f"fraction:{species}", float(v))))
        return out
    if what == "temperature":
        mix = normalise(mixture)
        return [(mix, float(t), f"{t:g} K", ("temperature", float(t))) for t in values]
    raise ValueError(f"変えるものが分かりません：{what}")


def param_label(param) -> str:
    """Axis label of a sweep parameter."""
    name = param[0] if param else ""
    if name.startswith("fraction:"):
        return f"{name.split(':', 1)[1]} の混合比 (%)"
    if name == "temperature":
        return "ガス温度 (K)"
    return name


def param_value(param) -> float:
    """Value for plots and tables (fractions in %)."""
    return param[1] * 100 if param[0].startswith("fraction:") else param[1]


def solve_many(cs, conditions, en_td, cells=400, progress=None, cancelled=None) -> list:
    """solve() for each condition of sweep_conditions(); progress(i, n) counts E/N
    points over all conditions."""
    en_td = np.atleast_1d(np.asarray(en_td, float))
    total, out = len(conditions) * len(en_td), []
    for k, (mix, temp, label, param) in enumerate(conditions):
        if cancelled is not None and cancelled():
            break
        res = solve(cs, mix, en_td, temp, cells,
                    progress=None if progress is None else
                    (lambda i, n, k=k: progress(k * len(en_td) + i, total)),
                    cancelled=cancelled)
        res.label, res.param = label, param
        out.append(res)
    return out


def value_at(res: TransportResult, key: str, en0: float) -> float:
    """A scalar quantity at E/N = en0 (Td), interpolated in log E/N; key may also be
    "critical_en"."""
    if key == "critical_en":
        c = res.critical_en()
        return np.nan if c is None else c
    y = dict((k, v) for k, _, _, v in res.quantities())[key]
    x = np.asarray(res.en, float)
    m = np.isfinite(y) & (x > 0)
    if m.sum() < 1 or en0 < x[m].min() * 0.999 or en0 > x[m].max() * 1.001:
        return np.nan
    if m.sum() == 1:
        return float(y[m][0])
    return float(np.interp(np.log(en0), np.log(x[m]), y[m]))


def save_history(results, path) -> pathlib.Path:
    """The results (with their EEDFs) as JSON, to be read again by load_history()."""
    import json
    path = pathlib.Path(path)
    path.write_text(json.dumps({"format": "diatomspec-transport-history", "version": 1,
                                "results": [r.to_dict() for r in results]}),
                    encoding="utf-8")
    return path


def load_history(path) -> list:
    import json
    d = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if d.get("format") != "diatomspec-transport-history":
        raise ValueError("diatomspec の電子輸送の履歴ファイルではありません")
    return [TransportResult.from_dict(r) for r in d["results"]]


def save_compare_csv(results, path, key: str) -> pathlib.Path:
    """One quantity of several results side by side: an E/N column and a value column
    per result (E/N columns repeated when the results have different E/N)."""
    path = pathlib.Path(path)
    if not results:
        raise ValueError("比べる結果がありません")
    lab, unit = {k: (l, u) for k, l, u, _ in results[0].quantities()}[key]
    same = all(len(r.en) == len(results[0].en) and np.allclose(r.en, results[0].en)
               for r in results)
    with _open(path) as fp:
        w = csv.writer(fp)
        w.writerow([f"# diatomspec transport (BOLOS): {lab} ({unit}) of {len(results)} results"])
        if same:
            w.writerow(["E/N (Td)"] + [r.label or f"#{i + 1}" for i, r in enumerate(results)])
            vals = [dict((k, v) for k, _, _, v in r.quantities())[key] for r in results]
            for i, en in enumerate(results[0].en):
                w.writerow([f"{en:.6g}"] + [f"{v[i]:.6e}" for v in vals])
        else:
            head = []
            for i, r in enumerate(results):
                name = r.label or f"#{i + 1}"
                head += [f"E/N (Td) [{name}]", f"{lab} [{name}]"]
            w.writerow(head)
            for i in range(max(len(r.en) for r in results)):
                row = []
                for r in results:
                    v = dict((k, v) for k, _, _, v in r.quantities())[key]
                    row += [f"{r.en[i]:.6g}", f"{v[i]:.6e}"] if i < len(r.en) else ["", ""]
                w.writerow(row)
    return path


def save_summary_csv(results, path, en0=None, keys=("mean_energy", "mobility_n", "alpha_n",
                                                     "eta_n")) -> pathlib.Path:
    """One row per result: label, mixture, temperature, the varied parameter, the
    critical E/N and (at E/N = en0) the chosen quantities."""
    path = pathlib.Path(path)
    with _open(path) as fp:
        w = csv.writer(fp)
        w.writerow(["# diatomspec transport (BOLOS): summary of results"])
        units = {k: (l, u) for k, l, u, _ in results[0].quantities()} if results else {}
        w.writerow(["label", "mixture", "temperature (K)", "parameter", "value",
                    "critical E/N (Td)"]
                   + ([f"{units[k][0]} ({units[k][1]}) at {en0:g} Td" for k in keys] if en0 else []))
        for r in results:
            c = r.critical_en()
            w.writerow([r.label, " ".join(f"{k}={v:.4g}" for k, v in r.mixture.items()),
                        f"{r.temperature:g}", param_label(r.param) if r.param else "",
                        f"{param_value(r.param):.6g}" if r.param else "",
                        f"{c:.6g}" if c else ""]
                       + ([f"{value_at(r, k, en0):.6e}" for k in keys] if en0 else []))
    return path


def _header(res: TransportResult, what: str) -> list[str]:
    mix = " ".join(f"{k}={v:.4g}" for k, v in res.mixture.items())
    return [f"# diatomspec transport (BOLOS): {what}; {res.source}; {mix}; {res.temperature:g} K"]


def _open(path):
    return open(path, "w", newline="", encoding="utf-8-sig")


def save_csv(res: TransportResult, path) -> pathlib.Path:
    """Everything in one table: E/N, the scalar quantities and every rate coefficient."""
    path = pathlib.Path(path)
    q = res.quantities()
    with _open(path) as fp:
        w = csv.writer(fp)
        w.writerow(_header(res, "all quantities"))
        w.writerow(["E/N (Td)"] + [f"{lab} ({u})" for _, lab, u, _ in q]
                   + [f"k: {c.short} (m3/s)" for c in res.collisions])
        for i, en in enumerate(res.en):
            w.writerow([f"{en:.6g}"] + [f"{v[i]:.6e}" for *_, v in q]
                       + [f"{r:.6e}" for r in res.rates[i]])
    return path


QUANTITY_KEYS = ("mean_energy", "mobility_n", "diffusion_n", "char_energy", "drift_velocity",
                 "alpha_n", "eta_n", "net_ionization")


def save_quantities_csv(res: TransportResult, path, keys=None) -> pathlib.Path:
    """E/N and the chosen scalar quantities (keys of TransportResult.quantities(); all
    of them when keys is None)."""
    path = pathlib.Path(path)
    q = [t for t in res.quantities() if keys is None or t[0] in keys]
    if not q:
        raise ValueError("書き出す量がありません")
    with _open(path) as fp:
        w = csv.writer(fp)
        w.writerow(_header(res, ", ".join(t[0] for t in q)))
        w.writerow(["E/N (Td)"] + [f"{lab} ({u})" for _, lab, u, _ in q])
        for i, en in enumerate(res.en):
            w.writerow([f"{en:.6g}"] + [f"{v[i]:.6e}" for *_, v in q])
    return path


def save_rates_csv(res: TransportResult, path, indices=None) -> pathlib.Path:
    """E/N and the rate coefficients (m^3/s per target molecule) of the chosen processes
    (indices into res.collisions; all when None).  A second header row gives the
    threshold of each process."""
    path = pathlib.Path(path)
    idx = list(range(len(res.collisions))) if indices is None else list(indices)
    if not idx:
        raise ValueError("書き出す過程がありません")
    cols = [res.collisions[j] for j in idx]
    with _open(path) as fp:
        w = csv.writer(fp)
        w.writerow(_header(res, "rate coefficients (m3/s)"))
        w.writerow(["E/N (Td)"] + [c.short for c in cols])
        w.writerow(["threshold (eV)"] + [f"{c.threshold:g}" if c.threshold else "" for c in cols])
        for i, en in enumerate(res.en):
            w.writerow([f"{en:.6g}"] + [f"{res.rates[i, j]:.6e}" for j in idx])
    return path


DIST_KINDS = {"eedf": ("EEDF f (eV^-1)", "EEDF f(ε) (eV⁻¹)"),
              "eepf": ("EEPF F (eV^-3/2)", "EEPF F(ε) (eV⁻³ᐟ²)")}


def distribution(e, F, kind="eedf"):
    """The distribution of one E/N as kind: "eepf" is F (eV^-3/2) as BOLOS gives it,
    normalised so that the integral of F sqrt(e) de is 1; "eedf" is f = F sqrt(e)
    (eV^-1), whose integral is 1."""
    e, F = np.asarray(e, float), np.asarray(F, float)
    if kind == "eepf":
        return F
    if kind == "eedf":
        return F * np.sqrt(np.clip(e, 0.0, None))
    raise ValueError(f"分布の種類が分かりません：{kind}")


def save_eedf_csv(res: TransportResult, path, indices=None, kind="eedf") -> pathlib.Path:
    """Electron energy distributions.

    EEPF F (eV^-3/2) is normalised so that the integral of F sqrt(e) de is 1; the EEDF
    f = F sqrt(e) (eV^-1) then has integral 1.  One E/N (indices into res.en): columns
    energy, EEDF and EEPF.  Several (all when None): a pair of columns, energy and the
    distribution of kind ("eedf" or "eepf"), for each E/N, since the energy grid
    differs from one E/N to the next."""
    path = pathlib.Path(path)
    idx = [i for i in (range(len(res.en)) if indices is None else indices)
           if i < len(res.eedf) and len(res.eedf[i][0])]
    if not idx:
        raise ValueError("書き出す EEDF がありません")
    with _open(path) as fp:
        w = csv.writer(fp)
        if len(idx) == 1:
            w.writerow(_header(res, "EEDF f = F*sqrt(energy) (integral 1) and EEPF F"))
            i = idx[0]
            e, F = res.eedf[i]
            w.writerow([f"E/N = {res.en[i]:.6g} Td", f"mean energy = {res.mean_energy[i]:.6g} eV"])
            w.writerow(["energy (eV)", "EEDF f (eV^-1)", "EEPF F (eV^-3/2)"])
            for a, b, c in zip(e, distribution(e, F, "eedf"), F):
                w.writerow([f"{a:.6g}", f"{b:.6e}", f"{c:.6e}"])
        else:
            col = DIST_KINDS[kind][0]
            w.writerow(_header(res, f"{col}" + ("; integral 1" if kind == "eedf" else
                                                "; integral of F sqrt(e) de = 1")))
            head = []
            for i in idx:
                head += [f"energy (eV) @ {res.en[i]:.6g} Td", f"{col} @ {res.en[i]:.6g} Td"]
            w.writerow(head)
            dist = {i: distribution(*res.eedf[i], kind) for i in idx}
            n = max(len(res.eedf[i][0]) for i in idx)
            for k in range(n):
                row = []
                for i in idx:
                    e = res.eedf[i][0]
                    row += [f"{e[k]:.6g}", f"{dist[i][k]:.6e}"] if k < len(e) else ["", ""]
                w.writerow(row)
    return path


def save_ratio_csv(res: TransportResult, path, a: int, b: int) -> pathlib.Path:
    """E/N, the rate coefficients of processes a and b, and their ratio k_a / k_b."""
    path = pathlib.Path(path)
    ca, cb = res.collisions[a], res.collisions[b]
    with _open(path) as fp:
        w = csv.writer(fp)
        w.writerow(_header(res, "ratio of rate coefficients"))
        w.writerow(["E/N (Td)", f"k_a: {ca.short} (m3/s)", f"k_b: {cb.short} (m3/s)", "k_a / k_b"])
        for i, en in enumerate(res.en):
            ka, kb = res.rates[i, a], res.rates[i, b]
            r = ka / kb if kb > 0 else float("nan")
            w.writerow([f"{en:.6g}", f"{ka:.6e}", f"{kb:.6e}", f"{r:.6e}"])
    return path


SPLIT_FILES = {"mean_energy": "mean_energy.csv", "mobility_n": "mobility.csv",
               "diffusion_n": "diffusion.csv", "char_energy": "characteristic_energy.csv",
               "drift_velocity": "drift_velocity.csv", "alpha_n": "ionization_coefficient.csv",
               "eta_n": "attachment_coefficient.csv",
               "net_ionization": "net_ionization_coefficient.csv"}


def save_split(res: TransportResult, folder, prefix="") -> list[pathlib.Path]:
    """Every item in its own CSV in folder: one file per transport coefficient, the
    rate coefficients, the EEDFs and EEPFs and the table of all transport coefficients."""
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = [save_quantities_csv(res, folder / f"{prefix}{name}", [key])
           for key, name in SPLIT_FILES.items()]
    out.append(save_quantities_csv(res, folder / f"{prefix}transport_coefficients.csv"))
    out.append(save_rates_csv(res, folder / f"{prefix}rate_coefficients.csv"))
    out.append(save_eedf_csv(res, folder / f"{prefix}eedf.csv", kind="eedf"))
    out.append(save_eedf_csv(res, folder / f"{prefix}eepf.csv", kind="eepf"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m diatomspec.transport",
                                 description="電子の輸送係数と反応速度係数（BOLOS，2項近似）")
    ap.add_argument("cross_sections", nargs="+",
                    help="BOLSIG+ / LXCat 形式の断面積ファイル（粒子ごとのファイルを並べてもよい）")
    ap.add_argument("--mix", nargs="+", required=True, metavar="SPECIES=FRACTION",
                    help="混合比（例：N2=0.8 O2=0.2）")
    ap.add_argument("--en", nargs=2, type=float, default=(1.0, 1000.0), metavar=("LO", "HI"),
                    help="E/N の範囲 (Td)")
    ap.add_argument("--points", type=int, default=30)
    ap.add_argument("--linear", action="store_true", help="等間隔（既定は対数間隔）")
    ap.add_argument("--temperature", type=float, default=300.0, help="ガス温度 (K)")
    ap.add_argument("--cells", type=int, default=400, help="エネルギー格子の数")
    ap.add_argument("--exclude", nargs="+", default=[], metavar="TEXT",
                    help="名前にこの文字列を含む過程を外す（例：'N2(rot)'）")
    ap.add_argument("--sweep-fraction", nargs=4, metavar=("SPECIES", "LO", "HI", "N"),
                    help="この粒子の混合比を LO～HI（0～1）で N 通りに変える（残りは今の比で割り振る）")
    ap.add_argument("--sweep-temperature", nargs=3, type=float, metavar=("LO", "HI", "N"),
                    help="ガス温度を LO～HI (K) で N 通りに変える")
    ap.add_argument("--out", default="transport.csv",
                    help="結果の CSV（条件を変えるときは，条件ごとに名前の後ろへ番号を付け，"
                         "まとめの _summary.csv も書く）")
    ap.add_argument("--eedf", help="EEDF f（eV⁻¹，積分 1）の CSV も書き出す")
    ap.add_argument("--eepf", help="EEPF F = f/√ε（eV⁻³ᐟ²）の CSV も書き出す")
    ap.add_argument("--split", metavar="DIR",
                    help="量ごとの CSV（輸送係数ごと，速度係数，EEDF）をこのフォルダに書き出す")
    a = ap.parse_args(argv)
    cs = read_cross_sections(*a.cross_sections)
    for i, b in enumerate(cs.blocks):
        if any(t in b.label for t in a.exclude):
            cs.set_enabled(i, False)
    mix = {}
    for m in a.mix:
        k, _, v = m.partition("=")
        mix[k] = float(v or 1)
    en = en_range(*a.en, a.points, log=not a.linear)
    print(cs.describe())
    for x in cs.check(mix):
        print(x.text())
    if a.sweep_fraction:
        sp, lo, hi, n = a.sweep_fraction
        conds = sweep_conditions(mix, a.temperature, "fraction",
                                 np.linspace(float(lo), float(hi), int(n)), sp)
    elif a.sweep_temperature:
        lo, hi, n = a.sweep_temperature
        conds = sweep_conditions(mix, a.temperature, "temperature", np.linspace(lo, hi, int(n)))
    else:
        conds = sweep_conditions(mix, a.temperature)
    results = solve_many(cs, conds, en, a.cells,
                         progress=lambda i, n: print(f"\r{i}/{n}", end="", file=sys.stderr))
    print(file=sys.stderr)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for k, res in enumerate(results):
        if len(results) > 1:
            print(f"--- {res.label}")
        for i, x in enumerate(res.en):
            print(f"{x:10.4g} Td  <e> = {res.mean_energy[i]:8.4g} eV  muN = {res.mobility_n[i]:.4e}"
                  f"  alpha/N = {res.alpha_n[i]:.3e}  eta/N = {res.eta_n[i]:.3e}")
        c = res.critical_en()
        if c:
            print(f"実効電離係数が 0 になる E/N：{c:.4g} Td")
        for s in res.notes:
            print(s)
        target = out if len(results) == 1 else out.with_name(f"{out.stem}_{k + 1:02d}{out.suffix}")
        print("書き出し：", save_csv(res, target))
        if a.eedf:
            e = pathlib.Path(a.eedf)
            print("書き出し：", save_eedf_csv(res, e if len(results) == 1 else
                                         e.with_name(f"{e.stem}_{k + 1:02d}{e.suffix}")))
        if a.eepf:
            e = pathlib.Path(a.eepf)
            print("書き出し：", save_eedf_csv(res, e if len(results) == 1 else
                                         e.with_name(f"{e.stem}_{k + 1:02d}{e.suffix}"), kind="eepf"))
        if a.split:
            d = pathlib.Path(a.split) if len(results) == 1 else pathlib.Path(a.split) / f"{k + 1:02d}"
            for f in save_split(res, d):
                print("書き出し：", f)
    if len(results) > 1:
        print("書き出し：", save_summary_csv(results, out.with_name(f"{out.stem}_summary{out.suffix}")))


if __name__ == "__main__":
    main()

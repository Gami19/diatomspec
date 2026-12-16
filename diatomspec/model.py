"""Molecule / electronic-state description built from spectroscopic constants."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

# Effective-Hamiltonian constants per vibrational level (cm^-1).
LEVEL_KEYS = ("T", "B", "D", "H", "A", "A_D", "lambda", "lambda_D",
              "gamma", "gamma_D", "o", "p", "q", "p_D", "q_D")
# Fine-structure keys that may be given as a scalar or as a polynomial in
# (v+1/2) inside [states.X.equilibrium].
FINE_KEYS = ("A", "A_D", "lambda", "lambda_D", "gamma", "gamma_D",
             "o", "p", "q", "p_D", "q_D")
EQ_KEYS = ("Te", "we", "wexe", "weye", "weze", "Be", "alphae", "gammae",
           "De", "betae", "He") + FINE_KEYS


def _poly(value: Any, x: float) -> float:
    if isinstance(value, (list, tuple)):
        return float(sum(c * x ** k for k, c in enumerate(value)))
    return float(value)


@dataclass
class ElectronicState:
    """One 2S+1 Lambda electronic state.

    Constants come from Dunham-type equilibrium expansions
    (``equilibrium``) and/or explicit per-level values (``levels``);
    explicit values win.
    """

    name: str
    Lambda: int
    S: float
    label: str = ""
    gu: str | None = None          # "g" / "u" for homonuclear molecules
    reflection: str = "+"          # "+" / "-" (meaningful for Sigma states)
    equilibrium: dict[str, Any] = field(default_factory=dict)
    levels: dict[int, dict[str, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if int(self.Lambda) != self.Lambda or self.Lambda < 0:
            raise ValueError(f"{self.name}: Lambda must be a nonnegative integer")
        self.Lambda = int(self.Lambda)
        if abs(2 * self.S - round(2 * self.S)) > 1e-9 or self.S < 0:
            raise ValueError(f"{self.name}: S must be a nonnegative (half-)integer")
        if self.gu not in (None, "g", "u"):
            raise ValueError(f"{self.name}: gu must be 'g' or 'u'")
        if self.reflection not in ("+", "-"):
            raise ValueError(f"{self.name}: reflection must be '+' or '-'")
        unknown = set(self.equilibrium) - set(EQ_KEYS)
        if unknown:
            raise ValueError(f"{self.name}: unknown equilibrium keys {sorted(unknown)}")
        self.levels = {int(v): dict(c) for v, c in self.levels.items()}
        for v, c in self.levels.items():
            bad = set(c) - set(LEVEL_KEYS)
            if bad:
                raise ValueError(f"{self.name} v={v}: unknown keys {sorted(bad)}")
        if not self.label:
            self.label = self.name

    # -- symmetry -----------------------------------------------------------
    @property
    def s_reflection(self) -> int:
        """Brown's s: 1 for Sigma^- states, else 0."""
        return 1 if (self.Lambda == 0 and self.reflection == "-") else 0

    @property
    def half_integer_J(self) -> bool:
        return round(2 * self.S) % 2 == 1

    # -- vibrational dependence --------------------------------------------
    def G(self, v):
        """Vibrational term G(v) relative to the potential minimum."""
        e = self.equilibrium
        x = v + 0.5
        return (e.get("we", 0.0) * x - e.get("wexe", 0.0) * x ** 2
                + e.get("weye", 0.0) * x ** 3 + e.get("weze", 0.0) * x ** 4)

    def Bv(self, v):
        e = self.equilibrium
        x = v + 0.5
        return e["Be"] - e.get("alphae", 0.0) * x + e.get("gammae", 0.0) * x ** 2

    # -- functions used to build the potential (RKR) ---------------------
    def _level_fit(self):
        """Polynomial fits of explicit per-level T and B (needs >= 3 levels).

        Returns (Te, G-coefficients, B-coefficients) in powers of x = v+1/2,
        or None when too few levels are given.
        """
        if getattr(self, "_fit_cache", None) is not None:
            return self._fit_cache or None
        vs = sorted(v for v, c in self.levels.items() if "T" in c and "B" in c)
        if len(vs) < 3 or vs[:3] != [0, 1, 2]:
            self._fit_cache = False
            return None
        import numpy as np
        x = np.array(vs, dtype=float) + 0.5
        T = np.array([self.levels[v]["T"] for v in vs])
        Bv = np.array([self.levels[v]["B"] for v in vs])
        degG = min(4, len(vs) - 2)          # leave at least 1 dof
        degB = min(3, len(vs) - 2)
        cg = np.polynomial.polynomial.polyfit(x, T, degG)
        cb = np.polynomial.polynomial.polyfit(x, Bv, degB)
        self._fit_cache = (float(cg[0]), cg[1:].tolist(), cb.tolist())
        return self._fit_cache

    def G_pot(self, v):
        """G(v) above the minimum used for the potential: fitted to the
        per-level T values when available, else the equilibrium expansion."""
        f = self._level_fit()
        if f is None:
            return self.G(v)
        x = v + 0.5
        return sum(c * x ** (k + 1) for k, c in enumerate(f[1]))

    def B_pot(self, v):
        f = self._level_fit()
        if f is None:
            return self.Bv(v)
        x = v + 0.5
        return sum(c * x ** k for k, c in enumerate(f[2]))

    def Be_pot(self) -> float:
        f = self._level_fit()
        return float(f[2][0]) if f is not None else float(self.equilibrium["Be"])

    def has_potential_constants(self) -> bool:
        e = self.equilibrium
        return all(k in e for k in ("we", "Be"))

    def constants(self, v: int) -> dict[str, float]:
        """Effective-Hamiltonian constants of vibrational level v."""
        c = {k: 0.0 for k in LEVEL_KEYS}
        e = self.equilibrium
        x = v + 0.5
        if e:
            c["T"] = e.get("Te", 0.0) + self.G(v)
            if "Be" in e:
                c["B"] = self.Bv(v)
            c["D"] = e.get("De", 0.0) + e.get("betae", 0.0) * x
            c["H"] = e.get("He", 0.0)
            for k in FINE_KEYS:
                if k in e:
                    c[k] = _poly(e[k], x)
        c.update(self.levels.get(int(v), {}))
        if c["B"] == 0.0:
            raise ValueError(f"{self.name} v={v}: no rotational constant B")
        return c


@dataclass
class Molecule:
    name: str
    states: dict[str, ElectronicState]
    reduced_mass: float | None = None      # amu
    homonuclear: bool = False
    nuclear_spin: float = 0.0              # I of each nucleus (homonuclear)

    def __post_init__(self) -> None:
        if self.homonuclear:
            for s in self.states.values():
                if s.gu is None:
                    raise ValueError(f"homonuclear molecule: state {s.name} needs gu")

    def nuclear_weight(self, state: ElectronicState, parity: int) -> float:
        """Nuclear-spin statistical weight of a level with total parity +/-1."""
        if not self.homonuclear:
            return 1.0
        I = self.nuclear_spin
        symmetric = (parity == 1) == (state.gu == "g")
        g_sym = (2 * I + 1) * (I + 1)
        g_anti = (2 * I + 1) * I
        boson = abs(I - round(I)) < 1e-9
        if not boson:
            g_sym, g_anti = g_anti, g_sym
        return g_sym if symmetric else g_anti


def molecule_from_dict(d: dict) -> Molecule:
    m = d["molecule"]
    if "reduced_mass_amu" in m:
        mu = float(m["reduced_mass_amu"])
    elif "masses_amu" in m:
        m1, m2 = m["masses_amu"]
        mu = m1 * m2 / (m1 + m2)
    else:
        mu = None
    states = {}
    for name, s in d.get("states", {}).items():
        states[name] = ElectronicState(
            name=name, Lambda=s["Lambda"], S=s["S"], label=s.get("label", ""),
            gu=s.get("gu"), reflection=s.get("reflection", "+"),
            equilibrium=s.get("equilibrium", {}),
            levels={int(k): v for k, v in s.get("levels", {}).items()},
        )
    return Molecule(name=m.get("name", ""), states=states, reduced_mass=mu,
                    homonuclear=bool(m.get("homonuclear", False)),
                    nuclear_spin=float(m.get("nuclear_spin", 0.0)))


def is_close_int(x: float) -> bool:
    return math.isclose(x, round(x), abs_tol=1e-9)

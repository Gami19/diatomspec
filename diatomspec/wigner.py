"""Wigner 3-j symbol (Condon--Shortley phase).

Adapted from Duo: diatom.f90::three_j (Copyright (c) 2015 Sergey Yurchenko,
MIT License; see LICENSE). Duo's logarithmic factorial sum is replaced by an
exact rational sum of the same Racah formula.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
import math


def _twice(value: float, name: str) -> int:
    value = float(value)
    if not math.isfinite(value) or abs(2 * value - round(2 * value)) > 1e-9:
        raise ValueError(f"{name} must be an integer or half-integer")
    return round(2 * value)


@lru_cache(maxsize=None)
def _wigner_3j_twice(a: int, b: int, c: int, u: int, v: int, w: int) -> float:
    if min(a, b, c) < 0:
        raise ValueError("angular momenta j must be nonnegative")
    if (u + v + w != 0 or c > a + b or c < abs(a - b) or (a + b + c) % 2
            or any(abs(m) > j or (j - m) % 2
                   for j, m in ((a, u), (b, v), (c, w)))):
        return 0.0
    f = math.factorial
    lo = max(0, (a + v - c) // 2, (b - c - u) // 2)
    hi = min((a - u) // 2, (b + v) // 2, (a + b - c) // 2)
    total = Fraction(0)
    for z in range(lo, hi + 1):
        den = (f((a - u) // 2 - z) * f((c - b + u) // 2 + z)
               * f((b + v) // 2 - z) * f((c - a - v) // 2 + z)
               * f(z) * f((a + b - c) // 2 - z))
        total += Fraction((-1) ** z, den)
    if not total:
        return 0.0
    pref2 = Fraction(
        f((a + b - c) // 2) * f((a + c - b) // 2) * f((b + c - a) // 2)
        * f((a + u) // 2) * f((a - u) // 2)
        * f((b - v) // 2) * f((b + v) // 2)
        * f((c + w) // 2) * f((c - w) // 2),
        f((a + b + c) // 2 + 1),
    )
    mag = math.sqrt(float(pref2 * total * total))
    phase = (-1) ** ((a - b - w) // 2)
    return phase * (mag if total > 0 else -mag)


def wigner_3j(j1: float, j2: float, j3: float,
              m1: float, m2: float, m3: float) -> float:
    """(j1 j2 j3; m1 m2 m3). Forbidden couplings return 0."""
    return _wigner_3j_twice(*(_twice(x, n) for x, n in zip(
        (j1, j2, j3, m1, m2, m3), ("j1", "j2", "j3", "m1", "m2", "m3"))))

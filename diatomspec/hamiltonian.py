"""Effective rotational Hamiltonian of one (state, v) in a Hund's case (a) basis.

Basis: |Lambda_s, Sigma, Omega; J> with signed Lambda_s = +/-Lambda,
Omega = Lambda_s + Sigma, |Omega| <= J. Molecule-fixed J+/- obey the
anomalous commutation rules (J+ lowers Omega).

    H = T + B N^2 - D N^4 + H N^6
        + A Lz Sz + (A_D/2)[N^2, Lz Sz]+
        + (2/3) lambda (3 Sz^2 - S^2) + (lambda_D/2)[N^2, ...]+
        + gamma N.S + (gamma_D/2)[N^2, N.S]+
        + Lambda doubling (Pi states, Brown & Merer 1979 form):
          (o+p+q)/2 (S+^2 e^{-2i phi} + S-^2 e^{2i phi})
          - (p+2q)/2 (J+S+ e^{-2i phi} + J-S- e^{2i phi})
          + q/2     (J+^2 e^{-2i phi} + J-^2 e^{2i phi})
        (p_D, q_D: [N^2, ...]+/2 of the p and q parts)

Parity: sigma_v |Lambda, Sigma, Omega> = (-1)^(J-S+s) |-Lambda, -Sigma, -Omega>
(Brown & Carrington convention; s=1 for Sigma^- states). H is block
diagonalised in the sigma_v eigenbasis, so e/f levels never mix, even when
they are degenerate.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .model import ElectronicState

BasisState = tuple[float, float, float]   # (Lambda_s, Sigma, Omega)


def basis(state: ElectronicState, J: float) -> list[BasisState]:
    L, S = state.Lambda, state.S
    lams = (L, -L) if L > 0 else (0,)
    out = []
    n_sig = round(2 * S) + 1
    for lam in lams:
        for k in range(n_sig):
            sig = -S + k
            om = lam + sig
            if abs(om) <= J + 1e-9:
                out.append((float(lam), float(sig), float(om)))
    return out


def _apply(op: str, st: BasisState, J: float, S: float, L: int):
    lam, sig, om = st
    if op == "J+":       # molecule-fixed: lowers Omega
        c = J * (J + 1) - om * (om - 1)
        return (lam, sig, om - 1), math.sqrt(max(c, 0.0))
    if op == "J-":
        c = J * (J + 1) - om * (om + 1)
        return (lam, sig, om + 1), math.sqrt(max(c, 0.0))
    if op == "Jz":
        return st, om
    if op == "S+":
        c = S * (S + 1) - sig * (sig + 1)
        return (lam, sig + 1, om), math.sqrt(max(c, 0.0))
    if op == "S-":
        c = S * (S + 1) - sig * (sig - 1)
        return (lam, sig - 1, om), math.sqrt(max(c, 0.0))
    if op == "Sz":
        return st, sig
    if op == "Lz":
        return st, lam
    if op in ("e+", "e-"):   # e^{+-2 i phi}: Lambda -> Lambda +- 2
        new = lam + (2 if op == "e+" else -2)
        if abs(abs(new) - L) > 1e-9 or L == 0:
            return st, 0.0
        return (new, sig, om), 1.0
    raise ValueError(op)


class _OpBuilder:
    def __init__(self, state: ElectronicState, J: float):
        self.J, self.S, self.L = J, state.S, state.Lambda
        self.basis = basis(state, J)
        self.index = {self._key(b): i for i, b in enumerate(self.basis)}
        self.n = len(self.basis)

    @staticmethod
    def _key(b: BasisState):
        return tuple(round(2 * x) for x in b)

    def mat(self, *ops: str) -> np.ndarray:
        """Matrix of the operator product ops[0] ops[1] ... (rightmost acts first)."""
        M = np.zeros((self.n, self.n))
        for j, b in enumerate(self.basis):
            st, coef = b, 1.0
            for op in reversed(ops):
                st, c = _apply(op, st, self.J, self.S, self.L)
                coef *= c
                if coef == 0.0:
                    break
            if coef == 0.0:
                continue
            i = self.index.get(self._key(st))
            if i is not None:
                M[i, j] += coef
        return M

    def eye(self) -> np.ndarray:
        return np.eye(self.n)


def _anti(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b + b @ a


def build_operators(state: ElectronicState, J: float) -> tuple[_OpBuilder, dict]:
    ob = _OpBuilder(state, J)
    if ob.n == 0:
        return ob, {}
    I = ob.eye()
    S, Jv = state.S, J
    JzSz = ob.mat("Jz", "Sz")
    LzSz = ob.mat("Lz", "Sz")
    JzLz = ob.mat("Jz", "Lz")
    Lz2 = ob.mat("Lz", "Lz")
    Sz2 = ob.mat("Sz", "Sz")
    JS_perp = ob.mat("J+", "S-") + ob.mat("J-", "S+")
    N2 = (Jv * (Jv + 1) + S * (S + 1)) * I + Lz2 - 2 * JzSz - JS_perp \
        - 2 * JzLz + 2 * LzSz
    NS = JzSz + 0.5 * JS_perp - S * (S + 1) * I - LzSz
    SS = (2.0 / 3.0) * (3 * Sz2 - S * (S + 1) * I)
    ops = {"I": I, "N2": N2, "LzSz": LzSz, "NS": NS, "SS": SS}
    if state.Lambda == 1:
        ops["LD_o"] = 0.5 * (ob.mat("S+", "S+", "e-") + ob.mat("S-", "S-", "e+"))
        ops["LD_JS"] = 0.5 * (ob.mat("J+", "S+", "e-") + ob.mat("J-", "S-", "e+"))
        ops["LD_JJ"] = 0.5 * (ob.mat("J+", "J+", "e-") + ob.mat("J-", "J-", "e+"))
    return ob, ops


def hamiltonian(state: ElectronicState, consts: dict, J: float):
    """Return (basis, H) for one J of one vibrational level."""
    ob, o = build_operators(state, J)
    if ob.n == 0:
        return ob.basis, np.zeros((0, 0)), o
    c = consts
    N2 = o["N2"]
    N4 = N2 @ N2
    H = (c["T"] * o["I"] + c["B"] * N2 - c["D"] * N4 + c["H"] * (N4 @ N2)
         + c["A"] * o["LzSz"] + 0.5 * c["A_D"] * _anti(N2, o["LzSz"])
         + c["lambda"] * o["SS"] + 0.5 * c["lambda_D"] * _anti(N2, o["SS"])
         + c["gamma"] * o["NS"] + 0.5 * c["gamma_D"] * _anti(N2, o["NS"]))
    if state.Lambda == 1:
        p_part = -o["LD_JS"] + o["LD_o"]          # coefficient of p
        q_part = o["LD_JJ"] - 2 * o["LD_JS"] + o["LD_o"]  # coefficient of q
        H = H + c["o"] * o["LD_o"] + c["p"] * p_part + c["q"] * q_part
        H = H + 0.5 * c["p_D"] * _anti(N2, p_part) + 0.5 * c["q_D"] * _anti(N2, q_part)
    if not np.allclose(H, H.T, atol=1e-9 * max(1.0, np.abs(H).max())):
        raise RuntimeError("Hamiltonian is not symmetric")
    return ob.basis, H, o


def parity_blocks(state: ElectronicState, J: float, bas: list[BasisState]):
    """Orthonormal sigma_v-adapted vectors: {+1: U_plus, -1: U_minus}."""
    n = len(bas)
    key = {tuple(round(2 * x) for x in b): i for i, b in enumerate(bas)}
    phase = (-1) ** ((round(J - state.S) + state.s_reflection) % 2)
    cols = {1: [], -1: []}
    done = set()
    for i, (lam, sig, om) in enumerate(bas):
        if i in done:
            continue
        k = key[(round(-2 * lam), round(-2 * sig), round(-2 * om))]
        done.update((i, k))
        if k == i:
            v = np.zeros(n); v[i] = 1.0
            cols[phase].append(v)
            continue
        for eps in (1, -1):
            v = np.zeros(n)
            v[i] = 1 / math.sqrt(2)
            v[k] = eps * phase / math.sqrt(2)
            cols[eps].append(v)
    return {p: (np.array(c).T if c else np.zeros((n, 0))) for p, c in cols.items()}


def sigma_v_matrix(state: ElectronicState, J: float, bas: list[BasisState]) -> np.ndarray:
    n = len(bas)
    key = {tuple(round(2 * x) for x in b): i for i, b in enumerate(bas)}
    phase = (-1) ** ((round(J - state.S) + state.s_reflection) % 2)
    P = np.zeros((n, n))
    for i, (lam, sig, om) in enumerate(bas):
        k = key[(round(-2 * lam), round(-2 * sig), round(-2 * om))]
        P[k, i] = phase
    return P


@dataclass
class Level:
    state: str
    v: int
    J: float
    parity: int          # total parity +1/-1
    ef: str              # "e" or "f"
    idx: int             # 1-based energy order within (state, v, J, parity)
    energy: float        # cm^-1
    omega: float         # dominant |Omega|
    N: int | None        # nearest Hund's-case-(b) N from <N^2>
    F: int | None        # F_i label from N (F1: J=N+S, ...)
    vec: np.ndarray      # eigenvector in the signed case (a) basis


def ef_label(J: float, parity: int) -> str:
    ref = (-1) ** (round(J) % 2) if abs(J - round(J)) < 1e-9 else (-1) ** (round(J - 0.5) % 2)
    return "e" if parity == ref else "f"


def solve_J(state: ElectronicState, v: int, consts: dict, J: float):
    """Eigenlevels of one J. Returns (basis, list[Level])."""
    bas, H, ops = hamiltonian(state, consts, J)
    if not bas:
        return bas, []
    blocks = parity_blocks(state, J, bas)
    levels = []
    for p in (1, -1):
        U = blocks[p]
        if U.shape[1] == 0:
            continue
        E, W = np.linalg.eigh(U.T @ H @ U)
        V = U @ W
        for k in range(len(E)):
            vec = V[:, k]
            w = vec ** 2
            oms = np.array([abs(b[2]) for b in bas])
            omega_w = {}
            for om, ww in zip(oms, w):
                omega_w[om] = omega_w.get(om, 0.0) + ww
            omega = max(omega_w, key=omega_w.get)
            n2 = float(vec @ ops["N2"] @ vec)
            N = round((-1 + math.sqrt(1 + 4 * max(n2, 0.0))) / 2)
            F = round(N + state.S - J + 1)
            if not (1 <= F <= round(2 * state.S) + 1):
                F = None
            levels.append(Level(state.name, v, J, p, ef_label(J, p), k + 1,
                                float(E[k]), float(omega), N, F, vec))
    return bas, levels


def J_values(state: ElectronicState, Jmax: float):
    j0 = 0.5 if state.half_integer_J else 0.0
    J = j0
    while J <= Jmax + 1e-9:
        yield J
        J += 1.0


def solve_level(state: ElectronicState, v: int, Jmax: float, consts: dict | None = None):
    """All rotational levels of (state, v) up to Jmax.

    Returns {J: (basis, [Level, ...])}.
    """
    consts = consts if consts is not None else state.constants(v)
    out = {}
    for J in J_values(state, Jmax):
        bas, lv = solve_J(state, v, consts, J)
        if lv:
            out[J] = (bas, lv)
    return out

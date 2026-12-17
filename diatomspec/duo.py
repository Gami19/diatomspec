"""Method A: build a Duo input from spectroscopic constants, run Duo, read its line list.

Duo (Yurchenko et al., https://github.com/ExoMol/Duo) solves the coupled
rovibronic problem variationally from curves. Here the curves are made from
the constants:

* PEC: RKR (or Morse) potential from the equilibrium constants, as a grid,
  shifted so that the v=0 origin matches the effective-Hamiltonian T_0.
* Spin-orbit, spin-spin, spin-rotation and Lambda-doubling (o+p+q, p+2q, q)
  couplings: constants, or low-order polynomials in r fitted so that the
  vibrational expectation values reproduce the per-level constants.
* Transition dipole: constant (1 D) or the ``tdm_poly`` polynomial.

Because Duo works with curves, the effective constants are reproduced only
approximately (centrifugal distortion, for example, comes from the potential
shape). Compare with method B (``spectrum.compute_lines``) to judge this.

Duo's output (.states/.trans in ExoMol format) is converted to the same row
format as method B, so ``add_intensities`` and ``synthesize`` work unchanged.
"""

from __future__ import annotations

import math
import os
import pathlib
import shutil
import subprocess
import tempfile

import numpy as np

from .model import Molecule, ElectronicState
from .spectrum import BandSpec, vac_to_air
from .vibration import make_potential, dvr_states, r_e

COUPLINGS = ("A", "lambda", "gamma", "o", "p", "q")


def find_duo(executable: str | None = None) -> str:
    """Duo executable: argument, $DUO_EXE, or 'duo' on PATH."""
    for cand in (executable, os.environ.get("DUO_EXE"), shutil.which("duo"),
                 shutil.which("duo.exe")):
        if cand and pathlib.Path(cand).is_file():
            return str(pathlib.Path(cand).resolve())
    raise FileNotFoundError(
        "Duo executable not found: pass executable=..., set DUO_EXE, "
        "or put 'duo' on PATH")


# ---------------------------------------------------------------------------
# curves from constants
# ---------------------------------------------------------------------------

class _StateCurves:
    """PEC on a grid plus vibrational functions used to fit coupling curves."""

    def __init__(self, st: ElectronicState, mu: float, vlist: list[int], grid,
                 kind: str):
        self.st = st
        self.vlist = sorted(vlist)
        vmax = max(self.vlist)
        self.pot = make_potential(st, mu, vmax, kind)
        self.re = r_e(st, mu)
        self.U = self.pot(grid)
        E, V = dvr_states(self.pot, mu, grid, vmax + 1)
        self.Evib, self.V = E, V
        # half-width of the classically allowed region of the highest level used
        from .vibration import rkr_turning_points
        try:
            _, _, ri, ro = rkr_turning_points(st, mu, vmax + 1, dv=1.0)
            self.width = float(max(self.re - ri[-1], ro[-1] - self.re))
        except Exception:
            self.width = 0.3
        c0 = st.constants(0)
        # place the potential so that the v=0 vibrational level sits at T_0
        self.Te_eff = c0["T"] - E[0]
        self.grid = grid

    def coupling_poly(self, key: str, max_degree: int = 2) -> list[float]:
        """Coefficients a_k of X(r) = sum a_k (r - r_e)^k with <v|X|v> = X_v."""
        vals = np.array([self.st.constants(v)[key] for v in self.vlist])
        if np.allclose(vals, vals[0]):
            return [float(vals[0])]
        deg = min(max_degree, len(self.vlist) - 1)
        y = self.grid - self.re
        M = np.array([[float(self.V[:, v] ** 2 @ y ** k) for k in range(deg + 1)]
                      for v in self.vlist])
        coef, *_ = np.linalg.lstsq(M, vals, rcond=None)
        return [float(c) for c in coef]


def correction_curve(coef, r, re: float, width: float):
    """Localised correction sum c_k y^k exp(-(y/(1.5 w))^4), y = r - r_e.

    Equal to the plain polynomial inside the region probed by the fitted levels
    and decays smoothly outside, so the walls and the dissociation region are
    left untouched."""
    y = np.asarray(r, dtype=float) - re
    damp = np.exp(-(y / (1.5 * width)) ** 4)
    return sum(c * y ** k for k, c in enumerate(coef)) * damp


def _poly_block(head: str, name: str, lines: list[str], coef: list[float],
                re: float, factor: str | None = None) -> str:
    out = [head, f'name "{name}"'] + lines
    if factor:
        out.append(f"factor {factor}")
    out += ["type polynom", "units angstroms cm-1", "values",
            f"a0  {coef[0]:.12e}", f"re  {re:.10f}"]
    out += [f"a{k}  {c:.12e}" for k, c in enumerate(coef[1:], start=1)]
    out.append("end\n")
    return "\n".join(out)


def build_input(mol: Molecule, spec: BandSpec, *, atoms: list[str], linelist: str,
                npoints: int = 501, extra_v: int | None = None, energy_window: float | None = None,
                freq_window: tuple[float, float] | None = None,
                temperature: float | None = None, coupling_degree: int = 2,
                shifts: dict[str, float] | None = None,
                pec_corr: dict[str, list[float]] | None = None,
                bobrot: dict[str, list[float]] | None = None,
                states_only: bool = False, jmax: float | None = None) -> tuple[str, dict]:
    """pec_corr[name]: additive PEC correction sum c_k (r - r_e)^k (cm^-1, Angstrom).
    bobrot[name]: Duo bob-rot alpha(r) = sum a_k (r - r_e)^k, i.e. the rotational
    kinetic energy is multiplied by (1 + alpha(r))."""
    """Return (Duo input text, info dict)."""
    if mol.reduced_mass is None:
        raise ValueError("reduced mass is required for Duo")
    up, lo = mol.states[spec.upper], mol.states[spec.lower]
    mu = mol.reduced_mass
    vu = list(range(max(spec.v_upper) + 1))
    vl = list(range(max(spec.v_lower) + 1))
    # common grid
    pu = make_potential(up, mu, max(vu), spec.potential)
    pl = make_potential(lo, mu, max(vl), spec.potential)
    rmin = max(0.35, min(pu.r_min, pl.r_min) - 0.35)
    rmax = max(pu.r_max, pl.r_max) + 0.7
    grid = np.linspace(rmin, rmax, npoints)
    curves = {up.name: _StateCurves(up, mu, vu, grid, spec.potential),
              lo.name: _StateCurves(lo, mu, vl, grid, spec.potential)}
    order = [up.name, lo.name]
    idx = {n: i + 1 for i, n in enumerate(order)}
    for n, d in (shifts or {}).items():
        curves[n].Te_eff += d

    half = up.half_integer_J
    jmin = 0.5 if half else 0.0
    jmax = spec.Jmax + 1 if jmax is None else jmax
    def n_extra(st):
        # The contracted basis consists of J=0 vibrational functions. At high J
        # the effective potential moves the levels outward and up by ~B J(J+1),
        # so enough higher functions must be kept: roughly half the rotational
        # energy expressed in vibrational quanta, plus a margin of 3.
        if extra_v is not None:
            return extra_v
        c = st.equilibrium
        we = float(np.atleast_1d(c.get("we", 0.0) or 0.0)[0]) or 1000.0
        Be = st.constants(0)["B"]
        return int(math.ceil(0.5 * Be * jmax * (jmax + 1) / we)) + 3
    vmax_c = [max(vu) + n_extra(up), max(vl) + n_extra(lo)]
    homo = mol.homonuclear
    txt = [f"(diatomspec: method A input for {mol.name})",
           f"atoms {atoms[0]} {atoms[1]}",
           f"molecule {mol.name.split()[0] if mol.name else 'X'}",
           f"nstates {len(order)}",
           f"jrot {jmin:g} - {jmax:g}",
           "grid", f"  npoints {npoints}", f"  range {rmin:.6f}, {rmax:.6f}",
           "  type 0", "end",
           f"symmetry {'C2v(M)' if homo else 'Cs(M)'}",
           "DIAGONALIZER", " SYEV", "end",
           "CONTRACTION", "  vib", f"  vmax {vmax_c[0]} {vmax_c[1]}", "END", ""]
    info = {"order": order, "Te_eff": {}, "couplings": {}}
    for n in order:
        st, cv = mol.states[n], curves[n]
        sym = []
        if homo:
            sym.append(st.gu)
        if st.Lambda == 0:
            sym.append(st.reflection)
        txt.append(f"poten {idx[n]}")
        txt.append(f'name "{st.label}"')
        if sym:
            txt.append(f"symmetry {' '.join(sym)}")
        txt += [f"lambda {st.Lambda}", f"mult {round(2 * st.S) + 1}",
                "type grid", "units angstroms cm-1", "values"]
        # tabulate on a slightly wider, coarser grid than Duo's own grid
        rg = np.linspace(rmin - 0.05, rmax + 0.05, 400)
        corr = (pec_corr or {}).get(n)
        dU = (correction_curve(corr, rg, cv.re, cv.width) if corr and any(corr)
              else np.zeros_like(rg))
        for r, u, d in zip(rg, cv.pot(rg), dU):
            txt.append(f"  {r:.8f}  {u + cv.Te_eff + d:.8f}")
        txt.append("end\n")
        info["Te_eff"][n] = cv.Te_eff
    for n in order:
        st, cv = mol.states[n], curves[n]
        i = idx[n]
        S, L = st.S, st.Lambda
        cp = {k: cv.coupling_poly(k, coupling_degree) for k in COUPLINGS}
        info["couplings"][n] = cp
        if L > 0 and S > 0 and any(cp["A"]):
            # Duo: diagonal SO matrix element <Lambda,Sigma|H|Lambda,Sigma> = A Lambda Sigma
            coef = [c * L * S for c in cp["A"]]
            txt.append(_poly_block(f"spin-orbit {i} {i}", f"<{st.label}|LSZ|{st.label}>",
                                   [f"spin {S:g} {S:g}", f"lambda {L} {L}",
                                    f"sigma {S:g} {S:g}"], coef, cv.re, "1.0"))
        if S >= 1 and any(cp["lambda"]):
            coef = [2.0 / 3.0 * c for c in cp["lambda"]]   # f_SS = 2/3 lambda
            txt.append(_poly_block(f"spin-spin {i} {i}", f"<{st.label}|SS|{st.label}>",
                                   [f"spin {S:g} {S:g}", f"lambda {L} {L}"],
                                   coef, cv.re, "1.0"))
        if S > 0 and any(cp["gamma"]):
            txt.append(_poly_block(f"spin-rot {i} {i}", f"<{st.label}|SR|{st.label}>",
                                   [f"spin {S:g} {S:g}", f"lambda {L} {L}"],
                                   cp["gamma"], cv.re, "1.0"))
        bc = (bobrot or {}).get(n)
        if bc and any(bc):
            txt.append(_poly_block(f"bob-rot {i} {i}", f"<{st.label}|BR|{st.label}>",
                                   [f"spin {S:g} {S:g}", f"lambda {L} {L}"],
                                   list(bc), cv.re, "1.0"))
        if L == 1:
            def comb(a, b, c):
                n_ = max(len(cp["o"]), len(cp["p"]), len(cp["q"]))
                g = lambda k, j: cp[k][j] if j < len(cp[k]) else 0.0
                return [a * g("o", j) + b * g("p", j) + c * g("q", j) for j in range(n_)]
            for key, coef in (("lambda-opq", comb(1, 1, 1)), ("lambda-p2q", comb(0, 1, 2)),
                              ("lambda-q", comb(0, 0, 1))):
                if any(coef):
                    txt.append(_poly_block(f"{key} {i} {i}", f"<{st.label}|{key}|{st.label}>",
                                           [f"spin {S:g} {S:g}", f"lambda {L} {L}"],
                                           coef, cv.re, "1.0"))
    # transition dipole (Lambda_upper, Lambda_lower components)
    rref = 0.5 * (curves[up.name].re + curves[lo.name].re)
    tdm = spec.tdm_poly or [1.0]
    out = [f"dipole {idx[up.name]} {idx[lo.name]}", f'name "<{up.label}|DM|{lo.label}>"',
           f"spin {up.S:g} {lo.S:g}", f"lambda {up.Lambda} {lo.Lambda}",
           "factor 1.0", "type polynom", "units angstroms debye", "values",
           f"a0  {tdm[0]:.12e}", f"re  {rref:.10f}"]
    out += [f"a{k}  {c:.12e}" for k, c in enumerate(tdm[1:], start=1)]
    out.append("end\n")
    txt.append("\n".join(out))
    T0u = up.constants(0)["T"]
    T0l = lo.constants(0)["T"]
    span_u = curves[up.name].Evib[max(vu)] - curves[up.name].Evib[0]
    span_l = curves[lo.name].Evib[max(vl)] - curves[lo.name].Evib[0]
    # Energy windows (relative to Duo's zero = lowest level of both states):
    # only the levels that can belong to the requested v of each state enter
    # the intensity calculation, which keeps the run time low although the
    # contracted basis may contain many more vibrational functions.
    def erot(st):
        c = st.constants(0)
        fs = abs(c.get("A", 0.0)) * st.Lambda * st.S + 4 * abs(c.get("lambda", 0.0))
        return 1.05 * c["B"] * jmax * (jmax + 1) + fs + 2000.0
    e0 = min(T0u, T0l)
    lo_win = (T0l - e0 - 2000.0, T0l - e0 + span_l + erot(lo))
    up_win = (T0u - e0 - 2000.0, T0u - e0 + span_u + erot(up))
    if energy_window:
        lo_win = up_win = (-0.001, energy_window)
    lo_win = (max(-0.001, lo_win[0]), lo_win[1])
    up_win = (max(-0.001, up_win[0]), up_win[1])
    ewin = max(lo_win[1], up_win[1])
    fw = freq_window or (0.0, ewin)
    if temperature is None:
        # Duo's temperature only enters its intensity threshold (intensities are
        # rebuilt here from the Einstein A). Choose it so that exp(-E''/kT) stays
        # above ~exp(-15) over the whole energy window and no line is dropped.
        temperature = max(3000.0, ewin / (0.6950348 * 15.0))
    txt += ["INTENSITY", "  absorption", "  thresh_intens 1e-60", "  thresh_line 1e-60",
            "  thresh_einstein 1e-60",
            f"  temperature {temperature:g}", f"  linelist {linelist}"]
    if states_only:
        txt.append("  states-only")
    txt += [
            f"  J, {jmin:g}, {jmax:g}", f"  freq-window {fw[0]:g}, {fw[1]:g}",
            f"  energy low {lo_win[0]:g}, {lo_win[1]:g}, upper {up_win[0]:g}, {up_win[1]:g}",
            "END", ""]
    return "\n".join(txt), info


# ---------------------------------------------------------------------------
# running and reading
# ---------------------------------------------------------------------------

def run_duo(input_text: str, executable: str | None = None, workdir: str | None = None,
            timeout: float = 3600, keep: bool = False):
    """Run Duo; return (workdir, stdout text). Raises on failure."""
    exe = find_duo(executable)
    wd = pathlib.Path(workdir or tempfile.mkdtemp(prefix="diatomspec_duo_"))
    wd.mkdir(parents=True, exist_ok=True)
    (wd / "duo.inp").write_text(input_text, encoding="utf-8")
    with open(wd / "duo.inp", "rb") as fin, open(wd / "duo.out", "wb") as fout:
        p = subprocess.run([exe], stdin=fin, stdout=fout, stderr=subprocess.STDOUT,
                           cwd=wd, timeout=timeout,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    out = (wd / "duo.out").read_text(encoding="utf-8", errors="replace")
    if p.returncode != 0 or "error" in out[-3000:].lower() and "End of duo" not in out:
        tail = "\n".join(out.splitlines()[-30:])
        raise RuntimeError(f"Duo failed (exit {p.returncode}) in {wd}:\n{tail}")
    return wd, out


def read_states(path) -> dict[int, dict]:
    """ExoMol .states written by Duo.

    Columns: i E g J [unc] +/- e/f State v Lambda Sigma Omega (Duo adds more).
    """
    states = {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            t = line.split()
            if len(t) < 11:
                continue
            k = 4
            try:
                float(t[4])
                k = 5            # uncertainty column present
            except ValueError:
                pass
            states[int(t[0])] = dict(E=float(t[1]), g=float(t[2]), J=float(t[3]),
                                     parity=t[k], ef=t[k + 1], state=t[k + 2],
                                     v=int(t[k + 3]), Lambda=int(t[k + 4]),
                                     Sigma=float(t[k + 5]), Omega=float(t[k + 6]))
    return states


def read_trans(path):
    data = np.loadtxt(path, usecols=(0, 1, 2), ndmin=2)
    return data[:, 0].astype(int), data[:, 1].astype(int), data[:, 2]


def reassign_vibration(mol: Molecule, states: dict, name: str, vmax: int) -> int:
    """Relabel v (and |Omega|, e/f) of Duo levels of one electronic state.

    Duo labels v by the largest contribution of its contracted vibrational
    basis, which becomes unreliable at high J and v (fine-structure components
    are given to a neighbouring v). Within each (J, parity) block the levels are
    instead matched by energy rank to the method-B levels of v = 0..vmax+1.
    Levels beyond that range get v = -1. Returns the number of changed labels.
    """
    from .hamiltonian import solve_J
    st = mol.states[name]
    groups: dict = {}
    for i, s in states.items():
        if s["state"] == st.label:
            groups.setdefault((s["J"], s["parity"]), []).append(i)
    vlist = []
    for v in range(vmax + 2):
        try:
            vlist.append((v, st.constants(v)))
        except Exception:
            break
    changed = 0
    for (J, par), ids in groups.items():
        p = 1 if par == "+" else -1
        ref = []
        for v, c in vlist:
            _, lv = solve_J(st, v, c, J)
            ref += [(l.energy, v, l) for l in lv if l.parity == p]
        ref.sort(key=lambda t: t[0])
        ids.sort(key=lambda i: states[i]["E"])
        for k, i in enumerate(ids):
            s = states[i]
            if k < len(ref):
                _, v, l = ref[k]
                new = dict(v=v, Omega=float(l.omega), ef=l.ef, F=l.F, N=l.N, idx=l.idx)
            else:
                new = dict(v=-1)
            if new["v"] != s["v"]:
                changed += 1
            s.update(new)
    return changed


def lines_from_duo(mol: Molecule, spec: BandSpec, wd, linelist: str,
                   info: dict) -> list[dict]:
    """Convert Duo .states/.trans into method-B style rows.

    Line strength: S ~ A (2J'+1) / nu^3 (stored in S_rot, with R2 = 1), so that
    add_intensities gives I ~ nu^4 S exp(...) exactly as for method B.
    """
    wd = pathlib.Path(wd)
    st = read_states(wd / f"{linelist}.states")
    up, lo = mol.states[spec.upper], mol.states[spec.lower]
    lab = {up.label: up, lo.label: lo}
    info["relabelled"] = {up.name: reassign_vibration(mol, st, up.name, max(spec.v_upper)),
                          lo.name: reassign_vibration(mol, st, lo.name, max(spec.v_lower))}

    def resolve(name):
        for k, s in lab.items():
            if name.strip('"') in (k, k.replace(" ", "")) or k.startswith(name.strip('"')):
                return s
        return None

    # E in .states is relative to the Duo ZPE; restore absolute scale via the
    # lowest level of the lower state's v=0 (method B: its T_0 plus rotation).
    emin = {}
    for s in st.values():
        k = (s["state"], s["v"])
        emin[k] = min(emin.get(k, math.inf), s["E"])
    fu, fi, A = read_trans(wd / f"{linelist}.trans")
    rows = []
    vset_u, vset_l = set(spec.v_upper), set(spec.v_lower)
    for a, b, Aein in zip(fu, fi, A):
        s1, s2 = st[a], st[b]
        if s1["E"] < s2["E"]:
            s1, s2 = s2, s1
        e1, e2 = resolve(s1["state"]), resolve(s2["state"])
        if e1 is not up or e2 is not lo:
            continue
        if s1["v"] not in vset_u or s2["v"] not in vset_l:
            continue
        if s1["J"] > spec.Jmax:
            continue
        nu = s1["E"] - s2["E"]
        if nu <= 0:
            continue
        pu = 1 if s1["parity"] == "+" else -1
        pl = 1 if s2["parity"] == "+" else -1
        dJ = round(s1["J"] - s2["J"])
        lam = 1e7 / nu
        Srel = Aein * (2 * s1["J"] + 1) / nu ** 3
        rows.append(dict(
            upper=up.name, v_u=s1["v"], J_u=s1["J"], p_u=s1["parity"], ef_u=s1["ef"],
            F_u=s1.get("F"), idx_u=s1.get("idx"), Omega_u=abs(s1["Omega"]), N_u=s1.get("N"),
            E_u=s1["E"], E_u_rot=s1["E"] - emin[(s1["state"], s1["v"])],
            lower=lo.name, v_l=s2["v"], J_l=s2["J"], p_l=s2["parity"], ef_l=s2["ef"],
            F_l=s2.get("F"), idx_l=s2.get("idx"), Omega_l=abs(s2["Omega"]), N_l=s2.get("N"),
            E_l=s2["E"],
            branch={-1: "P", 0: "Q", 1: "R"}[dJ], label={-1: "P", 0: "Q", 1: "R"}[dJ],
            wavenumber=nu, lambda_vac_nm=lam, lambda_air_nm=float(vac_to_air(lam)),
            S_rot=Srel, fcf=math.nan, R2=1.0, A_einstein=float(Aein),
            g_ns_u=mol.nuclear_weight(up, pu), g_ns_l=mol.nuclear_weight(lo, pl),
        ))
    return rows


def _lowest_levels_B(mol: Molecule, names) -> dict[str, float]:
    """Lowest v=0 level of each state from the effective Hamiltonian (method B)."""
    from .hamiltonian import solve_level
    out = {}
    for n in names:
        st = mol.states[n]
        lv = solve_level(st, 0, st.Lambda + st.S + 2)
        out[n] = min(l.energy for _, ls in lv.values() for l in ls)
    return out


def _lowest_levels_duo(mol: Molecule, wd, linelist: str, names) -> dict[str, float]:
    st = read_states(pathlib.Path(wd) / f"{linelist}.states")
    out = {}
    for n in names:
        lab = mol.states[n].label
        es = [s["E"] for s in st.values() if s["state"] == lab and s["v"] == 0]
        if not es:
            raise RuntimeError(f"Duo produced no v=0 levels for {lab}")
        out[n] = min(es)
    return out


def compute_lines_duo(mol: Molecule, spec: BandSpec, *, atoms: list[str],
                      executable: str | None = None, workdir: str | None = None,
                      npoints: int = 501, coupling_degree: int = 2,
                      calibrate: bool = True, refine_curves: bool = False,
                      refine_options: dict | None = None,
                      report: dict | None = None) -> list[dict]:
    """Method A counterpart of spectrum.compute_lines.

    calibrate: Duo's zero-point energy on its own grid differs slightly
    (~0.1-2 cm^-1) from the DVR used to place the potentials. A first run is
    used to measure this and the upper potential is shifted so that the
    lowest v=0 levels of both states are spaced as in method B.
    refine_curves: instead, fit PEC and bob-rot corrections (see ``refine``) so
    that Duo reproduces the method-B levels of all requested v and J.
    report: if a dict is given, refinement results are stored in it.
    """
    name = "duo_linelist"
    if refine_curves:
        res = refine(mol, spec, atoms=atoms, executable=executable,
                     workdir=(str(pathlib.Path(workdir) / "refine") if workdir else None),
                     npoints=npoints, coupling_degree=coupling_degree,
                     **(refine_options or {}))
        if report is not None:
            report.update(res)
        text, info = build_input(mol, spec, atoms=atoms, linelist=name, npoints=npoints,
                                 coupling_degree=coupling_degree,
                                 pec_corr=res["pec_corr"], bobrot=res["bobrot"])
        wd, _ = run_duo(text, executable, workdir)
        return lines_from_duo(mol, spec, wd, name, info)
    text, info = build_input(mol, spec, atoms=atoms, linelist=name, npoints=npoints,
                             coupling_degree=coupling_degree)
    wd, _ = run_duo(text, executable, workdir)
    if calibrate:
        names = [spec.upper, spec.lower]
        b = _lowest_levels_B(mol, names)
        d = _lowest_levels_duo(mol, wd, name, names)
        delta = (b[spec.upper] - b[spec.lower]) - (d[spec.upper] - d[spec.lower])
        info["calibration_shift"] = delta
        if abs(delta) > 1e-4:
            text, info2 = build_input(mol, spec, atoms=atoms, linelist=name,
                                      npoints=npoints, coupling_degree=coupling_degree,
                                      shifts={spec.upper: delta})
            info2["calibration_shift"] = delta
            info = info2
            wd, _ = run_duo(text, executable, wd)
    return lines_from_duo(mol, spec, wd, name, info)


# ---------------------------------------------------------------------------
# refinement: correct the Duo curves so that Duo reproduces method-B term values
# ---------------------------------------------------------------------------

def _target_levels(mol: Molecule, name: str, vlist, jlist) -> dict:
    """Method-B energies grouped by (v, J, parity), sorted."""
    from .hamiltonian import solve_J
    st = mol.states[name]
    out = {}
    for v in vlist:
        c = st.constants(v)
        for J in jlist:
            _, lv = solve_J(st, v, c, J)
            for p in (1, -1):
                e = sorted(l.energy for l in lv if l.parity == p)
                if e:
                    out[(v, J, "+" if p > 0 else "-")] = e
    return out


def _duo_levels(path, label: str) -> dict:
    out = {}
    for s in read_states(path).values():
        if s["state"] == label:
            out.setdefault((s["v"], s["J"], s["parity"]), []).append(s["E"])
    return {k: sorted(v) for k, v in out.items()}


def refine(mol: Molecule, spec: BandSpec, *, atoms: list[str], executable: str | None = None,
           workdir: str | None = None, npoints: int = 501, coupling_degree: int = 2,
           pec_degree: int = 3, bob_degree: int = 1, j_step: float = 5.0,
           iterations: int = 6, verbose: bool = False) -> dict:
    """Fit additive PEC corrections and bob-rot curves so that Duo's levels match
    the effective-Hamiltonian (method B) levels of the requested v and J.

    Levenberg-Marquardt with a Jacobian from Duo finite differences.
    Data: all fine-structure components for J = Jmin, Jmin+j_step, ... <= Jmax,
    for every v in spec.v_upper / spec.v_lower. The lowest lower-state level is
    the common energy reference, so the lower state has no constant term.

    Returns dict(pec_corr, bobrot, rms_initial, rms_final, history, n_data).
    """
    up, lo = mol.states[spec.upper], mol.states[spec.lower]
    jmin = 0.5 if up.half_integer_J else 0.0
    jlist = [jmin + k * j_step for k in range(int((spec.Jmax - jmin) // j_step) + 1)]
    jlist = sorted(set(jlist + [jmin + 1, jmin + 2]))
    jfit_max = max(jlist)
    targets = {up.name: _target_levels(mol, up.name, spec.v_upper, jlist),
               lo.name: _target_levels(mol, lo.name, spec.v_lower, jlist)}
    ref_key = min(targets[lo.name], key=lambda k: targets[lo.name][k][0])
    e_ref_B = targets[lo.name][ref_key][0]
    wd = pathlib.Path(workdir or tempfile.mkdtemp(prefix="diatomspec_refine_"))

    # parameter vector layout
    layout = []          # (state, kind, k)
    for n in (up.name, lo.name):
        k0 = 0 if n == up.name else 1
        layout += [(n, "pec", k) for k in range(k0, pec_degree + 1)]
        layout += [(n, "bob", k) for k in range(bob_degree + 1)]
    steps = np.array([(1.0 if kind == "pec" else 1e-5) / 0.1 ** k for _, kind, k in layout])

    def unpack(x):
        pec = {up.name: [0.0] * (pec_degree + 1), lo.name: [0.0] * (pec_degree + 1)}
        bob = {up.name: [0.0] * (bob_degree + 1), lo.name: [0.0] * (bob_degree + 1)}
        for (n, kind, k), val in zip(layout, x):
            (pec if kind == "pec" else bob)[n][k] = float(val)
        return pec, bob

    labels: list = []

    def residuals(x, tag):
        pec, bob = unpack(x)
        text, _ = build_input(mol, spec, atoms=atoms, linelist="ref", npoints=npoints,
                              coupling_degree=coupling_degree, pec_corr=pec, bobrot=bob,
                              states_only=True, jmax=jfit_max)
        d = wd / tag
        run_duo(text, executable, d)
        res = []
        labels.clear()
        dl = {n: _duo_levels(d / "ref.states", mol.states[n].label) for n in targets}
        if ref_key not in dl[lo.name]:
            raise RuntimeError("Duo did not return the reference level")
        e_ref_D = dl[lo.name][ref_key][0]
        for n in (up.name, lo.name):
            for key, eb in sorted(targets[n].items()):
                ed = dl[n].get(key)
                if ed is None or len(ed) < len(eb):
                    raise RuntimeError(f"Duo levels missing for {n} {key}")
                res += [(a - e_ref_D) - (b - e_ref_B) for a, b in zip(ed, eb)]
                labels.extend((n,) + key + (i,) for i in range(len(eb)))
        return np.array(res)

    x = np.zeros(len(layout))
    r = residuals(x, "it0")
    hist = [float(np.sqrt(np.mean(r ** 2)))]
    if verbose:
        print(f"initial rms {hist[-1]:.4f} cm-1 ({len(r)} levels, {len(x)} parameters)")
    errors = []
    for it in range(1, iterations + 1):
        # Jacobian by forward differences (re-evaluated every iteration)
        Jm = np.empty((len(r), len(x)))
        for i in range(len(x)):
            xp = x.copy(); xp[i] += steps[i]
            Jm[:, i] = (residuals(xp, f"jac{i}") - r) / steps[i]
        scale = np.linalg.norm(Jm, axis=0)
        scale[scale == 0] = 1.0
        A = Jm / scale
        AtA, Atr = A.T @ A, A.T @ r
        accepted = False
        for mu in (1e-6, 1e-4, 1e-2, 1e-1, 1.0):     # Levenberg-Marquardt damping
            dx = -np.linalg.solve(AtA + mu * np.eye(len(x)), Atr) / scale
            try:
                r_new = residuals(x + dx, f"it{it}")
            except RuntimeError as exc:
                errors.append(str(exc).splitlines()[0])
                continue
            rms = float(np.sqrt(np.mean(r_new ** 2)))
            if verbose:
                print(f"iteration {it} (mu {mu:g}): rms {rms:.4f} cm-1")
            if rms < hist[-1]:
                accepted = True
                break
        if not accepted:
            break
        x, r = x + dx, r_new
        hist.append(rms)
        if hist[-2] - hist[-1] < 2e-3:
            break
    if verbose and errors:
        print("rejected steps:", errors[:3])
    r = residuals(x, "final")
    pec, bob = unpack(x)
    return dict(pec_corr=pec, bobrot=bob, rms_initial=hist[0], rms_final=hist[-1],
                history=hist, n_data=len(r), n_param=len(x),
                residuals=list(zip(labels, r.tolist())))

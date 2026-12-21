"""Atomic emission lines (NIST Atomic Spectra Database) as line rows of diatomspec.

An atomic "system" is a TOML file in data/systems with an [atom] table:

    [atom]
    species = "Ar I"
    lines = "Ar_I.csv"          # in data/atoms (or a path)
    intensity = "boltzmann"     # or "nist"

A card of the user carries its lines itself (lines = [{...}], see diatomspec.cards).

The rows have the fields of the molecular line rows, so that the spectrum, the line
table and the fit treat them alike:

    boltzmann:  I ~ g_k A_ki nu exp(-E_k / k T_exc)   (energy units; photons: no nu)
                with T_exc = T_rot: E_u_rot = E_k - min(E_k), g_ns_u = g_k,
                S_rot = A_ki / nu^3 (x a constant), one vibrational level.
    nist:       the relative intensities of NIST ASD (which depend on the light source
                they were measured with); temperature has no effect.

    >>> from diatomspec import systems
    >>> res = systems.simulate("Ar_I", T_rot=8000, fwhm=0.2, range=(690, 860))
"""
from __future__ import annotations

import csv
import math
import pathlib
from fractions import Fraction
from types import SimpleNamespace

from .spectrum import air_to_vac, vac_to_air

DATA = pathlib.Path(__file__).resolve().parent / "data" / "atoms"
INTENSITY = {"boltzmann": "励起温度（ボルツマン分布）", "nist": "NIST の相対強度"}


def is_atom(cfg) -> bool:
    return isinstance(cfg, dict) and "atom" in cfg


def _float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _j(s):
    try:
        return float(Fraction(str(s).strip()))
    except (ValueError, ZeroDivisionError):
        return math.nan


def read_lines(path) -> list[dict]:
    """Lines of a CSV written by tools/build_atoms.py."""
    p = pathlib.Path(path)
    if not p.is_absolute() and not p.exists():
        p = DATA / p
    out = []
    with open(p, encoding="utf-8") as fh:
        rd = csv.reader(fh)
        head = None
        for r in rd:
            if not r or r[0].lstrip().startswith("#"):
                continue
            if head is None:
                head = r
                continue
            d = dict(zip(head, r))
            for k in ("lambda_air_nm", "Aki", "Ei", "Ek", "g_i", "g_k", "intens"):
                d[k] = _float(d.get(k))
            out.append(d)
    return out


def card_lines(atom: dict) -> list[dict]:
    """Lines written in the card itself, with the fields of read_lines()."""
    f = 8065.543937 if atom.get("energy_unit", "cm-1") == "eV" else 1.0
    vacuum = atom.get("wavelength", "air") == "vacuum"
    out = []
    for q in atom["lines"]:
        w = _float(q.get("wavelength"))
        d = dict(lambda_air_nm=w, Aki=_float(q.get("Aki")), g_i=None, g_k=_float(q.get("g_k")),
                 intens=_float(q.get("intens")), label=str(q.get("label", "")))
        for k in ("Ei", "Ek"):
            e = _float(q.get(k))
            d[k] = None if e is None else e * f
        if vacuum and w:
            d.update(lambda_vac_nm=w, lambda_air_nm=float(vac_to_air(w)))
        out.append(d)
    return out


def _term(conf, term, J):
    conf = (conf or "").split(".")[-1]
    return " ".join(x for x in (conf, term, f"J={J}" if J else "") if x)


def transition(d) -> str:
    """'4p 2[5/2] J=3 → 4s 2[3/2]* J=2' from the level columns of a line."""
    up = _term(d.get("conf_k"), d.get("term_k"), d.get("J_k"))
    lo = _term(d.get("conf_i"), d.get("term_i"), d.get("J_i"))
    return f"{up} → {lo}" if up or lo else ""


def atom_rows(cfg) -> list[dict]:
    """Line rows of an atomic system (see the module docstring)."""
    a = cfg["atom"]
    sp = a.get("species", cfg.get("molecule", {}).get("name", "atom"))
    mode = a.get("intensity", "boltzmann")
    if mode not in INTENSITY:
        raise ValueError(f"[atom] intensity は {' / '.join(INTENSITY)} のどれかです（{mode!r}）")
    lines = card_lines(a) if isinstance(a["lines"], list) else read_lines(a["lines"])
    rows = []
    for d in lines:
        lam = d["lambda_air_nm"]
        if lam is None:
            continue
        lam_vac = d.get("lambda_vac_nm") or float(air_to_vac(lam))
        nu = 1e7 / lam_vac
        if mode == "boltzmann":
            if not d["Aki"] or d["Ek"] is None or not d["g_k"]:
                continue
            strength, g_u, E_u = d["Aki"] / nu ** 3, d["g_k"], d["Ek"]
        else:
            if not d["intens"] or d["intens"] <= 0:
                continue
            strength, g_u, E_u = d["intens"] / nu ** 4, 1.0, 0.0
        rows.append(dict(
            upper=sp, v_u=0, J_u=_j(d.get("J_k")), E_u=E_u, E_u_rot=E_u,
            lower=sp, v_l=0, J_l=_j(d.get("J_i")), E_l=d["Ei"] if d["Ei"] is not None else 0.0,
            p_u="", p_l="", ef_u="", ef_l="", F_u=0, F_l=0, idx_u=0, idx_l=0,
            Omega_u=0.0, Omega_l=0.0, N_u=math.nan, N_l=math.nan,
            branch="", band=sp, kind="atom",
            label=d.get("label") or transition(d),
            wavenumber=nu, lambda_vac_nm=lam_vac, lambda_air_nm=lam,
            S_rot=strength, fcf=math.nan, R2=1.0, g_ns_u=g_u, g_ns_l=d["g_i"] or 1.0,
            A=d["Aki"], acc=d.get("acc", ""), nist_intensity=d["intens"],
        ))
    if rows:                         # energies from the lowest upper level (no underflow)
        e0 = min(r["E_u_rot"] for r in rows)
        s0 = max(r["S_rot"] for r in rows)
        for r in rows:
            r["E_u_rot"] -= e0
            r["S_rot"] /= s0
    return rows


def molecule_stub(cfg):
    """What compute_rows returns in place of a Molecule for an atom."""
    sp = cfg["atom"].get("species", cfg.get("molecule", {}).get("name", "atom"))
    return SimpleNamespace(name=sp, states={}, kind="atom")

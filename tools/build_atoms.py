"""Atomic line lists from the NIST Atomic Spectra Database (ASD) for diatomspec.

    python tools/build_atoms.py fetch RAW_DIR          # query NIST ASD (one request per species)
    python tools/build_atoms.py build RAW_DIR          # -> diatomspec/data/atoms/*.csv and
                                                       #    diatomspec/data/systems/<key>.toml

Source: A. Kramida, Yu. Ralchenko, J. Reader and NIST ASD Team, NIST Atomic Spectra
Database, https://physics.nist.gov/asd (lines, 200-1100 nm, air wavelengths above 200 nm).
NIST data are a work of the U.S. Government; cite the database when you use them.
"""
from __future__ import annotations

import csv
import pathlib
import re
import sys
import time
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
ATOMS = ROOT / "diatomspec" / "data" / "atoms"
SYSTEMS = ROOT / "diatomspec" / "data" / "systems"

# species, Japanese name
SPECIES = [
    ("H I", "水素原子"), ("He I", "ヘリウム原子"), ("Ne I", "ネオン原子"),
    ("Ar I", "アルゴン原子"), ("Ar II", "アルゴン1価イオン"), ("Kr I", "クリプトン原子"),
    ("Xe I", "キセノン原子"), ("N I", "窒素原子"), ("N II", "窒素1価イオン"),
    ("O I", "酸素原子"), ("O II", "酸素1価イオン"), ("C I", "炭素原子"),
    ("C II", "炭素1価イオン"), ("Hg I", "水銀原子"), ("Na I", "ナトリウム原子"),
    ("Cu I", "銅原子"), ("Fe I", "鉄原子"), ("W I", "タングステン原子"),
]
LO, HI = 200.0, 1100.0

QUERY = dict(limits_type=0, low_w=LO, upp_w=HI, unit=1, submit="Retrieve Data", de=0,
             I_scale_type=1, format=3, line_out=0, remove_js="on", no_spaces="on", en_unit=0,
             output=0, bibrefs=1, page_size=15, show_obs_wl=1, show_calc_wl=1, unc_out=1,
             order_out=0, max_low_enrg="", show_av=2, max_upp_enrg="", tsb_value=0, min_str="",
             A_out=0, intens_out="on", max_str="", allowed_out=1, forbid_out=1, min_accur="",
             min_intens="", conf_out="on", term_out="on", enrg_out="on", J_out="on", g_out="on")


def key_of(sp):
    return sp.replace(" ", "_")


def fetch(raw):
    raw = pathlib.Path(raw)
    raw.mkdir(parents=True, exist_ok=True)
    for sp, _ in SPECIES:
        q = urllib.parse.urlencode(dict(spectra=sp, **QUERY))
        req = urllib.request.Request("https://physics.nist.gov/cgi-bin/ASD/lines1.pl?" + q,
                                     headers={"User-Agent": "diatomspec-data-builder"})
        with urllib.request.urlopen(req, timeout=120) as r:
            (raw / f"raw_{key_of(sp)}.tsv").write_bytes(r.read())
        print(sp)
        time.sleep(2)


def num(s):
    """Leading number of a NIST field ('1000h', '[12345.6]', '4.45e+07'), or None."""
    m = re.search(r"[-+]?\d+(\.\d*)?([eE][-+]?\d+)?", (s or "").replace('"', "").replace("=", ""))
    return float(m.group(0)) if m else None


def clean(s):
    return (s or "").replace('"', "").replace("=", "").strip()


def read_raw(path):
    text = pathlib.Path(path).read_text(encoding="utf-8", errors="replace")
    if text.lstrip().startswith("<"):
        raise ValueError(f"{path}: NIST returned an HTML page (error), not a line list")
    rows = list(csv.reader(text.splitlines(), delimiter="\t"))
    head = [h.strip() for h in rows[0]]
    col = {h: i for i, h in enumerate(head)}
    out = []
    for r in rows[1:]:
        g = lambda name: r[col[name]] if name in col and col[name] < len(r) else ""
        lam = num(g("obs_wl_air(nm)")) or num(g("ritz_wl_air(nm)"))
        if lam is None or not LO <= lam <= HI:
            continue
        out.append(dict(
            lambda_air_nm=lam, intens=num(g("intens")), intens_text=clean(g("intens")),
            Aki=num(g("Aki(s^-1)")), acc=clean(g("Acc")),
            Ei=num(g("Ei(cm-1)")), Ek=num(g("Ek(cm-1)")),
            g_i=num(g("g_i")), g_k=num(g("g_k")), J_i=clean(g("J_i")), J_k=clean(g("J_k")),
            conf_i=clean(g("conf_i")), term_i=clean(g("term_i")),
            conf_k=clean(g("conf_k")), term_k=clean(g("term_k")), type=clean(g("Type"))))
    return out


FIELDS = ["lambda_air_nm", "Aki", "acc", "Ei", "Ek", "g_i", "g_k", "J_i", "J_k", "conf_i",
          "term_i", "conf_k", "term_k", "intens", "intens_text", "type"]


def build(raw):
    raw = pathlib.Path(raw)
    ATOMS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d")
    for sp, ja in SPECIES:
        k = key_of(sp)
        lines = read_raw(raw / f"raw_{k}.tsv")
        lines.sort(key=lambda d: d["lambda_air_nm"])
        with open(ATOMS / f"{k}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow([f"# {sp} lines {LO:g}-{HI:g} nm (air), NIST Atomic Spectra Database "
                        f"(https://physics.nist.gov/asd), retrieved {stamp}"])
            w.writerow(FIELDS)
            for d in lines:
                w.writerow(["" if d[f] is None else (f"{d[f]:.6g}" if isinstance(d[f], float) else d[f])
                            for f in FIELDS])
        usable = [d for d in lines if d["Aki"] and d["Ek"] is not None and d["g_k"]]
        lo = min((d["lambda_air_nm"] for d in usable), default=LO)
        hi = max((d["lambda_air_nm"] for d in usable), default=HI)
        name = f"{sp}（{ja}）"
        toml = f'''# {name}: atomic emission lines
#
# Source: NIST Atomic Spectra Database (A. Kramida, Yu. Ralchenko, J. Reader and NIST ASD
# Team), https://physics.nist.gov/asd, lines {LO:g}-{HI:g} nm, retrieved {stamp}
# (tools/build_atoms.py).  {len(lines)} lines, {len(usable)} with A_ki, E_k and g_k.
#
# Intensity: "boltzmann" -> I ~ g_k A_ki nu exp(-E_k / k T_exc) (energy units; photons:
# without nu), T_exc = T_rot of the simulation; "nist" -> the relative intensities of
# NIST ASD, which depend on the light source they were measured with.

[system]
key = "{k}"
name = "{name}"
kind = "atom"
validation = "NIST ASD の線（{len(usable)} 本に A 係数）．強度は励起温度のボルツマン分布か，NIST の相対強度"

[molecule]
name = "{sp}"

[atom]
species = "{sp}"
lines = "{k}.csv"
intensity = "boltzmann"

[simulation]
mode = "emission"
T_rot = 10000.0
T_vib = 10000.0

[[simulation.transitions]]
upper = "{sp}"
lower = "{sp}"
v_upper = [0]
v_lower = [0]

[simulation.spectrum]
axis = "wavelength_air"
range = [{lo:.1f}, {hi:.1f}]
fwhm = 0.1
profile = "gaussian"
'''
        (SYSTEMS / f"{k}.toml").write_text(toml, encoding="utf-8")
        print(f"{k}: {len(lines)} lines, {len(usable)} usable")


if __name__ == "__main__":
    {"fetch": fetch, "build": build}[sys.argv[1]](sys.argv[2])

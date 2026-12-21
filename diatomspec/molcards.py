"""Molecular cards: from the fields of a form to an input configuration and back, checks
of the constants, and the comparison with measured band heads.

A form is a plain dict (see EMPTY).  It covers one transition between two states, which is
what all built-in systems have; form_of() refuses anything else.

    >>> from diatomspec import molcards, systems
    >>> form = molcards.form_of(systems.load_system("CO_Angstrom"))
    >>> cfg = molcards.build(form)
    >>> errors, warnings = molcards.check(cfg)
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .model import EQ_KEYS, LEVEL_KEYS, molecule_from_dict
from .transitions import allowed_electronic
from .vibration import r_e

# isotope: (mass in u, nuclear spin); masses of the atomic mass evaluation (NIST tables)
ISOTOPES = {
    "1H": (1.00782503223, 0.5), "2H": (2.01410177812, 1.0), "4He": (4.00260325413, 0.0),
    "7Li": (7.0160034366, 1.5), "9Be": (9.012183065, 1.5), "10B": (10.01293695, 3.0),
    "11B": (11.00930536, 1.5), "12C": (12.0, 0.0), "13C": (13.00335483507, 0.5),
    "14N": (14.00307400443, 1.0), "15N": (15.00010889888, 0.5), "16O": (15.99491461957, 0.0),
    "18O": (17.99915961286, 0.0), "19F": (18.99840316273, 0.5), "23Na": (22.989769282, 1.5),
    "24Mg": (23.985041697, 0.0), "27Al": (26.98153853, 2.5), "28Si": (27.97692653465, 0.0),
    "31P": (30.97376199842, 0.5), "32S": (31.9720711744, 0.0), "35Cl": (34.968852682, 1.5),
    "37Cl": (36.965902602, 1.5), "40Ar": (39.9623831237, 0.0), "39K": (38.9637064864, 1.5),
    "40Ca": (39.962590863, 0.0), "48Ti": (47.94794198, 0.0), "52Cr": (51.94050623, 0.0),
    "55Mn": (54.93804391, 2.5), "56Fe": (55.93493633, 0.0), "63Cu": (62.92959772, 1.5),
    "65Cu": (64.9277897, 1.5), "79Br": (78.9183376, 1.5), "81Br": (80.9162897, 1.5),
    "127I": (126.9044719, 2.5),
}
KINDS = [("Σ⁺", 0, "+"), ("Σ⁻", 0, "-"), ("Π", 1, "+"), ("Δ", 2, "+"), ("Φ", 3, "+")]
ASCII = {"Σ⁺": "Sigma+", "Σ⁻": "Sigma-", "Π": "Pi", "Δ": "Delta", "Φ": "Phi"}
PLACES = {"Te": "表の T_e の値を使う",
          "zero-line": "ν₀₀ から決める（零線の間隔．一重項の表に多い）",
          "hill-van-vleck": "ν₀₀ から決める（Hill–Van Vleck の零点．多重項の表に多い）"}
HEAD_LEVEL = 0.1             # lines weaker than this share of the band do not make a head
RATIO_D = (0.6, 1.6)          # De / Kratzer value; built-in states: 0.8 - 1.1 (NO X: 1.9)
RATIO_ALPHA = (0.4, 2.6)     # alpha_e / Pekeris value; built-in states: 0.65 - 2.2
EMPTY_STATE = dict(name="", Lambda=0, reflection="+", S=0.0, gu=None, equilibrium={}, levels={})
EMPTY = dict(
    name="", molecule="", source="", note="", masses=[None, None], homonuclear=False,
    nuclear_spin=0.0, upper=dict(EMPTY_STATE, name="A"), lower=dict(EMPTY_STATE, name="X"),
    place="Te", nu00=None, v_upper=[0, 1, 2], v_lower=[0, 1, 2, 3], Jmax=80, potential="rkr",
    tdm_poly=None, T_rot=1000.0, T_vib=3000.0, fwhm=0.1, range=None, heads=[])
_TRANSITION = {"upper", "lower", "v_upper", "v_lower", "Jmax", "potential", "tdm_poly"}


def empty() -> dict:
    return copy.deepcopy(EMPTY)


def label(state: dict) -> str:
    """'A3Pi_u' of a state of a form."""
    kind = next((ASCII[t] for t, L, r in KINDS if L == state["Lambda"]
                 and (L or r == state["reflection"])), f"Lambda={state['Lambda']}")
    return f"{state['name']}{round(2 * state['S']) + 1}{kind}" \
           + (f"_{state['gu']}" if state["gu"] else "")


# ---------------------------------------------------------------- form <-> configuration
def form_of(cfg: dict) -> dict:
    """The form of a configuration; ValueError if the editor cannot show it."""
    try:
        ts, sim = cfg["simulation"]["transitions"], cfg["simulation"]
        if "atom" in cfg or len(ts) != 1 or set(cfg["states"]) != {ts[0]["upper"], ts[0]["lower"]}:
            raise ValueError("編集画面で扱えるのは，2 つの状態の間の 1 つの遷移だけです．"
                             "書き出した TOML を直して，読み込んでください．")
        t, m, s = ts[0], cfg["molecule"], cfg.get("system", {})
        if "masses_amu" not in m:
            raise ValueError("原子の質量（masses_amu）がないカードは編集画面で扱えません．")
        sp = sim.get("spectrum", {})
        note = s.get("note") or s.get("notes") or ""
        f = empty()
        f.update(name=s.get("name", m.get("name", "")), molecule=m.get("name", ""),
                 source=s.get("source", ""), note=" / ".join(note) if isinstance(note, list) else note,
                 masses=[float(q) for q in m["masses_amu"]], homonuclear=bool(m.get("homonuclear")),
                 nuclear_spin=float(m.get("nuclear_spin", 0.0)), place=s.get("place", "Te"),
                 nu00=s.get("nu00"), v_upper=list(t["v_upper"]), v_lower=list(t["v_lower"]),
                 Jmax=t.get("Jmax", sim.get("Jmax", 60)), potential=t.get("potential", "rkr"),
                 tdm_poly=t.get("tdm_poly"), T_rot=float(sim.get("T_rot", 1000.0)),
                 T_vib=float(sim.get("T_vib") or sim.get("T_rot", 1000.0)),
                 fwhm=float(sp.get("fwhm", 0.1)), heads=copy.deepcopy(s.get("heads", [])),
                 range=None if s.get("auto_range") else list(sp["range"]) if sp.get("range") else None)
        for side in ("upper", "lower"):
            q = cfg["states"][t[side]]
            f[side] = dict(name=t[side], Lambda=int(q["Lambda"]), S=float(q["S"]), gu=q.get("gu"),
                           reflection=q.get("reflection", "+") if q["Lambda"] == 0 else "+",
                           equilibrium=copy.deepcopy(q.get("equilibrium", {})),
                           levels={int(v): dict(c) for v, c in q.get("levels", {}).items()})
        return f
    except KeyError as exc:
        raise ValueError(f"カードに必要な項目がありません：{exc}") from exc


def build(form: dict, base: dict | None = None) -> dict:
    """Configuration of a form.  base: the configuration the form came from; its settings
    that the form does not have (delta_N, band_strength, [duo], ...) are kept.
    Raises ValueError if the fields do not make two states."""
    base = base or {}
    up, lo = form["upper"], form["lower"]
    if not up["name"] or not lo["name"]:
        raise ValueError("状態の記号（X，A など）を入れてください")
    if up["name"] == lo["name"]:
        raise ValueError("上と下の状態に，別の記号を付けてください（例：A と X）")
    if any(not m or not m > 0 for m in form["masses"]):
        raise ValueError("2 つの原子の質量を入れてください")
    if not form["v_upper"] or not form["v_lower"]:
        raise ValueError("v′ と v″ を入れてください")
    old = (base.get("simulation", {}).get("transitions") or [{}])[0]
    axis = base.get("simulation", {}).get("spectrum", {}).get("axis", "wavelength_air")
    mol = dict(name=form["molecule"] or form["name"], masses_amu=[float(m) for m in form["masses"]])
    if form["homonuclear"]:
        mol.update(homonuclear=True, nuclear_spin=float(form["nuclear_spin"]))
    states = {}
    for q in (lo, up):
        d = dict(label=label(q), Lambda=q["Lambda"], S=q["S"])
        if form["homonuclear"] and q["gu"]:
            d["gu"] = q["gu"]
        if q["Lambda"] == 0:
            d["reflection"] = q["reflection"]
        d["equilibrium"] = dict(q["equilibrium"])
        if q["levels"]:
            d["levels"] = {str(v): dict(c) for v, c in sorted(q["levels"].items())}
        states[q["name"]] = d
    t = {k: v for k, v in old.items() if k not in _TRANSITION}
    t.update(upper=up["name"], lower=lo["name"], v_upper=list(form["v_upper"]),
             v_lower=list(form["v_lower"]), Jmax=form["Jmax"], potential=form["potential"])
    if form["tdm_poly"]:
        t["tdm_poly"] = list(form["tdm_poly"])
    sim = {k: v for k, v in base.get("simulation", {}).items()
           if k not in ("transitions", "spectrum", "Jmax", "vib_population")}
    sim.update(mode="emission", T_rot=form["T_rot"], T_vib=form["T_vib"], transitions=[t],
               spectrum=dict(axis=axis, profile="gaussian", fwhm=form["fwhm"]))
    if form["range"]:
        sim["spectrum"]["range"] = [float(q) for q in form["range"]]
    system = dict(name=form["name"].strip(), source=form["source"].strip(), note=form["note"].strip(),
                  place=form["place"], auto_range=form["range"] is None)
    if form["nu00"] is not None:
        system["nu00"] = form["nu00"]
    if form["heads"]:
        system["heads"] = copy.deepcopy(form["heads"])
    cfg = dict(system=system, molecule=mol, states=states, simulation=sim)
    if "duo" in base:
        cfg["duo"] = copy.deepcopy(base["duo"])
    if form["place"] != "Te":
        if form["nu00"] is None:
            raise ValueError("ν₀₀ の値を入れてください（または T_e の値を使ってください）")
        if any("T" in c for c in up["levels"].values()):
            raise ValueError("上の状態の「v ごとの値」に T があるので，ν₀₀ では位置を決められません")
        eq = states[up["name"]]["equilibrium"]
        eq["Te"] = 0.0
        eq["Te"] = round(form["nu00"] - origins(cfg)[form["place"]], 4)
    return cfg


def _states(cfg):
    mol = molecule_from_dict(cfg)
    t = cfg["simulation"]["transitions"][0]
    return mol, mol.states[t["upper"]], mol.states[t["lower"]]


def origins(cfg: dict) -> dict:
    """nu_00 (cm-1) by both definitions of the tables.  "zero-line": between the zero lines,
    which lie at T - B Lambda^2; "hill-van-vleck": T(v'=0) - T(v''=0)."""
    _, up, lo = _states(cfg)
    u, l = up.constants(0), lo.constants(0)
    d = u["T"] - l["T"]
    return {"hill-van-vleck": d,
            "zero-line": d - u["B"] * up.Lambda ** 2 + l["B"] * lo.Lambda ** 2}


def kratzer(eq: dict):
    """D_e = 4 B_e^3 / w_e^2, or None."""
    B, w = eq.get("Be") or 0, eq.get("we") or 0
    return 4 * B ** 3 / w ** 2 if B > 0 and w > 0 else None


def pekeris(eq: dict):
    """alpha_e of a Morse oscillator, or None."""
    B, w, x = (eq.get(k) or 0 for k in ("Be", "we", "wexe"))
    a = 6 * math.sqrt(x * B ** 3) / w - 6 * B ** 2 / w if min(B, w, x) > 0 else 0
    return a if a > 0 else None


# ---------------------------------------------------------------- checks
def check(cfg: dict) -> tuple[list[str], list[str]]:
    """(errors, warnings) of a configuration made by build(), without computing lines."""
    err, warn = [], []
    try:
        mol, up, lo = _states(cfg)
    except (ValueError, KeyError, TypeError) as exc:
        return [str(exc)], []
    t = cfg["simulation"]["transitions"][0]
    if up.S != lo.S:
        err.append("上と下の状態の多重度が違う遷移（スピン禁制）は計算できません")
    elif abs(up.Lambda - lo.Lambda) > 1:
        err.append("Λ の差が 2 以上の遷移は計算できません")
    elif up.Lambda == lo.Lambda == 0 and up.reflection != lo.reflection:
        err.append("Σ⁺ と Σ⁻ の間の遷移は計算できません（禁制）")
    if mol.homonuclear:
        if up.gu == lo.gu:
            err.append("等核分子では，上と下の状態の g / u が違う必要があります")
        a, b = cfg["molecule"]["masses_amu"]
        if abs(a - b) > 1e-3:
            warn.append("等核にチェックがありますが，2 つの質量が違います")
    if not err and not allowed_electronic(up, lo):
        err.append("この組み合わせの遷移は計算できません（禁制）")
    for title, q, vs in (("上の状態", up, t["v_upper"]), ("下の状態", lo, t["v_lower"])):
        who, e = f"{title} {q.name}", q.equilibrium
        missing = [n for k, n in (("we", "ω_e"), ("Be", "B_e")) if not (e.get(k) or 0) > 0]
        if missing:
            err.append(f"{who}：{'，'.join(missing)} に正の値が必要です")
            continue
        re = r_e(q, mol.reduced_mass)
        if not 0.6 <= re <= 4.5:
            warn.append(f"{who}：B_e と質量から r_e = {re:.3f} Å になります．B_e か質量を確かめてください")
        De, k = e.get("De"), kratzer(e)
        if De is None or De == 0:
            if not all("D" in q.levels.get(v, {}) for v in vs):
                warn.append(f"{who}：D_e がありません（目安 {k:.3g}）．高い J の線がずれます")
        elif not RATIO_D[0] <= De / k <= RATIO_D[1]:
            warn.append(f"{who}：D_e = {De:.3g} が目安 4B_e³/ω_e² = {k:.3g} と離れています"
                        + ("（符号）" if De < 0 else "（桁を確かめてください）"))
        a, p = e.get("alphae"), pekeris(e)
        if a and p and not RATIO_ALPHA[0] <= a / p <= RATIO_ALPHA[1]:
            warn.append(f"{who}：α_e = {a:.4g} が目安 {p:.3g} と離れています（符号か桁）")
        if (e.get("wexe") or 0) < 0:
            warn.append(f"{who}：ω_e x_e が負です（G = ω_e(v+½) − ω_e x_e(v+½)² + …）")
        elif (e.get("wexe") or 0) > 0.1 * e["we"]:
            warn.append(f"{who}：ω_e x_e が ω_e の 1 割を超えています")
        cs = [q.constants(v) for v in vs]
        if any(c["B"] <= 0 for c in cs):
            err.append(f"{who}：B_v が 0 以下になる v があります．α_e か v の範囲を確かめてください")
        ts_ = [q.constants(v)["T"] for v in range(max(vs) + 1)]
        if any(b <= a_ for a_, b in zip(ts_, ts_[1:])):
            err.append(f"{who}：振動準位が v とともに高くなっていません．ω_e x_e などか v の範囲を確かめてください")
        if q.Lambda and q.S and all(c["A"] == 0 for c in cs):
            warn.append(f"{who}：スピン軌道定数 A が 0 です（多重項の分裂が出ません）")
        dead = [n for n, use in (("A", q.Lambda and q.S), ("lambda", q.S >= 1), ("gamma", q.S > 0),
                                 ("o", q.Lambda == 1 and q.S >= 1), ("p", q.Lambda == 1 and q.S),
                                 ("q", q.Lambda == 1)) if not use and any(c[n] for c in cs)]
        if dead:
            warn.append(f"{who}：この種類の状態では効かない定数があります（{'，'.join(dead)}）")
    if not err:
        nu = origins(cfg)["hill-van-vleck"]
        if nu <= 0:
            err.append("上の状態が下の状態より低くなっています．T_e を確かめてください")
    return err, warn


# ---------------------------------------------------------------- band heads
def reference_axis(wavelength: float) -> str:
    """Tables give wavelengths in air from 200 nm up, in vacuum below."""
    return "wavelength_air" if wavelength >= 200 else "wavelength_vac"


def band_head(cfg: dict, lines, v_upper: int, v_lower: int, wavelength: float):
    """(computed head in nm, True if it is a turning point) of one band, or None.

    The head is the long-wavelength end of a band shaded to the violet (B' > B'') and the
    short-wavelength end of one shaded to the red, among the lines that are not very weak
    at the T_rot of the card."""
    _, up, lo = _states(cfg)
    w = (lines.v_u == v_upper) & (np.array([r["v_l"] for r in lines.rows]) == v_lower)
    if not w.any():
        return None
    y = lines.rotational(cfg["simulation"]["T_rot"])[w]
    keep = np.flatnonzero(w)[y >= HEAD_LEVEL * y.max()]
    p = lines.pos[reference_axis(wavelength)][keep]
    violet = up.constants(v_upper)["B"] > lo.constants(v_lower)["B"]
    i = int(np.argmax(p) if violet else np.argmin(p))
    turned = lines.J_u[keep[i]] < lines.J_u[keep].max() - 1
    return float(p[i]), bool(turned)


def compare_heads(cfg: dict, lines) -> list[dict]:
    """The heads stored in the card with the computed ones: v_upper, v_lower, wavelength,
    computed, difference (computed - measured, nm; None without a value), turned."""
    out = []
    for h in cfg.get("system", {}).get("heads", []):
        r = band_head(cfg, lines, h["v_upper"], h["v_lower"], h["wavelength"])
        out.append(dict(h, computed=r[0] if r else None, turned=bool(r and r[1]),
                        difference=r[0] - h["wavelength"] if r else None))
    return out


def head_summary(rows: list[dict]) -> dict | None:
    """n, rms, max and mean of the differences (nm); the mean and scatter also in cm-1."""
    d = np.array([q["difference"] for q in rows if q["difference"] is not None])
    if not len(d):
        return None
    lam = np.array([q["wavelength"] for q in rows if q["difference"] is not None])
    nu = -d * 1e7 / lam ** 2
    return dict(n=len(d), rms=float(np.sqrt(np.mean(d ** 2))), max=float(np.abs(d).max()),
                mean=float(d.mean()), mean_cm=float(nu.mean()), scatter_cm=float(nu.std()))


# ---------------------------------------------------------------- after the calculation
def finish(cfg: dict, lines) -> dict:
    """The configuration with its automatic range and the note on how it was checked."""
    cfg = copy.deepcopy(cfg)
    s, sim = cfg["system"], cfg["simulation"]
    if s.get("auto_range"):
        sp = sim["spectrum"]
        y = lines.intensity("emission", sim["T_rot"], sim["T_vib"])
        w = y >= 0.01 * y.max()
        if sp["axis"] != "wavenumber":
            sp["axis"] = "wavelength_vac" if lines.pos["wavelength_vac"][w].min() < 185 \
                else "wavelength_air"
        p = lines.pos[sp["axis"]][w]
        pad = max(0.02 * (p.max() - p.min()), 0.2 if sp["axis"] != "wavenumber" else 20.0)
        sp["range"] = [round(float(max(p.min() - pad, 1.0)), 2), round(float(p.max() + pad), 2)]
    q = head_summary(compare_heads(cfg, lines))
    s["validation"] = ("自作カード（未検証）" if q is None else
                       f"自作カード．帯頭 {q['n']} 本と照合：rms {q['rms']:.3f} nm，最大 {q['max']:.3f} nm")
    return cfg


__all__ = ["EMPTY", "EQ_KEYS", "ISOTOPES", "KINDS", "LEVEL_KEYS", "PLACES", "band_head", "build",
           "check", "compare_heads", "empty", "finish", "form_of", "head_summary", "kratzer",
           "label", "origins", "pekeris"]

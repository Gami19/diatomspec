"""User cards: emission systems registered by the user, and which systems are in use.

A card is one TOML file (the format of data/systems) in the card folder of the user:

    %APPDATA%\\diatomspec\\cards          (Windows)
    ~/.local/share/diatomspec/cards     (elsewhere; $XDG_DATA_HOME is respected)
    $DIATOMSPEC_CARDS                   (if set)

The key of a card is "user-" + the file name, so it never collides with a built-in
system. cards.json in the same folder lists the systems (built-in or not) that the user
has taken out - the GUI does not offer them, but they still load by key -, the favourites
and the systems used last.

An atomic card carries its lines itself:

    [atom]
    species = "Ar I"
    wavelength = "air"            # or "vacuum" (nm)
    energy_unit = "cm-1"          # or "eV"
    intensity = "boltzmann"       # or "nist" = the relative intensities of the lines
    lines = [
      {wavelength = 811.531, intens = 35000, Aki = 3.3e7, Ek = 105462.76, g_k = 7},
    ]

    >>> from diatomspec import cards, systems
    >>> key = cards.save(cards.new_atom("My lamp", "Ar I", [{"wavelength": 763.51, "intens": 10}]))
    >>> systems.simulate(key, fwhm=0.1)
"""
from __future__ import annotations

import copy
import csv
import json
import math
import os
import pathlib
import re
import sys
import tomllib

PREFIX = "user-"
STATE = "cards.json"
MAX_RECENT = 8
MEDIA = {"air": "空気中", "vacuum": "真空"}
ENERGY_UNITS = {"cm-1": "cm⁻¹", "eV": "eV"}
EV = 8065.543937                                  # cm-1 per eV
FIELDS = ("wavelength", "intens", "Aki", "Ek", "g_k", "Ei", "label")
UNVERIFIED = "自作カード（未検証）"


# ---------------------------------------------------------------- folder and state
def folder() -> pathlib.Path:
    """The card folder (not created here)."""
    p = os.environ.get("DIATOMSPEC_CARDS")
    if p:
        return pathlib.Path(p)
    if sys.platform == "win32" and os.environ.get("APPDATA"):
        return pathlib.Path(os.environ["APPDATA"]) / "diatomspec" / "cards"
    base = os.environ.get("XDG_DATA_HOME") or pathlib.Path.home() / ".local" / "share"
    return pathlib.Path(base) / "diatomspec" / "cards"


def _write(path: pathlib.Path, text: str):
    """Write a file in one step: a crash never leaves half a card."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _state() -> dict:
    """{"off": [...], "favorite": [...], "recent": [...]} (keys of systems)."""
    try:
        d = json.loads((folder() / STATE).read_text(encoding="utf-8"))
        return {k: [q for q in d.get(k, []) if isinstance(q, str)]
                for k in ("off", "favorite", "recent")}
    except (OSError, ValueError, TypeError, AttributeError):
        return {"off": [], "favorite": [], "recent": []}


def _change(**lists):
    d = _state()
    new = {**d, **lists}
    if new != d:
        _write(folder() / STATE, json.dumps(new, ensure_ascii=False, indent=1))


def switched_off() -> set[str]:
    return set(_state()["off"])


def favorites() -> list[str]:
    return _state()["favorite"]


def set_favorite(key: str, on: bool):
    q = [k for k in favorites() if k != key]
    _change(favorite=q + [key] if on else q)


def recent() -> list[str]:
    """Systems used last, the latest first."""
    return _state()["recent"]


def used(keys):
    """Note that systems have been used."""
    keys = list(dict.fromkeys([keys] if isinstance(keys, str) else keys))
    _change(recent=(keys + [k for k in recent() if k not in keys])[:MAX_RECENT])


def set_enabled(keys, on: bool):
    """Put systems in use, or take them out (their data stay)."""
    keys = {keys} if isinstance(keys, str) else set(keys)
    off = switched_off()
    new = off - keys if on else off | keys
    _change(off=sorted(new))


# ---------------------------------------------------------------- keys and files
def is_user(key) -> bool:
    return isinstance(key, str) and key.startswith(PREFIX)


def path_of(key: str) -> pathlib.Path:
    stem = key[len(PREFIX):] if is_user(key) else ""
    p = folder() / f"{stem}.toml"
    if not stem or pathlib.PurePath(stem).name != stem or not p.is_file():
        raise KeyError(f"カードが見つかりません：{key}")
    return p


def files() -> list[pathlib.Path]:
    f = folder()
    return sorted(f.glob("*.toml"), key=lambda p: p.name.lower()) if f.is_dir() else []


def _slug(name: str) -> str:
    s = re.sub(r"[^\w+-]+", "_", name).strip("_")[:60] or "card"
    if re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)", s):       # reserved by Windows
        s += "_"
    return s


def _free_key(name: str) -> str:
    s, n = _slug(name), 1
    while (folder() / f"{s if n == 1 else f'{s}_{n}'}.toml").exists():
        n += 1
    return PREFIX + (s if n == 1 else f"{s}_{n}")


def load(key: str) -> dict:
    with open(path_of(key), "rb") as fh:
        return tomllib.load(fh)


def save(cfg: dict, key: str | None = None) -> str:
    """Write a card; key: the card to replace. Returns its key, which follows the name."""
    check(cfg)
    name = cfg["system"]["name"]
    new, old = key, None
    if key is None:
        new = _free_key(name)
    else:
        old = path_of(key)
        if load(key).get("system", {}).get("name") != name:
            new = _free_key(name)
    _write(folder() / f"{new[len(PREFIX):]}.toml", dumps(cfg))
    if old is not None and new != key:
        old.unlink()
        _forget(key, new)
    return new


def _forget(key, new=None):
    """Drop a key from the lists of the state, or put another key in its place."""
    _change(**{k: [new if x == key else x for x in q if x != key or new]
               for k, q in _state().items()})


def delete(key: str, remove=None):
    """Remove a card file (remove: function used instead of unlink, e.g. a trash)."""
    p = path_of(key)
    (remove or pathlib.Path.unlink)(p)
    _forget(key)


# ---------------------------------------------------------------- TOML
def _key(k: str) -> str:
    return k if re.fullmatch(r"[A-Za-z0-9_-]+", k) else _value(k)


def _value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False).replace("\x7f", "\\u007f")
    if isinstance(v, dict):
        return "{" + ", ".join(f"{_key(k)} = {_value(q)}" for k, q in v.items()
                               if q is not None) + "}"
    if isinstance(v, (list, tuple)):
        if v and all(isinstance(q, dict) for q in v):
            return "[\n" + "".join(f"  {_value(q)},\n" for q in v) + "]"
        return "[" + ", ".join(_value(q) for q in v) + "]"
    raise TypeError(f"cannot write {type(v).__name__} to TOML")


def dumps(cfg: dict) -> str:
    """A configuration as TOML (None values are left out)."""
    out = []

    def table(d, name):
        plain = {k: v for k, v in d.items() if not isinstance(v, dict) and v is not None}
        if name and (plain or not d):
            out.append(f"\n[{name}]")
        out.extend(f"{_key(k)} = {_value(v)}" for k, v in plain.items())
        for k, v in d.items():
            if isinstance(v, dict):
                table(v, f"{name}.{_key(k)}" if name else _key(k))
    table(cfg, "")
    return "\n".join(out).lstrip("\n") + "\n"


# ---------------------------------------------------------------- atomic cards
def spectral_range(lines) -> list[float]:
    w = [float(q["wavelength"]) for q in lines]
    pad = max(1.0, 0.02 * (max(w) - min(w)))
    return [round(max(1.0, min(w) - pad), 3), round(max(w) + pad, 3)]


def usable(lines, intensity) -> list[dict]:
    """Lines that have what the intensity mode needs."""
    if intensity == "nist":
        return [q for q in lines if (q.get("intens") or 0) > 0]
    return [q for q in lines if (q.get("Aki") or 0) > 0 and (q.get("g_k") or 0) > 0
            and q.get("Ek") is not None]


def new_atom(name, species, lines, *, wavelength="air", energy_unit="cm-1", intensity=None,
             T=10000.0, fwhm=0.1, source="", note="") -> dict:
    """Configuration of an atomic card. lines: dicts with FIELDS (only the wavelength is
    needed by all; see usable()). intensity None: "boltzmann" if every line allows it."""
    lines = sorted(({k: q[k] for k in FIELDS if q.get(k) not in (None, "")} for q in lines),
                   key=lambda q: q.get("wavelength", 0.0))
    if intensity is None:
        n = len(usable(lines, "boltzmann"))
        intensity = "boltzmann" if n and n >= len(usable(lines, "nist")) else "nist"
    n = len(usable(lines, intensity))
    short = any(q.get("wavelength", 1e9) < 185 for q in lines)      # no air wavelengths there
    cfg = {
        "system": dict(name=name.strip(), kind="atom", source=source.strip(), note=note.strip(),
                       validation=f"{UNVERIFIED}．{len(lines)} 本のうち {n} 本を使います"),
        "molecule": dict(name=species.strip() or name.strip()),
        "atom": dict(species=species.strip() or name.strip(), wavelength=wavelength,
                     energy_unit=energy_unit, intensity=intensity, lines=lines),
        "simulation": dict(mode="emission", T_rot=float(T), T_vib=float(T),
                           transitions=[dict(upper="atom", lower="atom", v_upper=[0], v_lower=[0])],
                           spectrum=dict(axis="wavelength_vac" if short else "wavelength_air",
                                         fwhm=float(fwhm), profile="gaussian")),
    }
    if lines and all(q.get("wavelength") for q in lines):
        cfg["simulation"]["spectrum"]["range"] = spectral_range(lines)
    return cfg


def _positive(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0


def check_lines(atom: dict) -> tuple[list[str], list[str]]:
    """(errors, warnings) of the lines of an atomic card."""
    err, warn = [], []
    lines = atom.get("lines") or []
    unit, medium = atom.get("energy_unit", "cm-1"), atom.get("wavelength", "air")
    mode = atom.get("intensity", "boltzmann")
    if medium not in MEDIA:
        err.append(f"波長の種類が正しくありません：{medium}")
    if unit not in ENERGY_UNITS:
        err.append(f"エネルギーの単位が正しくありません：{unit}")
    if mode not in ("boltzmann", "nist"):
        err.append(f"相対強度の決め方が正しくありません：{mode}")
    if not lines:
        err.append("線がありません")
    if err:
        return err, warn
    f = EV if unit == "eV" else 1.0
    low, off, seen = [], [], set()
    for i, q in enumerate(lines, 1):
        if not isinstance(q, dict) or not _positive(q.get("wavelength")):
            err.append(f"{i} 行目：波長が必要です（正の数，nm）")
            continue
        w = q["wavelength"]
        for k, name in (("intens", "相対強度"), ("Aki", "A 係数"), ("Ek", "E_k"),
                        ("g_k", "g_k"), ("Ei", "E_i")):
            v = q.get(k)
            if v is None:
                continue
            if not (_positive(v) or (v == 0 and k != "g_k")) or isinstance(v, bool):
                err.append(f"{i} 行目（{w:g} nm）：{name} は"
                           f"{'正の数' if k == 'g_k' else ' 0 以上の数'}にしてください")
        if medium == "air" and w < 185:
            err.append(f"{i} 行目（{w:g} nm）：185 nm より短い線は真空波長で入力してください")
        if any(e.startswith(f"{i} 行目") for e in err):
            continue
        nu = 1e7 / w
        if q.get("Ek") is not None and q["Ek"] * f < nu * 0.998:     # E_k = E_i + h nu >= h nu
            low.append(f"{w:g}")
        elif q.get("Ek") is not None and q.get("Ei") is not None \
                and abs((q["Ek"] - q["Ei"]) * f - nu) > 2e-3 * nu:
            off.append(f"{w:g}")
        k = (w, q.get("label"), q.get("Aki"), q.get("Ek"))
        if k in seen:
            warn.append(f"同じ線が2回あります：{w:g} nm")
        seen.add(k)
    if err:
        return err, warn

    def some(q):
        return "，".join(q[:4]) + (f" ほか {len(q) - 4} 本" if len(q) > 4 else "")
    if low:
        warn.append(f"E_k が光子のエネルギーより小さい線があります（{some(low)} nm）．"
                    "エネルギーの単位と，下準位の値を入れていないかを確かめてください")
    if off:
        warn.append(f"E_k − E_i が波長と合わない線があります（{some(off)} nm）")
    n = len(usable(lines, mode))
    need = "相対強度" if mode == "nist" else "A 係数，E_k，g_k"
    if not n:
        err.append(f"{need} のそろった線が1本もありません")
    elif n < len(lines):
        warn.append(f"{len(lines) - n} 本は {need} がそろっていないので使われません")
    return err, warn


def check(cfg: dict):
    """Raise ValueError if a configuration cannot be used as a card."""
    try:
        if not str(cfg["system"]["name"]).strip():
            raise ValueError("カードの名前を入れてください")
        cfg["molecule"]["name"]
        ts = cfg["simulation"]["transitions"]
        if not ts:
            raise ValueError("[[simulation.transitions]] がありません")
        for t in ts:
            t["upper"], t["lower"], t["v_upper"][0], t["v_lower"][0]
        rng = cfg["simulation"].get("spectrum", {}).get("range")
        if rng is not None and not (len(rng) == 2 and _positive(rng[0]) and rng[1] > rng[0]):
            raise ValueError(f"範囲が正しくありません：{rng}")
        if "atom" in cfg:
            err, _ = check_lines(cfg["atom"])
            if err:
                raise ValueError("\n".join(err[:8]))
            return
        from .cli import compute_rows                   # a small trial calculation
        trial = copy.deepcopy(cfg)
        for t in trial["simulation"]["transitions"]:
            t["v_upper"], t["v_lower"] = t["v_upper"][:1], t["v_lower"][:1]
            t["Jmax"] = min(6, t.get("Jmax", 6))
        if not compute_rows(trial, "B")[1]:
            raise ValueError("線が1本も得られません")
    except ValueError:
        raise
    except KeyError as exc:
        raise ValueError(f"カードに必要な項目がありません：{exc}") from exc
    except Exception as exc:                            # wrong types, singular constants, ...
        raise ValueError(f"カードを計算できません：{type(exc).__name__}: {exc}") from exc


def embed_lines(cfg: dict, base=None) -> dict:
    """An atomic configuration with the lines of its CSV file inside the card."""
    cfg = copy.deepcopy(cfg)
    a = cfg.get("atom")
    if a is None or isinstance(a.get("lines"), list):
        return cfg
    from .atoms import read_lines, transition
    p = pathlib.Path(str(a.get("lines", "")))
    if base is not None and not p.is_absolute() and (pathlib.Path(base) / p).is_file():
        p = pathlib.Path(base) / p
    a["lines"] = [{k: v for k, v in dict(
        wavelength=d["lambda_air_nm"], intens=d["intens"], Aki=d["Aki"], Ek=d["Ek"],
        g_k=d["g_k"], Ei=d["Ei"], label=transition(d)).items() if v not in (None, "")}
        for d in read_lines(p) if d["lambda_air_nm"]]
    a.update(wavelength="air", energy_unit="cm-1")
    return cfg


# ---------------------------------------------------------------- import and export
def import_card(path) -> str:
    """Register a TOML file (a card, or any input file of diatomspec). Returns the key."""
    path = pathlib.Path(path)
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
        cfg = tomllib.loads(text)
    except ValueError as exc:                           # also UnicodeDecodeError
        raise ValueError(f"TOML として読めません：{exc}") from exc
    if not isinstance(cfg.get("molecule"), dict) or not isinstance(cfg.get("simulation"), dict):
        raise ValueError("diatomspec の入力ファイルではありません（[molecule] と [simulation] が必要です）")
    named = isinstance(cfg.get("system"), dict) and cfg["system"].get("name")
    if not named:
        cfg.setdefault("system", {})["name"] = str(cfg["molecule"].get("name") or path.stem)
    if "atom" in cfg:
        try:
            cfg = embed_lines(cfg, path.parent)
        except OSError as exc:
            raise ValueError(f"線のファイルを読めません：{exc}") from exc
        return save(cfg)
    check(cfg)
    key = _free_key(cfg["system"]["name"])
    # as it is, with its comments, unless a name had to be added
    _write(folder() / f"{key[len(PREFIX):]}.toml", text.replace("\r\n", "\n") if named else dumps(cfg))
    return key


def export_card(key: str, path):
    """Write any system, built-in or not, as one TOML file."""
    from . import systems
    cfg = systems.load_system(key)
    if "atom" in cfg and not isinstance(cfg["atom"].get("lines"), list):
        text = dumps(embed_lines(cfg))
    else:
        text = systems.path_of(key).read_text(encoding="utf-8")
    _write(pathlib.Path(path), text)


# ---------------------------------------------------------------- tables of lines
def _num(s):
    """Leading number of a field ('1000h', '="656.279"', '[12345.6]'), or None."""
    m = re.search(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?", str(s or "").replace("=", ""))
    return float(m.group(0)) if m else None


def _column(head: str):
    """Field of a column heading, or None."""
    h = re.sub(r"[\"'=\s]", "", head).lower()
    for field, pat in (
            ("ritz", r"ritz_?wl"), ("wavelength", r"(obs_?wl|wl|λ|lambda|wave_?length|波長|nm$)"),
            ("Ek", r"(e_?[ku]($|[^a-z])|e_?upper|上準位)"), ("Ei", r"(e_?[il]($|[^a-z])|e_?lower|下準位)"),
            ("g_k", r"(g_?[ku]($|[^a-z])|g_?upper|統計重)"),
            ("Aki", r"(a($|[^a-z_])|a_?(ki|ul)|a係数)"),
            ("intens", r"(int|rel|相対強度|強度|i$)"),
            ("label", r"(label|transition|遷移|ラベル|メモ|備考)"),
            ("conf_i", r"conf_i$"), ("term_i", r"term_i$"), ("J_i", r"j_i$"),
            ("conf_k", r"conf_k$"), ("term_k", r"term_k$"), ("J_k", r"j_k$")):
        if re.match(pat, h):
            return field
    return None


def parse_table(text: str) -> dict:
    """Lines from CSV / TSV text: dict(lines, wavelength, energy_unit, skipped, header).

    With a heading row the columns are found by name (also the NIST ASD output);
    without one: wavelength, relative intensity, A_ki, E_k, g_k, E_i, in this order.
    """
    from .atoms import transition
    rows = [r for r in text.splitlines() if r.strip() and not r.lstrip().lstrip('"').startswith("#")]
    if not rows:
        raise ValueError("データがありません")
    delim = next((d for d in "\t;," if d in rows[0]), None)
    cells = list(csv.reader(rows, delimiter=delim)) if delim else [r.split() for r in rows]
    cols = [_column(c) for c in cells[0]]
    header = "wavelength" in cols or "ritz" in cols
    medium, unit, scale = "air", "cm-1", 1.0
    if header:
        for c, name in zip(cols, cells[0]):
            low = name.lower()
            if c in ("wavelength", "ritz"):
                medium = "vacuum" if "vac" in low or "真空" in low else medium
                scale = 0.1 if re.search(r"å|Å|angstrom|オングストローム", low) else scale
            elif c in ("Ek", "Ei") and "ev" in low:
                unit = "eV"
        cells = cells[1:]
    else:
        if _num(cells[0][0]) is None:
            raise ValueError("波長の列が見つかりません．1行目に見出し（wavelength，intensity，"
                             "Aki，Ek，g_k など）を付けてください")
        cols = list(FIELDS)
    lines, skipped = [], 0
    for r in cells:
        d = {}
        for c, v in zip(cols, r):
            if c and c not in d:
                d[c] = v
        q = {k: _num(d.get(k)) for k in FIELDS[:-1]}
        q["wavelength"] = q["wavelength"] or _num(d.get("ritz"))
        if not q["wavelength"] or q["wavelength"] <= 0:
            skipped += 1
            continue
        q["wavelength"] = float(f"{q['wavelength'] * scale:.10g}")
        clean = {k: re.sub(r'^="?|"$', "", v).strip() for k, v in d.items() if isinstance(v, str)}
        q["label"] = clean.get("label") or (transition(clean) if clean.get("term_k") else "")
        lines.append({k: v for k, v in q.items() if v not in (None, "")})
    if not lines:
        raise ValueError("波長を読める行がありません")
    return dict(lines=lines, wavelength=medium, energy_unit=unit, skipped=skipped, header=header)


def read_table(path) -> dict:
    """parse_table() of a file (UTF-8 or Shift_JIS)."""
    raw = pathlib.Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp932"):
        try:
            return parse_table(raw.decode(enc))
        except UnicodeDecodeError:
            continue
    raise ValueError("文字コードを読めません（UTF-8 か Shift_JIS にしてください）")

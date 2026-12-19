"""Cross sections for the electron Boltzmann solver: reading, combining and checking.

Files in the BOLSIG+ / LXCat format are read block by block with their line numbers,
so that a mistake in a file can be reported as "file, line, what is wrong" in
Japanese.  Several files (for example one LXCat file per gas) are combined into one
set; each process can be switched off.  Combination checks catch the usual mistakes:
an ELASTIC and an EFFECTIVE table for the same gas, the same gas in two files, a gas
without a momentum-transfer table, cross sections in cm^2 instead of m^2.

    >>> from diatomspec.crosssections import CrossSectionSet
    >>> cs = CrossSectionSet()
    >>> cs.add_file("N2_Phelps.txt"); cs.add_file("O2_Phelps.txt")
    >>> cs.set_enabled(5, False)                  # leave out one process
    >>> for issue in cs.check({"N2": 0.8, "O2": 0.2}):
    ...     print(issue.text())

The warnings that BOLOS writes while solving are translated by japanese_note().
"""
from __future__ import annotations

import io
import pathlib
import re
from dataclasses import dataclass, field

import numpy as np

from ._vendor.bolos import parser as bparser

KEYWORDS = tuple(bparser.KEYWORDS)                 # MOMENTUM, ELASTIC, EFFECTIVE, ...
MOMENTUM = ("ELASTIC", "EFFECTIVE", "MOMENTUM")
KIND_JA = {"ELASTIC": "弾性", "EFFECTIVE": "運動量（有効）", "MOMENTUM": "運動量（有効）",
           "EXCITATION": "励起", "IONIZATION": "電離", "ATTACHMENT": "付着"}
LEVEL_JA = {"error": "誤り", "warning": "注意", "info": "参考"}
_SEP = re.compile(r"^\s*-{5,}")
_NUM = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eEdD][+-]?\d+)?$")
MAX_SIGMA = 1e-16          # m^2; larger values are probably cm^2 or another unit


@dataclass
class Issue:
    level: str                         # "error", "warning" or "info"
    message: str
    file: str | None = None
    line: int | None = None

    def text(self) -> str:
        where = ""
        if self.file:
            where = self.file + (f" {self.line} 行目" if self.line else "") + "："
        return f"［{LEVEL_JA.get(self.level, self.level)}］{where}{self.message}"


@dataclass
class Block:
    """One process of one file."""
    process: dict                      # as bolos.parser.parse gives it
    file: str
    line: int                          # line of the keyword, from 1
    enabled: bool = True

    @property
    def kind(self):
        return self.process["kind"]

    @property
    def target(self):
        return self.process["target"]

    @property
    def product(self):
        return self.process.get("product")

    @property
    def threshold(self):
        return self.process.get("threshold")

    @property
    def data(self):
        return np.asarray(self.process["data"], float)

    @property
    def label(self) -> str:
        s = self.target + (f" → {self.product}" if self.product else "")
        th = f"，{self.threshold:g} eV" if self.threshold else ""
        return f"{s}（{KIND_JA.get(self.kind, self.kind)}{th}）"

    def key(self):
        return (self.kind, self.target, self.product, round(self.threshold or 0.0, 6))


def _decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "cp932", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", "replace")


def _first_number(s):
    t = s.split()
    if not t or not _NUM.match(t[0]):
        return None
    return float(t[0].replace("d", "e").replace("D", "e"))


def scan_text(text: str, name: str) -> tuple[list[Block], list[Issue]]:
    """Blocks and problems of one file in the BOLSIG+ / LXCat format."""
    lines = text.splitlines()
    n = len(lines)
    blocks, issues = [], []

    def err(i, msg, level="error"):
        issues.append(Issue(level, msg, name, i + 1))

    i = 0
    while i < n:
        s = lines[i].strip()
        if s.upper() in KEYWORDS and s not in KEYWORDS:
            err(i, f"「{s}」は大文字で「{s.upper()}」と書く必要があります．この過程は読み込まれません．",
                "warning")
            i += 1
            continue
        if s not in KEYWORDS:
            i += 1
            continue
        kind, start = s, i
        if i + 1 >= n or not lines[i + 1].strip():
            err(i, f"{kind} の次の行に粒子の名前（例：N2，N2 -> N2(C3)）が必要です．")
            i += 1
            continue
        target_line = lines[i + 1].strip()
        if re.match(r"PROCESS\s*:", target_line, re.I) and "->" in target_line:
            # the line of the species written as "PROCESS: N2 -> N2(C3)" (LXCat writes
            # "PROCESS: E + N2 -> ..." as a comment, after the threshold)
            target_line = re.sub(r"^PROCESS\s*:\s*", "", target_line, flags=re.I)
            target_line = re.sub(r"^E\s*\+\s*", "", target_line, flags=re.I)
            lines[i + 1] = target_line
            err(i + 1, f"粒子の行が「PROCESS:」で始まっています．「{target_line}」として読みました．"
                "（BOLSIG+ ではこの行は粒子の名前だけにする必要があります）", "info")
        j = i + 2
        if kind != "ATTACHMENT":
            if j >= n or _first_number(lines[j]) is None:
                what = "電子と粒子の質量比 m/M" if kind in MOMENTUM else "しきい値（エネルギー損失，eV）"
                err(j if j < n else i, f"{kind} の3行目に{what}の数値が必要です．")
                i = j
                continue
            arg = lines[j].split()
            value = _first_number(lines[j])
            if kind in MOMENTUM:
                if value <= 0:
                    err(j, f"質量比 m/M は正の値が必要です（{value:g}）．")
                elif value >= 0.01:
                    err(j, f"質量比 m/M = {value:g} は大きすぎます．粒子の質量（u）を"
                        "書いていないか確かめてください（N₂ なら 1.96e-5）．", "warning")
            else:
                if kind == "IONIZATION" and value <= 0:
                    err(j, f"電離のしきい値は正の値が必要です（{value:g} eV）．")
                if "<->" in target_line and (len(arg) < 2 or _first_number(arg[1]) is None):
                    err(j, "「<->」（逆過程あり）の過程には，しきい値に続けて統計重みの比が必要です．")
                    i = j
                    continue
            j += 1
        # comments, then the table between two lines of dashes
        k = j
        while k < n and not _SEP.match(lines[k]) and lines[k].strip() not in KEYWORDS:
            k += 1
        if k >= n or not _SEP.match(lines[k]):
            err(start, f"{kind}（{target_line}）の表の始まりを示す「-----」の行がありません．")
            i = k
            continue
        table_start = k
        k += 1
        rows, bad = [], False
        while k < n and not _SEP.match(lines[k]):
            t = lines[k].split()
            if t:
                if len(t) < 2 or _first_number(t[0]) is None or _first_number(t[1]) is None:
                    if t[0] in KEYWORDS:
                        break
                    err(k, f"表の行には「エネルギー (eV)　断面積 (m²)」の2つの数値が必要です：「{lines[k].strip()[:40]}」")
                    bad = True
                else:
                    rows.append((k, _first_number(t[0]), _first_number(t[1])))
            k += 1
        if k >= n or not _SEP.match(lines[k]):
            err(table_start, f"{kind}（{target_line}）の表の終わりを示す「-----」の行がありません．")
            i = k
            continue
        end = k
        i = k + 1
        if bad:
            continue
        if not rows:
            err(table_start, f"{kind}（{target_line}）の表が空です．")
            continue
        e = np.array([r[1] for r in rows])
        sg = np.array([r[2] for r in rows])
        d = np.flatnonzero(np.diff(e) <= 0)
        if len(d):
            k0 = rows[d[0] + 1][0]
            err(k0, f"エネルギーが増えていません（{e[d[0]]:g} eV の次が {e[d[0] + 1]:g} eV）．"
                    "エネルギーは小さい順に並べる必要があります．")
            continue
        neg = np.flatnonzero((e < 0) | (sg < 0))
        if len(neg):
            err(rows[neg[0]][0], "エネルギーと断面積は 0 以上の値が必要です．")
            continue
        if sg.max() > MAX_SIGMA:
            err(rows[int(np.argmax(sg))][0],
                f"断面積が大きすぎます（最大 {sg.max():.3g}）．単位は m² です．cm² の値なら "
                "1e-4 を掛けてください．", "warning")
        if kind in ("EXCITATION", "IONIZATION"):
            th = _first_number(lines[start + 2]) or 0.0
            low = np.flatnonzero((e < th * 0.999) & (sg > 0))
            if th > 0 and len(low):
                err(rows[low[0]][0], f"しきい値 {th:g} eV より低いエネルギー（{e[low[0]]:g} eV）で"
                    "断面積が 0 ではありません．しきい値か表を確かめてください．", "warning")
        try:
            procs = bparser.parse(io.StringIO("\n".join(lines[start:end + 1]) + "\n"))
        except Exception as exc:
            err(start, f"この過程を読めませんでした（{type(exc).__name__}: {exc}）．")
            continue
        if procs:
            blocks.append(Block(procs[0], name, start + 1))
    if not blocks and not any(x.level == "error" for x in issues):
        issues.append(Issue("error", "断面積の過程が1つも見つかりません．BOLSIG+ / LXCat の形式"
                                     "（ELASTIC，EXCITATION などの行で始まる表）が必要です．", name))
    return blocks, issues


class CrossSectionSet:
    """Processes from one or more files; each can be switched off."""

    def __init__(self):
        self.files: list[pathlib.Path] = []
        self.blocks: list[Block] = []
        self.file_issues: dict[str, list[Issue]] = {}

    # ---------------------------------------------------------------- files
    def add_file(self, path) -> list[Issue]:
        """Read a file and add its processes; returns the problems found in it."""
        path = pathlib.Path(path)
        if any(p.resolve() == path.resolve() for p in self.files):
            raise ValueError(f"{path.name} はもう読み込んであります．")
        blocks, issues = scan_text(_decode(path.read_bytes()), path.name)
        self.files.append(path)
        self.blocks += blocks
        self.file_issues[path.name] = issues
        return issues

    def add_text(self, text, name) -> list[Issue]:
        blocks, issues = scan_text(text, name)
        self.files.append(pathlib.Path(name))
        self.blocks += blocks
        self.file_issues[name] = issues
        return issues

    def remove_file(self, name):
        self.files = [p for p in self.files if p.name != name]
        self.blocks = [b for b in self.blocks if b.file != name]
        self.file_issues.pop(name, None)

    def set_enabled(self, index, on=True):
        self.blocks[index].enabled = bool(on)

    # ---------------------------------------------------------------- views
    @property
    def path(self):
        return self.files[0] if self.files else pathlib.Path("")

    @property
    def name(self) -> str:
        return "，".join(p.name for p in self.files)

    @property
    def species(self) -> list[str]:
        out = []
        for b in self.blocks:
            if b.target not in out:
                out.append(b.target)
        return out

    @property
    def processes(self) -> list[dict]:
        """The processes switched on, as bolos expects them."""
        return [b.process for b in self.blocks if b.enabled]

    def describe(self) -> str:
        if not self.blocks:
            return "断面積がありません"
        n = {}
        for b in self.blocks:
            n[b.kind] = n.get(b.kind, 0) + 1
        kinds = "，".join(f"{KIND_JA.get(k, k)} {v}" for k, v in n.items())
        off = sum(not b.enabled for b in self.blocks)
        return (f"{len(self.files)} ファイル，{len(self.blocks)} 過程（{kinds}）"
                + (f"，うち {off} 過程を外しています" if off else "")
                + f"，粒子 {', '.join(self.species)}")

    # ---------------------------------------------------------------- checks
    def check(self, mixture=None) -> list[Issue]:
        """Problems of the files and of the combination (for the gases of mixture
        with a fraction above 0, or all gases when mixture is None)."""
        out = [x for name in self.file_issues for x in self.file_issues[name]]
        used = [b for b in self.blocks if b.enabled]
        gases = [g for g in self.species
                 if mixture is None or float(mixture.get(g, 0) or 0) > 0]
        for g in gases:
            mom = [b for b in used if b.target == g and b.kind in MOMENTUM]
            where = "，".join(f"{b.file} {b.line} 行目" for b in mom)
            kinds = {b.kind for b in mom}
            if "ELASTIC" in kinds and kinds & {"EFFECTIVE", "MOMENTUM"}:
                out.append(Issue("error", f"{g} に ELASTIC と EFFECTIVE の両方があります（{where}）．"
                                 "EFFECTIVE は非弾性の分も含む全運動量移行断面積なので，"
                                 "どちらか一方だけを使ってください．"))
            elif len(mom) > 1:
                out.append(Issue("error", f"{g} の運動量移行断面積が {len(mom)} つあります（{where}）．"
                                 "同じ粒子を2つのファイルから読んでいないか確かめ，1つだけにしてください．"))
            elif not mom:
                off = [b for b in self.blocks if b.target == g and b.kind in MOMENTUM]
                out.append(Issue("error", f"{g} に運動量移行断面積（ELASTIC か EFFECTIVE）がありません"
                                 + ("（外しています）" if off else "") + "．これがないと解けません．"))
            elif mom[0].kind != "ELASTIC":
                dropped = [b for b in self.blocks if b.target == g and not b.enabled
                           and b.kind not in MOMENTUM]
                if dropped:
                    out.append(Issue("info", f"{g} は EFFECTIVE を使っているので，外した {len(dropped)} "
                                     "過程の分は弾性衝突として扱われます（全運動量移行は変わりません）．"))
        seen = {}
        for b in used:
            if b.kind in MOMENTUM or b.target not in gases:
                continue
            k = b.key()
            if k in seen:
                a = seen[k]
                out.append(Issue("warning", f"同じ過程が2回あります：{b.label}（{a.file} {a.line} 行目と "
                                 f"{b.file} {b.line} 行目）．このままでは二重に数えます．"))
            else:
                seen[k] = b
        if used and gases and not any(b.kind == "IONIZATION" and b.target in gases for b in used):
            out.append(Issue("info", "電離の過程がないので，電離係数 α/N は 0 になります．"))
        return out


# -------------------------------------------------------------------- BOLOS warnings
_NOTES = [
    (re.compile(r"Target (\S+): EFFECTIVE minus INELASTIC is negative at (\d+) table nodes "
                r"\(([\d.eE+-]+)\.\.([\d.eE+-]+) eV\)"),
     lambda m: ("info", f"{m[1]}：EFFECTIVE から非弾性断面積の和を引くと，{m[3]}～{m[4]} eV の "
                        f"{m[2]} 点で負になったので 0 にしました．表の範囲の外を一定の値で延ばしたため"
                        "で，データの誤りとは限りません．このエネルギーまで電子が届かなければ影響しません．")),
    (re.compile(r"EEDF tail slopes undefined in (\d+) occupied cells \(energy ([\d.eE+-]+)\.\."
                r"([\d.eE+-]+) eV; discrete population fraction ([\d.eE+-]+)\)"),
     lambda m: ("info" if float(m[4]) < 1e-6 else "warning",
                f"EEDF の裾（{float(m[2]):.3g}～{float(m[3]):.3g} eV の {m[1]} セル，電子の割合 "
                f"{float(m[4]):.2g}）で分布の傾きが求まらず，その部分の衝突の寄与を 0 にしました．"
                + ("割合がごく小さいので，結果にはほぼ影響しません．" if float(m[4]) < 1e-6 else
                   "割合が無視できないので，エネルギー格子を増やして結果が変わらないか確かめてください．"))),
    (re.compile(r"Target (\S+) has no ELASTIC or EFFECTIVE cross sections"),
     lambda m: ("error", f"{m[1]} に運動量移行断面積（ELASTIC か EFFECTIVE）がありません．")),
    (re.compile(r"Target (\S+): clipped ELASTIC range ([\d.eE+-]+)\.\.([\d.eE+-]+) eV overlaps"),
     lambda m: ("warning", f"{m[1]}：0 にした弾性断面積の範囲（{m[2]}～{m[3]} eV）がエネルギー格子に"
                           "かかっています．断面積の表の範囲を確かめてください．")),
]


def japanese_note(message: str) -> tuple[str, str]:
    """(level, Japanese text) for a warning of BOLOS; unknown ones are kept as they are."""
    for pat, make in _NOTES:
        m = pat.search(message)
        if m:
            return make(m)
    return "warning", f"BOLOS の注意：{message}"

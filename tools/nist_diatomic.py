"""Fetch and parse the 'Constants of diatomic molecules' table of the NIST
Chemistry WebBook (Huber & Herzberg 1979 compilation) into JSON.

    python tools/nist_diatomic.py "hydroxyl radical" out.json [--html saved.html]

The JSON holds, per state row: the state label (plain text), Te, we, wexe,
weye, Be, alphae, gammae, De, betae, re (numbers; bracketed / uncertain values
flagged), the note numbers attached to each cell, the transitions listed in
that row (label and nu00), and the full text of every note.
Only used to prepare the data files in diatomspec/data/systems; the package
itself does not access the network.
"""
from __future__ import annotations

import html
import json
import re
import sys
import urllib.parse
import urllib.request

BASE = "https://webbook.nist.gov/cgi/cbook.cgi"
COLS = ["state", "Te", "we", "wexe", "weye", "Be", "alphae", "gammae", "De", "betae", "re",
        "trans", "nu00"]
UA = {"User-Agent": "Mozilla/5.0 (diatomspec data preparation)"}


def get(url: str) -> str:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read().decode("utf-8", "replace")


def find_id(name: str) -> str:
    page = get(f"{BASE}?Name={urllib.parse.quote(name)}&Units=SI")
    m = re.search(r"ID=(C\d+)&amp;Units=SI&amp;Mask=1000", page) or \
        re.search(r"ID=(C\d+)[^\"]*Mask=1000", page)
    if not m:
        raise SystemExit(f"no diatomic constants link for {name!r}")
    return m.group(1)


def text(cell: str) -> str:
    cell = re.sub(r"<a [^>]*>(\d+)</a>", "", cell)         # note references
    cell = re.sub(r"<sub>(.*?)</sub>", r"\1", cell)          # uncertain digits
    cell = re.sub(r"<sup>(.*?)</sup>", r"^\1", cell)
    cell = re.sub(r"<[^>]+>", "", cell)
    return " ".join(html.unescape(cell).replace("\xa0", " ").split())


def notes_of(cell: str) -> list[int]:
    return [int(n) for n in re.findall(r'href="#Dia(\d+)"', cell)]


def number(s: str):
    s2 = s.replace("[", "").replace("]", "").replace("(", "").replace(")", "")
    m = re.match(r"^\s*([-+]?\d*\.?\d+(?:E[-+]?\d+)?)", s2)
    if not m:
        return None
    return float(m.group(1))


def parse(page: str) -> dict:
    tab = re.search(r'<table class="small data">(.*?)</table>', page, re.S).group(1)
    caption = text(re.search(r"<caption[^>]*>(.*?)</caption>", tab, re.S).group(1))
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", tab, re.S)
    states, cur = [], None
    for r in rows:
        cells = re.findall(r"<td[^>]*>(.*?)</td>", r, re.S)
        if not cells:
            continue
        full = len(cells) >= len(COLS)
        if full and cur is not None and all(not text(c) for c in cells[1:11]):
            full = False                      # same state, another transition row
        if full:                              # full row: a new state
            cur = {"state": text(cells[0]), "values": {}, "flags": {}, "notes": {},
                   "transitions": []}
            for k, c in zip(COLS[1:11], cells[1:11]):
                t = text(c)
                cur["values"][k] = number(t)
                if "[" in t or "(" in t:
                    cur["flags"][k] = t
                if notes_of(c):
                    cur["notes"][k] = notes_of(c)
            if notes_of(cells[0]):
                cur["notes"]["state"] = notes_of(cells[0])
            tr, nu = cells[11], cells[12]
            states.append(cur)
        elif cur is not None and len(cells) >= 2:   # continuation row: another transition
            tr, nu = cells[-2], cells[-1]
        else:
            continue
        t = text(tr)
        if t:
            cur["transitions"].append({"label": t, "nu00": number(text(nu)),
                                       "nu00_text": text(nu),
                                       "notes": notes_of(tr) + notes_of(nu)})
    notes = {}
    for m in re.finditer(r'<a id="Dia(\d+)"[^>]*>.*?</a>(.*?)</td>\s*</tr>', page, re.S):
        notes[int(m.group(1))] = text(m.group(2))
    if not notes:   # alternative layout
        for m in re.finditer(r'id="Dia(\d+)".*?<td[^>]*>(.*?)</td>', page, re.S):
            notes[int(m.group(1))] = text(m.group(2))
    return {"caption": caption, "states": states, "notes": notes}


def main(argv):
    name, out = argv[1], argv[2]
    save = argv[argv.index("--save") + 1] if "--save" in argv else None
    if "--html" in argv:
        page = open(argv[argv.index("--html") + 1], encoding="utf-8", errors="replace").read()
        cid = None
    else:
        cid = name if re.fullmatch(r"C\d+", name) else find_id(name)
        page = get(f"{BASE}?ID={cid}&Units=SI&Mask=1000")
        if save:
            open(save, "w", encoding="utf-8").write(page)
    d = parse(page)
    d["nist_id"] = cid
    d["url"] = f"{BASE}?ID={cid}&Units=SI&Mask=1000" if cid else None
    json.dump(d, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(d["caption"], len(d["states"]), "states", len(d["notes"]), "notes")


if __name__ == "__main__":
    main(sys.argv)

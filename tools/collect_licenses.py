"""Copy the licence files of the bundled packages: collect_licenses.py OUTDIR"""
import importlib.metadata as md
import pathlib
import shutil
import sys

out = pathlib.Path(sys.argv[1])
lines = ["Third-party packages bundled with this executable", ""]
for name in ("numpy", "scipy", "pyqtgraph", "PySide6-Essentials", "shiboken6", "pyinstaller"):
    d = md.distribution(name)
    lic = ("LGPL-3.0" if name in ("PySide6-Essentials", "shiboken6") else None) or d.metadata.get("License-Expression") or (d.metadata.get("License") or "").split("\n")[0]
    lines.append(f"{name} {d.version}  {lic}")
    for f in d.files or []:
        if "Commercial" not in f.name and any(k in f.name.upper() for k in ("LICENSE", "LICENCE", "COPYING")) and f.suffix != ".py":
            dst = out / name / "_".join(f.parts[-2:])
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(d.locate_file(f), dst)
py = pathlib.Path(sys.base_prefix) / "LICENSE.txt"
if py.exists():
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(py, out / "Python_LICENSE.txt")
lines += [f"Python {sys.version.split()[0]}  PSF-2.0", "",
          "Qt and PySide6 are used under the GNU LGPL v3 as separate, replaceable shared libraries in _internal/PySide6.",
          "Licence texts: LGPL-3.0.txt and GPL-3.0.txt in this folder.",
          "Source code of Qt:      https://download.qt.io/official_releases/qt/",
          "Source code of PySide6: https://download.qt.io/official_releases/QtForPython/", "",
          "BOLOS (Py3bolos 1.2.0, https://github.com/NamihiraWangLAB/Py3bolos; original by",
          "A. Luque, https://github.com/aluque/bolos) is used under the GNU Library GPL v2.",
          "Its unmodified source is in _internal/diatomspec/_vendor/bolos and can be replaced there.",
          "Licence text: BOLOS_LGPL-2.0.txt in this folder."]
out.mkdir(parents=True, exist_ok=True)
shutil.copy(pathlib.Path(__file__).parents[1] / "diatomspec" / "_vendor" / "bolos" / "LICENSE.txt",
            out / "BOLOS_LGPL-2.0.txt")
for f in (pathlib.Path(__file__).parent / "licenses").glob("*.txt"):
    shutil.copy(f, out)
(out / "THIRD_PARTY.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))

"""Locate package data for source installs and PyInstaller frozen bundles.

PyInstaller onedir builds place collected files under ``sys._MEIPASS``
(typically the ``_internal`` folder next to the executable, or inside
``Contents/Frameworks`` for a macOS ``.app``).  ``tools/build_exe.ps1`` and
``tools/build_app.sh`` add ``diatomspec/data/...`` there via ``--add-data``,
so the same relative layout as a source checkout works when frozen.
"""
from __future__ import annotations

import pathlib
import sys


def package_dir() -> pathlib.Path:
    """Directory of the ``diatomspec`` package (source tree or frozen bundle)."""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            cand = pathlib.Path(meipass) / "diatomspec"
            if cand.is_dir():
                return cand
    return pathlib.Path(__file__).resolve().parent


def data_dir() -> pathlib.Path:
    """``diatomspec/data`` (``systems/``, ``atoms/``, ``coverage.json``, ``icon.png``)."""
    return package_dir() / "data"

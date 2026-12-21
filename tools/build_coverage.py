"""Where every built-in system emits: diatomspec/data/coverage.json.

    python tools/build_coverage.py

For each system the intervals of air wavelength (nm, steps of 1 nm) that hold a line of
at least 1 % of the strongest one (see systems.intervals).  The list of systems
in the GUI uses them to show only what lies in the measured range.  Run this again after
a change of data/systems or data/atoms (tests/test_picker.py checks the hashes).
"""
from __future__ import annotations

import json
import pathlib
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from diatomspec import systems                      # noqa: E402


def one(key):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return key, dict(hash=systems.data_hash(key),
                         nm=systems.intervals(systems.load_system(key)))


def main():
    keys = [s["key"] for s in systems.list_systems() if not s["user"]]
    with ProcessPoolExecutor(4) as ex:
        d = dict(ex.map(one, keys))
    lines = ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(d.items()))
    systems.COVERAGE.write_text("{\n" + lines + "\n}\n", encoding="utf-8", newline="\n")
    print(f"{len(d)} systems")


if __name__ == "__main__":
    main()

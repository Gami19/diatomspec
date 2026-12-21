"""Package data path resolution (source tree and frozen-bundle layout)."""
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

from diatomspec import atoms, paths, systems


class TestPaths(unittest.TestCase):
    def test_package_dir_is_diatomspec(self):
        p = paths.package_dir()
        self.assertTrue(p.is_dir())
        self.assertEqual(p.name, "diatomspec")
        self.assertTrue((p / "systems.py").is_file())
        self.assertTrue((p / "data" / "icon.png").is_file())

    def test_data_dir_has_systems_atoms_coverage_and_icon(self):
        d = paths.data_dir()
        self.assertTrue((d / "icon.png").is_file())
        self.assertTrue((d / "coverage.json").is_file())
        self.assertTrue((d / "systems" / "N2_SPS.toml").is_file())
        self.assertTrue((d / "atoms" / "Ar_I.csv").is_file())
        self.assertEqual(systems.DATA.resolve(), (d / "systems").resolve())
        self.assertEqual(systems.COVERAGE.resolve(), (d / "coverage.json").resolve())
        self.assertEqual(atoms.DATA.resolve(), (d / "atoms").resolve())

    def test_atoms_data_uses_data_dir(self):
        """atoms.DATA must follow paths.data_dir() (frozen .app / .exe safe)."""
        self.assertEqual(atoms.DATA, paths.data_dir() / "atoms")
        self.assertTrue((atoms.DATA / "H_I.csv").is_file())

    def test_systems_coverage_uses_data_dir(self):
        """systems.DATA / COVERAGE must follow paths.data_dir() (frozen .app / .exe safe)."""
        self.assertEqual(systems.DATA, paths.data_dir() / "systems")
        self.assertEqual(systems.COVERAGE, paths.data_dir() / "coverage.json")
        self.assertTrue(systems.COVERAGE.is_file())

    def test_frozen_meipass_layout(self):
        with mock.patch.object(sys, "frozen", True, create=True):
            with mock.patch.object(sys, "_MEIPASS", "/nonexistent/bundle", create=True):
                # Missing MEIPASS package dir falls back to source package_dir.
                self.assertEqual(paths.package_dir(), pathlib.Path(paths.__file__).resolve().parent)

        with mock.patch.object(sys, "frozen", True, create=True):
            with mock.patch.object(sys, "_MEIPASS", str(paths.package_dir().parent), create=True):
                # When MEIPASS contains diatomspec/, that directory is used.
                self.assertEqual(paths.package_dir().resolve(),
                                 pathlib.Path(paths.__file__).resolve().parent)
                # Same MEIPASS root yields data/atoms for atomic line CSVs.
                self.assertEqual(
                    (paths.data_dir() / "atoms").resolve(),
                    (pathlib.Path(paths.__file__).resolve().parent / "data" / "atoms").resolve(),
                )
                self.assertTrue((paths.data_dir() / "atoms" / "Ar_I.csv").is_file())

    def test_relpath_resolves_symlink_base(self):
        """Same contract as gui.session_state: resolve base before relpath (macOS /var)."""
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            real = d / "real"
            real.mkdir()
            (real / "data").mkdir()
            (real / "data" / "plasma.csv").write_text("1,2\n", encoding="utf-8")
            link = d / "link"
            link.symlink_to(real)
            resolved_file = str((link / "data" / "plasma.csv").resolve())
            # Unresolved symlink base must still yield a short relative path.
            rel = os.path.relpath(resolved_file, str(link.resolve()))
            self.assertEqual(rel, str(pathlib.Path("data") / "plasma.csv"))
            # Without resolving base, relpath can escape through the real path.
            bad = os.path.relpath(resolved_file, str(link))
            if bad != rel:
                self.assertTrue(bad.startswith(".." + os.sep) or "real" in bad)


if __name__ == "__main__":
    unittest.main()

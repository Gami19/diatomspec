"""Package data path resolution (source tree and frozen-bundle layout)."""
import pathlib
import sys
import unittest
from unittest import mock

from diatomspec import paths, systems


class TestPaths(unittest.TestCase):
    def test_package_dir_is_diatomspec(self):
        p = paths.package_dir()
        self.assertTrue(p.is_dir())
        self.assertEqual(p.name, "diatomspec")
        self.assertTrue((p / "systems.py").is_file())
        self.assertTrue((p / "data" / "icon.png").is_file())

    def test_data_dir_has_systems_and_icon(self):
        d = paths.data_dir()
        self.assertTrue((d / "icon.png").is_file())
        self.assertTrue((d / "systems" / "N2_SPS.toml").is_file())
        self.assertEqual(systems.DATA.resolve(), (d / "systems").resolve())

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


if __name__ == "__main__":
    unittest.main()

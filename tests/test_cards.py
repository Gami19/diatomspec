"""Cards of the user: files, line tables, use in the calculations."""
import os
import pathlib
import tempfile
import tomllib
import unittest
from unittest import mock

import numpy as np

from diatomspec import cards, fit, identify, systems
from diatomspec.cli import compute_rows
from diatomspec.spectrum import air_to_vac, convolve_lines

LINES = [dict(wavelength=763.511, intens=25000, Aki=2.45e7, Ek=106237.55, g_k=5, label="2p6"),
         dict(wavelength=811.531, intens=35000, Aki=3.31e7, Ek=105462.76, g_k=7, label="2p9"),
         dict(wavelength=750.387, intens=20000, Aki=4.45e7, Ek=108722.62, g_k=1, label="2p1")]


class CardFolder(unittest.TestCase):
    """Every test has an empty card folder."""
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = pathlib.Path(d.name)
        p = mock.patch.dict(os.environ, DIATOMSPEC_CARDS=str(self.dir / "cards"))
        p.start()
        self.addCleanup(p.stop)


class TestCards(CardFolder):
    def test_save_list_rename_delete(self):
        n = len(systems.list_systems())
        k = cards.save(cards.new_atom('My "lamp" / アルゴン', "Ar I", LINES, source="ノート p.3"))
        self.assertTrue(cards.is_user(k))
        lst = systems.list_systems()
        self.assertEqual(len(lst), n + 1)
        d = lst[-1]
        self.assertEqual((d["key"], d["name"], d["kind"], d["user"], d["enabled"], d["source"]),
                         (k, 'My "lamp" / アルゴン', "atom", True, True, "ノート p.3"))
        self.assertLess(d["range"][0], 750.4)
        self.assertGreater(d["range"][1], 811.5)
        self.assertEqual(identify.short_name(k), "My lamp アルゴン")
        k2 = cards.save(cards.new_atom('My "lamp" / アルゴン', "Ar I", LINES))   # same name
        self.assertNotEqual(k, k2)
        cards.set_enabled(k2, False)
        self.assertEqual([q["key"] for q in systems.list_systems() if not q["enabled"]], [k2])
        self.assertTrue(systems.simulate(k2, fwhm=0.2)["lines"])         # still loads by key
        cfg = cards.load(k2)
        cfg["system"]["name"] = "Second"
        k3 = cards.save(cfg, k2)                                         # renamed: stays out
        self.assertEqual(k3, "user-Second")
        self.assertEqual(cards.switched_off(), {k3})
        with self.assertRaises(KeyError):
            cards.load(k2)
        self.assertEqual(cards.save(cfg, k3), k3)
        cards.delete(k3)
        self.assertEqual(cards.switched_off(), set())
        self.assertEqual(len(systems.list_systems()), n + 1)
        for bad in ("user-", "user-../x", "user-nothing"):
            with self.assertRaises(KeyError):
                systems.load_system(bad)

    def test_built_in_can_be_taken_out(self):
        cards.set_enabled(["W_I", "OH_AX"], False)
        self.assertEqual({q["key"] for q in systems.list_systems() if not q["enabled"]},
                         {"W_I", "OH_AX"})
        cards.set_enabled("OH_AX", True)
        self.assertEqual(cards.switched_off(), {"W_I"})
        (cards.folder() / cards.STATE).write_text("broken", encoding="utf-8")
        self.assertEqual(cards.switched_off(), set())

    def test_toml_round_trip(self):
        cfg = {"system": {"name": 'a"b\\c\n\t\x7f日本', "notes": ["x", "y"], "empty": []},
               "states": {"X": {"levels": {"0": {"T": 0.0, "D": 1.9e-3, "big": 1e22}}}},
               "日本 語": {"ok": True, "n": -3}, "lines": [{"a": 1.0, "b": "c"}, {"a": 2}]}
        self.assertEqual(tomllib.loads(cards.dumps(cfg)), cfg)

    def test_same_as_built_in(self):
        """A copy of a built-in list gives the same lines and intensities."""
        cfg = cards.embed_lines(systems.load_system("Ar_I"))
        cfg["system"]["name"] = "copy"
        k = cards.save(cfg)
        a, b = fit.system_component("Ar_I").lines, fit.system_component(k).lines
        self.assertEqual(len(a), len(b))
        self.assertLess(np.abs(a.nu - b.nu).max(), 1e-6)
        np.testing.assert_allclose(a.intensity("emission", 9000.0), b.intensity("emission", 9000.0))
        self.assertEqual(list(a.label), list(b.label))

    def test_units(self):
        ev = [dict(q, Ek=q["Ek"] / cards.EV, wavelength=float(air_to_vac(q["wavelength"])))
              for q in LINES]
        a = compute_rows(cards.new_atom("a", "Ar I", LINES))[1]
        b = compute_rows(cards.new_atom("b", "Ar I", ev, wavelength="vacuum", energy_unit="eV"))[1]
        for p, q in zip(a, b):
            self.assertAlmostEqual(p["lambda_air_nm"], q["lambda_air_nm"], places=6)
            self.assertAlmostEqual(p["E_u"], q["E_u"], places=4)
        # Lyman alpha: only a vacuum wavelength, drawn on the vacuum axis
        c = cards.new_atom("Ly", "H I", [dict(wavelength=121.567, intens=1)], wavelength="vacuum")
        self.assertEqual(c["simulation"]["spectrum"]["axis"], "wavelength_vac")
        self.assertEqual(compute_rows(c)[1][0]["lambda_vac_nm"], 121.567)

    def test_checks(self):
        def result(lines, **kw):
            return cards.check_lines(cards.new_atom("x", "x", lines, **kw)["atom"])
        self.assertEqual(result(LINES), ([], []))
        self.assertTrue(result([])[0])
        self.assertTrue(result([dict(wavelength=-5.0, intens=1)])[0])
        self.assertTrue(result([dict(wavelength=500.0)])[0])                     # no intensity
        self.assertTrue(result([dict(wavelength=121.6, intens=1)])[0])           # air below 185 nm
        self.assertTrue(result([dict(wavelength=500.0, intens=float("nan"))])[0])
        err, warn = result([dict(q, Ek=q["Ek"] / cards.EV) for q in LINES])      # eV given as cm-1
        self.assertFalse(err)
        self.assertIn("単位", warn[0])
        err, warn = result([dict(LINES[0], Ei=5000.0)])
        self.assertIn("E_k − E_i", warn[0])
        err, warn = result(LINES + [dict(wavelength=700.0, intens=5)], intensity="boltzmann")
        self.assertIn("1 本は", warn[0])
        # the default way of the intensities follows the data
        self.assertEqual(cards.new_atom("x", "x", LINES)["atom"]["intensity"], "boltzmann")
        self.assertEqual(cards.new_atom("x", "x", [dict(wavelength=500.0, intens=1)])
                         ["atom"]["intensity"], "nist")
        with self.assertRaises(ValueError):
            cards.save(cards.new_atom("  ", "x", LINES))
        self.assertEqual(cards.files(), [])

    def test_tables(self):
        r = cards.parse_table("500.1, 10\n501.2, 20\n")
        self.assertEqual(r["lines"], [dict(wavelength=500.1, intens=10), dict(wavelength=501.2, intens=20)])
        self.assertFalse(r["header"])
        r = cards.parse_table("波長 (nm)\t相対強度\tA係数\tEk (eV)\tgk\t遷移\n"
                              "763.511\t25000\t2.45e7\t13.17\t5\t2p6\n\t1\n")
        self.assertEqual(r["lines"], [dict(wavelength=763.511, intens=25000, Aki=2.45e7, Ek=13.17,
                                           g_k=5, label="2p6")])
        self.assertEqual((r["energy_unit"], r["wavelength"], r["skipped"]), ("eV", "air", 1))
        # output of NIST ASD: quoted fields, observed or Ritz wavelength, marks at the numbers
        r = cards.parse_table(
            'obs_wl_vac(nm)\tunc_obs_wl\tritz_wl_vac(nm)\tunc_ritz_wl\tintens\tAki(s^-1)\tAcc\t'
            'Ei(cm-1)\tEk(cm-1)\tconf_i\tterm_i\tJ_i\tconf_k\tterm_k\tJ_k\tg_i\tg_k\tType\n'
            '"656.4"\t"0.1"\t""\t""\t"500h"\t4.4e+07\tAAA\t"82258.9"\t"[97492.3]"\t"2"\t""\t""\t'
            '"3p"\t"2P*"\t"3/2"\t8\t18\t\n'
            '""\t""\t"486.27"\t""\t""\t8.4e+06\tAAA\t"82258.9"\t"102823.8"\t"2"\t""\t""\t"4"\t""\t""\t8\t32\t\n')
        self.assertEqual(r["wavelength"], "vacuum")
        self.assertEqual(r["lines"][0], dict(wavelength=656.4, intens=500, Aki=4.4e7, Ek=97492.3,
                                             g_k=18, Ei=82258.9, label="3p 2P* J=3/2 → 2"))
        self.assertEqual(r["lines"][1]["wavelength"], 486.27)
        r = cards.parse_table("wavelength (Å);intensity\n5000.5;3\n")
        self.assertEqual(r["lines"], [dict(wavelength=500.05, intens=3)])
        for bad in ("", "abc\ndef\n", "wavelength,int\nx,1\n"):
            with self.assertRaises(ValueError):
                cards.parse_table(bad)
        p = self.dir / "sjis.csv"
        p.write_bytes("波長,相対強度\n500,1\n".encode("cp932"))
        self.assertEqual(len(cards.read_table(p)["lines"]), 1)

    def test_import_export(self):
        for key in ("OH_AX", "He_I"):
            p = self.dir / f"{key}.toml"
            cards.export_card(key, p)
            k = cards.import_card(p)
            a, b = fit.system_component(key).lines, fit.system_component(k).lines
            np.testing.assert_allclose(a.intensity("emission", 3000.0, 3000.0),
                                       b.intensity("emission", 3000.0, 3000.0))
        for text in ("not toml", "[x]\na = 1\n", (self.dir / "OH_AX.toml").read_text(encoding="utf-8")
                     .replace('upper = "A"', 'upper = "Q"')):
            p = self.dir / "bad.toml"
            p.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                cards.import_card(p)
        self.assertEqual(len(cards.files()), 2)
        (cards.folder() / "broken.toml").write_text("x = [", encoding="utf-8")
        broken = []
        lst = systems.list_systems(broken)                  # a broken file stops nothing
        self.assertEqual(sum(q["user"] for q in lst), 2)
        self.assertEqual([p.name for p, _ in broken], ["broken.toml"])

    def test_identify_and_fit(self):
        """Cards with only wavelengths and relative intensities work as candidates."""
        k = cards.save(cards.new_atom("Lamp", "Ar I", [{"wavelength": q["wavelength"],
                                                        "intens": q["intens"]} for q in LINES]))
        c = fit.system_component(k)
        x, y = convolve_lines(c.lines.pos["wavelength_air"], c.lines.intensity("emission", 5000.0),
                              740, 830, 0.05, "gaussian", 0.3)
        y = y / y.max() + 0.01 + 0.002 * np.random.default_rng(1).standard_normal(len(x))
        for refine in (False, True):
            r = identify.identify(x, y, [k, "Kr_I"], 0.3, refine=refine)
            self.assertEqual([q.key for q in r.candidates if q.detected], [k])
            self.assertEqual(len(r.peaks), 3)
            self.assertTrue(all(p.identified and p.best().key == k for p in r.peaks))
        res = fit.fit_systems(x, y, [k], fwhm=0.3)
        self.assertLess(res.rms, 0.004)


if __name__ == "__main__":
    unittest.main()

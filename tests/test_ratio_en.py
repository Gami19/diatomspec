"""E/N from the intensity ratio FNS(0,0)/SPS(0,2) (diatomspec.ratio_en).

The cross sections here are made up (shapes only); they test the method, not the
numbers of any database."""
import pathlib
import tempfile
import unittest

import numpy as np

from diatomspec import ratio_en, transport
from tests.test_transport import block


def toy_air(d, by_v=False):
    """N2 with C3 excitation (total, or v'=0..2) and N2+(B2SIGMA) ionization; O2 with
    attachment.  Made-up values."""
    e = [0, 1, 10, 100, 1000]
    t = block("ELASTIC", "N2", 1.95e-5, [(x, 1e-19) for x in e])
    c = [(11.03, 0), (14, 3e-21), (20, 1.5e-21), (100, 3e-22), (1000, 3e-23)]
    if by_v:
        for v, f in enumerate((0.55, 0.3, 0.11)):
            t += block("EXCITATION", f"N2 -> N2(C3,v={v})", 11.03 + 0.25 * v,
                       [(x + 0.25 * v if s == 0 else x, s * f) for x, s in c])
    else:
        t += block("EXCITATION", "N2 -> N2(C3)", 11.03, c)
    t += block("IONIZATION", "N2 -> N2^+", 15.6,
               [(15.6, 0), (20, 4e-21), (60, 2e-20), (200, 2.5e-20), (1000, 1.2e-20)])
    t += block("IONIZATION", "N2 -> N2^+(B2SIGMA)", 18.8,
               [(18.8, 0), (25, 3e-22), (60, 1.5e-21), (200, 2e-21), (1000, 1e-21)])
    t += block("ELASTIC", "O2", 1.7e-5, [(x, 8e-20) for x in e])
    t += block("ATTACHMENT", "O2 -> O^-", None, [(0, 0), (4, 0), (6.5, 1.3e-22), (9, 0), (1000, 0)])
    p = pathlib.Path(d) / ("air_v.txt" if by_v else "air.txt")
    p.write_text("Made-up cross sections for the tests\n\n" + t, encoding="utf-8")
    return p


def toy_levels(d):
    """Single vibrational levels, written with "PROCESS:" on the line of the species
    (a form seen in files made by hand).  Made-up values."""
    t = ""
    for v, f in enumerate((0.5, 0.3, 0.1)):
        t += (f"EXCITATION\nPROCESS: N2 -> N2(C3), v={v}\n  11.25 / threshold energy\n"
              f"COMMENT: made up\n-----\n11.0 0\n14 {3e-21 * f:g}\n100 {3e-22 * f:g}\n-----\n\n")
    t += ("IONIZATION\nPROCESS: N2 -> N2+(B2), v=0\n  18.8 / threshold energy\n-----\n"
          "18.8 0\n60 1.2e-21\n1000 8e-22\n-----\n")
    p = pathlib.Path(d) / "levels.txt"
    p.write_text(t, encoding="utf-8")
    return p


class TestRatioEN(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as d:
            cls.cs = transport.read_cross_sections(toy_air(d))
            cls.cs_v = transport.read_cross_sections(toy_air(d, by_v=True))
        cls.en = transport.en_range(80, 3000, 16)
        cls.res = transport.solve(cls.cs, {"N2": 0.8, "O2": 0.2}, cls.en)
        cls.res_n2 = transport.solve(cls.cs, {"N2": 1}, cls.en)

    def test_franck_condon(self):
        c, b = ratio_en.franck_condon()
        self.assertAlmostEqual(c[0], 0.54, delta=0.02)
        self.assertAlmostEqual(c[1], 0.31, delta=0.02)
        self.assertAlmostEqual(b[0], 0.88, delta=0.02)
        self.assertLess(abs(c.sum() - 1), 0.01)

    def test_sources(self):
        s = ratio_en.find_sources(self.res)
        self.assertEqual(sorted(s), ["k_B0", "k_C0", "k_C1", "k_C2"])
        self.assertTrue(all(x.index is not None for x in s.values()))
        self.assertAlmostEqual(s["k_C1"].factor, ratio_en.franck_condon()[0][1])
        res = transport.solve(self.cs_v, {"N2": 1}, [300.0])
        s = ratio_en.find_sources(res)
        self.assertEqual([s[f"k_C{v}"].factor for v in range(3)], [1.0, 1.0, 1.0])
        self.assertEqual(len({s[f"k_C{v}"].index for v in range(3)}), 3)

    def test_lifetimes(self):
        """Effective lifetimes at 300 K, 101.325 kPa with the default constants: about
        50 ps and 3 ns in N2; the C state is quenched by O2 to about 0.6 ns in air."""
        n2 = ratio_en.calibration(self.res_n2)
        air = ratio_en.calibration(self.res)
        self.assertAlmostEqual(n2.tau_B0 * 1e12, 50, delta=3)
        self.assertAlmostEqual(n2.tau_C0 * 1e9, 3.05, delta=0.1)
        self.assertAlmostEqual(air.tau_C0 * 1e9, 0.60, delta=0.03)

    def test_curve_and_inversion(self):
        cal = ratio_en.calibration(self.res)
        self.assertTrue(np.all(np.diff(cal.R) > 0))
        self.assertTrue(np.all(cal.R_lower < cal.R) and np.all(cal.R < cal.R_upper))
        a, b = cal.paris["mid"]
        self.assertGreater(b, 0)
        # back to E/N: the curve gives its own points back
        en, lo, hi = cal.en_from_ratio(cal.R[7])
        self.assertAlmostEqual(en / cal.en[7], 1, delta=1e-6)
        self.assertLess(lo, en)
        self.assertGreater(hi, en)
        self.assertTrue(np.isnan(cal.en_from_ratio(cal.R[0] / 10)[0]))
        mid, _, _ = cal.en_from_ratio(cal.R[[3, 9]])
        np.testing.assert_allclose(mid, cal.en[[3, 9]], rtol=1e-6)
        # photon counting: the ratio of photon energies is left out
        ph = ratio_en.calibration(self.res, units="photon")
        np.testing.assert_allclose(ph.R / cal.R, ratio_en.LAMBDA_FNS00 / ratio_en.LAMBDA_SPS02)
        # the cascade raises the SPS(0,2) emission, so the ratio is lower with it
        no = [c if not c.key.startswith("kv") else ratio_en.Constant(c.key, c.label, c.unit, 0, 0, 0)
              for c in ratio_en.default_constants()]
        self.assertTrue(np.all(ratio_en.calibration(self.res, no).R > cal.R))
        # higher pressure: more quenching of C than of B+? -- the ratio changes
        hp = ratio_en.calibration(self.res, pressure=2 * 101325.0)
        self.assertFalse(np.allclose(hp.R, cal.R))

    def test_levels_outside_the_solver(self):
        with tempfile.TemporaryDirectory() as d:
            lv = transport.read_cross_sections(toy_levels(d))
        self.assertEqual([b.target for b in lv.blocks], ["N2"] * 4)
        self.assertEqual(lv.blocks[0].product, "N2(C3), v=0")
        infos = [i for v in lv.file_issues.values() for i in v]
        self.assertTrue(infos and all(i.level == "info" for i in infos))
        s = ratio_en.find_sources(self.res, lv)
        self.assertTrue(all(x.rate is not None and x.index is None for x in s.values()))
        # the EEDF integral equals the solver's rate for a process inside the solver
        i = next(k for k, c in enumerate(self.res.collisions) if c.product == "N2(C3)")
        blk = next(b for b in self.cs.blocks if b.product == "N2(C3)")
        np.testing.assert_allclose(ratio_en.eedf_rate(self.res, blk.data), self.res.rates[:, i],
                                   rtol=2e-3)
        cal = ratio_en.calibration(self.res, levels=lv)
        self.assertTrue(any("ボルツマン方程式には入れていません" in n for n in cal.notes))
        self.assertFalse(np.allclose(cal.R, ratio_en.calibration(self.res).R))

    def test_paris_fit(self):
        en = np.linspace(100, 1000, 20)
        a, b = ratio_en.fit_paris(en, 3.0 * np.exp(-103 * en ** -0.5))
        self.assertAlmostEqual(a, 3.0, places=6)
        self.assertAlmostEqual(b, 103.0, places=6)

    def test_lag_correction(self):
        """A step of the excitation seen through the two lifetimes: the corrected ratio
        is the steady one at once, the plain ratio overshoots."""
        cal = ratio_en.calibration(self.res)
        t = np.linspace(0, 10, 4001)
        dt = t[1] - t[0]

        def lag(tau):
            out, s = np.zeros_like(t), (t > 2).astype(float)
            for i in range(1, len(t)):
                out[i] = out[i - 1] + dt * (s[i - 1] - out[i - 1]) / tau
            return out
        r_true = cal.R[8]
        f, s = lag(cal.tau_B0 * 1e9) * r_true, lag(cal.tau_C0 * 1e9)
        r, mid, lo, hi = ratio_en.en_series(cal, t, f, s, correct=True)
        k = np.searchsorted(t, 2.3)
        self.assertAlmostEqual(r[k] / r_true, 1, delta=0.01)
        self.assertAlmostEqual(mid[k] / cal.en[8], 1, delta=0.01)
        r0, *_ = ratio_en.en_series(cal, t, f, s, correct=False)
        self.assertGreater(r0[k] / r_true, 1.3)

    def test_window_ratio_and_files(self):
        x = np.linspace(375, 395, 2001)
        y = 10 + 50 * np.exp(-((x - 391.1) / 0.2) ** 2) + 100 * np.exp(-((x - 380.1) / 0.2) ** 2)
        r, a, c = ratio_en.window_ratio(x, y)
        self.assertAlmostEqual(r, 0.5, delta=0.01)
        cal = ratio_en.calibration(self.res)
        with tempfile.TemporaryDirectory() as d:
            p = ratio_en.save_calibration_csv([cal, ratio_en.calibration(self.res_n2)],
                                              pathlib.Path(d) / "c.csv")
            text = p.read_text(encoding="utf-8-sig")
            self.assertIn("R lower", text)
            self.assertIn("a=", text)
            q = pathlib.Path(d) / "s.csv"
            q.write_text("t (ns),FNS,SPS\n0,1,2\n1,2,4\n2,3,5\n", encoding="utf-8")
            t, f, s, head = ratio_en.read_series(q)
            np.testing.assert_allclose(s, [2, 4, 5])
            self.assertEqual(head[0], "t (ns)")
            # the command line
            src = toy_air(d)
            ratio_en.main([str(src), "--mix", "N2=0.8", "O2=0.2", "--en", "100", "2000",
                           "--points", "8", "--ratio", "0.001", "--out", str(pathlib.Path(d) / "o.csv"),
                           "--series", str(q), "--series-out", str(pathlib.Path(d) / "e.csv")])
            self.assertTrue((pathlib.Path(d) / "o.csv").exists())
            self.assertTrue((pathlib.Path(d) / "e.csv").exists())

    def test_missing_processes(self):
        with tempfile.TemporaryDirectory() as d:
            from tests.test_transport import toy_file
            cs = transport.read_cross_sections(toy_file(d))
        res = transport.solve(cs, {"X": 1}, [100.0, 300.0])
        with self.assertRaises(ValueError):
            ratio_en.calibration(res)


if __name__ == "__main__":
    unittest.main()

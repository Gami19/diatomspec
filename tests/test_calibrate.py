"""Calibration against synthetic spectra with a known axis error, width and response."""
import pathlib
import tempfile
import unittest

import numpy as np

from diatomspec import calibrate as cal, fit

COMPS = {}


def axis_error(x):
    """nm to add to the distorted axis x"""
    t = (x - 380) / 45
    return -0.03 - 0.05 * t - 0.015 * t ** 2


def log_response(lam):
    t = (lam - 380) / 45
    return -0.35 * t - 0.25 * t ** 2


def gauss(x, p, w):
    return np.exp(-4 * np.log(2) * ((x - p) / w) ** 2)


class TestCalibrate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        comps = [fit.system_component(k) for k in ("N2_SPS", "N2p_FNS")]
        cls.keys = [fit.Component(c.name, c.lines, vib="free") for c in comps]
        cls.x = np.arange(327, 432, 0.026)               # axis as read from the instrument
        true = cls.x + axis_error(cls.x)
        grid = fit._Grid(320, 440, 0.005)
        y = 0
        for c, T, Tv, a in zip(comps, (400, 450), (3000, 4000), (1, 0.3)):
            s = grid.broaden(grid.sticks(grid.locate(c.lines.pos["wavelength_air"]),
                                         c.lines.intensity(T_rot=T, T_vib=Tv)), 0.18, 0)
            y = y + a * s / s.max()
        cls.y = 5500 + 40000 * np.interp(true, grid.x, y) * np.exp(log_response(true))
        cls.y += np.random.default_rng(1).normal(0, 100, len(cls.x))

    def test_axis_and_response(self):
        p = cal.wavelength_from_bands(self.x, self.y, self.keys, 0.2)
        q = (self.x > 338) & (self.x < 427)
        np.testing.assert_allclose(p(self.x)[q], axis_error(self.x)[q], atol=0.004)
        self.assertGreaterEqual(len(p.points), 7)

        xc = self.x + p(self.x)
        s = cal.sensitivity_from_bands(xc, self.y, self.keys, 0.2)
        lam = np.linspace(s.lo, s.hi, 50)
        d = s(lam) - log_response(lam)
        self.assertLess(np.ptp(d), 0.12)                 # shape within +-6 %
        self.assertAlmostEqual(float(s(np.linspace(s.lo, s.hi, 500)).max()), 0, delta=1e-3)

        c = cal.Calibration(0.18, p, s, "test")
        with tempfile.TemporaryDirectory() as d:
            f = pathlib.Path(d) / "c.json"
            c.save(f)
            back = cal.Calibration.load(f)
            f.write_text("[1]", encoding="utf-8")
            with self.assertRaises(ValueError):
                cal.Calibration.load(f)
        x1, y1 = c.apply(self.x, self.y)
        np.testing.assert_allclose(back.apply(self.x, self.y), (x1, y1))
        r = fit.fit_spectrum(x1, y1, self.keys, fwhm=0.2, baseline=1)
        self.assertAlmostEqual(r.components[0].T_rot, 400, delta=10)
        self.assertAlmostEqual(r.fwhm, 0.18, delta=0.003)

    def test_band_selection(self):
        """A band made too strong (as by an overlap) spoils the curve until it is left out."""
        bad = self.y + 8000 * gauss(self.x, 375.0, 0.5)       # on N2_SPS (1,3)
        xc = self.x + axis_error(self.x)
        auto = cal.sensitivity_from_bands(xc, bad, self.keys, 0.2, degree=2, select="strength")
        names = {b["name"]: b for b in auto.bands}
        self.assertTrue(names["N2_SPS (1,3)"]["used"])
        self.assertGreater(auto.rms, 0.2)
        self.assertTrue(all(b["group"] == f"{b['system']} v'={b['v']}" for b in auto.bands))
        self.assertTrue({"weak", "overlap", "outside"} & {b["reason"] for b in auto.bands})
        # automatic mode finds the band itself (v'=1 has more than two bands)
        found = cal.sensitivity_from_bands(xc, bad, self.keys, 0.2, degree=2)
        f = {b["name"]: b for b in found.bands}
        self.assertEqual(f["N2_SPS (1,3)"]["reason"], "outlier")
        self.assertEqual([b["name"] for b in found.bands if b["reason"] == "outlier"],
                         ["N2_SPS (1,3)"])
        self.assertTrue(any(n.startswith("外れ値") for n in found.notes))
        self.assertLess(found.rms, 0.1)
        lam = np.linspace(found.lo, found.hi, 50)
        self.assertLess(np.ptp(found(lam) - log_response(lam)), 0.12)
        # clean data: nothing is thrown away
        clean = cal.sensitivity_from_bands(xc, self.y, self.keys, 0.2, degree=2)
        self.assertFalse([b for b in clean.bands if b["reason"] == "outlier"])
        # a progression of two bands cannot tell which band is wrong: it goes as a whole
        two = [dict(b) for b in clean.bands]
        k = next(i for i, b in enumerate(two) if b["name"] == "N2p_FNS (0,0)")
        two[k]["ln_ratio"] += 0.6
        out = cal.drop_outliers(two, 2)
        gone = sorted(b["name"] for b in out.bands if b["reason"] == "outlier")
        self.assertEqual(gone, sorted(b["name"] for b in clean.bands
                                      if b["group"] == "N2p_FNS v'=0" and b["used"]))
        # the curve alone, without fitting the spectrum again
        quick = cal.fit_response([dict(b, selected=b["selected"] and b["name"] != "N2_SPS (1,3)")
                                  for b in auto.bands], 2)
        q = {b["name"]: b for b in quick.bands}
        self.assertFalse(q["N2_SPS (1,3)"]["used"])
        self.assertEqual(q["N2_SPS (1,3)"]["reason"], "unselected")
        self.assertIsNotNone(q["N2_SPS (1,3)"]["residual"])    # still shown against the curve
        self.assertLess(quick.rms, 0.1)                   # from 0.3
        full = cal.sensitivity_from_bands(xc, bad, self.keys, 0.2, degree=2,
                                          exclude=["N2_SPS (1,3)"])
        lam = np.linspace(full.lo, full.hi, 50)
        self.assertLess(np.ptp(full(lam) - quick(lam)), 0.03)
        self.assertLess(np.ptp(full(lam) - log_response(lam)), 0.12)
        self.assertEqual({b["name"]: b["reason"] for b in full.bands}["N2_SPS (1,3)"], "excluded")
        # whole progressions
        only = cal.sensitivity_from_bands(xc, self.y, self.keys, 0.2, degree=2,
                                          use=["N2_SPS v'=0"])
        self.assertEqual({p["group"] for p in only.points}, {"N2_SPS v'=0"})
        self.assertTrue(all(b["reason"] in ("unselected", "weak", "overlap", "outside")
                            for b in only.bands if b["group"] != "N2_SPS v'=0"))
        lam = np.linspace(only.lo, only.hi, 50)
        self.assertLess(np.ptp(only(lam) - log_response(lam)), 0.15)
        none = [dict(b, selected=b["name"] == "N2_SPS (0,0)") for b in only.bands]
        with self.assertRaises(ValueError):
            cal.fit_response(none)
        # the selection is kept in the calibration file
        with tempfile.TemporaryDirectory() as d:
            f = pathlib.Path(d) / "c.json"
            cal.Calibration(sensitivity=quick).save(f)
            back = cal.Calibration.load(f).sensitivity
            self.assertEqual([b["selected"] for b in back.bands],
                             [b["selected"] for b in quick.bands])
            again = cal.fit_response(back.bands, 2)
            np.testing.assert_allclose(again.coef, quick.coef)

    def test_response_needs_two_bands_of_one_level(self):
        m = (self.x > 355) & (self.x < 360)
        with self.assertRaises(ValueError):
            cal.sensitivity_from_bands(self.x[m], self.y[m], self.keys[:1], 0.2)

    def test_lamp(self):
        y = 3000 + np.random.default_rng(2).normal(0, 30, len(self.x))
        for r, a in ((334.1484, 4000), (365.0153, 55000), (365.4836, 19000), (366.3279, 14000),
                     (404.6563, 55000), (407.7837, 6000)):
            y += a * gauss(self.x + axis_error(self.x), r, 0.17)
        r = cal.fit_lamp(self.x, y)
        self.assertEqual(len(r.lines), 6)
        self.assertAlmostEqual(r.fwhm, 0.17, delta=0.003)
        p = r.wavelength(2)
        np.testing.assert_allclose([p(q.measured) for q in r.lines],
                                   [axis_error(q.measured) for q in r.lines], atol=0.004)
        flat = cal.fit_lamp(self.x, np.minimum(y, 40000))
        bad = [q.reference for q in flat.lines if not q.good]
        self.assertIn(365.0153, bad)
        self.assertIn(404.6563, bad)
        with self.assertRaises(ValueError):
            cal.fit_lamp(self.x, 3000 + np.random.default_rng(2).normal(0, 30, len(self.x)))

    def test_lamp_selection(self):
        y = 3000 + np.random.default_rng(3).normal(0, 30, len(self.x))
        for r, a, w in ((334.1484, 4000, 0.15), (365.0153, 30000, 0.17), (365.4836, 19000, 0.17),
                        (366.3279, 14000, 0.17), (404.6563, 30000, 0.20), (407.7837, 6000, 0.20)):
            y += a * gauss(self.x, r, w)
        r = cal.fit_lamp(self.x, y)
        q = {l.reference: l for l in r.lines}
        self.assertEqual(q[366.3279].reason, "overlap")
        self.assertFalse(q[366.3279].good)
        auto = r.used
        self.assertEqual(len(auto), 5)
        # only the two lines near 405 nm: their width
        r.select(use=[404.66, 407.78])
        self.assertEqual(r.used, [404.6563, 407.7837])
        self.assertAlmostEqual(r.fwhm, 0.20, delta=0.004)
        self.assertEqual(len(r.wavelength(1).points), 2)
        with self.assertRaises(ValueError):
            r.wavelength(2)
        # an automatically excluded line can be added; the notes say so
        r.select(include=[366.33], exclude=[334.15])
        self.assertIn(366.3279, r.used)
        self.assertNotIn(334.1484, r.used)
        self.assertTrue(any("重なり" in n for n in r.notes))
        r.select()
        self.assertEqual(r.used, auto)
        with self.assertRaises(ValueError):
            r.select(use=[])
        with self.assertRaises(ValueError):
            r.select(exclude=[500.0])
        # command line: the choice is stored with the calibration
        with tempfile.TemporaryDirectory() as d:
            f, out = pathlib.Path(d) / "hg.csv", pathlib.Path(d) / "c.json"
            np.savetxt(f, np.column_stack([self.x, y]), delimiter=",")
            self.assertEqual(cal.main([
                "--lamp", str(f), "--lamp-exclude", "334.15", "365.02",
                "--sensitivity-degree", "0", "--save", str(out)]), 0)
            c = cal.Calibration.load(out)
        self.assertEqual(c.lamp_lines, [365.4836, 404.6563, 407.7837])

    def test_einstein_coefficients(self):
        """Branching ratios of the line lists against Gilmore et al. (1992)."""
        table = {0: {(0, 0): 1.31e7, (0, 1): 8.84e6, (0, 2): 3.56e6, (1, 0): 1.19e7,
                     (1, 2): 5.54e6, (1, 3): 4.93e6, (1, 4): 2.43e6},
                 1: {(0, 0): 1.14e7, (1, 0): 5.76e6, (1, 1): 4.03e6}}
        for k, bands in table.items():
            L = self.keys[k].lines
            first = {(r["v_u"], r["v_l"]): r["R2"] * r["wavenumber"] ** 3
                     for r in L.rows if r["J_u"] < 2}
            scale = first[0, 0] / bands[0, 0]
            for b, A in bands.items():
                self.assertAlmostEqual(first[b] / scale / A, 1, delta=0.03, msg=str(b))


if __name__ == "__main__":
    unittest.main()

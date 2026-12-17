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

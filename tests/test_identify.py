"""Peak identification (identify.py) on synthetic spectra."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from diatomspec import fit, identify
from diatomspec.spectrum import convolve_lines


def synthetic(truth, lo=300, hi=860, fwhm=0.3, shift=0.15, noise=0.003, seed=2):
    rng = np.random.default_rng(seed)
    x = np.arange(lo, hi, fwhm / 6)
    y = np.full_like(x, 0.02)
    for k, (tr, tv, a) in truth.items():
        c = fit.system_component(k)
        gx, gy = convolve_lines(c.lines.pos["wavelength_air"] + shift,
                                c.lines.intensity("emission", tr, tv, units=c.units),
                                lo, hi, 0.01, "gaussian", fwhm)
        y += a * np.interp(x, gx, gy) / gy.max()
    return x, y + noise * rng.standard_normal(len(x))


class TestFindPeaks(unittest.TestCase):
    def test_positions_and_noise(self):
        rng = np.random.default_rng(0)
        x = np.arange(0, 100, 0.05)
        centres = [20.013, 45.5, 70.27]
        y = sum(h * np.exp(-4 * np.log(2) * ((x - c) / 0.3) ** 2) for c, h in zip(centres, (1, 0.2, 0.05)))
        y = y + 0.002 * rng.standard_normal(len(x))
        peaks, s = identify.find_peaks(x, y, 0.3, min_snr=5)
        self.assertEqual(len(peaks), 3)
        for (p, _, snr), c in zip(peaks, centres):
            self.assertLess(abs(p - c), 0.01)
            self.assertGreater(snr, 5)
        self.assertAlmostEqual(s / 0.002, 1, delta=0.2)


class TestIdentify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.truth = {"N2_SPS": (400, 3000, 1.0), "Ar_I": (9000, 9000, 0.8), "H_I": (9000, 9000, 0.3)}
        cls.x, cls.y = synthetic(cls.truth)
        cls.decoys = ["Ne_I", "He_I", "N2p_FNS", "OH_AX"]

    def test_without_refinement(self):
        r = identify.identify(self.x, self.y, list(self.truth) + self.decoys, 0.3, refine=False)
        det = {c.key for c in r.candidates if c.detected}
        self.assertEqual(det, set(self.truth))
        self.assertAlmostEqual(r.shift, 0.15, delta=0.03)
        best = [p.best().key for p in r.peaks if p.identified]
        self.assertGreater(len(best), 25)
        self.assertTrue(all(k in self.truth for k in best))

    def test_refined_assignments(self):
        r = identify.identify(self.x, self.y, list(self.truth) + self.decoys, 0.3,
                              T_rot=1000, T_vib=4000, T_exc=5000)
        det = {c.key: c for c in r.candidates if c.detected}
        self.assertEqual(set(det), set(self.truth))
        self.assertAlmostEqual(det["N2_SPS"].T[0] / 400, 1, delta=0.05)
        self.assertAlmostEqual(det["Ar_I"].T[0] / 9000, 1, delta=0.05)
        self.assertAlmostEqual(r.shift, 0.15, delta=0.01)
        ident = [p for p in r.peaks if p.identified]
        self.assertGreater(len(ident), 0.8 * len(r.peaks))
        self.assertTrue(all(p.best().key in self.truth for p in ident))
        # known peaks get the right line / band
        def at(pos):
            return min(r.peaks, key=lambda p: abs(p.pos - pos))
        self.assertIn("656.27", at(656.43).best().label)              # H alpha (+0.15 shift)
        self.assertIn("811.53", at(811.68).best().label)
        self.assertEqual(at(337.28).best().label, "C-B (0,0)")
        for p in (at(656.43), at(811.68), at(337.28)):
            self.assertLess(abs(p.best().delta), 0.05)
        with tempfile.TemporaryDirectory() as d:
            path = identify.save_csv(r, Path(d) / "peaks.csv")
            with open(path, encoding="utf-8-sig") as fh:
                rows = list(csv.reader(fh))
            self.assertEqual(rows[2][0], "peak")
            self.assertGreaterEqual(len(rows) - 3, len(r.peaks))

    def test_errors(self):
        with self.assertRaises(ValueError):
            identify.identify(self.x, self.y, [], 0.3)
        with self.assertRaises(ValueError):               # no lines in range
            identify.identify(self.x[self.x < 310], self.y[self.x < 310], ["Na_I"], 0.3)


if __name__ == "__main__":
    unittest.main()

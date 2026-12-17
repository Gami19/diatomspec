"""Fitting and deconvolution against synthetic spectra with known parameters."""
import contextlib
import io
import pathlib
import tempfile
import unittest

import numpy as np
from scipy.signal import find_peaks

from diatomspec import fit, systems
from diatomspec.cli import compute_rows
from diatomspec.spectrum import add_intensities


def direct_sum(x, key, T_rot, T_vib, fwhm, population=None):
    """Reference spectrum (maximum 1): explicit sum of Gaussians, independent of fit.py."""
    _, rows = compute_rows(systems.configure(key))
    add_intensities(rows, T_rot=T_rot, T_vib=T_vib, vib_population=population)
    y = np.zeros(len(x))
    for r in rows:
        p = r["lambda_air_nm"]
        if r["intensity"] > 1e-7 and x[0] - 3 < p < x[-1] + 3:
            y += r["intensity"] * np.exp(-4 * np.log(2) * ((x - p) / fwhm) ** 2)
    return y / y.max()


class TestFit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = np.arange(306, 318, 0.03)
        cls.oh = direct_sum(cls.x, "OH_AX", 900, 3000, 0.1)
        cls.sps = direct_sum(cls.x, "N2_SPS", 450, 3500, 0.1)
        cls.comps = [fit.system_component(k) for k in ("OH_AX", "N2_SPS")]

    def test_two_systems_noise_free(self):
        t = (self.x - 312) / 6
        y = 1000 * (self.oh + 0.6 * self.sps + 0.05 + 0.02 * t)
        r = fit.fit_spectrum(self.x - 0.02, y, self.comps, fwhm=0.15, baseline=1)
        a, b = r.components
        self.assertAlmostEqual(a.T_rot, 900, delta=2)
        self.assertAlmostEqual(b.T_rot, 450, delta=2)
        self.assertAlmostEqual(b.T_vib, 3500, delta=10)
        self.assertAlmostEqual(r.fwhm, 0.1, delta=1e-4)
        self.assertAlmostEqual(r.shift, 0.02, delta=1e-4)
        np.testing.assert_allclose(b.curve, 600 * self.sps, atol=2)
        np.testing.assert_allclose(r.baseline, 50 + 20 * t, atol=1)
        np.testing.assert_allclose(a.curve + b.curve + r.baseline, r.model, atol=1e-6)

    def test_noise_within_errors_and_excluded_range(self):
        y = self.oh + 0.6 * self.sps + np.random.default_rng(3).normal(0, 0.01, len(self.x))
        bad = (self.x > 313.8) & (self.x < 314.2)
        y[bad] += 5
        r = fit.fit_spectrum(self.x, y, self.comps, fwhm=0.1, exclude=[(313.8, 314.2)])
        for c, T in zip(r.components, (900, 450)):
            self.assertLess(abs(c.T_rot - T), 4 * c.T_rot_err)
            self.assertLess(c.T_rot_err, 0.1 * T)
        self.assertFalse(r.used[bad].any())

    def test_absent_system_is_reported(self):
        y = self.sps + np.random.default_rng(4).normal(0, 0.01, len(self.x))
        r = fit.fit_spectrum(self.x, y, self.comps, fwhm=0.1)
        self.assertTrue(any("OH_AX" in n and ("検出" in n) for n in r.notes))
        self.assertFalse(any("N2_SPS" in n and ("検出" in n) for n in r.notes))

    def test_outside_the_range_and_missing_baseline(self):
        y = 1000 * self.oh + 300
        r = fit.fit_spectrum(self.x, y, self.comps[:1], fwhm=0.1, range=(306, 310), baseline=3)
        out = self.x > 310
        self.assertTrue(np.isnan(r.model[out]).all() and np.isfinite(r.model[~out]).all())
        self.assertLess(np.ptp(r.baseline[out]), 1e-9)
        self.assertAlmostEqual(r.components[0].T_rot, 900, delta=5)
        self.assertFalse(any("背景" in n for n in r.notes))
        r = fit.fit_spectrum(self.x, y, self.comps[:1], fwhm=0.1, baseline=-1)
        self.assertIn("背景", r.notes[0])
        r = fit.fit_spectrum(self.x, y - 300, self.comps[:1], fwhm=0.1, baseline=-1)
        self.assertFalse(any("背景" in n for n in r.notes))

    def test_spectrometer_file_with_channel_numbers(self):
        head = "型式, 積分時間\nC130, 200000,\n382.3, 46.2,\n[Spectrum]\nch, 波長, 強度,\n"
        body = "".join(f"{i}, {300 + 0.1 * i:.4f}, {50 + i % 7}, \n" for i in range(200))
        with tempfile.TemporaryDirectory() as d:
            f = pathlib.Path(d) / "a.csv"
            f.write_text(head + body + "[Peaks]\n0, 14, 301.4, 56, 0.2\n", encoding="cp932")
            x, y = fit.read_spectrum(f)
            self.assertEqual((len(x), x[0], y[6]), (200, 300.0, 56.0))
            f.write_text("300,1,9\n301,2,9\n302,3,9\n" * 1, encoding="utf-8")
            self.assertEqual(fit.read_spectrum(f)[1].tolist(), [1, 2, 3])

    def test_free_vibrational_populations(self):
        pop = {0: 1.0, 1: 0.5, 2: 0.1, 3: 0.2}
        x = np.arange(370, 382, 0.03)
        y = direct_sum(x, "N2_SPS", 500, None, 0.1, pop)
        c = fit.Component("SPS", self.comps[1].lines, vib="free")
        r = fit.fit_spectrum(x, y, [c], fwhm=0.12).components[0]
        self.assertAlmostEqual(r.T_rot, 500, delta=2)
        for v, (n, _) in r.populations.items():
            self.assertAlmostEqual(n, pop[v], delta=0.005)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            fit.fit_spectrum(self.x + 300, self.oh, self.comps[:1], fwhm=0.1)
        with self.assertRaises(ValueError):
            fit.fit_spectrum(self.x, self.oh, [], fwhm=0.1)

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "m.csv"
            np.savetxt(p, np.column_stack([self.x, self.oh]), delimiter=",")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                code = fit.main([str(p), str(p.with_name("none.csv")), "--systems", "OH_AX",
                                 "--fwhm", "0.1", "--out", d])
            self.assertEqual(code, 1)          # the missing file is reported
            self.assertIn("OH_AX T_rot", out.getvalue())
            self.assertTrue((pathlib.Path(d) / "m_fit.csv").exists())
            self.assertTrue((pathlib.Path(d) / "summary.csv").exists())

    def test_deconvolution(self):
        x = np.arange(306, 312, 0.01)
        y = direct_sum(x, "OH_AX", 1500, 3000, 0.1)
        g, u, _ = fit.deconvolve(x, y, 0.1, baseline=np.zeros(len(x)))
        self.assertAlmostEqual(u.sum() / np.interp(g, x, y).sum(), 1, delta=0.01)
        self.assertGreaterEqual(u.min(), 0)
        # R1 head / Q branch region: lines 0.08 nm apart are merged in y, separated in u
        peaks = lambda q: len(find_peaks(q, prominence=0.05 * q.max())[0])
        self.assertGreater(peaks(u), peaks(y) + 8)
        noise = np.random.default_rng(0).normal(0, 0.02, len(x))
        self.assertAlmostEqual(fit.noise_level(y + noise), 0.02, delta=0.003)
        self.assertLess(fit.deconvolve(x, y + noise, 0.1)[2], 200)


if __name__ == "__main__":
    unittest.main()

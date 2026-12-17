"""Detection of saturated pixels and their removal from fits and calibrations."""
import unittest

import numpy as np

from diatomspec import calibrate as cal
from diatomspec.saturation import detect_saturation

X = np.arange(300.0, 340.0, 0.025)


def gauss(x, c, w, a):
    return a * np.exp(-4 * np.log(2) * ((x - c) / w) ** 2)


def noisy(y, seed=0):
    return 1000 + y + np.random.default_rng(seed).normal(0, 20, len(y))


class TestDetect(unittest.TestCase):
    def test_unsaturated_peaks_are_not_flagged(self):
        for w in (0.1, 0.17, 0.4, 1.5):
            for c in np.linspace(310, 310.025, 5):
                y = noisy(gauss(X, c, w, 40000) + gauss(X, c + 15, w, 0.97 * 40000))
                self.assertIsNone(detect_saturation(X, y), (w, c))

    def test_flat_top(self):
        y = noisy(gauss(X, 310, 0.17, 40000) + gauss(X, 325, 0.17, 20000))
        s = detect_saturation(X, np.minimum(y, 33000))
        self.assertEqual(s.how, "flat")
        self.assertEqual(len(s.peaks), 1)
        self.assertAlmostEqual(s.peaks[0], 310, delta=0.1)
        # every clipped point is masked, the other line is not touched
        self.assertTrue(s.mask[y >= 33000].all())
        self.assertFalse(s.mask[np.abs(X - 325) < 1].any())

    def test_ceiling_of_two_lines(self):
        y = noisy(gauss(X, 310, 0.17, 60000) + gauss(X, 325, 0.17, 45000))
        s = detect_saturation(X, np.minimum(y, 42000))
        self.assertIn(s.how, ("ceiling", "flat"))
        self.assertEqual(len(s.peaks), 2)

    def test_adc_full_scale_and_given_level(self):
        y = noisy(gauss(X, 310, 0.17, 90000))
        s = detect_saturation(X, np.minimum(y, 65535))
        self.assertEqual(s.how, "adc")
        y = noisy(gauss(X, 310, 0.17, 30000))
        self.assertIsNone(detect_saturation(X, y, level=65535))
        s = detect_saturation(X, y, level=25000)
        self.assertEqual(s.how, "given")
        self.assertTrue(s.mask[y >= 0.95 * 25000].all())

    def test_mask_follows_the_order_of_the_data(self):
        y = np.minimum(noisy(gauss(X, 310, 0.17, 40000)), 33000)
        o = np.random.default_rng(1).permutation(len(X))
        s1, s2 = detect_saturation(X, y), detect_saturation(X[o], y[o])
        np.testing.assert_array_equal(s1.mask[o], s2.mask)


class TestUse(unittest.TestCase):
    def test_lamp_lines_at_the_ceiling_are_not_used(self):
        x = np.arange(326.0, 432.0, 0.026)
        y = np.zeros(len(x))
        for r, a in ((334.1484, 4000), (365.0153, 80000), (365.4836, 19000),
                     (404.6563, 70000), (407.7837, 6000)):
            y += gauss(x, r, 0.17, a)
        y = np.minimum(noisy(y), 58000)
        r = cal.fit_lamp(x, y)
        bad = {q.reference: q.reason for q in r.lines if not q.good}
        self.assertEqual(bad, {365.0153: "saturated", 404.6563: "saturated"})
        self.assertAlmostEqual(r.fwhm, 0.17, delta=0.006)
        self.assertIsNotNone(r.saturation)
        # without the detection both lines would widen the result
        self.assertGreater(cal.fit_lamp(x, y, saturation="off").lines[1].fwhm, 0.18)

    def test_fit_leaves_out_dropped_points(self):
        from diatomspec import fit, systems
        a = systems.simulate("N2_SPS", T_rot=400, T_vib=3000, v_upper=[0], v_lower=[0, 1],
                             range=(332, 340), fwhm=0.17, step=0.005)
        x = np.arange(333.0, 338.0, 0.026)
        y = noisy(30000 * np.interp(x, a["x"], a["y"]) / a["y"].max() * 1.4)
        s = detect_saturation(x, np.minimum(y, 33000))
        self.assertIsNotNone(s)
        comp = fit.system_component("N2_SPS", systems.configure("N2_SPS", v_upper=[0],
                                                                v_lower=[0, 1]), T_rot=600)
        r = fit.fit_spectrum(x, np.minimum(y, 33000), [comp], fwhm=0.17, baseline=0,
                             drop=s.mask)
        self.assertEqual(int((~r.used & s.mask[np.argsort(x)]).sum()), s.count)
        self.assertTrue(any("飽和" in n for n in r.notes))
        self.assertAlmostEqual(r.components[0].T_rot, 400, delta=40)


if __name__ == "__main__":
    unittest.main()

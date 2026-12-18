"""Streak camera data: reading, slicing, fits over time, axes far off in scale."""
import io
import pathlib
import tempfile
import unittest
from contextlib import redirect_stdout

import numpy as np

from diatomspec import calibrate as cal, fit, streak

SCALE, CENTRE, OFFSET = 1.065, 385.0, 0.12        # true = CENTRE + SCALE (x - CENTRE) + OFFSET
FWHM = 0.75


def true_axis(x):
    return CENTRE + SCALE * (x - CENTRE) + OFFSET


def make_streak(n_t=40, seed=3):
    """(text, time, file axis, T_vib of each row): N2 SPS with T_vib falling in time."""
    c = fit.system_component("N2_SPS")
    x = 354.44 + 0.0456 * np.arange(1344)                   # axis as written in the file
    lam = true_axis(x)
    grid = fit._Grid(lam[0] - 5, lam[-1] + 5, 0.01)
    # uneven rows, as after the sweep linearity correction of the camera software
    t = np.cumsum(np.r_[0, np.linspace(0.175, 0.212, n_t - 1)])
    tv = 4000 - 2500 * (t / t[-1])
    rng = np.random.default_rng(seed)
    rows = []
    for T in tv:
        s = grid.broaden(grid.sticks(grid.locate(c.lines.pos["wavelength_air"]),
                                     c.lines.intensity(T_rot=400, T_vib=T)), FWHM, 0)
        y = 20000 * np.interp(lam, grid.x, s) / s.max()
        rows.append(np.round(y + rng.normal(0, 40, len(x))))
    out = io.StringIO()
    out.write("ns|nm\t" + "\t".join(f"{v:.4f}" for v in x) + "\n")
    for ti, r in zip(t, rows):
        out.write(f"{ti:.6f}\t" + "\t".join(f"{v:.0f}" for v in r) + "\n")
    return out.getvalue(), t, x, tv


def hg_spectrum(x, fwhm=0.75):
    lam = true_axis(x)
    y = 50 + sum(a * np.exp(-4 * np.log(2) * ((lam - r) / fwhm) ** 2)
                 for r, a in ((365.0153, 30000), (404.6563, 20000), (407.7837, 3000),
                              (435.8328, 60000), (366.3284, 1500)))
    return y + np.random.default_rng(1).normal(0, 10, len(x))


class TestStreak(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text, cls.t, cls.x, cls.tv = make_streak()
        cls.dir = tempfile.TemporaryDirectory()
        cls.path = pathlib.Path(cls.dir.name) / "n2.dac"
        cls.path.write_text(cls.text, encoding="latin-1")

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_read_and_slice(self):
        s = streak.read_streak(self.path)
        self.assertEqual(s.data.shape, (len(self.t), len(self.x)))
        self.assertEqual((s.time_unit, s.wavelength_unit), ("ns", "nm"))
        self.assertTrue(streak.is_streak_file(self.path))
        x, y = s.spectrum(1.0, 2.0)
        m = (self.t >= 1.0) & (self.t <= 2.0)
        np.testing.assert_allclose(y, s.data[m].mean(axis=0))
        t, p = s.profile(379, 381)
        self.assertEqual(len(p), len(self.t))
        # the ordinary reader gives the time-averaged spectrum
        x2, y2 = fit.read_spectrum(self.path)
        np.testing.assert_allclose(y2, s.data.mean(axis=0))
        self.assertEqual(len(s.windows(0, 4, 1.0)), 4)
        self.assertEqual(s.windows(0, 2, 1.0, 0.5), [(0, 1), (0.5, 1.5), (1.0, 2.0)])
        with self.assertRaises(ValueError):
            s.spectrum(100, 200)
        with self.assertRaises(ValueError):
            streak.parse_streak("a,b\n1,2\n")
        csv = pathlib.Path(self.dir.name) / "plain.csv"
        csv.write_text("300,1\n301,2\n302,3\n")
        self.assertFalse(streak.is_streak_file(csv))

    def test_axis_off_in_scale(self):
        """Band heads cannot be found 1.5 nm away without the coarse alignment."""
        s = streak.read_streak(self.path)
        x, y = s.spectrum()
        p = cal.wavelength_from_bands(x, y, ["N2_SPS"], fwhm=FWHM, degree=1)
        err = (x + p.linear(x)) - true_axis(x)
        self.assertLess(np.max(np.abs(err)), 0.08, err)
        self.assertIn("粗い合わせ", p.notes[0])
        # an axis that is right is left alone by the coarse step
        q = cal.wavelength_from_bands(true_axis(x), y, ["N2_SPS"], fwhm=FWHM, degree=1)
        self.assertFalse(any("粗い合わせ" in n for n in q.notes))

    def test_linear_continuation(self):
        p = cal.Polynomial([0.1, 0.5], 380.0, 20.0, 370.0, 390.0)
        np.testing.assert_allclose(p.linear(np.array([350.0, 380.0, 400.0])),
                                   [0.1 + 0.5 * -1.5, 0.1, 0.1 + 0.5 * 1.0])
        np.testing.assert_allclose(p(np.array([350.0, 400.0])), [0.1 - 0.25, 0.1 + 0.25])
        c = cal.Calibration(wavelength=p)
        self.assertAlmostEqual(float(c.correct_x(np.array([400.0]))[0]), 400.6)

    def test_lamp_far_off(self):
        x = 400.0 + 0.0456 * np.arange(1344)          # 404.7, 407.8 and 435.8 nm inside
        r = cal.fit_lamp(x, hg_spectrum(x))
        self.assertAlmostEqual(r.scale, SCALE, delta=0.003)
        self.assertAlmostEqual(r.fwhm, 0.75, delta=0.03)
        good = sorted(l.reference for l in r.lines if l.good)
        self.assertIn(435.8328, good)
        self.assertIn(404.6563, good)
        for l in r.lines:                     # positions on the axis of the data
            if l.good:
                self.assertAlmostEqual(true_axis(l.measured), l.reference, delta=0.02)
        self.assertIn("倍率", r.fit_notes[0])
        # an axis that is right needs no matching
        r2 = cal.fit_lamp(true_axis(x), hg_spectrum(x))
        self.assertEqual(r2.scale, 1.0)

    def test_series_follows_T_vib(self):
        s = streak.read_streak(self.path)
        c = cal.Calibration(wavelength=cal.Polynomial(
            [OFFSET, (SCALE - 1) * 30.0], CENTRE, 30.0, 350.0, 420.0))
        comps = [fit.system_component("N2_SPS", T_rot=400, T_vib=3000)]
        w = s.windows(0, s.time[-1], 2.0)
        rows = streak.fit_series(s, comps, w, calibration=c, fwhm=FWHM, range=(356, 412),
                                 baseline=0)
        self.assertEqual(len(rows), len(w))
        for a, b, r, msg in rows:
            self.assertIsNotNone(r, msg)
            m = (self.t >= a) & (self.t <= b)
            d = {n: (v, e) for n, v, e in r.rows()}
            self.assertAlmostEqual(d["N2_SPS T_vib (K)"][0], self.tv[m].mean(), delta=150)
            self.assertAlmostEqual(d["N2_SPS T_rot (K)"][0], 400, delta=40)
        head, table = streak.series_table(rows)
        self.assertEqual(head[:3], ["t_start", "t_end", "t_mid"])
        out = pathlib.Path(self.dir.name) / "series.csv"
        streak.write_series(rows, out)
        lines = out.read_text(encoding="utf-8-sig").splitlines()
        self.assertEqual(len(lines), len(w) + 1)
        self.assertTrue(lines[0].startswith("t (ns) start"))

    def test_saturation_on_pixels(self):
        """Judged on the raw pixels of each time window, not on a mean spectrum."""
        from diatomspec.saturation import detect_saturation, detect_saturation_image
        s = streak.read_streak(self.path)
        self.assertIsNone(detect_saturation_image(s.wavelength, s.data))
        d = s.data.copy()
        k = int(np.argmax(d.max(axis=0)))
        d[30:32, k - 1:k + 2] = 65535                     # a short clipped spot, late in time
        r = detect_saturation_image(s.wavelength, d)
        self.assertEqual((r.how, r.level, r.image), ("adc", 65535.0, True))
        self.assertEqual(int(r.mask.sum()), 5)            # three columns and one on each side
        self.assertEqual(int(r.columns(d[:20]).sum()), 0)  # windows before it: nothing
        self.assertEqual(int(r.columns(d[25:35]).sum()), 5)
        # the time-averaged spectrum shows nothing of it
        self.assertIsNone(detect_saturation(s.wavelength, d.mean(axis=0)))
        # a given level; rows limit the judgement to a time window
        q = detect_saturation_image(s.wavelength, d, 30000, rows=s.time < s.time[20])
        self.assertIsNone(q)
        # series: only the windows with the spot lose those columns
        s2 = streak.Streak(s.wavelength, s.time, d)
        seen = []
        orig = fit.fit_spectrum

        def spy(x, y, comps, drop=None, **kw):
            seen.append(0 if drop is None else int(np.sum(drop)))
            raise ValueError("skip")
        fit.fit_spectrum = spy
        try:
            streak.fit_series(s2, ["N2_SPS"], [(s.time[0], s.time[10]), (s.time[28], s.time[33])],
                              saturation=r, fwhm=FWHM)
        finally:
            fit.fit_spectrum = orig
        self.assertEqual(seen, [0, 5])

    def test_command_line(self):
        out = pathlib.Path(self.dir.name) / "cli"
        with redirect_stdout(io.StringIO()) as f:
            code = streak.main([str(self.path), "--systems", "N2_SPS", "--fwhm", "0.75",
                                "--window", "3", "--t-range", "0", "6", "--saturation", "off",
                                "--out", str(out)])
        self.assertEqual(code, 0, f.getvalue())
        self.assertIn("2 windows", f.getvalue())
        self.assertTrue((out / "series.csv").exists())


if __name__ == "__main__":
    unittest.main()

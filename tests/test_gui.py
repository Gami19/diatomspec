"""GUI tests (offscreen); skipped when PySide6 / pyqtgraph are not installed."""
import os
import pathlib
import tempfile
import unittest

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from PySide6 import QtCore, QtGui, QtWidgets
    from diatomspec import gui
except (ImportError, SystemExit):
    gui = None

from diatomspec import systems
from diatomspec.cli import compute_rows
from diatomspec.spectrum import add_intensities


@unittest.skipIf(gui is None, "PySide6 / pyqtgraph not installed")
class TestNumerics(unittest.TestCase):
    def test_levels(self):
        self.assertEqual(gui.parse_levels("0-3, 5"), [0, 1, 2, 3, 5])
        self.assertEqual(gui.format_levels([5, 0, 1, 2, 3]), "0-3, 5")
        for bad in ("", "a", "3-1", "-1"):
            with self.assertRaises(ValueError):
                gui.parse_levels(bad)

    def test_axis_round_trip(self):
        x = np.array([200.0, 337.1, 900.0])
        for a, _ in gui.AXES[1:]:
            back = gui.convert_axis(gui.convert_axis(x, "wavelength_air", a), a, "wavelength_air")
            np.testing.assert_allclose(back, x, atol=1e-6)

    def test_intensity_equals_library(self):
        _, rows = compute_rows(systems.configure("OH_AX", Jmax=15))
        L = gui.LineArrays(rows)
        for kw in (dict(mode="emission", T_rot=1500, T_vib=4000),
                   dict(mode="emission", T_rot=700, units="photons",
                        vib_population={"0": 1.0, "1": 0.3}),
                   dict(mode="absorption", T_rot=900)):
            add_intensities(rows, **kw)
            np.testing.assert_allclose(L.intensity(**kw), [r["intensity"] for r in rows],
                                       rtol=1e-10)


@unittest.skipIf(gui is None, "PySide6 / pyqtgraph not installed")
class TestWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        cls.win = gui.MainWindow("OH_AX")
        cls.errors = []
        cls.win.error = lambda title, text: cls.errors.append((title, text))
        cls.wait()

    @classmethod
    def tearDownClass(cls):
        cls.win.close()

    @classmethod
    def wait(cls):
        if cls.win.worker is not None:
            loop = QtCore.QEventLoop()
            cls.win.computed.connect(loop.quit)
            QtCore.QTimer.singleShot(120_000, loop.quit)
            loop.exec()
        assert cls.win.worker is None, "calculation did not finish"

    def setUp(self):
        self.errors.clear()

    def test_matches_simulate(self):
        w = self.win
        w.trot.set(2000)
        w.tvib.set(2500)
        w.redraw()
        ref = systems.simulate("OH_AX", T_rot=2000, T_vib=2500)
        y = np.interp(ref["x"], w.x, w.y)
        self.assertLess(np.abs(y - ref["y"]).max(), 0.01)

    def test_measured_overlay_recovers_itself(self):
        w = self.win
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "m.csv"
            w.write_spectrum_csv(str(p))
            x, y = gui.read_spectrum(p)
            p.write_text("波長,強度\n" + "\n".join(f"{a},{3 * b + 7}" for a, b in zip(x, y)),
                         encoding="cp932")
            w.load_measured(p)
        self.assertEqual(self.errors, [])
        self.assertLess(np.abs(w.c_resid.getData()[1]).max(), 1e-4)
        w.clear_measured()

    def test_axis_switch_and_back(self):
        w = self.win
        before = w.lo.value(), w.hi.value(), w.fwhm.value()
        w.axis_box.setCurrentIndex(2)
        self.assertGreater(w.y.max(), 0.99)
        w.axis_box.setCurrentIndex(0)
        np.testing.assert_allclose((w.lo.value(), w.hi.value(), w.fwhm.value()), before, rtol=2e-3)

    def test_table_filter_and_sort(self):
        w = self.win
        w.filter.setText("R11")
        w.update_table()
        m = w.model
        self.assertGreater(m.rowCount(), 0)
        self.assertTrue(all("R11" in m.columns[3][i] for i in m.order))
        self.assertTrue((np.diff(m.columns[1][m.order]) <= 0).all())
        w.filter.clear()

    def test_fit_tab(self):
        w = self.win
        w.trot.set(1200)
        w.tvib.set(3000)
        w.redraw()
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "m.csv"
            w.write_spectrum_csv(str(p))
            w.load_measured(p)
            w.trot.set(500)
            w.add_current()
            w.part_box.setCurrentIndex(w.part_box.findData("N2_SPS"))
            w.add_part()
            w.remove_part()                       # nothing selected: nothing removed
            self.assertEqual(len(w.parts), 2)
            w.part_list.setCurrentRow(1)
            w.remove_part()
            w.run_fit()
            loop = QtCore.QEventLoop()
            w.fitted.connect(loop.quit)
            QtCore.QTimer.singleShot(120_000, loop.quit)
            loop.exec()
            self.assertEqual(self.errors, [])
            self.assertAlmostEqual(w.fit_result.components[0].T_rot, 1200, delta=3)
            w.sharp_btn.setChecked(True)
            self.assertIsNotNone(w.sharp)
            q = pathlib.Path(d) / "fit.csv"
            gui.QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a: (str(q), ""))
            w.save_fit()
            self.assertTrue(q.exists() and q.with_name("fit_parameters.csv").exists())
        w.trot.set(800)                           # any control leaves the fit display
        self.assertIsNone(w.fit_result)
        w.clear_measured()
        self.assertIsNone(w.sharp)

    def test_excluded_ranges(self):
        self.assertEqual(gui.parse_ranges("308.5-309, 311〜310"), [(308.5, 309.0), (310.0, 311.0)])
        self.assertEqual(gui.parse_ranges(" "), [])
        with self.assertRaises(ValueError):
            gui.parse_ranges("308")

    def test_bad_levels_are_reported(self):
        w = self.win
        old = w.vu.text()
        w.vu.setText("x")
        w.compute()
        self.assertEqual(len(self.errors), 1)
        self.assertIsNone(w.worker)
        w.vu.setText(old)


@unittest.skipIf(gui is None, "PySide6 / pyqtgraph not installed")
class TestCalibrationTab(unittest.TestCase):
    def test_wheel_and_calibration(self):
        from diatomspec import calibrate
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        win = gui.MainWindow("N2_SPS")
        win.error = lambda title, text: self.fail(text)
        try:
            e = QtGui.QWheelEvent(QtCore.QPointF(5, 5), QtCore.QPointF(5, 5), QtCore.QPoint(),
                                  QtCore.QPoint(0, 120), QtCore.Qt.MouseButton.NoButton,
                                  QtCore.Qt.KeyboardModifier.NoModifier,
                                  QtCore.Qt.ScrollPhase.NoScrollPhase, False)
            app.sendEvent(win.fit_base, e)
            self.assertEqual(win.fit_base.currentData(), 0)

            # method A (Duo) is not offered in the GUI any more
            self.assertFalse(hasattr(win, "method"))
            self.assertNotIn("設定", [m.title().split("(")[0] for m in win.menuBar().findChildren(
                QtWidgets.QMenu) if m.title()])
            self.assertEqual(win.current_part()["method"], "B")

            win.meas_name = "test"
            win.measured = (np.linspace(330, 400, 701), np.linspace(1, 2, 701))
            p = calibrate.Polynomial([0.1], 360, 30, 330, 400)
            s = calibrate.Polynomial([-0.5, 0.5], 365, 35, 330, 400)
            with tempfile.TemporaryDirectory() as d:
                f = pathlib.Path(d) / "c.json"
                calibrate.Calibration(0.2, p, s).save(f)
                win.read_calibration(f)
            self.assertAlmostEqual(win.fwhm.value(), 0.2)
            x, y = win.measured_on_axis()
            np.testing.assert_allclose(x, win.measured[0] + 0.1, atol=1e-6)
            dark = np.percentile(win.measured[1], 5)
            np.testing.assert_allclose(y, (win.measured[1] - dark) / np.exp(s(x)), rtol=1e-6)
            win.cal_x_on.setChecked(False)
            win.cal_s_on.setChecked(False)
            x, y = win.measured_on_axis()
            np.testing.assert_allclose(y, win.measured[1])

            # Hg lamp: unticking lines in the table changes the width and the Hg axis fit
            xs = np.arange(326.0, 432.0, 0.03)
            ys = 3000 + np.random.default_rng(4).normal(0, 30, len(xs))
            for r, a, w in ((334.1484, 4000, 0.15), (365.0153, 30000, 0.17),
                            (404.6563, 30000, 0.20), (407.7837, 6000, 0.20)):
                ys += a * np.exp(-4 * np.log(2) * ((xs - r) / w) ** 2)
            with tempfile.TemporaryDirectory() as d:
                f = pathlib.Path(d) / "hg.csv"
                np.savetxt(f, np.column_stack([xs, ys]), delimiter=",")
                win.load_lamp(str(f))
            self.assertEqual(win.table_kind, "lamp")
            self.assertEqual(win.cal_table.rowCount(), 4)
            w4 = win.cal.fwhm
            win.cal_from.setCurrentIndex(1)
            win.cal_deg.setCurrentIndex(1)
            win.calibrate_axis()
            self.assertEqual(len(win.cal.wavelength.points), 4)
            win.show_lamp_table()
            for i in (0, 1):                     # 334 and 365 nm out
                win.cal_table.item(i, 0).setCheckState(QtCore.Qt.CheckState.Unchecked)
            self.assertEqual(win.cal.lamp_lines, [404.6563, 407.7837])
            self.assertAlmostEqual(win.cal.fwhm, 0.20, delta=0.004)
            self.assertNotAlmostEqual(win.cal.fwhm, w4, delta=0.005)
            self.assertAlmostEqual(win.fwhm.value(), win.cal.fwhm, places=3)
            self.assertEqual(len(win.cal.wavelength.points), 2)
            errors = []
            win.error = lambda title, text: errors.append(text)
            win.cal_table.item(2, 0).setCheckState(QtCore.Qt.CheckState.Unchecked)
            self.assertIsNone(win.cal.wavelength)          # 1 line: no 1st-degree fit
            win.cal_table.item(3, 0).setCheckState(QtCore.Qt.CheckState.Unchecked)
            self.assertEqual(len(errors), 1)               # the last line stays
            self.assertEqual(win.cal_table.item(3, 0).checkState(), QtCore.Qt.CheckState.Checked)
            self.assertEqual(win.cal.lamp_lines, [407.7837])
        finally:
            win.close()


if __name__ == "__main__":
    unittest.main()

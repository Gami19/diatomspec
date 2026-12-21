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
            w.add_part("N2_SPS")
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



@unittest.skipIf(gui is None, "PySide6 / pyqtgraph not installed")
class TestFileBrowser(unittest.TestCase):
    def test_browse_preview_load(self):
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            x = np.linspace(330, 400, 701)
            np.savetxt(d / "a_14kV.csv", np.column_stack([x, 100 + np.exp(-(x - 337) ** 2)]),
                       delimiter=",")
            (d / "b_10kV.txt").write_text("not a spectrum\n", encoding="utf-8")
            (d / "photo.png").write_bytes(b"x")
            (d / "sub").mkdir()
            (d / "sub" / "c.dat").write_text("1 2\n2 3\n3 4\n4 5\n", encoding="utf-8")
            dirs, files = gui.list_folder(d, ["14kv"])
            self.assertEqual([q.name for q in dirs], ["sub"])
            self.assertEqual([q.name for q in files], ["a_14kV.csv"])

            win = gui.MainWindow("N2_SPS")
            errors = []
            win.error = lambda title, text: errors.append(text)
            before = win.settings.value("browse_dir")
            try:
                self.assertEqual([win.tabs.tabText(i) for i in range(win.tabs.count())],
                                 ["ファイル", "計算", "実測とフィット", "校正", "電子輸送"])
                self.assertEqual(win.tabs.currentIndex(), 1)
                self.assertTrue(win.set_folder(str(d), remember=False))
                self.assertEqual(win.settings.value("browse_dir"), before)
                t = win.file_table
                names = [t.item(i, 0).text() for i in range(t.rowCount())]
                self.assertEqual(names[0], "sub")                 # folders first
                self.assertEqual(sorted(names[1:]), ["a_14kV.csv", "b_10kV.txt"])
                t.sortByColumn(0, QtCore.Qt.SortOrder.DescendingOrder)
                self.assertEqual(t.item(0, 0).text(), "sub")      # also in descending order
                row = {t.item(i, 0).text(): i for i in range(t.rowCount())}

                t.setCurrentCell(row["a_14kV.csv"], 0)            # preview
                self.assertIsNotNone(win.preview)
                self.assertIn("701 点", win.file_info.text())
                self.assertIsNone(win.measured)
                t.setCurrentCell(row["b_10kV.txt"], 0)            # unreadable: no dialog
                self.assertIsNone(win.preview)
                self.assertIn("読めません", win.file_info.text())
                self.assertEqual(errors, [])

                t.setCurrentCell(row["a_14kV.csv"], 0)            # preview, then load it:
                self.assertIsNotNone(win.preview)
                win.on_file_activated(row["a_14kV.csv"])          # the preview goes
                self.assertIsNone(win.preview)
                px = win.c_prev.getData()[0]
                self.assertTrue(px is None or len(px) == 0)
                self.assertEqual(win.meas_name, "a_14kV.csv")
                self.assertTrue(t.item(row["a_14kV.csv"], 0).font().bold())
                win.clear_measured()
                self.assertFalse(t.item(row["a_14kV.csv"], 0).font().bold())

                win.file_filter.setText("14kv")
                win.refresh_files()
                self.assertEqual(sorted(t.item(i, 0).text() for i in range(t.rowCount())),
                                 ["a_14kV.csv", "sub"])
                win.file_filter.setText("")
                win.refresh_files()
                row = {t.item(i, 0).text(): i for i in range(t.rowCount())}
                win.on_file_activated(row["sub"])                 # into the subfolder
                self.assertEqual(win.folder, (d / "sub").resolve())
                self.assertEqual(t.item(0, 0).text(), "c.dat")
                win.folder_up()
                self.assertEqual(win.folder, d.resolve())
                win.clear_preview()
                self.assertIsNone(win.preview)
            finally:
                win.dir_watch.removePaths(win.dir_watch.directories())
                win.close()



@unittest.skipIf(gui is None, "PySide6 / pyqtgraph not installed")
class TestSessionAndSaturation(unittest.TestCase):
    def test_relative_through_symlink(self):
        """macOS /var -> /private/var (and other symlink bases) must still yield a short relative."""
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            real = d / "real"
            real.mkdir()
            (real / "data").mkdir()
            target = real / "data" / "plasma.csv"
            target.write_text("300,1\n", encoding="utf-8")
            link = d / "link"
            link.symlink_to(real)
            win = gui.MainWindow("OH_AX")
            try:
                win.meas_path = str((link / "data" / "plasma.csv").resolve())
                # Unresolved base through the symlink (same shape as tempfile on macOS).
                rel = win.session_state(link)["measured"]["file"]["relative"]
                self.assertEqual(rel, str(pathlib.Path("data") / "plasma.csv"))
            finally:
                win.dir_watch.removePaths(win.dir_watch.directories())
                win.close()

    def test_round_trip(self):
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

        def wait(cond, n=600):
            for _ in range(n):
                app.processEvents()
                QtCore.QThread.msleep(20)
                if cond():
                    return

        def g(x, c, w, a):
            return a * np.exp(-4 * np.log(2) * ((x - c) / w) ** 2)
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            (d / "data").mkdir()
            x = np.arange(326.0, 432.0, 0.026)
            rng = np.random.default_rng(5)
            plasma = 1000 + g(x, 337.1, 0.17, 60000) + g(x, 357.7, 0.17, 30000) \
                + rng.normal(0, 20, len(x))
            np.savetxt(d / "data" / "plasma.csv", np.column_stack([x, np.minimum(plasma, 50000)]),
                       delimiter=",")
            lamp = 1000 + sum(g(x, r, 0.17, a) for r, a in ((334.1484, 4000), (365.0153, 30000),
                                                            (404.6563, 30000), (407.7837, 6000)))
            np.savetxt(d / "data" / "hg.csv", np.column_stack([x, lamp + rng.normal(0, 20, len(x))]),
                       delimiter=",")
            win = gui.MainWindow("N2_SPS")
            errors = []
            win.error = lambda title, text: errors.append(text)
            try:
                wait(lambda: win.worker is None and win.lines is not None)
                win.lo.setValue(330)
                win.hi.setValue(430)
                win.trot.set(777)
                win.load_measured(str(d / "data" / "plasma.csv"))
                self.assertIsNotNone(win.saturation)            # the clipped 337 nm line
                self.assertIn("飽和の疑い", win.sat_info.text())
                win.redraw()
                self.assertEqual(len(win.sat_regions), 1)
                x2, y2, i = win.measured_on_axis(index=True)
                self.assertTrue(win.saturated(i)[y2 >= 49999].all())          # all clipped points
                win.sat_mode.setCurrentIndex(win.sat_mode.findData("off"))
                self.assertIsNone(win.saturation)
                win.redraw()
                self.assertEqual(win.sat_regions, [])
                win.sat_mode.setCurrentIndex(win.sat_mode.findData("level"))
                win.sat_level.setValue(40000)
                self.assertEqual(win.saturation.how, "given")

                win.load_lamp(str(d / "data" / "hg.csv"))
                win.show_lamp_table()
                win.cal_table.item(0, 0).setCheckState(QtCore.Qt.CheckState.Unchecked)
                win.add_part("N2p_FNS")
                win.fit_excl.setText("390-392")
                win.set_folder(str(d / "data"), remember=False)
                f = d / "work.json"
                self.assertTrue(win.write_session(f))
                state = win.session_state(d)
            finally:
                win.dir_watch.removePaths(win.dir_watch.directories())
                win.close()
            self.assertEqual(state["measured"]["file"]["relative"],
                             str(pathlib.Path("data") / "plasma.csv"))

            # moved together with its data: found through the relative paths
            moved = d / "moved"
            moved.mkdir()
            (d / "data").rename(moved / "data")
            f.rename(moved / "work.json")
            win = gui.MainWindow("OH_AX")
            win.error = lambda title, text: errors.append(text)
            try:
                wait(lambda: win.worker is None and win.lines is not None)
                self.assertTrue(win.read_session(moved / "work.json"))
                wait(lambda: win.worker is None and win.lines is not None)
                self.assertEqual(errors, [])
                self.assertEqual(win.system.currentData(), "N2_SPS")
                self.assertAlmostEqual(win.trot.value(), 777)
                self.assertEqual(win.meas_name, "plasma.csv")
                self.assertEqual(win.saturation.how, "given")
                self.assertEqual(win.lamp.used, [365.0153, 404.6563, 407.7837])
                self.assertEqual([p["name"] for p in win.parts], ["N2p_FNS"])
                self.assertEqual(win.fit_excl.text(), "390-392")
                self.assertEqual(win.folder, (moved / "data").resolve())
                new = win.session_state(moved)
                for k in ("calc", "fit"):
                    self.assertEqual(new[k], state[k], k)
                self.assertEqual(new["calibration"]["data"], state["calibration"]["data"])

                (moved / "data" / "hg.csv").unlink()            # a missing file is reported
                self.assertTrue(win.read_session(moved / "work.json"))
                self.assertEqual(len(errors), 1)
                self.assertIn("hg.csv", errors[0])
                self.assertIsNone(win.lamp)
                self.assertFalse(win.read_session(moved / "data" / "plasma.csv"))
            finally:
                win.dir_watch.removePaths(win.dir_watch.directories())
                win.close()


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(gui is None, "PySide6 / pyqtgraph not installed")
class TestStreakWindow(unittest.TestCase):
    def test_streak_window(self):
        from tests.test_streak import make_streak
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

        def wait(cond, n=1500):
            for _ in range(n):
                app.processEvents()
                QtCore.QThread.msleep(20)
                if cond():
                    return

        text, t, x, tv = make_streak(n_t=24)
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            (d / "n2.dac").write_text(text, encoding="latin-1")
            (d / "plain.csv").write_text("\n".join(f"{v},{1 + v % 3}" for v in range(300, 400)))
            win = gui.MainWindow("N2_SPS")
            errors = []
            win.error = lambda title, text: errors.append(text)
            sw = win.streak_win
            try:
                wait(lambda: win.worker is None and win.lines is not None)
                self.assertFalse(win.act_streak.isEnabled())
                win.lo.setValue(356)
                win.hi.setValue(412)
                win.fwhm.set(0.75)
                win.load_measured(str(d / "n2.dac"))
                self.assertIsNotNone(win.streak)
                self.assertTrue(win.act_streak.isEnabled())
                # docks in the main window and a settings tab, only while streak data are open
                tabs = [win.tabs.tabText(i) for i in range(win.tabs.count())]
                self.assertEqual(tabs, ["ファイル", "計算", "実測とフィット", "ストリーク", "校正", "電子輸送"])
                self.assertIs(win.tabs.currentWidget(), sw.settings_tab)
                self.assertFalse(sw.image_dock.isHidden())
                self.assertFalse(sw.side_dock.isHidden())
                self.assertIs(sw.image_dock.parent(), win)
                # ranges on the image: edges only, or filled bands when asked
                sw.show_bands(False, remember=False)
                self.assertEqual(sw.t_region.brush.color().alpha(), 0)
                self.assertEqual(sw.w_region.brush.color().alpha(), 0)
                sw.show_bands(True, remember=False)
                self.assertGreater(sw.t_region.brush.color().alpha(), 0)
                self.assertGreater(sw.w_region.brush.color().alpha(), 0)
                sw.show_bands(sw.bands.isChecked(), remember=False)
                # saturation of streak data: judged on the pixels of the chosen rows
                win.sat_mode.setCurrentIndex(win.sat_mode.findData("level"))
                win.sat_level.setValue(float(sw.streak.data.max()) * 0.9)
                self.assertTrue(win.saturation is not None and win.saturation.image)
                self.assertIn("画像の画素で判定", win.sat_info.text())
                win.sat_mode.setCurrentIndex(win.sat_mode.findData("auto"))
                # the image follows the wavelength range of the spectrum
                win.plot.setXRange(370, 390, padding=0)
                np.testing.assert_allclose(sw.img_plot.getViewBox().viewRange()[0], [370, 390])
                np.testing.assert_allclose(win.measured[1], win.streak.data.mean(axis=0))
                # image drawn on even axes although the rows are uneven
                self.assertEqual(sw.image.image.shape, win.streak.data.shape)
                # a time window makes the measured spectrum
                sw.t0.setValue(1.0)
                sw.t1.setValue(2.0)
                wait(lambda: win.streak_range == (1.0, 2.0), 100)
                m = (t >= 1.0) & (t <= 2.0)
                np.testing.assert_allclose(win.measured[1], win.streak.data[m].mean(axis=0))
                self.assertIn("1～2 ns", win.meas_info.text())
                # time profile of the chosen wavelengths
                sw.w0.setValue(375)
                sw.w1.setValue(381)
                self.assertEqual(len(sw.c_prof.getData()[1]), len(t))
                # whole wavelength range: the profile is the sum over every column
                sw.w_all.click()
                np.testing.assert_allclose(sw.c_prof.getData()[1], win.streak.data.sum(axis=1))
                # time runs downwards (0 at the top)
                self.assertTrue(sw.img_plot.getViewBox().yInverted())
                # fits over time with the settings of the main window
                win.add_part("N2_SPS")
                sw.s_from.setValue(0)
                sw.s_to.setValue(4)
                sw.s_width.setValue(2)
                self.assertIn("2 回", sw.s_count.text())
                sw.run_series()
                wait(lambda: sw.worker is None)
                self.assertEqual(errors, [])
                self.assertEqual(len(sw.series), 2)
                self.assertTrue(all(r is not None for _, _, r, _ in sw.series))
                self.assertEqual(sw.table.rowCount(), 2)
                self.assertIn("回転温度", sw.quantity.currentText())
                self.assertEqual(len(sw.res_scatter.getData()[0]), 2)
                # the axis follows the main window: a manual shift moves the image
                left = sw.image.mapRectToParent(sw.image.boundingRect()).left()
                win.shift.setValue(1.0)
                win.redraw()
                self.assertAlmostEqual(sw.image.mapRectToParent(sw.image.boundingRect()).left(),
                                       left + 1.0, places=3)
                win.shift.setValue(0.0)
                # work state keeps the time window and the series settings
                path = d / "state.json"
                self.assertTrue(win.write_session(path))
                sw.t0.setValue(0.0)
                sw.s_width.setValue(1.0)
                wait(lambda: win.streak_range == (0.0, 2.0), 100)
                self.assertTrue(win.read_session(path))
                wait(lambda: win.worker is None and win.fit_worker is None)
                self.assertEqual(win.streak_range, (1.0, 2.0))
                self.assertEqual(sw.s_width.value(), 2.0)
                # an ordinary spectrum closes the streak view
                win.load_measured(str(d / "plain.csv"))
                self.assertIsNone(win.streak)
                self.assertFalse(sw.isVisible())
                self.assertNotIn("ストリーク", [win.tabs.tabText(i) for i in range(win.tabs.count())])
                self.assertTrue(sw.image_dock.isHidden())
                self.assertFalse(win.act_streak.isEnabled())
            finally:
                win.close()


@unittest.skipIf(gui is None, "PySide6 / pyqtgraph not installed")
class TestSensitivityBands(unittest.TestCase):
    def test_choose_bands(self):
        from tests.test_calibrate import TestCalibrate, axis_error, gauss
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

        def wait(cond, n=3000):
            for _ in range(n):
                app.processEvents()
                QtCore.QThread.msleep(20)
                if cond():
                    return

        TestCalibrate.setUpClass()
        x = TestCalibrate.x + axis_error(TestCalibrate.x)          # axis already right
        y = TestCalibrate.y + 8000 * gauss(TestCalibrate.x, 375.0, 0.5)
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            np.savetxt(d / "s.csv", np.column_stack([x, y]), delimiter=",")
            win = gui.MainWindow("N2_SPS")
            errors = []
            win.error = lambda title, text: errors.append(text)
            C = QtCore.Qt.CheckState
            try:
                wait(lambda: win.worker is None and win.lines is not None)
                win.lo.setValue(327)
                win.hi.setValue(432)
                win.fwhm.set(0.2)
                win.load_measured(str(d / "s.csv"))
                for k in ("N2_SPS", "N2p_FNS"):
                    win.add_part(k)
                win.cal_sdeg.setCurrentIndex(win.cal_sdeg.findData(2))
                win.cal_ssel.setCurrentIndex(win.cal_ssel.findData("strength"))
                win.calibrate_sensitivity()
                wait(lambda: win.cal_worker is None)
                self.assertEqual(errors, [])
                self.assertEqual(win.table_kind, "sensitivity")
                first = win.cal.sensitivity.rms

                def row(name):
                    return next(i for i, r in enumerate(win.sens_rows) if r[1] == name)
                t = win.cal_table
                self.assertEqual(t.item(row("N2_SPS v'=1"), 0).checkState(), C.Checked)
                # one band out: the curve is refit at once
                t.item(row("N2_SPS (1,3)"), 0).setCheckState(C.Unchecked)
                self.assertIsNone(win.cal_worker)
                self.assertLess(win.cal.sensitivity.rms, first)
                self.assertNotIn("N2_SPS (1,3)", [p["name"] for p in win.cal.sensitivity.points])
                self.assertEqual(t.item(row("N2_SPS v'=1"), 0).checkState(), C.PartiallyChecked)
                # a whole progression out, and back
                t.item(row("N2_SPS v'=0"), 0).setCheckState(C.Unchecked)
                groups = {p["group"] for p in win.cal.sensitivity.points}
                self.assertNotIn("N2_SPS v'=0", groups)
                t.item(row("N2_SPS v'=0"), 0).setCheckState(C.Checked)
                self.assertIn("N2_SPS v'=0", {p["group"] for p in win.cal.sensitivity.points})
                # the list "使う系列": a progression off and on, remembered for a new calculation
                L = win.cal_groups
                self.assertFalse(L.isHidden())
                item = {L.item(i).data(QtCore.Qt.ItemDataRole.UserRole): L.item(i)
                        for i in range(L.count())}
                self.assertIn("N2_SPS v'=1", item)
                item["N2_SPS v'=1"].setCheckState(C.Unchecked)
                self.assertNotIn("N2_SPS v'=1", {p["group"] for p in win.cal.sensitivity.points})
                self.assertEqual(win.groups_off(), {"N2_SPS v'=1"})
                self.assertEqual(t.item(row("N2_SPS v'=1"), 0).checkState(), C.Unchecked)
                item = {L.item(i).data(QtCore.Qt.ItemDataRole.UserRole): L.item(i)
                        for i in range(L.count())}
                item["N2_SPS v'=1"].setCheckState(C.Checked)
                self.assertIn("N2_SPS v'=1", {p["group"] for p in win.cal.sensitivity.points})
                self.assertEqual(win.groups_off(), set())
                self.assertIn("N2_SPS (1,3)", [p["name"] for p in win.cal.sensitivity.points])
                t.item(row("N2_SPS (1,3)"), 0).setCheckState(C.Unchecked)
                # correction curve with the points of each progression
                scat = [i for i in win.curve_s.getPlotItem().items
                        if isinstance(i, gui.pg.ScatterPlotItem)]
                self.assertGreaterEqual(len(scat), 2)
                # no ratio left: refused, the table keeps the last selection that worked
                before = win.cal.sensitivity.coef
                for g in {r[1] for r in win.sens_rows if r[0] == "group"}:
                    t.item(row(g), 0).setCheckState(C.Unchecked)
                self.assertTrue(errors)
                self.assertTrue(win.cal.sensitivity.points)
                errors.clear()
                # full redo with the checked bands
                t.item(row("N2_SPS v'=0"), 0).setCheckState(C.Checked)
                win.redo_sensitivity()
                wait(lambda: win.cal_worker is None)
                self.assertEqual(errors, [])
                self.assertIn("N2_SPS v'=0", {p["group"] for p in win.cal.sensitivity.points})
                self.assertNotIn("N2_SPS (1,3)", [p["name"] for p in win.cal.sensitivity.points])
                # the selection comes back with the work state
                chosen = [b["selected"] for b in win.cal.sensitivity.bands]
                path = d / "state.json"
                self.assertTrue(win.write_session(path))
                self.assertTrue(win.read_session(path))
                wait(lambda: win.worker is None and win.fit_worker is None)
                self.assertEqual([b["selected"] for b in win.cal.sensitivity.bands], chosen)
                self.assertTrue(win.cal_s_pick.isEnabled())
                del before
            finally:
                win.close()


@unittest.skipIf(gui is None, "PySide6 / pyqtgraph not installed")
class TestCurveMenu(unittest.TestCase):
    def test_show_and_hide_curves(self):
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        win = gui.MainWindow("N2_SPS")
        try:
            for _ in range(600):
                app.processEvents()
                QtCore.QThread.msleep(20)
                if win.worker is None and win.lines is not None:
                    break
            x = np.linspace(win.lo.value(), win.hi.value(), 500)
            win.measured = (x, 1 + np.exp(-((x - x.mean()) / 0.3) ** 2))
            win.meas_name = "m.csv"
            win.redraw()
            win._curve_menu()
            acts = {a.text(): a for a in win.curve_menu.actions()}
            self.assertIn("計算", acts)
            self.assertIn("実測", acts)
            self.assertIn("残差のグラフ", acts)
            self.assertNotIn("プレビュー", acts)           # nothing to show
            self.assertFalse(acts["すべて表示"].isEnabled())
            acts["実測"].setChecked(False)
            acts["残差のグラフ"].setChecked(False)
            self.assertFalse(win.c_meas.isVisible())
            self.assertFalse(win.resid.isVisibleTo(win))
            win.redraw()                                     # stays hidden
            self.assertFalse(win.c_meas.isVisible())
            self.assertTrue(win.c_sim.isVisible())
            win.c_sim.setVisible(False)                      # as a click on the legend
            self.assertIn("sim", win.hidden)
            win._curve_menu()
            acts = {a.text(): a for a in win.curve_menu.actions()}
            self.assertFalse(acts["計算"].isChecked())
            self.assertTrue(acts["すべて表示"].isEnabled())
            acts["すべて表示"].trigger()
            self.assertTrue(win.c_meas.isVisible() and win.c_sim.isVisible())
            self.assertTrue(win.resid.isVisibleTo(win))
            # the menu sits in the plot's own context menu
            self.assertIn(win.curve_menu.menuAction(), win.plot.getViewBox().menu.actions())
        finally:
            win.close()


@unittest.skipIf(gui is None, "PySide6 / pyqtgraph not installed")
class TestSplash(unittest.TestCase):
    def test_splash(self):
        from diatomspec.splash import show_splash
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        s = show_splash("9.9.9")
        try:
            self.assertTrue(s.isVisible())
            self.assertEqual((s.width(), s.height()), (460, 250))
            s.status("読み込み中")
            self.assertEqual(s.message(), "読み込み中")
            w = QtWidgets.QWidget()
            w.show()
            s.finish(w)
            app.processEvents()
            self.assertFalse(s.isVisible())
            w.close()
        finally:
            s.close()


@unittest.skipIf(gui is None, "PySide6 / pyqtgraph not installed")
class TestTransportTab(unittest.TestCase):
    @staticmethod
    def wait_for(app, tp, n):
        for _ in range(3000):
            app.processEvents()
            QtCore.QThread.msleep(20)
            if tp.worker is None and len(tp.history) >= n:
                return
        raise AssertionError("the calculation did not finish")

    def test_transport_tab(self):
        from tests.test_transport import split_files
        Q = QtCore.Qt.CheckState
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        with tempfile.TemporaryDirectory() as d:
            win = gui.MainWindow("N2_SPS")
            errors = []
            win.error = lambda title, text: errors.append(text)
            tp = win.transport
            curves = lambda plot: len(plot.listDataItems())
            try:
                win.show()
                tp.set_focus(True, remember=False)    # not the user's setting
                self.assertTrue(tp.dock.isHidden())
                win.tabs.setCurrentWidget(tp.settings_tab)
                self.assertFalse(tp.dock.isHidden())
                # the tab takes the room of the spectrum, and gives it back
                self.assertTrue(tp.focused)
                self.assertFalse(win.centralWidget().isVisible())
                win.tabs.setCurrentIndex(1)
                self.assertFalse(tp.focused)
                self.assertTrue(win.centralWidget().isVisible())
                self.assertTrue(tp.dock.isHidden())    # as it was before
                sw = win.streak_win                    # streak docks hidden, then back
                sw.show()
                app.processEvents()
                self.assertTrue(sw.image_dock.isVisible())
                win.tabs.setCurrentWidget(tp.settings_tab)
                self.assertFalse(sw.image_dock.isVisible())
                self.assertFalse(sw.side_dock.isVisible())
                win.tabs.setCurrentIndex(1)
                self.assertTrue(sw.image_dock.isVisible())
                self.assertTrue(sw.side_dock.isVisible())
                sw.hide()
                tp.set_focus(False, remember=False)
                win.tabs.setCurrentWidget(tp.settings_tab)
                self.assertFalse(tp.focused)
                self.assertTrue(win.centralWidget().isVisible())
                self.assertFalse(tp.dock.isHidden())
                tp.set_focus(True, remember=False)    # switched on while on the tab
                self.assertTrue(tp.focused)
                self.assertFalse(win.centralWidget().isVisible())
                tp.run()                                  # no cross sections yet
                self.assertEqual(len(errors), 1)
                # one file per gas, combined
                fx, fy = split_files(d)
                self.assertTrue(tp.load_cross_sections(fx))
                self.assertTrue(tp.load_cross_sections(fy))
                self.assertEqual(tp.files.count(), 2)
                self.assertEqual(tp.procs_table.rowCount(), 5)
                self.assertEqual([tp.mix.item(r, 0).text() for r in range(tp.mix.rowCount())],
                                 ["X", "Y"])
                self.assertIn("問題は見つかりませんでした", tp.issues.item(0).text())
                # the cross sections of the selected rows
                tp.procs_table.selectRow(2)
                self.assertEqual(curves(tp.x_plot), 1)
                self.assertIs(tp.view_tabs.currentWidget(), tp.frames["x"])
                # other ways to choose what the cross-section plot shows
                tp.xs_mode.setCurrentIndex(tp.xs_mode.findData("species"))
                tp.xs_species.setCurrentText("Y")
                self.assertEqual(tp.cross_section_rows(), [3, 4])
                self.assertEqual(curves(tp.x_plot), 2)
                tp.xs_mode.setCurrentIndex(tp.xs_mode.findData("all"))
                self.assertEqual(curves(tp.x_plot), 5)        # row 2 drawn on top, thick
                tp.procs_table.item(1, 0).setCheckState(Q.Unchecked)
                tp.xs_mode.setCurrentIndex(tp.xs_mode.findData("enabled"))
                self.assertEqual(tp.cross_section_rows(), [0, 2, 3, 4])
                tp.procs_table.item(1, 0).setCheckState(Q.Checked)
                tp.xs_mode.setCurrentIndex(tp.xs_mode.findData("selected"))
                self.assertEqual(curves(tp.x_plot), 1)
                # switching off the elastic table of X: an error, and no run
                tp.procs_table.item(0, 0).setCheckState(Q.Unchecked)
                self.assertFalse(tp.cs.blocks[0].enabled)
                self.assertTrue(any("ありません" in tp.issues.item(i).text()
                                    for i in range(tp.issues.count())))
                tp.run()
                self.assertEqual(len(errors), 2)
                self.assertIsNone(tp.worker)
                tp.enable_all()
                self.assertTrue(all(b.enabled for b in tp.cs.blocks))
                # one run
                tp.set_mixture({"X": 0.9, "Y": 0.1})
                self.assertEqual(tp.mixture(), {"X": 0.9, "Y": 0.1})
                tp.en_lo.setValue(20)
                tp.en_hi.setValue(1000)
                tp.en_n.setValue(5)
                tp.run()
                self.wait_for(app, tp, 1)
                res = tp.result
                self.assertEqual(len(res.en), 5)
                self.assertEqual(res.label, "X 90% Y 10%，300 K")
                self.assertEqual(curves(tp.q_plot), 1)
                checked = [tp.procs.item(i).text() for i in range(tp.procs.count())
                           if tp.procs.item(i).checkState() == Q.Checked]
                self.assertTrue(any("電離" in t for t in checked))
                self.assertEqual(curves(tp.k_plot), len(checked))
                tp.ratio_a.setCurrentIndex([c.kind for c in res.collisions].index("IONIZATION"))
                tp.ratio_b.setCurrentIndex([c.kind for c in res.collisions].index("EXCITATION"))
                tp.ratio_on.setChecked(True)
                self.assertEqual(curves(tp.k_plot), 1)
                tp.ratio_on.setChecked(False)
                self.assertEqual(curves(tp.f_plot), 1)
                # EEDF f and EEPF F = f / sqrt(energy)
                self.assertEqual(tp.dist_kind.currentData(), "eedf")
                it = tp.f_plot.listDataItems()[0]
                xf, yf = it.xData, it.yData
                tp.dist_kind.setCurrentIndex(tp.dist_kind.findData("eepf"))
                self.assertIn("EEPF", tp.f_plot.getAxis("left").labelText)
                it = tp.f_plot.listDataItems()[0]
                xp, yp = it.xData, it.yData
                k = len(xf) // 2
                j = int(np.argmin(np.abs(xp - xf[k])))
                self.assertAlmostEqual(yf[k] / yp[j], np.sqrt(xf[k]), delta=1e-6 * np.sqrt(xf[k]))
                tp.dist_kind.setCurrentIndex(tp.dist_kind.findData("eedf"))
                self.assertIn("EEDF", tp.f_plot.getAxis("left").labelText)
                # several E/N at once
                self.assertEqual(len(tp.checked_en()), 1)
                tp.check_eedf("even")
                self.assertEqual(len(tp.checked_en()), 5)
                self.assertEqual(curves(tp.f_plot), 5)
                tp.eedf_en.item(0).setCheckState(Q.Unchecked)
                self.assertEqual(curves(tp.f_plot), 4)
                tp.dist_log.setChecked(False)          # linear axis, from 0 eV
                self.assertFalse(tp.f_plot.plotItem.ctrl.logYCheck.isChecked())
                self.assertEqual(curves(tp.f_plot), 4)
                (x0, x1), (y0, y1) = tp.f_plot.viewRange()
                self.assertLess(abs(x0), 0.05 * x1)
                self.assertLess(abs(y0), 0.1 * y1)
                tp.dist_log.setChecked(True)
                tp.eedf_en.setCurrentRow(2)
                tp.check_eedf("one")
                self.assertEqual(tp.checked_en_indices(), [2])
                self.assertEqual(curves(tp.f_plot), 1)
                # a sweep of the fraction of Y: three more results, drawn together
                tp.set_sweep("fraction", 0, 20, 3, species="Y")
                self.assertIn("3 通り", tp.sw_note.text())
                tp.run()
                self.wait_for(app, tp, 4)
                self.assertEqual([r.label for r in tp.history[1:]], ["Y 0%", "Y 10%", "Y 20%"])
                self.assertEqual(len(tp.checked_results()), 3)
                self.assertEqual(tp.xaxis.currentData(), "param")   # chosen for a sweep
                tp.quantity.setCurrentIndex(tp.quantity.findData("eta_n"))
                self.assertEqual(curves(tp.q_plot), 1)
                x, y = tp.q_plot.listDataItems()[0].getData()
                self.assertEqual(list(x), [10.0, 20.0])            # 0 % has eta = 0 (log axis)
                tp.xaxis.setCurrentIndex(tp.xaxis.findData("en"))
                tp.quantity.setCurrentIndex(tp.quantity.findData("mean_energy"))
                self.assertEqual(curves(tp.q_plot), 3)
                self.assertEqual(curves(tp.f_plot), 3)
                tp.check_eedf("even")                  # 3 results x 5 E/N
                self.assertEqual(curves(tp.f_plot), 15)
                self.assertIn("線の種類は E/N", tp.f_plot.plotItem.titleLabel.text)
                p2 = pathlib.Path(d) / "eedf_sel.csv"
                ask = QtWidgets.QFileDialog.getSaveFileName
                QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (str(p2), ""))
                try:
                    next(a for a in tp.save_menu.actions()
                         if a.text() == "EEPF：チェックした E/N").trigger()
                finally:
                    QtWidgets.QFileDialog.getSaveFileName = ask
                with open(p2, encoding="utf-8-sig") as fp:
                    head = fp.read().splitlines()[1].split(",")
                self.assertEqual(len(head), 2 * 5)
                self.assertIn("EEPF", head[1])
                tp.check_eedf("one")
                tp.hist.item(0).setCheckState(Q.Checked)
                self.assertEqual(curves(tp.q_plot), 4)
                # renaming a result
                tp.hist.item(0).setText("基準")
                self.assertEqual(tp.history[0].label, "基準")
                # save menu
                texts = [a.text() for a in tp.save_menu.actions()]
                self.assertIn("速度係数：チェックした過程", texts)
                self.assertIn("EEDF：チェックした E/N", texts)
                self.assertIn("EEPF：全 E/N", texts)
                sub = tp.save_menu.actions()[0].menu()
                self.assertEqual(len(sub.actions()), 8 + 2)    # 8 quantities, separator, table
                p = pathlib.Path(d) / "sel.csv"
                ask = QtWidgets.QFileDialog.getSaveFileName
                QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (str(p), ""))
                try:
                    next(a for a in tp.save_menu.actions()
                         if a.text() == "速度係数：チェックした過程").trigger()
                    with open(p, encoding="utf-8-sig") as fp:
                        head = fp.read().splitlines()[1].split(",")
                    self.assertEqual(len(head), 1 + len(tp.checked_processes()))
                    cmp_menu = next(a.menu() for a in tp.save_menu.actions()
                                    if a.text().startswith("履歴の比較"))
                    cmp_menu.actions()[0].trigger()
                    with open(p, encoding="utf-8-sig") as fp:
                        head = fp.read().splitlines()[1].split(",")
                    self.assertEqual(head, ["E/N (Td)", "基準", "Y 0%", "Y 10%", "Y 20%"])
                finally:
                    QtWidgets.QFileDialog.getSaveFileName = ask
                files = tp.save_folder(folder=str(pathlib.Path(d) / "all"))
                self.assertEqual(len(files), 12)
                # history: save, clear, read again
                h = tp.save_history(path=str(pathlib.Path(d) / "h.json"))
                tp.clear_history()
                self.assertIsNone(tp.result)
                self.assertFalse(tp.save_btn.isEnabled())
                self.assertEqual(curves(tp.q_plot), 0)
                self.assertTrue(tp.load_history(path=h))
                self.assertEqual([r.label for r in tp.history], ["基準", "Y 0%", "Y 10%", "Y 20%"])
                tp.hist.setCurrentRow(0)
                tp.remove_result()
                self.assertEqual(len(tp.history), 3)
                # removing a file removes its processes
                tp.files.setCurrentRow(1)
                tp.remove_file()
                self.assertEqual(tp.procs_table.rowCount(), 3)
                self.assertEqual(errors[2:], [])
            finally:
                win.close()


@unittest.skipIf(gui is None, "PySide6 / pyqtgraph not installed")
class TestRatioPanel(unittest.TestCase):
    def test_ratio_panel(self):
        from diatomspec.streak import Streak
        from tests.test_ratio_en import toy_air
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        with tempfile.TemporaryDirectory() as d:
            win = gui.MainWindow("N2_SPS")
            errors = []
            win.error = lambda title, text: errors.append(text)
            tp, rp = win.transport, win.transport.ratio
            try:
                win.show()
                self.assertFalse(rp.compute())           # nothing computed yet
                self.assertEqual(len(errors), 1)
                self.assertTrue(tp.load_cross_sections(toy_air(d)))
                tp.set_mixture({"N2": 0.8, "O2": 0.2})
                tp.en_lo.setValue(80)
                tp.en_hi.setValue(3000)
                tp.en_n.setValue(12)
                tp.run()
                TestTransportTab.wait_for(app, tp, 1)
                self.assertTrue(rp.compute())
                self.assertIs(tp.view_tabs.currentWidget(), rp.view)
                cal = rp.cal
                self.assertIn("フランク・コンドン", rp.cal_info.text())
                self.assertGreaterEqual(len(rp.cal_plot.listDataItems()), 3)
                # a measured ratio
                rp.ratio_in.setText(f"{cal.R[5]:.10g} 1e-9")
                out = rp.from_ratio()
                self.assertAlmostEqual(out[0][1] / cal.en[5], 1, delta=1e-6)
                self.assertTrue(np.isnan(out[1][1]))
                self.assertIn("範囲", rp.ratio_out.text())
                # the loaded spectrum
                x = np.linspace(375, 395, 2001)
                r0 = cal.R[6]
                y = 5 + r0 * 100 * np.exp(-((x - 391.1) / 0.2) ** 2) \
                    + 100 * np.exp(-((x - 380.1) / 0.2) ** 2)
                win.measured = (x, y)
                self.assertAlmostEqual(rp.from_spectrum() / r0, 1, delta=0.02)
                # a streak image: the same spectrum in every row, weaker early on
                t = np.linspace(0, 20, 81)
                rows = np.array([(1 - np.exp(-tt / 3)) * y for tt in t])
                win.streak = Streak(x, t, rows, name="toy")
                rp.correct.setChecked(False)
                self.assertTrue(rp.from_streak())
                tt, r, mid, lo, hi, unit, _ = rp.series
                self.assertEqual(len(tt), 81)
                self.assertAlmostEqual(np.nanmedian(mid[10:]) / cal.en[6], 1, delta=0.03)
                self.assertGreater(len(rp.en_plot.listDataItems()), 0)
                # a CSV time series, with the correction
                q = pathlib.Path(d) / "s.csv"
                q.write_text("t (ns),FNS,SPS\n" + "\n".join(
                    f"{a},{r0 * b},{b}" for a, b in zip(range(40), np.linspace(1, 2, 40))),
                    encoding="utf-8")
                rp.correct.setChecked(True)
                self.assertTrue(rp.from_csv(path=str(q)))
                self.assertEqual(rp.series[5], "ns")
                # cross sections of single levels: used for the rates only
                from tests.test_ratio_en import toy_levels
                before = rp.cal.R.copy()
                self.assertTrue(rp.load_levels(str(toy_levels(d))))
                self.assertIn("EEDF から計算", rp.cal_info.text())
                self.assertFalse(np.allclose(rp.cal.R, before))
                rp.clear_levels()
                np.testing.assert_allclose(rp.cal.R, before)
                # the constants
                from diatomspec.ratio_gui import ConstantsDialog
                dlg = ConstantsDialog(rp.constants, win)
                self.assertEqual([c.key for c in dlg.constants()], [c.key for c in rp.constants])
                dlg.table.item(0, 2).setText("1e9")             # outside its range
                with self.assertRaises(ValueError):
                    dlg.constants()
                dlg.close()
                # saving
                self.assertTrue(pathlib.Path(rp.save_calibration(path=str(pathlib.Path(d) / "c.csv"))).exists())
                self.assertTrue(pathlib.Path(rp.save_series_csv(path=str(pathlib.Path(d) / "e.csv"))).exists())
                self.assertEqual(errors[1:], [])
            finally:
                win.close()


@unittest.skipIf(gui is None, "PySide6 / pyqtgraph not installed")
class TestRangeAndResidual(unittest.TestCase):
    def test_fit_range_and_residual_axis(self):
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        win = gui.MainWindow("N2_SPS")
        win.error = lambda title, text: self.fail(text)

        def settle():
            for _ in range(400):
                app.processEvents()
                QtCore.QThread.msleep(10)
                if win.worker is None:
                    break
            for _ in range(20):
                app.processEvents()
        try:
            win.resize(1200, 800)
            win.show()
            settle()
            self.assertFalse(win.fit_range_btn.isEnabled())
            with tempfile.TemporaryDirectory() as d:
                p = pathlib.Path(d) / "m.csv"
                x = np.linspace(355.0, 410.0, 1101)
                y = 1 + np.exp(-((x - 380.4) / 0.3) ** 2)
                p.write_text("\n".join(f"{a},{b}" for a, b in zip(x, y)), encoding="utf-8")
                win.lo.setValue(300)
                win.hi.setValue(450)
                win.load_measured(str(p), fit_range=False)     # range kept
                self.assertEqual((win.lo.value(), win.hi.value()), (300, 450))
                self.assertTrue(win.fit_range_btn.isEnabled())
                win.fit_range_btn.click()                       # the button
                self.assertAlmostEqual(win.lo.value(), 355.0, places=3)
                self.assertAlmostEqual(win.hi.value(), 410.0, places=3)
                win.lo.setValue(300)
                win.load_measured(str(p), fit_range=True)       # on loading
                self.assertAlmostEqual(win.lo.value(), 355.0, places=3)
                settle()
                # the residual plot shows the same wavelengths as the spectrum
                self.assertTrue(win.resid.isVisible())
                np.testing.assert_allclose(win.resid.viewRange()[0], win.plot.viewRange()[0])
                win.plot.setXRange(370, 390, padding=0)
                np.testing.assert_allclose(win.resid.viewRange()[0], [370, 390])
                win.resid.setXRange(360, 380, padding=0)
                np.testing.assert_allclose(win.plot.viewRange()[0], [360, 380])
                # and at the same place on the screen
                pa = win.plot.getViewBox().mapViewToScene(QtCore.QPointF(375, 0))
                pb = win.resid.getViewBox().mapViewToScene(QtCore.QPointF(375, 0))
                ga = win.plot.mapToGlobal(win.plot.mapFromScene(pa)).x()
                gb = win.resid.mapToGlobal(win.resid.mapFromScene(pb)).x()
                self.assertLessEqual(abs(ga - gb), 2)
                win.clear_measured()
                self.assertFalse(win.fit_range_btn.isEnabled())
        finally:
            win.close()


@unittest.skipIf(gui is None, "PySide6 / pyqtgraph not installed")
class TestDocksAndFrames(unittest.TestCase):
    def test_full_window_and_frames(self):
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        win = gui.MainWindow("N2_SPS")
        win.error = lambda title, text: self.fail(text)
        tp, sw = win.transport, win.streak_win
        D = QtWidgets.QDockWidget.DockWidgetFeature
        try:
            win.resize(1200, 800)
            win.show()
            tp.set_focus(False, remember=False)
            # no detaching
            for d in (tp.dock, sw.image_dock, sw.side_dock):
                self.assertFalse(d.features() & D.DockWidgetFloatable)
                self.assertIsInstance(d.titleBarWidget(), gui.DockTitle if hasattr(gui, "DockTitle")
                                      else QtWidgets.QWidget)
            settings = win.findChild(QtWidgets.QDockWidget, "settings")
            tp.show_dock()
            app.processEvents()
            title = tp.dock.titleBarWidget()
            self.assertEqual(title.full.text(), "全画面")
            title.full.click()                                  # the dock fills the window
            app.processEvents()
            self.assertTrue(win.docks.is_full(tp.dock))
            self.assertFalse(settings.isVisible())
            self.assertFalse(win.centralWidget().isVisible())
            self.assertEqual(title.full.text(), "元に戻す")
            title.full.click()                                  # and back
            app.processEvents()
            self.assertFalse(win.docks.is_full())
            self.assertTrue(settings.isVisible())
            self.assertTrue(win.centralWidget().isVisible())
            self.assertTrue(tp.dock.isVisible())
            win.docks.maximize(tp.dock)                          # Esc, or closing it, also restores
            tp.dock.close()
            for _ in range(5):
                app.processEvents()
            self.assertFalse(win.docks.is_full())
            self.assertTrue(settings.isVisible())
            # coloured frames: the same colour left and right
            from diatomspec.transport_gui import FRAME
            for key in ("q", "k", "f", "x"):
                g = tp.settings_tab.widget().findChild(QtWidgets.QGroupBox, f"tint_{key}")
                self.assertIsNotNone(g, key)
                self.assertIn(FRAME[key], g.styleSheet())
                self.assertIn(FRAME[key], tp.frames[key].styleSheet())
            self.assertIn(FRAME["ratio"], tp.ratio.group.styleSheet())
        finally:
            win.close()


@unittest.skipIf(gui is None, "PySide6 / pyqtgraph not installed")
class TestAtomSystems(unittest.TestCase):
    def test_atom_controls(self):
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        win = gui.MainWindow("N2_SPS")
        win.error = lambda title, text: self.fail(text)

        def settle():
            for _ in range(500):
                app.processEvents()
                QtCore.QThread.msleep(10)
                if win.worker is None and win.lines is not None:
                    break
        try:
            win.show()
            settle()
            # molecules, a separator, then atoms
            keys = [win.system.itemData(i) for i in range(win.system.count())]
            first_atom = keys.index("Ar_I") if "Ar_I" in keys else -1
            self.assertGreater(first_atom, keys.index("N2_SPS"))
            win.system.setCurrentIndex(win.system.findData("Ar_I"))
            win.on_system()
            settle()
            self.assertTrue(win.lines.atom)
            self.assertFalse(win.form_system.isRowVisible(win.vu))
            self.assertTrue(win.form_system.isRowVisible(win.atom_int))
            self.assertFalse(win.form_temp.isRowVisible(win.tvib))
            self.assertEqual(win.form_temp.labelForField(win.trot).text(), "励起温度")
            n = len(win.lines)
            win.atom_int.setCurrentIndex(win.atom_int.findData("nist"))     # recomputed
            win.lines = None
            settle()
            self.assertNotEqual(len(win.lines), n)
            self.assertFalse(win.trot.isEnabled())
            # back to a molecule: the usual controls
            win.system.setCurrentIndex(win.system.findData("N2_SPS"))
            win.on_system()
            settle()
            self.assertTrue(win.form_system.isRowVisible(win.vu))
            self.assertEqual(win.form_temp.labelForField(win.trot).text(), "回転温度")
            self.assertTrue(win.trot.isEnabled())
        finally:
            win.close()


@unittest.skipIf(gui is None, "PySide6 / pyqtgraph not installed")
class TestIdentifyPanel(unittest.TestCase):
    def test_identify_and_hand_over(self):
        from diatomspec import fit
        from diatomspec.spectrum import convolve_lines
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        c = fit.system_component("Ar_I")
        x, y = convolve_lines(c.lines.pos["wavelength_air"], c.lines.intensity("emission", 9000.0),
                              740, 860, 0.05, "gaussian", 0.3)
        y = y / y.max() + 0.01 + 0.002 * np.random.default_rng(0).standard_normal(len(x))
        win = gui.MainWindow("N2_SPS")
        win.error = lambda title, text: self.fail(text)
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "ar.csv"
            np.savetxt(p, np.c_[x, y], delimiter=",")
            try:
                win.show()
                win.load_measured(str(p), fit_range=True)
                win.fwhm.set(0.3)
                panel = win.ident
                panel.refine.setChecked(False)
                panel.set_checked(["Ar_I", "Ne_I", "Kr_I"])
                self.assertEqual(sorted(panel.checked()), ["Ar_I", "Kr_I", "Ne_I"])
                panel.run()
                for _ in range(3000):
                    app.processEvents()
                    QtCore.QThread.msleep(10)
                    if panel.worker is None and panel.result is not None:
                        break
                r = panel.result
                self.assertIsNotNone(r)
                self.assertEqual([c.key for c in r.candidates if c.detected], ["Ar_I"])
                self.assertGreater(panel.table.rowCount(), 10)
                row = [panel.table.item(0, j).text() for j in range(6)]
                self.assertEqual(row[2], "位置・強度")
                self.assertTrue(row[3].startswith("Ar I"))
                self.assertIn("検出されず：", panel.summary.text())
                self.assertTrue(panel.marks)                    # labels on the plot
                # the text is beside its line, not on it
                win.plot.grab()
                for m in panel.marks:
                    x0 = m.mapToScene(m.boundingRect().center()).x()
                    box = m.label.mapRectToScene(m.label.boundingRect())
                    self.assertGreaterEqual(box.left(), x0 - 1)
                # the legend is above the plot area, and back in it afterwards
                def legend_over_plot():
                    app.processEvents()                         # lay out
                    a = win.legend.mapRectToScene(win.legend.boundingRect())
                    vb = win.plot.getViewBox()
                    return a.bottom() > vb.mapRectToScene(vb.boundingRect()).top() + 1
                self.assertFalse(legend_over_plot())
                # one legend entry per species; hiding it hides its lines
                names = [lab.text for _, lab in win.legend.items]
                self.assertEqual(names.count("ピーク：Ar I"), 1)
                item, lines = panel.mark_groups["Ar_I"]
                item.setVisible(False)                          # what a click on the legend does
                self.assertFalse(any(m.isVisible() for m in lines))
                panel.draw_marks()                              # e.g. after a zoom
                item, lines = panel.mark_groups["Ar_I"]
                self.assertFalse(any(m.isVisible() for m in lines))
                win.set_curve_shown("peak:Ar_I", True)
                self.assertTrue(lines and all(m.isVisible() for m in lines))
                self.assertTrue(panel.save_btn.isEnabled())
                n = len(win.parts)
                panel.add_to_fit()
                self.assertEqual([q["name"] for q in win.parts[n:]], ["Ar_I"])
                panel.add_to_fit()                              # not twice
                self.assertEqual(len(win.parts), n + 1)
                win.clear_measured()
                self.assertIsNone(panel.result)
                self.assertFalse(panel.marks)
                win.plot.grab()
                self.assertTrue(legend_over_plot())
                self.assertFalse(any("ピーク" in lab.text for _, lab in win.legend.items))
            finally:
                win.close()

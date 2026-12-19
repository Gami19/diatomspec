"""Streak camera panels of the GUI: image, time window, time profile, fits over time.

The main window keeps the measured spectrum; these panels choose which rows of the
streak image (time window) make it, and fit a series of time windows with the fit
settings of the main window. They live in the main window, only while streak data
are loaded: the image in a dock above the spectrum (wavelength axes linked), the time
profile and the results in a dock at the right, and the settings in a "ストリーク" tab
of the settings panel. The docks can be moved or floated (another screen).
"""
from __future__ import annotations

import pathlib
import time
import traceback

import numpy as np
from PySide6 import QtCore, QtWidgets
import pyqtgraph as pg

from .streak import Streak, series_table, write_series

Qt = QtCore.Qt


class SeriesWorker(QtCore.QThread):
    """Fits every time window; spectra are prepared beforehand by `prepare`."""
    progress = QtCore.Signal(int, int)
    finished_ok = QtCore.Signal(object, float)
    failed = QtCore.Signal(str, str)

    def __init__(self, streak, windows, prepare, parts, cache, options, parent=None):
        super().__init__(parent)
        self.streak, self.windows, self.prepare = streak, windows, prepare
        self.parts, self.cache, self.options = parts, cache, options
        self.stop = False

    def run(self):
        from .fit import fit_spectrum
        from .gui import make_components
        t0 = time.perf_counter()
        try:
            comps = make_components(self.parts, self.cache)
            rows = []
            for k, (a, b) in enumerate(self.windows):
                if self.stop:
                    break
                try:
                    x, y, drop = self.prepare(self.streak.spectrum(a, b), (a, b))
                    rows.append((a, b, fit_spectrum(x, y, comps, drop=drop, **self.options), ""))
                except ValueError as exc:
                    rows.append((a, b, None, str(exc)))
                self.progress.emit(k + 1, len(self.windows))
            self.finished_ok.emit(rows, time.perf_counter() - t0)
        except Exception as exc:
            self.failed.emit(str(exc) or type(exc).__name__, traceback.format_exc())


def _spin(decimals, lo, hi, step, suffix=""):
    s = QtWidgets.QDoubleSpinBox()
    s.setDecimals(decimals)
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setSuffix(suffix)
    s.setKeyboardTracking(False)
    s.setMinimumWidth(70)               # the wide range must not widen the settings panel
    return s


def _uniform(v, z, axis):
    """(evenly spaced v, z interpolated along axis) if v is not evenly spaced."""
    d = np.diff(v)
    if len(v) < 3 or np.ptp(d) <= 0.01 * abs(np.median(d)):
        return v, z
    u = np.linspace(v[0], v[-1], len(v))
    f = np.interp(u, v, np.arange(len(v)))
    i = np.minimum(np.floor(f).astype(int), len(v) - 2)
    f = f - i
    if axis == 0:
        return u, z[i] * (1 - f)[:, None] + z[i + 1] * f[:, None]
    return u, z[:, i] * (1 - f) + z[:, i + 1] * f


# notes that make a result doubtful (others, such as the inflated errors, only inform)
DOUBT = ("収束しませんでした", "探索範囲の端", "決まっていません", "強度が 0", "J の上限")


def doubtful(result):
    return result is None or any(k in n for n in result.notes for k in DOUBT)


QUANTITY_NAMES = ((" T_rot (K)", " 回転温度 (K)"), (" T_exc (K)", " 励起温度 (K)"), (" T_vib (K)", " 振動温度 (K)"),
                  (" share (%)", " 寄与 (%)"), ("FWHM Gauss", "線幅（ガウス）"),
                  ("FWHM Lorentz", "線幅（ローレンツ）"), ("shift added to x", "波長の補正"),
                  ("residual rms (%)", "残差 rms (%)"), ("R2", "決定係数 R²"),
                  ("cm-1", "cm⁻¹"), ("N(v'=", "占有数 (v′="))


def japanese(name):
    for a, b in QUANTITY_NAMES:
        name = name.replace(a, b)
    return name


class StreakPanel(QtCore.QObject):
    """Docks and settings tab of the main window (main) for streak camera data."""

    TAB = "ストリーク"

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.streak: Streak | None = None
        self.series = None            # [(a, b, FitResult | None, message)]
        self.worker = None
        self._sized = False
        self._build()
        self.spectrum_timer = QtCore.QTimer(self)
        self.spectrum_timer.setSingleShot(True)
        self.spectrum_timer.setInterval(150)
        self.spectrum_timer.timeout.connect(self.send_window)

    # ------------------------------------------------------------ construction
    def _build(self):
        W = QtWidgets
        pg.setConfigOptions(antialias=True)
        self.img_plot = pg.PlotWidget()
        self.img_plot.setLabel("left", "時間")
        self.img_plot.invertY(True)          # time runs downwards, 0 at the top
        self.image = pg.ImageItem(axisOrder="row-major")
        self.image.setColorMap(pg.colormap.get("inferno"))
        self.img_plot.addItem(self.image)
        # On the image only the two edges of each range are drawn, so the image stays
        # readable; the filled bands can be turned on in the settings tab.
        self.t_region = pg.LinearRegionItem(orientation="horizontal",
                                            pen=pg.mkPen("#6cb2ff", width=1.5))
        self.w_region = pg.LinearRegionItem(orientation="vertical",
                                            pen=pg.mkPen("#ffd166", width=1.5))
        for r in (self.t_region, self.w_region):
            r.setZValue(10)
            self.img_plot.addItem(r)

        self.prof_plot = pg.PlotWidget()
        self.prof_plot.setLabel("left", "強度（選んだ波長の和）")
        self.c_prof = self.prof_plot.plot(pen=pg.mkPen("#ffd166", width=1.2))
        self.prof_region = pg.LinearRegionItem(brush=pg.mkBrush(110, 180, 255, 40),
                                               pen=pg.mkPen("#6cb2ff", width=1.5))
        self.prof_plot.addItem(self.prof_region)

        self.res_plot = pg.PlotWidget()
        self.res_scatter = pg.ScatterPlotItem(size=7)
        self.res_line = self.res_plot.plot(pen=pg.mkPen("#6cb2ff", width=1))
        self.res_err = pg.ErrorBarItem(beam=0.0, pen=pg.mkPen("#6cb2ff", width=1))
        self.res_plot.addItem(self.res_err)
        self.res_plot.addItem(self.res_scatter)
        self.prof_plot.setXLink(self.res_plot)
        for p in (self.img_plot, self.prof_plot, self.res_plot):
            p.showGrid(x=True, y=True, alpha=0.15)
            p.getAxis("left").setWidth(62)
            p.getAxis("bottom").enableAutoSIPrefix(False)
            p.getAxis("left").enableAutoSIPrefix(False)

        # the image shares the wavelength axis of the spectrum below it
        self.img_plot.setXLink(self.main.plot)
        self.img_plot.setMinimumHeight(160)
        right = W.QSplitter(Qt.Orientation.Vertical)
        right.addWidget(self.prof_plot)
        right.addWidget(self.res_plot)
        right.setMinimumWidth(260)

        # ---- controls
        self.info = W.QLabel()
        self.info.setWordWrap(True)
        self.vmax = _spin(1, 50, 100, 0.5, " %")
        self.vmax.setValue(99.8)
        self.vmax.setToolTip("色の上限にする強度のパーセンタイル")
        g0 = W.QGroupBox("データ")
        f = W.QFormLayout(g0)
        f.addRow(self.info)
        f.addRow("色の上限", self.vmax)
        self.bands = W.QCheckBox("選んだ範囲を画像の上で帯で塗る")
        self.bands.setToolTip("オフのときは，範囲の両端の線だけを描きます．")
        self.bands.setChecked(self.main.settings.value("streak_bands", False, type=bool)
                              if hasattr(self.main, "settings") else False)
        f.addRow(self.bands)

        self.t0, self.t1 = _spin(3, -1e6, 1e6, 0.1), _spin(3, -1e6, 1e6, 0.1)
        self.t_all = W.QPushButton("全時間")
        h = W.QHBoxLayout()
        h.addWidget(self.t0, 1)
        h.addWidget(W.QLabel("～"))
        h.addWidget(self.t1, 1)
        h.addWidget(self.t_all)
        self.t_note = W.QLabel("この時間の平均スペクトルが「実測とフィット」に入ります．"
                               "画像の青い線（範囲の両端）をドラッグしても選べます．")
        self.t_note.setWordWrap(True)
        g1 = W.QGroupBox("スペクトルに使う時間")
        f = W.QFormLayout(g1)
        f.addRow(h)
        f.addRow(self.t_note)

        self.w0, self.w1 = _spin(2, 0, 1e6, 0.1), _spin(2, 0, 1e6, 0.1)
        self.w_all = W.QPushButton("全波長")
        h = W.QHBoxLayout()
        h.addWidget(self.w0, 1)
        h.addWidget(W.QLabel("～"))
        h.addWidget(self.w1, 1)
        h.addWidget(self.w_all)
        g2 = W.QGroupBox("時間変化を見る範囲（黄色の線）")
        f = W.QFormLayout(g2)
        f.addRow(h)

        self.s_from, self.s_to = _spin(3, -1e6, 1e6, 0.5), _spin(3, -1e6, 1e6, 0.5)
        self.s_width, self.s_step = _spin(3, 0.001, 1e6, 0.1), _spin(3, 0, 1e6, 0.1)
        self.s_step.setSpecialValueText("幅と同じ")
        h = W.QHBoxLayout()
        h.addWidget(self.s_from, 1)
        h.addWidget(W.QLabel("～"))
        h.addWidget(self.s_to, 1)
        self.s_count = W.QLabel()
        self.s_run = W.QPushButton("時間ごとにフィット")
        self.s_stop = W.QPushButton("中止")
        self.s_stop.setEnabled(False)
        self.s_bar = W.QProgressBar()
        self.s_bar.setTextVisible(True)
        self.s_bar.hide()
        hb = W.QHBoxLayout()
        hb.addWidget(self.s_run, 1)
        hb.addWidget(self.s_stop)
        hint = W.QLabel("発光系，振動分布，線幅，範囲などの設定は「実測とフィット」タブのものを使います．"
                        "校正と飽和の設定もそのまま使います．")
        hint.setWordWrap(True)
        g3 = W.QGroupBox("時間ごとのフィット")
        f = W.QFormLayout(g3)
        f.addRow("時間の範囲", h)
        f.addRow("1回の幅", self.s_width)
        f.addRow("間隔", self.s_step)
        f.addRow(self.s_count)
        f.addRow(hint)
        f.addRow(hb)
        f.addRow(self.s_bar)

        self.quantity = W.QComboBox()
        self.table = W.QTableWidget(0, 0)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setMinimumHeight(200)
        self.s_save = W.QPushButton("結果を CSV に保存…")
        self.s_save.setEnabled(False)
        self.s_notes = W.QLabel()
        self.s_notes.setWordWrap(True)
        g4 = W.QGroupBox("結果")
        f = W.QFormLayout(g4)
        f.addRow("グラフに表示", self.quantity)
        f.addRow(self.table)
        f.addRow(self.s_notes)
        f.addRow(self.s_save)

        panel = W.QWidget()
        v = W.QVBoxLayout(panel)
        for g in (g0, g1, g2, g3, g4):
            v.addWidget(g)
        v.addStretch(1)
        area = W.QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setWidget(panel)
        for kind in (W.QComboBox, W.QAbstractSpinBox):
            for w in panel.findChildren(kind):
                w.installEventFilter(self.main.wheel_guard)
        self.settings_tab = area
        D = W.QDockWidget.DockWidgetFeature
        self.image_dock = W.QDockWidget("ストリーク画像", self.main)
        self.image_dock.setObjectName("streak_image")
        self.side_dock = W.QDockWidget("時間変化とフィットの結果", self.main)
        self.side_dock.setObjectName("streak_results")
        for d, w in ((self.image_dock, self.img_plot), (self.side_dock, right)):
            d.setWidget(w)
            d.setFeatures(D.DockWidgetMovable | D.DockWidgetClosable)
            self.main.docks.install(d)
            d.hide()
        self.main.addDockWidget(Qt.DockWidgetArea.TopDockWidgetArea, self.image_dock)
        self.main.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.side_dock)

        self.t_region.sigRegionChanged.connect(self.on_t_region)
        self.prof_region.sigRegionChanged.connect(self.on_prof_region)
        self.w_region.sigRegionChanged.connect(self.on_w_region)
        for s in (self.t0, self.t1):
            s.valueChanged.connect(self.on_t_spin)
        for s in (self.w0, self.w1):
            s.valueChanged.connect(self.on_w_spin)
        for s in (self.s_from, self.s_to, self.s_width, self.s_step):
            s.valueChanged.connect(self.update_count)
        self.t_all.clicked.connect(self.whole_time)
        self.w_all.clicked.connect(self.whole_wavelength)
        self.vmax.valueChanged.connect(self.draw_image)
        self.bands.toggled.connect(self.show_bands)
        self.show_bands(self.bands.isChecked(), remember=False)
        self.s_run.clicked.connect(self.run_series)
        self.s_stop.clicked.connect(self.stop_series)
        self.s_save.clicked.connect(self.save_series)
        self.quantity.currentIndexChanged.connect(self.draw_series)
        self.apply_theme()

    BAND_BRUSHES = {"t": (110, 180, 255, 40), "w": (255, 210, 100, 35)}

    def show_bands(self, on, remember=True):
        """Fill the chosen ranges on the image, or draw only their edges."""
        for key, r in (("t", self.t_region), ("w", self.w_region)):
            rgba = self.BAND_BRUSHES[key]
            r.setBrush(pg.mkBrush(*rgba) if on else pg.mkBrush(0, 0, 0, 0))
            r.setHoverBrush(pg.mkBrush(*rgba[:3], rgba[3] + 25) if on
                            else pg.mkBrush(*rgba[:3], 18))
            r.update()
        if remember and hasattr(self.main, "settings"):
            self.main.settings.setValue("streak_bands", bool(on))

    def apply_theme(self):
        c = getattr(self.main, "colors", None)
        if c is None:                   # the main window sets its theme after building
            return
        for p in (self.img_plot, self.prof_plot, self.res_plot):
            p.setBackground(c["back"])
            for side in ("left", "bottom"):
                ax = p.getAxis(side)
                ax.setPen(c["faint"])
                ax.setTextPen(c["fore"])

    # ------------------------------------------------------------ data
    def set_streak(self, streak: Streak, t_range=None, series=None):
        self.stop_series()
        self.streak = streak
        self.series = None
        self.s_save.setEnabled(False)
        self.table.setRowCount(0)
        self.quantity.clear()
        self.s_notes.setText("")
        t, u = streak.time, streak.time_unit
        span = t[-1] - t[0]
        self.info.setText(f"{streak.name}\n{len(t)} 行 × {len(streak.wavelength)} 列，"
                          f"\n{t[0]:g}～{t[-1]:g} {u}（{np.min(np.diff(t)):.3g}～{np.max(np.diff(t)):.3g} {u}/行），\n"
                          f"{streak.wavelength[0]:.2f}～{streak.wavelength[-1]:.2f} nm（ファイルの値）")
        for s in (self.t0, self.t1, self.s_from, self.s_to, self.s_width, self.s_step):
            s.setSuffix(f" {u}")
        self.img_plot.setLabel("left", f"時間 ({u})")
        self.prof_plot.setLabel("bottom", f"時間 ({u})")
        self.res_plot.setLabel("bottom", f"時間 ({u})")
        a, b = t_range if t_range else (t[0], t[-1])
        widgets = (self.t0, self.t1, self.s_from, self.s_to, self.s_width, self.s_step)
        blockers = [QtCore.QSignalBlocker(w) for w in widgets]
        self.t0.setValue(a)
        self.t1.setValue(b)
        s = series or {}
        self.s_from.setValue(s.get("from", t[0]))
        self.s_to.setValue(s.get("to", t[-1]))
        self.s_width.setValue(s.get("width", round(span / 20, 3) or 1.0))
        self.s_step.setValue(s.get("step", 0.0))
        del blockers
        self.update_count()
        self.redraw_all()

    def settings(self) -> dict:
        return dict(range=[self.t0.value(), self.t1.value()], **{"from": self.s_from.value()},
                    to=self.s_to.value(), width=self.s_width.value(), step=self.s_step.value())

    def axis_values(self):
        """Pixel positions of the wavelength columns on the main window's axis."""
        return self.main.streak_axis(self.streak.wavelength)

    def redraw_all(self):
        """Image and regions after a change of the data, axis or calibration."""
        if self.streak is None:
            return
        x = self.axis_values()
        self.img_plot.setLabel("bottom", self.main.axis_label())
        lo, hi = float(np.min(x)), float(np.max(x))
        with QtCore.QSignalBlocker(self.w_region), QtCore.QSignalBlocker(self.w0), \
                QtCore.QSignalBlocker(self.w1):
            w0, w1 = sorted(self.w_region.getRegion()) if self.w_region.isVisible() else (0, 0)
            if not (lo <= w0 < w1 <= hi):
                k = int(np.argmax(self.streak.data.sum(axis=0)))
                c, h = x[k], 0.01 * (hi - lo)
                w0, w1 = c - h, c + h
            self.w_region.setBounds((lo, hi))
            self.w_region.setRegion((w0, w1))
            for s in (self.w0, self.w1):
                s.setRange(min(lo, hi), max(lo, hi))
            self.w0.setValue(w0)
            self.w1.setValue(w1)
        t = self.streak.time
        with QtCore.QSignalBlocker(self.t_region), QtCore.QSignalBlocker(self.prof_region):
            for r in (self.t_region, self.prof_region):
                r.setBounds((t[0], t[-1]))
                r.setRegion((self.t0.value(), self.t1.value()))
        self.draw_image()
        self.draw_profile()
        # time only: the wavelength range follows the spectrum (linked axes)
        self.img_plot.setYRange(t[0], t[-1], padding=0.01)
        self.prof_plot.setXRange(t[0], t[-1], padding=0.02)    # the result plot follows
        self.prof_plot.enableAutoRange(axis="y")

    def draw_image(self, *_):
        if self.streak is None:
            return
        x, t = self.axis_values(), self.streak.time
        z = self.streak.data
        if x[0] > x[-1]:
            x, z = x[::-1], z[:, ::-1]
        # the image is drawn on uniform axes: resample rows and columns that are not
        # evenly spaced (sweep linearity corrected by the camera software, calibrated axis)
        t, z = _uniform(t, z, axis=0)
        x, z = _uniform(x, z, axis=1)
        top = float(np.percentile(z, self.vmax.value()))
        self.image.setImage(z, levels=(0.0, top if top > 0 else float(z.max()) or 1.0))
        dx = (x[-1] - x[0]) / (len(x) - 1)
        dt = (t[-1] - t[0]) / (len(t) - 1)
        self.image.setRect(QtCore.QRectF(x[0] - dx / 2, t[0] - dt / 2,
                                         x[-1] - x[0] + dx, t[-1] - t[0] + dt))

    def draw_profile(self):
        if self.streak is None:
            return
        x = self.axis_values()
        w0, w1 = sorted(self.w_region.getRegion())
        m = (x >= w0) & (x <= w1)
        if not m.any():
            m[np.argmin(abs(x - (w0 + w1) / 2))] = True
        self.c_prof.setData(self.streak.time, self.streak.data[:, m].sum(axis=1))

    # ------------------------------------------------------------ regions
    def _set_t(self, a, b, source):
        a, b = sorted((a, b))
        for w in (self.t0, self.t1, self.t_region, self.prof_region):
            if w is not source:
                w.blockSignals(True)
        try:
            if source not in (self.t0, self.t1):
                self.t0.setValue(a)
                self.t1.setValue(b)
            for r in (self.t_region, self.prof_region):
                if r is not source:
                    r.setRegion((a, b))
        finally:
            for w in (self.t0, self.t1, self.t_region, self.prof_region):
                w.blockSignals(False)
        self.spectrum_timer.start()

    def on_t_region(self):
        self._set_t(*self.t_region.getRegion(), self.t_region)

    def on_prof_region(self):
        self._set_t(*self.prof_region.getRegion(), self.prof_region)

    def on_t_spin(self, *_):
        self._set_t(self.t0.value(), self.t1.value(), self.t0)

    def whole_time(self, *_):
        t = self.streak.time
        self._set_t(t[0], t[-1], None)

    def send_window(self):
        if self.streak is not None:
            a, b = sorted((self.t0.value(), self.t1.value()))
            self.main.set_streak_range(a, b)

    def on_w_region(self):
        a, b = sorted(self.w_region.getRegion())
        with QtCore.QSignalBlocker(self.w0), QtCore.QSignalBlocker(self.w1):
            self.w0.setValue(a)
            self.w1.setValue(b)
        self.draw_profile()

    def whole_wavelength(self, *_):
        if self.streak is None:
            return
        x = self.axis_values()
        self.w_region.setRegion((float(np.min(x)), float(np.max(x))))   # updates the rest

    def on_w_spin(self, *_):
        a, b = sorted((self.w0.value(), self.w1.value()))
        if b > a:
            with QtCore.QSignalBlocker(self.w_region):
                self.w_region.setRegion((a, b))
            self.draw_profile()

    # ------------------------------------------------------------ series
    def windows(self):
        return self.streak.windows(self.s_from.value(), self.s_to.value(),
                                   self.s_width.value(), self.s_step.value())

    def update_count(self, *_):
        if self.streak is None:
            return
        try:
            w = self.windows()
            rows = np.mean([np.count_nonzero((self.streak.time >= a) & (self.streak.time <= b))
                            for a, b in w[:50]])
            self.s_count.setText(f"{len(w)} 回のフィット（1回あたり約 {rows:.0f} 行の平均）")
            self.s_run.setEnabled(self.worker is None)
        except ValueError as exc:
            self.s_count.setText(str(exc))
            self.s_run.setEnabled(False)

    def run_series(self, *_):
        if self.worker is not None or self.streak is None:
            return
        try:
            windows = self.windows()
        except ValueError as exc:
            self.main.error("時間ごとのフィット", str(exc))
            return
        setup = self.main.fit_setup()
        if setup is None:
            return
        parts, options = setup
        self.worker = SeriesWorker(self.streak, windows, self.main.streak_preparer(),
                                   parts, self.main.line_cache, options, self)
        self.worker.progress.connect(self.on_progress)
        self.worker.finished_ok.connect(self.on_series)
        self.worker.failed.connect(self.on_failed)
        self.worker.finished.connect(self.on_finished)
        self.s_run.setEnabled(False)
        self.s_stop.setEnabled(True)
        self.s_bar.setRange(0, len(windows))
        self.s_bar.setValue(0)
        self.s_bar.setFormat(f"%v / {len(windows)}")
        self.s_bar.show()
        self.main.statusBar().showMessage("時間ごとにフィットしています…")
        self.worker.start()

    def stop_series(self, *_):
        if self.worker is not None:
            self.worker.stop = True
            self.worker.wait()

    def on_progress(self, k, n):
        self.s_bar.setValue(k)

    def on_series(self, rows, seconds):
        self.series = rows
        head, table = series_table(rows)
        bad = sum(r is None for _, _, r, _ in rows)
        notes = sum(1 for _, _, r, _ in rows if r is not None and doubtful(r))
        # quantities: value columns and the goodness of fit
        keep = self.quantity.currentData()
        with QtCore.QSignalBlocker(self.quantity):
            self.quantity.clear()
            for i, h in enumerate(head):
                if i >= 3 and h != "notes" and not h.endswith(" error"):
                    self.quantity.addItem(japanese(h), i)
            j = self.quantity.findData(keep)
            if j < 0:
                j = next((k for k in range(self.quantity.count())
                          if "回転温度" in self.quantity.itemText(k)), 0)
            self.quantity.setCurrentIndex(j)
        show = [2] + [i for i in range(3, len(head) - 1) if not head[i].endswith(" error")]
        self.table.setColumnCount(len(show))
        self.table.setHorizontalHeaderLabels(
            [f"t ({self.streak.time_unit})"] + [japanese(head[i]) for i in show[1:]])
        self.table.setRowCount(len(table))
        for r, line in enumerate(table):
            for c, i in enumerate(show):
                v = line[i]
                e = line[i + 1] if i + 1 < len(head) and head[i + 1].endswith(" error") else None
                if not np.isfinite(v):
                    text = ""
                elif e is not None and np.isfinite(e) and e > 0:
                    d = max(0, 1 - int(np.floor(np.log10(e))))
                    text = f"{v:.{min(d, 4)}f} ± {e:.2g}" if e < 100 else f"{v:.0f} ± {e:.0f}"
                else:
                    text = f"{v:.4g}"
                item = QtWidgets.QTableWidgetItem(text)
                item.setToolTip(str(line[-1]) if line[-1] else text)
                self.table.setItem(r, c, item)
        self.table.resizeColumnsToContents()
        self.s_save.setEnabled(True)
        msg = []
        if bad:
            msg.append(f"{bad} 回はフィットできませんでした（表の空欄，理由はマウスを重ねると表示）")
        if notes:
            msg.append(f"{notes} 回は結果が疑わしい注意つきです（中抜きの点．"
                       "内容は表の行にマウスを重ねると表示）")
        self.s_notes.setText("\n".join(msg))
        self.draw_series()
        done = len(rows) < self.s_bar.maximum()
        self.main.statusBar().showMessage(("中止しました：" if done else "終わりました：")
                                     + f"{len(rows)} 回，{seconds:.1f} 秒")

    def draw_series(self, *_):
        i = self.quantity.currentData()
        if not self.series or i is None:
            self.res_scatter.setData([], [])
            self.res_line.setData([], [])
            self.res_err.setData(x=np.zeros(0), y=np.zeros(0), height=np.zeros(0))
            return
        head, table = series_table(self.series)
        t = np.array([line[2] for line in table], float)
        v = np.array([line[i] for line in table], float)
        has_err = i + 1 < len(head) and head[i + 1].endswith(" error")
        e = np.array([line[i + 1] for line in table], float) if has_err else np.zeros(len(t))
        warn = np.array([doubtful(r) for _, _, r, _ in self.series])
        ok = np.isfinite(v)
        c = self.main.colors["sim"]
        brushes = [pg.mkBrush(self.main.colors["back"]) if w else pg.mkBrush(c) for w in warn[ok]]
        self.res_scatter.setData(t[ok], v[ok], brush=brushes, pen=pg.mkPen(c, width=1.2))
        self.res_line.setData(t[ok], v[ok])
        e = np.where(np.isfinite(e), e, 0.0)
        self.res_err.setData(x=t[ok], y=v[ok], height=2 * e[ok])
        self.res_plot.setLabel("left", self.quantity.currentText())
        if ok.any():
            lo, hi = np.nanmin(v[ok] - e[ok]), np.nanmax(v[ok] + e[ok])
            span = hi - lo or abs(hi) or 1.0
            # wild error bars of unconverged windows must not squash the plot
            q = v[ok]
            lo = max(lo, np.min(q) - 0.5 * np.ptp(q) - 1e-9 * span)
            hi = min(hi, np.max(q) + 0.5 * np.ptp(q) + 1e-9 * span)
            if hi <= lo:
                lo, hi = np.min(q) - 1, np.max(q) + 1
            self.res_plot.setYRange(lo, hi, padding=0.05)

    def on_failed(self, message, trace):
        print(trace)
        self.main.error("時間ごとのフィットができませんでした", message)

    def on_finished(self):
        self.worker.deleteLater()
        self.worker = None
        self.s_stop.setEnabled(False)
        self.s_bar.hide()
        self.update_count()

    def save_series(self, *_):
        if not self.series:
            return
        p, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "時間ごとのフィットの結果", str(pathlib.Path(self.main.folder or pathlib.Path.cwd())
                                         / "series.csv"), "CSV (*.csv)")
        if p:
            try:
                write_series(self.series, p, self.streak.time_unit)
                self.main.statusBar().showMessage(f"保存しました：{p}")
            except OSError as exc:
                self.main.error("保存できません", str(exc))

    # ------------------------------------------------------------ in the main window
    def show(self):
        """Docks and settings tab appear (streak data loaded, or asked from the menu)."""
        tabs = self.main.tabs
        if tabs.indexOf(self.settings_tab) < 0:
            k = next((i + 1 for i in range(tabs.count()) if tabs.tabText(i) == "実測とフィット"),
                     tabs.count())
            tabs.insertTab(k, self.settings_tab, self.TAB)
        first = self.image_dock.isHidden() and self.side_dock.isHidden() and not self._sized
        for d in (self.image_dock, self.side_dock):
            d.show()
            d.raise_()
        if first:                       # later the user's arrangement is kept
            self._sized = True
            QtCore.QTimer.singleShot(0, self.size_docks)

    def size_docks(self):
        """The spectrum keeps most of the room: results 1/4 of the width, image 1/3 of
        the height."""
        m, H = self.main, Qt.Orientation
        if not self.side_dock.isFloating():
            m.resizeDocks([self.side_dock], [max(300, m.width() // 4)], H.Horizontal)
        if not self.image_dock.isFloating():
            m.resizeDocks([self.image_dock], [max(160, m.height() // 3)], H.Vertical)
        QtCore.QTimer.singleShot(0, self._size_centre)

    def _size_centre(self):
        """Below the image: the spectrum gets most of the height, then residual and lines."""
        split = self.main.centralWidget()
        if isinstance(split, QtWidgets.QSplitter) and split.count() == 3:
            h = sum(split.sizes()) or split.height()
            split.setSizes([int(0.6 * h), int(0.18 * h), h - int(0.6 * h) - int(0.18 * h)])

    def hide(self):
        tabs = self.main.tabs
        if tabs.indexOf(self.settings_tab) >= 0:
            tabs.removeTab(tabs.indexOf(self.settings_tab))
        for d in (self.image_dock, self.side_dock):
            d.hide()

    def isVisible(self):
        return self.image_dock.isVisible() or self.main.tabs.indexOf(self.settings_tab) >= 0

    def close(self):
        self.stop_series()

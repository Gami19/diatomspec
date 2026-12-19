"""E/N from the intensity ratio FNS(0,0)/SPS(0,2), inside the 「電子輸送」 tab.

A group in the settings (constants, calibration curves from the results ticked in the
history, a measured ratio, the loaded spectrum, the streak image or a CSV time series)
and a tab 「E/N の推定」 in the results dock (calibration curves with their range, and
E/N against time).
"""
from __future__ import annotations

import pathlib

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

from . import ratio_en
from .streak_gui import _spin

Qt = QtCore.Qt


class ConstantsDialog(QtWidgets.QDialog):
    """Values and ranges of the constants of the model."""

    def __init__(self, constants, parent=None):
        super().__init__(parent)
        self.setWindowTitle("強度比法の定数（値と範囲）")
        self.resize(720, 560)
        W = QtWidgets
        self.table = W.QTableWidget(len(constants), 5)
        self.table.setHorizontalHeaderLabels(["定数", "単位", "値", "下限", "上限"])
        self.table.verticalHeader().hide()
        self.keys = []
        self.fill(constants)
        note = W.QLabel("下限と上限から，較正曲線の下限・上限（不確かさの幅）を求めます．"
                        "初期値は既往の測定値のばらつきの範囲です．原典は確かめていないので，"
                        "使う前に確かめてください．")
        note.setWordWrap(True)
        reset = W.QPushButton("初期値に戻す")
        reset.clicked.connect(lambda: self.fill(ratio_en.default_constants()))
        box = W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Ok
                                 | W.QDialogButtonBox.StandardButton.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        v = W.QVBoxLayout(self)
        v.addWidget(self.table)
        v.addWidget(note)
        h = W.QHBoxLayout()
        h.addWidget(reset)
        h.addStretch(1)
        h.addWidget(box)
        v.addLayout(h)

    def fill(self, constants):
        self.keys = [c.key for c in constants]
        self.labels = {c.key: (c.label, c.unit) for c in constants}
        for r, c in enumerate(constants):
            for col, text in enumerate((c.label, c.unit, f"{c.value:.6g}", f"{c.lo:.6g}",
                                        f"{c.hi:.6g}")):
                it = QtWidgets.QTableWidgetItem(text)
                if col < 2:
                    it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(r, col, it)
        self.table.resizeColumnsToContents()

    def constants(self):
        out = []
        for r, key in enumerate(self.keys):
            vals = [float(self.table.item(r, c).text()) for c in (2, 3, 4)]
            lo, hi = min(vals[1], vals[2]), max(vals[1], vals[2])
            if not lo <= vals[0] <= hi:
                raise ValueError(f"{self.labels[key][0]}：値が範囲の外です")
            out.append(ratio_en.Constant(key, *self.labels[key], vals[0], lo, hi))
        return out

    def accept(self):
        try:
            self.constants()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "定数", str(exc) or "数値を入れてください")
            return
        super().accept()


class RatioPanel(QtCore.QObject):
    def __init__(self, tp):
        super().__init__(tp)
        self.tp, self.main = tp, tp.main
        self.constants = ratio_en.default_constants()
        self.cals: list = []
        self.levels = None             # CrossSectionSet of single vibrational levels
        self.series = None             # (t, r, mid, lo, hi, unit, source)
        self._build()

    # ------------------------------------------------------------ construction
    def _build(self):
        W = QtWidgets
        self.pressure = _spin(3, 0.001, 1e5, 1, " kPa")
        self.pressure.setValue(101.325)
        self.pressure.setToolTip("気体の数密度 N = p/(kT) に使います（T は計算のガス温度）．")
        self.units = W.QComboBox()
        self.units.addItem("エネルギー（パワー）", "energy")
        self.units.addItem("光子数", "photon")
        self.units.setToolTip("強度をどちらの単位で測ったか．光子数なら，振動数の比を掛けません．")
        self.lv_btn = W.QPushButton("振動準位ごとの断面積…")
        self.lv_btn.setToolTip("N2(C3, v=0～2) の励起と N2+(B2, v=0) を作る電離の断面積．"
                               "計算した EEDF から速度係数を求めるのにだけ使い，ボルツマン方程式には"
                               "入れません（合計の断面積と二重に数えないため）．")
        self.lv_clear = W.QPushButton("外す")
        self.lv_clear.setEnabled(False)
        self.lv_info = W.QLabel("なし（合計の断面積をフランク・コンドン因子で分けます）")
        self.lv_info.setWordWrap(True)
        self.const_btn = W.QPushButton("定数（値と範囲）…")
        self.calc_btn = W.QPushButton("較正曲線を計算（履歴でチェックした結果）")
        self.cal_info = W.QLabel("「結果と履歴」の結果（N₂ を含む混合気）から，FNS(0,0)/SPS(0,2) の"
                                 "強度比と E/N の関係を計算します．")
        self.cal_info.setWordWrap(True)
        self.ratio_in = W.QLineEdit()
        self.ratio_in.setPlaceholderText("測った強度比（例：0.05，複数はスペース区切り）")
        self.ratio_out = W.QLabel()
        self.ratio_out.setWordWrap(True)
        self.ratio_out.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.f_lo, self.f_hi = _spin(3, 100, 2000, 0.1, " nm"), _spin(3, 100, 2000, 0.1, " nm")
        self.s_lo, self.s_hi = _spin(3, 100, 2000, 0.1, " nm"), _spin(3, 100, 2000, 0.1, " nm")
        for s, v in ((self.f_lo, 390.6), (self.f_hi, 391.6), (self.s_lo, 379.6), (self.s_hi, 380.6)):
            s.setValue(v)
        self.spec_btn = W.QPushButton("読み込んだスペクトルの強度比")
        self.spec_btn.setToolTip("実測スペクトル（波長軸と感度の校正つき）を2つの窓で積分し，"
                                 "底（5 パーセンタイル）を引いて比をとります．")
        self.streak_btn = W.QPushButton("ストリーク像から E/N(t)")
        self.csv_btn = W.QPushButton("時系列の CSV から E/N(t)…")
        self.csv_btn.setToolTip("時間，FNS(0,0) の強度，SPS(0,2) の強度の3列の CSV")
        self.correct = W.QCheckBox("発光の遅れを補正（I + τ dI/dt）")
        self.correct.setChecked(True)
        self.correct.setToolTip("実効寿命 τ（較正曲線の計算で求めた値）で，励起に対する発光の遅れを"
                                "補正します．微分の前に平滑化してください．")
        self.smooth = W.QSpinBox()
        self.smooth.setRange(0, 501)
        self.smooth.setSingleStep(2)
        self.smooth.setValue(7)
        self.smooth.setToolTip("Savitzky–Golay（2次）の点数．0 で平滑化しません．")
        self.series_info = W.QLabel()
        self.series_info.setWordWrap(True)
        self.save_cal = W.QPushButton("較正曲線を CSV に保存…")
        self.save_series = W.QPushButton("E/N(t) を CSV に保存…")
        for b in (self.save_cal, self.save_series):
            b.setEnabled(False)
        from .transport_gui import FRAME, framed, tint_group
        g = tint_group(W.QGroupBox("強度比から E/N（右の「E/N の推定」タブ）"), FRAME["ratio"], "ratio")
        f = W.QFormLayout(g)
        f.addRow("圧力", self.pressure)
        f.addRow("強度の単位", self.units)
        h = W.QHBoxLayout()
        h.addWidget(self.lv_btn, 1)
        h.addWidget(self.lv_clear)
        f.addRow(h)
        f.addRow(self.lv_info)
        f.addRow(self.const_btn)
        f.addRow(self.calc_btn)
        f.addRow(self.cal_info)
        f.addRow(W.QLabel("測った強度比 → E/N"))
        f.addRow(self.ratio_in)
        f.addRow(self.ratio_out)
        h = W.QHBoxLayout()
        h.addWidget(self.f_lo)
        h.addWidget(W.QLabel("～"))
        h.addWidget(self.f_hi)
        f.addRow("FNS(0,0) の窓", h)
        h = W.QHBoxLayout()
        h.addWidget(self.s_lo)
        h.addWidget(W.QLabel("～"))
        h.addWidget(self.s_hi)
        f.addRow("SPS(0,2) の窓", h)
        f.addRow(self.spec_btn)
        f.addRow(self.streak_btn)
        f.addRow(self.csv_btn)
        f.addRow(self.correct)
        f.addRow("平滑化（点）", self.smooth)
        f.addRow(self.series_info)
        f.addRow(self.save_cal)
        f.addRow(self.save_series)
        note = W.QLabel("準定常近似と局所電界近似（EEDF がその場の E/N だけで決まる）を前提にします．"
                        "窓の積分は，窓に入るバンドの割合とほかのバンドの重なりを補正しません．")
        note.setWordWrap(True)
        f.addRow(note)
        lay = self.tp.panel_layout
        lay.insertWidget(lay.count() - 1, g)            # before the stretch
        for kind in (W.QComboBox, W.QAbstractSpinBox):
            for w in g.findChildren(kind):
                w.installEventFilter(self.main.wheel_guard)
        self.group = g

        self.cal_plot, self.en_plot = pg.PlotWidget(), pg.PlotWidget()
        self.cal_plot.setLabel("bottom", "E/N (Td)")
        self.cal_plot.setLabel("left", "強度比 FNS(0,0) / SPS(0,2)")
        self.en_plot.setLabel("left", "E/N (Td)")
        self.en_plot.setLabel("bottom", "時間")
        self.legends = {}
        for p in (self.cal_plot, self.en_plot):
            p.showGrid(x=True, y=True, alpha=0.15)
            for side in ("left", "bottom"):
                p.getAxis(side).enableAutoSIPrefix(False)
            self.legends[p] = p.addLegend(offset=(10, 10))
        split = W.QSplitter(Qt.Orientation.Vertical)
        split.addWidget(framed(self.cal_plot, FRAME["ratio"],
                               "較正曲線：強度比 FNS(0,0) / SPS(0,2) と E/N", "ratio_cal"))
        split.addWidget(framed(self.en_plot, FRAME["ratio"], "推定した E/N", "ratio_en"))
        self.view = split
        i = self.tp.view_tabs.addTab(split, "E/N の推定")
        self.tp.view_tabs.tabBar().setTabTextColor(i, QtGui.QColor(FRAME["ratio"]))

        self.lv_btn.clicked.connect(lambda: self.load_levels())
        self.lv_clear.clicked.connect(self.clear_levels)
        self.const_btn.clicked.connect(self.edit_constants)
        self.calc_btn.clicked.connect(self.compute)
        self.ratio_in.returnPressed.connect(self.from_ratio)
        self.ratio_in.editingFinished.connect(self.from_ratio)
        self.spec_btn.clicked.connect(self.from_spectrum)
        self.streak_btn.clicked.connect(self.from_streak)
        self.csv_btn.clicked.connect(self.from_csv)
        self.correct.toggled.connect(self.recompute_series)
        self.smooth.valueChanged.connect(self.recompute_series)
        self.save_cal.clicked.connect(self.save_calibration)
        self.save_series.clicked.connect(self.save_series_csv)
        self.apply_theme()

    def apply_theme(self):
        c = getattr(self.main, "colors", None)
        if c is None:
            return
        for p in (self.cal_plot, self.en_plot):
            p.setBackground(c["back"])
            for side in ("left", "bottom"):
                p.getAxis(side).setPen(c["faint"])
                p.getAxis(side).setTextPen(c["fore"])
            self.legends[p].setLabelTextColor(c["fore"])
        self.draw_calibration()
        self.draw_series()

    def show(self):
        self.tp.show_dock()
        self.tp.view_tabs.setCurrentWidget(self.view)

    # ------------------------------------------------------------ calibration
    def edit_constants(self, *_):
        d = ConstantsDialog(self.constants, self.main)
        if d.exec():
            self.constants = d.constants()
            if self.cals:
                self.compute()

    def load_levels(self, *paths):
        if not paths:
            paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
                self.main, "振動準位ごとの断面積", str(self.tp._start_dir()),
                "断面積 (*.txt *.dat *.lxcat);;すべて (*)")
        if not paths:
            return False
        from . import transport
        try:
            lv = transport.read_cross_sections(*paths)
        except (OSError, ValueError) as exc:
            self.main.error("断面積を読めません", str(exc))
            return False
        from .ratio_en import _is_b, _is_c, _v_of
        use = [b for b in lv.blocks if _v_of(b.product) is not None
               and (_is_c(b.kind, b.target, b.product) or _is_b(b.kind, b.target, b.product))]
        if not use:
            self.main.error("振動準位ごとの断面積",
                            "N2(C3, v=…) の励起か N2+(B2, v=…) を作る電離が見つかりません．"
                            "過程の名前は「N2 -> N2(C3,v=0)」のように書いてください．")
            return False
        self.levels = lv
        notes = {}
        for i in (i for v in lv.file_issues.values() for i in v):
            notes.setdefault(i.message, i)          # once per kind of message
        errs = [i.text() for i in notes.values()]
        self.lv_info.setText("，".join(pathlib.Path(x).name for x in paths) + "："
                             + "，".join(b.product for b in use) + "\n" + "\n".join(errs))
        self.lv_clear.setEnabled(True)
        if self.cals:
            self.compute()
        return True

    def clear_levels(self, *_):
        self.levels = None
        self.lv_info.setText("なし（合計の断面積をフランク・コンドン因子で分けます）")
        self.lv_clear.setEnabled(False)
        if self.cals:
            self.compute()

    @property
    def cal(self):
        """The calibration of the result chosen in the history (or the first one)."""
        if not self.cals:
            return None
        res = self.tp.result
        for c in self.cals:
            if res is not None and c.label == res.label:
                return c
        return self.cals[0]

    def compute(self, *_):
        runs = self.tp.checked_results()
        if not runs:
            self.main.error("強度比法", "先に電子輸送を計算してください（「結果と履歴」の結果を使います）．")
            return False
        cals, errors = [], []
        for r in runs:
            try:
                cals.append(ratio_en.calibration(r, self.constants, pressure=self.pressure.value() * 1e3,
                                                 units=self.units.currentData(), label=r.label,
                                                 levels=self.levels))
            except ValueError as exc:
                errors.append(f"{r.label}：{exc}")
        if errors and not cals:
            self.main.error("強度比法", "\n".join(errors))
            return False
        self.cals = cals
        c = self.cal
        lines = [f"「{c.label}」：実効寿命 τ(N₂⁺ B, v′=0) = {c.tau_B0 * 1e12:.3g} ps，"
                 f"τ(N₂ C, v′=0) = {c.tau_C0 * 1e9:.3g} ns．"]
        a, b = c.paris["mid"]
        lines.append(f"R = a·exp(−b (E/N)^−0.5)：a = {a:.4g}，b = {b:.4g}"
                     f"（下限 a = {c.paris['lower'][0]:.4g}，上限 a = {c.paris['upper'][0]:.4g}）．")
        lines += [f"{k}：{s.note}" for k, s in c.sources.items()]
        lines += c.notes + errors
        self.cal_info.setText("\n".join(lines))
        self.save_cal.setEnabled(True)
        self.draw_calibration()
        self.show()
        self.from_ratio()
        self.recompute_series()
        return True

    def draw_calibration(self):
        p = self.cal_plot
        p.clear()
        self.legends[p].clear()
        if not self.cals:
            return
        p.setLogMode(x=True, y=True)
        for n, c in enumerate(self.cals):
            col = self.tp._colour(n)
            m = np.isfinite(c.R) & (c.R > 0) & (c.R_lower > 0) & (c.R_upper > 0)
            x = c.en[m]
            lo = pg.PlotDataItem(x, c.R_lower[m], pen=pg.mkPen(col, width=1, style=Qt.PenStyle.DotLine))
            hi = pg.PlotDataItem(x, c.R_upper[m], pen=pg.mkPen(col, width=1, style=Qt.PenStyle.DotLine))
            p.addItem(lo)
            p.addItem(hi)
            fill = QtGui.QColor(col)
            fill.setAlpha(45)
            p.addItem(pg.FillBetweenItem(lo, hi, brush=fill))
            p.plot(x, c.R[m], pen=pg.mkPen(col, width=1.8), name=c.label)
        from .transport_gui import _set_log_x
        _set_log_x(p, np.concatenate([c.en for c in self.cals]), True)
        p.enableAutoRange()

    # ------------------------------------------------------------ measured ratio
    def _numbers(self):
        out = []
        for t in self.ratio_in.text().replace(",", " ").split():
            try:
                out.append(float(t))
            except ValueError:
                pass
        return out

    def from_ratio(self, *_):
        vals = self._numbers()
        if not vals:
            self.ratio_out.setText("")
            return None
        c = self.cal
        if c is None:
            self.ratio_out.setText("先に較正曲線を計算してください．")
            return None
        lo_r, hi_r = c.range_of_ratio()
        lines, out = [], []
        for r in vals:
            en, lo, hi = c.en_from_ratio(r)
            out.append((r, en, lo, hi))
            if np.isfinite(en):
                lines.append(f"R = {r:.4g} → E/N = {en:.4g} Td（{lo:.4g}～{hi:.4g} Td）")
            else:
                lines.append(f"R = {r:.4g}：較正曲線の範囲（{lo_r:.3g}～{hi_r:.3g}）の外です．"
                             "E/N の範囲を広げて計算し直してください．")
        self.ratio_out.setText(f"「{c.label}」の較正曲線で：\n" + "\n".join(lines))
        return out

    def _calibrated(self, x, y):
        """A spectrum as read -> air wavelength, with the wavelength and response
        calibration of the main window."""
        from .gui import on_axis
        m = self.main
        return on_axis((x, y), m.meas_axis.currentData(), m.active_calibration(),
                       "wavelength_air", m.shift.value() if m.axis == "wavelength_air" else 0.0)

    def windows(self):
        return (self.f_lo.value(), self.f_hi.value()), (self.s_lo.value(), self.s_hi.value())

    def from_spectrum(self, *_):
        if self.main.measured is None:
            self.main.error("強度比法", "先に実測スペクトルを読み込んでください．")
            return None
        fns, sps = self.windows()
        try:
            r, a, b = ratio_en.window_ratio(*self._calibrated(*self.main.measured), fns, sps)
        except ValueError as exc:
            self.main.error("強度比法", str(exc))
            return None
        self.ratio_in.setText(f"{r:.6g}")
        self.from_ratio()
        return r

    # ------------------------------------------------------------ time series
    def from_streak(self, *_):
        st = getattr(self.main, "streak", None)
        if st is None:
            self.main.error("強度比法", "先にストリーク像を読み込んでください．")
            return False
        fns, sps = self.windows()
        try:
            t, f, s = ratio_en.streak_series(st, fns, sps, convert=self._calibrated)
        except ValueError as exc:
            self.main.error("強度比法", str(exc))
            return False
        self.series_raw = (t, f, s, st.time_unit, f"ストリーク像（{st.name}）")
        return self.recompute_series()

    def from_csv(self, *_, path=None, time_unit=None):
        if path is None:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self.main, "時間，FNS(0,0)，SPS(0,2) の強度の CSV", str(self.tp._start_dir()),
                "CSV (*.csv *.txt);;すべて (*)")
        if not path:
            return False
        try:
            t, f, s, head = ratio_en.read_series(path)
        except (OSError, ValueError, IndexError) as exc:
            self.main.error("時系列を読めません", str(exc))
            return False
        unit = time_unit or "ns"
        if head and time_unit is None:
            for u in ("ps", "ns", "us", "µs", "ms"):
                if u in head[0]:
                    unit = u
        self.series_raw = (t, f, s, unit, pathlib.Path(path).name)
        return self.recompute_series()

    def recompute_series(self, *_):
        raw = getattr(self, "series_raw", None)
        if raw is None:
            return False
        c = self.cal
        if c is None:
            self.series_info.setText("時系列を読み込みました．較正曲線を計算すると E/N(t) を出します．")
            return False
        t, f, s, unit, name = raw
        try:
            r, mid, lo, hi = ratio_en.en_series(c, t, f, s, self.correct.isChecked(),
                                               self.smooth.value(), unit)
        except (KeyError, ValueError) as exc:
            self.main.error("強度比法", str(exc))
            return False
        self.series = (t, r, mid, lo, hi, unit, name)
        ok = np.isfinite(mid)
        self.series_info.setText(
            f"{name}：{len(t)} 点のうち {ok.sum()} 点で E/N を求めました"
            + (f"（最大 {np.nanmax(mid):.4g} Td）" if ok.any() else "")
            + "．強度が弱い点や較正曲線の範囲の外は求まりません．")
        self.save_series.setEnabled(True)
        self.draw_series()
        self.show()
        return True

    def draw_series(self):
        p = self.en_plot
        p.clear()
        self.legends[p].clear()
        if self.series is None:
            return
        t, r, mid, lo, hi, unit, name = self.series
        col = self.tp._colour(0)
        m = np.isfinite(mid) & np.isfinite(lo) & np.isfinite(hi)
        if m.sum() >= 2:
            a = pg.PlotDataItem(t[m], lo[m], pen=pg.mkPen(col, width=1, style=Qt.PenStyle.DotLine))
            b = pg.PlotDataItem(t[m], hi[m], pen=pg.mkPen(col, width=1, style=Qt.PenStyle.DotLine))
            p.addItem(a)
            p.addItem(b)
            fill = QtGui.QColor(col)
            fill.setAlpha(45)
            p.addItem(pg.FillBetweenItem(a, b, brush=fill))
        p.plot(t, np.where(m, mid, np.nan), pen=pg.mkPen(col, width=1.8), connect="finite",
               name=f"{name}" + ("（遅れを補正）" if self.correct.isChecked() else ""))
        p.setLabel("bottom", f"時間 ({unit})")
        p.enableAutoRange()

    # ------------------------------------------------------------ save
    def save_calibration(self, *_, path=None):
        if not self.cals:
            return None
        if path is None:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self.main, "較正曲線を保存", str(self.tp._start_dir() / "en_calibration.csv"), "CSV (*.csv)")
        if not path:
            return None
        ratio_en.save_calibration_csv(self.cals, path)
        self.main.statusBar().showMessage(f"保存しました：{path}")
        return path

    def save_series_csv(self, *_, path=None):
        if self.series is None:
            return None
        if path is None:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self.main, "E/N(t) を保存", str(self.tp._start_dir() / "en_series.csv"), "CSV (*.csv)")
        if not path:
            return None
        t, r, mid, lo, hi, unit, _ = self.series
        ratio_en.save_series_csv(path, t, r, mid, lo, hi, unit)
        self.main.statusBar().showMessage(f"保存しました：{path}")
        return path

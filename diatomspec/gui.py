"""Desktop GUI (PySide6 + pyqtgraph): python -m diatomspec.gui [--system KEY | input.toml]

The line list (positions, strengths) is computed once in a worker thread; changing
temperatures, line width or range only re-evaluates intensities and the convolution,
so those controls update the plot immediately.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import pathlib
import re
import sys
import time
import tomllib
import traceback
import warnings

import numpy as np

try:
    from PySide6 import QtCore, QtGui, QtWidgets
    import pyqtgraph as pg
except ImportError as exc:  # pragma: no cover
    raise SystemExit("The GUI needs PySide6 and pyqtgraph:  pip install \"diatomspec[gui]\""
                     f"\n({exc})")

from . import systems
from .cli import compute_rows
from .fit import (Component, LineArrays, convert_axis, deconvolve, fit_spectrum,
                  read_spectrum)
from .spectrum import add_intensities, convolve_lines, write_lines, write_spectrum

Qt = QtCore.Qt
AXES = [("wavelength_air", "空気中の波長 (nm)"), ("wavelength_vac", "真空波長 (nm)"),
        ("wavenumber", "波数 (cm⁻¹)")]
AXIS_LABEL = dict(AXES)
PROFILES = [("gaussian", "ガウス"), ("lorentzian", "ローレンツ"), ("voigt", "フォークト")]
MAX_POINTS = 400_000
MAX_STICKS = 3000
THEMES = {
    "dark": dict(window="#2b2c30", faint="#85888f",
                 back="#1e1f22", fore="#d0d3d8", sim="#6cb2ff", meas="#ff8a7a",
                 stick="#777c85",
                 resid="#b8bcc4", zero="#55585f", deconv="#e8e8e8", base="#1f2023", alt="#292b2f",
                 parts=["#ffd166", "#7bd88f", "#c792ea", "#ff9f43", "#4dd0e1"]),
    "light": dict(window="#efefef", faint="#8c8c8c",
                 back="#ffffff", fore="#333333", sim="#1f5fbf", meas="#d1495b",
                 stick="#8a8f98",
                  resid="#555555", zero="#bbbbbb", deconv="#222222", base="#ffffff", alt="#f3f4f6",
                  parts=["#b8860b", "#2e8b57", "#8e44ad", "#d35400", "#00838f"])}


# ---------------------------------------------------------------- numerics (no Qt)
def parse_levels(text: str) -> list[int]:
    """'0-3, 5' -> [0, 1, 2, 3, 5]"""
    out: set[int] = set()
    for part in re.split(r"[,\s]+", text.strip()):
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not m:
            raise ValueError(f"振動準位の指定を読めません：{text!r}（例：0-3, 5）")
        a, b = int(m[1]), int(m[2] or m[1])
        if b < a:
            raise ValueError(f"振動準位の範囲が逆です：{part}")
        out.update(range(a, b + 1))
    return sorted(out)


def format_levels(v) -> str:
    v, parts = sorted(v), []
    while v:
        n = 1
        while n < len(v) and v[n] == v[0] + n:
            n += 1
        parts.append(str(v[0]) if n == 1 else f"{v[0]}-{v[n - 1]}")
        v = v[n:]
    return ", ".join(parts)


def parse_ranges(text: str) -> list[tuple[float, float]]:
    """'308.5-309, 310-311' -> [(308.5, 309.0), (310.0, 311.0)]"""
    out = []
    for part in filter(None, (q.strip() for q in re.split(r"[,、]", text))):
        m = re.fullmatch(r"([\d.]+)\s*[-〜~]\s*([\d.]+)", part)
        try:
            out.append(tuple(sorted((float(m[1]), float(m[2])))))
        except (TypeError, ValueError):
            raise ValueError(f"除外範囲を読めません：{part!r}（例：308.5-309, 310-311）") from None
    return out


def scale_to(measured, model):
    """Least-squares a, b of measured = a*model + b; a = 0 if not positive."""
    A = np.column_stack([model, np.ones_like(model)])
    (a, b), *_ = np.linalg.lstsq(A, measured, rcond=None)
    return (a, b) if a > 0 else (0.0, float(np.mean(measured)))


# ---------------------------------------------------------------- worker
class Worker(QtCore.QThread):
    finished_ok = QtCore.Signal(object, float, list)
    failed = QtCore.Signal(str, str)

    def __init__(self, cfg, method, source, parent=None):
        super().__init__(parent)
        self.cfg, self.method, self.source = cfg, method, source

    def run(self):
        t0 = time.perf_counter()
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                _, rows = compute_rows(self.cfg, self.method)
            notes = sorted({str(w.message) for w in caught if w.category is UserWarning})
            if not rows:
                raise ValueError("線が1本も得られませんでした．振動準位の範囲を確かめてください．")
            self.finished_ok.emit(LineArrays(rows), time.perf_counter() - t0, notes)
        except Exception as exc:
            self.failed.emit(str(exc) or type(exc).__name__, traceback.format_exc())


class FitWorker(QtCore.QThread):
    finished_ok = QtCore.Signal(object, float)
    failed = QtCore.Signal(str, str)

    def __init__(self, x, y, parts, cache, options, parent=None):
        super().__init__(parent)
        self.x, self.y, self.parts, self.cache, self.options = x, y, parts, cache, options

    def run(self):
        t0 = time.perf_counter()
        try:
            comps = []
            for q in self.parts:
                key = config_key(q["cfg"], q["method"])
                if key not in self.cache:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        _, rows = compute_rows(q["cfg"], q["method"])
                    if not rows:
                        raise ValueError(f"{q['name']}：線が1本も得られませんでした")
                    self.cache[key] = LineArrays(rows)
                comps.append(Component(q["name"], self.cache[key], T_rot=q["T_rot"],
                                       T_vib=q["T_vib"], vib=q["vib"],
                                       units=q["cfg"]["simulation"].get("units", "energy")))
            self.finished_ok.emit(fit_spectrum(self.x, self.y, comps, **self.options),
                                  time.perf_counter() - t0)
        except Exception as exc:
            self.failed.emit(str(exc) or type(exc).__name__, traceback.format_exc())


def config_key(cfg, method):
    """Identifies a line list: everything except the plot and temperature settings."""
    sim = cfg["simulation"]
    return json.dumps([method, {k: v for k, v in cfg.items() if k not in ("simulation", "system")},
                       sim["transitions"], sim.get("Jmax")], sort_keys=True, default=str)


# ---------------------------------------------------------------- line table
class LineModel(QtCore.QAbstractTableModel):
    HEAD = ["位置", "相対強度", "バンド", "枝", "J′", "J″", "E′ (cm⁻¹)"]
    FORMAT = ["{:.4f}", "{:.3e}", "{}", "{}", "{:g}", "{:g}", "{:.3f}"]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.axis, self.columns, self.order = "wavelength_air", None, np.zeros(0, int)
        self.sort_col, self.sort_desc = 1, True

    def set_lines(self, lines, inten, axis, keep):
        self.beginResetModel()
        self.axis = axis
        self.columns = [lines.pos[axis], inten, lines.band, lines.label, lines.J_u,
                        lines.J_l, lines.E_u]
        self.order = np.flatnonzero(keep)
        self._sort()
        self.endResetModel()

    def clear(self):
        self.beginResetModel()
        self.columns, self.order = None, np.zeros(0, int)
        self.endResetModel()

    def _sort(self):
        if self.columns is None or not len(self.order):
            return
        k = self.columns[self.sort_col][self.order]
        if k.dtype == object:
            k = k.astype(str)
        o = np.argsort(k, kind="stable")
        self.order = self.order[o[::-1] if self.sort_desc else o]

    def sort(self, column, order=Qt.SortOrder.AscendingOrder):
        self.beginResetModel()
        self.sort_col = column
        self.sort_desc = order == Qt.SortOrder.DescendingOrder
        self._sort()
        self.endResetModel()

    def rowCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.order)

    def columnCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.HEAD)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Vertical:
            return section + 1
        return AXIS_LABEL[self.axis] if section == 0 else self.HEAD[section]

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        c = index.column()
        if role == Qt.ItemDataRole.TextAlignmentRole and c not in (2, 3):
            return Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        return self.FORMAT[c].format(self.columns[c][self.order[index.row()]])


# ---------------------------------------------------------------- widgets
class ValueSlider(QtWidgets.QWidget):
    """Spin box with a logarithmic slider."""
    changed = QtCore.Signal()

    def __init__(self, lo, hi, value, decimals=0, suffix="", step=10.0):
        super().__init__()
        self.lo, self.hi = lo, hi
        self.spin = QtWidgets.QDoubleSpinBox()
        self.spin.setDecimals(decimals)
        self.spin.setRange(lo, hi)
        self.spin.setSingleStep(step)
        self.spin.setSuffix(suffix)
        self.spin.setKeyboardTracking(False)
        self.spin.setMinimumWidth(100)
        self.slider = QtWidgets.QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 1000)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.spin)
        self.spin.setValue(value)
        self._sync()
        self.slider.valueChanged.connect(self._from_slider)
        self.spin.valueChanged.connect(self._from_spin)

    def _sync(self):
        with QtCore.QSignalBlocker(self.slider):
            self.slider.setValue(round(1000 * np.log(self.spin.value() / self.lo)
                                       / np.log(self.hi / self.lo)))

    def _from_slider(self, k):
        with QtCore.QSignalBlocker(self.spin):
            self.spin.setValue(self.lo * (self.hi / self.lo) ** (k / 1000))
        self.changed.emit()

    def _from_spin(self, _v):
        self._sync()
        self.changed.emit()

    def value(self):
        return self.spin.value()

    def set(self, v):
        self.spin.setValue(v)


def combo(items):
    w = QtWidgets.QComboBox()
    for key, text in items:
        w.addItem(text, key)
    return w


def number(decimals, lo, hi, step=1.0):
    w = QtWidgets.QDoubleSpinBox()
    w.setDecimals(decimals)
    w.setRange(lo, hi)
    w.setSingleStep(step)
    w.setKeyboardTracking(False)
    return w


class MainWindow(QtWidgets.QMainWindow):
    computed = QtCore.Signal()      # no calculation is running any more
    fitted = QtCore.Signal()        # no fit is running any more

    def __init__(self, system="N2_SPS", toml=None):
        super().__init__()
        self.setWindowTitle("diatomspec")
        self.resize(1280, 860)
        self.cfg = self.file_cfg = self.lines = self.worker = self.measured = None
        self.fit_worker = self.fit_result = self.sharp = None
        self.line_cache, self.parts, self.part_curves = {}, [], []
        self.axis = "wavelength_air"
        self.again = False
        self.x = self.y = self.inten = np.zeros(0)
        self.settings = QtCore.QSettings("diatomspec", "gui")
        if not os.environ.get("DUO_EXE") and self.settings.value("duo_exe"):
            os.environ["DUO_EXE"] = str(self.settings.value("duo_exe"))
        self.timer = self._timer(30, self.redraw)
        self.table_timer = self._timer(250, self.update_table)
        self._build_controls()
        self._build_plot()
        self._build_menu()
        self.apply_theme(self.settings.value("theme", "dark"))
        if toml:
            if not self.load_toml(toml):
                raise SystemExit(f"cannot read {toml}")
        else:
            i = self.system.findData(system)
            if i < 0:
                raise SystemExit(f"unknown system {system!r}")
            self.system.setCurrentIndex(i)
            self.on_system()

    def _timer(self, ms, slot):
        t = QtCore.QTimer(self)
        t.setSingleShot(True)
        t.setInterval(ms)
        t.timeout.connect(slot)
        return t

    # ------------------------------------------------------------ construction
    def _build_controls(self):
        W = QtWidgets
        self.system = W.QComboBox()
        for s in systems.list_systems():
            self.system.addItem(s["name"], s["key"])
        self.system.setSizeAdjustPolicy(
            W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.method = combo([("B", "B：有効ハミルトニアン"), ("A", "A：Duo（変分計算）")])
        self.refine = W.QCheckBox("曲線を項値に合わせて補正")
        self.refine.setEnabled(False)
        self.vu, self.vl = W.QLineEdit(), W.QLineEdit()
        for w in (self.vu, self.vl):
            w.setToolTip("例：0-3, 5")
        self.jmax = W.QSpinBox()
        self.jmax.setRange(1, 300)
        self.run_btn = W.QPushButton("線リストを計算")
        self.note = W.QLabel()
        self.note.setWordWrap(True)

        g1 = W.QGroupBox("発光系")
        f = W.QFormLayout(g1)
        f.addRow(self.system)
        f.addRow("計算方式", self.method)
        f.addRow("", self.refine)
        f.addRow("v′", self.vu)
        f.addRow("v″", self.vl)
        f.addRow("J の上限", self.jmax)
        f.addRow(self.run_btn)
        f.addRow(self.note)

        self.mode = combo([("emission", "発光"), ("absorption", "吸収")])
        self.trot = ValueSlider(20, 20000, 300, suffix=" K")
        self.tvib = ValueSlider(50, 50000, 3000, suffix=" K", step=100)
        self.use_pop = W.QCheckBox("入力ファイルの振動分布を使う")
        g2 = W.QGroupBox("温度")
        f = W.QFormLayout(g2)
        f.addRow("種類", self.mode)
        f.addRow("回転温度", self.trot)
        f.addRow("振動温度", self.tvib)
        f.addRow("", self.use_pop)

        self.axis_box = combo(AXES)
        self.lo, self.hi = number(3, 0, 1e6), number(3, 0, 1e6)
        rng = W.QHBoxLayout()
        rng.addWidget(self.lo, 1)
        rng.addWidget(W.QLabel("〜"))
        rng.addWidget(self.hi, 1)
        self.profile = combo(PROFILES)
        self.fwhm = ValueSlider(0.001, 100, 0.1, decimals=4, step=0.01)
        self.fwhm_l = ValueSlider(0.001, 100, 0.02, decimals=4, step=0.01)
        g3 = W.QGroupBox("横軸と線形")
        f = W.QFormLayout(g3)
        f.addRow("横軸", self.axis_box)
        f.addRow("範囲", rng)
        f.addRow("線形", self.profile)
        f.addRow("半値全幅", self.fwhm)
        f.addRow("ローレンツ幅", self.fwhm_l)

        self.meas_btn = W.QPushButton("読み込む…")
        self.meas_clear = W.QPushButton("消去")
        self.meas_clear.setEnabled(False)
        h = W.QHBoxLayout()
        h.addWidget(self.meas_btn, 1)
        h.addWidget(self.meas_clear)
        self.meas_axis = combo(AXES)
        self.shift = number(3, -100, 100, 0.005)
        self.meas_info = W.QLabel("読み込んでいません")
        self.meas_info.setWordWrap(True)
        g4 = W.QGroupBox("実測スペクトル")
        f = W.QFormLayout(g4)
        f.addRow(h)
        f.addRow("1列目の単位", self.meas_axis)
        f.addRow("位置の補正", self.shift)
        f.addRow(self.meas_info)

        self.part_box = W.QComboBox()
        for s in systems.list_systems():
            self.part_box.addItem(s["name"], s["key"])
        self.part_box.setSizeAdjustPolicy(
            W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.part_add = W.QPushButton("追加")
        self.part_here = W.QPushButton("「計算」の系を追加")
        self.part_del = W.QPushButton("選んだ系を外す")
        self.part_list = W.QListWidget()
        self.part_list.setFixedHeight(84)
        h1, h2 = W.QHBoxLayout(), W.QHBoxLayout()
        h1.addWidget(self.part_box, 1)
        h1.addWidget(self.part_add)
        h2.addWidget(self.part_here)
        h2.addWidget(self.part_del)
        g5 = W.QGroupBox("同時にフィットする発光系")
        f = W.QFormLayout(g5)
        f.addRow(h1)
        f.addRow(h2)
        f.addRow(self.part_list)

        self.fit_vib = combo([("boltzmann", "ボルツマン分布（振動温度）"),
                              ("free", "v′ ごとに自由（占有数）")])
        self.fit_share = W.QCheckBox("回転温度を全系で共通にする")
        self.fit_fwhm = W.QCheckBox("線幅も決める")
        self.fit_fwhm.setChecked(True)
        self.fit_shift = W.QCheckBox("波長のずれも決める")
        self.fit_shift.setChecked(True)
        self.fit_base = combo([(-1, "なし"), (0, "一定"), (1, "1次"), (2, "2次"), (3, "3次")])
        self.fit_base.setCurrentIndex(1)
        self.fit_excl = W.QLineEdit()
        self.fit_excl.setPlaceholderText("例：308.5-309, 310-311")
        self.fit_btn = W.QPushButton("フィット")
        self.fit_hint = W.QLabel("範囲と線幅の初期値は「計算」タブの値を使います．")
        self.fit_hint.setWordWrap(True)
        g6 = W.QGroupBox("フィットの設定")
        f = W.QFormLayout(g6)
        f.addRow("振動分布", self.fit_vib)
        f.addRow(self.fit_share)
        f.addRow(self.fit_fwhm)
        f.addRow(self.fit_shift)
        f.addRow("ベースライン", self.fit_base)
        f.addRow("除く範囲", self.fit_excl)
        f.addRow(self.fit_hint)
        f.addRow(self.fit_btn)

        self.fit_table = W.QTableWidget(0, 3)
        self.fit_table.setHorizontalHeaderLabels(["量", "値", "誤差"])
        self.fit_table.verticalHeader().hide()
        self.fit_table.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.fit_table.horizontalHeader().setSectionResizeMode(
            0, W.QHeaderView.ResizeMode.Stretch)
        self.fit_table.setColumnWidth(1, 76)
        self.fit_table.setColumnWidth(2, 64)
        self.fit_table.setMinimumHeight(230)
        self.fit_notes = W.QLabel()
        self.fit_notes.setWordWrap(True)
        self.fit_save = W.QPushButton("結果を CSV に保存…")
        self.fit_save.setEnabled(False)
        g7 = W.QGroupBox("フィットの結果")
        f = W.QFormLayout(g7)
        f.addRow(self.fit_table)
        f.addRow(self.fit_notes)
        f.addRow(self.fit_save)

        self.sharp_btn = W.QPushButton("分解能を上げて表示")
        self.sharp_btn.setCheckable(True)
        self.sharp_save = W.QPushButton("CSV に保存…")
        self.sharp_save.setEnabled(False)
        self.sharp_info = W.QLabel("装置関数を取り除いて線を細くします．線を見分けるための表示用で，"
                                   "温度はフィットから求めてください．")
        self.sharp_info.setWordWrap(True)
        h = W.QHBoxLayout()
        h.addWidget(self.sharp_btn, 1)
        h.addWidget(self.sharp_save)
        g8 = W.QGroupBox("デコンボリューション")
        f = W.QFormLayout(g8)
        f.addRow(h)
        f.addRow(self.sharp_info)

        def page(groups):
            panel = W.QWidget()
            v = W.QVBoxLayout(panel)
            for g in groups:
                v.addWidget(g)
            v.addStretch(1)
            area = W.QScrollArea()
            area.setWidgetResizable(True)
            area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            area.setWidget(panel)
            return area

        self.tabs = W.QTabWidget()
        self.tabs.addTab(page((g1, g2, g3)), "計算")
        self.tabs.addTab(page((g4, g5, g6, g7, g8)), "実測とフィット")
        self.tabs.setMinimumWidth(360)
        dock = W.QDockWidget("設定")
        dock.setFeatures(W.QDockWidget.DockWidgetFeature.DockWidgetMovable)
        dock.setWidget(self.tabs)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)

        self.system.activated.connect(self.on_system)
        self.method.currentIndexChanged.connect(
            lambda: self.refine.setEnabled(self.method.currentData() == "A"))
        self.run_btn.clicked.connect(self.compute)
        for w in (self.vu, self.vl):
            w.returnPressed.connect(self.compute)
        self.mode.currentIndexChanged.connect(self.on_mode)
        self.use_pop.toggled.connect(self.on_mode)
        self.profile.currentIndexChanged.connect(self.on_profile)
        self.axis_box.currentIndexChanged.connect(self.on_axis)
        for s in (self.trot, self.tvib, self.fwhm, self.fwhm_l):
            s.changed.connect(self.schedule)
        for w in (self.lo, self.hi):
            w.valueChanged.connect(self.on_range)
        self.shift.valueChanged.connect(self.schedule)
        self.meas_axis.currentIndexChanged.connect(self.schedule)
        self.meas_btn.clicked.connect(self.open_measured)
        self.meas_clear.clicked.connect(self.clear_measured)
        self.part_add.clicked.connect(self.add_part)
        self.part_here.clicked.connect(self.add_current)
        self.part_del.clicked.connect(self.remove_part)
        self.fit_btn.clicked.connect(self.run_fit)
        self.fit_save.clicked.connect(self.save_fit)
        self.sharp_btn.toggled.connect(self.on_sharpen)
        self.sharp_save.clicked.connect(self.save_sharp)

    def _build_plot(self):
        W = QtWidgets
        pg.setConfigOptions(antialias=True)
        self.plot = pg.PlotWidget()
        self.plot.showGrid(x=True, y=True, alpha=0.15)
        self.plot.setLabel("left", "相対強度")
        self.legend = self.plot.addLegend(offset=(-10, 10))
        self.c_stick = self.plot.plot(connect="pairs")
        self.c_meas = self.plot.plot()
        self.c_sharp = self.plot.plot()
        self.c_sim = self.plot.plot(name="計算")
        for c in (self.c_sim, self.c_meas, self.c_sharp):     # painting dominates the redraw time
            c.setDownsampling(auto=True, method="peak")
            c.setClipToView(True)
        self.marker = pg.InfiniteLine(angle=90, pen=pg.mkPen("#e08e0b", width=1.2))
        self.marker.hide()
        self.plot.addItem(self.marker, ignoreBounds=True)
        self.resid = pg.PlotWidget()
        self.resid.showGrid(x=True, y=True, alpha=0.15)
        self.resid.setLabel("left", "実測−計算")
        self.resid.setXLink(self.plot)
        self.zero = self.resid.addLine(y=0)
        self.c_resid = self.resid.plot()
        for p in (self.plot, self.resid):
            p.getAxis("left").setWidth(62)
            # plain numbers: an automatic "x0.001" is easy to misread
            p.getAxis("bottom").enableAutoSIPrefix(False)
            p.getAxis("left").enableAutoSIPrefix(False)
        self.resid.hide()

        self.filter = W.QLineEdit()
        self.filter.setClearButtonEnabled(True)
        self.filter.setPlaceholderText("絞り込み（例：R11 (0,0)）")
        self.in_range = W.QCheckBox("表示範囲の線だけ")
        self.in_range.setChecked(True)
        self.count = W.QLabel()
        top = W.QHBoxLayout()
        top.addWidget(self.filter, 1)
        top.addWidget(self.in_range)
        top.addWidget(self.count)
        self.model = LineModel(self)
        self.table = W.QTableView()
        self.table.setModel(self.model)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(1, Qt.SortOrder.DescendingOrder)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(W.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.horizontalHeader().setStretchLastSection(True)
        for c, w in enumerate((150, 95, 110, 70, 60, 60, 110)):
            self.table.setColumnWidth(c, w)
        bottom = W.QWidget()
        v = W.QVBoxLayout(bottom)
        v.setContentsMargins(4, 4, 4, 0)
        v.addLayout(top)
        v.addWidget(self.table)
        split = W.QSplitter(Qt.Orientation.Vertical)
        for w in (self.plot, self.resid, bottom):
            split.addWidget(w)
        split.setSizes([460, 140, 230])
        split.setStretchFactor(0, 1)
        self.setCentralWidget(split)

        self.progress = W.QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setMaximumWidth(140)
        self.progress.hide()
        self.cursor_label = W.QLabel()
        self.statusBar().addPermanentWidget(self.cursor_label)
        self.statusBar().addPermanentWidget(self.progress)

        self.filter.textChanged.connect(lambda *_: self.table_timer.start())
        self.in_range.toggled.connect(lambda *_: self.table_timer.start())
        self.plot.getViewBox().sigXRangeChanged.connect(lambda *_: self.table_timer.start())
        self.table.clicked.connect(self.on_row)
        self.plot.scene().sigMouseMoved.connect(self.on_mouse)

    def apply_theme(self, name):
        self.theme = name if name in THEMES else "dark"
        c = self.colors = THEMES[self.theme]
        app = QtWidgets.QApplication.instance()
        app.styleHints().setColorScheme(Qt.ColorScheme.Dark if self.theme == "dark"
                                        else Qt.ColorScheme.Light)
        # explicit colours: the Windows accent otherwise fills unchecked boxes and table rows
        R, pal = QtGui.QPalette.ColorRole, QtGui.QPalette(QtGui.QColor(c["window"]))
        for role, col in ((R.Window, c["window"]), (R.Base, c["base"]), (R.AlternateBase, c["alt"]),
                          (R.Text, c["fore"]), (R.WindowText, c["fore"]), (R.ButtonText, c["fore"]),
                          (R.ToolTipBase, c["alt"]), (R.ToolTipText, c["fore"]),
                          (R.Highlight, "#2f6fb5"), (R.HighlightedText, "#ffffff"),
                          (R.Accent, "#3b82c4")):
            pal.setColor(role, QtGui.QColor(col))
        faint = QtGui.QColor(c["faint"])
        pal.setColor(R.PlaceholderText, faint)
        for role in (R.Text, R.WindowText, R.ButtonText):
            pal.setColor(QtGui.QPalette.ColorGroup.Disabled, role, faint)
        app.setPalette(pal)
        for p in (self.plot, self.resid):
            p.setBackground(c["back"])
            for side in ("left", "bottom"):
                p.getAxis(side).setPen(c["fore"])
                p.getAxis(side).setTextPen(c["fore"])
        self.c_sim.setPen(pg.mkPen(c["sim"], width=1))
        self.c_meas.setPen(pg.mkPen(c["meas"], width=1))
        self.c_stick.setPen(pg.mkPen(c["stick"], width=1))
        self.c_sharp.setPen(pg.mkPen(c["deconv"], width=1))
        self.c_resid.setPen(pg.mkPen(c["resid"], width=1))
        self.zero.setPen(pg.mkPen(c["zero"]))
        for i, q in enumerate(self.part_curves):
            q.setPen(pg.mkPen(c["parts"][i % len(c["parts"])], width=1))
        self.legend.setLabelTextColor(c["fore"])
        for _, label in self.legend.items:
            label.setText(label.text, color=c["fore"])

    def switch_theme(self):
        self.apply_theme("light" if self.act_light.isChecked() else "dark")
        self.settings.setValue("theme", self.theme)

    def _action(self, menu, text, slot, key=None):
        act = QtGui.QAction(text, self)
        if key:
            act.setShortcut(QtGui.QKeySequence(key))
        act.triggered.connect(lambda *_: slot())
        menu.addAction(act)
        return act

    def _build_menu(self):
        m = self.menuBar().addMenu("ファイル(&F)")
        self._action(m, "入力ファイル（TOML）を開く…", self.open_toml, "Ctrl+O")
        self._action(m, "実測スペクトルを読み込む…", self.open_measured, "Ctrl+M")
        m.addSeparator()
        self._action(m, "スペクトルを CSV に保存…", self.save_spectrum, "Ctrl+S")
        self._action(m, "線リストを CSV に保存…", self.save_lines, "Ctrl+L")
        self._action(m, "グラフを PNG に保存…", self.save_png, "Ctrl+P")
        m.addSeparator()
        self._action(m, "終了", self.close, "Ctrl+Q")
        m = self.menuBar().addMenu("表示(&V)")
        self.act_sticks = self._action(m, "線の位置を表示", self.timer.start)
        self.act_sticks.setCheckable(True)
        self._action(m, "範囲を設定値に戻す", self.reset_view, "Ctrl+0")
        self.act_light = self._action(m, "明るい配色（論文の図など）", self.switch_theme)
        self.act_light.setCheckable(True)
        self.act_light.setChecked(self.settings.value("theme", "dark") == "light")
        m = self.menuBar().addMenu("設定(&S)")
        self._action(m, "Duo の実行ファイルを指定…", self.choose_duo)

    # ------------------------------------------------------------ inputs
    def on_system(self, *_):
        key = self.system.currentData()
        self.set_config(systems.load_system(key) if key else self.file_cfg)

    def open_toml(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "入力ファイル", "", "TOML (*.toml)")
        if p:
            self.load_toml(p)

    def load_toml(self, path) -> bool:
        try:
            with open(path, "rb") as fh:
                cfg = tomllib.load(fh)
            t = cfg["simulation"]["transitions"][0]
            name = f"{cfg['molecule'].get('name', '')} {t['upper']}–{t['lower']}" \
                   f"（{pathlib.Path(path).name}）"
        except (OSError, ValueError, KeyError, IndexError) as exc:
            self.error("入力ファイルを読めません", f"{type(exc).__name__}: {exc}")
            return False
        self.file_cfg = cfg
        if self.system.itemData(0):
            self.system.insertItem(0, name, "")
        self.system.setItemText(0, name)
        self.system.setCurrentIndex(0)
        self.set_config(cfg)
        return True

    def set_config(self, cfg):
        """Fill the controls from a configuration and start the calculation."""
        self.cfg, self.lines = cfg, None
        sim, t = cfg["simulation"], cfg["simulation"]["transitions"][0]
        sp = sim.get("spectrum", {})
        self._v0 = (format_levels(t["v_upper"]), format_levels(t["v_lower"]))
        self._j0 = int(t.get("Jmax", sim.get("Jmax", 60)))
        blockers = [QtCore.QSignalBlocker(w) for w in
                    (self.axis_box, self.profile, self.mode, self.use_pop, self.lo, self.hi)]
        self.vu.setText(self._v0[0])
        self.vl.setText(self._v0[1])
        self.jmax.setValue(self._j0)
        self.axis = sp.get("axis", "wavelength_air")
        self.axis_box.setCurrentIndex(self.axis_box.findData(self.axis))
        self.profile.setCurrentIndex(self.profile.findData(sp.get("profile", "gaussian")))
        self.mode.setCurrentIndex(self.mode.findData(sim.get("mode", "emission")))
        T = sim.get("T_rot", 300.0)
        self.trot.set(T)
        self.tvib.set(sim.get("T_vib") or T)
        self.use_pop.setVisible("vib_population" in sim)
        self.use_pop.setChecked("vib_population" in sim)
        self.fwhm.set(sp.get("fwhm", 0.05))
        self.fwhm_l.set(sp.get("fwhm_lorentz") or sp.get("fwhm", 0.05) / 5)
        self.auto_range = not sp.get("range")
        if sp.get("range"):
            self.lo.setValue(sp["range"][0])
            self.hi.setValue(sp["range"][1])
        for b in blockers:
            b.unblock()
        self.note.setText(cfg.get("system", {}).get("validation", ""))
        self.model.clear()
        self.count.clear()
        self.marker.hide()
        self.on_profile()
        self.on_mode()
        self.compute()

    def build_config(self):
        """The configuration with the edited levels, J limit and Duo options."""
        cfg = copy.deepcopy(self.cfg)
        vu, vl = parse_levels(self.vu.text()), parse_levels(self.vl.text())
        for t in cfg["simulation"]["transitions"]:
            if self.vu.text() != self._v0[0]:
                t["v_upper"] = vu
            if self.vl.text() != self._v0[1]:
                t["v_lower"] = vl
            if self.jmax.value() != self._j0:
                t["Jmax"] = self.jmax.value()
        if self.method.currentData() == "A":
            cfg.setdefault("duo", {})["refine"] = self.refine.isChecked()
        return cfg

    def compute(self, *_):
        if self.worker is not None:
            self.again = True
            return
        try:
            cfg = self.build_config()
        except ValueError as exc:
            self.error("入力の誤り", str(exc))
            return
        self.worker = Worker(cfg, self.method.currentData(), self.cfg, self)
        self.worker.finished_ok.connect(self.on_done)
        self.worker.failed.connect(self.on_failed)
        self.worker.finished.connect(self.on_finished)
        self.run_btn.setEnabled(False)
        self.progress.show()
        self.statusBar().showMessage("線リストを計算しています…")
        self.worker.start()

    def on_done(self, lines, seconds, notes):
        if self.worker.source is not self.cfg:      # another system was chosen meanwhile
            return
        self.lines = lines
        self.line_cache[config_key(self.worker.cfg, self.worker.method)] = lines
        text = [self.cfg.get("system", {}).get("validation", "")] + [f"警告：{n}" for n in notes]
        self.note.setText("\n".join(t for t in text if t))
        if self.auto_range:
            p = lines.pos[self.axis]
            for w, v in ((self.lo, p.min()), (self.hi, p.max())):
                with QtCore.QSignalBlocker(w):
                    w.setValue(v)
            self.auto_range = False
        self.setWindowTitle(f"diatomspec — {self.system.currentText()}")
        self.statusBar().showMessage(f"{len(lines):,} 本の線を {seconds:.1f} 秒で計算しました"
                                     f"（方式{self.worker.method}）")
        self.marker.hide()
        self.redraw()
        self.reset_view()

    def on_failed(self, message, trace):
        if self.worker.source is not self.cfg:
            return
        print(trace, file=sys.stderr)
        self.statusBar().showMessage("計算できませんでした")
        if "Duo executable not found" in message:
            message = ("Duo の実行ファイルが見つかりません．\n"
                       "「設定」→「Duo の実行ファイルを指定…」で選んでください．")
        self.error("計算できませんでした", message)

    def on_finished(self):
        self.worker.deleteLater()
        self.worker = None
        self.run_btn.setEnabled(True)
        self.progress.hide()
        if self.again:
            self.again = False
            self.compute()
        else:
            self.computed.emit()

    def uses_population(self):
        return self.use_pop.isChecked() and "vib_population" in self.cfg["simulation"]

    def on_mode(self, *_):
        self.tvib.setEnabled(self.mode.currentData() == "emission"
                             and not self.uses_population())
        self.schedule()

    def on_profile(self, *_):
        self.fwhm_l.setEnabled(self.profile.currentData() == "voigt")
        self.schedule()

    def on_range(self, *_):
        self.auto_range = False
        self.schedule()
        self.reset_view()

    def on_axis(self, *_):
        """Convert range and widths to the new axis."""
        old, new = self.axis, self.axis_box.currentData()
        lo, hi = self.lo.value(), self.hi.value()
        self.axis = new
        if 0 < lo < hi:
            a, b = sorted(float(convert_axis(q, old, new)) for q in (lo, hi))
            scale = (b - a) / (hi - lo)
            for w, v in ((self.lo, a), (self.hi, b)):
                with QtCore.QSignalBlocker(w):
                    w.setValue(v)
            for w in (self.fwhm, self.fwhm_l):
                w.set(w.value() * scale)
            self.shift.setValue(0)
        self.marker.hide()
        self.fit_result = None
        self.sharp_btn.setChecked(False)
        self.redraw()
        self.reset_view()

    # ------------------------------------------------------------ drawing
    def schedule(self, *_):
        """A control was changed: leave the fit display and redraw the calculation."""
        self.fit_result = None
        self.timer.start()

    def intensity_args(self):
        sim = self.cfg["simulation"]
        return dict(mode=self.mode.currentData(), T_rot=self.trot.value(),
                    T_vib=self.tvib.value(), units=sim.get("units", "energy"),
                    vib_population=sim["vib_population"] if self.uses_population() else None)

    def redraw(self):
        self.timer.stop()
        self.plot.setLabel("bottom", AXIS_LABEL[self.axis])
        lo, hi, fwhm = self.lo.value(), self.hi.value(), self.fwhm.value()
        self.clear_parts()
        self.draw_sharp()
        if self.lines is None or hi <= lo:
            for c in (self.c_sim, self.c_stick, self.c_meas, self.c_resid):
                c.setData([], [])
            self.x = self.y = np.zeros(0)
            return
        self.inten = self.lines.intensity(**self.intensity_args())
        pos = self.lines.pos[self.axis]
        profile = self.profile.currentData()
        wl = self.fwhm_l.value() if profile == "voigt" else 0.0
        step = max(min(fwhm / 12, (hi - lo) / 1000), (hi - lo) / MAX_POINTS)
        self.x, self.y = convolve_lines(pos, self.inten, lo, hi, step, profile, fwhm, wl)
        self.draw_sticks(pos, lo, hi)
        if self.fit_result is None:
            self.c_sim.setData(self.x, self.y)
            self.draw_measured()
        else:
            self.draw_fit()
        self.table_timer.start()

    def draw_sticks(self, pos, lo, hi):
        if not self.act_sticks.isChecked():
            self.c_stick.setData([], [])
            return
        i = np.flatnonzero((pos >= lo) & (pos <= hi))
        if len(i) > MAX_STICKS:
            i = i[np.argpartition(self.inten[i], -MAX_STICKS)[-MAX_STICKS:]]
        top = (self.inten[i].max() if len(i) else 0) or 1.0
        y = np.zeros(2 * len(i))
        y[1::2] = self.inten[i] / top
        self.c_stick.setData(np.repeat(pos[i], 2), y)

    def measured_on_axis(self):
        """Measured spectrum on the current axis, with the manual correction."""
        x, y = self.measured
        ok = x > 0
        x = convert_axis(x[ok], self.meas_axis.currentData(), self.axis) + self.shift.value()
        o = np.argsort(x)
        return x[o], y[ok][o]

    def clear_parts(self):
        for c in self.part_curves:
            self.plot.removeItem(c)         # also removes the legend entry
        self.part_curves = []

    def draw_fit(self):
        """Measured, total and the contribution of each system; maximum of the bands = 1."""
        r = self.fit_result
        x = r.x + r.shift
        band = r.model - r.baseline
        top = band[r.used].max() or 1.0
        self.resid.show()
        self.legend.removeItem(self.c_meas)
        self.legend.addItem(self.c_meas, "実測")
        self.c_meas.setData(x, (r.y - r.baseline) / top)
        self.c_sim.setData(x, band / top)
        self.c_resid.setData(x[r.used], r.residual[r.used] / top)
        self.meas_info.setText(f"{self.meas_name}：{int(r.used.sum()):,} 点，"
                               f"フィットの残差 rms {100 * r.rms:.2f} %")
        if len(r.components) > 1:
            for i, c in enumerate(r.components):
                col = self.colors["parts"][i % len(self.colors["parts"])]
                self.part_curves.append(self.plot.plot(x, c.curve / top, name=c.name,
                                                       pen=pg.mkPen(col, width=1)))

    def draw_sharp(self):
        self.legend.removeItem(self.c_sharp)
        if self.sharp is None:
            self.c_sharp.setData([], [])
            return
        x, y, _ = self.sharp
        self.c_sharp.setData(x, y / (y.max() or 1.0))
        self.legend.addItem(self.c_sharp, "デコンボリューション")

    def draw_measured(self):
        self.resid.setVisible(self.measured is not None)
        self.legend.removeItem(self.c_meas)
        self.c_meas.setData([], [])
        self.c_resid.setData([], [])
        if self.measured is None:
            return
        self.legend.addItem(self.c_meas, "実測")
        x, y = self.measured_on_axis()
        m = (x >= self.x[0]) & (x <= self.x[-1])
        if m.sum() < 3:
            self.meas_info.setText(f"{self.meas_name}：設定した範囲にデータがありません")
            return
        x, y = x[m], y[m]
        model = np.interp(x, self.x, self.y)
        a, b = scale_to(y, model)
        if a <= 0:
            self.c_meas.setData(x, (y - y.min()) / (np.ptp(y) or 1))
            self.meas_info.setText(f"{self.meas_name}：計算と形が合いません（最大値で規格化）")
            return
        y = (y - b) / a
        r = y - model
        self.c_meas.setData(x, y)
        self.c_resid.setData(x, r)
        self.meas_info.setText(f"{self.meas_name}：{len(x):,} 点，残差 rms "
                               f"{100 * np.sqrt(np.mean(r ** 2)):.2f} %\n"
                               "倍率とベースラインは最小二乗で自動調整")

    def update_table(self):
        if self.lines is None:
            return
        keep = np.ones(len(self.lines), bool)
        if self.in_range.isChecked():
            a, b = self.plot.getViewBox().viewRange()[0]
            p = self.lines.pos[self.axis]
            keep &= (p >= a) & (p <= b)
        words = self.filter.text().lower().split()
        if words:
            keep &= np.array([all(w in f"{b} {t}".lower() for w in words)
                              for b, t in zip(self.lines.band, self.lines.label)], bool)
        self.model.set_lines(self.lines, self.inten, self.axis, keep)
        self.count.setText(f"{int(keep.sum()):,} 本")

    def reset_view(self):
        if self.hi.value() > self.lo.value():
            self.plot.setXRange(self.lo.value(), self.hi.value(), padding=0.01)
            self.plot.enableAutoRange(axis="y")

    def on_row(self, index):
        p = float(self.model.columns[0][self.model.order[index.row()]])
        self.marker.setValue(p)
        self.marker.show()

    def on_mouse(self, scene_pos):
        vb = self.plot.getViewBox()
        if self.lines is None or not vb.sceneBoundingRect().contains(scene_pos):
            self.cursor_label.clear()
            return
        x = vb.mapSceneToView(scene_pos).x()
        L, pos = self.lines, self.lines.pos[self.axis]
        near = np.flatnonzero(np.abs(pos - x) <= 6 * vb.viewPixelSize()[0])
        text = f"{x:.4f}"
        if len(near):
            i = near[np.argmax(self.inten[near])]
            text += (f"　付近で最も強い線：{L.band[i]} {L.label[i]}  "
                     f"J′={L.J_u[i]:g} J″={L.J_l[i]:g}  {pos[i]:.4f}")
        self.cursor_label.setText(text)

    # ------------------------------------------------------------ fit
    def _append_part(self, part, text):
        self.parts.append(part)
        self.part_list.addItem(text)

    def add_part(self, *_):
        key = self.part_box.currentData()
        cfg = systems.load_system(key)
        sim = cfg["simulation"]
        T = float(sim.get("T_rot", 1000.0))
        self._append_part(dict(name=key, cfg=cfg, method="B", T_rot=T,
                               T_vib=float(sim.get("T_vib") or max(T, 3000.0))),
                          self.part_box.currentText())

    def current_part(self):
        """The system of the calculation tab, with edited levels and J limit."""
        cfg = self.build_config()
        key = self.system.currentData() or cfg["molecule"].get("name", "input")
        return dict(name=key, cfg=cfg, method=self.method.currentData(),
                    T_rot=self.trot.value(), T_vib=self.tvib.value())

    def add_current(self, *_):
        try:
            part = self.current_part()
        except ValueError as exc:
            self.error("入力の誤り", str(exc))
            return
        self._append_part(part, f"{self.system.currentText()}  v′={self.vu.text()} "
                                f"v″={self.vl.text()} J≤{self.jmax.value()}")

    def remove_part(self, *_):
        i = self.part_list.currentRow()
        if i >= 0:
            self.part_list.takeItem(i)
            del self.parts[i]

    def run_fit(self, *_):
        if self.fit_worker is not None:
            return
        if self.measured is None:
            self.error("フィット", "先に実測スペクトルを読み込んでください．")
            return
        try:
            if not self.parts:
                self.add_current()
                if not self.parts:
                    return
            names, parts = [], []
            for q in self.parts:                # same key twice: OH_AX, OH_AX (2)
                names.append(q["name"])
                n = names.count(q["name"])
                parts.append(dict(q, name=q["name"] + (f" ({n})" if n > 1 else ""),
                                  vib=self.fit_vib.currentData()))
            profile, w = self.profile.currentData(), self.fwhm.value()
            lorentz = {"gaussian": 0.0, "voigt": self.fwhm_l.value(), "lorentzian": w}[profile]
            options = dict(fwhm=w / 4 if profile == "lorentzian" else w, fwhm_lorentz=lorentz,
                           range=(self.lo.value(), self.hi.value()),
                           exclude=parse_ranges(self.fit_excl.text()), axis=self.axis,
                           baseline=self.fit_base.currentData(),
                           fit_fwhm=self.fit_fwhm.isChecked(),
                           fit_lorentz=self.fit_fwhm.isChecked() and lorentz > 0,
                           fit_shift=self.fit_shift.isChecked(),
                           share_T_rot=self.fit_share.isChecked())
        except ValueError as exc:
            self.error("入力の誤り", str(exc))
            return
        x, y = self.measured_on_axis()
        self.fit_worker = FitWorker(x, y, parts, self.line_cache, options, self)
        self.fit_worker.finished_ok.connect(self.on_fit)
        self.fit_worker.failed.connect(self.on_fit_failed)
        self.fit_worker.finished.connect(self.on_fit_finished)
        self.fit_btn.setEnabled(False)
        self.progress.show()
        self.statusBar().showMessage("フィットしています…")
        self.fit_worker.start()

    def on_fit(self, result, seconds):
        if self.measured is None or result.axis != self.axis:
            return
        self.saved_fit = result
        self.fit_save.setEnabled(True)
        rows = []
        for name, v, e in result.rows():
            for a, b in ((" T_rot (K)", " 回転温度 (K)"), (" T_vib (K)", " 振動温度 (K)"),
                         (" share (%)", " 寄与 (%)"), ("FWHM Gauss", "線幅（ガウス）"),
                         ("FWHM Lorentz", "線幅（ローレンツ）"), ("shift added to x", "波長の補正"),
                         ("cm-1", "cm⁻¹"), ("N(v'=", "占有数 (v′=")):
                name = name.replace(a, b)
            if np.isfinite(e) and e > 0:
                d = max(0, 1 - int(np.floor(np.log10(e))))
                rows.append((name, f"{v:.{min(d, 6)}f}", f"{e:.2g}" if e < 100 else f"{e:.0f}"))
            else:
                rows.append((name, f"{v:.4g}", ""))
        rows.append(("決定係数 R²", f"{result.r2:.5f}", ""))
        rows.append(("残差 rms (%)", f"{100 * result.rms:.2f}", ""))
        self.fit_table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, t in enumerate(row):
                item = QtWidgets.QTableWidgetItem(t)
                item.setToolTip(t)
                if j:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight
                                          | Qt.AlignmentFlag.AlignVCenter)
                self.fit_table.setItem(i, j, item)
        self.fit_notes.setText("\n".join(f"注意：{n}" for n in result.notes))
        self.timer.stop()
        self.fit_result = result
        self.redraw()
        self.reset_view()
        self.statusBar().showMessage(f"フィットが終わりました（{seconds:.1f} 秒）")

    def on_fit_failed(self, message, trace):
        print(trace, file=sys.stderr)
        self.statusBar().showMessage("フィットできませんでした")
        self.error("フィットできませんでした", message)

    def on_fit_finished(self):
        self.fit_worker.deleteLater()
        self.fit_worker = None
        self.fit_btn.setEnabled(True)
        if self.worker is None:
            self.progress.hide()
        self.fitted.emit()

    def save_fit(self, *_):
        def write(path):
            self.saved_fit.write_csv(path)
            q = pathlib.Path(path)
            with open(q.with_name(q.stem + "_parameters.csv"), "w", newline="",
                      encoding="utf-8-sig") as fh:
                w = csv.writer(fh)
                w.writerow(["quantity", "value", "error"])
                w.writerows([n, f"{v:.8g}", f"{e:.3g}" if np.isfinite(e) else ""]
                            for n, v, e in self.saved_fit.rows())
                w.writerows([["R^2", f"{self.saved_fit.r2:.6f}", ""]]
                            + [["note", n, ""] for n in self.saved_fit.notes])
        self._save("フィットの結果を保存（曲線と _parameters.csv の2つ）", "fit.csv",
                   "CSV (*.csv)", write)

    def on_sharpen(self, on):
        self.sharp = None
        if on:
            try:
                if self.measured is None:
                    raise ValueError("先に実測スペクトルを読み込んでください．")
                r = self.fit_result
                if r is not None:
                    m = (r.x >= r.x[r.used][0]) & (r.x <= r.x[r.used][-1])
                    x, y, b = (r.x + r.shift)[m], r.y[m], r.baseline[m]
                    w, wl = r.fwhm, r.fwhm_lorentz
                else:
                    x, y = self.measured_on_axis()
                    m = (x >= self.lo.value()) & (x <= self.hi.value())
                    x, y, b = x[m], y[m], None
                    profile = self.profile.currentData()
                    w = self.fwhm.value()
                    wl = {"gaussian": 0.0, "voigt": self.fwhm_l.value(), "lorentzian": w}[profile]
                    w = w / 100 if profile == "lorentzian" else w
                if len(x) < 10:
                    raise ValueError("設定した範囲に実測データがありません．")
                self.sharp = deconvolve(x, y, w, wl, baseline=b)
                unit = "cm⁻¹" if self.axis == "wavenumber" else "nm"
                self.statusBar().showMessage(
                    f"デコンボリューション：装置関数の幅 {w:.4g} {unit}"
                    f"（{'フィットの結果' if r is not None else '「計算」タブの値'}），"
                    f"反復 {self.sharp[2]} 回")
            except ValueError as exc:
                self.error("デコンボリューション", str(exc))
                with QtCore.QSignalBlocker(self.sharp_btn):
                    self.sharp_btn.setChecked(False)
        self.sharp_save.setEnabled(self.sharp is not None)
        self.draw_sharp()

    def save_sharp(self, *_):
        self._save("デコンボリューションの結果を保存", "deconvolved.csv", "CSV (*.csv)",
                   lambda p: write_spectrum(self.sharp[0], self.sharp[1], p, self.axis))

    # ------------------------------------------------------------ files
    def open_measured(self, *_):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "実測スペクトル", "", "テキスト・CSV (*.csv *.txt *.dat *.asc);;すべて (*)")
        if p:
            self.load_measured(p)

    def load_measured(self, path):
        try:
            self.measured = read_spectrum(path)
        except (OSError, ValueError) as exc:
            self.error("実測スペクトルを読めません", str(exc))
            return
        self.meas_name = pathlib.Path(path).name
        self.meas_info.setText(self.meas_name)
        self.meas_clear.setEnabled(True)
        self.fit_result = None
        self.sharp_btn.setChecked(False)
        self.redraw()

    def clear_measured(self, *_):
        self.measured = self.fit_result = None
        self.sharp_btn.setChecked(False)
        self.meas_clear.setEnabled(False)
        self.meas_info.setText("読み込んでいません")
        self.redraw()

    def _save(self, title, name, filt, write):
        if self.lines is None:
            self.error(title, "先に線リストを計算してください．")
            return
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, title, name, filt)
        if not p:
            return
        try:
            write(p)
            self.statusBar().showMessage(f"保存しました：{p}")
        except OSError as exc:
            self.error("保存できません", str(exc))

    def write_spectrum_csv(self, path):
        self.redraw()
        write_spectrum(self.x, self.y, path, self.axis)

    def write_lines_csv(self, path):
        add_intensities(self.lines.rows, **self.intensity_args())
        write_lines(self.lines.rows, path)

    def write_png(self, path):
        if not self.plot.grab().save(path):
            raise OSError(f"画像を書き込めません：{path}")

    def save_spectrum(self):
        self._save("スペクトルを保存", "spectrum.csv", "CSV (*.csv)", self.write_spectrum_csv)

    def save_lines(self):
        self._save("線リストを保存", "lines.csv", "CSV (*.csv)", self.write_lines_csv)

    def save_png(self):
        self._save("グラフを保存", "spectrum.png", "PNG (*.png)", self.write_png)

    def choose_duo(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Duo の実行ファイル", "",
                                                     "実行ファイル (*.exe);;すべて (*)")
        if p:
            os.environ["DUO_EXE"] = p
            self.settings.setValue("duo_exe", p)
            self.statusBar().showMessage(f"Duo：{p}")

    def error(self, title, text):
        QtWidgets.QMessageBox.warning(self, title, text)

    def closeEvent(self, event):
        if self.fit_worker is not None:
            self.hide()
            self.fit_worker.wait()
        if self.worker is not None:
            self.again = False
            self.hide()
            self.worker.wait()
        super().closeEvent(event)


def main(argv=None):
    ap = argparse.ArgumentParser(description="diatomspec GUI")
    ap.add_argument("input", nargs="?", help="TOML input file")
    ap.add_argument("--system", default="N2_SPS", help="built-in band system")
    a = ap.parse_args(argv)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    win = MainWindow(a.system, a.input)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

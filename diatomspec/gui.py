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

from . import __version__, cards, systems
from .cli import compute_rows
from . import calibrate
from .paths import data_dir
from .saturation import detect_saturation, detect_saturation_image
from .streak import is_streak_file, read_streak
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
                 stick="#777c85", preview="#c9a7ff",
                 resid="#b8bcc4", zero="#55585f", deconv="#e8e8e8", base="#1f2023", alt="#292b2f",
                 parts=["#ffd166", "#7bd88f", "#c792ea", "#ff9f43", "#4dd0e1"]),
    "light": dict(window="#efefef", faint="#8c8c8c",
                 back="#ffffff", fore="#333333", sim="#1f5fbf", meas="#d1495b",
                 stick="#8a8f98", preview="#7b3fbf",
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


FLOOR_PERCENTILE = 2      # zero of a measured curve drawn without a fit (and of previews)


def data_floor(y):
    """Zero of a measured spectrum taken from the data alone: the 2nd percentile."""
    return float(np.percentile(y, FLOOR_PERCENTILE))


def scale_to(measured, model):
    """a, b of measured = a*model + b, with b = data_floor(measured) and a by least
    squares. The zero comes from the data, not from the model: a model that does not
    match (too narrow lines, say) must not push the measured curve below zero.
    a = 0 if not positive."""
    b = data_floor(measured)
    mm = float(model @ model)
    a = float(model @ (measured - b)) / mm if mm > 0 else 0.0
    return (a, b) if a > 0 else (0.0, b)


SPECTRUM_SUFFIXES = (".csv", ".txt", ".dat", ".asc", ".tsv", ".dac")


def system_groups(keep=None):
    """Systems in use as [(heading, entries)]: molecules, atoms, the user's cards.
    keep: key of a system that is listed even if it has been taken out."""
    lst = [s for s in systems.list_systems() if s["enabled"] or s["key"] == keep]
    groups = [("分子", [s for s in lst if s["kind"] == "molecule" and not s["user"]]),
              ("原子・イオン", [s for s in lst if s["kind"] == "atom" and not s["user"]]),
              ("自作カード", [s for s in lst if s["user"]])]
    return [g for g in groups if g[1]]


def fill_systems(box, keep=None):
    """Molecular band systems, the atomic line lists and the user's cards, separated."""
    for i, (_, group) in enumerate(system_groups(keep)):
        if i:
            box.insertSeparator(box.count())
        for s in group:
            box.addItem(s["name"] + ("（自作）" if s["user"] else ""), s["key"])


def link_x(a, b):
    """Keep the x ranges of two plots equal (both ways)."""
    busy = []

    def follow(src, dst):
        def go(_, rng):
            if busy:
                return
            busy.append(1)
            try:
                dst.setXRange(*rng, padding=0)
            finally:
                busy.clear()
        return go
    a.getViewBox().sigXRangeChanged.connect(follow(a, b))
    b.getViewBox().sigXRangeChanged.connect(follow(b, a))


def on_axis(data, unit, cal, axis, shift, index=False):
    """Measured (x, y) as read -> positions on axis, calibrated, with the manual shift,
    sorted. index: also the indices of the points in the data as read."""
    x, y = data
    ok = np.flatnonzero(x > 0)
    x = convert_axis(x[ok], unit, "wavelength_air")
    x, y = cal.apply(x, y[ok])
    x = convert_axis(x, "wavelength_air", axis) + shift
    o = np.argsort(x)
    return (x[o], y[o], ok[o]) if index else (x[o], y[o])


def list_folder(folder, words=()):
    """(subfolders, spectrum files) of a folder; files whose name contains every word."""
    dirs, files = [], []
    for q in pathlib.Path(folder).iterdir():
        try:
            if q.is_dir():
                if not q.name.startswith("."):
                    dirs.append(q)
            elif q.suffix.lower() in SPECTRUM_SUFFIXES and all(
                    w.lower() in q.name.lower() for w in words):
                files.append(q)
        except OSError:                     # unreadable entry: leave it out
            continue
    return sorted(dirs, key=lambda q: q.name.lower()), files


class SortItem(QtWidgets.QTableWidgetItem):
    """Table item sorted by a key; folders stay above files in either order."""
    def __init__(self, text, key, folder=False):
        super().__init__(text)
        self.key, self.folder = key, folder

    def __lt__(self, other):
        if self.folder != other.folder:
            ascending = self.tableWidget().horizontalHeader().sortIndicatorOrder() \
                == QtCore.Qt.SortOrder.AscendingOrder
            return self.folder == ascending
        return self.key < other.key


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
                raise ValueError("この相対強度の決め方に必要な値（A 係数・E_k・g_k，または相対強度）を持つ"
                                 "線がありません．" if "atom" in self.cfg else
                                 "線が1本も得られませんでした．振動準位の範囲を確かめてください．")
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
            comps = make_components(self.parts, self.cache)
            self.finished_ok.emit(fit_spectrum(self.x, self.y, comps, **self.options),
                                  time.perf_counter() - t0)
        except Exception as exc:
            self.failed.emit(str(exc) or type(exc).__name__, traceback.format_exc())


class TaskWorker(QtCore.QThread):
    """Runs one function in the background."""
    finished_ok = QtCore.Signal(object)
    failed = QtCore.Signal(str, str)

    def __init__(self, task, parent=None):
        super().__init__(parent)
        self.task = task

    def run(self):
        try:
            self.finished_ok.emit(self.task())
        except Exception as exc:
            self.failed.emit(str(exc) or type(exc).__name__, traceback.format_exc())


def make_components(parts, cache):
    """Components of a fit; line lists that were calculated before are taken from cache."""
    comps = []
    for q in parts:
        key = config_key(q["cfg"], q["method"])
        if key not in cache:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _, rows = compute_rows(q["cfg"], q["method"])
            if not rows:
                raise ValueError(f"{q['name']}：線が1本も得られませんでした")
            cache[key] = LineArrays(rows)
        comps.append(Component(q["name"], cache[key], T_rot=q["T_rot"], T_vib=q["T_vib"],
                               vib=q["vib"], units=q["cfg"]["simulation"].get("units", "energy")))
    return comps


def same_file(a, b) -> bool:
    """Whether two paths name the same file."""
    try:
        return pathlib.Path(a).resolve() == pathlib.Path(b).resolve()
    except OSError:
        return str(a) == str(b)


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


class WheelGuard(QtCore.QObject):
    """Scrolling the settings panel must not change the setting under the pointer."""

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.Type.Wheel:
            event.ignore()              # goes on to the scroll area
            return True
        return False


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
    calibrated = QtCore.Signal()    # no calibration is running any more

    def __init__(self, system=None, toml=None):
        """system: key of the first system (None: N2_SPS, or the first one in use)."""
        super().__init__()
        self.setWindowTitle("diatomspec")
        self.resize(1280, 860)
        self.cfg = self.file_cfg = self.lines = self.worker = self.measured = None
        self.fit_worker = self.fit_result = self.sharp = self.cal_worker = None
        self.cal = calibrate.Calibration()
        self.lamp, self.table_kind, self.lamp_path = None, "", None
        self.sens_rows = []
        self.preview = self.folder = self.saturation = None
        self.streak = self.streak_range = self.streak_key = None
        self.sat_regions = []
        self.card_window = None
        self.pick_filter = dict(elements=set(), range=False)     # filters of the picker
        self.line_cache, self.parts, self.part_curves = {}, [], []
        self.axis = "wavelength_air"
        self.again = False
        self.x = self.y = self.inten = np.zeros(0)
        self.settings = QtCore.QSettings("diatomspec", "gui")
        from .dockbar import DockManager
        self.docks = DockManager(self)        # result docks: full window and back
        self.timer = self._timer(30, self.redraw)
        self.table_timer = self._timer(250, self.update_table)
        self._build_controls()
        self._build_plot()
        from .streak_gui import StreakPanel
        # settings panel spans the full height; the streak image sits above the spectrum only
        self.setCorner(Qt.Corner.TopLeftCorner, Qt.DockWidgetArea.LeftDockWidgetArea)
        self.setCorner(Qt.Corner.BottomLeftCorner, Qt.DockWidgetArea.LeftDockWidgetArea)
        self.setCorner(Qt.Corner.TopRightCorner, Qt.DockWidgetArea.RightDockWidgetArea)
        self.setCorner(Qt.Corner.BottomRightCorner, Qt.DockWidgetArea.RightDockWidgetArea)
        self.streak_win = StreakPanel(self)
        from .transport_gui import TransportPanel
        self.transport = TransportPanel(self)
        self.transport.attach()
        self._build_menu()
        self.apply_theme(self.settings.value("theme", "dark"))
        if toml:
            if not self.load_toml(toml):
                raise SystemExit(f"cannot read {toml}")
        else:
            if system is None:
                off = cards.switched_off()
                groups = system_groups() if "N2_SPS" in off else []
                system = groups[0][1][0]["key"] if groups else "N2_SPS"
            if not self.open_system(system):
                raise SystemExit(f"unknown system {system!r}")

    def _timer(self, ms, slot):
        t = QtCore.QTimer(self)
        t.setSingleShot(True)
        t.setInterval(ms)
        t.timeout.connect(slot)
        return t

    # ------------------------------------------------------------ construction
    def _build_controls(self):
        W = QtWidgets
        from .picker import SystemBox
        self.system = SystemBox(self)           # its list is the window of picker.py
        fill_systems(self.system)
        self.system.setSizeAdjustPolicy(
            W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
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
        self.cards_btn = W.QPushButton("カード…")
        self.cards_btn.setToolTip("一覧に出す発光系を選んだり，自分の輝線のカードを登録したりします")
        h = W.QHBoxLayout()
        h.addWidget(self.system, 1)
        h.addWidget(self.cards_btn)
        f.addRow(h)
        f.addRow("v′", self.vu)
        f.addRow("v″", self.vl)
        f.addRow("J の上限", self.jmax)
        self.atom_int = combo([("boltzmann", "励起温度（ボルツマン分布）"),
                               ("nist", "NIST の相対強度（光源に依存）")])
        self.atom_int.setToolTip("原子の線の相対強度の決め方．励起温度：I ∝ g_k A_ki ν exp(−E_k/kT)．"
                                 "NIST の相対強度は測った光源と条件に依存する目安です．")
        f.addRow("相対強度", self.atom_int)
        self.form_system = f
        f.addRow(self.run_btn)
        f.addRow(self.note)

        self.trot = ValueSlider(20, 60000, 300, suffix=" K")
        self.tvib = ValueSlider(50, 50000, 3000, suffix=" K", step=100)
        self.use_pop = W.QCheckBox("入力ファイルの振動分布を使う")
        g2 = W.QGroupBox("温度")
        f = W.QFormLayout(g2)
        f.addRow("回転温度", self.trot)
        f.addRow("振動温度", self.tvib)
        f.addRow("", self.use_pop)
        self.form_temp = f

        self.axis_box = combo(AXES)
        self.lo, self.hi = number(3, 0, 1e6), number(3, 0, 1e6)
        rng = W.QHBoxLayout()
        rng.addWidget(self.lo, 1)
        rng.addWidget(W.QLabel("〜"))
        rng.addWidget(self.hi, 1)
        self.fit_range_btn = W.QPushButton("実測に合わせる")
        self.fit_range_btn.setToolTip("計算の範囲を，読み込んだ実測スペクトルの範囲"
                                      "（今の横軸，校正とずれの補正のあと）に合わせます．")
        self.fit_range_btn.setEnabled(False)
        self.fit_range_auto = W.QCheckBox("実測を読み込んだら範囲を自動で合わせる")
        self.fit_range_auto.setChecked(
            str(self.settings.value("fit_range_on_load", "true")).lower() == "true")
        self.profile = combo(PROFILES)
        self.fwhm = ValueSlider(0.001, 100, 0.1, decimals=4, step=0.01)
        self.fwhm_l = ValueSlider(0.001, 100, 0.02, decimals=4, step=0.01)
        g3 = W.QGroupBox("横軸と線形")
        f = W.QFormLayout(g3)
        f.addRow("横軸", self.axis_box)
        f.addRow("範囲", rng)
        f.addRow("", self.fit_range_btn)
        f.addRow("", self.fit_range_auto)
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
        self.sat_mode = combo([("auto", "自動で検出"), ("level", "レベルを指定"),
                               ("off", "検出しない")])
        self.sat_mode.setToolTip("飽和した（または飽和しかけた）点は，フィットと校正に使いません．"
                                 "グラフでは赤い帯で示します．")
        self.sat_level = number(0, 1, 1e9, 1000)
        self.sat_level.setValue(65535)
        self.sat_level.setSuffix(" カウント")
        self.sat_level.setEnabled(False)
        self.sat_info = W.QLabel()
        self.sat_info.setWordWrap(True)
        sh = W.QHBoxLayout()
        sh.addWidget(self.sat_mode, 1)
        sh.addWidget(self.sat_level, 1)
        g4 = W.QGroupBox("実測スペクトル")
        f = W.QFormLayout(g4)
        f.addRow(h)
        f.addRow("1列目の単位", self.meas_axis)
        f.addRow("位置の補正", self.shift)
        f.addRow("飽和", sh)
        f.addRow(self.meas_info)
        f.addRow(self.sat_info)

        self.part_pick = W.QPushButton("発光系を選ぶ…")
        self.part_pick.setToolTip("フィットする発光系を，検索・元素・実測の範囲で絞り込んで選びます")
        self.part_here = W.QPushButton("「計算」の系を追加")
        self.part_del = W.QPushButton("選んだ系を外す")
        self.part_list = W.QListWidget()
        self.part_list.setFixedHeight(84)
        h1, h2 = W.QHBoxLayout(), W.QHBoxLayout()
        h1.addWidget(self.part_pick)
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

        def note(text):
            w = W.QLabel(text)
            w.setWordWrap(True)
            return w

        self.lamp_btn = W.QPushButton("水銀灯のデータを読み込む…")
        self.lamp_info = note("線幅を測り，「計算」タブの半値全幅に入れます．"
                              "放電と同じスリット幅で測ったデータを使ってください．")
        self.lamp_pick = W.QPushButton("使う水銀線を選ぶ")
        self.lamp_pick.setToolTip("下の表に水銀線を出します．チェックを外した線は，"
                                  "線幅と波長軸の補正に使いません．")
        self.lamp_pick.setEnabled(False)
        g9 = W.QGroupBox("波長分解能（水銀輝線）")
        f = W.QFormLayout(g9)
        f.addRow(self.lamp_btn)
        f.addRow(self.lamp_pick)
        f.addRow(self.lamp_info)

        self.cal_from = combo([("bands", "バンドヘッド"), ("lamp", "水銀輝線")])
        self.cal_deg = combo([(0, "一定のずれ"), (1, "1次"), (2, "2次"), (3, "3次")])
        self.cal_deg.setCurrentIndex(2)
        self.cal_x_btn = W.QPushButton("波長軸の補正を求める")
        self.cal_x_on = W.QCheckBox("補正を使う")
        self.cal_x_info = note("バンドヘッドには「実測とフィット」タブで選んだ発光系を使います．")
        g10 = W.QGroupBox("波長軸")
        f = W.QFormLayout(g10)
        f.addRow("基準", self.cal_from)
        f.addRow("補正の式", self.cal_deg)
        f.addRow(self.cal_x_btn)
        f.addRow(self.cal_x_on)
        f.addRow(self.cal_x_info)

        self.cal_sdeg = combo([(None, "自動")] + [(k, f"{k}次") for k in (1, 2, 3, 4, 5)])
        self.cal_ssel = combo([("auto", "自動（外れ値も外す）"), ("strength", "強さと重なりだけ")])
        self.cal_ssel.setToolTip("自動：弱いバンドと重なったバンドに加えて，外すと感度の曲線への"
                                 "当てはまりが大きく良くなるバンド（2本だけの系列は系列ごと）を外します．"
                                 "表のチェックを変えると，その選び方（手動）になります")
        self.cal_excl = W.QLineEdit()
        self.cal_excl.setPlaceholderText("例：N2_SPS (0,0); N2_SPS v'=2")
        self.cal_excl.setToolTip("バンド名，または系列（v′）の名前を ; で区切って書きます")
        self.cal_s_btn = W.QPushButton("感度の補正を求める")
        self.cal_s_redo = W.QPushButton("選んだバンドで求め直す")
        self.cal_s_redo.setEnabled(False)
        self.cal_s_redo.setToolTip("表のチェックを変えると曲線はすぐに当て直します．"
                                   "これは，補正したスペクトルのフィットから全部やり直します")
        self.cal_s_pick = W.QPushButton("使うバンドを選ぶ")
        self.cal_s_pick.setEnabled(False)
        self.cal_groups = W.QListWidget()
        self.cal_groups.setToolTip("チェックした系列（同じ v′ から出るバンドの組）だけで感度を求めます．"
                                   "外すと曲線をすぐに当て直します．もう一度「感度の補正を求める」"
                                   "ときも，外した系列は使いません")
        self.cal_groups.hide()
        self.cal_groups_note = note("感度の補正を求めると，使える系列（v′=0，v′=1 …）が並びます．")
        self.cal_s_on = W.QCheckBox("補正を使う")
        self.cal_s_info = note("同じ v′ から出るバンドの強度比を，A 係数の比と比べます．"
                               "先に波長軸を補正してください．")
        g11 = W.QGroupBox("感度（A 係数）")
        f = W.QFormLayout(g11)
        f.addRow("補正の式", self.cal_sdeg)
        f.addRow("バンドの選び方", self.cal_ssel)
        f.addRow("使わないバンド", self.cal_excl)
        f.addRow(self.cal_s_btn)
        f.addRow(QtWidgets.QLabel("使う系列"))
        f.addRow(self.cal_groups)
        f.addRow(self.cal_groups_note)
        hs = W.QHBoxLayout()
        hs.addWidget(self.cal_s_pick)
        hs.addWidget(self.cal_s_redo)
        f.addRow(hs)
        f.addRow(self.cal_s_on)
        f.addRow(self.cal_s_info)

        self.cal_table = W.QTableWidget(0, 4)
        self.cal_table.verticalHeader().hide()
        self.cal_table.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.cal_table.horizontalHeader().setSectionResizeMode(
            0, W.QHeaderView.ResizeMode.Stretch)
        self.cal_table.setMinimumHeight(250)
        for k in (1, 2, 3):
            self.cal_table.setColumnWidth(k, 66)
        self.cal_load = W.QPushButton("校正を読み込む…")
        self.cal_save = W.QPushButton("校正を保存…")
        self.cal_out = W.QPushButton("補正したスペクトルを保存…")
        h = W.QHBoxLayout()
        h.addWidget(self.cal_load)
        h.addWidget(self.cal_save)
        # ---- correction curves
        self.curve_x = pg.PlotWidget()
        self.curve_s = pg.PlotWidget()
        for w, left in ((self.curve_x, "足す量 (nm)"), (self.curve_s, "相対感度")):
            w.setFixedHeight(230)
            w.setLabel("left", left)
            w.showGrid(x=True, y=True, alpha=0.15)
            w.getAxis("left").setWidth(48)
            for side in ("left", "bottom"):
                w.getAxis(side).enableAutoSIPrefix(False)
            w.setMenuEnabled(False)
        self.curve_x.setLabel("bottom", "実測の波長 (nm)")
        self.curve_s.setLabel("bottom", "補正後の波長 (nm)")
        self.curve_info = note("波長軸：実測の波長に足す量．感度：補正前の強度 ÷ 補正後の強度"
                               "（有効な範囲の最大を 1）．点は校正に使ったバンド・輝線，"
                               "白抜きは使わなかったバンド，破線は点の外側です．")
        self.curve_x_lbl = QtWidgets.QLabel("波長軸の補正")
        self.curve_s_lbl = QtWidgets.QLabel("感度の補正")
        g13 = W.QGroupBox("補正カーブ")
        v13 = W.QVBoxLayout(g13)
        for w in (self.curve_x_lbl, self.curve_x, self.curve_s_lbl, self.curve_s, self.curve_info):
            v13.addWidget(w)
        g12 = W.QGroupBox("校正の結果")
        f = W.QFormLayout(g12)
        f.addRow(self.cal_table)
        f.addRow(h)
        f.addRow(self.cal_out)
        for w in (self.cal_x_on, self.cal_s_on):
            w.setEnabled(False)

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
            for kind in (W.QComboBox, W.QAbstractSpinBox, W.QSlider):
                for w in panel.findChildren(kind):
                    w.installEventFilter(self.wheel_guard)
            return area

        self.wheel_guard = WheelGuard(self)

        self.tabs = W.QTabWidget()
        self.tabs.addTab(page((g1, g2, g3)), "計算")
        from .identify_gui import IdentifyPanel
        self.ident = IdentifyPanel(self)
        self.tabs.addTab(page((g4, g5, g6, g7, self.ident, g8)), "実測とフィット")
        self.tabs.addTab(page((g9, g10, g11, g12, g13)), "校正")
        self.tabs.insertTab(0, self._build_files(), "ファイル")
        self.tabs.setCurrentIndex(1)            # start on the calculation
        self.tabs.setMinimumWidth(360)
        dock = W.QDockWidget("設定")
        dock.setObjectName("settings")            # for saveState / restoreState
        dock.setFeatures(W.QDockWidget.DockWidgetFeature.DockWidgetMovable)
        dock.setWidget(self.tabs)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)

        self.system.activated.connect(self.on_system)
        self.cards_btn.clicked.connect(self.show_cards)
        self.run_btn.clicked.connect(self.compute)
        for w in (self.vu, self.vl):
            w.returnPressed.connect(self.compute)
        self.use_pop.toggled.connect(self.on_population)
        self.profile.currentIndexChanged.connect(self.on_profile)
        self.axis_box.currentIndexChanged.connect(self.on_axis)
        self.atom_int.currentIndexChanged.connect(self.on_atom_intensity)
        for s in (self.trot, self.tvib, self.fwhm, self.fwhm_l):
            s.changed.connect(self.schedule)
        for w in (self.lo, self.hi):
            w.valueChanged.connect(self.on_range)
        self.fit_range_btn.clicked.connect(self.fit_range_to_measured)
        self.fit_range_auto.toggled.connect(
            lambda on: self.settings.setValue("fit_range_on_load", "true" if on else "false"))
        self.shift.valueChanged.connect(self.schedule)
        self.meas_axis.currentIndexChanged.connect(self.schedule)
        self.sat_mode.currentIndexChanged.connect(self.update_saturation)
        self.sat_level.valueChanged.connect(self.update_saturation)
        self.meas_btn.clicked.connect(self.open_measured)
        self.meas_clear.clicked.connect(self.clear_measured)
        self.part_pick.clicked.connect(self.pick_parts)
        self.part_here.clicked.connect(self.add_current)
        self.part_del.clicked.connect(self.remove_part)
        self.fit_btn.clicked.connect(self.run_fit)
        self.fit_save.clicked.connect(self.save_fit)
        self.sharp_btn.toggled.connect(self.on_sharpen)
        self.lamp_btn.clicked.connect(self.open_lamp)
        self.lamp_pick.clicked.connect(self.show_lamp_table)
        self.cal_table.itemChanged.connect(self.on_table_check)
        self.cal_s_redo.clicked.connect(self.redo_sensitivity)
        self.cal_s_pick.clicked.connect(lambda *_: self.show_sensitivity_table())
        self.cal_groups.itemChanged.connect(self.on_group_check)
        self.cal_x_btn.clicked.connect(self.calibrate_axis)
        self.cal_s_btn.clicked.connect(self.calibrate_sensitivity)
        for w in (self.cal_x_on, self.cal_s_on):
            w.toggled.connect(self.on_calibration)
        self.cal_load.clicked.connect(self.load_calibration)
        self.cal_save.clicked.connect(self.save_calibration)
        self.cal_out.clicked.connect(self.save_corrected)
        self.sharp_save.clicked.connect(self.save_sharp)

    def _build_plot(self):
        W = QtWidgets
        pg.setConfigOptions(antialias=True)
        self.plot = pg.PlotWidget()
        self.plot.showGrid(x=True, y=True, alpha=0.15)
        self.plot.setLabel("left", "相対強度")
        self.legend = self.plot.addLegend(offset=(-10, 10))
        self.legend_state = None            # see place_legend
        self.plot.getViewBox().sigResized.connect(self.place_legend)
        self.c_stick = self.plot.plot(connect="pairs")
        self.c_meas = self.plot.plot()
        self.c_prev = self.plot.plot()
        self.c_sharp = self.plot.plot()
        self.hidden = set()                 # keys of curve_items() the user switched off
        self._applying = False
        # right click on the plot: switch curves on and off (above pyqtgraph's own items)
        vb_menu = self.plot.getViewBox().menu
        self.curve_menu = QtWidgets.QMenu("線の表示", vb_menu)
        first = vb_menu.actions()[0] if vb_menu.actions() else None
        vb_menu.insertMenu(first, self.curve_menu)
        if first is not None:
            vb_menu.insertSeparator(first)
        vb_menu.aboutToShow.connect(self._curve_menu)
        self.c_sim = self.plot.plot(name="計算")
        for key, c in (("sim", self.c_sim), ("meas", self.c_meas), ("prev", self.c_prev),
                       ("sharp", self.c_sharp), ("stick", self.c_stick)):
            self._mirror_visibility(key, c)
        for c in (self.c_sim, self.c_meas, self.c_sharp):     # painting dominates the redraw time
            c.setDownsampling(auto=True, method="peak")
            c.setClipToView(True)
        self.marker = pg.InfiniteLine(angle=90, pen=pg.mkPen("#e08e0b", width=1.2))
        self.ident.connect_plot()
        self.marker.hide()
        self.plot.addItem(self.marker, ignoreBounds=True)
        self.resid = pg.PlotWidget()
        self.resid.showGrid(x=True, y=True, alpha=0.15)
        self.resid.setLabel("left", "実測−計算")
        # the same x range as the spectrum.  Not setXLink: that lines the two views up by
        # their positions on the screen, which goes wrong when the residual plot is
        # shown after it was hidden (its geometry is stale) or with display scaling.
        link_x(self.plot, self.resid)
        self.resid.getViewBox().enableAutoRange(x=False)     # x follows the spectrum only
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
        self.c_prev.setPen(pg.mkPen(c["preview"], width=1, style=QtCore.Qt.PenStyle.DashLine))
        self.c_resid.setPen(pg.mkPen(c["resid"], width=1))
        self.zero.setPen(pg.mkPen(c["zero"]))
        for i, q in enumerate(self.part_curves):
            q.setPen(pg.mkPen(c["parts"][i % len(c["parts"])], width=1))
        self.legend.setLabelTextColor(c["fore"])
        back = pg.mkColor(c["back"])            # readable over the peak labels
        back.setAlpha(225)
        self.legend.setBrush(pg.mkBrush(back))
        for _, label in self.legend.items:
            label.setText(label.text, color=c["fore"])
        if hasattr(self, "curve_x"):
            self.draw_cal_curves()
        if hasattr(self, "streak_win"):
            self.streak_win.apply_theme()
            self.streak_win.draw_series()
        if hasattr(self, "transport"):
            self.transport.apply_theme()
        if self.card_window is not None:
            self.card_window.rebuild()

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
        self._action(m, "発光系のカード…", self.show_cards, "Ctrl+K")
        m.addSeparator()
        self._action(m, "作業状態を開く…", self.open_session, "Ctrl+Shift+O")
        self._action(m, "作業状態を保存…", self.save_session, "Ctrl+Shift+S")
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
        self.act_streak = self._action(m, "ストリーク画像を表示", self.show_streak, "Ctrl+T")
        self.act_streak.setEnabled(False)
        self.act_light = self._action(m, "明るい配色（論文の図など）", self.switch_theme)
        self.act_light.setCheckable(True)
        self.act_light.setChecked(self.settings.value("theme", "dark") == "light")

    # ------------------------------------------------------------ inputs
    def on_system(self, *_):
        """Calculate the system shown in the box."""
        key = self.system.currentData()
        self.set_config(systems.load_system(key) if key else self.file_cfg)

    def show_cards(self, *_):
        """The card window: systems in use, the user's own cards."""
        from .cards_gui import CardWindow
        if self.card_window is None:
            self.card_window = CardWindow(self)
        else:
            self.card_window.rebuild()
        self.card_window.show()
        self.card_window.raise_()
        self.card_window.activateWindow()

    def open_system(self, key) -> bool:
        """Choose a system by key, also one that has been taken out. False: unknown."""
        i = self.system.findData(key) if key else -1
        if i < 0:
            if key not in {s["key"] for s in systems.list_systems()}:
                return False
            self.refresh_systems(keep=key)
            i = self.system.findData(key)
        self.system.setCurrentIndex(i)
        self.on_system()
        return True

    def refresh_systems(self, renamed=None, keep=None):
        """Fill the lists of systems again after the cards have changed.  The system of
        the calculation stays, also when it has been taken out.
        renamed: (old key, new key) of a card; keep: a key to list in any case."""
        key, text = self.system.currentData(), self.system.currentText()
        name = self.system.itemText(0) if self.system.itemData(0) == "" else None
        known = {s["key"] for s in systems.list_systems()}
        if renamed and key == renamed[0]:
            key = renamed[1]
        if key and key not in known:            # the card was deleted: go on with its data
            self.file_cfg, name, key = self.cfg, text, ""
        with QtCore.QSignalBlocker(self.system):
            self.system.clear()
            if name is not None:
                self.system.addItem(name, "")
            fill_systems(self.system, keep or key)
            self.system.setCurrentIndex(max(0, self.system.findData(key)))
        self.ident.fill(renamed)
        if keep is None and cards.is_user(key) and systems.load_system(key) != self.cfg:
            self.on_system()                    # the card in use was edited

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
                    (self.axis_box, self.profile, self.use_pop, self.lo, self.hi)]
        self.vu.setText(self._v0[0])
        self.vl.setText(self._v0[1])
        self.jmax.setValue(self._j0)
        self.axis = sp.get("axis", "wavelength_air")
        self.axis_box.setCurrentIndex(self.axis_box.findData(self.axis))
        self.profile.setCurrentIndex(self.profile.findData(sp.get("profile", "gaussian")))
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
        self.show_atom_controls(cfg)
        self.model.clear()
        self.count.clear()
        self.marker.hide()
        self.on_profile()
        self.on_population()
        self.compute()

    def show_atom_controls(self, cfg):
        """Atomic lines: excitation temperature, intensity mode; no v, J, T_vib."""
        atom = "atom" in cfg
        for w in (self.vu, self.vl, self.jmax):
            self.form_system.setRowVisible(w, not atom)
        self.form_system.setRowVisible(self.atom_int, atom)
        self.form_temp.setRowVisible(self.tvib, not atom)
        self.form_temp.labelForField(self.trot).setText("励起温度" if atom else "回転温度")
        self.trot.setToolTip("原子の線：上準位の分布をこの温度のボルツマン分布とします" if atom else "")
        if atom:
            own = isinstance(cfg["atom"].get("lines"), list)       # a card with its own lines
            with QtCore.QSignalBlocker(self.atom_int):
                self.atom_int.setItemText(1, "登録した相対強度" if own
                                          else "NIST の相対強度（光源に依存）")
                self.atom_int.setCurrentIndex(max(0, self.atom_int.findData(
                    cfg["atom"].get("intensity", "boltzmann"))))
            self.trot.setEnabled(self.atom_int.currentData() == "boltzmann")
        else:
            self.trot.setEnabled(True)

    def on_atom_intensity(self, *_):
        if self.cfg is not None and "atom" in self.cfg:
            self.trot.setEnabled(self.atom_int.currentData() == "boltzmann")
            self.compute()

    def build_config(self):
        """The configuration with the edited levels and J limit."""
        cfg = copy.deepcopy(self.cfg)
        if "atom" in cfg:
            cfg["atom"]["intensity"] = self.atom_int.currentData()
        vu, vl = parse_levels(self.vu.text()), parse_levels(self.vl.text())
        for t in cfg["simulation"]["transitions"]:
            if self.vu.text() != self._v0[0]:
                t["v_upper"] = vu
            if self.vl.text() != self._v0[1]:
                t["v_lower"] = vl
            if self.jmax.value() != self._j0:
                t["Jmax"] = self.jmax.value()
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
        # The GUI always uses method B; method A (Duo) is in the command line version.
        self.worker = Worker(cfg, "B", self.cfg, self)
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
        if self.cfg["simulation"].get("mode", "emission") != "emission":
            text.append("注意：この入力ファイルは吸収の指定ですが，GUI は発光として計算します．")
        self.note.setText("\n".join(t for t in text if t))
        if self.auto_range:
            p = lines.pos[self.axis]
            for w, v in ((self.lo, p.min()), (self.hi, p.max())):
                with QtCore.QSignalBlocker(w):
                    w.setValue(v)
            self.auto_range = False
        self.setWindowTitle(f"diatomspec — {self.system.currentText()}")
        self.statusBar().showMessage(f"{len(lines):,} 本の線を {seconds:.1f} 秒で計算しました")
        self.marker.hide()
        self.redraw()
        self.reset_view()

    def on_failed(self, message, trace):
        if self.worker.source is not self.cfg:
            return
        print(trace, file=sys.stderr)
        self.statusBar().showMessage("計算できませんでした")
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

    def on_population(self, *_):
        self.tvib.setEnabled(not self.uses_population())
        self.schedule()

    def on_profile(self, *_):
        self.fwhm_l.setEnabled(self.profile.currentData() == "voigt")
        self.schedule()

    def on_range(self, *_):
        self.auto_range = False
        self.schedule()
        self.reset_view()

    def fit_range_to_measured(self, *_):
        """Set the computed range to the range of the measured spectrum on the current
        axis (calibrated, with the manual shift).  False if there is none."""
        if self.measured is None:
            return False
        x, _ = self.measured_on_axis()
        x = x[np.isfinite(x)]
        if len(x) < 2 or not x.max() > x.min():
            return False
        for w, v in ((self.lo, float(x.min())), (self.hi, float(x.max()))):
            with QtCore.QSignalBlocker(w):
                w.setValue(v)
        self.on_range()
        self.statusBar().showMessage(
            f"計算の範囲を実測に合わせました：{self.lo.value():g}～{self.hi.value():g}")
        return True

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
        self.ident.clear()
        self.redraw()
        self.reset_view()

    # ------------------------------------------------------------ drawing
    def schedule(self, *_):
        """A control was changed: leave the fit display and redraw the calculation."""
        self.fit_result = None
        self.timer.start()

    def intensity_args(self):
        sim = self.cfg["simulation"]
        return dict(mode="emission", T_rot=self.trot.value(),
                    T_vib=self.tvib.value(), units=sim.get("units", "energy"),
                    vib_population=sim["vib_population"] if self.uses_population() else None)

    def redraw(self):
        try:
            self._redraw()
        finally:
            self.apply_visibility()

    # ------------------------------------------------------------ shown curves
    def curve_items(self):
        """[(key, label, items, has data)] of what the main plot can show."""
        def has(c):
            x, _ = c.getData()
            return x is not None and len(x) > 0
        out = [("sim", "計算", [self.c_sim], has(self.c_sim)),
               ("meas", "実測", [self.c_meas], has(self.c_meas)),
               ("prev", "プレビュー", [self.c_prev], has(self.c_prev)),
               ("sharp", "デコンボリューション", [self.c_sharp], has(self.c_sharp)),
               ("stick", "線の位置", [self.c_stick], has(self.c_stick))]
        for c in self.part_curves:
            name = c.opts.get("name") or "成分"
            out.append((f"part:{name}", f"成分：{name}", [c], True))
        for key, (item, lines) in self.ident.mark_groups.items():
            out.append((f"peak:{key}", item.name(), [item] + lines, True))
        out.append(("sat", "飽和の帯", list(self.sat_regions), bool(self.sat_regions)))
        out.append(("resid", "残差のグラフ", [self.resid], self.measured is not None))
        return out

    def _mirror_visibility(self, key, item):
        """A click on the legend also hides a curve: remember it like the menu does."""
        def changed():
            if self._applying:
                return
            (self.hidden.discard if item.isVisible() else self.hidden.add)(key)
        item.visibleChanged.connect(changed)

    def apply_visibility(self):
        self._applying = True
        try:
            self._apply_visibility()
        finally:
            self._applying = False
        self.place_legend()

    def place_legend(self, *_):
        """In the corner of the plot; with labelled peaks, in rows above the plot, so
        that it covers neither the labels nor the peaks."""
        item, legend = self.plot.getPlotItem(), self.legend
        above = bool(self.ident.mark_groups)
        if above:
            avail = item.vb.width() - 10
            widest = max((a.width() + b.width() + 14 for a, b in legend.items), default=1)
            state = (max(1, min(len(legend.items), int(avail // widest))),
                     tuple(b.text for _, b in legend.items))
        else:
            state = None
        if state == self.legend_state:
            return
        self.legend_state = state
        legend.columnCount = 0                  # lay out afresh: removed entries leave holes
        legend.setColumnCount(state[0] if above else 1)
        if above:
            legend.setParentItem(item)
            legend.anchor((1, 0), (1, 0), offset=(-4, 0))
            item.layout.setRowFixedHeight(0, legend.height() + 4)      # the title row
        else:
            legend.setParentItem(item.vb)
            legend.anchor((1, 0), (1, 0), offset=(-10, 10))
            item.layout.setRowFixedHeight(0, 0)

    def sync_visibility(self, *_):
        """After a click on a legend entry that stands for several items."""
        if not self._applying:
            self.apply_visibility()

    def _apply_visibility(self):
        for key, _, items, _ in self.curve_items():
            for it in items:
                if key == "resid":
                    it.setVisible(self.measured is not None and key not in self.hidden)
                else:
                    it.setVisible(key not in self.hidden)

    def set_curve_shown(self, key, shown):
        (self.hidden.discard if shown else self.hidden.add)(key)
        self.apply_visibility()

    def show_all_curves(self):
        self.hidden.clear()
        self.apply_visibility()

    def _curve_menu(self):
        """Rebuilt each time the plot's context menu opens."""
        m = self.curve_menu
        m.clear()
        any_ = False
        for key, label, _, present in self.curve_items():
            if not present:
                continue
            any_ = True
            a = m.addAction(label)
            a.setCheckable(True)
            a.setChecked(key not in self.hidden)
            a.toggled.connect(lambda on, k=key: self.set_curve_shown(k, on))
        if not any_:
            m.addAction("表示している線がありません").setEnabled(False)
        m.addSeparator()
        m.addAction("すべて表示", self.show_all_curves).setEnabled(bool(self.hidden))

    def _redraw(self):
        self.timer.stop()
        if self.streak is not None:
            cal = self.active_calibration().wavelength
            key = (self.axis, self.shift.value(), self.meas_axis.currentData(),
                   None if cal is None else (tuple(cal.coef), cal.center, cal.half))
            if key != self.streak_key:
                self.streak_key = key
                self.streak_win.redraw_all()
        self.plot.setLabel("bottom", AXIS_LABEL[self.axis])
        lo, hi, fwhm = self.lo.value(), self.hi.value(), self.fwhm.value()
        self.clear_parts()
        self.draw_sharp()
        if self.lines is None or hi <= lo:
            for c in (self.c_sim, self.c_stick, self.c_meas, self.c_resid):
                c.setData([], [])
            self.x = self.y = np.zeros(0)
            self.draw_preview()
            self.draw_saturation()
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
        self.draw_preview()
        self.draw_saturation()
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

    def measured_in_air(self, data=None, index=False):
        """Measured spectrum (or data) as read, positions as air wavelength (nm).
        index: also return the indices of the points in the data as read."""
        x, y = self.measured if data is None else data
        ok = np.flatnonzero(x > 0)
        x = convert_axis(x[ok], self.meas_axis.currentData(), "wavelength_air")
        o = np.argsort(x)
        return (x[o], y[ok][o], ok[o]) if index else (x[o], y[ok][o])

    def measured_range(self):
        """(lo, hi) of the measured spectrum in air wavelength (nm), as drawn, or None."""
        if self.measured is None:
            return None
        x = convert_axis(self.measured_on_axis()[0], self.axis, "wavelength_air")
        return (float(x.min()), float(x.max())) if len(x) else None

    def active_calibration(self):
        return calibrate.Calibration(
            self.cal.fwhm, self.cal.wavelength if self.cal_x_on.isChecked() else None,
            self.cal.sensitivity if self.cal_s_on.isChecked() else None, self.cal.source)

    def measured_on_axis(self, data=None, index=False):
        """Measured spectrum (or data) on the current axis, calibrated, with the manual
        correction. index: also return the indices of the points in the data as read."""
        return on_axis(self.measured if data is None else data, self.meas_axis.currentData(),
                       self.active_calibration(), self.axis, self.shift.value(), index)

    # ------------------------------------------------------------ streak camera
    def meas_label(self):
        if self.streak is not None and self.streak_range:
            t0, t1 = self.streak_range
            return f"{self.meas_name}（{t0:g}～{t1:g} {self.streak.time_unit}）"
        return self.meas_name

    def axis_label(self):
        return AXIS_LABEL[self.axis]

    def streak_axis(self, wl):
        """Columns of a streak image on the current axis (unsorted)."""
        x = convert_axis(np.asarray(wl, float), self.meas_axis.currentData(), "wavelength_air")
        x = self.active_calibration().correct_x(x)
        return convert_axis(x, "wavelength_air", self.axis) + self.shift.value()

    def streak_preparer(self):
        """Function (x, y) as read -> (x, y, drop) for fits outside the main thread;
        takes the settings as they are now."""
        unit, cal, axis, shift = (self.meas_axis.currentData(), self.active_calibration(),
                                  self.axis, self.shift.value())
        sat, streak = self.saturation, self.streak
        fixed = None if sat is None else sat.mask.copy()

        def prepare(data, window=None):
            """window (t0, t1): saturation judged on the image rows of that window"""
            x, y, i = on_axis(data, unit, cal, axis, shift, index=True)
            mask = (sat.columns(streak.data[streak._rows(*window)])
                    if sat is not None and sat.image and window is not None and streak is not None
                    else fixed)
            return x, y, (None if mask is None or len(mask) != len(data[0]) else mask[i])
        return prepare

    def show_streak(self, *_):
        if self.streak is None:
            self.error("ストリーク", "ストリークカメラのデータを読み込んでいません．")
            return
        self.streak_win.show()

    def set_streak_range(self, t0, t1):
        """Measured spectrum = mean of the streak rows from t0 to t1."""
        if self.streak is None:
            return
        try:
            self.measured = self.streak.spectrum(t0, t1)
        except ValueError as exc:
            self.statusBar().showMessage(str(exc))
            return
        self.streak_range = (t0, t1)
        self.meas_info.setText(f"{self.meas_name}（{t0:g}～{t1:g} {self.streak.time_unit} の平均）")
        self.fit_result = None
        self.sharp_btn.setChecked(False)
        self.update_saturation()
        self.redraw()

    # ------------------------------------------------------------ saturation
    def update_saturation(self, *_):
        """Detect saturated points in the raw measured counts."""
        mode = self.sat_mode.currentData()
        self.sat_level.setEnabled(mode == "level")
        self.saturation = None
        level = self.sat_level.value() if mode == "level" else None
        if self.measured is not None and mode != "off" and self.streak is not None:
            # streak: the raw pixels of the chosen time rows, not the mean spectrum
            s = self.streak
            try:
                rows = s._rows(*(self.streak_range or (None, None)))
            except ValueError:
                rows = None
            self.saturation = detect_saturation_image(s.wavelength, s.data, level, rows)
        elif self.measured is not None and mode != "off":
            self.saturation = detect_saturation(*self.measured, level)
        if self.measured is None:
            self.sat_info.setText("")
        elif self.saturation is None:
            self.sat_info.setText("飽和は見つかりませんでした" if mode != "off" else "")
        else:
            unit = "cm⁻¹" if self.meas_axis.currentData() == "wavenumber" else "nm"
            self.sat_info.setText(self.saturation.describe(unit)
                                  + "．フィットと校正では除き，グラフに赤い帯で示します．")
        if self.fit_result is not None:      # fitted with other points
            self.fit_result = None
            self.fit_notes.setText("飽和の設定が変わったので，フィットし直してください．")
        self.schedule()

    def saturated(self, index):
        """Mask of saturated points, for the indices of points in the data as read."""
        if self.saturation is None:
            return np.zeros(len(index), bool)
        return self.saturation.mask[index]

    def draw_saturation(self):
        for r in self.sat_regions:
            self.plot.removeItem(r)
        self.sat_regions = []
        if self.measured is None or self.saturation is None:
            return
        x, _, i = self.measured_on_axis(index=True)
        m = self.saturated(i)
        if not m.any() or len(x) < 2:
            return
        dx = float(np.median(np.diff(x)))
        edges = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            r = pg.LinearRegionItem((x[a] - dx / 2, x[b - 1] + dx / 2), movable=False,
                                    brush=pg.mkBrush(255, 70, 70, 60),
                                    pen=pg.mkPen(None))
            r.setZValue(-10)
            r.setToolTip("飽和の疑い：フィットと校正に使いません")
            self.plot.addItem(r, ignoreBounds=True)
            self.sat_regions.append(r)

    def clear_parts(self):
        for c in self.part_curves:
            self.plot.removeItem(c)         # also removes the legend entry
        self.part_curves = []

    def draw_fit(self):
        """Measured, total and the contribution of each system; maximum of the bands = 1."""
        r = self.fit_result
        x = r.x + r.shift
        inside = np.isfinite(r.model)       # nothing is calculated outside the fitted range
        band = r.model - r.baseline
        top = band[r.used].max() or 1.0
        self.resid.show()
        self.resid.setXRange(*self.plot.viewRange()[0], padding=0)
        self.legend.removeItem(self.c_meas)
        self.legend.addItem(self.c_meas, "実測")
        self.c_meas.setData(x, (r.y - r.baseline) / top)
        self.c_sim.setData(x[inside], band[inside] / top)
        self.c_resid.setData(x[r.used], r.residual[r.used] / top)
        self.meas_info.setText(f"{self.meas_label()}：{int(r.used.sum()):,} 点，"
                               f"フィットの残差 rms {100 * r.rms:.2f} %")
        if len(r.components) > 1:
            for i, c in enumerate(r.components):
                col = self.colors["parts"][i % len(self.colors["parts"])]
                self.part_curves.append(self.plot.plot(x[inside], c.curve[inside] / top,
                                                       name=c.name,
                                                       pen=pg.mkPen(col, width=1)))
                self._mirror_visibility(f"part:{c.name}", self.part_curves[-1])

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
        self.resid.setXRange(*self.plot.viewRange()[0], padding=0)
        self.legend.removeItem(self.c_meas)
        self.c_meas.setData([], [])
        self.c_resid.setData([], [])
        if self.measured is None:
            return
        self.legend.addItem(self.c_meas, "実測")
        x, y = self.measured_on_axis()
        m = (x >= self.x[0]) & (x <= self.x[-1])
        if m.sum() < 3:
            self.meas_info.setText(f"{self.meas_label()}：設定した範囲にデータがありません")
            return
        x, y = x[m], y[m]
        model = np.interp(x, self.x, self.y)
        a, b = scale_to(y, model)
        if a <= 0:
            self.c_meas.setData(x, (y - b) / ((y.max() - b) or 1))
            self.meas_info.setText(f"{self.meas_label()}：計算と形が合いません（最大値で規格化）")
            return
        y = (y - b) / a
        r = y - model
        self.c_meas.setData(x, y)
        self.c_resid.setData(x, r)
        self.meas_info.setText(f"{self.meas_label()}：{len(x):,} 点，残差 rms "
                               f"{100 * np.sqrt(np.mean(r ** 2)):.2f} %\n"
                               "ゼロはデータの下から 2 %（プレビューと同じ），倍率だけ最小二乗で自動調整")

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

    def pick_parts(self, *_):
        """Choose the systems of the fit; those in the list are checked already."""
        from .picker import SystemPicker
        p = SystemPicker(self, "フィットする発光系を選ぶ", checked=[q["name"] for q in self.parts])
        p.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        offered = set(p.infos)
        p.accepted_keys.connect(lambda keys: self.set_parts(keys, offered))
        p.open()
        self.picker = p

    def set_parts(self, keys, offered):
        """Take out the offered systems that are not in keys, add the new ones.  Systems
        that stay keep their temperatures and levels."""
        for i in reversed(range(len(self.parts))):
            if self.parts[i]["name"] in offered and self.parts[i]["name"] not in keys:
                self.part_list.takeItem(i)
                del self.parts[i]
        have = {q["name"] for q in self.parts}
        for k in keys:
            if k not in have:
                self.add_part(k)

    def add_part(self, key):
        """Add a system to the fit with the settings of its file."""
        cfg = systems.load_system(key)
        sim = cfg["simulation"]
        T = float(sim.get("T_rot", 1000.0))
        self._append_part(dict(name=key, cfg=cfg, method="B", T_rot=T,
                               T_vib=float(sim.get("T_vib") or max(T, 3000.0))),
                          cfg.get("system", {}).get("name", key)
                          + ("（自作）" if cards.is_user(key) else ""))

    def current_part(self):
        """The system of the calculation tab, with edited levels and J limit."""
        cfg = self.build_config()
        key = self.system.currentData() or cfg["molecule"].get("name", "input")
        return dict(name=key, cfg=cfg, method="B",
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

    def fit_parts(self, vib):
        if not self.parts:
            self.add_current()
        names, parts = [], []
        for q in self.parts:                    # same key twice: OH_AX, OH_AX (2)
            names.append(q["name"])
            n = names.count(q["name"])
            parts.append(dict(q, name=q["name"] + (f" ({n})" if n > 1 else ""), vib=vib))
        return parts

    def run_fit(self, *_):
        if self.fit_worker is not None:
            return
        if self.measured is None:
            self.error("フィット", "先に実測スペクトルを読み込んでください．")
            return
        setup = self.fit_setup()
        if setup is None:
            return
        parts, options = setup
        x, y, i = self.measured_on_axis(index=True)
        options["drop"] = self.saturated(i)
        self.fit_worker = FitWorker(x, y, parts, self.line_cache, options, self)
        self.fit_worker.finished_ok.connect(self.on_fit)
        self.fit_worker.failed.connect(self.on_fit_failed)
        self.fit_worker.finished.connect(self.on_fit_finished)
        self.fit_btn.setEnabled(False)
        self.progress.show()
        self.statusBar().showMessage("フィットしています…")
        self.fit_worker.start()

    def fit_setup(self):
        """(parts, fit_spectrum options) from the fit settings, or None (error shown)."""
        try:
            parts = self.fit_parts(self.fit_vib.currentData())
            if not parts:
                return None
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
            return None
        return parts, options

    def on_fit(self, result, seconds):
        if self.measured is None or result.axis != self.axis:
            return
        self.saved_fit = result
        self.fit_save.setEnabled(True)
        rows = []
        for name, v, e in result.rows():
            for a, b in ((" T_rot (K)", " 回転温度 (K)"), (" T_exc (K)", " 励起温度 (K)"), (" T_vib (K)", " 振動温度 (K)"),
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
        self.statusBar().showMessage(
            f"フィットが終わりました（{seconds:.1f} 秒）"
            + (f"　注意が {len(result.notes)} 件あります（結果の下に表示）" if result.notes else ""))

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

    # ------------------------------------------------------------ calibration
    def open_lamp(self, *_):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "水銀灯のスペクトル（空気中の波長 nm）", "",
            "テキスト・CSV (*.csv *.txt *.dat *.asc);;すべて (*)")
        if p:
            self.load_lamp(p)

    def load_lamp(self, path):
        try:
            self.lamp = calibrate.fit_lamp(*read_spectrum(path))
        except (OSError, ValueError) as exc:
            self.error("水銀灯のデータ", str(exc))
            return
        self.cal.source = pathlib.Path(path).name
        self.lamp_path = str(pathlib.Path(path).resolve())
        self.lamp_pick.setEnabled(True)
        self.on_lamp_lines()
        self.show_lamp_table()

    def on_lamp_lines(self):
        """The lamp or its choice of lines changed: width (and Hg axis correction) anew."""
        r = self.lamp
        self.cal.fwhm, self.cal.lamp_lines = r.fwhm, r.used
        n = sum(l.good for l in r.lines)
        text = [f"{self.cal.source}：半値全幅 {r.fwhm:.3f} nm"
                f"（{n} 本の中央値，線による差 ±{r.spread:.3f}）"]
        if self.axis != "wavenumber":
            self.fwhm.set(r.fwhm)
            text.append("「計算」タブの半値全幅に入れました．")
        self.lamp_info.setText("\n".join(text + [f"注意：{q}" for q in r.notes]))
        w = self.cal.wavelength
        if w and w.points and all(q["name"] == "Hg" for q in w.points):
            # the axis correction came from the lamp lines: follow the new choice
            try:
                self.cal.wavelength = r.wavelength(len(w.coef) - 1)
                self.cal_x_info.setText(
                    f"水銀線の選択に合わせて求め直しました：{len(r.used)} 本，"
                    f"rms {self.cal.wavelength.rms:.4f} nm")
            except ValueError as exc:
                self.cal.wavelength = None
                with QtCore.QSignalBlocker(self.cal_x_on):
                    self.cal_x_on.setChecked(False)
                self.cal_x_on.setEnabled(False)
                self.cal_x_info.setText(f"波長軸の補正を取り消しました：{exc}")
            self.on_calibration()

    def show_lamp_table(self, *_):
        if self.lamp is None:
            return
        reasons = calibrate.LAMP_REASONS
        self.show_points(
            ["使う・輝線", "測定 (nm)", "ずれ (nm)", "半値全幅"],
            [(f"Hg {q.reference:.3f}" + (f"（{reasons[q.reason]}）" if q.reason else ""),
              f"{q.measured:.3f}", f"{q.reference - q.measured:+.4f}", f"{q.fwhm:.3f}")
             for q in self.lamp.lines],
            checks=[q.good for q in self.lamp.lines], kind="lamp")
        tips = {"overlap": "近くの弱い線と重なるため，自動では使いません",
                "saturated": "飽和の疑いがあるため（頂点が平ら，または複数の線が同じ高さで"
                             "頭打ち），自動では使いません",
                "misfit": "ガウス関数の中心がピークからずれたため，自動では使いません"}
        for i, q in enumerate(self.lamp.lines):
            if q.reason:
                self.cal_table.item(i, 0).setToolTip(tips[q.reason])

    def on_table_check(self, item):
        if self.table_kind == "lamp":
            self.on_lamp_check(item)
        elif self.table_kind == "sensitivity":
            self.on_sensitivity_check(item)

    def on_lamp_check(self, item):
        if self.table_kind != "lamp" or item.column() != 0 or self.lamp is None:
            return
        use = [q.reference for i, q in enumerate(self.lamp.lines)
               if self.cal_table.item(i, 0) is not None
               and self.cal_table.item(i, 0).checkState() == QtCore.Qt.CheckState.Checked]
        try:
            self.lamp.select(use=use)
        except ValueError as exc:
            with QtCore.QSignalBlocker(self.cal_table):
                item.setCheckState(QtCore.Qt.CheckState.Checked)
            self.error("水銀線の選択", str(exc))
            return
        self.on_lamp_lines()
        self.statusBar().showMessage(
            f"水銀線 {len(use)} 本で半値全幅 {self.lamp.fwhm:.3f} nm になりました")

    def show_points(self, head, rows, checks=None, kind=""):
        with QtCore.QSignalBlocker(self.cal_table):
            self.table_kind = kind
            self.cal_table.clearSpans()
            self.cal_table.setHorizontalHeaderLabels(head)
            self.cal_table.setRowCount(len(rows))
            for i, row in enumerate(rows):
                for j, t in enumerate(row):
                    item = QtWidgets.QTableWidgetItem(t)
                    item.setToolTip(t)
                    if j == 0 and checks is not None:
                        item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled
                                      | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
                        item.setCheckState(QtCore.Qt.CheckState.Checked if checks[i]
                                           else QtCore.Qt.CheckState.Unchecked)
                    self.cal_table.setItem(i, j, item)

    def run_calibration(self, title, task, done):
        """Run task() in the background, then done(result)."""
        if self.cal_worker is not None:
            return

        def failed(message, trace):
            print(trace, file=sys.stderr)
            self.statusBar().showMessage("校正できませんでした")
            self.error(title, message)

        def finished():
            self.cal_worker.deleteLater()
            self.cal_worker = None
            for b in (self.cal_x_btn, self.cal_s_btn, self.lamp_btn):
                b.setEnabled(True)
            if self.worker is None and self.fit_worker is None:
                self.progress.hide()
            self.calibrated.emit()
        self.cal_worker = TaskWorker(task, self)
        self.cal_worker.finished_ok.connect(done)
        self.cal_worker.failed.connect(failed)
        self.cal_worker.finished.connect(finished)
        for b in (self.cal_x_btn, self.cal_s_btn, self.lamp_btn):
            b.setEnabled(False)
        self.progress.show()
        self.statusBar().showMessage(f"{title}を求めています…")
        self.cal_worker.start()

    def calibration_input(self, title):
        """(x, y, parts, fwhm) or None"""
        if self.measured is None:
            self.error(title, "先に実測スペクトルを読み込んでください．")
            return None
        try:
            parts = self.fit_parts("free")
        except ValueError as exc:
            self.error("入力の誤り", str(exc))
            return None
        if not parts:
            return None
        w = self.cal.fwhm or (self.fwhm.value() if self.axis != "wavenumber" else 0.1)
        x, y, i = self.measured_in_air(index=True)
        keep = ~self.saturated(i)               # saturated points would bias the result
        return x[keep], y[keep], parts, w

    def calibrate_axis(self, *_):
        degree = self.cal_deg.currentData()
        if self.cal_from.currentData() == "lamp":
            try:
                if self.lamp is None:
                    raise ValueError("先に水銀灯のデータを読み込んでください．")
                self.on_axis_points(self.lamp.wavelength(degree))
            except ValueError as exc:
                self.error("波長軸の補正", str(exc))
            return
        q = self.calibration_input("波長軸の補正")
        if q:
            x, y, parts, w = q
            self.run_calibration(
                "波長軸の補正", lambda: calibrate.wavelength_from_bands(
                    x, y, make_components(parts, self.line_cache), w, degree),
                self.on_axis_points)

    def on_axis_points(self, p):
        self.cal.wavelength = p
        self.show_points(["バンド・輝線", "基準 (nm)", "ずれ (nm)", "残差 (nm)"],
                         [(q["name"], f"{q['reference']:.3f}", f"{q['offset']:+.4f}",
                           f"{q['residual']:+.4f}") for q in p.points])
        self.cal_x_info.setText("\n".join(
            [f"{len(p.points)} 点，補正後のばらつき rms {p.rms:.4f} nm"]
            + [f"注意：{n}" for n in p.notes]))
        self.statusBar().showMessage("波長軸の補正を求めました")
        self.enable_calibration(self.cal_x_on)

    def calibrate_sensitivity(self, *_):
        q = self.calibration_input("感度の補正")
        if q:
            x, y, parts, w = q
            x = calibrate.Calibration(
                wavelength=self.active_calibration().wavelength).correct_x(x)
            degree = self.cal_sdeg.currentData()
            exclude = ([t.strip() for t in self.cal_excl.text().split(";") if t.strip()]
                       + sorted(self.groups_off()))
            select = self.cal_ssel.currentData()
            self.run_calibration(
                "感度の補正", lambda: calibrate.sensitivity_from_bands(
                    x, y, make_components(parts, self.line_cache), w, degree, exclude=exclude,
                    select=select),
                self.on_sensitivity)

    def on_sensitivity(self, p, message="感度の補正を求めました"):
        self.cal.sensitivity = p
        self.show_sensitivity_table()
        self.show_groups()
        self.cal_s_info.setText("\n".join(
            [f"{len(p.points)} バンド，{len(p.coef) - 1} 次式，ばらつき {100 * p.rms:.0f} %"]
            + [f"注意：{n}" for n in p.notes]))
        self.cal_s_pick.setEnabled(bool(p.bands))
        self.cal_s_redo.setEnabled(bool(p.bands))
        self.statusBar().showMessage(message)
        self.enable_calibration(self.cal_s_on)

    def show_sensitivity_table(self):
        """Candidate bands by v' progression, with checks: the bands used for the response."""
        p = self.cal.sensitivity
        if p is None:
            return
        if not p.bands:                 # calibration files of earlier versions
            self.show_points(["バンド", "波長 (nm)", "相対感度", "ずれ (%)"],
                             [(q["name"], f"{q['reference']:.1f}", f"{q['response']:.3f}",
                               f"{100 * q['residual']:+.1f}") for q in p.points])
            return
        F, C = QtCore.Qt.ItemFlag, QtCore.Qt.CheckState
        resp = {q["name"]: q["response"] for q in p.points}
        groups = []
        for b in p.bands:
            if not groups or groups[-1][0] != b["group"]:
                groups.append((b["group"], []))
            groups[-1][1].append(b)
        rows = []
        for g, bs in groups:
            rows.append(("group", g, bs))
            rows.extend(("band", b["name"], b) for b in bs)
        self.sens_rows = rows
        bold = QtGui.QFont()
        bold.setBold(True)
        with QtCore.QSignalBlocker(self.cal_table):
            self.table_kind = "sensitivity"
            self.cal_table.clearSpans()
            self.cal_table.setHorizontalHeaderLabels(["系列・バンド", "波長 (nm)", "相対感度",
                                                      "ずれ (%)"])
            self.cal_table.setRowCount(len(rows))
            for i, (kind, name, q) in enumerate(rows):
                if kind == "group":
                    # weak or overlapped bands are added one by one, not with the row
                    can = ([b for b in q if b.get("ln_ratio") is not None]
                           or [b for b in q if self._band_choosable(b)])
                    on = sum(b["selected"] for b in can)
                    used = sum(b["used"] for b in q)
                    texts = [name, "", "", f"{used} 本使用" if used else "使わない"]
                    state = C.Checked if can and on == len(can) else C.PartiallyChecked if on else C.Unchecked
                    tip = (f"{name}：同じ上の準位から出るバンドの組．2本以上使うと強度比が得られます"
                           if can else f"{name}：使えるバンドがありません")
                else:
                    dev = (f"{100 * q['residual']:+.1f}" if q.get("residual") is not None else "")
                    reason = calibrate.BAND_REASONS.get(q.get("reason"), "")
                    texts = ["　" + name.split()[-1], f"{q['wavelength']:.1f}",
                             f"{resp[name]:.3f}" if name in resp else "",
                             dev if q["used"] or not reason else (dev + " " if dev else "") + f"（{reason}）"]
                    state = C.Checked if q["selected"] else C.Unchecked
                    tip = name + ("" if q["used"] else f"：使っていません（{reason}）" if reason else "")
                    if q.get("reason") == "outlier" and q.get("outlier"):
                        a, b = q["outlier"]
                        tip += f"．外すと感度の曲線からのばらつきが {100 * a:.0f} % → {100 * b:.0f} % になりました"
                    if q.get("ln_ratio") is None and self._band_choosable(q):
                        tip += "．チェックすると，スペクトルのフィットからやり直します"
                for j, t in enumerate(texts):
                    item = QtWidgets.QTableWidgetItem(t)
                    item.setToolTip(tip)
                    if kind == "group":
                        item.setFont(bold)
                    if j == 0:
                        choosable = (any(self._band_choosable(b) for b in q) if kind == "group"
                                     else self._band_choosable(q))
                        item.setFlags(F.ItemIsEnabled | (F.ItemIsUserCheckable if choosable
                                                         else F.NoItemFlags))
                        item.setCheckState(state)
                    elif kind == "band" and not q["used"]:
                        item.setForeground(QtGui.QColor(self.colors["faint"]))
                    self.cal_table.setItem(i, j, item)
                if kind == "group":
                    self.cal_table.setSpan(i, 0, 1, 3)

    @staticmethod
    def _band_choosable(b):
        """Bands with a measured ratio, and weak or overlapped bands inside the data."""
        return b.get("ln_ratio") is not None or b.get("reason") in ("weak", "overlap")

    def selected_bands(self, item=None):
        """Names of the checked bands; a changed progression row sets all its bands."""
        C = QtCore.Qt.CheckState
        chosen = set()
        group_state = {}
        if item is not None and self.sens_rows[item.row()][0] == "group":
            group_state[self.sens_rows[item.row()][1]] = item.checkState() != C.Unchecked
        for i, (kind, name, q) in enumerate(self.sens_rows):
            if kind != "band" or not self._band_choosable(q):
                continue
            if q["group"] in group_state and q.get("ln_ratio") is not None:
                if group_state[q["group"]]:
                    chosen.add(name)
            elif self.cal_table.item(i, 0).checkState() == C.Checked:
                chosen.add(name)
        return chosen

    def on_sensitivity_check(self, item):
        if item.column() != 0 or self.cal.sensitivity is None:
            return
        self.choose_bands(self.selected_bands(item))

    def groups_off(self):
        """Progressions the user unchecked in "使う系列" (not those the automatic choice
        left out): they stay out when the calibration is computed again."""
        return set(getattr(self, "_groups_off", set()))

    def show_groups(self):
        """One check per v' progression of the candidate bands."""
        p = self.cal.sensitivity
        C, F = QtCore.Qt.CheckState, QtCore.Qt.ItemFlag
        with QtCore.QSignalBlocker(self.cal_groups):
            self.cal_groups.clear()
            groups = {}
            for b in (p.bands if p else []):
                groups.setdefault(b["group"], []).append(b)
            for g, bs in groups.items():
                can = [b for b in bs if self._band_choosable(b)]
                used = sum(b["used"] for b in bs)
                text = (f"{g}（{used} 本使用 / 候補 {len(can)} 本）" if can
                        else f"{g}（使えるバンドなし）")
                it = QtWidgets.QListWidgetItem(text)
                it.setData(Qt.ItemDataRole.UserRole, g)
                it.setFlags(F.ItemIsEnabled | (F.ItemIsUserCheckable if can else F.NoItemFlags))
                it.setCheckState(C.Checked if any(b["selected"] for b in bs) else C.Unchecked)
                self.cal_groups.addItem(it)
        n = self.cal_groups.count()
        if n:
            row = self.cal_groups.sizeHintForRow(0)
            self.cal_groups.setFixedHeight(min(n, 6) * row + 2 * self.cal_groups.frameWidth() + 4)
        self.cal_groups.setVisible(bool(groups))
        self.cal_groups_note.setVisible(not groups)

    def on_group_check(self, item):
        """A progression on or off: all its usable bands follow."""
        p = self.cal.sensitivity
        if p is None or not p.bands:
            return
        g = item.data(Qt.ItemDataRole.UserRole)
        on = item.checkState() == QtCore.Qt.CheckState.Checked
        self._groups_off = self.groups_off() - {g} if on else self.groups_off() | {g}
        bs = [b for b in p.bands if b["group"] == g]
        measured = [b for b in bs if b.get("ln_ratio") is not None]
        add = measured or [b for b in bs if self._band_choosable(b)]
        chosen = {b["name"] for b in p.bands if b["selected"] and b["group"] != g}
        if on:
            chosen |= {b["name"] for b in add}
        self.choose_bands(chosen)

    def choose_bands(self, chosen):
        """New selection of bands: the curve is refit at once, or the whole calibration is
        redone if a band without a measured ratio was added."""
        p = self.cal.sensitivity
        bands = [dict(b, selected=b["name"] in chosen) for b in p.bands]
        if any(b["selected"] and b.get("ln_ratio") is None for b in bands):
            self.redo_sensitivity(chosen)       # weak or overlapped: fit the spectrum again
            return
        try:
            new = calibrate.fit_response(bands, self.cal_sdeg.currentData())
        except ValueError as exc:
            self.show_sensitivity_table()          # back to the checks that worked
            self.show_groups()
            self.error("バンドの選択", str(exc))
            return
        self.on_sensitivity(new, f"{len(new.points)} バンドで感度の曲線を当て直しました"
                                 f"（ばらつき {100 * new.rms:.0f} %）")

    def redo_sensitivity(self, chosen=None):
        """Full calibration with the chosen bands (default: the checks of the table)."""
        p = self.cal.sensitivity
        if p is None or not p.bands:
            return
        if not isinstance(chosen, (set, list, tuple)):
            chosen = {b["name"] for b in p.bands if b["selected"]}
        q = self.calibration_input("感度の補正")
        if q:
            x, y, parts, w = q
            x = calibrate.Calibration(
                wavelength=self.active_calibration().wavelength).correct_x(x)
            degree = self.cal_sdeg.currentData()
            use = sorted(chosen)
            self.run_calibration(
                "感度の補正", lambda: calibrate.sensitivity_from_bands(
                    x, y, make_components(parts, self.line_cache), w, degree, use=use),
                self.on_sensitivity)

    def enable_calibration(self, box):
        box.setEnabled(True)
        with QtCore.QSignalBlocker(box):
            box.setChecked(True)
        self.on_calibration()

    def on_calibration(self, *_):
        """The measured spectrum changed: an earlier fit no longer belongs to it."""
        self.draw_cal_curves()
        self.sharp_btn.setChecked(False)
        self.schedule()

    def draw_cal_curves(self):
        """Correction curves of the axis and of the response, with the points behind them."""
        self.show_groups()
        c = self.colors
        for w in (self.curve_x, self.curve_s):
            w.clear()
            w.setBackground(c["back"])
            for side in ("left", "bottom"):
                w.getAxis(side).setPen(c["fore"])
                w.getAxis(side).setTextPen(c["fore"])
        dash = QtCore.Qt.PenStyle.DashLine

        def line(w, x, y, color, style=QtCore.Qt.PenStyle.SolidLine):
            w.addItem(pg.PlotDataItem(x, y, pen=pg.mkPen(color, width=1.6, style=style)))

        def span(p, data):
            lo, hi = p.lo, p.hi
            if data is not None and len(data):
                lo, hi = min(lo, float(np.min(data))), max(hi, float(np.max(data)))
            m = 0.03 * (hi - lo or 1)
            return lo - m, hi + m

        # ---- axis: nm added to the measured wavelength
        p = self.cal.wavelength
        self.curve_x_lbl.setText("波長軸の補正" + ("" if p else "（まだありません）"))
        if p:
            raw = self.measured[0] if self.measured is not None and self.axis != "wavenumber" else None
            if raw is not None:
                raw = np.asarray(raw, float)
                raw = raw[(raw > 150) & (raw < 3000)]
            lo, hi = span(p, raw)
            inner = np.linspace(p.lo, p.hi, 300)
            line(self.curve_x, inner, p.linear(inner), c["sim"])
            for a, b in ((lo, p.lo), (p.hi, hi)):
                if b > a:
                    t = np.linspace(a, b, 50)
                    line(self.curve_x, t, p.linear(t), c["sim"], dash)
            pts = p.points
            if pts:
                xm = np.array([q.get("measured", q["reference"] - q["offset"]) for q in pts])
                off = np.array([q["offset"] for q in pts])
                err = np.array([q.get("error") or 0.0 for q in pts])
                self.curve_x.addItem(pg.ErrorBarItem(x=xm, y=off, height=2 * err,
                                                     pen=pg.mkPen(c["meas"], width=1)))
                self.curve_x.addItem(pg.ScatterPlotItem(xm, off, size=7, brush=pg.mkBrush(c["meas"]),
                                                        pen=pg.mkPen(c["meas"])))
            self.curve_x.setXRange(lo, hi, padding=0)
            self.curve_x.enableAutoRange(axis="y")
        # ---- response, by v' progression
        p = self.cal.sensitivity
        self.curve_s_lbl.setText("感度の補正" + ("" if p else "（まだありません）"))
        if p:
            lo, hi = span(p, [b["wavelength"] for b in p.bands] if p.bands else None)
            inner = np.linspace(p.lo, p.hi, 300)
            line(self.curve_s, inner, np.exp(p(inner)), c["sim"])
            for a, b in ((lo, p.lo), (p.hi, hi)):
                if b > a:
                    t = np.linspace(a, b, 50)
                    line(self.curve_s, t, np.exp(p(t)), c["sim"], dash)
            colors = c["parts"]
            groups = list(dict.fromkeys(b["group"] for b in p.bands)) if p.bands else []
            used = {q["name"]: q for q in p.points}
            legend = self.curve_s.addLegend(offset=(4, 4), labelTextColor=c["fore"],
                                            brush=pg.mkBrush(c["back"]))
            for k, g in enumerate(groups or [None]):
                col = colors[k % len(colors)]
                bs = [b for b in p.bands if b["group"] == g] if g else []
                pts = ([used[b["name"]] for b in bs if b["name"] in used] if g else p.points)
                if pts:
                    x = np.array([q["reference"] for q in pts])
                    y = np.array([q["response"] for q in pts])
                    e = np.array([q["error"] for q in pts]) * y
                    self.curve_s.addItem(pg.ErrorBarItem(x=x, y=y, height=2 * e,
                                                         pen=pg.mkPen(col, width=1)))
                    sc = pg.ScatterPlotItem(x, y, size=8, brush=pg.mkBrush(col), pen=pg.mkPen(col))
                    self.curve_s.addItem(sc)
                    if g:
                        legend.addItem(sc, g)
                # bands with a ratio that were not used: where their own progression puts
                # them (a progression left out as a whole: its mean placed on the curve)
                rest = [b for b in bs if b["name"] not in used and b.get("ln_ratio") is not None]
                free = [b for b in rest if b.get("residual") is None]
                if len(free) >= 2:
                    lam = np.array([b["wavelength"] for b in free])
                    d = np.array([b["ln_ratio"] for b in free]) - p(lam)
                    res = dict(zip([b["name"] for b in free], d - d.mean()))
                else:
                    res = {}
                rest = [b for b in rest if b.get("residual") is not None or b["name"] in res]
                if rest:
                    x = np.array([b["wavelength"] for b in rest])
                    y = np.exp(p(x) + np.array([b["residual"] if b.get("residual") is not None
                                                else res[b["name"]] for b in rest]))
                    hollow = pg.ScatterPlotItem(x, y, size=8, brush=pg.mkBrush(None),
                                                pen=pg.mkPen(col, width=1.4))
                    self.curve_s.addItem(hollow)
                    if g and not pts:
                        legend.addItem(hollow, g + "（使わない）")
            self.curve_s.setXRange(lo, hi, padding=0)
            self.curve_s.enableAutoRange(axis="y")

    def save_calibration(self, *_):
        if not (self.cal.fwhm or self.cal.wavelength or self.cal.sensitivity):
            self.error("校正を保存", "まだ校正していません．")
            return
        self._save("校正を保存", "calibration.json", "校正ファイル (*.json)", self.cal.save)

    def load_calibration(self, *_):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "校正を読み込む", "",
                                                     "校正ファイル (*.json)")
        if p:
            self.read_calibration(p)

    def read_calibration(self, path):
        try:
            self.cal = calibrate.Calibration.load(path)
        except (OSError, ValueError) as exc:
            self.error("校正を読み込む", str(exc))
            return
        for box in (self.cal_x_on, self.cal_s_on):
            with QtCore.QSignalBlocker(box):
                box.setChecked(False)
            box.setEnabled(False)
        self.lamp = None
        self.lamp_pick.setEnabled(False)
        if self.cal.fwhm:
            used = "，".join(f"{q:.3f}" for q in self.cal.lamp_lines)
            self.lamp_info.setText(f"半値全幅 {self.cal.fwhm:.3f} nm（校正ファイルの値）"
                                   + (f"\n使った水銀線（nm）：{used}" if used else ""))
            if self.axis != "wavenumber":
                self.fwhm.set(self.cal.fwhm)
        if self.cal.sensitivity:
            self.on_sensitivity(self.cal.sensitivity)
        if self.cal.wavelength:
            self.on_axis_points(self.cal.wavelength)
        self.on_calibration()
        self.statusBar().showMessage(f"校正を読み込みました：{path}")

    def save_corrected(self, *_):
        if self.measured is None:
            self.error("補正したスペクトルを保存", "先に実測スペクトルを読み込んでください．")
            return
        x, y = self.active_calibration().apply(*self.measured_in_air())
        self._save("補正したスペクトルを保存（空気中の波長 nm）", "corrected.csv", "CSV (*.csv)",
                   lambda p: write_spectrum(x, y, p, "wavelength_air"))

    # ------------------------------------------------------------ file browser
    def _build_files(self):
        W = QtWidgets
        self.dir_edit = W.QLineEdit()
        self.dir_edit.setPlaceholderText("フォルダの場所（Enter で開く）")
        self.dir_btn = W.QPushButton("フォルダを選ぶ…")
        self.dir_up = W.QPushButton("上へ")
        self.file_filter = W.QLineEdit()
        self.file_filter.setPlaceholderText("絞り込み（例：14-4kV 5us）")
        self.file_filter.setClearButtonEnabled(True)
        t = self.file_table = W.QTableWidget(0, 3)
        t.setHorizontalHeaderLabels(["名前", "更新日時", "KB"])
        t.verticalHeader().hide()
        t.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        t.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
        t.setSelectionMode(W.QAbstractItemView.SelectionMode.SingleSelection)
        t.horizontalHeader().setSectionResizeMode(0, W.QHeaderView.ResizeMode.Stretch)
        t.setColumnWidth(1, 112)
        t.setColumnWidth(2, 52)
        t.setSortingEnabled(True)
        t.sortByColumn(0, QtCore.Qt.SortOrder.AscendingOrder)
        t.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        t.setWordWrap(False)
        t.setTextElideMode(QtCore.Qt.TextElideMode.ElideMiddle)
        self.file_info = W.QLabel("フォルダを選んでください．")
        self.file_info.setWordWrap(True)
        help_ = W.QLabel("クリック（または ↑↓）でプレビュー，ダブルクリック（または Enter）で"
                         "実測スペクトルとして読み込みます．右クリックで水銀灯のデータとしても"
                         "読み込めます．1列目の単位と校正は「実測とフィット」「校正」タブの設定を使います．")
        help_.setWordWrap(True)
        self.preview_clear = W.QPushButton("プレビューを消す")
        self.preview_clear.setEnabled(False)

        panel = W.QWidget()
        v = W.QVBoxLayout(panel)
        h = W.QHBoxLayout()
        h.addWidget(self.dir_btn, 1)
        h.addWidget(self.dir_up)
        v.addLayout(h)
        v.addWidget(self.dir_edit)
        v.addWidget(self.file_filter)
        v.addWidget(t, 1)
        v.addWidget(self.file_info)
        v.addWidget(self.preview_clear)
        v.addWidget(help_)

        self.file_timer = self._timer(300, self.refresh_files)
        self.dir_watch = QtCore.QFileSystemWatcher(self)
        self.dir_watch.directoryChanged.connect(lambda *_: self.file_timer.start())
        self.dir_btn.clicked.connect(self.choose_folder)
        self.dir_up.clicked.connect(self.folder_up)
        self.dir_edit.returnPressed.connect(lambda: self.set_folder(self.dir_edit.text()))
        self.file_filter.textChanged.connect(lambda *_: self.file_timer.start())
        t.currentCellChanged.connect(self.on_file_current)
        t.cellActivated.connect(self.on_file_activated)
        t.cellDoubleClicked.connect(self.on_file_activated)
        t.customContextMenuRequested.connect(self.file_menu)
        self.preview_clear.clicked.connect(self.clear_preview)
        self.meas_path = None
        saved = self.settings.value("browse_dir")
        if saved and pathlib.Path(str(saved)).is_dir():
            self.set_folder(str(saved), remember=False)
        return panel

    def choose_folder(self, *_):
        p = QtWidgets.QFileDialog.getExistingDirectory(self, "スペクトルのフォルダ",
                                                       str(self.folder or ""))
        if p:
            self.set_folder(p)

    def folder_up(self, *_):
        if self.folder is not None and self.folder.parent != self.folder:
            self.set_folder(str(self.folder.parent))

    def set_folder(self, path, remember=True):
        d = pathlib.Path(str(path).strip().strip('"')).expanduser()
        if not d.is_dir():
            self.error("フォルダ", f"フォルダが見つかりません：{path}")
            return False
        self.folder = d.resolve()
        self.dir_edit.setText(str(self.folder))
        if self.dir_watch.directories():
            self.dir_watch.removePaths(self.dir_watch.directories())
        self.dir_watch.addPath(str(self.folder))
        if remember:
            self.settings.setValue("browse_dir", str(self.folder))
        self.refresh_files()
        return True

    def refresh_files(self):
        if self.folder is None:
            return
        t = self.file_table
        words = self.file_filter.text().split()
        try:
            dirs, files = list_folder(self.folder, words)
        except OSError as exc:
            self.file_info.setText(f"フォルダを読めません：{exc}")
            return
        current = self.preview[0] if self.preview else None
        style = self.style()
        icon_dir = style.standardIcon(QtWidgets.QStyle.StandardPixmap.SP_DirIcon)
        icon_file = style.standardIcon(QtWidgets.QStyle.StandardPixmap.SP_FileIcon)
        with QtCore.QSignalBlocker(t):
            t.setSortingEnabled(False)
            t.setRowCount(len(dirs) + len(files))
            for i, q in enumerate(dirs + files):
                folder = i < len(dirs)
                try:
                    st = q.stat()
                except OSError:
                    st = None
                name = SortItem(q.name, q.name.lower(), folder)
                name.setIcon(icon_dir if folder else icon_file)
                name.setData(QtCore.Qt.ItemDataRole.UserRole, str(q))
                name.setToolTip(str(q))
                mtime = st.st_mtime if st else 0.0
                date = SortItem("" if folder or not st else time.strftime(
                    "%Y-%m-%d %H:%M", time.localtime(mtime)), mtime, folder)
                size = st.st_size if st and not folder else 0
                kb = SortItem("" if folder else f"{size / 1024:,.0f}", size, folder)
                kb.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignRight
                                    | QtCore.Qt.AlignmentFlag.AlignVCenter)
                for j, item in enumerate((name, date, kb)):
                    t.setItem(i, j, item)
            t.setSortingEnabled(True)
            for i in range(t.rowCount()):
                if t.item(i, 0).data(QtCore.Qt.ItemDataRole.UserRole) == current:
                    t.setCurrentCell(i, 0)
        self.mark_loaded()
        n = len(files)
        self.file_info.setText(f"{n} 個のファイル" + (f"（絞り込み：{' '.join(words)}）" if words else "")
                               if n or dirs else "スペクトルのファイル（.csv .txt .dat .asc .tsv）がありません")

    def mark_loaded(self):
        """Bold: the file loaded as the measured spectrum."""
        t = getattr(self, "file_table", None)
        if t is None:
            return
        with QtCore.QSignalBlocker(t):
            for i in range(t.rowCount()):
                item = t.item(i, 0)
                f = item.font()
                f.setBold(self.meas_path is not None and str(pathlib.Path(
                    item.data(QtCore.Qt.ItemDataRole.UserRole)).resolve()) == self.meas_path)
                item.setFont(f)

    def _file_at(self, row):
        """(path, is folder) of a table row, or None."""
        item = self.file_table.item(row, 0) if row >= 0 else None
        if item is None:
            return None
        return pathlib.Path(item.data(QtCore.Qt.ItemDataRole.UserRole)), item.folder

    def on_file_current(self, row, *_):
        q = self._file_at(row)
        if q and not q[1]:
            self.preview_file(q[0])

    def on_file_activated(self, row, *_):
        q = self._file_at(row)
        if q is None:
            return
        if q[1]:
            self.set_folder(str(q[0]))
        else:
            self.load_measured(str(q[0]))
            if self.measured is not None:
                self.statusBar().showMessage(f"実測スペクトルとして読み込みました：{q[0].name}")

    def file_menu(self, pos):
        q = self._file_at(self.file_table.rowAt(pos.y()))
        if q is None:
            return
        menu = QtWidgets.QMenu(self)
        if q[1]:
            menu.addAction("開く", lambda: self.set_folder(str(q[0])))
        else:
            menu.addAction("実測スペクトルとして読み込む", lambda: self.on_file_activated(
                self.file_table.rowAt(pos.y())))
            menu.addAction("水銀灯のデータとして読み込む", lambda: self.load_lamp(str(q[0])))
        menu.addSeparator()
        menu.addAction("エクスプローラーで表示", lambda: QtGui.QDesktopServices.openUrl(
            QtCore.QUrl.fromLocalFile(str(q[0] if q[1] else q[0].parent))))
        menu.exec(self.file_table.viewport().mapToGlobal(pos))

    def preview_file(self, path):
        path = pathlib.Path(path)
        try:
            self.preview = (str(path), read_spectrum(path))
        except (OSError, ValueError) as exc:
            self.preview = None
            self.draw_preview()
            self.file_info.setText(f"{path.name}：読めません（{exc}）")
            return
        self.preview_clear.setEnabled(True)
        self.draw_preview()

    def clear_preview(self, *_):
        self.preview = None
        self.preview_clear.setEnabled(False)
        self.draw_preview()
        self.file_table.clearSelection()

    def draw_preview(self):
        try:
            self._draw_preview()
        finally:
            self.apply_visibility()

    def _draw_preview(self):
        """The previewed file: dashed, scaled to 0..1 within the plotted range."""
        self.legend.removeItem(self.c_prev)
        self.c_prev.setData([], [])
        if self.preview is None:
            return
        path, data = self.preview
        name = pathlib.Path(path).name
        try:
            x, y = self.measured_on_axis(data)
        except ValueError as exc:
            self.file_info.setText(f"{name}：{exc}")
            return
        if len(x) == 0:
            self.file_info.setText(f"{name}：正の横軸の値がありません（1列目の単位を確かめてください）")
            return
        unit = AXIS_LABEL[self.axis].split("(")[-1].rstrip(")")
        text = f"{name}：{len(x):,} 点，{x.min():.2f}～{x.max():.2f} {unit}"
        m = (x >= self.x[0]) & (x <= self.x[-1]) if len(self.x) else np.ones(len(x), bool)
        if m.sum() < 3:
            self.file_info.setText(text + "（表示している範囲の外です）")
            return
        x, y = x[m], y[m]
        base = data_floor(y)
        top = float(y.max()) - base or 1.0
        self.c_prev.setData(x, (y - base) / top)
        self.legend.addItem(self.c_prev, "プレビュー")
        self.file_info.setText(text)

    # ------------------------------------------------------------ work state (session)
    def session_state(self, base) -> dict:
        """Everything needed to continue the work; paths absolute and relative to base."""
        # Resolve base too: on macOS /var -> /private/var, so an unresolved base
        # makes os.path.relpath invent ../../../../private/... relatives.
        base = str(pathlib.Path(base).resolve())
        def ref(path):
            if not path:
                return None
            path = str(pathlib.Path(path).resolve())
            try:
                rel = os.path.relpath(path, base)
            except ValueError:                  # another drive
                rel = None
            return dict(path=path, relative=rel)
        key = self.system.currentData()
        lamp = None
        if self.lamp is not None and getattr(self, "lamp_path", None):
            lamp = dict(file=ref(self.lamp_path), use=self.lamp.used)
        return {
            "diatomspec_session": 1, "version": __version__,
            # a card of the user goes along: it may be changed, or missing on another PC
            "calc": dict(system=key or None,
                         cfg=self.cfg if cards.is_user(key) else None if key else self.file_cfg,
                         atom_intensity=self.atom_int.currentData(),
                         label=self.system.currentText(), v_upper=self.vu.text(),
                         v_lower=self.vl.text(), Jmax=self.jmax.value(),
                         T_rot=self.trot.value(), T_vib=self.tvib.value(),
                         use_population=self.use_pop.isChecked(), axis=self.axis,
                         range=[self.lo.value(), self.hi.value()],
                         profile=self.profile.currentData(), fwhm=self.fwhm.value(),
                         fwhm_lorentz=self.fwhm_l.value()),
            "measured": dict(file=ref(self.meas_path), unit=self.meas_axis.currentData(),
                             shift=self.shift.value(), saturation=self.sat_mode.currentData(),
                             saturation_level=self.sat_level.value(),
                             streak=self.streak_win.settings() if self.streak is not None
                             else None),
            "fit": dict(parts=[dict(p, label=self.part_list.item(i).text())
                               for i, p in enumerate(self.parts)],
                        vib=self.fit_vib.currentData(), share_T_rot=self.fit_share.isChecked(),
                        fit_fwhm=self.fit_fwhm.isChecked(), fit_shift=self.fit_shift.isChecked(),
                        baseline=self.fit_base.currentData(), exclude=self.fit_excl.text(),
                        fitted=self.fit_result is not None),
            "calibration": dict(data=self.cal.to_dict(), use_axis=self.cal_x_on.isChecked(),
                                use_sensitivity=self.cal_s_on.isChecked(),
                                axis_from=self.cal_from.currentData(),
                                axis_degree=self.cal_deg.currentData(),
                                sensitivity_degree=self.cal_sdeg.currentData(),
                                sensitivity_select=self.cal_ssel.currentData(),
                                exclude_bands=self.cal_excl.text(), lamp=lamp),
            "files": dict(folder=ref(self.folder), filter=self.file_filter.text()),
        }

    def save_session(self, *_):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "作業状態を保存", str((self.folder or pathlib.Path.cwd()) / "diatomspec_session.json"),
            "diatomspec の作業状態 (*.json)")
        if p:
            self.write_session(p)

    def write_session(self, path):
        path = pathlib.Path(path)
        d = self.session_state(path.resolve().parent)
        try:
            path.write_text(json.dumps(d, ensure_ascii=False, indent=1,
                                       default=lambda o: o.tolist() if hasattr(o, "tolist")
                                       else str(o)), encoding="utf-8")
        except OSError as exc:
            self.error("作業状態を保存", str(exc))
            return False
        self.statusBar().showMessage(f"作業状態を保存しました：{path}")
        return True

    def open_session(self, *_):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "作業状態を開く", str(self.folder or ""), "diatomspec の作業状態 (*.json)")
        if p:
            self.read_session(p)

    def read_session(self, path) -> bool:
        path = pathlib.Path(path)
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(d, dict) or "diatomspec_session" not in d:
                raise ValueError("diatomspec の作業状態のファイルではありません")
        except (OSError, ValueError) as exc:
            self.error("作業状態を開く", str(exc))
            return False
        base, missing = path.resolve().parent, []

        def find(r, what):
            """Existing file or folder of a stored reference (relative path first)."""
            if not r:
                return None
            for q in ([base / r["relative"]] if r.get("relative") else []) + [pathlib.Path(r["path"])]:
                if q.exists():
                    return q
            missing.append(f"{what}：{r['path']}")
            return None
        try:
            self._apply_session(d, find)
        except (KeyError, TypeError, ValueError) as exc:
            self.error("作業状態を開く", f"一部を復元できませんでした：{type(exc).__name__}: {exc}")
            return False
        if missing:
            self.error("作業状態を開く", "見つからないファイルがあり，その部分は復元していません．\n"
                       + "\n".join(missing))
        self.statusBar().showMessage(f"作業状態を開きました：{path}")
        return True

    def _apply_session(self, d, find):
        c = d.get("calc", {})
        # ---- calculation
        key, same = c.get("system"), True
        if cards.is_user(key) and c.get("cfg"):    # the same card here, or the saved one
            try:
                same = systems.load_system(key) == c["cfg"]
            except (KeyError, ValueError, OSError):
                same = False
        if key and same and self.open_system(key):
            pass
        elif c.get("cfg"):
            self.file_cfg = c["cfg"]
            if self.system.itemData(0):
                self.system.insertItem(0, c.get("label", "入力ファイル"), "")
            self.system.setItemText(0, c.get("label", "入力ファイル"))
            self.system.setCurrentIndex(0)
            self.set_config(self.file_cfg)
        widgets = (self.axis_box, self.profile, self.use_pop, self.lo, self.hi, self.vu,
                   self.vl, self.jmax, self.trot, self.tvib, self.fwhm, self.fwhm_l)
        blockers = [QtCore.QSignalBlocker(w) for w in widgets]
        if "atom" in self.cfg and self.atom_int.findData(c.get("atom_intensity")) >= 0:
            with QtCore.QSignalBlocker(self.atom_int):
                self.atom_int.setCurrentIndex(self.atom_int.findData(c["atom_intensity"]))
            self.trot.setEnabled(self.atom_int.currentData() == "boltzmann")
        self.vu.setText(c.get("v_upper", self.vu.text()))
        self.vl.setText(c.get("v_lower", self.vl.text()))
        self.jmax.setValue(int(c.get("Jmax", self.jmax.value())))
        self.trot.set(c.get("T_rot", self.trot.value()))
        self.tvib.set(c.get("T_vib", self.tvib.value()))
        self.use_pop.setChecked(bool(c.get("use_population", self.use_pop.isChecked())))
        if self.axis_box.findData(c.get("axis")) >= 0:
            self.axis = c["axis"]
            self.axis_box.setCurrentIndex(self.axis_box.findData(self.axis))
        if self.profile.findData(c.get("profile")) >= 0:
            self.profile.setCurrentIndex(self.profile.findData(c["profile"]))
        if c.get("range"):
            self.lo.setValue(c["range"][0])
            self.hi.setValue(c["range"][1])
            self.auto_range = False
        self.fwhm.set(c.get("fwhm", self.fwhm.value()))
        self.fwhm_l.set(c.get("fwhm_lorentz", self.fwhm_l.value()))
        for b in blockers:
            b.unblock()
        self.on_profile()
        self.on_population()
        self.compute()
        # ---- measured spectrum
        m = d.get("measured", {})
        with QtCore.QSignalBlocker(self.sat_mode), QtCore.QSignalBlocker(self.sat_level):
            if self.meas_axis.findData(m.get("unit")) >= 0:
                self.meas_axis.setCurrentIndex(self.meas_axis.findData(m["unit"]))
            self.shift.setValue(float(m.get("shift", 0.0)))
            if self.sat_mode.findData(m.get("saturation")) >= 0:
                self.sat_mode.setCurrentIndex(self.sat_mode.findData(m["saturation"]))
            self.sat_level.setValue(float(m.get("saturation_level", self.sat_level.value())))
        f = find(m.get("file"), "実測スペクトル")
        if f:
            self.load_measured(str(f), m.get("streak"), fit_range=False)   # keep the saved range
        else:
            self.clear_measured()
        # ---- calibration
        k = d.get("calibration", {})
        if k.get("data"):
            self.cal = calibrate.Calibration.from_dict(k["data"])
        for w, key in ((self.cal_from, "axis_from"), (self.cal_deg, "axis_degree"),
                       (self.cal_sdeg, "sensitivity_degree"),
                       (self.cal_ssel, "sensitivity_select")):
            if key in k and w.findData(k[key]) >= 0:
                w.setCurrentIndex(w.findData(k[key]))
        self.cal_excl.setText(k.get("exclude_bands", ""))
        for box, key, have in ((self.cal_x_on, "use_axis", self.cal.wavelength),
                               (self.cal_s_on, "use_sensitivity", self.cal.sensitivity)):
            with QtCore.QSignalBlocker(box):
                box.setEnabled(bool(have))
                box.setChecked(bool(have) and bool(k.get(key)))
        self.lamp = None
        self.lamp_pick.setEnabled(False)
        lamp = k.get("lamp")
        lf = find(lamp["file"], "水銀灯のデータ") if lamp else None
        if lf:
            try:
                self.lamp = calibrate.fit_lamp(*read_spectrum(lf))
                self.lamp_path = str(lf)
                if lamp.get("use"):
                    self.lamp.select(use=lamp["use"])
                self.lamp_pick.setEnabled(True)
            except (OSError, ValueError) as exc:
                self.lamp = None
                self.lamp_info.setText(f"水銀灯のデータを読めません：{exc}")
        if self.cal.sensitivity:
            self.on_sensitivity(self.cal.sensitivity)
            with QtCore.QSignalBlocker(self.cal_s_on):
                self.cal_s_on.setChecked(bool(k.get("use_sensitivity")))
        if self.cal.wavelength:
            self.on_axis_points(self.cal.wavelength)
            with QtCore.QSignalBlocker(self.cal_x_on):
                self.cal_x_on.setChecked(bool(k.get("use_axis")))
        if self.cal.fwhm:
            used = "，".join(f"{q:.3f}" for q in self.cal.lamp_lines)
            self.lamp_info.setText(f"半値全幅 {self.cal.fwhm:.3f} nm（作業状態の値）"
                                   + (f"\n使った水銀線（nm）：{used}" if used else ""))
        if self.lamp is not None:
            self.show_lamp_table()
        self.draw_cal_curves()
        # ---- fit
        q = d.get("fit", {})
        self.parts.clear()
        self.part_list.clear()
        for p in q.get("parts", []):
            p = dict(p)
            label = p.pop("label", p.get("name", ""))
            self._append_part(p, label)
        for w, key in ((self.fit_vib, "vib"), (self.fit_base, "baseline")):
            if key in q and w.findData(q[key]) >= 0:
                w.setCurrentIndex(w.findData(q[key]))
        for w, key in ((self.fit_share, "share_T_rot"), (self.fit_fwhm, "fit_fwhm"),
                       (self.fit_shift, "fit_shift")):
            if key in q:
                w.setChecked(bool(q[key]))
        self.fit_excl.setText(q.get("exclude", ""))
        self.fit_result = None
        self.on_calibration()
        # ---- files
        fo = d.get("files", {})
        self.file_filter.setText(fo.get("filter", ""))
        folder = find(fo.get("folder"), "フォルダ")
        if folder:
            self.set_folder(str(folder), remember=False)
        if q.get("fitted") and self.measured is not None and self.parts:
            self.run_fit()

    # ------------------------------------------------------------ files
    def open_measured(self, *_):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "実測スペクトル", str(self.folder or ""),
            "テキスト・CSV (*.csv *.txt *.dat *.asc *.tsv);;"
            "ストリークカメラ (*.dac *.txt);;すべて (*)")
        if p:
            self.load_measured(p)

    def load_measured(self, path, streak=None, fit_range=None):
        """streak: settings of the streak window to restore (time range, series).
        fit_range: set the computed range to the data (None: as the check box says)."""
        try:
            if is_streak_file(path):
                s = read_streak(path)
                t = (streak or {}).get("range") or (s.time[0], s.time[-1])
                self.measured = s.spectrum(*t)
            else:
                s, self.measured = None, read_spectrum(path)
        except (OSError, ValueError) as exc:
            self.error("実測スペクトルを読めません", str(exc))
            return
        self.meas_name = pathlib.Path(path).name
        self.meas_path = str(pathlib.Path(path).resolve())
        if self.preview is not None and same_file(self.preview[0], path):
            self.preview = None             # the loaded curve takes its place (drawn below)
            self.preview_clear.setEnabled(False)
            self.draw_preview()
        self.meas_info.setText(self.meas_name)
        self.streak, self.streak_key = s, None
        self.act_streak.setEnabled(s is not None)
        if s is None:
            self.streak_range = None
            self.streak_win.hide()
        else:
            self.streak_range = tuple(t)
            self.meas_info.setText(f"{self.meas_name}（{t[0]:g}～{t[1]:g} {s.time_unit} の平均）")
            self.streak_win.set_streak(s, self.streak_range, streak)
            self.show_streak()
            self.tabs.setCurrentWidget(self.streak_win.settings_tab)
        self.mark_loaded()
        self.meas_clear.setEnabled(True)
        self.fit_range_btn.setEnabled(True)
        self.fit_result = None
        self.sharp_btn.setChecked(False)
        self.ident.clear()
        self.update_saturation()
        if self.fit_range_auto.isChecked() if fit_range is None else fit_range:
            self.fit_range_to_measured()
        self.redraw()

    def clear_measured(self, *_):
        self.measured = self.fit_result = None
        self.meas_path = None
        self.fit_range_btn.setEnabled(False)
        if self.streak is not None:
            self.streak_win.stop_series()
            self.streak_win.hide()
        self.streak = self.streak_range = None
        self.act_streak.setEnabled(False)
        self.mark_loaded()
        self.update_saturation()
        self.sharp_btn.setChecked(False)
        self.meas_clear.setEnabled(False)
        self.ident.clear()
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

    def error(self, title, text):
        QtWidgets.QMessageBox.warning(self, title, text)

    def closeEvent(self, event):
        self.streak_win.stop_series()
        self.streak_win.close()
        self.transport.wait()
        for w in (self.fit_worker, self.cal_worker):
            if w is not None:
                self.hide()
                w.wait()
        if self.worker is not None:
            self.again = False
            self.hide()
            self.worker.wait()
        super().closeEvent(event)


def main(argv=None, splash=None):
    """Start the GUI.  splash: a start-up screen already shown (tools/gui_main.py shows
    one before the heavy modules load); otherwise one is shown here."""
    ap = argparse.ArgumentParser(description="diatomspec GUI")
    ap.add_argument("input", nargs="?", help="TOML input file, or a saved work state (.json)")
    ap.add_argument("--system", help="key of a system or of a card (default: N2_SPS)")
    ap.add_argument("--no-splash", action="store_true", help="起動画面を出さない")
    a = ap.parse_args(argv)
    # Frozen .app / .exe often start with a non-writable cwd (e.g. "/" on macOS).
    if getattr(sys, "frozen", False):
        try:
            if not os.access(os.getcwd(), os.W_OK):
                os.chdir(pathlib.Path.home())
        except OSError:
            os.chdir(pathlib.Path.home())
    # HiDPI / Retina: Qt 6 scales automatically; NSHighResolutionCapable is set
    # in the macOS .app Info.plist by tools/build_app.sh.
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    icon = data_dir() / "icon.png"
    if icon.exists():
        app.setWindowIcon(QtGui.QIcon(str(icon)))
    if splash is None and not a.no_splash:
        from .splash import show_splash
        splash = show_splash()
    if splash is not None:
        splash.status("画面を作っています…")
    session = a.input if a.input and a.input.lower().endswith(".json") else None
    win = MainWindow(a.system, None if session else a.input)
    win.show()
    if splash is not None:
        splash.finish(win)
    if session:
        win.read_session(session)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

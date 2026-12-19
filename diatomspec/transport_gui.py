"""「電子輸送」tab: electron transport and rate coefficients with BOLOS.

Settings (in a tab of the settings panel):
  断面積  several BOLSIG+ / LXCat files combined; every process listed with a check
          box; problems of the files and of the combination listed in Japanese
  ガス, 換算電界 E/N, 条件を変えて一括で計算 (mixture fraction or gas temperature)
  結果と履歴  every calculation is kept in a history; checked results are drawn on
          top of each other
Results (dock at the right): a tab with three plots (a quantity against E/N or against
the varied condition, rate coefficients or a ratio, EEDF) and a tab with the cross
sections of the processes selected in the table.
"""
from __future__ import annotations

import copy
import pathlib
import traceback

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

from . import transport
from .crosssections import CrossSectionSet, KIND_JA
from .streak_gui import _spin

Qt = QtCore.Qt
LEVEL_COLOUR = {"error": "#ff6b6b", "warning": "#ffb347", "info": None}
STYLES = [Qt.PenStyle.SolidLine, Qt.PenStyle.DashLine, Qt.PenStyle.DotLine,
          Qt.PenStyle.DashDotLine, Qt.PenStyle.DashDotDotLine]


def _log_ticks(lo, hi):
    """Ticks for a log axis from lo to hi (> 0): 1, 2, 5 times each decade, labelled
    plainly; only the decades when the range is wide."""
    if not (lo > 0 and hi > lo):
        return None
    d0, d1 = int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi)))
    steps = (1,) if d1 - d0 > 4 else (1, 2, 5)
    major, minor = [], []
    for d in range(d0, d1 + 1):
        for m in steps:
            v = m * 10.0 ** d
            if lo / 1.001 <= v <= hi * 1.001:
                text = f"{v:g}" if 1e-3 <= v < 1e5 else f"{m}e{d}"
                (major if m == 1 else minor).append((np.log10(v), text))
    return [major, minor]


def _set_log_x(plot, x, log):
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    plot.getAxis("bottom").setTicks(_log_ticks(x.min(), x.max()) if log and len(x) else None)


def _positive(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    return x[m], y[m]



# a colour per graph: the group of settings on the left and the graph on the right
# that belong together have a frame of the same colour
# muted tones, readable on the dark and the light theme
FRAME = {"q": "#7b93b3", "k": "#b59a6e", "f": "#869e86", "x": "#9a8bad", "ratio": "#ad8590"}


def tint_group(group, colour, key):
    """A frame and title of `colour` around a QGroupBox (only this box, not its children)."""
    group.setObjectName(f"tint_{key}")
    group.setStyleSheet(
        f"QGroupBox#tint_{key} {{ border: 1px solid {colour}; border-left: 3px solid {colour}; "
        f"border-radius: 6px; margin-top: 12px; padding-top: 6px; }}"
        f"QGroupBox#tint_{key}::title {{ subcontrol-origin: margin; left: 10px; "
        f"padding: 0 4px; color: {colour}; letter-spacing: 1px; }}")
    return group


def framed(widget, colour, title, key):
    """widget in a frame of `colour` with a small title on top."""
    W = QtWidgets
    box = W.QFrame()
    box.setObjectName(f"frame_{key}")
    box.setStyleSheet(f"QFrame#frame_{key} {{ border: 1px solid {colour}; "
                      f"border-left: 3px solid {colour}; border-radius: 6px; }}")
    v = W.QVBoxLayout(box)
    v.setContentsMargins(3, 2, 3, 3)
    v.setSpacing(1)
    lab = W.QLabel(title)
    lab.setStyleSheet(f"color: {colour}; border: none; padding-left: 4px; letter-spacing: 1px;")
    v.addWidget(lab)
    v.addWidget(widget, 1)
    box.title = lab
    return box


class TransportWorker(QtCore.QThread):
    progress = QtCore.Signal(int, int)
    finished_ok = QtCore.Signal(object)
    failed = QtCore.Signal(str, str)

    def __init__(self, cs, conditions, en, cells, parent=None):
        super().__init__(parent)
        self.args = (cs, conditions, en, cells)
        self.cancel = False

    def run(self):
        try:
            cs, conds, en, cells = self.args
            out = transport.solve_many(cs, conds, en, cells,
                                       progress=lambda i, n: self.progress.emit(i, n),
                                       cancelled=lambda: self.cancel)
            self.finished_ok.emit(out)
        except Exception as exc:
            self.failed.emit(str(exc) or type(exc).__name__, traceback.format_exc())


class TransportPanel(QtCore.QObject):
    TAB = "電子輸送"

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.cs = CrossSectionSet()
        self.history: list = []
        self.worker = None
        self.checked_labels: set | None = None      # processes ticked for the plot
        self._sized = False
        self._layout = None          # (saveState, streak docks shown) while the tab has the room
        v = self.main.settings.value("transport_focus", True)
        self.focus = str(v).lower() not in ("false", "0")
        self._build()

    # ------------------------------------------------------------ construction
    def _build(self):
        W = QtWidgets
        # ---- cross sections
        self.add_btn = W.QPushButton("ファイルを追加…")
        self.add_btn.setToolTip("BOLSIG+ / LXCat 形式の断面積ファイル．粒子ごとのファイルを"
                                "いくつ追加してもかまいません．")
        self.del_btn = W.QPushButton("選んだファイルを外す")
        self.files = W.QListWidget()
        self.files.setMaximumHeight(70)
        self.cs_info = W.QLabel("断面積は同梱していません．LXCat（www.lxcat.net）から，"
                                "そのデータベースの利用条件に従って入手してください．")
        self.cs_info.setWordWrap(True)
        self.procs_table = W.QTableWidget(0, 6)
        self.procs_table.setHorizontalHeaderLabels(["使う", "粒子", "種類", "過程", "しきい値 (eV)",
                                                    "ファイル"])
        self.procs_table.verticalHeader().hide()
        self.procs_table.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
        self.procs_table.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.procs_table.setMinimumHeight(280)

        self.procs_table.setToolTip("チェックを外した過程は計算に使いません．行を選ぶと（Ctrl・Shift で"
                                    "複数），右の「断面積」にその断面積を表示します．")
        self.all_on = W.QPushButton("すべて使う")
        self.xs_mode = W.QComboBox()
        for text, key in (("選んだ過程（表で行を選ぶ）", "selected"), ("粒子ごとに全部", "species"),
                          ("使う過程を全部", "enabled"), ("読み込んだ過程を全部", "all")):
            self.xs_mode.addItem(text, key)
        self.xs_mode.setToolTip("右の「断面積」タブに出す過程．多いときは種類（運動量・励起・電離・"
                                "付着）で色を分け，表で選んだ行を太く白い線で示します．")
        self.xs_species = W.QComboBox()
        self.xs_species.setToolTip("「粒子ごとに全部」で出す粒子")
        self.issues = W.QListWidget()
        self.issues.setWordWrap(True)
        self.issues.setMaximumHeight(130)
        self.issues.setToolTip("ファイルの形式と組み合わせの確認．［誤り］があると計算できません．")
        g0 = W.QGroupBox("断面積")
        f = W.QFormLayout(g0)
        h = W.QHBoxLayout()
        h.addWidget(self.add_btn, 1)
        h.addWidget(self.del_btn)
        f.addRow(h)
        f.addRow(self.files)
        f.addRow(self.cs_info)
        f.addRow(W.QLabel("過程（チェックを外すと使いません）"))
        f.addRow(self.procs_table)
        f.addRow(self.all_on)
        h = W.QHBoxLayout()
        h.addWidget(self.xs_mode, 1)
        h.addWidget(self.xs_species)
        f.addRow("断面積のグラフ", h)
        f.addRow(W.QLabel("確認"))
        f.addRow(self.issues)

        # ---- gas
        self.mix = W.QTableWidget(0, 2)
        self.mix.setHorizontalHeaderLabels(["粒子", "混合比"])
        self.mix.verticalHeader().hide()
        self.mix.horizontalHeader().setStretchLastSection(True)
        self.mix.setMinimumHeight(60)
        self.temp = _spin(1, 1, 1e5, 10, " K")
        self.temp.setValue(300)
        g1 = W.QGroupBox("ガス")
        f = W.QFormLayout(g1)
        f.addRow(self.mix)
        note = W.QLabel("混合比は合計が 1 になるように割り直します．0 の粒子は使いません．")
        note.setWordWrap(True)
        f.addRow(note)
        f.addRow("ガス温度", self.temp)

        # ---- E/N
        self.en_lo, self.en_hi = _spin(3, 0.001, 1e6, 1, " Td"), _spin(3, 0.001, 1e6, 10, " Td")
        self.en_lo.setValue(1)
        self.en_hi.setValue(1000)
        self.en_n = W.QSpinBox()
        self.en_n.setRange(1, 500)
        self.en_n.setValue(30)
        self.en_log = W.QCheckBox("対数の間隔")
        self.en_log.setChecked(True)
        self.cells = W.QSpinBox()
        self.cells.setRange(50, 5000)
        self.cells.setSingleStep(50)
        self.cells.setValue(400)
        self.cells.setToolTip("エネルギー格子の数．増やすと精度が上がり，時間が延びます．")
        h = W.QHBoxLayout()
        h.addWidget(self.en_lo, 1)
        h.addWidget(W.QLabel("～"))
        h.addWidget(self.en_hi, 1)
        g2 = W.QGroupBox("換算電界 E/N")
        f = W.QFormLayout(g2)
        f.addRow("範囲", h)
        f.addRow("点の数", self.en_n)
        f.addRow(self.en_log)
        f.addRow("エネルギー格子", self.cells)

        # ---- sweep
        self.sw_what = W.QComboBox()
        for text, key in (("変えない（E/N だけ）", None), ("混合比", "fraction"),
                          ("ガス温度", "temperature")):
            self.sw_what.addItem(text, key)
        self.sw_species = W.QComboBox()
        self.sw_lo, self.sw_hi = _spin(3, 0, 1e5, 1), _spin(3, 0, 1e5, 1)
        self.sw_n = W.QSpinBox()
        self.sw_n.setRange(2, 100)
        self.sw_n.setValue(5)
        self.sw_note = W.QLabel()
        self.sw_note.setWordWrap(True)
        h = W.QHBoxLayout()
        h.addWidget(self.sw_lo, 1)
        h.addWidget(W.QLabel("～"))
        h.addWidget(self.sw_hi, 1)
        g_sw = W.QGroupBox("条件を変えて一括で計算")
        f = W.QFormLayout(g_sw)
        f.addRow("変えるもの", self.sw_what)
        f.addRow("粒子", self.sw_species)
        f.addRow("範囲", h)
        f.addRow("通り", self.sw_n)
        f.addRow(self.sw_note)

        self.run_btn = W.QPushButton("計算")
        self.stop_btn = W.QPushButton("中止")
        self.stop_btn.setEnabled(False)
        self.bar = W.QProgressBar()
        self.bar.hide()
        run_box = W.QWidget()
        v = W.QVBoxLayout(run_box)
        v.setContentsMargins(0, 0, 0, 0)
        hb = W.QHBoxLayout()
        hb.addWidget(self.run_btn, 1)
        hb.addWidget(self.stop_btn)
        v.addLayout(hb)
        v.addWidget(self.bar)

        # ---- results and history
        self.hist = W.QListWidget()
        self.hist.setMinimumHeight(110)
        self.hist.setToolTip("計算の履歴．チェックした結果をグラフに重ねます．選んだ結果が，"
                             "過程の一覧と CSV の保存の対象です．ダブルクリックで名前を変えられます．")
        self.hist_del = W.QPushButton("外す")
        self.hist_clear = W.QPushButton("すべて外す")
        self.hist_save = W.QPushButton("履歴を保存…")
        self.hist_load = W.QPushButton("履歴を読み込む…")
        self.quantity = W.QComboBox()
        self.xaxis = W.QComboBox()
        self.xaxis.addItem("E/N", "en")
        self.xaxis.addItem("変えた条件（E/N を固定）", "param")
        self.x_en = _spin(3, 0.001, 1e6, 10, " Td")
        self.x_en.setValue(100)
        self.x_en.setToolTip("横軸を「変えた条件」にしたときの E/N（計算した点の間は対数で補間）．"
                             "履歴のまとめの CSV でもこの E/N の値を書きます．")
        self.procs = W.QListWidget()
        self.procs.setMinimumHeight(150)
        self.procs.setToolTip("チェックした過程の速度係数をグラフに出します．")
        self.ratio_on = W.QCheckBox("2つの過程の比を表示")
        self.ratio_a, self.ratio_b = W.QComboBox(), W.QComboBox()
        for c in (self.ratio_a, self.ratio_b):
            c.setMinimumContentsLength(12)
            c.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.eedf_en = W.QListWidget()
        self.eedf_en.setMaximumHeight(120)
        self.eedf_en.setToolTip("チェックした E/N の分布を重ねて描きます．履歴で複数の結果に"
                                "チェックしているときは，色が結果，線の種類が E/N です．")
        self.eedf_even = W.QPushButton("均等に5つ")
        self.eedf_none = W.QPushButton("1つだけ")
        self.eedf_none.setToolTip("選んでいる行（なければ真ん中）だけにします")
        self.eedf_checked: list[float] = []       # E/N (Td) ticked, kept between results
        self.dist_kind = W.QComboBox()
        self.dist_kind.addItem("EEDF  f(ε)（eV⁻¹）", "eedf")
        self.dist_kind.addItem("EEPF  F(ε) = f/√ε（eV⁻³ᐟ²）", "eepf")
        self.dist_log = W.QCheckBox("縦軸を対数に")
        self.dist_log.setChecked(True)
        self.dist_log.setToolTip("外すと線形の縦軸です（論文によくある EEDF の図の形）．横軸は，"
                                 "分布が最大値の 1/1000 になるところまでにします．")
        self.dist_kind.setToolTip("EEDF f(ε) は ∫f dε = 1 に規格化した分布です．EEPF F(ε) = f(ε)/√ε "
                                  "は，縦軸を対数にすると Maxwell 分布が直線になり，傾きが電子温度を表します．")
        self.crit = W.QLabel()
        self.crit.setWordWrap(True)
        self.notes = W.QLabel()
        self.notes.setWordWrap(True)
        self.save_btn = W.QPushButton("CSV に保存（選ぶ）")
        self.save_btn.setToolTip("欲しい量を選んで，その量だけの CSV を保存します．")
        self.save_menu = W.QMenu(self.save_btn)
        self.save_btn.setMenu(self.save_menu)
        self.save_all = W.QPushButton("量ごとの CSV をフォルダにまとめて保存…")
        self.save_all.setToolTip("選んだ結果の，輸送係数ごと，速度係数（全過程），EEDF と EEPF（全 E/N）を，"
                                 "それぞれ別のファイルにして1つのフォルダに保存します（EEPF も）．")
        for b in (self.save_btn, self.save_all, self.hist_save):
            b.setEnabled(False)
        g3 = W.QGroupBox("結果と履歴")
        f = W.QFormLayout(g3)
        f.addRow(self.hist)
        h = W.QHBoxLayout()
        for b in (self.hist_del, self.hist_clear):
            h.addWidget(b)
        f.addRow(h)
        h = W.QHBoxLayout()
        for b in (self.hist_save, self.hist_load):
            h.addWidget(b)
        f.addRow(h)
        f.addRow(self.notes)
        f.addRow(self.save_btn)
        f.addRow(self.save_all)
        gq = tint_group(W.QGroupBox("輸送係数（右の上のグラフ）"), FRAME["q"], "q")
        f = W.QFormLayout(gq)
        f.addRow(self.crit)
        f.addRow("量", self.quantity)
        f.addRow("横軸", self.xaxis)
        f.addRow("固定する E/N", self.x_en)
        gk = tint_group(W.QGroupBox("速度係数（右の中のグラフ）"), FRAME["k"], "k")
        f = W.QFormLayout(gk)
        f.addRow(self.procs)
        f.addRow(self.ratio_on)
        f.addRow("分子", self.ratio_a)
        f.addRow("分母", self.ratio_b)
        gf = tint_group(W.QGroupBox("電子エネルギー分布（右の下のグラフ）"), FRAME["f"], "f")
        f = W.QFormLayout(gf)
        h = W.QHBoxLayout()
        h.addWidget(self.dist_kind, 1)
        h.addWidget(self.dist_log)
        f.addRow("分布", h)
        f.addRow("E/N", self.eedf_en)
        h = W.QHBoxLayout()
        h.addWidget(self.eedf_even)
        h.addWidget(self.eedf_none)
        f.addRow(h)
        tint_group(g0, FRAME["x"], "x")
        g0.setTitle("断面積（右の「断面積」タブ）")

        panel = W.QWidget()
        v = W.QVBoxLayout(panel)
        for g in (g0, g1, g2, g_sw, run_box, g3, gq, gk, gf):
            v.addWidget(g)
        self.panel_layout = v          # other panels add their groups after g3
        v.addStretch(1)
        lic = W.QLabel("計算には BOLOS（Py3bolos，GNU LGPL v2）を使っています．"
                       "2項近似で，電離と付着による電子数の時間的な増減を含みます"
                       "（BOLSIG+ の時間成長モデルに相当）．")
        lic.setWordWrap(True)
        v.addWidget(lic)
        area = W.QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setWidget(panel)
        for kind in (W.QComboBox, W.QAbstractSpinBox):
            for w in panel.findChildren(kind):
                w.installEventFilter(self.main.wheel_guard)
        self.settings_tab = area

        # ---- plots
        pg.setConfigOptions(antialias=True)
        self.q_plot, self.k_plot, self.f_plot = pg.PlotWidget(), pg.PlotWidget(), pg.PlotWidget()
        self.x_plot = pg.PlotWidget()
        for p in (self.q_plot, self.k_plot):
            p.setLabel("bottom", "E/N (Td)")
        self.f_plot.setLabel("bottom", "電子エネルギー (eV)")
        self.f_plot.setLabel("left", transport.DIST_KINDS["eedf"][1])
        self.x_plot.setLabel("bottom", "電子エネルギー (eV)")
        self.x_plot.setLabel("left", "断面積 (m²)")
        self.legends = {}
        for p in (self.q_plot, self.k_plot, self.f_plot, self.x_plot):
            p.showGrid(x=True, y=True, alpha=0.15)
            for side in ("left", "bottom"):
                p.getAxis(side).enableAutoSIPrefix(False)
            self.legends[p] = p.addLegend(offset=(10, 10))
        split = W.QSplitter(Qt.Orientation.Vertical)
        self.frames = {}
        for key, p, title in (("q", self.q_plot, "輸送係数"), ("k", self.k_plot, "速度係数"),
                              ("f", self.f_plot, "電子エネルギー分布")):
            self.frames[key] = framed(p, FRAME[key], title, key)
            split.addWidget(self.frames[key])
        self.frames["x"] = framed(self.x_plot, FRAME["x"], "断面積", "x")
        self.view_tabs = W.QTabWidget()
        self.view_tabs.addTab(split, "結果")
        self.view_tabs.addTab(self.frames["x"], "断面積")
        self.view_tabs.tabBar().setTabTextColor(1, QtGui.QColor(FRAME["x"]))
        self.dock = W.QDockWidget("電子輸送の結果", self.main)
        self.dock.setObjectName("transport_results")
        self.dock.setWidget(self.view_tabs)
        D = W.QDockWidget.DockWidgetFeature
        self.dock.setFeatures(D.DockWidgetMovable | D.DockWidgetClosable)
        self.main.docks.install(self.dock)
        self.main.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock)
        self.dock.hide()

        # ---- signals
        self.add_btn.clicked.connect(self.open_files)
        self.del_btn.clicked.connect(self.remove_file)
        self.procs_table.itemChanged.connect(self.on_process_check)
        self.procs_table.itemSelectionChanged.connect(self.draw_cross_sections)
        self.all_on.clicked.connect(self.enable_all)
        self.xs_mode.currentIndexChanged.connect(self.on_xs_mode)
        self.xs_species.currentIndexChanged.connect(lambda *_: self.draw_cross_sections())
        self.sw_what.currentIndexChanged.connect(self.on_sweep_kind)
        self.sw_species.currentIndexChanged.connect(self.update_sweep_note)
        for s in (self.sw_lo, self.sw_hi, self.sw_n, self.en_n):
            s.valueChanged.connect(self.update_sweep_note)
        self.run_btn.clicked.connect(self.run)
        self.stop_btn.clicked.connect(self.stop)
        self.hist.currentRowChanged.connect(self.on_current)
        self.hist.itemChanged.connect(self.on_hist_item)
        self.hist_del.clicked.connect(self.remove_result)
        self.hist_clear.clicked.connect(self.clear_history)
        self.hist_save.clicked.connect(self.save_history)
        self.hist_load.clicked.connect(self.load_history)
        self.quantity.currentIndexChanged.connect(self.draw_quantity)
        self.xaxis.currentIndexChanged.connect(self.on_xaxis)
        self.x_en.valueChanged.connect(self.draw_quantity)
        self.procs.itemChanged.connect(self.on_proc_item)
        self.ratio_on.toggled.connect(lambda *_: self.draw_rates())
        self.ratio_a.currentIndexChanged.connect(lambda *_: self.draw_rates())
        self.ratio_b.currentIndexChanged.connect(lambda *_: self.draw_rates())
        self.eedf_en.itemChanged.connect(self.on_eedf_item)
        self.eedf_even.clicked.connect(lambda *_: self.check_eedf("even"))
        self.eedf_none.clicked.connect(lambda *_: self.check_eedf("one"))
        self.dist_kind.currentIndexChanged.connect(self.draw_eedf)
        self.dist_log.toggled.connect(self.draw_eedf)
        self.save_all.clicked.connect(self.save_folder)
        from .ratio_gui import RatioPanel
        self.ratio = RatioPanel(self)
        self.on_sweep_kind()
        self.on_xs_mode()
        self.on_xaxis()
        self.apply_theme()

    def attach(self):
        """Add the tab to the settings panel, follow tab changes, and add the switch of
        the layout to the 表示 menu."""
        self.main.tabs.addTab(self.settings_tab, self.TAB)
        self.main.tabs.currentChanged.connect(self.on_tab)
        menu = next((a.menu() for a in self.main.menuBar().actions()
                     if a.menu() is not None and a.text().startswith("表示")), None)
        if menu is not None:
            self.act_focus = menu.addAction("電子輸送タブでは結果のグラフを広げる")
            self.act_focus.setCheckable(True)
            self.act_focus.setChecked(self.focus)
            self.act_focus.setToolTip("「電子輸送」タブを選んでいる間は，真ん中のスペクトル画面と"
                                      "ストリーク像を隠して，電子輸送の結果を広げます．")
            self.act_focus.toggled.connect(lambda on: self.set_focus(on))

    def apply_theme(self):
        c = getattr(self.main, "colors", None)
        if c is None:
            return
        for p in (self.q_plot, self.k_plot, self.f_plot, self.x_plot):
            p.setBackground(c["back"])
            for side in ("left", "bottom"):
                p.getAxis(side).setPen(c["faint"])
                p.getAxis(side).setTextPen(c["fore"])
            self.legends[p].setLabelTextColor(c["fore"])
        self.refresh_issues()
        self.redraw()
        self.draw_cross_sections(switch=False)
        if getattr(self, "ratio", None) is not None:
            self.ratio.apply_theme()

    def _colour(self, i):
        c = self.main.colors
        seq = [c["sim"], c["meas"]] + list(c["parts"])
        return seq[i % len(seq)]

    # ------------------------------------------------------------ dock
    def on_tab(self, i):
        if self.main.tabs.widget(i) is self.settings_tab:
            if self.focus:
                self.enter_focus()
            else:
                self.show_dock()
        else:
            self.leave_focus()

    # The 電子輸送 tab does not use the spectrum in the middle: while it is chosen, the
    # spectrum (and the streak docks) are hidden and the results take the room; on
    # leaving the tab the earlier arrangement comes back.
    def set_focus(self, on, remember=True):
        self.focus = bool(on)
        if remember:
            self.main.settings.setValue("transport_focus", self.focus)
        here = self.main.tabs.currentWidget() is self.settings_tab
        if self.focus and here:
            self.enter_focus()
        elif not self.focus:
            self.leave_focus()
            if here:
                self.show_dock()

    @property
    def focused(self) -> bool:
        return self._layout is not None

    def _streak_docks(self):
        sw = getattr(self.main, "streak_win", None)
        return [d for d in (getattr(sw, "image_dock", None), getattr(sw, "side_dock", None))
                if d is not None]

    def enter_focus(self):
        if self._layout is not None:
            return
        m = self.main
        shown = [d for d in self._streak_docks() if d.isVisible()]
        self._layout = (m.saveState(), shown)
        self._left = [(d, d.width()) for d in m.findChildren(QtWidgets.QDockWidget)
                      if d.isVisible() and not d.isFloating() and d is not self.dock
                      and m.dockWidgetArea(d) == Qt.DockWidgetArea.LeftDockWidgetArea]
        for d in shown:
            d.hide()
        m.centralWidget().hide()
        if self.dock.isFloating():
            self.dock.setFloating(False)
        self.dock.show()
        self.dock.raise_()
        self._sized = True
        QtCore.QTimer.singleShot(0, self._fill)

    def _fill(self):
        """The results take all the width the settings panel leaves."""
        if self._layout is None:
            return
        m = self.main
        docks = [d for d, _ in self._left] + [self.dock]
        widths = [w for _, w in self._left]
        widths.append(max(380, m.width() - sum(widths)))
        m.resizeDocks(docks, widths, Qt.Orientation.Horizontal)

    def leave_focus(self):
        if self._layout is None:
            return
        state, shown = self._layout
        self._layout = None
        m = self.main
        m.centralWidget().show()
        m.restoreState(state)
        for d in shown:
            d.show()

    def show_dock(self):
        sd = getattr(getattr(self.main, "streak_win", None), "side_dock", None)
        if sd is not None and sd.isVisible() and not sd.isFloating():
            self.main.tabifyDockWidget(sd, self.dock)
        self.dock.show()
        self.dock.raise_()
        if not self._sized:
            self._sized = True
            QtCore.QTimer.singleShot(0, lambda: self.main.resizeDocks(
                [self.dock], [max(380, self.main.width() // 3)], Qt.Orientation.Horizontal))

    # ------------------------------------------------------------ cross sections
    def open_files(self, *_):
        start = str(self.main.folder or pathlib.Path.cwd())
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self.main, "断面積ファイル（BOLSIG+ / LXCat 形式）", start,
            "断面積 (*.txt *.dat *.lxcat);;すべて (*)")
        for p in paths:
            self.load_cross_sections(p)

    def load_cross_sections(self, path):
        """Add one file to the set; False (with a message) if it has no process."""
        try:
            issues = self.cs.add_file(path)
        except (OSError, ValueError) as exc:
            self.main.error("断面積ファイルを読めません", str(exc))
            return False
        name = pathlib.Path(path).name
        if not any(b.file == name for b in self.cs.blocks):
            self.cs.remove_file(name)
            self.main.error("断面積ファイルを読めません",
                            "\n".join(x.text() for x in issues) or f"{name} に過程がありません")
            self.after_files()
            return False
        self.after_files()
        return True

    def remove_file(self, *_):
        it = self.files.currentItem()
        if it is None:
            return
        self.cs.remove_file(it.text())
        self.after_files()

    def after_files(self):
        self.files.clear()
        self.files.addItems([p.name for p in self.cs.files])
        self.fill_process_table()
        self.fill_mixture()
        self.refresh_issues()
        self.draw_cross_sections(switch=False)

    def fill_process_table(self):
        t = self.procs_table
        with QtCore.QSignalBlocker(t):
            t.setRowCount(len(self.cs.blocks))
            for r, b in enumerate(self.cs.blocks):
                chk = QtWidgets.QTableWidgetItem()
                chk.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled
                             | Qt.ItemFlag.ItemIsSelectable)
                chk.setCheckState(Qt.CheckState.Checked if b.enabled else Qt.CheckState.Unchecked)
                t.setItem(r, 0, chk)
                proc = b.target + (f" → {b.product}" if b.product else "")
                for c, text in enumerate((b.target, KIND_JA.get(b.kind, b.kind), proc,
                                          f"{b.threshold:g}" if b.threshold else "",
                                          f"{b.file}（{b.line} 行目）"), start=1):
                    it = QtWidgets.QTableWidgetItem(text)
                    it.setToolTip(b.label)
                    t.setItem(r, c, it)
            t.resizeColumnsToContents()
            for c in range(t.columnCount()):          # room for the padding of the style
                t.setColumnWidth(c, t.columnWidth(c) + 18)
        self.cs_info.setText(self.cs.describe())

    def on_process_check(self, item):
        if item.column() != 0:
            return
        self.cs.set_enabled(item.row(), item.checkState() == Qt.CheckState.Checked)
        self.cs_info.setText(self.cs.describe())
        self.draw_cross_sections(switch=False)
        self.refresh_issues()

    def enable_all(self, *_):
        for i in range(len(self.cs.blocks)):
            self.cs.set_enabled(i, True)
        self.fill_process_table()
        self.refresh_issues()
        self.draw_cross_sections(switch=False)

    def refresh_issues(self):
        if not hasattr(self, "issues"):
            return
        self.issues.clear()
        if not self.cs.blocks:
            return
        found = self.cs.check(self.mixture() or None)
        if not found:
            self.issues.addItem("問題は見つかりませんでした．")
        for x in found:
            it = QtWidgets.QListWidgetItem(x.text())
            col = LEVEL_COLOUR.get(x.level)
            if col:
                it.setForeground(QtGui.QColor(col))
            self.issues.addItem(it)

    XS_KIND_COLOUR = {"ELASTIC": 0, "EFFECTIVE": 0, "MOMENTUM": 0, "EXCITATION": 2,
                      "IONIZATION": 1, "ATTACHMENT": 3}
    XS_MANY = 12            # more curves than this: colours by kind

    def on_xs_mode(self, *_):
        self.xs_species.setEnabled(self.xs_mode.currentData() == "species")
        self.draw_cross_sections()

    def cross_section_rows(self):
        """Rows of the process table drawn in the cross-section plot."""
        mode = self.xs_mode.currentData()
        n = len(self.cs.blocks)
        if mode == "species":
            sp = self.xs_species.currentText()
            return [r for r in range(n) if self.cs.blocks[r].target == sp]
        if mode == "enabled":
            return [r for r in range(n) if self.cs.blocks[r].enabled]
        if mode == "all":
            return list(range(n))
        return [r for r in sorted({i.row() for i in self.procs_table.selectedIndexes()}) if r < n]

    def draw_cross_sections(self, *_, switch=True):
        p = self.x_plot
        p.clear()
        self.legends[p].clear()
        p.setTitle("")
        if not hasattr(self, "xs_mode"):
            return
        rows = self.cross_section_rows()
        if not rows:
            return
        selected = {i.row() for i in self.procs_table.selectedIndexes()}
        mode = self.xs_mode.currentData()
        many = len(rows) > self.XS_MANY
        p.setLogMode(x=True, y=True)
        named, top, peaks = set(), [], []
        for n, r in enumerate(rows):
            b = self.cs.blocks[r]
            e, sg = _positive(b.data[:, 0], b.data[:, 1])
            if not len(e):
                continue
            peaks.append((sg.max(), b, e.min(), e.max()))
            style = Qt.PenStyle.SolidLine if b.enabled else Qt.PenStyle.DotLine
            if many:
                kind = KIND_JA.get(b.kind, b.kind)
                colour = self._colour(self.XS_KIND_COLOUR.get(b.kind, 4))
                name = None if kind in named else kind
                named.add(kind)
            else:
                colour = self._colour(n)
                name = b.label + ("" if b.enabled else "（外している）")
            if mode != "selected" and r in selected:
                top.append((e, sg, b))           # drawn last, on top
                continue
            p.plot(e, sg, name=name, pen=pg.mkPen(colour, width=1.2 if many else 1.5, style=style))
        for e, sg, b in top:
            p.plot(e, sg, name=f"選んだ：{b.label}" if len(top) <= 3 else None,
                   pen=pg.mkPen(self.main.colors["fore"], width=3))
        title = []
        if many:
            off = sum(not self.cs.blocks[r].enabled for r in rows)
            title.append(f"{len(rows)} 過程（色は種類" + ("，点線は外した過程" if off else "")
                         + "．表で行を選ぶと太い線で示します）")
        p.enableAutoRange()
        # a tiny cross section (e.g. three-body attachment) would squeeze the others:
        # show 7 decades below the largest and say what is left out
        if peaks:
            top_s = max(t[0] for t in peaks)
            low = [t[1] for t in peaks if t[0] < top_s * 1e-7]
            if low:
                p.disableAutoRange()
                e0 = min(t[2] for t in peaks)
                e1 = max(t[3] for t in peaks)
                p.setXRange(np.log10(e0), np.log10(e1), padding=0.02)
                p.setYRange(np.log10(top_s) - 7, np.log10(top_s) + 0.3, padding=0)
                names = "，".join(b.target + ("" if not b.product else f"→{b.product}")
                                 for b in low[:2]) + ("…" if len(low) > 2 else "")
                title.append(f"とても小さい {len(low)} 過程（{names}）は範囲外．縮小すると見えます")
        if title:
            p.setTitle("<br>".join(title), color=self.main.colors["faint"], size="8pt")
        if switch:
            self.view_tabs.setCurrentWidget(self.frames["x"])
            self.show_dock()

    # ------------------------------------------------------------ gas
    def fill_mixture(self):
        old = self.mixture()
        species = self.cs.species
        self.mix.setRowCount(len(species))
        for r, name in enumerate(species):
            it = QtWidgets.QTableWidgetItem(name)
            it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.mix.setItem(r, 0, it)
            s = _spin(4, 0, 1, 0.05)
            s.setValue(old.get(name, 1.0 if (r == 0 and not old) else 0.0))
            s.installEventFilter(self.main.wheel_guard)
            s.valueChanged.connect(self.on_mixture)
            self.mix.setCellWidget(r, 1, s)
        self.mix.resizeColumnToContents(0)
        h = self.mix.horizontalHeader().height() + 4
        self.mix.setMaximumHeight(h + sum(self.mix.rowHeight(r) for r in range(len(species))))
        keep_xs = self.xs_species.currentText()
        with QtCore.QSignalBlocker(self.xs_species):
            self.xs_species.clear()
            self.xs_species.addItems(species)
            i = self.xs_species.findText(keep_xs)
            self.xs_species.setCurrentIndex(max(i, 0))
        keep = self.sw_species.currentText()
        with QtCore.QSignalBlocker(self.sw_species):
            self.sw_species.clear()
            self.sw_species.addItems(species)
            i = self.sw_species.findText(keep)
            self.sw_species.setCurrentIndex(i if i >= 0 else max(len(species) - 1, 0))
        self.update_sweep_note()

    def on_mixture(self, *_):
        self.refresh_issues()
        self.update_sweep_note()

    def mixture(self):
        out = {}
        for r in range(self.mix.rowCount()):
            s = self.mix.cellWidget(r, 1)
            if s is not None and s.value() > 0:
                out[self.mix.item(r, 0).text()] = s.value()
        return out

    def set_mixture(self, mix):
        for r in range(self.mix.rowCount()):
            self.mix.cellWidget(r, 1).setValue(mix.get(self.mix.item(r, 0).text(), 0.0))

    # ------------------------------------------------------------ sweep
    def on_sweep_kind(self, *_):
        what = self.sw_what.currentData()
        for w in (self.sw_lo, self.sw_hi, self.sw_n):
            w.setEnabled(what is not None)
        self.sw_species.setEnabled(what == "fraction")
        with QtCore.QSignalBlocker(self.sw_lo), QtCore.QSignalBlocker(self.sw_hi):
            if what == "fraction":
                for s in (self.sw_lo, self.sw_hi):
                    s.setRange(0, 100)
                    s.setSuffix(" %")
                self.sw_lo.setValue(0)
                self.sw_hi.setValue(20)
            elif what == "temperature":
                for s in (self.sw_lo, self.sw_hi):
                    s.setRange(1, 1e5)
                    s.setSuffix(" K")
                self.sw_lo.setValue(300)
                self.sw_hi.setValue(1000)
        self.update_sweep_note()

    def set_sweep(self, what, lo=None, hi=None, n=None, species=None):
        """Set the sweep group (what: None, "fraction" (lo, hi in %) or "temperature")."""
        self.sw_what.setCurrentIndex(self.sw_what.findData(what))
        if species is not None:
            self.sw_species.setCurrentText(species)
        if lo is not None:
            self.sw_lo.setValue(lo)
        if hi is not None:
            self.sw_hi.setValue(hi)
        if n is not None:
            self.sw_n.setValue(n)

    def sweep_values(self):
        v = np.linspace(self.sw_lo.value(), self.sw_hi.value(), self.sw_n.value())
        return v / 100 if self.sw_what.currentData() == "fraction" else v

    def conditions(self):
        what = self.sw_what.currentData()
        return transport.sweep_conditions(self.mixture(), self.temp.value(), what,
                                          self.sweep_values() if what else (),
                                          self.sw_species.currentText() or None)

    def update_sweep_note(self, *_):
        what = self.sw_what.currentData()
        if what is None:
            self.sw_note.setText("今の混合比とガス温度で1回計算します．")
            return
        if not self.mixture():
            self.sw_note.setText("先に断面積と混合比を入れてください．")
            return
        try:
            conds = self.conditions()
        except ValueError as exc:
            self.sw_note.setText(f"⚠ {exc}")
            return
        extra = ""
        if what == "fraction":
            extra = (f"．ほかの粒子は今の比のまま残りを分けます（{transport.mixture_label(conds[0][0])}"
                     f" ～ {transport.mixture_label(conds[-1][0])}）")
        self.sw_note.setText(f"{len(conds)} 通り × E/N {self.en_n.value()} 点を計算します{extra}．"
                             "結果はそれぞれ履歴に入ります．")

    # ------------------------------------------------------------ run
    def run(self, *_):
        if self.worker is not None:
            return
        if not self.cs.blocks:
            self.main.error("電子輸送", "先に断面積ファイルを読み込んでください．")
            return
        if not self.mixture():
            self.main.error("電子輸送", "混合比を入れてください．")
            return
        try:
            en = transport.en_range(self.en_lo.value(), self.en_hi.value(), self.en_n.value(),
                                    self.en_log.isChecked())
            conds = self.conditions()
        except ValueError as exc:
            self.main.error("電子輸送", str(exc))
            return
        errors = []
        for mix, *_ in conds:
            for x in self.cs.check(mix):
                if x.level == "error" and x.text() not in errors:
                    errors.append(x.text())
        if errors:
            self.main.error("電子輸送", "断面積に誤りがあるので計算できません．\n" + "\n".join(errors))
            return
        self.worker = TransportWorker(copy.deepcopy(self.cs), conds, en, self.cells.value(), self)
        self.worker.progress.connect(self.on_progress)
        self.worker.finished_ok.connect(self.on_results)
        self.worker.failed.connect(self.on_failed)
        self.worker.finished.connect(self.on_finished)
        total = len(conds) * len(en)
        self.bar.setRange(0, total)
        self.bar.setValue(0)
        self.bar.setFormat(f"%v / {total}")
        self.bar.show()
        self.run_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.show_dock()
        self.view_tabs.setCurrentIndex(0)
        self.worker.start()

    def stop(self, *_):
        if self.worker is not None:
            self.worker.cancel = True

    def wait(self):
        if self.worker is not None:
            self.worker.cancel = True
            self.worker.wait()

    def on_progress(self, i, n):
        self.bar.setValue(i)

    def on_failed(self, message, trace):
        print(trace)
        self.main.error("電子輸送の計算ができませんでした", message)

    def on_finished(self):
        self.worker.deleteLater()
        self.worker = None
        self.run_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.bar.hide()

    # ------------------------------------------------------------ history
    @property
    def result(self):
        """The result chosen in the history (None if there is none)."""
        i = self.hist.currentRow()
        return self.history[i] if 0 <= i < len(self.history) else None

    def checked_results(self):
        """Results ticked in the history (or the chosen one if none is ticked)."""
        out = [r for i, r in enumerate(self.history)
               if self.hist.item(i).checkState() == Qt.CheckState.Checked]
        return out or ([self.result] if self.result is not None else [])

    def _unique(self, label):
        names = {r.label for r in self.history}
        if label not in names:
            return label
        k = 2
        while f"{label} ({k})" in names:
            k += 1
        return f"{label} ({k})"

    def on_results(self, results):
        results = [r for r in results if len(r.en)]
        if not results:
            return
        self.add_results(results, only=True)
        self.main.statusBar().showMessage(
            f"電子輸送：{len(results)} 通り × {len(results[0].en)} 点を計算しました")

    def add_results(self, results, only=False):
        """Append results to the history, ticked; only=True unticks the older ones so
        that the plots show the new results."""
        with QtCore.QSignalBlocker(self.hist):
            if only:
                for i in range(self.hist.count()):
                    self.hist.item(i).setCheckState(Qt.CheckState.Unchecked)
            for r in results:
                r.label = self._unique(r.label or transport.mixture_label(r.mixture, r.temperature))
                self.history.append(r)
                it = QtWidgets.QListWidgetItem(r.label)
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEditable)
                it.setCheckState(Qt.CheckState.Checked)
                self.hist.addItem(it)
            self.hist.setCurrentRow(len(self.history) - 1)
        if len(results) > 1 and results[0].param:
            self.xaxis.setCurrentIndex(self.xaxis.findData("param"))
        self.on_current()

    def on_hist_item(self, item):
        i = self.hist.row(item)
        if 0 <= i < len(self.history):
            self.history[i].label = item.text()
        self.redraw()

    def remove_result(self, *_):
        i = self.hist.currentRow()
        if 0 <= i < len(self.history):
            del self.history[i]
            with QtCore.QSignalBlocker(self.hist):
                self.hist.takeItem(i)
                self.hist.setCurrentRow(min(i, len(self.history) - 1))
            self.on_current()

    def clear_history(self, *_):
        self.history = []
        with QtCore.QSignalBlocker(self.hist):
            self.hist.clear()
        self.on_current()

    def save_history(self, *_, path=None):
        if not self.history:
            return None
        if path is None:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self.main, "電子輸送の履歴を保存", str(self._start_dir() / "transport_history.json"),
                "履歴 (*.json)")
        if not path:
            return None
        try:
            transport.save_history(self.history, path)
        except OSError as exc:
            self.main.error("保存できません", str(exc))
            return None
        self.main.statusBar().showMessage(f"保存しました：{path}")
        return path

    def load_history(self, *_, path=None):
        if path is None:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self.main, "電子輸送の履歴を読み込む", str(self._start_dir()), "履歴 (*.json)")
        if not path:
            return False
        try:
            results = transport.load_history(path)
        except (OSError, ValueError, KeyError) as exc:
            self.main.error("履歴を読めません", str(exc))
            return False
        if results:
            self.add_results(results)
        self.show_dock()
        return True

    def on_current(self, *_):
        """The chosen result fills the process list, the ratio boxes and the EEDF list."""
        res = self.result
        has = res is not None
        self.save_btn.setEnabled(has)
        self.save_all.setEnabled(has)
        self.hist_save.setEnabled(bool(self.history))
        with QtCore.QSignalBlocker(self.quantity):
            keep = self.quantity.currentData()
            self.quantity.clear()
            if has:
                for key, lab, unit, _ in res.quantities():
                    self.quantity.addItem(f"{lab} ({unit})", key)
                self.quantity.addItem("臨界 E/N：(α−η)/N = 0 (Td)", "critical_en")
            i = self.quantity.findData(keep)
            self.quantity.setCurrentIndex(max(i, 0))
        with QtCore.QSignalBlocker(self.procs):
            self.procs.clear()
            if has:
                if self.checked_labels is None:
                    self.checked_labels = {c.label for c in res.collisions
                                           if c.kind in ("IONIZATION", "ATTACHMENT")}
                for c in res.collisions:
                    it = QtWidgets.QListWidgetItem(c.label)
                    it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    it.setCheckState(Qt.CheckState.Checked if c.label in self.checked_labels
                                     else Qt.CheckState.Unchecked)
                    self.procs.addItem(it)
        for box in (self.ratio_a, self.ratio_b):
            keep = box.currentText()
            with QtCore.QSignalBlocker(box):
                box.clear()
                if has:
                    box.addItems([c.label for c in res.collisions])
                    i = box.findText(keep)
                    if i >= 0:
                        box.setCurrentIndex(i)
        with QtCore.QSignalBlocker(self.eedf_en):
            self.eedf_en.clear()
            if has and len(res.en):
                en = np.asarray(res.en, float)
                want = {int(np.argmin(np.abs(np.log(en / k)))) for k in self.eedf_checked}
                if not want:
                    want = {len(en) // 2}
                for i, x in enumerate(en):
                    it = QtWidgets.QListWidgetItem(f"{x:.4g} Td")
                    it.setData(Qt.ItemDataRole.UserRole, float(x))
                    it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    it.setCheckState(Qt.CheckState.Checked if i in want else Qt.CheckState.Unchecked)
                    self.eedf_en.addItem(it)
                self.eedf_checked = self.checked_en()
        if has:
            c = res.critical_en()
            mix = "，".join(f"{k} {v:.3g}" for k, v in res.mixture.items())
            self.crit.setText(f"「{res.label}」：{len(res.en)} 点（{mix}，{res.temperature:g} K，"
                              f"{res.source}）．"
                              + (f"(α−η)/N が 0 になる E/N：{c:.4g} Td" if c else
                                 "この範囲では (α−η)/N は 0 を横切りません．"))
            bad = sum(1 for k in res.iterations if k is None)
            lines = ([f"{bad} 点が解けませんでした．"] if bad else []) + list(res.notes[:4])
            more = len(res.notes) - 4
            self.notes.setText("\n".join(lines) + (f"\n（ほか {more} 件．ここにマウスを置くと全部）"
                                                   if more > 0 else ""))
            self.notes.setToolTip("\n".join(res.notes))
        else:
            self.crit.setText("")
            self.notes.setText("")
            self.notes.setToolTip("")
        self.build_save_menu()
        self.redraw()

    def on_proc_item(self, item):
        if self.checked_labels is None:
            self.checked_labels = set()
        if item.checkState() == Qt.CheckState.Checked:
            self.checked_labels.add(item.text())
        else:
            self.checked_labels.discard(item.text())
        self.draw_rates()

    def on_xaxis(self, *_):
        self.x_en.setEnabled(self.xaxis.currentData() == "param")
        self.draw_quantity()

    # ------------------------------------------------------------ plots
    def redraw(self):
        if not hasattr(self, "hist"):
            return
        self.draw_quantity()
        self.draw_rates()
        self.draw_eedf()

    def _clear(self, plot):
        plot.clear()
        self.legends[plot].clear()
        plot.setTitle("")

    def draw_quantity(self, *_):
        p = self.q_plot
        self._clear(p)
        if not hasattr(self, "hist"):
            return
        runs = self.checked_results()
        key = self.quantity.currentData()
        if not runs or key is None:
            return
        c = self.main.colors
        if self.xaxis.currentData() == "param":
            cur = self.result.param if self.result is not None else None
            same = [r for r in runs if r.param and (cur is None or r.param[0] == cur[0])]
            if not same:
                p.setTitle("横軸の「変えた条件」は，条件を変えて一括で計算した結果に使えます",
                           color=c["faint"], size="9pt")
                return
            name = same[0].param[0]
            same = [r for r in same if r.param[0] == name]
            x = np.array([transport.param_value(r.param) for r in same])
            y = np.array([transport.value_at(r, key, self.x_en.value()) for r in same])
            o = np.argsort(x)
            x, y = x[o], y[o]
            log_y = key not in ("net_ionization", "critical_en", "mean_energy", "char_energy")
            p.setLogMode(x=False, y=log_y)
            p.getAxis("bottom").setTicks(None)
            m = np.isfinite(y) & ((y > 0) if log_y else True)
            p.plot(x[m], y[m], pen=pg.mkPen(self._colour(0), width=1.5), symbol="o",
                   symbolSize=6, symbolBrush=self._colour(0), symbolPen=self._colour(0))
            p.setLabel("bottom", transport.param_label(same[0].param))
            if key != "critical_en":
                p.setTitle(f"E/N = {self.x_en.value():g} Td", color=c["fore"], size="9pt")
        else:
            p.setLabel("bottom", "E/N (Td)")
            if key == "critical_en":
                p.setTitle("臨界 E/N は，横軸を「変えた条件」にすると条件ごとに表示します",
                           color=c["faint"], size="9pt")
                return
            log_x = bool(self.en_log.isChecked())
            log_y = key != "net_ionization"
            p.setLogMode(x=log_x, y=log_y)
            allx = []
            for n, r in enumerate(runs):
                y = np.asarray(dict((k, v) for k, _, _, v in r.quantities())[key], float)
                x = np.asarray(r.en, float)
                m = np.isfinite(y) & np.isfinite(x)
                if log_x:
                    m &= x > 0
                if log_y:
                    m &= y > 0
                x, y = x[m], y[m]
                allx += list(x)
                p.plot(x, y, name=r.label if len(runs) > 1 else None,
                       pen=pg.mkPen(self._colour(n), width=1.5), symbol="o", symbolSize=4,
                       symbolBrush=self._colour(n), symbolPen=self._colour(n))
            _set_log_x(p, allx, log_x)
        p.setLabel("left", self.quantity.currentText())
        p.enableAutoRange()

    def draw_rates(self):
        p = self.k_plot
        self._clear(p)
        if not hasattr(self, "hist"):
            return
        runs = self.checked_results()
        if not runs:
            return
        log_x = bool(self.en_log.isChecked())
        p.setLogMode(x=log_x, y=True)
        allx, many = [], len(runs) > 1
        if self.ratio_on.isChecked():
            la, lb = self.ratio_a.currentText(), self.ratio_b.currentText()
            for n, r in enumerate(runs):
                labels = [col.label for col in r.collisions]
                if la not in labels or lb not in labels:
                    continue
                with np.errstate(divide="ignore", invalid="ignore"):
                    y = r.rates[:, labels.index(la)] / r.rates[:, labels.index(lb)]
                x, y = _positive(r.en, y)
                allx += list(x)
                p.plot(x, y, pen=pg.mkPen(self._colour(n), width=1.5),
                       name=r.label if many else f"{la} / {lb}")
            p.setLabel("left", "速度係数の比")
        else:
            chosen = [self.procs.item(i).text() for i in range(self.procs.count())
                      if self.procs.item(i).checkState() == Qt.CheckState.Checked]
            named = set()
            for n, r in enumerate(runs):
                labels = [col.label for col in r.collisions]
                for s, lab in enumerate(chosen):
                    if lab not in labels:
                        continue
                    j = labels.index(lab)
                    x, y = _positive(r.en, r.rates[:, j])
                    if not len(x):
                        continue
                    allx += list(x)
                    colour = self._colour(n if many else s)
                    style = STYLES[s % len(STYLES)] if many else Qt.PenStyle.SolidLine
                    # several results: colour = result (as in the EEDF legend),
                    # line style = process, named once
                    name = r.collisions[j].short if (lab not in named or not many) else None
                    named.add(lab)
                    p.plot(x, y, name=name, pen=pg.mkPen(colour, width=1.5, style=style))
            p.setLabel("left", "速度係数 (m³/s)")
            if many and chosen:
                p.setTitle("色は結果（下の分布と同じ），線の種類は過程", color=self.main.colors["faint"],
                           size="8pt")
        _set_log_x(p, allx, log_x)
        p.enableAutoRange()

    def checked_en(self) -> list[float]:
        """E/N (Td) ticked in the list of the distribution plot."""
        w = self.eedf_en
        return [w.item(i).data(Qt.ItemDataRole.UserRole) for i in range(w.count())
                if w.item(i).checkState() == Qt.CheckState.Checked]

    def checked_en_indices(self) -> list[int]:
        w = self.eedf_en
        return [i for i in range(w.count()) if w.item(i).checkState() == Qt.CheckState.Checked]

    def on_eedf_item(self, *_):
        self.eedf_checked = self.checked_en()
        self.draw_eedf()

    def check_eedf(self, how):
        """Tick five E/N spread evenly ("even"), or only the chosen row ("one")."""
        w = self.eedf_en
        n = w.count()
        if not n:
            return
        if how == "even":
            keep = set(np.unique(np.round(np.linspace(0, n - 1, min(5, n))).astype(int)))
        else:
            r = w.currentRow()
            keep = {r if r >= 0 else n // 2}
        with QtCore.QSignalBlocker(w):
            for i in range(n):
                w.item(i).setCheckState(Qt.CheckState.Checked if i in keep else Qt.CheckState.Unchecked)
        self.on_eedf_item()

    def _en_pen(self, k, n):
        """Pen of the k-th of n E/N (one result): the usual colours, then the same
        colours dashed (up to 14), or a gradient from low to high E/N when there are
        more of them."""
        if n <= 14:
            return pg.mkPen(self._colour(k % 7), width=1.5,
                            style=Qt.PenStyle.SolidLine if k < 7 else Qt.PenStyle.DashLine)
        return pg.mkPen(pg.colormap.get("viridis").map(0.3 + 0.7 * k / (n - 1), mode="qcolor"),
                        width=1.5)

    def draw_eedf(self, *_):
        p = self.f_plot
        self._clear(p)
        if not hasattr(self, "hist"):
            return
        runs = self.checked_results()
        ens = self.checked_en()
        if not runs or not ens:
            return
        kind = self.dist_kind.currentData()
        p.setLabel("left", transport.DIST_KINDS[kind][1])
        log_y = self.dist_log.isChecked()
        p.setLogMode(x=False, y=log_y)
        many = len(runs) > 1
        e_hi = 0.0
        full_names = len(runs) * len(ens) <= 8
        for n, r in enumerate(runs):
            if not len(r.en):
                continue
            for k, en0 in enumerate(ens):
                i = int(np.argmin(np.abs(np.log(np.asarray(r.en) / en0))))
                if i >= len(r.eedf) or not len(r.eedf[i][0]):
                    continue
                e, F = r.eedf[i]
                if log_y:
                    e, f = _positive(e, transport.distribution(e, F, kind))
                    if len(f):
                        m = f > f.max() * 1e-12
                        e, f = e[m], f[m]
                else:
                    e = np.asarray(e, float)
                    f = transport.distribution(e, F, kind)
                    m = np.isfinite(f)
                    e, f = e[m], f[m]
                    if len(f):
                        big = np.flatnonzero(f > f.max() * 1e-3)
                        e_hi = max(e_hi, e[big[-1]] if len(big) else e[-1])
                here = f"{r.en[i]:.3g} Td，平均 {r.mean_energy[i]:.3g} eV"
                if many:
                    pen = pg.mkPen(self._colour(n), width=1.5, style=STYLES[k % len(STYLES)])
                    name = (f"{r.label}（{here}）" if full_names else
                            (r.label if k == 0 else None))
                else:
                    pen = self._en_pen(k, len(ens))
                    name = here if len(ens) <= 14 else None
                p.plot(e, f, pen=pen, name=name)
        if many and not full_names and len(ens) > 1:
            styles = ["実線", "破線", "点線", "一点鎖線", "二点鎖線"]
            p.setTitle("色は結果，線の種類は E/N（" + "，".join(
                f"{styles[k % 5]} {x:.3g} Td" for k, x in enumerate(ens[:5]))
                + ("…" if len(ens) > 5 else "") + "）", color=self.main.colors["faint"], size="8pt")
        elif not many and len(ens) > 14:
            p.setTitle(f"{len(ens)} 点の E/N（色が明るいほど高い E/N：{ens[0]:.4g}～{ens[-1]:.4g} Td）",
                       color=self.main.colors["faint"], size="8pt")
        p.enableAutoRange()
        if not log_y and e_hi > 0:
            p.setXRange(0, e_hi, padding=0.02)
            p.setYRange(0, max((it.yData.max() for it in p.listDataItems()
                                if it.yData is not None and len(it.yData)), default=1),
                        padding=0.05)

    # ------------------------------------------------------------ save
    def build_save_menu(self):
        """One entry per item; each writes a CSV with that item only."""
        m = self.save_menu
        m.clear()
        res = self.result
        if res is None:
            return

        def add(menu, text, name, writer):
            act = menu.addAction(text)
            act.triggered.connect(lambda *_: self.save_item(text, name, writer))
            return act

        sub = m.addMenu("輸送係数")
        for key, lab, unit, _ in res.quantities():
            add(sub, f"{lab} ({unit})", transport.SPLIT_FILES[key],
                lambda p, k=key: transport.save_quantities_csv(self.result, p, [k]))
        sub.addSeparator()
        add(sub, "輸送係数をすべて（1つの表）", "transport_coefficients.csv",
            lambda p: transport.save_quantities_csv(self.result, p))
        m.addSeparator()
        add(m, "速度係数：チェックした過程", "rate_coefficients_selected.csv",
            lambda p: transport.save_rates_csv(self.result, p, self.checked_processes()))
        add(m, "速度係数：全過程", "rate_coefficients.csv",
            lambda p: transport.save_rates_csv(self.result, p))
        add(m, "速度係数の比：分子 / 分母の2過程", "rate_ratio.csv",
            lambda p: transport.save_ratio_csv(self.result, p, self.ratio_a.currentIndex(),
                                               self.ratio_b.currentIndex()))
        m.addSeparator()
        add(m, "EEDF：チェックした E/N", "eedf_selected.csv",
            lambda p: transport.save_eedf_csv(self.result, p, self.checked_en_indices(), kind="eedf"))
        add(m, "EEPF：チェックした E/N", "eepf_selected.csv",
            lambda p: transport.save_eedf_csv(self.result, p, self.checked_en_indices(), kind="eepf"))
        add(m, "EEDF：全 E/N", "eedf.csv",
            lambda p: transport.save_eedf_csv(self.result, p, kind="eedf"))
        add(m, "EEPF：全 E/N", "eepf.csv",
            lambda p: transport.save_eedf_csv(self.result, p, kind="eepf"))
        m.addSeparator()
        add(m, "全部を1つの表に（輸送係数と全過程の速度係数）", "transport.csv",
            lambda p: transport.save_csv(self.result, p))
        m.addSeparator()
        hm = m.addMenu("履歴の比較（チェックした結果を並べる）")
        for key, lab, unit, _ in res.quantities():
            add(hm, f"{lab} ({unit})", f"compare_{transport.SPLIT_FILES[key]}",
                lambda p, k=key: transport.save_compare_csv(self.checked_results(), p, k))
        add(m, "履歴のまとめ（条件，臨界 E/N，固定した E/N での値）", "summary.csv",
            lambda p: transport.save_summary_csv(self.checked_results(), p, self.x_en.value()))

    def checked_processes(self):
        return [i for i in range(self.procs.count())
                if self.procs.item(i).checkState() == Qt.CheckState.Checked]

    def _start_dir(self):
        return pathlib.Path(self.main.folder or pathlib.Path.cwd())

    def save_item(self, title, name, writer, path=None):
        """Ask for a file (unless path is given) and write one item with writer(path)."""
        if self.result is None:
            return None
        if path is None:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self.main, f"CSV に保存：{title}", str(self._start_dir() / name), "CSV (*.csv)")
        if not path:
            return None
        try:
            writer(path)
        except (OSError, ValueError) as exc:
            self.main.error("保存できません", str(exc))
            return None
        self.main.statusBar().showMessage(f"保存しました：{path}")
        return path

    def save_folder(self, *_, folder=None):
        """Every item of the chosen result in its own CSV, in one folder."""
        if self.result is None:
            return None
        if folder is None:
            folder = QtWidgets.QFileDialog.getExistingDirectory(
                self.main, "量ごとの CSV を保存するフォルダ", str(self._start_dir()))
        if not folder:
            return None
        try:
            files = transport.save_split(self.result, folder)
        except (OSError, ValueError) as exc:
            self.main.error("保存できません", str(exc))
            return None
        self.main.statusBar().showMessage(f"{len(files)} 個の CSV を保存しました：{folder}")
        return files

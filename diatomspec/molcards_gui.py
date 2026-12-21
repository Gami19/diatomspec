"""Editor of the user's molecular cards (diatomspec.molcards) in the GUI."""
from __future__ import annotations

import copy
import json
import re
import warnings

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets as W

from . import cards, molcards
from .cards_gui import LineTable
from .cli import compute_rows
from .fit import LineArrays
from .spectrum import convolve_lines

Qt = QtCore.Qt
SYMBOL = {"Te": "T_e", "we": "ω_e", "wexe": "ω_e x_e", "weye": "ω_e y_e", "weze": "ω_e z_e",
          "Be": "B_e", "alphae": "α_e", "gammae": "γ_e", "De": "D_e", "betae": "β_e", "He": "H_e",
          "lambda": "λ", "lambda_D": "λ_D", "gamma": "γ（スピン回転）", "gamma_D": "γ_D"}
MEANING = {
    "Te": "電子項．下の状態と同じ基準で測った値",
    "we": "G(v) = ω_e(v+½) − ω_e x_e(v+½)² + ω_e y_e(v+½)³ + ω_e z_e(v+½)⁴",
    "wexe": "ふつう正．G(v) では引き算されます", "weye": "G(v) では足し算されます",
    "weze": "G(v) では足し算されます", "Be": "B_v = B_e − α_e(v+½) + γ_e(v+½)²",
    "alphae": "ふつう正．B_v では引き算されます", "gammae": "B_v の (v+½)² の係数（足し算）",
    "De": "遠心力の定数．正の値（−D N⁴ の D）．D_v = D_e + β_e(v+½)",
    "betae": "D_v の (v+½) の係数", "He": "N⁶ の係数",
    "A": "スピン軌道定数．正常（Ω の小さい方が下）なら正，反転なら負",
    "lambda": "スピン・スピン定数．三重項以上", "gamma": "スピン回転定数",
    "o": "Λ 型二重項（三重項以上の Π 状態）", "p": "Λ 型二重項（二重項以上の Π 状態）",
    "q": "Λ 型二重項（Π 状態）"}
POLY = "\n「a, b, c」のように並べると a + b(v+½) + c(v+½)² になります"
FINE = [k for k in molcards.EQ_KEYS if k in molcards.LEVEL_KEYS]


class PlainTable(LineTable):
    """Cells are pasted as they are."""
    read_tables = False


class MoleculeEditor(W.QDialog):
    """New molecular card (cfg None), a copy (key None) or a card of the user (key)."""
    saved = QtCore.Signal(object, str)              # old key or None, new key
    calculated = QtCore.Signal()                    # no calculation is running any more

    def __init__(self, main, cfg=None, key=None, parent=None):
        super().__init__(parent or main)
        self.main, self.key, self.base = main, key, copy.deepcopy(cfg)
        self.worker = self.result = None            # result: (state of the form, cfg, lines, notes)
        self.failure = None                         # (state of the form, message)
        self.setWindowTitle("分子カードの編集" if key else "新しい分子カード")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.resize(1160, 820)
        split = W.QSplitter()
        area = W.QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setWidget(self._build_form())
        area.setMinimumWidth(500)
        split.addWidget(area)
        split.addWidget(self._build_result())
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)
        self.buttons = W.QDialogButtonBox()
        self.save_btn = self.buttons.addButton("保存", W.QDialogButtonBox.ButtonRole.AcceptRole)
        self.save_btn.setAutoDefault(False)
        self.buttons.addButton("やめる", W.QDialogButtonBox.ButtonRole.RejectRole).setAutoDefault(False)
        v = W.QVBoxLayout(self)
        v.addWidget(split, 1)
        v.addWidget(self.buttons)
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(500)
        self.timer.timeout.connect(self.review)
        self.fill(molcards.form_of(cfg) if cfg is not None else molcards.empty())
        self._connect()
        self.start = self.state()
        self.review()

    # ------------------------------------------------------------ construction
    def _build_form(self):
        self.name, self.molecule, self.source, self.note = (W.QLineEdit() for _ in range(4))
        self.name.setPlaceholderText("例：CS A1Π – X1Σ⁺（自分の定数）")
        self.molecule.setPlaceholderText("例：12C32S")
        self.source.setPlaceholderText("例：Huber & Herzberg (1979)，論文")
        g1 = W.QGroupBox("カード")
        f = W.QFormLayout(g1)
        for t, w in (("名前", self.name), ("分子", self.molecule), ("出典", self.source), ("メモ", self.note)):
            f.addRow(t, w)

        self.mass, h = [], W.QHBoxLayout()
        for i in range(2):
            b = W.QComboBox()
            b.setEditable(True)
            b.setInsertPolicy(W.QComboBox.InsertPolicy.NoInsert)
            b.addItems(list(molcards.ISOTOPES))
            b.setCurrentIndex(-1)
            b.lineEdit().setPlaceholderText("同位体か質量 (u)")
            b.setToolTip("一覧から同位体を選ぶか，質量（統一原子質量単位）を入力します．\n"
                         "質量はバンドの強度比（フランク・コンドン因子）に使います．")
            self.mass.append(b)
            h.addWidget(b, 1)
        self.homo = W.QCheckBox("等核（同じ同位体）")
        self.spin = W.QDoubleSpinBox()
        self.spin.setRange(0, 9)
        self.spin.setSingleStep(0.5)
        self.spin.setDecimals(1)
        self.spin.setToolTip("等核分子の各原子の核スピン I．線の強弱の交替を決めます")
        g2 = W.QGroupBox("原子")
        f = W.QFormLayout(g2)
        f.addRow("2 つの原子", h)
        h = W.QHBoxLayout()
        h.addWidget(self.homo)
        h.addStretch(1)
        h.addWidget(W.QLabel("核スピン I"))
        h.addWidget(self.spin)
        f.addRow(h)

        g3 = W.QGroupBox("電子状態")
        g = W.QGridLayout(g3)
        for c, t in enumerate(("", "記号", "種類", "多重度", "g / u")):
            g.addWidget(W.QLabel(t), 0, c)
        self.states = {}
        for r, (side, t) in enumerate((("upper", "上の状態"), ("lower", "下の状態")), 1):
            sym, kind, mult, gu = W.QLineEdit(), W.QComboBox(), W.QComboBox(), W.QComboBox()
            sym.setMaximumWidth(60)
            for k, L, refl in molcards.KINDS:
                kind.addItem(k, (L, refl))
            for n, k in enumerate(("一重項", "二重項", "三重項", "四重項", "五重項"), 1):
                mult.addItem(f"{n}（{k}）", (n - 1) / 2)
            for k in ("g", "u"):
                gu.addItem(k, k)
            self.states[side] = (sym, kind, mult, gu)
            for c, w in enumerate((W.QLabel(t), sym, kind, mult, gu)):
                g.addWidget(w, r, c)
        g.setColumnStretch(2, 1)
        g.setColumnStretch(3, 1)

        self.const = PlainTable(len(molcards.EQ_KEYS), 2)
        self.const.setVerticalHeaderLabels([SYMBOL.get(k, k) for k in molcards.EQ_KEYS])
        for i, k in enumerate(molcards.EQ_KEYS):
            self.const.verticalHeaderItem(i).setToolTip(
                MEANING.get(k, "遠心力による補正") + (POLY if k in FINE else ""))
        self.const.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
        self.levels = {}
        self.tabs = W.QTabWidget()
        self.tabs.addTab(self.const, "定数 (cm⁻¹)")
        for side, t in (("upper", "上の状態の v ごとの値"), ("lower", "下の状態の v ごとの値")):
            q = PlainTable(12, 1 + len(molcards.LEVEL_KEYS))
            q.setHorizontalHeaderLabels(["v", *(SYMBOL.get(k, k) for k in molcards.LEVEL_KEYS)])
            q.horizontalHeader().setDefaultSectionSize(88)
            q.setColumnWidth(0, 34)
            q.verticalHeader().hide()
            q.setToolTip("その v だけ「定数」の値の代わりに使います（空欄は「定数」から計算）．\n"
                         "T は，T_e と同じ基準から測った準位の高さ T_e + G(v) です．")
            self.levels[side] = q
            self.tabs.addTab(q, t)
        for q in (self.const, *self.levels.values()):
            q.verticalHeader().setDefaultSectionSize(22)
        self.tabs.setMinimumHeight(330)
        self.guess_btn = W.QPushButton("空欄の D_e を推定値で埋める")
        self.guess_btn.setToolTip("D_e ≈ 4B_e³/ω_e²（クラッツァーの関係）")
        self.place = W.QComboBox()
        for k, t in molcards.PLACES.items():
            self.place.addItem(t, k)
        self.place.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.nu00 = W.QLineEdit()
        self.nu00.setPlaceholderText("0-0 帯の原点 (cm⁻¹)")
        g4 = W.QGroupBox("分光定数")
        v = W.QVBoxLayout(g4)
        v.addWidget(self.tabs, 1)
        v.addWidget(self.guess_btn)
        f = W.QFormLayout()
        f.addRow("バンドの位置", self.place)
        f.addRow("ν₀₀", self.nu00)
        self.form_place = f
        v.addLayout(f)

        self.vu, self.vl, self.tdm = W.QLineEdit(), W.QLineEdit(), W.QLineEdit()
        for w in (self.vu, self.vl):
            w.setToolTip("例：0-3, 5")
        self.tdm.setPlaceholderText("なし（一定）")
        self.tdm.setToolTip("遷移モーメント μ(r) の多項式の係数．例：1, −0.8\n"
                            "r − r̄ (Å) の 0 次，1 次，… の順（r̄ は 2 つの r_e の平均）")
        self.jmax = W.QSpinBox()
        self.jmax.setRange(5, 300)
        self.pot = W.QComboBox()
        self.pot.addItem("RKR（定数から）", "rkr")
        self.pot.addItem("モース", "morse")
        self.trot, self.tvib = W.QSpinBox(), W.QSpinBox()
        for w in (self.trot, self.tvib):
            w.setRange(10, 60000)
            w.setSingleStep(100)
            w.setSuffix(" K")
        self.auto = W.QCheckBox("強い線から自動で決める")
        self.lo, self.hi = W.QLineEdit(), W.QLineEdit()
        g5 = W.QGroupBox("遷移と初期値")
        f = W.QFormLayout(g5)

        def pair(a, text, b):
            q = W.QHBoxLayout()
            q.addWidget(a, 1)
            q.addWidget(W.QLabel(text))
            q.addWidget(b, 1)
            return q
        f.addRow("v′", pair(self.vu, "v″", self.vl))
        f.addRow("J の上限", pair(self.jmax, "ポテンシャル", self.pot))
        f.addRow("μ(r)", self.tdm)
        f.addRow("回転温度", pair(self.trot, "振動温度", self.tvib))
        f.addRow("表示範囲", self.auto)
        f.addRow("", pair(self.lo, "～", self.hi))
        panel = W.QWidget()
        v = W.QVBoxLayout(panel)
        for q in (g1, g2, g3, g4, g5):
            v.addWidget(q)
        v.addStretch(1)
        for kind in (W.QComboBox, W.QAbstractSpinBox):
            for w in panel.findChildren(kind):
                w.installEventFilter(self.main.wheel_guard)
        return panel

    def _build_result(self):
        c = self.main.colors
        self.plot = pg.PlotWidget()
        self.plot.setBackground(c["back"])
        self.plot.setLabel("left", "相対強度")
        for side in ("left", "bottom"):
            self.plot.getAxis(side).setPen(c["fore"])
            self.plot.getAxis(side).setTextPen(c["fore"])
        self.curve = self.plot.plot(pen=pg.mkPen(c["sim"], width=1))
        self.ticks = []
        self.facts = W.QLabel()
        self.facts.setWordWrap(True)
        self.facts.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.status = W.QLabel()
        self.status.setWordWrap(True)
        self.heads = PlainTable(8, 5)
        self.heads.setHorizontalHeaderLabels(["v′", "v″", "文献・実測 (nm)", "計算 (nm)", "ずれ (nm)"])
        self.heads.verticalHeader().setDefaultSectionSize(22)
        self.heads.verticalHeader().hide()
        self.heads.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
        self.heads.setToolTip("文献や実測の帯頭の波長を入れると，計算と比べます（200 nm 以上は空気中，"
                              "それより短いものは真空の波長）．\n紫側に広がる帯は長波長の端，"
                              "赤側に広がる帯は短波長の端を帯頭とみなします．")
        self.head_info = W.QLabel()
        self.head_info.setWordWrap(True)
        g = W.QGroupBox("バンドヘッドとの照合（任意）")
        v = W.QVBoxLayout(g)
        v.addWidget(self.heads)
        v.addWidget(self.head_info)
        split = W.QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.plot)
        split.addWidget(g)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        w = W.QWidget()
        v = W.QVBoxLayout(w)
        v.addWidget(split, 1)
        v.addWidget(self.facts)
        v.addWidget(self.status)
        return w

    def _connect(self):
        for w in self.findChildren(W.QLineEdit):
            w.textChanged.connect(self.edited)
        for w in self.findChildren(W.QComboBox):
            w.currentIndexChanged.connect(self.edited)
        for w in self.findChildren(W.QSpinBox) + [self.spin]:
            w.valueChanged.connect(self.edited)
        for w in (self.homo, self.auto):
            w.toggled.connect(self.edited)
        for t in (self.const, self.heads, *self.levels.values()):
            t.model().dataChanged.connect(self.edited)
        for b in self.mass:
            b.activated.connect(self.on_isotope)
        self.guess_btn.setAutoDefault(False)
        self.guess_btn.clicked.connect(self.guess_D)
        self.buttons.accepted.connect(self.save)
        self.buttons.rejected.connect(self.reject)

    # ------------------------------------------------------------ form <-> widgets
    @staticmethod
    def _put(table, r, c, value):
        if isinstance(value, (list, tuple)):
            text = ", ".join(f"{q:.12g}" for q in value)
        else:
            text = "" if value is None else value if isinstance(value, str) else f"{value:.12g}"
        table.setItem(r, c, W.QTableWidgetItem(text))

    @staticmethod
    def _get(table, r, c):
        it = table.item(r, c)
        return it.text().strip().replace("−", "-") if it else ""

    def fill(self, f):
        from .gui import format_levels
        for w, k in ((self.name, "name"), (self.molecule, "molecule"), (self.source, "source"),
                     (self.note, "note")):
            w.setText(f[k])
        for b, m in zip(self.mass, f["masses"]):
            iso = next((k for k, q in molcards.ISOTOPES.items() if q[0] == m), None)
            b.setCurrentIndex(b.findText(iso) if iso else -1)
            b.setEditText(iso or ("" if m is None else f"{m:.14g}"))
        self.homo.setChecked(f["homonuclear"])
        self.spin.setValue(f["nuclear_spin"])
        for col, side in enumerate(("upper", "lower")):
            q = f[side]
            sym, kind, mult, gu = self.states[side]
            sym.setText(q["name"])
            i = next((i for i, (_, L, r) in enumerate(molcards.KINDS)
                      if L == q["Lambda"] and r == q["reflection"]), -1)
            m = mult.findData(q["S"])
            if i < 0 or m < 0:
                raise ValueError(f"状態 {q['name']} の種類は編集画面で扱えません")
            kind.setCurrentIndex(i)
            mult.setCurrentIndex(m)
            gu.setCurrentIndex(gu.findData(q["gu"] or ("u" if side == "upper" else "g")))
            for r, k in enumerate(molcards.EQ_KEYS):
                self._put(self.const, r, col, q["equilibrium"].get(k))
            t = self.levels[side]
            t.setRowCount(max(12, len(q["levels"]) + 4))
            for r, (v, c) in enumerate(sorted(q["levels"].items())):
                self._put(t, r, 0, str(v))
                for j, k in enumerate(molcards.LEVEL_KEYS, 1):
                    self._put(t, r, j, c.get(k))
        self.place.setCurrentIndex(max(0, self.place.findData(f["place"])))
        self.nu00.setText("" if f["nu00"] is None else f"{f['nu00']:.12g}")
        self.vu.setText(format_levels(f["v_upper"]))
        self.vl.setText(format_levels(f["v_lower"]))
        self.jmax.setValue(int(f["Jmax"]))
        self.pot.setCurrentIndex(max(0, self.pot.findData(f["potential"])))
        self.tdm.setText(", ".join(f"{q:.12g}" for q in f["tdm_poly"] or []))
        self.trot.setValue(int(f["T_rot"]))
        self.tvib.setValue(int(f["T_vib"]))
        self.fwhm = f["fwhm"]
        self.auto.setChecked(f["range"] is None)
        for w, x in zip((self.lo, self.hi), f["range"] or ("", "")):
            w.setText(str(x))
        self.heads.setRowCount(max(8, len(f["heads"]) + 4))
        for r, h in enumerate(f["heads"]):
            for c, k in enumerate(("v_upper", "v_lower", "wavelength")):
                self._put(self.heads, r, c, h[k])
        self._show_modes()

    def state(self) -> str:
        """Everything that was typed, for comparing two moments."""
        n = [(t.rowCount(), 3 if t is self.heads else t.columnCount(), t)
             for t in (self.const, *self.levels.values(), self.heads)]
        return json.dumps([
            [w.text() for w in (self.name, self.molecule, self.source, self.note, self.nu00, self.vu,
                                self.vl, self.tdm, self.lo, self.hi, *(s[0] for s in self.states.values()))],
            [b.currentText() for b in self.mass],
            [w.currentIndex() for w in (self.place, self.pot, *(q for s in self.states.values()
                                                                for q in s[1:]))],
            [w.value() for w in (self.spin, self.jmax, self.trot, self.tvib)],
            [self.homo.isChecked(), self.auto.isChecked()],
            [[[self._get(t, r, c) for c in range(m)] for r in range(k)] for k, m, t in n]])

    def form(self):
        """(form, problems) of what is in the window."""
        from .gui import parse_levels
        bad = []

        def num(text, what, positive=False):
            try:
                x = float(text.strip().replace("−", "-"))
                if np.isfinite(x) and (x > 0 or not positive):
                    return x
            except ValueError:
                pass
            bad.append(f"{what}：「{text}」を{'正の' if positive else ''}数字として読めません")
            return None

        def series(text, what):
            q = [num(t, what) for t in re.split(r"[,，、\s]+", text.strip()) if t]
            return None if None in q else q
        f = molcards.empty()
        f.update(name=self.name.text(), molecule=self.molecule.text(), source=self.source.text(),
                 note=self.note.text(), homonuclear=self.homo.isChecked(),
                 nuclear_spin=self.spin.value(), place=self.place.currentData(),
                 Jmax=self.jmax.value(), potential=self.pot.currentData(),
                 T_rot=float(self.trot.value()), T_vib=float(self.tvib.value()), fwhm=self.fwhm)
        f["masses"] = []
        for i, b in enumerate(self.mass, 1):
            t = b.currentText().strip()
            f["masses"].append(molcards.ISOTOPES[t][0] if t in molcards.ISOTOPES
                               else num(t, f"原子 {i} の質量", True) if t else None)
        for col, side in enumerate(("upper", "lower")):
            sym, kind, mult, gu = self.states[side]
            who = "上の状態" if side == "upper" else "下の状態"
            L, refl = kind.currentData()
            q = dict(name=sym.text().strip(), Lambda=L, reflection=refl, S=mult.currentData(),
                     gu=gu.currentData() if self.homo.isChecked() else None, equilibrium={}, levels={})
            if q["name"] and not re.fullmatch(r"[\w'′]+", q["name"]):
                bad.append(f"{who}の記号に使えない文字があります：{q['name']}")
            for r, k in enumerate(molcards.EQ_KEYS):
                t = self._get(self.const, r, col)
                if t:
                    x = series(t, f"{who}の {SYMBOL.get(k, k)}")
                    if x and len(x) > 1 and k not in FINE:
                        bad.append(f"{who}の {SYMBOL.get(k, k)} は 1 つの数にしてください")
                    elif x:
                        q["equilibrium"][k] = x[0] if len(x) == 1 else x
            t = self.levels[side]
            for r in range(t.rowCount()):
                cells = [self._get(t, r, c) for c in range(t.columnCount())]
                if not any(cells):
                    continue
                if not cells[0].isdigit() or int(cells[0]) in q["levels"]:
                    bad.append(f"{who}の v ごとの値：{r + 1} 行目の v を確かめてください")
                    continue
                q["levels"][int(cells[0])] = {
                    k: num(x, f"{who} v={cells[0]} の {SYMBOL.get(k, k)}")
                    for k, x in zip(molcards.LEVEL_KEYS, cells[1:]) if x}
            f[side] = q
        if f["place"] != "Te" and self.nu00.text().strip():
            f["nu00"] = num(self.nu00.text(), "ν₀₀", True)
        for w, k in ((self.vu, "v_upper"), (self.vl, "v_lower")):
            try:
                f[k] = parse_levels(w.text())
            except ValueError as exc:
                bad.append(str(exc))
        if self.tdm.text().strip():
            f["tdm_poly"] = series(self.tdm.text(), "μ(r)")
        if not self.auto.isChecked():
            r = [num(w.text(), "表示範囲", True) for w in (self.lo, self.hi)]
            if None not in r and r[1] <= r[0]:
                bad.append("表示範囲の大小が逆です")
            f["range"] = r
        for r in range(self.heads.rowCount()):
            a, b, w = (self._get(self.heads, r, c) for c in range(3))
            if not (a or b or w):
                continue
            if not (a.isdigit() and b.isdigit()):
                bad.append(f"帯頭の {r + 1} 行目：v′ と v″ を入れてください")
                continue
            f["heads"].append(dict(v_upper=int(a), v_lower=int(b),
                                   wavelength=num(w, f"帯頭の {r + 1} 行目", True)))
        return f, bad

    # ------------------------------------------------------------ reactions
    def _show_modes(self):
        self.spin.setEnabled(self.homo.isChecked())
        for s in self.states.values():
            s[3].setEnabled(self.homo.isChecked())
        self.form_place.setRowVisible(self.nu00, self.place.currentData() != "Te")
        for w in (self.lo, self.hi):
            w.setEnabled(not self.auto.isChecked())
        self.const.setHorizontalHeaderLabels([
            f"{t} {self.states[s][0].text()}" for s, t in (("upper", "上の状態"), ("lower", "下の状態"))])

    def edited(self, *_):
        self._show_modes()
        self.save_btn.setEnabled(False)             # until the calculation has caught up
        self.timer.start()

    def on_isotope(self, *_):
        """Two equal isotopes: a homonuclear molecule, with the spin of the nucleus."""
        a, b = (q.currentText() for q in self.mass)
        if a in molcards.ISOTOPES and b in molcards.ISOTOPES:
            self.homo.setChecked(a == b)
            if a == b:
                self.spin.setValue(molcards.ISOTOPES[a][1])

    def guess_D(self, *_):
        f, _ = self.form()
        r = molcards.EQ_KEYS.index("De")
        for col, side in enumerate(("upper", "lower")):
            k = molcards.kratzer(f[side]["equilibrium"])
            if not self._get(self.const, r, col) and k:
                self._put(self.const, r, col, float(f"{k:.4g}"))
        self.edited()

    def show_status(self, bad, warn=()):
        text = ["✕ " + t for t in bad[:5]] + ([f"✕ ほか {len(bad) - 5} 件"] if len(bad) > 5 else [])
        text += ["⚠ " + t for t in list(warn)[:5]] \
            + ([f"⚠ ほか {len(warn) - 5} 件"] if len(warn) > 5 else [])
        self.status.setText("\n".join(text) or "気になる点は見つかりませんでした"
                            "（定数の値そのものが正しいかは，帯頭との照合で確かめてください）")

    def review(self):
        """Check the form; calculate in the background if it makes a spectrum."""
        self._show_modes()
        state = self.state()
        form, bad = self.form()
        cfg = None
        if not bad:
            try:
                cfg = molcards.build(form, self.base)
            except ValueError as exc:
                bad = [str(exc)]
        warn = []
        if cfg is not None:
            bad, warn = molcards.check(cfg)
        if bad:
            self.save_btn.setEnabled(False)
            self.facts.clear()
            self.show_status(bad, warn)
            return
        self.show_facts(cfg)
        named = bool(form["name"].strip())          # needed for saving only
        bad = [] if named else ["カードの名前を入れてください（保存に必要です）"]
        if self.failure and self.failure[0] == state:
            self.show_status([self.failure[1]] + bad, warn)
            return
        if self.result and self.result[0] == state:
            self.show_status(bad, warn + self.result[3])
            self.save_btn.setEnabled(named)
            return
        self.show_status(bad, warn)
        if self.worker is not None:                 # on_finished comes back here
            return
        self.status.setText("計算しています…\n" + self.status.text())
        from .gui import TaskWorker

        def work():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                rows = compute_rows(cfg, "B")[1]
            if not rows:
                raise ValueError("線が 1 本も得られませんでした")
            L = LineArrays(rows)
            notes = sorted({str(q.message) for q in caught if q.category is UserWarning})
            return state, molcards.finish(cfg, L), L, notes
        self.worker = TaskWorker(work, self)
        self.worker.state = state
        self.worker.finished_ok.connect(self.on_lines)
        self.worker.failed.connect(self.on_failed)
        self.worker.finished.connect(self.on_finished)
        self.worker.start()

    def on_lines(self, result):
        self.result, self.failure = result, None
        self.draw()

    def on_failed(self, message, _trace):
        self.failure = (self.worker.state, f"計算できません：{message}")

    def on_finished(self):
        self.worker.deleteLater()
        self.worker = None
        self.review()                               # again if the form has changed since
        if self.worker is None:
            self.calculated.emit()

    def show_facts(self, cfg):
        mol, up, lo = molcards._states(cfg)
        o = molcards.origins(cfg)
        t = [f"ν₀₀ = {o['zero-line']:.2f} cm⁻¹（零線）"
             + (f"，{o['hill-van-vleck']:.2f} cm⁻¹（Hill–Van Vleck）"
                if abs(o["zero-line"] - o["hill-van-vleck"]) > 0.005 else "")]
        t.append("，".join(f"r_e({q.name}) = {molcards.r_e(q, mol.reduced_mass):.4f} Å" for q in (up, lo))
                 + f"，T_e({up.name}) = {up.equilibrium.get('Te', 0.0):.2f} cm⁻¹")
        self.facts.setText("\n".join(t) + "\n（文献の表の ν₀₀ と r_e に合うかを確かめてください）")

    def draw(self):
        _, cfg, L, _ = self.result
        sim, sp = cfg["simulation"], cfg["simulation"]["spectrum"]
        lo, hi = sp.get("range") or (L.pos[sp["axis"]].min(), L.pos[sp["axis"]].max())
        width = max(sp["fwhm"], (hi - lo) / 2000)      # visible on the small plot
        y = L.intensity("emission", sim["T_rot"], sim["T_vib"])
        x, y = convolve_lines(L.pos[sp["axis"]], y, lo, hi, width / 5, "gaussian", width)
        self.curve.setData(x, y / (y.max() or 1.0))
        self.plot.setLabel("bottom", {"wavelength_air": "空気中の波長 (nm)", "wavelength_vac":
                                      "真空波長 (nm)", "wavenumber": "波数 (cm⁻¹)"}[sp["axis"]])
        self.plot.setXRange(lo, hi, padding=0)
        self.plot.setYRange(0, 1.05, padding=0)
        if self.auto.isChecked():
            for w, q in ((self.lo, lo), (self.hi, hi)):
                with QtCore.QSignalBlocker(w):
                    w.setText(f"{q:g}")
            self.result = (self.state(), *self.result[1:]) if self.result[0] != self.state() \
                and self._same_but_range(self.result[0]) else self.result
        rows = molcards.compare_heads(cfg, L)
        for q in self.ticks:
            self.plot.removeItem(q)
        self.ticks = []
        edge = 0
        with QtCore.QSignalBlocker(self.heads.model()):
            left = list(rows)
            for r in range(self.heads.rowCount()):
                filled = any(self._get(self.heads, r, c) for c in range(3))
                h = left.pop(0) if filled and left else None
                a = b = ""
                if h and h["computed"] is None:
                    a = "計算なし"
                elif h:
                    edge += not h["turned"]
                    a = f"{h['computed']:.3f}" + ("" if h["turned"] else " ?")
                    b = f"{h['difference']:+.3f}"
                for c, t in ((3, a), (4, b)):
                    it = W.QTableWidgetItem(t)
                    it.setFlags(Qt.ItemFlag.ItemIsEnabled)
                    self.heads.setItem(r, c, it)
                if h and sp["axis"] != "wavenumber":
                    q = pg.InfiniteLine(h["wavelength"], pen=pg.mkPen(self.main.colors["meas"], width=1,
                                                                      style=Qt.PenStyle.DashLine))
                    self.plot.addItem(q)
                    self.ticks.append(q)
        self.heads.viewport().update()
        s = molcards.head_summary(rows)
        text = []
        if s:
            text.append(f"{s['n']} 本：ずれの rms {s['rms']:.3f} nm，最大 {s['max']:.3f} nm")
            if s["n"] >= 2 and abs(s["mean_cm"]) > 3 * s["scatter_cm"] and s["rms"] > 0.02:
                text.append(f"どの帯も同じ向きに約 {s['mean_cm']:+.1f} cm⁻¹ ずれています．"
                            "T_e か ν₀₀（とその定義）を確かめてください．")
        if edge:
            text.append("? の付いた帯は，計算した J の範囲では帯頭ができていません（J の上限を確かめてください）．")
        self.head_info.setText("\n".join(text))

    def _same_but_range(self, state):
        a, b = json.loads(state), json.loads(self.state())
        for q in (a, b):
            q[0][8:10] = ["", ""]                   # the two fields of the range
        return a == b

    # ------------------------------------------------------------ save and close
    def save(self, *_):
        if not self.name.text().strip() or not self.result or self.result[0] != self.state():
            self.timer.stop()
            self.review()
            return
        try:
            new = cards.save(self.result[1], self.key)
        except (OSError, ValueError, KeyError) as exc:
            self.main.error("カードを保存できません", str(exc))
            return
        self.start = self.state()
        self.saved.emit(self.key, new)
        self.accept()

    def dirty(self):
        return self.state() != self.start and not self._same_but_range(self.start)

    def reject(self):
        if self.dirty():
            B = W.QMessageBox.StandardButton
            if W.QMessageBox.question(self, "分子カード", "保存していない変更があります．閉じますか．",
                                      B.Yes | B.No, B.No) != B.Yes:
                return
        super().reject()

    def done(self, r):
        self.timer.stop()
        if self.worker is not None:                 # a few seconds at most
            self.worker.finished.disconnect(self.on_finished)
            self.worker.wait()
            self.worker = None
        super().done(r)

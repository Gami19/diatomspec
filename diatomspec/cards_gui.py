"""Card window of the GUI: the emission systems as cards that can be put in use or taken
out, and the editor of the user's atomic cards (diatomspec.cards; molecules: molcards_gui)."""
from __future__ import annotations

import copy
import pathlib

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets as W

from . import cards, systems
from .fit import LineArrays

Qt = QtCore.Qt
CARD_WIDTH = 250
BAR = (200.0, 1100.0)                    # nm shown by the small range bar of a card
SHOW = [("all", "すべて"), ("molecule", "分子"), ("atom", "原子・イオン"), ("user", "自作"),
        ("off", "取り外したもの")]
ACCENT = {"dark": {"molecule": "#5f87ad", "atom": "#8d7fae", "user": "#b39b62"},
          "light": {"molecule": "#4a7199", "atom": "#73649a", "user": "#94793a"}}


def range_nm(info):
    """Range of a system in nm, or None."""
    r = info["range"]
    if not r or r[0] <= 0:
        return None
    return (1e7 / r[1], 1e7 / r[0]) if info["axis"] == "wavenumber" else r


class RangeBar(W.QWidget):
    """Where the system lies between 200 and 1100 nm."""
    def __init__(self, rng, color, back):
        super().__init__()
        self.rng, self.color, self.back = rng, color, back
        self.setFixedHeight(5)
        self.setToolTip(f"{BAR[0]:g}～{BAR[1]:g} nm の中での位置")

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        w = self.width()
        p.fillRect(0, 1, w, 3, QtGui.QColor(self.back))
        if self.rng:
            a, b = ((min(max(q, BAR[0]), BAR[1]) - BAR[0]) / (BAR[1] - BAR[0]) * w for q in self.rng)
            p.fillRect(QtCore.QRectF(min(a, w - 3), 0, max(3.0, b - a), 5), QtGui.QColor(self.color))


class Card(W.QFrame):
    """One system."""
    def __init__(self, window, info):
        super().__init__()
        self.window_, self.info = window, info
        c, theme = window.main.colors, window.main.theme
        group = "user" if info["user"] else info["kind"]
        accent = ACCENT[theme][group]
        on = info["enabled"]
        self.setObjectName("card")
        self.setFixedSize(CARD_WIDTH, 112)
        self.setStyleSheet(
            f"#card {{background: {c['alt'] if on else c['window']}; border: 1px solid {c['zero']};"
            f" border-left: 4px solid {accent if on else c['zero']}; border-radius: 5px;"
            f" border-top-left-radius: 0; border-bottom-left-radius: 0;}}"
            f"#name {{font-weight: 600; color: {c['fore'] if on else c['faint']};}}"
            f"#info {{color: {c['faint']};}}")
        self.name = W.QLabel()
        self.name.setObjectName("name")
        self.name.setText(self.name.fontMetrics().elidedText(
            info["name"], Qt.TextElideMode.ElideRight, CARD_WIDTH - 40))
        rng = range_nm(info)
        kind = {"molecule": "分子", "atom": "原子・イオン"}[info["kind"]]
        text = ("自作・" if info["user"] else "") + kind
        if rng:
            text += f"　{rng[0]:.0f}–{rng[1]:.0f} nm"
        line = W.QLabel(text)
        line.setObjectName("info")
        src = info["source"] or info["note"] or info["validation"]
        source = W.QLabel()
        source.setObjectName("info")
        source.setText(source.fontMetrics().elidedText(
            src or "出典の記録なし", Qt.TextElideMode.ElideRight, CARD_WIDTH - 30))
        self.use = W.QCheckBox("使う")
        self.use.setChecked(on)
        self.use.setToolTip("外すと，計算・フィット・同定の一覧に出なくなります（データは残ります）")
        self.use.toggled.connect(lambda v: window.set_enabled([info["key"]], v))
        self.more = W.QToolButton()
        self.more.setText("操作 ▾")
        self.more.setAutoRaise(True)
        self.more.clicked.connect(lambda *_: self.menu().exec(
            self.more.mapToGlobal(QtCore.QPoint(0, self.more.height()))))
        tip = [info["name"], f"名前（コマンド用）：{info['key']}"]
        for head, k in (("出典", "source"), ("メモ", "note"), ("検証", "validation")):
            if info[k]:
                tip.append(f"{head}：{info[k]}")
        self.setToolTip("\n".join(tip))
        v = W.QVBoxLayout(self)
        v.setContentsMargins(10, 7, 8, 5)
        v.setSpacing(3)
        v.addWidget(self.name)
        v.addWidget(line)
        v.addWidget(source)
        v.addWidget(RangeBar(rng, accent if on else c["faint"], c["zero"]))
        h = W.QHBoxLayout()
        h.addWidget(self.use)
        h.addStretch(1)
        h.addWidget(self.more)
        v.addLayout(h)

    def menu(self):
        m, w, i = W.QMenu(self), self.window_, self.info
        m.addAction("「計算」で開く", lambda: w.open_card(i["key"]))
        if i["user"]:
            m.addAction("編集…", lambda: w.edit_card(i["key"]))
        m.addAction("複製して編集…", lambda: w.copy_card(i["key"]))
        m.addAction("ファイルに書き出す…", lambda: w.export_card(i["key"]))
        if i["user"]:
            m.addSeparator()
            m.addAction("削除…", lambda: w.delete_card(i["key"]))
        return m

    def contextMenuEvent(self, e):
        self.menu().exec(e.globalPos())

    def mouseDoubleClickEvent(self, _):
        self.window_.open_card(self.info["key"])


class CardWindow(W.QDialog):
    """All systems as cards."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("発光系のカード")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.resize(4 * (CARD_WIDTH + 8) + 70, 700)
        self.search = W.QLineEdit()
        self.search.setPlaceholderText("絞り込み（例：N2，Ar，出典の語）")
        self.search.setClearButtonEnabled(True)
        self.show_box = W.QComboBox()
        for k, t in SHOW:
            self.show_box.addItem(t, k)
        self.new_btn = W.QPushButton("新しい原子カード…")
        self.new_mol_btn = W.QPushButton("新しい分子カード…")
        self.import_btn = W.QPushButton("カードを読み込む…")
        self.import_btn.setToolTip("書き出したカードや，diatomspec の入力ファイル（TOML）を登録します")
        self.on_btn = W.QPushButton("表示中をすべて使う")
        self.off_btn = W.QPushButton("表示中をすべて外す")
        self.folder_btn = W.QPushButton("保存場所を開く")
        self.info = W.QLabel()
        self.info.setWordWrap(True)
        self.panel = W.QWidget()
        self.grid = W.QGridLayout(self.panel)
        self.grid.setSpacing(8)
        self.grid.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.area = W.QScrollArea()
        self.area.setWidgetResizable(True)
        self.area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.area.setWidget(self.panel)
        v = W.QVBoxLayout(self)
        h = W.QHBoxLayout()
        h.addWidget(self.search, 1)
        h.addWidget(self.show_box)
        h.addWidget(self.new_btn)
        h.addWidget(self.new_mol_btn)
        h.addWidget(self.import_btn)
        v.addLayout(h)
        v.addWidget(self.area, 1)
        h = W.QHBoxLayout()
        h.addWidget(self.info, 1)
        for b in (self.on_btn, self.off_btn, self.folder_btn):
            h.addWidget(b)
        v.addLayout(h)
        for b in self.findChildren(W.QPushButton):
            b.setAutoDefault(False)
        self.cards, self.columns = [], 0
        self.search.textChanged.connect(self.arrange)
        self.show_box.currentIndexChanged.connect(self.arrange)
        self.new_btn.clicked.connect(self.new_card)
        self.new_mol_btn.clicked.connect(self.new_molecule)
        self.import_btn.clicked.connect(self.import_cards)
        self.on_btn.clicked.connect(lambda *_: self.set_enabled(self.shown(), True))
        self.off_btn.clicked.connect(lambda *_: self.set_enabled(self.shown(), False))
        self.folder_btn.clicked.connect(self.open_folder)
        self.rebuild()
        self.area.viewport().installEventFilter(self)

    # ------------------------------------------------------------ cards
    def rebuild(self, *_):
        """Make the cards anew from the files; keeps the scroll position."""
        pos = self.area.verticalScrollBar().value()
        for w in self.cards:
            self.grid.removeWidget(w)
            w.hide()
            w.deleteLater()                       # its own signal may be running
        self.broken = []
        lst = systems.list_systems(self.broken)
        lst.sort(key=lambda d: not d["user"])                 # the user's cards first
        self.cards = [Card(self, d) for d in lst]
        self.arrange()
        QtCore.QTimer.singleShot(0, self, lambda: self.area.verticalScrollBar().setValue(pos))

    def matches(self, d):
        show = self.show_box.currentData()
        if show == "user" and not d["user"] or show == "off" and d["enabled"] \
                or show in ("molecule", "atom") and d["kind"] != show:
            return False
        hay = " ".join((d["name"], d["key"], d["molecule"], d["source"], d["note"])).lower()
        return all(w in hay for w in self.search.text().lower().split())

    def shown(self):
        return [w.info["key"] for w in self.cards if self.matches(w.info)]

    def arrange(self, *_):
        self.columns = self.fitting()
        n = 0
        for w in self.cards:
            self.grid.removeWidget(w)
            ok = self.matches(w.info)
            if ok:
                self.grid.addWidget(w, n // self.columns, n % self.columns)
                n += 1
            w.setVisible(ok)
        off = sum(not w.info["enabled"] for w in self.cards)
        own = sum(w.info["user"] for w in self.cards)
        text = f"{n} 枚を表示（全 {len(self.cards)} 枚，自作 {own} 枚，取り外し {off} 枚）"
        if self.broken:
            text += "\n読めないカード：" + "，".join(f"{p.name}（{m}）" for p, m in self.broken[:3])
        self.info.setText(text)
        for b in (self.on_btn, self.off_btn):
            b.setEnabled(n > 0)

    def fitting(self):
        """Number of cards side by side."""
        m = self.grid.contentsMargins()
        w = self.area.viewport().width() - m.left() - m.right()
        return max(1, (w + self.grid.spacing()) // (CARD_WIDTH + self.grid.spacing()))

    def eventFilter(self, obj, e):
        if e.type() == QtCore.QEvent.Type.Resize and self.fitting() != self.columns:
            self.arrange()
        return super().eventFilter(obj, e)

    # ------------------------------------------------------------ actions
    def changed(self, renamed=None):
        """The cards have changed: refresh them and the lists of the main window."""
        self.rebuild()
        self.main.refresh_systems(renamed)

    def attempt(self, title, work):
        """work(); shows its error. True if it went well."""
        try:
            work()
            return True
        except (OSError, ValueError, KeyError) as exc:
            self.main.error(title, str(exc.args[0]) if isinstance(exc, KeyError) else str(exc))
            return False

    def set_enabled(self, keys, on):
        self.attempt("カードの切り替え", lambda: cards.set_enabled(keys, on))
        self.changed()

    def open_card(self, key):
        self.main.open_system(key)
        self.main.raise_()

    def editor(self, cfg, key=None, molecule=False):
        """The editor for a configuration (None: an empty one), or None if it cannot show it."""
        if molecule or cfg is not None and "atom" not in cfg:
            from .molcards_gui import MoleculeEditor
            try:
                d = MoleculeEditor(self.main, cfg, key, self)
            except ValueError as exc:
                self.main.error("分子カード", str(exc))
                return None
        else:
            d = AtomEditor(self.main, cfg, key, self)
        d.saved.connect(self.on_saved)
        d.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        d.open()
        return d

    def on_saved(self, old, new):
        self.changed((old, new) if old and old != new else None)
        self.main.statusBar().showMessage("カードを保存しました")

    def new_card(self, *_):
        return self.editor(None)

    def new_molecule(self, *_):
        return self.editor(None, molecule=True)

    def edit_card(self, key):
        got = {}
        if self.attempt("カードの編集", lambda: got.update(cfg=systems.load_system(key))):
            return self.editor(cards.embed_lines(got["cfg"]), key)

    def copy_card(self, key):
        got = {}
        if not self.attempt("カードの複製", lambda: got.update(cfg=systems.load_system(key))):
            return None
        cfg = cards.embed_lines(got["cfg"])
        s = cfg["system"]
        if not cards.is_user(key):
            s["source"] = ("NIST Atomic Spectra Database" if "atom" in cfg
                           else s.get("source") or key) + "（内蔵のカードを複製）"
            s.pop("validation", None)
        s["name"] = f"{s.get('name', '')} の複製"
        return self.editor(cfg)

    def import_cards(self, *_):
        ps, _ = W.QFileDialog.getOpenFileNames(self, "カードを読み込む", "", "カード (*.toml)")
        if ps:
            self.import_files(ps)

    def import_files(self, paths):
        done, bad = [], []
        for p in paths:
            try:
                done.append(cards.import_card(p))
            except (OSError, ValueError) as exc:
                bad.append(f"{pathlib.Path(p).name}：{exc}")
        if done:
            self.changed()
            self.main.statusBar().showMessage(f"{len(done)} 枚のカードを登録しました")
        if bad:
            self.main.error("読み込めないカードがあります", "\n".join(bad))
        return done

    def export_card(self, key):
        p, _ = W.QFileDialog.getSaveFileName(self, "カードを書き出す", f"{key}.toml", "カード (*.toml)")
        if p and self.attempt("カードの書き出し", lambda: cards.export_card(key, p)):
            self.main.statusBar().showMessage(f"保存しました：{p}")

    def delete_card(self, key):
        name = next((w.info["name"] for w in self.cards if w.info["key"] == key), key)
        ok = W.QMessageBox.question(self, "カードの削除", f"「{name}」を削除しますか．\n"
                                    "ファイルはごみ箱に移します．") == W.QMessageBox.StandardButton.Yes
        if ok:
            self.remove(key)

    def remove(self, key):
        def trash(p):
            if not QtCore.QFile.moveToTrash(str(p)):
                raise OSError("ごみ箱に移せませんでした．削除していません．")
        if self.attempt("カードの削除", lambda: cards.delete(key, trash)):
            self.changed()

    def open_folder(self, *_):
        def work():
            cards.folder().mkdir(parents=True, exist_ok=True)
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(cards.folder())))
        self.attempt("保存場所", work)


# ---------------------------------------------------------------- editor of atomic cards
class LineTable(W.QTableWidget):
    """Table of lines; Ctrl+V pastes cells, or a whole table with a heading row."""
    pasted = QtCore.Signal(dict)
    read_tables = True                              # look for a heading row in what is pasted

    def keyPressEvent(self, e):
        if e.matches(QtGui.QKeySequence.StandardKey.Paste):
            self.paste(W.QApplication.clipboard().text())
        elif e.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            for it in self.selectedItems():
                it.setText("")
        else:
            super().keyPressEvent(e)

    def paste(self, text):
        rows = [r.split("\t") for r in text.rstrip("\r\n").splitlines()]
        if not rows:
            return
        if len(rows) > 1 and self.read_tables:
            try:
                t = cards.parse_table(text)
                if t["header"]:
                    self.pasted.emit(t)
                    return
            except ValueError:
                pass
        r0, c0 = max(0, self.currentRow()), max(0, self.currentColumn())
        with QtCore.QSignalBlocker(self):
            self.setRowCount(max(self.rowCount(), r0 + len(rows)))
            for i, r in enumerate(rows):
                for j, t in enumerate(r[:self.columnCount() - c0]):
                    self.setItem(r0 + i, c0 + j, W.QTableWidgetItem(t.strip()))
        self.model().dataChanged.emit(self.model().index(0, 0),
                                      self.model().index(self.rowCount() - 1, self.columnCount() - 1))


class AtomEditor(W.QDialog):
    """New atomic card (cfg None), a copy (key None) or a card of the user (key)."""
    saved = QtCore.Signal(object, str)              # old key or None, new key

    def __init__(self, main, cfg=None, key=None, parent=None):
        super().__init__(parent or main)
        self.main, self.key = main, key
        self.base = copy.deepcopy(cfg)
        self.setWindowTitle("原子カードの編集" if key else "新しい原子カード")
        self.resize(900, 700)
        self.name, self.species = W.QLineEdit(), W.QLineEdit()
        self.name.setPlaceholderText("例：Ar I（自分のランプ）")
        self.species.setPlaceholderText("例：Ar I")
        self.source, self.note = W.QLineEdit(), W.QLineEdit()
        self.source.setPlaceholderText("例：NIST ASD，論文，装置の説明書")
        self.medium, self.unit, self.mode = W.QComboBox(), W.QComboBox(), W.QComboBox()
        for k, t in cards.MEDIA.items():
            self.medium.addItem(t, k)
        for k, t in cards.ENERGY_UNITS.items():
            self.unit.addItem(t, k)
        for w in (self.medium, self.unit):
            w.setToolTip("表の数字の読み方を選びます．選び直しても，表の数字は変わりません．")
        self.mode.addItem("登録した相対強度", "nist")
        self.mode.addItem("励起温度から計算（A 係数，E_k，g_k が必要）", "boltzmann")
        self.temp = W.QSpinBox()
        self.temp.setRange(300, 60000)
        self.temp.setSingleStep(500)
        self.temp.setSuffix(" K")
        self.temp.setValue(10000)
        self.table = LineTable(0, len(cards.FIELDS))
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.horizontalHeader().setSectionResizeMode(len(cards.FIELDS) - 1,
                                                           W.QHeaderView.ResizeMode.Stretch)
        self.add_btn = W.QPushButton("行を追加")
        self.del_btn = W.QPushButton("選んだ行を削除")
        self.csv_btn = W.QPushButton("CSV から読み込む…")
        self.csv_btn.setToolTip("見出しのある表（NIST ASD の出力も可）は，列を名前で見分けます．\n"
                                "見出しがなければ，波長，相対強度，A，E_k，g_k，E_i の順とみなします．")
        self.hint = W.QLabel("表計算ソフトの表は，コピーして Ctrl+V で貼り付けられます．")
        self.plot = pg.PlotWidget()
        self.plot.setMinimumHeight(130)
        self.plot.setLabel("left", "相対強度")
        self.plot.setMouseEnabled(y=False)
        c = main.colors
        self.plot.setBackground(c["back"])
        for side in ("left", "bottom"):
            self.plot.getAxis(side).setPen(c["fore"])
            self.plot.getAxis(side).setTextPen(c["fore"])
        self.sticks = pg.PlotDataItem(pen=pg.mkPen(c["sim"], width=1), connect="pairs")
        self.plot.addItem(self.sticks)
        self.status = W.QLabel()
        self.status.setWordWrap(True)
        self.buttons = W.QDialogButtonBox()
        self.save_btn = self.buttons.addButton("保存", W.QDialogButtonBox.ButtonRole.AcceptRole)
        self.buttons.addButton("やめる", W.QDialogButtonBox.ButtonRole.RejectRole)

        g = W.QGridLayout()
        for r, (a, wa, b, wb) in enumerate((
                ("名前", self.name, "原子・イオン", self.species),
                ("出典", self.source, "メモ", self.note),
                ("波長", self.medium, "エネルギーの単位", self.unit),
                ("相対強度", self.mode, "励起温度の初期値", self.temp))):
            for col, x in ((0, W.QLabel(a)), (1, wa), (2, W.QLabel(b)), (3, wb)):
                g.addWidget(x, r, col)
        g.setColumnStretch(1, 3)
        g.setColumnStretch(3, 2)
        h = W.QHBoxLayout()
        for b in (self.add_btn, self.del_btn, self.csv_btn):
            b.setAutoDefault(False)
            h.addWidget(b)
        h.addWidget(self.hint, 1)
        split = W.QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.table)
        split.addWidget(self.plot)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        v = W.QVBoxLayout(self)
        v.addLayout(g)
        v.addLayout(h)
        v.addWidget(split, 1)
        v.addWidget(self.status)
        v.addWidget(self.buttons)
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(200)
        self.timer.timeout.connect(self.review)

        if cfg is not None:
            s, a = cfg.get("system", {}), cfg["atom"]
            self.name.setText(s.get("name", ""))
            self.species.setText(a.get("species", ""))
            self.source.setText(s.get("source", ""))
            self.note.setText(s.get("note", ""))
            for w, v_ in ((self.medium, a.get("wavelength", "air")),
                          (self.unit, a.get("energy_unit", "cm-1")),
                          (self.mode, a.get("intensity", "boltzmann"))):
                w.setCurrentIndex(max(0, w.findData(v_)))
            self.temp.setValue(int(cfg["simulation"].get("T_rot", 10000)))
            self.set_lines(a["lines"])
        else:
            self.table.setRowCount(5)
        self.heads()
        for w in (self.name, self.species, self.source, self.note):
            w.textEdited.connect(self.edited)
        for w in (self.medium, self.unit, self.mode):
            w.currentIndexChanged.connect(self.edited)
        self.temp.valueChanged.connect(self.edited)
        self.table.model().dataChanged.connect(self.edited)
        self.table.pasted.connect(self.take_table)
        self.add_btn.clicked.connect(self.add_row)
        self.del_btn.clicked.connect(self.delete_rows)
        self.csv_btn.clicked.connect(self.open_csv)
        self.buttons.accepted.connect(self.save)
        self.buttons.rejected.connect(self.reject)
        self.dirty = False
        self.review()

    # ------------------------------------------------------------ table
    def heads(self):
        u = cards.ENERGY_UNITS[self.unit.currentData()]
        self.table.setHorizontalHeaderLabels(
            [f"{'真空' if self.medium.currentData() == 'vacuum' else '空気中'}の波長 (nm)", "相対強度",
             "A 係数 (s⁻¹)", f"E_k 上準位 ({u})", "g_k 上準位", f"E_i 下準位 ({u})", "遷移・メモ"])

    def set_lines(self, lines, append=False):
        """Fill the table; append: after the rows that are not empty."""
        old = [r for r in self.texts() if any(r)] if append else []
        new = [["" if q.get(k) is None else q[k] if k == "label" else f"{q[k]:.12g}"
                for k in cards.FIELDS] for q in lines]
        self.table.setUpdatesEnabled(False)
        with QtCore.QSignalBlocker(self.table), QtCore.QSignalBlocker(self.table.model()):
            self.table.clearContents()
        self.table.setRowCount(len(old) + len(new))
        with QtCore.QSignalBlocker(self.table.model()):
            for i, r in enumerate(old + new):
                for j, t in enumerate(r):
                    self.table.setItem(i, j, W.QTableWidgetItem(str(t)))
        self.table.setUpdatesEnabled(True)
        self.table.viewport().update()

    def texts(self):
        t = self.table
        return [[t.item(i, j).text().strip() if t.item(i, j) else ""
                 for j in range(t.columnCount())] for i in range(t.rowCount())]

    def lines(self):
        """(lines, problems) of the table; empty rows are left out."""
        out, bad = [], []
        for i, r in enumerate(self.texts(), 1):
            if not any(r):
                continue
            q = {}
            for k, t in zip(cards.FIELDS, r):
                if k == "label":
                    q[k] = t
                elif t:
                    try:
                        q[k] = float(t)
                    except ValueError:
                        bad.append(f"表の {i} 行目：「{t}」を数字として読めません")
            if "wavelength" not in q and not bad:
                bad.append(f"表の {i} 行目：波長がありません")
            out.append(q)
        return out, bad

    def add_row(self, *_):
        n = self.table.rowCount()
        self.table.setRowCount(n + 1)
        self.table.setCurrentCell(n, 0)
        self.table.setFocus()

    def delete_rows(self, *_):
        for r in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(r)
        self.edited()

    def open_csv(self, *_):
        p, _ = W.QFileDialog.getOpenFileName(self, "線の表を読み込む", "",
                                             "表 (*.csv *.tsv *.txt);;すべて (*)")
        if p:
            self.load_csv(p)

    def load_csv(self, path):
        try:
            t = cards.read_table(path)
        except (OSError, ValueError) as exc:
            self.main.error("線の表を読めません", str(exc))
            return
        if not self.source.text():
            self.source.setText(pathlib.Path(path).name)
        self.take_table(t)

    def take_table(self, t):
        """Add the lines of a table that was read (cards.parse_table)."""
        have = bool(self.lines()[0])
        now = (self.medium.currentData(), self.unit.currentData())
        if t["header"] and have and now != (t["wavelength"], t["energy_unit"]):
            self.main.error("線の表", "読み込む表と今の表で，波長の種類かエネルギーの単位が違うので，"
                            "追加しませんでした．今の表の設定をそろえてください．")
            return
        if t["header"]:
            self.medium.setCurrentIndex(self.medium.findData(t["wavelength"]))
            self.unit.setCurrentIndex(self.unit.findData(t["energy_unit"]))
        self.set_lines(t["lines"], append=True)
        if not have:                                # the way of the intensities that fits
            n = [len(cards.usable(t["lines"], m)) for m in ("boltzmann", "nist")]
            self.mode.setCurrentIndex(self.mode.findData("boltzmann" if n[0] and n[0] >= n[1]
                                                         else "nist"))
        self.hint.setText(f"{len(t['lines'])} 本を読みました"
                          + (f"（波長のない {t['skipped']} 行は飛ばしました）" if t["skipped"] else "")
                          + ("" if t["header"] else "．見出しがないので，列は左から順に割り当てました"))
        self.edited()

    # ------------------------------------------------------------ check and save
    def edited(self, *_):
        self.dirty = True
        self.heads()
        self.timer.start()

    def config(self):
        """(configuration, problems, warnings) of what is in the window."""
        lines, bad = self.lines()
        fwhm = 0.1
        if self.base is not None:
            fwhm = self.base["simulation"].get("spectrum", {}).get("fwhm", fwhm)
        cfg = cards.new_atom(self.name.text(), self.species.text(), lines,
                             wavelength=self.medium.currentData(), energy_unit=self.unit.currentData(),
                             intensity=self.mode.currentData(), T=self.temp.value(), fwhm=fwhm,
                             source=self.source.text(), note=self.note.text())
        warn = []
        if not bad:
            bad, warn = cards.check_lines(cfg["atom"])
        if not self.name.text().strip():
            bad = ["カードの名前を入れてください"] + bad
        return cfg, bad, warn

    def review(self):
        """Show the problems and the sticks."""
        self.temp.setEnabled(self.mode.currentData() == "boltzmann")
        cfg, bad, warn = self.config()
        text = ["✕ " + t for t in bad[:4]] + ([f"✕ ほか {len(bad) - 4} 件"] if len(bad) > 4 else [])
        text += ["⚠ " + t for t in warn[:4]] + ([f"⚠ ほか {len(warn) - 4} 件"] if len(warn) > 4 else [])
        n = len(cfg["atom"]["lines"])
        self.status.setText("\n".join(text) or f"{n} 本の線をすべて使えます")
        self.save_btn.setEnabled(not bad)
        x = y = np.zeros(0)
        if n and not [b for b in bad if "名前" not in b]:
            from .atoms import atom_rows
            rows = atom_rows(cfg)
            if rows:
                L = LineArrays(rows)
                p = L.pos[cfg["simulation"]["spectrum"]["axis"]]
                i = L.intensity("emission", float(self.temp.value()))
                x, y = np.repeat(p, 2), np.zeros(2 * len(p))
                y[1::2] = i / (i.max() or 1.0)
        self.sticks.setData(x, y)
        self.plot.setLabel("bottom", "波長 (nm)")
        if len(x):
            self.plot.setXRange(*cards.spectral_range([{"wavelength": q} for q in x[::2]]), padding=0)
            self.plot.setYRange(0, 1.05, padding=0)
        return bad

    def save(self, *_):
        self.timer.stop()
        if self.review():
            return
        cfg = self.config()[0]
        try:
            new = cards.save(cfg, self.key)
        except (OSError, ValueError, KeyError) as exc:
            self.main.error("カードを保存できません", str(exc))
            return
        self.dirty = False
        self.saved.emit(self.key, new)
        self.accept()

    def reject(self):
        if self.dirty and self.lines()[0]:
            B = W.QMessageBox.StandardButton
            if W.QMessageBox.question(self, "原子カード", "保存していない変更があります．閉じますか．",
                                      B.Yes | B.No, B.No) != B.Yes:
                return
        super().reject()

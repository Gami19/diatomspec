"""Choosing emission systems: one window for the calculation (one system), the fit and the
identification (several), with a search, the elements and the measured range as filters,
and the favourites and the systems used last on top."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets as W

from . import cards, systems
from .cards_gui import ACCENT, BAR
from .identify import short_name

Qt = QtCore.Qt
KEY, INFO = Qt.ItemDataRole.UserRole, Qt.ItemDataRole.UserRole + 1
FILE = ""                               # key of the opened input file
STAR = 30                               # px at the right end of a row
STRIP = 130                             # px of the drawing of the range
ORDER = "H He B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Ti Cr Mn Fe Cu Br Kr I Xe W Hg".split()
WORDS = {"H2": "水素", "N2": "窒素", "N2+": "窒素", "O2": "酸素", "O2+": "酸素", "CO": "一酸化炭素",
         "CO+": "一酸化炭素", "NO": "一酸化窒素", "CN": "シアン", "C2": "炭素", "OH": "ヒドロキシ 水酸"}


def formula(info) -> str:
    """'N2+' of N2p_FNS, 'Ar I' of Ar_I; the name of the molecule or species of a card."""
    if info["user"]:
        return info["molecule"]
    name = short_name(info["key"])
    return name if info["kind"] == "atom" else name.split(" ")[0]


def rank(info, text: str):
    """How well a system fits the search text (0 best), or None if it does not."""
    words = text.lower().replace("₂", "2").split()
    if not words:
        return 0
    f = formula(info).lower()
    hay = " ".join((info["name"], info["key"], short_name(info["key"]), info["molecule"], f,
                    WORDS.get(formula(info), ""), "自作" if info["user"] else "",
                    "原子 atom" if info["kind"] == "atom" else "分子")).lower()
    if not all(w in hay for w in words):
        return None
    t = " ".join(words)
    return 0 if f == t or f.split(" ")[0] == t else 1 if f.startswith(t) else 2


def in_range(info, rng) -> bool:
    return any(a <= rng[1] and b >= rng[0] for a, b in info["nm"])


def made_of(info, chosen) -> bool:
    """Every element of the system is among the chosen ones."""
    return bool(info["elements"]) and set(info["elements"]) <= set(chosen)


class RowPainter(W.QStyledItemDelegate):
    """Name, where the system emits between 200 and 1100 nm, and the star."""
    def __init__(self, picker):
        super().__init__(picker)
        self.p = picker

    def paint(self, painter, option, index):
        info = index.data(INFO)
        opt = W.QStyleOptionViewItem(option)
        full = QtCore.QRect(option.rect)
        if info is None or not info["key"]:
            super().paint(painter, opt, index)
            return
        self.initStyleOption(opt, index)
        style = opt.widget.style()
        style.drawPrimitive(W.QStyle.PrimitiveElement.PE_PanelItemViewItem, opt, painter, opt.widget)
        opt.rect = full.adjusted(0, 0, -STAR - STRIP - 14, 0)
        opt.state &= ~(W.QStyle.StateFlag.State_Selected | W.QStyle.StateFlag.State_HasFocus)
        opt.backgroundBrush = QtGui.QBrush()
        if option.state & W.QStyle.StateFlag.State_Selected:
            opt.palette.setColor(QtGui.QPalette.ColorRole.Text, QtGui.QColor("#ffffff"))
        style.drawControl(W.QStyle.ControlElement.CE_ItemViewItem, opt, painter, opt.widget)
        main = self.p.main
        x0, y = full.right() - STAR - STRIP, full.center().y()
        scale = STRIP / (BAR[1] - BAR[0])

        def px(nm):
            return (min(max(nm, BAR[0]), BAR[1]) - BAR[0]) * scale
        painter.save()
        painter.fillRect(x0, y - 1, STRIP, 3, QtGui.QColor(main.colors["zero"]))
        if self.p.measured:                       # the measured range behind the bands
            a, b = (px(q) for q in self.p.measured)
            mark = QtGui.QColor(main.colors["meas"])
            mark.setAlpha(60)
            painter.fillRect(QtCore.QRectF(x0 + a, y - 7, max(2.0, b - a), 15), mark)
        color = QtGui.QColor(ACCENT[main.theme]["user" if info["user"] else info["kind"]]).lighter(120)
        if option.state & W.QStyle.StateFlag.State_Selected:
            color = QtGui.QColor("#ffffff")
        for a, b in info["nm"]:
            if b >= BAR[0] and a <= BAR[1]:
                painter.fillRect(QtCore.QRectF(x0 + px(a), y - 3, max(1.2, px(b) - px(a)), 7), color)
        star = info["key"] in self.p.stars
        painter.setPen(QtGui.QColor(
            "#d9b44a" if star else "#ffffff" if option.state & W.QStyle.StateFlag.State_Selected
            else main.colors["faint"]))
        painter.drawText(QtCore.QRect(full.right() - STAR, full.top(), STAR, full.height()),
                         Qt.AlignmentFlag.AlignCenter, "★" if star else "☆")
        painter.restore()

    def sizeHint(self, option, index):
        s = super().sizeHint(option, index)
        s.setHeight(max(s.height(), 26))
        return s


class SystemList(W.QListWidget):
    """A click on the star marks a favourite; elsewhere it chooses the row."""
    starred = QtCore.Signal(str)
    chosen = QtCore.Signal(W.QListWidgetItem)

    def mousePressEvent(self, e):
        it = self.itemAt(e.position().toPoint())
        self.pressed_star = bool(it and it.data(KEY)
                                 and e.position().x() > self.viewport().width() - STAR)
        if self.pressed_star:
            self.starred.emit(it.data(KEY))
        else:
            super().mousePressEvent(e)

    def mouseReleaseEvent(self, e):
        if getattr(self, "pressed_star", False):
            self.pressed_star = False
            return
        it = self.itemAt(e.position().toPoint())
        if e.button() == Qt.MouseButton.LeftButton and it and it.data(KEY) is not None:
            self.chosen.emit(it)
        # the row itself is the check box: no second switching by the base class

    def mouseDoubleClickEvent(self, e):
        self.mousePressEvent(e)


class SystemPicker(W.QDialog):
    """main: the window (colours, measured range, filters kept in main.pick_filter).
    checked None: one system, `picked` emits its key.  Otherwise several: `accepted_keys`
    emits the list, `checked` are the ones chosen before."""
    picked = QtCore.Signal(str)
    accepted_keys = QtCore.Signal(list)

    def __init__(self, main, title, checked=None, current=None, file_name=None):
        super().__init__(main)
        self.main, self.current, self.file_name = main, current, file_name
        self.multi = checked is not None
        self.checked = list(dict.fromkeys(checked or []))
        self.measured = main.measured_range()
        self.setWindowTitle(title)
        self.resize(640, 640)
        self.load()
        self.search = W.QLineEdit()
        self.search.setPlaceholderText("検索（例：N2，OH，Ar，swan，窒素，自作）")
        self.search.setClearButtonEnabled(True)
        self.search.installEventFilter(self)
        self.range_box = W.QCheckBox()
        if self.measured:
            self.range_box.setText(f"実測の範囲に線がある系だけ（{self.measured[0]:.0f}–"
                                   f"{self.measured[1]:.0f} nm）")
            self.range_box.setChecked(main.pick_filter["range"])
        else:
            self.range_box.setText("実測の範囲に線がある系だけ（実測スペクトルを読み込むと使えます）")
            self.range_box.setEnabled(False)
        self.range_box.setToolTip("最も強い線の 1 % 以上の線が，範囲に 1 本でもある系を出します．\n"
                                  "温度の仮定で隠れないように，複数の温度と NIST の相対強度で判定しています．")
        self.chips = {}
        chip_row = W.QGridLayout()
        chip_row.setSpacing(4)
        have = {e for d in self.infos.values() for e in d["elements"]}
        order = [e for e in ORDER if e in have] + sorted(have - set(ORDER))
        for i, e in enumerate(order):
            b = W.QToolButton()
            b.setText(e)
            b.setCheckable(True)
            b.setMinimumWidth(36)
            b.setStyleSheet("QToolButton:checked { background: #2f6fb7; color: white;"
                            " border: 1px solid #6fa3dc; border-radius: 3px; font-weight: bold; }")
            b.setChecked(e in main.pick_filter["elements"])
            b.setToolTip("選んだ元素だけでできた系を出します（N と O なら N₂，NO，O₂，N I，O I など）")
            b.toggled.connect(self.refill)
            self.chips[e] = b
            chip_row.addWidget(b, i // 14, i % 14)
        self.clear_btn = W.QPushButton("絞り込みを解除")
        self.clear_btn.clicked.connect(self.clear_filters)
        self.list = SystemList()
        self.list.setItemDelegate(RowPainter(self))
        self.list.setVerticalScrollMode(W.QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.starred.connect(self.toggle_star)
        self.list.chosen.connect(self.on_row)
        self.list.installEventFilter(self)
        self.info = W.QLabel()
        self.info.setWordWrap(True)
        self.manage = W.QPushButton("カードの管理…")
        self.manage.setToolTip("一覧に出す系を選んだり，自分の輝線や分子を登録したりします")
        self.manage.clicked.connect(self.open_cards)
        self.all_btn = W.QPushButton("表示中をすべて選ぶ")
        self.none_btn = W.QPushButton("選択をすべて外す")
        self.ok_btn = W.QPushButton()
        self.all_btn.clicked.connect(self.check_shown)
        self.none_btn.clicked.connect(self.uncheck_all)
        self.ok_btn.clicked.connect(self.finish)
        cancel = W.QPushButton("やめる")
        cancel.clicked.connect(self.reject)
        for b in self.findChildren(W.QPushButton) + [self.manage, self.all_btn, self.none_btn,
                                                      self.ok_btn, cancel, self.clear_btn]:
            b.setAutoDefault(False)
        v = W.QVBoxLayout(self)
        v.addWidget(self.search)
        v.addLayout(chip_row)
        h = W.QHBoxLayout()
        h.addWidget(self.range_box, 1)
        h.addWidget(self.clear_btn)
        v.addLayout(h)
        v.addWidget(self.list, 1)
        v.addWidget(self.info)
        h = W.QHBoxLayout()
        h.addWidget(self.manage)
        if self.multi:
            h.addWidget(self.all_btn)
            h.addWidget(self.none_btn)
        h.addStretch(1)
        if self.multi:
            h.addWidget(self.ok_btn)
        h.addWidget(cancel)
        v.addLayout(h)
        self.search.textChanged.connect(self.refill)
        self.range_box.toggled.connect(self.refill)
        self.refill()
        self.search.setFocus()

    # ------------------------------------------------------------ data
    def load(self):
        lst = systems.list_systems()
        self.infos = {d["key"]: d for d in lst if d["enabled"] or d["key"] in self.checked
                      or d["key"] == self.current}
        self.checked = [k for k in self.checked if k in self.infos]
        self.stars = set(cards.favorites())
        self.recent = [k for k in cards.recent() if k in self.infos and k not in self.stars][:5]

    def elements(self):
        return {e for e, b in self.chips.items() if b.isChecked()}

    def shown(self):
        """Systems that pass the filters, best fit of the search first."""
        chosen, text = self.elements(), self.search.text()
        rng = self.measured if self.range_box.isChecked() else None
        out = []
        for d in self.infos.values():
            r = rank(d, text)
            if r is None or chosen and not made_of(d, chosen) or rng and not in_range(d, rng):
                continue
            out.append((r, d))
        return [d for _, d in sorted(out, key=lambda q: q[0])]

    def groups(self):
        """[(heading, systems)]: no headings and no repetition while searching."""
        lst = self.shown()
        if self.search.text().strip():
            return [("", lst)]
        by = {d["key"]: d for d in lst}
        out = [("★ お気に入り", [by[k] for k in cards.favorites() if k in by]),
               ("最近使ったもの", [by[k] for k in self.recent if k in by])]
        top = {d["key"] for _, g in out for d in g}
        rest = [d for d in lst if d["key"] not in top]
        out += [("自作カード", [d for d in rest if d["user"]]),
                ("分子", [d for d in rest if d["kind"] == "molecule" and not d["user"]]),
                ("原子・イオン", [d for d in rest if d["kind"] == "atom" and not d["user"]])]
        return [g for g in out if g[1]]

    # ------------------------------------------------------------ list
    def refill(self, *_):
        self.main.pick_filter["elements"] = self.elements()
        if self.measured:
            self.main.pick_filter["range"] = self.range_box.isChecked()
        pos = self.list.verticalScrollBar().value()
        self.list.clear()
        if self.file_name and not self.multi and not self.search.text().strip():
            it = W.QListWidgetItem(self.file_name)
            it.setData(KEY, FILE)
            self.list.addItem(it)
        n, now = 0, None
        for head, lst in self.groups():
            if head:
                it = W.QListWidgetItem(head)
                it.setFlags(Qt.ItemFlag.NoItemFlags)
                f = it.font()
                f.setBold(True)
                it.setFont(f)
                it.setForeground(QtGui.QColor(self.main.colors["faint"]))
                self.list.addItem(it)
            for d in lst:
                it = W.QListWidgetItem(d["name"])
                it.setData(KEY, d["key"])
                it.setData(INFO, d)
                it.setToolTip(d["name"] + "\n" + (d["source"] or d["validation"] or d["note"]))
                it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                if self.multi:
                    it.setCheckState(Qt.CheckState.Checked if d["key"] in self.checked
                                     else Qt.CheckState.Unchecked)
                self.list.addItem(it)
                if d["key"] == self.current and now is None:
                    now = it
                n += 1
        first = next((it for it in self.rows()), None)
        searching = bool(self.search.text().strip())
        if first is not None:
            self.list.setCurrentItem(first if searching or now is None else now)
        self.list.verticalScrollBar().setValue(0 if searching else pos)
        filtered = bool(self.elements() or self.range_box.isChecked())
        self.clear_btn.setEnabled(filtered or searching)
        text = f"{n} 系を表示（全 {len(self.infos)} 系）"
        if not n:
            text = "当てはまる系がありません" + ("．絞り込みを解除すると，ほかの系も探せます" if filtered else "")
        if self.multi:
            hidden = len(set(self.checked) - {d["key"] for d in self.shown()})
            text += f"　選択中 {len(self.checked)} 系" + (f"（うち {hidden} 系は今の一覧の外）" if hidden else "")
            self.ok_btn.setText(f"この {len(self.checked)} 系にする" if self.checked else "空にする")
        self.info.setText(text)

    def rows(self):
        return [self.list.item(i) for i in range(self.list.count())
                if self.list.item(i).data(KEY) is not None]

    def on_row(self, it):
        key = it.data(KEY)
        if not self.multi:
            self.done_with(key)
            return
        if key in self.checked:
            self.checked.remove(key)
        else:
            self.checked.append(key)
        i = self.list.row(it)
        self.refill()
        self.list.setCurrentRow(i)

    def check_shown(self, *_):
        self.checked += [d["key"] for d in self.shown() if d["key"] not in self.checked]
        self.refill()

    def uncheck_all(self, *_):
        self.checked = []
        self.refill()

    def toggle_star(self, key):
        on = key not in self.stars
        try:
            cards.set_favorite(key, on)
        except OSError as exc:
            self.main.error("お気に入り", str(exc))
            return
        self.stars = set(cards.favorites())
        self.refill()

    def clear_filters(self, *_):
        for w in (*self.chips.values(), self.range_box, self.search):
            w.blockSignals(True)
        for b in self.chips.values():
            b.setChecked(False)
        self.range_box.setChecked(False)
        self.search.clear()
        for w in (*self.chips.values(), self.range_box, self.search):
            w.blockSignals(False)
        self.refill()

    # ------------------------------------------------------------ keys and end
    def eventFilter(self, obj, e):
        """Up and down move in the list while typing; Return takes the row."""
        if e.type() == QtCore.QEvent.Type.KeyPress:
            k = e.key()
            if obj is self.search and k in (Qt.Key.Key_Down, Qt.Key.Key_Up, Qt.Key.Key_PageDown,
                                            Qt.Key.Key_PageUp):
                W.QApplication.sendEvent(self.list, QtGui.QKeyEvent(e.type(), k, e.modifiers()))
                return True
            if k in (Qt.Key.Key_Return, Qt.Key.Key_Enter) \
                    or obj is self.list and k == Qt.Key.Key_Space:
                if self.multi and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
                    self.finish()
                elif self.list.currentItem() is not None \
                        and self.list.currentItem().data(KEY) is not None:
                    self.on_row(self.list.currentItem())
                return True
        return super().eventFilter(obj, e)

    def done_with(self, key):
        if key:
            note_used(key)
        self.accept()
        self.picked.emit(key)

    def finish(self, *_):
        note_used(self.checked[::-1])
        self.accept()
        self.accepted_keys.emit(list(self.checked))

    def open_cards(self, *_):
        self.reject()
        self.main.show_cards()


def note_used(keys):
    """Put systems on the list of the last used ones; not worth an error message."""
    try:
        cards.used(keys)
    except OSError:
        pass


class SystemBox(W.QComboBox):
    """The box that shows the system of the calculation; it opens the picker."""
    def __init__(self, main):
        super().__init__()
        self.main = main

    def showPopup(self):
        p = SystemPicker(self.main, "発光系を選ぶ", current=self.currentData(),
                         file_name=self.itemText(0) if self.itemData(0) == FILE else None)
        p.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        p.picked.connect(self.take)
        self.picker = p
        p.open()

    def take(self, key):
        i = self.findData(key)
        if i >= 0:
            self.setCurrentIndex(i)
            self.activated.emit(i)
        else:                                   # a system that is out of the lists
            self.main.open_system(key)

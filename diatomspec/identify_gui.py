"""Peak identification panel of the 「実測とフィット」 tab (see identify.py)."""
from __future__ import annotations

import sys
import traceback

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets as W
from PySide6.QtCore import Qt

from . import identify, systems
from .fit import Component, LineArrays

MAX_LABELS = 40


class IdentifyWorker(QtCore.QThread):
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


def short_label(a: identify.Assignment) -> str:
    """Text next to a peak: 'Ar I 811.53' or 'N2 SPS (0,0)'."""
    if a.atom:
        return f"{a.label.split('：')[0].rsplit(' ', 1)[0]} {a.line_pos:.2f}"
    return f"{a.name.split('（')[0].strip()} {a.label}"


class IdentifyPanel(W.QGroupBox):
    """Candidates (checked), settings, the identify button, the result table and
    the labels on the main plot."""

    def __init__(self, main):
        super().__init__("ピークの同定")
        self.main = main
        self.result = None
        self.worker = None
        self.marks = []
        self.cands = W.QListWidget()
        self.cands.setFixedHeight(150)
        self.cands.setToolTip("ピークの候補にする原子・分子の発光系にチェックを入れます")
        atoms = False
        for s in systems.list_systems():
            if s.get("kind") == "atom" and not atoms:
                sep = W.QListWidgetItem("── 原子・イオン ──")
                sep.setFlags(Qt.ItemFlag.NoItemFlags)
                self.cands.addItem(sep)
                atoms = True
            it = W.QListWidgetItem(s["name"])
            it.setData(Qt.ItemDataRole.UserRole, s["key"])
            it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Unchecked)
            self.cands.addItem(it)
        self.cand_filter = W.QLineEdit()
        self.cand_filter.setPlaceholderText("絞り込み（例：N2，Ar，原子）")
        self.cand_filter.textChanged.connect(self.filter_candidates)
        self.from_fit = W.QPushButton("フィットの系を候補に")
        self.from_fit.setToolTip("「同時にフィットする発光系」の一覧にある系にチェックを入れます")
        self.uncheck = W.QPushButton("チェックを外す")
        self.min_snr = W.QDoubleSpinBox()
        self.min_snr.setRange(2, 1000)
        self.min_snr.setValue(5)
        self.min_snr.setDecimals(1)
        self.min_snr.setToolTip("ピークとみなす高さ（雑音の何倍か）")
        self.t_exc = W.QSpinBox()
        self.t_exc.setRange(500, 60000)
        self.t_exc.setSingleStep(1000)
        self.t_exc.setValue(10000)
        self.t_exc.setSuffix(" K")
        self.t_exc.setToolTip("原子の励起温度の初期値（「温度も合わせる」なら決め直します）")
        self.refine = W.QCheckBox("温度・線幅・波長のずれも合わせる（時間がかかります）")
        self.refine.setChecked(True)
        self.run_btn = W.QPushButton("ピークを同定")
        self.table = W.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["ピーク", "S/N", "候補（寄与）", "線・バンド", "ずれ"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(2, W.QHeaderView.ResizeMode.Stretch)
        self.table.setMinimumHeight(220)
        self.table.itemSelectionChanged.connect(self.on_select)
        self.summary = W.QLabel("候補を選んで「ピークを同定」を押してください．"
                                "割り当ては候補の中での順位で，証明ではありません．")
        self.summary.setWordWrap(True)
        self.show_marks = W.QCheckBox("グラフにラベルを表示")
        self.show_marks.setChecked(True)
        self.show_marks.toggled.connect(self.draw_marks)
        self.to_fit = W.QPushButton("検出された系をフィットの一覧へ")
        self.to_fit.setToolTip("検出された系を「同時にフィットする発光系」に加えます"
                               "（温度は同定で決めた値）．フィットで確かめてください．")
        self.save_btn = W.QPushButton("CSV に保存…")
        for w in (self.to_fit, self.save_btn):
            w.setEnabled(False)

        f = W.QFormLayout(self)
        f.addRow(self.cand_filter)
        f.addRow(self.cands)
        h = W.QHBoxLayout()
        h.addWidget(self.from_fit)
        h.addWidget(self.uncheck)
        f.addRow(h)
        f.addRow("ピークの S/N 下限", self.min_snr)
        f.addRow("励起温度（初期値）", self.t_exc)
        f.addRow(self.refine)
        f.addRow(self.run_btn)
        f.addRow(self.summary)
        f.addRow(self.table)
        h = W.QHBoxLayout()
        h.addWidget(self.show_marks)
        h.addStretch(1)
        f.addRow(h)
        h = W.QHBoxLayout()
        h.addWidget(self.to_fit)
        h.addWidget(self.save_btn)
        f.addRow(h)

        self.mark_timer = QtCore.QTimer(self)
        self.mark_timer.setSingleShot(True)
        self.mark_timer.setInterval(120)
        self.mark_timer.timeout.connect(self.draw_marks)
        self.from_fit.clicked.connect(self.check_fit_parts)
        self.uncheck.clicked.connect(lambda: self.set_checked([]))
        self.run_btn.clicked.connect(self.run)
        self.to_fit.clicked.connect(self.add_to_fit)
        self.save_btn.clicked.connect(self.save)

    # ------------------------------------------------------------ candidates
    def items(self):
        return [self.cands.item(i) for i in range(self.cands.count())
                if self.cands.item(i).data(Qt.ItemDataRole.UserRole)]

    def checked(self):
        return [it.data(Qt.ItemDataRole.UserRole) for it in self.items()
                if it.checkState() == Qt.CheckState.Checked]

    def set_checked(self, keys):
        for it in self.items():
            it.setCheckState(Qt.CheckState.Checked if it.data(Qt.ItemDataRole.UserRole) in keys
                             else Qt.CheckState.Unchecked)

    def check_fit_parts(self, *_):
        keys = set(self.checked()) | {q["name"] for q in self.main.parts}
        self.set_checked(keys)

    def filter_candidates(self, text):
        words = text.lower().split()
        atom_word = any(w in ("原子", "atom") for w in words)
        words = [w for w in words if w not in ("原子", "atom")]
        atoms = False
        for i in range(self.cands.count()):
            it = self.cands.item(i)
            key = it.data(Qt.ItemDataRole.UserRole)
            if not key:
                atoms = True
                it.setHidden(bool(words) and not atom_word)
                continue
            hay = f"{it.text()} {key}".lower()
            ok = all(w in hay for w in words) and (atoms or not atom_word)
            it.setHidden(not ok)

    # ------------------------------------------------------------ run
    def task(self):
        """Function for the worker thread, with the settings as they are now."""
        m = self.main
        if m.measured is None:
            raise ValueError("先に実測スペクトルを読み込んでください．")
        keys = self.checked()
        if not keys:
            raise ValueError("候補の原子・分子にチェックを入れてください．")
        x, y, i = m.measured_on_axis(index=True)
        keep = ~m.saturated(i) & (x >= m.lo.value()) & (x <= m.hi.value())
        x, y = x[keep], y[keep]
        if len(x) < 10:
            raise ValueError("計算の範囲に実測のデータがほとんどありません．範囲を合わせてください．")
        profile = m.profile.currentData()
        fwhm = m.fwhm.value()
        names = {s["key"]: s["name"] for s in systems.list_systems()}
        cache = m.line_cache
        args = dict(axis=m.axis, profile="gaussian" if profile != "lorentzian" else "lorentzian",
                    T_rot=m.trot.value() if "atom" not in (m.cfg or {}) else 1000.0,
                    T_vib=m.tvib.value() if "atom" not in (m.cfg or {}) else 4000.0,
                    T_exc=float(self.t_exc.value()), min_snr=self.min_snr.value(),
                    refine=self.refine.isChecked(), names=names)

        def work():
            from .gui import config_key
            from .cli import compute_rows
            comps = {}
            for k in keys:
                cfg = systems.load_system(k)
                ck = config_key(cfg, "B")
                if ck not in cache:
                    _, rows = compute_rows(cfg, "B")
                    if not rows:
                        continue
                    cache[ck] = LineArrays(rows)
                comps[k] = Component(k, cache[ck], units=cfg["simulation"].get("units", "energy"))
            return identify.identify(x, y, keys, fwhm, components=comps, **args)
        return work

    def run(self, *_):
        if self.worker is not None:
            return
        try:
            work = self.task()
        except ValueError as exc:
            self.main.error("ピークの同定", str(exc))
            return
        self.worker = IdentifyWorker(work, self)
        self.worker.finished_ok.connect(self.on_result)
        self.worker.failed.connect(self.on_failed)
        self.worker.finished.connect(self.on_finished)
        self.run_btn.setEnabled(False)
        self.run_btn.setText("同定しています…")
        self.main.progress.show()
        self.worker.start()

    def on_failed(self, message, trace):
        print(trace, file=sys.stderr)
        self.main.error("ピークを同定できませんでした", message)

    def on_finished(self):
        self.worker.deleteLater()
        self.worker = None
        self.run_btn.setEnabled(True)
        self.run_btn.setText("ピークを同定")
        if self.main.worker is None and self.main.fit_worker is None:
            self.main.progress.hide()

    def on_result(self, r):
        if r.axis != self.main.axis:
            return
        self.result = r
        det = [c for c in r.candidates if c.detected]
        lines = []
        for c in r.candidates:
            t = ""
            if self.refine.isChecked() and c.detected:
                t = f"，{'励起' if c.atom else '回転'}温度 ≈ {c.T[0]:.0f} K"
            lines.append(f"{'✔' if c.detected else '－'} {c.name}：主なピーク {c.peaks} 本{t}")
        ident = sum(p.identified for p in r.peaks)
        self.summary.setText(
            f"ピーク {len(r.peaks)} 本のうち {ident} 本を同定（軸のずれ {r.shift:+.4g}）．\n"
            + "\n".join(lines) + ("\n" + "\n".join(f"注意：{n}" for n in r.notes) if r.notes else ""))
        rows = []
        for p in sorted(r.peaks, key=lambda q: q.pos):
            if p.identified:
                txt = "，".join(f"{a.name}（{100 * a.share:.0f} %）" for a in p.candidates[:3])
                b = p.best()
                rows.append((p, f"{p.pos:.3f}", f"{p.snr:.0f}", txt, b.label, f"{b.delta:+.3f}"))
            else:
                rows.append((p, f"{p.pos:.3f}", f"{p.snr:.0f}", "未同定", "", ""))
        self.table.setRowCount(len(rows))
        grey = QtGui.QColor("#8a8a8a")
        for i, (p, *cells) in enumerate(rows):
            for j, t in enumerate(cells):
                it = W.QTableWidgetItem(t)
                it.setToolTip(t)
                it.setData(Qt.ItemDataRole.UserRole, p.pos)
                if j in (0, 1, 4):
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if not p.identified:
                    it.setForeground(grey)
                self.table.setItem(i, j, it)
        for j, w in ((0, 78), (1, 46), (3, 120), (4, 56)):
            self.table.setColumnWidth(j, w)
        self.to_fit.setEnabled(bool(det))
        self.save_btn.setEnabled(True)
        self.draw_marks()
        self.main.statusBar().showMessage(
            f"ピーク {len(r.peaks)} 本のうち {ident} 本を同定しました．"
            f"検出：{'，'.join(c.name for c in det) or 'なし'}")

    # ------------------------------------------------------------ output
    def clear(self):
        self.result = None
        self.table.setRowCount(0)
        self.to_fit.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.draw_marks()

    def connect_plot(self):
        """Labels are thinned out for the zoom: redraw them when the range changes."""
        self.main.plot.getViewBox().sigXRangeChanged.connect(
            lambda *_: self.result is not None and self.mark_timer.start())

    def draw_marks(self, *_):
        plot = self.main.plot
        for it in self.marks:
            plot.removeItem(it)
        self.marks = []
        r = self.result
        if r is None or not self.show_marks.isChecked() or r.axis != self.main.axis:
            return
        lo, hi = plot.getViewBox().viewRange()[0]
        width_px = max(plot.getViewBox().width(), 100.0)
        gap = 16 * (hi - lo) / width_px              # labels at least 16 px apart
        peaks = []
        for p in sorted((p for p in r.peaks if p.identified), key=lambda q: -q.height):
            if lo <= p.pos <= hi and all(abs(p.pos - q.pos) > gap for q in peaks):
                peaks.append(p)
                if len(peaks) >= MAX_LABELS:
                    break
        colours = {}
        palette = ["#e0a060", "#7fb3e0", "#9bd08a", "#d98bb5", "#c9b458", "#8ec9c0", "#b99be0"]
        for c in r.candidates:
            colours[c.key] = palette[len(colours) % len(palette)]
        for p in peaks:
            b = p.best()
            pen = pg.mkPen(colours.get(b.key, "#aaaaaa"), width=1, style=Qt.PenStyle.DashLine)
            line = pg.InfiniteLine(p.pos, angle=90, pen=pen, movable=False,
                                   label=short_label(b),
                                   labelOpts=dict(position=0.96, rotateAxis=(1, 0), anchors=[(1, 0.5), (1, 0.5)],
                                                  color=colours.get(b.key, "#aaaaaa")))
            line.setZValue(-5)
            plot.addItem(line, ignoreBounds=True)
            self.marks.append(line)

    def on_select(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows or self.result is None:
            return
        pos = self.table.item(rows[0].row(), 0).data(Qt.ItemDataRole.UserRole)
        vb = self.main.plot.getViewBox()
        a, b = vb.viewRange()[0]
        if not a <= pos <= b:
            w = (b - a) / 2
            vb.setXRange(pos - w, pos + w, padding=0)
        self.main.marker.setValue(pos)
        self.main.marker.show()

    def add_to_fit(self, *_):
        r = self.result
        if r is None:
            return
        have = {q["name"] for q in self.main.parts}
        added = []
        for c in r.candidates:
            if not c.detected or c.key in have:
                continue
            cfg = systems.load_system(c.key)
            T, Tv = (float(c.T[0]), float(c.T[1])) if np.isfinite(c.T[0]) else (1000.0, 4000.0)
            self.main._append_part(dict(name=c.key, cfg=cfg, method="B", T_rot=T,
                                        T_vib=Tv if np.isfinite(Tv) else T), c.name)
            added.append(c.name)
        self.main.statusBar().showMessage(
            f"フィットの一覧に加えました：{'，'.join(added)}" if added
            else "検出された系はすでにフィットの一覧にあります")

    def save(self, *_):
        if self.result is None:
            return
        p, _ = W.QFileDialog.getSaveFileName(self, "同定の結果を保存", "peaks.csv", "CSV (*.csv)")
        if not p:
            return
        try:
            identify.save_csv(self.result, p)
            self.main.statusBar().showMessage(f"保存しました：{p}")
        except OSError as exc:
            self.main.error("保存できません", str(exc))

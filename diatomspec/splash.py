"""Small start-up screen shown while the main window is being built.

Only PySide6 is needed, so the screen can appear before numpy, scipy and pyqtgraph
are loaded (see tools/gui_main.py).
"""
from __future__ import annotations

import pathlib

from PySide6 import QtCore, QtGui, QtWidgets

W, H = 460, 250
BACK, FORE, FAINT, ACCENT = "#1e1f22", "#d0d3d8", "#85888f", "#3b82c4"


def _pixmap(version: str, ratio: float) -> QtGui.QPixmap:
    pix = QtGui.QPixmap(int(W * ratio), int(H * ratio))
    pix.setDevicePixelRatio(ratio)
    pix.fill(Qt.GlobalColor.transparent)
    p = QtGui.QPainter(pix)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform)
    p.setPen(QtGui.QPen(QtGui.QColor(ACCENT), 1.5))
    p.setBrush(QtGui.QColor(BACK))
    p.drawRoundedRect(QtCore.QRectF(1, 1, W - 2, H - 2), 14, 14)
    icon = pathlib.Path(__file__).with_name("data") / "icon.png"
    if icon.exists():
        p.drawPixmap(QtCore.QRect(30, 46, 112, 112), QtGui.QPixmap(str(icon)))
    font = QtGui.QFont("Segoe UI", 26)
    font.setBold(True)
    p.setFont(font)
    p.setPen(QtGui.QColor(FORE))
    p.drawText(QtCore.QRectF(164, 52, W - 180, 50), Qt.AlignmentFlag.AlignVCenter, "diatomspec")
    p.setFont(QtGui.QFont("Yu Gothic UI", 10))
    p.setPen(QtGui.QColor(FAINT))
    p.drawText(QtCore.QRectF(166, 102, W - 180, 22), Qt.AlignmentFlag.AlignVCenter,
               f"version {version}")
    p.setPen(QtGui.QColor(FORE))
    p.drawText(QtCore.QRectF(166, 126, W - 180, 44), Qt.TextFlag.TextWordWrap,
               "二原子分子の発光スペクトルの計算・フィット，\n校正，ストリーク解析，電子輸送")
    p.setPen(QtGui.QPen(QtGui.QColor(ACCENT), 1))
    p.drawLine(QtCore.QPointF(24, H - 48), QtCore.QPointF(W - 24, H - 48))
    p.end()
    return pix


Qt = QtCore.Qt


class Splash(QtWidgets.QSplashScreen):
    def __init__(self, version: str):
        app = QtWidgets.QApplication.instance()
        screen = app.primaryScreen() if app else None
        ratio = screen.devicePixelRatio() if screen else 1.0
        super().__init__(_pixmap(version, ratio))
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)

    def status(self, text: str):
        self.showMessage(text, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom,
                         QtGui.QColor(FAINT))
        QtWidgets.QApplication.processEvents()

    def drawContents(self, painter):
        painter.setFont(QtGui.QFont("Yu Gothic UI", 9))
        r = self.rect().adjusted(22, 0, -22, -18)
        painter.setPen(QtGui.QColor(FAINT))
        painter.drawText(r, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom, self.message())


def show_splash(version: str | None = None) -> Splash:
    """Show the start-up screen; call .status(text) to update it and .finish(window)
    when the main window is shown."""
    if version is None:
        try:
            from . import __version__ as version
        except Exception:
            version = ""
    s = Splash(version)
    s.show()
    s.status("起動しています…")
    return s

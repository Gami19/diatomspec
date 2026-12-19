"""Title bar of the result docks: no detaching (floating); a button that lets the dock
fill the window, and back to the layout as it was."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

Qt = QtCore.Qt
D = QtWidgets.QDockWidget.DockWidgetFeature


class DockTitle(QtWidgets.QWidget):
    def __init__(self, dock, manager):
        super().__init__(dock)
        self.dock, self.manager = dock, manager
        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(6, 2, 2, 2)
        h.setSpacing(4)
        self.label = QtWidgets.QLabel(dock.windowTitle())
        self.full = QtWidgets.QToolButton()
        self.full.setAutoRaise(True)
        self.full.clicked.connect(lambda: manager.toggle(dock))
        self.close_btn = QtWidgets.QToolButton()
        self.close_btn.setAutoRaise(True)
        self.close_btn.setText("×")
        self.close_btn.setToolTip("閉じる")
        self.close_btn.clicked.connect(dock.close)
        self.close_btn.setVisible(bool(dock.features() & D.DockWidgetClosable))
        h.addWidget(self.label, 1)
        h.addWidget(self.full)
        h.addWidget(self.close_btn)
        dock.windowTitleChanged.connect(self.label.setText)
        self.update_state(False)

    def update_state(self, full):
        self.full.setText("元に戻す" if full else "全画面")
        self.full.setToolTip("元の配置に戻します（Esc でも戻ります）" if full else
                             "このパネルでウィンドウ全体を使います（もう一度押すと元の配置に戻ります）")

    def mouseDoubleClickEvent(self, event):
        self.manager.toggle(self.dock)


class DockManager(QtCore.QObject):
    """One dock at a time fills the main window; the others and the central widget
    are hidden and come back, with the sizes they had, on restore()."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.titles = {}
        self.full = None               # (dock, state, hidden docks, central was visible)
        self.esc = QtGui.QShortcut(QtGui.QKeySequence(Qt.Key.Key_Escape), main)
        self.esc.setContext(Qt.ShortcutContext.WindowShortcut)
        self.esc.activated.connect(self.restore)
        self.esc.setEnabled(False)

    def install(self, dock):
        """Docks stay in the window (no floating), with the full-window button."""
        if dock.isFloating():
            dock.setFloating(False)
        dock.setFeatures(dock.features() & ~D.DockWidgetFloatable)
        t = DockTitle(dock, self)
        dock.setTitleBarWidget(t)
        self.titles[dock] = t
        dock.visibilityChanged.connect(lambda on, d=dock: self._closed(d, on))
        return t

    def is_full(self, dock=None):
        return self.full is not None and (dock is None or self.full[0] is dock)

    def toggle(self, dock):
        if self.is_full(dock):
            self.restore()
        else:
            self.maximize(dock)

    def maximize(self, dock):
        if self.full is not None:
            self.restore()
        m = self.main
        state = m.saveState()
        others = [d for d in m.findChildren(QtWidgets.QDockWidget)
                  if d is not dock and d.isVisible()]
        central = m.centralWidget()
        was = central is not None and central.isVisible()
        self.full = (dock, state, others, was)       # before hiding: see _closed
        for d in others:
            d.hide()
        if central is not None:
            central.hide()
        dock.show()
        dock.raise_()
        self.titles[dock].update_state(True)
        self.esc.setEnabled(True)

    def restore(self, *_):
        if self.full is None:
            return
        dock, state, others, was = self.full
        self.full = None
        self.esc.setEnabled(False)
        m = self.main
        if was and m.centralWidget() is not None:
            m.centralWidget().show()
        for d in others:
            d.show()
        m.restoreState(state)
        self.titles[dock].update_state(False)

    def _closed(self, dock, visible):
        """The full-window dock was closed (or hidden by the program): back to the layout."""
        if not visible and self.is_full(dock) and not dock.isVisible():
            QtCore.QTimer.singleShot(0, lambda: (not dock.isVisible()) and self.restore())

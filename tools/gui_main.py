"""Entry point of the frozen GUI (tools/build_exe.ps1, tools/build_app.sh).

The start-up screen is shown first; numpy, scipy, pyqtgraph and the GUI are loaded
behind it."""
import sys

from PySide6 import QtWidgets

app = QtWidgets.QApplication(sys.argv[:1])
if "--no-splash" in sys.argv:
    splash = None
else:
    from diatomspec.splash import show_splash
    splash = show_splash()
    splash.status("ライブラリを読み込んでいます…")

from diatomspec.gui import main  # noqa: E402  (after the start-up screen)

sys.exit(main(sys.argv[1:], splash=splash))

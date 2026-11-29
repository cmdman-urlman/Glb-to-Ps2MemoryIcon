"""Application entry point."""
from __future__ import annotations

import sys

from PySide6.QtGui import QColor, QPalette, QSurfaceFormat
from PySide6.QtWidgets import QApplication

from .. import APP_NAME
from .preview_renderer import default_surface_format
from .widgets import DARK_QSS


def _dark_palette() -> QPalette:
    p = QPalette()
    base = QColor(29, 31, 36)
    p.setColor(QPalette.ColorRole.Window, base)
    p.setColor(QPalette.ColorRole.WindowText, QColor(225, 228, 235))
    p.setColor(QPalette.ColorRole.Base, QColor(23, 25, 29))
    p.setColor(QPalette.ColorRole.AlternateBase, QColor(36, 39, 46))
    p.setColor(QPalette.ColorRole.ToolTipBase, QColor(45, 48, 56))
    p.setColor(QPalette.ColorRole.ToolTipText, QColor(230, 230, 235))
    p.setColor(QPalette.ColorRole.Text, QColor(225, 228, 235))
    p.setColor(QPalette.ColorRole.Button, QColor(45, 48, 56))
    p.setColor(QPalette.ColorRole.ButtonText, QColor(225, 228, 235))
    p.setColor(QPalette.ColorRole.Highlight, QColor(53, 87, 201))
    p.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
    p.setColor(QPalette.ColorRole.Link, QColor(120, 150, 255))
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(110, 110, 118))
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(110, 110, 118))
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, QColor(110, 110, 118))
    return p


def main(argv=None) -> int:
    argv = sys.argv if argv is None else argv
    QSurfaceFormat.setDefaultFormat(default_surface_format())
    app = QApplication(argv)
    app.setApplicationName(APP_NAME)
    app.setStyle("Fusion")
    app.setPalette(_dark_palette())
    app.setStyleSheet(DARK_QSS)
    from .main_window import MainWindow
    w = MainWindow()
    w.show()
    for arg in argv[1:]:
        if arg.lower().endswith((".glb", ".gltf")):
            w.load_model(arg)
            break
    return app.exec()

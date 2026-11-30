"""Small reusable widgets and helpers."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QSpinBox, QToolButton, QVBoxLayout,
                               QWidget)


class ColorButton(QToolButton):
    colorChanged = Signal(QColor)

    def __init__(self, color=QColor(128, 128, 128), parent=None, tooltip=""):
        super().__init__(parent)
        self._color = QColor(color)
        self.setFixedSize(46, 24)
        self.setToolTip(tooltip or "Click to choose a colour")
        self.clicked.connect(self._pick)
        self._refresh()

    def color(self) -> QColor:
        return QColor(self._color)

    def setColor(self, c: QColor, emit=False):
        self._color = QColor(c)
        self._refresh()
        if emit:
            self.colorChanged.emit(self.color())

    def _refresh(self):
        c = self._color
        border = "#ddd" if c.lightness() < 100 else "#333"
        self.setStyleSheet(f"QToolButton {{ background: {c.name()}; border: 1px solid {border};"
                           f" border-radius: 4px; }}")

    def _pick(self):
        c = QColorDialog.getColor(self._color, self, "Choose colour")
        if c.isValid():
            self.setColor(c, emit=True)


def dspin(lo, hi, val, step=0.1, decimals=2, suffix="", tip="") -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(val)
    s.setKeyboardTracking(False)
    if suffix:
        s.setSuffix(suffix)
    if tip:
        s.setToolTip(tip)
    return s


def ispin(lo, hi, val, step=1, suffix="", tip="") -> QSpinBox:
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setValue(val)
    s.setKeyboardTracking(False)
    if suffix:
        s.setSuffix(suffix)
    if tip:
        s.setToolTip(tip)
    return s


def combo(items: list[tuple[str, object]], tip="") -> QComboBox:
    c = QComboBox()
    for label, data in items:
        c.addItem(label, data)
    if tip:
        c.setToolTip(tip)
    return c


def set_combo_data(c: QComboBox, data):
    i = c.findData(data)
    if i >= 0:
        c.setCurrentIndex(i)


def check(text, val=False, tip="") -> QCheckBox:
    b = QCheckBox(text)
    b.setChecked(val)
    if tip:
        b.setToolTip(tip)
    return b


def group(title: str) -> tuple[QGroupBox, QFormLayout]:
    g = QGroupBox(title)
    f = QFormLayout(g)
    f.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
    f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    return g, f


def hint(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setObjectName("hint")
    return lab


def row(*widgets, stretch=True) -> QWidget:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    for x in widgets:
        lay.addWidget(x)
    if stretch:
        lay.addStretch(1)
    return w


def vbox(*widgets) -> QWidget:
    w = QWidget()
    lay = QVBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    for x in widgets:
        lay.addWidget(x)
    return w


def connect_all(callback, *widgets):
    """Connect every value-change signal of the given input widgets to callback."""
    for w in widgets:
        if isinstance(w, (QDoubleSpinBox, QSpinBox)):
            w.valueChanged.connect(lambda *_: callback())
        elif isinstance(w, QCheckBox):
            w.toggled.connect(lambda *_: callback())
        elif isinstance(w, QComboBox):
            w.currentIndexChanged.connect(lambda *_: callback())
        elif isinstance(w, ColorButton):
            w.colorChanged.connect(lambda *_: callback())
        elif hasattr(w, "textChanged"):
            w.textChanged.connect(lambda *_: callback())


DARK_QSS = """
QWidget { font-size: 9.5pt; }
QMainWindow, QDockWidget { background: #1d1f24; }
QDockWidget::title { background: #25282f; padding: 6px; font-weight: 600; }
QGroupBox { border: 1px solid #343842; border-radius: 6px; margin-top: 14px; padding: 8px 6px 6px 6px; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #9fb4ff; font-weight: 600; }
QTabWidget::pane { border: 1px solid #343842; border-radius: 4px; top: -1px; }
QTabBar::tab { background: #262930; padding: 7px 12px; border: 1px solid #343842; border-bottom: none;
               border-top-left-radius: 5px; border-top-right-radius: 5px; margin-right: 2px; color: #b8bcc6; }
QTabBar::tab:selected { background: #31353f; color: #ffffff; }
QPushButton { background: #31353f; border: 1px solid #454a56; border-radius: 5px; padding: 6px 12px; }
QPushButton:hover { background: #3a3f4b; }
QPushButton:pressed { background: #2a2d35; }
QPushButton#primary { background: #3557c9; border-color: #4a6be0; color: white; font-weight: 600; }
QPushButton#primary:hover { background: #4064dd; }
QPushButton:disabled { color: #666; background: #2a2c31; }
QLabel#hint { color: #8d94a3; font-size: 8.5pt; }
QLabel#error { color: #ff7b7b; }
QLabel#ok { color: #7bdc9a; }
QFrame#dropzone { border: 2px dashed #4a5163; border-radius: 10px; background: #22252c; }
QFrame#dropzone[hover="true"] { border-color: #6f8cff; background: #27304a; }
QPlainTextEdit, QTreeWidget, QListWidget { background: #17191d; border: 1px solid #343842; border-radius: 4px; }
QToolBar { background: #23262d; border: none; spacing: 4px; padding: 3px; }
QToolButton:checked { background: #3557c9; border-radius: 4px; }
QStatusBar { background: #23262d; }
"""

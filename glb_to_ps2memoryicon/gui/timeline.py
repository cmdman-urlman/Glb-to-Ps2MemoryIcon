"""Bottom animation timeline: play/pause, scrubbing and shape markers."""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QStyle, QToolButton, QWidget


class _Track(QWidget):
    scrubbed = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(34)
        self.phase = 0.0
        self.markers: list[tuple[float, int]] = []   # (phase, shape index)
        self.shape_count = 1
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(8, 10, self.width() - 16, 14)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(40, 43, 51))
        p.drawRoundedRect(r, 6, 6)
        p.setBrush(QColor(53, 87, 201, 140))
        p.drawRoundedRect(QRectF(r.left(), r.top(), r.width() * self.phase, r.height()), 6, 6)
        for ph, shape in self.markers:
            x = r.left() + r.width() * ph
            hue = int(360 * shape / max(self.shape_count, 1))
            p.setPen(QPen(QColor.fromHsv(hue, 160, 255), 2))
            p.drawLine(int(x), int(r.top() - 4), int(x), int(r.bottom() + 4))
        x = r.left() + r.width() * self.phase
        p.setPen(QPen(QColor(255, 255, 255), 2))
        p.drawLine(int(x), 2, int(x), self.height() - 2)
        p.end()

    def _scrub(self, x):
        w = max(self.width() - 16, 1)
        ph = min(max((x - 8) / w, 0.0), 0.9999)
        self.phase = ph
        self.update()
        self.scrubbed.emit(ph)

    def mousePressEvent(self, e):
        self._scrub(e.position().x())

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.MouseButton.LeftButton:
            self._scrub(e.position().x())


class TimelineWidget(QWidget):
    phaseScrubbed = Signal(float)
    playToggled = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 4, 8, 4)
        st = self.style()
        self.btn_prev = QToolButton()
        self.btn_prev.setIcon(st.standardIcon(QStyle.StandardPixmap.SP_MediaSkipBackward))
        self.btn_prev.setToolTip("Previous shape")
        self.btn_play = QToolButton()
        self.btn_play.setCheckable(True)
        self.btn_play.setChecked(True)
        self.btn_play.setToolTip("Play / pause preview (Space)")
        self.btn_next = QToolButton()
        self.btn_next.setIcon(st.standardIcon(QStyle.StandardPixmap.SP_MediaSkipForward))
        self.btn_next.setToolTip("Next shape")
        self.track = _Track()
        self.info = QLabel("No animation")
        self.info.setMinimumWidth(300)
        self.info.setObjectName("hint")
        for w in (self.btn_prev, self.btn_play, self.btn_next):
            lay.addWidget(w)
        lay.addWidget(self.track, 1)
        lay.addWidget(self.info)
        self._update_play_icon()
        self.btn_play.toggled.connect(self._on_play)
        self.track.scrubbed.connect(self._on_scrub)
        self.btn_prev.clicked.connect(lambda: self._step(-1))
        self.btn_next.clicked.connect(lambda: self._step(1))
        self.cycle_seconds = 0.0
        self.frame_length = 1
        self.clip_range = None

    def _update_play_icon(self):
        st = self.style()
        self.btn_play.setIcon(st.standardIcon(
            QStyle.StandardPixmap.SP_MediaPause if self.btn_play.isChecked() else QStyle.StandardPixmap.SP_MediaPlay))

    def _on_play(self, on):
        self._update_play_icon()
        self.playToggled.emit(on)

    def _on_scrub(self, ph):
        if self.btn_play.isChecked():
            self.btn_play.setChecked(False)
        self.phaseScrubbed.emit(ph)
        self.set_phase(ph)

    def _step(self, direction):
        if not self.track.markers:
            return
        phases = sorted({m[0] for m in self.track.markers})
        cur = self.track.phase
        if direction > 0:
            nxt = next((p for p in phases if p > cur + 1e-4), phases[0])
        else:
            nxt = next((p for p in reversed(phases) if p < cur - 1e-4), phases[-1])
        self._on_scrub(nxt)

    def set_animation(self, cycle_seconds: float, frame_length: int, markers, shape_count: int,
                      clip_range=None):
        self.cycle_seconds = cycle_seconds
        self.frame_length = frame_length
        self.clip_range = clip_range
        self.track.markers = markers
        self.track.shape_count = shape_count
        self.track.update()
        enabled = shape_count > 1 or clip_range is not None
        for w in (self.btn_prev, self.btn_play, self.btn_next, self.track):
            w.setEnabled(enabled)
        self.set_phase(self.track.phase)

    def set_phase(self, ph: float):
        self.track.phase = ph
        self.track.update()
        if self.cycle_seconds > 0 and (self.track.shape_count > 1 or self.clip_range):
            t = ph * self.cycle_seconds
            ticks = ph * self.frame_length
            nearest = min(self.track.markers, key=lambda m: abs(m[0] - ph))[1] + 1 if self.track.markers else 1
            self.info.setText(f"{t:5.2f} s / {self.cycle_seconds:.2f} s   ·   tick {ticks:6.1f} / "
                              f"{self.frame_length}   ·   shape ≈ {nearest}/{self.track.shape_count}")
        else:
            self.info.setText("Static icon (single shape)")

"""Right-hand property tabs: Model, Textures, Animation, icon.sys, Export."""
from __future__ import annotations

import os

import numpy as np
from PIL import Image
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QFileDialog, QGridLayout,
                               QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton,
                               QRadioButton, QScrollArea, QVBoxLayout, QWidget)

from ..core.animation_converter import playback_seconds
from ..core.converter import ConversionResult, ConversionSettings
from ..core.glb_importer import ImportedModel
from ..core.iconsys_writer import (IconSys, IconSysError, color8_to_ps2, encode_title,
                                   ps2_to_color8, validate_filename)
from ..core.ps2_icn_writer import RECOMMENDED_MAX_SHAPES, hardware_safe_vertices
from ..core.texture_converter import a1b5g5r5_to_rgba
from ..core.variants import variant_kinds
from .widgets import (ColorButton, check, combo, connect_all, dspin, group, hint, ispin, row,
                      set_combo_data)


def _scroll(inner: QWidget) -> QScrollArea:
    sa = QScrollArea()
    sa.setWidgetResizable(True)
    sa.setWidget(inner)
    sa.setFrameShape(QScrollArea.Shape.NoFrame)
    sa.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    return sa


def pil_to_qimage(img: Image.Image) -> QImage:
    img = img.convert("RGBA")
    data = img.tobytes("raw", "RGBA")
    q = QImage(data, img.width, img.height, img.width * 4, QImage.Format.Format_RGBA8888)
    return q.copy()


def np_to_qimage(arr: np.ndarray) -> QImage:
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w = arr.shape[:2]
    return QImage(arr.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()


# =========================================================================== Model

class ModelTab(QWidget):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        inner = QWidget()
        lay = QVBoxLayout(inner)

        g, f = group("Triangle budget")
        self.limit = check("Reduce triangles automatically", True,
                           "Large models are simplified (vertex clustering) to keep the icon small.")
        self.max_tris = ispin(12, 20000, 400, 50, " triangles")
        self.ps2_safe = check("PS2 memory limit (fewer triangles for more shapes)", True,
                              "Every animation shape stores all vertices again, so animated icons need "
                              "fewer triangles. Lowers the maximum automatically, e.g. 485 triangles at "
                              "4 shapes, 364 at 6 (tested on a PS2), 161 at 16.")
        f.addRow(self.limit)
        f.addRow("Maximum:", self.max_tris)
        f.addRow(self.ps2_safe)
        f.addRow(hint("The PS2 browser shows \"Corrupted Data\" for icons that are too big: too many "
                      "triangles, or too many animation shapes on a detailed model. Keep the PS2 memory "
                      "limit on; for more detail in animated icons, use fewer shapes."))
        lay.addWidget(g)

        g, f = group("Normals and faces")
        self.recompute = check("Recompute smooth normals", False,
                               "Ignore the file's normals and compute smooth normals from the geometry.")
        self.flip = check("Flip normals", False)
        self.double = check("Duplicate faces as double-sided", False,
                            "Adds back faces (doubles the size). Use for thin planes such as leaves or capes.")
        f.addRow(self.recompute)
        f.addRow(self.flip)
        f.addRow(self.double)
        lay.addWidget(g)

        g, f = group("Vertex colours")
        self.vc_mode = combo([("Bake glTF vertex colours (COLOR_0)", "bake"), ("Neutral (ignore)", "neutral")])
        self.vc_one = combo([("0x80 = 1.0 (GS neutral, recommended)", 0x80), ("0xFF (brighter)", 0xFF)],
                            "Byte value written for full intensity. The PS2 GS treats 0x80 as 1.0.")
        self.vc_alpha = ispin(0, 255, 0x80, 1, tip="Vertex alpha byte (0x80 = opaque on the GS)")
        f.addRow("Mode:", self.vc_mode)
        f.addRow("Intensity:", self.vc_one)
        f.addRow("Alpha byte:", self.vc_alpha)
        lay.addWidget(g)

        g, f = group("Result")
        self.stats = QLabel("—")
        self.stats.setTextFormat(Qt.TextFormat.RichText)
        self.stats.setWordWrap(True)
        f.addRow(self.stats)
        lay.addWidget(g)
        lay.addStretch(1)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(_scroll(inner))
        self.limit.toggled.connect(self.max_tris.setEnabled)
        connect_all(self.changed.emit, self.limit, self.max_tris, self.ps2_safe, self.recompute, self.flip, self.double,
                    self.vc_mode, self.vc_one, self.vc_alpha)

    def apply(self, s: ConversionSettings):
        g = s.geometry
        g.max_triangles = self.max_tris.value() if self.limit.isChecked() else 0
        g.ps2_safe_limit = self.ps2_safe.isChecked()
        g.recompute_normals = self.recompute.isChecked()
        g.flip_normals = self.flip.isChecked()
        g.double_sided = self.double.isChecked()
        g.vertex_color_mode = self.vc_mode.currentData()
        g.vertex_color_one = self.vc_one.currentData()
        g.vertex_alpha = self.vc_alpha.value()

    def show_result(self, r: ConversionResult | None, model: ImportedModel | None):
        if r is None:
            self.stats.setText("—")
            return
        geo = r.geometry
        clipped = (f"<br><span style='color:#ff7b7b'>{geo.clipped_values} values clamped to 16-bit "
                   f"range</span>") if geo.clipped_values else ""
        self.stats.setText(
            f"Source triangles: <b>{geo.source_triangles}</b><br>"
            f"Icon triangles: <b>{geo.output_triangles}</b> ({r.icn.vertex_count} vertices)<br>"
            f"Shapes: <b>{r.icn.shape_count}</b> (PS2-safe maximum at this shape count: "
            f"{hardware_safe_vertices(r.icn.shape_count) // 3} triangles)<br>"
            f"Scale factor: {geo.scale:.4f}<br>"
            f"Icon file size: <b>{r.size / 1024:.1f} KiB</b> ({r.size} bytes){clipped}")


# ========================================================================= Textures

class TextureTab(QWidget):
    changed = Signal()
    overrideChanged = Signal(object)    # PIL image or None

    def __init__(self, parent=None):
        super().__init__(parent)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        self._result: ConversionResult | None = None
        self.override: Image.Image | None = None

        g, f = group("128 × 128 icon texture")
        self.preview = QLabel()
        self.preview.setFixedSize(288, 288)
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setStyleSheet("background: #111; border: 1px solid #333;")
        self.view_mode = combo([("PS2 16-bit result (what is exported)", "ps2"),
                                ("Before 16-bit quantisation", "src")])
        self.show_islands = check("Outline atlas islands", True)
        f.addRow(self.preview)
        f.addRow(self.view_mode)
        f.addRow(self.show_islands)
        self.tex_info = hint("")
        f.addRow(self.tex_info)
        lay.addWidget(g)

        g, f = group("Atlas")
        self.crop = check("Crop to the used UV area", True,
                          "Spend texels only on the part of each texture that the model uses.")
        self.padding = ispin(0, 4, 1, tip="Edge padding around each island to avoid colour bleeding")
        self.resample = combo([("Lanczos (sharp)", "lanczos"), ("Bilinear (soft)", "bilinear"),
                               ("Nearest (pixel art)", "nearest")])
        f.addRow(self.crop)
        f.addRow("Padding:", self.padding)
        f.addRow("Resampling:", self.resample)
        lay.addWidget(g)

        g, f = group("Colour")
        self.dither = check("Ordered dithering (smoother gradients in 15-bit colour)", True)
        self.brightness = dspin(0.2, 3.0, 1.0, 0.05)
        self.saturation = dspin(0.0, 3.0, 1.0, 0.05)
        self.transp = combo([("Opaque (alpha bit always set)", "opaque"),
                             ("Cut-out (alpha bit from texture alpha)", "cutout")],
                            "PS2 icon texels have a 1-bit alpha. How the browser uses it is not "
                            "documented, so 'Opaque' is the safe choice.")
        self.alpha_thr = ispin(1, 255, 128)
        f.addRow(self.dither)
        f.addRow("Brightness:", self.brightness)
        f.addRow("Saturation:", self.saturation)
        f.addRow("Transparency:", self.transp)
        f.addRow("Alpha threshold:", self.alpha_thr)
        lay.addWidget(g)

        g, f = group("Storage")
        self.compress = combo([("Automatic (RLE only if smaller)", "auto"), ("Always RLE compress", "on"),
                               ("Never compress", "off")])
        f.addRow("RLE compression:", self.compress)
        lay.addWidget(g)

        g, f = group("Edit externally")
        self.btn_save = QPushButton("Save texture PNG…")
        self.btn_load = QPushButton("Load edited PNG…")
        self.btn_clear = QPushButton("Use generated atlas")
        self.btn_clear.setEnabled(False)
        f.addRow(row(self.btn_save, self.btn_load))
        f.addRow(self.btn_clear)
        f.addRow(hint("Save the atlas, paint over it in any image editor and load it back. "
                      "The UV layout stays the same while the model settings are unchanged."))
        lay.addWidget(g)
        lay.addStretch(1)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(_scroll(inner))
        connect_all(self.changed.emit, self.crop, self.padding, self.resample, self.dither,
                    self.brightness, self.saturation, self.transp, self.alpha_thr, self.compress)
        self.view_mode.currentIndexChanged.connect(lambda *_: self._refresh())
        self.show_islands.toggled.connect(lambda *_: self._refresh())
        self.transp.currentIndexChanged.connect(lambda *_: self.alpha_thr.setEnabled(
            self.transp.currentData() == "cutout"))
        self.alpha_thr.setEnabled(False)
        self.btn_save.clicked.connect(self._save_png)
        self.btn_load.clicked.connect(self._load_png)
        self.btn_clear.clicked.connect(self._clear_override)

    def apply(self, s: ConversionSettings):
        t = s.texture
        t.crop_to_used_uvs = self.crop.isChecked()
        t.padding = self.padding.value()
        t.resample = self.resample.currentData()
        t.dither = self.dither.isChecked()
        t.brightness = self.brightness.value()
        t.saturation = self.saturation.value()
        t.transparency = self.transp.currentData()
        t.alpha_threshold = self.alpha_thr.value()
        s.compression = self.compress.currentData()

    def show_result(self, r: ConversionResult | None):
        self._result = r
        self._refresh()

    def _refresh(self):
        r = self._result
        if r is None:
            self.preview.clear()
            self.tex_info.setText("")
            return
        if self.view_mode.currentData() == "ps2":
            img = np_to_qimage(a1b5g5r5_to_rgba(r.texture16))
        else:
            img = pil_to_qimage(r.texture_image)
        pm = QPixmap.fromImage(img).scaled(256, 256, Qt.AspectRatioMode.IgnoreAspectRatio,
                                           Qt.TransformationMode.FastTransformation)
        if self.show_islands.isChecked() and self.override is None:
            p = QPainter(pm)
            f = QFont(self.font())
            f.setPointSizeF(7.5)
            p.setFont(f)
            for reg in r.atlas.regions:
                x, y, w, h = reg.rect
                col = QColor(255, 220, 0) if reg.textured else QColor(0, 230, 255)
                p.setPen(QPen(col, 1))
                p.drawRect(QRectF(x * 2, y * 2, w * 2 - 1, h * 2 - 1))
                if reg.textured and w > 20:
                    p.drawText(QRectF(x * 2 + 3, y * 2 + 2, w * 2 - 6, 14), Qt.AlignmentFlag.AlignLeft,
                               reg.name[:24])
            p.end()
        self.preview.setPixmap(pm)
        comp = r.icn.compress_texture
        self.tex_info.setText(
            f"Format A1B5G5R5, 32768 bytes raw · stored "
            f"{'RLE compressed' if comp else 'uncompressed'} · "
            f"{len(r.atlas.regions)} island(s)" + (" · custom PNG in use" if self.override is not None else ""))

    def _save_png(self):
        if self._result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save texture", "icon_texture.png", "PNG image (*.png)")
        if not path:
            return
        if self.view_mode.currentData() == "ps2":
            Image.fromarray(a1b5g5r5_to_rgba(self._result.texture16), "RGBA").save(path)
        else:
            self._result.texture_image.save(path)

    def _load_png(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load texture", "", "Images (*.png *.bmp *.tga *.jpg)")
        if not path:
            return
        try:
            img = Image.open(path)
            img.load()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Texture", f"Could not load image:\n{exc}")
            return
        if img.size != (128, 128):
            QMessageBox.information(self, "Texture", f"The image is {img.size[0]}×{img.size[1]}; "
                                    "it will be resized to 128×128.")
        self.override = img.convert("RGBA")
        self.btn_clear.setEnabled(True)
        self.overrideChanged.emit(self.override)

    def _clear_override(self):
        self.override = None
        self.btn_clear.setEnabled(False)
        self.overrideChanged.emit(None)


# ======================================================================== Animation

class AnimationTab(QWidget):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        self._model: ImportedModel | None = None

        g, f = group("Mode")
        self.rb_anim = QRadioButton("Animated icon")
        self.rb_static = QRadioButton("Static icon")
        self.rb_anim.setChecked(True)
        bg = QButtonGroup(self)
        bg.addButton(self.rb_anim)
        bg.addButton(self.rb_static)
        f.addRow(row(self.rb_anim, self.rb_static))
        self.mode_hint = hint("")
        f.addRow(self.mode_hint)
        lay.addWidget(g)

        g, f = group("Source clip")
        self.clip = QComboBox()
        self.clip_info = hint("")
        f.addRow("Clip:", self.clip)
        f.addRow(self.clip_info)
        self.full_range = check("Use the whole clip", True)
        self.t_start = dspin(-1e4, 1e4, 0.0, 0.05, 3, " s")
        self.t_end = dspin(-1e4, 1e4, 1.0, 0.05, 3, " s")
        f.addRow(self.full_range)
        f.addRow("Start:", self.t_start)
        f.addRow("End:", self.t_end)
        lay.addWidget(g)
        self.g_clip = g

        g, f = group("Conversion to PS2 shapes")
        self.shapes = ispin(2, 32, 6, tip="Each shape is a full copy of the vertex positions. "
                                          "More shapes = smoother but larger icon.")
        self.loop = combo([("Loop (last shape blends back to the first)", "loop"),
                           ("Ping-pong (forward then backward)", "pingpong")])
        self.shape_hint = hint("")
        f.addRow("Shapes:", self.shapes)
        f.addRow("Playback:", self.loop)
        f.addRow(self.shape_hint)
        lay.addWidget(g)
        self.g_shapes = g

        g, f = group("Timing")
        self.auto_dur = check("Duration from the clip", True)
        self.duration = dspin(0.05, 600, 2.0, 0.1, 2, " s", "Length of one cycle at speed 1.0")
        self.speed = dspin(0.05, 16.0, 1.0, 0.05, 2, " ×", "Written to the icon's anim_speed field")
        self.tps = dspin(1, 240, 60, 1, 0, " ticks/s",
                         "Assumed rate at which the PS2 browser advances animation ticks. Not documented "
                         "publicly - 60 (one per NTSC field) is an assumption.")
        f.addRow(self.auto_dur)
        f.addRow("Cycle duration:", self.duration)
        f.addRow("Speed:", self.speed)
        f.addRow("Tick rate:", self.tps)
        self.timing_info = hint("")
        f.addRow(self.timing_info)
        lay.addWidget(g)
        self.g_timing = g

        g, f = group("Static pose")
        self.static_time = dspin(-1e4, 1e4, 0.0, 0.05, 3, " s",
                                 "Animation time used for the pose of a static icon")
        f.addRow("Pose time:", self.static_time)
        lay.addWidget(g)
        self.g_static = g
        lay.addStretch(1)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(_scroll(inner))
        connect_all(self._on_change, self.rb_anim, self.clip, self.full_range, self.t_start, self.t_end,
                    self.shapes, self.loop, self.auto_dur, self.duration, self.speed, self.tps,
                    self.static_time)
        self._update_enabled()

    def _on_change(self):
        self._update_enabled()
        self._update_clip_info()
        self.changed.emit()

    def _update_enabled(self):
        has = bool(self._model and self._model.animations)
        anim = self.rb_anim.isChecked() and has
        self.rb_anim.setEnabled(has)
        for w in (self.g_shapes, self.g_timing):
            w.setEnabled(anim)
        self.g_clip.setEnabled(has)
        self.t_start.setEnabled(not self.full_range.isChecked())
        self.t_end.setEnabled(not self.full_range.isChecked())
        self.duration.setEnabled(not self.auto_dur.isChecked())
        self.g_static.setEnabled(has and not anim)
        if not has:
            self.mode_hint.setText("This model has no animation clips, so a static icon is exported.")
        elif anim:
            self.mode_hint.setText("The clip is sampled into morph shapes that the PS2 blends between.")
        else:
            self.mode_hint.setText("A single pose (Static pose time) is exported.")
        n = self.shapes.value()
        self.shape_hint.setText(
            f"<span style='color:#ffb86b'>More than {RECOMMENDED_MAX_SHAPES} shapes: some PS2 icon tools "
            f"refuse such files.</span>" if n > RECOMMENDED_MAX_SHAPES else
            "Skeletal, node and morph animation are all baked into shapes.")

    def set_model(self, model: ImportedModel | None):
        self._model = model
        self.clip.blockSignals(True)
        self.clip.clear()
        if model:
            for i, a in enumerate(model.animations):
                self.clip.addItem(f"{a.name}  ({a.duration:.2f} s, {a.kind})", i)
        self.clip.blockSignals(False)
        self.rb_static.setChecked(not (model and model.animations))
        self.rb_anim.setChecked(bool(model and model.animations))
        self._update_clip_info(reset=True)
        self._update_enabled()

    def select_clip(self, index: int):
        set_combo_data(self.clip, index)
        self.rb_anim.setChecked(True)

    def _update_clip_info(self, reset=False):
        m = self._model
        if not m or not m.animations or self.clip.currentIndex() < 0:
            self.clip_info.setText("")
            return
        a = m.animations[self.clip.currentData()]
        nodes = len({c.node for c in a.channels})
        self.clip_info.setText(f"{len(a.channels)} channels on {nodes} node(s) · "
                               f"{a.start:.2f} s → {a.end:.2f} s")
        if reset or self.full_range.isChecked():
            for w, v in ((self.t_start, a.start), (self.t_end, a.end)):
                w.blockSignals(True)
                w.setValue(v)
                w.blockSignals(False)
        if reset or self.auto_dur.isChecked():
            self.duration.blockSignals(True)
            self.duration.setValue(max(a.duration, 0.05))
            self.duration.blockSignals(False)
        if reset:
            self.static_time.blockSignals(True)
            self.static_time.setValue(a.start)
            self.static_time.blockSignals(False)

    def apply(self, s: ConversionSettings):
        a = s.animation
        has = bool(self._model and self._model.animations)
        a.enabled = has and self.rb_anim.isChecked()
        a.clip_index = self.clip.currentData() if self.clip.currentIndex() >= 0 else 0
        a.shape_count = self.shapes.value()
        a.start_time = None if self.full_range.isChecked() else self.t_start.value()
        a.end_time = None if self.full_range.isChecked() else self.t_end.value()
        a.loop_mode = self.loop.currentData()
        a.duration = None if self.auto_dur.isChecked() else self.duration.value()
        a.speed = self.speed.value()
        a.ticks_per_second = self.tps.value()
        a.static_time = self.static_time.value()

    def show_result(self, r: ConversionResult | None, s: ConversionSettings):
        if r is None:
            self.timing_info.setText("")
            return
        anim = r.icn.animation
        secs = playback_seconds(anim, s.animation.ticks_per_second)
        keys = len(anim.frames[0].keys) if anim.frames else 0
        if r.icn.shape_count > 1:
            self.timing_info.setText(
                f"frame_length = <b>{anim.frame_length}</b> ticks · anim_speed = {anim.anim_speed:.2f} · "
                f"{len(anim.frames)} frame records × {keys} keys · one cycle ≈ {secs:.2f} s")
        else:
            self.timing_info.setText("Static icon: 1 shape, 1 frame record, 1 key.")


# ========================================================================= icon.sys

GRADIENT_PRESETS = {
    "Midnight": [(0x10, 0x18, 0x40), (0x10, 0x18, 0x40), (0x40, 0x10, 0x30), (0x40, 0x10, 0x30)],
    "Ocean": [(0x00, 0x30, 0x60), (0x00, 0x40, 0x70), (0x00, 0x10, 0x30), (0x00, 0x20, 0x40)],
    "Sunset": [(0x70, 0x30, 0x10), (0x70, 0x40, 0x10), (0x30, 0x08, 0x30), (0x20, 0x08, 0x40)],
    "Forest": [(0x10, 0x40, 0x18), (0x18, 0x48, 0x20), (0x04, 0x18, 0x08), (0x08, 0x20, 0x10)],
    "Grey": [(0x50, 0x50, 0x50), (0x50, 0x50, 0x50), (0x20, 0x20, 0x20), (0x20, 0x20, 0x20)],
    "Black": [(0, 0, 0)] * 4,
}


class IconSysTab(QWidget):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        d = IconSys()

        g, f = group("Save title")
        self.l1 = QLineEdit(d.title_line1)
        self.l2 = QLineEdit(d.title_line2)
        self.fullwidth = check("Convert to full-width characters (recommended)", True,
                               "The PS2 browser font is designed for Shift-JIS double-byte characters.")
        self.title_info = QLabel()
        self.title_info.setWordWrap(True)
        f.addRow("Line 1:", self.l1)
        f.addRow("Line 2:", self.l2)
        f.addRow(self.fullwidth)
        f.addRow(self.title_info)
        lay.addWidget(g)

        g, f = group("Background gradient")
        self.preset = combo([("Choose a preset…", None)] + [(k, k) for k in GRADIENT_PRESETS])
        grid = QGridLayout()
        self.bg = [ColorButton(QColor(ps2_to_color8(c[0]), ps2_to_color8(c[1]), ps2_to_color8(c[2])),
                               tooltip=t) for c, t in zip(d.bg_colors, ("Upper-left", "Upper-right",
                                                                         "Lower-left", "Lower-right"))]
        grid.addWidget(QLabel("Top:"), 0, 0)
        grid.addWidget(self.bg[0], 0, 1)
        grid.addWidget(self.bg[1], 0, 2)
        grid.addWidget(QLabel("Bottom:"), 1, 0)
        grid.addWidget(self.bg[2], 1, 1)
        grid.addWidget(self.bg[3], 1, 2)
        gw = QWidget()
        gw.setLayout(grid)
        self.transparency = ispin(0, 128, d.bg_transparency,
                                  tip="Background transparency/opacity value (0..128)")
        f.addRow("Preset:", self.preset)
        f.addRow("Corners:", gw)
        f.addRow("Transparency:", self.transparency)
        lay.addWidget(g)

        g, f = group("Lighting")
        self.light_col, self.light_dir = [], []
        for i in range(3):
            c = d.light_colors[i]
            cb = ColorButton(QColor.fromRgbF(*c[:3]), tooltip=f"Light {i + 1} colour")
            dirs = [dspin(-1, 1, d.light_dirs[i][k], 0.05, 2) for k in range(3)]
            self.light_col.append(cb)
            self.light_dir.append(dirs)
            f.addRow(f"Light {i + 1}:", row(cb, QLabel("dir"), *dirs))
        self.ambient = ColorButton(QColor.fromRgbF(*d.ambient[:3]), tooltip="Ambient colour")
        f.addRow("Ambient:", self.ambient)
        f.addRow(hint("Light colours are stored as floats 0..1, directions as x, y, z."))
        lay.addWidget(g)

        g, f = group("Icon files")
        self.fn_normal = QLineEdit(d.icon_normal)
        self.same_copy = check("Copy icon = normal icon", True)
        self.fn_copy = QLineEdit(d.icon_copy)
        self.same_delete = check("Delete icon = normal icon", True)
        self.fn_delete = QLineEdit(d.icon_delete)
        f.addRow("Normal:", self.fn_normal)
        f.addRow(self.same_copy)
        f.addRow("Copy:", self.fn_copy)
        f.addRow(self.same_delete)
        f.addRow("Delete:", self.fn_delete)
        self.fn_info = QLabel()
        self.fn_info.setWordWrap(True)
        f.addRow(self.fn_info)
        lay.addWidget(g)

        g, f = group("File")
        self.btn_load = QPushButton("Load icon.sys…")
        self.btn_save = QPushButton("Save icon.sys…")
        f.addRow(row(self.btn_load, self.btn_save))
        lay.addWidget(g)
        lay.addStretch(1)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(_scroll(inner))
        widgets = [self.l1, self.l2, self.fullwidth, self.transparency, self.ambient, self.fn_normal,
                   self.same_copy, self.fn_copy, self.same_delete, self.fn_delete, *self.bg, *self.light_col]
        for dirs in self.light_dir:
            widgets.extend(dirs)
        connect_all(self._on_change, *widgets)
        self.preset.currentIndexChanged.connect(self._apply_preset)
        self.btn_load.clicked.connect(self._load)
        self.btn_save.clicked.connect(self._save)
        self._on_change()

    def _apply_preset(self):
        key = self.preset.currentData()
        if not key:
            return
        for b, c in zip(self.bg, GRADIENT_PRESETS[key]):
            b.setColor(QColor(*(ps2_to_color8(v) for v in c)))
        self.preset.blockSignals(True)
        self.preset.setCurrentIndex(0)
        self.preset.blockSignals(False)
        self._on_change()

    def _on_change(self):
        self.fn_copy.setEnabled(not self.same_copy.isChecked())
        self.fn_delete.setEnabled(not self.same_delete.isChecked())
        if self.same_copy.isChecked():
            self.fn_copy.setText(self.fn_normal.text())
        if self.same_delete.isChecked():
            self.fn_delete.setText(self.fn_normal.text())
        try:
            raw, off = encode_title(self.l1.text(), self.l2.text(), self.fullwidth.isChecked())
            used = len(raw.rstrip(b"\x00"))
            self.title_info.setObjectName("ok")
            self.title_info.setText(f"{used} / 66 bytes used (Shift-JIS) · line 2 starts at byte {off}")
        except IconSysError as exc:
            self.title_info.setObjectName("error")
            self.title_info.setText(str(exc))
        self.title_info.setStyleSheet("")
        errs = []
        for label, w in (("Normal", self.fn_normal), ("Copy", self.fn_copy), ("Delete", self.fn_delete)):
            e = validate_filename(w.text())
            if e:
                errs.append(f"{label}: {e}")
        self.fn_info.setObjectName("error" if errs else "ok")
        self.fn_info.setText("\n".join(errs) if errs else "Filenames are valid.")
        self.fn_info.setStyleSheet("")
        self.changed.emit()

    def iconsys(self) -> IconSys:
        def col(b: ColorButton):
            c = b.color()
            return (color8_to_ps2(c.red()), color8_to_ps2(c.green()), color8_to_ps2(c.blue()), 0)
        return IconSys(
            title_line1=self.l1.text(), title_line2=self.l2.text(), fullwidth_title=self.fullwidth.isChecked(),
            bg_colors=[col(b) for b in self.bg], bg_transparency=self.transparency.value(),
            light_dirs=[(d[0].value(), d[1].value(), d[2].value(), 0.0) for d in self.light_dir],
            light_colors=[(b.color().redF(), b.color().greenF(), b.color().blueF(), 0.0) for b in self.light_col],
            ambient=(self.ambient.color().redF(), self.ambient.color().greenF(), self.ambient.color().blueF(), 0.0),
            icon_normal=self.fn_normal.text(), icon_copy=self.fn_copy.text(), icon_delete=self.fn_delete.text())

    def set_iconsys(self, s: IconSys):
        ws = [self.l1, self.l2, self.fullwidth, self.transparency, self.fn_normal, self.fn_copy,
              self.fn_delete, self.same_copy, self.same_delete]
        for w in ws:
            w.blockSignals(True)
        self.l1.setText(s.title_line1)
        self.l2.setText(s.title_line2)
        self.fullwidth.setChecked(s.fullwidth_title)
        self.transparency.setValue(min(int(s.bg_transparency), 128))
        for b, c in zip(self.bg, s.bg_colors):
            b.setColor(QColor(*(ps2_to_color8(min(int(v), 128)) for v in c[:3])))
        for b, c in zip(self.light_col, s.light_colors):
            b.setColor(QColor.fromRgbF(*(min(max(float(v), 0.0), 1.0) for v in c[:3])))
        for dirs, v in zip(self.light_dir, s.light_dirs):
            for k in range(3):
                dirs[k].blockSignals(True)
                dirs[k].setValue(float(v[k]))
                dirs[k].blockSignals(False)
        self.ambient.setColor(QColor.fromRgbF(*(min(max(float(v), 0.0), 1.0) for v in s.ambient[:3])))
        self.fn_normal.setText(s.icon_normal)
        self.same_copy.setChecked(s.icon_copy == s.icon_normal)
        self.same_delete.setChecked(s.icon_delete == s.icon_normal)
        self.fn_copy.setText(s.icon_copy)
        self.fn_delete.setText(s.icon_delete)
        for w in ws:
            w.blockSignals(False)
        self._on_change()

    def set_default_title(self, name: str):
        n = name.upper().replace("_", " ").replace("-", " ")
        self.l1.setText(n[:16])
        self.l2.setText(n[16:32].strip())

    def look(self):
        """Values for the viewport (colours as 0..1 floats)."""
        s = self.iconsys()
        bg = [tuple(min(v, 128) / 128.0 for v in c[:3]) for c in s.bg_colors]
        return (bg, [d[:3] for d in s.light_dirs], [c[:3] for c in s.light_colors], s.ambient[:3],
                (s.title_line1, s.title_line2))

    def _load(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load icon.sys", "", "icon.sys (*.sys);;All files (*)")
        if not path:
            return
        try:
            self.set_iconsys(IconSys.read(path))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "icon.sys", f"Could not read the file:\n{exc}")

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save icon.sys", "icon.sys", "icon.sys (*.sys)")
        if not path:
            return
        try:
            self.iconsys().write(path)
        except IconSysError as exc:
            QMessageBox.warning(self, "icon.sys", str(exc))


# =========================================================================== Export

class ExportTab(QWidget):
    exportRequested = Signal(str)   # "folder" | "zip" | "icn" | "static_icn"
    previewRequested = Signal(str)  # "copy" | "delete"

    def __init__(self, parent=None):
        super().__init__(parent)
        inner = QWidget()
        lay = QVBoxLayout(inner)

        g, f = group("Destination")
        self.out_dir = QLineEdit(os.path.join(os.path.expanduser("~"), "PS2 Icons"))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        self.folder = QLineEdit("MYICON")
        self.folder.setMaxLength(31)
        f.addRow("Output folder:", row(self.out_dir, browse, stretch=False))
        f.addRow("Save folder name:", self.folder)
        f.addRow(hint("The save folder (max 31 characters) is created inside the output folder and "
                      "contains icon.sys and the icon file(s)."))
        lay.addWidget(g)

        g, f = group("Icon variants")
        self.copy_variant = combo(variant_kinds(None))
        self.delete_variant = combo(variant_kinds(None))
        self.btn_prev_copy = QPushButton("Preview")
        self.btn_prev_delete = QPushButton("Preview")
        self.btn_prev_copy.setToolTip("Show the copy icon in the viewport")
        self.btn_prev_delete.setToolTip("Show the delete icon in the viewport")
        f.addRow("Copy icon:", row(self.copy_variant, self.btn_prev_copy, stretch=False))
        f.addRow("Delete icon:", row(self.delete_variant, self.btn_prev_delete, stretch=False))
        f.addRow(hint("The PS2 shows the copy icon while the save is being copied and the delete icon "
                      "while it is being deleted. Pick another animation of the model (or a static pose) "
                      "for each. They get their own files (copy.icn / delete.icn unless set in the icon.sys "
                      "tab) and use the normal icon's size, position, shape count and loop settings."))
        lay.addWidget(g)

        g, f = group("Export")
        self.btn_folder = QPushButton("Export save folder")
        self.btn_folder.setObjectName("primary")
        self.btn_zip = QPushButton("Export ZIP archive…")
        self.btn_icn = QPushButton("Export icon file only…")
        self.btn_static = QPushButton("Export static icon file…")
        f.addRow(self.btn_folder)
        f.addRow(row(self.btn_zip, self.btn_icn))
        f.addRow(self.btn_static)
        lay.addWidget(g)

        g, f = group("Verification log")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(180)
        f.addRow(self.log)
        f.addRow(hint("Every exported file is parsed back and compared with the generated data. "
                      "This checks the file structure; it is not a test on PS2 hardware."))
        lay.addWidget(g)
        lay.addStretch(1)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(_scroll(inner))
        self.btn_folder.clicked.connect(lambda: self.exportRequested.emit("folder"))
        self.btn_zip.clicked.connect(lambda: self.exportRequested.emit("zip"))
        self.btn_icn.clicked.connect(lambda: self.exportRequested.emit("icn"))
        self.btn_static.clicked.connect(lambda: self.exportRequested.emit("static_icn"))
        self.btn_prev_copy.clicked.connect(lambda: self.previewRequested.emit("copy"))
        self.btn_prev_delete.clicked.connect(lambda: self.previewRequested.emit("delete"))

    def set_model(self, model: ImportedModel | None):
        """Offer every animation clip of the model as copy/delete content (keeps the current choice)."""
        for cb in (self.copy_variant, self.delete_variant):
            current = cb.currentData()
            cb.blockSignals(True)
            cb.clear()
            for label, kind in variant_kinds(model):
                cb.addItem(label, kind)
            i = cb.findData(current)
            cb.setCurrentIndex(i if i >= 0 else 0)
            cb.blockSignals(False)

    def variant_choice(self, role: str) -> str:
        return (self.copy_variant if role == "copy" else self.delete_variant).currentData() or "normal"

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "Output folder", self.out_dir.text())
        if d:
            self.out_dir.setText(d)

    def set_enabled(self, on: bool):
        for b in (self.btn_folder, self.btn_zip, self.btn_icn, self.btn_static, self.btn_prev_copy,
                  self.btn_prev_delete):
            b.setEnabled(on)

    def append_log(self, text: str):
        self.log.appendPlainText(text)

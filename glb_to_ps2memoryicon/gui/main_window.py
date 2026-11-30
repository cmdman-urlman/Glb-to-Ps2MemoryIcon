"""Glb to Ps2MemoryIcon main window."""
from __future__ import annotations

import os
import tempfile
import traceback

import numpy as np

from PySide6.QtCore import QObject, QRunnable, QSettings, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import (QDockWidget, QFileDialog, QLabel, QMainWindow, QMessageBox,
                               QTabWidget, QToolBar)

from .. import APP_NAME, __version__
from ..core.animation_converter import playback_seconds
from ..core.converter import ConversionResult, ConversionSettings, convert
from ..core.export_manager import export_folder, export_zip, sanitize_dirname
from ..core.glb_importer import GlbImportError, ImportedModel, load_glb
from ..core.iconsys_writer import IconSys, IconSysError
from ..core.ps2_icn_reader import icn_float_positions, read_icn
from ..core.scene_evaluator import SceneEvaluator
from ..core.texture_converter import a1b5g5r5_to_rgba
from ..core.variants import build_icon_variants, describe_kind, variant_settings
from ..sample_models import write_sample
from .preview_renderer import IconPreviewData, OriginalPreviewData, PreviewWidget
from .project_panel import ProjectPanel
from .tabs import AnimationTab, ExportTab, IconSysTab, ModelTab, TextureTab
from .timeline import TimelineWidget

MODEL_EXTS = (".glb", ".gltf")


class _Signals(QObject):
    done = Signal(int, object, object)     # generation, result, error string


class _ConvertJob(QRunnable):
    def __init__(self, gen, model, evaluator, settings, override):
        super().__init__()
        self.gen, self.model, self.ev, self.settings, self.override = gen, model, evaluator, settings, override
        self.signals = _Signals()

    def run(self):
        try:
            r = convert(self.model, self.ev, self.settings, self.override)
            self.signals.done.emit(self.gen, r, None)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self.signals.done.emit(self.gen, None, str(exc))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1500, 920)
        self.setAcceptDrops(True)
        self.qsettings = QSettings("Glb-to-Ps2MemoryIcon", "Glb-to-Ps2MemoryIcon")
        self.model: ImportedModel | None = None
        self.evaluator: SceneEvaluator | None = None
        self.result: ConversionResult | None = None
        self.settings = ConversionSettings()
        self.override = None
        self._gen = 0
        self._pool = QThreadPool.globalInstance()
        self._jobs = set()
        self._first_result = False
        self.inspect_mode = False

        # central viewport
        self.viewport = PreviewWidget()
        self.setCentralWidget(self.viewport)

        # left: project
        self.project = ProjectPanel()
        left = QDockWidget("Project", self)
        left.setObjectName("project")
        left.setWidget(self.project)
        left.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        left.setMinimumWidth(310)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, left)

        # right: tabs
        self.tabs = QTabWidget()
        self.model_tab = ModelTab()
        self.tex_tab = TextureTab()
        self.anim_tab = AnimationTab()
        self.sys_tab = IconSysTab()
        self.export_tab = ExportTab()
        self.tabs.addTab(self.model_tab, "Model")
        self.tabs.addTab(self.tex_tab, "Textures")
        self.tabs.addTab(self.anim_tab, "Animation")
        self.tabs.addTab(self.sys_tab, "icon.sys")
        self.tabs.addTab(self.export_tab, "Export")
        right = QDockWidget("Properties", self)
        right.setObjectName("properties")
        right.setWidget(self.tabs)
        right.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        right.setMinimumWidth(390)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, right)

        # bottom: timeline
        self.timeline = TimelineWidget()
        bottom = QDockWidget("Animation timeline", self)
        bottom.setObjectName("timeline")
        bottom.setWidget(self.timeline)
        bottom.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, bottom)

        self._build_toolbar()
        self._build_menu()
        self.status = QLabel("Ready")
        self.statusBar().addWidget(self.status, 1)

        # debounce conversion
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(180)
        self._debounce.timeout.connect(self._start_conversion)

        # signals
        self.project.changed.connect(self.schedule_convert)
        self.project.clipActivated.connect(self._activate_clip)
        self.project.drop.btn_open.clicked.connect(self.open_dialog)
        for key, act in self.project.drop.sample_actions.items():
            act.triggered.connect(lambda _=False, k=key: self.open_sample(k))
        for t in (self.model_tab, self.tex_tab, self.anim_tab):
            t.changed.connect(self.schedule_convert)
        self.tex_tab.overrideChanged.connect(self._set_override)
        self.sys_tab.changed.connect(self._update_look)
        self.export_tab.exportRequested.connect(self.do_export)
        self.export_tab.previewRequested.connect(self.preview_variant)
        self.timeline.phaseScrubbed.connect(self.viewport.set_phase)
        self.timeline.playToggled.connect(self._set_playing)
        self.viewport.phaseChanged.connect(self.timeline.set_phase)
        self._update_look()
        self._update_enabled()

    # ---------------------------------------------------------------- UI
    def _build_toolbar(self):
        tb = QToolBar("View")
        tb.setObjectName("viewbar")
        tb.setMovable(False)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb)
        grp = QActionGroup(self)
        self.view_actions = {}
        for key, label, tip in (("ps2", "PS2 Icon", "Converted icon"), ("original", "Original", "Source GLB"),
                                ("split", "Compare", "Original and converted side by side"),
                                ("browser", "Browser Preview", "Simulated memory-card browser screen")):
            a = QAction(label, self, checkable=True)
            a.setToolTip(tip)
            a.triggered.connect(lambda _=False, k=key: self._set_mode(k))
            grp.addAction(a)
            tb.addAction(a)
            self.view_actions[key] = a
        self.view_actions["ps2"].setChecked(True)
        tb.addSeparator()
        self.act_wire = QAction("Wireframe", self, checkable=True)
        self.act_wire.setShortcut("W")
        self.act_wire.toggled.connect(lambda on: self._viewport_attr("wireframe", on))
        self.act_bg = QAction("Background", self, checkable=True, checked=True)
        self.act_bg.setToolTip("Show the icon.sys background gradient")
        self.act_bg.toggled.connect(lambda on: self._viewport_attr("show_background", on))
        self.act_grid = QAction("Grid", self, checkable=True, checked=True)
        self.act_grid.toggled.connect(lambda on: self._viewport_attr("show_grid", on))
        self.act_nearest = QAction("Pixelated texture", self, checkable=True)
        self.act_nearest.toggled.connect(lambda on: self._viewport_attr("nearest_filter", on))
        for a in (self.act_wire, self.act_bg, self.act_grid, self.act_nearest):
            tb.addAction(a)
        tb.addSeparator()
        lgrp = QActionGroup(self)
        self.light_actions = {}
        for key, label in (("ps2", "PS2 lights"), ("studio", "Studio lights"), ("unlit", "Unlit")):
            a = QAction(label, self, checkable=True)
            a.triggered.connect(lambda _=False, k=key: self._viewport_attr("lighting", k))
            lgrp.addAction(a)
            tb.addAction(a)
            self.light_actions[key] = a
        self.light_actions["ps2"].setChecked(True)
        tb.addSeparator()
        reset = QAction("Reset view", self)
        reset.setShortcut("F")
        reset.triggered.connect(self.viewport.reset_view)
        tb.addAction(reset)

    def _build_menu(self):
        mb = self.menuBar()
        fm = mb.addMenu("&File")
        a = fm.addAction("&Open model…")
        a.setShortcut(QKeySequence.StandardKey.Open)
        a.triggered.connect(self.open_dialog)
        sm = fm.addMenu("Open &sample")
        for key in self.project.drop.sample_actions:
            sm.addAction(key.replace("_", " ").title()).triggered.connect(
                lambda _=False, k=key: self.open_sample(k))
        a = fm.addAction("&Inspect existing PS2 icon…")
        a.triggered.connect(self.inspect_icn)
        fm.addSeparator()
        a = fm.addAction("&Export save folder")
        a.setShortcut("Ctrl+E")
        a.triggered.connect(lambda: self.do_export("folder"))
        a = fm.addAction("Export &ZIP…")
        a.triggered.connect(lambda: self.do_export("zip"))
        a = fm.addAction("Save preview &screenshot…")
        a.triggered.connect(self._screenshot)
        fm.addSeparator()
        a = fm.addAction("&Quit")
        a.setShortcut(QKeySequence.StandardKey.Quit)
        a.triggered.connect(self.close)
        vm = mb.addMenu("&View")
        for key, act in self.view_actions.items():
            vm.addAction(act)
        vm.addSeparator()
        vm.addAction(self.act_wire)
        vm.addAction(self.act_bg)
        vm.addAction(self.act_grid)
        play = QAction("Play / pause", self)
        play.setShortcut("Space")
        play.triggered.connect(lambda: self.timeline.btn_play.toggle())
        self.addAction(play)
        vm.addAction(play)
        hm = mb.addMenu("&Help")
        hm.addAction("&Quick start").triggered.connect(self._quick_start)
        hm.addAction("&About the PS2 icon format").triggered.connect(self._format_help)
        hm.addAction("A&bout").triggered.connect(self._about)

    def _viewport_attr(self, name, value):
        setattr(self.viewport, name, value)
        self.viewport.update()

    def _set_mode(self, key):
        self.viewport.mode = key
        self.viewport.update()

    def _set_playing(self, on):
        self.viewport.playing = on

    def _update_enabled(self):
        has = self.result is not None and not self.inspect_mode
        self.export_tab.set_enabled(has)

    def _update_look(self):
        bg, dirs, cols, amb, title = self.sys_tab.look()
        self.viewport.set_iconsys_look(bg, dirs, cols, amb, title)

    def _activate_clip(self, index):
        self.anim_tab.select_clip(index)
        self.tabs.setCurrentWidget(self.anim_tab)

    def _set_override(self, img):
        self.override = img
        self.schedule_convert()

    # ------------------------------------------------------------ loading
    def open_dialog(self):
        start = self.qsettings.value("last_dir", os.path.expanduser("~"))
        path, _ = QFileDialog.getOpenFileName(self, "Open glTF model", start,
                                              "glTF models (*.glb *.gltf);;All files (*)")
        if path:
            self.qsettings.setValue("last_dir", os.path.dirname(path))
            self.load_model(path)

    def open_sample(self, key):
        folder = os.path.join(tempfile.gettempdir(), "Glb-to-Ps2MemoryIcon samples")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{key}.glb")
        write_sample(key, path)
        self.load_model(path, display_name=key)

    def load_model(self, path, display_name=None):
        self.status.setText(f"Loading {os.path.basename(path)}…")
        self.repaint()
        try:
            model = load_glb(path)
            evaluator = SceneEvaluator(model)
        except GlbImportError as exc:
            QMessageBox.warning(self, "Import failed", str(exc))
            self.status.setText("Import failed")
            return
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            QMessageBox.critical(self, "Import failed", f"Unexpected error while reading the file:\n{exc}")
            self.status.setText("Import failed")
            return
        self.inspect_mode = False
        self.model, self.evaluator = model, evaluator
        self.override = None
        self.tex_tab.override = None
        self.tex_tab.btn_clear.setEnabled(False)
        self.project.set_model(model)
        self.anim_tab.set_model(model)
        self.export_tab.set_model(model)
        name = display_name or model.name
        self.sys_tab.set_default_title(name)
        self.export_tab.folder.setText(sanitize_dirname(name.upper())[:31])
        self._first_result = True
        self.viewport.set_original(None)
        self.setWindowTitle(f"{APP_NAME} — {os.path.basename(path)}")
        self.schedule_convert(immediate=True)

    # ---------------------------------------------------------- conversion
    def collect_settings(self) -> ConversionSettings:
        s = ConversionSettings()
        self.project.apply(s)
        self.model_tab.apply(s)
        self.tex_tab.apply(s)
        self.anim_tab.apply(s)
        return s

    def schedule_convert(self, immediate=False):
        if self.model is None:
            return
        self.status.setText("Converting…")
        if immediate:
            self._start_conversion()
        else:
            self._debounce.start()

    def _start_conversion(self):
        if self.model is None:
            return
        self._gen += 1
        self.settings = self.collect_settings()
        job = _ConvertJob(self._gen, self.model, self.evaluator, self.settings.copy(), self.override)
        job.signals.done.connect(self._conversion_done)
        self._jobs.add(job.signals)
        self._pool.start(job)

    def _conversion_done(self, gen, result, error):
        self._jobs = {s for s in self._jobs if s is not self.sender()}
        if gen != self._gen:
            return
        if error:
            self.result = None
            self.project.set_messages([], [error])
            self.status.setText("Conversion failed")
            self._update_enabled()
            return
        self.result = result
        s = self.settings
        r = result
        self._show_result_in_viewport(r, s, reset_camera=self._first_result)
        if self._first_result:
            self._first_result = False
        n = r.icn.shape_count
        # tabs
        self.model_tab.show_result(r, self.model)
        self.tex_tab.show_result(r)
        self.anim_tab.show_result(r, s)
        self.project.set_messages(r.warnings + self.model.warnings)
        self.status.setText(
            f"{r.geometry.output_triangles} triangles · {n} shape(s) · "
            f"{'RLE' if r.icn.compress_texture else 'raw'} texture · {r.size / 1024:.1f} KiB")
        self._update_enabled()

    def _show_result_in_viewport(self, r: ConversionResult, s: ConversionSettings, reset_camera=False):
        """Converted icon, aligned original model and timeline for a conversion result."""
        g = r.geometry
        preview = IconPreviewData.from_icn_arrays(g.float_shapes, g.float_normals, g.float_uvs, r.icn.colors,
                                                  a1b5g5r5_to_rgba(r.texture16), r.icn.animation)
        self.viewport.set_icon(preview, reset_camera=reset_camera)
        clip = r.clip
        a = s.animation
        start = clip.start if (clip and a.start_time is None) else (a.start_time or 0.0)
        end = clip.end if (clip and a.end_time is None) else (a.end_time or 0.0)
        pose = self.model.animations[a.clip_index] if (
            self.model.animations and 0 <= a.clip_index < len(self.model.animations)) else None
        self.viewport.set_original(OriginalPreviewData(
            evaluator=self.evaluator, model=self.model, clip=clip, start=start, end=end,
            pingpong=(a.loop_mode == "pingpong"), fit=r.geometry.fit,
            static_time=a.static_time if pose is not None else 0.0))
        n = r.icn.shape_count
        cyc = playback_seconds(r.icn.animation, a.ticks_per_second) if n > 1 else 0.0
        markers = []
        if n > 1 and r.icn.animation.frames:
            length = max(r.icn.animation.frame_length, 1)
            for fr in r.icn.animation.frames:
                for t, v in fr.keys:
                    if v >= 0.999 and t < length:
                        markers.append((t / length, fr.shape_id))
        self.viewport.cycle_seconds = cyc if cyc > 0 else 1.0
        self.timeline.set_animation(cyc, r.icn.animation.frame_length, markers, n,
                                    clip_range=(start, end) if clip else None)

    def preview_variant(self, role: str):
        """Show the copy or delete icon in the viewport until the next settings change."""
        if self.result is None or self.model is None or self.inspect_mode:
            return
        kind = self.export_tab.variant_choice(role)
        try:
            s = variant_settings(self.settings, kind, self.model, self.result)
            r = self.result if kind == "normal" else convert(self.model, self.evaluator, s, self.override)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Preview", f"Could not convert the {role} icon:\n{exc}")
            return
        self._show_result_in_viewport(r, s if kind != "normal" else self.settings)
        self.project.set_messages([f"{role} icon: {w}" for w in r.warnings] + self.model.warnings)
        self.status.setText(
            f"Previewing the {role} icon ({describe_kind(kind, self.model)}): {r.geometry.output_triangles} "
            f"triangles · {r.icn.shape_count} shape(s) · {r.size / 1024:.1f} KiB — change any setting to "
            f"return to the normal icon")

    def _pose_clip(self):
        m = self.model
        a = self.settings.animation
        if m and m.animations and 0 <= a.clip_index < len(m.animations):
            return m.animations[a.clip_index]
        return None

    # -------------------------------------------------------------- export
    def _variant_result(self, kind: str) -> ConversionResult:
        if kind == "normal":
            return self.result
        s = variant_settings(self.settings, kind, self.model, self.result)
        return convert(self.model, self.evaluator, s, self.override)

    def _build_variants(self, iconsys: IconSys):
        b = build_icon_variants(self.model, self.evaluator, self.settings, self.result, iconsys,
                                self.export_tab.variant_choice("copy"), self.export_tab.variant_choice("delete"),
                                self.override)
        log = self.export_tab.append_log
        for role, kind in (("copy", self.export_tab.variant_choice("copy")),
                           ("delete", self.export_tab.variant_choice("delete"))):
            fn = b.iconsys.icon_copy if role == "copy" else b.iconsys.icon_delete
            log(f"  {role} icon: {describe_kind(kind, self.model)} → {fn}")
        for n in b.notes:
            log(f"  note: {n}")
        return b.variants, b.iconsys

    def do_export(self, kind: str):
        if self.result is None or self.inspect_mode:
            QMessageBox.information(self, "Export", "Load and convert a model first.")
            return
        log = self.export_tab.append_log
        try:
            iconsys = self.sys_tab.iconsys()
            errors = iconsys.validate()
            if errors and kind in ("folder", "zip"):
                QMessageBox.warning(self, "icon.sys", "Please fix the icon.sys settings first:\n\n"
                                    + "\n".join(errors))
                self.tabs.setCurrentWidget(self.sys_tab)
                return
            if kind in ("icn", "static_icn"):
                r = self.result if kind == "icn" else self._variant_result("static")
                default = iconsys.icon_normal if kind == "icn" else "static.icn"
                path, _ = QFileDialog.getSaveFileName(self, "Save PS2 icon", default,
                                                      "PS2 icon (*.icn *.ico);;All files (*)")
                if not path:
                    return
                with open(path, "wb") as fh:
                    fh.write(r.data)
                back, rep = read_icn(path)
                ok = back.vertex_count == r.icn.vertex_count and rep.end_offset == len(r.data)
                log(f"Saved {path} ({len(r.data)} bytes) — parsed back: {back.vertex_count} vertices, "
                    f"{back.shape_count} shapes, {'OK' if ok else 'MISMATCH'}")
                return
            variants, iconsys = self._build_variants(iconsys)
            folder = sanitize_dirname(self.export_tab.folder.text() or "PS2ICON")
            if kind == "folder":
                base = self.export_tab.out_dir.text().strip()
                if not base:
                    QMessageBox.warning(self, "Export", "Choose an output folder.")
                    return
                out = os.path.join(base, folder)
                if os.path.isdir(out) and os.listdir(out):
                    if QMessageBox.question(self, "Export", f"'{out}' already exists. Overwrite its files?") \
                            != QMessageBox.StandardButton.Yes:
                        return
                rep = export_folder(out, iconsys, variants)
            else:
                path, _ = QFileDialog.getSaveFileName(self, "Export ZIP", f"{folder}.zip", "ZIP archive (*.zip)")
                if not path:
                    return
                rep = export_zip(path, folder, iconsys, variants)
        except (IconSysError, OSError, ValueError) as exc:
            QMessageBox.warning(self, "Export failed", str(exc))
            log(f"Export failed: {exc}")
            return
        log(f"── Export to {rep.output}")
        for c in rep.checks:
            log(f"  ✔ {c}")
        for e in rep.errors:
            log(f"  ✖ {e}")
        if rep.ok:
            log("  Files: " + ", ".join(f"{k} ({v} B)" for k, v in rep.files.items()))
            self.status.setText(f"Exported to {rep.output}")
            self.tabs.setCurrentWidget(self.export_tab)
        else:
            QMessageBox.warning(self, "Export", "Verification failed - nothing was written:\n\n"
                                + "\n".join(rep.errors))

    # -------------------------------------------------------------- inspect
    def inspect_icn(self):
        path, _ = QFileDialog.getOpenFileName(self, "Inspect PS2 icon", "",
                                              "PS2 icons (*.icn *.ico);;All files (*)")
        if not path:
            return
        try:
            icn, rep = read_icn(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Inspect", f"Could not parse the icon:\n{exc}")
            return
        tex = a1b5g5r5_to_rgba(icn.texture) if icn.texture is not None else \
            np.full((128, 128, 4), 200, dtype=np.uint8)
        data = IconPreviewData.from_icn_arrays(icn_float_positions(icn), icn.normals[:, :3] / 4096.0,
                                               icn.uvs / 4096.0, icn.colors, tex, icn.animation)
        self.inspect_mode = True
        self.model = None
        self.result = None
        self.viewport.set_original(None)
        self.viewport.set_icon(data, reset_camera=True)
        self._set_mode("ps2")
        self.view_actions["ps2"].setChecked(True)
        anim = icn.animation
        tps = self.anim_tab.tps.value()
        cyc = playback_seconds(anim, tps) if icn.shape_count > 1 else 0.0
        self.viewport.cycle_seconds = cyc or 1.0
        markers = []
        for fr in anim.frames:
            for t, v in fr.keys:
                if v >= 0.999 and anim.frame_length and t < anim.frame_length:
                    markers.append((t / anim.frame_length, fr.shape_id))
        self.timeline.set_animation(cyc, anim.frame_length, markers, icn.shape_count)
        sys_path = os.path.join(os.path.dirname(path), "icon.sys")
        sys_note = ""
        if os.path.exists(sys_path):
            try:
                self.sys_tab.set_iconsys(IconSys.read(sys_path))
                sys_note = "<br>icon.sys from the same folder loaded into the icon.sys tab."
            except Exception as exc:  # noqa: BLE001
                sys_note = f"<br>icon.sys present but unreadable: {exc}"
        self.project.set_model(None, f"<b>Inspecting</b> {os.path.basename(path)}")
        self.export_tab.set_model(None)
        self.project.set_messages(rep.warnings)
        self._update_enabled()
        QMessageBox.information(self, "PS2 icon", (
            f"<b>{os.path.basename(path)}</b> — {rep.file_size} bytes<br>"
            f"Magic 0x{icn.magic:08X}, texture type 0x{icn.texture_type:02X}<br>"
            f"{icn.vertex_count} vertices ({icn.vertex_count // 3} triangles), {icn.shape_count} shape(s)<br>"
            f"Animation: frame_length {anim.frame_length}, speed {anim.anim_speed:g}, "
            f"offset {anim.play_offset}, {len(anim.frames)} frame record(s)<br>"
            f"Segments: vertices @20, animation @{rep.animation_offset}, texture @{rep.texture_offset} "
            f"({rep.texture_bytes} bytes)" + sys_note
            + ("<br><br>Warnings:<br>" + "<br>".join(rep.warnings) if rep.warnings else "")))

    # ---------------------------------------------------------------- misc
    def _screenshot(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save screenshot", "preview.png", "PNG (*.png)")
        if path:
            self.viewport.grab_image().save(path)

    def _quick_start(self):
        QMessageBox.information(self, "Quick start", (
            "<ol><li>Drop a <b>.glb</b> file onto the window (or use <i>Open sample</i>).</li>"
            "<li>Adjust size and orientation on the left; check the result in the viewport.</li>"
            "<li><b>Animation</b> tab: pick a clip and the number of shapes, or choose a static icon.</li>"
            "<li><b>Textures</b> tab: inspect the 128×128 atlas.</li>"
            "<li><b>icon.sys</b> tab: title, background colours and lights. Try <i>Browser Preview</i>.</li>"
            "<li><b>Export</b> tab: write the save folder (icon.sys + icon file) or a ZIP.</li></ol>"
            "Copy the folder to a memory card with a save manager (e.g. uLaunchELF, mymc+ or PCSX2's "
            "folder memory cards).<br><br>Mouse: left-drag rotate · right/shift-drag pan · wheel zoom · "
            "double-click reset."))

    def _format_help(self):
        QMessageBox.information(self, "PS2 icon format", (
            "<b>.icn</b>: 20-byte header (magic 0x00010000, shape count, texture type, 1.0f, vertex count), "
            "unindexed triangle vertices with one 4.12 fixed-point position per shape plus normal, UV and "
            "RGBA colour, an animation segment of per-shape weight keys, and a 128×128 A1B5G5R5 texture "
            "(optionally RLE compressed).<br><br><b>icon.sys</b>: 964 bytes, 'PS2D' magic, Shift-JIS title "
            "with a line-break offset, four background corner colours, three directional lights, ambient "
            "light and the three icon filenames.<br><br>Sources: Martin Åkesson's PS2 Icon Format v0.5, "
            "ps2iconsys, mymc and icondumper2. Some fields (exact animation tick rate, the alpha bit, "
            "vertex w) are undocumented; see README for the choices made."))

    def _about(self):
        QMessageBox.about(self, f"About {APP_NAME}", (
            f"<b>{APP_NAME}</b> {__version__}<br>Converts glTF models to PlayStation 2 memory card icons."
            "<br><br>Exported files are verified by parsing them back. Compatibility with real hardware "
            "depends on details that are not publicly documented and has not been verified by this tool."))

    # --------------------------------------------------------- drag & drop
    def _drop_path(self, e):
        if e.mimeData().hasUrls():
            for u in e.mimeData().urls():
                p = u.toLocalFile()
                if p.lower().endswith(MODEL_EXTS):
                    return p
        return None

    def dragEnterEvent(self, e):
        if self._drop_path(e):
            e.acceptProposedAction()
            self.project.drop.set_hover(True)

    def dragLeaveEvent(self, e):
        self.project.drop.set_hover(False)

    def dropEvent(self, e):
        self.project.drop.set_hover(False)
        p = self._drop_path(e)
        if p:
            e.acceptProposedAction()
            self.load_model(p)

    def closeEvent(self, e):
        self._pool.waitForDone(3000)
        super().closeEvent(e)

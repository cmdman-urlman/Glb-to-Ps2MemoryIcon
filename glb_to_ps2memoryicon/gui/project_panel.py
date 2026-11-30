"""Left sidebar: project (file, contents, warnings) and import settings."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QFrame, QLabel, QMenu, QPushButton, QScrollArea, QTreeWidget,
                               QTreeWidgetItem, QVBoxLayout, QWidget)

from ..core.converter import ConversionSettings
from ..core.glb_importer import ImportedModel
from ..sample_models import SAMPLES
from .widgets import combo, connect_all, dspin, group, hint, row


class DropZone(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("dropzone")
        lay = QVBoxLayout(self)
        self.title = QLabel("<b>Drop a .glb file here</b>")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub = hint("glTF 2.0 binary (.glb) or .gltf with embedded or neighbouring files")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.btn_open = QPushButton("Open model…")
        self.btn_open.setObjectName("primary")
        self.btn_sample = QPushButton("Open sample ▾")
        menu = QMenu(self.btn_sample)
        self.sample_actions = {}
        for key in SAMPLES:
            self.sample_actions[key] = menu.addAction(key.replace("_", " ").title())
        self.btn_sample.setMenu(menu)
        lay.addWidget(self.title)
        lay.addWidget(sub)
        lay.addWidget(row(self.btn_open, self.btn_sample))

    def set_hover(self, on: bool):
        self.setProperty("hover", "true" if on else "false")
        self.style().unpolish(self)
        self.style().polish(self)


class ProjectPanel(QWidget):
    changed = Signal()
    clipActivated = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        self.drop = DropZone()
        lay.addWidget(self.drop)

        g, f = group("Model")
        self.file_label = QLabel("No model loaded")
        self.file_label.setWordWrap(True)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setMinimumHeight(170)
        f.addRow(self.file_label)
        f.addRow(self.tree)
        lay.addWidget(g)

        g, f = group("Import settings")
        self.size = dspin(0.25, 7.5, 3.0, 0.1, 2, " units",
                          "Icon size in PS2 units (1 unit = 4096 in the file). Coordinates must stay "
                          "within ±7.99.")
        self.fit = combo([("Height", "height"), ("Largest dimension", "largest")])
        self.place = combo([("Standing on the ground", "ground"), ("Centred", "center")])
        self.yaw = dspin(-180, 180, 0, 15, 1, "°", "Turn the model around the vertical axis")
        self.pitch = dspin(-180, 180, 0, 15, 1, "°", "Tilt the model (e.g. -90 for Z-up exports)")
        self.off_x = dspin(-4, 4, 0, 0.05, 2)
        self.off_y = dspin(-4, 4, 0, 0.05, 2)
        self.off_z = dspin(-4, 4, 0, 0.05, 2)
        f.addRow("Size:", self.size)
        f.addRow("Fit by:", self.fit)
        f.addRow("Placement:", self.place)
        f.addRow("Turn:", self.yaw)
        f.addRow("Tilt:", self.pitch)
        f.addRow("Offset X / Y / Z:", row(self.off_x, self.off_y, self.off_z, stretch=False))
        f.addRow(hint("glTF models are Y-up; the converter flips them into the PS2's Y-down icon space "
                      "automatically."))
        lay.addWidget(g)

        g, f = group("Messages")
        self.messages = QLabel("—")
        self.messages.setWordWrap(True)
        self.messages.setTextFormat(Qt.TextFormat.RichText)
        f.addRow(self.messages)
        lay.addWidget(g)
        lay.addStretch(1)

        sa = QScrollArea()
        sa.setWidgetResizable(True)
        sa.setWidget(inner)
        sa.setFrameShape(QScrollArea.Shape.NoFrame)
        sa.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(sa)
        connect_all(self.changed.emit, self.size, self.fit, self.place, self.yaw, self.pitch,
                    self.off_x, self.off_y, self.off_z)
        self.tree.itemDoubleClicked.connect(self._on_item)

    def _on_item(self, item, _col):
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if isinstance(data, tuple) and data[0] == "anim":
            self.clipActivated.emit(data[1])

    def apply(self, s: ConversionSettings):
        g = s.geometry
        g.target_size = self.size.value()
        g.fit_axis = self.fit.currentData()
        g.placement = self.place.currentData()
        g.yaw_degrees = self.yaw.value()
        g.pitch_degrees = self.pitch.value()
        g.offset = (self.off_x.value(), self.off_y.value(), self.off_z.value())

    def set_model(self, model: ImportedModel | None, label: str = ""):
        self.tree.clear()
        if model is None:
            self.file_label.setText(label or "No model loaded")
            return
        st = model.stats()
        self.file_label.setText(
            f"<b>{model.name}</b><br>{st['triangles']} triangles · {st['vertices']} vertices · "
            f"{st['materials']} material(s) · {st['textures']} texture(s)")
        root_m = QTreeWidgetItem([f"Meshes ({st['meshes']})"])
        for m in model.meshes:
            tris = sum(len(p.triangles) for p in m.primitives)
            morph = max((len(p.targets) for p in m.primitives), default=0)
            extra = f", {morph} morph targets" if morph else ""
            QTreeWidgetItem(root_m, [f"{m.name} — {tris} tris, {len(m.primitives)} part(s){extra}"])
        root_mat = QTreeWidgetItem([f"Materials ({st['materials']})"])
        for mat in model.materials:
            tex = "textured" if mat.image_index is not None else "colour only"
            QTreeWidgetItem(root_mat, [f"{mat.name} — {tex}"])
        root_s = QTreeWidgetItem([f"Skins ({st['skins']})"])
        for s in model.skins:
            QTreeWidgetItem(root_s, [f"{s.name} — {len(s.joints)} joints"])
        root_a = QTreeWidgetItem([f"Animations ({st['animations']}) — double-click to use"])
        for i, a in enumerate(model.animations):
            it = QTreeWidgetItem(root_a, [f"{a.name} — {a.duration:.2f} s, {a.kind}"])
            it.setData(0, Qt.ItemDataRole.UserRole, ("anim", i))
        for r in (root_m, root_mat, root_s, root_a):
            self.tree.addTopLevelItem(r)
        root_a.setExpanded(True)
        root_mat.setExpanded(True)

    def set_messages(self, warnings: list[str], errors: list[str] | None = None):
        parts = [f"<span style='color:#ff7b7b'>✖ {e}</span>" for e in (errors or [])]
        parts += [f"<span style='color:#ffb86b'>⚠ {w}</span>" for w in warnings]
        self.messages.setText("<br>".join(parts) if parts else "<span style='color:#7bdc9a'>✔ No problems</span>")

"""OpenGL 3.3 core preview renderer (QOpenGLWidget).

Shows the original glTF model, the converted PS2 icon (shape-blended exactly as
the exported keys describe), a side-by-side comparison, and a simulated memory
card browser screen using the icon.sys background gradient and lights.

PS2 lighting preview: colour = texture * vertex_colour/128 * (ambient + sum of
max(0, N.L_i) * light_colour_i).  Light directions are interpreted the same way
as mymc's icon renderer.  This is an approximation of the PS2 browser, not an
emulation of it.
"""
from __future__ import annotations

import ctypes
import math
import time
from dataclasses import dataclass

import numpy as np
from OpenGL import GL
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen, QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QWidget

from ..core.ps2_icn_reader import evaluate_shape_weights
from ..core.ps2_icn_writer import IcnAnimation

MESH_VS = """
#version 330 core
layout(location=0) in vec3 a_pos;
layout(location=1) in vec3 a_nrm;
layout(location=2) in vec2 a_uv;
layout(location=3) in vec4 a_col;
uniform mat4 u_mvp;
uniform mat4 u_model;
out vec3 v_n;
out vec2 v_uv;
out vec4 v_col;
void main() {
    gl_Position = u_mvp * vec4(a_pos, 1.0);
    v_n = mat3(u_model) * a_nrm;
    v_uv = a_uv;
    v_col = a_col;
}
"""

MESH_FS = """
#version 330 core
in vec3 v_n;
in vec2 v_uv;
in vec4 v_col;
uniform sampler2D u_tex;
uniform int u_use_tex;
uniform int u_lighting;
uniform vec3 u_ldir[3];
uniform vec3 u_lcol[3];
uniform vec3 u_amb;
uniform vec4 u_tint;
uniform int u_wire;
uniform vec4 u_wire_col;
uniform int u_cutout;
out vec4 o_col;
void main() {
    if (u_wire == 1) { o_col = u_wire_col; return; }
    vec4 tex = (u_use_tex == 1) ? texture(u_tex, v_uv) : vec4(1.0);
    if (u_cutout == 1 && tex.a < 0.5) discard;
    vec4 base = tex * v_col * u_tint;
    vec3 n = normalize(v_n);
    if (!gl_FrontFacing) n = -n;
    vec3 c = base.rgb;
    if (u_lighting == 1) {
        vec3 l = u_amb;
        for (int i = 0; i < 3; i++) {
            l += max(dot(n, u_ldir[i]), 0.0) * u_lcol[i];
        }
        c = base.rgb * l;
    }
    o_col = vec4(clamp(c, 0.0, 1.0), 1.0);
}
"""

BG_VS = """
#version 330 core
layout(location=0) in vec2 a_pos;
layout(location=1) in vec3 a_col;
out vec3 v_col;
void main() { gl_Position = vec4(a_pos, 0.999, 1.0); v_col = a_col; }
"""

BG_FS = """
#version 330 core
in vec3 v_col;
out vec4 o_col;
void main() { o_col = vec4(v_col, 1.0); }
"""

LINE_VS = """
#version 330 core
layout(location=0) in vec3 a_pos;
uniform mat4 u_mvp;
void main() { gl_Position = u_mvp * vec4(a_pos, 1.0); }
"""

LINE_FS = """
#version 330 core
uniform vec4 u_col;
out vec4 o_col;
void main() { o_col = u_col; }
"""


def default_surface_format() -> QSurfaceFormat:
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    return fmt


# ------------------------------------------------------------------ matrices

def perspective(fovy, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fovy) / 2)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1
    return m


def look_at(eye, target, up=(0, 1, 0)):
    eye, target, up = (np.asarray(v, dtype=np.float64) for v in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f) or 1
    s = np.cross(f, up)
    s /= np.linalg.norm(s) or 1
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    return m


def _compile(vs, fs):
    def sh(src, kind):
        s = GL.glCreateShader(kind)
        GL.glShaderSource(s, src)
        GL.glCompileShader(s)
        if not GL.glGetShaderiv(s, GL.GL_COMPILE_STATUS):
            raise RuntimeError(GL.glGetShaderInfoLog(s).decode())
        return s
    p = GL.glCreateProgram()
    v, f = sh(vs, GL.GL_VERTEX_SHADER), sh(fs, GL.GL_FRAGMENT_SHADER)
    GL.glAttachShader(p, v)
    GL.glAttachShader(p, f)
    GL.glLinkProgram(p)
    if not GL.glGetProgramiv(p, GL.GL_LINK_STATUS):
        raise RuntimeError(GL.glGetProgramInfoLog(p).decode())
    GL.glDeleteShader(v)
    GL.glDeleteShader(f)
    return p


# ------------------------------------------------------------------ GPU mesh

class GpuMesh:
    """Unindexed triangle mesh: dynamic positions, static normal/uv/colour."""

    def __init__(self):
        self.vao = GL.glGenVertexArrays(1)
        self.vbo_pos, self.vbo_nrm, self.vbo_uv, self.vbo_col = GL.glGenBuffers(4)
        self.count = 0
        self.ranges: list[tuple[int, int, int | None, tuple]] = []  # start, count, tex, tint

    def _attr(self, vbo, loc, data, size, dynamic=False):
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
        arr = np.ascontiguousarray(data, dtype=np.float32)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, arr.nbytes, arr,
                        GL.GL_DYNAMIC_DRAW if dynamic else GL.GL_STATIC_DRAW)
        GL.glEnableVertexAttribArray(loc)
        GL.glVertexAttribPointer(loc, size, GL.GL_FLOAT, GL.GL_FALSE, 0, ctypes.c_void_p(0))

    def upload(self, pos, nrm, uv, col):
        GL.glBindVertexArray(self.vao)
        self._attr(self.vbo_pos, 0, pos, 3, True)
        self._attr(self.vbo_nrm, 1, nrm, 3)
        self._attr(self.vbo_uv, 2, uv, 2)
        self._attr(self.vbo_col, 3, col, 4)
        GL.glBindVertexArray(0)
        self.count = len(pos)

    def update_positions(self, pos, nrm=None):
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo_pos)
        arr = np.ascontiguousarray(pos, dtype=np.float32)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, arr.nbytes, arr, GL.GL_DYNAMIC_DRAW)
        if nrm is not None:
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo_nrm)
            a2 = np.ascontiguousarray(nrm, dtype=np.float32)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, a2.nbytes, a2, GL.GL_DYNAMIC_DRAW)

    def delete(self):
        GL.glDeleteBuffers(4, [self.vbo_pos, self.vbo_nrm, self.vbo_uv, self.vbo_col])
        GL.glDeleteVertexArrays(1, [self.vao])


def _upload_texture(rgba: np.ndarray, nearest=False, repeat=False) -> int:
    tex = GL.glGenTextures(1)
    GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
    GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
    arr = np.ascontiguousarray(rgba, dtype=np.uint8)
    GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, arr.shape[1], arr.shape[0], 0, GL.GL_RGBA,
                    GL.GL_UNSIGNED_BYTE, arr)
    filt = GL.GL_NEAREST if nearest else GL.GL_LINEAR
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, filt)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, filt)
    wrap = GL.GL_REPEAT if repeat else GL.GL_CLAMP_TO_EDGE
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, wrap)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, wrap)
    return int(tex)


# ------------------------------------------------------------- preview data

@dataclass
class IconPreviewData:
    """Converted icon in OpenGL space (Y up)."""
    shapes: np.ndarray        # (S, N, 3)
    normals: np.ndarray       # (N, 3)
    uvs: np.ndarray           # (N, 2)
    colors: np.ndarray        # (N, 4) float, 1.0 == 0x80 (GS semantics)
    texture: np.ndarray       # (128, 128, 4) uint8 decoded from the 16-bit data
    animation: IcnAnimation

    @classmethod
    def from_icn_arrays(cls, float_shapes_ps2, normals_ps2, uvs, colors_u8, texture_rgba, animation):
        flip = np.array([1, -1, -1], dtype=np.float32)
        return cls(shapes=np.asarray(float_shapes_ps2, np.float32) * flip,
                   normals=np.asarray(normals_ps2, np.float32) * flip,
                   uvs=np.asarray(uvs, np.float32),
                   colors=np.asarray(colors_u8, np.float32) / 128.0,
                   texture=texture_rgba, animation=animation)


@dataclass
class OriginalPreviewData:
    evaluator: object         # SceneEvaluator
    model: object             # ImportedModel
    clip: object | None       # AnimationData
    start: float
    end: float
    pingpong: bool
    fit: tuple                # (rot 3x3, scale, trans) glTF -> fitted
    static_time: float = 0.0


# ------------------------------------------------------------------- widget

class _Overlay(QWidget):
    """Transparent child widget that draws text/2D decorations above the GL view."""

    def __init__(self, view: "PreviewWidget"):
        super().__init__(view)
        self.view = view
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

    def paintEvent(self, _):
        p = QPainter(self)
        try:
            self.view._draw_overlay(p)
        finally:
            p.end()


class PreviewWidget(QOpenGLWidget):
    MODES = ("ps2", "original", "split", "browser")
    phaseChanged = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.mode = "ps2"
        self.wireframe = False
        self.show_background = True
        self.lighting = "ps2"            # "ps2" | "studio" | "unlit"
        self.nearest_filter = False
        self.show_grid = True
        self.playing = True
        self.phase = 0.0
        self.cycle_seconds = 2.0
        self.yaw, self.pitch, self.distance = 25.0, 12.0, 8.0
        self.target = np.array([0, 1.5, 0], dtype=np.float32)
        self.pan = np.zeros(3, dtype=np.float32)
        self.icon: IconPreviewData | None = None
        self.original: OriginalPreviewData | None = None
        # icon.sys look
        self.bg_colors = [(0.12, 0.18, 0.5)] * 2 + [(0.5, 0.12, 0.38)] * 2
        self.lights_dir = [(0.5, 0.5, 0.5), (0.0, -0.4, -0.1), (-0.5, -0.5, 0.5)]
        self.lights_col = [(0.55, 0.55, 0.55), (0.35, 0.35, 0.4), (0.3, 0.3, 0.3)]
        self.ambient = (0.35, 0.35, 0.35)
        self.title = ("", "")
        self.status_text = "Drop a .glb file here or use File > Open"
        self._gl_ready = False
        self._icon_mesh = None
        self._icon_tex = None
        self._orig_mesh = None
        self._orig_textures: list[int] = []
        self._orig_order = None
        self._dirty_icon = False
        self._dirty_orig = False
        self._last_time = time.perf_counter()
        self._browser_spin = 0.0
        self._drag = None
        self._orig_cache_key = None
        self._overlay = _Overlay(self)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(16)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._overlay.setGeometry(self.rect())

    def update(self):
        super().update()
        self._overlay.update()

    # ---------------------------------------------------------------- API
    def set_icon(self, data: IconPreviewData | None, reset_camera=False):
        self.icon = data
        self._dirty_icon = True
        if data is not None and reset_camera:
            self.frame_model()
        self.update()

    def set_original(self, data: OriginalPreviewData | None):
        self.original = data
        self._dirty_orig = True
        self._orig_cache_key = None
        self.update()

    def set_iconsys_look(self, bg_colors, lights_dir, lights_col, ambient, title):
        self.bg_colors = bg_colors
        self.lights_dir = lights_dir
        self.lights_col = lights_col
        self.ambient = ambient
        self.title = title
        self.update()

    def set_phase(self, phase: float):
        self.phase = phase % 1.0
        self.update()

    def frame_model(self):
        if self.icon is not None and self.icon.shapes.size:
            pts = self.icon.shapes.reshape(-1, 3)
            lo, hi = pts.min(axis=0), pts.max(axis=0)
            self.target = ((lo + hi) / 2).astype(np.float32)
            self.distance = float(max(np.linalg.norm(hi - lo), 0.5) * 1.6)
        self.pan[:] = 0
        self.update()

    def reset_view(self):
        self.yaw, self.pitch = 25.0, 12.0
        self.frame_model()

    # ------------------------------------------------------------- timing
    def _tick(self):
        now = time.perf_counter()
        dt = now - self._last_time
        self._last_time = now
        changed = False
        if self.playing and self.cycle_seconds > 0 and self._is_animated():
            self.phase = (self.phase + dt / self.cycle_seconds) % 1.0
            self.phaseChanged.emit(self.phase)
            changed = True
        if self.mode == "browser":
            self._browser_spin = (self._browser_spin + dt * 0.6) % (2 * math.pi)
            changed = True
        if changed:
            self.update()

    def _is_animated(self):
        if self.icon is not None and self.icon.shapes.shape[0] > 1:
            return True
        return self.original is not None and self.original.clip is not None

    # ------------------------------------------------------------- GL
    def initializeGL(self):
        try:
            self._mesh_prog = _compile(MESH_VS, MESH_FS)
            self._bg_prog = _compile(BG_VS, BG_FS)
            self._line_prog = _compile(LINE_VS, LINE_FS)
        except Exception as exc:  # noqa: BLE001
            self.status_text = f"OpenGL initialisation failed: {exc}"
            return
        self._bg_vao = GL.glGenVertexArrays(1)
        self._bg_vbo = GL.glGenBuffers(1)
        self._grid_vao = GL.glGenVertexArrays(1)
        self._grid_vbo = GL.glGenBuffers(1)
        lines = []
        for i in range(-5, 6):
            lines += [(i * 0.5, 0, -2.5), (i * 0.5, 0, 2.5), (-2.5, 0, i * 0.5), (2.5, 0, i * 0.5)]
        grid = np.array(lines, dtype=np.float32)
        GL.glBindVertexArray(self._grid_vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._grid_vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, grid.nbytes, grid, GL.GL_STATIC_DRAW)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, ctypes.c_void_p(0))
        self._grid_count = len(grid)
        GL.glBindVertexArray(0)
        self._u = {name: GL.glGetUniformLocation(self._mesh_prog, name) for name in (
            "u_mvp", "u_model", "u_tex", "u_use_tex", "u_lighting", "u_ldir", "u_lcol", "u_amb",
            "u_tint", "u_wire", "u_wire_col", "u_cutout")}
        self._gl_ready = True

    def _sync_icon(self):
        if not self._dirty_icon:
            return
        self._dirty_icon = False
        if self._icon_mesh is not None:
            self._icon_mesh.delete()
            self._icon_mesh = None
        if self._icon_tex is not None:
            GL.glDeleteTextures(1, [self._icon_tex])
            self._icon_tex = None
        if self.icon is None:
            return
        d = self.icon
        self._icon_mesh = GpuMesh()
        self._icon_mesh.upload(d.shapes[0], d.normals, d.uvs, d.colors)
        self._icon_tex = _upload_texture(d.texture, nearest=self.nearest_filter)
        self._icon_tex_nearest = self.nearest_filter

    def _sync_original(self):
        if not self._dirty_orig:
            return
        self._dirty_orig = False
        if self._orig_mesh is not None:
            self._orig_mesh.delete()
            self._orig_mesh = None
        if self._orig_textures:
            GL.glDeleteTextures(len(self._orig_textures), self._orig_textures)
            self._orig_textures = []
        o = self.original
        if o is None:
            return
        st = o.evaluator.static
        tri_mat = st.tri_material
        order = np.argsort(tri_mat, kind="stable")
        corner_order = (order[:, None] * 3 + np.arange(3)[None, :]).reshape(-1)
        self._orig_order = corner_order
        pos, nrm = self._eval_original(0.0)
        self._orig_mesh = GpuMesh()
        self._orig_mesh.upload(pos, nrm, st.uvs[corner_order], st.colors[corner_order])
        model = o.model
        tex_for_image: dict[int, int] = {}
        ranges = []
        sorted_mats = tri_mat[order]
        for mi in np.unique(sorted_mats):
            idx = np.nonzero(sorted_mats == mi)[0]
            start, count = int(idx[0]) * 3, len(idx) * 3
            tex = None
            tint = (1.0, 1.0, 1.0, 1.0)
            if 0 <= mi < len(model.materials):
                mat = model.materials[mi]
                tint = tuple(float(v) for v in mat.base_color[:4])
                if mat.image_index is not None and model.images[mat.image_index] is not None:
                    if mat.image_index not in tex_for_image:
                        img = model.images[mat.image_index]
                        if max(img.size) > 1024:
                            s = 1024 / max(img.size)
                            img = img.resize((int(img.width * s), int(img.height * s)))
                        tex_for_image[mat.image_index] = _upload_texture(np.asarray(img.convert("RGBA")),
                                                                         repeat=True)
                    tex = tex_for_image[mat.image_index]
            ranges.append((start, count, tex, tint))
        self._orig_mesh.ranges = ranges
        self._orig_textures = list(tex_for_image.values())

    def _orig_time(self):
        o = self.original
        if o is None or o.clip is None:
            return o.static_time if o is not None else 0.0
        ph = self.phase
        if o.pingpong:
            ph = 1 - abs(1 - 2 * ph)
        return o.start + (o.end - o.start) * ph

    def _eval_original(self, t):
        o = self.original
        pos, nrm = o.evaluator.evaluate(o.clip, t)
        rot, scale, trans = o.fit
        pos = pos @ rot.T * scale + trans
        nrm = nrm @ rot.T
        if self._orig_order is not None:
            pos, nrm = pos[self._orig_order], nrm[self._orig_order]
        return pos, nrm

    # ------------------------------------------------------------- draw
    def paintGL(self):
        if not self._gl_ready:
            GL.glClearColor(0.12, 0.12, 0.13, 1.0)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT)
            return
        self._sync_icon()
        self._sync_original()
        if self._icon_tex is not None and self._icon_tex_nearest != self.nearest_filter:
            self._dirty_icon = True
            self._sync_icon()
        dpr = self.devicePixelRatioF()
        w, h = int(self.width() * dpr), int(self.height() * dpr)
        GL.glClearColor(0.11, 0.115, 0.13, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_CULL_FACE)

        if self.mode == "split":
            half = w // 2
            self._draw_view(0, 0, half, h, "original")
            self._draw_view(half, 0, w - half, h, "ps2")
        elif self.mode == "browser":
            self._draw_view(0, 0, w, h, "browser")
        else:
            self._draw_view(0, 0, w, h, self.mode)
        GL.glBindVertexArray(0)
        GL.glUseProgram(0)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)

    def _draw_background(self, colors=None):
        cols = colors or self.bg_colors
        # corners: upper-left, upper-right, lower-left, lower-right
        data = np.array([
            [-1, 1, *cols[0]], [1, 1, *cols[1]], [-1, -1, *cols[2]], [1, -1, *cols[3]]], dtype=np.float32)
        GL.glUseProgram(self._bg_prog)
        GL.glBindVertexArray(self._bg_vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._bg_vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_DYNAMIC_DRAW)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, GL.GL_FALSE, 20, ctypes.c_void_p(0))
        GL.glEnableVertexAttribArray(1)
        GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, GL.GL_FALSE, 20, ctypes.c_void_p(8))
        GL.glDepthMask(GL.GL_FALSE)
        GL.glDrawArrays(GL.GL_TRIANGLE_STRIP, 0, 4)
        GL.glDepthMask(GL.GL_TRUE)

    def _camera(self, aspect, which):
        if which == "browser":
            proj = perspective(35, aspect, 0.05, 200)
            tgt = self.target
            dist = max(self.distance, 1.0) * 1.15
            tgt = tgt - np.array([0, dist * 0.06, 0], dtype=np.float32)
            view = look_at(tgt + np.array([0, dist * 0.18, dist]), tgt)
            return proj, view
        proj = perspective(40, aspect, 0.02, 500)
        yaw, pitch = math.radians(self.yaw), math.radians(self.pitch)
        tgt = self.target + self.pan
        eye = tgt + self.distance * np.array([math.sin(yaw) * math.cos(pitch), math.sin(pitch),
                                              math.cos(yaw) * math.cos(pitch)])
        return proj, look_at(eye, tgt)

    def _set_lighting(self, which):
        u = self._u
        if which == "studio" or (which != "browser" and self.lighting == "studio"):
            dirs = [(0.4, 0.8, 0.6), (-0.6, 0.3, -0.4), (0.0, -1.0, 0.2)]
            cols = [(0.75, 0.75, 0.72), (0.3, 0.32, 0.4), (0.1, 0.1, 0.1)]
            amb = (0.3, 0.3, 0.32)
            mode = 1
        elif which != "browser" and self.lighting == "unlit":
            dirs, cols, amb, mode = self.lights_dir, self.lights_col, self.ambient, 0
        else:
            dirs, cols, amb, mode = self.lights_dir, self.lights_col, self.ambient, 1
        nd = []
        for d in dirs:
            v = np.asarray(d[:3], dtype=np.float32)
            n = np.linalg.norm(v)
            nd.append(v / n if n > 1e-6 else v)
        GL.glUniform1i(u["u_lighting"], mode)
        GL.glUniform3fv(u["u_ldir"], 3, np.array(nd, dtype=np.float32).reshape(-1))
        GL.glUniform3fv(u["u_lcol"], 3, np.array([c[:3] for c in cols], dtype=np.float32).reshape(-1))
        GL.glUniform3f(u["u_amb"], *[float(v) for v in amb[:3]])

    def _draw_view(self, x, y, w, h, which):
        GL.glViewport(x, y, max(w, 1), max(h, 1))
        GL.glEnable(GL.GL_SCISSOR_TEST)
        GL.glScissor(x, y, max(w, 1), max(h, 1))
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glDisable(GL.GL_SCISSOR_TEST)
        if which == "browser" or (self.show_background and which != "original"):
            self._draw_background()
        proj, view = self._camera(w / max(h, 1), which)
        model_m = np.eye(4, dtype=np.float32)
        if which == "browser":
            model_m = rot_y(self._browser_spin)
        mvp = proj @ view @ model_m

        if self.show_grid and which != "browser":
            GL.glUseProgram(self._line_prog)
            GL.glUniformMatrix4fv(GL.glGetUniformLocation(self._line_prog, "u_mvp"), 1, GL.GL_TRUE,
                                  (proj @ view).astype(np.float32))
            GL.glUniform4f(GL.glGetUniformLocation(self._line_prog, "u_col"), 0.5, 0.5, 0.55, 0.35)
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glBindVertexArray(self._grid_vao)
            GL.glDrawArrays(GL.GL_LINES, 0, self._grid_count)
            GL.glDisable(GL.GL_BLEND)

        GL.glUseProgram(self._mesh_prog)
        u = self._u
        GL.glUniformMatrix4fv(u["u_mvp"], 1, GL.GL_TRUE, mvp.astype(np.float32))
        GL.glUniformMatrix4fv(u["u_model"], 1, GL.GL_TRUE, model_m)
        GL.glUniform1i(u["u_tex"], 0)
        GL.glUniform1i(u["u_cutout"], 0)
        self._set_lighting(which)
        GL.glActiveTexture(GL.GL_TEXTURE0)

        if which == "original":
            mesh = self._orig_mesh
            if mesh is None:
                return
            key = round(self._orig_time(), 4)
            if key != self._orig_cache_key:
                pos, nrm = self._eval_original(key)
                mesh.update_positions(pos, nrm)
                self._orig_cache_key = key
            GL.glBindVertexArray(mesh.vao)
            for start, count, tex, tint in mesh.ranges:
                GL.glUniform4f(u["u_tint"], *tint)
                GL.glUniform1i(u["u_use_tex"], 1 if tex is not None else 0)
                if tex is not None:
                    GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
                self._draw_range(start, count)
        else:
            mesh = self._icon_mesh
            if mesh is None or self.icon is None:
                return
            d = self.icon
            if d.shapes.shape[0] > 1:
                ticks = self.phase * d.animation.frame_length
                wts = evaluate_shape_weights(d.animation, d.shapes.shape[0], ticks)
                pos = np.tensordot(wts.astype(np.float32), d.shapes, axes=1)
            else:
                pos = d.shapes[0]
            mesh.update_positions(pos)
            GL.glBindVertexArray(mesh.vao)
            GL.glUniform4f(u["u_tint"], 1, 1, 1, 1)
            GL.glUniform1i(u["u_use_tex"], 1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._icon_tex)
            self._draw_range(0, mesh.count)

    def _draw_range(self, start, count):
        u = self._u
        if self.wireframe:
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
            GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
            GL.glPolygonOffset(1.0, 1.0)
            GL.glUniform1i(u["u_wire"], 0)
            GL.glDrawArrays(GL.GL_TRIANGLES, start, count)
            GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE)
            GL.glUniform1i(u["u_wire"], 1)
            GL.glUniform4f(u["u_wire_col"], 0.15, 1.0, 0.6, 1.0)
            GL.glDrawArrays(GL.GL_TRIANGLES, start, count)
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
            GL.glUniform1i(u["u_wire"], 0)
        else:
            GL.glUniform1i(u["u_wire"], 0)
            GL.glDrawArrays(GL.GL_TRIANGLES, start, count)

    # ------------------------------------------------------------- overlay
    def _draw_overlay(self, p: QPainter):
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        w, h = self.width(), self.height()
        small = QFont(self.font())
        small.setPointSizeF(9)
        p.setFont(small)
        if self.mode == "split":
            p.setPen(QPen(QColor(255, 255, 255, 60), 1))
            p.drawLine(w // 2, 0, w // 2, h)
            self._label(p, 10, 10, "Original GLB")
            self._label(p, w // 2 + 10, 10, "Converted PS2 icon")
        elif self.mode == "browser":
            self._draw_browser_overlay(p, w, h)
        else:
            self._label(p, 10, 10, "Original GLB" if self.mode == "original" else "Converted PS2 icon")
        if (self.icon is None and self.original is None) or not self._gl_ready:
            p.setPen(QColor(200, 200, 210) if self._gl_ready else QColor(255, 130, 130))
            f = QFont(self.font())
            f.setPointSizeF(13)
            p.setFont(f)
            p.drawText(QRectF(20, 0, w - 40, h), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                       self.status_text)

    def _label(self, p, x, y, text):
        fm = p.fontMetrics()
        r = QRectF(x, y, fm.horizontalAdvance(text) + 14, fm.height() + 6)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 120))
        p.drawRoundedRect(r, 4, 4)
        p.setPen(QColor(235, 235, 240))
        p.drawText(r, Qt.AlignmentFlag.AlignCenter, text)

    def _draw_browser_overlay(self, p, w, h):
        """Generic 'memory card browser' framing: save title, card info and slots."""
        title_font = QFont(self.font())
        title_font.setPointSizeF(max(11.0, h / 32))
        title_font.setBold(True)
        p.setFont(title_font)
        l1, l2 = self.title
        y = h * 0.06
        for line in (l1, l2):
            if not line:
                continue
            p.setPen(QColor(0, 0, 0, 160))
            p.drawText(QRectF(w * 0.06 + 2, y + 2, w * 0.9, h * 0.08), Qt.AlignmentFlag.AlignLeft, line)
            p.setPen(QColor(255, 255, 255))
            p.drawText(QRectF(w * 0.06, y, w * 0.9, h * 0.08), Qt.AlignmentFlag.AlignLeft, line)
            y += h * 0.065
        # bottom slot strip
        p.setPen(QPen(QColor(255, 255, 255, 90), 1.5))
        n = 6
        size = min(w / (n + 4), h * 0.075)
        x0 = (w - n * size * 1.15) / 2
        for i in range(n):
            r = QRectF(x0 + i * size * 1.15, h - size * 1.35, size, size)
            grad = QLinearGradient(r.topLeft(), r.bottomRight())
            grad.setColorAt(0, QColor(255, 255, 255, 70 if i == 0 else 25))
            grad.setColorAt(1, QColor(255, 255, 255, 10))
            p.setBrush(grad)
            p.drawRoundedRect(r, 6, 6)
        small = QFont(self.font())
        small.setPointSizeF(9)
        p.setFont(small)
        p.setPen(QColor(255, 255, 255, 170))
        p.drawText(QRectF(0, h - 22, w - 12, 20), Qt.AlignmentFlag.AlignRight,
                   "Browser simulation (approximation)")

    # ------------------------------------------------------------- input
    def mousePressEvent(self, e):
        self._drag = (e.position(), e.buttons())

    def mouseMoveEvent(self, e):
        if self._drag is None:
            return
        last, buttons = self._drag
        d = e.position() - last
        self._drag = (e.position(), buttons)
        if buttons & Qt.MouseButton.LeftButton and not (e.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            self.yaw -= d.x() * 0.4
            self.pitch = max(-89.0, min(89.0, self.pitch + d.y() * 0.4))
        else:
            yaw = math.radians(self.yaw)
            right = np.array([math.cos(yaw), 0, -math.sin(yaw)], dtype=np.float32)
            k = self.distance * 0.0015
            self.pan += (-right * d.x() + np.array([0, 1, 0], dtype=np.float32) * d.y()) * k
        self.update()

    def mouseReleaseEvent(self, e):
        self._drag = None

    def mouseDoubleClickEvent(self, e):
        self.reset_view()

    def wheelEvent(self, e):
        steps = e.angleDelta().y() / 120.0
        self.distance = float(min(200.0, max(0.3, self.distance * (0.88 ** steps))))
        self.update()

    def grab_image(self):
        """Screenshot including the 2D overlay."""
        return self.grab().toImage()

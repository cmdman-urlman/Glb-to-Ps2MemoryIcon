"""Procedurally generated sample GLB files.

They are used by the automated tests and offered in the app (File > Open Sample)
so that every converter feature can be tried without external assets:

* ``spinning_crate``  - textured cube, node rotation animation (LINEAR)
* ``waving_worm``     - skinned 3-bone tube with skeletal animation (CUBICSPLINE + LINEAR)
* ``morph_blob``      - sphere with two morph targets, weight animation, vertex colours
* ``robot``           - multi-material hierarchy, tiling UVs, STEP + LINEAR channels
"""
from __future__ import annotations

import io
import json
import math
import struct

import numpy as np
from PIL import Image, ImageDraw

FLOAT, UINT16, UINT32, UBYTE = 5126, 5123, 5125, 5121


class GlbBuilder:
    def __init__(self):
        self.bin = bytearray()
        self.j = {"asset": {"version": "2.0", "generator": "Glb to Ps2MemoryIcon sample builder"},
                  "buffers": [], "bufferViews": [], "accessors": [], "meshes": [], "nodes": [],
                  "scenes": [{"nodes": []}], "scene": 0, "materials": [], "textures": [],
                  "images": [], "samplers": [], "animations": [], "skins": []}

    def _view(self, data: bytes, target=None) -> int:
        while len(self.bin) % 4:
            self.bin.append(0)
        off = len(self.bin)
        self.bin.extend(data)
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target:
            bv["target"] = target
        self.j["bufferViews"].append(bv)
        return len(self.j["bufferViews"]) - 1

    def accessor(self, arr: np.ndarray, ctype=FLOAT, atype=None, target=None, minmax=False,
                 normalized=False) -> int:
        arr = np.asarray(arr)
        dt = {FLOAT: "<f4", UINT16: "<u2", UINT32: "<u4", UBYTE: "u1"}[ctype]
        a2 = arr.astype(dt)
        if atype is None:
            n = 1 if a2.ndim == 1 else a2.shape[1]
            atype = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4", 16: "MAT4"}[n]
        view = self._view(a2.tobytes(), target)
        acc = {"bufferView": view, "componentType": ctype, "count": int(a2.shape[0]), "type": atype}
        if normalized:
            acc["normalized"] = True
        if minmax:
            acc["min"] = a2.reshape(a2.shape[0], -1).min(axis=0).tolist()
            acc["max"] = a2.reshape(a2.shape[0], -1).max(axis=0).tolist()
        self.j["accessors"].append(acc)
        return len(self.j["accessors"]) - 1

    def image(self, img: Image.Image, wrap=10497) -> int:
        b = io.BytesIO()
        img.save(b, "PNG")
        view = self._view(b.getvalue())
        self.j["images"].append({"bufferView": view, "mimeType": "image/png"})
        self.j["samplers"].append({"magFilter": 9729, "minFilter": 9729, "wrapS": wrap, "wrapT": wrap})
        self.j["textures"].append({"source": len(self.j["images"]) - 1, "sampler": len(self.j["samplers"]) - 1})
        return len(self.j["textures"]) - 1

    def material(self, name, color=(1, 1, 1, 1), texture=None) -> int:
        m = {"name": name, "pbrMetallicRoughness": {"baseColorFactor": list(color),
                                                     "metallicFactor": 0.0}}
        if texture is not None:
            m["pbrMetallicRoughness"]["baseColorTexture"] = {"index": texture}
        self.j["materials"].append(m)
        return len(self.j["materials"]) - 1

    def mesh(self, name, prims: list[dict], weights=None) -> int:
        m = {"name": name, "primitives": prims}
        if weights is not None:
            m["weights"] = list(weights)
        self.j["meshes"].append(m)
        return len(self.j["meshes"]) - 1

    def primitive(self, pos, idx, nrm=None, uv=None, color=None, material=None, joints=None,
                  weights=None, targets=None) -> dict:
        attrs = {"POSITION": self.accessor(pos, minmax=True)}
        if nrm is not None:
            attrs["NORMAL"] = self.accessor(nrm)
        if uv is not None:
            attrs["TEXCOORD_0"] = self.accessor(uv)
        if color is not None:
            attrs["COLOR_0"] = self.accessor(color)
        if joints is not None:
            attrs["JOINTS_0"] = self.accessor(joints, UINT16, "VEC4")
        if weights is not None:
            attrs["WEIGHTS_0"] = self.accessor(weights)
        p = {"attributes": attrs, "indices": self.accessor(np.asarray(idx).reshape(-1), UINT32)}
        if material is not None:
            p["material"] = material
        if targets:
            p["targets"] = [{k: self.accessor(v, minmax=(k == "POSITION")) for k, v in t.items()} for t in targets]
        return p

    def node(self, **kw) -> int:
        self.j["nodes"].append({k: v for k, v in kw.items() if v is not None})
        return len(self.j["nodes"]) - 1

    def animation(self, name, channels: list[tuple]) -> None:
        """channels: (node, path, times, values, interpolation)"""
        an = {"name": name, "channels": [], "samplers": []}
        for node, path, times, values, interp in channels:
            ti = self.accessor(np.asarray(times, np.float32), minmax=True)
            vals = np.asarray(values, np.float32)
            if path == "weights":
                vi = self.accessor(vals.reshape(-1), atype="SCALAR")
            else:
                vi = self.accessor(vals)
            an["samplers"].append({"input": ti, "output": vi, "interpolation": interp})
            an["channels"].append({"sampler": len(an["samplers"]) - 1, "target": {"node": node, "path": path}})
        self.j["animations"].append(an)

    def to_bytes(self) -> bytes:
        while len(self.bin) % 4:
            self.bin.append(0)
        self.j["buffers"] = [{"byteLength": len(self.bin)}]
        for key in ("materials", "textures", "images", "samplers", "animations", "skins"):
            if not self.j[key]:
                del self.j[key]
        js = json.dumps(self.j, separators=(",", ":")).encode("utf-8")
        while len(js) % 4:
            js += b" "
        total = 12 + 8 + len(js) + 8 + len(self.bin)
        return (struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
                + struct.pack("<II", len(self.bin), 0x004E4942) + bytes(self.bin))


# --------------------------------------------------------------- helpers

def _checker(size=64, c1=(200, 140, 60), c2=(120, 70, 30), label="", border=(60, 30, 10)):
    img = Image.new("RGBA", (size, size), c1 + (255,))
    d = ImageDraw.Draw(img)
    n = 4
    s = size // n
    for i in range(n):
        for j in range(n):
            if (i + j) % 2:
                d.rectangle([i * s, j * s, i * s + s - 1, j * s + s - 1], fill=c2 + (255,))
    d.rectangle([0, 0, size - 1, size - 1], outline=border + (255,), width=max(2, size // 16))
    if label:
        d.text((size // 2 - 3 * len(label), size // 2 - 5), label, fill=(255, 255, 255, 255))
    return img


def _box(sx=1.0, sy=1.0, sz=1.0, center=(0, 0, 0)):
    """24-vertex box with per-face normals and UVs."""
    faces = [((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
             ((1, 0, 0), (0, 0, -1), (0, 1, 0)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
             ((0, 1, 0), (1, 0, 0), (0, 0, -1)), ((0, -1, 0), (1, 0, 0), (0, 0, 1))]
    pos, nrm, uv, idx = [], [], [], []
    half = np.array([sx, sy, sz]) / 2
    for n, u, v in faces:
        n, u, v = map(np.array, (n, u, v))
        base = len(pos)
        for cu, cv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            pos.append((n + cu * u + cv * v) * half + center)
            nrm.append(n)
            uv.append(((cu + 1) / 2, 1 - (cv + 1) / 2))
        idx += [base, base + 1, base + 2, base, base + 2, base + 3]
    return (np.array(pos, np.float32), np.array(nrm, np.float32), np.array(uv, np.float32),
            np.array(idx, np.uint32).reshape(-1, 3))


def _quat_axis(axis, angle):
    axis = np.asarray(axis, np.float64)
    axis = axis / np.linalg.norm(axis)
    s = math.sin(angle / 2)
    return [axis[0] * s, axis[1] * s, axis[2] * s, math.cos(angle / 2)]


def _sphere(rings=12, segs=16, r=1.0):
    pos, uv = [], []
    for i in range(rings + 1):
        th = math.pi * i / rings
        for j in range(segs + 1):
            ph = 2 * math.pi * j / segs
            pos.append((r * math.sin(th) * math.cos(ph), r * math.cos(th), r * math.sin(th) * math.sin(ph)))
            uv.append((j / segs, i / rings))
    idx = []
    for i in range(rings):
        for j in range(segs):
            a = i * (segs + 1) + j
            b = a + segs + 1
            idx += [(a, a + 1, b), (a + 1, b + 1, b)]
    return np.array(pos, np.float32), np.array(uv, np.float32), np.array(idx, np.uint32)


# --------------------------------------------------------------- samples

def spinning_crate() -> bytes:
    b = GlbBuilder()
    tex = b.image(_checker(64, label="PS2"))
    mat = b.material("Crate", texture=tex)
    p, n, uv, idx = _box(1.6, 1.6, 1.6, center=(0, 0.8, 0))
    mesh = b.mesh("Crate", [b.primitive(p, idx, n, uv, material=mat)])
    node = b.node(name="Crate", mesh=mesh)
    b.j["scenes"][0]["nodes"].append(node)
    times = np.linspace(0, 2, 9)
    rots = [_quat_axis((0, 1, 0), t * math.pi) for t in times]
    b.animation("Spin", [(node, "rotation", times, rots, "LINEAR")])
    return b.to_bytes()


def waving_worm() -> bytes:
    b = GlbBuilder()
    grad = Image.new("RGBA", (32, 64))
    for y in range(64):
        for x in range(32):
            grad.putpixel((x, y), (40 + y * 3, 200 - y * 2, 90 + (x * 4 if (y // 8) % 2 else 0), 255))
    tex = b.image(grad)
    mat = b.material("Skin", texture=tex)
    rings, segs, height, radius = 12, 12, 3.0, 0.35
    pos, nrm, uv, joints, weights = [], [], [], [], []
    for i in range(rings + 1):
        y = height * i / rings
        for j in range(segs + 1):
            a = 2 * math.pi * j / segs
            pos.append((radius * math.cos(a), y, radius * math.sin(a)))
            nrm.append((math.cos(a), 0, math.sin(a)))
            uv.append((j / segs, 1 - i / rings))
            f = y / height * 2.0  # 0..2 across three bones
            j0 = min(int(f), 1)
            w1 = min(max(f - j0, 0.0), 1.0)
            joints.append((j0, j0 + 1, 0, 0))
            weights.append((1 - w1, w1, 0, 0))
    idx = []
    for i in range(rings):
        for j in range(segs):
            a = i * (segs + 1) + j
            c = a + segs + 1
            idx += [(a, c, a + 1), (a + 1, c, c + 1)]
    prim = b.primitive(np.array(pos), np.array(idx), np.array(nrm), np.array(uv), material=mat,
                       joints=np.array(joints), weights=np.array(weights))
    mesh = b.mesh("Worm", [prim])
    j2 = b.node(name="Bone2", translation=[0, 1.5, 0])
    j1 = b.node(name="Bone1", translation=[0, 1.5, 0], children=[j2])
    j0 = b.node(name="Bone0", children=[j1])
    ibm = []
    for y in (0.0, 1.5, 3.0):
        m = np.eye(4)
        m[1, 3] = -y
        ibm.append(m.T.reshape(-1))  # column-major
    ibm_acc = b.accessor(np.array(ibm, np.float32), atype="MAT4")
    b.j["skins"].append({"joints": [j0, j1, j2], "inverseBindMatrices": ibm_acc, "skeleton": j0})
    worm = b.node(name="WormMesh", mesh=mesh, skin=0)
    root = b.node(name="Root", children=[j0, worm])
    b.j["scenes"][0]["nodes"].append(root)
    times = np.linspace(0, 2, 9)
    r1 = [_quat_axis((0, 0, 1), 0.6 * math.sin(t * math.pi)) for t in times]
    r2 = [_quat_axis((0, 0, 1), 0.8 * math.sin(t * math.pi - 0.8)) for t in times]
    cubic = []
    for q in r1:
        cubic += [[0, 0, 0, 0], q, [0, 0, 0, 0]]
    b.animation("Wave", [(j1, "rotation", times, cubic, "CUBICSPLINE"),
                         (j2, "rotation", times, r2, "LINEAR")])
    r3 = [_quat_axis((1, 0, 0), 0.5 * math.sin(t * math.pi)) for t in times]
    b.animation("Nod", [(j1, "rotation", times, r3, "LINEAR")])
    return b.to_bytes()


def morph_blob() -> bytes:
    b = GlbBuilder()
    pos, uv, idx = _sphere(14, 20, 1.0)
    pos = pos + np.array([0, 1.0, 0], np.float32)
    nrm = (pos - np.array([0, 1.0, 0])) / 1.0
    colors = np.zeros((len(pos), 4), np.float32)
    colors[:, 0] = 0.5 + 0.5 * nrm[:, 0]
    colors[:, 1] = 0.4 + 0.3 * nrm[:, 1]
    colors[:, 2] = 0.9
    colors[:, 3] = 1.0
    squash = np.zeros_like(pos)
    squash[:, 1] = -(pos[:, 1]) * 0.45
    squash[:, 0] = nrm[:, 0] * 0.35
    squash[:, 2] = nrm[:, 2] * 0.35
    spike = nrm * (0.6 * (np.abs(np.sin(5 * np.arctan2(nrm[:, 2], nrm[:, 0]))) ** 4))[:, None]
    mat = b.material("Jelly", color=(1.0, 0.85, 0.95, 1.0))
    prim = b.primitive(pos, idx, nrm.astype(np.float32), uv, color=colors, material=mat,
                       targets=[{"POSITION": squash.astype(np.float32)}, {"POSITION": spike.astype(np.float32)}])
    mesh = b.mesh("Blob", [prim], weights=[0.0, 0.0])
    node = b.node(name="Blob", mesh=mesh)
    b.j["scenes"][0]["nodes"].append(node)
    times = np.linspace(0, 1.6, 9)
    w = []
    for t in times:
        w += [max(0.0, math.sin(t / 1.6 * 2 * math.pi)), max(0.0, -math.sin(t / 1.6 * 2 * math.pi))]
    b.animation("Wobble", [(node, "weights", times, np.array(w).reshape(-1, 2), "LINEAR")])
    return b.to_bytes()


def robot() -> bytes:
    b = GlbBuilder()
    body_tex = b.image(_checker(64, (90, 110, 160), (60, 80, 130), "", (20, 30, 60)))
    face = Image.new("RGBA", (64, 64), (210, 210, 220, 255))
    d = ImageDraw.Draw(face)
    d.ellipse([12, 18, 26, 32], fill=(30, 200, 255, 255))
    d.ellipse([38, 18, 52, 32], fill=(30, 200, 255, 255))
    d.rectangle([18, 44, 46, 50], fill=(60, 60, 70, 255))
    head_tex = b.image(face)
    body_mat = b.material("Body", texture=body_tex)
    head_mat = b.material("Head", texture=head_tex)
    gold = b.material("Antenna", color=(1.0, 0.8, 0.1, 1.0))
    p, n, uv, idx = _box(1.4, 1.5, 0.9)
    body_prim = b.primitive(p, idx, n, uv * 2.0, material=body_mat)  # 2x tiling UVs
    p2, n2, uv2, idx2 = _box(1.0, 0.8, 0.8)
    head_prim = b.primitive(p2, idx2, n2, uv2, material=head_mat)
    p3, n3, uv3, idx3 = _box(0.12, 0.6, 0.12, center=(0, 0.6, 0))
    ant_prim = b.primitive(p3, idx3, n3, None, material=gold)
    body_mesh = b.mesh("Body", [body_prim])
    head_mesh = b.mesh("Head", [head_prim, ant_prim])
    head = b.node(name="Head", mesh=head_mesh, translation=[0, 1.2, 0])
    body = b.node(name="Body", mesh=body_mesh, translation=[0, 0.75, 0], children=[head],
                  scale=[1.0, 1.0, 1.0])
    b.j["scenes"][0]["nodes"].append(body)
    times = np.linspace(0, 2, 5)
    rot = [_quat_axis((0, 1, 0), a) for a in (0, 0.7, 0, -0.7, 0)]
    bob = [[0, 0.75 + 0.15 * abs(math.sin(t * math.pi)), 0] for t in times]
    b.animation("Look", [(head, "rotation", times, rot, "LINEAR"),
                         (body, "translation", times, bob, "STEP")])
    return b.to_bytes()


SAMPLES = {
    "spinning_crate": spinning_crate,
    "waving_worm": waving_worm,
    "morph_blob": morph_blob,
    "robot": robot,
}


def write_sample(name: str, path: str) -> str:
    with open(path, "wb") as fh:
        fh.write(SAMPLES[name]())
    return path

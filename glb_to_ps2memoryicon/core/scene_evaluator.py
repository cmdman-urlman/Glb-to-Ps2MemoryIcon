"""Evaluates an imported glTF scene at an arbitrary animation time.

Produces an *unindexed* triangle soup ("corners") so that every corner owns its
UV / colour / normal, which is exactly the representation the PS2 icon format
uses.  Supports node TRS animation, skeletal skinning (linear blend) and morph
target weights, with STEP, LINEAR and CUBICSPLINE interpolation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .glb_importer import AnimationData, ChannelData, ImportedModel


# ---------------------------------------------------------------- math utils

def quat_to_mat3(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ])


def trs_matrix(t, r, s) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = quat_to_mat3(np.asarray(r, dtype=np.float64)) * np.asarray(s, dtype=np.float64)[None, :]
    m[:3, 3] = t
    return m


def slerp(q0: np.ndarray, q1: np.ndarray, a: float) -> np.ndarray:
    q0 = q0 / (np.linalg.norm(q0) or 1.0)
    q1 = q1 / (np.linalg.norm(q1) or 1.0)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1 = -q1
        d = -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    th0 = np.arccos(d)
    th = th0 * a
    s0 = np.sin(th0 - th) / np.sin(th0)
    s1 = np.sin(th) / np.sin(th0)
    return s0 * q0 + s1 * q1


def sample_channel(ch: ChannelData, t: float) -> np.ndarray:
    times = ch.times
    k = len(times)
    cubic = ch.interpolation == "CUBICSPLINE"

    def val(i):
        return ch.values[3 * i + 1] if cubic else ch.values[i]

    if k == 0:
        return None
    if t <= times[0] or k == 1:
        return val(0).copy()
    if t >= times[-1]:
        return val(k - 1).copy()
    i = int(np.searchsorted(times, t, side="right") - 1)
    i = max(0, min(i, k - 2))
    t0, t1 = times[i], times[i + 1]
    dt = t1 - t0
    a = 0.0 if dt <= 0 else (t - t0) / dt
    if ch.interpolation == "STEP":
        return val(i).copy()
    if cubic:
        v0 = ch.values[3 * i + 1]
        b0 = ch.values[3 * i + 2]
        a1 = ch.values[3 * (i + 1)]
        v1 = ch.values[3 * (i + 1) + 1]
        a2, a3 = a * a, a * a * a
        out = ((2 * a3 - 3 * a2 + 1) * v0 + (a3 - 2 * a2 + a) * dt * b0
               + (-2 * a3 + 3 * a2) * v1 + (a3 - a2) * dt * a1)
        if ch.path == "rotation":
            out = out / (np.linalg.norm(out) or 1.0)
        return out
    if ch.path == "rotation":
        return slerp(ch.values[i], ch.values[i + 1], a)
    return ch.values[i] * (1 - a) + ch.values[i + 1] * a


def smooth_normals(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    n = np.zeros_like(pos, dtype=np.float64)
    if len(tris) == 0:
        return n
    p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    for k in range(3):
        np.add.at(n, tris[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    ln[ln < 1e-12] = 1.0
    return n / ln


# --------------------------------------------------------------- structures

@dataclass
class _Instance:
    node: int
    mesh: int
    prim: int
    corners: np.ndarray          # (3T,) vertex indices into the primitive
    flip: bool


@dataclass
class StaticCornerData:
    """Per-corner data that does not change with animation."""
    uvs: np.ndarray              # (C, 2) material UVs (before atlas remap)
    colors: np.ndarray           # (C, 4) vertex colours 0..1
    tri_material: np.ndarray     # (T,) material index (-1 = default material)
    has_uv: np.ndarray           # (T,) bool

    @property
    def corner_count(self) -> int:
        return len(self.uvs)


class SceneEvaluator:
    def __init__(self, model: ImportedModel):
        self.model = model
        self.instances: list[_Instance] = []
        self._collect()
        self.static = self._build_static()

    # -- scene walk ---------------------------------------------------------
    def _collect(self):
        m = self.model
        default_world = self.world_matrices(self.local_matrices(None, 0.0)[0])
        visited = set()
        stack = list(m.scene_roots)
        order = []
        while stack:
            ni = stack.pop(0)
            if ni in visited or not (0 <= ni < len(m.nodes)):
                continue
            visited.add(ni)
            order.append(ni)
            stack.extend(m.nodes[ni].children)
        for ni in order:
            node = m.nodes[ni]
            if node.mesh is None or node.mesh >= len(m.meshes):
                continue
            det = np.linalg.det(default_world[ni][:3, :3])
            flip = det < 0 and node.skin is None
            for pi, prim in enumerate(m.meshes[node.mesh].primitives):
                tris = prim.triangles
                if flip:
                    tris = tris[:, ::-1]
                valid = np.all((tris >= 0) & (tris < len(prim.positions)), axis=1)
                self.instances.append(_Instance(ni, node.mesh, pi, tris[valid].reshape(-1), flip))

    def _build_static(self) -> StaticCornerData:
        uvs, cols, mats, has_uv = [], [], [], []
        m = self.model
        for inst in self.instances:
            prim = m.meshes[inst.mesh].primitives[inst.prim]
            c = inst.corners
            mat = m.materials[prim.material] if prim.material is not None and prim.material < len(m.materials) else None
            src = prim.uv1 if (mat and mat.texcoord == 1 and prim.uv1 is not None) else prim.uv0
            if src is not None:
                uv = src[c].astype(np.float64)
                if mat is not None and (mat.uv_offset != (0.0, 0.0) or mat.uv_scale != (1.0, 1.0) or mat.uv_rotation):
                    cr, sr = np.cos(mat.uv_rotation), np.sin(mat.uv_rotation)
                    sx, sy = mat.uv_scale
                    ox, oy = mat.uv_offset
                    u, v = uv[:, 0].copy(), uv[:, 1].copy()
                    uv[:, 0] = cr * sx * u + sr * sy * v + ox
                    uv[:, 1] = -sr * sx * u + cr * sy * v + oy
                has = np.ones(len(c) // 3, dtype=bool)
            else:
                uv = np.zeros((len(c), 2))
                has = np.zeros(len(c) // 3, dtype=bool)
            uvs.append(uv)
            has_uv.append(has)
            if prim.colors is not None:
                cols.append(np.clip(prim.colors[c], 0, 1).astype(np.float64))
            else:
                cols.append(np.ones((len(c), 4)))
            mi = prim.material if prim.material is not None and prim.material < len(m.materials) else -1
            mats.append(np.full(len(c) // 3, mi, dtype=np.int32))
        if not uvs:
            return StaticCornerData(np.zeros((0, 2)), np.zeros((0, 4)), np.zeros(0, np.int32), np.zeros(0, bool))
        return StaticCornerData(np.concatenate(uvs), np.concatenate(cols), np.concatenate(mats),
                                np.concatenate(has_uv))

    # -- transforms ---------------------------------------------------------
    def local_matrices(self, anim: AnimationData | None, t: float):
        m = self.model
        trs = [[n.translation.copy(), n.rotation.copy(), n.scale.copy()] for n in m.nodes]
        weights: dict[int, np.ndarray] = {}
        if anim is not None:
            for ch in anim.channels:
                if not (0 <= ch.node < len(m.nodes)):
                    continue
                v = sample_channel(ch, t)
                if v is None:
                    continue
                if ch.path == "translation":
                    trs[ch.node][0] = v[:3]
                elif ch.path == "rotation":
                    trs[ch.node][1] = v[:4]
                elif ch.path == "scale":
                    trs[ch.node][2] = v[:3]
                elif ch.path == "weights":
                    weights[ch.node] = v.astype(np.float32)
        mats = []
        for i, n in enumerate(m.nodes):
            animated = anim is not None and any(c.node == i and c.path != "weights" for c in anim.channels)
            if n.matrix is not None and not animated:
                mats.append(n.matrix)
            else:
                mats.append(trs_matrix(*trs[i]))
        return mats, weights

    def world_matrices(self, local):
        m = self.model
        world = [None] * len(m.nodes)

        def resolve(i, depth=0):
            if world[i] is not None:
                return world[i]
            p = m.nodes[i].parent
            if p is None or depth > 512:
                world[i] = local[i]
            else:
                world[i] = resolve(p, depth + 1) @ local[i]
            return world[i]
        for i in range(len(m.nodes)):
            resolve(i)
        return world

    # -- evaluation ---------------------------------------------------------
    def evaluate(self, anim: AnimationData | None, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Return (corner positions (C,3), corner normals (C,3)) in glTF model space."""
        m = self.model
        local, anim_weights = self.local_matrices(anim, t)
        world = self.world_matrices(local)
        out_p, out_n = [], []
        skin_cache: dict[int, np.ndarray] = {}
        for inst in self.instances:
            node = m.nodes[inst.node]
            mesh = m.meshes[inst.mesh]
            prim = mesh.primitives[inst.prim]
            pos = prim.positions.astype(np.float64)
            nrm = prim.normals.astype(np.float64) if prim.normals is not None else None
            # morph targets
            if prim.targets:
                w = anim_weights.get(inst.node)
                if w is None:
                    w = node.weights if node.weights is not None else mesh.default_weights
                for k, tg in enumerate(prim.targets):
                    wk = float(w[k]) if k < len(w) else 0.0
                    if abs(wk) < 1e-7:
                        continue
                    if tg.positions is not None:
                        pos = pos + wk * tg.positions
                    if tg.normals is not None and nrm is not None:
                        nrm = nrm + wk * tg.normals
            if nrm is None:
                nrm = smooth_normals(pos, prim.triangles)
            # skinning / node transform
            if node.skin is not None and node.skin < len(m.skins) and prim.joints is not None and prim.weights is not None:
                if node.skin not in skin_cache:
                    sk = m.skins[node.skin]
                    jm = np.stack([world[j] if 0 <= j < len(world) else np.eye(4) for j in sk.joints])
                    skin_cache[node.skin] = jm @ sk.inverse_bind[: len(jm)]
                jmats = skin_cache[node.skin]
                jidx = np.clip(prim.joints, 0, len(jmats) - 1)
                wts = prim.weights.astype(np.float64)
                s = wts.sum(axis=1, keepdims=True)
                s[s < 1e-9] = 1.0
                wts = wts / s
                vm = np.einsum("vk,vkij->vij", wts, jmats[jidx])
                p = np.einsum("vij,vj->vi", vm[:, :3, :3], pos) + vm[:, :3, 3]
                n = np.einsum("vij,vj->vi", vm[:, :3, :3], nrm)
            else:
                wm = world[inst.node]
                p = pos @ wm[:3, :3].T + wm[:3, 3]
                try:
                    nm = np.linalg.inv(wm[:3, :3]).T
                except np.linalg.LinAlgError:
                    nm = wm[:3, :3]
                n = nrm @ nm.T
            ln = np.linalg.norm(n, axis=1, keepdims=True)
            ln[ln < 1e-12] = 1.0
            n = n / ln
            out_p.append(p[inst.corners])
            out_n.append(n[inst.corners])
        if not out_p:
            return np.zeros((0, 3)), np.zeros((0, 3))
        return np.concatenate(out_p), np.concatenate(out_n)

    def sample(self, anim: AnimationData | None, times) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate several times. Returns positions (S, C, 3) and normals (S, C, 3)."""
        ps, ns = [], []
        for t in times:
            p, n = self.evaluate(anim, float(t))
            ps.append(p)
            ns.append(n)
        return np.stack(ps), np.stack(ns)

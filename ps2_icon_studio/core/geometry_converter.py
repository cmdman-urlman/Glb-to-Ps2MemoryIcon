"""Geometry conversion: placement, scaling, axis conversion, triangle reduction
and 4.12 fixed-point quantisation for PS2 icons."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .ps2_icn_writer import FIXED_ONE, hardware_safe_vertices

S16_MAX = 32767
# Largest coordinate magnitude that fits a signed 16-bit 4.12 value.
MAX_COORD = S16_MAX / FIXED_ONE


@dataclass
class GeometrySettings:
    target_size: float = 3.0          # size in PS2 icon units (1.0 == 4096)
    fit_axis: str = "height"          # "height" | "largest"
    placement: str = "ground"         # "ground" (feet on y=0) | "center"
    yaw_degrees: float = 0.0          # extra rotation around the vertical axis
    pitch_degrees: float = 0.0
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)   # PS2 units, applied after fit (x, up, z)
    max_triangles: int = 400          # automatic reduction above this (0 = never)
    ps2_safe_limit: bool = True       # also cap triangles by shape count (animated icons use more memory)
    vertex_color_mode: str = "bake"   # "bake" COLOR_0 into vertex colours | "neutral"
    vertex_color_one: int = 0x80      # byte value representing 1.0 (GS: 0x80 == 1.0)
    vertex_alpha: int = 0x80
    recompute_normals: bool = False
    flip_normals: bool = False
    double_sided: bool = False        # duplicate faces with reversed winding
    # (rotation, scale, translation) to reuse instead of fitting this pose/clip on its own, so that
    # copy/delete icon variants made from other clips keep exactly the normal icon's size and placement
    fit_override: tuple | None = None


@dataclass
class GeometryResult:
    shapes: np.ndarray                # int16 (S, N, 4)
    normals: np.ndarray               # int16 (N, 4)
    uvs: np.ndarray                   # int16 (N, 2)
    colors: np.ndarray                # uint8 (N, 4)
    float_shapes: np.ndarray          # float32 (S, N, 3) PS2 space (dequantised)
    float_normals: np.ndarray         # float32 (N, 3)
    float_uvs: np.ndarray             # float32 (N, 2)
    corner_map: np.ndarray            # (N,) source corner index for every output vertex
    scale: float = 1.0
    source_triangles: int = 0
    output_triangles: int = 0
    clipped_values: int = 0
    warnings: list[str] = field(default_factory=list)
    fit: tuple = ()                   # (rotation 3x3, scale, translation) glTF -> fitted space


def _rotation(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    y = np.radians(yaw_deg)
    p = np.radians(pitch_deg)
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    return ry @ rx


def gltf_to_ps2(v: np.ndarray) -> np.ndarray:
    """glTF (Y up, +Z towards viewer) -> PS2 icon space (Y down, front faces -Z).
    This is a 180 degree rotation about X, so triangle winding is preserved."""
    out = v.copy()
    out[..., 1] = -v[..., 1]
    out[..., 2] = -v[..., 2]
    return out


# ------------------------------------------------------------- reduction

def weld_vertices(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weld coincident corners (coincident in *every* frame).

    frames: (S, C, 3). Returns (vertex_of_corner (C,), unique vertex frames (S, V, 3))."""
    s, c, _ = frames.shape
    ext = np.ptp(frames.reshape(-1, 3), axis=0).max() if c else 1.0
    eps = max(ext, 1e-9) * 1e-6
    key = np.round(np.transpose(frames, (1, 0, 2)).reshape(c, s * 3) / eps).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    return inverse, frames[:, first, :]


def cluster_decimate(frames: np.ndarray, target_tris: int) -> tuple[np.ndarray, np.ndarray]:
    """Vertex-clustering simplification that keeps per-corner attributes.

    frames: (S, C, 3) corner positions (C = 3 * triangles).
    Returns (kept_triangle_indices, new_frames (S, C_kept, 3))."""
    s, c, _ = frames.shape
    ntri = c // 3
    vert_of_corner, vframes = weld_vertices(frames)
    base = vframes[0]
    lo = base.min(axis=0)
    ext = float(np.ptp(base, axis=0).max()) or 1.0

    def attempt(res: int):
        cell = ext / res
        cid3 = np.floor((base - lo) / cell).astype(np.int64)
        _, cl = np.unique(cid3, axis=0, return_inverse=True)
        cl = cl.reshape(-1)
        tri_cl = cl[vert_of_corner].reshape(ntri, 3)
        ok = (tri_cl[:, 0] != tri_cl[:, 1]) & (tri_cl[:, 1] != tri_cl[:, 2]) & (tri_cl[:, 0] != tri_cl[:, 2])
        idx = np.nonzero(ok)[0]
        if len(idx):
            # drop duplicate triangles (same cluster triple, same orientation)
            srt = tri_cl[idx]
            rot = np.argmin(srt, axis=1)
            canon = np.stack([srt[np.arange(len(srt)), (rot + k) % 3] for k in range(3)], axis=1)
            _, uniq = np.unique(canon, axis=0, return_index=True)
            idx = idx[np.sort(uniq)]
        return cl, idx

    lo_r, hi_r = 2, 2048
    best = None
    while lo_r <= hi_r:
        mid = (lo_r + hi_r) // 2
        cl, idx = attempt(mid)
        if len(idx) <= target_tris:
            best = (cl, idx)
            lo_r = mid + 1
        else:
            hi_r = mid - 1
    if best is None:
        best = attempt(2)
    cl, idx = best
    k = int(cl.max()) + 1
    sums = np.zeros((s, k, 3))
    counts = np.zeros(k)
    np.add.at(counts, cl, 1)
    for f in range(s):
        np.add.at(sums[f], cl, vframes[f])
    reps = sums / np.maximum(counts, 1)[None, :, None]
    corners = (idx[:, None] * 3 + np.arange(3)[None, :]).reshape(-1)
    new_frames = reps[:, cl[vert_of_corner[corners]], :]
    return idx, new_frames


# ------------------------------------------------------------- conversion

def flat_normals(p: np.ndarray) -> np.ndarray:
    tri = p.reshape(-1, 3, 3)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    ln[ln < 1e-12] = 1.0
    return np.repeat(n / ln, 3, axis=0)


def smooth_corner_normals(p: np.ndarray) -> np.ndarray:
    vert, vpos = weld_vertices(p[None])
    fn = flat_normals(p)
    acc = np.zeros((len(vpos[0]), 3))
    tri = p.reshape(-1, 3, 3)
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    np.add.at(acc, vert, fn * np.repeat(area, 3)[:, None])
    n = acc[vert]
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    bad = ln[:, 0] < 1e-12
    n[bad] = fn[bad]
    ln[bad] = 1.0
    return n / ln


def compute_fit(frames: np.ndarray, settings: GeometrySettings) -> tuple[np.ndarray, float, np.ndarray]:
    """Return (rotation, scale, translation) mapping glTF space into fitted glTF-like space
    (still Y-up) such that the model has the requested size and placement."""
    rot = _rotation(settings.yaw_degrees, settings.pitch_degrees)
    pts = frames.reshape(-1, 3) @ rot.T
    if len(pts) == 0:
        return rot, 1.0, np.zeros(3)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    size = hi - lo
    ref = size[1] if settings.fit_axis == "height" else size.max()
    if ref < 1e-9:
        ref = size.max() if size.max() > 1e-9 else 1.0
    scale = settings.target_size / ref
    center = (lo + hi) / 2
    trans = -center * scale
    if settings.placement == "ground":
        trans[1] = -lo[1] * scale
    trans = trans + np.asarray(settings.offset, dtype=np.float64)
    return rot, scale, trans


def ps2_safe_triangles(shape_count: int, double_sided: bool = False) -> int:
    """Triangle cap that keeps an icon with this many shapes inside the hardware-safe memory budget."""
    tris = hardware_safe_vertices(shape_count) // 3
    return max(1, tris // 2 if double_sided else tris)


def convert_geometry(frames: np.ndarray, normals: np.ndarray, uvs: np.ndarray,
                     colors: np.ndarray, settings: GeometrySettings) -> GeometryResult:
    """frames (S, C, 3) glTF-space corner positions for each animation shape;
    normals (C, 3) from the first shape; uvs (C, 2) atlas UVs; colors (C, 4) 0..1."""
    warnings: list[str] = []
    s, c, _ = frames.shape
    src_tris = c // 3
    if settings.fit_override is not None:
        rot, scale, trans = settings.fit_override
    else:
        rot, scale, trans = compute_fit(frames, settings)
    fitted = frames @ rot.T * scale + trans
    nrm = normals @ rot.T
    corner_map = np.arange(c)

    limit, reason = settings.max_triangles, "triangle budget"
    if settings.ps2_safe_limit:
        safe = ps2_safe_triangles(s, settings.double_sided)
        if not limit or safe < limit:
            limit = safe
            reason = (f"PS2 memory limit for {s} animation shape{'s' if s != 1 else ''}"
                      + (", double-sided" if settings.double_sided else ""))
    if limit and src_tris > limit:
        keep_tris, fitted = cluster_decimate(fitted, limit)
        corner_map = (keep_tris[:, None] * 3 + np.arange(3)[None, :]).reshape(-1)
        nrm = nrm[corner_map]
        warnings.append(f"Reduced {src_tris} triangles to {len(keep_tris)} ({reason}: {limit}).")

    if settings.recompute_normals or len(nrm) != fitted.shape[1]:
        nrm = smooth_corner_normals(fitted[0])
    if settings.flip_normals:
        nrm = -nrm

    uv = uvs[corner_map]
    col = colors[corner_map]

    if settings.double_sided:
        tri_count = fitted.shape[1] // 3
        rev = (np.arange(tri_count)[:, None] * 3 + np.array([0, 2, 1])[None, :]).reshape(-1)
        fitted = np.concatenate([fitted, fitted[:, rev]], axis=1)
        nrm = np.concatenate([nrm, -nrm[rev]])
        uv = np.concatenate([uv, uv[rev]])
        col = np.concatenate([col, col[rev]])
        corner_map = np.concatenate([corner_map, corner_map[rev]])

    ps2 = gltf_to_ps2(fitted)
    ps2_n = gltf_to_ps2(nrm)
    ln = np.linalg.norm(ps2_n, axis=1, keepdims=True)
    ln[ln < 1e-12] = 1.0
    ps2_n = ps2_n / ln

    q = np.round(ps2 * FIXED_ONE)
    clipped = int(np.count_nonzero(np.abs(q) > S16_MAX))
    if clipped:
        warnings.append(f"{clipped} coordinate value(s) exceeded the 16-bit range (+/-{MAX_COORD:.2f}) "
                        f"and were clamped - reduce the target size.")
    q = np.clip(q, -S16_MAX, S16_MAX).astype(np.int16)
    n = q.shape[1]
    shapes = np.zeros((s, n, 4), dtype=np.int16)
    shapes[:, :, :3] = q
    nq = np.zeros((n, 4), dtype=np.int16)
    nq[:, :3] = np.clip(np.round(ps2_n * FIXED_ONE), -S16_MAX, S16_MAX).astype(np.int16)
    uvq = np.clip(np.round(uv * FIXED_ONE), -S16_MAX, S16_MAX).astype(np.int16)

    if settings.vertex_color_mode == "bake":
        rgb = np.clip(np.round(col[:, :3] * settings.vertex_color_one), 0, 255)
    else:
        rgb = np.full((n, 3), settings.vertex_color_one)
    cq = np.zeros((n, 4), dtype=np.uint8)
    cq[:, :3] = rgb.astype(np.uint8)
    cq[:, 3] = np.uint8(max(0, min(255, settings.vertex_alpha)))

    return GeometryResult(
        shapes=shapes, normals=nq, uvs=uvq, colors=cq,
        float_shapes=(shapes[:, :, :3].astype(np.float32) / FIXED_ONE),
        float_normals=nq[:, :3].astype(np.float32) / FIXED_ONE,
        float_uvs=uvq.astype(np.float32) / FIXED_ONE,
        corner_map=corner_map, scale=scale, source_triangles=src_tris,
        output_triangles=n // 3, clipped_values=clipped, warnings=warnings, fit=(rot, scale, trans))


def triangle_areas(p: np.ndarray) -> np.ndarray:
    tri = p.reshape(-1, 3, 3)
    return 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)

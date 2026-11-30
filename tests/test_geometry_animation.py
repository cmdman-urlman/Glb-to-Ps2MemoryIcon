import numpy as np
import pytest

from glb_to_ps2memoryicon.core.animation_converter import (AnimationSettings, build_icn_animation,
                                                      sample_times, shape_sequence)
from glb_to_ps2memoryicon.core.geometry_converter import (GeometrySettings, cluster_decimate, convert_geometry,
                                                     gltf_to_ps2)
from glb_to_ps2memoryicon.core.ps2_icn_reader import evaluate_shape_weights


def _quad_frames():
    p = np.array([[0, 0, 0], [1, 0, 0], [1, 2, 0], [0, 0, 0], [1, 2, 0], [0, 2, 0]], float)
    return p[None]


def test_axis_conversion_is_rotation():
    v = np.array([[1.0, 2.0, 3.0]])
    assert gltf_to_ps2(v).tolist() == [[1.0, -2.0, -3.0]]
    # a counter-clockwise triangle stays counter-clockwise when viewed from the front
    tri = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    n0 = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    t2 = gltf_to_ps2(tri)
    n1 = np.cross(t2[1] - t2[0], t2[2] - t2[0])
    assert np.allclose(n1, gltf_to_ps2(n0[None])[0])


def test_fit_scale_and_fixed_point():
    frames = _quad_frames()
    nrm = np.tile([0, 0, 1.0], (6, 1))
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]], float)
    col = np.ones((6, 4))
    r = convert_geometry(frames, nrm, uv, col, GeometrySettings(target_size=3.0))
    ys = r.shapes[0, :, 1]
    assert ys.min() == -3 * 4096 and ys.max() == 0          # height 3 units, standing on y=0, Y down
    xs = r.shapes[0, :, 0]
    assert xs.min() == -int(0.75 * 4096) and xs.max() == int(0.75 * 4096)
    assert r.normals[0].tolist() == [0, 0, -4096, 0]          # +Z (towards viewer) -> -Z
    assert r.uvs[2].tolist() == [4096, 4096]
    assert r.colors[0].tolist() == [0x80, 0x80, 0x80, 0x80]
    assert r.clipped_values == 0


def test_clamping_reports_overflow():
    frames = _quad_frames()
    r = convert_geometry(frames, np.tile([0, 0, 1.0], (6, 1)), np.zeros((6, 2)), np.ones((6, 4)),
                         GeometrySettings(target_size=12.0))
    assert r.clipped_values > 0
    assert np.abs(r.shapes).max() <= 32767


def test_decimation_reduces_and_keeps_extent():
    rng = np.random.default_rng(3)
    # dense grid of triangles
    n = 40
    xs, ys = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    pts = np.stack([xs, ys, np.zeros_like(xs)], -1)
    tris = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = pts[i, j], pts[i, j + 1], pts[i + 1, j + 1], pts[i + 1, j]
            tris += [a, b, c, a, c, d]
    frames = np.array(tris)[None] + rng.normal(0, 1e-9, (1, len(tris), 3))
    keep, newf = cluster_decimate(frames, 300)
    assert 0 < len(keep) <= 300
    assert newf.shape == (1, len(keep) * 3, 3)
    ext = np.ptp(newf.reshape(-1, 3), axis=0)
    assert ext[0] > 0.8 and ext[1] > 0.8


def test_double_sided_doubles_and_flips():
    frames = _quad_frames()
    r = convert_geometry(frames, np.tile([0, 0, 1.0], (6, 1)), np.zeros((6, 2)), np.ones((6, 4)),
                         GeometrySettings(double_sided=True))
    assert r.shapes.shape[1] == 12
    assert r.normals[6, 2] == 4096


def test_sample_times_loop_excludes_end():
    class Clip:
        start, end = 0.0, 2.0
    t = sample_times(Clip(), AnimationSettings(shape_count=4))
    assert t.tolist() == [0.0, 0.5, 1.0, 1.5]
    t = sample_times(Clip(), AnimationSettings(shape_count=3, loop_mode="pingpong"))
    assert t.tolist() == [0.0, 1.0, 2.0]
    assert shape_sequence(4, "pingpong") == [0, 1, 2, 3, 2, 1]


@pytest.mark.parametrize("mode,n", [("loop", 2), ("loop", 6), ("pingpong", 5)])
def test_keys_give_normalised_weights_and_hit_every_shape(mode, n):
    s = AnimationSettings(shape_count=n, loop_mode=mode)
    anim = build_icn_animation(n, s, 120)
    assert len(anim.frames) == n
    seq = shape_sequence(n, mode)
    for frame in anim.frames:
        assert frame.keys[0][0] == 0.0 and frame.keys[-1][0] == 120.0
        assert frame.keys[0][1] == frame.keys[-1][1]          # closes the loop
    for t in np.linspace(0, 240, 97):
        raw = np.zeros(n)
        for fr in anim.frames:
            ks = fr.keys
            tt = t % 120
            for (t0, v0), (t1, v1) in zip(ks, ks[1:]):
                if t0 <= tt <= t1:
                    raw[fr.shape_id] = v0 + (v1 - v0) * (tt - t0) / (t1 - t0)
                    break
        assert raw.sum() == pytest.approx(1.0)               # sums to 1 even without normalising
    for k, shape in enumerate(seq):
        w = evaluate_shape_weights(anim, n, 120 * k / len(seq))
        assert w[shape] == pytest.approx(1.0)


def test_static_animation_record():
    anim = build_icn_animation(1, AnimationSettings(enabled=False), 1)
    assert anim.frame_length == 1 and len(anim.frames) == 1
    assert anim.frames[0].keys == [(0.0, 1.0)]


def _grid_frames(n_shapes, cells=40):
    # (cells*cells*2) triangles on a wavy sheet, every shape slightly different
    xs, ys = np.meshgrid(np.linspace(0, 1, cells + 1), np.linspace(0, 1, cells + 1))
    v = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1)
    i = np.arange(cells)
    a = (i[:, None] * (cells + 1) + i[None, :]).ravel()
    tris = np.concatenate([np.stack([a, a + 1, a + cells + 2], 1), np.stack([a, a + cells + 2, a + cells + 1], 1)])
    corners = v[tris.reshape(-1)]
    frames = np.stack([corners + [0, 0, 0.1 * np.sin(k + corners[:, 0] * 6).mean()] for k in range(n_shapes)])
    frames[:, :, 2] += 0.05 * np.sin(corners[:, 0] * 9)
    n = len(corners)
    return frames, np.tile([0, 0, 1.0], (n, 1)), np.zeros((n, 2)), np.ones((n, 4))


def test_ps2_memory_limit_scales_with_shape_count():
    from glb_to_ps2memoryicon.core.ps2_icn_writer import HARDWARE_SAFE_VERTICES, hardware_safe_vertices
    assert hardware_safe_vertices(1) == HARDWARE_SAFE_VERTICES
    assert hardware_safe_vertices(6) == 1092          # largest 6-shape icon confirmed on hardware
    assert hardware_safe_vertices(6) < 2280      # 2,280 vertices x 6 shapes failed on hardware
    assert hardware_safe_vertices(2) == HARDWARE_SAFE_VERTICES and hardware_safe_vertices(16) == 483
    sizes = [hardware_safe_vertices(s) for s in range(1, 33)]
    assert sizes == sorted(sizes, reverse=True) and all(x % 3 == 0 for x in sizes)


@pytest.mark.parametrize("shapes", [1, 6, 16])
def test_animated_geometry_is_capped_by_ps2_limit(shapes):
    from glb_to_ps2memoryicon.core.ps2_icn_writer import hardware_safe_vertices
    frames, nrm, uv, col = _grid_frames(shapes)          # 3,200 source triangles
    g = convert_geometry(frames, nrm, uv, col, GeometrySettings(max_triangles=400))
    assert g.shapes.shape[1] <= min(1200, hardware_safe_vertices(shapes))
    off = convert_geometry(frames, nrm, uv, col, GeometrySettings(max_triangles=400, ps2_safe_limit=False))
    assert off.output_triangles <= 400
    if shapes > 1:
        assert any("PS2 memory limit" in w for w in g.warnings)
        assert g.output_triangles < off.output_triangles
    gd = convert_geometry(frames, nrm, uv, col, GeometrySettings(max_triangles=0, double_sided=True))
    assert gd.shapes.shape[1] <= hardware_safe_vertices(shapes)

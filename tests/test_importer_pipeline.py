import os
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from glb_to_ps2memoryicon.core.converter import ConversionSettings, convert
from glb_to_ps2memoryicon.core.export_manager import IconVariant, export_folder, export_zip
from glb_to_ps2memoryicon.core.glb_importer import GlbImportError, load_glb
from glb_to_ps2memoryicon.core.iconsys_writer import IconSys
from glb_to_ps2memoryicon.core.ps2_icn_reader import parse_icn, read_icn
from glb_to_ps2memoryicon.core.scene_evaluator import SceneEvaluator
from glb_to_ps2memoryicon.sample_models import SAMPLES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_samples_import(loaded):
    m, _ = loaded["robot"]
    st = m.stats()
    assert st["materials"] == 3 and st["textures"] == 2 and st["animations"] == 1
    m, _ = loaded["waving_worm"]
    assert len(m.skins) == 1 and len(m.skins[0].joints) == 3
    assert [a.name for a in m.animations] == ["Wave", "Nod"]
    m, _ = loaded["morph_blob"]
    assert len(m.meshes[0].primitives[0].targets) == 2
    assert m.meshes[0].primitives[0].colors is not None


def test_skinning_moves_vertices(loaded):
    m, ev = loaded["waving_worm"]
    p0, _ = ev.evaluate(None, 0)
    p1, _ = ev.evaluate(m.animations[0], 0.5)
    assert np.abs(p1 - p0).max() > 0.3
    # bind pose: the rest-pose evaluation equals the raw mesh positions (identity skinning)
    prim = m.meshes[0].primitives[0]
    assert np.allclose(p0, prim.positions[ev.instances[0].corners], atol=1e-5)


def test_morph_targets(loaded):
    m, ev = loaded["morph_blob"]
    clip = m.animations[0]
    p0, _ = ev.evaluate(clip, 0.0)
    p1, _ = ev.evaluate(clip, 0.4)               # squash weight = 1 at t=0.4
    prim = m.meshes[0].primitives[0]
    expect = prim.positions + prim.targets[0].positions
    assert np.allclose(p1, expect[ev.instances[0].corners], atol=1e-4)
    assert not np.allclose(p0, p1)


def test_step_and_hierarchy(loaded):
    m, ev = loaded["robot"]
    clip = m.animations[0]
    # body translation uses STEP: just before the 2nd key it still has the first value
    a, _ = ev.evaluate(clip, 0.49)
    b, _ = ev.evaluate(clip, 0.0)
    body = slice(0, 36)
    assert np.allclose(a[body], b[body])


@pytest.mark.parametrize("name", list(SAMPLES))
def test_convert_parse_back(loaded, name):
    m, ev = loaded[name]
    s = ConversionSettings()
    r = convert(m, ev, s)
    icn, rep = parse_icn(r.data, strict=True)
    assert not rep.warnings
    assert rep.end_offset == len(r.data)
    assert icn.vertex_count % 3 == 0
    assert icn.shape_count == (s.animation.shape_count if m.animations else 1)
    assert np.array_equal(icn.shapes, r.icn.shapes)
    assert np.abs(icn.shapes).max() <= 32767
    if m.animations:
        motion = np.abs(icn.shapes[1:].astype(int) - icn.shapes[0]).max()
        assert motion > 100, "animated icon must actually move"
    uv = icn.uvs.astype(float) / 4096
    assert uv.min() >= 0 and uv.max() <= 1


def test_static_option(loaded):
    m, ev = loaded["waving_worm"]
    s = ConversionSettings()
    s.animation.enabled = False
    r = convert(m, ev, s)
    assert r.icn.shape_count == 1 and len(r.icn.animation.frames) == 1


def test_export_folder_and_zip(loaded, tmp_path):
    m, ev = loaded["robot"]
    r = convert(m, ev, ConversionSettings())
    s2 = ConversionSettings()
    s2.animation.enabled = False
    rs = convert(m, ev, s2)
    sysd = IconSys(title_line1="ROBOT", icon_normal="robot.icn", icon_copy="robot.icn", icon_delete="del.icn")
    variants = [IconVariant("normal", "robot.icn", r.data, r.icn), IconVariant("copy", "robot.icn", r.data, r.icn),
                IconVariant("delete", "del.icn", rs.data, rs.icn)]
    rep = export_folder(str(tmp_path / "ROBOT"), sysd, variants)
    assert rep.ok, rep.errors
    assert sorted(os.listdir(tmp_path / "ROBOT")) == ["del.icn", "icon.sys", "robot.icn"]
    back = IconSys.read(str(tmp_path / "ROBOT" / "icon.sys"))
    assert back.icon_delete == "del.icn"
    icn, _ = read_icn(str(tmp_path / "ROBOT" / "del.icn"))
    assert icn.shape_count == 1
    zrep = export_zip(str(tmp_path / "r.zip"), "ROBOT", sysd, variants)
    assert zrep.ok
    with zipfile.ZipFile(tmp_path / "r.zip") as z:
        assert sorted(z.namelist()) == ["ROBOT/del.icn", "ROBOT/icon.sys", "ROBOT/robot.icn"]


def test_compression_modes(loaded):
    m, ev = loaded["morph_blob"]       # mostly flat texture -> RLE helps
    s = ConversionSettings()
    r = convert(m, ev, s)
    assert r.icn.compress_texture
    s.compression = "off"
    r2 = convert(m, ev, s)
    assert not r2.icn.compress_texture and len(r2.data) > len(r.data)
    a, _ = parse_icn(r.data)
    b, _ = parse_icn(r2.data)
    assert np.array_equal(a.texture, b.texture)


def test_bad_files(tmp_path):
    p = tmp_path / "bad.glb"
    p.write_bytes(b"not a glb")
    with pytest.raises(GlbImportError):
        load_glb(str(p))
    with pytest.raises(GlbImportError):
        load_glb(str(tmp_path / "missing.glb"))


def test_cli(tmp_path, sample_dir):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    out = subprocess.run([sys.executable, "-m", "glb_to_ps2memoryicon.cli", "convert", str(sample_dir / "robot.glb"),
                          "-o", str(tmp_path), "--title", "ROBOT", "--folder", "ROBO"], cwd=ROOT,
                         capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stdout + out.stderr
    assert os.path.exists(tmp_path / "ROBO" / "icon.sys")
    info = subprocess.run([sys.executable, "-m", "glb_to_ps2memoryicon.cli", "info", str(tmp_path / "ROBO" / "icon.icn")],
                          cwd=ROOT, capture_output=True, text=True, env=env)
    assert "shapes" in info.stdout


GLTF_SAMPLES = os.environ.get("PS2ICON_GLTF_SAMPLES")


@pytest.mark.skipif(not GLTF_SAMPLES, reason="set PS2ICON_GLTF_SAMPLES to a folder of .glb files")
def test_external_glb_collection():
    files = [f for f in os.listdir(GLTF_SAMPLES) if f.lower().endswith(".glb")]
    assert files
    for f in files:
        m = load_glb(os.path.join(GLTF_SAMPLES, f))
        r = convert(m, SceneEvaluator(m), ConversionSettings())
        icn, rep = parse_icn(r.data, strict=True)
        assert rep.end_offset == len(r.data), f


def _ext_glb(tmp_path, required, material_ext):
    from PIL import Image as PILImage
    from glb_to_ps2memoryicon.sample_models import GlbBuilder, _box
    b = GlbBuilder()
    tex = b.image(PILImage.new("RGBA", (8, 8), (0, 200, 0, 255)))
    b.j["materials"].append({"name": "SG", "extensions": {k: (dict(v, diffuseTexture={"index": tex})
                                                             if "diffuseTexture" in v else v)
                                                         for k, v in material_ext.items()}})
    p, n, uv, idx = _box()
    mesh = b.mesh("Box", [b.primitive(p, idx, n, uv, material=0)])
    b.j["scenes"][0]["nodes"].append(b.node(mesh=mesh))
    b.j["extensionsUsed"] = list(required)
    b.j["extensionsRequired"] = list(required)
    path = tmp_path / "ext.glb"
    path.write_bytes(b.to_bytes())
    return str(path)


def test_spec_gloss_material_is_supported(tmp_path):
    path = _ext_glb(tmp_path, ["KHR_materials_pbrSpecularGlossiness"],
                    {"KHR_materials_pbrSpecularGlossiness": {"diffuseFactor": [1, 0.5, 1, 1],
                                                             "diffuseTexture": True}})
    m = load_glb(path)
    mat = m.materials[0]
    assert mat.image_index == 0
    assert mat.base_color.tolist() == [1, 0.5, 1, 1]
    assert not m.warnings
    r = convert(m, SceneEvaluator(m), ConversionSettings())
    assert r.icn.vertex_count == 36


def test_unknown_required_extension_warns_but_imports(tmp_path):
    path = _ext_glb(tmp_path, ["EXT_some_future_thing"], {})
    m = load_glb(path)
    assert any("EXT_some_future_thing" in w for w in m.warnings)


def test_compressed_meshes_are_refused_with_clear_message(tmp_path):
    path = _ext_glb(tmp_path, ["KHR_draco_mesh_compression"], {})
    with pytest.raises(GlbImportError, match="Draco"):
        load_glb(path)

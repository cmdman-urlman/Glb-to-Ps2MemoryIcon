import os
import subprocess
import sys

import numpy as np
import pytest

from glb_to_ps2memoryicon.core.converter import ConversionSettings, convert
from glb_to_ps2memoryicon.core.export_manager import export_folder
from glb_to_ps2memoryicon.core.iconsys_writer import IconSys
from glb_to_ps2memoryicon.core.ps2_icn_reader import read_icn
from glb_to_ps2memoryicon.core.variants import build_icon_variants, variant_kinds, variant_settings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _sys():
    return IconSys(title_line1="WORM", icon_normal="icon.icn", icon_copy="icon.icn", icon_delete="icon.icn")


def test_kinds_list_every_clip(loaded):
    m, _ = loaded["waving_worm"]
    kinds = [k for _, k in variant_kinds(m)]
    assert kinds == ["normal", "static", "clip:0", "clip:1"]
    assert any("Nod" in label for label, _ in variant_kinds(m))


def test_copy_and_delete_get_their_own_animations(loaded, tmp_path):
    m, ev = loaded["waving_worm"]
    s = ConversionSettings()                     # normal icon = clip 0 "Wave"
    normal = convert(m, ev, s)
    b = build_icon_variants(m, ev, s, normal, _sys(), copy_kind="clip:1", delete_kind="static")
    assert b.iconsys.icon_normal == "icon.icn"
    assert b.iconsys.icon_copy == "copy.icn" and b.iconsys.icon_delete == "delete.icn"
    copy_r, del_r = b.results["clip:1"], b.results["static"]
    assert copy_r.clip is m.animations[1]
    assert not np.array_equal(copy_r.icn.shapes, normal.icn.shapes)
    assert del_r.icn.shape_count == 1
    # same fit -> same size/position as the normal icon
    assert copy_r.geometry.fit[1] == normal.geometry.fit[1]
    assert np.allclose(copy_r.geometry.fit[2], normal.geometry.fit[2])

    rep = export_folder(str(tmp_path / "WORM"), b.iconsys, b.variants)
    assert rep.ok, rep.errors
    assert sorted(os.listdir(tmp_path / "WORM")) == ["copy.icn", "delete.icn", "icon.icn", "icon.sys"]
    back = IconSys.read(str(tmp_path / "WORM" / "icon.sys"))
    assert (back.icon_normal, back.icon_copy, back.icon_delete) == ("icon.icn", "copy.icn", "delete.icn")
    icn, _ = read_icn(str(tmp_path / "WORM" / "copy.icn"))
    assert np.array_equal(icn.shapes, copy_r.icn.shapes)


def test_same_content_shares_one_file(loaded):
    m, ev = loaded["waving_worm"]
    s = ConversionSettings()
    normal = convert(m, ev, s)
    b = build_icon_variants(m, ev, s, normal, _sys(), copy_kind="clip:1", delete_kind="clip:1")
    assert b.iconsys.icon_copy == b.iconsys.icon_delete == "copy.icn"
    # choosing the normal icon's own clip does not create a duplicate file
    b = build_icon_variants(m, ev, s, normal, _sys(), copy_kind="clip:0", delete_kind="normal")
    assert b.iconsys.icon_copy == b.iconsys.icon_delete == "icon.icn"
    assert len({v.filename for v in b.variants}) == 1


def test_user_filenames_are_kept(loaded):
    m, ev = loaded["waving_worm"]
    s = ConversionSettings()
    normal = convert(m, ev, s)
    sysd = IconSys(title_line1="W", icon_normal="worm.icn", icon_copy="nod.icn", icon_delete="worm.icn")
    b = build_icon_variants(m, ev, s, normal, sysd, copy_kind="clip:1", delete_kind="normal")
    assert (b.iconsys.icon_copy, b.iconsys.icon_delete) == ("nod.icn", "worm.icn")


def test_time_range_of_normal_clip_is_not_reused(loaded):
    m, _ = loaded["waving_worm"]
    s = ConversionSettings()
    s.animation.start_time, s.animation.end_time = 0.1, 0.2
    v = variant_settings(s, "clip:1", m)
    assert v.animation.clip_index == 1 and v.animation.start_time is None and v.animation.end_time is None
    with pytest.raises(ValueError):
        variant_settings(s, "clip:7", m)


def test_cli_copy_delete(tmp_path, sample_dir):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    out = subprocess.run([sys.executable, "-m", "glb_to_ps2memoryicon.cli", "convert", str(sample_dir / "waving_worm.glb"),
                          "-o", str(tmp_path), "--folder", "WORM", "--clip", "Wave", "--copy", "Nod",
                          "--delete", "static"], cwd=ROOT, capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stdout + out.stderr
    assert sorted(os.listdir(tmp_path / "WORM")) == ["copy.icn", "delete.icn", "icon.icn", "icon.sys"]

"""Command line interface.

Examples:
    python -m glb_to_ps2memoryicon.cli convert model.glb -o out --title "MY GAME" --title2 "SAVE DATA"
    python -m glb_to_ps2memoryicon.cli convert model.glb -o out --static --zip
    python -m glb_to_ps2memoryicon.cli convert model.glb -o out --clip Idle --copy Run --delete Die
    python -m glb_to_ps2memoryicon.cli info out/MYICON/icon.icn
    python -m glb_to_ps2memoryicon.cli info out/MYICON/icon.sys
    python -m glb_to_ps2memoryicon.cli sample robot robot.glb
"""
from __future__ import annotations

import argparse
import os
import sys

from .core.converter import ConversionSettings, convert
from .core.export_manager import export_folder, export_zip, sanitize_dirname
from .core.glb_importer import load_glb
from .core.iconsys_writer import IconSys
from .core.ps2_icn_reader import read_icn
from .core.scene_evaluator import SceneEvaluator
from .core.variants import build_icon_variants
from .sample_models import SAMPLES, write_sample


def cmd_convert(a) -> int:
    model = load_glb(a.model)
    ev = SceneEvaluator(model)
    s = ConversionSettings()
    s.geometry.target_size = a.size
    s.geometry.max_triangles = a.max_triangles
    s.geometry.ps2_safe_limit = not a.no_ps2_limit
    s.geometry.yaw_degrees = a.yaw
    s.geometry.pitch_degrees = a.pitch
    s.animation.enabled = not a.static
    s.animation.shape_count = a.shapes
    s.animation.speed = a.speed
    s.animation.loop_mode = a.loop
    if a.duration:
        s.animation.duration = a.duration
    if a.clip is not None:
        names = [x.name for x in model.animations]
        s.animation.clip_index = names.index(a.clip) if a.clip in names else int(a.clip)
    s.compression = a.compression
    r = convert(model, ev, s)
    for w in r.warnings + model.warnings:
        print("warning:", w)
    fn = a.icon_name
    iconsys = IconSys(title_line1=a.title or model.name.upper()[:16], title_line2=a.title2,
                      icon_normal=fn, icon_copy=fn, icon_delete=fn)
    names = [x.name for x in model.animations]

    def kind(v: str) -> str:
        if v in ("normal", "static"):
            return v
        if v in names:
            return f"clip:{names.index(v)}"
        if v.isdigit():
            return f"clip:{v}"
        raise SystemExit(f"error: unknown animation '{v}' (available: {', '.join(names) or 'none'})")

    b = build_icon_variants(model, ev, s, r, iconsys, kind(a.copy), kind(a.delete))
    for n in b.notes:
        print("note:", n)
    iconsys, variants = b.iconsys, b.variants
    folder = sanitize_dirname(a.folder or model.name.upper())
    if a.zip:
        out = os.path.join(a.output, f"{folder}.zip")
        os.makedirs(a.output, exist_ok=True)
        rep = export_zip(out, folder, iconsys, variants)
    else:
        rep = export_folder(os.path.join(a.output, folder), iconsys, variants)
    for c in rep.checks:
        print("ok:", c)
    for e in rep.errors:
        print("error:", e)
    print(("Exported to " if rep.ok else "FAILED: ") + rep.output)
    print("summary:", r.summary())
    return 0 if rep.ok else 1


def cmd_info(a) -> int:
    if os.path.basename(a.file).lower() == "icon.sys" or a.file.lower().endswith(".sys"):
        s = IconSys.read(a.file)
        print(f"title: {s.title_line1!r} / {s.title_line2!r}  (full-width: {s.fullwidth_title})")
        print(f"icons: normal={s.icon_normal} copy={s.icon_copy} delete={s.icon_delete}")
        print(f"background: {s.bg_colors} transparency={s.bg_transparency}")
        print(f"lights: dirs={s.light_dirs} colours={s.light_colors} ambient={s.ambient}")
        return 0
    icn, rep = read_icn(a.file)
    an = icn.animation
    print(f"file size {rep.file_size} bytes; magic 0x{icn.magic:08X}; texture type 0x{icn.texture_type:02X}")
    print(f"{icn.vertex_count} vertices, {icn.shape_count} shapes")
    print(f"animation: frame_length={an.frame_length} speed={an.anim_speed} offset={an.play_offset} "
          f"frames={len(an.frames)}")
    for f in an.frames[: a.max_frames]:
        print(f"  shape {f.shape_id}: {len(f.keys)} keys {f.keys[:6]}{' ...' if len(f.keys) > 6 else ''}")
    print(f"segments: animation @{rep.animation_offset}, texture @{rep.texture_offset} "
          f"({rep.texture_bytes} bytes), end @{rep.end_offset}")
    for w in rep.warnings:
        print("warning:", w)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="glb_to_ps2memoryicon.cli", description="GLB to PS2 memory card icon converter")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="convert a .glb into a PS2 save-icon folder")
    c.add_argument("model")
    c.add_argument("-o", "--output", default="output")
    c.add_argument("--folder", help="save folder name (default: model name)")
    c.add_argument("--icon-name", default="icon.icn")
    c.add_argument("--title", default="")
    c.add_argument("--title2", default="")
    c.add_argument("--size", type=float, default=3.0)
    c.add_argument("--yaw", type=float, default=0.0)
    c.add_argument("--pitch", type=float, default=0.0)
    c.add_argument("--max-triangles", type=int, default=400)
    c.add_argument("--no-ps2-limit", action="store_true",
                   help="do not lower the triangle budget for animated icons (may show Corrupted Data)")
    c.add_argument("--static", action="store_true", help="export a static icon")
    c.add_argument("--clip", help="animation name or index")
    c.add_argument("--copy", default="normal",
                   help="copy icon: 'normal', 'static', or an animation name/index (default: normal)")
    c.add_argument("--delete", default="normal",
                   help="delete icon: 'normal', 'static', or an animation name/index (default: normal)")
    c.add_argument("--shapes", type=int, default=6)
    c.add_argument("--speed", type=float, default=1.0)
    c.add_argument("--duration", type=float, default=0.0)
    c.add_argument("--loop", choices=("loop", "pingpong"), default="loop")
    c.add_argument("--compression", choices=("auto", "on", "off"), default="auto")
    c.add_argument("--zip", action="store_true")
    i = sub.add_parser("info", help="print the structure of an .icn or icon.sys file")
    i.add_argument("file")
    i.add_argument("--max-frames", type=int, default=8)
    sm = sub.add_parser("sample", help="write one of the built-in sample models")
    sm.add_argument("name", choices=sorted(SAMPLES))
    sm.add_argument("path")
    a = p.parse_args(argv)
    if a.cmd == "convert":
        return cmd_convert(a)
    if a.cmd == "info":
        return cmd_info(a)
    write_sample(a.name, a.path)
    print("wrote", a.path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

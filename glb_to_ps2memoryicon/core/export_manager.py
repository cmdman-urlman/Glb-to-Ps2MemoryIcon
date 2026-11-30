"""Writes PS2 save-icon folders / ZIP archives and verifies every written file by
parsing it back."""
from __future__ import annotations

import copy
import io
import os
import re
import zipfile
from dataclasses import dataclass, field

import numpy as np

from .iconsys_writer import IconSys, IconSysError, validate_filename
from .ps2_icn_reader import parse_icn
from .ps2_icn_writer import IcnFile

MAX_DIRNAME = 31


@dataclass
class IconVariant:
    role: str                 # "normal" | "copy" | "delete"
    filename: str
    data: bytes
    icn: IcnFile


@dataclass
class ExportReport:
    files: dict[str, int] = field(default_factory=dict)   # name -> size
    checks: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    output: str = ""

    @property
    def ok(self) -> bool:
        return not self.errors


def sanitize_dirname(name: str) -> str:
    name = re.sub(r'[^A-Za-z0-9_\-. ]', "_", name).strip(" .") or "PS2ICON"
    return name[:MAX_DIRNAME]


def collect_files(iconsys: IconSys, variants: list[IconVariant]) -> dict[str, bytes]:
    """Map filename -> bytes for icon.sys plus every distinct icon file."""
    iconsys = copy.deepcopy(iconsys)
    files: dict[str, bytes] = {}
    for v in variants:
        err = validate_filename(v.filename)
        if err:
            raise IconSysError(f"{v.role} icon: {err}")
        if v.filename in files and files[v.filename] != v.data:
            raise IconSysError(f"Two different icons share the filename '{v.filename}'.")
        files[v.filename] = v.data
    names = {v.role: v.filename for v in variants}
    iconsys.icon_normal = names.get("normal", iconsys.icon_normal)
    iconsys.icon_copy = names.get("copy", iconsys.icon_normal)
    iconsys.icon_delete = names.get("delete", iconsys.icon_normal)
    for fn in (iconsys.icon_normal, iconsys.icon_copy, iconsys.icon_delete):
        if fn not in files:
            raise IconSysError(f"icon.sys references '{fn}', which is not being exported.")
    files = {"icon.sys": iconsys.to_bytes(), **files}
    return files


def verify_files(files: dict[str, bytes], variants: list[IconVariant]) -> tuple[list[str], list[str]]:
    checks, errors = [], []
    sysdata = files.get("icon.sys")
    if sysdata is None:
        errors.append("icon.sys missing")
    else:
        if len(sysdata) != 964:
            errors.append(f"icon.sys is {len(sysdata)} bytes (expected 964)")
        if sysdata[:4] != b"PS2D":
            errors.append("icon.sys lacks PS2D magic")
        try:
            sysobj = IconSys.from_bytes(sysdata)
            checks.append(f"icon.sys: 964 bytes, PS2D magic OK, title "
                          f"'{sysobj.title_line1}' / '{sysobj.title_line2}'")
            for fn in {sysobj.icon_normal, sysobj.icon_copy, sysobj.icon_delete}:
                if fn not in files:
                    errors.append(f"icon.sys references missing file '{fn}'")
        except IconSysError as exc:
            errors.append(f"icon.sys failed to parse back: {exc}")
    seen = set()
    for v in variants:
        if v.filename in seen:
            continue
        seen.add(v.filename)
        data = files[v.filename]
        try:
            back, rep = parse_icn(data, strict=True)
        except Exception as exc:  # noqa: BLE001 - report any parser failure
            errors.append(f"{v.filename}: failed to parse back: {exc}")
            continue
        same = (np.array_equal(back.shapes, v.icn.shapes) and np.array_equal(back.normals, v.icn.normals)
                and np.array_equal(back.uvs, v.icn.uvs) and np.array_equal(back.colors, v.icn.colors)
                and (v.icn.texture is None or np.array_equal(back.texture, v.icn.texture))
                and len(back.animation.frames) == len(v.icn.animation.frames))
        if not same:
            errors.append(f"{v.filename}: data read back differs from what was written")
        if rep.end_offset != len(data):
            errors.append(f"{v.filename}: segment sizes do not add up to the file size")
        if rep.warnings:
            errors.extend(f"{v.filename}: {w}" for w in rep.warnings)
        checks.append(
            f"{v.filename}: {len(data)} bytes, {back.vertex_count} vertices, {back.shape_count} shape(s), "
            f"{len(back.animation.frames)} frame record(s), texture type 0x{back.texture_type:02X}, "
            f"segments end at byte {rep.end_offset} - round-trip {'OK' if same else 'MISMATCH'}")
    return checks, errors


def export_folder(out_dir: str, iconsys: IconSys, variants: list[IconVariant]) -> ExportReport:
    files = collect_files(iconsys, variants)
    checks, errors = verify_files(files, variants)
    rep = ExportReport(checks=checks, errors=errors, output=out_dir)
    if errors:
        return rep
    os.makedirs(out_dir, exist_ok=True)
    for name, data in files.items():
        path = os.path.join(out_dir, name)
        with open(path, "wb") as fh:
            fh.write(data)
        rep.files[name] = len(data)
    # verify the bytes on disk too
    for name, data in files.items():
        with open(os.path.join(out_dir, name), "rb") as fh:
            if fh.read() != data:
                rep.errors.append(f"{name}: file on disk differs from generated data")
    return rep


def export_zip(zip_path: str, folder_name: str, iconsys: IconSys,
               variants: list[IconVariant]) -> ExportReport:
    files = collect_files(iconsys, variants)
    checks, errors = verify_files(files, variants)
    rep = ExportReport(checks=checks, errors=errors, output=zip_path)
    if errors:
        return rep
    folder = sanitize_dirname(folder_name)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(f"{folder}/{name}", data)
            rep.files[f"{folder}/{name}"] = len(data)
    with open(zip_path, "wb") as fh:
        fh.write(buf.getvalue())
    with zipfile.ZipFile(zip_path) as zf:
        for name, data in files.items():
            if zf.read(f"{folder}/{name}") != data:
                rep.errors.append(f"{name}: ZIP entry differs from generated data")
    return rep

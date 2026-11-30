"""PS2 memory card ``icon.sys`` (PS2D) writer / reader.

964-byte layout (little-endian), as documented by ps2iconsys and mymc:

    0x000  char[4]   "PS2D"
    0x004  u16       reserved (0)
    0x006  u16       byte offset of the 2nd title line inside the title field
    0x008  u32       reserved (0)
    0x00C  u32       background transparency/opacity (0..0x80)
    0x010  u32[4][4] background colours: upper-left, upper-right, lower-left, lower-right
                     (r, g, b, a) each 0..0x80
    0x050  f32[3][4] light directions (x, y, z, 0)
    0x080  f32[3][4] light colours (r, g, b, 0) 0..1
    0x0B0  f32[4]    ambient colour (r, g, b, 0) 0..1
    0x0C0  u8[68]    title, Shift-JIS, NUL terminated
    0x104  u8[64]    normal icon filename (ASCII, NUL terminated)
    0x144  u8[64]    copy icon filename
    0x184  u8[64]    delete icon filename
    0x1C4  u8[512]   reserved (0)
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field

ICONSYS_SIZE = 964
TITLE_BYTES = 68
FILENAME_BYTES = 64
MAX_FILENAME_LEN = 31          # PS2 memory card directory entries hold 32 bytes incl. NUL
COLOR_MAX = 0x80

_STRUCT = struct.Struct("<4sHHII16I12f12f4f68s64s64s64s512s")
assert _STRUCT.size == ICONSYS_SIZE

_INVALID_FN = re.compile(r'[\\/:*?"<>|\x00-\x1f\x7f-￿]')


class IconSysError(ValueError):
    pass


def to_fullwidth(text: str) -> str:
    """Convert printable ASCII to its full-width (zenkaku) equivalent.

    The PS2 browser font renders Shift-JIS double-byte characters; this is the
    conversion used by ps2iconsys and most save tools."""
    out = []
    for ch in text:
        c = ord(ch)
        if ch == " ":
            out.append("　")
        elif 0x21 <= c <= 0x7E:
            out.append(chr(c + 0xFEE0))
        else:
            out.append(ch)
    return "".join(out)


def from_fullwidth(text: str) -> str:
    out = []
    for ch in text:
        c = ord(ch)
        if ch == "　":
            out.append(" ")
        elif 0xFF01 <= c <= 0xFF5E:
            out.append(chr(c - 0xFEE0))
        else:
            out.append(ch)
    return "".join(out)


def encode_sjis(text: str) -> bytes:
    try:
        return text.encode("shift_jis")
    except UnicodeEncodeError:
        try:
            return text.encode("cp932")
        except UnicodeEncodeError as exc:
            bad = text[exc.start:exc.end]
            raise IconSysError(f"Character {bad!r} cannot be encoded in Shift-JIS.") from None


def encode_title(line1: str, line2: str = "", fullwidth: bool = True) -> tuple[bytes, int]:
    """Return (68-byte title field, byte offset of line 2)."""
    l1 = to_fullwidth(line1) if fullwidth else line1
    l2 = to_fullwidth(line2) if fullwidth else line2
    b1 = encode_sjis(l1)
    b2 = encode_sjis(l2)
    total = b1 + b2
    if len(total) > TITLE_BYTES - 2:
        raise IconSysError(
            f"Title is too long: {len(total)} bytes encoded, maximum is {TITLE_BYTES - 2} "
            f"(about {(TITLE_BYTES - 2) // 2} full-width characters in total).")
    return total.ljust(TITLE_BYTES, b"\x00"), len(b1)


def decode_title(raw: bytes, line2_offset: int) -> tuple[str, str]:
    raw = raw.split(b"\x00\x00")[0] if b"\x00\x00" in raw else raw
    raw = raw.rstrip(b"\x00")
    off = min(line2_offset, len(raw))

    def dec(b: bytes) -> str:
        return b.decode("cp932", errors="replace").replace("\x00", "")
    return dec(raw[:off]), dec(raw[off:])


def validate_filename(name: str) -> str | None:
    """Return an error message, or None if ``name`` is a valid memory-card filename."""
    if not name:
        return "Filename must not be empty."
    if len(name) > MAX_FILENAME_LEN:
        return f"Filename is longer than {MAX_FILENAME_LEN} characters."
    if _INVALID_FN.search(name):
        return "Filename may only contain printable ASCII and none of \\ / : * ? \" < > |"
    if name in (".", "..") or name.strip() != name:
        return "Filename must not be '.', '..' or start/end with spaces."
    if name.lower() == "icon.sys":
        return "The icon cannot be named icon.sys."
    return None


@dataclass
class IconSys:
    title_line1: str = "PS2 ICON"
    title_line2: str = "STUDIO"
    fullwidth_title: bool = True
    # 0..0x80 per channel; corner order: upper-left, upper-right, lower-left, lower-right
    bg_colors: list[tuple[int, int, int, int]] = field(default_factory=lambda: [
        (0x10, 0x18, 0x40, 0x00), (0x10, 0x18, 0x40, 0x00),
        (0x40, 0x10, 0x30, 0x00), (0x40, 0x10, 0x30, 0x00)])
    bg_transparency: int = 0
    light_dirs: list[tuple[float, float, float, float]] = field(default_factory=lambda: [
        (0.5, 0.5, 0.5, 0.0), (0.0, -0.4, -0.1, 0.0), (-0.5, -0.5, 0.5, 0.0)])
    light_colors: list[tuple[float, float, float, float]] = field(default_factory=lambda: [
        (0.55, 0.55, 0.55, 0.0), (0.35, 0.35, 0.40, 0.0), (0.30, 0.30, 0.30, 0.0)])
    ambient: tuple[float, float, float, float] = (0.35, 0.35, 0.35, 0.0)
    icon_normal: str = "icon.icn"
    icon_copy: str = "icon.icn"
    icon_delete: str = "icon.icn"

    # ------------------------------------------------------------ validation
    def validate(self) -> list[str]:
        errors = []
        for label, fn in (("Normal", self.icon_normal), ("Copy", self.icon_copy),
                          ("Delete", self.icon_delete)):
            err = validate_filename(fn)
            if err:
                errors.append(f"{label} icon filename: {err}")
        try:
            encode_title(self.title_line1, self.title_line2, self.fullwidth_title)
        except IconSysError as exc:
            errors.append(str(exc))
        if len(self.bg_colors) != 4:
            errors.append("Exactly four background colours are required.")
        for c in self.bg_colors:
            if any(not (0 <= v <= COLOR_MAX) for v in c):
                errors.append("Background colour channels must be within 0..128.")
                break
        if not (0 <= self.bg_transparency <= COLOR_MAX):
            errors.append("Background transparency must be within 0..128.")
        if len(self.light_dirs) != 3 or len(self.light_colors) != 3:
            errors.append("Exactly three lights are required.")
        return errors

    # ------------------------------------------------------------ binary
    def to_bytes(self) -> bytes:
        errors = self.validate()
        if errors:
            raise IconSysError("\n".join(errors))
        title, off2 = encode_title(self.title_line1, self.title_line2, self.fullwidth_title)
        colors = [int(v) for c in self.bg_colors for v in c]
        dirs = [float(v) for d in self.light_dirs for v in d]
        lcols = [float(v) for c in self.light_colors for v in c]
        amb = [float(v) for v in self.ambient]
        data = _STRUCT.pack(
            b"PS2D", 0, off2, 0, int(self.bg_transparency), *colors, *dirs, *lcols, *amb, title,
            self.icon_normal.encode("ascii").ljust(FILENAME_BYTES, b"\0"),
            self.icon_copy.encode("ascii").ljust(FILENAME_BYTES, b"\0"),
            self.icon_delete.encode("ascii").ljust(FILENAME_BYTES, b"\0"),
            b"\0" * 512)
        assert len(data) == ICONSYS_SIZE
        return data

    def write(self, path) -> None:
        with open(path, "wb") as fh:
            fh.write(self.to_bytes())

    @classmethod
    def from_bytes(cls, data: bytes) -> "IconSys":
        if len(data) != ICONSYS_SIZE:
            raise IconSysError(f"icon.sys must be {ICONSYS_SIZE} bytes (got {len(data)}).")
        v = _STRUCT.unpack(data)
        if v[0] != b"PS2D":
            raise IconSysError("Missing PS2D magic.")
        off2, transp = v[2], v[4]
        colors = v[5:21]
        dirs = v[21:33]
        lcols = v[33:45]
        amb = v[45:49]
        title_raw, fn_n, fn_c, fn_d = v[49], v[50], v[51], v[52]
        l1, l2 = decode_title(title_raw, off2)
        fw = any(0xFF01 <= ord(c) <= 0xFF5E or c == "　" for c in l1 + l2)
        if fw:
            l1, l2 = from_fullwidth(l1), from_fullwidth(l2)

        def fn(b: bytes) -> str:
            return b.split(b"\0")[0].decode("ascii", errors="replace")
        return cls(
            title_line1=l1, title_line2=l2, fullwidth_title=fw,
            bg_colors=[tuple(colors[i * 4:(i + 1) * 4]) for i in range(4)],
            bg_transparency=transp,
            light_dirs=[tuple(dirs[i * 4:(i + 1) * 4]) for i in range(3)],
            light_colors=[tuple(lcols[i * 4:(i + 1) * 4]) for i in range(3)],
            ambient=tuple(amb),
            icon_normal=fn(fn_n), icon_copy=fn(fn_c), icon_delete=fn(fn_d))

    @classmethod
    def read(cls, path) -> "IconSys":
        with open(path, "rb") as fh:
            return cls.from_bytes(fh.read())


def color8_to_ps2(c: int) -> int:
    """0..255 -> 0..128"""
    return max(0, min(COLOR_MAX, round(int(c) * COLOR_MAX / 255)))


def ps2_to_color8(c: int) -> int:
    return max(0, min(255, round(int(c) * 255 / COLOR_MAX)))

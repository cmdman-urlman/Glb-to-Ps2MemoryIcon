import struct

import pytest

from glb_to_ps2memoryicon.core.iconsys_writer import (
    IconSys, IconSysError, color8_to_ps2, encode_title, from_fullwidth, to_fullwidth, validate_filename)


def test_size_magic_and_field_offsets():
    s = IconSys(title_line1="HELLO", title_line2="WORLD", bg_transparency=0x40,
                bg_colors=[(1, 2, 3, 0), (4, 5, 6, 0), (7, 8, 9, 0), (10, 11, 12, 0)],
                light_dirs=[(0.1, 0.2, 0.3, 0), (0.4, 0.5, 0.6, 0), (0.7, 0.8, 0.9, 0)],
                light_colors=[(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0)], ambient=(0.25, 0.5, 0.75, 0),
                icon_normal="a.icn", icon_copy="b.icn", icon_delete="c.icn")
    d = s.to_bytes()
    assert len(d) == 964
    assert d[0:4] == b"PS2D"
    assert struct.unpack_from("<H", d, 4)[0] == 0
    assert struct.unpack_from("<H", d, 6)[0] == 10            # 5 full-width chars * 2 bytes
    assert struct.unpack_from("<I", d, 8)[0] == 0
    assert struct.unpack_from("<I", d, 0x0C)[0] == 0x40
    assert struct.unpack_from("<4I", d, 0x10) == (1, 2, 3, 0)
    assert struct.unpack_from("<4I", d, 0x40) == (10, 11, 12, 0)
    assert struct.unpack_from("<3f", d, 0x50) == pytest.approx((0.1, 0.2, 0.3))
    assert struct.unpack_from("<3f", d, 0x70) == pytest.approx((0.7, 0.8, 0.9))
    assert struct.unpack_from("<3f", d, 0x80) == (1.0, 0.0, 0.0)
    assert struct.unpack_from("<3f", d, 0xA0) == (0.0, 0.0, 1.0)
    assert struct.unpack_from("<3f", d, 0xB0) == (0.25, 0.5, 0.75)
    assert d[0xC0:0xC2] == "Ｈ".encode("shift_jis") == b"\x82\x67"
    assert d[0x104:0x10A] == b"a.icn\0"
    assert d[0x144:0x14A] == b"b.icn\0"
    assert d[0x184:0x18A] == b"c.icn\0"
    assert d[0x1C4:] == b"\0" * 512


def test_roundtrip():
    s = IconSys(title_line1="My Game", title_line2="Slot 1", icon_normal="x.ico", icon_copy="x.ico",
                icon_delete="del.ico")
    back = IconSys.from_bytes(s.to_bytes())
    assert (back.title_line1, back.title_line2) == ("My Game", "Slot 1")
    assert back.fullwidth_title
    assert back.icon_delete == "del.ico"
    assert back.to_bytes() == s.to_bytes()


def test_title_encoding_and_limits():
    raw, off = encode_title("ABC", "D E")
    assert off == 6
    assert raw[:12].decode("shift_jis") == "ＡＢＣＤ　Ｅ"
    assert len(raw) == 68
    with pytest.raises(IconSysError):
        encode_title("X" * 20, "Y" * 14)                       # 34 chars = 68 bytes, no NUL room
    raw, off = encode_title("ABC", "", fullwidth=False)
    assert raw[:3] == b"ABC" and off == 3
    # Japanese text is encoded as-is
    raw, off = encode_title("セーブ", "データ")
    assert raw[:off].decode("shift_jis") == "セーブ"
    assert from_fullwidth(to_fullwidth("Hello 123!")) == "Hello 123!"


def test_filename_validation():
    assert validate_filename("icon.icn") is None
    assert validate_filename("") is not None
    assert validate_filename("a" * 32) is not None
    assert validate_filename("bad/name.icn") is not None
    assert validate_filename("bad:name") is not None
    assert validate_filename("icon.sys") is not None
    with pytest.raises(IconSysError):
        IconSys(icon_normal="no*good").to_bytes()


def test_colour_conversion():
    assert color8_to_ps2(255) == 0x80
    assert color8_to_ps2(0) == 0
    with pytest.raises(IconSysError):
        IconSys(bg_colors=[(200, 0, 0, 0)] * 4).to_bytes()

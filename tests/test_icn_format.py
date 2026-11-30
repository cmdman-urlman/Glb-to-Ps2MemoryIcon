"""Binary-level tests of the .icn writer and parser."""
import os
import struct

import numpy as np
import pytest

from glb_to_ps2memoryicon.core.ps2_icn_reader import evaluate_shape_weights, parse_icn
from glb_to_ps2memoryicon.core.ps2_icn_writer import (
    AnimFrame, IcnAnimation, IcnFile, IcnValidationError, build_icn_bytes, rle_decode, rle_encode,
    vertex_dtype)


def tiny_icn(shapes=1, texture=True, compress=False, anim=None):
    n = 3
    sh = np.zeros((shapes, n, 4), np.int16)
    for s in range(shapes):
        sh[s, :, :3] = [[0, 0, 0], [4096, 0, 0], [0, -4096 - s * 100, 0]]
    nrm = np.tile(np.array([0, 0, -4096, 0], np.int16), (n, 1))
    uv = np.array([[0, 0], [4096, 0], [0, 4096]], np.int16)
    col = np.full((n, 4), 0x80, np.uint8)
    tex = (np.arange(16384) % 0x8000).astype(np.uint16) if texture else None
    return IcnFile(sh, nrm, uv, col, anim or IcnAnimation(), tex, compress)


def test_header_and_vertex_layout_match_spec_bytes():
    icn = tiny_icn()
    data = build_icn_bytes(icn)
    # header
    assert struct.unpack_from("<5I", data, 0) == (0x00010000, 1, 0x07, 0x3F800000, 3)
    # first vertex record: pos(8) normal(8) uv(4) rgba(4) = 24 bytes for one shape
    assert vertex_dtype(1).itemsize == 24
    assert struct.unpack_from("<4h", data, 20) == (0, 0, 0, 0)
    assert struct.unpack_from("<4h", data, 28) == (0, 0, -4096, 0)
    assert struct.unpack_from("<2h", data, 36) == (0, 0)
    assert data[40:44] == bytes([0x80] * 4)
    assert struct.unpack_from("<4h", data, 44) == (4096, 0, 0, 0)  # second vertex
    # animation header right after the vertex segment
    anim_off = 20 + 3 * 24
    assert struct.unpack_from("<IIfII", data, anim_off) == (1, 1, 1.0, 0, 1)
    assert struct.unpack_from("<II", data, anim_off + 20) == (0, 1)
    assert struct.unpack_from("<ff", data, anim_off + 28) == (0.0, 1.0)
    tex_off = anim_off + 36
    assert len(data) == tex_off + 32768
    assert struct.unpack_from("<H", data, tex_off + 2)[0] == 1


def test_multi_shape_vertex_record_interleaving():
    icn = tiny_icn(shapes=3, anim=IcnAnimation(10, 1.0, 0, [AnimFrame(i, [(0.0, 1.0)]) for i in range(3)]))
    data = build_icn_bytes(icn)
    assert vertex_dtype(3).itemsize == 3 * 8 + 16
    rec = 20 + 2 * 40  # third vertex
    ys = [struct.unpack_from("<h", data, rec + s * 8 + 2)[0] for s in range(3)]
    assert ys == [-4096, -4196, -4296]


def test_roundtrip_identical_and_texture_types():
    for compress in (False, True):
        icn = tiny_icn(shapes=2, compress=compress, anim=IcnAnimation(
            60, 0.5, 0, [AnimFrame(0, [(0, 1), (30, 0), (60, 1)]), AnimFrame(1, [(0, 0), (30, 1), (60, 0)])]))
        data = build_icn_bytes(icn)
        back, rep = parse_icn(data, strict=True)
        assert back.texture_type == (0x0F if compress else 0x07)
        assert np.array_equal(back.shapes, icn.shapes)
        assert np.array_equal(back.texture, icn.texture)
        assert back.animation.frame_length == 60 and back.animation.anim_speed == 0.5
        assert rep.end_offset == len(data) and not rep.warnings
        assert build_icn_bytes(back) == data


def test_untextured_icon():
    data = build_icn_bytes(tiny_icn(texture=False))
    back, rep = parse_icn(data)
    assert back.texture is None and back.texture_type == 0x03
    assert rep.end_offset == len(data)


def test_rle_roundtrip_and_only_repeat_packets():
    rng = np.random.default_rng(1)
    cases = [np.zeros(16384, np.uint16), rng.integers(0, 65536, 16384).astype(np.uint16),
             np.repeat(rng.integers(0, 65536, 64), 256).astype(np.uint16)]
    for px in cases:
        enc = rle_encode(px)
        words = np.frombuffer(enc, "<u2")
        assert np.all(words[0::2] < 0xFF00)          # every code is a repeat count
        assert np.array_equal(rle_decode(enc), px)
    assert len(rle_encode(cases[0])) == 4             # 16384 identical pixels = one packet


def test_rle_decoder_handles_literal_packets():
    # 0xFFFE => copy 0x10000-0xFFFE = 2 literal pixels (ps2iconsys / mymc semantics)
    stream = struct.pack("<HHH", 0xFFFE, 0x1111, 0x2222) + struct.pack("<HH", 3, 0x3333)
    out = rle_decode(stream, 5)
    assert out.tolist() == [0x1111, 0x2222, 0x3333, 0x3333, 0x3333]


def test_validation_errors():
    icn = tiny_icn()
    icn.shapes = icn.shapes[:, :2]
    with pytest.raises(IcnValidationError):
        build_icn_bytes(icn)
    icn = tiny_icn(anim=IcnAnimation(1, 1.0, 0, [AnimFrame(5, [(0, 1)])]))
    with pytest.raises(IcnValidationError):
        build_icn_bytes(icn)


def _parse_mymc_style(data):
    """Independent re-implementation of mymc's reading: 16-byte frame headers followed
    by (key_count - 1) keys.  Byte-compatible files must parse identically."""
    _, shapes, _, _, nv = struct.unpack_from("<5I", data, 0)
    off = 20 + nv * (shapes * 8 + 16)
    _, _, _, _, nframes = struct.unpack_from("<IIfII", data, off)
    off += 20
    frames = []
    for _ in range(nframes):
        sid, nkeys, t0, v0 = struct.unpack_from("<IIff", data, off)
        off += 16
        keys = [(t0, v0)] + [struct.unpack_from("<ff", data, off + 8 * k) for k in range(nkeys - 1)]
        off += 8 * (nkeys - 1)
        frames.append((sid, keys))
    return frames, off


def test_frame_layout_compatible_with_16_byte_header_readers():
    anim = IcnAnimation(90, 1.0, 0, [AnimFrame(i, [(0, float(i == 0)), (45, float(i == 1)), (90, float(i == 0))])
                                     for i in range(2)])
    icn = tiny_icn(shapes=2, anim=anim)
    data = build_icn_bytes(icn)
    frames, off = _parse_mymc_style(data)
    back, rep = parse_icn(data)
    assert off == rep.texture_offset
    assert [(f.shape_id, [tuple(k) for k in f.keys]) for f in back.animation.frames] == \
        [(s, [tuple(map(float, k)) for k in ks]) for s, ks in frames]


def test_shape_weight_evaluation():
    anim = IcnAnimation(100, 1.0, 0, [AnimFrame(0, [(0, 1), (50, 0), (100, 1)]),
                                      AnimFrame(1, [(0, 0), (50, 1), (100, 0)])])
    assert np.allclose(evaluate_shape_weights(anim, 2, 0), [1, 0])
    assert np.allclose(evaluate_shape_weights(anim, 2, 25), [0.5, 0.5])
    assert np.allclose(evaluate_shape_weights(anim, 2, 50), [0, 1])
    assert np.allclose(evaluate_shape_weights(anim, 2, 150), [0, 1])  # wraps


REFERENCE_DIR = os.environ.get("PS2ICON_REFERENCE_DIR")


@pytest.mark.skipif(not REFERENCE_DIR, reason="set PS2ICON_REFERENCE_DIR to a folder of real .icn/.ico files")
def test_reference_icons_roundtrip_byte_identical():
    """Parse every real icon in the folder and re-serialise it; the bytes must match."""
    found = 0
    for root, _, files in os.walk(REFERENCE_DIR):
        for fn in files:
            if fn.lower().endswith((".icn", ".ico")):
                data = open(os.path.join(root, fn), "rb").read()
                icn, rep = parse_icn(data)
                if rep.end_offset != len(data):
                    continue  # trailing padding: content comparison only
                assert build_icn_bytes(icn) == data, fn
                found += 1
    assert found


def test_texture_type_values_understood_by_other_readers():
    """mymc treats only 0x07 as uncompressed (anything else as RLE); the Blender add-on and
    icondumper2 use bit 2 = textured and bit 3 = compressed.  Only 0x07 / 0x0F satisfy all."""
    for compress in (False, True):
        t = tiny_icn(compress=compress).texture_type
        assert t in (0x07, 0x0F)
        assert (t == 0x07) == (not compress)            # mymc rule
        assert t & 0x04 and bool(t & 0x08) == compress  # bitmask rule

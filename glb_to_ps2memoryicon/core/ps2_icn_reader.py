"""PS2 icon (.icn) parser - used to read back and verify exported files and to
import existing icons as reference."""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

from .ps2_icn_writer import (
    ANIM_TAG, FIXED_ONE, ICN_MAGIC, ICN_RESERVED, TEX_PIXELS, AnimFrame, IcnAnimation,
    IcnFile, rle_decode, vertex_dtype,
)


class IcnParseError(ValueError):
    pass


@dataclass
class IcnReport:
    """Structural information gathered while parsing (offsets, sizes, warnings)."""
    file_size: int = 0
    vertex_offset: int = 20
    animation_offset: int = 0
    texture_offset: int = 0
    texture_bytes: int = 0
    end_offset: int = 0
    warnings: list[str] = field(default_factory=list)


def parse_icn(data: bytes, strict: bool = False) -> tuple[IcnFile, IcnReport]:
    rep = IcnReport(file_size=len(data))
    if len(data) < 20:
        raise IcnParseError("File too small for an ICN header.")
    magic, shapes, tex_type, reserved, nverts = struct.unpack_from("<5I", data, 0)
    if magic != ICN_MAGIC:
        msg = f"Unexpected magic 0x{magic:08X} (expected 0x00010000)"
        if strict:
            raise IcnParseError(msg)
        rep.warnings.append(msg)
    if reserved != ICN_RESERVED:
        rep.warnings.append(f"Reserved header field is 0x{reserved:08X} (usually 0x3F800000)")
    if shapes == 0 or shapes > 1024:
        raise IcnParseError(f"Implausible shape count {shapes}")
    if nverts % 3:
        raise IcnParseError(f"Vertex count {nverts} is not a multiple of 3")

    dt = vertex_dtype(shapes)
    vend = 20 + dt.itemsize * nverts
    if vend + 20 > len(data):
        raise IcnParseError("File truncated inside the vertex segment.")
    rec = np.frombuffer(data, dtype=dt, count=nverts, offset=20)
    shapes_arr = np.ascontiguousarray(np.transpose(rec["pos"], (1, 0, 2))).astype(np.int16)

    rep.animation_offset = vend
    tag, frame_length, speed, play_offset, nframes = struct.unpack_from("<IIfII", data, vend)
    if tag != ANIM_TAG:
        msg = f"Animation tag is {tag} (expected 1)"
        if strict:
            raise IcnParseError(msg)
        rep.warnings.append(msg)
    off = vend + 20
    frames = []
    for _ in range(nframes):
        if off + 8 > len(data):
            raise IcnParseError("File truncated inside animation frames.")
        sid, nkeys = struct.unpack_from("<II", data, off)
        off += 8
        if off + 8 * nkeys > len(data):
            raise IcnParseError("File truncated inside animation keys.")
        keys = [struct.unpack_from("<ff", data, off + 8 * k) for k in range(nkeys)]
        off += 8 * nkeys
        if sid >= shapes:
            rep.warnings.append(f"Frame references shape {sid} >= shape count {shapes}")
        frames.append(AnimFrame(sid, [(float(t), float(v)) for t, v in keys]))

    rep.texture_offset = off
    texture = None
    compressed = bool(tex_type & 0x08)
    if tex_type & 0x04:
        if compressed:
            if off + 4 > len(data):
                raise IcnParseError("Missing compressed texture size.")
            (size,) = struct.unpack_from("<I", data, off)
            if off + 4 + size > len(data):
                raise IcnParseError("Compressed texture truncated.")
            texture = rle_decode(data[off + 4: off + 4 + size])
            rep.texture_bytes = 4 + size
        else:
            if off + TEX_PIXELS * 2 > len(data):
                raise IcnParseError("Uncompressed texture truncated.")
            texture = np.frombuffer(data, dtype="<u2", count=TEX_PIXELS, offset=off).astype(np.uint16)
            rep.texture_bytes = TEX_PIXELS * 2
    rep.end_offset = off + rep.texture_bytes
    if rep.end_offset != len(data):
        rep.warnings.append(f"{len(data) - rep.end_offset} trailing byte(s) after the texture segment")

    icn = IcnFile(
        shapes=shapes_arr,
        normals=rec["nrm"].astype(np.int16).copy(),
        uvs=rec["uv"].astype(np.int16).copy(),
        colors=rec["col"].astype(np.uint8).copy(),
        animation=IcnAnimation(int(frame_length), float(speed), int(play_offset), frames),
        texture=texture,
        compress_texture=compressed,
        magic=magic,
        reserved=reserved,
        texture_type_override=tex_type,
    )
    return icn, rep


def read_icn(path) -> tuple[IcnFile, IcnReport]:
    with open(path, "rb") as fh:
        return parse_icn(fh.read())


def icn_float_positions(icn: IcnFile) -> np.ndarray:
    """(S, N, 3) float positions in PS2 icon space."""
    return icn.shapes[:, :, :3].astype(np.float32) / FIXED_ONE


def evaluate_shape_weights(anim: IcnAnimation, shape_count: int, t: float) -> np.ndarray:
    """Shape weights at time t (in animation ticks).

    Each frame record is treated as a weight curve for its shape: keys are
    (time, weight) pairs interpolated linearly, wrapping around frame_length.
    Weights are normalised to sum to 1 (the approach used by mymc's renderer).
    """
    w = np.zeros(shape_count, dtype=np.float64)
    length = float(anim.frame_length)
    if not anim.frames or shape_count == 1:
        w[0] = 1.0
        return w
    if length > 0:
        t = t % length
    for fr in anim.frames:
        keys = sorted(fr.keys)
        if not keys:
            continue
        if len(keys) == 1 or length <= 0:
            val = keys[0][1]
        else:
            prev = None
            nxt = None
            for kt, kv in keys:
                if kt <= t:
                    prev = (kt, kv)
                if kt >= t and nxt is None:
                    nxt = (kt, kv)
            if prev is None:
                prev = (keys[-1][0] - length, keys[-1][1])
            if nxt is None:
                nxt = (keys[0][0] + length, keys[0][1])
            span = nxt[0] - prev[0]
            a = 0.0 if span <= 1e-9 else (t - prev[0]) / span
            val = prev[1] * (1 - a) + nxt[1] * a
        if 0 <= fr.shape_id < shape_count:
            w[fr.shape_id] += max(val, 0.0)
    total = w.sum()
    if total <= 1e-9:
        w[:] = 0
        w[0] = 1.0
    else:
        w /= total
    return w

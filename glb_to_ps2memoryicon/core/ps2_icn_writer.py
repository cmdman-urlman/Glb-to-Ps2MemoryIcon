"""PS2 memory-card 3D icon (.icn / .ico) binary writer.

File layout (all values little-endian), cross-checked against Martin Akesson's
"PS2 Icon Format v0.5", ps2iconsys (Ghulbus), mymc(+) and icondumper2:

    Header (20 bytes)
        u32 magic            = 0x00010000
        u32 animation_shapes   number of morph shapes stored per vertex
        u32 texture_type       bit2 = textured, bit3 = RLE compressed
                               (0x07 uncompressed, 0x0F compressed, 0x03 none)
        u32 reserved         = 0x3F800000 (1.0f)
        u32 vertex_count       multiple of 3 (unindexed triangle list)

    Vertex segment, vertex_count records of:
        animation_shapes x { s16 x, s16 y, s16 z, u16 w }   positions (4.12 fixed point)
        s16 nx, s16 ny, s16 nz, u16 nw                      normal    (4.12 fixed point)
        s16 u, s16 v                                        texcoord  (4.12 fixed point)
        u8 r, g, b, a                                       vertex colour

    Animation segment
        u32 tag = 1, u32 frame_length, f32 anim_speed, u32 play_offset, u32 frame_count
        frame_count x { u32 shape_id, u32 key_count, key_count x { f32 time, f32 value } }

    Texture segment (only when bit2 of texture_type is set)
        uncompressed : 128*128 u16 pixels, A1B5G5R5 (R in the low bits)
        compressed   : u32 byte_size, then RLE stream of u16 words

Coordinate system: PS2 icon space is Y-down; the front of the icon faces -Z.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

ICN_MAGIC = 0x00010000
ICN_RESERVED = 0x3F800000
ANIM_TAG = 0x01
TEX_SIZE = 128
TEX_PIXELS = TEX_SIZE * TEX_SIZE
FIXED_ONE = 4096  # 4.12 fixed point

TEXTURE_TYPE_NONE = 0x03
TEXTURE_TYPE_UNCOMPRESSED = 0x07
TEXTURE_TYPE_COMPRESSED = 0x0F

# Several open-source parsers (icondumper2) refuse files with more than 16 shapes;
# staying at or below this keeps exported icons readable by common tools.
RECOMMENDED_MAX_SHAPES = 16

# The PS2 browser rejects icons with too many vertices and shows "Corrupted Data".
# Hardware reports (glb2icn project): a ~4,400-vertex icon failed, a 36-vertex cube worked;
# that project caps meshes at 1,800 vertices.  The exact BIOS limit is not documented.
HARDWARE_SAFE_VERTICES = 1800

# Every animation shape stores another full copy of all vertex positions (8 bytes each),
# so an animated icon needs far more memory per vertex than a static one.
# Hardware test (fat PS2, 2026-11-16, 6 shapes): 660 and 1,092 vertices displayed,
# 2,280 vertices showed "Corrupted Data".  The budget is the vertex-segment size of the
# largest icon confirmed working (1,092 x (6*8 + 16) bytes); the real limit lies
# somewhere below 2,280 x 64 bytes.  The static cap above still applies.
VERTEX_RECORD_FIXED_BYTES = 16          # normal (8) + uv (4) + colour (4)
HARDWARE_SAFE_GEOMETRY_BYTES = 1092 * (6 * 8 + VERTEX_RECORD_FIXED_BYTES)   # 69,888 bytes


def hardware_safe_vertices(shape_count: int) -> int:
    """Largest vertex count (multiple of 3) within the hardware-confirmed budget for this many shapes."""
    per_vertex = 8 * max(1, int(shape_count)) + VERTEX_RECORD_FIXED_BYTES
    return min(HARDWARE_SAFE_VERTICES, HARDWARE_SAFE_GEOMETRY_BYTES // per_vertex) // 3 * 3


@dataclass
class AnimFrame:
    """One animation "frame" record: the weight curve of one shape."""
    shape_id: int
    keys: list[tuple[float, float]] = field(default_factory=list)  # (time, value)


@dataclass
class IcnAnimation:
    frame_length: int = 1
    anim_speed: float = 1.0
    play_offset: int = 0
    frames: list[AnimFrame] = field(default_factory=lambda: [AnimFrame(0, [(0.0, 1.0)])])


@dataclass
class IcnFile:
    """In-memory representation of an ICN file using the raw on-disk integer values."""
    shapes: np.ndarray            # int16 (S, N, 4) positions incl. w
    normals: np.ndarray           # int16 (N, 4)
    uvs: np.ndarray               # int16 (N, 2)
    colors: np.ndarray            # uint8 (N, 4)
    animation: IcnAnimation = field(default_factory=IcnAnimation)
    texture: np.ndarray | None = None   # uint16 (16384,) A1B5G5R5, row-major top-left origin
    compress_texture: bool = False
    # Raw header fields (normally left at their defaults)
    magic: int = ICN_MAGIC
    reserved: int = ICN_RESERVED
    texture_type_override: int | None = None

    @property
    def shape_count(self) -> int:
        return int(self.shapes.shape[0])

    @property
    def vertex_count(self) -> int:
        return int(self.shapes.shape[1])

    @property
    def texture_type(self) -> int:
        if self.texture_type_override is not None:
            return self.texture_type_override
        if self.texture is None:
            return TEXTURE_TYPE_NONE
        return TEXTURE_TYPE_COMPRESSED if self.compress_texture else TEXTURE_TYPE_UNCOMPRESSED


class IcnValidationError(ValueError):
    pass


def vertex_dtype(shape_count: int) -> np.dtype:
    """numpy structured dtype matching one on-disk vertex record."""
    return np.dtype([
        ("pos", "<i2", (shape_count, 4)),
        ("nrm", "<i2", (4,)),
        ("uv", "<i2", (2,)),
        ("col", "u1", (4,)),
    ])


def validate_icn(icn: IcnFile) -> None:
    s, n = icn.shape_count, icn.vertex_count
    if s < 1:
        raise IcnValidationError("An icon needs at least one animation shape.")
    if n == 0 or n % 3 != 0:
        raise IcnValidationError(f"Vertex count must be a non-zero multiple of 3 (got {n}).")
    if icn.shapes.shape != (s, n, 4):
        raise IcnValidationError(f"shapes array has shape {icn.shapes.shape}, expected {(s, n, 4)}")
    if icn.normals.shape != (n, 4):
        raise IcnValidationError("normals array must be (N, 4)")
    if icn.uvs.shape != (n, 2):
        raise IcnValidationError("uvs array must be (N, 2)")
    if icn.colors.shape != (n, 4):
        raise IcnValidationError("colors array must be (N, 4)")
    for f in icn.animation.frames:
        if not (0 <= f.shape_id < s):
            raise IcnValidationError(f"Animation frame references shape {f.shape_id}, but only {s} exist.")
        if len(f.keys) == 0:
            raise IcnValidationError("Every animation frame needs at least one key.")
    if icn.animation.frame_length < 0:
        raise IcnValidationError("frame_length must be >= 0")
    if icn.texture is not None and icn.texture.size != TEX_PIXELS:
        raise IcnValidationError("Texture must contain exactly 128*128 pixels.")


# --------------------------------------------------------------------------- RLE

def rle_encode(pixels: np.ndarray) -> bytes:
    """RLE-compress a 16384-pixel u16 texture.

    Only *repeat* packets (code < 0xFF00 followed by one pixel) are emitted.  The
    literal-run packet (code >= 0xFF00) is documented inconsistently across sources
    (0xFFFF-code vs 0x10000-code pixels), so avoiding it guarantees every known
    decoder - and the PS2 browser - reconstructs exactly the same image.
    """
    px = np.asarray(pixels, dtype=np.uint16).reshape(-1)
    if px.size == 0:
        return b""
    change = np.nonzero(px[1:] != px[:-1])[0] + 1
    starts = np.concatenate(([0], change))
    lengths = np.diff(np.concatenate((starts, [px.size])))
    out = []
    for start, length in zip(starts.tolist(), lengths.tolist()):
        value = int(px[start])
        while length > 0:
            run = min(length, 0xFEFF)
            out.append(run)
            out.append(value)
            length -= run
    return np.asarray(out, dtype="<u2").tobytes()


def rle_decode(data: bytes, pixel_count: int = TEX_PIXELS) -> np.ndarray:
    """Decode an RLE texture stream (both packet types, as used by real icons)."""
    words = np.frombuffer(data[: len(data) // 2 * 2], dtype="<u2")
    out = np.zeros(pixel_count, dtype=np.uint16)
    i = 0
    idx = 0
    nw = len(words)
    while i < nw and idx < pixel_count:
        code = int(words[i])
        i += 1
        if code < 0xFF00:
            if i >= nw:
                break
            end = min(idx + code, pixel_count)
            out[idx:end] = words[i]
            idx = end
            i += 1
        else:
            count = 0x10000 - code  # literal run (ps2iconsys / mymc / icondumper2 semantics)
            chunk = words[i:i + count]
            end = min(idx + len(chunk), pixel_count)
            out[idx:end] = chunk[: end - idx]
            idx = end
            i += count
    return out


# ------------------------------------------------------------------------ writer

def build_icn_bytes(icn: IcnFile) -> bytes:
    validate_icn(icn)
    s, n = icn.shape_count, icn.vertex_count
    parts = [struct.pack("<5I", icn.magic, s, icn.texture_type, icn.reserved, n)]

    rec = np.zeros(n, dtype=vertex_dtype(s))
    rec["pos"] = np.transpose(icn.shapes.astype("<i2"), (1, 0, 2))
    rec["nrm"] = icn.normals.astype("<i2")
    rec["uv"] = icn.uvs.astype("<i2")
    rec["col"] = icn.colors.astype("u1")
    parts.append(rec.tobytes())

    anim = icn.animation
    parts.append(struct.pack("<IIfII", ANIM_TAG, int(anim.frame_length), float(anim.anim_speed),
                             int(anim.play_offset), len(anim.frames)))
    for fr in anim.frames:
        parts.append(struct.pack("<II", fr.shape_id, len(fr.keys)))
        for t, v in fr.keys:
            parts.append(struct.pack("<ff", float(t), float(v)))

    if icn.texture is not None and (icn.texture_type & 0x04):
        tex = np.asarray(icn.texture, dtype="<u2").reshape(-1)
        if icn.texture_type & 0x08:
            payload = rle_encode(tex)
            parts.append(struct.pack("<I", len(payload)))
            parts.append(payload)
        else:
            parts.append(tex.tobytes())
    return b"".join(parts)


def write_icn(path, icn: IcnFile) -> int:
    data = build_icn_bytes(icn)
    with open(path, "wb") as fh:
        fh.write(data)
    return len(data)


def choose_compression(texture: np.ndarray) -> bool:
    """True if RLE actually makes the texture smaller."""
    return len(rle_encode(texture)) + 4 < TEX_PIXELS * 2

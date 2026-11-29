"""Texture conversion: atlas building, 128x128 resampling, UV remapping and
PS2 A1B5G5R5 (16-bit, R in the low bits) encoding."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .glb_importer import ImportedModel
from .ps2_icn_writer import TEX_SIZE

WRAP_CLAMP = 33071
WRAP_MIRROR = 33648
MAX_TILE_REPEAT = 4

_BAYER4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
                    dtype=np.float32) + 0.5) / 16.0


@dataclass
class TextureSettings:
    crop_to_used_uvs: bool = True     # spend atlas pixels only on the used UV region
    padding: int = 1                  # edge padding in texels around atlas islands
    dither: bool = True               # ordered dithering for the 5-bit quantisation
    transparency: str = "opaque"      # "opaque" | "cutout"
    alpha_threshold: int = 128
    resample: str = "lanczos"         # "lanczos" | "bilinear" | "nearest"
    brightness: float = 1.0
    saturation: float = 1.0


@dataclass
class AtlasRegion:
    material: int
    name: str
    rect: tuple[int, int, int, int]   # x, y, w, h in atlas texels
    textured: bool


@dataclass
class AtlasResult:
    image: Image.Image                # 128x128 RGBA
    uvs: np.ndarray                   # (C, 2) atlas UVs 0..1 (top-left origin)
    regions: list[AtlasRegion] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# ------------------------------------------------------------ pixel encoding

def rgba_to_a1b5g5r5(rgba: np.ndarray, dither: bool = True, transparency: str = "opaque",
                     alpha_threshold: int = 128) -> np.ndarray:
    """(128,128,4) uint8 -> (16384,) uint16 in PS2 A1B5G5R5 layout."""
    img = np.asarray(rgba, dtype=np.float32)
    h, w = img.shape[:2]
    rgb = img[..., :3] / 255.0 * 31.0
    q = np.floor(rgb + 0.5)
    if dither:
        # Dither only where the image actually varies: flat areas stay flat (cleaner
        # result and much better RLE compression).
        src = np.asarray(rgba, dtype=np.int16)[..., :3]
        flat = np.ones((h, w), dtype=bool)
        flat[:, :-1] &= np.all(src[:, :-1] == src[:, 1:], axis=-1)
        flat[:, 1:] &= np.all(src[:, 1:] == src[:, :-1], axis=-1)
        flat[:-1, :] &= np.all(src[:-1, :] == src[1:, :], axis=-1)
        flat[1:, :] &= np.all(src[1:, :] == src[:-1, :], axis=-1)
        th = np.tile(_BAYER4, (h // 4 + 1, w // 4 + 1))[:h, :w][..., None]
        q = np.where(flat[..., None], q, np.floor(rgb + th))
    q = np.clip(q, 0, 31).astype(np.uint16)
    if transparency == "cutout":
        a = (img[..., 3] >= alpha_threshold).astype(np.uint16)
    else:
        a = np.ones((h, w), dtype=np.uint16)
    px = q[..., 0] | (q[..., 1] << 5) | (q[..., 2] << 10) | (a << 15)
    return px.reshape(-1).astype(np.uint16)


def a1b5g5r5_to_rgba(px: np.ndarray, honour_alpha: bool = False) -> np.ndarray:
    """(16384,) uint16 -> (128,128,4) uint8."""
    p = np.asarray(px, dtype=np.uint16).reshape(TEX_SIZE, TEX_SIZE)
    r = (p & 0x1F).astype(np.uint16)
    g = ((p >> 5) & 0x1F).astype(np.uint16)
    b = ((p >> 10) & 0x1F).astype(np.uint16)
    out = np.empty((TEX_SIZE, TEX_SIZE, 4), dtype=np.uint8)
    out[..., 0] = (r << 3) | (r >> 2)
    out[..., 1] = (g << 3) | (g >> 2)
    out[..., 2] = (b << 3) | (b >> 2)
    out[..., 3] = np.where((p >> 15) & 1, 255, 0) if honour_alpha else 255
    return out


def _resample_filter(name: str):
    return {"nearest": Image.Resampling.NEAREST, "bilinear": Image.Resampling.BILINEAR}.get(
        name, Image.Resampling.LANCZOS)


def adjust_image(img: Image.Image, brightness: float, saturation: float) -> Image.Image:
    if abs(brightness - 1.0) < 1e-3 and abs(saturation - 1.0) < 1e-3:
        return img
    a = np.asarray(img.convert("RGBA"), dtype=np.float32)
    rgb = a[..., :3]
    if abs(saturation - 1.0) >= 1e-3:
        lum = (rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32))[..., None]
        rgb = lum + (rgb - lum) * saturation
    rgb = rgb * brightness
    a[..., :3] = np.clip(rgb, 0, 255)
    return Image.fromarray(a.astype(np.uint8), "RGBA")


# -------------------------------------------------------------- atlas build

@dataclass
class _Group:
    material: int
    name: str
    tris: np.ndarray
    textured: bool
    image: Image.Image | None = None      # cropped / tiled source region
    norm_uvs: np.ndarray | None = None    # (len(tris)*3, 2) 0..1 inside region
    area: float = 0.0
    color: tuple[int, int, int, int] = (255, 255, 255, 255)


def _wrap_triangles(uv: np.ndarray, wrap_s: int, wrap_t: int) -> np.ndarray:
    """Shift each triangle by a whole number of texture repeats so its UVs start in
    [0,1); handles mirrored repeat and clamp modes. uv: (T, 3, 2)."""
    uv = uv.copy()
    for axis, mode in ((0, wrap_s), (1, wrap_t)):
        c = uv[:, :, axis]
        if mode == WRAP_CLAMP:
            uv[:, :, axis] = np.clip(c, 0.0, 1.0)
            continue
        shift = np.floor(c.min(axis=1) + 1e-6)
        local = c - shift[:, None]
        if mode == WRAP_MIRROR:
            odd = (shift.astype(np.int64) % 2) != 0
            span = np.ceil(local.max(axis=1) - 1e-6)
            span = np.maximum(span, 1)
            local[odd] = span[odd][:, None] - local[odd]
        uv[:, :, axis] = local
    return uv


def build_atlas(model: ImportedModel, uvs: np.ndarray, tri_material: np.ndarray,
                has_uv: np.ndarray, tri_area: np.ndarray, settings: TextureSettings) -> AtlasResult:
    """Pack every used material into one 128x128 texture and remap corner UVs."""
    warnings: list[str] = []
    ntri = len(tri_material)
    uv_tri = uvs.reshape(ntri, 3, 2)
    out_uv = np.zeros((ntri, 3, 2), dtype=np.float64)
    groups: list[_Group] = []
    resample = _resample_filter(settings.resample)

    for mi in np.unique(tri_material):
        mi = int(mi)
        tris = np.nonzero(tri_material == mi)[0]
        mat = model.materials[mi] if 0 <= mi < len(model.materials) else None
        name = mat.name if mat else "Default"
        factor = mat.base_color if mat is not None else np.ones(4, np.float32)
        img = model.images[mat.image_index] if (mat is not None and mat.image_index is not None) else None
        textured = img is not None and bool(np.any(has_uv[tris]))
        g = _Group(material=mi, name=name, tris=tris, textured=textured, area=float(tri_area[tris].sum()))
        if not textured:
            c = np.clip(np.asarray(factor[:4], dtype=np.float64), 0, 1)
            g.color = tuple(int(round(v * 255)) for v in c)
            groups.append(g)
            continue

        local = _wrap_triangles(uv_tri[tris], mat.wrap_s, mat.wrap_t)
        flat = local.reshape(-1, 2)
        umax = float(min(max(flat[:, 0].max(), 1e-3), MAX_TILE_REPEAT))
        vmax = float(min(max(flat[:, 1].max(), 1e-3), MAX_TILE_REPEAT))
        if flat[:, 0].max() > MAX_TILE_REPEAT or flat[:, 1].max() > MAX_TILE_REPEAT:
            warnings.append(f"Material '{name}': UVs tile more than {MAX_TILE_REPEAT}x and were clamped.")
        flat = np.clip(flat, 0.0, [umax, vmax])
        src = img
        # keep tiling manageable: limit the source to 512 px before tiling
        if max(src.size) > 512:
            s = 512 / max(src.size)
            src = src.resize((max(1, int(src.width * s)), max(1, int(src.height * s))), resample)
        reps_u, reps_v = int(math.ceil(umax - 1e-6)), int(math.ceil(vmax - 1e-6))
        reps_u, reps_v = max(reps_u, 1), max(reps_v, 1)
        W, H = src.size
        if reps_u > 1 or reps_v > 1:
            tiled = Image.new("RGBA", (W * reps_u, H * reps_v))
            for iu in range(reps_u):
                for iv in range(reps_v):
                    tile = src
                    if mat.wrap_s == WRAP_MIRROR and iu % 2:
                        tile = tile.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                    if mat.wrap_t == WRAP_MIRROR and iv % 2:
                        tile = tile.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                    tiled.paste(tile, (iu * W, iv * H))
            src = tiled
        if settings.crop_to_used_uvs:
            px0 = int(math.floor(flat[:, 0].min() * W))
            px1 = int(math.ceil(flat[:, 0].max() * W))
            py0 = int(math.floor(flat[:, 1].min() * H))
            py1 = int(math.ceil(flat[:, 1].max() * H))
        else:
            px0, py0, px1, py1 = 0, 0, reps_u * W, reps_v * H
        px1 = max(px1, px0 + 1)
        py1 = max(py1, py0 + 1)
        px0, py0 = max(px0, 0), max(py0, 0)
        px1, py1 = min(px1, src.width), min(py1, src.height)
        region = src.crop((px0, py0, px1, py1))
        # bake the base colour factor
        if np.any(np.abs(np.asarray(factor) - 1.0) > 1e-3):
            a = np.asarray(region, dtype=np.float32) * np.clip(np.asarray(factor, np.float32), 0, 1)
            region = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA")
        g.image = region
        nu = (flat[:, 0] * W - px0) / max(px1 - px0, 1)
        nv = (flat[:, 1] * H - py0) / max(py1 - py0, 1)
        g.norm_uvs = np.clip(np.stack([nu, nv], axis=1), 0, 1)
        groups.append(g)

    atlas = Image.new("RGBA", (TEX_SIZE, TEX_SIZE), (128, 128, 128, 255))
    regions: list[AtlasRegion] = []
    textured = [g for g in groups if g.textured]
    solid = [g for g in groups if not g.textured]

    # solid colours: 4x4 swatches in a strip along the bottom of the atlas
    sw = 4
    per_row = TEX_SIZE // sw
    solid_rows = int(math.ceil(len(solid) / per_row)) if solid else 0
    if solid_rows * sw > TEX_SIZE // 2:
        warnings.append("Too many solid-colour materials; some share swatches.")
        solid_rows = (TEX_SIZE // 2) // sw
    solid_h = solid_rows * sw
    for i, g in enumerate(solid):
        slot = i % max(1, solid_rows * per_row)
        x = (slot % per_row) * sw
        y = TEX_SIZE - solid_h + (slot // per_row) * sw
        atlas.paste(Image.new("RGBA", (sw, sw), g.color), (x, y))
        u = (x + sw / 2) / TEX_SIZE
        v = (y + sw / 2) / TEX_SIZE
        out_uv[g.tris] = (u, v)
        regions.append(AtlasRegion(g.material, g.name, (x, y, sw, sw), False))

    avail_h = TEX_SIZE - solid_h
    if textured:
        rects = _pack_regions(textured, TEX_SIZE, avail_h)
        if rects is None:
            warnings.append("Atlas packing failed; textures were squeezed into a grid.")
            n = len(textured)
            cols = int(math.ceil(math.sqrt(n)))
            rows = int(math.ceil(n / cols))
            cw, ch = TEX_SIZE // cols, max(1, avail_h // rows)
            rects = [((i % cols) * cw, (i // cols) * ch, cw, ch) for i in range(n)]
        pad = max(0, int(settings.padding))
        for g, (x, y, w, h) in zip(textured, rects):
            p = pad if (w > 2 * pad + 1 and h > 2 * pad + 1) else 0
            iw, ih = w - 2 * p, h - 2 * p
            img = g.image.resize((iw, ih), resample)
            arr = np.asarray(img)
            if p:
                arr = np.pad(arr, ((p, p), (p, p), (0, 0)), mode="edge")
            atlas.paste(Image.fromarray(arr, "RGBA"), (x, y))
            nuv = g.norm_uvs.reshape(-1, 3, 2)
            out_uv[g.tris, :, 0] = (x + p + nuv[:, :, 0] * iw) / TEX_SIZE
            out_uv[g.tris, :, 1] = (y + p + nuv[:, :, 1] * ih) / TEX_SIZE
            regions.append(AtlasRegion(g.material, g.name, (x, y, w, h), True))

    atlas = adjust_image(atlas, settings.brightness, settings.saturation)
    return AtlasResult(image=atlas, uvs=out_uv.reshape(-1, 2), regions=regions, warnings=warnings)


def _pack_regions(groups: list[_Group], width: int, height: int):
    """Shelf-pack rectangles whose areas follow each group's surface-area share.

    Returns a list of (x, y, w, h) or None.  A single region fills the whole space
    (UVs are normalised, so stretching maximises texel density)."""
    if height < 4:
        return None
    if len(groups) == 1:
        return [(0, 0, width, height)]
    total = sum(max(g.area, 1e-9) for g in groups)
    shares = [max(g.area, 1e-9) / total for g in groups]
    # every island gets at least ~1.5% of the atlas so tiny parts stay legible
    shares = [max(s, 0.015) for s in shares]
    aspects = []
    for g in groups:
        w, h = g.image.size
        aspects.append(min(max(w / max(h, 1), 0.25), 4.0))

    def try_pack(scale):
        sizes = []
        for s, a in zip(shares, aspects):
            area = s * width * height * scale
            w = int(max(4, min(width, round(math.sqrt(area * a)))))
            h = int(max(4, min(height, round(math.sqrt(area / a)))))
            sizes.append((w, h))
        order = sorted(range(len(sizes)), key=lambda i: -sizes[i][1])
        rects = [None] * len(sizes)
        x = y = shelf_h = 0
        for i in order:
            w, h = sizes[i]
            if x + w > width:
                x = 0
                y += shelf_h
                shelf_h = 0
            if y + h > height or w > width:
                return None
            rects[i] = (x, y, w, h)
            x += w
            shelf_h = max(shelf_h, h)
        return rects

    lo, hi = 0.05, 1.6
    best = try_pack(lo)
    if best is None:
        return None
    for _ in range(18):
        mid = (lo + hi) / 2
        r = try_pack(mid)
        if r is not None:
            best, lo = r, mid
        else:
            hi = mid
    return _grow_rects(best, width, height)


def _grow_rects(rects, width, height):
    """Expand each packed rectangle right/down into free space to use leftover texels."""
    rects = [list(r) for r in rects]

    def free(x, y, w, h, skip):
        if x + w > width or y + h > height:
            return False
        for j, (ox, oy, ow, oh) in enumerate(rects):
            if j == skip:
                continue
            if x < ox + ow and ox < x + w and y < oy + oh and oy < y + h:
                return False
        return True
    changed = True
    while changed:
        changed = False
        for i, (x, y, w, h) in enumerate(rects):
            if free(x, y, w + 1, h, i):
                rects[i][2] += 1
                changed = True
            if free(x, y, rects[i][2], h + 1, i):
                rects[i][3] += 1
                changed = True
    return [tuple(r) for r in rects]


def image_to_atlas(img: Image.Image, settings: TextureSettings) -> Image.Image:
    """Fit a user-supplied image to the 128x128 atlas size."""
    img = img.convert("RGBA")
    if img.size != (TEX_SIZE, TEX_SIZE):
        img = img.resize((TEX_SIZE, TEX_SIZE), _resample_filter(settings.resample))
    return img


def encode_atlas(img: Image.Image, settings: TextureSettings) -> np.ndarray:
    arr = np.asarray(img.convert("RGBA"))
    return rgba_to_a1b5g5r5(arr, dither=settings.dither, transparency=settings.transparency,
                            alpha_threshold=settings.alpha_threshold)

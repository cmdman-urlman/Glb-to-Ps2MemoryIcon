import numpy as np
from PIL import Image

from glb_to_ps2memoryicon.core.glb_importer import ImportedModel, MaterialData
from glb_to_ps2memoryicon.core.texture_converter import (TextureSettings, a1b5g5r5_to_rgba, build_atlas,
                                                    rgba_to_a1b5g5r5)


def test_pixel_bit_layout():
    img = np.zeros((128, 128, 4), np.uint8)
    img[0, 0] = (255, 0, 0, 255)
    img[0, 1] = (0, 255, 0, 255)
    img[0, 2] = (0, 0, 255, 255)
    img[0, 3] = (255, 255, 255, 0)
    px = rgba_to_a1b5g5r5(img, dither=False)
    assert px[0] == 0x801F          # A=1, R in the low 5 bits
    assert px[1] == 0x83E0
    assert px[2] == 0xFC00
    assert px[3] == 0xFFFF          # opaque mode ignores alpha
    px = rgba_to_a1b5g5r5(img, dither=False, transparency="cutout")
    assert px[3] == 0x7FFF


def test_decode_inverse():
    rng = np.random.default_rng(0)
    px = rng.integers(0, 0x10000, 16384).astype(np.uint16)
    rgba = a1b5g5r5_to_rgba(px, honour_alpha=True)
    again = rgba_to_a1b5g5r5(rgba, dither=False, transparency="cutout")
    assert np.array_equal(again, px)


def test_dither_stays_close():
    grad = np.zeros((128, 128, 4), np.uint8)
    grad[..., 0] = np.linspace(0, 255, 128)[None, :]
    grad[..., 3] = 255
    px = rgba_to_a1b5g5r5(grad, dither=True)
    back = a1b5g5r5_to_rgba(px).astype(int)
    assert np.abs(back[..., 0] - grad[..., 0]).max() <= 9


def _model(mats, images):
    return ImportedModel(path="x.glb", nodes=[], meshes=[], materials=mats, images=images, skins=[],
                         animations=[], scene_roots=[])


def test_atlas_remaps_into_regions_and_handles_tiling():
    red = Image.new("RGBA", (32, 32), (255, 0, 0, 255))
    blue = Image.new("RGBA", (16, 64), (0, 0, 255, 255))
    mats = [MaterialData("A", np.ones(4, np.float32), 0), MaterialData("B", np.ones(4, np.float32), 1),
            MaterialData("C", np.array([0, 1, 0, 1], np.float32))]
    model = _model(mats, [red, blue])
    # 3 triangles: A with tiling UVs (0..2), B normal, C untextured
    uvs = np.array([[0, 0], [2, 0], [0, 2], [0, 0], [1, 0], [0, 1], [0, 0], [0, 0], [0, 0]], float)
    tri_mat = np.array([0, 1, 2])
    res = build_atlas(model, uvs, tri_mat, np.array([True, True, False]), np.array([1.0, 1.0, 1.0]),
                      TextureSettings())
    assert res.image.size == (128, 128)
    assert np.all(res.uvs >= 0) and np.all(res.uvs <= 1)
    arr = np.asarray(res.image)
    regs = {r.name: r for r in res.regions}
    for name, colour in (("A", (255, 0, 0)), ("B", (0, 0, 255)), ("C", (0, 255, 0))):
        x, y, w, h = regs[name].rect
        assert tuple(arr[y + h // 2, x + w // 2, :3]) == colour
    # every corner samples its own material colour
    for corner, colour in zip(range(0, 9, 3), ((255, 0, 0), (0, 0, 255), (0, 255, 0))):
        u, v = res.uvs[corner + 1] if corner < 6 else res.uvs[corner]
        px = arr[min(int(v * 128), 127), min(int(u * 128), 127), :3]
        assert tuple(px) == colour
    # regions do not overlap
    rects = [r.rect for r in res.regions]
    for i, a in enumerate(rects):
        for b in rects[i + 1:]:
            assert not (a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3])

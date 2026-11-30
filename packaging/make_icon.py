"""Draws the Glb to Ps2MemoryIcon application icon and writes it in every format the builds need.

    python packaging/make_icon.py

Outputs
    glb_to_ps2memoryicon/gui/resources/app_icon.png   window / taskbar icon (512 px)
    packaging/icon.ico                                Windows executable icon (16-256 px)
    packaging/icon.icns                               macOS app bundle icon
    docs/favicon.png                                  website icon (64 px)

The design: the PS2-browser style blue-purple gradient, a memory card, and a 3D cube
(the model) floating above it.
"""
from __future__ import annotations

import os

from PIL import Image, ImageDraw, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = 4096                     # drawing size; scaled down for anti-aliasing


def _gradient(size: int, top: tuple, bottom: tuple) -> Image.Image:
    g = Image.new("RGB", (1, 256))
    for y in range(256):
        t = y / 255
        g.putpixel((0, y), tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3)))
    return g.resize((size, size), Image.BILINEAR)


def draw(size: int = S) -> Image.Image:
    k = size / 1024.0

    def p(*xy):
        return [v * k for v in xy]

    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))

    # rounded-square background with the gradient
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle(p(40, 40, 984, 984), radius=200 * k, fill=255)
    img.paste(_gradient(size, (38, 52, 128), (128, 40, 112)), (0, 0), mask)

    # soft glow behind the cube
    glow = Image.new("L", (size, size), 0)
    ImageDraw.Draw(glow).ellipse(p(262, 110, 762, 560), fill=110)
    glow = glow.filter(ImageFilter.GaussianBlur(90 * k))
    img.paste(Image.new("RGBA", (size, size), (150, 180, 255, 255)), (0, 0),
              Image.composite(glow, Image.new("L", (size, size), 0), mask))

    d = ImageDraw.Draw(img)

    # memory card (with drop shadow)
    shadow = Image.new("L", (size, size), 0)
    ImageDraw.Draw(shadow).rounded_rectangle(p(282, 498, 762, 922), radius=48 * k, fill=150)
    shadow = shadow.filter(ImageFilter.GaussianBlur(24 * k))
    img.paste(Image.new("RGBA", (size, size), (10, 8, 30, 255)), (0, 0), shadow)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle(p(272, 480, 752, 900), radius=48 * k, fill=(236, 239, 250))
    # connector strip with contacts
    d.rounded_rectangle(p(312, 516, 712, 590), radius=16 * k, fill=(52, 60, 92))
    for i in range(8):
        x = 336 + i * 46
        d.rounded_rectangle(p(x, 532, x + 26, 574), radius=6 * k, fill=(214, 178, 88))
    # label area
    d.rounded_rectangle(p(312, 624, 712, 864), radius=28 * k, fill=(53, 87, 201))
    d.rounded_rectangle(p(352, 672, 600, 700), radius=14 * k, fill=(232, 236, 255))
    d.rounded_rectangle(p(352, 728, 532, 752), radius=12 * k, fill=(160, 180, 245))
    d.rounded_rectangle(p(352, 780, 664, 804), radius=12 * k, fill=(160, 180, 245))

    # isometric cube floating above the card
    cx, cy, r = 512, 300, 190
    top = [(cx, cy - r), (cx + r * 0.866, cy - r / 2), (cx, cy), (cx - r * 0.866, cy - r / 2)]
    left = [(cx - r * 0.866, cy - r / 2), (cx, cy), (cx, cy + r), (cx - r * 0.866, cy + r / 2)]
    right = [(cx, cy), (cx + r * 0.866, cy - r / 2), (cx + r * 0.866, cy + r / 2), (cx, cy + r)]
    sc = lambda pts: [(x * k, y * k) for x, y in pts]  # noqa: E731
    d.polygon(sc(top), fill=(170, 228, 255))
    d.polygon(sc(left), fill=(64, 156, 245))
    d.polygon(sc(right), fill=(34, 104, 214))
    edge = (255, 255, 255)
    w = max(1, int(10 * k))
    for a, b in [(top[0], top[1]), (top[1], top[2]), (top[2], top[3]), (top[3], top[0]),
                 (left[2], left[3]), (left[0], left[3]), (left[1], left[2]), (right[2], right[3]),
                 (right[1], right[2])]:
        d.line(sc([a, b]), fill=edge, width=w)
    return img


def main() -> None:
    big = draw()
    out = {}
    for px in (16, 24, 32, 48, 64, 128, 256, 512, 1024):
        out[px] = big.resize((px, px), Image.LANCZOS)
    res = os.path.join(ROOT, "glb_to_ps2memoryicon", "gui", "resources")
    os.makedirs(res, exist_ok=True)
    out[512].save(os.path.join(res, "app_icon.png"), optimize=True)
    out[256].save(os.path.join(ROOT, "packaging", "icon.ico"),
                  sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)], append_images=[])
    out[1024].save(os.path.join(ROOT, "packaging", "icon.icns"))
    out[64].save(os.path.join(ROOT, "docs", "favicon.png"), optimize=True)
    out[256].save(os.path.join(ROOT, "docs", "icon-256.png"), optimize=True)
    print("icons written")


if __name__ == "__main__":
    main()

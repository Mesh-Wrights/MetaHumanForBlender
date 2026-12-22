"""Builds the Windows installer's background images from the Blender render.

    python installer/windows/art/make_background.py <hero.png from render_hero.py>

Writes background-100.png, background-150.png and background-200.png next to this script (the
installer picks the one that matches the screen's DPI), and setup.ico, the logo as an icon. The render is graded (glow, darkened
edges where text and buttons sit) and the header (logo and product name) is drawn on top.
Needs Pillow and numpy.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).parent
W, H = 600, 430                      # wizard client size in logical pixels (see the .iss)
BG = np.array([14, 14, 16], float)   # a touch darker than the site's #161618
ACCENT = np.array([240, 144, 60], float)
FONT = r"C:\Windows\Fonts\seguisb.ttf"


def graded(hero):
    a = np.asarray(hero.convert("RGB"), float)
    h, w = a.shape[:2]
    luma = a @ [0.2126, 0.7152, 0.0722]
    # orange glow from the lit rungs and rims
    bright = Image.fromarray(np.clip((luma - 90) * 2, 0, 255).astype(np.uint8))
    glow = np.zeros_like(a)
    for radius, amount in ((w / 90, 0.45), (w / 25, 0.35)):
        g = np.asarray(bright.filter(ImageFilter.GaussianBlur(radius)), float)[..., None] / 255
        glow += g * ACCENT * amount
    a = a + glow
    # push the rungs from peach towards the brand orange
    warm = np.clip((luma - 60) / 120, 0, 1)[..., None]
    a = a * (1 - 0.35 * warm) + (a @ [0.2126, 0.7152, 0.0722])[..., None] / 255 * ACCENT * 0.35 * warm * 1.25
    # faint warm haze behind the helix, for depth
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.hypot((xx / w - 0.78) * 1.3, (yy / h - 0.42))
    a += (np.clip(1 - d / 0.7, 0, 1) ** 2)[..., None] * ACCENT * 0.10
    # darken where the text (left) and buttons (bottom) sit
    left = np.clip((xx / w - 0.30) / 0.30, 0, 1) ** 1.5
    bottom = np.clip((0.97 - yy / h) / 0.22, 0, 1)
    keep = np.minimum(np.maximum(left, 0.10), bottom)[..., None]
    a = BG + (a - BG) * keep
    # nothing darker than the window colour (WizardBackColor in the .iss): Inno Setup draws
    # such pixels as white specks
    a = np.maximum(a, BG)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def bezier(p0, p1, p2, p3, n=24):
    return [tuple((1 - t) ** 3 * p0[i] + 3 * (1 - t) ** 2 * t * p1[i] + 3 * (1 - t) * t * t * p2[i] + t ** 3 * p3[i]
                  for i in range(2)) for t in (k / n for k in range(n + 1))]


def logo(size):
    """The add-on's mark (the website's favicon), drawn at size x size."""
    ss = 4
    s = size * ss / 24
    im = Image.new("RGBA", (size * ss, size * ss))
    dr = ImageDraw.Draw(im)
    col = tuple(int(c) for c in ACCENT) + (255,)

    def stroke(pts, width):
        pts = [(x * s, y * s) for x, y in pts]
        dr.line(pts, fill=col, width=round(width * s), joint="curve")
        r = width * s / 2
        for x, y in (pts[0], pts[-1]):
            dr.ellipse((x - r, y - r, x + r, y + r), fill=col)

    stroke(bezier((7, 2), (7, 7), (17, 7), (17, 12)) + bezier((17, 12), (17, 17), (7, 17), (7, 22)), 2)
    stroke(bezier((17, 2), (17, 7), (7, 7), (7, 12)) + bezier((7, 12), (7, 17), (17, 17), (17, 22)), 2)
    for y in (4.5, 9.5, 14.5, 19.5):
        stroke([(8.6, y), (15.4, y)], 1.6)
    return im.resize((size, size), Image.LANCZOS)


def build(base, scale):
    im = base.resize((round(W * scale), round(H * scale)), Image.LANCZOS).convert("RGBA")
    px = lambda v: round(v * scale)
    im.alpha_composite(logo(px(22)), (px(24), px(20)))
    dr = ImageDraw.Draw(im)
    dr.text((px(54), px(31)), "MetaHuman for Blender", font=ImageFont.truetype(FONT, px(14)),
            fill=(242, 240, 237), anchor="lm")
    return im.convert("RGB")


def main():
    base = graded(Image.open(sys.argv[1]))
    for pct in (100, 150, 200):
        out = HERE / f"background-{pct}.png"
        build(base, pct / 100).save(out, optimize=True)
        print(out)
    # the Setup.exe and title bar icon: the logo on its own
    sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256]
    out = HERE / "setup.ico"
    logo(256).save(out, sizes=[(s, s) for s in sizes], append_images=[logo(s) for s in sizes])
    print(out)


if __name__ == "__main__":
    main()

"""Transfer Texture maths: the region a transferred base colour may cover, and how the transferred colour and the
head's own base colour make the new image. No bpy: the bakes are in blender/texture_transfer.py.

All images here are float arrays of shape (height, width, channels), rows from the bottom (v = 0) up, as Blender
stores them, in linear colour unless a function says otherwise.
"""

from __future__ import annotations

import struct
import zlib

import numpy as np


def feather(weights, edges, rings: int) -> np.ndarray:
    """Soften a per-vertex weight across the mesh: `rings` rounds, each giving every vertex the mean of its own
    weight and its neighbours' (`edges`: vertex index pairs). A 0/1 region gets a border about `rings` edges wide
    on each side; inside and outside, far from the border, nothing changes. Weights stay within [0, 1]."""
    w = np.clip(np.asarray(weights, np.float64), 0.0, 1.0)
    e = np.asarray(edges, np.int64).reshape(-1, 2)
    if not len(e) or rings <= 0:
        return w
    deg = np.bincount(e.ravel(), minlength=len(w)).astype(np.float64)
    for _ in range(int(rings)):
        acc = w.copy()
        np.add.at(acc, e[:, 0], w[e[:, 1]])
        np.add.at(acc, e[:, 1], w[e[:, 0]])
        w = acc / (1.0 + deg)
    return np.clip(w, 0.0, 1.0)


def srgb_to_linear(c) -> np.ndarray:
    c = np.asarray(c, np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((np.clip(c, 0.0, None) + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(c) -> np.ndarray:
    c = np.clip(np.asarray(c, np.float32), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1.0 / 2.4) - 0.055).astype(np.float32)


def resample(img, height: int, width: int) -> np.ndarray:
    """Bilinear resampling of an image to another size, texel centres aligned (an image already that size comes
    back unchanged)."""
    img = np.asarray(img, np.float32)
    h, w = img.shape[:2]
    if (h, w) == (height, width):
        return img

    def axis(n_in, n_out):
        x = (np.arange(n_out) + 0.5) * n_in / n_out - 0.5
        x = np.clip(x, 0.0, n_in - 1)
        i0 = np.floor(x).astype(np.int64)
        i1 = np.minimum(i0 + 1, n_in - 1)
        return i0, i1, (x - i0).astype(np.float32)

    y0, y1, fy = axis(h, height)
    x0, x1, fx = axis(w, width)
    fx = fx[None, :, None]
    top = img[y0][:, x0] * (1 - fx) + img[y0][:, x1] * fx
    bot = img[y1][:, x0] * (1 - fx) + img[y1][:, x1] * fx
    return (top * (1 - fy[:, None, None]) + bot * fy[:, None, None]).astype(np.float32)


def rebase(over, old, new) -> np.ndarray:
    """What `over` would be had it been made from `new` rather than from `old`: three images of one size, linear
    colour. Where the two bases agree, and where `over` left its base alone, that is exact. Elsewhere the change is
    taken as a factor per channel, as Neck Seam Match and the creases of a wrinkle bake make it."""
    over, old, new = (np.asarray(a, np.float32) for a in (over, old, new))
    out = over.copy()
    where = (old != new).any(axis=-1)
    o, a, b = over[where], old[where], new[where]
    factor = b * (o / np.maximum(a, 1e-4))
    out[where] = np.where(o == a, b, np.where(a > 1e-4, factor, np.clip(o + b - a, 0.0, None)))
    return out


def png16(pixels) -> bytes:
    """A 16-bit PNG file of an image's values (height, width, 3 or 4 channels, 0 to 1), rows from the bottom up."""
    px = np.asarray(pixels, np.float32)[::-1]
    h, w, channels = px.shape
    rows = np.zeros((h, 1 + 2 * w * channels), np.uint8)           # each row starts with its filter: 0, none
    rows[:, 1:] = np.round(np.clip(px, 0.0, 1.0) * 65535.0).astype(">u2").reshape(h, -1).view(np.uint8)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    head = struct.pack(">IIBBBBB", w, h, 16, {3: 2, 4: 6}[channels], 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(rows, 1))
            + chunk(b"IEND", b""))


def compose(transferred, base, coverage, region, island) -> tuple[np.ndarray, dict]:
    """The new base colour and what it covers.

    transferred: (h, w, 3) the colour baked from the source meshes, meaningful where a ray hit;
    base:        (h, w, 3) the head's own base colour (the MetaHuman map), what shows everywhere else;
    coverage:    (h, w) 1 where a ray from the head met a source, else 0, whatever colour it found;
    region:      (h, w) where the transferred colour is wanted, 0 to 1 (feathered);
    island:      (h, w) 1 inside the head's UV islands, else 0 (for the percentages only).

    The transferred colour shows by coverage x region, the base colour by the rest. So a hole (no ray hit) and
    anything outside the region keep the base colour, and a dark painted area that a ray hit stays dark.
    Returns (rgb, stats): the percentage of the head's UV area a ray hit, and of the region's."""
    cov = np.clip(np.asarray(coverage, np.float32), 0.0, 1.0)
    reg = np.clip(np.asarray(region, np.float32), 0.0, 1.0)
    isl = np.asarray(island, np.float32) > 0.5
    a = (cov * reg)[..., None]
    rgb = np.asarray(base, np.float32)[..., :3] * (1.0 - a) + np.asarray(transferred, np.float32)[..., :3] * a
    area = float(isl.sum())
    want = float((reg * isl).sum())
    stats = {"uv_percent": 100.0 * float(((cov > 0.5) & isl).sum()) / area if area else 0.0,
             "region_percent": 100.0 * float((cov * reg * isl).sum()) / want if want else 0.0,
             "texels": int(area)}
    return rgb.astype(np.float32), stats


def pad(rgb, inside, texels: int) -> np.ndarray:
    """Extend an image past the edges of its UV islands (`inside`, h x w booleans), `texels` rings outwards: each
    ring gives every texel next to the filled ones the mean of its filled neighbours (4-connected). Texels inside the
    islands, and those further out, keep their values. Filtering and mipmaps then don't blend in what lies outside
    an island along its border."""
    out = np.array(rgb, np.float32, copy=True)
    filled = np.asarray(inside, bool).copy()
    for _ in range(int(texels)):
        acc = np.zeros_like(out)
        cnt = np.zeros(filled.shape, np.float32)
        for dst, src in (((slice(1, None), slice(None)), (slice(None, -1), slice(None))),
                         ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
                         ((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
                         ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))):
            f = filled[src]
            acc[dst] += out[src] * f[..., None]
            cnt[dst] += f
        new = ~filled & (cnt > 0)
        if not new.any():
            break
        out[new] = acc[new] / cnt[new][:, None]
        filled |= new
    return out

"""Wrinkle Map Baker maths: which wrinkle maps an expression drives, and how a sculpt's detail goes into them. No bpy:
the bakes are in blender/wrinkle_baker.py.

A MetaHuman face blends wrinkle textures over its own: for each wrinkle texture T (head_wm1_normal, head_cm1_color...)
    weight_T(uv) = clamp( sum over T's animated maps of  map value * mask channel(uv) )
and RigLogic gives each animated map ("<texture>.<region>", region head_wm1_browsRaiseInner_L...) its value from the
face's controls. A bake changes a texture only where the masks of the regions its expression drives cover it: a few
textures are shared by many expressions, each in its own part of the face.

Images are float arrays (height, width, channels), rows from the bottom up as Blender stores them. Normal maps are
tangent space, encoded 0..1 (n * 0.5 + 0.5). Blender bakes and reads them with green up (OpenGL); Unreal reads green
down (DirectX): a map in Unreal's convention has its green turned over first and back after.
"""
from __future__ import annotations

import numpy as np

FLAT = (0.5, 0.5, 1.0)              # a normal map texel that changes nothing
LEAST = 0.05                        # a map this far on in the expression counts as driven by it


def split(full: str) -> tuple[str, str]:
    """An animated map's texture and region: head_wm1_normal.head_wm1_blink_L -> (head_wm1_normal, head_wm1_blink_L)."""
    texture, _, region = full.partition(".")
    return texture, region


def driven(values: dict[str, float], least: float = LEAST) -> dict[str, list[str]]:
    """{texture: [regions]} of the animated maps (full names) at least `least` on in an expression's pose."""
    out: dict[str, list[str]] = {}
    for full, v in sorted(values.items()):
        texture, region = split(full)
        if region and float(v) >= least:
            out.setdefault(texture, []).append(region)
    return out


def is_normal(texture: str) -> bool:
    return texture.endswith("_normal")


def mask_weight(channels) -> np.ndarray:
    """Where a bake may change a texture: the regions' mask channels ((h, w) arrays, 0..1, at the texture's size)
    added and clamped, as the face blends them."""
    channels = list(channels)
    if not channels:
        raise ValueError("No mask")
    acc = np.zeros_like(np.asarray(channels[0], np.float32))
    for c in channels:
        acc += np.asarray(c, np.float32)
    return np.clip(acc, 0.0, 1.0)


def decode(px, directx: bool = False) -> np.ndarray:
    """Unit tangent-space normals from an encoded normal map's RGB (green turned over for a DirectX map)."""
    n = np.asarray(px, np.float32)[..., :3] * 2.0 - 1.0
    if directx:
        n = n * np.float32([1.0, -1.0, 1.0])
    return _unit(n)


def encode(n, directx: bool = False) -> np.ndarray:
    n = _unit(np.asarray(n, np.float32))
    if directx:
        n = n * np.float32([1.0, -1.0, 1.0])
    return np.clip(n * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)


def _unit(n) -> np.ndarray:
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    flat = np.zeros_like(n)
    flat[..., 2] = 1.0
    return np.where(length > 1e-8, n / np.maximum(length, 1e-8), flat).astype(np.float32)


def relative(n, ref) -> np.ndarray:
    """`n` seen from `ref`: each normal turned by the turn that takes its `ref` to straight up (0, 0, 1). The sculpt's
    normals baked against those of the same surface unsculpted give the sculpt's detail alone: the smoothing of the
    subdivision and the tangent frames are the same in both and drop out."""
    n, r = _unit(np.asarray(n, np.float32)), _unit(np.asarray(ref, np.float32))
    z = np.zeros_like(r)
    z[..., 2] = 1.0
    axis = np.cross(r, z)                       # |axis| = sin, r . z = cos
    s = np.linalg.norm(axis, axis=-1, keepdims=True)
    c = r[..., 2:3]
    k = np.where(s > 1e-8, axis / np.maximum(s, 1e-8), 0.0)
    # Rodrigues: n cos + (k x n) sin + k (k . n)(1 - cos)
    out = n * c + np.cross(k, n) * s + k * np.sum(k * n, axis=-1, keepdims=True) * (1.0 - c)
    opposite = (s[..., 0] <= 1e-8) & (c[..., 0] < 0)    # ref pointing straight down: turn half way about x
    out[opposite] = n[opposite] * np.float32([1.0, -1.0, -1.0])
    return _unit(out)


def scale_detail(detail, strength: float) -> np.ndarray:
    """A detail normal made stronger (> 1) or weaker (< 1): its tilt away from straight up scaled."""
    d = _unit(np.asarray(detail, np.float32))
    xy = d[..., :2] * np.float32(strength)
    return _unit(np.concatenate([xy, np.maximum(d[..., 2:3], 1e-4)], axis=-1))


def combine(base, detail) -> np.ndarray:
    """A detail normal laid over a base normal (whiteout blend): the tilts add up, a flat detail gives the base."""
    b, d = _unit(np.asarray(base, np.float32)), _unit(np.asarray(detail, np.float32))
    return _unit(np.concatenate([b[..., :2] + d[..., :2], b[..., 2:3] * d[..., 2:3]], axis=-1))


def bake_normal(base_px, detail, weight, strength: float = 1.0, directx: bool = False) -> tuple[np.ndarray, float]:
    """A wrinkle normal map with a sculpt's detail: base_px (h, w, 3+) the map as it is, encoded; detail (h, w, 3)
    unit normals; weight (h, w) where it may change (mask_weight). Texels outside the weight keep their values
    exactly. Returns (the new RGB, how far it moved at most: the largest change of a channel, 0..1)."""
    base_px = np.asarray(base_px, np.float32)
    rgb = base_px[..., :3].copy()
    w = np.clip(np.asarray(weight, np.float32), 0.0, 1.0)
    where = w > 0.0
    if not where.any():
        return rgb, 0.0
    b = decode(rgb[where], directx)
    d = scale_detail(np.asarray(detail, np.float32)[where], strength)
    mixed = _unit(b * (1.0 - w[where][:, None]) + combine(b, d) * w[where][:, None])
    # only the change the detail makes: a texel the map stores off unit length (most do, a little) stays as stored
    new = np.clip(rgb[where] + encode(mixed, directx) - encode(b, directx), 0.0, 1.0)
    moved = float(np.abs(new - rgb[where]).max(initial=0.0))
    rgb[where] = new
    return rgb, moved


def creases(detail, strength: float = 1.0) -> np.ndarray:
    """How much darker each texel of a colour map gets for a sculpt's detail: 1 (unchanged) to 0 (black), darker in
    the valleys of the detail (where its normals turn towards each other: the divergence of their tilt is negative),
    not on the ridges. `strength` 1 darkens a fold that turns its normals by 45 degrees over a texel by half."""
    d = _unit(np.asarray(detail, np.float32))
    tilt = d[..., :2] / np.maximum(d[..., 2:3], 1e-3)
    div = np.gradient(tilt[..., 0], axis=1) + np.gradient(tilt[..., 1], axis=0)
    return np.clip(1.0 + 0.5 * float(strength) * np.minimum(div, 0.0), 0.0, 1.0).astype(np.float32)


def bake_colour(base_rgb, darken, weight) -> tuple[np.ndarray, float]:
    """A wrinkle colour map darkened by `darken` (creases) where `weight` lets it; elsewhere exactly as it was. Linear
    colour in and out. Returns (the new RGB, the largest change of a channel)."""
    rgb = np.asarray(base_rgb, np.float32)[..., :3].copy()
    w = np.clip(np.asarray(weight, np.float32), 0.0, 1.0)
    where = w > 0.0
    if not where.any():
        return rgb, 0.0
    f = 1.0 - w[where] * (1.0 - np.asarray(darken, np.float32)[where])
    new = rgb[where] * f[:, None]
    moved = float(np.abs(new - rgb[where]).max(initial=0.0))
    rgb[where] = new
    return rgb, moved

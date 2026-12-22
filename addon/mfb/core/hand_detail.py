"""Hand Detail Baker maths: which part of the body is the hands, and how a sculpt's detail and paint go into the body's
normal, cavity and base colour textures. No bpy: the copy and the bakes are in blender/hand_detail.py.

The hands are the body's vertices weighted on the hand and finger joints (hand_l, index_01_l, thumb_03_in_l...): a
vertex's hand weight is the sum of its weights on them, so it fades from 1 to 0 across the wrist as the skin weights
do. The copy to sculpt is made of the faces with a vertex weighted on them at all; a bake changes a texel by the hand
weight there, so the change fades out across the wrist too.

The sculpt's detail comes from two tangent-space normal bakes onto the unsculpted hands: one from the sculpt, one from
the same subdivision unsculpted. Each normal of the first turned by the turn that takes the second to straight up
(relative) leaves only what was sculpted. The body has no animated wrinkle maps: the detail is static.

Images are float arrays (height, width, channels), rows from the bottom up as Blender stores them. Normal maps are
tangent space, encoded 0..1 (n * 0.5 + 0.5). Blender bakes and reads them with green up (OpenGL); Unreal reads green
down (DirectX): a map in Unreal's convention has its green turned over first and back after.

Cavity maps come two ways. MetaHuman Creator's (UE 5.6 and later, body_cavity_3channel) has three channels, which its
skin material (MF_skin_cavity) reads as R concavity, G convexity, B micro cavity: R gets brighter in the sculpt's
creases, G on its ridges, B stays. A single-channel map (grey: R = G = B) is dark in crevices: it gets darker in the
creases and stays on the ridges.
"""
from __future__ import annotations

import re

import numpy as np

FLAT = (0.5, 0.5, 1.0)              # a normal map texel that changes nothing
LEAST = 1e-3                        # a vertex with this much hand weight is part of the hands' copy
REACH_SHARE = 0.02                  # how far the bake looks for the sculpt's surface: this share of a hand's length
SIDES = ("l", "r")
THREE, SINGLE = "THREE", "SINGLE"   # the two kinds of cavity map


# --------------------------------------------------------------------------- the hands on the body


def hand_joints(names, sides=SIDES) -> list[str]:
    """The joints of the hands among `names`, fingers and their helper joints included (index_metacarpal_l,
    pinky_02_dip_l...): their skin weights say how much a vertex is a hand's. Not the toes (indextoe_01_l), nor the
    wrist's twist and helper joints, which the forearm shares."""
    pat = re.compile(rf"^(hand|(thumb|index|middle|ring|pinky)_\w+)_({'|'.join(sides)})$")
    return [n for n in names if pat.match(n)]


def hand_weight(weights, count: int) -> np.ndarray:
    """(V,) how much each vertex is a hand's: its weights on the hand joints (`weights`: {joint: (V,) weights})
    added up, at most 1."""
    acc = np.zeros(int(count), np.float64)
    for w in weights.values():
        acc += np.asarray(w, np.float64)
    return np.clip(acc, 0.0, 1.0)


def region_faces(faces, weight, least: float = LEAST) -> np.ndarray:
    """The indices of the faces (lists of vertex indices) with a vertex of at least `least` hand weight."""
    w = np.asarray(weight, np.float64)
    return np.array([i for i, f in enumerate(faces) if w[list(f)].max(initial=0.0) >= least], np.int64)


def submesh(faces, keep) -> tuple[np.ndarray, list[list[int]]]:
    """The vertices the kept faces use (indices into the whole mesh, in order) and the kept faces numbered over them."""
    kept = [list(faces[int(i)]) for i in keep]
    used = np.unique(np.fromiter((v for f in kept for v in f), np.int64)) if kept else np.zeros(0, np.int64)
    new = {int(v): i for i, v in enumerate(used.tolist())}
    return used, [[new[v] for v in f] for f in kept]


def first_tile(uvs, counts) -> np.ndarray:
    """Face corners' UVs (`counts` corners per face, in order) moved into the first UV tile, each face by whole tiles
    as its middle lies: a texture that repeats (as an image node does) reads them the same, and a bake writes the
    first tile only. A MetaHuman body's UVs lie in the second tile (u from 1 to 2)."""
    uv = np.asarray(uvs, np.float64).reshape(-1, 2)
    counts = np.asarray(counts, np.int64)
    if not len(counts):
        return uv.copy()
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    middle = np.add.reduceat(uv, starts, axis=0) / counts[:, None]
    return uv - np.repeat(np.floor(middle), counts, axis=0)


def reach(points) -> float:
    """How far the bake looks for the sculpt's surface: REACH_SHARE of the largest side of the points' box (a hand
    about 20 cm long gives 4 mm), so it needs no unit."""
    p = np.asarray(points, np.float64).reshape(-1, 3)
    if not len(p):
        return 0.0
    return REACH_SHARE * float((p.max(axis=0) - p.min(axis=0)).max())


# --------------------------------------------------------------------------- normal maps


def _unit(n) -> np.ndarray:
    n = np.asarray(n, np.float32)
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    flat = np.zeros_like(n)
    flat[..., 2] = 1.0
    return np.where(length > 1e-8, n / np.maximum(length, 1e-8), flat).astype(np.float32)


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


def relative(n, ref) -> np.ndarray:
    """`n` seen from `ref`: each normal turned by the turn that takes its `ref` to straight up (0, 0, 1). The sculpt's
    normals baked against those of the same surface unsculpted give the sculpt's detail alone: the smoothing of the
    subdivision and the tangent frames are the same in both and drop out."""
    n, r = _unit(n), _unit(ref)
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
    d = _unit(detail)
    xy = d[..., :2] * np.float32(strength)
    return _unit(np.concatenate([xy, np.maximum(d[..., 2:3], 1e-4)], axis=-1))


def combine(base, detail) -> np.ndarray:
    """A detail normal laid over a base normal (whiteout blend): the tilts add up, a flat detail gives the base."""
    b, d = _unit(base), _unit(detail)
    return _unit(np.concatenate([b[..., :2] + d[..., :2], b[..., 2:3] * d[..., 2:3]], axis=-1))


def bake_normal(base_px, detail, weight, strength: float = 1.0, directx: bool = False) -> tuple[np.ndarray, float]:
    """A normal map with a sculpt's detail: base_px (h, w, 3+) the map as it is, encoded; detail (h, w, 3) unit
    normals; weight (h, w) how much it may change (the hand weight). Texels of weight 0 keep their values exactly,
    and so does every texel when the detail is flat. Returns (the new RGB, the largest change of a channel, 0..1)."""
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
    change = encode(mixed, directx) - encode(b, directx)
    change[np.abs(change) < 1e-6] = 0.0
    new = np.clip(rgb[where] + change, 0.0, 1.0)
    moved = float(np.abs(new - rgb[where]).max(initial=0.0))
    rgb[where] = new
    return rgb, moved


# --------------------------------------------------------------------------- cavity and colour


def curvature(detail, covered=None) -> np.ndarray:
    """(h, w) how each texel of a sculpt's detail bends: the divergence of the normals' tilt, negative in a crease
    (where the normals turn towards each other), positive on a ridge, 0 where it is flat. 0 also on a texel next to
    one the bake didn't cover (`covered`, h x w booleans), where the edge of the hands' UV islands isn't detail."""
    d = _unit(detail)
    tilt = d[..., :2] / np.maximum(d[..., 2:3], 1e-3)
    div = np.gradient(tilt[..., 0], axis=1) + np.gradient(tilt[..., 1], axis=0)
    if covered is not None:
        c = np.asarray(covered, bool)
        inner = c.copy()
        inner[1:, :] &= c[:-1, :]
        inner[:-1, :] &= c[1:, :]
        inner[:, 1:] &= c[:, :-1]
        inner[:, :-1] &= c[:, 1:]
        inner[0, :] = inner[-1, :] = False
        inner[:, 0] = inner[:, -1] = False
        div = np.where(inner, div, 0.0)
    div[np.abs(div) < 1e-6] = 0.0
    return div.astype(np.float32)


def cavity_kind(px, tolerance: float = 1.5 / 255.0) -> str:
    """THREE for a three-channel cavity map (MetaHuman Creator's), SINGLE for a grey one (R = G = B everywhere)."""
    p = np.asarray(px, np.float32)
    if p.ndim < 3 or p.shape[-1] < 3:
        return SINGLE
    spread = max(float(np.abs(p[..., 0] - p[..., 1]).max(initial=0.0)),
                 float(np.abs(p[..., 1] - p[..., 2]).max(initial=0.0)))
    return SINGLE if spread <= tolerance else THREE


def bake_cavity(base_rgb, curv, weight, strength: float = 1.0, kind: str = THREE) -> tuple[np.ndarray, float]:
    """A cavity map with a sculpt's creases and ridges (curv: curvature()). THREE: R (concavity) brighter in the
    creases, G (convexity) brighter on the ridges, B as it was. SINGLE: darker in the creases. `strength` 1 takes a
    fold that turns its normals by 45 degrees over a texel half way. Texels of weight 0, or with no curvature, keep
    their values exactly. Returns (the new RGB, the largest change of a channel)."""
    rgb = np.asarray(base_rgb, np.float32)[..., :3].copy()
    w = np.clip(np.asarray(weight, np.float32), 0.0, 1.0)
    c = np.asarray(curv, np.float32)
    where = (w > 0.0) & (c != 0.0)
    if not where.any():
        return rgb, 0.0
    crease = np.clip(-0.5 * float(strength) * c[where], 0.0, 1.0) * w[where]
    ridge = np.clip(0.5 * float(strength) * c[where], 0.0, 1.0) * w[where]
    old = rgb[where]
    new = old.copy()
    if kind == THREE:
        new[:, 0] = old[:, 0] + (1.0 - old[:, 0]) * crease
        new[:, 1] = old[:, 1] + (1.0 - old[:, 1]) * ridge
    else:
        new = old * (1.0 - crease)[:, None]
    new = np.clip(new, 0.0, 1.0)
    moved = float(np.abs(new - old).max(initial=0.0))
    rgb[where] = new
    return rgb, moved


def bake_colour(base_rgb, paint_rgb, paint_alpha, weight) -> tuple[np.ndarray, float]:
    """A base colour with the paint laid over it, by the weight; elsewhere, and where nothing was painted (alpha 0),
    exactly as it was. The paint is premultiplied, as Blender's paint brushes leave a colour attribute that starts
    transparent black: each stroke mixes (colour, 1) in by its strength, so the RGB holds colour x alpha. Over it:
    base x (1 - alpha) + paint. Linear colour in and out. Returns (the new RGB, the largest change of a channel)."""
    rgb = np.asarray(base_rgb, np.float32)[..., :3].copy()
    w = np.clip(np.asarray(weight, np.float32), 0.0, 1.0)
    alpha = np.clip(np.asarray(paint_alpha, np.float32), 0.0, 1.0)
    where = (alpha * w) > 1e-4
    if not where.any():
        return rgb, 0.0
    old = rgb[where]
    a, k = alpha[where][:, None], w[where][:, None]
    paint = np.minimum(np.clip(np.asarray(paint_rgb, np.float32)[..., :3][where], 0.0, None), a)
    new = old * (1.0 - a * k) + paint * k
    new = np.clip(new, 0.0, None)
    moved = float(np.abs(new - old).max(initial=0.0))
    rgb[where] = new
    return rgb, moved

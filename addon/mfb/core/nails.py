"""Nails and Palms maths: where the nails, palms and soles lie on the body's base colour texture, and how polish and a
tint are painted there. No bpy: the material and the images are in blender/nails.py.

The body has no nail geometry and its export brings no nail mask: the nails are part of the skin and its texture. So
the masks are made here, from the body mesh itself, every time: its LOD 0 vertices (at rest), their normals, their
skin weights and UVs, and the joints of its skeleton. Nothing is read from Epic's textures.

Each digit gets a frame from its last joint (`index_03_l`, `bigtoe_02_l`...): `along` towards the tip, `dorsal` out
of the back of the digit, `side` across it. A finger's dorsal side is the one away from its `_03_in` joint, which
MetaHuman bodies place on the palm side of the last knuckle; a toe's is up. The tip is the digit's farthest vertex
along it. The nail lies on the dorsal side, from the cuticle (a share of the way from the joint to the tip) to the
tip, as wide as a share of the digit there: those shares are anatomy (NAIL_SHAPE), the lengths are measured on the
body. Every texel the hand and foot triangles cover gets its own point, normal and weights (blended across its
triangle), so the outline is drawn at the texture's resolution, not the mesh's.

Palms and soles: the skin of the hand (fingers included) whose normal faces the palm side, and of the foot whose
normal faces down, faded in across the side of the hand and foot.

All images are float arrays (height, width, 3), rows from the bottom (v = 0) up as Blender stores them, in linear
colour.
"""
from __future__ import annotations

import re
import struct
import zlib
from dataclasses import dataclass, field

import numpy as np

from .texture import pad

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
TOES = ("bigtoe", "indextoe", "middletoe", "ringtoe", "littletoe")
SIDES = ("l", "r")

# (cuticle, width): the cuticle's share of the way from the digit's last joint to its tip, and the nail's half width
# as a share of the digit's
NAIL_SHAPE = {"thumb": (0.62, 0.63), "finger": (0.62, 0.57), "bigtoe": (0.42, 0.66), "toe": (0.62, 0.6)}
ROUND = 3.0                 # the outline's exponent: 2 an ellipse, higher squarer, with rounder corners than a box
EDGE = 0.10                 # the nail's soft edge, as a share of its half width
FRENCH_BASE = 0.6           # how much the base colour of a French manicure covers the nail
DORSAL_FADE = (-0.15, 0.25)  # a nail texel whose normal leans less towards the back of the digit than this fades out
PALM_FADE = (0.2, 0.7)      # the palm (and sole) tint fades in as the normal turns towards the palm (the floor)


@dataclass
class Digit:
    key: str                # "index_l", "bigtoe_r"
    kind: str               # a NAIL_SHAPE key
    side: str
    last: str               # the joint the frame starts from
    before: str             # its parent joint: the frame's first direction
    palm_side: str          # the joint on the palm side of `last` (fingers), "" for a toe
    prefix: str             # the digit's joints: names starting with it and ending with _<side>


def digits() -> list[Digit]:
    """The 20 digits: fingers of the left hand, of the right, then the toes of the left foot, of the right."""
    out = []
    for side in SIDES:
        for f in FINGERS:
            out.append(Digit(f"{f}_{side}", "thumb" if f == "thumb" else "finger", side, f"{f}_03_{side}",
                             f"{f}_02_{side}", f"{f}_03_in_{side}", f"{f}_0"))
    for side in SIDES:
        for t in TOES:
            out.append(Digit(f"{t}_{side}", "bigtoe" if t == "bigtoe" else "toe", side, f"{t}_02_{side}",
                             f"{t}_01_{side}", "", f"{t}_"))
    return out


def members(names, prefix: str, side: str) -> list[str]:
    return [n for n in names if n.startswith(prefix) and n.endswith(f"_{side}")]


def hand_joints(names, side: str) -> list[str]:
    """The joints of a hand, fingers included: their weights say how much a vertex is the hand's."""
    pat = re.compile(rf"^(hand|(thumb|index|middle|ring|pinky)_\w+)_{side}$")
    return [n for n in names if pat.match(n)]


def foot_joints(names, side: str) -> list[str]:
    pat = re.compile(rf"^(foot|ball|(big|index|middle|ring|little)toe_\w+)_{side}$")
    return [n for n in names if pat.match(n)]


def needed(names) -> list[str]:
    """The joints the nails are found from that `names` (a skeleton's) lacks: a refusal names them."""
    have = set(names)
    want = []
    for d in digits():
        want += [d.last, d.before] + ([d.palm_side] if d.palm_side else [])
    return [n for n in want if n not in have]


def _unit(v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _smooth(lo, hi, x) -> np.ndarray:
    t = np.clip((np.asarray(x, np.float64) - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@dataclass
class Frame:
    digit: Digit
    origin: np.ndarray
    along: np.ndarray
    dorsal: np.ndarray
    side: np.ndarray
    length: float           # from the last joint to the tip, along
    half_width: float       # the nail's
    cuticle: float          # a share of length
    middle: float           # how far the digit's middle lies along dorsal from the joint (a joint needn't be central)


def frame(digit: Digit, joints: dict, positions, normals, member, up) -> Frame | None:
    """The digit's frame, measured on the vertices whose weight on its joints (`member`) is over a half. None when
    the digit has no such vertex, the skeleton lacks one of its joints, or they lie on top of each other."""
    if any(n and n not in joints for n in (digit.last, digit.before, digit.palm_side)):
        return None
    o = np.asarray(joints[digit.last], np.float64)
    a = _unit(o - np.asarray(joints[digit.before], np.float64))
    if digit.palm_side:
        d = o - np.asarray(joints[digit.palm_side], np.float64)
    else:
        d = np.asarray(up, np.float64)
    d = _unit(d - a * d.dot(a))
    own = np.asarray(member) > 0.5
    if not own.any() or not np.isfinite(a).all() or np.linalg.norm(a) == 0 or np.linalg.norm(d) == 0:
        return None
    rel = np.asarray(positions, np.float64)[own] - o
    t = rel @ a
    length = float(t.max())
    if length <= 0:
        return None
    s = np.cross(a, d)
    cuticle, width = NAIL_SHAPE[digit.kind]
    band = (t > cuticle * length) & (t < 0.9 * length)
    if not band.any():
        return None
    h = rel[band] @ d
    middle = 0.5 * float(h.min() + h.max())
    across = np.abs(rel[band] @ s)
    return Frame(digit, o, a, d, s, length, width * float(np.percentile(across, 95)), cuticle, middle)


def nail(f: Frame, points, normals, member) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(alpha, u, x) at each point: how much it is on the nail (0 to 1, soft at the edge), how far along the nail
    (0 at the cuticle, 1 at the tip) and across it (-1 to 1)."""
    rel = np.asarray(points, np.float64) - f.origin
    t = rel @ f.along / f.length
    x = rel @ f.side / f.half_width
    u = (t - f.cuticle) / (1.0 - f.cuticle)
    # a rounded box: round towards the cuticle, straight sides to the tip, where the dorsal side ends
    r = (np.abs(x) ** ROUND + np.maximum(0.0, 1.0 - 2.0 * u) ** ROUND) ** (1.0 / ROUND)
    alpha = _smooth(1.0, 1.0 - EDGE, r)
    alpha *= _smooth(1.06, 1.0, u)
    alpha *= _smooth(*DORSAL_FADE, np.asarray(normals, np.float64) @ f.dorsal)
    alpha *= (rel @ f.dorsal > f.middle) & (np.asarray(member) > 0.5)
    return alpha, u, x


# --------------------------------------------------------------------------- the styles


@dataclass
class Paint:
    """What one nail gets. Colours are linear RGB."""
    style: str = "PLAIN"
    colour: tuple = (0.45, 0.02, 0.04)
    colour2: tuple = (0.9, 0.88, 0.85)
    coverage: float = 1.0   # how far from the tip the polish reaches, as a share of the nail
    tip: float = 0.3        # French: the tip's depth; Two Colour: the second colour's share, from the tip
    skip: bool = False      # the nail stays as it is


def _noise(seed: int, u, x) -> np.ndarray:
    """Smooth value noise, 0 to 1, over the nail (two octaves), the same for a seed."""
    rng = np.random.default_rng(seed)
    out = np.zeros(np.shape(u))
    for cells, weight in ((5, 0.65), (11, 0.35)):
        grid = rng.random((cells + 1, cells + 1))
        gu = np.clip(u, 0.0, 1.0) * cells
        gx = np.clip((x + 1.0) / 2.0, 0.0, 1.0) * cells
        i, j = np.minimum(gu.astype(int), cells - 1), np.minimum(gx.astype(int), cells - 1)
        fu, fx = gu - i, gx - j
        fu, fx = fu * fu * (3 - 2 * fu), fx * fx * (3 - 2 * fx)
        top = grid[i, j] * (1 - fx) + grid[i, j + 1] * fx
        bot = grid[i + 1, j] * (1 - fx) + grid[i + 1, j + 1] * fx
        out += weight * (top * (1 - fu) + bot * fu)
    return out


def polish(base, alpha, u, x, p: Paint, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(new colour, polish cover) of nail texels: `base` (n, 3) their colour, `alpha`, `u`, `x` from nail(). The cover
    (0 to 1) is where the polish is, for the gloss."""
    base = np.asarray(base, np.float64)
    a = np.asarray(alpha, np.float64)
    if p.skip:
        return base.copy(), np.zeros(len(base))
    c1, c2 = np.asarray(p.colour[:3], np.float64), np.asarray(p.colour2[:3], np.float64)
    start = max(0.04, 1.0 - float(np.clip(p.coverage, 0.0, 1.0)))       # a hair of bare nail at the cuticle
    cover = a * _smooth(start, start + 0.05, u)
    tip = float(np.clip(p.tip, 0.02, 0.98))
    if p.style == "NATURAL":                # no polish: a pinker bed, a paler free edge
        bed = base * np.array([1.12, 1.02, 1.0])
        edge = np.array([0.78, 0.72, 0.66])
        e = _smooth(0.86, 0.93, u)[:, None]
        colour = bed * (1 - e) + edge * e
        out = base * (1 - 0.6 * a[:, None]) + colour * (0.6 * a[:, None])
        return out, a
    if p.style == "FRENCH":
        line = 1.0 - tip - 0.35 * tip * np.clip(x, -1, 1) ** 2               # the smile: deeper at the sides
        t = _smooth(line - 0.02, line + 0.02, u)[:, None]
        colour = c1 * (1 - t) + c2 * t
        cover_c = cover * (FRENCH_BASE + (1.0 - FRENCH_BASE) * t[:, 0])
        return base * (1 - cover_c[:, None]) + colour * cover_c[:, None], cover
    if p.style == "TWO_COLOUR":
        t = _smooth(1.0 - tip - 0.015, 1.0 - tip + 0.015, u)[:, None]
        colour = c1 * (1 - t) + c2 * t
    else:
        colour = np.broadcast_to(c1, base.shape)
    if p.style == "CHIPPED":                # bare patches, most at the free edge and the corners
        n = _noise(seed, u, x)
        limit = 0.6 + 0.5 * (1.0 - np.clip(u, 0, 1)) ** 1.5 - 0.15 * np.abs(np.clip(x, -1, 1)) ** 4
        cover = cover * _smooth(limit + 0.03, limit - 0.03, n)
    return base * (1 - cover[:, None]) + colour * cover[:, None], cover


# --------------------------------------------------------------------------- texels


def texels(uvs, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The texels whose centres lie in each triangle of a size x size image: (rows, columns, triangle, barycentric
    weights (n, 3)), rows from v = 0 up. `uvs`: (T, 3, 2), each triangle moved into the 0-1 tile it lies in (a
    MetaHuman body's lie in the second)."""
    uv = np.asarray(uvs, np.float64).reshape(-1, 3, 2)
    uv = (uv - np.floor(uv.mean(axis=1, keepdims=True))) * size - 0.5
    a, e1, e2 = uv[:, 0], uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    low = np.clip(np.ceil(uv.min(axis=1) - 1e-6), 0, size).astype(np.int64)
    high = np.clip(np.floor(uv.max(axis=1) + 1e-6), -1, size - 1).astype(np.int64)
    box = np.where((area != 0.0)[:, None], np.maximum(high - low + 1, 0), 0)
    count = box[:, 0] * box[:, 1]
    ends = np.cumsum(count)
    t = np.repeat(np.arange(len(uv)), count)
    k = np.arange(len(t)) - np.repeat(ends - count, count)
    x, y = low[t, 0] + k % np.maximum(box[t, 0], 1), low[t, 1] + k // np.maximum(box[t, 0], 1)
    dx, dy = x - a[t, 0], y - a[t, 1]
    b1 = (dx * e2[t, 1] - dy * e2[t, 0]) / area[t]
    b2 = (dy * e1[t, 0] - dx * e1[t, 1]) / area[t]
    b0 = 1.0 - b1 - b2
    held = np.minimum(np.minimum(b0, b1), b2) >= -1e-6
    # a texel on an edge two triangles share is kept once
    key = (y[held] * size + x[held])
    _, first = np.unique(key, return_index=True)
    sel = np.flatnonzero(held)[first]
    return y[sel], x[sel], t[sel], np.stack([b0[sel], b1[sel], b2[sel]], axis=1)


def vertex_normals(positions, triangles) -> np.ndarray:
    """(V, 3) area-weighted vertex normals of a triangle mesh (0 for a vertex on no triangle)."""
    p = np.asarray(positions, np.float64)
    t = np.asarray(triangles, np.int64)
    fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    n = np.zeros_like(p)
    for k in range(3):
        np.add.at(n, t[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _blend(values, tris, tri, bary) -> np.ndarray:
    """Per-vertex values (V, ...) blended at texels: `tris` (T, 3) vertex indices, `tri` and `bary` from texels()."""
    v = np.asarray(values)
    corners = v[tris[tri]]                  # (n, 3, ...)
    w = bary.reshape(bary.shape + (1,) * (corners.ndim - 2))
    return (corners * w).sum(axis=1)


# --------------------------------------------------------------------------- painting


@dataclass
class Body:
    """The body as the masks read it: its LOD 0 mesh at rest and its skeleton, in one space."""
    positions: np.ndarray           # (V, 3)
    normals: np.ndarray             # (V, 3)
    triangles: np.ndarray           # (T, 3) vertex indices
    uvs: np.ndarray                 # (T, 3, 2)
    weights: dict                   # joint name -> (V,) weights; at least the hands' and feet's joints
    joints: dict                    # joint name -> (3,) position
    up: tuple = (0.0, 0.0, 1.0)


@dataclass
class Settings:
    fingernails: bool = True
    toenails: bool = False
    nails: dict = field(default_factory=dict)       # digit key -> Paint; a digit not in it is left as it is
    palms: bool = False
    soles: bool = False
    tint: tuple = (0.75, 0.45, 0.40)                # linear RGB the palms and soles move towards
    strength: float = 0.3


def _part_weight(body: Body, joints) -> np.ndarray:
    w = np.zeros(len(body.positions))
    for n in joints:
        if n in body.weights:
            w += body.weights[n]
    return np.clip(w, 0.0, 1.0)


def _taken(uvs, part, size: int, box) -> np.ndarray:
    """Within `box` (rows r0:r1, columns c0:c1), the texels another triangle than the part's (`part`: their indices)
    covers: the padding past the part's islands must not reach into another island."""
    r0, r1, c0, c1 = box
    uv = np.asarray(uvs, np.float64)
    uv = (uv - np.floor(uv.mean(axis=1, keepdims=True))) * size - 0.5
    lo, hi = uv.min(axis=1), uv.max(axis=1)
    near = (hi[:, 0] >= c0 - 1) & (lo[:, 0] <= c1) & (hi[:, 1] >= r0 - 1) & (lo[:, 1] <= r1)
    near[part] = False
    out = np.zeros((r1 - r0, c1 - c0), bool)
    idx = np.flatnonzero(near)
    if len(idx):
        rows, cols, _, _ = texels(np.asarray(uvs)[idx], size)
        keep = (rows >= r0) & (rows < r1) & (cols >= c0) & (cols < c1)
        out[rows[keep] - r0, cols[keep] - c0] = True
    return out


def paint(base, body: Body, s: Settings) -> tuple[np.ndarray, np.ndarray, dict]:
    """The new base colour (a copy of `base`, (h, w, 3) linear), the polish cover (h, w) for the gloss, and what was
    painted: {"nails": painted digit keys, "missing": digits without vertices, "palms": texels, "soles": texels}."""
    rgb = np.array(base, np.float32, copy=True)
    h, w = rgb.shape[:2]
    if h != w:
        raise ValueError(f"the base colour texture isn't square ({w} x {h})")
    cover_img = np.zeros((h, w), np.float32)
    names = list(body.weights)
    tris = np.asarray(body.triangles, np.int64)
    stats = {"nails": [], "missing": [], "palms": 0, "soles": 0}
    rings = max(2, h // 1024)
    for side in SIDES:
        for kind in ("hand", "foot"):
            want_nails = s.fingernails if kind == "hand" else s.toenails
            want_tint = s.palms if kind == "hand" else s.soles
            if not (want_nails or want_tint):
                continue
            part = hand_joints(names, side) if kind == "hand" else foot_joints(names, side)
            pw = _part_weight(body, part)
            on = np.flatnonzero((pw[tris] > 0).any(axis=1))
            if not len(on):
                continue
            rows, cols, tri, bary = texels(body.uvs[on], h)
            if not len(rows):
                continue
            ptris = tris[on]
            P = _blend(body.positions, ptris, tri, bary)
            N = _blend(body.normals, ptris, tri, bary)
            N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
            old = rgb[rows, cols].astype(np.float64)
            new = old.copy()
            cover = np.zeros(len(rows))
            frames = {}
            for d in digits():
                if d.side != side or (d.kind in ("thumb", "finger")) != (kind == "hand"):
                    continue
                m = _part_weight(body, members(names, d.prefix, side))
                f = frame(d, body.joints, body.positions, body.normals, m, body.up)
                if f is None:
                    stats["missing"].append(d.key)
                    continue
                frames[d.key] = (f, m)
            if want_tint:
                if kind == "hand":
                    palm_dirs = [-f.dorsal for k, (f, _) in frames.items() if not k.startswith("thumb")]
                    palmar = _unit(np.sum(palm_dirs, axis=0)) if palm_dirs else None
                    t = np.zeros(len(rows))
                    if palmar is not None:
                        rest = _blend(pw, ptris, tri, bary)
                        digit_w = np.zeros(len(rows))
                        for f, m in frames.values():
                            dm = _blend(m, ptris, tri, bary)
                            digit_w += dm
                            t = np.maximum(t, dm * _smooth(*PALM_FADE, N @ -f.dorsal))
                        t = np.maximum(t, np.clip(rest - digit_w, 0, 1) * _smooth(*PALM_FADE, N @ palmar))
                else:
                    t = _blend(pw, ptris, tri, bary) * _smooth(*PALM_FADE, N @ -_unit(body.up))
                t = np.clip(t, 0.0, 1.0)
                if t.sum() > 0:
                    mean = (old * t[:, None]).sum(axis=0) / t.sum()
                    k = float(np.clip(s.strength, 0.0, 1.0)) * t[:, None]
                    new = np.clip(new + k * (np.asarray(s.tint[:3], np.float64) - mean), 0.0, None)
                    stats["palms" if kind == "hand" else "soles"] += int((t > 0.5).sum())
            if want_nails:
                for key, (f, m) in frames.items():
                    p = s.nails.get(key)
                    if p is None or p.skip:
                        continue
                    a, u, x = nail(f, P, N, _blend(m, ptris, tri, bary))
                    at = np.flatnonzero(a > 0)
                    if not len(at):
                        stats["missing"].append(key)
                        continue
                    new[at], c = polish(new[at], a[at], u[at], x[at], p, zlib.crc32(key.encode()))
                    cover[at] = np.maximum(cover[at], c)
                    stats["nails"].append(key)
            # the change, carried a few texels past the islands' edges (filtering and mipmaps read there)
            r0, r1 = max(0, rows.min() - rings), min(h, rows.max() + rings + 1)
            c0, c1 = max(0, cols.min() - rings), min(w, cols.max() + rings + 1)
            delta = np.zeros((r1 - r0, c1 - c0, 4), np.float32)
            drawn = np.zeros((r1 - r0, c1 - c0), bool)
            delta[rows - r0, cols - c0, :3] = new - old
            delta[rows - r0, cols - c0, 3] = cover
            drawn[rows - r0, cols - c0] = True
            delta = pad(delta, drawn, rings)
            outside = ~drawn & ~_taken(body.uvs, on, h, (r0, r1, c0, c1))
            crop = rgb[r0:r1, c0:c1]
            crop[outside] += delta[outside, :3]
            crop[rows - r0, cols - c0] = new
            cc = cover_img[r0:r1, c0:c1]
            cc[outside] = np.maximum(cc[outside], delta[outside, 3])
            cc[rows - r0, cols - c0] = np.maximum(cc[rows - r0, cols - c0], cover)
    np.clip(rgb, 0.0, None, out=rgb)
    return rgb, cover_img, stats


def png(pixels) -> bytes:
    """An 8-bit PNG file of (height, width) greyscale or (height, width, 3) RGB bytes, rows from the top down."""
    px = np.asarray(pixels, np.uint8)
    h, w = px.shape[:2]
    channels = 1 if px.ndim == 2 else px.shape[2]
    rows = np.zeros((h, w * channels + 1), np.uint8)           # each row starts with its filter: 0, none
    rows[:, 1:] = px.reshape(h, w * channels)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    head = struct.pack(">IIBBBBB", w, h, 8, 0 if channels == 1 else 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(rows.tobytes(), 6))
            + chunk(b"IEND", b""))

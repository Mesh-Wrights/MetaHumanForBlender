"""Nail Maker maths: a nail mesh on each nail bed of a MetaHuman body, shaped and as long as asked. No bpy: the body,
the rig and the new objects are read and made in blender/nail_maker.py.

Where the nail beds are: the body has no nail geometry (its nails are skin and texture), and a vertex list marked by
hand would fit one body only. So each bed is measured on the body itself, every time, from its skin weights and the
joints of its rig, at rest:

- A digit's tip segment is the skin weighted more than half to its last joint and the joints under it
  (`index_03_l`, with `index_03_half_l`, `index_03_in_l`...; `bigtoe_02_l` for a toe).
- Its frame: `along` from the last joint to the tip (the mean of the segment's farthest vertices, as the last joint
  points along the middle segment, not always along the tip), `dorsal` out of the back of the digit, `side` across it.
  A finger's back is the side away from its `_03_in` joint, which MetaHuman bodies place on the palm side of the last
  knuckle (opposite its `_dip` or `_pip` knuckle joint); a toe's back is up.
- The bed runs from the cuticle (a share of the way from the joint to the tip, NAIL_BED) along the back of the digit;
  the nail is as wide as a share of the digit there.

The nail's underside is the skin, a gap above it, found by dropping lines onto the tip segment along -dorsal over a
grid across the bed. Past the bed's end (where the skin turns down to the tip), the nail goes straight on along the
bed's own slope, arched down and curved across by Curve, to Length past the tip. The outline is the shape's (SHAPES),
the top is Thickness above the underside along its normal, thinner at the cuticle, and the rim joins the two. Any
point of the underside that would be closer to the skin than the gap is lifted to it. Where the next digit presses
against the tip (toes do), the whole nail is made narrower, a step at a time, until lines drawn sideways from its
middle at the heights of its edges meet that skin no nearer than the gap and Thickness.

All lengths given in millimetres are turned into the body's units by `mm` (units per millimetre).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
TOES = ("bigtoe", "indextoe", "middletoe", "ringtoe", "littletoe")
SIDES = ("l", "r")

# (cuticle, width) per kind: the cuticle's share of the way from the digit's last joint to its tip, and the nail's
# half width as a share of the digit's half width there
NAIL_BED = {"thumb": (0.60, 0.74), "finger": (0.62, 0.72), "bigtoe": (0.45, 0.75), "toe": (0.58, 0.68)}
SHAPES = (
    ("NATURAL", "Natural", "A soft oval free edge, as a natural nail grows"),
    ("ROUND", "Round", "A round free edge"),
    ("SQUARE", "Square", "Straight sides and a straight free edge, with small rounded corners"),
    ("ALMOND", "Almond", "Sides that narrow to a soft, rounded point"),
    ("STILETTO", "Stiletto", "Sides that narrow to a sharp point"),
    ("COFFIN", "Coffin", "Sides that narrow to a straight, narrower free edge (ballerina)"),
)
SHAPE_KEYS = tuple(k for k, _, _ in SHAPES)

ROWS, COLUMNS = 26, 13          # the grid of each nail: along it and across it
TIP_SHARE = 0.02                # the tip is the mean of the segment's vertices this far from the farthest...
TIP_STEPS = 6                   # ... along the line to it, found again this many times
BED_TURN = 25.0                 # the bed ends where the skin turns down by more than this many degrees...
BED_END = 0.92                  # ... and never past this share of the way to the tip
ARCH_DEGREES = 30.0             # how far a free edge turns down at its end with Curve 1
CROSS = 1.0                     # how much more the free edge curves across at its end with Curve 1
CUTICLE_THIN = 0.35             # the nail's thickness at the cuticle, as a share of Thickness
SMOOTH = 2                      # times the underside's heights are evened out with their neighbours
NEAR = 2.5                      # the skin around a tip, as far as this many times its length, can be in a nail's way
NARROWEST = 0.35                # the next digit can make a nail this much of its width at the least...
ROOM_ROUNDS = 10                # ... measured again up to this many times as the nail narrows...
STEP = 0.88                     # ... by this much at most each time


@dataclass
class Digit:
    key: str                # "index_l", "bigtoe_r"
    kind: str               # a NAIL_BED key
    side: str
    last: str               # the joint the nail is weighted to and its frame starts from
    before: str             # its parent joint
    palm_side: str          # the joint on the palm side of `last` (fingers), "" for a toe

    @property
    def is_finger(self) -> bool:
        return self.kind in ("thumb", "finger")


def digits(fingers: bool = True, toes: bool = True) -> list[Digit]:
    """The digits asked for: fingers of the left hand, of the right, then the toes of the left foot, of the right."""
    out = []
    if fingers:
        for side in SIDES:
            for f in FINGERS:
                out.append(Digit(f"{f}_{side}", "thumb" if f == "thumb" else "finger", side, f"{f}_03_{side}",
                                 f"{f}_02_{side}", f"{f}_03_in_{side}"))
    if toes:
        for side in SIDES:
            for t in TOES:
                out.append(Digit(f"{t}_{side}", "bigtoe" if t == "bigtoe" else "toe", side, f"{t}_02_{side}",
                                 f"{t}_01_{side}", ""))
    return out


def needed(names, fingers: bool = True, toes: bool = True) -> list[str]:
    """The joints the nail beds are found from that `names` (a skeleton's) lacks: a refusal names them."""
    have = set(names)
    want = []
    for d in digits(fingers, toes):
        want += [n for n in (d.last, d.before, d.palm_side) if n]
    return [n for n in want if n not in have]


def under(parents, root: int) -> np.ndarray:
    """(J bools) a joint and every joint below it. `parents`: each joint's parent index (a root its own)."""
    parents = [int(p) for p in parents]
    out = np.zeros(len(parents), bool)
    out[root] = True
    changed = True
    while changed:                          # parents may come after their children
        changed = False
        for j, p in enumerate(parents):
            if not out[j] and p != j and out[p]:
                out[j] = changed = True
    return out


def _unit(v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v * 0.0


def _smooth(x) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@dataclass
class Settings:
    shape: str = "NATURAL"
    length_mm: float = 2.0      # past the tip of the digit
    thickness_mm: float = 0.6
    curve: float = 0.3          # 0: the free edge goes straight on; 1: it arches down and curves across the most
    gap_mm: float = 0.1         # between the skin and the nail's underside


@dataclass
class Bed:
    digit: Digit
    origin: np.ndarray          # the last joint
    along: np.ndarray
    dorsal: np.ndarray
    side: np.ndarray
    length: float               # from the joint to the tip, along
    cuticle: float              # where the nail starts, along (a distance from the joint)
    half_width: float           # the nail's, across


def bed(digit: Digit, joints: dict, positions, member, up=(0.0, 0.0, 1.0)) -> Bed | None:
    """The digit's nail bed, measured on the vertices weighted more than half to its tip segment (`member`: (V,) each
    vertex's weight on the last joint and the joints under it). None when the skeleton lacks one of its joints, the
    segment has no such vertex, or the joints lie on top of each other."""
    if any(n and n not in joints for n in (digit.last, digit.before, digit.palm_side)):
        return None
    o = np.asarray(joints[digit.last], np.float64)
    a = _unit(o - np.asarray(joints[digit.before], np.float64))
    own = np.asarray(member, np.float64) > 0.5
    if not own.any() or not np.any(a):
        return None
    rel = np.asarray(positions, np.float64)[own] - o
    t = rel @ a
    if t.max() <= 0:
        return None
    for _ in range(TIP_STEPS):              # from the joint to the tip: the tip is where along says it is
        t = rel @ a
        a = _unit(rel[t >= t.max() - TIP_SHARE * (t.max() - t.min())].mean(0))
    if digit.palm_side:
        d = o - np.asarray(joints[digit.palm_side], np.float64)
    else:
        d = np.asarray(up, np.float64)
    d = _unit(d - a * float(d @ a))
    if not np.any(a) or not np.any(d):
        return None
    s = np.cross(a, d)
    t = rel @ a
    length = float(t.max())
    cuticle_share, width_share = NAIL_BED[digit.kind]
    band = (t > cuticle_share * length) & (t < 0.9 * length) & (rel @ d > 0.0)
    if band.sum() < 3:
        return None
    half = width_share * float(np.percentile(np.abs(rel[band] @ s), 95))
    if half <= 0:
        return None
    return Bed(digit, o, a, d, s, length, cuticle_share * length, half)


# --------------------------------------------------------------------------- the skin under the nail


def drop(points, direction, corners) -> np.ndarray:
    """(N,) how far each point goes along `direction` (a unit vector) before it meets the first triangle of
    `corners` (T, 3, 3); inf where it meets none. Points that start under a triangle don't meet it."""
    p = np.asarray(points, np.float64)
    c = np.asarray(corners, np.float64)
    dirn = np.asarray(direction, np.float64)
    out = np.full(len(p), np.inf)
    if not len(c) or not len(p):
        return out
    e1, e2 = c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
    h = np.cross(dirn, e2)                                  # (T, 3)
    det = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(det) > 1e-18 * np.maximum(np.einsum("ij,ij->i", e1, e1) * np.einsum("ij,ij->i", e2, e2), 1e-300)
    e1, e2, h, det, c0 = e1[ok], e2[ok], h[ok], det[ok], c[ok, 0]
    inv = 1.0 / det
    for start in range(0, len(p), 256):                     # a block of points against every triangle
        q = p[start:start + 256, None, :] - c0[None]        # (n, T, 3)
        u = np.einsum("ntk,tk->nt", q, h) * inv
        qv = np.cross(q, e1[None])
        v = np.einsum("k,ntk->nt", dirn, qv) * inv
        dist = np.einsum("ntk,tk->nt", qv, e2) * inv
        hit = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1.0 + 1e-9) & (dist >= 0.0)
        dist = np.where(hit, dist, np.inf)
        out[start:start + 256] = dist.min(axis=1) if dist.shape[1] else np.inf
    return out


class Skin:
    """The skin of a digit's tip segment as the nail's underside reads it: heights over the bed's frame."""

    def __init__(self, b: Bed, positions, triangles, member):
        p = np.asarray(positions, np.float64)
        tris = np.asarray(triangles, np.int64)
        m = np.asarray(member, np.float64)
        keep = (m[tris] > 0.2).any(axis=1)
        self.bed = b
        self.corners = p[tris[keep]]
        rel = self.corners.reshape(-1, 3) - b.origin
        self.top = float((rel @ b.dorsal).max()) + 1.0 if len(rel) else 1.0     # above all of it
        # the rest of the skin around the tip: the next finger or toe, which the nail must keep out of
        middle = p[tris[~keep]].mean(axis=1)
        self.others = p[tris[~keep][np.linalg.norm(middle - b.origin, axis=1) < NEAR * b.length]]

    def height(self, t, s) -> np.ndarray:
        """(N,) the skin's height along dorsal at each (t along, s across), from the joint; nan where there is none."""
        b = self.bed
        t, s = np.asarray(t, np.float64).ravel(), np.asarray(s, np.float64).ravel()
        start = b.origin + t[:, None] * b.along + s[:, None] * b.side + self.top * b.dorsal
        dist = drop(start, -b.dorsal, self.corners)
        return np.where(np.isfinite(dist), self.top - dist, np.nan)

    def room(self, t, heights) -> np.ndarray:
        """(N,) how far across the bed there is from its middle line, at each distance `t` along it, before the rest
        of the skin (the next digit), at the heights given (N, H) on either side; inf where there is nothing."""
        b = self.bed
        t = np.asarray(t, np.float64).ravel()
        h = np.asarray(heights, np.float64).reshape(len(t), -1)
        start = (b.origin + t[:, None, None] * b.along + h[..., None] * b.dorsal).reshape(-1, 3)
        out = np.full(len(start), np.inf)
        for way in (b.side, -b.side):
            out = np.minimum(out, drop(start, way, self.others))
        return out.reshape(len(t), -1).min(axis=1)


# --------------------------------------------------------------------------- the outline


def outline(shape: str, t, start: float, end: float, bed_end: float, half: float) -> np.ndarray:
    """(N,) the nail's half width at each distance `t` along it: it starts at `start` (the cuticle), its free edge
    begins at `bed_end` and it ends at `end`. `half`: its half width over the bed."""
    t = np.asarray(t, np.float64)
    total = max(end - start, 1e-12)
    free = max(end - bed_end, 0.0)
    w = np.full(t.shape, half)
    # the cuticle end: rounded, from 0.55 of the width
    rise = min(0.45 * half, 0.3 * total)
    x = np.clip((t - start) / max(rise, 1e-12), 0.0, 1.0)
    w *= 0.55 + 0.45 * (1.0 - (1.0 - x) ** 2.5) ** (1.0 / 2.5)

    def cap(length, power, least):
        length = min(length, 0.7 * total)
        y = np.clip((t - (end - length)) / max(length, 1e-12), 0.0, 1.0)
        return np.maximum((1.0 - y ** power) ** (1.0 / power), least)

    if shape == "SQUARE":
        r = 0.15 * half
        y = np.clip((t - (end - r)) / r, 0.0, 1.0)
        w *= 1.0 - (r / half) * (1.0 - np.sqrt(1.0 - y * y))
    elif shape == "ROUND":
        w *= cap(half, 2.0, 0.1)
    elif shape == "ALMOND":
        w *= cap(max(1.3 * half, 0.85 * free), 1.7, 0.16)
    elif shape == "STILETTO":
        w *= cap(max(1.6 * half, free), 1.25, 0.03)
    elif shape == "COFFIN":
        length = min(max(1.2 * half, 0.85 * free), 0.7 * total)
        y = np.clip((t - (end - length)) / max(length, 1e-12), 0.0, 1.0)
        w *= 1.0 - 0.42 * y
        r = 0.12 * half
        y = np.clip((t - (end - r)) / r, 0.0, 1.0)
        w -= r * (1.0 - np.sqrt(1.0 - y * y))
    else:                                   # NATURAL: a soft oval
        w *= cap(0.75 * half, 2.2, 0.1)
    return np.maximum(w, 0.0)


# --------------------------------------------------------------------------- the nail


@dataclass
class Nail:
    digit: Digit
    points: np.ndarray          # (V, 3)
    faces: np.ndarray           # (F, 4) quads, their corners counter-clockwise seen from outside
    uvs: np.ndarray             # (F, 4, 2) each corner's UV


def _spacing(n: int) -> np.ndarray:
    """n values from 0 to 1, closer together at both ends."""
    return 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n))


def _even(h) -> np.ndarray:
    """The grid of heights (R, C) evened out with its neighbours, SMOOTH times."""
    h = h.copy()
    for _ in range(SMOOTH):
        p = np.pad(h, 1, mode="edge")
        h = 0.5 * h + 0.125 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
    return h


def bed_end(skin: Skin, b: Bed) -> float:
    """Where the free edge starts: the first place the skin along the middle of the bed turns down by more than
    BED_TURN degrees from its slope after the cuticle, at most BED_END of the way to the tip."""
    t = np.linspace(b.cuticle, BED_END * b.length, 24)
    h = skin.height(t, np.zeros_like(t))
    ok = np.isfinite(h)
    if ok.sum() < 4:
        return BED_END * b.length
    t, h = t[ok], h[ok]
    slope = np.degrees(np.arctan(np.gradient(h, t)))
    first = float(np.median(slope[: max(3, len(slope) // 4)]))
    down = np.flatnonzero(slope < first - BED_TURN)
    return float(t[down[0]]) if len(down) else float(t[-1])


def make(b: Bed, skin: Skin, s: Settings, mm: float) -> Nail:
    """The nail on a bed: its underside on the skin, a gap above it, its top Thickness above. `mm`: the body's units
    per millimetre."""
    gap, thick = max(s.gap_mm, 0.0) * mm, max(s.thickness_mm, 0.01) * mm
    start = b.cuticle
    t_bed = max(bed_end(skin, b), start + 0.3 * (b.length - start))
    end = max(b.length + max(s.length_mm, 0.0) * mm, t_bed + 0.2 * mm)
    u = _spacing(ROWS)
    t = start + u * (end - start)
    x = np.linspace(-1.0, 1.0, COLUMNS)
    centre = COLUMNS // 2
    rows = np.repeat(t, COLUMNS).reshape(ROWS, COLUMNS)

    def underside(width):
        """(across (R, C), the skin's heights there, the underside's heights, the last row on the bed)."""
        across = width[:, None] * x[None, :]
        # the skin's height: over the bed, the underside's; past it, to keep the free edge above it
        skin_h = skin.height(rows, across).reshape(ROWS, COLUMNS)
        on_bed = rows <= t_bed
        h = skin_h + gap
        have = np.isfinite(h) & on_bed
        if have.sum() >= 6:                 # where a line misses the skin over the bed: a fit of what it found
            tt, ss = rows[have] / b.length, across[have] / b.length
            a = np.stack([np.ones_like(tt), tt, ss, tt * tt, tt * ss, ss * ss], 1)
            coef = np.linalg.lstsq(a, h[have], rcond=None)[0]
            tt, ss = rows / b.length, across / b.length
            fit = np.stack([np.ones_like(tt), tt, ss, tt * tt, tt * ss, ss * ss], -1) @ coef
        else:
            fit = np.zeros_like(h) + (np.nanmax(h) if np.isfinite(h).any() else 0.0)
        h = np.where(have, h, fit)
        last = int(np.flatnonzero(t <= t_bed)[-1]) if np.any(t <= t_bed) else 0
        h[:last + 1] = _even(h[:last + 1])

        # past the bed: straight on along the bed's slope at its end, arched down and curved across by Curve
        back = max(0, last - 3)
        run = max(t[last] - t[back], 1e-12)
        slope = (h[last, centre] - h[back, centre]) / run
        free = t > t[last]
        if free.any():
            e = (t[free] - t[last])[:, None]
            length = max(end - t[last], 1e-12)
            turn = np.radians(ARCH_DEGREES) * float(np.clip(s.curve, 0.0, 1.0))
            drop_by = e * e * np.tan(turn) / (2.0 * length)
            profile = h[last] - h[last, centre]                     # (C,) the bed's curve across, at its end
            # the bed end's curve across, at the same share of the width: less where the outline narrows
            scale = np.divide(width[free], width[last], out=np.ones(free.sum()), where=width[last] > 0)[:, None]
            grow = 1.0 + CROSS * float(np.clip(s.curve, 0.0, 1.0)) * e / length
            h[free] = h[last, centre] + slope * e - drop_by + profile[None] * grow * np.minimum(scale, 1.0) ** 2
            h[last:] = np.vstack([h[last:last + 1], _even(h[last:])[1:]])     # the free edge evened out too
        floor = skin_h + gap
        low = np.isfinite(floor) & (h < floor - 1e-9)
        h = np.where(low, floor, h)
        return across, skin_h, h, last

    shaped = outline(s.shape, t, start, end, t_bed, b.half_width)
    width, scale = shaped, 1.0
    across, skin_h, h, last = underside(width)
    for _ in range(ROOM_ROUNDS):            # no wider than the room beside it: toes press against each other
        heights = np.stack([h[:, 0], h[:, -1], h[:, centre], h[:, 0] + thick, h[:, -1] + thick, h[:, centre] + thick],
                           axis=1)
        room = skin.room(t, heights) - (gap + thick)
        tight = width > 0
        need = float(np.min(room[tight] / width[tight])) if tight.any() else 1.0
        if need >= 1.0 - 1e-6 or scale <= NARROWEST:
            break
        scale = max(scale * max(need, STEP), NARROWEST)    # the whole nail narrower, its outline kept; a narrower
        width = shaped * scale                              # nail's edges sit higher, so a step at a time
        across, skin_h, h, last = underside(width)

    under_pts = (b.origin + rows[..., None] * b.along + across[..., None] * b.side + h[..., None] * b.dorsal)
    # the underside's normal, from its slopes along and across (none across where the outline is a point)
    dt = np.gradient(rows, axis=0)
    slope_t = np.gradient(h, axis=0) / np.where(np.abs(dt) > 1e-12, dt, 1.0)
    ds = np.gradient(across, axis=1)
    wide = np.abs(ds) > 1e-6 * b.length
    slope_s = np.where(wide, np.gradient(h, axis=1) / np.where(wide, ds, 1.0), 0.0)
    slope_s = np.clip(slope_s, -3.0, 3.0) * np.clip(width / (0.3 * b.half_width), 0.0, 1.0)[:, None]
    n = b.dorsal - slope_t[..., None] * b.along - slope_s[..., None] * b.side
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    grow_in = np.clip((t - start) / max(0.3 * (t_bed - start), 1e-12), 0.0, 1.0)
    depth = thick * (CUTICLE_THIN + (1.0 - CUTICLE_THIN) * _smooth(grow_in))
    top_pts = under_pts + n * depth[:, None, None]
    points, faces, uvs = _solid(top_pts, under_pts, u, x)
    return Nail(b.digit, points, faces, uvs)


def _solid(top, bottom, u, x) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(points, quads, UVs) of a closed nail from its top and underside grids (R, C, 3), rows from the cuticle.
    UVs: the top fills the left half of the square (the cuticle at the bottom, the tip at the top), the underside the
    right half, mirrored, so that both read the same from outside; the rim a strip along the bottom."""
    r, c = top.shape[:2]
    points = np.concatenate([top.reshape(-1, 3), bottom.reshape(-1, 3)])
    base = r * c
    idx = np.arange(base).reshape(r, c)
    a, b_, cc, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    top_q = np.stack([a, b_, cc, d], -1).reshape(-1, 4)            # up the rows, across the columns: outwards
    under_q = top_q[:, ::-1] + base

    def grid_uv(left):
        uu = (x + 1.0) / 2.0
        if left:
            ucol = 0.01 + 0.48 * uu
        else:
            ucol = 0.99 - 0.48 * uu
        vrow = 0.11 + 0.88 * u
        g = np.stack(np.broadcast_arrays(ucol[None, :], vrow[:, None]), -1)          # (R, C, 2)
        return np.stack([g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]], 2).reshape(-1, 4, 2)

    ring = np.concatenate([idx[0, :], idx[1:, -1], idx[-1, -2::-1], idx[-2:0:-1, 0]])          # around the edge
    nxt = np.roll(ring, -1)
    rim_q = np.stack([nxt, ring, ring + base, nxt + base], -1)
    edge = np.linalg.norm(points[nxt] - points[ring], axis=1)
    along = np.concatenate([[0.0], np.cumsum(edge)]) / max(edge.sum(), 1e-30)
    ru = 0.01 + 0.98 * along
    rim_uv = np.stack([np.stack([ru[1:], np.full(len(ring), 0.09)], -1),
                       np.stack([ru[:-1], np.full(len(ring), 0.09)], -1),
                       np.stack([ru[:-1], np.full(len(ring), 0.01)], -1),
                       np.stack([ru[1:], np.full(len(ring), 0.01)], -1)], 1)
    faces = np.concatenate([top_q, under_q, rim_q])
    uvs = np.concatenate([grid_uv(True), grid_uv(False)[:, ::-1], rim_uv])
    return points, faces, uvs


def make_all(chosen, joints: dict, positions, triangles, weights: dict, parents: dict, s: Settings, mm: float,
             up=(0.0, 0.0, 1.0)) -> tuple[list[Nail], list[str]]:
    """The nails of the digits `chosen` (Digits), and the keys of those whose bed wasn't found. `weights`: joint name
    -> (V,) weights of the body's vertices; `parents`: joint name -> its parent's name (a root its own)."""
    names = list(parents)
    index = {n: i for i, n in enumerate(names)}
    parent_idx = [index.get(parents[n], i) for i, n in enumerate(names)]
    nails, missing = [], []
    for d in chosen:
        if d.last not in index:
            missing.append(d.key)
            continue
        member = np.zeros(len(positions))
        for j in np.flatnonzero(under(parent_idx, index[d.last])):
            w = weights.get(names[j])
            if w is not None:
                member += w
        b = bed(d, joints, positions, member, up)
        if b is None:
            missing.append(d.key)
            continue
        nails.append(make(b, Skin(b, positions, triangles, member), s, mm))
    return nails, missing

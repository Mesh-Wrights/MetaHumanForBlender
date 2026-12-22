"""Eyelash Maker maths: strand lashes along the edges of the lids, from the inner corner of each eye to the outer one.

Every MetaHuman head has the same lid edges: the edge loops the wrap follows (core.wrap: the upper and lower edge of
each eye, found by their UVs). The lashes grow from points along them, where the head's own lash mesh has its roots.
Each lash starts out away from the eyeball's centre, tilted away from the eye's opening, fans out toward the corners
(Spread) and bends away from the eye (Curl). Along the edge, a curve gives the lashes' length, curl and density: a
share of their full value at the inner end (Inner), all of it at the peak, a share at the outer corner (Outer).

The roots carry their place on the head as UVs, so the lashes can be attached to it: they then move with the lids
when the eyes blink. No bpy: groom/eyelash.py reads the head and makes the Curves object.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

# Along each edge, from the inner corner (0) to the outer one (1): where the lashes start and end. A MetaHuman's own
# lash mesh starts a fifth of the way along, next to the tear duct.
START, END = 0.12, 0.98
SIDES = ("l", "r")                      # the character's left and right eye, as core.wrap names them
LIDS = ("up", "low")
MAX_FAN = 35.0                          # degrees the outermost lashes lean toward the corner at Spread 1
TIP_SHARE = 0.25                        # a lash's width at its tip, as a share of its width at the root


@dataclass
class LidLashes:
    """The lashes of one lid (upper or lower, both eyes alike). Lengths in millimetres, angles in degrees."""
    count: int = 100                    # per eye
    length: float = 9.0                 # at the peak of the curve
    curl: float = 45.0                  # how far a lash turns from root to tip, at the peak
    lift: float = 0.0                   # tilt away from the eye's opening at the root, on top of pointing away from
                                        # the eyeball's centre (negative: toward the opening)


@dataclass
class Settings:
    upper: LidLashes = field(default_factory=LidLashes)
    lower: LidLashes = field(default_factory=lambda: LidLashes(50, 5.5, 25.0, 0.0))
    spread: float = 0.4                 # 0: every lash straight out; 1: the corners' lean toward them by MAX_FAN
    inner: float = 0.45                 # length, curl and density at the inner end, as a share of the peak's
    outer: float = 0.8                  # the same at the outer corner
    peak: float = 0.7                   # where along the edge the lashes are longest, densest and most curled
    random: float = 0.3                 # 0: every lash as the curve says; 1: lengths, angles and spacing vary most
    seed: int = 0
    width: float = 0.08                 # millimetres across at the root
    points: int = 8                     # per lash


# The styles of the panel: what each sets. The rest stays as the user set it.
STYLES = {
    "NATURAL": Settings(upper=LidLashes(110, 9.0, 45.0, -20.0), lower=LidLashes(55, 5.5, 25.0, -25.0),
                        spread=0.4, inner=0.45, outer=0.8, peak=0.7, random=0.3),
    "LONG": Settings(upper=LidLashes(140, 12.0, 60.0, -15.0), lower=LidLashes(65, 6.5, 30.0, -25.0),
                     spread=0.5, inner=0.4, outer=0.95, peak=0.8, random=0.25),
    "SPARSE_LOWER": Settings(upper=LidLashes(110, 9.0, 45.0, -20.0), lower=LidLashes(18, 4.0, 20.0, -25.0),
                             spread=0.4, inner=0.45, outer=0.8, peak=0.7, random=0.35),
}


@dataclass
class Lid:
    """One edge to grow lashes from, in the head's own space. `points` and `uvs`: its vertices from the inner corner
    to the outer one, and their places on the head's UVs."""
    side: str                           # "l" or "r"
    lid: str                            # "up" or "low"
    points: np.ndarray                  # (K, 3)
    uvs: np.ndarray                     # (K, 2)
    eye_centre: np.ndarray              # (3,)
    eye_radius: float
    opening: np.ndarray                 # (3,) the middle of the eye's opening: lashes tilt and curl away from it


@dataclass
class Lashes:
    """Strands as Blender's Curves hold them: `sizes` points per strand, then all their points one strand after the
    other, a radius per point (half the width), and the root's UV on the head per strand."""
    sizes: np.ndarray                   # (N,)
    points: np.ndarray                  # (sum(sizes), 3)
    radius: np.ndarray                  # (sum(sizes),)
    uvs: np.ndarray                     # (N, 2)
    lid: np.ndarray                     # (N,) index into the lids they grew from

    @property
    def count(self) -> int:
        return len(self.sizes)


def lids_from_head(head, points: np.ndarray, eyes: dict) -> list[Lid]:
    """The four lid edges of a MetaHuman head: `head` is a core.wrap.Head, `points` its vertices (in the space the
    lashes are made in) and `eyes` {"l": (centre, radius), "r": ...} its eyeballs there. Raises KeyError for an eye
    missing from `eyes`."""
    out = []
    for side in SIDES:
        loop = points[head.loops[f"lid_{side}"]]
        centre, radius = eyes[side]
        for lid in LIDS:
            chain = head.lines[f"lid_{lid}_{side}"]
            out.append(Lid(side, lid, np.asarray(points[chain], np.float64), np.asarray(head.uv[chain], np.float64),
                           np.asarray(centre, np.float64), float(radius), loop.mean(0)))
    return out


def eyeball(points: np.ndarray) -> tuple[np.ndarray, float]:
    """(centre, radius) of an eyeball mesh's points, as core.wrap takes them: the middle of its bounds, and the mean
    distance from there."""
    p = np.asarray(points, np.float64)
    centre = (p.min(0) + p.max(0)) / 2
    return centre, float(np.linalg.norm(p - centre, axis=1).mean())


def which_eye(lid_points: np.ndarray, eyes: list[tuple[np.ndarray, float]]) -> int:
    """The index in `eyes` of the eyeball nearest the middle of a lid's edge."""
    middle = np.asarray(lid_points, np.float64).mean(0)
    return int(np.argmin([np.linalg.norm(middle - c) for c, _r in eyes]))


# --------------------------------------------------------------------------- along the edge


def profile(t, inner: float, outer: float, peak: float) -> np.ndarray:
    """The curve from the inner end (t = 0) to the outer corner (t = 1): `inner` there, rising smoothly to 1 at `peak`,
    then easing to `outer`."""
    t = np.clip(np.asarray(t, np.float64), 0.0, 1.0)
    peak = float(np.clip(peak, 1e-3, 1.0 - 1e-3))

    def ease(x):
        x = np.clip(x, 0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)
    return np.where(t <= peak, inner + (1.0 - inner) * ease(t / peak),
                    1.0 + (outer - 1.0) * ease((t - peak) / (1.0 - peak)))


def spacing(count: int, s: Settings, rng: np.random.Generator) -> np.ndarray:
    """(count,) where the lashes of a lid grow, as shares of its edge from the inner corner, closer together where
    the curve is high. With Random, each moves by up to half the gap to its neighbours."""
    if count <= 0:
        return np.zeros(0)
    grid = np.linspace(0.0, 1.0, 513)
    density = np.maximum(profile(grid, s.inner, s.outer, s.peak), 0.02)
    cdf = np.concatenate([[0.0], np.cumsum((density[1:] + density[:-1]) / 2)])
    cdf /= cdf[-1]
    jitter = (rng.random(count) - 0.5) * min(max(s.random, 0.0), 1.0)
    u = np.clip((np.arange(count) + 0.5 + jitter) / count, 0.0, 1.0)
    return START + (END - START) * np.interp(u, cdf, grid)


def _along(points: np.ndarray) -> np.ndarray:
    t = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    return t / t[-1] if t[-1] > 0 else np.linspace(0.0, 1.0, len(points))


def on_edge(lid: Lid, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(points, UVs, unit tangents toward the outer corner) at shares `t` of the edge's length: on its edges, so on
    the head's surface."""
    a = _along(lid.points)
    p = np.stack([np.interp(t, a, lid.points[:, k]) for k in range(3)], axis=1)
    uv = np.stack([np.interp(t, a, lid.uvs[:, k]) for k in range(2)], axis=1)
    seg = np.clip(np.searchsorted(a, t, side="right") - 1, 0, len(a) - 2)
    lo, hi = np.maximum(seg - 1, 0), np.minimum(seg + 2, len(a) - 1)    # the chord over the neighbouring segments
    tan = lid.points[hi] - lid.points[lo]
    return p, uv, _unit(tan)


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-300)


# --------------------------------------------------------------------------- growing


def grow_lid(lid: Lid, lashes: LidLashes, s: Settings, unit: float, rng: np.random.Generator):
    """(points (N, P, 3), radius (N, P), UVs (N, 2)) of one lid's lashes. `unit`: the head's units per millimetre."""
    t = spacing(int(lashes.count), s, rng)
    n, k = len(t), max(int(s.points), 2)
    if not n:
        return np.zeros((0, k, 3)), np.zeros((0, k)), np.zeros((0, 2))
    root, uv, tan = on_edge(lid, t)
    shape = profile(t, s.inner, s.outer, s.peak)
    wild = min(max(s.random, 0.0), 1.0)
    out = _unit(root - lid.eye_centre)                                   # away from the eyeball
    tan = _unit(tan - (tan * out).sum(1, keepdims=True) * out)
    away = np.cross(out, tan)                                            # away from the opening, along the lid
    away *= np.sign((away * (root - lid.opening)).sum(1, keepdims=True) + 1e-300)
    lift = np.radians(lashes.lift + wild * 8.0 * rng.standard_normal(n))[:, None]
    fan = np.radians(s.spread * MAX_FAN * (2.0 * (t - START) / (END - START) - 1.0)
                     + wild * 6.0 * rng.standard_normal(n))[:, None]
    d = np.cos(lift) * out + np.sin(lift) * away
    d = _unit(np.cos(fan) * d + np.sin(fan) * tan)
    bend = _unit(away - (away * d).sum(1, keepdims=True) * d)          # the way a lash curls: away from the eye
    length = lashes.length * unit * shape * np.clip(1.0 + wild * 0.18 * rng.standard_normal(n), 0.5, 1.5)
    curl = np.radians(lashes.curl * (0.6 + 0.4 * shape) * np.clip(1.0 + wild * 0.2 * rng.standard_normal(n), 0.4, 1.6))
    step = (length / (k - 1))[:, None]
    pts = np.empty((n, k, 3))
    pts[:, 0] = root
    for j in range(1, k):                               # the first step goes along d, the last turned by the curl
        a = (curl * ((j - 1) / (k - 2) if k > 2 else 0.0))[:, None]
        pts[:, j] = pts[:, j - 1] + step * (np.cos(a) * d + np.sin(a) * bend)
    x = np.linspace(0.0, 1.0, k)
    radius = np.outer(np.full(n, s.width * unit / 2), 1.0 - (1.0 - TIP_SHARE) * x * x)
    return pts, radius, uv


def make(lids: list[Lid], s: Settings, unit: float) -> Lashes:
    """The lashes of every lid in `lids`: the upper ones by s.upper, the lower ones by s.lower. The same settings and
    seed always give the same lashes. `unit`: the head's units per millimetre."""
    rng = np.random.default_rng(int(s.seed))
    pts, rad, uvs, which = [], [], [], []
    for i, lid in enumerate(lids):
        p, r, uv = grow_lid(lid, s.upper if lid.lid == "up" else s.lower, s, unit, rng)
        pts.append(p.reshape(-1, 3))
        rad.append(r.ravel())
        uvs.append(uv)
        which.append(np.full(len(p), i))
    k = max(int(s.points), 2)
    count = sum(len(u) for u in uvs)
    return Lashes(np.full(count, k, np.int32), np.concatenate(pts) if pts else np.zeros((0, 3)),
                  np.concatenate(rad) if rad else np.zeros(0), np.concatenate(uvs) if uvs else np.zeros((0, 2)),
                  np.concatenate(which).astype(np.int32) if which else np.zeros(0, np.int32))


def clearance(lashes: Lashes, lids: list[Lid], points: np.ndarray | None = None) -> np.ndarray:
    """(N,) how far each lash stays outside its eyeball at its closest point, in the head's units: negative when it
    goes into the eye. `points`: the lashes' points somewhere else than where they were made (posed: the eyes
    closed), as many as lashes.points."""
    p = lashes.points if points is None else np.asarray(points, np.float64)
    if not lashes.count:
        return np.zeros(0)
    k = int(lashes.sizes[0])
    centre = np.stack([lids[i].eye_centre for i in lashes.lid])
    radius = np.array([lids[i].eye_radius for i in lashes.lid])
    gap = np.linalg.norm(p.reshape(-1, k, 3) - centre[:, None], axis=2).min(1) - radius
    return gap


def with_style(s: Settings, style: str) -> Settings:
    """`s` with what the style sets taken from it."""
    st = STYLES[style]
    return replace(s, upper=replace(st.upper), lower=replace(st.lower), spread=st.spread, inner=st.inner,
                   outer=st.outer, peak=st.peak, random=st.random)

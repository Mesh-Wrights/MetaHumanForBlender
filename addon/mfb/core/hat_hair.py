"""Hat Hair maths: press a groom's strands down under a hat, hood or helmet. No bpy: the surface queries (the scalp's
nearest point, rays to the hat) are made in groom/hat_hair.py.

Everything is measured from the scalp, the mesh the hair grows from:
1. A hair point's place (`measure`): its nearest scalp point q, the scalp's smooth normal n there (`Scalp`), its
   height h along n, and the rest (lateral).
2. The room under the hat there: a ray goes out from q along n; where it meets the hat, the room is how far. A ray
   that meets nothing (past the brim, at the face, under an open back) gives no room: the point is not under the
   hat. The first thing met from the scalp is the hat's inner side, whether the hat is a single sheet or has a
   thickness, and whichever way its faces point, so no inside or outside of the hat itself is needed. That is how the
   inside of an open hat is told from the outside at the brim: a point is under the hat when the skin under it is,
   not by which side of the hat it is on. Hoods and helmets are the same: the ears, cheeks and neck they cover get
   room like the top of the head.
3. Pressing (`press`): under the hat, the height goes through one smooth, rising function of the height that keeps
   it where it is up to KNEE of the room (less the gap), then bends it ever closer to the room less the gap, never
   reaching it. The lateral part stays. Hair keeps its layers: at one scalp point, a strand that was above another
   stays above it, so strands that didn't cross don't cross (within the reach of the scalp's normals, which is the
   head's own curvature).
4. The rest of each strand (`fade`): a point not under the hat takes the move of the nearest point of its own strand
   that is, faded to nothing over the bend length along the strand. Below the brim, the hair bends in under it and
   then falls as it did. Roots never move.
5. Length (`slide`): pressed hair is shorter. Each strand slides along its pressed shape until every point is at
   its own length from the root again, as hair under a real hat slides out under the brim: the length the hat took
   comes back past the tip, and more of the strand hangs below the brim. The Shorten setting lets a strand keep up
   to that share of the length off instead. A strand whose tip stays under the hat has nowhere to put the length and
   comes out shorter; the result says how much shorter. Then the points under the hat are put back under it
   (`clamp`), so the hat always wins over the length.
6. The scalp: no point ends lower above the scalp than SCALP_MM, or than it was if it was lower (hair already under
   the skin is left as low as it was). Where the hat itself touches or goes into the scalp, the hair can't be under
   both: the scalp wins, and the result counts the points left through the hat.
7. Hidden strands (`Result.hidden`): every point of the strand is under the hat after pressing. Taking them out
   makes the groom lighter; no one sees them.

There is no strand against strand collision: a strand is never tested against the others. Step 3 keeps the layers;
steps 4 and 5 move neighbouring strands alike, as neighbours have alike shapes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .penetration import barycentric

KNEE = 0.5            # under the hat, hair below this share of the room keeps its height
SCALP_MM = 0.2        # hair ends at least this far above the scalp (or as low as it was)
GAP_MM = 1.0          # default room left between the hair and the hat
BEND_MM = 30.0        # default: past the brim, a strand's move fades out over this length along it
SLIDES = 2            # times the length is given back and the hat put back
TOL_MM = 0.01         # a point this little above the room is still under it
MAX_ROOM_MM = 300.0   # a hat farther than this from the skin along its normal is not over it


def starts(sizes) -> np.ndarray:
    """(C,) the index of each strand's root."""
    s = np.asarray(sizes, np.int64)
    return np.concatenate(([0], np.cumsum(s)[:-1])).astype(np.int64) if len(s) else np.zeros(0, np.int64)


def strand_of(sizes) -> np.ndarray:
    """(P,) the strand each point belongs to."""
    s = np.asarray(sizes, np.int64)
    return np.repeat(np.arange(len(s)), s)


def segments(points, sizes) -> np.ndarray:
    """(P,) the length of the segment from each point to the next of its strand; 0 at a strand's tip."""
    p = np.asarray(points, np.float64).reshape(-1, 3)
    out = np.zeros(len(p))
    if len(p) > 1:
        out[:-1] = np.linalg.norm(p[1:] - p[:-1], axis=1)
    s = np.asarray(sizes, np.int64)
    if len(s):
        out[np.cumsum(s) - 1] = 0.0
    return out


def arcs(points, sizes) -> np.ndarray:
    """(P,) each point's length along its strand from the root."""
    seg = segments(points, sizes)
    run = np.concatenate(([0.0], np.cumsum(seg)[:-1]))
    st = starts(sizes)
    return run - np.repeat(run[st], np.asarray(sizes, np.int64)) if len(st) else run


def lengths(points, sizes) -> np.ndarray:
    """(C,) each strand's length."""
    seg = segments(points, sizes)
    return np.add.reduceat(seg, starts(sizes)) if len(sizes) else np.zeros(0)


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 0, v / np.where(n > 0, n, 1.0), 0.0)


def vertex_normals(points, tris) -> np.ndarray:
    """(V, 3) unit area-weighted vertex normals of triangles (T, 3) wound outward."""
    p = np.asarray(points, np.float64).reshape(-1, 3)
    t = np.asarray(tris, np.int64).reshape(-1, 3)
    fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    vn = np.zeros_like(p)
    for k in range(3):
        np.add.at(vn, t[:, k], fn)
    return _unit(vn)


def outward(points, tris) -> np.ndarray:
    """Triangles (T, 3) wound so that their normals point away from the mesh's middle on the whole: a head mesh with
    its normals flipped would send the rays to the hat through the head, to its far side."""
    p = np.asarray(points, np.float64).reshape(-1, 3)
    t = np.asarray(tris, np.int64).reshape(-1, 3)
    if not len(t):
        return t
    n = vertex_normals(p, t)
    used = np.unique(t)
    away = (n[used] * (p[used] - p[used].mean(0))).sum(1).mean()
    return t[:, ::-1].copy() if away < 0 else t


def smoothstep(x):
    x = np.clip(np.asarray(x, np.float64), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


class Scalp:
    """The scalp's triangles in world space and their smooth vertex normals."""

    def __init__(self, points, tris, normals=None):
        self.points = np.asarray(points, np.float64).reshape(-1, 3)
        self.tris = np.asarray(tris, np.int64).reshape(-1, 3)
        self.normals = vertex_normals(self.points, self.tris) if normals is None else _unit(
            np.asarray(normals, np.float64).reshape(-1, 3))

    def normal(self, nearest, tri_index) -> np.ndarray:
        """(N, 3) the smooth unit normal at scalp points `nearest` on triangles `tri_index`."""
        corners = self.tris[np.asarray(tri_index, np.int64)]
        tp = self.points[corners]
        b = np.clip(barycentric(nearest, tp[:, 0], tp[:, 1], tp[:, 2]), 0.0, 1.0)
        b /= np.maximum(b.sum(1, keepdims=True), 1e-12)
        return _unit(np.einsum("nk,nkj->nj", b, self.normals[corners]))


@dataclass
class Place:
    """Where hair points are, from the scalp (`measure`)."""
    nearest: np.ndarray    # (N, 3)
    normal: np.ndarray     # (N, 3)
    height: np.ndarray     # (N,) along the normal, in units
    lateral: np.ndarray    # (N, 3) the rest
    room: np.ndarray       # (N,) in units, inf where the hat isn't over the point

    @property
    def under(self) -> np.ndarray:
        """(N,) the points under the hat."""
        return np.isfinite(self.room)

    def at(self, height) -> np.ndarray:
        """The points at these heights, the rest of their place kept."""
        return self.nearest + self.lateral + np.asarray(height, np.float64)[:, None] * self.normal


def measure(points, query, ray, scalp: Scalp, mm_per_unit: float) -> Place:
    """Each point's place. query(points (N, 3)) gives (nearest scalp points (N, 3), their triangles (N,));
    ray(origins (N, 3), unit directions (N, 3)) the distance to the hat along each, inf where it meets none. A hat
    farther than MAX_ROOM_MM is not over the point."""
    p = np.asarray(points, np.float64).reshape(-1, 3)
    q, tri = query(p)
    q = np.asarray(q, np.float64).reshape(-1, 3)
    n = scalp.normal(q, tri)
    room = np.asarray(ray(q, n), np.float64).reshape(-1) if len(p) else np.zeros(0)
    room = np.where(room * float(mm_per_unit) > MAX_ROOM_MM, np.inf, room)
    d = p - q
    h = (d * n).sum(1)
    return Place(q, n, h, d - h[:, None] * n, room)


def press(height, ceiling, knee: float = KNEE) -> np.ndarray:
    """Heights under a ceiling: kept up to knee x ceiling, then bent smoothly ever closer to the ceiling (C1, rising,
    always below it). Heights at or below 0 are kept; a ceiling at or below 0 presses every positive height to 0."""
    h = np.asarray(height, np.float64)
    c = np.maximum(np.asarray(ceiling, np.float64), 0.0)
    k = knee * c
    span = np.maximum(c - k, 1e-12)
    bent = k + (c - k) * (1.0 - np.exp(-np.maximum(h - k, 0.0) / span))
    out = np.where(h > k, bent, h)
    return np.where(h > 0.0, np.minimum(out, h), h)


def fade(moves, anchored, sizes, arc, bend: float) -> np.ndarray:
    """Moves (P, 3) of the `anchored` points (P,) kept; every other point takes the move of the nearest anchored point
    of its strand (along it, `arc`), faded to nothing (smoothstep) at `bend` from it; none on a strand with no
    anchored point. Roots don't move."""
    m = np.asarray(moves, np.float64).reshape(-1, 3)
    anc = np.asarray(anchored, bool)
    n = len(m)
    out = np.zeros_like(m)
    if not n:
        return out
    idx = np.arange(n)
    sid = strand_of(sizes)
    fwd = np.maximum.accumulate(np.where(anc, idx, -1))
    ok_f = (fwd >= 0) & (sid[np.maximum(fwd, 0)] == sid)
    bwd = np.minimum.accumulate(np.where(anc, idx, n)[::-1])[::-1]
    ok_b = (bwd < n) & (sid[np.minimum(bwd, n - 1)] == sid)
    arc = np.asarray(arc, np.float64)
    df = np.where(ok_f, arc - arc[np.maximum(fwd, 0)], np.inf)
    db = np.where(ok_b, arc[np.minimum(bwd, n - 1)] - arc, np.inf)
    src = np.where(df <= db, fwd, bwd)
    dist = np.minimum(df, db)
    near = np.isfinite(dist)
    weight = np.where(near, 1.0 - smoothstep(dist / max(float(bend), 1e-12)), 0.0)
    out[near] = m[src[near]] * weight[near, None]
    out[anc] = m[anc]
    out[starts(sizes)] = 0.0
    return out


def slide(path, sizes, arc0, length0, tip_free, shorten: float) -> np.ndarray:
    """Strands put back at their length along their pressed shape `path` (P, 3): each point goes to its own length
    from the root, `arc0` (P,), along the path, as if the strand slid out from under the brim. A strand whose tip is
    free (`tip_free` (C,): not under the hat) and that is shorter than its length `length0` (C,) by more than `shorten`
    of it gets the rest back past its tip, along its last segment: more of it hangs below the brim. A strand still
    shorter (its tip under the hat, or the Shorten setting) keeps its points' spacing, scaled down to fit."""
    q = np.asarray(path, np.float64).reshape(-1, 3)
    s = np.asarray(sizes, np.int64)
    if not len(s) or not len(q):
        return q.copy()
    st = starts(s)
    tips = st + s - 1
    sid = strand_of(s)
    length0 = np.asarray(length0, np.float64)
    now = lengths(q, s)
    ext = np.maximum(length0 - now - min(max(float(shorten), 0.0), 1.0) * length0, 0.0)
    ext = np.where(np.asarray(tip_free, bool) & (s > 1), ext, 0.0)
    last_dir = _unit(q[tips] - q[np.maximum(tips - 1, st)])
    extra = q[tips] + last_dir * ext[:, None]
    # the path: each strand's points, then its extra point past the tip
    n = len(q) + len(s)
    at = np.arange(len(q)) + sid                       # each point's place in the path
    extra_at = tips + np.arange(len(s)) + 1
    full = np.zeros((n, 3))
    full[at], full[extra_at] = q, extra
    psid = np.zeros(n, np.int64)
    psid[at], psid[extra_at] = sid, np.arange(len(s))
    seg = np.zeros(n)
    seg[1:] = np.linalg.norm(full[1:] - full[:-1], axis=1)
    seg[at[st]] = 0.0                                    # no segment into a root
    run = np.cumsum(seg)
    run -= np.repeat(run[at[st]], s + 1)                 # each strand's path length from its root
    total = now + ext
    scale = np.where(length0 > 0, np.minimum(1.0, total / np.where(length0 > 0, length0, 1.0)), 1.0)
    target = np.minimum(np.asarray(arc0, np.float64) * scale[sid], total[sid])
    big = float(max(run.max(initial=0.0), target.max(initial=0.0))) + 1.0
    xp = run + psid * big
    x = target + sid * big
    j = np.searchsorted(xp, x, side="right") - 1
    j = np.clip(j, at[st][sid], extra_at[sid] - 1)       # a segment of the point's own path
    span = xp[j + 1] - xp[j]
    t = np.clip((x - xp[j]) / np.where(span > 1e-15, span, 1.0), 0.0, 1.0)
    out = full[j] + t[:, None] * (full[j + 1] - full[j])
    out[st] = q[st]
    return out


@dataclass
class Options:
    gap_mm: float = GAP_MM
    shorten: float = 0.0          # 0 to 1: how much shorter than it was a strand may come out
    bend_mm: float = BEND_MM


@dataclass
class Result:
    points: np.ndarray                                    # (P, 3) the pressed strands
    pressed: np.ndarray                                   # (C,) bool: strands with a point moved
    hidden: np.ndarray                                    # (C,) bool: every point under the hat
    through: np.ndarray                                   # (P,) bool: under the hat, above the room left
    shortened: np.ndarray                                 # (C,) share of its length each strand lost
    notes: list[str] = field(default_factory=list)


def _ceiling(place: Place, gap_u: float) -> np.ndarray:
    return np.where(np.isfinite(place.room), place.room - gap_u, np.inf)


def _floor(height0, scalp_u: float) -> np.ndarray:
    return np.minimum(np.asarray(height0, np.float64), scalp_u)


def clamp(points, place: Place, gap_u: float, floor) -> tuple[np.ndarray, np.ndarray]:
    """Points under the hat put back under its room less the gap, and every point at least at `floor` (P,) above the
    scalp; the scalp wins. Returns (points, through: under the hat and still above the room less the gap)."""
    c = _ceiling(place, gap_u)
    under = place.under
    h = np.where(under & (place.height > c), c, place.height)
    h = np.maximum(h, floor)
    return place.at(h), under & (h > c)


def flatten(points, sizes, query, ray, scalp: Scalp, mm_per_unit: float, opts: Options | None = None,
            progress=None) -> Result:
    """Press strands (points (P, 3) world, sizes (C,)) under the hat over `scalp`: see the module's text. query and
    ray as for `measure`. progress(share done) is called now and then."""
    opts = opts or Options()
    p0 = np.asarray(points, np.float64).reshape(-1, 3)
    s = np.asarray(sizes, np.int64)
    mm = float(mm_per_unit)
    u = 1.0 / mm
    gap_u, scalp_u, tol_u = opts.gap_mm * u, SCALP_MM * u, TOL_MM * u
    step = (lambda x: progress(x)) if progress else (lambda x: None)

    first = measure(p0, query, ray, scalp, mm)
    step(0.3)
    floor = _floor(first.height, scalp_u)
    under = first.under
    c = np.where(under, _ceiling(first, gap_u), 0.0)
    h = np.where(under, np.maximum(press(first.height, c), floor), first.height)
    h = np.minimum(h, first.height)                       # pressing never lifts a point
    moves = first.at(h) - p0
    root = starts(s)
    moves[root] = 0.0
    arc0 = arcs(p0, s)
    q = p0 + fade(moves, under, s, arc0, opts.bend_mm * u)

    sid = strand_of(s)
    touched = np.bincount(sid, weights=np.linalg.norm(q - p0, axis=1) > 0.0, minlength=len(s)) > 0
    tip_free = ~under[root + s - 1] if len(s) else np.zeros(0, bool)
    length0 = lengths(p0, s)
    through = np.zeros(len(p0), bool)
    last = first
    for r in range(SLIDES):
        q = np.where(touched[sid][:, None], slide(q, s, arc0, length0, tip_free, opts.shorten), p0)
        last = measure(q, query, ray, scalp, mm)
        q, through = clamp(q, last, gap_u, floor)
        q = np.where(touched[sid][:, None], q, p0)
        q[root] = p0[root]
        step(0.3 + 0.7 * (r + 1) / SLIDES)
    through &= touched[sid]

    moved = np.linalg.norm(q - p0, axis=1) > tol_u
    pressed = np.bincount(sid, weights=moved, minlength=len(s)) > 0
    hidden = (np.bincount(sid, weights=~last.under, minlength=len(s)) == 0) & (s > 0)
    shortened = np.where(length0 > 0, 1.0 - lengths(q, s) / np.where(length0 > 0, length0, 1.0), 0.0)
    notes = []
    if through.any():
        notes.append(f"{int(through.sum())} points stay through the hat where it lies on the scalp or closer than "
                     f"the gap to it")
    return Result(q, pressed, hidden, through, shortened, notes)

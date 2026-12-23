"""Ring Fit maths: where a finger segment is, how wide the finger is there, and how a ring mesh is placed on it. No
bpy: the meshes, the rig and the weights are in blender/rings.py.

A finger's segments are named after the joint at their base, which a ring on them is weighted to: base (`ring_01_l`,
up to `ring_02_l`), middle (`ring_02_l`, up to `ring_03_l`) and tip (`ring_03_l`, up to the fingertip, which no joint
marks: a ray along the finger finds the skin there). The thumb has a base (`thumb_02`) and a tip (`thumb_03`):
`thumb_01` is the bone inside the palm.

The finger is measured on the body's skin at rest: rays go out from the line between the segment's joints, across
it, in slices over the ring's width. The first skin each ray meets is the finger's own, however close a neighbouring
finger lies. The smallest circle around all those points is the finger there: its middle is the finger's axis (a
joint isn't in the middle of its finger), its radius what the ring's inside must clear.

A base joint sits in the knuckle, inside the hand: the first part of the base segment is palm and the web between the
fingers. The segment's free part starts where the finger stops being wider than near its far end (FREE); the slide
goes over the free part, so that a ring always sits on the finger. A ring wider than that room reaches over the next
knuckle; one whose middle is past it is weighted to the next joint, the one nearer its middle.

A ring mesh is read in its own space: its axis is the direction with the clearest hole around it, its inside the
largest circle that fits in that hole, its top the direction of its farthest point (a stone, a signet's face). It is
placed with its axis along the finger, its inside scaled to the finger's width plus a gap, and its top towards the
back of the hand, turned around the finger by a chosen angle. Several rings go side by side, the first nearest the
hand.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
SEGMENTS = ("BASE", "MIDDLE", "TIP")
SIDES = ("l", "r")

RAYS = 48                   # rays around the finger per slice
SLICES = 5                  # slices across a ring's width
REACH = 1.5                 # skin further from the joint than this many segment lengths (or the one before) isn't read
HOLE_BINS = 36              # a ring's hole must have its inside in every one of these directions
MIN_HOLE = 0.2              # a ring whose hole is narrower than this share of its outside isn't one
FREE = 1.25                 # the base segment is free finger where it is at most this much wider than near its end
FREE_STEPS = 20             # ... looked at in this many steps
TIP_END = 0.75              # a ring's middle goes up to this share of the tip segment: past it, the fingertip rounds
TIP_ROOM = 0.95             # ... and rings may reach up to this share of it
LOOKS = 5 * HOLE_BINS       # directions a ring's inside is looked for in, however few edges it has
CENTRINGS = 30              # at most this many steps to the middle of its hole
HAND = ("hand", "index_01", "middle_01", "pinky_01")      # the joints the back of the hand is found from


class Unfit(Exception):
    """Why a ring can't be fitted there: the message says what to change."""


@dataclass
class Segment:
    joint: str              # the joint the ring is weighted to, at the segment's base
    end: str | None         # the joint at its far end; None for the tip, which ends at the skin
    before: str             # the joint before `joint`: the tip's direction is from it to `joint`
    base: bool              # the segment starts in the hand (its joint is in the knuckle)


def segment(finger: str, part: str, side: str) -> Segment:
    """The joints of a finger segment. Raises Unfit for the thumb's middle, which it doesn't have."""
    if finger not in FINGERS or part not in SEGMENTS or side not in SIDES:
        raise ValueError(f"no finger segment {finger} {part} {side}")
    if finger == "thumb":
        if part == "MIDDLE":
            raise Unfit("The thumb has a base and a tip segment, no middle one: pick Base or Tip")
        n = 2 if part == "BASE" else 3
    else:
        n = SEGMENTS.index(part) + 1
    name = lambda k: f"{finger}_0{k}_{side}"          # noqa: E731
    before = name(n - 1) if n > 1 else f"{finger}_metacarpal_{side}"
    return Segment(name(n), name(n + 1) if n < 3 else None, before, part == "BASE")


def needed(finger: str, part: str, side: str) -> list[str]:
    """The joints a ring on that segment is placed by: the segment's, and the hand's (for the back of the hand)."""
    seg = segment(finger, part, side)
    return [seg.joint, seg.end or seg.before] + [f"{j}_{side}" for j in HAND]


def _unit(v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _across(axis) -> np.ndarray:
    """A unit vector at right angles to `axis`."""
    axis = _unit(axis)
    other = np.eye(3)[int(np.argmin(np.abs(axis)))]
    return _unit(other - axis * float(other @ axis))


def back_of_hand(at: dict, side: str) -> np.ndarray:
    """The unit direction out of the back of the hand, from its joints at rest (`at`: name -> point): at right angles
    to the fingers (hand to middle_01) and to the knuckles (pinky_01 to index_01), on the side away from the palm. A
    left hand is a mirror of a right one, which turns the cross product round."""
    along = np.asarray(at[f"middle_01_{side}"], np.float64) - at[f"hand_{side}"]
    knuckles = np.asarray(at[f"index_01_{side}"], np.float64) - at[f"pinky_01_{side}"]
    out = np.cross(knuckles, along)
    return _unit(out if side == "l" else -out)


def towards(direction, axis) -> np.ndarray:
    """`direction` made square to `axis` (any square direction when they are parallel)."""
    axis = _unit(axis)
    d = np.asarray(direction, np.float64)
    d = d - axis * float(d @ axis)
    return _unit(d) if np.linalg.norm(d) > 1e-9 * max(1.0, float(np.linalg.norm(direction))) else _across(axis)


def turned(top, axis, degrees: float) -> np.ndarray:
    """`top` turned around `axis` by `degrees` (right-handed)."""
    a = np.radians(degrees)
    axis = _unit(axis)
    return _unit(np.cos(a) * np.asarray(top, np.float64) + np.sin(a) * np.cross(axis, top))


# ------------------------------------------------------------------------------------------------ the skin


def near(points: np.ndarray, tris: np.ndarray, centre, radius: float) -> np.ndarray:
    """(T', 3, 3) the corners of the triangles with a corner within `radius` of `centre`."""
    points = np.asarray(points, np.float64)
    close = np.einsum("ij,ij->i", points - centre, points - centre) <= radius * radius
    keep = close[tris].any(axis=1)
    return points[tris[keep]]


def ray_distances(origins, directions, corners, chunk: int = 64) -> np.ndarray:
    """(N,) how far each ray goes to the first triangle it meets (inf when it meets none): rays from `origins` along
    unit `directions` (N, 3), triangles by their (T, 3, 3) `corners`. A ray through a shared edge meets both."""
    o = np.asarray(origins, np.float64).reshape(-1, 3)
    d = np.asarray(directions, np.float64).reshape(-1, 3)
    out = np.full(len(o), np.inf)
    if not len(corners):
        return out
    c = np.asarray(corners, np.float64)
    v0, e1, e2 = c[:, 0], c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
    tol = 1e-9
    for s in range(0, len(o), chunk):
        D, O = d[s:s + chunk, None, :], o[s:s + chunk, None, :]
        p = np.cross(D, e2[None])
        det = np.einsum("ntk,tk->nt", p, e1)
        ok = np.abs(det) > 1e-30
        inv = 1.0 / np.where(ok, det, 1.0)
        tv = O - v0[None]
        u = np.einsum("ntk,ntk->nt", tv, p) * inv
        q = np.cross(tv, e1[None])
        v = np.einsum("nk,ntk->nt", D[:, 0], q) * inv
        t = np.einsum("ntk,tk->nt", q, e2) * inv
        hit = ok & (u >= -tol) & (v >= -tol) & (u + v <= 1.0 + tol) & (t > 0.0)
        out[s:s + chunk] = np.where(hit, t, np.inf).min(axis=1)
    return out


def _circle3(a, b, c):
    """The circle through three 2D points, or None when they are in a line."""
    bx, by, cx, cy = b[0] - a[0], b[1] - a[1], c[0] - a[0], c[1] - a[1]
    d = 2.0 * (bx * cy - by * cx)
    if abs(d) < 1e-30:
        return None
    b2, c2 = bx * bx + by * by, cx * cx + cy * cy
    ux, uy = (cy * b2 - by * c2) / d, (bx * c2 - cx * b2) / d
    return (a[0] + ux, a[1] + uy), float(np.hypot(ux, uy))


def enclosing_circle(points) -> tuple[np.ndarray, float]:
    """The smallest circle around 2D `points` (N, 2): (its middle, its radius). Welzl's incremental way, in a fixed
    shuffled order, so the same points give the same circle."""
    pts = np.asarray(points, np.float64).reshape(-1, 2)
    if not len(pts):
        raise ValueError("no points")
    pts = [tuple(p) for p in pts[np.random.default_rng(0).permutation(len(pts))].tolist()]
    scale = max(1e-30, max(abs(v) for p in pts for v in p))
    tol = 1e-12 * scale

    def out_of(p, c, r):
        return np.hypot(p[0] - c[0], p[1] - c[1]) > r + tol

    c, r = pts[0], 0.0
    for i, p in enumerate(pts):
        if not out_of(p, c, r):
            continue
        c, r = p, 0.0
        for j in range(i):
            q = pts[j]
            if not out_of(q, c, r):
                continue
            c, r = ((p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0), float(np.hypot(p[0] - q[0], p[1] - q[1])) / 2.0
            for k in range(j):
                s = pts[k]
                if not out_of(s, c, r):
                    continue
                three = _circle3(p, q, s)
                if three is None:                           # in a line: the farthest two span it
                    pair = max(((p, q), (p, s), (q, s)), key=lambda e: np.hypot(e[0][0] - e[1][0], e[0][1] - e[1][1]))
                    c = ((pair[0][0] + pair[1][0]) / 2.0, (pair[0][1] + pair[1][1]) / 2.0)
                    r = float(np.hypot(pair[0][0] - pair[1][0], pair[0][1] - pair[1][1])) / 2.0
                else:
                    c, r = three
    return np.array(c, np.float64), float(r)


@dataclass
class Section:
    centre: np.ndarray      # the finger's axis at the ring's middle (3D)
    radius: float           # the smallest circle around the finger over the ring's width
    hits: np.ndarray        # (S, RAYS, 3) where the rays met the skin


def section(corners, origin, axis, up, offsets, rays: int = RAYS) -> Section:
    """The finger around the line from `origin` along unit `axis`, in slices at `offsets` along it: rays go out
    square to it, the first from `up`. Raises Unfit when a ray meets no skin (the line leaves the finger, or the skin
    isn't closed around it)."""
    axis = _unit(axis)
    up = towards(up, axis)
    side = np.cross(axis, up)
    angles = np.linspace(0.0, 2.0 * np.pi, rays, endpoint=False)
    dirs = np.cos(angles)[:, None] * up + np.sin(angles)[:, None] * side
    offsets = np.asarray(offsets, np.float64).ravel()
    starts = np.asarray(origin, np.float64) + offsets[:, None] * axis
    o = np.repeat(starts, rays, axis=0)
    d = np.tile(dirs, (len(offsets), 1))
    dist = ray_distances(o, d, corners).reshape(len(offsets), rays)
    if not np.isfinite(dist).all():
        raise Unfit("the skin isn't closed around the finger there")
    hits = starts[:, None, :] + dist[..., None] * dirs[None]
    flat = np.stack([(hits - origin) @ up, (hits - origin) @ side], axis=-1).reshape(-1, 2)
    middle, radius = enclosing_circle(flat)
    centre = np.asarray(origin, np.float64) + middle[0] * up + middle[1] * side + float(offsets.mean()) * axis
    return Section(centre, radius, hits)


def slices(middle: float, width: float, n: int = SLICES) -> np.ndarray:
    """Where the slices across a ring of `width` with its middle at `middle` go, along the finger."""
    return middle + np.linspace(-0.5, 0.5, n) * width if width > 0 else np.array([middle])


# ------------------------------------------------------------------------------------------------ the ring


@dataclass
class RingShape:
    centre: np.ndarray      # the middle of its hole, half way across its width, in its own space
    axis: np.ndarray        # through the hole
    top: np.ndarray         # towards its farthest point, square to `axis`
    inner: float            # the radius of the largest circle in its hole
    outer: float            # its farthest point from the axis
    width: float            # along the axis


def _crossings(a, b) -> tuple[np.ndarray, np.ndarray]:
    """Where the edges from `a` to `b` (E, 2) cross the LOOKS directions out of the origin: (the direction of each
    crossing, its distance). A long edge near the origin crosses many, a short one far away none."""
    step = 2.0 * np.pi / LOOKS
    start = np.arctan2(a[:, 1], a[:, 0]) + np.pi
    sweep = (np.arctan2(b[:, 1], b[:, 0]) + np.pi - start + np.pi) % (2.0 * np.pi) - np.pi     # the short way round
    first = np.ceil(np.minimum(start, start + sweep) / step - 0.5).astype(np.int64)
    last = np.floor(np.maximum(start, start + sweep) / step - 0.5).astype(np.int64)
    count = np.maximum(last - first + 1, 0)
    edge = np.repeat(np.arange(len(a)), count)
    look = first[edge] + np.arange(len(edge)) - np.repeat(np.cumsum(count) - count, count)
    angle = (look + 0.5) * step - np.pi
    u = np.column_stack([np.cos(angle), np.sin(angle)])
    a, b = a[edge], b[edge]
    side_a, side_b = u[:, 0] * a[:, 1] - u[:, 1] * a[:, 0], u[:, 0] * b[:, 1] - u[:, 1] * b[:, 0]
    apart = side_a - side_b
    t = np.clip(side_a / np.where(apart == 0.0, 1.0, apart), 0.0, 1.0)
    return look % LOOKS, np.einsum("ij,ij->i", a + (b - a) * t[:, None], u)


def _nearest(a, b) -> float:
    """How near the edges from `a` to `b` (E, 2) come to the origin."""
    ab = b - a
    n = np.einsum("ij,ij->i", ab, ab)
    t = np.clip(-np.einsum("ij,ij->i", a, ab) / np.where(n > 0.0, n, 1.0), 0.0, 1.0)
    near = a + ab * t[:, None]
    return float(np.hypot(near[:, 0], near[:, 1]).min(initial=np.inf))


def _hole(flat, edges) -> tuple[np.ndarray, float, float] | None:
    """(middle, inner radius, outer radius) of the hole in a ring seen along its axis, its points `flat` (V, 2) and
    `edges`, or None when they don't go all the way round it."""
    c = (flat.min(axis=0) + flat.max(axis=0)) / 2.0
    size = float(np.ptp(flat, axis=0).max())
    for step in range(CENTRINGS + 1):
        rel = flat - c
        r = np.hypot(rel[:, 0], rel[:, 1])
        look = ((np.arctan2(rel[:, 1], rel[:, 0]) + np.pi) / (2.0 * np.pi) * LOOKS).astype(np.int64) % LOOKS
        a, b = rel[edges[:, 0]], rel[edges[:, 1]]
        crossed, far = _crossings(a, b)
        inside = np.full(LOOKS, np.inf)                      # the nearest point in each direction
        np.minimum.at(inside, look, r)
        np.minimum.at(inside, crossed, far)
        seen = np.flatnonzero(np.isfinite(inside))
        if len(np.unique(seen * HOLE_BINS // LOOKS)) < HOLE_BINS:
            return None
        angle = (seen + 0.5) * 2.0 * np.pi / LOOKS - np.pi
        x, y = inside[seen] * np.cos(angle), inside[seen] * np.sin(angle)    # a circle through them (least squares)
        m = np.column_stack([x, y, np.ones_like(x)])
        sol, *_ = np.linalg.lstsq(m, x * x + y * y, rcond=None)
        off = np.array([sol[0] / 2.0, sol[1] / 2.0])
        if not np.isfinite(off).all():
            return None
        if step == CENTRINGS or np.hypot(*off) <= 1e-7 * size:
            break
        c = c + off
    return c, min(float(r.min()), _nearest(a, b)), float(r.max())


def _covered(flat, tris, c) -> bool:
    """Whether a face lies over the point `c` of a mesh seen along an axis: a cap, or a solid mesh, not a hole."""
    p = flat[tris] - c
    side = np.stack([p[:, i, 0] * p[:, j, 1] - p[:, i, 1] * p[:, j, 0] for i, j in ((0, 1), (1, 2), (2, 0))], axis=1)
    area = side.sum(axis=1)
    solid = np.abs(area) > 1e-9 * max(float(np.ptp(flat, axis=0).max()), 1e-30) ** 2
    return bool((solid & ((side >= 0.0).all(axis=1) | (side <= 0.0).all(axis=1))).any())


def ring_shape(points, edges=(), tris=()) -> RingShape | None:
    """How a ring mesh is made, from its vertices (V, 3), edges (E, 2) and triangles (T, 3) in its own space; None when
    it has no hole to go on a finger, or a face lies over it. The axis is the one, of its main directions and its own
    X, Y and Z, with the widest hole for its size."""
    points = np.asarray(points, np.float64)
    edges = np.asarray(edges, np.int64).reshape(-1, 2)
    if len(points) < 3:
        return None
    tris = np.asarray(tris, np.int64).reshape(-1, 3)
    centred = points - points.mean(axis=0)
    _, vecs = np.linalg.eigh(centred.T @ centred)
    best = None
    for axis in [*vecs.T, *np.eye(3)]:
        axis = _unit(axis)
        e1 = _across(axis)
        e2 = np.cross(axis, e1)
        flat = points @ np.column_stack([e1, e2])
        hole = _hole(flat, edges)
        if hole is None or hole[2] <= 0 or _covered(flat, tris, hole[0]):
            continue
        score = hole[1] / hole[2]
        if best is None or score > best[0] + 1e-9:
            best = (score, axis, e1, e2, hole)
    if best is None or best[0] < MIN_HOLE:
        return None
    _, axis, e1, e2, (c, inner, outer) = best
    flat = points @ np.column_stack([e1, e2]) - c
    far = int(np.argmax(np.hypot(flat[:, 0], flat[:, 1])))
    top = _unit(flat[far, 0] * e1 + flat[far, 1] * e2)
    along = points @ axis
    lo, hi = float(along.min()), float(along.max())
    centre = c[0] * e1 + c[1] * e2 + axis * (lo + hi) / 2.0
    return RingShape(centre, axis, top, inner, outer, hi - lo)


def placement(shape: RingShape, scale: float, centre, axis, top) -> np.ndarray:
    """The 4x4 matrix that puts the ring's hole at `centre`, its axis along `axis`, its top towards `top` (square to
    the axis) and scales it by `scale`."""
    axis = _unit(axis)
    top = towards(top, axis)
    own = np.column_stack([shape.top, np.cross(shape.axis, shape.top), shape.axis])
    there = np.column_stack([top, np.cross(axis, top), axis])
    rot = there @ own.T
    m = np.eye(4)
    m[:3, :3] = scale * rot
    m[:3, 3] = np.asarray(centre, np.float64) - scale * rot @ shape.centre
    return m


def stack(widths, middle: float, spacing: float) -> np.ndarray:
    """The middles of rings of `widths` side by side along the finger, `spacing` apart, the stack's middle at
    `middle`, the first nearest the hand."""
    widths = np.asarray(widths, np.float64)
    total = float(widths.sum()) + spacing * max(len(widths) - 1, 0)
    starts = middle - total / 2.0 + np.concatenate([[0.0], np.cumsum(widths[:-1] + spacing)])
    return starts + widths / 2.0


# ------------------------------------------------------------------------------------------------ the finger


@dataclass
class Span:
    """A finger segment at rest: distances are along `axis` from `origin`, the segment's joint."""
    seg: Segment
    origin: np.ndarray
    axis: np.ndarray        # towards the fingertip
    up: np.ndarray          # out of the back of the hand, square to `axis`
    length: float           # to the next joint, or to the fingertip's skin
    start: float            # where the free finger starts
    end: float              # the farthest a ring's middle goes
    room: float             # the farthest a ring reaches without going off the finger (inf: the next segment goes on)
    corners: np.ndarray     # (T, 3, 3) the skin around it


def finger_span(at: dict, seg: Segment, side: str, points, tris) -> Span:
    """The segment `seg` on a body: `at` its joints at rest (name -> point), `points` (V, 3) and `tris` (T, 3) its skin
    at rest, in the same space. Raises Unfit when the skin isn't around the segment."""
    origin = np.asarray(at[seg.joint], np.float64)
    before = np.asarray(at[seg.before], np.float64)
    reach = REACH * max(float(np.linalg.norm(origin - before)), 1e-30)
    if seg.end is not None:
        step = np.asarray(at[seg.end], np.float64) - origin
        length = float(np.linalg.norm(step))
        reach = max(reach, REACH * length)
    else:
        step = origin - before
    if not np.linalg.norm(step) > 0:
        raise Unfit(f"{seg.joint} sits on {seg.end or seg.before}: the segment has no direction")
    axis = _unit(step)
    corners = near(points, np.asarray(tris, np.int64), origin, reach)
    if seg.end is None:
        length = float(ray_distances(origin[None], axis[None], corners)[0])
        if not np.isfinite(length):
            raise Unfit(f"no fingertip skin beyond {seg.joint}: is the body's skin around its fingers?")
    up = towards(back_of_hand(at, side), axis)
    start = 0.0
    if seg.base:                                     # palm and web first
        start = free_start(corners, origin, axis, up, length)
    end, room = (TIP_END * length, TIP_ROOM * length) if seg.end is None else (length, np.inf)
    return Span(seg, origin, axis, up, length, start, end, room, corners)


def free_start(corners, origin, axis, up, length: float, steps: int = FREE_STEPS) -> float:
    """How far along a base segment the free finger starts: after the last step where the finger is more than FREE
    times as wide as near the segment's end (the palm, the web), or where it can't be measured."""
    at = np.linspace(0.0, length, steps + 1)
    radii = np.full(len(at), np.inf)
    for i, d in enumerate(at):
        try:
            radii[i] = section(corners, origin, axis, up, [d]).radius
        except Unfit:
            pass
    tail = radii[at >= 0.75 * length]
    tail = tail[np.isfinite(tail)]
    if not len(tail):
        raise Unfit("the finger can't be measured near the end of its base segment")
    wide = np.flatnonzero(~(radii <= FREE * float(np.median(tail))))
    if not len(wide):
        return 0.0
    if wide[-1] + 1 >= len(at):
        raise Unfit("the finger is as wide as the hand up to the end of its base segment")
    return float(at[wide[-1] + 1])


@dataclass
class Fit:
    scale: float
    centre: np.ndarray
    radius: float           # the finger's, under the ring


def fit(corners, origin, axis, up, shape: RingShape, at: float, gap: float, rounds: int = 3,
        lo: float = -np.inf, hi: float = np.inf) -> Fit:
    """Size a ring to the finger with its middle `at` along the line from `origin` along `axis`: its inside clears
    the finger by `gap` over its whole width, which grows with its scale (slices kept between `lo` and `hi`)."""
    width = 0.0
    sec = scale = None
    for _ in range(rounds):
        sec = section(corners, origin, axis, up, np.clip(slices(at, width), lo, hi))
        scale = (sec.radius + gap) / shape.inner
        if abs(shape.width * scale - width) <= 1e-6 * max(sec.radius, 1e-30):
            break
        width = shape.width * scale
    return Fit(scale, sec.centre, sec.radius)


@dataclass
class Placed:
    matrix: np.ndarray      # 4x4: where the ring goes, in the space of the joints and the skin
    joint: str              # the joint it is weighted to
    fit: Fit
    middle: float           # along the span's axis, from its joint
    width: float            # once scaled
    over: str               # the joint whose knuckle it reaches over, or ""


def place(span: Span, shapes: list, slide: float, gap: float, turn: float = 0.0, spacing: float = 0.0,
          rounds: int = 2) -> list[Placed]:
    """Fit rings of `shapes` side by side on `span`, the stack's middle at `slide` (0 to 1) of the room its middles
    can take, the first ring nearest the hand. Raises Unfit when they don't go on the finger."""
    top = turned(span.up, span.axis, turn)
    slide = min(max(slide, 0.0), 1.0)
    first = section(span.corners, span.origin, span.axis, span.up, [span.start + slide * (span.end - span.start)])
    widths = np.array([s.width * (first.radius + gap) / s.inner for s in shapes])
    fits = None
    for _ in range(rounds):
        total = float(widths.sum()) + spacing * (len(shapes) - 1)
        low, high = span.start + total / 2.0, max(span.end - total / 2.0, span.start + total / 2.0)
        mid = low + slide * (high - low)
        if mid + total / 2.0 > span.room + 1e-9:
            raise Unfit(f"{'the rings are' if len(shapes) > 1 else 'the ring is'} too wide for the fingertip after "
                        f"{span.seg.joint}: pick {'fewer or ' if len(shapes) > 1 else ''}narrower rings, or another "
                        "segment")
        middles = stack(widths, mid, spacing)
        fits = [fit(span.corners, span.origin, span.axis, span.up, s, m, gap, lo=span.start, hi=span.room)
                for s, m in zip(shapes, middles)]
        new = np.array([s.width * f.scale for s, f in zip(shapes, fits)])
        if np.allclose(new, widths, rtol=1e-4, atol=0.0):
            widths = new
            break
        widths = new
    out = []
    for s, m, w, f in zip(shapes, stack(widths, mid, spacing), widths, fits):
        joint = span.seg.end if span.seg.end is not None and m > span.length else span.seg.joint
        over = ""
        if span.seg.end is not None and m - w / 2.0 < span.length < m + w / 2.0:
            over = span.seg.end
        out.append(Placed(placement(s, f.scale, f.centre, span.axis, top), joint, f, float(m), float(w), over))
    return out

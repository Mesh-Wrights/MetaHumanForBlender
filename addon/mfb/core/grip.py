"""Grip a Prop maths: close a finger around a prop until its skin touches it (numpy only; the Blender side is
blender/grip.py).

A finger is a chain of joints (01, 02, 03), each turning about its curl axis, a fixed axis of its own frame: the way
the finger is already bent at rest (MetaHuman fingers are a little bent), read from the chain's rest joints
(`bend_axes`). Turning a joint by a positive angle about it bends the finger further toward the palm.

The finger's skin is its own vertices only: those its joints move. Each is skinned as Blender's Armature modifier
skins it (linear blend, the weights normalised), so turning a chain joint moves it exactly as the bones under that
joint move it. A vertex is split into one weighted point per chain joint (`weighted_points`): the share of its
bones under that joint and not under the next one, and a fixed share for the bones under none (the hand, the
palm). Turning the joints turns each share with its joint and the ones before it, as in the armature. The helper
joints the body rig turns with a finger joint (half, bulge...) are moved with the joint they hang from here; the rig
corrects them once the grip is set, and Blender measures the result again.

Closing (`close`): the free joints turn together, each toward its limit (LIMIT_DEGREES from rest), so they all reach
it at once. A step is never longer than what lets each vertex move at most its own clearance (its distance to the
prop past the gap), nor shorter than what moves the fastest one TOUCH_MM: no vertex jumps through a thin edge
between two measurements. A step that still goes past the gap is halved back to the touch. When a vertex touches,
the joint whose segment it lies on and the joints before it stop, and the joints after it keep closing, until each
touches or reaches its limit: a real grip closes this way, the base of the finger first. A finger that starts closer
to the prop than the gap first opens (its joints together, up to OPEN_DEGREES past rest) until it is the gap away,
then closes; if it can't get out, it is left as it was.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

FINGERS = ("index", "middle", "ring", "pinky", "thumb")     # in the order they close: the thumb last
SEGMENTS = ("01", "02", "03")
SIDES = ("l", "r")
# how far each joint (01, 02, 03) may curl from rest, in degrees
LIMIT_DEGREES = {"thumb": (45.0, 60.0, 80.0), "index": (90.0, 100.0, 80.0), "middle": (90.0, 100.0, 80.0),
                 "ring": (90.0, 100.0, 80.0), "pinky": (90.0, 100.0, 80.0)}
# how far each may open past rest (bent back), to take a finger out of a prop it starts in
OPEN_DEGREES = {"thumb": (15.0, 10.0, 10.0), "index": (20.0, 10.0, 10.0), "middle": (20.0, 10.0, 10.0),
                "ring": (20.0, 10.0, 10.0), "pinky": (20.0, 10.0, 10.0)}
TOUCH_MM = 0.05             # a vertex within this of the gap touches
STEP_MM = 3.0               # no vertex moves further in one step
MIN_STEP_MM = TOUCH_MM      # ... nor less: no vertex further than a touch from the prop can jump through it
MAX_STEPS = 2000            # per finger, a guard: closing ends there
SEGMENT_SHARE = 0.5         # a vertex is on the last joint's segment that moves at least this share of it
FINGER_SHARE = 0.01         # a vertex the finger's joints move less than this share of is not the finger's


class GripError(ValueError):
    """A hand the grip can't close: what is missing or wrong, said for the user."""


def joint(base: str, side: str) -> str:
    return f"{base}_{side}"


def hand(side: str) -> str:
    return f"hand_{side}"


def chain(finger: str, side: str) -> list[str]:
    """The joints a finger closes with, from its base: 'index', 'l' -> index_01_l, index_02_l, index_03_l."""
    return [joint(f"{finger}_{s}", side) for s in SEGMENTS]


def _unit(v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.zeros(3)


# ------------------------------------------------------------------------------------------------ the curl axes


def bend_axes(heads: dict, side: str) -> dict[str, np.ndarray]:
    """{finger: unit curl axis} in the space of `heads` (each joint's rest position, by name): the axis about which
    the finger's chain is already bent at rest, from the metacarpal (for the four fingers) through 01, 02 and 03. A
    finger bent too little to tell takes the other fingers' axis, across its own line. Raises GripError when the
    hand's joints are missing, or no finger is bent at rest."""
    need = [hand(side)] + [j for f in FINGERS for j in chain(f, side)]
    missing = [n for n in need if n not in heads]
    if missing:
        raise GripError(f"the joints of a MetaHuman hand are missing ({', '.join(missing[:3])}"
                        f"{f' and {len(missing) - 3} more' if len(missing) > 3 else ''})")
    head = {n: np.asarray(p, np.float64) for n, p in heads.items()}
    bend, along = {}, {}
    for f in FINGERS:
        names = ([joint(f"{f}_metacarpal", side)] if f != "thumb" else []) + chain(f, side)
        pts = [head[n] for n in names if n in head]
        steps = [b - a for a, b in zip(pts, pts[1:])]
        along[f] = _unit(head[chain(f, side)[1]] - head[chain(f, side)[0]])
        if not along[f].any():
            raise GripError(f"two joints of the {f} are at the same place")
        size = max(float(np.linalg.norm(s)) for s in steps)
        b = sum((np.cross(a, c) for a, c in zip(steps, steps[1:])), np.zeros(3))
        bend[f] = _unit(b) if np.linalg.norm(b) > 1e-3 * size * size else None     # nearly straight: None
    known = [bend[f] for f in FINGERS if f != "thumb" and bend[f] is not None]
    if not known:
        raise GripError("its fingers are straight at rest, so which way they curl can't be told")
    for f in FINGERS:
        if bend[f] is None:
            guess = _unit(sum(known, np.zeros(3)))
            bend[f] = _unit(guess - along[f] * float(guess @ along[f]))
            if not bend[f].any():
                raise GripError(f"which way the {f} curls can't be told")
    return bend


def local_axis(rest_matrix, axis) -> np.ndarray:
    """A direction of the armature's space (`axis`) in a joint's own frame, given its rest matrix there (4x4 or
    3x3, the frame in its columns; a scale in it is left out)."""
    r = np.asarray(rest_matrix, np.float64)[:3, :3]
    r = r / np.maximum(np.linalg.norm(r, axis=0), 1e-12)
    return _unit(np.linalg.solve(r, np.asarray(axis, np.float64)))


def rotation(axis, radians: float) -> np.ndarray:
    """(3, 3) a turn of `radians` about a unit axis (right hand)."""
    x, y, z = _unit(axis)
    c, s = math.cos(radians), math.sin(radians)
    t = 1.0 - c
    return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                     [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                     [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])


def twist(quaternion, axis) -> float:
    """The angle (radians, -pi to pi) a rotation (w, x, y, z) turns about a unit axis: its twist about it."""
    w, x, y, z = (float(v) for v in quaternion)
    a = _unit(axis)
    angle = 2.0 * math.atan2(x * a[0] + y * a[1] + z * a[2], w)
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


# ------------------------------------------------------------------------------------------------ the skin


def weighted_points(points, weights, matrices, groups, n_joints: int) -> np.ndarray:
    """(V, n_joints + 1, 4) each vertex split into weighted points, one per chain joint (1 to n_joints) and one
    (0) for the bones under none of them.

    points (V, 3): the vertices as the armature shows them now. weights (V, B): each vertex's weight for each bone
    (normalised here, as the Armature modifier does; a vertex with none keeps its place, in share 0). matrices
    (B, 4, 4): each bone's skinning matrix now (its pose matrix times its rest matrix inverted, in the space of
    `points`). groups (B,): the chain joint (1 to n_joints) the bone hangs from deepest, or 0.

    A weighted point is (x, y, z, w): w the share, xyz that share of the vertex's rest point skinned by its bones.
    The points of a vertex add up to it, its shares to 1."""
    p = np.asarray(points, np.float64).reshape(-1, 3)
    w = np.asarray(weights, np.float64).reshape(len(p), -1)
    m = np.asarray(matrices, np.float64).reshape(-1, 4, 4)
    g = np.asarray(groups, np.int64).reshape(-1)
    total = w.sum(1, keepdims=True)
    bare = total[:, 0] <= 0.0
    w = np.where(total > 0, w / np.where(total > 0, total, 1.0), 0.0)
    blend = np.einsum("vb,bij->vij", w, m)
    blend[bare] = np.eye(4)
    rest = np.linalg.solve(blend, np.concatenate([p, np.ones((len(p), 1))], 1)[..., None])[..., 0]   # (V, 4)
    out = np.zeros((len(p), n_joints + 1, 4))
    for k in range(n_joints + 1):
        mine = g == k
        if mine.any():
            out[:, k] = np.einsum("vb,bij,vj->vi", w[:, mine], m[mine], rest)
    out[bare, 0] = np.concatenate([p[bare], np.ones((int(bare.sum()), 1))], 1)
    return out


@dataclass
class Finger:
    """One finger's chain and skin, in one space (the world's).

    frames (n, 4, 4): each chain joint's matrix now (its pose, from the root down). axes (n, 3): each joint's curl
    axis in its own frame. points (V, n + 1, 4): the finger's vertices as weighted points (weighted_points).
    limits (n,): how far each joint may still curl, in radians (0 for a joint at its limit, or not to close).
    opens (n,): how far each may open to get out of the prop, in radians (0 or less; none by default)."""
    frames: np.ndarray
    axes: np.ndarray
    points: np.ndarray
    limits: np.ndarray
    opens: np.ndarray = None

    def __post_init__(self):
        self.frames = np.asarray(self.frames, np.float64).reshape(-1, 4, 4)
        self.axes = np.asarray(self.axes, np.float64).reshape(-1, 3)
        self.points = np.asarray(self.points, np.float64)
        self.limits = np.maximum(np.asarray(self.limits, np.float64).reshape(-1), 0.0)
        n = len(self.frames)
        self.opens = np.zeros(n) if self.opens is None else np.minimum(np.asarray(self.opens, np.float64), 0.0)
        share = self.points[:, :, 3]
        moved = np.cumsum(share[:, :0:-1], axis=1)[:, ::-1]        # (V, n): the share joint k and those after move
        self.segment = np.full(len(self.points), -1)
        for k in range(n):
            self.segment[moved[:, k] >= SEGMENT_SHARE] = k
        self.moved = moved

    @property
    def joints(self) -> int:
        return len(self.frames)

    def transforms(self, angles) -> np.ndarray:
        """(n, 4, 4) what turning the joints by `angles` (radians about their axes, from now) does to what hangs
        from each one: the turns of its joint and of those before it, in the order the armature makes them."""
        out, total = [], np.eye(4)
        for k in range(self.joints):
            turn = np.eye(4)
            turn[:3, :3] = rotation(self.axes[k], float(angles[k]))
            total = total @ self.frames[k] @ turn @ np.linalg.inv(self.frames[k])
            out.append(total.copy())
        return np.array(out)

    def at(self, angles, rows=None) -> np.ndarray:
        """(V, 3) the vertices (or those of `rows`) with the joints turned by `angles`."""
        pts = self.points if rows is None else self.points[rows]
        d = self.transforms(angles)
        out = pts[:, 0, :3].copy()
        for k in range(self.joints):
            out += pts[:, k + 1, :3] @ d[k][:3, :3].T + pts[:, k + 1, 3:4] * d[k][:3, 3]
        return out

    def speed(self, angles, rates, rows=None) -> np.ndarray:
        """(V,) at most how fast each vertex (of `rows`) moves when each joint turns at `rates` (radians per unit):
        the sum, over the joints, of the rate times the distance from the joint of each share it moves."""
        pts = self.points if rows is None else self.points[rows]
        d = self.transforms(angles)
        pivots = [self.frames[0][:3, 3]] + [(d[k - 1] @ self.frames[k][:, 3])[:3] for k in range(1, self.joints)]
        placed = [pts[:, j + 1, :3] @ d[j][:3, :3].T + pts[:, j + 1, 3:4] * d[j][:3, 3] for j in range(self.joints)]
        out = np.zeros(len(pts))
        for k in range(self.joints):
            if rates[k] != 0.0:
                out += abs(rates[k]) * sum(np.linalg.norm(placed[j] - pts[:, j + 1, 3:4] * pivots[k], axis=1)
                                           for j in range(k, self.joints))
        return out


@dataclass
class Closed:
    """How a finger closed: the angle each joint turned (radians, from where it was), each touch, whether it had to
    open first (it was closer to the prop than the gap) or was left in the prop (it couldn't get out), how many steps
    it took."""
    angles: np.ndarray
    touched: list = field(default_factory=list)     # (joint, vertex row) of each touch, in order
    opened: bool = False
    inside: bool = False
    steps: int = 0
    gap: float = math.inf       # the nearest vertex's clearance past the gap at the end (inf: none checked)


def close(finger: Finger, distance, gap: float, unit_mm: float = 1.0) -> Closed:
    """Close the finger until it touches the prop `gap` away, or its joints reach their limits. A finger closer to
    the prop than the gap first opens, as far as its `opens` let it, until it is the gap away; if it can't, it is
    left as it is (`inside`).

    `distance(points)` gives the signed distance of world points to the prop (negative inside it; where the inside
    can't be told, the distance itself). `gap` and the distances are in world units; `unit_mm` is mm per unit (for
    TOUCH_MM, STEP_MM and MIN_STEP_MM)."""
    n = finger.joints
    angles = np.zeros(n)
    out = Closed(angles)
    touch, step_max, step_min = (x / unit_mm for x in (TOUCH_MM, STEP_MM, MIN_STEP_MM))
    first = 0                                   # joints before this one have stopped
    rows = np.flatnonzero(finger.segment >= 0)
    if not len(rows):
        return out
    if (distance(finger.at(angles, rows)) - gap).min() < -touch:
        out.opened = True
        u = _open(finger, distance, gap, rows, touch, step_max)
        if u is None:                           # it can't get out: left as it is
            out.inside = True
            out.gap = float((distance(finger.at(angles, rows)) - gap).min())
            return out
        angles[:] = u * finger.opens
    while first < n and out.steps < MAX_STEPS:
        mine = rows[finger.segment[rows] >= first]
        if not len(mine):
            break
        rates = np.where(np.arange(n) >= first, finger.limits - angles, 0.0)
        if not (rates > 1e-9).any():
            break
        clear = distance(finger.at(angles, mine)) - gap
        out.gap = float(clear.min())
        if clear.min() <= touch:                # touching: this segment and those before it stop
            i = int(np.argmin(clear))
            out.touched.append((int(finger.segment[mine[i]]), int(mine[i])))
            first = int(finger.segment[mine[i]]) + 1
            continue
        speed = np.maximum(finger.speed(angles, rates, mine), 1e-12)
        du = float(min(np.min(0.9 * clear / speed), step_max / speed.max()))
        du = min(max(du, step_min / speed.max()), 1.0)
        out.steps += 1
        nxt = angles + du * rates
        after = distance(finger.at(nxt, mine)) - gap
        if after.min() < -touch:                # past the gap: halve back to the touch
            lo, hi = 0.0, du
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                c = distance(finger.at(angles + mid * rates, mine)) - gap
                if c.min() < -touch:
                    hi = mid
                elif c.min() <= touch:
                    lo = mid
                    break
                else:
                    lo = mid
            nxt = angles + lo * rates
        angles[:] = nxt
    out.gap = float((distance(finger.at(angles, rows)) - gap).min())
    return out


def _open(finger: Finger, distance, gap: float, rows, touch: float, step: float):
    """The least share u (0 to 1) of its `opens` that takes the finger the gap away from the prop (no vertex of
    `rows` closer), or None if even all of it doesn't. Its joints open together, in steps that move no vertex more
    than `step`; the first clear step is halved back toward the last one that wasn't."""
    rates = finger.opens
    if not (rates < 0).any():
        return None
    u, last = 0.0, 0.0
    while u < 1.0:
        speed = float(finger.speed(rates * u, rates, rows).max())
        u = min(u + (step / speed if speed > 0 else 1.0), 1.0)
        if (distance(finger.at(rates * u, rows)) - gap).min() >= -touch:
            lo, hi = last, u
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                if (distance(finger.at(rates * mid, rows)) - gap).min() >= -touch:
                    hi = mid
                else:
                    lo = mid
            return hi
        last = u
    return None

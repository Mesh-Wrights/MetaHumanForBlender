"""Hand Shape: longer or shorter fingers, bigger knuckles, thicker fingers, a wider or longer palm (numpy only).

A hand is found by the joint names every MetaHuman body has (find_hand): the hand, a metacarpal for each finger, and
three segment joints a digit (thumb_01 to _03, index_01 to _03...). The thumb's first segment is its metacarpal.

The skin goes the way of the joints it is skinned to (reshape), as a rig would move it, so it bends at the joints:
- the palm (the hand joint, the metacarpals, thumb_01 and their helpers) is scaled from the wrist: along the hand
  (Palm Length) and across it (Palm Width, which comes in over the first part of the palm, PALM_RAMP, so the wrist
  stays as it is);
- each segment of a digit is scaled along its own axis from its base joint (Finger Length, Thumb Length), so the
  knuckles stay at the joints, and around its axis (Finger Thickness), and carried to where its base joint went;
- a knuckle (each segment's base joint, but the thumb's first) swells or shrinks around the digit's axis (Knuckle
  Size), over a short stretch of the digit (KNUCKLE_REACH) and only on the digit's own skin.
Thickness and knuckles push the skin between two fingers both ways; on a mesh, what they add is smoothed a little,
so it doesn't fold there (reshape).
A segment's axis runs to the next joint; the last one's is the joint's own X axis (a MetaHuman joint points its X
along its bone). The joints themselves go where the scale takes them (new_joints); orientations don't change.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace

import numpy as np

FINGERS = ("index", "middle", "ring", "pinky")
DIGITS = ("thumb", *FINGERS)
SIDES = ("l", "r")
PALM_RAMP = 0.6         # Palm Width comes in over this share of the palm, from the wrist
KNUCKLE_REACH = 0.3     # how far along a digit a knuckle reaches, as a share of its shorter segment next to it
KNUCKLE_SKIN = 1.25     # a knuckle swells the skin up to this many times its digit's radius from the axis, then fades
KNUCKLE_FADE = 0.75     # ... to nothing over this many radii more
SMOOTH_STEPS = 4        # how often what Knuckle Size and Finger Thickness add is smoothed over the skin (reshape)
TIP_SHARE = 1.0         # the last segment's length (for its knuckle's reach), as a share of the segment before it


@dataclass
class Shape:
    """Each value scales what it says; 1 keeps it."""
    finger_length: float = 1.0          # the four fingers
    index_length: float = 1.0           # one finger, on top of Finger Length
    middle_length: float = 1.0
    ring_length: float = 1.0
    pinky_length: float = 1.0
    thumb_length: float = 1.0
    knuckle_size: float = 1.0
    finger_thickness: float = 1.0
    palm_width: float = 1.0
    palm_length: float = 1.0

    def neutral(self, tol: float = 1e-6) -> bool:
        return all(abs(v - 1.0) <= tol for v in asdict(self).values())

    def length(self, digit: str) -> float:
        """How much longer a digit's segments get."""
        if digit == "thumb":
            return self.thumb_length
        return self.finger_length * getattr(self, f"{digit}_length")

    @classmethod
    def of(cls, values) -> "Shape":
        """A Shape from a mapping that has some of its fields (others are 1)."""
        return cls(**{f.name: float(values[f.name]) for f in fields(cls) if f.name in values})


FIELDS = tuple(f.name for f in fields(Shape))


@dataclass
class Hand:
    side: str
    hand: int                           # the hand joint's index
    palm: list[int]                     # the joints whose skin follows the palm: hand, metacarpals, thumb_01
    segments: list[int]                 # the digit segments' base joints, each after the one it hangs from
    digit: dict[int, str]               # segment joint -> its digit
    before: dict[int, int]              # segment joint -> the joint its skin hangs from (a palm joint or a segment)
    axis: dict[int, np.ndarray]         # segment joint -> its unit axis
    size: dict[int, float]              # segment joint -> its length (the last one: TIP_SHARE of the one before)
    owner: np.ndarray                   # (J,) the column (index into columns) of the joint each joint's skin follows
    columns: list[int]                  # palm joints, then segments
    at: np.ndarray                      # (J, 3) where the joints are, before the change
    long: np.ndarray                    # unit vector from the wrist to the middle finger's knuckle
    across: np.ndarray                  # unit vector across the palm, towards the index finger
    palm_size: float                    # from the wrist to the middle finger's knuckle, along `long`

    @property
    def joints(self) -> list[int]:
        """The joints that make this hand's shape: palm joints and segments."""
        return self.palm + self.segments


def hand_joint_names(side: str) -> list[str]:
    """The names of the joints a hand is found by (find_hand), hand first."""
    out = [f"hand_{side}", f"thumb_01_{side}"] + [f"{f}_metacarpal_{side}" for f in FINGERS]
    out += [f"thumb_0{k}_{side}" for k in (2, 3)] + [f"{f}_0{k}_{side}" for f in FINGERS for k in (1, 2, 3)]
    return out


def find_hand(names, parents, at, x_axes, side: str) -> Hand | None:
    """One hand of a MetaHuman body: `names`, `parents` its joints', `at` (J, 3) where they are and `x_axes` (J, 3)
    their X axes, in DNA space. None when a joint is missing or hangs from another than a MetaHuman hand's."""
    index = {n: j for j, n in enumerate(names)}
    parents = np.asarray(parents, np.int64)
    at = np.asarray(at, np.float64)
    need = hand_joint_names(side)
    if any(n not in index for n in need):
        return None
    h = index[f"hand_{side}"]
    palm = [h, index[f"thumb_01_{side}"]] + [index[f"{f}_metacarpal_{side}"] for f in FINGERS]
    chains = {"thumb": [index[f"thumb_01_{side}"]] + [index[f"thumb_0{k}_{side}"] for k in (2, 3)]}
    chains.update({f: [index[f"{f}_metacarpal_{side}"]] + [index[f"{f}_0{k}_{side}"] for k in (1, 2, 3)]
                   for f in FINGERS})
    if any(int(parents[p]) != h for p in palm[1:]):
        return None
    segments, digit, before, axis, size = [], {}, {}, {}, {}
    for f, chain in chains.items():
        for a, b in zip(chain, chain[1:]):
            if int(parents[b]) != a:
                return None
        for k, j in enumerate(chain[1:], 1):
            segments.append(j)
            digit[j], before[j] = f, chain[k - 1]
            if k + 1 < len(chain):
                step = at[chain[k + 1]] - at[j]
            else:                                           # the last: its own X axis, the way the digit goes
                step = np.asarray(x_axes[j], np.float64)
                if step @ (at[j] - at[chain[k - 1]]) < 0:
                    step = -step
                step = step / max(np.linalg.norm(step), 1e-30) * (TIP_SHARE * size[chain[k - 1]])
            size[j] = float(np.linalg.norm(step))
            if size[j] <= 0:
                return None
            axis[j] = step / size[j]
    columns = palm + segments
    column = {j: c for c, j in enumerate(columns)}
    owner = np.full(len(names), -1, np.int64)
    for j in range(len(names)):                             # a helper follows the hand joint it hangs from
        k, seen = j, 0
        while k not in column and int(parents[k]) != k and seen < len(names):
            k, seen = int(parents[k]), seen + 1
        if k in column:
            owner[j] = column[k]
    long = at[index[f"middle_01_{side}"]] - at[h]
    palm_size = float(np.linalg.norm(long))
    if palm_size <= 0:
        return None
    long = long / palm_size
    across = at[index[f"index_01_{side}"]] - at[index[f"pinky_01_{side}"]]
    across = across - long * (across @ long)
    if np.linalg.norm(across) <= 1e-9 * palm_size:
        return None
    return Hand(side, h, palm, segments, digit, before, axis, size, owner, columns, at, long,
                across / np.linalg.norm(across), palm_size)


def find_hands(names, parents, at, x_axes) -> dict[str, Hand]:
    """{side: Hand} of the hands a body has."""
    out = {s: find_hand(names, parents, at, x_axes, s) for s in SIDES}
    return {s: h for s, h in out.items() if h is not None}


def weights(hand: Hand, skin_joints, skin_weights, verts) -> np.ndarray:
    """(V, C) how much each vertex of `verts` follows each column of the hand (hand.columns), from a DNA mesh's skin
    (per vertex: joint indices, weights). What is left to 1 follows nothing of the hand."""
    out = np.zeros((len(verts), len(hand.columns)))
    for row, v in enumerate(verts):
        js = np.asarray(skin_joints[v], np.int64)
        if not len(js):
            continue
        cols = hand.owner[js]
        on = cols >= 0
        np.add.at(out[row], cols[on], np.asarray(skin_weights[v], np.float64)[on])
    return out


def hand_vertices(hand: Hand, skin_joints) -> np.ndarray:
    """The vertices skinned to any joint of the hand."""
    return np.array([v for v, js in enumerate(skin_joints) if len(js) and (hand.owner[np.asarray(js, np.int64)] >= 0)
                     .any()], np.intp)


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _palm(hand: Hand, shape: Shape, x: np.ndarray) -> np.ndarray:
    """Where the palm takes the points `x` (N, 3)."""
    d = x - hand.at[hand.hand]
    u, w = d @ hand.long, d @ hand.across
    ramp = _smooth(u / (PALM_RAMP * hand.palm_size))
    grow = (shape.palm_length - 1.0) * np.maximum(u, 0.0)
    wide = (shape.palm_width - 1.0) * ramp * w
    return x + grow[:, None] * hand.long + wide[:, None] * hand.across


def _bases(hand: Hand, shape: Shape) -> dict[int, np.ndarray]:
    """Where each segment's base joint goes."""
    out = {}
    for j in hand.segments:
        p = hand.before[j]
        if p in out:                                        # hangs from a segment: where it takes its end
            out[j] = _segment(hand, shape, p, out[p], hand.at[j][None])[0]
        else:
            out[j] = _palm(hand, shape, hand.at[j][None])[0]
    return out


def _segment(hand: Hand, shape: Shape, j: int, base: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Where segment `j` takes the points `x` (N, 3): along its axis from its base joint, scaled ahead of it, and
    around its axis, the thickness coming in over the knuckle behind it."""
    a = hand.axis[j]
    d = x - hand.at[j]
    along = d @ a
    across = d - along[:, None] * a
    reach = KNUCKLE_REACH * hand.size[j]
    thick = 1.0 + (shape.finger_thickness - 1.0) * _smooth(1.0 + along / reach)
    scaled = shape.length(hand.digit[j]) * np.maximum(along, 0.0) + np.minimum(along, 0.0)
    return base + scaled[:, None] * a + thick[:, None] * across


def _knuckles(hand: Hand, shape: Shape, x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The points `x` (N, 3) with the knuckles swollen (Knuckle Size): around each segment's base joint but the
    thumb's metacarpal, on the skin of the two parts that meet there (columns `w` (N, C))."""
    k = shape.knuckle_size - 1.0
    if abs(k) < 1e-9:
        return x
    out = x.copy()
    col = {j: c for c, j in enumerate(hand.columns)}
    for j in hand.segments:
        p = hand.before[j]
        a_in = hand.at[j] - hand.at[p]
        a = a_in / max(np.linalg.norm(a_in), 1e-30) + hand.axis[j]
        a = a / max(np.linalg.norm(a), 1e-30)
        reach = KNUCKLE_REACH * min(hand.size[j], float(np.linalg.norm(a_in)))
        on = w[:, col[j]] + (w[:, col[p]] if p in hand.digit else 0.0)   # not the palm's: the next knuckle's too
        some = np.flatnonzero(on > 1e-6)
        if not len(some):
            continue
        d = x[some] - hand.at[j]
        along = d @ a
        around = d - along[:, None] * a
        r = np.linalg.norm(around, axis=1)
        mine = (on[some] > 0.5) & (np.abs(along) < reach)
        if not mine.any():
            continue
        radius = float(np.median(r[mine]))
        if radius <= 0:
            continue
        near = np.exp(-(along / reach) ** 2) * (1.0 - _smooth((r / radius - KNUCKLE_SKIN) / KNUCKLE_FADE))
        out[some] += (k * np.minimum(on[some], 1.0) * near)[:, None] * around
    return out


def edges_among(tris, verts) -> np.ndarray:
    """(E, 2) the edges of a mesh's triangles (T, 3) between two of `verts`, as indexes into `verts`."""
    verts = np.asarray(verts, np.intp)
    tris = np.asarray(tris, np.intp)
    local = np.full(int(max(tris.max(initial=-1), verts.max(initial=-1))) + 1, -1, np.intp)
    local[verts] = np.arange(len(verts))
    e = local[np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])]
    e = e[(e >= 0).all(1)]
    return np.unique(np.sort(e, axis=1), axis=0) if len(e) else np.zeros((0, 2), np.intp)


def _smoothed(moves: np.ndarray, edges: np.ndarray, steps: int) -> np.ndarray:
    """Moves (N, 3) averaged with their neighbours' along `edges`, `steps` times, half and half."""
    count = np.maximum(np.bincount(edges.ravel(), minlength=len(moves)), 1).astype(np.float64)[:, None]
    for _ in range(steps):
        near = np.zeros_like(moves)
        np.add.at(near, edges[:, 0], moves[edges[:, 1]])
        np.add.at(near, edges[:, 1], moves[edges[:, 0]])
        moves = 0.5 * moves + 0.5 * near / count
    return moves


def reshape(hand: Hand, shape: Shape, x: np.ndarray, w: np.ndarray, edges: np.ndarray | None = None) -> np.ndarray:
    """(N, 3) where the points `x` (N, 3, as they were when the hand was found) go, skinned to the hand by `w` (N, C,
    weights()). A neutral shape gives them back as they are.
    `edges` (E, 2, edges_among): the points are a mesh's, and what Knuckle Size and Finger Thickness add is smoothed
    over it a little (SMOOTH_STEPS): between two fingers, or two knuckles, the skin is pushed both ways, and would
    fold where it changes sides."""
    x = np.asarray(x, np.float64)
    if shape.neutral() or not len(x):
        return x.copy()
    if edges is not None and len(edges) and (abs(shape.knuckle_size - 1.0) > 1e-9
                                             or abs(shape.finger_thickness - 1.0) > 1e-9):
        bare = replace(shape, knuckle_size=1.0, finger_thickness=1.0)
        under = reshape(hand, bare, x, w)
        return under + _smoothed(reshape(hand, shape, x, w) - under, np.asarray(edges, np.intp), SMOOTH_STEPS)
    x0 = _knuckles(hand, shape, x, w)
    rest = 1.0 - w.sum(1)
    out = x * rest[:, None]                                 # what doesn't follow the hand stays
    bases = _bases(hand, shape)
    for c, j in enumerate(hand.columns):
        some = np.flatnonzero(w[:, c] > 0)
        if not len(some):
            continue
        moved = _segment(hand, shape, j, bases[j], x0[some]) if j in bases else _palm(hand, shape, x0[some])
        out[some] += w[some, c, None] * moved
    return out


def new_joints(hand: Hand, shape: Shape) -> dict[int, np.ndarray]:
    """{joint: where it goes} for the hand's palm joints and segments."""
    out = {j: _palm(hand, shape, hand.at[j][None])[0] for j in hand.palm}
    out.update(_bases(hand, shape))
    return out


def matches(hand: Hand, shape: Shape, at: np.ndarray, tol: float) -> np.ndarray | None:
    """When the hand's joints `at` (J, 3) are where `shape` takes them (new_joints), the hand being moved as a whole:
    by how much (3,), else None. `tol`: how far off a joint may be, in DNA units."""
    want = new_joints(hand, shape)
    shift = np.asarray(at[hand.hand], np.float64) - want[hand.hand]
    off = max(float(np.linalg.norm(at[j] - want[j] - shift)) for j in want)
    return shift if off <= tol else None

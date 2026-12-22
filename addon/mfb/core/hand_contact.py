"""Hand Contact Check maths: where a character's fingers go into its face, its body, its other hand or a prop, how
deep, and at which frame. No bpy: the surface queries are in blender/hand_contact.py.

The hands are found on the LOD 0 body by its skin weights: a vertex is of the joint that weights it most. A vertex of
`hand_l` or a joint below it is of the left hand; its part is the finger of the first finger joint
(`<finger>_01` to `_03`) up from that joint, else the palm (the hand, the metacarpals, the wrist correctives).

Each hand is measured against the character's skin (the body and the head, welded at the neck seam, as the
Penetration Report reads it) without the forearm it belongs to: the vertices of `lowerarm_<side>` and every joint
below it (the twists, the wrist, the hand and its fingers). A hand always touches its own wrist, and its fingers
hardly reach their own forearm. The cut at the elbow is an open edge, where the side can't be told: a hand vertex
whose nearest point lies on it is nearest its own arm, so it is no contact (on_cut). One nearest any other open edge
of the skin or of a prop is counted apart (ambiguous), as the Penetration Report counts it. The fingers of one hand
are not checked against each other.

What a hand vertex goes into is what its nearest skin triangle is of: the head mesh is the face, a triangle with
two or three corners on the other hand is the other hand, any other is the body. Props are measured one by one.
Nothing here changes the animation: the check only reports.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from . import penetration as P

SIDES = ("left", "right")
SUFFIX = ("_l", "_r")
PARTS = ("palm", "thumb", "index", "middle", "ring", "pinky")
PALM = 0
FACE, BODY, OTHER_HAND, PROP = "face", "body", "other_hand", "prop"
KINDS = (FACE, BODY, OTHER_HAND, PROP)
MIN_DEPTH_MM = 0.5          # a finger less deep than this is resting on the skin, not in it
FULL_MM = 5.0               # the colours are red at this depth and deeper
_FINGER = re.compile(r"(thumb|index|middle|ring|pinky)_0[123]$")

PROP_REPORT = "mfb_hand_contacts"           # on the armature: the last check (a dict, see Contact.record)
COLOUR_ATTR = "MFB Hand Contact"
# On the body mesh: the name of the colour layer the check made there, a diagnostic that stays the check's however it
# is painted or edited: the next check removes it and Export to Unreal leaves it out.
PROP_COLOURS = "mfb_hand_contact_colours"


# ---------------------------------------------------------------- the hands on the body

def joint_parts(names, parents) -> tuple[np.ndarray, np.ndarray] | None:
    """((J,) the side whose forearm each joint is of: 0 left, 1 right, -1 none; (J,) its part of the hand (an index
    of PARTS), -1 when it isn't of a hand), or None when the joints have no `lowerarm_l` / `lowerarm_r` holding a
    `hand_l` / `hand_r`: not a MetaHuman body's."""
    names = list(names)
    parents = [int(p) for p in parents]
    index = {n: j for j, n in enumerate(names)}
    roots = []
    for s in SUFFIX:
        lower, hand = index.get("lowerarm" + s), index.get("hand" + s)
        if lower is None or hand is None or parents[hand] != lower:
            return None
        roots.append((lower, hand))
    side = np.full(len(names), -1, np.int64)
    part = np.full(len(names), -1, np.int64)
    for j in range(len(names)):
        chain, k, seen = [], j, set()
        while k not in seen:
            seen.add(k)
            chain.append(k)
            if parents[k] == k or parents[k] < 0:
                break
            k = parents[k]
        for s, (lower, hand) in enumerate(roots):
            if lower in chain:
                side[j] = s
            if hand in chain:
                upto = chain[:chain.index(hand)]           # the joints from j up to the hand, the hand left out
                finger = next((_FINGER.match(names[c][:-2]) for c in upto if _FINGER.match(names[c][:-2])), None)
                part[j] = PARTS.index(finger.group(1)) if finger else PALM
    return side, part


def most_weighted(joints, weights) -> np.ndarray:
    """(V,) the joint that weights each vertex most, -1 for a vertex no joint weights. joints, weights: (V, K)."""
    j = np.asarray(joints, np.int64).reshape(len(joints), -1)
    w = np.asarray(weights, np.float64).reshape(len(weights), -1)
    if not w.size:
        return np.full(len(j), -1, np.int64)
    k = np.argmax(w, axis=1)
    out = j[np.arange(len(j)), k]
    return np.where(w[np.arange(len(w)), k] > 0, out, -1)


@dataclass
class Hands:
    """The hands on the body: per body vertex, the side whose forearm it is of (-1 none) and its part of the hand
    (-1 none)."""
    arm: np.ndarray
    part: np.ndarray

    @classmethod
    def from_weights(cls, names, parents, most) -> Hands | None:
        parts = joint_parts(names, parents)
        if parts is None:
            return None
        js, jp = parts
        m = np.asarray(most, np.int64)
        ok = m >= 0
        arm = np.full(len(m), -1, np.int64)
        part = np.full(len(m), -1, np.int64)
        arm[ok], part[ok] = js[m[ok]], jp[m[ok]]
        return cls(arm, part)

    def vertices(self, side: int) -> np.ndarray:
        """The body vertices of one hand."""
        return np.flatnonzero((self.part >= 0) & (self.arm == side))


def surface_for(side: int, tris, arm, part, head_tri) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What one hand is measured against: (kept (K,) the triangles of the skin `tris` (T, 3) without the forearm of
    `side`; what each kept one is of (K,) indices of KINDS: FACE, BODY or OTHER_HAND; cut (P,) bool the points where
    the forearm was cut off). arm, part: (P,) per point of the skin (-1 for the head's points); head_tri: (T,) bool
    the head's triangles."""
    t = np.asarray(tris, np.int64).reshape(-1, 3)
    arm = np.asarray(arm, np.int64)
    part = np.asarray(part, np.int64)
    drop = (arm == side)[t].any(1)
    kept = np.flatnonzero(~drop)
    other = (part >= 0) & (arm == 1 - side)
    kind = np.where(np.asarray(head_tri, bool), KINDS.index(FACE),
                    np.where(other[t].sum(1) >= 2, KINDS.index(OTHER_HAND), KINDS.index(BODY)))
    cut = np.zeros(len(arm), bool)
    cut[t[drop].ravel()] = True
    used = np.zeros(len(arm), bool)
    used[t[kept].ravel()] = True
    return kept, kind[kept], cut & used


def on_cut(points, corners, nearest, cut) -> np.ndarray:
    """(N,) bool: whether each nearest point `nearest` (N, 3), on the triangle of corners `corners` (N, 3) (indices
    into `points`), lies on the cut (surface_for): at a cut corner, or on an edge between two. There the skin is open,
    as on an open edge (core.penetration.Skin.classify); elsewhere on such a triangle its side is told as anywhere."""
    c = np.asarray(corners, np.int64).reshape(-1, 3)
    if not len(c):
        return np.zeros(0, bool)
    tp = np.asarray(points, np.float64)[c]
    bary = P.barycentric(nearest, tp[:, 0], tp[:, 1], tp[:, 2])
    on = np.asarray(cut, bool)[c]
    at_vertex = bary > 1.0 - P.EDGE_BARY
    on_edge = (bary < P.EDGE_BARY) & ~at_vertex.any(1, keepdims=True)       # the edge opposite that corner
    edge_cut = on[:, [1, 2, 0]] & on[:, [2, 0, 1]]
    return (at_vertex & on).any(1) | (on_edge & edge_cut).any(1)


# ---------------------------------------------------------------- contacts

@dataclass
class Hit:
    """One part of one hand in one target at one frame: its vertices under the target's surface and their depths."""
    side: int
    part: int
    kind: str
    name: str                   # the prop's name; empty for the face, the body and the other hand
    vertices: np.ndarray        # body vertex indices
    depths: np.ndarray          # mm, > 0

    @property
    def depth(self) -> float:
        return float(self.depths.max())

    @property
    def key(self) -> tuple:
        return self.side, self.part, self.kind, self.name


def hits(side: int, vertices, parts, signed_mm, ambiguous, kinds, name: str = "",
         min_depth: float = MIN_DEPTH_MM, wanted=KINDS) -> tuple[list[Hit], np.ndarray]:
    """The hits of one hand's vertices `vertices` (N,) (their parts (N,), signed distances (N,) in mm, ambiguous
    (N,), what each is nearest: (N,) indices of KINDS, or one index for all) deeper than `min_depth`, of the kinds
    `wanted`. Also (N,) bool: the vertices as deep that can't be told (ambiguous)."""
    v = np.asarray(vertices, np.int64)
    s = np.asarray(signed_mm, np.float64)
    amb = np.asarray(ambiguous, bool)
    k = np.broadcast_to(np.asarray(kinds, np.int64), s.shape)
    deep = s < -max(float(min_depth), P.UNDER_MM)
    want = np.isin(k, [KINDS.index(w) for w in wanted])
    inside = deep & ~amb & want
    out = []
    p = np.asarray(parts, np.int64)
    for part in np.unique(p[inside]):
        for kind in np.unique(k[inside & (p == part)]):
            sel = inside & (p == part) & (k == kind)
            out.append(Hit(side, int(part), KINDS[int(kind)], name, v[sel], -s[sel]))
    return out, deep & amb & want


@dataclass
class Contact:
    """One part of one hand in one target over consecutive frames checked: the frames, and the deepest frame with
    its vertices and their depths."""
    side: int
    part: int
    kind: str
    name: str
    first: float
    last: float
    frame: float
    depth: float
    vertices: np.ndarray
    depths: np.ndarray
    frames: int = 1
    step: int = field(default=0, repr=False)        # the index of the last frame checked it was at

    def what(self) -> str:
        """'left index' / 'right palm'."""
        return f"{SIDES[self.side]} {PARTS[self.part]}"

    def into(self) -> str:
        if self.kind == FACE:
            return "the face"
        if self.kind == BODY:
            return "the body"
        if self.kind == OTHER_HAND:
            return f"the {SIDES[1 - self.side]} hand"
        return self.name

    def span(self) -> str:
        return f"{self.first:g}" if self.first == self.last else f"{self.first:g}-{self.last:g}"

    def line(self) -> str:
        text = f"{self.what().capitalize()} in {self.into()}: {self.depth:.1f} mm at frame {self.frame:g}"
        return text + (f" (frames {self.span()})" if self.first != self.last else "")

    def record(self) -> dict:
        """As plain values, to store on the armature."""
        return {"side": self.side, "part": self.part, "kind": self.kind, "name": self.name, "first": self.first,
                "last": self.last, "frame": self.frame, "depth": self.depth, "frames": self.frames,
                "vertices": [int(x) for x in self.vertices], "depths": [float(x) for x in self.depths]}

    @classmethod
    def from_record(cls, r) -> Contact:
        return cls(int(r["side"]), int(r["part"]), str(r["kind"]), str(r["name"]), float(r["first"]),
                   float(r["last"]), float(r["frame"]), float(r["depth"]), np.asarray(list(r["vertices"]), np.int64),
                   np.asarray(list(r["depths"]), np.float64), int(r["frames"]))


class Contacts:
    """The contacts over the frames checked, in order: a part of a hand in a target at consecutive frames checked
    (every `step` frames) is one contact; out of it for a frame or more, the next time is another."""

    def __init__(self):
        self.done: list[Contact] = []
        self.running: dict[tuple, Contact] = {}

    def add(self, step: int, frame: float, found) -> None:
        """The hits at the `step`-th frame checked, `frame` (one per part, hand and target: hits gives them so)."""
        for key, c in list(self.running.items()):
            if c.step < step - 1:
                self.done.append(self.running.pop(key))
        for h in found:
            c = self.running.get(h.key)
            if c is None:
                self.running[h.key] = Contact(h.side, h.part, h.kind, h.name, frame, frame, frame, h.depth,
                                              h.vertices, h.depths, 1, step)
                continue
            if c.step != step:
                c.last, c.frames, c.step = frame, c.frames + 1, step
            if h.depth > c.depth:
                c.frame, c.depth, c.vertices, c.depths = frame, h.depth, h.vertices, h.depths

    def result(self) -> list[Contact]:
        """Every contact, the deepest first (then by frame, hand and part)."""
        out = self.done + list(self.running.values())
        return sorted(out, key=lambda c: (-c.depth, c.first, c.side, c.part, c.kind, c.name))


def targets_text(kinds, props=()) -> str:
    """'the face, the body and Cup': what a check measured the hands against."""
    names = {FACE: "the face", BODY: "the body", OTHER_HAND: "the other hand"}
    out = [names[k] for k in KINDS if k in kinds and k != PROP] + (list(props) if PROP in kinds else [])
    return out[0] if len(out) == 1 else ", ".join(out[:-1]) + " and " + out[-1] if out else "nothing"


def summary(contacts, span: str, against: str) -> str:
    """The status line of a check over frames `span`, against `against` (targets_text)."""
    if not contacts:
        return f"No part of the hands goes into {against} (frame {span})"
    worst = contacts[0]
    hands = sorted({c.side for c in contacts})
    return (f"{len(contacts)} contact{'s' if len(contacts) != 1 else ''} of the "
            f"{' and '.join(SIDES[s] for s in hands)} hand{'s' if len(hands) > 1 else ''} (frame {span}); deepest: "
            f"{worst.line()}")


# ---------------------------------------------------------------- colours

def colours(n_vertices: int, vertices, depths, full_mm: float = FULL_MM) -> np.ndarray:
    """(V, 4) RGBA (float, linear) for the body: yellow to red on `vertices` by depth (red at `full_mm` and deeper),
    grey-blue elsewhere: the Penetration Report's colours."""
    signed = np.zeros(int(n_vertices))
    signed[np.asarray(vertices, np.int64)] = -np.asarray(depths, np.float64)
    return P.ramp(signed, np.zeros(int(n_vertices), bool), full_mm)


def owned_colours(me):
    """The colour layer the check made on a mesh (bpy Mesh, or anything shaped like one), or None: the point float
    colour layer its record names. A layer of that name and another kind is someone else's."""
    name = me.get(PROP_COLOURS)
    attr = me.color_attributes.get(name) if name else None
    if attr is None or attr.domain != "POINT" or attr.data_type != "FLOAT_COLOR":
        return None
    return attr

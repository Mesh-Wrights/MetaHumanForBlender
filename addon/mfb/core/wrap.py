"""Wrap maths: give the MetaHuman head the shape of a head of any topology, guided by landmarks.

The head keeps its own vertices and faces; only its points move:
1. the landmarks placed on the source say where the head's own go. The edges of the eyelids and of the lips are
   followed as lines: the clicks on one give a curve, and the head's vertices along it are spread over that curve;
2. a smooth warp of space (a thin plate spline) takes the whole head there, the inside of the mouth, the back of the
   lids and the nostrils included;
3. the outside is then pulled onto the source's surface, less and less stiffly, the landmarks holding.
The neck seam never moves, and the pull fades in above it.

Every MetaHuman head shares one topology and one UV layout, so the head's landmarks are given here by their UVs.
No bpy: the caller gives the source's surface as a function (blender/wrap.py).
"""
from __future__ import annotations

from collections import namedtuple
from itertools import combinations

import numpy as np

from .expression import boundary_loops, lod_transfer, same_place
from .riglogic import RigLogic
from .skeleton import euler_to_matrix, local_matrices, world_matrices

Landmark = namedtuple("Landmark", "key label uv needed")        # uv: None for a point along a line (_LINES)
Line = namedtuple("Line", "loop side start mids end")           # keys of its landmarks, from `start` to `end`


def _eye(s: str, side: str, u) -> list[Landmark]:
    return [Landmark(f"eye_in_{s}", f"{side} eye: inner corner", (u(0.5717), 0.6171), True),
            *(Landmark(f"lid_up_{s}{i}", f"{side} eye: edge of the upper lid, {w}", None, True)
              for i, w in enumerate(("inner side", "middle", "outer side"))),
            Landmark(f"eye_out_{s}", f"{side} eye: outer corner", (u(0.6683), 0.6203), True),
            *(Landmark(f"lid_low_{s}{i}", f"{side} eye: edge of the lower lid, {w}", None, True)
              for i, w in enumerate(("inner side", "middle", "outer side")))]


def _left(u):
    return u


def _right(u):
    return 1.0 - u


# In the order they are asked for. Left and right are the character's.
LANDMARKS = (
    Landmark("nose_tip", "Tip of the nose", (0.5, 0.5266), True),
    Landmark("nose_bridge", "Bridge of the nose, between the eyes", (0.5, 0.6505), True),
    Landmark("chin", "Front of the chin", (0.5, 0.3372), True),
    *_eye("l", "Left", _left),
    *_eye("r", "Right", _right),
    Landmark("mouth_l", "Mouth: left corner", (0.5856, 0.4145), True),
    Landmark("mouth_r", "Mouth: right corner", (0.4144, 0.4145), True),
    Landmark("line_up_l", "Line between the lips: halfway to the left corner", None, True),
    Landmark("line_up_c", "Line between the lips: middle", None, True),
    Landmark("line_up_r", "Line between the lips: halfway to the right corner", None, True),
    Landmark("line_low_l", "Open mouth only, edge of the lower lip: left half", None, False),
    Landmark("line_low_c", "Open mouth only, edge of the lower lip: middle", None, False),
    Landmark("line_low_r", "Open mouth only, edge of the lower lip: right half", None, False),
    Landmark("lip_up_l", "Upper lip, its border with the skin: left peak", None, True),
    Landmark("lip_up_c", "Upper lip, its border with the skin: dip in the middle", None, True),
    Landmark("lip_up_r", "Upper lip, its border with the skin: right peak", None, True),
    Landmark("lip_low_l", "Lower lip, its border with the skin: left half", None, True),
    Landmark("lip_low_c", "Lower lip, its border with the skin: middle", None, True),
    Landmark("lip_low_r", "Lower lip, its border with the skin: right half", None, True),
    Landmark("nose_base", "Base of the nose, where it meets the upper lip", (0.5, 0.4858), False),
    Landmark("wing_l", "Left wing of the nose: widest point", (0.5713, 0.5096), False),
    Landmark("wing_r", "Right wing of the nose: widest point", (0.4287, 0.5096), False),
    Landmark("nostril_front_l", "Left nostril: front of its rim", (0.5251, 0.5041), False),
    Landmark("nostril_back_l", "Left nostril: back of its rim", (0.5560, 0.4908), False),
    Landmark("nostril_front_r", "Right nostril: front of its rim", (0.4749, 0.5041), False),
    Landmark("nostril_back_r", "Right nostril: back of its rim", (0.4440, 0.4908), False),
    Landmark("ear_top_l", "Left ear: top", (0.8575, 0.6168), False),
    Landmark("ear_back_l", "Left ear: rearmost point", (0.8848, 0.5622), False),
    Landmark("ear_lobe_l", "Left ear: bottom of the lobe", (0.8413, 0.4529), False),
    Landmark("ear_top_r", "Right ear: top", (0.1425, 0.6168), False),
    Landmark("ear_back_r", "Right ear: rearmost point", (0.1152, 0.5622), False),
    Landmark("ear_lobe_r", "Right ear: bottom of the lobe", (0.1587, 0.4529), False),
)
KEYS = tuple(m.key for m in LANDMARKS)
NEEDED = tuple(m.key for m in LANDMARKS if m.needed)

# Closed edge loops of the head, each told by the UVs of two neighbouring vertices
_LOOPS = {
    "lid_l": ((0.6157, 0.6277), (0.6206, 0.6277)), "lid_r": ((0.3843, 0.6277), (0.3794, 0.6277)),
    "line": ((0.5, 0.4234), (0.5035, 0.4235)), "lip": ((0.5, 0.4523), (0.5047, 0.4526)),
    "nostril_l": ((0.5522, 0.5047), (0.5538, 0.5026)), "nostril_r": ((0.4478, 0.5047), (0.4462, 0.5026)),
}
_LINES = {
    **{f"lid_up_{s}": Line(f"lid_{s}", "upper", f"eye_in_{s}", tuple(f"lid_up_{s}{i}" for i in range(3)), f"eye_out_{s}")
       for s in "lr"},
    **{f"lid_low_{s}": Line(f"lid_{s}", "lower", f"eye_in_{s}", tuple(f"lid_low_{s}{i}" for i in range(3)),
                            f"eye_out_{s}") for s in "lr"},
    **{f"{name}_{s}": Line(loop, side, f"mouth_{s}", (f"{name}_{s}",), f"{name}_c")
       for s in "lr" for name, loop, side in (("line_up", "line", "upper"), ("line_low", "line", "lower"),
                                              ("lip_up", "lip", "upper"), ("lip_low", "lip", "lower"))},
}
# The edges of each eye and of the mouth, from the top one down: their landmarks from corner to corner
_EDGES = (*(tuple((_LINES[f"{e}_{s}"].start, *_LINES[f"{e}_{s}"].mids, _LINES[f"{e}_{s}"].end)
                  for e in ("lid_up", "lid_low")) for s in "lr"),
          tuple(("mouth_r", f"{e}_r", f"{e}_c", f"{e}_l", "mouth_l") for e in ("lip_up", "line_up", "line_low", "lip_low")))
LOWER_LIP = ("line_low_l", "line_low_c", "line_low_r")       # placed all three, or none: the mouth is closed then
# lips further apart at rest than this share of the face's height (see opening) are an open mouth: the archetype, heads
# MetaHuman Creator made and some reshaped since have 0.6 to 1.5 %
AT_REST = 0.016
UV_TOL = 1e-3           # a head's vertex further than this from a landmark's UV isn't it: another UV layout


class NotAHead(ValueError):
    """The mesh isn't a MetaHuman head's LOD 0: its landmarks can't be found on it."""


class Head:
    """What the wrap reads on a MetaHuman head's LOD 0 mesh (a DNA mesh): the vertex of each landmark, the vertices
    along each line, the vertices outside (not in the mouth, the nostrils nor behind the lids) and the neck seam."""

    def __init__(self, mesh):
        lp = np.asarray(mesh.layout_positions, np.intp)
        if any(len(f) != 4 for f in mesh.faces):
            raise NotAHead("its faces aren't all quads")
        self.faces = lp[np.asarray(mesh.faces, np.intp)]
        self.count = n = len(mesh.positions)
        self.uv = np.full((n, 2), np.inf)
        self.uv[lp] = np.asarray(mesh.uvs, np.float64)[np.asarray(mesh.layout_uvs, np.intp)]
        a = np.concatenate([self.faces[:, i] for i in range(4)])
        b = np.concatenate([self.faces[:, (i + 1) % 4] for i in range(4)])
        self.edges = np.unique(np.sort(np.stack([a, b], 1), axis=1), axis=0)
        self._around = _neighbours(n, self.faces)
        self.loops = {k: self._loop(*uvs) for k, uvs in _LOOPS.items()}
        self.lines = {k: self._line(v) for k, v in _LINES.items()}
        self.vertex = {m.key: self._at(m.uv) for m in LANDMARKS if m.uv is not None}
        self.seam = np.concatenate(boundary_loops(mesh.faces, lp) or [np.zeros(0, np.intp)])
        self.outside = self._outside()

    def _at(self, uv) -> int:
        d = np.abs(self.uv - uv).max(1)
        i = int(d.argmin())
        if d[i] > UV_TOL:
            raise NotAHead(f"no vertex at UV ({uv[0]:.3f}, {uv[1]:.3f})")
        return i

    def _loop(self, uv_a, uv_b) -> np.ndarray:
        """The closed edge loop through two neighbouring vertices: straight on at each vertex, across its 4 edges."""
        a, b = self._at(uv_a), self._at(uv_b)
        if b not in self._around[a]:
            raise NotAHead(f"no edge at UV ({uv_a[0]:.3f}, {uv_a[1]:.3f})")
        out = [a, b]
        while len(out) <= 400:
            near = self._around[out[-1]]
            if len(near) != 4:
                break
            # the edge facing the one it came by: the neighbour sharing no face with the previous vertex
            ahead = [c for c, faces in near.items() if c != out[-2] and not faces & near[out[-2]]]
            if len(ahead) != 1:
                break
            if ahead[0] == out[0]:
                return np.array(out, np.intp)
            out.append(ahead[0])
        raise NotAHead(f"no closed edge loop at UV ({uv_a[0]:.3f}, {uv_a[1]:.3f})")

    def _line(self, line: Line) -> np.ndarray:
        """The vertices along a line, from its first landmark's side to its last's."""
        loop = self.loops[line.loop]
        u, v = self.uv[loop, 0], self.uv[loop, 1]
        lo, hi, n = int(u.argmin()), int(u.argmax()), len(loop)
        one = loop[(lo + np.arange((hi - lo) % n + 1)) % n]                 # both halves, by increasing u
        two = loop[(lo - np.arange((lo - hi) % n + 1)) % n]
        upper = one if self.uv[one, 1].mean() > self.uv[two, 1].mean() else two
        half = upper if line.side == "upper" else (two if upper is one else one)
        left = not line.start.endswith("_r")                                # the character's left has the higher u
        if line.start.startswith("eye"):
            return half if left else half[::-1]                             # inner corner first
        mid = int(np.abs(self.uv[half, 0] - 0.5).argmin())                  # from the corner to the middle
        half = half[mid:][::-1] if left else half[:mid + 1]
        corner = self._at(next(m.uv for m in LANDMARKS if m.key == line.start))
        return half if half[0] == corner else np.concatenate([[corner], half])

    def _outside(self) -> np.ndarray:
        wall = np.zeros(self.count, bool)
        for k in ("lid_l", "lid_r", "line", "nostril_l", "nostril_r"):
            wall[self.loops[k]] = True
        e = self.edges[~wall[self.edges].any(1)]
        label = np.arange(self.count)
        while True:
            new = label.copy()
            np.minimum.at(new, e[:, 0], label[e[:, 1]])
            np.minimum.at(new, e[:, 1], new[e[:, 0]])
            new = new[new]
            if (new == label).all():
                break
            label = new
        label[wall] = -1
        main = np.bincount(label[label >= 0]).argmax()
        return (label == main) | wall

    def size(self, points: np.ndarray) -> float:
        """The face's height, from the bridge of the nose to the chin: what distances on the head compare with."""
        return float(np.linalg.norm(points[self.vertex["nose_bridge"]] - points[self.vertex["chin"]]))

    def shown(self, points: np.ndarray) -> dict[str, np.ndarray]:
        """Where each landmark is on the head, whose vertices are `points`: on a line, at its place along it."""
        out = {k: points[i] for k, i in self.vertex.items()}
        for k, line in _LINES.items():
            chain = points[self.lines[k]]
            t = _along(chain)
            for i, key in enumerate(line.mids):
                out[key] = _at_length(chain, t, [(i + 1) / (len(line.mids) + 1)])[0]
            if line.end not in out:
                out[line.end] = chain[-1]
        return out


def _neighbours(count: int, quads: np.ndarray) -> list[dict[int, set]]:
    """Per vertex, its neighbours along an edge and the faces on that edge."""
    out: list[dict[int, set]] = [{} for _ in range(count)]
    for f, q in enumerate(quads.tolist()):
        for a, b in zip(q, q[1:] + q[:1]):
            out[a].setdefault(b, set()).add(f)
            out[b].setdefault(a, set()).add(f)
    return out


# --------------------------------------------------------------------------- lines


def _along(points: np.ndarray) -> np.ndarray:
    """How far along a polyline each of its points is, from 0 to 1."""
    t = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    return t / t[-1] if t[-1] > 0 else np.linspace(0.0, 1.0, len(points))


def _at_length(points: np.ndarray, t: np.ndarray, where) -> np.ndarray:
    return np.stack([np.interp(where, t, points[:, k]) for k in range(3)], axis=1)


def curve(points: np.ndarray, samples: int = 16) -> np.ndarray:
    """A smooth curve through points (a centripetal Catmull-Rom spline), `samples` points per span. Its first and last
    spans keep the bend of the points next to them."""
    p = np.asarray(points, np.float64)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-9])
    p = p[keep]
    if len(p) < 3:
        return _at_length(p, _along(p), np.linspace(0, 1, samples + 1)) if len(p) == 2 else p

    def before(a, b, c):                # the parabola through three points, as far before `a` as `b` is after it
        s, t = (np.sqrt(np.linalg.norm(b - a)), np.sqrt(np.linalg.norm(b - a)) + np.sqrt(np.linalg.norm(c - b)))
        bend = 2 * s * s * ((c - a) / t - (b - a) / s) / (t - s)
        return 2 * a - b + bend * min(1.0, 0.8 * s * s / max(np.linalg.norm(bend), 1e-300))  # never back onto `a`
    p = np.concatenate([[before(*p[:3])], p, [before(*p[:-4:-1])]])
    out = []
    for i in range(1, len(p) - 2):
        q = p[i - 1:i + 3]
        t = np.concatenate([[0.0], np.cumsum(np.sqrt(np.linalg.norm(np.diff(q, axis=0), axis=1)))])
        x = np.linspace(t[1], t[2], samples, endpoint=False)[:, None]

        def mix(a, b, i, j):
            return ((t[j] - x) * a + (x - t[i]) * b) / (t[j] - t[i])
        a1, a2, a3 = mix(q[0], q[1], 0, 1), mix(q[1], q[2], 1, 2), mix(q[2], q[3], 2, 3)
        out.append(mix(mix(a1, a2, 0, 2), mix(a2, a3, 1, 3), 1, 2))
    return np.concatenate([*out, p[-2:-1]])


def targets(head: Head, points: np.ndarray, placed: dict, surface) -> tuple[np.ndarray, np.ndarray]:
    """(head vertices, where they go) for the landmarks `placed` on the source ({key: point}). Along a line, the
    vertices keep their spacing, and the line its own shape between its landmarks: the curve through the placed ones
    (`curve`) gives where it runs, and each vertex keeps how far it is from the curve through the head's own
    landmarks there, scaled as the line is and turned as the landmarks of the eyes and the mouth are, all together:
    landmarks placed where the head has them move nothing (#101), nor do those of the head turned, scaled and moved
    anything but with it, and a landmark elsewhere (an ear's) doesn't turn them. The lower lip of a closed mouth (its
    edge not placed) goes with the upper lip's line, as far off it as it is on the head: at rest the two edges of a
    MetaHuman are up to about 1 mm apart (#254). On a head whose own mouth is open (AT_REST), it goes onto that line."""
    goal: dict[int, np.ndarray] = {}
    made: dict[str, tuple[np.ndarray, np.ndarray, tuple[float, float]]] = {}
    closed = not set(LOWER_LIP) <= set(placed)
    shown = head.shown(points)
    keys = list(dict.fromkeys(k for o in _LINES.values() for k in (o.start, *o.mids, o.end) if k in placed))
    turn = similarity(np.array([shown[k] for k in keys]), np.array([placed[k] for k in keys], np.float64))[1]

    def shape(k: str) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
        """Line k's new shape, as (share of the way, point) along it: put on the source once, so both lips of a
        closed mouth take theirs from the same one. With the lengths of its curve, on the source and on the head."""
        if k not in made:
            line, rest = _LINES[k], points[head.lines[k]]
            along = _along(rest)
            own = [0.0, *((i + 1) / (len(line.mids) + 1) for i in range(len(line.mids))), 1.0]
            mine = curve(_at_length(rest, along, own))      # the head's line, as its landmarks have it
            c = curve(np.array([placed[key] for key in (line.start, *line.mids, line.end)]))
            length = np.linalg.norm(np.diff(c, axis=0), axis=1).sum()
            was = np.linalg.norm(np.diff(mine, axis=0), axis=1).sum()
            u = np.union1d(np.linspace(0.0, 1.0, 129), along)
            detail = _at_length(rest, along, u) - _at_length(mine, _along(mine), u)     # its shape off that curve
            to = _at_length(c, _along(c), u) + detail @ turn.T * (length / was if was > 0 else 1.0)
            to[1:-1] = surface(to[1:-1])[0]                 # the line runs on the source, not across its hollows
            made[k] = u, to, (length, was)
        return made[k]

    def beside(chain: np.ndarray, upper: str) -> np.ndarray:
        """How far each vertex of a lower lip's line is from the upper lip's at the same share of the way, on the
        source. One scale for both halves, which share their middle vertex: that of their curves, as the source's
        roughness makes the lines put on it longer."""
        over = points[head.lines[upper]]
        own = points[chain] - _at_length(over, _along(over), _along(points[chain]))
        now, was = np.sum([shape(k)[2] for k in ("line_up_l", "line_up_r")], axis=0)
        return own @ turn.T * (now / was if was > 0 else 1.0)
    together = closed and opening(head, points, "line") < AT_REST * head.size(points)
    for k in _LINES:
        chain, line = head.lines[k], k.replace("line_low", "line_up") if closed else k
        u, to, _ = shape(line)
        new = _at_length(to, u, _along(points[chain]))
        if together and line != k:
            new[1:] = surface(new[1:] + beside(chain, line)[1:])[0]     # the first is the corner of both lips
        for i, q in zip(chain.tolist(), new):
            goal[i] = q
    for key, i in head.vertex.items():
        if key in placed:
            goal[i] = np.asarray(placed[key], np.float64)
    return np.array(list(goal), np.intp), np.array(list(goal.values()))


def missing(placed) -> list[str]:
    """The landmarks still to be placed for a wrap: those needed, then the rest of the lower lip's once one is."""
    asked = NEEDED if placed.keys().isdisjoint(LOWER_LIP) else (*NEEDED, *LOWER_LIP)
    return [k for k in asked if k not in placed]


def _crossing(placed: dict, up: np.ndarray) -> tuple[float, str, str]:
    """How far, at most, an edge of an eye or of the mouth runs above one that is over it on a face, with the landmark
    of each nearest to there. `up`: the way up on the source."""
    worst = (0.0, "", "")
    for edges in _EDGES:
        start, end = (np.asarray(placed[edges[0][i]], np.float64) for i in (0, -1))
        across = (end - start) / max(np.linalg.norm(end - start), 1e-300)
        rise = up - (up @ across) * across
        rise /= max(np.linalg.norm(rise), 1e-300)
        at = np.linspace(0.0, (end - start) @ across, 65)
        heights = []
        for keys in (e for e in edges if all(k in placed for k in e)):
            c = curve(np.array([placed[k] for k in keys])) - start
            heights.append((np.interp(at, np.maximum.accumulate(c @ across), c @ rise), keys[1:-1]))
        for (high, above), (low, below) in combinations(heights, 2):
            i = int((low - high).argmax())
            if low[i] - high[i] > worst[0]:
                worst = (float(low[i] - high[i]), *(min(keys, key=lambda k: abs((placed[k] - start) @ across - at[i]))
                                                    for keys in (above, below)))
    return worst


def misplaced(head: Head, points: np.ndarray, placed: dict) -> str:
    """Why the landmarks `placed` on a source can't guide the wrap, or "": some are missing or at the same place, the
    source doesn't lie over the head, one landmark is far from where the others put it, or those along the edge of a
    lid or lip are in the wrong order."""
    label = {m.key: m.label for m in LANDMARKS}
    left = missing(placed)
    if left and left[0] in LOWER_LIP:
        return (f"the edge of the lower lip takes its three landmarks, or none when the mouth is closed. Not placed: "
                f"{', '.join(label[k] for k in left)}")
    if left:
        return f"landmarks still to be placed: {len(left)}, the first: {label[left[0]]}"
    size, shown = head.size(points), head.shown(points)
    for line in _LINES.values():
        keys = [k for k in (line.start, *line.mids, line.end) if k in placed]
        for a, b in zip(keys, keys[1:]):
            if np.linalg.norm(np.subtract(placed[a], placed[b])) < 0.01 * size:
                return f"two landmarks are at the same place: {label[a]}, and {label[b]}"
    keys = [k for k in KEYS if k in placed]
    a, b = np.array([shown[k] for k in keys]), np.array([placed[k] for k in keys], np.float64)
    if np.linalg.det((b - b.mean(0)).T @ (a - a.mean(0))) < 0.0:
        return "left and right landmarks are swapped: they are the character's own left and right"
    scale, turn, fit = similarity(a, b)
    angle = float(np.degrees(np.arccos(np.clip((np.trace(turn) - 1.0) / 2.0, -1.0, 1.0))))
    shift = float(np.linalg.norm(b.mean(0) - a.mean(0))) / size
    if not 0.5 < scale < 2.0:
        return f"it is {scale:.2g} times the size of the head: scale it over the head"
    if angle > 25.0:
        return (f"it is turned by {angle:.0f} degrees from the head: turn it to face the same way, or swap the "
                f"left and right landmarks if they are the wrong way round (they are the character's)")
    if shift > 0.5:
        return f"it lies {shift:.1f} times the face's height away from the head: move it over the head"
    off = np.linalg.norm(fit(a) - b, axis=1) / (scale * size)
    if off.max() > 0.35:
        return f"this landmark is far from where the others put it: {label[keys[int(off.argmax())]]}"

    # how far the way from each landmark to each other one goes against the head's, in shares of the face's height
    way = (a[None] - a[:, None]) @ turn.T
    apart = np.linalg.norm(way, axis=-1)
    back = -((b[None] - b[:, None]) * way).sum(-1) / np.maximum(apart, 1e-300) / (scale * size)
    i, j = np.unravel_index(np.where(apart > 0.05 * size, back, 0.0).argmax(), back.shape)
    if back[i, j] > 0.02 and apart[i, j] > 0.05 * size:
        return f"two landmarks are swapped: {label[keys[min(i, j)]]}, and {label[keys[max(i, j)]]}"
    for line in _LINES.values():
        along = [keys.index(k) for k in (line.start, *line.mids, line.end) if k in placed]
        for i, j in zip(along, along[1:]):
            if back[i, j] > 0.0:
                return f"two landmarks are in the wrong order: {label[keys[i]]}, and {label[keys[j]]}"
    up = turn @ (shown["nose_bridge"] - shown["chin"])
    over, above, below = _crossing(placed, up / np.linalg.norm(up))
    if over > 0.01 * scale * size:
        return f"two edges cross, near these landmarks: {label[above]}, and {label[below]}"
    return ""


def similarity(a: np.ndarray, b: np.ndarray):
    """(scale, turn, function of points) of the similarity taking the points `a` closest to `b`."""
    ca, cb = a.mean(0), b.mean(0)
    u, d, vt = np.linalg.svd((b - cb).T @ (a - ca))
    flip = np.array([1.0, 1.0, np.sign(np.linalg.det(u @ vt)) or 1.0])
    turn = (u * flip) @ vt
    scale = float((d * flip).sum() / max(float(((a - ca) ** 2).sum()), 1e-300))
    return scale, turn, lambda p: cb + scale * (np.asarray(p) - ca) @ turn.T


# --------------------------------------------------------------------------- the warp


def spline(at: np.ndarray, to: np.ndarray, smooth: float = 0.0):
    """The thin plate spline of space taking the points `at` to `to`: a function of (N, 3) points. `smooth` lets it
    miss them a little rather than fold between points next to each other."""
    centre, scale = at.mean(0), max(float(np.ptp(at, axis=0).max()), 1e-12)
    a = (at - centre) / scale
    n = len(a)
    m = np.zeros((n + 4, n + 4))
    m[:n, :n] = np.linalg.norm(a[:, None] - a[None], axis=2) - smooth * np.eye(n)
    m[:n, n] = m[n, :n] = 1.0
    m[:n, n + 1:] = a
    m[n + 1:, :n] = a.T
    w = np.linalg.solve(m, np.concatenate([to - at, np.zeros((4, 3))]))

    def warp(points):
        p = np.asarray(points, np.float64)
        q = (p - centre) / scale
        out = np.empty_like(p)
        for s in range(0, len(q), 4096):
            b = q[s:s + 4096]
            r = np.linalg.norm(b[:, None] - a[None], axis=2)
            out[s:s + 4096] = r @ w[:n] + w[n] + b @ w[n + 1:]
        return p + out
    return warp


class _Plate:
    """How much a displacement of a mesh's vertices bends: x -> L(Lx), L the mesh's Laplacian (edges weighted by the
    inverse of their length)."""

    def __init__(self, points: np.ndarray, edges: np.ndarray):
        n = len(points)
        i = np.concatenate([edges[:, 0], edges[:, 1]])
        j = np.concatenate([edges[:, 1], edges[:, 0]])
        length = np.linalg.norm(points[i] - points[j], axis=1)
        w = float(length.mean()) / np.maximum(length, 0.05 * float(length.mean()))
        order = np.argsort(i, kind="stable")
        i, self.j, self.w = i[order], j[order], w[order][:, None]
        self.start = np.flatnonzero(np.concatenate([[True], i[1:] != i[:-1]]))
        self.at = i[self.start]
        self.sum = np.zeros((n, 1))
        self.sum[self.at] = np.add.reduceat(self.w, self.start)
        square = np.zeros((n, 1))
        square[self.at] = np.add.reduceat(self.w ** 2, self.start)
        self.diagonal = self.sum ** 2 + square                              # of L(L x)

    def lap(self, x: np.ndarray) -> np.ndarray:
        out = self.sum * x
        out[self.at] -= np.add.reduceat(x.take(self.j, 0) * self.w, self.start)
        return out

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.lap(self.lap(x))


def _solve(plate: _Plate, stiff: float, pull: np.ndarray, normal: np.ndarray, slide: float, rhs: np.ndarray,
           x: np.ndarray, free: np.ndarray, steps: int, tol: float = 1e-4) -> np.ndarray:
    """The displacement x of least energy, by conjugate gradients from `x`: stiffness times bending, plus each
    vertex's pull, whole along `normal` and `slide` of it across. Vertices not `free` keep their x."""
    def apply(d):
        along = (normal * d).sum(1, keepdims=True) * normal
        return stiff * plate(d) + pull * (slide * d + (1.0 - slide) * along)
    scale = stiff * plate.diagonal + pull * (slide + (1.0 - slide) * normal ** 2)
    r = (rhs - apply(x)) * free
    z = r / scale
    p, rz = z.copy(), float((r * z).sum())
    stop = tol * tol * max(rz, 1e-300)
    for _ in range(steps):
        if rz <= stop:
            break
        q = apply(p) * free
        a = rz / float((p * q).sum())
        x = x + a * p
        r -= a * q
        z = r / scale
        new = float((r * z).sum())
        p = z + (new / rz) * p
        rz = new
    return x


def normals(points: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """Unit vertex normals of a quad mesh."""
    n = np.cross(points[quads[:, 2]] - points[quads[:, 0]], points[quads[:, 3]] - points[quads[:, 1]])
    out = np.zeros_like(points)
    for k in range(4):
        for c in range(3):
            out[:, c] += np.bincount(quads[:, k], n[:, c], len(points))
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


STIFFNESS = (30.0, 10.0, 3.0, 1.0, 0.3, 0.1)    # of the successive pulls onto the surface
ROUNDS = 3                                      # closest points looked for again this many times at each
STEPS = 80                                      # of the solver each time, from where it was
SLIDE = 0.1                                     # how much of the pull holds a vertex along the surface
NECK = (0.4, 1.0)                               # the pull fades in between these shares of the way from seam to chin
TURNED = (-0.2, 0.02)       # a face is turned over past this cosine, if it keeps this share of an ordinary face's area


def folds(head: Head, before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """(F bools) the faces of the outside turned over from `before` to `after`. The faces between the lips don't
    count, a closed mouth flattens them, nor do specks, which a crease of the skin crumples with the right landmarks
    too."""
    def facing(points):
        p = points[head.faces]
        return np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    lips = [np.isin(head.faces, np.concatenate([head.lines[f"line_{side}_{s}"][1:] for s in "lr"])).any(1)
            for side in ("up", "low")]
    was, now = facing(before), facing(after)
    area, left = np.linalg.norm(was, axis=1), np.linalg.norm(now, axis=1)
    return (head.outside[head.faces].all(1) & ~(lips[0] & lips[1]) & (left > TURNED[1] * np.median(area))
            & ((was * now).sum(1) < TURNED[0] * area * left))


def turned(head: Head, before: np.ndarray, after: np.ndarray, placed: dict) -> tuple[int, str]:
    """(how many faces of the outside are turned over from `before` to `after`, the landmark of `placed` nearest to
    most of them or ""): the sign of landmarks in the wrong place."""
    over = folds(head, before, after)
    if not over.any():
        return 0, ""
    keys, centres = list(placed), after[head.faces[over]].mean(1)
    near = np.linalg.norm(centres[:, None] - np.array([placed[k] for k in keys]), axis=2).argmin(1)
    return int(over.sum()), keys[int(np.bincount(near).argmax())]


FACING = 0.5                                    # a surface turned further than this (cosine) from the head's isn't it


def wrap(head: Head, points: np.ndarray, placed: dict, surface, region: np.ndarray | None = None,
         progress=None) -> np.ndarray:
    """The head's points (P, 3, facing any way, in any unit) wrapped onto a source: `placed` {landmark key: point on
    the source}, `surface` a function of (N, 3) points giving the nearest point of the source to each and the normal
    there. The neck seam stays. `region` (P bools): the only vertices pulled onto the surface, the others following
    them and the landmarks smoothly; all the outside by default. `progress` is called with the share done."""
    points = np.asarray(points, np.float64)
    size = head.size(points)
    hold, goal = targets(head, points, placed, surface)
    seam = head.seam
    free = np.ones((head.count, 1))
    free[hold] = free[seam] = 0.0
    pins = np.concatenate([_spread(points, hold, 0.04 * size), _spread(points, seam, 0.2 * size)])
    where = np.zeros_like(points)
    where[hold], where[seam] = goal, points[seam]
    base = spline(points[pins], where[pins], 1e-4)(points)
    pull = (head.outside if region is None else head.outside & region).astype(np.float64)
    if len(seam):                                               # none of it at the bottom of the neck, all at the jaw
        reach = max(float(np.linalg.norm(points[seam] - points[head.vertex["chin"]], axis=1).min()), 1e-12)
        t = np.clip((_distance(points, points[seam]) / reach - NECK[0]) / (NECK[1] - NECK[0]), 0.0, 1.0)
        pull = pull * t * t * (3.0 - 2.0 * t)
    plate = _Plate(base, head.edges)
    x = np.zeros_like(points)
    x[hold], x[seam] = goal - base[hold], points[seam] - base[seam]
    ids = np.flatnonzero(pull > 1e-3)
    turned = 1.0
    for step, stiff in enumerate(STIFFNESS):
        limit = size * (0.25 if step == 0 else 0.12 if step < 3 else 0.06)
        for k in range(ROUNDS):
            now = base + x
            n = normals(now, head.faces)
            hit, facing = surface(now[ids])
            if step == 0 and k == 0 and float(np.median((n[ids] * facing).sum(1))) < 0.0:
                turned = -1.0                                   # the source's normals point inwards
            facing = facing * turned
            gap = now[ids] - hit
            far = np.linalg.norm(gap, axis=1)
            off = np.linalg.norm(gap - (gap * facing).sum(1, keepdims=True) * facing, axis=1)
            # not a match: another side of the source, too far, or its nearest point is on an open edge
            good = ((n[ids] * facing).sum(1) > FACING) & (far < limit) & (off < 0.5 * far + 1e-3 * size)
            w = np.zeros((head.count, 1))
            w[ids[good], 0] = pull[ids[good]]
            face = np.zeros_like(points)
            face[ids] = facing
            want = np.zeros_like(points)
            want[ids] = hit - base[ids]
            along = (face * want).sum(1, keepdims=True) * face
            x = _solve(plate, stiff, w, face, SLIDE, w * (SLIDE * want + (1.0 - SLIDE) * along), x, free,
                       steps=STEPS)
            if progress is not None:
                progress((step * ROUNDS + k + 1) / (len(STIFFNESS) * ROUNDS))
    return base + x


def _spread(points: np.ndarray, ids: np.ndarray, gap: float) -> np.ndarray:
    """Some of the vertices `ids`, no two closer than `gap`, every one with one of them within `gap`."""
    out: list[int] = []
    for i in ids.tolist():
        if not out or np.linalg.norm(points[out] - points[i], axis=1).min() >= gap:
            out.append(i)
    return np.array(out, np.intp)


def _distance(points: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    out = np.empty(len(points))
    for s in range(0, len(points), 4096):
        out[s:s + 4096] = np.linalg.norm(points[s:s + 4096, None] - anchors[None], axis=2).min(1)
    return out


# --------------------------------------------------------------------------- what follows the head


Place = namedtuple("Place", "rest scale to")       # a part scaled about a point, which moves: to + scale * (p - rest)


def put(place: Place, points: np.ndarray) -> np.ndarray:
    return place.to + place.scale * (np.asarray(points, np.float64) - place.rest)


def similar(rest: np.ndarray, new: np.ndarray) -> Place:
    """The scale and move (no turn: the joints keep their orientation) taking the points `rest` closest to `new`."""
    a, b = rest.mean(0), new.mean(0)
    size = float(((rest - a) ** 2).sum())
    return Place(a, float(((new - b) * (rest - a)).sum()) / size if size else 1.0, b)


def eye_place(edge: np.ndarray, moved: np.ndarray, centre: np.ndarray) -> Place:
    """Where an eyeball goes when the edge of its lids moves from `edge` to `moved`: the centre and scale that keep
    each point of the edge as far over the eyeball, in shares of its size, as it was. `centre`: the eyeball's."""
    start = similar(edge, moved)
    far = np.linalg.norm(edge - centre, axis=1)
    x = np.append(put(start, centre[None])[0], start.scale)
    for _ in range(20):                                             # Gauss-Newton
        out = moved - x[:3]
        d = np.linalg.norm(out, axis=1)
        step = np.linalg.lstsq(np.column_stack([-out / d[:, None], -far]), d - x[3] * far, rcond=None)[0]
        x = x - step
        if np.abs(step).max() < 1e-9 * far.max():
            break
    off = float(np.linalg.norm(x[:3] - put(start, centre[None])[0]))
    if not np.isfinite(x).all() or not 0.7 < x[3] / start.scale < 1.4 or off > 0.5 * x[3] * far.mean():
        x = np.append(put(start, centre[None])[0], start.scale)     # lids too flat to tell: the plain scale and move
    return Place(np.asarray(centre, np.float64), float(x[3]), x[:3])


def joints_at(dna) -> np.ndarray:
    """(J, 3) where the joints are at rest, in the DNA's space."""
    d = dna.definition
    return world_matrices(local_matrices(d.neutral_translations, d.neutral_rotations,
                                         degrees=dna.descriptor.rotation_unit == "degrees"), d.joint_parents)[:, :3, 3]


def _parts(dna) -> dict[str, list[int]]:
    """{part: its mesh indices, one per LOD}, for the meshes the DNA holds."""
    parts: dict[str, list[int]] = {}
    for k, name in enumerate(dna.definition.mesh_names):
        if dna.meshes[k] is not None and "_lod" in name:
            parts.setdefault(name.split("_lod")[0], []).append(k)
    return parts


def _skinned(mesh, count: int) -> np.ndarray:
    """(count,) bools: the joints that move some vertex of the mesh."""
    out = np.zeros(count, bool)
    for w, j in zip(mesh.skin_weights, mesh.skin_joints):
        out[j[w > 0]] = True
    return out


def rigid(dna, mesh_index: int) -> list[tuple[tuple[str, ...], int, np.ndarray]]:
    """The parts that move whole, with the joints inside them, for those the DNA has: [(their names, the mesh of the
    first at the LOD of the head's mesh `mesh_index`, (J,) bools: the joints inside)]. The joints inside are those no
    vertex of that head mesh follows: in an eyeball, those within it (the eye, its lids' pivots); in the teeth, those
    that move the teeth or the saliva at any LOD (the teeth's and the tongue's), but for one at the very place of a
    joint the head mesh follows: the lower lip's turn, at the jaw's hinge, goes with the jaw (see
    expression.match_joints), or a mouth made wider pushes the hinge back. Every LOD of these parts shares them.
    Which joints are within an eyeball is told by where they are: ask the DNA from before an eyeball moved without the
    face's joints, or others fall within it."""
    d = dna.definition
    lod = d.mesh_names[mesh_index].split("_lod")[1]
    parts, at = _parts(dna), joints_at(dna)
    head = _skinned(dna.meshes[mesh_index], len(at))
    gap = np.linalg.norm(at[:, None, :] - at[head][None, :, :], axis=2) if head.any() else np.full((len(at), 1), np.inf)
    hinge = gap.min(1) <= same_place(dna)                           # at a place a joint of the head's is
    out = []
    for names in (("eyeLeft",), ("eyeRight",), ("teeth", "saliva")):
        k = next((k for k in parts.get(names[0], []) if d.mesh_names[k].split("_lod")[1] == lod), None)
        if k is None:
            continue
        if names[0].startswith("eye"):
            p = np.asarray(dna.meshes[k].positions, np.float64)
            centre = (p.min(0) + p.max(0)) / 2
            inside = np.linalg.norm(at - centre, axis=1) < np.linalg.norm(p - centre, axis=1).mean()
        else:
            inside = np.zeros(len(at), bool)
            for i in (i for n in names for i in parts.get(n, [])):
                inside |= _skinned(dna.meshes[i], len(at))
            inside &= ~hinge
        out.append((names, k, inside & ~head))
    return out


def followers(dna, mesh_index: int, head: Head | None, old: np.ndarray, new: np.ndarray, fixed: np.ndarray,
              nearest=None, solid=None, carry: bool = True) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """What follows the head's LOD 0 mesh `mesh_index` from `old` to `new`, besides its own LODs and the joints its
    vertices are skinned to: ({mesh index: its new points}, {joint index: how far it moves}).
    - the eyeballs, at every LOD, and the joints inside them (see rigid): see eye_place. Their place decides whether
      the lids close over the eye;
    - the teeth and saliva, at every LOD, and the joints inside them (the tongue's too), with the line between the lips;
    - the lashes and the other small parts on the skin: as the head's vertices nearest to them (`nearest`: see
      expression.lod_transfer).
    `fixed` (J bools): joints that never move. `solid`: what rigid gives, if not from `dna` (from the DNA the head
    was assembled from, say: see rigid). `carry` False: the eyeballs, teeth and saliva stay where they are, and the
    joints inside them move by nothing (Match Joints would give them their parents' move); `head` isn't read then."""
    parts, at = _parts(dna), joints_at(dna)
    free = ~np.asarray(fixed, bool)
    meshes, joints, done = {}, {}, {dna.definition.mesh_names[mesh_index].split("_lod")[0]}
    for names, k, inside in rigid(dna, mesh_index) if solid is None else solid:
        if dna.meshes[k] is None:
            continue
        done.update(names)
        if not carry:
            joints.update((int(j), np.zeros(3)) for j in np.flatnonzero(inside & free))
            continue
        if names[0].startswith("eye"):
            p = np.asarray(dna.meshes[k].positions, np.float64)
            loop = "lid_l" if names[0] == "eyeLeft" else "lid_r"
            place = eye_place(old[head.loops[loop]], new[head.loops[loop]], (p.min(0) + p.max(0)) / 2)
        else:
            place = similar(old[head.loops["line"]], new[head.loops["line"]])
        for i in (i for n in names for i in parts.get(n, [])):
            meshes[i] = put(place, dna.meshes[i].positions)
        for j in np.flatnonzero(inside & free):
            joints[int(j)] = put(place, at[j]) - at[j]
    for k in (k for n, ks in parts.items() if n not in done for k in ks):
        rest = np.asarray(dna.meshes[k].positions, np.float64)
        meshes[k] = rest + lod_transfer(old, new - old, rest, nearest=nearest)
    return meshes, joints


# --------------------------------------------------------------------------- checks


def posed(dna, mesh_index: int, controls: dict[str, float], rig: RigLogic | None = None) -> np.ndarray:
    """A DNA mesh's points with raw controls set ({name: value}, the others at 0): RigLogic's blend shapes, then its
    joints (linear blend skinning)."""
    d, m = dna.definition, dna.meshes[mesh_index]
    raw = np.zeros(len(d.raw_control_names))
    for name, value in controls.items():
        raw[d.raw_control_names.index(name)] = value
    out = (rig or RigLogic(dna)).evaluate_raw(raw)
    p = np.asarray(m.positions, np.float64).copy()
    for shape in m.blend_shapes:
        if out.blend_shapes[shape.channel]:
            p[shape.vertex_indices] += shape.deltas * out.blend_shapes[shape.channel]
    deg, move = dna.descriptor.rotation_unit == "degrees", out.joint_deltas
    local = local_matrices(d.neutral_translations, d.neutral_rotations, degrees=deg)
    bind = world_matrices(local, d.joint_parents)
    local[:, :3, :3] = local[:, :3, :3] @ euler_to_matrix(move[:, 3:6], degrees=deg) * (1.0 + move[:, None, 6:9])
    local[:, :3, 3] += move[:, :3]                      # a rotation is on top of the neutral's, as a Maya joint's
    joint = world_matrices(local, d.joint_parents) @ np.linalg.inv(bind)
    sizes = np.array([len(w) for w in m.skin_weights])
    v = np.repeat(np.arange(len(p)), sizes)
    w, j = np.concatenate(m.skin_weights), np.concatenate(m.skin_joints)
    moved = (np.einsum("nab,nb->na", joint[j, :3, :3], p[v]) + joint[j, :3, 3]) * w[:, None]
    total = np.bincount(v, w, len(p))[:, None]
    moved = np.stack([np.bincount(v, moved[:, c], len(p)) for c in range(3)], axis=1)
    return np.where(total > 1e-6, moved / np.maximum(total, 1e-6), p)       # a vertex no joint moves stays


BLINK = ("CTRL_expressions.eyeBlinkL", "CTRL_expressions.eyeBlinkR")
LIPS = ("CTRL_expressions.jawOpen", *(f"CTRL_expressions.mouthLipsTogether{s}" for s in ("UL", "UR", "DL", "DR")))
# gaps above these shares of the face's height are wide: on heads MetaHuman Creator made, the eyes keep 0.9 to 1.6 %
# and the lips 1.4 to 2.1 % (measured at the edges, which the thickness of the lids and lips hides)
WIDE = {"left eye": 0.018, "right eye": 0.018, "mouth": 0.022}
CHECKED = tuple(WIDE)


def closing(dna, mesh_index: int, head: Head) -> dict[str, tuple[float, float]]:
    """How far apart the lids of each eye stay with the eyes closed, and the lips with the mouth closed (at rest, or
    pressed together while the jaw opens, the wider): {"left eye" / "right eye" / "mouth": (gap in DNA units, its
    share of the face's height)}. What the DNA has no controls for is left out: CHECKED lists them all."""
    names, rig = set(dna.definition.raw_control_names), RigLogic(dna)
    points = np.asarray(dna.meshes[mesh_index].positions, np.float64)
    size, out = head.size(points), {}
    if names.issuperset(BLINK):
        shut = posed(dna, mesh_index, dict.fromkeys(BLINK, 1.0), rig)
        out = {"left eye": opening(head, shut, "lid_l"), "right eye": opening(head, shut, "lid_r")}
    if names.issuperset(LIPS):
        out["mouth"] = max(opening(head, points, "line"),
                           opening(head, posed(dna, mesh_index, dict.fromkeys(LIPS, 1.0), rig), "line"))
    return {k: (v, v / size) for k, v in out.items()}


def opening(head: Head, points: np.ndarray, which: str) -> float:
    """How far apart the two edges of an eye ("lid_l", "lid_r") or of the mouth ("line") are at most, from corner to
    corner: the largest distance from a point of either edge to the other edge."""
    if which == "line":
        edges = [[*head.lines[f"line_{side}_r"], *head.lines[f"line_{side}_l"][:-1][::-1]] for side in ("up", "low")]
    else:
        edges = [head.lines[which.replace("lid", side)] for side in ("lid_up", "lid_low")]
    up, low = (points[e] for e in edges)

    def farthest(chain, other):
        p = _at_length(chain, _along(chain), np.linspace(0.0, 1.0, 121))[:, None]
        a, ab = other[:-1], np.diff(other, axis=0)
        t = np.clip(((p - a) * ab).sum(-1) / np.maximum((ab ** 2).sum(-1), 1e-300), 0.0, 1.0)
        return float(np.linalg.norm(p - a - t[..., None] * ab, axis=-1).min(1).max())
    return max(farthest(up, low), farthest(low, up))

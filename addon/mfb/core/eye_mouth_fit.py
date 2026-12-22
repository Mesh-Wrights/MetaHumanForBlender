"""Eyes and Mouth Fit Check maths: how the lids sit on the eyeballs and the lips over the teeth, at rest and in the
blink, look and lip poses, and Fit Lids, which puts the lids back on the eyeballs. No bpy: the panel, the pose shown
and the colours are in blender/eye_mouth_fit.py.

Where a lid or a lip meets what is under it
-------------------------------------------
Each eye and the mouth has a rim: the closed edge loop of the lid edges, or of the line between the lips (core.wrap's
"lid_l", "lid_r" and "line"). From it, the skin turns inwards, behind the lids towards the eyeball, behind the lips
towards the teeth, in rings of as many vertices as the rim has. Each vertex of the rim heads a column: itself, the
inner ring vertices behind it (`DEPTH` rings at most, while a ring keeps the rim's count: past that is the socket or
the mouth's inside) and `FRONT` rings of the skin in front of it. A column's clearance is the least signed distance
of its vertices to the eyeball's (or the teeth's) surface: positive in front of it, negative inside it.

On a MetaHuman the back of the lid goes into the eyeball, hidden, a few tenths of a mm, so the lid hugs it; at the
corners it stands off by millimetres. The lips stay in front of the teeth by 0 to 4 mm. Those numbers belong to the
design, not to a fault: so each column is compared with the same column, in the same pose, of a reference, the DNA
the character was assembled from (as the Pose Stress Test does):
- a gap: the column stands off its surface (clearance above 0) further than the reference does (or than 0, where
  the reference goes in): the lid lifted off the eyeball, a dark line shows; the lip lifted off the teeth;
- an overlap: the column goes into its surface deeper than the reference does (or than 0, where the reference
  stands off): the lid cuts into the eyeball, the teeth show through the lip.
The eyeball and the teeth are measured as they are, the eye shell and the eye edge (the occlusion and the tear line,
which MetaHuman makes to sit on the eyeball) aren't: they follow the head's skin.

Poses
-----
The poses are set as RigLogic sets them (core.wrap.posed): the blend shapes, then the joints, on the head and on the
eyeball or teeth, in the DNA's own space. A pose whose controls the DNA lacks is left out.

Fit Lids
--------
Gives each column of the lids the reference's clearance at rest, moving it along the eyeball's radius; the skin
around fades out over `FADE` rings. Only the neutral changes: the expressions keep their offsets, so a blink that
gapes from a gaping neutral gapes less after it, but an expression's own shape isn't fitted.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .fit import colours_digest
from .penetration import Skin
from .riglogic import RigLogic
from .space import UNIT_TO_METRES
from .wrap import LIPS, Head, posed

EYES, MOUTH = "eyes", "mouth"
GAP, OVERLAP = "gap", "overlap"
DEPTH = 12              # inner rings of a column, at most
FRONT = 2               # rings of the skin in front of the rim in a column
FADE = 4                # rings around the columns over which Fit Lids' move fades out
TOLERANCE_MM = 0.2      # a gap or an overlap this much beyond the reference's or less is fine
SMOOTH = 2              # Fit Lids averages each column's first move with this many columns on either side, one
                        # fewer at each round after
ROUNDS = 4              # Fit Lids measures again and corrects this many times
FULL_MM = 1.0           # the colours are full at a gap or an overlap this wide

COLOUR_ATTR = "MFB Eyes and Mouth Fit"      # the head's colour attribute showing a pose's gaps and overlaps
PROP_COLOURS = "mfb_eye_mouth_colours"      # on a mesh: the name of the colour attribute the check made there, the
                                            # only one it replaces or removes (and Export to Unreal leaves out)
PROP_COLOURS_SUM = "mfb_eye_mouth_colours_sum"  # and a digest of the colours it wrote there


@dataclass(frozen=True)
class Rim:
    """The rim of an eye or of the mouth on the head, and what it is measured against."""
    key: str                                # "left eye", "right eye", "mouth"
    loop: str                               # core.wrap's loop
    target: str                             # the DNA part under it: "eyeLeft", "eyeRight", "teeth"
    parts: tuple[tuple[str, str], ...]      # (part label, core.wrap line of the rim it takes its columns from)
    check: str                              # EYES or MOUTH: which poses


RIMS = (
    Rim("left eye", "lid_l", "eyeLeft", (("left upper lid", "lid_up_l"), ("left lower lid", "lid_low_l")), EYES),
    Rim("right eye", "lid_r", "eyeRight", (("right upper lid", "lid_up_r"), ("right lower lid", "lid_low_r")), EYES),
    Rim("mouth", "line", "teeth", (("upper lip", "line_up"), ("lower lip", "line_low")), MOUTH),
)
PARTS = tuple(p for r in RIMS for p, _ in r.parts)


def _controls(*names: str) -> tuple[str, ...]:
    return tuple(f"CTRL_expressions.{n}" for n in names)


@dataclass(frozen=True)
class Pose:
    name: str
    controls: tuple[str, ...]               # raw controls set to 1, the others at 0
    check: tuple[str, ...]                  # EYES, MOUTH: what is measured in it


POSES = (
    Pose("rest", (), (EYES, MOUTH)),
    Pose("blink", _controls("eyeBlinkL", "eyeBlinkR"), (EYES,)),
    Pose("look up", _controls("eyeLookUpL", "eyeLookUpR"), (EYES,)),
    Pose("look down", _controls("eyeLookDownL", "eyeLookDownR"), (EYES,)),
    Pose("look left", _controls("eyeLookLeftL", "eyeLookLeftR"), (EYES,)),
    Pose("look right", _controls("eyeLookRightL", "eyeLookRightR"), (EYES,)),
    Pose("lips closed", LIPS, (MOUTH,)),                # pressed together while the jaw opens
    Pose("lips pressed", _controls("mouthLipsPressL", "mouthLipsPressR"), (MOUTH,)),
)


# --------------------------------------------------------------------------- the columns


@dataclass
class Columns:
    """The columns of a rim on a head (see the module's docstring)."""
    rim: Rim
    loop: np.ndarray                        # (C,) the rim's vertices, one per column
    ids: np.ndarray                         # (M,) the vertices of the columns
    column: np.ndarray                      # (M,) the column of each
    parts: dict[str, np.ndarray] = field(default_factory=dict)  # part: (C,) bools, its columns


def _adjacency(head: Head) -> list[list[int]]:
    out: list[list[int]] = [[] for _ in range(head.count)]
    for a, b in head.edges.tolist():
        out[a].append(b)
        out[b].append(a)
    return out


def _rings(loop: np.ndarray, near: list[list[int]], allowed: np.ndarray, points: np.ndarray,
           column: dict[int, int], depth: int, keep_count: bool) -> list[int]:
    """Walk ring by ring from the loop through `allowed` vertices, each taking the column of its nearest neighbour in
    the ring before (in `column`, filled in). Stops after `depth` rings, or at the first ring of another count than
    the loop's when `keep_count`. Returns the vertices walked."""
    seen, front, out = set(loop.tolist()), loop.tolist(), []
    for _ in range(depth):
        ring = sorted({u for v in front for u in near[v] if u not in seen and allowed[u]})
        if not ring or (keep_count and len(ring) != len(loop)):
            break
        before = set(front)
        for u in ring:
            back = [v for v in near[u] if v in before] or front
            column[u] = column[min(back, key=lambda v: float(np.sum((points[v] - points[u]) ** 2)))]
        seen.update(ring)
        out += ring
        front = ring
    return out


def columns(head: Head, points: np.ndarray, near: list[list[int]] | None = None, rims=RIMS) -> list[Columns]:
    """The columns of the rims of a head, `points` its rest shape (which only breaks ties)."""
    near = near or _adjacency(head)
    out = []
    for rim in rims:
        loop = head.loops[rim.loop]
        column = {int(v): i for i, v in enumerate(loop.tolist())}
        inner = _rings(loop, near, ~head.outside, points, column, DEPTH, True)
        front = _rings(loop, near, head.outside, points, column, FRONT, False)
        ids = np.array([*loop.tolist(), *inner, *front], np.intp)
        parts = {}
        for label, line in rim.parts:
            on = set(head.lines[f"{line}_l"].tolist() + head.lines[f"{line}_r"].tolist()) if rim.check == MOUTH \
                else set(head.lines[line].tolist())
            parts[label] = np.isin(loop, list(on))
        out.append(Columns(rim, loop, ids, np.array([column[i] for i in ids.tolist()], np.intp), parts))
    return out


# --------------------------------------------------------------------------- distances


def triangles(mesh) -> np.ndarray:
    """(T, 3) position indices of a DNA mesh's faces, each split into a fan of triangles."""
    lp = np.asarray(mesh.layout_positions, np.intp)
    out = [np.stack([np.full(len(f) - 2, f[0]), f[1:-1], f[2:]], axis=1)
           for f in (lp[np.asarray(f, np.intp)] for f in mesh.faces) if len(f) >= 3]
    return np.concatenate(out).astype(np.intp) if out else np.zeros((0, 3), np.intp)


def _closest(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """(N, K, 3) the closest point to each point p (N, 3) on each of its triangles abc (N, K, 3) (Ericson, Real-Time
    Collision Detection, 5.1.5)."""
    p = p[:, None]
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp, cp = p - b, p - c
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    den = va + vb + vc
    den = np.where(np.abs(den) > 0, den, 1.0)
    best = a + ab * (vb / den)[..., None] + ac * (vc / den)[..., None]
    inside = (va >= 0) & (vb >= 0) & (vc >= 0)
    far = np.where(inside, ((p - best) ** 2).sum(-1), np.inf)
    for x, y in ((a, b), (b, c), (c, a)):
        xy = y - x
        t = np.clip(((p - x) * xy).sum(-1) / np.maximum((xy * xy).sum(-1), 1e-300), 0.0, 1.0)
        q = x + xy * t[..., None]
        d = ((p - q) ** 2).sum(-1)
        nearer = d < far
        best = np.where(nearer[..., None], q, best)
        far = np.where(nearer, d, far)
    return best


class Surface:
    """A triangle mesh (the eyeball, the teeth) in one pose, to measure signed distances to."""

    def __init__(self, points: np.ndarray, tris: np.ndarray):
        self.points = np.asarray(points, np.float64)
        self.tris = np.asarray(tris, np.intp)
        self.skin = Skin(self.points, self.tris, None, 0.0)
        t = self.points[self.tris]
        self.centres = t.mean(1)
        self.radii = np.linalg.norm(t - self.centres[:, None], axis=2).max(1) + 1e-9    # rounding in `nearest`
        self.square = (self.centres ** 2).sum(1)

    def nearest(self, points: np.ndarray, chunk: int = 64) -> tuple[np.ndarray, np.ndarray]:
        """(nearest point of the surface, its triangle) for each point. Only the triangles that can hold it are
        tried: those whose bounding sphere comes nearer than the farthest any triangle's can be."""
        p = np.asarray(points, np.float64)
        out, tri = np.empty_like(p), np.empty(len(p), np.intp)
        for s in range(0, len(p), chunk):
            q = p[s:s + chunk]
            d = np.sqrt(np.maximum((q * q).sum(1)[:, None] + self.square[None] - 2.0 * q @ self.centres.T, 0.0))
            low, high = d - self.radii, d + self.radii
            hold = low <= high.min(1, keepdims=True)
            k = int(min(hold.sum(1).max(), len(self.tris)))
            pick = np.argpartition(low, k - 1, axis=1)[:, :k] if k < len(self.tris) else \
                np.broadcast_to(np.arange(k), (len(q), k))
            t = self.points[self.tris[pick]]                                     # (n, k, 3, 3)
            c = _closest(q, t[:, :, 0], t[:, :, 1], t[:, :, 2])
            i = ((c - q[:, None]) ** 2).sum(-1).argmin(1)
            out[s:s + chunk] = c[np.arange(len(q)), i]
            tri[s:s + chunk] = pick[np.arange(len(q)), i]
        return out, tri

    def signed(self, points: np.ndarray) -> np.ndarray:
        """Signed distance of each point to the surface (in its units): negative inside. Where the nearest point is
        on an open edge (the back of the gums), the side can't be told: the distance counts as in front."""
        near, tri = self.nearest(points)
        s, ambiguous = self.skin.classify(points, near, tri, 1.0)
        return np.where(ambiguous, np.abs(s), s)


def clearance(cols: Columns, points: np.ndarray, surface: Surface) -> np.ndarray:
    """(C,) each column's clearance: the least signed distance of its vertices to the surface."""
    s = surface.signed(np.asarray(points, np.float64)[cols.ids])
    out = np.full(len(cols.loop), np.inf)
    np.minimum.at(out, cols.column, s)
    return out


def excess(now: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(gap, overlap) per column, both 0 or more: how much further off its surface a column stands than the
    reference's (or than 0, where that goes in), and how much deeper in it goes (or than 0, where that stands off)."""
    now, ref = np.asarray(now, np.float64), np.asarray(ref, np.float64)
    gap = np.where(now > 0.0, np.maximum(now - np.maximum(ref, 0.0), 0.0), 0.0)
    return gap, np.maximum(np.minimum(ref, 0.0) - now, 0.0)


# --------------------------------------------------------------------------- the check


def mm_per_unit(dna) -> float:
    return UNIT_TO_METRES.get(dna.descriptor.translation_unit, 0.01) * 1000.0


def part_mesh(dna, mesh_index: int, part: str) -> int | None:
    """The DNA mesh of a part ("eyeLeft", "teeth") at the LOD of mesh `mesh_index`, or None."""
    lod = dna.definition.mesh_names[mesh_index].split("_lod")[1]           # "0_mesh"
    for k, n in enumerate(dna.definition.mesh_names):
        if f"{part}_lod{lod}" == n and k < len(dna.meshes or ()) and dna.meshes[k] is not None:
            return k
    return None


def poses(dna) -> tuple[list[Pose], list[Pose]]:
    """(the poses the DNA has the controls for, those it lacks)."""
    names = set(dna.definition.raw_control_names)
    have = [p for p in POSES if names.issuperset(p.controls)]
    return have, [p for p in POSES if p not in have]


class Measure:
    """One DNA's columns posed: clearance per pose and rim, in mm, made once and kept."""

    def __init__(self, dna, mesh_index: int, head: Head, cols: list[Columns]):
        self.dna, self.mi, self.head, self.cols = dna, mesh_index, head, cols
        self.mm = mm_per_unit(dna)
        self.targets = {r.key: part_mesh(dna, mesh_index, r.target) for r in RIMS}
        self.tris = {k: triangles(dna.meshes[m]) for k, m in self.targets.items() if m is not None}
        self.rig = None
        self.done: dict[tuple[str, str], np.ndarray] = {}

    def pose(self, pose: Pose) -> dict[str, np.ndarray]:
        """{rim key: (C,) clearance in mm} in a pose, for the rims it checks whose part the DNA has."""
        out = {}
        todo = [c for c in self.cols if c.rim.check in pose.check and self.targets[c.rim.key] is not None]
        need = [c for c in todo if (pose.name, c.rim.key) not in self.done]
        if need:
            controls = dict.fromkeys(pose.controls, 1.0)
            if pose.controls and self.rig is None:
                self.rig = RigLogic(self.dna)
            skin = posed(self.dna, self.mi, controls, self.rig) if pose.controls else \
                np.asarray(self.dna.meshes[self.mi].positions, np.float64)
            for c in need:
                k = self.targets[c.rim.key]
                under = posed(self.dna, k, controls, self.rig) if pose.controls else \
                    np.asarray(self.dna.meshes[k].positions, np.float64)
                self.done[(pose.name, c.rim.key)] = clearance(c, skin, Surface(under, self.tris[c.rim.key])) * self.mm
        for c in todo:
            out[c.rim.key] = self.done[(pose.name, c.rim.key)]
        return out


def _reference(dna, mesh_index: int, reference, now: Measure) -> Measure:
    """The Measure of the reference DNA (`now` itself when there is none), the columns of `now`'s head. Raises
    ValueError when the reference's head mesh isn't the same topology's."""
    if reference is None or reference is dna:
        return now
    r = reference.meshes[mesh_index] if mesh_index < len(reference.meshes or ()) else None
    if r is None or reference.definition is None or reference.definition.mesh_names != dna.definition.mesh_names \
            or len(r.positions) != now.head.count:
        raise ValueError("it has another head mesh")
    return Measure(reference, mesh_index, now.head, now.cols)


@dataclass
class Finding:
    """The worst gap or overlap of a part over the poses."""
    part: str
    kind: str                   # GAP or OVERLAP
    mm: float                   # beyond the reference's: 0 when none
    pose: str                   # where it is worst ("rest" when none)
    column: int                 # the rim's column, -1 when none


@dataclass
class Report:
    findings: list[Finding]
    poses: list[str]            # the poses measured
    missing_poses: list[str]    # those the DNA lacks the controls for
    missing_parts: list[str]    # the parts not measured: the DNA has no eyeball or teeth under them
    rims: dict[str, Columns]
    # (pose, rim key): (clearance now, the reference's), mm per column
    clear: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]

    def problems(self, tolerance_mm: float = TOLERANCE_MM) -> list[Finding]:
        return [f for f in self.findings if f.mm > tolerance_mm]

    def colours(self, pose: str, kind: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(vertex ids, signed mm) to colour for a pose: each column's gap (positive) or overlap (negative), the
        larger of the two, or only `kind`'s."""
        ids, values = [], []
        for key, cols in self.rims.items():
            if (pose, key) not in self.clear:
                continue
            gap, over = excess(*self.clear[(pose, key)])
            v = gap if kind == GAP else -over if kind == OVERLAP else np.where(gap >= over, gap, -over)
            ids.append(cols.ids)
            values.append(v[cols.column])
        if not ids:
            return np.zeros(0, np.intp), np.zeros(0)
        return np.concatenate(ids), np.concatenate(values)


def check(dna, mesh_index: int, reference=None, progress=None) -> Report:
    """Measure the lids and lips of a head DNA's mesh `mesh_index` (a LOD 0 head: core.wrap.Head) in every pose it
    has the controls for, against `reference` (another DNA of the same head topology, the original one), or against
    itself (nothing then is worse than the reference). `progress` is called with the share done.
    Raises core.wrap.NotAHead for a mesh that isn't a MetaHuman head, ValueError for a reference that doesn't match."""
    m = dna.meshes[mesh_index]
    head = Head(m)
    rest = np.asarray(m.positions, np.float64)
    cols = columns(head, rest)
    now = Measure(dna, mesh_index, head, cols)
    ref = _reference(dna, mesh_index, reference, now)
    have, lacked = poses(dna)
    if ref is not now:
        names = set(reference.definition.raw_control_names)
        lacked += [p for p in have if not names.issuperset(p.controls)]
        have = [p for p in have if names.issuperset(p.controls)]
    missing = [label for c in cols for label, _ in c.rim.parts
               if now.targets[c.rim.key] is None or ref.targets[c.rim.key] is None]
    clear = {}
    for i, pose in enumerate(have):
        a, b = now.pose(pose), ref.pose(pose)
        for key in a.keys() & b.keys():
            clear[(pose.name, key)] = (a[key], b[key])
        if progress is not None:
            progress((i + 1) / len(have))
    findings = []
    for c in cols:
        for label, _ in c.rim.parts:
            if label in missing:
                continue
            on = c.parts[label]
            for kind in (GAP, OVERLAP):
                worst = Finding(label, kind, 0.0, "rest", -1)
                for pose in have:
                    if (pose.name, c.rim.key) not in clear:
                        continue
                    v = excess(*clear[(pose.name, c.rim.key)])[0 if kind == GAP else 1]
                    v = np.where(on, v, -1.0)
                    j = int(v.argmax())
                    if v[j] > worst.mm:
                        worst = Finding(label, kind, float(v[j]), pose.name, j)
                findings.append(worst)
    return Report(findings, [p.name for p in have], [p.name for p in lacked], missing, {c.rim.key: c for c in cols},
                  clear)


# --------------------------------------------------------------------------- Fit Lids


def _smooth(values: np.ndarray, reach: int) -> np.ndarray:
    """Each value of a closed loop averaged with `reach` neighbours on either side."""
    if reach <= 0 or len(values) < 3:
        return values
    return np.mean([np.roll(values, k) for k in range(-reach, reach + 1)], axis=0)


def _fade(near: list[list[int]], start: np.ndarray, column: np.ndarray, rings: int) -> \
        tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(vertex ids, their column, weight) for the vertices within `rings` edges of `start` (not in it): the weight
    falls smoothly from 1 next to it to 0 past the last ring."""
    owner = dict(zip(start.tolist(), column.tolist()))
    front, ids, cols, weights = start.tolist(), [], [], []
    for k in range(1, rings + 1):
        ring = {}
        for v in front:
            for u in near[v]:
                if u not in owner and u not in ring:
                    ring[u] = owner[v]
        if not ring:
            break
        t = 1.0 - k / (rings + 1.0)
        for u, c in ring.items():
            owner[u] = c
            ids.append(u)
            cols.append(c)
            weights.append(t * t * (3.0 - 2.0 * t))
        front = list(ring)
    return np.array(ids, np.intp), np.array(cols, np.intp), np.array(weights)


def fit(points: np.ndarray, cols: Columns, surface: Surface, centre: np.ndarray, want: np.ndarray,
        near: list[list[int]], still: float = 0.0, rounds: int = ROUNDS) -> np.ndarray:
    """`points` with each column of `cols` at the clearance `want` (C,) to `surface`, a ball about `centre`: each
    column moves along the ball's radius, the vertices within FADE edges of the columns less and less. A column off
    by `still` or less doesn't move."""
    points = np.array(points, np.float64)
    fade_ids, fade_cols, fade_w = _fade(near, cols.ids, cols.column, FADE)
    ids = np.concatenate([cols.ids, fade_ids])
    owner = np.concatenate([cols.column, fade_cols])
    weight = np.concatenate([np.ones(len(cols.ids)), fade_w])
    for step in range(rounds):
        d = want - clearance(cols, points, surface)
        d = _smooth(np.where(np.abs(d) <= still, 0.0, d), SMOOTH - step)
        if not np.abs(d).any():
            break
        out = points[ids] - centre
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
        points[ids] += out * (d[owner] * weight)[:, None]
    return points


@dataclass
class Fitted:
    points: np.ndarray                              # (P, 3) the head's new rest points, in the DNA's units
    moved_mm: dict[str, float]                      # per eye: the largest move of a vertex
    left_mm: dict[str, float]                       # per eye: the largest difference to the reference's left


def fit_lids(dna, mesh_index: int, reference=None, rounds: int = ROUNDS) -> Fitted:
    """The head's rest points with each column of the lids at the clearance the reference's has at rest (the eyeballs
    stay). Columns already within 0.01 mm don't move. Raises as check does, and ValueError when the DNA has no
    eyeball."""
    m = dna.meshes[mesh_index]
    head = Head(m)
    points = np.asarray(m.positions, np.float64).copy()
    near = _adjacency(head)
    cols = [c for c in columns(head, points, near) if c.rim.check == EYES]
    now = Measure(dna, mesh_index, head, cols)
    ref = _reference(dna, mesh_index, reference, now)
    rest = POSES[0]
    if all(now.targets[c.rim.key] is None for c in cols):
        raise ValueError("it has no eyeball meshes")
    target = ref.pose(rest)
    moved, left = {}, {}
    for c in cols:
        k = now.targets[c.rim.key]
        if k is None or c.rim.key not in target:
            continue
        eye = np.asarray(dna.meshes[k].positions, np.float64)
        surface = Surface(eye, now.tris[c.rim.key])
        fitted = fit(points, c, surface, (eye.min(0) + eye.max(0)) / 2, target[c.rim.key] / now.mm, near,
                     0.01 / now.mm, rounds)
        moved[c.rim.key] = float(np.linalg.norm(fitted - points, axis=1).max()) * now.mm
        left[c.rim.key] = float(np.abs(clearance(c, fitted, surface) - target[c.rim.key] / now.mm).max()) * now.mm
        points = fitted
    return Fitted(points, moved, left)


# --------------------------------------------------------------------------- colours


def ramp(count: int, ids: np.ndarray, signed_mm: np.ndarray, full_mm: float = FULL_MM) -> np.ndarray:
    """(count, 4) RGBA colours (linear) of a mesh's vertices: light grey where nothing is measured, white where a
    measured vertex is no worse than the reference, to blue at a gap (`signed_mm` > 0) of `full_mm` and beyond, to
    red at an overlap (< 0) as deep."""
    out = np.tile(np.array([0.35, 0.35, 0.35, 1.0], np.float32), (count, 1))
    s = np.asarray(signed_mm, np.float64)
    t = np.clip(np.abs(s) / max(float(full_mm), 1e-9), 0.0, 1.0)[:, None]
    far = np.where((s > 0)[:, None], [[0.0, 0.25, 1.0]], [[1.0, 0.05, 0.0]])
    out[np.asarray(ids, np.intp), :3] = (1.0 - t) * 0.9 + t * far
    return out


def owned_colours(me):
    """The colour attribute the check made on a mesh (bpy Mesh, or anything shaped like one), or None: the one its
    record names, if that is still a point float colour holding the colours the check wrote. A layer of the user's
    made since under that name, or one painted over, is not it."""
    name = me.get(PROP_COLOURS)
    attr = me.color_attributes.get(name) if name else None
    if attr is None or attr.domain != "POINT" or attr.data_type != "FLOAT_COLOR":
        return None
    if me.get(PROP_COLOURS_SUM) != colours_digest(attr):
        return None
    return attr

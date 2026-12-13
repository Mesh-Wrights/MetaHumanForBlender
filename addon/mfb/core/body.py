"""A body resculpted at LOD 0: where its joints go, and its lower LODs (numpy only).

A MetaHuman body's joints are found by their names (joint_roles), and each kind goes its own way (fit_joints):

- STAYS: the torso, shoulders, hips, neck and head, and every joint the head's DNA has too (the two files would
  disagree on them otherwise). A body's shape doesn't tell these from a thicker or thinner torso.
- LIMB: elbows, hands, fingers, knees, feet and toes keep their place inside the skin around them: the body's
  surface carries the space it encloses (warp).
- TWIST: `*_twist_01`, `*_twist_02` sit at a third and two thirds of their limb, and stay at that share of it.
- ON_PARENT: the joints that sit on their parent stay on it.
- SKIN: the others (the correctives) sit on the skin, and follow the skin around them.

Joint orientations never change. The lower LODs take the move of the LOD 0 surface they lie on (on_surface). Where
two parts of the body touch (the thighs, the fingers, an armpit), the nearest surface may be the other part's; every
LOD has the same UV layout, which tells them apart.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from . import expression as X
from .skeleton import local_matrices, topo_order, world_matrices

STAYS, LIMB, TWIST, ON_PARENT, SKIN = range(5)

# names without their side (_l, _r)
TORSO = ("root", "pelvis", "spine_01", "spine_02", "spine_03", "spine_04", "spine_05", "neck_01", "neck_02", "head",
         "clavicle", "upperarm", "thigh")
WITH_HEAD = ("clavicle_pec", "clavicle_out", "clavicle_scap", "spine_04_latissimus", "upperarm_correctiveRoot",
             "upperarm_out", "upperarm_fwd", "upperarm_in", "upperarm_bck")       # correctives the head's DNA has too
STAY_NAMES = frozenset((*TORSO, *WITH_HEAD, "thigh_correctiveRoot"))
LIMBS = {"upperarm": "lowerarm", "lowerarm": "hand", "thigh": "calf", "calf": "foot"}       # where each limb ends
_DIGIT = re.compile(r"((pinky|ring|middle|index|thumb)_(metacarpal|0\d)|(big|index|middle|ring|little)toe_0\d)$")
_TWIST = re.compile(r"_twist_0\d$")

ON_PARENT_CM = 0.05         # a joint this close to its parent sits on it
OFF_LINE = 0.01             # a twist joint further off its limb's line than this share of the limb isn't on it
AROUND = 60                 # how many vertices of the skin around a joint it follows
SAMPLES = 800               # how many points of the skin carry the space inside it
OUTSIDE_CM = 1.0            # a limb joint outside the skin and further from it than this isn't placed by it
UV_SHARE = 0.3              # how much a distance in UVs counts, against the same distance on the skin


def base_name(name: str) -> str:
    """A joint's name without its side."""
    return name[:-2] if name.endswith(("_l", "_r")) else name


def is_main(name: str) -> bool:
    """Whether a joint is one an animation turns: the torso, a limb or a digit."""
    base = base_name(name)
    return base in TORSO or base in LIMBS.values() or base == "ball" or bool(_DIGIT.match(base))


def joint_points(dna) -> np.ndarray:
    """(J, 3) where the joints are at rest, in DNA units."""
    d = dna.definition
    local = local_matrices(np.asarray(d.neutral_translations, np.float64), d.neutral_rotations,
                           degrees=dna.descriptor.rotation_unit == "degrees")
    return world_matrices(local, d.joint_parents)[:, :3, 3]


def joint_roles(dna, cm: float = 1.0) -> np.ndarray | None:
    """(J,) how each joint follows a new shape (STAYS, LIMB, TWIST, ON_PARENT or SKIN), or None when the joints aren't
    a MetaHuman body's: without its arms and legs, names say nothing. `cm`: DNA units per centimetre."""
    d = dna.definition
    names, parents = d.joint_names, [int(p) for p in d.joint_parents]
    index = {n: j for j, n in enumerate(names)}
    for side in "lr":
        for start, end in LIMBS.items():
            a, b = index.get(f"{start}_{side}"), index.get(f"{end}_{side}")
            if a is None or b is None or parents[b] != a:
                return None
    at = joint_points(dna)
    roles = np.full(len(names), SKIN)
    for j, name in enumerate(names):
        base, p = base_name(name), parents[j]
        if base in STAY_NAMES or p == j:
            roles[j] = STAYS
        elif is_main(name):
            roles[j] = LIMB
        elif np.linalg.norm(at[j] - at[p]) <= ON_PARENT_CM * cm:
            roles[j] = ON_PARENT
        elif _TWIST.search(base) and base_name(names[p]) in LIMBS:
            end = index[LIMBS[base_name(names[p])] + names[p][-2:]]
            limb = at[end] - at[p]
            length2 = float(limb @ limb)
            off = at[j] - at[p] - limb * (float((at[j] - at[p]) @ limb) / max(length2, 1e-30))
            if np.linalg.norm(off) <= OFF_LINE * np.sqrt(length2):
                roles[j] = TWIST
    return roles


# ------------------------------------------------------------------------------------------------ the space inside


def spread(points: np.ndarray, n: int) -> np.ndarray:
    """The indexes of up to `n` points spread over a set: each next one is the furthest from those taken."""
    points = np.asarray(points, np.float64)
    if len(points) <= n:
        return np.arange(len(points))
    out = np.zeros(n, np.intp)
    away = np.full(len(points), np.inf)
    for k in range(1, n):
        step = points - points[out[k - 1]]
        away = np.minimum(away, np.einsum("ij,ij->i", step, step))
        out[k] = away.argmax()
        if away[out[k]] <= 0:                               # the rest are copies of points taken
            return out[:k]
    return out


def warp(points: np.ndarray, moves: np.ndarray, at: np.ndarray) -> np.ndarray:
    """(N, 3) how a move given at `points` (P, 3) carries the points `at`: the smoothest field that has the moves
    given (thin plates in 3D, phi(r) = -r, and an affine part, which a stretch or a shift of the whole keeps)."""
    points, moves, at = (np.asarray(a, np.float64) for a in (points, moves, at))
    centre, size = points.mean(0), max(float(np.abs(points - points.mean(0)).max()), 1e-12)
    p, q = (points - centre) / size, (at - centre) / size
    n = len(p)

    def far(a):
        return -np.sqrt(np.maximum((a * a).sum(1)[:, None] + (p * p).sum(1)[None] - 2.0 * a @ p.T, 0.0))

    m = np.zeros((n + 4, n + 4))
    m[:n, :n] = far(p)
    np.fill_diagonal(m[:n, :n], 0.0)
    m[:n, n] = m[n, :n] = 1.0
    m[:n, n + 1:], m[n + 1:, :n] = p, p.T
    w = np.linalg.solve(m, np.concatenate([moves, np.zeros((4, 3))]))
    return far(q) @ w[:n] + w[n] + q @ w[n + 1:]


def triangles(mesh) -> tuple[np.ndarray, np.ndarray]:
    """((T, 3) vertices, (T, 3) layout entries) of a DNA mesh's faces, each fanned from its first corner."""
    out = []
    sizes = np.array([len(f) for f in mesh.faces], np.int64)
    for n in np.unique(sizes[sizes >= 3]):
        f = np.array([mesh.faces[i] for i in np.flatnonzero(sizes == n)], np.int64)
        for k in range(1, n - 1):
            out.append(f[:, [0, k, k + 1]])
    layout = np.concatenate(out) if out else np.zeros((0, 3), np.int64)
    return np.asarray(mesh.layout_positions, np.int64)[layout], layout


def inside(points: np.ndarray, vertices: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Whether each point is inside a surface: the solid angle it sees of it is more than half of everything around
    (an open edge far from the point, as the neck's, leaves this as it is)."""
    out = np.zeros(len(points), bool)
    for i, p in enumerate(np.asarray(points, np.float64)):
        a, b, c = (np.asarray(vertices, np.float64)[tris[:, k]] - p for k in range(3))
        la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
        det = np.einsum("ij,ij->i", a, np.cross(b, c))
        den = la * lb * lc + (a * b).sum(1) * lc + (b * c).sum(1) * la + (c * a).sum(1) * lb
        out[i] = abs(2.0 * np.arctan2(det, den).sum()) > 2.0 * np.pi
    return out


def _closest(p, a, b, c) -> tuple[np.ndarray, np.ndarray]:
    """(barycentric weights (N, K, 3), distances (N, K)) of the point of each triangle (corners (N, K, D)) closest to
    each point (N, D), in any number of dimensions."""
    p = p[:, None]
    ab, ac = b - a, c - a

    def dot(x, y):
        return np.einsum("nkd,nkd->nk", x, y)

    def ratio(x, y):
        return np.divide(x, y, out=np.zeros_like(x), where=np.abs(y) > 1e-30)

    d1, d2 = dot(ab, p - a), dot(ac, p - a)
    d3, d4 = dot(ab, p - b), dot(ac, p - b)
    d5, d6 = dot(ab, p - c), dot(ac, p - c)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    v, w = ratio(vb, va + vb + vc), ratio(vc, va + vb + vc)
    t = ratio(d4 - d3, (d4 - d3) + (d5 - d6))
    regions = (((va <= 0) & (d4 >= d3) & (d5 >= d6), 1.0 - t, t),           # on edge bc
               ((vb <= 0) & (d2 >= 0) & (d6 <= 0), 0.0, ratio(d2, d2 - d6)),    # on ac
               ((vc <= 0) & (d1 >= 0) & (d3 <= 0), ratio(d1, d1 - d3), 0.0),    # on ab
               ((d6 >= 0) & (d5 <= d6), 0.0, 1.0),                          # at c
               ((d3 >= 0) & (d4 <= d3), 1.0, 0.0),                          # at b
               ((d1 <= 0) & (d2 <= 0), 0.0, 0.0))                           # at a
    for where, nv, nw in regions:
        v, w = np.where(where, nv, v), np.where(where, nw, w)
    bary = np.stack([1.0 - v - w, v, w], axis=-1)
    hit = a * bary[..., :1] + b * bary[..., 1:2] + c * bary[..., 2:]
    return bary, np.linalg.norm(hit - p, axis=-1)


def _together(points: np.ndarray, n: int) -> list[np.ndarray]:
    """The indexes of the points in groups of `n` at most, each of points close to one another."""
    out, left = [], [np.arange(len(points))] if len(points) else []
    while left:
        some = left.pop()
        if len(some) <= n:
            out.append(some)
            continue
        axis = int(np.ptp(points[some], axis=0).argmax())
        some = some[np.argsort(points[some, axis], kind="stable")]
        left += [some[:len(some) // 2], some[len(some) // 2:]]
    return out


def nearest_face(points: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """((N,) the triangle of a surface nearest to each point, (N, 3) the weights of its corners at the closest point,
    (N,) how far that is). `corners`: (T, 3, D). No triangle is missed: one is left out only when the ball around it
    is further than the centre of another."""
    centre = corners.mean(1)
    radius = np.linalg.norm(corners - centre[:, None], axis=2).max(1)
    hit, bary, away = np.zeros(len(points), np.int64), np.zeros((len(points), 3)), np.zeros(len(points))
    for group in _together(points, 32):
        q = points[group]
        middle = q.mean(0)                                          # first, what is too far from all of them
        spread_out = np.linalg.norm(q - middle, axis=1).max()
        far = np.linalg.norm(centre - middle, axis=1)
        some = np.flatnonzero(far - radius <= far.min() + 2.0 * spread_out + 1e-9)
        far = np.linalg.norm(q[:, None] - centre[some][None], axis=2)
        rows, tri = np.nonzero(far - radius[some] <= far.min(1)[:, None] + 1e-9)
        tri = some[tri]
        b, dist = _closest(q[rows], *(corners[tri, k][:, None] for k in range(3)))
        order = np.lexsort((dist[:, 0], rows))
        first = order[np.r_[True, rows[order][1:] != rows[order][:-1]]]
        hit[group], bary[group], away[group] = tri[first], b[first, 0], dist[first, 0]
    return hit, bary, away


class _Skin:
    """A DNA mesh's vertices and who is next to whom, to walk over its surface."""

    def __init__(self, mesh):
        self.points = np.asarray(mesh.positions, np.float64)
        self.tris = triangles(mesh)[0]
        e = np.concatenate([self.tris[:, [0, 1]], self.tris[:, [1, 2]], self.tris[:, [2, 0]]])
        e = np.unique(np.concatenate([e, e[:, ::-1]]), axis=0)
        self.to = e[:, 1]
        self.start = np.searchsorted(e[:, 0], np.arange(len(self.points) + 1))

    def around(self, at: np.ndarray, verts: np.ndarray, n: int) -> list[np.ndarray]:
        """For each point of `at` (K, 3), the `n` vertices nearest to it among those of `verts` (a part of the skin)
        that the surface joins to where the point lies on that part: never those of a part that only touches it there
        (the other thigh, the next finger), however close."""
        own = np.zeros(len(self.points), bool)
        own[verts] = True
        tris = self.tris[own[self.tris].all(1)]
        if not len(tris):
            own[:], tris = True, self.tris
        out = []
        for point, face in zip(at, tris[nearest_face(at, self.points[tris])[0]]):
            seen = {int(v) for v in face}
            ring = list(seen)
            while ring and len(seen) < 3 * n:               # rings aren't round: some more, then the nearest
                ring = list({int(k) for v in ring for k in self.to[self.start[v]:self.start[v + 1]] if own[k]} - seen)
                seen.update(ring)
            found = np.array(sorted(seen), np.intp)
            out.append(found[np.argsort(np.linalg.norm(self.points[found] - point, axis=1), kind="stable")[:n]])
        return out


def _under(parents, root: int) -> np.ndarray:
    """(J bools) a joint and every joint below it."""
    out = np.zeros(len(parents), bool)
    for j in topo_order(parents):
        out[j] = j == root or out[int(parents[j])]
    return out


def _carriers(d, mesh, joints) -> list[tuple[list[int], np.ndarray]]:
    """[(joints, vertices)]: the skin that carries each joint of `joints` that a limb holds. An arm or a leg is carried by its own
    skin and the torso's, never by the other limbs'; a finger or a toe by its own and its hand's or foot's, never by
    the digits' next to it. A vertex is of the part that holds the joint it is skinned to most."""
    names, parents = d.joint_names, d.joint_parents
    most = np.array([js[np.argmax(ws)] if len(ws) else 0 for js, ws in zip(mesh.skin_joints, mesh.skin_weights)],
                    np.int64)
    roots = [names.index(f"{n}_{side}") for n in ("upperarm", "thigh") for side in "lr"]
    limbs = {r: _under(parents, r) for r in roots}
    torso = ~np.any(list(limbs.values()), axis=0)
    out = []
    for r, limb in limbs.items():
        end = _under(parents, next(j for j, n in enumerate(names) if limb[j] and base_name(n) in ("hand", "foot")))
        digits = {j: _under(parents, j) for j, n in enumerate(names)
                  if end[j] and _DIGIT.match(base_name(n)) and base_name(n).endswith("_01")}
        any_digit = np.any(list(digits.values()), axis=0) if digits else np.zeros(len(names), bool)
        out.append(([j for j in joints if limb[j] and not any_digit[j]], np.flatnonzero((limb | torso)[most])))
        for digit in digits.values():
            out.append(([j for j in joints if digit[j]], np.flatnonzero((end & (digit | ~any_digit))[most])))
    return [(js, v) for js, v in out if js and len(v) > 4]


@dataclass
class Fit:
    moves: np.ndarray                       # (J, 3) how far each joint moves, in DNA units
    outside: list[str]                      # limb joints too far outside the body's skin, left where they are
    pulled: list[tuple[str, float]]         # joints of the torso, which stay, and how far the shape around each moved


def fit_joints(dna, mesh_index: int, moves: np.ndarray, cm: float = 1.0) -> Fit | None:
    """Where the joints go once the vertices of the body's LOD 0 mesh moved by `moves` (P, 3) from where `dna` has
    them (the module says how), or None when the joints aren't a MetaHuman body's (joint_roles). `dna` isn't
    changed. `cm`: DNA units per centimetre."""
    roles = joint_roles(dna, cm)
    if roles is None:
        return None
    d, mesh = dna.definition, dna.meshes[mesh_index]
    names, parents = d.joint_names, np.asarray(d.joint_parents, np.int64)
    moves, at = np.asarray(moves, np.float64), joint_points(dna)
    out, outside, pulled = np.zeros((len(names), 3)), [], []
    if not np.any(moves):
        return Fit(out, outside, pulled)
    skin = _Skin(mesh)

    def carried(joints, verts, n):
        pick = verts[np.unique(skin.points[verts], axis=0, return_index=True)[1]]        # no point twice
        pick = pick[spread(skin.points[pick], n)]
        return warp(skin.points[pick], moves[pick], at[joints]) if np.any(moves[verts]) else np.zeros((len(joints), 3))

    limb = [int(j) for j in np.flatnonzero(roles == LIMB)]
    far = [j for j in limb if np.linalg.norm(skin.points - at[j], axis=1).min() > OUTSIDE_CM * cm]
    far = [j for j, hit in zip(far, inside(at[far], skin.points, skin.tris)) if not hit]
    if far:                                                 # no vertex is near, but the middle of a face may be
        far = [j for j, away in zip(far, nearest_face(at[far], skin.points[skin.tris])[2]) if away > OUTSIDE_CM * cm]
    outside = [names[j] for j in far]
    for joints, verts in _carriers(d, mesh, [j for j in limb if j not in far]):
        out[joints] = carried(joints, verts, SAMPLES)
    stays = [int(j) for j in np.flatnonzero(roles == STAYS) if is_main(names[j]) and parents[j] != j]
    pulled = [(names[j], float(np.linalg.norm(m)))
              for j, m in zip(stays, carried(stays, np.arange(len(skin.points)), SAMPLES // 2))]
    on_skin = [int(j) for j in np.flatnonzero(roles == SKIN)]
    parts = _carriers(d, mesh, on_skin)
    held = {j for joints, _ in parts for j in joints}
    rest = [j for j in on_skin if j not in held]
    for joints, verts in parts + ([(rest, np.arange(len(skin.points)))] if rest else []):
        for j, near in zip(joints, skin.around(at[joints], verts, AROUND)):
            out[j] = moves[near].mean(0)
    for j in np.flatnonzero(roles == TWIST):
        p = parents[j]
        end = names.index(LIMBS[base_name(names[p])] + names[p][-2:])
        line = at[end] - at[p]
        share = float((at[j] - at[p]) @ line) / float(line @ line)
        out[j] = (1.0 - share) * out[p] + share * out[end]
    for j in topo_order(parents):
        if roles[j] == ON_PARENT:
            out[j] = out[parents[j]]
    return Fit(out, outside, pulled)


def turned(dna, moves: np.ndarray, least: float) -> list[tuple[str, float]]:
    """The limbs and digits the joint moves turned by more than `least` degrees, by the name of the joint each starts
    at, the most turned first. What a limb that turned carries isn't told again: a forearm only when it turned by more
    than the upper arm did, a hand and its fingers when nothing above them turned. Joint orientations don't turn."""
    d = dna.definition
    at = joint_points(dna)
    new = at + moves
    told, out = np.zeros(len(at)), {}                       # told: by how much what ends at a joint is said to turn
    for j in topo_order(d.joint_parents):
        name, p = d.joint_names[j], int(d.joint_parents[j])
        parent = base_name(d.joint_names[p])
        if p == j or not is_main(name) or (parent in TORSO and LIMBS.get(parent) != base_name(name)):
            continue
        a, b = at[j] - at[p], new[j] - new[p]
        size = np.linalg.norm(a) * np.linalg.norm(b)
        angle = float(np.degrees(np.arccos(np.clip(a @ b / size, -1.0, 1.0)))) if size > 0 else 0.0
        told[j] = told[p]
        if angle > least and (abs(angle - told[p]) > least if parent in LIMBS else not told[p]):
            told[j] = angle
            out[d.joint_names[p]] = max(angle, out.get(d.joint_names[p], 0.0))
    return sorted(out.items(), key=lambda t: -t[1])


# ------------------------------------------------------------------------------------------------ lower LODs


def on_surface(mesh, lower) -> tuple[np.ndarray, np.ndarray]:
    """((N, 3) vertices of `mesh`, (N, 3) their weights): the point of the surface of `mesh` (LOD 0) that each vertex
    of `lower` (the same body at a lower LOD) lies on. It is the closest one in space and in UVs together, the UVs
    scaled to the skin's size and counting for UV_SHARE."""
    tris, corners = triangles(mesh)
    uv, p = np.asarray(mesh.uvs, np.float64), np.asarray(mesh.positions, np.float64)

    def area(q):
        u, v = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
        return 0.5 * np.sqrt(np.maximum((u * u).sum(1) * (v * v).sum(1) - (u * v).sum(1) ** 2, 0.0)).sum()

    uv_area = area(uv[np.asarray(mesh.layout_uvs, np.int64)[corners]]) if len(uv) and len(mesh.layout_uvs) else 0.0
    scale = UV_SHARE * np.sqrt(area(p[tris]) / uv_area) if uv_area > 0 and len(lower.uvs) else 0.0

    def entries(m, which):              # where layout entries are, in space and UVs together
        at = np.asarray(m.positions, np.float64)[np.asarray(m.layout_positions, np.int64)[which]]
        if not scale:
            return at
        return np.concatenate([at, np.asarray(m.uvs, np.float64)[np.asarray(m.layout_uvs, np.int64)[which]] * scale],
                              axis=-1)

    verts = np.asarray(lower.layout_positions, np.int64)
    uvs = np.asarray(lower.layout_uvs, np.int64) if scale else np.zeros(len(verts), np.int64)
    once = np.unique(np.stack([verts, uvs], axis=1), axis=0, return_index=True)[1]         # each (vertex, UV) pair
    hit, bary, away = nearest_face(entries(lower, once), entries(mesh, corners))
    order = np.lexsort((away, verts[once]))                         # on a UV seam: the closest of its corners
    first = order[np.r_[True, verts[once][order][1:] != verts[once][order][:-1]]]
    out, weights = np.full((len(lower.positions), 3), 0, np.int64), np.zeros((len(lower.positions), 3))
    out[verts[once][first]], weights[verts[once][first]] = tris[hit[first]], bary[first]
    return out, weights


def carry_to(mesh, lower, moves: np.ndarray) -> np.ndarray:
    """(N, 3) how the vertices of `lower` move with the surface of `mesh`, whose vertices move by `moves`; both as
    they were before."""
    verts, weights = on_surface(mesh, lower)
    return np.einsum("nk,nkd->nd", weights, np.asarray(moves, np.float64)[verts])


def neck_edge(dna, mesh) -> np.ndarray:
    """The vertices of a body mesh's open edge at the neck, which meets the head: the open loop nearest the neck's
    joints (a MetaHuman body has only that one), or every open edge of a body without them."""
    loops = X.boundary_loops(mesh.faces, mesh.layout_positions)
    if not loops:
        return np.zeros(0, np.intp)
    names = dna.definition.joint_names
    if "neck_01" in names:
        at, p = joint_points(dna)[names.index("neck_01")], np.asarray(mesh.positions, np.float64)
        loops = [min(loops, key=lambda loop: float(np.linalg.norm(p[loop].mean(0) - at)))]
    return np.unique(np.concatenate(loops)).astype(np.intp)

"""Push Out maths: move a garment's vertices that go under the skin back above it, and the cloth around with them as
one smooth bulge. No bpy: the skin queries and the garment's matrices come from blender/pushout.py.

1. Seeds (`seeds`): the vertices under the skin (as the Penetration Report counts them) at one or more frames,
   neither protected nor frozen (ambiguous at any frame). Each takes its deepest frame, the earliest on a tie.
2. Each seed's own move (`reach`), in world space at its frame: each step moves the point by (gap - clearance) along
   the unit pseudo-normal at its nearest skin point, then measures again, up to STEPS steps, until the clearance is
   within TOL_MM of the gap. The seed keeps the best measured, unambiguous place, its start included.
   Back to the mesh (`blend`, `jacobians`, `mesh_moves`): with A and O the world matrices of the rig and the
   garment and B the vertex's blend of its bones' pose x inverse rest matrices in armature space (linear skinning,
   as Blender's Armature modifier does it), a mesh move d shows as J d in world space, J the linear part of
   A B A^-1 O. There is no move where J is near singular (condition number above MAX_COND) or where the mesh move it
   gives, at rest in world space (O d), is more than MAX_AMPLIFY times the world move: such a seed has no move of its
   own, and only goes along with the cloth around it.
3. The field (`Field`): the moves become one function of the place in space, so the cloth keeps its folds and what
   shares a place moves together, joined by edges or not (the two sides of a split seam, a pocket on a shirt). Each
   seed offers its move, faded to nothing at the falloff distance, to the vertices over skin that faces the same way
   as its own (not to the next finger or the other thigh); a vertex takes the mean of what it is offered, each offer
   weighing as a power of its length, so that the deepest seeds count most without a step between two of them.
4. Every seed keeps the gap (`solve`): where the mean leaves a seed lower than its own move would, its offer grows
   and the field is made again; no vertex ever moves further than the longest of the seeds' own moves that reach it.
   What can't be had this way (a fold where the skin faces itself) takes its own move.
5. At every frame (`solve`): a seed whose deepest place over the frames is no better than before, or a neighbour
   newly under the skin, gets its place back, and the rest is made again.
6. Crossing faces (`face_pushes`, opt in): a face that crosses the skin with all its vertices outside it is sampled,
   and the move along its own normal that takes its deepest sample under the skin to the gap goes to its corners free
   to move, in proportion to that sample's barycentric weights (the least moves that give it: d_i = b_i m / sum of
   b_j^2 over the free corners). Only samples where the skin's normal is within 60 degrees of the face's count: across
   a thin part of the skin (an ear, the edge of a finger) the skin's normal lies along the face, a move along it would
   shear the face without clearing it, and the face is left. Each corner then takes where it shows plus that move as
   its whole move (`solve`'s `pushes`), and the cloth around follows it as it follows a seed. A push that would leave
   its corner short of what its own move gives it (a seed), or under the skin, is dropped, and the corner is no longer
   asked. The caller measures again and asks again, round after round, and keeps a round only if it leaves the
   crossing faces fewer or less deep (`crossing_score`, `lower`). A vertex left lower at a frame than the vertex pass
   left it there (`base`, `below`: deeper under the skin, newly under it, or a seed under the gap it reached), or the
   corner of a face turned over since then (`turned`), drops the pushes whose falloff reaches it (`undone`).
"""
from __future__ import annotations

import numpy as np

from .penetration import UNDER_MM

TOL_MM = 0.05              # a seed this close under the gap has reached it
STEPS = 4                  # moves per seed, each measured again
MAX_COND = 100.0           # J's condition number above this: near singular, the seed has no move of its own
MAX_AMPLIFY = 3.0          # a mesh move more than this many times the world move (at rest): none
CONTRIB_MIN = 1e-4         # Blender's Armature modifier deforms a vertex only when its weights add up to more
WARN_MM = 10.0             # a move longer than this may make the garment puffy in other poses
POWER = 2.0                # an offer weighs as this power of its length
THIN = 5.0                 # seeds closer than the falloff / THIN make one offer, the longest: the cost stays bounded
ROUNDS = 12                # times the offers may grow
MAX_RAISE = 3.0            # ... each up to this many times its seed's own move
EVEN = 8                   # times the moves are evened out along the cloth
SAMPLE_MM = 1.0            # a crossing face is sampled this finely...
MAX_SPLIT = 64             # ... with at most this many steps along a side (2145 samples)
FACE_BATCH = 100_000       # samples measured at once, at most (or one face's)
FACE_ROUNDS = 6            # times the crossing faces are measured and pushed again
FACE_PASSES = 12           # ... and at most this many passes for them, those that drop pushes included
FACING = 0.5               # a face moves along its normal only where the skin's is within 60 degrees of it

LEFT_HELD, LEFT_EDGEWISE = 1, 2                 # why a crossing face is left (`face_pushes`)

CLEARED, SHORT, UNDER, SKIPPED = 0, 1, 2, 3     # what became of a seed


def seeds(signed_mm, ambiguous, protected):
    """From the measurement at F frames (signed_mm, ambiguous: (F, V)) and the protected vertices (V,): (seed (V,)
    bool, the index of each vertex's deepest frame (V,), frozen (V,) bool, under at any frame (V,) bool)."""
    s = np.atleast_2d(np.asarray(signed_mm, np.float64))
    amb = np.atleast_2d(np.asarray(ambiguous, bool))
    under = (s < -UNDER_MM) & ~amb
    frozen = amb.any(0)
    under_any = under.any(0)
    seed = under_any & ~np.asarray(protected, bool) & ~frozen
    frame = np.argmin(np.where(under, s, np.inf), axis=0)      # the first of equal minima: the earliest frame
    return seed, frame, frozen, under_any


def trail(points, query, gap_mm: float, mm_per_unit: float, steps: int = STEPS):
    """The iterated move of world points (N, 3) above the skin. query(points (M, 3)) gives (signed_mm (M,),
    ambiguous (M,), unit pseudo-normal (M, 3), zero where there is none). Each step moves a point by (gap -
    clearance) along the normal, then measures it again; a point stops once within TOL_MM of the gap, or after an
    ambiguous query or one with no normal. Returns (candidates (N, steps + 1, 3), the start first; their clearance
    in mm (N, steps + 1); whether each was measured and unambiguous (N, steps + 1))."""
    start = np.array(points, np.float64).reshape(-1, 3)
    n = len(start)
    cand = np.repeat(start[:, None], steps + 1, axis=1)
    clear = np.full((n, steps + 1), -np.inf)
    valid = np.zeros((n, steps + 1), bool)
    c, amb, nrm = query(start)
    c, amb, nrm = np.asarray(c, np.float64), np.asarray(amb, bool), np.asarray(nrm, np.float64)
    clear[:, 0], valid[:, 0] = c, ~amb
    cur, cur_c, cur_n = start.copy(), c.copy(), nrm.copy()
    active = ~amb & (np.linalg.norm(cur_n, axis=1) > 0.5) & (cur_c < gap_mm - TOL_MM)
    for k in range(1, steps + 1):
        idx = np.flatnonzero(active)
        if not len(idx):
            break
        nxt = cur[idx] + ((gap_mm - cur_c[idx]) / mm_per_unit)[:, None] * cur_n[idx]
        c2, a2, n2 = query(nxt)
        c2, a2, n2 = np.asarray(c2, np.float64), np.asarray(a2, bool), np.asarray(n2, np.float64)
        cand[idx, k], clear[idx, k], valid[idx, k] = nxt, c2, ~a2
        cur[idx], cur_c[idx], cur_n[idx] = nxt, c2, n2
        active[idx] = ~a2 & (np.linalg.norm(n2, axis=1) > 0.5) & (c2 < gap_mm - TOL_MM)
    return cand, clear, valid


def status_of(clearance_mm, gap_mm: float, moved) -> np.ndarray:
    """What became of seeds measured at `clearance_mm` (N,): CLEARED, SHORT (not under the skin, short of the gap,
    a clearance of 0 included) or UNDER; SKIPPED where not `moved`."""
    c = np.asarray(clearance_mm, np.float64)
    out = np.where(c >= gap_mm - TOL_MM, CLEARED, np.where(c >= -UNDER_MM, SHORT, UNDER))
    out[~np.asarray(moved, bool)] = SKIPPED
    return out


def storable(co, moves):
    """Mesh moves (N, 3) as a float32 mesh holds them: from its coordinates co (N, 3), float32 values, to the float32
    nearest each new place."""
    co = np.asarray(co, np.float64)
    return (co + np.asarray(moves, np.float64)).astype(np.float32).astype(np.float64) - co


def carry(start, cand, valid, J, O, co, max_cond: float = MAX_COND, max_amplify: float = MAX_AMPLIFY):
    """Each seed's candidates (`trail`, the start first and left out) as mesh moves: carried back to the mesh (J d =
    candidate - start, `mesh_moves`), made storable (`storable`, from the mesh coordinates co (N, 3)) and checked
    again for amplification (O d against the move the candidate asked for). start (N, 3) world, J (N, 3, 3), O 4x4.
    Returns (D (N, steps + 1, 3), ok (N, steps + 1)): ok where a measured, unambiguous candidate gives a stored
    move that isn't zero; the start (column 0) is never ok."""
    start = np.asarray(start, np.float64).reshape(-1, 3)
    n, k = cand.shape[:2]
    D = np.zeros((n, k, 3))
    ok = np.zeros((n, k), bool)
    lin = np.asarray(O, np.float64)[:3, :3]
    for step in range(1, k):
        idx = np.flatnonzero(valid[:, step])
        if not len(idx):
            continue
        asked = cand[idx, step] - start[idx]
        d, good = mesh_moves(asked, J[idx], O, max_cond, max_amplify)
        d = storable(co[idx], d)
        good &= d.any(1) & (np.linalg.norm(d @ lin.T, axis=1)
                            <= max_amplify * np.linalg.norm(asked, axis=1) * (1.0 + 1e-9))
        D[idx, step], ok[idx, step] = np.where(good[:, None], d, 0.0), good
    return D, ok


def pick(D, ok, clear_mm, start_mm):
    """Each seed's move of its candidates D (N, K, 3) that are ok (N, K), by their clearance where they land,
    measured (N, K) (-inf for ambiguous): the clearest, if clearer than the start (start_mm (N,)); else none.
    Returns (d (N, 3), the clearance it lands at, or the start's)."""
    score = np.where(ok, np.asarray(clear_mm, np.float64), -np.inf)
    best = np.argmax(score, axis=1)
    rows = np.arange(len(D))
    c = score[rows, best]
    take = c > np.asarray(start_mm, np.float64)
    return np.where(take[:, None], D[rows, best], 0.0), np.where(take, c, start_mm)


def reach(start, query, gap_mm: float, mm_per_unit: float, J, O, co):
    """Each seed's own move: the mesh move (N, 3) that brings its world point start (N, 3) to the gap, or to the
    clearest place found on the way (`trail`), measured where the mesh can store it (`carry`, `pick`); zero where none
    is clearer than the start. J (N, 3, 3), O 4x4, co (N, 3) the mesh coordinates. Also the clearance in mm there."""
    cand, clear, valid = trail(start, query, gap_mm, mm_per_unit)
    D, ok = carry(start, cand, valid, J, O, co)
    landed = np.full(ok.shape, -np.inf)
    for k in range(1, ok.shape[1]):
        idx = np.flatnonzero(ok[:, k])
        if len(idx):
            c, amb, _ = query(start[idx] + np.einsum("nij,nj->ni", J[idx], D[idx, k]))
            landed[idx, k] = np.where(np.asarray(amb, bool), -np.inf, c)
    return pick(D, ok, landed, clear[:, 0])


def blend(groups, weights, bone_mats):
    """(V, 4, 4) each vertex's blend B of its bones' matrices, as Blender's Armature modifier makes it (linear
    skinning): groups (V, K) bone indices into bone_mats (N, 4, 4) (pose x inverse rest, armature space), -1 for
    none; weights (V, K). Weights above 0 count, normalized over their sum; a vertex whose weights add up to
    CONTRIB_MIN or less isn't deformed (B = identity)."""
    g = np.asarray(groups, np.int64).reshape(len(groups), -1)
    w = np.where(g >= 0, np.asarray(weights, np.float64).reshape(g.shape), 0.0)
    w = np.where(w > 0.0, w, 0.0)
    mats = np.asarray(bone_mats, np.float64).reshape(-1, 4, 4)
    out = np.tile(np.eye(4), (len(g), 1, 1))
    if not len(mats) or not g.shape[1]:
        return out
    m = mats[np.clip(g, 0, len(mats) - 1)]
    contrib = w.sum(1)
    on = contrib > CONTRIB_MIN
    out[on] = np.einsum("vk,vkij->vij", w[on], m[on]) / contrib[on, None, None]
    return out


def jacobians(B, A, O):
    """(N, 3, 3): the linear part of A B A^-1 O for each blend B (N, 4, 4); A and O are 4x4."""
    A = np.asarray(A, np.float64)
    return A[:3, :3] @ np.asarray(B, np.float64)[:, :3, :3] @ np.linalg.inv(A)[:3, :3] @ np.asarray(O)[:3, :3]


def posed(B, A, O, co):
    """World points (N, 3) of mesh points co (N, 3) deformed by blends B (N, 4, 4): A B A^-1 O co."""
    A, O = np.asarray(A, np.float64), np.asarray(O, np.float64)
    M = A @ np.asarray(B, np.float64) @ np.linalg.inv(A) @ O
    return np.einsum("nij,nj->ni", M[:, :3, :3], np.asarray(co, np.float64)) + M[:, :3, 3]


def mesh_moves(world, J, O, max_cond: float = MAX_COND, max_amplify: float = MAX_AMPLIFY):
    """The mesh moves d (N, 3) that show as the world moves (N, 3) through J (N, 3, 3): J d = world. Returns (d,
    ok (N,)): not ok (d = 0) where J's condition number is above max_cond, or where O d (the move at rest, O the
    garment's 4x4 world matrix) is longer than max_amplify times the world move."""
    world = np.asarray(world, np.float64).reshape(-1, 3)
    J = np.asarray(J, np.float64).reshape(-1, 3, 3)
    d = np.zeros_like(world)
    if not len(world):
        return d, np.zeros(0, bool)
    sv = np.linalg.svd(J, compute_uv=False)
    ok = (sv[:, -1] > 0) & (sv[:, 0] <= max_cond * sv[:, -1])
    if ok.any():
        d[ok] = np.linalg.solve(J[ok], world[ok][:, :, None])[:, :, 0]
    at_rest = np.linalg.norm(d @ np.asarray(O, np.float64)[:3, :3].T, axis=1)
    ok &= at_rest <= max_amplify * np.linalg.norm(world, axis=1) * (1.0 + 1e-9)
    d[~ok] = 0.0
    return d, ok


# ---------------------------------------------------------------- the field

def _cells(points, low, size: float) -> np.ndarray:
    return np.floor((points - low) / size).astype(np.int64)


def near(points, centres, radius: float):
    """(i, j, d): every pair of a point i of (N, 3) and a centre j of (M, 3) closer than `radius`, and their
    distance. The centres are sorted in cubes at least `radius` wide, so each point looks in 27 of them."""
    p, c = np.asarray(points, np.float64).reshape(-1, 3), np.asarray(centres, np.float64).reshape(-1, 3)
    none = np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    if not len(p) or not len(c) or not radius > 0.0:
        return none
    size = max(float(radius), float(np.ptp(c, axis=0).max()) / 1e5)     # few enough cubes to number them
    low = c.min(0) - size
    cc = _cells(c, low, size)
    dims = cc.max(0) + 2
    inside = np.flatnonzero(((p >= low) & (p < low + dims * size)).all(1))
    pc = _cells(p[inside], low, size)
    number = lambda q: (q[:, 0] * dims[1] + q[:, 1]) * dims[2] + q[:, 2]     # noqa: E731
    order = np.argsort(number(cc), kind="stable")
    keys = number(cc)[order]
    out = []
    for off in np.stack(np.meshgrid(*[(-1, 0, 1)] * 3, indexing="ij"), -1).reshape(-1, 3):
        q = pc + off
        at = np.flatnonzero(((q >= 0) & (q < dims)).all(1))
        first = np.searchsorted(keys, number(q[at]), "left")
        n = np.searchsorted(keys, number(q[at]), "right") - first
        i = np.repeat(inside[at], n)
        j = order[np.arange(n.sum()) + np.repeat(first - (np.cumsum(n) - n), n)]
        d = np.linalg.norm(p[i] - c[j], axis=1)
        hit = d < radius
        out.append((i[hit], j[hit], d[hit]))
    return tuple(np.concatenate(x) for x in zip(*out)) if out else none


def thin(points, normals, length, size: float) -> np.ndarray:
    """(N,) for each point the one that stands for it: the longest (`length` (N,)) of those in the same cube of side
    `size` whose skin faces the same way (the same side of a cube), the lowest index on a tie."""
    p, n = np.asarray(points, np.float64).reshape(-1, 3), np.asarray(normals, np.float64).reshape(-1, 3)
    if not len(p) or not size > 0.0:
        return np.arange(len(p))
    size = max(float(size), float(np.ptp(p, axis=0).max()) / 1e5)
    axis = np.argmax(np.abs(n), axis=1)
    facing = 2 * axis + (n[np.arange(len(n)), axis] > 0)
    q = _cells(p, p.min(0), size)
    dims = q.max(0) + 1
    _, cell = np.unique(((q[:, 0] * dims[1] + q[:, 1]) * dims[2] + q[:, 2]) * 6 + facing, return_inverse=True)
    cell = cell.ravel()
    order = np.lexsort((np.arange(len(p)), -np.asarray(length, np.float64), cell))
    first = np.r_[True, np.diff(cell[order]) > 0]
    return order[first][cell]


def fade(d, radius: float, facing) -> np.ndarray:
    """What is left of an offer at distance d (under `radius`), where the skin's normal and the seed's make a cosine
    `facing`: all of it on the seed, none at `radius`, flat at both ends; all up to 60 degrees apart, none from 90."""
    g = np.clip(2.0 * np.asarray(facing, np.float64), 0.0, 1.0)
    return (1.0 - (np.asarray(d, np.float64) / radius) ** 2) ** 2 * g * g * (3.0 - 2.0 * g)


class Field:
    """The moves of V vertices as one field, from the offers of some centres. Each group of centres (one per frame)
    is added with the points and the unit skin normals at that frame: of every vertex, and of the centres."""

    def __init__(self, n: int, radius: float):
        self.n, self.radius = n, float(radius)
        self.centres = 0
        self.pairs = np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)    # vertex, centre, what is left of it

    def add(self, points, normals, centres, centre_normals) -> None:
        i, j, d = near(points, centres, self.radius)
        f = fade(d, self.radius, (np.asarray(normals)[i] * np.asarray(centre_normals)[j]).sum(1))
        on = f > 0.0
        self.pairs = tuple(np.concatenate(x) for x in zip(self.pairs, (i[on], j[on] + self.centres, f[on])))
        self.centres += len(centres)

    def moves(self, offers) -> np.ndarray:
        """(V, 3) each vertex's move for the centres' offers (C, 3), mesh moves: their mean, faded, each weighing as
        its faded length to the POWER."""
        out = np.zeros((self.n, 3))
        offers = np.asarray(offers, np.float64)
        length = np.linalg.norm(offers, axis=1)
        if not length.any():
            return out
        i, j, f = self.pairs
        w = (f * length[j] / length.max()) ** POWER
        total = np.bincount(i, w, self.n)
        on = total > 0.0
        for k in range(3):
            out[on, k] = np.bincount(i, w * f * offers[j, k], self.n)[on] / total[on]
        return out

    def longest(self, offers) -> np.ndarray:
        """(V,) the length of the longest of the centres' offers (C, 3) that reach each vertex, not faded."""
        out = np.zeros(self.n)
        i, j, f = self.pairs
        np.maximum.at(out, i, np.linalg.norm(np.asarray(offers, np.float64), axis=1)[j])
        return out


def pieces(n: int, edges) -> np.ndarray:
    """(n,) the lowest vertex of the piece each of n vertices belongs to: those the edges (M, 2) join."""
    label = np.arange(n)
    while True:
        a, b = label[edges[:, 0]], label[edges[:, 1]]
        new = label.copy()
        np.minimum.at(new, np.maximum(a, b), np.minimum(a, b))
        while not np.array_equal(new, new[new]):
            new = new[new]
        if np.array_equal(new, label):
            return label
        label = new


def places(co):
    """(one vertex of each place, each vertex's place (V,)): the vertices with the same mesh coordinates in float32
    are one place (the copies of a vertex along a split seam)."""
    key = np.ascontiguousarray(np.asarray(co, np.float32).reshape(-1, 3) + 0.0)     # + 0.0: -0.0 and 0.0 are one
    _, one, place = np.unique(key.view(np.dtype((np.void, 12))).ravel(), return_index=True, return_inverse=True)
    return one, place.ravel()


class Cloth:
    """A garment's places (the vertices with the same mesh coordinates are one: the copies of a vertex along a split
    seam) and what ties them, to even moves out along: the edges, and between pieces no edge joins (a pocket on a
    shirt, a lining), places closer than an edge is long over skin that faces the same way. normals (F, V, 3): the
    unit skin normals at each vertex's nearest skin point, at each frame."""

    def __init__(self, co, edges, normals):
        self.one, self.place = places(co)                                # one vertex of each place; each one's
        self.n = len(self.one)
        e = self.place[np.asarray(edges, np.int64).reshape(-1, 2)]
        e = e[e[:, 0] != e[:, 1]]
        at = np.asarray(co, np.float64)[self.one]
        if len(e):
            i, j, _ = near(at, at, float(np.median(np.linalg.norm(at[e[:, 0]] - at[e[:, 1]], axis=1))))
            piece = pieces(self.n, e)
            apart = (i < j) & (piece[i] != piece[j])
            i, j = i[apart], j[apart]
            for n in normals:
                same = (n[self.one[i]] * n[self.one[j]]).sum(1) > 0.5
                i, j = i[same], j[same]
            e = np.concatenate([e, np.stack([i, j], axis=1)])
        e = np.unique(np.sort(e, axis=1) @ np.array([self.n, 1]))
        a, b = e // max(self.n, 1), e % max(self.n, 1)
        self.a, self.b = np.r_[a, b], np.r_[b, a]
        self.weight = 1.0 / np.linalg.norm(at[self.a] - at[self.b], axis=1)     # the closer, the more alike
        self.tied = np.bincount(self.a, minlength=self.n) > 0

    def most(self, values) -> np.ndarray:
        """(V,) the greatest of the values (V,), none below 0, at each vertex's place."""
        out = np.zeros(self.n, np.asarray(values).dtype)
        np.maximum.at(out, self.place, values)
        return out[self.place]

    def even(self, moves, held, turns: int) -> np.ndarray:
        """The moves (V, 3) evened out along the ties, `turns` times half way to the mean of the neighbours', over
        the places that move and aren't `held` (V,); a place takes its longest, its held vertices' first, and one that
        doesn't move stays."""
        order = np.lexsort((-np.linalg.norm(moves, axis=1), ~held, self.place))
        m = moves[order[np.r_[True, np.diff(self.place[order]) > 0]]] if len(order) else moves.copy()
        free = m.any(1)
        free[self.place[held]] = False
        free &= self.tied
        on, at = free[self.a], np.flatnonzero(free)
        a, b, w = (np.cumsum(free) - 1)[self.a[on]], self.b[on], self.weight[on]     # a: which of `at`
        total = np.bincount(a, w, len(at))[:, None]
        for _ in range(turns if len(at) else 0):
            mean = np.stack([np.bincount(a, w * m[b, k], len(at)) for k in range(3)], axis=1)
            m[at] = 0.5 * (m[at] + mean / total)
        return m[self.place]


class Shown:
    """What `solve` needs of a garment at one frame: its world points (V, 3), their clearance in mm and whether each
    is ambiguous (V,), the unit skin normals at each one's nearest skin point (V, 3), `query(points)` as in `trail`,
    `jacobians(ids)` (N, 3, 3) and O, the garment's world matrix."""

    def __init__(self, points, signed_mm, ambiguous, normals, query, jacobians, O):
        self.points, self.signed, self.ambiguous = points, np.asarray(signed_mm, np.float64), np.asarray(ambiguous)
        self.normals, self.query, self.jacobians, self.O = normals, query, jacobians, O

    def clearance(self, ids, moves) -> tuple[np.ndarray, np.ndarray]:
        """(clearance in mm, ambiguous) of vertices `ids` once moved by the mesh moves (N, 3)."""
        c, amb, _ = self.query(self.points[ids] + np.einsum("nij,nj->ni", self.jacobians(ids), moves))
        return np.asarray(c, np.float64), np.asarray(amb, bool)


def solve(co, edges, shown, seed, seed_frame, fixed, gap_mm: float, radius: float, mm_per_unit: float,
          pushes=None, dropped=None) -> np.ndarray:
    """The mesh moves (V, 3), storable in float32, of a garment with mesh coordinates co (V, 3): `shown` is a list of
    `Shown`, one per frame; seed (V,) bool and seed_frame (V,) come from `seeds`; `fixed` (V,) bool never moves, nor
    does what shares its place. `radius`: the falloff, in world units; 0 moves the seeds alone. `pushes`, if given:
    (mesh moves (V, 3), the frame each was asked at (V,), -1 where none was) that crossing faces ask of their corners
    (`face_pushes`): a corner takes that move as its whole move, a seed's own included, and the cloth around follows
    it as it follows a seed. A push that leaves a seed short of what its own move gives it at its frame, or another
    vertex under the skin at a frame, is dropped: the vertex moves as it would without it. `dropped` (V,) bool, if
    given, is set True for those."""
    co = np.asarray(co, np.float64)
    cloth = Cloth(co, edges, [s.normals for s in shown])
    fixed = cloth.most(np.asarray(fixed, bool))
    seed = np.asarray(seed, bool)
    push, push_frame = ((np.zeros((len(co), 3)), np.full(len(co), -1, np.int64)) if pushes is None else
                        (np.asarray(pushes[0], np.float64), np.asarray(pushes[1], np.int64)))
    ids = np.flatnonzero((seed | (push_frame >= 0)) & ~fixed)
    is_seed, pushed = seed[ids], push_frame[ids] >= 0
    at_frame = np.where(is_seed, np.asarray(seed_frame)[ids], push_frame[ids])
    own, want = np.zeros((len(ids), 3)), np.where(is_seed, 0.0, -np.inf)     # a corner alone wants nothing measured
    size = np.zeros(len(ids))                                    # how far, in mm, its own move takes a seed
    reached, reached_size = np.zeros((len(ids), 3)), np.zeros(len(ids))      # the same, without the pushes
    per_frame = [(shown[f], np.flatnonzero(at_frame == f)) for f in np.unique(at_frame)]
    for s, at in per_frame:
        J, sd = s.jacobians(ids[at]), is_seed[at]
        if sd.any():
            v = ids[at[sd]]
            reached[at[sd]], want[at[sd]] = reach(s.points[v], s.query, gap_mm, mm_per_unit, J[sd], s.O, co[v])
        reached_size[at] = np.linalg.norm(np.einsum("nij,nj->ni", J, reached[at]), axis=1) * mm_per_unit
        own[at] = np.where(pushed[at, None], push[ids[at]], reached[at])
        size[at] = np.linalg.norm(np.einsum("nij,nj->ni", J, own[at]), axis=1) * mm_per_unit
    slack = np.where(want >= gap_mm - TOL_MM, want - (gap_mm - TOL_MM), TOL_MM)     # what a seed may lack of it
    before = np.min([s.signed for s in shown], axis=0)           # each vertex's deepest, over the frames
    was_under = np.any([(s.signed < -UNDER_MM) & ~s.ambiguous for s in shown], axis=0)
    alone = (radius <= 0.0) | pushed                             # takes its own move, not the field's
    field, offered, stands = _offers(per_frame, ids, own, fixed, radius)
    scale = np.ones(len(ids))                                    # how far each offer has grown
    while True:
        moves = _follow(co, cloth, field, offered, stands, scale, ids, own, want, slack, size, alone, fixed, per_frame)
        moved = np.flatnonzero(moves.any(1))
        after, under = np.full(len(co), np.inf), np.zeros(len(co), bool)
        for s in shown if len(moved) else ():
            c, amb = s.clearance(moved, moves[moved])
            after[moved] = np.minimum(after[moved], np.where(amb, -np.inf, c))
            under[moved] |= (c < -UNDER_MM) & ~amb
        drop = pushed & ~is_seed & under[ids]                     # a push may leave nothing it moves under the skin
        for s, at in per_frame:
            at = at[pushed[at] & is_seed[at]]                    # nor a seed short of what its own move gives it,
            if len(at):                                          # nor under the skin if that move takes it out
                c, amb = s.clearance(ids[at], moves[ids[at]])
                low = want[at] - slack[at]
                drop[at] = amb | (c < np.where(want[at] >= -UNDER_MM, np.maximum(low, -UNDER_MM), low))
        if drop.any():                                           # (each pass drops pushes, never adds: it ends)
            pushed &= ~drop
            own[drop], size[drop], alone[drop] = reached[drop], reached_size[drop], radius <= 0.0
            if dropped is not None:
                dropped[ids[drop]] = True
            field, offered, stands = _offers(per_frame, ids, own, fixed, radius)
            scale[:] = 1.0
            continue
        worse = np.flatnonzero(is_seed & moves[ids].any(1) & ~(after[ids] > before[ids]))
        back = under & ~was_under                                # a neighbour newly under
        back[ids[worse[alone[worse]]]] = True                    # a seed no better even on its own move
        if not back.any() and not len(worse):
            return moves
        alone[worse], scale[stands[worse]] = True, 1.0           # (each pass takes a vertex one step further: it ends)
        fixed |= cloth.most(back)
        if fixed[ids[offered]].any():                            # another seed offers for those it stood for
            field, offered, stands = _offers(per_frame, ids, own, fixed, radius)
            scale[:] = 1.0


def _offers(per_frame, ids, own, fixed, radius: float):
    """What the seeds free to move offer: (the field; the seeds that offer, in its order; the one that offers for each
    seed). Those close together make one offer, the longest."""
    field = Field(len(fixed), radius)
    offered, stands = [np.zeros(0, np.int64)], np.arange(len(ids))
    for s, at in per_frame if radius > 0.0 else ():
        at = at[~fixed[ids[at]] & own[at].any(1)]
        p, n = s.points[ids], s.normals[ids]
        stands[at] = at[thin(p[at], n[at], np.linalg.norm(own[at], axis=1), radius / THIN)]
        c = np.unique(stands[at])
        field.add(s.points, s.normals, p[c], n[c])
        offered.append(c)
    return field, np.concatenate(offered), stands


def _follow(co, cloth, field, offered, stands, scale, ids, own, want, slack, size, alone, fixed, per_frame):
    """The field's moves (V, 3), evened out along the cloth, the offers grown until every seed is as clear as its own
    move makes it (`want`, in mm, less `slack`), and no vertex moved further than the longest own move that reaches
    it. A seed that can't be joins those `alone`, which take their own move; the cloth evens out around them. `alone`
    and `scale`, how far each offer has grown, are changed in place."""
    most = cloth.most(field.longest(own[offered]))
    free = ~fixed[ids]
    turn = 0
    while True:
        moves = field.moves(own[offered] * scale[offered, None])
        moves[ids[alone]] = own[alone]
        moves[fixed] = 0.0
        held = fixed.copy()
        held[ids[alone]] = True
        moves = cloth.even(moves, held, EVEN)
        length = np.linalg.norm(moves, axis=1)
        far = (length > most) & ~cloth.most(held)
        moves[far] *= (most[far] / length[far])[:, None]
        moves = storable(co, moves)
        low = np.zeros(len(ids))                                 # how far each seed is under what it wants, in mm
        for s, at in per_frame:
            at = at[free[at] & ~alone[at] & (want[at] > -np.inf)]
            if len(at):
                c, amb = s.clearance(ids[at], moves[ids[at]])
                low[at] = np.where(amb, np.inf, want[at] - c)
        short = low > slack
        if not short.any():
            return moves
        grow = np.flatnonzero(short & np.isfinite(low) & (size[stands] > 0.0) & (scale[stands] < MAX_RAISE))
        if turn < ROUNDS and len(grow):
            turn += 1
            more = np.zeros(len(ids))                            # the most that those an offer stands for lack
            np.maximum.at(more, stands[grow], low[grow] / size[stands[grow]])
            scale[:] = np.minimum(scale + more, MAX_RAISE)
        else:
            alone |= short
            scale[stands[short]] = 1.0                           # they asked for more in vain; those it did help
            turn = ROUNDS // 2                                   # ask again, in half as many rounds


# ---------------------------------------------------------------- crossing faces

def face_samples(n: int) -> np.ndarray:
    """(S, 3) the barycentric weights of a triangle's points on a grid of n steps along each side, its corners
    included."""
    i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    keep = (i + j) <= n
    i, j = i[keep], j[keep]
    return np.stack([n - i - j, i, j], axis=1) / float(n)


def face_pushes(corners, points, movable, query, gap_mm: float, mm_per_unit: float):
    """The world moves (V, 3) that the triangles `corners` (T, 3), vertex numbers into the world points (V, 3), ask
    of their corners to take each one's deepest point under the skin to the gap; zero where none is asked. Each
    triangle is sampled every SAMPLE_MM, in at most MAX_SPLIT steps along a side, FACE_BATCH samples measured at a
    time. A triangle moves along its own normal, on the side of the skin's normal at the sample: its corners then
    stay where they are in its plane, so its own move never shears it or turns it over (a corner it shares may take
    another triangle's longer move: `turned`). A sample counts where the skin's normal
    there is within 60 degrees of that normal (a cosine of FACING or more); its move m is (gap - clearance) along it,
    which takes it no further than needed over skin that curves away from the face (a bump), and short of it over
    skin that slants: the next round measures again. The deepest under the skin (measured, unambiguous, with a normal)
    whose move its corners free to move (`movable` (V,) bool) can give without one of them moving more than
    MAX_AMPLIFY times as far splits that move among them: d_i = b_i m / sum of b_j^2 over those corners, so the
    sample moves by m. A corner asked by several triangles takes the longest move. query is as in `trail`.
    Also (T,) the triangles left: LEFT_EDGEWISE where no sample under the skin faces the triangle's way (a thin part
    of the skin, an ear or the edge of a finger, crossing it edgewise: moving the triangle along its normal can't
    clear it), LEFT_HELD where its free corners can't give one that does, 0 for the others; and (T,) the depth of its
    deepest sample under the skin, in mm (0 where none is)."""
    t = np.asarray(corners, np.int64).reshape(-1, 3)
    p = np.asarray(points, np.float64).reshape(-1, 3)
    free = np.asarray(movable, bool)
    out, longest = np.zeros_like(p), np.zeros(len(p))
    left, depth = np.zeros(len(t), np.int8), np.zeros(len(t))
    if not len(t):
        return out, left, depth
    tp = p[t]
    normal = np.cross(tp[:, 1] - tp[:, 0], tp[:, 2] - tp[:, 0])
    area = np.linalg.norm(normal, axis=1)
    normal = normal / np.where(area > 0.0, area, 1.0)[:, None]  # zero for a triangle without area: none faces it
    side = np.linalg.norm(tp - tp[:, [1, 2, 0]], axis=2).max(1) * mm_per_unit
    split = np.clip(np.ceil(side / SAMPLE_MM), 1, MAX_SPLIT).astype(np.int64)
    count = (split + 1) * (split + 2) // 2                       # samples of each
    grids = {n: face_samples(n) for n in np.unique(split)}
    k0 = 0
    while k0 < len(t):                                           # FACE_BATCH samples at a time, at least one face
        k1 = k0 + max(1, int(np.searchsorted(np.cumsum(count[k0:]), FACE_BATCH, side="right")))
        bary = [grids[n] for n in split[k0:k1]]
        start = np.cumsum([0] + [len(b) for b in bary])
        b_all = np.concatenate(bary)
        c, amb, nrm = query(np.einsum("sk,skj->sj", b_all, np.repeat(tp[k0:k1], np.diff(start), axis=0)))
        c, amb, nrm = np.asarray(c, np.float64), np.asarray(amb, bool), np.asarray(nrm, np.float64)
        under = (c < -UNDER_MM) & ~amb & (np.linalg.norm(nrm, axis=1) > 0.5)
        for j in np.flatnonzero(np.add.reduceat(under, start[:-1]) > 0):
            k, rows = k0 + j, np.arange(start[j], start[j + 1])[under[start[j]:start[j + 1]]]
            depth[k] = -float(c[rows].min())
            bf = b_all[rows] * free[t[k]]                         # the weights of the free corners
            s2 = (bf * bf).sum(1)
            amplify = np.where(s2 > 0.0, bf.max(1) / np.where(s2 > 0.0, s2, 1.0), np.inf)
            cos = nrm[rows] @ normal[k]
            facing = np.abs(cos) >= FACING
            need = ((gap_mm - c[rows]) / mm_per_unit * np.where(cos < 0.0, -1.0, 1.0))[:, None] * normal[k]
            ok = facing & (amplify <= MAX_AMPLIFY)
            if not ok.any():
                left[k] = LEFT_HELD if facing.any() else LEFT_EDGEWISE
                continue
            best = int(np.argmax(np.where(ok, np.linalg.norm(need, axis=1), -np.inf)))
            d = (bf[best] / s2[best])[:, None] * need[best]
            for corner, move in zip(t[k], d):
                n = float(np.linalg.norm(move))
                if n > longest[corner]:
                    out[corner], longest[corner] = move, n
        k0 = k1
    return out, left, depth


def crossing_score(frames) -> tuple[int, float]:
    """(how many, how deep, in mm) a garment's crossing faces are over the frames measured, as `lower` weighs them:
    `frames` lists, per frame, (the polygon of each crossing triangle (T,), the depth of its deepest sample (T,), as
    `face_pushes` gives it). A polygon counts once, as the Penetration Report counts it, at its deepest over its
    triangles and the frames."""
    deepest: dict[int, float] = {}
    for polys, depth in frames:
        for p, d in zip(np.asarray(polys, np.int64).tolist(), np.asarray(depth, np.float64).tolist()):
            deepest[p] = max(deepest.get(p, 0.0), d)
    return len(deepest), float(sum(deepest.values()))


def lower(now, then) -> bool:
    """Whether the crossing faces of a garment, (count, depth in mm) `now` (`crossing_score`), are fewer or less deep
    than `then`, and neither more nor deeper: a face round is kept only then. Less deep means by more than TOL_MM."""
    (n, d), (n0, d0) = now, then
    return n <= n0 and d <= d0 + 1e-9 and (n < n0 or d < d0 - TOL_MM)


def turned(before, after, tris) -> np.ndarray:
    """(V,) bool: the corners of the triangles `tris` (T, 3), vertex numbers into the points before and after (V, 3),
    that turned over between the two: their normals 90 degrees apart or more, or no area left (a triangle without
    area before is left out). A face round may tilt a face whose corner it shares with one it pushes, never turn it
    over (`undone`)."""
    t = np.asarray(tris, np.int64).reshape(-1, 3)
    b, a = np.asarray(before, np.float64).reshape(-1, 3), np.asarray(after, np.float64).reshape(-1, 3)
    out = np.zeros(len(b), bool)
    if not len(t):
        return out
    n0 = np.cross(b[t[:, 1]] - b[t[:, 0]], b[t[:, 2]] - b[t[:, 0]])
    n1 = np.cross(a[t[:, 1]] - a[t[:, 0]], a[t[:, 2]] - a[t[:, 0]])
    over = (np.einsum("ij,ij->i", n0, n1) <= 0.0) & (np.linalg.norm(n0, axis=1) > 0.0)
    out[t[over].ravel()] = True
    return out


def base(signed_mm, ambiguous, kept, gap_mm: float) -> np.ndarray:
    """(V,) float32 at a frame, from where the vertex pass leaves a garment there (signed_mm, ambiguous): the lowest
    each vertex may go in the face rounds (`below`), in mm. A vertex under the skin: TOL_MM deeper; a seed whose frame
    this is (`kept` (V,) bool): TOL_MM under the gap, or under where it is if short of it, never under the skin; any
    other: not under."""
    s, amb = np.asarray(signed_mm, np.float64), np.asarray(ambiguous, bool)
    floor = np.where(np.asarray(kept, bool) & ~amb, np.maximum(np.minimum(s, gap_mm) - TOL_MM, -UNDER_MM), -UNDER_MM)
    return np.where((s < -UNDER_MM) & ~amb, s - TOL_MM, floor).astype(np.float32)


def below(signed_mm, ambiguous, floor) -> np.ndarray:
    """(V,) bool: the vertices lower than `floor` (`base`) at a frame (signed_mm, ambiguous), measured."""
    return ~np.asarray(ambiguous, bool) & (np.asarray(signed_mm, np.float64) < floor)


def undone(points, worse, push_frame, radius: float) -> np.ndarray:
    """(V,) bool: the pushes to drop when the vertices `worse` (V,) bool are lower than the vertex pass left them
    (`below`): each of them that is pushed, and each push whose falloff reaches one of them at the frame it
    was asked at (closer than the radius, and the cube that `thin` makes stand for it; points: the vertices (V, 3) at
    each frame); if none, every push."""
    push_frame = np.asarray(push_frame, np.int64)
    worse = np.asarray(worse, bool)
    pushed = push_frame >= 0
    out = pushed & worse
    reach = float(radius) * (1.0 + np.sqrt(3.0) / THIN)
    w = np.flatnonzero(worse)
    for f in np.unique(push_frame[pushed]) if reach > 0.0 and len(w) else ():
        at = np.flatnonzero(push_frame == f)
        pts = np.asarray(points[f], np.float64)
        _, j, _ = near(pts[w], pts[at], reach)
        out[at[j]] = True
    if worse.any() and not out.any():
        out = pushed.copy()
    return out


def after(under_before, under_after, seed, fixed) -> dict:
    """The vertices under the skin after the push, split: seeds still under, vertices newly under (not under at
    any frame before), and protected or frozen vertices (`fixed`) that were under before and stay. (V,) bool each."""
    before, now = np.asarray(under_before, bool), np.asarray(under_after, bool)
    return {"seeds": now & np.asarray(seed, bool), "new": now & ~before,
            "fixed": now & before & np.asarray(fixed, bool)}

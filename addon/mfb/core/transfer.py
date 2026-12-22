"""Expression Transfer (#92): carry an expression's movement from one MetaHuman's face to another's.

Heads of the same MetaHuman version share one topology, so each vertex has the same place on every face. A vertex's
movement on the source face is read in the skin's own directions there (along the surface and out of it), then put
back along the skin's directions at the same vertex of the target face, scaled by how much larger or smaller the face
is around it. A smile on a narrow face then pulls the mouth corners along a wider face's skin, as far as that face's
size asks for. No bpy.
"""
from __future__ import annotations

import numpy as np

TURN_SCALE, TURN, SCALE, AS_IS = "TURN_SCALE", "TURN", "SCALE", "AS_IS"
ADAPT = (TURN_SCALE, TURN, SCALE, AS_IS)
TRANSLATION, ROTATION = slice(0, 3), slice(3, 6)        # of a joint delta's 9 values; the last 3 are scale
ROUNDS = 20             # rings of neighbours the fitted maps are smoothed over: a map that changes from one vertex to
                        # the next shears a large movement (an open jaw) and turns small triangles inside out
NORMAL_WEIGHT = 1e-3    # of the normal against the edges in a vertex's map: only enough to settle a flat spot


def faces_as_positions(faces, layout_positions) -> list[np.ndarray]:
    """A DNA mesh's faces (layout indexes) as position indexes."""
    lp = np.asarray(layout_positions, np.int64)
    return [lp[np.asarray(f, np.int64)] for f in faces]


class Surface:
    """A mesh's faces (position indexes) and `count` vertices: what Transfer needs of the topology, the same on both
    faces."""

    def __init__(self, faces, count: int):
        self.count = count
        faces = [np.asarray(f, np.int64) for f in faces if len(f) >= 3]
        self.tris = np.array([(f[0], f[i], f[i + 1]) for f in faces for i in range(1, len(f) - 1)],
                             np.int64).reshape(-1, 3)
        pairs = np.concatenate([np.stack([f, np.roll(f, -1)], 1) for f in faces]) if faces \
            else np.zeros((0, 2), np.int64)
        self.edges = np.unique(np.sort(pairs, 1), axis=0)
        self.degree = np.bincount(self.edges.ravel(), minlength=count)

    def normals(self, points: np.ndarray) -> np.ndarray:
        """(P, 3) unit vertex normals, weighted by the triangles' areas; (0, 0, 1) where there are none."""
        p = np.asarray(points, np.float64)
        a, b, c = p[self.tris[:, 0]], p[self.tris[:, 1]], p[self.tris[:, 2]]
        fn = np.cross(b - a, c - a)
        n = np.zeros((self.count, 3))
        for k in range(3):
            np.add.at(n, self.tris[:, k], fn)
        size = np.linalg.norm(n, axis=1)
        out = np.tile([0.0, 0.0, 1.0], (self.count, 1))
        ok = size > 1e-20
        out[ok] = n[ok] / size[ok, None]
        return out

    def edge_size(self, points: np.ndarray) -> np.ndarray:
        """(P,) the mean length of the edges at each vertex; 0 where there are none."""
        p = np.asarray(points, np.float64)
        e = self.edges
        length = np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1)
        total = np.bincount(e.ravel(), np.repeat(length, 2), self.count)
        return np.where(self.degree > 0, total / np.maximum(self.degree, 1), 0.0)

    def smooth(self, values: np.ndarray, rounds: int) -> np.ndarray:
        """Each vertex's values (P, ...) averaged with its neighbours', `rounds` times."""
        v = np.asarray(values, np.float64)
        e = self.edges
        flat = v.reshape(len(v), -1).T.copy()
        count = self.degree + 1.0
        for _ in range(rounds):
            flat = np.stack([(c + np.bincount(e[:, 0], c[e[:, 1]], self.count)
                              + np.bincount(e[:, 1], c[e[:, 0]], self.count)) / count for c in flat])
        return flat.T.reshape(v.shape)

    def gradients(self, source: np.ndarray, target: np.ndarray, rounds: int = ROUNDS) -> np.ndarray:
        """(P, 3, 3) how the skin around each vertex maps from the source face to the target: the linear map that
        best takes the source's edges there onto the target's (least squares; the normal onto the target's normal,
        grown as the edges around it grow, weighs in a little: NORMAL_WEIGHT), smoothed over `rounds` rings of
        neighbours. k R for a target that is the
        source turned by R and k times larger; it stretches sideways where the target is wider. The face's overall
        size ratio where a vertex has no edges."""
        s, t = np.asarray(source, np.float64), np.asarray(target, np.float64)
        e = self.edges
        es, et = s[e[:, 1]] - s[e[:, 0]], t[e[:, 1]] - t[e[:, 0]]
        ss = np.zeros((self.count, 3, 3))
        ts = np.zeros((self.count, 3, 3))
        outer_s, outer_t = np.einsum("ei,ej->eij", es, es), np.einsum("ei,ej->eij", et, es)
        for k in range(2):
            np.add.at(ss, e[:, k], outer_s)
            np.add.at(ts, e[:, k], outer_t)
        hs, ht = self.edge_size(s), self.edge_size(t)
        grow = np.where(hs > 1e-20, ht / np.where(hs > 1e-20, hs, 1.0), 1.0)
        ns, nt = self.normals(s), self.normals(t)
        w = (NORMAL_WEIGHT * hs ** 2 * np.maximum(self.degree, 1))[:, None, None]
        ss += w * np.einsum("pi,pj->pij", ns, ns)
        ts += w * np.einsum("pi,pj->pij", nt * grow[:, None], ns)
        out = np.tile(np.eye(3) * size_ratio(s, t), (self.count, 1, 1))
        ok = (self.degree > 0) & (hs > 1e-20)
        out[ok] = ts[ok] @ np.linalg.inv(ss[ok])
        return self.smooth(out, rounds)


def scale_ratio(surface: Surface, source: np.ndarray, target: np.ndarray, rounds: int = ROUNDS) -> np.ndarray:
    """(P,) how much larger the target face is than the source around each vertex (the edges there), smoothed over
    `rounds` rings of neighbours so a single long edge doesn't make a spike; the face's overall ratio where the
    source has no edges."""
    s, t = surface.edge_size(source), surface.edge_size(target)
    whole = size_ratio(source, target)
    r = np.where(s > 1e-20, t / np.where(s > 1e-20, s, 1.0), whole)
    return surface.smooth(r, rounds)


def size_ratio(source: np.ndarray, target: np.ndarray) -> float:
    """How much larger the target's points spread than the source's (root mean square from their centres)."""
    def spread(p):
        p = np.asarray(p, np.float64)
        return float(np.sqrt(((p - p.mean(0)) ** 2).sum(1).mean())) if len(p) else 0.0
    s = spread(source)
    return spread(target) / s if s > 1e-20 else 1.0


def turns(gradients: np.ndarray) -> np.ndarray:
    """(P, 3, 3) the turn in each map (polar decomposition): what's left of it without stretching or scaling."""
    u, _, vt = np.linalg.svd(gradients)
    r = u @ vt
    flip = np.linalg.det(r) < 0
    u[flip, :, 2] *= -1
    r[flip] = u[flip] @ vt[flip]
    return r


def transfer(surface: Surface, source: np.ndarray, move: np.ndarray, target: np.ndarray, adapt: str = TURN_SCALE,
             strength: float = 1.0, unit: float = 1.0, rounds: int = ROUNDS) -> np.ndarray:
    """(P, 3) the target face's movement for the source face's `move` (both from their neutrals `source` and
    `target`, each in its own space). `adapt`: TURN_SCALE maps each vertex's movement as the skin around it maps from
    one face to the other (Surface.gradients: turned with it, and stretched where it is wider or taller); TURN only
    turns it, SCALE only scales it by the size around it, AS_IS copies it. `unit`: target units in a source unit, for
    TURN and AS_IS (the others have it already). `strength` times all of it."""
    if adapt not in ADAPT:
        raise ValueError(f"adapt: one of {ADAPT}, not {adapt!r}")
    move = np.asarray(move, np.float64)
    if adapt == TURN_SCALE:
        move = np.einsum("pij,pj->pi", surface.gradients(source, target, rounds), move)
    elif adapt == TURN:
        move = np.einsum("pij,pj->pi", turns(surface.gradients(source, target, rounds)), move) * unit
    elif adapt == SCALE:
        move = move * scale_ratio(surface, source, target, rounds)[:, None]
    else:
        move = move * unit
    return strength * move


def flipped(surface: Surface, neutral: np.ndarray, posed: np.ndarray) -> np.ndarray:
    """(T,) the triangles the pose turns inside out: their facing turned more than 90 degrees from the neutral's."""
    def facing(p):
        p = np.asarray(p, np.float64)
        a, b, c = p[surface.tris[:, 0]], p[surface.tris[:, 1]], p[surface.tris[:, 2]]
        return np.cross(b - a, c - a)
    before, after = facing(neutral), facing(posed)
    sized = (np.linalg.norm(before, axis=1) > 1e-20) & (np.linalg.norm(after, axis=1) > 1e-20)
    return sized & (np.einsum("ti,ti->t", before, after) < 0)


def made_inside_out(surface: Surface, source: np.ndarray, source_posed: np.ndarray, target: np.ndarray,
                    target_posed: np.ndarray) -> int:
    """How many triangles the transferred pose turns inside out on the target where the source's doesn't: a crossed
    lip, a lid through the eye."""
    return int((flipped(surface, target, target_posed) & ~flipped(surface, source, source_posed)).sum())


def joint_column(column: dict[int, np.ndarray], joints: dict[int, int], ratio: float,
                 rotation: float = 1.0) -> dict[int, np.ndarray]:
    """A source expression's joint deltas ({joint: 9 values}) for the target: each joint by `joints` (source index:
    target index; one the target lacks is left out), its translation times `ratio` (the faces' size ratio, in target
    units per source unit), its rotation times `rotation` (target rotation units in a source one). Scale as it is."""
    out = {}
    for j, vals in column.items():
        if j not in joints:
            continue
        v = np.asarray(vals, np.float64).copy()
        v[TRANSLATION] *= ratio
        v[ROTATION] *= rotation
        out[joints[j]] = v.astype(np.float32)
    return out

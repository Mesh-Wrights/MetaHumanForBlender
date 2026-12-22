"""Clothing Correctives maths: a garment's linear skinning, and how a fix sculpted on the posed garment becomes a shape
key at rest that the body pose plays. No bpy: the operators are in blender/clothing_correctives.py.

A garment bound to the body is deformed by linear skinning, as Blender's Armature modifier and Unreal do it:
    posed(v) = M_v @ rest(v),   M_v = sum_b w_vb * B_b / sum_b w_vb   (the identity where v has no weight)
with B_b each bone's deform matrix (4 x 4, in the garment's own space). A fix moves posed points by d_v. The shape key
that gives that move in the pose is d_v taken back through M_v (its 3 x 3 part: a key offset is a direction) and
divided by the pose's weight then, since the key plays at that weight.
"""
from __future__ import annotations

import numpy as np

LEAST = 0.1             # a pose this far on counts: below it the fix would be scaled up more than 10 times
MOVED = 1e-6            # a point moved less than this (in the garment's units) isn't moved


def skin_matrices(count: int, vertices, bones, weights, matrices) -> np.ndarray:
    """Each vertex's skinning matrix (count x 4 x 4), from its weights as (vertex, bone, weight) triples and the
    bones' deform matrices (bones x 4 x 4). Weights are normalized per vertex; a vertex with none stays put."""
    v = np.asarray(vertices, np.int64)
    b = np.asarray(bones, np.int64)
    w = np.asarray(weights, np.float64)
    mats = np.asarray(matrices, np.float64).reshape(-1, 4, 4)
    keep = w > 0.0
    v, b, w = v[keep], b[keep], w[keep]
    total = np.bincount(v, weights=w, minlength=count)
    out = np.zeros((count, 4, 4))
    np.add.at(out, v, w[:, None, None] * mats[b])
    has = total > 0.0
    out[has] /= total[has][:, None, None]
    out[~has] = np.eye(4)
    return out


def deform(points, m) -> np.ndarray:
    """Points (n x 3) through their skinning matrices."""
    p = np.asarray(points, np.float64)
    return np.einsum("nij,nj->ni", m[:, :3, :3], p) + m[:, :3, 3]


def to_rest(m, moves) -> np.ndarray:
    """Posed moves (n x 3) taken back to rest through each vertex's skinning (its 3 x 3 part). A vertex whose matrix
    has collapsed (weights that cancel out) keeps its move as it is."""
    a = np.array(m[:, :3, :3], np.float64)
    d = np.asarray(moves, np.float64)
    det = np.linalg.det(a)
    bad = np.abs(det) < 1e-9
    a[bad] = np.eye(3)
    return np.linalg.solve(a, d[..., None])[..., 0]


def corrective(old, rest_moves, weight: float) -> np.ndarray:
    """A shape key's new offsets: its old ones (n x 3, zeros for a new key) plus the moves at rest, for a key that
    plays at `weight` in the pose sculpted. Moves under MOVED are left out, so what wasn't touched stays exact."""
    if weight < LEAST:
        raise ValueError(f"weight {weight:.3f} below {LEAST}")
    d = np.asarray(rest_moves, np.float64)
    d = np.where(np.linalg.norm(d, axis=1, keepdims=True) < MOVED, 0.0, d)
    return np.asarray(old, np.float64) + d / float(weight)


def strongest(weights: dict[str, float], least: float = 0.01, count: int = 5) -> list[tuple[str, float]]:
    """The poses most on, strongest first: (name, weight) above `least`, the rest pose ("default") left out."""
    on = [(n, float(w)) for n, w in weights.items() if w > least and n != "default"]
    return sorted(on, key=lambda nw: (-nw[1], nw[0]))[:count]

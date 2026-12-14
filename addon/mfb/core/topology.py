"""Whether a mesh keeps the vertex order of a DNA mesh, read from its edges.

The editors match a mesh to the DNA by vertex number. A mesh with the right vertex count in another order (sorted,
separated and joined, saved by another app) would give a broken shape, and neither the count nor the points tell.

The edges do, but not by asking for the same ones: a triangulated copy has more, one with deleted faces has fewer, and
both are in the right order. A vertex is out of place when both are true:
- one of its edges joins two vertices that share no face of the DNA mesh (an edge or a diagonal of a face would);
- one of the edges it has in the DNA mesh is missing.

This is a guess from the topology. Faces rebuilt with other edges over the same vertices look out of place too. An
order that maps the mesh onto itself (left and right exchanged) doesn't, nor do two vertices exchanged where there are
too few faces around them to tell (next to an open edge of a coarse mesh, or where faces were deleted).
"""
from __future__ import annotations

import numpy as np


def _keys(a, b, count: int) -> np.ndarray:
    """One sorted, unique number per undirected edge (a, b) between two different vertices."""
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    return np.unique((lo * count + hi)[lo != hi])


_recent: list = []          # [(faces, layout_positions, count, their _face_pairs)], the last used first
KEPT = 8                    # a head's LODs


def _known_pairs(faces, layout_positions, count: int) -> tuple[np.ndarray, np.ndarray]:
    """_face_pairs of a DNA mesh, kept for the next calls with these very objects: a collection of shapes asks for the
    same head's again and again. Nothing changes a DNA mesh's faces once it is read."""
    for i, (f, lp, n, found) in enumerate(_recent):
        if f is faces and lp is layout_positions and n == count:
            _recent.insert(0, _recent.pop(i))
            return found
    _recent.insert(0, (faces, layout_positions, count, _face_pairs(faces, layout_positions, count)))
    del _recent[KEPT:]
    return _recent[0][3]


def _face_pairs(faces, layout_positions, count: int) -> tuple[np.ndarray, np.ndarray]:
    """(the edges of the faces, every two vertices that share a face), as _keys. `faces` are layout indexes per face,
    as a DNA mesh stores them."""
    sizes = np.fromiter((len(f) for f in faces), np.int64, len(faces))
    corners = np.asarray(layout_positions, np.int64)[np.concatenate(faces).astype(np.int64)]
    starts = np.cumsum(sizes) - sizes
    edges, pairs = [], []
    for n in np.unique(sizes).tolist():
        at = corners[starts[sizes == n][:, None] + np.arange(n)]
        for i in range(n):
            for j in range(i + 1, n):
                pairs.append((at[:, i], at[:, j]))
                if j == i + 1 or (i == 0 and j == n - 1):
                    edges.append(pairs[-1])

    def keys(found):
        if not found:
            return np.zeros(0, np.int64)
        return _keys(np.concatenate([a for a, _ in found]), np.concatenate([b for _, b in found]), count)
    return keys(edges), keys(pairs)


def out_of_place(edges, faces, layout_positions, count: int) -> np.ndarray:
    """The vertices of a mesh that look out of place (see the module's docstring), sorted: none if it has the order of
    the DNA mesh (`faces`, `layout_positions`, `count` vertices). `edges` (E, 2) are the mesh's, and it has `count`
    vertices too. A mesh without edges can't be told: none."""
    e = np.asarray(edges, np.int64).reshape(-1, 2)
    if not len(e) or not len(faces):
        return np.zeros(0, np.int64)
    have = _keys(e[:, 0], e[:, 1], count)
    own, near = _known_pairs(faces, layout_positions, count)
    stray, missing = np.setdiff1d(have, near, True), np.setdiff1d(own, have, True)
    return np.intersect1d(np.concatenate(np.divmod(stray, count)), np.concatenate(np.divmod(missing, count)))

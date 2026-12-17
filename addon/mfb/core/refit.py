"""Garment Refit maths: move a garment made on one MetaHuman body onto another of the same topology, keeping its
distance to the skin. No bpy: the nearest-triangle queries and the meshes are in blender/refit.py.

The two bodies have the same triangles by vertex number. For each point of the garment:
1. its nearest point on body A gives a triangle, a place in it (barycentric weights) and an offset, from that place to
   the point (`closest_points`);
2. on body B, the same place in the same triangle is the point's new foot, and the offset is turned as the triangle
   turned (`rotations`) and scaled from A's units to B's, so that its length stays the same in real units
   (`transfer`): 5 mm above A's skin is 5 mm above B's;
3. the moves (the new place less the old one, in B's units) are smoothed along the garment's edges, more where the
   garment is far from the skin (`looseness`, `smooth`), over a distance along it that doesn't depend on how fine
   its mesh is (`time_for`). Between the legs of a skirt or under an arm, two neighbouring points can have their
   nearest skin on different limbs, which move apart: the cloth would tear between them. Points at the same place
   move as one, so a seam split for its UVs doesn't open;
4. rigid parts (buttons, buckles) are moved and turned as a whole, by the rigid transform that best takes them where
   their moves put them (`rigid`).
`stretch` says how much each edge stretched.
"""
from __future__ import annotations

import math

import numpy as np

TAIL = 1e-9         # the smoothing leaves out the terms of its series that add up to less than this
FLAT = 1e-9         # a triangle whose doubled area is below this times its longest edge squared has no turn


def _dot(x, y):
    return np.einsum("ij,ij->i", x, y)


def closest_points(p, a, b, c) -> tuple[np.ndarray, np.ndarray]:
    """(q, bary): the nearest point q (N, 3) of triangle (a, b, c) to each point p, all (N, 3), and its barycentric
    weights (N, 3), summing to 1 (Ericson, Real-Time Collision Detection, 5.1.5). On a triangle without area (`_flat`),
    the nearest point of its three edges (`_on_edges`): Ericson's regions assume an area."""
    p, a, b, c = (np.asarray(x, np.float64).reshape(-1, 3) for x in (p, a, b, c))
    n = len(p)
    ab, ac = b - a, c - a
    d1, d2 = _dot(ab, p - a), _dot(ac, p - a)
    d3, d4 = _dot(ab, p - b), _dot(ac, p - b)
    d5, d6 = _dot(ab, p - c), _dot(ac, p - c)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2

    def ratio(x, y):
        return np.where(y != 0.0, x / np.where(y != 0.0, y, 1.0), 0.0)
    on_ab, on_ac = ratio(d1, d1 - d3), ratio(d2, d2 - d6)
    on_bc = ratio(d4 - d3, (d4 - d3) + (d5 - d6))
    total = va + vb + vc
    v, w = ratio(vb, total), ratio(vc, total)
    one, zero = np.ones(n), np.zeros(n)
    regions = (                                  # in Ericson's order: the first that holds is the point's
        ((d1 <= 0) & (d2 <= 0), (one, zero, zero)),                              # corner a
        ((d3 >= 0) & (d4 <= d3), (zero, one, zero)),                             # corner b
        ((vc <= 0) & (d1 >= 0) & (d3 <= 0), (1.0 - on_ab, on_ab, zero)),         # edge ab
        ((d6 >= 0) & (d5 <= d6), (zero, zero, one)),                             # corner c
        ((vb <= 0) & (d2 >= 0) & (d6 <= 0), (1.0 - on_ac, zero, on_ac)),         # edge ac
        ((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), (zero, 1.0 - on_bc, on_bc)),   # edge bc
        (np.ones(n, bool), (1.0 - v - w, v, w)),                                 # inside
    )
    bary, done = np.zeros((n, 3)), np.zeros(n, bool)
    for holds, weights in regions:
        here = holds & ~done
        bary[here] = np.stack(weights, axis=1)[here]
        done |= here
    flat = _flat(np.stack([a, b, c], axis=1))
    if flat.any():
        bary[flat] = _on_edges(p[flat], a[flat], b[flat], c[flat])
    return bary[:, :1] * a + bary[:, 1:2] * b + bary[:, 2:] * c, bary


def _on_edges(p, a, b, c) -> np.ndarray:
    """(N, 3) the barycentric weights of the nearest point to each p of the edges ab, bc and ca (an edge of length 0
    is its corner)."""
    best, out = np.full(len(p), np.inf), np.zeros((len(p), 3))
    for x, y, i, j in ((a, b, 0, 1), (b, c, 1, 2), (c, a, 2, 0)):
        e = y - x
        length = _dot(e, e)
        t = np.clip(np.where(length > 0.0, _dot(p - x, e) / np.where(length > 0.0, length, 1.0), 0.0), 0.0, 1.0)
        gap = np.linalg.norm(p - (x + t[:, None] * e), axis=1)
        nearer = gap < best
        w = np.zeros((len(p), 3))
        w[:, i], w[:, j] = 1.0 - t, t
        out[nearer], best[nearer] = w[nearer], gap[nearer]
    return out


def _flat(corners: np.ndarray) -> np.ndarray:
    """(N,) whether each triangle (N, 3, 3) has no area to speak of, for its size."""
    e1, e2, e3 = (corners[:, (k + 1) % 3] - corners[:, k] for k in range(3))
    doubled = np.linalg.norm(np.cross(e1, -e3), axis=1)
    longest = np.max(np.stack([_dot(e, e) for e in (e1, e2, e3)], axis=1), axis=1)
    return doubled <= FLAT * longest


def rotations(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """(N, 3, 3) the rotation that best takes each triangle's corners `src` (N, 3 corners, 3) to `dst`, about their
    middles (Kabsch): it takes the triangle's normal to the other's, and turns it in its plane as its corners turned on
    the whole. A triangle without area, on either side, has no turn: identity."""
    a = src - src.mean(axis=1, keepdims=True)
    b = dst - dst.mean(axis=1, keepdims=True)
    u, _, vt = np.linalg.svd(np.einsum("nki,nkj->nij", a, b))     # sum over corners of a b^T
    v, ut = np.swapaxes(vt, 1, 2), np.swapaxes(u, 1, 2)
    side = np.sign(np.linalg.det(v @ ut))
    fix = np.ones((len(a), 3))
    fix[:, 2] = np.where(side == 0.0, 1.0, side)               # a turn, never a mirror
    turn = (v * fix[:, None, :]) @ ut
    turn[_flat(src) | _flat(dst)] = np.eye(3)
    return turn


def transfer(points, tri_index, tris, src, dst, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """(new places (N, 3) in dst's units, distances (N,) to src's surface in src's units) of points near the surface
    `src`: each point's nearest point in its triangle `tri_index` (into `tris` (T, 3), vertex numbers of both `src` and
    `dst`, (V, 3) each) is carried to the same place of dst's triangle, and its offset from it is turned as the
    triangle turned and multiplied by `scale` (dst's units over src's)."""
    p = np.asarray(points, np.float64).reshape(-1, 3)
    tri_index = np.asarray(tri_index, np.int64)
    tris = np.asarray(tris, np.int64)
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    if not len(p):
        return np.zeros((0, 3)), np.zeros(0)
    corners = tris[tri_index]
    there = src[corners]
    q, bary = closest_points(p, there[:, 0], there[:, 1], there[:, 2])
    offset = p - q
    used, which = np.unique(tri_index, return_inverse=True)
    turn = rotations(src[tris[used]], dst[tris[used]])[which.ravel()]
    foot = np.einsum("nk,nki->ni", bary, dst[corners])
    return foot + scale * np.einsum("nij,nj->ni", turn, offset), np.linalg.norm(offset, axis=1)


def places(points) -> np.ndarray:
    """(V,) a number for each point, the same for points at exactly the same place."""
    _, at = np.unique(np.asarray(points, np.float64).reshape(-1, 3) + 0.0, axis=0, return_inverse=True)  # -0 is 0
    return at.ravel()


def looseness(distance, loose: float) -> np.ndarray:
    """(N,) how much each point's move is smoothed, from its distance to the skin: 0 on the skin, 1 at `loose` from it
    and beyond, smoothly in between (the same units). Everywhere 1 when `loose` is 0."""
    d = np.asarray(distance, np.float64)
    if loose <= 0.0:
        return np.ones(len(d))
    x = np.clip(d / loose, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def time_for(distance: float, edge: float) -> float:
    """How long `smooth` runs to spread a move over about `distance` along a garment whose edges are typically `edge`
    long (the same units): the spread grows as the square root of the time, so (distance / edge) squared. 0 for a
    distance or an edge of 0."""
    if distance <= 0.0 or edge <= 0.0:
        return 0.0
    return (distance / edge) ** 2


def heat_terms(time: float) -> np.ndarray:
    """The coefficients c_k of exp(-time x) = sum of c_k T_k(x - 1) for 0 <= x <= 2 (T_k the Chebyshev polynomials),
    up to the last one that counts: those left out add up to less than TAIL. c_0 = e^-t I_0(t) and c_k = 2 (-1)^k
    e^-t I_k(t), with I_k the modified Bessel functions (Abramowitz and Stegun 9.6.34), found by Miller's backward
    recurrence I_k-1 = I_k+1 + (2k / t) I_k and scaled so that I_0 + 2 sum I_k = e^t. Their number grows as the
    square root of `time`."""
    t = float(time)
    if t <= 0.0:
        return np.ones(1)
    n = int(math.sqrt(2.0 * t * math.log(1.0 / TAIL))) + 32          # beyond the last term that counts
    top = n + 16 + int(math.sqrt(40.0 * t))                          # far enough beyond for the recurrence to settle
    i = np.zeros(top + 2)
    i[top] = 1.0
    for k in range(top, 0, -1):
        i[k - 1] = i[k + 1] + (2.0 * k / t) * i[k]
        if i[k - 1] > 1e250:                                         # rescaled: only the ratios count
            i[k - 1:] *= 1e-250
    i = i[:top + 1] / (i[0] + 2.0 * i[1:top + 1].sum())
    c = 2.0 * i[:n]
    c[0] = i[0]
    c[1::2] *= -1.0
    tail = np.cumsum(np.abs(c)[::-1])[::-1]                          # tail[k]: the sum of |c_j| for j >= k
    short = np.flatnonzero(tail < TAIL)
    return c[:max(int(short[0]) if len(short) else n, 1)]


def smooth(moves, edges, amount, time: float, place=None) -> np.ndarray:
    """(V, 3) the moves (V, 3) smoothed along `edges` (E, 2) for `time`: each point's move flows towards the mean of
    its neighbours' at the rate `amount` (V,), 0 to 1, as heat flows, so that a move spreads over about sqrt(time)
    edges (`time_for`). Points with the same `place` (V,) are one: they take the mean of their moves, then stay
    together. A point with no neighbour, or an amount of 0, keeps its move.

    The flow is exp(-time M) applied to the moves, M being `amount` times (each move less its neighbours' mean). The
    eigenvalues of M lie between 0 and 2, so it is worked out by the Chebyshev series of `heat_terms`, one product by
    M a term: the work grows as the spread, not as its square."""
    m = np.asarray(moves, np.float64).reshape(-1, 3)
    node = np.arange(len(m)) if place is None else np.asarray(place, np.int64)
    count = int(node.max(initial=-1)) + 1
    size = np.maximum(np.bincount(node, minlength=count), 1)
    mv = np.stack([np.bincount(node, weights=m[:, k], minlength=count) for k in range(3)], axis=1) / size[:, None]
    share = np.zeros(count)
    np.maximum.at(share, node, np.clip(np.asarray(amount, np.float64), 0.0, 1.0))
    e = node[np.asarray(edges, np.int64).reshape(-1, 2)]
    e = e[e[:, 0] != e[:, 1]]
    e = np.unique(np.sort(e, axis=1), axis=0) if len(e) else e
    degree = np.bincount(e.ravel(), minlength=count)
    rate = share * (degree > 0)
    terms = heat_terms(time) if rate.any() else np.ones(1)
    if len(terms) < 2:
        return mv[node]
    at, nbr = np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]])
    flat = (at[:, None] * 3 + np.arange(3)).ravel()                  # each neighbour's x, y and z, added at its point
    per, inv = rate[:, None], 1.0 / np.maximum(degree, 1)[:, None]

    def shifted(v):                                                  # (M - I) v: M's eigenvalues taken to -1 .. 1
        mean = np.bincount(flat, weights=v[nbr].ravel(), minlength=3 * count).reshape(count, 3) * inv
        return per * (v - mean) - v
    prev, cur = mv, shifted(mv)
    out = terms[0] * prev + terms[1] * cur
    for c in terms[2:]:
        prev, cur = cur, 2.0 * shifted(cur) - prev
        out += c * cur
    fixed = rate == 0.0
    out[fixed] = mv[fixed]                                           # exactly: the series holds them to TAIL only
    return out[node]


def _best_turn(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The rotation that best takes the points a (N, 3) to b (N, 3), both about their middles (Kabsch)."""
    u, _, vt = np.linalg.svd(a.T @ b)
    side = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    return vt.T @ np.diag([1.0, 1.0, side]) @ u.T


def rigid(old, new, part, scale: float = 1.0) -> np.ndarray:
    """(V, 3) `new` (V, 3), with each part (`part` (V,): its number, -1 for none) moved and turned as a whole: its
    points `old` (V, 3), multiplied by `scale`, by the rigid transform that best takes them to their places in `new`
    (Kabsch). A part's points keep their distances to each other, times `scale`."""
    old = np.asarray(old, np.float64) * scale
    out = np.array(new, np.float64)
    part = np.asarray(part, np.int64)
    for k in np.unique(part[part >= 0]):
        at = part == k
        a, b = old[at], out[at]
        ma, mb = a.mean(axis=0), b.mean(axis=0)
        out[at] = (a - ma) @ _best_turn(a - ma, b - mb).T + mb
    return out


def stretch(old, new, edges, scale: float = 1.0) -> np.ndarray:
    """(E,) each edge's new length over its old one times `scale` (new units over old): 1 for an edge that keeps its
    length, NaN for an edge of length 0."""
    e = np.asarray(edges, np.int64).reshape(-1, 2)
    old, new = np.asarray(old, np.float64), np.asarray(new, np.float64)
    before = np.linalg.norm(old[e[:, 1]] - old[e[:, 0]], axis=1) * scale
    after = np.linalg.norm(new[e[:, 1]] - new[e[:, 0]], axis=1)
    return np.where(before > 0.0, after / np.where(before > 0.0, before, 1.0), np.nan)

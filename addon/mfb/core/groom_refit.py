"""Groom Refit maths: move the strands of a groom made on one skin (a head or a body) onto another of the same
topology, each with the spot of skin it grows from. No bpy: the nearest-triangle queries, the meshes and the hair are
in blender/groom_refit.py.

The two skins (From's and To's) have the same triangles by vertex number. For each strand:
1. its root is tied to a place on From's skin, a triangle and barycentric weights: by its surface UV when the hair has
   one and the place that UV gives on From's skin is about as near the root as the root's nearest point (`uv_hits`,
   `bind_roots`), else by its nearest point (core.refit.closest_points). MetaHuman heads share one UV layout, and a
   skin of the same topology keeps its UVs, so a root's UV is the same place on both skins;
2. the root goes to the same place on To's skin, and its small offset from it (a root above the skin) turns as the
   skin around it turned (`covariances`, `kabsch`: the rotation that best takes From's skin to To's over a patch
   around the root, the patch spread along the skin as heat spreads, core.refit.smooth);
3. each segment of the strand turns: near the root as the skin around the root turned, further along as the whole
   skin turned, the change spread over `follow` along the strand (`move`). Long hair moves as one piece with the
   head, not with each small change of the skin under its root. Every segment keeps its length, so the strand keeps
   its length and its fall: hair doesn't grow with a larger head;
4. points that were outside From's skin and are under To's are lifted out along the skin's normal, their neighbours
   along the strand less and less, so the strand doesn't kink (`lift`).
Lengths are in From's units throughout: the caller multiplies the result by To's units over From's.
"""
from __future__ import annotations

import numpy as np

from . import refit as R

UV_TOL = 1e-6        # a UV this far outside a triangle (in barycentric terms) is still in it: float noise at its edges
FLAT = 1e-12         # a patch whose second largest spread is below this times its largest has no turn
SPREAD = 3           # a lift reaches this many points along the strand on each side, less and less


# ---------------------------------------------------------------- strands

def starts(sizes) -> np.ndarray:
    """(C,) the number of each strand's first point (its root), from the strands' point counts (C,)."""
    sizes = np.asarray(sizes, np.int64)
    out = np.zeros(len(sizes), np.int64)
    if len(sizes):
        out[1:] = np.cumsum(sizes)[:-1]
    return out


def owners(sizes) -> np.ndarray:
    """(P,) the strand each point belongs to."""
    sizes = np.asarray(sizes, np.int64)
    return np.repeat(np.arange(len(sizes)), sizes)


def arc_lengths(points, sizes) -> np.ndarray:
    """(P,) how far along its strand each point is from the root."""
    p = np.asarray(points, np.float64).reshape(-1, 3)
    first = starts(sizes)
    seg = np.zeros(len(p))
    if len(p) > 1:
        seg[1:] = np.linalg.norm(p[1:] - p[:-1], axis=1)
    seg[first] = 0.0
    total = np.cumsum(seg)
    return total - total[first][owners(sizes)]


# ---------------------------------------------------------------- roots

def uv_hits(query, tri_uv, tol: float = UV_TOL) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(q, t, bary): every pair of a UV of `query` (N, 2) and a triangle of `tri_uv` (T, 3 corners, 2) that holds it,
    by the number of each, with the UV's barycentric weights in the triangle (summing to 1, clipped into it). A UV in
    no triangle has no pair, one in triangles that overlap in UV space has several. The triangles are put in the cells
    of a grid over their UVs first, so each UV is tried against the few triangles of its cell."""
    q = np.asarray(query, np.float64).reshape(-1, 2)
    t = np.asarray(tri_uv, np.float64).reshape(-1, 3, 2)
    empty = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 3)))
    if not len(q) or not len(t):
        return empty
    lo, hi = t.min(axis=(0, 1)), t.max(axis=(0, 1))
    n = max(1, int(np.sqrt(len(t))))
    size = np.where(hi > lo, (hi - lo) / n, 1.0)

    def cell(uv):
        return np.clip(np.floor((uv - lo) / size), 0, n - 1).astype(np.int64)
    first, last = cell(t.min(axis=1)), cell(t.max(axis=1))
    wide = last - first + 1                                       # (T, 2) the cells each triangle covers
    count = wide[:, 0] * wide[:, 1]
    tri = np.repeat(np.arange(len(t)), count)
    k = np.arange(len(tri)) - np.repeat(np.cumsum(count) - count, count)
    cells = (first[tri, 0] + k % wide[tri, 0]) * n + first[tri, 1] + k // wide[tri, 0]
    order = np.argsort(cells, kind="stable")
    cells, tri = cells[order], tri[order]
    begin = np.searchsorted(cells, np.arange(n * n))
    end = np.searchsorted(cells, np.arange(n * n), side="right")
    off = ((q < lo - tol) | (q > hi + tol)).any(axis=1)           # outside every triangle's box
    mine = cell(q)
    mine = mine[:, 0] * n + mine[:, 1]
    at, many = begin[mine], np.where(off, 0, end[mine] - begin[mine])
    qi = np.repeat(np.arange(len(q)), many)
    ti = tri[np.repeat(at, many) + np.arange(len(qi)) - np.repeat(np.cumsum(many) - many, many)]
    a, b, c, p = t[ti, 0], t[ti, 1], t[ti, 2], q[qi]
    v0, v1, v2 = b - a, c - a, p - a
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    ok = np.abs(den) > 0.0
    den = np.where(ok, den, 1.0)
    v = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
    w = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    bary = np.stack([1.0 - v - w, v, w], axis=1)
    keep = ok & (bary >= -tol).all(axis=1)
    bary = np.clip(bary[keep], 0.0, 1.0)
    return qi[keep], ti[keep], bary / bary.sum(axis=1, keepdims=True)


def bind_roots(roots, tris, skin, nearest, root_uv=None, tri_uv=None, slack: float = 0.0):
    """(tri (N,), bary (N, 3), gap (N,), by_uv (N,) bools): the place on the skin (`skin` (V, 3), its triangles
    `tris` (T, 3)) each root (N, 3) is tied to, and the root's distance to it. Its nearest point on its nearest
    triangle `nearest` (N,), or, given the roots' UVs (N, 2) and the triangles' (T, 3, 2), the place its UV gives,
    when that is no further from the root than its nearest point and `slack` (the skin's units). Where the UV falls in
    several triangles (UVs that overlap), the nearest place to the root counts."""
    roots = np.asarray(roots, np.float64).reshape(-1, 3)
    tris, skin = np.asarray(tris, np.int64), np.asarray(skin, np.float64)
    tri = np.asarray(nearest, np.int64).copy()
    by_uv = np.zeros(len(roots), bool)
    if not len(roots):
        return tri, np.zeros((0, 3)), np.zeros(0), by_uv
    corners = skin[tris[tri]]
    foot, bary = R.closest_points(roots, corners[:, 0], corners[:, 1], corners[:, 2])
    gap = np.linalg.norm(roots - foot, axis=1)
    if root_uv is None or tri_uv is None:
        return tri, bary, gap, by_uv
    qi, ti, b = uv_hits(root_uv, tri_uv)
    there = np.einsum("nk,nki->ni", b, skin[tris[ti]])
    far = np.linalg.norm(roots[qi] - there, axis=1)
    ok = far <= gap[qi] + slack
    qi, ti, b, far = qi[ok], ti[ok], b[ok], far[ok]
    order = np.lexsort((far, qi))                                 # by root, the nearest first
    qi, ti, b, far = qi[order], ti[order], b[order], far[order]
    first = np.ones(len(qi), bool)
    first[1:] = qi[1:] != qi[:-1]
    qi, ti, b, far = qi[first], ti[first], b[first], far[first]
    tri[qi], bary[qi], gap[qi], by_uv[qi] = ti, b, far, True
    return tri, bary, gap, by_uv


def feet(tris, skin, tri, bary) -> np.ndarray:
    """(N, 3) the places (`tri`, `bary`) on a skin (V, 3) of triangles `tris`."""
    return np.einsum("nk,nki->ni", np.asarray(bary, np.float64),
                     np.asarray(skin, np.float64)[np.asarray(tris, np.int64)[np.asarray(tri, np.int64)]])


# ---------------------------------------------------------------- how the skin turned

def covariances(src, dst, edges, time: float) -> np.ndarray:
    """(V, 3, 3) for each vertex, the cross-covariance of From's skin `src` (V, 3) and To's `dst` (V, 3) over a patch
    around it: sum of (a - mean a)(b - mean b)^T, each point weighed as heat spread for `time` along the skin's
    `edges` (E, 2) from the vertex weighs it (core.refit.smooth, time_for). Its rotation (`kabsch`) is how the patch
    turned, whatever it moved or stretched."""
    a = np.asarray(src, np.float64).reshape(-1, 3)
    b = np.asarray(dst, np.float64).reshape(-1, 3)
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)                 # small numbers: the products lose less
    ones = np.ones(len(a))

    def mean(x):
        return R.smooth(x, edges, ones, time)
    ma, mb = mean(a), mean(b)
    ab = np.concatenate([mean(a[:, i, None] * b) for i in range(3)], axis=1).reshape(-1, 3, 3)
    return ab - ma[:, :, None] * mb[:, None, :]


def whole(src, dst) -> np.ndarray:
    """(3, 3) the cross-covariance of From's whole skin and To's, about their middles (`kabsch` gives how the whole
    skin turned)."""
    a = np.asarray(src, np.float64).reshape(-1, 3)
    b = np.asarray(dst, np.float64).reshape(-1, 3)
    return (a - a.mean(axis=0)).T @ (b - b.mean(axis=0))


def at(field, tris, tri, bary) -> np.ndarray:
    """(N, 3, 3) a field of the skin's vertices (V, 3, 3) at the places `tri`, `bary`, blended by the weights."""
    corners = np.asarray(tris, np.int64)[np.asarray(tri, np.int64)]
    return np.einsum("nk,nkij->nij", np.asarray(bary, np.float64), np.asarray(field, np.float64)[corners])


def kabsch(h) -> np.ndarray:
    """(N, 3, 3) the rotation that best takes the points behind each cross-covariance (N, 3, 3), sum of a b^T, to
    theirs (Kabsch): a turn, never a mirror. Identity for one that doesn't tell a turn: points on a line or at one
    place."""
    h = np.asarray(h, np.float64).reshape(-1, 3, 3)
    u, s, vt = np.linalg.svd(h)
    v, ut = np.swapaxes(vt, 1, 2), np.swapaxes(u, 1, 2)
    side = np.sign(np.linalg.det(v @ ut))
    fix = np.ones((len(h), 3))
    fix[:, 2] = np.where(side == 0.0, 1.0, side)
    turn = (v * fix[:, None, :]) @ ut
    turn[~(s[:, 1] > FLAT * s[:, 0])] = np.eye(3)
    return turn


def rotvec(m) -> np.ndarray:
    """(N, 3) each rotation (N, 3, 3) as its axis times its angle (radians, 0 to pi)."""
    m = np.asarray(m, np.float64).reshape(-1, 3, 3)
    angle = np.arccos(np.clip((np.trace(m, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0))
    axis = np.stack([m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]], axis=1)
    sin = np.sin(angle)
    out = np.where(sin[:, None] > 1e-9, axis / np.where(sin > 1e-9, 2.0 * sin, 1.0)[:, None] * angle[:, None], 0.0)
    half = angle > np.pi - 1e-6                                   # a half turn: its axis from the symmetric part
    if half.any():
        sym = (m[half] + np.eye(3)) / 2.0
        col = np.argmax(np.einsum("nii->ni", sym), axis=1)
        ax = sym[np.arange(len(col)), :, col]
        out[half] = ax / np.linalg.norm(ax, axis=1, keepdims=True) * np.pi
    return out


def from_rotvec(v) -> np.ndarray:
    """(N, 3, 3) the rotation of each axis times angle (N, 3) (Rodrigues)."""
    v = np.asarray(v, np.float64).reshape(-1, 3)
    angle = np.linalg.norm(v, axis=1)
    k = v / np.where(angle > 0.0, angle, 1.0)[:, None]
    kx = np.zeros((len(v), 3, 3))
    kx[:, 0, 1], kx[:, 0, 2], kx[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    kx -= np.swapaxes(kx, 1, 2)
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    return np.eye(3) + s * kx + (1.0 - c) * (kx @ kx)


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


# ---------------------------------------------------------------- the strands moved

def move(points, sizes, foot_old, foot_new, near, far, follow: float) -> np.ndarray:
    """(P, 3) the strands' points (P, 3; strands of `sizes` (C,) points, root first) moved with the skin: each root
    from its place on From's skin `foot_old` (C, 3) to its place on To's `foot_new` (C, 3), its offset from it turned
    by `near` (C, 3, 3), how the skin around it turned; each segment turned from `near` at the root to `far` (C, 3, 3),
    how the whole skin turned, by how far along the strand its middle is, over `follow` (0: `far` from the first
    segment). The segments keep their lengths."""
    p = np.asarray(points, np.float64).reshape(-1, 3)
    if not len(p):
        return p.copy()
    near, far = np.asarray(near, np.float64), np.asarray(far, np.float64)
    first, owner = starts(sizes), owners(sizes)
    root_new = np.asarray(foot_new, np.float64) + np.einsum("nij,nj->ni", near, p[first] - foot_old)
    seg = np.zeros_like(p)
    seg[1:] = p[1:] - p[:-1]
    seg[first] = 0.0
    s = arc_lengths(p, sizes) - np.linalg.norm(seg, axis=1) / 2.0  # how far along each segment's middle is
    w = np.ones(len(p)) if follow <= 0.0 else _smoothstep(s / follow)
    turn = rotvec(np.einsum("nij,nkj->nik", far, near))           # far, after near is undone
    seg_turn = from_rotvec(w[:, None] * turn[owner]) @ near[owner]
    moved = np.einsum("nij,nj->ni", seg_turn, seg)
    total = np.cumsum(moved, axis=0)
    return total - total[first][owner] + root_new[owner]


def lift(sizes, depth, normals, spread: int = SPREAD) -> np.ndarray:
    """(P, 3) the moves that lift points out of the skin: each point by `depth` (P,; 0 for none) along its `normals`
    (P, 3), and the points next to it along its strand (`sizes` (C,)) by less and less, up to `spread` points away:
    each takes the largest of the lifts that reach it. A root never moves."""
    depth = np.clip(np.asarray(depth, np.float64), 0.0, None)
    lifts = depth[:, None] * np.asarray(normals, np.float64).reshape(-1, 3)
    n = len(depth)
    owner = owners(sizes)
    root = np.zeros(n, bool)
    root[starts(sizes)] = True
    best, size = lifts.copy(), depth.copy()
    for k in range(1, spread + 1):
        fall = 1.0 - k / (spread + 1.0)
        for shift in (k, -k):
            src = np.arange(n) - shift                           # the point `shift` before (or after) each
            ok = (src >= 0) & (src < n)
            ok[ok] &= owner[src[ok]] == owner[ok]
            there = np.zeros(n)
            there[ok] = depth[src[ok]] * fall
            better = ok & (there > size)
            best[better] = lifts[src[better]] * fall
            size[better] = there[better]
    best[root] = 0.0
    return best

"""Character Blend maths: mix MetaHuman heads of the same topology, region by region. No bpy.

Every MetaHuman head shares one topology and one UV layout, so a region is told by the head's UVs, as Fit Report's
face region is (core.fit). Each region is one or two ellipses in UV space (u right, v up), at full weight inside and
fading out smoothly around them. The regions are laid over the head in REGIONS order, each over the ones before it,
so where two meet the later one wins and the blend still fades from one mix to the other.

The inside of the mouth, the back of the lids and the nostrils have UVs of their own (the mouth's in the layout's top
corners): they take the weight of the opening they hang from (the line between the lips, the edge of the lids, the
rim of the nostrils), carried in along the mesh's edges. A few passes of smoothing along the edges then soften the
borders everywhere, across UV seams too.

Another head is lined up with the base before they mix: moved so the middle of its neck edge (where the head meets
the body) sits on the base's. What mixes is the shape, not where the character stands or how tall it is.
"""
from __future__ import annotations

import numpy as np

# The mix sliders, in the order they are laid over the head. "head" is everything no other region covers: the skull,
# the forehead, the cheeks, the ears and the neck.
REGIONS = ("head", "jaw", "mouth", "nose", "eyes")
LABELS = {"head": "Head Shape", "jaw": "Jaw", "mouth": "Mouth", "nose": "Nose", "eyes": "Eyes"}

# Each region's ellipses in the head's UV space: (centre u, centre v), (radius u, radius v). Placed by the head's
# own landmarks (core.wrap.LANDMARKS): the eyes' corners at u 0.5717 and 0.6683, v 0.62 (mirrored for the right
# eye), the nose from its bridge (v 0.6505) to its base (v 0.4858) and wings (u 0.4287 to 0.5713), the mouth's corners
# at u 0.4144 and 0.5856, v 0.4145, the front of the chin at v 0.3372, the jaw line out to its angles near u 0.22
# and 0.78, v 0.29 (below v 0.25 is the underside of the chin and the throat).
SHAPES = {
    "jaw": (((0.5, 0.30), (0.34, 0.065)),),
    "mouth": (((0.5, 0.415), (0.13, 0.058)),),
    "nose": (((0.5, 0.575), (0.065, 0.08)), ((0.5, 0.505), (0.09, 0.025))),
    "eyes": (((0.62, 0.624), (0.072, 0.048)), ((0.38, 0.624), (0.072, 0.048))),
}
FADE = 0.4              # how far past its ellipse a region fades out, in ellipse radii (Soft Edges 1)
SMOOTH_PASSES = 12      # passes of smoothing along the edges


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def ellipse_weight(uv: np.ndarray, shapes, fade: float) -> np.ndarray:
    """Per UV, 1 inside any of the ellipses, fading smoothly to 0 at `fade` radii past them."""
    uv = np.asarray(uv, np.float64).reshape(-1, 2)
    out = np.zeros(len(uv))
    for (cu, cv), (ru, rv) in shapes:
        r = np.sqrt(((uv[:, 0] - cu) / ru) ** 2 + ((uv[:, 1] - cv) / rv) ** 2)
        w = 1.0 - _smoothstep((r - 1.0) / max(fade, 1e-6)) if fade > 0 else (r <= 1.0).astype(float)
        out = np.maximum(out, w)
    return out


def edges_of(faces, layout_positions) -> np.ndarray:
    """(E, 2) the mesh's edges between positions, each once."""
    lp = np.asarray(layout_positions, np.intp)
    pairs = []
    for f in faces:
        p = lp[np.asarray(f, np.intp)]
        pairs.append(np.stack([p, np.roll(p, -1)], 1))
    if not pairs:
        return np.zeros((0, 2), np.intp)
    e = np.sort(np.concatenate(pairs), axis=1)
    e = e[e[:, 0] != e[:, 1]]
    return np.unique(e, axis=0)


def _fill_inside(w: np.ndarray, outside: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """The vertices not `outside` take the weights of the nearest outside vertex along the edges (breadth first)."""
    w = w.copy()
    known = outside.copy()
    while not known.all():
        a, b = edges[:, 0], edges[:, 1]
        step = known[a] != known[b]
        if not step.any():
            break                                   # a piece of the mesh no edge joins to the outside: as it is
        src = np.where(known[a[step]], a[step], b[step])
        dst = np.where(known[a[step]], b[step], a[step])
        total = np.zeros_like(w)
        count = np.zeros(len(w))
        np.add.at(total, dst, w[src])
        np.add.at(count, dst, 1)
        new = count > 0
        w[new] = total[new] / count[new][:, None]
        known |= new
    return w


def smooth(w: np.ndarray, edges: np.ndarray, passes: int) -> np.ndarray:
    """`passes` of averaging each vertex's weights halfway with its neighbours' along the edges."""
    w = np.asarray(w, np.float64).copy()
    if not len(edges):
        return w
    a, b = edges[:, 0], edges[:, 1]
    count = np.bincount(a, minlength=len(w)) + np.bincount(b, minlength=len(w))
    lonely = count == 0
    count = np.maximum(count, 1)[:, None]
    for _ in range(passes):
        total = np.zeros_like(w)
        np.add.at(total, a, w[b])
        np.add.at(total, b, w[a])
        mean = total / count
        mean[lonely] = w[lonely]
        w = 0.5 * w + 0.5 * mean
    return w


def region_weights(n_positions: int, uvs, layout_positions, layout_uvs, faces, outside=None,
                   softness: float = 1.0) -> np.ndarray:
    """(P, len(REGIONS)) how much each vertex belongs to each region but "head" (whose column is 1 everywhere: it
    is under all the others). A vertex on a UV seam takes the most any of its corners gets. `outside`: per vertex,
    whether it is on the outside of the head (core.wrap.Head.outside); the others take the weights of the opening
    they hang from. `softness` scales how far the regions fade (0: hard edges, but for the smoothing)."""
    out = np.zeros((n_positions, len(REGIONS)))
    out[:, 0] = 1.0
    if not faces:
        return out
    lp = np.asarray(layout_positions, np.intp)
    corners = np.concatenate([np.asarray(f, np.intp) for f in faces])
    uv = np.asarray(uvs, np.float64)[np.asarray(layout_uvs, np.intp)[corners]]
    pos = lp[corners]
    for r, name in enumerate(REGIONS[1:], 1):
        w = ellipse_weight(uv, SHAPES[name], FADE * softness)
        np.maximum.at(out[:, r], pos, w)
    edges = edges_of(faces, layout_positions)
    if outside is not None and not np.all(outside):
        out = _fill_inside(out, np.asarray(outside, bool), edges)
    out[:, 1:] = smooth(out[:, 1:], edges, SMOOTH_PASSES)
    return np.clip(out, 0.0, 1.0)


def amounts(weights: np.ndarray, mixes) -> np.ndarray:
    """(P, K) how much of each of K other heads each vertex takes, from the region `weights` (region_weights) and
    `mixes` (K, len(REGIONS)): each other head's mix per region, 0 to 1. The regions are laid over each other in
    REGIONS order, each by its weight. Where the others add up to more than 1, they share the vertex: the base keeps
    none of it."""
    w = np.asarray(weights, np.float64)
    m = np.asarray(mixes, np.float64).reshape(-1, len(REGIONS))
    a = np.zeros((len(w), len(m)))
    for r in range(len(REGIONS)):
        a = a * (1.0 - w[:, r:r + 1]) + m[None, :, r] * w[:, r:r + 1]
    total = a.sum(1, keepdims=True)
    over = total[:, 0] > 1.0
    a[over] /= total[over]
    return a


def line_up(base: np.ndarray, other: np.ndarray, seam) -> np.ndarray:
    """`other` (P, 3) moved so the middle of its neck edge `seam` (vertex indices) is on the base's. Without a seam,
    the middles of the whole heads."""
    base = np.asarray(base, np.float64)
    other = np.asarray(other, np.float64)
    at = np.asarray(seam, np.intp) if seam is not None and len(seam) else slice(None)
    return other + (base[at].mean(0) - other[at].mean(0))


def blend(base: np.ndarray, others, amount: np.ndarray) -> np.ndarray:
    """The base's points (P, 3) moved toward each other head's (K, P, 3) by `amount` (P, K)."""
    base = np.asarray(base, np.float64)
    out = base.copy()
    for k, other in enumerate(others):
        out += np.asarray(amount, np.float64)[:, k:k + 1] * (np.asarray(other, np.float64) - base)
    return out


def same_topology(a, b) -> str:
    """Why two DNA meshes (or anything shaped like one) can't be blended, or "": they need the same vertex count,
    the same faces and the same layout."""
    if len(a.positions) != len(b.positions):
        return f"{len(b.positions)} vertices, the base {len(a.positions)}"
    sizes = [np.array([len(f) for f in m.faces]) for m in (a, b)]
    if len(sizes[0]) != len(sizes[1]) or np.any(sizes[0] != sizes[1]) or (len(a.faces) and np.any(
            np.concatenate(a.faces) != np.concatenate(b.faces))):
        return "other faces than the base's"
    if not np.array_equal(np.asarray(a.layout_positions), np.asarray(b.layout_positions)):
        return "another vertex order than the base's"
    return ""

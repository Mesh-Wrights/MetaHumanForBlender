"""Garment Atlas maths: pack the UV islands of several garments into one square, and fill the atlas images from the
garments' own textures. No bpy: blender/garment_atlas.py reads the meshes and materials and writes the result.

UVs are (u, v), v up. Images are float arrays (height, width, channels), rows from the bottom (v = 0) up, as Blender
stores them, in linear values. Atlas texel (x, y) of an atlas `size` texels wide has its centre at
((x + 0.5) / size, (y + 0.5) / size).

The garments are given as triangles, all meshes together: each triangle's vertex numbers (unique across the meshes),
its corners' UVs in the garment's own UV map, and its area on the surface. The steps:

1. islands: triangles that share an edge with the same UVs at both ends are one island;
2. stacked (Keep Stacked Islands): islands of one mesh and one material slot lying over each other in the UVs (the
   two halves of a mirrored garment) are packed as one, so they keep sharing their texels;
3. pack: each island is turned to its smallest bounding rectangle, scaled so every island has the same texels per
   metre of surface, and placed on shelves in the square, `margin` apart; one scale for all is searched for, the
   largest that fits;
4. cover: which atlas texel centres each triangle holds;
5. build: each texel takes the garment's texture at the same point of its surface: the old UV, through the
   island's transform backwards, then the image's own mapping, sampled bilinearly from the mip level whose texels
   are about the size of an atlas texel. Tangent-space normals turn with their island (`rotation`), since the
   tangents follow the UVs.

Every step is deterministic: the same garments give the same atlas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)      # Rec. 709: Blender's colour-to-value conversion


# --------------------------------------------------------------------------- islands


def _root(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _components(count: int, pairs) -> np.ndarray:
    """(count,) the connected component of each item, numbered from 0 in order of first appearance."""
    parent = list(range(count))
    for a, b in pairs:
        ra, rb = _root(parent, a), _root(parent, b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb
    roots = np.array([_root(parent, x) for x in range(count)], np.int64)
    _, first, inverse = np.unique(roots, return_index=True, return_inverse=True)
    order = np.argsort(np.argsort(first))                  # number them by their first triangle
    return order[inverse.ravel()]


def islands(tri_verts, tri_uv) -> np.ndarray:
    """(T,) the UV island of each triangle, numbered from 0 by its first triangle. Two triangles are in one island
    when they share an edge (the same two vertices) with exactly the same UVs at both ends on both sides."""
    tv = np.asarray(tri_verts, np.int64).reshape(-1, 3)
    uv = np.ascontiguousarray(np.asarray(tri_uv, np.float32).reshape(-1, 3, 2) + np.float32(0.0))   # -0 is 0
    bits = uv.view(np.int32).astype(np.int64)                  # exact UVs
    t = len(tv)
    if not t:
        return np.zeros(0, np.int64)
    keys, owners = [], []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b = tv[:, i], tv[:, j]
        swap = a > b
        lo, hi = np.where(swap, b, a), np.where(swap, a, b)
        ua = np.where(swap[:, None], bits[:, j], bits[:, i])
        ub = np.where(swap[:, None], bits[:, i], bits[:, j])
        keep = a != b
        keys.append(np.column_stack([lo, hi, ua, ub])[keep])
        owners.append(np.flatnonzero(keep))
    keys, owners = np.concatenate(keys), np.concatenate(owners)
    _, edge = np.unique(keys, axis=0, return_inverse=True)
    edge = edge.ravel()
    order = np.lexsort((owners, edge))
    e, o = edge[order], owners[order]
    same = e[1:] == e[:-1]
    return _components(t, zip(o[:-1][same].tolist(), o[1:][same].tolist()))


# --------------------------------------------------------------------------- covering texels


def cover(tri, width: int, height: int, chunk: int = 1 << 22):
    """Yield (triangles, x, y) arrays: the texel centres inside each triangle. `tri` (T, 3, 2) in texel units:
    texel (x, y) has its centre at (x + 0.5, y + 0.5). A centre on an edge is in both triangles. Triangles without
    area hold none."""
    p = np.asarray(tri, np.float64).reshape(-1, 3, 2) - 0.5
    if not len(p):
        return
    x0 = np.clip(np.ceil(p[:, :, 0].min(1)), 0, width).astype(np.int64)
    x1 = np.clip(np.floor(p[:, :, 0].max(1)), -1, width - 1).astype(np.int64)
    y0 = np.clip(np.ceil(p[:, :, 1].min(1)), 0, height).astype(np.int64)
    y1 = np.clip(np.floor(p[:, :, 1].max(1)), -1, height - 1).astype(np.int64)
    nx, ny = np.maximum(x1 - x0 + 1, 0), np.maximum(y1 - y0 + 1, 0)
    a, b, c = p[:, 0], p[:, 1], p[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    count = np.where(area != 0, nx * ny, 0)
    sign = np.sign(area)
    ends = np.cumsum(count)
    start = 0
    while start < len(p):
        base = ends[start - 1] if start else 0
        stop = int(np.searchsorted(ends, base + chunk, side="right"))
        stop = max(stop, start + 1)
        ids = np.arange(start, stop)
        n = count[ids]
        total = int(n.sum())
        start = stop
        if not total:
            continue
        tri_id = np.repeat(ids, n)
        off = np.arange(total) - np.repeat(np.cumsum(n) - n, n)
        x = x0[tri_id] + off % nx[tri_id]
        y = y0[tri_id] + off // nx[tri_id]
        inside = np.ones(total, bool)
        for (s, e) in ((a, b), (b, c), (c, a)):
            ex, ey = e[tri_id, 0] - s[tri_id, 0], e[tri_id, 1] - s[tri_id, 1]
            w = ex * (y - s[tri_id, 1]) - ey * (x - s[tri_id, 0])
            inside &= w * sign[tri_id] >= 0
        yield tri_id[inside], x[inside], y[inside]


def rasterize(tri_uv, size: int) -> np.ndarray:
    """(size, size) the triangle holding each atlas texel's centre, -1 for none. `tri_uv` (T, 3, 2) in atlas UVs.
    Where triangles share a centre (on a common edge, or stacked), the higher number keeps it."""
    owner = np.full(size * size, -1, np.int64)
    for t, x, y in cover(np.asarray(tri_uv, np.float64) * size, size, size):
        np.maximum.at(owner, y * size + x, t)
    return owner.reshape(size, size)


# --------------------------------------------------------------------------- stacked islands


def stacked(island, key, tri_uv, cells: int = 256, share: float = 0.25) -> np.ndarray:
    """(T,) a group number per triangle: islands of the same `key` (T,: a mesh and material slot) whose UVs lie over
    each other are one group; every other island is a group of its own. Over each other: at least `share` of the
    smaller island's cells, on a grid of `cells` across the key's UVs, are the larger one's too (islands that only
    touch along a seam share a row of cells at most)."""
    island = np.asarray(island, np.int64)
    key = np.asarray(key, np.int64)
    uv = np.asarray(tri_uv, np.float64).reshape(-1, 3, 2)
    count = int(island.max(initial=-1)) + 1
    pairs = []
    for k in np.unique(key):
        tris = np.flatnonzero(key == k)
        if len(np.unique(island[tris])) < 2:
            continue
        pts = uv[tris]
        lo = pts.reshape(-1, 2).min(0)
        span = float((pts.reshape(-1, 2).max(0) - lo).max())
        if span <= 0:
            continue
        held = []
        for t, x, y in cover((pts - lo) * (cells / span), cells + 1, cells + 1):
            held.append(np.column_stack([island[tris[t]], y * (cells + 1) + x]))
        if not held:
            continue
        held = np.unique(np.concatenate(held), axis=0)                    # (island, cell), each once
        size = np.bincount(held[:, 0], minlength=count)
        order = np.lexsort((held[:, 0], held[:, 1]))
        held = held[order]
        cell, isl = held[:, 1], held[:, 0]
        starts = np.flatnonzero(np.r_[True, cell[1:] != cell[:-1]])
        lens = np.diff(np.r_[starts, len(cell)])
        shared = {}
        for s, n in zip(starts[lens > 1].tolist(), lens[lens > 1].tolist()):
            here = isl[s:s + n].tolist()
            for i in range(n):
                for j in range(i + 1, n):
                    shared[(here[i], here[j])] = shared.get((here[i], here[j]), 0) + 1
        for (i, j), n in sorted(shared.items()):
            if n >= share * min(size[i], size[j]):
                pairs.append((i, j))
    groups = _components(count, pairs)
    return groups[island]


# --------------------------------------------------------------------------- packing


def _hull(pts) -> np.ndarray:
    """The convex hull of 2D points, counter-clockwise (Andrew's monotone chain)."""
    pts = np.unique(np.asarray(pts, np.float64), axis=0)
    if len(pts) < 3:
        return pts

    def half(points):
        out = []
        for p in points:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out

    pl = pts.tolist()
    lower, upper = half(pl), half(pl[::-1])
    return np.array(lower[:-1] + upper[:-1], np.float64)


def turn(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]], np.float64)


def best_turn(pts) -> float:
    """The angle (radians) to turn 2D points by so their bounding rectangle is the smallest, then lies wider than
    tall. Among turns giving the same area, the smallest: an island already upright stays as it is."""
    hull = _hull(pts)
    if len(hull) < 2:
        return 0.0
    edges = np.roll(hull, -1, axis=0) - hull
    angles = np.unique(np.round(np.r_[0.0, -np.arctan2(edges[:, 1], edges[:, 0])] % (math.pi / 2), 12))
    angles = np.where(angles > math.pi / 4, angles - math.pi / 2, angles)          # within +-45 degrees
    best, best_area = 0.0, math.inf
    for a in sorted(angles.tolist(), key=lambda a: (abs(a), a)):
        q = hull @ turn(a).T
        ext = q.max(0) - q.min(0)
        area = float(ext[0] * ext[1])
        if area < best_area * (1 - 1e-9):
            best, best_area = a, area
    q = hull @ turn(best).T
    ext = q.max(0) - q.min(0)
    if ext[1] > ext[0] * (1 + 1e-9):
        best += math.pi / 2 if best <= 0 else -math.pi / 2
    return best


def shelves(boxes) -> tuple[np.ndarray, bool]:
    """Place boxes ((N, 2) widths and heights) in the unit square on shelves, tallest first, each on the lowest
    shelf with room (first fit). Returns ((N, 2) lower left corners, whether all fit)."""
    boxes = np.asarray(boxes, np.float64)
    order = sorted(range(len(boxes)), key=lambda i: (-boxes[i, 1], -boxes[i, 0], i))
    at = np.zeros((len(boxes), 2))
    shelf_y, shelf_h, shelf_x = [], [], []
    top = 0.0
    for i in order:
        w, h = boxes[i]
        if w > 1.0:
            return at, False
        for s in range(len(shelf_y)):
            if shelf_x[s] + w <= 1.0 and h <= shelf_h[s]:
                at[i] = (shelf_x[s], shelf_y[s])
                shelf_x[s] += w
                break
        else:
            if top + h > 1.0:
                return at, False
            shelf_y.append(top)
            shelf_h.append(h)
            shelf_x.append(w)
            at[i] = (0.0, top)
            top += h
    return at, True


@dataclass
class Packing:
    """Where each group went: atlas UV = matrix[g] @ old UV + offset[g]. `rotation[g]` is the turn alone (what
    tangent-space normals turn by); `scale` the atlas UV per unit of surface length (the triangles' area unit's
    square root), the same for every group; `used` the share of the atlas the islands cover."""
    matrix: np.ndarray
    offset: np.ndarray
    rotation: np.ndarray
    scale: float
    used: float
    empty: list = field(default_factory=list)       # groups without UV area: packed to a point, no texels
    points: dict = field(default_factory=dict)      # {such a group: its old UV point}

    def apply(self, group, tri_uv) -> np.ndarray:
        """(T, 3, 2) the triangles' atlas UVs."""
        g = np.asarray(group, np.int64)
        uv = np.asarray(tri_uv, np.float64).reshape(-1, 3, 2)
        return np.einsum("tij,tkj->tki", self.matrix[g], uv) + self.offset[g][:, None, :]

    def inverse(self) -> np.ndarray:
        """(G, 2, 3): old UV = inverse[g] @ (atlas u, atlas v, 1). Groups without UV area map to their first point."""
        out = np.zeros((len(self.matrix), 2, 3))
        for g, (m, b) in enumerate(zip(self.matrix, self.offset)):
            det = float(np.linalg.det(m))
            if abs(det) < 1e-300:
                out[g, :, 2] = self.points.get(g, (0.0, 0.0))
                continue
            inv = np.linalg.inv(m)
            out[g, :, :2] = inv
            out[g, :, 2] = -inv @ b
        return out


def _tri_area(uv) -> np.ndarray:
    uv = np.asarray(uv, np.float64).reshape(-1, 3, 2)
    d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    return 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])


def pack(group, tri_uv, tri_area, margin: float, steps: int = 40) -> Packing:
    """Pack the groups (T,: a group number per triangle, 0..G-1) into the unit square, `margin` (atlas UV) between
    them and margin / 2 from the square's edges. Each group keeps its shape: turned (best_turn), then scaled so its
    UV area matches its surface area (`tri_area`, T,) times one scale for all, the largest scale that fits."""
    group = np.asarray(group, np.int64)
    uv = np.asarray(tri_uv, np.float64).reshape(-1, 3, 2)
    area3 = np.asarray(tri_area, np.float64)
    count = int(group.max(initial=-1)) + 1
    uv_area = np.bincount(group, _tri_area(uv), minlength=count)
    surface = np.bincount(group, area3, minlength=count)
    order = np.argsort(group, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(group, minlength=count))]
    rot = np.zeros((count, 2, 2))
    lo = np.zeros((count, 2))
    ext = np.zeros((count, 2))
    dens = np.zeros(count)
    points = {}
    empty = []
    for g in range(count):
        pts = uv[order[bounds[g]:bounds[g + 1]]].reshape(-1, 2)
        if uv_area[g] <= 1e-18 or surface[g] <= 0:
            empty.append(g)
            rot[g] = np.eye(2)
            points[g] = tuple(pts[0]) if len(pts) else (0.0, 0.0)
            continue
        r = turn(best_turn(pts))
        q = pts @ r.T
        rot[g], lo[g] = r, q.min(0)
        dens[g] = math.sqrt(surface[g] / uv_area[g])          # surface length per UV length
        ext[g] = (q.max(0) - q.min(0)) * dens[g]
    live = [g for g in range(count) if g not in empty]
    if not live:
        raise ValueError("no UV area")
    m = float(margin)
    box_area = float((ext[live, 0] * ext[live, 1]).sum())
    hi_k = 1.0 / math.sqrt(box_area)
    lo_k = 0.0

    def fits(k):
        boxes = ext[live] * k + m
        return shelves(boxes)

    at, ok = fits(hi_k)
    if not ok:
        for _ in range(steps):
            mid = 0.5 * (lo_k + hi_k)
            if fits(mid)[1]:
                lo_k = mid
            else:
                hi_k = mid
        if lo_k <= 0:
            raise ValueError("the margin leaves no room for the islands")
        k = lo_k
        at, _ = fits(k)
    else:
        k = hi_k
    matrix = np.zeros((count, 2, 2))
    offset = np.zeros((count, 2))
    for i, g in enumerate(live):
        s = k * dens[g]
        matrix[g] = s * rot[g]
        offset[g] = at[i] + m / 2 - s * lo[g]
    for i, g in enumerate(empty):                              # a point in the last margin corner: no texels
        offset[g] = (m / 4, m / 4)
    used = float(k * k * surface[live].sum())
    return Packing(matrix, offset, rot, k, used, empty, points)


# --------------------------------------------------------------------------- sampling


def mips(img) -> list:
    """An image and its halvings (2 x 2 texel means), down to one texel: the mip levels."""
    img = np.asarray(img, np.float32)
    levels = [img]
    while max(levels[-1].shape[:2]) > 1:
        a = levels[-1]
        h, w = a.shape[:2]
        if h % 2:
            a = np.concatenate([a, a[-1:]], axis=0)
        if w % 2:
            a = np.concatenate([a, a[:, -1:]], axis=1)
        a = 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])
        levels.append(a.astype(np.float32))
    return levels


def _wrap(i, n: int, extension: str):
    """Texel indices `i` into an image `n` texels wide, and which ones are outside (CLIP)."""
    if extension == "EXTEND":
        return np.clip(i, 0, n - 1), None
    if extension == "MIRROR":
        m = np.mod(i, 2 * n)
        return np.where(m < n, m, 2 * n - 1 - m), None
    if extension == "CLIP":
        out = (i < 0) | (i >= n)
        return np.clip(i, 0, n - 1), out
    return np.mod(i, n), None                                  # REPEAT


def sample(img, uv, extension: str = "REPEAT", closest: bool = False) -> np.ndarray:
    """(N, C) the image at UVs (N, 2): bilinear between the four nearest texel centres (or the texel under the point,
    `closest`), past the edges as Blender's Image Texture node's Extension says: REPEAT, EXTEND, MIRROR, or CLIP
    (zero outside)."""
    img = np.asarray(img, np.float32)
    h, w = img.shape[:2]
    uv = np.asarray(uv, np.float64).reshape(-1, 2)
    if closest:
        xi, xo = _wrap(np.floor(uv[:, 0] * w).astype(np.int64), w, extension)
        yi, yo = _wrap(np.floor(uv[:, 1] * h).astype(np.int64), h, extension)
        out = img[yi, xi]
        if xo is not None:
            out = np.where((xo | yo)[:, None], 0.0, out)
        return out.astype(np.float32)
    x, y = uv[:, 0] * w - 0.5, uv[:, 1] * h - 0.5
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = (x - x0)[:, None].astype(np.float32), (y - y0)[:, None].astype(np.float32)
    x0, y0 = x0.astype(np.int64), y0.astype(np.int64)
    xa, xao = _wrap(x0, w, extension)
    xb, xbo = _wrap(x0 + 1, w, extension)
    ya, yao = _wrap(y0, h, extension)
    yb, ybo = _wrap(y0 + 1, h, extension)

    def at(yi, xi, yo, xo):
        v = img[yi, xi]
        if xo is not None:
            v = np.where((xo | yo)[:, None], 0.0, v)
        return v

    top = at(ya, xa, yao, xao) * (1 - fx) + at(ya, xb, yao, xbo) * fx
    bot = at(yb, xa, ybo, xao) * (1 - fx) + at(yb, xb, ybo, xbo) * fx
    return (top * (1 - fy) + bot * fy).astype(np.float32)


# --------------------------------------------------------------------------- the maps


@dataclass
class Source:
    """What one material slot gives a map: a `value` (linear, a tuple), or an `image` (a key into the images given
    to build) read through `mapping` ((2, 3): image UV = mapping @ (u, v, 1) of the garment's UVs), its Extension and
    interpolation, and `channel`: "rgb", "r", "g", "b", "a", or "value" (Rec. 709 luminance, as Blender turns a
    colour into a number). `strength`: a normal map's."""
    value: tuple | None = None
    image: str | None = None
    channel: str = "rgb"
    mapping: np.ndarray = field(default_factory=lambda: np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    extension: str = "REPEAT"
    closest: bool = False
    strength: float = 1.0


CHANNELS = {"color": 3, "value": 1, "normal": 3}


def _pick(rgba, channel):
    if channel == "rgb":
        return rgba[:, :3]
    if channel == "value":
        return (rgba[:, :3] @ LUMA)[:, None]
    return rgba[:, "rgba".index(channel)][:, None]


def level_for(inverse_2x2, mapping_2x2, image_size, atlas_size: int) -> int:
    """The mip level whose texels are about one atlas texel (the finer one): log2 of the image texels per atlas
    texel along a side, rounded down."""
    ratio = abs(float(np.linalg.det(inverse_2x2))) * abs(float(np.linalg.det(mapping_2x2))) \
        * image_size[0] * image_size[1] / float(atlas_size) ** 2
    if ratio <= 1.0:
        return 0
    return int(math.floor(0.5 * math.log2(ratio)))


def decode_normals(rgb) -> np.ndarray:
    n = np.asarray(rgb, np.float32) * 2.0 - 1.0
    return _unit(n)


def _unit(n) -> np.ndarray:
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    flat = np.zeros_like(n)
    flat[..., 2] = 1.0
    return np.where(length > 1e-12, n / np.maximum(length, 1e-12), flat).astype(np.float32)


def encode_normals(n, directx: bool = False) -> np.ndarray:
    """Unit tangent-space normals as a normal map's colours, green up (OpenGL, Blender) or down (`directx`,
    Unreal)."""
    out = np.asarray(n, np.float32) * 0.5 + 0.5
    if directx:
        out = out.copy()
        out[..., 1] = 1.0 - out[..., 1]
    return out


def build(kind: str, owner, tri_group, tri_source, packing: Packing, sources, images, size: int,
          default=None) -> np.ndarray:
    """(size, size, C) one atlas map, `kind` "color" (RGB), "value" (one channel) or "normal" (unit tangent-space
    vectors). Each texel a triangle holds (`owner`, from rasterize) takes its triangle's source (`tri_source` indexes
    `sources`) at the same point of the garment; the others get `default`. `images`: {key: mips(image)}, RGBA."""
    c = CHANNELS[kind]
    out = np.zeros((size, size, c), np.float32)
    if default is not None:
        out[:] = np.asarray(default, np.float32)[:c]
    elif kind == "normal":
        out[..., 2] = 1.0
    owner = np.asarray(owner)
    ys, xs = np.nonzero(owner >= 0)
    if not len(ys):
        return out
    tri = owner[ys, xs]
    grp = np.asarray(tri_group, np.int64)[tri]
    src = np.asarray(tri_source, np.int64)[tri]
    inv = packing.inverse()
    for s in np.unique(src).tolist():
        sel = np.flatnonzero(src == s)
        source = sources[s]
        g = grp[sel]
        if source.value is not None:                          # a normal without a map is the surface's own
            v = np.array([0.0, 0.0, 1.0]) if kind == "normal" else np.asarray(source.value, np.float32).ravel()[:c]
            out[ys[sel], xs[sel]] = v
            continue
        levels = images[source.image]
        atlas = np.column_stack([(xs[sel] + 0.5) / size, (ys[sel] + 0.5) / size, np.ones(len(sel))])
        old = np.einsum("nij,nj->ni", inv[g], atlas)
        img_uv = old @ source.mapping[:, :2].T + source.mapping[:, 2]
        lv = np.array([level_for(inv[k, :, :2], source.mapping[:, :2], levels[0].shape[1::-1], size)
                       for k in range(len(inv))])[g]
        lv = np.minimum(lv, len(levels) - 1)
        vals = np.empty((len(sel), 3 if kind == "normal" else c), np.float32)
        for level in np.unique(lv).tolist():
            at = lv == level
            rgba = sample(levels[level], img_uv[at], source.extension, source.closest)
            vals[at] = _pick(rgba, "rgb" if kind == "normal" else source.channel)
        if kind == "normal":
            n = decode_normals(vals)
            if source.strength != 1.0:
                st = max(float(source.strength), 0.0)
                n = n * st
                n[:, 2] += 1.0 - st
                n = _unit(n)
            r = packing.rotation[g]
            xy = np.einsum("nij,nj->ni", r, n[:, :2])
            vals = _unit(np.column_stack([xy, n[:, 2]]))
        out[ys[sel], xs[sel]] = vals
    return out


# --------------------------------------------------------------------------- texel density


def texels_per_length(texel_area, surface_area) -> float:
    """Texels per unit of surface length: the square root of the texels a surface takes (summed over its triangles)
    by its area. 0 for no area."""
    s = float(np.sum(surface_area))
    return math.sqrt(float(np.sum(texel_area)) / s) if s > 0 else 0.0


def uv_areas(tri_uv) -> np.ndarray:
    """(T,) each triangle's area in UV space."""
    return _tri_area(tri_uv)


def surface_areas(tri_points) -> np.ndarray:
    """(T,) each triangle's area, (T, 3, 3) corners."""
    p = np.asarray(tri_points, np.float64).reshape(-1, 3, 3)
    return 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)

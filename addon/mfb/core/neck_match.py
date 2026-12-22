"""Neck Seam Match maths: how far the head's and the body's base colour differ along the neck seam, and the band of
texture that changes so they meet. No bpy: reading the meshes and images, and the material swap, are in
blender/neck_match.py.

The head and the body meet at the neck vertex on vertex (core.expression.neck_seam pairs them), but each has its own
UV layout and texture, so a point of the seam lies at one UV place in the head's image and at another in the body's.
Each seam edge is open (one face uses it) on both meshes, and its face gives the UVs of its two ends there: the edge
is read at the same points along it in both images, a little inside its face, so the texels of the island's border
and the padding past it don't count. The colours are averaged along the seam (a Gaussian over SMOOTH_CM): pores and
painted detail don't count, the tone does.

The correction is a gain per colour channel (linear colour), the head's mean over the body's at each seam vertex: a
gain keeps the texture's own detail and contrast, and an image can't go below black. The side that changes takes all
of it at the seam, fading out (smoothstep) over the band, measured across the mesh from the seam (geodesic, along its
edges), so it doesn't reach the chin or the shoulders through the air. Each vertex takes the gain of the seam vertex
nearest to it there; the texels between vertices interpolate it and their distance, and fade by that (images as in
core.texture: float arrays of shape (height, width, channels), rows from the bottom, v = 0, up). So the change is
continuous everywhere: at the band's edge it is none, and across a UV seam inside the band both sides take the same
vertex values.
"""

from __future__ import annotations

import heapq

import numpy as np

from . import texture as T

SAMPLES_PER_EDGE = 8            # points read along each seam edge
DEPTHS_TEXELS = (1.5, 3.0)      # how far inside its face each point is read, in texels
SMOOTH_CM = 2.0                 # the colours are averaged along the seam over about this length (Gaussian sigma: half)
GAIN_RANGE = (0.2, 5.0)         # a gain beyond these is clipped (a black or burnt-out texture at the seam)
FULL_LEVELS = 16.0              # Check's colours: red at a difference of this many sRGB levels (of 255)

COLOUR_ATTR = "MFB Neck Seam Difference"    # the colour attribute Check paints on the head and the body
PROP_COLOURS = "mfb_neck_match_colours"     # on a mesh: the name of that attribute, the only one Check replaces or
PROP_COLOURS_SUM = "mfb_neck_match_colours_sum"     # removes (and Export to Unreal leaves out); a digest of it

SIDES = ("BODY", "HEAD", "BOTH")


def owned_colours(me):
    """The colour attribute Check made on a mesh (bpy Mesh, or anything shaped like one), or None: the one its record
    names, if that is still a point float colour holding the colours Check wrote. One of the user's made since under
    that name, or one painted over, is not it."""
    from .fit import colours_digest
    name = me.get(PROP_COLOURS)
    attr = me.color_attributes.get(name) if name else None
    if attr is None or attr.domain != "POINT" or attr.data_type != "FLOAT_COLOR":
        return None
    if me.get(PROP_COLOURS_SUM) != colours_digest(attr):
        return None
    return attr


# --------------------------------------------------------------------------- the seam in both UV layouts


def in_tile(loop_start, loop_total, loop_uv) -> np.ndarray:
    """The corners' UVs (L, 2) with each face moved by whole tiles so its UV centre lies in 0..1: an image that
    repeats (an image node's default) shows the same texel at u and u + 1, and a MetaHuman body's UVs lie in the
    second tile (u 1..2)."""
    start = np.asarray(loop_start, np.int64)
    total = np.asarray(loop_total, np.int64)
    uv = np.asarray(loop_uv, np.float64).reshape(-1, 2)
    if not len(start):
        return uv.copy()
    centre = np.add.reduceat(uv, start, axis=0) / total[:, None]
    return uv - np.repeat(np.floor(centre), total, axis=0)


def open_edges(loop_start, loop_total, loop_vert, loop_uv) -> dict:
    """The edges only one face uses, of a mesh given as Blender stores it (per face: its first corner and corner
    count; per corner: its vertex and UV). A dict of arrays, one row per edge: "key" (lo * n + hi, sorted), "lo" and
    "hi" (its two vertices, lo < hi), "uv_lo" and "uv_hi" (their UVs in that face) and "centre" (the face's mean
    UV)."""
    start = np.asarray(loop_start, np.int64)
    total = np.asarray(loop_total, np.int64)
    vert = np.asarray(loop_vert, np.int64)
    uv = np.asarray(loop_uv, np.float64).reshape(-1, 2)
    empty = {"key": np.zeros(0, np.int64), "lo": np.zeros(0, np.int64), "hi": np.zeros(0, np.int64),
             "uv_lo": np.zeros((0, 2)), "uv_hi": np.zeros((0, 2)), "centre": np.zeros((0, 2))}
    if not len(start) or not len(vert):
        return empty
    face = np.repeat(np.arange(len(start)), total)
    loop = np.arange(len(vert))
    nxt = start[face] + (loop - start[face] + 1) % total[face]
    a, b = vert[loop], vert[nxt]
    n = int(vert.max()) + 1
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = lo * n + hi
    keys, first, count = np.unique(key, return_index=True, return_counts=True)
    one = first[(count == 1) & (keys % n != keys // n)]
    sums = np.add.reduceat(uv, start, axis=0) if len(start) else np.zeros((0, 2))
    centre = sums / total[:, None]
    a_is_lo = a[one] == lo[one]
    uv_a, uv_b = uv[loop[one]], uv[nxt[one]]
    return {"key": key[one], "lo": lo[one], "hi": hi[one],
            "uv_lo": np.where(a_is_lo[:, None], uv_a, uv_b), "uv_hi": np.where(a_is_lo[:, None], uv_b, uv_a),
            "centre": centre[face[one]], "n": n}


def seam_edges(head_open: dict, body_open: dict, head_seam, body_seam) -> dict:
    """The seam's edges, each on both meshes: the head's open edges between two seam vertices whose partners have an
    open edge between them on the body. `head_seam`, `body_seam`: the paired vertices (head_seam[i] meets
    body_seam[i]). A dict of arrays, one row per edge: "ends" (its two seam indexes, i), "head_uv" and "body_uv"
    ((2, 2): the UVs of its two ends on each mesh), "head_centre" and "body_centre" (the UV centre of its face)."""
    head_seam = np.asarray(head_seam, np.int64)
    body_seam = np.asarray(body_seam, np.int64)
    out = {"ends": np.zeros((0, 2), np.int64), "head_uv": np.zeros((0, 2, 2)), "body_uv": np.zeros((0, 2, 2)),
           "head_centre": np.zeros((0, 2)), "body_centre": np.zeros((0, 2))}
    if not len(head_seam) or not len(head_open["key"]) or not len(body_open["key"]):
        return out
    index = {int(v): i for i, v in enumerate(head_seam)}
    ia = np.array([index.get(int(v), -1) for v in head_open["lo"]], np.int64)
    ib = np.array([index.get(int(v), -1) for v in head_open["hi"]], np.int64)
    on = (ia >= 0) & (ib >= 0)
    ia, ib = ia[on], ib[on]
    pa, pb = body_seam[ia], body_seam[ib]
    n = body_open["n"]
    want = np.minimum(pa, pb) * n + np.maximum(pa, pb)
    order = np.argsort(body_open["key"])
    pos = np.searchsorted(body_open["key"], want, sorter=order)
    pos = np.minimum(pos, len(order) - 1)
    row = order[pos]
    found = body_open["key"][row] == want
    ia, ib, pa, row = ia[found], ib[found], pa[found], row[found]
    hrow = np.flatnonzero(on)[found]
    pa_lo = body_open["lo"][row] == pa
    out["ends"] = np.stack([ia, ib], axis=1)
    out["head_uv"] = np.stack([head_open["uv_lo"][hrow], head_open["uv_hi"][hrow]], axis=1)
    out["body_uv"] = np.stack([np.where(pa_lo[:, None], body_open["uv_lo"][row], body_open["uv_hi"][row]),
                               np.where(pa_lo[:, None], body_open["uv_hi"][row], body_open["uv_lo"][row])], axis=1)
    out["head_centre"] = head_open["centre"][hrow]
    out["body_centre"] = body_open["centre"][row]
    return out


def _inward(uv, centre, size_hw, depth: float) -> np.ndarray:
    """Pixel coordinates (x, y; texel centres at i + 0.5) of UV points moved `depth` texels towards their face's UV
    centre (no further than it)."""
    h, w = size_hw
    scale = np.array([w, h], np.float64)
    p, c = np.asarray(uv, np.float64) * scale, np.asarray(centre, np.float64) * scale
    d = c - p
    length = np.linalg.norm(d, axis=1, keepdims=True)
    return p + d * np.minimum(1.0, depth / np.maximum(length, 1e-12))


def bilinear(img, xy, convert=None) -> np.ndarray:
    """(N, C) an image's colours at pixel coordinates `xy` (N, 2: x, y, texel centres at i + 0.5), bilinear, clamped
    at the image's edges. `convert`: applied to the four texels read before they are mixed (sRGB to linear, for an
    image stored in sRGB), so the whole image needn't be converted."""
    convert = convert or (lambda c: c)
    img = np.asarray(img)
    h, w = img.shape[:2]
    x = np.clip(np.asarray(xy, np.float64)[:, 0] - 0.5, 0.0, w - 1)
    y = np.clip(np.asarray(xy, np.float64)[:, 1] - 0.5, 0.0, h - 1)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    top = convert(img[y0, x0]) * (1 - fx) + convert(img[y0, x1]) * fx
    bot = convert(img[y1, x0]) * (1 - fx) + convert(img[y1, x1]) * fx
    return (top * (1 - fy) + bot * fy).astype(np.float64)


def samples(edges: dict, seam_points, head_img, body_img, head_linear=None,
            body_linear=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(points (S, 3), head colours (S, 3), body colours (S, 3)): the two images read at the same points along each
    seam edge (`seam_points`: where each seam vertex is, (V, 3)), SAMPLES_PER_EDGE of them, each at the DEPTHS_TEXELS
    inside the edge's face in its own image, their first three channels. `head_linear`, `body_linear`: how to make
    each image's values linear (see bilinear), when they aren't."""
    if not len(edges["ends"]):
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3))
    t = (np.arange(SAMPLES_PER_EDGE) + 0.5) / SAMPLES_PER_EDGE
    p = np.asarray(seam_points, np.float64)
    a, b = p[edges["ends"][:, 0]], p[edges["ends"][:, 1]]
    points = (a[:, None, :] * (1 - t)[None, :, None] + b[:, None, :] * t[None, :, None]).reshape(-1, 3)

    def read(img, uv, centre, convert):
        img = np.asarray(img)
        if img.shape[2] < 3:
            img = img[..., :1]
        q = (uv[:, None, 0, :] * (1 - t)[None, :, None] + uv[:, None, 1, :] * t[None, :, None]).reshape(-1, 2)
        cc = np.repeat(centre, SAMPLES_PER_EDGE, axis=0)
        got = np.mean([bilinear(img, _inward(q, cc, img.shape[:2], d), convert) for d in DEPTHS_TEXELS], axis=0)
        return np.repeat(got, 3, axis=1) if got.shape[1] == 1 else got[:, :3]

    return (points, read(head_img, edges["head_uv"], edges["head_centre"], head_linear),
            read(body_img, edges["body_uv"], edges["body_centre"], body_linear))


def seam_colours(points, head, body, at, smooth_cm: float = SMOOTH_CM) -> tuple[np.ndarray, np.ndarray]:
    """(head (V, C), body (V, C)): the colours read at `points` (S, 3, cm), averaged around each seam vertex `at`
    (V, 3, cm) with a Gaussian of sigma smooth_cm / 2."""
    points, at = np.asarray(points, np.float64), np.asarray(at, np.float64)
    d2 = ((at[:, None, :] - points[None, :, :]) ** 2).sum(-1)
    sigma = max(smooth_cm, 1e-6) / 2.0
    wgt = np.exp(-(d2 - d2.min(1, keepdims=True)) / (2 * sigma * sigma))    # the nearest point always counts
    wgt /= wgt.sum(1, keepdims=True)
    return wgt @ np.asarray(head, np.float64), wgt @ np.asarray(body, np.float64)


def gains(head, body, side: str) -> tuple[np.ndarray, np.ndarray]:
    """(head gains, body gains), per seam vertex and channel, that make both sides meet: the body takes the head's
    colour ("BODY"), the head the body's ("HEAD"), or both meet halfway, geometrically ("BOTH")."""
    if side not in SIDES:
        raise ValueError(f"unknown side {side!r}")
    h, b = np.asarray(head, np.float64), np.asarray(body, np.float64)
    ratio = np.clip(np.maximum(h, 1e-6) / np.maximum(b, 1e-6), *GAIN_RANGE)
    one = np.ones_like(ratio)
    if side == "BODY":
        return one, ratio
    if side == "HEAD":
        return 1.0 / ratio, one
    return 1.0 / np.sqrt(ratio), np.sqrt(ratio)


def levels(head, body) -> np.ndarray:
    """(V, 3) how far apart two linear colours are, in sRGB levels (of 255) per channel."""
    return np.abs(T.linear_to_srgb(np.asarray(head)[..., :3]).astype(np.float64)
                  - T.linear_to_srgb(np.asarray(body)[..., :3]).astype(np.float64)) * 255.0


# --------------------------------------------------------------------------- the band


def seam_distance(points, edges, seam, limit: float) -> tuple[np.ndarray, np.ndarray]:
    """(distance (P,), nearest (P,)): how far each vertex is from the seam vertices `seam` along the mesh's edges
    (Dijkstra; `points` (P, 3)), and which of them (an index into `seam`) is nearest that way. Vertices further than
    `limit` get inf and -1."""
    points = np.asarray(points, np.float64)
    n = len(points)
    dist = np.full(n, np.inf)
    near = np.full(n, -1, np.int64)
    e = np.asarray(edges, np.int64).reshape(-1, 2)
    if not n or not len(seam):
        return dist, near
    both = np.concatenate([e, e[:, ::-1]])
    order = np.argsort(both[:, 0], kind="stable")
    both = both[order]
    first = np.searchsorted(both[:, 0], np.arange(n + 1))
    length = np.linalg.norm(points[both[:, 0]] - points[both[:, 1]], axis=1)
    heap = []
    for i, v in enumerate(np.asarray(seam, np.int64)):
        if dist[v] > 0:
            dist[v], near[v] = 0.0, i
            heap.append((0.0, int(v)))
    heapq.heapify(heap)
    nbr, lens, first = both[:, 1].tolist(), length.tolist(), first.tolist()
    while heap:
        d, v = heapq.heappop(heap)
        if d > dist[v]:
            continue
        src = near[v]
        for k in range(first[v], first[v + 1]):
            u = nbr[k]
            nd = d + lens[k]
            if nd < dist[u] and nd <= limit:
                dist[u], near[u] = nd, src
                heapq.heappush(heap, (nd, u))
    return dist, near


def fade(dist, band: float) -> np.ndarray:
    """How much of the seam's correction a point `dist` from it takes: 1 on the seam, 0 from `band` on (smoothstep)."""
    t = np.clip(np.asarray(dist, np.float64) / max(band, 1e-12), 0.0, 1.0)
    return 1.0 - t * t * (3.0 - 2.0 * t)


def band_values(dist, nearest, gain, band: float) -> np.ndarray:
    """(P, 1 + C) per vertex: its distance from the seam (`band` for one further away), then the change of the gain
    of its nearest seam vertex, gain - 1 (0 beyond the band). The texels between vertices interpolate both, and fade
    the change by their own distance (correction): a fade worked out per vertex then interpolated would bend at every
    ring of vertices, and fall short already next to the seam."""
    gain = np.asarray(gain, np.float64)
    near = np.asarray(nearest)
    dist = np.asarray(dist, np.float64)
    out = np.zeros((len(dist), 1 + gain.shape[1]))
    on = (near >= 0) & np.isfinite(dist) & (dist < band)
    out[:, 0] = np.where(on, dist, band)
    out[on, 1:] = gain[near[on]] - 1.0
    return out


def raster(height: int, width: int, tri_uv, tri_val, box=None) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Draw triangles into an image region: each texel whose centre lies in a triangle (UV, (T, 3, 2)) takes the
    values of its corners (`tri_val`, (T, 3, C)) interpolated there (barycentric, linear). `box`: (x0, y0, x1, y1) the
    region (pixels, x1 and y1 excluded); the triangles' own bounds by default. Returns (y0, x0, values (bh, bw, C),
    inside (bh, bw)). A later triangle draws over an earlier one."""
    tri_uv = np.asarray(tri_uv, np.float64).reshape(-1, 3, 2)
    tri_val = np.asarray(tri_val, np.float64)
    c = tri_val.shape[2] if tri_val.ndim == 3 else 1
    px = tri_uv * np.array([width, height], np.float64) - 0.5           # texel centres at integers
    if box is None:
        if not len(px):
            return 0, 0, np.zeros((0, 0, c)), np.zeros((0, 0), bool)
        lo, hi = np.floor(px.min((0, 1))).astype(int), np.ceil(px.max((0, 1))).astype(int) + 1
        box = (lo[0], lo[1], hi[0], hi[1])
    x0, y0 = max(int(box[0]), 0), max(int(box[1]), 0)
    x1, y1 = min(int(box[2]), width), min(int(box[3]), height)
    bw, bh = max(x1 - x0, 0), max(y1 - y0, 0)
    vals = np.zeros((bh, bw, c))
    inside = np.zeros((bh, bw), bool)
    for p, v in zip(px, tri_val.reshape(len(px), 3, c)):
        lx, ly = max(int(np.ceil(p[:, 0].min() - 1e-9)), x0), max(int(np.ceil(p[:, 1].min() - 1e-9)), y0)
        hx, hy = min(int(np.floor(p[:, 0].max() + 1e-9)), x1 - 1), min(int(np.floor(p[:, 1].max() + 1e-9)), y1 - 1)
        if hx < lx or hy < ly:
            continue
        (ax, ay), (bx, by), (cx, cy) = p
        area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(area) < 1e-12:
            continue
        gx, gy = np.meshgrid(np.arange(lx, hx + 1, dtype=np.float64), np.arange(ly, hy + 1, dtype=np.float64))
        w0 = ((bx - gx) * (cy - gy) - (cx - gx) * (by - gy)) / area
        w1 = ((cx - gx) * (ay - gy) - (ax - gx) * (cy - gy)) / area
        w2 = 1.0 - w0 - w1
        eps = 1e-9
        hit = (w0 >= -eps) & (w1 >= -eps) & (w2 >= -eps)
        if not hit.any():
            continue
        yy, xx = np.nonzero(hit)
        sub = vals[ly - y0:hy - y0 + 1, lx - x0:hx - x0 + 1]
        sub[yy, xx] = w0[hit][:, None] * v[0] + w1[hit][:, None] * v[1] + w2[hit][:, None] * v[2]
        inside[ly - y0:hy - y0 + 1, lx - x0:hx - x0 + 1][yy, xx] = True
    return y0, x0, vals, inside


def correction(height: int, width: int, tri_uv, tri_vert, values, band: float, pad_texels: int):
    """Where an image changes and by how much: (y0, x0, change (bh, bw, C), changed (bh, bw)), or None when nothing
    does. `tri_uv` (T, 3, 2) and `tri_vert` (T, 3): the mesh's triangles, their corners' UVs and vertices; `values`
    (P, 1 + C): band_values. The band's triangles are drawn, over every other triangle in the region around them (an
    island the band doesn't reach stays as it is); each texel takes (gain - 1) x fade(its distance), then the change
    goes `pad_texels` past the islands' borders (core.texture.pad), where filtering and mipmaps read."""
    values = np.asarray(values, np.float64)
    tri_vert = np.asarray(tri_vert, np.int64).reshape(-1, 3)
    tri_uv = np.asarray(tri_uv, np.float64).reshape(-1, 3, 2)
    corner = values[tri_vert]
    inband = np.any(corner[..., 0] < band, axis=1) & np.any(corner[..., 1:] != 0, axis=(1, 2))
    if not inband.any():
        return None
    px = tri_uv * np.array([width, height], np.float64) - 0.5
    lo = np.floor(px[inband].min((0, 1))).astype(int) - pad_texels
    hi = np.ceil(px[inband].max((0, 1))).astype(int) + 1 + pad_texels
    tlo, thi = px.min(1), px.max(1)
    near = ~inband & np.all(thi >= lo, axis=1) & np.all(tlo <= hi, axis=1)
    order = np.concatenate([np.flatnonzero(near), np.flatnonzero(inband)])        # the band drawn last
    y0, x0, vals, inside = raster(height, width, tri_uv[order], corner[order], (lo[0], lo[1], hi[0], hi[1]))
    if not vals.size:
        return None
    change = vals[..., 1:] * fade(vals[..., 0], band)[..., None]
    change[~inside] = 0.0
    change = T.pad(change.astype(np.float32), inside, pad_texels).astype(np.float64)
    changed = np.any(change != 0, axis=2)
    return y0, x0, change, changed


def apply(rgb, change) -> np.ndarray:
    """Linear colours (N, C) times their gains (1 + change), not below 0."""
    return np.maximum(np.asarray(rgb, np.float64) * (1.0 + np.asarray(change, np.float64)), 0.0)

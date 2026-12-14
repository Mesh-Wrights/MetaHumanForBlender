"""Hidden Skin maths: where to look for garments from the skin, how the mark fades along its edge, and the mask Unreal
reads. No bpy: the ray queries are in blender/hidden_skin.py.

The mask is Unreal's Body Hidden Face Map: a greyscale image in the body's UVs. Unreal removes a triangle when every
texel it touches is black (0.1 or less), keeps it as it is where the texels are white (0.9 or more), and pulls the
vertices in between inwards.
"""
from __future__ import annotations

import heapq
import struct
import zlib

import numpy as np

from .texture import pad

# The directions looked in from the skin: its normal, then two rings around it. The wide ring comes first: it is the one
# that sees out of a cuff.
RINGS = ((60.0, 8), (30.0, 8))
WIDE = 0.6                 # the wide ring's directions have a smaller cosine with the normal than this
PAD = 8                    # texels the mask goes on past the UV islands: the lower LODs' seams sit a little outside
                           # LOD 0's, and Unreal can read one texel beside the UV it looks up


def cone(normals) -> tuple[np.ndarray, np.ndarray]:
    """(D, V, 3) unit directions around each unit normal (the normal itself first), and (D,) their cosines with it."""
    n = np.asarray(normals, np.float64).reshape(-1, 3)
    axis = np.eye(3)[np.argmin(np.abs(n), axis=1)]             # the axis furthest from the normal
    u = np.cross(n, axis)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    v = np.cross(n, u)
    dirs, cosines = [n], [1.0]
    for degrees, count in RINGS:
        c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
        for a in 2.0 * np.pi * np.arange(count) / count:
            dirs.append(c * n + s * (np.cos(a) * u + np.sin(a) * v))
            cosines.append(c)
    return np.stack(dirs), np.array(cosines)


def pose(points, joints, weights, matrices) -> np.ndarray:
    """Points moved by linear skinning, as Unreal does it: (V, K) joints and weights, (J, 4, 4) matrices. Weights are
    scaled to sum to 1; a point without any stays."""
    p = np.asarray(points, np.float64).reshape(-1, 3)
    w = np.asarray(weights, np.float64)
    total = w.sum(axis=1, keepdims=True)
    w = np.divide(w, total, out=np.zeros_like(w), where=total > 0.0)
    m = np.asarray(matrices, np.float64)[np.asarray(joints, np.int64)]            # (V, K, 4, 4)
    moved = np.einsum("vk,vkij,vj->vi", w, m[..., :3, :3], p) + np.einsum("vk,vki->vi", w, m[..., :3, 3])
    return np.where(total > 0.0, moved, p)


def fade(points, edges, covered, shown, margin: float) -> np.ndarray:
    """(V,) the mark: 0 on skin that isn't covered, and on `shown` vertices; on covered skin, the distance to the
    nearest of those along the mesh's edges over `margin`, up to 1."""
    p = np.asarray(points, np.float64).reshape(-1, 3)
    mark = np.asarray(covered, bool) & ~np.asarray(shown, bool)
    if margin <= 0.0:
        return mark.astype(np.float64)
    e = np.asarray(edges, np.int64).reshape(-1, 2)
    length = np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1)
    near: list[list] = [[] for _ in range(len(p))]
    for (a, b), d in zip(e.tolist(), length.tolist()):
        near[a].append((b, d))
        near[b].append((a, d))
    far = np.where(mark, margin, 0.0).tolist()
    heap = [(0.0, i) for i in np.flatnonzero(~mark).tolist()]
    while heap:
        d, i = heapq.heappop(heap)
        if d > far[i]:
            continue
        for j, step in near[i]:
            if d + step < far[j]:
                far[j] = d + step
                heapq.heappush(heap, (far[j], j))
    return np.array(far) / margin


def rasterize(uvs, values, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw triangles into a size x size image: (T, 3, 2) UVs in 0-1, (T, 3) values at the corners, blended across each
    triangle at the centre of every texel it holds. Returns (image, which texels were drawn), rows from v = 0 up."""
    uv = np.asarray(uvs, np.float64).reshape(-1, 3, 2) * size - 0.5          # in texels, centres on whole numbers
    val = np.asarray(values, np.float64).reshape(-1, 3)
    image, drawn = np.zeros((size, size)), np.zeros((size, size), bool)
    a, e1, e2 = uv[:, 0], uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    low = np.clip(np.ceil(uv.min(axis=1) - 1e-6), 0, size).astype(np.int64)
    high = np.clip(np.floor(uv.max(axis=1) + 1e-6), -1, size - 1).astype(np.int64)
    box = np.where((area != 0.0)[:, None], np.maximum(high - low + 1, 0), 0)
    count = box[:, 0] * box[:, 1]
    ends = np.cumsum(count)
    first = 0
    while first < len(uv):                           # a few million texels at a time
        last = max(int(np.searchsorted(ends, (ends[first - 1] if first else 0) + 4_000_000, "right")), first + 1)
        t = np.repeat(np.arange(first, last), count[first:last])
        k = np.arange(len(t)) - np.repeat(ends[first:last] - count[first:last], count[first:last]) \
            + (ends[first - 1] if first else 0)
        x, y = low[t, 0] + k % box[t, 0], low[t, 1] + k // box[t, 0]
        dx, dy = x - a[t, 0], y - a[t, 1]
        b1 = (dx * e2[t, 1] - dy * e2[t, 0]) / area[t]
        b2 = (dy * e1[t, 0] - dx * e1[t, 1]) / area[t]
        b0 = 1.0 - b1 - b2
        held = np.minimum(np.minimum(b0, b1), b2) >= -1e-6
        t, x, y = t[held], x[held], y[held]
        image[y, x] = b0[held] * val[t, 0] + b1[held] * val[t, 1] + b2[held] * val[t, 2]
        drawn[y, x] = True
        first = last
    return image, drawn


def mask(uvs, mark, size: int) -> np.ndarray:
    """The Body Hidden Face Map: (size, size) bytes, rows from the top down as an image file holds them, black where
    the mark is 1 and white where it is 0. `uvs`: (T, 3, 2) the body's triangles in UV space, whatever tile each lies
    in (a MetaHuman body's lie in the second); `mark`: (T, 3) the mark at their corners."""
    uv = np.asarray(uvs, np.float64).reshape(-1, 3, 2)
    uv = uv - np.floor(uv.mean(axis=1, keepdims=True))         # by triangle: one can end right on the tile's edge
    keep, drawn = rasterize(uv, 1.0 - np.asarray(mark, np.float64).reshape(-1, 3), size)
    keep[~drawn] = 1.0
    keep = pad(keep[..., None], drawn, PAD)[..., 0]
    return np.round(np.clip(keep, 0.0, 1.0) * 255.0).astype(np.uint8)[::-1]


def png(grey) -> bytes:
    """An 8-bit greyscale image, (height, width) bytes with rows from the top down, as a PNG file."""
    grey = np.asarray(grey, np.uint8)
    h, w = grey.shape
    rows = np.zeros((h, w + 1), np.uint8)                      # each row starts with its filter: 0, none
    rows[:, 1:] = grey

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows.tobytes(), 6)) + chunk(b"IEND", b""))

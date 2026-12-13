"""Penetration Report maths: which garment vertices lie under the skin, how deep, and which can't be told. No bpy:
the surface queries are in blender/penetration.py.

A garment vertex's signed distance to the skin is its distance to the nearest point of the skin's surface, negative
when it lies on the inner side of the skin there. The side comes from the pseudo-normal at that point (Baerentzen
and Aanaes): the triangle's normal inside a triangle, the sum of its two triangles' normals on an edge, and the
angle-weighted normal on a vertex. On a closed surface that side is the right one wherever the nearest point lies.

The skin is the body mesh and the head mesh together. They meet along the neck seam, where open-edge vertices of
the two meshes closer than WELD_MM are welded, so the skin is closed there. Where the nearest point lies on an
open edge left (the body's neck hole with no head, a seam moved by an edit of one mesh alone, a hole in one mesh),
either side is as likely: the vertex is counted apart, as ambiguous, never as under the skin.
"""

from __future__ import annotations

import numpy as np

UNDER_MM = 0.01            # deeper than this is under the skin (float noise on a garment lying on it is not)
EDGE_BARY = 1e-4           # a nearest point this close to an edge (in barycentric terms) lies on it
WELD_MM = 0.5              # open-edge vertices closer than this are one vertex: the neck seam, where the
                           # archetype's head and body differ by up to 0.07 mm (its vertices are ~1 cm apart)

COLOUR_ATTR = "MFB Penetration"
# On a mesh: the name of the colour layer the report made there. That layer is a diagnostic and stays the report's,
# whatever is done to it or to the mesh: the next report replaces it and Export to Unreal leaves it out.
PROP_COLOURS = "mfb_penetration_colours"
PROP_RED = "mfb_penetration_red_mm"        # next to it: the depth that layer shows in red
RED_MM = 5.0                               # ... by default, and for a layer made before it was recorded


def _opposite(t):
    """The edge opposite each corner of triangles t: (T, 3, 2) sorted vertex pairs."""
    a = t[:, [1, 2, 0]]
    b = t[:, [2, 0, 1]]
    return np.stack([np.minimum(a, b), np.maximum(a, b)], axis=-1)


def _edge_ids(t) -> tuple[np.ndarray, np.ndarray]:
    """(T * 3,) the number of the edge opposite each corner of triangles t (T, 3), the same for each triangle that
    uses it, and how many triangles use each edge. An edge's two vertices make one integer: sorting those is several
    times faster than sorting pairs."""
    pairs = _opposite(t).reshape(-1, 2)
    if not len(pairs):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    _, ids, counts = np.unique(pairs[:, 0] * (int(pairs.max()) + 1) + pairs[:, 1], return_inverse=True,
                               return_counts=True)
    return ids.ravel(), counts


def open_edges(tris) -> np.ndarray:
    """(T, 3) bool: whether a triangle's edge opposite each of its corners is an open edge, used by no other
    triangle. A quad's diagonal is used by both its triangles, so the open edges are the mesh's own."""
    ids, counts = _edge_ids(np.asarray(tris, np.int64).reshape(-1, 3))
    return (counts[ids] == 1).reshape(-1, 3)


def open_vertices(tris, n_vertices: int, edges=None) -> np.ndarray:
    """(V,) bool: the vertices on an open edge (`edges`: the triangles' open edges, if known already)."""
    t = np.asarray(tris, np.int64).reshape(-1, 3)
    out = np.zeros(n_vertices, bool)
    if len(t):
        out[_opposite(t)[open_edges(t) if edges is None else edges].ravel()] = True
    return out


def weld(points, candidates, tol: float, groups=None) -> np.ndarray:
    """(V,) vertex ids: each of `candidates` (vertex indices) takes the id of the nearest lower-indexed candidate of
    another group (`groups`, one per vertex: the mesh it belongs to) within `tol`, one to one: a vertex matches at
    most one other, so several rim vertices of one mesh never close on one vertex of another. Every other vertex
    keeps its own id. Without groups, none merges."""
    p = np.asarray(points, np.float64)
    ids = np.arange(len(p))
    if groups is None:
        return ids
    grp = np.asarray(groups)
    matched = np.zeros(len(p), bool)
    cells: dict[tuple, list[int]] = {}
    tol = max(float(tol), 1e-12)
    for v in np.sort(np.asarray(candidates, np.int64)):
        key = tuple(np.floor(p[v] / tol).astype(np.int64))
        best, best_d = -1, tol
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for u in cells.get((key[0] + dx, key[1] + dy, key[2] + dz), ()):
                        d = np.linalg.norm(p[u] - p[v])
                        if grp[u] != grp[v] and not matched[u] and d <= best_d:
                            best, best_d = u, d
        if best >= 0:
            ids[v] = best
            matched[best] = matched[v] = True
        else:
            cells.setdefault(key, []).append(v)
    return ids


def barycentric(points, a, b, c) -> np.ndarray:
    """(N, 3) barycentric coordinates of points on (or near) triangles abc."""
    p, a, b, c = (np.asarray(x, np.float64) for x in (points, a, b, c))
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = (v0 * v0).sum(-1), (v0 * v1).sum(-1), (v1 * v1).sum(-1)
    d20, d21 = (v2 * v0).sum(-1), (v2 * v1).sum(-1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) > 0, den, 1.0)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    return np.stack([1.0 - v - w, v, w], axis=-1)


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 0, v / np.where(n > 0, n, 1.0), 0.0)


class Skin:
    """The skin's triangles in one space: points (V, 3), triangles (T, 3) wound outward, and the mesh each vertex
    belongs to (`groups`). Open-edge vertices of different meshes within `weld_tol` (in its units) are one vertex;
    then come the open edges and vertices left, and the pseudo-normals of faces, edges and vertices."""

    def __init__(self, points, tris, groups, weld_tol: float):
        self.points = np.asarray(points, np.float64).reshape(-1, 3)
        self.tris = np.asarray(tris, np.int64).reshape(-1, 3)
        n = len(self.points)
        loose = np.flatnonzero(open_vertices(self.tris, n))
        ids = weld(self.points, loose, weld_tol, groups)
        welded = ids[self.tris]
        edge, uses = _edge_ids(welded)
        self.edges = (uses[edge] == 1).reshape(-1, 3)
        self.open = open_vertices(welded, n, self.edges)[ids]
        tp = self.points[self.tris]
        self.face_normals = _unit(np.cross(tp[:, 1] - tp[:, 0], tp[:, 2] - tp[:, 0]))
        vn = np.zeros((n, 3))
        for k in range(3):                       # the angle at each corner weighs its face's normal
            e1 = _unit(tp[:, (k + 1) % 3] - tp[:, k])
            e2 = _unit(tp[:, (k + 2) % 3] - tp[:, k])
            angle = np.arccos(np.clip((e1 * e2).sum(-1), -1.0, 1.0))
            np.add.at(vn, welded[:, k], angle[:, None] * self.face_normals)
        self.vertex_normals = vn[ids]
        en = np.zeros((len(uses), 3))
        np.add.at(en, edge, np.repeat(self.face_normals, 3, axis=0))
        self.edge_normals = en[edge].reshape(-1, 3, 3)            # the edge opposite each corner

    def classify(self, points, nearest, tri_index, mm_per_unit: float, normals: bool = False):
        """(signed_mm, ambiguous) for points whose nearest skin points are `nearest`, on triangles `tri_index`.
        signed_mm < 0 is under the skin; ambiguous marks a nearest point on an open edge or vertex. With
        `normals`, also the unit pseudo-normal at each nearest point (zero where it has none: a degenerate
        triangle, or normals that cancel out)."""
        p = np.asarray(points, np.float64).reshape(-1, 3)
        q = np.asarray(nearest, np.float64).reshape(-1, 3)
        ti = np.asarray(tri_index, np.int64)
        corners = self.tris[ti]
        tp = self.points[corners]
        bary = barycentric(q, tp[:, 0], tp[:, 1], tp[:, 2])
        at_vertex = bary > 1.0 - EDGE_BARY                # (N, 3): at that corner
        on_edge = (bary < EDGE_BARY) & ~at_vertex.any(1, keepdims=True)   # on the edge opposite that corner
        normal = self.face_normals[ti].copy()
        rows, k = np.nonzero(on_edge)
        normal[rows] = self.edge_normals[ti[rows], k]
        rows, k = np.nonzero(at_vertex)
        normal[rows] = self.vertex_normals[corners[rows, k]]
        side = np.sign(((p - q) * normal).sum(-1))
        signed = np.linalg.norm(p - q, axis=1) * np.where(side == 0, 1.0, side) * mm_per_unit
        ambiguous = (on_edge & self.edges[ti]).any(1) | (at_vertex & self.open[corners]).any(1)
        if normals:
            return signed, ambiguous, _unit(normal)
        return signed, ambiguous


def under(signed_mm, ambiguous) -> np.ndarray:
    """Vertices under the skin: deeper than UNDER_MM, and not ambiguous."""
    return (np.asarray(signed_mm) < -UNDER_MM) & ~np.asarray(ambiguous, bool)


def deepest(signed_mm, ambiguous) -> tuple[int, float]:
    """(vertex, depth in mm) of the deepest vertex under the skin, or (-1, 0.0) if none is."""
    s = np.asarray(signed_mm, np.float64)
    u = under(s, ambiguous)
    if not u.any():
        return -1, 0.0
    i = int(np.argmin(np.where(u, s, np.inf)))
    return i, float(-s[i])


def crossing_polygons(tris, polygons, clean, hit_tris) -> set[int]:
    """The polygons crossing the skin with none of their vertices under it or ambiguous: of the triangles
    `hit_tris` (indices into `tris`, the garment's triangles, each from polygon `polygons[t]`) that overlap the skin,
    those whose polygon has every vertex `clean` (V,) bool, over all of its triangles."""
    t = np.asarray(tris, np.int64).reshape(-1, 3)
    poly = np.asarray(polygons, np.int64)
    if not len(t):
        return set()
    dirty = np.zeros(int(poly.max()) + 1, bool)
    np.logical_or.at(dirty, poly, ~np.asarray(clean, bool)[t].all(1))
    return {int(poly[h]) for h in hit_tris if not dirty[poly[h]]}


class Tally:
    """The report over frames: per mesh, the vertices under the skin or ambiguous at any frame and the crossing
    polygons; the deepest vertex over all (mesh, vertex, depth, frame, location). A mesh must keep its vertex count
    from frame to frame (`add` raises ValueError otherwise), so a vertex number means one vertex throughout."""

    def __init__(self):
        self.meshes: dict[str, dict] = {}
        self.worst = {"depth": 0.0, "mesh": "", "vertex": -1, "frame": None, "location": None}

    def add(self, name, frame, signed_mm, ambiguous, points, crossing=()) -> bool:
        """Add one mesh at one frame; True if it holds the deepest vertex so far."""
        s = np.asarray(signed_mm, np.float64)
        amb = np.asarray(ambiguous, bool)
        u = under(s, amb)
        r = self.meshes.get(name)
        if r is None:
            r = self.meshes[name] = {"under": u.copy(), "ambiguous": amb.copy(), "crossing": set()}
        elif len(r["under"]) != len(s):
            raise ValueError(f"{name} has {len(s)} vertices at frame {frame} and {len(r['under'])} before")
        else:
            r["under"] |= u
            r["ambiguous"] |= amb
        r["crossing"] |= set(crossing)
        i, depth = deepest(s, amb)
        if depth > self.worst["depth"]:
            self.worst = {"depth": depth, "mesh": name, "vertex": i, "frame": frame,
                          "location": tuple(float(x) for x in np.asarray(points)[i])}
            return True
        return False

    def totals(self) -> dict:
        m = self.meshes.values()
        return {"vertices": sum(len(r["under"]) for r in m), "under": sum(int(r["under"].sum()) for r in m),
                "ambiguous": sum(int(r["ambiguous"].sum()) for r in m),
                "crossing_faces": sum(len(r["crossing"]) for r in m)}


def ramp(signed_mm, ambiguous, full_mm: float) -> np.ndarray:
    """RGBA colours (float, linear): grey-blue above the skin, yellow to red under it (red at `full_mm` deep and
    beyond), magenta where ambiguous."""
    s = np.asarray(signed_mm, np.float64)
    t = np.clip(-s / max(float(full_mm), 1e-9), 0.0, 1.0)
    rgb = np.stack([np.ones_like(t), 0.9 * (1.0 - t), np.zeros_like(t)], axis=1)
    rgb[~under(s, ambiguous)] = (0.3, 0.4, 0.55)
    rgb[np.asarray(ambiguous, bool)] = (0.9, 0.1, 0.9)
    return np.concatenate([rgb, np.ones((len(s), 1))], axis=1).astype(np.float32)


def owned_colours(me):
    """The colour layer the report made on a mesh (bpy Mesh, or anything shaped like one), or None: the point float
    colour layer its record names, painted over or not, the mesh edited or not. A layer of that name and another
    kind (a corner or byte colour) is someone else's."""
    name = me.get(PROP_COLOURS)
    attr = me.color_attributes.get(name) if name else None
    if attr is None or attr.domain != "POINT" or attr.data_type != "FLOAT_COLOR":
        return None
    return attr

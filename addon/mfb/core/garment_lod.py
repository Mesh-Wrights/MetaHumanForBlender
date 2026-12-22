"""Garment LODs maths: names, the share of faces each level keeps, the vertices a reduction must keep where they are,
and the skin weights cut to the joints a level of the body keeps. No bpy: blender/garment_lod.py reads the meshes.

Weights are kept sparse, as in core/bind.py: three flat arrays of the same length, `rows` (vertex), `joints` (joint
index) and `weights`.
"""
from __future__ import annotations

import re

import numpy as np

from . import bind as B

MAX_LODS = 8                         # Unreal's skeletal meshes and a MetaHuman head go up to LOD 7
_SUFFIX = re.compile(r"_LOD(\d+)$")


def lod_name(name: str, lod: int) -> str:
    """The name of a garment's copy at `lod`: `<garment>_LOD<n>`, the suffix Epic's Send to Unreal reads as a level of
    detail (and strips from the asset's name). A name that already ends in one has it replaced."""
    return f"{_SUFFIX.sub('', name)}_LOD{int(lod)}"


def ratios(face_counts) -> list[float]:
    """The share of faces each lower level keeps, from the face counts of the body's levels (LOD 0 first): what the
    body's own levels keep of its LOD 0. Empty for a body with one level."""
    counts = [float(c) for c in face_counts]
    if not counts or counts[0] <= 0.0:
        return []
    return [min(1.0, max(c / counts[0], 0.0)) for c in counts[1:]]


def kept_ancestors(parents, kept) -> np.ndarray:
    """(J,) for each joint, itself if `kept`, else the nearest kept joint above it, else -1. `parents` (J,): each
    joint's parent, -1 (or itself) at a root."""
    parents = np.asarray(parents, np.int64)
    kept = np.asarray(kept, bool)
    out = np.full(len(parents), -1, np.int64)
    for j in range(len(parents)):
        k, seen = j, 0
        while k >= 0 and not kept[k] and seen <= len(parents):
            p = int(parents[k])
            k = -1 if p == k else p
            seen += 1
        out[j] = k if k >= 0 and kept[k] else -1
    return out


def keep_joints(rows, joints, weights, to, joint_count: int):
    """The weights with each joint's moved to `to[joint]` (kept_ancestors): a level that drops a joint moves its
    weight to the joint above it, as Unreal does when a LOD removes bones. Weight on a joint with nothing kept above it
    is dropped. Sums per row and joint, sorted by row then joint (core.bind.merge); `limit` normalizes them after."""
    rows, joints, weights = (np.asarray(rows, np.int64), np.asarray(joints, np.int64),
                             np.asarray(weights, np.float64))
    moved = np.asarray(to, np.int64)[joints]
    ok = moved >= 0
    return B.merge(rows[ok], moved[ok], weights[ok], joint_count)


def protected_vertices(vertex_count: int, edges, loop_vertex, loop_edge, loop_face, face_material=None,
                       loop_uvs=(), seams=None) -> np.ndarray:
    """(V,) the vertices a reduction must keep where they are: on an open border (an edge of one face), on a UV seam
    of any UV map (a vertex whose corners take more than one place in it), on a marked seam, or between two
    materials.

    edges (E, 2); loop_vertex, loop_edge, loop_face (L,): each face corner's vertex, edge and face; face_material
    (F,) or None; loop_uvs: (L, 2) per UV map; seams (E,) bool or None."""
    edges = np.asarray(edges, np.int64).reshape(-1, 2)
    loop_vertex, loop_edge = np.asarray(loop_vertex, np.int64), np.asarray(loop_edge, np.int64)
    out = np.zeros(vertex_count, bool)
    uses = np.bincount(loop_edge, minlength=len(edges))
    out[edges[uses == 1].ravel()] = True
    if seams is not None:
        out[edges[np.asarray(seams, bool)].ravel()] = True
    for uv in loop_uvs:
        uv = np.round(np.asarray(uv, np.float64).reshape(-1, 2), 6) + 0.0
        pairs = np.unique(np.column_stack([loop_vertex.astype(np.float64), uv]), axis=0)
        out[np.flatnonzero(np.bincount(pairs[:, 0].astype(np.int64), minlength=vertex_count) > 1)] = True
    if face_material is not None:
        mat = np.asarray(face_material, np.int64)[np.asarray(loop_face, np.int64)]
        pairs = np.unique(np.column_stack([loop_vertex, mat]), axis=0)
        out[np.flatnonzero(np.bincount(pairs[:, 0], minlength=vertex_count) > 1)] = True
    return out


def fan(faces) -> np.ndarray:
    """(T, 3) triangles of polygons given as lists of vertex indices, each split as a fan from its first corner."""
    tris = [(f[0], f[k], f[k + 1]) for f in faces for k in range(1, len(f) - 1)]
    return np.asarray(tris, np.int64).reshape(-1, 3)

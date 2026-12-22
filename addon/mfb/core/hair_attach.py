"""Attach Hair maths: where each hair strand grows from on a character's skin, and which skin it grows from.

A hair Curves object holds its strands as runs of points; the first point of each run is the strand's root. Attach
Hair finds the nearest point on the skin (head or body mesh at rest) to each root, and stores that point's UV
coordinate on the strand (`surface_uv_coordinate`), as Blender's hair tools do. Blender's Deform Curves on Surface
then finds the triangle again by that UV and moves the strand with it. No bpy here, so it runs in plain Python for
tests.
"""
from __future__ import annotations

import numpy as np

from .bind import barycentric

HEAD, BODY = "HEAD", "BODY"
# A root this far from the skin at rest, as a share of the skin mesh's size (its bounding box diagonal), is "off the
# skin": a head about 35 cm across gives about 3.5 mm.
OFF_SKIN = 0.01


def root_indices(sizes) -> np.ndarray:
    """The index of each strand's first point (its root), from the number of points in each strand."""
    sizes = np.asarray(sizes, np.int64)
    starts = np.zeros(len(sizes), np.int64)
    if len(sizes) > 1:
        starts[1:] = np.cumsum(sizes)[:-1]
    return starts


def transform(matrix, points) -> np.ndarray:
    """(N, 3) `points` moved by the 4x4 `matrix` (rotation, scale, then translation)."""
    m = np.asarray(matrix, np.float64)
    return np.asarray(points, np.float64).reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def root_uvs(points, corners, corner_uvs) -> np.ndarray:
    """(N, 2) the UV coordinate of each of `points`, lying on a triangle of a mesh: the triangle's corner UVs blended
    by the point's barycentric weights. corners: (N, 3, 3) the triangle's corner positions; corner_uvs: (N, 3, 2)
    the UVs of those corners (per face corner, so a UV seam picks the side the triangle is on)."""
    corners = np.asarray(corners, np.float64)
    bary = barycentric(np.asarray(points, np.float64), corners[:, 0], corners[:, 1], corners[:, 2])
    return np.einsum("nk,nkj->nj", bary, np.asarray(corner_uvs, np.float64))


def pick_surface(head_distance, body_distance) -> str:
    """HEAD or BODY: the skin most of a hair's roots are nearest. `body_distance` None: the character has no body
    mesh, so the head; `head_distance` None: no head, so the body. A tie goes to the head (hair on the neck seam
    grows from one surface only: brows, beards and scalps are head hair)."""
    if body_distance is None:
        return HEAD
    if head_distance is None:
        return BODY
    head_distance, body_distance = np.asarray(head_distance), np.asarray(body_distance)
    on_head = int(np.count_nonzero(head_distance <= body_distance))
    return HEAD if 2 * on_head >= len(head_distance) else BODY


def size_of(points) -> float:
    """The diagonal of the bounding box of `points` (0 for none)."""
    points = np.asarray(points, np.float64).reshape(-1, 3)
    return float(np.linalg.norm(points.max(axis=0) - points.min(axis=0))) if len(points) else 0.0


def off_skin(distances, size: float, share: float = OFF_SKIN) -> tuple[float, float]:
    """(the share of roots off the skin, the median distance of the roots from it), for the roots' `distances` from
    a skin mesh of bounding size `size`. Roots farther than `share` x `size` are off the skin."""
    d = np.asarray(distances, np.float64)
    if not len(d):
        return 0.0, 0.0
    return float(np.count_nonzero(d > share * size)) / len(d), float(np.median(d))


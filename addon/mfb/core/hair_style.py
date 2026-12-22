"""Hairstyle Library maths and file: a groom kept by where its strands grow on the MetaHuman head's UV layout, so it
can go on any MetaHuman head. No bpy: the nearest-point queries and the Curves objects are in groom/styles.py.

Every MetaHuman head mesh (head_lod0_mesh) has the same triangles and the same UVs, and its UVs don't overlap (checked
on the UE 5.7 archetype face and the MetaHuman for Maya MH.6 template: the same faces and UVs, shapes up to 14 cm
apart). So a point of the skin is named by its UV, whatever the head's shape. Unreal's groom binding moves a groom
from the mesh it was made on to another the same way, by UV (GroomBindingBuilder.cpp, Transfer).

A style keeps, for each strand:
- its root's UV (`root_uv`): where on the skin it grows;
- its points in the skin's frame at the root (`frames`): x along the UV map's u direction, z out of the skin (the
  normal), y = z cross x; in metres, stored as whole micrometres, each point less the one before it (`pack`);
- each point's height above the skin (`heights`), its signed distance from the nearest point of the skin, for points
  within REACH of it, in whole micrometres; further points have none (infinity, stored as FAR).

On a head (`place`), each strand is put at its UV's place, turned with that head's frame there and scaled from metres
to the head's units: on the head it was saved from it comes back where it was. Then (`fit`) the points that were
close to the skin get the same height above this head's skin, and the points further along a strand move as the last
one that fits did, blending smoothly between the two (`refit.looseness`): a fringe lying on the forehead stays on it,
the ends of long hair keep their shape. Then each segment gets its length back, from the root on (`keep_lengths`), and
last the points near the skin are set to their heights again, on their own (`settle`): a segment changes length a
little rather than a strand going under the skin.
"""
from __future__ import annotations

import io
import json
import os
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .refit import looseness

FORMAT = "mfb_hairstyle"
VERSION = 1
EXTENSION = ".mfbhair"
QUANTUM = 1e-6              # metres: points and heights are stored in whole micrometres
FAR = np.iinfo(np.int32).max    # a stored height: the point isn't near the skin
REACH = 0.05                # metres: heights above the skin are kept for points this close to it
FIT_WITHIN = 0.02           # metres: by default, points this close to the skin keep their height above it
THUMB_SIZE = 128            # pixels, square
DATA_TYPES = {              # Blender attribute types a style keeps, and how they are stored
    "FLOAT": (np.float32, 1), "INT": (np.int32, 1), "INT8": (np.int8, 1), "BOOLEAN": (np.bool_, 1),
    "FLOAT2": (np.float32, 2), "FLOAT_VECTOR": (np.float32, 3), "FLOAT_COLOR": (np.float32, 4),
    "BYTE_COLOR": (np.float32, 4), "INT32_2D": (np.int32, 2), "QUATERNION": (np.float32, 4),
}
DOMAINS = ("POINT", "CURVE")


class StyleError(Exception):
    """A style file that can't be read or written; the message says why."""


# What reading a damaged file can raise: a cut-short or changed zip, bad JSON, missing or wrong arrays
DAMAGED = (KeyError, TypeError, ValueError, EOFError, OSError, zipfile.BadZipFile, zlib.error, UnicodeDecodeError)


# --------------------------------------------------------------------------- strands


def root_indices(sizes) -> np.ndarray:
    """(S,) the index of each strand's first point (its root), from the number of points in each strand."""
    sizes = np.asarray(sizes, np.int64)
    starts = np.zeros(len(sizes), np.int64)
    if len(sizes) > 1:
        starts[1:] = np.cumsum(sizes)[:-1]
    return starts


def strand_of_points(sizes) -> np.ndarray:
    """(P,) the strand each point belongs to."""
    sizes = np.asarray(sizes, np.int64)
    return np.repeat(np.arange(len(sizes)), sizes)


def _by_step(sizes):
    """For k = 1, 2, ...: (the k-th points of the strands that have one, the points before them), all at once."""
    sizes = np.asarray(sizes, np.int64)
    starts = root_indices(sizes)
    for k in range(1, int(sizes.max(initial=0))):
        at = starts[sizes > k] + k
        yield at, at - 1


def segment_lengths(points, sizes) -> np.ndarray:
    """(P,) each point's distance from the point before it on its strand; 0 at the roots."""
    p = np.asarray(points, np.float64).reshape(-1, 3)
    out = np.zeros(len(p))
    for at, before in _by_step(sizes):
        out[at] = np.linalg.norm(p[at] - p[before], axis=1)
    return out


def keep_lengths(points, sizes, lengths) -> np.ndarray:
    """(P, 3) `points` with each segment set back to its length in `lengths` (`segment_lengths`), from the root on:
    each point stays in the direction it is from the point before it, now moved (follow the leader). A segment of
    length 0, or one whose direction is lost, takes the length along its old direction from the moved point."""
    p = np.array(points, np.float64).reshape(-1, 3)
    out = p.copy()
    lengths = np.asarray(lengths, np.float64)
    for at, before in _by_step(sizes):
        d = out[at] - out[before]
        n = np.linalg.norm(d, axis=1)
        old = p[at] - p[before]
        lost = n < 1e-12
        d[lost], n[lost] = old[lost], np.linalg.norm(old[lost], axis=1)
        n = np.where(n > 1e-12, n, 1.0)
        out[at] = out[before] + d * (lengths[at] / n)[:, None]
    return out


# --------------------------------------------------------------------------- the skin's frame


def _unit(v, fallback=None) -> np.ndarray:
    v = np.asarray(v, np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    out = v / np.where(n > 1e-20, n, 1.0)
    if fallback is not None:
        out = np.where(n > 1e-20, out, fallback)
    return out


def vertex_normals(verts, tris) -> np.ndarray:
    """(V, 3) unit normals of the mesh's vertices: the sum of the normals of their triangles, each by its area, with
    the triangles' corners counter-clockwise seen from outside. A vertex on no triangle gets +Z."""
    verts, tris = np.asarray(verts, np.float64), np.asarray(tris, np.int64).reshape(-1, 3)
    a, b, c = (verts[tris[:, k]] for k in range(3))
    face = np.cross(b - a, c - a)                     # length: twice the area
    out = np.zeros_like(verts)
    for k in range(3):
        np.add.at(out, tris[:, k], face)
    return _unit(out, np.array([0.0, 0.0, 1.0]))


def vertex_tangents(verts, tris, corner_uvs) -> np.ndarray:
    """(V, 3) the direction in which each vertex's UV u grows across the skin (dP/du), the mean of its triangles'
    by their area; not yet square to the normal (`frames` does that). corner_uvs: (T, 3, 2) the UVs of each triangle's
    corners. A triangle without UV area adds nothing; a vertex with none gets (0, 0, 0)."""
    verts, tris = np.asarray(verts, np.float64), np.asarray(tris, np.int64).reshape(-1, 3)
    uv = np.asarray(corner_uvs, np.float64).reshape(-1, 3, 2)
    a, b, c = (verts[tris[:, k]] for k in range(3))
    e1, e2 = b - a, c - a
    du1, dv1 = uv[:, 1, 0] - uv[:, 0, 0], uv[:, 1, 1] - uv[:, 0, 1]
    du2, dv2 = uv[:, 2, 0] - uv[:, 0, 0], uv[:, 2, 1] - uv[:, 0, 1]
    det = du1 * dv2 - du2 * dv1
    ok = np.abs(det) > 1e-14
    dpdu = (e1 * dv2[:, None] - e2 * dv1[:, None]) / np.where(ok, det, 1.0)[:, None]
    area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    t = _unit(dpdu) * (area * ok)[:, None]
    out = np.zeros_like(verts)
    for k in range(3):
        np.add.at(out, tris[:, k], t)
    return _unit(out, np.zeros(3))


def frames(tri_index, bary, tris, normals, tangents) -> np.ndarray:
    """(N, 3, 3) the skin's frame at N points of it, each given by its triangle `tri_index` (N,) and barycentric
    weights `bary` (N, 3): columns x (the UV's u direction, square to the normal), y = z cross x, z (the normal), from
    the vertices' `normals` and `tangents` (V, 3) blended by the weights, so the frame turns smoothly across the
    triangles. Where the u direction is lost, x is any direction square to the normal."""
    corners = np.asarray(tris, np.int64)[np.asarray(tri_index, np.int64)]
    w = np.asarray(bary, np.float64)[:, :, None]
    z = _unit((np.asarray(normals, np.float64)[corners] * w).sum(axis=1), np.array([0.0, 0.0, 1.0]))
    t = (np.asarray(tangents, np.float64)[corners] * w).sum(axis=1)
    t = t - (t * z).sum(axis=1, keepdims=True) * z
    other = np.where(np.abs(z[:, :1]) < 0.9, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    x = _unit(t, _unit(np.cross(z, other)))          # the fallback where t is (0, 0, 0)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=2)


def at_bary(values, tri_index, bary, tris) -> np.ndarray:
    """(N, D) per-vertex `values` (V, D) blended at N points of the mesh (their triangles and barycentric weights)."""
    corners = np.asarray(tris, np.int64)[np.asarray(tri_index, np.int64)]
    return (np.asarray(values, np.float64)[corners] * np.asarray(bary, np.float64)[:, :, None]).sum(axis=1)


def uv_at(tri_index, bary, corner_uvs) -> np.ndarray:
    """(N, 2) the UV of N points of the mesh: their triangle's corner UVs `corner_uvs` (T, 3, 2) by their weights."""
    uv = np.asarray(corner_uvs, np.float64)[np.asarray(tri_index, np.int64)]
    return (uv * np.asarray(bary, np.float64)[:, :, None]).sum(axis=1)


def barycentric_2d(p, a, b, c) -> np.ndarray:
    """(N, 3) barycentric weights of the 2D points `p` (N, 2) in the triangles (a, b, c) (N, 2 each), clipped to the
    triangle and summing to 1 (a point found by the nearest UV triangle lies on it, up to rounding). A triangle
    without area gives equal weights."""
    p, a, b, c = (np.asarray(x, np.float64).reshape(-1, 2) for x in (p, a, b, c))
    v0, v1, v2 = b - a, c - a, p - a
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    ok = np.abs(den) > 1e-20
    safe = np.where(ok, den, 1.0)
    v = np.where(ok, (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / safe, 1.0 / 3.0)
    w = np.where(ok, (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / safe, 1.0 / 3.0)
    out = np.clip(np.stack([1.0 - v - w, v, w], axis=1), 0.0, 1.0)
    return out / out.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------- strands in the skin's frame


def encode(points, sizes, foot, frame, metres_per_unit: float) -> np.ndarray:
    """(P, 3) the strands' points in metres, in the frame (S, 3, 3) of their root's place `foot` (S, 3) on the skin."""
    p = np.asarray(points, np.float64).reshape(-1, 3)
    s = strand_of_points(sizes)
    rel = p - np.asarray(foot, np.float64)[s]
    return np.einsum("nji,nj->ni", np.asarray(frame, np.float64)[s], rel) * metres_per_unit


def place(local, sizes, foot, frame, units_per_metre: float) -> np.ndarray:
    """(P, 3) the strands' points on a head: `local` (P, 3, metres, from `encode`) turned by the frame (S, 3, 3) at
    their root's place `foot` (S, 3) on this head, in its units."""
    s = strand_of_points(sizes)
    turned = np.einsum("nij,nj->ni", np.asarray(frame, np.float64)[s], np.asarray(local, np.float64) * units_per_metre)
    return np.asarray(foot, np.float64)[s] + turned


def outward(points, nearest, normal) -> np.ndarray:
    """(P, 3) the unit direction from each point's nearest skin point `nearest` (P, 3) away from the skin: towards the
    point when it is above the skin, away from it below; the face normal `normal` (P, 3) where the point is on the
    skin. Unlike the normal of the face found nearest, it doesn't depend on which face holds a nearest point that lies
    on an edge."""
    p, q, n = (np.asarray(x, np.float64).reshape(-1, 3) for x in (points, nearest, normal))
    d = p - q
    size = np.linalg.norm(d, axis=1, keepdims=True)
    side = np.where((d * n).sum(axis=1, keepdims=True) < 0.0, -1.0, 1.0)
    return np.where(size > 1e-12, side * d / np.where(size > 1e-12, size, 1.0), n)


def heights(points, nearest, normal) -> np.ndarray:
    """(P,) each point's signed distance to the skin, from its nearest skin point `nearest` (P, 3) and the normal
    `normal` (P, 3) of the face there: below 0 under the skin."""
    p, q = np.asarray(points, np.float64).reshape(-1, 3), np.asarray(nearest, np.float64).reshape(-1, 3)
    return (np.linalg.norm(p - q, axis=1) * np.where(((p - q) * np.asarray(normal, np.float64)).sum(axis=1) < 0.0,
                                                    -1.0, 1.0))


def fit(points, sizes, height, nearest, normal, within: float) -> np.ndarray:
    """(P, 3) the strands `points` (P, 3) fitted to a head's skin. `height` (P,): each point's height above the skin
    of the head the style was saved from, in this head's units, infinite for points that weren't near it; `nearest`
    and `normal` (P, 3): each point's nearest point on this head's skin and the face normal there (read only where
    the point is within `within` of the skin by `height`). A point at height h is moved away from the skin
    (`outward`) to h above it, by 1 - looseness(h, within): fully on the skin, not at all from `within` on. A point's
    move is that share of its own and the rest of the move of the point before it, so a strand's end follows its last
    fitted point. Then the segments get their old lengths back. `within` 0: the points unchanged."""
    p = np.asarray(points, np.float64).reshape(-1, 3)
    h = np.asarray(height, np.float64)
    if within <= 0.0 or not len(p):
        return p.copy()
    finite = np.isfinite(h)
    w = np.where(finite, 1.0 - looseness(np.where(finite, h, 0.0), within), 0.0)
    near = w > 0.0
    move = np.zeros_like(p)
    if near.any():
        q, n = np.asarray(nearest, np.float64)[near], np.asarray(normal, np.float64)[near]
        move[near] = (h[near] - heights(p[near], q, n))[:, None] * outward(p[near], q, n)
    move *= w[:, None]
    for at, before in _by_step(sizes):
        move[at] += (1.0 - w[at])[:, None] * move[before]
    return keep_lengths(p + move, sizes, segment_lengths(p, sizes))


def settle(points, height, nearest, normal, within: float) -> np.ndarray:
    """(P, 3) `points` after `fit`, each point near the skin moved once more to its height above it, by the same share
    as in `fit`, on its own: no move passes down the strand and the lengths aren't kept again. `fit` keeps the
    segments' lengths last, which can pull a point lying on a skin that curves more back under its height; this puts
    it back, changing the lengths of its two segments a little. Arguments as for `fit`, `nearest` and `normal` read
    where the points are now."""
    p = np.array(points, np.float64).reshape(-1, 3)
    h = np.asarray(height, np.float64)
    if within <= 0.0 or not len(p):
        return p
    finite = np.isfinite(h)
    w = np.where(finite, 1.0 - looseness(np.where(finite, h, 0.0), within), 0.0)
    near = w > 0.0
    if near.any():
        q, n = np.asarray(nearest, np.float64)[near], np.asarray(normal, np.float64)[near]
        p[near] += (w[near] * (h[near] - heights(p[near], q, n)))[:, None] * outward(p[near], q, n)
    return p


# --------------------------------------------------------------------------- storage


def pack(local, sizes) -> np.ndarray:
    """(P, 3) int32: the points (metres) in whole micrometres, each point less the one before it on its strand (the
    root as it is). Small numbers that compress well; `unpack` gives the micrometres back exactly."""
    q = np.rint(np.asarray(local, np.float64).reshape(-1, 3) / QUANTUM)
    if len(q) and np.abs(q).max() > 2 ** 30:
        raise StyleError("A strand point is more than a kilometre from its root: the hair is too far from the head")
    q = q.astype(np.int64)
    d = q.copy()
    for at, before in _by_step(sizes):
        d[at] = q[at] - q[before]
    return d.astype(np.int32)


def unpack(packed, sizes) -> np.ndarray:
    """(P, 3) float64 metres from `pack`'s numbers."""
    d = np.asarray(packed, np.int64).reshape(-1, 3)
    if not len(d):
        return np.zeros((0, 3))
    c = np.cumsum(d, axis=0)
    starts = root_indices(sizes)
    base = c[starts] - d[starts]
    return (c - np.repeat(base, np.asarray(sizes, np.int64), axis=0)) * QUANTUM


def pack_heights(height) -> np.ndarray:
    """(P,) int32: heights (metres) in whole micrometres; FAR for a point not near the skin (infinite or beyond
    REACH)."""
    h = np.asarray(height, np.float64)
    near = np.isfinite(h) & (np.abs(h) <= REACH)
    return np.where(near, np.rint(np.where(near, h, 0.0) / QUANTUM), FAR).astype(np.int32)


def unpack_heights(packed) -> np.ndarray:
    """(P,) float64 metres from `pack_heights`, infinite where FAR."""
    q = np.asarray(packed, np.int64)
    return np.where(q == FAR, np.inf, q * QUANTUM)


def file_name(name: str) -> str:
    """A style's file name from its name: letters, digits, spaces, - and _ kept, the rest made _."""
    clean = "".join(ch if ch.isalnum() or ch in " -_" else "_" for ch in name).strip(" .")
    return (clean or "Style") + EXTENSION


@dataclass
class Attribute:
    name: str
    domain: str                 # POINT or CURVE
    data_type: str              # Blender's attribute type (DATA_TYPES)
    values: np.ndarray          # (P or S,) or (P or S, width)


@dataclass
class Part:
    """One hair object of a style."""
    name: str
    sizes: np.ndarray           # (S,) points per strand
    root_uv: np.ndarray         # (S, 2)
    local: np.ndarray           # (P, 3) metres, in the frame at the root
    height: np.ndarray          # (P,) metres above the skin; inf: not near it
    attributes: list[Attribute] = field(default_factory=list)
    materials: list[str] = field(default_factory=list)

    @property
    def strands(self) -> int:
        return int(len(self.sizes))

    @property
    def points(self) -> int:
        return int(np.asarray(self.sizes, np.int64).sum())


@dataclass
class Style:
    name: str
    parts: list[Part]
    thumbnail: np.ndarray | None = None     # (THUMB_SIZE, THUMB_SIZE, 4) uint8 RGBA, bottom row first
    info: dict = field(default_factory=dict)  # where it was made: tool, Blender, date, head
    path: str = ""

    @property
    def strands(self) -> int:
        return sum(p.strands for p in self.parts)


def _meta_of(style: Style) -> tuple[dict, dict]:
    arrays, parts = {}, []
    for i, part in enumerate(style.parts):
        sizes = np.asarray(part.sizes, np.int64)
        if len(sizes) == 0 or sizes.min() < 1:
            raise StyleError(f"{part.name}: a style part needs strands of at least one point")
        n_pts = int(sizes.sum())
        if np.asarray(part.local).shape != (n_pts, 3) or np.asarray(part.height).shape != (n_pts,) \
                or np.asarray(part.root_uv).shape != (len(sizes), 2):
            raise StyleError(f"{part.name}: the strand arrays don't match its {len(sizes)} strands")
        arrays[f"p{i}_sizes"] = sizes.astype(np.int32)
        arrays[f"p{i}_root_uv"] = np.asarray(part.root_uv, np.float32)
        arrays[f"p{i}_points"] = pack(part.local, sizes)
        arrays[f"p{i}_height"] = pack_heights(part.height)
        attrs = []
        for j, a in enumerate(part.attributes):
            dtype, width = DATA_TYPES[a.data_type]
            count = n_pts if a.domain == "POINT" else len(sizes)
            values = np.asarray(a.values, dtype).reshape(count, width) if width > 1 else \
                np.asarray(a.values, dtype).reshape(count)
            arrays[f"p{i}_a{j}"] = values
            attrs.append({"name": a.name, "domain": a.domain, "type": a.data_type, "key": f"p{i}_a{j}"})
        parts.append({"name": part.name, "strands": len(sizes), "points": n_pts, "materials": list(part.materials),
                      "attributes": attrs})
    meta = {"format": FORMAT, "version": VERSION, "name": style.name, "info": style.info, "parts": parts,
            "strands": style.strands, "thumbnail": style.thumbnail is not None}
    return meta, arrays


def write_style(path, style: Style) -> int:
    """Write `style` to `path` (a compressed numpy .npz with its own extension: the strands as arrays, the settings as
    JSON). Written to a temporary file first, so a failed write leaves any old file as it was. Returns its size."""
    meta, arrays = _meta_of(style)
    arrays["meta"] = np.frombuffer(json.dumps(meta).encode("utf-8"), np.uint8)
    if style.thumbnail is not None:
        arrays["thumbnail"] = np.asarray(style.thumbnail, np.uint8)
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(tmp, path)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise StyleError(f"Couldn't write {path.name}: {exc.strerror or exc}") from exc
    return path.stat().st_size


def _open(path):
    try:
        data = np.load(io.BytesIO(Path(path).read_bytes()), allow_pickle=False)
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
        raise StyleError(f"{Path(path).name} is not a hairstyle file, or it is damaged") from exc
    if "meta" not in data.files:
        raise StyleError(f"{Path(path).name} is not a hairstyle file")
    try:
        meta = json.loads(bytes(data["meta"]).decode("utf-8"))
    except DAMAGED as exc:
        raise StyleError(f"{Path(path).name}: its settings can't be read") from exc
    if not isinstance(meta, dict) or meta.get("format") != FORMAT:
        raise StyleError(f"{Path(path).name} is not a hairstyle file")
    if int(meta.get("version", 0)) > VERSION:
        raise StyleError(f"{Path(path).name} was saved by a newer MetaHuman for Blender: update the add-on to use it")
    return data, meta


def read_summary(path) -> tuple[dict, np.ndarray | None]:
    """(its settings, its thumbnail or None): what the gallery shows, without reading the strands."""
    data, meta = _open(path)
    thumb = None
    if "thumbnail" in data.files:
        try:
            t = data["thumbnail"]
        except DAMAGED:
            t = None
        thumb = t if t is not None and t.dtype == np.uint8 and t.ndim == 3 and t.shape[2] == 4 else None
    return meta, thumb


def read_style(path) -> Style:
    """The style in the file at `path`. Raises StyleError, saying why, for a file that isn't one or is damaged."""
    data, meta = _open(path)
    name = Path(path).name
    parts = []
    try:
        for i, pm in enumerate(meta["parts"]):
            sizes = data[f"p{i}_sizes"].astype(np.int64)
            n_pts = int(sizes.sum())
            if len(sizes) == 0 or sizes.min() < 1:
                raise StyleError(f"{name}: a part has no strands")
            root_uv = data[f"p{i}_root_uv"].astype(np.float64)
            packed = data[f"p{i}_points"]
            height = unpack_heights(data[f"p{i}_height"])
            if root_uv.shape != (len(sizes), 2) or packed.shape != (n_pts, 3) or height.shape != (n_pts,):
                raise StyleError(f"{name} is damaged: its strand arrays don't match")
            attrs = []
            for am in pm.get("attributes", []):
                if am.get("type") not in DATA_TYPES or am.get("domain") not in DOMAINS:
                    continue                                       # a type this version doesn't know: left out
                values = data[am["key"]]
                if len(values) != (n_pts if am["domain"] == "POINT" else len(sizes)):
                    raise StyleError(f"{name} is damaged: attribute {am['name']} doesn't match the strands")
                attrs.append(Attribute(str(am["name"]), am["domain"], am["type"], values))
            parts.append(Part(str(pm.get("name", f"Hair {i + 1}")), sizes, root_uv, unpack(packed, sizes), height,
                              attrs, [str(m) for m in pm.get("materials", [])]))
    except DAMAGED as exc:
        raise StyleError(f"{name} is damaged: {exc}") from exc
    if not parts:
        raise StyleError(f"{name} holds no hair")
    try:
        thumb = data["thumbnail"] if "thumbnail" in data.files else None
    except DAMAGED:
        thumb = None
    return Style(str(meta.get("name", Path(path).stem)), parts, thumb, dict(meta.get("info", {})), str(path))

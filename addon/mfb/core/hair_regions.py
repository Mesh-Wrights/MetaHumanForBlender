"""Grow Hair maths: ready-made hair regions on the MetaHuman head's UV layout, and strands grown from them. No bpy:
the Blender side is groom/grow.py.

Every MetaHuman head shares one UV layout (the face in the middle, the scalp above and round the sides, the back of
the head at u = 0 and 1, the top of the head along the top edge), and UVs don't change when the head is reshaped. So
a region drawn once in UV space (data/hair_regions.json) lands on the same skin of every character: its brows, its
beard line, its hairline.

A region is a set of include and exclude polygons in UV space with a soft edge, plus "comb" arrows that say which way
the hair grows along the skin. Its weight per vertex (0 to 1) is what Grow Hair writes into a vertex group the user
can paint. Roots are scattered over the head's triangles by area times the weight, so the density per cm² holds on
any head size; each strand leaves the skin at a lift angle along the combed direction and lies down toward its tip.
Only the head's skin grows hair: its largest UV island, not the small islands of the mouth's and eyes' inner parts.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data" / "hair_regions.json"
FORMAT = "mfb_hair_regions"
MAX_STRANDS = 2_000_000         # beyond this Grow Hair refuses: lower the density
MAX_POINTS = 20_000_000


@dataclass
class Region:
    name: str
    label: str
    group_id: int
    group_name: str
    mirror: bool
    feather: float
    include: list[np.ndarray]
    exclude: list[np.ndarray]
    comb: np.ndarray            # (K, 4): u, v, du, dv


@dataclass
class Style:
    name: str
    label: str
    region: str
    description: str = ""
    density: float = 100.0      # strands per cm² where the region's weight is 1
    length_mm: float = 10.0     # average strand length
    length_random: float = 0.25     # lengths vary by up to this share either way
    width_mm: float = 0.08      # strand width at the root
    tip_width: float = 0.5      # width at the tip, as a share of the root's
    lift_deg: float = 25.0      # angle between the skin and the strand where it leaves the skin
    lie: float = 0.6            # how far the strand lies down toward its tip (0: straight, 1: flat at the tip)
    spread_deg: float = 12.0    # random turn of each strand about the skin's normal
    points: int = 6             # points per strand
    viewport_share: float = 1.0     # share of strands shown in the viewport (all are exported)


@dataclass
class Regions:
    regions: dict[str, Region]
    styles: dict[str, Style]


@dataclass
class Grown:
    sizes: np.ndarray           # (N,) points per strand
    positions: np.ndarray       # (N * points, 3), the surface's space
    radius: np.ndarray          # (N * points,), the surface's units
    root_uv: np.ndarray         # (N, 2)
    triangles: np.ndarray       # (N,) the surface triangle each root lies on
    area_cm2: float = 0.0       # the region's area, weighted


def _polys(raw) -> list[np.ndarray]:
    out = []
    for p in raw or []:
        a = np.asarray(p, np.float64)
        if a.ndim != 2 or a.shape[1] != 2 or len(a) < 3:
            raise ValueError("a region polygon needs three or more (u, v) points")
        out.append(a)
    return out


def load(path: str | Path | None = None) -> Regions:
    """The regions and styles of a hair regions file (the add-on's own by default)."""
    data = json.loads(Path(path or DATA).read_text(encoding="utf-8"))
    if data.get("format") != FORMAT:
        raise ValueError(f"{Path(path or DATA).name} is not a hair regions file")
    regions = {}
    for name, r in data["regions"].items():
        comb = np.asarray(r.get("comb") or [[0.5, 0.5, 0.0, -1.0]], np.float64).reshape(-1, 4)
        regions[name] = Region(name, r.get("label", name), int(r.get("group_id", 0)), r.get("group_name", ""),
                               bool(r.get("mirror", True)), float(r.get("feather", 0.01)), _polys(r.get("include")),
                               _polys(r.get("exclude")), comb)
    styles = {}
    for name, s in data["styles"].items():
        if s["region"] not in regions:
            raise ValueError(f"style {name} names an unknown region {s['region']}")
        styles[name] = Style(name=name, **s)
    return Regions(regions, styles)


# --------------------------------------------------------------------------- weights in UV space

def fold(uv, mirror: bool) -> tuple[np.ndarray, np.ndarray]:
    """(UVs folded onto the left half u >= 0.5, the sign that turns a folded du back): a mirrored region is drawn on
    the left half only."""
    uv = np.asarray(uv, np.float64).reshape(-1, 2)
    if not mirror:
        return uv.copy(), np.ones(len(uv))
    out = uv.copy()
    right = uv[:, 0] < 0.5
    out[right, 0] = 1.0 - uv[right, 0]
    return out, np.where(right, -1.0, 1.0)


def inside(points, poly) -> np.ndarray:
    """Whether each (u, v) point lies inside the polygon (even-odd rule)."""
    p = np.asarray(points, np.float64).reshape(-1, 2)
    a = np.asarray(poly, np.float64)
    b = np.roll(a, -1, axis=0)
    x, y = p[:, :1], p[:, 1:]
    crosses = (a[None, :, 1] > y) != (b[None, :, 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xi = a[None, :, 0] + (y - a[None, :, 1]) * (b[None, :, 0] - a[None, :, 0]) / (b[None, :, 1] - a[None, :, 1])
    return (np.count_nonzero(crosses & (x < xi), axis=1) % 2) == 1


def signed_distance(points, poly) -> np.ndarray:
    """Distance from each point to the polygon's outline: positive inside, negative outside."""
    p = np.asarray(points, np.float64).reshape(-1, 2)
    a = np.asarray(poly, np.float64)
    e = np.roll(a, -1, axis=0) - a
    ee = np.maximum((e * e).sum(1), 1e-30)
    d = p[:, None, :] - a[None, :, :]
    t = np.clip((d * e[None]).sum(2) / ee[None], 0.0, 1.0)
    dist = np.sqrt(((d - t[..., None] * e[None]) ** 2).sum(2)).min(1)
    return np.where(inside(p, a), dist, -dist)


def _soft(sd, feather: float) -> np.ndarray:
    """0 outside, 1 inside, a smooth step of width `feather` centred on the outline."""
    if feather <= 0:
        return (sd >= 0).astype(np.float64)
    x = np.clip(sd / feather + 0.5, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def uv_weights(region: Region, uv) -> np.ndarray:
    """The region's weight (0 to 1) at each UV."""
    f, _ = fold(uv, region.mirror)
    w = np.zeros(len(f))
    for poly in region.include:
        w = np.maximum(w, _soft(signed_distance(f, poly), region.feather))
    for poly in region.exclude:
        w *= 1.0 - _soft(signed_distance(f, poly), region.feather)
    return w


def vertex_weights(region: Region, n_vertices: int, corner_vertex, corner_uv, corner_ok=None) -> np.ndarray:
    """A weight per vertex: the largest of its face corners' weights (a vertex on a UV seam has several UVs).
    corner_ok: leave out the corners where this is False (faces off the skin)."""
    cv = np.asarray(corner_vertex, np.int64)
    w = uv_weights(region, corner_uv)
    if corner_ok is not None:
        w = np.where(np.asarray(corner_ok, bool), w, 0.0)
    out = np.zeros(n_vertices)
    np.maximum.at(out, cv, w)
    return out


def comb(region: Region, uv) -> np.ndarray:
    """The direction the hair grows at each UV, as a unit (du, dv): the region's comb arrows blended by inverse
    squared distance (in folded UV space), turned back for the right half."""
    f, sign = fold(uv, region.mirror)
    c = region.comb
    dirs = c[:, 2:] / np.maximum(np.linalg.norm(c[:, 2:], axis=1, keepdims=True), 1e-12)
    d2 = ((f[:, None, :] - c[None, :, :2]) ** 2).sum(2)
    w = 1.0 / (d2 + 0.02 ** 2)
    out = (w[..., None] * dirs[None]).sum(1)
    out[:, 0] *= sign
    n = np.linalg.norm(out, axis=1, keepdims=True)
    return np.where(n > 1e-12, out / np.maximum(n, 1e-12), np.array([0.0, -1.0]))


# --------------------------------------------------------------------------- the head's skin

def skin_faces(face_sizes, corner_vertex, corner_uv) -> np.ndarray:
    """True for each face on the largest UV island (by face count): the head's skin. Faces are joined where they
    share a corner: the same vertex with the same UV."""
    sizes = np.asarray(face_sizes, np.int64)
    if not len(sizes):
        return np.zeros(0, bool)
    q = np.round(np.asarray(corner_uv, np.float64) * 1e5).astype(np.int64)
    keys = np.stack([np.asarray(corner_vertex, np.int64), q[:, 0], q[:, 1]], 1)
    _, key = np.unique(keys, axis=0, return_inverse=True)
    key = key.ravel()
    parent = list(range(int(key.max()) + 1))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    for s, n in zip(starts.tolist(), sizes.tolist()):
        r0 = root(int(key[s]))
        for k in key[s + 1:s + n].tolist():
            rk = root(k)
            if rk != r0:
                parent[rk] = r0
    face_root = np.array([root(int(key[s])) for s in starts.tolist()])
    labels, counts = np.unique(face_root, return_counts=True)
    return face_root == labels[np.argmax(counts)]


def vertex_normals(positions, triangles) -> np.ndarray:
    """Area-weighted vertex normals of a triangle mesh."""
    p = np.asarray(positions, np.float64)
    t = np.asarray(triangles, np.int64)
    fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    n = np.zeros_like(p)
    for k in range(3):
        np.add.at(n, t[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)


def uv_frames(tri_positions, tri_uvs) -> tuple[np.ndarray, np.ndarray]:
    """(dP/du, dP/dv) per triangle: the 3D vectors along which u and v grow across it."""
    p = np.asarray(tri_positions, np.float64)
    t = np.asarray(tri_uvs, np.float64)
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    d1, d2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    det = np.where(np.abs(det) < 1e-14, 1e-14, det)[:, None]
    dpdu = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / det
    dpdv = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / det
    return dpdu, dpdv


# --------------------------------------------------------------------------- growing

def scatter(tri_positions, tri_weights, density_per_area: float, rng) -> tuple[np.ndarray, np.ndarray]:
    """Random roots over triangles: on average `density_per_area` per unit of area where the weight is 1, fewer
    where it is less (the weight interpolated over each triangle). Returns (triangle per root, barycentric
    coordinates (N, 3))."""
    p = np.asarray(tri_positions, np.float64)
    w = np.clip(np.asarray(tri_weights, np.float64), 0.0, 1.0)
    area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    wmax = w.max(1)
    mass = area * wmax
    total = float(mass.sum()) * density_per_area
    if total <= 0:
        return np.zeros(0, np.int64), np.zeros((0, 3))
    if total > MAX_STRANDS * 4:
        raise ValueError(f"About {int(total):,} candidate strands: lower the density")
    n = int(rng.poisson(total))
    tri = rng.choice(len(p), size=n, p=mass / mass.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    bary = np.stack([1 - s, s * (1 - r2), s * r2], 1)
    keep = rng.random(n) * wmax[tri] < (bary * w[tri]).sum(1)
    return tri[keep], bary[keep]


def weighted_area(tri_positions, tri_weights) -> float:
    """The area of the triangles times their mean corner weight."""
    p = np.asarray(tri_positions, np.float64)
    area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    return float((area * np.asarray(tri_weights, np.float64).mean(1)).sum())


def grow(style: Style, region: Region, positions, triangles, tri_uvs, vertex_weight, *, unit_mm: float,
         tri_ok=None, density: float | None = None, length_mm: float | None = None, width_mm: float | None = None,
         seed: int = 0) -> Grown:
    """Grow the strands of a style on a surface.

    positions (V, 3), triangles (T, 3) vertex indices, tri_uvs (T, 3, 2) the corners' UVs, vertex_weight (V,) the
    region's weight per vertex (as painted), tri_ok (T,) the triangles that may grow hair (the skin). unit_mm: the
    surface's units in one millimetre. density (per cm²), length_mm and width_mm override the style's."""
    density = style.density if density is None else density
    length_mm = style.length_mm if length_mm is None else length_mm
    width_mm = style.width_mm if width_mm is None else width_mm
    if density <= 0 or length_mm <= 0:
        raise ValueError("Density and length must be above 0")
    pts = max(int(style.points), 2)
    rng = np.random.default_rng(seed)
    p = np.asarray(positions, np.float64)
    t = np.asarray(triangles, np.int64)
    uvs = np.asarray(tri_uvs, np.float64)
    vw = np.clip(np.asarray(vertex_weight, np.float64), 0.0, 1.0)
    if tri_ok is not None:
        ok = np.asarray(tri_ok, bool)
        t, uvs = t[ok], uvs[ok]
        index = np.flatnonzero(ok)
    else:
        index = np.arange(len(t))
    tri_pos = p[t]
    tri_w = vw[t]
    per_area = density / (unit_mm * 10.0) ** 2           # strands per cm² -> per unit²
    area_cm2 = weighted_area(tri_pos, tri_w) / (unit_mm * 10.0) ** 2
    if density * area_cm2 > MAX_STRANDS:
        raise ValueError(f"About {int(density * area_cm2):,} strands is more than {MAX_STRANDS:,}: lower the density")
    which, bary = scatter(tri_pos, tri_w, per_area, rng)
    n = len(which)
    if n * pts > MAX_POINTS:
        raise ValueError(f"{n:,} strands of {pts} points is too many: lower the density")
    vn = vertex_normals(p, np.asarray(triangles, np.int64))
    root = np.einsum("nk,nkj->nj", bary, tri_pos[which])
    normal = np.einsum("nk,nkj->nj", bary, vn[t[which]])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    root_uv = np.einsum("nk,nkj->nj", bary, uvs[which])
    dpdu, dpdv = uv_frames(tri_pos, uvs)
    d2 = comb(region, root_uv)
    tangent = dpdu[which] * d2[:, :1] + dpdv[which] * d2[:, 1:]
    tangent -= normal * (tangent * normal).sum(1, keepdims=True)
    tn = np.linalg.norm(tangent, axis=1, keepdims=True)
    fallback = np.cross(normal, np.array([1.0, 0.0, 0.0]))
    tangent = np.where(tn > 1e-12, tangent / np.maximum(tn, 1e-30), fallback)
    # a random turn about the normal (Rodrigues; the tangent is perpendicular to it)
    a = np.radians(style.spread_deg) * rng.standard_normal(n)[:, None]
    tangent = tangent * np.cos(a) + np.cross(normal, tangent) * np.sin(a)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-30)

    length = length_mm * unit_mm * (1 + style.length_random * rng.uniform(-1, 1, n))
    lift = np.radians(style.lift_deg) * (1 + 0.2 * rng.uniform(-1, 1, n))
    s = np.linspace(0.0, 1.0, pts - 1)
    angle = lift[:, None] * (1 - style.lie * s[None, :])          # (n, pts-1): each segment's angle off the skin
    seg = (np.cos(angle)[..., None] * tangent[:, None, :] + np.sin(angle)[..., None] * normal[:, None, :])
    seg *= (length / (pts - 1))[:, None, None]
    shape = np.concatenate([np.zeros((n, 1, 3)), np.cumsum(seg, axis=1)], axis=1) + root[:, None, :]
    r0 = width_mm * 0.5 * unit_mm
    radius = r0 * (1 + (style.tip_width - 1) * np.linspace(0.0, 1.0, pts))
    return Grown(sizes=np.full(n, pts, np.int32), positions=shape.reshape(-1, 3), radius=np.tile(radius, n),
                 root_uv=root_uv, triangles=index[which], area_cm2=area_cm2)

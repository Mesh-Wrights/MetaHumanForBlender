"""Hair Cards from Strands: the maths, in plain Python (numpy, no bpy).

Hair strands are grouped into clumps (k-means on the strands' shapes, or an integer ID per strand the user gives),
one ribbon card follows each clump's centre line, and every card gets a tile of one texture atlas into which the
clump's own strands are drawn (rasterised here, not rendered: the same strands give the same pixels every time).

What Unreal expects, from UE 5.7's HairStrands plugin source (HairCardsBuilder.cpp, GroomAssetCards.cpp,
HairCardsAttributeCommon.ush, HairStrandsTexturesGeneration.usf) and the FBX importer (FbxMesh.cpp):
  - A card is a set of triangles connected to each other; cards share no vertex. Unreal finds them by adjacency.
  - The card's UVs (UV channel 0) run along its length in one direction: Unreal groups a card's vertices by equal
    texture coordinate (within 1/1024) along the direction with more distinct values, and the lowest coordinate is
    the root. The FBX importer flips V (v' = 1 - v), so here the root is at the TOP of its tile (highest Blender v)
    and the tip at the bottom; u runs across the card. Rows of a card must lie at least 1/1024 apart in UV space.
  - Texture layout "Card Default" (EHairTextureLayout::Layout0), six slots in this order:
      0 Depth       R8    depth offset; the card's plane is 0.5, nearer the viewer (the normal side) is lower,
                          1 where there is no hair
      1 Coverage    R8    how much of the texel the strands cover (the opacity)
      2 Tangent     RGB8  the strand direction in the card's tangent frame, encoded (t + 1) / 2:
                          R along +U (across the card), G along +V' (root to tip), B along the normal.
                          Unreal's default without this texture is (0, 1, 0): along the card, as here
      3 Attributes  RGBA8 R, G root UV, B CoordU (0 at the root of the strand, 1 at its tip), A seed (per strand)
      4 Material    RGBA8 colour (sRGB) and roughness; Unreal's Card Default layout doesn't read it, a material can
      5 Auxiliary   RGBA8 user data (not written)
Arrays here have row 0 at the bottom of the image (v = 0), as Blender's image pixels; png_bytes() writes them top
row first, as PNG files are.
"""
from __future__ import annotations

import json
import math
import struct
import warnings
import zlib
from dataclasses import dataclass, field

import numpy as np

SLOTS = ("Depth", "Coverage", "Tangent", "Attributes", "Material")      # Unreal's slot order, Auxiliary left out
CHANNELS = {"Depth": 1, "Coverage": 1, "Tangent": 3, "Attributes": 4, "Material": 4}
MIN_UV_STEP = 1.0 / 1024.0          # HairCardsBuilder.cpp UVCoordTreshold: closer rows merge into one
TEXTURE_SIZES = (512, 1024, 2048, 4096)
MAX_LODS = 4


@dataclass
class CardOptions:
    cards: int = 400                # cards at LOD 0 (one per given clump instead, when there are clumps);
                                    # each lower LOD has half as many, and wider ones
    lods: int = 1
    segments: int = 8               # quads along each card
    width: float = 0.0              # metres; 0: each section as wide as its clump's spread
    width_scale: float = 1.0        # multiplies the width taken from the clumps
    min_width: float = 0.002        # metres
    texture_size: int = 2048
    padding: int = 4                # texels between tiles
    across_boost: float = 2.0       # texels across a card per texel along it: strands are thin, cards long
    seed: int = 0
    feature_points: int = 6         # points per strand the clustering compares
    dense_points: int = 32          # points per strand the cards and textures are made from


@dataclass
class HairStrands:
    """Strands in one space (Blender world space, metres): `sizes` points per strand, `positions` (P, 3)."""
    sizes: np.ndarray
    positions: np.ndarray
    radius: np.ndarray | None = None        # (P,) metres
    color: np.ndarray | None = None         # (P, 3) linear
    root_uv: np.ndarray | None = None       # (S, 2)
    root_normals: np.ndarray | None = None  # (S, 3): the scalp's normal at each root
    clumps: np.ndarray | None = None        # (S,) int: strands with one ID make one card


@dataclass
class CardLOD:
    lod: int
    vertices: np.ndarray            # (V, 3)
    faces: np.ndarray               # (F, 4) quads, normal = across x along (the scalp side faces away)
    uvs: np.ndarray                 # (V, 2) one UV per vertex: cards share no vertex
    card_of_vertex: np.ndarray      # (V,)
    tiles: np.ndarray               # (cards, 4) x, y, w, h in texels; h runs along the card
    textures: dict = field(default_factory=dict)    # slot -> uint8 (size, size, channels), row 0 = bottom
    strands_per_card: np.ndarray | None = None
    depth_range: float = 0.0        # metres from depth 0 to depth 1
    warnings: list = field(default_factory=list)

    @property
    def cards(self) -> int:
        return len(self.tiles)


class CardsError(ValueError):
    pass


def lod_card_counts(cards: int, lods: int) -> list[int]:
    """Cards per LOD: halved at each lower level, at least one."""
    return [max(1, int(round(cards / 2 ** i))) for i in range(max(1, min(lods, MAX_LODS)))]


# --------------------------------------------------------------------------- strands


def resample(sizes, positions, n: int):
    """Each strand at `n` points evenly spaced along its length. Returns (idx, nxt, frac, lengths): a point-array
    `a` resampled is a[idx] * (1 - frac) + a[nxt] * frac, (S, n) each; lengths (S,)."""
    sizes = np.asarray(sizes, np.int64)
    pos = np.asarray(positions, np.float64)
    S = len(sizes)
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64)
    ends = starts + sizes - 1
    seg = np.zeros(len(pos))
    if len(pos) > 1:
        seg[1:] = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    seg[starts] = 0.0
    sid = np.repeat(np.arange(S), sizes)
    cum = np.cumsum(seg)
    local = cum - cum[starts][sid]
    lengths = local[ends]
    span = float(lengths.max()) * 2.0 + 1.0 if S else 1.0
    key = sid * span + local                        # rises through every strand, one after another
    t = np.linspace(0.0, 1.0, n)
    target = lengths[:, None] * t[None, :]
    idx = np.searchsorted(key, (np.arange(S)[:, None] * span + target).ravel(), side="right").reshape(S, n) - 1
    idx = np.clip(idx, starts[:, None], np.maximum(ends - 1, starts)[:, None])
    nxt = np.minimum(idx + 1, ends[:, None])
    d0, d1 = local[idx], local[nxt]
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(d1 > d0, (target - d0) / (d1 - d0), 0.0)
    return idx, nxt, np.clip(frac, 0.0, 1.0), lengths


def _lerp(a, idx, nxt, frac):
    a = np.asarray(a, np.float64)
    f = frac[..., None] if a.ndim > 1 else frac
    return a[idx] * (1.0 - f) + a[nxt] * f


def usable_strands(sizes, positions) -> np.ndarray:
    """Strands with at least two points and some length."""
    sizes = np.asarray(sizes, np.int64)
    ok = sizes >= 2
    if ok.any():
        _i, _n, _f, lengths = resample(sizes, positions, 2)
        ok &= lengths > 1e-9
    return ok


def scalp_normals(roots: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Without a surface to read them from: away from the roots' centre, else along the strand's first segment."""
    roots = np.asarray(roots, np.float64)
    out = roots - roots.mean(axis=0)
    norm = np.linalg.norm(out, axis=1)
    weak = norm < 1e-6
    out[weak] = (np.asarray(second, np.float64) - roots)[weak]
    norm = np.linalg.norm(out, axis=1)
    out[norm < 1e-12] = (0.0, 0.0, 1.0)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


# --------------------------------------------------------------------------- clumps


def _assign(X, centres, chunk_rows=None):
    k = len(centres)
    rows = chunk_rows or max(256, int(4_000_000 // max(k, 1)))
    cc = (centres ** 2).sum(1)
    labels = np.empty(len(X), np.int64)
    dist = np.empty(len(X))
    for a in range(0, len(X), rows):
        x = X[a:a + rows]
        d = (x ** 2).sum(1)[:, None] - 2.0 * x @ centres.T + cc[None, :]
        labels[a:a + rows] = np.argmin(d, axis=1)
        dist[a:a + rows] = np.maximum(d[np.arange(len(x)), labels[a:a + rows]], 0.0)
    return labels, dist


def kmeans(X: np.ndarray, k: int, iters: int = 12, seed: int = 0, init_sample: int = 20000) -> np.ndarray:
    """Labels 0..n-1 (n <= k, no empty cluster) of a deterministic k-means (k-means++ start, Lloyd steps)."""
    X = np.asarray(X, np.float64)
    n = len(X)
    k = max(1, min(int(k), n))
    rng = np.random.default_rng(seed)
    sample = X if n <= init_sample else X[np.sort(rng.choice(n, init_sample, replace=False))]
    centres = np.empty((k, X.shape[1]))
    centres[0] = sample[rng.integers(len(sample))]
    d2 = ((sample - centres[0]) ** 2).sum(1)
    for i in range(1, k):
        total = d2.sum()
        if total <= 0.0:
            pick = int(rng.integers(len(sample)))
        else:
            pick = min(int(np.searchsorted(np.cumsum(d2), rng.random() * total)), len(sample) - 1)
        centres[i] = sample[pick]
        d2 = np.minimum(d2, ((sample - centres[i]) ** 2).sum(1))
    for _ in range(iters):
        labels, dist = _assign(X, centres)
        counts = np.bincount(labels, minlength=k)
        sums = np.stack([np.bincount(labels, weights=X[:, c], minlength=k) for c in range(X.shape[1])], axis=1)
        new = centres.copy()
        full = counts > 0
        new[full] = sums[full] / counts[full, None]
        empty = np.flatnonzero(~full)
        if len(empty):                              # restart an empty cluster at the worst-fitting strands
            far = np.argsort(-dist)[:len(empty)]
            new[empty[:len(far)]] = X[far]
        moved = np.abs(new - centres).max()
        centres = new
        if moved < 1e-9:
            break
    labels, _ = _assign(X, centres)
    _, compact = np.unique(labels, return_inverse=True)
    return compact.astype(np.int64)


def clump_labels(pts_feature: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Group strands (S, F, 3) into up to k clumps by shape and place, the roots weighing most."""
    S, F, _ = pts_feature.shape
    w = np.linspace(2.0, 1.0, F)
    return kmeans((pts_feature * w[None, :, None]).reshape(S, F * 3), k, seed=seed)


# --------------------------------------------------------------------------- cards


@dataclass
class _Card:
    members: np.ndarray     # strand indices
    centre: np.ndarray      # (m+1, 3)
    along: np.ndarray       # (m+1, 3) unit, root to tip
    across: np.ndarray      # (m+1, 3) unit
    normal: np.ndarray      # (m+1, 3) unit
    width: np.ndarray       # (m+1,)
    length: float


def _unit(v, fallback=None):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    out = np.divide(v, n, out=np.zeros_like(v), where=n > 1e-12)
    if fallback is not None:
        bad = (n[..., 0] <= 1e-12)
        out[bad] = fallback
    return out


def _frames(centre: np.ndarray, scalp_n: np.ndarray):
    """Along, across and normal at each row: the card lies flat to the scalp (its normal near the scalp's) and turns
    no more than the centre line makes it. The row where the centre line is most across the scalp's normal sets the
    side; the rows before and after it carry that side on, so a clump leaving the scalp straight out doesn't spin."""
    along = _unit(np.gradient(centre, axis=0), fallback=(0.0, 0.0, -1.0))
    cand = np.cross(along, scalp_n)
    strength = np.linalg.norm(cand, axis=1)
    across = np.zeros_like(centre)
    k = int(np.argmax(strength))
    if strength[k] < 1e-6:                          # the whole clump runs along the normal: any side will do
        t = along[k]
        w = np.cross(t, (1.0, 0.0, 0.0) if abs(t[0]) < 0.9 else (0.0, 1.0, 0.0))
    else:
        w = cand[k]
    across[k] = w / np.linalg.norm(w)
    for rows in (range(k + 1, len(centre)), range(k - 1, -1, -1)):
        prev = across[k]
        for j in rows:
            t = along[j]
            carried = prev - np.dot(prev, t) * t
            carried = carried / max(np.linalg.norm(carried), 1e-12)
            st = float(strength[j])
            if st > 1e-6:
                c = cand[j] / st
                if np.dot(c, carried) < 0.0:
                    c = -c
                w = carried * (1.0 - st) + c * st
                w = w / max(np.linalg.norm(w), 1e-12)
            else:
                w = carried
            across[j] = w
            prev = w
    normal = _unit(np.cross(across, along), fallback=scalp_n)
    if np.dot(normal.mean(0), scalp_n) < 0.0:       # face away from the scalp
        across, normal = -across, -normal
    return along, across, normal


def build_cards(dense: np.ndarray, lengths: np.ndarray, radius_dense: np.ndarray, labels: np.ndarray,
                root_normals: np.ndarray, opts: CardOptions) -> list[_Card]:
    """One card per label: its centre line is the clump's strands averaged at equal distances from the root, as
    long as the clump's 90th-percentile strand, and each row is as wide as the clump's spread across it."""
    m = max(2, int(opts.segments))
    M = dense.shape[1]
    order = np.argsort(labels, kind="stable")
    bounds = np.flatnonzero(np.diff(labels[order])) + 1
    cards = []
    for members in np.split(order, bounds):
        L = lengths[members]
        Ls = np.sort(L)
        length = float(Ls[int(0.9 * (len(Ls) - 1))])
        d = length * np.arange(m + 1) / m
        f = d[None, :] / L[:, None] * (M - 1)
        valid = f <= (M - 1) + 1e-6
        i0 = np.minimum(np.floor(np.clip(f, 0, M - 1)).astype(np.int64), M - 2)
        fr = np.clip(f - i0, 0.0, 1.0)[..., None]
        pts = dense[members]
        rows = np.arange(len(members))[:, None]
        P = pts[rows, i0] * (1.0 - fr) + pts[rows, i0 + 1] * fr          # (members, m+1, 3)
        wv = valid[..., None].astype(np.float64)
        centre = (P * wv).sum(0) / np.maximum(wv.sum(0), 1.0)
        scalp = _unit(root_normals[members].mean(0)[None, :], fallback=(0.0, 0.0, 1.0))[0]
        along, across, normal = _frames(centre, scalp)
        if opts.width > 0.0:
            width = np.full(m + 1, float(opts.width))
        else:
            off = np.abs(((P - centre[None]) * across[None]).sum(-1))           # (members, m+1)
            off = np.where(valid, off, np.nan)
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)         # a row no strand reaches: no spread
                half = np.nanpercentile(off, 90, axis=0) if len(members) > 1 else np.zeros(m + 1)
            half = np.nan_to_num(half)
            r = float(np.mean(radius_dense[members]))
            width = 2.0 * half * opts.width_scale + 4.0 * r
            width = np.convolve(np.pad(width, 1, mode="edge"), (0.25, 0.5, 0.25), mode="valid")
            width = np.maximum(width, opts.min_width)
        cards.append(_Card(members, centre, along, across, normal, width, length))
    return cards


def pack_atlas(extents: np.ndarray, size: int, padding: int) -> np.ndarray:
    """Tiles (x, y, w, h in texels) for (k, 2) extents (across, along) in any one unit, all at one texel density,
    as large as fit in a size x size atlas: shelves of tiles, tallest first."""
    extents = np.asarray(extents, np.float64)
    order = np.argsort(-extents[:, 1], kind="stable")

    def place(scale):
        tiles = np.zeros((len(extents), 4), np.int64)
        x = y = shelf = 0
        for i in order:
            w = max(2, int(extents[i, 0] * scale))
            h = max(2, int(extents[i, 1] * scale))
            if w + 2 * padding > size or h + 2 * padding > size:
                return None
            if x + w + 2 * padding > size:
                x, y, shelf = 0, y + shelf, 0
            if y + h + 2 * padding > size:
                return None
            tiles[i] = (x + padding, y + padding, w, h)
            x += w + 2 * padding
            shelf = max(shelf, h + 2 * padding)
        return tiles

    lo, hi = 0.0, float(size) / max(float(extents.max()), 1e-12)
    best = place(lo)
    if best is None:
        raise CardsError(f"{len(extents)} cards don't fit in a {size} x {size} texture: use fewer cards or a "
                         "larger texture")
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        tiles = place(mid)
        if tiles is None:
            hi = mid
        else:
            lo, best = mid, tiles
    return best


def card_mesh(cards: list[_Card], tiles: np.ndarray, size: int):
    """Vertices, quads, per-vertex UVs and card index: two vertices per row, the left one at u = tile x."""
    m1 = len(cards[0].centre)
    verts, uvs, faces, owner = [], [], [], []
    base = 0
    j = np.arange(m1)
    for c, (card, (x, y, w, h)) in enumerate(zip(cards, tiles)):
        half = (card.width / 2.0)[:, None] * card.across
        left, right = card.centre - half, card.centre + half
        v = (y + (1.0 - j / (m1 - 1)) * h) / size             # root at the top of the tile
        verts.append(np.stack([left, right], axis=1).reshape(-1, 3))
        uvs.append(np.stack([np.stack([np.full(m1, x / size), v], 1),
                             np.stack([np.full(m1, (x + w) / size), v], 1)], axis=1).reshape(-1, 2))
        a = base + 2 * j[:-1]
        faces.append(np.stack([a, a + 1, a + 3, a + 2], axis=1))
        owner.append(np.full(2 * m1, c))
        base += 2 * m1
    return np.concatenate(verts), np.concatenate(faces), np.concatenate(uvs), np.concatenate(owner)


def uv_problems(tiles: np.ndarray, segments: int, size: int) -> int:
    """Cards whose rows (or two sides) lie closer than Unreal's 1/1024 in UV space, so it can't tell them apart."""
    tiles = np.asarray(tiles)
    return int(((tiles[:, 3] / size / max(segments, 1) < MIN_UV_STEP) | (tiles[:, 2] / size < MIN_UV_STEP)).sum())


# --------------------------------------------------------------------------- textures


def strand_seed(index) -> np.ndarray:
    """A number in [0, 1) per strand, the same for the same strand at every LOD and every run."""
    i = np.asarray(index, np.uint64)
    return ((i * np.uint64(2654435761) + np.uint64(12345)) & np.uint64(0xFFFFFFFF)).astype(np.float64) / 2.0 ** 32


def _dilate(values: np.ndarray, filled: np.ndarray, passes: int) -> np.ndarray:
    """Spread values into empty texels next to filled ones, so mipmaps don't pull in the empty colour."""
    values = values.copy()
    filled = filled.copy()
    for _ in range(passes):
        pv = np.pad(values * filled[..., None], ((1, 1), (1, 1), (0, 0)))
        pf = np.pad(filled.astype(np.float64), 1)
        acc = pv[:-2, 1:-1] + pv[2:, 1:-1] + pv[1:-1, :-2] + pv[1:-1, 2:]
        cnt = pf[:-2, 1:-1] + pf[2:, 1:-1] + pf[1:-1, :-2] + pf[1:-1, 2:]
        grow = (~filled) & (cnt > 0)
        if not grow.any():
            break
        values[grow] = acc[grow] / cnt[grow, None]
        filled = filled | grow
    return values


def _to_u8(a: np.ndarray) -> np.ndarray:
    return np.round(np.clip(a, 0.0, 1.0) * 255.0).astype(np.uint8)


class _Atlas:
    """The atlas being drawn, one value per texel: what the strands add up to, and the strand nearest the viewer."""

    def __init__(self, size: int, colour: bool):
        n = size * size
        self.size = size
        self.log_t = np.zeros(n)                # sum of log(1 - coverage): strands over strands
        self.tan_sum = np.zeros((n, 3))
        self.front_h = np.full(n, -np.inf)
        self.front_u = np.zeros(n)
        self.front_seed = np.zeros(n)
        self.front_ruv = np.zeros((n, 2))
        self.front_col = np.zeros((n, 3)) if colour else None


SAMPLES_PER_CHUNK = 1_500_000       # strand samples drawn at once: bounds the memory a dense card takes


def _draw(atlas: _Atlas, card: _Card, tile, mem: np.ndarray, dense, coord_u, radius_dense, color_dense, root_uv,
          strand_ids):
    """Draw the strands `mem` (indices into dense) of `card` into its tile."""
    x0, y0, tw, th = (int(v) for v in tile)
    size = atlas.size
    npx = size * size
    M = dense.shape[1]
    P = dense[mem]                                              # (n, M, 3)
    n = len(mem)
    a, b = card.centre[:-1], card.centre[1:]
    ab = b - a
    m = len(ab)
    ab2 = np.maximum((ab ** 2).sum(1), 1e-20)
    Q = P.reshape(-1, 3)
    rel = Q[:, None, :] - a[None]                               # (q, m, 3)
    traw = (rel * ab[None]).sum(-1) / ab2[None]
    tcl = np.clip(traw, 0.0, 1.0)
    seg = np.argmin(((rel - tcl[..., None] * ab[None]) ** 2).sum(-1), axis=1)
    del rel
    tseg = traw[np.arange(len(Q)), seg]
    outside = ((seg == 0) & (tseg < -1e-6)) | ((seg == m - 1) & (tseg > 1.0 + 1e-6))
    ts = np.clip(tseg, 0.0, 1.0)
    s = (seg + ts) / m
    t1 = ts[:, None]
    c = card.centre[seg] * (1 - t1) + card.centre[seg + 1] * t1
    acr = _unit(card.across[seg] * (1 - t1) + card.across[seg + 1] * t1)
    nor = _unit(card.normal[seg] * (1 - t1) + card.normal[seg + 1] * t1)
    alo = _unit(ab[seg])
    wid = card.width[seg] * (1 - ts) + card.width[seg + 1] * ts
    off = Q - c
    xx = (off * acr).sum(1) / wid + 0.5
    hh = (off * nor).sum(1)
    tang = _unit(np.gradient(P, axis=1).reshape(-1, 3))
    enc = np.stack([(tang * acr).sum(1), (tang * alo).sum(1), (tang * nor).sum(1)], axis=1)
    ok = ((~outside) & (xx >= 0.0) & (xx <= 1.0)).reshape(n, M)
    px = (x0 + xx * tw).reshape(n, M)
    py = (y0 + (1.0 - s) * th).reshape(n, M)
    texel = (wid / tw).reshape(n, M)            # metres across one texel: a strand that wide covers it
    # each strand as points no more than half a texel apart
    seg_px = np.hypot(np.diff(px, axis=1), np.diff(py, axis=1))
    per = int(min(256, max(1, math.ceil(float(seg_px.max(initial=0.0)) * 2.0))))
    U = per * (M - 1) + 1
    g = np.linspace(0.0, M - 1, U)
    g0 = np.minimum(np.floor(g).astype(np.int64), M - 2)
    gf = (g - g0)[None, :, None]

    def up(v):
        v = np.asarray(v).reshape(n, M, -1)
        return v[:, g0] * (1 - gf) + v[:, g0 + 1] * gf

    sel = (ok[:, g0] & ok[:, g0 + 1]).ravel()
    if not sel.any():
        return
    sx = up(px).ravel()[sel]
    sy = up(py).ravel()[sel]
    sh = up(hh).ravel()[sel]
    su = up(np.broadcast_to(coord_u[None, :], (n, M))).ravel()[sel]
    st = up(enc).reshape(-1, 3)[sel]
    cov = np.minimum(2.0 * up(radius_dense[mem]).ravel()[sel] / np.maximum(up(texel).ravel()[sel], 1e-12), 0.999)
    sl = np.broadcast_to(np.arange(n)[:, None], (n, U)).ravel()[sel]
    ix = np.clip(np.floor(sx).astype(np.int64), x0, x0 + tw - 1)
    iy = np.clip(np.floor(sy).astype(np.int64), y0, y0 + th - 1)
    tid = iy * size + ix
    _, first = np.unique(sl.astype(np.int64) * npx + tid, return_index=True)   # each strand once per texel
    np.add.at(atlas.log_t, tid[first], np.log1p(-cov[first]))
    np.add.at(atlas.tan_sum, tid[first], st[first] * cov[first, None])
    order = np.lexsort((-sh, tid))                              # per texel, the strand nearest the viewer first
    _, top = np.unique(tid[order], return_index=True)
    pick = order[top]
    tx = tid[pick]
    nearer = sh[pick] > atlas.front_h[tx]
    pick, tx = pick[nearer], tx[nearer]
    atlas.front_h[tx] = sh[pick]
    atlas.front_u[tx] = su[pick]
    strand = mem[sl[pick]]
    atlas.front_seed[tx] = strand_seed(strand_ids[strand])
    if root_uv is not None:
        atlas.front_ruv[tx] = root_uv[strand]
    if atlas.front_col is not None:
        atlas.front_col[tx] = up(color_dense[mem]).reshape(-1, 3)[sel][pick]


def bake_atlas(cards: list[_Card], tiles: np.ndarray, dense: np.ndarray, coord_u: np.ndarray, radius_dense: np.ndarray,
               color_dense: np.ndarray | None, root_uv: np.ndarray | None, strand_ids: np.ndarray, size: int,
               progress=None) -> tuple[dict, float]:
    """Draw each card's strands into its tile. Returns (slot -> uint8 image, depth range in metres)."""
    atlas = _Atlas(size, color_dense is not None)
    M = dense.shape[1]
    for ci, (card, tile) in enumerate(zip(cards, tiles)):
        if progress is not None and ci % 16 == 0:
            progress(ci / max(len(cards), 1))
        # strands per chunk, from the most points a strand can be drawn with in this tile
        most = 256 * (M - 1) + 1
        est = max(M, min(most, int(2 * (int(tile[3]) + int(tile[2])) + M)))
        step = max(1, SAMPLES_PER_CHUNK // est)
        for i in range(0, len(card.members), step):
            _draw(atlas, card, tile, card.members[i:i + step], dense, coord_u, radius_dense, color_dense, root_uv,
                  strand_ids)
    npx = size * size
    covered = np.isfinite(atlas.front_h)
    coverage = 1.0 - np.exp(atlas.log_t)
    hs = np.abs(atlas.front_h[covered])
    depth_range = max(2.0 * float(np.percentile(hs, 99)) if len(hs) else 0.0, 1e-4)
    depth = np.ones(npx)
    depth[covered] = np.clip(0.5 - atlas.front_h[covered] / depth_range, 0.0, 1.0)
    tangent = np.tile((0.0, 1.0, 0.0), (npx, 1))
    tangent[covered] = _unit(atlas.tan_sum[covered], fallback=(0.0, 1.0, 0.0))
    filled = covered.reshape(size, size)
    tangent = _dilate(((tangent + 1.0) * 0.5).reshape(size, size, 3), filled, 4)
    attrs = np.concatenate([atlas.front_ruv, atlas.front_u[:, None], atlas.front_seed[:, None]], axis=1)
    attrs = _dilate(attrs.reshape(size, size, 4), filled, 4)
    out = {
        "Depth": _to_u8(depth.reshape(size, size, 1)),
        "Coverage": _to_u8(coverage.reshape(size, size, 1)),
        "Tangent": _to_u8(tangent),
        "Attributes": _to_u8(attrs),
    }
    if atlas.front_col is not None:
        rgb = _dilate(linear_to_srgb(atlas.front_col).reshape(size, size, 3), filled, 4)
        out["Material"] = _to_u8(np.concatenate([rgb, np.ones((size, size, 1))], axis=2))
    if progress is not None:
        progress(1.0)
    return out, depth_range


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


# --------------------------------------------------------------------------- all of it


def make_cards(hair: HairStrands, opts: CardOptions, progress=None) -> tuple[list[CardLOD], list[str]]:
    """Cards and texture atlases for each LOD. `progress(fraction, text)` is called as the work goes."""
    def say(f, text):
        if progress is not None:
            progress(f, text)

    if opts.texture_size not in TEXTURE_SIZES:
        raise CardsError(f"Texture size must be one of {', '.join(map(str, TEXTURE_SIZES))}")
    if opts.cards < 1:
        raise CardsError("Make at least one card")
    sizes = np.asarray(hair.sizes, np.int64)
    pos = np.asarray(hair.positions, np.float64)
    if len(sizes) == 0 or sizes.sum() != len(pos):
        raise CardsError("The hair has no strands")
    warnings = []
    ok = usable_strands(sizes, pos)
    if not ok.any():
        raise CardsError("The hair has no strand with two points or more and some length")
    if not ok.all():
        warnings.append(f"Left out {int((~ok).sum())} strands with fewer than two points or no length")
    strand_ids = np.flatnonzero(ok)
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    point_keep = np.repeat(ok, sizes)
    sz = sizes[ok]
    pos_k = pos[point_keep]
    rad = (np.asarray(hair.radius, np.float64)[point_keep] if hair.radius is not None
           else np.full(len(pos_k), 0.00005))
    say(0.02, "Reading the strands")
    M = max(4, int(opts.dense_points))
    idx, nxt, frac, lengths = resample(sz, pos_k, M)
    dense = _lerp(pos_k, idx, nxt, frac)                     # (S, M, 3)
    radius_dense = _lerp(rad, idx, nxt, frac)               # (S, M)
    color_dense = None
    if hair.color is not None:
        color_dense = _lerp(np.asarray(hair.color, np.float64)[point_keep], idx, nxt, frac)
    root_uv = None if hair.root_uv is None else np.asarray(hair.root_uv, np.float64)[ok]
    if hair.root_normals is not None:
        normals = _unit(np.asarray(hair.root_normals, np.float64)[ok], fallback=(0.0, 0.0, 1.0))
    else:
        normals = scalp_normals(dense[:, 0], dense[:, 1])
    coord_u = np.linspace(0.0, 1.0, M)
    fidx = np.round(np.linspace(0, M - 1, max(2, opts.feature_points))).astype(np.int64)
    features = dense[:, fidx]
    if hair.clumps is not None:                         # one card per given clump; lower LODs halve that
        clumps = np.asarray(hair.clumps, np.int64)[ok]
        counts = lod_card_counts(len(np.unique(clumps)), opts.lods)
    else:
        counts = lod_card_counts(opts.cards, opts.lods)
    lods = []
    for lod, k in enumerate(counts):
        span = (0.05 + 0.9 * lod / len(counts), 0.05 + 0.9 * (lod + 1) / len(counts))
        say(span[0], f"LOD {lod}: grouping {len(sz)} strands into {k} clumps")
        if hair.clumps is not None and lod == 0:
            _, labels = np.unique(clumps, return_inverse=True)
        elif hair.clumps is not None:                       # merge the given clumps by where they are
            _, given = np.unique(clumps, return_inverse=True)
            ng = int(given.max()) + 1
            cf = np.zeros((ng, features.shape[1] * 3))
            for c in range(cf.shape[1]):
                cf[:, c] = np.bincount(given, weights=features.reshape(len(sz), -1)[:, c], minlength=ng)
            cf /= np.bincount(given, minlength=ng)[:, None]
            labels = kmeans(cf, k, seed=opts.seed + lod)[given]
        else:
            labels = clump_labels(features, k, seed=opts.seed + lod)
        say(span[0] + 0.2 * (span[1] - span[0]), f"LOD {lod}: placing the cards")
        cards = build_cards(dense, lengths, radius_dense, labels, normals, opts)
        ext = np.array([[float(np.mean(c.width)) * opts.across_boost, c.length] for c in cards])
        tiles = pack_atlas(ext, opts.texture_size, opts.padding)
        verts, faces, uvs, owner = card_mesh(cards, tiles, opts.texture_size)
        lw = []
        bad = uv_problems(tiles, opts.segments, opts.texture_size)
        if bad:
            lw.append(f"LOD {lod}: {bad} cards are too small in the texture for Unreal to tell their rows apart "
                      f"(under 1/1024 of it): use fewer cards or fewer segments")

        def bake_progress(f, a=span[0] + 0.3 * (span[1] - span[0]), b=span[1]):
            say(a + (b - a) * f, f"LOD {lod}: drawing the strands into the texture")

        textures, depth_range = bake_atlas(cards, tiles, dense, coord_u, radius_dense, color_dense, root_uv,
                                           strand_ids, opts.texture_size, bake_progress)
        lods.append(CardLOD(lod, verts, faces, uvs, owner, tiles, textures,
                            np.array([len(c.members) for c in cards]), depth_range, lw))
        warnings += lw
    say(1.0, "Done")
    return lods, warnings


def info(lod: CardLOD, opts: CardOptions, hair_name: str) -> dict:
    """What the export writes next to the cards, for the Unreal set-up and for the record."""
    return {
        "hair": hair_name,
        "lod": lod.lod,
        "cards": lod.cards,
        "vertices": int(len(lod.vertices)),
        "texture_size": opts.texture_size,
        "texture_layout": "Card Default",
        "slots": list(SLOTS) + ["Auxiliary"],
        "depth_range_cm": round(lod.depth_range * 100.0, 4),
        "guide_type": "Generated",
        "uv": "channel 0; along the card from the root (top of each tile) to the tip",
    }


def info_json(lod: CardLOD, opts: CardOptions, hair_name: str) -> str:
    return json.dumps(info(lod, opts, hair_name), indent=2)


# --------------------------------------------------------------------------- PNG


def png_bytes(img: np.ndarray) -> bytes:
    """An 8-bit PNG of an (h, w) or (h, w, 1|3|4) uint8 array whose row 0 is the BOTTOM of the image."""
    a = np.asarray(img)
    if a.dtype != np.uint8:
        raise ValueError("png_bytes needs uint8 pixels")
    if a.ndim == 2:
        a = a[..., None]
    h, w, ch = a.shape
    colour_type = {1: 0, 3: 2, 4: 6}[ch]
    rows = a[::-1].reshape(h, w * ch)
    raw = np.concatenate([np.zeros((h, 1), np.uint8), rows], axis=1).tobytes()

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, colour_type, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def read_png(data: bytes) -> np.ndarray:
    """The pixels of an 8-bit, non-interlaced PNG as png_bytes writes it (any filter), row 0 at the bottom."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG file")
    pos, idat, w = 8, b"", 0
    h = ch = 0
    while pos < len(data):
        n = struct.unpack(">I", data[pos:pos + 4])[0]
        tag = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + n]
        if tag == b"IHDR":
            w, h, depth, ctype = struct.unpack(">IIBB", body[:10])
            if depth != 8:
                raise ValueError("only 8-bit PNG files")
            ch = {0: 1, 2: 3, 4: 2, 6: 4}[ctype]
        elif tag == b"IDAT":
            idat += body
        pos += 12 + n
    raw = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(h, 1 + w * ch)
    out = np.zeros((h, w * ch), np.int64)
    for r in range(h):
        f, line = raw[r, 0], raw[r, 1:].astype(np.int64)
        prev = out[r - 1] if r else np.zeros(w * ch, np.int64)
        if f == 0:
            out[r] = line
        elif f == 2:
            out[r] = (line + prev) & 255
        else:                                   # Sub, Average and Paeth need the pixel to the left: one by one
            cur = np.zeros(w * ch, np.int64)
            for i in range(w * ch):
                left = cur[i - ch] if i >= ch else 0
                up_ = prev[i]
                ul = prev[i - ch] if i >= ch else 0
                if f == 1:
                    p = left
                elif f == 3:
                    p = (left + up_) // 2
                else:
                    pa, pb, pc = abs(up_ - ul), abs(left - ul), abs(left + up_ - 2 * ul)
                    p = left if pa <= pb and pa <= pc else (up_ if pb <= pc else ul)
                cur[i] = (line[i] + p) & 255
            out[r] = cur
    return out.astype(np.uint8).reshape(h, w, ch)[::-1]

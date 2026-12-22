"""Strand Look maths (Groom Exporter -> Strand Look): per-point width, colour and roughness and per-strand clump IDs
for hair, as Unreal's groom importer reads them. Plain numpy, no Blender.

Hair is given the way Blender's Curves store it: `sizes` (points per strand) and `positions` (P, 3), points of a
strand one after another. Every per-strand random value comes from a hash of the strand's index and the seed, so a
strand keeps its look when strands are added after it.

Unreal (UE 5.7 HairStrandsCore, GroomBuilder.cpp): colour and roughness are read per point only (a per-strand
groom_color or groom_roughness is ignored), colour is linear and clamped to 0-1, roughness is clamped to 0-1, clump
IDs are per strand and clamped to 0-65535.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_CLUMP_ID = 65535            # Unreal packs clump IDs in 16 bits
_CHUNK = 1 << 22                # distance-matrix entries per block in the nearest searches (~32 MB of float64)


# --------------------------------------------------------------------------- strands


def curve_of_point(sizes) -> np.ndarray:
    """The strand index of every point."""
    sizes = np.asarray(sizes, np.int64)
    return np.repeat(np.arange(len(sizes)), sizes)


def starts(sizes) -> np.ndarray:
    """Index of each strand's first point (its root)."""
    sizes = np.asarray(sizes, np.int64)
    return np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64) if len(sizes) else np.zeros(0, np.int64)


def strand_parameter(sizes, positions) -> np.ndarray:
    """Where each point sits along its strand by length: 0 at the root, 1 at the tip. A strand of one point, or of
    zero length, is 0 throughout."""
    sizes = np.asarray(sizes, np.int64)
    p = np.asarray(positions, np.float64).reshape(-1, 3)
    n = len(p)
    t = np.zeros(n, np.float64)
    if n == 0:
        return t
    seg = np.zeros(n, np.float64)
    seg[1:] = np.linalg.norm(p[1:] - p[:-1], axis=1)
    first = starts(sizes)
    seg[first] = 0.0                                    # no segment across strands
    run = np.cumsum(seg)
    cid = curve_of_point(sizes)
    run -= run[first][cid]                              # length from the strand's own root
    last = first + np.maximum(sizes, 1) - 1
    total = run[last][cid]
    ok = total > 0
    t[ok] = run[ok] / total[ok]
    return t


def hash01(index, seed: int, stream: int = 0) -> np.ndarray:
    """A random number in [0, 1) per index, the same every time for the same index, seed and stream."""
    x = np.asarray(index, np.uint64) & np.uint64(0xFFFFFFFF)
    x = (x * np.uint64(0x9E3779B1) + np.uint64((seed * 0x85EBCA77 + stream * 0xC2B2AE3D) & 0xFFFFFFFF)) \
        & np.uint64(0xFFFFFFFF)
    for mul in (0x7FEB352D, 0x846CA68B):               # lowbias32 integer hash
        x ^= x >> np.uint64(16)
        x = (x * np.uint64(mul)) & np.uint64(0xFFFFFFFF)
    x ^= x >> np.uint64(16)
    return x.astype(np.float64) / 4294967296.0


# --------------------------------------------------------------------------- width


def taper_width(t, root_mm: float, tip_mm: float, start: float) -> np.ndarray:
    """Width (diameter) in millimetres per point: Root Width up to `start` (0-1 along the strand), then a straight
    taper to Tip Width at the tip."""
    t = np.asarray(t, np.float64)
    start = float(np.clip(start, 0.0, 1.0))
    if start >= 1.0:
        f = np.zeros_like(t)
    else:
        f = np.clip((t - start) / (1.0 - start), 0.0, 1.0)
    return root_mm + (tip_mm - root_mm) * f


# --------------------------------------------------------------------------- colour and roughness


@dataclass
class ColourLook:
    colour: tuple = (0.05, 0.025, 0.012)      # linear RGB at the root
    tip_colour: tuple = (0.05, 0.025, 0.012)  # linear RGB at the tip
    variation: float = 0.15                    # per-strand brightness change, as a share (0.15 = up to 15% each way)
    greys: float = 0.0                         # share of strands that are grey (0-1)
    grey_colour: tuple = (0.45, 0.45, 0.45)   # linear RGB of a grey strand
    seed: int = 0


def strand_colours(sizes, t, look: ColourLook) -> np.ndarray:
    """Linear RGB per point (P, 3), in 0-1. Root Colour blends to Tip Colour along the strand; each strand gets its
    own brightness within +-Variation; a share of strands (Greys) are grey from root to tip."""
    sizes = np.asarray(sizes, np.int64)
    t = np.asarray(t, np.float64)[:, None]
    cid = curve_of_point(sizes)
    n = len(sizes)
    root = np.asarray(look.colour, np.float64)[:3]
    tip = np.asarray(look.tip_colour, np.float64)[:3]
    col = root[None, :] * (1.0 - t) + tip[None, :] * t
    if look.greys > 0.0 and n:
        grey = hash01(np.arange(n), look.seed, 1) < look.greys
        col[grey[cid]] = np.asarray(look.grey_colour, np.float64)[:3]
    if look.variation > 0.0 and n:
        k = 1.0 + look.variation * (2.0 * hash01(np.arange(n), look.seed, 2) - 1.0)
        col = col * k[cid][:, None]
    return np.clip(col, 0.0, 1.0)


@dataclass
class RoughnessLook:
    roughness: float = 0.3          # at the root
    tip_roughness: float = 0.3      # at the tip
    variation: float = 0.05         # per-strand change, in roughness units, each way
    seed: int = 0


def strand_roughness(sizes, t, look: RoughnessLook) -> np.ndarray:
    """Roughness per point, in 0-1: Roughness at the root to Tip Roughness at the tip, plus each strand's own
    offset within +-Variation."""
    sizes = np.asarray(sizes, np.int64)
    t = np.asarray(t, np.float64)
    r = look.roughness + (look.tip_roughness - look.roughness) * t
    if look.variation > 0.0 and len(sizes):
        off = look.variation * (2.0 * hash01(np.arange(len(sizes)), look.seed, 3) - 1.0)
        r = r + off[curve_of_point(sizes)]
    return np.clip(r, 0.0, 1.0)


# --------------------------------------------------------------------------- clumps


def nearest(points, targets) -> np.ndarray:
    """Index of the nearest target for each point (brute force in blocks: fine for thousands of targets)."""
    p = np.asarray(points, np.float64).reshape(-1, 3)
    q = np.asarray(targets, np.float64).reshape(-1, 3)
    if not len(q):
        raise ValueError("no targets to search")
    out = np.zeros(len(p), np.int64)
    qq = (q * q).sum(1)
    step = max(1, _CHUNK // max(len(q), 1))
    for i in range(0, len(p), step):
        b = p[i:i + step]
        d = qq[None, :] - 2.0 * b @ q.T                 # |b|^2 is the same for every target of a row
        out[i:i + step] = np.argmin(d, axis=1)
    return out


def clumps_from_guides(roots, guide_roots) -> np.ndarray:
    """Clump ID per strand: the index of the guide whose root is nearest the strand's root."""
    return nearest(roots, guide_roots)


def clump_centres(roots, count: int, seed: int = 0) -> np.ndarray:
    """`count` strand indices spread over the roots (farthest-point sampling from a seeded first strand)."""
    r = np.asarray(roots, np.float64).reshape(-1, 3)
    n = len(r)
    count = int(min(max(count, 1), n, MAX_CLUMP_ID + 1))
    if n == 0:
        return np.zeros(0, np.int64)
    first = int(hash01([0], seed, 4)[0] * n) % n
    centres = np.zeros(count, np.int64)
    centres[0] = first
    dist = ((r - r[first]) ** 2).sum(1)
    for k in range(1, count):
        nxt = int(np.argmax(dist))
        centres[k] = nxt
        dist = np.minimum(dist, ((r - r[nxt]) ** 2).sum(1))
    return centres


def clumps_by_count(roots, count: int, seed: int = 0) -> np.ndarray:
    """Clump ID per strand for `count` clumps spread evenly over the roots: each strand joins the nearest centre."""
    r = np.asarray(roots, np.float64).reshape(-1, 3)
    if not len(r):
        return np.zeros(0, np.int64)
    centres = clump_centres(r, count, seed)
    return nearest(r, r[centres])


def compact_ids(ids) -> np.ndarray:
    """Renumber IDs 0, 1, 2... in the order of their values (so e.g. Blender's guide curve indices, which can be any
    strand index, fit Unreal's 0-65535). IDs already in 0-65535 are kept as they are."""
    ids = np.asarray(ids, np.int64)
    if not len(ids) or (ids.min() >= 0 and ids.max() <= MAX_CLUMP_ID):
        return ids.astype(np.int64)
    _u, inv = np.unique(ids, return_inverse=True)
    return inv.astype(np.int64).reshape(ids.shape)


# --------------------------------------------------------------------------- export helpers


def to_points(values, sizes, domain: str) -> np.ndarray:
    """Per-point values from per-point or per-strand values (domain "POINT" or "CURVE")."""
    v = np.asarray(values)
    return v if domain == "POINT" else v[curve_of_point(sizes)]

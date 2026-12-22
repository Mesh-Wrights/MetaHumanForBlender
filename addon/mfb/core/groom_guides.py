"""Physics Guides maths: guide strands for Unreal's hair simulation, made from a groom. No bpy: the strands come in
as arrays (curve sizes and point positions, one unit throughout) from groom/guides.py.

1. Centre lines (`centrelines`): each strand is resampled to SAMPLES points evenly along its length, then smoothed
   along itself with a window of SMOOTH of its points, so a curl or a wave becomes the line through its middle. The
   ends are padded with the line mirrored through them, so the root and the tip stay where they are and straight
   hair keeps its shape; curly hair gives the axis of its curls, which is what a guide should follow.
2. Shape (`descriptors`): DESC points of the centre line, the root weighing ROOT_WEIGHT times as much, so two
   strands are alike when they grow from near the same place and go the same way.
3. Clumps (`clumps`): k-means on the shapes. It starts from greedy k-means++ seeds picked among SEED_SAMPLE strands
   (a fixed random seed, so the same hair gives the same guides), runs on at most SAMPLE strands, then puts every
   strand in the clump of its nearest centre.
4. One guide per clump (`make_guides`): the mean of its strands' centre lines, each weighing as its length (a short
   stray hair hardly pulls), resampled to the points per guide and moved so its root sits on the member root nearest
   the clump's mean root (the mean of roots on a curved scalp lies under it).
5. Guide weights (`nearest_guides`): each strand's GUIDE_COUNT nearest guides by the same shape distance, nearest
   first, with inverse-distance weights that add up to 1.

How many guides: a total, or guides per square centimetre of the area the roots cover (`root_area`: the k-nearest
neighbour density estimate on a sample of the roots).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

SAMPLES = 32            # points of a centre line
SMOOTH = 0.25           # smoothing window, as a share of the centre line's points
DESC = 8                # points of a strand's shape
ROOT_WEIGHT = 2.0       # the root counts this many times more than the other shape points
SAMPLE = 50_000         # k-means runs on at most this many strands; all of them are put in clumps after
SEED_SAMPLE = 10_000    # its seeds are picked among at most this many (or 4 per clump, if more)
ITERATIONS = 12
GUIDE_COUNT = 3         # nearest guides stored per strand (Epic's groom_closest_guides holds three)
CHUNK = 8192            # rows per block of distances
MAX_FLOAT_ID = 1 << 24  # strand IDs written as float32 are exact below this
# Name parts of hair that is rarely simulated: Make Guides leaves it out unless asked.
RARELY_SIMULATED = ("brow", "lash", "fuzz", "peach", "vellus")

Progress = Callable[[float], None]


def rarely_simulated(name: str) -> bool:
    n = name.lower()
    return any(k in n for k in RARELY_SIMULATED)


def offsets(sizes: np.ndarray) -> np.ndarray:
    return np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)


def resample(sizes: np.ndarray, positions: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Every strand as n points evenly along its length: (C, n, 3), and each strand's length (C,).

    A strand of one point, or of no length, gives n copies of its root."""
    sizes = np.asarray(sizes, np.int64)
    pos = np.asarray(positions, np.float64).reshape(-1, 3)
    c = len(sizes)
    if c == 0:
        return np.zeros((0, n, 3)), np.zeros(0)
    off = offsets(sizes)
    curve = np.repeat(np.arange(c), sizes)
    seg = np.zeros(len(pos))
    if len(pos) > 1:
        d = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        same = curve[1:] == curve[:-1]
        seg[1:] = np.where(same, d, 0.0)
    cum = np.cumsum(seg)
    start = cum[off[:-1]]
    along = cum - start[curve]                      # length from the strand's root, per point
    length = np.zeros(c)
    np.maximum.at(length, curve, along)
    u = np.where(length[curve] > 0, along / np.where(length[curve] > 0, length[curve], 1.0), 0.0)
    key = curve + u * 0.999999                       # increasing across the whole groom
    t = np.linspace(0.0, 1.0, n)
    target = (np.arange(c)[:, None] + t[None, :] * 0.999999).ravel()
    i0 = np.searchsorted(key, target, side="right") - 1
    first = np.repeat(off[:-1], n)
    last = np.repeat(off[1:] - 1, n)
    i0 = np.clip(i0, first, np.maximum(last - 1, first))
    i1 = np.minimum(i0 + 1, last)
    k0, k1 = key[i0], key[i1]
    w = np.where(k1 > k0, (target - k0) / np.where(k1 > k0, k1 - k0, 1.0), 0.0)
    w = np.clip(w, 0.0, 1.0)[:, None]
    out = pos[i0] * (1 - w) + pos[i1] * w
    return out.reshape(c, n, 3), length


def smooth(lines: np.ndarray, frac: float = SMOOTH) -> np.ndarray:
    """Moving average along each line; the ends are padded with the line mirrored through them, so a straight line
    stays as it is and the root stays put."""
    c, n, _ = lines.shape
    win = max(1, int(round(frac * n))) | 1
    h = min(win // 2, n - 1)
    win = 2 * h + 1
    if h < 1:
        return lines.copy()
    head = 2 * lines[:, :1] - lines[:, h:0:-1]
    tail = 2 * lines[:, -1:] - lines[:, -2:-h - 2:-1]
    pad = np.concatenate([head, lines, tail], axis=1)
    cs = np.cumsum(pad, axis=1)
    cs = np.concatenate([np.zeros((c, 1, 3)), cs], axis=1)
    return (cs[:, win:] - cs[:, :-win]) / win


def centrelines(sizes, positions, n: int = SAMPLES) -> tuple[np.ndarray, np.ndarray]:
    lines, length = resample(sizes, positions, n)
    return smooth(lines), length


def descriptors(lines: np.ndarray, d: int = DESC, root_weight: float = ROOT_WEIGHT) -> np.ndarray:
    idx = np.round(np.linspace(0, lines.shape[1] - 1, d)).astype(int)
    pts = lines[:, idx].copy()
    pts[:, 0] *= root_weight
    return pts.reshape(len(lines), -1).astype(np.float64)


def _nearest(x: np.ndarray, centres: np.ndarray, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Indices and squared distances of the k nearest centres of each row of x, nearest first, in blocks."""
    k = min(k, len(centres))
    cc = np.einsum("ij,ij->i", centres, centres)
    idx = np.zeros((len(x), k), np.int64)
    dist = np.zeros((len(x), k))
    for s in range(0, len(x), CHUNK):
        b = x[s:s + CHUNK]
        d2 = np.einsum("ij,ij->i", b, b)[:, None] - 2.0 * (b @ centres.T) + cc[None, :]
        np.maximum(d2, 0.0, out=d2)
        if k == 1:
            i = np.argmin(d2, axis=1)[:, None]
        else:
            i = np.argpartition(d2, k - 1, axis=1)[:, :k]
            order = np.argsort(np.take_along_axis(d2, i, axis=1), axis=1)
            i = np.take_along_axis(i, order, axis=1)
        idx[s:s + len(b)] = i
        dist[s:s + len(b)] = np.take_along_axis(d2, i, axis=1)
    return idx, dist


def _seeds(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Greedy k-means++: each step draws a few candidates with probability as their squared distance to the nearest
    seed so far, and keeps the one that brings the strands closest to their seeds."""
    n = len(x)
    trials = 2 + int(np.log(max(k, 1)))
    chosen = [int(rng.integers(n))]
    d2 = np.sum((x - x[chosen[0]]) ** 2, axis=1)
    for _ in range(1, k):
        tot = d2.sum()
        if tot <= 0:
            rest = np.setdiff1d(np.arange(n), chosen)
            chosen.extend(rest[:k - len(chosen)].tolist())
            break
        cand = np.minimum(np.searchsorted(np.cumsum(d2), rng.random(trials) * tot), n - 1)
        cd2 = np.minimum(d2[None, :], np.sum((x[None, :, :] - x[cand][:, None, :]) ** 2, axis=2))
        best = int(np.argmin(cd2.sum(axis=1)))
        chosen.append(int(cand[best]))
        d2 = cd2[best]
    return x[np.array(chosen[:k])].copy()


def clumps(desc: np.ndarray, k: int, iterations: int = ITERATIONS, sample: int = SAMPLE, seed: int = 0,
           progress: Progress | None = None) -> np.ndarray:
    """Clump of every strand (C,), in 0..k-1, by k-means on the shapes."""
    n = len(desc)
    k = max(1, min(k, n))
    rng = np.random.default_rng(seed)
    sub = desc if n <= sample else desc[np.sort(rng.choice(n, sample, replace=False))]
    m = min(len(sub), max(SEED_SAMPLE, 4 * k))
    centres = _seeds(sub if m == len(sub) else sub[np.sort(rng.choice(len(sub), m, replace=False))], k, rng)
    for it in range(iterations):
        lab, d2 = _nearest(sub, centres)
        lab, d2 = lab[:, 0], d2[:, 0]
        counts = np.bincount(lab, minlength=k)
        sums = np.zeros_like(centres)
        np.add.at(sums, lab, sub)
        empty = np.flatnonzero(counts == 0)
        new = sums / np.maximum(counts, 1)[:, None]
        if len(empty):                                   # an empty clump takes the strands worst served
            far = np.argsort(-d2)[:len(empty)]
            new[empty[:len(far)]] = sub[far]
        moved = float(np.max(np.abs(new - centres))) if len(centres) else 0.0
        centres = new
        if progress:
            progress((it + 1) / (iterations + 1))
        if moved < 1e-9:
            break
    lab, _ = _nearest(desc, centres)
    if progress:
        progress(1.0)
    return lab[:, 0]


def root_area(roots: np.ndarray, k: int = 8, sample: int = 2000, seed: int = 0) -> float:
    """Area the roots cover (in the positions' unit squared): the number of roots times the mean area each takes,
    pi r^2 / k with r the distance to its k-th nearest other root (for evenly random roots its expected value is
    1 / density). Estimated on a sample of the roots; the edge of the roots makes it a few per cent high."""
    roots = np.asarray(roots, np.float64).reshape(-1, 3)
    n = len(roots)
    if n < k + 1:
        return 0.0
    rng = np.random.default_rng(seed)
    pick = roots if n <= sample else roots[rng.choice(n, sample, replace=False)]
    _, d2 = _nearest(pick, roots, k + 1)                 # the first is the root itself
    r2 = d2[:, k]
    share = np.pi * r2 / k
    return float(np.mean(share) * n)


def guide_count(strands: int, area_cm2: float, per_cm2: float | None = None, total: int | None = None) -> int:
    """How many guides: a total, or a density over the area; at least 1 and at most one per strand."""
    if total is not None:
        want = int(total)
    else:
        want = int(round((per_cm2 or 0.0) * max(area_cm2, 0.0)))
    return int(max(1, min(want, strands))) if strands else 0


@dataclass
class Guides:
    sizes: np.ndarray           # (G,) points per guide
    positions: np.ndarray       # (G * points, 3)
    clump: np.ndarray           # (C,) the guide each strand made, -1 for none
    strands: np.ndarray         # (G,) how many strands each guide stands for


def make_guides(sizes, positions, count: int, points: int, seed: int = 0,
                progress: Progress | None = None) -> Guides:
    """One smooth guide through the middle of each of `count` clumps of the strands."""
    sizes = np.asarray(sizes, np.int64)
    points = max(2, int(points))
    if not len(sizes) or count < 1:
        return Guides(np.zeros(0, np.int64), np.zeros((0, 3)), np.full(len(sizes), -1, np.int64),
                      np.zeros(0, np.int64))
    lines, length = centrelines(sizes, positions)
    desc = descriptors(lines)
    lab = clumps(desc, count, seed=seed, progress=(lambda f: progress(0.9 * f)) if progress else None)
    k = int(lab.max()) + 1 if len(lab) else 0
    w = np.maximum(length, 1e-9)
    wsum = np.bincount(lab, weights=w, minlength=k)
    mean = np.zeros((k, lines.shape[1], 3))
    np.add.at(mean, lab, lines * w[:, None, None])
    keep = np.flatnonzero(wsum > 0)
    mean = mean[keep] / wsum[keep][:, None, None]
    remap = np.full(k, -1, np.int64)
    remap[keep] = np.arange(len(keep))
    lab = remap[lab]
    # the member root nearest the clump's mean root
    roots = lines[:, 0]
    d = np.sum((roots - mean[lab, 0]) ** 2, axis=1)
    best_i = np.zeros(len(keep), np.int64)
    order = np.lexsort((d, lab))                         # by clump, then distance: the first of each clump wins
    first = np.ones(len(order), bool)
    first[1:] = lab[order][1:] != lab[order][:-1]
    best_i[lab[order][first]] = order[first]
    g_lines, _ = resample(np.full(len(keep), lines.shape[1]), mean.reshape(-1, 3), points)
    g_lines += (roots[best_i] - g_lines[:, 0])[:, None, :]
    if progress:
        progress(1.0)
    return Guides(np.full(len(keep), points, np.int64), g_lines.reshape(-1, 3), lab,
                  np.bincount(lab, minlength=len(keep)))


def file_guide_ids(local: np.ndarray, first_id: int, n_guides: int) -> np.ndarray | None:
    """The groom_id values in the file of the guides each strand follows: guide index within its guides object plus
    the first groom_id the guides get. None when an index isn't one of the guides (the guides changed since the
    weights were written). float32, as Blender writes a three-number attribute; exact below MAX_FLOAT_ID."""
    local = np.asarray(local).reshape(-1, GUIDE_COUNT)
    if local.size and (local.min() < 0 or local.max() >= n_guides or np.any(local != np.round(local))):
        return None
    ids = local.astype(np.int64) + int(first_id)
    if ids.size and ids.max() >= MAX_FLOAT_ID:
        raise ValueError(f"The groom has more than {MAX_FLOAT_ID:,} strands: guide weights can't refer to them all")
    return ids.astype(np.float32)


def nearest_guides(sizes, positions, guide_sizes, guide_positions, k: int = GUIDE_COUNT) -> tuple[np.ndarray, np.ndarray]:
    """For each strand its k nearest guides by shape (guide index within the guides, nearest first; repeated when
    there are fewer than k guides) and inverse-distance weights adding up to 1: (C, k) int and (C, k) float."""
    lines, _ = centrelines(sizes, positions)
    glines, _ = centrelines(guide_sizes, guide_positions)
    if not len(glines) or not len(lines):
        return np.zeros((len(lines), k), np.int64), np.zeros((len(lines), k))
    idx, d2 = _nearest(descriptors(lines), descriptors(glines), k)
    if idx.shape[1] < k:                                  # fewer guides than k: repeat the last, weight 0
        pad = k - idx.shape[1]
        idx = np.concatenate([idx, np.repeat(idx[:, -1:], pad, axis=1)], axis=1)
        d2 = np.concatenate([d2, np.full((len(d2), pad), np.inf)], axis=1)
    dist = np.sqrt(d2)
    exact = dist[:, 0] <= 1e-12
    inv = np.where(np.isfinite(dist), 1.0 / np.maximum(dist, 1e-12), 0.0)
    wts = inv / inv.sum(axis=1, keepdims=True)
    wts[exact] = 0.0
    wts[exact, 0] = 1.0
    return idx, wts

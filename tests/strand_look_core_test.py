"""Strand Look maths (core/strand_look.py), in plain Python: no Blender, no Epic data. Width taper, colour and
roughness per point, per-strand randoms, clump IDs and the export helpers.

python tests/strand_look_core_test.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import strand_look as SL  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail != '' else ''}")


# three strands: 5 straight points (uneven spacing), 1 point, 3 points; then 4 more for clumps
sizes = np.array([5, 1, 3])
pos = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8],
                [5, 5, 5],
                [1, 0, 0], [1, 0, 0], [1, 0, 3]], float)

# --- strands
check("curve_of_point: the strand of each point", SL.curve_of_point(sizes).tolist() == [0, 0, 0, 0, 0, 1, 2, 2, 2])
check("starts: each strand's root", SL.starts(sizes).tolist() == [0, 5, 6])
t = SL.strand_parameter(sizes, pos)
check("strand_parameter: by length, 0 at the root, 1 at the tip",
      np.allclose(t[:5], [0, 1 / 8, 2 / 8, 4 / 8, 1]), np.round(t[:5], 3).tolist())
check("strand_parameter: a one-point strand is 0", t[5] == 0.0)
check("strand_parameter: a zero-length segment keeps its place", np.allclose(t[6:], [0, 0, 1]), t[6:].tolist())
check("strand_parameter: no hair, no values", len(SL.strand_parameter(np.zeros(0, int), np.zeros((0, 3)))) == 0)

# --- randoms
h1 = SL.hash01(np.arange(1000), 7)
check("hash01: in [0, 1)", h1.min() >= 0.0 and h1.max() < 1.0)
check("hash01: the same for the same index and seed", np.array_equal(h1[:10], SL.hash01(np.arange(10), 7)))
check("hash01: spread evenly (mean ~0.5)", abs(h1.mean() - 0.5) < 0.03, round(float(h1.mean()), 3))
check("hash01: another seed or stream gives other values",
      not np.allclose(h1[:20], SL.hash01(np.arange(20), 8)) and not np.allclose(h1[:20], SL.hash01(np.arange(20), 7, 1)))

# --- width
w = SL.taper_width(np.array([0, 0.3, 0.6, 0.8, 1.0]), 0.08, 0.02, 0.6)
check("taper_width: root width up to the start, straight to the tip width",
      np.allclose(w, [0.08, 0.08, 0.08, 0.05, 0.02]), np.round(w, 4).tolist())
check("taper_width: start 1 keeps the root width", np.allclose(SL.taper_width(np.array([0, 1.0]), 0.1, 0.0, 1.0), 0.1))
check("taper_width: start 0 tapers from the root",
      np.allclose(SL.taper_width(np.array([0, 0.5, 1]), 0.1, 0.0, 0.0), [0.1, 0.05, 0.0]))

# --- colour
plain = SL.ColourLook(colour=(0.2, 0.1, 0.05), tip_colour=(0.4, 0.3, 0.2), variation=0.0, greys=0.0)
c = SL.strand_colours(sizes, t, plain)
check("strand_colours: one RGB per point", c.shape == (9, 3))
check("strand_colours: root colour at the root, tip colour at the tip",
      np.allclose(c[0], (0.2, 0.1, 0.05)) and np.allclose(c[4], (0.4, 0.3, 0.2)))
check("strand_colours: halfway is halfway", np.allclose(c[3], (0.3, 0.2, 0.125)))

n = 2000
big_sizes = np.full(n, 2)
big_t = np.tile([0.0, 1.0], n)
var = SL.strand_colours(big_sizes, big_t, SL.ColourLook((0.5, 0.5, 0.5), (0.5, 0.5, 0.5), variation=0.2, seed=3))
k = var[::2, 0] / 0.5
check("variation: each strand within +-20% brightness", k.min() >= 0.8 - 1e-9 and k.max() <= 1.2 + 1e-9,
      (round(float(k.min()), 3), round(float(k.max()), 3)))
check("variation: strands differ, points of a strand don't", k.std() > 0.05 and np.allclose(var[::2], var[1::2]))
check("variation: hue kept (channels scale together)", np.allclose(var[:, 0], var[:, 1]))
grey = SL.strand_colours(big_sizes, big_t, SL.ColourLook((0.05, 0.02, 0.01), (0.05, 0.02, 0.01), variation=0.0,
                                                          greys=0.25, grey_colour=(0.6, 0.6, 0.6), seed=1))
share = np.mean(np.isclose(grey[::2, 0], 0.6))
check("greys: about that share of strands are grey", abs(share - 0.25) < 0.03, round(float(share), 3))
check("greys: a grey strand is grey root to tip", np.array_equal(np.isclose(grey[::2, 0], 0.6),
                                                                  np.isclose(grey[1::2, 0], 0.6)))
check("greys: 0 means none", not np.any(np.isclose(SL.strand_colours(
    big_sizes, big_t, SL.ColourLook((0.05, 0.02, 0.01), (0.05, 0.02, 0.01), 0.0, 0.0, (0.6, 0.6, 0.6)))[:, 0], 0.6)))
bright = SL.strand_colours(big_sizes, big_t, SL.ColourLook((0.95, 0.95, 0.95), (0.95, 0.95, 0.95), variation=0.5))
check("colours stay in 0-1 (Unreal clamps them)", bright.max() <= 1.0 and bright.min() >= 0.0)

# --- roughness
r = SL.strand_roughness(sizes, t, SL.RoughnessLook(0.2, 0.6, 0.0))
check("strand_roughness: root to tip", np.isclose(r[0], 0.2) and np.isclose(r[4], 0.6) and np.isclose(r[3], 0.4))
rv = SL.strand_roughness(big_sizes, big_t, SL.RoughnessLook(0.5, 0.5, 0.1, seed=2))
check("strand_roughness: per-strand offset within +-variation",
      rv.min() >= 0.4 - 1e-9 and rv.max() <= 0.6 + 1e-9 and rv.std() > 0.02 and np.allclose(rv[::2], rv[1::2]))
check("strand_roughness: clamped to 0-1", SL.strand_roughness(big_sizes, big_t, SL.RoughnessLook(0.98, 1.0, 0.3)).max()
      <= 1.0)

# --- clumps
guides = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0]], float)
roots = np.array([[1, 1, 0], [9, 0, 1], [0, 8, 0], [-1, 0, 0], [6, 0, 0]], float)
check("clumps_from_guides: the nearest guide root", SL.clumps_from_guides(roots, guides).tolist() == [0, 1, 2, 0, 1])
try:
    SL.nearest(roots, np.zeros((0, 3)))
    refused = False
except ValueError:
    refused = True
check("nearest: no targets is refused", refused)
rng = np.random.default_rng(0)
many = rng.random((3000, 3))
far = rng.random((200, 3))
brute = np.argmin(((many[:, None, :] - far[None, :, :]) ** 2).sum(2), axis=1)
old = SL._CHUNK
SL._CHUNK = 1000                                 # force several blocks
check("nearest: blocks give the same answer as one search", np.array_equal(SL.nearest(many, far), brute))
SL._CHUNK = old

pts = np.vstack([rng.normal(c, 0.01, (50, 3)) for c in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))])
ids = SL.clumps_by_count(pts, 4, seed=5)
groups = [set(ids[i * 50:(i + 1) * 50].tolist()) for i in range(4)]
check("clumps_by_count: four tight groups make four clumps",
      all(len(g) == 1 for g in groups) and len(set().union(*groups)) == 4, groups)
check("clumps_by_count: the same seed gives the same clumps", np.array_equal(ids, SL.clumps_by_count(pts, 4, seed=5)))
check("clumps_by_count: no more clumps than strands", len(np.unique(SL.clumps_by_count(pts[:3], 10))) == 3)
check("clump_centres: distinct strands", len(set(SL.clump_centres(pts, 30).tolist())) == 30)

check("compact_ids: IDs in 0-65535 kept", SL.compact_ids([3, 3, 900, 2]).tolist() == [3, 3, 900, 2])
check("compact_ids: large or negative IDs renumbered in order",
      SL.compact_ids([70000, 5, 70000, 99999]).tolist() == [1, 0, 1, 2]
      and SL.compact_ids([-1, 4, -1]).tolist() == [0, 1, 0])

# --- export helpers
check("to_points: per-strand values to every point of the strand",
      SL.to_points(np.array([1, 2, 3]), sizes, "CURVE").tolist() == [1, 1, 1, 1, 1, 2, 3, 3, 3])
check("to_points: per-point values unchanged", SL.to_points(np.arange(9), sizes, "POINT").tolist() == list(range(9)))

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)

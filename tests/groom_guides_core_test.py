"""Physics Guides maths (core/groom_guides.py), in plain Python: no Blender, no Epic data. Resampling and smoothing,
clumps of straight and of curly hair, one guide per clump, the nearest guides and their weights, the root area, the
guide count and the guide IDs written to the file.

python tests/groom_guides_core_test.py
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import groom_guides as G  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if not isinstance(detail, str) or detail else ''}")


def straight(root, direction, length, points):
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    return np.asarray(root, float) + np.linspace(0, length, points)[:, None] * d


def helix(root, length, points, radius, turns, phase):
    t = np.linspace(0, 1, points)
    a = 2 * np.pi * turns * t + phase
    off = np.stack([radius * np.cos(a) - radius * np.cos(phase), radius * np.sin(a) - radius * np.sin(phase),
                    -length * t], axis=1)
    return np.asarray(root, float) + off


def pack(strands):
    sizes = np.array([len(s) for s in strands])
    return sizes, np.concatenate(strands)


# --- resampling
sizes, pos = pack([np.array([[0, 0, 0], [1, 0, 0], [3, 0, 0.]]), np.array([[5, 5, 5.]]),
                   np.array([[0, 0, 0], [0, 0, 0.]])])
lines, length = G.resample(sizes, pos, 5)
check("resample: evenly along the length", np.allclose(lines[0, :, 0], [0, 0.75, 1.5, 2.25, 3.0]), lines[0, :, 0])
check("resample: lengths", np.allclose(length, [3, 0, 0]), length)
check("resample: a one-point strand stays at its root", np.allclose(lines[1], [5, 5, 5]))
check("resample: a strand of no length stays at its root", np.allclose(lines[2], 0))

# --- smoothing: a straight line stays, a helix becomes its axis, the root stays put
line = straight((0, 0, 0), (0.3, 0.1, -1), 0.2, 32)[None]
check("smooth: a straight line keeps its shape", np.allclose(G.smooth(line), line, atol=1e-12))
hx = helix((0, 0, 0), 0.3, 32, 0.01, 6, 0.0)[None]
sm = G.smooth(hx)
axis = np.array([-0.01, 0.0])            # the helix's axis passes through (x0 - r cos(phase), y0 - r sin(phase))
mid = sm[0, 8:24, :2] - axis
check("smooth: a curl becomes the line through its middle (within 20% of the curl's radius)",
      float(np.max(np.linalg.norm(mid, axis=1))) < 0.2 * 0.01, float(np.max(np.linalg.norm(mid, axis=1))))
check("smooth: the root stays where it is", np.allclose(sm[0, 0], hx[0, 0]))

# --- clumps of straight hair: four tufts at the corners of a 10 cm square
rng = np.random.default_rng(1)
centres = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0.1, 0.1, 0.]])
dirs = np.array([[0.2, 0, -1], [-0.2, 0, -1], [0, 0.3, -1], [0.1, 0.1, -1.]])
strands, truth = [], []
for c, (ctr, d) in enumerate(zip(centres, dirs)):
    for _ in range(60):
        root = ctr + np.r_[rng.normal(0, 0.006, 2), 0]
        strands.append(straight(root, d + rng.normal(0, 0.02, 3), 0.25 + rng.normal(0, 0.01), 12))
        truth.append(c)
truth = np.array(truth)
sizes, pos = pack(strands)
g = G.make_guides(sizes, pos, 4, 8)
check("straight hair: four clumps give four guides of 8 points", len(g.sizes) == 4 and set(g.sizes) == {8}
      and len(g.positions) == 32, (len(g.sizes), len(g.positions)))
pure = all(len(set(g.clump[truth == c])) == 1 for c in range(4)) and len(set(g.clump)) == 4
check("straight hair: each tuft is one clump", pure, [np.bincount(g.clump[truth == c]).tolist() for c in range(4)])
check("straight hair: each guide stands for its tuft's 60 strands", sorted(g.strands.tolist()) == [60] * 4)
roots_ok = True
groots = g.positions.reshape(4, 8, 3)[:, 0]
for k in range(4):
    member_roots = pos[np.r_[0, np.cumsum(sizes)[:-1]]][g.clump == k]
    roots_ok &= bool(np.min(np.linalg.norm(member_roots - groots[k], axis=1)) < 1e-9)
check("straight hair: each guide's root is one of its strands' roots", roots_ok)
gl = g.positions.reshape(4, 8, 3)
tips_ok = True
for k in range(4):
    c = int(np.bincount(truth[g.clump == k]).argmax())
    want_tip = centres[c] + 0.25 * dirs[c] / np.linalg.norm(dirs[c])
    tips_ok &= bool(np.linalg.norm(gl[k, -1] - want_tip) < 0.02)
check("straight hair: each guide runs through the middle of its tuft (tip within 2 cm)", tips_ok)
seg = np.linalg.norm(np.diff(gl, axis=1), axis=2)
check("straight hair: guide points evenly spaced", np.allclose(seg, seg[:, :1], rtol=0.05))
g2 = G.make_guides(sizes, pos, 4, 8)
check("the same hair gives the same guides", np.array_equal(g.positions, g2.positions))

# --- curly hair: three curly tufts, every strand with its own phase
strands, truth = [], []
for c, ctr in enumerate(np.array([[0, 0, 0], [0.08, 0, 0], [0.04, 0.07, 0.]])):
    for _ in range(50):
        root = ctr + np.r_[rng.normal(0, 0.005, 2), 0]
        strands.append(helix(root, 0.3, 40, 0.012, 5, rng.uniform(0, 2 * np.pi)))
        truth.append(c)
truth = np.array(truth)
sizes, pos = pack(strands)
g = G.make_guides(sizes, pos, 3, 16)
pure = all(len(set(g.clump[truth == c])) == 1 for c in range(3)) and len(set(g.clump)) == 3
check("curly hair: each tuft is one clump (not split by the curls' phase)", pure,
      [np.bincount(g.clump[truth == c], minlength=3).tolist() for c in range(3)])
gl = g.positions.reshape(3, 16, 3)
straightness = [float(np.linalg.norm(gl[k, -1] - gl[k, 0]) / np.sum(np.linalg.norm(np.diff(gl[k], axis=0), axis=1)))
                for k in range(3)]
check("curly hair: the guides are smooth lines down the middle (end-to-end over length > 0.95)",
      min(straightness) > 0.95, [round(v, 3) for v in straightness])

# a short stray hair in a tuft hardly pulls its guide
sizes, pos = pack([straight((0, 0, 0), (0, 0, -1), 0.3, 10) for _ in range(9)] + [straight((0, 0, 0), (1, 0, 0), 0.01, 10)])
g = G.make_guides(sizes, pos, 1, 6)
tip = g.positions[-1]
check("a short stray hair hardly pulls its guide (tip within 5 mm of the long hair's)",
      np.linalg.norm(tip - [0, 0, -0.3]) < 0.005, np.round(tip, 4))

# --- nearest guides and weights
gs, gp = pack([straight((x, 0, 0), (0, 0, -1), 0.2, 6) for x in (0.0, 0.05, 0.1, 0.3)])
hs, hp = pack([straight((0.05, 0, 0), (0, 0, -1), 0.2, 9), straight((0.06, 0, 0), (0, 0, -1), 0.2, 9),
               straight((0.29, 0, 0), (0, 0, -1), 0.2, 4)])
idx, w = G.nearest_guides(hs, hp, gs, gp)
check("weights: three guides per strand, nearest first", idx.shape == (3, 3) and idx[1, 0] == 1
      and set(idx[1, 1:].tolist()) == {0, 2} and idx[2, 0] == 3, idx.tolist())
check("weights: add up to 1 and fall with distance", np.allclose(w.sum(1), 1) and np.all(np.diff(w[1]) <= 1e-12),
      np.round(w, 3).tolist())
check("weights: a strand on a guide follows it alone", w[0, 0] == 1.0 and np.all(w[0, 1:] == 0))
idx, w = G.nearest_guides(hs, hp, *pack([straight((0, 0, 0), (0, 0, -1), 0.2, 6)]))
check("weights: one guide only: it is repeated, with all the weight", np.all(idx == 0) and np.allclose(w[:, 0], 1))

# --- root area and the guide count
pts = np.c_[rng.uniform(0, 10, (5000, 2)), np.zeros(5000)]
a = G.root_area(pts)
check("root area: random roots on 10 x 10 give about 100 (within 15%)", abs(a - 100) < 15, round(a, 1))
gx, gy = np.meshgrid(np.arange(70), np.arange(70))
grid = np.c_[gx.ravel() / 7.0, gy.ravel() / 7.0, np.zeros(gx.size)] + np.r_[rng.normal(0, 0.02, (gx.size, 2)).T,
                                                                             [np.zeros(gx.size)]].T
a = G.root_area(grid)
v = rng.normal(size=(8000, 3))
v = v[v[:, 2] > 0] / np.linalg.norm(v[v[:, 2] > 0], axis=1)[:, None] * 0.1
cap = G.root_area(v)
check("root area: evenly spread roots on 10 x 10 give about 100 (within 15%)", abs(a - 100) < 15, round(a, 1))
check("root area: roots over a half sphere of 10 cm give its 628 cm2 (within 10%)", abs(cap * 1e4 - 628.3) < 63,
      round(cap * 1e4, 1))
check("guide count: per cm2 over the area", G.guide_count(10000, 400.0, per_cm2=1.5) == 600)
check("guide count: a total", G.guide_count(10000, 400.0, total=250) == 250)
check("guide count: never more than the strands, never none", G.guide_count(30, 400.0, total=500) == 30
      and G.guide_count(30, 0.0, per_cm2=1.0) == 1 and G.guide_count(0, 10.0, total=5) == 0)

# --- IDs in the file
ids = G.file_guide_ids(np.array([[0, 1, 2], [2, 2, 0]]), 100, 3)
check("file IDs: guide index plus the guides' first groom_id, float32", ids.dtype == np.float32
      and ids.tolist() == [[100, 101, 102], [102, 102, 100]])
check("file IDs: an index past the guides means the guides changed", G.file_guide_ids(np.array([[0, 3, 1]]), 0, 3) is None)
try:
    G.file_guide_ids(np.array([[0, 0, 0]]), G.MAX_FLOAT_ID, 1)
    big = False
except ValueError:
    big = True
check("file IDs: past 16,777,216 strands float32 isn't exact: refused", big)

check("brows, lashes and peach fuzz are rarely simulated", all(G.rarely_simulated(n) for n in (
    "Eyebrows", "eyelashes_L", "Fuzz", "PeachFuzz", "vellus_hair")) and not any(G.rarely_simulated(n) for n in (
        "Hair", "Beard", "Mustache", "scalp_long")))

# --- a full-size groom in reasonable time
n, p = 60000, 16
roots = np.c_[rng.uniform(-0.1, 0.1, (n, 2)), np.zeros(n)]
t = np.linspace(0, 1, p)
big = roots[:, None, :] + t[None, :, None] * np.array([0.05, 0.0, -0.3]) + rng.normal(0, 0.002, (n, p, 3))
t0 = time.time()
g = G.make_guides(np.full(n, p), big.reshape(-1, 3), 600, 16)
t1 = time.time()
idx, w = G.nearest_guides(np.full(n, p), big.reshape(-1, 3), g.sizes, g.positions)
t2 = time.time()
check("60,000 strands: 600 guides and their weights in under a minute", len(g.sizes) > 590 and t2 - t0 < 60,
      f"{len(g.sizes)} guides, make {t1 - t0:.1f} s, weights {t2 - t1:.1f} s")

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)

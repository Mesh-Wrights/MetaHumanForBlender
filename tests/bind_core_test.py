"""Bind to Body and Bind to Garment maths (core/bind.py), in plain Python: no Blender, no Epic data.

python tests/bind_core_test.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import bind as B  # noqa: E402


def check(label, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


# barycentric: corners, centre, a degenerate triangle
a, b, c = np.array([[0.0, 0, 0]]), np.array([[1.0, 0, 0]]), np.array([[0.0, 1, 0]])
for p, want in (((0, 0, 0), (1, 0, 0)), ((1, 0, 0), (0, 1, 0)), ((0, 1, 0), (0, 0, 1)),
                ((1 / 3, 1 / 3, 0), (1 / 3, 1 / 3, 1 / 3)), ((0.5, 0.5, 0), (0, 0.5, 0.5))):
    got = B.barycentric(np.array([p], float), a, b, c)[0]
    check(f"barycentric of {p}", np.allclose(got, want), str(got))
got = B.barycentric(np.array([[0.0, 0, 0]]), a, a, a)[0]
check("degenerate triangle: equal weights", np.allclose(got, 1 / 3), str(got))

# merge: duplicates summed, zeros dropped, sorted
r, j, w = B.merge(np.array([1, 0, 1, 0]), np.array([2, 3, 2, 1]), np.array([0.25, 0.5, 0.25, 0.0]), 4)
check("merge sums duplicates and drops zeros", r.tolist() == [0, 1] and j.tolist() == [3, 2]
      and np.allclose(w, [0.5, 0.5]), f"{r} {j} {w}")

# interpolate: a point at a corner takes that corner's weights; the centre blends all three
src_j = np.array([[0, 1], [1, 2], [3, 0]])
src_w = np.array([[0.75, 0.25], [1.0, 0.0], [0.5, 0.5]])
corners = np.array([[0, 1, 2], [0, 1, 2]])
bary = np.array([[1.0, 0, 0], [1 / 3, 1 / 3, 1 / 3]])
r, j, w = B.interpolate(corners, bary, src_j, src_w, 4)
row0 = dict(zip(j[r == 0].tolist(), w[r == 0].tolist()))
row1 = dict(zip(j[r == 1].tolist(), w[r == 1].tolist()))
check("interpolate: a corner copies its weights", row0 == {0: 0.75, 1: 0.25}, str(row0))
want = {0: (0.75 + 0.5) / 3, 1: (0.25 + 1.0) / 3, 3: 0.5 / 3}
check("interpolate: the centre blends the corners", row1.keys() == want.keys()
      and all(np.isclose(row1[k], v) for k, v in want.items()), str(row1))

# band: fractions of the axis, smooth, any orientation and size
start, end = np.array([0.0, 0, 1.0]), np.array([0.0, 0, 1.2])
pts = np.array([[0, 0, 0.8], [0, 0, 0.9], [0.3, 0, 0.95], [0, 0, 1.0], [0, 0, 1.5]])
f = B.band(pts, start, end, -0.5, 0.0)
check("band: 0 below, 1 above, half way in the middle", np.allclose(f, [0, 0, 0.5, 1, 1]), str(f))
s = 1.1
f2 = B.band(pts * s, start * s, end * s, -0.5, 0.0)
check("band: scales with the character", np.allclose(f, f2))
rot = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)      # Y up instead of Z up
f3 = B.band(pts @ rot.T, start @ rot.T, end @ rot.T, -0.5, 0.0)
check("band: follows the axis, not the world's up", np.allclose(f, f3))
f4 = B.band(pts, start, end, 0.0, 0.0)
check("band: equal ends give a step", np.allclose(f4, [0, 0, 0, 1, 1]), str(f4))
try:
    B.band(pts, start, start, 0.0, 1.0)
    check("band: two ends at the same place refused", False)
except ValueError:
    check("band: two ends at the same place refused", True)

# hand_over: part of each row moves to one joint, sums kept
rows, joints, weights = np.array([0, 0, 1, 2]), np.array([1, 2, 1, 4]), np.array([0.5, 0.5, 1.0, 1.0])
r, j, w = B.hand_over(rows, joints, weights, np.array([0.0, 0.25, 1.0, 0.5]), 4, 5)
rows_ = {i: dict(zip(j[r == i].tolist(), np.round(w[r == i], 6).tolist())) for i in range(4)}
check("hand_over: amount 0 leaves a row alone", rows_[0] == {1: 0.5, 2: 0.5}, str(rows_[0]))
check("hand_over: part of a row moves", rows_[1] == {1: 0.75, 4: 0.25}, str(rows_[1]))
check("hand_over: the joint already there adds up", rows_[2] == {4: 1.0}, str(rows_[2]))
check("hand_over: a row without weights gets the joint", rows_[3] == {4: 0.5}, str(rows_[3]))

# limit: the largest weights kept, normalized, ties by joint
rows = np.array([0] * 5 + [1, 1])
joints = np.array([0, 1, 2, 3, 4, 7, 5])
weights = np.array([0.1, 0.4, 0.2, 0.2, 0.1, 0.3, 0.3])
r, j, w = B.limit(rows, joints, weights, 2)
row0 = dict(zip(j[r == 0].tolist(), np.round(w[r == 0], 6).tolist()))
row1 = dict(zip(j[r == 1].tolist(), np.round(w[r == 1], 6).tolist()))
check("limit keeps the largest, sums to 1", row0 == {1: round(0.4 / 0.6, 6), 2: round(0.2 / 0.6, 6)}, str(row0))
check("limit keeps a row under the cap whole", row1 == {5: 0.5, 7: 0.5}, str(row1))
r, j, w = B.limit(rows, joints, weights, 8)
check("limit never exceeds the cap and every row sums to 1",
      np.allclose(np.bincount(r, weights=w), 1.0) and np.bincount(r).max() <= 8)
try:
    B.limit(rows, joints, weights, 0)
    check("limit refuses a cap of 0", False)
except ValueError:
    check("limit refuses a cap of 0", True)

# normalized: each vertex's weights sum to 1, or are 0 where Blender's Armature modifier leaves the vertex alone
n = B.normalized(np.array([[0.5, 0.5], [0.05, 0.05], [0.3, 0.0], [1e-4, 0.0], [0.0, 0.0]]))
check("normalized: rows that don't add up are scaled to 1", np.allclose(n[:3], [[0.5, 0.5], [0.5, 0.5], [1.0, 0.0]]),
      str(n[:3].tolist()))
check("normalized: too little weight to move a vertex counts as none", not n[3:].any(), str(n[3:].tolist()))

# dense: back from entries to one row of slots per vertex
r, j, w = np.array([0, 0, 2]), np.array([3, 5, 1]), np.array([0.25, 0.75, 1.0])
dj, dw = B.dense(r, j, w, 4)
check("dense: each row's entries in slots, 0 elsewhere", dj.tolist() == [[3, 5], [0, 0], [1, 0], [0, 0]]
      and dw.tolist() == [[0.25, 0.75], [0, 0], [1, 0], [0, 0]], f"{dj.tolist()} {dw.tolist()}")
check("dense: no entries", B.dense(r[:0], j[:0], w[:0], 2)[1].tolist() == [[0.0], [0.0]])

# parts: joined by edges or at the same place, whatever the order of the vertices
pts = np.array([[0.0, 0, 0], [5, 0, 0], [1, 0, 0], [6, 0, 0], [1, 1, 0], [9, 9, 9]])
got = B.parts(pts, np.array([[0, 2], [4, 2], [3, 1]]))
check("parts: one number per separate part, a lone vertex apart", got[0] == got[2] == got[4] and got[1] == got[3]
      and set(got.tolist()) == {0, 1, 2}, str(got.tolist()))
split = np.array([[0.0, 0, 0], [1, 0, 0], [1, 0, 0], [2, 0, 0], [1 + 1e-6, 0, 0]])      # a seam at x = 1
got = B.parts(split, np.array([[0, 1], [2, 3]]))
check("parts: a mesh split along a seam is one part, a vertex merely close isn't in it",
      len(set(got[:4].tolist())) == 1 and got[4] != got[0], str(got.tolist()))
got = B.parts(np.array([[0.0, 0, 0], [-0.0, 0, 0]]), np.zeros((0, 2), int))
check("parts: 0 and -0 are the same place", got.tolist() == [0, 0], str(got.tolist()))
chain = np.random.default_rng(1).permutation(20000)
got = B.parts(np.arange(60000.0).reshape(-1, 3), np.stack([chain[:-1], chain[1:]], axis=1))
check("parts: a long chain in any order is one part", len(got) == 20000 and not got.any())

# middles: the bounding box's, not the mean of the vertices
got = B.middles(np.array([[0.0, 0, 0], [2, 0, 0], [0.1, 0, 0], [0.2, 0, 0], [5, 5, 5]]), np.array([0, 0, 0, 0, 1]))
check("middles: detail on one side doesn't move it", np.allclose(got, [[1, 0, 0], [5, 5, 5]]), str(got.tolist()))

# needed: a corner counts when the point is further from the opposite edge than the rounding of the points
tri = [np.repeat([p], 5, axis=0) for p in ((0.0, 0, 0), (0.02, 0, 0), (0, 0.02, 0))]
got = B.needed(np.array([[0.5, 0.5, 0.0], [0.5, 0.49999, 0.00001], [0.4996, 0.4996, 0.0008], [1.0, 0, 0],
                         [1 / 3, 1 / 3, 1 / 3]]), *tri, 2e-6)
check("needed: on an edge, or off it by a rounding, the opposite corner doesn't count; further, it does",
      got.tolist() == [[True, True, False], [True, True, False], [True, True, True], [True, False, False],
                       [True, True, True]], str(got.tolist()))
point = np.zeros((1, 3))
check("needed: every corner of a triangle without area counts", B.needed(np.full((1, 3), 1 / 3), point, point, point,
                                                                         2e-6).all())

# spread: targets take whole rows, in any order
r, j, w = np.array([0, 0, 1, 2, 2]), np.array([3, 5, 1, 0, 9]), np.array([0.25, 0.75, 1.0, 0.4, 0.6])
sr, sj, sw = B.spread(r, j, w, np.array([2, 0, 0, 1]))
check("spread: each target gets its source row's entries", sr.tolist() == [0, 0, 1, 1, 2, 2, 3]
      and sj.tolist() == [0, 9, 3, 5, 3, 5, 1] and sw.tolist() == [0.4, 0.6, 0.25, 0.75, 0.25, 0.75, 1.0],
      f"{sr.tolist()} {sj.tolist()}")

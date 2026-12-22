"""Attach Hair maths (core/hair_attach.py), in plain Python: no Blender, no Epic data. Roots, their UVs on a skin
triangle, which skin a hair grows from, and roots off the skin.

python tests/hair_attach_core_test.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import hair_attach as H  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


# --- roots: the first point of each strand
check("roots of strands of 3, 5 and 1 points", H.root_indices([3, 5, 1]).tolist() == [0, 3, 8])
check("one strand, and none", H.root_indices([4]).tolist() == [0] and H.root_indices([]).tolist() == [])

# --- transform: rotation and scale, then translation
m = np.eye(4)
m[:3, :3] = [[0, -2, 0], [2, 0, 0], [0, 0, 2]]          # 90 degrees about Z, scale 2
m[:3, 3] = [1, 2, 3]
p = H.transform(m, [[1, 0, 0], [0, 0, 1]])
check("points move by a 4x4 matrix", np.allclose(p, [[1, 4, 3], [1, 2, 5]]), str(p.tolist()))
back = H.transform(np.linalg.inv(m), p)
check("and back by its inverse", np.allclose(back, [[1, 0, 0], [0, 0, 1]]))

# --- UVs of points on triangles
tri = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
uv = np.array([[0.1, 0.2], [0.5, 0.2], [0.1, 0.6]])
pts = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1 / 3, 1 / 3, 0], [0.5, 0.5, 0], [0.25, 0.0, 0]])
got = H.root_uvs(pts, np.repeat(tri[None], len(pts), 0), np.repeat(uv[None], len(pts), 0))
want = np.array([[0.1, 0.2], [0.5, 0.2], [0.1, 0.6], uv.mean(axis=0), [0.3, 0.4], [0.2, 0.2]])
check("a corner takes its UV, the centre the mean, an edge point the blend", np.allclose(got, want, atol=1e-9),
      str(np.round(got, 4).tolist()))
# a tilted, scaled triangle: UVs follow the barycentric weights, not the positions
tri2 = np.array([[2.0, 1, 5], [2, 4, 5], [2, 1, 9]])
pt2 = tri2[0] * 0.2 + tri2[1] * 0.5 + tri2[2] * 0.3
got2 = H.root_uvs(pt2[None], tri2[None], uv[None])
check("on any triangle the UV is its corners' UVs by the point's weights",
      np.allclose(got2[0], uv[0] * 0.2 + uv[1] * 0.5 + uv[2] * 0.3))
# a seam: the same corner position has another UV in the next triangle
uv_other = np.array([[0.9, 0.2], [0.5, 0.2], [0.9, 0.6]])
got3 = H.root_uvs(np.array([[0.0, 0, 0], [0, 0, 0]]), np.repeat(tri[None], 2, 0), np.stack([uv, uv_other]))
check("across a UV seam each triangle gives its own side's UV", np.allclose(got3, [[0.1, 0.2], [0.9, 0.2]]))
check("a point just off the triangle (nearest point rounding) stays inside the triangle's UVs",
      np.allclose(H.root_uvs(np.array([[1.0000001, -1e-7, 0]]), tri[None], uv[None]), [[0.5, 0.2]], atol=1e-6))

# --- which skin a hair grows from
head = np.array([0.0, 0.0, 0.0, 0.01, 0.5])
body = np.array([0.1, 0.1, 0.1, 0.00, 0.0])
check("most roots nearer the head: the head", H.pick_surface(head, body) == H.HEAD)
check("most roots nearer the body: the body", H.pick_surface(body, head) == H.BODY)
check("a tie goes to the head", H.pick_surface([0.0, 1.0], [1.0, 0.0]) == H.HEAD)
check("no body mesh: the head; no head mesh: the body",
      H.pick_surface(head, None) == H.HEAD and H.pick_surface(None, body) == H.BODY)
check("a hair with no strands yet goes to the head", H.pick_surface(np.zeros(0), np.zeros(0)) == H.HEAD)

# --- roots off the skin
check("bounding size is the box diagonal", abs(H.size_of([[0, 0, 0], [3, 4, 0], [1, 1, 0]]) - 5.0) < 1e-12
      and H.size_of(np.zeros((0, 3))) == 0.0)
far, median = H.off_skin([0.0, 0.001, 0.002, 0.05], size=0.35)       # 1% of 35 cm = 3.5 mm
check("one root in four past 1% of the size", abs(far - 0.25) < 1e-12 and abs(median - 0.0015) < 1e-12,
      f"{far}, {median}")
check("on the skin: none off", H.off_skin(np.zeros(10), 0.35) == (0.0, 0.0))
check("no roots: nothing off", H.off_skin([], 0.35) == (0.0, 0.0))
check("the same hair in centimetres gives the same share", H.off_skin([0.0, 0.1, 0.2, 5.0], 35.0)[0] == far)

print(f"\n{sum(results)} passed, {len(results) - sum(results)} failed")
sys.exit(0 if all(results) else 1)

"""Layer Check maths (core/layers.py), without Blender.

python tests/layers_core_test.py

On an open tube (a sleeve, 10 mm in radius, open at both ends, its faces facing out, its vertices split
along one seam as an imported garment's are): points inside are under it, points outside poke out, points past its
ends are uncovered, unless they lie beside the rim. The seam is welded; the tube turned inside out says so; the other
way round (`under=False`) flips the sign and the normal; Push Out's step (core/pushout.trail) takes a point poking out
back under the tube by the gap; the report and the colours.
The nearest points come from a brute-force search here, in place of Blender's BVH tree.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.dna / mfb.core without Blender)
from mfb.core import layers as L  # noqa: E402
from mfb.core import penetration as P  # noqa: E402
from mfb.core import pushout as U  # noqa: E402

fails = 0
R, TOP, N = 10.0, 40.0, 32          # the tube: radius and length in mm, segments around


def check(label, cond, detail=""):
    global fails
    fails += not cond
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def closest_on_triangle(p, a, b, c):
    """Ericson's closest point on triangle abc to p."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = ab @ ap, ac @ ap
    if d1 <= 0 and d2 <= 0:
        return a
    bp = p - b
    d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return a + d1 / (d1 - d3) * ab
    cp = p - c
    d5, d6 = ab @ cp, ac @ cp
    if d6 >= 0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return a + d2 / (d2 - d6) * ac
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        return b + (d4 - d3) / ((d4 - d3) + (d5 - d6)) * (c - b)
    den = 1.0 / (va + vb + vc)
    return a + ab * vb * den + ac * vc * den


def query(cover, points):
    """(nearest points, their triangles) by brute force."""
    q, ti = [], []
    tp = cover.points[cover.tris]
    for p in np.asarray(points, float).reshape(-1, 3):
        cands = [closest_on_triangle(p, *t) for t in tp]
        d = [np.linalg.norm(p - c) for c in cands]
        i = int(np.argmin(d))
        q.append(cands[i])
        ti.append(i)
    return np.array(q), np.array(ti)


def measure(cover, points, normals=False):
    q, ti = query(cover, points)
    return cover.classify(points, q, ti, 1.0, normals=normals)


def tube(inside_out=False, rings=5):
    """An open tube along z, its vertices split along the seam at angle 0 (column N repeats column 0)."""
    pts = [(R * np.cos(2 * np.pi * i / N), R * np.sin(2 * np.pi * i / N), TOP * j / (rings - 1))
           for j in range(rings) for i in range(N + 1)]
    vid = lambda i, j: j * (N + 1) + i        # noqa: E731
    tris = []
    for j in range(rings - 1):
        for i in range(N):
            a, b, c, d = vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)
            tris += [(a, b, c), (a, c, d)]
    tris = np.array(tris)
    if inside_out:
        tris = tris[:, ::-1]
    return np.array(pts, float), tris


def at(r, z, angle=np.pi / N):
    """A point at radius r and height z, half way across a face."""
    return np.array([r * np.cos(angle), r * np.sin(angle), z])


flat = R * np.cos(np.pi / N)          # the faces' distance from the axis, half way across one
pts, tris = tube()
cover = L.Cover(pts, tris, L.WELD_MM)
check("the split seam is welded: the tube's only open edges are its two rims",
      cover.edges.sum() == 2 * N, f"{cover.edges.sum()} open edges")
seamless = P.Skin(pts, tris, np.zeros(len(pts), int), L.WELD_MM)
check("... where the Penetration Report's skin (one mesh) keeps it open", seamless.edges.sum() == 2 * N + 2 * 4,
      f"{seamless.edges.sum()}")

inside, outside = at(8.0, 20.0), at(12.0, 20.0)
s, unc = measure(cover, [inside, outside])
check("a point inside the tube is under it, by its distance", abs(s[0] - (flat - 8.0)) < 1e-6 and not unc[0],
      f"{s[0]:.3f}")
check("a point outside pokes out, negative", abs(s[1] - (flat - 12.0)) < 1e-6 and not unc[1], f"{s[1]:.3f}")
check("poking: only the one outside", list(L.poking(s, unc)) == [False, True])

on_seam = np.array([8.0, 0.0, 20.0])
s, unc = measure(cover, [on_seam, [12.0, 0.0, 20.0]])
check("by the welded seam, inside is under and outside pokes out", s[0] > 1.5 and s[1] < -1.5 and not unc.any(),
      f"{s}, {unc}")

past = [at(9.0, TOP + 5.0), at(9.0, -5.0), at(3.0, TOP + 10.0)]
s, unc = measure(cover, past)
check("points past the tube's ends are uncovered, never poking", unc.all() and not L.poking(s, unc).any(),
      f"{s}, {unc}")
s, unc = measure(cover, [at(3.0, TOP + 1.0)])
check("a point just past the end, near the axis, lies beside the rim's inside: under, not poking",
      not unc[0] and s[0] > 6.0, f"{s}, {unc}")
beside = [at(12.0, TOP + 0.5), at(8.0, TOP + 0.5), at(12.0, TOP + 1.9)]
s, unc = measure(cover, beside)
check("points beside the rim (within 45 degrees of its face's normal) count: out pokes, in is under",
      not unc.any() and s[0] < -1.5 and s[1] > 1.5 and s[2] < -1.5, f"{s}, {unc}")
s, unc = measure(cover, [at(12.0, TOP + 2.5)])
check("... and past 45 degrees, uncovered", unc.all(), f"{s}, {unc}")

s, unc, n = measure(cover, [inside, outside], normals=True)
check("the normals point to the positive side: inward, under the outer garment",
      n[0] @ np.array([np.cos(np.pi / N), np.sin(np.pi / N), 0]) < -0.99 and n[1][0] < -0.9, f"{n}")
over = L.Cover(pts, tris, L.WELD_MM, under=False)
s2, unc2, n2 = measure(over, [inside, outside], normals=True)
check("the other way round (Move: Outer), the sign and the normal flip", np.allclose(s2, -s)
      and np.allclose(n2, -n) and np.array_equal(unc2, unc), f"{s2}")

# --- inside out: most covered points poke out
rng = np.random.default_rng(3)
ang = rng.uniform(0, 2 * np.pi, 60)
sleeve = np.stack([8.5 * np.cos(ang), 8.5 * np.sin(ang), rng.uniform(5, 35, 60)], axis=1)
s, unc = measure(cover, sleeve)
bad, out, cov = L.inside_out(s, unc)
check("an inner sleeve inside the tube: not inside out", not bad and out == 0 and cov == 60, f"{out}/{cov}")
flipped = L.Cover(*tube(inside_out=True), L.WELD_MM)
s, unc = measure(flipped, sleeve)
bad, out, cov = L.inside_out(s, unc)
check("the tube turned inside out: every covered vertex pokes out, and it says so", bad and out == cov == 60,
      f"{out}/{cov}")
bad, *_ = L.inside_out(s[:10], unc[:10])
check("... but not from fewer than MIN_COVERED vertices", not bad)
bad, *_ = L.inside_out(np.r_[s[:20], -s[20:]], unc)
check("... nor from a third of them", not bad)

# --- Push Out's step against the tube: a point poking out goes back under it by the gap
q = lambda p: measure(cover, p, normals=True)      # noqa: E731
cand, clear, valid = U.trail(np.array([outside, at(11.0, 10.0)]), q, 1.0, 1.0)
last = np.array([clear[i][valid[i]][-1] for i in range(2)])
ends = np.array([cand[i][valid[i]][-1] for i in range(2)])
check("Push Out's moves take points poking out back under the tube by the gap", (last >= 1.0 - U.TOL_MM).all()
      and (np.linalg.norm(ends[:, :2], axis=1) < flat - 0.9).all(), f"clearance {last}")

# --- the report and the colours
tally = P.Tally()
s, unc = measure(cover, [inside, outside, at(9.0, TOP + 5.0)])
tally.add("Shirt", 7, s, unc, np.array([inside, outside, at(9.0, TOP + 5.0)]), {4})
r = L.summary("Jacket", ["Shirt"], "1-10", tally, True, 3.0)
check("the report: counts, the furthest vertex and its frame", r["outer"] == "Jacket" and r["inner"] == "Shirt"
      and r["vertices"] == 3 and r["poking"] == 1 and r["uncovered"] == 1 and r["worst_vertex"] == 1
      and r["worst_frame"] == 7 and abs(r["max_depth_mm"] - (12.0 - flat)) < 1e-6 and r["crossing_faces"] == 1,
      str(r))
none = P.Tally()
none.add("Shirt", None, s[:1], unc[:1], np.array([inside]))
r = L.summary("Jacket", ["Shirt"], "3", none, False, 3.0)
check("nothing poking: no worst vertex, no crossing count", r["poking"] == 0 and "worst_vertex" not in r
      and "crossing_faces" not in r, str(r))
c = L.ramp(s, unc, 5.0)
check("colours: grey-blue under, yellow to red poking out, light grey uncovered",
      np.allclose(c[0, :3], (0.3, 0.4, 0.55)) and c[1, 0] == 1.0 and 0.0 < c[1, 1] < 0.9
      and np.allclose(c[2, :3], 0.75) and c.dtype == np.float32, str(c))

print(f"\n{'ALL PASSED' if not fails else f'{fails} FAILED'}")
sys.exit(1 if fails else 0)

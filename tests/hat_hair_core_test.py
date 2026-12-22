"""Hat Hair maths (core/hat_hair.py), in plain Python: no Blender, no Epic data.

python tests/hat_hair_core_test.py

A round head (a UV sphere, 10 cm) under a cap (part of a sphere 15 mm out, open below 70 degrees from the top), and
hair on it: short strands straight up from the crown, long strands that go out over the side, under the brim and
down, and strands under the chin the cap never covers. Checks: the press keeps the layers and stays under the
ceiling; the fade and the slide; under the cap every point ends under it, above the scalp, roots where they were;
hair the cap doesn't reach doesn't move; strands keep their length (Shorten 0) or lose what they may; the hidden
strands are the ones wholly under the cap.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import hat_hair as H  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail != '' else ''}")


# ---------------------------------------------------------------- a round head, and a cap over it (metres)

R, RH, BRIM_DEG = 0.1, 0.115, 70.0
MM = 1000.0                                    # mm per unit


def uv_sphere(r, rings=32, segs=64):
    verts = [(0.0, 0.0, r)]
    for i in range(1, rings):
        th = np.pi * i / rings
        for j in range(segs):
            ph = 2 * np.pi * j / segs
            verts.append((r * np.sin(th) * np.cos(ph), r * np.sin(th) * np.sin(ph), r * np.cos(th)))
    verts.append((0.0, 0.0, -r))
    v = np.array(verts)
    tris = []
    for j in range(segs):
        tris.append((0, 1 + j, 1 + (j + 1) % segs))
    for i in range(rings - 2):
        a, b = 1 + i * segs, 1 + (i + 1) * segs
        for j in range(segs):
            j2 = (j + 1) % segs
            tris += [(a + j, b + j, b + j2), (a + j, b + j2, a + j2)]
    last = len(v) - 1
    base = 1 + (rings - 2) * segs
    for j in range(segs):
        tris.append((base + j, last, base + (j + 1) % segs))
    return v, np.array(tris)


pts, tris = uv_sphere(R)
nrm = H.vertex_normals(pts, tris)
check("the sphere's normals point out", ((nrm * pts).sum(1) > 0).all())
check("outward: a sphere wound inward is turned back, one wound outward is kept",
      np.array_equal(H.outward(pts, tris[:, ::-1]), tris) and np.array_equal(H.outward(pts, tris), tris))
zb = RH * np.cos(np.radians(BRIM_DEG))


def cap_room(points, normals):
    """Along each normal from its point: the distance to the cap (the sphere RH above zb), inf where it misses."""
    b = (points * normals).sum(1)
    t = -b + np.sqrt(b * b - (points * points).sum(1) + RH * RH)
    z = (points + t[:, None] * normals)[:, 2]
    return np.where(z > zb, t, np.inf)


scalp = H.Scalp(pts, tris)
covered = np.isfinite(cap_room(pts, nrm))
check("the cap covers the top of the head, not the chin", covered[0] and not covered[-1]
      and 0.2 < covered.mean() < 0.5, f"{covered.mean():.2f} of the vertices")

# nearest point on the mesh: the nearest vertex's triangles, each tried
corner_tris = [[] for _ in pts]
for t, tri in enumerate(tris):
    for v in tri:
        corner_tris[v].append(t)
width = max(len(c) for c in corner_tris)
around = np.array([c + [c[0]] * (width - len(c)) for c in corner_tris])


def closest_on_triangles(p, a, b, c):
    """Closest points on triangles abc to points p, all (N, 3) (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = p - b
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = p - c
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    den = np.where(va + vb + vc != 0, va + vb + vc, 1.0)
    v, w = vb / den, vc / den
    out = a + ab * v[..., None] + ac * w[..., None]
    sel = [(d1 <= 0) & (d2 <= 0), (d3 >= 0) & (d4 <= d3), (d6 >= 0) & (d5 <= d6)]
    out = np.where(sel[0][..., None], a, out)
    out = np.where((~sel[0] & sel[1])[..., None], b, out)
    out = np.where((~sel[0] & ~sel[1] & sel[2])[..., None], c, out)
    e_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0) & ~sel[0] & ~sel[1] & ~sel[2]
    t = d1 / np.where(d1 - d3 != 0, d1 - d3, 1.0)
    out = np.where(e_ab[..., None], a + ab * t[..., None], out)
    e_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0) & ~sel[0] & ~sel[1] & ~sel[2] & ~e_ab
    t = d2 / np.where(d2 - d6 != 0, d2 - d6, 1.0)
    out = np.where(e_ac[..., None], a + ac * t[..., None], out)
    e_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0) & ~sel[0] & ~sel[1] & ~sel[2] & ~e_ab & ~e_ac
    t = (d4 - d3) / np.where((d4 - d3) + (d5 - d6) != 0, (d4 - d3) + (d5 - d6), 1.0)
    return np.where(e_bc[..., None], b + (c - b) * t[..., None], out)


calls = []


def query(p):
    calls.append(len(p))
    p = np.asarray(p, np.float64)
    near_v = np.empty(len(p), np.int64)
    for i in range(0, len(p), 2000):
        d = ((p[i:i + 2000, None] - pts[None]) ** 2).sum(-1)
        near_v[i:i + 2000] = d.argmin(1)
    cand = around[near_v]                                           # (N, K)
    tri = tris[cand]
    q = closest_on_triangles(p[:, None], pts[tri[..., 0]], pts[tri[..., 1]], pts[tri[..., 2]])
    k = ((q - p[:, None]) ** 2).sum(-1).argmin(1)
    rows = np.arange(len(p))
    return q[rows, k], cand[rows, k]


# ---------------------------------------------------------------- the press, the fade, the slide

h = np.linspace(-0.002, 0.05, 400)
c = 0.01
ph = H.press(h, c)
check("press: kept up to half the ceiling, below it after, rising all the way", np.array_equal(ph[h <= c / 2],
      h[h <= c / 2]) and (ph < c).all() and (np.diff(ph) > 0).all())
check("press: smooth at the knee (the slope is 1 on both sides)", abs((H.press(c / 2 + 1e-7, c) - c / 2) / 1e-7 - 1)
      < 1e-3)
check("press: a ceiling at or under the scalp takes every height above it to 0, and leaves those under it",
      np.array_equal(H.press(np.array([0.003, -0.001]), -0.002), [0.0, -0.001]))

sizes = np.array([4, 3])
line = np.array([[0, 0, z] for z in (0, 1, 2, 3)] + [[1, 0, z] for z in (0, 1, 2)], float)
moves = np.zeros_like(line)
moves[1] = (1, 0, 0)
anchored = np.array([0, 1, 0, 0, 0, 0, 0], bool)
f = H.fade(moves, anchored, sizes, H.arcs(line, sizes), bend=2.0)
check("fade: the anchored move kept, half along at half the bend, none at the bend, none on another strand",
      np.allclose(f[1], (1, 0, 0)) and np.allclose(f[2], (0.5, 0, 0)) and np.allclose(f[3], 0)
      and not f[4:].any() and not f[0].any())
check("arcs and lengths", np.allclose(H.arcs(line, sizes), [0, 1, 2, 3, 0, 1, 2])
      and np.allclose(H.lengths(line, sizes), [3, 2]))

bent = np.array([[0, 0, 0], [0, 0, 0.5], [0, 0, 1.0], [0, 0, 1.5]], float)        # half as long as it was
arc0, len0 = np.array([0.0, 1, 2, 3]), np.array([3.0])
sl = H.slide(bent, [4], arc0, len0, [True], 0.0)
check("slide: a free tip gets the length back past it, each point at its own length",
      np.allclose(sl[:, 2], [0, 1, 2, 3]))
sl = H.slide(bent, [4], arc0, len0, [False], 0.0)
check("slide: a tip under the hat can't: the strand keeps its shape, its spacing scaled to fit",
      np.allclose(sl, bent))
sl = H.slide(bent, [4], arc0, len0, [True], 0.25)
check("slide: Shorten 25% gives back all but a quarter of the length", np.isclose(H.lengths(sl, [4])[0], 2.25))

# ---------------------------------------------------------------- hair on the round head


def on_sphere(theta_deg, phi_deg, r=R):
    th, ph_ = np.radians(theta_deg), np.radians(phi_deg)
    return r * np.array([np.sin(th) * np.cos(ph_), np.sin(th) * np.sin(ph_), np.cos(th)])


strands, kinds = [], []
for th in (5, 20, 35, 50):                      # short hair straight up from the crown: 3 cm, 12 points
    for phi in range(0, 360, 30):
        d = on_sphere(th, phi) / R
        strands.append([on_sphere(th, phi) + d * t for t in np.linspace(0, 0.03, 12)])
        kinds.append("crown")
for phi in range(0, 360, 20):                   # long hair: out 3 cm over the side, then 15 cm straight down
    root = on_sphere(55, phi)
    d = root / R
    top = root + d * 0.03
    pts_ = [root + d * t for t in np.linspace(0, 0.03, 6)[:-1]]
    pts_ += [top + np.array([0, 0, -z]) for z in np.linspace(0, 0.15, 25)]
    strands.append(pts_)
    kinds.append("long")
for phi in range(0, 360, 45):                   # under the chin: 2 cm, the cap never reaches
    root = on_sphere(150, phi)
    strands.append([root + root / R * t for t in np.linspace(0, 0.02, 8)])
    kinds.append("chin")
sizes = np.array([len(s_) for s_ in strands])
p0 = np.concatenate([np.array(s_) for s_ in strands])
kinds = np.array(kinds)
sid = H.strand_of(sizes)
root = H.starts(sizes)
GAP = 1.0
res = H.flatten(p0, sizes, query, cap_room, scalp, MM, H.Options(gap_mm=GAP))
q = res.points
r1 = np.linalg.norm(q, axis=1)
place = H.measure(q, query, cap_room, scalp, MM)
under = place.under
ceiling = place.room - GAP / MM
check("no point is lost or made: the same strands, the same counts, no NaN", q.shape == p0.shape
      and np.isfinite(q).all())
check("roots stay where they were", np.array_equal(q[root], p0[root]))
over = (place.height - ceiling)[under] * MM
check("under the cap, every point is at least the gap under it (as measured from the scalp)", (over <= 1e-6).all(),
      f"highest {over.max():+.3f} mm against the ceiling")
check("... and as the round cap says: no point under it is farther out than 115 mm less the gap", (r1[q[:, 2] > zb + 0.002]
      <= RH - GAP / MM + 2e-4).all(), f"farthest {1000 * r1[q[:, 2] > zb + 0.002].max():.3f} mm")
tips_on = np.ones(len(q), bool)
tips_on[root] = False                          # roots lie on the sphere, a little above its flat triangles
check("every point but the roots stays at least 0.2 mm above the scalp", (place.height[tips_on] >= H.SCALP_MM / MM
      - 1e-6).all(), f"lowest {1000 * place.height[tips_on].min():.3f} mm")
chin = kinds[sid] == "chin"
check("hair under the chin doesn't move at all", np.array_equal(q[chin], p0[chin]))
check("every crown and long strand is pressed, none under the chin", res.pressed[kinds != "chin"].all()
      and not res.pressed[kinds == "chin"].any())
before, after = H.lengths(p0, sizes), H.lengths(q, sizes)
long_ = kinds == "long"
check("long strands keep their length (Shorten 0): the length comes out under the brim",
      np.allclose(after[long_], before[long_], rtol=0.01), f"{100 * res.shortened[long_].max():.2f}% shorter at most")
crown = kinds == "crown"
check("crown strands, tips under the cap, come out shorter: the result says by how much",
      (res.shortened[crown] > 0.1).all() and np.allclose(res.shortened, 1 - after / before))
check("the crown strands are hidden under the cap, the long and chin ones aren't", res.hidden[crown].all()
      and not res.hidden[~crown].any(), f"{res.hidden.sum()} hidden")
seg = np.linalg.norm(np.diff(q, axis=0), axis=1)[np.diff(sid) == 0]
check("no segment of no length", (seg > 1e-6).all(), f"shortest {seg.min() * 1000:.4f} mm")
mono = all((np.diff(place.height[sid == k]) > 0).all() for k in np.flatnonzero(crown))
check("crown strands still rise from the scalp point after point: the layers are kept", mono)
tail = long_[sid] & (p0[:, 2] < -0.05)
low = np.linalg.norm((q - p0)[tail][:, :2], axis=1)
check("long hair falls as it did far below the brim: it hangs straight down, as far out from the head",
      (low < 1e-3).all() and np.allclose(np.diff(q[tail][:, :2], axis=0)[np.diff(sid[tail]) == 0], 0, atol=1e-9),
      f"moved sideways by up to {low.max() * 1000:.3f} mm")
check("a long strand slides out: its tip hangs lower than it did", (q[root[long_] + sizes[long_] - 1, 2]
      < p0[root[long_] + sizes[long_] - 1, 2] - 0.005).all())
check("no point is reported through the cap", not res.through.any() and not res.notes)

res2 = H.flatten(p0, sizes, query, cap_room, scalp, MM, H.Options(gap_mm=GAP, shorten=1.0))
check("Shorten 100%: long strands keep the shape pressed, shorter, tips where they were", (res2.shortened[long_]
      > 0.005).all() and np.allclose(res2.points[root[long_] + sizes[long_] - 1],
                                     p0[root[long_] + sizes[long_] - 1], atol=1e-9))
res3 = H.flatten(p0, sizes, query, cap_room, scalp, MM, H.Options(gap_mm=5.0))
place3 = H.measure(res3.points, query, cap_room, scalp, MM)
u3 = place3.under
check("a bigger gap presses lower", (place3.height[u3] <= place3.room[u3] - 0.005 + 1e-6).all()
      and np.linalg.norm(res3.points[crown[sid]], axis=1).max() < r1[crown[sid]].max())

# a cap sitting on the scalp: the scalp wins, and the points left through it are counted
def tight(q_, n_):
    return np.where(np.isfinite(cap_room(q_, n_)), 0.0001, np.inf)


res4 = H.flatten(p0, sizes, query, tight, scalp, MM, H.Options(gap_mm=GAP))
p4 = H.measure(res4.points, query, tight, scalp, MM)
check("a cap on the scalp: the hair lies on the scalp, never under it, and the points through it are counted",
      res4.through.any() and (p4.height[tips_on] >= H.SCALP_MM / MM - 1e-6).all() and "through the hat" in res4.notes[0],
      res4.notes)

# a hood: down to the neck all round, open at the face
HOOD = np.cos(np.radians(130.0))


def hood_room(points, normals):
    b = (points * normals).sum(1)
    t = -b + np.sqrt(b * b - (points * points).sum(1) + RH * RH)
    hit = points + t[:, None] * normals
    face = (hit[:, 0] > 0.6 * RH) & (np.abs(hit[:, 2]) < 0.6 * RH)
    return np.where((hit[:, 2] > HOOD * RH) & ~face, t, np.inf)


res5 = H.flatten(p0, sizes, query, hood_room, scalp, MM, H.Options(gap_mm=GAP))
p5 = H.measure(res5.points, query, hood_room, scalp, MM)
u5 = p5.under
hooded = np.isfinite(hood_room(pts, nrm))
back = long_[sid] & (p0[:, 0] < -0.03) & (p0[:, 2] < -0.02)          # long hair down the back of the neck
check("a hood: under it everywhere, down the neck too; the long hair at the back of the neck is pressed in",
      ((p5.height - p5.room)[u5] <= -GAP / MM + 1e-6).all() and u5[back].all()
      and (np.linalg.norm(res5.points[back][:, :2], axis=1) < np.linalg.norm(p0[back][:, :2], axis=1)).all())
face = (pts[:, 0] > 0.7 * R) & (np.abs(pts[:, 2]) < 0.4 * R)
check("a hood: the skin at its face opening has no room, the back of the neck has", face.sum() > 10
      and not hooded[face].any() and hooded[(pts[:, 2] < -0.5 * R) & (pts[:, 2] > -0.6 * R) & (pts[:, 0] < 0)].all())

# a hat too far out along the skin's normal is not over it
far = H.measure(p0[:5], query, lambda q_, n_: np.array([0.1, 0.5, np.inf, 0.2999, 0.3001]), scalp, MM)
check("a hat farther than 300 mm along the skin's normal is not over it", np.array_equal(far.under,
      [True, False, False, True, False]))
empty = H.flatten(np.zeros((0, 3)), np.zeros(0, np.int64), query, cap_room, scalp, MM)
check("no hair: nothing to do, no error", empty.points.shape == (0, 3) and not len(empty.hidden))

print(f"{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)

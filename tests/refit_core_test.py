"""Garment Refit maths (core/refit.py), without Blender.

python tests/refit_core_test.py

On surfaces whose answers are known: the nearest point of a triangle against an independent search, the turn of a
triangle, the transfer alone on a sheet bent into a cylinder (the offsets keep their length to 0.001 mm and point to
the side the surface turned to), a sphere onto itself (no point moves by more than 0.001 mm), onto itself in
centimetres, and onto itself widened by 20 %; the smoothing of the moves (none on the skin, a step spread out, split
seams kept closed; its series against exp(-t x), and the flow against a step-by-step one; a spread that grows with
Smooth Over and doesn't depend on how fine the mesh is), rigid parts and the stretch of the edges. The nearest
triangles come from a brute-force search here, in place of Blender's BVH tree. Lengths are in metres unless said
otherwise.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.dna / mfb.core without Blender)
from mfb.core import refit as R  # noqa: E402

fails = 0
MM = 1000.0                                             # mm per metre
rng = np.random.default_rng(71)


def check(label, cond, detail=""):
    global fails
    fails += not cond
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def segment(p, a, b):
    t = np.clip((p - a) @ (b - a) / max((b - a) @ (b - a), 1e-300), 0.0, 1.0)
    return a + t * (b - a)


def nearest_on_triangle(p, a, b, c):
    """An independent nearest point: the projection on the plane when it falls inside, else the nearest of the three
    edges."""
    n = np.cross(b - a, c - a)
    q = p - (p - a) @ n / (n @ n) * n
    inside = all(np.cross(y - x, q - x) @ n >= 0 for x, y in ((a, b), (b, c), (c, a)))
    if inside:
        return q
    return min((segment(p, x, y) for x, y in ((a, b), (b, c), (c, a))), key=lambda s: np.linalg.norm(p - s))


def nearest_triangles(points, verts, tris):
    """The nearest triangle to each point, by trying them all."""
    t = verts[tris]
    out = []
    for p in points:
        q, _ = R.closest_points(np.repeat(p[None], len(t), 0), t[:, 0], t[:, 1], t[:, 2])
        out.append(int(np.argmin(np.linalg.norm(q - p, axis=1))))
    return np.array(out)


def grid(nx, ny, size):
    """A flat sheet of quads cut into triangles, in z = 0, centred on the origin."""
    xs, ys = np.linspace(-size, size, nx), np.linspace(-size, size, ny)
    verts = np.array([(x, y, 0.0) for x in xs for y in ys])
    tris = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a, b, c, d = i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1
            tris += [(a, b, c), (a, c, d)]
    return verts, np.array(tris)


def sphere(rings=12, sides=16, radius=0.1):
    """A closed UV sphere, wound outwards."""
    verts = [(0.0, 0.0, radius)]
    for r in range(1, rings):
        th = np.pi * r / rings
        verts += [(radius * np.sin(th) * np.cos(2 * np.pi * s / sides), radius * np.sin(th) * np.sin(2 * np.pi * s / sides),
                   radius * np.cos(th)) for s in range(sides)]
    verts.append((0.0, 0.0, -radius))
    bottom, tris = len(verts) - 1, []
    ring = lambda r, s: 1 + (r - 1) * sides + s % sides         # noqa: E731
    for s in range(sides):
        tris.append((0, ring(1, s), ring(1, s + 1)))
        tris.append((bottom, ring(rings - 1, s + 1), ring(rings - 1, s)))
    for r in range(1, rings - 1):
        for s in range(sides):
            tris += [(ring(r, s), ring(r + 1, s), ring(r + 1, s + 1)), (ring(r, s), ring(r + 1, s + 1), ring(r, s + 1))]
    return np.array(verts), np.array(tris)


# ---------------------------------------------------------------- the nearest point of a triangle
tri = rng.normal(size=(400, 3, 3))
pts = rng.normal(size=(400, 3)) * 2.0
q, bary = R.closest_points(pts, tri[:, 0], tri[:, 1], tri[:, 2])
want = np.array([nearest_on_triangle(p, *t) for p, t in zip(pts, tri)])
check("the nearest point of a triangle is the independent search's", np.abs(q - want).max() < 1e-9,
      f"{np.abs(q - want).max():.2e}")
check("its barycentric weights are in [0, 1], sum to 1 and give the point",
      bary.min() >= -1e-12 and np.abs(bary.sum(1) - 1).max() < 1e-12
      and np.abs(np.einsum("nk,nki->ni", bary, tri) - q).max() < 1e-12)
flat = np.array([[[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[1, 1, 1], [1, 1, 1], [1, 1, 1]]], float)
q, bary = R.closest_points(np.array([[1.5, 1, 0], [0, 0, 0]], float), flat[:, 0], flat[:, 1], flat[:, 2])
check("a triangle without area gives a point on it", np.allclose(q, [[1.5, 0, 0], [1, 1, 1]])
      and np.isfinite(bary).all())
pts = rng.normal(size=(200, 3)) * 2.0
worst = 0.0
for corners in ([[0, 0, 0], [0, 0, 0], [2, 0, 0]], [[0, 0, 0], [2, 0, 0], [0, 0, 0]], [[2, 0, 0], [0, 0, 0], [0, 0, 0]],
                [[0, 0, 0], [2, 0, 0], [1, 0, 0]], [[0, 0, 0], [2, 1, 0], [2, 1, 0]]):
    c3 = np.array(corners, float)
    q, bary = R.closest_points(pts, *(np.broadcast_to(c, pts.shape) for c in c3))
    t = np.linspace(0.0, 1.0, 20001)[:, None]                    # the independent search: along every edge
    line = np.concatenate([c3[i] + t * (c3[(i + 1) % 3] - c3[i]) for i in range(3)])
    want = line[np.argmin(np.linalg.norm(pts[:, None] - line[None], axis=2), axis=1)]
    worst = max(worst, float(np.abs(np.linalg.norm(pts - q, axis=1) - np.linalg.norm(pts - want, axis=1)).max()),
                float(np.abs(bary @ c3 - q).max()))
check("a triangle with two corners at one place, in every order, or with its corners in a line: the nearest point of "
      "its edges", worst < 1e-6, f"{worst:.2e}")

# ---------------------------------------------------------------- the turn of a triangle
axis = rng.normal(size=(50, 3))
axis /= np.linalg.norm(axis, axis=1, keepdims=True)
angle = rng.uniform(-np.pi, np.pi, 50)
K = np.zeros((50, 3, 3))
K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
K -= np.swapaxes(K, 1, 2)
turn = np.eye(3) + np.sin(angle)[:, None, None] * K + (1 - np.cos(angle))[:, None, None] * (K @ K)
tri = rng.normal(size=(50, 3, 3))
moved = np.einsum("nij,nkj->nki", turn, tri) + rng.normal(size=(50, 1, 3))
got = R.rotations(tri, moved)
check("a triangle turned and moved: its turn is found", np.abs(got - turn).max() < 1e-9, f"{np.abs(got - turn).max():.2e}")
stretched = tri * np.array([1.5, 1.0, 0.7])                  # not a rigid move: the normal still turns to the other's
got = R.rotations(tri, stretched)
n0 = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
n1 = np.cross(stretched[:, 1] - stretched[:, 0], stretched[:, 2] - stretched[:, 0])
unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)   # noqa: E731
check("stretched, the turn takes the normal to the other triangle's, and is a rotation",
      np.abs(np.einsum("nij,nj->ni", got, unit(n0)) - unit(n1)).max() < 1e-9
      and np.abs(np.linalg.det(got) - 1).max() < 1e-12)
check("a triangle without area has no turn", np.allclose(R.rotations(flat[:1], flat[:1] * 2 + 1), np.eye(3)))

# ---------------------------------------------------------------- a sheet bent into a cylinder, alone (no smoothing)
verts, tris = grid(41, 9, 0.2)
radius = 0.15
theta = verts[:, 0] / radius                                   # the sheet rolled up around the axis y, at z = radius
bent = np.stack([radius * np.sin(theta), verts[:, 1], radius - radius * np.cos(theta)], axis=1)
points = rng.uniform([-0.18, -0.18, 0.0], [0.18, 0.18, 0.0], (300, 3)) + [0.0, 0.0, 0.005]    # 5 mm above
ti = nearest_triangles(points, verts, tris)
new, dist = R.transfer(points, ti, tris, verts, bent)
foot = np.einsum("nk,nki->ni", R.closest_points(points, *(verts[tris[ti]][:, k] for k in range(3)))[1], bent[tris[ti]])
offset = new - foot
check("bent sheet: the distances from the sheet are 5 mm", np.abs(dist * MM - 5.0).max() < 1e-9)
check("bent sheet: each offset keeps its length to 0.001 mm", np.abs(np.linalg.norm(offset, axis=1) * MM - 5.0).max() < 1e-3,
      f"{np.abs(np.linalg.norm(offset, axis=1) * MM - 5.0).max():.2e} mm")
face_n = unit(np.cross(bent[tris[ti]][:, 1] - bent[tris[ti]][:, 0], bent[tris[ti]][:, 2] - bent[tris[ti]][:, 0]))
check("bent sheet: each offset points along its triangle's new normal, to the side it turned to",
      np.abs(unit(offset) - face_n).max() < 1e-9 and (offset[:, 0] * points[:, 0] < 0).mean() > 0.95,
      f"{np.abs(unit(offset) - face_n).max():.2e}")

# ---------------------------------------------------------------- a sphere onto itself, in metres and in centimetres
verts, tris = sphere()
dirs = unit(rng.normal(size=(400, 3)))
points = dirs * rng.uniform(0.08, 0.13, (400, 1))              # inside and outside, up to 3 cm from the skin
ti = nearest_triangles(points, verts, tris)
new, dist = R.transfer(points, ti, tris, verts, verts)
check("A onto A: no point moves by more than 0.001 mm", np.abs(new - points).max() * MM < 1e-3,
      f"{np.abs(new - points).max() * MM:.2e} mm")
new_cm, dist_cm = R.transfer(points, ti, tris, verts, verts * 100.0, scale=100.0)
check("A onto A in centimetres: the same places, times 100", np.abs(new_cm / 100.0 - points).max() * MM < 1e-3
      and np.allclose(dist_cm, dist))
check("A onto A: the smoothing doesn't move them either",
      np.abs(R.smooth(new - points, np.stack([np.arange(399), np.arange(1, 400)], axis=1), np.ones(400), 25.0)).max()
      * MM < 1e-3)

# ---------------------------------------------------------------- the sphere widened by 20 %
wide = verts * [1.2, 1.0, 1.0]
points = dirs * (0.1 + 0.005)                                   # 5 mm out (as near as a coarse sphere gives)
ti = nearest_triangles(points, verts, tris)
new, dist = R.transfer(points, ti, tris, verts, wide)
q, bary = R.closest_points(points, *(verts[tris[ti]][:, k] for k in range(3)))
foot = np.einsum("nk,nki->ni", bary, wide[tris[ti]])
check("widened: each offset keeps its length", np.abs(np.linalg.norm(new - foot, axis=1) - dist).max() < 1e-12)
check("widened: every point stays outside the skin, on its triangle's side",
      (np.einsum("ni,ni->n", new - foot, unit(np.cross(wide[tris[ti]][:, 1] - wide[tris[ti]][:, 0],
                                                         wide[tris[ti]][:, 2] - wide[tris[ti]][:, 0]))) > 0).all())

# ---------------------------------------------------------------- smoothing the moves
chain = np.stack([np.arange(40), np.arange(1, 41)], axis=1)     # 41 points in a row
step = np.where(np.arange(41) < 20, -1.0, 1.0)[:, None] * [1.0, 0.0, 0.0]
check("no smoothing on the skin: an amount of 0 keeps every move",
      np.array_equal(R.smooth(step, chain, np.zeros(41), 50.0), step))
out = R.smooth(step, chain, np.ones(41), 20.0)
jumps = np.abs(np.diff(out[:, 0]))
check("a step is spread out along the edges, and keeps its ends", jumps.max() < 0.5 * 2.0 and out[0, 0] < -0.9
      and out[-1, 0] > 0.9 and np.all(np.diff(out[:, 0]) >= -1e-12), f"largest jump {jumps.max():.3f} of 2")
half = np.where(np.arange(41) < 20, 0.0, 1.0)
out = R.smooth(step, chain, half, 20.0)
check("only where loose: the moves on the skin stay", np.array_equal(out[:20], step[:20]) and out[20, 0] < 1.0)
pts = np.c_[np.arange(41.0), np.zeros(41), np.zeros(41)]
pts2 = np.r_[pts, pts[20:21]]                                   # a copy of point 20 at its place, on another edge
edges2 = np.r_[chain[:20], [[41, 21]], chain[21:]]            # 19-20 kept, 20-21 now from the copy
moves2 = np.r_[step, step[20:21]]
out = R.smooth(moves2, edges2, np.ones(42), 15.0, R.places(pts2))
check("points at the same place move as one: a split seam stays closed", np.array_equal(out[20], out[41]))
check("smoothing time: (distance / edge) squared, none without a distance or an edge",
      R.time_for(30.0, 10.0) == 9.0 and R.time_for(30.0, 5.0) == 36.0 and R.time_for(0.0, 5.0) == 0.0
      and R.time_for(30.0, 0.0) == 0.0)
c1 = R.heat_terms(1.0)
check("the series' first terms: e^-1 I_0(1) and -2 e^-1 I_1(1)", abs(c1[0] - 0.46575960759364043) < 1e-15
      and abs(c1[1] + 2.0 * 0.20791041534970844) < 1e-15, f"{c1[0]:.17f} {c1[1]:.17f}")
x = np.linspace(0.0, 2.0, 4001)
worst = max(np.abs(np.polynomial.chebyshev.chebval(x - 1.0, R.heat_terms(t)) - np.exp(-t * x)).max()
            for t in (0.01, 0.3, 3.0, 50.0, 2500.0, 40000.0))
check("the series is exp(-t x) to 1e-9 for 0 <= x <= 2, from a short time to a long one", worst < 2.0 * R.TAIL,
      f"{worst:.1e}")
counts = [len(R.heat_terms(R.time_for(d, 1.0))) for d in (25.0, 50.0, 100.0, 200.0)]
check("its terms grow as the spread, not as its square: 200 edges in under 1300 terms, where steps took 80 000",
      counts[-1] < 1300 and all(1.6 < b / a < 2.2 for a, b in zip(counts[1:], counts[2:])), str(counts))


def stepwise(moves, edges, amount, time):
    """The smoothing as it was first written, without its cap: steps of half the way to the neighbours' mean."""
    mv, n = np.array(moves, float), len(moves)
    deg = np.bincount(edges.ravel(), minlength=n)
    rate = 0.5 * amount * (deg > 0)
    for _ in range(int(np.ceil(time / 0.5))):
        mean = np.stack([np.bincount(edges[:, 0], weights=mv[edges[:, 1], k], minlength=n)
                         + np.bincount(edges[:, 1], weights=mv[edges[:, 0], k], minlength=n) for k in range(3)], axis=1)
        mv = mv + rate[:, None] * (mean / np.maximum(deg, 1)[:, None] - mv)
    return mv


nx, ny = 80, 40
grid = np.arange(nx * ny).reshape(ny, nx)
grid_edges = np.r_[np.c_[grid[:, :-1].ravel(), grid[:, 1:].ravel()], np.c_[grid[:-1].ravel(), grid[1:].ravel()]]
grid_moves = rng.normal(size=(nx * ny, 3)) * 0.1
grid_moves[grid[:, nx // 2:].ravel(), 0] += 1.0                # a tear down the middle, and noise
grid_amount = R.looseness(np.abs(grid.ravel() % nx - nx / 3.0), 20.0)
off = [np.abs(R.smooth(grid_moves, grid_edges, grid_amount, t) - stepwise(grid_moves, grid_edges, grid_amount, t)).max()
       for t in (25.0, 100.0, 400.0)]
check("the flow is the one the step-by-step smoothing tends to, uncapped: within 0.3 % of the tear from a time of 25, "
      "and closer as the steps get finer (as 1 / time)",
      off[0] < 3e-3 and off[1] < off[0] / 3.0 and off[2] < off[1] / 3.0, ", ".join(f"{o:.1e}" for o in off))
check("a move shared by every point stays as it is", np.abs(R.smooth(np.tile([[0.3, -0.2, 0.1]], (nx * ny, 1)),
                                                                   grid_edges, grid_amount, 400.0)
                                                          - [0.3, -0.2, 0.1]).max() < 1e-9)


def ramp(points, edge, distance):
    """How long (in the chain's units) a step down the middle of a chain of `points`, `edge` apart, is spread over,
    from 10 % to 90 % of the way."""
    links = np.c_[np.arange(points - 1), np.arange(1, points)]
    jump = np.where(np.arange(points) < points // 2, -1.0, 1.0)[:, None] * [1.0, 0.0, 0.0]
    x = R.smooth(jump, links, np.ones(points), R.time_for(distance, edge))[:, 0]
    return np.sum((x > -0.8) & (x < 0.8)) * edge


spread = [ramp(4001, 1.0, 50.0), ramp(4001, 1.0, 100.0), ramp(16001, 0.25, 100.0)]
check("Smooth Over twice as long spreads twice as far, on a mesh four times finer too: there is no cap",
      1.9 < spread[1] / spread[0] < 2.1 and abs(spread[2] / spread[1] - 1.0) < 0.05, str(spread))
d = np.array([0.0, 5.0, 10.0, 20.0, 40.0])
lo = R.looseness(d, 20.0)
check("looseness: 0 on the skin, 1 from Loose At, growing in between", lo[0] == 0 and lo[3] == 1 and lo[4] == 1
      and 0 < lo[1] < lo[2] < 1 and np.all(R.looseness(d, 0.0) == 1))

# ---------------------------------------------------------------- rigid parts, stretch
box = np.array([(x, y, z) for x in (0, 0.01) for y in (0, 0.01) for z in (0, 0.004)], float)
cloth = rng.normal(size=(6, 3))
old = np.r_[box, cloth]
new = old * 100.0 + rng.normal(size=old.shape) * 0.2          # in centimetres, each point moved its own way
part = np.r_[np.zeros(8, int), np.full(6, -1)]
out = R.rigid(old, new, part, 100.0)
dist_old = np.linalg.norm(box[:, None] - box[None], axis=2) * 100.0
dist_new = np.linalg.norm(out[:8, None] - out[None, :8], axis=2)
check("a rigid part keeps the distances between its points (times the scale)", np.abs(dist_new - dist_old).max() < 1e-9)
check("it stays where its points went, on the whole, and the rest isn't touched",
      np.allclose(out[:8].mean(0), new[:8].mean(0)) and np.array_equal(out[8:], new[8:]))
e = np.array([[0, 1], [1, 2], [2, 3]])
s = R.stretch(np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0], [1, 1, 0]], float),
              np.array([[0, 0, 0], [2, 0, 0], [2, 0, 0], [2, 0.5, 0]], float), e)
check("stretch: new length over old, NaN for an edge of length 0", s[0] == 2.0 and np.isnan(s[1]) and s[2] == 0.5)
check("stretch with a scale: in centimetres a kept edge is 1",
      np.allclose(R.stretch(box, box * 100.0, [[0, 1], [0, 7]], 100.0), 1.0))

print(f"\n{'ALL PASS' if not fails else f'{fails} FAILED'}")
sys.exit(1 if fails else 0)

"""Groom Refit maths (core/groom_refit.py), without Blender.

python tests/groom_refit_core_test.py

On a head-sized sphere open at both poles, with latitude-longitude UVs: the strands' roots and lengths along them;
UV lookup against a brute-force search (every hit found, its weights giving the UV back, none for a UV off the
layout); roots tied by UV, or by their nearest point when their UV is far from them; how a patch and the whole skin
turned (a turned and moved skin gives that turn everywhere, an unchanged one none); rotations to axis-angle and back,
a half turn too; strands on a skin turned and moved move with it as one piece (0.001 mm), with every Follow Skin; on a
skin widened by 20 % the roots keep their place and their height, the segments their lengths, and the turn changes
from the root's to the whole skin's along the strand; a bump of the skin moves the strands on it and leaves the others
alone; lifts spread along a strand, never onto the root or another strand. Lengths are in metres.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.dna / mfb.core without Blender)
from mfb.core import groom_refit as G  # noqa: E402
from mfb.core import refit as R  # noqa: E402

fails = 0
MM = 1000.0
rng = np.random.default_rng(151)


def check(label, cond, detail=""):
    global fails
    fails += not cond
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def sphere(radius=0.1, rings=30, sides=40, top=1.3):
    """A sphere without its caps (latitude -top..top radians), its triangles, edges and the UVs of their corners."""
    lat = np.linspace(-top, top, rings)
    lon = np.arange(sides) * 2 * np.pi / sides
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    pts = radius * np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1).reshape(-1, 3)
    tris, uvs = [], []
    for r in range(rings - 1):
        for s in range(sides):
            a, b = r * sides + s, r * sides + (s + 1) % sides
            c, d = a + sides, b + sides
            ua, ub = s / sides, (s + 1) / sides
            va, vb = r / (rings - 1), (r + 1) / (rings - 1)
            tris += [(a, b, d), (a, d, c)]
            uvs += [((ua, va), (ub, va), (ub, vb)), ((ua, va), (ub, vb), (ua, vb))]
    tris = np.array(tris)
    edges = np.unique(np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1), axis=0)
    return pts, tris, edges, np.array(uvs, float)


def brute_nearest(points, skin, tris):
    """(N,) the triangle nearest to each point, by trying them all."""
    t = skin[tris]
    out = np.zeros(len(points), np.int64)
    for i, p in enumerate(points):
        q, _ = R.closest_points(np.repeat(p[None], len(t), 0), t[:, 0], t[:, 1], t[:, 2])
        out[i] = np.argmin(np.linalg.norm(q - p, axis=1))
    return out


def turn(axis, angle):
    return G.from_rotvec(np.asarray(axis, float)[None] / np.linalg.norm(axis) * angle)[0]


def on_sphere(uv, radius=0.1, rings=30, top=1.3):
    """The sphere's point (unmeshed) at each UV, and its outward normal."""
    lo = uv[:, 0] * 2 * np.pi
    la = -top + uv[:, 1] * 2 * top
    n = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    return radius * n, n


skin, tris, edges, tri_uv = sphere()

# ---------------------------------------------------------------- strands
sizes = np.array([3, 1, 4])
pts = np.array([[0, 0, 0], [1, 0, 0], [1, 2, 0], [5, 5, 5], [0, 0, 1], [0, 0, 2], [0, 3, 2], [0, 3, 3]], float)
check("starts and owners", G.starts(sizes).tolist() == [0, 3, 4]
      and G.owners(sizes).tolist() == [0, 0, 0, 1, 2, 2, 2, 2])
check("arc lengths start at 0 at each root", G.arc_lengths(pts, sizes).tolist() == [0, 1, 3, 0, 0, 1, 4, 5])
check("no strands: nothing", len(G.starts([])) == 0 and len(G.arc_lengths(np.zeros((0, 3)), [])) == 0)

# ---------------------------------------------------------------- UV lookup
q = np.concatenate([rng.uniform(0.0, 1.0, (300, 2)), [[2.0, 0.5], [0.5, -0.2]]])
qi, ti, bary = G.uv_hits(q, tri_uv)
back = np.einsum("nk,nki->ni", bary, tri_uv[ti])
check("every UV of the layout is found, and only those", set(qi.tolist()) == set(range(300)))
check("the weights give the UV back", np.abs(back - q[qi]).max() < 1e-12, f"{np.abs(back - q[qi]).max():.1e}")
want = set()
for i in range(0, 300, 7):
    a, b, c = tri_uv[:, 0], tri_uv[:, 1], tri_uv[:, 2]
    v0, v1, v2 = b - a, c - a, q[i] - a
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    v = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
    w = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    want |= {(i, int(t)) for t in np.flatnonzero((v >= -1e-6) & (w >= -1e-6) & (1 - v - w >= -1e-6))}
got = {(int(a), int(b)) for a, b in zip(qi, ti) if a % 7 == 0}
check("the same triangles as a brute-force search", got == want, f"{len(got)} vs {len(want)}")
check("nothing for no UVs or no triangles", len(G.uv_hits(np.zeros((0, 2)), tri_uv)[0]) == 0
      and len(G.uv_hits(q, np.zeros((0, 3, 2)))[0]) == 0)

# ---------------------------------------------------------------- roots
uv = rng.uniform(0.05, 0.95, (40, 2))
qi, ti, bary = G.uv_hits(uv, tri_uv)
first = np.unique(qi, return_index=True)[1]
on_skin = G.feet(tris, skin, ti[first], bary[first])
normal = on_skin / np.linalg.norm(on_skin, axis=1, keepdims=True)
roots = on_skin + 0.0005 * normal
near = brute_nearest(roots, skin, tris)
tri, b, gap, by_uv = G.bind_roots(roots, tris, skin, near)
check("by the nearest point: 0.5 mm from it", np.allclose(gap, 0.0005, atol=2e-5) and not by_uv.any(),
      f"{gap.min() * MM:.3f}..{gap.max() * MM:.3f} mm")
tri, b, gap, by_uv = G.bind_roots(roots, tris, skin, near, uv, tri_uv, 0.001)
check("by UV: every root, at its UV's place", by_uv.all()
      and np.abs(G.feet(tris, skin, tri, b) - on_skin).max() < 1e-12)
wrong = uv.copy()
wrong[:5, 0] += 0.25                                          # a quarter turn away
tri, b, gap, by_uv = G.bind_roots(roots, tris, skin, near, wrong, tri_uv, 0.001)
check("a UV far from its root isn't taken: its nearest point is", not by_uv[:5].any() and by_uv[5:].all()
      and np.array_equal(tri[:5], near[:5]) and np.allclose(gap[:5], 0.0005, atol=2e-5))

# ---------------------------------------------------------------- how the skin turned
R0 = turn((1, 2, 3), 0.4)
moved = skin @ R0.T + [0.3, -0.1, 0.05]
time = R.time_for(10.0, 0.1 * np.pi / 30 * MM)
patches = G.kabsch(G.covariances(skin, moved, edges, time))
check("a turned and moved skin: every patch turned so", np.abs(patches - R0).max() < 1e-9,
      f"{np.abs(patches - R0).max():.1e}")
check("... and the whole skin", np.abs(G.kabsch(G.whole(skin, moved))[0] - R0).max() < 1e-12)
check("an unchanged skin: no turn", np.abs(G.kabsch(G.covariances(skin, skin, edges, time)) - np.eye(3)).max() < 1e-9)
check("a cross-covariance of points at one place or on a line: no turn",
      np.array_equal(G.kabsch(np.zeros((1, 3, 3)))[0], np.eye(3))
      and np.array_equal(G.kabsch(np.outer([1, 0, 0], [0, 1, 0])[None])[0], np.eye(3)))
rot = np.stack([turn(rng.normal(size=3), a) for a in (0.0, 0.3, 2.0, np.pi)])
check("rotations to axis-angle and back, a half turn too", np.abs(G.from_rotvec(G.rotvec(rot)) - rot).max() < 1e-9)


# ---------------------------------------------------------------- strands moved
def strands(n=25, points=12, step=0.004):
    """Strands on the sphere: rising from the skin, then bending down, as hair does."""
    uv = rng.uniform(0.1, 0.9, (n, 2))
    base, nrm = on_sphere(uv)
    down = np.array([0.0, 0.0, -1.0])
    out = []
    for p, nr in zip(base, nrm):
        p = p + 0.0002 * nr
        for k in range(points):
            out.append(p.copy())
            d = nr * (1.0 - k / points) + down * (k / points)
            p = p + step * d / np.linalg.norm(d)
    return np.full(n, points), np.array(out)


def refit(src, dst, sizes, pts, follow):
    first = G.starts(sizes)
    near = brute_nearest(pts[first], src, tris)
    tri, b, gap, _ = G.bind_roots(pts[first], tris, src, near)
    lengths = np.linalg.norm(src[edges[:, 1]] - src[edges[:, 0]], axis=1) * MM
    patches = G.covariances(src, dst, edges, max(R.time_for(10.0, float(np.median(lengths))), 1.0))
    rot = G.kabsch(G.at(patches, tris, tri, b))
    whole = np.broadcast_to(G.kabsch(G.whole(src, dst))[0], rot.shape)
    return G.move(pts, sizes, G.feet(tris, src, tri, b), G.feet(tris, dst, tri, b), rot, whole, follow), tri, b, rot


sizes, pts = strands()
for follow in (0.0, 0.03, 1.0):
    out, *_ = refit(skin, moved, sizes, pts, follow)
    err = np.abs(out - (pts @ R0.T + [0.3, -0.1, 0.05])).max()
    check(f"a turned and moved skin: the strands move with it as one piece (follow {follow * MM:.0f} mm)",
          err < 1e-6, f"{err * MM:.2e} mm")


def segs(p, sizes):
    s = np.linalg.norm(p[1:] - p[:-1], axis=1)
    keep = np.ones(len(p) - 1, bool)
    keep[G.starts(sizes)[1:] - 1] = False
    return s[keep]


wide = skin * [1.2, 1.0, 1.0]
out, tri, b, rot = refit(skin, wide, sizes, pts, 0.03)
first = G.starts(sizes)
foot = G.feet(tris, wide, tri, b)
height = np.linalg.norm(out[first] - foot, axis=1)
was = np.linalg.norm(pts[first] - G.feet(tris, skin, tri, b), axis=1)
check("a skin widened by 20 %: each root at its place on it, as high above it", np.abs(height - was).max() < 1e-12,
      f"{height.min() * MM:.4f}..{height.max() * MM:.4f} mm")
check("... every segment keeps its length", np.abs(segs(out, sizes) - segs(pts, sizes)).max() < 1e-12)
check("... the patches turned (the sides of the sphere lean)", np.abs(rot - np.eye(3)).max() > 0.01)

# the turn along a strand: the root's near it, the whole skin's beyond Follow Skin
line = np.array([[0.01 * k, 0.0, 0.0] for k in range(10)])
near = turn((0, 0, 1), 0.3)[None]
out = G.move(line, [10], line[:1], line[:1], near, np.eye(3)[None], 0.03)
d_in, d_out = out[1] - out[0], out[1:] - out[:-1]
check("the first segment turns about as its root's skin", np.abs(d_in - near[0] @ (line[1] - line[0])).max() < 3e-4)
check("segments past Follow Skin keep the whole skin's turn (none here)",
      np.abs(d_out[4:] - (line[5:] - line[4:-1])).max() < 1e-15)
check("the strand keeps its length", np.allclose(np.linalg.norm(d_out, axis=1), 0.01))

# a bump: the strands on it move, the others don't
bump = skin.copy()
centre = skin[15 * 40 + 10]
w = np.exp(-(np.linalg.norm(skin - centre, axis=1) / 0.015) ** 2)
bump += 0.004 * w[:, None] * skin / np.linalg.norm(skin, axis=1, keepdims=True)
out, tri, b, _ = refit(skin, bump, sizes, pts, 0.03)
root_d = np.linalg.norm(pts[first] - centre, axis=1)
moved_by = np.linalg.norm(out - pts, axis=1).reshape(len(sizes), -1).max(axis=1)
check("a bump: strands far from it don't move (0.001 mm)", moved_by[root_d > 0.08].max() < 1e-6,
      f"{moved_by[root_d > 0.08].max() * MM:.2e} mm")
check("... its roots stay as high above the new skin",
      np.allclose(np.linalg.norm(out[first] - G.feet(tris, bump, tri, b), axis=1),
                  np.linalg.norm(pts[first] - G.feet(tris, skin, tri, b), axis=1), atol=1e-9))

# ---------------------------------------------------------------- lifts
sizes = np.array([7, 3])
depth = np.zeros(10)
depth[3] = 1.0
depth[7] = 0.5                                               # the second strand's root: never moves
depth[8] = 0.4
normals = np.tile([0.0, 0.0, 1.0], (10, 1))
moves = G.lift(sizes, depth, normals)
check("a lift spreads along its strand, less and less", np.allclose(moves[:7, 2], [0, 0.5, 0.75, 1, 0.75, 0.5, 0.25]))
check("never onto the root or another strand", moves[7, 2] == 0.0 and np.allclose(moves[8:, 2], [0.4, 0.3]))
check("nothing to lift: no move", not G.lift(sizes, np.zeros(10), normals).any())

print(f"\n{'ALL PASS' if not fails else f'{fails} FAILED'}")
sys.exit(1 if fails else 0)

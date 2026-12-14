"""Push Out maths (core/pushout.py), without Blender.

python tests/pushout_core_test.py

On small skins whose answers are known (a flat patch, a right-angle recess, facing walls, a thin slab, a skin
that moves between two frames): the iterated move, what a seed keeps when it can't reach the gap, inverse
skinning with its checks, the field that moves the cloth around the seeds (no step between two seeds, split seams
and separate pieces together, nothing pushed into the skin, at any frame), and the split of what stays under the
skin. The nearest points come from a brute-force search here, in place of Blender's BVH tree. Lengths are in metres,
depths in mm.
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.dna / mfb.core without Blender)
from mfb.core import penetration as P  # noqa: E402
from mfb.core import pushout as U  # noqa: E402

fails = 0
MM = 1000.0                                             # mm per unit: the skins are in metres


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


def skin_of(quads, points):
    """A Skin of quads (each 4 vertex indices, wound outward), one mesh."""
    pts = np.asarray(points, float)
    tris = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])
    return P.Skin(pts, tris, np.zeros(len(pts)), 1e-9)


def querier(skin, log=None):
    """A skin query as Push Out makes it: (signed mm, ambiguous, unit pseudo-normal) of world points."""
    def query(points):
        q, ti = [], []
        for p in np.asarray(points, float):
            best = (np.inf, None, -1)
            for i, (a, b, c) in enumerate(skin.points[skin.tris]):
                x = closest_on_triangle(p, a, b, c)
                d = np.linalg.norm(p - x)
                if d < best[0] - 1e-15:
                    best = (d, x, i)
            q.append(best[1])
            ti.append(best[2])
        out = skin.classify(points, np.array(q), np.array(ti), MM, normals=True)
        if log is not None:
            log.extend(out[0].tolist())
        return out
    return query


L = 0.01                                                # 10 mm: the skins' edges are far from the points


def wall(x, facing=1):
    """A wall at x, its outside towards +x (facing 1) or -x (facing -1)."""
    pts = [(x, -L, -L), (x, -L, L), (x, L, L), (x, L, -L)]
    return [(0, 3, 2, 1) if facing > 0 else (0, 1, 2, 3)], pts


def skin_walls(*walls):
    quads, pts = [], []
    for q, p in walls:
        quads += [tuple(i + len(pts) for i in quad) for quad in q]
        pts += p
    return skin_of(quads, pts)


def push(points, query, gap):
    """Each point's own move (`reach`) as a garment without bones makes it: (where it ends, its clearance there, what
    became of it)."""
    pts = np.asarray(points, float)
    d, c = U.reach(pts, query, gap, MM, np.tile(np.eye(3), (len(pts), 1, 1)), np.eye(4), pts)
    return pts + d, c, U.status_of(c, gap, d.any(1))


# --- a flat patch: a seed 2 mm under it ends Gap above
flat = skin_of([(0, 1, 2, 3)], [(-L, -L, 0), (L, -L, 0), (L, L, 0), (-L, L, 0)])
check("the flat patch faces up", np.allclose(flat.face_normals[:, 2], 1.0))
best, c, status = push([(0.001, 0.002, -0.002)], querier(flat), 1.0)
check("flat: a seed 2 mm under ends 1 mm above, within 0.05 mm", status[0] == U.CLEARED and abs(c[0] - 1.0) <= 0.05
      and abs(best[0, 2] * MM - 1.0) <= 0.05 and np.allclose(best[0, :2], (0.001, 0.002)), f"{c[0]:.4f} mm")

# --- a right-angle recess: a wall at x = 0 facing +x and a floor at y = 0 facing +y, sharing the edge x = y = 0
recess_pts = [(0, 0, -L), (0, 0, L), (0, L, L), (0, L, -L), (L, 0, L), (L, 0, -L)]
recess = skin_of([(0, 3, 2, 1), (0, 1, 4, 5)], recess_pts)
check("the recess: its wall faces +x, its floor +y", np.allclose(recess.face_normals[:2], (1, 0, 0))
      and np.allclose(recess.face_normals[2:], (0, 1, 0)), str(recess.face_normals.round(3)))
log = []
best, c, status = push([(-0.0008, -0.0006, 0.0)], querier(recess, log), 1.0)
check("recess: the seed starts 1 mm under (at the corner)", abs(log[0] + 1.0) < 1e-9, f"{log[0]:.4f}")
check("recess: the clearances go 0.614, 0.814, 1 mm and it converges", np.allclose(log[1:4], [
      math.sqrt(2) - 0.8, math.sqrt(2) - 0.6, 1.0], atol=1e-9) and status[0] == U.CLEARED
      and np.allclose(best[0] * MM, (1.0, 1.0, 0.0), atol=1e-6), str(np.round(log, 4)))

# --- facing walls: what a seed keeps when it can't reach the gap
for gap_between, label in ((0.25, "0.25"), (1.5, "1.5"), (1.0, "1")):
    walls = skin_walls(wall(0.0, 1), wall(gap_between / MM, -1))
    start = np.array([(-0.0001, 0.0, 0.0)])
    best, c, status = push(start, querier(walls), 1.0)
    if label == "0.25":
        check("walls 0.25 mm apart, a seed 0.10 mm inside one: no step improves on the start, it is skipped",
              status[0] == U.SKIPPED and np.array_equal(best, start) and abs(c[0] + 0.1) < 1e-9, f"{c[0]:.4f}")
    elif label == "1.5":
        check("walls 1.5 mm apart: the seed ends between them, short of Gap", status[0] == U.SHORT
              and 0.0 < best[0, 0] * MM < 1.5 and 0.0 <= c[0] < 0.95, f"x {best[0, 0] * MM:.3f} mm, {c[0]:.3f}")
    else:
        check("walls 1 mm apart, candidates on the skin (clearance 0): short of Gap", status[0] == U.SHORT
              and abs(c[0]) < 1e-4, f"{c[0]:.2e}")


def ambiguous_after_one(points):
    """A flat skin whose second query on is ambiguous (a nearest point on an open edge)."""
    calls[0] += 1
    s, a, n = querier(flat)(points)
    if calls[0] > 1:
        a = np.ones_like(a)
    return s, a, n


calls = [0]
best, c, status = push([(0.0, 0.0, -0.002)], ambiguous_after_one, 1.0)
check("an ambiguous candidate isn't kept: no better one, the seed is skipped", status[0] == U.SKIPPED
      and np.allclose(best[0], (0, 0, -0.002)) and calls[0] == 2, f"{status[0]} after {calls[0]} queries")

# --- seeds: under at some frame, not protected, not frozen; each at its deepest frame
signed = np.array([[-2.0, -1.0, -0.5, 3.0, -0.005, -1.0],
                   [-1.0, -3.0, -0.5, -2.0, 1.0, -4.0]])
amb = np.zeros_like(signed, bool)
amb[0, 5] = True
seed, frame, frozen, under_any = U.seeds(signed, amb, np.array([0, 0, 0, 1, 0, 0], bool))
check("seeds: under at a frame, neither protected nor frozen (ambiguous at any frame)", seed.tolist()
      == [True, True, True, False, False, False] and frozen.tolist() == [False] * 5 + [True]
      and under_any.tolist() == [True, True, True, True, False, True], f"{seed} {frozen}")
check("seeds: each at its deepest frame, the earliest on a tie", frame[:3].tolist() == [0, 1, 0], str(frame))
seed1, frame1, *_ = U.seeds(signed[0], amb[0], np.zeros(6, bool))
check("seeds at one frame (the displayed pose)", frame1[seed1].tolist() == [0, 0, 0] and seed1.sum() == 3)

# --- inverse skinning: a rig scaled 2x along X, the garment on other axes, a bone turned 90 degrees about Z


def rot(axis, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    m = np.eye(4)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
    return m


def move(x, y, z):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


A = move(0.3, -0.1, 0.2) @ rot(2, 30) @ np.diag([2.0, 1.0, 1.0, 1.0])
O = move(0.1, 0.5, 1.0) @ rot(0, 90) @ rot(2, -45)
bones = np.stack([np.eye(4), move(0.0, 0.4, 1.2) @ rot(2, 90) @ move(0.0, -0.4, -1.2)])
groups, weights = np.array([[0, 1]]), np.array([[0.7, 0.3]])
co = np.array([(0.02, -0.03, 0.05)])
B = U.blend(groups, weights, bones)
arm_space = np.linalg.inv(A) @ O @ np.append(co[0], 1.0)            # the vertex in armature space, by hand
by_hand = A @ (0.7 * bones[0] @ arm_space + 0.3 * bones[1] @ arm_space)
check("posed: A B A^-1 O, as the Armature modifier deforms a vertex", np.allclose(U.posed(B, A, O, co)[0],
      by_hand[:3], atol=1e-12))
world = np.array([(0.0006, -0.0008, 0.0)])                          # 1 mm
J = U.jacobians(B, A, O)
d, ok = U.mesh_moves(world, J, O)
moved = U.posed(B, A, O, co + d)[0] - U.posed(B, A, O, co)[0]
fd = np.stack([U.posed(B, A, O, co + e)[0] - U.posed(B, A, O, co)[0] for e in np.eye(3)], axis=1)
check("inverse skinning: a 1 mm world move gives the expected mesh move", ok[0]
      and np.allclose(d[0], np.linalg.solve(fd, world[0]), atol=1e-12), str(d[0]))
check("... and the posed result is 1 mm away, where asked", np.allclose(moved, world[0], atol=1e-12)
      and abs(np.linalg.norm(moved) * MM - 1.0) < 1e-9, str(moved * MM))

# --- skips: a singular blend, a near-singular one, and a well-conditioned one that amplifies 1000 times
Rz180, Rx180, Ry180 = rot(2, 180), rot(0, 180), rot(1, 180)
I4 = np.eye(4)
cases = {"singular (identity and a 180 degree turn, equal weights)": ([I4, Rz180], [0.5, 0.5]),
         "near-singular (condition number 125)": ([I4, Rz180], [0.504, 0.496]),
         "identity and 180 degree turns about X, Y, Z (well conditioned, 1000x)": (
             [I4, Rx180, Ry180, Rz180], [0.25075, 0.24975, 0.24975, 0.24975])}
for label, (mats, w) in cases.items():
    B = U.blend(np.array([range(len(mats))]), np.array([w]), np.stack(mats))
    J = U.jacobians(B, np.eye(4), np.eye(4))
    d, ok = U.mesh_moves(np.array([(0.001, 0.0, 0.0)]), J, np.eye(4))
    check(f"skipped, no move: {label}", not ok[0] and not d.any(), str(np.linalg.svd(J[0], compute_uv=False)))
B = U.blend(np.array([[0, 1, 2, 3]]), np.array([[0.25075, 0.24975, 0.24975, 0.24975]]),
            np.stack([I4, Rx180, Ry180, Rz180]))
check("... that blend is 0.001 times identity", np.allclose(B[0][:3, :3], 0.001 * np.eye(3)))
B = U.blend(np.array([[0, 1]]), np.array([[0.6, 0.4]]), np.stack([I4, Rz180]))
d, ok = U.mesh_moves(np.array([(0.0, 0.0, 0.001)]), U.jacobians(B, I4, I4), I4)
check("a blend that keeps Z: a move along Z goes through", ok[0] and np.allclose(d[0], (0, 0, 0.001)))
check("blend: weights 0 or below the modifier's 1e-4 total deform nothing; no group is identity",
      np.allclose(U.blend(np.array([[1, -1]]), np.array([[0.00005, 0.9]]), np.stack([I4, Rz180]))[0], I4)
      and np.allclose(U.blend(np.array([[0, 1]]), np.array([[0.0, 0.2]]), np.stack([I4, Rz180]))[0], Rz180))

# --- the field: near, fade, thin, the mean of the offers
rng = np.random.default_rng(0)
p, c = rng.random((300, 3)), rng.random((80, 3)) * 1.2 - 0.1
i, j, d = U.near(p, c, 0.21)
gaps = np.linalg.norm(p[:, None] - c[None], axis=2)
check("near: the pairs a search of every pair finds, each once, with their distance", len(i) == (gaps < 0.21).sum()
      and (gaps[i, j] < 0.21).all() and len(set(zip(i, j))) == len(i) and np.allclose(d, gaps[i, j]), f"{len(i)} pairs")
check("near: nothing without centres or radius", not len(U.near(p, c[:0], 0.2)[0]) and not len(U.near(p, c, 0.0)[0]))
check("fade: all on the seed, (3/4)^2 half way, nothing at the radius", np.allclose(
      U.fade([0.0, 1.0, 2.0], 2.0, [1.0, 1.0, 1.0]), [1.0, 0.5625, 0.0]))
check("fade: all up to 60 degrees between the two skins, half at 75.5, nothing from 90", np.allclose(
      U.fade(np.zeros(4), 2.0, [0.5, 0.25, 0.0, -1.0]), [1.0, 0.5, 0.0, 0.0]))
up, down = (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)
check("thin: the longest of those close by whose skin faces the same way stands for them", U.thin(
      [(0, 0, 0), (0.1, 0, 0), (0.1, 0, 0), (5, 0, 0)], [up, up, down, up], [1.0, 2.0, 3.0, 1.0], 1.0).tolist()
      == [1, 1, 2, 3])
line = np.stack([np.linspace(0.0, 10.0, 101), np.zeros(101), np.zeros(101)], axis=1)
field = U.Field(101, 6.0)
field.add(line, np.tile(up, (101, 1)), line[[0, 60]], np.tile(up, (2, 1)))
m = field.moves(np.array([(0.0, 0.0, 1.0), (0.0, 0.0, 3.0)]))[:, 2]
alone_0, alone_1 = U.fade(np.minimum(line[:, 0], 6.0), 6.0, 1.0), 3 * U.fade(np.abs(line[:, 0] - 6.0), 6.0, 1.0)
check("the field: between two seeds no vertex takes more than the longer of their offers, or less than the other",
      (m <= np.maximum(alone_0, alone_1) + 1e-12).all() and (m >= np.minimum(alone_0, alone_1) - 1e-12).all())
check("... with no step from one vertex to the next (0.1 apart, two offers of 1 and 3 over 6)",
      np.abs(np.diff(m)).max() < 0.12, f"at most {np.abs(np.diff(m)).max():.3f}")
field = U.Field(3, 6.0)
field.add(np.array([(1.0, 0, 0), (1.0, 0, 0), (1.0, 0, 0)]), np.array([up, down, up]), np.zeros((1, 3)), np.array([up]))
m = field.moves(np.array([(0.0, 0.0, 1.0)]))
check("the field is a function of the place: two vertices at one place move alike, one over skin facing away doesn't",
      m[0, 2] > 0.9 and np.array_equal(m[0], m[2]) and not m[1].any(), str(m[:, 2]))

# --- pieces, and the cloth that evens the moves out
ok = True
for _ in range(100):
    n = int(rng.integers(1, 60))
    e = rng.integers(0, n, (int(rng.integers(0, 50)), 2))
    root = list(range(n))
    for a, b in e.tolist():
        a, b = root[a], root[b]
        root = [min(a, b) if r in (a, b) else r for r in root]
    ok &= U.pieces(n, e).tolist() == root
check("pieces: what the edges join, on 100 random graphs", ok)


def sheet(half, step, z=0.0):
    """A square grid of points and its edges."""
    k = np.arange(-half, half + step / 2, step)
    n = len(k)
    pts = np.stack([np.repeat(k, n), np.tile(k, n), np.full(n * n, z)], axis=1)
    at = np.arange(n * n).reshape(n, n)
    return pts, np.concatenate([np.stack([at[1:].ravel(), at[:-1].ravel()], 1),
                                np.stack([at[:, 1:].ravel(), at[:, :-1].ravel()], 1)])


pts, links = sheet(2.0, 1.0)
ups = [np.tile(up, (25, 1))]
cloth = U.Cloth(pts, links, ups)
m = np.tile((0.0, 0.0, 1.0), (25, 1))
m[12] = (0.0, 0.0, 2.0)
m[0] = 0.0
held = np.zeros(25, bool)
held[12] = True
out = cloth.even(m, held, 4)
check("even: what is held or doesn't move stays, the others come closer to their neighbours", np.array_equal(
      out[[0, 12]], m[[0, 12]]) and out[7, 2] > 1.2 and out[1, 2] < 0.9 and not np.array_equal(out, m), str(out[:, 2]))
check("... an even sheet stays as it is", np.allclose(cloth.even(np.tile(up, (25, 1)), np.zeros(25, bool), 4), up))

# --- solve: a sheet with a dent over the flat skin, cut along a line, a patch over it


def shown(points, query, normals=None):
    """One frame of a garment without bones."""
    s_, a_, n_ = query(points)
    return U.Shown(points, s_, a_, n_ if normals is None else normals, query,
                   lambda ids: np.tile(np.eye(3), (len(ids), 1, 1)), np.eye(4))


def solved(co, edges, queries, protected=None, radius=0.006, gap=1.0, jacobians=None):
    """(the moves in mm, the seeds) of a garment without bones, with one skin query per frame."""
    frames = [shown(co, q_) for q_ in queries]
    for f in frames:
        f.jacobians = jacobians or f.jacobians
    protected = np.zeros(len(co), bool) if protected is None else protected
    sd, fr, fz, _ = U.seeds([f.signed for f in frames], [f.ambiguous for f in frames], protected)
    return U.solve(co, edges, frames, sd, fr, protected | fz, gap, radius, MM) * MM, sd


q_flat = querier(flat)
pts, links = sheet(0.008, 0.001, 0.0005)
pts = pts.astype(np.float32).astype(float)
from_dent = np.linalg.norm(pts[:, :2], axis=1)
pts[from_dent < 0.0015, 2] = np.float32(-0.002)
m, sd = solved(pts, links, [q_flat])
end = q_flat(pts + m / MM)[0]
check("solve: the dent's vertices end at least the gap above, the cloth around is drawn along and nothing is under",
      sd.sum() == 9 and (end[sd] >= 0.95 - 1e-6).all() and (end > 0).all() and (m[from_dent < 0.0045, 2] > 0.1).all(),
      f"the seeds {end[sd].min():.3f} to {end[sd].max():.3f} mm")
check("... and beyond the falloff nothing moves", not m[from_dent > 0.0015 + 0.006].any())
d_ = np.abs(m[links[:, 0], 2] - m[links[:, 1], 2])
check("... with no step over 1.3 mm between neighbours 1 mm apart (the dent itself is a 2.5 mm step)", d_.max() < 1.3,
      f"{d_.max():.3f} mm")
m, _ = solved(pts, links, [q_flat], radius=0.0)
check("a falloff of 0: the seeds alone move", np.array_equal(m.any(1), sd) and np.allclose(m[sd, 2], 3.0, atol=0.05))
cut_ = np.flatnonzero(np.isclose(pts[:, 0], 0.0))                  # the sheet cut at x = 0: each vertex there twice
twice = np.concatenate([pts, pts[cut_]])
other = np.arange(len(pts))
other[cut_] = len(pts) + np.arange(len(cut_))
right = (pts[links, 0] > 1e-6).any(1)
cut_links = np.where(right[:, None], other[links], links)
m, sd2 = solved(twice, cut_links, [q_flat])
check("a split seam: both copies of a vertex move the same", np.array_equal(m[cut_], m[len(pts):]) and m[cut_].any())
hold = np.zeros(len(twice), bool)
hold[cut_[8]] = True                                               # the dent's middle, on one side of the cut only
m, _ = solved(twice, cut_links, [q_flat], hold)
check("... and a protected one holds its copy too", sd2[cut_[8]] and not m[cut_[8]].any()
      and not m[len(pts) + 8].any() and m[cut_[7]].any())
over = np.flatnonzero((np.abs(pts[:, :2]) < 0.0031).all(1))        # a patch 0.2 mm over the sheet, no edge to it
patch, patch_links = sheet(0.003, 0.001)
patch[:, 2] = pts[over, 2] + 0.0002
both = np.concatenate([pts, patch]).astype(np.float32).astype(float)
m, _ = solved(both, np.concatenate([links, patch_links + len(pts)]), [q_flat])
apart = np.abs(m[len(pts):] - m[over]).max()
check("a separate piece moves with the cloth under it", apart < 0.1 and np.abs(m[over]).max() > 2.5,
      f"at most {apart:.3f} mm apart")

# --- solve never pushes a vertex into other skin, nor a seed deeper at another frame


def floor_and_ceiling(z):
    """A floor facing up at 0 and a ceiling facing down at z (in mm)."""
    pts_ = [(x, y, 0.0) for x, y in ((-L, -L), (L, -L), (L, L), (-L, L))]
    return skin_of([(0, 1, 2, 3), (7, 6, 5, 4)], pts_ + [(x, y, z / MM) for x, y, _ in pts_])


q_room = querier(floor_and_ceiling(2.0))
pair = np.array([(0.0, 0.0, -0.002), (0.001, 0.0, 0.0009)], np.float32).astype(float)
check("a room 2 mm high: one vertex under the floor, its neighbour inside", np.allclose(q_room(pair)[0], (-2.0, 0.9)))
m, sd = solved(pair, np.array([(0, 1)]), [q_room])
check("... the first goes up to the gap; its neighbour, which would go through the ceiling, stays", sd.tolist()
      == [True, False] and abs(m[0, 2] - 3.0) < 0.05 and not m[1].any(), str(m[:, 2]))


def ceiling(z):
    """Skin facing down at z (in mm) alone: what is above is under it."""
    return querier(skin_of([(3, 2, 1, 0)], [(x, y, z / MM) for x, y in ((-L, -L), (L, -L), (L, L), (-L, L))]))


one, no_links = pair[:1], np.zeros((0, 2), int)
m, sd = solved(one, no_links, [q_flat, ceiling(0.0)])
check("a seed 2 mm under at frame 0, 1 mm under another skin at frame 1 once pushed: better over the two, it stays",
      sd[0] and abs(m[0, 2] - 3.0) < 0.05, str(m[0]))
m, sd = solved(one, no_links, [q_flat, ceiling(-1.5)])
check("... 2.5 mm under there, deeper than it was anywhere: it gets its place back", sd[0] and not m.any(), str(m[0]))

def low_near_x0(points):
    """Skin facing down, 20 mm up, but at -4.5 mm over x < 1 mm."""
    p_ = np.asarray(points)
    return (np.where(p_[:, 0] < 0.001, -4.5, 20.0) - p_[:, 2] * MM, np.zeros(len(p_), bool),
            np.tile(down, (len(p_), 1)))


trio = np.array([(0.0, 0.0, -0.003), (0.002, 0.0, -0.002), (0.006, 0.0, 0.0001)], np.float32).astype(float)
m, sd = solved(trio, np.array([(0, 1), (1, 2)]), [q_flat, low_near_x0], radius=0.02)
check("a seed that gets its place back stops offering for the one beside it, which draws the cloth along itself",
      sd.tolist() == [True, True, False] and not m[0].any() and m[1, 2] > 2.9 and m[2, 2] > 1.0, str(m[:, 2]))
# a strip two vertices wide, its columns at x = 0, 1, 4 and 5 mm: the first is protected and holds the second back,
# whose offer grows in vain
strip = np.array([(x / MM, y / MM, -0.002 if x < 2 else 0.0005) for x in (0, 1, 4, 5) for y in (0, 1)], np.float32)
strip_links = np.array([(2 * c_, 2 * c_ + 1) for c_ in range(4)]
                       + [(2 * c_ + k, 2 * c_ + 2 + k) for c_ in range(3) for k in (0, 1)])
m, sd = solved(strip.astype(float), strip_links, [q_flat], np.arange(8) < 2, radius=0.02)
check("no vertex moves further than the seeds that draw it along: 3 mm, even where their offer grew in vain",
      sd.tolist() == [False] * 2 + [True] * 2 + [False] * 4 and not m[:2].any()
      and np.allclose(m[2:4, 2], 3.0, atol=0.05) and (m[4:, 2] > 2.0).all() and (m[4:, 2] < 3.001).all(), str(m[::2, 2]))
# two quads cut apart between them; at frame 2 the sides of the cut show 0.002 mm apart, on either side of the end of
# the falloff
x_ = np.array([0.0, 0.0, 10.0, 10.0, 10.0, 10.0, 20.0, 20.0]) / MM
cut_quads = np.stack([x_, np.tile((0.0, 0.001), 4), np.where(x_ > 0, 0.0005, -0.002)], axis=1).astype(np.float32)
cut_quads = cut_quads.astype(float)
later = cut_quads.copy()
later[:2, 2] -= 0.001                                             # the seeds, deepest there
later[2:6, 0] = math.sqrt(0.02 ** 2 - 0.0035 ** 2) + np.array([-1e-6, -1e-6, 1e-6, 1e-6])
high = lambda q_: (np.asarray(q_)[:, 2] * MM, np.zeros(len(q_), bool), np.tile(up, (len(q_), 1)))      # noqa: E731
frames = [shown(cut_quads, high), shown(later, high)]
sd, fr, fz, _ = U.seeds([f.signed for f in frames], [f.ambiguous for f in frames], np.zeros(8, bool))
m = U.solve(cut_quads, np.array([(0, 1), (0, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 7), (6, 7)]), frames, sd, fr, fz,
            1.0, 0.02, MM) * MM
check("a split seam whose sides show on either side of the falloff's end: they move the same", fr[0] == 1
      and m[2].any() and np.array_equal(m[2:4], m[4:6]), str(m[:, 2].round(3)))

# the cut nearer the seeds, only one of its sides 0.011 mm under at frame 2, the other just short of counting as under;
# the last column is protected, so the seed on the cut takes its own move
x_ = np.array([0.0, 0.0, 6.0, 6.0, 6.0, 6.0, 7.0, 7.0]) / MM
cut_quads = np.stack([x_, np.tile((0.0, 0.004), 4), np.where(x_ > 0, 0.0005, -0.002)], axis=1).astype(np.float32)
cut_quads = cut_quads.astype(float)
later = cut_quads.copy()
later[2:6, 2] = np.array([-0.011, -0.011, -0.009, -0.009]) / MM
frames = [shown(cut_quads, high), shown(later, high)]
held_ = np.arange(8) > 5
sd, fr, fz, _ = U.seeds([f.signed for f in frames], [f.ambiguous for f in frames], held_)
m = U.solve(cut_quads, np.array([(0, 1), (0, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 7), (6, 7)]), frames, sd, fr,
            fz | held_, 1.0, 0.02, MM) * MM
check("... and only one of them under the skin: both take the seed's own move, not the longer one of the cloth",
      sd.tolist() == [True] * 4 + [False] * 4 and np.array_equal(m[2:4], m[4:6])
      and np.allclose(m[2:6, 2], 1.011, atol=0.05), str(m[:, 2].round(3)))
strip[4:, 2] = -0.002
stiff = np.tile(np.eye(3), (8, 1, 1))
stiff[4:] *= 0.001                                                # their bones cancel each other out
m, sd = solved(strip.astype(float), strip_links, [q_flat], np.arange(8) < 2, radius=0.02,
               jacobians=lambda ids: stiff[ids])
check("... nor do seeds whose own move can't be carried back to the mesh: they go along with the cloth around",
      sd[2:].all() and np.allclose(m[2:4, 2], 3.0, atol=0.05) and (m[4:, 2] > 2.0).all() and (m[4:, 2] < 3.001).all(),
      str(m[::2, 2]))

# --- a thin slab (1 mm): a seed 0.1 mm inside its upper face, its neighbour 0.05 mm below the lower face
T = 0.001
slab_pts = [(x, y, z) for x in (-L, L) for y in (-L, L) for z in (0.0, T)]
slab = skin_of([(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], slab_pts)
check("the slab is closed and wound outward", not slab.edges.any()
      and querier(slab)(np.array([(0, 0, T / 2)]))[0][0] < 0)
pts = np.array([(0.0, 0.0, T - 0.0001), (0.0001, 0.0, -0.00005)], np.float32).astype(float)
m, sd = solved(pts, np.array([(0, 1)]), [querier(slab)])
check("the slab: the seed goes 1 mm above it, its neighbour on the other side isn't drawn through",
      sd.tolist() == [True, False] and abs(m[0, 2] - 1.1) < 0.05 and not m[1].any(), str(m[:, 2]))

# --- choose: candidates compared where the float32 mesh can put them (4096 m out, a float32 step is 0.488 mm)
X0 = 4096.0
STEP = float(np.spacing(np.float32(X0)))
check("a float32 step at 4096 m is 0.488 mm", abs(STEP * MM - 0.48828125) < 1e-9)


def ramp(points):
    """Clearance by the offset along x from X0, in mm: candidates asked at 0.4 and 0.8 mm (equal, 0.19 mm) land at
    one and two float32 steps, -0.08 and 0.43 mm."""
    off = (np.asarray(points)[:, 0] - X0) * MM
    c = np.interp(off, [0.0, 0.4, 0.48828125, 0.8, 0.9765625], [-0.06, 0.19, -0.08, 0.19, 0.43])
    return c, np.zeros(len(c), bool), np.tile((1.0, 0.0, 0.0), (len(c), 1))


def chosen(start, cand, J, query):
    """carry, then pick by the clearance query gives where each candidate lands (start + J d)."""
    D, ok = U.carry(start, cand, np.ones(cand.shape[:2], bool), J, np.eye(4), start)
    clear = np.array([query(start + np.einsum("nij,nj->ni", J, D[:, k]))[0] for k in range(D.shape[1])]).T
    return U.pick(D, ok, clear, query(start)[0])


start = np.array([(X0, 0.0, 0.0)])
cand = np.array([[(X0, 0, 0), (X0 + 0.0004, 0, 0), (X0 + 0.0008, 0, 0)]])
d, c = chosen(start, cand, np.eye(3)[None], ramp)
check("carry and pick: the candidate that lands clearest wherever it can be stored (two steps, 0.43 mm)",
      np.isclose(d[0, 0], 2 * STEP) and np.isclose(c[0], 0.43), f"{d[0] * MM} mm, {c[0]:.3f}")
d, c = chosen(start, cand[:, :2], np.eye(3)[None], ramp)
check("... and none at all when the only one lands deeper than the start", not d.any() and np.isclose(c[0], -0.06),
      f"{d[0] * MM} mm, {c[0]:.3f}")
D, ok = U.carry(start, np.array([[(X0, 0, 0), (X0 + 0.00012, 0, 0)]]), np.ones((1, 2), bool), 0.4 * np.eye(3)[None],
                np.eye(4), start)
check("... and none when the stored move is over 3 times the move asked for (0.488 mm for 0.12 mm)", not ok.any(),
      f"{D[0, 1] * MM} mm")
d, c = U.pick(np.ones((2, 3, 3)), np.array([[0, 1, 1], [0, 1, 0]], bool), np.array([[9, -0.5, 0.2], [9, -2, 5]]),
              np.array([-1.0, -1.0]))
check("pick: the clearest usable candidate; none when it isn't clearer than the start (the start's 9 mm and an "
      "unusable 5 mm don't count)", d[0].any() and np.isclose(c[0], 0.2) and not d[1].any() and c[1] == -1.0, str(c))

# --- the deepest frame: the skin moves between two frames (frame 0 a wall facing +x, frame 1 a floor facing +y)
frame_skins = [querier(skin_walls(wall(0.0, 1))),
               querier(skin_of([(0, 1, 2, 3)], [(-L, 0, -L), (-L, 0, L), (L, 0, L), (L, 0, -L)]))]
check("frame 1's skin is a floor facing +y", frame_skins[1](np.array([(0, 0.001, 0)]))[0][0] > 0)
pts = np.array([(-0.002, -0.001, 0.0), (-0.001, -0.003, 0.0)])   # a: deepest at frame 0, b at frame 1
signed = np.stack([frame_skins[f](pts)[0] for f in range(2)])
amb = np.zeros_like(signed, bool)
seed, frame, *_ = U.seeds(signed, amb, np.zeros(2, bool))
check("two seeds whose deepest frames differ", seed.all() and frame.tolist() == [0, 1], str(signed))
new = pts.copy()
for f in range(2):
    at = np.flatnonzero(seed & (frame == f))
    new[at], _, _ = push(pts[at], frame_skins[f], 1.0)
check("each takes its own frame's move (a along +X, b along +Y)", np.allclose(new[0], (0.001, -0.001, 0))
      and np.allclose(new[1], (-0.001, 0.001, 0)), str(new * MM))
tally = P.Tally()
for f in range(2):
    s, a, _ = frame_skins[f](new)
    tally.add("G", f, s, a, new)
split = U.after(signed.min(0) < -P.UNDER_MM, tally.meshes["G"]["under"], seed, np.zeros(2, bool))
check("each is reported still under at the other frame, with its depth and frame", split["seeds"].all()
      and abs(tally.worst["depth"] - 1.0) < 1e-4 and tally.worst["frame"] == 0 and tally.worst["vertex"] == 1,
      str(tally.worst))

# --- what stays under after the push
split = U.after(np.array([1, 1, 0, 1, 0], bool), np.array([1, 0, 1, 1, 0], bool), np.array([1, 1, 0, 0, 0], bool),
                np.array([0, 0, 0, 1, 1], bool))
check("after: seeds still under, newly under, protected or frozen", split["seeds"].tolist() == [1, 0, 0, 0, 0]
      and split["new"].tolist() == [0, 0, 1, 0, 0] and split["fixed"].tolist() == [0, 0, 0, 1, 0])

print(f"\n{'ALL PASS' if not fails else f'{fails} FAILED'}")
sys.exit(1 if fails else 0)

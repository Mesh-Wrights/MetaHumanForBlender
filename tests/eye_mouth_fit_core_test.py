"""Eyes and Mouth Fit Check maths (core/eye_mouth_fit.py), in plain Python: no Blender.

python tests/eye_mouth_fit_core_test.py [<head.dna>]

On a made-up lid around a ball: the columns from the rim, the nearest points and signed distances, what counts as a
gap or an overlap against a reference, Fit Lids' move, the colours, the poses a DNA has. With a head DNA with blend
shapes (the template), also on it: against itself nothing is found in any pose; a lid lifted off its eyeball shows a
gap, one pushed into it an overlap, a lower lip pushed into the teeth an overlap, each in mm; Fit Lids puts the lids
back as the reference has them in every pose, the eyeballs and everything off the lids where they were.
"""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import eye_mouth_fit as F  # noqa: E402
from mfb.core import wrap as W  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    detail = str(detail)
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def ball(n=48):
    """(points, triangles) of a ball of radius 1 about the origin."""
    th, ph = np.linspace(0, np.pi, n + 1)[1:-1], np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    p = [[0, 0, 1]] + [[np.sin(t) * np.cos(f), np.sin(t) * np.sin(f), np.cos(t)] for t in th for f in ph] + [[0, 0, -1]]
    m, tris = 2 * n, []
    for j in range(m):
        tris.append((0, 1 + j, 1 + (j + 1) % m))
        tris.append((len(p) - 1, 1 + (n - 2) * m + (j + 1) % m, 1 + (n - 2) * m + j))
    for i in range(n - 2):
        for j in range(m):
            a, b = 1 + i * m + j, 1 + i * m + (j + 1) % m
            tris += [(a, a + m, b), (b, a + m, b + m)]
    return np.array(p, np.float64), np.array(tris, np.intp)


C, FRONT_RINGS, INNER = 24, 8, 7


def lid():
    """(a stand-in for W.Head, its points): a lid around the ball's +Z pole. Ring 0 is its rim, a circle 0.2 off
    the ball; the inner rings turn in behind it and end 0.08 inside the ball; the front rings are the skin outside."""
    points, index = [], {}
    for k in range(-FRONT_RINGS, INNER + 1):
        theta, r = (0.6 + 0.05 * -k, 1.25) if k < 0 else (0.6 + 0.03 * k, 1.2 - 0.04 * k)
        for j in range(C):
            f = 2 * np.pi * j / C
            index[(k, j)] = len(points)
            points.append(r * np.array([np.sin(theta) * np.cos(f), np.sin(theta) * np.sin(f), np.cos(theta)]))
    faces = [[index[(k, j)], index[(k + 1, j)], index[(k + 1, (j + 1) % C)], index[(k, (j + 1) % C)]]
             for k in range(-FRONT_RINGS, INNER) for j in range(C)]
    head = object.__new__(W.Head)
    head.faces, head.count = np.array(faces), len(points)
    sides = np.concatenate([np.roll(head.faces, -k, 1)[:, :2] for k in range(4)])
    head.edges = np.unique(np.sort(sides, axis=1), axis=0)
    head.outside = np.array([k <= 0 for k in range(-FRONT_RINGS, INNER + 1) for _ in range(C)])
    head.loops = {"lid_l": np.array([index[(0, j)] for j in range(C)])}
    head.lines = {"lid_up_l": head.loops["lid_l"][:C // 2 + 1], "lid_low_l": np.append(head.loops["lid_l"][C // 2:],
                                                                                          head.loops["lid_l"][0])}
    return head, np.array(points), index


# --- the columns
head, points, index = lid()
rim = F.RIMS[0]
cols = F.columns(head, points, rims=(rim,))[0]
ring_of = {v: k for (k, j), v in index.items()}
check("columns: the rim, every inner ring and FRONT rings of the skin",
      len(cols.ids) == C * (1 + INNER + F.FRONT) and sorted({ring_of[int(i)] for i in cols.ids}) ==
      list(range(-F.FRONT, INNER + 1)), len(cols.ids))
check("columns: each vertex is in the column of the rim vertex it lies behind or in front of",
      all(cols.column[n] == j for n, i in enumerate(cols.ids.tolist()) for (k, j) in [next(
          key for key, v in index.items() if v == i)]))
check("columns: a lid's columns are those of its line, the corners in both",
      cols.parts["left upper lid"].sum() == C // 2 + 1 and cols.parts["left lower lid"].sum() == C // 2 + 1
      and (cols.parts["left upper lid"] & cols.parts["left lower lid"]).sum() == 2)
shallow = copy.copy(F.DEPTH)
F.DEPTH = 3
check("columns: no deeper than DEPTH rings", len(F.columns(head, points, rims=(rim,))[0].ids) == C * (1 + 3 + F.FRONT))
F.DEPTH = shallow

# --- nearest points and signed distances
bp, bt = ball()
surface = F.Surface(bp, bt)
rng = np.random.default_rng(1)
q = rng.normal(size=(300, 3)) * rng.uniform(0.2, 2.0, (300, 1))
near, tri = surface.nearest(q)
t = bp[bt]
every = F._closest(q, *(np.broadcast_to(t[None, :, i], (len(q), len(bt), 3)) for i in range(3)))
truth = np.linalg.norm(every - q[:, None], axis=2).min(1)
check("nearest: the same as trying every triangle", np.allclose(np.linalg.norm(near - q, axis=1), truth, atol=1e-9),
      float(np.abs(np.linalg.norm(near - q, axis=1) - truth).max()))
s = surface.signed(q)
r = np.linalg.norm(q, axis=1)
check("signed distance: negative inside the ball, positive outside, as far as from a sphere",
      np.all(np.sign(s) == np.sign(r - 1.0)) and np.abs(s - (r - 1.0)).max() < 5e-3, float(np.abs(s - (r - 1)).max()))
open_ball = F.Surface(bp, bt[(bp[bt][:, :, 2] > 0.01).all(1)])          # the upper half: open at the middle
check("signed distance: where the side can't be told (an open edge), it counts as in front",
      (open_ball.signed(np.array([[0.0, 0.0, -0.5]])) > 0).all())

# --- clearance and what counts
c0 = F.clearance(cols, points, surface)
check("clearance: the least of each column, the end of its inner rings 0.08 inside", np.allclose(c0, -0.08, atol=5e-3),
      np.round(c0[:4], 4))
gap, over = F.excess(np.array([0.5, -0.1, 0.3, -0.5, 2.0, 1.0]), np.array([-0.3, -0.3, 0.2, 0.1, 2.5, 1.0]))
check("excess: a gap is how far it stands off beyond the reference (or 0, where that goes in)",
      np.allclose(gap, [0.5, 0.0, 0.1, 0.0, 0.0, 0.0]), gap)
check("excess: an overlap is how deep it goes beyond the reference (or 0, where that stands off)",
      np.allclose(over, [0.0, 0.0, 0.0, 0.5, 0.0, 0.0]), over)
check("excess: the same as the reference is nothing", not np.any(F.excess(c0, c0)))

# --- Fit Lids
lifted = points.copy()
up = np.isin(cols.column, np.flatnonzero(cols.parts["left upper lid"]))[None] & np.ones((1, 1), bool)
moved_ids = cols.ids[up[0]]
lifted[moved_ids] *= (1.0 + 0.1 / np.linalg.norm(lifted[moved_ids], axis=1))[:, None]
c1 = F.clearance(cols, lifted, surface)
gap, over = F.excess(c1, c0)
check("a lid lifted by 0.1 shows a gap of about that on its columns only",
      np.allclose(gap[cols.parts["left upper lid"]], 0.02, atol=6e-3)
      and not gap[~cols.parts["left upper lid"]].any(), np.round(gap, 3))
near_list = F._adjacency(head)
fitted = F.fit(lifted, cols, surface, np.zeros(3), c0, near_list)
c2 = F.clearance(cols, fitted, surface)
check("Fit Lids gives each column the clearance wanted", np.abs(c2 - c0).max() < 1e-3, float(np.abs(c2 - c0).max()))
off = np.ones(head.count, bool)
off[cols.ids] = False
far = np.array([ring_of[i] for i in range(head.count)]) < -F.FRONT - F.FADE
check("Fit Lids: what is further than FADE rings from the columns stays",
      np.abs(fitted - lifted)[far].max(initial=0.0) == 0.0)
check("Fit Lids moves along the ball's radius: the rim's vertices keep their direction from its centre",
      np.allclose(np.cross(fitted[head.loops["lid_l"]], lifted[head.loops["lid_l"]]), 0.0, atol=1e-9))
check("Fit Lids: nothing moves where nothing is off", np.array_equal(F.fit(points, cols, surface, np.zeros(3), c0,
                                                                            near_list, 1e-6), points))
ids, cs, w = F._fade(near_list, cols.ids, cols.column, F.FADE)
rings = np.array([ring_of[int(i)] for i in ids])
check("fade: the rings around the columns, weights falling from near 1 to near 0",
      set(rings.tolist()) <= set(range(-F.FRONT - F.FADE, -F.FRONT)) and np.all((w > 0) & (w < 1))
      and w[rings == -F.FRONT - 1].min() > w[rings == -F.FRONT - 2].max(), sorted(set(rings.tolist())))
check("smoothing a closed loop keeps its mean", np.isclose(F._smooth(np.arange(10.0), 2).mean(), 4.5)
      and np.allclose(F._smooth(np.ones(7), 2), 1.0))

# --- colours
rgba = F.ramp(6, np.array([1, 2, 3, 4]), np.array([0.0, 1.0, -2.0, 0.5]))
check("colours: grey off the columns, white where as the reference, blue at a gap, red at an overlap",
      np.allclose(rgba[0, :3], 0.35) and np.allclose(rgba[1, :3], 0.9) and np.allclose(rgba[2, :3], [0, 0.25, 1])
      and np.allclose(rgba[3, :3], [1, 0.05, 0]) and 0.25 < rgba[4, 2] < 1 and rgba.dtype == np.float32)

# --- poses and parts a DNA has
fake = NS(definition=NS(raw_control_names=[*F.POSES[1].controls, *W.LIPS],
                        mesh_names=["head_lod0_mesh", "teeth_lod0_mesh", "eyeLeft_lod0_mesh", "head_lod1_mesh",
                                    "eyeLeft_lod1_mesh"]),
          meshes=[1, 1, None, 1, 1])
have, lacked = F.poses(fake)
check("poses: those whose controls the DNA has, rest always", [p.name for p in have] == ["rest", "blink",
                                                                                         "lips closed"],
      [p.name for p in have])
check("poses: the others are listed as left out", "look up" in [p.name for p in lacked] and len(have) + len(lacked)
      == len(F.POSES))
check("parts: the mesh at the head's LOD, None when the DNA lacks it",
      F.part_mesh(fake, 0, "teeth") == 1 and F.part_mesh(fake, 0, "eyeLeft") is None
      and F.part_mesh(fake, 3, "eyeLeft") == 4 and F.part_mesh(fake, 3, "teeth") is None)
report = F.Report([F.Finding("left upper lid", F.GAP, 0.5, "blink", 3), F.Finding("left upper lid", F.OVERLAP, 0.1,
                                                                                    "rest", 1)],
                  ["rest", "blink"], [], [], {"left eye": cols}, {("blink", "left eye"): (c1, c0)})
check("report: problems are those beyond the tolerance", [f.kind for f in report.problems(0.2)] == [F.GAP]
      and len(report.problems(0.05)) == 2)
ids, values = report.colours("blink")
check("report: a pose's colours are its columns' gaps (+) and overlaps (-) on their vertices",
      np.array_equal(ids, cols.ids) and np.allclose(values, F.excess(c1, c0)[0][cols.column])
      and report.colours("rest")[0].size == 0)

# --- on a head DNA
if len(sys.argv) > 1:
    from mfb.dna.reader import read_dna
    ref = read_dna(sys.argv[1])
    mi = 0
    rep = F.check(ref, mi)
    check("template against itself: nothing beyond the reference in any pose", not any(f.mm for f in rep.findings)
          and len(rep.poses) == len(F.POSES) and not rep.missing_parts, rep.poses)
    rest = {k: rep.clear[("rest", k)][0] for k in ("left eye", "right eye", "mouth")}
    check("template at rest: the lids go into the eyeballs a little in the middle (hidden), stand off at the corners",
          all(-1.0 < np.median(rest[k]) < 0.0 and rest[k].max() > 2.0 for k in ("left eye", "right eye")),
          {k: (round(float(np.median(v)), 2), round(float(v.max()), 2)) for k, v in rest.items()})
    check("template at rest: the lips stay in front of the teeth", -0.5 < rest["mouth"].min() and
          np.median(rest["mouth"]) > 0.0)
    dna = copy.deepcopy(ref)
    m = dna.meshes[mi]
    h = W.Head(m)
    p = np.asarray(m.positions, np.float64).copy()
    cl, cr, cm = F.columns(h, p)
    mm = F.mm_per_unit(dna)

    def radial(ids, eye, amount_mm):
        e = np.asarray(dna.meshes[F.part_mesh(dna, mi, eye)].positions, np.float64)
        d = p[ids] - (e.min(0) + e.max(0)) / 2
        p[ids] += d / np.linalg.norm(d, axis=1, keepdims=True) * amount_mm / mm
    radial(cl.ids[cl.parts["left upper lid"][cl.column] & ~cl.parts["left lower lid"][cl.column]], "eyeLeft", 1.0)
    radial(cr.ids[cr.parts["right lower lid"][cr.column] & ~cr.parts["right upper lid"][cr.column]], "eyeRight", -0.8)
    p[cm.ids[cm.parts["lower lip"][cm.column]], 2] -= 1.5 / mm                      # pushed back, into the teeth
    m.positions = p.astype(np.float32)
    rep = F.check(dna, mi, ref)
    found = {(f.part, f.kind): f for f in rep.findings}
    check("a lid lifted 1 mm off the eyeball: a gap of 1 mm at rest", abs(found[("left upper lid", F.GAP)].mm - 1.0)
          < 0.1 and found[("left upper lid", F.GAP)].pose == "rest", found[("left upper lid", F.GAP)])
    check("a lid pushed 0.8 mm into the eyeball: an overlap of 0.8 mm",
          abs(found[("right lower lid", F.OVERLAP)].mm - 0.8) < 0.1, found[("right lower lid", F.OVERLAP)])
    check("a lower lip pushed 1.5 mm back: the teeth come through it, worst with the jaw open",
          found[("lower lip", F.OVERLAP)].mm > 0.5, found[("lower lip", F.OVERLAP)])
    check("the parts not touched show nothing beyond the tolerance",
          all(f.mm <= F.TOLERANCE_MM for f in rep.findings if f.part in ("left lower lid", "right upper lid")
              and f.kind == F.GAP), [f for f in rep.findings if f.part in ("left lower lid", "right upper lid")])
    fitted = F.fit_lids(dna, mi, ref)
    check("Fit Lids: the lids moved about as far as they were off",
          0.9 < fitted.moved_mm["left eye"] < 1.3 and 0.7 < fitted.moved_mm["right eye"] < 1.1, fitted.moved_mm)
    check("Fit Lids: each column within 0.05 mm of the reference's clearance",
          max(fitted.left_mm.values()) < 0.05, fitted.left_mm)
    moved = np.linalg.norm(fitted.points - np.asarray(m.positions, np.float64), axis=1) > 0.0
    near_eyes = np.zeros(h.count, bool)
    for c in (cl, cr):
        ids, _, _ = F._fade(F._adjacency(h), c.ids, c.column, F.FADE)
        near_eyes[c.ids] = near_eyes[ids] = True
    check("Fit Lids: only the lids and the skin next to them move", not (moved & ~near_eyes).any())
    m.positions = fitted.points.astype(np.float32)
    rep = F.check(dna, mi, ref)
    check("after Fit Lids: no lid is off in any pose", not any(f.mm > F.TOLERANCE_MM for f in rep.findings
                                                               if "lid" in f.part),
          [f for f in rep.findings if "lid" in f.part and f.mm > F.TOLERANCE_MM])
    check("after Fit Lids: the lip is still reported (Fit Lids fits lids only)",
          any(f.part == "lower lip" and f.mm > 0.5 for f in rep.findings))
    again = F.fit_lids(dna, mi, ref)
    check("Fit Lids again: nothing left to move", max(again.moved_mm.values()) < 0.05, again.moved_mm)
    try:
        other = copy.deepcopy(ref)
        other.meshes[mi].positions = other.meshes[mi].positions[:-1]
        F.check(dna, mi, other)
        check("a reference with another head mesh is refused", False)
    except ValueError:
        check("a reference with another head mesh is refused", True)

print(f"{sum(results)} passed, {len(results) - sum(results)} failed")
sys.exit(0 if all(results) else 1)

"""Plain-Python test of core/ring.py: Ring Fit's finger segments, the finger's width, the ring's shape and placement.

python tests/ring_core_test.py [SKM_Body.dna]

The fingers and rings are made here, so it needs no Epic file: a finger is a closed tube (round, with its joints off
its middle, a neighbour 2 mm away, and a wide palm around its first part), a ring a torus with a stone. With a
MetaHuman body DNA (the archetype's SKM_Body.dna), every segment of both hands is measured and fitted too.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401
from mfb.core import ring as R  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{f' - {detail}' if str(detail) else ''}")


def revolve(profile, sides=64, centre=(0.0, 0.0, 0.0)):
    """A closed surface of revolution around the y axis through `centre`: `profile` is (y, radius) rings, capped at
    both ends. Returns (points, triangles)."""
    pts, tris = [], []
    cx, _, cz = centre
    for y, r in profile:
        for k in range(sides):
            a = 2.0 * np.pi * k / sides
            pts.append((cx + r * np.cos(a), y, cz + r * np.sin(a)))
    n = len(profile)
    for i in range(n - 1):
        for k in range(sides):
            a, b = i * sides + k, i * sides + (k + 1) % sides
            c, d = a + sides, b + sides
            tris += [(a, b, d), (a, d, c)]
    for i, (y, _) in ((0, profile[0]), (n - 1, profile[-1])):
        pts.append((cx, y, cz))
        hub = len(pts) - 1
        for k in range(sides):
            tris.append((hub, i * sides + k, i * sides + (k + 1) % sides))
    return np.array(pts, np.float64), np.array(tris, np.int64)


def join(*meshes):
    pts, tris, off = [], [], 0
    for p, t in meshes:
        pts.append(p)
        tris.append(t + off)
        off += len(p)
    return np.concatenate(pts), np.concatenate(tris)


def torus(major=1.0, minor=0.15, n=48, k=12, stone=False, axis="z"):
    """A ring around `axis` (its own z, or x), with a stone on +y. Returns (points, edges)."""
    verts, edges = [], []
    for i in range(n):
        a = 2.0 * np.pi * i / n
        for j in range(k):
            b = 2.0 * np.pi * j / k
            verts.append(((major + minor * np.cos(b)) * np.cos(a), (major + minor * np.cos(b)) * np.sin(a),
                          minor * np.sin(b)))
            edges += [(i * k + j, ((i + 1) % n) * k + j), (i * k + j, i * k + (j + 1) % k)]
    verts = np.array(verts)
    if stone:
        base = len(verts)
        verts = np.vstack([verts, [[0.0, major + 0.6, 0.0], [0.25, major + 0.25, 0.1], [-0.25, major + 0.25, -0.1]]])
        edges += [(base, base + 1), (base + 1, base + 2), (base + 2, base)]
    if axis == "x":
        verts = verts[:, [2, 1, 0]] * np.array([1.0, 1.0, -1.0])
    return verts, np.array(edges)


# ---------------------------------------------------------------------------------------------- segments

s = R.segment("ring", "BASE", "l")
check("the base of the left ring finger is weighted to ring_01_l, up to ring_02_l",
      (s.joint, s.end, s.before, s.base) == ("ring_01_l", "ring_02_l", "ring_metacarpal_l", True), s)
s = R.segment("index", "MIDDLE", "r")
check("the middle of the right index finger: index_02_r up to index_03_r", (s.joint, s.end, s.base) ==
      ("index_02_r", "index_03_r", False), s)
s = R.segment("pinky", "TIP", "l")
check("the tip ends at the skin, its direction from the joint before", (s.joint, s.end, s.before) ==
      ("pinky_03_l", None, "pinky_02_l"), s)
s, t = R.segment("thumb", "BASE", "l"), R.segment("thumb", "TIP", "r")
check("the thumb's base is thumb_02 (thumb_01 is inside the palm), its tip thumb_03",
      (s.joint, s.end, t.joint, t.end, t.before) == ("thumb_02_l", "thumb_03_l", "thumb_03_r", None, "thumb_02_r"))
try:
    R.segment("thumb", "MIDDLE", "l")
    check("the thumb has no middle segment", False)
except R.Unfit as e:
    check("the thumb has no middle segment: refused, saying to pick Base or Tip", "Base or Tip" in str(e), e)
check("the joints a ring is placed by: the segment's and the hand's",
      R.needed("ring", "TIP", "r") == ["ring_03_r", "ring_02_r", "hand_r", "index_01_r", "middle_01_r", "pinky_01_r"])

# ---------------------------------------------------------------------------------------------- rays and circles

tri = np.array([[[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [0.0, 2.0, 1.0]]])
d = R.ray_distances([[0.2, 0.2, 0.0], [3.0, 3.0, 0.0], [0.2, 0.2, 2.0]], [[0, 0, 1], [0, 0, 1], [0, 0, 1]], tri)
check("a ray meets a triangle at its distance, misses beside it and behind it", np.isclose(d[0], 1.0)
      and np.isinf(d[1]) and np.isinf(d[2]), d)
d = R.ray_distances([[1.0, 1.0, 0.0]], [[0, 0, 1]], np.concatenate([tri, [[[2.0, 0.0, 1.0], [2.0, 2.0, 1.0],
                                                                           [0.0, 2.0, 1.0]]]]))
check("a ray through the edge two triangles share meets them", np.isclose(d[0], 1.0), d)

ang = np.linspace(0, 2 * np.pi, 37)[:-1]
ring_pts = np.column_stack([1.0 + 2.0 * np.cos(ang), -3.0 + 2.0 * np.sin(ang)])
inside = np.random.default_rng(1).uniform(-0.5, 0.5, (40, 2)) + [1.0, -3.0]
c, r = R.enclosing_circle(np.vstack([inside, ring_pts]))
check("the smallest circle around points on a circle (and inside it) is that circle",
      np.allclose(c, [1.0, -3.0], atol=1e-9) and np.isclose(r, 2.0), (c, r))
c, r = R.enclosing_circle([[0, 0], [1, 0], [3, 0], [2, 0]])
check("points in a line: the circle spans the farthest two", np.allclose(c, [1.5, 0]) and np.isclose(r, 1.5), (c, r))
c2, r2 = R.enclosing_circle(np.vstack([inside, ring_pts])[::-1])
check("the same points in another order give the same circle", np.allclose(c2, [1.0, -3.0]) and np.isclose(r2, 2.0))

# ---------------------------------------------------------------------------------------------- a finger

RADIUS = 0.8
finger = revolve([(0.0, RADIUS), (4.0, RADIUS), (8.0, RADIUS * 0.9)])
neighbour = revolve([(0.0, RADIUS), (8.0, RADIUS)], centre=(2 * RADIUS + 0.2, 0.0, 0.0))     # 2 mm away (cm)
points, tris = join(finger, neighbour)
corners = R.near(points, tris, np.zeros(3), 20.0)
joint_off = np.array([0.0, 0.0, 0.25])                  # the joints run 2.5 mm off the finger's middle
sec = R.section(corners, joint_off, [0, 1, 0], [0, 0, 1], R.slices(2.0, 1.0))
check("the finger's width is measured, not its neighbour's 2 mm away", abs(sec.radius - RADIUS) < 0.002 * RADIUS,
      f"{sec.radius:.4f} for {RADIUS}")
check("the ring's middle is the finger's, not the joints' line", np.allclose(sec.centre, [0.0, 2.0, 0.0], atol=2e-3),
      sec.centre.round(4))
sec2 = R.section(corners, joint_off, [0, 1, 0], [0, 0, 1], R.slices(6.0, 1.0))
check("further out, where the finger narrows, the widest slice counts", RADIUS * 0.9 < sec2.radius < RADIUS,
      f"{sec2.radius:.4f}")
try:
    R.section(corners, [0.0, 0.0, 5.0], [0, 1, 0], [0, 0, 1], [2.0])
    check("a line outside the finger is refused", False)
except R.Unfit as e:
    check("a line outside the finger is refused (rays meet no skin)", "isn't closed" in str(e), e)

# ---------------------------------------------------------------------------------------------- the ring

verts, edges = torus(stone=True)
shape = R.ring_shape(verts, edges)
check("a ring's axis goes through its hole", shape is not None and abs(abs(shape.axis[2]) - 1.0) < 1e-6,
      shape and shape.axis.round(4))
check("its inside is the largest circle in the hole", shape is not None and 0.85 * np.cos(np.pi / 48) - 1e-6
      <= shape.inner <= 0.85 + 1e-6, shape and round(shape.inner, 4))
check("its top is towards the stone, its width across the band", shape is not None
      and np.allclose(shape.top, [0, 1, 0], atol=1e-6) and abs(shape.width - 0.3) < 1e-6
      and np.allclose(shape.centre, 0.0, atol=1e-3), shape and (shape.top.round(4), shape.width, shape.centre))
side_ring = R.ring_shape(*torus(axis="x"))
check("a ring made around its own x axis is read so", side_ring is not None and abs(abs(side_ring.axis[0]) - 1) < 1e-6,
      side_ring and side_ring.axis.round(4))
band = torus(major=1.0, minor=0.15)
wide = band[0] * np.array([1.0, 1.0, 6.0])               # a wide band: 1.8 across its width, 2.3 round
wide_shape = R.ring_shape(wide, band[1])
check("a wide band is read around its hole too", wide_shape is not None and abs(abs(wide_shape.axis[2]) - 1) < 1e-6
      and abs(wide_shape.width - 1.8) < 1e-6, wide_shape and (wide_shape.axis.round(3), wide_shape.width))
box = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 2)], np.float64)
check("a box has no hole: not a ring", R.ring_shape(box, np.array([(0, 1), (2, 3), (4, 5), (6, 7)])) is None)
quads = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
box_edges = np.array(sorted({tuple(sorted((q[i], q[i - 1]))) for q in quads for i in range(4)}))
box_tris = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])
check("... nor with all its edges and faces, whose outline goes all the way round",
      len(box_edges) == 12 and R.ring_shape(box, box_edges, box_tris) is None)


def low_poly(sides, inner=1.0, outer=1.2, width=0.5):
    """A ring of a few flat sides around z: (points, edges, triangles), `inner` and `outer` its corners' radii."""
    a = 2.0 * np.pi * np.arange(sides) / sides
    pts = np.array([(r * np.cos(t), r * np.sin(t), z) for r, z in ((inner, -width / 2), (outer, -width / 2),
                    (outer, width / 2), (inner, width / 2)) for t in a])
    faces = [(k * sides + i, k * sides + (i + 1) % sides, (k + 1) % 4 * sides + (i + 1) % sides,
              (k + 1) % 4 * sides + i) for k in range(4) for i in range(sides)]
    edges = sorted({tuple(sorted((f[i], f[i - 1]))) for f in faces for i in range(4)})
    return pts, np.array(edges), np.array([t for a, b, c, d in faces for t in ((a, b, c), (a, c, d))])


rng = np.random.default_rng(3)
for sides in range(4, 13):
    pts, edg, tri3 = low_poly(sides)
    wrong = []
    for look in range(8):
        q = rng.normal(size=4)
        w, x, y, z = q / np.linalg.norm(q) if look else (1.0, 0.0, 0.0, 0.0)
        rot = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        got = R.ring_shape(pts @ rot.T + [3.0, -1.0, 2.0], edg, tri3)
        if got is None or abs(got.inner - np.cos(np.pi / sides)) > 1e-3 or abs(abs(got.axis @ rot[:, 2]) - 1) > 1e-6 \
                or np.abs(got.centre - [3.0, -1.0, 2.0]).max() > 1e-3:
            wrong.append(got and (round(got.inner, 4), got.axis.round(3), got.centre.round(3)))
    check(f"a ring of {sides} sides is one, turned any way: its inside is the circle between its flat sides", not wrong,
          wrong[:2] or f"{np.cos(np.pi / sides):.4f}")
pts, edg, tri3 = low_poly(8)
cap = np.array([(0, i, i + 1) for i in range(1, 7)])
check("... with its hole filled by a face, it isn't", R.ring_shape(pts, edg, np.vstack([tri3, cap])) is None)
disc = np.array([[np.cos(a), np.sin(a), 0.0] for a in ang] + [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
check("a disc (a vertex in the middle) is not a ring", R.ring_shape(disc) is None)

# ---------------------------------------------------------------------------------------------- placing it

m = R.placement(shape, 2.0, [1.0, 2.0, 3.0], [0, 1, 0], [1, 0, 0])
check("the placement turns without mirroring and scales evenly",
      np.isclose(np.linalg.det(m[:3, :3]), 8.0) and np.allclose(m[:3, :3].T @ m[:3, :3], 4.0 * np.eye(3)))
moved = lambda p: m[:3, :3] @ p + m[:3, 3]           # noqa: E731
check("the hole's middle goes to the place, the axis along the finger, the stone up",
      np.allclose(moved(shape.centre), [1, 2, 3]) and np.allclose(m[:3, :3] @ shape.axis / 2.0, [0, 1, 0])
      and np.allclose(m[:3, :3] @ shape.top / 2.0, [1, 0, 0]))
check("turning puts the top round the finger", np.allclose(R.turned([1, 0, 0], [0, 1, 0], 90.0), [0, 0, -1]))
check("rings side by side: middles a width and a spacing apart, the stack's middle where asked",
      np.allclose(R.stack([1.0, 2.0], 5.0, 0.5), [3.75, 5.75]))

f = R.fit(corners, joint_off, [0, 1, 0], [0, 0, 1], shape, 2.0, 0.03)
check("the ring is scaled to clear the finger by the gap", abs(f.scale * shape.inner - (RADIUS + 0.03)) < 0.002,
      f"inside {f.scale * shape.inner:.4f}, finger {f.radius:.4f}")

# ---------------------------------------------------------------------------------------------- a hand

palm = [(-6.0, 3.0), (2.5, 3.0), (3.5, RADIUS), (9.0, RADIUS), (13.0, RADIUS * 0.85), (14.0, 0.3)]
hand_pts, hand_tris = revolve(palm)
at = {"ring_metacarpal_l": np.array([0.0, -4.0, 0.25]), "ring_01_l": np.array([0.0, 0.0, 0.25]),
      "ring_02_l": np.array([0.0, 8.0, 0.25]), "ring_03_l": np.array([0.0, 11.0, 0.25]),
      "hand_l": np.array([0.0, -6.0, 0.0]), "middle_01_l": np.array([1.0, 0.0, 0.0]),
      "index_01_l": np.array([0.0, 0.0, 2.0]), "pinky_01_l": np.array([0.0, 0.0, -2.0])}
span = R.finger_span(at, R.segment("ring", "BASE", "l"), "l", hand_pts, hand_tris)
check("the base segment's free finger starts past the palm", 2.4 <= span.start <= 4.0 and span.end == 8.0,
      f"start {span.start:.2f}, end {span.end}")
check("the back of the hand is square to the finger", abs(span.up @ span.axis) < 1e-9, span.up.round(3))
placed = R.place(span, [shape], 0.0, 0.03)
check("at slide 0 the ring sits just past the palm, sized to the finger", abs(placed[0].fit.radius - RADIUS) < 0.003
      and span.start <= placed[0].middle - placed[0].width / 2.0 + 1e-6, (placed[0].middle, placed[0].fit.radius))
three = R.place(span, [shape, shape, shape], 1.0, 0.03, spacing=0.05)
mids = [p.middle for p in three]
gaps = [mids[i + 1] - mids[i] - (three[i].width + three[i + 1].width) / 2.0 for i in range(2)]
check("three rings go side by side, 0.5 mm apart, the first nearest the hand", np.allclose(gaps, 0.05, atol=1e-6)
      and mids == sorted(mids), (np.round(mids, 3), np.round(gaps, 4)))
many = R.place(span, [shape] * 25, 1.0, 0.03, spacing=0.05)
check("a ring whose middle is past the next knuckle is weighted to the next joint; one across it reaches over it",
      many[-1].joint == "ring_02_l" and many[0].joint == "ring_01_l" and any(p.over == "ring_02_l" for p in many),
      [(round(p.middle, 2), p.joint, p.over) for p in many[-6:]])
tip = R.finger_span(at, R.segment("ring", "TIP", "l"), "l", hand_pts, hand_tris)
check("the tip ends at the fingertip's skin", abs(tip.length - 3.0) < 1e-6 and tip.start == 0.0, tip.length)
try:
    R.place(tip, [shape] * 12, 0.5, 0.03, spacing=0.05)
    check("too many rings for the tip are refused", False)
except R.Unfit as e:
    check("too many rings for the tip are refused", "too wide for the fingertip" in str(e), e)
mirror = {k: v * np.array([-1.0, 1.0, 1.0]) for k, v in at.items()}
left = R.back_of_hand(at, "l")
right = R.back_of_hand({k[:-2] + "_r": v for k, v in mirror.items()}, "r")
check("the back of a mirrored hand is the mirror of the back of the hand", np.allclose(right, left * [-1, 1, 1]),
      (left.round(3), right.round(3)))

# ---------------------------------------------------------------------------------------------- a MetaHuman body

dna_path = sys.argv[1] if len(sys.argv) > 1 else ""
if dna_path and Path(dna_path).exists():
    from mfb.core import body as BD  # noqa: E402
    from mfb.dna.reader import read_dna  # noqa: E402
    dna = read_dna(dna_path, blend_shapes=False, meshes={0})
    at = dict(zip(dna.definition.joint_names, BD.joint_points(dna)))
    mesh = dna.meshes[0]
    pts = np.asarray(mesh.positions, np.float64)
    tris, _ = BD.triangles(mesh)
    cm = 1.0 if dna.descriptor.translation_unit == "cm" else 100.0 if dna.descriptor.translation_unit == "m" else 1.0
    gem = R.ring_shape(*torus(stone=True))
    rows, bad, backs = {}, [], []
    for side in R.SIDES:
        back = R.back_of_hand(at, side)
        for finger in R.FINGERS[1:]:
            j = f"{finger}_01_{side}"
            ax = at[f"{finger}_02_{side}"] - at[j]
            backs.append((float(R.towards(back, ax) @ R.towards(at[f"{finger}_01_mcp_{side}"] - at[j], ax)),
                          float(R.towards(back, ax) @ R.towards(at[f"{finger}_03_in_{side}"] - at[f"{finger}_03_{side}"],
                                                                ax))))
        for finger in R.FINGERS:
            for part in R.SEGMENTS:
                if finger == "thumb" and part == "MIDDLE":
                    continue
                span = R.finger_span(at, R.segment(finger, part, side), side, pts, tris)
                p = R.place(span, [gem], 0.5, 0.03 * cm)[0]
                mm = 10.0 / cm
                rows[(side, finger, part)] = (p.fit.radius * mm, span.start / span.length)
                if not (4.0 <= p.fit.radius * mm <= 11.0) or p.joint != R.segment(finger, part, side).joint:
                    bad.append((side, finger, part, round(p.fit.radius * mm, 2), p.joint))
    check("the back of the hand is the side of the knuckles' helper joints (_mcp), away from the palm's (_03_in)",
          all(a > 0.9 and b < -0.5 for a, b in backs), np.round(backs, 2).tolist())
    check("every segment of both hands takes a ring 8 to 22 mm across, on its own joint", not bad and len(rows) == 28,
          bad or f"{len(rows)} segments")
    base = [rows[("l", f, "BASE")][1] for f in R.FINGERS[1:]]
    check("a base segment's free finger starts a third to two thirds of the way (the web between the fingers)",
          all(0.3 <= b <= 0.7 for b in base), np.round(base, 2))
    sym = max(abs(rows[("l",) + k[1:]][0] - rows[("r",) + k[1:]][0]) for k in rows if k[0] == "l")
    check("the archetype's hands are measured alike, left and right", sym < 0.2, f"{sym:.3f} mm apart at most")
    ring_l = rows[("l", "ring", "BASE")][0]
    check("a ring on the base of the ring finger is a usual ring size (14 to 20 mm inside)",
          14.0 <= 2 * ring_l + 0.6 <= 20.0, f"{2 * ring_l + 0.6:.1f} mm")
elif dna_path:
    check("the body DNA given exists", False, dna_path)
else:
    print("(no body DNA given: the MetaHuman body checks are skipped)")

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)

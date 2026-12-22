"""Plain-Python test of core/hand_shape.py: finger length, knuckle size, finger thickness, palm width and length.

python tests/hand_shape_core_test.py [body.dna]

The hands are made here, so it needs no Epic file: the joints of a MetaHuman hand (names, hierarchy, X along each
bone), with points skinned to them whose right place is known. With a MetaHuman body DNA (the archetype's
SKM_Body.dna), both hands are found on it, and no face of its skin turns over at the sliders' ends.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import hand_shape as H  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{f' - {detail}' if str(detail) else ''}")


# ------------------------------------------------------------------------------------------------ a hand made here

FINGER_X = {"index": 1.5, "middle": 0.0, "ring": -1.5, "pinky": -3.0}


def skeleton():
    """(names, parents, at (J, 3), x axes (J, 3)): two hands along +Y, the left at x > 0, the right mirrored, with a
    forearm above them and a helper joint on a finger."""
    names, parents, at = ["lowerarm_l", "lowerarm_r"], [0, 1], [(20.0, -10.0, 0.0), (-20.0, -10.0, 0.0)]

    def add(name, parent, point):
        names.append(name)
        parents.append(names.index(parent))
        at.append(point)

    for s, m in (("l", 1.0), ("r", -1.0)):
        add(f"hand_{s}", f"lowerarm_{s}", (20.0 * m, 0.0, 0.0))
        add(f"thumb_01_{s}", f"hand_{s}", ((20.0 + 2.5) * m, 1.0, 0.0))
        add(f"thumb_02_{s}", f"thumb_01_{s}", ((20.0 + 4.5) * m, 4.0, 0.0))
        add(f"thumb_03_{s}", f"thumb_02_{s}", ((20.0 + 4.5) * m, 7.0, 0.0))
        for f, x in FINGER_X.items():
            add(f"{f}_metacarpal_{s}", f"hand_{s}", ((20.0 + x * 0.5) * m, 1.0, 0.0))
            add(f"{f}_01_{s}", f"{f}_metacarpal_{s}", ((20.0 + x) * m, 9.0, 0.0))
            add(f"{f}_02_{s}", f"{f}_01_{s}", ((20.0 + x) * m, 13.0, 0.0))
            add(f"{f}_03_{s}", f"{f}_02_{s}", ((20.0 + x) * m, 15.5, 0.0))
        add(f"index_02_bulge_{s}", f"index_02_{s}", ((20.0 + 1.5) * m, 14.0, 0.5))
    at = np.array(at, np.float64)
    x_axes = np.zeros_like(at)
    for j, p in enumerate(parents):
        step = at[j] - at[p]
        x_axes[j] = step / np.linalg.norm(step) if np.linalg.norm(step) > 0 else (0, 1, 0)
    return names, parents, at, x_axes


NAMES, PARENTS, AT, XA = skeleton()
IX = {n: j for j, n in enumerate(NAMES)}


def skinned(points):
    """skin_joints, skin_weights of a list of (point, {joint name: weight})."""
    return [np.array([IX[n] for n in w], np.int64) for _, w in points], [np.array(list(w.values())) for _, w in points]


def on(name, along, around=(0.0, 0.0, 0.0)):
    """A point `along` cm from a joint along +Y, moved by `around`."""
    return AT[IX[name]] + np.array([0.0, along, 0.0]) + np.array(around, np.float64)


def run(hand, shape, points):
    sj, sw = skinned(points)
    verts = np.arange(len(points))
    w = H.weights(hand, sj, sw, verts)
    return H.reshape(hand, shape, np.array([p for p, _ in points]), w)


def main():
    hands = H.find_hands(NAMES, PARENTS, AT, XA)
    check("both hands are found", set(hands) == {"l", "r"})
    left = hands["l"]
    check("a hand: 6 palm joints, 14 digit segments, a helper follows its segment",
          len(left.palm) == 6 and len(left.segments) == 14
          and left.columns[left.owner[IX["index_02_bulge_l"]]] == IX["index_02_l"]
          and left.owner[IX["lowerarm_l"]] == -1, (len(left.palm), len(left.segments)))
    gone = [n for n in NAMES if n != "ring_02_l"]
    keep = [j for j, n in enumerate(NAMES) if n != "ring_02_l"]
    remap = {j: k for k, j in enumerate(keep)}
    par = [remap.get(PARENTS[j], 0) for j in keep]
    check("a missing joint: no hand on that side, the other is still found",
          set(H.find_hands(gone, par, AT[keep], XA[keep])) == {"r"})
    wrong = list(PARENTS)
    wrong[IX["index_02_l"]] = IX["hand_l"]
    check("a segment that hangs from another joint: no hand", H.find_hand(NAMES, wrong, AT, XA, "l") is None)

    pts = [(on("index_02_l", 1.0, (0.4, 0, 0.3)), {"index_02_l": 1.0}),
           (on("index_03_l", 1.5, (0.0, 0, 0.5)), {"index_03_l": 1.0}),
           (on("middle_01_l", 2.0, (0.0, 0, 0.7)), {"middle_01_l": 1.0}),
           (on("hand_l", 3.0, (1.0, 0, 1.0)), {"hand_l": 1.0}),
           (on("hand_l", -2.0, (0.5, 0, 1.0)), {"hand_l": 0.5, "lowerarm_l": 0.5}),
           (on("lowerarm_l", 2.0), {"lowerarm_l": 1.0}),
           (on("index_02_l", 0.5, (0, 0, 0.6)), {"index_02_bulge_l": 1.0}),
           (on("thumb_02_l", 1.0, (0.3, 0, 0)), {"thumb_02_l": 1.0}),
           (on("thumb_01_l", 1.0), {"thumb_01_l": 1.0})]
    rest = np.array([p for p, _ in pts])
    same = run(left, H.Shape(), pts)
    check("neutral: every point stays, bit for bit", np.array_equal(same, rest))

    # ---------------------------------------------------------------------------------------- finger length
    out = run(left, H.Shape(finger_length=1.3), pts)
    j = H.new_joints(left, H.Shape(finger_length=1.3))
    seg = [np.linalg.norm(j[IX[f"index_0{k + 1}_l"]] - j[IX[f"index_0{k}_l"]]) for k in (1, 2)]
    check("Finger Length 1.3: each segment 1.3 times as long, the knuckle at the palm stays",
          np.allclose(seg, [4.0 * 1.3, 2.5 * 1.3]) and np.allclose(j[IX["index_01_l"]], AT[IX["index_01_l"]]), seg)
    want = AT[IX["index_01_l"]] + [0.4, 4.0 * 1.3 + 1.0 * 1.3, 0.3]
    check("a point on a segment: carried by its base joint, its distance along the bone scaled, across it kept",
          np.allclose(out[0], want), out[0] - want)
    check("the last segment scales along its joint's X axis",
          np.allclose(out[1], AT[IX["index_01_l"]] + [0, (4.0 + 2.5 + 1.5) * 1.3, 0.5]), out[1])
    check("the palm, the forearm and the thumb don't move",
          np.allclose(out[3:6], rest[3:6]) and np.allclose(out[7:9], rest[7:9]))
    check("a helper joint's skin follows its segment",
          np.allclose(out[6], AT[IX["index_01_l"]] + [0, 4.0 * 1.3 + 0.5 * 1.3, 0.6]), out[6])
    j = H.new_joints(left, H.Shape(finger_length=1.1, index_length=1.2))
    check("one finger: Index on top of Finger Length (1.32), the middle finger 1.1",
          np.isclose(np.linalg.norm(j[IX["index_02_l"]] - j[IX["index_01_l"]]), 4.0 * 1.32)
          and np.isclose(np.linalg.norm(j[IX["middle_02_l"]] - j[IX["middle_01_l"]]), 4.0 * 1.1))
    j = H.new_joints(left, H.Shape(thumb_length=1.5))
    check("Thumb Length: its two outer segments, not its metacarpal nor the fingers",
          np.isclose(np.linalg.norm(j[IX["thumb_03_l"]] - j[IX["thumb_02_l"]]), 4.5)
          and np.allclose(j[IX["thumb_02_l"]], AT[IX["thumb_02_l"]])
          and np.allclose(j[IX["index_03_l"]], AT[IX["index_03_l"]]))
    out = run(left, H.Shape(finger_length=0.7), pts)
    check("shorter fingers: the same, scaled down", np.allclose(out[0], AT[IX["index_01_l"]] + [0.4, 0.7 * 5.0, 0.3]))

    # ---------------------------------------------------------------------------------------- the palm
    shape = H.Shape(palm_length=1.2)
    j = H.new_joints(left, shape)
    out = run(left, shape, pts)
    check("Palm Length 1.2: the knuckles move 1.2 times as far from the wrist, the fingers keep their length",
          np.allclose(j[IX["middle_01_l"]] - AT[IX["hand_l"]], 1.2 * (AT[IX["middle_01_l"]] - AT[IX["hand_l"]]))
          and np.isclose(np.linalg.norm(j[IX["middle_02_l"]] - j[IX["middle_01_l"]]), 4.0)
          and np.allclose(j[IX["hand_l"]], AT[IX["hand_l"]]))
    check("the fingers' skin goes with them; the palm's scales from the wrist; behind the wrist nothing moves",
          np.allclose(out[0] - rest[0], [0, 1.8, 0]) and np.allclose(out[3] - rest[3], [0, 0.6, 0])
          and np.allclose(out[4], rest[4]) and np.allclose(out[5], rest[5]))
    shape = H.Shape(palm_width=1.25)
    j = H.new_joints(left, shape)
    gap = np.linalg.norm(j[IX["index_01_l"]] - j[IX["pinky_01_l"]])
    out = run(left, shape, pts)
    check("Palm Width 1.25: the knuckles 1.25 times as far apart, the middle line and the wrist stay",
          np.isclose(gap, 4.5 * 1.25) and np.allclose(j[IX["middle_01_l"]], AT[IX["middle_01_l"]])
          and np.isclose(j[IX["index_01_l"]][0], AT[IX["index_01_l"]][0] + 1.5 * 0.25)
          and np.allclose(j[IX["hand_l"]], AT[IX["hand_l"]]) and np.allclose(out[4], rest[4]), gap)
    check("Palm Width comes in from the wrist: half way into its ramp, part of it",
          0 < (out[3] - rest[3])[0] < 0.25 * 1.0, out[3] - rest[3])

    # ---------------------------------------------------------------------------------------- thickness, knuckles
    shape = H.Shape(finger_thickness=1.5)
    out = run(left, shape, pts)
    check("Finger Thickness 1.5: across the bone 1.5 times as far, along it the same",
          np.allclose(out[0], AT[IX["index_02_l"]] + [0.6, 1.0, 0.45]), out[0] - AT[IX["index_02_l"]])
    out = run(left, shape, [(on("index_02_l", -2.0, (0, 0, 0.5)), {"index_02_l": 1.0})])
    check("... and fades out behind the knuckle", np.allclose(out[0], on("index_02_l", -2.0, (0, 0, 0.5))))
    ring = [(on("index_02_l", 0.0, (0.5 * np.cos(a), 0, 0.5 * np.sin(a))), {"index_01_l": 0.5, "index_02_l": 0.5})
            for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)]
    mid = [(on("index_02_l", 1.25, (0.5, 0, 0)), {"index_02_l": 1.0})]
    other = [(p - AT[IX["index_02_l"]] + AT[IX["middle_02_l"]], {"middle_01_l": 0.5, "middle_02_l": 0.5})
             for p, _ in ring]
    palm = [(on("index_01_l", 0.0, (0, 0, 0.5)), {"index_metacarpal_l": 1.0})]
    out = run(left, H.Shape(knuckle_size=1.4), ring + mid + palm + other)
    r = np.linalg.norm((out[:12] - AT[IX["index_02_l"]])[:, [0, 2]], axis=1)
    check("Knuckle Size 1.4: the skin at a knuckle 1.4 times as far from the bone", np.allclose(r, 0.7), r)
    alone = run(left, H.Shape(knuckle_size=1.4), other)
    check("... less half way along the segment, not on the palm's skin, and the next finger's only by its own",
          np.linalg.norm(out[12] - mid[0][0]) < 0.2 * 0.2 and np.allclose(out[13], palm[0][0])
          and np.allclose(out[14:], alone), out[12] - mid[0][0])
    tube = [(on("index_02_l", y, (0.5 * np.cos(a), 0, 0.5 * np.sin(a))), {"index_02_l": 1.0})
            for y in np.linspace(0.2, 2.0, 10) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
    sj, sw = skinned(tube)
    x = np.array([q for q, _ in tube])
    w = H.weights(left, sj, sw, np.arange(len(tube)))
    quads = [(i * 16 + k, i * 16 + (k + 1) % 16, (i + 1) * 16 + k) for i in range(9) for k in range(16)]
    edges = H.edges_among(quads, np.arange(len(tube)))
    shape = H.Shape(finger_thickness=1.3, finger_length=1.2)
    soft, hard = H.reshape(left, shape, x, w, edges), H.reshape(left, shape, x, w)
    bare = H.reshape(left, H.Shape(finger_length=1.2), x, w, edges)
    check("on a mesh, thickness is smoothed a little: most of it kept, the length not at all",
          0.85 < np.linalg.norm(soft - bare, axis=1).mean() / np.linalg.norm(hard - bare, axis=1).mean() <= 1.0
          and np.allclose(bare, H.reshape(left, H.Shape(finger_length=1.2), x, w))
          and np.array_equal(H.reshape(left, H.Shape(), x, w, edges), x) and len(edges) == 9 * 16 * 3,
          np.linalg.norm(soft - bare, axis=1).mean() / np.linalg.norm(hard - bare, axis=1).mean())

    # ---------------------------------------------------------------------------------------- weights, sides
    half = [(on("index_02_l", 1.0), {"index_02_l": 0.5, "lowerarm_l": 0.5})]
    out = run(left, H.Shape(finger_length=1.3), half)
    full = run(left, H.Shape(finger_length=1.3), [(on("index_02_l", 1.0), {"index_02_l": 1.0})])
    check("half skinned to the hand: half the move", np.allclose(out[0], (full[0] + half[0][0]) / 2))
    right = hands["r"]
    out = run(right, H.Shape(finger_length=1.3), pts)
    check("the right hand's shape doesn't move the left hand's skin", np.allclose(out, rest))
    jr = H.new_joints(right, H.Shape(finger_length=1.3, palm_width=1.2))
    jl = H.new_joints(left, H.Shape(finger_length=1.3, palm_width=1.2))
    mirrored = all(np.allclose(jr[IX[NAMES[k].replace("_l", "_r")]] * [-1, 1, 1], jl[k]) for k in jl)
    check("the right hand is the left one mirrored", mirrored)

    # ---------------------------------------------------------------------------------------- matches
    shape = H.Shape(finger_length=1.2, palm_length=1.1)
    at = AT.copy()
    for k, p in H.new_joints(left, shape).items():
        at[k] = p
    check("joints where a shape takes them: it matches, with no shift",
          np.allclose(H.matches(left, shape, at, 0.01), 0) and H.matches(left, H.Shape(), at, 0.01) is None)
    moved = at.copy()
    moved[left.joints] += [1.0, 2.0, 3.0]
    check("the hand moved as a whole: it matches, with that shift",
          np.allclose(H.matches(left, shape, moved, 0.01), [1, 2, 3]))
    moved[IX["ring_03_l"]] += [0, 0, 0.5]
    check("one joint off by more than the tolerance: no match", H.matches(left, shape, moved, 0.1) is None)
    check("Shape.of: the fields given, the others 1; neutral",
          H.Shape.of({"palm_width": 1.2, "other": 3}) == H.Shape(palm_width=1.2) and H.Shape().neutral()
          and not H.Shape(knuckle_size=1.01).neutral() and "thumb_length" in H.FIELDS)

    if len(sys.argv) > 1:
        real(sys.argv[1])


def real(path):
    from mfb.core import body as B
    from mfb.core.skeleton import local_matrices, world_matrices
    from mfb.dna.reader import read_dna
    dna = read_dna(path, blend_shapes=False)
    d, m = dna.definition, dna.meshes[0]
    world = world_matrices(local_matrices(np.asarray(d.neutral_translations, np.float64), d.neutral_rotations,
                                          degrees=dna.descriptor.rotation_unit == "degrees"), d.joint_parents)
    hands = H.find_hands(d.joint_names, d.joint_parents, world[:, :3, 3], world[:, :3, 0])
    check("the MetaHuman body: both hands found", set(hands) == {"l", "r"})
    p = np.asarray(m.positions, np.float64)
    tris = B.triangles(m)[0]

    def normals(q):
        n = np.cross(q[tris[:, 1]] - q[tris[:, 0]], q[tris[:, 2]] - q[tris[:, 0]])
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    before = normals(p)
    worst, moved_out = 0, 0
    ends = [H.Shape(**{f: v}) for f in H.FIELDS for v in (0.7, 1.4)]
    ends += [H.Shape(knuckle_size=1.5, finger_thickness=1.3), H.Shape(knuckle_size=0.6, finger_thickness=0.7),
             H.Shape(finger_length=1.4, knuckle_size=1.5, finger_thickness=1.3, palm_width=1.3, palm_length=0.9,
                     thumb_length=1.3)]
    for side, hand in hands.items():
        verts = H.hand_vertices(hand, m.skin_joints)
        w = H.weights(hand, m.skin_joints, m.skin_weights, verts)
        edges = H.edges_among(tris, verts)
        for shape in ends:
            new = p.copy()
            new[verts] = H.reshape(hand, shape, p[verts], w, edges)
            worst = max(worst, int(((before * normals(new)).sum(1) < 0).sum()))
            moved_out += int(np.any(new[np.setdiff1d(np.arange(len(p)), verts)] != p[np.setdiff1d(np.arange(len(p)),
                                                                                                 verts)]))
    check("no face of the skin turns over at the sliders' ends, on either hand", worst == 0, worst)
    check("only the hands' vertices move", moved_out == 0)
    hand = hands["l"]
    j = H.new_joints(hand, H.Shape(finger_length=1.3))
    ix = {n: k for k, n in enumerate(d.joint_names)}
    a, b, c = (world[ix[f"index_0{k}_l"], :3, 3] for k in (1, 2, 3))
    check("the index finger's tip joint moves out by 0.3 of the two segments before it",
          np.isclose(np.linalg.norm(j[ix["index_03_l"]] - c), 0.3 * (np.linalg.norm(b - a) + np.linalg.norm(c - b)),
                     rtol=0.05))


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
    check("the suite ran to the end", False)
print(f"{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)

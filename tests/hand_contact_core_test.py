"""Hand Contact Check maths (core/hand_contact.py), without Blender.

python tests/hand_contact_core_test.py [body.dna]

The hands are found from a MetaHuman body's joint names and hierarchy (its fingers' correctives under their
fingers, the metacarpals in the palm); a body without hand joints is refused. On a small skin whose answers are known:
a torso tube whose far end is the left forearm, a box for the right hand and one for the head. Left-hand points in
the torso, the head and the right hand are in the body, the face and the other hand, as deep as built; one inside
the forearm cut off is ambiguous, not a contact; one resting on the skin is less deep than Min Depth. Then the
contacts over frames: a run of frames is one contact at its deepest frame, a gap starts another, and the lines,
the stored record, the summary and the colours. With a MetaHuman body DNA (the archetype's SKM_Body.dna), its
hands are found on it: some 4,800 vertices each, every finger and the palm, and none of the head's joints.
The nearest points come from a brute-force search here, in place of Blender's BVH tree.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.dna / mfb.core without Blender)
from mfb.core import hand_contact as H  # noqa: E402
from mfb.core import penetration as P  # noqa: E402

fails = 0


def check(label, cond, detail=""):
    global fails
    fails += not cond
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if str(detail) else ''}")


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


def nearest(points, tris, at):
    """(nearest points, indices into tris) by brute force."""
    q, ti = [], []
    for p in np.asarray(at, float):
        best = (np.inf, None, -1)
        for i, (a, b, c) in enumerate(points[tris]):
            x = closest_on_triangle(p, a, b, c)
            d = np.linalg.norm(p - x)
            if d < best[0]:
                best = (d, x, i)
        q.append(best[1])
        ti.append(best[2])
    return np.array(q), np.array(ti)


# ---------------------------------------------------------------- the joints

JOINTS = [("root", None), ("spine_01", "root"), ("head", "spine_01")]
for s in "lr":
    JOINTS += [(f"clavicle_{s}", "spine_01"), (f"upperarm_{s}", f"clavicle_{s}"), (f"lowerarm_{s}", f"upperarm_{s}"),
               (f"lowerarm_twist_01_{s}", f"lowerarm_{s}"), (f"hand_{s}", f"lowerarm_{s}"),
               (f"wrist_inner_{s}", f"hand_{s}"), (f"thumb_01_{s}", f"hand_{s}"), (f"thumb_02_{s}", f"thumb_01_{s}"),
               (f"thumb_02_half_{s}", f"thumb_02_{s}"), (f"index_metacarpal_{s}", f"hand_{s}"),
               (f"index_metacarpal_slide_{s}", f"index_metacarpal_{s}"),
               (f"index_01_{s}", f"index_metacarpal_{s}"), (f"index_01_half_{s}", f"index_01_{s}"),
               (f"index_01_palm_{s}", f"index_01_half_{s}"), (f"index_02_{s}", f"index_01_{s}"),
               (f"pinky_metacarpal_{s}", f"hand_{s}"), (f"pinky_01_{s}", f"pinky_metacarpal_{s}"),
               (f"pinky_03_{s}", f"pinky_01_{s}")]
NAMES = [n for n, _ in JOINTS]
PARENTS = [NAMES.index(p) if p else i for i, (_, p) in enumerate(JOINTS)]
J = {n: i for i, n in enumerate(NAMES)}

side, part = H.joint_parts(NAMES, PARENTS)
want = {"root": (-1, -1), "upperarm_l": (-1, -1), "lowerarm_l": (0, -1), "lowerarm_twist_01_r": (1, -1),
        "hand_l": (0, H.PALM), "wrist_inner_r": (1, H.PALM), "thumb_01_l": (0, H.PARTS.index("thumb")),
        "thumb_02_half_l": (0, H.PARTS.index("thumb")), "index_metacarpal_l": (0, H.PALM),
        "index_metacarpal_slide_r": (1, H.PALM), "index_01_palm_l": (0, H.PARTS.index("index")),
        "index_02_r": (1, H.PARTS.index("index")), "pinky_metacarpal_l": (0, H.PALM),
        "pinky_03_r": (1, H.PARTS.index("pinky"))}
got = {n: (int(side[J[n]]), int(part[J[n]])) for n in want}
check("joints: the forearm and hand of each side, each finger's correctives in their finger, the metacarpals and "
      "the wrist in the palm", got == want, {n: (got[n], want[n]) for n in want if got[n] != want[n]})
check("joints: a body without a hand joint (or a hand not under its forearm) isn't a MetaHuman body's",
      H.joint_parts([n for n in NAMES if n != "hand_r"], [0] * (len(NAMES) - 1)) is None
      and H.joint_parts(["lowerarm_l", "hand_l", "lowerarm_r", "hand_r"], [0, 1, 2, 2]) is None)

most = H.most_weighted([[1, 2], [3, 4], [5, 0]], [[0.2, 0.8], [0.5, 0.5], [0.0, 0.0]])
check("most weighted: the joint with the most weight, the first of a tie, -1 with none", most.tolist() == [2, 3, -1])

# ---------------------------------------------------------------- a skin: torso and left forearm, right hand, head


def tube(x_rings, half):
    """A closed square tube along x: rings of 4 points at each x, quads between, a cap at each end (wound out)."""
    pts = [(x, y, z) for x in x_rings for (y, z) in ((-half, -half), (half, -half), (half, half), (-half, half))]
    tris = []
    for r in range(len(x_rings) - 1):
        a, b = 4 * r, 4 * (r + 1)
        for k in range(4):
            i, j = a + k, a + (k + 1) % 4
            tris += [(i, j, b + (k + 1) % 4), (i, b + (k + 1) % 4, b + k)]
    last = 4 * (len(x_rings) - 1)
    tris += [(0, 3, 2), (0, 2, 1), (last, last + 1, last + 2), (last, last + 2, last + 3)]
    return np.array(pts, float), np.array(tris)


def box(centre, half):
    pts, tris = tube([-half, half], half)
    return pts + np.asarray(centre, float), tris


torso, torso_t = tube([0.0, 50.0, 60.0, 100.0], 20.0)
torso_j = [J["spine_01"]] * 8 + [J["lowerarm_l"]] * 8                       # x = 60 and 100: the left forearm
rhand, rhand_t = box((0.0, 100.0, 0.0), 10.0)
loose = np.array([(20, 0, 17), (0, -100, 18), (5, 100, 0), (55, 0, 19), (20, 0, 19.8), (30, 0, 30)], float)
loose_j = [J["index_02_l"], J["index_02_l"], J["thumb_02_l"], J["index_01_l"], J["index_02_l"], J["hand_l"]]
head, head_t = box((0.0, -100.0, 0.0), 20.0)

body_pts = np.concatenate([torso, rhand, loose])
body_t = np.concatenate([torso_t, rhand_t + len(torso)])
body_most = np.array(torso_j + [J["hand_r"]] * 8 + loose_j)
hands = H.Hands.from_weights(NAMES, PARENTS, body_most)
lv = hands.vertices(0)
check("hands: the left hand's vertices are the loose points, the right hand's its box",
      lv.tolist() == list(range(24, 30)) and hands.vertices(1).tolist() == list(range(16, 24)))

points = np.concatenate([body_pts, head])
tris = np.concatenate([body_t, head_t + len(body_pts)])
groups = np.r_[np.zeros(len(body_pts), int), np.ones(len(head), int)]
head_tri = np.r_[np.zeros(len(body_t), bool), np.ones(len(head_t), bool)]
n_head = len(head)
arm = np.r_[hands.arm, np.full(n_head, -1)]
prt = np.r_[hands.part, np.full(n_head, -1)]
kept, kinds, cut = H.surface_for(0, tris, arm, prt, head_tri)
dropped = sorted(set(range(len(tris))) - set(kept.tolist()))
check("surface: the left forearm's triangles are left out, the band to it too (8 + its cap 2)",
      len(dropped) == 18 and all((arm[tris[t]] == 0).any() for t in dropped), len(dropped))
check("surface: the head's are the face, the right hand's the other hand, the rest the body",
      {H.KINDS[k] for k in kinds[head_tri[kept]]} == {H.FACE}
      and {H.KINDS[k] for k in kinds[(kept >= len(torso_t)) & (kept < len(body_t))]} == {H.OTHER_HAND}
      and {H.KINDS[k] for k in kinds[kept < len(torso_t)]} == {H.BODY})
check("surface: the cut is the ring at x = 50", np.flatnonzero(cut).tolist() == [4, 5, 6, 7])
k_r, kinds_r, _ = H.surface_for(1, tris, arm, prt, head_tri)
check("surface: for the right hand, its own box is left out and the left forearm stays, as the body",
      len(k_r) == len(tris) - 12 and H.KINDS.index(H.OTHER_HAND) not in kinds_r)

skin = P.Skin(points, tris, groups, P.WELD_MM)
at = points[lv]
q, ti = nearest(points, tris[kept], at)
t = kept[ti]
signed, amb = skin.classify(at, q, t, 1.0)
amb |= H.on_cut(points, tris[t], q, cut)
check("signed: 3 mm in the torso, 2 in the head, 5 in the right hand, 0.2 resting, outside the palm",
      np.allclose(signed[[0, 1, 2, 4]], [-3, -2, -5, -0.2]) and signed[5] > 0, np.round(signed, 2))
check("signed: the point inside the forearm cut off is nearest the cut, ambiguous", amb.tolist() == [0, 0, 0, 1, 0, 0],
      amb)
q2, ti2 = nearest(points, tris[kept], [(40, 0, 19), (52, 0, 19.9)])
check("cut: a point nearest a triangle by the cut but inside it is told; one nearest the cut ring isn't",
      H.on_cut(points, tris[kept[ti2]], q2, cut).tolist() == [False, True])
found, unsure = H.hits(0, lv, hands.part[lv], signed, amb, kinds[ti])
got = sorted((h.part, h.kind, round(h.depth, 3), h.vertices.tolist()) for h in found)
idx, thumb = H.PARTS.index("index"), H.PARTS.index("thumb")
check("hits: the index in the body (3 mm) and the face (2 mm), the thumb in the other hand (5 mm); the resting one "
      "and the ambiguous one aren't", got == sorted([(idx, H.BODY, 3.0, [24]), (idx, H.FACE, 2.0, [25]),
                                                     (thumb, H.OTHER_HAND, 5.0, [26])]), got)
check("hits: the ambiguous one as deep as a hit is said apart", unsure.tolist() == [0, 0, 0, 1, 0, 0])
found2, _ = H.hits(0, lv, hands.part[lv], signed, amb, kinds[ti], min_depth=0.1, wanted=(H.FACE, H.BODY))
check("hits: Min Depth 0.1 counts the resting one; Other Hand off leaves the thumb out",
      sorted((h.kind, h.vertices.tolist()) for h in found2) == [(H.BODY, [24, 28]), (H.FACE, [25])],
      [(h.kind, h.vertices.tolist()) for h in found2])
found3, _ = H.hits(1, [7, 8], [0, 0], [-4.0, -1.0], [False, False], H.KINDS.index(H.PROP), "Cup")
check("hits: a prop's, by its name", len(found3) == 1 and (found3[0].kind, found3[0].name, found3[0].side)
      == (H.PROP, "Cup", 1) and found3[0].vertices.tolist() == [7, 8])

# ---------------------------------------------------------------- contacts over frames


def hit(side, part, kind, depth, verts=(1,), name=""):
    return H.Hit(side, part, kind, name, np.array(verts), np.full(len(verts), float(depth)))


c = H.Contacts()
c.add(0, 10, [hit(0, idx, H.FACE, 1.0)])
c.add(1, 12, [hit(0, idx, H.FACE, 3.0, (1, 2)), hit(1, H.PALM, H.BODY, 0.8)])
c.add(2, 14, [hit(0, idx, H.FACE, 2.0)])
c.add(3, 16, [])
c.add(4, 18, [hit(0, idx, H.FACE, 0.6), hit(1, H.PALM, H.PROP, 4.0, name="Cup")])
res = c.result()
lines = [x.line() for x in res]
check("contacts: a run of frames is one contact at its deepest frame; out for a frame, the next is another; the "
      "deepest first", lines == ["Right palm in Cup: 4.0 mm at frame 18",
                                 "Left index in the face: 3.0 mm at frame 12 (frames 10-14)",
                                 "Right palm in the body: 0.8 mm at frame 12",
                                 "Left index in the face: 0.6 mm at frame 18"], lines)
check("contacts: the deepest frame's vertices and how many frames", res[1].vertices.tolist() == [1, 2]
      and res[1].frames == 3 and res[3].frames == 1)
check("contacts: the other hand is named", H.Contact(0, thumb, H.OTHER_HAND, "", 1, 1, 1, 2.5, np.array([3]),
                                                       np.array([2.5])).line() == "Left thumb in the right hand: "
      "2.5 mm at frame 1")
back = H.Contact.from_record(res[1].record())
check("contacts: stored and read back", back.line() == res[1].line() and back.vertices.tolist() == [1, 2]
      and back.frames == 3 and np.allclose(back.depths, [3.0, 3.0]))
check("summary: how many, of which hands, the deepest", H.summary(res, "10-18", "the face") ==
      "4 contacts of the left and right hands (frame 10-18); deepest: Right palm in Cup: 4.0 mm at frame 18")
check("summary: none", H.summary([], "1", H.targets_text({H.FACE, H.BODY, H.PROP}, ["Cup"]))
      == "No part of the hands goes into the face, the body and Cup (frame 1)")
check("targets: one, or none", H.targets_text({H.OTHER_HAND}) == "the other hand" and H.targets_text(set()) == "nothing")
rgba = H.colours(5, [1, 3], [1.0, 10.0])
check("colours: grey-blue off the contact, yellow-ish when shallow, red at 5 mm and deeper",
      np.allclose(rgba[0, :3], (0.3, 0.4, 0.55)) and rgba[1, 1] > 0.5 and np.allclose(rgba[3, :3], (1, 0, 0))
      and rgba.shape == (5, 4))

# ---------------------------------------------------------------- a MetaHuman body

if len(sys.argv) > 1:
    from mfb.dna import reader
    d = reader.read_dna(sys.argv[1])
    names, parents = d.definition.joint_names, d.definition.joint_parents
    m = d.meshes[0]
    k = max(len(w) for w in m.skin_weights)
    jj = np.zeros((len(m.skin_weights), k), np.int64)
    ww = np.zeros((len(m.skin_weights), k))
    for i, (js, ws) in enumerate(zip(m.skin_joints, m.skin_weights)):
        jj[i, :len(js)], ww[i, :len(ws)] = js, ws
    hb = H.Hands.from_weights(names, parents, H.most_weighted(jj, ww))
    counts = [len(hb.vertices(s)) for s in (0, 1)]
    check("MetaHuman body: each hand some 4,800 vertices", all(4000 < n < 6000 for n in counts), counts)
    check("MetaHuman body: every finger and the palm on each hand",
          all(set(hb.part[hb.vertices(s)].tolist()) == set(range(len(H.PARTS))) for s in (0, 1)))
    js, jp = H.joint_parts(names, parents)
    check("MetaHuman body: no torso or head joint is of a hand or forearm",
          all(js[names.index(n)] == -1 for n in ("spine_05", "neck_01", "head", "upperarm_l", "clavicle_r")))
    fore = [int(((hb.arm == s) & (hb.part < 0)).sum()) for s in (0, 1)]
    check("MetaHuman body: the forearms (left out of each hand's body) some 1,300 vertices each",
          all(1000 < n < 1800 for n in fore), fore)
else:
    print("(no body DNA given: the MetaHuman body checks are skipped)")

print(f"\n{'ALL PASSED' if not fails else f'{fails} FAILED'}")
sys.exit(1 if fails else 0)

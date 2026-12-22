"""Finger Controls maths (core/fingers.py), in plain Python: no Blender.

python tests/fingers_core_test.py [SKM_Body.dna]

A hand is made here, as a MetaHuman's is built (each joint a translation and an Euler rotation from its parent, X
along the finger, the fingers a little bent at rest about Z), and its mirror for the right hand. Each turn of each
slider moves the joint's tip the way it says: a curl toward the palm, a spread away from the middle finger (the middle
toward the index, the thumb away from the index), Thumb Across toward the palm. With a MetaHuman body DNA (the
archetype's SKM_Body.dna), the same is checked on its hands, and the axes are the ones a MetaHuman hand bends on.
"""
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import fingers as F  # noqa: E402
from mfb.core.skeleton import local_matrices, world_matrices  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if str(detail) else ''}")


# --- a hand, as the DNA has its joints: (name, parent, translation, Euler degrees)
def hand_joints(side):
    out = [("hand", None, (0, 0, 0), (0, 0, 0))]
    for f, z in (("index", 2.0), ("middle", 0.7), ("ring", -0.7), ("pinky", -2.0)):
        out += [(f"{f}_metacarpal", "hand", (3, 0, z), (0, 0, 0)),
                (f"{f}_01", f"{f}_metacarpal", (4, 0, 0), (0, 0, 20)),
                (f"{f}_02", f"{f}_01", (4, 0, 0), (0, 0, 12)),
                (f"{f}_03", f"{f}_02", (2, 0, 0), (0, 0, 4))]
    out += [("thumb_01", "hand", (1, 0.5, 2.5), (-90, -45, 0)),     # in the plane of the palm, toward the index
            ("thumb_02", "thumb_01", (4, 0, 0), (0, 0, 20)),
            ("thumb_03", "thumb_02", (2.4, 0, 0), (0, 0, 10))]
    return [(F.joint(n, side), F.joint(p, side) if p else None, t, r) for n, p, t, r in out]


def rest_of(joints):
    names = [j[0] for j in joints]
    parents = [names.index(p) if p else i for i, (_, p, _, _) in enumerate(joints)]
    local = local_matrices(np.array([j[2] for j in joints], float), np.array([j[3] for j in joints], float))
    world = world_matrices(local, np.array(parents))
    return {n: world[i] for i, n in enumerate(names)}


def mirrored(rest, side_from, side_to):
    """The other hand: positions and frames mirrored across the YZ plane (the frames stay right-handed)."""
    m = np.diag([-1.0, 1.0, 1.0, 1.0])
    return {n[:-1] + side_to: m @ mat @ m for n, mat in rest.items() if n.endswith("_" + side_from)}


def tip(rest, name):
    """Where the end of a joint's segment is: the next joint of its finger, or past the last one as far again as half
    the segment before it (a joint's X axis runs along the finger on the left hand, back up it on the right)."""
    base, side = name[:-2], name[-1]
    finger, seg = base.rsplit("_", 1)
    nxt = F.joint(f"{finger}_0{int(seg) + 1}", side) if seg.isdigit() else None
    if nxt in rest:
        return rest[nxt][:3, 3]
    prev = rest[F.joint(f"{finger}_0{int(seg) - 1}", side)][:3, 3]
    return rest[name][:3, 3] + 0.5 * (rest[name][:3, 3] - prev)


def moved(rest, turn, value):
    """How the tip of the turn's joint moves when what the sliders give is `value`."""
    m = rest[turn.joint]
    r, at = m[:3, :3], m[:3, 3]
    v = tip(rest, turn.joint) - at
    a = turn.radians * value
    return r @ F.rotation(turn.axis, a) @ r.T @ v - v


def palm_of(rest, side):
    """The palm side: where the bent fingers' tips are from their knuckles, across the line of the metacarpals."""
    out = np.zeros(3)
    for f in ("index", "middle", "ring", "pinky"):
        a, b = rest[F.joint(f"{f}_01", side)][:3, 3], tip(rest, F.joint(f"{f}_03", side))
        along = a - rest[F.joint(f"{f}_metacarpal", side)][:3, 3]
        along /= np.linalg.norm(along)
        out += (b - a) - along * ((b - a) @ along)
    return out / np.linalg.norm(out)


def ways(rest, side, label):
    """Every turn moves the tip the way its slider says."""
    turns = F.plan(rest, side)
    palm = palm_of(rest, side)
    p01 = {f: rest[F.joint(f"{f}_01", side)][:3, 3] for f in F.FINGERS}
    bad = []
    for t in turns:
        d = moved(rest, t, 1.0)
        f = t.joint.split("_")[0]
        if t.kind == "curl" and f == "thumb":       # the thumb curls in the plane of the palm, toward the pinky
            want = p01["pinky"] - tip(rest, t.joint)
        elif t.kind in ("curl", "across"):
            want = palm
        elif f == "thumb":
            want = tip(rest, F.joint("thumb_03", side)) - p01["index"]
        else:
            other, sign = {"index": ("middle", 1), "middle": ("index", -1), "ring": ("middle", 1),
                           "pinky": ("ring", 1)}[f]
            want = sign * (p01[f] - p01[other])
        if d @ want <= 0:
            bad.append(f"{t.joint} {t.kind}")
    check(f"{label}: each turn moves the tip its way (curl, Thumb Across: toward the palm, the thumb's curl toward the "
          f"pinky; spread: away from the middle finger)", not bad, ", ".join(bad))
    curls = [t for t in turns if t.kind == "curl"]
    shares = {f: [abs(t.radians) for t in curls if t.joint.startswith(f)] for f in F.FINGERS if f != "thumb"}
    check(f"{label}: Curl turns the three joints of each finger, the last two a little less than the first",
          len(curls) == 15 and all(len(r) == 3 and r[0] > r[1] > r[2] for r in shares.values()),
          f"{len(curls)} curl turns")
    check(f"{label}: a spread per finger, Thumb Across on thumb_01 only",
          sorted(t.joint for t in turns if t.kind == "spread") == sorted(F.joint(f"{f}_01", side) for f in F.FINGERS)
          and [t.joint for t in turns if t.kind == "across"] == [F.joint("thumb_01", side)])
    return turns


left = rest_of(hand_joints("l"))
turns = ways(left, "l", "made hand, left")
right = mirrored(left, "l", "r")
right_turns = ways(right, "r", "made hand, right (mirrored)")
check("the mirrored hand turns about the same frame axes", [(t.joint[:-1], t.kind, t.axis) for t in turns]
      == [(t.joint[:-1], t.kind, t.axis) for t in right_turns])
check("on the made hand, each joint curls about its Z axis (as it is bent at rest), exactly",
      all(t.axis == 2 and t.fit > 0.999 for t in turns if t.kind == "curl" and not t.joint.startswith("thumb_01")),
      [(t.joint, t.axis, round(t.fit, 3)) for t in turns if t.kind == "curl" and t.axis != 2])
order = [(t.joint, t.kind) for t in turns if t.joint == "index_01_l"]
check("a joint takes its spread before its curl", order == [("index_01_l", "spread"), ("index_01_l", "curl")], order)

# --- the sliders together
t_index = next(t for t in turns if t.joint == "index_02_l" and t.kind == "curl")
t_thumb = next(t for t in turns if t.joint == "thumb_02_l" and t.kind == "curl")
t_across = next(t for t in turns if t.kind == "across")
t_ring = next(t for t in turns if t.joint == "ring_01_l" and t.kind == "spread")
t_middle = next(t for t in turns if t.joint == "middle_01_l" and t.kind == "spread")
check("Fist curls a finger as Curl does, the thumb half way", F.amount(t_index, {"fist": 1.0}) == 1.0
      and F.amount(t_thumb, {"fist": 1.0}) == 0.5 and F.amount(t_across, {"fist": 1.0}) == F.FIST_ACROSS)
check("Curl and Fist together are held to Curl's range",
      F.amount(t_index, {"curl_index": 1.0, "fist": 1.0}) == 1.0
      and F.amount(t_index, {"curl_index": -1.0}) == F.CURL_RANGE[0])
check("Spread All spreads the ring half as far, the middle not at all",
      F.amount(t_ring, {"spread_all": 1.0}) == 0.5 and F.amount(t_middle, {"spread_all": 1.0}) == 0.0
      and F.amount(t_ring, {"spread_ring": 0.25, "spread_all": 1.0}) == 0.75)
check("a turn at 1 is its share of degrees", math.isclose(abs(t_index.radians), math.radians(F.CURL_DEGREES["index"][1])))
rng = np.random.default_rng(3)
worst = 0.0
for t in turns:
    for _ in range(20):
        vals = {n: float(rng.uniform(-1.5, 1.5)) for n in F.SLIDER_NAMES}
        got = eval(F.expression(t), {"__builtins__": {}, "min": min, "max": max}, dict(vals))
        worst = max(worst, abs(got - F.angle(t, vals)))
check("the driver expression gives the angle the maths does", worst < 1e-9, f"worst {worst:.2e}")


def plain(t):
    text = F.expression(t)
    for word in sorted([n for n, _ in t.inputs] + ["min", "max"], key=len, reverse=True):
        text = text.replace(word, "")
    return re.fullmatch(r"[0-9.e+\-*(), ]*", text) is not None


check("a driver expression is only numbers, + * min max and the slider names (a Blender simple expression)",
      all(plain(t) for t in turns), F.expression(t_index))
base = F.rotation(0, 0.3) @ F.rotation(1, -0.2)
vals = {"curl_index": 0.6, "spread_index": -0.4}
jt = F.by_joint(turns)["index_01_l"]
want = base @ F.rotation(jt[0].axis, F.angle(jt[0], vals)) @ F.rotation(jt[1].axis, F.angle(jt[1], vals))
check("a joint's turns come after its own rotation, in order", np.allclose(F.turned(base, jt, vals), want))
check("sliders at 0 leave a joint's own rotation", np.allclose(F.turned(base, jt, {}), base))
names = [s.name for s in F.sliders()]
check("13 sliders per hand: Curl and Spread per finger, Fist, Spread All, Thumb Across",
      len(names) == 13 == len(set(names)) and {"fist", "spread_all", "thumb_across"} <= set(names)
      and all(f"curl_{f}" in names and f"spread_{f}" in names for f in F.FINGERS))

# --- hands that can't have them
gone = dict(left)
del gone["ring_02_l"]
try:
    F.plan(gone, "l")
    check("a hand without a finger joint is refused", False)
except F.FingerError as exc:
    check("a hand without a finger joint is refused, naming it", "ring_02_l" in str(exc), exc)
try:
    F.plan(left, "r")
    check("a side whose joints aren't there is refused", False)
except F.FingerError as exc:
    check("a side whose joints aren't there is refused", "hand_r" in str(exc), exc)
flat = rest_of([(n, p, t, (0, 0, 0) if "thumb_01" not in n else r) for n, p, t, r in hand_joints("l")])
try:
    F.plan(flat, "l")
    check("straight fingers are refused: which way they curl can't be told", False)
except F.FingerError as exc:
    check("straight fingers are refused: which way they curl can't be told", "straight" in str(exc), exc)
one = rest_of([(n, p, t, (0, 0, 0) if n.startswith("middle_0") else r) for n, p, t, r in hand_joints("l")])
check("a straight finger among bent ones curls as they do",
      [t.axis for t in F.plan(one, "l") if t.joint.startswith("middle") and t.kind == "curl"] == [2, 2, 2])
diag = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)          # a turn that takes Z to the diagonal: no axis is near
k = np.cross([0, 0, 1], diag)
a = math.asin(np.linalg.norm(k))
k = k / np.linalg.norm(k)
kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
q = np.eye(3) + math.sin(a) * kx + (1 - math.cos(a)) * kx @ kx
odd = {n: m.copy() for n, m in left.items()}
odd["ring_02_l"][:3, :3] = odd["ring_02_l"][:3, :3] @ q.T
try:
    F.plan(odd, "l")
    check("a joint frame with no axis near its turn's is refused", False)
except F.FingerError as exc:
    check("a joint frame with no axis near its turn's is refused, naming it", "ring_02_l" in str(exc), exc)

# --- a MetaHuman body
dna_path = sys.argv[1] if len(sys.argv) > 1 else ""
if dna_path:
    from mfb.dna.reader import read_dna
    dna = read_dna(dna_path, geometry=False)
    d = dna.definition
    local = local_matrices(np.asarray(d.neutral_translations, np.float64), d.neutral_rotations,
                           degrees=dna.descriptor.rotation_unit == "degrees")
    world = world_matrices(local, d.joint_parents)
    rest = {n: world[i] for i, n in enumerate(d.joint_names)}
    for side in F.SIDES:
        mh = ways(rest, side, f"MetaHuman body, side {side}")
        fingers = [t for t in mh if not t.joint.startswith("thumb")]
        check(f"MetaHuman {side}: the fingers curl about Z and spread about Y",
              all(t.axis == (2 if t.kind == "curl" else 1) for t in fingers),
              [(t.joint, t.kind, t.axis) for t in fingers if t.axis != (2 if t.kind == "curl" else 1)])
        check(f"MetaHuman {side}: every finger turn is about a frame axis (fit 0.999 or more), the thumb's 0.85",
              all(t.fit > 0.999 for t in fingers) and all(t.fit > 0.85 for t in mh),
              min((round(t.fit, 3), t.joint, t.kind) for t in mh))
        check(f"MetaHuman {side}: the thumb's 02 and 03 curl about Z, Thumb Across about Y",
              [t.axis for t in mh if t.joint[:-2] in ("thumb_02", "thumb_03")] == [2, 2]
              and [t.axis for t in mh if t.kind == "across"] == [1])
    left_mh, right_mh = F.plan(rest, "l"), F.plan(rest, "r")
    check("MetaHuman: both hands turn their joints the same way (Unreal's hands have the same local frames)",
          [(t.axis, round(t.radians, 9)) for t in left_mh] == [(t.axis, round(t.radians, 9)) for t in right_mh])
else:
    print("(no body DNA given: the MetaHuman hand isn't checked)")

print(f"{sum(results)} passed, {len(results) - sum(results)} failed")
sys.exit(0 if all(results) else 1)

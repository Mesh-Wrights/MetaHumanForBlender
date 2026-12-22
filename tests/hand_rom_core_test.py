"""Hand Range of Motion maths (core/hand_rom.py), without Blender.

python tests/hand_rom_core_test.py

On a made-up DNA and a made-up pair of hands whose answers are known: which RBF poses count as hand correctives (twist
solvers, other joints, the rest pose and poses of joints on both sides left out), the poses of the animation (every
corrective reached at its own angle, the wrist's two "up" poses each its own, a segment without a corrective curled
by the default, a corrective of two joints a pose of its own), and the directions of the poses made from the rest
frames, found by moving the fingers' joints: the spread opens the fingers in the plane of the palm, the thumb crosses
the palm toward the little finger's knuckle on the palm's side, the wrist turns toward the thumb and the little
finger. Then the sections, one hand or both, a body without hand joints, and the timing.
"""
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.dna / mfb.core without Blender)
from mfb.core import hand_rom as H  # noqa: E402
from mfb.core import rbf as R  # noqa: E402

fails = 0


def check(label, cond, detail=""):
    global fails
    fails += not cond
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if str(detail) else ''}")


# ------------------------------------------------------------------------------------------------ a made-up hand
# A hand lying palm down, the fingers along +Y. Every joint's frame: X along the finger (+Y), Z the axis a curl turns
# about (-X: a positive turn takes +Y to -Z, toward the palm), Y = Z x X (-Z). The left hand's thumb is at +X.
FRAME = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])        # columns: local X, Y, Z
KNUCKLE = {"index": (2.0, 8.0, 0.0), "middle": (0.0, 8.3, 0.0), "ring": (-2.0, 8.0, 0.0), "pinky": (-4.0, 7.5, 0.0)}
THUMB = ((2.5, 2.0, -1.0), (4.0, 4.0, -1.5), (5.0, 6.0, -1.5))


def rest_of(side):
    sx = 1.0 if side == "l" else -1.0           # the right hand: the left one's mirror image across X = 0
    pos = {"hand": (0.0, 0.0, 0.0)}
    for f, (x, y, z) in KNUCKLE.items():
        for k, s in enumerate(H.SEGMENTS):
            pos[f"{f}_{s}"] = (x, y + (0.0, 4.0, 6.5)[k], z)
    for k, s in enumerate(H.SEGMENTS):
        pos[f"thumb_{s}"] = THUMB[k]
    out = {}
    for base, (x, y, z) in pos.items():
        m = np.eye(4)
        m[:3, :3] = FRAME
        m[:3, 3] = (sx * x, y, z)
        out[f"{base}_{side}"] = m
    return out


REST = {**rest_of("l"), **rest_of("r")}


def z_quat(deg):            # about local Z, as (x, y, z, w): how a DNA stores a joint's quaternion
    h = math.radians(deg) / 2
    return [0.0, 0.0, math.sin(h), math.cos(h)]


def fake_dna(solvers):
    """solvers: [(name, [driver joints], distance method, [(pose name, [x, y, z, w per driver])])]"""
    raw, poses, out = [], [], []
    for name, drivers, method, ps in solvers:
        idx = []
        for j in drivers:
            for c in ("qx", "qy", "qz", "qw"):
                raw.append(f"{j}.{c}")
                idx.append(len(raw) - 1)
        values, pidx = [], []
        for pname, q in [("default", [0, 0, 0, 1] * len(drivers))] + ps:
            poses.append(NS(name=pname))
            pidx.append(len(poses) - 1)
            values += list(q)
        out.append(NS(name=name, raw_control_indices=np.array(idx), raw_control_values=np.array(values, np.float32),
                      pose_indices=np.array(pidx), distance_method=method))
    return NS(definition=NS(raw_control_names=raw), rbf=NS(solvers=out, poses=poses))


SOLVERS = []
for side in ("l", "r"):
    SOLVERS += [
        (f"index_{side}_01", [f"index_01_{side}"], R.DIST_SWING,
         [(f"index_{side}_01_curl_070", z_quat(70)), (f"index_{side}_01_push_090", z_quat(-90))]),
        (f"index_{side}_02", [f"index_02_{side}"], R.DIST_SWING, [(f"index_{side}_02_curl_080", z_quat(80))]),
        (f"index_{side}_03", [f"index_03_{side}"], R.DIST_QUATERNION, [(f"index_{side}_03_curl_090", z_quat(90))]),
        (f"middle_{side}_01", [f"middle_01_{side}"], R.DIST_SWING, [(f"middle_{side}_01_curl_065", z_quat(65))]),
        (f"index_{side}_01_half", [f"index_01_{side}"], R.DIST_TWIST, [(f"index_{side}_01_half_curl_120",
                                                                         z_quat(120))]),
        (f"hand_{side}", [f"hand_{side}"], R.DIST_SWING,
         [(f"hand_{side}_up_90", z_quat(-90)), (f"hand_{side}_down_90", z_quat(90)), (f"hand_{side}_up_20",
                                                                                    z_quat(-20))]),
        (f"calf_{side}", [f"calf_{side}"], R.DIST_SWING, [(f"calf_{side}_back_90", z_quat(90))]),
    ]
SOLVERS += [("pair_l", ["index_01_l", "middle_01_l"], R.DIST_QUATERNION, [("pair_l_both_030", z_quat(30) * 2)]),
            ("across", ["index_01_l", "index_01_r"], R.DIST_QUATERNION, [("across_030", z_quat(30) * 2)]),
            ("pinky_l_01", ["pinky_01_l"], R.DIST_SWING, [("pinky_l_01_twisty_045", [math.sin(math.radians(22.5)),
                                                                                     0, 0,
                                                                                     math.cos(math.radians(22.5))])])]
DNA = fake_dna(SOLVERS)


def to_matrix(q):
    return H.to_matrix(q)


def posed(rotations, rest=REST):
    """Every joint's position with the rotations given (joint -> local quaternion), down each finger's chain from the
    wrist, and each finger's tip (past its 03 by as much as 02-03)."""
    out = {}
    for side in ("l", "r"):
        hand = f"hand_{side}"
        h_rest = rest[hand]
        h_rot = h_rest[:3, :3] @ to_matrix(rotations.get(hand, H.IDENTITY)) @ h_rest[:3, :3].T
        hp = h_rest[:3, 3]
        out[hand] = hp
        for f in H.FINGERS:
            chain = [f"{f}_{s}_{side}" for s in H.SEGMENTS]
            pts = [rest[j][:3, 3] for j in chain]
            pts.append(pts[2] + (pts[2] - pts[1]))
            world = h_rot.copy()
            cur = hp + h_rot @ (pts[0] - hp)
            out[chain[0]] = cur
            for k, j in enumerate(chain):
                f_rest = rest[j][:3, :3]
                world = world @ f_rest @ to_matrix(rotations.get(j, H.IDENTITY)) @ f_rest.T
                cur = cur + world @ (pts[k + 1] - pts[k])
                out[chain[k + 1] if k < 2 else f"{f}_tip_{side}"] = cur
    return out


def pose(poses, label):
    return next((p for p in poses if p.label == label), None)


# ------------------------------------------------------------------------------------------------ joints, correctives

check("hand joint names are read, others aren't",
      H.parse_joint("index_02_l") == ("index", "02", "l") and H.parse_joint("hand_r") == ("hand", None, "r")
      and H.parse_joint("hand_01_l") is None and H.parse_joint("index_l") is None
      and H.parse_joint("index_02_half_l") is None and H.parse_joint("calf_l") is None)

cors = H.correctives(DNA)
names = [c.pose for c in cors]
check("the correctives: the hand solvers' poses, the rest pose, twist solvers, other joints and both sides at once "
      "left out", sorted(names) == sorted(
          [f"{n}" for s in ("l", "r") for n in (f"index_{s}_01_curl_070", f"index_{s}_01_push_090",
                                                f"index_{s}_02_curl_080", f"index_{s}_03_curl_090",
                                                f"middle_{s}_01_curl_065", f"hand_{s}_up_90", f"hand_{s}_down_90",
                                                f"hand_{s}_up_20")] + ["pair_l_both_030", "pinky_l_01_twisty_045"]),
      names)
by = {c.pose: c for c in cors}
c = by["index_l_01_push_090"]
check("a corrective: its side, finger, kind and the rotation of its joint as (w, x, y, z)",
      (c.side, c.group, c.kind) == ("l", "index", "push")
      and np.allclose(c.rotations["index_01_l"], [math.cos(math.radians(45)), 0, 0, -math.sin(math.radians(45))]),
      c)
check("its angle", abs(by["hand_l_up_20"].degrees - 20) < 1e-4 and abs(c.degrees - 90) < 1e-4)
check("a pose of two joints, or named with no kind, is of kind 'other'",
      by["pair_l_both_030"].kind == "other" and by["pinky_l_01_twisty_045"].kind == "other")
axes = H.curl_axes(cors)
check("each segment curls about the axis of its correctives (Z), a finger without any about another finger's",
      np.allclose(axes["index_02_l"], [0, 0, 1]) and np.allclose(axes["ring_03_r"], [0, 0, 1])
      and np.allclose(axes["hand_l"], [0, 0, 1]))

# ------------------------------------------------------------------------------------------------ the poses

poses = H.plan(cors, REST, ("l",), H.SECTIONS)
labels = [p.label for p in poses]
check("the left hand's poses, in order", labels == [
    "Thumb curl", "Index curl", "Index push", "Middle curl", "Ring curl", "Pinky curl", "Pinky pinky_l_01_twisty_045",
    "pair_l_both_030", "Spread", "Fist", "Thumb across the palm", "Wrist down", "Wrist up 20°", "Wrist up 90°",
    "Wrist toward the thumb", "Wrist toward the little finger"], labels)
check("every corrective of the left hand is reached, at its own angle",
      H.unreached(cors, poses, ("l",)) == [] and all(
          any(np.allclose(p.rotations.get(j, [9] * 4), q) for p in poses if c.pose in p.reaches)
          for c in cors if c.side == "l" for j, q in c.rotations.items()))
ic = pose(poses, "Index curl")
check("Index curl: its three segments at their correctives", ic.reaches == [
    "index_l_01_curl_070", "index_l_02_curl_080", "index_l_03_curl_090"] and set(ic.rotations) == {
    "index_01_l", "index_02_l", "index_03_l"})
mc = pose(poses, "Middle curl")
check("Middle curl: its first segment at its corrective (65), the others by the default curl (80, 90)",
      [round(H.degrees_of(mc.rotations[f"middle_{s}_l"])) for s in H.SEGMENTS] == [65, 80, 90]
      and mc.reaches == ["middle_l_01_curl_065"])
check("a finger with no corrective curls by the defaults",
      [round(H.degrees_of(pose(poses, "Thumb curl").rotations[f"thumb_{s}_l"])) for s in H.SEGMENTS]
      == list(map(round, H.CURL_DEGREES["thumb"])))
check("the default curl turns toward the palm, like the correctives",
      posed(pose(poses, "Ring curl").rotations)["ring_02_l"][2] < -3)
check("the wrist's two 'up' poses each have a pose, the smaller first",
      pose(poses, "Wrist up 20°").reaches == ["hand_l_up_20"] and pose(poses, "Wrist up 90°").reaches == [
          "hand_l_up_90"])
check("no pose moves the right hand", all(j.endswith("_l") for p in poses for j in p.rotations))
check("a pose's rotation has w >= 0 (keys interpolate the short way)",
      all(q[0] >= 0 for p in poses for q in p.rotations.values()))

rest_pos = posed({})
sp = posed(pose(poses, "Spread").rotations)
check("Spread: the index goes toward the thumb, the ring and pinky away from it, the middle stays",
      sp["index_tip_l"][0] > rest_pos["index_tip_l"][0] + 1 and sp["ring_tip_l"][0] < rest_pos["ring_tip_l"][0] - 1
      and sp["pinky_tip_l"][0] < rest_pos["pinky_tip_l"][0] - 1 and "middle_01_l" not in pose(poses,
                                                                                            "Spread").rotations)
check("Spread: in the plane of the palm", all(abs(sp[f"{f}_tip_l"][2]) < 1e-6 for f in ("index", "ring", "pinky")))
check("Spread: the thumb goes away from the index", np.linalg.norm(sp["thumb_tip_l"] - sp["index_01_l"])
      > np.linalg.norm(rest_pos["thumb_tip_l"] - rest_pos["index_01_l"]) + 1)
th = posed(pose(poses, "Thumb across the palm").rotations)
knuckle = REST["pinky_01_l"][:3, 3]
check("Thumb across: the thumb's tip goes to the little finger's knuckle, off the palm on its side",
      np.linalg.norm(th["thumb_tip_l"] - knuckle) < 0.4 * np.linalg.norm(rest_pos["thumb_tip_l"] - knuckle)
      and th["thumb_tip_l"][2] < -1.0, (th["thumb_tip_l"], knuckle))
fist = pose(poses, "Fist")
fp = posed(fist.rotations)
check("Fist: every segment of every finger curled toward the palm, the thumb half across",
      len(fist.rotations) == 15 and all(fp[f"{f}_tip_l"][2] < -2 for f in ("index", "middle", "ring", "pinky"))
      and abs(H.degrees_of(fist.rotations["thumb_01_l"])
              - 0.5 * H.degrees_of(pose(poses, "Thumb across the palm").rotations["thumb_01_l"])) < 1e-6)
wt = posed(pose(poses, "Wrist toward the thumb").rotations)
wl = posed(pose(poses, "Wrist toward the little finger").rotations)
check("Wrist toward the thumb and toward the little finger: in the plane of the palm, by their angles",
      wt["middle_tip_l"][0] > 1 and wl["middle_tip_l"][0] < -1 and abs(wt["middle_tip_l"][2]) < 1e-6
      and abs(H.degrees_of(pose(poses, "Wrist toward the thumb").rotations["hand_l"]) - 20) < 1e-6
      and abs(H.degrees_of(pose(poses, "Wrist toward the little finger").rotations["hand_l"]) - 30) < 1e-6)
check("Wrist down: toward the palm", posed(pose(poses, "Wrist down").rotations)["middle_tip_l"][2] < -5)

# ------------------------------------------------------------------------------------------------ options

both = H.plan(cors, REST, ("l", "r"), H.SECTIONS)
bl = pose(both, "Index curl")
check("both hands: a pose moves both where both have it",
      {j[-1] for j in bl.rotations} == {"l", "r"} and len(bl.reaches) == 6)
check("both hands: every corrective of both is reached", H.unreached(cors, both, ("l", "r")) == [])
spr = posed(pose(both, "Spread").rotations)
check("the right hand: the index toward its thumb (at -X), the pinky away",
      spr["index_tip_r"][0] < rest_pos["index_tip_r"][0] - 1 and spr["pinky_tip_r"][0] > rest_pos["pinky_tip_r"][0] + 1)
thr = posed(pose(both, "Thumb across the palm").rotations)
check("the right hand: the thumb across its palm",
      np.linalg.norm(thr["thumb_tip_r"] - REST["pinky_01_r"][:3, 3])
      < 0.4 * np.linalg.norm(rest_pos["thumb_tip_r"] - REST["pinky_01_r"][:3, 3]))
right = H.plan(cors, REST, ("r",), H.SECTIONS)
check("the right hand only: no left joint, and no pose of the left hand's own correctives",
      all(j.endswith("_r") for p in right for j in p.rotations) and pose(right, "pair_l_both_030") is None)
only = H.plan(cors, REST, ("l",), ["FIST", "WRIST"])
check("the sections asked for only, in their order",
      [p.section for p in only] == ["FIST"] + ["WRIST"] * 5, [p.label for p in only])
check("without the finger poses, their correctives aren't reached (said)",
      "index_l_01_curl_070" in H.unreached(cors, only, ("l",)))
check("nothing asked for: no pose", H.plan(cors, REST, ("l",), []) == [])
nodna = H.plan([], REST, ("l",), H.SECTIONS)
check("a body without correctives: curl and wrist by the defaults, no push",
      [p.label for p in nodna if p.section in ("FINGERS", "WRIST")] == [
          "Thumb curl", "Index curl", "Middle curl", "Ring curl", "Pinky curl", "Wrist down", "Wrist up",
          "Wrist toward the thumb", "Wrist toward the little finger"]
      and posed(pose(nodna, "Wrist down").rotations)["middle_tip_l"][2] < -3)
scaled = {j: np.diag([2.0, 2.0, 2.0, 1.0]) @ m for j, m in REST.items()}
scaled_pose = H.plan(cors, scaled, ("l",), ["THUMB"])[0]
check("a scaled armature gives the same rotations",
      H.angle_between(scaled_pose.rotations["thumb_01_l"],
                      pose(poses, "Thumb across the palm").rotations["thumb_01_l"]) < 1e-6)
partial = {j: m for j, m in REST.items() if j != "ring_02_l"}
try:
    H.plan(cors, partial, ("l",), H.SECTIONS)
    said = ""
except H.HandRomError as exc:
    said = str(exc)
check("a body without a hand joint is refused, naming it", "ring_02_l" in said, said)
check("... while the other hand still works", len(H.plan(cors, partial, ("r",), H.SECTIONS)) > 0)
twin = H.plan(H.correctives(fake_dna(SOLVERS + [("hand_l_b", ["hand_l"], R.DIST_SWING,
                                                  [("hand_l_up_20b", z_quat(-20))])])), REST, ("l",), ["WRIST"])
check("two poses under one label both play", [p.label for p in twin][:4] == [
    "Wrist down", "Wrist up 20°", "Wrist up 20° (2)", "Wrist up 90°"], [p.label for p in twin])
check("the joints of the poses", H.joints(poses)[:3] == ["hand_l", "index_01_l", "index_02_l"]
      and len(H.joints(poses)) == 16)
check("timing: rest, pose, rest, one after another",
      H.timing(3, 1, 20) == [(1, 11, 21), (21, 31, 41), (41, 51, 61)] and H.timing(1, 0, 1) == [(0, 1, 2)])

print(f"\n{'ALL PASSED' if not fails else f'{fails} FAILED'}")
sys.exit(1 if fails else 0)

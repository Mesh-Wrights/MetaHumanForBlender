"""Hand Pose Library maths and pose file (core/hand_pose.py), in plain Python: no Blender, no Epic data.

python tests/hand_pose_core_test.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import hand_pose as H  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


def refused(fn, *args):
    """The message of the PoseFileError fn raises, or None."""
    try:
        fn(*args)
    except H.PoseFileError as exc:
        return str(exc)
    return None


rng = np.random.default_rng(160)


def random_rotation():
    return H.to_matrix(rng.normal(size=4))


# --- quaternions
q = H.quat(rng.normal(size=4))
check("matrix and back gives the same rotation", H.angle(H.from_matrix(H.to_matrix(q)), q) < 1e-6)
check("a quaternion and its negative are one rotation", H.angle(q, -q) < 1e-6)
z90 = H.axis_angle((0, 0, 1), 90)
check("90 degrees about Z turns X into Y", np.allclose(H.to_matrix(z90) @ [1, 0, 0], [0, 1, 0]))
a, b = H.axis_angle((0, 0, 1), 10), H.axis_angle((0, 0, 1), 70)
check("slerp: 0 and 1 give the ends, 0.5 the middle", H.angle(H.slerp(a, b, 0), a) < 1e-6
      and H.angle(H.slerp(a, b, 1), b) < 1e-6 and H.angle(H.slerp(a, b, 0.5), H.axis_angle((0, 0, 1), 40)) < 1e-6)
check("slerp takes the short way", H.angle(H.slerp(a, -b, 0.5), H.axis_angle((0, 0, 1), 40)) < 1e-6)
check("mul is A then B as matrices", np.allclose(H.to_matrix(H.mul(a, z90)), H.to_matrix(a) @ H.to_matrix(z90)))


def _try(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


check("a zero quaternion isn't a rotation (ValueError)", _try(lambda: H.quat((0, 0, 0, 0))))
check("rotation(): curl about Z, spread about Y, twist about X",
      H.angle(H.rotation(30), H.axis_angle((0, 0, 1), 30)) < 1e-6
      and H.angle(H.rotation(0, 20), H.axis_angle((0, 1, 0), 20)) < 1e-6
      and H.angle(H.rotation(0, 0, 15), H.axis_angle((1, 0, 0), 15)) < 1e-6)

# --- mirroring. The left hand's rest frame R; the right's is its mirror image, with axes of its own choosing (D,
# a reflection: a right-handed frame of a mirrored hand flips one axis). The mirrored rotation must make the right
# joint move as the mirror image of the left one, whatever D is.
M = np.diag([-1.0, 1.0, 1.0])
for name, d in (("flipped X", np.diag([-1.0, 1, 1])), ("flipped Z", np.diag([1.0, 1, -1])),
                ("all flipped", -np.eye(3))):
    worst = 0.0
    for _ in range(20):
        rl = random_rotation()
        rr = M @ rl @ d
        ql = H.quat(rng.normal(size=4))
        qr = H.mirror_rotation(ql, rl, rr)
        posed_l, posed_r = rl @ H.to_matrix(ql), rr @ H.to_matrix(qr)
        worst = max(worst, np.abs(posed_r - M @ posed_l @ d).max())
        back = H.mirror_rotation(qr, rr, rl)
        worst = max(worst, H.angle(back, ql) / 1e3)
    check(f"mirror ({name} frames): the right joint does the mirror image, and mirroring back gives the pose",
          worst < 1e-6, f"worst {worst:.2e}")
rl = random_rotation()
check("mirror keeps the size of the turn", abs(H.angle(H.mirror_rotation(z90, rl, M @ rl @ np.diag([1, 1, -1])),
                                                   H.IDENTITY) - 90) < 1e-6)
check("frames that are a mirror image with Z flipped: a curl about Z stays a curl about Z",
      H.angle(H.mirror_rotation(H.axis_angle((0, 0, 1), 40), rl, M @ rl @ np.diag([1, 1, -1])),
              H.axis_angle((0, 0, 1), 40)) < 1e-6)
check("frames that are a mirror image with X flipped: a curl about Z turns about -Z",
      H.angle(H.mirror_rotation(H.axis_angle((0, 0, 1), 40), rl, M @ rl @ np.diag([-1, 1, 1])),
              H.axis_angle((0, 0, -1), 40)) < 1e-6)

# --- sides and blending
rest = {}
for side, flip in (("l", np.eye(3)), ("r", None)):
    for base in H.JOINTS:
        if side == "l":
            rest[H.joint_name(base, "l")] = random_rotation()
        else:
            rest[H.joint_name(base, "r")] = M @ rest[H.joint_name(base, "l")] @ np.diag([1, 1, -1])
fist = next(p for p in H.builtin_poses() if p.name == "Fist")
left = H.for_side(fist, "l", rest)
right = H.for_side(fist, "r", rest)
check("for_side: every segment joint of the hand, named with its side",
      sorted(left) == sorted(f"{j}_l" for j in H.JOINTS) and sorted(right) == sorted(f"{j}_r" for j in H.JOINTS))
check("for_side: the hand the pose was made on gets its rotations as they are",
      all(H.angle(left[f"{j}_l"], fist.rotations[j]) < 1e-6 for j in H.JOINTS))
check("for_side: the other hand gets them mirrored ((w, -x, -y, z) on frames that are mirror images, Z flipped)",
      all(H.angle(right[f"{j}_r"], H.quat(np.array(fist.rotations[j]) * [1, -1, -1, 1])) < 1e-5 for j in H.JOINTS))
partial = H.HandPose("Index only", "l", {"index_02": tuple(H.rotation(50))})
got = H.for_side(partial, "l", rest)
check("for_side: a joint the pose doesn't name goes to rest", H.angle(got["middle_01_l"], H.IDENTITY) < 1e-9
      and H.angle(got["index_02_l"], H.rotation(50)) < 1e-6)
now = {"index_02_l": H.rotation(10)}
check("blend: 0 keeps the pose, 1 gives the target, 0.5 goes halfway",
      H.angle(H.blend(now, {"index_02_l": H.rotation(70)}, 0)["index_02_l"], H.rotation(10)) < 1e-6
      and H.angle(H.blend(now, {"index_02_l": H.rotation(70)}, 1)["index_02_l"], H.rotation(70)) < 1e-6
      and H.angle(H.blend(now, {"index_02_l": H.rotation(70)}, 0.5)["index_02_l"], H.rotation(40)) < 1e-6)
check("blend: a joint not posed now starts at rest, and the strength is kept within 0 to 1",
      H.angle(H.blend({}, {"a": H.rotation(60)}, 0.5)["a"], H.rotation(30)) < 1e-6
      and H.angle(H.blend({}, {"a": H.rotation(60)}, 3)["a"], H.rotation(60)) < 1e-6)

# --- the built-in poses
poses = H.builtin_poses()
names = [p.name for p in poses]
check("the built-in poses: rest, relaxed, fist, point, open, pinch, thumbs up and three grips",
      names == ["Rest", "Relaxed", "Fist", "Point", "Open", "Pinch", "Thumbs Up", "Cylinder Grip", "Ball Grip",
                "Flat Grip"], ", ".join(names))
check("each is built in, for the left hand, with a description",
      all(p.builtin and p.side == "l" and H.builtin_descriptions().get(p.name) for p in poses))
check("each gives a unit rotation to every one of the 15 segment joints",
      all(sorted(p.rotations) == sorted(H.JOINTS) and all(abs(np.linalg.norm(q) - 1) < 1e-9
                                                           for q in p.rotations.values()) for p in poses))
check("15 segment joints: thumb, index, middle, ring, pinky, 01 to 03; no metacarpal",
      len(H.JOINTS) == 15 and not any("metacarpal" in j for j in H.JOINTS))
check("Rest turns nothing", all(H.angle(q, H.IDENTITY) < 1e-9 for q in poses[0].rotations.values()))
biggest = max(H.angle(q, H.IDENTITY) for p in poses for q in p.rotations.values())
check("no joint turns more than 100 degrees", biggest <= 100.0, f"{biggest:.1f}")


def curl(q):
    """Degrees about Z, the curl."""
    q = H.quat(q)
    return float(np.degrees(2 * np.arctan2(q[3], q[0])))


by = {p.name: p for p in poses}
check("Fist curls every finger far in, more than Relaxed does",
      all(curl(by["Fist"].rotations[f"{f}_02"]) > 80 > curl(by["Relaxed"].rotations[f"{f}_02"]) > 0
          for f in ("index", "middle", "ring", "pinky")))
check("Point: the index finger stays straight, the others curl as in Fist",
      abs(curl(by["Point"].rotations["index_02"])) < 10
      and all(curl(by["Point"].rotations[f"{f}_02"]) > 80 for f in ("middle", "ring", "pinky")))
check("Open bends no finger in, and spreads index and pinky apart",
      all(curl(by["Open"].rotations[j]) <= 0 for j in H.JOINTS)
      and H.angle(by["Open"].rotations["index_01"], by["Open"].rotations["pinky_01"]) > 25)
check("Thumbs Up: the thumb straight, the fingers curled",
      all(curl(by["Thumbs Up"].rotations[f"thumb_{s}"]) <= 0 for s in H.SEGMENTS)
      and curl(by["Thumbs Up"].rotations["index_02"]) > 80)

# --- the pose file
text = H.to_json(poses)
data = json.loads(text)
check("the file says what it is and its version", data["format"] == H.FORMAT and data["version"] == H.VERSION)
back = H.from_json(text)
check("saved and read back: the same names, sides and rotations",
      [p.name for p in back] == names and all(p.side == "l" and not p.builtin for p in back)
      and all(H.angle(a.rotations[j], b.rotations[j]) < 1e-4 for a, b in zip(poses, back) for j in H.JOINTS))
right_pose = H.HandPose("Mine", "r", {"index_01": (0.0, 0.0, 0.0, -1.0)})
got = H.from_json(H.to_json([right_pose]))[0]
check("a right-hand pose keeps its side; joints it doesn't name are saved at rest",
      got.side == "r" and H.angle(got.rotations["middle_02"], H.IDENTITY) < 1e-9 and len(got.rotations) == 15)
check("a file naming joints that aren't segment joints: those are left out, the others read",
      list(H.from_data({"format": H.FORMAT, "version": 1, "poses": [
          {"name": "x", "side": "l", "rotations": {"index_01": [1, 0, 0, 0], "hand": [1, 0, 0, 0]}}]})[0].rotations)
      == ["index_01"])


def bad(poses_list, version=1):
    return {"format": H.FORMAT, "version": version, "poses": poses_list}


cases = (
    ("not JSON", lambda: H.from_json("{nope", "x.json"), "isn't a JSON file"),
    ("another kind of JSON", lambda: H.from_json("[1, 2]", "x.json"), "isn't a hand pose file"),
    ("a newer version", lambda: H.from_data(bad([], 2), "x.json"), "newer version"),
    ("no poses list", lambda: H.from_data({"format": H.FORMAT, "version": 1}), "no list of poses"),
    ("a pose without a name", lambda: H.from_data(bad([{"side": "l", "rotations": {}}])), "has no name"),
    ("a pose without its side", lambda: H.from_data(bad([{"name": "a", "rotations": {}}])), "which hand"),
    ("a rotation of 3 numbers", lambda: H.from_data(bad([{"name": "a", "side": "l",
                                                          "rotations": {"index_01": [1, 0, 0]}}])), "index_01"),
    ("a rotation of zeros", lambda: H.from_data(bad([{"name": "a", "side": "l",
                                                      "rotations": {"index_01": [0, 0, 0, 0]}}])), "index_01"),
    ("a rotation of text", lambda: H.from_data(bad([{"name": "a", "side": "l",
                                                     "rotations": {"index_01": "1000"}}])), "index_01"),
    ("two poses of one name", lambda: H.from_data(bad([{"name": "a", "side": "l", "rotations": {}},
                                                       {"name": "A", "side": "r", "rotations": {}}])), "two poses"),
)
for label, fn, words in cases:
    msg = refused(fn)
    check(f"a pose file with {label} is refused, saying so", msg is not None and words in msg, msg or "not refused")

mine = [H.HandPose("A", "l"), H.HandPose("B", "l")]
merged, added, replaced = H.merge(mine, [H.HandPose("b", "r"), H.HandPose("C", "l")])
check("merge: a pose of the same name (any case) is replaced in its place, a new one added at the end",
      [p.name for p in merged] == ["A", "b", "C"] and merged[1].side == "r" and (added, replaced) == (1, 1))
check("merge leaves the list it was given as it was", [p.name for p in mine] == ["A", "B"])

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)

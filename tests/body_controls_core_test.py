"""Body Animation Controls layout (core/body_controls.py), in plain Python: no Blender, no Epic data.

python tests/body_controls_core_test.py

A MetaHuman-like skeleton (the archetype body's segment joints where they are, with twist, corrective and finger
joints, each joint turned some way of its own) gets its control rig: every segment joint follows a bone with its rest
frame and no other joint follows anything; every bone comes after its parent; the IK chains run from joint to joint
with their X axes to the knee or elbow control, in front of the knee and behind the elbow, and keep their rest pose
(pole angle 0); the spine and neck share their control's turn; the shapes sit where they should. Also: pole_point on
a bent and a straight limb, pole_angle's sign, and a skeleton missing joints.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401  (mfb.core without Blender)
from mfb.core import body_controls as C  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    detail = str(detail)
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + detail if detail else ''}")


# --- a MetaHuman-like body: the archetype's joint places (metres, -Y in front, Z up)
AT = {"root": (0, 0, 0), "pelvis": (0, -0.021, 0.871), "spine_01": (0, -0.021, 0.891), "spine_02": (0, -0.03, 0.933),
      "spine_03": (0, -0.037, 1.0), "spine_04": (0, -0.032, 1.079), "spine_05": (0, -0.007, 1.191),
      "neck_01": (0, 0.02, 1.33), "neck_02": (0, 0.009, 1.382), "head": (0, -0.001, 1.434),
      "clavicle_l": (0.008, 0.019, 1.274), "upperarm_l": (0.14, 0.022, 1.257), "lowerarm_l": (0.285, 0.015, 1.068),
      "hand_l": (0.401, -0.126, 0.929), "thigh_l": (0.096, -0.023, 0.84), "calf_l": (0.115, -0.015, 0.438),
      "foot_l": (0.131, -0.001, 0.072), "ball_l": (0.146, -0.117, 0.008)}
for name in list(AT):
    if name.endswith("_l"):
        x, y, z = AT[name]
        AT[name[:-2] + "_r"] = (-x, y, z)
PARENT = {"root": "root", "pelvis": "root", "spine_01": "pelvis", "spine_02": "spine_01", "spine_03": "spine_02",
          "spine_04": "spine_03", "spine_05": "spine_04", "neck_01": "spine_05", "neck_02": "neck_01",
          "head": "neck_02"}
for s in "lr":
    PARENT.update({f"clavicle_{s}": "spine_05", f"upperarm_{s}": f"clavicle_{s}", f"lowerarm_{s}": f"upperarm_{s}",
                   f"hand_{s}": f"lowerarm_{s}", f"thigh_{s}": "pelvis", f"calf_{s}": f"thigh_{s}",
                   f"foot_{s}": f"calf_{s}", f"ball_{s}": f"foot_{s}"})
EXTRA = {}                  # joints the controls must leave alone: twist, corrective, finger, toe
for s in "lr":
    EXTRA.update({f"upperarm_twist_01_{s}": f"upperarm_{s}", f"lowerarm_twist_01_{s}": f"lowerarm_{s}",
                  f"calf_twist_01_{s}": f"calf_{s}", f"thigh_correctiveRoot_{s}": f"thigh_{s}",
                  f"index_01_{s}": f"hand_{s}", f"bigtoe_01_{s}": f"ball_{s}"})
names = list(AT) + list(EXTRA)
rng = np.random.default_rng(7)
rest = np.zeros((len(names), 4, 4))
for j, n in enumerate(names):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))           # each joint's own axes, as a DNA gives them
    rest[j, :3, :3] = q * np.sign(np.linalg.det(q))
    rest[j, :3, 3] = AT.get(n) or AT[EXTRA[n]]
    rest[j, 3, 3] = 1.0
parents = [names.index(PARENT.get(n) or EXTRA[n]) for n in names]

rig = C.plan(names, parents, rest)
bones = rig.bones
index = {n: j for j, n in enumerate(names)}


def axes_ok(m):
    return np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-9) and np.linalg.det(m[:3, :3]) > 0


# --- what follows what
check("the 26 segment joints follow the controls, and no other joint does",
      set(rig.follow) == set(C.JOINTS) and len(C.JOINTS) == 26)
check("each segment joint follows a bone with its own rest frame (so nothing moves when the controls are added)",
      all(np.allclose(bones[b].matrix, rest[index[j]], atol=1e-9) for j, b in rig.follow.items()))
check("every bone comes after its parent, names are unique, every rest frame is a rotation",
      all(not b.parent or list(bones).index(b.parent) < list(bones).index(n) for n, b in bones.items())
      and all(axes_ok(b.matrix) for b in bones.values()))
controls = [n for n, b in bones.items() if b.kind != C.MCH]
check("controls are CTRL_, the rest MCH_, and every control has a shape",
      all(n.startswith(C.PREFIX) for n in controls) and all(n.startswith(C.MECHANISM) for n in bones if n not in controls)
      and all(bones[n].shape is not None for n in controls), len(controls))
want = {"CTRL_root", "CTRL_body", "CTRL_hips", "CTRL_chest", "CTRL_neck", "CTRL_head"} | {
    f"CTRL_{k}_{s}" for s in "lr" for k in ("foot_ik", "hand_ik", "knee", "elbow", "clavicle", "toes", "thigh_fk",
                                           "calf_fk", "foot_fk", "upperarm_fk", "lowerarm_fk", "hand_fk")}
check("the controls are the issue's: feet, hands, knee and elbow targets, hips, chest, head, root, FK chains, "
      "and no finger control", set(controls) == want, sorted(set(controls) ^ want))
check("left and right controls are named _l and _r (Blender's pose flipping pairs them)",
      all(bones[n].side == n[-1] for n in controls if n.endswith(("_l", "_r"))))

# --- IK chains
for limb, (end, target, pole) in rig.ik.items():
    a, b, c = C.LIMBS[limb]
    first = bones[bones[end].parent]
    pa, pb, pc = (np.asarray(AT[j], float) for j in (a, b, c))
    tail = first.matrix[:3, 3] + first.matrix[:3, 1] * first.length
    end_tail = bones[end].matrix[:3, 3] + bones[end].matrix[:3, 1] * bones[end].length
    runs = (np.allclose(first.matrix[:3, 3], pa) and np.allclose(tail, pb) and np.allclose(bones[end].matrix[:3, 3], pb)
            and np.allclose(end_tail, pc) and np.allclose(bones[target].matrix[:3, 3], pc))
    pole_at = bones[pole].matrix[:3, 3]
    side = (pole_at - pb) @ np.array([0.0, -1.0, 0.0])
    angle = C.pole_angle(first.matrix[:3, 3], tail, first.matrix[:3, 0], end_tail, pole_at)
    check(f"{limb}: the IK chain runs joint to joint, its target on the {c[:-2]}, the pole "
          f"{'in front of the knee' if 'leg' in limb else 'behind the elbow'}, pole angle 0",
          runs and (side > 0 if "leg" in limb else side < 0) and abs(angle) < 1e-6
          and bones[end].connect and rig.blend[f"MCH_{c}"][2] == C.switch_name(limb),
          f"angle {angle:.2e}, side {side:.3f}")
    check(f"{limb}: the hand or foot in IK stays on the chain's end, turned as its control",
          rig.blend[f"MCH_{c}"][1] in rig.turn and bones[rig.blend[f"MCH_{c}"][1]].parent == end)
    snap = rig.snap[limb]
    check(f"{limb}: snapping pairs bones with the same rest frame",
          all(np.allclose(bones[x].matrix, bones[y].matrix) for x, y in snap["fk"])
          and np.isclose(np.linalg.norm(pole_at - pb), snap["distance"]))

# --- spine and neck: shares of their control's turn, all with its axes
for control, chain in (("CTRL_chest", C.SPINE), ("CTRL_neck", C.NECK)):
    shares = [rig.spread[f"MCH_{j}"] for j in chain]
    check(f"{control} turns {len(chain)} joints by a share each, the shares adding up to the whole turn, the bones "
          f"sharing its axes (a share of a turn is then a turn about the same axis)",
          all(c == control for c, _ in shares) and np.isclose(sum(s for _, s in shares), 1.0)
          and all(np.allclose(bones[f"MCH_{j}"].matrix[:3, :3], bones[control].matrix[:3, :3]) for j in chain))
check("the upright controls stand along the body: Y up, Z to the front",
      np.allclose(bones["CTRL_chest"].matrix[:3, 1], C.unit(np.array(AT["head"]) - AT["root"]))
      and bones["CTRL_chest"].matrix[1, 2] < -0.99)

# --- shapes
pts, edges = bones["CTRL_root"].shape
world = pts @ bones["CTRL_root"].matrix[:3, :3].T + bones["CTRL_root"].matrix[:3, 3]
size = np.linalg.norm(np.array(AT["head"]) - AT["root"])
up = (np.array(AT["head"]) - AT["root"]) / size           # the floor is square to it, through the root
check("the root's shape is a circle on the floor around the root, a quarter of the height wide",
      np.allclose(world @ up, 0.0, atol=1e-9) and np.allclose(np.linalg.norm(world, axis=1), 0.25 * size)
      and edges.max() < len(pts))
pts, _ = bones["CTRL_foot_ik_l"].shape
world = pts @ bones["CTRL_foot_ik_l"].matrix[:3, :3].T + bones["CTRL_foot_ik_l"].matrix[:3, 3]
check("the foot's shape lies on the floor under the foot", np.allclose(world @ up, 0.0, atol=1e-9)
      and abs(world[:, 0].mean() - (AT["foot_l"][0] + AT["ball_l"][0]) / 2) < 0.01)

# --- the maths
a, b, c = np.array([0.0, 0, 1]), np.array([0.0, -0.1, 0.5]), np.array([0.0, 0, 0])
p = C.pole_point(a, b, c, [0.0, 1.0, 0.0], 0.4)
check("pole_point: on the side a bent limb bends to, at the distance asked", np.allclose(p, [0.0, -0.5, 0.5]), p)
p = C.pole_point(a, np.array([0.0, 0, 0.5]), c, [1.0, 0.0, 0.3], 0.4)
check("pole_point: a straight limb goes by the direction given, square to the limb", np.allclose(p, [0.4, 0.0, 0.5]), p)
head, tail, tip = np.zeros(3), np.array([0.0, 0, -1]), np.array([0.0, 0, -2])
pole = np.array([1.0, 0, -1])
turns = [C.pole_angle(head, tail, np.array([np.cos(t), np.sin(t), 0.0]), tip, pole) for t in (0.0, 0.5, -0.5)]
check("pole_angle: 0 with the X axis to the pole, opposite signs when it is turned either way",
      abs(turns[0]) < 1e-9 and np.isclose(abs(turns[1]), 0.5) and np.isclose(turns[1], -turns[2]), turns)
check("missing names the segment joints a skeleton lacks", C.missing([n for n in names if n != "calf_r"]) == ["calf_r"])
try:
    C.plan([n for n in names if n != "hand_l"], parents, rest)
    check("plan refuses a skeleton without a MetaHuman body's joints", False)
except ValueError as exc:
    check("plan refuses a skeleton without a MetaHuman body's joints", "hand_l" in str(exc), exc)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if results and all(results) else 1)

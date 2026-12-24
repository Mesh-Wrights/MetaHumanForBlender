"""Plain-Python test of core/retarget.py: bone maps and the retarget maths of Body Motion Retarget.

python tests/retarget_core_test.py [SKM_Body.dna]

The skeletons are made here, so it needs no Epic file: a MetaHuman-like body in an A-pose (its joint names and
hierarchy, every bone at an axis of its own), and a Mixamo-like clip skeleton in a T-pose, in centimetres under an
object scaled by 0.01, facing the other way, with legs 0.8 times as long, its bones at other axes again. Its clip
turns every bone at random and walks the hips forward. With a MetaHuman body DNA, the presets' joint names are also
checked against its joints.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plainpath  # noqa: E402,F401
from mfb.core import retarget as R  # noqa: E402

results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{f' - {detail}' if str(detail) else ''}")


rng = np.random.default_rng(7)


def random_rot():
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def axis_angle(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def skeleton(joints, rotate=np.eye(3), scale=1.0):
    """(names, parents, rest (B, 4, 4)) from [(name, parent name, (x, y, z) metres in a body facing -Y)]: each bone
    at an axis of its own; positions turned by `rotate` and given in units of 1/scale."""
    names = [n for n, _, _ in joints]
    parents = [names.index(p) if p else -1 for _, p, _ in joints]
    rest = np.tile(np.eye(4), (len(joints), 1, 1))
    for b, (_, _, at) in enumerate(joints):
        rest[b, :3, :3] = random_rot()
        rest[b, :3, 3] = rotate @ np.asarray(at, float) / scale
    return names, np.array(parents), rest


def mirrored(joints):
    out = []
    for n, p, at in joints:
        out.append((n, p, at))
        if n.endswith("_l") or "Left" in n:
            swap = (lambda s: s[:-2] + "_r" if s.endswith("_l") else s) if n.endswith("_l") else \
                (lambda s: s.replace("Left", "Right"))
            out.append((swap(n), swap(p) if p else p, (-at[0], at[1], at[2])))
    return out


# a MetaHuman-like body, A-pose (arms 45 degrees down), metres, facing -Y
a = np.array([np.cos(np.pi / 4), 0.0, -np.sin(np.pi / 4)])
up_arm, hand = np.array([0.18, 0.0, 1.42]), np.array([0.18, 0.0, 1.42]) + a * 0.54
BODY = mirrored([
    ("root", None, (0, 0, 0)), ("pelvis", "root", (0, 0, 1.0)), ("spine_01", "pelvis", (0, 0, 1.05)),
    ("spine_02", "spine_01", (0, 0, 1.12)), ("spine_03", "spine_02", (0, 0, 1.2)),
    ("spine_04", "spine_03", (0, 0, 1.28)),
    ("spine_05", "spine_04", (0, 0, 1.36)), ("neck_01", "spine_05", (0, 0, 1.48)), ("neck_02", "neck_01", (0, 0, 1.54)),
    ("head", "neck_02", (0, 0, 1.6)),
    ("clavicle_l", "spine_05", (0.03, 0, 1.42)), ("upperarm_l", "clavicle_l", tuple(up_arm)),
    ("upperarm_twist_01_l", "upperarm_l", tuple(up_arm + a * 0.09)),
    ("lowerarm_l", "upperarm_l", tuple(up_arm + a * 0.28)), ("hand_l", "lowerarm_l", tuple(hand)),
    ("index_metacarpal_l", "hand_l", tuple(hand + a * 0.03)),
    ("index_01_l", "index_metacarpal_l", tuple(hand + a * 0.09)),
    ("index_02_l", "index_01_l", tuple(hand + a * 0.13)), ("index_03_l", "index_02_l", tuple(hand + a * 0.16)),
    ("thumb_01_l", "hand_l", tuple(hand + (0.01, -0.03, -0.01))),
    ("thumb_02_l", "thumb_01_l", tuple(hand + (0.03, -0.05, -0.03))),
    ("thumb_03_l", "thumb_02_l", tuple(hand + (0.04, -0.07, -0.05))),
    ("thigh_l", "pelvis", (0.1, 0, 0.95)), ("calf_l", "thigh_l", (0.1, 0, 0.5)), ("foot_l", "calf_l", (0.1, 0, 0.08)),
    ("ball_l", "foot_l", (0.1, -0.13, 0.02)), ("bigtoe_01_l", "ball_l", (0.1, -0.17, 0.02)),
])
# a Mixamo-like clip skeleton, T-pose, legs 0.8 times the body's
CLIP = mirrored([
    ("Hips", None, (0, 0, 0.78)), ("Spine", "Hips", (0, 0, 0.86)), ("Spine1", "Spine", (0, 0, 0.98)),
    ("Spine2", "Spine1", (0, 0, 1.1)), ("Neck", "Spine2", (0, 0, 1.26)), ("Head", "Neck", (0, 0, 1.36)),
    ("LeftShoulder", "Spine2", (0.04, 0, 1.2)), ("LeftArm", "LeftShoulder", (0.16, 0, 1.2)),
    ("LeftForeArm", "LeftArm", (0.42, 0, 1.2)), ("LeftHand", "LeftForeArm", (0.66, 0, 1.2)),
    ("LeftHandIndex1", "LeftHand", (0.75, 0, 1.2)), ("LeftHandIndex2", "LeftHandIndex1", (0.79, 0, 1.2)),
    ("LeftHandIndex3", "LeftHandIndex2", (0.82, 0, 1.2)),
    ("LeftHandThumb1", "LeftHand", (0.68, -0.03, 1.19)), ("LeftHandThumb2", "LeftHandThumb1", (0.7, -0.06, 1.18)),
    ("LeftHandThumb3", "LeftHandThumb2", (0.72, -0.08, 1.17)),
    ("LeftUpLeg", "Hips", (0.09, 0, 0.74)), ("LeftLeg", "LeftUpLeg", (0.09, 0, 0.38)),
    ("LeftFoot", "LeftLeg", (0.09, 0, 0.044)), ("LeftToeBase", "LeftFoot", (0.09, -0.1, 0.016)),
])

t_names, t_parents, t_rest = skeleton(BODY)
TURN = np.diag([-1.0, -1.0, 1.0])                    # the clip faces +Y
s_names, s_parents, s_rest = skeleton(CLIP, TURN, scale=0.01)
s_names = ["mixamorig:" + n for n in s_names]
t_world = np.eye(4)
t_world[:3, :3], t_world[:3, 3] = axis_angle((0, 0, 1), 0.3), (1.0, -2.0, 0.0)          # the body turned a little
s_world = np.diag([0.01, 0.01, 0.01, 1.0])
s_world[:3, 3] = (3.0, 1.0, 0.0)
tgt, src = R.Rig(t_parents, t_rest, t_world), R.Rig(s_parents, s_rest, s_world)
t_index = {n: i for i, n in enumerate(t_names)}
s_index = {n: i for i, n in enumerate(s_names)}
driven = np.array([n == "upperarm_twist_01_l" for n in t_names])

# ------------------------------------------------------------------------------------------------ names and maps
check("norm drops namespaces, case and punctuation",
      R.norm("mixamorig:LeftArm") == R.norm("Armature|left_arm") == "leftarm" and R.norm("mixamorig1:Hips") == "hips")
keyable = R.body_joints(t_names, [p if p >= 0 else i for i, p in enumerate(t_parents)], driven)
check("body joints: the torso, limbs and digits; not the root nor the joints the body rig drives",
      "root" not in [t_names[j] for j in keyable] and "upperarm_twist_01_l" not in [t_names[j] for j in keyable]
      and {"pelvis", "index_02_l", "bigtoe_01_r", "ball_l"} <= {t_names[j] for j in keyable})
check("is_digit: fingers and toes", R.is_digit("index_02_l") and R.is_digit("bigtoe_01_r") and R.is_digit("thumb_01_l")
      and not R.is_digit("hand_l") and not R.is_digit("ball_l"))

maps = R.presets()
check("the add-on's presets: Mixamo, BVH (CMU), Rokoko, Unreal Mannequin, in that order",
      [m[0] for m in maps.values()] == ["Mixamo", "BVH (CMU)", "Rokoko", "Unreal Mannequin"], list(maps))
MH = {"pelvis", *(f"spine_0{i}" for i in range(1, 6)), "neck_01", "neck_02", "head"}
for s in "lr":
    MH |= {f"{n}_{s}" for n in ("clavicle", "upperarm", "lowerarm", "hand", "thigh", "calf", "foot", "ball")}
    MH |= {f"{f}_metacarpal_{s}" for f in ("index", "middle", "ring", "pinky")}
    MH |= {f"{f}_0{i}_{s}" for f in ("thumb", "index", "middle", "ring", "pinky") for i in (1, 2, 3)}
    MH |= {f"{f}toe_0{i}_{s}" for f in ("big", "index", "middle", "ring", "little") for i in (1, 2)}
bad = {k: sorted(set(m[2]) - MH) for k, m in maps.items() if set(m[2]) - MH}
check("every preset names MetaHuman body joints only", not bad, bad)
check("every preset maps the hips, spine, head, arms and legs of both sides",
      all({"pelvis", "head", "upperarm_l", "lowerarm_r", "hand_l", "thigh_r", "calf_l", "foot_r"} <= set(m[2])
          for m in maps.values()))
if len(sys.argv) > 1:
    from mfb.dna.reader import read_dna
    from mfb.core.riglogic import RigLogic
    dna = read_dna(sys.argv[1], geometry=False)
    d = dna.definition
    real = {d.joint_names[j] for j in R.body_joints(d.joint_names, d.joint_parents, RigLogic(dna, 0).driven_joints())}
    check("the joints a clip turns on the archetype body are those the presets know of (the main joints)",
          real == MH, f"{sorted(real ^ MH)[:6]}")
    bad = {k: sorted(set(m[2]) - real) for k, m in maps.items() if set(m[2]) - real}
    check("every preset names joints of the archetype body DNA", not bad, bad)

order = [n for n in t_names if t_index[n] in keyable]
mapped = R.auto_map(maps["mixamo"][2], s_names, order)
check("Mixamo preset maps the mixamorig: clip by name", mapped.get("pelvis") == "mixamorig:Hips"
      and mapped.get("upperarm_r") == "mixamorig:RightArm" and mapped.get("thumb_02_l") == "mixamorig:LeftHandThumb2",
      f"{len(mapped)} joints")
check("bones the clip doesn't have stay unmapped", "index_metacarpal_l" not in mapped and "spine_02" not in mapped
      and "bigtoe_01_l" not in mapped)
check("best preset for a Mixamo clip is Mixamo", R.best_preset(maps, s_names, order) == "mixamo")
cmu = ["Hips", "LHipJoint", "LeftUpLeg", "LowerBack", "Spine", "Spine1", "Neck", "Neck1", "Head", "LeftShoulder",
       "LeftArm", "LeftForeArm", "LeftHand"]
bio = ["Hips", "Chest", "Neck", "Head", "LeftCollar", "LeftShoulder", "LeftElbow", "LeftWrist", "LeftHip", "LeftKnee"]
mc, mb = (R.auto_map(maps["bvh_cmu"][2], names, order) for names in (cmu, bio))
check("BVH preset: CMU's LeftShoulder is the clavicle, a Biovision LeftShoulder is the upper arm",
      (mc.get("clavicle_l"), mc.get("upperarm_l"), mb.get("clavicle_l"), mb.get("upperarm_l"), mb.get("lowerarm_l"))
      == ("LeftShoulder", "LeftArm", "LeftCollar", "LeftShoulder", "LeftElbow"), f"{mc} {mb}")
check("BVH preset: CMU's spine", (mc.get("spine_01"), mc.get("spine_03"), mc.get("spine_05"), mc.get("neck_02"))
      == ("LowerBack", "Spine", "Spine1", "Neck1"))
check("a bone goes to one joint only", len(set(mb.values())) == len(mb))
check("best preset for a CMU clip is BVH (CMU)", R.best_preset(maps, cmu, order) == "bvh_cmu")
# the joints of a file of the CMU library in its common conversion (01_01.bvh): one finger bone a side has a Mixamo
# name, so Mixamo maps as many joints as BVH (CMU) does, but without the two spine and neck bones only CMU has
cmu_file = ("Hips LHipJoint LeftUpLeg LeftLeg LeftFoot LeftToeBase RHipJoint RightUpLeg RightLeg RightFoot "
            "RightToeBase LowerBack Spine Spine1 Neck Neck1 Head LeftShoulder LeftArm LeftForeArm LeftHand "
            "LeftFingerBase LeftHandIndex1 LThumb RightShoulder RightArm RightForeArm RightHand RightFingerBase "
            "RightHandIndex1 RThumb").split()
best = R.best_preset(maps, cmu_file, order)
mf = R.auto_map(maps[best][2], cmu_file, order)
check("best preset for a CMU library file with finger joints is BVH (CMU), its spine and neck whole",
      best == "bvh_cmu" and (mf.get("spine_01"), mf.get("spine_03"), mf.get("spine_05"), mf.get("neck_02"))
      == ("LowerBack", "Spine", "Spine1", "Neck1"),
      f"{best}: " + ", ".join(f"{k} mapped {len(R.auto_map(m[2], cmu_file, order))}" for k, m in maps.items()))
no_fingers = [n for n in s_names if "Hand" not in n or n.endswith("Hand")]
check("best preset for a Mixamo clip without finger bones is still Mixamo",
      R.best_preset(maps, no_fingers, order) == "mixamo", len(no_fingers))
check("no preset maps a skeleton without hips", R.best_preset(maps, ["Bone", "Bone.001"], order) is None)

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "mine.json"
    path.write_text(json.dumps(R.map_data("Mine", {"pelvis": "root_hips", "head": "", "spine_01": "back"})))
    name, read = R.load_map(path)
    check("a saved map reads back, joints without a bone left out",
          name == "Mine" and read == {"pelvis": ["root_hips"], "spine_01": ["back"]}, read)
    for text, says in (("{", "isn't JSON"), ("[1, 2]", "isn't a bone map"), ('{"bones": {"pelvis": 3}}', "pelvis"),
                       ('{"name": "x"}', "bones")):
        path.write_text(text)
        try:
            R.load_map(path)
            check(f"a broken map is refused ({text})", False)
        except ValueError as exc:
            check(f"a broken map is refused, saying why ({text})", says in str(exc), str(exc))

# ------------------------------------------------------------------------------------------------ the maths
pairs = {t_index[t]: s_index[s] for t, s in mapped.items()}
t_basis = np.tile(np.eye(4), (len(t_names), 1, 1))
t_basis[t_index["root"], :3, 3] = (0.0, 0.0, 0.0)
t_basis[t_index["upperarm_twist_01_l"], :3, :3] = axis_angle((0, 1, 0), 0.4)     # posed by its rig: stays so
try:
    R.plan(src, tgt, t_names, t_basis, {k: v for k, v in pairs.items() if t_names[k] != "pelvis"}, keyable)
    check("no hips in the map: refused", False)
except ValueError as exc:
    check("no hips in the map: refused, saying what to map", "pelvis" in str(exc), str(exc))

P = R.plan(src, tgt, t_names, t_basis, pairs, keyable)
keyed = [t_names[b] for b in P.keyed]
check("keyed: the mapped joints and those between two mapped ones",
      {"spine_02", "spine_04", "neck_02", "index_metacarpal_l"} <= set(keyed)
      and "bigtoe_01_l" not in keyed and "upperarm_twist_01_l" not in keyed and "root" not in keyed,
      f"{len(keyed)} keyed")
check("no notes for a fully mapped clip", not P.notes, P.notes)
leg_t = 0.45 + 0.42
leg_s = 0.36 + 0.336
check("leg scale: the body's legs over the clip's", abs(P.k - leg_t / leg_s) < 1e-9, f"{P.k:.4f}")
fwd_body = t_world[:3, :3] @ (0, -1, 0)
fwd_clip = TURN @ (0, -1, 0)
check("the clip is turned to face the way the body faces",
      np.allclose(t_world[:3, :3] @ P.turn @ np.linalg.inv(t_world[:3, :3]) @ fwd_clip, fwd_body, atol=1e-9))
check("the clip is turned about the vertical only (a body that leans doesn't tilt it)",
      np.allclose(P.turn @ P.up, P.up, atol=1e-12))


def body_posed(basis_k):
    """(..., B, 4, 4) the body posed by the keyed bones' basis (..., K, 4, 4), its other bones as they were."""
    full = np.broadcast_to(t_basis, basis_k.shape[:-3] + t_basis.shape).copy()
    full[..., P.keyed, :, :] = basis_k
    return R.pose(tgt, full)


def clip_posed(basis):
    """The clip posed, in the body's armature space, turned to face the way the body faces."""
    m = P.to_body @ R.pose(src, basis)
    out = m.copy()
    out[..., :3, :3] = P.turn @ R.ortho(m[..., :3, :3])
    out[..., :3, 3] = m[..., :3, 3] @ P.turn.T
    return out


def aims(posed, kids_of, at):
    return {t: np.mean([posed[..., at(c), :3, 3] for c in kids], axis=0) - posed[..., at(t), :3, 3]
            for t, kids in kids_of.items()}


def angle(u, v):
    u, v = u / np.linalg.norm(u, axis=-1, keepdims=True), v / np.linalg.norm(v, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip((u * v).sum(-1), -1, 1)))


kids_of = {}
for t in pairs:
    if t_names[t] != "pelvis":
        kids = [c for c in pairs if R._mapped_parent(tgt, c, pairs) == t]
        if kids:
            kids_of[t] = kids
rest_body = body_posed(R.matched_basis(tgt, P))
rest_clip = clip_posed(np.tile(np.eye(4), (len(s_names), 1, 1)))
bt, bs = aims(rest_body, kids_of, lambda b: b), aims(rest_clip, kids_of, lambda b: pairs[b])
worst = max(float(angle(bt[t], bs[t])) for t in kids_of)
check("Match Rest Pose: each mapped joint points where its clip bone points at rest", worst < 1e-4, f"{worst:.2e} deg")
arm_dir = rest_body[t_index["lowerarm_l"], :3, 3] - rest_body[t_index["upperarm_l"], :3, 3]
check("Match Rest Pose: the A-pose body's arms rise to the clip's T-pose",
      float(angle(arm_dir, np.array([1.0, 0.0, 0.0]))) < 1e-4)
check("Match Rest Pose: the hips keep their rest turn",
      np.allclose(R.matched_basis(tgt, P)[P.keyed.index(t_index["pelvis"])], np.eye(4), atol=1e-9))

F = 12
s_basis = np.tile(np.eye(4), (F, len(s_names), 1, 1))
for f in range(1, F):
    for b in range(len(s_names)):
        s_basis[f, b, :3, :3] = axis_angle(rng.normal(size=3), rng.normal() * 0.5)
hips = s_index["mixamorig:Hips"]
walk = np.array([[0.0, 30.0 * f, 4.0 * np.sin(f)] for f in range(F)])     # cm, forward (+Y) in the clip's space
s_basis[:, hips, :3, 3] = walk @ s_rest[hips, :3, :3]                      # in the hips' rest axes
s_basis[0] = np.eye(4)                                                     # frame 0: the clip's rest pose

out = R.solve(P, src, tgt, s_basis)
check("solve gives a basis for each frame and keyed joint", out.shape == (F, len(P.keyed), 4, 4), out.shape)
check("the clip's rest pose gives Match Rest Pose (and the hips where they stand)",
      np.allclose(out[0, :, :3, :3], R.matched_basis(tgt, P)[:, :3, :3], atol=1e-9))
body, clip = body_posed(out), clip_posed(s_basis)
bt, bs = aims(body, kids_of, lambda b: b), aims(clip, kids_of, lambda b: pairs[b])
worst = max(float(angle(bt[t], bs[t]).max()) for t in kids_of)
check("every frame: each mapped joint points where its clip bone points", worst < 1e-4, f"{worst:.2e} deg")
turns = []
for t, s in pairs.items():
    rt = body[:, t, :3, :3] @ body[0, t, :3, :3].T
    rs = clip[:, s, :3, :3] @ clip[0, s, :3, :3].T
    turns.append(np.abs(rt - rs).max())
check("every frame: each mapped joint turns from its rest as its bone does, twist too", max(turns) < 1e-9,
      f"{max(turns):.1e}")
sp = P.keyed.index(t_index["spine_02"])
check("a joint between two mapped ones keeps its rest turn from its parent",
      np.allclose(out[:, sp, :3, :3], np.eye(3), atol=1e-9))
ti = t_index["upperarm_twist_01_l"]
check("joints the body rig drives keep their pose (not keyed)",
      np.allclose(np.linalg.inv(body[:, t_index["upperarm_l"]]) @ body[:, ti],
                  tgt.rel[ti] @ t_basis[ti], atol=1e-9))

up = P.up
t_hips = t_index["pelvis"]
move_t = body[:, t_hips, :3, 3] - body[0, t_hips, :3, 3]
move_s = clip[:, hips, :3, 3] - clip[0, hips, :3, 3]
flat = lambda v: v - np.outer(v @ up, up)                                   # noqa: E731
check("the hips move as the clip's, scaled by the legs", np.allclose(flat(move_t), P.k * flat(move_s), atol=1e-9))
check("the body walks forward, the way it faces", float((t_world[:3, :3] @ move_t[-1]) @ fwd_body) > 2.0,
      f"{float((t_world[:3, :3] @ move_t[-1]) @ fwd_body):.2f} m")
feet_t = [t_index[n] for n in R.FEET]
feet_s = [s_index["mixamorig:" + n] for n in ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase")]
low_t = body[:, feet_t][..., :3, 3] @ up
low_s = clip[:, feet_s][..., :3, 3] @ up
floor_t = float((P.start[feet_t, :3, 3] @ up).min())                    # the body standing at rest
want = floor_t + P.k * (low_s.min(1) - low_s.min())
check("feet: the lowest foot joint is as high above the floor as the clip's, scaled",
      np.allclose(low_t.min(1), want, atol=1e-9), f"{np.abs(low_t.min(1) - want).max():.1e}")
check("feet: the body's lowest foot joint touches its floor where the clip's does",
      abs(float(low_t.min()) - floor_t) < 1e-9)

out2 = R.solve(P, src, tgt, s_basis, scale_root=False, feet=False)
body2 = body_posed(out2)
move2 = body2[:, t_hips, :3, 3] - body2[0, t_hips, :3, 3]
check("Scale Root Motion off: the hips move as far as the clip's", np.allclose(move2, move_s, atol=1e-9))
check("the turns don't depend on the root options",
      np.allclose(out2[:, :, :3, :3], out[:, :, :3, :3], atol=1e-12))

no_digits = [j for j in keyable if not R.is_digit(t_names[j])]
P3 = R.plan(src, tgt, t_names, t_basis, {t: s for t, s in pairs.items() if t in no_digits}, no_digits)
check("fingers off: no finger is keyed, the hands are", not any(R.is_digit(t_names[b]) for b in P3.keyed)
      and t_index["hand_l"] in P3.keyed)
legless = {t: s for t, s in pairs.items() if t_names[t] in ("pelvis", "spine_01", "head", "upperarm_l", "upperarm_r",
                                                             "lowerarm_l", "lowerarm_r")}
P4 = R.plan(src, tgt, t_names, t_basis, legless, keyable)
check("a map without legs or feet says what it can't do", any("feet" in n for n in P4.notes)
      and any("scaled" in n for n in P4.notes) and P4.k == 1.0, P4.notes)
R.solve(P4, src, tgt, s_basis)
check("a map without legs or feet still retargets", True)

print(f"\n{sum(results)} passed, {len(results) - sum(results)} failed")
sys.exit(0 if all(results) else 1)

"""Headless test of Body Motion Retarget (needs Epic's ArchetypeDNA):
blender -b --factory-startup --python-exit-code 1 --python tests/blender_retarget_test.py -- <ArchetypeDNA folder> <out>

The clips are made here: a small BVH file with the CMU library's bone names (a T-pose, in centimetres, Y up, facing
+Z) whose hips walk forward and bob while the arms hang and swing, the legs step and the spine and head turn. It is
imported with Blender's own BVH importer, retargeted onto the archetype character, and on sampled frames, as Blender
plays the keys, each mapped joint of the body points where its clip bone points. The same clip renamed to Mixamo's
names, exported as FBX and imported with Blender's FBX importer, retargets the same way. Also: Match Rest Pose, the
feet on the ground, root motion scaled by the legs, the body rig's helper joints following, keys replaced on a
second run and the user's other keys kept, saving and loading a bone map, and refusals that change nothing.
"""
import json
import math
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import retarget as RT, rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402
from mfb.core import retarget as R  # noqa: E402

folder, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
FRAMES = 24
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if str(detail) else ''}")


def run(op, **kw):
    """An operator's result, or {"ERROR": message} when it reports an error (which raises from Python)."""
    try:
        return op(**kw)
    except RuntimeError as exc:
        return {"ERROR": str(exc)}


# ------------------------------------------------------------------------------------------------ the clip

L, Rt = (1, "Left"), (-1, "Right")
TREE = [  # (name, parent, offset (x left, y up, z front) cm)
    ("Hips", None, (0, 0, 0)),
    *[j for s, S in (L, Rt) for j in (
        (f"{S[0]}HipJoint", "Hips", (0, 0, 0)), (f"{S}UpLeg", f"{S[0]}HipJoint", (9 * s, -5, 0)),
        (f"{S}Leg", f"{S}UpLeg", (0, -42, 0)), (f"{S}Foot", f"{S}Leg", (0, -40, 0)),
        (f"{S}ToeBase", f"{S}Foot", (0, -6, 12)))],
    ("LowerBack", "Hips", (0, 3, 0)), ("Spine", "LowerBack", (0, 12, 0)), ("Spine1", "Spine", (0, 12, 0)),
    ("Neck", "Spine1", (0, 14, 0)), ("Neck1", "Neck", (0, 6, 0)), ("Head", "Neck1", (0, 6, 0)),
    *[j for s, S in (L, Rt) for j in (
        (f"{S}Shoulder", "Spine1", (3 * s, 10, 0)), (f"{S}Arm", f"{S}Shoulder", (14 * s, 0, 0)),
        (f"{S}ForeArm", f"{S}Arm", (27 * s, 0, 0)), (f"{S}Hand", f"{S}ForeArm", (25 * s, 0, 0)))],
]
ENDS = {"LeftToeBase": (0, 0, 5), "RightToeBase": (0, 0, 5), "Head": (0, 15, 0), "LeftHand": (15, 0, 0),
        "RightHand": (-15, 0, 0)}


def pose_of(name, f):
    """(z, y, x) degrees of a joint on frame f: a walk."""
    ph = 2 * math.pi * f / FRAMES
    s = 1 if name.startswith("Left") else -1
    table = {
        "Hips": (0, 8 * math.sin(ph), 0),
        "LeftUpLeg": (0, 0, 25 * math.sin(ph)), "RightUpLeg": (0, 0, -25 * math.sin(ph)),
        "LeftLeg": (0, 0, 30 * (1 + math.sin(ph + 1))), "RightLeg": (0, 0, 30 * (1 - math.sin(ph + 1))),
        "LeftFoot": (0, 0, -10 * math.sin(ph)),
        "Spine": (0, 6 * math.sin(ph), 4), "Head": (0, 20 * math.sin(ph), -5),
        "LeftArm": (-65 + 10 * math.sin(ph), 0, -20 * math.sin(ph)),
        "RightArm": (65 + 10 * math.sin(ph), 0, -20 * math.sin(ph)),
        "LeftForeArm": (0, 25 + 15 * math.sin(ph), 0), "RightForeArm": (0, -25 - 15 * math.sin(ph), 0),
        "LeftShoulder": (5 * s, 0, 0), "RightShoulder": (-5, 0, 0),
    }
    return table.get(name, (0, 0, 0))


def write_bvh(path):
    lines = ["HIERARCHY"]
    kids = {}
    for n, p, _ in TREE:
        kids.setdefault(p, []).append(n)
    offsets = {n: o for n, _, o in TREE}

    def joint(n, depth):
        pad = "  " * depth
        lines.append(f"{pad}{'ROOT' if depth == 0 else 'JOINT'} {n}")
        lines.append(pad + "{")
        lines.append(f"{pad}  OFFSET {' '.join(f'{v:.4f}' for v in offsets[n])}")
        lines.append(f"{pad}  CHANNELS {'6 Xposition Yposition Zposition ' if depth == 0 else '3 '}"
                     f"Zrotation Yrotation Xrotation")
        for c in kids.get(n, []):
            joint(c, depth + 1)
        if n in ENDS:
            lines.extend([f"{pad}  End Site", pad + "  {",
                          f"{pad}    OFFSET {' '.join(f'{v:.4f}' for v in ENDS[n])}", pad + "  }"])
        lines.append(pad + "}")

    joint("Hips", 0)
    order = [n for n, _, _ in TREE]
    joint_order = []

    def collect(n):
        joint_order.append(n)
        for c in kids.get(n, []):
            collect(c)

    collect("Hips")
    lines += ["MOTION", f"Frames: {FRAMES}", "Frame Time: 0.0416667"]
    for f in range(FRAMES):
        vals = [0.0, 95.0 + 2.0 * math.sin(4 * math.pi * f / FRAMES), 4.0 * f]
        for n in joint_order:
            vals += pose_of(n, f)
        lines.append(" ".join(f"{v:.5f}" for v in vals))
    assert set(order) == set(joint_order)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def new_objects(before):
    return [o for o in bpy.data.objects if o.name not in before]


# ------------------------------------------------------------------------------------------------ measuring


PAIRS = [("upperarm_l", "lowerarm_l", "LeftArm", "LeftForeArm"), ("lowerarm_l", "hand_l", "LeftForeArm", "LeftHand"),
         ("upperarm_r", "lowerarm_r", "RightArm", "RightForeArm"), ("thigh_l", "calf_l", "LeftUpLeg", "LeftLeg"),
         ("calf_l", "foot_l", "LeftLeg", "LeftFoot"), ("calf_r", "foot_r", "RightLeg", "RightFoot"),
         ("foot_l", "ball_l", "LeftFoot", "LeftToeBase"), ("spine_01", "spine_03", "LowerBack", "Spine"),
         ("neck_01", "neck_02", "Neck", "Neck1"), ("clavicle_l", "upperarm_l", "LeftShoulder", "LeftArm")]


def head(obj, bone):
    return np.array(obj.matrix_world @ obj.pose.bones[bone].head)


def turn_of(arm, src):
    """(3, 3) in world space, how Retarget turns the clip about the vertical to face the way the body faces."""
    plan = RT._plan(bpy.context, arm, src)[0]
    w = np.array(arm.matrix_world.to_3x3().normalized())
    return w @ plan.turn @ w.T


def worst_angle(arm, src, names=lambda n: n, frames=(1, 7, 13, 19, 24), pairs=None):
    """The largest angle between a body joint's direction and its clip bone's, turned as Retarget turns the clip."""
    worst, turn = 0.0, turn_of(arm, src)
    for f in frames:
        bpy.context.scene.frame_set(f)
        for a, b, sa, sb in pairs or PAIRS:
            u, v = head(arm, b) - head(arm, a), turn @ (head(src, names(sb)) - head(src, names(sa)))
            cos = float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
            worst = max(worst, math.degrees(math.acos(max(-1.0, min(1.0, cos)))))
    return worst


def fcurve(arm, path, index):
    _, fcurves = RT.clip_action(arm)
    return next((fc for fc in fcurves or () if fc.data_path == path and fc.array_index == index), None)


def keys(arm, bone, prop="rotation_euler", index=0):
    fc = fcurve(arm, f'pose.bones["{bone}"].{prop}', index)
    return sorted(k.co[0] for k in fc.keyframe_points) if fc is not None else []


def keyed_bones(arm):
    _, fcurves = RT.clip_action(arm)
    return {fc.data_path.split('"')[1] for fc in fcurves or () if fc.data_path.startswith("pose.bones")}


# ------------------------------------------------------------------------------------------------ the test


def main():
    reset_scene()
    mfb.register()
    scene = bpy.context.scene
    scan = scan_folder(folder)
    arm = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="R", materials=False,
                                   blend_shapes=False))["armatures"]["body"]
    st = scene.mfb_retarget
    check("the Retarget panel and its operators are registered", hasattr(bpy.types, "MFB_PT_retarget")
          and {"retarget", "retarget_match_rest", "retarget_auto_map", "retarget_save_map", "retarget_load_map"}
          <= set(dir(bpy.ops.mfb)))

    r = run(bpy.ops.mfb.retarget)
    check("no Source: Retarget is greyed out", "ERROR" in r or r == {"CANCELLED"}, r)

    bvh = out / "walk_cmu.bvh"
    write_bvh(bvh)
    before = {o.name for o in bpy.data.objects}
    bpy.ops.import_anim.bvh(filepath=str(bvh), global_scale=0.01, update_scene_fps=False, update_scene_duration=True)
    src = next(o for o in new_objects(before) if o.type == "ARMATURE")
    check("Blender's BVH importer gives the clip an armature with an action", RT.clip_frames(src) == (1, FRAMES),
          RT.clip_frames(src))

    st.target = arm
    st.source = src
    joints = RT.body_joints(arm)
    mapping, missing = RT._mapping(st, src)
    check("picking the Source picks the preset that fits its names: BVH (CMU)", st.preset == "bvh_cmu", st.preset)
    check("one row per body joint a clip turns", [row.joint for row in st.bones] == joints and len(joints) > 80,
          len(joints))
    want = {"pelvis": "Hips", "spine_01": "LowerBack", "spine_03": "Spine", "spine_05": "Spine1", "neck_02": "Neck1",
            "clavicle_l": "LeftShoulder", "upperarm_l": "LeftArm", "hand_r": "RightHand", "ball_l": "LeftToeBase"}
    check("the CMU clip's bones are mapped by name", all(mapping.get(k) == v for k, v in want.items())
          and len(mapping) == 23 and not missing, f"{len(mapping)} mapped")
    check("bones the clip doesn't have stay unmapped (fingers, metacarpals, toes)",
          not any(R.is_digit(j) or "metacarpal" in j for j in mapping))

    # Match Rest Pose
    r = run(bpy.ops.mfb.retarget_match_rest)
    scene.frame_set(0)                                           # (no keys yet: the pose stays)
    bpy.context.view_layer.update()
    rest = src.data.bones
    worst = 0.0
    for a, b, sa, sb in PAIRS:
        u = head(arm, b) - head(arm, a)
        v = np.array(src.matrix_world @ rest[sb].head_local) - np.array(src.matrix_world @ rest[sa].head_local)
        worst = max(worst, math.degrees(math.acos(min(1.0, float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))))))
    check("Match Rest Pose: the body's limbs point the way the clip's do at rest (T-pose)",
          r == {"FINISHED"} and worst < 0.5, f"{r} {worst:.3f} deg")
    up_arm = head(arm, "lowerarm_l") - head(arm, "upperarm_l")
    check("Match Rest Pose: the A-pose arms are raised level", abs(up_arm[2]) < 0.01 * np.linalg.norm(up_arm),
          up_arm)

    for pb in arm.pose.bones:                                   # back to rest; and a key of the user's on the face
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    root = arm.pose.bones.get(rig.FACE_ROOT)
    user_attr = next((k for k in root.keys() if isinstance(root[k], float)), None) if root else None
    if user_attr:
        root.keyframe_insert(f'["{user_attr}"]', frame=5, group=rig.FACE_ROOT)
    arm.pose.bones["pelvis"].keyframe_insert("location", frame=100)

    rest_feet = min(head(arm, n)[2] for n in R.FEET)
    rest_hips = head(arm, "pelvis")
    r = run(bpy.ops.mfb.retarget)
    check("Retarget runs", r == {"FINISHED"}, r)
    check("keys on every frame of the clip", keys(arm, "upperarm_l") == list(range(1, FRAMES + 1)),
          keys(arm, "upperarm_l")[:3])
    check("the hips get location keys, the other joints don't",
          len(keys(arm, "pelvis", "location", 0)) == FRAMES + 1 and not keys(arm, "upperarm_l", "location", 0))
    driven = {rig.runtime(arm, "body").dna.definition.joint_names[j]
              for j in np.flatnonzero(rig.runtime(arm, "body").rig.driven_joints())}
    kb = keyed_bones(arm)
    check("only body joints get keys: not the root, the face, nor the joints the body rig drives",
          kb <= set(joints) | {rig.FACE_ROOT} and not kb & driven and "root" not in kb and "FACIAL_C_Jaw" not in kb,
          sorted(kb - set(joints))[:5])
    check("a joint between two mapped ones is keyed (spine_02, spine_04)", {"spine_02", "spine_04"} <= kb)
    face_fc = fcurve(arm, f'pose.bones["{rig.FACE_ROOT}"]["{user_attr}"]', 0) if user_attr else None
    check("the user's own keys stay (the face root's, the hips' outside the clip)",
          100.0 in keys(arm, "pelvis", "location", 0)
          and (not user_attr or [k.co[0] for k in face_fc.keyframe_points] == [5.0]), user_attr)

    check("the BVH clip faces the way the body does: it isn't turned", np.allclose(turn_of(arm, src), np.eye(3),
                                                                                    atol=1e-4), turn_of(arm, src))
    worst = worst_angle(arm, src)
    check("as Blender plays the keys, each mapped joint points where its clip bone points", worst < 1.0,
          f"{worst:.3f} deg")

    t_leg = sum(np.linalg.norm(np.array(arm.data.bones[b].head_local - arm.data.bones[a].head_local))
                for a, b in (("thigh_l", "calf_l"), ("calf_l", "foot_l"), ("thigh_r", "calf_r"), ("calf_r", "foot_r")))
    s_leg = sum(np.linalg.norm(np.array(src.matrix_world @ src.data.bones[b].head_local)
                               - np.array(src.matrix_world @ src.data.bones[a].head_local))
                for a, b in (("LeftUpLeg", "LeftLeg"), ("LeftLeg", "LeftFoot"), ("RightUpLeg", "RightLeg"),
                             ("RightLeg", "RightFoot")))
    k = t_leg / s_leg
    scene.frame_set(1)
    h1, s1 = head(arm, "pelvis"), head(src, "Hips")
    scene.frame_set(FRAMES)
    h2, s2 = head(arm, "pelvis"), head(src, "Hips")
    check("the hips walk forward as the clip's, scaled by the legs",
          np.allclose((h2 - h1)[:2], k * (s2 - s1)[:2], atol=1e-3) and (h2 - h1)[1] < -0.5,
          f"body {(h2 - h1)[:2]}, clip x{k:.3f} {(s2 - s1)[:2]}")
    lows = []
    for f in range(1, FRAMES + 1):
        scene.frame_set(f)
        lows.append(min(head(arm, n)[2] for n in R.FEET))
    check("the feet stay on the ground: the lowest foot joint comes down to where it is at rest",
          abs(min(lows) - rest_feet) < 1e-3 and max(lows) - min(lows) < 0.2, f"{min(lows) - rest_feet:+.4f} m")
    scene.frame_set(13)
    moved = sum(1 for n in driven if n in arm.pose.bones and (arm.pose.bones[n].location.length > 1e-5 or any(
        abs(v) > 1e-4 for v in arm.pose.bones[n].rotation_euler)))
    check("the body rig's twist and corrective joints follow the retargeted pose", moved > 5, f"{moved} moved")
    hips_rest_gap = h1 - rest_hips
    check("the hips start near where they stand at rest", np.linalg.norm(hips_rest_gap) < 0.15, hips_rest_gap)

    # a second run replaces the keys; the clip turned and moved gives the same motion
    before_vals = [fcurve(arm, 'pose.bones["upperarm_l"].rotation_euler', i).evaluate(9) for i in range(3)]
    before_loc = [fcurve(arm, 'pose.bones["pelvis"].location', i).evaluate(9) for i in range(3)]
    src.rotation_euler = (0.0, 0.0, math.pi)
    src.location = (1.5, -2.0, 0.0)
    bpy.context.view_layer.update()
    r = run(bpy.ops.mfb.retarget)
    after_vals = [fcurve(arm, 'pose.bones["upperarm_l"].rotation_euler', i).evaluate(9) for i in range(3)]
    after_loc = [fcurve(arm, 'pose.bones["pelvis"].location', i).evaluate(9) for i in range(3)]
    check("a second Retarget replaces the keys on the clip's frames", r == {"FINISHED"}
          and keys(arm, "upperarm_l") == list(range(1, FRAMES + 1)) and 100.0 in keys(arm, "pelvis", "location", 0))
    check("the clip turned and moved in the scene gives the same motion (it is turned to face the way the body does)",
          np.allclose(before_vals, after_vals, atol=1e-4) and np.allclose(before_loc, after_loc, atol=1e-4),
          f"{np.abs(np.subtract(before_vals, after_vals)).max():.1e}")
    src.rotation_euler, src.location = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()

    # options
    st.fingers, st.scale_root, st.feet = False, False, False
    r = run(bpy.ops.mfb.retarget)
    scene.frame_set(1)
    h1, s1 = head(arm, "pelvis"), head(src, "Hips")
    scene.frame_set(FRAMES)
    h2, s2 = head(arm, "pelvis"), head(src, "Hips")
    check("Scale Root Motion off: the hips move as far as the clip's", r == {"FINISHED"}
          and np.allclose((h2 - h1)[:2], (s2 - s1)[:2], atol=1e-3), f"{(h2 - h1)[:2]} {(s2 - s1)[:2]}")
    st.fingers, st.scale_root, st.feet = True, True, True

    # bone maps: save, change, load; a broken file changes nothing
    path = out / "my_map.json"
    r = run(bpy.ops.mfb.retarget_save_map, filepath=str(path))
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    check("Save Bone Map writes the map as JSON", r == {"FINISHED"} and data.get("bones", {}).get("pelvis") == "Hips"
          and len(data.get("bones", {})) == 23, r)
    st.bones[0].bone = ""
    r = run(bpy.ops.mfb.retarget_load_map, filepath=str(path))
    check("Load Bone Map gives it back, as a Custom map", r == {"FINISHED"} and st.preset == RT.CUSTOM
          and RT._mapping(st, src)[0] == mapping, r)
    bad = out / "broken.json"
    bad.write_text("{ not json", encoding="utf-8")
    rows = [(row.joint, row.bone) for row in st.bones]
    r = run(bpy.ops.mfb.retarget_load_map, filepath=str(bad))
    check("a broken map file is refused, saying why, and the map stays",
          "ERROR" in r and "JSON" in r["ERROR"] and rows == [(row.joint, row.bone) for row in st.bones], r)

    # the panel and its list
    class Recorder:
        def __init__(self, ops):
            object.__setattr__(self, "ops", ops)

        def __getattr__(self, name):
            def call(*args, **kw):
                if name == "operator":
                    self.ops.append(args[0])
                return self
            return call

        def __setattr__(self, name, value):
            pass

    drawn = []
    RT.MFB_PT_retarget.draw(type("P", (), {"layout": Recorder(drawn)})(), bpy.context)
    check("the panel draws: Auto-Map, Load and Save Bone Map, Match Rest Pose and Retarget",
          {"mfb.retarget_auto_map", "mfb.retarget_load_map", "mfb.retarget_save_map", "mfb.retarget_match_rest",
           "mfb.retarget"} <= set(drawn), drawn)
    stub = type("U", (), {"bitflag_filter_item": 1 << 30, "filter_name": ""})()
    st.unmapped_only = True
    flags, _ = RT.MFB_UL_retarget_bones.filter_items(stub, bpy.context, st, "bones")
    shown = {row.joint for row, f in zip(st.bones, flags) if f}
    check("Unmapped Only lists the joints without a clip bone, and only those",
          shown == {row.joint for row in st.bones if not row.bone} and "index_01_l" in shown and "pelvis" not in shown,
          len(shown))
    st.unmapped_only = False

    # refusals change nothing
    count = len(keys(arm, "upperarm_l"))
    still = bpy.data.objects.new("still", src.data.copy())
    scene.collection.objects.link(still)
    st.source = still
    r = run(bpy.ops.mfb.retarget)
    check("a clip without animation is refused, saying so", "ERROR" in r and "no animation" in r["ERROR"], r)
    st.source = src
    hips_row = next(row for row in st.bones if row.joint == "pelvis")
    hips_row.bone = ""
    r = run(bpy.ops.mfb.retarget)
    check("a map without the hips is refused, saying what to map", "ERROR" in r and "pelvis" in r["ERROR"], r)
    check("refusals add no keys", len(keys(arm, "upperarm_l")) == count)
    hips_row.bone = "Hips"

    # the same clip with Mixamo's names, through FBX
    names = {"Hips": "Hips", "LowerBack": "Spine", "Spine": "Spine1", "Spine1": "Spine2", "Neck": "Neck",
             "Head": "Head", **{f"{S}{n}": f"{S}{n}" for S in ("Left", "Right")
                                for n in ("Shoulder", "Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "ToeBase")}}
    names["Neck1"] = "NeckTwist"                               # Mixamo has one neck bone; this one isn't mapped
    for old, new in names.items():
        src.data.bones[old].name = "mixamorig:" + new
    fbx = out / "walk_mixamo.fbx"
    bpy.ops.object.select_all(action="DESELECT")
    src.select_set(True)
    bpy.context.view_layer.objects.active = src
    bpy.ops.export_scene.fbx(filepath=str(fbx), use_selection=True, object_types={"ARMATURE"}, add_leaf_bones=False,
                             bake_anim=True, bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False)
    before = {o.name for o in bpy.data.objects}
    bpy.ops.import_scene.fbx(filepath=str(fbx))
    fsrc = next(o for o in new_objects(before) if o.type == "ARMATURE")
    st.source = fsrc
    check("an FBX clip with Mixamo names gets the Mixamo preset", st.preset == "mixamo"
          and RT._mapping(st, fsrc)[0].get("upperarm_l") == "mixamorig:LeftArm", st.preset)
    r = run(bpy.ops.mfb.retarget)
    mix = {"LowerBack": "Spine", "Spine": "Spine1", "Spine1": "Spine2", "Neck1": "Neck1"}
    turn = turn_of(arm, fsrc)
    yaw = math.degrees(math.atan2(turn[1, 0], turn[0, 0]))
    check("the FBX clip's rest is the frame it was exported on (the importer's), its hips turned a little: the clip "
          "is turned about the vertical only, to face the way the body faces",
          np.allclose(turn[:, 2], (0, 0, 1), atol=1e-6) and 0.5 < abs(yaw) < 15, f"{yaw:.2f} deg")
    first = RT.clip_frames(fsrc)[0]                             # the FBX round trip starts it a frame later
    worst = worst_angle(arm, fsrc, names=lambda n: "mixamorig:" + mix.get(n, n), frames=range(first, first + 24, 6),
                        pairs=[p for p in PAIRS if p[2] != "Neck"])      # Mixamo has no second neck bone
    check("the FBX clip (Blender's FBX importer) retargets the same way", r == {"FINISHED"} and worst < 1.0,
          f"{r} {worst:.3f} deg")


try:
    main()
except Exception:
    traceback.print_exc()
    results.append(False)
print(f"\n{sum(results)} passed, {len(results) - sum(results)} failed")
sys.exit(0 if results and all(results) else 1)

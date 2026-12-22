"""Headless test of Finger Controls (blender/fingers.py) on the archetype body.

blender -b --factory-startup --python tests/blender_fingers_test.py -- <archetype_folder> <out_dir>

1. Add Finger Controls: 13 keyable sliders on each hand bone, a constraint per turn with a driver Blender runs without
   Python; at 0 the hands don't move. Run again, or on a baked character or a hand without its joints: refused, nothing
   changed. Undo takes them off.
2. A slider turns its joints as core.fingers says, after the joint's own rotation (a pose adds up with it); the hand's
   helper joints follow as they do for the same rotation keyed on the joint; the other fingers stay.
3. Keyed sliders play; Bake to Bones keys the joints so each frame shows what it showed, the right hand in Euler
   rotation; the controls, the sliders and their keys are gone. Without animation, it sets the pose once.
4. Remove gives the fingers back their own rotation.
5. Saved and opened again without the add-on, the sliders still turn the fingers.
"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import fingers as FB  # noqa: E402
from mfb.blender import rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble  # noqa: E402
from mfb.core import fingers as F  # noqa: E402

folder, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if str(detail) else ''}")


def arm():
    return bpy.data.objects[ARM]


def update():
    arm().update_tag()                      # a custom property set from a script: the drivers read it on the next update
    bpy.context.view_layer.update()


def local(pb):
    """A pose bone's rotation as evaluated (its constraints too), relative to rest, as a 3x3 array."""
    m = arm().convert_space(pose_bone=pb, matrix=pb.matrix, from_space="POSE", to_space="LOCAL")
    return np.array(m.to_3x3().normalized())


def poses(names):
    return {n: np.array(arm().pose.bones[n].matrix) for n in names}


def worst(a, b):
    return max(float(np.abs(a[n] - b[n]).max()) for n in a)


def finger_joints(sides="lr"):
    return [j for s in sides for f in F.FINGERS for j in F.segments(f, s)]


def helpers(side="l"):
    """The hand's joints the body rig drives (bulges, halves, palm...)."""
    rt = rig.runtime(arm(), "body")
    names = rt.dna.definition.joint_names
    return [names[j] for j in np.nonzero(rt.rig.driven_joints())[0]
            if names[j].endswith(f"_{side}") and names[j].split("_")[0] in F.FINGERS]


def ours(pb):
    return [c for c in pb.constraints if c.name.startswith(rig.TURN_PREFIX)]


def set_sliders(side, **values):
    hand = arm().pose.bones[F.hand(side)]
    for k, v in values.items():
        hand[k] = v
    update()


try:
    reset_scene()
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "fingers.blend"))
    mfb.register()
    res = assemble(AssembleOptions(body_dna=str(Path(folder) / "SKM_Body.dna"), name="F", materials=False))
    ARM = res["armatures"]["body"].name
    bpy.context.view_layer.objects.active = arm()
    scene = bpy.context.scene
    check("the Finger Controls panel sits under Body Shape", getattr(bpy.types, "MFB_PT_fingers", None) is not None
          and bpy.types.MFB_PT_fingers.bl_parent_id == "MFB_PT_body")
    for n in finger_joints("r"):                    # the right hand turns in Euler, the left in quaternions
        arm().pose.bones[n].rotation_mode = "XYZ"
    rig.update_rig(arm(), force=True)
    update()
    joints = finger_joints()
    at_rest = poses(joints + helpers())

    # ------------------------------------------------------------------------------------ 1. add, refuse, undo
    bpy.ops.ed.undo_push(message="before")
    check("Add Finger Controls can run on the character", bpy.ops.mfb.fingers_add.poll())
    bpy.ops.mfb.fingers_add()
    bpy.ops.ed.undo_push(message="added")
    pbs = arm().pose.bones
    hand = pbs["hand_l"]
    sl = {s.name: s for s in F.sliders()}
    ui = hand.id_properties_ui("curl_index").as_dict()
    check("13 sliders on each hand bone, at 0, with their ranges", all(
        all(isinstance(pbs[F.hand(s)].get(n), float) and pbs[F.hand(s)][n] == 0.0 for n in F.SLIDER_NAMES)
        for s in "lr") and ui["min"] == sl["curl_index"].low and ui["max"] == sl["curl_index"].high, ui)
    turns = {s: F.plan(FB.rest(arm()), s) for s in "lr"}
    cons = [c for n in joints for c in ours(pbs[n])]
    drivers = [fc for fc in arm().animation_data.drivers if ".constraints[" in fc.data_path]
    check("a constraint and a driver per turn (21 per hand)", len(cons) == len(drivers) == 42
          == sum(len(t) for t in turns.values()), f"{len(cons)} constraints, {len(drivers)} drivers")
    check("every driver is valid and a simple expression (runs with the add-on off and scripts not allowed)",
          all(fc.driver.is_valid and fc.driver.is_simple_expression for fc in drivers))
    check("the armature records both hands", FB.sides(arm()) == "lr")
    check("at 0, no finger and no helper joint moves", worst(poses(joints + helpers()), at_rest) < 1e-5,
          f"{worst(poses(joints + helpers()), at_rest):.2e}")
    check("once on both hands, Add can't run again", not bpy.ops.mfb.fingers_add.poll())
    bpy.ops.ed.undo()
    check("undo takes the controls off", not FB.sides(arm()) and not ours(arm().pose.bones["index_01_l"])
          and "curl_index" not in arm().pose.bones["hand_l"])
    bpy.ops.ed.redo()
    check("redo puts them back", FB.sides(arm()) == "lr" and len(ours(arm().pose.bones["index_01_l"])) == 2)
    pbs, hand, scene = arm().pose.bones, arm().pose.bones["hand_l"], bpy.context.scene     # undo: look up again

    arm()[rig.PROP_BAKE] = {"start": 1, "end": 2}
    try:
        FB.add(arm())
        check("a baked character is refused", False)
    except FB.Refused as exc:
        check("a baked character is refused", "Un-bake" in str(exc), exc)
    del arm()[rig.PROP_BAKE]
    other = bpy.data.objects.new("NoHands", bpy.data.armatures.new("NoHands"))
    scene.collection.objects.link(other)
    other["mfb_body_dna"] = "x.dna"
    bpy.context.view_layer.objects.active = other
    bpy.ops.object.mode_set(mode="EDIT")
    other.data.edit_bones.new("root").tail = (0, 0, 1)
    bpy.ops.object.mode_set(mode="OBJECT")
    try:
        FB.add(other)
        check("an armature without hand joints is refused, nothing changed", False)
    except FB.Refused as exc:
        check("an armature without hand joints is refused, nothing changed", "missing" in str(exc)
              and not FB.sides(other) and not len(other.pose.bones["root"].keys()), exc)
    bpy.data.objects.remove(other)
    bpy.context.view_layer.objects.active = arm()

    # ------------------------------------------------------------------------------------ 2. what a slider does
    set_sliders("l", curl_index=1.0)
    rig.update_rig(arm(), force=True)
    by = F.by_joint(turns["l"])
    vals = FB.values(arm(), "l")
    off = max(float(np.abs(local(pbs[n]) - F.turned(np.eye(3), by[n], vals)).max()) for n in F.segments("index", "l"))
    check("Curl turns the index's three joints as the maths says", off < 1e-4, f"{off:.2e}")
    span = (pbs["index_03_l"].tail - pbs["index_01_l"].head).length
    rest_span = (arm().data.bones["index_03_l"].tail_local - arm().data.bones["index_01_l"].head_local).length
    check("the index folds: its tip comes nearer its knuckle", span < 0.8 * rest_span,
          f"{span * 100:.1f} cm, {rest_span * 100:.1f} cm at rest")
    still = [n for n in joints if not n.startswith("index") or n.endswith("_r")]
    check("the other fingers and the other hand stay", worst(poses(still), {n: at_rest[n] for n in still}) < 1e-5)
    moved = [n for n in helpers() if n.startswith("index")
             and np.abs(np.array(pbs[n].matrix) - at_rest[n]).max() > 1e-4]
    check("the index's helper joints follow the body rig", len(moved) >= 5, f"{len(moved)}: {moved[:4]}")
    by_slider = poses([n for n in helpers() if n.startswith("index")])
    # the same rotation keyed on the joints themselves: the body rig gives the helpers the same
    set_sliders("l", curl_index=0.0)
    for n in F.segments("index", "l"):
        pbs[n].rotation_quaternion = Matrix(F.turned(np.eye(3), by[n], {"curl_index": 1.0}).tolist()).to_quaternion()
    update()
    rig.update_rig(arm(), force=True)
    by_bones = poses(list(by_slider))
    check("the helpers are where the same rotation keyed on the joints puts them", worst(by_slider, by_bones) < 1e-4,
          f"{worst(by_slider, by_bones):.2e}")
    pose = Quaternion((1, 0, 0), math.radians(10)) @ Quaternion((0, 1, 0), math.radians(-8))
    for n in F.segments("index", "l"):
        pbs[n].rotation_quaternion = pose
    set_sliders("l", curl_index=0.5, fist=0.3, spread_index=-0.6, spread_all=0.4)
    vals = FB.values(arm(), "l")
    base = np.array(pose.to_matrix())
    off = max(float(np.abs(local(pbs[n]) - F.turned(base, by[n], vals)).max()) for n in F.segments("index", "l"))
    check("a pose on the joints and the sliders add up: the sliders turn after the pose", off < 1e-4, f"{off:.2e}")
    for n in F.segments("index", "l"):
        pbs[n].rotation_quaternion = (1, 0, 0, 0)
    set_sliders("l", curl_index=0.0, fist=0.0, spread_index=0.0, spread_all=0.0)

    # ------------------------------------------------------------------------------------ 3. keys and Bake to Bones
    scene.frame_start, scene.frame_end = 1, 11
    for frame, values in ((1, {"curl_middle": 0.0, "thumb_across": 0.0}), (11, {"curl_middle": 1.0, "thumb_across": 0.8})):
        scene.frame_set(frame)
        set_sliders("l", **values)
        set_sliders("r", fist=values["curl_middle"])
        bpy.ops.mfb.fingers_key()
    pbs["ring_01_l"].rotation_quaternion = Quaternion((0, 0, 1), 0.2)          # a joint keyed by hand (or a pose)
    pbs["ring_01_l"].keyframe_insert("rotation_quaternion", frame=1)
    pbs["ring_01_l"].rotation_quaternion = Quaternion((0, 0, 1), -0.1)
    pbs["ring_01_l"].keyframe_insert("rotation_quaternion", frame=11)
    scene.frame_set(6)
    check("keyed sliders play", abs(pbs["hand_l"]["curl_middle"] - 0.5) < 1e-6
          and abs(pbs["hand_r"]["fist"] - 0.5) < 1e-6)
    shown = {}
    for frame in (1, 4, 6, 11):
        scene.frame_set(frame)
        shown[frame] = {n: local(arm().pose.bones[n]) for n in joints}
    check("the sliders move the fingers on the frames between keys",
          worst(shown[6], shown[1]) > 0.1 and worst(shown[11], shown[6]) > 0.1)
    scene.frame_set(4)
    bpy.ops.mfb.fingers_bake()
    pbs = arm().pose.bones
    paths = {fc.data_path for fc in rig.slot_fcurves(arm().animation_data.action,
                                                    getattr(arm().animation_data, "action_slot", None))}
    check("Bake to Bones removes the controls, the sliders and their keys", not FB.sides(arm())
          and not any(ours(pbs[n]) for n in joints) and not len(arm().animation_data.drivers)
          and not any(n in pbs[F.hand(s)] for s in "lr" for n in F.SLIDER_NAMES)
          and not any('"]["' in p for p in paths))
    check("the finger joints are keyed (the right hand in Euler rotation)",
          'pose.bones["middle_02_l"].rotation_quaternion' in paths and 'pose.bones["index_03_r"].rotation_euler' in paths)
    check("Bake to Bones gives back the frame it was on", scene.frame_current == 4)
    off = 0.0
    for frame in (1, 4, 6, 11):
        scene.frame_set(frame)
        off = max(off, worst({n: local(arm().pose.bones[n]) for n in joints}, shown[frame]))
    check("each frame shows what it showed (the hand-keyed ring joint too)", off < 1e-4, f"{off:.2e}")

    # without animation: once, as a pose
    arm().animation_data_clear()
    bpy.ops.mfb.fingers_add()
    pbs = arm().pose.bones
    for n in joints:
        pbs[n].rotation_quaternion, pbs[n].rotation_euler = (1, 0, 0, 0), (0, 0, 0)
    set_sliders("l", curl_pinky=0.7, spread_thumb=-0.5)
    set_sliders("r", spread_all=0.6)
    before = {n: local(pbs[n]) for n in joints}
    bpy.ops.mfb.fingers_bake()
    update()
    pbs = arm().pose.bones
    after = {n: local(pbs[n]) for n in joints}
    ad = arm().animation_data
    check("with nothing animated, Bake to Bones sets the pose once, without keys",
          worst(after, before) < 1e-4 and (ad is None or ad.action is None) and not FB.sides(arm()),
          f"{worst(after, before):.2e}")

    # ------------------------------------------------------------------------------------ 4. remove
    for n in joints:
        pbs[n].rotation_quaternion, pbs[n].rotation_euler = (1, 0, 0, 0), (0, 0, 0)
    pbs["pinky_02_l"].rotation_quaternion = Quaternion((0, 0, 1), 0.3)
    update()
    own = {n: local(pbs[n]) for n in joints}
    bpy.ops.mfb.fingers_add()
    set_sliders("l", fist=1.0)
    check("Fist curls the fingers", worst({n: local(arm().pose.bones[n]) for n in joints}, own) > 0.5)
    bpy.ops.mfb.fingers_remove()
    update()
    check("Remove gives the fingers back their own rotation, and takes the sliders off",
          worst({n: local(arm().pose.bones[n]) for n in joints}, own) < 1e-5 and not FB.sides(arm())
          and "fist" not in arm().pose.bones["hand_l"])

    # ------------------------------------------------------------------------------------ 5. without the add-on
    bpy.ops.mfb.fingers_add()
    path = out / "fingers_saved.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(path))
    mfb.unregister()
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    check("the file opens with the add-on off and scripts not allowed", not hasattr(bpy.types, "MFB_PT_fingers")
          and not bpy.context.preferences.filepaths.use_scripts_auto_execute)
    a = bpy.data.objects[ARM]
    a.pose.bones["hand_l"]["curl_ring"] = 1.0
    a.update_tag()
    bpy.context.view_layer.update()
    con = a.pose.bones["ring_02_l"].constraints[FB.constraint_name("curl")]
    want = next(t for t in F.plan(FB.rest(a), "l") if t.joint == "ring_02_l" and t.kind == "curl")
    check("without the add-on, a slider still turns its joints", abs(con.to_min_z_rot - want.radians) < 1e-5
          and abs(want.radians) > 0.5, f"{con.to_min_z_rot:.4f} rad, {want.radians:.4f} wanted")
except Exception:
    import traceback
    traceback.print_exc()
    check("the test ran to its end", False)

print(f"{sum(results)} passed, {len(results) - sum(results)} failed")
sys.exit(0 if all(results) else 1)

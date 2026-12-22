"""Headless test of the rig and animation tools together, on the archetype: one tool's result under another.

blender -b --factory-startup --python tests/blender_rig_fixes_test.py -- <ArchetypeDNA folder> <out_dir> [case ...]

Bake and Remove Controls over old hip keys; Bake Rig Animation with a clothing corrective and an ear a face expression
drives; the face's neck joints on separate skeletons; Import Animation at a lower Face Rig LOD, at another frame rate
and with the Body Animation Controls on; the Pose Stress Test on a joint with Euler keys and on a baked character; a
second prop gripped by the hand that holds one; Hand Range of Motion under an import; Blink left out of Raw Attributes.
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _character import (arguments, character, check, fresh, key_turn, op, pose_joint, run, select,  # noqa: E402
                        shirt, shown, temp, turn)
from mfb.blender import body_controls as BC, export_ue, rig  # noqa: E402
from mfb.core import livelink as LL, stress  # noqa: E402

(arch, out), only = arguments(2)
ctx = bpy.context
POSE = "lowerarm_l_in_90"


def build(**kw):
    fresh()
    ctx.scene.frame_start, ctx.scene.frame_end = 1, 10
    return character(arch, **kw)


def body_animation(arm) -> str:
    """The rig's animation, written by Export to Unreal."""
    folder = temp(out)
    export_ue.export_unreal(ctx, arm, folder, character=False, animation=False, dna=False, body_animation=True)
    return str(next(folder.glob("*_body_anim.fbx")))


def controls_bake_over_hip_keys():
    arm = build()["body"]
    pelvis = arm.pose.bones["pelvis"]
    pelvis.keyframe_insert("location", frame=1)
    pelvis.location = (0.5, 0.0, 0.0)
    pelvis.keyframe_insert("location", frame=10)
    select(arm)
    op("body_controls_add", armature=arm.name)
    hand = next(b for b in BC.controls_of(arm).pose.bones if "hand" in b.name.lower())
    hand.keyframe_insert("location", frame=1)
    hand.location.z += 0.1
    hand.keyframe_insert("location", frame=10)
    ctx.scene.frame_set(10)
    before = shown(arm, "pelvis")
    select(arm)
    done, why = op("body_controls_bake", armature=arm.name)
    ctx.scene.frame_set(10)
    moved = np.linalg.norm(shown(arm, "pelvis")[:3, 3] - before[:3, 3]) * 100
    check("Bake and Remove Controls keeps the hips where the controls had them, over the joint's old location keys",
          done and moved < 0.01, f"{moved:.2f} cm {why}")


def bake_with_correctives_and_driven_bones():
    arm = build()["body"]
    op("add_extra_bones", armature=arm.name, preset="EARS")
    names = rig.runtime(arm, "head").dna.definition.raw_control_names
    expression = next(n.rpartition(".")[2] for n in names if "browDown" in n and n.endswith("L"))
    done, why = op("drive_extra_bone", armature=arm.name, bone="ear_01_l", expression=expression, axis="0", degrees=40)
    check("an ear is driven by an expression", done, why)
    sleeve = shirt(arm, "Sleeve")
    sleeve.shape_key_add(name="Basis")
    sleeve.shape_key_add(name=POSE)
    sleeve[rig.PROP_CORRECTIVES] = [POSE]
    rig.update_rig(arm, force=True)              # Blender gives a new shape key the value 1
    joint, turned = pose_joint(arm, POSE)
    key_turn(arm, joint, tuple(Quaternion(turned).to_euler()))
    board = bpy.data.objects[arm[rig.PROP_BOARD_NAME]]
    knob = next(p for p in board.pose.bones if "brow_down" in p.name and "_L_" in p.name)
    knob.keyframe_insert("location", frame=1)
    knob.location = (0.0, board["mfb_board_unit"], 0.0)
    knob.keyframe_insert("location", frame=10)

    def seen():
        rows = []
        for frame in (1, 10):
            ctx.scene.frame_set(frame)
            rig.update_rig(arm)
            ctx.view_layer.update()
            ear = arm.evaluated_get(ctx.evaluated_depsgraph_get()).pose.bones["ear_01_l"].matrix_basis.to_euler().x
            rows.append((sleeve.data.shape_keys.key_blocks[POSE].value, math.degrees(ear)))
        return np.array(rows)
    live = seen()
    check("live, the corrective and the ear play", live[0].max() < 0.01 and live[1, 0] > 0.9
          and abs(live[1, 1] - 40) < 1, live.round(2).tolist())
    select(arm)
    done, why = op("bake_rig")
    baked = seen()
    check("baked, they play the same", done and np.abs(baked - live).max() < 0.05, f"{baked.round(2).tolist()} {why}")
    done, why = op("unbake_rig")
    check("Un-bake, and they are live again", done and np.abs(seen() - live).max() < 0.05, why)


def neck_on_separate_skeletons():
    bend = {"neck_01": (20, 0, 0), "head": (20, 0, 0)}
    largest = {}
    for combined in (True, False):
        arms = build(combine_skeletons=combined)
        turn(arms["body"], bend)
        for arm in dict.fromkeys((arms["body"], arms["head"])):
            rig.update_rig(arm, force=True)
            ctx.view_layer.update()
        largest[combined] = max(abs(math.degrees(a)) for pb in arms["head"].pose.bones if "Neck" in pb.name
                                for a in pb.rotation_euler)
    check("on separate skeletons the face's neck joints turn with the body's neck as on one skeleton",
          largest[True] > 1 and abs(largest[True] - largest[False]) < 0.1, largest)


def import_at_lower_lod():
    arm = build()["body"]
    key_turn(arm, "upperarm_l", (0.0, 0.5, 0.0))
    path = body_animation(arm)
    arm.animation_data_clear()
    arm["mfb_rig_lod"] = 2
    rig.forget(arm, "body")
    rig.update_rig(arm, force=True)
    select(arm)
    done, why = op("import_animation", armature=arm.name, body_path=path)
    keyed = {fc.data_path for fc in rig.slot_fcurves(arm.animation_data.action, arm.animation_data.action_slot)} \
        if done else set()
    arm["mfb_rig_lod"] = 0
    rig.forget(arm, "body")
    rig.update_rig(arm, force=True)
    driven = [arm.pose.bones[i] for i in rig.driven_bones(rig.runtime(arm, "body"))]
    taken = [pb.name for pb in driven if any(p.startswith(pb.path_from_id()) for p in keyed)]
    check("Import Animation at Face Rig LOD 2 keys no joint the rig drives at LOD 0", done and keyed and not taken,
          f"{len(taken)} of {len(driven)} keyed {why}")


def import_at_another_rate():
    arm = build()["body"]
    scene = ctx.scene
    scene.render.fps, scene.frame_end = 30, 31
    key_turn(arm, "upperarm_l", (0.0, 1.0, 0.0), frames=(1, 31))
    path = body_animation(arm)
    arm.animation_data_clear()
    scene.render.fps = 24
    select(arm)
    done, why = op("import_animation", armature=arm.name, body_path=path)
    check("Import Animation keeps the scene's frame rate", done and scene.render.fps == 24, f"{scene.render.fps} {why}")
    curve = next(fc for fc in rig.slot_fcurves(arm.animation_data.action, arm.animation_data.action_slot)
                 if fc.data_path.startswith('pose.bones["upperarm_l"].rotation'))
    first, last = curve.range()
    check("one second at 30 fps lasts one second at 24", abs((last - first) - 24) < 1e-3, f"{last - first} frames")
    scene.render.fps = 30
    bpy.ops.object.armature_add()
    other = ctx.object
    other.pose.bones[0].keyframe_insert("location", frame=1)
    select(other)
    wrong = str(temp(out) / "other.fbx")
    bpy.ops.export_scene.fbx(filepath=wrong, use_selection=True)
    scene.render.fps = 24
    select(arm)
    done, why = op("import_animation", armature=arm.name, body_path=wrong)
    check("an animation that is refused leaves the frame rate and the selection", not done and scene.render.fps == 24
          and ctx.selected_objects == [arm], f"{scene.render.fps}, {[o.name for o in ctx.selected_objects]}")


def keys_under_controls():
    arm = build()["body"]
    key_turn(arm, "upperarm_l", (0.0, 0.8, 0.0))
    path = body_animation(arm)
    select(arm)
    op("body_controls_add", armature=arm.name)
    ctx.view_layer.update()
    done, why = op("import_animation", armature=arm.name, body_path=path)
    check("Import Animation is refused while the Body Animation Controls hold the body", not done and "Controls" in why,
          why)
    done, why = op("hand_rom")
    check("so is Hand Range of Motion, for the wrist", not done and "Wrist" in why, why)
    try:
        export_ue.export_unreal(ctx, arm, temp(out), character=False, animation=False, dna=False, body_animation=True)
        why = ""
    except export_ue.Refused as exc:
        why = str(exc)
    check("so is Export to Unreal's Body Animation", "Bake and Remove Controls" in why, why)


def import_over_hand_rom():
    arm = build()["body"]
    key_turn(arm, "upperarm_l", (0.0, 0.8, 0.0))
    path = body_animation(arm)
    select(arm)
    done, why = op("hand_rom")
    check("Hand Range of Motion is keyed", done, why)
    done, why = op("import_animation", armature=arm.name, body_path=path)
    check("Import Animation is refused on its action, which Remove deletes", not done and "Remove" in why, why)
    op("hand_rom_remove")
    done, why = op("import_animation", armature=arm.name, body_path=path)
    check("after Remove it imports", done, why)


def stress_test_keeps_keys():
    arm = build()["body"]
    key_turn(arm, "lowerarm_l", (0.0, 0.0, 1.2))
    ctx.scene.frame_set(10)
    before = shown(arm, "lowerarm_l")
    st = ctx.scene.mfb_stress
    st.armature = arm
    raw = rig.runtime(arm, "body").dna.definition.raw_control_names
    row = st.results.add()
    row.name, row.part, row.kind = "lowerarm_l", "body", stress.JOINT_POSE
    row.raw = json.dumps([[raw.index(f"lowerarm_l.{q}"), v] for q, v in zip(("qx", "qy", "qz", "qw"),
                                                                           (0.0, 0.0, 0.7071, 0.7071))
                          if f"lowerarm_l.{q}" in raw] or
                         [[i, v] for i, v in zip([k for k, n in enumerate(raw) if n.startswith("lowerarm_l.")],
                                                 (0.0, 0.0, 0.7071, 0.7071))])
    st.index = len(st.results) - 1
    ctx.view_layer.update()
    posed = np.abs(shown(arm, "lowerarm_l") - before).max()
    check("a joint pose of the Pose Stress Test shows on the joint, in its own rotation mode",
          posed > 0.05 and arm.pose.bones["lowerarm_l"].rotation_mode == "XYZ", f"{posed:.3f} {st.status}")
    ctx.scene.frame_set(1)
    ctx.scene.frame_set(10)
    left = np.abs(shown(arm, "lowerarm_l") - before).max()
    check("and its keys play on", left < 1e-4, f"{left:.4f}")
    select(arm)
    done, why = op("bake_rig")
    drive = arm.get(rig.PROP_DRIVE)
    st.index = -1
    st.index = len(st.results) - 1
    check("on a baked character it says so and changes nothing", done and arm.get(rig.PROP_DRIVE) == drive
          and "bake" in st.status.lower(), f"{st.status} {why}")


def second_prop():
    arm = build(head=False)["body"]
    st = ctx.scene.mfb_grip
    st.parent = True
    st.hand = next(i.identifier for i in st.bl_rna.properties["hand"].enum_items
                   if i.identifier.lower().startswith("l"))
    holder = bpy.data.objects.new("Holder", None)
    ctx.scene.collection.objects.link(holder)
    at = arm.matrix_world @ arm.data.bones["middle_01_l"].tail_local + Vector((0.0, -0.02, -0.04))
    props = []
    for name in ("First", "Second"):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.03, location=at)
        ctx.object.name = name
        props.append(ctx.object)
    first, second = props
    first.parent = holder
    select(arm, first)
    op("grip")
    check("the first prop is on the hand", first.parent == arm)
    select(arm, second)
    done, why = op("grip")
    check("gripping another prop gives the first its parent back", done and first.parent == holder
          and second.parent == arm, f"{first.parent}, {second.parent} {why}")
    select(arm)
    op("grip_release")
    check("Release frees the second", second.parent is None and first.parent == holder)


def blink_left_out_of_raw_attributes():
    curves = temp(out) / "curves.json"
    curves.write_text(json.dumps({"times": [0.0, 0.1], "curves": {"CTRL_expressions_jawOpen": [0.0, 1.0]}}))
    row = {"JawOpen": 1.0}
    take = curves.with_name("take.csv")
    take.write_text("\n".join([",".join(("Timecode", "BlendShapeCount") + LL.COLUMNS)]
                              + [",".join([f"12:00:00:{i:02d}.000", "61"] + [str(row.get(c, 0.0)) for c in LL.COLUMNS])
                                 for i in range(4)]) + "\n", encoding="utf-8")
    for label, name, options in (("Import Live Link Face", "live_link_face_import", {"filepath": str(take)}),
                                 ("Import Animation", "import_animation", {"face_path": str(curves)})):
        arm = build(body=False)["head"]
        ctx.scene.frame_end = 240
        select(arm)
        done, why = op("eye_life_add", armature=arm.name)
        root = arm.pose.bones[rig.FACE_ROOT]
        for frame in range(1, 241):
            ctx.scene.frame_set(frame)
            if arm.get("mfb_life_blink", 0.0) > 0.9:
                break
        shut = root[rig.raw_attr_name("CTRL_expressions.eyeBlinkL")]
        check(f"Blink and Eye Life shuts the eyes at frame {frame}", done and shut > 0.5, why or shut)
        done, why = op(name, armature=arm.name, **options)
        left = root[rig.raw_attr_name("CTRL_expressions.eyeBlinkL")]
        check(f"{label} during a blink doesn't leave the eyes shut", done and arm[rig.PROP_DRIVE] == "RAW"
              and abs(left) < 1e-4, why or left)


run((controls_bake_over_hip_keys, bake_with_correctives_and_driven_bones, neck_on_separate_skeletons,
     import_at_lower_lod, import_at_another_rate, keys_under_controls, import_over_hand_rom, stress_test_keeps_keys,
     second_prop, blink_left_out_of_raw_attributes), only)

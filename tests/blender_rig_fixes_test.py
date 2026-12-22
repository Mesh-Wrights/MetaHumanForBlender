"""Headless test of the rig and animation tools together, on the archetype: one tool's result under another.

blender -b --factory-startup --python tests/blender_rig_fixes_test.py -- <ArchetypeDNA folder> <out_dir> [case ...]

Every tool that keys a character refuses an action that is the Hand Range of Motion's, shared or from another file;
Bake and Remove Controls over old hip keys; Bake Rig Animation with a clothing corrective and an ear a face expression
drives; the face's neck joints on separate skeletons; Import Animation at a lower Face Rig LOD, at another frame rate
with the Body Animation Controls on, on separate skeletons and over a pose left on the face board; the Pose Stress
Test on a joint with Euler keys and on a baked character; a second prop gripped by the hand that holds one; Hand
Range of Motion under an import; Blink left out of Raw Attributes.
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
from mfb.blender import anim_round_trip as ART, grip as GR, hand_detail as HD  # noqa: E402
from mfb.blender import body_controls as BC, export_ue, faceboard, rig  # noqa: E402
from mfb.core import livelink as LL, stress  # noqa: E402
from mfb.core.riglogic import RigLogic  # noqa: E402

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


def curves(obj):
    """{(data path, index): its keys} of an object's own action."""
    ad = obj.animation_data
    found = rig.slot_fcurves(ad.action, getattr(ad, "action_slot", None)) if ad is not None else None
    return {(fc.data_path, fc.array_index): [tuple(k.co) for k in fc.keyframe_points] for fc in found or ()}


def live_link_take(folder, **row) -> str:
    """A short Live Link Face recording with these values on every sample."""
    take = folder / "take.csv"
    take.write_text("\n".join([",".join(("Timecode", "BlendShapeCount") + LL.COLUMNS)]
                              + [",".join([f"12:00:00:{i:02d}.000", "61"] + [str(row.get(c, 0.0)) for c in LL.COLUMNS])
                                 for i in range(4)]) + "\n", encoding="utf-8")
    return str(take)


def face_curves(folder, **values) -> str:
    path = folder / "curves.json"
    path.write_text(json.dumps({"times": [0.0, 0.1], "curves": {f"CTRL_expressions_{n}": [0.0, v]
                                                                for n, v in values.items()}}))
    return str(path)


def refused_on_an_action_that_cant_be_keyed():
    arm = build()["body"]
    scene, folder = ctx.scene, temp(out)
    key_turn(arm, "upperarm_l", (0.0, 0.5, 0.0))
    key_turn(arm, "index_02_l", (0.0, 0.0, 0.3))
    own = arm.animation_data.action
    fbx = body_animation(arm)
    lips = folder / "lips.tsv"
    lips.write_text("0.00\tX\n0.10\tA\n0.20\tX\n")
    bpy.ops.object.armature_add()
    clip = ctx.object
    clip.pose.bones[0].keyframe_insert("location", frame=1)
    clip.pose.bones[0].keyframe_insert("location", frame=5)
    scene.mfb_retarget.target, scene.mfb_retarget.source = arm, clip
    at = arm.matrix_world @ arm.data.bones["middle_01_l"].tail_local + Vector((0.0, -0.02, -0.04))
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.03, location=at)
    ball = ctx.object
    scene.mfb_grip.key = True
    scene.mfb_expr.armature = arm
    scene.mfb_hand.pose = "B:Fist"
    select(arm)
    check("(the character gets Finger Controls)", op("fingers_add")[0])
    op("set_drive", armature=arm.name, mode="RAW")
    # an action of another file
    link = str(folder / "actions.blend")
    away = own.copy()
    away.name = "Away"
    bpy.data.libraries.write(link, {away})
    bpy.data.actions.remove(away)
    with bpy.data.libraries.load(link, link=True) as (_, into):
        into.actions = ["Away"]
    linked = into.actions[0]
    twin = bpy.data.objects.new("Twin", arm.data)
    scene.collection.objects.link(twin)
    tools = {"Import Animation": ("import_animation", dict(armature=arm.name, body_path=fbx)),
             "Import Animation, the face": ("import_animation", dict(armature=arm.name, face_path=face_curves(
                 folder, jawOpen=1.0))),
             "Retarget": ("retarget", {}),
             "Import Live Link Face": ("live_link_face_import", dict(armature=arm.name, filepath=live_link_take(
                 folder, JawOpen=1.0))),
             "Import Lip Sync": ("lip_sync_import", dict(armature=arm.name, filepath=str(lips))),
             "Key Face": ("key_face", {}),
             "Hand Poses' Apply and Key": ("hand_pose_apply", dict(key=True)),
             "Grip with Key": ("grip", {}),
             "Key Sliders": ("fingers_key", {}),
             "Range-of-Motion Animation": ("expr_rom", {}),
             "Finger Controls' Bake to Bones": ("fingers_bake", {})}

    def refuse(state, word, names=tools):
        action = arm.animation_data.action
        for label in names:
            name, options = tools[label]
            select(*((ball, arm) if name == "grip" else (arm,)))
            before = curves(arm)
            done, why = op(name, **options)
            check(f"{label} is refused on {state}, with the keys as they were", not done and word in why
                  and arm.animation_data.action == action and curves(arm) == before, why or "it ran")
    op("hand_rom")
    refuse("the Hand Range of Motion", "Remove in Hand Range of Motion")
    op("hand_rom_remove")
    twin.animation_data_create().action = own
    twin.animation_data.action_slot = arm.animation_data.action_slot
    refuse("an action another object plays", "also plays elsewhere")
    twin.animation_data_clear()
    arm.animation_data.action = linked
    arm.animation_data.action_slot = linked.slots[0]
    refuse("an action from another file", "linked file")
    arm.animation_data.action = own
    arm.animation_data.action_slot = own.slots[0]
    # with an action of its own, the ones that key the current frame work, also in the NLA's tweak mode
    for label in ("Key Face", "Hand Poses' Apply and Key", "Key Sliders"):
        name, options = tools[label]
        select(arm)
        check(f"{label} works on the character's own action", *op(name, **options))
    ad = arm.animation_data
    ad.nla_tracks.new().strips.new("Own", 1, own)
    ad.nla_tracks[0].strips[0].action_slot = own.slots[0]
    check("Key Face works on an action that is also a strip of the character's own", *op("key_face"))
    refuse("an action one of its own NLA strips plays too", "also plays elsewhere", ("Import Animation", "Retarget"))
    ad.nla_tracks.remove(ad.nla_tracks[0])
    # the controls hold the body's joints, not the fingers
    op("fingers_remove")
    op("body_controls_add", armature=arm.name)
    ctx.view_layer.update()
    refuse("the Body Animation Controls", "Bake and Remove Controls first", ("Retarget", "Import Live Link Face"))
    scene.mfb_hand_rom.wrist = False
    select(arm)
    op("hand_rom")
    tools["Bake and Remove Controls"] = ("body_controls_bake", dict(armature=arm.name))
    refuse("the Hand Range of Motion", "Remove in Hand Range of Motion", ("Bake and Remove Controls",))
    op("hand_rom_remove")
    twin.animation_data_create().action = own
    twin.animation_data.action_slot = arm.animation_data.action_slot
    refuse("an action another object plays", "also plays elsewhere", ("Bake and Remove Controls",))
    twin.animation_data_clear()
    select(arm)
    check("then Bake and Remove Controls works", *op("body_controls_bake", armature=arm.name))
    # Face Board: the board's own action counts
    op("set_drive", armature=arm.name, mode="BOARD")
    board = bpy.data.objects[arm[rig.PROP_BOARD_NAME]]
    select(arm)
    check("Key Face keys the board", *op("key_face"))
    twin.animation_data_create().action = board.animation_data.action
    twin.animation_data.action_slot = board.animation_data.action_slot
    before = curves(board)
    for label in ("Key Face", "Import Lip Sync"):
        name, options = tools[label]
        done, why = op(name, **options)
        check(f"{label} is refused on a board's action another object plays", not done and "also plays elsewhere" in why
              and curves(board) == before, why)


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
    check("with no keys left on the garment", not curves(sleeve.data.shape_keys) and not curves(sleeve))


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
    driven = {n for kind in ("body", "head") for rt in (rig.runtime(arm, kind),)
              for n in np.array(rt.dna.definition.joint_names)[RigLogic(rt.dna, 0).driven_joints()]
              if n in arm.pose.bones}
    modes = {n: arm.pose.bones[n].rotation_mode for n in driven}
    board = bpy.data.objects[arm[rig.PROP_BOARD_NAME]]
    board.pose.bones["CTRL_C_jaw"].location.y = board["mfb_board_unit"]
    rig.update_rig(arm, force=True)
    face = {n: np.array(arm.pose.bones[n].matrix_basis) for n in driven if n.startswith("FACIAL")}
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
    taken = [n for n in driven if any(p.startswith(arm.pose.bones[n].path_from_id()) for p in keyed)]
    check("Import Animation at Face Rig LOD 2 keys no joint the rigs drive at LOD 0", done and keyed and not taken,
          f"{len(taken)} of {len(driven)} keyed {why}")
    check("nor gives them another rotation mode", modes == {n: arm.pose.bones[n].rotation_mode for n in driven})
    off = max(np.abs(np.array(arm.pose.bones[n].matrix_basis) - m).max() for n, m in face.items())
    check("back at LOD 0 the face poses as before the import", off < 1e-5, f"{off:.1e} over {len(face)} joints")


def import_at_another_rate():
    arm = build()["body"]
    scene = ctx.scene
    scene.render.fps, scene.frame_end = 30, 31
    key_turn(arm, "upperarm_l", (0.0, 1.0, 0.0), frames=(1, 31))
    path = body_animation(arm)
    scene.frame_set(16)                         # half a second in
    half = shown(arm, "upperarm_l")
    arm.animation_data_clear()
    scene.render.fps = 24
    select(arm)
    bpy.ops.object.mode_set(mode="POSE")
    done, why = op("import_animation", armature=arm.name, body_path=path)
    check("Import Animation keeps the scene's frame rate", done and scene.render.fps == 24, f"{scene.render.fps} {why}")
    check("and Pose Mode", ctx.object == arm and arm.mode == "POSE", arm.mode)
    scene.frame_set(13)
    off = np.abs(shown(arm, "upperarm_l") - half).max()
    check("half a second in, the pose is the file's", off < 1e-4, f"{off:.1e}")
    curve = next(fc for fc in rig.slot_fcurves(arm.animation_data.action, arm.animation_data.action_slot)
                 if fc.data_path.startswith('pose.bones["upperarm_l"].rotation'))
    first, last = curve.range()
    check("one second at 30 fps lasts one second at 24", abs((last - first) - 24) < 1e-3, f"{last - first} frames")
    scene.render.fps = 30
    select(arm)                                 # in Object Mode
    bpy.ops.object.armature_add()
    other = ctx.object
    other.pose.bones[0].keyframe_insert("location", frame=1)
    select(other)
    wrong = str(temp(out) / "other.fbx")
    bpy.ops.export_scene.fbx(filepath=wrong, use_selection=True)
    scene.render.fps = 24
    other.animation_data_clear()
    still = str(temp(out) / "still.fbx")
    bpy.ops.export_scene.fbx(filepath=still, use_selection=True, bake_anim=False)
    select(arm)
    bpy.ops.object.mode_set(mode="POSE")
    for label, file in (("another skeleton", wrong), ("no animation", still)):
        done, why = op("import_animation", armature=arm.name, body_path=file)
        check(f"an FBX with {label} is refused, and leaves the frame rate, mode, selection and active object",
              not done and scene.render.fps == 24 and ctx.selected_objects == [arm] and ctx.object == arm
              and arm.mode == "POSE", f"{scene.render.fps}, {[o.name for o in ctx.selected_objects]}, {arm.mode} {why}")


def import_on_separate_skeletons():
    arms = build(combine_skeletons=False)
    head, body = arms["head"], arms["body"]
    key_turn(body, "upperarm_l", (0.0, 1.0, 0.0))
    key_turn(body, "head", (0.4, 0.0, 0.0))
    fbx = body_animation(body)
    ctx.scene.frame_set(10)
    was = {n: shown(body, n) for n in ("hand_l", "head")}
    body.animation_data_clear()
    curve = face_curves(temp(out), jawOpen=1.0)
    for label, arm in (("head's", head), ("body's", body)):
        for a in (head, body):
            a.animation_data_clear()
            for pb in a.pose.bones:
                pb.matrix_basis.identity()
        select(arm)
        done, why = op("import_animation", armature=arm.name, body_path=fbx, face_path=curve)
        ctx.scene.frame_set(10)
        off = max(np.abs(shown(body, n) - m).max() for n, m in was.items())
        follow = np.abs(shown(head, "head") - shown(body, "head")).max()
        check(f"with the {label} rig picked, the body's animation goes on the body, and the head follows",
              done and off < 1e-4 and follow < 1e-4, f"{off:.1e}, {follow:.1e} {why}")
        on_head = {path for path, _ in curves(head)}
        check("and only the face's on the head", len(on_head) == 1 and "jawOpen" in next(iter(on_head))
              and head[rig.PROP_DRIVE] == "RAW" and not any("jawOpen" in p for p, _ in curves(body)), len(on_head))


def board_pose_left_out_of_a_take():
    """A pose of the board the file says nothing about doesn't stay under the take; the user's own keys do."""
    folder = temp(out)
    smile, brow, look = (rig.raw_attr_name(f"CTRL_expressions.{n}") for n in ("mouthCornerPullL", "browDownL",
                                                                              "eyeLookLeftL"))
    for label, name, options in (
            ("Import Live Link Face", "live_link_face_import", {"filepath": live_link_take(folder, JawOpen=1.0),
                                                                "eyes": False}),
            ("Import Animation", "import_animation", {"face_path": face_curves(folder, jawOpen=1.0)})):
        arm = build(body=False)["head"]
        root = arm.pose.bones[rig.FACE_ROOT]
        op("set_drive", armature=arm.name, mode="RAW")
        for frame, value in ((1, 0.2), (4, 0.6)):
            root[brow] = value
            root.keyframe_insert(f'["{brow}"]', frame=frame)
        op("set_drive", armature=arm.name, mode="BOARD")
        board = bpy.data.objects[arm[rig.PROP_BOARD_NAME]]
        dna = rig.runtime(arm, "head").dna
        gui = np.zeros(len(dna.definition.gui_control_names), np.float32)
        for control in ("CTRL_L_mouth_cornerPull.ty", "CTRL_L_eye.tx", "CTRL_L_nose.ty"):
            gui[dna.definition.gui_control_names.index(control)] = 1.0
        faceboard.write_gui(board, gui)
        rig.update_rig(arm, force=True)
        check("(the board smiles and looks aside)", root[smile] > 0.5 and max(root[look], root[look.replace(
            "Left", "Right", 1)]) > 0.5)
        select(arm)
        done, why = op(name, armature=arm.name, **options)
        keyed = {path.split('"')[3] for path, _ in curves(arm) if path.startswith(root.path_from_id())}
        attrs = [a for a in rig.runtime(arm, "head").raw_attrs if "_q" not in a and a not in keyed]
        left, brows = {}, []
        for frame in (1, 2, 4):
            ctx.scene.frame_set(frame)
            left.update({a: root[a] for a in attrs if abs(root[a]) > 1e-6})
            brows.append(root[brow])
        check(f"{label}: every control without a key is neutral, the eyes ahead", done and arm[rig.PROP_DRIVE] == "RAW"
              and len(attrs) > 100 and not left and look not in keyed, f"{len(attrs)} without, left: {left} {why}")
        if name == "import_animation":          # (Live Link Face keys the brows itself)
            check("a control the user keyed still plays", abs(brows[0] - 0.2) < 1e-5 and abs(brows[2] - 0.6) < 1e-5,
                  brows)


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
    row = st.results.add()
    row.name, row.part, row.kind = "lowerarm_l", "body", stress.JOINT_POSE
    row.raw = json.dumps([[f"lowerarm_l.{q}", v] for q, v in zip(("qx", "qy", "qz", "qw"), (0.0, 0.0, 0.7071, 0.7071))])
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
    folder = temp(out)
    for label, name, options in (
            ("Import Live Link Face", "live_link_face_import", {"filepath": live_link_take(folder, JawOpen=1.0)}),
            ("Import Animation", "import_animation", {"face_path": face_curves(folder, jawOpen=1.0)})):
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


def import_over_object_movement():
    arm = build(head=False)["body"]
    for frame, x in ((1, 0.0), (10, 2.0)):
        arm.location.x = x
        arm.keyframe_insert("location", frame=frame)
    path = body_animation(arm)
    said = []
    for label, moving in (("the armature still moves in Object Mode", True), ("its own keys are cleared", False)):
        if not moving:
            arm.animation_data_clear()
            arm.location.x = 0.0
        ctx.scene.frame_set(1)
        select(arm)
        done = ART.import_body(ctx, arm, path, 1)
        x = []
        for frame in (1, 10):
            ctx.scene.frame_set(frame)
            x.append((arm.matrix_world @ arm.pose.bones["pelvis"].matrix).translation.x)
        said.append((done["twice"], x[1] - x[0]))
        check(f"Import Animation when {label}: {'warns that both add up' if moving else 'no warning, 2 m as exported'}",
              done["twice"] == moving and abs(said[-1][1] - (4.0 if moving else 2.0)) < 0.01, said[-1])


def grip_passes_over_sculpt_copies():
    arm = build(head=False)["body"]
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.03)
    prop = ctx.object
    bpy.ops.mesh.primitive_cube_add(size=0.1)
    copy = ctx.object
    copy[HD.PROP_SCULPT] = "{}"
    select(copy, arm, prop)
    try:
        picked = GR.pick(ctx)[1]
    except GR.Refused as exc:
        picked = exc
    check("Grip a Prop takes the prop, not a tool's sculpt copy that is selected too", picked == prop, picked)


run((refused_on_an_action_that_cant_be_keyed, controls_bake_over_hip_keys, bake_with_correctives_and_driven_bones,
     neck_on_separate_skeletons, import_at_lower_lod, import_at_another_rate, import_on_separate_skeletons,
     board_pose_left_out_of_a_take, keys_under_controls, import_over_hand_rom, stress_test_keeps_keys, second_prop,
     blink_left_out_of_raw_attributes, import_over_object_movement, grip_passes_over_sculpt_copies), only)

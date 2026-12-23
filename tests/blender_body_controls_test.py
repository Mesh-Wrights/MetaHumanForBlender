"""Headless test of Body Animation Controls on real rigs (needs Epic's ArchetypeDNA):
blender -b --factory-startup --python-exit-code 1 --python tests/blender_body_controls_test.py -- <ArchetypeDNA folder> <out>

On a character assembled from the archetype (head and body, one skeleton):
1. Add Animation Controls: the 26 segment joints follow the controls and no other joint does; the skeleton, its
   bones' names and the DNA stay; at rest nothing moves; a second Add, or one with nothing selected, is refused and
   changes nothing.
2. IK: a foot and a hand go where their controls are, the knee bends forwards, the limb keeps its length; moving the
   body down bends the other knee with its foot planted. The chest bends the spine a fifth at each joint. The body
   rig (RigLogic) reads the pose the controls give.
3. IK/FK switch: the pose doesn't jump either way; in FK the foot follows the hips, in IK it doesn't.
4. Export to Unreal: the controls armature is no character, its shapes aren't exported, the FBX has the character's
   bones only.
5. Bake and Remove Controls: animated controls, baked, play from keys as they did live: the segment joints and what
   the body rig writes (twist and corrective joints) on a frame between keys, within 1e-4. The controls, their shapes
   and their collection are gone.
6. Remove Controls (no keys), undo of Add, a character with separate skeletons (picked by its head armature), and one
   assembled in centimetres.
"""
import math
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import body_controls as BC, export_ue, pose_ui, rig, unreal_check  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402
from mfb.core import body_controls as C  # noqa: E402
from mfb.core import dna_edit as E  # noqa: E402

folder, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
TOL = 1e-4
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + str(detail) if detail != '' else ''}")


def run(op, **kw):
    """An operator's result; a refusal (an error it reports) is CANCELLED."""
    try:
        return op(**kw)
    except RuntimeError as exc:
        print(f"  refused: {exc}")
        return {"CANCELLED"}


def update():
    bpy.context.view_layer.update()


def head(arm, name) -> Vector:
    return arm.matrix_world @ arm.pose.bones[name].head


def turned(arm, name) -> float:
    """Degrees between a joint's pose and rest orientation, in the armature's space."""
    pb = arm.pose.bones[name]
    q = (pb.bone.matrix_local.to_quaternion().inverted() @ pb.matrix.to_quaternion())
    return math.degrees(q.angle) if q.angle <= math.pi else 360.0 - math.degrees(q.angle)


def move(pb, offset):
    m = pb.matrix.copy()
    m.translation += Vector(offset)
    pb.matrix = m


def turn(pb, degrees, axis="X"):
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = Matrix.Rotation(math.radians(degrees), 4, axis).to_quaternion()


def written(arm):
    """What the body rig writes now: its driven bones' location, rotation and scale."""
    rt = rig.cached_runtime(arm, "body")
    pbs = arm.pose.bones
    return np.array([rig.pose_transforms(pbs[i]) for i in sorted(rig.driven_bones(rt))], np.float64)


def segments(arm):
    return np.array([np.array(arm.pose.bones[j].matrix) for j in C.JOINTS])


def objects():
    return {o.name for o in bpy.data.objects}, {m.name for m in bpy.data.meshes}, {c.name for c in bpy.data.collections}


try:
    reset_scene()
    mfb.register()
    scan = scan_folder(folder)
    res = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="C", materials=False))
    arm = res["armatures"]["body"]
    scene = bpy.context.scene
    names_before = [b.name for b in arm.data.bones]
    dna_before = (arm.get(rig.PROP_BODY_DNA), arm.get("mfb_head_dna"))
    update()
    rig.update_rig(arm, force=True)
    rest_written = written(arm)

    # ------------------------------------------------------------------ 1. add
    for o in bpy.context.selected_objects:
        o.select_set(False)
    bpy.context.view_layer.objects.active = None
    before = objects()
    r = run(bpy.ops.mfb.body_controls_add)
    check("Add with nothing selected is refused and changes nothing", r == {"CANCELLED"} and objects() == before, r)
    bpy.context.view_layer.objects.active = res["meshes"][0]
    r = run(bpy.ops.mfb.body_controls_add)
    ctrl = BC.controls_of(arm)
    check("Add from a mesh of the character builds <name>_controls, parented to the character",
          r == {"FINISHED"} and ctrl is not None and ctrl.name == f"{arm.name}_controls" and ctrl.parent == arm, r)
    followed = {pb.name for pb in BC.followers(arm)}
    check("the 26 segment joints follow the controls, and no other joint (no twist, corrective or finger joint)",
          followed == set(C.JOINTS) and len(followed) == 26, sorted(followed ^ set(C.JOINTS))[:5])
    check("the skeleton, its bones' names and the DNA files stay as they were",
          [b.name for b in arm.data.bones] == names_before
          and (arm.get(rig.PROP_BODY_DNA), arm.get("mfb_head_dna")) == dna_before)
    check("the controls are posed in Pose Mode right away", bpy.context.object == ctrl and ctrl.mode == "POSE",
          bpy.context.object.mode if bpy.context.object else None)
    update()
    rig.update_rig(arm, force=True)
    gap = max(np.abs(np.array(pb.matrix) - np.array(pb.bone.matrix_local)).max() for pb in arm.pose.bones)
    check("at rest nothing moves: every bone of the character is at its rest", gap < TOL, f"{gap:.2e}")
    check("... and the body rig writes what it wrote at rest", np.abs(written(arm) - rest_written).max() < TOL,
          f"{np.abs(written(arm) - rest_written).max():.2e}")
    before = objects()
    r = run(bpy.ops.mfb.body_controls_add, armature=arm.name)
    check("a second Add is refused and changes nothing", r == {"CANCELLED"} and objects() == before
          and BC.controls_of(arm) == ctrl, r)
    check("the controls armature is no character: Export to Unreal, Bind and the checks don't take it",
          not export_ue.is_character_rig(ctrl) and export_ue.first_rig(scene) == arm
          and unreal_check.character_groups(scene) == [[arm]])
    meshes, _ = export_ue.export_meshes(arm, scene)
    check("the controls' shapes aren't among the meshes exported with the character",
          meshes and not any(m.name.startswith("WGT_") for m in meshes), [m.name for m in meshes][:4])

    # ------------------------------------------------------------------ 2. IK and the body controls
    pbs = ctrl.pose.bones
    size = (arm.data.bones["head"].head_local - arm.data.bones["root"].head_local).length
    rest_foot_r = head(arm, "foot_r")
    rest_calf_l = head(arm, "calf_l")
    thigh_calf = (arm.data.bones["calf_l"].head_local - arm.data.bones["thigh_l"].head_local).length
    move(pbs["CTRL_foot_ik_l"], (0.0, -0.1 * size, 0.2 * size))
    update()
    target = arm.matrix_world @ pbs["CTRL_foot_ik_l"].head
    check("IK: the left foot goes where its control is", (head(arm, "foot_l") - target).length < TOL,
          f"{(head(arm, 'foot_l') - target).length:.2e}")
    check("... the knee bends forwards", (head(arm, "calf_l") - rest_calf_l).y < -0.02 * size,
          f"{(head(arm, 'calf_l') - rest_calf_l).y:.3f}")
    check("... and the thigh keeps its length",
          abs((head(arm, "calf_l") - head(arm, "thigh_l")).length - thigh_calf) < TOL)
    calf_foot = (arm.data.bones["foot_l"].head_local - arm.data.bones["calf_l"].head_local).length
    move(pbs["CTRL_foot_ik_l"], (0.0, 0.0, -size))
    update()
    check("a foot control out of reach leaves the foot on the ankle",
          abs((head(arm, "foot_l") - head(arm, "calf_l")).length - calf_foot) < TOL)
    move(pbs["CTRL_foot_ik_l"], (0.0, 0.0, size))
    update()
    rt = rig.runtime(arm, "body")
    quats = rig.read_quats(arm, rt)
    calf = [i for i, b in enumerate(rt.quat_bones) if b >= 0 and arm.pose.bones[b].name == "calf_l"][0]
    check("the body rig reads the knee's bend the IK gives (not the joint's channels, which stay at rest)",
          abs(quats[calf][3]) < math.cos(math.radians(10) / 2)
          and arm.pose.bones["calf_l"].matrix_basis == Matrix(), f"w {quats[calf][3]:.3f}")
    check("... and its correctives move", np.abs(written(arm) - rest_written).max() > 1e-3)
    si = next(i for i in range(len(rt.dna.rbf.solvers)) if "calf_l" in E.solver_drivers(rt.dna, i))
    q = pose_ui.driver_target_now(arm, rt.dna, si)
    check("the Pose Editor's Create Pose reads the knee as the controls bend it", abs(q[3]) < 0.99, f"w {q[3]:.3f}")
    bpy.ops.object.mode_set(mode="OBJECT")
    scene.mfb_body.armature = arm
    try:
        bpy.ops.mfb.body_apply()
        refused = ""
    except RuntimeError as exc:
        refused = str(exc)
    check("Apply Body (Match Joints) is refused while the joints follow the controls",
          "Body Animation Controls" in refused and BC.controls_of(arm) == ctrl, refused)
    scene.mfb_body.armature = None
    move(pbs["CTRL_body"], (0.0, 0.0, -0.08 * size))
    update()
    check("moving the body down keeps the right foot planted (IK)", (head(arm, "foot_r") - rest_foot_r).length < TOL,
          f"{(head(arm, 'foot_r') - rest_foot_r).length:.2e}")
    check("... and bends its knee", turned(arm, "calf_r") > 5.0, f"{turned(arm, 'calf_r'):.1f} degrees")
    shoulder = head(arm, "upperarm_l")
    reach = sum((arm.data.bones[b].head_local - arm.data.bones[a].head_local).length
                for a, b in (("upperarm_l", "lowerarm_l"), ("lowerarm_l", "hand_l")))
    move(pbs["CTRL_hand_ik_l"], shoulder + Vector((0.1, -0.8, -0.3)).normalized() * 0.8 * reach - head(arm, "hand_l"))
    update()
    target = arm.matrix_world @ pbs["CTRL_hand_ik_l"].head
    check("IK: the left hand goes where its control is", (head(arm, "hand_l") - target).length < TOL,
          f"{(head(arm, 'hand_l') - target).length:.2e}")
    pbs["CTRL_body"].location = (0.0, 0.0, 0.0)
    turn(pbs["CTRL_chest"], 30.0)
    update()
    check("the chest bends the spine: spine_05 turns by the chest's 30 degrees, spine_01 by a fifth",
          abs(turned(arm, "spine_05") - 30.0) < 0.5 and abs(turned(arm, "spine_01") - 6.0) < 0.5,
          f"{turned(arm, 'spine_05'):.2f}, {turned(arm, 'spine_01'):.2f}")
    pbs["CTRL_chest"].rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
    update()

    # ------------------------------------------------------------------ 3. IK/FK switch
    move(pbs["CTRL_body"], (0.0, 0.0, -0.05 * size))        # the legs in reach of their feet, which stay
    update()
    foot, knee = head(arm, "foot_l"), head(arm, "calf_l")
    r = run(bpy.ops.mfb.body_controls_switch, armature=arm.name, limb="leg_l")
    update()
    check("Switch to FK: the left leg doesn't jump", r == {"FINISHED"} and ctrl["ik_leg_l"] == 0.0
          and (head(arm, "foot_l") - foot).length < TOL and (head(arm, "calf_l") - knee).length < TOL,
          f"{(head(arm, 'foot_l') - foot).length:.2e}, {(head(arm, 'calf_l') - knee).length:.2e}")
    foot_r = head(arm, "foot_r")
    turn(pbs["CTRL_hips"], 10.0, "Y")
    update()
    check("in FK the foot follows the hips, in IK the other stays",
          (head(arm, "foot_l") - foot).length > 0.01 * size and (head(arm, "foot_r") - foot_r).length < TOL)
    pbs["CTRL_hips"].rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
    turn(pbs["CTRL_thigh_fk_l"], 15.0, "Z")
    update()
    foot, knee = head(arm, "foot_l"), head(arm, "calf_l")
    r = run(bpy.ops.mfb.body_controls_switch, armature=arm.name, limb="leg_l")
    update()
    check("Switch back to IK: the leg doesn't jump", r == {"FINISHED"} and ctrl["ik_leg_l"] == 1.0
          and (head(arm, "foot_l") - foot).length < 1e-3 * size and (head(arm, "calf_l") - knee).length < 1e-3 * size,
          f"{(head(arm, 'foot_l') - foot).length:.2e}, {(head(arm, 'calf_l') - knee).length:.2e}")

    # ------------------------------------------------------------------ 4. export: the character's bones only
    path = out / "controls.fbx"
    body_mesh = next(o for o in res["meshes"] if o.get("mfb_role") == "body")
    export_ue.export_character_fbx(path, arm, [body_mesh])
    had = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=str(path))
    got = [o for o in bpy.data.objects if o not in had and o.type == "ARMATURE"]
    bones = {b.name for b in got[0].data.bones} if got else set()
    check("the FBX has the character's bones and none of the controls", got and bones and bones <= set(names_before)
          and not any(n.startswith(("CTRL_", "MCH_")) for n in bones), f"{len(bones)} bones")
    for o in [o for o in bpy.data.objects if o not in had]:
        bpy.data.objects.remove(o)
    check("the export leaves the controls as they were", BC.controls_of(arm) == ctrl
          and {pb.name for pb in BC.followers(arm)} == set(C.JOINTS))

    # ------------------------------------------------------------------ 5. bake and remove
    for pb in pbs:
        pb.location, pb.rotation_quaternion = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
    ctrl["ik_leg_l"] = 1.0
    scene.frame_start, scene.frame_end = 1, 9
    for frame, foot_up, hand_fwd, chest in ((1, 0.0, 0.0, 0.0), (9, 0.25, 0.3, 20.0)):
        scene.frame_set(frame)
        pbs["CTRL_foot_ik_l"].location = (0.0, 0.0, 0.0)
        move(pbs["CTRL_foot_ik_l"], (0.0, -0.1 * size * foot_up * 4, foot_up * size))
        pbs["CTRL_hand_ik_r"].location = (0.0, 0.0, 0.0)
        move(pbs["CTRL_hand_ik_r"], (0.0, -hand_fwd * size, hand_fwd * 0.5 * size))
        turn(pbs["CTRL_chest"], chest)
        for name in ("CTRL_foot_ik_l", "CTRL_hand_ik_r"):
            pbs[name].keyframe_insert("location", frame=frame)
        pbs["CTRL_chest"].keyframe_insert("rotation_quaternion", frame=frame)
    scene.frame_set(5)
    live_joints, live_rig = segments(arm), written(arm)
    check("on frame 5 the animated controls bend the body and its correctives",
          np.abs(live_rig - rest_written).max() > 1e-3 and turned(arm, "calf_l") > 5.0)
    r = run(bpy.ops.mfb.bake_rig, armature=arm.name)
    scene.frame_set(4)
    scene.frame_set(5)
    gap_rig = np.abs(written(arm) - live_rig).max()
    check("Bake Rig Animation with the controls on keys the correctives they give", r == {"FINISHED"}
          and rig.baked(arm) and gap_rig < TOL, f"{gap_rig:.2e}")
    r = run(bpy.ops.mfb.unbake_rig, armature=arm.name)
    check("... and Un-bake runs the rig from the controls again", r == {"FINISHED"} and not rig.baked(arm)
          and np.abs(written(arm) - live_rig).max() < TOL)
    shapes, widgets = ctrl.get(BC.PROP_SHAPES).name, f"WGT_{ctrl.name}_"
    r = run(bpy.ops.mfb.body_controls_bake, armature=arm.name)
    check("Bake and Remove Controls finishes, and the controls, their shapes and their collection are gone",
          r == {"FINISHED"} and BC.controls_of(arm) is None and not BC.followers(arm)
          and f"{arm.name}_controls" not in bpy.data.objects and shapes not in bpy.data.collections
          and not any(o.name.startswith(widgets) for o in bpy.data.objects)
          and not any(m.name.startswith(widgets) for m in bpy.data.meshes), r)
    check("the frame is the one the bake started on", scene.frame_current == 5, scene.frame_current)
    fcurves = rig.slot_fcurves(arm.animation_data.action, getattr(arm.animation_data, "action_slot", None))
    paths = {fc.data_path for fc in fcurves}
    check("the joints are keyed in the character's own action, the twist and corrective joints aren't",
          {'pose.bones["calf_l"].rotation_', 'pose.bones["root"].rotation_'} <= {p[:p.index("rotation_") + 9]
                                                                              for p in paths if "rotation_" in p}
          and not any("twist" in p or "corrective" in p for p in paths),
          sorted(p for p in paths if not p.endswith(("rotation_euler", "rotation_quaternion"))))
    scene.frame_set(4)
    scene.frame_set(5)
    gap_joints = np.abs(segments(arm) - live_joints).max()
    gap_rig = np.abs(written(arm) - live_rig).max()
    check("played from the keys, frame 5 is as it was with the controls: the joints and what the body rig writes",
          gap_joints < TOL and gap_rig < TOL, f"joints {gap_joints:.2e}, rig {gap_rig:.2e}")

    # ------------------------------------------------------------------ 6. remove, undo, separate skeletons, cm
    bpy.context.view_layer.objects.active = arm
    r = run(bpy.ops.mfb.body_controls_add, armature=arm.name)
    ctrl = BC.controls_of(arm)
    move(ctrl.pose.bones["CTRL_foot_ik_r"], (0.0, 0.0, 0.2 * size))
    update()
    moved = head(arm, "foot_r")
    r = run(bpy.ops.mfb.body_controls_remove, armature=arm.name)
    update()
    check("Remove Controls removes them without keys: the joints play their own keys again",
          r == {"FINISHED"} and BC.controls_of(arm) is None and not BC.followers(arm)
          and (head(arm, "foot_r") - moved).length > 0.1 * size
          and np.abs(segments(arm) - live_joints).max() < TOL, r)
    r = run(bpy.ops.mfb.body_controls_remove, armature=arm.name)
    check("Remove on a character without controls is refused", r == {"CANCELLED"}, r)

    name = arm.name
    bpy.ops.ed.undo_push(message="before Add")
    run(bpy.ops.mfb.body_controls_add, armature=name)
    bpy.ops.ed.undo_push(message="Add Animation Controls")
    bpy.ops.ed.undo()
    arm = bpy.data.objects[name]
    check("undo takes Add Animation Controls back", BC.controls_of(arm) is None and not BC.followers(arm)
          and f"{name}_controls" not in bpy.data.objects)

    mfb.unregister()
    reset_scene()
    mfb.register()
    res = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="S", materials=False,
                                   combine_skeletons=False))
    body, face = res["armatures"]["body"], res["armatures"]["head"]
    r = run(bpy.ops.mfb.body_controls_add, armature=face.name)
    check("separate skeletons: Add on the head armature gives the body armature its controls",
          r == {"FINISHED"} and BC.controls_of(body) is not None and not BC.followers(face), r)
    move(BC.controls_of(body).pose.bones["CTRL_hand_ik_l"], (0.0, -0.2, 0.2))
    update()
    check("... and the head follows the body as before", (head(face, "head") - head(body, "head")).length < TOL)

    mfb.unregister()
    reset_scene()
    mfb.register()
    res = assemble(AssembleOptions(body_dna=scan.body, name="CM", materials=False, metres=False))
    arm = res["armatures"]["body"]
    r = run(bpy.ops.mfb.body_controls_add, armature=arm.name)
    ctrl = BC.controls_of(arm)
    size = (arm.data.bones["head"].head_local - arm.data.bones["root"].head_local).length
    move(ctrl.pose.bones["CTRL_foot_ik_l"], (0.0, -0.1 * size, 0.2 * size))
    update()
    target = arm.matrix_world @ ctrl.pose.bones["CTRL_foot_ik_l"].head
    check("in centimetres, the controls fit the body and the foot follows its control",
          r == {"FINISHED"} and size > 100.0 and (head(arm, "foot_l") - target).length < TOL * 100,
          f"height {size:.0f}, {(head(arm, 'foot_l') - target).length:.2e}")

    # ------------------------------------------------------------------ 7. a location and a scale of the joints' own
    for label in ("keyed", "set by hand"):
        mfb.unregister()
        reset_scene()
        mfb.register()
        arm = assemble(AssembleOptions(body_dna=scan.body, name="Own", materials=False,
                                       blend_shapes=False))["armatures"]["body"]
        scene = bpy.context.scene
        scene.frame_start, scene.frame_end = 1, 24
        pelvis, spine = arm.pose.bones["pelvis"], arm.pose.bones["spine_03"]
        for frame, x, s in ((1, 0.0, 1.0), (12, 0.1, 1.2), (24, 0.04, 1.1)) if label == "keyed" else ((1, 0.1, 1.2),):
            pelvis.location, spine.scale = (x, 0.0, 0.0), (s, s, s)
            if label == "keyed":
                pelvis.keyframe_insert("location", frame=frame)
                spine.keyframe_insert("scale", frame=frame)
        run(bpy.ops.mfb.body_controls_add, armature=arm.name)
        shown = {}
        for frame in (1, 12, 24):
            scene.frame_set(frame)
            shown[frame] = segments(arm)
        r = run(bpy.ops.mfb.body_controls_bake, armature=arm.name)
        gaps = {}
        for frame, was in shown.items():
            scene.frame_set(frame)
            gaps[frame] = np.abs(segments(arm) - was).max()
        check(f"a location and a scale {label} before the controls don't come back after the bake",
              r == {"FINISHED"} and max(gaps.values()) < TOL, {f: f"{g:.2e}" for f, g in gaps.items()})
        fcurves = rig.slot_fcurves(arm.animation_data.action, getattr(arm.animation_data, "action_slot", None))
        paths = {fc.data_path for fc in fcurves if fc.data_path.endswith((".location", ".scale"))}
        check("... and only those two get location and scale curves",
              paths == {'pose.bones["pelvis"].location', 'pose.bones["spine_03"].scale'}, sorted(paths))
except Exception:
    traceback.print_exc()
    results.append(False)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if results and all(results) else 1)

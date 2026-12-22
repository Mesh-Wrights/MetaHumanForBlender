"""Headless test of the Animation Round Trip (blender/anim_round_trip.py and Export to Unreal's Body Animation).

blender -b --factory-startup --python tests/blender_anim_round_trip_test.py -- <ArchetypeDNA folder> <out folder>

The archetype head and body are animated in Blender: face keys on raw attributes, body keys on a few joints. Export
to Unreal writes the face curves and the body animation FBX; the character's animation is then removed, and Import
Animation brings both back. Checks: the face curves bake to the same values; every joint, keyed or driven by the
rigs, is where it was on each frame checked; the rigs' joints aren't keyed; the import leaves nothing behind; a
face curves file at another frame rate lands on the scene's frames; refusals change nothing.
"""
import json
import math
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _testutil import reset_scene  # noqa: E402
import mfb  # noqa: E402
from mfb.blender import anim_round_trip as RT, export_ue, rig  # noqa: E402
from mfb.blender.assemble import AssembleOptions, assemble, scan_folder  # noqa: E402

folder, out = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
results = []


def check(label, cond, detail=""):
    results.append(bool(cond))
    text = str(detail)
    print(f"[{'PASS' if cond else 'FAIL'}] {label}{' - ' + text if text else ''}")


def run(op, **kw):
    try:
        return op(**kw)
    except RuntimeError as exc:
        return str(exc)


reset_scene()
mfb.register()
ctx = bpy.context
scene = ctx.scene
scan = scan_folder(folder)
res = assemble(AssembleOptions(head_dna=scan.head, body_dna=scan.body, name="R", blend_shapes=False,
                               materials=False))
arm = res["armatures"]["body"]
check("one rig holds the head and the body", arm.get("mfb_head_dna") and arm.get(rig.PROP_BODY_DNA))
scene.frame_start, scene.frame_end = 1, 24
root = arm.pose.bones[rig.FACE_ROOT]
JAW, SMILE = rig.raw_attr_name("CTRL_expressions.jawOpen"), rig.raw_attr_name("CTRL_expressions.mouthCornerPullL")
arm[rig.PROP_DRIVE] = "RAW"
for f, jaw, smile in ((1, 0.0, 0.0), (8, 1.0, 0.2), (16, 0.3, 0.9), (24, 0.0, 0.0)):
    root[JAW], root[SMILE] = jaw, smile
    root.keyframe_insert(f'["{JAW}"]', frame=f)
    root.keyframe_insert(f'["{SMILE}"]', frame=f)
BONES = {"pelvis": (Euler((0.1, 0.0, 0.2)), Vector((0.0, 0.0, 0.03))), "upperarm_l": (Euler((0.0, 0.9, 0.4)), None),
         "lowerarm_l": (Euler((0.0, 0.0, 1.2)), None), "spine_03": (Euler((0.3, 0.0, 0.0)), None),
         "thigh_r": (Euler((-0.8, 0.1, 0.0)), None), "head": (Euler((0.0, 0.3, 0.2)), None)}
for name, (turn, move) in BONES.items():
    pb = arm.pose.bones[name]
    pb.rotation_mode = "QUATERNION"
    for f, t in ((1, 0.0), (12, 1.0), (24, 0.4)):
        pb.rotation_quaternion = Euler([a * t for a in turn]).to_quaternion()
        pb.keyframe_insert("rotation_quaternion", frame=f)
        if move is not None:
            pb.location = move * t
            pb.keyframe_insert("location", frame=f)
CHECK = (1, 7, 12, 19, 24)


def joints():
    """World matrices of every bone on the frames checked, the rigs run."""
    got = {}
    for f in CHECK:
        scene.frame_set(f)
        rig.update_rig(arm, force=True)
        ctx.view_layer.update()
        got[f] = {pb.name: np.array(arm.matrix_world @ pb.matrix) for pb in arm.pose.bones}
    return got


try:
    before = joints()
    driven = RT._driven(arm)
    twist = next(n for n in driven if "twist" in n.lower() and n in arm.pose.bones)
    moved = np.abs(before[12][twist] - before[1][twist]).max()
    check(f"the rigs move driven joints ({twist}) as the keyed ones move", moved > 1e-4, f"{moved:.5f}")
    done = export_ue.export_unreal(ctx, arm, str(out), character=False, dna=False, animation=True,
                                   body_animation=True)
    check("Export to Unreal writes the face curves and the body animation",
          {"R_face_curves.json", "R_body_anim.fbx"} <= set(done.written), done.written)
    baked = export_ue.bake_face_curves(arm, 1, 24)

    # --- refusals change nothing
    arm.animation_data_clear()
    for pb in arm.pose.bones:
        pb.matrix_basis.identity()
    root[JAW] = root[SMILE] = 0.0
    arm[rig.PROP_DRIVE] = "BOARD"
    bad = out / "bad.json"
    bad.write_text(json.dumps({"times": [0, 1], "curves": {"CTRL_expressions_jawOpen": [0]}}))
    r = run(bpy.ops.mfb.import_animation, armature=arm.name, face_path=str(bad), body_path=str(out / "R_body_anim.fbx"))
    check("a face curves file that can't be used is refused before the body is keyed",
          "one number per time" in str(r) and arm.animation_data is None, r)
    other = out / "other.json"
    other.write_text(json.dumps({"times": [0, 1], "curves": {"something_else": [0, 1]}}))
    r = run(bpy.ops.mfb.import_animation, armature=arm.name, face_path=str(other))
    check("a file with no curve of this face is refused", "no curve of" in str(r), r)
    r = run(bpy.ops.mfb.import_animation, armature=arm.name, body_path=str(out / "missing.fbx"))
    check("a missing file is refused", "doesn't exist" in str(r), r)

    # --- import both back
    counts = {k: len(getattr(bpy.data, k)) for k in ("objects", "armatures", "meshes", "collections")}
    r = run(bpy.ops.mfb.import_animation, armature=arm.name, face_path=str(out / "R_face_curves.json"),
            body_path=str(out / "R_body_anim.fbx"), start=1)
    check("Import Animation finishes", r == {"FINISHED"}, r)
    check("the import leaves no object, armature, mesh or collection behind",
          {k: len(getattr(bpy.data, k)) for k in counts} == counts)
    check("the face rig is switched to Raw Attributes", arm.get(rig.PROP_DRIVE) == "RAW")
    again = export_ue.bake_face_curves(arm, 1, 24)
    worst = max(np.abs(np.array(again["curves"][c]) - np.array(baked["curves"][c])).max() for c in baked["curves"])
    check("the face curves bake to the same values after the round trip", worst < 1e-5, f"{worst:.2e}")
    paths = {fc.data_path for fc in rig.slot_fcurves(arm.animation_data.action, arm.animation_data.action_slot)}
    keyed_driven = [n for n in driven if f'pose.bones["{n}"].rotation_quaternion' in paths]
    check("joints the rigs drive aren't keyed", not keyed_driven, keyed_driven[:5])
    check("the body joints are keyed", all(f'pose.bones["{n}"].rotation_quaternion' in paths for n in BONES))
    after = joints()
    worst, where = 0.0, ""
    for f in CHECK:
        for n, m in before[f].items():
            d = float(np.abs(after[f][n][:3, 3] - m[:3, 3]).max())
            if d > worst:
                worst, where = d, f"{n} at frame {f}"
    check("every joint is where it was on each frame checked (positions)", worst < 1e-4, f"{worst * 1000:.4f} mm, {where}")
    turn = max(float(np.abs(after[f][n][:3, :3] / np.linalg.norm(after[f][n][:3, :3], axis=0)
                            - m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0)).max())
               for f in CHECK for n, m in before[f].items())
    check("and turned as it was", turn < 1e-3, f"{turn:.2e}")

    # --- a file whose skeleton isn't at the rig's rest is refused
    keep_action = arm.animation_data.action
    p_off = out / "off.fbx"
    tmp = arm.copy()
    tmp.data = arm.data.copy()
    scene.collection.objects.link(tmp)
    ctx.view_layer.update()
    bpy.ops.object.select_all(action="DESELECT")
    ctx.view_layer.objects.active = tmp
    tmp.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    for b in ("hand_l", "foot_r"):                   # another rest: a hand and a foot elsewhere
        eb = tmp.data.edit_bones[b]
        eb.translate(Vector((0.0, -0.3, 0.1)))
    bpy.ops.object.mode_set(mode="OBJECT")
    tmp.animation_data.action = keep_action
    export_ue.export_animation_fbx(p_off, tmp, 1, 4)
    bpy.data.objects.remove(tmp)
    r = run(bpy.ops.mfb.import_animation, armature=arm.name, body_path=str(p_off))
    check("a file whose skeleton isn't the rig's at rest is refused", "isn't R_rig's at rest" in str(r), r)

    # --- another frame rate: the file's samples go on the scene's frames
    scene.render.fps, scene.render.fps_base = 24, 1.0
    p = out / "thirty.json"
    p.write_text(json.dumps({"format": "mfb_face_curves", "version": 1, "fps": 30, "times": [0, 0.5, 1.0],
                             "curves": {"CTRL_expressions_jawOpen": [0, 1, 0]}}))
    r = run(bpy.ops.mfb.import_animation, armature=arm.name, face_path=str(p), start=101)
    fc = rig.slot_fcurves(arm.animation_data.action, arm.animation_data.action_slot).find(
        f'pose.bones["{rig.FACE_ROOT}"]["{JAW}"]')
    keys = [tuple(k.co) for k in fc.keyframe_points]
    check("at 24 fps, a one-second file is 25 frames from the Start frame, the peak at frame 113",
          r == {"FINISHED"} and len(keys) == 25 and keys[0][0] == 101 and abs(fc.evaluate(113) - 1.0) < 1e-6
          and scene.frame_start == 101 and scene.frame_end == 125, f"{len(keys)} keys")
    r = run(bpy.ops.mfb.save_unreal_scripts, directory=str(out))
    check("Save Unreal Scripts writes both scripts", r == {"FINISHED"} and (out / "mfb_export_face_curves.py").exists()
          and (out / "mfb_import_face_curves.py").exists(), r)
except Exception:
    traceback.print_exc()
    results.append(False)
print(f"RESULT {sum(results)}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)
